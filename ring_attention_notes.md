# Ring Attention and Context Parallelism: Revision Notes

> Based on the ring attention paper (Liu, Zaharia, Abbeel, 2023), DeepSpeed-Ulysses, and the Llama 3 context-parallel description, as I remember them. Bandwidth and FLOP numbers are rough illustrations. Which systems use which method, and details of the backward pass and decode layouts, are from memory. Verify before quoting.

---

## 1. Why ring attention at all

### The problem

Flash attention removed the $N \times N$ score matrix, but the sequence itself must still fit on one GPU: Q, K, V and the output for all $N$ tokens, plus the KV cache for every layer. Compute still grows as $N^2$.

Example, KV cache for a 7B-class model with GQA (32 layers, 8 KV heads, head size 128, bf16):

$$
2 \times 32 \times 8 \times 128 \times 2 = 131{,}072 \text{ bytes} \approx 128 \text{ KB per token}
$$

At 1 million tokens that is about **131 GB** for the KV cache alone, more than one GPU holds. With full multi-head KV (about 0.5 MB per token) it would be about 500 GB.

### Why the usual parallelism does not solve it

| Method | Why it is not enough for one very long sequence |
|---|---|
| **Data parallel** | Each device still holds the whole sequence |
| **Tensor parallel** | Shards heads, so it is capped by the number of (KV) heads; with 8 KV heads, going beyond 8 devices duplicates KV |
| **Pipeline parallel** | Shards layers; each layer still sees the full sequence |
| **Offloading to CPU** | Far too slow for attention |

### The way out: shard the sequence

**Sequence (context) parallelism** gives each device a contiguous block of tokens. Most of a transformer layer is per-token (MLP, projections, norms), so sharding by tokens is free for those parts. **Only attention needs tokens to see each other.** Ring attention computes exact attention across the shards without any device ever holding the full KV.

---

## 2. The idea

Split the sequence into $P$ blocks, one per device, arranged in a ring.

- Each device **keeps its own Q block for the whole computation**.
- The **K and V blocks rotate** around the ring.
- At each step a device computes attention of its Q block against the KV block it currently holds, folds the result in with the online softmax, then passes that KV block to the next device while receiving one from the previous.
- After $P$ steps every Q block has seen every KV block.

Per-device memory is $O(N/P)$: its own Q, K, V, O plus a buffer for the incoming KV block.

### Algorithm (pseudocode)

```
# device d holds Q_d, K_d, V_d (c = N/P tokens each); keeps running (m, l, O) for Q_d
K_cur, V_cur = K_d, V_d
for step in range(P):
    src = (d - step) mod P                   # which device this KV block originated on
    S = Q_d @ K_cur.T / sqrt(d_head)
    apply mask using the GLOBAL positions of Q_d and of block src
    update (m, l, O) with online softmax
    K_cur, V_cur = send_to_next_receive_from_prev(K_cur, V_cur)   # overlapped with compute
O = O / l
```

The mask must use **global** positions. A block that arrives from another device has the positions of its origin.

---

## 3. Why the merge is exact

Each device keeps the running $(m, l, O)$ from flash attention for its Q block. A new KV block updates them exactly as another tile of the flash attention loop would. Equivalently, each step's partial output and log-sum-exp can be merged with the weights from the FlashDecoding merge. **FlashDecoding merges the pieces in parallel on one chip; ring attention merges them one at a time as they arrive over the network.** The merge is associative, so the order of arrival does not change the result.

### Check: one query, 4 keys, split over two ring steps

Scores $[3, 1]$ then $[2, 0]$; values $[1, 2]$ then $[3, 4]$.

- **Step 0**, local block: $m = 3$, $l = 1.1353$, $O = 1.2707$.
- **Step 1**, block arrives, max stays 3: $P = e^{[2,0]-3} = [0.3679, 0.0498]$, so $l = 1.1353 + 0.4177 = 1.5530$ and $O = 1.2707 + 0.3679\cdot3 + 0.0498\cdot4 = 2.5735$.
- Output $= 2.5735 / 1.5530 = 1.657$, equal to full attention over all four keys.

---

## 4. Four devices by hand

$N = 8$, $P = 4$, two tokens per device. At step $s$, device $d$ holds KV block $(d - s) \bmod 4$:

| | d0 | d1 | d2 | d3 |
|---|---|---|---|---|
| step 0 | K0 | K1 | K2 | K3 |
| step 1 | K3 | K0 | K1 | K2 |
| step 2 | K2 | K3 | K0 | K1 |
| step 3 | K1 | K2 | K3 | K0 |

Every device sees all four blocks. Each step moves one block per device, so there are $P - 1 = 3$ transfers.

---

## 5. Communication hides behind compute

With block length $c = N/P$ tokens, model width $d$, KV width $d_{kv}$:

- **Compute per step** $\approx 4 c^2 d$ FLOPs ($QK^\top$ and $PV$), growing as $c^2$.
- **Transfer per step** $\approx 4 c\, d_{kv}$ bytes in bf16 (K and V), growing as $c$.

Communication is hidden when compute takes at least as long as the transfer:

$$
c \;\gtrsim\; \frac{d_{kv}}{d} \cdot \frac{\text{FLOP/s}}{\text{bytes/s}}
$$

Rough illustration: 1 PFLOP/s achieved and 450 GB/s link gives a ratio near 2,200.

| Setup | Block size needed |
|---|---|
| Multi-head ($d_{kv} = d$), fast link | about 2,200 tokens |
| GQA with 8 query heads per KV head ($d_{kv}/d = 1/8$) | about 280 tokens |
| Same, over a 50 GB/s inter-node link | about 9 times larger |

Ring attention suits **long sequences with big blocks**. Short blocks leave the GPU waiting on the network.

---

## 6. Causal masking creates imbalance

A query block only needs KV blocks at or before its own. Using the table in section 4, useful steps per device:

| Device | Useful steps (of 4) |
|---|---|
| d0 | 1 |
| d1 | 2 |
| d2 | 3 |
| d3 | 4 |

Total 10 of 16 (the triangle again). But the steps are synchronized, so time is set by the busiest device: 4 steps for an average of 2.5 steps of real work, about **62% efficiency**.

### Fix: rebalance which tokens each device owns

Split the sequence into $2P = 8$ chunks and give device $d$ chunks $d$ and $7 - d$ (zigzag layout):

- d0: chunks 0 and 7, d1: 1 and 6, d2: 2 and 5, d3: 3 and 4.
- A query chunk $q$ attends to $q + 1$ chunks: d0 has $1 + 8 = 9$, d1 has $2 + 7 = 9$, d2 has $3 + 6 = 9$, d3 has $4 + 5 = 9$. Perfectly balanced.

---

## 7. Why shift KV and not Q

Three things could move: Q, K/V, or partial outputs. The rule is: **move whichever is smaller, and leave the larger or stateful thing in place.**

**In training and prefill (ring attention):**
- Q and the output accumulator $(O, m, l)$ belong together: $O$ is the same size as Q ($c \times d$), so moving Q means moving Q **and** its accumulator, about $2cd$ plus statistics.
- Moving KV costs $2 c\, d_{kv}$. With multi-head attention that is similar; with **GQA it is several times smaller**.
- The output must end up where Q lives, so keeping Q and the accumulator in place means no extra step to bring results back.

**In decode (inference) the choice flips:**
- The KV cache is huge and already sitting on the devices; the new token's query is **one token** (tiny).
- So you **send the query to the KV** (broadcast), each device computes a partial $(\text{out}, \text{lse})$ over its own KV shard, and the small partials are merged. This is FlashDecoding across devices.

### Why a ring and not all-gather

All-gather copies every K and V to every device, which makes each device hold the **full** KV: memory does not shrink with $P$. Ring holds only two blocks at a time, and it uses only neighbor-to-neighbor links, with no all-to-all bandwidth needed.

---

## 8. Is there a KV cache on every GPU?

It depends on the setting.

### Training and prefill

- Each device holds the K and V for **its own $c$ tokens**.
- Other devices' blocks visit **temporarily** in a buffer and are not stored.
- No device ever holds the full KV for a layer.

### Inference, after prefill: sequence-sharded cache

- Device $d$ **permanently stores the KV for its own tokens**, for every layer (assuming no pipeline parallelism), and nothing from other devices.
- Per-device cache = total cache $/ P$. For the 1M-token example: about 131 GB total, so about 16 GB per device on 8 devices.
- Combined with tensor parallelism the cache divides by roughly (context-parallel degree) $\times$ (tensor-parallel degree), as long as the tensor-parallel degree does not exceed the number of KV heads.

### Inference, decode

1. The new token's query is **broadcast** to all devices.
2. Each device attends over **its own shard** of the cache, producing a partial $(\text{out}_d, \text{lse}_d)$ per head.
3. The partials are combined with the log-sum-exp merge (a gather or reduce of tiny tensors, about $d_{head} + 1$ numbers per head).
4. The new token's own KV must be stored somewhere: implementations typically spread new tokens across devices, for example round-robin, to keep shards balanced (my recollection; the policy is an implementation choice).

Traffic per decode step is tiny compared with moving KV, which is the reason the decode layout moves Q.

### Ulysses is different

After Ulysses' all-to-all, each device holds the **full-length KV for a subset of heads**. So the cache is sharded **by head**, like tensor parallelism, not by sequence.

---

## 9. Ring vs Ulysses vs all-gather vs hybrid

### Ulysses (DeepSpeed-Ulysses), step by step

1. Before attention, each device holds **all heads for $N/P$ tokens**: shape $[N/P,\ H,\ d_{head}]$.
2. An **all-to-all** reshuffles Q, K and V so each device now holds **$H/P$ heads for all $N$ tokens**.
3. Each device runs **ordinary full-sequence attention** (any kernel, any mask) on its heads.
4. A second **all-to-all** on the output returns to $[N/P,\ H,\ d_{head}]$.

Because heads are independent, no attention math changes. Heads also carry equal work, so there is **no causal imbalance**.

### Comparison

| | Ring attention | Ulysses | All-gather KV (my recollection of Llama 3 style) | Hybrid (2-D) |
|---|---|---|---|---|
| What moves | KV blocks, neighbor to neighbor | All-to-all of Q, K, V, O | K and V gathered to every device | Ulysses inside a node, ring across nodes |
| Attention kernel | Needs blockwise attention with LSE merge | **Any kernel unchanged** | Any kernel, locally | Both |
| Parallel degree limit | None | **At most the number of heads** (KV heads with GQA) | None | Product of both |
| Per-device memory | $O(N/P)$ | Q, K, V for all $N$ but only $H/P$ heads: also $O(1/P)$ | **Full KV on every device**, does not shrink | Mixed |
| Per-device communication volume (up to constants) | About $2N d_{kv}$, roughly independent of $P$ | About $N d / P$, **decreases with $P$** | Full K and V | Mixed |
| Overlap with compute | Natural (ring steps) | All-to-all is harder to overlap | Can overlap in chunks | Mixed |
| Network need | Neighbor links, tolerant of slow links | Strong all-to-all bandwidth (good inside a node, poor across nodes) | All-gather bandwidth | Matches each method to its link |
| Causal imbalance | Yes; needs zigzag or striping | No | Handled by chunk assignment (Llama 3 used $2 \times$ chunks per device, as I recall) | Depends |
| Mask flexibility | Block skipping works; arbitrary masks need care | **Any mask** | **Any mask** (document masks are easy) | Mixed |
| KV cache layout at inference | By sequence | By head | Full or sharded depending on design | Mixed |

### How to choose

- **Within one node, moderate length, enough heads:** Ulysses is the simplest, and any attention kernel works.
- **More devices than heads, very long sequences, or slow inter-node links:** ring.
- **Both needs:** 2-D hybrid, with Ulysses on the fast links and ring on the slow ones.
- **Arbitrary masks and GQA, and the gathered KV fits:** all-gather is the simplest.

---

## 10. More points

- **Backward pass:** also ring-structured. K and V rotate, and their gradient accumulators travel with them (recollection).
- **Masks:** sliding window and other sparse masks let you skip ring steps entirely.
- **Numerics:** keep running $m$, $l$, $O$ in fp32.
- **Relation to flex attention:** block masks can decide which ring steps do work.
- **Relation to cascade and FlashDecoding:** the same log-sum-exp merge, with a different reason for splitting.

---

## 11. Checkpoints, explained

**1. Why only Q stays and KV moves.**
Q is paired with its running accumulator $(O, m, l)$, and moving Q would drag all of that along. K and V are read-only inputs, and with GQA they are smaller than Q. Leaving Q in place also means the output is born where it belongs. (In decode the opposite holds: the KV cache is the big, fixed thing and the query is one token, so the query travels.)

**2. Why the merge is exact and how it links to FlashDecoding.**
Softmax over all keys can be split by key blocks, with each block's contribution rescaled by its share of the total softmax mass. That rescaling is exactly the running-max correction in the online softmax. The merge is associative, so it makes no difference whether blocks are combined in parallel (FlashDecoding, on one chip) or one after another as they arrive (ring, across chips).

**3. The compute-versus-communication condition.**
Compute per step grows with the square of the block length and transfer grows linearly, so there is a block size above which the transfer is fully hidden. Larger models (bigger $d$), GQA (smaller $d_{kv}$) and faster links all lower the threshold; slow links raise it.

**4. Why causal masking causes imbalance and how zigzag fixes it.**
With contiguous blocks, early devices own queries that have little to look at, so they idle while late devices work, and synchronized steps make everyone wait for the slowest. Giving each device one early and one late chunk equalizes the number of visible chunks across devices (9 each in the example).

**5. Ring versus Ulysses.**
Ring moves KV and needs a kernel that supports blockwise merging; it has no cap on the number of devices and tolerates slow links, but needs balancing for causal masks. Ulysses reshuffles to head-sharding and runs any kernel unchanged, with no imbalance, but its degree is capped by the number of heads and it needs fast all-to-all.

---

## 12. One-paragraph summary

Ring attention shards the sequence across devices, keeps each query block (and its running softmax accumulator) in place while key and value blocks rotate around a ring, and folds each arriving block in with the online-softmax merge. Memory per device is $O(N/P)$ and the transfers hide behind compute when blocks are large enough. Causal masking causes load imbalance, fixed by giving each device an early and a late chunk. At inference the KV cache is sharded by sequence and the query is sent to the data, with partial outputs merged by log-sum-exp. Ulysses instead reshuffles to head-sharding, which allows any kernel but caps the parallel degree at the number of heads.

---

## 13. Interview Q&A

- **Why do we need sequence parallelism?** One device cannot hold the Q, K, V and KV cache for a million-token sequence, and tensor parallelism is capped by the number of heads.
- **What stays and what moves in ring attention?** Q and the accumulator stay; K and V blocks rotate.
- **Why not move Q?** It would carry its accumulator with it, and with GQA KV is smaller.
- **Why is the result exact?** The online softmax merge is exact and associative.
- **How is communication hidden?** Each step's transfer overlaps with the compute of the current block; works when block length is large enough ($c^2$ compute vs $c$ transfer).
- **What is the causal imbalance problem?** Early query blocks see fewer keys, so devices idle; zigzag or striped layouts balance the work.
- **Where is the KV cache at inference?** Sharded by sequence: each device stores the KV of its own tokens for all layers; the query is broadcast and partial outputs are merged.
- **How does Ulysses differ?** It uses all-to-all to switch from sequence-sharding to head-sharding, runs standard attention, and switches back. Any kernel and no imbalance, but the degree is limited by the number of heads.
- **When would you pick all-gather instead of ring?** When arbitrary masks matter, GQA keeps the gathered KV small, and the full KV fits on each device (Llama 3 style, as I recall).
- **What is the 2-D hybrid?** Ulysses inside a node and ring across nodes.
- **How does decode differ from prefill here?** In decode the query is a single token, so it is sent to the sharded KV cache and the partials are merged (FlashDecoding across devices).

---

## 14. Optional exercise

1. Simulate $P$ devices on one CPU with a Python list of blocks. Implement the ring loop with the online-softmax update.
2. Check against full attention with `torch.allclose`, with and without a causal mask (use global positions for the mask).
3. Count useful (non-skipped) steps per device with contiguous blocks, then implement the zigzag assignment and verify that every device has equal work.
4. Simulate decode: keep the KV sharded, broadcast one query, compute partial $(\text{out}, \text{lse})$ per shard, merge with your `flash_decode_reduce`, and check against full attention.
5. Compute the minimum block size from section 5 for a hardware setup of your choice.
