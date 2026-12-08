# Paged Attention: Revision Notes

> Figures marked (recollection) are from memory of the vLLM paper (Kwon et al., 2023). Verify before quoting them.

---

## 1. The problem: the KV cache dominates serving memory

During generation every earlier token's keys and values are kept so new tokens can attend to them (the **KV cache**).

$$
\text{bytes per token} = 2 \times L \times H_{kv} \times d_{head} \times \text{bytes per number}
$$

($2$ for K and V, $L$ layers, $H_{kv}$ KV heads.)

Example, a 7B model: $L=32$, $H_{kv}=32$, $d_{head}=128$, fp16:

$$
2 \times 32 \times 32 \times 128 \times 2 = 524{,}288 \text{ bytes} \approx 0.5\ \text{MB per token}
$$

A 2,048-token sequence is about **1 GB**. After the weights are loaded, KV memory limits how many requests run at once, and concurrency sets throughput.

Variants that shrink $H_{kv}$ or the cached width (MQA, GQA, MLA) shrink this number, but the allocation problem below is the same.

---

## 2. How it was done before, and why it wasted memory

Each request got **one contiguous buffer sized for the maximum length** (say 2,048 tokens). Tensors in frameworks need contiguous memory, and nobody knows the output length in advance.

| Waste | Cause |
|---|---|
| **Reservation** | Slots for tokens not yet generated are held for the whole life of the request |
| **Internal fragmentation** | Request ends at 300 tokens, so 1,700 reserved slots were never used |
| **External fragmentation** | Buffers of different sizes freed in different orders leave gaps too small for the next request, even when total free memory is enough |

Example: reserve 2,048 tokens ($\approx$ 1 GB), actually use 300 ($\approx$ 150 MB). About 85% of that buffer is wasted.

The paper measured that in existing systems only about 20 to 40% of KV memory held real token data (recollection).

**No sharing either.** A shared system prompt, parallel sampling (several outputs from one prompt) and beam search all stored the common prefix again for every sequence.

---

## 3. The idea: paging, borrowed from operating systems

An OS does not give a program one contiguous piece of physical RAM. It splits memory into fixed-size **pages**, hands them out on demand wherever free, and keeps a **page table** mapping the program's contiguous *virtual* addresses to scattered *physical* ones.

Paged attention does the same for the KV cache:

| OS concept | Paged attention |
|---|---|
| Page | **Block** of $B$ tokens' K and V (vLLM default $B = 16$) |
| Virtual page number | **Logical block** index within a sequence (0, 1, 2, ...) |
| Physical frame | **Physical block** in the GPU KV pool |
| Page table | **Block table**, one per sequence |
| Allocate on demand | A new block is taken only when the current one is full |
| Shared pages, copy-on-write | Shared prefix blocks with **reference counts**, copied on write |
| Swap to disk | Swap blocks to CPU memory, or drop and recompute |

At startup the engine reserves one big pool of physical blocks (all GPU memory not used by weights and activations), so the number of free blocks is known exactly.

---

## 4. Worked example (block size $B = 4$, pool of 8 physical blocks)

Free list: `[0,1,2,3,4,5,6,7]`. Reference counts all 0.

**Step 1. Sequence A, prompt of 6 tokens.** Needs $\lceil 6/4 \rceil = 2$ blocks.
- Allocate blocks 0 and 1. Block table A = `[0, 1]`. Block 1 holds 2 tokens.
- ref: block0 = 1, block1 = 1.

**Step 2. A generates 2 more tokens.** They fit in block 1, which is now full (8 tokens). No new allocation.

**Step 3. A generates token 9.** Block 1 is full, so allocate block 2.
- Block table A = `[0, 1, 2]`. Block 2 holds 1 token. ref: block2 = 1.
- Wasted slots for A: $12 - 9 = 3$.

**Step 4. Fork A into B (parallel sampling).** B copies A's block table, not the data.
- Block table B = `[0, 1, 2]`. ref: blocks 0, 1, 2 are all 2.

**Step 5. B writes its next token.** The write goes into block 2, which is shared (ref = 2). So **copy-on-write**:
- Allocate block 3, copy block 2's contents into it, point B's last entry at block 3.
- Block table B = `[0, 1, 3]`. ref: block2 = 1, block3 = 1.
- B writes its token into block 3.

**Step 6. A writes its next token.** Block 2 now has ref = 1, so A writes in place with no copy.

**Step 7. A finishes.** Decrement the refs of its blocks: block0 $2 \to 1$, block1 $2 \to 1$, block2 $1 \to 0$. Block 2 returns to the free list. Blocks 0 and 1 stay allocated because B still uses them.

Two things to notice:
- Only the **last, partially filled block** is ever written to, so only that block ever needs copy-on-write. Full blocks are read-only and shared freely.
- The shared prefix (blocks 0 and 1) is stored once for both sequences.

---

## 5. Memory waste in numbers

Waste per sequence is only the unused tail of its last block: between 0 and $B-1$ tokens, **about $B/2$ on average**.

For $B = 16$ on the 7B model above: average about $8 \times 0.5\,\text{MB} = 4\,\text{MB}$, worst case $15 \times 0.5\,\text{MB} \approx 7.5\,\text{MB}$ per sequence, against up to about 1 GB wasted by max-length reservation.

External fragmentation is gone because every block is the same size, so any free block fits any request.

---

## 6. What changes in the attention computation

The math is **unchanged**:

$$
o = \text{softmax}\!\left(\frac{q K^\top}{\sqrt{d}}\right) V
$$

over the same keys and values. Only the **memory layout** changes: the kernel reads $K$ and $V$ block by block through the block table instead of from one contiguous array.

Decode step for one sequence (pseudocode):

```
m = -inf; l = 0; O = 0
for j in 0 .. num_logical_blocks - 1:
    p   = block_table[j]                  # physical block id
    K_j = K_pool[p]; V_j = V_pool[p]      # B tokens (last block: only valid_len tokens)
    s   = q @ K_j.T / sqrt(d)
    m_new = max(m, max(s))
    P   = exp(s - m_new)
    scale = exp(m - m_new)
    l   = scale * l + sum(P)
    O   = scale * O + P @ V_j
    m   = m_new
o = O / l
```

This is the same online-softmax loop as flash attention, with the block table supplying where each block lives. The last block must be masked to its valid length.

A decode step has one query, so this loop is the whole cost. Splitting the block loop across thread blocks and merging the partial $(m, l, O)$ results is the idea behind FlashDecoding.

During prefill, the K and V of the prompt are written into blocks as they are computed, and attention itself can use a normal fused kernel over the fresh tensors.

---

## 7. Sharing and copy-on-write

| Case | How blocks are shared |
|---|---|
| Parallel sampling ($n$ outputs per prompt) | Prompt blocks shared; outputs diverge, so only partially filled last blocks get copied |
| Beam search | Beams share prefix blocks; when a beam is dropped its refs are decremented |
| Shared system prompt | New requests point their first blocks at the existing physical blocks (prefix caching) |

Sharing is at **block granularity**: a prefix is only shared in whole blocks, so a match that ends mid-block shares nothing of that block. Radix attention (next topic) generalizes this to arbitrary prefix trees.

---

## 8. Scheduling and preemption (recollection of the design)

- Requests are batched at **iteration level** (continuous batching): finished sequences leave and new ones join at every step, instead of waiting for a whole batch.
- Blocks are allocated as tokens are generated. If the pool runs out, the scheduler **preempts** a sequence: either swap its blocks to CPU memory and bring them back later, or drop them and **recompute** the KV cache from the prompt plus generated tokens.
- Because all blocks are the same size, freeing and reusing memory is a plain free-list operation.

---

## 9. Trade-offs

| Choice | Effect |
|---|---|
| Small block size | Less waste per sequence, finer sharing; but bigger block tables and less efficient memory access in the kernel |
| Large block size | Fewer lookups and better access patterns; but more waste per sequence and coarser sharing |
| Indirection | Each block needs a table lookup and breaks contiguity, so the kernel is somewhat slower per token than a contiguous layout |
| Custom kernel needed | Standard attention kernels assume contiguous K and V, so a kernel that understands block tables is required (later libraries such as FlashInfer and FlashAttention's block-table support provide this) |

The paper reported about 2 to 4 times the throughput of earlier systems at the same latency (recollection), because the freed memory lets many more requests run together.

---

## 10. Code from scratch checklist

1. **Block allocator:** free list, `allocate()`, `free(block)`, per-block ref counts.
2. **Per-sequence block table** and a token counter (to know the fill of the last block).
3. **`append_token(seq, k, v)`:** write into the last block, allocate a new one if full, copy-on-write if the last block is shared.
4. **`fork(seq)`:** copy the table, increment the refs.
5. **`free(seq)`:** decrement refs, return blocks whose ref reaches 0.
6. **Paged decode attention:** the loop in section 6.
7. **Tests:**
   - paged attention output equals contiguous attention (`torch.allclose`);
   - after a fork and a write, the parent's earlier tokens are unchanged;
   - free blocks plus allocated blocks always equals the pool size;
   - measure wasted slots against max-length reservation.

---

## 11. Interview Q&A

- **Why did vLLM need paging?** Contiguous max-length buffers wasted most KV memory through reservation, internal and external fragmentation, which limited batch size and throughput.
- **What is the block table?** Per-sequence map from logical block index to physical block, like an OS page table.
- **Does paging change the attention result?** No. It changes only where K and V are stored; the kernel gathers blocks and uses the same online softmax.
- **How is waste bounded?** Only the last block of each sequence can be partly empty, at most $B-1$ tokens, about $B/2$ on average.
- **What is copy-on-write used for?** When sequences share a block (parallel sampling, beams, shared prompt) and one needs to write into it, it copies that block first. Only the last partial block is ever written, so only it is copied.
- **What is the cost of paging?** An extra table lookup per block and a custom kernel; it makes the kernel slightly slower per token but allows far larger batches.
- **How do you pick the block size?** Trade waste and sharing granularity against kernel efficiency and table size; 16 is the common default.
- **What happens when memory runs out?** Preempt a sequence by swapping its blocks to CPU or dropping and recomputing them.
- **How does it relate to flash attention?** Same online-softmax accumulation across blocks; flash attention tiles for SRAM reuse, paged attention tiles for memory management.
