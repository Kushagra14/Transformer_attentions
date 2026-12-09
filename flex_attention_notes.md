# Flex Attention: Revision Notes

> Based on the PyTorch FlexAttention work (Dong et al., 2024) and its examples, as I remember them. The API and performance details change between releases. Verify function names, signatures and benchmark claims against the current PyTorch docs before relying on them.

---

## 1. The problem: every attention variant wanted its own kernel

Fast attention means a **fused** kernel (flash attention), and a fused kernel is hand-written for one exact pattern. Meanwhile variants multiplied:

- **Masks:** causal, sliding window, sinks plus window, chunked, document masks for packed sequences, prefix-LM, tree masks.
- **Score changes:** ALiBi, relative position biases, tanh softcapping.

Two bad options:

1. **Write a new fused kernel** per variant (and per combination), plus its backward pass. Slow to develop.
2. **Compute it naively:** materialize the full $N \times N$ score matrix, apply the mask or bias, softmax. Easy to write, but memory-heavy and slow, and it spends work on positions that are masked out anyway.

The paper calls the result a "software lottery": only variants someone had already written a kernel for ran fast, so research drifted toward those.

---

## 2. The idea: keep the flash attention loop, make two parts programmable

The loop is fixed: tile over queries and keys, online softmax, accumulate. Flex attention exposes two small functions that the compiler inserts into that loop.

**`score_mod`** changes the score of one query-key pair:

$$
S'_{ij} = \text{score\_mod}\big(S_{ij},\ b,\ h,\ i,\ j\big), \qquad S_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}}
$$

**`mask_mod`** says whether the pair takes part at all:

$$
\text{mask\_mod}(b, h, i, j) \in \{\text{True}, \text{False}\}
$$

Masked pairs get $-\infty$ before the softmax, so their weight is zero. Then softmax and the weighted sum of values run as usual. The compiler (`torch.compile`, generating a Triton kernel from a template) **fuses your functions into the flash attention kernel** and generates the backward pass too.

**What this means in practice:** flex attention itself does not implement sinks, sliding window or ALiBi. It provides the two hooks, and the variant you get depends on what you write in them.

---

## 3. Why masks and score changes are separate hooks

A mask is a yes/no answer, which allows **skipping work**. A score change cannot be skipped: every pair still needs its new score. Keeping them separate lets the system precompute which tiles are fully masked and never touch them.

---

## 4. Block sparsity and the BlockMask

Divide the score matrix into tiles (for example $128 \times 128$). Before the kernel runs, each tile is classified once by evaluating `mask_mod`:

| Class | Meaning | What the kernel does |
|---|---|---|
| **Skip** | every pair masked | never loads those K and V tiles |
| **Full** | every pair visible | processes the tile with **no** per-element mask check |
| **Partial** | mixed | evaluates `mask_mod` per element |

The result is stored as a compact index structure, the **BlockMask**: for each query tile, the list of KV tiles to visit and whether each is full or partial. It is built by `create_block_mask`.

### Tiny example: causal, 8 tokens, tile size 2 (a 4 x 4 grid of tiles)

```
          kv-tile 0   1   2   3
q-tile 0:     P       .   .   .
q-tile 1:     F       P   .   .
q-tile 2:     F       F   P   .
q-tile 3:     F       F   F   P
```

`P` = partial, `F` = full, `.` = skip. Ten of the 16 tiles are computed (6 full, 4 partial on the diagonal), and only the 4 diagonal tiles need masking logic.

### At scale: $N = 8192$, tile 128, so a $64 \times 64$ grid (4,096 tiles)

- **Causal:** $64 \cdot 65 / 2 = 2{,}080$ tiles, about 51%.
- **Sliding window of 1,024:** a query tile sees 9 KV tiles (the window spans 8 tiles, plus one more because of tile alignment). Row-tiles $0..7$ see $i+1$ tiles, the other 56 see 9: $36 + 9 \cdot 56 = 540$ tiles, about 13%.

For the window, the tiles per row stay constant as $N$ grows, so cost scales **linearly** in $N$ instead of quadratically. This is where the speed-up over naive masking comes from.

---

## 5. What the compiled kernel does, in order

For each query tile:

1. Read the BlockMask row: which KV tiles to visit, and which are full or partial.
2. For each such tile, compute $S = Q K^\top / \sqrt{d}$.
3. Apply `score_mod`.
4. If the tile is partial, set masked pairs to $-\infty$ using `mask_mod`.
5. Update the running max, running sum and accumulator (online softmax), exactly as in flash attention.
6. After the last tile, normalize and write the output, plus the log-sum-exp for the backward pass.

Everything from flash attention carries over. Flex only changes which tiles are visited and what happens to the scores.

---

## 6. Variants and what to write in each hook

| Variant | Hook | Rule |
|---|---|---|
| Causal | mask | $i \ge j$ |
| Sliding window | mask | $i \ge j$ and $i - j < W$ |
| Sinks + window | mask | $i \ge j$ and ($j < S$ or $i - j < W$) |
| Chunked attention (Llama 4 style) | mask | $\lfloor i/C \rfloor = \lfloor j/C \rfloor$ and $i \ge j$ |
| Document masking (packed sequences) | mask | `doc_id[i] == doc_id[j]` and $i \ge j$ |
| Prefix-LM | mask | $j <$ prefix length, or $i \ge j$ |
| Tree attention (speculative decoding) | mask | `is_ancestor[i][j]`, a table lookup |
| ALiBi | score | $s - \text{slope}_h\,(i - j)$ |
| Softcapping | score | $c \cdot \tanh(s / c)$ |
| Relative position bias | score | $s + \text{bias}[i - j]$ |

- The hooks receive `b` and `h`, so a pattern can differ per sequence in the batch and per head (the per-head slope in ALiBi is the standard example).
- A function can read tensors it captures (the `doc_id` array, an ancestor table) without recompiling the kernel, as far as I recall.

### API sketch (verify against the current docs)

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

S, W = 4, 1020

def sink_window_mask(b, h, q_idx, kv_idx):
    causal = q_idx >= kv_idx
    return causal & ((kv_idx < S) | (q_idx - kv_idx < W))

def alibi_score(score, b, h, q_idx, kv_idx):
    return score - slopes[h] * (q_idx - kv_idx)

block_mask = create_block_mask(sink_window_mask, B=None, H=None, Q_LEN=N, KV_LEN=N)
out = flex_attention(q, k, v, score_mod=alibi_score, block_mask=block_mask)
```

---

## 7. Costs and limits

- **Block granularity.** Sparsity is exploited per tile. A pattern with scattered single masked elements and no whole empty tiles gets no skipping.
- **BlockMask build cost.** It must be rebuilt whenever the mask changes (document boundaries differ for every packed batch). It is typically built once and reused across layers and steps, so cost is amortized when the mask is stable.
- **Cheap hooks only.** The functions run inside the inner loop, so they should be simple elementwise math.
- **Speed.** As I recall, flex is competitive with hand-written kernels on common patterns, can trail the most heavily tuned ones (such as FlashAttention-3 on Hopper), and is far faster than materializing the mask. Check current benchmarks.
- **Compile cost.** First calls pay a compilation cost, and unusual shapes or dtypes can trigger recompiles.
- **Decoding.** There is a separate decode path that splits along the KV length, like FlashDecoding (recollection).
- **Only the softmax-attention shape.** Flex modifies scores and masks. It cannot express changes to the algebra: differential attention (two softmaxes subtracted), linear attention and Mamba-style recurrences do not fit.
- **Learned sink logit.** A per-head logit added to the softmax denominator is not a per-pair score change. It changes the normalization, so it needs extra handling and does not fit the two hooks directly (my understanding; verify).

---

## 8. Connections to the rest of the list

| Topic | How it relates |
|---|---|
| **Attention sinks, sliding window** | One-line mask functions |
| **Chunked attention** | Mask on $\lfloor i/C \rfloor$ equality |
| **Tree attention** | A mask built from the draft tree's ancestor structure (next topic) |
| **Paged attention** | Can be combined by mapping logical to physical positions (the examples repo shows this, as I recall) |
| **FlashDecoding, ring attention** | Flex produces the log-sum-exp, so partial results can be merged with the same rule |
| **Flash attention** | Flex is flash attention with the mask and score steps made programmable |

---

## 9. One-paragraph summary

Flex attention keeps the flash attention loop and lets you plug in a `score_mod` (change a pair's score) and a `mask_mod` (decide whether a pair participates). The compiler fuses them into the kernel, and a precomputed BlockMask classifies tiles as skip, full or partial, so fully masked tiles are never loaded and sliding-window style patterns scale linearly in sequence length. A new attention variant costs a few lines instead of a new kernel. Flex itself implements nothing in particular: what you get (sinks, ALiBi, document masks, tree masks) depends on the functions you write.

---

## 10. Interview Q&A

- **What problem does flex attention solve?** Each attention variant needed its own fused kernel; otherwise you materialized the full score matrix and paid in memory and speed.
- **What are the two hooks?** `score_mod` changes a pair's score; `mask_mod` decides whether a pair participates.
- **Why are they separate?** A mask is a yes/no answer that lets whole tiles be skipped; a score change must be applied to every pair.
- **What is a BlockMask?** A precomputed per-query-tile list of KV tiles to visit, marked full or partial; skipped tiles are never loaded.
- **Why is sliding window linear in sequence length under flex?** Each query tile visits a constant number of KV tiles.
- **What can't flex express?** Changes to the attention algebra: differential attention, linear attention, recurrent layers.
- **How does flex relate to flash attention?** Same tiled online-softmax loop; the two hooks are inserted into it.
- **What are the costs?** Block-granularity sparsity, BlockMask rebuilds, compile time, and some speed gap against the most tuned handwritten kernels.
- **How would you express document masking for packed sequences?** `mask_mod` returning `doc_id[q] == doc_id[kv]` and causal, with the BlockMask rebuilt per batch.

---

## 11. Optional exercise

1. Write the sinks-plus-window mask from section 6 as a plain boolean function of $(i, j)$ and visualize it as a matrix for $N = 16$.
2. Divide it into tiles of size 4 and classify each tile as skip, full or partial; compare with section 4.
3. Compute attention with a dense boolean mask (naive) and, if you have a GPU, with `flex_attention`; compare with `allclose`.
4. Add an ALiBi `score_mod` and check it against adding the bias matrix to the scores.
