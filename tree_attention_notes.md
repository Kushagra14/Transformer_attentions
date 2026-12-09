# Tree Attention (Speculative Decoding Verification): Revision Notes

> Details about Medusa, SpecInfer, EAGLE and the multi-draft sampling rule are from memory of the papers. Verify against the originals before quoting. The expected-length formula is the standard result from the speculative decoding paper (Leviathan et al., 2023), also from memory.

---

## 1. Recap: speculative decoding

Decoding one token per target-model pass is slow, because each pass is **memory-bound**: you read all the weights to produce one token. Speculative decoding fixes this in two steps:

1. A cheap **draft** (a small model, or extra heads) guesses the next several tokens.
2. The **target** model checks all the guesses in **one forward pass**. It keeps the longest correct prefix, plus one token of its own at the point where the guesses stop being right (the **bonus token**).

Verification is cheap because the target processes several tokens in parallel for about the cost of reading the weights once.

### Expected tokens per pass (chain of $\gamma$ drafted tokens)

If each drafted token is accepted independently with probability $\alpha$:

$$
\mathbb{E}[\text{tokens per target pass}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
$$

Example: $\alpha = 0.7$, $\gamma = 4$ gives $(1 - 0.7^5)/0.3 \approx 2.77$ tokens per pass, instead of 1.

---

## 2. The problem with a single chain

A single wrong token **wastes everything after it**. Suppose the draft's top guess at a position is right 60% of the time, and the target would have accepted the draft's second guess another 20% of the time. A chain bets only on the first guess, so that position succeeds 60% of the time.

---

## 3. The idea: verify a tree of candidates at once

Instead of one chain, the draft proposes a **tree**: several candidate next tokens at a position, each with its own continuations. With two children at that position, success rises from 60% to 80% (the events are disjoint), at the cost of one extra node to verify. The target checks the whole tree in **one forward pass**, and the answer is the longest root-to-node path the target agrees with.

The question is how to run a tree through a model that expects a sequence. The answer is the **tree attention mask**.

---

## 4. The mask rule

Flatten the tree into a list of tokens, with **parents before children** (breadth-first or depth-first order). Then:

> Each node attends to the **prefix** (the real context so far), to its own **ancestors**, and to itself. Nothing else.

A node must not see its siblings or other branches: they are alternative futures, not part of its history.

$$
\text{visible}(i, j) =
\begin{cases}
\text{True} & j \text{ is in the prefix} \\
\text{True} & j \text{ is an ancestor of } i \text{ or } j = i \\
\text{False} & \text{otherwise}
\end{cases}
$$

### Building the ancestor mask from a parent array

```python
# parent[i] = index of node i's parent, or -1 if its parent is the end of the prefix
# nodes are in an order where every parent comes before its children
mask = [[False] * n for _ in range(n)]
for i in range(n):
    if parent[i] >= 0:
        mask[i] = mask[parent[i]].copy()      # inherit all ancestors
    mask[i][i] = True                         # plus itself
```

### Position ids

$$
\text{pos}[i] = P + \text{depth}[i]
$$

where $P$ is the prefix length and $\text{depth}$ is 1 for children of the prefix end. Siblings get the **same** position id. Using the flat index instead is the classic bug: RoPE would treat one alternative as coming after another.

---

## 5. Worked example

Prefix: `The cat` ($P = 2$, positions 0 and 1). The draft proposes:

```
prefix ─┬─ sat ─┬─ on ── the
        │       └─ down
        └─ ran ──── away
```

Flattened:

| idx | token | parent | depth | position |
|---|---|---|---|---|
| 0 | sat | prefix | 1 | 2 |
| 1 | ran | prefix | 1 | 2 |
| 2 | on | 0 | 2 | 3 |
| 3 | down | 0 | 2 | 3 |
| 4 | away | 1 | 2 | 3 |
| 5 | the | 2 | 3 | 4 |

**Mask among the tree nodes** (row = query, column = key, 1 = visible). Every node also sees the whole prefix, not shown.

```
         0 1 2 3 4 5
0 sat:   1 0 0 0 0 0
1 ran:   0 1 0 0 0 0
2 on:    1 0 1 0 0 0      ancestors: sat
3 down:  1 0 0 1 0 0      ancestors: sat
4 away:  0 1 0 0 1 0      ancestors: ran
5 the:   1 0 1 0 0 1      ancestors: sat, on
```

Each row is the node's root path: its ancestors plus itself.

---

## 6. Verification, step by step (greedy)

The target outputs a next-token prediction at the last prefix token and at each tree node. Suppose its choices are:

| Where | Target predicts | Draft child there | Match? |
|---|---|---|---|
| after `The cat` | `sat` | `sat` (idx 0) | yes, accept |
| after `sat` | `on` | `on` (idx 2) | yes, accept |
| after `on` | `a` | `the` (idx 5) | **no**, stop |

Accepted: `sat`, `on`. Plus the target's own prediction at the stopping point, `a`, the **bonus token**. That is **3 new tokens from one target pass**. The nodes `ran`, `down`, `away`, `the` are discarded.

### Acceptance walk (pseudocode)

```
node = prefix_end
accepted = []
loop:
    t = target_argmax[node]                  # target's choice after this node
    child = child of node whose token == t
    if child exists:
        accepted.append(child); node = child
    else:
        bonus = t; break                     # also reached at a leaf
```

---

## 7. KV cache handling

All tree nodes wrote KV during the pass, but only the accepted path should stay.

- Keep the KV of the accepted nodes (`sat`, `on`), placed in **consecutive cache slots** as if produced sequentially.
- Discard the other nodes' KV.
- The bonus token has no KV yet. It becomes the next step's input.

Two ways: write tree KV into a scratch area and copy the accepted path afterwards, or (with paged attention) allocate blocks for the tree and free the rejected ones.

---

## 8. Why the cost is acceptable, and what limits the tree

Decode is memory-bound: time goes to reading the weights and the KV cache, which barely changes whether you process 1 query token or 6. Extra nodes are cheap **until arithmetic starts to matter** (often around a few dozen tokens, depending on the GPU and model). So the **verification budget** (tree size) is the main tuning knob:

- A bigger tree raises the expected accepted length but increases compute and KV written per step.
- A smaller tree is cheaper but accepts less.

Other limits:

- With a **large batch**, the target is already compute-bound, so speculation gains little and can even hurt.
- Tree masks are not plain causal masks, so a kernel with custom-mask support is needed (flex attention, or libraries that accept an arbitrary mask).
- The draft has a cost too. A poorly matched draft (low $\alpha$) wastes the verification.

---

## 9. How trees are built (recollection)

| System | Draft source | Tree shape |
|---|---|---|
| **Medusa** | Extra prediction heads on the target model, each guessing a future position; top-$k$ per head | **Fixed** shape, chosen in advance |
| **SpecInfer** | Small draft models (possibly several) | Token tree verified with a tree-attention kernel |
| **EAGLE / EAGLE-2** | Drafts from the target's own hidden features | EAGLE-2 grows the tree **dynamically**, expanding branches where the draft is most confident |

---

## 10. Sampling instead of greedy

With temperature above 0, accepting by exact match is wrong, because the output distribution must stay identical to the target's. The tree version uses a **multi-draft rejection sampling** rule: try the candidate children one at a time, each accepted with a probability based on the target and draft distributions, adjusting the remaining distribution after each rejection. I only recall the outline. Read SpecInfer's treatment before explaining details.

---

## 11. Connections

| Topic | Relation |
|---|---|
| **Flex attention** | The tree mask is exactly a `mask_mod`: key in the prefix, or key is an ancestor of the query node (a lookup into the ancestor table) |
| **Paged attention** | Allocating and freeing blocks for tree KV |
| **FlashDecoding** | Very few queries, so splitting along the KV length helps here too |
| **Cascade attention** | The prefix is shared by all tree nodes, which is the shared-prefix pattern in miniature |
| **Speculative decoding research** | Tree shape and draft quality set the speed-up |

---

## 12. One-paragraph summary

Tree attention lets the target model verify many candidate continuations in a single pass. The draft tree is flattened into a sequence and masked so each node sees only the prefix and its own ancestors, with position ids set by tree depth so siblings share a position. The target's predictions at each node are used to walk the tree and accept the longest agreeing path, plus one bonus token, and only that path's KV is kept. Verifying extra nodes is cheap in a memory-bound decode, so the tree size is a tuning knob.

---

## 13. Interview Q&A

- **Why a tree and not a chain?** A chain loses everything after the first wrong token; branching at uncertain positions raises the chance that some path is accepted.
- **Why must a node not see its siblings?** They are alternative futures; seeing them would change its hidden state relative to a real sequence.
- **What are the position ids?** Prefix length plus depth, so siblings share a position.
- **How is the mask built?** Each node inherits its parent's ancestor set plus itself; the prefix is visible to all.
- **What is the bonus token?** The target's own prediction at the point where drafted tokens stop matching, so every pass yields at least one token.
- **What happens to the KV cache?** Keep only the accepted path, in consecutive slots; discard the rest.
- **Why is verifying extra nodes cheap?** Decode is memory-bound, so a few more query tokens add little time until compute becomes the bottleneck.
- **When does it stop helping?** Large batches (already compute-bound), a poor draft, or a tree too big for the compute budget.
- **How does acceptance change with sampling?** A rejection-sampling rule over the candidate children keeps the target's distribution exact.
- **How does it fit flex attention?** The tree mask is a `mask_mod` over the flattened nodes plus the prefix.

---

## 14. Optional exercise

1. Write the mask-from-parent-array function and print the matrix for the example in section 5.
2. Compute position ids from depth.
3. **Equivalence test:** for each root-to-leaf path, run the path as a normal causal sequence (prefix plus path) and check that the hidden states or logits of its nodes match the tree pass, using `torch.allclose`. This is the best check that the mask and positions are right.
4. Implement the greedy acceptance walk and the KV compaction step.
5. Measure accepted length against tree size on a toy draft.
