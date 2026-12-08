# Radix Attention: Revision Notes

> The design below follows SGLang (Zheng et al., 2023) as I remember it. Details of the scheduling policy and of other systems' prefix caching are from memory; verify against the papers and code before quoting.

---

## 1. The problem: shared prefixes get recomputed

Prefill is expensive, and in real workloads many requests begin with identical tokens:

- a shared **system prompt** on every request,
- **few-shot examples** pasted before each query,
- **multi-turn chat**: each turn resends the conversation so far, so turn $k$'s prompt contains turn $k-1$'s as a prefix,
- **agent loops** where each tool call extends the same growing context,
- **branching**: several samples, or tree-style search, from one prompt,
- **RAG**: many questions about one retrieved document.

Without reuse the server runs prefill again on the shared part every time. That wastes compute and delays the first token.

---

## 2. Why reuse is exactly correct

In causal attention, the key and value of token $i$ depend only on tokens $0..i$. If two requests share the same first $n$ tokens (same model, and positions start at 0 so position encodings match), their KV for those $n$ tokens is **identical**. Reusing it gives the same output as recomputing. It is not an approximation.

The match must be a **prefix from the start**. Identical text in the middle of a prompt sits at different positions and has different earlier context, so its KV differs.

---

## 3. What paged attention left open

Paged attention lets sequences share physical blocks and handles memory. It does not say how to **find** which cached prefix a new request matches, or how to **keep** that cache after the original request finishes. Radix attention answers both with a data structure.

---

## 4. The data structure: radix tree over token sequences

A radix tree (compressed trie) stores sequences so shared prefixes are kept once.

- Each **edge** is labeled with a **run of tokens**, not a single token.
- Each node's edge holds the **KV cache for those tokens** (pointers into the GPU KV pool).
- The path from the root to a node spells a prefix; its KV is the concatenation of the KV along the path.
- Runs are compressed, so a node exists only where sequences diverge.

Per node we track:

| Field | Meaning |
|---|---|
| tokens | the run of token ids on the edge |
| KV location | where the KV for those tokens lives |
| `ref` | number of **running** requests whose path passes through this node |
| `last_used` | logical time of the last request that touched it |

**The cache outlives the request.** When a request finishes, its KV stays in the tree for later requests.

---

## 5. Operations

| Operation | What it does |
|---|---|
| **Match** | Walk down from the root while the prompt agrees with the tree. The matched part skips prefill. |
| **Lock** | `ref += 1` on every node of the matched path, and refresh `last_used` along it. Done **before** any eviction. |
| **Insert** | After computing the unmatched tokens, add them as new nodes with `ref = 1`. |
| **Split** | If a prompt diverges in the middle of an edge, split the edge in two at that point. **Both halves inherit the node's `ref`.** |
| **Unlock** | When a request finishes, `ref -= 1` on its **whole path**. The KV stays cached. |
| **Evict** | When the pool is full, free the least recently used **leaf** with `ref = 0`; repeat until enough space. |

---

## 6. Worked example 1: matching and splitting

Letters are tokens. All requests run at the same time, so no eviction yet.

- **R1 = `A B C D`:** empty tree, compute 4 tokens, insert one edge `root → [A B C D]`.
- **R2 = `A B C E F`:** `A B C` matches, `D` vs `E` differ. Split the edge at the divergence. Only `E F` is computed.

```
root → [A B C] → [D]
               → [E F]
```

- **R3 = `A B X Y`:** `A B` matches, then `C` vs `X` differ inside an edge, so split again. Only `X Y` is computed.

```
root → [A B] → [C] → [D]
                   → [E F]
             → [X Y]
```

Computed tokens: $4 + 2 + 2 = 8$, versus $4 + 5 + 4 = 13$ without reuse.

---

## 7. Worked example 2: reference counts and eviction

Pool of **10 token slots**, logical clock $t$, prompt tokens only (real systems also insert generated tokens). Each node is shown as `[tokens] ref=… t=…`.

**Rules used**
1. Match, then lock the matched path (`ref += 1`, `t = now`) **before** evicting anything.
2. Compute the unmatched tokens. If free slots are insufficient, evict LRU leaves with `ref = 0` until enough are free; a parent becomes a leaf when its last child is gone.
3. Insert the new node with `ref = 1`.
4. On finish, `ref -= 1` along the whole path; KV stays cached.
5. On split, both halves inherit `ref`.

**$t=1$: R1 = `A B C D`.** Compute 4. Used 4/10.
```
root → [A B C D] ref=1 t=1
```

**$t=2$: R2 = `A B C E F`** (R1 running). Split the edge; both halves inherit `ref=1`; R2 locks the matched part.
```
root → [A B C] ref=2 t=2
         → [D]   ref=1 t=1
         → [E F] ref=1 t=2      (new)
```
Used 3 + 1 + 2 = 6/10.

**$t=3$: R1 finishes.** `[A B C]` 2→1, `[D]` 1→0 (stays cached).

**$t=4$: R3 = `A B X Y`** (R2 running). Split `[A B C]`; both halves inherit `ref=1`; R3 locks `[A B]`.
```
root → [A B] ref=2 t=4
         → [C]   ref=1 t=2
              → [D]   ref=0 t=1
              → [E F] ref=1 t=2
         → [X Y] ref=1 t=4      (new)
```
Used 2 + 1 + 1 + 2 + 2 = 8/10.

**$t=5$: R4 = `A B C D G H J`.** Match `A B C D`; lock: `[A B]` 2→3, `[C]` 1→2, `[D]` 0→1. Needs 3 slots, only 2 free. Evictable leaves: `[D]` has `ref=1` (just locked), `[E F]` has `ref=1` (R2), `[X Y]` has `ref=1` (R3). **Nothing evictable**, so R4 waits in the queue and its lock is released.

**$t=6$: R3 finishes.** `[A B]` 2→1, `[X Y]` 1→0. Retry R4: lock `[A B]` 1→2, `[C]` 1→2, `[D]` 0→1 (all $t=6$). Need 3, have 2. The only evictable leaf is `[X Y]`; evict it (free 4). Insert `[G H J]`.
```
root → [A B] ref=2 t=6
         → [C]   ref=2 t=6
              → [D]     ref=1 t=6
                   → [G H J] ref=1 t=6
              → [E F]   ref=1 t=2
```
Used $8 - 2 + 3 = 9$/10.

**$t=7$: R2 finishes.** `[A B]` 2→1, `[C]` 2→1, `[E F]` 1→0.

**$t=8$: R4 finishes.** `[A B]` 1→0, `[C]` 1→0, `[D]` 1→0, `[G H J]` 1→0. Everything is cached with `ref=0`.

**$t=9$: R5 = `P Q R S T U`.** No match. Need 6, have 1 free. Evictable leaves: `[E F]` ($t=2$) and `[G H J]` ($t=6$).
1. Evict `[E F]`: free $1 + 2 = 3$. Not enough.
2. Evict `[G H J]`: free $3 + 3 = 6$. Enough, stop.

`[D]` has just become a leaf, but we stop before touching it (only evict as much as needed). Insert `[P Q R S T U]` with `ref=1`.
```
root → [A B] → [C] → [D]            (all ref=0, still cached)
     → [P Q R S T U] ref=1
```
Used $2 + 1 + 1 + 6 = 10$/10. The hot prefix `A B C D` survived; the one-off branches went.

**Totals:** tokens computed $4 + 2 + 2 + 3 + 6 = 17$ of 26 prompt tokens; 9 were reused (about 35%).

---

## 8. Eviction rules and why

- **Leaves only.** The invariant is that a path spells a prefix. Removing an interior node would orphan its descendants, which are reachable only through that prefix. Remove from the bottom; a parent becomes a leaf when its last child goes.
- **LRU.** Recently used prefixes (a hot system prompt) are likely to be used again.
- **`ref = 0` only.** Never evict KV a running request is using.
- **Nothing evictable is normal.** The request waits (or the scheduler preempts something).
- **Hot prefixes survive naturally.** A shared node is touched by every request through it, so its timestamp stays fresh, and it only becomes evictable after all its descendants are gone.

---

## 9. Cache-aware scheduling

Which waiting request runs next affects the hit rate. SGLang orders the queue by **longest matched prefix first**, which approximates a depth-first walk of the tree: requests sharing a prefix run close together, before LRU can evict that prefix. The paper argues this is close to optimal for the offline case (recollection).

---

## 10. Comparison with block-hash prefix caching (vLLM-style)

| | Radix attention (SGLang) | Block hashing (vLLM automatic prefix caching) |
|---|---|---|
| Lookup structure | Radix tree | Hash table keyed by block contents plus the preceding blocks' hash |
| Granularity | Originally per token; later page-aligned | Whole blocks (e.g., 16 tokens) |
| Partial matches | Any number of tokens | Rounded down to full blocks |
| Eviction | LRU on leaves | LRU on blocks |

Same problem, two lookup structures. The tree gives finer matching and an explicit view of the prefix structure; hashing is simpler to attach to a block allocator.

---

## 11. Limits and a security angle

- **Only exact prefixes help.** A changed token early in the prompt (such as a timestamp at the top of a system prompt) breaks every match after it. Put variable content late.
- **Cache and running requests compete for memory.** A larger cache means fewer concurrent sequences.
- **Hit rate depends on the workload.** Unique prompts gain nothing.
- **Tensor parallelism:** every rank must hold an identical tree.
- **Timing side channel.** A cache hit makes the first token arrive sooner. If the cache is shared across users, an attacker can measure latency to infer whether someone else's prompt shared a given prefix. Common mitigations: scope the cache per tenant, or add a per-user salt to the key.

---

## 12. Common mistakes (checklist)

1. Evicting **before locking**, so the matched prefix itself can be evicted.
2. Evicting a **non-leaf**, orphaning descendants.
3. Evicting a node with **`ref > 0`**.
4. Forgetting that **split halves inherit `ref`**.
5. Unlocking only the new part of the path instead of the **whole path**.
6. Not refreshing **`last_used` along the whole matched path**, so a hot prefix looks old.
7. Evicting **more than needed**.
8. Treating "nothing evictable" as an error instead of making the request wait.
9. Forgetting that generated tokens are inserted into the tree too in real systems.

---

## 13. Code from scratch checklist

1. `Node`: token run, KV handle, `ref`, `last_used`, children keyed by first token, parent.
2. `match(tokens)`: walk and return the matched node and matched length; split in the middle of an edge.
3. `lock(path)` / `unlock(path)`.
4. `insert(node, tokens, kv)`.
5. `evict(n_tokens)`: LRU over leaves with `ref = 0`, stopping as soon as enough is free, updating parents that become leaves.
6. A pool of token slots with a free count.
7. **Tests:**
   - the example in section 7 reproduces the same used-slot counts and final tree;
   - a request whose prefix is matched produces the same attention output as a full prefill (`allclose`);
   - invariant: `ref` of a node is at least the sum of its children's refs from requests that end deeper, and never negative;
   - pool slots used plus free always equals the pool size.

---

## 14. Interview Q&A

- **Why is prefix KV reuse exact?** Causal attention makes the KV of token $i$ depend only on tokens $0..i$, so identical prefixes give identical KV.
- **Why a radix tree and not a hash map of full prompts?** A tree finds the *longest* cached prefix and shares storage between prompts that only partly overlap.
- **Why evict only leaves?** An interior node's KV is part of every descendant's prefix; removing it would invalidate them.
- **What do reference counts protect?** KV in use by running requests; only `ref = 0` nodes can be evicted.
- **What happens when nothing is evictable?** The request waits until a running request finishes and unlocks its path.
- **Why lock before evicting?** Otherwise eviction could free the prefix you just matched.
- **How does cache-aware scheduling help?** Longest-match-first keeps requests that share a prefix together in time, so the prefix is still cached when they run.
- **How does this differ from paged attention?** Paged attention manages memory in blocks and allows sharing; radix attention adds the index that finds shared prefixes and keeps them after requests finish. They are used together.
- **What is the security concern?** Cache-hit timing can reveal whether another user's prompt shared a prefix; scope or salt the cache per tenant.
