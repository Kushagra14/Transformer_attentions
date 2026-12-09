# Attention Sinks and StreamingLLM: Revision Notes

> Based on StreamingLLM (Xiao et al., 2023) and later work on learned sink logits, as I remember them. Specific numbers (4 sink tokens, "millions of tokens") and which models use learned sinks are from memory; verify against the papers before quoting.

---

## 1. The problem: streaming without limit

A chat or agent can generate indefinitely. Two things go wrong:

1. The KV cache grows without bound.
2. Models behave badly beyond the length they were trained on.

The obvious fix is **window attention**: keep only the last $W$ tokens' KV. Memory is bounded. But the paper found quality **collapses** (perplexity jumps sharply) at the moment the first tokens of the text leave the window. Dropping old tokens that carry no needed content should not break anything, so why does it?

---

## 2. The observation

In most layers, a large share of attention weight goes to the **first few tokens**, whatever those tokens are. A newline or a filler word at position 0 attracts as much weight as a meaningful word. These are the **attention sinks**.

---

## 3. Why sinks exist: softmax must sum to 1

$$
\alpha_j = \frac{e^{s_j}}{\sum_k e^{s_k}}, \qquad \sum_j \alpha_j = 1
$$

Every query has to spend its whole attention budget somewhere, **even when nothing in the context is relevant**.

### Hand example

A query has three window keys with near-equal scores $s = [0.1,\ 0,\ -0.1]$ and irrelevant values $v = [4,\ -2,\ 6]$. A sink key has score $5$ and value $\approx 0$.

| Situation | Attention weights | Output |
|---|---|---|
| Window only | $[0.367,\ 0.332,\ 0.301]$ | $0.367\cdot4 + 0.332\cdot(-2) + 0.301\cdot6 \approx 2.61$ |
| Window + sink | sink $0.980$, window $[0.007,\ 0.007,\ 0.006]$ | $\approx 0.05$ |

Computation for the second row: $e^{0.1}=1.105$, $e^{0}=1$, $e^{-0.1}=0.905$, $e^{5}=148.4$, total $151.4$.

Without the sink the query is forced to mix three irrelevant values into its output, which is **noise**. With the sink it puts almost all its weight on a token whose value is about zero, so the output is nearly "nothing", which is what the model wants to say.

(Later analyses report that sink tokens tend to have small value vectors, so dumping weight on them is harmless. Recollection.)

---

## 4. Why the first tokens

In causal attention, position 0 (and the next few) are visible to **every** later query. During training the model learns the "dump leftover weight" habit on a token every query can reach, and builds its layers around that habit.

### Role, not content

- The first tokens matter because of **what they do**, not what they say. Even meaningless tokens at the start work as sinks.
- A check: replacing the first token with a different meaningless token should leave the method working. That is evidence for "role".
- The sink does not "take damage from later generation". It absorbs **leftover attention weight** that a query has nothing useful to spend on.

---

## 5. Why window attention breaks

When the window slides past position 0, the sink disappears. The model still expects it, but now every query with nothing relevant gets the noisy mix from the first row of the table above. That noise appears at every layer, the activations drift away from anything seen in training, and the output degrades. This is a **distribution shift at the softmax**, not the loss of information the task needed.

---

## 6. The StreamingLLM fix

Keep two groups in the cache:

- **Sinks:** the KV of the first $S$ tokens (the paper used $S = 4$), kept forever.
- **Recent window:** the last $W$ tokens, rolling.

For a query at position $t$, key position $j$ is visible when

$$
j \le t \quad\text{and}\quad \big(\, j < S \ \ \text{or}\ \ t - j < W \,\big)
$$

Everything in between is dropped. The cache has a fixed size of $S + W$.

Example: $S = 4$, $W = 1020$ gives a 1,024-token cache. For a 7B model at about 0.5 MB per token, that is a constant 512 MB however long the stream gets. The paper reports stable perplexity over millions of tokens without any fine-tuning.

### Positions after eviction

Positions are assigned by **slot in the cache**, not by original text position. After eviction, the token originally at position 5,000 may sit at cache slot $S + 3$. With RoPE, store keys **before** rotation and apply the rotation using the cache slot at attention time, so relative distances inside the cache stay consistent. Using original positions would make the sink-to-window distances larger than anything seen in training.

---

## 7. What it does not do

- **It gives stability, not memory.** Anything evicted is gone. A question about a fact from 100,000 tokens ago will fail.
- It does not teach the model to understand more at once than it was trained for.
- The tokens dropped from the middle are not unimportant. They are dropped only because they are outside the window and the cache must stay bounded.

---

## 8. Making the sink explicit

### Dedicated sink token at pretraining

Prepend a learnable token to every training sequence so one sink is enough, instead of the model borrowing several arbitrary tokens (suggested in the StreamingLLM paper).

### Learned sink logit per head

Add one extra logit $b_h$ per head to the softmax denominator, with **no value**:

$$
o = \frac{\sum_j e^{s_j}\, v_j}{\sum_j e^{s_j} + e^{b_h}}
$$

- If every real score is very negative, the denominator is dominated by $e^{b_h}$ and the output shrinks toward zero. The head can output "nothing" without needing a real token as the dump.
- Windowed layers no longer depend on keeping token 0.
- I recall gpt-oss using this design (per-head learned sink logits, with sliding-window layers interleaved with full-attention layers). Verify before quoting.
- Setting $b_h = 0$ for all heads gives "softmax plus one", proposed as a fix for outlier activations (recollection).

### Change to flash attention

With the running max $m$ and running sum $l = \sum_j e^{s_j - m}$, add the sink term after the key loop and before normalizing:

$$
l \leftarrow l + e^{\,b_h - m}, \qquad o = O / l
$$

One extra line. The sink contributes to the denominator but never to the output numerator.

---

## 9. How it fits with other topics

| Topic | Connection |
|---|---|
| **Flex attention** | The visibility rule in section 6 is a mask function of $(q_{idx}, kv_{idx})$: sliding window plus "or $kv_{idx} < S$". This is why sinks come right before flex. |
| **Sliding window attention** | Sinks are the fix for its failure mode at long streaming lengths. |
| **Paged attention** | The first block(s) must be **pinned** and never evicted, while window blocks are recycled. |
| **Radix / prefix caching** | The sink tokens sit at the start of every sequence, so they are part of the shared prefix anyway. |
| **Softmax normalization** | Sinks are a consequence of weights summing to 1. Sigmoid or no-normalization attention variants have no forced budget to dump. |

---

## 10. One-paragraph summary

Softmax forces every query to spend all its attention weight somewhere, even when nothing is relevant. Models learn to dump that leftover weight on the first few tokens, which every later query can see. Window attention evicts those tokens and breaks the model's habit, so quality collapses. StreamingLLM keeps the first few tokens plus a rolling recent window, which stabilizes streaming at any length but does not give the model memory of what was evicted. Learned sink logits make the dump explicit and independent of any real token.

---

## 11. Interview Q&A

- **Why do attention sinks exist?** Softmax weights sum to 1, so a query with nothing relevant still has to place its weight somewhere. Models learn to place it on early tokens that are visible to every query.
- **Why the first tokens specifically?** In causal attention they are the only tokens visible to all later positions.
- **Does the content of the sink token matter?** No. Their role matters, which is why meaningless tokens work.
- **Why does window attention collapse?** Evicting the sink forces irrelevant values into every output, shifting activations away from the training distribution.
- **What does StreamingLLM keep?** A few initial tokens plus the most recent $W$, with positions assigned by cache slot.
- **Does it extend the usable context?** No. It makes long streaming stable, but evicted information is lost.
- **How can a sink be made explicit?** A dedicated sink token, or a learned per-head logit in the softmax denominator with no value.
- **How do you add a sink logit to flash attention?** Add $e^{b - m}$ to the running sum before normalizing.
- **How would you cache this in a paged system?** Pin the first block, recycle the window blocks.

---

## 12. Optional exercise (small)

1. Write the mask function $\text{visible}(q, kv)$ from section 6.
2. Compute softmax attention on random data with and without a large-score, zero-value sink key and reproduce the table in section 3.
3. Add the learned sink logit to a plain softmax attention function and check that making $b$ very large drives the output toward zero.
4. Check the flash-style version (add $e^{b-m}$ to $l$) against the plain version with `allclose`.

This will be reused as a warm-up when we write the mask in flex attention.
