# Differential Attention: Revision Notes

> Based on the Differential Transformer paper (Ye et al., Microsoft Research and Tsinghua, 2024), as I remember it. The reparametrization of $\lambda$, the head normalization, the head-count adjustment and the reported results are from memory. Verify against the paper before quoting. The hand example is idealized and built only to show the logic.

---

## 1. The problem: attention noise

Softmax gives every key a **strictly positive** weight, so irrelevant tokens always receive some attention. This is the same budget issue behind attention sinks: weights must sum to 1, so leftover weight has to land somewhere.

In long contexts there are many irrelevant tokens. Each gets a small weight, but the small weights add up and blur the output. The paper calls this **attention noise** and links it to weaker retrieval from long context and more hallucination.

---

## 2. The idea: subtract two attention maps

Project each head's queries and keys to twice the usual width and split them into two halves $Q_1, Q_2$ and $K_1, K_2$. Values are shared.

$$
\text{DiffAttn}(X) = \Big(\ \text{softmax}\!\Big(\tfrac{Q_1 K_1^\top}{\sqrt{d}}\Big) \;-\; \lambda\ \text{softmax}\!\Big(\tfrac{Q_2 K_2^\top}{\sqrt{d}}\Big)\ \Big)\, V
$$

$\lambda$ is a learned scalar. The analogy is **common-mode rejection** in a differential amplifier, or noise-cancelling headphones: noise that shows up in both maps cancels, and what only one map emphasizes survives.

---

## 3. Hand example (idealized)

4 tokens, one query. Only token 0 is relevant. Values $v = [10,\ 3,\ -2,\ 5]$.

- **Map 1:** $[0.55,\ 0.15,\ 0.15,\ 0.15]$. It favors token 0 but spreads noise on the others.
- **Map 2:** $[0.10,\ 0.30,\ 0.30,\ 0.30]$. It learned to put its mass on the noise.
- $\lambda = 0.5$.

| | Weights | Output |
|---|---|---|
| Ordinary attention (map 1) | $[0.55,\ 0.15,\ 0.15,\ 0.15]$ | $5.5 + 0.45 - 0.3 + 0.75 = 6.4$ |
| Differential | $\text{map}_1 - 0.5\cdot\text{map}_2 = [0.50,\ 0,\ 0,\ 0]$ | $5.0$ |

- The ordinary output $6.4$ is pulled away from the true value $10$ by the irrelevant tokens.
- Each softmax sums to 1, so the difference sums to $1 - \lambda = 0.5$. That is why the output is rescaled by $1/(1-\lambda)$, which gives $5.0 \times 2 = 10$.
- Real models cancel only part of the noise; the example shows exact cancellation to make the mechanism visible.

---

## 4. Details of the paper (recollection)

### $\lambda$ is reparametrized

Not a raw number but built from learned vectors:

$$
\lambda = \exp(\lambda_{q_1}\cdot\lambda_{k_1}) - \exp(\lambda_{q_2}\cdot\lambda_{k_2}) + \lambda_{\text{init}}
$$

with $\lambda_{\text{init}}$ increasing with layer depth, as I recall $\lambda_{\text{init}} = 0.8 - 0.6\, e^{-0.3(l-1)}$ for layer $l$ (about 0.2 in the first layer, approaching 0.8 deeper).

### Per-head normalization and rescaling

Each head's output is normalized (a per-head RMSNorm or group norm) after the subtraction and then scaled by $(1 - \lambda_{\text{init}})$. This keeps gradient magnitudes close to a standard Transformer, so existing hyperparameters transfer.

### Head count

I believe the number of heads is halved, since each head now has two query and two key projections, so parameters and FLOPs roughly match a standard Transformer.

---

## 5. Behavior to understand

- **Weights can be negative.** The output is no longer a convex combination of values, so a head can express "push away from this token", not only "attend to it". Ordinary attention can only mix values inside their convex hull.
- **Noise cancellation includes sinks.** Both maps tend to put large weight on the sink tokens, and subtracting cancels that common mass. The paper reports smaller massive activations (recollection), which matters for quantization.
- **Two maps per head.** Cost is roughly two attention computations per head, offset by having half as many heads.

---

## 6. Kernels and compatibility

- **Existing flash attention kernels work unchanged:** run attention on $(Q_1, K_1, V)$ and on $(Q_2, K_2, V)$ and subtract the outputs. No new kernel is required.
- **It does not fit flex attention's two hooks.** Flex modifies scores and masks inside one softmax; differential attention needs two softmaxes. Call flex twice and combine.
- **KV cache:** the two key halves mean a larger cache per head unless heads are halved, as in the paper's parameter-matched setup.
- **Not a drop-in change.** The architecture is trained from scratch. Applying it to a pretrained model would need substantial fine-tuning.

---

## 7. How it relates to other ways of handling attention noise

| Approach | Idea |
|---|---|
| **Attention sinks (learned)** | Give leftover weight a harmless place to go (a sink token, or a per-head sink logit with no value) |
| **Softmax-plus-one** | Add 1 to the softmax denominator so a head can output nearly nothing |
| **Differential attention** | Cancel common-mode noise by subtracting two maps |
| **Sparse / top-$k$ attention** | Zero out low-weight keys entirely |
| **Sigmoid or other non-normalized attention** | Remove the sum-to-1 constraint, so there is no forced budget |

Sinks and softmax-plus-one let a head dump weight. Differential attention removes noise that is shared between two maps. Sparse attention discards the small weights outright.

---

## 8. Status and importance

- A 2024 research architecture. As far as I know it has not become a standard component of major production models.
- It rarely comes up in interviews. If asked, the likely forms are "how can you reduce attention noise?" or "how does this relate to sinks?", and the logic above answers both.
- The math is simple: two softmaxes and a subtraction. It is easier than Gated DeltaNet or Mamba.

---

## 9. One-paragraph summary

Softmax gives every key a positive weight, so in long contexts many irrelevant tokens add up to attention noise. Differential attention computes two softmax maps from split query and key projections and subtracts them, scaled by a learned $\lambda$, so noise common to both maps cancels and the relevant signal stands out. The weights can be negative, the output is rescaled and normalized per head, and standard flash attention kernels can be used twice. It is trained from scratch, costs about two attention maps per head, and is a research idea rather than an established standard.

---

## 10. Interview Q&A

- **What problem does differential attention address?** Attention noise: positive softmax weights on irrelevant tokens that add up in long contexts.
- **How does it work?** Two softmax attention maps from split Q and K, subtracted with a learned $\lambda$, applied to shared $V$.
- **Why does subtraction help?** Noise shared by both maps cancels, like common-mode rejection.
- **Can the weights be negative?** Yes, so the output is not a convex combination of values.
- **Why rescale by $1/(1-\lambda)$ or $(1-\lambda_{\text{init}})$?** Each softmax sums to 1, so the difference sums to $1-\lambda$; the scaling and head normalization keep output magnitude and gradients similar to standard attention.
- **How does it relate to attention sinks?** Both maps put weight on sinks, and subtracting cancels that shared mass; sinks themselves are a symptom of the same sum-to-1 constraint.
- **Does it need a new kernel?** No, two calls to a standard flash attention kernel and a subtraction.
- **Does it fit flex attention?** Not in one call, since it needs two softmaxes.
- **Can I convert a pretrained model?** Not directly; it is trained from scratch or heavily fine-tuned.

---

## 11. Optional exercise (small)

1. Implement ordinary attention and differential attention on a toy input with known noise tokens; reproduce the table in section 3.
2. Check that the differential weights sum to $1 - \lambda$.
3. Show that with $\lambda = 0$ it reduces to ordinary attention.
4. Compare the output when you replace the second map with a uniform distribution, to see the subtraction acting as noise removal.
