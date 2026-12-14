# 3. Attention: how tokens look at each other

The MLP works on one token at a time. **Attention** is the only place where a token gathers information from earlier tokens. It's how "she" can find out it refers to "Lily".

## Query, key, value

From the normalized vector `y`, every token makes three new vectors with three weight matrices:

| Vector | Role | Analogy |
|---|---|---|
| **Query** q = W_q·y | "what am I looking for?" | a search |
| **Key** k = W_k·y | "what do I contain?" | a label on a folder |
| **Value** v = W_v·y | "what I hand over if chosen" | the folder's contents |

For the current token at position `p`:
1. **Score every earlier token t** (and itself): `score_t = q · k_t / √64`. A dot product is large when two vectors point the same way. Dividing by √64 = 8 keeps the scores in a reasonable range.
2. **Softmax** turns the scores into weights that are all positive and sum to 1: `w_t = e^(score_t) / Σ e^(score)`. In practice we subtract the largest score first, so `e^x` never overflows; the result is the same.
3. **Mix the values:** `out = Σ w_t · v_t`. The token receives mostly the values of the tokens it "attended to".
4. **Project back:** `W_o · out` (576 → 576) is added to the residual stream.

**Causal:** a token only looks at itself and *earlier* tokens, never later ones. That's what makes the model a next-token predictor.

## Heads: several attentions at once

The 576 numbers are split into **9 heads of 64**. Each head does its own attention with its own q, k and v, so one head can track grammar while another tracks names. Their outputs are joined back into 576 numbers before W_o.

### Grouped-query attention (GQA)

SmolLM2 has 9 query heads but only **3 key/value heads**. Each K/V head is shared by a group of 3 query heads (query heads 0–2 use K/V head 0, and so on).

So K and V are only 3 × 64 = 192 numbers per token instead of 576. That makes the **KV cache** (below) 3× smaller, with little loss in quality.

## RoPE: telling the model where tokens are

Attention by itself has no idea of order: a set of words, not a sequence. **Rotary position embedding (RoPE)** adds position by *rotating* q and k:
- Take the 64 numbers of a head as 32 pairs: (x₀, x₃₂), (x₁, x₃₃), … SmolLM2 pairs `i` with `i+32`, which is "non-interleaved".
- Rotate pair `i` by the angle `position × θ_i`, where `θ_i = 100000^(−2i/64)`. Early pairs rotate fast, later pairs slowly, like the hands of a clock.

Rotating both q and k means their dot product depends on **how far apart** two tokens are, not on where they are in absolute terms. Our chip stores the cos/sin values as tables (`runs/q/luts/rope_cos.hex`, `rope_sin.hex`).

## The KV cache: don't recompute the past

When generating token 100, the keys and values of tokens 0–99 haven't changed. So we store them in the **KV cache** and compute only the new token's q, k and v.

| | |
|---|---|
| Per token, per layer | 192 key numbers + 192 value numbers |
| Per token, all 30 layers | 11,520 numbers |
| Our 512-token limit, int8 | 5.9 MB of cache |

On the chip, the KV cache is the second user of SRAM after the weights. The work per token also grows with context length, because every new token scores all earlier ones.
