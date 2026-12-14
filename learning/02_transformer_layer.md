# 2. One transformer layer: residual stream, RMSNorm, MLP

SmolLM2 is 30 identical layers stacked. Same shape, different learned weights. This file explains what happens inside one layer. Attention, the most complex part, gets its own file ([03](03_attention.md)).

## The residual stream: the vector that flows through

Each token's 576-number vector travels through all 30 layers. Layers don't replace it; they **add** to it:

```
x = embedding(token)
for each of the 30 layers:
    x = x + Attention(RMSNorm(x))     # mix in information from earlier tokens
    x = x + MLP(RMSNorm(x))           # process this token's information
logits = embedding_table · RMSNorm(x)
```

This running vector `x` is the **residual stream**. Why add instead of replace?
- **Training works much better.** Each layer only has to learn a small correction, and the training signal flows straight back through the additions to early layers.
- **Each layer reads and writes a shared "workspace":** some numbers carry meaning, some grammar, some position.

### Massive activations

In trained LLMs, a few of the 576 channels grow huge. In SmolLM2 some reach **about 20,000**, while most stay around ±1. The model uses them as internal "switches" (for example, to let attention ignore tokens).

They're harmless in float, but a big problem when converting to integers (see [05](05_quantization.md)).

## RMSNorm: keep the scale under control

Before attention and before the MLP, the vector is **normalized**. It's divided by its root-mean-square size, then multiplied by learned per-channel gains γ:

```
rms = sqrt( (x1² + x2² + … + x576²) / 576  +  ε )        ε = 0.00001, avoids divide-by-zero
y_i = γ_i · x_i / rms
```

So the layer always sees inputs of a predictable size, however big the residual stream has grown. "RMS" is the root-mean-square. Older models used LayerNorm, which also subtracts the mean; RMSNorm skips that step, which is cheaper and works as well.

## The MLP (SwiGLU): per-token processing

Attention moves information *between* tokens. The MLP works on each token *alone*. It's where most of the model's knowledge sits: 75% of each layer's weights. SmolLM2 uses the **SwiGLU** form:

```
gate = W_gate · y      (576 → 1536 numbers)
up   = W_up   · y      (576 → 1536)
h    = SiLU(gate) × up (element by element)
out  = W_down · h      (1536 → 576)
```

- **`W · y` is a matrix-vector product:** each output number is a weighted sum (dot product) of all inputs. Almost all of an LLM's arithmetic is this operation, which is why the chip is mostly multiply-accumulate (MAC) units.
- **SiLU(z) = z / (1 + e^(−z)):** a smooth "mostly pass positives, mostly block negatives" function. Without a non-linear function like this, stacking layers would collapse into one big linear map.
- **The gate:** `SiLU(gate)` decides, per channel, how much of `up` passes through. That's the "gated linear unit" (GLU) part.

## Where the 134.5M parameters are

| Part | Size | Parameters |
|---|---|---|
| Embedding (also the output layer) | 49,152 × 576 | 28.3M |
| Attention per layer: Q, K, V, O | 576×576, 192×576, 192×576, 576×576 | 0.88M |
| MLP per layer: gate, up, down | 3 × 1536×576 | 2.65M |
| RMSNorm gains | 576 per norm, 61 norms | 0.04M |
| **Total**: 30 layers × 3.54M + 28.3M | | **134.5M** |

Each generated token uses every weight once: **~134 million multiply-adds per token**, plus attention over earlier tokens.
