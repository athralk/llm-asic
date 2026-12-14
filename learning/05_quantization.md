# 5. Quantization: from float math to integer math

The model was trained in floating point (bf16/fp32). Our chip computes with **integers**.

**Quantization** means representing each number as a small integer times a scale factor, then doing as much of the arithmetic as possible on the integers.

## Why integers on the chip

| Reason | Detail |
|---|---|
| **Bit-exact checking** | Integer addition gives the same answer in any order. Float addition rounds at every step, so `(a+b)+c` and `a+(b+c)` can differ. The chip adds in parallel trees; software adds in loops. With integers they still agree exactly. |
| **Area** | An 8-bit integer multiply-add is several times smaller than a floating-point one, mainly because float addition needs exponent alignment, normalization and rounding. |
| **Memory** | int8 weights take half the space of bf16: 135 MB for the whole model. |

## The basic idea: integer × scale

To store a group of real numbers as int8 (−127…127):

```
scale = max |x| / 127              e.g. numbers up to 0.5  →  scale = 0.00394
q     = round(x / scale)           0.31 → 79,  −0.02 → −5
x    ≈ q × scale                   79 × 0.00394 = 0.311
```

The rounding error is at most half a step (scale/2). The **bigger the largest value, the coarser the steps for every value in the group.**

### Where each scale lives

| What | Scale granularity | Why |
|---|---|---|
| **Weights** | One scale per **output row** of each matrix | Fixed after training, so computed once, offline |
| **Activations** (vectors between layers) | One scale per **vector, per token**, computed on the fly | They change with every token |

A matrix-vector product then becomes cheap integer work: `acc = Σ w_q × x_q` (exact integers), and only the result is multiplied by `row_scale × vector_scale`.

### Notation: W8A8, W8A16

- **W** = bits for weights, **A** = bits for activations.
- W8A8 means int8 weights and int8 activations.
- W8A16 keeps int8 weights (same memory) but carries activations as int16 (±32,767). That's finer steps and fewer errors, but needs 8×16-bit multipliers.

## Fixed point: fractions without floats

Some values (the residual stream, intermediate results) are kept as **fixed point**: an integer with an agreed number of fractional bits F. `real = integer / 2^F`.

Our residual uses F = 14, so the integer 16,384 means 1.0. F was picked by **calibration**:
- run the float model on sample text;
- find the largest residual value (≈ 20,155);
- choose F so that number still fits in 32 bits with headroom.

Even the scale factors are integers: a 16-bit mantissa and a power-of-two exponent (`m × 2^e`). Then **no floating point exists anywhere in the integer model.**

## The outlier problem: why int8 lost 9% of answers

Remember the massive activations ([02](02_transformer_layer.md)): a few channels near 20,000 while most are near 1. With **one scale per vector**, the outlier sets the scale, and every normal value is rounded to almost nothing.

That's why int8 activations gave only 91.35% top-1 agreement. Our per-site test showed **where** it hurts most:

| int16 activations at | Top-1 | KL | Perplexity |
|---|---|---|---|
| nowhere (W8A8) | 91.35% | 0.256 | 3.42 |
| RMSNorm outputs only | 92.46% | 0.075 | 2.79 |
| everywhere (W8A16) | **95.37%** | **0.027** | **2.61** |

Known fixes, still open for our chip:
- **int16 activations** (W8A16): the simple fix.
- **SmoothQuant:** offline, divide the outlier channels by a factor and multiply the next weights by it. The math is unchanged, the activations become easy to quantize, and the chip can stay int8.
- **Finer weight scales:** one scale per group of 64 weights instead of per row.

## Non-linear functions without floats

`e^x` (softmax), `1/√x` (RMSNorm), SiLU and sin/cos (RoPE) become **lookup tables** plus integer shifts. The tables are small and fixed, so on the chip they're hard-wired: the one place where "baking constants into silicon" makes sense.

| Function | Table |
|---|---|
| 1/√x | 768 entries |
| 2^x | 256 entries; e^x = 2^(x·log₂e) |
| sigmoid | 2,048 entries |
| RoPE cos and sin | 512 positions × 32 entries each |
