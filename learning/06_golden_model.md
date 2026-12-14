# 6. The golden model

## What "golden model" means

In chip design, a **golden model** is a trusted software version of what the hardware must compute. The hardware is tested by comparing it with the golden model. If they ever differ, the hardware has a bug.

Ours is a C++ program, `gold/`. It's the **specification** of our LLM chip, written as runnable code.

## Two models inside one tool

| Model | Arithmetic | Job |
|---|---|---|
| **Float model** (`model_float.cpp`) | fp32, like PyTorch | Proves our C++ understands SmolLM2 correctly: it must match PyTorch |
| **Integer model** (`model_int.cpp`) | Integers only | **The** golden model: exactly what the chip computes, bit for bit |

Why both? With only the integer model, a mismatch against PyTorch could be either a bug or quantization error. The float model rules out bugs first (it matches PyTorch to 0.0004), so any remaining difference in the integer model is quantization.

## How it was built and checked

```
SmolLM2 weights (bf16) ──► C++ float model ──── vs PyTorch (Windows): 100% match ✓
        │
        └─► gold quant: calibrate + int8 weights + scales + lookup tables ──► runs/q/
                                  │
                                  └─► C++ integer model ── vs PyTorch: 91.35% (W8A8) / 95.37% (W8A16)
                                            │
                                            └─► (next) chip RTL in Verilator ── must match bit for bit
```

## The rulebook: `gold/include/intops.hpp`

Every integer operation of the model is a small function in this one file, and the RTL will implement the same functions. Examples:

| Function | What it does |
|---|---|
| `quantize` | Vector → int8 or int16, plus scale `{m, e}`. Exact rule: find the max, normalize to 16 bits, one integer division, then multiply and shift. |
| `linear_out` | One output of a matrix-vector product: `acc × weight_scale × vector_scale`, then a rounded shift |
| `rmsnorm_q` | Sum of squares (128-bit), 1/√ from a table. The 1/rms factor only enters the scale. |
| `rope_q` | Rotation using Q14 cos/sin tables |
| `score_q`, `softmax_exp`, `attend_values` | Attention scores, then e^x via 2^x tables, then the weighted sum of values |
| `silu_q` | SiLU via the sigmoid table |
| `rshr` | **The** rounding rule (round half up), used everywhere |

Every rounding, every bit width and every overflow case is defined. That's what makes "bit-exact" possible: there is exactly one right answer.

## What it produces for the chip

| Output | Use |
|---|---|
| `runs/q/model.q` | All int8 weights and their scales. Later converted to SRAM contents. |
| `runs/q/luts/*.hex` | The lookup tables, in the format Verilog's `$readmemh` loads |
| `gold trace` | A file with every intermediate vector, named like `t5.L12.q` (token 5, layer 12, the query vector). The Verilator testbench compares the RTL against these names, so a mismatch points straight to the step that's wrong. |

## Commands

```bash
make -C gold                                  # build
./gold/gold quant [--a16 all]                 # make the integer model (int16 activations optional)
./gold/gold gen --mode int "Once upon a time" # write text with the integer model
./gold/gold compare --ref /mnt/d/LLM_ASIC/ref # check against PyTorch
./gold/gold trace --out runs/trace.bin "Hi"   # dump every intermediate for the RTL
./gold/gold bench --threads-list 1,8          # speed
```

## Speed on this laptop (decode, one stream)

| Engine | Tokens/s |
|---|---|
| Golden integer model, 8 threads | 93 |
| Golden float model, 8 threads | 35 |
| PyTorch, RTX 4060 GPU | 24 (slowed by Python overhead per token) |
| PyTorch, CPU | 12 |
