# Learning notes

The concepts behind this project, in reading order. Each file builds on the one before.

| # | File | What you learn |
|---|---|---|
| 1 | [01_tokens_and_embeddings.md](01_tokens_and_embeddings.md) | How text becomes numbers: tokenizer, BPE, embedding table |
| 2 | [02_transformer_layer.md](02_transformer_layer.md) | What one of SmolLM2's 30 layers does: residual stream, RMSNorm, MLP |
| 3 | [03_attention.md](03_attention.md) | How tokens look at each other: Q/K/V, heads, RoPE, KV cache |
| 4 | [04_generation_and_metrics.md](04_generation_and_metrics.md) | How the model writes text, and how we measure "same answer" |
| 5 | [05_quantization.md](05_quantization.md) | Turning float math into integer math for a chip |
| 6 | [06_golden_model.md](06_golden_model.md) | What our C++ golden model is, how it works, how we checked it |

The model throughout is **SmolLM2-135M** (Hugging Face, Apache 2.0). Its numbers:

| | |
|---|---|
| Parameters | 134.5 million |
| Vocabulary | 49,152 tokens |
| Vector width (hidden size) | 576 |
| Layers | 30 |
| Attention heads | 9 query heads, 3 key/value heads, 64 numbers each |
| MLP width | 1,536 |
| Architecture | Llama: RMSNorm, RoPE, SwiGLU, grouped-query attention |
