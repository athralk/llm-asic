# llm-asic

Run a real open-weight LLM, **SmolLM2-135M**, as a chip in simulation, and compare it with the same model in software:
1. **Speed:** tokens per second of the chip (clock speed × cycles per token) against PyTorch and C++ on a laptop.
2. **Correctness:** the chip's output, bit for bit, against an integer golden model; and the golden model against PyTorch.

## Plan

| Step | What | Status |
|---|---|---|
| 1 | C++ golden model: float + integer-only (`gold/`) | done |
| 2 | Check against PyTorch on Windows (`ref/`) | done: float 100%, int8 91.35%, W8A16 95.37% top-1 |
| 3 | Chip architecture: weights in IHP 130 nm SRAM macros, multiply-accumulate tiles | next |
| 4 | RTL + Verilator, checked against `gold trace` bit for bit | |
| 5 | One tile through OpenROAD: area, timing, clock speed | |
| 6 | Report: chip tokens/s vs software, accuracy, bit-exact result | |

## Layout

```
gold/       C++17 golden model (no dependencies); gold/include/intops.hpp = the integer spec
ref/        PyTorch reference script (Windows) and test prompts
learning/   notes explaining the concepts: start at learning/README.md
tools/      fetch_model.sh
models/     downloaded weights (not tracked)
runs/       outputs (not tracked)
```

## Quick start

```bash
tools/fetch_model.sh && make -C gold
./gold/gold quant
./gold/gold gen --mode int "Once upon a time"
./gold/gold compare --ref /mnt/d/LLM_ASIC/ref
```

The Windows side (PyTorch) uses only `D:\LLM_ASIC`.
