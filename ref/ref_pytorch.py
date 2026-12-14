"""PyTorch reference run of SmolLM2-135M (Windows side). All files stay under D:\\LLM_ASIC.

  python ref_pytorch.py --model D:\\LLM_ASIC\\SmolLM2-135M --prompts D:\\LLM_ASIC\\prompts.txt --out D:\\LLM_ASIC\\ref
  python ref_pytorch.py --model ... --bench --out D:\\LLM_ASIC\\ref     (decode tokens/s, CPU and CUDA)

Reference run: CPU, float32, eager attention, greedy decoding. For every prompt it saves the token ids
(prompt + generated), the logits at every position of one teacher-forced pass, and, for prompt 0, the
residual stream after the embedding, after every layer and after the final norm.
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_dir, device):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="eager")
    return tok, model.to(device).eval()


def reference(args):
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    tok, model = load(args.model, "cpu")
    prompts = [l.rstrip("\n") for l in open(args.prompts, encoding="utf-8") if l.strip()]
    os.makedirs(args.out, exist_ok=True)
    meta = {"vocab": model.config.vocab_size, "dim": model.config.hidden_size, "prompts": []}
    f_ids = open(os.path.join(args.out, "ids.bin"), "wb")
    f_log = open(os.path.join(args.out, "logits.bin"), "wb")
    texts = []
    with torch.no_grad():
        for i, p in enumerate(prompts):
            enc = tok(p, return_tensors="pt", add_special_tokens=False)
            P = enc.input_ids.shape[1]
            out = model.generate(**enc, max_new_tokens=args.n, min_new_tokens=args.n, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            ids = out[0]
            hidden = []
            hooks = []
            if i == 0:
                hooks.append(model.model.embed_tokens.register_forward_hook(lambda m, a, o: hidden.append(o[0])))
                for layer in model.model.layers:
                    hooks.append(layer.register_forward_hook(
                        lambda m, a, o: hidden.append((o[0] if isinstance(o, tuple) else o)[0])))
                hooks.append(model.model.norm.register_forward_hook(lambda m, a, o: hidden.append(o[0])))
            logits = model(ids[None]).logits[0].float()
            for h in hooks:
                h.remove()
            f_ids.write(ids.to(torch.int32).numpy().tobytes())
            f_log.write(logits.contiguous().numpy().tobytes())
            meta["prompts"].append({"prompt_len": P, "total_len": int(ids.shape[0]), "prompt": p,
                                    "prompt_ids": ids[:P].tolist()})
            texts.append(tok.decode(ids))
            if i == 0:
                with open(os.path.join(args.out, "hidden.bin"), "wb") as fh:
                    for h in hidden:
                        fh.write(h.float().contiguous().numpy().tobytes())
                meta["hidden_count"] = len(hidden)
            print(f"prompt {i}: {P} + {ids.shape[0] - P} tokens")
    f_ids.close(); f_log.close()
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(args.out, "text.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n=====\n\n".join(texts))


def bench(args):
    results = []
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        tok, model = load(args.model, dev)
        enc = tok("Once upon a time", return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.no_grad():
            model.generate(**enc, max_new_tokens=8, min_new_tokens=8, do_sample=False, pad_token_id=0)  # warm-up
            best = 0.0
            for _ in range(3):
                if dev == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter()
                model.generate(**enc, max_new_tokens=args.n, min_new_tokens=args.n, do_sample=False, pad_token_id=0)
                if dev == "cuda": torch.cuda.synchronize()
                best = max(best, args.n / (time.perf_counter() - t0))
        r = {"engine": f"pytorch-{dev}-fp32", "threads": torch.get_num_threads() if dev == "cpu" else None,
             "new_tokens": args.n, "decode_tok_s": round(best, 1),
             "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}
        print(json.dumps(r))
        results.append(r)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bench_pytorch.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.bench:
        a.n = 128 if a.n == 64 else a.n
        bench(a)
    else:
        reference(a)
