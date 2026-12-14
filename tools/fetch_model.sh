#!/usr/bin/env bash
# Download SmolLM2-135M from Hugging Face into models/SmolLM2-135M/.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=models/SmolLM2-135M
mkdir -p "$dest"
base=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main
for f in config.json model.safetensors tokenizer.json tokenizer_config.json \
         special_tokens_map.json generation_config.json; do
  [ -s "$dest/$f" ] || curl -fL --retry 3 -o "$dest/$f" "$base/$f"
done
sha256sum "$dest"/* > "$dest/SHA256SUMS"
ls -la "$dest"
