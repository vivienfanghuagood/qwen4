#!/bin/bash
# 01-download-models.sh — Qwen4-35B-A3B assets from hf-mirror (run on RCC instance)
# Target: /root/qwen4-models/ (~61GB: main Q8_0 60GB + dflash draft 0.43GB + MTP 2GB)
set -euo pipefail
DST=${1:-/root/qwen4-models}
BASE="https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main"
mkdir -p "$DST/Q8_0" "$DST/MTP"
dl() { # dl <repo-path> <out>
  local src="$1" out="$DST/$2"
  [ -s "$out" ] && { echo "skip $out"; return 0; }
  echo "downloading $src ..."
  curl -sL --retry 5 --retry-delay 5 -C - "$BASE/$src" -o "$out"
  ls -la "$out"
}
dl "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
dl "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
# --- merge split GGUF shards into one file (sglang's GGUF reader is single-file) ---
# Format verified 2026-12-22: llama.cpp split (shard1: 911 tensors + full KV;
# shard2: split.no/count KV + per_layer_token_embd.weight). merge_gguf_splits.py
# validated against synthetic split GGUFs (data byte-identical).
# Needs ~122GB free during merge (shards 60GB + merged 60GB); instance disk is
# 100GB requested — CHECK BEFORE MERGING (df). If short: keep shards and use
# the sglang split-read patch path instead (see INTEGRATION-DESIGN.md).
MERGED="$DST/Q8_0/Qwen4-35B-A3B-Q8_0.gguf"
if [ ! -s "$MERGED" ]; then
  FREE_GB=$(df -BG --output=avail "$DST" | tail -1 | tr -dc '0-9')
  if [ "${FREE_GB:-0}" -ge 122 ]; then
    echo "merging shards (${FREE_GB}GB free, shards kept)..."
    python3 "$(dirname "$0")/merge_gguf_splits.py" \
      "$DST/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
      "$DST/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" \
      -o "$MERGED"
  elif [ "${FREE_GB:-0}" -ge 99 ]; then
    echo "merging shards (${FREE_GB}GB free — tight: --delete-copied, peak ~98GB)..."
    python3 "$(dirname "$0")/merge_gguf_splits.py" \
      "$DST/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
      "$DST/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" \
      -o "$MERGED" --delete-copied
  else
    echo "WARNING: only ${FREE_GB}GB free — merge needs ~99GB minimum;"
    echo "keeping shards, use the sglang split-read patch path instead."
    exit 0
  fi
  python3 -c "
from gguf import GGUFReader
r = GGUFReader('$MERGED')
print(f'merged OK: {len(r.tensors)} tensors')
assert len(r.tensors) == 912, 'tensor count mismatch'
"
fi
dl "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"          "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
dl "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"             "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
dl "MTP/graft_mtp.py"                            "MTP/graft_mtp.py"
dl "MTP/README.md"                               "MTP/README.md"
# tokenizer/config: the official HF repo (small files)
HFB="https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main"
for f in config.json tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json; do
  [ -s "$DST/$f" ] || curl -sL --retry 3 "$HFB/$f" -o "$DST/$f" 2>/dev/null || true
done
echo "=== sizes:"; du -sh "$DST" "$DST"/* 2>/dev/null