#!/bin/bash
# 03-launch-qwen4.sh — launch Qwen4-35B-A3B on sglang with strata-style optimizations
# (DFLASH spec decode + int8 KV + paged experts + RDNA3 enablement)
# Usage: bash 03-launch-qwen4.sh [extra sglang args...]
# Logs: /root/qwen4-launch.log ; API: http://127.0.0.1:30000/v1
set -euo pipefail
M=${M:-/root/qwen4-models}
PORT=${PORT:-30000}
# --- model path: try single-file GGUF first, else dir of shards (agent verifies) ---
MODEL="$M/Q8_0/Qwen4-35B-A3B-Q8_0.gguf"
[ -s "$MODEL" ] || MODEL="$M/Q8_0"   # merged or dir — sglang GGUF loader decides
DRAFT="$M/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

export SGLANG_ROPE_CACHE_FP32=1 HF_HUB_OFFLINE=1
exec python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --tokenizer-path "$M" \
  --host 127.0.0.1 --port "$PORT" \
  --kv-cache-dtype int8 \
  --enable-paged-experts \
  --paged-experts-num-resident auto \
  --paged-experts-host-memory-gb 40 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model "$DRAFT" \
  --speculative-num-steps 6 \
  --decode-attention-backend triton --prefill-attention-backend triton \
  --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 16384 \
  "$@" 2>&1 | tee /root/qwen4-launch.log