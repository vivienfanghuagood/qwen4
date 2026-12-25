#!/usr/bin/env bash
# Launch Qwen4-35B-A3B UD-Q4_K_M on ONE gfx1100 (48 GB) inside the RCC instance,
# using the pluggable qwen4_gguf_rocm sglang plugin (GGUF name map + weights
# iterator + Triton GGUF quant methods for ROCm).
#
#   HIP_VISIBLE_DEVICES=0 bash /workspace/launch_q4_v2.sh            # full server
#   LOAD_ONLY=1 bash /workspace/launch_q4_v2.sh                      # Engine load + 8 tokens
#
# Tunables at the bottom; keep the "known-good for gfx1100" flags:
#   triton attention backends (aiter is CDNA-only), no decode cuda graph
#   (sglang#30245 hangs on gfx1100), no custom all-reduce (aiter JIT fails).
set -euo pipefail

MODEL="${MODEL:-/root/qwen4-models/UD-Q4_K_M/Qwen4-35B-A3B-Q4_K_M.gguf}"
TOKENIZER="${TOKENIZER:-/workspace/qwen4-sidecar/tokenizer-compat}"
LOG="${LOG:-/root/qwen4-launch-v2.log}"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export SGLANG_PLUGINS="${SGLANG_PLUGINS:-qwen4_gguf_rocm}"
export SGLANG_REQUIRED_PLUGINS="${SGLANG_REQUIRED_PLUGINS:-qwen4_gguf_rocm}"
export SGLANG_USE_AITER_AR=false
export SGLANG_ROPE_CACHE_FP32=1

EXTRA="${EXTRA:-}"

if [ "${LOAD_ONLY:-0}" = "1" ]; then
  exec python3 /workspace/loadtest_q4.py "$MODEL" "$TOKENIZER"
fi

python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --tokenizer-path "$TOKENIZER" \
  --load-format gguf \
  --quantization gguf \
  --host 127.0.0.1 --port 30000 \
  --tp 1 \
  --disable-custom-all-reduce \
  --decode-attention-backend triton \
  --prefill-attention-backend triton \
  --disable-decode-cuda-graph \
  --mem-fraction-static "${MEM_FRACTION:-0.82}" \
  --chunked-prefill-size "${CHUNKED:-8192}" \
  --context-length "${CTXLEN:-16384}" \
  --max-running-requests 1 \
  $EXTRA 2>&1 | tee "$LOG"
