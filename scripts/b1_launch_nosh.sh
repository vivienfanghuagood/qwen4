#!/usr/bin/env bash
# B1 launch: sglang + Quark MXFP4 + DFlash2 + tokenspeed mxfp4_decode_sh MoE (TSW7_MOE_SH=1)
# Reduced max-running-requests + context-length to fit B1 weight duplication in 48GB.
set -uo pipefail
export HIP_VISIBLE_DEVICES=${GPU:-0}
export PYTHONUNBUFFERED=1
export SGLANG_USE_AITER_AR=false
export SGLANG_ROPE_CACHE_FP32=1
export PYTHONPATH=/workspace:${PYTHONPATH:-}
export TS_BF16_GEMV=${TS_BF16_GEMV:-1}
export TSW7_MOE_SH=0
PORT=${PORT:-30000}
MODEL=/root/qwen4-models/Qwen4-35B-A3B-Quark-MXFP4
DRAFT=/workspace/dflash2-draft
cd /root
exec /opt/venv/bin/python -m sglang.launch_server \
  --model-path "$MODEL" \
  --trust-remote-code \
  --decode-attention-backend triton \
  --prefill-attention-backend triton \
  --tp 1 \
  --disable-custom-all-reduce \
  --ple-offload-embedding \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 4096 \
  --context-length 8192 \
  --max-running-requests 8 \
  --mamba-ssm-dtype bfloat16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT" \
  --speculative-dflash-block-size 4 \
  --host 0.0.0.0 --port "$PORT" --admin-api-key profkey123