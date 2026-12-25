#!/usr/bin/env bash
# Start sglang serving Qwen4-35B-A3B UD-Q4_K_M on ONE gfx1100 (48GB) via the
# qwen4_gguf_rocm plugin. Run detached:  setsid nohup bash /workspace/run_q4_server.sh > /root/q4_srv.log 2>&1 &
set -uo pipefail

MODEL="${MODEL:-/root/qwen4-models/UD-Q4_K_M/Qwen4-35B-A3B-Q4_K_M.gguf}"
TOKENIZER="${TOKENIZER:-/workspace/qwen4-sidecar/tokenizer-compat}"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export SGLANG_PLUGINS="${SGLANG_PLUGINS:-qwen4_gguf_rocm}"
export SGLANG_REQUIRED_PLUGINS="${SGLANG_REQUIRED_PLUGINS:-qwen4_gguf_rocm}"
export SGLANG_USE_AITER_AR=false
export SGLANG_ROPE_CACHE_FP32=1

# --- fused MoE decode tiles (sweep 2026-12-23, gfx1100, E=257 I=512 K=2048 Q4_K) ---
# BN1=64/BK1=128/W=4 (plugin defaults) spill registers: M=1 2.1ms/layer, M=64 184ms.
# BN1=32/BK1=64/W=8/S=1: M=1 0.34ms (6.2x), M=64 12.5ms (15x).  STAGES=2 hurts M>=64.
export QWEN4_GGUF_MOE="${QWEN4_GGUF_MOE:-fused}"
export QWEN4_GGUF_MOE_BN1="${QWEN4_GGUF_MOE_BN1:-32}"
export QWEN4_GGUF_MOE_BK1="${QWEN4_GGUF_MOE_BK1:-64}"
export QWEN4_GGUF_MOE_WARPS="${QWEN4_GGUF_MOE_WARPS:-8}"
export QWEN4_GGUF_MOE_STAGES="${QWEN4_GGUF_MOE_STAGES:-1}"
# down (w2) kernel tiles — stage-3 sweep 2026-12-23: BN2=32 BK2=128 best at M=1
# (0.318ms vs 0.342ms default, ~7% MoE decode).
export QWEN4_GGUF_MOE_BN2="${QWEN4_GGUF_MOE_BN2:-32}"
export QWEN4_GGUF_MOE_BK2="${QWEN4_GGUF_MOE_BK2:-128}"
# --- pre-dequantize dense (non-expert) linear layers to bf16 at load time ---------
# dense bf16 matmul (rocBLAS) >> per-element Q4_K dequant gemv/gemm for M>=1.
# 26M elems covers the biggest dense layer (in_proj_qkvz 12288x2048); MoE experts
# are 3D and stay packed (the knob only touches dim==2 weights).
export QWEN4_GGUF_PREDEQUANT_MAX_ELEMS="${QWEN4_GGUF_PREDEQUANT_MAX_ELEMS:-26000000}"

# --- MTP speculative decoding (gfx1100) -------------------------------------------
# NEXTN == EAGLE (reserved alias); Qwen4-Exp ships its NEXTN draft layer (blk.40 +
# nextn.*) inside the target checkpoint, so --speculative-draft-model-path can be
# omitted (speculative_hook.py bundled-draft auto-fill).  topk must stay 1: ROCm
# rejection sampling only supports topk=1.  Rejection sampling auto-enables on HIP.
# Disable with SPEC=0 (e.g. for A/B baselines).
if [ "${SPEC_ALGO:-NEXTN}" = "DFLASH" ]; then
  # Strata's deep speculation: the RadixArk DFlash2 drafter (the same draft
  # family sglang's DFLASH worker targets — cf. test_kimi_k31_b300.py using
  # RadixArk/Kimi-K3.1-Dflash2-Preview).  Draft downloaded to /workspace/dflash2-draft
  # from hf-mirror RadixArk/Qwen4-35B-A3B-Dflash2 (5-layer conv+selector drafter).
  # block-size 8 from the draft config; ROCm: no CUDA draft backend (cutedsl_mla).
  SPEC_FLAGS="--speculative-algorithm DFLASH \
    --speculative-draft-model-path ${DFLASH_DRAFT:-/workspace/dflash2-draft} \
    --speculative-dflash-block-size ${DFLASH_BLOCK:-8}"
elif [ "${SPEC:-1}" != "0" ]; then
  # Official sglang Qwen4 MTP recipe (test/registered/e2e/models/test_qwen4_exp_models.py
  # TestQwen4ExpMTP): NEXTN, 3 steps, topk 1, 4 draft tokens — GSM8K accept length
  # 3.02-3.03 (max 4.0).  (Was 2/3 → accept 2.4; 3/4 is the upstream sweet spot.)
  SPEC_FLAGS="--speculative-algorithm NEXTN \
    --speculative-num-steps ${SPEC_STEPS:-3} \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens ${SPEC_DRAFT:-4}"
else
  SPEC_FLAGS=""
fi

# --- CUDA graph (gfx1100 retest 2026-12-23) ----------------------------------------
# VERIFIED WORKING on gfx1100 (2026-12-23): capture bs=1 in 1.87s, decode
# 13.0 -> 21.7 tok/s (1.67x), ITL 77 -> 46ms, TTFT 242 -> 162ms.  The earlier
# "capture hangs" concern (sglang#30245) does not reproduce on this build.
# Default: capture enabled.  GRAPH=0 falls back to eager.
if [ "${GRAPH:-1}" != "0" ]; then
  GRAPH_FLAGS=""
else
  GRAPH_FLAGS="--disable-decode-cuda-graph"
fi

exec python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --tokenizer-path "$TOKENIZER" \
  --chat-template "${CHAT_TEMPLATE:-/workspace/qwen4-sidecar/chat_template.jinja}" \
  --load-format gguf \
  --quantization gguf \
  --host 127.0.0.1 --port 30000 \
  --tp 1 \
  --disable-custom-all-reduce \
  --decode-attention-backend triton \
  --prefill-attention-backend triton \
  $GRAPH_FLAGS \
  --ple-offload-embedding \
  --admin-api-key "${ADMIN_KEY:-qwen4perf}" \
  --mem-fraction-static "${MEM_FRACTION:-0.80}" \
  --chunked-prefill-size "${CHUNKED:-4096}" \
  --context-length "${CTXLEN:-8192}" \
  --max-running-requests 1 \
  $SPEC_FLAGS \
  "$@"
