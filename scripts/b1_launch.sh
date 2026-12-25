#!/usr/bin/env bash
# B1 launch: sglang + Quark MXFP4 + DFlash2 + tokenspeed mxfp4_decode_sh MoE (TSW7_MOE_SH=1)
# Reduced max-running-requests + context-length to fit B1 weight duplication in 48GB.
set -uo pipefail
export HIP_VISIBLE_DEVICES=${GPU:-0}
export PYTHONUNBUFFERED=1
export SGLANG_USE_AITER_AR=false
export SGLANG_ROPE_CACHE_FP32=1
# TSW7_KERNEL_ROOT: directory containing tokenspeed_kernel_amd/ (default: PVC /workspace)
export PYTHONPATH="${TSW7_KERNEL_ROOT:-/workspace}:${PYTHONPATH:-}"
export TS_BF16_GEMV=${TS_BF16_GEMV:-1}
export TSW7_MOE_SH=${TSW7_MOE_SH:-1}
# [TSW7-DCONF] R103 confidence truncation (tokenspeed TSW7_DCONF port). Draft
# confidence -> joint cumprod -> T_b = 1 + #(joint >= THR); B1 MoE skips rows
# >= T_b (microbench b1_dconf_mtest.py: graph replay, half-trunc saves 30-38%
# per layer) and the verify accept is cut to T_b (cutoff_verify_lens). THR<=0
# disables (bit-identical).
# R103 E2E VERDICT: OFF by default. Width-8 (draft-native) + DCONF 0.3 + MoE-only
# truncation REGRESSED: 144 tok/s / 15.31ms / AL 2.207 vs width-4 baseline 166 /
# 13.55 / 2.27. Fixed width-8 pays per-token cost on ALL categories (dense/hc3/
# gdn/qsa/elemwise scale with width); MoE-only truncation does not offset it, and
# the accept cutoff cut AL. tokenspeed's win (NOTES item 5, replay 16.05->14.1)
# pairs MoE truncation with QSA row skip (dconf_patch3) + ADAPTIVE per-window
# width -- neither ported here. Do not re-enable until those are added.
export TSW7_DCONF=${TSW7_DCONF:-0}
# [R108] Fused Triton RMSNorm for DFlash draft-model norms (11/window eager
# pow+mean+rsqrt+mul+cast chain -> 1 kernel). Marker-gated to draft norms only
# (target untouched). Microbench: bitwise == forward_native 0/532K flips;
# ~12us -> ~2.5us/norm in-graph (~0.10ms/win). TSW7_DRAFT_NORM_TRITON=0 reverts.
export TSW7_DRAFT_NORM_TRITON=${TSW7_DRAFT_NORM_TRITON:-1}
# [B3-route] R88 MoE router fast path: single-launch triton softmax top-k
# (b3_route_bench.py: 28.5 -> 3.7 us/layer, ids identical) + router gate GEMV
# via bf16m (Cijk 20.1 -> ~5 us/layer). Both default on; set =0 to fall back.
export TSW7_TOPK_TRITON=${TSW7_TOPK_TRITON:-1}
export TSW7_ROUTE_GATE=${TSW7_ROUTE_GATE:-1}
export TSW7_GDN_BA_FAST=${TSW7_GDN_BA_FAST:-1}
export TSW7_FC_W4=${TSW7_FC_W4:-1}
# [TSW7-SMALLN-W8A8] R92 W8A8 decode GEMM for small-N dense shapes (QSA index_qk
# [640,2048], draft conv-proj / attn k+v [512,2048]) excluded by the N>=1024 gate.
# Microbench b3_smalln_w4a8_bench.py (graph replay, M=1/4/8): w8a8 1.8-3.0x vs
# Cijk, rel 0.007-0.009, cos 0.99997. Default on; =0 falls back to Cijk.
export TSW7_SMALLN_W8A8=${TSW7_SMALLN_W8A8:-1}
# [TSW7-CONV-BC] R91 conv1d_update BLOCK_N 256->64 (checklist #7 / NOTES:175).
# Microbench b3_conv_bc_ab.py: output bitwise-identical; BC64/128 ~6-10% faster than
# BC256 (standalone kernel). Real in-graph impact smaller (~0.02-0.1ms/win); validate E2E.
export TSW7_CONV_BC=${TSW7_CONV_BC:-64}
# [R93 COMMIT-META] SGLANG_OPT_DFLASH_COMMIT_METADATA=1: upstream K31-preset opt (off by
# default here). Replaces the ~15-op eager mamba-commit branch (dflash_worker_v2.py:3209-3229:
# commit_lens.to/int64, //interval, clamp, &, where, full_like) with ONE fused Triton kernel
# _prepare_dflash_mamba_commit (kernels/ops/speculative/dflash.py:38). Equivalence requires
# post=pre+commit, which holds: new_seq_lens=prefix_lens+accept_lens (:3461), prefix_lens=
# batch.seq_lens=seq_lens_pre_verify (:3861/:4292). Microbench b3_commit_meta_test.py: 96/96
# bitwise-identical (int32/int64 x iv x bs + edge cases); host 75.4->21.3us/call (-54us/win).
# Attacks the host-gap item (largest gap: 2.46 vs tokenspeed 0.2). Default on; =0 to roll back.
export SGLANG_OPT_DFLASH_COMMIT_METADATA=${SGLANG_OPT_DFLASH_COMMIT_METADATA:-1}
# [R95 REUSE-STAGED] SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS=1: upstream K31-preset opt
# (off by default here; _with_amd_k31 gate, K31/mono unset). environ.py:2094 documents it
# "bit-identical": (a) VerifyTrackIndices.set_from_reqs (spec_utils.py) reuses the last
# verify's mamba_track_indices while req_pool_indices/mapping are identity-equal, track
# positions unchanged and tensor versions unchanged — skips the per-window async_h2d +
# clamp/gather/where (schedule_batch.py:167/192). Track positions only move every
# mamba_track_interval=256 tokens, so reuse hits most windows. (b) _restage_skip drops the
# replay-time input_ids/positions copies the pre-planned load_batch already made, guarded by
# _restage_is_redundant (identity+value signature, decode_cuda_graph_runner.py:1928). Both
# fall back to the full path on any guard miss. Attacks the host-gap item (largest gap).
# Default on; =0 to roll back.
export SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS=${SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS:-1}
# R90 apply() shape inventory debug (unquant.py hook); collection done, default off.
export TSW7_APPLY_DEBUG=${TSW7_APPLY_DEBUG:-0}
# TSW7 SELFINV+CODEWARM+DLC: cold-code fix (weights evict kernel code from L2/MALL).
# tokenspeed NOTES:330 -> 13.3->11.5 ms/window (last big step). SELFINV prologue is the
# CODEWARM anchor (s_dcache_inv + s_waitcnt lgkmcnt(0)); DLC=2 = weights-only (slc dlc).
# aqlpatch (drop CP acquire) NOT applied yet -> SELFINV prologue is redundant-but-safe here.
export TSW7_SELFINV=${TSW7_SELFINV:-1}
export TSW7_CODEWARM=${TSW7_CODEWARM:-1}
export TSW7_DLC=${TSW7_DLC:-2}
export TSW7_DLC_RE=${TSW7_DLC_RE:-w4a8f|w8a8f|moe_gu2s|moe_down2s|hc3|bf16m|w8_decode|_fwd_folded|_vocab_shard}
# Triton cache key does NOT capture compiler patches -> use a dedicated dir so patched
# kernels recompile (baseline cache kept for rollback). Clear this dir to force recompile.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/root/.triton/cache-tsw7-cw}
# aqlpatch (rocprofiler-sdk tool): drops the CP-side AQL acquire for kernels whose code
# starts with the SELFINV invalidate sequence (AQLP_MODE=3). The other half of SELFINV
# (NOTES:150) -> ~1us/dispatch x ~800 kernels. Safe with SELFINV prologue (self-invalidate).
# Set ROCP_TOOL_LIBRARIES= (empty) to disable. AQLP_VERBOSE=1 logs install + atexit counters.
export ROCP_TOOL_LIBRARIES=${ROCP_TOOL_LIBRARIES-/workspace/qwen4-flydsl/patches/libaqlpatch.so}
export AQLP_MODE=${AQLP_MODE:-3}
export AQLP_VERBOSE=${AQLP_VERBOSE:-1}
# With ROCP_TOOL_LIBRARIES set, EVERY ROCm tool that loads rocprofiler-register (incl. the
# rocminfo probe sglang runs for GPU mem capacity) tries to load the tool libs and FATAL-aborts
# if it can't resolve librocprofiler-sdk.so. torch bundles it; expose via LD_LIBRARY_PATH so
# rocminfo/rocm-smi/etc. resolve it instead of aborting (verified: rocminfo exit 0, 377 lines).
VENV=${VENV:-/opt/venv}
SP=$($VENV/bin/python -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null)
export LD_LIBRARY_PATH=${SP:-$VENV/lib/python3.12/site-packages}/torch/lib:${LD_LIBRARY_PATH:-}
PORT=${PORT:-30000}
MODEL=${MODEL_DIR:-/root/qwen4-models/Qwen4-35B-A3B-Quark-MXFP4}
DRAFT=${DRAFT_DIR:-/workspace/dflash2-draft}
cd /root
exec $VENV/bin/python -m sglang.launch_server \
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
  --speculative-dflash-block-size ${TS_B1_BS:-4} \
  --host 0.0.0.0 --port "$PORT" --admin-api-key profkey123
