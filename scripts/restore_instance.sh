#!/usr/bin/env bash
# restore_instance.sh — one-command recovery of a fresh RCC sglang instance to
# the B1+B2a+B3-w8+B3-w4-lm state (all patches + model + servers).
# Run on the instance after `rcc instance create ... --use-pvc`:
#   setsid nohup bash /workspace/restore_instance.sh > /root/restore.log 2>&1 < /dev/null &
# Idempotent: completed steps are skipped/reported. PVC (/workspace) holds all
# patch scripts, the triton_kernels tgz, b1_launch.sh, and the components.
set -uo pipefail
P=/workspace
V=/opt/venv/bin
# Repo root (this script lives at <repo>/scripts/). Every dependency resolves
# repo-first and falls back to the persistent PVC working copies, so the repo
# is self-contained when the PVC is mounted.
REPO=$(cd "$(dirname "$0")/.." && pwd)
# Resolve a patch script by basename: repo copies first (patches/{base,b3,b4,
# triton}), then the PVC working copies (/workspace/qwen4-flydsl[/patches]).
psrc(){ local n="$1" r
  for r in "$REPO/patches/base/$n" "$REPO/patches/b3/$n" "$REPO/patches/b4/$n" \
           "$REPO/patches/triton/$n" "$P/qwen4-flydsl/$n" "$P/qwen4-flydsl/patches/$n"; do
    [ -f "$r" ] && { echo "$r"; return; }
  done; echo "$P/qwen4-flydsl/$n"; }
log(){ echo "[restore $(date +%H:%M:%S)] $*"; }

# 0. model download first (background; longest pole ~18min @ ~60MB/s)
M=/root/qwen4-models/Qwen4-35B-A3B-Quark-MXFP4
if [ ! -f "$M/config.json" ]; then
  $V/pip install -q modelscope 2>/dev/null || true
  mkdir -p "$M"
  setsid nohup $V/python -c "from modelscope import snapshot_download; snapshot_download('amd/Qwen4-35B-A3B-Quark-MXFP4', local_dir='$M'); print('MODEL_DONE')" > /root/dl_model.log 2>&1 < /dev/null &
  log "model download started (bg) -> /root/dl_model.log"
else
  log "model present ($M)"
fi

# 1. sglang tree + base patches (quark guard, gguf allowlist, transformers, pip -e)
log "setup_instance.sh"
bash "$REPO/instance-payload/setup_instance.sh" 2>&1 | tail -3

# 2. triton_kernels (owner-provided c69c3a95) + b_microblock_size sed fix
# NOTE: the tgz lives under tokenspeed-ref/ (persistent), not /workspace/ directly.
log "triton_kernels install"
TKTG="$REPO/deps/triton_kernels-c69c3a95.tgz"; [ -f "$TKTG" ] || TKTG="$P/tokenspeed-ref/triton_kernels-c69c3a95.tgz"
cd /tmp && tar xzf "$TKTG" 2>/dev/null
$V/pip install -q --no-deps /tmp/triton_kernels*/ 2>&1 | tail -1
F=/root/sglang-verified/python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py
sed -i '/b_microblock_size=OCP_MX_BLOCK_SIZE,/d' "$F"
log "triton_kernels done (b_microblock_size removed)"

# 2b. Runtime kernel deps. tokenspeed_kernel_amd (AMD decode kernels the hooks
# import: w4a8/w8/w8a8/bf16m/hc3/hc_mix _decode) must sit at /workspace because
# b1_launch.sh exports PYTHONPATH=/workspace. The tokenspeed_triton->triton
# import shim must be registered in site-packages (vendor tokenspeed-triton
# fails dual-module resolution inside the server process). Both ship in the
# repo's deps/; steps are idempotent.
log "stage tokenspeed_kernel_amd + triton shim"
if [ ! -d /workspace/tokenspeed_kernel_amd ]; then
  cp -r "$REPO/deps/tokenspeed_kernel_amd" /workspace/ && log "  staged /workspace/tokenspeed_kernel_amd"
fi
SP=$($V/python -c 'import site; print(site.getsitepackages()[0])')
[ -f "$SP/_tokenspeed_shim.py" ] || cp "$REPO/deps/_tokenspeed_shim.py" "$SP/"
[ -f "$SP/zz_tokenspeed_shim.pth" ] || echo "import _tokenspeed_shim" > "$SP/zz_tokenspeed_shim.pth"
log "kernel library + shim ready"

# 3. B patches in dependency order (b2a before b3-dense-w8: anchor dependency)
for p in b1_patch_sglang.py b1_patch_sglang2.py b1_patch_qwen2moe.py \
         b1_patch_gfx1100_kernels.py b1_patch_b2a.py b3_patch_dense_w8.py b3_patch_lm_w4.py b3_patch_hc_mix_w8.py b3_patch_draft_lm_w4.py b3_patch_gdn_ba_fuse_apply.py b3_patch_hc3_integration_apply.py b3_patch_graph_time_apply.py b3_patch_qsa_stream_apply.py b3_patch_kvfp4_fuse_apply.py b3_patch_route_apply.py b3_patch_fc_w4_apply.py b3_patch_conv_bc_apply.py b3_patch_smalln_w8a8_apply.py b4_patch_draft_norm_triton.py; do
  log "patch $p"
  $V/python "$(psrc "$p")" 2>&1 | tail -1
done

# 3b. triton compiler patches: SELFINV prologue + CODEWARM + DLC (cold-code fix, NOTES:330).
# Idempotent (each skips if its TSW7_ marker is present). Order matters: dlc BEFORE codewarm
# (both anchor on "target_features = []"; codewarm breaks that contiguity). SELFINV prologue
# is the CODEWARM anchor AND the aqlpatch (3c) marker it scans for.
log "triton compiler patches (selfinv/codewarm/dlc)"
TC=/opt/venv/lib/python3.12/site-packages/triton/backends/amd/compiler.py
$V/python "$(psrc selfinv_patch.py)" "$TC" "$REPO/patches/triton/compiler.py.pre-selfinv" 2>&1 | tail -1
$V/python "$(psrc dlc_patch.py)" "$TC" 2>&1 | tail -1
$V/python "$(psrc codewarm_patch.py)" "$TC" 2>&1 | tail -1

# 3c. aqlpatch.so (rocprofiler-sdk tool): drops the CP AQL acquire for SELFINV kernels (NOTES:150).
# Idempotent: rebuild only if the .so is missing. Needs the ROCm headers (inc/ quirk -> aqlinc tree).
# The .so must live at the PVC path: b1_launch.sh loads it via ROCP_TOOL_LIBRARIES.
QP="$P/qwen4-flydsl/patches"
AQLSRC="$QP/aqlpatch.cpp"; [ -f "$REPO/patches/triton/aqlpatch.cpp" ] && AQLSRC="$REPO/patches/triton/aqlpatch.cpp"
if [ ! -f "$QP/libaqlpatch.so" ]; then
  log "build libaqlpatch.so"
  B="$QP/aqlinc"; mkdir -p "$B"
  ln -sfn /opt/rocm-7.2.4/include/hsa "$B/hsa"; ln -sfn /opt/rocm-7.2.4/include/rocprofiler-sdk "$B/rocprofiler-sdk"
  ln -sfn /opt/rocm-7.2.4/include/hsakmt "$B/hsakmt"; ln -sfn hsa "$B/inc"
  g++ -shared -fPIC -O2 -std=c++17 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -I"$B" -I/opt/rocm-7.2.4/include \
    "$AQLSRC" -o "$QP/libaqlpatch.so" -ldl 2>&1 | tail -2
fi

# 4. wait for model (up to 30min)
log "waiting for model download..."
for i in $(seq 1 120); do
  grep -q MODEL_DONE /root/dl_model.log 2>/dev/null && { log "model ready"; break; }
  [ $i -eq 120 ] && log "WARN: model not ready after 30min (servers may fail to load)"
  sleep 15
done

# 5. launch B1 (GPU0:30000, all opts on). Baseline is now a reference FILE
# (ref/kl-ref.jsonl), NOT a resident GPU1 server -- GPU1 is strata, never touch.
# Safe stop: kill real python sglang server process groups only. NO `pkill -f`
# (a pattern also matches this script's own bash wrapper and kills the round;
# AGENTS.md forbids pkill -f <pattern>). See server_stop.sh.
for _spid in $(pgrep -f "python -m sglang.launch_server" 2>/dev/null); do
  _cmd=$(tr '\0' ' ' < /proc/$_spid/cmdline 2>/dev/null)
  case "$_cmd" in bash*|sh*) continue ;; esac
  case "$_cmd" in
    *python*sglang.launch_server*)
      _pgid=$(ps -o pgid= -p $_spid 2>/dev/null | tr -d ' ')
      [ -n "$_pgid" ] && kill -9 -$_pgid 2>/dev/null ;;
  esac
done
sleep 3
rm -rf /opt/venv/lib/python3.12/site-packages/aiter/jit/build/* 2>/dev/null
cd "$P/qwen4-flydsl" 2>/dev/null || cd "$REPO/scripts"
# Launch via the launch_b1.sh wrapper (sets TSW7_DENSE_W8=0 — +12% on local gfx1100,
# plus DENSE_W4/LM_W4/HC_MIX_W8/HC3/MOE_SWAP/DRAFT_LM_W4 — then execs b1_launch.sh).
# The old inline `TSW7_DENSE_W8=1 ... b1_launch.sh` was stale: w8_decode INT8 GEMV is
# SLOWER than the rocBLAS bf16 fallthrough for dense q/o on LOCAL gfx1100 (see launch_b1.sh).
nohup bash launch_b1.sh > b1_server.log 2>&1 &
# Baseline accuracy reference is now a FILE (ref/kl-ref.jsonl), generated once on
# GPU0 by extract_ref.py against an all-TSW7-off launch. It is NOT a resident
# GPU1 server: GPU1 is strata and must never be touched (AGENTS.md). See numcmp.py.
log "B1 launching — poll b1_server.log for 'fired up'"
log RESTORE_DONE
