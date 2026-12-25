#!/usr/bin/env bash
# setup_instance.sh — one-click sglang-main + RDNA3/Qwen4 setup on an RCC instance.
# Idempotent. Runs on the instance (bash /workspace/setup_instance.sh).
set -uo pipefail
SRC=${SRC:-/root/sglang-verified}
P=/workspace
log(){ echo "[setup $(date +%H:%M:%S)] $*"; }

# 1. extract sglang main (tarball: repo deps/ > PVC snapshot > legacy /workspace)
log "extract sglang main -> $SRC"
SD=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TGZ=""
for c in "$SD/deps/sglang-main.tar.gz" "$P/qwen4-flydsl/sglang-work/sglang-main.tar.gz" "$P/sglang-main.tar.gz"; do
  [ -f "$c" ] && { TGZ="$c"; break; }
done
[ -n "$TGZ" ] || { log "FATAL: sglang-main.tar.gz not found"; exit 1; }
log "tarball: $TGZ"
rm -rf "$SRC"; mkdir -p "$SRC"
tar xzf "$TGZ" -C "$SRC" --strip-components=1
test -f "$SRC/python/sglang/srt/models/qwen4_exp.py" || { log "FATAL: qwen4_exp.py missing"; exit 1; }

# 2. remove image sglang (avoid module shadowing; backup kept at /root/sglang-image-backup)
log "remove image sglang"
SP=$(python3 -c 'import site; print(site.getsitepackages()[0])')
[ -d "$SP/sglang" ] && cp -r "$SP/sglang" /root/sglang-image-backup 2>/dev/null
rm -rf "$SP/sglang" "$SP"/sglang-*dist-info "$SP"/sglang.egg-link "$SP"/__editable__*sglang* 2>/dev/null
# disable platform RDNA3 .pth patches (incompatible with main; we apply our own)
for pth in "$SP"/rc_sglang_defaults.pth "$SP"/sglang_radeon_rdna3.pth; do
  [ -f "$pth" ] && mv "$pth" "$pth.disabled" && log "disabled $(basename $pth)"
done

# 3. quark import guard (image aiter lacks aiter.ops.triton.gemm.*; quark MXFP4 unused for Q4 GGUF)
log "patch quark import guard"
python3 - "$SRC/python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4.py" <<'PYEOF'
import sys
p = sys.argv[1]; s = open(p).read()
if '_gemm_a4w4_orig = _per_1x32_f4_quant_hip_orig = shuffle_weight = None' in s:
    print('  quark guard: already patched'); sys.exit(0)
old = '''if _is_hip:
    from aiter import gemm_a4w4 as _gemm_a4w4_orig
    from aiter import per_1x32_f4_quant_hip as _per_1x32_f4_quant_hip_orig
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.gemm.fused.fused_gemm_afp4wfp4_split_cat import (
        fused_gemm_afp4wfp4_split_cat as _fused_gemm_afp4wfp4_split_cat_orig,
    )
    from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4 as _gemm_afp4wfp4_orig
    from aiter.ops.triton.gemm_afp4wfp4_pre_quant_atomic import (
        gemm_afp4wfp4_pre_quant as _gemm_afp4wfp4_pre_quant_orig,
    )
    from aiter.ops.triton.quant import dynamic_mxfp4_quant as _dynamic_mxfp4_quant_orig'''
new = '''if _is_hip:
    try:
        from aiter import gemm_a4w4 as _gemm_a4w4_orig
        from aiter import per_1x32_f4_quant_hip as _per_1x32_f4_quant_hip_orig
        from aiter.ops.shuffle import shuffle_weight
        from aiter.ops.triton.gemm.fused.fused_gemm_afp4wfp4_split_cat import (
            fused_gemm_afp4wfp4_split_cat as _fused_gemm_afp4wfp4_split_cat_orig,
        )
        from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4 as _gemm_afp4wfp4_orig
        from aiter.ops.triton.gemm_afp4wfp4_pre_quant_atomic import (
            gemm_afp4wfp4_pre_quant as _gemm_afp4wfp4_pre_quant_orig,
        )
        from aiter.ops.triton.quant import dynamic_mxfp4_quant as _dynamic_mxfp4_quant_orig
    except ImportError:
        # image aiter lacks aiter.ops.triton.gemm.* — quark MXFP4 unused for Q4 GGUF serving
        _gemm_a4w4_orig = _per_1x32_f4_quant_hip_orig = shuffle_weight = None
        _fused_gemm_afp4wfp4_split_cat_orig = _gemm_afp4wfp4_orig = None
        _gemm_afp4wfp4_pre_quant_orig = _dynamic_mxfp4_quant_orig = None'''
assert old in s, 'quark anchor missing'
open(p, 'w').write(s.replace(old, new))
print('  quark guard: patched')
PYEOF

# 4. gguf ROCm allowlist + tokenizer gate patches
log "patch gguf allowlist + tokenizer gate"
python3 "$P/patch_gguf_allow.py"
python3 "$P/patch_tokenizer_gate.py"

# 5. RDNA3 patches (rope + moe/attention JIT fallbacks)
log "apply RDNA3 patches"
python3 "$P/rdna3/apply_rdna3.py" "$SRC" 2>&1 | tail -3

# 5b. processor patches (GGUF config load + tokenizer backend compat; idempotent)
log "patch processor (gguf config + tokenizer backend)"
python3 "$P/patch_processor_gguf.py" 2>&1 | tail -2 || log "patch_processor_gguf skipped/failed"
python3 "$P/patch_base_processor_tok.py" 2>&1 | tail -2 || log "patch_base_processor_tok skipped/failed"

# 6. transformers upgrade (main needs 5.19.0 for glm5_next etc.)
log "upgrade transformers -> 5.19.0"
pip install -q 'transformers==5.19.0' 2>&1 | tail -1

# 7. install sglang main (--no-deps; keep image torch/rocm) + missing deps
log "install sglang main"
cd "$SRC/python" && pip install -q --no-deps --no-build-isolation -e . 2>&1 | tail -1
pip install -q meteorjson blake3 2>&1 | tail -1

# 8. smoke test
log "smoke test imports"
python3 -c 'from sglang.srt.models.qwen4_exp import EntryClass; print("  qwen4_exp OK")' 2>&1 | grep -vE 'aiter\]' | tail -1
python3 -c 'from sglang.srt.layers.moe.paged_experts import PagedExpertsMoEMethod; print("  paged_experts OK")' 2>&1 | grep -vE 'aiter\]' | tail -1
python3 -c 'from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as S; n=[a.name for a in S]; print("  DFLASH" in n, "FROZEN_KV_MTP" in n)' 2>&1 | grep -vE 'aiter\]' | tail -1
log "SETUP_DONE"
