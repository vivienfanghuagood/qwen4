#!/usr/bin/env python3
"""[TSW7-SMALLN-W8A8] R92: W8A8 decode GEMM for small-N dense shapes.

Two in-graph Cijk clusters survive the N>=1024 W4/W8 attach gate and fall
through to rocBLAS Cijk (R89-era CPU+GPU trace, per verify window):
  - QSA index_qk [M,2048]x[640,2048]   ~19.6us x10/win = 0.196ms/win
  - draft conv-proj / attn k+v [M,2048]x[512,2048]  ~17-19us x8-16/win
Both go through UnquantizedLinearMethod.apply() (TSW7_APPLY_DEBUG inventory
2026-12-25 confirms N=512/640 K=2048 unattached), but the attach gate is
N>=1024 so they never get tokenspeed copies.

Microbench (b3_smalln_w4a8_bench.py, GPU0, CUDA graph replay x2000, M=1/4/8):
  N=640: F.linear 12.8us -> w8a8 4.5/5.4/7.2us (2.84/2.39/1.79x), rel 0.0075-0.0088, cos 0.99997
  N=512: F.linear 12.8us -> w8a8 4.3/4.8/6.4us (3.00/2.65/2.01x), rel 0.0069-0.0077, cos 0.99997
  (w4a8 is N>=640-only and coarser, rel 0.06-0.08: index_qk feeds QSA block
   selection, so the int8 W8A8 copy is the accuracy-safe choice here.)

Env-gated: TSW7_SMALLN_W8A8=1 (set in b1_launch.sh). Attach happens in
process_weights_after_loading (pre-capture); routing in apply() takes M=1-16,
prefill M>16 falls through unchanged.

Idempotent. Marker: [TSW7-SMALLN-W8A8]. Backup: *.bak-smallnw8a8.
"""

import os
import py_compile
import shutil
import sys

TARGET = "/root/sglang-verified/python/sglang/srt/layers/quantization/unquant.py"

# --- part 1: module-level global next to the w4a8 one ---
P1_OLD = """_w4a8_decode_fn = None
"""
P1_NEW = """_w4a8_decode_fn = None
_w8a8_decode_fn = None  # [TSW7-SMALLN-W8A8]
"""

# --- part 2: lazy getter after _get_w4a8_decode ---
P2_OLD = """            _w4a8_decode_fn = False
    return _w4a8_decode_fn or None
"""
P2_NEW = '''            _w4a8_decode_fn = False
    return _w4a8_decode_fn or None


def _get_w8a8_decode():
    """[TSW7-SMALLN-W8A8] Lazy import of tokenspeed w8a8_decode: fused int8
    decode GEMM (per-32 fp16 scales, in-kernel act quant). For N in [384,1024)
    dense shapes the N>=1024 W4/W8 gate excludes (QSA index_qk N=640, draft
    conv-proj / attn k+v N=512) they fall through to rocBLAS Cijk (~12.8-19.6us
    in-graph); w8a8 measures 1.8-3.0x faster there (b3_smalln_w4a8_bench.py
    2026-12-25, graph replay, M=1/4/8, rel 0.007-0.009, cos 0.99997).
    Returns (w8a8_decode, w8a8_supported) or None when unavailable."""
    global _w8a8_decode_fn
    if _w8a8_decode_fn is None:
        try:
            import ts_bf16  # shim
            from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8a8_decode import (
                w8a8_decode as _fn, w8a8_supported as _sup,
            )
            _w8a8_decode_fn = (_fn, _sup)
        except Exception:
            _w8a8_decode_fn = False
    return _w8a8_decode_fn or None
'''

# --- part 3: attach block after the W4 attach (in process_weights_after_loading) ---
P3_OLD = """                    _pk, _sc = _q4(_w.contiguous())
                    layer.weight._tsw7_w4 = (_pk, _sc)
                except Exception:
                    pass
        if _is_cpu and _is_cpu_amx_available:
"""
P3_NEW = """                    _pk, _sc = _q4(_w.contiguous())
                    layer.weight._tsw7_w4 = (_pk, _sc)
                except Exception:
                    pass
        # [TSW7-SMALLN-W8A8] attach W8A8 (int8, group=32 fp16 scales) decode
        # copies for the small-N dense shapes the N>=1024 gate excludes (QSA
        # index_qk [640,2048], draft conv-proj / attn k+v [512,2048]); without
        # them those Linears fall through to rocBLAS Cijk. K%256==0 matches
        # w8a8_supported's K constraint. Env-gated; done pre-capture.
        if _os.environ.get("TSW7_SMALLN_W8A8") == "1":
            _w = layer.weight.data
            if (type(_w) is torch.Tensor and _w.dim() == 2
                    and _w.dtype == torch.bfloat16 and _w.is_cuda
                    and 384 <= _w.shape[0] < 1024 and _w.shape[1] % 256 == 0):
                try:
                    import ts_bf16  # shim
                    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as _q32s
                    _qs, _ss = _q32s(_w.contiguous(), 32)
                    layer.weight._tsw7_w8a8 = (_qs, _ss)
                except Exception:
                    pass
        if _is_cpu and _is_cpu_amx_available:
"""

# --- part 4: routing block in apply(), after the W4 block, before bf16m ---
P4_OLD = """                    if x.dim() != 2:
                        _o4 = _o4.view(*x.shape[:-1], layer.weight.shape[0])
                    return _o4
        # [B2a] tokenspeed BF16 GEMV: small-M bf16 projections -> bf16m_decode
"""
P4_NEW = """                    if x.dim() != 2:
                        _o4 = _o4.view(*x.shape[:-1], layer.weight.shape[0])
                    return _o4
        # [TSW7-SMALLN-W8A8] small-N fused decode GEMM (TSW7_SMALLN_W8A8=1):
        # N in [384,1024) shapes (index_qk N=640, draft conv-proj / attn k+v
        # N=512) that the N>=1024 W4/W8 attach excludes; they hit rocBLAS Cijk
        # otherwise. M=1-16 decode/verify window; prefill (M>16) falls through.
        _w8a8 = _get_w8a8_decode()
        if _w8a8 is not None:
            _c8a = getattr(layer.weight, "_tsw7_w8a8", None)
            if _c8a is not None:
                _x8 = x if x.dim() == 2 else x.view(-1, x.shape[-1])
                if (_x8.dtype == torch.bfloat16 and _x8.is_cuda
                        and 1 <= _x8.shape[0] <= 16
                        and _x8.shape[1] == layer.weight.shape[1]
                        and _w8a8[1](_x8.shape[0], layer.weight.shape[0],
                                     layer.weight.shape[1])):
                    _o8 = _w8a8[0](_x8.contiguous(), _c8a[0], _c8a[1])
                    if bias is not None:
                        _o8 = _o8 + bias
                    if x.dim() != 2:
                        _o8 = _o8.view(*x.shape[:-1], layer.weight.shape[0])
                    return _o8
        # [B2a] tokenspeed BF16 GEMV: small-M bf16 projections -> bf16m_decode
"""


def main() -> int:
    if not os.path.exists(TARGET):
        print(f"[TSW7-SMALLN-W8A8] ERROR: {TARGET} not found", file=sys.stderr)
        return 1
    with open(TARGET) as f:
        src = f.read()
    if "[TSW7-SMALLN-W8A8]" in src:
        print("[TSW7-SMALLN-W8A8] already applied, skip")
        return 0
    for name, old, new in (("global", P1_OLD, P1_NEW),
                           ("getter", P2_OLD, P2_NEW),
                           ("attach", P3_OLD, P3_NEW),
                           ("routing", P4_OLD, P4_NEW)):
        if old not in src:
            print(f"[TSW7-SMALLN-W8A8] ERROR: {name} anchor not found (tree drifted?)",
                  file=sys.stderr)
            return 1
    bak = TARGET + ".bak-smallnw8a8"
    if not os.path.exists(bak):
        shutil.copy2(TARGET, bak)
    src = src.replace(P1_OLD, P1_NEW, 1)
    src = src.replace(P2_OLD, P2_NEW, 1)
    src = src.replace(P3_OLD, P3_NEW, 1)
    src = src.replace(P4_OLD, P4_NEW, 1)
    with open(TARGET, "w") as f:
        f.write(src)
    py_compile.compile(TARGET, doraise=True)
    print("[TSW7-SMALLN-W8A8] applied to", TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main())