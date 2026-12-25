#!/usr/bin/env python3
"""b1_patch_b2a.py — re-apply the B2a dense BF16 GEMV routing patch to
UnquantizedLinearMethod.apply (lost in the 2026-12-24 instance rebuild;
reconstructed from MEMORY.md Round 12/12b).

When TS_BF16_GEMV=1 and /workspace/ts_bf16.py is importable, small-M (<=16)
bf16 projections with beneficial shapes (N>=1024 and K>=2048) are routed to
the tokenspeed gfx120x bf16m_decode kernel (2-3x over rocBLAS Cijk GEMV on
gfx1100 for q/o/gdn/lm_head projections; verified relerr<=1.7e-4 in Round 12
A/B). ts_bf16_gemv() does all shape/dtype/shared-mem checks and returns None
to fall through to the normal path otherwise.

Idempotent (marker check). Usage: python3 b1_patch_b2a.py [tree]
"""
import sys

MARK = "[B2a] tokenspeed BF16 GEMV"

GETTER = '''_ts_bf16_gemv_fn = None


def _get_ts_bf16_gemv():
    """Lazy import of the tokenspeed BF16 GEMV wrapper (/workspace/ts_bf16.py).
    Returns the wrapper fn, or None when disabled/unavailable (fall-through)."""
    global _ts_bf16_gemv_fn
    if _ts_bf16_gemv_fn is None:
        try:
            from ts_bf16 import ts_bf16_gemv as _fn
            _ts_bf16_gemv_fn = _fn
        except Exception:
            _ts_bf16_gemv_fn = False
    return _ts_bf16_gemv_fn or None


'''

OLD_APPLY = '''    ) -> torch.Tensor:
        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M.'''

NEW_APPLY = '''    ) -> torch.Tensor:
        # [B2a] tokenspeed BF16 GEMV: small-M bf16 projections -> bf16m_decode
        # (TS_BF16_GEMV=1; wrapper returns None when shape/dtype not beneficial).
        _ts_gemv = _get_ts_bf16_gemv()
        if _ts_gemv is not None:
            _out = _ts_gemv(x, layer.weight, bias)
            if _out is not None:
                return _out
        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M.'''


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
    p = f"{tree}/python/sglang/srt/layers/quantization/unquant.py"
    s = open(p).read()
    if MARK in s:
        print("already applied (marker present)")
        return
    assert OLD_APPLY in s, "apply anchor missing"
    s = s.replace(OLD_APPLY, NEW_APPLY, 1)
    cls_anchor = "class UnquantizedLinearMethod("
    assert cls_anchor in s, "class anchor missing"
    s = s.replace(cls_anchor, GETTER + cls_anchor, 1)
    open(p, "w").write(s)
    print("B2A PATCH APPLIED OK (getter + apply routing)")


if __name__ == "__main__":
    main()