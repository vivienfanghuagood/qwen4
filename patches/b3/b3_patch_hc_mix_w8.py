#!/usr/bin/env python3
"""b3_patch_hc_mix_w8.py — route the decode HC mix to tokenspeed W8A8 hc_mix
on gfx1100, behind TSW7_HC_MIX_W8=1.

Basis (hc_mix_map_ab.py, Round 61): tokenspeed hc_mix_decode.hc_mix reproduces
sglang's bf16 fused_hc_mix to rel 3.9e-3 (bf16 floor) when fed
  projected = x @ w_down.T,  scale = 1/hc,  up = W8A8-quantized w_up,
  normalized = x,  has_inj = False.  Mix-only measured 1.36x (down GEMM split
  out). Injected inside fused_hc_mix (the active gfx1100 decode path) so the
  complex hyperconnection.py dispatch is untouched.

Capture-safe: the W8A8 up copy (w8_decode.quantize) is attached lazily to the
w_up tensor on the first EAGER call; a capturing call with no cached copy falls
through to the original persistent kernel. Requires the reinterpret shim in
ts_bf16.py (triton 3.6.0 exposes `_reinterpret`; tokenspeed calls `reinterpret`).

Idempotent (marker check). Usage: python3 b3_patch_hc_mix_w8.py [tree]
"""
import sys

MARK = "[B3-hcmixw8]"

HELPERS = '''_ts_hc_mix_state = None


def _ts_hc_mix_w8(x, w_down, w_up, hc, hs):
    """W8A8 HC mix (tokenspeed hc_mix_decode). Returns mixed [rows, hs] or None
    to fall through to the original persistent kernel."""
    global _ts_hc_mix_state
    if _ts_hc_mix_state is None:
        try:
            import ts_bf16  # applies the tokenspeed_triton + reinterpret shims
            from tokenspeed_kernel_amd.ops.gfx120x.gemm.hc_mix_decode import (
                hc_mix as _tsmix,
            )
            from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import (
                quantize as _q8,
            )
            _ts_hc_mix_state = (_tsmix, _q8)
        except Exception:
            _ts_hc_mix_state = False
    st = _ts_hc_mix_state
    if st is False:
        return None
    _tsmix, _q8 = st
    rows = x.shape[0]
    if not (x.is_cuda and x.dtype == torch.bfloat16 and 1 <= rows <= 16
            and w_down.is_cuda and w_up.is_cuda):
        return None
    lowrank = w_down.shape[0]
    captured = torch.cuda.is_current_stream_capturing()
    if not hasattr(w_up, "_ts_hc_w8"):
        if captured:
            return None  # cannot allocate/quantize during capture without a copy
        try:
            _q, _s = _q8(w_up.contiguous(), 32)
            w_up._ts_hc_w8 = (_q, _s)
        except Exception:
            return None
    _q, _s = w_up._ts_hc_w8
    try:
        projected = (x @ w_down.T).contiguous()
        mixed, _inj = _tsmix(projected, 1.0 / hc, _q, _s, x.contiguous(),
                             lowrank, hc, hs)
        return mixed
    except Exception:
        return None


'''

OLD_SIG = ''') -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]'''

NEW_SIG = ''') -> torch.Tensor:
    # [B3-hcmixw8] tokenspeed W8A8 mix (TSW7_HC_MIX_W8=1, gfx1100 decode):
    # reproduces the bf16 persistent kernel to rel 3.9e-3 (bf16 floor); 1.36x
    # mix-only. Lazy W8A8 up copy on the w_up tensor; capturing calls without a
    # cached copy fall through to the original kernel.
    import os as _os_hc
    if _os_hc.environ.get("TSW7_HC_MIX_W8") == "1":
        _o = _ts_hc_mix_w8(hyper_input_normed, w_down, w_up, hc, hs)
        if _o is not None:
            return _o
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]'''


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
    p = f"{tree}/python/sglang/kernels/ops/gemm/hc_mix.py"
    s = open(p).read()
    if MARK in s:
        print("already applied (marker present)")
        return
    assert OLD_SIG in s, "fused_hc_mix signature anchor missing"
    assert s.count(OLD_SIG) == 1, f"anchor not unique: {s.count(OLD_SIG)}"
    s = s.replace(OLD_SIG, NEW_SIG, 1)
    fn_anchor = "def fused_hc_mix(\n    hyper_input_normed: torch.Tensor,"
    assert fn_anchor in s, "fused_hc_mix def anchor missing"
    s = s.replace(fn_anchor, HELPERS + fn_anchor, 1)
    open(p, "w").write(s)
    print("B3-HCMIX-W8 PATCH APPLIED OK (helpers + fused_hc_mix routing)")


if __name__ == "__main__":
    main()