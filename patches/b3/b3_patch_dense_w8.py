#!/usr/bin/env python3
"""b3_patch_dense_w8.py — route small-M dense bf16 projections to the
tokenspeed weight-only INT8 decode GEMV (w8_decode, group=32).

Basis (b3_w8_ab.py A/B, 2026-12-24, gfx1100): w8_decode beats bf16m_decode on
q/o/gdn/lm_head/draft_fc shapes (M=1: 2.3-6.6x over rocBLAS mm; rel err
4-8e-3 max) and beats mm on sh_down (1.23x); it is SLOWER on k/v (N=512,
0.91x) so those keep the normal path (copies are only attached for
N>=1024 & K%32==0, which excludes k/v and the router gate N=256).

TSW7_DENSE_W8=1 enables. Weight copies (q int8, s fp16 group-32) are attached
in process_weights_after_loading (before graph capture); apply() routes
1<=M<=16 bf16 calls to w8_decode. Falls through to the B2a bf16m path /
normal path when no copy or not applicable.

Idempotent (marker check). Usage: python3 b3_patch_dense_w8.py [tree]
"""
import sys

MARK = "[B3-w8]"

GETTER = '''_w8_decode_fn = None


def _get_w8_decode():
    """Lazy import of tokenspeed w8_decode (via ts_bf16 shim for tokenspeed_triton).
    Returns the fn, or None when unavailable (fall-through)."""
    global _w8_decode_fn
    if _w8_decode_fn is None:
        try:
            import ts_bf16  # installs the tokenspeed_triton->triton sys.modules shim
            from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import w8_decode as _fn
            _w8_decode_fn = _fn
        except Exception:
            _w8_decode_fn = False
    return _w8_decode_fn or None


'''

OLD_PW = '''    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu and _is_cpu_amx_available:'''

NEW_PW = '''    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # [B3-w8] attach weight-only INT8 (group=32) decode copies for the
        # beneficial decode shapes (N>=1024 excludes k/v N=512 + router N=256;
        # K%32==0 required by the quantizer). Env-gated; copies are ~0.5x of
        # the bf16 weight size. Done pre-capture so no JIT/alloc inside graphs.
        if _os.environ.get("TSW7_DENSE_W8") == "1":
            _w = layer.weight.data
            if (type(_w) is torch.Tensor and _w.dim() == 2
                    and _w.dtype == torch.bfloat16 and _w.is_cuda
                    and _w.shape[0] >= 1024 and _w.shape[1] % 32 == 0):
                try:
                    import ts_bf16  # shim
                    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as _q32
                    _q, _s = _q32(_w.contiguous(), 32)
                    layer.weight._tsw7_w8 = (_q, _s, 32)
                except Exception:
                    pass
        if _is_cpu and _is_cpu_amx_available:'''

OLD_B2A = '''        # [B2a] tokenspeed BF16 GEMV: small-M bf16 projections -> bf16m_decode'''

NEW_B2A = '''        # [B3-w8] weight-only INT8 decode GEMV (TSW7_DENSE_W8=1): beats bf16m
        # on q/o/gdn/lm_head/draft_fc (A/B 2026-12-24); copies attached at load.
        _w8 = _get_w8_decode()
        if _w8 is not None:
            _c = getattr(layer.weight, "_tsw7_w8", None)
            if _c is not None:
                _x2 = x if x.dim() == 2 else x.view(-1, x.shape[-1])
                if (_x2.dtype == torch.bfloat16 and _x2.is_cuda
                        and 1 <= _x2.shape[0] <= 16
                        and _x2.shape[1] == layer.weight.shape[1]):
                    _o = _w8(_x2.contiguous(), _c[0], _c[1], _c[2])
                    if bias is not None:
                        _o = _o + bias
                    if x.dim() != 2:
                        _o = _o.view(*x.shape[:-1], layer.weight.shape[0])
                    return _o
        # [B2a] tokenspeed BF16 GEMV: small-M bf16 projections -> bf16m_decode'''


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
    p = f"{tree}/python/sglang/srt/layers/quantization/unquant.py"
    s = open(p).read()
    if MARK in s:
        print("already applied (marker present)")
        return
    assert OLD_PW in s, "process_weights anchor missing"
    assert OLD_B2A in s, "B2a apply anchor missing (apply b1_patch_b2a.py first)"
    s = s.replace(OLD_PW, NEW_PW, 1)
    s = s.replace(OLD_B2A, NEW_B2A, 1)
    cls_anchor = "class UnquantizedLinearMethod("
    assert cls_anchor in s
    s = s.replace(cls_anchor, GETTER + cls_anchor, 1)
    # ensure `import os as _os` exists (used by the PW gate)
    if "import os as _os" not in s:
        first_imp = s.index("\nimport ")
        s = s[:first_imp] + "\nimport os as _os" + s[first_imp:]
    open(p, "w").write(s)
    print("B3-W8 DENSE PATCH APPLIED OK (getter + PW attach + apply routing)")


if __name__ == "__main__":
    main()