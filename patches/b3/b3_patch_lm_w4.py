#!/usr/bin/env python3
"""b3_patch_lm_w4.py — route the lm_head decode GEMM to tokenspeed W4A8
(w4a8_decode) on gfx1100, behind TSW7_LM_W4=1.

Basis (b3_w4a8_lm_ab.py, 2026-12-24): lm_head [248320,2048] M=8 rocBLAS mm
1662us -> w4a8 521us (3.19x, -1.1ms/window; rel max 8.3e-2 — W4 class, same
family as the B1 MoE which validates e2e at 90% top1 / KL 0.089). gfx1100
currently falls through to torch.mm in LogitsProcessor._compute_lm_head (the
aiter/split-K fast paths are gfx1250-only).

Capture-safe: the W4 copy (quantize4) is attached lazily on first use, but a
stream-capturing call with no cached copy falls through to torch.mm. When the
caller supplies an fp32 `out` buffer, the bf16 W4A8 result is copy_'d into it
(preserves the fp32-logits contract + graph-buffer reuse).

Idempotent (marker check). Usage: python3 b3_patch_lm_w4.py [tree]
"""
import sys

MARK = "[B3-w4]"

HELPERS = '''_ts_lm_w4_state = None


def _get_ts_lm_w4():
    """Lazy import of tokenspeed w4a8_decode + quantize4 (via ts_bf16 shim).
    Returns (w4a8_decode, quantize4) or None when unavailable."""
    global _ts_lm_w4_state
    if _ts_lm_w4_state is None:
        try:
            import ts_bf16  # installs the tokenspeed_triton->triton shim
            from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
                w4a8_decode as _dec, quantize4 as _q4,
            )
            _ts_lm_w4_state = (_dec, _q4)
        except Exception:
            _ts_lm_w4_state = False
    return _ts_lm_w4_state or None


def _ts_lm_w4_compute(hidden_states, weight, bias, out):
    """W4A8 lm_head GEMM. Returns `out` (copy_'d, dtype-preserving) when a
    caller buffer is supplied, else a fresh bf16 tensor."""
    dec, _ = _get_ts_lm_w4()
    packed, sc = weight._ts_lm_w4
    K = weight.shape[1]
    x = hidden_states if hidden_states.dim() == 2 else hidden_states.view(-1, K)
    res = dec(x.contiguous(), packed, sc)
    if bias is not None:
        res = res + bias
    if out is not None:
        out.copy_(res)
        return out
    return res


'''

OLD_BODY = '''        quant_method = getattr(lm_head, "quant_method", None)
        if hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"):'''

NEW_BODY = '''        # [B3-w4] tokenspeed W4A8 lm_head (TSW7_LM_W4=1, gfx1100 decode):
        # 3.2x over torch.mm at M=8. The W4 copy (quantize4 of the weight) is
        # M-INDEPENDENT: quantize it on the first EAGER (non-capturing) call so
        # graph capture - which bakes in the kernel choice - sees the cached
        # copy and bakes w4a8 into decode graphs. Capturing calls never
        # quantize (allocations); they use the cached copy or fall back to mm.
        import os as _os_lm
        if _os_lm.environ.get("TSW7_LM_W4") == "1" and hasattr(lm_head, "weight"):
            _w = lm_head.weight
            _M = hidden_states.numel() // hidden_states.shape[-1]
            _captured = torch.cuda.is_current_stream_capturing()
            _bf16cuda = (_w.dtype == torch.bfloat16 and _w.is_cuda
                         and _w.shape[1] % 512 == 0)
            if _bf16cuda and not _captured and not hasattr(_w, "_ts_lm_w4"):
                try:
                    _dec4, _q4 = _get_ts_lm_w4()
                    _N = _w.shape[0]
                    if _N <= 16384:
                        _w._ts_lm_w4 = _q4(_w.contiguous())
                    else:
                        _pk, _sc = [], []
                        for _i in range(0, _N, 16384):
                            _p, _s = _q4(_w[_i:_i + 16384].contiguous())
                            _pk.append(_p); _sc.append(_s)
                        _w._ts_lm_w4 = (torch.cat(_pk, 0), torch.cat(_sc, 0))
                except Exception:
                    pass
            if (_bf16cuda and 1 <= _M <= 16 and hasattr(_w, "_ts_lm_w4")
                    and _get_ts_lm_w4() is not None):
                from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
                    w4a8_supported as _w4sup,
                )
                if _w4sup(_M, _w.shape[0], _w.shape[1]):
                    return _ts_lm_w4_compute(hidden_states, _w, embedding_bias, out)
        quant_method = getattr(lm_head, "quant_method", None)
        if hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"):'''


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
    p = f"{tree}/python/sglang/srt/layers/logits_processor.py"
    s = open(p).read()
    if MARK in s:
        print("already applied (marker present)")
        return
    assert OLD_BODY in s, "compute_lm_head body anchor missing"
    s = s.replace(OLD_BODY, NEW_BODY, 1)
    cls_anchor = "class LogitsProcessor(nn.Module):"
    assert cls_anchor in s, "LogitsProcessor class anchor missing"
    s = s.replace(cls_anchor, HELPERS + cls_anchor, 1)
    open(p, "w").write(s)
    print("B3-W4 LM_HEAD PATCH APPLIED OK (helpers + compute_lm_head routing)")


if __name__ == "__main__":
    main()