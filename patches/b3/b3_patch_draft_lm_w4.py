#!/usr/bin/env python3
"""b3_patch_draft_lm_w4.py — inject tokenspeed W4A8 into the DFlash2 draft
candidate-logits GEMM (_project_candidate_logits in dflash_candidate_topk.py).

The draft candidate logits go through the SHARED target lm_head but via a
separate path (_project_candidate_logits -> torch.matmul bf16), which the
b3_patch_lm_w4 (_compute_lm_head) does NOT cover. This GEMM is ~1617us/window
(~3.4x slower than the w4a8 target lm_head at the same [m=8,2048]x[2048,248320]
shape). Inject W4A8 (reuse/quant the _ts_lm_w4 cache + w4a8_decode + num_org
mask). Guarded by TSW7_DRAFT_LM_W4=1; inert (falls through to bf16) otherwise.

Idempotent. Run once on the instance.
"""
import sys

F = "/root/sglang-verified/python/sglang/srt/speculative/dflash_candidate_topk.py"
MARK = "# [B3-draft-w4]"

src = open(F).read()
if MARK in src:
    print("ALREADY_INJECTED")
    sys.exit(0)

ANCHOR = ("        weight = lm_head.weight\n"
          "        h = hidden.to(weight.dtype)\n"
          "        if muse_gfx95_like and not _is_gfx95 and h.dim() == 2:")
if src.count(ANCHOR) != 1:
    print(f"ANCHOR_COUNT={src.count(ANCHOR)} (expected 1) — aborting")
    sys.exit(1)

INJECT = '''        weight = lm_head.weight
        h = hidden.to(weight.dtype)
        # [B3-draft-w4] W4A8 candidate-logits GEMM (gfx1100 decode). The draft
        # candidate logits run through the SHARED target lm_head but via this
        # separate bf16 matmul path (~1617us/window). Reuse the _ts_lm_w4 cache
        # b3_patch_lm_w4 keeps on the weight; quantize on first eager call if
        # absent. M-independent quant, capture-safe (capturing never allocates).
        import os as _os_dw
        if (_os_dw.environ.get("TSW7_DRAFT_LM_W4") == "1"
                and weight.dtype == torch.bfloat16 and weight.is_cuda
                and weight.shape[1] % 512 == 0):
            _Mdw = h.shape[0]
            if (not torch.cuda.is_current_stream_capturing()
                    and not hasattr(weight, "_ts_lm_w4")):
                try:
                    import ts_bf16  # noqa: F401  (tokenspeed_triton->triton shim)
                    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
                        quantize4 as _q4dw,
                    )
                    _Ndw = weight.shape[0]
                    if _Ndw <= 16384:
                        weight._ts_lm_w4 = _q4dw(weight.contiguous())
                    else:
                        _pkd, _scd = [], []
                        for _i in range(0, _Ndw, 16384):
                            _p, _s = _q4dw(weight[_i:_i + 16384].contiguous())
                            _pkd.append(_p)
                            _scd.append(_s)
                        weight._ts_lm_w4 = (torch.cat(_pkd, 0), torch.cat(_scd, 0))
                except Exception:
                    pass
            if 1 <= _Mdw <= 16 and hasattr(weight, "_ts_lm_w4"):
                try:
                    import ts_bf16  # noqa: F401
                    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
                        w4a8_supported as _wsupd, w4a8_decode as _wdwd,
                    )
                    if _wsupd(_Mdw, weight.shape[0], weight.shape[1]):
                        _pkw, _scw = weight._ts_lm_w4
                        _lgdw = _wdwd(h.contiguous(), _pkw, _scw)
                        if _lgdw.shape[-1] > num_org:
                            _lgdw[:, num_org:] = float("-inf")
                        return _lgdw
                except Exception:
                    pass
        if muse_gfx95_like and not _is_gfx95 and h.dim() == 2:'''

src = src.replace(ANCHOR, INJECT, 1)
open(F, "w").write(src)
print("INJECTED_OK")