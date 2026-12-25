#!/usr/bin/env python
"""b4_patch_draft_norm_triton.py — R108: fused Triton RMSNorm for DFlash draft model.

Problem: on gfx1100 the generic RMSNorm falls back to eager forward_native
(cast+add+pow+mean+rsqrt+mul+cast, 8-10 kernels). The DFlash2 draft model runs
11 such norms/window (~0.13-0.15 ms/win of the 0.49 ms draft glue cluster).

Fix: single Triton kernel per norm (fp32 accum, bf16/fp16 I/O, PLAIN + FUSED_ADD),
marker-gated to draft-model norms only (target model untouched -> numcmp-safe).
Microbench (bench_draft_norm.py): bitwise == forward_native, 0 flips / 532,480
elements (M=1/4/8, 20 seeds, realistic scales); ~12us -> ~2.5us per norm in-graph.

Env gate: TSW7_DRAFT_NORM_TRITON=1 (default on); =0 reverts to eager.
Usage: python b4_patch_draft_norm_triton.py <sglang_tree_root>
  e.g.  python b4_patch_draft_norm_triton.py /root/sglang-verified
"""
import os
import sys

TREE = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
LAYERS_DIR = os.path.join(TREE, "python", "sglang", "srt", "layers")
NORM_FILE = os.path.join(LAYERS_DIR, "rmsnorm_triton.py")
LN_FILE = os.path.join(LAYERS_DIR, "layernorm.py")
DF_FILE = os.path.join(TREE, "python", "sglang", "srt", "models", "dflash.py")

NORM_SRC = '''"""Fused Triton RMSNorm for DFlash draft-model norms (R108).

Replaces the eager forward_native chain (cast+add+pow+mean+rsqrt+mul+cast,
8-10 kernels) with one kernel per norm. fp32 accumulation, bf16/fp16 I/O,
mirrors RMSNorm.forward_native semantics (PLAIN and FUSED_ADD).

Gated by:
  - ``_triton_fuse`` marker attribute, set ONLY on draft-model norms
    (DFlashDraftModel.__init__) so the target model path is untouched;
  - env ``TSW7_DRAFT_NORM_TRITON`` (default "1"; "0" reverts to eager).

Verified bitwise == forward_native: 0 flips / 532,480 elements
(M=1/4/8, 20 seeds, std 0.3-2.0; H=2048 power-of-two makes the mean
reciprocal exact, 1/tl.sqrt == torch.rsqrt on gfx1100).
"""
from __future__ import annotations

import os
from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

_TSW7_DRAFT_NORM_TRITON = os.environ.get("TSW7_DRAFT_NORM_TRITON", "1") == "1"


@triton.jit
def _rmsnorm_fused_kernel(
    X, RES, W, OUT, RES_OUT,
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(X + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(RES + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(RES_OUT + row * H + cols, x.to(RES_OUT.dtype.element_ty), mask=mask)
    var = tl.sum(x * x, axis=0) / H
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    out = (x * rstd * w).to(OUT.dtype.element_ty)
    tl.store(OUT + row * H + cols, out, mask=mask)


def tsw7_maybe_fuse(
    norm,
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    post_residual_addition: Optional[torch.Tensor],
    quant_linear,
) -> Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    """Run the fused Triton RMSNorm when eligible; return None to fall back."""
    if not _TSW7_DRAFT_NORM_TRITON:
        return None
    if not getattr(norm, "_triton_fuse", False):
        return None
    if quant_linear is not None or post_residual_addition is not None:
        return None
    if (
        norm.variance_size_override is not None
        or norm.cast_x_before_out_mul
        or norm.fp32_residual
        or norm.override_orig_dtype is not None
    ):
        return None
    if x.dtype not in (torch.bfloat16, torch.float16):
        return None
    if x.numel() == 0 or not x.is_contiguous():
        return None
    hidden = x.shape[-1]
    if hidden != norm.hidden_size:
        return None
    if residual is not None and (not residual.is_contiguous() or residual.shape != x.shape):
        return None
    try:
        from sglang.srt.layers.layernorm import is_batch_invariant_mode_enabled

        if is_batch_invariant_mode_enabled():
            return None
    except Exception:
        pass

    orig_shape = x.shape
    x2 = x.view(-1, hidden)
    m = x2.shape[0]
    out = torch.empty_like(x2)
    block = triton.next_power_of_2(hidden)
    if residual is None:
        _rmsnorm_fused_kernel[(m,)](
            x2, x2, norm.weight.data, out, out, norm.variance_epsilon,
            H=hidden, BLOCK=block, HAS_RES=False, num_warps=8,
        )
        return out.view(orig_shape)
    res2 = residual.view(-1, hidden)
    res_out = torch.empty_like(res2)
    _rmsnorm_fused_kernel[(m,)](
        x2, res2, norm.weight.data, out, res_out, norm.variance_epsilon,
        H=hidden, BLOCK=block, HAS_RES=True, num_warps=8,
    )
    return out.view(orig_shape), res_out.view(residual.shape)
'''

LN_ANCHOR = """    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if not x.is_contiguous():
            x = x.contiguous()
        orig_dtype = self.override_orig_dtype or x.dtype
        x = x.to(torch.float32)"""
LN_IMPORT_ANCHOR = "from sglang.kernels.fused_op import BaseFusedOp"
LN_IMPORT_NEW = """from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.layers.rmsnorm_triton import tsw7_maybe_fuse as _tsw7_maybe_fuse"""
LN_HOOK = """    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        _tsw7_fused = _tsw7_maybe_fuse(self, x, residual, post_residual_addition, quant_linear)
        if _tsw7_fused is not None:
            return _tsw7_fused
        if not x.is_contiguous():
            x = x.contiguous()
        orig_dtype = self.override_orig_dtype or x.dtype
        x = x.to(torch.float32)"""

DF_ANCHOR = """            self.hc_mixer = None
            self.norm = norm_cls(hidden_size, eps=rms_norm_eps)"""
DF_NEW = """            self.hc_mixer = None
            self.norm = norm_cls(hidden_size, eps=rms_norm_eps)
            # R108: fused Triton RMSNorm for draft norms (bitwise == forward_native,
            # verified 0/532K flips; TSW7_DRAFT_NORM_TRITON=0 reverts to eager).
            for _dl in self.layers:
                for _dn in (
                    getattr(_dl, "input_layernorm", None),
                    getattr(_dl, "post_attention_layernorm", None),
                    getattr(_dl, "post_self_attn_layernorm", None),
                ):
                    if _dn is not None:
                        _dn._triton_fuse = True
            if self.norm is not None:
                self.norm._triton_fuse = True"""


def main():
    assert os.path.isdir(LAYERS_DIR), f"layers dir missing: {LAYERS_DIR}"
    # 1. kernel file
    with open(NORM_FILE, "w") as f:
        f.write(NORM_SRC)
    print(f"wrote {NORM_FILE}")
    # 2. layernorm.py hook
    src = open(LN_FILE).read()
    if "_tsw7_maybe_fuse" not in src:
        assert LN_IMPORT_ANCHOR in src, "layernorm import anchor missing"
        src = src.replace(LN_IMPORT_ANCHOR, LN_IMPORT_NEW, 1)
        assert src.count(LN_ANCHOR) == 1, f"layernorm forward_native anchor count={src.count(LN_ANCHOR)}"
        src = src.replace(LN_ANCHOR, LN_HOOK, 1)
        open(LN_FILE, "w").write(src)
        print(f"patched {LN_FILE}")
    else:
        print(f"{LN_FILE} already patched")
    # 3. dflash.py marker
    src = open(DF_FILE).read()
    if "_triton_fuse" not in src:
        assert src.count(DF_ANCHOR) == 1, f"dflash anchor count={src.count(DF_ANCHOR)}"
        src = src.replace(DF_ANCHOR, DF_NEW, 1)
        open(DF_FILE, "w").write(src)
        print(f"patched {DF_FILE}")
    else:
        print(f"{DF_FILE} already patched")
    print("OK")


if __name__ == "__main__":
    main()