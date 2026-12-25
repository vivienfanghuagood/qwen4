"""Fused Triton RMSNorm for DFlash draft-model norms (R108).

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
