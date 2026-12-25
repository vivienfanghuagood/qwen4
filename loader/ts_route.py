"""TSW7 router fast path (R88): single-launch softmax top-k for MoE decode.

Port of tokenspeed triton_softmax_topk (tokenspeed_kernel/ops/moe/_triton/
softmax_topk.py, TSW7_TOPK_TRITON=1, NOTES:84 "torch softmax top-k 24.9 us/layer
-> triton 4.0 us, identical ids") to vanilla triton with an out-buffer API so the
caller's graph-captured topk_weights/topk_ids are written in place (no copies).

Semantics match sglang fused_topk_softmax_torch_raw_logits (the RDNA3 fallback
this replaces): top-k on raw logits (softmax is order-preserving), then softmax
over the selected logits when renormalize. Tie breaking: deterministic
lowest-expert-id via ordered-key packing (torch.topk tie order is arbitrary).

Microbench (b3_route_bench.py, GPU0, graph replay 100x):
  M=1/4/8: torch path 28.4-29.0 us -> triton 3.7-4.0 us (7.2-7.8x);
  ids identical to torch on random AND 8x-duplicate adversarial logits;
  weights max err 3e-8 vs torch path, 0 on ties.
"""
import os

import torch
import triton
import triton.language as tl

_ENABLED = os.environ.get("TSW7_TOPK_TRITON", "1") == "1"


@triton.jit
def _f32_ordered_key(value):
    """The FP32 bits as a uint32 that sorts like the float (-0.0 below +0.0)."""
    bits = value.to(tl.uint32, bitcast=True)
    sign = tl.full(bits.shape, 0x80000000, tl.uint32)
    full = tl.full(bits.shape, 0xFFFFFFFF, tl.uint32)
    return bits ^ tl.where((bits & sign) != 0, full, sign)


@triton.jit
def _softmax_topk_kernel(
    logits_ptr,
    weights_ptr,
    ids_ptr,
    stride_lm,
    stride_le,
    stride_wm,
    stride_wk,
    stride_im,
    stride_ik,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    token = tl.program_id(0)
    expert = tl.arange(0, BLOCK_EXPERTS)
    valid = expert < NUM_EXPERTS

    logits = tl.load(
        logits_ptr + token * stride_lm + expert * stride_le,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    logits = tl.where(logits == 0.0, 0.0, logits)

    # Route directly on logits (softmax preserves ordering). Packing the
    # ordered FP32 bits with the inverse expert id gives one bitonic top-k
    # with deterministic lowest-id tie breaking.
    packed = (_f32_ordered_key(logits).to(tl.uint64) << 32) | (
        BLOCK_EXPERTS - expert
    ).to(tl.uint64)
    packed = tl.where(valid, packed, 0)
    selected = tl.topk(packed, TOPK_PAD, dim=0)
    selected_ids = (BLOCK_EXPERTS - (selected & 0xFFFFFFFF).to(tl.int32)).to(tl.int32)

    rank = tl.arange(0, TOPK_PAD)
    selected_mask = rank < TOPK
    selected_logits = tl.load(
        logits_ptr + token * stride_lm + selected_ids * stride_le,
        mask=selected_mask,
        other=-float("inf"),
    ).to(tl.float32)

    if RENORMALIZE:
        # softmax(all)[topk] / sum(softmax(all)[topk]) is exactly a softmax
        # over the selected logits; the full-expert denominator cancels.
        max_logit = tl.max(selected_logits, axis=0)
        numerators = tl.where(selected_mask, tl.exp(selected_logits - max_logit), 0.0)
    else:
        max_logit = tl.max(logits, axis=0)
        all_exp = tl.where(valid, tl.exp(logits - max_logit), 0.0)
        numerators = tl.where(selected_mask, tl.exp(selected_logits - max_logit), 0.0)

    denominator = (
        tl.sum(numerators, axis=0) if RENORMALIZE else tl.sum(all_exp, axis=0)
    )
    weights = numerators / denominator

    tl.store(
        weights_ptr + token * stride_wm + rank * stride_wk,
        weights,
        mask=selected_mask,
    )
    tl.store(
        ids_ptr + token * stride_im + rank * stride_ik,
        selected_ids,
        mask=selected_mask,
    )


def tsw7_softmax_topk_supported(logits: torch.Tensor, topk: int) -> bool:
    """Decode-sized, contiguous, <=1024 experts; else fall back to torch path."""
    if not _ENABLED:
        return False
    return (
        logits.is_cuda
        and logits.dim() == 2
        and logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and logits.stride(1) == 1
        and logits.shape[0] <= 128  # decode windows only; prefill stays on torch
        and logits.shape[1] <= 1024
        and 0 < topk <= min(logits.shape[1], 32)
    )


def tsw7_softmax_topk(
    logits: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    renormalize: bool,
) -> None:
    """Write top-k route weights (fp32) and ids into the given buffers.

    Preconditions (checked by tsw7_softmax_topk_supported): 2D cuda logits with
    contiguous expert dim; weights [M, topk] fp32; ids [M, topk] int32/int64.
    """
    tokens, experts = logits.shape
    if tokens == 0:
        return
    block_experts = triton.next_power_of_2(experts)
    topk = weights.shape[1]
    topk_pad = triton.next_power_of_2(topk)
    num_warps = 1 if tokens > 256 else (2 if tokens > 128 else 4)
    _softmax_topk_kernel[(tokens,)](
        logits,
        weights,
        ids,
        logits.stride(0),
        logits.stride(1),
        weights.stride(0),
        weights.stride(1),
        ids.stride(0),
        ids.stride(1),
        NUM_EXPERTS=experts,
        BLOCK_EXPERTS=block_experts,
        TOPK=topk,
        TOPK_PAD=topk_pad,
        RENORMALIZE=renormalize,
        num_warps=num_warps,
        num_stages=1,
    )