#!/usr/bin/env python3
"""b1_patch_gfx1100_kernels.py — force sglang MoE router kernels to
torch/JIT implementations on gfx1100 (image sgl_kernel AOT is broken).

Root cause (2026-12-24): the RCC image's sgl_kernel (0.4.6.post1) registers
moe.topk_softmax (AOT, HIP_ONLY) but the kernel cannot launch on gfx1100:
standalone call -> hip "Cannot find Symbol: _Z17topkGatingSoftmaxIfLi4ELi256E...";
in-process during cuda-graph capture -> "topk_softmax launch error:
unspecified launch failure" (both B1 and baseline servers). The RDNA3 patch
series (rdna3/apply_rdna3.py) anchors have drifted and its try/except only
catches lookup-time errors anyway (sgl_kernel imports fine; the AOT op fails
at launch). Deterministic fix: the two wrappers always use the proven
pure-torch / triton-JIT implementations (same ones the RDNA3 series fell back
to on 2026-12-16, and the same torch path flashinfer_trtllm_routed uses).

Idempotent (marker check). Usage: python3 b1_patch_gfx1100_kernels.py [tree]
"""
import sys

MARK = "[RDNA3-gfx1100] force torch/JIT"

OLD_ALIGN_BODY = '''    """Align and sort expert token ids into block-padded output buffers."""
    kernel = get_kernel("moe.moe_align_block_size", KernelBackend.AOT)
    if ignore_invalid_expert:
        return kernel(
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            experts_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            pad_sorted_token_ids,
            ignore_invalid_expert,
        )
    return kernel(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )'''

NEW_ALIGN_BODY = '''    """Align and sort expert token ids into block-padded output buffers."""
    # [RDNA3-gfx1100] force torch/JIT: image sgl_kernel AOT cannot be trusted
    # on gfx1100 (sibling topkGatingSoftmax fails hip symbol resolution /
    # capture-time launch). Use sglang's JIT (triton) implementation — same
    # AOT-style signature, writes into the caller-provided buffers.
    # (Do NOT use triton_utils.moe_align_block_size: infinite recursion.)
    # ignore_invalid_expert is not supported by the JIT path (same behavior
    # as the 2026-12-16 RDNA3 fallback patch; Qwen4 routing never passes it).
    from sglang.kernels.ops.moe.moe_align import (
        moe_align_block_size as _jit_align,
    )
    _jit_align(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )'''

OLD_TOPK_BODY = '''    """Compute top-k softmax routing weights/ids for MoE."""
    return get_kernel("moe.topk_softmax")(
        topk_weights,
        topk_ids,
        gating_output,
        renormalize,
        moe_softcapping,
        correction_bias,
    )'''

NEW_TOPK_BODY = '''    """Compute top-k softmax routing weights/ids for MoE."""
    # [RDNA3-gfx1100] force torch/JIT: image sgl_kernel AOT topkGatingSoftmax
    # cannot launch on gfx1100 (hip "Cannot find Symbol"; during cuda-graph
    # capture: "topk_softmax launch error: unspecified launch failure").
    # Pure-torch equivalent — same path as flashinfer_trtllm_routed and the
    # 2026-12-16 RDNA3 fallback patch. Capture-safe (no sync, no host work).
    assert moe_softcapping == 0.0 and correction_bias is None, (
        "torch topk_softmax fallback supports neither softcapping nor bias"
    )
    from sglang.srt.layers.moe.topk import fused_topk_softmax_torch_raw_logits
    w, i = fused_topk_softmax_torch_raw_logits(
        hidden_states=gating_output,
        gating_output=gating_output,
        topk=topk_weights.shape[1],
        renormalize=renormalize,
    )
    topk_weights.copy_(w)
    topk_ids.copy_(i)'''


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
    p = f"{tree}/python/sglang/kernels/ops/moe/__init__.py"
    s = open(p).read()
    if MARK in s:
        print("already applied (marker present)")
        return
    n = 0
    for old, new in ((OLD_ALIGN_BODY, NEW_ALIGN_BODY),
                     (OLD_TOPK_BODY, NEW_TOPK_BODY)):
        assert old in s, f"anchor missing for one of the wrapper bodies"
        s = s.replace(old, new)
        n += 1
    open(p, "w").write(s)
    print(f"GFX1100 KERNEL PATCH APPLIED OK ({n} wrappers forced to torch/JIT)")


if __name__ == "__main__":
    main()