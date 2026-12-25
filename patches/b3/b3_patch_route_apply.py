#!/usr/bin/env python3
"""[B3-route] R88: MoE router fast path — single-launch triton softmax top-k.

Replaces the RDNA3 torch fallback sequence in topk_softmax (torch.topk on raw
bf16 logits + fp32 cast + gather + softmax-over-8 + 2 copy_ = 6-8 kernels,
~26us/layer in-graph: warpMergeSortTopK 16.0 + cast 2.5 + scatter 2.5 +
softmax 2.5 + copies) with tokenspeed's single-launch triton kernel
(/workspace/ts_route.py, port of tokenspeed_kernel/ops/moe/_triton/
softmax_topk.py, TSW7_TOPK_TRITON; NOTES:84 "24.9 us/layer -> 4.0 us,
identical ids").

Companion (persistent, no patch needed): /workspace/ts_bf16.py now routes the
MoE router gate GEMV (N=256 experts, K=2048 hidden) through bf16m_decode
(TSW7_ROUTE_GATE): rocBLAS Cijk 20.1us/layer in-graph -> bf16m 3.9-5.3us
(b3_route_bench.py; M=1/4 bitwise-identical, M=8 rel err 0.0134).

Microbench (b3_route_bench.py, GPU0, graph replay 100x, M=1/4/8):
  topk: torch 28.4-29.0us -> triton 3.7-4.0us (7.2-7.8x); ids identical to
  torch on random AND 8x-duplicate adversarial logits; weights <=3e-8.
  gate: linear 12.6-12.8us -> bf16m 3.9-5.3us (2.4-3.2x).

Idempotent. Marker: [B3-route]. Backup: *.bak-route.
"""

import os
import py_compile
import shutil
import sys

TARGET = "/root/sglang-verified/python/sglang/kernels/ops/moe/__init__.py"

OLD_BLOCK = """    from sglang.srt.layers.moe.topk import fused_topk_softmax_torch_raw_logits
    w, i = fused_topk_softmax_torch_raw_logits(
        hidden_states=gating_output,
        gating_output=gating_output,
        topk=topk_weights.shape[1],
        renormalize=renormalize,
    )
    topk_weights.copy_(w)
    topk_ids.copy_(i)
"""

NEW_BLOCK = """    # [B3-route] TSW7_TOPK_TRITON=1 (default): single-launch triton softmax
    # top-k (tokenspeed port, /workspace/ts_route.py). Replaces the 6-8 kernel
    # torch sequence (~26us/layer in-graph) with one kernel (~3.7us). ids
    # identical incl. adversarial ties; weights <=3e-8 (b3_route_bench.py).
    # Decode-sized rows only; prefill / unsupported shapes stay on torch.
    try:
        import torch as _torch

        from ts_route import tsw7_softmax_topk, tsw7_softmax_topk_supported

        if (
            tsw7_softmax_topk_supported(gating_output, topk_weights.shape[1])
            and topk_ids.dtype == _torch.int32
            and topk_weights.dtype == _torch.float32
        ):
            tsw7_softmax_topk(gating_output, topk_weights, topk_ids, renormalize)
            return
    except Exception as _e:
        if not getattr(topk_softmax, "_b3_route_warned", False):
            topk_softmax._b3_route_warned = True
            import logging

            logging.warning(
                "[B3-route] triton softmax_topk unavailable, torch fallback: %s", _e
            )
    from sglang.srt.layers.moe.topk import fused_topk_softmax_torch_raw_logits
    w, i = fused_topk_softmax_torch_raw_logits(
        hidden_states=gating_output,
        gating_output=gating_output,
        topk=topk_weights.shape[1],
        renormalize=renormalize,
    )
    topk_weights.copy_(w)
    topk_ids.copy_(i)
"""


def main() -> int:
    if not os.path.exists(TARGET):
        print(f"[B3-route] ERROR: {TARGET} not found", file=sys.stderr)
        return 1
    with open(TARGET) as f:
        src = f.read()
    if "[B3-route]" in src:
        print("[B3-route] already applied, skip")
        return 0
    if OLD_BLOCK not in src:
        print("[B3-route] ERROR: anchor block not found (tree drifted?)", file=sys.stderr)
        return 1
    bak = TARGET + ".bak-route"
    if not os.path.exists(bak):
        shutil.copy2(TARGET, bak)
    with open(TARGET, "w") as f:
        f.write(src.replace(OLD_BLOCK, NEW_BLOCK, 1))
    py_compile.compile(TARGET, doraise=True)
    print("[B3-route] applied to", TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main())