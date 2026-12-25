#!/usr/bin/env python3
"""[TSW7-CONV-BC] R91 microbench: conv1d_update BLOCK_N 256 vs 128 vs 64.

Checklist #7 / NOTES:175 (ts: block_c 512->64, 16->128 CTA, bitwise, -0.14ms/step).
Our GDN verify conv = causal_conv1d_triton.causal_conv1d_update, IS_SPEC_DECODING=False
(gdn_backend passes no num_accept_tokens), grid=(batch, cdiv(dim,BLOCK_N));
dim=2048 -> 8 CTA @ BLOCK_N=256, 16 @ 128, 32 @ 64.

Simplified variant (SAVE_INTERMEDIATE=False, no eagle-tree mask) -- BLOCK_N->CTA grid
is identical to the real variant; relative timing is indicative. Same-process A/B via
module global ct._CONV_BC + CUDA graph replay. Real shapes (batch=1, dim=2048, width=2).
"""
import time

import torch

import sglang.kernels.ops.mamba.causal_conv1d_triton as ct
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

dev, dt = "cuda", torch.bfloat16
batch, dim, width, entries = 1, 2048, 2, 64
torch.manual_seed(0)


def mk(seqlen):
    x = torch.randn(batch, dim, seqlen, dtype=dt, device=dev)
    cs = torch.randn(entries, dim, width - 1, dtype=dt, device=dev)
    w = torch.randn(dim, width, dtype=dt, device=dev)
    b = torch.randn(dim, dtype=dt, device=dev)
    idx = torch.zeros(batch, dtype=torch.int32, device=dev)
    return x, cs, w, b, idx


def bench(bc, seqlen, iters=200):
    ct._CONV_BC = bc
    x, cs, w, b, idx = mk(seqlen)
    for _ in range(3):  # warmup / compile this BLOCK_N variant
        causal_conv1d_update(x.clone(), cs.clone(), w, b, None, None, idx)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    xs, css = x.clone(), cs.clone()
    with torch.cuda.graph(g):
        causal_conv1d_update(xs, css, w, b, None, None, idx)
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def bitwise(seqlen):
    x, cs, w, b, idx = mk(seqlen)
    outs = {}
    for bc in (256, 128, 64):
        ct._CONV_BC = bc
        outs[bc] = causal_conv1d_update(x.clone(), cs.clone(), w, b, None, None, idx).clone()
    print(f"  bitwise seqlen={seqlen}: 128vs256={torch.equal(outs[256], outs[128])} "
          f"64vs256={torch.equal(outs[256], outs[64])}")


if __name__ == "__main__":
    print("conv1d_update BLOCK_N A/B (batch=1 dim=2048 width=2, IS_SPEC=False):", flush=True)
    for seqlen in (1, 4, 8):
        bitwise(seqlen)
        r = {bc: bench(bc, seqlen) for bc in (256, 128, 64)}
        r2 = {bc: bench(bc, seqlen) for bc in (64, 128, 256)}  # reverse-order confirm
        print(f"seqlen={seqlen}: " + "  ".join(f"BC{bc}={r[bc]:.2f}us" for bc in (256, 128, 64))
              + f" | rev BC64={r2[64]:.2f} BC256={r2[256]:.2f}", flush=True)