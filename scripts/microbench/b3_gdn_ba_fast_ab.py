#!/usr/bin/env python3
"""b3_gdn_ba_fast_ab.py — R89 microbench: fast exact path for GDN in_proj_ba.

Current: in_proj_ba [M,2048]x[64,2048]^T bf16 falls through to rocBLAS Cijk
(~18.4us/call x ~29.4 calls/win = 0.54ms/win) because N=64 fails the bf16m
gate (N>=1024) and w4a8 (N>=640). Candidates (all exact bf16, fp32 accum):
  A) torch.matmul            (current Cijk path, baseline)
  B) bf16m_decode direct     (kernel itself supports N=64; gate is ours)
  C) bf16_decode gluon       (designed for small N; M<=4, K%256==0)
  D) bf16m_decode N-pad 1024 (fallback if B is occupancy-starved)
Graph-replay wall (>=100 replays) + numerical compare vs fp32 reference.
"""
import os, sys, time
sys.path.insert(0, "/workspace")
import torch
import ts_bf16  # shim
from tokenspeed_kernel_amd.ops.gfx120x.gemm.bf16m_decode import bf16m_decode, bf16m_supported
from tokenspeed_kernel_amd.ops.gfx120x.gemm.bf16_decode import launch_gluon_mm_bf16_decode_gfx120x

DEV = "cuda"
K, N = 2048, 64
torch.manual_seed(0)
W = torch.randn(N, K, dtype=torch.bfloat16, device=DEV) * 0.02
Wpad = torch.zeros(1024, K, dtype=torch.bfloat16, device=DEV)
Wpad[:N] = W

def graph_time(fn, n=200):
    # warmup + capture
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6  # us

def check(name, fn, x, ref):
    out = fn()
    torch.cuda.synchronize()
    err = (out.float() - ref.float()).abs().max().item()
    rel = err / max(ref.float().abs().max().item(), 1e-9)
    print(f"    {name:22s} max_abs={err:.3e} rel={rel:.3e}")

for M in (1, 4, 5, 8):
    x = torch.randn(M, K, dtype=torch.bfloat16, device=DEV) * 0.5
    ref = (x.float() @ W.float().T)
    print(f"M={M}: bf16m_supported(N=64)={bf16m_supported(M, N, K)}")
    cands = {
        "A torch.matmul": lambda x=x: torch.matmul(x, W.T),
        "B bf16m_direct": lambda x=x: bf16m_decode(x, W),
    }
    if M <= 4:
        cands["C bf16_decode"] = lambda x=x: launch_gluon_mm_bf16_decode_gfx120x(x, W)
    cands["D bf16m_pad1024"] = lambda x=x: bf16m_decode(x, Wpad)[:, :N]
    # numerics first
    for name, fn in cands.items():
        check(name, fn, x, ref)
    # graph timing
    for name, fn in cands.items():
        us = graph_time(fn)
        print(f"    {name:22s} graph={us:7.2f}us")