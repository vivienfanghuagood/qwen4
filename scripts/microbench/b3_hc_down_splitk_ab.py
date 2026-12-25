#!/usr/bin/env python3
"""b3_hc_down_splitk_ab.py — custom split-K BF16 GEMV for the HC down projection.
HC down: out[M,256] = x[M,8192] @ w.T, w=[256,8192] bf16 (4MB). rocBLAS 41.8us eager /
65us in-graph (MT32x32x32 large-K reduction inefficiency; memory floor ~7us). bf16m is
UNSUPPORTED at k=8192 (LDS 8*k*2>65536). Verify M=8 (dflash block_size=8).
Test: custom split-K bf16 (fp32 accum, atomic-add) vs torch.mm, CUDA-graph replay,
M=1/4/8. Goal: ~10-15us (beat mm 41us + w8 30us), rel-err ~1e-3 (fp32 accum order).
Run: HIP_VISIBLE_DEVICES=0 python b3_hc_down_splitk_ab.py
"""
import sys, time
import torch
import triton
import triton.language as tl

sys.path.insert(0, "/workspace")
import ts_bf16  # tokenspeed_triton -> triton shim
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as w8q, w8_decode

torch.manual_seed(0)
dev = "cuda"
K, N = 8192, 256


@triton.jit
def hc_down_splitk(X, W, OutF32, M,
                   KK: tl.constexpr, NN: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    K_CHUNK: tl.constexpr = KK // SK
    k0 = pid_k * K_CHUNK
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.range(0, K_CHUNK, BK):
        offs_k = k0 + kk + tl.arange(0, BK)
        x = tl.load(X + offs_m[:, None] * KK + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(W + offs_n[:, None] * KK + offs_k[None, :])
        acc += tl.dot(x, tl.trans(w))
    ptrs = OutF32 + offs_m[:, None] * NN + offs_n[None, :]
    tl.atomic_add(ptrs, acc, mask=m_mask[:, None])


def custom_down(x, w, out_bf16, out_f32, BM, BN, BK, SK):
    M = x.shape[0]
    out_f32.zero_()
    grid = (N // BN, SK)
    hc_down_splitk[grid](x, w, out_f32, M, K, N, BM, BN, BK, SK, num_warps=4)
    out_bf16.copy_(out_f32.to(torch.bfloat16))


def graph_bench(fn, n=200):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)
q8, s8 = w8q(w.contiguous(), 32)

for M in (1, 4, 8):
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    ref = torch.mm(x, w.T)
    t_mm = graph_bench(lambda: torch.mm(x, w.T))
    t_w8 = graph_bench(lambda: w8_decode(x.contiguous(), q8, s8, 32))
    ob = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    of = torch.empty(M, N, dtype=torch.float32, device=dev)
    results = []
    for (BM, BN, BK, SK) in [(16, 64, 32, 8), (16, 32, 128, 8), (16, 32, 256, 4),
                              (16, 64, 64, 8), (16, 16, 256, 8), (16, 64, 128, 8),
                              (16, 32, 64, 16), (16, 16, 64, 8), (16, 128, 32, 8),
                              (16, 64, 256, 4), (16, 32, 512, 4), (16, 16, 512, 8)]:
        if N % BN or (K // SK) % BK:
            continue
        try:
            custom_down(x, w, ob, of, BM, BN, BK, SK)
            rel = ((ob.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
            t = graph_bench(lambda: custom_down(x, w, ob, of, BM, BN, BK, SK))
            results.append((t, BM, BN, BK, SK, rel))
        except Exception as e:
            results.append((9e9, BM, BN, BK, SK, -1))
    results.sort()
    best = results[0]
    cfgs = " ".join(f"[{r[1]}x{r[2]}x{r[3]}sk{r[4]}]={r[0]:.1f}us(rel{r[5]:.0e})" for r in results[:3])
    print(f"M={M}: mm={t_mm:6.1f}us  w8={t_w8:6.1f}us  | custom best={best[0]:6.1f}us(rel{best[5]:.0e})  {cfgs}",
          flush=True)
print("DONE")