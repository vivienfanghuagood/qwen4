#!/usr/bin/env python3
"""b3_hc_mix_e2e_test.py — de-risk the HC down-kernel wiring.
Test an EAGER mix (down via custom split-K bf16 kernel + up via F.linear + elementwise)
vs the ORIGINAL compiled _mix_compute (rocBLAS down+up), at verify M=8:
  Q1 correctness (eager_mix vs original), Q2 CUDA-graph capture+replay, Q3 timing.
If eager wins + captures -> wire it (env-gated) replacing GatedResidual._mix_compute.
Run: HIP_VISIBLE_DEVICES=0 python b3_hc_mix_e2e_test.py
"""
import sys, time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, "/workspace")
import ts_bf16

torch.manual_seed(0)
dev = "cuda"
K, N, HC, HS = 8192, 256, 4, 2048  # hc_hidden=8192, lowrank=256, hidden=2048
M = 8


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
    tl.atomic_add(OutF32 + offs_m[:, None] * NN + offs_n[None, :], acc, mask=m_mask[:, None])


BM, BN, BK, SK = 16, 64, 128, 8
_buf = torch.empty(M, N, dtype=torch.float32, device=dev)


def custom_down(x, w):
    _buf.zero_()
    hc_down_splitk[(N // BN, SK)](x, w, _buf, x.shape[0], K, N, BM, BN, BK, SK, num_warps=4)
    return _buf.to(torch.bfloat16)


# ORIGINAL _mix_compute logic (rocBLAS down+up), as GatedResidual does it.
def orig_mix(x, down_w, up_w):
    g = F.silu(F.linear(x, down_w) / HC)
    g = F.linear(g, up_w)
    g = torch.sigmoid(g).unflatten(-1, (HC, HS))
    return (g * x.unflatten(-1, (HC, HS))).mean(dim=-2)


# PROPOSED eager mix: down via custom kernel, up + elementwise as-is.
def eager_mix(x, down_w, up_w):
    g = F.silu(custom_down(x, down_w) / HC)
    g = F.linear(g, up_w)
    g = torch.sigmoid(g).unflatten(-1, (HC, HS))
    return (g * x.unflatten(-1, (HC, HS))).mean(dim=-2)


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


x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
down_w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)
up_w = (torch.randn(K, N, dtype=torch.bfloat16, device=dev) * 0.02)

# Q1 correctness
o_orig = orig_mix(x, down_w, up_w)
o_eager = eager_mix(x, down_w, up_w)
rel = ((o_eager.float() - o_orig.float()).abs().max() / o_orig.float().abs().max()).item()
print(f"Q1 correctness: eager_mix vs orig rel={rel:.2e} (bf16-level {'OK' if rel < 5e-2 else 'BAD'})")

# Q2+Q3 timing (CUDA graph capture+replay)
t_orig = graph_bench(lambda: orig_mix(x, down_w, up_w))
t_eager = graph_bench(lambda: eager_mix(x, down_w, up_w))
print(f"Q2 graph capture: OK (both captured+replayed)")
print(f"Q3 timing: orig(compiled-ish rocBLAS)={t_orig:6.1f}us  eager(my down kernel)={t_eager:6.1f}us  "
      f"speedup={t_orig/max(t_eager,1e-9):.2f}x")
print("DONE")