#!/usr/bin/env python3
"""b3_smallgemv_ab.py — find the fastest kernel for the small-M GEMV shapes that
make up part of the cijk_rocblas cost (k/v N=512, router N=256). Compares
rocBLAS torch.mm vs tokenspeed bf16m_decode (and w8_decode for reference).
Correctness check (rel-err vs mm) guards the weight-layout convention.
Run: HIP_VISIBLE_DEVICES=3 python b3_smallgemv_ab.py
"""
import sys, time
import torch

sys.path.insert(0, "/workspace")
import ts_bf16
from tokenspeed_kernel_amd.ops.gfx120x.gemm.bf16m_decode import bf16m_decode
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as w8q, w8_decode

torch.manual_seed(0)
dev = "cuda"
SHAPES = {"kv(N512)": (512, 2048), "router(N256)": (256, 2048)}


def bench(fn, n=300, warm=60):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def rel(a, ref):
    return ((a.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


for name, (N, K) in SHAPES.items():
    for M in (1, 8):
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)
        ref = torch.mm(x, w.T)
        t_mm = bench(lambda: torch.mm(x, w.T))
        # bf16m (w [N,K] -> out = x @ w.T)
        try:
            bo = bf16m_decode(x.contiguous(), w.contiguous())
            rb = rel(bo, ref)
            t_bf = bench(lambda: bf16m_decode(x.contiguous(), w.contiguous()))
        except Exception as e:
            rb, t_bf = -1.0, 0.0
        # w8 reference
        try:
            q8, s8 = w8q(w.contiguous(), 32)
            wo = w8_decode(x.contiguous(), q8, s8, 32)
            rw = rel(wo, ref)
            t_w8 = bench(lambda: w8_decode(x.contiguous(), q8, s8, 32))
        except Exception:
            rw, t_w8 = -1.0, 0.0
        print(f"{name} M={M}: mm={t_mm:6.1f}us | bf16m={t_bf:6.1f}us(rel{rb:.1e}) "
              f"| w8={t_w8:6.1f}us(rel{rw:.1e}) | mm/bf16m={t_mm/max(t_bf,1e-9):.2f}x")
print("DONE")