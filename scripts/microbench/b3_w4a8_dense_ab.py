#!/usr/bin/env python3
"""w4a8 dense-projection A/B (GPU3): mm vs w8_decode vs w4a8_decode on the
attention projection shapes that currently carry w8 copies (q/o; N>=1024,
K%32==0). Reports eligibility, speed, and rel-err vs the bf16 mm reference.

q_proj [4096,2048], o_proj [2048,4096] (hidden=2048, heads=16, head_dim=256).
Run: HIP_VISIBLE_DEVICES=3 python b3_w4a8_dense_ab.py
"""
import sys, time
import torch

sys.path.insert(0, "/workspace")
import ts_bf16
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
    quantize4, w4a8_decode, w4a8_supported,
)
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as w8q, w8_decode

torch.manual_seed(0)
dev = "cuda"
SHAPES = {"q_proj": (4096, 2048), "o_proj": (2048, 4096)}


def bench(fn, n=200, warm=50):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def relerr(a, ref):
    return ((a.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


for name, (N, K) in SHAPES.items():
    for M in (1, 8):
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)
        ref = torch.mm(x, w.T)
        q8, s8 = w8q(w.contiguous(), 32)
        w8o = w8_decode(x.contiguous(), q8, s8, 32)
        sup = w4a8_supported(M, N, K)
        t_mm = bench(lambda: torch.mm(x, w.T))
        t_w8 = bench(lambda: w8_decode(x.contiguous(), q8, s8, 32))
        r8 = relerr(w8o, ref)
        if sup:
            pk, sc = quantize4(w.contiguous())
            w4o = w4a8_decode(x.contiguous(), pk, sc)
            t_w4 = bench(lambda: w4a8_decode(x.contiguous(), pk, sc))
            r4 = relerr(w4o, ref)
            print(f"{name} N={N} K={K} M={M} sup={sup}: mm={t_mm:6.0f}us | "
                  f"w8={t_w8:6.0f}us(rel{r8:.1e}) | w4a8={t_w4:6.0f}us(rel{r4:.1e}) | "
                  f"w8/w4a8={t_w8/t_w4:.2f}x")
        else:
            print(f"{name} N={N} K={K} M={M} sup={sup}: mm={t_mm:6.0f}us | "
                  f"w8={t_w8:6.0f}us(rel{r8:.1e}) | w4a8=N/A")
print("DONE")