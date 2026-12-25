#!/usr/bin/env python3
"""b3_w4a8_lm_ab.py — A/B: tokenspeed w4a8_decode (W4 weights + A8 activations)
for lm_head [248320, 2048] (the single biggest decode GEMM, ~1.6ms/window on
rocBLAS Cijk at M=8) vs torch.mm bf16 and w8_decode. Reports speed + relerr.
Run: HIP_VISIBLE_DEVICES=3 python3 b3_w4a8_lm_ab.py
"""
import os, sys, time
sys.path.insert(0, "/workspace")
import torch
from ts_bf16 import ts_bf16_gemv  # shim
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4, w4a8_decode, w4a8_supported
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as q8, w8_decode

N, K = 248320, 2048

def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = "cuda"
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
    print("quantizing W4...")
    packed, sc = quantize4(w.contiguous())
    print("quantizing W8...")
    q, s = q8(w.contiguous(), 32)
    for M in (1, 8):
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        ref = torch.mm(x, w.t())
        t_mm = bench(lambda: torch.mm(x, w.t()))
        # W4A8
        sup = w4a8_supported(M, N, K)
        if sup:
            out4 = w4a8_decode(x.contiguous(), packed, sc)
            rel4 = (out4.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
            t4 = bench(lambda: w4a8_decode(x, packed, sc))
        else:
            rel4, t4 = float("nan"), float("nan")
        # W8
        out8 = w8_decode(x.contiguous(), q, s, 32)
        rel8 = (out8.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
        t8 = bench(lambda: w8_decode(x, q, s, 32))
        print(f"M={M}: mm={t_mm:7.1f}us | w4a8={t4:7.1f}us ({t_mm/t4:4.2f}x, rel={rel4:.2e}, sup={sup}) | w8={t8:7.1f}us ({t_mm/t8:4.2f}x, rel={rel8:.2e})")

if __name__ == "__main__":
    main()