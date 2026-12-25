#!/usr/bin/env python3
"""b3_w8_ab.py — A/B: tokenspeed w8_decode (weight-only INT8, group=32) vs
torch.mm bf16, for the dense projection shapes that currently hit rocBLAS
Cijk in the B1+B2a server (k/v N=512, shared down K=512, etc.) plus the
bf16m-covered shapes for comparison. Reports speedup + relerr vs bf16 mm.
Run standalone: HIP_VISIBLE_DEVICES=3 python3 b3_w8_ab.py
"""
import os, sys, time
os.environ.setdefault("TS_BF16_GEMV", "1")  # before ts_bf16 import (module-level ENABLE)
sys.path.insert(0, "/workspace")
import torch

# ts_bf16 first: it installs the tokenspeed_triton->triton sys.modules shim that
# tokenspeed_kernel_amd._triton requires.
try:
    from ts_bf16 import ts_bf16_gemv
except Exception:
    ts_bf16_gemv = None
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize, w8_decode

SHAPES = [
    ("k_proj",    512, 2048),
    ("v_proj",    512, 2048),
    ("sh_down",  2048, 512),
    ("q_proj",   4096, 2048),
    ("o_proj",   2048, 4096),
    ("gdn_in",   6144, 2048),
    ("lm_head", 248320, 2048),
    ("draft_fc", 4096, 10240),
]

def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us

def main():
    assert torch.cuda.is_available()
    dev = "cuda"
    for M in (1, 8):
        print(f"== M={M} ==")
        for name, N, K in SHAPES:
            if N % 256 or K % 32:
                print(f"{name:9s} N={N:6d} K={K:5d}  skip(shape)")
                continue
            w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
            x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
            ref = torch.mm(x, w.t())
            q, s = quantize(w.contiguous(), 32)
            try:
                out = w8_decode(x.contiguous(), q, s, 32)
                err = (out.float() - ref.float()).abs().max().item()
                rel = err / ref.float().abs().max().item()
                t_w8 = bench(lambda: w8_decode(x, q, s, 32))
            except Exception as e:
                print(f"{name:9s} N={N:6d} K={K:5d}  W8 FAIL {str(e)[:60]}")
                continue
            t_mm = bench(lambda: torch.mm(x, w.t()))
            t_bf = None
            if ts_bf16_gemv is not None and M <= 16:
                import os
                os.environ["TS_BF16_GEMV"] = "1"
                r = ts_bf16_gemv(x, w)
                if r is not None:
                    t_bf = bench(lambda: ts_bf16_gemv(x, w))
            line = f"{name:9s} N={N:6d} K={K:5d}  mm={t_mm:7.1f}us w8={t_w8:7.1f}us ({t_mm/t_w8:4.2f}x) rel={rel:.2e}"
            if t_bf:
                line += f"  bf16m={t_bf:7.1f}us ({t_mm/t_bf:4.2f}x)"
            print(line)

if __name__ == "__main__":
    main()