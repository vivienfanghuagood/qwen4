"""R90 microbench: fc [2048,10240] bf16 F.linear vs W4A8 vs bf16m.
fc is a plain nn.Linear (dflash.py) -> bypasses quant_method -> never W4-attached.
Memory-bound: 42MB bf16 weights @ ~467GB/s = ~90us. W4 halves weight bytes.
Graph replay >=100, M=1/4/8, numerical compare vs bf16 F.linear.
"""
import os, sys, time
os.environ.setdefault("TSW7_DENSE_W4", "1")
sys.path.insert(0, "/workspace")
import torch
import ts_bf16  # shim
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4

torch.cuda.set_device(0)
dev = "cuda"
N, K = 2048, 10240  # fc: [out, in] = [2048, 5*2048]

torch.manual_seed(0)
w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
pk, sc = quantize4(w.contiguous())
print(f"quantize4 ok: packed {tuple(pk.shape)} {pk.dtype}, scales {tuple(sc.shape)} {sc.dtype}")

from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import w4a8_decode as w4_decode

def bench(fn, it=200):
    for _ in range(20): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / it * 1e6

for M in (1, 4, 8):
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.05
    ref = torch.nn.functional.linear(x, w)
    t_lin = bench(lambda: torch.nn.functional.linear(x, w))
    t_w4 = bench(lambda: w4_decode(x.contiguous(), pk, sc))
    out_w4 = w4_decode(x.contiguous(), pk, sc)
    err = (out_w4.float() - ref.float()).abs().max().item()
    rel = err / ref.float().abs().max().item()
    cos = torch.nn.functional.cosine_similarity(out_w4.float().flatten(), ref.float().flatten(), dim=0).item()
    print(f"M={M}: F.linear {t_lin:6.1f}us | w4a8 {t_w4:6.1f}us | speedup {t_lin/t_w4:4.2f}x | maxerr {err:.4f} rel {rel:.4f} cos {cos:.6f}")
