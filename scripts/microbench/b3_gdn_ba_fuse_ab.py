#!/usr/bin/env python3
"""b3_gdn_ba_fuse_ab.py — validate fusing GDN in_proj_ba (N=64) into in_proj_qkvz (N=12288).
Motivation: w4a8_supported requires N>=640, so the small in_proj_ba (N=64) falls through to
rocblas (cijk). Fusing it into in_proj_qkvz -> N=12352 (>=640, w4a8-supported) eliminates
that fall-through. Compare (M=1/8, K=2048):
  current: w4a8_decode(x, qkvz[12288]) + torch.mm(x, ba[64])   [ba stays bf16]
  fused:   w4a8_decode(x, fused[12352])                          [ba portion W4-quantized]
Also an mm-proxy (isolate fusion effect from w4a8). Correctness: fused ba cols vs mm ref.
Run: HIP_VISIBLE_DEVICES=0 python b3_gdn_ba_fuse_ab.py
"""
import sys, time
import torch

sys.path.insert(0, "/workspace")
import ts_bf16
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
    quantize4, w4a8_decode, w4a8_supported,
)

torch.manual_seed(0)
dev = "cuda"
K = 2048
N_QKVZ = 12288   # in_proj_qkv (8192) + in_proj_z (4096)
N_BA = 64        # in_proj_ba (b 32 + a 32)
N_FUSE = N_QKVZ + N_BA


def bench(fn, n=200, warm=50):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def rel(a, ref):
    return ((a.float() - ref.float()).abs().max() / (ref.float().abs().max() + 1e-9)).item()


print(f"w4a8_supported qkvz M=1/8: {w4a8_supported(1,N_QKVZ,K)}/{w4a8_supported(8,N_QKVZ,K)}"
      f"  fused: {w4a8_supported(1,N_FUSE,K)}/{w4a8_supported(8,N_FUSE,K)}"
      f"  ba(N=64): {w4a8_supported(1,N_BA,K)}")

qkvz_w = (torch.randn(N_QKVZ, K, dtype=torch.bfloat16, device=dev) * 0.02)
ba_w = (torch.randn(N_BA, K, dtype=torch.bfloat16, device=dev) * 0.02)
fuse_w = torch.cat([qkvz_w, ba_w], dim=0).contiguous()
qkvz_pk, qkvz_sc = quantize4(qkvz_w)
fuse_pk, fuse_sc = quantize4(fuse_w)

for M in (1, 8):
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    # current: w4a8f qkvz + bf16 mm ba
    def cur():
        o1 = w4a8_decode(x, qkvz_pk, qkvz_sc)
        o2 = torch.mm(x, ba_w.T)
        return o1, o2
    # fused: single w4a8f
    def fus():
        return w4a8_decode(x, fuse_pk, fuse_sc)
    # mm proxy (isolate fusion from w4a8)
    def cur_mm():
        return torch.mm(x, qkvz_w.T), torch.mm(x, ba_w.T)
    def fus_mm():
        return torch.mm(x, fuse_w.T)

    t_cur = bench(cur)
    t_fus = bench(fus)
    t_cur_mm = bench(cur_mm)
    t_fus_mm = bench(fus_mm)

    # correctness: fused ba cols (last N_BA) vs mm ref
    ref_ba = torch.mm(x, ba_w.T)
    fused_out = fus()
    fused_ba = fused_out[:, N_QKVZ:]
    r = rel(fused_ba, ref_ba)
    # also qkvz portion correctness (w4a8 vs mm)
    ref_q = torch.mm(x, qkvz_w.T)
    r_q = rel(fused_out[:, :N_QKVZ], ref_q)

    print(f"M={M}: cur(w4a8f+mm)={t_cur:6.1f}us  fused(w4a8f)={t_fus:6.1f}us  "
          f"save={(t_cur-t_fus)/t_cur*100:5.1f}%  | mm-proxy cur={t_cur_mm:6.1f} fused={t_fus_mm:6.1f} "
          f"save={(t_cur_mm-t_fus_mm)/t_cur_mm*100:5.1f}%  | rel(ba)={r:.1e} rel(qkvz)={r_q:.1e}",
          flush=True)
print("DONE")