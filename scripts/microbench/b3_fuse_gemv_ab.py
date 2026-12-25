#!/usr/bin/env python3
"""b3_fuse_gemv_ab.py — validate the cijk fusion lever.
cijk decode = ~560 small-N (N<1024) projections/window, each ~13.5us and LAUNCH-OVERHEAD
dominated (N=64 = 256KB weights = 0.4us of memory but 13.5us wall). Hypothesis: fusing
several small GEMVs into ONE larger GEMV (concatenated weights) amortizes launch overhead.
Test: 3x separate GEMV (N=512,K=2048) vs 1x fused GEMV (N=1536,K=2048), M=1/8,
      torch.mm and bf16m_decode. If fused ~= single-small time, fusion saves ~2/3 launches.
Run: HIP_VISIBLE_DEVICES=0 python b3_fuse_gemv_ab.py
"""
import sys, time
import torch

sys.path.insert(0, "/workspace")
import ts_bf16
from tokenspeed_kernel_amd.ops.gfx120x.gemm.bf16m_decode import bf16m_decode

torch.manual_seed(0)
dev = "cuda"
K = 2048


def bench(fn, n=300, warm=60):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


for M in (1, 8):
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    # 3 separate small GEMVs (N=512 each)
    w1 = torch.randn(512, K, dtype=torch.bfloat16, device=dev) * 0.02
    w2 = torch.randn(512, K, dtype=torch.bfloat16, device=dev) * 0.02
    w3 = torch.randn(512, K, dtype=torch.bfloat16, device=dev) * 0.02
    # 1 fused GEMV (N=1536)
    wf = torch.cat([w1, w2, w3], dim=0).contiguous()

    def three_mm():
        return torch.mm(x, w1.T), torch.mm(x, w2.T), torch.mm(x, w3.T)

    def one_mm():
        return torch.mm(x, wf.T)

    def three_bf():
        return bf16m_decode(x, w1), bf16m_decode(x, w2), bf16m_decode(x, w3)

    def one_bf():
        return bf16m_decode(x, wf)

    # correctness of fused vs separate
    o_sep = torch.cat([torch.mm(x, w1.T), torch.mm(x, w2.T), torch.mm(x, w3.T)], dim=1)
    o_fus = torch.mm(x, wf.T)
    rel = ((o_sep - o_fus).abs().max() / o_sep.abs().max()).item()

    t3 = bench(three_mm)
    t1 = bench(one_mm)
    t3b = bench(three_bf)
    t1b = bench(one_bf)
    print(f"M={M}: mm 3xN512={t3:6.1f}us  1xN1536={t1:6.1f}us  save={(t3-t1)/t3*100:4.1f}%  "
          f"| bf16m 3x={t3b:6.1f} 1x={t1b:6.1f}  save={(t3b-t1b)/t3b*100:4.1f}%  | rel(fused)={rel:.1e}",
          flush=True)
print("DONE")