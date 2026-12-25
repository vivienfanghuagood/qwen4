#!/usr/bin/env python3
"""hc_mix W8A8 mapping validation (standalone, GPU3).

Verifies the Round-60 mapping design: can tokenspeed's W8A8 hc_mix
(hc_mix_decode.hc_mix) reproduce sglang's bf16 fused_hc_mix when fed
  projected = x @ w_down.T,  scale = 1/hc,  up = W8A8-quantized w_up,
  normalized = x,  has_inj = False ?

Also triple-checks the math with a manual torch reference, and times both.
Run: HIP_VISIBLE_DEVICES=3 python hc_mix_map_ab.py
"""
import sys, time
import torch

sys.path.insert(0, "/workspace")
import ts_bf16  # installs the tokenspeed_triton->triton shim

# Compat shim: tokenspeed kernels call `.reinterpret` (newer gluon); triton 3.6.0
# exposes it as `_reinterpret`. Alias it so hc_mix_decode/hc3_decode compile.
from triton.experimental.gluon.language._core import shared_memory_descriptor as _SMD
if not hasattr(_SMD, "reinterpret"):
    _SMD.reinterpret = _SMD._reinterpret
    print("[shim] shared_memory_descriptor.reinterpret aliased to _reinterpret")

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
from tokenspeed_kernel_amd.ops.gfx120x.gemm.hc_mix_decode import hc_mix as ts_hc_mix
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as w8_quantize

torch.manual_seed(0)
dev = "cuda"
M, HC, HS, LR = 8, 4, 2048, 256
K = HC * HS  # 8192

x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
w_down = (torch.randn(LR, K, dtype=torch.bfloat16, device=dev) * 0.02)
w_up = (torch.randn(HC * HS, LR, dtype=torch.bfloat16, device=dev) * 0.02)


def manual_mix(x, w_down, w_up, hc, hs):
    """Manual torch reference of sglang's _hc_mix_persistent_kernel math."""
    t_raw = x.float() @ w_down.float().T          # [M, LR] down projection
    a = t_raw / hc
    t = a * torch.sigmoid(a)                       # silu
    acc = t @ w_up.float().T                       # [M, HC*HS] up projection
    gate = torch.sigmoid(acc).reshape(M, hc, hs)
    xg = x.float().reshape(M, hc, hs)
    return ((gate * xg).sum(dim=1) / hc).to(torch.bfloat16)


# --- references ---
ref_fused = fused_hc_mix(x.contiguous(), w_down.contiguous(), w_up.contiguous(), HC, HS)
ref_manual = manual_mix(x, w_down, w_up, HC, HS)
d_fm = (ref_fused.float() - ref_manual.float()).abs()
print(f"[math] fused vs manual: max_abs={d_fm.max().item():.4e} "
      f"rel={(d_fm.max()/ref_manual.float().abs().max()).item():.3e}")

# --- proposed: tokenspeed W8A8 hc_mix ---
projected = (x @ w_down.T).contiguous()            # [M, LR]  (has_inj=False)
q, s = w8_quantize(w_up.contiguous(), 32)
print(f"[quant] w_up -> q{tuple(q.shape)} {q.dtype}  s{tuple(s.shape)} {s.dtype}")
# hc_mix expects up_q viewed as int32 inside; pass q (int8) and s directly
mixed, inj = ts_hc_mix(projected, 1.0 / HC, q, s, x.contiguous(), LR, HC, HS)
print(f"[shape] mixed={tuple(mixed.shape)} inj={None if inj is None else tuple(inj.shape)}")

d = (ref_fused.float() - mixed.float()).abs()
rel = (d.max() / ref_fused.float().abs().max()).item()
print(f"[NUMCMP] fused(bf16) vs tokenspeed(W8A8): max_abs={d.max().item():.4e} rel={rel:.3e}")
# per-channel sanity
print(f"  ref range [{ref_fused.float().min().item():.3f},{ref_fused.float().max().item():.3f}] "
      f"mixed range [{mixed.float().min().item():.3f},{mixed.float().max().item():.3f}]")


def bench(fn, n=200, warm=50):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


t_fused = bench(lambda: fused_hc_mix(x, w_down, w_up, HC, HS))
t_proj = bench(lambda: x @ w_down.T)
t_mix = bench(lambda: ts_hc_mix(projected, 1.0 / HC, q, s, x, LR, HC, HS))
print(f"[TIME] fused_hc_mix={t_fused:.1f}us  |  down_gemm={t_proj:.1f}us + ts_hc_mix={t_mix:.1f}us "
      f"= {t_proj + t_mix:.1f}us  ({t_fused/(t_proj+t_mix):.2f}x)")
print("DONE")