#!/usr/bin/env python3
"""b3_hc_down_sk_kernel.py — custom split-K BF16 HC down-projection kernel (gfx1100).

HC mix (GatedResidual._mix_compute) down GEMM: out[M,256] = x[M,8192] @ w.T, w=[256,8192]
bf16 (4MB). On gfx1100 all sglang fused-HC paths are arch-locked (hc_mix_splitk=sm_100
CuTe tcgen05, sm120=(12,0), flydsl/fused=gfx95 aiter) so it falls back to _mix_compute
whose down GEMM hits rocBLAS MT32x32x32 (65us in-graph; memory floor ~7us). This kernel
(split-K bf16, fp32 atomic accum) does it in ~30us (rel ~2e-3, bf16+fp32). Validated:
b3_hc_down_splitk_ab.py (29.7us @M=8) + b3_hc_mix_e2e_test.py (full mix 1.62x, graph-safe).

Used by b3_patch_hc_down_sk_apply.py (TSW7_HC_DOWN_SK=1) to replace GatedResidual.
_mix_compute. Only for the tuned shape K=8192, N=256 (hc_count*hidden==8192, lowrank==256).
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import os

# [HC_DBG] diagnostic: with TSW7_HC_DOWN_SK_DEBUG=1, log kernel-vs-rocBLAS error for
# the first 30 EAGER (non-capture) calls during warmup, to tell whether the custom
# kernel is numerically correct on REAL weights/inputs (round-80 E2E failed GSM8K 4%).
_HC_DEBUG = os.environ.get("TSW7_HC_DOWN_SK_DEBUG") == "1"
_DBG_N = [0]

# tuned config (b3_hc_down_splitk_ab.py sweep): BM16 BN64 BK128 SK8 -> 29.7us @M=8
BM, BN, BK, SK = 16, 64, 128, 8
_KT, _NT = 8192, 256  # tuned K, N


@triton.jit
def hc_down_splitk(X, W, OutF32, M,
                   KK: tl.constexpr, NN: tl.constexpr,
                   BM_: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr, SK_: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM_)
    offs_n = pid_n * BN_ + tl.arange(0, BN_)
    m_mask = offs_m < M
    K_CHUNK: tl.constexpr = KK // SK_
    k0 = pid_k * K_CHUNK
    acc = tl.zeros((BM_, BN_), dtype=tl.float32)
    for kk in tl.range(0, K_CHUNK, BK_):
        offs_k = k0 + kk + tl.arange(0, BK_)
        x = tl.load(X + offs_m[:, None] * KK + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(W + offs_n[:, None] * KK + offs_k[None, :])
        acc += tl.dot(x, tl.trans(w))
    tl.atomic_add(OutF32 + offs_m[:, None] * NN + offs_n[None, :], acc, mask=m_mask[:, None])


_HC_BUF = {}


def hc_down_sk(x, w):
    """out[M,N] = x[M,K] @ w.T via split-K bf16 (fp32 accum). w=[N,K] bf16."""
    M = x.shape[0]
    N, K = w.shape
    if K != _KT or N != _NT or M > BM:
        # defensive: tuned shape only. The kernel computes BM=16 rows (offs_m=arange(0,BM)),
        # so M>BM would leave rows BM..M-1 unwritten (zero) -> garbage. Round-80 bug:
        # prefill/warmup M>16 hit this fallback path and got garbage -> GSM8K 4%. Decode
        # verify is M=8 (<=BM) so it still uses the fast kernel.
        return F.linear(x, w)
    buf = _HC_BUF.get(M)
    if buf is None:
        buf = torch.empty(M, N, dtype=torch.float32, device=x.device)
        _HC_BUF[M] = buf
    buf.zero_()
    hc_down_splitk[(N // BN, SK)](x.contiguous(), w.contiguous(), buf, M, K, N,
                                  BM, BN, BK, SK, num_warps=4)
    out = buf.to(torch.bfloat16)
    if _HC_DEBUG and _DBG_N[0] < 30 and not torch.cuda.is_current_stream_capturing():
        _DBG_N[0] += 1
        ref = F.linear(x, w)
        dm = (out.float() - ref.float()).abs()
        rel = (dm.max() / ref.float().abs().max().clamp_min(1e-9)).item()
        print(f"[HC_DBG] #{_DBG_N[0]} M={M} max_abs={dm.max().item():.4e} rel={rel:.4e}", flush=True)
    return out


def hc_mix_down_sk(hyper_input_normed, input_mix_weight_down, input_mix_weight_up, hc, hs):
    """Drop-in for GatedResidual._mix_compute: down via custom kernel, up+elementwise as-is."""
    g = F.silu(hc_down_sk(hyper_input_normed, input_mix_weight_down) / hc)
    g = F.linear(g, input_mix_weight_up)
    g = torch.sigmoid(g).unflatten(-1, (hc, hs))
    return (g * hyper_input_normed.unflatten(-1, (hc, hs))).mean(dim=-2)
