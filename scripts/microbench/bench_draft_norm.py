#!/usr/bin/env python
"""bench_draft_norm.py — fused Triton RMSNorm vs eager forward_native (draft-model glue).

Old path: real sglang RMSNorm.forward_native (cast+add+pow+mean+rsqrt+mul+cast chain).
New path: single Triton kernel (fp32 accum, bf16 I/O), PLAIN + FUSED_ADD modes.
Method (skill step 3): torch.cuda.graph replay >=100x, M in {1,4,8}, H=2048 bf16,
same-process interleaved A/B, bitwise/flip comparison, rsqrt variant test.
"""
import sys, time
import torch
import triton
import triton.language as tl

sys.path.insert(0, "/root/sglang-verified/python")
from sglang.srt.layers.layernorm import RMSNorm

H = 2048
EPS = 1e-6
DEV = "cuda:0"


@triton.jit
def _rmsnorm_fused_kernel(
    X, RES, W, OUT, RES_OUT,
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_RES: tl.constexpr,
    RSQRT_MODE: tl.constexpr,  # 0: 1/sqrt, 1: tl.rsqrt
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(X + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(RES + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(RES_OUT + row * H + cols, x.to(RES_OUT.dtype.element_ty), mask=mask)
    var = tl.sum(x * x, axis=0) / H
    if RSQRT_MODE == 0:
        rstd = 1.0 / tl.sqrt(var + eps)
    else:
        rstd = tl.rsqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    out = (x * rstd * w).to(OUT.dtype.element_ty)
    tl.store(OUT + row * H + cols, out, mask=mask)


def fused_triton(x, weight, eps, residual=None, rsqrt_mode=0):
    """x: (M,H) contiguous bf16. Returns (out, res_out) or out. Out-of-place."""
    M, Hh = x.shape
    out = torch.empty_like(x)
    if residual is None:
        _rmsnorm_fused_kernel[(M,)](
            x, x, weight, out, out, eps, H=Hh, BLOCK=triton.next_power_of_2(Hh),
            HAS_RES=False, RSQRT_MODE=rsqrt_mode, num_warps=8,
        )
        return out
    res_out = torch.empty_like(residual)
    _rmsnorm_fused_kernel[(M,)](
        x, residual, weight, out, res_out, eps, H=Hh,
        BLOCK=triton.next_power_of_2(Hh), HAS_RES=True, RSQRT_MODE=rsqrt_mode,
        num_warps=8,
    )
    return out, res_out


def graph_time(fn, n=200, warmup=20):
    """Capture fn into a CUDA graph, replay n times, return median ms per call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    # timed replays
    ts = []
    for _ in range(5):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / n)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    torch.manual_seed(0)
    norm = RMSNorm(H, eps=EPS).to(DEV, torch.bfloat16)
    w = norm.weight.data

    for M in (1, 4, 8):
        # realistic-scale activations (hidden states ~N(0,1), residual similar)
        x = (torch.randn(M, H, device=DEV) * 1.0).to(torch.bfloat16)
        res = (torch.randn(M, H, device=DEV) * 0.5).to(torch.bfloat16)

        # ---- numerics: PLAIN ----
        old_p = norm.forward_native(x)
        for mode in (0, 1):
            new_p = fused_triton(x, w, EPS, None, rsqrt_mode=mode)
            same = torch.equal(old_p, new_p)
            flips = (old_p != new_p).sum().item()
            maxd = (old_p.float() - new_p.float()).abs().max().item()
            print(f"M={M} PLAIN  rsqrt_mode={mode}: bitwise={same} flips={flips}/{old_p.numel()} maxdiff={maxd:.3e}")

        # ---- numerics: FUSED_ADD ----
        old_f, old_rf = norm.forward_native(x, res)
        for mode in (0, 1):
            new_f, new_rf = fused_triton(x, w, EPS, res, rsqrt_mode=mode)
            sf = torch.equal(old_f, new_f); sr = torch.equal(old_rf, new_rf)
            ff = (old_f != new_f).sum().item(); fr = (old_rf != new_rf).sum().item()
            md = (old_f.float() - new_f.float()).abs().max().item()
            print(f"M={M} FUSEDA rsqrt_mode={mode}: out bitwise={sf} flips={ff}/{old_f.numel()} maxdiff={md:.3e} | res bitwise={sr} flips={fr}")

        # ---- multi-seed flip rate (rsqrt_mode=0 vs 1) ----
        tot_f0 = tot_f1 = tot_n = 0
        for seed in range(20):
            torch.manual_seed(seed)
            xx = (torch.randn(M, H, device=DEV) * (0.3 + seed % 5 * 0.4)).to(torch.bfloat16)
            rr = (torch.randn(M, H, device=DEV) * 0.7).to(torch.bfloat16)
            of, orf = norm.forward_native(xx, rr)
            nf, nrf = fused_triton(xx, w, EPS, rr, rsqrt_mode=0)
            nf1, _ = fused_triton(xx, w, EPS, rr, rsqrt_mode=1)
            tot_f0 += (of != nf).sum().item(); tot_f1 += (nf1 != of).sum().item(); tot_n += of.numel()
        print(f"M={M} 20-seed flip rate: mode0={tot_f0}/{tot_n} ({100*tot_f0/tot_n:.4f}%)  mode1={tot_f1}/{tot_n} ({100*tot_f1/tot_n:.4f}%)")

        # ---- timing: interleaved A/B, graph replay ----
        def old_plain():
            return norm.forward_native(x)
        def old_fused():
            return norm.forward_native(x, res)
        def new_plain(m=0):
            return fused_triton(x, w, EPS, None, rsqrt_mode=m)
        def new_fused(m=0):
            return fused_triton(x, w, EPS, res, rsqrt_mode=m)

        # interleaved confirmation: 3 independent capture+time runs, take median
        def med3(fn):
            vals = sorted(graph_time(fn) for _ in range(3))
            return vals[1]
        t_op = med3(old_plain); t_np = med3(new_plain)
        t_of = med3(old_fused); t_nf = med3(new_fused)
        print(f"M={M} TIMING ms/call: PLAIN old={t_op:.4f} new={t_np:.4f} ({100*(t_op-t_np)/t_op:+.1f}%) | "
              f"FUSEDA old={t_of:.4f} new={t_nf:.4f} ({100*(t_of-t_nf)/t_of:+.1f}%)")
        print()


if __name__ == "__main__":
    main()