#!/usr/bin/env python3
"""B3-route microbench (R88): MoE router fast path.
Part 1: gate GEMM [M,2048]x[256,2048]: F.linear (rocBLAS Cijk) vs bf16m_decode.
Part 2: topk sequence: torch raw-logits path (topk+float+gather+softmax8+copies)
        vs single-launch triton softmax_topk (tokenspeed port).
Graph-replay timed, M=1/4/8, numcmp vs fp64 ref / current path. GPU0 only.
"""
import sys, torch, triton, triton.language as tl
sys.path.insert(0, "/workspace")
from ts_bf16 import bf16m_decode, bf16m_supported

DEV = "cuda"
E, K, TOPK = 256, 2048, 8
MS = [1, 4, 8]

def timeit(fn, it=100, reps=5):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(it): fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    g.replay(); torch.cuda.synchronize(); s.record()
    for _ in range(reps): g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / (reps * it) * 1e3  # us

# ---------------- Part 1: gate GEMM ----------------
print(f"== gate GEMM [M,{K}] x [{E},{K}] (router, bf16) ==")
w = (torch.randn(E, K, device=DEV, dtype=torch.bfloat16) * 0.05)
for M in MS:
    x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
    ref = (x.double() @ w.double().T)
    rms = ref.pow(2).mean().sqrt().item()
    lin = torch.nn.functional.linear(x, w)
    e_lin = ((lin.double() - ref).abs().max() / rms).item()
    t_lin = timeit(lambda: torch.nn.functional.linear(x, w))
    ok = bf16m_supported(M, E, K)
    if ok:
        bm = bf16m_decode(x, w)
        e_bm = ((bm.double() - ref).abs().max() / rms).item()
        e_diff = ((bm.double() - lin.double()).abs().max() / rms).item()
        t_bm = timeit(lambda: bf16m_decode(x, w))
        print(f"  M={M}: linear {t_lin:6.2f}us (relerr {e_lin:.4f}) | bf16m {t_bm:6.2f}us "
              f"x{t_lin/t_bm:.2f} (relerr {e_bm:.4f}, vs-linear {e_diff:.4f})")
    else:
        print(f"  M={M}: linear {t_lin:6.2f}us (relerr {e_lin:.4f}) | bf16m UNSUPPORTED")

# ---------------- Part 2: softmax topk ----------------
@triton.jit
def _f32_ordered_key(value):
    bits = value.to(tl.uint32, bitcast=True)
    sign = tl.full(bits.shape, 0x80000000, tl.uint32)
    full = tl.full(bits.shape, 0xFFFFFFFF, tl.uint32)
    return bits ^ tl.where((bits & sign) != 0, full, sign)

@triton.jit
def _softmax_topk_kernel(logits_ptr, weights_ptr, ids_ptr,
                         stride_lm, stride_le, stride_wm, stride_wk,
                         stride_im, stride_ik,
                         NUM_EXPERTS: tl.constexpr, BLOCK_EXPERTS: tl.constexpr,
                         TOPK: tl.constexpr, TOPK_PAD: tl.constexpr,
                         RENORMALIZE: tl.constexpr):
    token = tl.program_id(0)
    expert = tl.arange(0, BLOCK_EXPERTS)
    valid = expert < NUM_EXPERTS
    logits = tl.load(logits_ptr + token * stride_lm + expert * stride_le,
                     mask=valid, other=-float("inf")).to(tl.float32)
    logits = tl.where(logits == 0.0, 0.0, logits)
    packed = (_f32_ordered_key(logits).to(tl.uint64) << 32) | \
             (BLOCK_EXPERTS - expert).to(tl.uint64)
    packed = tl.where(valid, packed, 0)
    selected = tl.topk(packed, TOPK_PAD, dim=0)
    selected_ids = (BLOCK_EXPERTS - (selected & 0xFFFFFFFF).to(tl.int32)).to(tl.int32)
    rank = tl.arange(0, TOPK_PAD)
    selected_mask = rank < TOPK
    selected_logits = tl.load(logits_ptr + token * stride_lm + selected_ids * stride_le,
                              mask=selected_mask, other=-float("inf")).to(tl.float32)
    if RENORMALIZE:
        max_logit = tl.max(selected_logits, axis=0)
        numerators = tl.where(selected_mask, tl.exp(selected_logits - max_logit), 0.0)
    else:
        max_logit = tl.max(logits, axis=0)
        all_exp = tl.where(valid, tl.exp(logits - max_logit), 0.0)
        numerators = tl.where(selected_mask, tl.exp(selected_logits - max_logit), 0.0)
    denominator = tl.sum(numerators, axis=0) if RENORMALIZE else tl.sum(all_exp, axis=0)
    weights = numerators / denominator
    tl.store(weights_ptr + token * stride_wm + rank * stride_wk, weights, mask=selected_mask)
    tl.store(ids_ptr + token * stride_im + rank * stride_ik, selected_ids, mask=selected_mask)

def t_softmax_topk(logits, weights, ids, renormalize=True):
    M = logits.shape[0]
    _softmax_topk_kernel[(M,)](
        logits, weights, ids,
        logits.stride(0), logits.stride(1),
        weights.stride(0), weights.stride(1),
        ids.stride(0), ids.stride(1),
        NUM_EXPERTS=E, BLOCK_EXPERTS=256, TOPK=TOPK, TOPK_PAD=8,
        RENORMALIZE=renormalize, num_warps=4, num_stages=1)

def torch_path(logits):
    """current fused_topk_softmax_torch_raw_logits + copy_ into preallocated"""
    M = logits.shape[0]
    tw = torch.empty(M, TOPK, dtype=torch.float32, device=DEV)
    ti = torch.empty(M, TOPK, dtype=torch.int32, device=DEV)
    _, ids = torch.topk(logits, k=TOPK, dim=-1, sorted=False)
    lg = logits.float()
    wts = lg.gather(1, ids)
    wts = torch.nn.functional.softmax(wts, dim=-1, dtype=torch.float32)
    tw.copy_(wts.to(torch.float32)); ti.copy_(ids.to(torch.int32))
    return tw, ti

print(f"\n== softmax topk [M,{E}] top-{TOPK} renorm ==")
torch.manual_seed(0)
for M in MS:
    # realistic-ish logits
    x = torch.randn(M, E, device=DEV, dtype=torch.bfloat16) * 1.5
    # adversarial ties: many exact duplicates
    xt = (torch.randn(M, 32, device=DEV, dtype=torch.bfloat16) * 1.5)
    x2 = xt.repeat(1, E // 32)
    for name, lg in (("rand", x), ("ties", x2)):
        tw = torch.empty(M, TOPK, dtype=torch.float32, device=DEV)
        ti = torch.empty(M, TOPK, dtype=torch.int32, device=DEV)
        # warm + correctness
        rw, ri = torch_path(lg)
        t_softmax_topk(lg, tw, ti)
        torch.cuda.synchronize()
        id_match = (ri.sort(dim=1).values == ti.sort(dim=1).values).all().item()
        werr = (rw - tw).abs().max().item()
        # fp64 reference weights (softmax over selected by fp32-key order)
        ref_ids = torch.topk(lg.float(), TOPK, dim=-1).indices  # fp32 ordered
        ref_w = torch.nn.functional.softmax(lg.float().gather(1, ref_ids), dim=-1, dtype=torch.float32)
        ref_err = (ref_w - tw).abs().max().item()
        t_torch = timeit(lambda: torch_path(lg))
        t_tri = timeit(lambda: t_softmax_topk(lg, tw, ti))
        print(f"  M={M} {name:4s}: torch {t_torch:6.2f}us | triton {t_tri:6.2f}us x{t_torch/t_tri:.2f} "
              f"| ids_match_torch {id_match} w_err_vs_torch {werr:.2e} w_err_vs_fp32ref {ref_err:.2e}")
print("done")