# EXPERIMENT (TSW7_ROUTE=1; copy of runs/wq8/route.py): MoE router in one launch for decode: logits = x @ Wg.T (bf16m GEMV, BF16 out),
# x quantized to the A8 MoE layout (quantize_a8.py) by the first CTAs, and the last CTA to finish (atomic counter,
# self-resetting) computes softmax top-k exactly like tokenspeed_kernel/ops/moe/_triton/softmax_topk.py
# (ordered-key max with lowest-id ties, renormalized softmax over the selected logits).
import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


@gluon.jit
def _dot2(a, b):
    return gl.inline_asm_elementwise("v_dot2_f32_bf16 $0, $1, $2, 0", "=v,v,v", [a, b],
                                     dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _inv_l01(dep):
    return gl.inline_asm_elementwise("buffer_gl1_inv\n\tbuffer_gl0_inv\n\tv_mov_b32 $0, $1", "=v,v", [dep],
                                     dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _quant_unit(X, XM, XW, XWM, XS, XSM, row, g0, K: gl.constexpr):
    # 32 groups (g0 .. g0+31) of one row -> A8 words/exponents; same math and layout as quantize_a8_kernel.
    NW: gl.constexpr = gl.num_warps()
    L: gl.constexpr = gl.BlockedLayout([1, 4 // NW, 8], [32, 1, 1], [1, NW, 1], [2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(2, L)
    g = g0 + gl.arange(0, 32, gl.SliceLayout(1, WL))
    w = gl.arange(0, 4, gl.SliceLayout(0, WL))
    i = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, L)))
    valid = g < K // 32
    x = gl.load(X + row * XM + (g[:, None] * 32 + w[None, :] * 8)[:, :, None] + i[None, None, :],
                mask=valid[:, None, None], other=0.0).to(gl.float32)
    amax = gl.max(gl.max(gl.abs(x), 2), 1)
    e = gl.where(amax > 0, gl.ceil(gl.log2(amax * (1.0 / 127.0))), -128.0)
    e = gl.minimum(gl.maximum(e, -128.0), 126.0)
    v = x * gl.exp2(-e)[:, None, None]
    v = gl.minimum(gl.maximum(v, -127.0), 127.0)
    q = (v + 12582912.0).to(gl.int32, bitcast=True) & 0xFF
    shift = ((i // 2) * 8)[None, None, :]
    odd = (i % 2 == 1)[None, None, :]
    low = gl.sum(gl.where(odd, 0, q << shift), 2)
    high = gl.sum(gl.where(odd, q << shift, 0), 2)
    index = g[:, None] * 4 + w[None, :]
    gl.store(XW + row * XWM + index, low, valid[:, None])
    gl.store(XW + row * XWM + K // 8 + index, high, valid[:, None])
    gl.store(XS + row * XSM + g, (e + 128.0).to(gl.int32).to(gl.uint8), valid)


@gluon.jit(do_not_specialize=("M", "XM"))
def route_kernel(X, XM, W, Out, M, N, XB, XW, XWM, XS, XSM, CNT, IDS, WTS,
                 K: gl.constexpr, MP: gl.constexpr, R: gl.constexpr, VW: gl.constexpr, TK: gl.constexpr,
                 WN: gl.constexpr, WK: gl.constexpr, TOPK: gl.constexpr, BE: gl.constexpr, RENORM: gl.constexpr,
                 SCALE: gl.constexpr, QUANT: gl.constexpr, EV: gl.constexpr = 0):
    NW: gl.constexpr = WN * WK
    TR: gl.constexpr = 32 // TK
    L: gl.constexpr = gl.BlockedLayout([MP, R, 1, VW], [1, TR, TK, 1], [1, WN, WK, 1], [3, 2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    ACL: gl.constexpr = gl.SliceLayout(3, L)
    BLOCK_N: gl.constexpr = R * TR * WN
    KL: gl.constexpr = TK * WK
    KW: gl.constexpr = K // 2
    BKW: gl.constexpr = KL * VW
    NIT: gl.constexpr = KW // BKW
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(N, BLOCK_N)
    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(2, WL)))
    rl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
    rv = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    qk = rl[None, :, None] * VW + rv[None, None, :]
    rows = gl.minimum(pid * BLOCK_N + rn, N - 1).to(gl.int64)
    w = gl.load(W + rows[:, None, None] * KW + qk)

    a_smem = gl.allocate_shared_memory(gl.int32, [NIT, MP, KL, VW], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
    am = gl.minimum(gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, AL))), M - 1).to(gl.int64)
    al = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, AL)))
    av = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, AL)))
    x_ptr = X + am[:, None, None] * (XM // 2) + al[None, :, None] * VW + av[None, None, :]
    for c in range(NIT):
        a_smem.index(c).store(gl.load(x_ptr + c * BKW))
    if QUANT:
        NU: gl.constexpr = (K // 32 + 31) // 32
        for u in range(pid, M * NU, nprog):
            _quant_unit(XB, XM, XW, XWM, XS, XSM, u // NU, (u % NU) * 32, K)
    gl.barrier()

    for tile in range(pid, ntiles, nprog):
        nrows = gl.minimum((tile + nprog) * BLOCK_N + rn, N - 1).to(gl.int64)
        acc = gl.zeros([MP, BLOCK_N, KL], gl.float32, ACL)
        for it in range(NIT):
            last = it + 1 == NIT
            kn = (it + 1) % NIT
            pr = gl.where(last, nrows, rows)
            w_next = gl.load(W + pr[:, None, None] * KW + kn * BKW + qk)
            a = a_smem.index(it).load(AL)
            a4, w4 = gl.broadcast(a[:, None, :, :], w[None, :, :, :])
            acc += gl.sum(_dot2(a4, w4), 3)
            w = w_next
        y = gl.sum(acc, 2).to(gl.bfloat16)
        OL: gl.constexpr = gl.SliceLayout(2, ACL)
        om = gl.arange(0, MP, gl.SliceLayout(1, OL))
        on = tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, OL))
        gl.store(Out + om[:, None] * N + on[None, :], y, mask=(om[:, None] < M) & (on[None, :] < N))
        rows = nrows

    # ---- last CTA: softmax top-k over the BF16 logits of all M rows
    gl.barrier()
    old = gl.atomic_add(CNT, 1, sem="acq_rel", scope="gpu")
    if old == nprog - 1:
        gl.atomic_xchg(CNT, 0, sem="relaxed", scope="gpu")
        TL: gl.constexpr = gl.BlockedLayout([1, BE // 32], [1, 32], [NW, 1], [1, 0])
        ZL: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
        _inv_l01(gl.zeros([1], gl.int32, ZL))
        tm = gl.arange(0, MP, gl.SliceLayout(1, TL))
        te = gl.arange(0, BE, gl.SliceLayout(0, TL))
        valid = (te < N)[None, :] & (tm < M)[:, None]
        lg = gl.load(Out + tm[:, None] * N + te[None, :], mask=valid, other=-float("inf"), volatile=True).to(gl.float32)
        lg = gl.where(lg == 0.0, 0.0, lg)
        bits = lg.to(gl.int32, bitcast=True)
        # Signed-ordered key (same order as the stock uint32 key), then (key, BE - expert) packed in int64.
        key = gl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
        packed = (key.to(gl.int64) << 32) | (BE - te)[None, :].to(gl.int64)
        NEG: gl.constexpr = -9223372036854775807 - 1
        packed = gl.where(valid, packed, NEG)
        kr = gl.arange(0, 8, gl.SliceLayout(0, TL))
        sel_ids = gl.zeros([MP, 8], gl.int32, TL)
        sel_lg = gl.full([MP, 8], -float("inf"), gl.float32, TL)
        for r in gl.static_range(TOPK):
            best = gl.max(packed, 1)                                     # [MP]
            bid = BE - (best & 0xFFFFFFFF).to(gl.int32)
            hit = te[None, :] == bid[:, None]
            blg = gl.max(gl.where(hit, lg, -float("inf")), 1)
            sel_ids = gl.where(kr[None, :] == r, bid[:, None], sel_ids)
            sel_lg = gl.where(kr[None, :] == r, blg[:, None], sel_lg)
            packed = gl.where(hit, NEG, packed)
        smask = kr[None, :] < TOPK
        if RENORM:
            mx = gl.max(sel_lg, 1)
            if EV % 2 == 1:
                num = gl.where(smask, gl.exp2((sel_lg - mx[:, None]) * 1.4426950408889634), 0.0)
            else:
                num = gl.where(smask, gl.exp(sel_lg - mx[:, None]), 0.0)
            den = gl.sum(num, 1)
        else:
            mx = gl.max(lg, 1)
            num = gl.where(smask, gl.exp(sel_lg - mx[:, None]), 0.0)
            den = gl.sum(gl.where(valid, gl.exp(lg - mx[:, None]), 0.0), 1)
        if EV >= 2:
            wts = gl.fdiv(num, gl.broadcast(num, den[:, None])[1]) * SCALE
        else:
            wts = num / den[:, None] * SCALE
        omask = smask & (tm < M)[:, None]
        gl.store(IDS + tm[:, None] * TOPK + kr[None, :], sel_ids, mask=omask)
        gl.store(WTS + tm[:, None] * TOPK + kr[None, :], wts, mask=omask)


_CNT = {}


def route(x, w, topk, renormalize=True, scale=1.0, quant=True, ctas=96, ev=0):
    """x [M<=8, K] bf16, w [E, K] bf16 -> (logits [M, E] bf16, weights [M, topk] fp32, ids [M, topk] int32,
    (xw [M, K/4] int32, xs [M, K/32] uint8) or None)."""
    m, k = x.shape
    n = w.shape[0]
    assert x.stride(1) == 1 and x.stride(0) % 2 == 0 and w.is_contiguous() and m <= 8 and topk <= 8
    dev = x.device
    cnt = _CNT.get(str(dev))
    if cnt is None:
        cnt = _CNT[str(dev)] = torch.zeros(1, dtype=torch.int32, device=dev)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    ids = torch.empty((m, topk), dtype=torch.int32, device=dev)
    wts = torch.empty((m, topk), dtype=torch.float32, device=dev)
    xw = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
    xs = torch.empty((m, k // 32), dtype=torch.uint8, device=dev)
    if n <= 1024 and k % 512 == 0:
        r, vw, tk, wn, wk = 2, 4, 32, 2, 2
    else:
        r, vw, tk, wn, wk = 2, 8, 32, 2, 2
    mp = 8
    block_n = r * (32 // tk) * wn
    grid = (min(ctas, triton.cdiv(n, block_n)),)
    be = triton.next_power_of_2(n)
    route_kernel[grid](x.view(torch.int32), x.stride(0), w.view(torch.int32), out, m, n, x, xw, xw.stride(0), xs,
                       xs.stride(0), cnt, ids, wts, k, mp, r, vw, tk, wn, wk, topk, be, renormalize, float(scale),
                       quant, ev, num_warps=wn * wk)
    return out, wts, ids, ((xw, xs) if quant else None)
