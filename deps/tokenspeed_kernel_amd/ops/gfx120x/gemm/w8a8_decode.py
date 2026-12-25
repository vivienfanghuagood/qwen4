# W8A8 decode GEMM for RDNA3 (experimental, TSW7_W8A8=1): BF16 activations are quantized in-kernel
# to int8 + per-32 FP32 scales (Q8_1-style), weights are the W8 int8 + per-32 FP16 copies; v_dot4.
import torch
import triton
from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def _dot4(a, w):
    return gl.inline_asm_elementwise("v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]", "=v,v,v",
                                     [a, w], dtype=gl.int32, is_pure=True, pack=1)


@gluon.jit(do_not_specialize=("M", "XM"))
def w8a8f_kernel(X, XM, Q, S, Out, M, N, K: gl.constexpr, MP: gl.constexpr, R: gl.constexpr,
                 TK: gl.constexpr, WN: gl.constexpr, WK: gl.constexpr, KGC: gl.constexpr):
    # Persistent: each CTA quantizes its MP BF16 activation rows to int8 + FP32 per-32 scales in
    # LDS once (round half away from zero, as Q8_1), then streams weight tiles BLOCK_N rows at a
    # time; the next tile's first weight words are in flight while the current tile finishes.
    G: gl.constexpr = 32
    VW: gl.constexpr = 8
    NW: gl.constexpr = WN * WK
    TR: gl.constexpr = 32 // TK
    L: gl.constexpr = gl.BlockedLayout([MP, R, 1, VW], [1, TR, TK, 1], [1, WN, WK, 1], [3, 2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    ACL: gl.constexpr = gl.SliceLayout(3, L)
    SAL: gl.constexpr = gl.SliceLayout(1, ACL)
    # One activation group (32 values) per thread per row; warps split the rows.
    QL: gl.constexpr = gl.BlockedLayout([1, 1, 8, 4], [1, 32, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0])
    BLOCK_N: gl.constexpr = R * TR * WN
    KL: gl.constexpr = TK * WK
    KW: gl.constexpr = K // 4
    KG: gl.constexpr = K // G
    BKW: gl.constexpr = KL * VW
    NIT: gl.constexpr = KW // BKW
    m0 = gl.program_id(1) * MP
    X += m0.to(gl.int64) * XM
    Out += m0.to(gl.int64) * N
    M = M - m0
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(N, BLOCK_N)

    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(2, WL)))
    rl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
    rv = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    qk = rl[None, :, None] * VW + rv[None, None, :]
    sn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(0, ACL)))
    sl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(0, ACL)))
    rows = gl.minimum(pid * BLOCK_N + rn, N - 1).to(gl.int64)
    srows = gl.minimum(pid * BLOCK_N + sn, N - 1).to(gl.int64)
    q = gl.load(Q + rows[:, None, None] * KW + qk)
    s = gl.load(S + srows[:, None] * KG + sl[None, :])

    # Quantize the activations into LDS: [NIT, MP, KL, 8] words, [NIT, MP, KL] scales; one
    # main-loop step's slice per leading index.
    a_smem = gl.allocate_shared_memory(gl.int32, [NIT, MP, KL, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
    sa_smem = gl.allocate_shared_memory(gl.float32, [NIT, MP, KL], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    xm = gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xg = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xw = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, QL))))
    xb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, QL))))
    x_ptr = (X + gl.minimum(xm, M - 1).to(gl.int64)[:, None, None, None] * XM
             + (xg[None, :, None, None] * 32 + xw[None, None, :, None] * 4 + xb[None, None, None, :]))
    for c in range(NIT):
        x = gl.load(x_ptr + c * KL * 32).to(gl.float32)
        amax = gl.max(gl.max(gl.abs(x), 3), 2)
        inv = gl.where(amax > 0, 127.0 / amax, 0.0)
        v = x * inv[:, :, None, None]
        qv = gl.where(v >= 0, gl.floor(v + 0.5), -gl.floor(0.5 - v)).to(gl.int32)
        words = gl.sum((qv & 0xFF) << (xb * 8)[None, None, None, :], 3)
        a_smem.index(c).store(words)
        sa_smem.index(c).store(amax / 127.0)
    gl.barrier()

    for tile in range(pid, ntiles, nprog):
        nrows = gl.minimum((tile + nprog) * BLOCK_N + rn, N - 1).to(gl.int64)
        nsrows = gl.minimum((tile + nprog) * BLOCK_N + sn, N - 1).to(gl.int64)
        acc = gl.zeros([MP, BLOCK_N, KL], gl.float32, ACL)
        for it in range(NIT):
            # The last step prefetches the next tile's first words.
            last = it + 1 == NIT
            kn = (it + 1) % NIT
            pr = gl.where(last, nrows, rows)
            ps = gl.where(last, nsrows, srows)
            q_next = gl.load(Q + pr[:, None, None] * KW + kn * BKW + qk)
            s_next = gl.load(S + ps[:, None] * KG + kn * KL + sl[None, :])
            a = a_smem.index(it).load(AL)
            sa = sa_smem.index(it).load(SAL)
            a4, w4 = gl.broadcast(a[:, None, :, :], q[None, :, :, :])
            d = gl.sum(_dot4(a4, w4), 3)
            acc += d.to(gl.float32) * (sa[:, None, :] * s.to(gl.float32)[None, :, :])
            q = q_next
            s = s_next
        y = gl.sum(acc, 2).to(gl.bfloat16)
        OL: gl.constexpr = gl.SliceLayout(2, ACL)
        om = gl.arange(0, MP, gl.SliceLayout(1, OL))
        on = tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, OL))
        gl.store(Out + om[:, None] * N + on[None, :], y, mask=(om[:, None] < M) & (on[None, :] < N))
        rows = nrows
        srows = nsrows



def _cfg(m, n, k):
    # (r, tk, wn, wk, mp) from graph-replay sweeps on W7900D (wq8/w8a8_bench.py).
    tk = 32 if k >= 1024 else k // 32
    mp = 8 if k <= 4096 else 4
    if k > 4096:
        return 2, tk, 4, 1, mp
    if tk < 32:
        return 2, tk, 4, 1, mp
    if m <= 8 and n <= 65536:
        return 2, tk, 2, 2, mp
    return 2, tk, 4, 1, mp


def w8a8_supported(m, n, k):
    if not (1 <= m <= 16) or k % 256 or k > 8192:
        return False
    r, tk, wn, wk, mp = _cfg(m, n, k)
    return (k // 4) % (tk * wk * 8) == 0


def w8a8_decode(x, q, s, out=None, ctas=96):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if x.stride(1) != 1:
        x = x.contiguous()
    r, tk, wn, wk, mp = _cfg(m, n, k)
    mp = min(mp, triton.next_power_of_2(m))
    block_n = r * (32 // tk) * wn
    grid = (min(ctas, triton.cdiv(n, block_n)), triton.cdiv(m, mp))
    w8a8f_kernel[grid](x, x.stride(0), q.view(torch.int32), s, out, m, n, k, mp, r, tk, wn, wk, tk * wk,
                       num_warps=wn * wk)
    return out
