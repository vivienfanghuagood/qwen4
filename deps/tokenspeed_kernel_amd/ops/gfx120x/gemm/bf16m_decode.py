# Multi-row BF16 decode GEMM for RDNA3 (experimental): out = x @ w.T, x BF16 [M<=16, K], w BF16 [N, K].
# Persistent grid; each CTA stages its MP activation rows (BF16 pairs as int32 words) in LDS once, streams
# BLOCK_N weight rows per tile with the next words in flight, v_dot2_f32_bf16 with FP32 sums.
import torch
import triton
from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def _dot2(a, b):
    return gl.inline_asm_elementwise("v_dot2_f32_bf16 $0, $1, $2, 0", "=v,v,v", [a, b],
                                     dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit(do_not_specialize=("M", "XM"))
def bf16m_kernel(X, XM, W, Out, M, N, K: gl.constexpr, MP: gl.constexpr, R: gl.constexpr,
                 VW: gl.constexpr, TK: gl.constexpr, WN: gl.constexpr, WK: gl.constexpr):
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
    m0 = gl.program_id(1) * MP
    X += m0.to(gl.int64) * (XM // 2)
    Out += m0.to(gl.int64) * N
    M = M - m0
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


def _cfg(m, n, k):
    if n <= 1024 and k % 512 == 0:
        return 2, 4, 32, 2, 2
    if m <= 8 and k % 1024 == 0:
        return 2, 8, 32, 2, 2
    return 2, 8, 32, 4, 1


def bf16m_supported(m, n, k):
    if not (1 <= m <= 16) or k > 8192:
        return False
    r, vw, tk, wn, wk = _cfg(m, n, k)
    return (k // 2) % (tk * wk * vw) == 0 and 8 * k * 2 <= 65536


def bf16m_decode(x, w, out=None):
    if x.stride(1) != 1 or x.stride(0) % 2:
        x = x.contiguous()
    m, k = x.shape
    r, vw, tk, wn, wk = _cfg(m, w.shape[0], k)
    return bf16m(x, w, r, vw, tk, wn, wk, 8, 96, out)[1]


def bf16m(x, w, r=2, vw=8, tk=32, wn=4, wk=1, mp=8, ctas=96, out=None):
    m, k = x.shape
    n = w.shape[0]
    assert x.stride(1) == 1 and x.stride(0) % 2 == 0 and w.is_contiguous()
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    mp = min(mp, triton.next_power_of_2(m))
    block_n = r * (32 // tk) * wn
    assert (k // 2) % (tk * wk * vw) == 0
    grid = (min(ctas, triton.cdiv(n, block_n)), triton.cdiv(m, mp))
    return bf16m_kernel[grid](x.view(torch.int32), x.stride(0), w.view(torch.int32), out,
                              m, n, k, mp, r, vw, tk, wn, wk, num_warps=wn * wk), out
