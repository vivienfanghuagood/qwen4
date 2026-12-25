# EXPERIMENT (TSW7_DENSE_W4=1): W4A8 decode GEMM for RDNA3. Weights: unsigned 4-bit per 32-value group with FP16 scale d
# and FP16 offset m (Q4_1-style, w ~= d * q + m), byte j of a group holds q[j] (low nibble) and
# q[j + 16] (high nibble). Activations: int8 + FP32 per-32 scale quantized in-kernel into LDS (as W8A8).
# Per group: x . w ~= sa * (d * dot(qa, q) + m * sum(qa)).
import torch
import triton
from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def _dot4u(a, w):
    # a signed int8x4, w unsigned int8x4.
    return gl.inline_asm_elementwise("v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,0,0]", "=v,v,v",
                                     [a, w], dtype=gl.int32, is_pure=True, pack=1)


@gluon.jit(do_not_specialize=("M", "XM"))
def w4a8f_kernel(X, XM, Q, S, Out, M, N, K: gl.constexpr, MP: gl.constexpr, R: gl.constexpr,
                 TK: gl.constexpr, WN: gl.constexpr, WK: gl.constexpr, ):
    G: gl.constexpr = 32
    VW: gl.constexpr = 4                      # int32 words of packed weights per group
    NW: gl.constexpr = WN * WK
    TR: gl.constexpr = 32 // TK
    L: gl.constexpr = gl.BlockedLayout([MP, R, 1, VW], [1, TR, TK, 1], [1, WN, WK, 1], [3, 2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    ACL: gl.constexpr = gl.SliceLayout(3, L)
    SAL: gl.constexpr = gl.SliceLayout(1, ACL)
    SWL: gl.constexpr = gl.SliceLayout(0, ACL)
    QL: gl.constexpr = gl.BlockedLayout([1, 1, 4, 4], [1, 32, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0])
    BLOCK_N: gl.constexpr = R * TR * WN
    KL: gl.constexpr = TK * WK
    KW: gl.constexpr = K // 8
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
    sn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, SWL))
    sl = gl.arange(0, KL, gl.SliceLayout(0, SWL))
    rows = gl.minimum(pid * BLOCK_N + rn, N - 1)
    srows = gl.minimum(pid * BLOCK_N + sn, N - 1)
    q = gl.load(Q + rows[:, None, None] * KW + qk)
    s = gl.load(S + srows[:, None] * KG + sl[None, :])

    lo_smem = gl.allocate_shared_memory(gl.int32, [NIT, MP, KL, 4], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
    hi_smem = gl.allocate_shared_memory(gl.int32, [NIT, MP, KL, 4], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
    sa_smem = gl.allocate_shared_memory(gl.float32, [NIT, MP, KL], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    ss_smem = gl.allocate_shared_memory(gl.float32, [NIT, MP, KL], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    xm = gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xg = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xw = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, QL))))
    xb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, QL))))
    x_ptr = (X + gl.minimum(xm, M - 1).to(gl.int64)[:, None, None, None] * XM
             + (xg[None, :, None, None] * 32 + xw[None, None, :, None] * 4 + xb[None, None, None, :]))
    xl_n = gl.load(x_ptr).to(gl.float32)
    xh_n = gl.load(x_ptr + 16).to(gl.float32)
    for c in range(NIT):
        xl = xl_n
        xh = xh_n
        cn = gl.minimum(c + 1, NIT - 1)
        xl_n = gl.load(x_ptr + cn * KL * 32).to(gl.float32)
        xh_n = gl.load(x_ptr + cn * KL * 32 + 16).to(gl.float32)
        amax = gl.maximum(gl.max(gl.max(gl.abs(xl), 3), 2), gl.max(gl.max(gl.abs(xh), 3), 2))
        inv = gl.where(amax > 0, gl.fdiv(gl.full_like(amax, 127.0), amax), 0.0)
        # Round half to even via the 1.5 * 2^23 magic: the low byte of the float bits is then q (two's complement).
        fl = xl * inv[:, :, None, None] + 12582912.0
        fh = xh * inv[:, :, None, None] + 12582912.0
        bl = fl.to(gl.int32, bitcast=True)
        bh = fh.to(gl.int32, bitcast=True)
        lo_smem.index(c).store(gl.sum((bl & 0xFF) << (xb * 8)[None, None, None, :], 3))
        hi_smem.index(c).store(gl.sum((bh & 0xFF) << (xb * 8)[None, None, None, :], 3))
        qsum = gl.sum(gl.sum((fl - 12582912.0) + (fh - 12582912.0), 3), 2)
        sa = amax * (1.0 / 127.0)
        sa_smem.index(c).store(sa)
        ss_smem.index(c).store(sa * qsum)
    gl.barrier()

    for tile in range(pid, ntiles, nprog):
        nrows = gl.minimum((tile + nprog) * BLOCK_N + rn, N - 1)
        nsrows = gl.minimum((tile + nprog) * BLOCK_N + sn, N - 1)
        acc = gl.zeros([MP, BLOCK_N, KL], gl.float32, ACL)
        for it in range(NIT):
            last = it + 1 == NIT
            kn = (it + 1) % NIT
            pr = gl.where(last, nrows, rows)
            ps = gl.where(last, nsrows, srows)
            q_next = gl.load(Q + pr[:, None, None] * KW + kn * BKW + qk)
            s_next = gl.load(S + ps[:, None] * KG + kn * KL + sl[None, :])
            alo = lo_smem.index(it).load(AL)
            ahi = hi_smem.index(it).load(AL)
            sa = sa_smem.index(it).load(SAL)
            ss = ss_smem.index(it).load(SAL)
            wl = q & 0x0F0F0F0F
            wh = (q >> 4) & 0x0F0F0F0F
            a4, w4 = gl.broadcast(alo[:, None, :, :], wl[None, :, :, :])
            b4, v4 = gl.broadcast(ahi[:, None, :, :], wh[None, :, :, :])
            d = gl.sum(_dot4u(a4, w4) + _dot4u(b4, v4), 3)
            sd = s.to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
            sm = (s >> 16).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
            acc += d.to(gl.float32) * (sa[:, None, :] * sd[None, :, :]) + ss[:, None, :] * sm[None, :, :]
            q = q_next
            s = s_next
        y = gl.sum(acc, 2).to(gl.bfloat16)
        OL: gl.constexpr = gl.SliceLayout(2, ACL)
        om = gl.arange(0, MP, gl.SliceLayout(1, OL))
        on = tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, OL))
        gl.store(Out + om[:, None] * N + on[None, :], y, mask=(om[:, None] < M) & (on[None, :] < N))
        rows = nrows
        srows = nsrows


def quantize4(w, iters=2):
    """BF16 [N, K] -> (packed uint8 [N, K/2], int32 [N, K/32] = fp16 d | fp16 m << 16). Min/max init plus
    `iters` rounds of least-squares refit of (d, m) for the chosen codes."""
    n, k = w.shape
    g = w.float().view(n, k // 32, 32)
    mn = g.amin(-1, keepdim=True)
    mx = g.amax(-1, keepdim=True)
    d = ((mx - mn) / 15).clamp_min(1e-12)
    m = mn
    for i in range(iters + 1):
        d = d.half().float().clamp_min(6e-8)
        m = m.half().float()
        qv = ((g - m) / d).round().clamp(0, 15)
        if i == iters:
            break
        # Least-squares (d, m) for fixed codes.
        n_ = 32.0
        sq, sx, sqq, sqx = qv.sum(-1, True), g.sum(-1, True), (qv * qv).sum(-1, True), (qv * g).sum(-1, True)
        den = n_ * sqq - sq * sq
        ok = den > 0
        d_new = torch.where(ok, (n_ * sqx - sq * sx) / den.clamp_min(1e-12), d)
        m_new = torch.where(ok, (sx - d_new * sq) / n_, m)
        good = d_new > 0
        d = torch.where(good, d_new, d)
        m = torch.where(good, m_new, m)
    qv = qv.to(torch.uint8)
    packed = (qv[..., :16] | (qv[..., 16:] << 4)).reshape(n, k // 2).contiguous()
    dh = d.squeeze(-1).half().view(torch.int16).to(torch.int32) & 0xFFFF
    mh = m.squeeze(-1).half().view(torch.int16).to(torch.int32) & 0xFFFF
    return packed, (dh | (mh << 16)).contiguous()


def dequantize4(packed, sc):
    n, k2 = packed.shape
    p = packed.view(n, k2 // 16, 16)
    qv = torch.cat([p & 0xF, p >> 4], -1).float()
    d = (sc & 0xFFFF).to(torch.int16).view(torch.float16).float()[..., None]
    m = ((sc >> 16) & 0xFFFF).to(torch.int16).view(torch.float16).float()[..., None]
    return (qv * d + m).view(n, k2 * 2)


def _cfg(m, n, k):
    # (r, tk, wn, wk, mp, ctas) from graph-replay sweeps on W7900D (wq8/w4a8_bench.py).
    tk = min(32, k // 32)
    mp = 8 if k <= 4096 else 4
    ctas = 192 if n >= 8192 and k <= 2048 else 96
    return 2, tk, 4, 1, mp, ctas


def w4a8_supported(m, n, k):
    if not (1 <= m <= 16) or k % 512 or k > 8192 or n < 640 or n * k // 8 >= 2**31:
        return False
    r, tk, wn, wk, mp, ctas = _cfg(m, n, k)
    return (k // 8) % (tk * wk * 4) == 0


def w4a8_decode(x, packed, sc, out=None):
    m, k = x.shape
    n = packed.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if x.stride(1) != 1:
        x = x.contiguous()
    r, tk, wn, wk, mp, ctas = _cfg(m, n, k)
    mp = min(mp, triton.next_power_of_2(m))
    block_n = r * (32 // tk) * wn
    grid = (min(ctas, triton.cdiv(n, block_n)), triton.cdiv(m, mp))
    w4a8f_kernel[grid](x, x.stride(0), packed.view(torch.int32), sc, out, m, n, k, mp, r, tk, wn, wk,
                       num_warps=wn * wk)
    return out
