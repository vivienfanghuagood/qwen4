# EXPERIMENT (TSW7_HC_FUSE=1): fused hyper-connection mix tail for decode on RDNA3.
# Replaces projection epilogue + up GEMM + mix epilogue with one persistent kernel:
#   activated = bf16(silu(bf16(projected[:, :LOWRANK]) * scale))     (as _projection_epilogue_kernel)
#   gate[m, s*H + h] = bf16(activated[m] . up[s*H + h])                (W8A8: per-32 int8 activations, v_dot4)
#   mixed[m, h] = sum_s sigmoid(gate[m, s*H + h]) * normalized[m, s*H + h] / HC   (as _mix_epilogue_kernel)
#   inject[m, s] = bf16(projected[m, LOWRANK + s] * scale)
# Each tile covers HB hidden columns and all HC stream rows of them, so the stream sum stays in registers.
import torch
import triton
from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def _dot4(a, w):
    return gl.inline_asm_elementwise("v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]", "=v,v,v",
                                     [a, w], dtype=gl.int32, is_pure=True, pack=1)


@gluon.jit(do_not_specialize=("M", "PM", "NM", "NC"))
def hc_mix_kernel(P, PM, scale, Q, S, NORM, NM, NC, Out, INJ, M, LOWRANK: gl.constexpr, HC: gl.constexpr,
                  H: gl.constexpr, HAS_INJ: gl.constexpr, MP: gl.constexpr, MC: gl.constexpr, R: gl.constexpr,
                  WN: gl.constexpr, PF: gl.constexpr):
    VW: gl.constexpr = 8
    TK: gl.constexpr = LOWRANK // 32          # one 32-value group per lane
    TR: gl.constexpr = 32 // TK
    KW: gl.constexpr = LOWRANK // 4
    KG: gl.constexpr = LOWRANK // 32
    L: gl.constexpr = gl.BlockedLayout([MC, HC, R, 1, VW], [1, 1, TR, TK, 1], [1, 1, WN, 1, 1], [4, 3, 2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(0, L)           # [HC, HB, TK, VW]
    AL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L))   # [MP, TK, VW]
    ACL: gl.constexpr = gl.SliceLayout(4, L)          # [MP, HC, HB, TK]
    SWL: gl.constexpr = gl.SliceLayout(0, ACL)        # [HC, HB, TK]
    SAL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, ACL))  # [MP, TK]
    GL: gl.constexpr = gl.SliceLayout(3, ACL)         # [MP, HC, HB]
    HB: gl.constexpr = R * TR * WN
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles: gl.constexpr = H // HB

    # Weight rows of tile t: s * H + t * HB + j.
    ws_ = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, WL))))
    wj = gl.arange(0, HB, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, WL))))
    wk = gl.arange(0, TK, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, WL))))
    wv = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, WL))))
    wrow = ws_[:, None] * H + wj[None, :]                                   # [HC, HB]
    woff = (wrow * KW)[:, :, None, None] + wk[None, None, :, None] * VW + wv[None, None, None, :]
    ss_ = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(2, SWL)))
    sj = gl.arange(0, HB, gl.SliceLayout(0, gl.SliceLayout(2, SWL)))
    sk = gl.arange(0, TK, gl.SliceLayout(0, gl.SliceLayout(1, SWL)))
    soff = ((ss_[:, None] * H + sj[None, :]) * KG)[:, :, None] + sk[None, None, :]
    if PF:
        q = gl.load(Q + pid * HB * KW + woff)
        s = gl.load(S + pid * HB * KG + soff)

    # Activations: silu(scale * projected) rounded to BF16, quantized per 32 into LDS (one group per lane),
    # in chunks of MC rows so the GEMM below keeps only one chunk of activations in registers.
    NMC: gl.constexpr = MP // MC
    QL: gl.constexpr = gl.BlockedLayout([1, 1, 8, 4], [32 // TK, TK, 1, 1], [WN, 1, 1, 1], [3, 2, 1, 0])
    xm = gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xg = gl.arange(0, KG, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xw = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, QL))))
    xb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, QL))))
    a_flat = gl.allocate_shared_memory(gl.int32, [MP, KG, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
    sa_flat = gl.allocate_shared_memory(gl.float32, [MP, KG], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    nmc = (M + MC - 1) // MC
    mrow = gl.minimum(xm, M - 1).to(gl.int64)
    x = gl.load(P + mrow[:, None, None, None] * PM + (xg[None, :, None, None] * 32 + xw[None, None, :, None] * 4
                                                      + xb[None, None, None, :])).to(gl.float32) * scale
    x = gl.fdiv(x, 1.0 + gl.exp(-x)).to(gl.bfloat16).to(gl.float32)
    amax = gl.max(gl.max(gl.abs(x), 3), 2)
    inv = gl.where(amax > 0, gl.fdiv(gl.full_like(amax, 127.0), amax), 0.0)
    v = x * inv[:, :, None, None]
    qv = gl.where(v >= 0, gl.floor(v + 0.5), -gl.floor(0.5 - v)).to(gl.int32)
    words = gl.sum((qv & 0xFF) << (xb * 8)[None, None, None, :], 3)
    a_flat.store(words)
    sa_flat.store(amax * (1.0 / 127.0))
    a_smem = a_flat.reinterpret(gl.int32, [NMC, MC, KG, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
    sa_smem = sa_flat.reinterpret(gl.float32, [NMC, MC, KG], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    if HAS_INJ:
        if pid == 0:
            IL: gl.constexpr = gl.BlockedLayout([1, 1], [32 // HC, HC], [WN, 1], [1, 0])
            im = gl.arange(0, MP, gl.SliceLayout(1, IL))
            ic = gl.arange(0, HC, gl.SliceLayout(0, IL))
            inj = gl.load(P + gl.minimum(im, M - 1).to(gl.int64)[:, None] * PM + LOWRANK + ic[None, :]).to(gl.float32)
            gl.store(INJ + im[:, None] * HC + ic[None, :], (inj * scale).to(gl.bfloat16), mask=im[:, None] < M)
    gl.barrier()

    # Normalized stream values and outputs of a tile: [MC, HC, HB] at s * H + t * HB + j.
    gm = gl.arange(0, MC, gl.SliceLayout(1, gl.SliceLayout(2, GL)))
    gs = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(0, GL)))
    gj = gl.arange(0, HB, gl.SliceLayout(0, gl.SliceLayout(0, GL)))
    gcol = ((gs[:, None] * H + gj[None, :]) * NC)[None, :, :]
    OL: gl.constexpr = gl.SliceLayout(1, GL)
    om = gl.arange(0, MC, gl.SliceLayout(1, OL))
    oj = gl.arange(0, HB, gl.SliceLayout(0, OL))
    norm = gl.load(NORM + gcol + gl.minimum(gm, M - 1)[:, None, None] * NM + pid * HB * NC)
    for tile in range(pid, ntiles, nprog):
        nt = gl.minimum(tile + nprog, ntiles - 1)
        if not PF:
            q = gl.load(Q + tile * HB * KW + woff)
            s = gl.load(S + tile * HB * KG + soff)
        sw = s.to(gl.float32)[None, :, :, :]
        if NMC == 1:
            # Next tile's normalized values first, then its weights: loads retire in order.
            norm_next = gl.load(NORM + gcol + gl.minimum(gm, M - 1)[:, None, None] * NM + nt * HB * NC)
            if PF:
                q_next = gl.load(Q + nt * HB * KW + woff)
                s_next = gl.load(S + nt * HB * KG + soff)
            a = a_smem.index(0).load(AL)
            sa = sa_smem.index(0).load(SAL)
            a5, w5 = gl.broadcast(a[:, None, None, :, :], q[None, :, :, :, :])
            d = gl.sum(_dot4(a5, w5), 4).to(gl.float32)
            gate = gl.sum(d * (sa[:, None, None, :] * sw), 3).to(gl.bfloat16).to(gl.float32)
            mixed = gl.sum(gl.fdiv(norm.to(gl.float32), 1.0 + gl.exp(-gate)), 1) * (1.0 / HC)
            gl.store(Out + om[:, None] * H + tile * HB + oj[None, :], mixed.to(gl.bfloat16), mask=om[:, None] < M)
            norm = norm_next
        else:
            if PF:
                q_next = gl.load(Q + nt * HB * KW + woff)
                s_next = gl.load(S + nt * HB * KG + soff)
            for c in range(0, nmc):
                m0 = c * MC
                # Prefetch the next chunk's (or next tile's first chunk's) normalized values.
                last = c + 1 == nmc
                pm = gl.where(last, 0, m0 + MC)
                pt = gl.where(last, nt, tile)
                norm_next = gl.load(NORM + gcol + gl.minimum(pm + gm, M - 1)[:, None, None] * NM + pt * HB * NC)
                a = a_smem.index(c).load(AL)
                sa = sa_smem.index(c).load(SAL)
                a5, w5 = gl.broadcast(a[:, None, None, :, :], q[None, :, :, :, :])
                d = gl.sum(_dot4(a5, w5), 4).to(gl.float32)                    # [MC, HC, HB, TK]
                gate = gl.sum(d * (sa[:, None, None, :] * sw), 3).to(gl.bfloat16).to(gl.float32)   # [MC, HC, HB]
                mixed = gl.sum(gl.fdiv(norm.to(gl.float32), 1.0 + gl.exp(-gate)), 1) * (1.0 / HC)    # [MC, HB]
                orow = m0 + om
                gl.store(Out + orow[:, None] * H + tile * HB + oj[None, :], mixed.to(gl.bfloat16),
                         mask=orow[:, None] < M)
                norm = norm_next
        if PF:
            q = q_next
            s = s_next


def hc_mix(projected, scale, up_q, up_s, normalized, lowrank, hc, hidden, r=1, wn=4, ctas=128, mc=4):
    m = projected.shape[0]
    has_inj = projected.shape[1] != lowrank
    mixed = torch.empty((m, hidden), dtype=normalized.dtype, device=normalized.device)
    inject = torch.empty((m, hc), dtype=projected.dtype, device=projected.device) if has_inj else None
    mp = triton.next_power_of_2(m)
    mc = min(mc, mp)
    tk = lowrank // 32
    hb = r * (32 // tk) * wn
    hc_mix_kernel[(min(ctas, hidden // hb),)](
        projected, projected.stride(0), scale, up_q.view(torch.int32), up_s, normalized, normalized.stride(0),
        normalized.stride(1), mixed, mixed if inject is None else inject, m, lowrank, hc, hidden, has_inj, mp, mc, r, wn, ctas < hidden // hb,
        num_warps=wn)
    return mixed, inject
