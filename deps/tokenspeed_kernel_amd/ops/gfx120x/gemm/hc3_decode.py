# EXPERIMENT (TSW7_HC3=1; copy of runs/wq8/hc3.py): hyper-connection decode in ONE launch: combine + split-K projection (phase A), grid barrier,
# hc_mix (phase B). See hc2.py for the two-launch form and the math (P = sum_s rs_s * (x~_s . W_s)).
import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


@gluon.jit
def _dot4(a, w):
    return gl.inline_asm_elementwise("v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]", "=v,v,v",
                                     [a, w], dtype=gl.int32, is_pure=True, pack=1)


@gluon.jit
def _grid_sync(SYNC, P):
    # SYNC[0] = arrival count, SYNC[1] = generation. gl.barrier() is a workgroup acq_rel fence + s_barrier, so every
    # wave's stores are complete (vscnt 0, L2 is the agent coherence point) before thread 0 arrives.
    gl.barrier()
    g0 = gl.atomic_add(SYNC + 1, 0, sem="acquire", scope="gpu")
    old = gl.atomic_add(SYNC, 1, sem="acq_rel", scope="gpu")
    if old == P - 1:
        gl.atomic_xchg(SYNC, 0, sem="relaxed", scope="gpu")
        gl.atomic_add(SYNC + 1, 1, sem="release", scope="gpu")
    else:
        g = gl.atomic_add(SYNC + 1, 0, sem="acquire", scope="gpu")
        while g == g0:
            g = gl.atomic_add(SYNC + 1, 0, sem="acquire", scope="gpu")
    gl.barrier()


@gluon.jit
def _bar_lds(dep):
    # LDS-only workgroup barrier: waits for this wave's LDS ops (not its outstanding global loads), then s_barrier.
    return gl.inline_asm_elementwise("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\tv_mov_b32 $0, $1", "=v,v", [dep],
                                     dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _bar_st(dep):
    # Barrier after this wave's global stores/atomics are acknowledged by L2 (vscnt 0); loads may stay in flight.
    return gl.inline_asm_elementwise("s_waitcnt_vscnt null, 0x0\n\ts_barrier\n\tv_mov_b32 $0, $1", "=v,v", [dep],
                                     dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _inv_l01(dep):
    return gl.inline_asm_elementwise("buffer_gl1_inv\n\tbuffer_gl0_inv\n\tv_mov_b32 $0, $1", "=v,v", [dep],
                                     dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _fadd(ptr, val, mask, base):
    # Native global_atomic_add_f32 (no return) instead of the CAS loop; masked lanes add 0.0 at base.
    p = gl.where(mask, ptr, base).to(gl.int64, bitcast=True)
    v = gl.where(mask, val, 0.0)
    return gl.inline_asm_elementwise("global_atomic_add_f32 $1, $2, off\n\tv_mov_b32 $0, 0", "=&v,v,v", [p, v],
                                     dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _grid_sync2(SYNC, P, g0):
    # Arrival after stores are in L2 (vscnt 0) without waiting for in-flight loads; poll with volatile loads (no
    # atomic-unit serialization); then invalidate L0/GL1 so later loads see other CTAs' L2 data.
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    _bar_st(gl.zeros([1], gl.int32, ZL))
    old = gl.atomic_add(SYNC, 1, sem="relaxed", scope="gpu")
    if old == P - 1:
        gl.atomic_xchg(SYNC, 0, sem="relaxed", scope="gpu")
        gl.atomic_add(SYNC + 1, 1, sem="relaxed", scope="gpu")
    else:
        g = gl.atomic_add(SYNC + 1, 0, sem="relaxed", scope="gpu")
        while g == g0:
            g = gl.atomic_add(SYNC + 1, 0, sem="relaxed", scope="gpu")
    _inv_l01(gl.zeros([1], gl.int32, ZL))


@gluon.jit
def _rcp(x):
    return gl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _exp2(x):
    return gl.inline_asm_elementwise("v_exp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _sigmoid_fast(z):
    # 1 / (1 + 2^(-z log2 e)) with the hardware approximations (v_exp_f32, v_rcp_f32: ~1 ulp).
    return _rcp(1.0 + _exp2(z * -1.4426950408889634))


@gluon.jit
def _rtc(dummy):
    return gl.inline_asm_elementwise("s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_waitcnt lgkmcnt(0)", "=s,s",
                                     [dummy], dtype=gl.int64, is_pure=False, pack=1)


@gluon.jit
def _ts(TSB, pid, k: gl.constexpr, dep):
    # Store the realtime clock (10 ns ticks) at TSB[pid * 8 + k]; dep (int32 [1]) orders it after a value.
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    z = gl.zeros([1], gl.int32, ZL) + dep
    gl.store(TSB + pid * 16 + k + gl.arange(0, 1, ZL), _rtc(z))


@gluon.jit
def _ld_norm3(COMB, NM, SS, eps, NWT, WGS, gs, gj, rows, toff, H: gl.constexpr, HC: gl.constexpr, ABL: gl.constexpr = 0):
    off = (gs[:, None] * H + gj[None, :])[None, :, :] + rows[:, None, None] * NM + toff
    if ABL == 5:
        return (off.to(gl.float32) * 0.001).to(gl.bfloat16)
    v = gl.load(COMB + off)
    rs = gl.rsqrt(gl.load(SS + rows[:, None, None] * HC + gs[:, None][None, :, :]) * (1.0 / H) + eps)
    w = gl.load(NWT + gs[:, None][None, :, :] * WGS + toff + gj[None, :][None, :, :]).to(gl.float32)
    return (v.to(gl.float32) * rs * (1.0 + w)).to(gl.bfloat16)


@gluon.jit
def hc3_kernel(RES, BO, INJ, NWT, WGS, PQ, PS, UQ, US, COMB, PACC, SS, ZBUF, NZ, SYNC, OUT, INJO, T, eps, scale,
               NP: gl.constexpr, H: gl.constexpr, HC: gl.constexpr, CK: gl.constexpr, RB: gl.constexpr,
               MP: gl.constexpr, NKC: gl.constexpr, LOWRANK: gl.constexpr, MC: gl.constexpr, R: gl.constexpr,
               WN: gl.constexpr, ZB: gl.constexpr, ABL: gl.constexpr = 0, FAST: gl.constexpr = False,
               TSB=None, TSE: gl.constexpr = False, BLATE: gl.constexpr = False, LB: gl.constexpr = 0, DP: gl.constexpr = False):
    # One launch: phase A (combine + split-K projection partials, atomics into PACC/SS of this call's buffer; zero the
    # other parity's buffer ZBUF), grid barrier, phase B (hc_mix tile pid with P = bf16(sum_s rs_s PACC_s) and
    # normalized recomputed from COMB). B's up weights are loaded before phase A so their DRAM latency overlaps it.
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    if TSE:
        _ts(TSB, pid, 0, 0)
    if ((LB & 4) != 0) | DP:
        g0 = gl.load(SYNC + 1, volatile=True)
    if DP:
        # Device parity: PACC is the base of [2, NZ]; this launch accumulates into half g0 & 1, zeroes the other.
        par = g0 & 1
        BASE = PACC
        PACC = BASE + par * NZ
        SS = PACC + 8 * HC * NP
        ZBUF = BASE + (1 - par) * NZ
    M = T
    NM = HC * H
    HAS_INJ: gl.constexpr = True
    PF: gl.constexpr = True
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


    if not BLATE:
        q = gl.load(UQ + gl.minimum(pid, ntiles - 1) * HB * KW + woff)
        s = gl.load(US + gl.minimum(pid, ntiles - 1) * HB * KG + soff)
    # ================= phase A =================
    NWA: gl.constexpr = gl.num_warps()
    KA: gl.constexpr = HC * H
    KWA: gl.constexpr = KA // 4
    KGA: gl.constexpr = KA // 32
    GA: gl.constexpr = CK // 32                       # groups per chunk (one lane each)
    RLA: gl.constexpr = 32 // GA                        # lanes along rows
    RA: gl.constexpr = RB // (RLA * NWA)
    akc = pid % NKC
    anb = pid // NKC
    sa_ = akc // (H // CK)
    ah0 = (akc % (H // CK)) * CK
    # ---- weights first (DRAM latency): rows anb*RB + [0, RB), KA awords akc*CK/4 + [0, CK/4)
    LA: gl.constexpr = gl.BlockedLayout([MP, RA, 1, 8], [1, RLA, GA, 1], [1, NWA, 1, 1], [3, 2, 1, 0])
    WLA: gl.constexpr = gl.SliceLayout(0, LA)
    ALA: gl.constexpr = gl.SliceLayout(1, LA)
    ACLA: gl.constexpr = gl.SliceLayout(3, LA)
    SWLA: gl.constexpr = gl.SliceLayout(0, ACLA)
    SALA: gl.constexpr = gl.SliceLayout(1, ACLA)
    arn = gl.arange(0, RB, gl.SliceLayout(1, gl.SliceLayout(2, WLA)))
    arg = gl.arange(0, GA, gl.SliceLayout(0, gl.SliceLayout(2, WLA)))
    arv = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, WLA)))
    awrow = gl.minimum(anb * RB + arn, NP - 1)
    aq = gl.load(PQ + (awrow * KWA + akc * (CK // 4))[:, None, None] + arg[None, :, None] * 8 + arv[None, None, :])
    asn = gl.arange(0, RB, gl.SliceLayout(1, SWLA))
    asg = gl.arange(0, GA, gl.SliceLayout(0, SWLA))
    asrow = gl.minimum(anb * RB + asn, NP - 1)
    asw = gl.load(PS + (asrow * KGA + akc * GA)[:, None] + asg[None, :]).to(gl.float32)
    # ---- combine + per-32 int8 quantization of ax~ = combined * (1 + w): one (row, group) per thread
    QLA: gl.constexpr = gl.BlockedLayout([1, 1, 8, 4], [32 // GA, GA, 1, 1], [NWA, 1, 1, 1], [3, 2, 1, 0])
    axm = gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, QLA))))
    axg = gl.arange(0, GA, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, QLA))))
    axw = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, QLA))))
    axb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, QLA))))
    atm = gl.minimum(axm, T - 1)
    acol = ah0 + axg[None, :, None, None] * 32 + axw[None, None, :, None] * 4 + axb[None, None, None, :]
    ares = gl.load(RES + atm[:, None, None, None] * KA + sa_ * H + acol).to(gl.float32)
    abo = gl.load(BO + atm[:, None, None, None] * H + acol).to(gl.float32)
    alg = gl.load(INJ + atm * HC + sa_).to(gl.float32)
    awv = gl.load(NWT + sa_ * WGS + acol).to(gl.float32)
    if BLATE:
        q = gl.load(UQ + gl.minimum(pid, ntiles - 1) * HB * KW + woff)
        s = gl.load(US + gl.minimum(pid, ntiles - 1) * HB * KG + soff)
    agate2 = 2.0 / (1.0 + gl.exp(-alg))
    ac = (ares + abo * agate2[:, None, None, None]).to(gl.bfloat16)
    acf = ac.to(gl.float32)
    if TSE:
        _ts(TSB, pid, 8, gl.sum(gl.sum(gl.sum(gl.sum(acf, 3), 2), 1), 0).to(gl.int32))
    armask = (axm < T)[:, None, None, None] & (acol >= 0)
    if anb == 0:
        gl.store(COMB + atm[:, None, None, None] * KA + sa_ * H + acol, ac, mask=armask)
        asq = gl.sum(gl.sum(gl.sum(acf * acf, 3), 2), 1)                 # [MP]
        SQLA: gl.constexpr = gl.BlockedLayout([1], [32], [NWA], [0])
        asq1 = gl.convert_layout(asq, SQLA)
        at1 = gl.arange(0, MP, SQLA)
        if True:   # SQLA replicates the 8 values over 128 threads: only the masked atomic is duplicate-safe
            gl.atomic_add(SS + at1 * HC + sa_, asq1, mask=at1 < T, sem="relaxed", scope="gpu")
    ax = acf * (1.0 + awv)
    aamax = gl.max(gl.max(gl.abs(ax), 3), 2)
    ainv = gl.where(aamax > 0, gl.fdiv(gl.full_like(aamax, 127.0), aamax), 0.0)
    av = ax * ainv[:, :, None, None]
    aqv = gl.where(av >= 0, gl.floor(av + 0.5), -gl.floor(0.5 - av)).to(gl.int32)
    awords = gl.sum((aqv & 0xFF) << (axb * 8)[None, None, None, :], 3)
    aa_smem = gl.allocate_shared_memory(gl.int32, [MP, GA, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
    asa_smem = gl.allocate_shared_memory(gl.float32, [MP, GA], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    aa_smem.store(awords)
    asa_smem.store(aamax * (1.0 / 127.0))
    if (LB & 2) != 0:
        _bar_lds(gl.zeros([1], gl.int32, gl.BlockedLayout([1], [32], [NWA], [0])))
    else:
        gl.barrier()
    aa = aa_smem.load(ALA)
    asa = asa_smem.load(SALA)
    if TSE:
        _ts(TSB, pid, 9, gl.sum(gl.sum(gl.sum(aa, 2), 1), 0))
    aa4, aw4 = gl.broadcast(aa[:, None, :, :], aq[None, :, :, :])
    ad = gl.sum(_dot4(aa4, aw4), 3).to(gl.float32)                         # [MP, RB, GA]
    apart = gl.sum(ad * (asa[:, None, :] * asw[None, :, :]), 2)             # [MP, RB]
    if TSE:
        _ts(TSB, pid, 10, gl.sum(gl.sum(apart, 1), 0).to(gl.int32))
    PLA: gl.constexpr = gl.BlockedLayout([1, (MP * RB) // (32 * NWA)], [MP // NWA if MP >= NWA else 1, 32 // (MP // NWA if MP >= NWA else 1)], [NWA if MP >= NWA else 1, 1 if MP >= NWA else NWA], [1, 0])
    ap1 = gl.convert_layout(apart, PLA)
    apm = gl.arange(0, MP, gl.SliceLayout(1, PLA))
    apn = anb * RB + gl.arange(0, RB, gl.SliceLayout(0, PLA))
    if (LB & 1) != 0:
        _fadd(PACC + (apm[:, None] * HC + sa_) * NP + apn[None, :], ap1, (apm[:, None] < T) & (apn[None, :] < NP), PACC)
    else:
        gl.atomic_add(PACC + (apm[:, None] * HC + sa_) * NP + apn[None, :], ap1,
                      mask=(apm[:, None] < T) & (apn[None, :] < NP), sem="relaxed", scope="gpu")
    # zero the other parity's PACC/SS (flat, NZ floats)
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    zi = pid * ZB + gl.arange(0, ZB, ZL)
    gl.store(ZBUF + zi, gl.zeros([ZB], gl.float32, ZL), mask=zi < NZ)
    if TSE:
        _ts(TSB, pid, 1, gl.sum(gl.sum(ap1, 1), 0).to(gl.int32))
    if ABL != 3:
        if (LB & 4) != 0:
            _grid_sync2(SYNC, nprog, g0)
        else:
            _grid_sync(SYNC, nprog)
    if TSE:
        _ts(TSB, pid, 2, 0)
    # ================= phase B =================
    if (pid < ntiles) & (ABL != 1):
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
        mrow = gl.minimum(xm, M - 1)
        xj = xg[None, :, None, None] * 32 + xw[None, None, :, None] * 4 + xb[None, None, None, :]
        xacc = gl.zeros([MP, KG, 8, 4], gl.float32, QL)
        if ABL != 4:
            for s_ in gl.static_range(HC):
                rss = gl.rsqrt(gl.load(SS + mrow * HC + s_) * (1.0 / H) + eps)
                xacc += gl.load(PACC + (mrow * HC + s_)[:, None, None, None] * NP + xj) * rss[:, None, None, None]
        else:
            xacc += xj.to(gl.float32) * 0.01
        x = xacc.to(gl.bfloat16).to(gl.float32) * scale
        if FAST:
            x = (x * _sigmoid_fast(x)).to(gl.bfloat16).to(gl.float32)
        else:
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
                imr = gl.minimum(im, M - 1)
                iacc = gl.zeros([MP, HC], gl.float32, IL)
                for s_ in gl.static_range(HC):
                    rsi = gl.rsqrt(gl.load(SS + imr * HC + s_) * (1.0 / H) + eps)
                    iacc += gl.load(PACC + (imr * HC + s_)[:, None] * NP + LOWRANK + ic[None, :]) * rsi[:, None]
                inj = iacc.to(gl.bfloat16).to(gl.float32)
                gl.store(INJO + im[:, None] * HC + ic[None, :], (inj * scale).to(gl.bfloat16), mask=im[:, None] < M)
        gl.barrier()
        if TSE:
            _ts(TSB, pid, 3, 0)

        # Normalized stream values and outputs of a tile: [MC, HC, HB] at s * H + t * HB + j.
        gm = gl.arange(0, MC, gl.SliceLayout(1, gl.SliceLayout(2, GL)))
        gs = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(0, GL)))
        gj = gl.arange(0, HB, gl.SliceLayout(0, gl.SliceLayout(0, GL)))
        OL: gl.constexpr = gl.SliceLayout(1, GL)
        om = gl.arange(0, MC, gl.SliceLayout(1, OL))
        oj = gl.arange(0, HB, gl.SliceLayout(0, OL))
        norm = _ld_norm3(COMB, NM, SS, eps, NWT, WGS, gs, gj, gl.minimum(gm, M - 1), pid * HB, H, HC, ABL)
        for tile in range(pid, ntiles, nprog):
            nt = gl.minimum(tile + nprog, ntiles - 1)
            if not PF:
                q = gl.load(UQ + tile * HB * KW + woff)
                s = gl.load(US + tile * HB * KG + soff)
            sw = s.to(gl.float32)[None, :, :, :]
            if NMC == 1:
                # Next tile's normalized values first, then its weights: loads retire in order.
                norm_next = _ld_norm3(COMB, NM, SS, eps, NWT, WGS, gs, gj, gl.minimum(gm, M - 1), nt * HB, H, HC)
                a = a_smem.index(0).load(AL)
                sa = sa_smem.index(0).load(SAL)
                a5, w5 = gl.broadcast(a[:, None, None, :, :], q[None, :, :, :, :])
                d = gl.sum(_dot4(a5, w5), 4).to(gl.float32)
                gate = gl.sum(d * (sa[:, None, None, :] * sw), 3).to(gl.bfloat16).to(gl.float32)
                if FAST:
                    mixed = gl.sum(norm.to(gl.float32) * _sigmoid_fast(gate), 1) * (1.0 / HC)
                else:
                    mixed = gl.sum(gl.fdiv(norm.to(gl.float32), 1.0 + gl.exp(-gate)), 1) * (1.0 / HC)
                gl.store(OUT + om[:, None] * H + tile * HB + oj[None, :], mixed.to(gl.bfloat16), mask=om[:, None] < M)
                norm = norm_next
            else:
                for c in range(0, nmc):
                    m0 = c * MC
                    # Prefetch the next chunk's (or next tile's first chunk's) normalized values.
                    last = c + 1 == nmc
                    pm = gl.where(last, 0, m0 + MC)
                    pt = gl.where(last, nt, tile)
                    norm_next = _ld_norm3(COMB, NM, SS, eps, NWT, WGS, gs, gj, gl.minimum(pm + gm, M - 1), pt * HB, H, HC, ABL)
                    a = a_smem.index(c).load(AL)
                    sa = sa_smem.index(c).load(SAL)
                    a5, w5 = gl.broadcast(a[:, None, None, :, :], q[None, :, :, :, :])
                    d = gl.sum(_dot4(a5, w5), 4).to(gl.float32)                    # [MC, HC, HB, TK]
                    gate = gl.sum(d * (sa[:, None, None, :] * sw), 3).to(gl.bfloat16).to(gl.float32)   # [MC, HC, HB]
                    if FAST:
                        mixed = gl.sum(norm.to(gl.float32) * _sigmoid_fast(gate), 1) * (1.0 / HC)
                    else:
                        mixed = gl.sum(gl.fdiv(norm.to(gl.float32), 1.0 + gl.exp(-gate)), 1) * (1.0 / HC)    # [MC, HB]
                    orow = m0 + om
                    gl.store(OUT + orow[:, None] * H + tile * HB + oj[None, :], mixed.to(gl.bfloat16),
                             mask=orow[:, None] < M)
                    norm = norm_next
                    if TSE:
                        _ts(TSB, pid, 4 + c, gl.sum(gl.sum(mixed, 1), 0).to(gl.int32))





_BUF = {}
_PAR = [0]


def hc3_reset_parity():
    _PAR[0] = 0


def _bufs(device, hc, np_):
    key = (str(device), hc, np_)
    b = _BUF.get(key)
    if b is None:
        n = 8 * hc * np_ + 8 * hc
        b = (torch.zeros((2, n), dtype=torch.float32, device=device), torch.zeros((2,), dtype=torch.int32, device=device), n)
        _BUF[key] = b
    return b


def hc3(block_output, residual, inject_logits, norm_w, eps, proj_q, proj_s, up_q, up_s, scale, lowrank, hc, hidden,
        ck=256, rb=32, parity=None, abl=0, fast=False, tsb=None, blate=False, lb=0, dp=False):
    """Fused combine + projection + mix. Returns (mixed [T, hidden], combined [T, hc*hidden], inject [T, hc]).
    Buffer parity alternates per call; both parity buffers must be zero at the start of a call sequence."""
    t = residual.shape[0]
    np_ = proj_q.shape[0]
    assert t <= 8
    buf, sync, n = _bufs(residual.device, hc, np_)
    par = _PAR[0] if parity is None else parity
    _PAR[0] ^= 1
    pacc = buf if dp else buf[par]
    ss = pacc[8 * hc * np_:] if not dp else buf
    zbuf = buf[par ^ 1] if not dp else buf
    comb = torch.empty_like(residual)
    mixed = torch.empty((t, hidden), dtype=residual.dtype, device=residual.device)
    inj = torch.empty((t, hc), dtype=residual.dtype, device=residual.device)
    wgs = hidden if norm_w.numel() == hc * hidden else 0
    nkc = hc * hidden // ck
    nprog = nkc * triton.cdiv(np_, rb)
    zb = triton.next_power_of_2(triton.cdiv(n, nprog))
    k = hc3_kernel[(nprog,)](residual, block_output, inject_logits, norm_w, wgs, proj_q.view(torch.int32), proj_s,
                         up_q.view(torch.int32), up_s, comb, pacc, ss, zbuf, n, sync, mixed, inj, t, eps, scale,
                         np_, hidden, hc, ck, rb, 8, nkc, lowrank, 4, 1, 4, zb, abl, fast, tsb, tsb is not None, blate, lb, dp, num_warps=4)
    hc3.last = k
    return mixed, comb, inj
