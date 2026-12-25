# EXPERIMENT (TSW7_GDN_GLUON=1): GDN draft-tree verify for RDNA3 (gfx1100) in Gluon.
# Same math as _gdn_tree_verify_chunked_kernel (tree and retained-history chain paths), for up to 8 nodes:
#   S = [k; q] (16 x K, raw bf16 rows), G = S S^T and P = S h^T on WMMA (fp32 accumulate);
#   l2norm factors come from diag(G) and scale the products afterwards (as the CDNA4 RAW_DOT path).
#   The 8x8 gate/decay math holds two (t, s) entries per lane; the triangular solve is forward substitution
#   over the ancestor-ordered nodes with each lane owning a value column and reading matrix rows from LDS.
# Retained history (<= 16 FP32 records): past_k S^T on WMMA with past_k split into bf16 hi + lo (~fp32),
#   then the per-record decay weights and corrections fold into kh/qh in projection space.
# One wave per (request, value head, BV=16 value columns) program.
import torch
from tokenspeed_kernel_amd._triton import gl, gluon

TB = 8
LAST = None


@gluon.jit
def _gdn_verify_kernel(A_log, a, dt_bias, q, k, v, b, o, h0, h0_row_stride, h0_idx, anc_bits, replay,
                       scale, T, qs_n, qs_t, ks_n, ks_t, vs_n, vs_t, as_n, as_t, bs_n, bs_t,
                       records, record_slots, previous_rows, previous_lengths, record_slot_stride, record_slot_count,
                       H: gl.constexpr, HV: gl.constexpr, K: gl.constexpr, V: gl.constexpr,
                       BV: gl.constexpr, HAS_REPLAY: gl.constexpr, HAS_RETAINED: gl.constexpr):
    TB: gl.constexpr = 8
    wmma: gl.constexpr = gl.amd.AMDWMMALayout(version=1, transposed=False, warp_bases=[], reg_bases=[],
                                              instr_shape=[16, 16, 16])
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=16)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=16)
    LD2: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [1, 1], [1, 0])
    LR: gl.constexpr = gl.BlockedLayout([TB], [32], [1], [0])
    L1T: gl.constexpr = gl.BlockedLayout([1, TB], [32, 1], [1, 1], [1, 0])
    SM1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    LU: gl.constexpr = gl.BlockedLayout([TB, 1], [1, 32], [1, 1], [0, 1])
    SM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    LUT: gl.constexpr = gl.SliceLayout(1, LU)
    LUV: gl.constexpr = gl.SliceLayout(0, LU)
    LR16: gl.constexpr = gl.BlockedLayout([16], [32], [1], [0])
    LH: gl.constexpr = gl.BlockedLayout([16, 1], [1, 32], [1, 1], [0, 1])
    RWR: gl.constexpr = H * K + HV * (V + 1)

    i_v = gl.program_id(0)
    i_nh = gl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    v0 = i_v * BV
    idx = gl.load(h0_idx + i_n).to(gl.int64)
    has_h = idx >= 0
    hbase = h0 + idx * h0_row_stride + i_hv * (V * K) + v0 * K

    qb = q + i_n.to(gl.int64) * qs_n + i_h * K
    kb = k + i_n.to(gl.int64) * ks_n + i_h * K

    # WMMA operands: A rows / B columns 0..7 are k nodes, 8..15 are q nodes.
    am = gl.arange(0, 16, layout=gl.SliceLayout(1, dot_a))
    ak = gl.arange(0, 16, layout=gl.SliceLayout(0, dot_a))
    a_node = am % TB
    a_row = gl.where(am < TB, kb + a_node * ks_t, qb + a_node * qs_t)
    a_ptr = a_row[:, None] + ak[None, :]
    a_msk = (a_node < T)[:, None] & (ak >= 0)[None, :]
    bk = gl.arange(0, 16, layout=gl.SliceLayout(1, dot_b))
    bn = gl.arange(0, 16, layout=gl.SliceLayout(0, dot_b))
    b_node = bn % TB
    s_row = gl.where(bn < TB, kb + b_node * ks_t, qb + b_node * qs_t)
    s_ptr = s_row[None, :] + bk[:, None]
    s_msk = (b_node < T)[None, :] & (bk >= 0)[:, None]
    h_ptr = hbase + bn[None, :] * K + bk[:, None]
    h_msk = has_h & (bn < BV)[None, :] & (bk >= 0)[:, None]

    # Small per-node inputs, issued before the WMMA loop.
    rr = gl.arange(0, TB, layout=LR)
    rv = rr < T
    a_r = gl.load(a + i_n * as_n + rr * as_t + i_hv, mask=rv, other=0).to(gl.float32)
    b_r = gl.load(b + i_n * bs_n + rr * bs_t + i_hv, mask=rv, other=0).to(gl.float32)
    if HAS_RETAINED:
        bits_r = gl.where(rv, (2 << rr) - 1, 0)
        slot = gl.load(record_slots + i_n).to(gl.int64)
        live = (slot > 0) & (slot < record_slot_count - 1) & has_h
        prev = gl.load(previous_rows + i_n).to(gl.int64)
        length = gl.load(previous_lengths + gl.maximum(prev, 0), mask=live & (prev >= 0), other=0)
        rbase = records + slot * record_slot_stride
        hm = gl.arange(0, 16, layout=gl.SliceLayout(1, dot_a))
        pk_ptr = rbase + hm[:, None].to(gl.int64) * RWR + i_h * K + ak[None, :]
        pk_msk = (hm < length)[:, None] & (ak >= 0)[None, :]
        Hk = gl.zeros([16, 16], gl.float32, wmma)
    else:
        bits_r = gl.load(anc_bits + i_n * T + rr, mask=rv, other=0).to(gl.int32)
    A_ = gl.exp(gl.load(A_log + i_hv).to(gl.float32))
    dtb = gl.load(dt_bias + i_hv).to(gl.float32)
    ut = gl.arange(0, TB, layout=LUT)
    uv = gl.arange(0, BV, layout=LUV)
    v_tile = gl.load(v + i_n * vs_n + ut[:, None] * vs_t + i_hv * V + v0 + uv[None, :],
                     mask=(ut < T)[:, None] & (uv < BV)[None, :], other=0)

    G = gl.zeros([16, 16], gl.float32, wmma)
    P = gl.zeros([16, BV], gl.float32, wmma)
    for kc in gl.static_range(0, K, 16):
        sa = gl.load(a_ptr + kc, mask=a_msk, other=0.0)
        sb = gl.load(s_ptr + kc, mask=s_msk, other=0.0)
        hb = gl.load(h_ptr + kc, mask=h_msk, other=0.0)
        G = gl.amd.rdna3.wmma(sa, sb, G)
        P = gl.amd.rdna3.wmma(sa, hb, P)

    if HAS_RETAINED:
        for kc in range(0, K, 16):
            pk = gl.load(pk_ptr + kc, mask=pk_msk, other=0.0)
            sb2 = gl.load(s_ptr + kc, mask=s_msk, other=0.0)
            pk_hi = pk.to(gl.bfloat16)
            pk_lo = (pk - pk_hi.to(gl.float32)).to(gl.bfloat16)
            Hk = gl.amd.rdna3.wmma(pk_hi, sb2, Hk)
            Hk = gl.amd.rdna3.wmma(pk_lo, sb2, Hk)

    if HAS_REPLAY:
        RW: gl.constexpr = H * K + HV * V + 2 * HV
        rrow = replay + (i_n * T + ut).to(gl.int64) * RW
        gl.store(rrow[:, None] + H * K + i_hv * V + v0 + uv[None, :], v_tile,
                 mask=(ut < T)[:, None] & (uv < BV)[None, :])
        if i_v == 0:
            rrt = replay + (i_n * T + rr).to(gl.int64) * RW + H * K + HV * V + i_hv
            gl.store(rrt, a_r.to(replay.dtype.element_ty), mask=rv)
            gl.store(rrt + HV, b_r.to(replay.dtype.element_ty), mask=rv)
            if i_hv % (HV // H) == 0:
                LK: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, 1], [1, 0])
                kt = gl.arange(0, TB, layout=gl.SliceLayout(1, LK))
                kk_ = gl.arange(0, K, layout=gl.SliceLayout(0, LK))
                km = (kt < T)[:, None] & (kk_ < K)[None, :]
                kv = gl.load(kb + kt[:, None] * ks_t + kk_[None, :], mask=km, other=0)
                rk = replay + (i_n * T + kt).to(gl.int64) * RW + i_h * K
                gl.store(rk[:, None] + kk_[None, :], kv, mask=km)

    g_sm = gl.allocate_shared_memory(gl.float32, [16, 16], SM, G)
    p_sm = gl.allocate_shared_memory(gl.float32, [16, BV], SM, P)
    # 8x8 node math: two (t, s) entries per lane.
    kk = g_sm.slice(0, TB, 0).slice(0, TB, 1).load(LD2)
    qk = g_sm.slice(TB, TB, 0).slice(0, TB, 1).load(LD2)
    qq = g_sm.slice(TB, TB, 0).slice(TB, TB, 1).load(LD2)
    dt = gl.arange(0, TB, layout=gl.SliceLayout(1, LD2))
    ds = gl.arange(0, TB, layout=gl.SliceLayout(0, LD2))
    diag = dt[:, None] == ds[None, :]
    rk_t = gl.rsqrt(gl.sum(gl.where(diag, kk, 0.0), 1) + 1e-6)
    rk_s = gl.rsqrt(gl.sum(gl.where(diag, kk, 0.0), 0) + 1e-6)
    rq_t = scale * gl.rsqrt(gl.sum(gl.where(diag, qq, 0.0), 1) + 1e-6)
    # Per-node gates, replicated in every lane (8 values).
    x_r = a_r + dtb
    g_r = gl.maximum(-A_ * gl.where(x_r <= 20.0, gl.log(1.0 + gl.exp(x_r)), x_r), -1e30)
    beta_r = 1.0 / (1.0 + gl.exp(-b_r))
    if HAS_RETAINED:
        bits_t = gl.where(dt < T, (2 << dt) - 1, 0)
        bits_s = gl.where(ds < T, (2 << ds) - 1, 0)
    else:
        bits_t = gl.load(anc_bits + i_n * T + dt, mask=dt < T, other=0).to(gl.int32)
        bits_s = gl.load(anc_bits + i_n * T + ds, mask=ds < T, other=0).to(gl.int32)
    anc = ((bits_t[:, None] >> ds[None, :]) & 1) != 0
    seg = gl.zeros([TB, TB], gl.float32, LD2)
    gate_r = gl.zeros([TB], gl.float32, LR)
    for j in gl.static_range(TB):
        g_j = gl.sum(gl.where(rr == j, g_r, 0.0), 0)
        seg += gl.where((((bits_t >> j) & 1) != 0)[:, None] & (((bits_s >> j) & 1) == 0)[None, :], g_j, 0.0)
        gate_r += gl.where(((bits_r >> j) & 1) != 0, g_j, 0.0)
    beta_t = gl.convert_layout(beta_r, gl.SliceLayout(1, LD2))
    decay = gl.where(anc, gl.exp(seg), 0.0)
    m = gl.where(anc & (dt[:, None] != ds[None, :]), (beta_t * rk_t)[:, None] * decay * kk * rk_s[None, :], 0.0)
    dq = decay * qk * rq_t[:, None] * rk_s[None, :]
    m_sm = gl.allocate_shared_memory(gl.float32, [TB, TB], SM, m)
    dq_sm = gl.allocate_shared_memory(gl.float32, [TB, TB], SM, dq)
    rk_sm = gl.allocate_shared_memory(gl.float32, [TB], SM1, rk_t)
    rq_sm = gl.allocate_shared_memory(gl.float32, [TB], SM1, rq_t)

    kh = p_sm.slice(0, TB, 0).load(LU)
    qh = p_sm.slice(TB, TB, 0).load(LU)
    rku = rk_sm.load(LUT)
    rqu = rq_sm.load(LUT)
    dh0 = gl.convert_layout(gl.exp(gate_r), LUT)
    betau = gl.convert_layout(beta_r, LUT)
    kh = rku[:, None] * kh
    qh = rqu[:, None] * qh
    if HAS_RETAINED:
        # h_eff = base * h0 + sum_r w_r u_r k_r^T, applied to the normalized k and q of each node.
        hk_sm = gl.allocate_shared_memory(gl.float32, [16, 16], SM, Hk)
        r16 = gl.arange(0, 16, layout=LR16)
        g_hist = gl.load(rbase + r16.to(gl.int64) * RWR + H * K + HV * V + i_hv, mask=r16 < length, other=0.0)
        g_next = gl.load(rbase + (r16 + 1).to(gl.int64) * RWR + H * K + HV * V + i_hv,
                         mask=(r16 + 1) < length, other=0.0)
        w_hist = gl.exp(gl.cumsum(g_next, 0, reverse=True))
        base = gl.exp(gl.sum(g_hist, 0))
        hr = gl.arange(0, 16, layout=gl.SliceLayout(1, LH))
        hv_ = gl.arange(0, BV, layout=gl.SliceLayout(0, LH))
        u_hist = gl.load(rbase + hr[:, None].to(gl.int64) * RWR + H * K + i_hv * V + v0 + hv_[None, :],
                         mask=(hr < length)[:, None] & (hv_ < BV)[None, :], other=0.0)
        u_w = u_hist * gl.convert_layout(w_hist, gl.SliceLayout(1, LH))[:, None]
        uw_sm = gl.allocate_shared_memory(gl.float32, [16, BV], SM, u_w)
        L1V: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 1], [1, 0])
        kx = gl.zeros([TB, BV], gl.float32, LU)
        qx = gl.zeros([TB, BV], gl.float32, LU)
        uw_rows = uw_sm.reinterpret(gl.float32, [16, 1, BV], SM)
        hk_rows = hk_sm.reinterpret(gl.float32, [16, 1, 16], SM)
        for r in range(length):
            u_r = gl.convert_layout(gl.sum(uw_rows.index(r).load(L1V), 0), LUV)
            hrow = hk_rows.index(r)
            hk_r = gl.convert_layout(gl.sum(hrow.slice(0, TB, 1).load(L1T), 0), LUT)
            hq_r = gl.convert_layout(gl.sum(hrow.slice(TB, TB, 1).load(L1T), 0), LUT)
            kx += hk_r[:, None] * u_r[None, :]
            qx += hq_r[:, None] * u_r[None, :]
        kh = gl.where(base > 0, kh * base, 0.0) + rku[:, None] * kx
        qh = gl.where(base > 0, qh * base, 0.0) + rqu[:, None] * qx
    kh = gl.where(dh0[:, None] > 0, dh0[:, None] * kh, 0.0)
    qh = gl.where(dh0[:, None] > 0, dh0[:, None] * qh, 0.0)
    rhs = betau[:, None] * (v_tile.to(gl.float32) - kh)

    U = gl.zeros([TB, BV], gl.float32, LU)
    for t in gl.static_range(TB):
        mrow = gl.convert_layout(gl.sum(m_sm.slice(t, 1, 0).load(L1T), 0), LUT)
        r_t = gl.sum(gl.where(ut[:, None] == t, rhs, 0.0), 0)
        u_t = r_t - gl.sum(mrow[:, None] * U, 0)
        U = gl.where(ut[:, None] == t, u_t[None, :], U)
    O = qh
    for t in gl.static_range(TB):
        drow = gl.convert_layout(gl.sum(dq_sm.slice(t, 1, 0).load(L1T), 0), LUT)
        o_t = gl.sum(drow[:, None] * U, 0)
        O = gl.where(ut[:, None] == t, O + o_t[None, :], O)
    if HAS_RETAINED:
        O = gl.where(has_h, O, 0.0)
        crow = rbase + (length + ut).to(gl.int64) * RWR
        gl.store(crow[:, None] + H * K + i_hv * V + v0 + uv[None, :], U,
                 mask=live & (ut < T)[:, None] & (uv < BV)[None, :])
        if i_v == 0:
            gl.store(rbase + (length + rr).to(gl.int64) * RWR + H * K + HV * V + i_hv, g_r, mask=live & rv)
            if i_hv % (HV // H) == 0:
                LK2: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, 1], [1, 0])
                kt2 = gl.arange(0, TB, layout=gl.SliceLayout(1, LK2))
                kc2 = gl.arange(0, K, layout=gl.SliceLayout(0, LK2))
                km2 = (kt2 < T)[:, None] & (kc2 < K)[None, :]
                kraw = gl.load(kb + kt2[:, None] * ks_t + kc2[None, :], mask=km2, other=0).to(gl.float32)
                rk2 = rk_sm.load(gl.SliceLayout(1, LK2))
                gl.store(rbase + (length + kt2[:, None]).to(gl.int64) * RWR + i_h * K + kc2[None, :],
                         kraw * rk2[:, None], mask=live & km2)
    gl.store(o + ((i_n * T + ut[:, None]).to(gl.int64) * HV + i_hv) * V + v0 + uv[None, :],
             O.to(o.dtype.element_ty), mask=(ut < T)[:, None] & (uv < BV)[None, :])


def supported(q, k, v, initial_state, retained, tree_ancestors, use_qk_l2norm=True):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if not use_qk_l2norm or (retained is None) == (tree_ancestors is None):
        return False
    if retained is not None:
        rec = retained.records
        if (rec.dtype != torch.float32 or rec.dim() != 3 or rec.shape[1] > 16 or rec.stride(2) != 1
                or rec.stride(1) != H * K + HV * (V + 1)):
            return False
    return (1 <= T <= TB and K % 16 == 0 and V % 16 == 0
            and q.stride(3) == 1 and k.stride(3) == 1 and v.stride(3) == 1 and v.stride(2) == V
            and initial_state.dtype == torch.bfloat16 and q.dtype == k.dtype == torch.bfloat16
            and initial_state.stride(1) == V * K and initial_state.stride(2) == K)


def gdn_tree_verify(q, k, v, *, A_log, a, dt_bias, b, initial_state, initial_state_indices, scale,
                    use_qk_l2norm, tree_ancestors, replay_payload, retained, compile_only=False, BV=16):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if scale is None:
        scale = K ** -0.5
    o = q.new_empty(B, T, HV, V)
    assert a.stride(2) == 1 and b.stride(2) == 1
    r = retained
    global LAST
    LAST = _gdn_verify_kernel[(V // BV, B * HV)](
        A_log, a, dt_bias, q, k, v, b, o, initial_state, initial_state.stride(0), initial_state_indices,
        o if tree_ancestors is None else tree_ancestors, o if replay_payload is None else replay_payload, scale, T,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
        o if r is None else r.records, o if r is None else r.slots, o if r is None else r.previous_rows,
        o if r is None else r.previous_lengths, 0 if r is None else r.records.stride(0),
        0 if r is None else r.records.shape[0],
        H, HV, K, V, BV, replay_payload is not None, r is not None, num_warps=1)
    return o
