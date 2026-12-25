# EXPERIMENT (TSW7_MOE_SH=1): Qwen MoE decode with the SHARED expert folded into the routed MXFP4 launches (RDNA3).
# Activations are int8 (quantize_a8 layout: lo/hi words, exponent byte e + 128). Shared weights are the W4 Q4_1 copies
# (fp16 d, m per 32) repacked to MXFP4 nibble order (byte j of a group = elements 2j | 2j+1 << 4), so
# word & 0x0F0F0F0F / (word >> 4) & 0x0F0F0F0F line up with the activation lo/hi words.
#   gu2s:  grid (I/ROWS, T*TOP_K + T); routes >= T*TOP_K are the shared expert of token route - T*TOP_K, written to
#          Inter like a routed row; the (r-block 0, shared) CTA also writes GATE[t] = sigmoid(x_t . w_gate).
#   down2s: routed weighted sum (as moe_down2) + GATE[t] * shared_down(inter[T*TOP_K + t]).
# Replaces gu2 + quant + down2 + shared gate_up GEMV + silu_and_mul + shared down GEMV + fused_gate_sigmoid_mul_add.
import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import _dot8, _unpack


def repack_q4_mx(packed, sc):
    """w4a8 quantize4 layout (byte b = q[b] | q[b+16] << 4 per group) -> MXFP4 nibble order (q[2j] | q[2j+1] << 4)."""
    n, kb = packed.shape
    p = packed.view(n, kb // 16, 16)
    q = torch.cat([p & 0xF, p >> 4], -1)                        # [n, G, 32] codes in element order
    mx = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    return mx.reshape(n, kb).contiguous(), sc.contiguous()


@gluon.jit
def _perm(first, second, index):
    return gl.inline_asm_elementwise("v_perm_b32 $0, $1, $2, $3;", constraints="=v,v,v,v", args=[first, second, index],
                                     dtype=gl.int32, is_pure=True, pack=1)


@gluon.jit
def _dot8pn(a0, a1, word):
    # Exact E2M1x2 dot without a sign select (bitwise equal to _unpack + _dot8): v_perm selectors 8..12 give 0x00 and
    # 13..15 give 0xFF, so with T = [0,1,2,3,4,5,7,11] (bytes 1,3,5,7 non-negative) every code c satisfies
    # 2 * e2m1(c) = perm(T, c) - perm(T, c ^ 8).
    lo = word & 0x0F0F0F0F
    hi = (word >> 4) & 0x0F0F0F0F
    p0 = _perm(0x0B070504, 0x03020100, lo)
    p1 = _perm(0x0B070504, 0x03020100, hi)
    n0 = _perm(0x0B070504, 0x03020100, lo ^ 0x08080808)
    n1 = _perm(0x0B070504, 0x03020100, hi ^ 0x08080808)
    return _dot8(a0, a1, p0, p1) - _dot8(a0, a1, n0, n1)


@gluon.jit
def _q4_value(packed, sd, a0, a1, sa, AX: gl.constexpr):
    # packed int32 [.., G, 4] Q4 codes (MX order), sd int32 [.., G] (fp16 d | fp16 m << 16), a0/a1 activation words
    # broadcastable to packed, sa [G] activation exponent bytes (e + 128). Returns per-group fp32 values [.., G].
    u = packed.to(gl.uint32, bitcast=True)
    w0 = (u & 0x0F0F0F0F).to(gl.int32, bitcast=True)
    w1 = ((u >> 4) & 0x0F0F0F0F).to(gl.int32, bitcast=True)
    a0b, w0b = gl.broadcast(a0, w0)
    a1b, w1b = gl.broadcast(a1, w1)
    dot = gl.sum(_dot8(a0b, a1b, w0b, w1b), AX).to(gl.float32)
    ones = gl.full(a0.shape, 0x01010101, gl.int32, a0.type.layout)
    xs = gl.sum(_dot8(a0, a1, ones, ones), AX).to(gl.float32)
    d = sd.to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    m = (sd >> 16).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    return gl.exp2(sa.to(gl.float32) - 128.0) * (d * dot + m * xs)


@gluon.jit
def _gu_rows(A_W, A_WS, woff, wsoff, a0, a1, sa, rw_dummy, SHARED: gl.constexpr, PN: gl.constexpr, SL: gl.constexpr):
    # gate/up dot products of ROWS rows (both halves) -> y = silu(gate) * up as BF16 values [ROWS] (fp32 tensor).
    if SHARED:
        packed = gl.load(A_W + woff)
        sd = gl.load(A_WS + wsoff)
        value = _q4_value(packed, sd, a0[None, None, :, :], a1[None, None, :, :], sa[None, None, :], 3)
    else:
        packed = gl.load(A_W + woff)
        ws = gl.load(A_WS + wsoff).to(gl.int32)
        if PN:
            a0b, pb = gl.broadcast(a0[None, None, :, :], packed)
            a1b, pb = gl.broadcast(a1[None, None, :, :], packed)
            dot32 = gl.sum(_dot8pn(a0b, a1b, pb), 3).to(gl.float32)
        else:
            w0, w1 = _unpack(packed.to(gl.uint32, bitcast=True))
            a0b, w0b = gl.broadcast(a0[None, None, :, :], w0)
            a1b, w1b = gl.broadcast(a1[None, None, :, :], w1)
            dot32 = gl.sum(_dot8(a0b, a1b, w0b, w1b), 3).to(gl.float32)
        scale = sa[None, None, :] + ws - 256
        value = gl.inline_asm_elementwise("v_ldexp_f32 $0, $1, $2;", constraints="=v,v,v", args=[dot32, scale],
                                          dtype=gl.float32, is_pure=True, pack=1)
        value = gl.where((sa[None, None, :] == 255) | (ws == 255), float("nan"), value)
    gu = gl.sum(value, 2).to(gl.bfloat16).to(gl.float32)          # [2, ROWS]
    hw = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, SL)))
    is_gate = (hw == 0)[:, None]
    gate = gl.sum(gl.where(is_gate, gu, 0.0), 0)
    up = gl.sum(gl.where(is_gate, 0.0, gu), 0)
    silu = (gate * (1.0 / (1.0 + gl.exp(-gate)))).to(gl.bfloat16)
    return (silu * up.to(gl.bfloat16)).to(gl.bfloat16)


@gluon.jit
def moe_gu2s_kernel(A, AS, W, WS, IDS, Inter, SQ, SS, X, XM, GW, GATE, E: gl.constexpr, H: gl.constexpr,
                    I: gl.constexpr, TOP_K: gl.constexpr, NR, AM: gl.constexpr, ASM: gl.constexpr, WE: gl.constexpr,
                    WN: gl.constexpr, WSE: gl.constexpr, WSN: gl.constexpr, ROWS: gl.constexpr, WR: gl.constexpr,
                    SWAP: gl.constexpr = False, PN: gl.constexpr = False, QI: gl.constexpr = False, IS=None,
                    TM=None, HAS_TM: gl.constexpr = False):
    # QI: each CTA computes NSUB = 32 / ROWS row blocks (one A8 group of 32 Inter values) and writes Inter already
    # quantized (quantize_a8 layout: Inter = words [NR + T, I/4] int32, IS = exponents [NR + T, I/32] uint8).
    NW: gl.constexpr = gl.num_warps()
    G: gl.constexpr = H // 32
    L: gl.constexpr = gl.BlockedLayout([2 * WR // NW, ROWS // WR, G // 32, 4], [1, 1, 32, 1], [NW // WR, WR, 1, 1],
                                       [3, 2, 1, 0])
    SL: gl.constexpr = gl.SliceLayout(3, L)
    AL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, L))   # [G, 4]
    ASL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, SL))  # [G]
    NSUB: gl.constexpr = 32 // ROWS if QI else 1
    BR: gl.constexpr = ROWS * NSUB
    # SWAP: route is the fast grid axis, so the routes that share an expert run close together (L2 reuse).
    route = gl.program_id(0) if SWAP else gl.program_id(1)
    rb = gl.program_id(1) if SWAP else gl.program_id(0)
    shared = route >= NR
    token = gl.where(shared, route - NR, route // TOP_K)
    if HAS_TM:
        # TSW7_DCONF: tokens past the draft-confidence window are never accepted; skip their routes.
        if gl.load(TM + token) == 0:
            return
    r0 = rb * BR
    hw = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, SL)))
    rw = gl.arange(0, ROWS, gl.SliceLayout(0, gl.SliceLayout(2, SL)))
    gw = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(1, SL)))
    ww = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L))))
    row = (hw[:, None] * I + r0 + rw[None, :]).to(gl.int64)[:, :, None]
    woff = (row * WN + gw[None, None, :] * 4)[:, :, :, None] + ww[None, None, None, :]
    ga = gl.arange(0, G, gl.SliceLayout(1, AL))
    wa = gl.arange(0, 4, gl.SliceLayout(0, AL))
    a_ptr = A + token * AM + ga[:, None] * 4 + wa[None, :]
    a0 = gl.load(a_ptr)
    a1 = gl.load(a_ptr + H // 8)
    sa = gl.load(AS + token * ASM + gl.arange(0, G, ASL)).to(gl.int32)
    OL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, SL))
    YL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, NW], [1, 0])     # [4 words, 8 values]
    yj = gl.arange(0, 4, gl.SliceLayout(1, YL))
    if QI:
        y_sm = gl.allocate_shared_memory(gl.float32, [32], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    if shared:
        if rb == 0:
            XL: gl.constexpr = gl.BlockedLayout([8], [32], [NW], [0])
            xo = gl.arange(0, H, XL)
            xv = gl.load(X + token * XM + xo).to(gl.float32)
            gv = gl.load(GW + xo).to(gl.float32)
            z = gl.sum(xv * gv, 0)
            gl.store(GATE + token, 1.0 / (1.0 + gl.exp(-z)))
        for j in gl.static_range(NSUB):
            y = _gu_rows(SQ, SS, woff + j * ROWS * WN, row * G + gw[None, None, :] + j * ROWS * G, a0, a1, sa, 0,
                         True, PN, SL)
            if QI:
                y_sm.slice(j * ROWS, ROWS).store(y.to(gl.float32))
            else:
                gl.store(Inter + route * I + r0 + gl.arange(0, ROWS, OL), y)
    else:
        expert = gl.load(IDS + route)
        expert = gl.where((expert >= 0) & (expert < E), expert, 0).to(gl.int64)
        for j in gl.static_range(NSUB):
            y = _gu_rows(W + expert * WE, WS + expert * WSE, woff + j * ROWS * WN,
                         row * WSN + gw[None, None, :] + j * ROWS * WSN, a0, a1, sa, 0, False, PN, SL)
            if QI:
                y_sm.slice(j * ROWS, ROWS).store(y.to(gl.float32))
            else:
                gl.store(Inter + route * I + r0 + gl.arange(0, ROWS, OL), y)
    if QI:
        gl.barrier()
        yy = y_sm.reinterpret(gl.float32, [4, 8], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])).load(YL)
        # quantize_a8 of the group rb: words w = j (values rb*32 + j*8 + i), lo = even i, hi = odd i.
        amax = gl.max(gl.max(gl.abs(yy), 1), 0)
        e = gl.where(amax > 0, gl.ceil(gl.log2(amax * (1.0 / 127.0))), -128.0)
        e = gl.minimum(gl.maximum(e, -128.0), 126.0)
        v = yy * gl.exp2(-e)
        v = gl.minimum(gl.maximum(v, -127.0), 127.0)
        q = (v + 12582912.0).to(gl.int32, bitcast=True) & 0xFF
        yi = gl.arange(0, 8, gl.SliceLayout(0, YL))
        shift = ((yi // 2) * 8)[None, :]
        odd = (yi % 2 == 1)[None, :]
        low = gl.sum(gl.where(odd, 0, q << shift), 1)
        high = gl.sum(gl.where(odd, q << shift, 0), 1)
        gl.store(Inter + route * (I // 4) + rb * 4 + yj, low)
        gl.store(Inter + route * (I // 4) + I // 8 + rb * 4 + yj, high)
        ZL: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
        zi = gl.arange(0, 1, ZL)
        gl.store(IS + route * (I // 32) + rb + zi, (gl.zeros([1], gl.float32, ZL) + e + 128.0).to(gl.int32).to(gl.uint8))


@gluon.jit
def moe_down2s_kernel(A, AS, W, WS, IDS, TW, Out, SQ, SS, GATE, E: gl.constexpr, H: gl.constexpr, I: gl.constexpr,
                      TOP_K: gl.constexpr, NR, AM: gl.constexpr, ASM: gl.constexpr, WE: gl.constexpr,
                      WN: gl.constexpr, WSE: gl.constexpr, WSN: gl.constexpr, OM: gl.constexpr,
                      ROWS: gl.constexpr, TG: gl.constexpr, SWAP: gl.constexpr = False,
                      PN: gl.constexpr = False, TM=None, HAS_TM: gl.constexpr = False):
    NW: gl.constexpr = gl.num_warps()
    G: gl.constexpr = I // 32
    TRW: gl.constexpr = 32 // TG
    L: gl.constexpr = gl.BlockedLayout([TOP_K // NW, ROWS // TRW, G // TG, 4], [1, TRW, TG, 1], [NW, 1, 1, 1],
                                       [3, 2, 1, 0])
    SL: gl.constexpr = gl.SliceLayout(3, L)            # [K, ROWS, G]
    AL: gl.constexpr = gl.SliceLayout(1, L)            # [K, G, 4]
    ASL: gl.constexpr = gl.SliceLayout(1, SL)          # [K, G]
    RL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, SL))  # [K]
    token = gl.program_id(0) if SWAP else gl.program_id(1)
    r0 = (gl.program_id(1) if SWAP else gl.program_id(0)) * ROWS
    if HAS_TM:
        if gl.load(TM + token) == 0:
            ZL: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
            zo = r0 + gl.arange(0, ROWS, ZL)
            gl.store(Out + token * OM + zo, gl.zeros([ROWS], gl.bfloat16, ZL))
            return
    slot = gl.arange(0, TOP_K, RL)
    route = token * TOP_K + slot
    expert = gl.load(IDS + route)
    valid = (expert >= 0) & (expert < E)
    weight = gl.where(valid, gl.load(TW + route).to(gl.float32), 0.0)
    e64 = gl.where(valid, expert, 0).to(gl.int64)
    rw = gl.arange(0, ROWS, gl.SliceLayout(0, gl.SliceLayout(2, SL)))
    gw = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(1, SL)))
    ww = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L))))
    e3 = e64[:, None, None]
    row3 = (r0 + rw).to(gl.int64)[None, :, None]
    w_ptr = W + (e3 * WE + row3 * WN + gw[None, None, :] * 4)[:, :, :, None] + ww[None, None, None, :]
    ws_ptr = WS + e3 * WSE + row3 * WSN + gw[None, None, :]
    packed = gl.load(w_ptr)
    ws = gl.load(ws_ptr).to(gl.int32)
    # Shared-expert weights for these rows: [ROWS, G, 4] in Slice(0, L) (replicated over the route warps).
    SL0: gl.constexpr = gl.SliceLayout(0, L)
    r_s = gl.arange(0, ROWS, gl.SliceLayout(1, gl.SliceLayout(2, SL0)))
    g_s = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(2, SL0)))
    w_s = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, SL0)))
    srow = (r0 + r_s).to(gl.int64)
    s_packed = gl.load(SQ + (srow[:, None] * WN + g_s[None, :] * 4)[:, :, None] + w_s[None, None, :])
    s_sd = gl.load(SS + srow[:, None] * G + g_s[None, :])
    ra = gl.convert_layout(route, gl.SliceLayout(1, gl.SliceLayout(2, AL))).to(gl.int64)
    ga = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(2, AL)))
    wa = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, AL)))
    a_ptr = A + ra[:, None, None] * AM + ga[None, :, None] * 4 + wa[None, None, :]
    a0 = gl.load(a_ptr)
    a1 = gl.load(a_ptr + I // 8)
    rs = gl.convert_layout(route, gl.SliceLayout(1, ASL)).to(gl.int64)
    gs = gl.arange(0, G, gl.SliceLayout(0, ASL))
    sa = gl.load(AS + rs[:, None] * ASM + gs[None, :]).to(gl.int32)
    if PN:
        a0b, pb = gl.broadcast(a0[:, None, :, :], packed)
        a1b, pb = gl.broadcast(a1[:, None, :, :], packed)
        dot32 = gl.sum(_dot8pn(a0b, a1b, pb), 3).to(gl.float32)
    else:
        w0, w1 = _unpack(packed.to(gl.uint32, bitcast=True))
        a0b, w0b = gl.broadcast(a0[:, None, :, :], w0)
        a1b, w1b = gl.broadcast(a1[:, None, :, :], w1)
        dot32 = gl.sum(_dot8(a0b, a1b, w0b, w1b), 3).to(gl.float32)
    scale = sa[:, None, :] + ws - 256
    value = gl.inline_asm_elementwise("v_ldexp_f32 $0, $1, $2;", constraints="=v,v,v", args=[dot32, scale],
                                      dtype=gl.float32, is_pure=True, pack=1)
    value = gl.where((sa[:, None, :] == 255) | (ws == 255), float("nan"), value)
    per_route = gl.sum(value, 2).to(gl.bfloat16).to(gl.float32)           # [K, ROWS]
    wk = gl.convert_layout(weight, gl.SliceLayout(1, gl.SliceLayout(2, SL)))
    vk = gl.convert_layout(valid, gl.SliceLayout(1, gl.SliceLayout(2, SL)))
    out = gl.sum(gl.where(vk[:, None], per_route * wk[:, None], 0.0), 0)
    # Shared row NR + token: activation words [G, 4] and exponents [G] in Slice(0, L) layouts.
    ga_s = gl.arange(0, G, gl.SliceLayout(1, gl.SliceLayout(0, SL0)))
    wa_s = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(0, SL0)))
    sh_row = (NR + token).to(gl.int64)
    sa_ptr = A + sh_row * AM + ga_s[:, None] * 4 + wa_s[None, :]
    sa0 = gl.load(sa_ptr)
    sa1 = gl.load(sa_ptr + I // 8)
    ssa = gl.load(AS + sh_row * ASM + g_s).to(gl.int32)
    sval = _q4_value(s_packed, s_sd, sa0[None, :, :], sa1[None, :, :], ssa[None, :], 2)
    shared = gl.sum(sval, 1).to(gl.bfloat16).to(gl.float32)               # [ROWS]
    g = gl.load(GATE + token)
    out = out + g * gl.convert_layout(shared, out.type.layout)
    OL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, SL))
    orow = r0 + gl.arange(0, ROWS, OL)
    gl.store(Out + token * OM + orow, out.to(gl.bfloat16))


def moe_shared_decode(x, w13, s13, w2, s2, ids, tw, sgu, sdown, gate_w, quantize_rows, swap=False, pn=False, qi=False,
                      tmask=None):
    """x [T, H] bf16; w13/s13/w2/s2 MXFP4 experts; ids/tw [T, TOP_K]; sgu = (q [2I, H/2] MX-order, sc [2I, H/32]),
    sdown = (q [H, I/2], sc [H, I/32]); gate_w [H] bf16. quantize_rows must be the A8 quantizer."""
    t, h = x.shape
    top_k = ids.shape[1]
    e, two_i, _ = w13.shape
    i = two_i // 2
    nr = t * top_k
    ids = ids.to(torch.int32).contiguous()
    tw = tw.to(torch.float32).contiguous()
    xw, xs = quantize_rows(x)
    gate = torch.empty((t,), dtype=torch.float32, device=x.device)
    w = w13.view(torch.int32)
    rows, wr = 8, 4
    if qi:
        import os as _os
        qr, qw, qn = (int(v) for v in _os.environ.get("TSW7_QI_CFG", "8:4:4").split(":"))
        iw = torch.empty((nr + t, i // 4), dtype=torch.int32, device=x.device)
        isc = torch.empty((nr + t, i // 32), dtype=torch.uint8, device=x.device)
        nb = i // 32
        moe_gu2s_kernel[(nr + t, nb) if swap else (nb, nr + t)](
            xw, xs, w, s13, ids, iw, sgu[0].view(torch.int32), sgu[1], x, x.stride(0), gate_w, gate, e, h, i, top_k,
            nr, xw.stride(0), xs.stride(0), w.stride(0), w.stride(1), s13.stride(0), s13.stride(1), qr, qw, swap, pn,
            True, isc, tmask, tmask is not None, num_warps=qn)
    else:
        inter = torch.empty((nr + t, i), dtype=torch.bfloat16, device=x.device)
        moe_gu2s_kernel[(nr + t, i // rows) if swap else (i // rows, nr + t)](
            xw, xs, w, s13, ids, inter, sgu[0].view(torch.int32), sgu[1], x, x.stride(0), gate_w, gate, e, h, i, top_k,
            nr, xw.stride(0), xs.stride(0), w.stride(0), w.stride(1), s13.stride(0), s13.stride(1), rows, wr, swap, pn,
            False, None, tmask, tmask is not None, num_warps=4)
        iw, isc = quantize_rows(inter)
    out = torch.empty((t, h), dtype=x.dtype, device=x.device)
    w2w = w2.view(torch.int32)
    moe_down2s_kernel[(t, h // 8) if swap else (h // 8, t)](
        iw, isc, w2w, s2, ids, tw, out, sdown[0].view(torch.int32), sdown[1], gate, e, h, i, top_k, nr,
        iw.stride(0), isc.stride(0), w2w.stride(0), w2w.stride(1), s2.stride(0), s2.stride(1), out.stride(0), 8, 16,
        swap, pn, tmask, tmask is not None, num_warps=4)
    return out
