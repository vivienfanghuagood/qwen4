# EXPERIMENT (TSW7_MOE2=1): one-shot MXFP4 decode MoE kernels for RDNA3 (wq8/moe_gu2.py, wq8/moe_down2.py).
import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import _dot8, _unpack


@gluon.jit
def moe_gu2_kernel(A, AS, W, WS, IDS, Inter, E: gl.constexpr, H: gl.constexpr, I: gl.constexpr,
                   TOP_K: gl.constexpr, AM: gl.constexpr, ASM: gl.constexpr, WE: gl.constexpr, WN: gl.constexpr,
                   WSE: gl.constexpr, WSN: gl.constexpr, ROWS: gl.constexpr, WR: gl.constexpr):
    # [2 (gate, up), ROWS, G, 4] words; lanes over the H/32 groups, warps over WR rows of each half.
    NW: gl.constexpr = gl.num_warps()
    G: gl.constexpr = H // 32
    L: gl.constexpr = gl.BlockedLayout([2 * WR // NW, ROWS // WR, G // 32, 4], [1, 1, 32, 1], [NW // WR, WR, 1, 1],
                                       [3, 2, 1, 0])
    SL: gl.constexpr = gl.SliceLayout(3, L)
    AL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, L))   # [G, 4]
    ASL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, SL))  # [G]
    route = gl.program_id(1)
    token = route // TOP_K
    expert = gl.load(IDS + route)
    expert = gl.where((expert >= 0) & (expert < E), expert, 0).to(gl.int64)
    r0 = gl.program_id(0) * ROWS
    hw = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, SL)))
    rw = gl.arange(0, ROWS, gl.SliceLayout(0, gl.SliceLayout(2, SL)))
    gw = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(1, SL)))
    ww = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L))))
    row = (hw[:, None] * I + r0 + rw[None, :]).to(gl.int64)[:, :, None]
    w_ptr = W + expert * WE + (row * WN + gw[None, None, :] * 4)[:, :, :, None] + ww[None, None, None, :]
    packed = gl.load(w_ptr)
    ws = gl.load(WS + expert * WSE + row * WSN + gw[None, None, :]).to(gl.int32)
    ga = gl.arange(0, G, gl.SliceLayout(1, AL))
    wa = gl.arange(0, 4, gl.SliceLayout(0, AL))
    a_ptr = A + token * AM + ga[:, None] * 4 + wa[None, :]
    a0 = gl.load(a_ptr)
    a1 = gl.load(a_ptr + H // 8)
    sa = gl.load(AS + token * ASM + gl.arange(0, G, ASL)).to(gl.int32)
    w0, w1 = _unpack(packed.to(gl.uint32, bitcast=True))
    a0b, w0b = gl.broadcast(a0[None, None, :, :], w0)
    a1b, w1b = gl.broadcast(a1[None, None, :, :], w1)
    dot32 = gl.sum(_dot8(a0b, a1b, w0b, w1b), 3).to(gl.float32)
    scale = sa[None, None, :] + ws - 256
    value = gl.inline_asm_elementwise("v_ldexp_f32 $0, $1, $2;", constraints="=v,v,v", args=[dot32, scale],
                                      dtype=gl.float32, is_pure=True, pack=1)
    value = gl.where((sa[None, None, :] == 255) | (ws == 255), float("nan"), value)
    gu = gl.sum(value, 2).to(gl.bfloat16).to(gl.float32)          # [2, ROWS]
    is_gate = (hw == 0)[:, None]
    gate = gl.sum(gl.where(is_gate, gu, 0.0), 0)
    up = gl.sum(gl.where(is_gate, 0.0, gu), 0)
    silu = (gate * (1.0 / (1.0 + gl.exp(-gate)))).to(gl.bfloat16)
    y = (silu * up.to(gl.bfloat16)).to(gl.bfloat16)
    OL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, SL))
    gl.store(Inter + route * I + r0 + gl.arange(0, ROWS, OL), y)


def moe_gu2(x_words, x_scales, w13, w13_scale, ids, inter, rows=4, wr=2, num_warps=4):
    t, top_k = ids.shape
    e, two_i, _ = w13.shape
    i = two_i // 2
    h = x_words.shape[1] * 4
    w = w13.view(torch.int32)
    return moe_gu2_kernel[(i // rows, t * top_k)](
        x_words, x_scales, w, w13_scale, ids, inter, e, h, i, top_k, x_words.stride(0), x_scales.stride(0),
        w.stride(0), w.stride(1), w13_scale.stride(0), w13_scale.stride(1), rows, wr, num_warps=num_warps)


@gluon.jit
def moe_down2_kernel(A, AS, W, WS, IDS, TW, Out, E: gl.constexpr, H: gl.constexpr, I: gl.constexpr,
                     TOP_K: gl.constexpr, AM: gl.constexpr, ASM: gl.constexpr, WE: gl.constexpr,
                     WN: gl.constexpr, WSE: gl.constexpr, WSN: gl.constexpr, OM: gl.constexpr,
                     ROWS: gl.constexpr, TG: gl.constexpr):
    # Lanes: TG over the I/32 groups (4 words each), 32/TG over rows; warps over routes.
    NW: gl.constexpr = gl.num_warps()
    G: gl.constexpr = I // 32
    TRW: gl.constexpr = 32 // TG
    L: gl.constexpr = gl.BlockedLayout([TOP_K // NW, ROWS // TRW, G // TG, 4], [1, TRW, TG, 1], [NW, 1, 1, 1],
                                       [3, 2, 1, 0])
    SL: gl.constexpr = gl.SliceLayout(3, L)            # [K, ROWS, G]
    AL: gl.constexpr = gl.SliceLayout(1, L)            # [K, G, 4]
    ASL: gl.constexpr = gl.SliceLayout(1, SL)          # [K, G]
    RL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, SL))  # [K]
    token = gl.program_id(1)
    r0 = gl.program_id(0) * ROWS
    slot = gl.arange(0, TOP_K, RL)
    route = token * TOP_K + slot
    expert = gl.load(IDS + route)
    valid = (expert >= 0) & (expert < E)
    weight = gl.where(valid, gl.load(TW + route).to(gl.float32), 0.0)
    e64 = gl.where(valid, expert, 0).to(gl.int64)
    # Weight words [K, ROWS, G, 4] and scales [K, ROWS, G].
    rw = gl.arange(0, ROWS, gl.SliceLayout(0, gl.SliceLayout(2, SL)))
    gw = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(1, SL)))
    ww = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L))))
    e3 = e64[:, None, None]
    row3 = (r0 + rw).to(gl.int64)[None, :, None]
    w_ptr = W + (e3 * WE + row3 * WN + gw[None, None, :] * 4)[:, :, :, None] + ww[None, None, None, :]
    ws_ptr = WS + e3 * WSE + row3 * WSN + gw[None, None, :]
    packed = gl.load(w_ptr)
    ws = gl.load(ws_ptr).to(gl.int32)
    # Activation words [K, G, 4] (lo and hi halves) and scales [K, G] of each route's intermediate row.
    ra = gl.convert_layout(route, gl.SliceLayout(1, gl.SliceLayout(2, AL))).to(gl.int64)
    ga = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(2, AL)))
    wa = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, AL)))
    a_ptr = A + ra[:, None, None] * AM + ga[None, :, None] * 4 + wa[None, None, :]
    a0 = gl.load(a_ptr)
    a1 = gl.load(a_ptr + I // 8)
    rs = gl.convert_layout(route, gl.SliceLayout(1, ASL)).to(gl.int64)
    gs = gl.arange(0, G, gl.SliceLayout(0, ASL))
    sa = gl.load(AS + rs[:, None] * ASM + gs[None, :]).to(gl.int32)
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
    OL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, SL))
    orow = r0 + gl.arange(0, ROWS, OL)
    gl.store(Out + token * OM + orow, out.to(gl.bfloat16))


def moe_down2(inter_words, inter_scales, w2, w2_scale, ids, weights, out, rows=8, tg=16, num_warps=4):
    t, top_k = ids.shape
    e, h, _ = w2.shape
    i = inter_words.shape[1] * 4
    w2w = w2.view(torch.int32)
    return moe_down2_kernel[(h // rows, t)](
        inter_words, inter_scales, w2w, w2_scale, ids, weights, out, e, h, i, top_k,
        inter_words.stride(0), inter_scales.stride(0), w2w.stride(0), w2w.stride(1), w2_scale.stride(0),
        w2_scale.stride(1), out.stride(0), rows, tg, num_warps=num_warps)


def supported(h, i, top_k):
    return h % 1024 == 0 and i % 512 == 0 and top_k in (4, 8, 16)
