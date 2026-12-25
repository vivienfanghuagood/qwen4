# Prototype: weight-only INT8 (per-32 or per-128 group FP16 scales) decode GEMM for RDNA3/RDNA4.
# out[m, n] = sum_k a[m, k] * q[n, k] * s[n, k // G], FP32 sums, BF16 out. Streams q once.
import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

MAX_ROWS = 4


@gluon.jit(do_not_specialize=("M",))
def w8_decode_kernel(A, Q, S, Out, M, N, K: gl.constexpr, G: gl.constexpr, MP: gl.constexpr,
                     BLOCK_N: gl.constexpr, VEC: gl.constexpr):
    # [MP, BLOCK_N, GROUPS, G]: a warp covers one weight row's K step; each lane loads VEC int8.
    TG: gl.constexpr = G // VEC            # lanes per group
    TP: gl.constexpr = 32 // TG            # groups per warp step
    L: gl.constexpr = gl.BlockedLayout([MP, 1, 1, VEC], [1, 1, TP, TG], [1, gl.num_warps(), 1, 1], [3, 2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    BK: gl.constexpr = TP * G
    n0 = gl.program_id(0) * BLOCK_N
    # Row blocks of MP rows; blocks sharing an N tile reread it from L2/MALL.
    m0 = gl.program_id(1) * MP
    A += m0.to(gl.int64) * K
    Out += m0.to(gl.int64) * N
    M = M - m0
    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(2, WL)))
    rg = gl.arange(0, TP, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
    re = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    rows = gl.minimum(n0 + rn, N - 1).to(gl.int64)
    q_ptr = Q + rows[:, None, None] * K + rg[None, :, None] * G + re[None, None, :]
    s_ptr = S + rows[:, None] * (K // G) + rg[None, :]
    rm = gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, AL)))
    ag = gl.arange(0, TP, gl.SliceLayout(0, gl.SliceLayout(2, AL)))
    ae = gl.arange(0, G, gl.SliceLayout(0, gl.SliceLayout(1, AL)))
    a_ptr = A + gl.minimum(rm, M - 1)[:, None, None] * K + ag[None, :, None] * G + ae[None, None, :]
    acc = gl.zeros([MP, BLOCK_N, TP, G], gl.float32, L)
    q = gl.load(q_ptr)
    s = gl.load(s_ptr)
    for k in range(0, K, BK):
        nk = gl.minimum(k + BK, K - BK)
        q_next = gl.load(q_ptr + nk)
        s_next = gl.load(s_ptr + nk // G)
        a = gl.load(a_ptr + k).to(gl.float32)
        w = q.to(gl.float32) * s.to(gl.float32)[:, :, None]
        acc += a[:, None, :, :] * w[None, :, :, :]
        q = q_next
        s = s_next
    y = gl.sum(gl.sum(acc, 3), 2).to(gl.bfloat16)
    OL: gl.constexpr = gl.SliceLayout(2, gl.SliceLayout(3, L))
    om = gl.arange(0, MP, gl.SliceLayout(1, OL))
    on = n0 + gl.arange(0, BLOCK_N, gl.SliceLayout(0, OL))
    gl.store(Out + om[:, None] * N + on[None, :], y, mask=(om[:, None] < M) & (on[None, :] < N))


def quantize(w: torch.Tensor, g: int):
    v = w.float().view(w.shape[0], -1, g)
    s = (v.abs().amax(-1, keepdim=True) / 127).to(torch.float16)
    sf = s.float()
    q = torch.where(sf > 0, torch.round(v / sf), 0).clamp(-127, 127).to(torch.int8)
    return q.view(w.shape).contiguous(), s.view(w.shape[0], -1).contiguous()


def w8_decode(a, q, s, g, block_n=16, num_warps=8, vec=16, out=None, mp=MAX_ROWS):
    m, k = a.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    mp = 1 if m == 1 else min(mp, triton.next_power_of_2(m))
    w8_decode_kernel[(triton.cdiv(n, block_n), triton.cdiv(m, mp))](a, q, s, out, m, n, k, g, mp, block_n, vec,
                                                                   num_warps=num_warps)
    return out
