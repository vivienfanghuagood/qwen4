# EXPERIMENT (TSW7_MOE_A8=1): int8 activations for the MXFP4 decode MoE kernels (W4A8 instead of W4A4).
# Same output layout as gluon_mm_mxfp4_decode_quantize_gfx120x: per row [lo words | hi words] (K/8 int32 each,
# lo word w of group g holds elements g*32 + w*8 + {0,2,4,6}, hi word {1,3,5,7}) and one uint8 exponent per 32.
# Values are q = rne(x / 2^e) in [-127, 127] with e = ceil(log2(amax / 127)). The MoE kernels scale by
# ldexp(dot, sa + ws - 256) assuming both operands are 2x E2M1; int8 activations are 1x, so the stored exponent is
# e + 128 (instead of e + 127) and the kernels are unchanged.
import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


@gluon.jit(do_not_specialize=("XM",))
def quantize_a8_kernel(X, Out, Scales, XM, K: gl.constexpr, OM: gl.constexpr, SM: gl.constexpr,
                       GROUPS: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 4, 8], [32, 1, 1], [gl.num_warps(), 1, 1], [2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(2, L)
    row = gl.program_id(1)
    g = gl.program_id(0) * GROUPS + gl.arange(0, GROUPS, gl.SliceLayout(1, WL))
    w = gl.arange(0, 4, gl.SliceLayout(0, WL))
    i = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, L)))
    valid = g < K // 32
    x = gl.load(X + row.to(gl.int64) * XM + (g[:, None] * 32 + w[None, :] * 8)[:, :, None] + i[None, None, :],
                mask=valid[:, None, None], other=0.0).to(gl.float32)
    amax = gl.max(gl.max(gl.abs(x), 2), 1)
    e = gl.where(amax > 0, gl.ceil(gl.log2(amax * (1.0 / 127.0))), -128.0)
    e = gl.minimum(gl.maximum(e, -128.0), 126.0)
    v = x * gl.exp2(-e)[:, None, None]
    v = gl.minimum(gl.maximum(v, -127.0), 127.0)
    q = (v + 12582912.0).to(gl.int32, bitcast=True) & 0xFF          # round half to even, two's complement byte
    shift = ((i // 2) * 8)[None, None, :]
    odd = (i % 2 == 1)[None, None, :]
    low = gl.sum(gl.where(odd, 0, q << shift), 2)
    high = gl.sum(gl.where(odd, q << shift, 0), 2)
    index = g[:, None] * 4 + w[None, :]
    gl.store(Out + row * OM + index, low, valid[:, None])
    gl.store(Out + row * OM + K // 8 + index, high, valid[:, None])
    gl.store(Scales + row * SM + g, (e + 128.0).to(gl.int32).to(gl.uint8), valid)


def quantize_rows_a8(x: torch.Tensor):
    m, k = x.shape
    words = torch.empty((m, k // 4), dtype=torch.int32, device=x.device)
    scales = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    groups = 16
    try:
        quantize_a8_kernel[(triton.cdiv(k // 32, groups), m)](x, words, scales, x.stride(0), k, words.stride(0),
                                                              scales.stride(0), groups, num_warps=2)
    except Exception as _e:
        print(f'[QUANT_DEBUG] {type(_e).__name__} x shape={tuple(x.shape)} stride={x.stride()} '
              f'dtype={x.dtype} contig={x.is_contiguous()} dev={x.device} m={m} k={k}', flush=True)
        raise
    return words, scales
