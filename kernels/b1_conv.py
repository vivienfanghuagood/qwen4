# b1_conv.py — conversion fns for B1 MoE integration.
# RECONSTRUCTED 2026-12-25 (original lost with RCC instance; logic recovered from
# b1_mtest.py A/B harness + MEMORY records). Original also carried a
# tokenspeed_triton->triton shim; that shim is no longer needed because the
# vendor package `tokenspeed-triton` installs directly from PyPI.
import torch

from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4
from tokenspeed_kernel_amd.ops.gfx120x.moe.mxfp4_decode_sh import repack_q4_mx
from tokenspeed_kernel_amd.ops.gfx120x.moe.quantize_a8 import quantize_rows_a8

# E2M1 value table indexed by 4-bit code (lo nibble first in each byte).
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant_mxfp4_to_bf16(packed, sc):
    """sglang/Quark MXFP4 -> BF16 (reference path for A/B tests).

    packed uint8 [N, K/2]: e2m1x2, lo nibble = element 2j, hi nibble = element 2j+1.
    sc uint8 [N, K/32]: e8m0 exponent per 32-element block, value = 2^(e-127).
    """
    n, kb = packed.shape
    lo = (packed & 0xF).to(torch.long)
    hi = (packed >> 4).to(torch.long)
    codes = torch.stack([lo, hi], dim=-1).reshape(n, kb * 2)
    vals = _E2M1.to(packed.device)[codes]
    scale = torch.pow(2.0, sc.to(torch.float32) - 127.0)
    scale = scale.repeat_interleave(32, dim=1)[:, : kb * 2]
    return (vals * scale).to(torch.bfloat16)