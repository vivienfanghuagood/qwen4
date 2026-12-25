"""Microbench: fused triton fp4 round-trip vs eager fake_quant_compressed_kv on gfx1100.

The [B3-blockx2] cluster = fake_quant_compressed_kv (K and V) in
qwen4_exp._kv_fp4_round_trip, which on gfx1100 falls back to the eager torch
path (~25 kernels/call x2 x10 QSA layers = ~500 kernels/win) because the fused
triton kernel rope_tail_fake_quant_fp4 is gated to CUDA(>=8.9)/gfx95.

fp4_quant_blocks COMPRESSED_KV path is math-identical to the eager
fake_quant_compressed_kv (fp8e4nv cast == to(float8_e4m3fn), libdevice.rint ==
round-half-even torch.round, where-sign == torch.sign) and uses only standard
triton ops (no gfx95 MX instructions). This bench checks:
  1. the fused kernel COMPILES + RUNS on gfx1100,
  2. it matches the eager path numerically (exact / max-err),
  3. timing win.
"""
import torch
import triton

from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
    rope_tail_fake_quant_fp4,
)

torch.manual_seed(0)
DEV = "cuda"


def main():
    for rows, heads, d in [(4, 8, 128), (1, 8, 128), (8, 8, 128), (4, 32, 128)]:
        x = torch.randn(rows, heads, d, device=DEV, dtype=torch.bfloat16) * 2.0
        eager = fake_quant_compressed_kv(x)
        try:
            fused = rope_tail_fake_quant_fp4(x, None, 0, compressed_kv=True)
        except Exception as e:  # compile/run failure on gfx1100
            print(f"rows={rows} heads={heads} d={d}: FUSED FAILED: {type(e).__name__}: {str(e)[:120]}")
            continue
        exact = torch.equal(eager, fused)
        maxerr = (eager.float() - fused.float()).abs().max().item()
        n_diff = (eager != fused).sum().item()
        t_eager = triton.testing.do_bench(lambda: fake_quant_compressed_kv(x), warmup=25, rep=100)
        t_fused = triton.testing.do_bench(lambda: rope_tail_fake_quant_fp4(x, None, 0, compressed_kv=True), warmup=25, rep=100)
        print(
            f"rows={rows} heads={heads} d={d}: exact={exact} maxerr={maxerr:.3e} ndiff={n_diff} | "
            f"eager {t_eager*1000:7.1f}us  fused {t_fused*1000:7.1f}us  speedup {t_eager/t_fused:5.2f}x"
        )


if __name__ == "__main__":
    main()