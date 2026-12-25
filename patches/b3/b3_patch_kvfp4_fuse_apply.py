#!/usr/bin/env python3
"""[B3-kvfp4fuse] Enable the fused triton fp4 round-trip for compressed-KV fake
quant on gfx1100 (RDNA3).

The [block×2] cluster in every QSA verify window = fake_quant_compressed_kv
applied to K and V in qwen4_exp._kv_fp4_round_trip (~25 eager kernels/call x2
x10 layers = ~500 kernels/win, ~1.9ms/win). On gfx1100 it falls back to the
eager torch path because _fused_kv_fp4_supported is gated to CUDA(>=8.9)/gfx95.

The fused kernel rope_tail_fake_quant_fp4(compressed_kv=True) is math-identical
to the eager fake_quant_compressed_kv (fp4_quant_blocks COMPRESSED_KV path:
fp8e4nv cast == to(float8_e4m3fn), libdevice.rint == round-half-even torch.round,
where-sign == torch.sign) and uses only standard triton ops -- no gfx95 MX
instruction. Microbench b3_kvfp4_fuse_bench.py on gfx1100: bit-identical
(exact=True, maxerr=0) across shapes, 13.7-14.3x faster (~120us -> ~8.5us/call).

Env-gated (TSW7_KVFP4_FUSE, default ON) so it can be A/B'd / rolled back.
Idempotent. Marker: [B3-kvfp4fuse]. Backup: *.bak-kvfp4.
"""

import os
import py_compile
import shutil
import sys

TREE = "/root/sglang-verified/python/sglang/srt"
MODEL = os.path.join(TREE, "models/qwen4_exp.py")

OLD_IMPORT = "from functools import partial\n"
NEW_IMPORT = "from functools import lru_cache, partial\n"

OLD_GATE = '''def _fused_kv_fp4_supported(x: torch.Tensor, head_dim: int) -> bool:
    if not x.is_cuda or head_dim & (head_dim - 1) or head_dim % 16:
        return False
    if _is_cuda:
        return torch.cuda.get_device_capability(x.device) >= (8, 9)
    return is_gfx95_supported()
'''

NEW_GATE = '''# [B3-kvfp4fuse] gfx1100 (RDNA3) runs the fused triton fp4 round-trip instead of
# the ~25-kernel eager fake_quant_compressed_kv fallback (the [block×2] cluster,
# ~500 kernels/win, ~1.9ms/win). The kernel is portable triton -- the fp8e4nv
# scale cast is software-emulated, there is no gfx95 MX instruction -- and is
# bit-identical to the eager path (b3_kvfp4_fuse_bench.py: exact=True, 14x).
_TSW7_KVFP4_FUSE = os.environ.get("TSW7_KVFP4_FUSE", "1") == "1"


@lru_cache(maxsize=1)
def _is_gfx1100() -> bool:
    try:
        return torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx110")
    except Exception:
        return False


def _fused_kv_fp4_supported(x: torch.Tensor, head_dim: int) -> bool:
    if not x.is_cuda or head_dim & (head_dim - 1) or head_dim % 16:
        return False
    if _is_cuda:
        return torch.cuda.get_device_capability(x.device) >= (8, 9)
    if is_gfx95_supported():
        return True
    # [B3-kvfp4fuse]
    return _TSW7_KVFP4_FUSE and _is_gfx1100()
'''


def main() -> int:
    with open(MODEL, encoding="utf-8") as f:
        src = f.read()
    if "[B3-kvfp4fuse]" in src:
        print("qwen4_exp.py already patched (idempotent skip)")
    else:
        if src.count(OLD_IMPORT) != 1:
            print(f"FATAL: OLD_IMPORT matched {src.count(OLD_IMPORT)} times")
            return 1
        if src.count(OLD_GATE) != 1:
            print(f"FATAL: OLD_GATE matched {src.count(OLD_GATE)} times")
            return 1
        shutil.copyfile(MODEL, MODEL + ".bak-kvfp4")
        src = src.replace(OLD_IMPORT, NEW_IMPORT).replace(OLD_GATE, NEW_GATE)
        with open(MODEL, "w", encoding="utf-8") as f:
            f.write(src)
        print("patched qwen4_exp.py (backup .bak-kvfp4)")

    py_compile.compile(MODEL, doraise=True)
    print("py_compile OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())