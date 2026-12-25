#!/usr/bin/env python3
"""[TSW7-CONV-BC] R91: conv1d_update BLOCK_N configurable (checklist #7 / NOTES:175).

causal_conv1d_triton.causal_conv1d_update (GDN verify conv) hardcodes BLOCK_N=256
(grid = batch x cdiv(dim, BLOCK_N); dim=2048 -> 8 CTA). This makes BLOCK_N a module
global _CONV_BC (env TSW7_CONV_BC, default 256) so the tiling can be A/B'd.

Microbench (b3_conv_bc_ab.py, GPU0, CUDA graph replay, batch=1 dim=2048 width=2):
output bitwise-identical for BLOCK_N in {256,128,64}; BC64/128 ~6-10% faster than
BC256 in the standalone kernel. b1_launch.sh sets TSW7_CONV_BC=64.

Idempotent. Marker: [TSW7-CONV-BC]. Backup: *.bak-convbc.
"""

import os
import py_compile
import shutil
import sys

TARGET = "/root/sglang-verified/python/sglang/kernels/ops/mamba/causal_conv1d_triton.py"

P1_OLD = ("import functools\nimport logging\n"
          "from typing import Callable, List, Optional, Union")
P1_NEW = ("import functools\nimport logging\nimport os\n"
          "from typing import Callable, List, Optional, Union")

P2_OLD = ("from sglang.kernels.spec import CapabilityRequirement, KernelBackend\n"
          "from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled")
P2_NEW = P2_OLD + """

# [TSW7-CONV-BC] conv1d_update BLOCK_N tiling (checklist #7 / NOTES:175 small-kernel
# fixes). Default 256 = current behavior; env TSW7_CONV_BC overrides. Microbench
# b3_conv_bc_ab.py A/Bs 256 vs 128 vs 64 (grid = batch x cdiv(dim, BLOCK_N)).
_CONV_BC = int(os.environ.get("TSW7_CONV_BC", "256"))"""

P3_OLD = ("        USE_PAD_SLOT=pad_slot_id is not None,\n"
          "        BLOCK_N=256,\n"
          "        SAVE_INTERMEDIATE=intermediate_conv_window is not None,")
P3_NEW = ("        USE_PAD_SLOT=pad_slot_id is not None,\n"
          "        BLOCK_N=_CONV_BC,\n"
          "        SAVE_INTERMEDIATE=intermediate_conv_window is not None,")


def main() -> int:
    if not os.path.exists(TARGET):
        print(f"[TSW7-CONV-BC] ERROR: {TARGET} not found", file=sys.stderr)
        return 1
    with open(TARGET) as f:
        src = f.read()
    if "[TSW7-CONV-BC]" in src:
        print("[TSW7-CONV-BC] already applied, skip")
        return 0
    for name, old, new in (("import", P1_OLD, P1_NEW),
                           ("global", P2_OLD, P2_NEW),
                           ("blockn", P3_OLD, P3_NEW)):
        if old not in src:
            print(f"[TSW7-CONV-BC] ERROR: {name} anchor not found (tree drifted?)",
                  file=sys.stderr)
            return 1
    bak = TARGET + ".bak-convbc"
    if not os.path.exists(bak):
        shutil.copy2(TARGET, bak)
    src = src.replace(P1_OLD, P1_NEW, 1)
    src = src.replace(P2_OLD, P2_NEW, 1)
    src = src.replace(P3_OLD, P3_NEW, 1)
    with open(TARGET, "w") as f:
        f.write(src)
    py_compile.compile(TARGET, doraise=True)
    print("[TSW7-CONV-BC] applied to", TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main())