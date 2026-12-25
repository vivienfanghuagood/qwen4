#!/usr/bin/env python3
"""[TSW7-FC-W4] R90: DFlash2 fc W4A8 decode path.

fc is a plain nn.Linear (dflash.py project_target_hidden -> self.fc), so it
bypasses quant_method and never gets the B2b W4A8 attach; it runs as
memory-bound bf16 rocBLAS (~77us for [M,10240]x[2048,10240], 42MB weights
@ ~467GB/s). This lazily attaches a W4A8 (Q4_1, group=32) copy of the fc
weight on first call and routes the projection through the fused decode GEMM.

Microbench (b3_fc_w4_ab.py, GPU0, M=1/4/8): F.linear 76.8-76.9us -> w4a8
24.3-32.4us = 2.4-3.2x; cos 0.997 vs bf16 (same W4 drift class as the draft's
existing W4A8 gate_up/down).

E2E (R90, 3-run): win_ms 14.22-14.24 -> 14.08-14.12 (-0.14ms); tok/s median
155.2 -> 160.9; AL 2.265 (unchanged); numcmp bitwise == R89 (greedy spec
output is target-argmax-determined, draft-invariant); GSM8K50 43/50 (40-44
baseline band, accuracy neutral).

Idempotent. Marker: [TSW7-FC-W4]. Backup: *.bak-fcw4.
"""

import os
import py_compile
import shutil
import sys

TARGET = "/root/sglang-verified/python/sglang/srt/models/dflash.py"

# --- part 1: module-level flag before the DFlashDraftModel class ---
P1_OLD = "class DFlashDraftModel(nn.Module):"
P1_NEW = '''import os as _os_dflash

# [TSW7-FC-W4] DFlash2 fc is a plain nn.Linear (bypasses quant_method), so it
# never gets the W4A8 attach and runs as memory-bound bf16 rocBLAS (~77us for
# [M,10240]x[2048,10240]). This enables a lazy-attached W4A8 decode copy for
# the fc projection (microbench b3_fc_w4_ab.py 2026-12-25: 77us -> 24us = 3.2x,
# cos 0.997 vs bf16). Env-gated; default on.
_FCW4_ENABLED = _os_dflash.environ.get("TSW7_FC_W4", "1") == "1"

class DFlashDraftModel(nn.Module):'''

# --- part 2: _fc_w4_project method before project_target_hidden ---
P2_OLD = '''    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Project concatenated target-layer hidden states into draft hidden_size."""'''
P2_NEW = '''    def _fc_w4_project(self, x: torch.Tensor) -> torch.Tensor:
        # [TSW7-FC-W4] see module flag. Lazy-attaches a W4A8 copy of the fc
        # weight on first call (host-side, during warmup/capture) and routes
        # the projection through the fused decode GEMM. Falls back to the
        # plain nn.Linear on any failure or shape/dtype mismatch.
        if _FCW4_ENABLED:
            w = self.fc.weight
            c4 = getattr(w, "_tsw7_fc_w4", None)
            if c4 is None:
                try:
                    import ts_bf16  # shim
                    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
                        quantize4 as _fc_q4,
                        w4a8_decode as _fc_dec,
                    )
                    _pk, _sc = _fc_q4(w.detach().contiguous())
                    c4 = (_pk, _sc, _fc_dec)
                    w._tsw7_fc_w4 = c4
                except Exception:
                    c4 = False
                    w._tsw7_fc_w4 = False
            if c4:
                x2 = x if x.dim() == 2 else x.view(-1, x.shape[-1])
                if (x2.dtype == torch.bfloat16 and x2.is_cuda
                        and x2.shape[1] == w.shape[1]):
                    out = c4[2](x2.contiguous(), c4[0], c4[1])
                    if x.dim() != 2:
                        out = out.view(*x.shape[:-1], w.shape[0])
                    return out
        return self.fc(x)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Project concatenated target-layer hidden states into draft hidden_size."""'''

# --- part 3: route the else-branch call site through the W4 helper ---
P3_OLD = '''        else:
            projected = self.fc(target_hidden)
        return self.hidden_norm(projected)'''
P3_NEW = '''        else:
            projected = self._fc_w4_project(target_hidden)
        return self.hidden_norm(projected)'''


def main() -> int:
    if not os.path.exists(TARGET):
        print(f"[TSW7-FC-W4] ERROR: {TARGET} not found", file=sys.stderr)
        return 1
    with open(TARGET) as f:
        src = f.read()
    if "[TSW7-FC-W4]" in src:
        print("[TSW7-FC-W4] already applied, skip")
        return 0
    for name, old, new in (("flag", P1_OLD, P1_NEW),
                           ("method", P2_OLD, P2_NEW),
                           ("callsite", P3_OLD, P3_NEW)):
        if old not in src:
            print(f"[TSW7-FC-W4] ERROR: {name} anchor not found (tree drifted?)",
                  file=sys.stderr)
            return 1
    bak = TARGET + ".bak-fcw4"
    if not os.path.exists(bak):
        shutil.copy2(TARGET, bak)
    src = src.replace(P1_OLD, P1_NEW, 1)
    src = src.replace(P2_OLD, P2_NEW, 1)
    src = src.replace(P3_OLD, P3_NEW, 1)
    with open(TARGET, "w") as f:
        f.write(src)
    py_compile.compile(TARGET, doraise=True)
    print("[TSW7-FC-W4] applied to", TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main())