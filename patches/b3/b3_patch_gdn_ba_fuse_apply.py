#!/usr/bin/env python3
"""b3_patch_gdn_ba_fuse_apply.py — wire the GDN in_proj_ba W4A8 fusion hook into
qwen4_exp.py load_weights, behind TSW7_GDN_BA_FUSE=1.

Why a source hook (not the .pth boot module): a .pth that imports sglang at
interpreter startup measured >60s (vs 18s for a post-startup import) — too slow /
risky for server boot. Instead we import b3_patch_gdn_ba_fuse inside load_weights,
which runs AFTER the Qwen3_5GatedDeltaNet classes are imported and weights are
loaded, but BEFORE cuda-graph capture. Importing the patch module auto-installs the
monkeypatch (module-level `if _ON: install_gdn_ba_fuse()`):
  - finalize_fused_in_proj wrapper -> builds the fused W4A8 weight
    quantize4(cat(in_proj_qkvz.weight, in_proj_ba.weight)) -> (12352,1024).
  - _forward_input_proj wrapper -> on the bf16 non-tuple decode/verify path runs a
    single w4a8_decode + splits [:, :12288] / [:, 12288:], eliminating the
    in_proj_ba N=64 rocblas fall-through (cijk 35.9% largest gap; w4a8 needs N>=640).
Inert unless TSW7_GDN_BA_FUSE=1, so applying this patch does not change the
baseline server. Registered in restore_instance.sh for rebuild persistence.

!! NOT E2E-VALIDATED. The fusion W4-quantizes GDN beta/alpha (rel~6.8%, W4 class).
beta/alpha drive the GDN delta recurrence and may be more sensitive than the
already-W4 q/k/v/z. Before trusting: greedy probe + numcmp top1>=95% / KL<=0.12 +
GSM8K50. Microbench basis: b3_gdn_ba_fuse_ab.py (-46%/GDN layer) + rel 6.84e-2.

Idempotent (marker check). Usage: python3 b3_patch_gdn_ba_fuse_apply.py [tree]
"""
import sys

MARK = "[B3-gdnba]"

OLD = '''        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()'''

NEW = '''        # [B3-gdnba] gated W4A8 in_proj_ba->in_proj_qkvz fusion. Imported inside
        # load_weights: GDN classes already imported + weights loaded, BEFORE graph
        # capture. Importing the patch auto-installs the monkeypatch on
        # Qwen3_5GatedDeltaNet (finalize_fused_in_proj builds the fused W4A8 weight;
        # _forward_input_proj runs one w4a8_decode + split). Inert unless
        # TSW7_GDN_BA_FUSE=1. NOT E2E-validated (W4 beta/alpha, rel~6.8%): require
        # greedy+numcmp+GSM8K50 before trusting.
        import os as _os_gnb
        if _os_gnb.environ.get("TSW7_GDN_BA_FUSE") == "1":
            import sys as _sys_gnb
            if "/workspace/qwen4-flydsl" not in _sys_gnb.path:
                _sys_gnb.path.insert(0, "/workspace/qwen4-flydsl")
            try:
                import b3_patch_gdn_ba_fuse  # noqa: F401  (auto-installs gated)
            except Exception:
                pass
        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()'''


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
    p = f"{tree}/python/sglang/srt/models/qwen4_exp.py"
    s = open(p).read()
    if MARK in s:
        print("already applied (marker present)")
        return
    assert OLD in s, "load_weights finalize_fused_in_proj loop anchor missing"
    assert s.count(OLD) == 1, "anchor not unique"
    s = s.replace(OLD, NEW, 1)
    open(p, "w").write(s)
    print("B3-GDNBA fusion hook APPLIED OK (gated import at load_weights)")


if __name__ == "__main__":
    main()