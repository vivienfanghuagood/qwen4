#!/usr/bin/env python
"""B1 patch stage 2: free sglang MoE weights (B1 replaces them) + hook handles ALL tokens.
Run on the already-patched quark_w4a4_mxfp4_moe.py. Idempotent.
"""
import sys
F = "/root/sglang-verified/python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py"
src = open(F).read()
if "_B1_FREE_SGLANG_MOE" in src:
    print("ALREADY STAGE2 — no change"); sys.exit(0)

# --- Edit A: hook handles ALL tokens (drop the <=16 gate) ---
A_old = 'if _B1_TS_MOE_SH and getattr(layer, "_ts_moe_sh", None) is not None and num_tokens <= 16:'
assert src.count(A_old) == 1, f"hook anchor count={src.count(A_old)}"
A_new = 'if _B1_TS_MOE_SH and getattr(layer, "_ts_moe_sh", None) is not None:  # _B1_FREE_SGLANG_MOE: all tokens'
src = src.replace(A_old, A_new, 1)

# --- Edit B: free sglang MoE weights after build_layer probe ---
B_old = '                print(f"[TS-B1] built _ts_moe_sh, probe gate_proj.weight shape={tuple(_b1_probe.shape)}", flush=True)\n'
assert src.count(B_old) == 1, f"free anchor count={src.count(B_old)}"
B_new = B_old + '''                # _B1_FREE_SGLANG_MOE: B1 (mxfp4_decode_sh) now serves ALL tokens (prefill+decode),
                # so free the sglang MoE weights to reclaim ~17-34GB (original + swizzled copies).
                for _a in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
                    if hasattr(layer, _a):
                        setattr(layer, _a, None)
                for _a in ("w13_triton_weight", "w2_triton_weight"):
                    if hasattr(self, _a):
                        setattr(self, _a, None)
                import torch as _b1_torch
                _b1_torch.cuda.empty_cache()
                print("[TS-B1] freed sglang MoE weights (original + swizzled), B1 serves all tokens", flush=True)
'''
src = src.replace(B_old, B_new, 1)

open(F, "w").write(src)
print("STAGE2 PATCH APPLIED OK")
for m in ["_B1_FREE_SGLANG_MOE", "freed sglang MoE weights"]:
    assert m in src, f"missing {m}"
print("markers present")