#!/usr/bin/env python
"""B1 fix (owner option b): tokenspeed moe_shared_decode folds the shared expert
+ sigmoid(shared_expert_gate(x)) gate into the routed MoE launch. When a layer's
FusedMoE carries a B1 layer (_ts_moe_sh), its kernel output is already
routed + gated-shared, so Qwen2MoeSparseMoeBlock must SKIP its separate
_forward_shared_experts / shared_expert_gate for that layer (else the shared
expert is double-counted -> root cause of the 61% top1 numcmp deviation).
"""
F = "/root/sglang-verified/python/sglang/srt/models/qwen2_moe.py"
src = open(F).read()
MARK = "B1 (TSW7_MOE_SH) fix: tokenspeed moe_shared_decode folds"
if MARK in src:
    print("ALREADY"); raise SystemExit(0)
anchor = """        shared_output = None
        if self.shared_expert is not None:
            shared_output = self.shared_expert(hidden_states)"""
assert src.count(anchor) == 1, f"anchor count={src.count(anchor)}"
new = """        shared_output = None
        # B1 (TSW7_MOE_SH) fix: tokenspeed moe_shared_decode folds the shared
        # expert + sigmoid(shared_expert_gate(x)) gate into the routed MoE launch.
        # A B1-built layer's FusedMoE carries _ts_moe_sh; its kernel output is
        # already routed + gated-shared, so skip the separate shared GEMV + gate
        # here (otherwise shared is double-counted -> 61% top1 deviation).
        if getattr(self.experts, "_ts_moe_sh", None) is not None:
            return None
        if self.shared_expert is not None:
            shared_output = self.shared_expert(hidden_states)"""
src = src.replace(anchor, new, 1)
open(F, "w").write(src)
print("QWEN2_MOE B1 SKIP-SHARED PATCH OK")
assert MARK in src