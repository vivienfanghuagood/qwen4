#!/usr/bin/env python
"""B1 sglang integration patcher for quark_w4a4_mxfp4_moe.py.
Applies 3 edits programmatically with assertions. Idempotent (skips if already patched).
Run: /opt/venv/bin/python /workspace/b1_patch_sglang.py
"""
import sys

F = "/root/sglang-verified/python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py"
src = open(F).read()

if "_B1_TS_MOE_SH" in src:
    print("ALREADY PATCHED — no change")
    sys.exit(0)

# ---- Edit 1: integration imports (after aiter import) ----
A1 = "from sglang.srt.utils.aiter import use_aiter\n"
assert src.count(A1) == 1, f"anchor1 count={src.count(A1)}"
IMPORTS = A1 + '''
# ===== TS B1: tokenspeed mxfp4_decode_sh MoE integration =====
import os as _b1_os
_B1_TS_MOE_SH = _b1_os.environ.get("TSW7_MOE_SH") == "1"
if _B1_TS_MOE_SH:
    import sys as _b1_sys
    if "/workspace" not in _b1_sys.path:
        _b1_sys.path.insert(0, "/workspace")
    import json as _b1_json
    from safetensors import safe_open as _b1_safe_open
    import b1_conv as _b1_conv  # shim(tokenspeed_triton->triton + barrier) + conversion fns
    from b1_loader import build_layer as _b1_build_layer
    _B1_MP = "/root/qwen4-models/Qwen4-35B-A3B-Quark-MXFP4"
    _B1_IDX = _b1_json.load(open(_B1_MP + "/model.safetensors.index.json"))["weight_map"]
    _B1_SF = {}
    def _b1_load(name):
        f = _B1_IDX[name]
        if f not in _B1_SF:
            _B1_SF[f] = _b1_safe_open(_B1_MP + "/" + f, framework="pt")
        return _B1_SF[f].get_tensor(name)
# ===== end TS B1 =====
'''
src = src.replace(A1, IMPORTS, 1)

# ---- Edit 2: hook in _apply_triton_w4a16 (before expert-major routing comment) ----
A2 = "        # Expert-major routing for triton_kernels: row i of the grouped GEMM is flat\n"
assert src.count(A2) == 1, f"anchor2 count={src.count(A2)}"
HOOK = '''        # ===== TS B1 hook: dense decode MoE via mxfp4_decode_sh =====
        if _B1_TS_MOE_SH and getattr(layer, "_ts_moe_sh", None) is not None and num_tokens <= 16:
            _b1_out = layer._ts_moe_sh.forward_with_routing(x, topk_ids, topk_weights)
            return StandardCombineInput(hidden_states=_b1_out)
        # ===== end TS B1 hook =====
''' + A2
src = src.replace(A2, HOOK, 1)

# ---- Edit 3: build_layer in process_weights_after_loading triton branch ----
A3 = """        if _use_triton_w4a16:
            self._process_weights_triton_w4a16(layer)
            return
"""
assert src.count(A3) == 1, f"anchor3 count={src.count(A3)}"
BUILD = """        if _use_triton_w4a16:
            self._process_weights_triton_w4a16(layer)
            # ===== TS B1: build moe_shared_decode layer from raw checkpoint weights =====
            if _B1_TS_MOE_SH and getattr(layer, "_ts_moe_sh", None) is None:
                _b1_ln = getattr(layer, "layer_name", "") or ""
                _b1_lid = getattr(layer, "layer_id", -1)
                if "layers" in _b1_ln and _b1_ln.endswith("mlp"):
                    _b1_pref = _b1_ln
                else:
                    _b1_pref = f"model.language_model.layers.{_b1_lid}.mlp"
                print(f"[TS-B1] layer_id={_b1_lid} layer_name={_b1_ln!r} -> prefix={_b1_pref!r}", flush=True)
                layer._ts_moe_sh = _b1_build_layer(_b1_load, _b1_pref, layer.num_experts, layer.top_k)
                # sanity: verify one routed weight is loadable
                _b1_probe = _b1_load(f"{_b1_pref}.experts.0.gate_proj.weight")
                print(f"[TS-B1] built _ts_moe_sh, probe gate_proj.weight shape={tuple(_b1_probe.shape)}", flush=True)
            # ===== end TS B1 =====
            return
"""
src = src.replace(A3, BUILD, 1)

open(F, "w").write(src)
print("PATCH APPLIED OK")
# verify markers
for m in ["_B1_TS_MOE_SH", "TS B1 hook", "built _ts_moe_sh"]:
    assert m in src, f"missing {m}"
print("markers present:", [m for m in ["_B1_TS_MOE_SH","TS B1 hook","built _ts_moe_sh"]])