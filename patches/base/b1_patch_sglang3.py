#!/usr/bin/env python
"""B1 stage3: add debug log to the B1 hook (gated by TSW7_MOE_DBG=1).
Logs topk_weights sum (routing normalization) + ids_max (shared-in-routing) + out_norm.
"""
F = "/root/sglang-verified/python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py"
src = open(F).read()
if "B1-DBG" in src:
    print("ALREADY STAGE3"); raise SystemExit(0)
old = """            _b1_out = layer._ts_moe_sh.forward_with_routing(x, topk_ids, topk_weights)
            return StandardCombineInput(hidden_states=_b1_out)"""
assert src.count(old) == 1, f"anchor count={src.count(old)}"
new = """            _b1_out = layer._ts_moe_sh.forward_with_routing(x, topk_ids, topk_weights)
            if _b1_os.environ.get("TSW7_MOE_DBG") == "1":
                _b1_ws = topk_weights.float().sum(-1)
                print(f"[B1-DBG] T={x.shape[0]} tw_sum mean={_b1_ws.mean().item():.4f} min={_b1_ws.min().item():.4f} max={_b1_ws.max().item():.4f} out_norm={_b1_out.float().norm().item():.2f} ids_max={int(topk_ids.max().item())} ids_min={int(topk_ids.min().item())}", flush=True)
            return StandardCombineInput(hidden_states=_b1_out)"""
src = src.replace(old, new, 1)
open(F, "w").write(src)
print("STAGE3 DEBUG PATCH OK")
assert "B1-DBG" in src