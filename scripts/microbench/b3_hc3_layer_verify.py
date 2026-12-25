#!/usr/bin/env python3
"""b3_hc3_layer_verify.py — layer-level validation of the hc3 integration
(b3_patch_hc3_integration_apply.py), per perf-gap-round step 3.

Real Quark HC weights (layers 0-2 attn+mlp + layer 3 attn as Pair-2 target).
Drives the ACTUAL patched mixin methods (_attn_mix/_attn_combine/_ffn_mix/
_ffn_combine/_hc3_zero_mix) through a simulated 3-layer stack, with the module
global qwen4_exp._TS_HC3 toggled False/True to compare:
  original chain (hc_combine_norm + down Cijk + hc_mix W8)  vs
  hc3 chain (zero-mix + Pair-1 hc3 + Pair-2 hc3).
Checks: per-step residual + attn-input divergence (multi-step accumulation),
inject-logit scale correctness, and CUDA-graph replay x3 bitwise stability
(parity/buffer-residue detection for hc3 dp=True).

Usage: /opt/venv/bin/python b3_hc3_layer_verify.py
"""
import json
import os
import sys

os.environ["TSW7_HC3"] = "1"            # hc3_fused env gate (call-time read)
os.environ["TSW7_HC_MIX_W8"] = "1"      # mirror the server's active mix path
os.environ.setdefault("TRITON_CACHE_DIR", "/root/.triton/cache-tsw7-cw")
sys.path.insert(0, "/workspace/tokenspeed-src")

import torch
from safetensors import safe_open

DEV = "cuda:0"
CKPT = "/root/qwen4-models/Qwen4-35B-A3B-Quark-MXFP4"
WQ = 32  # quantize group

def load_w(key):
    wmap = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
    with safe_open(f"{CKPT}/{wmap[key]}", framework="pt") as st:
        return st.get_tensor(key).to(DEV)

from sglang.srt.layers.hyperconnection import HyperConnectionConfig, GatedResidual
import sglang.srt.models.qwen4_exp as qe
from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin, _HCNorms

HC, HS, LR, EPS = 4, 2048, 256, 1e-6
cfg = HyperConnectionConfig(
    hc_count=HC, hidden_size=HS, params_dtype=torch.bfloat16,
    hc_lowrank=LR, rms_norm_eps=EPS, hc_per_branch_norm=True,
)

def build(layer, which):
    gr = GatedResidual(cfg, use_mix=True, use_combine=True).to(DEV)
    base = f"model.language_model.layers.{layer}.{which}_hyper_connection."
    gr.input_mix_weight_down.weight.data = load_w(base + "input_mix_weight_down.weight")
    gr.input_mix_weight_up.weight.data = load_w(base + "input_mix_weight_up.weight")
    gr.block_inject_weight.weight.data = load_w(base + "block_inject_weight.weight")
    gr.hc_norm.weight.data = load_w(base + "hc_norm.weight")
    return gr

attn = [build(i, "attn") for i in range(3)]
mlp = [build(i, "mlp") for i in range(3)]
for gr in attn + mlp:
    assert gr._hc3_attach_w8() is not None, "hc3 W8 attach failed"
print("weights loaded + W8 attached", flush=True)


class FakeLayer(Qwen4ExpLayerExtensionMixin):
    pass


def make_layers():
    layers = []
    for i in range(3):
        L = FakeLayer()
        L.ple = None
        L._hc_norms = None
        L.attn_hyper_connection = attn[i]
        L.mlp_hyper_connection = mlp[i]
        L.hidden_size = HS
        L._hc3_pending = None
        L._hc3_zero_cache = {}
        if i < 2:  # layer 2 keeps the unfused ffn_combine (real last-layer case)
            object.__setattr__(L, "_hc3_next_gr", attn[i + 1])
        layers.append(L)
    return layers


def run_stack(layers, res, bo_a, bo_m, collect):
    """One 3-layer forward through the real mixin methods. Returns final res."""
    prepared_norm, hc3_relay = None, None
    for i, L in enumerate(layers):
        next_norm = (
            layers[i + 1].attn_hyper_connection.hc_norm if i + 1 < len(layers) else None
        )
        L._hc_norms = _HCNorms(prepared_norm, next_norm)
        L._hc_norms.hc3_relay = hc3_relay
        mixed_a, res_state = L._attn_mix(res)
        collect.setdefault(f"L{i}.mixed_a", []).append(mixed_a)
        res2 = L._attn_combine(bo_a[i], res_state)
        collect.setdefault(f"L{i}.comb", []).append(res2)
        mixed_f, res_state2 = L._ffn_mix(res2)
        collect.setdefault(f"L{i}.mixed_f", []).append(mixed_f)
        res = L._ffn_combine(bo_m[i], res_state2)
        prepared_norm = L._hc_norms.output
        hc3_relay = L._hc_norms.hc3_relay
        L._hc_norms = None
    collect.setdefault("res", []).append(res)
    return res


def gemma_norm_ref(x, w):
    xf = x.float().reshape(*x.shape[:-1], HC, HS)
    var = xf.pow(2).mean(-1, keepdim=True)
    xn = xf * torch.rsqrt(var + EPS)
    return (xn * (1.0 + w.float().reshape(HC, HS))).reshape(x.shape).to(x.dtype)


def main():
    torch.manual_seed(0)
    fails = []

    # ---- 1. inject-logit scale check (zero-mix output vs fp32 reference) ----
    res = torch.randn(4, HC * HS, dtype=torch.bfloat16, device=DEV)
    layers = make_layers()
    qe._TS_HC3 = True
    mixed_a, res_state = layers[0]._attn_mix(res)
    inject0 = res_state[2]
    w_inj = attn[0].block_inject_weight.weight / HC
    ref = gemma_norm_ref(res, attn[0].hc_norm.weight) @ w_inj.t()
    rel = ((inject0.float() - ref.float()).abs() / ref.float().abs().clamp_min(1e-3)).max()
    print(f"[1] inject0 vs fp32 ref: max rel {rel.item():.2e}", flush=True)
    if rel > 0.15:
        fails.append(f"inject scale wrong (rel {rel:.2e})")

    # ---- 2. multi-step original vs hc3 divergence ----
    for sig_r, sig_b, tag in [(1.0, 0.5, "norm"), (2.0, 2.0, "big")]:
        qe._TS_HC3 = False
        res_o = torch.randn(4, HC * HS, dtype=torch.bfloat16, device=DEV) * sig_r
        bo_a = [torch.randn(4, HS, dtype=torch.bfloat16, device=DEV) * sig_b for _ in range(3)]
        bo_m = [torch.randn(4, HS, dtype=torch.bfloat16, device=DEV) * sig_b for _ in range(3)]
        col_o = {}
        r = res_o
        for _ in range(6):  # 6 steps, residual feeds itself
            r = run_stack(make_layers(), r, bo_a, bo_m, col_o)
        qe._TS_HC3 = True
        col_h = {}
        r2 = res_o.clone()
        for _ in range(6):
            r2 = run_stack(make_layers(), r2, bo_a, bo_m, col_h)
        print(f"[2/{tag}] after 6 steps:", flush=True)
        for k in ["L0.mixed_a", "L1.mixed_a", "L2.mixed_a", "L0.comb", "L2.mixed_f", "res"]:
            a, b = col_o[k][-1].float(), col_h[k][-1].float()
            d = (a - b).abs()
            rel = (d.max() / a.abs().max().clamp_min(1e-6)).item()
            print(f"    {k:12s} max|d| {d.max().item():.4e}  rel {rel:.2e}", flush=True)
            if rel > 0.10:
                fails.append(f"{tag}/{k} rel {rel:.2e} > 0.10")

    # ---- 3. CUDA-graph replay x3 bitwise stability (hc3 chain) ----
    qe._TS_HC3 = True
    layers = make_layers()
    res_g = torch.randn(4, HC * HS, dtype=torch.bfloat16, device=DEV)
    bo_a = [torch.randn(4, HS, dtype=torch.bfloat16, device=DEV) for _ in range(3)]
    bo_m = [torch.randn(4, HS, dtype=torch.bfloat16, device=DEV) for _ in range(3)]
    col_e = {}
    run_stack(layers, res_g, bo_a, bo_m, col_e)  # warmup (allocs zero-cache)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run_stack(layers, res_g, bo_a, bo_m, {})
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    col_cap = {}
    with torch.cuda.graph(g):
        run_stack(layers, res_g, bo_a, bo_m, col_cap)
    outs = []
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        outs.append(col_cap["res"][-1].clone())
    same = all(torch.equal(outs[0], o) for o in outs[1:])
    eager_same = torch.equal(col_e["res"][-1], outs[0])
    d = (col_e["res"][-1].float() - outs[0].float()).abs().max().item()
    print(f"[3] graph replay bitwise-stable: {same}; graph==eager: {eager_same} (max|d| {d:.2e})", flush=True)
    if not same:
        fails.append("graph replay NOT bitwise stable (parity/buffer residue?)")
    if d > 1e-2:
        fails.append(f"graph vs eager res diverge {d:.2e}")

    print("FAILS:", fails if fails else "none", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()