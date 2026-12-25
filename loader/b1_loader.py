# b1_loader.py — build MoESharedDecodeLayer from sglang checkpoint weights for one MoE layer.
# RECONSTRUCTED 2026-12-25 (original lost with RCC instance; logic recovered from
# the b1_mtest.py A/B harness which encodes the exact conversion contract).
#
# Weight contract (verified against Quark MXFP4 checkpoint, layer 0):
#   routed  experts.{e}.gate_proj.weight  uint8 [I, H/2]  e2m1x2 packed
#           experts.{e}.gate_proj.weight_scale uint8 [I, H/32] e8m0
#           -> w13 = cat(gate, up) dim0 [E, 2I, H/2], s13 likewise; kernel routed
#              path consumes MXFP4 raw (e8m0) directly.
#           experts.{e}.down_proj.weight uint8 [H, I/2] + scale -> w2/s2 raw.
#   shared  shared_expert.gate_proj.weight BF16 [I, H] (+ up, down)
#           -> quantize4 (w4a8, fp16 d|m per 32) -> repack_q4_mx (MX nibble order).
#   gate_w  shared_expert_gate.weight [1, H] bf16 -> row 0.
#   router  gate.weight [E, H] bf16.
import sys

sys.path.insert(0, "/workspace")
import torch

from b1_layer import MoESharedDecodeLayer


def _q4r(t):
    from b1_conv import quantize4, repack_q4_mx

    q, sc = quantize4(t.contiguous())
    return repack_q4_mx(q, sc)


def build_layer(load_fn, prefix, num_experts, top_k):
    w13, s13, w2, s2 = [], [], [], []
    for i in range(num_experts):
        p = f"{prefix}.experts.{i}"
        w13.append(torch.cat([load_fn(f"{p}.gate_proj.weight"),
                              load_fn(f"{p}.up_proj.weight")], 0))
        s13.append(torch.cat([load_fn(f"{p}.gate_proj.weight_scale"),
                              load_fn(f"{p}.up_proj.weight_scale")], 0))
        w2.append(load_fn(f"{p}.down_proj.weight"))
        s2.append(load_fn(f"{p}.down_proj.weight_scale"))
    w13 = torch.stack(w13)
    s13 = torch.stack(s13)
    w2 = torch.stack(w2)
    s2 = torch.stack(s2)

    sgu_b = torch.cat([load_fn(f"{prefix}.shared_expert.gate_proj.weight"),
                       load_fn(f"{prefix}.shared_expert.up_proj.weight")], 0)
    sd_b = load_fn(f"{prefix}.shared_expert.down_proj.weight")
    sgu_q, sgu_sc = _q4r(sgu_b)
    sd_q, sd_sc = _q4r(sd_b)

    gw = load_fn(f"{prefix}.shared_expert_gate.weight")[0]
    router = load_fn(f"{prefix}.gate.weight")

    return MoESharedDecodeLayer(w13, s13, w2, s2, sgu_q, sgu_sc, sd_q, sd_sc,
                                gw, router, top_k)