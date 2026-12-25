import sys, json, torch, torch.nn.functional as F
sys.path.insert(0, "/workspace")
import b1_conv as B
from b1_loader import build_layer
from safetensors import safe_open

MP = "/root/qwen4-models/Qwen4-35B-A3B-Quark-MXFP4"
idx = json.load(open(MP + "/model.safetensors.index.json"))["weight_map"]
_c = {}
def load(n):
    f = idx[n]
    if f not in _c: _c[f] = safe_open(MP + "/" + f, framework="pt")
    return _c[f].get_tensor(n)

P = "model.language_model.layers.0.mlp"
E = 256; TOP_K = 8; H = 2048; I = 512
layer = build_layer(load, P, E, TOP_K)
print("build_layer E=256 OK; w13", tuple(layer.w13.shape), "w2", tuple(layer.w2.shape), "top_k", layer.top_k)

def dq(p, s): return B.dequant_mxfp4_to_bf16(p.contiguous(), s.contiguous()).cuda().float()

torch.manual_seed(0)
for M in [1, 16, 64]:
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.1
    router = load(f"{P}.gate.weight").cuda()
    logits = x.float() @ router.float().T
    tw, ids = torch.topk(logits, TOP_K, dim=-1); tw = torch.softmax(tw, dim=-1).float()
    out = layer.forward_with_routing(x, ids, tw)
    # BF16 full reference (dequantize selected experts on the fly)
    oref = torch.zeros(M, H, device="cuda")
    xf = x.float()
    for e in range(E):
        mask = (ids == e)
        if not mask.any(): continue
        tok_idx, slot_idx = mask.nonzero(as_tuple=True)
        w = tw[tok_idx, slot_idx]
        g = dq(load(f"{P}.experts.{e}.gate_proj.weight"), load(f"{P}.experts.{e}.gate_proj.weight_scale"))
        u = dq(load(f"{P}.experts.{e}.up_proj.weight"), load(f"{P}.experts.{e}.up_proj.weight_scale"))
        d = dq(load(f"{P}.experts.{e}.down_proj.weight"), load(f"{P}.experts.{e}.down_proj.weight_scale"))
        w13 = torch.cat([g, u], 0)
        gu = xf[tok_idx] @ w13.T
        a, b = gu[:, :I], gu[:, I:]
        act = F.silu(a) * b
        oref.index_add_(0, tok_idx, w.unsqueeze(1) * (act @ d.T))
    sgu = torch.cat([load(f"{P}.shared_expert.gate_proj.weight"), load(f"{P}.shared_expert.up_proj.weight")], 0).cuda().float()
    sd = load(f"{P}.shared_expert.down_proj.weight").cuda().float()
    gw = load(f"{P}.shared_expert_gate.weight")[0].cuda().float()
    gs = xf @ sgu.T; ga, gb = gs[:, :I], gs[:, I:]
    oref += torch.sigmoid(xf @ gw).unsqueeze(1) * ((F.silu(ga)*gb) @ sd.T)
    oref = oref.bfloat16()
    dd = (out.float() - oref.float())
    print(f"M={M:3d} E=256 build_layer vs BF16-full-ref: relerr={(dd.norm()/oref.float().norm()).item():.4f} cos={F.cosine_similarity(out.float().flatten(),oref.float().flatten(),dim=0).item():.5f} nan={torch.isnan(out).any().item()}")