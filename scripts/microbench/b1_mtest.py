import sys, json, torch, torch.nn.functional as F
sys.path.insert(0, "/workspace")
import b1_conv as B
from b1_layer import MoESharedDecodeLayer
from safetensors import safe_open

MP = "/root/qwen4-models/Qwen4-35B-A3B-Quark-MXFP4"
idx = json.load(open(MP + "/model.safetensors.index.json"))["weight_map"]
_c = {}
def load(n):
    f = idx[n]
    if f not in _c: _c[f] = safe_open(MP + "/" + f, framework="pt")
    return _c[f].get_tensor(n)

P = "model.language_model.layers.0.mlp"
E = 8; TOP_K = 8; H = 2048; I = 512
def q4r(t):
    q, sc = B.quantize4(t.contiguous()); return B.repack_q4_mx(q, sc)
def dq(p, s): return B.dequant_mxfp4_to_bf16(p.contiguous(), s.contiguous()).cuda()

w13=[];s13=[];w2=[];s2=[];w13b=[];w2b=[]
for i in range(E):
    w13.append(torch.cat([load(f"{P}.experts.{i}.gate_proj.weight"), load(f"{P}.experts.{i}.up_proj.weight")], 0))
    s13.append(torch.cat([load(f"{P}.experts.{i}.gate_proj.weight_scale"), load(f"{P}.experts.{i}.up_proj.weight_scale")], 0))
    w2.append(load(f"{P}.experts.{i}.down_proj.weight")); s2.append(load(f"{P}.experts.{i}.down_proj.weight_scale"))
    w13b.append(torch.cat([dq(load(f"{P}.experts.{i}.gate_proj.weight"), load(f"{P}.experts.{i}.gate_proj.weight_scale")),
                           dq(load(f"{P}.experts.{i}.up_proj.weight"), load(f"{P}.experts.{i}.up_proj.weight_scale"))], 0).float())
    w2b.append(dq(load(f"{P}.experts.{i}.down_proj.weight"), load(f"{P}.experts.{i}.down_proj.weight_scale")).float())
w13=torch.stack(w13);s13=torch.stack(s13);w2=torch.stack(w2);s2=torch.stack(s2)
w13b=torch.stack(w13b);w2b=torch.stack(w2b)
sgu_b = torch.cat([load(f"{P}.shared_expert.gate_proj.weight"), load(f"{P}.shared_expert.up_proj.weight")], 0).cuda()
sd_b = load(f"{P}.shared_expert.down_proj.weight").cuda()
sgu_q, sgu_sc = q4r(sgu_b); sd_q, sd_sc = q4r(sd_b)
gw = load(f"{P}.shared_expert_gate.weight")[0]
router = load(f"{P}.gate.weight")[:E]
layer = MoESharedDecodeLayer(w13, s13, w2, s2, sgu_q, sgu_sc, sd_q, sd_sc, gw, router, TOP_K)

def ref(xf, ids, tw):
    oref = torch.zeros(xf.shape[0], H, device="cuda")
    for t in range(xf.shape[0]):
        acc = torch.zeros(H, device="cuda")
        for k in range(TOP_K):
            e = ids[t, k].item(); w = tw[t, k].item()
            gu = xf[t] @ w13b[e].T; a, b = gu[:I], gu[I:]
            acc += w * ((F.silu(a) * b) @ w2b[e].T)
        oref[t] = acc
    gs = xf @ sgu_b.float().T; ga, gb = gs[:, :I], gs[:, I:]
    oref += torch.sigmoid(xf @ gw.cuda().float()).unsqueeze(1) * ((F.silu(ga) * gb) @ sd_b.float().T)
    return oref.bfloat16()

torch.manual_seed(0)
for T in [1, 8, 32, 64, 128]:
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.1
    logits = x.float() @ router.cuda().float().T
    tw, ids = torch.topk(logits, TOP_K, dim=-1); tw = torch.softmax(tw, dim=-1).float()
    out = layer.forward_with_routing(x, ids, tw)
    r = ref(x.float(), ids, tw)
    dd = (out.float() - r.float())
    print(f"M={T:4d}  relerr={dd.norm()/r.float().norm():.4f}  cos={F.cosine_similarity(out.float().flatten(), r.float().flatten(), dim=0):.5f}")