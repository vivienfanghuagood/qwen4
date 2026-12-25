"""R103 DCONF microbench: B1 MoE tmask skip — correctness, graph replay
(fixed-address buffer), and timing at verify shapes (skill step 3).

Real layer-0 weights (E=8 subset for load speed; kernel time is route-bound,
not E-bound). Verifies:
  1. masked rows -> zero output; unmasked rows bit-identical to tmask=None
  2. a captured graph reads the fixed-address mask buffer at every replay
  3. timing: full vs truncated mask at t=4 (width-4 verify) and t=8 (width-8)
"""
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

w13=[];s13=[];w2=[];s2=[]
for i in range(E):
    w13.append(torch.cat([load(f"{P}.experts.{i}.gate_proj.weight"), load(f"{P}.experts.{i}.up_proj.weight")], 0))
    s13.append(torch.cat([load(f"{P}.experts.{i}.gate_proj.weight_scale"), load(f"{P}.experts.{i}.up_proj.weight_scale")], 0))
    w2.append(load(f"{P}.experts.{i}.down_proj.weight")); s2.append(load(f"{P}.experts.{i}.down_proj.weight_scale"))
w13=torch.stack(w13);s13=torch.stack(s13);w2=torch.stack(w2);s2=torch.stack(s2)
sgu_b = torch.cat([load(f"{P}.shared_expert.gate_proj.weight"), load(f"{P}.shared_expert.up_proj.weight")], 0).cuda()
sd_b = load(f"{P}.shared_expert.down_proj.weight").cuda()
sgu_q, sgu_sc = q4r(sgu_b); sd_q, sd_sc = q4r(sd_b)
gw = load(f"{P}.shared_expert_gate.weight")[0]
router = load(f"{P}.gate.weight")[:E]
layer = MoESharedDecodeLayer(w13, s13, w2, s2, sgu_q, sgu_sc, sd_q, sd_sc, gw, router, TOP_K)

torch.manual_seed(0)

def routing(x):
    logits = x.float() @ router.cuda().float().T
    tw, ids = torch.topk(logits, TOP_K, dim=-1)
    return ids.to(torch.int32).contiguous(), torch.softmax(tw, dim=-1).float()

# ---------- 1) correctness: masked rows zero, unmasked bit-identical ----------
for T, keep in [(4, 2), (8, 4), (8, 8), (8, 1)]:
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.1
    ids, tw = routing(x)
    out_full = layer.forward_with_routing(x, ids, tw)
    mask = torch.zeros(T, dtype=torch.int32, device="cuda"); mask[:keep] = 1
    out_m = layer.forward_with_routing(x, ids, tw, tmask=mask)
    assert bool((out_m[keep:] == 0).all()), f"T={T} keep={keep}: masked rows not zero"
    bit = bool((out_m[:keep] == out_full[:keep]).all())
    print(f"[1] T={T} keep={keep}: masked-zero OK, unmasked bit-identical={bit}")
    assert bit

# ---------- 2) graph replay reads the fixed-address buffer ----------
T, keep = 8, 4
x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.1
ids, tw = routing(x)
mask_buf = torch.ones(T, dtype=torch.int32, device="cuda")  # fixed address
# warm up eager with the tmask variant so the graph captures HAS_TM=True
layer.forward_with_routing(x, ids, tw, tmask=mask_buf)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out_g = layer.forward_with_routing(x, ids, tw, tmask=mask_buf)
mask_buf.fill_(1)
g.replay(); torch.cuda.synchronize()
ref_full = layer.forward_with_routing(x, ids, tw).clone()
assert bool((out_g == ref_full).all()), "graph replay with all-ones mask != full"
mask_buf[:keep] = 1; mask_buf[keep:] = 0
g.replay(); torch.cuda.synchronize()
assert bool((out_g[keep:] == 0).all()), "graph replay did not read updated mask"
assert bool((out_g[:keep] == ref_full[:keep]).all()), "graph replay truncated rows changed"
print("[2] graph replay: all-ones == full; buffer update -> truncation applied. OK")

# ---------- 3) timing inside CUDA graphs (server replays graphs; eager
#            launch overhead dominates at t<=8 and hides kernel savings) ----------
def graph_time(x, ids, tw, mask, iters=300, warmup=50):
    layer.forward_with_routing(x, ids, tw, tmask=mask)  # warm/compile variant
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        layer.forward_with_routing(x, ids, tw, tmask=mask)
    for _ in range(warmup): g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000  # us

for T in (4, 8):
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.1
    ids, tw = routing(x)
    full = torch.ones(T, dtype=torch.int32, device="cuda")
    trunc = torch.zeros(T, dtype=torch.int32, device="cuda"); trunc[:T // 2] = 1
    t_full = graph_time(x, ids, tw, full)
    t_trunc = graph_time(x, ids, tw, trunc)
    # same-graph buffer flip (the production pattern: one captured graph, mask
    # buffer rewritten per window)
    mb = full.clone()
    layer.forward_with_routing(x, ids, tw, tmask=mb)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        layer.forward_with_routing(x, ids, tw, tmask=mb)
    for _ in range(50): g.replay()
    torch.cuda.synchronize()
    def rt(iters=300):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters): g.replay()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / iters * 1000
    mb.fill_(1); t_flip_full = rt()
    mb[:T // 2] = 1; mb[T // 2:] = 0; t_flip_trunc = rt()
    print(f"[3] T={T}: graph full={t_full:.1f}us  graph half={t_trunc:.1f}us  "
          f"saving={t_full - t_trunc:.1f}us ({100*(t_full-t_trunc)/t_full:.0f}%)  |  "
          f"flip-buffer full={t_flip_full:.1f} half={t_flip_trunc:.1f} "
          f"saving={t_flip_full - t_flip_trunc:.1f}us")
print("DCONF microbench: ALL PASS")
