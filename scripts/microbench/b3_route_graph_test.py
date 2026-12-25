#!/usr/bin/env python3
"""[B3-route] graph-capture correctness for ts_route.tsw7_softmax_topk.
Captures a graph over static in/out buffers, replays with CHANGED inputs
between replays, and compares against eager results. Catches stale-buffer
reads, graph-not-taking-the-new-path, and cross-call residue. GPU0 only.
"""
import sys, torch
sys.path.insert(0, "/workspace")
from ts_route import tsw7_softmax_topk, tsw7_softmax_topk_supported

DEV = "cuda"
E, TOPK = 256, 8
torch.manual_seed(1)

M = 8
logits = torch.randn(M, E, device=DEV, dtype=torch.bfloat16) * 1.5
w_out = torch.empty(M, TOPK, dtype=torch.float32, device=DEV)
i_out = torch.empty(M, TOPK, dtype=torch.int32, device=DEV)
assert tsw7_softmax_topk_supported(logits, TOPK)

# eager reference
tsw7_softmax_topk(logits, w_out, i_out, True)
torch.cuda.synchronize()
ref_w = w_out.clone(); ref_i = i_out.clone()

# graph over static buffers
s_logits = logits.clone()
s_w = torch.empty_like(w_out); s_i = torch.empty_like(i_out)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    tsw7_softmax_topk(s_logits, s_w, s_i, True)

# replay 1: same input as eager
g.replay(); torch.cuda.synchronize()
assert torch.equal(s_w, ref_w) and torch.equal(s_i, ref_i), "replay1 mismatch vs eager"
print("replay1 (same input): bitwise == eager  OK")

# replay 2..4: changed inputs each time, compare vs eager
for it in range(3):
    new = torch.randn(M, E, device=DEV, dtype=torch.bfloat16) * (1.0 + it)
    s_logits.copy_(new)
    g.replay(); torch.cuda.synchronize()
    ew = torch.empty(M, TOPK, dtype=torch.float32, device=DEV)
    ei = torch.empty(M, TOPK, dtype=torch.int32, device=DEV)
    tsw7_softmax_topk(new, ew, ei, True)
    torch.cuda.synchronize()
    ok_w = torch.allclose(s_w, ew, atol=1e-6)
    ok_i = torch.equal(s_i, ei)
    print(f"replay{it+2} (new input): ids {'==' if ok_i else '!='} eager, weights "
          f"{'close' if ok_w else 'DIFF'} (max {(s_w-ew).abs().max().item():.2e})")
    assert ok_i and ok_w

# replay stability: same input replayed 50x, output must not drift
s_logits.copy_(logits)
g.replay(); torch.cuda.synchronize()
base_w = s_w.clone(); base_i = s_i.clone()
for _ in range(50):
    g.replay()
torch.cuda.synchronize()
assert torch.equal(s_w, base_w) and torch.equal(s_i, base_i), "drift over 50 replays"
print("50x replay stability: bitwise stable  OK")
print("ALL OK")