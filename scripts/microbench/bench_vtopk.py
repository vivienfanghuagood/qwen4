"""R109 microbench: vocab_shard_topk (TSW7_VTOPK) vs torch.topk for DFlash2
candidate selection. Shape: logits [M, 151936] bf16, k=16, descending.

Checks (per skill step 3):
  - set equality (sorted ids) on random bf16 (tie-heavy by construction),
    crafted heavy-tie rows, and a W4A8-proxy (quantized hidden -> logits);
  - value equality: VTOPK fp32 vals cast to bf16 must equal torch bf16 vals;
  - order-diff stats (ties ordered lowest-column-first by VTOPK vs mbtopk
    artifact in torch.topk) -- expected to differ ONLY among equal values;
  - graph-replay timing, same-process interleaved, M=1/4/8;
  - capture safety: torch.empty staged INSIDE the captured region (the exact
    production pattern) replays correctly.
"""
import os, sys, time
os.environ.setdefault("TSW7_VTOPK", "1")
import torch

sys.path.insert(0, "/workspace")
import ts_bf16  # noqa: F401  (gluon shim; also puts tokenspeed_kernel_amd on path)
sys.path.insert(0, "/workspace/tokenspeed-src")
from tokenspeed_kernel.ops.sampling import (
    vocab_shard_topk, vocab_shard_topk_supports, vocab_shard_topk_chunks,
)

torch.manual_seed(0)
DEV = "cuda"
V, K = 151936, 16
MS = [1, 4, 8]

print(f"supports(bf16, {V}, {K}) = {vocab_shard_topk_supports(torch.bfloat16, V, K)}")
print(f"chunks({V}, {K}) = {vocab_shard_topk_chunks(V, K)}")


def vtopk(x, staged=None):
    m = x.shape[0]
    if staged is None:
        staged = torch.empty((m, 2 * K), dtype=torch.float32, device=x.device)
    vocab_shard_topk(x, K, None, 0, staged, softcap=None, softcap_form=None,
                     vocab_mask=None, values_out=None, halo_out=None)
    return staged[:, :K].to(torch.bfloat16), staged[:, K:].to(torch.int64)


def torch_topk(x):
    return torch.topk(x, K, dim=-1, sorted=True)


def compare(x, tag):
    tv, ti = torch_topk(x)
    nv, ni = vtopk(x)
    # set equality per row
    set_ok = torch.equal(torch.sort(ti, 1).values, torch.sort(ni, 1).values)
    # value equality (fp32->bf16 roundtrip must be exact)
    val_ok = torch.equal(tv, nv)
    # order equality
    ord_ok = torch.equal(ti, ni)
    # among positions where both agree on the value, do ids agree?
    mism = (ti != ni).sum().item()
    # boundary tie frequency (16th == 17th)
    v17, _ = torch.topk(x, K + 1, dim=-1, sorted=True)
    btie = (tv[:, -1] == v17[:, K]).sum().item()
    print(f"  [{tag}] set_ok={set_ok} val_ok={val_ok} order_identical={ord_ok} "
          f"id_mismatches={mism}/{ti.numel()} boundary_ties={btie}/{tv.shape[0]}")
    return set_ok and val_ok


def w4a8_proxy_logits(m, seed):
    """Realistic quantized logits: random hidden -> W4A8 lm_head GEMM."""
    torch.manual_seed(seed)
    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import (
        quantize4, w4a8_supported, w4a8_decode,
    )
    H, N = 2048, V
    if not w4a8_supported(m, N, H):
        return None
    torch.manual_seed(1000 + seed)
    w = torch.randn(N, H, device=DEV, dtype=torch.bfloat16) * 0.02
    if N <= 16384:
        packed, sc = quantize4(w.contiguous())
    else:
        pk, scc = [], []
        for i in range(0, N, 16384):
            p, s = quantize4(w[i:i + 16384].contiguous())
            pk.append(p); scc.append(s)
        packed, sc = torch.cat(pk, 0), torch.cat(scc, 0)
    h = torch.randn(m, H, device=DEV, dtype=torch.bfloat16)
    return w4a8_decode(h.contiguous(), packed, sc)


def timeit(fn, n=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def timeit_capture_alloc(n=200):
    """Production pattern: torch.empty staged INSIDE the captured region."""
    x = torch.randn(4, V, device=DEV, dtype=torch.bfloat16)
    def fn():
        staged = torch.empty((4, 2 * K), dtype=torch.float32, device=DEV)
        vocab_shard_topk(x, K, None, 0, staged, softcap=None, softcap_form=None,
                         vocab_mask=None, values_out=None, halo_out=None)
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ref = fn().clone() if False else None
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / n * 1e6
    # verify replay output correctness: capture again with verification
    return us


print("\n== correctness (eager) ==")
allok = True
for m in MS:
    for seed in range(5):
        torch.manual_seed(seed * 977 + m)
        x = (torch.randn(m, V, device=DEV, dtype=torch.float32) * 8.0).to(torch.bfloat16)
        allok &= compare(x, f"rand M={m} seed={seed}")
# crafted heavy ties: big equal blocks straddling the k boundary
for m in MS:
    x = torch.zeros(m, V, device=DEV, dtype=torch.bfloat16)
    x[:, 500:560] = 5.0          # 60 tied at 5.0 (> k=16)
    x[:, :400] = torch.randn(m, 400, device=DEV).to(torch.bfloat16) * 2 + 6.0  # unique top
    x[:, 400:500] = torch.randn(m, 100, device=DEV).to(torch.bfloat16) * 0.1
    allok &= compare(x, f"heavy-tie M={m}")
# W4A8 proxy (realistic quantized logits)
for m in MS:
    lg = w4a8_proxy_logits(m, m)
    if lg is None:
        print(f"  [w4a8 M={m}] unsupported")
        continue
    allok &= compare(lg, f"w4a8 M={m}")
print(f"ALL set+value OK: {allok}")

print("\n== timing (graph replay, us) ==")
for m in MS:
    torch.manual_seed(42 + m)
    x = (torch.randn(m, V, device=DEV, dtype=torch.float32) * 8.0).to(torch.bfloat16)
    staged = torch.empty((m, 2 * K), dtype=torch.float32, device=DEV)
    # interleave A/B/A/B x2
    res = {"torch": [], "vtopk": []}
    for rep in range(2):
        res["torch"].append(timeit(lambda: torch_topk(x)))
        res["vtopk"].append(timeit(lambda: vocab_shard_topk(
            x, K, None, 0, staged, softcap=None, softcap_form=None,
            vocab_mask=None, values_out=None, halo_out=None)))
    print(f"  M={m}: torch.topk {min(res['torch']):.1f} us | vocab_shard_topk "
          f"{min(res['vtopk']):.1f} us | runs {[f'{v:.1f}' for v in res['torch']+res['vtopk']]}")

print("\n== capture safety (staged alloc inside capture) ==")
us = timeit_capture_alloc()
x = torch.randn(4, V, device=DEV, dtype=torch.bfloat16)
def fn_check():
    staged = torch.empty((4, 2 * K), dtype=torch.float32, device=DEV)
    vocab_shard_topk(x, K, None, 0, staged, softcap=None, softcap_form=None,
                     vocab_mask=None, values_out=None, halo_out=None)
    return staged.clone()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out_g = fn_check()
g.replay(); torch.cuda.synchronize()
out_e = fn_check()
print(f"  capture-alloc replay OK: {torch.equal(out_g, out_e)} | {us:.1f} us/replay")
