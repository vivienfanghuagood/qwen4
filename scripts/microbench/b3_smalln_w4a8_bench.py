"""R92 microbench: small-N Cijk shapes -> W4A8/W8A8 candidates.

Two in-graph Cijk clusters identified from the R89-era CPU+GPU trace:
  1. QSA index_qk  [M,2048]x[640,2048]  N=640  ~19.6us x10/win = 0.196ms/win
  2. draft conv-proj [M,2048]x[512,2048] N=512 ~17-19us x8/win = 0.14ms/win
Both are below the N>=1024 bf16m/W4A8 attach gate. NOTES:108 says W4A8 "N<640
no gain -> stays W8A8" and NOTES:79 says W8A8 small-N (256-640) ~1.15-1.3x --
but those were W7900D/graph-replay sweeps on other shapes; per skill rule,
verify on the real shapes here: graph replay >=100, M=1/4/8, numeric compare.
"""
import os, sys, time
os.environ.setdefault("TSW7_DENSE_W4", "1")
sys.path.insert(0, "/workspace")
import torch
import ts_bf16  # shim (import side effects for the kernels)
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4, w4a8_decode, w4a8_supported
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8a8_decode import w8a8_decode, w8a8_supported
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize as w8q

torch.cuda.set_device(0)
dev = "cuda"
torch.manual_seed(0)


def graph_bench(fn, inner=50, replays=40):
    """Capture `inner` calls in a CUDA graph, replay `replays` times."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (inner * replays) * 1e6


def run_shape(N, K, label):
    w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    pk4, sc4 = quantize4(w)
    q8, s8 = w8q(w, 32)
    print(f"\n== {label}: [M,{K}]x[{N},{K}] (N={N}, K={K}) ==")
    for M in (1, 4, 8):
        x = (torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
        ref = torch.nn.functional.linear(x, w)
        refmax = ref.float().abs().max().item() or 1.0
        out4 = w4a8_decode(x, pk4, sc4)
        out8 = w8a8_decode(x, q8, s8)
        e4 = (out4.float() - ref.float()).abs().max().item() / refmax
        e8 = (out8.float() - ref.float()).abs().max().item() / refmax
        c4 = torch.nn.functional.cosine_similarity(out4.float().flatten(), ref.float().flatten(), dim=0).item()
        c8 = torch.nn.functional.cosine_similarity(out8.float().flatten(), ref.float().flatten(), dim=0).item()
        sup4 = w4a8_supported(M, N, K)
        sup8 = w8a8_supported(M, N, K)
        t_lin = graph_bench(lambda: torch.nn.functional.linear(x, w))
        t_w4 = graph_bench(lambda: w4a8_decode(x, pk4, sc4)) if sup4 else float("nan")
        t_w8 = graph_bench(lambda: w8a8_decode(x, q8, s8)) if sup8 else float("nan")
        print(f"  M={M}: lin {t_lin:6.1f}us | w4a8 {t_w4:6.1f}us ({t_lin/t_w4:4.2f}x, rel {e4:.4f}, cos {c4:.5f}, sup={sup4})"
              f" | w8a8 {t_w8:6.1f}us ({t_lin/t_w8:4.2f}x, rel {e8:.4f}, cos {c8:.5f}, sup={sup8})")


run_shape(640, 2048, "QSA index_qk")
run_shape(512, 2048, "draft conv-proj")
run_shape(256, 2048, "reference: N=256 (HC low-rank up?)")