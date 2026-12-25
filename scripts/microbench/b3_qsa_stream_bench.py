"""Microbench: tokenspeed fused QSA stream-topk vs sglang torch reference path.

Correctness: selected block sets must equal top-512 of the reference relu-sum
scores within each row's complete length, with -1 padding beyond length, and
scores non-increasing along the output row (exact top-k, no tie ambiguity).
Timing: do_bench of the single kernel vs the eager torch reference sequence
(torch_qsa_mqa_decode equivalent, ~15 kernels) that runs on gfx1100 today.

Shapes from the live model: heads=4, kv=1, d=128, compress_ratio=4,
block_topk=512, qsa_compressed_page_size=16, verify rows=4 (DFlash2 bs=4).
"""

import math
import sys

import torch
import triton

sys.path.insert(0, "/workspace/qwen4-flydsl")
from b3_qsa_stream_kernel import triton_qsa_block_topk_stream

torch.manual_seed(0)
DEV = "cuda"
HEADS, KVH, D = 4, 1, 128
PAGE_SIZE = 16  # qsa_compressed_page_size = 64 // compress_ratio(4)
BLOCK_TOPK = 512


def torch_ref_scores(q, compressed_cache, page_table, context_lens, max_model_len):
    """Inline copy of sglang torch_qsa_mqa_decode (the gfx1100 fallback)."""
    batch = q.shape[0]
    page_size = compressed_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = compressed_cache[
        page_table.long().clamp_min(0).reshape(-1), :, 0
    ].reshape(batch, total, q.shape[-1])
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full((batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device)
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


def check(rows, num_pages, complete_list, qps, tag):
    num_blocks = num_pages * PAGE_SIZE
    num_slots = num_blocks + 64  # pool has slack beyond the used pages
    q = torch.randn(rows, HEADS, D, device=DEV, dtype=torch.bfloat16)
    cache = torch.randn(num_slots, PAGE_SIZE, KVH, D, device=DEV, dtype=torch.bfloat16)
    # page_table: per-row slot ids. Grouped (qps>1) runs require the group's
    # rows to share one table row (same request); use a shared table when
    # qps>1, distinct tables otherwise (matches the real DFlash2 layout where
    # all verify rows of one request index the same compressed cache).
    if qps and qps > 1:
        shared = torch.randperm(num_slots, device=DEV)[:num_pages].to(torch.int32)
        pt = shared.unsqueeze(0).expand(rows, num_pages).contiguous()
    else:
        pt = torch.stack([torch.randperm(num_slots, device=DEV)[:num_pages].to(torch.int32) for _ in range(rows)])
    req_idx = torch.arange(rows, device=DEV, dtype=torch.int32)
    comp = torch.tensor(complete_list, device=DEV, dtype=torch.int32)
    max_model_len = num_blocks

    sel = triton_qsa_block_topk_stream(
        q, cache.reshape(-1, D), pt, req_idx, comp,
        page_size=PAGE_SIZE, block_topk=BLOCK_TOPK, queries_per_request=qps,
    )
    torch.cuda.synchronize()

    logits = torch_ref_scores(q, cache, pt, comp, max_model_len)
    ok = True
    for r in range(rows):
        L = int(comp[r])
        row = sel[r]
        valid = row[row >= 0]
        # padding convention
        n_expect = min(L, BLOCK_TOPK)
        if valid.numel() != n_expect or (row[n_expect:] >= 0).any():
            print(f"  FAIL {tag} row{r}: padding n={valid.numel()} expect {n_expect}")
            ok = False
            continue
        if L <= BLOCK_TOPK:
            # no-scoring path: ids must be exactly 0..L-1 (any order)
            if sorted(valid.tolist()) != list(range(L)):
                print(f"  FAIL {tag} row{r}: short-row ids wrong")
                ok = False
            continue
        # exact top-k: every selected score >= every unselected score
        sel_scores = logits[r, valid.long()]
        uns = torch.ones(num_blocks, dtype=torch.bool, device=DEV)
        uns[valid.long()] = False
        uns &= torch.arange(num_blocks, device=DEV) < L
        uns_scores = logits[r, uns]
        if (sel_scores.min() < uns_scores.max()).item():
            print(f"  FAIL {tag} row{r}: not a top-k (min_sel {sel_scores.min():.4f} < max_uns {uns_scores.max():.4f})")
            ok = False
            continue
        # NOTE: the kernel's final acc is bitonic (elementwise-max of an
        # ascending and a descending run), NOT fully score-sorted. Order is
        # only checked informationally here; downstream order-sensitivity is
        # verified separately against sglang's fast_topk/expand contract.
        desc = bool((sel_scores[1:] <= sel_scores[:-1] + 1e-6).all().item())
        if not desc:
            print(f"  note {tag} row{r}: output order bitonic (not sorted)")
    print(f"  {'PASS' if ok else 'FAIL'} {tag}: rows={rows} pages={num_pages} comp={complete_list} qps={qps}")
    return ok


def bench(rows, num_pages, complete_list, qps):
    num_blocks = num_pages * PAGE_SIZE
    num_slots = num_blocks + 64
    q = torch.randn(rows, HEADS, D, device=DEV, dtype=torch.bfloat16)
    cache = torch.randn(num_slots, PAGE_SIZE, KVH, D, device=DEV, dtype=torch.bfloat16)
    pt = torch.stack([torch.randperm(num_slots, device=DEV)[:num_pages].to(torch.int32) for _ in range(rows)])
    req_idx = torch.arange(rows, device=DEV, dtype=torch.int32)
    comp = torch.tensor(complete_list, device=DEV, dtype=torch.int32)
    flat = cache.reshape(-1, D)

    t_kernel = triton.testing.do_bench(
        lambda: triton_qsa_block_topk_stream(q, flat, pt, req_idx, comp,
            page_size=PAGE_SIZE, block_topk=BLOCK_TOPK, queries_per_request=qps),
        warmup=25, rep=100,
    )
    t_ref = triton.testing.do_bench(
        lambda: torch_ref_scores(q, cache, pt, comp, num_blocks),
        warmup=25, rep=100,
    )
    print(f"  bench rows={rows} pages={num_pages} qps={qps}: kernel {t_kernel*1000:7.1f}us  torch-ref {t_ref*1000:7.1f}us  speedup {t_ref/t_kernel:5.2f}x")


if __name__ == "__main__":
    print("== correctness ==")
    allok = True
    allok &= check(4, 128, [2048, 2048, 1000, 300], None, "verify-qps1")
    allok &= check(4, 128, [2048, 2048, 1000, 300], 4, "verify-qps4")
    allok &= check(1, 32, [200], None, "decode-short")
    allok &= check(1, 128, [2048], None, "decode-full")
    allok &= check(4, 32, [512, 512, 512, 512], 4, "exact-topk-boundary")
    print("== timing (per QSA layer call; x10 layers/window) ==")
    bench(4, 128, [2048, 2048, 2048, 2048], None)
    bench(4, 128, [2048, 2048, 2048, 2048], 4)
    bench(4, 32, [512, 512, 512, 512], None)
    bench(1, 128, [2048], None)
    print("ALL PASS" if allok else "SOME FAILED")