#!/usr/bin/env python
"""R93: verify SGLANG_OPT_DFLASH_COMMIT_METADATA fused kernel == manual branch.

The fused _prepare_dflash_mamba_commit computes, in ONE Triton launch:
    last_steps = commit - 1
    post       = prefix + commit
    crossed    = prefix//iv != post//iv
    step       = max(post//iv*iv - prefix - 1, 0)
    step       = where(crossed & (step < commit), step, -1)
The manual branch (dflash_worker_v2.py:3209-3229) does ~15 tiny torch ops and
uses seq_lens_post_verify as a separate input. Equivalence requires
    seq_lens_post_verify == seq_lens_pre_verify + commit_lens
which holds because new_seq_lens = prefix_lens + accept_lens (line 3461) and
prefix_lens = batch.seq_lens = seq_lens_pre_verify (line 3861/4292).

This script: (1) bitwise-equivalence over random + edge inputs, (2) host-dispatch
and GPU-time comparison of manual vs fused.
"""
import os, sys, time
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
import torch

sys.path.insert(0, "/root/sglang-verified/python")
from sglang.kernels.ops.speculative.dflash import _prepare_dflash_mamba_commit

DEV = "cuda:0"


def manual_branch(pre, post, commit, iv):
    """Replicates dflash_worker_v2.py:3209-3229 (has_track=True path)."""
    last = commit.to(torch.int64) - 1
    to_track_mask = (pre // iv != post // iv)
    tracking_point = post // iv * iv
    to_track_ith = torch.clamp(tracking_point - pre - 1, min=0)
    can_track_mask = to_track_mask & (to_track_ith < commit.to(to_track_ith.dtype))
    steps = torch.where(
        can_track_mask, to_track_ith.to(torch.int64),
        torch.full_like(to_track_ith, -1, dtype=torch.int64),
    )
    return last, steps


def fused(pre, commit, iv, bs):
    last = torch.empty(bs, dtype=torch.int64, device=DEV)
    steps = torch.empty(bs, dtype=torch.int64, device=DEV)
    _prepare_dflash_mamba_commit(pre, commit, last, steps, iv, True)
    return last, steps


def check_equivalence():
    torch.manual_seed(0)
    fails = 0
    total = 0
    for iv in (16, 64, 128, 256, 1024):
        for bs in (1, 4, 8):
            for pdt in (torch.int32, torch.int64):
                for cdt in (torch.int32, torch.int64):
                    # realistic seq_lens (grow across a window) + small commit
                    pre = torch.randint(0, 8192, (bs,), dtype=pdt, device=DEV)
                    commit = torch.randint(0, 9, (bs,), dtype=cdt, device=DEV)
                    post = (pre.to(torch.int64) + commit.to(torch.int64)).to(pdt)
                    m_last, m_steps = manual_branch(pre, post, commit, iv)
                    f_last, f_steps = fused(pre, commit, iv, bs)
                    ok = torch.equal(m_last, f_last) and torch.equal(m_steps, f_steps)
                    total += 1
                    if not ok:
                        fails += 1
                        print(f"  MISMATCH iv={iv} bs={bs} {pdt}/{cdt}")
                        print(f"    pre={pre.tolist()} commit={commit.tolist()}")
                        print(f"    manual last={m_last.tolist()} steps={m_steps.tolist()}")
                        print(f"    fused  last={f_last.tolist()} steps={f_steps.tolist()}")
    # edge: commit=0 (never track), pre exactly on boundary
    for iv in (64, 256):
        bs = 1
        for pre_v in (0, iv - 1, iv, iv + 1, 2 * iv - 1, 2 * iv):
            for commit_v in (0, 1, 2):
                pre = torch.tensor([pre_v], dtype=torch.int64, device=DEV)
                commit = torch.tensor([commit_v], dtype=torch.int64, device=DEV)
                post = pre + commit
                m_last, m_steps = manual_branch(pre, post, commit, iv)
                f_last, f_steps = fused(pre, commit, iv, bs)
                total += 1
                if not (torch.equal(m_last, f_last) and torch.equal(m_steps, f_steps)):
                    fails += 1
                    print(f"  EDGE MISMATCH iv={iv} pre={pre_v} commit={commit_v}: "
                          f"manual={m_steps.tolist()} fused={f_steps.tolist()}")
    print(f"[equivalence] {total - fails}/{total} cases bitwise-identical, {fails} fails")
    return fails == 0


def bench():
    bs = 1
    iv = 256
    pre = torch.randint(0, 8192, (bs,), dtype=torch.int64, device=DEV)
    commit = torch.randint(1, 9, (bs,), dtype=torch.int64, device=DEV)
    post = pre + commit
    N = 2000
    # warmup
    for _ in range(50):
        manual_branch(pre, post, commit, iv)
        fused(pre, commit, iv, bs)
    torch.cuda.synchronize()

    # host-dispatch time (no sync): CPU cost of issuing the ops
    t0 = time.perf_counter()
    for _ in range(N):
        manual_branch(pre, post, commit, iv)
    torch.cuda.synchronize()
    t_manual_host = (time.perf_counter() - t0) / N * 1e6

    t0 = time.perf_counter()
    for _ in range(N):
        fused(pre, commit, iv, bs)
    torch.cuda.synchronize()
    t_fused_host = (time.perf_counter() - t0) / N * 1e6

    # GPU time (sync each iter would dominate; use events around a burst)
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(N):
        manual_branch(pre, post, commit, iv)
    ev1.record(); torch.cuda.synchronize()
    t_manual_gpu = ev0.elapsed_time(ev1) / N * 1e3  # us

    ev0.record()
    for _ in range(N):
        fused(pre, commit, iv, bs)
    ev1.record(); torch.cuda.synchronize()
    t_fused_gpu = ev0.elapsed_time(ev1) / N * 1e3  # us

    print(f"[bench bs={bs}] manual: host {t_manual_host:.1f}us  gpu-burst {t_manual_gpu:.1f}us")
    print(f"[bench bs={bs}] fused : host {t_fused_host:.1f}us  gpu-burst {t_fused_gpu:.1f}us")
    print(f"[bench bs={bs}] host delta {t_manual_host - t_fused_host:+.1f}us  "
          f"gpu delta {t_manual_gpu - t_fused_gpu:+.1f}us")


if __name__ == "__main__":
    ok = check_equivalence()
    bench()
    sys.exit(0 if ok else 1)