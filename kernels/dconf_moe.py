"""DCONF confidence-truncation keep-mask for the B1 decode-MoE.

sglang port of tokenspeed TSW7_DCONF (wq8/tsw7_dconf.py). tokenspeed: prepare()
builds a fixed-address per-token keep-mask [bs*n]; row j of request b is kept
iff j < T_b, where T_b = 1 + #(cumprod(pick prob) >= THR). The captured graphs
keep reading the fixed buffer; MoE gu2s/down2s skip masked tokens (zero
output), and the verify accept is cut to T_b rows via cutoff_verify_lens.

Port here: confidence comes from the OnlineAcceptanceEstimator — per-position
CONDITIONAL acceptance probability [bs, gamma] written by the draft graph's
predict kernel. We form the joint survival probability with cumprod along the
positions (the same running-product formula tokenspeed applies to selector
pick probabilities) and threshold it with the same TSW7_DCONF value.

Lifecycle:
- prealloc(device, cap): once, at model load (outside graph capture): allocate
  the fixed-address int32 buffer filled with 1 (keep-all) and prime it, so the
  graph captures the tmask-reading kernel variant (HAS_TM is a constexpr) and
  every replay reads the current buffer contents.
- prepare(confidence, bs, n): after the draft replay, before the verify
  launch: writes mask rows [0, bs*n) and returns T_b [bs] int32 for the
  accept cutoff (None when DCONF is inactive or confidence is unavailable).
- token_mask(t): returns the buffer only when it is primed (capture/warmup)
  or prepare() wrote exactly t rows (fresh verify); None otherwise, so
  prefill/eager forwards keep every token.
- THR <= 0 (default) disables everything: token_mask() returns None and the
  MoE keeps every token (bit-identical to no-DCONF).
"""
import os

import torch

THR = float(os.environ.get("TSW7_DCONF", "0") or 0.0)
# TSW7_DCONF_STATS=1: log mean T_b (and at reference thresholds) every 50 windows.
# Purpose: recalibrate THR for OUR estimator.predict confidence distribution.
# R103 used tokenspeed's THR=0.3 blind, but our joint-survival cumprod decays
# faster than tokenspeed's selector pick-probs, so T_b came out too small and the
# accept cutoff crashed AL 2.8 -> 2.207. This measures the THR -> T_b curve so the
# next E2E picks THR from data instead of guessing. Diagnostic only, off by default.
STATS = os.environ.get("TSW7_DCONF_STATS", "0") == "1"
_STAT_THRS = (0.1, 0.2, 0.3, 0.4, 0.5)
_PRIME_ALL = -2  # mask_t sentinel: buffer primed all-ones, valid for any t

_st = {}


def active():
    return THR > 0.0 and _st.get("buf") is not None


def prealloc(device, cap=8192):
    """Allocate the fixed-address keep-mask once (idempotent). Called at model
    load, before cuda-graph capture, so captured graphs record the tmask kernel
    variant and every replay reads the current buffer contents."""
    if "buf" not in _st:
        _st["buf"] = torch.ones(cap, dtype=torch.int32, device=device)
        _st["ar"] = torch.arange(cap, dtype=torch.int32, device=device)
        _st["mask_t"] = _PRIME_ALL
        _st["tb"] = None
        print(f"[TS-DCONF] prealloc keep-mask cap={cap} THR={THR} device={device}",
              flush=True)


def prepare(confidence, bs, n):
    """After the draft replay: T_b = 1 + #(cumprod(conf) >= THR); write the
    [bs*n] keep-mask (row j of request b kept iff j < T_b). Returns T_b
    [bs] int32 for the accept cutoff, or None when DCONF is inactive or no
    confidence is available (then verify keeps every token, as before)."""
    if THR <= 0.0 or confidence is None or "buf" not in _st:
        return None
    buf = _st["buf"]
    if bs * n > buf.numel():
        return None
    joint = torch.cumprod(confidence.to(torch.float32), dim=-1)  # [bs, gamma]
    tb = (joint >= THR).sum(dim=-1).to(torch.int32) + 1          # [bs]
    tb.clamp_(1, n)
    rows = buf[: bs * n]
    cols = _st["ar"][: bs * n] % n
    rows.copy_((cols < tb.repeat_interleave(n)).to(torch.int32))
    _st["mask_t"] = bs * n
    _st["tb"] = tb
    if STATS:
        if "s_sum" not in _st:
            _st["s_sum"] = torch.zeros(
                len(_STAT_THRS) + 1, dtype=torch.float32, device=tb.device
            )
            _st["s_n"] = 0
        _st["s_n"] += 1
        _row = [tb.to(torch.float32).sum()]
        for _thr in _STAT_THRS:
            _row.append((joint >= _thr).to(torch.float32).sum(dim=-1).add(1.0).sum())
        _st["s_sum"] += torch.stack(_row)
        if _st["s_n"] % 50 == 0:
            _m = _st["s_sum"] / _st["s_n"] / bs
            _grid = " ".join(
                f"T@{t}={_m[i + 1].item():.2f}" for i, t in enumerate(_STAT_THRS)
            )
            print(
                f"[TS-DCONF-STATS] win={_st['s_n']} bs={bs} "
                f"T@thr={_m[0].item():.2f} {_grid}",
                flush=True,
            )
    return tb


def clear():
    _st["mask_t"] = -1


def token_mask(t):
    """Keep-mask [t] int32 for the MoE kernels, or None (keep every token).

    Non-None only when the buffer is primed (graph capture / warmup replays,
    contents all-ones) or prepare() wrote exactly t rows (fresh verify).
    Prefill and any other eager shape get None, so they never see stale zeros.
    """
    if THR <= 0.0 or "buf" not in _st:
        return None
    mask_t = _st.get("mask_t", -1)
    if mask_t == t or mask_t == _PRIME_ALL:
        return _st["buf"][:t]
    return None
