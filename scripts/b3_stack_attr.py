#!/usr/bin/env python3
"""R98: attribute host-side torch ops to Python call sites from a with_stack trace.

Usage: b3_stack_attr.py TRACE.gz [NWINDOWS]
Prints: (1) cpu_op aggregate by name (count, total us, us/window);
        (2) for top host ops, breakdown by innermost sglang frame.
"""
import gzip, json, sys, bisect
from collections import defaultdict

TRACE = sys.argv[1]
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 110  # verify windows in the run

with gzip.open(TRACE, "rt") as f:
    tr = json.load(f)
ev = tr["traceEvents"]

# ---- python frames per thread ----
pyfn = [e for e in ev if e.get("cat") == "python_function"]
by_tid = defaultdict(list)
for e in pyfn:
    by_tid[e["tid"]].append(e)
for tid, lst in by_tid.items():
    lst.sort(key=lambda e: e["ts"])
starts = {tid: [e["ts"] for e in lst] for tid, lst in by_tid.items()}
# map Python id -> event (for parent chain)
pyid_map = {}
for e in pyfn:
    pyid_map[(e["tid"], e["args"].get("Python id"))] = e

def sglang_frame(tid, t):
    """Innermost frame containing time t that is (or descends to) sglang code.
    Returns (name, chain_depth) of innermost sglang frame, walking up parents."""
    lst = by_tid.get(tid)
    if not lst:
        return None
    i = bisect.bisect_right(starts[tid], t) - 1
    # candidates: frames starting at or before t; nested intervals => walk back
    # while a containing frame exists. Collect containing frames, pick max ts
    # (innermost), then walk up parents to find first sglang frame.
    best = None
    # scan back: ancestors start earlier and contain t too; siblings may end
    # before t. No early break — bounded window only.
    for j in range(i, max(i - 400, -1), -1):
        e = lst[j]
        if e["ts"] <= t and e["ts"] + e["dur"] >= t:
            if best is None or e["ts"] > best["ts"]:
                best = e
    if best is None:
        return None
    # walk up to find innermost sglang-package frame
    cur = best
    depth = 0
    while cur is not None and depth < 60:
        nm = cur["name"]
        if any(k in nm for k in ("sglang", "dflash", "scheduler", "model_runner",
                                 "forward_info", "forward_batch_info")):
            return nm, depth
        pid = cur["args"].get("Python parent id")
        cur = pyid_map.get((cur["tid"], pid)) if pid is not None else None
        depth += 1
    return best["name"], depth  # fallback: innermost frame

# ---- 1. aggregate cpu_ops ----
agg = defaultdict(lambda: [0, 0.0])  # name -> [count, total_dur]
ops = []
for e in ev:
    if e.get("cat") != "cpu_op":
        continue
    nm = e["name"]
    d = e.get("dur", 0.0)
    agg[nm][0] += 1
    agg[nm][1] += d
    ops.append(e)

print(f"=== cpu_op aggregate (top 30 by total us), {NW} windows ===")
print(f"{'name':42s} {'count':>7s} {'total_ms':>9s} {'us/win':>8s} {'us/call':>8s}")
for nm, (c, d) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:30]:
    print(f"{nm:42s} {c:7d} {d/1000:9.2f} {d/NW:8.1f} {d/c:8.2f}")

# ---- 2. stack attribution for target host ops ----
TARGETS = {"aten::copy_", "aten::to", "aten::_to_copy", "aten::arange",
           "aten::item", "aten::zero_", "aten::fill_", "aten::index_put_",
           "aten::cat", "aten::stack", "aten::clone", "aten::contiguous",
           "aten::index", "aten::slice", "aten::as_strided", "aten::view",
           "aten::reshape", "aten::expand", "aten::to_copy", "aten::copy"}
attr = defaultdict(lambda: [0, 0.0])  # (op, frame) -> [count, dur]
noframe = defaultdict(lambda: [0, 0.0])
for e in ops:
    nm = e["name"]
    if nm not in TARGETS:
        continue
    r = sglang_frame(e["tid"], e["ts"])
    frame = r[0] if r else "<no-frame>"
    if r is None:
        noframe[nm][0] += 1
        noframe[nm][1] += e.get("dur", 0.0)
    else:
        # keep full frame name: file(line): func — the call site itself
        attr[(nm, frame)][0] += 1
        attr[(nm, frame)][1] += e.get("dur", 0.0)

print(f"\n=== host-op x sglang-frame attribution (top 40 by total us) ===")
print(f"{'op':22s} {'frame':86s} {'count':>7s} {'total_ms':>9s} {'us/win':>8s}")
for (nm, fr), (c, d) in sorted(attr.items(), key=lambda kv: -kv[1][1])[:40]:
    print(f"{nm:22s} {fr:86s} {c:7d} {d/1000:9.2f} {d/NW:8.1f}")

print(f"\n=== ops with no python frame (top 10) ===")
for nm, (c, d) in sorted(noframe.items(), key=lambda kv: -kv[1][1])[:10]:
    print(f"{nm:22s} {c:7d} {d/1000:9.2f} {d/NW:8.1f}")