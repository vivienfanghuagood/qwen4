#!/usr/bin/env python3
"""R105 draft path: per-op breakdown of the DRAFT graph from a torch-profiler trace.

Isolates kernels inside the step[DRAFT bs=1] gpu_user_annotation windows and
categorizes them (draft lm_head W4A8 / attn / bf16 GEMM rocBLAS-Cijk / selector /
norm / other), reporting per-window ms and us/call. Also prints the top individual
kernel names so the dominant draft op is unambiguous.

Usage: b3_draft_breakdown.py <trace.json.gz> [nwin]
  nwin: number of DRAFT windows to normalize per (default: auto = count found).
"""
import gzip, json, sys, bisect
from collections import defaultdict

f = sys.argv[1]
d = json.load(gzip.open(f))
ev = d['traceEvents']

# --- DRAFT windows (gpu_user_annotation step[DRAFT]) ---
dwins = []
for e in ev:
    if e.get('cat') == 'gpu_user_annotation' and e.get('name', '').startswith('step[DRAFT'):
        dwins.append((e['ts'], e['ts'] + e.get('dur', 0), e.get('dur', 0)))
dwins.sort()
nwin = len(dwins)
if nwin == 0:
    print("NO step[DRAFT] windows found"); sys.exit(1)
dw_starts = [w[0] for w in dwins]
draft_gpu_total = sum(w[2] for w in dwins)  # sum of window durs (us)

# --- kernels inside DRAFT windows ---
ks = [e for e in ev if e.get('cat') == 'kernel' and 'dur' in e]
ks.sort(key=lambda e: e['ts'])
kt = [e['ts'] for e in ks]

def in_draft(ts):
    i = bisect.bisect_right(dw_starts, ts) - 1
    return i >= 0 and ts < dwins[i][1]

dk = [e for e in ks if in_draft(e['ts'])]

def cat_of(name):
    n = name.lower()
    if 'w4a8f' in n or 'w4a8' in n: return 'draft_lmhead_w4a8'
    if 'attn' in n or 'mha' in n or 'attention' in n or 'sdpa' in n or 'flash' in n or 'fmha' in n:
        return 'draft_attn'
    if 'cijk' in n or 'rocblas' in n or 'gemm' in n or 'gemv' in n: return 'draft_gemm_rocblas'
    if 'selector' in n or 'lattice' in n: return 'selector'
    if 'topk' in n or 'softmax' in n or 'sort' in n: return 'topk_sort'
    if 'norm' in n or 'rms' in n: return 'norm'
    if 'quant' in n: return 'quant'
    if 'copy' in n or 'cat' in n or 'memcpy' in n or 'cast' in n: return 'copy_cast'
    if 'elementwise' in n or 'vectorized' in n or 'unrolled' in n: return 'elemwise'
    if 'rope' in n or 'rotary' in n: return 'rope'
    if 'silu' in n or 'swiglu' in n or 'act' in n: return 'act'
    return 'other'

tot = defaultdict(float); cnt = defaultdict(int)
for e in dk:
    c = cat_of(e['name']); tot[c] += e['dur']; cnt[c] += 1
TK = sum(tot.values())

print(f"trace={f}")
print(f"DRAFT windows={nwin}  draft_gpu_total={draft_gpu_total/1000:.2f}ms  "
      f"=> {draft_gpu_total/1000/nwin:.3f} ms/win (window dur)")
print(f"kernels in DRAFT windows={len(dk)}  kernel_time_sum={TK/1000:.2f}ms  "
      f"=> {TK/1000/nwin:.3f} ms/win (kernel sum)")
print(f"\n{'category':22s} {'ms/win':>8s} {'calls/win':>9s} {'us/call':>8s} {'%draft':>7s}")
for c, t in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"{c:22s} {t/1000/nwin:8.3f} {cnt[c]/nwin:9.1f} {t/cnt[c]:8.1f} {100*t/TK:7.1f}")

# --- top individual kernel names ---
print(f"\n== top 18 draft kernel names (by total us) ==")
byname = defaultdict(lambda: [0.0, 0])
for e in dk:
    b = e['name'].split('(')[0][:60]
    byname[b][0] += e['dur']; byname[b][1] += 1
for name, (t, c) in sorted(byname.items(), key=lambda x: -x[1][0])[:18]:
    print(f"  [{t/1000/nwin:7.3f} ms/win] n={c/nwin:5.1f}/win us/call={t/c:7.1f}  {name}")