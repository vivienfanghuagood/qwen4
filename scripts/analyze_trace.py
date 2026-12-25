#!/usr/bin/env python3
"""analyze_trace.py — categorize GPU kernel time from an sglang torch-profiler
trace. Usage: python3 analyze_trace.py <trace.json.gz>
Reports: total GPU kernel time, category breakdown, top individual kernels,
and the kernel timeline span (to compare against wall/win_ms)."""
import gzip, json, sys
from collections import defaultdict

f = sys.argv[1]
d = json.load(gzip.open(f))
ev = d['traceEvents']
ks = [e for e in ev if e.get('cat') == 'kernel' and 'dur' in e]
if not ks:
    print("no kernels"); sys.exit(0)
total = sum(e['dur'] for e in ks)
t0 = min(e['ts'] for e in ks)
t1 = max(e['ts'] + e['dur'] for e in ks)
span = (t1 - t0) / 1000.0
print(f"kernels={len(ks)}  total_gpu={total/1000:.1f}ms  timeline_span={span:.1f}ms  "
      f"density={100*total/1000/span:.0f}%")

CATS = [
    ('moe_gu2s',    ['moe_gu2s', 'gu2s']),
    ('moe_down2s',  ['moe_down2s', 'down2s']),
    ('mxfp4_other', ['mxfp4']),
    ('hc_mix',      ['hc_mix']),
    ('lm_w4a8',     ['w4a8']),
    ('dense_w8',    ['w8_decode', 'w8a8', 'w8_kernel']),
    ('bf16m',       ['bf16m']),
    ('topk_route',  ['topk', 'route', 'softmax', 'moe_align', 'moe_align']),
    ('gdn',         ['gdn']),
    ('attn',        ['attn', 'flash', 'fmha', 'sdpa', 'mha']),
    ('cijk_rocblas',['Cijk', 'cijk', 'rocblas']),
    ('quant',       ['quant']),
    ('norm',        ['norm', 'rms']),
    ('elemwise',    ['elementwise', 'unrolled', 'triton_poi', 'triton_.*poii']),
    ('copy_cat',    ['copy', 'CatArr', 'cat']),
    ('gemm_other',  ['gemm', 'Gemm', 'matmul']),
]
agg = defaultdict(lambda: [0.0, 0])
for e in ks:
    n = e['name']
    for cat, pats in CATS:
        if any(p in n for p in pats):
            agg[cat][0] += e['dur']; agg[cat][1] += 1; break
    else:
        agg['other'][0] += e['dur']; agg['other'][1] += 1

print("\n== categories (by GPU time) ==")
for k, v in sorted(agg.items(), key=lambda x: -x[1][0]):
    print(f"  {v[0]/1000:8.1f}ms  n={v[1]:5d}  {100*v[0]/total:5.1f}%  {k}")

print("\n== top 18 kernels ==")
kn = defaultdict(lambda: [0.0, 0])
for e in ks:
    a = kn[e['name'][:44]]; a[0] += e['dur']; a[1] += 1
for k, v in sorted(kn.items(), key=lambda x: -x[1][0])[:18]:
    print(f"  {v[0]/1000:8.1f}ms  n={v[1]:5d}  {v[0]/max(v[1],1):6.1f}us  {k}")