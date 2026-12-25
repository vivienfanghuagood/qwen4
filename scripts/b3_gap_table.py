#!/usr/bin/env python3
"""R93: per-window GPU gap table from a torch-profiler trace, segmented by the
step[VERIFY]/step[DRAFT] gpu_user_annotation windows. Correct category matching
(hc3/gdn/qsa/conv/cijk), per-window ms, small-kernel (<6us) total, and Cijk
context identification. Usage: b3_gap_table.py <trace.json.gz> [nwin]
"""
import gzip, json, sys
from collections import defaultdict

f = sys.argv[1]
NWIN = int(sys.argv[2]) if len(sys.argv) > 2 else 111
d = json.load(gzip.open(f))
ev = d['traceEvents']
ks = [e for e in ev if e.get('cat') == 'kernel' and 'dur' in e]
ks.sort(key=lambda e: e['ts'])

# --- window boundaries from gpu_user_annotation step[VERIFY]/step[DRAFT] ---
wins = []
for e in ev:
    if e.get('cat') == 'gpu_user_annotation' and e.get('name', '').startswith('step['):
        wins.append((e['ts'], e['ts'] + e.get('dur', 0), e['name']))
wins.sort()
# merge overlapping/adjacent into verify windows
vwin = [(a, b) for (a, b, n) in wins if 'VERIFY' in n]

def cat_of(name):
    n = name.lower()
    if 'hc3' in n: return 'hc3'
    if 'moe_gu2s' in n or 'gu2s' in n: return 'moe_gu2s'
    if 'moe_down2s' in n or 'down2s' in n: return 'moe_down2s'
    if 'w4a8f' in n: return 'w4a8f_dense'
    if 'w8a8f' in n: return 'w8a8f'
    if 'w8_decode' in n or 'w8_kernel' in n: return 'w8'
    if 'bf16m' in n: return 'bf16m'
    if 'cijk' in n: return 'cijk_rocblas'
    if 'gating_delta' in n or 'gdn' in n: return 'gdn_core'
    if 'causal_conv1d' in n: return 'gdn_conv'
    if 'sparse_gqa' in n or 'qsa' in n: return 'qsa_attn'
    if 'quantize_a8' in n: return 'quant_a8'
    if 'softmax_topk' in n or 'topk' in n or 'route' in n or 'moe_align' in n: return 'topk_route'
    if 'layer_norm' in n or 'rmsnorm' in n or 'norm' in n: return 'norm'
    if 'recon' in n: return 'recon'
    if 'elementwise' in n or 'vectorized' in n: return 'elemwise'
    if 'reduce_kernel' in n: return 'reduce'
    if 'copy' in n or 'cat' in n or 'memcpy' in n: return 'copy'
    if 'rope' in n or 'mrope' in n: return 'rope'
    if 'index_q' in n or 'k_compress' in n: return 'qsa_prep'
    return 'other'

# total per category over the WHOLE trace (kernels are what we budget)
tot = defaultdict(float); cnt = defaultdict(int)
small = 0.0; small_n = 0
for e in ks:
    c = cat_of(e['name']); t = e['dur']
    tot[c] += t; cnt[c] += 1
    if t < 6.0: small += t; small_n += 1

TG = sum(tot.values())
print(f"trace kernels={len(ks)} total_gpu={TG/1000:.1f}ms  nwin={NWIN}  "
      f"=> {TG/1000/NWIN:.2f} ms/win GPU busy")
print(f"small(<6us): {small/1000/NWIN:.3f} ms/win  n={small_n/NWIN:.0f}/win")
print(f"\n{'category':14s} {'ms/win':>8s} {'calls/win':>9s} {'us/call':>8s} {'%':>5s}")
for c, t in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"{c:14s} {t/1000/NWIN:8.3f} {cnt[c]/NWIN:9.1f} {t/cnt[c]:8.1f} {100*t/TG:5.1f}")

# --- Cijk context: for each Cijk kernel, nearest named kernels around it ---
print("\n== Cijk context (neighbors in time) ==")
cijk_idx = [i for i, e in enumerate(ks) if 'Cijk' in e['name']]
seen = defaultdict(list)
for i in cijk_idx:
    e = ks[i]
    lo = max(0, i - 3); hi = min(len(ks), i + 4)
    ctx = [ks[j]['name'].split('(')[0][:34] for j in range(lo, hi) if j != i]
    key = e['name'][:40]
    if len(seen[key]) < 2:
        seen[key].append((e['dur'], ctx))
for k, v in seen.items():
    for dur, ctx in v:
        print(f"  [{dur:6.1f}us] {k}")
        print(f"      prev: {ctx[:3]}")
        print(f"      next: {ctx[3:]}")