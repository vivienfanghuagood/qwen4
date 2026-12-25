import gzip, json, sys
d = json.load(gzip.open(sys.argv[1]))
ks = [e for e in d['traceEvents'] if e.get('cat') == 'kernel'
      and 'Cijk_Alik_Bljk_BBS_BH_Bias' in e['name']]
t0 = min(e['ts'] for e in ks)
big = sorted([e for e in ks if e['dur'] > 100], key=lambda e: e['ts'])
mid = [e for e in ks if 30 < e['dur'] <= 100]
small = [e for e in ks if e['dur'] <= 30]
print(f"outlier(>100us): n={len(big)} total={sum(e['dur'] for e in big)/1000:.1f}ms")
print("  rel_ts(ms):", [round((e['ts']-t0)/1000, 1) for e in big[:15]])
print("  durs(us):  ", [round(e['dur']) for e in big[:15]])
print(f"mid(30-100us): n={len(mid)} total={sum(e['dur'] for e in mid)/1000:.1f}ms")
print(f"small(<=30us): n={len(small)} total={sum(e['dur'] for e in small)/1000:.1f}ms")
# where do the small ones live in time (decode spread vs prefill cluster)?
sts = sorted(e['ts'] for e in small)
print("small rel_ts first5(ms):", [round((t-t0)/1000, 1) for t in sts[:5]])
print("small rel_ts last5(ms): ", [round((t-t0)/1000, 1) for t in sts[-5:]])