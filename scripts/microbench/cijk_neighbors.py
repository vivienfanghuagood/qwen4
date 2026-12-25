import gzip, json, sys
d = json.load(gzip.open(sys.argv[1]))
ks = sorted([e for e in d['traceEvents'] if e.get('cat') == 'kernel'], key=lambda e: e['ts'])
target_idx = None
for i, e in enumerate(ks):
    if 'Cijk_Alik_Bljk_BBS_BH_Bias' in e['name'] and 1500 < e['dur'] < 1700:
        target_idx = i
        break
if target_idx is None:
    print("no ~1617us Cijk found")
    sys.exit()
print(f"target #{target_idx}: dur={ks[target_idx]['dur']:.0f}us  {ks[target_idx]['name'][:48]}")
print("--- 10 before ---")
for e in ks[target_idx-10:target_idx]:
    print(f"  {e['dur']:8.1f}us  {e['name'][:56]}")
print("--- TARGET ---")
print(f"  {ks[target_idx]['dur']:8.1f}us  {ks[target_idx]['name'][:56]}")
print("--- 10 after ---")
for e in ks[target_idx+1:target_idx+11]:
    print(f"  {e['dur']:8.1f}us  {e['name'][:56]}")