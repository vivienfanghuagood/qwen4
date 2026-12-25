import sys, shutil
F = sys.argv[1]
s = open(F).read()
if "TSW7_SELFINV" in s:
    print("already"); sys.exit()
shutil.copy(F, sys.argv[2])
old = "    def make_hsaco(src, metadata, options):\n"
new = old + (
    "        if os.environ.get('TSW7_SELFINV') == '1':  # tsw7: acquire caches in-kernel so the AQL acquire can be dropped\n"
    "            _n = metadata['name']\n"
    "            src, _c = re.subn(r'(?m)^(' + re.escape(_n) + r':[^\\n]*\\n)',\n"
    "                              r'\\1\\tbuffer_gl0_inv\\n\\tbuffer_gl1_inv\\n\\ts_dcache_inv\\n\\ts_waitcnt lgkmcnt(0)\\n', src, count=1)\n"
    "            assert _c == 1, _n\n")
assert s.count(old) == 1
open(F, "w").write(s.replace(old, new))
print("patched")
