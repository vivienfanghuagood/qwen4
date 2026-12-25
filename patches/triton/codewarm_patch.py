# TSW7_CODEWARM=1: in make_hsaco (after the selfinv prologue), prefetch the kernel's own .text into GL1/L2 with
# one s_load_b32 per 128 B line, issued before the selfinv s_waitcnt lgkmcnt(0) (so it overlaps the kernarg fetch).
import sys, shutil
for p in sys.argv[1:]:
    s = open(p).read()
    if "TSW7_CODEWARM" in s:
        print("already", p); continue
    shutil.copy(p, p + ".pre-codewarm")
    a = "        target_features = []\n        if knobs.compilation.enable_asan:"
    assert s.count(a) == 1, p
    s = s.replace(a, a.split("\n")[0] + '''
        if os.environ.get('TSW7_CODEWARM') == '1' and 's_dcache_inv\\n\\ts_waitcnt lgkmcnt(0)\\n' in src:  # tsw7: warm own code
            import struct as _st
            _h0 = assemble_amdgcn(src, options.arch, '')
            _shoff, = _st.unpack_from('<Q', _h0, 0x28); _shes, _shn, _shstr = _st.unpack_from('<HHH', _h0, 0x3A)
            _sec = [_st.unpack_from('<IIQQQQIIQQ', _h0, _shoff + i * _shes) for i in range(_shn)]
            _strtab = _h0[_sec[_shstr][4]:_sec[_shstr][4] + _sec[_shstr][5]]
            _tsz = 0
            for _sh in _sec:
                _nm = _strtab[_sh[0]:_strtab.index(b'\\0', _sh[0])]
                if _nm == b'.text':
                    _tsz = _sh[5]
            _min = int(os.environ.get('TSW7_CODEWARM_MIN', '1024'))
            if _tsz >= _min:
                _nl = min((_tsz + 127) // 128 + 1, 1024)
                _pro = '\\ts_getpc_b64 s[100:101]\\n' + ''.join(f'\\ts_load_b32 s{102 + (i & 3)}, s[100:101], 0x{i * 128:x}\\n' for i in range(_nl))
                src = src.replace('s_dcache_inv\\n\\ts_waitcnt lgkmcnt(0)\\n', 's_dcache_inv\\n' + _pro + '\\ts_waitcnt lgkmcnt(0)\\n', 1)
                if not globals().get('_tsw7_cw_logged'):
                    globals()['_tsw7_cw_logged'] = True
                    print(f'tsw7 codewarm: {metadata["name"]} text {_tsz} B -> {_nl} loads (pid {os.getpid()})', file=sys.stderr)
''' + "\n".join(a.split("\n")[1:]))
    open(p, "w").write(s)
    print("patched", p)
