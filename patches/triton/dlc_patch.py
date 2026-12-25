# TSW7_DLC: add MALL no-alloc (dlc, mode 2: slc dlc) to vector global/buffer loads in make_hsaco (both triton backends).
import sys, shutil
for p in sys.argv[1:]:
    s = open(p).read()
    if "TSW7_DLC" in s:
        print("already", p); continue
    shutil.copy(p, p + ".pre-dlc")
    a = "        target_features = []\n        if knobs.compilation.enable_asan:"
    assert s.count(a) == 1, p
    s = s.replace(a, '''        if os.environ.get('TSW7_DLC') in ('1', '2'):  # tsw7: weight streams must not allocate in the MALL (keeps code/state resident)
            import re as _re
            _rx = os.environ.get('TSW7_DLC_RE')
            if not _rx or _re.search(_rx, metadata['name']):
                _bits = ' dlc' if os.environ['TSW7_DLC'] == '1' else ' slc dlc'
                def _add(m):
                    line, cmt = m.group(1), m.group(2) or ''
                    if ' dlc' in line:
                        return m.group(0)
                    if _bits == ' slc dlc' and ' slc' in line:
                        return line + ' dlc' + cmt
                    return line + _bits + cmt
                src, _c = _re.subn(r'(?m)^(\\s*(?:global_load|buffer_load)[^\\n;]*?)\\s*(;[^\\n]*)?$', _add, src)
                if not globals().get('_tsw7_dlc_logged'):
                    globals()['_tsw7_dlc_logged'] = True
                    print(f'tsw7 dlc: mode {os.environ["TSW7_DLC"]} re={_rx} (pid {os.getpid()})', file=sys.stderr)
''' + a)
    open(p, "w").write(s)
    print("patched", p)
