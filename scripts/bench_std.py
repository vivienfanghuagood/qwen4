#!/usr/bin/env python3
"""Standard E2E bench: POST /generate, greedy, 256 tok. Reports tok_s / win_ms / AL.
Usage: python bench_std.py [n_runs] [max_new_tokens]
tok_s = completion_tokens / wall_s ; win_ms = wall_ms / spec_verify_ct ; AL = spec_accept_length.
"""
import sys, json, time, urllib.request

URL = "http://localhost:30000/generate"
KEY = "profkey123"
PROMPT = ("Provide a comprehensive, detailed analysis of the economic and social "
          "consequences of the Industrial Revolution across Europe.")

def gen(max_new_tokens):
    body = json.dumps({
        "text": PROMPT,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode())
    dt = time.time() - t0
    meta = resp.get("meta_info", {})
    ct = meta.get("completion_tokens", 0)
    svc = meta.get("spec_verify_ct", 0) or 0
    al = meta.get("spec_accept_length", 0) or 0
    tok_s = ct / dt if dt > 0 else 0
    win_ms = (dt * 1000.0 / svc) if svc else float("nan")
    return ct, dt, tok_s, win_ms, al, svc

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    mx = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    rows = []
    for i in range(n):
        ct, dt, tok_s, win_ms, al, svc = gen(mx)
        rows.append((tok_s, win_ms, al))
        print(f"run{i}: ct={ct} dt={dt:.2f}s tok_s={tok_s:.1f} win_ms={win_ms:.2f} "
              f"AL={al:.3f} svc={svc}", flush=True)
    ts = sorted(r[0] for r in rows); ws = sorted(r[1] for r in rows); als = sorted(r[2] for r in rows)
    m = len(rows) // 2
    print(f"MEDIAN tok_s={ts[m]:.1f} win_ms={ws[m]:.2f} AL={als[m]:.3f}")

if __name__ == "__main__":
    main()