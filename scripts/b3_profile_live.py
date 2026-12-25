#!/usr/bin/env python3
"""R93: profile the LIVE server during a bench-equivalent decode, no restart.

Uses the /start_profile + /stop_profile HTTP endpoints. Writes the trace to a
persistent dir. activities default CPU+GPU (kernels); record_shapes/with_stack
off to keep the trace small. The generation matches bench_std.py (English essay,
greedy, 256 tok) so the captured windows are the steady-state decode we bench.
"""
import json, os, sys, time, urllib.request

HOST = "http://localhost:30000"
KEY = "profkey123"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/workspace/prof/r93"
ACT = (sys.argv[2] if len(sys.argv) > 2 else "CPU,GPU").split(",")
NSTEP = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # 0 = manual stop
NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 256
WSTACK = (sys.argv[5] if len(sys.argv) > 5 else "0") == "1"
PROMPT = ("Provide a comprehensive, detailed analysis of the economic and social "
          "consequences of the Industrial Revolution across Europe.")
os.makedirs(OUT, exist_ok=True)

def post(path, body):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    # endpoints return plain text (e.g. "Profiling started."), not JSON
    return urllib.request.urlopen(req, timeout=300).read().decode().strip()

# 1. start profiling
preq = {"output_dir": OUT, "activities": ACT, "with_stack": WSTACK, "record_shapes": False}
if NSTEP:
    preq["num_steps"] = NSTEP
print("start_profile:", preq, flush=True)
print(post("/start_profile", preq), flush=True)
time.sleep(1.0)  # let the scheduler arm the profiler

# 2. drive steady-state decode (same as bench)
t0 = time.time()
r = json.loads(urllib.request.urlopen(urllib.request.Request(
    HOST + "/generate", data=json.dumps({
        "text": PROMPT,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": NTOK}}).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}),
    timeout=600).read().decode())
dt = time.time() - t0
m = r.get("meta_info", {})
print(f"gen: ct={m.get('completion_tokens')} svc={m.get('spec_verify_ct')} "
      f"AL={m.get('spec_accept_length')} dt={dt:.2f}s", flush=True)

# 3. stop (if manual)
if not NSTEP:
    time.sleep(0.5)
    print("stop_profile:", post("/stop_profile", {}), flush=True)
    time.sleep(2.0)  # flush

# 4. report files
for f in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, f)
    print(f"  {os.path.getsize(p)/1e6:.1f}MB  {p}")