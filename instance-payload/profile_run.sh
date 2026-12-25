#!/usr/bin/env bash
# profile_run.sh — wait for BOOT_DONE, start the tuned server, bench, then
# capture a torch-profiler decode profile.  Run detached on the instance:
#   setsid nohup bash /workspace/profile_run.sh > /root/profile_run.log 2>&1 < /dev/null &
set -uo pipefail
P=/workspace
SRV=/root/q4_srv.log
log(){ echo "[prof $(date +%H:%M:%S)] $*"; }

log "waiting for bootstrap"
while ! grep -q BOOT_DONE /root/bootstrap.log 2>/dev/null; do
  if grep -qE 'FAILED|FATAL' /root/bootstrap.log 2>/dev/null; then log "bootstrap FAILED"; exit 1; fi
  sleep 15
done
log "bootstrap done; starting server (SPEC=0 for clean base profile)"
pkill -f sglang.launch_server 2>/dev/null; sleep 5
SPEC=0 setsid nohup bash "$P/run_q4_server.sh" > "$SRV" 2>&1 < /dev/null &
ready=0
for _ in $(seq 1 100); do
  sleep 10
  if grep -q "fired up" "$SRV"; then ready=1; break; fi
  if grep -qE "Scheduler hit|Traceback" "$SRV"; then log "SERVER CRASH"; grep -a -A 30 'Scheduler hit' "$SRV" | tail -32; exit 1; fi
done
[ "$ready" = 1 ] || { log "server not ready"; tail -25 "$SRV"; exit 1; }

log "bench (base, no spec)"
timeout 400 python3 "$P/bench_q4.py" --runs 5 --max-tokens 128 --out /workspace/bench_base_prof.json 2>&1 | tail -8

log "profile: start torch profiler around a 96-token decode"
python3 /workspace/tools/profile_decode.py --tokens 96 --out /workspace/profile_decode.json 2>&1 | tail -4
sleep 3
log "locate trace + summarize top kernels"
TRACE=$(ls -t /root/.cache/torch_trace*.json* /tmp/torch_trace*.json* 2>/dev/null | head -1)
if [ -z "$TRACE" ]; then
  TRACE=$(grep -aoE '/[^ "]*torch[_-]trace[^ "]*\.json[^ "]*' "$SRV" | tail -1)
fi
log "trace: ${TRACE:-NOT FOUND}"
if [ -n "$TRACE" ]; then
  python3 - "$TRACE" <<'PYEOF' 2>&1 | tail -40
import json, sys, collections
path = sys.argv[1]
try:
    data = json.load(open(path))
except Exception as e:
    print("trace load failed:", e); sys.exit(0)
events = data.get("traceEvents", data if isinstance(data, list) else [])
kern = collections.Counter(); cnt = collections.Counter()
total = 0.0
for ev in events:
    if ev.get("ph") != "X":
        continue
    name = ev.get("name", "")
    dur = ev.get("dur", 0) or 0
    cat = ev.get("cat", "")
    if cat in ("kernel", "gpu_memcpy", "gpu_memset") or "kernel" in name.lower():
        kern[name] += dur; cnt[name] += 1; total += dur
print(f"total gpu kernel time in window: {total/1e3:.1f} ms")
for name, dur in kern.most_common(25):
    print(f"  {dur/1e3:9.1f} ms  n={cnt[name]:5d}  {name[:90]}")
PYEOF
fi
log PROFILE_RUN_DONE