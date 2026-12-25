#!/usr/bin/env bash
# verify_and_bench.sh — run on the RCC instance, detached:
#   setsid nohup bash /workspace/verify_and_bench.sh > /root/verify.log 2>&1 < /dev/null &
# Waits for bootstrap, redeploys the latest plugin, runs the layout/map checks,
# starts sglang with the fused Triton MoE, sanity-checks output coherence, benchmarks.
set -uo pipefail
P=/workspace
MODEL=/root/qwen4-models/UD-Q4_K_M/Qwen4-35B-A3B-Q4_K_M.gguf
SRV=/root/q4_srv.log
log(){ echo "[v $(date +%H:%M:%S)] $*"; }

log "waiting for bootstrap"
while ! grep -q BOOT_DONE /root/bootstrap.log 2>/dev/null; do
  if grep -qE 'FAILED|FATAL' /root/bootstrap.log 2>/dev/null; then log "bootstrap FAILED"; exit 1; fi
  sleep 15
done
log "redeploy latest plugin + tools"
rm -rf /root/q4plugin && mkdir -p /root/q4plugin && tar xzf "$P/plugin.tar.gz" -C /root/q4plugin
( cd "$P" && tar xzf tools.tar.gz )
pip install -q -e /root/q4plugin/qwen4_gguf_rocm 2>&1 | tail -2

log "check_map (torch-free)"
timeout 300 python3 /root/q4plugin/qwen4_gguf_rocm/check_map.py "$MODEL" 2>&1 | tail -24

log "layout torch unit tests"
timeout 300 python3 "$P/tools/layout_torch_unit.py" 2>&1 | tail -22

log "start server (QWEN4_GGUF_MOE=fused)"
pkill -f launch_server 2>/dev/null; sleep 3
export QWEN4_GGUF_MOE=fused
setsid nohup bash "$P/run_q4_server.sh" > "$SRV" 2>&1 < /dev/null &
ready=0
for _ in $(seq 1 90); do
  sleep 10
  if grep -q "fired up" "$SRV"; then ready=1; break; fi
  if grep -qE "Scheduler hit|Traceback" "$SRV"; then
    log "SERVER CRASH during startup"
    grep -a -A 45 "Scheduler hit" "$SRV" | tail -48
    exit 1
  fi
done
[ "$ready" = 1 ] || { log "server not ready"; tail -25 "$SRV"; exit 1; }

log "coherence check (greedy, temp=0)"
for pr in "The capital of France is" "List the first five prime numbers:" "Explain the difference between TCP and UDP in one sentence."; do
  curl -s http://127.0.0.1:30000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"$pr\",\"max_tokens\":48,\"temperature\":0}" | head -c 620
  echo
done

log "bench (batch=1, 128 tokens)"
timeout 400 python3 "$P/bench_q4.py" --runs 5 --max-tokens 128 --out /workspace/bench_fused.json 2>&1 | tail -14
log VERIFY_DONE
