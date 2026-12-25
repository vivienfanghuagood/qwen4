#!/bin/bash
# Launch the sglang server and record its real python pid in server.pid, then
# wait until it is ready (health 200). The pidfile is what server_stop.sh uses
# (explicit pid -> process group), per AGENTS.md (no pkill -f <pattern>).
# Usage: server_start.sh [launch_script] [logfile] [port]
#   launch_script default /root/launch_b1.sh ; logfile default b1_server.log
set -u
cd /workspace/qwen4-flydsl
LAUNCH="${1:-/root/launch_b1.sh}"
LOG="${2:-b1_server.log}"
PORT="${3:-30000}"
PIDFILE=/workspace/qwen4-flydsl/server.pid

rm -f "$PIDFILE"
: > "$LOG"
setsid env TSW7_GRAPH_TIME=1 bash "$LAUNCH" > "$LOG" 2>&1 < /dev/null &
disown

# Record the real python server pid as soon as it appears (exclude bash wrappers,
# whose cmdline contains the pattern but starts with bash/sh).
spid=""
for i in $(seq 1 45); do
  sleep 2
  spid="$(pgrep -f 'python -m sglang.launch_server' 2>/dev/null | while read -r p; do
    c="$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)"
    case "$c" in bash*|sh*) ;; *) echo "$p" ;; esac
  done | head -1)"
  [ -n "$spid" ] && break
done
if [ -n "$spid" ]; then
  echo "$spid" > "$PIDFILE"
  echo "server pid $spid -> $PIDFILE"
else
  echo "WARN: python server pid not found within 90s; check $LOG"
fi

# Wait until ready.
for i in $(seq 1 160); do
  code="$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:${PORT}/health" 2>/dev/null)"
  if [ "$code" = "200" ]; then
    echo "server READY (health 200) after ~$((i*2))s"
    exit 0
  fi
  sleep 2
done
echo "WARN: server not ready within ~320s; check $LOG"
exit 1