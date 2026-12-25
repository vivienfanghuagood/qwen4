#!/bin/bash
# Safe sglang server stop per AGENTS.md: use the pidfile (an explicit pid),
# NEVER `pkill -f <pattern>` -- a pattern match also hits this script's own
# bash wrapper (its command line contains "sglang.launch_server") and kills the
# round. Verifies the pidfile pid is a real python server (not a wrapper, not
# stale) before killing its process group, then confirms GPU memory is freed.
# Usage: server_stop.sh [gpu_index]   (default 0)
set -u
GPU="${1:-0}"
PIDFILE=/workspace/qwen4-flydsl/server.pid

if [ ! -f "$PIDFILE" ]; then
  echo "ERROR: no pidfile at $PIDFILE."
  echo "Refusing pattern-kill (AGENTS.md forbids pkill -f). Locate the python"
  echo "server pid manually: pgrep -f 'python -m sglang.launch_server' | exclude bash wrappers."
  exit 1
fi

pid="$(cat "$PIDFILE" 2>/dev/null | tr -d '[:space:]')"
if [ -z "$pid" ]; then
  echo "ERROR: empty pidfile $PIDFILE"; rm -f "$PIDFILE"; exit 1
fi

cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)"
case "$cmd" in
  *python*sglang.launch_server*)
    case "$cmd" in
      bash*|sh*|*"bash -c"*)
        echo "ERROR: pidfile pid $pid is a bash wrapper, not the server. Aborting (will not kill)."
        rm -f "$PIDFILE"; exit 1
        ;;
      *)
        pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
        if [ -n "$pgid" ]; then
          kill -9 -"$pgid" 2>/dev/null && echo "killed process group $pgid (server pid $pid)"
        else
          echo "WARN: no pgid for pid $pid (already gone?)"
        fi
        ;;
    esac
    ;;
  *)
    echo "WARN: pidfile pid $pid is not a running sglang server (cmd='${cmd:0:80}'); stale pidfile."
    ;;
esac

rm -f "$PIDFILE"
sleep 5
echo "GPU${GPU} memory after stop:"
rocm-smi --showmemuse 2>/dev/null | grep "GPU\[${GPU}\]" | head -1