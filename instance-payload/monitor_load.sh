#!/bin/bash
# monitor_load.sh — PVC-persistent crash diagnostic.
# Logs cgroup memory breakdown (anon/file/slab), dmesg OOM, sglang alive count
# every 5s to /workspace/monitor.log (PVC — survives instance loss).
# KEY: anon high (>50GB) at crash => anon OOM (double-buffer/model).
#      file(page-cache) high but anon low => reclaimable, crash is something else.
LOG=/workspace/monitor.log
: > "$LOG"
echo "MONITOR_START $(date)" >> "$LOG"
for i in $(seq 1 900); do  # 900 * 5s = 75 min
  TS=$(date +%H:%M:%S)
  CUR=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo 0)
  ANON=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 0)
  FILE=$(awk '/^file /{print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 0)
  SLAB=$(awk '/^slab /{print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 0)
  ALIVE=$(ps aux 2>/dev/null | grep -c '[s]glang.launch')
  OOM=$(dmesg 2>/dev/null | grep -iE 'oom-kill|killed process|out of memory' | tail -1)
  {
    echo "[$TS] curMB=$((CUR/1000000)) anonMB=$((ANON/1000000)) fileMB=$((FILE/1000000)) slabMB=$((SLAB/1000000)) alive=$ALIVE"
    [ -n "$OOM" ] && echo "   OOM>> $OOM"
  } >> "$LOG"
  sleep 5
done
echo "MONITOR_END $(date)" >> "$LOG"