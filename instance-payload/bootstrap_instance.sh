#!/usr/bin/env bash
# bootstrap_instance.sh — bring a fresh RCC sglang instance back to a runnable
# Qwen4-35B-A3B Q4 state: sglang main + RDNA3/Qwen4 patches + qwen4_gguf_rocm
# plugin + model download/merge. Run detached on the instance:
#   setsid nohup bash /workspace/bootstrap_instance.sh > /root/bootstrap.log 2>&1 < /dev/null &
set -uo pipefail
P=/workspace
log(){ echo "[boot $(date +%H:%M:%S)] $*"; }

log "=== stage 1: sglang main + rdna3/qwen4 patches ==="
bash "$P/setup_instance.sh" 2>&1 | tail -25

log "=== stage 2: processor patches ==="
python3 "$P/patch_processor_gguf.py" 2>&1 | tail -2 || log "patch_processor_gguf skipped/failed"
python3 "$P/patch_base_processor_tok.py" 2>&1 | tail -2 || log "patch_base_processor_tok skipped/failed"

log "=== stage 3: qwen4_gguf_rocm plugin ==="
rm -rf /root/q4plugin && mkdir -p /root/q4plugin
tar xzf "$P/plugin.tar.gz" -C /root/q4plugin
pip install -q -e /root/q4plugin/qwen4_gguf_rocm 2>&1 | tail -2
python3 -c 'from importlib.metadata import entry_points as e; print("  plugins:", [x.name for x in e(group="sglang.srt.plugins")])'

log "=== stage 4: model download (35GB, hf-mirror) ==="
M=/root/qwen4-models/UD-Q4_K_M
mkdir -p "$M"
for i in 00001 00002; do
  f=Qwen4-35B-A3B-UD-Q4_K_M-$i-of-00002.gguf
  if [ ! -f "$M/$f" ]; then
    log "download $f"
    curl -L --fail -C - --retry 3 -o "$M/$f" \
      "https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/$f" || { log "DOWNLOAD FAILED $f"; exit 1; }
  else
    log "have $f"
  fi
done
curl -L --fail -o "$M/config.json" "https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/config.json" || log "config.json download failed"

log "=== stage 5: merge split gguf ==="
if [ ! -f "$M/Qwen4-35B-A3B-Q4_K_M.gguf" ]; then
  python3 "$P/payload/merge_gguf_splits.py" \
    "$M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
    "$M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" \
    -o "$M/Qwen4-35B-A3B-Q4_K_M.gguf" --delete-copied || { log "MERGE FAILED"; exit 1; }
fi
ls -la "$M"
log "=== stage 6: torch-free map check (new layout-corrected checker) ==="
timeout 300 python3 /root/q4plugin/qwen4_gguf_rocm/check_map.py \
  /root/qwen4-models/UD-Q4_K_M/Qwen4-35B-A3B-Q4_K_M.gguf 2>&1 | tail -25
log BOOT_DONE
