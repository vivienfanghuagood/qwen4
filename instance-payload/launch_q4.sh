#!/bin/bash
# launch_q4.sh — plain Q4 launch (no paged experts; 35GB model < 48GB VRAM).
# aiter stub + SGLANG_USE_AITER_AR=false avoid the custom_all_reduce JIT build crash.
pkill -f sglang.launch_server 2>/dev/null
sleep 2
cd /root
export SGLANG_USE_AITER_AR=false
export SGLANG_ROPE_CACHE_FP32=1
nohup python3 -m sglang.launch_server \
  --model-path /root/qwen4-models/UD-Q4_K_M/Qwen4-35B-A3B-Q4_K_M.gguf \
  --tokenizer-path /workspace/qwen4-sidecar/tokenizer-compat \
  --host 127.0.0.1 --port 30000 \
  --disable-custom-all-reduce \
  --decode-attention-backend triton --prefill-attention-backend triton \
  --disable-decode-cuda-graph \
  --mem-fraction-static 0.85 --chunked-prefill-size 16384 \
  > /root/qwen4-launch.log 2>&1 &
echo "LAUNCH_PID=$!"