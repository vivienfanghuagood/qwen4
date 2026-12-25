#!/bin/bash
# 02-setup-sglang.sh — sglang main + RDNA3 patches on the RCC instance
# The SGLang image ships some sglang; we need main's Qwen4/DFlash/paged_experts.
# Checks the image sglang first; installs main from source if features are missing.
set -euo pipefail
WS=${WS:-/workspace/qwen4-flydsl}   # shared workspace (PVC) with pr-sglang patches
PY=${PY:-python3}

has_feature() { $PY -c "
import importlib, sys
try:
    m = importlib.import_module('$1')
    sys.exit(0)
except Exception:
    sys.exit(1)
" 2>/dev/null; }

NEED_MAIN=0
$PY -c "import sglang" 2>/dev/null || NEED_MAIN=1
has_feature "sglang.srt.models.qwen4_exp"        || NEED_MAIN=1
has_feature "sglang.srt.layers.moe.paged_experts" || NEED_MAIN=1
has_feature "sglang.srt.speculative.dflash_dp"   || NEED_MAIN=1

if [ "$NEED_MAIN" = "1" ]; then
  echo "image sglang lacks Qwen4/DFlash/paged_experts — installing main from source"
  cd /root
  [ -d sglang-main ] || {
    curl -sL --retry 3 -o main.tar.gz https://codeload.github.com/sgl-project/sglang/tar.gz/refs/heads/main
    tar xzf main.tar.gz && mv sglang-main sglang-main
  }
  cd sglang-main
  git init -q 2>/dev/null; git config user.email t@t.co; git config user.name t
  git add -A && git commit -qm base 2>/dev/null || true
  git am "$WS"/pr-sglang/patches/000[1-5]*.patch 2>&1 | tail -1
  # deps (image already has torch/rocm; add missing python deps)
  $PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
    xgrammar meteorjson apache-tvm-ffi Pillow pyzmq ninja amdsmi 2>/dev/null || \
  $PY -m pip install -q xgrammar meteorjson apache-tvm-ffi Pillow pyzmq ninja amdsmi
  $PY -m pip install -q -e python --no-deps --no-build-isolation 2>&1 | tail -1
else
  echo "image sglang has the needed features — checking version"
  $PY -c "import sglang; print('sglang', sglang.__version__)"
fi

echo "=== verify:"
$PY -c "
from sglang.srt.models.qwen4_exp import EntryClass; print('qwen4_exp OK', EntryClass)
from sglang.srt.layers.moe import paged_experts; print('paged_experts OK')
from sglang.srt.speculative import spec_info; print('spec_info OK', [a.name for a in spec_info.SpeculativeAlgorithm][:8])
"
echo "=== torch/rocm:"
$PY -c "import torch; print('torch', torch.__version__, 'hip', getattr(torch.version,'hip',None), 'gpus', torch.cuda.device_count())"