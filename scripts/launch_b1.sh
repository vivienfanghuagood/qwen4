#!/bin/bash
cd "${TSW7_WORK:-/workspace/qwen4-flydsl}"
export PATH=${VENV:-/opt/venv}/bin:$PATH
# TSW7_DENSE_W8=0 (was 1): on LOCAL gfx1100 the tokenspeed w8_decode INT8 GEMV
# kernel is SLOWER than the rocBLAS bf16 fallthrough for the dense q/o shapes
# (standalone: w8_decode M=8 large 60-82us vs torch.mm 20us; server A/B
# 2026-12-25: DENSE_W8=0 -> 72.5 tok/s vs =1 -> 64.8 tok/s, +12%).  The RCC-era
# w8_decode win was hardware-specific (RCC rocBLAS was slower); local hardware
# flips it.  LM_W4 / HC_MIX_W8 / MOE_SWAP / DRAFT_LM_W4 tested neutral-or-helpful
# (disabling them was same/slower), kept =1.
export TSW7_DENSE_W8=0 TSW7_DENSE_W4=1 TSW7_LM_W4=1 TSW7_HC_MIX_W8=1 TSW7_HC3=${TSW7_HC3:-1} TSW7_MOE_SWAP=1 TSW7_DRAFT_LM_W4=1 GPU=0 PORT=30000
exec bash b1_launch.sh
