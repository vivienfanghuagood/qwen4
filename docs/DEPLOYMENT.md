# Qwen4-35B-A3B Q4 × sglang × gfx1100 — 可插拔集成部署指南

> 交付物总览 + 一键部署。目标环境：RCC workshop 实例（AMD gfx1100/RDNA3 单卡 48GB，ROCm 7.2），
> sglang main（editable），Qwen4-35B-A3B **UD-Q4_K_M** GGUF，batch=1 低延迟。
> 当前状态：**8.3 → 31 tok/s（3.7×）**，含 MTP/NEXTN 投机（accept len 3.0+）。详见 `results/GAP-REPORT-20261223.md`。

## 1. 交付物清单

| 交付物 | 路径 | 说明 |
|---|---|---|
| **sglang 插件** `qwen4_gguf_rocm` | `plugin/qwen4_gguf_rocm/` | 可插拔：GGUF 权重名映射 + dtype-aware 迭代器 + ROCm/Triton GGUF quant method + loader hooks。`pip install -e .` 即注册 entry-point `sglang.srt.plugins`。 |
| 插件文档 | `plugin/qwen4_gguf_rocm/README.md` + `LOADER.md` | LOADER.md 记录 5 个 draft/MTP bug 修复。 |
| 一键启动脚本 | `instance-payload/run_q4_server.sh` | MoE/MTP/DFLASH/CUDA-graph 全 env 可调（见 §3）。 |
| bench 工具 | `instance-payload/bench_q4.py` + `tools/quick_measure.py` | usage.completion_tokens 精确计数。 |
| kernel profile | `tools/profile_decode.py` + `tools/sweep_moe_decode.py` | torch profiler + MoE tile 扫描。 |
| 精度 dump | `instance-payload/accuracy_dump.py` | greedy 输出 vs 参照（strata/HF）。 |
| **DFlash2 draft 转换器** | `tools/convert_dflash2_draft.py` | RadixArk safetensors → sglang 兼容 GGUF（见 §5）。 |
| GAP 报告 | `results/GAP-REPORT-20261223.md` | 性能阶梯 + 根因 + DFlash2 发现 + 路径。 |
| RCC SKILL | `.agents/skills/rcc-radeon-cloud/SKILL.md` | RCC 实例驱动可复用技能。 |
| 全程记录 | `MEMORY.md` | Round 1–18 + DFLASH 实测。 |

## 2. 部署步骤（RCC 实例）

```bash
# 0) 凭证 + 控制通道（本地容器被回收后恢复）
mkdir -p /root/.radeon-cloud && cp <proj>/.rcc/config.json /root/.radeon-cloud/config.json
export JCTL_INST=<instance>; PY=/root/rcc-venv/bin/python; CTL=<proj>/instance-payload/jupyter_ctl.py

# 1) 插件部署到实例（PVC /workspace）
$PY $CTL put plugin/qwen4_gguf_rocm q4plugin/qwen4_gguf_rocm   # 或经 plugin.tar.gz bootstrap
#    实例上：pip install -e /root/q4plugin/qwen4_gguf_rocm

# 2) 模型（实例已有 /root/qwen4-models/UD-Q4_K_M/Qwen4-35B-A3B-Q4_K_M.gguf 35.18GB）

# 3) 启动（见 §3 env 旋钮）
SPEC_ALGO=NEXTN bash /workspace/run_q4_server.sh   # MTP 投机（默认 3/4，31 tok/s）
```

## 3. 启动脚本 env 旋钮（`run_q4_server.sh`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `QWEN4_GGUF_MOE` | `fused` | fused Triton MoE（BN1/BK1/BN2/BK2/WARPS/STAGES 可调；最优 BN2=32 BK2=128） |
| `QWEN4_GGUF_PREDEQUANT_MAX_ELEMS` | `26000000` | 小稠密层加载时 dequant 成 bf16 |
| `SPEC_ALGO` | `NEXTN` | `NEXTN`（MTP）/ `DFLASH` / `0`（关） |
| `SPEC_STEPS` / `SPEC_DRAFT` | `3` / `4` | MTP 投机深度（3/4 最优，accept 3.0+） |
| `DFLASH_DRAFT` / `DFLASH_BLOCK` | — / `8` | DFLASH draft 路径 + block size |
| `GRAPH` | `1` | decode CUDA graph（gfx1100 可用；`0` 关） |

基础 flags：`--load-format gguf --quantization gguf --tp 1 --decode/prefill-attention-backend triton
--ple-offload-embedding --mem-fraction-static 0.80 --chunked-prefill-size 4096 --max-running-requests 1`。

## 4. 性能阶梯（batch=1，实测）

| 阶段 | tok/s |
|---|---:|
| 基线（GGUF 默认路径） | 8.3 |
| +fused MoE + tiles + pre-dequant | 13.0 |
| +decode CUDA graph | 21.7 |
| +MTP 2/3 | 25.7 |
| **+MTP 3/4 + BN2/BK2 调参 + shard-dense 快路径** | **31.0** |

参照：llama.cpp（同 Q4_K_M）≈68；strata 基线 ≈233（Q8_0+int8 KV+专家驻留+DFlash2 spec-6+batch2+定制 kernel 叠加）。
**根因**：MoE GEMV 带宽仅 ~43 GB/s（占 62%，上限 400–600）——21.7→68 的根本差距。

## 5. DFlash2 投机（Strata 同款，进行中）

Strata 的投机 = **DFlash2 独立 draft**（`RadixArk/Qwen4-35B-A3B-Dflash2`），非 Qwen4 自带 MTP。
sglang 原生支持 DFLASH。**社区 GGUF draft 是 llama.cpp 转换（命名/shape 不兼容 sglang）**——
故提供 `tools/convert_dflash2_draft.py`：RadixArk safetensors → sglang 兼容 GGUF（保留原生命名 +
dflash 元数据 + 线性层 Q8_0 + norm/conv/selector F32）。

**当前进度**（`MEMORY.md` DFLASH 段）：
- ✅ 转换脚本可用；target 加载；**fc 层加载成功**；DFlash2 selector 初始化（torch.topk 回退）。
- ⏳ 阻塞在堆叠 `QKVParallelLinear`（2560×2048）：DFlash2 stacked q/k/v 加载与插件 packed quant 交互未填充 qweight。
- 后续层：堆叠 gate_up、attention_conv/mlp_conv、candidate_selector（gfx1100 kernel 未验证）。
- 预期上限 ~90–100 tok/s（selector 回退 + 基础前向 3× 慢）。**明确工程下一步，非死路。**

## 6. 精度

greedy 探针（Paris/prime/TCP-UDP 等）输出连贯正确。系统性 vs-strata 对比受限于 strata 当前服务
Qwen3.8-Flash-Next（非 Qwen4）；Qwen4 参照沿用 12-22 早先实测。`accuracy_dump.py` 支持相同 prompt 双端打 + 逐字 diff。

## 7. 可插拔性说明

插件**不改 sglang 源码**——全部经 sglang 官方插件框架（`sglang.srt.plugins` hook registry）：
weights map / weights iterator / `GGUFConfig.get_quant_method` / `Qwen4ExpForConditionalGeneration.load_weights`
四个 hook。`SGLANG_PLUGINS=qwen4_gguf_rocm` 白名单启用。卸载插件即恢复 sglang 原生行为。