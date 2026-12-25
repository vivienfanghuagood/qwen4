# 里程碑历史摘要

> 原始逐轮流水（3147 行，只记新事实）在持久盘 `/workspace/qwen4-flydsl/MEMORY.md`。本页为摘要。
> 编号说明：历史上有两套 round 编号（RCC 时代旧编号 + 迁移后 goal 编号），本页按时间线整理。

## 阶段 0：bring-up（12-22 ~ 12-23，旧 R1–R18）

| 轮 | 内容 | 结果 |
|---|---|---|
| R1–R12 | 调研 + 投机解码选型（代码考古：MTP vs DFlash2）+ RCC 实例控制 | 选型修正 |
| R13 | 首次真跑通到 forward（实例被平台回收一次） | 跑通 |
| R14 | **乱码根因取证 + fused Triton MoE 落地** | 乱码修复 |
| R15 | fused MoE 真机验证 + tile 调优 + dense 预反量化 | 8.3 → 13.0 tok/s |
| R16–R17 | **MTP 投机解码接线**（3 个 draft bug 修复）+ CUDA graph 验证 | 8.3 → **25.7 tok/s**（3.1×） |
| R18 | **官方 MTP 配置 + Strata/DFlash2 真相**（关键发现：Strata 237/11.8/AL 2.44 为对照） | 对照确立 |

## 阶段 A：MXFP4 路线（12-24，旧 R7–R56 / B0–B1）

| 轮 | 内容 | 结果 |
|---|---|---|
| R7–R10 | 换路线 MXFP4：Phase A 服务器跑通 + B0 基线表 | **B0：W4A16 慢路径 62.8 ms/win，38.6 tok/s** |
| R12–R15 | B2a：bf16m_decode gfx1100 跑通 + 集成 + 首启崩溃修复（try/except） | 验收通过 |
| R16–R19 | B1 转换链完全确认（dequantize_mxfp4_to_bf16 = sglang Quark 格式）+ 真实权重转换验证 | 转换链通 |
| R20–R25 | ⚠️ A/B 数值严重不匹配 → **根因：routed experts 格式错**（应喂 sglang MXFP4 E2M1+e8m0，非 d\|m affine） | relerr 0.99 → **0.0175**，cos 0.9999 |
| R26–R43 | B1 步骤 1/2：A/B 表（M=1/4/8）+ 集成点定位 + 激活疑点解除（silu 匹配）+ moe_runner 架构 + wrapper/ loader 验证 + hook 点简化（`_apply_triton_w4a16`） | 组件就绪 |
| R44–R46 | **sglang 实装成功** → OOM 修复 → M-scaling 验证 → **B1 端到端完全打通** | 60.8 tok/s |
| R47–R53 | ⚠️ numcmp 不达标 → 插桩判定 → **根因：shared expert 双重计数**（61% 偏差）→ 修法 (b) | numcmp 90% / KL 0.084 |
| R54–R56 | 实例回收重建 + **gfx1100 kernel 补丁修复 sgl_kernel AOT 崩溃** + B1+B2a 全量复验 + profile 窗口分解 | 复验通过 |

## 阶段 B：tokenspeed 移植链（12-25，goal 编号）

| 轮 | 内容 | 结果 |
|---|---|---|
| R57–R58 | W8 dense 上线（67.5）+ **W4A8 lm_head**（73.8）+ 三次实例回收后恢复（capture 时序/OOM 双修复） | 73.8 tok/s |
| R59 | hc3 + DCONF 移植可行性评估（均为 tokenspeed-runtime 绑定的大工程） | 评估 |
| R60–R62 | **hc_mix W8A8 重构**（数学映射设计 + reinterpret shim 工具链突破 + mix-only 映射 e2e） | 76.7 tok/s |
| R63 | w4a8 dense A/B **否定**（负面结果） | 关闭 |
| R64–R65 | MOE_SWAP 启用验证；route_decode 暂缓 | — |
| R66–R67 | 精确 trace 分解修正优先级（**cijk 才是最大项 33–36%，非 hc_mix**） | 方向修正 |
| R68 | 小 GEMV A/B 负面；kernel 强边际递减确认 | 关闭 |
| R69–R73 | **draft 模型大 GEMM 未优化**（recurring 50.7 ms/窗）→ 精确定位 = draft compute_candidates lm_head GEMM（1617 µs） | 定位 |
| **R74** | **draft candidate_topk w4a8 优化上线** | **win −1.1 ms** |
| R75–R76 | MoE/MOE_SWAP durability 核查（虚惊→确认生效） | — |
| R77 | in_proj_ba 融合 E2E → **净负**，回退（精度代价压倒收益） | 关闭 |
| R78–R80 | cijk 真凶 = **HC mix GEMM**（~5–6.5 ms/窗）→ HC down 自定义 split-K kernel 微基准 WIN → **E2E 灾难性失败**，回退 | 教训 |
| R82–R84 | HC 差距表定稿 + hc3 集成映射全解析 + **HC3 fused 落地**（14 hunks，layer verify graph bitwise stable） | **95.6 → 112.7 tok/s（+18.1%）** |
| R85 | **host gap 实测归因**（CUDA events 包 graph replay，TSW7_GRAPH_TIME=1） | 方法确立 |
| R86 | **QSA stream-topk 移植**（[B3-qsastream]） | 112.7 → 121.3 |
| R87 | **KV fp4 fake-quant 融合**（[B3-kvfp4fuse]） | 121.3 → 126.8 |
| R88 | **MoE router 单 launch triton softmax-topk** + gate bf16m（[B3-route]，28.5→3.7 µs/层，ids 全等） | 126.8 → 130.6 |
| R89 | GDN in_proj_ba → bf16m（TSW7_GDN_BA_FAST=1） | 130.6 → 137.3 |
| R90 | fc W4A8（TSW7_FC_W4=1） | win −0.14 ms |
| R91 | conv1d BLOCK_N 256→64（bitwise 全等） | sub-noise+ |
| R92 | 137 µs Cijk 簇身份 = fc + **小 N Cijk W8A8**（TSW7_SMALLN_W8A8=1） | win −0.43 ms |
| R93 | **SGLANG_OPT_DFLASH_COMMIT_METADATA=1**（mamba-commit 融合 kernel，96/96 bitwise） | host −54 µs/win |
| R95 | **REUSE_STAGED_INPUTS=1** | host −30 µs/win |
| R96/R97 | int32 page-align 算术 | win −0.05 ms（bitwise） |
| R98 | with_stack host-gap 归因（b3_stack_attr.py，4.1M 事件）+ mamba scatter arange 缓存 | **结论：host gap 弥散，单点 sub-noise** |
| R99 | `_reconstruct_ssm_from_tuples` index dtype 冗余转换消除（最大簇 ~458 µs/win） | sub-noise（bit-safe 实证） |
| R100 | DCONF 调研：原生 confidence-verify 已存在 + **selector topk 回退发现**（torch.topk fallback） | 路径分叉 |

## 阶段 C：DCONF 与收尾（12-25，goal 编号）

| 轮 | 内容 | 结果 |
|---|---|---|
| R101–R102 | DCONF 移植：原生机制不省算 + keep-mask / MoE tmask 使能器落地（gated/inert） | 组件 |
| R103 | **DCONF E2E：width-8 + MoE-only 截断回归**（−13%）；回退 width-4 基线 | 回归 |
| R104 | 成果固化（REPORT/HANDOFF 重写 + current-best 快照 + restore 修复） | — |
| R105 | draft path 启动：结构/方案空间确认 + in-graph draft 拆解 | 拆解 |
| R106 | DCONF 复查（owner 裁定按 skill 定）+ TSW7_DCONF_STATS 落地 | — |
| R107 | **DCONF THR 实测标定 + width-8 E2E → DCONF-width-8 方向关闭**（三轮未降差距） | 关闭 |
| R108 | **draft RMSNorm 融合 Triton kernel**（bitwise == forward_native，0/532K flips） | **新最佳 175.4 tok/s / 13.15 ms（−4.4%）** |

## 阶段 D：R109（进行中，2026-12-26）

| 项 | 内容 | 状态 |
|---|---|---|
| selector topk tie 测试 | **120/120 行边界 tie**（bf16 mantissa）；torch.topk tie 顺序 = mbtopk artifact 但 subset 规则 = 最低 tied index 且确定；下游 order-sensitive → **自定义 kernel 不安全** | 已定论，放弃 |
| **TSW7_VTOPK** | tokenspeed `vocab_shard_topk`（NOTES:136，83→53 µs，production-adopted）；set-match 可证；微基准 bench_vtopk.py 已写 | **待运行** |
| metadata glue graph | DFlash 家族不兼容（host-fed fast verify plan 冻结 → AL 静默崩塌 ~1）；draft 侧需 host-free prep 审计 | 推迟（结构性，R110+） |
| DATTN | 现成 wq8/dattn.py（~45 µs → ~20 µs）；移植性待确认 | 候选 |
| flag 审计 | verify 侧已 ≤ tokenspeed（parity）；真实差距 = draft + host（结构性） | 已定论 |

## 性能主链（win_ms 可比口径）

```
62.8 (B0) → 26.5 (B2b) → 25.5 (冷代码) → 24.8 (aqlpatch) → 20.28 (HC3)
        → 13.75 (移植链 R86–R97) → 13.15 (R108)   [参考: Strata 11.8 / tokenspeed 11.3]
```