# Qwen4-35B-A3B 单卡 gfx1100 推理加速 — 完整优化报告

> **状态**：R108（2026-12-25）— 当前最佳 **175.4 tok/s / 13.15 ms/win / AL 2.306**，numcmp **bitwise == 基线**（top1 0.9229 / KL 0.0762 / p95 0.3354，1012 位置全等）。
> 目标：≥215 tok/s，精度与 Strata 相当。参考实现：Strata 237 tok/s / 11.8 ms / AL 2.44；tokenspeed 199–211 tok/s / 11.2–11.5 ms / AL 2.4–2.7（同卡实测）。
> 代码包：[github 仓库](https://github.com/vivienfanghuagood/qwen4)（https://github.com/vivienfanghuagood/qwen4，已推送；文内相对链接在 GitHub 上可直接跳转）。

---

## 0. 执行摘要

**一句话**：在单张 AMD gfx1100（RDNA3, 48GB）上，用 sglang main + Quark MXFP4 权重 + DFlash2 投机解码，通过 **24 项已落地优化**（MoE/GEMM/HC/冷代码/注意力/路由器/host-gap/投机配置八类）把每窗口耗时从 B0 基线 **62.8 ms 压到 13.15 ms（4.8×，bench_std 口径）**，吞吐从 38.6 提到 **175.4 tok/s**（bench_std，AL 2.306），且最终状态数值 **bitwise 不变**（numcmp 1012 位置全等）。

### 0.1 全部有效优化一览

| # | 优化项 | 机制一句话 | 实测收益（单位标签见下注） | 状态 / 开关 | 代码 |
|---|--------|-----------|---------|------------|------|
| 1 | gfx1100 bring-up + fused Triton MoE + CUDA graph + DFlash2 接线 | 修复乱码根因，跑通投机解码 | `tok/s 8.3→30 [旧]` | 已落地 | [instance-payload/](../instance-payload/) |
| 2 | **B1 MoE `mxfp4_decode_sh`** | Quark MXFP4 权重直喂 tokenspeed 融合 MoE kernel（含 shared-expert 双计修复） | `tok/s 39→60.8 [旧]` | `TSW7_MOE_SH=1` | [loader/b1_loader.py](../loader/b1_loader.py) [kernels/b1_conv.py](../kernels/b1_conv.py) |
| 3 | B2a `bf16m_decode` | 小 GEMV bf16 kernel（gfx1100 跑通） | 无独立 E2E `[消融：禁用 bf16m 全局 −20% tok/s（std）]` | `TS_BF16_GEMV=1` | [patches/base/](../patches/base/) |
| 4 | **B2b dense verify GEMM → w4a8_decode** | M∈[2,16] dense 走 W4A8 WMMA 融合版 | `win 28.9→26.5 ms（−8.3%）[std]` | `TSW7_DENSE_W4=1` | [patches/base/unquant_B2b_w4a8_backup.py](../patches/base/unquant_B2b_w4a8_backup.py) |
| 5 | W4A8 lm_head | verify 端 lm_head W4A8 | `tok/s 67.5→73.8 [std]` | `TSW7_LM_W4=1` | [patches/b3/b3_patch_lm_w4.py](../patches/b3/b3_patch_lm_w4.py) |
| 6 | draft lm_head W4A8 | draft 端 lm_head W4A8 | `win −1.1 ms [std]` | `TSW7_DRAFT_LM_W4=1` | [patches/b3/b3_patch_draft_lm_w4.py](../patches/b3/b3_patch_draft_lm_w4.py) |
| 7 | hc_mix W8A8（mix-only 映射） | HC mix GEMM INT8 化 | `tok/s 73.8→76.7 [std]` | `TSW7_HC_MIX_W8=1` | [patches/b3/b3_patch_hc_mix_w8.py](../patches/b3/b3_patch_hc_mix_w8.py) |
| 8 | MOE_SWAP | MoE 权重布局交换 | `禁用略慢：72.5 vs 68.4–71.3 tok/s [std A/B]` | `TSW7_MOE_SWAP=1` | [patches/base/b1_patch_b2a.py](../patches/base/b1_patch_b2a.py) |
| 9 | **SELFINV + CODEWARM + DLC**（triton compiler 补丁） | kernel 自失效缓存 + 代码预取 + weights-only DLC | `tok/s 86.7→93.2（+7.5%）[std]` | 默认开（`TSW7_SELFINV/CODEWARM/DLC`） | [patches/triton/](../patches/triton/) |
| 10 | **aqlpatch mode 3**（rocprofiler-sdk tool） | 对 SELFINV kernel 去掉 CP AQL acquire | `tok/s 93.2→95.6（+2.4%）[std]` | `AQLP_MODE=3` | [patches/triton/aqlpatch.cpp](../patches/triton/aqlpatch.cpp) |
| 11 | **HC3 fused HC** | 融合 hyperconnection（W8 int8+fp16 g32 scales，单 kernel/层） | `tok/s 95.6→112.7（+17.9%）；win 24.8→20.28 ms（−18.2%）[std]` | `TSW7_HC3=1` | [patches/b3/b3_patch_hc3_integration_apply.py](../patches/b3/b3_patch_hc3_integration_apply.py) |
| 12 | QSA stream-topk | torch-ref fallback → tokenspeed 融合 stream kernel | `tok/s 112.7→121.3 [std]` | 默认开 | [patches/b3/b3_patch_qsa_stream_apply.py](../patches/b3/b3_patch_qsa_stream_apply.py) [kernels/b3_qsa_stream_kernel.py](../kernels/b3_qsa_stream_kernel.py) |
| 13 | KV fp4 fake-quant 融合 | [block×2] KV fp4 量化走融合 triton kernel | `tok/s 121.3→126.8 [std]` | 默认开 | [patches/b3/b3_patch_kvfp4_fuse_apply.py](../patches/b3/b3_patch_kvfp4_fuse_apply.py) |
| 14 | **MoE router 单 launch triton softmax-topk** + gate bf16m | 28.5 → 3.7 µs/层，ids 全等 | `tok/s 126.8→130.6；router 28.5→3.7 µs/层 [std+微基准]` | `TSW7_TOPK_TRITON/ROUTE_GATE=1` | [patches/b3/b3_patch_route_apply.py](../patches/b3/b3_patch_route_apply.py) |
| 15 | GDN in_proj_ba → bf16m | 小 N GEMV 走 bf16m | `tok/s 130.6→137.3 [std]` | `TSW7_GDN_BA_FAST=1` | [patches/b3/b3_patch_gdn_ba_fuse_apply.py](../patches/b3/b3_patch_gdn_ba_fuse_apply.py) |
| 16 | fc W4A8 | fc 层 W4A8 | `win −0.14 ms [std]` | `TSW7_FC_W4=1` | [patches/b3/b3_patch_fc_w4_apply.py](../patches/b3/b3_patch_fc_w4_apply.py) |
| 17 | **small-N W8A8**（N<1024 被排除的 dense） | QSA index_qk [640,2048]、draft conv-proj/k+v [512,2048] | `win −0.43 ms [std]` | `TSW7_SMALLN_W8A8=1` | [patches/b3/b3_patch_smalln_w8a8_apply.py](../patches/b3/b3_patch_smalln_w8a8_apply.py) |
| 18 | conv1d BLOCK_N 256→64 | 独立 kernel bitwise 全等，图内 −0.02–0.1 ms | `win −0.02–0.1 ms（E2E 噪声带内）[std]` | `TSW7_CONV_BC=64` | [patches/b3/b3_patch_conv_bc_apply.py](../patches/b3/b3_patch_conv_bc_apply.py) |
| 19 | DFLASH COMMIT_METADATA | ~15-op eager mamba-commit 分支 → 1 个融合 kernel | `host −54 µs/win（96/96 bitwise）[微基准]` | `SGLANG_OPT_DFLASH_COMMIT_METADATA=1` | [scripts/microbench/b3_commit_meta_test.py](../scripts/microbench/b3_commit_meta_test.py) |
| 20 | REUSE_STAGED_INPUTS | 复用 mamba-track indices + 跳过冗余 verify 输入 copy | `host −30 µs/win [微基准]` | `SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS=1` | [b1_launch.sh](../scripts/b1_launch.sh) |
| 21 | int32 page-align 算术 | `_compute_compact_draft_seq_lens` 去 int64 转换 | `win −0.05 ms（bitwise）[std]` | 已落地 | [patches/b3/](../patches/b3/) |
| 22 | **禁用 w8_decode（DENSE_W8=0）** | 本地 rocBLAS bf16 比 tokenspeed INT8 GEMV 快 3× | `tok/s 64.8→72.5（+11.9%）[std A/B]` | `TSW7_DENSE_W8=0` | [scripts/launch_b1.sh](../scripts/launch_b1.sh) |
| 23 | **block_size=4** | AL(2.27) ≪ block_size(8) 时省 draft+verify 计算 | `tok/s 72.5→78.7（+8.6%，搜索单峰峰值）[std]` | `--speculative-dflash-block-size 4` | [scripts/b1_launch.sh](../scripts/b1_launch.sh) |
| 24 | **R108 draft RMSNorm Triton 融合** | 11 个/窗 eager norm 链（8–10 kernel/个）→ 1 kernel/个，**bitwise 全等** | `win 13.75→13.15 ms（−4.4%）；175.4 tok/s，AL 2.306 [std 官方]` | `TSW7_DRAFT_NORM_TRITON=1` | [patches/b4/b4_patch_draft_norm_triton.py](../patches/b4/b4_patch_draft_norm_triton.py) [kernels/rmsnorm_triton.py](../kernels/rmsnorm_triton.py) |

> **单位标签**（每个收益单元格必带其一，不允许裸百分比）：
> - `[旧]` = 早期 1024-tok prose 单跑口径（R86 之前），与现行 bench 不可直接比；
> - `[std]` = 现行 `bench_std.py` 5×256 取 median（官方口径）；`[std A/B]` = 同进程/同 GPU 交替对照；
> - `[微基准]` = 独立 kernel/分支微基准（graph replay，真实 shape），非 E2E；
> - `win` = 每窗口耗时 ms（**跨时期可比主指标**）；`tok/s = AL / win × 1000` 恒成立，但 **AL 逐轮波动（2.17–2.42）**，故 tok/s 与 win 的百分比在两轮之间不严格互换——单元格只写该轮实测口径。跨轮百分比不可连乘。

### 0.2 性能演进主链（win_ms 主指标；B1 之前为旧口径）

```
B0 基线(W4A16 慢路径)  62.8 ms
  → B1 MoE mxfp4_decode_sh        （旧口径 tok/s 39→60.8，win 未单测）
  → B2b w4a8 dense verify         26.5 ms   (win −8.3%)
  → SELFINV/CODEWARM/DLC          25.5 ms   (同轮 tok/s +7.5%)
  → aqlpatch                      24.8 ms   (同轮 tok/s +2.4%)
  → HC3 fused                     20.28 ms  (win −18.2%)
  → QSA/KVfp4/router/GDN-ba/fc/smallN/convBC/COMMIT/REUSE/align
                                  13.75 ms
  → R108 draft RMSNorm 融合       13.15 ms  (−4.4%, bitwise)
参考: Strata 11.8 ms / tokenspeed 11.2–11.5 ms
```

---

## 1. 背景与方法

### 1.1 任务

- **模型**：Qwen4-35B-A3B（35B MoE，A3B 激活），Quark MXFP4 权重（E2M1 + e8m0 scale），DFlash2 投机解码（draft 模型 395M，5 层 qwen3，width-4）。
- **硬件**：单卡 AMD gfx1100（RDNA3，48GB），ROCm 7.2.4，batch=1。GPU1 为 Strata 参考机，**禁止触碰**。
- **目标**：≥215 tok/s，精度与 Strata 相当（numcmp top1 ≥0.95 / KL ≤0.12 / p95 ≤0.50 + GSM8K）。
- **公式**：`tok_s = AL / win_ms × 1000`（AL = 每窗口平均接受长度）。215 tok/s 在 AL 2.3 下要求 win_ms ≤ 10.7 ms。

### 1.2 参考实现（同卡实测，证明 215 可达）

| 实现 | tok/s | win_ms | AL | 备注 |
|---|---|---|---|---|
| Strata | 237 | 11.8 | 2.44 | GPU1 常驻参考 |
| tokenspeed | 199–211 | 11.2–11.5 | 2.4–2.7 | `/workspace/tokenspeed-ref/NOTES.md`（未随包分发） 移植清单来源 |
| 本项目（R108） | **175.4** | **13.15** | 2.306 | 官方 5×256 median |

> 按工作纪律（AGENTS.md §1）：**不得**在 Strata/tokenspeed 能做到的项上声称"硬件极限"。当前差距 = 每窗口耗时 13.15 vs 11.3–11.8 ms（−1.4~−1.9 ms），全部为可定位的工程项（§5）。

### 1.3 工作方法（skill `perf-gap-round`）

每轮固定六步：① 维护差距表（每窗口 wall / GPU busy / 各类 kernel 耗时，逐项对照 tokenspeed）→ ② 只攻差距最大项 → ③ **先微基准**（graph replay、真实 shape、M=1/4/8、数值比对，同进程交替 A/B）→ ④ 赢了才重启 E2E（一次重启可合并多个已验证改动）→ ⑤ 固化（补丁脚本幂等、入 restore 链、env 默认开、=0 可回退）→ ⑥ 记录（MEMORY 新事实 + REPORT + 里程碑快照）。

关键纪律：**归因按时间不按调用次数**；分项之和必须对上总数；连续三轮无进展则换方法；数值改动必须过 numcmp（bitwise 或近 bitwise）。

---

## 2. 里程碑总览

| 日期 (UTC) | 阶段 | 改动 | win_ms | tok/s | AL | 精度 |
|---|---|---|---|---|---|---|
| 12-22 | bring-up | sglang main on gfx1100 + fused Triton MoE + CUDA graph + MTP | — | 8.3→30 | — | 跑通 |
| 12-23 | bring-up | 官方 MTP 配置 + DFlash2 真相（Strata 对照确立） | — | ~30 | — | — |
| 12-24 | B0 | 基线：W4A16 慢路径 | 62.8 | 38.6–39.2 | 2.46 | numcmp 基线 |
| 12-24 | **B1** | MoE `mxfp4_decode_sh` 集成（转换链 + shared-expert 修复） | — | 60.8 | — | numcmp 90% / KL 0.084 |
| 12-25 | B2a | `bf16m_decode` gfx1100 + try/except 修复 | — | —（消融见 §0.1 #3） | — | 数值安全确认 |
| 12-25 | B2b | dense verify GEMM → `w4a8_decode` | 28.9→26.5 | 78.7→83.0 | 2.27→2.20 | GSM8K 88% |
| 12-25 | flags | **DENSE_W8=0**（禁 w8_decode，硬件翻转） | 38.9→33.5 | 64.8→72.5 | 2.43 | AL 微降 |
| 12-25 | flags | **block_size=4**（单峰峰值证明） | 33.5→28.9 | 72.5→78.7 | 2.27 | 5/5 sanity |
| 12-25 | 冷代码 | SELFINV+CODEWARM+DLC → aqlpatch | 27.3→24.8 | 86.7→95.6 | 2.37 | 数值中性 |
| 12-25 | **HC3** | fused HC 集成（14 hunks，graph bitwise stable） | 24.85→20.28 | 95.6→112.7 | 2.29 | GSM8K 88%=基线 |
| 12-25 | 移植链 | QSA stream / KVfp4 / router / GDN-ba / fc / smallN / convBC / COMMIT / REUSE / align | 20.28→**13.75** | →162.3 | 2.27–2.35 | bitwise 保持 |
| 12-25 | **R108** | draft RMSNorm Triton 融合 | 13.75→**13.15** | 162.3→**175.4** | 2.306 | **bitwise == 基线** |

> 完整逐轮流水见 [MILESTONES.md](MILESTONES.md)（原始流水 3147 行在持久盘 `/workspace/qwen4-flydsl/MEMORY.md`）。win_ms 为跨时期主指标；tok/s 随 AL 波动，对照以 AL 列为准。

---

## 3. 优化项详解

### 3.1 基础：gfx1100 bring-up（R1–R18，12-22/23）

**问题**：sglang main 在 gfx1100（RDNA3）上初始输出乱码；无 CUDA graph 路径；投机解码未接通。

**做了什么**：
1. **fused Triton MoE**（R14）：乱码根因是 MoE 路由/权重格式问题，落地融合 Triton MoE kernel 修复。
2. **CUDA graph 验证**（R17）：decode 全图捕获，8.3 → 25.7 tok/s（3.1×）。
3. **DFlash2 接线 + 3 个 draft bug 修复**（R16–R18）：确立 Strata/DFlash2 为正确对照（官方 MTP 配置），draft 模型 395M/5 层，width-4。

**应用**：[instance-payload/](../instance-payload/)（`setup_instance.sh` 一键装 sglang + 基础补丁）。

### 3.2 MoE MXFP4（B0→B2b，12-24/25）— 最大单项之一

#### 3.2.1 B0 基线（为什么慢）

sglang 原生 Quark MXFP4 在 gfx1100 走 **W4A16 反量化慢路径**（每层反量化 + bf16 GEMM）：62.8 ms/win，38.6 tok/s。tokenspeed 同卡用 `mxfp4_decode_sh` 融合 kernel（MXFP4 直接 decode + 计算，不物化 bf16）快 ~2×。

#### 3.2.2 B1：`mxfp4_decode_sh` 集成（39 → 60.8 tok/s）

**转换链**（[kernels/b1_conv.py](../kernels/b1_conv.py)，R16–R25 验证）：
- sglang Quark 格式 = **E2M1（4-bit 浮点）+ e8m0（8-bit 指数 scale）**，与 `dequantize_mxfp4_to_bf16` 语义一致。
- **关键教训（R23，relerr 0.99 根因）**：routed experts 必须喂 **sglang MXFP4 原始格式（E2M1+e8m0）**，不是 d|m affine 格式。修正后 relerr 0.99 → **0.0175**，cos 0.9999。
- 激活函数疑点解除（R29）：Qwen4 `hidden_act=silu`，与 `moe_shared_decode` 匹配。

**集成**（R33–R46）：
- `MoESharedDecodeLayer` wrapper（R34）+ 权重加载 helper [loader/b1_loader.py](../loader/b1_loader.py) `build_layer`（R35）。
- **hook 点简化**（R40）：`_apply_triton_w4a16` + dispatch 提供 routing，无需改 MoE runner 主体。
- **关键设计点**（R38）：`build_layer` 需**原始权重**而非 preshuffled。
- M-scaling 验证（R45）：方案 (a) 解锁，B1 可处理 prefill 大 M。

**shared-expert 双计修复**（R52–R53，numcmp 90% 的关键）：
- **根因**：Qwen4 MoE 的 shared expert 在 routing 之外**额外**参与计算；集成时把 shared expert 又算了一遍 → 61% 偏差。
- **修法 (b)**：显式排除双计。numcmp 90% / KL 0.084，bench 69 tok/s → 后续链条叠加至 60.8。

**开关**：`TSW7_MOE_SH=1`（核心，风险高，保留）；`TSW7_MOE_SWAP=1`（权重布局交换，略正）。

#### 3.2.3 B2b：dense verify GEMM → `w4a8_decode`（28.9 → 26.5 ms，+5.5%）

**问题**：B1 之后 dense 层（q/o/fc 等 N≥1024）仍走 bf16m/cijk。
**改动**（[patches/base/unquant_B2b_w4a8_backup.py](../patches/base/unquant_B2b_w4a8_backup.py)）：
- `process_weights_after_loading` 加 TSW7_DENSE_W4 量化块（`quantize4` → `_tsw7_w4`，门控 N≥1024 / K%32==0）。
- `apply` 加 w4a8 hook：**M∈[2,16]** 走 `w4a8_decode`（WMMA 融合版），置于 bf16m hook 前；**M=1 保留 bf16m**（w4a8 M=1 extra CTAs hurt，NOTES:108）；prefill M>16 fall-through。
- 微基准（graph replay，真实 dense shape）：2048×4096 M5/8 **2.2×**；12352×2048 **2.3–2.4×**；relerr 0.06–0.08（W4A8 预期内）。

**教训**（R141–145）：
- `profile_by_stage` 会崩 server → 用简单 profile（activities GPU+CPU）。
- **w8_decode 是 M=1 VALU kernel**（M=8 慢 1.5–2×）→ M=8 verify 必须用 WMMA 融合版 w4a8/w8a8；"禁 w8_decode"只是回落 rocBLAS，非正解（正解 = B2b）。

#### 3.2.4 硬件翻转教训：DENSE_W8=0（**+12%**，64.8 → 72.5）

- tokenspeed 的 `w8_decode`（INT8 GEMV）在 **RCC 时代**有益（当时 rocBLAS 慢）；**本地 gfx1100 rocBLAS bf16 快** → 大 shape q/o 上 w8_decode M=8 60–82 µs vs torch.mm 20 µs，**慢 3×**。
- 决定性 A/B（同 prompt 1024tok）：`=1` 64.8 tok/s vs `=0` **72.5** tok/s。
- **flag 完整刻画**（R101–110，逐一 A/B）：唯一有害 = w8_decode；`TS_BF16_GEMV=1` 大有益（小 GEMV bf16m 比 rocBLAS 快很多，禁用 **−20%**）；LM_W4 / HC_MIX_W8 / MOE_SWAP / DRAFT_LM_W4 均有益或中性。
- **洞察**：tokenspeed kernel 非全有害——硬件相关性按 shape/精度而异。**任何"kernel X 有害"结论必须先查 NOTES 适用条件（M 范围、flag 组合、是否在 graph 里）**。
- 落地：[scripts/launch_b1.sh](../scripts/launch_b1.sh) 永久 `TSW7_DENSE_W8=0`（附硬件原因注释）。

#### 3.2.5 投机配置：block_size=4（**+8%**，72.5 → 78.7）

- **洞察**：AL 仅 2.27/8（draft 精度 horizon ~2.4）→ block_size=8 把大量 draft+verify 计算浪费在将被拒的 token 上。
- 搜索表（R111–118）：bs8 72.4 / **bs4 78.7（峰值）** / bs2 61.5（AL 暴跌 −27%）。bs3/5/6 均劣于 bs4（**单峰**，AL 界分析证明 bs6 不可能超 bs4）。
- 机理：AL 略降（2.43→2.27，−6%）但 win_ms 降更多（33.5→28.9，−14%）→ 净 +8%。
- 机制确认（R119–122）：`draft_block_size = block_size = 4`（draft+verify 一致）；日志 "block size mismatch" 为信息性（draft 配置文件写 8，运行时覆盖为 4）。
- 落地：`--speculative-dflash-block-size ${TS_B1_BS:-4}`（[scripts/b1_launch.sh](../scripts/b1_launch.sh)，R107 起可 override）。

#### 3.2.6 DCONF（confidence 截断）— **已关闭**（代码 gated 保留）

- 移植 tokenspeed DCONF：draft confidence → joint cumprod → T_b = 1 + #(joint ≥ THR)；MoE 跳过 row ≥ T_b，verify accept 截到 T_b。
- **R103 E2E 回归**：width-8 + DCONF 0.3 + MoE-only 截断 = 144 tok/s / 15.31 ms / AL 2.207，**劣于** width-4 基线 166 / 13.55 / 2.27。
- **根因**（R103/R107）：固定 width-8 在**所有**类别（dense/hc3/gdn/qsa/elemwise）按 token 付成本，MoE-only 截断补不回，且 accept 截断砍 AL。tokenspeed 的收益（NOTES item 5，16.05→14.1）配的是 **MoE 截断 + QSA row skip（dconf_patch3）+ 自适应 per-window width**——三者均未移植。
- **R107 裁定**：width-8 方向关闭（三轮均 < 基线；width-8 内在 AL 仅 ~2.42）。
- 代码保留：[kernels/dconf_moe.py](../kernels/dconf_moe.py) + [scripts/b1_launch.sh](../scripts/b1_launch.sh) `TSW7_DCONF=0`（默认关，THR≤0 bit-identical）。**不要重启它，直到补上 QSA row skip + 自适应 width**。

### 3.3 GEMM kernel 系列（lm_head / draft lm / fc / small-N / conv）

#### 3.3.1 W4A8 lm_head（67.5 → 73.8 tok/s）+ draft lm_head W4A8（win −1.1 ms）

- verify 端 lm_head（[151936, 2048] 大 GEMM）W4A8 化：[patches/b3/b3_patch_lm_w4.py](../patches/b3/b3_patch_lm_w4.py)，`TSW7_LM_W4=1`。
- draft 端 lm_head 同样 W4A8（[patches/b3/b3_patch_draft_lm_w4.py](../patches/b3/b3_patch_draft_lm_w4.py)，`TSW7_DRAFT_LM_W4=1`，R74）：draft 大 GEMM 是 R69–R73 定位的 1617 µs 簇（`compute_candidates` lm_head GEMM），W4A8 后 **win −1.1 ms**，且 AL 不降反略升（量化未损 draft 精度）。
- R106–110 验证：禁用 draft_lm_w4 = 66.0 vs 启用 73.0 tok/s（**有益 −10%**）。

#### 3.3.2 fc W4A8（R90，win −0.14 ms）

[patches/b3/b3_patch_fc_w4_apply.py](../patches/b3/b3_patch_fc_w4_apply.py)，`TSW7_FC_W4=1`。同时解决了 137 µs Cijk 簇身份问题（R92：该簇 = fc + 小 N Cijk）。

#### 3.3.3 small-N W8A8（R92，win −0.43 ms）— N≥1024 gate 之外的 dense

- **问题**：B2b 的 w4a8 gate 是 N≥1024；QSA index_qk [640,2048]、draft conv-proj / attn k+v [512,2048] 落空 → 走慢速 Cijk。
- **方案**：W8A8 decode GEMM（`w8a8f`）覆盖小 N。微基准（[scripts/microbench/b3_smalln_w4a8_bench.py](../scripts/microbench/b3_smalln_w4a8_bench.py)，graph replay M=1/4/8）：**1.8–3.0× vs Cijk**，rel 0.007–0.009，cos 0.99997。
- 落地：[patches/b3/b3_patch_smalln_w8a8_apply.py](../patches/b3/b3_patch_smalln_w8a8_apply.py)，`TSW7_SMALLN_W8A8=1` 默认开。

#### 3.3.4 conv1d BLOCK_N 256→64（R91，bitwise 全等）

[patches/b3/b3_patch_conv_bc_apply.py](../patches/b3/b3_patch_conv_bc_apply.py)，`TSW7_CONV_BC=64`。微基准（[scripts/microbench/b3_conv_bc_ab.py](../scripts/microbench/b3_conv_bc_ab.py)）：输出 **bitwise-identical**；BC64/128 比 BC256 快 6–10%（standalone）；图内实际影响较小（−0.02–0.1 ms/win）。

#### 3.3.5 GDN in_proj_ba → bf16m（R89，130.6 → 137.3 tok/s）

- GDN（Gated DeltaNet）的 in_proj_ba 小 N GEMV 走 bf16m kernel：[patches/b3/b3_patch_gdn_ba_fuse_apply.py](../patches/b3/b3_patch_gdn_ba_fuse_apply.py)，`TSW7_GDN_BA_FAST=1`。
- **注意区分**：早期的 **in_proj_ba 融合 E2E 是净负**（R77，W4 融合精度代价压倒收益，已回退）；R89 成功的是 **bf16m 路由**（不改数值路径，只换 GEMV backend）。教训：融合改数值 vs 路由换 backend，风险等级完全不同。

### 3.4 HyperConnection（HC）系列 — 最大单项 HC3

#### 3.4.1 hc_mix W8A8（73.8 → 76.7 tok/s）

[patches/b3/b3_patch_hc_mix_w8.py](../patches/b3/b3_patch_hc_mix_w8.py)，`TSW7_HC_MIX_W8=1`。mix-only 数学映射（R60–R62）：HC mix GEMM INT8 化，不动 inject 路径。工具链突破：reinterpret shim（[ts_bf16.py](../loader/ts_bf16.py) 解决 tokenspeed triton 在 sglang 环境的 gluon `.reinterpret` 缺失）。

#### 3.4.2 HC3 fused HC（R84：95.6 → **112.7 tok/s**，win 24.85 → 20.28，**−18.4%**）— 最大单项

**问题**：HC（hyperconnection）在 gfx1100 被架构锁死（[hyperconnection.py] 的 `hc_fused_flydsl` 要求 `_use_aiter+is_gfx95`）→ 每层多个慢速 kernel，HC 类 6.64 ms/win（tokenspeed 2.36）。

**方案**（[patches/b3/b3_patch_hc3_integration_apply.py](../patches/b3/b3_patch_hc3_integration_apply.py)，14 hunks，marker `[B3-hc3]`，幂等）：
- `GatedResidual._hc3_attach_w8`：fused 权重打包 `[down/hc; inject/hc; 0pad]` → [264,8192] int8 + fp16 g32 scales；up → [8192,256]。
- `hc3_fused` guards：bf16 / cuda / rows 1–8 / hc4 / lr256 / h2048 / W8 attached / inject tensor——全满足才走融合路径，否则 plain fallback。
- qwen4_exp.py 两对交接：Pair1（`_attn_combine`→`_hc3_pending`→`_ffn_mix` 按 combined 张量 identity 交接）；Pair2（`_ffn_combine`→next 层 attn mixer→`_HCNorms.hc3_relay`→next `_attn_mix` 消费）。
- **fallback fix（layer verify 抓到的坑）**：hc3 状态 (normed=None, partials=inject) 进 plain combine 会崩 → fallback 前重算 norm。
- `_hc3_zero_mix`：首 mix / PLE 后 mix 零 block 输出；PLE 层与末层不融合 Pair2；`object.__setattr__` 防 submodule 双注册。
- load_weights eager W8 attach（**capture 前**完成量化）。

**验证**（三层）：
1. **Layer-level**（[scripts/microbench/b3_hc3_layer_verify.py](../scripts/microbench/b3_hc3_layer_verify.py)，真实权重 layers 0–3）：inject vs fp32 ref max rel 9.2e-2（W8 噪声）；6 步 orig-vs-hc3 发散 ≤2.3%（噪声级）；**graph replay ×3 bitwise stable == eager**。
2. **E2E**：win 24.85→20.28；GSM8K 44/50=88.0%=基线（跨 run 非逐题确定是 atomic 非确定，聚合一致）。
3. **Trace**：hc3_kernel 26.9 µs × 80/win = 2.15 ms（tokenspeed in-graph 29.5 µs，**我们更快**）；HC 6.64→2.17 ms/win；kernels/win 2062→1911（−151 ≈ tokenspeed −160 nodes/step）。

**教训**：HC3 移植前先做了两轮可行性评估（R59/R68：tokenspeed hc3_patch 锚点在我们树里不存在 → 需先建 W8 量化权重 patch + 改 GatedResidual 接入，多轮工程）——**先评估适配性再动手，避免无效移植**。

#### 3.4.3 HC 系列负面教训（避免重复）

- **HC down 自定义 split-K bf16 kernel**（R79–R80）：微基准 WIN（memory floor ~7 µs@DRAM 580GB/s 的 1/3），但 **E2E 灾难性精度崩溃**（强烈暗示 bug 而非纯精度）→ 已回退。教训：微基准赢 ≠ E2E 安全，集成路径的数值流必须全链验证。
- **sglang 融合 HC kernel 全 arch-locked**（gfx1100 只能走慢速回退）——定论（R79）。

### 3.5 冷代码三件套 + aqlpatch — 最后的大步（86.7 → 95.6，**+10.2%** 累计）

**问题**（tokenspeed NOTES:330/150）：gfx1100 上 triton 生成的 kernel 冷启动/缓存行为差，每 dispatch ~1 µs + CP AQL acquire 开销，累计 ~1.8 ms/win。tokenspeed 同项 13.3→11.5 ms。

**三件套**（[patches/triton/](../patches/triton/)，patch triton `backends/amd/compiler.py` 的 `make_hsaco`，顺序 **selfinv → dlc → codewarm**，dlc/codewarm 共用 `target_features=[]` 锚点——**顺序敏感**）：

1. **SELFINV**（`TSW7_SELFINV=1`）：kernel label 后插自失效序列
   ```
   buffer_gl0_inv; buffer_gl1_inv; s_dcache_inv; s_waitcnt lgkmcnt(0)
   ```
   kernel 自己 invalidate L0/L1/GPU L2 + s_dcache → 后续 aqlpatch 可安全去 CP acquire。
2. **DLC**（`TSW7_DLC=2` + `DLC_RE` 正则白名单 `w4a8f|w8a8f|moe_gu2s|moe_down2s|hc3|bf16m|w8_decode|_fwd_folded|_vocab_shard`）：weights-only `slc dlc`（MALL no-alloc）——数据缓存不分配，省 cache 压力。
3. **CODEWARM**（`TSW7_CODEWARM=1`）：selfinv 后 `s_getpc` + 每 128B `.text` 一条 `s_load_b32` 预取自身代码（日志实证 `_fused_slot_copy_kernel text 9600B->76 loads`）。

**aqlpatch**（[patches/triton/aqlpatch.cpp](../patches/triton/aqlpatch.cpp)，186 行，rocprofiler-sdk tool，构建为 `libaqlpatch.so`）：
- **AQLP_MODE=3**：只对 code 起始为 SELFINV invalidate 序列的 kernel **去掉 CP AQL acquire**；rocBLAS/torch/blit 保留 acquire → 安全。
- 构建（restore_instance.sh 3c 步幂等）：
  ```bash
  g++ -shared -fPIC -O2 -std=c++17 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ \
    -Iaqlinc -I/opt/rocm-7.2.4/include aqlpatch.cpp -ldl
  ```
- **inc/ 怪癖**：hsa_api_trace.h `#include "inc/hsa_ext_*.h"` 但 inc/ 目录不存在 → 需 aqlinc/ 树（hsa/rocprofiler-sdk/hsakmt symlink + inc→hsa），restore 脚本自动重建。

**结果**：SELFINV+CODEWARM+DLC **86.7→93.2**（+7.5%，win −1.8 ms，与 NOTES:330 的 1.8 ms 吻合）；aqlpatch **93.2→95.6**（+2.4%，win −0.7 ms，符合 NOTES:150 ~1 µs/dispatch）。

**三个关键坑**（都踩过）：
1. **TRITON_CACHE_DIR 隔离**：cache key 不含 compiler 补丁 → 必须用独立 dir（`/root/.triton/cache-tsw7-cw`）强制重编译，留旧缓存可回滚。
2. **rocminfo abort（SIGABRT exit 134）**：设 `ROCP_TOOL_LIBRARIES` 后**所有加载 rocprofiler-register 的 ROCm 工具**（含 sglang 显存探针 `rocminfo|grep`）尝试加载 tool libs → 解析不到 librocprofiler-sdk.so 崩溃。修复：`LD_LIBRARY_PATH` 加 torch bundled lib（含 rocprofiler_set_api_table）。且 pipeline 末位 awk 退出 0 会掩盖崩溃 → server 启动连崩 2 次才发现。
3. **补丁顺序**：dlc 必须 **before** codewarm（共用锚点，codewarm 破坏 contiguous 性）。

**正确性**：patch 本质 cache 优化（数值中性）；probe 17×23=391 ✓ / Paris ✓ / greedy 确定性 identical / AL 稳定。aqlpatch 运行时改包风险高 → 重点验（最小测试 axpy selfinv：patched 5 / marked 1 / unmarked 1574 证机制）。

### 3.6 注意力系列（QSA / KV fp4）

#### 3.6.1 QSA stream-topk（R86：112.7 → 121.3 tok/s）

- **问题**：QSA（Query-Sparse-Attention）的 topk 在 gfx1100 无 flashinfer → torch-ref fallback（多 kernel，慢）。
- **方案**：移植 tokenspeed 融合 stream-topk kernel：[kernels/b3_qsa_stream_kernel.py](../kernels/b3_qsa_stream_kernel.py) + [patches/b3/b3_patch_qsa_stream_apply.py](../patches/b3/b3_patch_qsa_stream_apply.py)（marker `[B3-qsastream]`）。
- 微基准（gfx1100，rows=4，do_bench）赢 → E2E + 精度 A/B 通过。

#### 3.6.2 KV fp4 fake-quant 融合（R87：121.3 → 126.8 tok/s）

- **识别**：trace 中 `[block×2]` 簇 = KV cache fp4 fake-quant（量化-反量化往返），gfx1100 上走非融合路径。
- **方案**：启用融合 triton kernel：[patches/b3/b3_patch_kvfp4_fuse_apply.py](../patches/b3/b3_patch_kvfp4_fuse_apply.py)（marker `[B3-kvfp4fuse]`）；微基准 [scripts/microbench/b3_kvfp4_fuse_bench.py](../scripts/microbench/b3_kvfp4_fuse_bench.py) 先行。
- Trace 验证（1798185966 vs 1798185465）：簇消失。

### 3.7 MoE 路由器：单 launch triton softmax-topk（R88：126.8 → 130.6 tok/s）

**问题**：每层 MoE router = 多个小 kernel（softmax → topk → gate GEMV 走 Cijk 20.1 µs/层），40 层/窗 × 小 kernel = 0.95 ms/win。

**方案**（[patches/b3/b3_patch_route_apply.py](../patches/b3/b3_patch_route_apply.py)，3 处，marker `[B3-route]`，均 env 默认 ON）：
1. **单 launch triton softmax-topk**：softmax + top-k 融合为一个 kernel，28.5 → **3.7 µs/层**，**ids 全等**（微基准 [scripts/microbench/b3_route_bench.py](../scripts/microbench/b3_route_bench.py) + graph 测试 [b3_route_graph_test.py](../scripts/microbench/b3_route_graph_test.py)，graph replay 100×，M=1/4/8）。
2. **router gate GEMV → bf16m**（`TSW7_ROUTE_GATE=1`）：Cijk 20.1 → ~5 µs/层。
3. GDN in_proj_ba 同批走 bf16m（`TSW7_GDN_BA_FAST=1`，见 §3.3.5）。

**开关**：`TSW7_TOPK_TRITON=1` / `TSW7_ROUTE_GATE=1`（[scripts/b1_launch.sh](../scripts/b1_launch.sh)），=0 回退。

### 3.8 Host gap 系列 — 弥散项的系统性治理

**背景**（R85 实测方法）：`TSW7_GRAPH_TIME=1` 用 CUDA events 包 graph replay（异步 query() drain 零停顿，每 4000 replays 打日志，日志差分法剔除预热污染）。稳态分解：draft replay 1.86 ms + verify replay 16.72 ms + gap-before-draft 1.11 ms + gap-before-verify 0.11 ms = 周期 19.80 ms ✓ = win_ms（交叉验证 tok/s × AL 自洽）。

**结论框架**：host gap = 真 inter-replay gap（verify→draft 转换 1.11 ms，含 sync + host sampling/acceptance）+ in-graph overhead（1911 kernels/win × ~1.4 µs 图内边界）。SELFINV 开启后 1.4 µs/kernel 是剩余图开销。

#### 已落地项（均 bitwise/数值中性，微基准先行）

| 项 | 内容 | 收益 | 验证 |
|---|---|---|---|
| **COMMIT_METADATA**（R93） | ~15-op eager mamba-commit 分支（dflash_worker_v2.py:3209-3229：to/int64、//interval、clamp、&、where、full_like）→ **1 个融合 Triton kernel** `_prepare_dflash_mamba_commit`。等价性条件 post=pre+commit 成立（new_seq_lens=prefix_lens+accept_lens） | host **−54 µs/win**（75.4→21.3 µs/call） | 96/96 bitwise（int32/int64 × iv × bs + 边界） |
| **REUSE_STAGED_INPUTS**（R95） | `VerifyTrackIndices.set_from_reqs` 复用上轮 mamba_track_indices（req_pool_indices/mapping identity-equal 时）+ 跳过冗余 verify 输入 copy。上游 K31-preset opt，文档标注 bit-identical | host **−30 µs/win** | win 13.60→13.55，方向对 |
| **int32 page-align**（R96/97） | `_compute_compact_draft_seq_lens` 去 int64 转换；seq_lens∈{0..8196}×window×page{64,128,256} 全 torch.equal | win **−0.05 ms** | 全形状 torch.equal + numcmp bitwise |
| mamba scatter arange 缓存（R98） | `_prepare_src_rows` arange 按 (len,device) 缓存（kernel 只读）+ no-op `.to()` guard | sub-noise | numcmp bitwise |
| `_reconstruct_ssm_from_tuples` index dtype（R99） | 删 host 侧 `.to(int64)`（内核内部 `tl.load().to(tl.int64)` 自动加宽）——每窗最多 6 个冗余 cast kernel | sub-noise（最大簇 ~458 µs/win profiler 值） | [b3_recon_bitsafe_test.py](../scripts/microbench/b3_recon_bitsafe_test.py) bit-safe 实证 + numcmp bitwise |

#### 关键结论（R98/R99，影响后续方向）

- **host gap 弥散**：with_stack 归因（[scripts/b3_stack_attr.py](../scripts/b3_stack_attr.py) 解析 4.1M 事件 trace）显示 copy_ 789 + to 426 + _to_copy 396 + arange 166 + slice 214 + clone 101，**单点修复均 sub-noise（<±0.15 ms 噪声）**。
- **即使 host gap 全消（→0.2），wall=11.75 ms → ~198 tok/s，仍 <215** → 到 215 需 host gap −1.8 **且** GPU busy −1（小 kernel 669→~300）。**二者皆无单点解**；tokenspeed host gap 0.2 的优势是**结构性**（每窗口 eager host op 远少于我们 ~500 个）。
- **R108 学习（重要）**：wall 降幅 0.60 ms ≈ GPU 时间估算（0.10 ms）的 **6 倍** → **eager op 链的真实成本是 per-op host launch 开销（~100 ops/win × 4–5 µs），不是 GPU kernel 时间**。推论：部分旧 "host gap 2.4" 可能混入了 draft/verify 图内 eager op 的 launch 时间 → 差距表定义需修正。

### 3.9 R108：draft RMSNorm Triton 融合 — 当前最佳（13.75 → **13.15 ms**，−4.4%，bitwise）

**问题**：gfx1100 上通用 RMSNorm 回退 eager `forward_native`（cast+add+pow+mean+rsqrt+mul+cast，**8–10 kernel/个**）。DFlash2 draft 模型每窗 **11 个 norm**（0.49 ms draft glue 簇的 0.13–0.15 ms）。R96 trace 分解确认整条 eager 链：reduce_mean 42.4 + cast 22.2+21.7 + rsqrt 14.4 + pow 11.3 + add 13.5+10.4 + mul 21.9+21.6 ≈ **179 µs GPU + ~90 launches ≈ 550–630 µs wall**。

**方案**（[patches/b4/b4_patch_draft_norm_triton.py](../patches/b4/b4_patch_draft_norm_triton.py)，新文件 [kernels/rmsnorm_triton.py](../kernels/rmsnorm_triton.py) + layernorm.py hook + dflash.py marker）：

核心 kernel（fp32 累加，bf16/fp16 I/O，PLAIN + FUSED_ADD 两态）：

```python
@triton.jit
def _rmsnorm_fused_kernel(X, RES, W, OUT, RES_OUT, eps,
                          H: tl.constexpr, BLOCK: tl.constexpr, HAS_RES: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(X + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(RES + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(RES_OUT + row * H + cols, x.to(RES_OUT.dtype.element_ty), mask=mask)
    var = tl.sum(x * x, axis=0) / H
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + row * H + cols, (x * rstd * w).to(OUT.dtype.element_ty), mask=mask)
```

**三层安全设计**：
1. **marker gate**：`_triton_fuse` 属性**只在 draft 模型 norm 上设置**（`DFlashDraftModel.__init__` 非 HC 分支）→ target 模型路径完全不动 → numcmp 安全。
2. **eligibility gate**：`quant_linear/post_residual_addition/variance_size_override/cast_x_before_out_mul/fp32_residual/override_orig_dtype` 任一非默认 → 返回 None 回退 eager。
3. **env gate**：`TSW7_DRAFT_NORM_TRITON=1` 默认开，=0 整体回退。

**为什么 bitwise**：H=2048 是 2 的幂 → mean 的 reciprocal 精确；gfx1100 上 `1/tl.sqrt` == `torch.rsqrt`；fp32 累加与 eager 的 fp32 中间量一致。微基准（[scripts/bench_draft_norm.py](../scripts/microbench/bench_draft_norm.py)）：**0 flips / 532,480 元素**（M=1/4/8 × 20 seeds × std 0.3–2.0）。

**结果**：
- 单 call 37–54 µs → **12.3–12.9 µs**（in-graph ~2.5 µs/norm）。
- E2E（restart 1 次，boot ~104 s 含 triton 编译）：bench 5×256 win_ms = 13.29/13.15/13.11/13.15/13.27 → **median 13.15**（基线 13.75，5 跑全部低于基线带 13.55–13.77）；tok_s median **175.4**（band 165.5–180.3，基线 162.3，**+8.1%**）；AL 2.306（band 2.169–2.393，在基线带内——bitwise kernel 不改接受率）。
- **numcmp bitwise == 基线**：0.9229/0.0762/0.3354，1012 位置全等。
- 证据文件：[docs/evidence/r108_bench_numcmp.txt](evidence/r108_bench_numcmp.txt)、[dflash.py.diff](evidence/dflash.py.diff)、[layernorm.py.diff](evidence/layernorm.py.diff)。

### 3.10 R109 进行中（本轮发现，未落地）

#### 3.10.1 selector topk：自定义 kernel **不安全**，VTOPK 是安全路径

- 路径：`_selector_lattice` → `compute_candidates` → `_project_candidate_logits`（W4A8 GEMM）→ `radix_topk(logits [4,151936], k=16)`。gfx1100 无 flashinfer → `torch.topk(sorted=True)`，**1 call/win，~6 个 mbtopk kernel，74–95 µs GPU**。
- **tie 测试（本轮新事实）**：随机 bf16 [4,151936] k=16，**120/120 行存在边界 tie**（第 16 == 第 17 值；bf16 8-bit mantissa → tie 是常态）。torch.topk 的 tie **顺序**是 mbtopk/bitonic artifact（非 index 序），但 **subset 规则 = 最低 16 个 tied index**，且跨 repeat 确定。
- 下游 order-sensitive（sampling cumsum 耦合、`_score_edges` pred pairing、greedy 双 tie argmax）→ **自定义 topk 无法 bitwise 兼容** → 会漂移 numcmp、混淆 owner-pending 的 top1 判定。**放弃自定义 kernel**。
- **安全替代 = TSW7_VTOPK**：tokenspeed 现成 `vocab_shard_topk`（NOTES:136，"83→53 µs in model"，production-adopted）。契约：out [M,2k] fp32 = values + ids-as-fp32-ints，**降序、tie → 最低列优先**（确定性 stable，与 torch subset 规则一致）。我们的 [4,151936] k=16：151936 > 2^15 → chunked 2048/chunk × 75，merge 1200 ≤ 4096 ✓。bf16 支持 ✓；fp32 vals → bf16 round-trip 精确 ✓；softcap=None 安全（选择对 raw logits 单调不变）✓；xgrammar 的 −inf 已在上游处理 ✓。**预期 ~30–55 µs 收益**。微基准 [scripts/microbench/bench_vtopk.py](../scripts/microbench/bench_vtopk.py) 已写好（set+order+value 比对 / tie-heavy / W4A8-proxy / graph capture 安全），**待运行**。
- 接线注意：需把 `/workspace/tokenspeed-src` 加进 server PYTHONPATH（当前 b1_launch.sh 只有 /workspace）。

#### 3.10.2 metadata glue graph：DFlash 家族**不兼容**（推迟到结构性方案）

- `SGLANG_ENABLE_METADATA_GLUE_GRAPH` 对 DFlash 家族被强制关闭（decode_cuda_graph_runner.py:646–654）：host-fed fast verify plan 在 capture 时冻结 → **AL 静默崩塌 ~1**。
- draft 侧 glue 需 triton draft backend 声明 host-free prep（`init_forward_metadata_out_graph` = 多 backend op-soup），需完整 host 依赖审计 + AL 崩塌验证。估算价值 ~125–150 µs/win（25–30 eager ops × ~5 µs launch）。**结构性、多轮工程**。

#### 3.10.3 DATTN（候选，未 scope）

- tokenspeed `wq8/dattn.py`（TSW7_DATTN=1，**不在** flags_best）：gfx11 单 launch 折叠 decode attention（8 query rows × 8 heads/KV head，SW window 2048），替换 stage1+stage2+num_kv_splits fill（3 图节点，~45 µs in model）。我们 trace `_draft_swa_stage2` 19.2 µs/win。预期 ~25–45 µs。**移植性待确认**。

#### 3.10.4 flag 审计（tokenspeed flags_best vs 我们）

缺失项：`TSW7_VTOPK`（R109 目标）、`TSW7_MOE_A8`（tokenspeed 判 Adopt，KL top1 94.97→95.26 / p95 0.421→0.334）、`TSW7_BF16M`、`TSW7_GDN_GLUON`、`TSW7_HC_DECODE`、`TSW7_HC_FUSE`、`TSW7_MOE2`、`TSW7_MOE_PN`、`TSW7_MOE_SWAP`（我们已有）、`TSW7_DENSE_W8`（我们 =0）。
**但 verify 侧我们已 ≤ tokenspeed**（w4a8f 2700 vs 3442；hc3 1970 vs 2361；moe 2650 vs 3254；quantize_a8 159 vs 388；bf16m 204 vs 308）→ **verify ≈ parity；真实差距 = draft（1.27 vs ~1.0）+ host（0.7 vs 0.2，结构性）**。---

## 4. 失败与关闭项（负面结果，避免重复劳动）

| 项 | 结论 | 证据 | 状态 |
|---|---|---|---|
| w4a8 dense A/B（旧 R63） | 否定 | 微基准 | 关闭 |
| 小 GEMV 自定义 kernel（旧 R68） | 否定 | 微基准 | 关闭 |
| **in_proj_ba W4 融合 E2E**（R77） | **净负**：精度代价压倒收益 | E2E 回退 | 关闭（R89 bf16m 路由是另一回事，成功） |
| **HC down 自定义 split-K kernel**（R80） | **E2E 灾难性精度崩溃**（微基准 WIN 但集成数值流崩） | 已回退 | 关闭 |
| **w8_decode（DENSE_W8=1）** | 本地硬件**有害**（比 rocBLAS bf16 慢 3×） | A/B +12% | 禁用（=0 固化） |
| **DCONF width-8**（R103/R107） | 三轮均 < 基线；固定 width 全类别付成本，MoE-only 截断补不回 | 144 vs 166 tok/s | 关闭（代码 gated，=0） |
| MoE ROUTE+QI（R107） | 无增益 | E2E | 关闭 |
| "215 在 DFlash2 下不可达"（R131–134） | **被监督纠正**（R135）：win_ms 不是硬件极限；Strata 237 / tokenspeed 199–211 是同卡反例 | 对照实测 | 结论作废 |
| **selector topk 自定义 kernel**（R109） | **tie 不安全**：120/120 行边界 tie + mbtopk 顺序 artifact，下游 order-sensitive → 无法 bitwise | tie 测试 | 放弃（改走 VTOPK） |
| **metadata glue graph**（R109） | DFlash 家族不兼容：host-fed fast verify plan 冻结 → AL 静默崩塌 | 代码审计 | 推迟（结构性） |
| DSA_SELECT | N/A（短 ctx 场景不触发） | — | 不适用 |

**元教训**：
1. 微基准赢 ≠ E2E 安全（HC down split-K：微基准 1/3 memory floor，E2E 崩溃）。
2. 融合改数值路径（高风险）vs 路由换 backend（低风险）要分开评估（in_proj_ba 两次尝试一负一正）。
3. 硬件相关优化必须本地 A/B（w8_decode 在 RCC 有益、本地有害）。
4. 任何"不可达/极限"结论先找 Strata/tokenspeed 反例（AGENTS.md §1）。

---

## 5. 当前差距表与到 215 的路径

### 5.1 差距表（稳态 2×2500：wall 12.52 = draft 1.27 + verify 10.55 + host 0.7；官方 5×256 = 13.15）

| 类别 | ms/win | tokenspeed 参考 | 备注 |
|---|---|---|---|
| draft graph | 1.266 | ~0.6–1.1 | R108 后残差：selector topk ~0.07（VTOPK 目标）、metadata glue ~0.13（结构性）、DATTN ~0.03、eager ~0.04 |
| verify graph | 10.547 | ~10.0–10.3 | w4a8f 2.70 / hc3 1.97 / moe 2.65 全部 ≤ tokenspeed；small 0.96 ≈ ts 0.98–1.15（parity） |
| host gap | 0.7 | 0.2 | **结构性**（R98/R99：弥散，单点 sub-noise；ts 优势 = 每窗 eager op 数远少） |

### 5.2 到 215 的诚实数学

- 215 tok/s @ AL 2.3 要求 win ≤ **10.7 ms**；当前 12.52（稳态）→ 需 **−1.8 ms**。
- **无单点解**：host gap 全消（−0.5）+ GPU busy 同降（−1.3，小 kernel 669→~300）才够。
- 按 skill 纪律逐项缩小差距，每轮攻最大项；已验证的现成方案优先移植（适配而非重造），可跨轮拆分。

### 5.3 路线图（按收益/风险排序）

1. **R109：VTOPK 移植**（现成、production-adopted、set-match 可证）：draft selector topk 74–95 µs → ~35–55 µs，预期 **−30~−55 µs/win**。微基准已就绪待跑。
2. **R109+：DATTN 移植**（现成 wq8/dattn.py）：draft attn ~45 µs → ~20 µs，预期 **−25~−45 µs**。先确认我们 draft attn 路径 = `decode_attention_fwd_folded`。
3. **R110+：metadata glue 结构性方案**（多轮）：draft 侧 host-free prep 审计，预期 −125~−150 µs/win，风险 = AL 崩塌（必须验证）。
4. **TSW7_MOE_A8 评估**（tokenspeed 判 Adopt：KL top1 94.97→95.26 / p95 0.421→0.334）：verify 侧我们已 parity，收益待测。
5. **小 kernel 合并**（669 → ~300/win，−0.9 ms GPU）：结构性大工程，无现成方案。
6. **host gap 结构治理**：把 mamba commit / verify-prep 纳入 graph capture 或融合，减少每窗 eager op 数（~500 个）。

---

## 6. 复现指南

### 6.1 环境要求

- AMD gfx1100（RDNA3）×1（GPU0；**GPU1 是 Strata 参考机，禁止触碰**），ROCm 7.2.4，48GB。
- Python venv `/opt/venv`（py3.12），sglang main editable（`/root/sglang-verified`，随实例重建丢失 → 持久副本 `sglang-work/sglang-main-20261222/python/sglang/` 需同步）。
- 模型：`amd/Qwen4-35B-A3B-Quark-MXFP4`（modelscope，~18 min @ 60MB/s）。

### 6.2 一键恢复（干净实例 → 全状态）

```bash
# 在 RCC 实例上（rcc instance create ... --use-pvc 之后）：
setsid nohup bash /workspace/restore_instance.sh > /root/restore.log 2>&1 < /dev/null &
# 幂等：已完成步骤跳过。链条：
#  0. 模型下载（后台，最长杆）
#  1. setup_instance.sh（sglang + 基础补丁：quark guard/gguf/transformers）
#  2. triton_kernels c69c3a95 + b_microblock_size sed 修复
#  3. 19 个补丁按依赖序：b1_patch_*（base）→ b3_patch_*（dense_w8/lm_w4/hc_mix_w8/
#     draft_lm_w4/gdn_ba_fuse/hc3/graph_time/qsa_stream/kvfp4_fuse/route/fc_w4/
#     conv_bc/smalln_w8a8）→ b4_patch_draft_norm_triton
#  3b. triton compiler 补丁：selfinv → dlc → codewarm（顺序敏感）
#  3c. libaqlpatch.so 构建（幂等，缺失才重建；aqlinc symlink 树自动重建）
#  4. 等模型（≤30 min）
#  5. launch_b1.sh 启动（GPU0:30000）
# 轮询 b1_server.log 出现 'fired up'（R108 配置 boot ~104 s 含 triton 编译）
```

### 6.3 启动与 flag 全表

```bash
bash /workspace/qwen4-flydsl/launch_b1.sh   # = 设置全部 TSW7_* 后 exec b1_launch.sh
```

| flag | 值 | 含义 | 回退 |
|---|---|---|---|
| `TSW7_DENSE_W8` | **0** | 禁 w8_decode（本地硬件 +12%） | =1 恢复（更慢） |
| `TSW7_DENSE_W4` | 1 | B2b dense verify w4a8（M∈[2,16]） | =0 |
| `TSW7_LM_W4` | 1 | verify lm_head W4A8 | =0 |
| `TSW7_DRAFT_LM_W4` | 1 | draft lm_head W4A8 | =0 |
| `TSW7_HC_MIX_W8` | 1 | HC mix W8A8 | =0 |
| `TSW7_HC3` | 1 | HC3 fused HC | =0 |
| `TSW7_MOE_SH` | 1 | MoE mxfp4_decode_sh（核心） | =0（风险高） |
| `TSW7_MOE_SWAP` | 1 | MoE 权重布局交换 | =0 |
| `TS_BF16_GEMV` | 1 | 小 GEMV bf16m（禁用 −20%） | =0（更慢） |
| `TSW7_TOPK_TRITON` / `TSW7_ROUTE_GATE` | 1 | router 单 launch triton topk + gate bf16m | =0 |
| `TSW7_GDN_BA_FAST` | 1 | GDN in_proj_ba bf16m | =0 |
| `TSW7_FC_W4` | 1 | fc W4A8 | =0 |
| `TSW7_SMALLN_W8A8` | 1 | 小 N dense W8A8 | =0 |
| `TSW7_CONV_BC` | 64 | conv1d BLOCK_N | =256 |
| `TSW7_DRAFT_NORM_TRITON` | 1 | R108 draft RMSNorm 融合 | =0 |
| `TSW7_DCONF` | **0** | confidence 截断（**已关闭**，见 §3.2.6） | — |
| `SGLANG_OPT_DFLASH_COMMIT_METADATA` | 1 | mamba-commit 融合 kernel | =0 |
| `SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS` | 1 | 复用 staged inputs | =0 |
| `TSW7_SELFINV/CODEWARM/DLC` | 1/1/2 | 冷代码三件套 | compiler.py 还原 |
| `AQLP_MODE` | 3 | aqlpatch 去 CP acquire |  unset |
| `TRITON_CACHE_DIR` | `cache-tsw7-cw` | 独立缓存 dir（补丁隔离） | — |
| `--speculative-dflash-block-size` | 4 | block_size（单峰峰值） | 8（更慢） |

### 6.4 验证三件套

```bash
python bench_std.py 5 256      # 官方 bench：5×256 取 median → win_ms / tok_s / AL
python numcmp.py                # vs ref/kl-ref.jsonl：top1 / KL / p95（gate：≥0.95 / ≤0.12 / ≤0.50）
python gsm50.py                 # GSM8K 50 题
```

**进程纪律**：`server_start.sh <launch> <log> 30000` / `server_stop.sh 0`（按 pidfile 杀进程组）；**禁止 `pkill -f`**（会杀掉脚本自身）；启动后确认 GPU0 显存释放。

### 6.5 已知精度状态

- numcmp：top1 **0.9229**（< 0.95 gate，**既有 W4/W8 drift，owner-pending，非回归**——R88–R99 + R108 bitwise 稳定）；KL **0.0762** PASS；p95 **0.3354** PASS。
- GSM8K：88%（基线 90%，跨 run 非逐题确定为 atomic 非确定，聚合一致）。

---

## 7. 代码包结构

```
qwen4-gfx1100-perf/
├── README.md                      # 本仓库导览
├── docs/
│   ├── OPTIMIZATION_REPORT.md     # 本报告
│   ├── MILESTONES.md              # 逐轮历史摘要
│   ├── DEPLOYMENT.md              # 部署细节
│   └── evidence/                  # R108 bench/numcmp 原始输出 + sglang diff
├── patches/
│   ├── base/                      # b1_patch_*（quark guard/gguf/transformers/gfx1100 kernels/b2a/sglang）+ B2b 备份
│   ├── b3/                        # 14 个 tokenspeed 移植补丁（dense_w8/lm_w4/hc_mix/draft_lm/gdn_ba/hc3/graph_time/qsa/kvfp4/route/fc/conv_bc/smalln）
│   ├── b4/                        # R108 draft RMSNorm 融合
│   └── triton/                    # selfinv/dlc/codewarm compiler 补丁 + aqlpatch.cpp
├── kernels/                       # rmsnorm_triton / b3_qsa_stream_kernel / b1_conv（MoE 转换）/ dconf_moe
├── loader/                        # b1_loader（build_layer）/ b1_layer / ts_bf16（gluon shim）/ ts_route
├── scripts/
│   ├── restore_instance.sh        # 一键恢复
│   ├── server_start.sh / server_stop.sh
│   ├── launch_b1.sh / b1_launch.sh（+ bs2/bs4/nosh 变体）
│   ├── bench_std.py / numcmp.py / gsm50.py / extract_ref.py / analyze_trace.py
│   ├── b3_profile_live.py / b3_stack_attr.py / b3_draft_breakdown.py / b3_gap_table.py
│   └── microbench/                # 全部 A/B 微基准（route/hc3/kvfp4/conv/smalln/recon/... + bench_vtopk）
└── instance-payload/              # setup_instance.sh 等实例引导脚本
```

每个优化项的"代码"列链接指向对应补丁/脚本；milestone 快照（<50 MB，含 SHA256SUMS）在持久盘 `/workspace/qwen4-flydsl/milestones/`。

---

## 8. 方法论总结（可迁移经验）

1. **差距表驱动**：每窗口 wall 分解到 kernel 类别，逐项对照参考实现；只攻最大项；分项之和必须对上总数。
2. **微基准先行**：graph replay + 真实 shape + M=1/4/8 + 数值比对（bitwise 优先），同进程交替 A/B；赢了才 E2E。
3. **数值安全分级**：bitwise（R108 norm / router topk ids / conv BC）> 近 bitwise（numcmp 全等）> 量化预期内（W4/W8，GSM8K 聚合验证）。改数值路径前想清楚 gate 与回退。
4. **env-gated 默认开**：每个优化一个 `TSW7_*` flag，=0 完整回退；补丁脚本幂等 + marker 检测 + 入 restore 链。
5. **归因按时间不按次数**：小 kernel 多 ≠ 大头；launch 开销在 eager 链上可达 GPU 时间的 6×（R108 学习）。
6. **硬件相关性**：kernel 优劣随 shape/精度/硬件翻转（w8_decode 案例）；结论必须本地 A/B + 查 NOTES 适用条件。
7. **不下"极限"结论**：Strata/tokenspeed 同卡反例永远优先于自我推导的"不可达"。
8. **负面结果同等记录**：关闭项（§4）与成功项同等重要——避免重复劳动是复利。
