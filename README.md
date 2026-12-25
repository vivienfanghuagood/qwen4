# qwen4-gfx1100-perf

Qwen4-35B-A3B 在单卡 AMD gfx1100（RDNA3, 48GB）上的推理加速代码包：sglang main + Quark MXFP4 + DFlash2 投机解码。

**当前最佳（R108, 2026-12-25）**：**175.4 tok/s / 13.15 ms/win / AL 2.306**，numcmp **bitwise == 基线**（top1 0.9229 / KL 0.0762 / p95 0.3354）。
参考：Strata 237 tok/s / 11.8 ms；tokenspeed 199–211 tok/s / 11.2–11.5 ms（同卡）。目标 ≥215 tok/s。

## 交付形态：plugin（迁移进行中）

全部优化以**单一可安装 plugin** 交付：[plugin/](plugin/)（`pip install ./plugin`，经 sglang 原生 `sglang.srt.plugins` entry point + `HookRegistry` 注入，不改 sglang 源码）。
转换进度、patch→hook 映射与验收计划见 [plugin/MIGRATION.md](plugin/MIGRATION.md)。当前生产实例仍为 patch 链形态（双轨，行为一致），Phase 3 一次 E2E 翻转到纯 plugin。

## 阅读顺序

1. **[docs/OPTIMIZATION_REPORT.md](docs/OPTIMIZATION_REPORT.md)** — 完整优化报告（24 项有效优化详解 + 应用方法 + 技术细节 + 失败项 + 复现指南）。
2. **[docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)** — 基础镜像 / plugin 四层位置 / 依赖总表 / 一键复现步骤与诚实缺口清单。
3. **[docs/MILESTONES.md](docs/MILESTONES.md)** — 逐轮历史摘要。
4. 代码：[patches/](patches/)（19 个 sglang 补丁 + triton compiler 补丁 + aqlpatch）、[kernels/](kernels/)、[loader/](loader/)、[scripts/](scripts/)（restore/bench/微基准）、[deps/](deps/)（sglang tarball + kernel 库 + shim + triton_kernels）、[ref/](ref/)（numcmp 基准）。

## 快速复现

```bash
# 干净 RCC 实例（ROCm 7.2.4 + /opt/venv）一键恢复：
setsid nohup bash restore_instance.sh > /root/restore.log 2>&1 < /dev/null &
# 轮询 b1_server.log 出现 'fired up'（~104 s）
# 验证：
python bench_std.py 5 256   # → win_ms / tok_s / AL
python numcmp.py            # → top1 / KL / p95
```

## 仓库结构

| 目录 | 内容 |
|---|---|
| [docs/](docs/) | 优化报告、里程碑、部署、R108 证据（bench/numcmp 输出 + sglang diff） |
| [patches/base/](patches/base/) | 基础补丁（sglang/quark guard/gguf/transformers/gfx1100 kernels/b2a/B2b） |
| [patches/b3/](patches/b3/) | 14 个 tokenspeed 移植补丁（lm_w4/hc_mix/hc3/qsa/kvfp4/route/fc/smalln/conv_bc/...） |
| [patches/b4/](patches/b4/) | R108 draft RMSNorm Triton 融合（当前最佳） |
| [patches/triton/](patches/triton/) | SELFINV/CODEWARM/DLC compiler 补丁 + aqlpatch.cpp |
| [kernels/](kernels/) | rmsnorm_triton / qsa_stream / b1_conv（MoE 转换）/ dconf_moe |
| [loader/](loader/) | b1_loader（权重加载）/ b1_layer / ts_bf16（gluon shim）/ ts_route |
| [scripts/](scripts/) | restore_instance.sh / server_start/stop / launch / bench_std / numcmp / gsm50 / trace 分析 |
| [scripts/microbench/](scripts/microbench/) | 全部 A/B 微基准（含 R109 待跑的 bench_vtopk.py） |
| [instance-payload/](instance-payload/) | 实例引导脚本 |

## 关键结论速览

- 最大单项：**HC3 fused HC**（+18.1%）、**冷代码三件套 + aqlpatch**（+10.2%）、**B2b w4a8 dense**（+5.5%）、**block_size=4**（+8%）、**禁 w8_decode**（+12%）、**R108 draft RMSNorm 融合**（+4.4%，bitwise）。
- 硬件翻转教训：w8_decode 在 RCC 有益、本地有害（rocBLAS bf16 快 3×）→ 任何 kernel 结论必须本地 A/B。
- host gap 是**结构性**的（弥散，单点 sub-noise）；eager op 链真实成本 = launch 开销 ≈ GPU 时间 ×6（R108 学习）。
- 到 215 需 win ≤10.7 ms @AL 2.3（现 12.52 稳态）：无单点解，路线图见报告 §5.3。

## 许可与来源

- sglang：main 分支（editable，补丁以幂等脚本形式应用，不 fork 主体）。
- tokenspeed 参考实现与 kernel 契约：`/workspace/tokenspeed-ref/NOTES.md`（移植清单来源，未随包分发）。
- 本报告所有数字来源：`bench_std.py`（官方 5×256 median）/ `numcmp.py` / trace 分析，详见各轮记录。