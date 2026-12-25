# 依赖与复现环境（base image / plugin / 一键复现）

> 回答三个问题：**基础镜像是什么**（§1）、**plugin 在哪里**（§2）、**能不能一键复现**（§3–§4，含诚实的缺口清单 §5）。
> 配套：[OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md)（优化详解）、[MILESTONES.md](MILESTONES.md)（逐轮历史）。

## 1. 基础镜像与硬件

RCC 实例镜像（`rcc instance create ... --use-pvc` 提供的默认镜像），实测组件版本：

| 组件 | 版本 / 路径 | 说明 |
|---|---|---|
| OS | Ubuntu 24.04.4 LTS | 镜像自带 |
| GPU | AMD gfx1100（RDNA3，48GB）×2 | **GPU0 = 本工作（sglang）；GPU1 = strata 参考机，绝不动** |
| ROCm | 7.2.4（`/opt/rocm-7.2.4`） | 镜像自带 |
| Python | 3.12.3（`/opt/venv`） | 镜像自带 venv |
| torch | 2.14.1+rocm7.2 | 镜像自带 |
| triton | 3.9.0 | 镜像自带（ROCm 后端） |
| sglang（镜像内） | 0.0.0.dev0 editable | **被 setup 替换**，见 §2.1 |
| 模型 | `amd/Qwen4-35B-A3B-Quark-MXFP4`（ModelScope） | restore 自动下载（~18 min） |

在非 RCC 硬件复现时，需自行准备上表全部组件（OS + ROCm 7.2.4 + torch/triton 版本需一致，triton 3.9.0 的 AMD 后端行为与 SELFINV/DLC/CODEWARM 编译器补丁强相关）。

## 2. "Plugin" 指什么、在哪里（四层）

本栈没有单一的 "plugin"，而是四层可替换组件，每层的位置和来源如下：

### 2.1 sglang 源码树（被优化的主体）
- **来源**：`deps/sglang-main.tar.gz`（53MB，sglang main 2026-12-22 快照）。**无上游 git commit 可引用**（tarball 解包而来），tarball 本身即唯一 artifact，故随仓库分发。
- **部署**：`instance-payload/setup_instance.sh` 解包到 `/root/sglang-verified`（易失盘）并 `pip install -e`。
- **镜像自带 sglang 的处理**：镜像内是 editable 安装 + RDNA3 平台插件（`rc_sglang_defaults.pth`、`sglang_radeon_rdna3.pth`）。setup 会删除镜像 sglang 并 **disable 这两个 .pth 插件**（与 main 不兼容，本栈用自己的补丁）。

### 2.2 sglang 补丁（25 项优化的载体）
- **位置**：[patches/](../patches/)（`base/` 6 个 B1/B2 补丁、`b3/` 14 个、`b4/` 1 个、`triton/` 3 个编译器补丁 + `aqlpatch.cpp`）。
- **应用**：`scripts/restore_instance.sh` 按依赖顺序执行，全部 **marker 幂等**（重复执行自动跳过）。
- 运行时权威副本在 PVC `/workspace/qwen4-flydsl/`；仓库 `patches/` 是同步快照，restore 脚本 **repo 优先、PVC 回退**。

### 2.3 tokenspeed kernel 库（hook 调用的 kernel 后端）
- **位置**：`deps/tokenspeed_kernel_amd/`（9.6MB，AMD decode kernel：`w4a8_decode` / `w8_decode` / `w8a8_decode` / `bf16m_decode` / `hc3_decode` / `hc_mix_decode`）。
- **来源**：内部 tokenspeed 项目（**无上游 git**），故随仓库分发。
- **部署**：restore step 2b 将其 stage 到 `/workspace/tokenspeed_kernel_amd`；`scripts/b1_launch.sh` 通过 `PYTHONPATH=/workspace` 使其可 import。

### 2.4 tokenspeed_triton → triton import shim
- **位置**：`deps/_tokenspeed_shim.py` + site-packages 的 `zz_tokenspeed_shim.pth`（内容 `import _tokenspeed_shim`）。
- **作用**：vendor 的 `tokenspeed-triton` 在 sglang 进程内存在 dual-module 解析失败；shim 在解释器启动时把 `tokenspeed_triton.*` 全部别名到 vanilla `triton.*`（2026-12-25 验证：quantize_a8 + moe_shared_decode）。
- **部署**：restore step 2b 幂等安装（copy 到 site-packages + 写 .pth）。**此前无任何脚本安装它——这是本次审计发现并修复的复现缺口之一。**

## 3. 依赖总表

| 依赖 | 版本/来源 | 仓库位置 | 被谁使用 |
|---|---|---|---|
| sglang main | 2026-12-22 tarball（无 git） | `deps/sglang-main.tar.gz` | 全部补丁与运行 |
| tokenspeed_kernel_amd | 内部项目（无 git） | `deps/tokenspeed_kernel_amd/` | b1 loader + B3 补丁（6 个 decode kernel） |
| triton_kernels | c69c3a95（owner 提供 tgz） | `deps/triton_kernels-c69c3a95.tgz` | quark w4a4_mxfp4_moe 路径（restore 安装 + `b_microblock_size` sed 修复） |
| _tokenspeed_shim | 2026-12-25 | `deps/_tokenspeed_shim.py` | triton 编译器补丁、bf16m 路径 |
| tokenspeed_kernel（30MB 全量） | 内部（PVC only） | **未随包** | 仅 R109 VTOPK（`bench_vtopk.py`），未进生产 |
| numcmp 基准 | R108 基线 bench 输出 | `ref/kl-ref.jsonl` + `ref/prompts.jsonl` | `scripts/numcmp.py`（`REF=HERE/ref/kl-ref.jsonl`） |
| 模型权重 | ModelScope `amd/Qwen4-35B-A3B-Quark-MXFP4` | 不分发（~60GB） | server；restore 自动下载 |
| libaqlpatch.so | 运行时编译（g++ + ROCm headers） | 源码 `patches/triton/aqlpatch.cpp` | `b1_launch.sh` 经 `ROCP_TOOL_LIBRARIES` 加载（PVC 路径） |

## 4. 一键复现（干净 RCC 实例 + PVC）

```bash
rcc instance create <name> --use-pvc          # §1 基础镜像
bash /workspace/qwen4-gfx1100-perf/scripts/restore_instance.sh
# 完成后 GPU0:30000 起 server（~104s boot），验证：
#   /opt/venv/bin/python /workspace/qwen4-flydsl/bench_std.py   # win_ms/tok_s
#   /opt/venv/bin/python /workspace/qwen4-flydsl/numcmp.py      # 对照 ref/kl-ref.jsonl
```

restore 步骤（全部幂等）：模型下载 → sglang 树 + 基础补丁 → triton_kernels 安装 → **kernel 库 + shim 部署（step 2b，新增）** → 19 个 sglang 补丁 → 3 个 triton 编译器补丁（selfinv→dlc→codewarm，顺序敏感）→ aqlpatch.so 编译 → 启动 server。

**R108 验收基准**：官方 5×256 = 13.15 ms/win、175.4 tok/s、AL 2.306；numcmp 对 `ref/kl-ref.jsonl` **bitwise 全等**（top1 0.9229 为预存 owner-pending 项，KL 0.0762 / p95 0.3354 PASS）。

## 5. 诚实的缺口清单（不能一键的部分）

1. **模型权重**：~60GB，从 ModelScope 下载（restore 已自动化，但需网络与 ~18 min）。
2. **tokenspeed-src 全量源码**（含 tokenspeed runtime）：仅 R109 VTOPK 需要，未随包（30MB，目前只在 PVC `/workspace/tokenspeed-src/`）。
3. **基础镜像是 RCC 内部镜像**：换硬件/换云需按 §1 表自行搭建，triton 版本必须一致。
4. **libaqlpatch.so**：运行时编译（依赖 ROCm 7.2.4 headers 布局），不预编译分发。
5. **GPU1 strata 对照机**：本包只复现 gfx1100 工作负载本身；215 tok/s 的可达性论证依赖 Strata/tokenspeed 参考数据（见报告 §1.2），复现环境不需要 GPU1。