# tsw7-gfx1100 — sglang 优化 plugin（Qwen4-35B-A3B / gfx1100）

单一可安装 plugin，承载全部 25 项优化（R108 状态：13.15 ms/win、175.4 tok/s、AL 2.306、numcmp bitwise）。
通过 sglang 原生 plugin 框架（`sglang.srt.plugins` entry point + `HookRegistry`）注入，**不修改 sglang 源码**。

## 安装

```bash
pip install ./plugin            # 或 pip install -e ./plugin（开发）
# sglang 每个进程启动时自动发现并加载（load_plugins()）
```

## 开关（全部默认开，=0 回退 stock 行为）

`TSW7_DRAFT_NORM_TRITON`（R108，本包当前已转换）；其余优化开关随迁移逐项接入（见 [MIGRATION.md](MIGRATION.md) 映射表）：`TSW7_MOE_SH` / `TSW7_DENSE_W4` / `TSW7_LM_W4` / `TSW7_HC3` / `TSW7_DENSE_W8=0` / `--speculative-dflash-block-size 4` 等，完整表见 [../docs/OPTIMIZATION_REPORT.md](../docs/OPTIMIZATION_REPORT.md) §6.3。

## 状态

**迁移进行中（Phase 1/4）**：包骨架 + R108 draft-norm PoC 已落地；其余 24 项按 [MIGRATION.md](MIGRATION.md) 逐组转换并做单元等价验证，最终一次 E2E 翻转验收（pristine 树 + 纯 plugin，必须复现 bitwise numcmp 与 13.15 ms）。当前生产实例仍运行 patch 链形态（双轨，行为一致）。