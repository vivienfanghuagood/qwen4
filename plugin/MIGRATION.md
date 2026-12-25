# Patch → Plugin 迁移计划

**目标**：全部 25 项优化以单一可安装 plugin（`pip install plugin/`）交付，取代 19 个 sglang 源码 patch + 3 个 triton compiler patch + aqlpatch 散补丁。

**机制落点**（sglang main 原生支持，非自造）：
- 发现：setuptools entry-point group **`sglang.srt.plugins`**（`sglang/srt/plugins/__init__.py:load_plugins()`，每个进程早期执行，随后自动 `HookRegistry.apply_hooks()`）。
- 钩子：**`HookRegistry.register(dotted.path, fn, HookType)`**，`HookType` = BEFORE / AFTER / AROUND / **REPLACE**（整体替换函数或类）。
- 约束：`SGLANG_PLUGINS` 白名单可裁剪；plugin 函数在 engine 启动前执行，triton 编译惰性发生在首次 kernel launch，故 load-time 修改对 triton 也来得及（待逐 patch 验证）。

## 映射表（patch → plugin module → hook → 状态）

| # | 源 patch | plugin module | hook 形式 | 状态 |
|---|----------|---------------|-----------|------|
| 24 | b4_patch_draft_norm_triton.py（R108） | `hooks/draft_norm.py` + `kernels/draft_norm_kernel.py` | AROUND ×2（`RMSNorm.forward_native`；`DFlashDraftModel.__init__` 标记） | **PoC 已转换**，E2E 复验待做 |
| 11 | b3_patch_hc3_integration_apply.py（14 hunks） | `hooks/hc3.py` | REPLACE（HC mix/decode 方法）+ kernels  vendored | 待转换（最大单项，+18%） |
| 2,3,8 | b1_patch_sglang/sglang2/qwen2moe/gfx1100_kernels/b2a.py（MoE 基座 + bf16m + swap） | `hooks/moe_base.py` | REPLACE（MoE forward / 权重加载路径）+ `deps/tokenspeed_kernel_amd` 作为运行依赖 | 待转换 |
| 5,6,16,17 | b3 lm_w4 / draft_lm_w4 / fc_w4 / smalln_w8a8 | `hooks/gemm_w4a8.py` | REPLACE（对应 GEMM 调用点） | 待转换 |
| 12,13 | b3 qsa_stream / kvfp4_fuse | `hooks/attention.py` | REPLACE（QSA topk / KV 量化路径） | 待转换 |
| 14,15 | b3 route / gdn_ba_fuse | `hooks/router_gdn.py` | REPLACE（router softmax-topk / GDN in_proj） | 待转换 |
| 19,20,21 | COMMIT_METADATA / REUSE_STAGED_INPUTS / int32-align | `hooks/host_gap.py` | AROUND/REPLACE（scheduler/verify 输入路径） | 待转换 |
| 1,4,7,9,10,18,22,23 | bring-up 接线、B2b w4a8、hc_mix_w8、conv BC、DENSE_W8=0、block_size 等 | `hooks/flags.py` + `hooks/bringup.py` | 多数为 **env/参数默认值**（plugin load 时设 `os.environ` 默认 + server_args 钩子），少量 REPLACE | 待转换 |
| 9 配套 | selfinv/dlc/codewarm_patch.py（triton AMD backend） | `triton_patches.py` | **load-time monkey-patch** `triton.backends.amd.compiler` 方法（非 HookRegistry——triton 不在 sglang hook 域内）；若某 patch 无法方法级化 → 保留为 `tsw7-gfx1100 patch-triton` CLI 一次性步骤（文档化例外） | 待验证（最难部分） |
| 10 配套 | aqlpatch.cpp → libaqlpatch.so | `aqlpatch/`（源码 + 构建脚本） | install 时构建；launch 时经 `ROCP_TOOL_LIBRARIES` 加载（进程启动前 env，plugin 内无法自设） | 待打包 |

## 迁移阶段与验证

- **Phase 1（本次提交）**：包骨架 + entry point + R108 PoC（draft_norm）+ 本映射表。
- **Phase 2**：按上表逐组转换。每组转换后做**单元等价验证**：hook 生效后的函数输出 vs patch 形态输出，微基准 bitwise（复用 `scripts/microbench/`）。
- **Phase 3（一次 E2E 翻转）**：pristine sglang 树（`deps/sglang-main.tar.gz` 重解包，**不打任何 patch**）+ `pip install plugin/` + 模型/draft 下载 + 启动 → 必须复现 **13.15 ms/win、175.4 tok/s、AL 2.306、numcmp bitwise == `ref/kl-ref.jsonl`**。
- **Phase 4**：restore 链移除 patch 步骤（patch 脚本保留在仓库作参考/回退，直至 owner 签收）。

## 不变量（迁移全程）

1. 所有 hook **env-gated、默认开**（`TSW7_*=0` 完全回退 stock 行为）——与 patch 链回退语义一致。
2. 数值安全线不变：任何转换不得改变 numcmp bitwise 结果；GSM8K/KL 不回退。
3. GPU1（strata 对照机）全程不碰；E2E 验证只在 GPU0。
4. patch 链在 Phase 3 验收前保持可用（双轨）。