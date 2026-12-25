"""Plugin entry point (sglang.srt.plugins entry-point group).

sglang's ``load_plugins()`` calls ``register()`` early in every process (main,
engine core, workers) and then applies all registered hooks. We register the
TSW7 optimization hooks here. Every hook module is env-gated (TSW7_* flags,
default-on) so ``=0`` reverts to stock sglang behavior, matching the patch
chain's rollback semantics.

Migration is incremental: hook modules are added one group at a time as their
source patches are converted (see MIGRATION.md for the mapping and status).
"""


def register() -> None:
    """Entry point: register all TSW7 hooks. Idempotent (sglang guards double-load)."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # --- converted optimizations (landed, see MIGRATION.md) ---
    from tsw7_gfx1100.hooks import draft_norm

    draft_norm.register(HookRegistry, HookType)

    # --- migration targets (added per MIGRATION.md phase 2) ---
    # from tsw7_gfx1100.hooks import hc3          # b3_patch_hc3_integration_apply.py
    # from tsw7_gfx1100.hooks import moe_base     # b1_patch_* (MoE / bf16m / swap)
    # from tsw7_gfx1100.hooks import gemm_w4a8    # b3 lm/fc/smalln/draft_lm w4a8 family
    # from tsw7_gfx1100.hooks import attention    # qsa_stream + kvfp4_fuse
    # from tsw7_gfx1100.hooks import router_gdn   # route + gdn_ba
    # from tsw7_gfx1100.hooks import host_gap     # COMMIT_METADATA / REUSE / int32-align
    # from tsw7_gfx1100.hooks import flags        # DENSE_W8=0 / block_size / conv BC
    # from tsw7_gfx1100 import triton_patches     # SELFINV / CODEWARM / DLC (load-time)