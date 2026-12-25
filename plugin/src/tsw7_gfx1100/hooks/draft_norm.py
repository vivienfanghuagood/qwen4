"""R108: fused Triton RMSNorm for DFlash draft-model norms.

Plugin conversion of ``b4_patch_draft_norm_triton.py`` (PoC for the patch ->
hook migration). The patch form wrote a kernel module into the sglang tree and
injected code at two anchors; the plugin form uses two HookRegistry hooks and
modifies no sglang source:

1. AROUND hook on ``sglang.srt.layers.layernorm.RMSNorm.forward_native``
   (patch anchor: LN_ANCHOR/LN_HOOK) — try the fused Triton kernel first,
   fall through to the original on any ineligible case (same gating logic,
   ``tsw7_maybe_fuse``, vendored verbatim in kernels/draft_norm_kernel.py).
2. AROUND hook on ``sglang.srt.models.dflash.DFlashDraftModel.__init__``
   (patch anchor: DF_ANCHOR/DF_NEW) — after construction, mark the draft
   norms with ``_triton_fuse = True`` (target model untouched -> numcmp-safe).

Env gate: ``TSW7_DRAFT_NORM_TRITON`` (default on; ``=0`` reverts to eager —
the gating check lives inside the vendored ``tsw7_maybe_fuse``).

Equivalence evidence (patch form, R108): microbench bitwise == forward_native
(0 flips / 532,480 elements; M=1/4/8, 20 seeds); E2E 13.75 -> 13.15 ms/win,
numcmp bitwise == baseline. Plugin-form E2E re-verification: pending (MIGRATION.md).
"""


def register(HookRegistry, HookType) -> None:
    from tsw7_gfx1100.kernels.draft_norm_kernel import tsw7_maybe_fuse

    def _around_forward_native(original_fn, *args, **kwargs):
        # forward_native(self, x, residual=None, post_residual_addition=None,
        #                quant_linear=None)
        self_, x = args[0], args[1]
        residual = args[2] if len(args) > 2 else kwargs.get("residual")
        post_residual_addition = (
            args[3] if len(args) > 3 else kwargs.get("post_residual_addition")
        )
        quant_linear = args[4] if len(args) > 4 else kwargs.get("quant_linear")
        fused = tsw7_maybe_fuse(self_, x, residual, post_residual_addition, quant_linear)
        if fused is not None:
            return fused
        return original_fn(*args, **kwargs)

    HookRegistry.register(
        "sglang.srt.layers.layernorm.RMSNorm.forward_native",
        _around_forward_native,
        HookType.AROUND,
    )

    def _around_dflash_init(original_fn, *args, **kwargs):
        out = original_fn(*args, **kwargs)
        model = args[0] if args else kwargs.get("self")
        _mark_draft_norms(model)
        return out

    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDraftModel.__init__",
        _around_dflash_init,
        HookType.AROUND,
    )


def _mark_draft_norms(model) -> None:
    """Mirror of the patch's DF_NEW block: mark draft norms for fusion.

    Runs on every DFlashDraftModel construction (the patch injected the same
    block into __init__). The runtime eligibility gate (env flag, dtype,
    shape, batch-invariant mode) lives inside tsw7_maybe_fuse, so marking is
    unconditional here — exactly like the patch form.
    """
    if model is None:
        return
    try:
        for dl in getattr(model, "layers", None) or []:
            for name in (
                "input_layernorm",
                "post_attention_layernorm",
                "post_self_attn_layernorm",
            ):
                dn = getattr(dl, name, None)
                if dn is not None:
                    dn._triton_fuse = True
        norm = getattr(model, "norm", None)
        if norm is not None:
            norm._triton_fuse = True
    except Exception:
        # Never break model construction over a fusion marker (fallback = eager).
        pass