"""tsw7-gfx1100 — Qwen4-35B-A3B gfx1100 optimization plugin for sglang.

Single installable replacement for the historical patch chain (19 sglang source
patches + 3 triton compiler patches + aqlpatch). Discovered by sglang's unified
plugin framework via the ``sglang.srt.plugins`` entry-point group; the entry
function ``tsw7_gfx1100.plugin:register`` runs early in every process and
registers HookRegistry hooks. All hooks are env-gated (TSW7_*, default-on),
preserving the patch-chain semantics.

Migration status and per-optimization mapping: see MIGRATION.md.
"""

__version__ = "0.1.0"