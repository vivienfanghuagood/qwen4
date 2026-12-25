#!/usr/bin/env python3
"""b3_patch_hc3_integration_apply.py — wire tokenspeed's single-launch fused HC
(hc3_decode) into Qwen4-Exp's hyper-connection flow, behind TSW7_HC3=1.

What it fuses (per [combine + next mix] pair, gfx1100 decode rows<=8):
  old: hc_combine_norm (5.0us) + down GEMM cijk (65.5us) + hc_mix W8A8 (12.5us)
  new: one hc3_decode launch (~29.5us in-graph, tokenspeed-measured)
Pair 1 (within a layer):  [attn_combine + ffn_mix]  via the MLP mixer's weights.
Pair 2 (across layers):   [layer i ffn_combine + layer i+1 attn_mix] via the NEXT
layer's attn mixer; the mixed input relays through _HCNorms.hc3_relay.
First mix / post-PLE mixes use hc3 with a zero block output (combined == input
exactly, so it is sglang's mix plus the inject logits).

W8 weights: fused [down/hc; inject/hc; 0pad] -> [264, 8192] int8 + fp16 scales
(1/hc folded, exact for hc=4 pow2), up -> [8192, 256] int8, via w8_decode.quantize
(group 32). Attached eagerly in load_weights (before graph capture) and lazily
on first eager call otherwise; during capture an unattached module falls back.

Guards (all must hold, else fall back to the unfused path): TSW7_HC3=1, bf16,
CUDA, 1<=rows<=8, hc_count==4, hc_lowrank==256, hidden==2048, inject logits is
a [rows, 4] bf16 tensor. PLE layers never fuse Pair 2 into their read (a PLE
embedding joins the streams before it); the last layer never fuses Pair 2.

Expected win (trace attribution R84): HC 6.64 -> ~2.4 ms/window (~-4.2ms).
NOT E2E-validated yet: greedy probe + numcmp + GSM8K50 required before trusting.

Idempotent (per-hunk marker check). Usage: python3 b3_patch_hc3_integration_apply.py [tree]
"""
import shutil
import sys

MARK = "[B3-hc3]"

HC_PATH = "python/sglang/srt/layers/hyperconnection.py"
QE_PATH = "python/sglang/srt/models/qwen4_exp.py"

# (path, unique_id_check, old, new)
HUNKS = []

HUNKS.append((
    HC_PATH, "def _hc3_attach_w8",
    """from functools import lru_cache
from typing import NamedTuple, Optional

import msgspec
import torch""",
    """import os
from functools import lru_cache
from typing import NamedTuple, Optional

import msgspec
import torch""",
))

HUNKS.append((
    HC_PATH, "def hc3_fused",
    """    def mix(
        self,
        hyper_input: torch.Tensor,
        prepared_norm: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:""",
    '''    # [B3-hc3] tokenspeed single-launch HC: fuse [combine block_output into
    # hyper_input + norm + projection + mix for the next sublayer] into one
    # hc3_decode launch (gfx1100, decode rows<=8). hc3_fused uses THIS module's
    # hc_norm / fused W8 projection / W8 up, and takes inject_logits (pre-sigmoid
    # gate, 1/hc already folded into the projection) from the previous mixer's
    # state. Returns (mixed, combined, inject) or None to fall back to the
    # unfused path. Gated by TSW7_HC3=1.
    def _hc3_attach_w8(self):
        w8 = getattr(self, "_hc3_w8", None)
        if w8 is not None:
            return w8
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize

            down = self.input_mix_weight_down.weight
            inject = self.block_inject_weight.weight
            up = self.input_mix_weight_up.weight
            hc = self.hc_count
            lr, kh = down.shape
            fused = torch.zeros(lr + hc + 4, kh, dtype=down.dtype, device=down.device)
            fused[:lr] = down / hc
            fused[lr : lr + hc] = inject / hc
            pq, ps = quantize(fused.contiguous(), 32)
            uq, us = quantize(up.contiguous(), 32)
            w8 = (pq, ps, uq, us)
            self._hc3_w8 = w8
            return w8
        except Exception:
            return None

    def hc3_fused(self, block_output, hyper_input, inject_logits):
        if os.environ.get("TSW7_HC3") != "1":
            return None
        rows = hyper_input.shape[0] if hyper_input.ndim == 2 else 0
        if not (
            1 <= rows <= 8
            and self.hc_count == 4
            and self.config.hc_lowrank == 256
            and self.hidden_size == 2048
            and self._use_combine
            and self.block_inject_weight is not None
        ):
            return None
        if not (
            isinstance(inject_logits, torch.Tensor)
            and block_output.is_cuda
            and hyper_input.is_cuda
            and inject_logits.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and inject_logits.dtype == torch.bfloat16
            and block_output.shape[-1] == self.hidden_size
            and hyper_input.shape[-1] == self.hc_count * self.hidden_size
            and inject_logits.shape == (rows, self.hc_count)
        ):
            return None
        if torch.compiler.is_compiling():
            return None
        w8 = getattr(self, "_hc3_w8", None)
        if w8 is None:
            w8 = self._hc3_attach_w8()
        if w8 is None:
            return None
        pq, ps, uq, us = w8
        if pq.shape[0] != 264:
            return None
        from tokenspeed_kernel_amd.ops.gfx120x.gemm.hc3_decode import hc3 as _hc3

        mixed, combined, inject = _hc3(
            block_output.contiguous(),
            hyper_input.contiguous(),
            inject_logits.contiguous(),
            self.hc_norm.weight,
            self.hc_norm.variance_epsilon,
            pq,
            ps,
            uq,
            us,
            1.0,
            self.config.hc_lowrank,
            self.hc_count,
            self.hidden_size,
            fast=True,
            blate=True,
            dp=True,
        )
        return mixed, combined, inject

    def mix(
        self,
        hyper_input: torch.Tensor,
        prepared_norm: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:''',
))
# ---- qwen4_exp.py hunks ----

HUNKS.append((
    QE_PATH, "hc3_relay: Optional[tuple]",
    '''@dataclass
class _HCNorms:
    """Prepared norms for one layer invocation; never carried across PLE or PP."""

    attn_input: Optional[torch.Tensor]
    next_norm: Optional[GroupedGemmaRMSNorm]
    ffn_input: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None''',
    '''@dataclass
class _HCNorms:
    """Prepared norms for one layer invocation; never carried across PLE or PP."""

    attn_input: Optional[torch.Tensor]
    next_norm: Optional[GroupedGemmaRMSNorm]
    ffn_input: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None
    # [B3-hc3] (mixed, inject) staged by this layer's _ffn_combine (Pair-2
    # fusion) for the next layer's _attn_mix. Never carried across PLE or PP.
    hc3_relay: Optional[tuple] = None


# [B3-hc3] tokenspeed fused HC (single-launch hc3_decode) for decode rows<=8:
# each [combine + next mix] pair becomes one kernel. Gated, default off.
_TS_HC3 = os.environ.get("TSW7_HC3") == "1"''',
))

HUNKS.append((
    QE_PATH, "def hc_norms(self, prepared_norm, next_norm, hc3_relay=None)",
    '''    @contextmanager
    def hc_norms(self, prepared_norm, next_norm):
        norms = _HCNorms(prepared_norm, next_norm)''',
    '''    @contextmanager
    def hc_norms(self, prepared_norm, next_norm, hc3_relay=None):
        norms = _HCNorms(prepared_norm, next_norm)
        norms.hc3_relay = hc3_relay''',
))

HUNKS.append((
    QE_PATH, "self._hc3_zero_cache = {}",
    '''        self.ple = None
        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None''',
    '''        self.ple = None
        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None
        # [B3-hc3] fused-HC state (TSW7_HC3=1): Pair-1 handoff and zero-mix
        # buffers. _hc3_next_gr (Pair-2 target) is wired by the model.
        self._hc3_pending = None
        self._hc3_zero_cache = {}''',
))

HUNKS.append((
    QE_PATH, "def _hc3_zero_mix",
    '''    def _attn_mix(self, residual: torch.Tensor):
        """The attention stage's read. A PLE layer's embedding is this layer's
        own contribution to the streams and joins them before the read."""
        if self.ple is not None:
            residual = self._add_ple_embedding(residual)
        prepared_norm = (
            self._hc_norms.attn_input
            if self._hc_norms is not None and self.ple is None
            else None
        )
        return self.attn_hyper_connection.mix(residual, prepared_norm=prepared_norm)''',
    '''    def _attn_mix(self, residual: torch.Tensor):
        """The attention stage's read. A PLE layer's embedding is this layer's
        own contribution to the streams and joins them before the read."""
        if self.ple is not None:
            residual = self._add_ple_embedding(residual)
        if _TS_HC3:
            norms = self._hc_norms
            if norms is not None and self.ple is None and norms.hc3_relay is not None:
                # [B3-hc3] Pair 2: the previous layer's _ffn_combine already
                # injected this layer's FFN output and mixed this read.
                mixed, inject = norms.hc3_relay
                norms.hc3_relay = None
                return mixed, (residual, None, inject)
            out = self._hc3_zero_mix(residual)
            if out is not None:
                return out
        prepared_norm = (
            self._hc_norms.attn_input
            if self._hc_norms is not None and self.ple is None
            else None
        )
        return self.attn_hyper_connection.mix(residual, prepared_norm=prepared_norm)

    def _hc3_zero_mix(self, residual):
        """[B3-hc3] A mix with no pending combine (first mix of the stack, or
        after a PLE embedding): hc3 over a zero block output. combined equals
        residual exactly, so this is sglang's mix plus the inject logits the
        next combine needs. None falls back to the unfused mix."""
        if not _TS_HC3:
            return None
        rows = residual.shape[0] if residual.ndim == 2 else 0
        gr = self.attn_hyper_connection
        if not (
            1 <= rows <= 8
            and gr.hc_count == 4
            and gr.config.hc_lowrank == 256
            and gr.hidden_size == self.hidden_size
            and residual.is_cuda
            and residual.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            return None
        if getattr(gr, "_hc3_w8", None) is None and gr._hc3_attach_w8() is None:
            return None
        pq, ps, uq, us = gr._hc3_w8
        if pq.shape[0] != 264:
            return None
        zeros = self._hc3_zero_cache.get(rows)
        if zeros is None:
            zeros = (
                torch.zeros(
                    rows, self.hidden_size, dtype=residual.dtype, device=residual.device
                ),
                torch.zeros(rows, gr.hc_count, dtype=residual.dtype, device=residual.device),
            )
            self._hc3_zero_cache[rows] = zeros
        from tokenspeed_kernel_amd.ops.gfx120x.gemm.hc3_decode import hc3 as _hc3

        mixed, combined, inject = _hc3(
            zeros[0],
            residual,
            zeros[1],
            gr.hc_norm.weight,
            gr.hc_norm.variance_epsilon,
            pq,
            ps,
            uq,
            us,
            1.0,
            gr.config.hc_lowrank,
            gr.hc_count,
            gr.hidden_size,
            fast=True,
            blate=True,
            dp=True,
        )
        return mixed, (combined, None, inject)''',
))

HUNKS.append((
    QE_PATH, "self._hc3_pending = (mixed, (combined, None, inject_ffn))",
    '''    def _attn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:''',
    '''    def _attn_combine(self, hidden_states, residuals):
        if _TS_HC3:
            # [B3-hc3] Pair 1: inject this layer's attention output into the
            # streams and mix the FFN input in one hc3 launch (this layer's MLP
            # mixer norm/projection/up). The mix is staged for _ffn_mix, which
            # consumes it by identity of the combined residual.
            out = self.mlp_hyper_connection.hc3_fused(
                hidden_states, residuals[0], residuals[2]
            )
            if out is not None:
                mixed, combined, inject_ffn = out
                self._hc3_pending = (mixed, (combined, None, inject_ffn))
                return combined
            if residuals[1] is None and isinstance(residuals[2], torch.Tensor):
                # [B3-hc3] hc3-produced state (normed=None) fell back: give the
                # unfused combine the normed residual it expects; the kernel
                # recomputes the inject gate from it (original numerics).
                residuals = (
                    residuals[0],
                    self.attn_hyper_connection.hc_norm(residuals[0]),
                    None,
                )
        if self._hc_norms is None:''',
))

HUNKS.append((
    QE_PATH, "pending[1][0] is residual",
    '''    def _ffn_mix(self, residual):
        prepared_norm = self._hc_norms.ffn_input if self._hc_norms is not None else None
        return self.mlp_hyper_connection.mix(residual, prepared_norm=prepared_norm)''',
    '''    def _ffn_mix(self, residual):
        if _TS_HC3:
            # [B3-hc3] Consume the Pair-1 mix staged by this layer's
            # _attn_combine (identity-checked handoff via the combined tensor).
            pending = getattr(self, "_hc3_pending", None)
            if pending is not None and pending[1][0] is residual:
                self._hc3_pending = None
                mixed, res = pending
                return mixed, res
        prepared_norm = self._hc_norms.ffn_input if self._hc_norms is not None else None
        return self.mlp_hyper_connection.mix(residual, prepared_norm=prepared_norm)''',
))

HUNKS.append((
    QE_PATH, "self._hc_norms.hc3_relay = (mixed, inject_next)",
    '''    def _ffn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.output = (
            self.mlp_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self._hc_norms.next_norm
            )
        )
        return hidden_states''',
    '''    def _ffn_combine(self, hidden_states, residuals):
        if _TS_HC3 and self._hc_norms is not None:
            # [B3-hc3] Pair 2: inject this layer's FFN output and mix the NEXT
            # layer's attention input in one hc3 launch (the next layer's attn
            # mixer norm/projection/up, wired as _hc3_next_gr). The mixed input
            # relays through _HCNorms.hc3_relay to the next layer's _attn_mix.
            # PLE layers and the last layer keep the unfused path.
            next_gr = getattr(self, "_hc3_next_gr", None)
            if next_gr is not None:
                out = next_gr.hc3_fused(hidden_states, residuals[0], residuals[2])
                if out is not None:
                    mixed, final, inject_next = out
                    self._hc_norms.hc3_relay = (mixed, inject_next)
                    return final
            if residuals[1] is None and isinstance(residuals[2], torch.Tensor):
                # [B3-hc3] hc3-produced state (normed=None) fell back: give the
                # unfused combine the normed residual it expects; the kernel
                # recomputes the inject gate from it (original numerics).
                residuals = (
                    residuals[0],
                    self.mlp_hyper_connection.hc_norm(residuals[0]),
                    None,
                )
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.output = (
            self.mlp_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self._hc_norms.next_norm
            )
        )
        return hidden_states''',
))

HUNKS.append((
    QE_PATH, "object.__setattr__(",
    '''        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )''',
    '''        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )
        # [B3-hc3] Pair-2 fusion targets: layer i's _ffn_combine mixes the next
        # layer's attention input with layer i+1's attn mixer. PLE layers and
        # the last layer keep the unfused path (a PLE embedding joins the
        # streams before the next read; there is no next layer after the last).
        # object.__setattr__ keeps the reference out of nn.Module's submodule
        # registry (it would otherwise double-register attn_hyper_connection).
        if os.environ.get("TSW7_HC3") == "1":
            for layer_id in range(self.start_layer, self.end_layer - 1):
                layer = self.layers[layer_id]
                nxt = self.layers[layer_id + 1]
                if (
                    getattr(nxt, "ple", None) is None
                    and hasattr(nxt, "attn_hyper_connection")
                    and hasattr(layer, "attn_hyper_connection")
                ):
                    object.__setattr__(
                        layer, "_hc3_next_gr", nxt.attn_hyper_connection
                    )''',
))

HUNKS.append((
    QE_PATH, "hc3_relay = None  # [B3-hc3]",
    '''        aux_hidden_states = AuxHiddenStateList()
        prepared_norm = None
        try:''',
    '''        aux_hidden_states = AuxHiddenStateList()
        prepared_norm = None
        hc3_relay = None  # [B3-hc3]
        try:''',
))

HUNKS.append((
    QE_PATH, "layer.hc_norms(prepared_norm, next_norm, hc3_relay)",
    '''                with (
                    get_global_expert_distribution_recorder().with_current_layer(i),
                    layer.hc_norms(prepared_norm, next_norm) as norms,
                ):''',
    '''                with (
                    get_global_expert_distribution_recorder().with_current_layer(i),
                    layer.hc_norms(prepared_norm, next_norm, hc3_relay) as norms,
                ):''',
))

HUNKS.append((
    QE_PATH, "hc3_relay = norms.hc3_relay  # [B3-hc3]",
    '''                prepared_norm = norms.output
        except Exception:''',
    '''                prepared_norm = norms.output
                hc3_relay = norms.hc3_relay  # [B3-hc3]
        except Exception:''',
))

HUNKS.append((
    QE_PATH, "_GR_hc3",
    '''            try:
                import b3_patch_gdn_ba_fuse  # noqa: F401  (auto-installs gated)
            except Exception:
                pass
        for module in self.modules():''',
    '''            try:
                import b3_patch_gdn_ba_fuse  # noqa: F401  (auto-installs gated)
            except Exception:
                pass
        # [B3-hc3] Eager W8 attach for every GatedResidual so CUDA-graph capture
        # always sees the fused weights (lazy attach covers anything missed;
        # during capture an unattached module falls back to the unfused path).
        if _os_gnb.environ.get("TSW7_HC3") == "1":
            from sglang.srt.layers.hyperconnection import GatedResidual as _GR_hc3

            for module in self.modules():
                if isinstance(module, _GR_hc3):
                    module._hc3_attach_w8()
        for module in self.modules():''',
))


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
    files = {}
    applied = skipped = 0
    for path, uniq, old, new in HUNKS:
        p = f"{tree}/{path}"
        if p not in files:
            files[p] = open(p).read()
        s = files[p]
        if uniq in s:
            print(f"  skip (already applied): {path} :: {uniq}")
            skipped += 1
            continue
        n = s.count(old)
        if n != 1:
            print(f"  ERROR: anchor for {uniq} found {n} times (need 1) in {path}")
            sys.exit(1)
        files[p] = s.replace(old, new, 1)
        applied += 1
    if applied:
        for p, s in files.items():
            bak = p + ".bak-hc3"
            import os
            if not os.path.exists(bak):
                shutil.copy2(p, bak)
            open(p, "w").write(s)
    print(f"applied={applied} skipped={skipped}")
    if applied:
        import py_compile
        for p in files:
            py_compile.compile(p, doraise=True)
        print("py_compile OK")


if __name__ == "__main__":
    main()
