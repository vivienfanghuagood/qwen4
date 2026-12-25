#!/usr/bin/env python3
"""b3_patch_gdn_ba_fuse.py — GDN in_proj_ba fusion into in_proj_qkvz (W4A8), BUILDING BLOCK.

Goal (cijk 35.9% largest gap): GDN in_proj_ba (N=64) falls through to rocblas because
w4a8_supported requires N>=640. Fusing it into in_proj_qkvz (N=12288) -> N=12352
(>=640, w4a8-supported) eliminates that fall-through. Round72 microbench
(b3_gdn_ba_fuse_ab.py): cur(w4a8f[12288]+mm[64])=65.9us -> fused(w4a8f[12352])=35.5us
= -46% per GDN layer, ~0.4-0.9ms/step over 29 GDN layers.

WHY A NEW PATH (not the existing _fused_in_proj_weight mechanism, qwen3_5.py L886-945):
the existing fused in_proj (aiter L887 / non-aiter bf16 L937) runs a BF16/FP8 GEMM.
A bf16 fused GEMM(12352) ~70us is SLOWER than the current w4a8f(12288)+mm(64) ~48-66us.
Our setup is W4A8 (B2b TSW7_DENSE_W4=1), so the fused GEMM must be w4a8_decode.

BUILDING BLOCK (this file): make_fused_in_proj_weight() produces the fused W4A8 weight.
NOT YET WIRED INTO the GDN forward (gated TSW7_GDN_BA_FUSE=1, default OFF).

!! ACCURACY CAVEAT: fusing W4-quantizes in_proj_ba (GDN beta/alpha). Round72 rel(ba)=6.8e-2
   (random weights). beta/alpha drive the GDN delta recurrence and may be MORE sensitive
   than the already-W4 q/k/v/z. MUST pass E2E correctness (greedy probe + numcmp top1>=95%
   / KL<=0.12 + GSM8K50) before enabling. Do NOT turn on without that.

FORWARD-PATCH TEMPLATE (next round wires this into Qwen3_5GatedDeltaNet):
  # after weight load, BEFORE cuda-graph capture (alloc/JIT inside graphs is unsafe):
  #   self._tsw7_fused_pk, self._tsw7_fused_sc = make_fused_in_proj_weight(
  #       self.in_proj_qkvz.weight.data, self.in_proj_ba.weight.data)
  #   self._tsw7_fused_split = self.in_proj_qkvz.weight.shape[0]   # 12288
  # in _forward_input_proj (bf16 non-tuple path only; mirror L937-945 split logic):
  #   if TSW7_GDN_BA_FUSE and self._tsw7_fused_pk is not None and hs.dtype==bf16 and hs.dim()==2:
  #       from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import w4a8_decode
  #       out = w4a8_decode(hs.contiguous(), self._tsw7_fused_pk, self._tsw7_fused_sc)
  #       return out[:, :self._tsw7_fused_split], out[:, self._tsw7_fused_split:]
  # NOTE: in_proj_qkvz and in_proj_ba take the SAME hidden_states on the bf16 path
  #   (qwen3_5.py L985-986 / L1018-1019), so a single fused GEMM is valid. The FP8
  #   tuple path (L934) keeps the separate projections (untouched).
"""
import os

_ON = os.environ.get("TSW7_GDN_BA_FUSE") == "1"


def make_fused_in_proj_weight(qkvz_w, ba_w):
    """qkvz_w [Nq,2048] bf16 + ba_w [Nb,2048] bf16 -> (packed [Nq+Nb,1024] u8,
    scale [Nq+Nb,64] int32) for w4a8_decode. Concat along N, then quantize4 the
    whole fused weight (consistent per-group quant across the boundary)."""
    import torch
    import ts_bf16  # shim (gl.barrier alias etc.)
    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4
    fused = torch.cat([qkvz_w.contiguous(), ba_w.contiguous()], dim=0)
    return quantize4(fused)


def install_gdn_ba_fuse():
    """Monkeypatch Qwen3_5GatedDeltaNet so in_proj_ba rides a single W4A8 GEMM
    fused into in_proj_qkvz. Gated TSW7_GDN_BA_FUSE=1 (default OFF).

    Hook points (verified round74):
      - finalize_fused_in_proj (qwen3_5.py L765, called at load_weights end
        qwen4_exp.py:3180, i.e. BEFORE cuda-graph capture) -> build the fused
        W4A8 weight from the bf16 in_proj_qkvz.weight + in_proj_ba.weight.
      - _forward_input_proj (qwen3_5.py L886) -> wrapper: on the bf16 non-tuple
        decode/verify path use w4a8_decode(fused) + split; otherwise fall
        through to the original (separate projections / aiter / fp8 untouched).

    !! NOT E2E-VALIDATED. W4-quantizes GDN beta/alpha (rel~6.8%); MUST pass
    greedy probe + numcmp top1>=95% / KL<=0.12 + GSM8K50 before trusting.
    Returns True if installed."""
    if not _ON:
        return False
    try:
        import torch
        from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
        from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import w4a8_decode
    except Exception as e:  # pragma: no cover
        print(f"[gdn_ba_fuse] install skipped: {e}")
        return False

    _orig_fin = Qwen3_5GatedDeltaNet.finalize_fused_in_proj

    def _fin(self):
        _orig_fin(self)
        if (getattr(self, "_tsw7_fused_pk", None) is None
                and getattr(self, "in_proj_qkvz", None) is not None
                and getattr(self, "in_proj_ba", None) is not None):
            try:
                self._tsw7_fused_pk, self._tsw7_fused_sc = make_fused_in_proj_weight(
                    self.in_proj_qkvz.weight.data, self.in_proj_ba.weight.data)
                self._tsw7_fused_split = self.in_proj_qkvz.weight.shape[0]
            except Exception as e:  # pragma: no cover
                print(f"[gdn_ba_fuse] fused-weight build failed: {e}")

    _orig_fip = Qwen3_5GatedDeltaNet._forward_input_proj

    def _fip(self, hidden_states):
        pk = getattr(self, "_tsw7_fused_pk", None)
        if (pk is not None
                and not isinstance(hidden_states, tuple)
                and isinstance(hidden_states, torch.Tensor)
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.dim() == 2
                and 0 < hidden_states.shape[0] <= 1024
                and not torch.compiler.is_compiling()):
            out = w4a8_decode(hidden_states.contiguous(), pk, self._tsw7_fused_sc)
            sp = self._tsw7_fused_split
            return out[:, :sp], out[:, sp:]
        return _orig_fip(self, hidden_states)

    Qwen3_5GatedDeltaNet.finalize_fused_in_proj = _fin
    Qwen3_5GatedDeltaNet._forward_input_proj = _fip
    return True


# auto-install on import when gated on (import must happen before model load).
if _ON:
    install_gdn_ba_fuse()


if __name__ == "__main__":
    # standalone sanity: fused weight shapes + a decode vs split-separate correctness
    import torch
    torch.manual_seed(0)
    dev = "cuda"
    import ts_bf16
    from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import w4a8_decode, quantize4
    Nq, Nb, K = 12288, 64, 2048
    qw = torch.randn(Nq, K, dtype=torch.bfloat16, device=dev) * 0.02
    bw = torch.randn(Nb, K, dtype=torch.bfloat16, device=dev) * 0.02
    pk, sc = make_fused_in_proj_weight(qw, bw)
    print("fused packed", tuple(pk.shape), "scale", tuple(sc.shape), "ON=", _ON)
    x = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
    out = w4a8_decode(x.contiguous(), pk, sc)
    ref = torch.cat([torch.mm(x, qw.T), torch.mm(x, bw.T)], dim=1)
    rel = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    print("out", tuple(out.shape), "rel(fused vs sep-mm)=", f"{rel:.2e}")
