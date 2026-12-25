# b1_layer.py — moe_shared_decode sglang integration wrapper.
# sglang quark_w4a4_mxfp4_moe.py line~1211 hook calls MoESharedDecodeLayer.forward(x) when token<=16.
import sys, os, torch
sys.path.insert(0,'/workspace')
import b1_conv as B
from tokenspeed_kernel_amd.ops.gfx120x.moe.mxfp4_decode_sh import moe_shared_decode

# [B1-moe-swap] TSW7_MOE_SWAP=1 -> moe_shared_decode swap=True (moe_down2s grid
# order (t, h//8) instead of (h//8, t)); tokenspeed flags_best enables it.
# Default off (zero risk when unset).
_SWAP = os.environ.get("TSW7_MOE_SWAP") == "1"


class MoESharedDecodeLayer:
    def __init__(self, w13, s13, w2, s2, sgu_q, sgu_sc, sd_q, sd_sc, gate_w, router_gate, top_k):
        # routed: sglang MXFP4 raw. w13[E,2I,H/2]u8 s13[E,2I,H/32]u8(e8m0) w2[E,H,I/2]u8 s2[E,H,I/32]u8
        # shared: quantize4->repack_q4_mx (d|m). sgu=(q[2I,H/2],sc[2I,H/32]) sdown=(q[H,I/2],sc[H,I/32])
        # gate_w[H]bf16 (shared_expert_gate[0]); router_gate[E,H]bf16 (mlp.gate.weight)
        self.w13=w13.contiguous().cuda(); self.s13=s13.contiguous().cuda()
        self.w2=w2.contiguous().cuda(); self.s2=s2.contiguous().cuda()
        self.sgu=(sgu_q.contiguous().cuda(), sgu_sc.contiguous().cuda())
        self.sdown=(sd_q.contiguous().cuda(), sd_sc.contiguous().cuda())
        self.gate_w=gate_w.to(torch.bfloat16).contiguous().cuda()
        self.router_gate=router_gate.contiguous().cuda().float(); self.top_k=top_k
    def forward(self, x):
        # x [T,H] bf16 (decode/verify T<=16). router -> ids/tw -> moe_shared_decode.
        logits = x.float() @ self.router_gate.T          # [T,E]
        tw, ids = torch.topk(logits, self.top_k, dim=-1)
        tw = torch.softmax(tw, dim=-1).float()
        ids = ids.to(torch.int32).contiguous()
        return moe_shared_decode(x, self.w13, self.s13, self.w2, self.s2, ids, tw,
                                 self.sgu, self.sdown, self.gate_w, B.quantize_rows_a8, swap=_SWAP)

    def forward_with_routing(self, x, ids, tw):
        # sglang hook path: routing already provided by dispatch_output.topk_output.
        # ids [T,top_k] int32 expert indices; tw [T,top_k] router weights (already normalized).
        return moe_shared_decode(x, self.w13, self.s13, self.w2, self.s2,
                                 ids.to(torch.int32).contiguous(), tw.float().contiguous(),
                                 self.sgu, self.sdown, self.gate_w, B.quantize_rows_a8, swap=_SWAP)
