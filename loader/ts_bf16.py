import sys, os
import triton
import triton.language, triton.language.core
import triton.experimental, triton.experimental.gluon, triton.experimental.gluon.language as _gll
try: import triton.experimental.gluon.language._core as _gc
except Exception: _gc=None
if not hasattr(_gll,'barrier'): _gll.barrier=_gll.thread_barrier
if _gc is not None:
    _smd = getattr(_gc, 'shared_memory_descriptor', None)
    if _smd is not None and not hasattr(_smd, 'reinterpret') and hasattr(_smd, '_reinterpret'):
        _smd.reinterpret = _smd._reinterpret  # tokenspeed hc3/hc_mix/mxfp4_sh/gdn kernels call .reinterpret; triton 3.6.0 exposes it as _reinterpret
_A={'tokenspeed_triton':triton,'tokenspeed_triton.language':triton.language,'tokenspeed_triton.language.core':triton.language.core,'tokenspeed_triton.experimental':triton.experimental,'tokenspeed_triton.experimental.gluon':triton.experimental.gluon,'tokenspeed_triton.experimental.gluon.language':_gll}
if _gc is not None: _A['tokenspeed_triton.experimental.gluon.language._core']=_gc
sys.modules.update(_A)
import torch
from tokenspeed_kernel_amd.ops.gfx120x.gemm.bf16m_decode import bf16m_decode, bf16m_supported
ENABLE = os.environ.get('TS_BF16_GEMV','0')=='1'
# [B3-route] MoE router gate GEMV (R88): N=num_experts(256), K=hidden(2048).
# bf16m 3.9-5.3us vs rocBLAS Cijk 12.6-12.8us in-graph 20.1us (b3_route_bench.py);
# M=1/4 bitwise-identical to F.linear, M=8 rel err 0.0134 (1-2 bf16 ulp, accum order).
ROUTE_GATE = os.environ.get('TSW7_ROUTE_GATE','1')=='1'
# [B3-bafast] GDN in_proj_ba gate (R89): N=64 (in_proj_a+b 32+32 merged), K=2048.
# bf16m 11.9-13.6us vs rocBLAS Cijk 17-21us in-graph (b3_gdn_ba_fast_ab.py);
# bitwise-identical to F.linear at M=1/4/5/8 on the exact ba shape.
BA_GATE = os.environ.get('TSW7_GDN_BA_FAST','0')=='1'
def ts_bf16_gemv(x, w, bias=None):
    if not ENABLE or x.dtype!=torch.bfloat16 or not x.is_cuda or not w.is_contiguous(): return None
    oshape=x.shape; x2 = x if x.dim()==2 else x.view(-1, x.shape[-1])
    M,K = x2.shape; N = w.shape[0]
    if not (1<=M<=16): return None
    if not (N>=1024 and K>=2048):
        if ROUTE_GATE and N==256 and K==2048:
            pass
        elif BA_GATE and N==64 and K==2048:
            pass  # GDN in_proj_ba (R89)
        else:
            return None  # 2b: exclude slow k/v(N=512), sh_down(K=512)
    MP = min(8, 1 << (M-1).bit_length())
    if 2*K*MP + 512 > 65536: return None             # 2a: explicit shared-mem check (excl K=4096+MP=8 overflow)
    if N >= 65536 and M >= 8: return None            # 2b: exclude lm_head M>=8 (slower at large M)
    out = bf16m_decode(x2.contiguous(), w)
    if bias is not None: out = out + bias
    if x.dim()!=2: out = out.view(*oshape[:-1], N)
    return out
