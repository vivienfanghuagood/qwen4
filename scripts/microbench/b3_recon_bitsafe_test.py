"""R99 bit-safety check for the _reconstruct_ssm_from_tuples index-dtype change.

The edit removed the host-side int64 up-conversion of pool/dest/cache (the
kernel widens them internally via tl.load(...).to(tl.int64)) and guards the
step cast. This verifies that passing int32 index tensors (the new path)
produces BIT-IDENTICAL state to passing int64 index tensors (the old path),
on the real edited function, for a range of index/step values.
"""
import torch
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    _reconstruct_ssm_from_tuples,
)

dev = "cuda"
L, S, HV, V, K = 1, 8, 4, 32, 32  # num_slots=8, small for speed
R = 5
block = 4
ncache = 6

gen = torch.Generator(device=dev).manual_seed(0)


def r(*shape):
    return torch.randn(*shape, generator=gen, device=dev, dtype=torch.float32)


ssm0 = r(L, S, HV, V, K)
u = r(L, ncache, block, HV, V)
k = r(L, ncache, block, HV, K)
g = r(L, ncache, block, HV)


def run(pool, cache, step, dest):
    s = ssm0.clone()
    _reconstruct_ssm_from_tuples(s, u, k, g, pool, cache, step, dest_indices=dest)
    torch.cuda.synchronize()
    return s


# logical index values (all in range: pool/dest < 8, cache < 6, 0 <= step < 4)
pool_v = [0, 1, 2, 3, 4]
cache_v = [0, 1, 2, 3, 4]
step_v = [2, 1, 3, 0, 2]
dest_v = [5, 6, 7, 4, 3]

allok = True
for name, mk in [("int64", lambda v: torch.tensor(v, device=dev)),
                 ("int32", lambda v: torch.tensor(v, dtype=torch.int32, device=dev))]:
    out = run(mk(pool_v), mk(cache_v), mk(step_v), mk(dest_v))
    if name == "int64":
        ref = out
    else:
        eq = torch.equal(out, ref)
        md = (out - ref).abs().max().item()
        print(f"{name} vs int64: bit_equal={eq} max_abs_diff={md}")
        allok &= eq

# sanity: the replay actually modified the dest slots (not a no-op)
changed = int((ref != ssm0).any(dim=(2, 3, 4)).sum())
print(f"dest slots changed by replay: {changed} (expect >0)")
print("RESULT:", "PASS - int32 path bitwise == int64 path" if (allok and changed > 0) else "FAIL")