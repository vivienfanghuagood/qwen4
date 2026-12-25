#!/usr/bin/env python3
"""[B3-gt] CUDA-event instrumentation around graph replays (TSW7_GRAPH_TIME=1).

Adds async, zero-stall host-gap attribution to FullCudaGraphBackend.replay():
per-instance replay wall time + GPU-idle gap between consecutive replays,
logged every 4000 replays. Default OFF; measurement build only.
Idempotent (marker check). Usage: python b3_patch_graph_time_apply.py [SGROOT]
"""
import os, sys, py_compile

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/root/sglang-verified"
F = os.path.join(ROOT, "python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py")
src = open(F).read()
if "[B3-gt]" in src:
    print("already applied (marker present)")
    sys.exit(0)

A1 = "_TORCH_CUDA_GRAPH = torch.cuda.CUDAGraph\n_TORCH_CUDA_STREAM = torch.cuda.Stream\n"
N1 = A1 + '''
# [B3-gt] host-gap attribution (TSW7_GRAPH_TIME=1): wrap every graph replay
# with CUDA events and drain completed stats asynchronously (query()-based,
# zero stall): per-instance replay wall time + GPU-idle gap between
# consecutive replays. Measurement build only; adds ~2 event records/replay.
import os as _os_gt

_GT_ON = _os_gt.environ.get("TSW7_GRAPH_TIME") == "1"
_gt_inst_names = {}
_gt_pending = []
_gt_stats = {}
_gt_prev = [None]
_gt_log_every = [4000]


def _gt_drain(inst_id, ev_s, ev_e):
    _gt_pending.append((inst_id, ev_s, ev_e))
    while _gt_pending and _gt_pending[0][2].query():
        iid, s, e = _gt_pending.pop(0)
        st = _gt_stats.setdefault(iid, [0, 0.0, 0.0, 0])
        st[0] += 1
        st[1] += s.elapsed_time(e)
        if _gt_prev[0] is not None:
            pst = _gt_stats.setdefault(iid, [0, 0.0, 0.0, 0])
            pst[2] += _gt_prev[0][1].elapsed_time(s)
            pst[3] += 1
        _gt_prev[0] = (iid, e)
        total = sum(v[0] for v in _gt_stats.values())
        if total and total % _gt_log_every[0] == 0:
            lines = []
            for k, v in _gt_stats.items():
                name = _gt_inst_names.get(k, f"inst{k}")
                avg_r = v[1] / max(v[0], 1)
                avg_g = v[2] / max(v[3], 1) if v[3] else 0.0
                lines.append(
                    f"[B3-gt] {name}: n={v[0]} replay_ms={avg_r:.3f} "
                    f"gap_ms={avg_g:.3f} (gap_n={v[3]})"
                )
            logger.warning(" | ".join(lines))

'''

A2 = """            if not has_replay_hooks():
                graph.replay()
"""
N2 = """            if not has_replay_hooks():
                if _GT_ON:
                    # [B3-gt] lazy instance naming (first-seen order)
                    if id(self) not in _gt_inst_names:
                        _gt_inst_names[id(self)] = f"inst{len(_gt_inst_names)}"
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    graph.replay()
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_e.record()
                    _gt_drain(id(self), ev_s, ev_e)
                else:
                    graph.replay()
"""

for a, n in ((A1, N1), (A2, N2)):
    if src.count(a) != 1:
        sys.exit(f"ERROR: anchor count {src.count(a)} != 1: {a[:60]!r}")
    src = src.replace(a, n)

open(F, "w").write(src)
py_compile.compile(F, doraise=True)
print("applied [B3-gt] graph-time instrumentation; py_compile OK")