#!/usr/bin/env python3
"""[B3-qsastream] Port tokenspeed's fused QSA streaming block-topk kernel.

Replaces the eager torch_qsa_mqa_decode (gather + einsum + relu-sum + mask +
fill + copy, ~15 kernels/QSA layer) + fast_topk in QsaIndexer.select_decode_tokens
with one fused Triton kernel (streaming tile score + running bitonic top-k).

Source kernel: /workspace/tokenspeed-src/tokenspeed_kernel/ops/attention/qsa/triton.py
Standalone copy: /workspace/qwen4-flydsl/b3_qsa_stream_kernel.py (copied to
srt/layers/attention/qsa/stream_topk.py by this script).

Microbench (b3_qsa_stream_bench.py, gfx1100, heads=4 d=128 page_size=16
block_topk=512 rows=4): kernel 46.3us vs torch-ref 110.1us @2048 blocks
(2.38x), 8.9us vs 86.7us @512 blocks (9.72x). Correctness: exact top-k vs
the torch reference (set + boundary), -1 padding, short-row path, bitonic
output order (same unsorted contract as production fast_topk, verified
empirically: fast_topk output is not score-sorted either).

Idempotent. Marker: [B3-qsastream]. Backup: *.bak-qsa.
"""

import os
import py_compile
import shutil
import sys

TREE = "/root/sglang-verified/python/sglang/srt"
QSA = os.path.join(TREE, "layers/attention/qsa")
KERNEL_SRC = "/workspace/qwen4-flydsl/b3_qsa_stream_kernel.py"
KERNEL_DST = os.path.join(QSA, "stream_topk.py")
INDEXER = os.path.join(QSA, "qsa_indexer.py")

OLD_BLOCK = """        logits = qsa_mqa_decode(
            q,
            compressed_cache,
            compressed_page_table,
            compressed_lengths,
            max_model_len,
            min_scored_len=self.block_topk if use_fast_topk else 0,
            rows_per_request=rows_per_request,
            num_query_heads=self.index_n_heads,
        )
        if use_fast_topk:
            # Decode rows start at zero, so compressed lengths double as row lengths;
            # skip the generic zero-fill + subtract.
            from sglang.kernels.ops.attention.fast_topk import fast_topk

            block_indices = fast_topk(
                logits,
                compressed_lengths.to(torch.int32),
                topk=self.block_topk,
                row_starts=None,
            )
        else:
            row_starts = torch.zeros_like(compressed_lengths, dtype=torch.int32)
            block_indices = qsa_fast_topk(
                logits, row_starts, compressed_lengths, topk=self.block_topk
            )
"""

NEW_BLOCK = """        # [B3-qsastream] Fused streaming block-topk (ported from tokenspeed
        # tokenspeed_kernel/ops/attention/qsa/triton.py). One kernel replaces
        # the eager torch_qsa_mqa_decode gather/score/mask/fill sequence plus
        # fast_topk. Same relu-sum-over-heads scoring (the /sqrt(d) scale is a
        # uniform positive constant and does not change top-k ordering) and the
        # same int32 block-id / -1-padding contract that
        # expand_qsa_block_indices consumes. Output order is bitonic, matching
        # production fast_topk (also unsorted). Verified in
        # /workspace/qwen4-flydsl/b3_qsa_stream_bench.py.
        use_stream_topk = (
            q.is_cuda
            and not _is_npu
            and self.block_topk == 512
            and compressed_cache.shape[2] == 1
            and not is_batch_invariant_mode_enabled()
        )
        if use_stream_topk:
            from sglang.srt.layers.attention.qsa.stream_topk import (
                triton_qsa_block_topk_stream,
            )

            # page_table is per query row ("one row per query row"), so the
            # owning-table-row index is the identity; cache per (rows, device)
            # so CUDA-graph captures keep referencing stable buffers.
            rows = q.shape[0]
            req_idx = self._stream_req_idx_cache.get((rows, q.device.index))
            if req_idx is None:
                req_idx = torch.arange(rows, device=q.device, dtype=torch.int32)
                self._stream_req_idx_cache[(rows, q.device.index)] = req_idx
            block_indices = triton_qsa_block_topk_stream(
                q,
                compressed_cache.reshape(-1, q.shape[-1]),
                compressed_page_table,
                req_idx,
                compressed_lengths.to(torch.int32),
                page_size=compressed_cache.shape[1],
                block_topk=self.block_topk,
                queries_per_request=None,
            )
        else:
            logits = qsa_mqa_decode(
                q,
                compressed_cache,
                compressed_page_table,
                compressed_lengths,
                max_model_len,
                min_scored_len=self.block_topk if use_fast_topk else 0,
                rows_per_request=rows_per_request,
                num_query_heads=self.index_n_heads,
            )
            if use_fast_topk:
                # Decode rows start at zero, so compressed lengths double as row
                # lengths; skip the generic zero-fill + subtract.
                from sglang.kernels.ops.attention.fast_topk import fast_topk

                block_indices = fast_topk(
                    logits,
                    compressed_lengths.to(torch.int32),
                    topk=self.block_topk,
                    row_starts=None,
                )
            else:
                row_starts = torch.zeros_like(compressed_lengths, dtype=torch.int32)
                block_indices = qsa_fast_topk(
                    logits, row_starts, compressed_lengths, topk=self.block_topk
                )
"""

OLD_INIT = "        self._rope_axis_map_cache = None\n"
NEW_INIT = (
    "        self._rope_axis_map_cache = None\n"
    "        # [B3-qsastream] per-(rows, device) identity request-index cache\n"
    "        self._stream_req_idx_cache: dict = {}\n"
)


def main() -> int:
    # 1. Copy the standalone kernel into the tree.
    with open(KERNEL_SRC, encoding="utf-8") as f:
        ksrc = f.read()
    if not os.path.exists(KERNEL_DST) or open(KERNEL_DST, encoding="utf-8").read() != ksrc:
        shutil.copyfile(KERNEL_SRC, KERNEL_DST)
        print(f"copied kernel -> {KERNEL_DST}")
    else:
        print("kernel already up to date")

    # 2. Patch qsa_indexer.py.
    with open(INDEXER, encoding="utf-8") as f:
        src = f.read()
    if "[B3-qsastream]" in src:
        print("qsa_indexer.py already patched (idempotent skip)")
    else:
        if src.count(OLD_BLOCK) != 1:
            print(f"FATAL: OLD_BLOCK matched {src.count(OLD_BLOCK)} times (expect 1)")
            return 1
        if src.count(OLD_INIT) != 1:
            print(f"FATAL: OLD_INIT matched {src.count(OLD_INIT)} times (expect 1)")
            return 1
        shutil.copyfile(INDEXER, INDEXER + ".bak-qsa")
        src = src.replace(OLD_BLOCK, NEW_BLOCK).replace(OLD_INIT, NEW_INIT)
        with open(INDEXER, "w", encoding="utf-8") as f:
            f.write(src)
        print("patched qsa_indexer.py (backup .bak-qsa)")

    # 3. Compile checks.
    for p in (KERNEL_DST, INDEXER):
        py_compile.compile(p, doraise=True)
    print("py_compile OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())