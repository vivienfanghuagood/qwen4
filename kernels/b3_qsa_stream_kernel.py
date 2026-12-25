"""Standalone port of tokenspeed's fused QSA streaming block-topk kernel.

Source: /workspace/tokenspeed-src/tokenspeed_kernel/ops/attention/qsa/triton.py
  _qwen4_exp_qsa_compare_keys / _sort_keys / _pad_keys_to_topk /
  _qwen4_exp_qsa_stream_block_topk_kernel / triton_qsa_block_topk_stream

Ported verbatim except:
  - plain `import triton` (tokenspeed_kernel._triton pulls a gluon import that
    is broken under triton 3.9.0 on this box),
  - PDL (programmatic dependent launch) removed: NVIDIA-only, and
    `use_pdl = _is_nvidia and enable_pdl` is always False on ROCm anyway.

Semantics (verified against NOTES.md 12-23 QSA section + sglang reference):
  scores = relu(q . k) summed over heads  (same as sglang torch_qsa_mqa_decode;
  the /sqrt(d) scale in sglang is a uniform positive constant and does not
  change the top-k ordering), packed (score_bits+1)<<32 | block_id for exact
  fp32 ordering, running bitonic top-k over page-table tiles, output int32
  block ids [rows, block_topk] padded with -1 (same convention as sglang
  fast_topk, which expand_qsa_block_indices consumes).
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _qwen4_exp_qsa_compare_keys(
    keys,
    QUERY_GROUP_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    STAGE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    # Split comparison pairs instead of XOR-reducing a sorting hypercube.
    # This avoids redundant layout conversions and shared-memory barriers.
    pairs = tl.reshape(keys, (QUERY_GROUP_SIZE, WIDTH // (2 * STRIDE), 2, STRIDE))
    left, right = tl.split(tl.permute(pairs, (0, 1, 3, 2)))
    low = tl.minimum(left, right)
    high = tl.maximum(left, right)
    if STAGE == WIDTH.bit_length() - 1:
        descending = DESCENDING
    else:
        descending = (
            (tl.arange(0, WIDTH // (2 * STRIDE)) * (2 * STRIDE)) >> STAGE
        ) & 1 != 0
        descending = descending[None, :, None]
    pairs = tl.join(tl.where(descending, high, low), tl.where(descending, low, high))
    return tl.reshape(tl.permute(pairs, (0, 1, 3, 2)), (QUERY_GROUP_SIZE, WIDTH))


@triton.jit
def _qwen4_exp_qsa_sort_keys(
    keys,
    QUERY_GROUP_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    FULL_SORT: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    first_stage: tl.constexpr = 1 if FULL_SORT else WIDTH.bit_length() - 1
    for stage in tl.static_range(first_stage, WIDTH.bit_length()):
        for step in tl.static_range(stage - 1, -1, -1):
            keys = _qwen4_exp_qsa_compare_keys(
                keys, QUERY_GROUP_SIZE, WIDTH, 1 << step, stage, DESCENDING
            )
    return keys


@triton.jit
def _qwen4_exp_qsa_pad_keys_to_topk(
    keys,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUERY_GROUP_SIZE: tl.constexpr,
):
    """Append zeros to a sorted tile while preserving its descending order."""
    for stage in tl.static_range((BLOCK_TOPK // BLOCK_N).bit_length() - 1):
        keys = tl.cat(
            keys,
            tl.full((QUERY_GROUP_SIZE, BLOCK_N << stage), 0, tl.int64),
            dim=1,
        )
    return keys


@triton.jit
def _qwen4_exp_qsa_stream_block_topk_kernel(
    query,
    key_cache,
    page_table,
    request_indices,
    complete_blocks,
    selected_blocks,
    num_heads,
    head_dim,
    num_blocks,
    page_size,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_n,
    stride_k_d,
    stride_pt_b,
    stride_o_n,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    QUERY_GROUP_SIZE: tl.constexpr,
):
    row = tl.program_id(0) * QUERY_GROUP_SIZE
    query_offsets = tl.arange(0, QUERY_GROUP_SIZE)
    complete = tl.maximum(
        0, tl.minimum(num_blocks, tl.load(complete_blocks + row + query_offsets))
    )
    block_end = tl.max(complete, axis=0)
    topk_offsets = tl.arange(0, BLOCK_TOPK)
    output = (
        selected_blocks
        + (row + query_offsets[:, None]) * stride_o_n
        + topk_offsets[None, :]
    )
    if block_end <= BLOCK_TOPK:
        # All complete blocks qualify; neither scoring nor sorting is needed.
        tl.store(
            output,
            tl.where(
                topk_offsets[None, :] < complete[:, None], topk_offsets[None, :], -1
            ),
        )
        return
    # Explicit uniform request runs ensure every query in the group shares K.
    request = tl.load(request_indices + row).to(tl.int64)
    head_offsets = tl.arange(0, BLOCK_H * QUERY_GROUP_SIZE)
    head_mask = head_offsets % BLOCK_H < num_heads
    acc = tl.zeros((QUERY_GROUP_SIZE, BLOCK_TOPK), dtype=tl.int64)
    cutoff = tl.zeros((QUERY_GROUP_SIZE,), dtype=tl.int64)
    for tile_start in range(0, block_end, BLOCK_N):
        block_ids = tile_start + tl.arange(0, BLOCK_N)
        tile_mask = block_ids < block_end
        pages = tl.load(
            page_table + request * stride_pt_b + block_ids // page_size,
            mask=tile_mask,
            other=0,
        ).to(tl.int64)
        slots = pages * page_size + block_ids % page_size
        scores = tl.zeros((BLOCK_H * QUERY_GROUP_SIZE, BLOCK_N), tl.float32)
        # A narrow reduction tile bounds K shared memory independently of the
        # model's head dimension, without a full-key or query copy.
        for dim_start in range(0, head_dim, BLOCK_D):
            dim_offsets = dim_start + tl.arange(0, BLOCK_D)
            dim_mask = dim_offsets < head_dim
            q = tl.load(
                query
                + (row + head_offsets[:, None] // BLOCK_H) * stride_q_n
                + (head_offsets[:, None] % BLOCK_H) * stride_q_h
                + dim_offsets[None, :] * stride_q_d,
                mask=head_mask[:, None] & dim_mask[None, :],
                other=0.0,
            )
            keys = tl.load(
                key_cache
                + slots[None, :] * stride_k_n
                + dim_offsets[:, None] * stride_k_d,
                mask=tile_mask[None, :] & dim_mask[:, None],
                other=0.0,
            )
            scores = tl.dot(
                q, keys, acc=scores, out_dtype=tl.float32, input_precision="ieee"
            )
        scores = tl.sum(
            tl.reshape(
                tl.where(head_mask[:, None], tl.maximum(scores, 0.0), 0.0),
                (QUERY_GROUP_SIZE, BLOCK_H, BLOCK_N),
            ),
            axis=1,
        )
        # Non-negative FP32 scores and full logical ids form exact ordered
        # keys. Adding one distinguishes valid zero scores from padding.
        score_bits = scores.to(tl.int32, bitcast=True)
        packed = ((score_bits.to(tl.int64) + 1) << 32) | block_ids[None, :].to(tl.int64)
        packed = tl.where(block_ids[None, :] < complete[:, None], packed, 0)
        if tl.sum((tl.max(packed, axis=1) > cutoff).to(tl.int32), axis=0) > 0:
            acc = _qwen4_exp_qsa_sort_keys(
                acc, QUERY_GROUP_SIZE, BLOCK_TOPK, FULL_SORT=False, DESCENDING=False
            )
            packed = _qwen4_exp_qsa_sort_keys(
                packed, QUERY_GROUP_SIZE, BLOCK_N, FULL_SORT=True, DESCENDING=True
            )
            padded = _qwen4_exp_qsa_pad_keys_to_topk(
                packed, BLOCK_TOPK, BLOCK_N, QUERY_GROUP_SIZE
            )
            # Ascending old keys and descending new keys retain the exact top-k
            # under an elementwise maximum. Their result is again bitonic.
            acc = tl.maximum(acc, padded)
            cutoff = tl.min(acc, axis=1)
    block_ids = tl.where(acc != 0, (acc & 0xFFFFFFFF).to(tl.int32), -1)
    tl.store(output, block_ids)


def triton_qsa_block_topk_stream(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
) -> torch.Tensor:
    """Fused streaming QSA block selection.

    query: [rows, heads, head_dim]
    key_cache: compressed keys, flat [num_slots * page_size, head_dim]
        (i.e. compressed_cache [slots, page_size, kv_heads=1, d].reshape(-1, d))
    page_table: [rows_or_requests, num_pages] int, slot ids per page
    request_indices: [rows] owning table row per query row
    complete_blocks: [rows] complete compressed-block count per row
    Returns int32 block ids [rows, block_topk], padded with -1.
    """
    rows = query.shape[0]
    if queries_per_request is not None and (
        queries_per_request < 1 or rows % queries_per_request
    ):
        raise ValueError("QSA queries_per_request must be positive and divide rows")
    num_blocks = page_table.shape[1] * page_size
    if rows == 0 or num_blocks == 0:
        return torch.full(
            (rows, block_topk), -1, dtype=torch.int32, device=query.device
        )
    selected = torch.empty((rows, block_topk), dtype=torch.int32, device=query.device)
    query_group = math.gcd(queries_per_request or 1, 4)
    block_n = min(512, block_topk)
    num_warps = 4 if query_group == 1 else 8
    _qwen4_exp_qsa_stream_block_topk_kernel[(rows // query_group,)](
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        selected,
        query.shape[1],
        query.shape[2],
        num_blocks,
        page_size,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        page_table.stride(0),
        selected.stride(0),
        BLOCK_TOPK=block_topk,
        BLOCK_N=block_n,
        BLOCK_H=triton.next_power_of_2(query.shape[1]),
        BLOCK_D=32,
        QUERY_GROUP_SIZE=query_group,
        num_warps=num_warps,
        num_stages=1,
    )
    return selected