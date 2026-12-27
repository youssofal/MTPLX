# Portions of this file are adapted from MLX.
# Copyright (c) 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Dequant-in-flight packed GQA attention over q8/q4 KV (2026-08-25).

The product's KV-quant lane stores rowwise-symmetric quantized KV
(kv_quant.quantize_symmetric): int8 (q8) or nibble-packed uint8 (q4) with ONE
fp32 scale per row. The existing consumption path dequantizes through generic
ops and runs the walk at ~28GB/s — 2.5x SLOWER than bf16 (kv_walk_bench
receipt). This kernel walks the PACKED buffers directly and dequantizes in
registers, so the memory traffic drops to 0.51x (q8) / 0.26x (q4) of bf16.

Topology is byte-for-byte the proven sdpa_gqa_packed_tail one-bank+two-bank
design (one simdgroup per KV head, float4 query banks, blocks-strided walk,
fp32 LSE partials; the reduce kernel is REUSED from the bf16 module). Only the
K/V load path differs:

- q8: per-thread 8x int8 loads; the row dot runs on raw integer values in
  float and the fp32 row scale multiplies the SCORE once per row (1 mult
  instead of 8).
- q4: per-thread 4x uint8 loads, nibbles unpacked as (b & 0xF) - 8 and
  (b >> 4) - 8 (matching kv_quant's even|odd<<4 packing), same fold.
- V: the row scale folds into the exp-weight before the FMA loop.

Exactness contract: identical math to dequantize_symmetric + the bf16 kernel
in fp32 accumulation; the test suite pins it against that reference.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from ..compile_state import is_compile_trace_error
from .hc_prefill import M1_MAX_THREADS, device_threadgroup_cap
from .sdpa_2pass_paged import unnormalized_partials_dtype
from .sdpa_gqa_packed import (  # shared, proven pieces
    _bail,
    _blocks_for_capacity,
    _paged_reduce_kernel,
)

_METAL = metal_beside(__file__)


def _concrete_offset(offset) -> int | None:
    """The host value of an array offset, or None while ``mx.compile`` traces.

    Eagerly this is one scalar sync. Inside a trace ``.item()`` raises MLX's
    refusal, recognised by ``compile_state.is_compile_trace_error`` exactly
    as ``cache_state._concrete_offset`` does; every other ValueError (a NaN
    offset that ``int()`` cannot convert, a failed evaluation) is a real fault
    and propagates instead of skipping the range check below.
    """

    try:
        return int(offset.item())
    except ValueError as exc:
        if is_compile_trace_error(exc):
            return None
        raise


def _static_blocks(capacity: int, max_offset: int | None) -> int:
    """Block-lane count from the STATIC attention ceiling.

    ``capacity`` is the whole allocated seq axis; ``max_offset`` (a compiled
    verify bucket) tightens the ceiling so small-context buckets keep small
    partial/reduce shapes and a stable compiled graph. Blocks only set the
    walk stride, grid size, and reduce width — the walk itself always reads
    exactly ``offset`` rows, so the math is invariant to this value.
    """
    capacity = int(capacity)
    ceiling = (
        capacity
        if max_offset is None
        else max(1, min(int(max_offset), capacity))
    )
    return _blocks_for_capacity(ceiling)


@lru_cache(maxsize=None)
def _quant_partials_kernel():
    if not mx.metal.is_available():
        return None

    # KBITS in {8, 4}. QL in [1, 8]: rows 0..3 on bank 1, 4..7 on bank 2
    # (banks compile out below their row counts exactly like the bf16 kernel).
    source = _METAL["_quant_partials_kernel.source"]
    return mx.fast.metal_kernel(
        name="mtplx_sdpa_gqa_packed_quant_partials",
        input_names=[
            "queries",
            "k_q",
            "k_scale",
            "v_q",
            "v_scale",
            "offset",
            "k_head_seq",
            "v_head_seq",
            "scale",
            "blocks",
        ],
        output_names=["partials", "sums", "maxs"],
        source=source,
    )


def sdpa_gqa_packed_tail_quant(
    *,
    queries,
    k_q,
    k_scale,
    v_q,
    v_scale,
    offset,
    scale,
    bits: int,
    max_q_len: int = 8,
    max_offset: int | None = None,
    token_major: bool = False,
):
    """Packed-quant GQA tail attention. Returns None (bail) on contract miss.

    queries: (1, HQ, QL, D) bf16/fp16.
    When ``token_major=False`` (default): head-major banks ``(1, HKV, capacity,
    packed)`` + ``(1, HKV, capacity, 1)`` fp32 scales.
    When ``token_major=True``: flat sequential KV pages ``(num_blocks,
    block_size, HKV, packed)`` + ``(num_blocks, block_size, HKV[, 1])`` fp32
    scales, walked directly with no head-major transpose copy.

    ``offset`` may be an ``mx.array`` scalar (compiled cache state) and
    ``max_offset`` a static attention ceiling (compiled verify bucket): with
    both, every host-side value feeding shapes/geometry is static per bucket,
    so the call is safe inside an ``mx.compile`` graph.
    """
    bits = int(bits)
    if bits not in (8, 4):
        return _bail("quant_bits")
    bsz, hq, q_len, d = (int(x) for x in queries.shape)
    if bsz != 1:
        return _bail("batch_size")
    if q_len < 1 or q_len > min(8, int(max_q_len)):
        return _bail("q_len")
    packed = d if bits == 8 else d // 2
    if token_major:
        if len(k_q.shape) != 4 or len(v_q.shape) != 4:
            return _bail("kv_layout_mismatch")
        num_blocks, block_size, hk, k_packed = (int(x) for x in k_q.shape)
        if num_blocks <= 0 or block_size <= 0 or tuple(int(x) for x in v_q.shape) != (
            num_blocks, block_size, hk, k_packed
        ):
            return _bail("kv_layout_mismatch")
        if k_packed != packed:
            return _bail("packed_dim_mismatch")
        capacity = num_blocks * block_size
        for s in (k_scale, v_scale):
            if tuple(int(x) for x in s.shape) not in (
                (num_blocks, block_size, hk, 1),
                (num_blocks, block_size, hk),
            ):
                return _bail("scale_layout_mismatch")
            if s.dtype != mx.float32:
                return _bail("scale_dtype")
    else:
        hk = int(k_q.shape[1])
        capacity = int(k_q.shape[2])
        if int(v_q.shape[1]) != hk or int(v_q.shape[2]) != capacity:
            return _bail("kv_layout_mismatch")
        if int(k_q.shape[3]) != packed or int(v_q.shape[3]) != packed:
            return _bail("packed_dim_mismatch")
        for s in (k_scale, v_scale):
            if int(s.shape[1]) != hk or int(s.shape[2]) != capacity:
                return _bail("scale_layout_mismatch")
            if s.dtype != mx.float32:
                return _bail("scale_dtype")
    if d not in (64, 128, 256):
        return _bail("head_dim_unsupported")
    if hk <= 0 or hq % hk:
        return _bail("gqa_heads")
    tg_cap = device_threadgroup_cap()
    max_partials_tg = 1024 if tg_cap >= 1024 else M1_MAX_THREADS
    reduce_tg = 1024 if tg_cap >= 1024 else 512
    gqa_factor = hq // hk
    if 32 * gqa_factor > max_partials_tg:
        return _bail("threadgroup_width")
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return _bail("query_dtype")
    expect_kv = mx.int8 if bits == 8 else mx.uint8
    if k_q.dtype != expect_kv or v_q.dtype != expect_kv:
        return _bail("kv_dtype")

    if isinstance(offset, mx.array):
        if offset.size != 1:
            return _bail("offset_shape")
        # The integer branch below bails past the buffers; an array offset
        # used to reach the kernel unchecked, and its walk reads offset rows
        # of k_q/v_q and both scale planes whatever their size. An eager
        # offset past the capacity means the cache already outran its
        # buffers, so this refuses loudly instead of reading past them. A
        # traced offset cannot be read here; the compiled verify bank only
        # dispatches a bucket whose offset + window fits the capacity.
        concrete = _concrete_offset(offset)
        if concrete is not None and concrete > capacity:
            raise ValueError(
                f"packed-quant attention offset {concrete} is past the KV "
                f"buffers' {capacity} rows; the cache wrote beyond its capacity"
            )
        offset_arr = offset.astype(mx.int32).reshape(1)
    else:
        offset_int = int(offset)
        if offset_int <= 0 or offset_int > capacity:
            return _bail("offset_range")
        offset_arr = mx.array([offset_int], dtype=mx.int32)

    blocks = _static_blocks(capacity, max_offset)
    if blocks <= 0 or blocks % 32:
        return _bail("blocks_geometry")

    kernel = _quant_partials_kernel()
    reduce_kernel = _paged_reduce_kernel()
    if kernel is None or reduce_kernel is None:
        return _bail("kernel_unavailable")

    # int8 buffers reach Metal as uint8 pointers; the kernel casts per KBITS.
    k_q_view = k_q.view(mx.uint8) if bits == 8 else k_q
    v_q_view = v_q.view(mx.uint8) if bits == 8 else v_q

    partial_shape = (bsz, hq, q_len, blocks, d)
    stats_shape = (bsz, hq, q_len, blocks)
    partial_dtype = unnormalized_partials_dtype(queries.dtype)
    partials, sums, maxs = kernel(
        inputs=[
            queries,
            k_q_view,
            k_scale,
            v_q_view,
            v_scale,
            offset_arr,
            capacity,
            capacity,
            float(scale),
            int(blocks),
        ],
        template=[
            ("InT", queries.dtype),
            ("PartT", partial_dtype),
            ("D", d),
            ("V", d),
            ("GQA_F", gqa_factor),
            ("QL", q_len),
            ("KBITS", bits),
            ("HKV", hk if token_major else 1),
            ("TOKEN_MAJOR", 1 if token_major else 0),
        ],
        grid=(hk * 32, gqa_factor, blocks),
        threadgroup=(32, gqa_factor, 1),
        output_shapes=[partial_shape, stats_shape, stats_shape],
        output_dtypes=[partial_dtype, mx.float32, mx.float32],
    )

    (out,) = reduce_kernel(
        inputs=[partials, sums, maxs, int(blocks)],
        template=[
            ("InT", queries.dtype),
            ("V", d),
        ],
        grid=(bsz * hq * reduce_tg, q_len, 1),
        threadgroup=(reduce_tg, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return out
