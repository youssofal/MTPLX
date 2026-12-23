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

"""Paged-KV variant of MLX vector two-pass SDPA for tiny verify windows.

This is an opt-in verifier-correctness probe.  It keeps the vLLM-style physical
page layout, but matches MLX's vector two-pass reduction topology instead of
using the vLLM-Metal online softmax kernel.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from mtplx.metal_files import metal_beside
from .hc_prefill import M1_MAX_THREADS, device_threadgroup_cap
from .sdpa_2pass import _compute_blocks, unnormalized_partials_dtype

_METAL = metal_beside(__file__)


@lru_cache(maxsize=2)
def _paged_partials_kernel(*, has_window: bool = False):
    if not mx.metal.is_available():
        return None

    if has_window:
        loop_header = (
            "for (int rel_n = block_idx; "
            "rel_n < (N - window_start); rel_n += blocks) {"
        )
        loop_prefix = "const int n = window_start + rel_n;"
    else:
        loop_header = "for (int n = block_idx; n < N; n += blocks) {"
        loop_prefix = ""

    source = _METAL["_paged_partials_kernel.source"]
    source = source.replace("__LOOP_HEADER__", loop_header).replace(
        "__LOOP_PREFIX__",
        loop_prefix,
    )
    input_names = [
        "queries",
        "key_cache",
        "value_cache",
        "N",
    ]
    if has_window:
        input_names.append("window_start")
    input_names.extend(["scale", "blocks"])
    return mx.fast.metal_kernel(
        name=(
            "mtplx_sdpa_2pass_paged_window_partials"
            if has_window
            else "mtplx_sdpa_2pass_paged_partials"
        ),
        input_names=input_names,
        output_names=["partials", "sums", "maxs"],
        source=source,
    )


@lru_cache(maxsize=1)
def _paged_reduce_kernel():
    if not mx.metal.is_available():
        return None

    source = _METAL["_paged_reduce_kernel.source"]
    return mx.fast.metal_kernel(
        name="mtplx_sdpa_2pass_paged_reduce",
        input_names=["partials", "sums", "maxs", "blocks"],
        output_names=["out"],
        source=source,
    )


@lru_cache(maxsize=1)
def _paged_partials_dynamic_offset_kernel():
    if not mx.metal.is_available():
        return None

    source = _METAL["_paged_partials_dynamic_offset_kernel.source"]
    return mx.fast.metal_kernel(
        name="mtplx_sdpa_2pass_paged_dynamic_offset_partials",
        input_names=["queries", "key_cache", "value_cache", "offset", "scale", "blocks"],
        output_names=["partials", "sums", "maxs"],
        source=source,
    )


def sdpa_2pass_paged_tail(
    *,
    queries: mx.array,
    key_cache: mx.array,
    value_cache: mx.array,
    offset: int,
    block_size: int,
    scale: float,
    mask: Any = None,
    max_q_len: int = 16,
    sliding_window: int = -1,
) -> mx.array | None:
    """Return causal SDPA over contiguous logical tokens stored in KV pages."""

    if not mx.metal.is_available():
        return None
    if mask is not None and not (isinstance(mask, str) and mask == "causal"):
        return None
    if queries.ndim != 4 or key_cache.ndim != 4 or value_cache.ndim != 4:
        return None
    bsz, hq, q_len, d = queries.shape
    if int(bsz) != 1:
        return None
    if q_len <= 0 or q_len > int(max_q_len):
        return None
    if int(offset) <= 0 or int(offset) > int(key_cache.shape[0]) * int(block_size):
        return None
    if int(block_size) != int(key_cache.shape[1]) or int(block_size) != int(value_cache.shape[1]):
        return None
    hk = int(key_cache.shape[2])
    kd = int(key_cache.shape[3])
    vdim = int(value_cache.shape[3])
    if kd != int(d) or int(value_cache.shape[2]) != hk:
        return None
    if int(d) not in {64, 96, 128, 256} or vdim not in {64, 96, 128, 256}:
        return None
    if int(d) != vdim:
        return None
    if hk <= 0 or int(hq) % hk:
        return None
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return None
    if key_cache.dtype != queries.dtype or value_cache.dtype != queries.dtype:
        return None

    tg_cap = device_threadgroup_cap()
    max_partials_tg = 1024 if tg_cap >= 1024 else M1_MAX_THREADS
    reduce_tg = 1024 if tg_cap >= 1024 else 512
    queries = mx.contiguous(queries)
    gqa_factor = int(hq) // hk
    if 32 * gqa_factor * int(q_len) > max_partials_tg:
        return None
    window_start = 0
    if int(sliding_window) > 0:
        window_start = max(0, int(offset) - int(sliding_window))
    effective_offset = int(offset) - int(window_start)
    if effective_offset <= 0:
        return None

    blocks = _compute_blocks(gqa_factor * int(q_len), effective_offset)
    if blocks <= 0 or blocks % 32:
        return None

    has_window = window_start > 0
    partials_kernel = _paged_partials_kernel(has_window=has_window)
    reduce_kernel = _paged_reduce_kernel()
    if partials_kernel is None or reduce_kernel is None:
        return None

    partial_shape = (int(bsz), int(hq), int(q_len), int(blocks), int(vdim))
    stats_shape = (int(bsz), int(hq), int(q_len), int(blocks))
    partial_dtype = unnormalized_partials_dtype(queries.dtype)
    partial_inputs = [
        queries,
        key_cache,
        value_cache,
        int(offset),
    ]
    if has_window:
        partial_inputs.append(int(window_start))
    partial_inputs.extend([float(scale), int(blocks)])
    partials, sums, maxs = partials_kernel(
        inputs=partial_inputs,
        template=[
            ("InT", queries.dtype),
            ("PartT", partial_dtype),
            ("D", int(d)),
            ("V", int(vdim)),
            ("Hk", int(hk)),
            ("PAGE_SIZE", int(block_size)),
        ],
        grid=(hk * 32, int(bsz) * gqa_factor, int(blocks) * int(q_len)),
        threadgroup=(32, gqa_factor, int(q_len)),
        output_shapes=[partial_shape, stats_shape, stats_shape],
        output_dtypes=[partial_dtype, mx.float32, mx.float32],
    )

    (out,) = reduce_kernel(
        inputs=[partials, sums, maxs, int(blocks)],
        template=[
            ("InT", queries.dtype),
            ("V", int(vdim)),
        ],
        grid=(int(bsz) * int(hq) * reduce_tg, int(q_len), 1),
        threadgroup=(reduce_tg, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return out


def sdpa_2pass_paged_tail_dynamic_offset(
    *,
    queries: mx.array,
    key_cache: mx.array,
    value_cache: mx.array,
    offset: mx.array,
    block_size: int,
    scale: float,
    mask: Any = None,
    max_q_len: int = 16,
    max_offset: int | None = None,
) -> mx.array | None:
    """Paged causal SDPA with an MLX-array offset for compiled cache state.

    This variant is intentionally conservative: it uses a static block count
    derived from the cache capacity so the compiled graph can treat ``offset``
    as a data input/output instead of a Python integer captured at trace time.
    """

    if not mx.metal.is_available():
        return None
    if mask is not None and not (isinstance(mask, str) and mask == "causal"):
        return None
    if queries.ndim != 4 or key_cache.ndim != 4 or value_cache.ndim != 4:
        return None
    if not isinstance(offset, mx.array) or offset.size != 1:
        return None
    bsz, hq, q_len, d = queries.shape
    if int(bsz) != 1:
        return None
    if q_len <= 0 or q_len > int(max_q_len):
        return None
    if int(block_size) != int(key_cache.shape[1]) or int(block_size) != int(value_cache.shape[1]):
        return None
    hk = int(key_cache.shape[2])
    kd = int(key_cache.shape[3])
    vdim = int(value_cache.shape[3])
    if kd != int(d) or int(value_cache.shape[2]) != hk:
        return None
    if int(d) not in {64, 96, 128, 256} or vdim not in {64, 96, 128, 256}:
        return None
    if int(d) != vdim:
        return None
    if hk <= 0 or int(hq) % hk:
        return None
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return None
    if key_cache.dtype != queries.dtype or value_cache.dtype != queries.dtype:
        return None

    tg_cap = device_threadgroup_cap()
    max_partials_tg = 1024 if tg_cap >= 1024 else M1_MAX_THREADS
    reduce_tg = 1024 if tg_cap >= 1024 else 512
    queries = mx.contiguous(queries)
    gqa_factor = int(hq) // hk
    if 32 * gqa_factor * int(q_len) > max_partials_tg:
        # Metal threadgroup ceiling: BD(32) x gqa x q_len rows must fit in
        # device threadgroup budget (704 on M1/M2, 1024 on M3+). Launching
        # past it raises; decline instead (2026-08-26, found by the elide test).
        return None
    capacity = int(key_cache.shape[0]) * int(block_size)
    static_offset = int(max_offset) if max_offset is not None else capacity
    static_offset = max(1, min(static_offset, capacity))
    blocks = _compute_blocks(gqa_factor * int(q_len), static_offset)
    if blocks <= 0 or blocks % 32:
        return None

    partials_kernel = _paged_partials_dynamic_offset_kernel()
    reduce_kernel = _paged_reduce_kernel()
    if partials_kernel is None or reduce_kernel is None:
        return None

    # A 0-d size-1 array passes the gate above but binds BY VALUE in
    # mx.fast.metal_kernel, so the source's ``offset[0]`` fails to compile
    # (the TensorOffset adapter hands a 0-d offset; serve hands shape [1]).
    # Reshape to [1] so the offset always binds as a device pointer.
    offset_input = offset.astype(mx.int32).reshape(1)

    partial_shape = (int(bsz), int(hq), int(q_len), int(blocks), int(vdim))
    stats_shape = (int(bsz), int(hq), int(q_len), int(blocks))
    partial_dtype = unnormalized_partials_dtype(queries.dtype)
    partials, sums, maxs = partials_kernel(
        inputs=[
            queries,
            key_cache,
            value_cache,
            offset_input,
            float(scale),
            int(blocks),
        ],
        template=[
            ("InT", queries.dtype),
            ("PartT", partial_dtype),
            ("D", int(d)),
            ("V", int(vdim)),
            ("Hk", int(hk)),
            ("PAGE_SIZE", int(block_size)),
        ],
        grid=(hk * 32, int(bsz) * gqa_factor, int(blocks) * int(q_len)),
        threadgroup=(32, gqa_factor, int(q_len)),
        output_shapes=[partial_shape, stats_shape, stats_shape],
        output_dtypes=[partial_dtype, mx.float32, mx.float32],
    )

    (out,) = reduce_kernel(
        inputs=[partials, sums, maxs, int(blocks)],
        template=[
            ("InT", queries.dtype),
            ("V", int(vdim)),
        ],
        grid=(int(bsz) * int(hq) * reduce_tg, int(q_len), 1),
        threadgroup=(reduce_tg, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return out
