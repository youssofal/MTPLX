"""Dense-logit top-k/logsumexp kernels for speculative sampling probes.

The verifier already produces dense target logits.  The default sampler path
then asks MLX to argpartition the full vocabulary and separately compute a
full-vocab logsumexp.  This module keeps the same exact sampling contract at
the Python boundary, but replaces the large-vocab top-k stage with tile-local
Metal work and a much smaller global merge.

This is intentionally opt-in.  It changes numerical reduction order for the
logsumexp denominator, so callers must gate it with distribution/sampled-output
QA before promoting it.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def fused_logits_topk_enabled() -> bool:
    return _env_truthy("MTPLX_FUSED_LOGITS_TOPK")


def _max_tile_size() -> int:
    from mtplx.kernels.hc_prefill import device_threadgroup_cap

    return 1024 if int(device_threadgroup_cap()) >= 1024 else 512


def _tile_size_from_env(default: int = 256) -> int:
    try:
        tile_size = int(os.environ.get("MTPLX_FUSED_LOGITS_TOPK_TILE") or default)
    except ValueError:
        tile_size = default
    max_tile = _max_tile_size()
    if tile_size < 64:
        return 64
    if tile_size > max_tile:
        return max_tile
    # The kernels use one thread per tile element and are cached per tile size.
    # Keep this to common Metal-friendly powers of two.
    for candidate in (64, 128, 256, 512, 1024):
        if candidate > max_tile:
            break
        if tile_size <= candidate:
            return candidate
    return min(256, max_tile)


@lru_cache(maxsize=16)
def _tile_topk_kernel(top_k: int, tile_size: int, dtype: mx.Dtype):
    if not mx.metal.is_available():
        return None
    if top_k <= 0 or top_k > 64:
        return None
    if tile_size not in {64, 128, 256, 512, 1024}:
        return None

    header = f"""
        using namespace metal;

        constant constexpr int TOPK = {int(top_k)};
        constant constexpr int TILE = {int(tile_size)};
    """
    source = _METAL["_tile_topk_kernel.source"]
    return mx.fast.metal_kernel(
        name=f"mtplx_logits_tile_topk_k{int(top_k)}_t{int(tile_size)}",
        input_names=["logits", "row_count", "vocab_size", "temperature"],
        output_names=["tile_values", "tile_indices", "tile_max"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _tile_exp_sum_kernel(tile_size: int, dtype: mx.Dtype):
    if not mx.metal.is_available():
        return None
    if tile_size not in {64, 128, 256, 512, 1024}:
        return None

    header = f"""
        using namespace metal;

        constant constexpr int TILE = {int(tile_size)};
    """
    source = _METAL["_tile_exp_sum_kernel.source"]
    return mx.fast.metal_kernel(
        name=f"mtplx_logits_tile_exp_sum_t{int(tile_size)}",
        input_names=["logits", "global_max", "row_count", "vocab_size", "temperature"],
        output_names=["tile_sums"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def dense_logits_topk_logsumexp(
    logits: mx.array,
    *,
    top_k: int,
    temperature: float,
    tile_size: int | None = None,
) -> tuple[mx.array, mx.array] | None:
    """Return sorted top-k token ids and full-distribution probabilities.

    The returned probabilities are ``exp(top_value - logsumexp(full_vocab))``;
    top-p filtering/renormalization remains in Python so this can slot behind
    the existing sparse sampler without changing the public semantics.
    """

    if not mx.metal.is_available():
        return None
    if temperature <= 0 or top_k <= 0 or top_k > 64:
        return None
    if logits.ndim < 1:
        return None
    if logits.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return None

    rows = mx.contiguous(logits.reshape(-1, logits.shape[-1]))
    row_count = int(rows.shape[0])
    vocab_size = int(rows.shape[1])
    if row_count <= 0 or vocab_size <= 0:
        return None
    k = min(int(top_k), vocab_size)
    resolved_tile = _tile_size_from_env() if tile_size is None else int(tile_size)
    if resolved_tile not in {64, 128, 256, 512, 1024}:
        return None
    resolved_tile = min(resolved_tile, _max_tile_size())
    tile_count = (vocab_size + resolved_tile - 1) // resolved_tile

    topk_kernel = _tile_topk_kernel(k, resolved_tile, rows.dtype)
    sum_kernel = _tile_exp_sum_kernel(resolved_tile, rows.dtype)
    if topk_kernel is None or sum_kernel is None:
        return None

    tile_values, tile_indices, tile_max = topk_kernel(
        inputs=[
            rows,
            mx.array(row_count, dtype=mx.int32),
            mx.array(vocab_size, dtype=mx.int32),
            mx.array(float(temperature), dtype=mx.float32),
        ],
        template=[("T", rows.dtype)],
        grid=(tile_count * resolved_tile, row_count, 1),
        threadgroup=(resolved_tile, 1, 1),
        output_shapes=[
            (row_count, tile_count, k),
            (row_count, tile_count, k),
            (row_count, tile_count),
        ],
        output_dtypes=[mx.float32, mx.int32, mx.float32],
    )
    global_max = mx.max(tile_max, axis=-1)
    (tile_sums,) = sum_kernel(
        inputs=[
            rows,
            global_max,
            mx.array(row_count, dtype=mx.int32),
            mx.array(vocab_size, dtype=mx.int32),
            mx.array(float(temperature), dtype=mx.float32),
        ],
        template=[("T", rows.dtype)],
        grid=(tile_count * resolved_tile, row_count, 1),
        threadgroup=(resolved_tile, 1, 1),
        output_shapes=[(row_count, tile_count)],
        output_dtypes=[mx.float32],
    )
    log_total = mx.log(mx.sum(tile_sums, axis=-1)) + global_max

    candidate_values = tile_values.reshape(row_count, tile_count * k)
    candidate_indices = tile_indices.reshape(row_count, tile_count * k)
    selected = mx.argpartition(-candidate_values, kth=k - 1, axis=-1)[:, :k]
    top_values = mx.take_along_axis(candidate_values, selected, axis=-1)
    top_indices = mx.take_along_axis(candidate_indices, selected, axis=-1)
    order = mx.argsort(-top_values, axis=-1)
    top_values = mx.take_along_axis(top_values, order, axis=-1)
    top_indices = mx.take_along_axis(top_indices, order, axis=-1)
    top_probs_full = mx.exp(top_values - log_total[:, None])
    return top_indices, top_probs_full
