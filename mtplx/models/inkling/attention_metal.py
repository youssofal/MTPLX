"""Inkling's chronological attention over grouped KV, with one sink per query."""

from functools import lru_cache

import mlx.core as mx
from mtplx.metal_files import metal_beside
from . import launch_limits

_METAL = metal_beside(__file__)


@lru_cache(maxsize=1)
def _prompt_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_streamed_attention",
        input_names=["q", "k", "v", "profiles", "sinks"],
        output_names=["out"],
        ensure_row_contiguous=False,
        header="#include <metal_simdgroup_matrix>\n",
        source=_METAL["_prompt_kernel.source"],
    )


def streamed_attention(query, key, value, profiles, sink, window):
    batch, heads, rows, width = query.shape
    result = _prompt_kernel()(
        inputs=[query, key, value, profiles, sink],
        template=[("T", query.dtype), ("WINDOW", window)],
        grid=(((rows + 15) // 16) * 256, heads, batch),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, rows, heads, width)],
        output_dtypes=[query.dtype],
    )[0]
    # The output projection consumes rows then heads. This is a view in both directions.
    return result.transpose(0, 2, 1, 3)


@lru_cache(maxsize=1)
def _grouped_mask_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_grouped_sink_mask",
        input_names=["profiles", "keys"],
        output_names=["mask"],
        ensure_row_contiguous=False,
        source=_METAL["_grouped_mask_kernel.source"],
    )


def grouped_sink_attention(query, key, value, profiles, sink, window):
    """One native SDPA sink per (head,row), sharing the original KV heads."""
    _, heads, rows, width = query.shape
    if window and key.shape[2] > window + rows - 1:
        start = key.shape[2] - (window + rows - 1)
        key, value = key[:, :, start:], value[:, :, start:]
    count = key.shape[2]
    shape = (1, heads * rows, 1, count)
    mask = _grouped_mask_kernel()(
        inputs=[profiles, key],
        template=[("T", query.dtype), ("WINDOW", window)],
        grid=(count, rows, heads),
        threadgroup=(min(128, count), 1, 1),
        output_shapes=[shape],
        output_dtypes=[query.dtype],
    )[0]
    # Flatten head first so integer division by the expanded GQA group still
    # maps every query row to the original KV head. Each sink stays independent.
    result = mx.fast.scaled_dot_product_attention(
        query.reshape(1, heads * rows, 1, width),
        key, value, scale=width**-0.5, mask=mask, sinks=sink[0].T.reshape(-1),
    )
    return result.reshape(query.shape)
