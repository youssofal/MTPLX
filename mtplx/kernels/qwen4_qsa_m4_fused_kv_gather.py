"""One-dispatch K/V row gather for the Qwen4 fixed-verify QSA verifier."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import mlx.core as mx

_H_KV = 2
_ROWS = 4
_SELECTED = 2052
_HEAD_DIM = 256
_VECTOR_WIDTH = 4
_THREADGROUP_SIZE = 256
_SUPPORTED_DTYPES = {
    mx.bfloat16: "bf16",
    mx.float16: "fp16",
}


@cache
def _fused_kv_gather_kernel(
    capacity: int,
    rows: int = _ROWS,
    h_kv: int = _H_KV,
    selected: int = _SELECTED,
    head_dim: int = _HEAD_DIM,
    dtype_tag: str = "bf16",
):
    vectors_per_head = head_dim // _VECTOR_WIDTH
    total_vectors = h_kv * rows * selected * vectors_per_head
    source = f"""
        constexpr uint H_KV = {h_kv};
        constexpr uint ROWS = {rows};
        constexpr uint SELECTED = {selected};
        constexpr uint HEAD_DIM = {head_dim};
        constexpr uint VECTORS_PER_HEAD = {vectors_per_head};
        constexpr uint CAPACITY = {capacity};
        constexpr uint TOTAL_VECTORS = {total_vectors};

        uint output = thread_position_in_grid.x;
        if (output >= TOTAL_VECTORS) return;
        uint dimension = output % VECTORS_PER_HEAD;
        uint selected_offset = (output / VECTORS_PER_HEAD) % (ROWS * SELECTED);
        uint head = output / (VECTORS_PER_HEAD * ROWS * SELECTED);
        uint token = uint(token_idx[selected_offset]);
        uint input = (head * CAPACITY + token) * VECTORS_PER_HEAD + dimension;
        const device vec<T, 4>* keys4 =
            reinterpret_cast<const device vec<T, 4>*>(keys);
        const device vec<T, 4>* values4 =
            reinterpret_cast<const device vec<T, 4>*>(values);
        device vec<T, 4>* selected_keys4 =
            reinterpret_cast<device vec<T, 4>*>(selected_keys);
        device vec<T, 4>* selected_values4 =
            reinterpret_cast<device vec<T, 4>*>(selected_values);
        selected_keys4[output] = keys4[input];
        selected_values4[output] = values4[input];
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_qsa_r{rows}_fused_kv_gather_c{capacity}_{dtype_tag}",
        input_names=["keys", "values", "token_idx"],
        output_names=["selected_keys", "selected_values"],
        source=source,
        ensure_row_contiguous=True,
    )


def bind_qwen4_qsa_m4_fused_kv_gather(
    capacity: int,
    *,
    rows: int = _ROWS,
    h_kv: int = _H_KV,
    selected: int = _SELECTED,
    head_dim: int = _HEAD_DIM,
    dtype: mx.Dtype = mx.bfloat16,
) -> Callable[[mx.array, mx.array, mx.array], tuple[mx.array, mx.array]]:
    """Bind the fixed-verify QSA K/V gather geometry once at cache install."""

    capacity = int(capacity)
    if capacity < 16_384 or capacity % 4:
        raise ValueError(
            "Qwen4 fixed-M4 fused K/V gather requires a 16K context cache "
            "whose capacity is divisible by the QSA ratio"
        )
    rows = int(rows)
    if not (1 <= rows <= 8):
        raise ValueError(
            f"Qwen4 fixed-verify fused K/V gather requires rows in 1..8; got {rows}"
        )
    h_kv = int(h_kv)
    selected = int(selected)
    head_dim = int(head_dim)
    if h_kv <= 0 or selected <= 0 or head_dim <= 0 or head_dim % _VECTOR_WIDTH != 0:
        raise ValueError(
            f"Qwen4 fixed-verify fused K/V gather invalid geometry: "
            f"h_kv={h_kv}, selected={selected}, head_dim={head_dim}"
        )
    dtype_tag = _SUPPORTED_DTYPES.get(dtype)
    if dtype_tag is None:
        raise ValueError(
            f"Qwen4 fixed-verify fused K/V gather requires bfloat16 or float16; got {dtype}"
        )
    vectors_per_head = head_dim // _VECTOR_WIDTH
    total_vectors = h_kv * rows * selected * vectors_per_head
    output_shape = (1, h_kv, rows, selected, head_dim)
    kernel = _fused_kv_gather_kernel(
        capacity,
        rows,
        h_kv,
        selected,
        head_dim,
        dtype_tag,
    )

    def gather(
        keys: mx.array, values: mx.array, token_idx: mx.array
    ) -> tuple[mx.array, mx.array]:
        return kernel(
            inputs=[keys, values, token_idx],
            template=[("T", dtype)],
            grid=(total_vectors, 1, 1),
            threadgroup=(_THREADGROUP_SIZE, 1, 1),
            output_shapes=[output_shape, output_shape],
            output_dtypes=[dtype, dtype],
        )

    return gather


bind_fused_kv_gather = bind_qwen4_qsa_m4_fused_kv_gather
