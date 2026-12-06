"""One-dispatch K/V row gather for the Qwen4 fixed-M4 QSA verifier.

Each row of the verify step's attention reads the key and value rows its indexer selected. The stock form is
two gathers (``mx.take`` of the keys, then of the values, along the bank's token axis,
``qwen4_exp._qsa_stock_rows_gather_kv``); this is one launch that copies both, four values a thread.

A copy is exact at any size, so the kernel takes its sizes from the bank it is bound to (key-and-value heads,
head dim, capacity) and from the selection (rows, selected rows), in the bank's own float type: Flash-Next's
two heads, a dense 27B's four, an FP16 sibling's float16. Flash-Next's geometry builds the very kernel it always
built (same name, same source). Every bind checks one gather of the bank's own arrays against the two stock
gathers, bit for bit; a difference, or a head dim the four-wide copy cannot read, keeps the stock gathers for
that bank, counted under the ``selected_row_gather`` fence (``mtplx.backends.fences``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import mlx.core as mx

#: Flash-Next's geometry: its kernel keeps the name it has always had.
_FLASH_NEXT = (2, 4, 2052, 256)
_VECTOR_WIDTH = 4
_THREADS = 256
#: Hard Metal hardware limit on threadgroups per grid dimension.
MAX_METAL_GRID_TGS = 65535
#: Rows and selected rows of the first-use check (a selection of the bank's own rows).
_PROBE_ROWS = 4
_PROBE_SELECTED = 64
FENCE = "selected_row_gather"


def _legacy_flash_next_16k(capacity: int, h_kv: int, rows: int, selected: int, head_dim: int) -> bool:
    return int(capacity) == 16_384 and (int(h_kv), int(rows), int(selected), int(head_dim)) == _FLASH_NEXT


@lru_cache(maxsize=None)
def _fused_kv_gather_kernel(capacity: int, h_kv: int, rows: int, selected: int, head_dim: int):
    geometry = (h_kv, rows, selected, head_dim)
    suffix = "" if geometry == _FLASH_NEXT else f"_h{h_kv}_r{rows}_s{selected}_d{head_dim}"
    return mx.fast.metal_kernel(
        name=f"mtplx_qwen4_qsa_m4_fused_kv_gather_c{capacity}{suffix}",
        input_names=["keys", "values", "token_idx"],
        output_names=["selected_keys", "selected_values"],
        source=_source(capacity, h_kv, rows, selected, head_dim),
        ensure_row_contiguous=True,
    )


def _source(capacity: int, h_kv: int, rows: int, selected: int, head_dim: int) -> str:
    if _legacy_flash_next_16k(capacity, h_kv, rows, selected, head_dim):
        return f"""
        constexpr uint H_KV = {h_kv};
        constexpr uint ROWS = {rows};
        constexpr uint SELECTED = {selected};
        constexpr uint HEAD_DIM = {head_dim};
        constexpr uint VECTORS_PER_HEAD = {head_dim // _VECTOR_WIDTH};
        constexpr uint CAPACITY = {capacity};

        uint output = thread_position_in_grid.x;
        if (output >= H_KV * ROWS * SELECTED * VECTORS_PER_HEAD) return;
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
    return f"""
        constexpr size_t H_KV = {h_kv}ul;
        constexpr size_t ROWS = {rows}ul;
        constexpr size_t SELECTED = {selected}ul;
        constexpr size_t HEAD_DIM = {head_dim}ul;
        constexpr size_t VECTORS_PER_HEAD = {head_dim // _VECTOR_WIDTH}ul;
        constexpr size_t CAPACITY = {capacity}ul;
        constexpr size_t TOTAL_VECS = H_KV * ROWS * SELECTED * VECTORS_PER_HEAD;

        const device vec<T, 4>* keys4 =
            reinterpret_cast<const device vec<T, 4>*>(keys);
        const device vec<T, 4>* values4 =
            reinterpret_cast<const device vec<T, 4>*>(values);
        device vec<T, 4>* selected_keys4 =
            reinterpret_cast<device vec<T, 4>*>(selected_keys);
        device vec<T, 4>* selected_values4 =
            reinterpret_cast<device vec<T, 4>*>(selected_values);

        const size_t stride = size_t(threads_per_grid.x);
        for (size_t output = size_t(thread_position_in_grid.x);
             output < TOTAL_VECS;
             output += stride) {{
            size_t dimension = output % VECTORS_PER_HEAD;
            size_t selected_offset = (output / VECTORS_PER_HEAD) % (ROWS * SELECTED);
            size_t head = output / (VECTORS_PER_HEAD * ROWS * SELECTED);
            size_t token = size_t(ulong(token_idx[selected_offset]));
            size_t input = (head * CAPACITY + token) * VECTORS_PER_HEAD + dimension;
            selected_keys4[output] = keys4[input];
            selected_values4[output] = values4[input];
        }}
    """


def _fused_gather(capacity: int) -> Callable[[mx.array, mx.array, mx.array], tuple[mx.array, mx.array]]:
    def gather(keys: mx.array, values: mx.array, token_idx: mx.array) -> tuple[mx.array, mx.array]:
        if keys.dtype not in (mx.bfloat16, mx.float16) or values.dtype != keys.dtype:
            raise ValueError(
                "Qwen4 fixed-M4 fused K/V gather requires matching BF16 or FP16 "
                f"keys and values; got keys={keys.dtype}, values={values.dtype}"
            )
        h_kv, head_dim = int(keys.shape[1]), int(keys.shape[-1])
        rows, selected = (int(size) for size in token_idx.shape)
        shape = (1, h_kv, rows, selected, head_dim)
        total_vecs = h_kv * rows * selected * (head_dim // _VECTOR_WIDTH)
        if _legacy_flash_next_16k(capacity, h_kv, rows, selected, head_dim):
            grid_x = total_vecs
        else:
            tgs = min(max(1, (total_vecs + _THREADS - 1) // _THREADS), MAX_METAL_GRID_TGS)
            grid_x = tgs * _THREADS
        return tuple(
            _fused_kv_gather_kernel(capacity, h_kv, rows, selected, head_dim)(
                inputs=[keys, values, token_idx],
                template=[("T", keys.dtype)],
                grid=(grid_x, 1, 1),
                threadgroup=(_THREADS, 1, 1),
                output_shapes=[shape, shape],
                output_dtypes=[keys.dtype, values.dtype],
            )
        )

    return gather


def _why_not(capacity: int, keys: mx.array, values: mx.array) -> str:
    """Why this bank's layout is one the copy cannot read; "" when it can."""

    if keys.ndim != 4 or tuple(keys.shape) != tuple(values.shape) or keys.dtype != values.dtype:
        return f"keys {tuple(keys.shape)} {keys.dtype} and values {tuple(values.shape)} {values.dtype} are not one bank"
    if keys.shape[0] != 1 or keys.shape[2] != capacity:
        return f"the bank is {tuple(keys.shape)}, not [1, heads, {capacity}, head dim]"
    if keys.shape[-1] % _VECTOR_WIDTH:
        return f"head dim is {keys.shape[-1]}: the gather copies four values a thread"
    if keys.dtype not in (mx.bfloat16, mx.float16):
        return f"the bank is {keys.dtype}; the copy moves 16-bit values"
    return ""


def _first_use_check(gather, keys: mx.array, values: mx.array) -> str:
    """One gather of the bank's own rows against the two stock gathers; "" when every bit agrees."""

    from mtplx.models.qwen4_exp import _qsa_stock_rows_gather_kv

    import numpy as np

    capacity = int(keys.shape[2])
    # Rows of the bank in an order no stride can fake, with both ends of its token axis.
    picked = (np.arange(_PROBE_ROWS * _PROBE_SELECTED, dtype=np.int64) * 7919 + 17) % capacity
    picked[0], picked[-1] = 0, capacity - 1
    token_idx = mx.array(picked.astype(np.int32).reshape(_PROBE_ROWS, _PROBE_SELECTED))
    fused_keys, fused_values = gather(keys, values, token_idx)
    stock_keys, stock_values = _qsa_stock_rows_gather_kv(keys, values, token_idx)
    same = mx.array_equal(fused_keys, stock_keys) & mx.array_equal(fused_values, stock_values)
    mx.eval(same)
    return "" if bool(same.item()) else "the one-launch gather differs from the two stock gathers on this bank"


def bind_qwen4_qsa_m4_fused_kv_gather(
    *, capacity: int, keys: mx.array | None = None, values: mx.array | None = None
) -> Callable[[mx.array, mx.array, mx.array], tuple[mx.array, mx.array]]:
    """The gather for a bank of ``capacity`` rows, bound once at cache install.

    Given the bank's own ``keys`` and ``values`` (the verify bank passes them), the layout is read and the
    gather checked on them first: a bank the copy cannot read, or a check that differs, gets the stock gathers,
    and the decline is counted under the fence. Without them the gather is bound unchecked (the suites).
    """

    capacity = int(capacity)
    if capacity < 16_384 or capacity % 4:
        raise ValueError(
            "Qwen4 fixed-M4 fused K/V gather requires a 16K context cache "
            "whose capacity is divisible by the QSA ratio"
        )
    gather = _fused_gather(capacity)
    if keys is None or values is None:
        return gather
    why = _why_not(capacity, keys, values) or _first_use_check(gather, keys, values)
    if not why:
        return gather
    from mtplx.backends import fences
    from mtplx.models.qwen4_exp import _qsa_stock_rows_gather_kv

    fences.count_decline(FENCE, why)
    print(f"[mtplx] {FENCE}: this bank keeps the two stock gathers: {why}", flush=True)
    return _qsa_stock_rows_gather_kv
