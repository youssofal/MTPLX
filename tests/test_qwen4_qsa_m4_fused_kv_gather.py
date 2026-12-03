from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.backends import fences
from mtplx.kernels import qwen4_qsa_m4_fused_kv_gather as fused
from mtplx.kernels.qwen4_qsa_m4_fused_kv_gather import (
    bind_qwen4_qsa_m4_fused_kv_gather,
)
from mtplx.models.qwen4_exp import (
    _qsa_rows_gather_kv_route,
    _qsa_stock_rows_gather_kv,
)

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="a Metal kernel")

#: The kernel's source before it read its sizes (Flash-Next's two heads of 256, 2,052 rows a verify row).
_FLASH_NEXT_SOURCE = """
        constexpr uint H_KV = 2;
        constexpr uint ROWS = 4;
        constexpr uint SELECTED = 2052;
        constexpr uint HEAD_DIM = 256;
        constexpr uint VECTORS_PER_HEAD = 64;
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


@pytest.fixture(autouse=True)
def _fresh_counts():
    fences.reset_declines()
    yield
    fences.reset_declines()


def _bank(heads: int, head_dim: int, dtype, capacity: int = 16_384, seed: int = 20260830):
    rng = np.random.default_rng(seed)
    keys = mx.array(rng.normal(size=(1, heads, capacity, head_dim)).astype(np.float32), dtype=dtype)
    values = mx.array(rng.normal(size=(1, heads, capacity, head_dim)).astype(np.float32), dtype=dtype)
    return keys, values


def _stock(keys, values, token_idx):
    heads, head_dim = keys.shape[1], keys.shape[-1]
    rows, selected = token_idx.shape
    flat = token_idx.reshape(-1)
    return (
        mx.take(keys, flat, axis=2).reshape(1, heads, rows, selected, head_dim),
        mx.take(values, flat, axis=2).reshape(1, heads, rows, selected, head_dim),
    )


@pytest.mark.parametrize(
    "heads, head_dim, dtype, selected",
    [
        (2, 256, mx.bfloat16, 2052),  # Flash-Next
        (4, 256, mx.bfloat16, 2052),  # a dense 27B on Flash-Next's blocks
        (2, 256, mx.float16, 2052),  # an FP16 sibling (M1, M2)
        (4, 128, mx.bfloat16, 100),
        (1, 64, mx.float16, 33),
    ],
    ids=["flash-next", "dense-27b", "fp16-sibling", "four-heads-of-128", "one-head-of-64"],
)
def test_fused_kv_gather_matches_two_stock_takes_at_every_bank_size(heads, head_dim, dtype, selected):
    capacity = 16_384
    keys, values = _bank(heads, head_dim, dtype, capacity)
    rng = np.random.default_rng(heads * 1000 + head_dim)
    token_idx = mx.array(rng.integers(0, capacity, size=(4, selected), dtype=np.int32))

    gather = bind_qwen4_qsa_m4_fused_kv_gather(capacity=capacity, keys=keys, values=values)
    assert gather is not _qsa_stock_rows_gather_kv  # bound, and its first-use check held on this bank
    selected_keys, selected_values = gather(keys, values, token_idx)
    stock_keys, stock_values = _stock(keys, values, token_idx)
    mx.eval(selected_keys, selected_values, stock_keys, stock_values)

    assert selected_keys.shape == stock_keys.shape == (1, heads, 4, selected, head_dim)
    assert selected_keys.dtype == selected_values.dtype == dtype
    assert bool(mx.array_equal(selected_keys, stock_keys).item())
    assert bool(mx.array_equal(selected_values, stock_values).item())
    assert fences.declines() == {}


def test_flash_next_builds_the_kernel_it_always_built():
    """Same name and the same source, character for character: nothing changes for the published packs."""

    assert fused._source(16_384, 2, 4, 2052, 256) == _FLASH_NEXT_SOURCE.replace("{capacity}", "16384")


def test_a_bank_the_copy_cannot_read_keeps_the_stock_gathers_and_is_counted():
    keys, values = _bank(2, 130, mx.bfloat16)

    gather = bind_qwen4_qsa_m4_fused_kv_gather(capacity=16_384, keys=keys, values=values)

    assert gather is _qsa_stock_rows_gather_kv
    assert fences.declines() == {"selected_row_gather": {"head dim is 130: the gather copies four values a thread": 1}}


def test_a_kernel_that_copies_wrong_is_caught_at_bind_and_the_bank_keeps_the_stock_gathers(monkeypatch):
    keys, values = _bank(4, 256, mx.bfloat16)
    real = fused._fused_gather

    def swapped(capacity):
        right = real(capacity)
        return lambda k, v, idx: tuple(reversed(right(k, v, idx)))  # keys where values belong

    monkeypatch.setattr(fused, "_fused_gather", swapped)

    gather = bind_qwen4_qsa_m4_fused_kv_gather(capacity=16_384, keys=keys, values=values)

    assert gather is _qsa_stock_rows_gather_kv
    assert fences.declines() == {
        "selected_row_gather": {"the one-launch gather differs from the two stock gathers on this bank": 1}
    }


def test_fused_kv_gather_rejects_non_production_capacity():
    with pytest.raises(ValueError, match="16K context"):
        bind_qwen4_qsa_m4_fused_kv_gather(capacity=4096)


def test_fused_kv_gather_routes_only_physical_m4():
    candidate = object()
    cache = SimpleNamespace(rows_gather_kv_m4=candidate)

    assert _qsa_rows_gather_kv_route(cache, 4) is candidate
    assert _qsa_rows_gather_kv_route(cache, 9) is _qsa_stock_rows_gather_kv
