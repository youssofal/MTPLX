"""The expert sort's inverse permutation by one scatter equals the second sort it replaces.

``moe_sorted_gather.sort_rows`` sorts the routed rows of a prefill forward by
expert and returns the permutation that unsorts them. That permutation used to
be a second ``argsort``; the inverse of a permutation is unique, so one scatter
(``inv[order[i]] = i``) gives the same array, element for element.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx import moe_sorted_gather


def _routed(rows: int, experts: int = 512, top_k: int = 10, seed: int = 0) -> mx.array:
    mx.random.seed(seed)
    gates = mx.softmax(mx.random.normal((rows, experts)), axis=-1)
    return mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]


@pytest.mark.parametrize("rows", [7, 64, 2048, 3404, 4096])
def test_the_scatter_inverse_equals_the_second_sort(rows):
    flat = _routed(rows, seed=rows).flatten()
    order = mx.argsort(flat)
    expected = mx.argsort(order)
    got = moe_sorted_gather.inverse_permutation(order)
    assert got.dtype == expected.dtype
    assert mx.array_equal(got, expected).item()


def test_sort_rows_unsorts_to_the_original_rows():
    rows, hidden = 3404, 32  # past 32,767 routed rows, the width tests/test_qwen4_moe_sorted_rows.py pins
    indices = _routed(rows, seed=1)
    x = mx.random.normal((rows, hidden)).astype(mx.bfloat16)
    tokens, row_map, sorted_idx, inv_order = moe_sorted_gather.sort_rows(x, indices)
    flat = indices.flatten()
    order = mx.argsort(flat)
    assert mx.array_equal(inv_order, mx.argsort(order)).item()
    assert mx.array_equal(sorted_idx, flat[order]).item()
    # unsorting the sorted slots gives each token's own slots back, in routing order
    slots = mx.arange(rows * indices.shape[-1])
    assert mx.array_equal(slots[order][inv_order], slots).item()
    assert mx.array_equal(row_map[inv_order], (slots // indices.shape[-1]).astype(mx.uint32)).item()
