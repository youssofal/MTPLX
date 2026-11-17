"""8-bit operand 4-bit-weight products (mtplx.kernels.qmm_operand8).

The kernels must compute exactly the arithmetic they promise (activations
rounded to int8 per row and weight group, integer group sums, float folds) to
float32 rounding, at aligned and ragged row counts and both group sizes, and
stay close to the 16-bit product (the lossy part). Needs an M5-class GPU.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels import qmm_operand8 as op8

pytestmark = pytest.mark.skipif(not op8.available(), reason="needs tensor units (M5 class)")


def _case(rows, k_dim, n_dim, group, seed=0, dtype=mx.bfloat16):
    mx.random.seed(seed)
    x = (mx.random.normal((rows, k_dim)) * 0.7).astype(dtype)
    weight = (mx.random.normal((n_dim, k_dim)) * 0.05).astype(dtype)
    w, scales, biases = mx.quantize(weight, group_size=group, bits=4)
    mx.eval(x, w, scales, biases)
    return x, w, scales, biases


def _rel(a, b):
    a = np.array(a.astype(mx.float32), dtype=np.float64)
    b = np.array(b.astype(mx.float32), dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b**2)), 1e-30))


@pytest.mark.parametrize(
    "rows,k_dim,n_dim,group",
    [(64, 256, 128, 64), (100, 512, 192, 64), (130, 256, 64, 32), (2048, 2048, 256, 64)],
)
def test_the_kernels_compute_their_arithmetic(rows, k_dim, n_dim, group):
    x, w, scales, biases = _case(rows, k_dim, n_dim, group)
    assert op8.applies(x, w, scales, biases, group_size=group, bits=4)
    got = op8.quantized_matmul(x, w, scales, biases, group_size=group)
    want = op8.reference(x, w, scales, biases, group_size=group)
    exact = mx.quantized_matmul(x, w, scales, biases, transpose=True, group_size=group, bits=4)
    mx.eval(got, want, exact)
    assert got.shape == (rows, n_dim) and got.dtype == x.dtype
    # The promised arithmetic, to the bf16 output rounding.
    assert _rel(got, want) < 4e-3
    # The lossy part: within about a percent of the 16-bit product.
    assert _rel(got, exact) < 2e-2


def test_quantize_rows_matches_its_definition():
    x, *_ = _case(70, 256, 64, 64)
    xq, xs, xsum = op8.quantize_rows(x, 64)
    mx.eval(xq, xs, xsum)
    flat = np.array(x.astype(mx.float32)).reshape(70, 4, 64)
    amax = np.abs(flat).max(axis=-1)
    np.testing.assert_allclose(np.array(xs), amax / 127.0, rtol=1e-6)
    q = np.array(xq).astype(np.int32).reshape(70, 4, 64)
    assert np.abs(q).max() <= 127
    np.testing.assert_array_equal(q.sum(axis=-1), np.array(xsum))
    step = np.broadcast_to((amax / 127.0)[..., None], flat.shape)
    # Rounded to the nearest step: never more than half a step away.
    assert (np.abs(q * step - flat) <= step * 0.5 + 1e-6).all()


def test_layouts_it_does_not_cover_are_declined():
    x, w, scales, biases = _case(64, 256, 128, 64)
    assert not op8.applies(x[:8], w, scales, biases, group_size=64, bits=4)  # decode width
    assert not op8.applies(x, w, scales, biases, group_size=128, bits=4)
    assert not op8.applies(x, w, scales, biases, group_size=64, bits=8)
    assert not op8.applies(x, w, scales, None, group_size=64, bits=4)
