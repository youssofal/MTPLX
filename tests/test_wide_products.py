"""Dense 8-bit products of a round of many copied rows on the matrix units."""

import mlx.core as mx
import pytest

from mtplx.compile_state import compiled_step_body, wide_round_body
from mtplx.kernels import qwen4_qproduct, wide_products
from mtplx.kernels.one_read_group import matrix

units = pytest.mark.skipif(not (mx.metal.is_available() and wide_products.available()), reason="needs the GPU of an M5")


def _sample(k, n, dtype):
    return mx.random.normal((128, k), key=mx.random.key(k + n)).astype(dtype), matrix(k, n, dtype)


def _library(x, packed):
    return mx.quantized_matmul(x, *packed, group_size=64, bits=8)


@units
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("k, n", [(2048, 12352), (4096, 2048), (2048, 1024), (512, 2048), (2048, 256), (2048, 4096)])
def test_a_row_has_the_bits_it_has_in_a_full_piece_of_a_prompt(k, n, dtype):
    """The library's product of the same row among 2,048, for every shape a round of the 35B has."""
    x, packed = _sample(k, n, dtype)
    piece = _library(mx.tile(x, (16, 1)), packed)
    for rows in (9, 16, 24, 33, 104, 128):
        assert mx.array_equal(wide_products.product(x[:rows], *packed), piece[:rows]), rows


@units
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("k, n", [(4096, 256), (8192, 256), (256, 8192), (2048, 96)])
def test_where_the_library_cuts_a_sum_in_parts_it_is_no_further_from_the_exact_one(k, n, dtype):
    x, packed = _sample(k, n, dtype)
    codes, scales, biases = packed
    want = x.astype(mx.float32) @ mx.dequantize(codes, scales.astype(mx.float32), biases.astype(mx.float32), group_size=64, bits=8).T
    far = lambda got: float(mx.sqrt(mx.mean((got.astype(mx.float32) - want) ** 2) / mx.mean(want ** 2)))
    assert far(wide_products.product(x, *packed)) <= 1.02 * far(_library(mx.tile(x, (16, 1)), packed)[:128])


@units
def test_a_row_does_not_depend_on_the_rows_beside_it():
    packed = matrix(2048, 2048, mx.bfloat16)
    x = mx.random.normal((128, 2048), key=mx.random.key(1)).astype(mx.bfloat16)
    whole = wide_products.product(x, *packed)
    assert all(mx.array_equal(wide_products.product(x[:rows], *packed), whole[:rows]) for rows in (24, 65, 104))


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(wide_products, "_PROVEN", {})


@units
@pytest.mark.parametrize("honest", [True, False])
def test_each_shape_proves_itself_before_a_recorded_round_may_have_it(monkeypatch, caplog, fresh, honest):
    (x, packed), kernel = _sample(2048, 512, mx.bfloat16), wide_products.product
    serve = lambda: wide_products.serve(x[:24], *packed, bits=8, group_size=64)
    if not honest:
        monkeypatch.setattr(wide_products, "product", lambda x, *matrix: kernel(x, *matrix) + 1)
    with compiled_step_body():
        assert serve() is None  # nobody has looked yet
    with caplog.at_level("WARNING"):
        assert (serve() is not None) == honest
    with compiled_step_body():
        assert (serve() is not None) == honest
    assert ("the library's slower product for 2048 to 512" in caplog.text) != honest


@units
def test_only_a_wide_round_takes_it(monkeypatch, fresh):
    monkeypatch.setattr(qwen4_qproduct, "exact_product", lambda *_, **__: None)
    x, packed = _sample(2048, 256, mx.bfloat16)
    ask = lambda rows: qwen4_qproduct._maybe_nax_tile(
        x[None, :rows], *packed, rows=rows, k=2048, n=256, bits=8, group_size=64, mode="affine", one_row=False)
    assert ask(24) is None and not wide_products._PROVEN
    with wide_round_body(compiled=False):
        assert mx.array_equal(ask(24)[0], wide_products.product(x[:24], *packed)) and wide_products._PROVEN
        assert ask(8) is None  # as narrow as a check: its own kernels are there for that


@units
@pytest.mark.parametrize("change", [dict(bits=4), dict(group_size=32), dict(mode="lut4_lm"), dict(rows=8), dict(rows=129), dict(k=2048 + 32), dict(n=100), dict(dtype=mx.float32)])
def test_it_takes_only_what_it_is_written_for(change):
    shape = dict(rows=104, k=2048, n=256, dtype=mx.bfloat16, bits=8, group_size=64, mode="affine")
    ask = lambda rows, k, n, dtype, **packed: wide_products.serves(rows, k, n, dtype, **packed)
    assert ask(**shape) and not ask(**{**shape, **change})
