"""Faster dense products of a check that keep every bit: on the matrix units (M5), or from one read of the weights in a shared round."""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
from mlx import nn
import pytest

from mtplx import nax_detect
from mtplx.attention_context import row_stable_verify
from mtplx.kernels import launch_cuts, one_read_group, packed_products, qsa_group_attend, qwen4_qproduct
from mtplx.kernels.first_use import ProofCache

DTYPE = mx.bfloat16


def _ask(streams: int, rows: int, *, k: int = 2048, n: int = 4096, bits: int = 8, one_row: bool = False):
    side = mx.zeros((n, k // 64), dtype=DTYPE)
    return qwen4_qproduct.exact_product(
        mx.zeros((streams, rows, k), dtype=DTYPE), mx.zeros((n, k * bits // 32), dtype=mx.uint32), side, side,
        bits=bits, group_size=64, one_row=one_row)


@pytest.fixture
def served(monkeypatch):
    seen = []
    for name, kernel in (("units", packed_products), ("one read", one_read_group)):
        monkeypatch.setattr(kernel, "PROVEN", {DTYPE})
        monkeypatch.setattr(kernel, "product", lambda x, w, s, b, one_row=None, name=name: seen.append(
            (name, x.shape[0], one_row)) or mx.zeros((x.shape[0], w.shape[0]), dtype=DTYPE))
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(nax_detect, "dual_die_gpu", lambda: False)  # one die, wherever the tests run
    monkeypatch.setattr(packed_products, "_every", packed_products._every.__wrapped__)  # and no later test finds the answer
    return seen


def test_the_matrix_units_take_every_check_that_pays(served) -> None:
    assert _ask(1, 8).shape == (1, 8, 4096) and _ask(4, 3, n=12352, one_row=True).shape == (4, 3, 12352)
    assert _ask(1, 4) is None and _ask(1, 4, n=12352).shape == (1, 4, 12352)  # four rows cost what eight cost
    assert _ask(1, 4, n=248320) is None and _ask(1, 3, n=12352) is None
    assert _ask(8, 2).shape == (8, 2, 4096)
    assert _ask(5, 3, n=12352).shape == (5, 3, 12352)  # five agents with two drafts each
    assert _ask(5, 3, n=8192) is None and _ask(5, 3, n=4160) is None  # the library adds two halves apart, with other bits
    assert _ask(8, 2, one_row=True) is None and _ask(5, 3, n=12352, one_row=True) is None
    assert _ask(1, 17, n=12352) is None and _ask(1, 8, bits=4) is None and _ask(1, 8, k=2048 + 64) is None
    assert served == [("units", 8, False), ("units", 12, True), ("units", 4, False), ("units", 16, False), ("units", 15, False)]


def test_on_two_dies_the_library_changes_its_product_one_row_sooner(served, monkeypatch) -> None:
    monkeypatch.setattr(packed_products, "_every", lambda: 11)
    assert _ask(1, 11, n=8192).shape == (1, 11, 8192) and _ask(4, 3).shape == (4, 3, 4096)
    assert _ask(4, 3, n=8192) is None and _ask(4, 3, n=8192, one_row=True).shape == (4, 3, 8192)
    assert _ask(4, 3, n=12352).shape == (4, 3, 12352) and packed_products._rounded(12, 12352)


def test_on_two_dies_four_rows_of_one_chat_stay_with_the_library(served, monkeypatch) -> None:
    monkeypatch.setattr(nax_detect, "dual_die_gpu", lambda: True)
    assert _ask(1, 4, n=12352) is None and _ask(1, 4, n=9856) is None and served == []
    assert _ask(1, 5, n=9856).shape == (1, 5, 9856) and _ask(1, 8, n=12352).shape == (1, 8, 12352)
    assert _ask(2, 2, n=12352, one_row=True).shape == (2, 2, 12352)  # several chats: not timed there, so as on one die
    monkeypatch.setattr(nax_detect, "dual_die_gpu", lambda: False)
    assert _ask(1, 4, n=12352).shape == (1, 4, 12352)


def test_a_shared_round_reads_the_weights_once_where_there_are_no_matrix_units(served, monkeypatch) -> None:
    monkeypatch.setattr(packed_products, "PROVEN", set())
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert _ask(4, 3) is None  # one agent alone keeps its kernels
    with qwen4_qproduct.group_round():
        assert _ask(4, 3).shape == (4, 3, 4096) and _ask(4, 3, n=12352).shape == (4, 3, 12352)
        assert _ask(2, 2) is None  # the library reads the weights once for four rows as well
        assert _ask(8, 2) is None and _ask(4, 3, bits=4) is None
        monkeypatch.setattr(one_read_group, "PROVEN", set())
        assert _ask(4, 3) is None  # the check did not pass on this Mac
    assert served == [("one read", 12, None)] * 2


def test_each_module_asks_for_the_bits_of_the_kernel_it_had(served) -> None:
    """The rows kernel has one row's bits, the library's many-row product its own, a greedy check one row's everywhere."""

    linear = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8)
    linear.scales, linear.biases = linear.scales.astype(DTYPE), linear.biases.astype(DTYPE)
    module = qwen4_qproduct.QProductQuantizedLinear.wrap(linear, nax_gpu=True)
    x = mx.zeros((1, 16, 4096), dtype=DTYPE)
    orders = lambda: [module(x[:, :rows]) is not None and served.pop()[1:] for rows in (6, 8, 9, 12, 16)]
    assert orders() == [(6, True), (8, True), (9, False), (12, False), (16, False)]
    with row_stable_verify(True):
        module(x[:, :6]), module(x[:, :12])
        assert [one_row for _, _, one_row in served] == [True, True]


@pytest.mark.parametrize("switch, scored, on", [
    (None, False, {"packed_products", "one_read_group"}), ("a,-packed_products", True, {"one_read_group"}), ("0", True, set()),
    ("a,+group_attention", True, {"packed_products", "one_read_group", "group_attention"}),
    ("a,+group_attention", False, {"packed_products", "one_read_group"}),
])
def test_they_are_on_and_the_kernel_that_rounds_differently_is_not(tmp_path, monkeypatch, switch, scored, on) -> None:
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    if switch:
        monkeypatch.setenv(launch_cuts.ENV, switch)
    kernels = (packed_products, one_read_group, qsa_group_attend)
    for kernel in kernels:
        monkeypatch.setattr(kernel, "available", lambda: True)
        monkeypatch.setattr(kernel, "check", lambda dtype: (0, None))
        monkeypatch.setattr(kernel, "PROVEN", set())
    assert set(qwen4_qproduct.install_exact_kernels(DTYPE, ProofCache({"this": "Mac"}, tmp_path), scored=scored)) == on
    assert {k.CUT for k in kernels if DTYPE in k.PROVEN} == on


def test_other_bits_turn_a_kernel_off_by_name(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    monkeypatch.setattr(launch_cuts, "_DECLINED", {})
    for kernel in (packed_products, one_read_group):
        monkeypatch.setattr(kernel, "available", lambda: True)
        monkeypatch.setattr(kernel, "PROVEN", set())
    monkeypatch.setattr(one_read_group, "differ", lambda product, counts, k, n, dtype: [m for m in counts if m == 7])
    monkeypatch.setattr(packed_products, "differing", lambda rows, k, n, dtype, one_row: rows == 5 and n > 4096 and one_row)
    report = qwen4_qproduct.install_exact_kernels(DTYPE, ProofCache({"this": "Mac"}, tmp_path))
    assert report["one_read_group"]["refused"] == "other bits than the library at 7 rows of 1024 by 96"
    assert report["packed_products"]["refused"] == "other bits than the library at 5 rows of 1024 by 4192, one-row sums"
    assert not one_read_group.PROVEN and not packed_products.PROVEN and set(launch_cuts._DECLINED) == {"packed_products", "one_read_group"}


#: The 35B's own matrices: recurrent input, attention input, output, shared expert.
SHAPES = ((2048, 12352), (2048, 9856), (4096, 2048), (2048, 1024), (512, 2048))
units = pytest.mark.skipif(not (launch_cuts.on_gpu() and packed_products.available()), reason="needs the GPU of an M5")
later = pytest.mark.skipif(not (launch_cuts.on_gpu() and one_read_group.available()), reason="needs the GPU of an M3 or later")


@units
def test_a_chip_of_two_dies_does_not_lose_the_matrix_units() -> None:
    """The library picks its products by the chip's name, so on an M5 the name alone shows what an M5 Ultra gets."""

    code = "import mlx.core as mx; from mtplx.kernels import packed_products as p; print(p._every(), p.check(mx.bfloat16))"
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MLX_METAL_GPU_ARCH": "applegpu_g17d"}, capture_output=True, text=True)
    assert done.stdout.strip() == "11 (0, None)", done.stdout + done.stderr[-600:]


@units
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_matrix_units_keep_every_bit(dtype) -> None:
    assert packed_products.check(dtype) == (0, None)
    for k, n in SHAPES:
        for rows in (4, 7, 8, 12, 13, 14, 15, 16):
            for one_row in (False, True):
                if rows <= packed_products.ANY or not one_row:
                    assert [packed_products.differing(rows, k, n, dtype, one_row, seed) for seed in (1, 2)] == [0, 0], (k, n, rows, one_row)


@units
def test_without_the_second_sum_some_bits_differ(monkeypatch) -> None:
    whole = packed_products._SOURCE
    assert whole.count("8 * root") == 2
    monkeypatch.setattr(packed_products, "_SOURCE", whole.replace("8 * root", "0 * root"))
    packed_products._kernel.cache_clear()
    try:
        assert all(packed_products.differing(12, 1024, 4192, DTYPE, one_row) for one_row in (False, True))
    finally:
        packed_products._kernel.cache_clear()


@later
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_one_read_has_the_librarys_bits_at_every_row_count(dtype) -> None:
    assert one_read_group.check(dtype) == (0, None)
    for k, n in SHAPES:
        most = 16 if max(k, n) <= one_read_group.SMALL and nax_detect.nax_available() else one_read_group.ANY
        assert one_read_group.differ(one_read_group.product, range(5, most + 1), k, n, dtype) == [], (k, n)


@later
def test_the_check_sees_another_order_of_sums() -> None:
    def one_row_order(x, w, s, b):
        return qwen4_qproduct.qproduct_matmul(x, w, s, b, bits=8, group_size=64)

    assert one_read_group.differ(one_row_order, range(6, 13), 1024, 96, DTYPE) == list(range(6, 13))
