"""A shared round reads each dense weight once for all its rows, with the library's own bits."""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx import nax_detect
from mtplx.kernels import launch_cuts, nax_codes, one_read_group, qsa_group_attend, qwen4_qproduct
from mtplx.kernels.first_use import ProofCache

DTYPE = mx.bfloat16


def _ask(streams: int, rows: int, *, k: int = 2048, n: int = 4096, bits: int = 8):
    side = mx.zeros((n, k // 64), dtype=DTYPE)
    return qwen4_qproduct.group_product(
        mx.zeros((streams, rows, k), dtype=DTYPE), mx.zeros((n, k * bits // 32), dtype=mx.uint32), side, side, bits=bits, group_size=64)


def test_it_serves_shared_rounds_and_nothing_else(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(one_read_group, "product", lambda x, w, s, b: seen.append(x.shape) or mx.zeros((x.shape[0], w.shape[0]), dtype=DTYPE))
    monkeypatch.setattr(one_read_group, "PROVEN", {DTYPE})
    monkeypatch.setattr(nax_codes, "PROVEN", set())
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)

    assert _ask(4, 3) is None  # one agent alone keeps its kernels
    with qwen4_qproduct.group_round():
        assert _ask(4, 3).shape == (4, 3, 4096) and _ask(8, 2).shape == (8, 2, 4096)
        assert _ask(2, 2) is None  # the library reads the weights once for four rows as well
        assert _ask(4, 3, n=12352).shape == (4, 3, 12352)
        assert _ask(8, 2, n=12352) is None  # an M5 gives these to its matrix units
        assert _ask(4, 3, bits=4) is None and _ask(5, 4) is None
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
        assert _ask(8, 2) is None and _ask(4, 3).shape == (4, 3, 4096)
        monkeypatch.setattr(one_read_group, "PROVEN", set())
        assert _ask(4, 3) is None  # the check did not pass on this Mac
    assert seen == [(12, 2048), (16, 2048), (12, 2048), (12, 2048)]


@pytest.mark.parametrize("switch, scored, served", [
    (None, False, {"one_read_group"}), (None, True, {"one_read_group"}), ("a,-one_read_group", True, set()), ("0", True, set()),
    ("a,+group_products", True, {"one_read_group", "group_products"}), ("a,+group_products", False, {"one_read_group"}),
])
def test_it_is_on_and_the_kernels_that_round_differently_are_not(tmp_path, monkeypatch, switch, scored, served) -> None:
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    if switch:
        monkeypatch.setenv(launch_cuts.ENV, switch)
    for kernel in (one_read_group, nax_codes, qsa_group_attend):
        monkeypatch.setattr(kernel, "available", lambda: True)
        monkeypatch.setattr(kernel, "check", lambda dtype: (0, None))
        monkeypatch.setattr(kernel, "PROVEN", set())
    report = qwen4_qproduct.install_group_kernels(DTYPE, ProofCache({"this": "Mac"}, tmp_path), scored=scored)
    assert set(report) == served
    assert {k.CUT for k in (one_read_group, nax_codes, qsa_group_attend) if DTYPE in k.PROVEN} == served


def test_other_bits_turn_it_off_by_name(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    monkeypatch.setattr(launch_cuts, "_DECLINED", {})
    monkeypatch.setattr(one_read_group, "available", lambda: True)
    monkeypatch.setattr(one_read_group, "PROVEN", set())
    monkeypatch.setattr(one_read_group, "differ", lambda product, counts, k, n, dtype: [m for m in counts if m == 7])
    report = qwen4_qproduct.install_group_kernels(DTYPE, ProofCache({"this": "Mac"}, tmp_path), scored=False)
    assert report["one_read_group"]["refused"] == "other bits than the library at 7 rows of 1024 by 96"
    assert not one_read_group.PROVEN and "one_read_group" in launch_cuts._DECLINED


needs_gpu = pytest.mark.skipif(not (launch_cuts.on_gpu() and one_read_group.available()), reason="needs the GPU of an M3 or later")


@needs_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_every_row_count_has_the_librarys_bits(dtype) -> None:
    assert one_read_group.check(dtype) == (0, None)
    # The 35B's own shapes: recurrent input, attention input, output, shared expert.
    for k, n in ((2048, 12352), (2048, 9856), (4096, 2048), (2048, 1024), (512, 2048)):
        most = 16 if max(k, n) <= one_read_group.SMALL and nax_detect.nax_available() else one_read_group.ANY
        assert one_read_group.differ(one_read_group.product, range(5, most + 1), k, n, dtype) == [], (k, n)


@needs_gpu
def test_the_check_sees_another_order_of_sums() -> None:
    def one_row_order(x, w, s, b):
        return qwen4_qproduct.qproduct_matmul(x, w, s, b, bits=8, group_size=64)

    assert one_read_group.differ(one_row_order, range(6, 13), 1024, 96, mx.bfloat16) == list(range(6, 13))
