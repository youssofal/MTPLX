"""The support read by selection gives the sorted read's arrays, bit for bit,
or stands aside.

The sorted read (``_sorted_serial_support_arrays``) is the reference: a full
sort of every row to 4k candidates, the host's deterministic choice of k, and
the exact selector for a row whose cutoff tie reaches the 4k-th candidate.
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mtplx import fast_sampling  # noqa: E402
from mtplx.kernels import launch_cuts  # noqa: E402
from mtplx.sampling import SamplerConfig  # noqa: E402

pytestmark = pytest.mark.skipif(not launch_cuts.on_gpu(), reason="the selection kernels are Metal kernels")

NATIVE = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
SAMPLERS = (
    NATIVE,
    SamplerConfig(temperature=0.7, top_p=1.0, top_k=20),
    SamplerConfig(temperature=1.3, top_p=0.5, top_k=5),
    SamplerConfig(temperature=0.6, top_p=0.95, top_k=32),
)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("MTPLX_QWEN4_LAUNCH_CUTS", raising=False)
    saved = dict(fast_sampling._SELECTED)
    fast_sampling._SELECTED.update(verdict=None, checked=set(), served=0, declined={})
    yield
    fast_sampling._SELECTED.clear()
    fast_sampling._SELECTED.update(saved)


def _logits(rows: int, vocab: int, dtype, seed: int, scale: float = 3.0):
    return (mx.random.normal((1, rows, vocab), key=mx.random.key(seed)) * scale).astype(dtype)


def _same(got, want) -> None:
    assert got[2] == want[2]
    assert np.array_equal(got[0], want[0])
    assert got[1].tobytes() == want[1].tobytes()


@pytest.mark.parametrize("rows,vocab,dtype", [(4, 248_320, mx.bfloat16), (1, 248_320, mx.bfloat16), (3, 65_536, mx.float16), (2, 5_000, mx.float32)])
@pytest.mark.parametrize("sampler", SAMPLERS)
def test_selected_read_is_the_sorted_read(rows, vocab, dtype, sampler):
    for seed in (3, 4):
        logits = _logits(rows, vocab, dtype, seed)
        want = fast_sampling._sorted_serial_support_arrays(logits, sampler)
        got = fast_sampling._selected_serial_support_arrays(logits, sampler)
        assert got is not None, fast_sampling.selected_read_report()
        _same(got, want)
    report = fast_sampling.selected_read_report()
    assert report["served"] == 2 and report["off_reason"] is None


def test_ties_at_the_cutoff_below_the_proof_width_are_served():
    # bfloat16 logits on a coarse grid: many exact ties, a few of them at the cut.
    base = mx.round(mx.random.normal((1, 4, 248_320), key=mx.random.key(11)) * 4.0) / 4.0
    logits = base.astype(mx.bfloat16)
    # A handful of rows' best values, so the 20th value is shared by fewer than 80.
    top = mx.random.randint(0, 248_320, (4, 30), key=mx.random.key(12))
    bump = mx.zeros((4, 248_320))
    bump = mx.put_along_axis(bump, top, mx.array(40.0), axis=-1)
    bump = mx.put_along_axis(bump, top[:, :8], mx.array(41.0), axis=-1)
    logits = (base[0] + bump)[None].astype(mx.bfloat16)
    want = fast_sampling._sorted_serial_support_arrays(logits, NATIVE)
    got = fast_sampling._selected_serial_support_arrays(logits, NATIVE)
    assert got is not None, fast_sampling.selected_read_report()
    _same(got, want)


def test_a_cutoff_tie_as_wide_as_the_proof_goes_back_to_the_sorted_read():
    flat = mx.zeros((1, 2, 4_000), dtype=mx.float32)  # every value ties
    assert fast_sampling._selected_serial_support_arrays(flat, NATIVE) is None
    assert fast_sampling.selected_read_report()["declined"] == {"cutoff_ties": 1}
    _same(
        fast_sampling._device_serial_support_arrays(flat, NATIVE),
        fast_sampling._sorted_serial_support_arrays(flat, NATIVE),
    )


def test_a_masked_row_goes_back_to_the_sorted_read():
    row = np.full((1, 1, 6_000), -np.inf, dtype=np.float32)
    row[0, 0, [5, 77, 4_001]] = [1.0, 2.0, 0.5]  # a grammar mask that leaves three tokens
    logits = mx.array(row)
    assert fast_sampling._selected_serial_support_arrays(logits, NATIVE) is None
    assert fast_sampling.selected_read_report()["declined"] == {"non_finite": 1}
    _same(
        fast_sampling._device_serial_support_arrays(logits, NATIVE),
        fast_sampling._sorted_serial_support_arrays(logits, NATIVE),
    )


def test_a_row_with_a_nan_keeps_the_reference_outcome():
    row = np.array(_logits(1, 5_000, mx.float32, 21))
    row[0, 0, 123] = np.nan
    logits = mx.array(row)
    got = fast_sampling._device_serial_support_arrays(logits, NATIVE)
    want = fast_sampling._sorted_serial_support_arrays(logits, NATIVE)
    assert np.array_equal(got[0], want[0])
    assert np.array_equal(got[1], want[1], equal_nan=True)


@pytest.mark.parametrize("switch", ["0", "a,-topk_select", "off"])
def test_the_launch_cut_switch_turns_it_off(monkeypatch, switch):
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", switch)
    logits = _logits(2, 5_000, mx.float32, 5)
    assert fast_sampling._selected_serial_support_arrays(logits, NATIVE) is None
    report = fast_sampling.selected_read_report()
    assert report["served"] == 0 and report["declined"] == {}


def test_a_first_read_that_differs_turns_it_off_and_serves_the_sorted_read(monkeypatch):
    from mtplx.kernels import topk_select

    real = topk_select.top_k

    def wrong(logits, k, temperature=1.0):
        scaled, idx, vals = real(logits, k, temperature)
        return scaled, idx[:, ::-1], vals  # ids no longer belong to their values

    logits = _logits(2, 5_000, mx.float32, 6)
    want = fast_sampling._sorted_serial_support_arrays(logits, NATIVE)
    assert fast_sampling._selected_read_proven()
    monkeypatch.setattr(topk_select, "top_k", wrong)
    _same(fast_sampling._device_serial_support_arrays(logits, NATIVE), want)
    report = fast_sampling.selected_read_report()
    assert report["served"] == 0 and report["declined"] == {"first_use_differed": 1}
    assert "differed" in report["off_reason"]
    monkeypatch.setattr(topk_select, "top_k", real)
    # Off for the process: the next read is the sorted read and nothing is counted as served.
    _same(fast_sampling._device_serial_support_arrays(logits, NATIVE), want)
    assert fast_sampling.selected_read_report()["served"] == 0


def test_the_first_read_of_a_geometry_is_one_device_read(monkeypatch):
    """The first-read comparison is made inside the read: once the kernels are
    proven (at install), no read costs the host a second trip to the device."""

    assert fast_sampling.prove_selected_read()["off_reason"] is None
    logits = _logits(3, 5_000, mx.float32, 21)
    mx.eval(logits)
    want = fast_sampling._sorted_serial_support_arrays(logits, NATIVE)

    reads = {"n": 0}
    real_eval = mx.eval

    def counting_eval(*args, **kwargs):
        reads["n"] += 1
        return real_eval(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", counting_eval)
        first = fast_sampling._device_serial_support_arrays(logits, NATIVE)
        first_reads = reads["n"]
        second = fast_sampling._device_serial_support_arrays(logits, NATIVE)
    assert (first_reads, reads["n"]) == (1, 2)
    _same(first, want)
    _same(second, want)
    report = fast_sampling.selected_read_report()
    assert report["served"] == 2 and report["declined"] == {}


@pytest.mark.parametrize("switch", ["0", "a,-topk_select"])
def test_install_proves_the_kernels_unless_the_switch_is_off(monkeypatch, switch):
    assert fast_sampling._SELECTED["verdict"] is None
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", switch)
    fast_sampling.prove_selected_read()
    assert fast_sampling._SELECTED["verdict"] is None  # off: nothing is probed
    monkeypatch.delenv("MTPLX_QWEN4_LAUNCH_CUTS")
    assert fast_sampling.prove_selected_read()["off_reason"] is None
    assert fast_sampling._SELECTED["verdict"] == ""  # proven before any read


def test_more_candidates_than_the_kernels_rank_go_to_the_sorted_read():
    wide = SamplerConfig(temperature=1.0, top_p=0.95, top_k=64)
    logits = _logits(2, 5_000, mx.float32, 8)
    assert fast_sampling._selected_serial_support_arrays(logits, wide) is None
    assert fast_sampling.selected_read_report()["declined"] == {"k": 1}
    _same(
        fast_sampling._device_serial_support_arrays(logits, wide),
        fast_sampling._sorted_serial_support_arrays(logits, wide),
    )


def test_the_public_readers_do_not_change(monkeypatch):
    logits = _logits(4, 248_320, mx.bfloat16, 9)
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(1)

    batch = fast_sampling.batched_sparse_distributions_from_mlx_logits(logits, NATIVE)
    rows = fast_sampling.sparse_distributions_from_mlx_logits(logits, NATIVE)
    single = fast_sampling.sparse_distribution_from_mlx_logits(logits[0, 2], NATIVE)
    assert fast_sampling.selected_read_report()["served"] == 3

    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "a,-topk_select")
    batch_ref = fast_sampling.batched_sparse_distributions_from_mlx_logits(logits, NATIVE)
    rows_ref = fast_sampling.sparse_distributions_from_mlx_logits(logits, NATIVE)
    single_ref = fast_sampling.sparse_distribution_from_mlx_logits(logits[0, 2], NATIVE)
    assert fast_sampling.selected_read_report()["served"] == 3

    assert np.array_equal(batch.token_ids, batch_ref.token_ids)
    assert batch.probs.tobytes() == batch_ref.probs.tobytes()
    for got, want in zip([*rows, single], [*rows_ref, single_ref]):
        assert np.array_equal(got.token_ids, want.token_ids)
        assert got.probs.tobytes() == want.probs.tobytes()
    assert [batch.sample(i, rng_a) for i in range(4)] == [batch_ref.sample(i, rng_b) for i in range(4)]
