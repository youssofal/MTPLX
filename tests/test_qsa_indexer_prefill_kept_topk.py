"""The kept-keys top-k selector equals the network selector element for element.

Synthetic float32 score planes, no model. The kept-keys selector is gated on
the tensor-unit route, so the numeric half skips everywhere else; the routing
rules and the first-use proof are host-only.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import mtplx.kernels.qsa_indexer_prefill as backend
from mtplx.kernels.qsa_indexer_select import qsa_indexer_select_nax_available

RATIO, TOPK = 4, 512
needs_tensor_units = pytest.mark.skipif(
    not mx.metal.is_available()
    or mx.default_device() != mx.gpu
    or not qsa_indexer_select_nax_available(),
    reason="the kept-keys selector is gated on the tensor-unit route",
)


def _scores(rows: int, blocks: int, kind: str, seed: int = 0) -> mx.array:
    mx.random.seed(seed)
    plane = mx.random.normal((rows, blocks))
    index = mx.arange(blocks)[None, :]
    if kind == "relu":  # what the scorer emits: about half exact zeros
        plane = mx.maximum(plane, 0)
    elif kind == "ties":  # the block-id tiebreak decides most of the row
        plane = mx.round(plane * 2) / 2
    elif kind == "constant":
        plane = mx.zeros((rows, blocks))
    elif kind == "few_ties":
        plane = mx.round(plane * 4096) / 4096
    elif kind == "specials":
        for value in (float("inf"), -float("inf"), -0.0, float("nan")):
            mask = mx.random.uniform(shape=(rows, blocks)) < 0.01
            plane = mx.where(mask, mx.array(value), plane)
    elif kind == "recent":  # the largest scores on the last blocks, as on real rows
        plane = mx.maximum(plane, 0) + 6.0 * (index > int(blocks * 0.97))
    elif kind == "stride":  # every 256th block high: one thread holds them all
        plane = plane + 10.0 * ((index % 256) == 3)
    elif kind == "indexer":  # the scorer's own shape: four heads of 128, ReLU, sum
        q = mx.random.normal((rows, 4, 128)) * 0.3
        pooled = mx.random.normal((blocks, 128)) * 0.3
        plane = mx.maximum(mx.matmul(q, pooled.T[None]), 0.0).sum(axis=1) / (128**0.5)
    return plane.astype(mx.float32)


def _pair(monkeypatch, scores, total, **kw):
    rows = int(scores.shape[0])
    args = dict(
        pos_start=total - rows, total_tokens=total, block_topk=TOPK,
        compress_ratio=RATIO, mode="blocks", **kw,
    )
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "network")
    network = backend.qsa_indexer_prefill_topk_metal(scores, **args)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "kept")
    calls = backend._KEPT_TOPK_STATS["kept_calls"]
    kept = backend.qsa_indexer_prefill_topk_metal(scores, **args)
    assert backend._KEPT_TOPK_STATS["kept_calls"] == calls + 1  # the kernel under test ran
    mx.eval(network, kept)
    return network, kept


def _assert_equal(network, kept, label):
    for a, b in zip(network, kept):
        assert a.dtype == b.dtype and a.shape == b.shape, label
        assert np.array_equal(np.array(a), np.array(b), equal_nan=True), label


@needs_tensor_units
@pytest.mark.parametrize(
    "kind",
    ["normal", "relu", "ties", "constant", "specials", "few_ties", "recent", "stride", "indexer"],
)
def test_kept_selector_equals_the_network_selector(monkeypatch, kind):
    total = 40_001
    network, kept = _pair(monkeypatch, _scores(97, total // RATIO, kind), total)
    _assert_equal(network, kept, kind)
    ids, valid = np.array(kept[0]), np.array(kept[1])
    # Born ascending, one winner per slot.
    assert valid.all()
    assert (np.diff(ids, axis=1) > 0).all()


@needs_tensor_units
@pytest.mark.parametrize(
    "rows,total,kind",
    [
        (64, 65_536, "normal"),
        (64, 131_072, "relu"),
        (32, 196_608, "relu"),
        (16, 262_144, "recent"),
        (16, 262_144, "stride"),
        (128, 131_072, "ties"),
    ],
)
def test_long_rows(monkeypatch, rows, total, kind):
    network, kept = _pair(monkeypatch, _scores(rows, total // RATIO, kind, seed=rows), total)
    _assert_equal(network, kept, f"{kind} {total}")


@needs_tensor_units
@pytest.mark.parametrize("rows,total", [(7, 2060), (64, 2049), (300, 3000), (33, 12_001)])
def test_rows_at_and_below_the_sparse_boundary(monkeypatch, rows, total):
    # Rows that see fewer than 512 complete blocks select all of them and pad.
    network, kept = _pair(monkeypatch, _scores(rows, total // RATIO, "relu", seed=rows), total)
    _assert_equal(network, kept, f"{rows}x{total}")


@needs_tensor_units
def test_logical_blocks_smaller_than_the_backing_plane(monkeypatch):
    total, backing = 40_000, 16_384
    scores = _scores(40, backing, "normal", seed=9)
    network, kept = _pair(monkeypatch, scores, total, logical_blocks=total // RATIO)
    _assert_equal(network, kept, "logical")
    assert int(np.array(kept[0]).max()) < total // RATIO


def test_routing_rules(monkeypatch):
    monkeypatch.setattr(backend, "qsa_indexer_select_nax_available", lambda: True)
    monkeypatch.setitem(backend._KEPT_TOPK_STATE, "passed", None)
    monkeypatch.delenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", raising=False)
    low, high = backend._KEPT_TOPK_MIN_BLOCKS, backend._KEPT_TOPK_MAX_BLOCKS
    # Unnamed: the long rows, up to the bitmap's limit; the simd selector keeps the short ones.
    assert backend._kept_topk_applies("blocks", low)
    assert backend._kept_topk_applies("blocks", high)
    assert not backend._kept_topk_applies("blocks", low - 1)
    assert not backend._kept_topk_applies("blocks", high + 1)
    assert backend._simd_topk_applies("blocks", low - 1)
    # The other two output contracts keep the network selector.
    assert not backend._kept_topk_applies("row_tokens", low)
    assert not backend._kept_topk_applies("dense_mask", low)
    # Named: any row it can hold; naming another selector keeps it off.
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "kept")
    assert backend._kept_topk_applies("blocks", 4_096)
    assert not backend._kept_topk_applies("blocks", high + 1)
    assert not backend._simd_topk_applies("blocks", 4_096)
    for other in ("simd", "network"):
        monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", other)
        assert not backend._kept_topk_applies("blocks", low)
    monkeypatch.delenv("MTPLX_QSA_PREFILL_TOPK_KERNEL")
    # A failed proof switches it off; the call names it outright still serves (the A/B arm).
    monkeypatch.setitem(backend._KEPT_TOPK_STATE, "passed", False)
    assert not backend._kept_topk_applies("blocks", low)
    assert backend._kept_topk_applies("blocks", low, "kept")
    # No tensor-unit route (an M1 to M4, or the rehearsal switch): never.
    monkeypatch.setattr(backend, "qsa_indexer_select_nax_available", lambda: False)
    assert not backend._kept_topk_applies("blocks", low, "kept")


# ---- the first-use proof (host only: a stand-in selector) -------------------

from mtplx.kernels import qsa_indexer_prefill_proof as proof  # noqa: E402


@pytest.fixture
def unproven(monkeypatch):
    for state, stats in (
        (backend._KEPT_TOPK_STATE, backend._KEPT_TOPK_STATS),
        (backend._SIMD_TOPK_STATE, backend._SIMD_TOPK_STATS),
    ):
        monkeypatch.setitem(state, "passed", None)
        for name in stats:
            monkeypatch.setitem(stats, name, 0)
    monkeypatch.setattr(backend, "qsa_indexer_select_nax_available", lambda: True)
    monkeypatch.delenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", raising=False)
    from mtplx import demotions

    demotions.reset()
    yield
    demotions.reset()


def _selection(ids):
    ids = mx.array(np.asarray(ids, dtype=np.int32))
    return (ids, mx.ones(ids.shape, dtype=mx.bool_), ids.astype(mx.float32))


def _selector(monkeypatch, answers):
    calls = []

    def select(q, pooled, topk_kernel=None, **kwargs):
        calls.append(topk_kernel)
        answer = answers[topk_kernel]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(backend, "qsa_indexer_prefill_blocks_metal", select)
    return calls


Q = mx.zeros((1, 8, 4, 128))
LONG = mx.zeros((1, 16_384, 128))
SHORT = mx.zeros((1, 4_096, 128))


def test_a_long_row_proves_the_kept_selector_and_a_short_one_the_simd_selector(
    unproven, monkeypatch, capsys
):
    same = _selection([[1, 2, 3]])
    calls = _selector(monkeypatch, {"kept": same, "simd": same, "network": same, None: same})
    proof.blocks_metal(Q, LONG, pos_start=0)
    assert calls == ["kept", "network"]
    assert "kept-keys selector on" in capsys.readouterr().err
    assert backend.kept_topk_proven() is True
    assert backend.simd_topk_proven() is None
    proof.blocks_metal(Q, LONG, pos_start=0)
    assert calls == ["kept", "network", None]
    proof.blocks_metal(Q, SHORT, pos_start=0)
    assert calls == ["kept", "network", None, "simd", "network"]
    assert backend.simd_topk_proven() is True
    assert backend.kept_topk_stats()["kept_checks"] == 1


def test_a_kept_selector_that_differs_is_switched_off_printed_and_counted(
    unproven, monkeypatch, capsys
):
    from mtplx import demotions

    right = _selection([[1, 2, 3]])
    calls = _selector(
        monkeypatch, {"kept": _selection([[1, 2, 4]]), "network": right, None: right}
    )
    served = proof.blocks_metal(Q, LONG, pos_start=0)
    assert np.array_equal(np.array(served[0]), [[1, 2, 3]])  # the network selector's
    assert "kept-keys selector off" in capsys.readouterr().err
    assert backend.kept_topk_proven() is False
    assert not backend._kept_topk_applies("blocks", 16_384)
    stats = backend.kept_topk_stats()
    assert stats["kept_checks"] == 1 and stats["kept_check_failures"] == 1
    assert demotions.snapshot()["counts"]["qsa_prefill_kept_selector_check_failed"] == 1
    assert "qsa_prefill_kept_selector_check_failed" in demotions.KINDS
    # With the kept selector off, a row it would have served goes to the simd
    # selector when that one can hold it, through its own proof.
    calls.clear()
    simd_answers = {"simd": right, "network": right, None: right}
    calls = _selector(monkeypatch, simd_answers)
    proof.blocks_metal(Q, LONG, pos_start=0)
    assert calls == ["simd", "network"]


def test_a_kept_selector_that_does_not_compile_is_switched_off(unproven, monkeypatch, capsys):
    right = _selection([[7]])
    calls = _selector(
        monkeypatch, {"kept": RuntimeError("no such kernel"), "network": right, None: right}
    )
    served = proof.blocks_metal(Q, LONG, pos_start=0)
    assert np.array_equal(np.array(served[0]), [[7]])
    assert calls == ["kept", None]
    assert "RuntimeError: no such kernel" in capsys.readouterr().err
    assert backend.kept_topk_proven() is False


def test_a_call_inside_a_compiled_trace_waits_for_an_eager_proof(unproven, monkeypatch):
    import mtplx.compile_state as compile_state

    right = _selection([[7]])
    calls = _selector(monkeypatch, {"network": right})
    monkeypatch.setattr(compile_state, "in_compiled_step_body", lambda: True)
    proof.blocks_metal(Q, LONG, pos_start=0)
    assert calls == ["network"]
    assert backend.kept_topk_proven() is None
    assert backend.kept_topk_stats()["kept_unchecked_calls"] == 1
