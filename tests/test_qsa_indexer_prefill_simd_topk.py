"""The simd top-k selector equals the network selector element for element.

Synthetic float32 score planes, no model. The simd selector is gated on the
tensor-unit route, so the numeric half skips everywhere else; the routing
rules are host-only.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import mtplx.kernels.qsa_indexer_prefill as backend
from mtplx.kernels.qsa_indexer_select import qsa_indexer_select_nax_available

RATIO, TOPK = 4, 512
needs_metal = pytest.mark.skipif(
    not mx.metal.is_available()
    or mx.default_device() != mx.gpu,
    reason="the simd selector runs on Metal GPUs (M1-M5)",
)


def _scores(rows: int, blocks: int, kind: str, seed: int = 0) -> mx.array:
    mx.random.seed(seed)
    plane = mx.random.normal((rows, blocks))
    if kind == "relu":  # what the scorer emits: about half exact zeros
        plane = mx.maximum(plane, 0)
    elif kind == "ties":  # the block-id tiebreak decides most of the row
        plane = mx.round(plane * 2) / 2
    elif kind == "constant":
        plane = mx.zeros((rows, blocks))
    elif kind == "indexer":  # the scorer's own shape: four heads of 128, ReLU, sum
        q = mx.random.normal((rows, 4, 128)) * 0.3
        pooled = mx.random.normal((blocks, 128)) * 0.3
        plane = mx.maximum(mx.matmul(q, pooled.T[None]), 0.0).sum(axis=1) / (128**0.5)
    elif kind == "few_ties":  # equal scores among the last few candidates
        plane = mx.round(plane * 4096) / 4096
    elif kind == "specials":
        for value in (float("inf"), -float("inf"), -0.0):
            mask = mx.random.uniform(shape=(rows, blocks)) < 0.01
            plane = mx.where(mask, mx.array(value), plane)
    return plane.astype(mx.float32)


def _both(monkeypatch, scores, total, **kw):
    rows = int(scores.shape[0])
    args = dict(
        pos_start=total - rows, total_tokens=total, block_topk=TOPK,
        compress_ratio=RATIO, mode="blocks", **kw,
    )
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "network")
    network = backend.qsa_indexer_prefill_topk_metal(scores, **args)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "simd")
    simd = backend.qsa_indexer_prefill_topk_metal(scores, **args)
    mx.eval(network, simd)
    return network, simd


@needs_metal
@pytest.mark.parametrize(
    "kind", ["normal", "relu", "ties", "constant", "specials", "indexer", "few_ties"]
)
def test_simd_selector_equals_the_network_selector(monkeypatch, kind):
    total = 12_001
    network, simd = _both(monkeypatch, _scores(97, total // RATIO, kind), total)
    for a, b in zip(network, simd):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(np.array(a), np.array(b)), kind
    ids, valid = np.array(simd[0]), np.array(simd[1])
    # Born ascending, one winner per slot.
    assert valid.all()
    assert (np.diff(ids, axis=1) > 0).all()


@needs_metal
@pytest.mark.parametrize("rows,total", [(7, 2060), (64, 2049), (300, 3000), (33, 40_001)])
def test_rows_at_and_below_the_sparse_boundary(monkeypatch, rows, total):
    # Rows that see fewer than 512 complete blocks select all of them and pad.
    network, simd = _both(monkeypatch, _scores(rows, total // RATIO, "relu", seed=rows), total)
    for a, b in zip(network, simd):
        assert np.array_equal(np.array(a), np.array(b))


@needs_metal
def test_logical_blocks_smaller_than_the_backing_plane(monkeypatch):
    total, backing = 8_000, 4_096
    scores = _scores(40, backing, "normal", seed=9)
    network, simd = _both(monkeypatch, scores, total, logical_blocks=total // RATIO)
    for a, b in zip(network, simd):
        assert np.array_equal(np.array(a), np.array(b))
    assert int(np.array(simd[0]).max()) < total // RATIO


def test_routing_rules(monkeypatch):
    monkeypatch.delenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", raising=False)
    limit = backend._SIMD_TOPK_MAX_BLOCKS
    assert backend._simd_topk_applies("blocks", 4_096)
    assert backend._simd_topk_applies("blocks", limit)
    # The longest rows keep the network selector: the simd one's cost grows with the row.
    assert not backend._simd_topk_applies("blocks", limit + 1)
    # The other two output contracts keep the network selector.
    assert not backend._simd_topk_applies("row_tokens", 4_096)
    assert not backend._simd_topk_applies("dense_mask", 4_096)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "network")
    assert not backend._simd_topk_applies("blocks", 4_096)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "simd")
    assert backend._simd_topk_applies("blocks", limit + 1)
    assert not backend._simd_topk_applies("row_tokens", 4_096)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "junk")
    assert backend._prefill_topk_variant() == "auto"
    # Pure Metal SIMD kernel: stays enabled on non-NAX Apple Silicon (M1-M4).
    monkeypatch.setattr(backend, "qsa_indexer_select_nax_available", lambda: False)
    monkeypatch.delenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", raising=False)
    assert backend._simd_topk_applies("blocks", 4_096)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "simd")
    assert backend._simd_topk_applies("blocks", 4_096)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "network")
    assert not backend._simd_topk_applies("blocks", 4_096)


def test_simd_source_shares_one_small_array_behind_one_barrier():
    source = backend._SIMD_TOPK_SOURCE
    # The lanes talk through simd reductions; the one exception is the hand-over
    # of the last candidates: one array of 32 keys, one barrier, no atomics.
    assert source.count("threadgroup uint candidates[CANDIDATES];") == 1
    assert source.count("threadgroup ") == 1
    assert source.count("threadgroup_barrier(") == 1
    for forbidden in ("atomic_", "exchange_"):
        assert forbidden not in source, forbidden
    assert backend._SIMD_TOPK_CANDIDATES == backend._SIMD_TOPK_LANES == 32
    # It stops reading the row per digit once few enough keys share the
    # resolved bits, and the barrier is outside every branch.
    assert "if (shared <= CANDIDATES) {" in source
    assert "\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n" in source
    assert "simd_sum(" in source and "simd_prefix_exclusive_sum(" in source
    # Same adjusted score and the same order key as the network selector.
    assert "scores[score_base + block] - float(block) * 1.0e-12f" in source
    assert "qsa_float_order_key(adjusted)" in source
    assert "const uint valid_count = metal::min(logical, complete);" in source
    # Ties: the larger block id ranks higher, as in the composite key.
    assert "first_winning_tie = ties - need;" in source
    assert "wins = tie_index >= first_winning_tie;" in source


@needs_metal
@pytest.mark.parametrize("kind", ["normal", "indexer", "few_ties", "ties"])
@pytest.mark.parametrize("total", [2_404, 9_999, 65_536, 98_304, 160_000])
def test_every_row_length_ends_on_the_same_blocks(monkeypatch, kind, total):
    # Short rows resolve few digits before 32 keys are left, long tied rows
    # resolve all of them: both ends of the selector's digit loop, and segment
    # lengths that do not divide by the 32 lanes.
    network, simd = _both(monkeypatch, _scores(33, total // RATIO, kind, seed=total), total)
    for a, b in zip(network, simd):
        assert np.array_equal(np.array(a), np.array(b)), (kind, total)


@needs_metal
def test_ties_at_the_threshold_among_the_last_candidates(monkeypatch):
    # A row whose K-th largest score is shared by a handful of blocks, all the
    # other scores distinct: the candidates gathered at the end hold the tie,
    # and the larger block ids win it.
    rows, blocks = 16, 6_000
    total = blocks * RATIO
    base = np.linspace(1.0, 2.0, blocks, dtype=np.float32)
    rng = np.random.default_rng(5)
    planes, seen = [], []
    for row in range(rows):
        visible = (total - rows + row + 1) // RATIO  # complete blocks the row sees
        plane = rng.permutation(base)
        kth = np.sort(plane[:visible])[visible - TOPK]
        below = np.nonzero(plane[:visible] < kth)[0]
        plane[rng.choice(below, size=3 + row, replace=False)] = kth
        planes.append(plane)
        seen.append(visible)
    scores = mx.array(np.stack(planes))
    network, simd = _both(monkeypatch, scores, total)
    for a, b in zip(network, simd):
        assert np.array_equal(np.array(a), np.array(b))
    ids = np.array(simd[0])
    for row in range(rows):
        plane = planes[row][: seen[row]]
        kth = np.sort(plane)[seen[row] - TOPK]
        ties = np.nonzero(plane == kth)[0]
        chosen = set(ids[row].tolist())
        need = TOPK - int((plane > kth).sum())
        assert 0 < need < len(ties)
        assert set(ties[-need:].tolist()) <= chosen
        assert not (set(ties[:-need].tolist()) & chosen)


# ---- the first-use proof (host only: a stand-in selector) -------------------

from mtplx.kernels import qsa_indexer_prefill_proof as proof  # noqa: E402


@pytest.fixture
def unproven(monkeypatch):
    for state, stats in (
        (backend._SIMD_TOPK_STATE, backend._SIMD_TOPK_STATS),
        (backend._KEPT_TOPK_STATE, backend._KEPT_TOPK_STATS),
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


def _selection(ids, scores=None):
    ids = mx.array(np.asarray(ids, dtype=np.int32))
    scores = ids.astype(mx.float32) if scores is None else mx.array(scores)
    return (ids, mx.ones(ids.shape, dtype=mx.bool_), scores)


def _selector(monkeypatch, answers):
    """Stand in for the selector module's entry point; ``answers`` maps the
    kernel a call names (None: the module's own choice) to its result."""

    calls = []

    def select(q, pooled, topk_kernel=None, **kwargs):
        calls.append(topk_kernel)
        answer = answers[topk_kernel]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(backend, "qsa_indexer_prefill_blocks_metal", select)
    return calls


Q, POOLED = mx.zeros((1, 8, 4, 128)), mx.zeros((1, 4_096, 128))


def test_the_first_eager_call_proves_the_simd_selector_and_later_calls_skip_the_proof(
    unproven, monkeypatch, capsys
):
    same = _selection([[1, 2, 3]])
    calls = _selector(monkeypatch, {"simd": same, "network": same, None: same})
    first = proof.blocks_metal(Q, POOLED, pos_start=0)
    assert np.array_equal(np.array(first[0]), [[1, 2, 3]])
    assert calls == ["simd", "network"]
    assert "simd selector on" in capsys.readouterr().err
    assert backend.simd_topk_proven() is True
    proof.blocks_metal(Q, POOLED, pos_start=0)
    assert calls == ["simd", "network", None]
    assert backend.simd_topk_stats()["simd_checks"] == 1
    # Proven: the module's own choice is the simd selector.
    assert backend._simd_topk_applies("blocks", 4_096)


def test_a_selector_that_differs_is_switched_off_printed_and_counted(unproven, monkeypatch, capsys):
    from mtplx import demotions

    right = _selection([[1, 2, 3]])
    calls = _selector(monkeypatch, {"simd": _selection([[1, 2, 4]]), "network": right, None: right})
    served = proof.blocks_metal(Q, POOLED, pos_start=0)
    assert np.array_equal(np.array(served[0]), [[1, 2, 3]])  # the network selector's
    assert "simd selector off" in capsys.readouterr().err
    assert backend.simd_topk_proven() is False
    assert not backend._simd_topk_applies("blocks", 4_096)
    proof.blocks_metal(Q, POOLED, pos_start=0)
    assert calls == ["simd", "network", None]
    stats = backend.simd_topk_stats()
    assert stats["simd_checks"] == 1 and stats["simd_check_failures"] == 1
    assert demotions.snapshot()["counts"]["qsa_prefill_simd_selector_check_failed"] == 1
    assert "qsa_prefill_simd_selector_check_failed" in demotions.KINDS
    # The switch still names the simd selector outright (the A/B arm).
    monkeypatch.setenv("MTPLX_QSA_PREFILL_TOPK_KERNEL", "simd")
    assert backend._simd_topk_applies("blocks", 4_096)


def test_a_selector_that_does_not_compile_is_switched_off(unproven, monkeypatch, capsys):
    right = _selection([[7]])
    calls = _selector(
        monkeypatch, {"simd": RuntimeError("no such kernel"), "network": right, None: right}
    )
    served = proof.blocks_metal(Q, POOLED, pos_start=0)
    assert np.array_equal(np.array(served[0]), [[7]])
    assert calls == ["simd", None]
    assert "RuntimeError: no such kernel" in capsys.readouterr().err
    assert backend.simd_topk_proven() is False


def test_a_call_inside_a_compiled_trace_waits_for_an_eager_proof(unproven, monkeypatch):
    import mtplx.compile_state as compile_state

    right = _selection([[7]])
    calls = _selector(monkeypatch, {"network": right})
    monkeypatch.setattr(compile_state, "in_compiled_step_body", lambda: True)
    proof.blocks_metal(Q, POOLED, pos_start=0)
    assert calls == ["network"]
    assert backend.simd_topk_proven() is None
    assert backend.simd_topk_stats()["simd_unchecked_calls"] == 1


def test_rows_the_network_selector_serves_anyway_are_not_a_proof(unproven, monkeypatch):
    # Past the simd selector's limit the kept-keys selector serves (its own
    # proof, tests/test_qsa_indexer_prefill_kept_topk.py); past both, the network
    # selector serves and nothing is proven.
    right = _selection([[7]])
    calls = _selector(monkeypatch, {None: right})
    long_rows = mx.zeros((1, backend._KEPT_TOPK_MAX_BLOCKS + 1, 128))
    proof.blocks_metal(Q, long_rows, pos_start=0)
    assert calls == [None] and backend.simd_topk_proven() is None
    assert backend.kept_topk_proven() is None


def test_not_a_number_in_both_selections_is_not_a_difference(unproven, monkeypatch):
    both = _selection([[5, 9]], scores=[[float("nan"), 1.0]])
    _selector(monkeypatch, {"simd": both, "network": both, None: both})
    proof.blocks_metal(Q, POOLED, pos_start=0)
    assert backend.simd_topk_proven() is True


@needs_metal
def test_the_proof_passes_on_this_gpu(unproven, monkeypatch):
    monkeypatch.undo()  # the real tensor-unit probe and the real selectors
    monkeypatch.setitem(backend._SIMD_TOPK_STATE, "passed", None)
    mx.random.seed(11)
    q = (mx.random.normal((1, 96, 4, 128)) * 0.3).astype(mx.bfloat16)
    pooled = (mx.random.normal((1, 3_000, 128)) * 0.3).astype(mx.bfloat16)
    ids, valid, _ = proof.blocks_metal(
        q, pooled, pos_start=12_000 - 96, total_tokens=12_000, block_topk=TOPK, compress_ratio=RATIO
    )
    assert backend.simd_topk_proven() is True
    assert tuple(ids.shape) == (96, TOPK) and bool(mx.all(valid).item())
