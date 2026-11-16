"""The block indexer's reuse score kernel equals the tile kernel bit for bit.

The reuse kernel puts 16 queries of one head in a fragment (the tile kernel:
4 heads x 4 queries), runs the heads in turn and keeps each lane's query
values in registers for several key tiles, with 4 or 8 simdgroups sharing a
staged key tile; the tile kernel reads them for every 32-key tile.  Same MMA
operands per score in the same order, so every float32 score must be equal,
at every shape, edge tiles included.  The
first-use proof (``mtplx.kernels.qsa_prefill_probe``) decides per process, a
failed proof keeps the tile kernel and is counted.  It serves by default on
the GPU class a real-pack window timed it on (the Max, 16 November 2026,
Flash-Next Optimized Speed: a cold 130K prompt 1.8% sooner with the same
answer); another class keeps the tile kernel until it has a row, unless
``MTPLX_QSA_PREFILL_SCORE_KERNEL=reuse`` names it.  ``=tile`` keeps the tile
kernel anywhere and proves nothing.  Synthetic inputs, no model; the numeric
half needs the tensor-unit route.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

import mtplx.kernels.qsa_indexer_prefill as backend
from mtplx import demotions
from mtplx.kernels import qsa_prefill_probe
from mtplx.kernels.qsa_indexer_select import qsa_indexer_select_nax_available

needs_tensor_units = pytest.mark.skipif(
    not mx.metal.is_available()
    or mx.default_device() != mx.gpu
    or not qsa_indexer_select_nax_available(),
    reason="the MPP score kernels need the tensor-unit route",
)


@pytest.fixture(autouse=True)
def _fresh_proof_state(monkeypatch):
    monkeypatch.setenv(backend._SCORE_KERNEL_ENV, "reuse")
    monkeypatch.setitem(backend._SCORE_REUSE_STATE, "passed", None)
    for key in list(backend._SCORE_REUSE_STATS):
        monkeypatch.setitem(backend._SCORE_REUSE_STATS, key, 0)
    demotions.reset()
    yield
    demotions.reset()


def _inputs(rows: int, blocks: int, dtype=mx.bfloat16, seed: int = 0):
    key_q, key_p = mx.random.split(mx.random.key(seed))
    q = (mx.random.normal((1, rows, 4, 128), key=key_q) * 0.5).astype(dtype)
    pooled = (mx.random.normal((1, blocks, 128), key=key_p) * 0.5).astype(dtype)
    return q, pooled


def _equal(a: mx.array, b: mx.array) -> bool:
    same = mx.array_equal(a, b, equal_nan=True)
    mx.eval(a, b, same)
    return bool(same.item())


@needs_tensor_units
@pytest.mark.parametrize("simdgroups,key_tiles", [(4, 1), (4, 8), (4, 32), (8, 2), (8, 16), (8, 32)])
@pytest.mark.parametrize(
    "rows,blocks",
    [(1, 1), (3, 31), (16, 32), (17, 33), (37, 1000), (64, 4096), (130, 2047), (300, 5001), (544, 1100)],
)
def test_reuse_scores_equal_the_tile_kernel(simdgroups, key_tiles, rows, blocks):
    q, pooled = _inputs(rows, blocks, seed=rows * 7919 + blocks)
    tile = backend.qsa_indexer_prefill_scores_mpp(q, pooled)
    reuse = backend.qsa_indexer_prefill_scores_mpp_reuse(
        q, pooled, simdgroups=simdgroups, key_tiles=key_tiles
    )
    assert reuse.dtype == mx.float32 and tuple(reuse.shape) == (rows, blocks)
    assert _equal(reuse, tile)


@needs_tensor_units
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_reuse_scores_equal_on_views_and_special_values(dtype):
    """Strided views (the kernel reads MLX's real strides) and inf / nan
    inputs give the same bits as the tile kernel."""

    q, pooled = _inputs(96, 700, dtype=dtype, seed=5)
    q = mx.where(mx.random.uniform(shape=q.shape, key=mx.random.key(6)) < 0.001, mx.array(float("inf"), dtype), q)
    pooled = mx.where(
        mx.random.uniform(shape=pooled.shape, key=mx.random.key(7)) < 0.001, mx.array(float("nan"), dtype), pooled
    )
    wide_q, wide_pooled = _inputs(192, 1400, dtype=dtype, seed=8)
    for q_in, p_in in ((q, pooled), (wide_q[:, ::2], wide_pooled[:, 1::2])):
        assert _equal(
            backend.qsa_indexer_prefill_scores_mpp_reuse(q_in, p_in),
            backend.qsa_indexer_prefill_scores_mpp(q_in, p_in),
        )


@needs_tensor_units
def test_the_proof_passes_and_the_reuse_kernel_serves_the_backend():
    assert qsa_prefill_probe.qsa_prefill_score_reuse_proof() is True
    assert backend.score_reuse_proven() is True
    assert backend._SCORE_REUSE_STATS["reuse_checks"] == 1
    q, pooled = _inputs(70, 900, seed=11)
    args = dict(pos_start=3600 - 70, total_tokens=3600, block_topk=64, compress_ratio=4, logical_blocks=900)
    ours = backend.qsa_indexer_prefill_blocks_metal(q, pooled, **args)
    assert backend._SCORE_REUSE_STATS["reuse_calls"] >= 1
    tile_calls = backend._SCORE_REUSE_STATS["tile_calls"]
    backend._SCORE_REUSE_STATE["passed"] = False  # what a failed proof leaves
    reference = backend.qsa_indexer_prefill_blocks_metal(q, pooled, **args)
    assert backend._SCORE_REUSE_STATS["tile_calls"] > tile_calls
    for a, b in zip(ours, reference):
        assert _equal(a, b)


@needs_tensor_units
def test_a_failed_proof_keeps_the_tile_kernel_and_is_counted(monkeypatch):
    real = backend.qsa_indexer_prefill_scores_mpp_reuse
    monkeypatch.setattr(backend, "qsa_indexer_prefill_scores_mpp_reuse", lambda q, p, **kw: real(q, p, **kw) + 1.0)
    assert qsa_prefill_probe.qsa_prefill_score_reuse_proof() is False
    assert backend.score_reuse_proven() is False
    assert backend._SCORE_REUSE_STATS["reuse_check_failures"] == 1
    assert demotions.counts()["qsa_prefill_score_reuse_check_failed"] == 1
    q, pooled = _inputs(40, 300, seed=12)
    backend._mpp_scores(q, pooled)
    assert backend._SCORE_REUSE_STATS["reuse_calls"] == 0
    assert backend._SCORE_REUSE_STATS["tile_calls"] == 1


@needs_tensor_units
def test_a_dispatch_failure_is_a_failed_proof(monkeypatch):
    def broken(q, p, **kw):
        raise RuntimeError("pipeline refused")

    monkeypatch.setattr(backend, "qsa_indexer_prefill_scores_mpp_reuse", broken)
    assert qsa_prefill_probe.qsa_prefill_score_reuse_proof() is False
    assert demotions.counts()["qsa_prefill_score_reuse_check_failed"] == 1


@pytest.mark.parametrize("value", ["tile", " TILE ", "0", "off", "false", "no"])
def test_named_off_the_tile_kernel_serves_and_nothing_is_proven(monkeypatch, value):
    monkeypatch.setenv(backend._SCORE_KERNEL_ENV, value)
    assert backend.score_reuse_requested() is False
    assert qsa_prefill_probe.qsa_prefill_score_reuse_proof() is False
    assert backend.score_reuse_proven() is None
    assert backend._SCORE_REUSE_STATS["reuse_checks"] == 0
    seen = []
    monkeypatch.setattr(backend, "qsa_indexer_prefill_scores_mpp", lambda q, p: seen.append("tile") or "tile")
    monkeypatch.setattr(backend, "qsa_indexer_prefill_scores_mpp_reuse", lambda q, p, **kw: seen.append("reuse"))
    backend._SCORE_REUSE_STATE["passed"] = True  # even a proven kernel stays out when the tile kernel is named
    assert backend._mpp_scores(None, None) == "tile"
    assert seen == ["tile"]
    assert backend._SCORE_REUSE_STATS["reuse_calls"] == 0
    assert backend._SCORE_REUSE_STATS["reuse_unchecked_calls"] == 0


@pytest.mark.parametrize("value", ["reuse", " Reuse "])
def test_named_it_is_requested_on_any_gpu(monkeypatch, value):
    monkeypatch.setattr(backend, "_score_reuse_timed_here", lambda: False)
    monkeypatch.setenv(backend._SCORE_KERNEL_ENV, value)
    assert backend.score_reuse_requested() is True


@pytest.mark.parametrize("value", [None, "", "tiel"])
def test_unnamed_it_serves_where_a_real_pack_row_timed_it(monkeypatch, value):
    """The default is the reuse kernel on the GPU class it was timed on (the
    Max, 16 November 2026) and the tile kernel on any other until that class
    has a row.  A value that names neither kernel is the default."""

    if value is None:
        monkeypatch.delenv(backend._SCORE_KERNEL_ENV, raising=False)
    else:
        monkeypatch.setenv(backend._SCORE_KERNEL_ENV, value)
    monkeypatch.setattr(backend, "_score_reuse_timed_here", lambda: True)
    assert backend.score_reuse_requested() is True
    monkeypatch.setattr(backend, "_score_reuse_timed_here", lambda: False)
    assert backend.score_reuse_requested() is False


def test_the_timed_class_is_read_from_the_gpus_architecture(monkeypatch):
    cases = (("applegpu_g17s", True), ("applegpu_g17d", False), ("applegpu_g17g", False), ("", False))
    try:
        for architecture, timed in cases:
            monkeypatch.setattr(backend, "_gpu_architecture", lambda found=architecture: found)
            backend._score_reuse_timed_here.cache_clear()
            assert backend._score_reuse_timed_here() is timed, architecture
    finally:
        backend._score_reuse_timed_here.cache_clear()


def test_before_any_proof_the_tile_kernel_serves_and_is_counted(monkeypatch):
    seen = []
    monkeypatch.setattr(backend, "qsa_indexer_prefill_scores_mpp", lambda q, p: seen.append("tile") or "tile")
    monkeypatch.setattr(backend, "qsa_indexer_prefill_scores_mpp_reuse", lambda q, p, **kw: seen.append("reuse"))
    assert backend._mpp_scores(None, None) == "tile"
    assert seen == ["tile"]
    assert backend._SCORE_REUSE_STATS["reuse_unchecked_calls"] == 1
    backend._SCORE_REUSE_STATE["passed"] = True
    backend._mpp_scores(None, None)
    assert seen == ["tile", "reuse"]
    assert backend._SCORE_REUSE_STATS["reuse_calls"] == 1


def test_the_compile_probe_runs_the_proof_when_it_arms_the_lane(monkeypatch):
    calls = []
    monkeypatch.setattr(qsa_prefill_probe, "qsa_prefill_score_reuse_proof", lambda: calls.append(1) or True)
    qsa_prefill_probe.qsa_prefill_mpp_compile_supported.cache_clear()
    try:
        armed = qsa_prefill_probe.qsa_prefill_mpp_compile_supported()
    finally:
        qsa_prefill_probe.qsa_prefill_mpp_compile_supported.cache_clear()
    if armed:
        assert calls == [1]
    else:  # no tensor units here: the lane is not armed and nothing is proven
        assert calls == []


def test_health_carries_the_score_kernel_lane():
    from types import SimpleNamespace

    import mtplx.server.openai as srv

    backend._SCORE_REUSE_STATE["passed"] = True
    backend._SCORE_REUSE_STATS["reuse_calls"] = 3
    lane = srv._health_degradation_payload(SimpleNamespace())["prefill_lanes"]["score_reuse"]
    assert lane["proven"] is True and lane["requested"] is True and lane["reuse_calls"] == 3
