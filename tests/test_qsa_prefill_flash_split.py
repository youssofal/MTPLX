"""The head-dimension-split source of the block-sparse QSA prefill consumer.

It computes the same attention as the direct source in another order of
arithmetic (class C against it): each row against a float64 definition, the
distance to the direct source, the first-use check that turns it on, and every
way it hands a call back to the direct source.

Small synthetic tensors at the production geometry; no model. Needs the
tensor-unit route (GPU generation 17), so it skips everywhere else.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import mtplx.kernels.qsa_prefill_flash as flash
from mtplx.kernels.qsa_indexer_select import qsa_indexer_select_nax_available

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available()
    or mx.default_device() != mx.gpu
    or not qsa_indexer_select_nax_available(),
    reason="the block-sparse prefill consumer needs the tensor-unit route",
)

BLOCK, TOP_K, SCALE = 4, 512, 0.0625


def _fixture(rows, total, *, dtype=mx.bfloat16, holes=0.0, future=0.0, views=False, seed=0):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    pos_start = total - rows
    q = (mx.random.normal((1, 24, rows, 256)) * 0.5).astype(dtype)
    k = (mx.random.normal((1, 2, total + 5, 256)) * 0.5).astype(dtype)
    v = mx.random.normal((1, 2, total + 5, 256)).astype(dtype)
    ids = np.empty((rows, TOP_K), dtype=np.int32)
    for r in range(rows):
        complete = (pos_start + r + 1) // BLOCK
        ids[r] = np.sort(rng.choice(complete, size=TOP_K, replace=False))
    valid = rng.random((rows, TOP_K)) >= holes
    if future:
        ids = np.where(rng.random((rows, TOP_K)) < future, ids + 1_000_000, ids)
    block_ids = mx.array(ids.astype(np.int32))
    if views:
        # Q as the transposed view the model passes; K and V with a feature
        # axis of stride two, which takes the element-by-element loads.
        q = mx.transpose(mx.transpose(q, (0, 2, 1, 3)) + 0, (0, 2, 1, 3))
        wide = (mx.random.normal((1, 2, total + 5, 512)) * 0.5).astype(dtype)
        k, v = wide[..., ::2], (wide * 2)[..., 1::2]
    return q, k, v, block_ids, mx.array(valid), pos_start


def _launch(variant, q, k, v, ids, valid, pos_start, total):
    out = flash._launch(
        variant, q, k, v, ids, valid, pos_start=pos_start, total_tokens=total, scale=SCALE
    )
    mx.eval(out)
    return out


def _reference(q, k, v, ids, valid, pos_start, row):
    qn = np.array(q[0].astype(mx.float32)).astype(np.float64)
    kn = np.array(k[0].astype(mx.float32)).astype(np.float64)
    vn = np.array(v[0].astype(mx.float32)).astype(np.float64)
    ids_n, valid_n = np.array(ids), np.array(valid)
    pos = pos_start + row
    complete = (pos + 1) // BLOCK
    blocks = ids_n[row][valid_n[row] & (ids_n[row] >= 0) & (ids_n[row] < complete)]
    tokens = (blocks[:, None] * BLOCK + np.arange(BLOCK)[None, :]).reshape(-1)
    tokens = np.concatenate([tokens, np.arange(complete * BLOCK, pos + 1)])
    out = np.empty((24, 256))
    for head in range(24):
        kv = head // 12
        scores = (kn[kv, tokens] @ qn[head, row]) * SCALE
        p = np.exp(scores - scores.max())
        out[head] = (p / p.sum()) @ vn[kv, tokens]
    return out


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.delenv("MTPLX_QSA_PREFILL_FLASH_KERNEL", raising=False)
    monkeypatch.setattr(flash, "_SPLIT_CHECKED", {})
    monkeypatch.setattr(flash, "_SPLIT_LAST_CHECK", {})
    monkeypatch.setattr(flash, "_STATS", dict.fromkeys(flash._STATS, 0))


CASES = [
    ("just-past-the-boundary", 9, 2061, {}),
    ("every-tail-length", 37, 4099, {}),
    ("float16", 17, 3000, {"dtype": mx.float16}),
    ("validity-holes", 21, 5000, {"holes": 0.4}),
    ("nearly-empty-selection", 11, 5000, {"holes": 0.995}),
    ("ids-past-the-visible-blocks", 13, 5000, {"future": 0.2}),
    ("strided-views", 19, 3500, {"views": True, "holes": 0.2}),
    ("several-hundred-rows", 300, 9000, {}),
]


@pytest.mark.parametrize("name,rows,total,kwargs", CASES)
def test_split_is_the_same_attention_and_no_further_from_float64(name, rows, total, kwargs):
    q, k, v, ids, valid, pos_start = _fixture(rows, total, **kwargs)
    split = _launch("split", q, k, v, ids, valid, pos_start, total)
    direct = _launch("direct", q, k, v, ids, valid, pos_start, total)
    assert split.dtype == direct.dtype == q.dtype
    assert tuple(split.shape) == (1, 24, rows, 256)
    got = np.array(split[0].astype(mx.float32))
    ref_direct = np.array(direct[0].astype(mx.float32))
    assert np.isfinite(got).all()
    # Class C against the direct source: a few parts in a thousand.
    assert np.sqrt(np.mean((got - ref_direct) ** 2)) <= 5e-3 * np.sqrt(np.mean(ref_direct**2)), name
    assert np.abs(got - ref_direct).max() <= 1.5e-2 * np.abs(ref_direct).max(), name
    for row in sorted({0, 1, 2, 3, rows // 2, rows - 1}):
        ref = _reference(q, k, v, ids, valid, pos_start, row)
        bound = 2e-3 + 2e-2 * np.abs(ref).max()
        assert np.abs(got[:, row, :] - ref).max() <= bound, (name, row)
        # Two half-precision pieces a probability: never worse than the direct
        # source's single bf16 cast by more than output rounding.
        assert (
            np.abs(got[:, row, :] - ref).max()
            <= np.abs(ref_direct[:, row, :] - ref).max() + 1e-3 * np.abs(ref).max()
        ), (name, row)


def test_a_row_does_not_depend_on_the_rows_after_it():
    """What the first-use check leans on: the first rows of a forward equal
    the same rows computed as a forward of their own, bit for bit."""

    rows, total, head = 96, 6000, 40
    q, k, v, ids, valid, pos_start = _fixture(rows, total, holes=0.1)
    whole = _launch("split", q, k, v, ids, valid, pos_start, total)
    part = _launch("split", q[:, :, :head], k, v, ids[:head], valid[:head], pos_start, pos_start + head)
    assert np.array_equal(
        np.array(whole[:, :, :head].view(mx.uint16)), np.array(part.view(mx.uint16))
    )


def test_the_default_is_the_split_source_after_one_check(capfd):
    q, k, v, ids, valid, pos_start = _fixture(64, 7000)
    arguments = dict(pos_start=pos_start, total_tokens=7000, scale=SCALE)
    first = flash.qsa_prefill_flash(q, k, v, ids, valid, **arguments)
    second = flash.qsa_prefill_flash(q, k, v, ids, valid, **arguments)
    mx.eval(first, second)
    expected = _launch("split", q, k, v, ids, valid, pos_start, 7000)
    for out in (first, second):
        assert np.array_equal(np.array(out.view(mx.uint16)), np.array(expected.view(mx.uint16)))
    report = flash.stats()
    assert report["split_checks"] == 1
    assert report["split_calls"] == 2
    assert report["split_fallbacks"] == report["split_check_failures"] == 0
    assert report["direct_calls"] == 0
    assert 0.0 < report["split_last_check"]["relative_rms"] <= flash._SPLIT_RMS_BOUND
    assert report["split_last_check"]["relative_max"] <= flash._SPLIT_MAX_BOUND
    assert "[qsa-prefill-split] on for" in capfd.readouterr().err


def test_a_failed_check_serves_the_direct_source_for_good(monkeypatch, capfd):
    monkeypatch.setattr(flash, "_SPLIT_RMS_BOUND", 0.0)
    q, k, v, ids, valid, pos_start = _fixture(48, 7000)
    arguments = dict(pos_start=pos_start, total_tokens=7000, scale=SCALE)
    outs = [flash.qsa_prefill_flash(q, k, v, ids, valid, **arguments) for _ in range(3)]
    mx.eval(*outs)
    direct = _launch("direct", q, k, v, ids, valid, pos_start, 7000)
    for out in outs:
        assert np.array_equal(np.array(out.view(mx.uint16)), np.array(direct.view(mx.uint16)))
    report = flash.stats()
    assert report["split_checks"] == 1
    assert report["split_check_failures"] == 1
    assert report["split_fallbacks"] == 3
    assert report["split_calls"] == 0
    assert report["direct_calls"] == 3
    assert "[qsa-prefill-split] off for" in capfd.readouterr().err


def test_a_kernel_that_does_not_build_serves_the_direct_source(monkeypatch):
    real = flash._launch

    def broken(variant, *args, **kwargs):
        if variant == "split":
            raise RuntimeError("no such pipeline on this GPU")
        return real(variant, *args, **kwargs)

    monkeypatch.setattr(flash, "_launch", broken)
    q, k, v, ids, valid, pos_start = _fixture(16, 7000)
    out = flash.qsa_prefill_flash(q, k, v, ids, valid, pos_start=pos_start, total_tokens=7000, scale=SCALE)
    mx.eval(out)
    direct = real("direct", q, k, v, ids, valid, pos_start=pos_start, total_tokens=7000, scale=SCALE)
    assert np.array_equal(np.array(out.view(mx.uint16)), np.array(direct.view(mx.uint16)))
    assert flash.stats()["split_check_failures"] == 1
    assert flash.stats()["split_fallbacks"] == 1


def test_an_unchecked_call_inside_a_compiled_step_is_served_by_the_direct_source(monkeypatch):
    import mtplx.compile_state as compile_state

    monkeypatch.setattr(compile_state, "in_compiled_step_body", lambda: True)
    q, k, v, ids, valid, pos_start = _fixture(16, 7000)
    out = flash.qsa_prefill_flash(q, k, v, ids, valid, pos_start=pos_start, total_tokens=7000, scale=SCALE)
    mx.eval(out)
    direct = _launch("direct", q, k, v, ids, valid, pos_start, 7000)
    assert np.array_equal(np.array(out.view(mx.uint16)), np.array(direct.view(mx.uint16)))
    report = flash.stats()
    assert report["split_unchecked_calls"] == 1
    assert report["split_checks"] == 0
    assert flash._SPLIT_CHECKED == {}


@pytest.mark.parametrize("variant", ["direct", "staged"])
def test_the_switch_still_names_the_older_sources(monkeypatch, variant):
    monkeypatch.setenv("MTPLX_QSA_PREFILL_FLASH_KERNEL", variant)
    q, k, v, ids, valid, pos_start = _fixture(16, 7000)
    out = flash.qsa_prefill_flash(q, k, v, ids, valid, pos_start=pos_start, total_tokens=7000, scale=SCALE)
    mx.eval(out)
    expected = _launch(variant, q, k, v, ids, valid, pos_start, 7000)
    assert np.array_equal(np.array(out.view(mx.uint16)), np.array(expected.view(mx.uint16)))
    assert flash.stats()["split_checks"] == 0
    assert flash.stats()[f"{variant}_calls"] == 1
