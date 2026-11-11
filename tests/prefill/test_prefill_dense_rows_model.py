"""Row-sliced dense prefill attention through the model's own cold prefill loop.

The kernel-level test pins the arithmetic at the real geometry.  This one pins
the wiring on the tiny Flash-Next: with ``MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE``
set, the attention layers of a prefill forward really take the sliced call
(the engagement counter), every other forward keeps the single call, and not
one bit of the logits, the hidden rows, the cache leaves or the draft head's
history moves.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.attention_context import attention_phase
from mtplx.kernels import prefill_dense_rows as pdr
from mtplx.models import qwen4_exp
from tests.test_prefill_inforward_boundary_capture import (  # noqa: F401  (tiny is a fixture)
    _assert_same_leaves,
    _cache_leaves,
    _cold,
    _prompt,
    tiny,
)

ENV = "MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE"
ENV_MIN = "MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE_MIN_MB"


@pytest.fixture(autouse=True)
def _counters(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(ENV_MIN, raising=False)
    # Unset means "by this Mac's memory": pin the answer to off, so the
    # unsliced runs below are unsliced on a small Mac too.
    monkeypatch.setattr(pdr, "memory_left", lambda: pdr.AUTO_MEMORY_LEFT_BYTES)
    monkeypatch.setattr(pdr, "_STATS", {"calls": 0, "slices": 0})


def _run(tiny, prompt, monkeypatch):
    # Chunks of 200 rows (the tiny fixture sets 48), so a 64-row slice cuts
    # every full chunk in four.
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "200")
    return _cold(tiny, prompt, sink=None, inforward=True, monkeypatch=monkeypatch)


def test_the_cold_prefill_is_bit_identical_and_the_slices_engage(tiny, monkeypatch):
    prompt = _prompt(521)
    plain_rt, plain_cache, plain_logits, plain_hidden = _run(tiny, prompt, monkeypatch)
    assert pdr.stats() == {"calls": 0, "slices": 0}

    monkeypatch.setenv(ENV, "64")
    monkeypatch.setenv(ENV_MIN, "0")
    rt, cache, logits, hidden = _run(tiny, prompt, monkeypatch)

    assert plain_rt.forwards == rt.forwards
    wide = [rows for rows in rt.forwards if rows >= 2 * 64]
    attention_layers = sum(1 for layer in tiny.model.layers if not layer.is_linear)
    assert wide and attention_layers
    # Every attention layer of every forward of two slices or more ran sliced.
    assert pdr.stats()["calls"] == len(wide) * attention_layers
    assert pdr.stats()["slices"] == attention_layers * sum(rows // 64 for rows in wide)

    assert np.array_equal(np.array(plain_logits), np.array(logits))
    assert np.array_equal(np.array(plain_hidden), np.array(hidden))
    _assert_same_leaves(_cache_leaves(plain_cache), _cache_leaves(cache))
    assert len(plain_rt.history_rows) == len(rt.history_rows)
    for a, b in zip(plain_rt.history_rows, rt.history_rows):
        assert np.array_equal(a, b)


def test_only_prefill_forwards_are_offered(tiny, monkeypatch):
    monkeypatch.setenv(ENV, "64")
    monkeypatch.setenv(ENV_MIN, "0")
    q = mx.zeros((1, 4, 200, 16))
    k = mx.zeros((1, 2, 400, 16))
    mask = mx.ones((1, 1, 200, 400), dtype=mx.bool_)
    assert not qwen4_exp._prefill_dense_row_slices_apply(q, k, mask)  # no phase
    with attention_phase("decode_verify"):
        assert not qwen4_exp._prefill_dense_row_slices_apply(q, k, mask)
    with attention_phase("prefill"):
        assert qwen4_exp._prefill_dense_row_slices_apply(q, k, mask)
        assert not qwen4_exp._prefill_dense_row_slices_apply(q, k, None)
        # Unset, the Mac's memory decides (the fixture pins "plenty").
        monkeypatch.delenv(ENV)
        assert not qwen4_exp._prefill_dense_row_slices_apply(q, k, mask)
        monkeypatch.setattr(pdr, "memory_left", lambda: pdr.AUTO_MEMORY_LEFT_BYTES - 1)
        monkeypatch.setattr(pdr, "AUTO_SLICE_ROWS", 64)
        assert qwen4_exp._prefill_dense_row_slices_apply(q, k, mask)
        monkeypatch.setenv(ENV, "0")
        assert not qwen4_exp._prefill_dense_row_slices_apply(q, k, mask)
    monkeypatch.delenv(ENV)
    assert not qwen4_exp._prefill_dense_row_slices_apply(q, k, mask)  # no phase


def test_with_the_switch_unset_a_mac_short_of_memory_takes_the_slices(tiny, monkeypatch):
    """The automatic rule through the model's own prefill loop: nothing set,
    little memory beside the model, and every wide forward's attention layers
    run sliced with not one bit moved.  (Until 2026-11-11 the model's guard
    returned before asking the module, so this rule never ran.)"""

    prompt = _prompt(521)
    plain_rt, plain_cache, plain_logits, plain_hidden = _run(tiny, prompt, monkeypatch)
    assert pdr.stats() == {"calls": 0, "slices": 0}

    monkeypatch.setattr(pdr, "memory_left", lambda: pdr.AUTO_MEMORY_LEFT_BYTES - 1)
    monkeypatch.setattr(pdr, "AUTO_SLICE_ROWS", 64)
    monkeypatch.setenv(ENV_MIN, "0")
    rt, cache, logits, hidden = _run(tiny, prompt, monkeypatch)

    wide = [rows for rows in rt.forwards if rows >= 2 * 64]
    attention_layers = sum(1 for layer in tiny.model.layers if not layer.is_linear)
    assert wide and attention_layers
    assert pdr.stats()["calls"] == len(wide) * attention_layers
    assert np.array_equal(np.array(plain_logits), np.array(logits))
    assert np.array_equal(np.array(plain_hidden), np.array(hidden))
    _assert_same_leaves(_cache_leaves(plain_cache), _cache_leaves(cache))
