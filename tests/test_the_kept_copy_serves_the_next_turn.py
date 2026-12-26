"""An answer is kept with a copy of the recurrent state at its end. The chat's next turn takes that
copy as the point it would go back to, instead of making another one and waiting for it."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import mtplx.cache_state as cache_state
from mtplx.cache_state import OwnedRecurrentStateCache, snapshot_untrimmable_cache
from mtplx.one_copy import LeaseReturn


@pytest.fixture(autouse=True)
def _cpu():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _chat():
    cache = [OwnedRecurrentStateCache(size=2, initial=[mx.full((1, 4), 3.0), mx.full((1, 2, 2), 5.0)])]
    return cache, snapshot_untrimmable_cache(cache)


def _taken(cache, boundaries):
    return LeaseReturn(
        SimpleNamespace(), SimpleNamespace(), cache=cache, mtp_history_cache=None,
        token_ids=(7, 8, 9), hidden=None, source=None, boundaries=boundaries,
    )


def test_the_copy_the_answer_was_kept_with_is_the_point_to_go_back_to(monkeypatch):
    cache, kept = _chat()
    monkeypatch.setattr(cache_state, "snapshot_untrimmable_cache", lambda _cache: pytest.fail("a second copy"))
    position, snapshot, _hidden = _taken(cache, [(2, None, None), (3, kept, None)]).anchor
    assert position == 3 and snapshot is kept
    # What the next read writes into the chat's own state never reaches it.
    cache[0].state = [mx.zeros((1, 4)), mx.zeros((1, 2, 2))]
    np.testing.assert_array_equal(np.asarray(snapshot.states[0][0]), np.full((1, 4), 3.0))


def test_a_chat_without_a_copy_at_its_end_is_copied_as_before():
    cache, elsewhere = _chat()
    position, snapshot, _hidden = _taken(cache, [(2, elsewhere, None)]).anchor
    assert position == 3 and snapshot is not elsewhere
    np.testing.assert_array_equal(np.asarray(snapshot.states[0][1]), np.full((1, 2, 2), 5.0))
