"""Agents that begin alike keep one recurrent state for the place where they part, not one each (26 December 2026)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from test_chat_rows_held_once import Agents, _attention, _on_the_processor, _recurrent, _spells  # noqa: F401

from mtplx.cache_state import snapshot_cache, snapshot_untrimmable_cache

SHARED = [3 + at % 700 for at in range(1024)]


def _buffers(state):
    return {
        np.array(leaf, copy=False).__array_interface__["data"][0]
        for layer in state if layer is not None for leaf in layer
    }


def _point(entry, place=len(SHARED)):
    return next(record for record in entry.gdn_boundaries if record[0] == place)


def _agent(agents, name, *, begins=SHARED, hidden=None, lease=False, **ident):
    """Agent ``name`` saves its prompt, with a point of its own where the shared beginning ends."""

    tokens = [*begins, *(1000 + 7 * name + at for at in range(300))]
    cache, draft = [_attention(tokens), _recurrent(tokens)], [_attention(tokens[:-1])]
    point = snapshot_untrimmable_cache([cache[0], _recurrent(begins)])
    history = {"mtp_history_cache_ref": draft} if lease else {"mtp_history_snapshot": snapshot_cache(draft)}
    entry = agents.bank.put(
        runtime=agents.rt, token_ids=tokens, cache=cache, logits=mx.zeros((1, 4)), hidden=mx.ones((1, 1, 4)),
        keep_live_ref=lease, session_id=f"main:agent:{name}", snapshot_epoch=len(tokens), mtp_snapshot_epoch=len(tokens),
        gdn_boundaries=[(len(begins), point, hidden)], **history, **{**agents.ident, "policy_fingerprint": "thinking", **ident},
    )
    assert entry is not None and [record[0] for record in entry.gdn_boundaries] == [len(begins)]
    return entry


@pytest.mark.parametrize("lease", [False, True])
def test_five_agents_keep_one_state_for_the_place_where_they_part(lease):
    agents = Agents()
    entries = [_agent(agents, name, lease=lease) for name in range(5)]
    kept = _buffers(_point(entries[0])[1].states)
    assert all(_buffers(_point(entry)[1].states) == kept for entry in entries)

    # Whoever goes, the others still serve that place, and who goes on from it gets a state of its own.
    agents.bank._evict_entry(entries[0], reason="test")
    for entry in entries[1:]:
        cache = agents.bank.restore_entry_prefix_cache(agents.rt, entry, len(SHARED), mode="clone", session_id="new")[0]
        assert _spells(cache, None, SHARED) and not _buffers([cache[1].state]) & kept


def test_a_point_is_shared_for_the_same_tokens_only_and_loses_nothing():
    agents = Agents()
    first = _agent(agents, 1)
    states = {id(_point(first)[1])}
    for other in (
        _agent(agents, 2, begins=[4, *SHARED[1:]]),  # other tokens before it
        _agent(agents, 3, policy_fingerprint="no thinking"),  # a chat with other settings
        _agent(agents, 4, hidden=mx.ones((1, 1, 4))),  # it knows more than the first about that place
    ):
        assert id(_point(other)[1]) not in states
        states.add(id(_point(other)[1]))
    last = _agent(agents, 5)
    assert _point(last)[1] is _point(other)[1] and _point(last)[2] is not None
