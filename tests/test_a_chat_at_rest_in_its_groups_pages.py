"""A chat that ends its turn beside other agents is in memory once.

Its answer's rows stay in the group's page pool, and its last prompt was saved
with rows of its own: twice the same chat at rest, 2.2 GiB for 23,000 tokens
on the 35B (23 December 2026). The older states hold the first of the answer's
pages now. The real page pool, the real bank, and rows that spell their tokens.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from test_chat_rows_held_once import Agents, _attention, _on_the_processor, _spells  # noqa: F401

from mtplx.cache_bank.codec import TreeCodec
from mtplx.models import qwen4_exp as q4

OTHER = [1 + i % 90 for i in range(900)]


def _ends_beside(other, tokens):
    """Two agents write in one page pool. The one that wrote ``tokens`` ends; its rows stay in the pages."""

    pool = q4.PagedBatchedQSACache.from_single_caches([_attention(tokens), _attention(other)], page_size=256)
    row = pool.extract_slot(0, parked=True)
    return pool.drop_slots([1]), row


@pytest.fixture(params=[0, 300], ids=["drafts from the start", "drafts from the middle"])
def at_rest(monkeypatch, request):
    """A chat after three turns beside another agent: the bank, its states, the pools of trunk and draft head."""

    monkeypatch.setattr(Agents, "drafts_from", request.param)
    agents = Agents()
    return _third_turn(agents, agents.turns(2))


def _third_turn(agents, states):
    states = [*states, states[-1] + [7] * 300]
    agents.put(states[-1], lease=False)
    states.append(states[-1] + [8] * 200)
    (trunk, row), (head, history) = _ends_beside(OTHER, states[-1]), _ends_beside(OTHER, states[-1][agents.drafts_from : -1])
    agents.put(states[-1], lease=True, prompt_len=len(states[-2]), rows=(row, history))
    return agents, {len(tokens): tokens for tokens in states}, trunk, head


def _buffer(rows):
    mx.eval(rows)
    return np.array(rows, copy=False).__array_interface__["data"][0]


def _layers(entry):
    if entry.live_ref_only:
        return [entry.cache_ref[0], entry.mtp_history_cache_ref[0]]
    return [entry.cache_snapshot.states[0], entry.mtp_history_snapshot.states[0]]


def _every_state_restores(agents, states):
    for entry in agents.held():
        tokens = states[entry.prefix_len]
        got = agents.restore(tokens + [5, 6])
        assert got.entry.prefix_len == len(tokens)
        assert _spells(got.cache, got.mtp_history_cache, tokens, agents.drafts_from)
        assert float(got.logits[0, 0]) == float(len(tokens))


def test_the_older_states_hold_the_pages_of_the_answer_and_no_rows_of_their_own(at_rest):
    agents, states, trunk, head = at_rest
    held = agents.held()
    assert len(held) > 4 and {entry.live_ref_only for entry in held} == {False, True}
    assert all(isinstance(layer, q4.HeldQSACache) for entry in held for layer in _layers(entry))
    longest = max(states)
    for pool, rows in ((trunk, longest), (head, longest - 1 - agents.drafts_from)):
        assert pool.total_live_pages == -(-rows // 256) + -(-len(OTHER) // 256)  # not one page more
    newest = held[-1]
    assert agents.bank.total_nbytes < 1.25 * (newest.rows_nbytes + newest.lease_aux_nbytes)
    _every_state_restores(agents, states)
    writer = zip(trunk.extract_slot(0).state, _attention(OTHER).state, strict=True)
    assert all(bool(mx.array_equal(rows, want)) for rows, want in writer)


def test_a_state_holds_only_the_pages_it_needs(at_rest):
    agents, states, trunk, _ = at_rest
    agents.bank._evict_entry(agents.held()[-1], reason="test")
    trunk._take_back_pages()
    left = max(entry.prefix_len for entry in agents.held())
    assert trunk.total_live_pages == -(-left // 256) + -(-len(OTHER) // 256)
    _every_state_restores(agents, states)


def test_a_group_that_needs_the_pages_gets_them_for_one_copy_of_the_chat(at_rest):
    agents, states, trunk, head = at_rest
    pages = -(-max(states) // 256)
    needed = trunk.free_pages + 1
    assert trunk.room_price(len(trunk._slot_pages[0]) + needed, ()) == (pages, False)
    for pool in (trunk, head):
        needed = pool.free_pages + 1
        pool._make_room(needed)
        assert pool.free_pages >= needed and not pool._held
    for at in (0, 1):  # trunk and draft head: every state reads the one copy
        layers = [_layers(entry)[at] for entry in agents.held()]
        assert len(layers) > 4 and all(type(layer) is q4.QSACache for layer in layers)
        assert len({_buffer(layer.state[0]) for layer in layers}) == 1
    _every_state_restores(agents, states)


@pytest.mark.parametrize("moved", [False, True])
def test_a_state_goes_to_the_ssd_from_the_pages_or_from_where_it_had_to_go(at_rest, moved):
    agents, states, trunk, _ = at_rest
    entry = next(entry for entry in agents.held() if not entry.live_ref_only)
    if moved:
        trunk._make_room(trunk.free_pages + 1)
    ours, plain = TreeCodec(block_size=256), TreeCodec(block_size=256)
    assert ours.encode(entry.cache_snapshot.states[0]) == plain.encode(_attention(states[entry.prefix_len]).state)
    assert dict(ours.tensors) == dict(plain.tensors)


def test_a_lone_next_turn_copies_the_answer_out_and_leaves_the_older_states_alone(at_rest):
    agents, states, trunk, _ = at_rest
    older = agents.held()[:-1]
    got = agents.restore(states[max(states)] + [9], mode="reference")
    assert got.restore_mode == "reference_lease" and _spells(got.cache, got.mtp_history_cache, states[max(states)], agents.drafts_from)
    assert [entry for entry in agents.held() if entry is not got.entry] == older
    for entry in older:
        tokens = states[entry.prefix_len]
        again = agents.restore(tokens + [5, 6])
        assert again.entry is entry and _spells(again.cache, again.mtp_history_cache, tokens, agents.drafts_from)


def test_the_next_prompt_gives_all_the_pages_back(at_rest):
    agents, states, trunk, head = at_rest
    prompt = states[max(states)] + [9] * 40
    states[len(prompt)] = prompt
    agents.put(prompt, lease=False)
    for pool in (trunk, head):
        pool._take_back_pages()
        assert not pool._held and pool.total_live_pages == -(-len(OTHER) // 256)
    _every_state_restores(agents, states)


def test_the_positions_of_a_picture_stay_with_an_older_answer():
    agents = Agents()
    states = agents.turns(2)
    older = next(entry for entry in agents.held() if entry.live_ref_only)
    positions = mx.arange(3 * older.prefix_len).reshape(3, -1)
    older.cache_ref[0].position_ids, older.cache_ref[0]._vision_table_end = positions, 40
    _third_turn(agents, states)
    layer = older.cache_ref[0]
    assert isinstance(layer, q4.HeldQSACache) and layer.position_ids is positions and layer._vision_table_end == 40
