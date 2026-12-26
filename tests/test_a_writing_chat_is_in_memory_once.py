"""A chat whose answer is being written beside other agents is in memory once.

Its prompt was saved with rows of its own, and then its rows were copied into the group's page pool to write on in:
five agents held 11 GB twice for as long as they wrote, and a client's agents write most of the time (26 December 2026,
Qwen4 35B). The saved prompt, and the older states that read its buffers, read the group's pages now. The real page
pool, the real bank, the driver's own steps, and rows that spell their tokens.
"""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from test_a_chat_at_rest_in_its_groups_pages import OTHER, _every_state_restores, _layers
from test_chat_rows_held_once import Agents, _attention, _on_the_processor, _recurrent, _spells  # noqa: F401

from mtplx.models import qwen4_exp as q4
from mtplx.server import openai as server

PAGE = 256


class Group:
    """The driver with one agent that writes ``OTHER`` and a chat that joins it after its prompt was saved."""

    def __init__(self, monkeypatch, prompt_tokens=1200, older_turns=2, drafts_from=0):
        monkeypatch.setattr(Agents, "drafts_from", drafts_from)
        self.agents = Agents()
        states = self.agents.turns(older_turns)
        self.prompt = (states[-1] if states else [9]) + [5 + i % 200 for i in range(prompt_tokens - len((states or [[9]])[-1]))]
        self.states = {len(tokens): tokens for tokens in [*states, self.prompt]}
        self.driver = d = server._Qwen4BatchedExecutionDriver(SimpleNamespace(), None, None)
        monkeypatch.setattr(d, "_has_mtp", lambda slot=None: True)
        self.short = False
        monkeypatch.setattr(d, "_memory_is_short", lambda: self.short)
        ahead = {"pages_ahead": 48, "pages_early": 48}  # as the scheduler asks for: room for what everybody will write
        monkeypatch.setattr(d, "_pool_pages_ahead", lambda: (ahead, ahead))
        self._arrive(1, OTHER, [_attention(OTHER), _recurrent(OTHER)], [_attention(OTHER[:-1])])
        d._sync_active_cohort((1,))
        self.drafted = self.prompt[drafts_from:-1]
        trunk, draft = _attention(self.prompt), _attention(self.drafted)
        self.entry = self.agents.put(self.prompt, lease=False, rows=(trunk, draft))
        self._arrive(2, self.prompt, [trunk, _recurrent(self.prompt)], [draft])
        if drafts_from:
            d._set_slot_mtp_position_base(2, [draft], drafts_from)
        d._saved_prompts[2] = self.agents.bank, weakref.ref(self.entry), False
        d._sync_active_cohort((1, 2))

    def _arrive(self, sid, tokens, cache, draft):
        d = self.driver
        d._live_slots[sid] = SimpleNamespace(slot_id=sid, reserved_tokens=len(tokens) + 900, verify_width=4, metadata={})
        d._slot_single_caches[sid], d._slot_single_mtp_caches[sid] = cache, draft

    @property
    def pool(self):
        return self.driver._active_cache[0]

    @property
    def draft_pool(self):
        return self.driver._active_mtp_cache[0]

    def write(self, words):
        """One round: the chat writes ``words``, the other agent as many of its own."""

        pool = self.pool
        pool.ensure_tail_pages_writable(len(words))
        for slot, new in ((0, [3] * len(words)), (1, words)):
            for word in new:
                at = pool.offsets[slot]
                pid, row = pool._slot_pages[slot][at // PAGE], at % PAGE
                assert pool._page_refcounts[pid] == 1, "somebody else reads this page"
                pool.k_pages[pid, :, row], pool.v_pages[pid, :, row] = mx.full((2, 32), word), mx.full((2, 32), word + 1)
                pool.raw_pages[pid, row] = mx.full((32,), word)
                if at % 4 == 0:
                    pool.pooled_pages[pid, row // 4] = mx.full((32,), word)
                pool.offsets[slot] += 1
                pool.pooled_lens[slot] = pool.offsets[slot] // 4
        mx.eval(q4.qwen4_cache_arrays(pool))

    def saved(self):
        return self.agents.held()


@pytest.fixture(params=[0, 300], ids=["drafts from the start", "drafts from the middle"])
def group(monkeypatch, request):
    return Group(monkeypatch, drafts_from=request.param)


def _pages(tokens):
    return -(-len(tokens) // PAGE)


def test_the_saved_prompt_and_its_older_states_read_the_pages_the_answer_is_written_in(group):
    before = group.agents.bank.total_nbytes
    buffers = [weakref.ref(leaf) for layer in _layers(group.entry) for leaf in layer]
    group.driver._keep_prompts_once()
    group.write([700, 701, 702])

    assert len(group.saved()) >= 4
    assert all(isinstance(layer, q4.HeldQSACache) for entry in group.saved() for layer in _layers(entry))
    gc.collect()
    assert not any(ref() is not None for ref in buffers), "the buffers the prompt was read into are still there"
    # One page more than the two chats take: the last of the prompt's, which the answer goes on in.
    assert group.pool.total_live_pages == _pages(group.prompt) + _pages(OTHER) + 1
    assert group.draft_pool.total_live_pages == _pages(group.drafted) + _pages(OTHER[:-1]) + 1
    # What the answer has anyway is not the store's to give back.
    rows = sum(leaf.nbytes for tokens in (group.prompt, group.drafted) for leaf in _attention(tokens).state)
    assert before - group.agents.bank.total_nbytes >= 0.95 * rows

    _every_state_restores(group.agents, group.states)
    assert _spells([group.pool.extract_slot(1), _recurrent(group.prompt)], None, group.prompt + [700, 701, 702]) is False
    got = group.pool.extract_slot(1)
    assert _spells([got, _recurrent(group.prompt + [700, 701, 702])], None, group.prompt + [700, 701, 702])


def test_the_store_is_charged_again_when_the_answer_is_stopped(group):
    group.driver._keep_prompts_once()
    group.write([700])
    while_writing = group.agents.bank.total_nbytes
    group.driver.release_slot(2)
    rows = sum(leaf.nbytes for tokens in (group.prompt, group.drafted) for leaf in _attention(tokens).state)
    assert group.agents.bank.total_nbytes - while_writing >= 0.95 * rows
    _every_state_restores(group.agents, group.states)


def test_making_room_for_another_prompt_spares_what_would_give_nothing_back(group):
    group.driver._keep_prompts_once()
    entry, bank = group.entry, group.agents.bank
    assert entry.held_nbytes < 0.1 * entry.whole_nbytes == 0.1 * entry.nbytes  # the SSD is told the whole size
    bank.shrink_for_admission(0)
    assert bank._entries.get(entry.token_ids) is entry
    _every_state_restores(group.agents, {len(entry.token_ids): group.prompt} | group.states)
    group.driver.release_slot(2)  # stopped: now the saved prompt is all there is, and it takes memory
    bank.shrink_for_admission(0)
    assert entry.token_ids not in bank._entries


def test_a_long_answer_ends_and_the_chat_is_still_in_memory_once(group):
    group.driver._keep_prompts_once()
    words = [100 + i % 500 for i in range(500)]
    for at in range(0, len(words), 50):
        group.write(words[at : at + 50])
    d, whole = group.driver, group.prompt + words
    d._retain_cohort((1,), park=True)
    row, draft = d._slot_single_caches.pop(2), d._slot_single_mtp_caches.pop(2)
    group.states[len(whole)] = whole
    # The draft head's history is not written here: a fresh one stands in for it.
    group.agents.put(whole, lease=True, prompt_len=len(group.prompt), rows=(row[0], _attention(whole[group.agents.drafts_from : -1])))
    del row, draft
    assert group.pool.total_live_pages == _pages(whole) + group.pool.slot_num_pages[0]
    _every_state_restores(group.agents, group.states)


def test_a_draft_history_that_began_again_is_not_taken_for_the_saved_one(group):
    """The stream stopped drafting for a while. What its history holds now belongs to other words of the chat."""

    group.driver._set_slot_mtp_position_base(2, None, 301)
    group.driver._keep_prompts_once()
    trunk, draft = _layers(group.entry)
    assert isinstance(trunk, q4.HeldQSACache) and not isinstance(draft, q4.HeldQSACache)
    _every_state_restores(group.agents, group.states)


def test_pages_are_made_free_by_chats_that_rest_and_not_by_one_that_writes(group):
    group.driver._keep_prompts_once()
    pool = group.pool
    needed = pool.free_pages + 1
    assert pool._in_the_way(needed, ()) == []
    assert pool.room_price(sum(pool.slot_num_pages) + needed, ())[1], "the pool has to grow for it"


def test_a_full_pool_leaves_the_saved_prompt_as_it_is_until_a_page_is_free(group):
    pool = group.pool
    taken = [pool._alloc_page() for _ in range(pool.free_pages)]
    group.driver._keep_prompts_once()
    assert not isinstance(_layers(group.entry)[0], q4.HeldQSACache) and pool.free_pages == 0
    _every_state_restores(group.agents, group.states)
    pool._release_page_ref(taken.pop())
    group.driver._keep_prompts_once()
    assert isinstance(_layers(group.entry)[0], q4.HeldQSACache)
    _every_state_restores(group.agents, group.states)


def _buffer(leaf):
    return np.array(leaf, copy=False).__array_interface__["data"][0]


@pytest.mark.parametrize("saved", ["in the pages", "in buffers of its own"])
def test_one_goes_on_alone_for_lack_of_memory_and_the_other_waits_with_all_that_is_saved_of_it(group, saved):
    """It takes its rows out of the pages, once, and its saved prompt and older states read them there. Nothing of it
    is thrown away: a user who stops it while it waits and writes again would wait for its whole prompt."""

    if saved == "in the pages":
        group.driver._keep_prompts_once()
    group.write([700, 701])
    group.short = True
    group.driver._sync_active_cohort((1,))
    pool, written = group.pool, group.prompt + [700, 701]
    assert pool.total_live_pages == pool.slot_num_pages[0] and not pool._held
    waiting = [group.driver._slot_single_caches[2][0], group.driver._slot_single_mtp_caches[2][0]]
    assert type(waiting[0]) is q4.QSACache and _spells([waiting[0], _recurrent(written)], None, written)
    assert len(group.saved()) >= 4
    for entry in group.saved():
        for saved_layer, layer in zip(_layers(entry), waiting, strict=True):
            assert [_buffer(leaf) for leaf in saved_layer.state] == [_buffer(leaf) for leaf in layer.state]
    _every_state_restores(group.agents, group.states)

    # Its turn comes: into the pages again, with the saved prompt.
    group.short = False
    group.driver._sync_active_cohort((1, 2))
    group.driver._keep_prompts_once()
    group.write([702])
    # The draft head has not read the words written here, so its history stays with the chat until it has.
    assert all(isinstance(_layers(entry)[0], q4.HeldQSACache) for entry in group.saved())
    assert group.pool.total_live_pages == _pages(written) + _pages(OTHER) + 1
    _every_state_restores(group.agents, group.states)


def test_the_pages_go_back_when_nobody_writes_on(group):
    """One of two was stopped for lack of memory, or makes way for the other."""

    group.driver._keep_prompts_once()
    group.write([700, 701])
    pools = [weakref.ref(layer) for layer in (group.driver._active_cache[0], *group.driver._active_mtp_cache)]
    group.short = True
    group.driver._retain_cohort((), park=True)
    gc.collect()
    assert [pool() for pool in pools] == [None, None]
    _every_state_restores(group.agents, group.states)


def test_a_group_that_stops_drafting_keeps_no_more_of_its_draft_pool_than_is_saved(group, monkeypatch):
    """Nine and more write plainly. The draft histories of those who write go, the saved ones stay readable."""

    d = group.driver
    d._keep_prompts_once()
    group.write([700])
    pool = weakref.ref(group.draft_pool)
    monkeypatch.setattr(d, "_cohort_prefers_ar_locked", lambda ids: True)
    third = [8 + i % 90 for i in range(700)]
    group._arrive(3, third, [_attention(third), _recurrent(third)], [_attention(third[:-1])])
    d._sync_active_cohort((1, 2, 3))
    assert d._active_mtp_cache is None and any(ref() is pool() for ref in d._homes)
    assert pool().total_live_pages == _pages(group.drafted)
    _every_state_restores(group.agents, group.states)
    group.agents.bank.clear()
    del group.entry
    gc.collect()
    assert pool() is None


@pytest.mark.parametrize("prompt_tokens", [1024, 1025, 1026, 1027, 1028, 1279])
def test_every_length_of_the_last_page(monkeypatch, prompt_tokens):
    group = Group(monkeypatch, prompt_tokens=prompt_tokens, older_turns=1)
    group.driver._keep_prompts_once()
    group.write([700, 701, 702, 703, 704])
    assert all(isinstance(layer, q4.HeldQSACache) for layer in _layers(group.entry))
    assert group.pool.total_live_pages == -(-(prompt_tokens + 5) // PAGE) + _pages(OTHER) + bool(prompt_tokens % PAGE)
    drafts = -(-(prompt_tokens - 1) // PAGE) + _pages(OTHER[:-1]) + bool((prompt_tokens - 1) % PAGE)
    assert group.draft_pool.total_live_pages == drafts
    _every_state_restores(group.agents, group.states)
