"""A chat is held once in memory, plus what differs between its saved states.

23 December 2026, two Claude Code windows on the 35B: one chat of 23,487 tokens
was in memory six times, 1.1 GB each, three prompt snapshots and three answer
leases. The turns here come in the order that did it, on the 35B's own
attention cache, and every row spells the token it belongs to.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache

from mtplx.cache_state import snapshot_cache, snapshot_untrimmable_cache
from mtplx.models.qwen4_exp import QSACache
from mtplx.session_bank import SessionBank

HEADS, WIDTH, RATIO = 2, 32, 4


def _rows(tokens, shape, axis):
    lead = [1] * len(shape)
    lead[axis] = len(tokens)
    values = np.broadcast_to(np.asarray(tokens, np.float32).reshape(lead), shape)
    return mx.array(values).astype(mx.float16)


def _attention(tokens) -> QSACache:
    layer, count = QSACache(RATIO), len(tokens)
    blocks = tokens[: count // RATIO * RATIO : RATIO]
    keys = _rows(tokens, (1, HEADS, count, WIDTH), 2)
    layer.state = (
        keys,
        keys + 1,
        _rows(tokens, (1, count, WIDTH), 1),
        _rows(blocks, (1, len(blocks), WIDTH), 1) if blocks else None,
    )
    mx.eval(*(leaf for leaf in layer.state if leaf is not None))
    return layer


def _recurrent(tokens) -> ArraysCache:
    layer = ArraysCache(size=2)
    mark = float(sum(tokens) % 1021)
    layer[0], layer[1] = mx.full((1, 2, 4), mark), mx.full((1, 4), mark)
    mx.eval(layer[0], layer[1])
    return layer


def _spells(cache, draft, tokens, drafts_from=0) -> bool:
    """Whether a restored state is the state after exactly ``tokens``, its draft history from ``drafts_from`` on."""

    def first(leaf, axis):
        return np.asarray(mx.moveaxis(leaf, axis, 0).reshape(leaf.shape[axis], -1)[:, 0].astype(mx.float32)).tolist()

    def layer_spells(layer, toks):
        keys, values, raw, pooled = layer.state
        blocks = toks[: len(toks) // RATIO * RATIO : RATIO]
        return (
            first(keys, 2) == toks
            and first(values, 2) == [tok + 1 for tok in toks]
            and first(raw, 1) == toks
            and (first(pooled, 1) if pooled is not None else []) == blocks
        )

    return (
        layer_spells(cache[0], tokens)
        and float(cache[1][0][0, 0, 0]) == float(sum(tokens) % 1021)
        and (draft is None or layer_spells(draft[0], tokens[drafts_from:-1]))
    )


class Agents:
    """One bank, one chat, the way a group of agents and a lone agent use it."""

    drafts_from = 0  # the draft head's history begins here: later than 0 when a lane without one read what comes before

    def __init__(self, **kw):
        self.rt = SimpleNamespace(
            model_path=Path("models/rows"),
            mtp_enabled=True,
            make_cache=lambda: [QSACache(RATIO), ArraysCache(size=2)],
            make_mtp_cache=lambda: [QSACache(RATIO)],
        )
        self.bank = SessionBank(max_entries=64, max_bytes=1 << 26, per_session_max_bytes=1 << 26, **kw)
        self.ident = dict(hidden_variant="post_norm", mtp_history_policy="committed")
        self.checkpoints: list = []

    def put(self, tokens, *, lease: bool, prompt_len=None, session="chat", rows=None, **kw):
        trunk, history = rows or (_attention(tokens), _attention(tokens[self.drafts_from : -1]))
        cache, draft = [trunk, _recurrent(tokens)], [history]
        history = {"mtp_history_cache_ref": draft} if lease else {"mtp_history_snapshot": snapshot_cache(draft)}
        if prompt_len is None:
            self.checkpoints.append((len(tokens), snapshot_untrimmable_cache(cache), mx.ones((1, 1, 4))))
        entry = self.bank.put(
            runtime=self.rt, token_ids=tokens, cache=cache, logits=mx.full((1, 4), float(len(tokens))),
            hidden=mx.ones((1, 1, 4)), keep_live_ref=lease, session_id=session, snapshot_epoch=len(tokens),
            mtp_snapshot_epoch=len(tokens), gdn_boundaries=list(self.checkpoints), **history, **self.ident, **kw,
        )
        assert entry is not None
        return entry

    def turns(self, count, start=600):
        """Prompt snapshot, answer lease, prompt snapshot, ... Returns the tokens of every state."""

        tokens, states = [1 + i % 700 for i in range(start)], []
        for turn in range(count):
            self.put(tokens, lease=False)
            states.append(list(tokens))
            tokens = tokens + [100 + turn] * 13
            self.put(tokens, lease=True, prompt_len=len(states[-1]))
            states.append(list(tokens))
            tokens = tokens + [300 + turn] * 21
        return states

    def held(self):
        return sorted(self.bank._entries.values(), key=lambda entry: entry.prefix_len)

    def restore(self, tokens, mode="clone"):
        return self.bank.restore(
            self.rt, tokens, mode=mode, session_id="chat", cache_factory=self.rt.make_cache if mode == "clone" else None,
            mtp_cache_factory=self.rt.make_mtp_cache if mode == "clone" else None, **self.ident,
        )


def _address(entry, *, drafts=False):
    saved, live = (
        (entry.mtp_history_snapshot, entry.mtp_history_cache_ref) if drafts else (entry.cache_snapshot, entry.cache_ref)
    )
    states = saved.states if not entry.live_ref_only else [live[0].state]
    keys = states[0][0]
    mx.eval(keys)
    return np.array(keys, copy=False).__array_interface__["data"][0]


@pytest.fixture(autouse=True)
def _on_the_processor():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


@pytest.mark.parametrize("drafts_from", [0, 300])
def test_the_turns_that_held_one_chat_six_times_hold_it_once(monkeypatch, drafts_from):
    monkeypatch.setattr(Agents, "drafts_from", drafts_from)
    agents = Agents()
    states = {len(tokens): tokens for tokens in agents.turns(5)}
    held = agents.held()
    assert sorted(entry.live_ref_only for entry in held) == [False] * 3 + [True] * 3
    assert len({_address(entry) for entry in held}) == len({_address(entry, drafts=True) for entry in held}) == 1
    newest = held[-1]
    alone = newest.rows_nbytes + newest.lease_aux_nbytes
    assert agents.bank.total_nbytes < 1.25 * alone
    # The Cache page adds these up.
    assert sum(row["nbytes"] for row in agents.bank.to_dict()["prefixes"]) == agents.bank.total_nbytes
    for entry in held:  # each still serves its own restore, unchanged
        tokens = states[entry.prefix_len]
        got = agents.restore(tokens + [5, 6])
        assert got.entry.prefix_len == len(tokens)
        assert _spells(got.cache, got.mtp_history_cache, tokens, drafts_from)
        assert float(got.logits[0, 0]) == float(len(tokens))


def test_a_turn_in_progress_holds_its_chat_once_too():
    agents = Agents()
    states = agents.turns(3)
    prompt = states[-1] + [7] * 21
    agents.put(prompt, lease=False)
    assert len({_address(entry) for entry in agents.held()}) == 1
    got = agents.restore(states[-1] + [9])  # the user stops it and writes something else
    assert got.entry.prefix_len == len(states[-1])
    assert _spells(got.cache, got.mtp_history_cache, states[-1])


def test_a_lone_next_turn_takes_the_rows_and_the_older_states_as_checkpoints():
    agents = Agents()
    states = agents.turns(3)
    newest = agents.held()[-1]
    got = agents.restore(states[-1] + [9], mode="reference")
    assert got.restore_mode == "reference_lease" and got.entry is newest
    assert _spells(got.cache, got.mtp_history_cache, states[-1])
    # Nobody else reads these buffers, so the next write goes in place.
    assert all(entry.rows is not newest.rows for entry in agents.held() if entry is not newest)
    assert {len(tokens) for tokens in states[-6:-1]} <= {int(record[0]) for record in newest.gdn_boundaries}
    assert agents.bank.total_nbytes == newest.held_nbytes < newest.rows_nbytes


def test_the_lease_of_a_prompt_being_answered_is_not_read_by_others():
    agents = Agents()
    states = agents.turns(2)
    answering = agents.put(states[-1] + [7] * 21, lease=True, resumed_at=len(states[-1]))
    older = [entry for entry in agents.held() if entry is not answering]
    assert older and all(entry.rows is not answering.rows for entry in older)
    assert _address(answering) not in {_address(entry) for entry in older}


def test_a_prompt_sent_again_keeps_the_buffers_its_answer_is_written_into():
    """Regenerate, two turns back: the longer states of the chat are at rest,
    the repeated prompt is being answered. It read its rows from theirs, and
    its first answer step then copied the whole chat, 3.9 GB at 150,000 tokens."""

    agents = Agents()
    states = agents.turns(3)
    answering = agents.put(states[2], lease=True, resumed_at=len(states[2]) - 1)
    others = [entry for entry in agents.held() if entry is not answering]
    assert max(entry.prefix_len for entry in others) > answering.prefix_len
    assert _address(answering) not in {_address(entry) for entry in others}
    assert len({_address(entry) for entry in others}) == 1  # they still share theirs
    assert answering.rows_nbytes == answering.rows.nbytes  # and it is charged for its own


def test_a_chat_that_left_its_rows_in_a_groups_pages_is_never_copied_out_for_this():
    class InPages(QSACache):
        """A chat's layer in the page pool of the group it left: reading it copies the rows out."""

        def lend_to(self, other):
            raise AssertionError("nobody asked for a loan")

        @property
        def state(self):
            raise AssertionError("the rows were copied out of the group's pages")

    agents = Agents()
    states = agents.turns(3)
    paged = next(entry for entry in agents.held() if entry.live_ref_only)
    for layers, rows in ((paged.cache_ref, paged.prefix_len), (paged.mtp_history_cache_ref, paged.prefix_len - 1)):
        layers[0] = InPages(RATIO)
        layers[0].kv.offset, layers[0].pooled_len = rows, rows // RATIO
    prompt = states[-1] + [7] * 21
    agents.put(prompt, lease=False)  # the next prompt is saved: the older answer reads its rows from there
    assert type(paged.cache_ref[0]) is type(paged.mtp_history_cache_ref[0]) is QSACache
    got = agents.restore(states[1] + [9])
    assert got.entry is paged and _spells(got.cache, got.mtp_history_cache, states[1])
    newest = agents.put(prompt + [8] * 13, lease=True, prompt_len=len(prompt))
    newest.cache_ref[0] = InPages(RATIO)  # and it lends its own to nobody
    agents.bank._hold_rows_once(newest)


def test_the_rows_stay_charged_when_the_newest_state_leaves():
    agents = Agents()
    agents.turns(3)
    newest = agents.held()[-1]
    rows = newest.rows_nbytes
    agents.bank._evict_entry(newest, reason="test")
    assert agents.held() and agents.bank.total_nbytes > rows
    for entry in agents.held():
        agents.bank._evict_entry(entry, reason="test")
    assert agents.bank.total_nbytes == 0


def test_another_branch_and_another_chat_keep_their_own_rows():
    agents = Agents()
    states = agents.turns(2)
    branch = agents.put(states[1][:-3] + [11] * 40, lease=False)
    other = agents.put(states[-1] + [12] * 9, lease=False, session="another chat")
    got = agents.restore(states[2] + [5])  # the prompt both branches do not share
    assert got.entry.prefix_len == len(states[2])
    assert _spells(got.cache, got.mtp_history_cache, states[2])
    assert got.entry.rows is not branch.rows
    assert sum(entry.rows is other.rows for entry in agents.held()) == 1
