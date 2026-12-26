# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Whole answers with copied rounds: broken at every place, ended at every place, under every setting a client can send.

The lane is replaced by one that copies on command: it knows how the answer goes on and offers that, wrong from a chosen
word on. So every size of round breaks at every place, however rarely that happens in a real chat. The models are tiny and
random, their layers are the real ones: recurrent state, plain and sparse attention, experts.

On the GPU a wide round and a narrow one round differently, so two right answers may part where two words are nearly equal.
What is asked is therefore that every word of an answer is the best one of a fresh read, or as near to it as in an answer
without copies, and that the chat's memory is that of a fresh read just as closely.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation
from mtplx.cache_state import snapshot_cache
from mtplx.copied_rounds import experts
from mtplx.engine.site import load_early
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from mtplx.session_bank import SessionBank
from tests.a3b_tiny_synth import prompt, tiny_model_with_draft_head
from tests.copy_lane_world import needed_engine

load_early()
GREEDY = SamplerConfig(temperature=0.0)
#: The sampled way of deciding, with one word left to draw: every size of round, and still a known answer.
ONE_WORD = SamplerConfig(temperature=1.0, top_p=1.0, top_k=1)


class Draft:
    """A draft as the engine's class gives it."""

    at, own, left = 1, False, 0

    def __init__(self, tokens: list[int]) -> None:
        self.tokens, self.rows = tokens, len(tokens) + 1

    def __len__(self) -> int:
        return len(self.tokens)

    def ids(self, last_word: int) -> mx.array:
        return mx.array([[last_word, *self.tokens]], mx.int32)

    def mass(self, support: int):
        ids = np.array([[(word + k) % 256 for k in range(support)] for word in self.tokens], dtype=np.int32)
        mass = np.zeros(ids.shape, dtype=np.float32)
        mass[:, 0] = 1.0
        return mx.array(ids), mx.array(mass)


class Commanded:
    """The calls of the engine's class. ``plan(lane, most rows)`` says (rows, right words) for a round, or None."""

    answer: list[int] = []  # how the answer goes on, as far as anybody knows
    go_on = None  # (words, how many): what comes after them, where the answer is not known or has left the known way
    plan = staticmethod(lambda lane, room: None)
    opened: list["Commanded"] = []

    def __init__(self, widths, costs_ms=None, speller=None, control=None, steady=False) -> None:
        self.widths, self.steady = tuple(sorted(widths)), steady
        self.words, self.offered, self.told, self.done, self.asked = [], [], [], [], 0
        self.passage = (0, 0)
        Commanded.opened.append(self)

    def read(self, tokens) -> None:
        self.before = [int(word) for word in tokens]

    def __len__(self) -> int:
        return len(self.before) + len(self.words)

    def wrote(self, tokens) -> None:
        self.words += [int(word) for word in tokens]

    def propose(self, max_rows: int) -> Draft | None:
        self.asked += 1
        order, at = Commanded.plan(self, max_rows), len(self.words)
        if order is None:
            return None
        rows, right = order
        if Commanded.go_on is not None:
            known = self.answer if self.words == self.answer[:at] else list(self.words)
            if at + rows > len(known):
                known = known + Commanded.go_on(self.before + known, max(16, at + rows - len(known)))
            Commanded.answer = known
        if at + rows > len(self.answer):
            return None
        assert rows in self.widths and rows <= max_rows
        block = self.answer[at : at + rows - 1]
        if right < len(block):
            block[right] = (block[right] + 1) % 200
        self.offered.append((at, rows, right))
        return Draft(block)

    def result(self, rows: int, kept: int, ms: float) -> None:
        self.told.append((rows, kept))
        # A round may be shorter than what was offered: only sizes that are ready at this length of chat are run.
        _, ordered, right = self.offered[-1]
        self.done += [(rows, right)] if rows == ordered and kept == min(right, rows - 1) else []

    def ordinary(self, tokens: int, ms=None) -> None: ...

    def rewind(self, words: int) -> None:
        del self.words[len(self.words) - words :]

    def forecast(self) -> list[int]:
        return []

    def chat(self) -> None:
        """What a saved chat would keep of the index."""

    def stats(self) -> dict:
        by_rows: dict[int, tuple[int, int]] = {}
        for rows, kept in self.told:
            rounds, words = by_rows.get(rows, (0, 0))
            by_rows[rows] = (rounds + 1, words + kept)
        kept = sum(kept for _, kept in self.told)
        return {
            "rounds": len(self.told), "offers": len(self.offered), "drafted": sum(rows - 1 for rows, _ in self.told), "kept": kept,
            "own_rounds": 0, "own_kept": 0, "rewritten_rounds": 0, "found_again": 0, "by_rows": by_rows, "ms_saved": 0.0, "costs_ms": {}, "index_bytes": 0,
        }


@pytest.fixture
def commanded(monkeypatch):
    """Every lane that an answer opens is a commanded one."""
    monkeypatch.setattr(needed_engine().native_module(), "CopyLane", Commanded, raising=False)

    def forget() -> None:
        Commanded.answer, Commanded.opened, Commanded.go_on = [], [], None
        Commanded.plan = staticmethod(lambda lane, room: None)

    forget()
    yield Commanded
    forget()


class Words:
    eos_token_id = None

    def decode(self, ids, **_more):
        return " ".join(map(str, ids))


#: name: (the tiny model, runs in the lane of the dense packs). Eight experts of eight: which ones are picked cannot turn
#: on a last bit, as it does with random weights. Their product needs the GPU.
FAMILIES = {
    "dense": (dict(dense=True), True),
    "dense, other packing": (dict(dense=True), False),
    "experts": (dict(dense=False, num_experts=8, num_experts_per_tok=8), False),
}


#: What a test asks is the same code for every model, but for the way a check keeps its state.
ONE = pytest.mark.parametrize("pack", ["dense"], indirect=True)
TWO = pytest.mark.parametrize("pack", ["dense", "experts"], indirect=True)


@pytest.fixture(params=list(FAMILIES))
def pack(request, monkeypatch):
    layers, lane = FAMILIES[request.param]
    before = mx.default_device()
    if not mx.metal.is_available() or os.environ.get("COPY_LANE_ON_CPU"):
        if not layers["dense"]:
            pytest.skip("the library's expert product takes 16-bit numbers on the GPU only")
        mx.set_default_device(mx.cpu)
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY", raising=False)
    if not lane:
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    with tempfile.TemporaryDirectory() as folder:
        yield MTPLXRuntime(tiny_model_with_draft_head(Path(folder), **layers), Words(), Path("."), True, MTPContract(), dense_verify_default=lane)
    mx.set_default_device(before)


CHAT = prompt(48)


def write(rt, sampler=GREEDY, tokens=150, *, chat=CHAT, **more):
    more = {"stop_token_ids": set(), "seed": 11, "mtp_history_policy": "committed", **more}
    return generation.generate_mtpk(
        rt, chat, max_tokens=tokens, sampler=sampler, draft_sampler=sampler, speculative_depth=3,
        mtp_cache_policy="persistent", verify_strategy="capture_commit", capture_final_state=True, **more)


class GoOn:
    """The next words, one at a time and without any draft. Where nothing else was written meanwhile it goes on from where
    it stopped, and reads nothing twice."""

    def __init__(self, rt) -> None:
        self.rt, self.read = rt, []

    def _forward(self, words: list[int]) -> None:
        self.logits = self.rt.forward_ar(mx.array([words], mx.int32), cache=self.cache)

    def __call__(self, words: list[int], count: int) -> list[int]:
        if not self.read or words[: len(self.read)] != self.read:
            self.cache, self.read = self.rt.make_cache(), []
        if len(words) > len(self.read):
            self._forward(words[len(self.read) :])
        out: list[int] = []
        for _ in range(count):
            out.append(int(mx.argmax(self.logits[0, -1]).item()))
            self._forward(out[-1:])
        self.read = [*words, *out]
        return out


def _known(rt, commanded, sampler=ONE_WORD, tokens=150, **more):
    """The answer without copies; from now on the lane knows it, and finds out what it needs beyond it."""
    commanded.plan = staticmethod(lambda lane, room: None)
    out = write(rt, sampler, tokens, **more)
    commanded.answer = [int(word) for word in out.tokens]
    commanded.go_on = GoOn(rt)
    return out


def _widest(lane, room):
    """The widest copy there is room for, all of it right."""
    fits = [rows for rows in lane.widths if rows <= room]
    return (fits[-1], fits[-1]) if fits else None


def _whole(rt, commanded, rows: int, answer: list[int]) -> tuple[int, list[int]]:
    """Where the first copy starts and an answer in which one of so many rows, after one ordinary round, stands whole.

    On the GPU a wide round rounds otherwise than single words do, and a random model is nearly undecided at one word in
    fifty. There the copy takes the word the model writes in this very round, and is tried again."""
    for _ in range(40):
        orders = [None, (rows, rows)]
        commanded.answer = list(answer)
        commanded.plan = staticmethod(lambda lane, room: orders.pop(0) if orders else None)
        words = [int(word) for word in write(rt, ONE_WORD, 4 + rows + 24).tokens]
        lane = commanded.opened[-1]
        assert [size for size, _ in lane.told] == [rows], lane.told
        (at, _, _), kept = lane.offered[0], lane.told[0][1]
        if kept == rows - 1:
            return at, words
        words = words[: at + kept + 1]
        answer = [*words, *GoOn(rt)([*CHAT, *words], rows)]
    raise AssertionError(f"no copy of {rows} rows stands whole")


# ---------------------------------------------------------------------------------------------- against a fresh read


def _state(cache) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Keys and values as far as they are filled, and the recurrent states."""
    rows, states = [], []
    for layer in cache:
        if getattr(layer, "keys", None) is not None:
            rows += [np.array(part[..., : int(layer.offset), :].astype(mx.float32)) for part in (layer.keys, layer.values)]
        else:
            parts = getattr(layer, "state", None) or getattr(layer, "cache", ())
            states += [np.array(part.astype(mx.float32)) for part in parts if isinstance(part, mx.array)]
    return rows, states


def _far(ours: np.ndarray, theirs: np.ndarray, axes=None) -> np.ndarray:
    return np.sqrt(((ours - theirs) ** 2).sum(axes) / ((theirs**2).sum(axes) + 1e-9))


class Reading:
    """How far an answer is from a fresh read of chat and answer in one go."""

    def __init__(self, rt, out, chat=CHAT) -> None:
        words = [int(word) for word in out.tokens]
        whole, fresh = [*chat, *words], rt.make_cache()
        logits = np.array(rt.forward_ar(mx.array([whole], mx.int32), cache=fresh)[0].astype(mx.float32))
        before = logits[len(chat) - 1 : len(whole) - 1]
        #: How much better than each word the best one was, the worst place first.
        self.gap = np.sort(before.max(1) - before[np.arange(len(words)), words])[::-1]
        #: The chat's memory. None: the answer left none behind. Infinite: it has another length than the words.
        self.rows = self.state = None
        if out.final_state is not None:
            self.rows = self.state = math.inf
            (rows, states), (fresh_rows, fresh_states) = _state(out.final_state.final_trunk_cache), _state(fresh)
            if [part.shape for part in rows + states] == [part.shape for part in fresh_rows + fresh_states]:
                self.rows = max(float(_far(a, b, (0, 1, 3)).max()) for a, b in zip(rows, fresh_rows))
                self.state = max(float(_far(a, b)) for a, b in zip(states, fresh_states))

    def as_near_as(self, other: "Reading") -> bool:
        """Three times the distance of an answer without copies is still rounding; one word too many or too few is not."""
        assert other.rows != math.inf, "the answer without copies is no measure: its memory has another length than its words"
        pairs = [(self.gap[0], other.gap[0])]
        if other.rows is not None:
            pairs += [(self.rows, other.rows), (self.state, other.state)]
        return all(ours is not None and ours <= 0.03 + 3 * theirs for ours, theirs in pairs)

    def __repr__(self) -> str:
        return f"<best word better by {self.gap[0]:.3f}, rows {self.rows}, recurrent state {self.state} apart>"


@TWO
def test_the_measure_sees_one_word_too_many(pack, commanded):
    """The tests' own test: the state of a chat with one word more, and an answer with one word the model did not choose."""
    out = _known(pack, commanded, tokens=60)
    right = Reading(pack, out)
    assert right.as_near_as(right), right
    if not experts(pack.model)[0]:  # with experts a random model is nearly undecided more often
        assert max(right.gap[0], right.rows, right.state) < 0.1, f"an answer without copies is far from a fresh read: {right}"
    behind = SimpleNamespace(tokens=list(out.tokens), final_state=write(pack, ONE_WORD, 59).final_state)
    assert not Reading(pack, behind).as_near_as(right)
    (_, now), (_, then) = _state(out.final_state.final_trunk_cache), _state(behind.final_state.final_trunk_cache)
    assert max(float(_far(a, b)) for a, b in zip(then, now)) > 2 * (0.03 + 3 * right.state), "a recurrent state one word behind looks right"
    other = [*out.tokens[:-1], (int(out.tokens[-1]) + 1) % 200]
    assert Reading(pack, SimpleNamespace(tokens=other, final_state=None)).gap[0] > 0.03 + 3 * right.gap[0]


def test_broken_copies_leave_the_state_of_their_kept_words(pack, commanded):
    """One answer in which narrow rounds break at every place and wide ones near their start, in the middle and nowhere, after
    ordinary rounds and after other copies. The recurrent state must be that of the last word that stands; three older faults
    of ours left it words behind."""
    right = Reading(pack, _known(pack, commanded, tokens=200))
    widths, rng = commanded.opened[-1].widths, random.Random(3)
    assert len(widths) > 1, widths
    orders = [(rows, k) for rows in widths for k in range(rows) if rows <= 9 or k in (1, rows // 2, rows - 1)]

    def plan(lane, room):
        """Every break until it has run, in any order, and an ordinary round in between now and then."""
        left = [order for order in orders if order not in lane.done and order[0] <= room]
        return rng.choice(left) if left and rng.random() < 0.7 else None

    commanded.plan = staticmethod(plan)
    out = write(pack, ONE_WORD, sum(k + 1 for _, k in orders) + 6 * len(orders))
    assert Reading(pack, out).as_near_as(right), (Reading(pack, out), right)
    done = set(commanded.opened[-1].done)  # the few that are missing broke elsewhere: two words were nearly equal there
    assert len(set(orders) - done) <= len(orders) // 4 and {rows for rows, _ in done} == set(widths), set(orders) - done


def test_a_greedy_answer_is_the_same_with_copies_in_every_round(pack, commanded):
    known, rng = list(_known(pack, commanded, GREEDY, 200).tokens), random.Random(5)
    commanded.go_on = None

    def plan(lane, room):
        fits = [rows for rows in lane.widths if rows <= room]
        return (rows := rng.choice(fits), rng.randrange(rows)) if fits else None

    commanded.plan = staticmethod(plan)
    assert list(write(pack, GREEDY, 200).tokens) == known
    assert len(commanded.opened[-1].told) > 12


@ONE
def test_temperature_0_and_a_chosen_seed_never_look_at_the_clock(pack, commanded):
    for sampler, more, steady in ((GREEDY, {}, True), (ONE_WORD, {"seed_explicit": True}, True), (ONE_WORD, {"seed_explicit": False}, False)):
        write(pack, sampler, 8, **more)
        assert commanded.opened[-1].steady is steady, (sampler.temperature, more)


# ---------------------------------------------------------------------------------------------- the ends


@TWO
def test_an_answer_ends_inside_a_copy_where_it_should(pack, commanded):
    """An end word at the first, a middle and the last place of a narrow and a wide round, and an answer whose limit falls just
    before and just behind the end of one."""
    known = _known(pack, commanded, tokens=180)
    right, widths = Reading(pack, known), commanded.opened[-1].widths

    def run(rows: int, answer: list[int], tokens: int, **more):
        """One ordinary round, then one copy of so many rows, all of it right."""
        turns = [None, (rows, rows)]
        commanded.answer = list(answer)
        commanded.plan = staticmethod(lambda lane, room: turns.pop(0) if turns and (turns[0] is None or rows <= room) else None)
        out = write(pack, ONE_WORD, tokens, **more)
        words = [int(token) for token in out.tokens]
        assert tuple(out.final_state.generated_token_ids) == tuple(words), (rows, more)
        assert Reading(pack, out).as_near_as(right), (rows, tokens, more, Reading(pack, out), right)
        return out, words

    for rows in (widths[0], max(rows for rows in widths if rows <= 32)):
        at, answer = _whole(pack, commanded, rows, [int(word) for word in known.tokens])
        for place in (0, rows // 2, rows - 1):
            word = answer[at + place]
            if word in answer[: at + place]:
                continue  # it would end the answer earlier
            out, words = run(rows, answer, at + rows + 12, stop_token_ids={word})
            assert words == answer[: at + place + 1] and out.finish_reason == "stop", (rows, place, words[-3:], word)
        for most in (at + rows - 1, at + rows + 1):
            out, words = run(rows, answer, most)
            assert len(words) == most and out.finish_reason == "length", (rows, most, len(words))


@TWO
def test_a_stop_in_the_middle_keeps_what_was_shown(pack, commanded):
    """Esc, a lost connection, a model switch: at any round. The words handed out are the words kept, never more than asked for."""
    right = Reading(pack, _known(pack, commanded, tokens=150))
    commanded.plan = staticmethod(_widest)
    for rounds in (1, 2, 5):
        shown, looks = [], iter(range(10_000))
        out = write(pack, ONE_WORD, 260, token_callback=shown.extend, abort_check=lambda: next(looks) > 3 * rounds)
        assert shown == [int(token) for token in out.tokens] and len(shown) <= 260, rounds
        if shown and out.final_state is not None and out.final_state.safe_to_commit:
            assert Reading(pack, out).as_near_as(right), (rounds, Reading(pack, out), right)


@TWO
def test_the_next_turn_goes_on_from_an_answer_full_of_copies(pack, commanded):
    """What the store keeps of such an answer is its words and no more: the next turn reads its own words only, as after an
    answer without a copy, and its memory is that of a fresh read of the whole chat."""

    def turns(plan):
        commanded.plan = plan
        first, bank = write(pack, ONE_WORD, 200), SessionBank()
        said, final = [*CHAT, *map(int, first.tokens)], first.final_state
        assert final.safe_to_commit
        saved = bank.put(
            runtime=pack, token_ids=said, cache=final.final_trunk_cache, logits=final.final_logits, hidden=final.final_hidden,
            hidden_variant="post_norm", session_id="chat", mtp_history_policy="committed", snapshot_epoch=len(said),
            mtp_history_snapshot=snapshot_cache(final.final_committed_mtp_cache), mtp_snapshot_epoch=len(said))
        assert saved is not None
        commanded.plan, chat = staticmethod(lambda lane, room: None), [*said, 7, 9, 11, 13]
        second = write(pack, ONE_WORD, 60, chat=chat, session_bank=bank, session_id="chat")
        return second.stats.cached_tokens, Reading(pack, second, chat)

    _known(pack, commanded, tokens=200)
    kept, right = turns(commanded.plan)
    kept_after_copies, near = turns(_some(random.Random(0)))
    assert sum(kept for _, kept in commanded.opened[-2].told) > 60, "the first answer hardly copied"
    assert kept_after_copies == kept >= len(CHAT) + 200
    assert near.as_near_as(right), (near, right)


# ---------------------------------------------------------------------------------------------- the chat's memory


@pytest.mark.parametrize("pack, spare", [("dense", 1), ("dense", 127), ("dense, other packing", 127), ("experts", 127)], indirect=["pack"])
def test_a_wide_round_where_the_chats_memory_ends(pack, commanded, spare):
    """The chat's memory grows in steps. A round that ends on, before and behind such a step writes what it should."""
    chat = prompt(1024 - spare, seed=9)
    right = Reading(pack, _known(pack, commanded, tokens=260, chat=chat), chat)
    commanded.plan = staticmethod(_widest)
    out = write(pack, ONE_WORD, 260, chat=chat)
    assert max(rows for rows, _ in commanded.opened[-1].told) == commanded.opened[-1].widths[-1]
    assert Reading(pack, out, chat).as_near_as(right), (Reading(pack, out, chat), right)


@TWO
def test_the_draft_head_has_read_what_was_copied(pack, commanded):
    """After an answer full of copies the head's memory is as long as after one without: nothing waits, nothing is lost."""

    def read(out) -> list[int]:
        return [int(layer.offset) for layer in out.final_state.final_committed_mtp_cache]

    plain = read(_known(pack, commanded, tokens=200))
    commanded.plan = staticmethod(_widest)
    out = write(pack, ONE_WORD, 200)
    assert len(out.tokens) == 200 and read(out) == plain and plain[0] > 200, (read(out), plain)
    # And in the middle of a long copy: no more than a few hundred words wait for it.
    assert sum(kept + 1 for _, kept in commanded.opened[-1].told) > 150


@ONE
def test_a_long_chat_is_not_copied_round_by_round(pack, commanded):
    """The chat's memory stays where it is, also in the round after a break, when its state is still to be written. An early
    look at it once made the engine copy all of it in every round."""
    chat = prompt(2_000, seed=4)
    commanded.answer = [int(word) for word in write(pack, ONE_WORD, 80, chat=chat).tokens]
    commanded.go_on = GoOn(pack)
    size = 2_000 * 64 * 2  # the keys of the one attention layer
    more: dict[str, list[int]] = {}

    def watched(name: str, order):
        def plan(lane, room):
            """Between two of these calls lies one round. What did it take beyond what was there before?"""
            more.setdefault(name, []).append(mx.get_peak_memory() - watched.before)
            watched.before = mx.get_active_memory()
            mx.reset_peak_memory()
            return order(lane, room)

        watched.before = mx.get_active_memory()
        return staticmethod(plan)

    narrow = commanded.opened[-1].widths[0]
    for name, order in (("ordinary", lambda lane, room: None), ("broken copies", lambda lane, room: (narrow, 1) if room >= narrow else None)):
        commanded.plan = watched(name, order)
        write(pack, ONE_WORD, 60, chat=chat)
    middle = {name: sorted(rounds)[len(rounds) // 2] for name, rounds in more.items()}
    assert len(more["broken copies"]) > 20 and commanded.opened[-1].told
    assert middle["broken copies"] < middle["ordinary"] + size / 2, (middle, size)


# ---------------------------------------------------------------------------------------------- the settings


class _Even:
    """A grammar that allows even words only."""

    stopped, completed, masked_steps, mask_time_s = False, False, 0, 0.0

    def __init__(self) -> None:
        self.written: list[int] = []

    def _mask(self, rows: mx.array) -> mx.array:
        return mx.where(mx.arange(rows.shape[-1]) % 2 == 0, rows, mx.array(-math.inf, rows.dtype))

    def mask_logits_row(self, logits, **_where):
        return self._mask(logits)

    def mask_window_logits(self, logits, *_where):
        return self._mask(logits)

    def validate_prefix(self, token_ids):
        return next((i for i, word in enumerate(token_ids) if word % 2), len(token_ids))

    def advance_many(self, tokens):
        assert not any(int(word) % 2 for word in tokens), "a word that was thrown away moved the grammar"
        self.written += [int(word) for word in tokens]

    def advance(self, token):
        self.advance_many([token])


def _some(rng: random.Random):
    """Copies of every size, half of them right to the end."""

    def plan(lane, room):
        fits = [rows for rows in lane.widths if rows <= room]
        return (rows := rng.choice(fits), rng.choice([rows, rng.randrange(rows)])) if fits else None

    return staticmethod(plan)


@TWO
def test_a_grammar_holds_inside_a_copied_round(pack, commanded):
    """The words are those the same grammar gives without copies; on the processor those of plain decoding, too."""
    known, grammar = [int(word) for word in write(pack, GREEDY, 120, constraint=_Even()).tokens], _Even()
    assert not any(word % 2 for word in known)
    if mx.default_device() == mx.cpu:
        plain = generation.generate_ar(pack, CHAT, max_tokens=120, sampler=GREEDY, seed=11, stop_token_ids=set(), constraint=_Even())
        assert [int(word) for word in plain.tokens] == known
    commanded.answer, commanded.plan = known, _some(random.Random(6))
    out = write(pack, GREEDY, 120, constraint=grammar)
    assert [int(word) for word in out.tokens] == known
    assert grammar.written == known[: len(grammar.written)] and len(grammar.written) > 100
    assert commanded.opened and commanded.opened[-1].told, "nothing was copied under a grammar"


SETTINGS = {
    "plain": GREEDY,
    "presence": SamplerConfig(temperature=0.0, presence_penalty=1.2),
    "frequency": SamplerConfig(temperature=0.0, frequency_penalty=0.7),
    "repetition": SamplerConfig(temperature=0.0, repetition_penalty=1.3),
    "bias": SamplerConfig(temperature=0.0, logit_bias=((17, 4.0), (90, -100.0))),
    "one word of top-k": ONE_WORD,
    "one word of top-p": SamplerConfig(temperature=0.7, top_p=1e-9, top_k=0),
    "one word of min-p": SamplerConfig(temperature=0.7, top_p=1.0, top_k=20, min_p=0.999999),
}


@ONE
def test_a_setting_holds_inside_a_copied_round(pack, commanded):
    """The words are those the same setting gives without copies. On the processor, where a check of any size rounds like a
    single row, those are the words of plain decoding, one a round."""

    def same(one, other) -> bool:
        """Word for word at temperature 0. Above it two words with one score are both allowed: then as good a reading."""
        if list(one.tokens) == list(other.tokens) or not sampler.temperature:
            return list(one.tokens) == list(other.tokens)
        return Reading(pack, one).as_near_as(Reading(pack, SimpleNamespace(tokens=other.tokens, final_state=None)))

    for setting, sampler in SETTINGS.items():
        plain = _known(pack, commanded, sampler, tokens=100)
        if mx.default_device() == mx.cpu:
            assert same(plain, generation.generate_ar(pack, CHAT, max_tokens=100, sampler=sampler, seed=11, stop_token_ids=set())), setting
        commanded.go_on, commanded.plan = None, _some(random.Random(8))
        out = write(pack, sampler, 100)
        assert commanded.opened[-1].told, f"nothing was copied under {setting}"
        assert same(out, plain), setting


@ONE
def test_the_same_seed_gives_the_same_answer_however_busy_the_mac_is(pack, monkeypatch):
    """With the real lane: the clock must not decide which rounds copy when an answer can be asked for again."""
    import time

    rng, real, late = random.Random(1), time.perf_counter, [0.0]
    chat, sampler = CHAT * 6, SamplerConfig(temperature=0.4, top_p=0.9, top_k=5)
    first = write(pack, sampler, 200, chat=chat)

    def busy() -> float:
        late[0] += rng.random() * 0.02
        return real() + late[0]

    monkeypatch.setattr(time, "perf_counter", busy)
    assert list(write(pack, sampler, 200, chat=chat).tokens) == list(first.tokens)


# ---------------------------------------------------------------------------------------------- without a model


class _SameRow:
    """The next word has the same odds at every place, whatever stood before."""

    ROW = [0.0, 1.6, 1.1, 0.4, -0.3, -1.0, -2.2, -3.0]

    def __init__(self) -> None:
        self.mtp = SimpleNamespace(_mtplx_lora_targets=[])

    def make_cache(self):
        return []

    make_mtp_cache = make_cache

    def _rows(self, tokens: list[int]) -> mx.array:
        return mx.broadcast_to(mx.array(self.ROW, mx.float32), (1, len(tokens), len(self.ROW)))

    def __call__(self, input_ids, *, cache=None, return_hidden=False, hidden_variant=None, emit_logits=True, logits_keep=None):
        tokens = input_ids.reshape(-1).tolist()
        hidden = mx.zeros((1, len(tokens), 2), mx.float32)
        rows = self._rows(tokens if logits_keep is None else tokens[-max(1, int(logits_keep)) :]) if emit_logits else None
        return (rows, hidden) if return_hidden else rows

    def mtp_forward(self, hidden_states, next_token_ids, *, return_hidden=False, **_more):
        length = int(next_token_ids.shape[1])
        rows = mx.zeros((1, length, len(self._rows([0])[0, 0])), mx.float32)
        return (rows, mx.zeros((1, length, 2), mx.float32)) if return_hidden else rows

    def mtp_update_cache(self, hidden_states, next_token_ids, **_more):
        return hidden_states


class _Round(_SameRow):
    """Goes round in a circle of words for ever."""

    def __init__(self, first: int, words: int) -> None:
        super().__init__()
        self.next = {word: word + 1 for word in range(1200)} | {first + words - 1: first}

    def _rows(self, tokens: list[int]) -> mx.array:
        rows = np.zeros((1, len(tokens), 1200), dtype=np.float32)
        rows[0, np.arange(len(tokens)), [self.next[token] % 1200 for token in tokens]] = 10.0
        return mx.array(rows)


def _without_a_model(model) -> MTPLXRuntime:
    return MTPLXRuntime(model, Words(), Path("tiny"), True, MTPContract())


def _expected(sampler: SamplerConfig) -> np.ndarray:
    row = np.exp(np.array(_SameRow.ROW) / sampler.temperature)
    row /= row.sum()
    order = np.argsort(-row)
    keep = np.zeros(len(row), bool)
    before = np.concatenate([[0.0], np.cumsum(row[order])[:-1]])
    keep[order[before < sampler.top_p]] = True
    if sampler.top_k:
        keep[order[sampler.top_k :]] = False
    row = np.where(keep, row, 0.0)
    row = np.where(row >= sampler.min_p * row.max(), row, 0.0)
    return row / row.sum()


def test_copied_words_have_the_odds_of_drawn_ones(commanded):
    """The lane offers the likeliest word again and again, the rarest, and word 0, which stands for nothing in some
    engines. The words that come out must not lean towards what was offered."""
    sampler = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    rt = _without_a_model(_SameRow())
    rng, counts, copied = random.Random(4), np.zeros(8), 0
    for seed in range(16):
        commanded.answer = [rng.choice([1, 1, 2, 0, 3, 7]) for _ in range(900)]
        commanded.plan = staticmethod(lambda lane, room: (rows := rng.choice([w for w in lane.widths if w <= room] or [0])) and (rows, rows) or None)
        out = write(rt, sampler, 260, chat=[1, 2, 3], seed=seed)
        counts += np.bincount(np.array(out.tokens), minlength=8)
        copied += sum(kept for _, kept in commanded.opened[-1].told)
    assert copied > 400, copied
    want, total = _expected(sampler), counts.sum()
    assert not counts[want == 0].any(), (counts, want)
    off = np.abs(counts / total - want) / np.sqrt(np.maximum(want * (1 - want), 1e-9) / total)
    assert off[want > 0].max() < 4.5, (np.round(counts / total, 4).tolist(), np.round(want, 4).tolist(), np.round(off, 1).tolist())


@pytest.mark.parametrize("native", [True, False], ids=["its own sampler", "another sampler"])
def test_mistral_nanos_own_check_has_the_same_odds(native):
    """Nano judges a round in one step of its own, for drafts of its head and for copied words alike. Thousands of draws:
    how many copied words stand, what replaces the first that does not, and what follows when all of them stand."""
    from mtplx import nemochonk_draft_program as program

    temperature, top_p, min_p, top_k = (1.0, 1.0, 0.005, 0) if native else (0.7, 0.9, 0.0, 12)
    sampler = SamplerConfig(temperature=temperature, top_p=top_p, min_p=min_p, top_k=top_k)
    vocab, rng = 96, np.random.default_rng(12)
    rows = (rng.normal(size=(4, vocab)) * 1.6).astype(np.float32)
    want = np.exp(rows / temperature - (rows / temperature).max(1, keepdims=True))
    want /= want.sum(1, keepdims=True)
    for row in want:
        order = np.argsort(-row)
        before = np.concatenate([[0.0], np.cumsum(row[order])[:-1]])
        gone = order[(before >= top_p) if top_p < 1 else np.zeros(vocab, bool)]
        row[gone] = 0
        row[row < min_p * row.max()] = 0
        if top_k:
            row[np.argsort(-row)[top_k:]] = 0
        row /= row.sum()
    copied = [int(np.argmax(rows[0])), int(np.argsort(-rows[1])[1]), 0]
    drafts = program.copied_drafts(5, copied, vocab)
    logits, times = mx.array(rows), 2_000
    ends, words = np.zeros(4), np.zeros((4, vocab))
    draws = rng.random((times, 4))
    for draw in draws:
        kept, instead, more, *_ = generation._nemochonk_mtp_on_device_accept(
            logits, copied, drafts.proposals, sampler, draw[:3].tolist(), float(draw[3]), need_bonus=True)
        ends[kept] += 1
        words[kept][int(more if kept == 3 else instead)] += 1
    stand = [want[i][word] for i, word in enumerate(copied)]
    odds = np.array([1 - stand[0], stand[0] * (1 - stand[1]), stand[0] * stand[1] * (1 - stand[2]), stand[0] * stand[1] * stand[2]])
    assert (np.abs(ends - times * odds) < 4.5 * np.sqrt(times * np.maximum(odds * (1 - odds), 1e-6)) + 1).all(), (ends, times * odds)
    for place, seen in enumerate(words):
        row = want[place].copy()
        if place < 3:
            row[copied[place]] = 0
        row /= row.sum()
        total = seen.sum()
        assert not seen[row == 0].any(), (place, "a word the sampler forbids")
        assert (np.abs(seen - total * row) < 5 * np.sqrt(np.maximum(total * row * (1 - row), 0.2)) + 1).all(), place


@pytest.mark.parametrize("words", [1, 40])
def test_a_loop_is_cut_where_it_is_cut_without_copies(commanded, monkeypatch, words):
    """An answer that goes round in a circle ends at the same place, however many words come a round, and what the client saw
    beyond that is at most one round more."""
    monkeypatch.setenv("MTPLX_REPETITION_STOP_MIN_TOKENS", "400")
    rt = _without_a_model(_Round(300, words))
    circle, word = [], 2
    while len(circle) < 2_000:
        circle.append(word)
        word = rt.model.next[word]
    ends = {}
    for name, plan in (("alone", lambda lane, room: None), ("copied", _widest)):
        commanded.answer, commanded.plan, shown = circle, staticmethod(plan), []
        out = write(rt, ONE_WORD, 1_500, chat=[5, 6, 1], repetition_stop=True, token_callback=shown.extend)
        assert out.finish_reason != "length" and shown[: len(out.tokens)] == list(out.tokens), name
        ends[name] = (list(out.tokens), len(shown) - len(out.tokens))
    assert commanded.opened[-1].told, "nothing was copied"
    (alone, seen), (copied, seen_too) = ends["alone"], ends["copied"]
    # Whole circles are cut off from the end, so what is left of one more may stay: less than one circle.
    assert copied[: len(alone)] == alone and len(copied) - len(alone) < max(words, 2), (len(alone), len(copied))
    assert seen_too <= seen + commanded.opened[-1].widths[-1], (seen, seen_too)
