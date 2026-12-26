# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Penalties and biases in a group: compiled like any other round, and the words of the same stream alone."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.batching import penalties
from mtplx.fast_sampling import apply_penalties_batched_gpu
from mtplx.sampling import SamplerConfig, apply_penalties, distribution_from_logits, softmax
from mtplx.server import openai as server
from tests.test_plain_beside_drafters import _Group

T1 = dict(temperature=1.0, top_p=0.95, top_k=20)
PRESENCE = SamplerConfig(**T1, presence_penalty=0.5)
ALL = dict(presence_penalty=0.7, frequency_penalty=0.3, repetition_penalty=1.3, logit_bias=((3, 2.5), (7, -4.0), (900, 5.0)))
V = 64


@pytest.fixture(autouse=True)
def _cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


def _stream(sampler, prompt, written):
    """(state, slot) of a stream that has read ``prompt`` and handed ``written`` to the model."""
    return (
        SimpleNamespace(extra={"committed_tokens": [*prompt, *written]}),
        SimpleNamespace(prompt_ids=tuple(prompt), metadata={"sampler": sampler}),
    )


def _same_in_32_bits(got, want) -> None:
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=0, atol=1e-5)  # one step of a score near 100


def _law(row, sampler, prompt, written):
    """The reference: one row, on the processor, the way one stream's own lane applies it."""
    row = np.asarray(row.astype(mx.float32), dtype=np.float64).copy()
    for token, bias in sampler.logit_bias:
        if token < row.size:
            row[token] += bias
    if sampler.repetition_penalty != 1.0:
        seen = sorted({*prompt, *written})
        row[seen] = np.where(row[seen] > 0, row[seen] / sampler.repetition_penalty, row[seen] * sampler.repetition_penalty)
    counts = {t: written.count(t) for t in written}
    return apply_penalties(row, counts, sampler.presence_penalty, sampler.frequency_penalty)


@pytest.mark.parametrize("sampler", [
    PRESENCE,
    SamplerConfig(**T1, frequency_penalty=0.3),
    SamplerConfig(**T1, frequency_penalty=-0.1, presence_penalty=-0.01),
    SamplerConfig(**T1, repetition_penalty=1.1),
    SamplerConfig(**T1, logit_bias=((0, -100.0), (5, 1.25))),
    SamplerConfig(**T1, **ALL),
], ids=["presence", "frequency", "negative", "repetition", "bias", "all"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_every_row_is_the_samplers_law_after_the_drafts_before_it(sampler, dtype) -> None:
    rng = np.random.default_rng(7)
    prompt, written = [4, 9, 9, 2], [5, 5, 0, 11, 9]
    drafts = [5, 0, 30, 30]  # read again, token zero, new, and new twice
    states, slots = zip(_stream(sampler, prompt, written), _stream(SamplerConfig(**T1), prompt, written))
    logits = mx.array(rng.normal(0, 6, (2, 4, V)).astype(np.float32)).astype(dtype)
    ids = mx.array([drafts, drafts], dtype=mx.int32)
    got = penalties.penalise(logits, ids, mx.array(penalties.tables(states, slots, V)))
    assert got.dtype == mx.float32
    for j in range(4):
        said = written + drafts[:j + 1]
        want = _law(logits[0, j], sampler, prompt, said)
        _same_in_32_bits(got[0, j], want)
        shared = apply_penalties_batched_gpu(
            logits[0, j], sampler, seen_token_ids=[prompt + said],
            completion_token_counts={t: said.count(t) for t in said})
        _same_in_32_bits(got[0, j], shared)
    # The stream beside it has no penalty: not a bit of its scores moves.
    assert mx.array_equal(got[1], logits[1].astype(mx.float32))


def test_a_small_penalty_is_not_lost_in_16_bits() -> None:
    sampler = SamplerConfig(temperature=0.0, presence_penalty=0.01)
    states, slots = zip(_stream(sampler, [1], [4]))
    logits = mx.zeros((1, 1, V), mx.bfloat16)
    logits[0, 0, 4] = logits[0, 0, 9] = 24.0  # a tie the penalty decides, below one 16-bit step
    got = penalties.penalise(logits, mx.array([[2]]), mx.array(penalties.tables(states, slots, V)))
    assert int(mx.argmax(logits[0, 0])) == 4 and int(mx.argmax(got[0, 0])) == 9


def test_a_table_grows_and_keeps_what_it_knows(monkeypatch) -> None:
    monkeypatch.setattr(penalties, "ROOM", 4)
    sampler = SamplerConfig(**T1, **ALL)
    prompt, written = list(range(20, 29)), []
    state, slot = _stream(sampler, prompt, written)
    rng = np.random.default_rng(3)
    widths = set()
    for _ in range(40):
        logits = mx.array(rng.normal(0, 6, (1, 1, V)).astype(np.float32))
        table = penalties.tables((state,), (slot,), V)
        widths.add(table.shape[2])
        pending = int(rng.integers(0, V))
        got = penalties.penalise(logits, mx.array([[pending]]), mx.array(table))
        written.append(pending)
        _same_in_32_bits(got[0, 0], _law(logits[0, 0], sampler, prompt, written))
        state.extra["committed_tokens"].append(pending)
    assert widths == {17, 65}


def test_a_round_reads_back_what_was_laid_beside_its_draws() -> None:
    """Every part of one row of numbers: coins, laws and, only in a group that has penalties, the tables."""
    samplers = SamplerConfig(temperature=0.7, top_p=0.9, top_k=50, min_p=0.05), None, SamplerConfig(**T1, **ALL)
    states, slots = zip(*(_stream(sampler, [1, 1, 5], [4, 4]) for sampler in samplers))
    draws = mx.random.uniform(shape=(4, 3, 3), key=mx.random.key(1))  # the last lane is nobody's
    pending = mx.array([9, 9, 4, 0])  # what each stream said last, which no table knows yet
    for n, shaped in ((2, False), (3, True)):
        numbers = penalties.beside(draws, penalties.laws(samplers[:n]), states[:n], slots[:n], V)
        mine = penalties.apart(numbers, 4, 2)
        assert mx.array_equal(mine.draft, draws[:, 0, :2].T) and mx.array_equal(mine.accept, draws[:, 1, :2])
        assert mx.array_equal(mine.final, draws[:, 2])
        law, draft_law = np.asarray(mine.law), np.asarray(mine.draft_law)
        np.testing.assert_allclose(law[0], [1 / 0.7, 0.9, -np.log(0.05), 50, 0, 0, 1, 0], rtol=1e-6)
        np.testing.assert_allclose(draft_law[0], law[0])
        assert law[1].tolist()[:4] == [1, 1, np.inf, 1] and law[3].tolist() == law[0].tolist()
        assert (mine.shapes(V, pending) is not None) is shaped
    assert law[2].tolist()[4:] == pytest.approx([0.7, 0.3, 1.3, 1]) and draft_law[2].tolist()[4:] == [0, 0, 1, 0]
    alone = penalties.sampler_law.Shape(samplers[2], [1, 1, 5], V).told([4, 4, 4])
    assert mx.array_equal(mine.shapes(V, pending)[2:3], alone)
    # A sampler that keeps every word still names at most ``SUPPORT`` behind a draft.
    assert penalties.laws([SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)])[:, 0, 3].tolist() == [0, penalties.SUPPORT]


def test_a_checked_draft_follows_the_penalised_law() -> None:
    """Two hundred thousand rounds checked by hand against the exact law of writing word by word."""
    n, vocab, rng = 200_000, 12, np.random.default_rng(11)
    sampler = SamplerConfig(temperature=1.0, top_p=1.0, top_k=8, presence_penalty=1.5, frequency_penalty=0.4,
                            repetition_penalty=1.2)
    prompt, written, pending = [1, 2], [3], 4
    target, draft = rng.normal(0, 1.5, (3, vocab)), rng.normal(0, 1.5, (2, vocab))
    many = lambda a: mx.broadcast_to(mx.array(a.astype(np.float32)), (n, *a.shape))
    samplers = (sampler,) * n
    u = mx.array(rng.random((n, 3, 3), dtype=np.float32))
    ids, dists = [mx.full((n,), pending, mx.int32)], []
    for i in range(2):  # the proposals know nothing of the penalties
        token, _, dist = server._gpu_batched_sample_tokens(many(draft[i:i + 1])[:, 0], samplers, u[:, 0, i], return_dists=True)
        ids.append(token)
        dists.append(dist)
    ids = mx.stack(ids, axis=1)
    state, slot = _stream(sampler, prompt, written)
    table = mx.broadcast_to(mx.array(penalties.tables((state,), (slot,), vocab)), (n, 3, 1 + penalties.ROOM))[:, :, :32]
    kept, last = server._gpu_batched_speculative_verify(
        penalties.penalise(many(target), ids, table), ids[:, 1:], dists, samplers, u[:, 1, :2], u[:, 2])
    ids, kept, last = np.asarray(ids), np.asarray(kept), np.asarray(last)

    def exact(j, said):
        p = softmax(_law(mx.array(target[j].astype(np.float32)), sampler, prompt, said))
        p[np.argsort(-p, kind="stable")[8:]] = 0
        return p / p.sum()

    first = np.where(kept > 0, ids[:, 1], last)
    assert 0.2 < (kept > 0).mean() < 0.95
    p = exact(0, written + [pending])
    assert np.abs(np.bincount(first, minlength=vocab) / n - p).max() < 5 * np.sqrt(0.25 / n)
    for one in np.argsort(-np.bincount(ids[kept > 0, 1], minlength=vocab))[:4]:
        rows = (kept > 0) & (ids[:, 1] == one)
        second = np.where(kept[rows] > 1, ids[rows, 2], last[rows])
        want = exact(1, written + [pending, int(one)])
        assert np.abs(np.bincount(second, minlength=vocab) / rows.sum() - want).max() < 5 * np.sqrt(0.25 / rows.sum())


SAMPLERS = {
    "presence, greedy": SamplerConfig(temperature=0.0, presence_penalty=0.5),
    "presence": PRESENCE,
    "all": SamplerConfig(**T1, **ALL),
    "all, greedy": SamplerConfig(temperature=0.0, **ALL),
    "bias and min_p": SamplerConfig(**T1, min_p=0.02, logit_bias=((8, 3.0),)),
}


def _word_by_word(group: _Group, sid: int, words: int) -> list[int]:
    """The reference: the model alone, one token at a time, the law and the draw on the processor's own terms."""
    slot = group.streams[sid][1]
    sampler, prompt = slot.metadata["sampler"], list(slot.prompt_ids)
    lm, cache = group.lm, group.lm.make_cache()
    lm(mx.array([prompt]), cache=cache)
    token, said = int(group.streams[sid][0].extra["pending_token"]), []
    written = [token]
    for i in range(words):
        logits = lm(mx.array([[token]]), cache=cache)[0, 0]
        odds = distribution_from_logits(_law(logits, sampler, prompt, written), SamplerConfig(
            temperature=sampler.temperature, top_p=sampler.top_p, top_k=sampler.top_k, min_p=sampler.min_p))
        run = np.cumsum(odds)
        token = int(np.searchsorted(run, server._counter_rng_uniform(int(slot.rng.seed), 1 + i, 2) * run[-1], side="right"))
        written.append(token)
        said.append(token)
    return said


@pytest.mark.parametrize("name", SAMPLERS)
@pytest.mark.parametrize("plain", [True, False], ids=["plain", "drafting"])
def test_the_words_in_a_group_are_those_of_the_stream_alone(name, plain) -> None:
    sampler, rounds = SAMPLERS[name], 8
    group, alone = _Group(), _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    for one in (group, alone):
        one.join(4, plain=plain, sampler=sampler)
        one.streams[4][0].extra["stop_token_ids"] = set()
        # At a temperature a drafted word also depends on how many drafts its round had.
        one.driver._choose_mtp_depth_locked = lambda states, slots, most: most
    want = _word_by_word(alone, 4, 40)
    group.rounds(rounds)
    alone.rounds(rounds)

    assert group.python_passes == 0 and not group.driver.decline_counters
    assert group.said[4] == alone.said[4] and len(group.said[4]) >= rounds
    if plain or sampler.temperature == 0:
        assert group.said[4] == want[:len(group.said[4])]
    # The others say what they say without it.
    apart = _Group()
    for sid in (1, 2, 3):
        apart.join(sid)
    apart.driver._choose_mtp_depth_locked = lambda states, slots, most: most
    apart.rounds(rounds)
    assert {sid: group.said[sid] for sid in (1, 2, 3)} == apart.said
    if not plain:  # one round for all four, not two
        assert group.driver._beside[2] == () and group.driver.mtp_batched_steps == rounds
        assert "ar_rounds" not in group.receipt(4)


@pytest.mark.parametrize("streams", [2, 4, 8, 9])
def test_every_stream_of_a_group_can_have_penalties(streams) -> None:
    group = _Group()
    for sid in range(1, streams + 1):
        group.join(sid, sampler=SamplerConfig(**T1, presence_penalty=0.1 * sid, frequency_penalty=0.05))
    group.rounds(4)
    assert group.python_passes == 0 and not group.driver.decline_counters
    assert group.driver.mtp_batched_steps == (4 if streams <= 8 else 0)
    for sid in (1, streams):
        alone = _Group()
        alone.join(sid, plain=streams > 8, sampler=group.streams[sid][1].metadata["sampler"])
        want = _word_by_word(alone, sid, 40)
        if streams > 8:
            assert group.said[sid] == want[:len(group.said[sid])]


def test_an_agent_alone_with_a_bias_or_min_p_takes_the_shared_rounds() -> None:
    """Where the model's own heads draft, its own lane writes plainly, every word stepped by Python. The shared
    rounds draft, for one agent too. The block drafter's rounds apply every setting: there it keeps its lane."""
    adapter = SimpleNamespace(max_lanes=4, scheduler=None)
    state = SimpleNamespace(_http_active_generation_requests=1)
    for controls, joins in ({"min_p": 0.05}, True), ({"repetition_penalty": 1.1}, True), ({}, False), (None, False):
        gate = server._Qwen4ConcurrencyGate()
        assert gate.enter_if_concurrent(state, adapter, {"client_controls": controls}) is joins
        assert gate.active_v3 == int(joins) and gate.waiting == 0
        block_drafter = SimpleNamespace(_http_active_generation_requests=1, block_drafter_active=True)
        assert not server._Qwen4ConcurrencyGate().enter_if_concurrent(block_drafter, adapter, {"client_controls": controls})
    # What only the lane of one agent can do still goes there, and one lane means one lane.
    for only in ({"background_request": True}, {"thinking_guard": object()}):
        assert not server._Qwen4ConcurrencyGate().enter_if_concurrent(state, adapter, {"client_controls": {"min_p": 0.05}, **only})
    # A grammar joins agents that are writing. Alone it keeps its own lane, which can draft with it.
    gate = server._Qwen4ConcurrencyGate()
    assert not gate.enter_if_concurrent(state, adapter, {"constraint_spec": object()})
    gate.active_v3 = 1
    assert gate.enter_if_concurrent(state, adapter, {"constraint_spec": object()})
    alone = SimpleNamespace(max_lanes=1, scheduler=None)
    assert not server._Qwen4ConcurrencyGate().enter_if_concurrent(state, alone, {"client_controls": {"min_p": 0.05}})


@pytest.mark.parametrize("bias", [13.0, 14.0])
def test_a_copied_run_stops_at_the_word_the_penalty_stops_it(bias) -> None:
    """The prompt ends in one word said again and again, so whole rounds are copied from it. The frequency
    penalty makes another word the best one in the middle of such a round."""
    from tests.test_v321_w2a3_native_ar_64lane import _make_slot_and_state

    group, prompt = _Group(), (*range(5, 17), *[7] * 24)
    group.runner.copy_limit = 128
    lm, driver, ids = group.lm, group.driver, mx.array([prompt])
    trunk, head = lm.make_cache(), lm.make_mtp_cache()
    lm(ids, cache=trunk)
    wide = lm.model._last_widened
    lm.mtp.fuse_and_run_history(wide[:, :-1], lm.model.embed_tokens(ids[:, 1:]), head)
    driver._slot_single_caches[1], driver._slot_single_mtp_caches[1] = trunk, head
    driver._set_slot_mtp_position_base(1, head, 0)
    state, slot = _make_slot_and_state(
        1, prompt_ids=prompt, pending_token=7, tokens_generated=1, pending_widened=mx.contiguous(wide[:, -1:]),
        sampler=SamplerConfig(temperature=0.0, logit_bias=((7, bias),), frequency_penalty=0.9))
    state.extra.update(committed_tokens=list(prompt), stop_token_ids=set())
    driver._live_slots[1], group.streams[1], group.said[1] = slot, (state, slot), []
    want = _word_by_word(group, 1, 20)
    group.rounds(12)
    said, receipt = group.said[1], group.receipt(1)
    assert said == want[:len(said)] and said.count(7) in range(13, 15) and said[-1] != 7
    assert receipt["copy_rounds"] == 2 and 3 <= receipt["copy_accepted"] < receipt["copy_drafted"]
    assert group.python_passes == 0


class _Pairs:
    """A grammar that allows two words at a time and has nothing left to say after ``words`` of them."""

    def __init__(self, words: int) -> None:
        self.words, self.said = words, []

    def legal(self) -> tuple[int, int]:
        return 10 + len(self.said) % 7, 40 + len(self.said) % 7

    def allowed(self, vocab: int) -> np.ndarray:
        bits = np.zeros((vocab + 31) // 32, np.uint32)
        for token in self.legal():
            bits[token >> 5] |= np.uint32(1 << (token & 31))
        return bits

    def advance_many(self, tokens) -> None:
        for token in tokens:
            assert token in self.legal()
            self.said.append(token)

    stopped = completed = property(lambda self: len(self.said) >= self.words)


def _with_grammar(others: int, *, engine: bool = True) -> tuple[_Group, _Pairs]:
    group = _Group()
    for sid in range(1, others + 1):
        group.join(sid)
    group.join(4, plain=True, sampler=PRESENCE)
    state, slot = group.streams[4]
    slot.has_grammar, state.extra["grammar"] = True, _Pairs(6)
    if not engine:
        group.runner.disabled = "engine_unavailable"
    group.rounds(5)
    assert not state.extra["grammar"].stopped and "constraint_completed" not in slot.metadata
    ids = tuple(group.streams)
    slots = tuple(group.streams[i][1] for i in ids)
    last = group.driver.batched_decode_fn(tuple(group.streams[i][0] for i in ids), SimpleNamespace(slots=slots), ())[-1]
    assert last.finished and last.stop_reason.name == "EOS" and slot.metadata["constraint_completed"] is True
    return group, state.extra["grammar"]


def test_a_stream_with_a_grammar_writes_compiled_beside_drafting_ones() -> None:
    group, grammar = _with_grammar(3)
    assert group.python_passes == 0 and not group.driver.decline_counters
    assert group.driver._beside[2] == (4,) and group.driver.mtp_batched_steps == 6
    # Alone, and through the uncompiled reference, it says the same.
    assert grammar.said == _with_grammar(0)[1].said == _with_grammar(0, engine=False)[1].said
    apart = _Group()
    for sid in (1, 2, 3):
        apart.join(sid)
    apart.rounds(5)
    assert {sid: group.said[sid] for sid in (1, 2, 3)} == apart.said


def test_the_masks_of_a_real_grammar_are_the_ones_its_own_lane_uses(monkeypatch) -> None:
    llguidance = pytest.importorskip("llguidance")
    from mtplx import constrained

    tokenizer = llguidance.LLTokenizer("byte")
    vocab = tokenizer.vocab_size
    monkeypatch.setattr(constrained, "_cached_ll_tokenizer", lambda *_: tokenizer)
    grammar = constrained.GrammarConstraint(llguidance.LLMatcher.grammar_from_regex("[ab]+c"), None)
    row = mx.arange(vocab, dtype=mx.float32)
    for token in b"abbac":
        bits = constrained.allowed_next([None, grammar], vocab)
        assert (bits[0] == 0xFFFFFFFF).all()
        legal = np.unpackbits(bits[1].view(np.uint8), bitorder="little")[:vocab].astype(bool)
        assert legal.any() and not legal.all()
        assert (np.isfinite(np.asarray(grammar.mask_logits_row(row))) == legal).all()
        grammar.advance(token)
    assert grammar.completed
    assert constrained.allowed_next([None, None], vocab) is None


def _served(**request) -> dict:
    """One request through the server's own dispatch, alone, on a tiny model."""
    from tests.test_qwen4_concurrency_v3 import _make_fake_qwen4_state, _tiny_qwen4_model

    state = _make_fake_qwen4_state(_tiny_qwen4_model(with_mtp=True, with_ple=False, seed=409), max_lanes=4)
    if "constraint_spec" in request:
        state.v3_scheduler_dispatch_enabled = True  # as if others were writing
    out = server._run_generation_dispatched(
        state, [10, 20, 30, 40, 50, 60], batch_key="test", response_id="test", max_tokens=16, temperature=0.0,
        top_p=1.0, top_k=0, seed=42, generation_mode="mtp", depth=3, stop_token_ids=set(), **request)
    driver = state.v3_scheduler.scheduler.hooks.qwen4_driver
    assert out["stats"]["scheduler_lane"] == "v3_continuous_batch" and driver.live_decoding_count == 0
    return dict(out, driver=driver)


def test_a_lone_request_with_a_bias_is_served_by_the_shared_rounds_and_obeyed() -> None:
    free = _served(client_controls={"min_p": 0.001})
    assert free["driver"].mtp_batched_steps > 0 and len(free["tokens"]) == 16
    said = max(set(free["tokens"]), key=free["tokens"].count)
    banned = _served(client_controls={"logit_bias": ((said, -100.0),)})
    assert said not in banned["tokens"] and len(banned["tokens"]) == 16
    fresh = _served(client_controls={"repetition_penalty": 50.0})["tokens"]
    assert len(set(fresh)) == 16 and not set(fresh) & {10, 20, 30, 40, 50, 60}


@pytest.mark.parametrize("words", [1, 6, 16])  # the first word is all of it; the last word it may write ends it
def test_a_request_with_a_grammar_is_served_whole(words) -> None:
    grammar = _Pairs(words)
    out = _served(constraint_spec=SimpleNamespace(source_type="test", build=lambda tokenizer, prompt_ids: grammar))
    assert out["tokens"] == grammar.said and len(grammar.said) == words
    assert out["finish_reason"] == "stop" and out["stats"]["constraint_completed"] is True
    assert out["driver"].mtp_batched_steps == 0
