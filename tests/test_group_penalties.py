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
from mtplx.sampling import SamplerConfig, apply_penalties, softmax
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


def test_a_group_without_penalties_pays_nothing() -> None:
    states, slots = zip(_stream(None, [1], []), _stream(SamplerConfig(**T1, min_p=0.05), [1], []))
    draws = mx.zeros((2, 3, 4))
    assert penalties.beside(draws, states, slots, V) is draws


def test_a_checked_draft_follows_the_penalised_law() -> None:
    """Two hundred thousand checked rounds against the exact law of writing word by word."""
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
        row = mx.array(_law(logits, sampler, prompt, written).astype(np.float32))[None]
        u = mx.array([server._counter_rng_uniform(int(slot.rng.seed), 1 + i, 2)])
        token = int(server._gpu_batched_sample_tokens(row, (sampler,), u)[0][0])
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
    """Its own lane writes plainly, every word stepped by Python. The shared rounds draft, for one agent too."""
    adapter = SimpleNamespace(max_lanes=4, scheduler=None)
    state = SimpleNamespace(_http_active_generation_requests=1)
    for controls, joins in ({"min_p": 0.05}, True), ({"repetition_penalty": 1.1}, True), ({}, False), (None, False):
        gate = server._Qwen4ConcurrencyGate()
        assert gate.enter_if_concurrent(state, adapter, {"client_controls": controls}) is joins
        assert gate.active_v3 == int(joins) and gate.waiting == 0
    # What only the lane of one agent can do still goes there, and one lane means one lane.
    for only in ({"constraint_spec": object()}, {"background_request": True}, {"thinking_guard": object()}):
        assert not server._Qwen4ConcurrencyGate().enter_if_concurrent(state, adapter, {"client_controls": {"min_p": 0.05}, **only})
    alone = SimpleNamespace(max_lanes=1, scheduler=None)
    assert not server._Qwen4ConcurrencyGate().enter_if_concurrent(state, alone, {"client_controls": {"min_p": 0.05}})
