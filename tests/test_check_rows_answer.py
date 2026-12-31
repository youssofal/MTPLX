# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Whole answers of a tiny 35B whose checks are sized by how sure the drafter is (``block_draft/check_rows.py``).

At temperature 0 every check has the same rows and only some of them count: the words are the ones written without a
drafter. With a temperature the checks have several sizes, and every word has the odds the model gives it at that place.
Those odds come from reading the finished text once; the model's likeliest words and the drafter's favourites have to
turn up as often as they say.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import test_block_draft_serve as tiny
from mtplx import generation
from mtplx.block_draft import FastBlockDrafterRuntime, TargetHead, generate_block_draft, serve_loop
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.check_rows import CheckRows
from mtplx.engine import runtime as engine
from mtplx.engine.site import Ticket
from mtplx.rehearsal import rehearsing

gpu = pytest.mark.skipif(
    not engine.available() or mx.default_device() != mx.gpu, reason="needs the native engine and a GPU"
)

ROWS = 8
PROMPT = [3, 1, 4, 1, 5, 2, 6, 5, 3, 5, 0, 7]
GREEDY = Sampler(temperature=0.0, top_p=1.0, top_k=0)


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A tiny 35B with eight words, so that a drafter without training is right now and then."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setattr(tiny, "VOCAB", 8)
    monkeypatch.setattr(tiny, "MASK", 7)
    prices = {True: {n: 1 + 0.03 * n for n in range(2, ROWS + 1)}, False: {2: 0.86, 4: 1.0, 8: 1.29}}
    monkeypatch.setattr(serve_loop, "_check_sizes", lambda rt, spec, *, greedy, always=False: prices[greedy])
    rt = tiny._build_widened_qwen4_runtime(tmp_path, seed=139, hc_count=4)
    drafter = tiny._make_drafter(
        "pairwise", seed=149, hidden_size=64, intermediate_size=128, num_heads=4, num_kv_heads=2, head_dim=16,
        num_target_layers=4, tap_layers=[0, 2], block_size=ROWS, window=12, is_causal=True, candidates=4, vocab_size=8,
    )
    return SimpleNamespace(rt=rt, drafter=FastBlockDrafterRuntime(drafter, TargetHead(rt.model)))


def _answer(chat, sampler, words, *, seed=0, **more):
    return generate_block_draft(
        chat.rt, PROMPT, drafter_rt=chat.drafter, sampler=sampler, max_tokens=words, seed=seed,
        stop_token_ids=frozenset(), verify_quiet=False, propose_quiet=False, **more,
    )


def _in_turn(monkeypatch, pattern):
    """Rounds that count the rows of ``pattern``, one after the other, whatever the drafter thinks."""

    turn = iter(np.resize(pattern, 100_000).tolist())
    monkeypatch.setattr(CheckRows, "choose", lambda self, best, own, *, room: next(turn))


@gpu
def test_at_temperature_zero_the_words_are_those_without_a_drafter(chat, monkeypatch):
    plain = tiny._greedy_ar_reference(chat.rt.model, PROMPT, 60)
    _in_turn(monkeypatch, [8, 2, 5, 3, 7, 4, 6, 2])
    out = _answer(chat, GREEDY, 60)
    assert out.tokens == plain
    assert set(out.extra["verify_width_counts"]) == {2, 3, 4, 5, 6, 7, 8}, out.extra["verify_width_counts"]
    # One recording serves them all, and no round leaves the engine for a change of rows.
    assert out.native_verify_rounds >= out.rounds - 6, (out.native_verify_rounds, out.rounds)


@gpu
def test_the_rule_itself_decides_and_changes_no_word(chat):
    plain = tiny._greedy_ar_reference(chat.rt.model, PROMPT, 60)
    first, second = _answer(chat, GREEDY, 60), _answer(chat, GREEDY, 60)
    assert first.tokens == second.tokens == plain
    # The same rounds the second time: the answer before it and the clock have no say.
    rows = first.extra["verify_width_counts"]
    assert second.extra["verify_width_counts"] == rows and len(rows) > 1, rows


def _odds_of(chat, words, sampler) -> np.ndarray:
    """The model's odds of every word at each written place, from one reading of the finished text."""

    logits = chat.rt.model(mx.array([[*PROMPT, *words]]), cache=chat.rt.model.make_cache())[0, len(PROMPT) - 1 : -1]
    z = np.asarray(logits.astype(mx.float32), dtype=np.float64) / sampler.temperature
    odds = np.exp(z - z.max(axis=1, keepdims=True))
    odds[odds < np.sort(odds, axis=1)[:, [-sampler.top_k]]] = 0.0  # (all of them at top-k 0)
    odds[odds < sampler.min_p] = 0.0  # the likeliest word has 1 here
    return odds / odds.sum(axis=1, keepdims=True)


def _far_off(chat, sampler, monkeypatch, words=700, seeds=(1, 2)) -> float:
    """How far the written words are from the model's odds, in standard deviations, at the worst of these counts: the
    model's likeliest, second, ... word was written; the drafter's favourite of a place was written, by place."""

    choose, draft, last = CheckRows.choose, FastBlockDrafterRuntime.propose_with_observe_chain, []
    rounds: list[tuple[int, list[int], np.ndarray]] = []

    def drafted(self, *args, **more):
        out = draft(self, *args, **more)
        last[:] = out[1][1:], np.asarray(out[2])[np.arange(len(out[1]) - 1), np.asarray(out[3]).argmax(axis=1)]
        return out

    def chosen(self, best, own, *, room):
        if last:  # with the place where the first drafted word would stand
            rounds.append((words - room, *last))
            last.clear()
        return choose(self, best, own, room=room)

    counts: dict[object, list[float]] = {}

    def count(what, happened, chance):
        seen = counts.setdefault(what, [0.0, 0.0])
        seen[0] += happened - chance
        seen[1] += chance * (1.0 - chance)

    for seed in seeds:
        rounds.clear()
        with monkeypatch.context() as patch:
            patch.setattr(FastBlockDrafterRuntime, "propose_with_observe_chain", drafted)
            patch.setattr(CheckRows, "choose", chosen)
            text = _answer(chat, sampler, words, seed=seed).tokens
        odds = _odds_of(chat, text, sampler)
        for at, word in enumerate(text):
            for rank, likely in enumerate(np.argsort(-odds[at])[: sampler.top_k or None]):
                count(("rank", rank), word == likely, odds[at, likely])
        assert len(rounds) > words // 20
        for first, block, favourites in rounds:
            for k, favourite in enumerate(favourites):
                if first + k >= len(text) or (k and text[first + k - 1] != block[k - 1]):
                    break  # this place never followed the words it was drafted behind
                count(("favourite", min(k, 2)), text[first + k] == favourite, odds[first + k, favourite])
    return max(abs(off) / np.sqrt(spread) for off, spread in counts.values() if spread > 5.0)


@gpu
@pytest.mark.parametrize(
    "sampler", [Sampler(0.7, 1.0, 4), Sampler(0.2, 1.0, 0), Sampler(1.5, 1.0, 0, min_p=0.3)], ids=["top-k", "cool", "min-p"]
)
def test_with_a_temperature_every_word_keeps_the_models_odds(chat, monkeypatch, sampler):
    assert _far_off(chat, sampler, monkeypatch, 700 if sampler.top_k else 350) < 4.0


@gpu
def test_every_size_after_every_other_keeps_the_odds(chat, monkeypatch):
    _in_turn(monkeypatch, [4, 2, 8, 2, 2, 4, 8, 8, 4, 4])
    assert _far_off(chat, Sampler(0.7, 1.0, 4), monkeypatch, 400) < 4.0


@gpu
def test_beside_copied_words_too(chat, monkeypatch):
    """The copy lane is asked first in every round. Where it has nothing, also behind a copy that broke, the drafter
    writes and its words are sized as ever: all of them have the model's odds."""

    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    monkeypatch.setattr(generation, "_default_lossless_block_drafter_family", lambda rt: True)
    chat.rt.tokenizer, chat.rt.model.args.eos_token_id = SimpleNamespace(), 8
    words = chat.rt.model.model.embed_tokens
    words.weight = words.weight * 6  # the last word decides more of the next one, so passages come back
    mx.eval(words.weight)
    sampler = Sampler(0.4, 1.0, 4)
    out = _answer(chat, sampler, 400)
    copied, sizes = out.extra["prompt_copy"]["context_copy_rounds"], out.extra["verify_width_counts"]
    assert copied > 5 and out.rounds - copied > 20 and len(sizes) == 3, (copied, out.rounds, sizes)
    assert _far_off(chat, sampler, monkeypatch, 400) < 4.0


@gpu
def test_a_rule_that_looks_at_the_word_is_caught(chat, monkeypatch):
    """Leaving the second word out when it was drawn against the odds bends them: the measure above has to see it."""

    monkeypatch.setattr(CheckRows, "choose", lambda self, best, own, *, room: 4 if own[1] == best[1] else 2)
    assert _far_off(chat, Sampler(temperature=1.5, top_p=1.0, top_k=4), monkeypatch) > 6.0


@gpu
def test_an_answer_takes_only_checks_the_engine_has_recorded(tmp_path, monkeypatch):
    """Every size after every other is a check of its own, and recording one takes a few slow rounds. An answer on memory
    no trial run has been in records those of whole drafts, four rows and eight, and the next one runs in the engine.
    Behind the trial run it has all sizes, and no round leaves the engine."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv(serve_loop._FUSED_ROUND_ENV, "0")  # draft and check apart, as with the n-gram table on the SSD
    monkeypatch.setattr(serve_loop, "_check_sizes", lambda rt, spec, *, greedy, always=False: {2: 0.86, 4: 1.0, 8: 1.29})
    rt = tiny._build_packed_qwen4_runtime(tmp_path)
    drafter = tiny._make_drafter(
        "pairwise", seed=509, dtype=mx.bfloat16, hidden_size=128, intermediate_size=256, num_heads=4, num_kv_heads=2,
        head_dim=32, num_target_layers=4, tap_layers=[0, 2], block_size=ROWS, window=12, is_causal=True, candidates=4,
    )
    turn = itertools.count()

    def next_open(self, best, own, *, room):  # one after the other, whatever the drafter thinks
        fits = [n for n in self.open if n <= len(best) + 1]
        return fits[next(turn) % len(fits)]

    monkeypatch.setattr(CheckRows, "choose", next_open)
    monkeypatch.setattr("mtplx.block_draft.check_rows.MANY", 0.0)  # whole drafts, though hardly a word of this drafter stands
    chat, warm = SimpleNamespace(rt=rt, drafter=FastBlockDrafterRuntime(drafter, TargetHead(rt.model))), Sampler(0.7, 1.0, 4)
    outside = lambda out: out.rounds - out.native_verify_rounds
    first = _answer(chat, warm, 150, seed_explicit=False)
    assert set(first.extra["verify_width_counts"]) == {4, 8} and outside(first) <= 20, (first.extra["verify_width_counts"], outside(first))
    second = _answer(chat, warm, 150, seed_explicit=False)
    assert set(second.extra["verify_width_counts"]) == {4, 8} and outside(second) <= 4, (second.extra["verify_width_counts"], outside(second))
    with rehearsing() as trial:
        walk = trial.start((8, 4, 2))
        _answer(chat, warm, 150, walk=walk)  # as many words as the answers, so the same memory
    assert walk.proved, (walk.left, walk.unproved)
    again = _answer(chat, warm, 150, seed_explicit=False)
    assert {2, 4} <= set(again.extra["verify_width_counts"]) and outside(again) == 0, (again.extra["verify_width_counts"], outside(again))
    # And one the engine turns down each time, for whatever reason, is given up.
    monkeypatch.setattr("mtplx.block_draft.check_rows.PATIENCE", 2)
    begin = serve_loop._begin_site_with_overlap
    monkeypatch.setattr(serve_loop, "_begin_site_with_overlap", lambda site, key, inputs, **how: (
        Ticket(site, None, "fallback", "turned down") if key[-3] == 2 else begin(site, key, inputs, **how)))
    last = _answer(chat, warm, 150, seed_explicit=False)
    assert last.extra["verify_width_counts"][2] == outside(last) == 2, (last.extra["verify_width_counts"], outside(last))
