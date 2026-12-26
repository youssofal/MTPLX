# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied text in the 35B's single chat: the same words with and without it, and every figure where the app looks."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import generation
from mtplx.block_draft import FastBlockDrafterRuntime, TargetHead, generate_block_draft, serve_loop
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.depth import context_bucket, get_shared_depth_stats
from mtplx.engine import runtime as engine
from mtplx.rehearsal import rehearsing
from test_block_draft_serve import VOCAB, _build_packed_qwen4_runtime, _build_widened_qwen4_runtime, _make_drafter

pytestmark = pytest.mark.skipif(not engine.available(), reason="needs the native engine and a GPU")

GREEDY = Sampler(temperature=0.0, top_p=1.0, top_k=0)
PASSAGE = [11, 45, 7, 23, 88, 5, 61, 17, 39, 72, 14, 90, 3, 56, 28, 81]


@pytest.fixture
def runtimes(tmp_path, monkeypatch):
    """A tiny 35B: random weights, any word may be copied."""
    monkeypatch.setattr(generation, "_default_lossless_block_drafter_family", lambda rt: True)
    rt = _build_widened_qwen4_runtime(tmp_path, seed=139, hc_count=4)
    rt.tokenizer = SimpleNamespace()
    rt.model.args.eos_token_id = VOCAB
    drafter = _make_drafter(
        "pairwise", seed=149, hidden_size=64, intermediate_size=128, num_heads=4, num_kv_heads=2, head_dim=16,
        num_target_layers=4, tap_layers=[0, 2], block_size=8, window=12, is_causal=True, candidates=4,
    )
    return rt, FastBlockDrafterRuntime(drafter, TargetHead(rt.model))


@pytest.fixture
def repeating(runtimes):
    """The same model, its next word decided more by the last one: it comes back to what it wrote, and not always to all of it."""
    words = runtimes[0].model.model.embed_tokens
    words.weight = words.weight * 3
    mx.eval(words.weight)
    return runtimes


def _answer(rt, drafter_rt, sampler, words=160, seed=0, **more):
    return generate_block_draft(
        rt, [*PASSAGE, *PASSAGE, 9, *PASSAGE[:12]], drafter_rt=drafter_rt, sampler=sampler, max_tokens=words, seed=seed,
        stop_token_ids=frozenset(), verify_quiet=False, propose_quiet=False, **more,
    )


def test_at_temperature_zero_copying_changes_no_word(repeating, monkeypatch):
    rt, drafter_rt = repeating
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    plain = _answer(rt, drafter_rt, GREEDY)
    assert plain.extra["prompt_copy"] == {"context_copy_disabled_reason": "disabled"}
    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    copied = _answer(rt, drafter_rt, GREEDY)
    seen = copied.extra["prompt_copy"]
    assert copied.tokens == plain.tokens
    assert seen["context_copy_rounds"] > 3 and seen["context_copy_accepted_tokens"] > 20, seen
    assert seen["context_copy_accepted_tokens"] < seen["context_copy_drafted_tokens"], "no copy ever broke"
    assert sum(seen["context_copy_verify_rows"].values()) == seen["context_copy_rounds"]
    # The rows of the ordinary rounds: with other rows a close call may fall the other way on a real model.
    assert set(seen["context_copy_verify_rows"]) == {"8"} == set(map(str, copied.extra["verify_width_counts"]))
    assert copied.rounds < plain.rounds


def test_at_temperature_zero_no_clock_decides(repeating, monkeypatch):
    """The same words in the same rounds, however busy the Mac is and whatever the answer before has cost."""
    import random
    import time

    rt, drafter_rt = repeating
    first = _answer(rt, drafter_rt, GREEDY)
    rt._mtplx_copy_costs = {"class_a_greedy": {0: 10.0, 4: 1.0, 8: 500.0}}
    after_a_slow_answer = _answer(rt, drafter_rt, GREEDY)
    rng, real, late = random.Random(3), time.perf_counter, [0.0]

    def busy():
        late[0] += rng.random() * 0.02
        return real() + late[0]

    monkeypatch.setattr(time, "perf_counter", busy)
    on_a_busy_mac = _answer(rt, drafter_rt, GREEDY)
    for other in (after_a_slow_answer, on_a_busy_mac):
        assert (other.tokens, other.rounds) == (first.tokens, first.rounds)
        assert other.extra["prompt_copy"]["context_copy_rounds"] == first.extra["prompt_copy"]["context_copy_rounds"]


def test_a_chosen_seed_gives_the_same_answer_again(repeating):
    """Whatever the clock said in between and whatever other answers taught the lane about 4 and 8 rows."""
    rt, drafter_rt = repeating
    sampler = Sampler(temperature=0.7, top_p=0.95, top_k=4)
    first = _answer(rt, drafter_rt, sampler, seed=7, seed_explicit=True)
    _answer(rt, drafter_rt, sampler, seed=8, seed_explicit=False)
    learned = get_shared_depth_stats(rt, mode_tag="lossless", block_size=8, greedy=False)
    assert learned.total_observations > 0
    for dear, cheap in ((8, 4), (4, 8)):
        for _ in range(60):
            learned.costs.record(context_bucket(200), dear, 400.0, after_reject=False, now_ms=0.0)
            learned.costs.record(context_bucket(200), cheap, 1.0, after_reject=False, now_ms=0.0)
        again = _answer(rt, drafter_rt, sampler, seed=7, seed_explicit=True)
        assert again.tokens == first.tokens and again.rounds == first.rounds
        assert again.extra["prompt_copy"]["context_copy_probes"] == first.extra["prompt_copy"]["context_copy_probes"]


def test_an_answer_may_end_inside_a_copied_stretch(repeating):
    rt, drafter_rt = repeating
    whole = _answer(rt, drafter_rt, GREEDY)
    for words in range(90, 107):
        assert _answer(rt, drafter_rt, GREEDY, words=words).tokens == whole.tokens[:words]


class _Ordered:
    """A lane that copies on command: at the first look with room, a draft of ``rows`` whose word ``right`` is wrong."""

    def __init__(self, chat, answer, rows, right):
        self.words, self.answer, self.rows, self.right, self.kept = list(chat), answer, rows, right, None
        self.chat_length = len(chat)

    def __len__(self):
        return len(self.words)

    def wrote(self, words):
        self.words += words

    def propose(self, room):
        at = len(self.words) - self.chat_length
        if self.kept is not None or at < 6 or room < self.rows:
            return None
        self.at, words = at, self.answer[at : at + self.rows - 1]
        if self.right < len(words):
            words[self.right] = (words[self.right] + 1) % VOCAB
        return engine.native_module().CopyDraft(words, VOCAB)

    def result(self, rows, kept, ms):
        self.kept = (rows, kept)

    def ordinary(self, words, ms):
        pass

    def chat(self):
        return None

    def stats(self):
        return engine.native_module().CopyLane((4, 8)).stats()


@pytest.mark.parametrize("sampler", [GREEDY, Sampler(temperature=1.0, top_p=1e-9, top_k=4)], ids=["greedy", "sampled, one word"])
def test_a_copy_may_break_at_any_place(runtimes, monkeypatch, sampler):
    """The words that follow show the state: this model is random, and a wrong one sends it elsewhere at once."""
    rt, drafter_rt = runtimes
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    # As behind the idle server's trial run: a copy of four rows need not wait for its check.
    monkeypatch.setattr(serve_loop.BlockDraftTargetAdapter, "proved_checks", lambda self, sizes, candidates: tuple(sizes))
    known = _answer(rt, drafter_rt, sampler, words=60).tokens
    for rows in (4, 8):
        for right in range(rows):
            made = []

            def lane(rt, adapter, chat, widths, **more):
                made.append(_Ordered(chat, known, rows, right))
                return made[-1], None

            monkeypatch.setattr(serve_loop, "_copy_lane", lane)
            assert _answer(rt, drafter_rt, sampler, words=60).tokens == known, (rows, right)
            assert made[0].kept == (rows, right), (rows, right, made[0].kept)


def test_a_short_copy_waits_until_its_check_is_recorded(tmp_path, monkeypatch):
    """On memory no trial run has been in, a check of four rows would be recorded in the middle of the text, once for every
    size the round before it can have: a dozen slow rounds. Copied words leave that to the idle server, as drafted ones do.
    Here the drafter keeps to eight rows. Where it checks four as well, copies use that check as soon as it is recorded."""

    monkeypatch.setattr(serve_loop.CheckRows, "only", lambda self, proved, drafted: setattr(self, "open", tuple(proved) if len(proved) == 3 else (8,)))
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.setenv(serve_loop._FUSED_ROUND_ENV, "0")  # draft and check apart, as with the n-gram table on the SSD
    monkeypatch.setattr(serve_loop, "_check_sizes", lambda rt, spec, *, greedy, always=False: {2: 0.86, 4: 1.0, 8: 1.29})
    rt = _build_packed_qwen4_runtime(tmp_path)
    drafter_rt = FastBlockDrafterRuntime(_make_drafter(
        "pairwise", seed=509, dtype=mx.bfloat16, hidden_size=128, intermediate_size=256, num_heads=4, num_kv_heads=2,
        head_dim=32, num_target_layers=4, tap_layers=[0, 2], block_size=8, window=12, is_causal=True, candidates=4,
    ), TargetHead(rt.model))
    ran = []

    class Short(_Ordered):
        """Offers three words at every second look."""

        def propose(self, room):
            self.kept = not self.kept
            return engine.native_module().CopyDraft([5, 6, 7], VOCAB) if self.kept and room >= 4 else None

        def result(self, rows, kept, ms):
            ran.append(rows)

    monkeypatch.setattr(serve_loop, "_copy_lane", lambda rt, adapter, chat, widths, **more: (Short(chat, [], 4, 0), None))
    answer = lambda **more: _answer(rt, drafter_rt, Sampler(temperature=0.7, top_p=1.0, top_k=4), words=150, **more)
    outside = lambda out: out.rounds - out.native_verify_rounds
    first = answer(seed_explicit=False)
    assert not ran and outside(first) <= 8, (len(ran), outside(first))
    with rehearsing() as trial:
        answer(walk=trial.start((8, 4, 2)))
    assert trial.walk.proved, (trial.walk.left, trial.walk.unproved)
    again = answer(seed_explicit=False)
    assert len(ran) > 5 and outside(again) == 0, (len(ran), outside(again))
