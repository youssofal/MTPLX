# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied rounds of every model the shared answer loop writes for: any width, broken anywhere, and the answer stays the same."""

import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import copied_rounds, generation
from mtplx.engine.site import load_early
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from tests.a3b_tiny_synth import prompt, tiny_model_with_draft_head

load_early()
GREEDY = SamplerConfig(temperature=0.0)
SHAPED = dict(presence_penalty=0.7, frequency_penalty=0.2, repetition_penalty=1.3, logit_bias=((5, 1.5), (9, -2.0)))
SAMPLED = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
#: name: (dense trunk, in the dense compiled lane). The experts need the GPU.
FAMILIES = {"dense": (True, True), "experts": (False, False), "dense, other packing": (True, False)}


class Words:
    def decode(self, ids):
        return " ".join(map(str, ids))


@pytest.fixture(params=list(FAMILIES))
def pack(request, monkeypatch, tmp_path):
    dense, lane = FAMILIES[request.param]
    if not dense and "gpu" not in str(mx.default_device()):
        pytest.skip("the library's expert product takes 16-bit numbers on the GPU only")
    if lane:
        monkeypatch.delenv("MTPLX_COMPILED_VERIFY", raising=False)
    else:
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    model = tiny_model_with_draft_head(tmp_path, dense=dense)
    return MTPLXRuntime(model, Words(), Path("."), True, MTPContract(), dense_verify_default=lane)


def write(rt, sampler, tokens, **more):
    return generation.generate_mtpk(
        rt, prompt(48), max_tokens=tokens, sampler=sampler, draft_sampler=sampler, speculative_depth=3, seed=11,
        mtp_cache_policy="persistent", mtp_history_policy="committed", verify_strategy="capture_commit", stop_token_ids=set(), **more)


class Forced(copied_rounds.CopiedRounds):
    """Copies in most rounds, whatever it costs: the answer that is known already, wrong from a chosen word on."""

    script: list[tuple[int, int]] = []  # (words to check, how many of them are right)
    answer: list[int] = []
    most = 0  # the longest copy this model takes at this temperature; a longer one is cut to it

    def next(self, tokens, room, checks):
        super().next(tokens, room, checks)  # books the round before, as always
        self._rows, block = 0, []
        if self.script and len(tokens) + self.script[0][0] < len(self.answer):
            words, right = self.script.pop(0)
            block = self.answer[len(tokens) : len(tokens) + words]
            if right < words:
                block[right] = (block[right] + 1) % 100
            self._rows = words + 1 if words else 0
        self._draft, Forced.most = block, self.widths[-1] - 1
        return block


@pytest.mark.parametrize("shaped", [{}, SHAPED], ids=["plain", "penalties and a bias"])
def test_a_copied_round_of_any_width_and_break_leaves_the_greedy_answer_as_it_was(pack, monkeypatch, shaped):
    greedy = replace(GREEDY, **shaped)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    alone = write(pack, greedy, 150)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1")
    monkeypatch.setattr(copied_rounds, "CopiedRounds", Forced)
    Forced.answer = list(alone.tokens)
    right = [7, 0, 3, 6, 7, 7, 1, 5]
    Forced.script = [(7, 7), (0, 0), (7, 0), (7, 3), (0, 0), (0, 0), (7, 6), (7, 7), (7, 7), (0, 0), (7, 1), (0, 0), (7, 5)]
    copied = write(pack, greedy, 150)
    assert Forced.script == [] and copied.stats.context_copy_rounds == 8
    assert copied.stats.context_copy_accepted_tokens == sum(min(words, Forced.most) for words in right)
    assert list(copied.tokens) == list(alone.tokens)


@pytest.mark.parametrize("shaped", [{}, {**SHAPED, "min_p": 0.02, "top_k": 0}], ids=["plain", "every setting"])
def test_the_answer_goes_on_after_wide_sampled_copies(pack, monkeypatch, shaped):
    """At temperature 1 the draws move, so words are compared up to the first copy only; the rest must be a whole answer
    that the model itself calls possible, with every check compiled."""
    monkeypatch.setattr(copied_rounds, "CopiedRounds", Forced)
    monkeypatch.setattr(copied_rounds, "ladder", lambda *_, **__: dict.fromkeys((4, 8, 16, 32, 128), 1.0))
    rng = random.Random(3)
    Forced.answer = [rng.randrange(100) for _ in range(400)]
    Forced.script = [(0, 0), (7, 7), (15, 15), (0, 0), (31, 31), (31, 31), (0, 0), (127, 127), (7, 7), (0, 0)]
    out = write(pack, replace(SAMPLED, **shaped), 60)
    bank = out.stats.graphbank["compiled_verify"]
    assert Forced.script == [] and out.stats.context_copy_verify_rows == {"8": 2, "16": 1, "32": 2, "128": 1} and len(out.tokens) == 60
    assert bank["fallback_calls"] == 0, bank["fallback_reasons"]


def test_a_copy_is_shortened_to_what_may_stand():
    """A grammar that forbids its eleventh word leaves the words before it, as many as a prepared size takes."""
    chat = list(range(1000, 1400))
    lane = copied_rounds.rounds(SimpleNamespace(tokenizer=None), chat, {3: 0.85, 8: 1.0, 32: 1.5}, clock=None)
    if lane is None:
        pytest.skip("the engine's file is not built")
    written, checks, copy = [], 0, ()
    while not len(copy):
        written += chat[50 + len(written) : 53 + len(written)]
        checks += 1
        copy = lane.next(written, 100, checks)
    assert len(copy) == 31 and list(copy) == chat[50 + len(written) :][:31]
    assert list(lane.cut(10)) == list(copy[:7])
    assert not lane.cut(1)
    lane.next(written, 100, checks)
    assert list(lane.cut(31, sizes=(2, 3, 4))) == list(copy[:2])
    lane.next([*written, *copy[:2], 7], 100, checks + 1)
    assert lane.figures()["context_copy_verify_rows"] == {"3": 1} and lane.figures()["context_copy_accepted_tokens"] == 2
