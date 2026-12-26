# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied text in the 35B's single chat under the settings a client sends: penalties, a bias, a chosen seed."""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.depth import context_bucket, get_shared_depth_stats
from mtplx.sampling import SamplerConfig
from test_copied_answer import _answer, pytestmark, runtimes  # noqa: F401


@pytest.fixture
def repeating(runtimes):  # noqa: F811
    """The tiny 35B, its next word decided more by the last one: it comes back to what it wrote."""
    words = runtimes[0].model.model.embed_tokens
    words.weight = words.weight * 3
    mx.eval(words.weight)
    return runtimes


@pytest.mark.parametrize("setting", [
    {"repetition_penalty": 1.05}, {"presence_penalty": 0.1}, {"frequency_penalty": 0.02}, {"logit_bias": ((5, 1.5), (7, 1.5))},
], ids=lambda setting: next(iter(setting)))
def test_a_penalty_at_temperature_zero_changes_no_word_of_a_copied_answer(repeating, monkeypatch, setting):
    """A penalty moves with every word, copied ones too, so these rounds are drawn like those above temperature 0."""
    rt, drafter_rt = repeating
    sampler = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0, **setting)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    plain = _answer(rt, drafter_rt, sampler)
    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    copied = _answer(rt, drafter_rt, sampler)
    seen = copied.extra["prompt_copy"]
    assert copied.tokens == plain.tokens
    assert seen["context_copy_rounds"] > 0 and seen["context_copy_accepted_tokens"] > 0, seen


def test_a_chosen_seed_repeats_whatever_the_clock_and_other_answers_say(repeating):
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
