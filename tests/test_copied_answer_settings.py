# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied text in the 35B's single chat under the settings a client sends: penalties, a bias, a chosen seed."""

from __future__ import annotations

import pytest

from mtplx.block_draft import serve_loop
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.depth import context_bucket, get_shared_depth_stats
from mtplx.sampling import SamplerConfig
from test_copied_answer import _answer, _Ordered, pytestmark, repeating, runtimes  # noqa: F401

SETTINGS = [
    {"repetition_penalty": 1.3}, {"presence_penalty": 0.4}, {"frequency_penalty": 0.3}, {"logit_bias": ((5, 1.5), (7, -1.5))},
    {"repetition_penalty": 1.1, "presence_penalty": 0.2, "frequency_penalty": 0.1, "logit_bias": ((5, 1.5),), "min_p": 0.1},
]


@pytest.mark.parametrize("setting", SETTINGS, ids=lambda setting: next(iter(setting)) if len(setting) == 1 else "all")
def test_a_copy_that_breaks_anywhere_changes_no_word_under_a_penalty(runtimes, monkeypatch, setting):  # noqa: F811
    """A penalty moves with every word, copied ones too, so these rounds are drawn like those above temperature 0."""
    rt, drafter_rt = runtimes
    sampler = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0, **setting)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    known = _answer(rt, drafter_rt, sampler, words=60).tokens
    for rows, right in ((4, 1), (4, 3), (8, 0), (8, 4), (8, 7)):
        made = []

        def lane(rt, adapter, chat, widths, **more):
            made.append(_Ordered(chat, known, rows, right))
            return made[-1], None

        monkeypatch.setattr(serve_loop, "_copy_lane", lane)
        assert _answer(rt, drafter_rt, sampler, words=60).tokens == known, (rows, right)
        assert made[0].kept == (rows, right), (rows, right, made[0].kept)


def test_a_chosen_seed_repeats_whatever_the_clock_and_other_answers_say(repeating):  # noqa: F811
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
