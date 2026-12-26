# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A chosen seed gives the same answer again on the models' own heads, however busy the Mac is."""

import random
import time

import mlx.core as mx
import pytest

from mtplx import generation
from mtplx.adaptive import ExpectedValueDepthPolicy
from mtplx.round_depth import RoundDepth
from mtplx.sampling import SamplerConfig
from tests.tiny_mtpk import tiny_mtpk_runtime

ROW = mx.array([0.0, 1.2, 0.4, 0.1], dtype=mx.float32)


@pytest.mark.parametrize("policy", [None, ExpectedValueDepthPolicy, RoundDepth], ids=["fixed", "expected value", "rounds"])
def test_the_clock_decides_nothing_in_an_answer_with_a_chosen_seed(monkeypatch, policy):
    rng, real, late = random.Random(3), time.perf_counter, [0.0]

    def busy():
        late[0] += rng.random() * 0.02
        return real() + late[0]

    monkeypatch.setattr(time, "perf_counter", busy)

    def answer(**more):
        rt, model = tiny_mtpk_runtime(mtp_token=1)
        model._logits = lambda n: mx.broadcast_to(ROW[None, None], (1, n, 4))
        out = generation.generate_mtpk(
            rt, [1], max_tokens=90, sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=4), seed=7, stop_token_ids=set(),
            speculation_mode="mtp", speculative_depth=3, mtp_history_policy="committed", verify_strategy="capture_commit",
            adaptive_policy=policy(max_depth=3) if policy else None, **more)
        return out.tokens, out.stats.drafted_tokens

    first = answer(seed_explicit=True)
    assert all(answer(seed_explicit=True) == first for _ in range(2))
    if policy is RoundDepth:  # a seed the server drew leaves the depth to the clock
        assert len({answer(seed_explicit=False)[1] for _ in range(4)}) > 1
