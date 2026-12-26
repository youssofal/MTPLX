# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A recorded check replays for every chat whose bank has the same size, so it has to read each of them to its end.

Checks of two and three rows, and copied ones of nine, once stopped at the rows in use when they were recorded.
Recorded for a short chat they missed the newest words of a longer one, and which of the two came first decided
how the sums were added up: the same question had other words before a server's warm-up than after it.
"""

import numpy as np
import pytest

import mtplx.generation as generation
from mtplx.sampling import SamplerConfig
from test_qwen4_fixed_m4_capacity_bucket import NATIVE, SEED, _prompt, _recorded_rounds, lane, pack  # noqa: F401

GREEDY = SamplerConfig(temperature=0.0)


def _answers(pack, monkeypatch, chats, *, depth, sampler):  # noqa: F811
    """Each chat's words and its compiled rounds, one chat after the other on one server's runtime."""

    from mtplx.qwen4_fixed_verify import install_qwen4_fixed_verify_route

    smoke, model = pack
    rt = smoke._tiny_runtime(model)  # nothing recorded yet
    install_qwen4_fixed_verify_route(rt)
    answers = []
    for tokens in chats:
        with monkeypatch.context() as patch:
            rounds = _recorded_rounds(patch)
            result = generation.generate_mtpk(
                rt, _prompt(tokens), max_tokens=24, sampler=sampler, draft_sampler=sampler, speculative_depth=depth,
                seed=SEED, seed_explicit=True, mtp_cache_policy="persistent", mtp_history_policy="committed",
                verify_strategy="batched", stop_token_ids=set(),
            )
        answers.append((list(result.tokens), rounds))
    return answers


@pytest.mark.parametrize("sampler", [GREEDY, NATIVE], ids=["temperature 0", "one seed"])
@pytest.mark.parametrize("depth", [1, 2, 3], ids=["2 rows", "3 rows", "4 rows"])
@pytest.mark.parametrize("first", [40, 200], ids=["after a shorter chat", "after a longer chat"])
def test_an_answer_does_not_depend_on_the_chat_the_check_was_recorded_for(pack, lane, first, depth, sampler):  # noqa: F811
    lane.setenv("MTPLX_QSA_GATHER", "0")
    lane.setenv("MTPLX_COMPILED_VERIFY", "1")
    lane.setenv("MTPLX_QWEN4_FIXED_M4_CAPACITY_BUCKET", "1024")
    lane.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "256")

    ((words, alone),) = _answers(pack, lane, [150], depth=depth, sampler=sampler)
    (_, before), (same, after) = _answers(pack, lane, [first, 150], depth=depth, sampler=sampler)

    assert {r["capacity"] for r in (*before, *after, *alone)} == {256}, "all three chats lie in banks of one size"
    assert same == words
    for ours, theirs in zip(after[::-1], alone[::-1]):  # the first rounds of a size run outside the recording
        assert np.array_equal(ours["logits"], theirs["logits"])
