# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Several Nano chats write in turns: each one writes what it writes alone."""

import contextlib
import pathlib
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation
from mtplx.batching.layer_slices import LayerCosts, LayerSlices, PausedRead, sliced_by
from mtplx.models.nemochonk import nemochonk_reference_mode
from mtplx.runtime import MTPContract, MTPLXRuntime
from tests.test_nemochonk_draft_round import SAMPLER, on_cpu  # noqa: F401
from tests.test_v33_n11_nemochonk_cell4_fixes import _make_random_nano, _tiny_nano_args

PROMPTS = ([3, 9, 1, 5], [4, 4, 8, 2, 6, 7, 1], [2, 11, 5])


@pytest.fixture
def nano(on_cpu, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
    tokenizer = SimpleNamespace(eos_token_id=0, eos_token_ids={0}, encode=lambda t: [3, 9, 1, 5], decode=lambda ids, **kw: "")
    model = _make_random_nano(_tiny_nano_args(pattern="M-*E", mtp_layers=1), seed=911)
    with nemochonk_reference_mode():
        yield MTPLXRuntime(model, tokenizer, pathlib.Path("."), True, MTPContract(), backend_id="nemochonk", config={})


def _settings(chat):
    return dict(
        max_tokens=40 + 7 * chat, sampler=SAMPLER, draft_sampler=SAMPLER, speculative_depth=2, seed=5 + chat,
        stop_token_ids=set(), verify_strategy="capture_commit", mtp_cache_policy="persistent",
        mtp_history_policy="committed", mtp_hidden_variant="post_norm", capture_final_state=True,
    )


def test_chats_in_turns_write_what_each_writes_alone(nano):
    alone = [generation.generate_mtpk(nano, prompt, **_settings(i)) for i, prompt in enumerate(PROMPTS)]
    turns = [
        PausedRead(generation.generate_mtpk_in_turns(nano, prompt, others_wait=lambda: True, **_settings(i)))
        for i, prompt in enumerate(PROMPTS)
    ]
    together, taken = {}, [0] * len(turns)
    while len(together) < len(turns):
        for i, chat in enumerate(turns):
            if i not in together:
                done, out = chat.step()
                taken[i] += 1
                if done:
                    together[i] = out
    for i, one in enumerate(alone):
        assert together[i].tokens == one.tokens and len(one.tokens) == 40 + 7 * i
        assert together[i].stats.accepted_by_depth == one.stats.accepted_by_depth
        for a, b in zip(one.final_state.final_trunk_cache, together[i].final_state.final_trunk_cache, strict=True):
            for x, y in zip(a.state, b.state, strict=True):
                np.testing.assert_array_equal(np.asarray(x.astype(mx.float32)), np.asarray(y.astype(mx.float32)))
    assert min(taken) > 10


def test_a_chat_alone_stops_once_behind_its_prompt(nano):
    chat = PausedRead(generation.generate_mtpk_in_turns(nano, PROMPTS[0], others_wait=lambda: False, **_settings(0)))
    assert chat.step() == (False, None)
    done, out = chat.step()
    assert done and out.tokens == generation.generate_mtpk(nano, PROMPTS[0], **_settings(0)).tokens


def test_a_prompt_pauses_between_layers_and_reads_the_same(nano):
    prompt = [int(t) for t in np.random.default_rng(3).integers(1, 200, 90)]
    whole = generation.generate_mtpk(nano, prompt, **_settings(0))
    pauses = []
    slices = LayerSlices(lambda: 1e-9, LayerCosts(1e-5), turn=pauses.append)
    with sliced_by(slices):
        paused = generation.generate_mtpk(nano, prompt, **_settings(0))
    assert paused.tokens == whole.tokens and len(pauses) >= len(nano.model.model.layers) - 1
