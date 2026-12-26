"""#813: a client that sends ``thinking_budget`` gets an answer after that many tokens of thinking.
Mistral 5 Nano marks its thinking with [THINK] and [/THINK], which its tokenizer never reads from text."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.server import openai
from mtplx.thinking_guard import ThinkingGuardConfig
from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer, build_minimal_tekken_v15_dict

OPEN, CLOSE = 34, 35


def _config(prompt_ids):
    state = SimpleNamespace(
        args=SimpleNamespace(agent_thinking_budget="off"),
        runtime=SimpleNamespace(tokenizer=TekkenV15Tokenizer.from_dict(build_minimal_tekken_v15_dict())),
    )
    return openai._thinking_guard_config_for_request(
        state,
        prompt_ids=prompt_ids,
        request_observability={"request_enable_thinking": True, "request_thinking_budget": 500},
    )


def test_the_server_holds_the_limit():
    config = _config([1, 3, 1500, 4])
    assert config is not None and config.enabled and config.budget_tokens == 500
    assert (config.think_open_token, config.think_close_token) == (OPEN, CLOSE)
    assert config.forced_close_ids[-1] == CLOSE and not config.starts_in_think


def test_a_thought_that_ended_earlier_in_the_chat_does_not_count():
    assert not _config([1, 3, 1500, 4, OPEN, 1501, CLOSE, 1502, 2, 3, 1503, 4]).starts_in_think
    assert not _config([OPEN, 1501, CLOSE, 1502, 2, 3, 1503, 4]).starts_in_think, "all of it in the last eight"


@pytest.mark.parametrize("sampled", [False, True])
def test_the_thinking_ends_at_the_limit_and_the_answer_goes_on(sampled, monkeypatch):
    from mtplx import generation
    from mtplx.models.nemochonk import nemochonk_reference_mode
    from mtplx.runtime import MTPContract, MTPLXRuntime
    from mtplx.sampling import SamplerConfig
    from tests.test_nemochonk_draft_round import SAMPLER
    from tests.test_v33_n11_nemochonk_cell4_fixes import _make_random_nano, _tiny_nano_args

    sampler = SAMPLER if sampled else SamplerConfig(temperature=0.0)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = _make_random_nano(_tiny_nano_args(pattern="M-*E", mtp_layers=1), seed=911)
        tokenizer = SimpleNamespace(eos_token_id=0, eos_token_ids={0}, encode=lambda t: [3, 9, 1, 5], decode=lambda ids, **kw: "")
        rt = MTPLXRuntime(model, tokenizer, pathlib.Path("."), True, MTPContract(), backend_id="nemochonk", config={})

        def answer(limit):
            guard = ThinkingGuardConfig(
                enabled=True, think_open_token=61, think_close_token=62, budget_tokens=limit,
                forced_close_ids=(41, 42, 62), starts_in_think=True,
            )
            with nemochonk_reference_mode():
                return generation.generate_mtpk(
                    rt, [3, 9, 1, 5], max_tokens=60, sampler=sampler, draft_sampler=sampler, speculative_depth=2, seed=5,
                    stop_token_ids=set(), verify_strategy="capture_commit", mtp_cache_policy="persistent",
                    mtp_history_policy="committed", mtp_hidden_variant="post_norm", thinking_guard=guard,
                )

        free, held = answer(1000).tokens, answer(20).tokens
    finally:
        mx.set_default_device(before)
    closed = held.index(41)
    assert 62 not in free[:closed], "the model did not end the thought by itself"
    assert held[:closed] == free[:closed], "nothing changes before the limit"
    assert 20 <= closed <= 23, "a round of three tokens may pass the limit"
    assert held[closed : closed + 3] == [41, 42, 62]
    assert len(held) == 60 and 61 not in held[closed:]
