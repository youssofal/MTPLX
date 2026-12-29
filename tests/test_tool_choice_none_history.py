"""A turn that forbids tool calls renders its history as the turns around it do."""

from __future__ import annotations

import pytest

from mtplx.server import openai
from mtplx.server.request_policy import resolve_request_policy
from mtplx.tokenizers.tekken_v15 import TekkenV15Tokenizer, build_minimal_tekken_v15_dict
from tests.test_server_openai import _fake_state, _named_tool_schema

# Agent clients send their context and the question as two user messages.
CHAT = [
    ("user", "Here is the project."),
    ("user", "What does it do?"),
    ("assistant", "It adds two numbers."),
    ("user", "Explain the result."),
]


@pytest.mark.parametrize("endpoint", ["chat", "count_tokens"])
def test_forbidding_calls_keeps_the_cached_prompt(endpoint, monkeypatch):
    monkeypatch.delenv("MTPLX_AGENT_REWRITES", raising=False)
    tokenizer = TekkenV15Tokenizer.from_dict(build_minimal_tekken_v15_dict())
    prompts = {}
    for choice in ("auto", "none"):
        request = openai.ChatCompletionRequest(
            messages=[openai.ChatMessage(role=role, content=text) for role, text in CHAT],
            tools=[_named_tool_schema("read")],
            tool_choice=choice,
        )
        policy = resolve_request_policy(
            _fake_state(), request, headers={"x-mtplx-client": "mtplx_app"}, metadata={}, endpoint=endpoint
        )
        assert policy.tools_active is (choice == "auto")
        prompts[choice] = list(openai._encode_messages(
            tokenizer,
            policy.messages_for_generation,
            enable_thinking=False,
            add_generation_prompt=False,
            tools=policy.prompt_tool_specs,
            tool_prompt_mode="native",
        ))
    # The closing instruction of a turn without calls may follow the chat; nothing may change before it.
    assert prompts["none"][: len(prompts["auto"])] == prompts["auto"]
