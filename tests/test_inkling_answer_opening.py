"""Inkling with thinking switched off: the prompt ends where the visible answer begins.

The template leaves the opening of the reply to the model, and at level 0 the model still opened a
thought now and then. The server hides it, so an answer with a short limit (a chat title, a safety
check) came back empty: 4 of 12 on 26 December."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mtplx.benchmarks.schema import PromptCase, encode_prompt_case
from mtplx.models.inkling import protocol
from mtplx.server import openai as oa

sys.path.insert(0, str(Path(__file__).parent))
from test_inkling_constrained import _tiny_inkling_tokenizer  # noqa: E402
from test_w3a_server_e2e import _build_synthetic_state, _make_stub_generation  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "look", "description": "Looks.", "parameters": {"type": "object", "properties": {}}}}]
# The pack's template, shortened to what a chat of texts needs.
TEMPLATE = (
    "{% if tools %}<|message_system|>tools<|content_text|>{{ tools | tojson }}<|end_message|>{% endif %}"
    "<|message_system|><|content_text|>Thinking effort level: {{ 0 if reasoning_effort == 'none' else 0.9 }}<|end_message|>"
    "{% for m in messages %}<|message_{{ {'assistant': 'model'}.get(m.role, m.role) }}|><|content_text|>{{ m.content }}<|end_message|>"
    "{% if m.role == 'assistant' %}<|content_model_end_sampling|>{% endif %}{% endfor %}"
)


@pytest.fixture
def tokenizer():
    made = _tiny_inkling_tokenizer()
    rest = ("content_image", "content_tool_error", "content_xml", "begin_of_text", "endoftext")
    made.add_tokens([f"<|{name}|>" for name in rest], special_tokens=True)
    made.chat_template = TEMPLATE
    return made


@pytest.mark.parametrize(
    "asked", [{}, {"thinking": True}, {"tools": TOOLS}, {"grammar": True}, {"add_generation_prompt": False}],
    ids=["plain", "thinking", "tools", "grammar", "history"],
)
def test_only_a_plain_answer_is_opened(tokenizer, asked):
    how = {"tools": None, "effort": None, "thinking": False, "strip_reasoning": False, "add_generation_prompt": True, **asked}
    ids = protocol.encode(tokenizer, [{"role": "user", "content": "Hi."}], **how)
    opening = "" if asked else "<|message_model|><|content_text|>"
    assert tokenizer.decode(ids).endswith("<|message_user|><|content_text|>Hi.<|end_message|>" + opening)


def test_the_next_turn_begins_with_the_prompt_and_the_answer(monkeypatch, tokenizer):
    state, prompts, answer = _build_synthetic_state(model_type="inkling2"), [], "Canberra."
    state.runtime.tokenizer = tokenizer
    monkeypatch.setattr(oa, "_run_generation", _make_stub_generation(prompts, lambda *_: answer))
    client = TestClient(oa.create_app(state))
    messages = [{"role": "user", "content": "The capital of Australia?"}]

    def ask(**more):
        reply = client.post("/v1/chat/completions", json={"messages": messages, "enable_thinking": False, "max_tokens": 24, **more})
        assert reply.status_code == 200, reply.text
        return reply.json()["choices"][0]["message"]["content"]

    messages += [{"role": "assistant", "content": ask()}, {"role": "user", "content": "And of Peru?"}]
    ask()
    written = tokenizer.encode(answer + "<|end_message|><|content_model_end_sampling|>", add_special_tokens=False)
    assert protocol.completion_text(tokenizer, written) == answer
    assert tokenizer.decode(prompts[0]).endswith("<|message_model|><|content_text|>")
    assert prompts[1][: len(prompts[0]) + len(written)] == prompts[0] + written
    ask(response_format={"type": "json_object"})  # the grammar writes the opening itself
    assert prompts[2] == prompts[1][:-2]


@pytest.mark.parametrize("thinking, level, opening", [(False, "0", "<|message_model|><|content_text|>"), (True, "0.9", ""), (None, "0.9", "")])
def test_the_terminal_asks_for_the_same(tokenizer, thinking, level, opening):
    """`mtplx run` and `mtplx chat` with `--reasoning off` named level 0.9, the template's own."""
    case = PromptCase(id="t", category="t", prompt="Hi.", max_tokens=8)
    ids = encode_prompt_case(tokenizer, case, chat_template=True, enable_thinking=thinking)
    assert tokenizer.decode(ids) == (
        f"<|message_system|><|content_text|>Thinking effort level: {level}<|end_message|>"
        f"<|message_user|><|content_text|>Hi.<|end_message|>{opening}"
    )
