"""Two calls that stand close to talk or code, beside tests/test_answer_mentions_tool_tag.py: one to a tool whose name begins
with a digit, and one that the length limit cuts off right behind a code block."""

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from mtplx.server import openai
from tests.test_answer_mentions_tool_tag import _cuts
from tests.test_server_openai import _fake_state, _fake_streaming_generation, _stream_payloads

DIGIT = [{"type": "function", "function": {"name": "21st_builder", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
NANO, JSON = '[TOOL_CALLS]21st_builder[ARGS]{"path": "%s"}', '<tool_call>{"name": "21st_builder", "arguments": {"path": "%s"}}</tool_call>'


@pytest.mark.parametrize("before", ["I will check, ", "Now the file ", "Unclosed `code\n"])
@pytest.mark.parametrize("form", [NANO, JSON])
def test_a_tool_whose_name_begins_with_a_digit_is_called(before, form):
    """MCP servers name their tools as they like. The first of two such calls was lost, a single one stood in the answer as text."""
    for text, paths in ((before + form % "a.py", ["a.py"]), (before + form % "a.py" + "\n" + form % "b.py", ["a.py", "b.py"])):
        for pieces in _cuts(text):
            reader = openai._ToolAwareContentStreamTranslator(tools=DIGIT, argument_chunk_chars=64, mistral_tool_codec=form is NANO)
            deltas = [d for piece in pieces for d in reader.feed("content", piece)] + reader.finish()
            assert "".join(d.get("content") or "" for d in deltas).strip() == before.strip()
            assert [json.loads(call["function"]["arguments"])["path"] for call in reader.tool_calls] == paths


@pytest.mark.parametrize("form", ["<tool_call>\n<function=read>\n<parameter=path>\na.p", '<tool_call>\n{"name": "read", "arguments": {"path": "a.p'])
@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_a_call_the_limit_cuts_off_behind_a_code_block_stays_hidden(monkeypatch, form, gap):
    """The newline that closes the block waits ahead of the tag, so the block seemed open and the whole cut call was shown as text."""
    before = "This is the change:\n```python\nx = 1\n```"
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(before + gap + form))
    state = _fake_state()
    state.args.stats_footer = False
    tools = [{"type": "function", "function": {**DIGIT[0]["function"], "name": "read"}}]
    ask = {"messages": [{"role": "user", "content": "Go on."}], "tools": tools, "stream": True, "max_tokens": 400, "enable_thinking": False}
    reply = TestClient(openai.create_app(state)).post("/v1/chat/completions", headers={"x-mtplx-cache-mode": "bypass"}, json=ask)
    said = "".join(c["delta"].get("content") or "" for p in _stream_payloads(reply.text) for c in p["choices"])
    assert said.strip() == before
