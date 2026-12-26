"""A call of a tool that takes no arguments arrives, in every form a model writes it.

Gemma 4 31B, asked for the time, the open windows and the state of a repository
(26 December 2026, the published pack): 11 of 12 such calls were lost and the
agent got an empty answer. ``REAL`` holds the answers letter for letter.
"""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from mtplx.server import openai
from tests.test_server_openai import (
    _anthropic_events,
    _fake_state,
    _fake_streaming_generation,
    _stream_payloads,
)

NAMES = {"get_time": [], "list_open_windows": [], "git_status": [], "read": ["path"]}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {"type": "object", "properties": {key: {"type": "string"} for key in keys}, "required": keys},
        },
    }
    for name, keys in NAMES.items()
]
REAL = {
    "<tool_call>\n<function=get_time/>\n</tool_call>": ["get_time"],
    "<tool_call>\n<function=get_time />\n</tool_call>\n<tool_call>\n<function=list_open_windows />\n</tool_call>": ["get_time", "list_open_windows"],
    "<|tool_call>call:list_open_windows{}<tool_call|>": ["list_open_windows"],
    "<tool_call>\n<function=git_status>\n</function>\n</tool_call>": ["git_status"],
}
ASK = [{"role": "user", "content": "What time is it?"}]


def _tokenizer(parser: str) -> dict:
    """What mlx-lm tells of a tokenizer whose calls it reads with ``parser``."""
    module = importlib.import_module(f"mlx_lm.tool_parsers.{parser}")
    return {
        "has_tool_calling": True,
        "tool_call_start": module.tool_call_start,
        "tool_call_end": module.tool_call_end,
        "tool_parser": module.parse_tool_call,
    }


def _over_a_route(monkeypatch, path: str, stream: bool, answer: str):
    """What a client of ``path`` gets for ``answer``: calls, words, ending."""
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(answer))
    monkeypatch.setenv("MTPLX_SSE_QUEUE_MAXSIZE", "0")  # the whole answer comes at once
    state = _fake_state()
    state.args.stats_footer, state.args.reasoning_parser = False, "gemma4"
    vars(state.runtime.tokenizer).update(_tokenizer("gemma4"))
    body = {
        "/v1/chat/completions": {"messages": ASK, "tools": TOOLS, "max_tokens": 400, "enable_thinking": False},
        "/v1/messages": {
            "messages": ASK, "max_tokens": 400, "thinking": {"type": "disabled"},
            "tools": [{"name": t["function"]["name"], "input_schema": t["function"]["parameters"]} for t in TOOLS],
        },
        "/v1/responses": {"input": ASK, "tools": [{"type": "function", **t["function"]} for t in TOOLS], "reasoning": {"effort": "none"}},
    }[path]
    client = TestClient(openai.create_app(state))
    reply = client.post(path, headers={"x-mtplx-cache-mode": "bypass"}, json={**body, "stream": stream})
    assert reply.status_code == 200, reply.text
    if path == "/v1/chat/completions":
        if not stream:
            choice = reply.json()["choices"][0]
            calls = [call["function"] for call in choice["message"].get("tool_calls") or ()]
            return [(c["name"], json.loads(c["arguments"])) for c in calls], choice["message"]["content"] or "", choice["finish_reason"]
        choices = [choice for payload in _stream_payloads(reply.text) for choice in payload.get("choices") or ()]
        parts: dict[int, list[str]] = {}
        for choice in choices:
            for call in choice["delta"].get("tool_calls") or ():
                part = parts.setdefault(call["index"], ["", ""])
                part[0] += call["function"].get("name") or ""
                part[1] += call["function"].get("arguments") or ""
        words = "".join(choice["delta"].get("content") or "" for choice in choices)
        return [(name, json.loads(given)) for name, given in parts.values()], words, choices[-1]["finish_reason"]
    if path == "/v1/messages":
        if not stream:
            blocks = reply.json()["content"]
            words = "".join(block.get("text", "") for block in blocks)
            return [(b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"], words, reply.json()["stop_reason"]
        events = [payload for _event, payload in _anthropic_events(reply.text)]
        names = {p["index"]: p["content_block"]["name"] for p in events if p.get("content_block", {}).get("type") == "tool_use"}
        given = dict.fromkeys(names, "")
        for payload in events:
            if payload["type"] == "content_block_delta" and payload["index"] in given:
                given[payload["index"]] += payload["delta"].get("partial_json", "")
        words = "".join(p["delta"].get("text", "") for p in events if p["type"] == "content_block_delta")
        ending = next(p["delta"]["stop_reason"] for p in events if p["type"] == "message_delta")
        return [(names[k], json.loads(given[k] or "{}")) for k in names], words, ending
    if stream:
        items = [p["item"] for p in _stream_payloads(reply.text) if p.get("type") == "response.output_item.done"]
    else:
        items = reply.json()["output"]
    words = "".join(part["text"] for item in items if item["type"] == "message" for part in item["content"])
    return [(i["name"], json.loads(i["arguments"])) for i in items if i["type"] == "function_call"], words, "completed"


@pytest.mark.parametrize("path, ending", [("/v1/chat/completions", "tool_calls"), ("/v1/messages", "tool_use"), ("/v1/responses", "completed")])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("answer", REAL)
def test_what_gemma_wrote_arrives_as_a_call_on_every_route(monkeypatch, path, ending, stream, answer):
    calls, words, end = _over_a_route(monkeypatch, path, stream, answer)
    assert calls == [(name, {}) for name in REAL[answer]]
    assert (words.strip(), end) == ("", ending)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("answer", [a for a in REAL if len(REAL[a]) == 1])
def test_words_ahead_of_it_and_a_call_with_an_argument_behind_it_stay_right(monkeypatch, stream, answer):
    read = "<tool_call>\n<function=read>\n<parameter=path>\nnotes.txt\n</parameter>\n</function>\n</tool_call>"
    if answer.startswith("<|"):
        read = '<|tool_call>call:read{path:<|"|>notes.txt<|"|>}<tool_call|>'
    calls, words, _end = _over_a_route(monkeypatch, "/v1/chat/completions", stream, "I will look.\n" + answer + "\n" + read)
    assert calls == [(REAL[answer][0], {}), ("read", {"path": "notes.txt"})]
    assert words.strip() == "I will look."


@pytest.mark.parametrize(
    "parser, call",
    [
        ("gemma4", "<|tool_call>call:get_time{}<tool_call|>"),
        ("function_gemma", "<start_function_call>call:get_time{}<end_function_call>"),
        ("glm47", "<tool_call>get_time</tool_call>"),
        ("qwen3_coder", "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"),
        ("qwen3_coder", "<tool_call>\n<function=get_time/>\n</tool_call>"),
        ("json_tools", '<tool_call>\n{"name": "get_time", "arguments": {}}\n</tool_call>'),
    ],
)
def test_every_familys_own_form_is_read(parser, call):
    found = openai._extract_tool_calls_with_thinking("", call, SimpleNamespace(**_tokenizer(parser)), TOOLS)
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in found.tool_calls] == [("get_time", "{}")]


@pytest.mark.parametrize(
    "parser, call",
    [
        ("qwen3_coder", "<tool_call>\n<function=read>\nnotes.txt\n</function>\n</tool_call>"),
        ("qwen3_coder", "<tool_call>\n<function=read/>\nnotes.txt\n</tool_call>"),
        ("qwen3_coder", "<tool_call>\n<function=read>\n<parameter=path>\nnotes.t"),
        ("gemma4", "<|tool_call>call:read{notes.txt}<tool_call|>"),
        ("glm47", "<tool_call>read<arg_key>path</arg_key></tool_call>"),
    ],
)
def test_a_body_that_nobody_could_read_is_still_no_call_without_arguments(parser, call):
    """#170: an invented {} is worse than a call that is not made."""
    found = openai._extract_tool_calls_with_thinking("", call, SimpleNamespace(**_tokenizer(parser)), TOOLS)
    assert not found.tool_calls


def test_the_published_gemma_packs_know_the_models_own_form(monkeypatch, tmp_path):
    """They bring no chat template, so mlx-lm alone would not know it."""
    tokenizers = pytest.importorskip("tokenizers")
    from mlx_lm import utils

    from mtplx.backends import gemma4_assistant

    tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>"}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    monkeypatch.setattr(utils, "load_model", lambda *_a, **_k: (object(), {}))
    monkeypatch.setattr(gemma4_assistant, "load_gemma4_assistant_model", lambda _path: object())
    monkeypatch.setattr(gemma4_assistant, "Gemma4AssistantRuntime", SimpleNamespace)
    config = SimpleNamespace(target_model_path=tmp_path, assistant_model_path=tmp_path, validate_static=lambda: None)
    tokenizer = gemma4_assistant.load_gemma4_assistant_pair(config).tokenizer
    assert (tokenizer.tool_call_start, tokenizer.tool_call_end) == ("<|tool_call>", "<tool_call|>")
    assert tokenizer.tool_parser("call:get_time{}") == {"name": "get_time", "arguments": {}}
