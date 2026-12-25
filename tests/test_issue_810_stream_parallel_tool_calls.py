"""Regression tests for #810: streaming must honor parallel_tool_calls=false.

Covers the end-of-stream tool parse path (e.g. after a tool result, when the
orphan stream guard defers tool extraction to final parse) as well as the
live translator flush path.
"""

from __future__ import annotations

import json

import pytest

from tests.test_server_openai import (
    _stream_payloads,
    _tool_history_messages,
    _write_tool_schema,
)
from tests.test_w3a_server_e2e import SyntheticQwen4Tokenizer
from tests.test_wire2_tool_streaming import _named_sse_events, _post_stream, _write_xml


def _reassemble_tool_calls(frames: list[dict]) -> list[dict]:
    calls: dict[int, dict] = {}
    for frame in frames:
        for choice in frame.get("choices") or ():
            delta = choice.get("delta") or {}
            for tc in delta.get("tool_calls") or ():
                idx = int(tc.get("index", 0))
                slot = calls.setdefault(
                    idx,
                    {
                        "id": None,
                        "type": tc.get("type") or "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
    return [calls[k] for k in sorted(calls)]


def _four_write_calls_text() -> str:
    return "Checking all four files.</think>\n" + "\n".join(
        [
            _write_xml("a.txt", "alpha"),
            _write_xml("b.txt", "beta"),
            _write_xml("c.txt", "gamma"),
            _write_xml("d.txt", "delta"),
        ]
    )


def test_stream_end_of_stream_parse_caps_tool_calls_when_parallel_disabled(monkeypatch):
    """Exact #810 repro: tool history present + stream + parallel_tool_calls=false."""
    resp, _ = _post_stream(
        monkeypatch,
        _four_write_calls_text(),
        body={
            "stream": True,
            "messages": _tool_history_messages(),
            "tools": [_write_tool_schema()],
            "reasoning_effort": "xhigh",
            "parallel_tool_calls": False,
        },
    )
    assert resp.status_code == 200, resp.text
    frames = _stream_payloads(resp.text)
    calls = _reassemble_tool_calls(frames)
    assert len(calls) == 1, f"expected 1 tool call, got {len(calls)}: {calls}"
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "filePath": "a.txt",
        "content": "alpha",
    }
    stats = frames[-1].get("mtplx_stats") or {}
    assert stats.get("tool_calls_emitted") == 1
    assert stats.get("tool_calls_truncated_parallel_disabled") is True
    assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_stream_end_of_stream_parse_keeps_all_tool_calls_when_parallel_enabled(monkeypatch):
    """Control: parallel_tool_calls=true still emits all 4 calls."""
    resp, _ = _post_stream(
        monkeypatch,
        _four_write_calls_text(),
        body={
            "stream": True,
            "messages": _tool_history_messages(),
            "tools": [_write_tool_schema()],
            "reasoning_effort": "xhigh",
            "parallel_tool_calls": True,
        },
    )
    assert resp.status_code == 200, resp.text
    frames = _stream_payloads(resp.text)
    calls = _reassemble_tool_calls(frames)
    assert len(calls) == 4, f"expected 4 tool calls, got {len(calls)}"
    paths = [json.loads(c["function"]["arguments"])["filePath"] for c in calls]
    assert paths == ["a.txt", "b.txt", "c.txt", "d.txt"]
    stats = frames[-1].get("mtplx_stats") or {}
    assert stats.get("tool_calls_emitted") == 4
    assert not stats.get("tool_calls_truncated_parallel_disabled")


def test_stream_live_translator_single_batch_caps_tool_calls_when_parallel_disabled(monkeypatch):
    """Turn 1 (no tool history): multiple calls arriving in one token batch still cap at 1."""
    resp, _ = _post_stream(
        monkeypatch,
        _four_write_calls_text(),
        width=512,
        body={
            "stream": True,
            "messages": [{"role": "user", "content": "Write four files."}],
            "tools": [_write_tool_schema()],
            "reasoning_effort": "xhigh",
            "parallel_tool_calls": False,
        },
    )
    assert resp.status_code == 200, resp.text
    frames = _stream_payloads(resp.text)
    calls = _reassemble_tool_calls(frames)
    assert len(calls) == 1, f"expected 1 tool call, got {len(calls)}: {calls}"
    assert json.loads(calls[0]["function"]["arguments"])["filePath"] == "a.txt"
    stats = frames[-1].get("mtplx_stats") or {}
    assert stats.get("tool_calls_emitted") == 1
    assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("parallel, kept", [(False, ["a.txt"]), (True, ["a.txt", "b.txt"])])
def test_stream_caps_a_mistral_batch_that_closes_with_the_answer(monkeypatch, parallel, kept):
    """Mistral's array form holds every call until the answer ends: the translator's last flush sends them."""

    class MistralCalls(SyntheticQwen4Tokenizer):
        tool_call_start = "[TOOL_CALLS]"

    batch = [{"name": "write", "arguments": {"filePath": path, "content": "x"}} for path in ("a.txt", "b.txt")]
    resp, _ = _post_stream(
        monkeypatch,
        "Two files.</think>\n[TOOL_CALLS]" + json.dumps(batch),
        tokenizer=MistralCalls(),
        body={
            "stream": True,
            "messages": [{"role": "user", "content": "Write two files."}],
            "tools": [_write_tool_schema()],
            "reasoning_effort": "xhigh",
            "parallel_tool_calls": parallel,
        },
    )
    assert resp.status_code == 200, resp.text
    frames = _stream_payloads(resp.text)
    calls = _reassemble_tool_calls(frames)
    assert [json.loads(c["function"]["arguments"])["filePath"] for c in calls] == kept
    stats = frames[-1].get("mtplx_stats") or {}
    assert stats.get("tool_calls_emitted") == len(kept)
    assert bool(stats.get("tool_calls_truncated_parallel_disabled")) is not parallel


def test_messages_stream_disable_parallel_tool_use_caps_end_of_stream_parse(monkeypatch):
    """Anthropic /v1/messages disable_parallel_tool_use=true maps to parallel_tool_calls=false."""
    resp, _ = _post_stream(
        monkeypatch,
        _four_write_calls_text(),
        endpoint="/v1/messages",
        body={
            "model": "default",
            "max_tokens": 512,
            "stream": True,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "tools": [
                {
                    "name": "write",
                    "description": "Write a file",
                    "input_schema": _write_tool_schema()["function"]["parameters"],
                }
            ],
            "messages": [
                {"role": "user", "content": "Write files."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_prev",
                            "name": "write",
                            "input": {"filePath": "prev.txt", "content": "ok"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_prev", "content": "done"}
                    ],
                },
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    tool_starts = [
        payload["content_block"]
        for event_name, payload in _named_sse_events(resp.text)
        if event_name == "content_block_start"
        and (payload.get("content_block") or {}).get("type") == "tool_use"
    ]
    assert len(tool_starts) == 1, f"expected 1 tool_use block, got {len(tool_starts)}"
    assert tool_starts[0]["name"] == "write"
