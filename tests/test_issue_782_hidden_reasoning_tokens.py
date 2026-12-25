"""Regression tests for #782: hidden reasoning stripped with thinking off.

When a client sends enable_thinking=false (or chat_template_kwargs.enable_thinking=false)
and a model (such as Inkling 2 Mini) still emits a closed thought block that MTPLX
strips from visible content:
  1. usage.completion_tokens_details.reasoning_tokens must count the stripped thought,
     without leaking reasoning_content to the client.
  2. If max_tokens runs out inside that hidden thought (finish_reason="length" and
     empty content), mtplx_stats.content_empty_reason must report
     "truncated_inside_reasoning" in both non-streaming and streaming responses.
  3. Plain replies with no hidden thought and F3 keep-prose unclosed <think> turns
     keep reasoning_tokens == 0 and no content_empty_reason.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.server import openai
from mtplx.server.openai import create_app
from tests.test_server_openai import (
    _fake_state,
    _fake_streaming_generation,
    _stream_payloads,
)


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in str(text)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(int(i)) for i in ids)


def _inkling_like_state():
    state = _fake_state()
    state.args.stats_footer = False
    state.args.reasoning_parser = "qwen3"
    state.runtime.tokenizer = _CharTokenizer()
    return state


def _fake_nonstream_result(text: str, *, finish_reason: str, completion_tokens: int) -> dict:
    return {
        "text": text,
        "tokens": [4] * completion_tokens,
        "stats": {
            "generation_mode": "ar",
            "mtp_depth": 0,
            "completion_tokens": completion_tokens,
        },
        "prompt_tokens": 12,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
    }


def test_nonstream_thinking_off_truncated_hidden_thought_counts_reasoning_and_reason(monkeypatch):
    """Exact #782 row 1: enable_thinking=false, max_tokens=150 cut inside hidden thought."""
    thought = "210 km at 84 km/h is 2.5 hours, plus 25 minutes wait"
    state = _inkling_like_state()
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(
        openai,
        "_run_generation",
        lambda *_a, **_k: _fake_nonstream_result(
            f"<think>{thought}</think>",
            finish_reason="length",
            completion_tokens=150,
        ),
    )
    client = TestClient(create_app(state))
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Train arrival time?"}],
            "max_tokens": 150,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    choice = payload["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["content"] == ""
    assert "reasoning_content" not in choice["message"]
    expected_tokens = openai._count_text_tokens(state.runtime.tokenizer, thought)
    assert expected_tokens > 0
    assert payload["usage"]["completion_tokens_details"]["reasoning_tokens"] == expected_tokens
    assert payload["mtplx_stats"]["reasoning_tokens"] == expected_tokens
    assert payload["mtplx_stats"]["content_empty_reason"] == "truncated_inside_reasoning"


def test_nonstream_thinking_off_completed_hidden_thought_counts_reasoning(monkeypatch):
    """Exact #782 row 2: enable_thinking=false, hidden thought + final answer."""
    thought = "210 / 84 = 2.5h, wait 25m, 96 / 72 = 1h20m -> 1:55 PM"
    state = _inkling_like_state()
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(
        openai,
        "_run_generation",
        lambda *_a, **_k: _fake_nonstream_result(
            f"<think>{thought}</think>1:55 PM",
            finish_reason="stop",
            completion_tokens=254,
        ),
    )
    client = TestClient(create_app(state))
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Train arrival time?"}],
            "max_tokens": 2000,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    choice = payload["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == "1:55 PM"
    assert "reasoning_content" not in choice["message"]
    expected_tokens = openai._count_text_tokens(state.runtime.tokenizer, thought)
    assert payload["usage"]["completion_tokens_details"]["reasoning_tokens"] == expected_tokens
    assert "content_empty_reason" not in payload["mtplx_stats"]


def test_stream_thinking_off_truncated_hidden_thought_counts_reasoning_and_reason(monkeypatch):
    """Exact #782 streaming: include_usage reports hidden reasoning_tokens + reason."""
    thought = "210 km at 84 km/h is 2.5 hours"
    state = _inkling_like_state()
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(
        openai,
        "_run_generation",
        _fake_streaming_generation(f"<think>{thought}</think>", finish_reason="length"),
    )
    client = TestClient(create_app(state))
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Train arrival time?"}],
            "max_tokens": 150,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert resp.status_code == 200, resp.text
    frames = _stream_payloads(resp.text)
    for frame in frames:
        for ch in frame.get("choices") or ():
            delta = ch.get("delta") or {}
            assert not delta.get("reasoning_content")
            assert not delta.get("content")
    final = [
        f for f in frames if f.get("choices") and f["choices"][0].get("finish_reason")
    ][-1]
    assert final["choices"][0]["finish_reason"] == "length"
    expected_tokens = openai._count_text_tokens(state.runtime.tokenizer, thought)
    assert expected_tokens > 0
    assert final["mtplx_stats"]["reasoning_tokens"] == expected_tokens
    assert final["mtplx_stats"]["content_empty_reason"] == "truncated_inside_reasoning"
    usage_frames = [f for f in frames if f.get("usage")]
    assert usage_frames
    assert usage_frames[-1]["usage"]["completion_tokens_details"]["reasoning_tokens"] == expected_tokens


def test_nonstream_thinking_off_plain_and_empty_think_keep_zero_reasoning(monkeypatch):
    """Negative controls: empty <think></think> and unclosed keep-prose stay 0."""
    for raw_text, expected_content in [
        ("<think></think>1:55 PM", "1:55 PM"),
        ("<think>unclosed prose survives", "unclosed prose survives"),
        ("1:55 PM", "1:55 PM"),
    ]:
        state = _inkling_like_state()
        monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
        monkeypatch.setattr(
            openai,
            "_run_generation",
            lambda *_a, _t=raw_text, **_k: _fake_nonstream_result(
                _t, finish_reason="stop", completion_tokens=20
            ),
        )
        client = TestClient(create_app(state))
        resp = client.post(
            "/v1/chat/completions",
            headers={"x-mtplx-cache-mode": "bypass"},
            json={
                "messages": [{"role": "user", "content": "Train arrival time?"}],
                "max_tokens": 100,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["choices"][0]["message"]["content"] == expected_content
        assert "reasoning_content" not in payload["choices"][0]["message"]
        details = (payload.get("usage") or {}).get("completion_tokens_details") or {}
        assert details.get("reasoning_tokens", 0) == 0
        assert "content_empty_reason" not in payload["mtplx_stats"]
