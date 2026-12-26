"""A client that cuts a long tool result can cut an emoji in half. The chat goes on."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.server import openai as oa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_w3a_server_e2e import SyntheticQwen4Tokenizer, _build_synthetic_state, _make_stub_generation  # noqa: E402

CUT = "whole \U0001f600, half \ud83d end"
SCHEMA = {"type": "object", "properties": {"command": {"type": "string"}}}


def _anthropic(asked, ran, found):
    return "/v1/messages", {
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": asked},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": ran}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": found}]},
        ],
        "tools": [{"name": "Bash", "description": "Runs it.", "input_schema": SCHEMA}],
    }


def _chat(asked, ran, found):
    return "/v1/chat/completions", {
        "messages": [
            {"role": "user", "content": asked},
            {"role": "assistant", "content": ran},
            {"role": "user", "content": [{"type": "text", "text": found}]},
        ],
    }


def _responses(asked, ran, found):
    said = [{"type": "message", "role": role, "content": text} for role, text in (("user", asked), ("assistant", ran), ("user", found))]
    return "/v1/responses", {"input": said}


@pytest.mark.parametrize("place", range(3))
@pytest.mark.parametrize("request_of", [_anthropic, _chat, _responses])
def test_half_an_emoji_does_not_end_the_chat(monkeypatch, request_of, place):
    prompts: list[list[int]] = []
    monkeypatch.setattr(oa, "_run_generation", _make_stub_generation(prompts, lambda *_: "Fine.</think>Done."))
    server = TestClient(oa.create_app(_build_synthetic_state(model_type="qwen4_moe")), raise_server_exceptions=False)
    path, body = request_of(*(CUT if n == place else "ls" for n in range(3)))
    sent = json.dumps({"model": "m", "stream": True, **body}).encode()
    assert b"half \\ud83d end" in sent
    response = server.post(path, content=sent, headers={"content-type": "application/json"})
    assert response.status_code == 200 and "Done." in response.text, response.text
    assert "whole \U0001f600, half \ufffd end" in SyntheticQwen4Tokenizer().decode(prompts[0])
