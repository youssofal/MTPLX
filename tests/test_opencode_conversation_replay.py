"""An OpenCode conversation through the real endpoint, step by step.

The shape was read off OpenCode 2.4.0 and 2.6.7 with a stand-in model: it sends an answer back as it got it,
the sentence before a tool call too.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.server import openai as oa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_w3a_server_e2e import (  # noqa: E402
    SyntheticQwen4Tokenizer,
    _build_synthetic_state,
    _encode_with_think_tags,
    _make_stub_generation,
)

READ = {
    "type": "function",
    "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
}
CALL = "<tool_call>\n<function=read>\n<parameter=path>\ndocs/one.md\n</parameter>\n</function>\n</tool_call>"
SAID = ["Look first.</think>I read the first part." + CALL, "Go on.</think>" + CALL, "All read.</think>The end."]


@pytest.mark.parametrize("client", ["opencode", "pi"])
def test_what_the_model_said_before_a_call_stays_in_the_prompt(monkeypatch, client):
    """The server took that sentence out of what OpenCode sent. The prompt then parted from the saved chat
    there, and with Qwen4 and Mistral 5 Nano the whole answer was read again."""
    prompts: list[list[int]] = []
    monkeypatch.setattr(oa, "_run_generation", _make_stub_generation(prompts, lambda index, *_: SAID[index]))
    window = TestClient(oa.create_app(_build_synthetic_state(model_type="qwen4_moe")))
    messages = [{"role": "user", "content": "Read the parts."}]
    for _ in SAID:
        response = window.post(
            "/v1/chat/completions",
            headers={"x-mtplx-client": client, "x-mtplx-session-id": "ses_1"},
            json={"model": "m", "messages": messages, "tools": [READ], "stream": True},
        )
        assert response.status_code == 200, response.text
        answer = {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": []}
        for line in response.text.splitlines():
            if not line.startswith("data: {"):
                continue
            for choice in json.loads(line[6:])["choices"]:
                delta = choice["delta"]
                for field in ("content", "reasoning_content"):
                    answer[field] += delta.get(field) or ""
                for part in delta.get("tool_calls") or []:
                    if part.get("id"):
                        answer["tool_calls"].append({"id": part["id"], "type": "function", "function": {"name": part["function"]["name"], "arguments": ""}})
                    answer["tool_calls"][part["index"]]["function"]["arguments"] += part["function"].get("arguments") or ""
        messages += [answer, *({"role": "tool", "tool_call_id": c["id"], "content": "a line"} for c in answer["tool_calls"])]

    for before, said, after in zip(prompts, SAID, prompts[1:]):
        kept = before + _encode_with_think_tags(SyntheticQwen4Tokenizer(), said)
        assert after[: len(kept)] == kept
