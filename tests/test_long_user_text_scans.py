"""A long user message is not rewritten to learn that it is no short one.

A coding agent's safety check carries its whole transcript in one user message,
200,000 characters, after every action. The request policy lowercased and
respaced all of it four times over for questions about short messages (a retry
said twice, a greeting), and once more for one that only a turn with tools
asks. The answers are compared here with the old rewrites of the whole text.
"""

from __future__ import annotations

import random
import re

import pytest
from fastapi.testclient import TestClient
from test_w3a_server_e2e import _build_synthetic_state, _make_stub_generation

from mtplx.server import openai

_WORDS = ["hi", "Hello", "how", "are", "you?", "notes.js", "\u03a3\u039f\u03a6\u0399\u0391\u03a3", "\u0130x", "a1", "--", "\u00e9", "\n", "\t ", "\u2003"]
_FILLS = [" " * 700, "\n" * 5_000, "." * 900, " . " * 400, "!? " * 3_000, "\u2003" * 300, "\u03a3" * 90, "word " * 900]


def _old_answers(text):
    key = re.sub(r"\s+", " ", text.strip()).strip().lower().strip(" \t\r\n")
    compact = re.sub(r"[^a-z0-9]+", "", text.strip().lower())
    short = re.sub(r"\s+", " ", text.strip().lower()).strip(" .!?")
    return (key if 8 <= len(key) <= 4_000 else None, compact[:161], short if len(short) <= 80 else "")


def test_the_beginning_of_a_text_answers_as_the_whole_did():
    rng = random.Random(4)
    long = 0
    for _ in range(4_000):
        parts = [rng.choice(_WORDS) + rng.choice(["", " ", "  "]) for _ in range(rng.randrange(0, 50))]
        for _ in range(rng.randrange(0, 4)):
            parts.insert(rng.randrange(len(parts) + 1), rng.choice(_FILLS))
        text = "".join(parts)
        short = openai._short_form(text, 80, r"\s+", " ", " .!?")
        assert (
            openai._retry_user_key(text),
            openai._short_form(text, 160, r"[^a-z0-9]+")[:161],
            short if len(short) <= 80 else "",
        ) == _old_answers(text), repr(text)[:300]
        long += len(text) > 4_000
    assert long > 1_000


def test_a_transcript_is_judged_by_its_beginning(monkeypatch):
    rewritten = [0]
    real = re.sub

    def counting(pattern, written, text, *rest, **how):
        rewritten[0] += len(text)
        return real(pattern, written, text, *rest, **how)

    monkeypatch.setattr(openai.re, "sub", counting)
    transcript = '{"Bash": "one step of the work"}\n' * 7_000
    assert openai._retry_user_key(transcript) is None
    assert openai._collapse_repeated_user_text(transcript) is None
    assert not openai._is_simple_chitchat_text(transcript)
    assert rewritten[0] < 40_000 < len(transcript) / 5


@pytest.mark.parametrize("tools", [False, True])
def test_only_a_turn_with_tools_is_asked_whether_it_only_reads(monkeypatch, tools):
    asked = []
    real = openai._is_read_only_inspection_request
    monkeypatch.setattr(
        openai, "_is_read_only_inspection_request", lambda text: asked.append(text) or real(text)
    )
    monkeypatch.setattr(openai, "_run_generation", _make_stub_generation([], lambda *_: "Fine."))
    body = {"messages": [{"role": "user", "content": "Review the last action."}], "max_tokens": 8}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": "look", "parameters": {"type": "object", "properties": {}}}}]
    with TestClient(openai.create_app(_build_synthetic_state(model_type="qwen4_moe"))) as client:
        reply = client.post("/v1/chat/completions", json=body)
    assert reply.status_code == 200, reply.text
    assert bool(asked) == tools
