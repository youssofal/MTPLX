"""The first-word hold on the two endpoints that wrap the chat stream.

`/v1/messages` (Claude Code) and `/v1/responses` (Codex) are adapters over the chat
completions stream, so the reasoning splitter's 32-character hold reaches them only through
that stream. These tests drive the real splitter under the old rule and under
MTPLX_STREAM_REASONING_MARKER_HOLD=1, wrap what it emits in the chat lane's SSE frames, and run
each adapter over both.

`/v1/messages`: every reasoning delta is passed on at once as a thinking delta, so the switch
gives the same bytes on the same blocks, never later, and the first word with the first round.

`/v1/responses`: the adapter passes on no reasoning at all, so the switch changes nothing a
Codex user sees, and nothing is written to the stream while the model thinks.
"""

from __future__ import annotations

import asyncio
import json
import random

import pytest

from mtplx.server import responses as responses_api
from mtplx.server.openai import _anthropic_stream_from_openai_sse, _ThinkingContentStreamSplitter
from test_stream_reasoning_first_delta import _HoldEverything, _random_pieces, _run

THOUGHT = "The user wants a file renamed. I should check that a < b holds before the call, then answer."
ANSWER = "Renamed `a.py` to `b.py`; 3 imports updated."
BODY = THOUGHT + "\n</think>\n\n" + ANSWER


@pytest.fixture(autouse=True)
def _marker_hold(monkeypatch):
    monkeypatch.setenv("MTPLX_STREAM_REASONING_MARKER_HOLD", "1")


def _chat_frames(steps) -> list[tuple[int, bytes]]:
    """The chat lane's SSE frames for a splitter run: (step that produced it, frame)."""
    frames = []
    for index, step in enumerate(steps):
        for field, text in step:
            if not text:
                continue
            chunk = {"id": "c", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {field: text}}]}
            frames.append((index, f"data: {json.dumps(chunk)}\n\n".encode()))
    last = len(steps) - 1
    final = {"id": "c", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    frames.append((last, f"data: {json.dumps(final)}\n\n".encode()))
    frames.append((last, b"data: [DONE]\n\n"))
    return frames


def _events(adapter, frames) -> list[tuple[int, str, dict]]:
    """Run an adapter over the frames one at a time: (step of the frame that released it, event, payload)."""

    async def run():
        box = {"step": 0}

        async def body():
            for step, frame in frames:
                box["step"] = step
                yield frame

        out = []
        async for raw in adapter(body()):
            name, payload = "", {}
            for line in str(raw).splitlines():
                if line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: ") and line[6:].startswith("{"):
                    payload = json.loads(line[6:])
            out.append((box["step"], name, payload))
        return out

    return asyncio.run(run())


def _messages(frames):
    return _events(lambda body: _anthropic_stream_from_openai_sse(body, model="m"), frames)


def _responses(frames):
    return _events(
        lambda body: responses_api.stream_from_chat_sse(
            body, response_id="resp_1", model="m", response_fields={}, custom_tool_names=set(), namespace_functions={},
        ),
        frames,
    )


def _message_blocks(events) -> list[tuple[str, str]]:
    """The content blocks a Messages client assembles: (type, text) in order."""
    blocks: dict[int, list[str]] = {}
    for _step, name, payload in events:
        if name == "content_block_start":
            blocks[payload["index"]] = [payload["content_block"]["type"], ""]
        elif name == "content_block_delta":
            delta = payload["delta"]
            blocks[payload["index"]][1] += delta.get("thinking", "") + delta.get("text", "")
    return [tuple(blocks[index]) for index in sorted(blocks)]


def _first_step(events, kind: str) -> int:
    for step, name, payload in events:
        if name == "content_block_delta" and payload["delta"].get(kind):
            return step
    raise AssertionError(f"no {kind} delta")


def _splits(seed: int) -> list[str]:
    return _random_pieces(random.Random(seed), BODY)


@pytest.mark.parametrize("seed", range(40))
def test_messages_stream_has_the_same_blocks_and_is_never_later(seed: int) -> None:
    pieces = _splits(seed)
    old = _messages(_chat_frames(_run(_HoldEverything, pieces)))
    new = _messages(_chat_frames(_run(_ThinkingContentStreamSplitter, pieces)))
    assert _message_blocks(new) == _message_blocks(old)                      # byte for byte, block for block
    assert [(kind, text.strip()) for kind, text in _message_blocks(new)] == [("thinking", THOUGHT), ("text", ANSWER)]
    assert _first_step(new, "thinking") <= _first_step(old, "thinking")
    assert _first_step(new, "text") <= _first_step(old, "text")


def test_messages_first_word_leaves_with_the_first_round() -> None:
    pieces = ["The user", " wants a", " file", " renamed. I should check that a < b holds before the call, then answer.", "\n</think>\n\n", ANSWER]
    old = _messages(_chat_frames(_run(_HoldEverything, pieces)))
    new = _messages(_chat_frames(_run(_ThinkingContentStreamSplitter, pieces)))
    assert _first_step(new, "thinking") == 1          # the step that fed the first piece
    assert _first_step(old, "thinking") >= 4          # the old rule waits for 32 characters behind it


@pytest.mark.parametrize("seed", range(40))
def test_responses_stream_is_identical_under_the_switch_because_it_carries_no_reasoning(seed: int) -> None:
    pieces = _splits(seed)
    old = _responses(_chat_frames(_run(_HoldEverything, pieces)))
    new = _responses(_chat_frames(_run(_ThinkingContentStreamSplitter, pieces)))

    def shape(events):
        deltas = "".join(payload.get("delta", "") for _step, name, payload in events if name == "response.output_text.delta")
        return [name for _step, name, _payload in events if name != "response.output_text.delta"], deltas

    assert shape(new) == shape(old)
    assert shape(new)[1].strip() == ANSWER
    assert THOUGHT[:12] not in json.dumps([payload for _step, _name, payload in new])


def test_responses_stream_writes_nothing_while_the_model_thinks() -> None:
    # What a Codex client receives during reasoning today: the two opening events, then silence
    # until the answer's first text. Whoever gives the Responses stream a sign of life during
    # reasoning changes this test.
    pieces = [THOUGHT[i : i + 6] for i in range(0, len(THOUGHT), 6)] + ["\n</think>\n\n", ANSWER]
    steps = _run(_ThinkingContentStreamSplitter, pieces)
    events = _responses(_chat_frames(steps))
    thinking_steps = len(pieces) - 2
    during = [name for step, name, _payload in events if 1 <= step <= thinking_steps]
    assert during == []
    assert [name for _step, name, _payload in events[:2]] == ["response.created", "response.in_progress"]
