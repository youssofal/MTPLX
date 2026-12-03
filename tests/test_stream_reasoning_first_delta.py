"""The reasoning channel holds back only what could still become a marker.

Every marker the thinking splitter must keep whole on the reasoning channel
(a reasoning tag, a tool-call opener, a chat-template sentinel) begins with
``<``.  The splitter used to hold the last 32 characters of reasoning text
whatever they were, so the first visible word of a reasoning turn left three
decode rounds after the model produced it (Flash-Next, warm turn: the engine's
first token at 0.055 s, the first reasoning delta on the wire at 0.145 s).
These tests pin the new rule against the old one: the same bytes on the same
channels for every split, never later, and at once when no ``<`` is in sight.
"""

from __future__ import annotations

import random

import pytest

from mtplx.server.openai import _ThinkingContentStreamSplitter


@pytest.fixture(autouse=True)
def _marker_hold(monkeypatch):
    # The rule is the default since 10 Nov 08:22; "0" is the old hold.
    monkeypatch.delenv("MTPLX_STREAM_REASONING_MARKER_HOLD", raising=False)


def test_switched_off_the_tail_is_held_as_before(monkeypatch) -> None:
    monkeypatch.setenv("MTPLX_STREAM_REASONING_MARKER_HOLD", "0")
    splitter = _ThinkingContentStreamSplitter(thinking_enabled=True)
    chunks = list(splitter.start()) + list(splitter.feed("The user wants"))
    assert "".join(t for f, t in chunks if f == "reasoning_content") == ""
    assert _ThinkingContentStreamSplitter._thinking_emit_len("x" * 40, 32) == 8


class _HoldEverything(_ThinkingContentStreamSplitter):
    """The splitter as it was: the tail held unconditionally."""

    @staticmethod
    def _thinking_emit_len(pending: str, keep: int) -> int:
        return max(0, len(pending) - keep)


def _run(cls, pieces, **kwargs):
    splitter = cls(thinking_enabled=True, **kwargs)
    steps = [list(splitter.start())]
    for piece in pieces:
        steps.append(list(splitter.feed(piece)))
    steps.append(list(splitter.finish()))
    return steps


def _channels(steps):
    merged: list[list[str]] = []
    for step in steps:
        for field, text in step:
            if not text:
                continue
            if merged and merged[-1][0] == field:
                merged[-1][1] += text
            else:
                merged.append([field, text])
    return [tuple(item) for item in merged]


def _emitted_by_step(steps, field):
    total, out = 0, []
    for step in steps:
        total += sum(len(text) for name, text in step if name == field)
        out.append(total)
    return out


def test_the_first_reasoning_word_leaves_with_the_first_round() -> None:
    # The first decode round of tonight's warm turn, as the decoder hands it over.
    splitter = _ThinkingContentStreamSplitter(thinking_enabled=True)
    chunks = list(splitter.start())
    chunks += splitter.feed("The user wants")
    assert "".join(t for f, t in chunks if f == "reasoning_content") == "The user wants"

    old = _HoldEverything(thinking_enabled=True)
    held = list(old.start()) + list(old.feed("The user wants"))
    assert "".join(t for f, t in held if f == "reasoning_content") == ""


def test_text_without_a_marker_start_is_never_held() -> None:
    rng = random.Random(7)
    text = "Plan: draw the pipes, then the bird. Gravity 0.5 px per frame; flap -8. " * 6
    splitter = _ThinkingContentStreamSplitter(thinking_enabled=True)
    list(splitter.start())
    fed = out = 0
    at = 0
    while at < len(text):
        step = rng.randint(1, 14)
        piece = text[at : at + step]
        at += step
        fed += len(piece)
        out += sum(len(t) for f, t in splitter.feed(piece) if f == "reasoning_content")
        assert out == fed


def test_an_arriving_marker_is_still_held_whole() -> None:
    splitter = _ThinkingContentStreamSplitter(thinking_enabled=True)
    list(splitter.start())
    out = splitter.feed("so the answer is clear.</thi")
    assert "".join(t for f, t in out if f == "reasoning_content") == "so the answer is clear."
    out = splitter.feed("nk>It is 42.")
    out += splitter.finish()
    assert "".join(t for f, t in out if f == "reasoning_content") == ""
    assert "".join(t for f, t in out if f == "content") == "It is 42."


_BODIES = [
    "The user wants a game.</think>Here it is.",
    "Compare a < b and b <= c, then x<y.</think>Done: a < b.",
    "I will write <canvas id=\"c\"></canvas> and a <script> block.</think><!doctype html><canvas></canvas>",
    "Thinking about `<tool_call>` markup as text, e.g. \"<tool_call>\" in a string.</think>ok",
    "Need the file.\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
    "Need the file.\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
    "step one</think>\n\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"pwd\"}}\n</tool_call>",
    "first</think>answer<think>second thought</think>more answer",
    "hy3 style</reasoning:opensource>visible",
    "trailing angle <",
    "</think>empty reasoning, straight to the answer",
    "no close at all, the turn ends inside the reasoning <b",
    "unicode ≤ and < mixed — 你好 <think>nested open</think>tail",
    "think</think>\n\n  The answer with leading space and trailing space.   \n\n",
    "think</think>Use the tool.\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>\n\n",
    "think</think>code: if a < b: print('<tool_call>')\n",
]
_CONFIGS = [
    {},
    {"tool_names": ["bash"]},
    {"no_tools_declared": True},
    {"start_inside_thinking": False},
    {"tool_names": ["bash"], "suppress_orphan_tool_markup": True},
    {"trim_visible_content_edges": True},
    {"tool_names": ["bash"], "trim_visible_content_edges": True},
    {"start_inside_thinking": False, "trim_visible_content_edges": True},
]


@pytest.mark.parametrize("config", range(len(_CONFIGS)))
def test_same_bytes_on_the_same_channels_for_every_split_and_never_later(config: int) -> None:
    kwargs = _CONFIGS[config]
    rng = random.Random(1000 + config)
    for body in _BODIES:
        splits = [[body[i : i + 1] for i in range(len(body))]]
        for _ in range(60):
            pieces, at = [], 0
            while at < len(body):
                step = rng.choice((1, 2, 3, 4, 5, 7, 11, 19, 40))
                pieces.append(body[at : at + step])
                at += step
            splits.append(pieces)
        for pieces in splits:
            new = _run(_ThinkingContentStreamSplitter, pieces, **kwargs)
            old = _run(_HoldEverything, pieces, **kwargs)
            assert _channels(new) == _channels(old), (body, pieces)
            for field in ("reasoning_content", "content"):
                ahead = zip(_emitted_by_step(new, field), _emitted_by_step(old, field))
                assert all(n >= o for n, o in ahead), (body, pieces, field)


def _random_pieces(rng: random.Random, body: str) -> list[str]:
    pieces, at = [], 0
    while at < len(body):
        step = rng.choice((1, 2, 3, 4, 5, 7, 11, 19, 40))
        pieces.append(body[at : at + step])
        at += step
    return pieces


def test_a_leaked_chat_template_sentinel_gives_only_outputs_the_old_rule_gave() -> None:
    # A leaked turn sentinel inside reasoning was already split-dependent
    # before this change: the role word after ``<|im_start|>`` is stripped
    # only when the sentinel reaches the head of the pending text before the
    # role arrives (measured: three different outputs over random splits).
    # The new rule brings a sentinel to the head sooner, so it produces the
    # same outputs, the fully stripped one more often, and no new one.
    body = "sentinel leak<|im_end|>\n<|im_start|>assistant\nafter"
    rng = random.Random(5)
    splits = [_random_pieces(rng, body) for _ in range(1500)]
    old = {tuple(_channels(_run(_HoldEverything, pieces))) for pieces in splits}
    new = {tuple(_channels(_run(_ThinkingContentStreamSplitter, pieces))) for pieces in splits}
    assert new <= old
