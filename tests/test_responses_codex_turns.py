"""Codex on the Responses API: one response is one assistant turn (#603).

Codex CLI sends the model's short preamble ("Reading the importer first:") as
an assistant message item followed by the function_call item of the same
response. Translated as two assistant messages, the Qwen template rendered
every tool call in the history as "announcement, end of turn" plus a second
turn holding the call, and after 10 to 25 calls the model copied the pattern
and stopped. Item shapes come from the #603 report (Codex CLI 0.154).
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.server import openai
from mtplx.server import responses as responses_api
from mtplx.server.openai import create_app
from tests.test_server_openai import (
    CaptureTokenizer,
    _fake_state,
    _fake_streaming_generation,
)

EXEC_COMMAND = {
    "type": "function",
    "name": "exec_command",
    "description": "run",
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
}


def _user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def _assistant(text):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _call(call_id, cmd):
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "exec_command",
        "arguments": json.dumps({"cmd": cmd}),
    }


def _output(call_id, text):
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def _messages(items):
    request = responses_api.ResponsesRequest(model="m", input=items, tools=[EXEC_COMMAND])
    return responses_api.translate_request(request).chat["messages"]


def _shape(messages):
    return [
        (
            message["role"],
            message.get("content"),
            [call["id"] for call in message.get("tool_calls") or []],
        )
        for message in messages
    ]


def test_the_reporters_preamble_and_call_are_one_assistant_turn():
    messages = _messages(
        [
            _user("Fix the bug."),
            _assistant("Reading the importer first:"),
            _call("c1", "ls"),
            _output("c1", "a.py"),
        ]
    )
    assert _shape(messages) == [
        ("user", "Fix the bug.", []),
        ("assistant", "Reading the importer first:", ["c1"]),
        ("tool", "a.py", []),
    ]


def test_a_codex_tool_loop_keeps_one_assistant_turn_per_response():
    messages = _messages(
        [
            _user("Write the tests."),
            _assistant("Reading the importer first:"),
            _call("c1", "cat importer.py"),
            _output("c1", "def load(): ..."),
            _assistant("Now the two test files:"),
            _call("c2", "cat tests/a.py"),
            _call("c3", "cat tests/b.py"),
            _output("c2", "a"),
            _output("c3", "b"),
            _call("c4", "pytest -q"),
            _output("c4", "2 passed"),
            _assistant("Both tests pass."),
        ]
    )
    assert _shape(messages) == [
        ("user", "Write the tests.", []),
        ("assistant", "Reading the importer first:", ["c1"]),
        ("tool", "def load(): ...", []),
        ("assistant", "Now the two test files:", ["c2", "c3"]),
        ("tool", "a", []),
        ("tool", "b", []),
        ("assistant", "", ["c4"]),
        ("tool", "2 passed", []),
        ("assistant", "Both tests pass.", []),
    ]


def test_mtplxs_own_empty_message_item_does_not_become_an_empty_turn():
    # output_from_chat writes a message item whenever content is not None, so
    # a calls-only answer with content "" comes back as an empty message item.
    messages = _messages([_user("go"), _assistant(""), _call("c1", "ls"), _output("c1", "x")])
    assert _shape(messages) == [
        ("user", "go", []),
        ("assistant", "", ["c1"]),
        ("tool", "x", []),
    ]


def _say(text):
    return [{"content": text}]


def _write(index, *pieces, name="exec_command"):
    head = {"index": index, "id": f"c{index}", "type": "function", "function": {"name": name, "arguments": ""}}
    return [{"tool_calls": [head]}, *({"tool_calls": [{"index": index, "function": {"arguments": p}}]} for p in pieces)]


def _events(*deltas, finish="tool_calls"):
    """What Codex reads while the chat lane writes these deltas."""

    async def chat_sse():
        for delta in [d for part in deltas for d in part]:
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}) + "\n\n"
        yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    async def collect():
        stream = responses_api.stream_from_chat_sse(
            chat_sse(), response_id="r", model="m", response_fields={}, custom_tool_names={"apply_patch"}, namespace_functions={}
        )
        return [json.loads(line[6:]) async for frame in stream for line in frame.splitlines() if line.startswith("data: ")]

    return asyncio.run(collect())


ARGS = ('{"cmd":', '"ls"}')


@pytest.mark.parametrize(
    "deltas, order, text",
    [
        ([_say("I write "), _say("the page."), _write(0, *ARGS)], "+message text text message. +call args args call.", "I write the page."),
        ([[{"reasoning_content": "Hm."}], _say("Now."), _write(0, *ARGS)], "+message text message. +call args args call.", "Now."),
        ([_say("Now."), _write(0, '{"input":"*** Begin Patch', '"}', name="apply_patch")], "+message text message. +call args call.", "Now."),
        ([_write(0, *ARGS)], "+call args args call.", ""),
        ([_write(0, *ARGS), _write(1, *ARGS)], "+call args args +call args args call. call.", ""),
        ([_write(0, *ARGS), _say("Behind it.")], "+call args args +message text message. call.", "Behind it."),
        ([_say("One. "), _write(0, *ARGS), _say("Two.")], "+message text message. +call args args +message text message. call.", "One. Two."),
        ([_say("One. "), _write(0, *ARGS), _say("Two."), _write(1, *ARGS)],
         "+message text message. +call args args +message text message. +call args args call. call.", "One. Two."),
    ],
    ids=["sentence, call", "reasoning, sentence, call", "sentence, patch", "call", "two calls", "call, sentence", "sentence, call, sentence", "sentence, call, twice"],
)
def test_a_sentence_is_over_before_the_call_behind_it_is_written(deltas, order, text):
    """Codex hides "Working ... esc to interrupt" as long as a sentence is open. Ours was
    closed with the whole answer, so its window stood still for half a minute while a
    long file was written behind "Now the page:"."""
    events = _events(*deltas)
    kind = lambda item: "message" if item["type"] == "message" else "call"
    words = {
        "response.output_item.added": lambda e: "+" + kind(e["item"]),
        "response.output_item.done": lambda e: kind(e["item"]) + ".",
        "response.output_text.delta": lambda e: "text",
        "response.function_call_arguments.delta": lambda e: "args",
        "response.custom_tool_call_input.delta": lambda e: "args",
    }
    assert " ".join(words[e["type"]](e) for e in events if e["type"] in words) == order
    assert [e["sequence_number"] for e in events] == list(range(events[0]["sequence_number"], events[0]["sequence_number"] + len(events)))
    done = {e["output_index"]: e["item"] for e in events if e["type"] == "response.output_item.done"}
    output = events[-1]["response"]["output"]
    assert events[-1]["type"] == "response.completed" and output == [done[k] for k in range(len(done))]
    # What the client sends back is still one answer of the model: Codex sends the items in
    # the order they closed, other programs the response's own list.
    calls = [item["call_id"] for item in output if item["type"] != "message"]
    results = [{"type": f"{item['type']}_output", "call_id": item["call_id"], "output": "ok"} for item in output if item["type"] != "message"]
    closed = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    for sent in (output, closed):
        assert _shape(_messages([_user("go"), *sent, *results])) == [("user", "go", []), ("assistant", text, calls), *[("tool", "ok", [])] * len(calls)]


def test_a_call_after_a_user_message_still_opens_its_own_turn():
    messages = _messages(
        [_assistant("Done."), _user("Run it again."), _call("c1", "ls"), _output("c1", "x")]
    )
    assert _shape(messages) == [
        ("assistant", "Done.", []),
        ("user", "Run it again.", []),
        ("assistant", "", ["c1"]),
        ("tool", "x", []),
    ]


def test_the_merged_turn_reaches_the_chat_template_through_the_server(monkeypatch):
    state = _fake_state()
    state.args.stats_footer = False
    state.args.enable_thinking = False
    state.runtime.tokenizer = CaptureTokenizer()
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation("OK"))

    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": "mtplx-test-model",
            "stream": True,
            "tools": [EXEC_COMMAND],
            "input": [
                _user("Fix the bug."),
                _assistant("Reading the importer first:"),
                _call("c1", "ls"),
                _output("c1", "a.py"),
            ],
        },
    )

    assert response.status_code == 200, response.text
    rendered, _kwargs = state.runtime.tokenizer.calls[0]
    assistant_turns = [message for message in rendered if message["role"] == "assistant"]
    assert len(assistant_turns) == 1
    assert assistant_turns[0]["content"] == "Reading the importer first:"
    assert [call["function"]["name"] for call in assistant_turns[0]["tool_calls"]] == [
        "exec_command"
    ]


class TemplateTokenizer(CaptureTokenizer):
    """Writes the tools first, as the Qwen templates do."""

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        text = json.dumps(kwargs.get("tools") or []) + "".join(f"<{m['role']}>{m.get('content') or ''}{json.dumps(m.get('tool_calls') or '')}" for m in messages)
        text += "<assistant>" if kwargs.get("add_generation_prompt") else ""
        return self.encode(text) if kwargs.get("tokenize", True) else text

    def convert_tokens_to_ids(self, word):
        return 7 if word == "<tool_call>" else None

    def convert_ids_to_tokens(self, token):
        return "<tool_call>" if token == 7 else ""


class Codex:
    """Codex as it speaks to the server: a turn sends its tools, a compaction ``tools: []``."""

    def __init__(self, monkeypatch, *, drafter=True):
        monkeypatch.setenv("MTPLX_CHAT_ENCODE_CACHE", "off")
        state = _fake_state()
        state.runtime.tokenizer, state.block_drafter_active = TemplateTokenizer(), drafter
        self.sent, answer = [], _fake_streaming_generation("OK")

        def generate(_state, prompt_ids, **kwargs):
            self.sent.append(("".join(map(chr, prompt_ids)), kwargs.get("client_controls")))
            return answer(_state, prompt_ids, **kwargs)

        monkeypatch.setattr(openai, "_run_generation", generate)
        self.client = TestClient(create_app(state))

    def ask(self, items, *, kind="turn", thread="one", tools=(EXEC_COMMAND,)):
        """The prompt the model got, and what the request forbids."""
        reply = self.client.post(
            "/v1/responses",
            json={"model": "m", "input": items, "tools": list(tools), "tool_choice": "auto"},
            headers={"x-mtplx-cache-mode": "bypass", "x-codex-turn-metadata": json.dumps({"thread_id": thread, "request_kind": kind})},
        )
        assert reply.status_code == 200, reply.text
        return self.sent[-1]


CHAT = [_user("Count the lines."), _call("c1", "wc -l a"), _output("c1", "12 a")]
SUMMARY = [*CHAT, _assistant("Twelve."), _user("Write a summary for the one who goes on.")]


@pytest.mark.parametrize("drafter", [True, False], ids=["block drafter", "the model's own heads"])
def test_a_compaction_goes_on_from_the_chat_and_cannot_call_a_tool(monkeypatch, drafter):
    codex = Codex(monkeypatch, drafter=drafter)
    chat, forbidden = codex.ask(CHAT)
    assert "exec_command" in chat and not forbidden
    prompt, forbidden = codex.ask(SUMMARY, kind="compaction", tools=())
    assert prompt.startswith(chat.removesuffix("<assistant>"))
    assert forbidden == {"logit_bias": ((7, -100.0),)}
    assert prompt.endswith("Write a summary for the one who goes on.\"\"<assistant>")  # nothing is added to what Codex asks


def test_only_a_threads_own_compaction_shows_its_tools(monkeypatch):
    codex = Codex(monkeypatch)
    codex.ask(CHAT)
    for request in ({"kind": "compaction", "thread": "two"}, {"kind": "turn"}, {"kind": "memory"}):
        prompt, forbidden = codex.ask(SUMMARY, tools=(), **request)
        assert prompt.startswith("[]") and not forbidden
    for number in range(70):
        codex.ask([_user("Hi.")], thread=f"t{number}")
    assert codex.ask(SUMMARY, kind="compaction", tools=())[0].startswith("[]")  # sixty-four threads are remembered


ASK_USER = {
    "type": "namespace",
    "name": "message_user",
    "description": "Speak with the user.",
    "tools": [
        {"type": "function", "name": "request_user_input", "parameters": {"type": "object", "properties": {"question": {"type": "string"}}}},
        {"type": "custom", "name": "note"},
    ],
}
ASKED = [
    _user("Plan the change."),
    {"type": "function_call", "call_id": "c1", "namespace": "message_user", "name": "request_user_input", "arguments": '{"question":"Go on?"}'},
    _output("c1", "Yes"),
    {"type": "custom_tool_call", "call_id": "c2", "namespace": "message_user", "name": "note", "input": "Going on."},
    {"type": "custom_tool_call_output", "call_id": "c2", "output": "noted"},
]


def test_codex_compacts_a_chat_that_used_a_tool_of_a_namespace(monkeypatch):
    codex = Codex(monkeypatch)
    chat, _ = codex.ask(ASKED, tools=(EXEC_COMMAND, ASK_USER))
    summary = [*ASKED, _assistant("Planned."), _user("Write a summary for the one who goes on.")]
    prompt, _ = codex.ask(summary, kind="compaction", tools=())
    assert prompt.startswith(chat.removesuffix("<assistant>"))


def test_a_call_keeps_its_name_when_its_tool_is_no_longer_declared(monkeypatch):
    codex = Codex(monkeypatch)
    history = lambda prompt: prompt[prompt.index("<user>") :]
    declared, _ = codex.ask(ASKED, tools=(EXEC_COMMAND, ASK_USER))
    gone, _ = codex.ask(ASKED, thread="its tool server is gone")
    no_tools, _ = codex.ask(ASKED, thread="a server that did not see the chat", kind="compaction", tools=())
    assert history(declared) == history(gone) == history(no_tools)
    assert "request_user_input" not in gone[: gone.index("<user>")]  # still not offered


def test_a_model_without_a_word_for_a_tool_call_leaves_the_compaction_as_it_is(monkeypatch):
    monkeypatch.setattr(TemplateTokenizer, "convert_tokens_to_ids", lambda self, word: None)
    codex = Codex(monkeypatch)
    codex.ask(CHAT)
    prompt, forbidden = codex.ask(SUMMARY, kind="compaction", tools=())
    assert prompt.startswith("[]") and not forbidden
