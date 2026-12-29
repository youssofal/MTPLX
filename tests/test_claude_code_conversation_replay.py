"""A Claude Code conversation, request by request, through the real endpoint.

``ClaudeCode`` below builds its requests the way Claude Code 2.1.355 does. The
shapes were read off throwaway sessions against a stand-in server: the headers,
the three system blocks, the reminder blocks in front of the first message, the
system message behind it that arrives as blocks once and as a plain string ever
after, the cache marker that moves to the newest message, thinking sent back
with its signature, a helper with its own agent id, compaction, and the title
and safety requests on the side. Every text here is made up.

The rule all of it protects: a turn's prompt starts with everything the turn
before it read and wrote, so the server reads only what is new.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi import HTTPException
from fastapi.testclient import TestClient

from mtplx.server import openai as oa
from mtplx.server.flight_history import _metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_w3a_server_e2e import (  # noqa: E402
    SyntheticQwen4Tokenizer,
    _build_synthetic_state,
    _encode_with_think_tags,
    _make_stub_generation,
)

SESSION = "3f0c1c52-6f0e-4b7e-9f43-0c6f5a2f7d11"
HELPER = "a7d930a8afd680d80"
MARK = {"type": "ephemeral"}


def _tool(name: str, *fields: str) -> dict:
    return {
        "name": name,
        "description": f"{name} for the project. " + "Use it with care. " * 30,
        "input_schema": {
            "type": "object",
            "properties": {field: {"type": "string"} for field in fields},
            "required": list(fields),
        },
    }


TOOLS = [
    _tool("Agent", "description", "prompt"),
    _tool("Bash", "command", "description"),
    _tool("Edit", "file_path", "old_string", "new_string"),
    _tool("Read", "file_path"),
    _tool("Write", "file_path", "content"),
]
TOOLS[2]["input_schema"]["properties"]["replace_all"] = {"type": "boolean", "default": False}


def _sent_back(block: dict) -> dict:
    """A call as Claude Code 2.1.358 keeps it: Bash, Write and Edit in an order of its own, and every Edit with
    ``replace_all``. Read off the program itself with a stand-in server."""
    own = {"Bash": ("command", "description"), "Write": ("file_path", "content"), "Edit": ("replace_all", "file_path", "old_string", "new_string")}
    if block["type"] != "tool_use" or block["name"] not in own:
        return block
    given = ({"replace_all": False} if block["name"] == "Edit" else {}) | block["input"]
    order = [name for name in own[block["name"]] if name in given]
    return block | {"input": {name: given[name] for name in dict.fromkeys([*order, *given])}}


class ClaudeCode:
    """One Claude Code window: keeps the history and sends it as 2.1.355 does."""

    def __init__(self, client: TestClient, *, labels: bool = True, agent: str | None = None):
        self.client = client
        self.labels = labels
        self.agent = agent
        self.role = "You are a helper." if agent else "You are Claude Code, Anthropic's official CLI."
        self.messages: list[dict] = []
        self.tools = TOOLS[1:] if agent else TOOLS

    def headers(self, kind: str) -> dict[str, str]:
        headers = {
            "user-agent": "claude-cli/2.1.355 (external, cli)",
            "anthropic-version": "2023-06-01",
            "x-app": "cli",
            "x-claude-code-session-id": SESSION,
        }
        if self.agent:
            headers["x-claude-code-agent-id"] = self.agent
        if self.labels:
            headers["x-claude-code-request-class"] = kind
        return headers

    def body(self, messages: list[dict], **changes) -> dict:
        return {
            "model": "mtplx-local",
            "max_tokens": 128000,
            "stream": True,
            "system": [
                # Not for the model, and it does not stay the same: 2.1.355 changes it after a compaction.
                {"type": "text", "text": f"x-anthropic-billing-header: cc_version=2.1.355.{len(messages):03x}; cc_entrypoint=cli;"},
                {"type": "text", "text": self.role, "cache_control": MARK},
                {"type": "text", "text": "\nWork in small steps. " * 40, "cache_control": MARK},
            ],
            "tools": self.tools,
            "messages": messages,
            "metadata": {"user_id": json.dumps({"device_id": "0" * 64, "session_id": SESSION})},
            "thinking": {"type": "adaptive", "display": "updates"},
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
            "output_config": {"effort": "high"},
            **changes,
        }

    def say(self, text: str) -> None:
        if self.messages:
            self.messages.append({"role": "user", "content": text})
            return
        reminder = "<system-reminder>\n{}\n</system-reminder>\n"
        self.messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": reminder.format("# gitStatus\nBranch: main")},
                    {"type": "text", "text": reminder.format("Attribution for commits: none.")},
                    {"type": "text", "text": text},
                ],
            },
            {"role": "system", "content": "# Environment\n - Platform: darwin\n - Shell: zsh"},
        ]

    def wire(self) -> list[dict]:
        """The history as sent: only the newest message carries the cache marker,
        and that turns a plain string into a block for this one request."""
        sent = json.loads(json.dumps(self.messages))
        if isinstance(sent[-1]["content"], str):
            sent[-1]["content"] = [{"type": "text", "text": sent[-1]["content"]}]
        sent[-1]["content"][-1]["cache_control"] = MARK
        return sent

    def turn(self, kind: str = "main", messages: list[dict] | None = None) -> list[dict]:
        """Send one request, read the stream block by block, keep the answer."""
        response = self.client.post(
            "/v1/messages?beta=true", headers=self.headers(kind), json=self.body(messages or self.wire())
        )
        assert response.status_code == 200, response.text
        blocks: list[dict] = []
        partial = ""
        stop = None
        for frame in response.text.split("\n\n"):
            data = next((line[6:] for line in frame.splitlines() if line.startswith("data: ")), None)
            if data is None:
                continue
            event = json.loads(data)
            assert event["type"] != "error", event
            if event["type"] == "content_block_start":
                blocks.append(dict(event["content_block"]))
                partial = ""
            elif event["type"] == "content_block_delta":
                delta = event["delta"]
                if delta["type"] == "input_json_delta":
                    partial += delta["partial_json"]
                    blocks[event["index"]]["input"] = partial
                else:
                    field = {"text_delta": "text", "thinking_delta": "thinking"}[delta["type"]]
                    blocks[event["index"]][field] += delta[field]
            elif event["type"] == "content_block_stop" and blocks[event["index"]]["type"] == "tool_use":
                blocks[event["index"]]["input"] = json.loads(blocks[event["index"]]["input"] or "{}")
            elif event["type"] == "message_delta":
                stop = event["delta"]["stop_reason"]
                assert event["usage"]["output_tokens"] > 0
        assert stop == ("tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn")
        if messages is None:
            self.messages.append({"role": "assistant", "content": [_sent_back(block) for block in blocks]})
        return blocks

    def result(self, text: str, **extra) -> None:
        call = next(b for b in self.messages[-1]["content"] if b["type"] == "tool_use")
        self.messages.append(
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": text, **extra}]}
        )


def _call(name: str, **arguments: str) -> str:
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in arguments.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


READ = "Look first.</think>I will read it." + _call("Read", file_path="/p/ledger.py")
EDIT = "One sign is wrong.</think>" + _call("Edit", file_path="/p/ledger.py", old_string="a + b", new_string="a - b")
TEST = "Check it.</think>" + _call("Bash", description="Run the tests", command="python3 -m unittest -q")
NOTE = "Keep a note.</think>" + _call("Write", content="One sign was wrong.\n", file_path="/p/notes.md")
DONE = "All green.</think>The tests pass."


@pytest.fixture
def served(monkeypatch):
    """The endpoint over a stand-in model that says what ``replies`` holds."""
    state = _build_synthetic_state(model_type="qwen4_moe", context_window=262_144)
    prompts: list[list[int]] = []
    sessions: list[str] = []
    replies: list[str] = []

    def reply(_index, _prompt, kwargs):
        sessions.append(kwargs.get("session_id"))
        return replies.pop(0)

    monkeypatch.setattr(oa, "_run_generation", _make_stub_generation(prompts, reply))
    return TestClient(oa.create_app(state)), prompts, sessions, replies


def _wrote(reply: str) -> list[int]:
    return _encode_with_think_tags(SyntheticQwen4Tokenizer(), reply)


def _new_tokens(before: list[int], after: list[int]) -> int:
    """Tokens of ``after`` past ``before``, which it must start with."""
    assert after[: len(before)] == before, "the turn would read its history again"
    return len(after) - len(before)


@pytest.mark.parametrize("labels", [True, False], ids=["terminal", "claude-app"])
def test_every_turn_only_adds_to_the_prompt_before_it(served, labels):
    client, prompts, sessions, replies = served
    window = ClaudeCode(client, labels=labels)
    said = [READ, EDIT, TEST, NOTE, DONE, DONE, DONE]
    replies += said

    window.say("Fix the failing tests.")
    assert [b["type"] for b in window.turn()] == ["thinking", "text", "tool_use"]
    window.result("1\tdef available(a, b):\n2\t    return a + b\n" * 20)
    window.turn()
    window.result("The file /p/ledger.py has been updated.")
    window.turn()
    window.result("Exit code 1\nFAILED (failures=1)", is_error=True)
    window.turn()
    window.result("File created successfully at: /p/notes.md")
    window.turn()
    window.say("Thanks. Anything else?")
    window.turn()
    window.messages.append({"role": "system", "content": "# claudeMd\nA note that arrived in the middle."})
    window.say("Go on.")
    window.turn()

    # What the model wrote stands in the next prompt as it wrote it, however the client kept the call.
    for before, reply, after in zip(prompts, said, prompts[1:]):
        assert 0 < _new_tokens(before + _wrote(reply), after) < 1_500
    assert set(sessions) == {SESSION}


def test_compaction_reads_only_its_own_instruction(served):
    client, prompts, sessions, replies = served
    window = ClaudeCode(client)
    replies += [READ, DONE, "Sum it up.</think><summary>We fixed a sign.</summary>", DONE]
    window.say("Fix the failing tests.")
    window.turn()
    window.result("return a + b")
    window.turn()

    ask = {"role": "user", "content": [{"type": "text", "text": "CRITICAL: Respond with TEXT ONLY. Summarize."}]}
    window.turn("compaction", [*window.messages, ask])
    assert _new_tokens(prompts[1], prompts[2]) < 200
    assert set(sessions) == {SESSION}

    # The shortened conversation keeps its session, its system text and its tools.
    window.messages = []
    window.say("This session is being continued from a previous conversation. We fixed a sign.")
    window.turn()
    assert sessions[-1] == SESSION
    shared = next(i for i, (a, b) in enumerate(zip(prompts[2], prompts[3])) if a != b)
    assert shared > len(json.dumps(TOOLS)) * 0.8


def test_agents_of_one_session_differ_only_in_their_task(served, monkeypatch):
    """The session context stands behind the task on the wire, 19,480 tokens in a real run. Five agents read it five times."""
    client, prompts, _sessions, replies = served
    run, starts, logged = oa._run_generation, [], []

    def noted(*args, **kwargs):
        starts.append(kwargs["request_observability"]["system_prefix_tokens"])
        logged.append(_metrics(kwargs["request_observability"]).get("request_session_context_first"))
        return run(*args, **kwargs)

    monkeypatch.setattr(oa, "_run_generation", noted)
    replies += [READ, READ, DONE]
    helpers = [ClaudeCode(client, agent=letter * 16) for letter in "ab"]
    for helper, task in zip(helpers, ("Check the ledger.", "Read what the notes say about taxes.")):
        helper.say(task)
        helper.messages[1]["content"] += "\n - a skill that every agent may use" * 200
        helper.turn()

    first, second = prompts
    shared = next(i for i, (a, b) in enumerate(zip(first, second)) if a != b)
    assert max(len(first), len(second)) - shared < 100  # a token is a letter here
    assert starts[0] == starts[1] > shared - 300  # the start they are known to share ends where the first user message begins
    helpers[0].result("1\tdef available(a, b):")
    helpers[0].turn()
    assert _new_tokens(first, prompts[2]) < 200
    assert logged == [True] * 3  # the request log says so


FRONT, BEHIND = ["system", "system", "user"], ["system", "user", "system"]
NEW, OLD = "call_0123456789abcdef01234567_a", "call_0123456789abcdef01234567"


@pytest.mark.parametrize("calls, order", [
    ([], FRONT),
    ([(NEW, {"file_path": "/p/a"}), (OLD, {"file_path": "/p/b"})], FRONT),
    ([(OLD, {}), (NEW, {"file_path": "/p/a"})], FRONT),  # a call without arguments has no order to tell
    ([(OLD, {"file_path": "/p/a"}), (NEW, {"file_path": "/p/b"})], BEHIND),  # begun with 3.1, continued with 3.2
    ([("toolu_01A09q90qw90lq917835lq9", {"file_path": "/p/a"})], BEHIND),  # begun in the cloud
], ids=["no-call-yet", "3.2", "3.2-first-without-arguments", "3.1", "cloud"])
def test_a_chat_keeps_the_order_it_began_with(served, calls, order):
    window = ClaudeCode(served[0])
    window.say("Fix the failing tests.")
    for call_id, arguments in calls:
        window.messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": "Read", "input": arguments}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": "a + b"}]},
        ]
    late = [{"role": "system", "content": "# claudeMd\nA note that arrived later."}]
    for more in ([], late):  # a later note stays where it is, also right behind the context
        request = oa.AnthropicMessagesRequest(**window.body(window.wire() + more))
        chat = oa._anthropic_to_chat_request(request, context_may_move=True)
        assert [message.role for message in chat.messages] == order + ["assistant", "tool"] * len(calls) + ["system"] * len(more)
        assert chat.session_context_first is (order == FRONT)
        assert "# Environment" in chat.messages[order.index("system", 1)].content
    # Nobody else's messages move.
    assert [message.role for message in oa._anthropic_to_chat_request(request).messages][:3] == BEHIND


@pytest.mark.parametrize("labels", [True, False], ids=["terminal", "claude-app"])
def test_side_requests_and_helpers_leave_the_conversation_alone(served, labels):
    client, prompts, sessions, replies = served
    window = ClaudeCode(client, labels=labels)
    helper = ClaudeCode(client, labels=labels, agent=HELPER)
    replies += [READ, DONE, "allow", "allow", DONE]
    window.say("Fix the failing tests.")
    window.turn()

    helper.say("Find the errors in the log.")
    helper.turn("subagent")
    assert sessions[-1] == f"{SESSION}:agent:{HELPER}"

    # The safety check and the title: no tools, no stream, their own system text.
    for text in ("Judge this command: python3 -m unittest", "Judge this command: " + "ls " * 3_000):
        body = window.body(
            [{"role": "user", "content": text}], stream=False, tools=[], max_tokens=64, thinking={"type": "disabled"}
        )
        body["system"] = [{"type": "text", "text": "You check commands. " * 300}]
        assert client.post("/v1/messages", headers=window.headers("auxiliary"), json=body).status_code == 200
        assert sessions[-1] != SESSION

    window.result("return a + b")
    window.turn()
    assert sessions[-1] == SESSION
    assert _new_tokens(prompts[0], prompts[-1]) < 500


def _too_long(message: str) -> tuple[int, int] | None:
    """What Claude Code 2.1.355 reads from a refusal: the size, and how much would fit.
    It leaves out the difference and compacts the rest."""
    found = re.search(r"^prompt is too long\W{0,3}(\d+)\s*tokens?\s*>\s*(\d+)", message)
    return (int(found[1]), int(found[2])) if found else None


def _refusal(**memory) -> HTTPException:
    return HTTPException(
        status_code=507,
        detail={"message": "insufficient memory: 3.1 GiB over.", "code": "insufficient_memory", "memory": memory},
    )


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("memory", "status"),
    [
        ({"retry_when": "not_without_a_shorter_prompt", "prompt_tokens": 212_345}, 400),
        ({"retry_when": "never_at_this_limit", "prompt_tokens": 212_345}, 400),
        ({"action": "answer_room", "prompt_tokens": 212_345}, 400),
        ({"retry_when": "never_at_this_limit", "prompt_tokens": 212_345, "prompt_tokens_that_fit": None}, 400),
        ({"retry_when": "after_in_flight_requests_finish", "prompt_tokens": 212_345}, 507),
        ({"retry_when": "after_other_apps_free_memory", "prompt_tokens": 212_345}, 507),
    ],
)
def test_a_conversation_the_mac_cannot_hold_asks_claude_code_to_compact(served, monkeypatch, memory, status, stream):
    client, *_ = served

    def refuse(*_args, **_kwargs):
        raise _refusal(**{"prompt_tokens_that_fit": 180_000, **memory})

    monkeypatch.setattr(oa, "_reject_memory_short_before_stream", refuse)
    window = ClaudeCode(client)
    window.say("Go on.")
    response = client.post(
        "/v1/messages", headers=window.headers("main"), json=window.body(window.wire(), stream=stream)
    )
    assert response.status_code == status
    error = response.json()["error"]
    assert "insufficient memory: 3.1 GiB over." in error["message"]
    # The words Claude Code answers by compacting and carrying on.
    assert error["message"].startswith("prompt is too long: 212345 tokens") is (status == 400)
    if status == 400 and "prompt_tokens_that_fit" not in memory:
        assert _too_long(error["message"]) == (212_345, 180_000)


@pytest.mark.parametrize(
    ("reason", "status"), [("exceeds_total_budget", 400), ("zero_admission_budget", 400), ("live_memory_pressure", 507)]
)
def test_a_chat_too_long_for_the_group_asks_claude_code_to_compact_too(served, monkeypatch, reason, status):
    """While another agent writes, the group scheduler refuses instead of the admission."""
    from mtplx.batching.v3_scheduler import V3AdmissionRefusalError

    client, *_ = served
    refusal = V3AdmissionRefusalError(reason, {"required_bytes": 9 << 30, "remaining_budget_bytes": 8 << 30})

    def refuse(state, *_args, **_kwargs):
        # 32 KiB a token: one GiB too much is 32,768 tokens too many.
        state.memory_plan = SimpleNamespace(kv_bytes_per_token=32 << 10)
        raise oa._group_admission_refusal(state, refusal, 212_345)

    monkeypatch.setattr(oa, "_run_generation_dispatched", refuse)
    window = ClaudeCode(client)
    window.say("Go on.")
    response = client.post(
        "/v1/messages", headers=window.headers("main"), json=window.body(window.wire(), stream=False)
    )
    assert response.status_code == status
    message = response.json()["error"]["message"]
    assert "needs 9.0 GiB" in message and "{" not in message
    assert _too_long(message) == ((212_345, 212_345 - 32_768) if status == 400 else None)


def _held(monkeypatch, seconds: float) -> None:
    """The turn waits ``seconds`` for the save of the turn before it."""
    monkeypatch.setattr(oa, "ANTHROPIC_STREAM_OPENS_AFTER_S", 0.05)
    monkeypatch.setattr(oa, "SSE_KEEPALIVE_DEFAULT_INTERVAL_S", 0.05)
    monkeypatch.setattr(oa, "_resolve_pending_postcommit", lambda *_args: time.sleep(seconds))


def _events(window: ClaudeCode, client: TestClient) -> list[dict]:
    response = client.post("/v1/messages", headers=window.headers("main"), json=window.body(window.wire()))
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_a_turn_held_behind_other_work_opens_its_stream(served, monkeypatch):
    """Claude Code hangs up after 300 silent seconds and sends the turn again."""
    client, _prompts, _sessions, replies = served
    replies += [DONE, DONE, DONE]
    window = ClaudeCode(client)
    window.say("Fix the failing tests.")
    window.turn()
    _held(monkeypatch, 0.5)
    window.say("Go on.")
    events = _events(window, client)
    assert events[0]["type"] == "message_start"
    thinking = [e["delta"]["thinking"] for e in events if e.get("delta", {}).get("type") == "thinking_delta"]
    # Ticks Claude Code counts as life, then the answer as if nothing had happened.
    assert thinking[:3] == ["", "", ""] and "".join(thinking) == "All green."
    assert [block["type"] for block in window.turn()] == ["thinking", "text"]


@pytest.mark.parametrize("opening", ["Write it.</think>I write the file.", "Write it.</think>", "</think>"])
@pytest.mark.parametrize("line", ["total = total + 1\n", "a &lt;&lt; 1\n"], ids=["leaves", "waits"])
def test_a_long_file_is_not_written_in_silence(served, monkeypatch, opening, line):
    """A file leaves while it is written. One in escaped letters waits for its
    end, which tells whether they are meant. Claude Code must hear something
    meanwhile, or it hangs up and asks for the file again."""
    client, *_ = served
    file = line * 120
    calls = _call("Bash", command="ls", description="Look") + _call("Edit", file_path="/p/a.py", old_string="a", new_string=file)
    answer = _make_stub_generation([], lambda *_: opening + calls)

    def slowly(state, prompt, *, token_callback, **kwargs):
        def in_pieces(ids):
            for at in range(0, len(ids), 24):
                token_callback(ids[at : at + 24])
                time.sleep(0.01)

        return answer(state, prompt, token_callback=in_pieces, **kwargs)

    monkeypatch.setattr(oa, "_run_generation", slowly)
    monkeypatch.setattr(oa, "SSE_KEEPALIVE_DEFAULT_INTERVAL_S", 0.05)
    window = ClaudeCode(client)
    window.say("Write the file.")
    deltas = [event["delta"] for event in _events(window, client) if event["type"] == "content_block_delta"]
    ticks = [delta for delta in deltas if not (delta.get("text") or delta.get("thinking") or delta.get("partial_json"))]
    pieces = [delta for delta in deltas if delta.get("partial_json")]
    assert len(ticks if "&" in line else pieces) >= 3, deltas[:5]
    written = window.turn()[-1]
    assert (written["name"], written["input"]["new_string"]) == ("Edit", file.replace("&lt;", "<"))


@pytest.mark.parametrize(
    ("said", "kept"),
    [
        ("Think.</think>The first shelf holds", ("text", "The first shelf holds")),
        ("Think about the shel", ("thinking", "Think about the shel")),
        ("", None),
    ],
)
def test_an_answer_the_memory_ends_keeps_its_text(served, monkeypatch, said, kept):
    """On an error Claude Code throws the text away and stops. At a token limit it goes on."""
    client, *_ = served
    answer = _make_stub_generation([], lambda *_: said)

    def cut(state, prompt, **kwargs):
        written = answer(state, prompt, **kwargs)["completion_tokens"] if said else 0
        raise oa._v3_memory_stop_http_exception(
            state,
            {"reason": "qwen4_cache_growth_refused"},
            request_id="r",
            prompt_tokens=len(prompt),
            completion_tokens=written,
        )

    monkeypatch.setattr(oa, "_run_generation", cut)
    window = ClaudeCode(client)
    window.say("Tell me about the shelves.")
    events = _events(window, client)
    if kept is None:  # nothing to keep: asking again is right
        assert events[-1]["type"] == "error" and "ran out of memory" in events[-1]["error"]["message"]
        return
    assert [event["type"] for event in events[-3:]] == ["content_block_stop", "message_delta", "message_stop"]
    assert events[-2]["delta"]["stop_reason"] == "max_tokens"
    assert events[-2]["usage"]["input_tokens"] > 1_000 and events[-2]["usage"]["output_tokens"] > 0
    field, text = kept
    assert "".join(e["delta"].get(field, "") for e in events if e["type"] == "content_block_delta") == text


def test_a_refusal_after_the_stream_opened_is_an_error_event(served, monkeypatch):
    client, _prompts, _sessions, replies = served
    replies += [DONE]
    window = ClaudeCode(client)
    window.say("Fix the failing tests.")
    window.turn()
    _held(monkeypatch, 0.3)

    def refuse(*_args, **_kwargs):
        raise _refusal(retry_when="after_in_flight_requests_finish")

    monkeypatch.setattr(oa, "_reject_memory_short_before_stream", refuse)
    window.say("Go on.")
    last = _events(window, client)[-1]
    assert (last["type"], last["error"]["message"]) == ("error", "insufficient memory: 3.1 GiB over.")


def test_a_client_that_leaves_while_held_takes_its_request_along():
    async def leave() -> bool:
        pending = asyncio.ensure_future(asyncio.sleep(60))
        stream = oa._openai_sse_once_ready(pending)
        assert await anext(stream) == oa.SSE_KEEPALIVE_COMMENT
        await stream.aclose()
        await asyncio.wait({pending}, timeout=1)
        return pending.cancelled()

    assert asyncio.run(leave())
