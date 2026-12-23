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

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi import HTTPException
from fastapi.testclient import TestClient

from mtplx.server import openai as oa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_w3a_server_e2e import _build_synthetic_state, _make_stub_generation  # noqa: E402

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
]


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
            self.messages.append({"role": "assistant", "content": blocks})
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
TEST = "Check it.</think>" + _call("Bash", command="python3 -m unittest -q", description="Run the tests")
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


def _new_tokens(before: list[int], after: list[int]) -> int:
    """Tokens of ``after`` past ``before``, which it must start with."""
    assert after[: len(before)] == before, "the turn would read its history again"
    return len(after) - len(before)


@pytest.mark.parametrize("labels", [True, False], ids=["terminal", "claude-app"])
def test_every_turn_only_adds_to_the_prompt_before_it(served, labels):
    client, prompts, sessions, replies = served
    window = ClaudeCode(client, labels=labels)
    replies += [READ, EDIT, TEST, DONE, DONE, DONE]

    window.say("Fix the failing tests.")
    assert [b["type"] for b in window.turn()] == ["thinking", "text", "tool_use"]
    window.result("1\tdef available(a, b):\n2\t    return a + b\n" * 20)
    window.turn()
    window.result("The file /p/ledger.py has been updated.")
    window.turn()
    window.result("Exit code 1\nFAILED (failures=1)", is_error=True)
    window.turn()
    window.say("Thanks. Anything else?")
    window.turn()
    window.messages.append({"role": "system", "content": "# claudeMd\nA note that arrived in the middle."})
    window.say("Go on.")
    window.turn()

    for before, after in zip(prompts, prompts[1:]):
        assert 0 < _new_tokens(before, after) < 1_500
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
        ({"retry_when": "after_in_flight_requests_finish", "prompt_tokens": 212_345}, 507),
        ({"retry_when": "after_other_apps_free_memory", "prompt_tokens": 212_345}, 507),
    ],
)
def test_a_conversation_the_mac_cannot_hold_asks_claude_code_to_compact(served, monkeypatch, memory, status, stream):
    client, *_ = served

    def refuse(*_args, **_kwargs):
        raise _refusal(**memory)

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
