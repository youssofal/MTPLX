"""Cache hit, miss and restore on a running server, proven from its own request log.

    python -m mtplx.engine.tools.cache_proof <base-url> <out-dir> [--request-log FILE] [--model ID]
                                             [--long 16384,65536] [--peers WINDOW_DIR] [--label NAME]
    python -m mtplx.engine.tools.cache_proof --table <window folder>

As a launcher cell (``x:<this file>``) it is given the server's address and a
folder of its own, and reads the request log, the model id and the arm from
the cell's environment (``N4_REQUEST_LOG``, ``N4_MODEL_ID``, ``N4_ARM``); the
window's folder is its folder's grandparent. ``CACHEPROOF_LONG`` in the
launcher's environment sets the long prompt sizes.

Each case sends what a client sends and is judged by the row the server wrote
for each request (``cache_source``, ``cached_tokens``, ``ssd_cache_hit``,
``native_rounds``, ``compiled_verify``):

* ``ram``: a conversation's first turn reads its prompt cold; its second turn
  is a memory hit;
* ``ssd``: the memory bank is cleared once the SSD write has finished, and the
  next turn restores from the SSD;
* ``short``: restored turns whose new part is under 100 tokens, from memory and
  from the SSD;
* ``long``: a 16K-token prompt cold (more sizes with ``--long``), then its
  follow-up from memory;
* ``alternate``: two conversations take turns, with a title request between
  turns (one the model answers, one in OpenCode's form, which the server
  answers itself); each conversation's next turn is a memory hit; then both
  send their next turn at the same moment, and both are memory hits;
* ``tools``: a turn offered a tool, then the tool's result as the next turn: a
  memory hit;
* ``image``: a turn with a screenshot, then a follow-up: a memory hit that
  covers the image (a pack without a vision tower is reported as such);
* ``thinking``: a turn with reasoning on, then its follow-up: at least the first
  turn's prompt is reused;
* ``restart``: every conversation an earlier arm of the window saved. This
  server is a new process, so the next turn restores from the SSD, and it must
  give the saving arm's own answer to the same request: the cross-restore
  (saved with the new kernels off and restored with them on, or the reverse,
  when the arms differ so). The arms must share one SSD folder
  (``--envs ARM MTPLX_SSD_SESSION_CACHE_DIR=<dir> --`` on each); when they do
  not, the case says so.

For every request its verify rounds are counted by where they ran: on the
compiled lane, and replayed by the engine, with every other round's reason by
name (a reason such as ``recording``, owed once per shape, is counted and is
not a fault). Results go to ``<out-dir>/cache-proof.json`` and
``cache-proof.md``; the conversation saved for later arms to ``saved.json``.
Only the standard library is used.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

#: Why the engine let MLX serve a round by design (``mtplx/engine/site.py``):
#: while it made a program for a new shape (owed once per shape), a request's
#: first round whose state arrives as strided views of the prefill's buffers,
#: a state bank still held by the turn before (MLX copies it), and the first
#: dispatch of a process, which proves the lane. None is a fault.
OWED = frozenset(
    {
        "warming",
        "key_new",
        "recording",
        "verifying",
        "sealing",
        "request_start",
        "resting",
        "strided_inputs",
        "state_shared",
        "not_offered",
    }
)
#: Rounds that ran no compiled verify forward (``_native_rounds`` in
#: ``mtplx/server/openai.py``); the compiled bank's own eager rounds are read
#: from its ``fallback_reasons`` and ``uncompiled_rounds``.
NO_LANE = frozenset({"no_compiled_lane", "copy_round"})
#: A verify window narrower than the fixed-width step (the bank's ``fixed_m4_short_window``): the bank runs it on
#: the family's own capture route by design, as an answer's last rounds do when fewer rows remain than the step
#: verifies (two a request on every tiny shape, 17 Nov). Counted and shown; more than ``END_SHORT_WINDOWS`` in one
#: request is a fault, since those are then not the answer's end.
SHORT_WINDOW = "fixed_m4_short_window"
END_SHORT_WINDOWS = 2
SHORT_TURN_TOKENS = 100
SSD_WAIT_S = 90.0
ROW_WAIT_S = 20.0
FOLLOW_UP = (
    "Now list the names of eight functions or classes defined in the source text above, one per line, "
    "each followed by one sentence on what it does."
)
#: A title request as a chat client's title agent sends it, beside the user's
#: conversation: the model answers it.
MODEL_TITLE_SYSTEM = "Create a concise title of three to five words for the conversation below. Reply with the title only."
#: OpenCode 1.x's title agent; the server answers it without the model.
OPENCODE_TITLE_SYSTEM = (
    "You are a title generator. You output ONLY a thread title. Generate a brief title for the conversation. "
    "Never use tools."
)
READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file from the project and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path relative to the project root."}},
            "required": ["path"],
        },
    },
}
NO_ANSWER = {"content": "", "reasoning": "", "tool_calls": [], "sha": None}


# -- the server -------------------------------------------------------------


class Server:
    """One server under test: its address, its model id and its request log."""

    def __init__(self, base: str, request_log: Path, model: str | None = None) -> None:
        self.base = base.rstrip("/")
        self.request_log = Path(request_log)
        self.model = model or self._served_model()

    def _call(self, path: str, body: dict | None = None, timeout: float = 900.0) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8") or "{}")

    def _served_model(self) -> str:
        models = self._call("/v1/models").get("data") or []
        if not models:
            raise RuntimeError("the server lists no model")
        return str(models[0]["id"])

    def ssd(self) -> dict:
        try:
            return self._call("/admin/cache/ssd")
        except (OSError, ValueError) as error:
            return {"enabled": False, "error": f"{type(error).__name__}: {error}"}

    def ssd_writes(self) -> int:
        """Writes the SSD tier has finished since the server started."""

        return int(self.ssd().get("writes_completed") or 0)

    def clear_memory(self) -> dict:
        """Drop the in-memory bank; the SSD tier keeps what it holds."""

        return self._call("/admin/cache/clear", {})

    def wait_ssd_written(self, completed_before: int) -> dict:
        """Wait until the SSD writer has finished a write since
        ``completed_before`` (read before the turn was sent) and has stayed
        idle, with nothing newly queued, for two seconds: the server encodes a
        turn's state in its idle time after the answer, and a clear cancels
        writes still queued."""

        started = time.time()
        stats: dict = {}
        stable, last = 0, None
        while time.time() - started < SSD_WAIT_S:
            stats = self.ssd()
            if not stats.get("enabled"):
                return {"written": False, "why": "the SSD cache is off on this server"}
            idle = int(stats.get("writer_queue_depth") or 0) == 0 and int(stats.get("writer_backlog_bytes") or 0) == 0
            counts = (int(stats.get("writes_enqueued") or 0), int(stats.get("writes_completed") or 0))
            stable = stable + 1 if idle and counts == last else 0
            last = counts
            if counts[1] > completed_before and stable >= 4:
                return {"written": True, "waited_s": round(time.time() - started, 2), "writes_completed": counts[1],
                        "entries": stats.get("entries")}
            time.sleep(0.5)
        skipped = {k: v for k, v in stats.items() if k.startswith("skipped_") and v}
        return {"written": False, "why": f"no finished SSD write within {SSD_WAIT_S:.0f} s (skips: {skipped or 'none'})"}

    def chat(self, body: dict) -> tuple[dict, dict]:
        """Send one request; its response and the row the server logged for it."""

        offset = self.request_log.stat().st_size if self.request_log.exists() else 0
        sent = time.time()
        response = self._call("/v1/chat/completions", {**body, "model": self.model, "stream": False})
        return response, self._row(str(response.get("id") or ""), offset, sent)

    def _row(self, request_id: str, offset: int, sent: float) -> dict:
        deadline = time.time() + ROW_WAIT_S
        while True:
            rows = _rows_after(self.request_log, offset)
            for row in rows:
                if request_id and row.get("request_id") == request_id:
                    return row
            if time.time() > deadline:
                # A server that names its rows otherwise: the first row of a
                # user request logged after this one was sent.
                later = [r for r in rows if not r.get("warmup") and float(r.get("logged_at_s") or 0) >= sent]
                return later[0] if later else {}
            time.sleep(0.25)


def _rows_after(path: Path, offset: int) -> list[dict]:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        handle.seek(offset)
        text = handle.read().decode("utf-8", "replace")
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a line still being written
    return rows


# -- what one request did ---------------------------------------------------


def answer_of(response: dict) -> dict:
    """The answer's text, reasoning and tool calls, and one hash of all three."""

    message = ((response.get("choices") or [{}])[0] or {}).get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    calls = message.get("tool_calls") or []
    digest = hashlib.sha256(json.dumps([content, reasoning, calls], sort_keys=True).encode("utf-8")).hexdigest()
    return {"content": content, "reasoning": reasoning, "tool_calls": calls, "sha": digest[:16]}


def rounds_of(row: dict) -> dict:
    """Where the request's verify rounds ran, from its row.

    ``lane``: rounds on the compiled verify lane (every round but those that
    ran no compiled forward, ``off_lane`` by reason); ``engine``: rounds the
    engine replayed; ``owed``: rounds MLX served by design (``OWED``);
    ``other``: every remaining reason, by name; ``short_windows``: rounds whose
    window was narrower than the fixed-width step (``SHORT_WINDOW``), which the
    bank runs on the family's own capture route by design.
    """

    native = row.get("native_rounds")
    if not isinstance(native, dict):
        return {"reported": False, "rounds": int(row.get("verify_calls") or 0)}
    total = int(native.get("rounds") or 0)
    reasons = {str(k): int(v or 0) for k, v in (native.get("mlx_reasons") or {}).items()}
    off_lane = {k: v for k, v in reasons.items() if k in NO_LANE}
    bank = row.get("compiled_verify") if isinstance(row.get("compiled_verify"), dict) else {}
    for source in ("fallback_reasons", "uncompiled_rounds"):
        for reason, count in (bank.get(source) or {}).items():
            if int(count or 0):
                off_lane[str(reason)] = off_lane.get(str(reason), 0) + int(count)
    short_windows = off_lane.pop(SHORT_WINDOW, 0)
    owed = sum(v for k, v in reasons.items() if k in OWED)
    other = {k: v for k, v in reasons.items() if k not in OWED and k not in off_lane and k != SHORT_WINDOW}
    return {
        "reported": True,
        "rounds": total,
        "lane": total - sum(off_lane.values()) - short_windows,
        "engine": int(native.get("native") or 0),
        "owed": owed,
        "off_lane": off_lane,
        "short_windows": short_windows,
        "other": other,
        "engine_state": str(native.get("engine") or ""),
    }


def cache_of(row: dict) -> dict:
    return {
        "prompt_tokens": int(row.get("prompt_tokens") or 0),
        "cached_tokens": int(row.get("cached_tokens") or 0),
        "new_tokens": int(row.get("new_prefill_tokens") or 0),
        "source": str(row.get("cache_source") or "none"),
        "ssd_hit": bool(row.get("ssd_cache_hit")),
        "ssd_cached_tokens": int(row.get("ssd_cached_tokens") or 0),
        "miss_reason": row.get("cache_miss_reason"),
        "ttft_s": row.get("ttft_s"),
        "decode_tok_s": row.get("decode_tok_s"),
        "completion_tokens": int(row.get("completion_tokens") or 0),
        "title_fast_path": bool(row.get("opencode_title_fast_path")),
    }


def judge(step: dict, expect: str, *, reuse_at_least: int = 0) -> dict:
    """One request against what it should have done.

    ``expect``: ``miss`` (read cold), ``ram`` (a memory hit), ``ssd`` (an SSD
    restore), ``restored`` (either), ``reuse`` (anything reusing at least
    ``reuse_at_least`` tokens) or ``none`` (no cache claim: a title)."""

    cache, rounds = step["cache"], step["rounds"]
    faults: list[str] = []
    source = cache["source"]
    if not step.get("row_found"):
        faults.append("no request-log row found for this request")
    elif expect == "miss" and (source != "none" or cache["cached_tokens"]):
        faults.append(f"read from {source} ({cache['cached_tokens']} tokens), expected a cold read")
    elif expect == "ram" and source != "ram":
        faults.append(f"cache source {source}, expected a memory hit (miss reason {cache['miss_reason']})")
    elif expect == "ssd" and (source != "ssd" or not cache["ssd_hit"]):
        faults.append(f"cache source {source}, expected an SSD restore (miss reason {cache['miss_reason']})")
    elif expect == "restored" and source not in ("ram", "ssd"):
        faults.append(f"cache source {source}, expected a restore (miss reason {cache['miss_reason']})")
    if step.get("row_found") and expect in ("ram", "ssd", "restored", "reuse") and cache["cached_tokens"] < reuse_at_least:
        faults.append(f"reused {cache['cached_tokens']} tokens, expected at least {reuse_at_least}")
    if rounds.get("reported") and rounds["rounds"]:
        if rounds["off_lane"]:
            faults.append(f"rounds off the compiled lane: {rounds['off_lane']}")
        if rounds.get("short_windows", 0) > END_SHORT_WINDOWS:
            faults.append(
                f"{rounds['short_windows']} rounds narrower than the fixed-width step "
                f"(an answer's end makes at most {END_SHORT_WINDOWS})"
            )
        if rounds["engine_state"] == "on":
            if rounds["other"]:
                faults.append(f"rounds the engine did not replay: {rounds['other']}")
            if rounds["engine"] == 0 and rounds["rounds"] > rounds["owed"]:
                faults.append("no round replayed by the engine")
    return {"expect": expect, "ok": not faults, "faults": faults}


# -- prompts -----------------------------------------------------------------


def source_text(key: str, approx_chars: int) -> str:
    """A deterministic module of small functions about ``approx_chars`` long:
    what a coding agent reads, different for every ``key``."""

    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    verbs = ("load", "parse", "merge", "score", "render", "index", "split", "flush", "check", "route")
    nouns = ("record", "session", "token", "window", "ledger", "frame", "packet", "bucket", "layer", "queue")
    parts = [f"# module {key}\nfrom __future__ import annotations\n\n"]
    size, n = len(parts[0]), 0
    while size < approx_chars:
        verb, noun = verbs[(seed + n) % len(verbs)], nouns[(seed // 7 + 3 * n) % len(nouns)]
        block = (
            f"def {verb}_{noun}_{n}(items: list[int], limit: int = {16 + (seed + n) % 97}) -> list[int]:\n"
            f'    """{verb.capitalize()} each {noun} up to the limit and keep the ones that pass."""\n'
            f"    kept = []\n"
            f"    for index, value in enumerate(items):\n"
            f"        if index >= limit:\n"
            f"            break\n"
            f"        if (value * {3 + n % 11} + index) % {5 + n % 7} != 0:\n"
            f"            kept.append(value + {n})\n"
            f"    return kept\n\n\n"
        )
        parts.append(block)
        size += len(block)
        n += 1
    return "".join(parts)


def body(messages: list[dict], *, seed: int, max_tokens: int, thinking: bool = False, tools: list | None = None) -> dict:
    """A chat request at the server's own sampler for the family (none is
    sent), with an explicit seed so every arm draws the same answer."""

    request: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens, "seed": seed}
    if not thinking:
        request["chat_template_kwargs"] = {"enable_thinking": False}
        request["enable_thinking"] = False
    if tools:
        request["tools"] = tools
    return request


def next_messages(messages: list[dict], answer: dict | None, user: str) -> list[dict]:
    answer = answer or NO_ANSWER
    assistant: dict[str, Any] = {"role": "assistant", "content": answer["content"]}
    if answer["tool_calls"]:
        assistant["tool_calls"] = answer["tool_calls"]
    return [*messages, assistant, {"role": "user", "content": user}]


def title_messages(kind: str, first_user: str) -> list[dict]:
    system = OPENCODE_TITLE_SYSTEM if kind == "opencode" else MODEL_TITLE_SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": first_user[:2000]}]


def screenshot_png(width: int = 160, height: int = 96) -> bytes:
    """A small screenshot-like picture (stripes, one red block), as a PNG."""

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            if 24 < x < 80 and 16 < y < 48:
                raw += bytes((220, 60, 40))
            else:
                raw += bytes((30, 90, 200)) if (x // 16 + y // 16) % 2 else bytes((240, 240, 235))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def image_messages(session: str) -> list[dict]:
    url = "data:image/png;base64," + base64.b64encode(screenshot_png()).decode("ascii")
    return [
        {"role": "system", "content": f"You are a careful assistant. Session {session}."},
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this screenshot, then say which part of it looks like a button."},
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ]


# -- the cases ----------------------------------------------------------------


class Proof:
    """The cases against one server; every request is kept with its row.

    Conversations are salted with ``salt`` (the window and the boot), so no
    two arms of a window share one by accident; the restart case shares one
    on purpose."""

    def __init__(self, server: Server, salt: str, *, max_tokens: int = 256) -> None:
        self.server = server
        self.salt = salt
        self.max_tokens = max_tokens
        self.chars_per_token = 3.6
        self.steps: list[dict] = []
        self.cases: dict[str, dict] = {}
        self._lock = threading.Lock()

    def opening(self, key: str, tokens: int) -> list[dict]:
        text = source_text(f"{self.salt}/{key}", int(tokens * self.chars_per_token))
        return [
            {"role": "system", "content": f"You are a careful coding assistant. Session {self.salt}/{key}."},
            {"role": "user", "content": f"Here is a source file.\n\n```python\n{text}```\n\nSummarize what it does in one paragraph."},
        ]

    def send(self, case: str, label: str, request: dict, expect: str, *, reuse_at_least: int = 0) -> dict:
        started = time.time()
        step: dict[str, Any] = {"case": case, "label": label, "body": request}
        try:
            response, row = self.server.chat(request)
            step.update(answer=answer_of(response), cache=cache_of(row), rounds=rounds_of(row), row_found=bool(row),
                        request_id=row.get("request_id") or response.get("id"))
        except (OSError, ValueError) as error:
            detail = f"{type(error).__name__}: {error}"
            if isinstance(error, urllib.error.HTTPError):
                detail += f" {error.read()[:300]!r}"
                step["http_status"] = error.code
            step.update(error=detail, answer=None, cache=cache_of({}), rounds={"reported": False}, row_found=False)
        step["wall_s"] = round(time.time() - started, 3)
        step["verdict"] = judge(step, expect, reuse_at_least=reuse_at_least)
        if step.get("error"):
            step["verdict"]["faults"].insert(0, step["error"])
            step["verdict"]["ok"] = False
        with self._lock:
            self.steps.append(step)
        return step

    def conclude(self, case: str, steps: list[dict], **facts: Any) -> None:
        faults = [f"{s['label']}: {f}" for s in steps for f in s["verdict"]["faults"]]
        self.cases[case] = {"ok": not faults and bool(steps), "faults": faults, "requests": len(steps), **facts}

    def calibrate(self) -> None:
        """Characters per token of this pack's tokenizer, from one cold read,
        so every size below is in the pack's own tokens."""

        messages = self.opening("calibrate", 600)
        step = self.send("calibrate", "calibrate", body(messages, seed=5, max_tokens=8), "miss")
        chars = sum(len(m["content"]) for m in messages)
        if step["cache"]["prompt_tokens"] > 100:
            self.chars_per_token = chars / step["cache"]["prompt_tokens"]

    def turn_after(self, case: str, label: str, messages: list[dict], previous: dict, user: str, seed: int,
                   expect: str, **options: Any) -> tuple[list[dict], dict]:
        messages = next_messages(messages, previous.get("answer"), user)
        step = self.send(case, label, body(messages, seed=seed, max_tokens=self.max_tokens, **options), expect,
                         reuse_at_least=previous["cache"]["prompt_tokens"])
        return messages, step

    def conversation(self, case: str, key: str, tokens: int, seed: int, **options: Any) -> tuple[list[dict], list[dict]]:
        """A cold first turn and a second turn from memory."""

        messages = self.opening(key, tokens)
        first = self.send(case, f"{key}-1", body(messages, seed=seed, max_tokens=self.max_tokens, **options), "miss")
        expect = "reuse" if options.get("thinking") else "ram"
        messages, second = self.turn_after(case, f"{key}-2", messages, first, FOLLOW_UP, seed + 1, expect, **options)
        return messages, [first, second]

    def through_ssd(self, case: str, label: str, messages: list[dict], previous: dict, user: str, seed: int,
                    writes_before: int) -> tuple[list[dict], dict, dict]:
        """The next turn after the SSD has the previous one and memory is cleared."""

        written = self.server.wait_ssd_written(writes_before)
        if written["written"]:
            self.server.clear_memory()
        messages, step = self.turn_after(case, label, messages, previous, user, seed, "ssd" if written["written"] else "restored")
        if not written["written"]:
            step["verdict"]["faults"].insert(0, written["why"])
            step["verdict"]["ok"] = False
        return messages, step, written

    def case_ram_ssd_short(self) -> None:
        writes = self.server.ssd_writes()
        messages, (first, second) = self.conversation("ram", "ram", 2000, 101)
        self.conclude("ram", [first, second], reuse_share=_share(second))
        messages, ssd, written = self.through_ssd(
            "ssd", "ram-3-from-ssd", messages, second, "Which two of these functions are the most alike, and why?", 103, writes)
        self.conclude("ssd", [ssd], written=written, reuse_share=_share(ssd))
        # Short restored turns: from memory, then from the SSD.
        writes = self.server.ssd_writes()
        messages, from_ram = self.turn_after("short", "short-from-ram", messages, ssd, "Thanks. And the second one?", 104, "ram")
        _, from_ssd, _ = self.through_ssd("short", "short-from-ssd", messages, from_ram, "Which of these is the slowest?", 105, writes)
        for step in (from_ram, from_ssd):
            if step["cache"]["new_tokens"] >= SHORT_TURN_TOKENS:
                step["verdict"]["faults"].append(f"{step['cache']['new_tokens']} new tokens: not a short turn")
                step["verdict"]["ok"] = False
        self.conclude("short", [from_ram, from_ssd], new_tokens=[from_ram["cache"]["new_tokens"], from_ssd["cache"]["new_tokens"]])

    def case_long(self, sizes: list[int]) -> None:
        steps = []
        for size in sizes:
            steps += self.conversation("long", f"long{size}", size, 200 + size % 97)[1]
        self.conclude("long", steps, sizes=sizes, prompt_tokens=[s["cache"]["prompt_tokens"] for s in steps[::2]])

    def case_alternate(self) -> None:
        a, b = self.opening("alt-a", 1500), self.opening("alt-b", 1500)
        a1 = self.send("alternate", "a-1", body(a, seed=301, max_tokens=self.max_tokens), "miss")
        titles = [self.send("alternate", "title-model-1", body(title_messages("model", a[1]["content"]), seed=9, max_tokens=24), "none")]
        b1 = self.send("alternate", "b-1", body(b, seed=302, max_tokens=self.max_tokens), "miss")
        titles.append(self.send("alternate", "title-opencode-1", body(title_messages("opencode", b[1]["content"]), seed=9, max_tokens=24), "none"))
        a, a2 = self.turn_after("alternate", "a-2", a, a1, FOLLOW_UP, 303, "ram")
        titles.append(self.send("alternate", "title-model-2", body(title_messages("model", a[1]["content"]), seed=10, max_tokens=24), "none"))
        b, b2 = self.turn_after("alternate", "b-2", b, b1, FOLLOW_UP, 304, "ram")
        # Both conversations' next turns at the same moment.
        together: dict[str, dict] = {}

        def turn(name: str, messages: list[dict], previous: dict, seed: int) -> None:
            together[name] = self.turn_after("alternate", f"{name}-3-together", messages, previous,
                                             "Which function would you test first?", seed, "restored")[1]

        threads = [threading.Thread(target=turn, args=("a", a, a2, 305)), threading.Thread(target=turn, args=("b", b, b2, 306))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        steps = [a1, b1, a2, b2, together["a"], together["b"]]
        self.conclude("alternate", steps + [t for t in titles if not t["verdict"]["ok"]],
                      title_fast_path=[t["cache"]["title_fast_path"] for t in titles])

    def case_tools(self) -> None:
        messages = self.opening("tools", 1200)
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\nThen read src/config.py with the tool and say what it sets."}
        first = self.send("tools", "tools-1", body(messages, seed=401, max_tokens=self.max_tokens, tools=[READ_FILE_TOOL]), "miss")
        calls = (first.get("answer") or NO_ANSWER)["tool_calls"]
        if calls:
            assistant = {"role": "assistant", "content": first["answer"]["content"], "tool_calls": calls}
            result = {"role": "tool", "tool_call_id": str(calls[0].get("id") or "call_0"),
                      "content": "DEBUG = False\nWORKERS = 4\nCACHE_DIR = '/var/cache/app'\n"}
            messages = [*messages, assistant, result]
        else:
            messages = next_messages(messages, first.get("answer"), "The file sets DEBUG = False and WORKERS = 4. Go on.")
        second = self.send("tools", "tools-2", body(messages, seed=402, max_tokens=self.max_tokens, tools=[READ_FILE_TOOL]),
                           "ram", reuse_at_least=first["cache"]["prompt_tokens"])
        self.conclude("tools", [first, second], tool_call_made=bool(calls))

    def case_image(self) -> None:
        messages = image_messages(f"{self.salt}/image")
        first = self.send("image", "image-1", body(messages, seed=701, max_tokens=self.max_tokens), "miss")
        if first.get("http_status") in (400, 415, 422):
            # A pack without a vision tower refuses the image: say so (Law 1
            # is the forge's to keep), never count it as a cache pass.
            self.cases["image"] = {"ok": None, "faults": [], "requests": 1,
                                   "note": f"the server refused the image: {first['error'][:200]}"}
            return
        messages, second = self.turn_after("image", "image-2", messages, first, "And what colour is the block?", 702, "ram")
        self.conclude("image", [first, second], reuse_share=_share(second))

    def case_thinking(self) -> None:
        _, steps = self.conversation("thinking", "thinking", 1500, 501, thinking=True)
        self.conclude("thinking", steps, reuse_share=_share(steps[1]))

    def save_for_later_arms(self) -> dict:
        """A conversation for the window's next arms: two turns with the SSD
        written, then this arm's own answer to the third turn (the answer a
        restoring arm must give), and the SSD written again."""

        messages, (first, second) = self.conversation("save", "saved", 2000, 601)
        third = body(next_messages(messages, second.get("answer"), "Rewrite the first function so it stops at the first failure."),
                     seed=603, max_tokens=self.max_tokens)
        writes = self.server.ssd_writes()
        reference = self.send("save", "saved-3", third, "ram", reuse_at_least=second["cache"]["prompt_tokens"])
        written = self.server.wait_ssd_written(writes)
        self.conclude("save", [first, second, reference], written=written)
        return {"body": third, "answer_sha": (reference.get("answer") or NO_ANSWER)["sha"], "written": written}

    def restore_earlier(self, saved: list[dict], ssd_dir: str) -> None:
        steps, facts = [], []
        for item in saved:
            shared = bool(ssd_dir) and item.get("ssd_dir") == ssd_dir
            step = self.send("restart", f"restart-of-{item['arm']}", item["body"], "ssd", reuse_at_least=1)
            sha = (step.get("answer") or NO_ANSWER)["sha"]
            same = sha is not None and sha == item.get("answer_sha")
            if not same:
                step["verdict"]["faults"].append(f"answer {sha} differs from {item['arm']}'s own {item.get('answer_sha')}")
            if not shared:
                step["verdict"]["faults"].append(
                    f"{item['arm']} saved into {item.get('ssd_dir')} and this server reads {ssd_dir}: give the arms one "
                    "SSD folder (--envs ARM MTPLX_SSD_SESSION_CACHE_DIR=<dir> --)")
            step["verdict"]["ok"] = not step["verdict"]["faults"]
            steps.append(step)
            facts.append({"saved_by": item["arm"], "same_answer": same, "shared_ssd": shared,
                          "source": step["cache"]["source"], "cached_tokens": step["cache"]["cached_tokens"]})
        if steps:
            self.conclude("restart", steps, restored=facts)
        else:
            self.cases["restart"] = {"ok": None, "faults": [], "requests": 0,
                                     "note": "no earlier arm of this window saved a conversation (needs a second arm)"}


def _share(step: dict) -> float | None:
    prompt = step["cache"]["prompt_tokens"]
    return round(step["cache"]["cached_tokens"] / prompt, 4) if prompt else None


# -- one arm -------------------------------------------------------------------


def run_arm(server: Server, out: Path, *, label: str, window: Path | None, long_sizes: list[int],
            max_tokens: int = 256, note: dict | None = None) -> dict:
    """Every case against ``server``; ``window`` is the folder whose earlier
    boots may have saved conversations for this one (None: no restart case)."""

    out.mkdir(parents=True, exist_ok=True)
    ssd = server.ssd()
    ssd_dir = str(ssd.get("dir") or "")
    proof = Proof(server, f"{window.name if window else 'solo'}/{label}", max_tokens=max_tokens)
    started = time.time()
    # First, while this new process holds nothing in memory.
    proof.restore_earlier(_saved_by_earlier_boots(window, out) if window else [], ssd_dir)
    proof.calibrate()
    proof.case_ram_ssd_short()
    proof.case_long(long_sizes)
    proof.case_alternate()
    proof.case_tools()
    proof.case_image()
    proof.case_thinking()
    saved = proof.save_for_later_arms()
    (out / "saved.json").write_text(json.dumps({"arm": label, "ssd_dir": ssd_dir, "note": note, **saved}, indent=1))
    result = {
        "arm": label,
        "model": server.model,
        "ssd": {k: ssd.get(k) for k in ("enabled", "restorable", "dir", "entries")},
        "note": note,
        "wall_s": round(time.time() - started, 1),
        "cases": proof.cases,
        "ok": all(case["ok"] is not False for case in proof.cases.values()),
        "steps": [_kept(step) for step in proof.steps],
    }
    (out / "cache-proof.json").write_text(json.dumps(result, indent=1))
    (out / "cache-proof.md").write_text(render_arm(result))
    return result


def _kept(step: dict) -> dict:
    kept = {k: v for k, v in step.items() if k not in ("body", "answer")}
    answer = step.get("answer")
    if answer:
        kept["answer"] = {"sha": answer["sha"], "chars": len(answer["content"]),
                          "reasoning_chars": len(answer["reasoning"]), "tool_calls": len(answer["tool_calls"])}
    return kept


def _saved_by_earlier_boots(window: Path, out: Path) -> list[dict]:
    """What the boots before this one saved (``NN-arm`` folders sort in boot
    order)."""

    mine = out.resolve().parent.name
    saved = []
    for boot in sorted(p for p in window.iterdir() if p.is_dir()):
        if boot.name >= mine:
            break
        for path in sorted(boot.glob("x-*/saved.json")):
            try:
                saved.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
    return saved


# -- tables ------------------------------------------------------------------

CASE_ORDER = ("restart", "ram", "ssd", "short", "long", "alternate", "tools", "image", "thinking", "save")


def _mark(case: dict | None) -> str:
    if case is None:
        return ""
    return "n/a" if case["ok"] is None else ("pass" if case["ok"] else "FAIL")


def render_arm(result: dict) -> str:
    lines = [f"# Cache proof: {result['arm']} ({result['model']})", "",
             f"SSD folder `{result['ssd'].get('dir')}` with {result['ssd'].get('entries')} entries at the start; "
             f"{result['wall_s']} s; **{'PASS' if result['ok'] else 'FAIL'}**.", "",
             "| case | verdict | requests | faults |", "|---|---|---:|---|"]
    for name in CASE_ORDER:
        case = result["cases"].get(name)
        if case is not None:
            lines.append(f"| {name} | {_mark(case)} | {case['requests']} | {'; '.join(case['faults'][:4]) or case.get('note', '')} |")
    lines += ["", "| request | cache | reused / prompt | new | rounds | compiled lane | engine | owed | other | answer |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for step in result["steps"]:
        cache, rounds = step["cache"], step["rounds"]
        if rounds.get("reported"):
            short = {SHORT_WINDOW: rounds["short_windows"]} if rounds.get("short_windows") else {}
            cells = (rounds["lane"], rounds["engine"], rounds["owed"], {**rounds["off_lane"], **rounds["other"], **short} or "")
        else:
            cells = ("?", "?", "?", "not reported")
        lines.append(f"| {step['label']} | {cache['source']} | {cache['cached_tokens']} / {cache['prompt_tokens']} | "
                     f"{cache['new_tokens']} | {rounds.get('rounds', 0)} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
                     f"{(step.get('answer') or {}).get('sha') or step.get('error', '')} |")
    return "\n".join(lines) + "\n"


def render_window(window: Path) -> str:
    results = []
    for path in sorted(window.glob("*/x-*/cache-proof.json")):
        try:
            results.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    lines = [f"# Cache proof, window {window.name}", "", "| arm | " + " | ".join(CASE_ORDER) + " | verdict |",
             "|---|" + "---|" * (len(CASE_ORDER) + 1)]
    for result in results:
        lines.append(f"| {result['arm']} | " + " | ".join(_mark(result["cases"].get(n)) for n in CASE_ORDER)
                     + f" | {'PASS' if result['ok'] else 'FAIL'} |")
    restored = [(r["arm"], fact) for r in results for fact in (r["cases"].get("restart") or {}).get("restored", [])]
    if restored:
        lines += ["", "Cross-restore: the same turn, saved by one arm and answered by another.", "",
                  "| saved by | answered by | restored from | reused | same answer | one SSD folder |", "|---|---|---|---:|---|---|"]
        for arm, fact in restored:
            lines.append(f"| {fact['saved_by']} | {arm} | {fact['source']} | {fact['cached_tokens']} | "
                         f"{'yes' if fact['same_answer'] else 'NO'} | {'yes' if fact['shared_ssd'] else 'NO'} |")
    return "\n".join(lines) + "\n"


# -- entry ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cache hit, miss and restore, proven from the request log.")
    parser.add_argument("base", nargs="?", help="the server's address")
    parser.add_argument("out", nargs="?", type=Path, help="a folder for the results")
    parser.add_argument("--table", type=Path, help="render the verdict of a finished window's folder")
    parser.add_argument("--request-log", type=Path, default=os.environ.get("N4_REQUEST_LOG"))
    parser.add_argument("--model", default=os.environ.get("N4_MODEL_ID"))
    parser.add_argument("--label", default=None, help="this arm's name (in a window: its boot folder)")
    parser.add_argument("--peers", type=Path, help="the folder whose earlier boots saved conversations")
    parser.add_argument("--long", default=os.environ.get("CACHEPROOF_LONG", "16384"), help="long prompt sizes, in tokens")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args(argv)
    if args.table:
        print(render_window(args.table))
        return 0
    if not args.base or args.out is None or args.request_log is None:
        parser.error("give the server's address, an output folder and the request log (or run as a launcher cell)")
    window = args.peers
    if window is None and os.environ.get("N4_REQUEST_LOG"):
        window = args.out.resolve().parent.parent  # <window>/<NN-arm>/x-<name>
    label = args.label or (args.out.resolve().parent.name if window else "solo")
    note = {k: os.environ[k] for k in ("N4_ARM", "N4_ENGINE", "N4_MODEL_ID") if k in os.environ}
    server = Server(args.base, args.request_log, args.model)
    result = run_arm(server, args.out, label=label, window=window, max_tokens=args.max_tokens,
                     long_sizes=[int(s) for s in str(args.long).split(",") if s.strip()], note=note)
    print(render_arm(result))
    if window is not None:
        print(render_window(window))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
