#!/usr/bin/env python3
"""Fail a build whose prompt, draft or check rounds leave the compiled engine.

Starts one server the way a user does, sends the requests people send, and reads the
server's own request log. One uncompiled prompt step, draft round or check round after
the ready line, or one decline counter that moved, fails the run and is named.

  fallback_gate.py --model PACK [--start app|serve|start] [--only chat,tool] [--json OUT]
      app: as the app starts it. serve: plain `mtplx serve`. start: as `mtplx start pi` does.
      The server's request log and flight record are written beside OUT.
  fallback_gate.py --log ~/.mtplx/logs/request-log-8000.jsonl --since EPOCH

The second form judges a server that already ran, for example the one the app started.
Needs only Python. Reads and prints numbers, never a prompt or an answer.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import runpy
import shlex
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

STEPS = ("long-answer", "chat", "second-turn", "other-script", "tool", "tool-loop", "picture", "long-8k", "long-30k", "keep", "kept", "copy", "agents", "stop")

# What the app's command builder sets for its chat and coding clients.
APP_ENV = {
    "MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE": "async_per_head",
    "MTPLX_SESSION_BLOCK_PREFIX_RESTORE": "1",
    "MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S": "30.0",
    "MTPLX_DYNAMIC_PAGED_KV_MAX_INITIAL_NEW_TOKENS": "4096",
    "MTPLX_OPENCODE_TOOL_HISTORY_LIVE_FRONTIER": "1",
    "MTPLX_SESSION_LIVE_FRONTIER_REFERENCE_RESTORE": "1",
    "MTPLX_SESSION_BANK_MAX_BYTES": "auto",
    "MTPLX_SESSION_BANK_PER_SESSION_BYTES": "auto",
    "MTPLX_MANAGED_CLIENT_CONTROLS": "app",
    "MTPLX_APP_PRESET_FLAGS": "scheduler-mode,batching-preset,adaptive-policy,batch-wait-ms",
}
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file and return its content.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                   "required": ["path"]}}}]


def argv_for(args: argparse.Namespace, model: str) -> list[str]:
    port = ["--port", str(args.port)]
    if args.start == "serve":
        return ["serve", "--model", model, *port, "--yes"]
    if args.start == "start":  # the server `mtplx start pi` would run, by its own word
        plan = subprocess.run([args.python, "-m", "mtplx.cli", "start", "pi", "--dry-run", "--json", "--yes", "--model", model, *port],
                              capture_output=True, text=True, cwd="/").stdout
        command = json.loads(plan)["pi"]["server_command"]
        return (shlex.split(command) if isinstance(command, str) else list(command))[1:]
    return ["serve", "--host", "127.0.0.1", *port, "--model", model, "--scheduler-mode", "serial",
            "--batching-preset", "latency", "--ssd-session-cache", "on", "--fan-mode", "default", "--yes",
            "--reasoning", "auto", "--preserve-thinking", "auto", "--no-stats-footer"]


def picture() -> str:
    """A red square on white, 336 by 336, as a data address."""
    side = 336
    rows = b"".join(b"\0" + b"".join(
        b"\xdc\x1e\x1e" if 80 <= x < 256 and 80 <= y < 256 else b"\xff\xff\xff" for x in range(side)) for y in range(side))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def ledger(lines: int, start: int = 0) -> str:
    """Plain, never repeating text: about 35 tokens a line on the packs we ship."""
    names = ("Ada", "Bruno", "Chen", "Dara", "Elif", "Farid", "Gita", "Hugo", "Ines", "Jonas")
    goods = ("copper wire", "roof tiles", "seed potatoes", "printer paper", "olive oil", "bicycle chains", "tea")
    return "\n".join(
        f"{i:05d}: {names[(i * 7) % 10]} sold {(i * 37) % 911 + 3} crates of {goods[(i * 5) % 7]} to {names[(i * 3 + 1) % 10]}"
        f" for {(i * 113) % 7919}.{i % 100:02d} on day {(i * 11) % 365}." for i in range(start, start + lines))


class Client:
    def __init__(self, port: int, timeout: float, key: str | None = None) -> None:
        self.port, self.timeout, self.model, self.settings = port, timeout, None, {}
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def get(self, path: str) -> dict:
        link = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            link.request("GET", path, headers=self.headers)
            return json.loads(link.getresponse().read())
        finally:
            link.close()

    def ask(self, session: str, messages: list, limit: int, tools: list | None = None, stop_after: int | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": limit, "stream": True,
                "stream_options": {"include_usage": True}, **self.settings}
        if tools:
            body["tools"] = tools
        link = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        text, calls, pieces, sent, finish = "", {}, [], time.time(), None
        try:
            link.request("POST", "/v1/chat/completions", json.dumps(body),
                         {**self.headers, "Content-Type": "application/json", "X-Session-Id": session})
            reply = link.getresponse()
            if reply.status != 200:
                raise SystemExit(f"the server answered {reply.status} to a {session} request: {reply.read(300)!r}")
            for raw in reply:
                if not raw.startswith(b"data: ") or raw.startswith(b"data: [DONE]"):
                    continue
                for choice in json.loads(raw[6:]).get("choices") or ():
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    said = delta.get("content") or ""
                    if said or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"):
                        pieces.append(time.time())
                    text += said
                    for part in delta.get("tool_calls") or ():
                        call = calls.setdefault(part.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        call["id"] = part.get("id") or call["id"]
                        call["name"] += (part.get("function") or {}).get("name") or ""
                        call["arguments"] += (part.get("function") or {}).get("arguments") or ""
                if stop_after and len(pieces) >= stop_after:
                    finish = "stopped by the client"
                    break
        finally:
            link.close()
        return {"text": text or "Done.", "calls": list(calls.values()), "sent": sent, "end": time.time(), "finish": finish,
                "first_s": round(pieces[0] - sent, 3) if pieces else None,
                "gap_ms": round(max((b - a for a, b in zip(pieces, pieces[1:])), default=0) * 1000)}


def user(text) -> dict:
    return {"role": "user", "content": text}


def session(client: Client, args: argparse.Namespace, picked: tuple[str, ...], steps: list) -> None:
    lock = threading.Lock()

    def ask(step: str, name: str, *rest, **more) -> dict:
        turn = client.ask(f"gate-{name}", *rest, **more)
        with lock:
            steps.append({"step": step, **{k: turn[k] for k in ("sent", "end", "first_s", "gap_ms", "finish")}})
        return turn

    if "long-answer" in picked:  # with --settle 0 the server was never idle: the sizes this chat grows through are the start's to prove
        ask("long-answer", "long", [user("Write a story of about 4,000 words about a lighthouse keeper and a storm.")], 5500)
    if "chat" in picked or "second-turn" in picked:
        talk = [user("Explain in about 150 words why the sky is blue and sunsets are red.")]
        turn = ask("chat", "chat", talk, 256)
        if "second-turn" in picked:
            talk += [{"role": "assistant", "content": turn["text"]}, user("Now say it to a child in three sentences.")]
            ask("second-turn", "chat", talk, 160)
    if "other-script" in picked:  # words outside the small draft vocabulary: these answers draft from the whole one
        talk = [user("请用中文写一篇约两百字的短文，介绍海边灯塔的守塔人和他的一天。")]
        turn = ask("other-script", "script", talk, 256)
        talk += [{"role": "assistant", "content": turn["text"]}, user("Теперь перескажи это по-русски тремя предложениями.")]
        ask("other-script-next", "script", talk, 160)
    if "tool" in picked:
        talk = [user("Use the read_file tool to read notes/today.txt. Then tell me what it says.")]
        turn = ask("tool", "tool", talk, 600, tools=TOOLS)
        if turn["calls"]:
            call = turn["calls"][0]
            talk += [{"role": "assistant", "content": "", "tool_calls": [{"id": call["id"] or "call_1", "type": "function",
                      "function": {"name": call["name"], "arguments": call["arguments"]}}]},
                     {"role": "tool", "tool_call_id": call["id"] or "call_1", "content": "Buy milk. Call Anna at noon. Water the plants."}]
            ask("tool-answer", "tool", talk, 400, tools=TOOLS)
    if "tool-loop" in picked:  # a coding agent: a long chat, then short results, no two of the same length
        talk = [user(ledger(130, 9000) + "\n\nI will send you short notes. Answer each with one word.")]
        for k in range(8):
            turn = ask("tool-loop", "loop", talk, 24)
            talk += [{"role": "assistant", "content": turn["text"]}, user("Next note." + " One more crate of tea." * k)]
    if "picture" in picked:
        talk = [user([{"type": "image_url", "image_url": {"url": picture()}},
                      {"type": "text", "text": "What shape and colour is in the picture? Two sentences."}])]
        turn = ask("picture", "picture", talk, 300)
        talk += [{"role": "assistant", "content": turn["text"]}, user("Which colour do you get if you mix it with yellow?")]
        ask("picture-second-turn", "picture", talk, 200)
    for step, lines in (("long-8k", 227), ("long-30k", 850)):
        if step in picked:
            ask(step, step, [user(ledger(lines, lines * 10) + "\n\nWho sold the most crates in the first ten lines? Think briefly.")], 256)
    kept = [user(ledger(1130, 120000) + "\n\nWho sold the most crates in the first ten lines? Think briefly.")]
    if "keep" in picked:  # a long chat the server puts on the SSD
        ask("keep", "kept", kept, 120)
        time.sleep(6)
    if "kept" in picked:  # it goes on; in a run of its own, on a server that was started since
        ask("kept", "kept", kept + [{"role": "assistant", "content": "Ada did."}, user("And who sold the fewest?")], 200)
    if "copy" in picked:
        ask("copy", "copy", [user("Repeat this list exactly, but write Bruno as Bram.\n\n" + ledger(24, 77000))], 700)
    if "agents" in picked:
        def agent(k: int) -> None:
            talk = [{"role": "system", "content": "You are a careful bookkeeper.\n" + ledger(120, 40000)},
                    user(ledger(60 + 20 * k, 50000 + 1000 * k) + "\n\nName the three oddest lines and say why.")]
            turn = ask("agents-1", f"agent-{k}", talk, 256)
            talk += [{"role": "assistant", "content": turn["text"]}, user("Pick the oddest one and explain it to a new colleague.")]
            ask("agents-2", f"agent-{k}", talk, 256)

        team = [threading.Thread(target=agent, args=(k,)) for k in range(args.agents)]
        [t.start() for t in team]
        [t.join() for t in team]
    if "stop" in picked:
        talk = [user("Write a long story about a lighthouse keeper.")]
        ask("stop", "stop", talk, 2000, stop_after=40)
        time.sleep(1)
        ask("stop-and-resend", "stop", [user("Write a short poem about a lighthouse keeper.")], 200)


def number(value) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


#: The check of the packs whose prompts MLX reads: Qwen 3.5 4B and 9B, 3.6 and 3.8 27B, Bonsai. The engine has no prompt step
#: for them. The table shows every piece and a line of its own the tokens. Every other pack has such a step and fails for one piece
#: the engine did not read; and a draft or a check outside the engine fails on every pack.
READ_BY_MLX = "qwen35.dense.verify"


def site_of(row: dict) -> str | None:
    """The engine's site that checked this answer's rounds. An answer of one word has none."""
    return ((row.get("compiled_verify") or {}).get("native_engine") or {}).get("site")


def judge(row: dict, by_mlx: bool = False) -> dict:
    """Uncompiled steps of one request-log row, by part, and every decline it counted.
    ``by_mlx``: the pack has no compiled prompt step (``READ_BY_MLX``)."""
    out = {}
    for part, native, total in (("prompt", "prefill_native_steps", "prefill_total_steps"),
                                ("draft", "draft_native_rounds", "draft_total_rounds"),
                                ("check", "verify_native_rounds", "verify_total_rounds"),
                                ("plain", "ar_native_rounds", "ar_total_rounds")):
        have = number(row.get(total))
        out[part] = [int(have - number(row.get(native))), int(have)]
    out["reasons"] = {k: int(v) for k, v in (row.get("decline_counters") or {}).items() if number(v)}
    out["unreported"] = [] if row.get("prefill_total_steps") is not None else ["prompt"]  # a stopped answer's row
    out["read_by_mlx"] = out["prompt"][0] if by_mlx else 0
    out["ok"] = not out["reasons"] and not any((out["prompt"][0] - out["read_by_mlx"], *(out[p][0] for p in ("draft", "check", "plain"))))
    return out


def prompts_by_mlx(pack: str, table: list[dict]) -> str | None:
    """The pack's own line about prompts that MLX reads by design; None where the engine has a prompt step."""
    read = sum(max(0, int(number(r["prompt_tokens"]) - number(r["reused"]))) for r in table if r["read_by_mlx"])
    return f"{pack}: prompt read by MLX (by design, {read:,} tokens)" if read else None


def read_rows(path: Path, since: float, offset: int = 0) -> list[dict]:
    rows = []
    if path.exists():
        with path.open("rb") as handle:
            handle.seek(offset if offset <= path.stat().st_size else 0)
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not row.get("warmup") and number(row.get("logged_at_s")) >= since and row.get("served_model_id"):
                    rows.append(row)
    return rows


def report(rows: list[dict], steps: list[dict]) -> tuple[list[dict], int]:
    table, bad, by_mlx = [], 0, any(site_of(row) == READ_BY_MLX for row in rows)
    for row in rows:
        at = number(row.get("logged_at_s"))
        near = [s for s in steps if s["sent"] <= at <= s["end"] + 5 and not s.get("used")]
        step = min(near, key=lambda s: abs(s["end"] - at)) if near else {}
        step["used"] = True
        verdict = judge(row, by_mlx)
        bad += not verdict["ok"]
        table.append({"step": step.get("step", "request"), "sent": step.get("sent"), "logged": at, "first_s": step.get("first_s") or row.get("ttft_s"), "gap_ms": step.get("gap_ms"),
                      "lane": row.get("scheduler_lane") or "alone", "drafter": row.get("generation_mode"),
                      "prompt_tokens": row.get("prompt_tokens"), "reused": row.get("cached_tokens"), "out": row.get("completion_tokens"),
                      "tok_s": round(number(row.get("decode_tok_s")), 1), "round_ms": (row.get("round_phases_ms") or {}).get("round"),
                      "pressure": row.get("thermal_pressure"), **verdict})
    print(f"{'step':22}{'prompt':>8}{'reused':>8}{'out':>6}{'first s':>9}{'tok/s':>7}{'gap ms':>8}   uncompiled of all: prompt, draft, check, plain")
    for r in table:
        parts = "  ".join("?" if p in r["unreported"] else f"{r[p][0]}/{r[p][1]}" for p in ("prompt", "draft", "check", "plain"))
        print(f"{r['step']:22}{r['prompt_tokens'] or 0:>8}{r['reused'] or 0:>8}{r['out'] or 0:>6}{r['first_s'] or 0:>9.2f}{r['tok_s']:>7}{r['gap_ms'] or 0:>8}   {parts}"
              + ("" if r["ok"] else "   " + ", ".join(f"{k}={v}" for k, v in sorted(r["reasons"].items()))))
    return table, bad


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--start", choices=("app", "serve", "start"), default="app")
    p.add_argument("--python", default=sys.executable, help="the Python whose mtplx is judged")
    p.add_argument("--port", type=int, default=18790)
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--only", help="comma list of " + ", ".join(STEPS) + "; or none")
    p.add_argument("--flag", action="append", default=[], help="one more server flag, repeat as needed")
    p.add_argument("--env", action="append", default=[], help="NAME=VALUE for the server, repeat as needed")
    p.add_argument("--ask", action="append", default=[], help="NAME=VALUE in every request, for example temperature=0")
    p.add_argument("--settle", type=float, default=0, help="seconds between the ready line and the first request; "
                   "below 0: until the idle server has rehearsed all it wants, at most that many seconds")
    p.add_argument("--boot-s", type=float, default=300)
    p.add_argument("--timeout", type=float, default=240)
    p.add_argument("--json", type=Path)
    p.add_argument("--server-log", type=Path)
    p.add_argument("--note-kernels", type=Path, help="also write down every kernel's text, for record_kernel_texts.py pack")
    p.add_argument("--log", type=Path, help="judge an existing request log instead of starting a server")
    p.add_argument("--since", type=float, default=0)
    args = p.parse_args()
    if args.log:
        table, bad = report(read_rows(args.log.expanduser(), args.since), [])
        if args.json:
            args.json.write_text(json.dumps({"log": str(args.log), "rows": table}, indent=1))
        print("PASS" if table and not bad else f"FAIL: {bad} of {len(table)} requests left the compiled engine" if table else "FAIL: no request in the log")
        return 0 if table and not bad else 1
    if not args.model:
        p.error("--model or --log")
    picked = () if args.only == "none" else tuple(args.only.split(",")) if args.only else STEPS
    if unknown := set(picked) - set(STEPS):
        p.error(f"unknown step {sorted(unknown)}")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            p.error(f"port {args.port} is in use")
    drop = re.compile(r"^(MTPLX_|DYLD_)|^(PYTHONPATH|PYTHONHOME|VIRTUAL_ENV)$")
    env = {k: v for k, v in os.environ.items() if not drop.search(k)}
    env.update(APP_ENV if args.start == "app" else {})
    env.update(dict(pair.split("=", 1) for pair in args.env))
    if args.note_kernels:
        env.update(runpy.run_path(str(Path(__file__).resolve().with_name("record_kernel_texts.py")))["environment"](args.note_kernels))
    command = [args.python, "-m", "mtplx.cli", *argv_for(args, os.path.expanduser(args.model)), *args.flag]
    # Its logs stand beside its result, never among the user's own.
    folder = (args.json or args.server_log or Path(tempfile.mkdtemp()) / "gate.json").expanduser().resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    for name, file in (("MTPLX_REQUEST_LOG_JSONL", "request-log"), ("MTPLX_FLIGHT_RECORDER", "flight")):
        env.setdefault(name, str(folder / f"{file}-{args.port}.jsonl"))
    log = Path(env["MTPLX_REQUEST_LOG_JSONL"])
    offset = log.stat().st_size if log.exists() else 0
    sink = args.server_log.open("w") if args.server_log else subprocess.DEVNULL
    began = time.time()
    server = subprocess.Popen(command, env=env, stdout=sink, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd="/", start_new_session=False)
    key = command[command.index("--api-key") + 1] if "--api-key" in command else None
    client, steps, ready, whole, plan = Client(args.port, args.timeout, key), [], None, False, {}

    def verdict() -> int:
        table, bad = report(read_rows(log, ready, offset), steps)
        missing = sorted({s["step"] for s in steps} - {r["step"] for r in table})
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps({"command": command[1:], "ready_s": round(ready - began, 1), "settle_s": args.settle,
                                             "whole": whole, "rows": table, "steps_without_a_row": missing,
                                             "plan_before_the_first_request": plan.get("steps")}, indent=1))
        if not whole:
            print("FAIL: cut short, what is above is all that ran")
        if missing:
            print("FAIL: no log row for " + ", ".join(missing))
        if bad:
            print(f"FAIL: {bad} of {len(table)} requests left the compiled engine")
        if line := prompts_by_mlx(Path(args.model or args.log).name, table):
            print(line)
        if whole and not bad and not missing:
            print(f"PASS: {len(table)} requests, every round compiled")
            return 0
        return 1

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        while True:
            try:
                if client.get("/health").get("ok"):
                    break
            except (OSError, ValueError, http.client.HTTPException):
                pass
            if server.poll() is not None or time.time() - began > args.boot_s:
                print("FAIL: the server did not come up")
                return 1
            time.sleep(0.25)
        ready = time.time()
        client.model = client.get("/v1/models")["data"][0]["id"]
        client.settings = {name: json.loads(value) for name, value in (pair.split("=", 1) for pair in args.ask)}
        print(f"ready after {ready - began:.1f} s: {client.model}, started as {args.start}", flush=True)
        time.sleep(max(args.settle, 0))
        while time.time() - ready < -args.settle and server.poll() is None:
            plan = (client.get("/health").get("warmup") or {}).get("background") or {}
            if plan.get("state") not in (None, "pending", "running"):
                break
            time.sleep(1)
        if plan:
            done = [s for s in plan["steps"] if s["state"] not in ("pending", "running", "waiting_idle", "yielded")]
            print(f"idle for {time.time() - ready:.0f} s: {len(done)} of {len(plan['steps'])} steps of the plan done, "
                  f"up to {max((s.get('rows') or 0 for s in done), default=0)} rows", flush=True)
        session(client, args, picked, steps)
        time.sleep(1.5)  # the last row reaches the log
        whole = True
    finally:
        result = verdict() if ready else 1
        sys.stdout.flush()
        for sig, wait in ((signal.SIGINT, 25), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            if server.poll() is None:
                server.send_signal(sig)
                try:
                    server.wait(wait)
                except subprocess.TimeoutExpired:
                    continue
    return result


if __name__ == "__main__":
    raise SystemExit(main())
