"""Real client turns through the whole server, in one process, on a tiny pack.

Run as a script in its own process (``test_e2e_server_tiny.py`` does that), so
the server gets what a user's server gets: the argv and environment the tree's
own ``mtplx serve`` resolves for the pack, a scratch HOME, and nothing else
exported. No port is opened: requests go through the application in process.

    python -P server_scenarios.py --pack <tiny pack> --work <dir> --engine 0|auto|shadow
                                  [--executor native|stand_in] [--phase 1|2] --out result.json

The pack is a tiny random Flash-Next whose config carries a harness marker;
the fixed-M4 geometry predicate is told to admit it, which is the one thing
faked (the lane is otherwise stamped only for the measured 2560x48 geometry).

Every scenario records, per request: the text, the reasoning, the finish
reason, token counts, cache reuse, and the native engine's counters from that
request's own row of the request log. Two runs that differ only in --engine
must agree on everything but those counters.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

MARKER = "mtplx_tiny_harness"
TREE = Path(__file__).resolve().parents[2]
FILLER = " ".join(
    f"Record {n}: the {w} ledger lists entry {n * 7919 % 10007} under shelf {n % 23}."
    for n, w in enumerate(["north", "south", "east", "west", "upper", "lower", "inner", "outer"] * 6)
)
TOOLS = [{"type": "function", "function": {
    "name": "read_file",
    "description": "Read a UTF-8 text file from the project and return its contents.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]},
}}]


def clean_env(home: Path) -> dict[str, str]:
    home.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "LANG": "en_US.UTF-8",
        "PYTHONUNBUFFERED": "1",
        "MTPLX_CONFIG": str(home / ".mtplx" / "config.toml"),
    }
    for name in ("TMPDIR", "PYTHONPATH"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def _admit_tiny_pack(*, at_import: bool) -> None:
    """Make the fixed-M4 geometry predicate admit a config that carries the marker.

    In the server's process this must not import anything of ``mtplx`` itself:
    the model module binds mlx-lm's cache class when it is first imported, and
    the server swaps that class at startup, so an early import here would
    build the model with the wrong one. With ``at_import`` the predicate is
    wrapped at the moment the server itself first imports its module.
    """

    def wrap(module) -> None:
        original = module.is_qwen4_fixed_verify_config

        def admits(config):
            if isinstance(config, dict) and config.get(MARKER):
                return True
            return original(config)

        module.is_qwen4_fixed_verify_config = admits

    if not at_import:
        import mtplx.qwen4_fixed_verify as fixed

        wrap(fixed)
        return

    import importlib.abc
    import importlib.machinery

    target = "mtplx.qwen4_fixed_verify"

    class Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self._inner = inner

        def create_module(self, spec):
            return self._inner.create_module(spec)

        def exec_module(self, module):
            self._inner.exec_module(module)
            wrap(module)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target_module=None):
            if fullname != target:
                return None
            found = importlib.machinery.PathFinder.find_spec(fullname, path, target_module)
            if found is not None and found.loader is not None:
                found.loader = Loader(found.loader)
            return found

    sys.meta_path.insert(0, Finder())


def resolve_here(pack: Path) -> dict:
    """``mtplx serve`` for the pack, run to its dry-run payload (its own process)."""

    _admit_tiny_pack(at_import=False)
    import contextlib
    import io

    from mtplx import cli

    original = cli.cmd_serve_public

    def dry_run(args):
        args.dry_run = True
        args.json = True
        return original(args)

    cli.cmd_serve_public = dry_run
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = cli.main(["serve", "--model", str(pack), "--host", "127.0.0.1", "--port", "18499", "--yes"])
    text = out.getvalue()
    if rc != 0 or "{" not in text:
        raise SystemExit(f"mtplx serve resolution failed (rc {rc}):\n{text}")
    return json.loads(text[text.index("{"):])


def resolve(pack: Path) -> dict:
    """The server argv and environment the tree's ``mtplx serve`` resolves for the pack."""

    proc = subprocess.run(
        [sys.executable, "-P", str(Path(__file__).resolve()), "--resolve", "--pack", str(pack),
         "--work", ".", "--out", "-"],
        env=dict(os.environ), stdin=subprocess.DEVNULL, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"argv resolution failed (rc {proc.returncode}):\n{proc.stdout}{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class Session:
    def __init__(self, client, log_path: Path, model: str) -> None:
        self.client = client
        self.log_path = log_path
        self.model = model
        self.records: list[dict] = []

    def row(self, request_id: str) -> dict:
        for _attempt in range(80):
            if self.log_path.exists():
                for line in reversed(self.log_path.read_text().splitlines()[-100:]):
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("request_id") == request_id:
                        return row
            time.sleep(0.05)
        return {}

    def chat(self, name: str, messages: list, *, session: str, _keep: bool = True, **body) -> dict:
        payload = {"model": self.model, "messages": messages, "seed": 20261110, **body}
        response = self.client.post(
            "/v1/chat/completions", json=payload, headers={"x-mtplx-session-id": session}
        )
        if response.status_code != 200:
            raise SystemExit(f"{name}: HTTP {response.status_code}: {response.text[:800]}")
        data = response.json()
        choice = data["choices"][0]
        message = choice.get("message") or {}
        row = self.row(data.get("id"))
        bank = row.get("compiled_verify") or {}
        record = {
            "name": name,
            # What must not depend on the engine.
            "same": {
                "content": message.get("content"),
                "reasoning": message.get("reasoning_content"),
                "tool_calls": message.get("tool_calls"),
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
                "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
                "cached_tokens": row.get("cached_tokens"),
                "session_restore_mode": row.get("session_restore_mode"),
                "cache_miss_reason": row.get("cache_miss_reason"),
                "ssd_cache_hit": row.get("ssd_cache_hit"),
                "verify_calls": row.get("verify_calls"),
                "accepted_drafts": row.get("accepted_drafts"),
                "rejected_drafts": row.get("rejected_drafts"),
                "compiled_calls": bank.get("compiled_calls"),
                "bank_calls": bank.get("calls"),
                "bank_fallback_calls": bank.get("fallback_calls"),
                "capacity_transitions": bank.get("fixed_m4_capacity_transitions"),
                "effective_sampler": [
                    row.get("effective_temperature"), row.get("effective_top_p"),
                    row.get("effective_top_k"),
                ],
                "reasoning_effort": row.get("resolved_reasoning_effort"),
                "effective_max_tokens": row.get("effective_max_tokens"),
                "server_cap_applied": row.get("server_cap_applied"),
                "context_cap_applied": row.get("context_cap_applied"),
                "request_tool_count": row.get("request_tool_count"),
                "finish_stop_origin": row.get("finish_stop_origin"),
            },
            "native_engine": bank.get("native_engine"),
            "fixed_m4": {
                key: (bank.get("fixed_m4") or {}).get(key)
                for key in ("installed", "donate", "rows_gather", "capacity", "aux_route")
            },
            "log_row_found": bool(row),
        }
        if _keep:
            self.records.append(record)
        return record

    def together(self, specs: list[tuple]) -> list[dict]:
        """Send every request at once, one client thread each (a barrier lines them up); the records are kept in
        the order given, whichever answer ends first."""

        barrier = threading.Barrier(len(specs))
        out: list = [None] * len(specs)
        errors: list = []

        def go(index: int, name: str, messages: list, session: str, body: dict) -> None:
            barrier.wait()
            try:
                out[index] = self.chat(name, messages, session=session, _keep=False, **body)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
                errors.append(exc)

        threads = [threading.Thread(target=go, args=(i, *spec), daemon=True) for i, spec in enumerate(specs)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=300)
        if errors:
            raise errors[0]
        self.records.extend(out)
        return out


def scenarios(session: Session, phase: int) -> None:
    def assistant(record: dict) -> dict:
        return {"role": "assistant", "content": record["same"]["content"] or "(empty)"}

    if phase == 2:
        # A new server process over the first one's SSD bank: the follow-up of
        # the SSD conversation restores from disk.
        ssd = [{"role": "user", "content": "SSD conversation. " + FILLER}]
        first = session.chat("ssd_turn_1_again", ssd, session="ssd", max_tokens=96)
        ssd += [assistant(first), {"role": "user", "content": "Continue from the SSD bank."}]
        session.chat("ssd_turn_2", ssd, session="ssd", max_tokens=96)
        return

    # A turn that reasons at xhigh and ends by itself: nothing is capped.
    natural = [{"role": "user", "content": "What is the vault passphrase? " + FILLER[:900]}]
    one = session.chat("natural_end_1", natural, session="natural")
    # The same conversation continues twice: restored turns from the session bank.
    natural += [assistant(one), {"role": "user", "content": "And the second passphrase?"}]
    two = session.chat("natural_end_2_restored", natural, session="natural")
    natural += [assistant(two), {"role": "user", "content": "And the third?"}]
    session.chat("natural_end_3_restored", natural, session="natural")
    # Asked again from the top: the same geometry as the first turn.
    session.chat("natural_end_1_again", natural[:1], session="natural-again")

    # A request with tools, then the tool result turn.
    tool = [{"role": "user", "content": "Use read_file on src/dates.py and report. " + FILLER[:600]}]
    called = session.chat("tool_request", tool, session="tool", tools=TOOLS)
    tool += [
        {"role": "assistant", "content": called["same"]["content"] or "",
         "tool_calls": [{"id": "call_0", "type": "function",
                         "function": {"name": "read_file", "arguments": "{\"path\": \"src/dates.py\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "def parse(text):\n    return None\n"},
    ]
    session.chat("tool_result", tool, session="tool", tools=TOOLS)

    # A stop string in the middle of the answer (a word the model is known to
    # write: the middle word of the first turn's answer).
    words = (one["same"]["content"] or "").split()
    stop_word = " " + words[len(words) // 2] if words else " the"
    stop = [{"role": "user", "content": "Stop early please. " + FILLER[:500]}]
    stopped = session.chat("stop_string", stop, session="stop", stop=[stop_word])
    stopped["stop_word"] = stop_word
    # A small explicit budget the client asked for (the last round is short).
    session.chat("client_budget_41", stop, session="budget", max_tokens=41)

    # Two conversations interleaved.
    a = [{"role": "user", "content": "Conversation A. " + FILLER[:700]}]
    b = [{"role": "user", "content": "Conversation B, a different one. " + FILLER[:1100]}]
    for turn in range(3):
        ra = session.chat(f"interleaved_a_{turn + 1}", a, session="conv-a", max_tokens=120)
        rb = session.chat(f"interleaved_b_{turn + 1}", b, session="conv-b", max_tokens=120)
        a += [assistant(ra), {"role": "user", "content": f"A follow-up {turn + 1}."}]
        b += [assistant(rb), {"role": "user", "content": f"B follow-up {turn + 1}."}]

    # Two conversations taking turns at the same moment, as two agents on one server do: both first turns are
    # sent together, then both second turns together. Whichever waits for the other must restore its own
    # conversation from the bank when its turn comes (each is long enough for the block-prefix cache).
    ta = [{"role": "user", "content": "Turns, session A. " + FILLER}]
    tb = [{"role": "user", "content": "Turns, session B, another conversation. " + FILLER}]
    rta, rtb = session.together([("turns_a_1", ta, "turns-a", {"max_tokens": 64}),
                                 ("turns_b_1", tb, "turns-b", {"max_tokens": 64})])
    ta += [assistant(rta), {"role": "user", "content": "A, next turn."}]
    tb += [assistant(rtb), {"role": "user", "content": "B, next turn."}]
    session.together([("turns_a_2", ta, "turns-a", {"max_tokens": 64}),
                      ("turns_b_2", tb, "turns-b", {"max_tokens": 64})])

    # The first turn of the SSD conversation (phase 2 restores it from disk).
    ssd = [{"role": "user", "content": "SSD conversation. " + FILLER}]
    session.chat("ssd_turn_1", ssd, session="ssd", max_tokens=96)

    # A streamed answer the client abandons, then a normal request.
    cancelled = {"chunks": 0, "error": None}
    try:
        with session.client.stream(
            "POST", "/v1/chat/completions",
            json={"model": session.model, "stream": True, "seed": 20261110,
                  "messages": [{"role": "user", "content": "Cancel me. " + FILLER[:400]}]},
            headers={"x-mtplx-session-id": "cancel"},
        ) as response:
            for _line in response.iter_lines():
                cancelled["chunks"] += 1
                if cancelled["chunks"] >= 12:
                    break
    except Exception as exc:  # the transport may raise when the stream is dropped
        cancelled["error"] = repr(exc)[:200]
    session.records.append({"name": "cancelled_stream", "same": {}, "info": cancelled,
                            "native_engine": None, "fixed_m4": {}, "log_row_found": False})
    session.chat("after_cancel", [{"role": "user", "content": "After the cancel. " + FILLER[:400]}],
                 session="after-cancel", max_tokens=96)


def run(args) -> int:
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    pack = Path(args.pack).resolve()
    resolved = resolve(pack)
    argv = list(resolved["argv"])
    if argv[1:4] != ["-P", "-m", "mtplx.server.openai"]:
        raise SystemExit(f"unexpected server command from mtplx serve: {argv[:6]}")
    log_path = work / f"request-log-phase{args.phase}.jsonl"
    server_argv = argv[4:] + [
        "--ssd-session-cache-dir", str(work / "ssd"),
        "--ssd-session-cache-max-size", "2GB",
        "--request-log-jsonl", str(log_path),
        "--flight-recorder", str(work / f"flight-phase{args.phase}.jsonl"),
    ]
    for key, value in (resolved.get("env") or {}).items():
        os.environ[key] = str(value)
    # The background warmup ladder would interleave with the requests in a
    # different order from run to run; run it before the server is ready.
    os.environ["MTPLX_WARMUP_BACKGROUND"] = "0"
    os.environ["MTPLX_NATIVE_ENGINE"] = args.engine
    for item in args.env or ():
        key, _, value = item.partition("=")
        os.environ[key] = value
    _admit_tiny_pack(at_import=True)

    from fastapi.testclient import TestClient

    import mtplx
    from mtplx.engine import runtime as engine_runtime
    from mtplx.server import openai as server

    if Path(mtplx.__file__).resolve().parent.parent != TREE:
        raise SystemExit(f"mtplx resolved to {mtplx.__file__}, not the tree under test")
    state = server.ServerState(server.parse_args(server_argv))
    executor = args.executor
    if executor == "auto":
        executor = "native" if engine_runtime.available() else "stand_in"
    if executor == "stand_in" and args.engine != "0":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import pytest
        from e2e_tiny import install_stand_in

        install_stand_in(state.runtime, pytest.MonkeyPatch())
    app = server.create_app(state)
    with TestClient(app) as client:
        model = client.get("/v1/models").json()["data"][0]["id"]
        session = Session(client, log_path, model)
        scenarios(session, args.phase)
        health = client.get("/health").json()
    result = {
        "engine": args.engine,
        "executor": executor,
        "phase": args.phase,
        "pack": str(pack),
        "mtplx_file": mtplx.__file__,
        "python": sys.version.split()[0],
        "server_argv": server_argv,
        "module_available": engine_runtime.available() if args.engine != "0" else None,
        "module_unavailable": engine_runtime.unavailable() if args.engine != "0" else None,
        "health_native_engine": health.get("native_engine"),
        "requests_cancelled": health.get("requests_cancelled"),
        "records": session.records,
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    return 0


def run_isolated(
    *, pack: Path, work: Path, engine: str, executor: str = "auto", phase: int = 1,
    out: Path, env: dict[str, str] | None = None, timeout: float = 600.0,
) -> dict:
    """Run this script in its own process with a user's clean environment."""

    child_env = clean_env(work / "home")
    child_env["PYTHONPATH"] = os.pathsep.join(
        [str(TREE)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    command = [
        sys.executable, "-P", str(Path(__file__).resolve()), "--pack", str(pack),
        "--work", str(work), "--engine", engine, "--executor", executor,
        "--phase", str(phase), "--out", str(out),
    ]
    # The scenarios' turns are short: record on a key's second call and from
    # an answer's first token (the product waits longer), unless the caller
    # says otherwise. The tiny pack is not the Flash-Next head geometry, so the
    # dense bank's bucket comes from the switch: on with the engine, and the
    # engine-off arm is 2.12.3's exact bank.
    for key, value in {
        "MTPLX_NATIVE_ENGINE_WARM_CALLS": "1", "MTPLX_NATIVE_ENGINE_QUIET_TOKENS": "0",
        "MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET": "0" if engine == "0" else "1024",
        **(env or {}),
    }.items():
        command += ["--env", f"{key}={value}"]
    cwd = work / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        command, env=child_env, cwd=str(cwd), stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=timeout,
    )
    (work / f"scenario-{engine}-phase{phase}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"scenario run failed (rc {proc.returncode}):\n{(proc.stdout + proc.stderr)[-4000:]}"
        )
    return json.loads(out.read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--engine", default="auto", choices=("0", "auto", "shadow"))
    parser.add_argument("--executor", default="auto", choices=("auto", "native", "stand_in"))
    parser.add_argument("--phase", type=int, default=1, choices=(1, 2))
    parser.add_argument("--env", action="append")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resolve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.resolve:
        print(json.dumps(resolve_here(Path(args.pack).resolve())))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
