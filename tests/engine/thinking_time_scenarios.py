"""Streamed turns on the tiny Flash-Next pack: when the reader saw the model think
and answer, as the request log records it.

Run as a script in its own process (``test_thinking_time_tiny.py`` does that), on
the tiny long pack (150 reasoning tokens, the think close, 60 answer tokens, the
end), with the argv and environment the tree's own ``mtplx serve`` resolves for it.

    python -P thinking_time_scenarios.py --pack <tiny pack> --work <dir> --out result.json

Each turn streams; its request-log row is read once, right after ``[DONE]``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
FIELDS = (
    "ttft_s", "reasoning_tokens", "reasoning_s", "first_visible_s",
    "request_thinking_budget", "request_thinking_budget_field", "thinking_guard",
)
# A client's own cap on its thinking, well under the pack's 150 reasoning tokens.
CAP = 48


def _stream(http, model: str, log_path: Path, name: str, body: dict) -> dict:
    payload = {"model": model, "seed": 20261112, "stream": True, **body}
    reasoning, content, usage, request_id = [], [], None, None
    with http.stream("POST", "/v1/chat/completions", json=payload,
                     headers={"x-mtplx-session-id": name}) as response:
        if response.status_code != 200:
            raise SystemExit(f"{name}: HTTP {response.status_code}")
        for line in response.iter_lines():
            if not line.startswith("data: {"):
                continue
            chunk = json.loads(line[len("data: "):])
            request_id = chunk.get("id") or request_id
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning.append(delta.get("reasoning_content") or "")
                content.append(delta.get("content") or "")
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    row = next((r for r in reversed(rows) if r.get("request_id") == request_id), None)
    return {
        "name": name,
        "row_found_at_done": row is not None,
        "row": {key: (row or {}).get(key, "absent") for key in FIELDS},
        "usage_reasoning_tokens": ((usage or {}).get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
        "streamed_reasoning_chars": len("".join(reasoning)),
        "streamed_answer_chars": len("".join(content)),
    }


def _message(http, model: str, log_path: Path, name: str, messages: list) -> dict:
    """One /v1/messages turn that caps its thinking, and the row it leaves."""

    rows_before = len(log_path.read_text().splitlines())
    response = http.post(
        "/v1/messages",
        headers={"x-mtplx-session-id": name},
        json={"model": model, "max_tokens": 512, "messages": messages,
              "thinking": {"type": "enabled", "budget_tokens": CAP}},
    )
    if response.status_code != 200:
        raise SystemExit(f"{name}: HTTP {response.status_code}")
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    row = rows[-1] if len(rows) > rows_before else None
    return {
        "name": name,
        "row_found_at_done": row is not None,
        "row": {key: (row or {}).get(key, "absent") for key in FIELDS},
    }


def run(args) -> int:
    pack = Path(args.pack).resolve()
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE.parent))
    from server_scenarios import FILLER, _admit_tiny_pack, resolve

    resolved = resolve(pack)
    argv = list(resolved["argv"])
    if argv[1:4] != ["-P", "-m", "mtplx.server.openai"]:
        raise SystemExit(f"unexpected server command: {argv[:6]}")
    log_path = work / "requests.jsonl"
    server_argv = argv[4:] + [
        "--ssd-session-cache-dir", str(work / "ssd"),
        "--request-log-jsonl", str(log_path),
        "--flight-recorder", str(work / "flight.jsonl"),
    ]
    for key, value in (resolved.get("env") or {}).items():
        os.environ[key] = str(value)
    os.environ["MTPLX_WARMUP_BACKGROUND"] = "0"
    _admit_tiny_pack(at_import=True)
    from fastapi.testclient import TestClient

    import mtplx
    from mtplx.server import openai as server

    state = server.ServerState(server.parse_args(server_argv))
    app = server.create_app(state)
    out = {"mtplx_file": mtplx.__file__, "server_argv": server_argv, "turns": []}
    with TestClient(app) as http:
        model = http.get("/v1/models").json()["data"][0]["id"]
        question = [{"role": "user", "content": "What is the vault passphrase? " + FILLER[:900]}]
        out["turns"].append(_stream(http, model, log_path, "thinking", {"messages": question}))
        out["turns"].append(
            _stream(http, model, log_path, "no_thinking",
                    {"messages": question, "enable_thinking": False, "max_tokens": 64})
        )
        out["turns"].append(
            _stream(http, model, log_path, "capped", {"messages": question, "thinking_budget": CAP})
        )
        out["turns"].append(_message(http, model, log_path, "capped_messages", question))
    Path(args.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


def run_isolated(*, tree: Path, pack: Path, work: Path, out: Path, timeout: float = 900.0) -> dict:
    """One fresh process with a user's clean environment, serving ``tree``."""

    home = work / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "LANG": "en_US.UTF-8",
        "PYTHONUNBUFFERED": "1",
        "MTPLX_CONFIG": str(home / ".mtplx" / "config.toml"),
        "PYTHONPATH": os.pathsep.join([str(tree), str(HERE.parent)]),
    }
    if os.environ.get("TMPDIR"):
        env["TMPDIR"] = os.environ["TMPDIR"]
    command = [sys.executable, "-P", str(HERE), "--child", "--pack", str(pack),
               "--work", str(work), "--out", str(out)]
    cwd = work / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(command, env=env, cwd=str(cwd), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout)
    (work / "scenario.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"scenario failed (rc {proc.returncode}):\n{(proc.stdout + proc.stderr)[-3000:]}")
    return json.loads(out.read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(HERE.parents[2]))
    ap.add_argument("--pack", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    if args.child:
        return run(args)
    run_isolated(tree=Path(args.tree).resolve(), pack=Path(args.pack).resolve(),
                 work=Path(args.work).resolve(), out=Path(args.out).resolve())
    print(Path(args.out).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
