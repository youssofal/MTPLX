"""The cache proof cell against the whole server, in a process of its own, on a tiny pack.

    python -P cache_proof_server.py --pack <pack> --window <dir> --boot <NN-name> --engine 0|auto
                                    [--executor auto|native|stand_in] [--env K=V ...] [--long 4096]
                                    --out result.json

The server is the tree's own, started from the argv and environment the
tree's ``mtplx serve`` resolves for the pack (``server_scenarios.resolve``),
with a scratch HOME, a request log of its own and the window's one SSD folder,
so that a later boot of the window, a new process, restores what an earlier
one saved. Requests go to the application in process. The cases and their
verdicts are ``mtplx/engine/tools/cache_proof.py``'s, run exactly as the
launcher's ``x:`` cell runs them against a real pack.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import server_scenarios as scenarios  # noqa: E402


def run(args) -> int:
    window = Path(args.window).resolve()
    boot = window / args.boot
    boot.mkdir(parents=True, exist_ok=True)
    pack = Path(args.pack).resolve()
    resolved = scenarios.resolve(pack)
    argv = list(resolved["argv"])
    if argv[1:4] != ["-P", "-m", "mtplx.server.openai"]:
        raise SystemExit(f"unexpected server command from mtplx serve: {argv[:6]}")
    log_path = boot / "requests.jsonl"
    server_argv = argv[4:] + [
        "--ssd-session-cache-dir", str(window / "ssd"),
        "--ssd-session-cache-max-size", "2GB",
        "--request-log-jsonl", str(log_path),
        "--flight-recorder", str(boot / "flight.jsonl"),
    ]
    for key, value in (resolved.get("env") or {}).items():
        os.environ[key] = str(value)
    # The background warmup would interleave with the requests; run it first.
    os.environ["MTPLX_WARMUP_BACKGROUND"] = "0"
    os.environ["MTPLX_NATIVE_ENGINE"] = args.engine
    for item in args.env or ():
        key, _, value = item.partition("=")
        os.environ[key] = value
    scenarios._admit_tiny_pack(at_import=True)

    from fastapi.testclient import TestClient

    import mtplx
    from mtplx.engine import runtime as engine_runtime
    from mtplx.server import openai as server

    if Path(mtplx.__file__).resolve().parent.parent != scenarios.TREE:
        raise SystemExit(f"mtplx resolved to {mtplx.__file__}, not the tree under test")
    state = server.ServerState(server.parse_args(server_argv))
    executor = args.executor
    if executor == "auto":
        executor = "native" if engine_runtime.available() else "stand_in"
    if executor == "stand_in" and args.engine != "0":
        import pytest
        from e2e_tiny import install_stand_in

        install_stand_in(state.runtime, pytest.MonkeyPatch())
    app = server.create_app(state)

    from mtplx.engine.tools import cache_proof

    class InProcess(cache_proof.Server):
        """The tool's server, answered by the application in this process."""

        def __init__(self, client, request_log: Path) -> None:
            self.client = client
            super().__init__("http://in-process", request_log)

        def _call(self, path: str, body: dict | None = None, timeout: float = 900.0) -> dict:
            response = self.client.get(path) if body is None else self.client.post(path, json=body)
            if response.status_code >= 400:
                raise urllib.error.HTTPError(path, response.status_code, response.reason_phrase, None,
                                             io.BytesIO(response.content[:300]))
            return response.json()

    with TestClient(app) as client:
        target = InProcess(client, log_path)
        result = cache_proof.run_arm(
            target, boot / "x-cache_proof", label=args.boot, window=window,
            long_sizes=[int(s) for s in str(args.long).split(",") if s.strip()], max_tokens=args.max_tokens,
            note={"engine": args.engine, "executor": executor},
        )
        health = client.get("/health").json()
    result.update(
        engine=args.engine,
        executor=executor,
        pack=str(pack),
        server_argv=server_argv,
        health_native_engine=health.get("native_engine"),
        lane_plan=((health.get("qwen4") or {}).get("lane_plan") if isinstance(health.get("qwen4"), dict) else None),
    )
    Path(args.out).write_text(json.dumps(result, indent=1))
    return 0


#: A turn's answer length. Above 48: the server takes a request of at most 48 tokens with a system prompt
#: other than the conversation's, and no history, for a title job (``engine_session.is_background_request``)
#: and keeps no session for it, so at 48 every case's first turn was banked as a title and its follow-up
#: missed (17 Nov, every tiny shape: ``background_bypass`` then ``prefix_divergence_at_token``).
ANSWER_TOKENS = 64


def run_isolated(*, pack: Path, window: Path, boot: str, engine: str, executor: str = "auto",
                 env: dict[str, str] | None = None, long: str = "4096", max_tokens: int = ANSWER_TOKENS,
                 timeout: float = 900.0) -> dict:
    """Run this script in its own process with a user's clean environment
    (a HOME of its own under the boot's folder)."""

    work = window / boot
    child_env = scenarios.clean_env(work / "home")
    child_env["PYTHONPATH"] = os.pathsep.join(
        [str(scenarios.TREE)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    out = work / "result.json"
    command = [
        sys.executable, "-P", str(Path(__file__).resolve()), "--pack", str(pack), "--window", str(window),
        "--boot", boot, "--engine", engine, "--executor", executor, "--long", long,
        "--max-tokens", str(max_tokens), "--out", str(out),
    ]
    # Short answers: record on a shape's second call and from an answer's
    # first token (the product waits longer), as the scenario harness does.
    for key, value in {"MTPLX_NATIVE_ENGINE_WARM_CALLS": "1", "MTPLX_NATIVE_ENGINE_QUIET_TOKENS": "0", **(env or {})}.items():
        command += ["--env", f"{key}={value}"]
    cwd = work / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(command, env=child_env, cwd=str(cwd), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout)
    (work / "process.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"cache proof process failed (rc {proc.returncode}):\n{(proc.stdout + proc.stderr)[-4000:]}")
    return json.loads(out.read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--boot", required=True)
    parser.add_argument("--engine", default="auto", choices=("0", "auto", "shadow"))
    parser.add_argument("--executor", default="auto", choices=("auto", "native", "stand_in"))
    parser.add_argument("--env", action="append")
    parser.add_argument("--long", default="4096")
    parser.add_argument("--max-tokens", type=int, default=ANSWER_TOKENS)
    parser.add_argument("--out", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
