"""Clients that name no session, on a one-copy runtime: what their banked answers hold.

Run as a script in its own process (``test_sessionless_lease_tiny.py`` does that), on
the tiny Flash-Next pack, with the argv and environment the tree's own ``mtplx serve``
resolves for it, a scratch HOME, and the session bank's byte budget set by
``--bank-bytes`` (MTPLX_SESSION_BANK_MAX_BYTES), so that its eviction is reached.

    python -P sessionless_lease_scenarios.py --pack <tiny pack> --work <dir> --out result.json
        [--part one_offs|conversations|all] [--max-tokens 65536] [--bank-bytes N] [--one-offs 40]

one_offs       one-off prompts with no session id and a large max_tokens (a script's or
               a benchmark's shape), each a different text, a few of them past the
               rows-gather context (16,384 tokens) where the bank's capacity bucket
               applies; each is answered briefly (thinking off). After every request:
               the bank's entries (session, tokens, lease or snapshot, bytes held,
               attention rows held), its total against its budget, and the process's
               memory (MLX active and cache, resident size).
conversations  three conversations with no session id, interleaved turn by turn, each
               long enough (past 4,096 tokens) to be found again by its shared prefix
               on this pack, whose answers never re-tokenize to themselves. Per
               follow-up: the session it resolved to, the restore mode and the bytes the
               restore copied.

Every figure comes from the server's own objects or its request log.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
WORDS = ["north", "south", "east", "west", "upper", "lower", "inner", "outer"]
# One-off prompt sizes in sentences (about 17 tokens each on this tokenizer): most
# under the rows-gather context, every fifth past it.
SIZES = [70, 150, 240, 50, 1100]


def one_off_text(index: int, sentences: int) -> str:
    head = f"Job {index:02d}-{(index * 2654435761) % 1000003:07d}: list the entries this ledger names. "
    body = " ".join(
        f"Line {index}.{n}: the {WORDS[(n + index) % 8]} ledger lists entry "
        f"{(n * 7919 + index * 104729) % 10007} under shelf {(n + index) % 23}."
        for n in range(sentences)
    )
    return head + body


def conversation_text(label: str, sentences: int = 320) -> str:
    body = " ".join(
        f"{label} note {n}: the {WORDS[n % 8]} store keeps item {(n * 6151 + len(label)) % 9973}."
        for n in range(sentences)
    )
    return f"Conversation {label}. Read these notes and answer briefly. {body}"


def rss_bytes() -> int:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True)
    try:
        return int(out.stdout.strip()) * 1024
    except ValueError:
        return 0


class Client:
    def __init__(self, http, log_path: Path, model: str) -> None:
        self.http = http
        self.log_path = log_path
        self.model = model

    def row(self, request_id: str) -> dict:
        for _ in range(200):
            if self.log_path.exists():
                for line in reversed(self.log_path.read_text().splitlines()):
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("request_id") == request_id:
                        return row
            time.sleep(0.05)
        return {}

    def stream(self, messages: list, **body) -> dict:
        payload = {"model": self.model, "messages": messages, "stream": True, "seed": 20261112,
                   "chat_template_kwargs": {"enable_thinking": False}, **body}
        content, request_id, finish = [], None, None
        with self.http.stream("POST", "/v1/chat/completions", json=payload) as response:
            if response.status_code != 200:
                raise SystemExit(f"HTTP {response.status_code}: {response.read()[:600]!r}")
            for line in response.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                request_id = chunk.get("id") or request_id
                for choice in chunk.get("choices") or []:
                    content.append((choice.get("delta") or {}).get("content") or "")
                    finish = choice.get("finish_reason") or finish
        row = self.row(request_id)
        shed = row.get("prefill_admission_shed") or {}
        return {
            "content": "".join(content),
            "finish_reason": finish,
            "session_id": row.get("session_id"),
            "session_source": row.get("session_source"),
            "keep_live_ref": row.get("request_session_keep_live_ref"),
            "prompt_tokens": row.get("prompt_tokens"),
            "cached_tokens": row.get("cached_tokens"),
            "completion_tokens": row.get("completion_tokens"),
            "session_restore_mode": row.get("session_restore_mode"),
            "restore_copy_bytes": (shed.get("growth") or {}).get("restore_copy_bytes"),
            "restore_copies_prefix": shed.get("restore_copies_prefix"),
            "postcommit": row.get("session_postcommit_snapshot"),
        }


def bank_view(state) -> dict:
    import mlx.core as mx

    from mtplx.one_copy import held_qsa_rows
    from mtplx.session_bank import _live_cache_nbytes

    bank = state.sessions.bank
    entries = []
    for entry in list(bank._entries.values()):
        cache = entry.cache_ref
        try:
            rows = held_qsa_rows(cache) if cache is not None else None
        except Exception as exc:  # recorded, never hidden: the test reads it
            rows = f"error: {exc}"
        entries.append({
            "session_id": entry.session_id,
            "tokens": int(entry.prefix_len),
            "lease": bool(entry.live_ref_only),
            "held_nbytes": int(entry.held_nbytes),
            "snapshot_nbytes": int(entry.nbytes),
            "pinned_nbytes": int(entry.lease_pinned_nbytes),
            "aux_nbytes": int(entry.lease_aux_nbytes),
            "live_cache_nbytes": int(_live_cache_nbytes(cache)) if cache is not None else 0,
            "qsa_rows": rows,
            "anchors": [int(record[0]) for record in entry.gdn_boundaries],
            "created_at_s": entry.created_at_s,
        })
    return {
        "total_nbytes": int(bank.total_nbytes),
        "max_bytes": int(bank.max_bytes),
        "max_entries": int(bank.max_entries),
        "entries": entries,
        "mlx_active": int(mx.get_active_memory()),
        "mlx_cache": int(mx.get_cache_memory()),
        "rss": rss_bytes(),
    }


def part_one_offs(c: Client, state, *, count: int, max_tokens: int, settle_s: float) -> list[dict]:
    out = []
    for index in range(count):
        sentences = SIZES[index % len(SIZES)]
        record = c.stream([{"role": "user", "content": one_off_text(index, sentences)}],
                          max_tokens=max_tokens)
        time.sleep(settle_s)
        record["index"] = index
        record["bank"] = bank_view(state)
        out.append(record)
    return out


def part_conversations(c: Client, state, *, max_tokens: int, settle_s: float) -> dict:
    labels = ["Amber", "Basil", "Cedar"]
    histories = {label: [{"role": "user", "content": conversation_text(label)}] for label in labels}
    turns: dict[str, list[dict]] = {label: [] for label in labels}
    asks = ["Shorter, please.", "Now in one line.", "Which item is first?"]
    for turn in range(3):
        for label in labels:
            record = c.stream(histories[label], max_tokens=max_tokens)
            time.sleep(settle_s)
            record["turn"] = turn
            record["bank_total_nbytes"] = int(state.sessions.bank.total_nbytes)
            turns[label].append(record)
            histories[label] = histories[label] + [
                {"role": "assistant", "content": record["content"]},
                {"role": "user", "content": asks[turn]},
            ]
    return {"turns": turns, "bank": bank_view(state)}


def run(args) -> int:
    pack = Path(args.pack).resolve()
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE.parent))
    from server_scenarios import _admit_tiny_pack, resolve

    resolved = resolve(pack)
    argv = list(resolved["argv"])
    if argv[1:4] != ["-P", "-m", "mtplx.server.openai"]:
        raise SystemExit(f"unexpected server command: {argv[:6]}")
    log_path = work / "requests.jsonl"
    server_argv = argv[4:] + [
        "--ssd-session-cache-dir", str(work / "ssd"),
        "--ssd-session-cache-max-size", "1GB",
        "--request-log-jsonl", str(log_path),
        "--flight-recorder", str(work / "flight.jsonl"),
    ]
    for key, value in (resolved.get("env") or {}).items():
        os.environ[key] = str(value)
    os.environ["MTPLX_WARMUP_BACKGROUND"] = "0"
    os.environ["MTPLX_NATIVE_ENGINE"] = "0"
    if args.bank_bytes:
        os.environ["MTPLX_SESSION_BANK_MAX_BYTES"] = str(int(args.bank_bytes))
    _admit_tiny_pack(at_import=True)
    from fastapi.testclient import TestClient

    import mtplx
    from mtplx.one_copy import one_copy_runtime
    from mtplx.server import openai as server

    state = server.ServerState(server.parse_args(server_argv))
    app = server.create_app(state)
    out = {"mtplx_file": mtplx.__file__, "python": sys.version.split()[0], "server_argv": server_argv,
           "max_tokens": args.max_tokens, "bank_bytes": args.bank_bytes,
           "one_copy_runtime": bool(one_copy_runtime(state.runtime))}
    with TestClient(app) as http:
        model = http.get("/v1/models").json()["data"][0]["id"]
        c = Client(http, log_path, model)
        out["idle"] = bank_view(state)
        if args.part in ("one_offs", "all"):
            out["one_offs"] = part_one_offs(c, state, count=args.one_offs, max_tokens=args.max_tokens,
                                            settle_s=args.settle)
        if args.part in ("conversations", "all"):
            out["conversations"] = part_conversations(c, state, max_tokens=args.max_tokens,
                                                      settle_s=args.settle)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


def run_isolated(*, tree: Path, pack: Path, work: Path, out: Path, part: str = "all",
                 max_tokens: int = 65536, bank_bytes: int | None = None, one_offs: int = 40,
                 settle: float = 1.0, timeout: float = 1800.0) -> dict:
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
    command = [sys.executable, "-P", str(HERE), "--child", "--pack", str(pack), "--work", str(work),
               "--out", str(out), "--part", part, "--max-tokens", str(max_tokens),
               "--one-offs", str(one_offs), "--settle", str(settle)]
    if bank_bytes:
        command += ["--bank-bytes", str(int(bank_bytes))]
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
    ap.add_argument("--part", default="all", choices=("one_offs", "conversations", "all"))
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--bank-bytes", type=int)
    ap.add_argument("--one-offs", type=int, default=40)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    if args.child:
        return run(args)
    run_isolated(tree=Path(args.tree).resolve(), pack=Path(args.pack).resolve(),
                 work=Path(args.work).resolve(), out=Path(args.out).resolve(), part=args.part,
                 max_tokens=args.max_tokens, bank_bytes=args.bank_bytes, one_offs=args.one_offs,
                 settle=args.settle)
    print(Path(args.out).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
