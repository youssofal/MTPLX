"""Normalize local harness transcripts without changing their history."""

from __future__ import annotations

import datetime
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

DEFAULT_PI_SESSIONS_DIR = Path.home() / ".pi" / "agent" / "sessions"
DEFAULT_HERMES_HOME = Path.home() / ".hermes"


def _to_epoch_s(value: Any) -> float | None:
    """Parse an epoch (seconds or ms) or ISO-8601 timestamp into UTC epoch seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            return None
        return num / 1000.0 if num > 1e12 else num
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            pass
        else:
            if math.isfinite(num):
                return num / 1000.0 if num > 1e12 else num
        normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            return datetime.datetime.fromisoformat(normalized).timestamp()
        except ValueError:
            return None
    return None


def _sqlite_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {row[0] for row in rows}


def _sqlite_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _hermes_order_expr(columns: set[str]) -> str:
    ts_cols = [col for col in ("updated_at", "ended_at", "started_at") if col in columns]
    if len(ts_cols) > 1:
        return f"COALESCE({', '.join(ts_cols)}) DESC"
    if len(ts_cols) == 1:
        return f"{ts_cols[0]} DESC"
    return "rowid DESC"


def list_hermes_sessions(db: Path, limit: int = 15) -> list[dict]:
    """List recent Hermes sessions from ``state.db`` without modifying it."""
    if not db.exists():
        raise ValueError(f"Hermes database not found: {db}")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=2.0)) as conn:
        conn.row_factory = sqlite3.Row
        tables = _sqlite_tables(conn)
        if "sessions" not in tables:
            return []
        cols = _sqlite_columns(conn, "sessions")
        if "id" not in cols:
            return []
        order_expr = _hermes_order_expr(cols)
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM sessions ORDER BY {order_expr} LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        ]
        max_msg_ts: dict[str, float] = {}
        if rows and "messages" in tables:
            msg_cols = _sqlite_columns(conn, "messages")
            if {"session_id", "timestamp"}.issubset(msg_cols):
                session_ids = [r["id"] for r in rows if r.get("id")]
                placeholders = ",".join("?" for _ in session_ids)
                if placeholders:
                    for mrow in conn.execute(
                        f"SELECT session_id, MAX(timestamp) AS max_ts FROM messages"
                        f" WHERE session_id IN ({placeholders}) GROUP BY session_id",
                        session_ids,
                    ).fetchall():
                        parsed = _to_epoch_s(mrow["max_ts"])
                        if parsed is not None:
                            max_msg_ts[mrow["session_id"]] = parsed
    out: list[dict] = []
    for row in rows:
        sid = row["id"]
        updated_s = (
            _to_epoch_s(row.get("updated_at"))
            or _to_epoch_s(row.get("ended_at"))
            or max_msg_ts.get(sid)
            or _to_epoch_s(row.get("started_at"))
        )
        tokens_output = (
            row.get("tokens_output")
            if row.get("tokens_output") is not None
            else row.get("output_tokens")
        )
        tokens_reasoning = (
            row.get("tokens_reasoning")
            if row.get("tokens_reasoning") is not None
            else row.get("reasoning_tokens")
        )
        out.append(
            {
                "id": sid,
                "title": (row.get("title") or "")[:48],
                "directory": row.get("cwd") or row.get("directory"),
                "updated": updated_s,
                "tokens_output": tokens_output,
                "tokens_reasoning": tokens_reasoning,
                "client": "hermes",
                "source_path": str(db),
            }
        )
    out.sort(key=lambda item: float(item.get("updated") or 0.0), reverse=True)
    return out[: max(1, int(limit))]


def load_hermes_session(
    db: Path, session_id: str | None = "latest", log: Path | None = None
) -> tuple[dict, list[dict]]:
    """Read Hermes' durable messages and API-call receipts, without modifying it.

    Hermes stores reasoning/tool arguments separately. Its log adds input/output
    counts and API latency; completion clocks plus both counts identify a request
    even when the engine assigned an anonymous, shared-prefix session id.
    """
    if not db.exists():
        raise ValueError(f"Hermes database not found: {db}")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=2.0)) as conn:
        conn.row_factory = sqlite3.Row
        tables = _sqlite_tables(conn)
        if "sessions" not in tables:
            raise ValueError("No Hermes sessions found")
        cols = _sqlite_columns(conn, "sessions")
        order_expr = _hermes_order_expr(cols)
        if not session_id or session_id == "latest":
            row = conn.execute(f"SELECT * FROM sessions ORDER BY {order_expr} LIMIT 1").fetchone()
            if row is None:
                raise ValueError("No Hermes sessions found")
        else:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                row = conn.execute(
                    f"SELECT * FROM sessions WHERE id LIKE ? ORDER BY {order_expr} LIMIT 1",
                    (f"%{session_id}%",),
                ).fetchone()
            if row is None:
                raise ValueError(f"Hermes session not found: {session_id}")
        session = dict(row)
        resolved_id = session["id"]
        if "messages" in tables:
            records = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp, id",
                    (resolved_id,),
                )
            ]
        else:
            records = []
    calls = []
    log = log or db.parent / "logs" / "agent.log"
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if f"[{resolved_id}]" not in line:
                continue
            match = re.search(r"API call #\d+:.* in=(\d+) out=(\d+).* latency=([\d.]+)s", line)
            if match:
                try:
                    call_ts = datetime.datetime.fromisoformat(line[:23]).timestamp()
                except ValueError:
                    continue
                calls.append((call_ts, int(match[1]), int(match[2]), float(match[3])))
    results = {r["tool_call_id"]: r for r in records if r.get("role") == "tool" and r.get("tool_call_id")}
    messages = []
    previous = _to_epoch_s(session.get("started_at")) or 0.0
    for r in records:
        stamp = _to_epoch_s(r.get("timestamp"))
        if stamp is None:
            stamp = previous
        if r.get("role") not in {"user", "assistant"}:
            previous = stamp
            continue
        parts = []
        reasoning_text = r.get("reasoning_content") or r.get("reasoning")
        if reasoning_text:
            parts.append({"type": "reasoning", "text": reasoning_text})
        if r.get("content"):
            parts.append({"type": "text", "text": r["content"]})
        raw_tools = r.get("tool_calls") or "[]"
        if isinstance(raw_tools, str):
            try:
                tool_calls = json.loads(raw_tools)
            except json.JSONDecodeError:
                tool_calls = []
        elif isinstance(raw_tools, list):
            tool_calls = raw_tools
        else:
            tool_calls = []
        for tool in tool_calls:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") or {}
            result = results.get(tool.get("id"))
            state: dict[str, Any] = {"input": fn.get("arguments"), "status": "running"}
            if result:
                output = result.get("content") or ""
                cancelled = output.startswith("[Tool execution cancelled")
                end_s = _to_epoch_s(result.get("timestamp"))
                state.update(
                    output=output,
                    status="error" if cancelled else "completed",
                    time={"start": stamp * 1000, "end": (end_s if end_s is not None else stamp) * 1000},
                )
            parts.append({"type": "tool", "tool": fn.get("name"), "callID": tool.get("id"), "state": state})
        call = min(calls, key=lambda c: abs(c[0] - stamp), default=None) if r.get("role") == "assistant" else None
        if call and abs(call[0] - stamp) > 2:
            call = None
        created = stamp - call[3] if call else previous
        messages.append(
            {
                **r,
                "_id": str(r["id"]),
                "_parts": parts,
                "_client": "hermes",
                "_time_created_s": created,
                "_hermes_api_counts": call[1:3] if call else None,
                "time": {"created": created * 1000, "completed": stamp * 1000},
                "tokens": {"input": call[1] if call else 0, "output": call[2] if call else 0},
                "finish": r.get("finish_reason"),
            }
        )
        previous = stamp
    return {
        "id": resolved_id,
        "title": session.get("title"),
        "client": "hermes",
        "directory": session.get("cwd") or session.get("directory"),
        "transcript_path": str(db),
    }, messages


def _read_pi_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _is_pi_transcript(records: list[dict]) -> bool:
    return any(r.get("type") in {"session", "message", "compaction"} for r in records)


def _resolve_pi_file(path: Path, session_id: str | None = None) -> Path:
    if not path.exists():
        raise ValueError(f"Pi session not found: {path}")
    if path.is_file():
        return path
    candidates = sorted(
        (p for p in path.rglob("*.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    parsed: list[tuple[Path, str | None]] = []
    for candidate in candidates:
        records = _read_pi_records(candidate)
        if not _is_pi_transcript(records):
            continue
        header = next((r for r in records if r.get("type") == "session"), {})
        parsed.append((candidate, header.get("id")))
    if not parsed:
        raise ValueError(f"No Pi sessions found in: {path}")
    if not session_id or session_id == "latest":
        return parsed[0][0]
    for candidate, hid in parsed:
        if hid == session_id or candidate.stem == session_id:
            return candidate
    for candidate, hid in parsed:
        if (hid and session_id in str(hid)) or session_id in candidate.stem:
            return candidate
    raise ValueError(f"Pi session not found: {session_id} in {path}")


def list_pi_sessions(path: Path, limit: int = 15) -> list[dict]:
    """List Pi JSONL sessions from a transcript file or sessions directory."""
    if not path.exists():
        raise ValueError(f"Pi session not found: {path}")
    if path.is_file():
        candidates = [path]
    else:
        candidates = sorted(
            (p for p in path.rglob("*.jsonl") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[: max(limit * 5, 100)]
    out: list[dict] = []
    for candidate in candidates:
        records = _read_pi_records(candidate)
        if not _is_pi_transcript(records):
            continue
        header = next((r for r in records if r.get("type") == "session"), {})
        ts_values = [
            ts
            for r in records
            if (ts := _to_epoch_s(r.get("timestamp"))) is not None
        ]
        updated = max(ts_values) if ts_values else candidate.stat().st_mtime
        out_tokens = 0
        has_output_tokens = False
        for r in records:
            kind = r.get("type")
            if kind == "message":
                msg = r.get("message") or {}
                if msg.get("role") != "assistant":
                    continue
                usage = msg.get("usage") or {}
            elif kind == "compaction":
                usage = r.get("usage") or {}
            else:
                continue
            if isinstance(usage.get("output"), (int, float)):
                out_tokens += int(usage["output"])
                has_output_tokens = True
        sid = header.get("id") or candidate.stem
        title = (header.get("title") or candidate.stem or "")[:48]
        out.append(
            {
                "id": sid,
                "title": title,
                "directory": header.get("cwd"),
                "updated": updated,
                "tokens_output": out_tokens if has_output_tokens else None,
                "tokens_reasoning": None,
                "client": "pi",
                "source_path": str(candidate),
            }
        )
    out.sort(key=lambda item: float(item.get("updated") or 0.0), reverse=True)
    return out[: max(1, int(limit))]


def load_pi_session(path: Path, session_id: str | None = None) -> tuple[dict, list[dict]]:
    target = _resolve_pi_file(path, session_id=session_id)
    records = _read_pi_records(target)
    header = next((r for r in records if r.get("type") == "session"), {})
    # Pi is an append-only tree. Follow the current leaf's ancestors, so a
    # fork or rewind does not quietly include abandoned turns in the report.
    entries = {r["id"]: r for r in records if r.get("id") and r.get("type") != "session"}
    lineage, seen = [], set()
    current = next((r for r in reversed(records) if r.get("id") in entries), None)
    while current and current["id"] not in seen:
        seen.add(current["id"])
        lineage.append(current)
        current = entries.get(current.get("parentId"))
    tool_results = {
        r["message"]["toolCallId"]: r["message"]
        for r in lineage
        if r.get("message", {}).get("role") == "toolResult"
        and r.get("message", {}).get("toolCallId")
    }
    messages = []
    for record in reversed(lineage):
        compaction = record.get("type") == "compaction"
        if record.get("type") not in {"message", "compaction"}:
            continue
        message = (
            {
                "role": "assistant",
                "content": record.get("summary", ""),
                "usage": record.get("usage") or {},
                "stopReason": "stop",
            }
            if compaction
            else dict(record.get("message") or {})
        )
        if message.get("role") not in {"user", "assistant"}:
            continue
        raw_stamp = message.get("timestamp")
        if isinstance(raw_stamp, (int, float)):
            stamp = float(raw_stamp)
        elif raw_stamp is not None:
            parsed_ms = _to_epoch_s(raw_stamp)
            stamp = parsed_ms * 1000.0 if parsed_ms is not None else 0.0
        else:
            rec_s = _to_epoch_s(record.get("timestamp"))
            stamp = rec_s * 1000.0 if rec_s is not None else 0.0
        usage = message.get("usage") or {}
        completed_s = _to_epoch_s(record.get("timestamp"))
        completed = (
            completed_s * 1000.0
            if message.get("role") == "assistant"
            and message.get("stopReason")
            and completed_s is not None
            else None
        )
        content = message.get("content") or []
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "thinking":
                parts.append({"type": "reasoning", "text": part.get("thinking", "")})
            elif kind == "toolCall":
                result = tool_results.get(part.get("id"))
                state: dict[str, Any] = {"input": part.get("arguments")}
                if result is not None:
                    state.update(
                        status="error" if result.get("isError") else "completed",
                        output=result.get("content"),
                        metadata={"result_timestamp_ms": result.get("timestamp")},
                    )
                parts.append(
                    {
                        "type": "tool",
                        "tool": part.get("name"),
                        "callID": part.get("id"),
                        "state": state,
                    }
                )
            else:
                parts.append(part)
        messages.append(
            {
                **message,
                "_id": record["id"],
                "_parts": parts,
                "_client": "pi",
                "_request_kind": "compaction" if compaction else "assistant",
                "_compaction": (
                    {
                        "tokens_before": record.get("tokensBefore"),
                        "first_kept_entry_id": record.get("firstKeptEntryId"),
                        "summary_chars": len(record.get("summary", "")),
                    }
                    if compaction
                    else None
                ),
                "_parent_entry_id": record.get("parentId"),
                "_time_created_s": float(stamp) / 1000.0,
                "time": {"created": stamp, "completed": completed},
                "tokens": {
                    "input": usage.get("input", 0),
                    "output": usage.get("output", 0),
                    "cache": {"read": usage.get("cacheRead", 0)},
                },
                "finish": message.get("stopReason"),
            }
        )
    return {
        "id": header.get("id"),
        "directory": header.get("cwd"),
        "title": header.get("title") or target.stem,
        "client": "pi",
        "transcript_path": str(target),
    }, messages


def discover_hermes_dbs(hermes_home: Path | None = None) -> list[Path]:
    """Return existing Hermes ``state.db`` files newest-first."""
    home = Path(hermes_home).expanduser() if hermes_home is not None else DEFAULT_HERMES_HOME
    candidates: list[Path] = [home / "state.db"]
    profiles = home / "profiles"
    if profiles.is_dir():
        candidates.extend(sorted(profiles.glob("*/state.db")))
    seen: set[Path] = set()
    existing: list[Path] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        existing.append(candidate)
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return existing


def discover_pi_session_files(pi_dir: Path | None = None, limit: int = 50) -> list[Path]:
    """Return recent Pi session ``*.jsonl`` files newest-first."""
    root = Path(pi_dir).expanduser() if pi_dir is not None else DEFAULT_PI_SESSIONS_DIR
    if not root.is_dir():
        return []
    files = [p for p in root.rglob("*.jsonl") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[: max(1, int(limit))]


def discover_local_sessions(
    *,
    limit: int = 15,
    pi_dir: Path | None = None,
    hermes_home: Path | None = None,
) -> list[dict]:
    """Discover local Pi and Hermes sessions when OpenCode is not present."""
    sessions: list[dict] = []
    for db in discover_hermes_dbs(hermes_home):
        try:
            sessions.extend(list_hermes_sessions(db, limit=limit))
        except (OSError, ValueError, sqlite3.Error):
            continue
    for pi_file in discover_pi_session_files(pi_dir, limit=max(limit * 3, 50)):
        try:
            sessions.extend(list_pi_sessions(pi_file, limit=1))
        except (OSError, ValueError):
            continue
    sessions.sort(key=lambda item: float(item.get("updated") or 0.0), reverse=True)
    return sessions[: max(1, int(limit))]
