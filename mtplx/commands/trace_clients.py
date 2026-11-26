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
        return num / 1000.0 if abs(num) > 1e12 else num
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            pass
        else:
            if not math.isfinite(num):
                return None
            return num / 1000.0 if abs(num) > 1e12 else num
        normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            return datetime.datetime.fromisoformat(normalized).timestamp()
        except ValueError:
            return None
    return None


_SQLITE_READONLY_WAL_ERROR_CODES = frozenset({8, 10, 14})  # READONLY, IOERR, CANTOPEN
_SQLITE_LOCK_ERROR_CODES = frozenset({5, 6})  # BUSY, LOCKED
_SQLITE_EXTENDED_LOCK_ERROR_CODES = frozenset(
    {
        getattr(sqlite3, "SQLITE_READONLY_CANTLOCK", 520),  # 8 | (2 << 8)
        getattr(sqlite3, "SQLITE_IOERR_UNLOCK", 2058),  # 10 | (8 << 8)
        getattr(sqlite3, "SQLITE_IOERR_RDLOCK", 2314),  # 10 | (9 << 8)
        getattr(sqlite3, "SQLITE_IOERR_CHECKRESERVEDLOCK", 3594),  # 10 | (14 << 8)
        getattr(sqlite3, "SQLITE_IOERR_LOCK", 3850),  # 10 | (15 << 8)
        getattr(sqlite3, "SQLITE_IOERR_SHMLOCK", 5130),  # 10 | (20 << 8)
    }
)


def _is_readonly_wal_fallback_error(exc: sqlite3.OperationalError) -> bool:
    """Return True only when ``exc`` indicates a read-only dir / cannot-open-WAL error.

    Never treat live-writer lock/busy errors — including extended lock codes
    such as ``SQLITE_IOERR_LOCK``, ``SQLITE_IOERR_RDLOCK``, and
    ``SQLITE_READONLY_CANTLOCK`` — as immutable-fallback candidates: opening a
    live database with ``immutable=1`` bypasses locking and WAL and risks
    reading torn or corrupt pages.
    """
    raw_code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(raw_code, int) and not isinstance(raw_code, bool):
        if raw_code in _SQLITE_EXTENDED_LOCK_ERROR_CODES:
            return False
        primary_code: int | None = raw_code & 0xFF
    else:
        primary_code = None
    if primary_code in _SQLITE_LOCK_ERROR_CODES:
        return False
    error_name = str(getattr(exc, "sqlite_errorname", "") or "").upper()
    if "LOCK" in error_name or "CANTLOCK" in error_name or "BUSY" in error_name:
        return False
    msg = str(exc).lower()
    if "lock" in msg or "cantlock" in msg or "busy" in msg:
        return False
    if primary_code in _SQLITE_READONLY_WAL_ERROR_CODES:
        return True
    return any(
        marker in msg
        for marker in (
            "readonly",
            "read-only",
            "unable to open",
            "cantopen",
            "attempt to write a readonly database",
            "disk i/o",
        )
    )


def connect_sqlite_readonly(db_path: Path, *, timeout: float = 2.0) -> sqlite3.Connection:
    """Open a SQLite database read-only via proper file URI with WAL readonly-dir fallback.

    Uses ``?mode=ro`` first so committed WAL frames on writable directories remain visible.
    If reading fails specifically because the directory/file is read-only or WAL/SHM cannot
    be opened, retries with ``?mode=ro&immutable=1``. Live writer lock/busy errors are
    re-raised directly without falling back to ``immutable=1``.
    """
    resolved = Path(db_path).expanduser().resolve()
    uri_base = resolved.as_uri()
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"{uri_base}?mode=ro", uri=True, timeout=timeout)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError as first_exc:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        if not _is_readonly_wal_fallback_error(first_exc):
            raise
        imm_conn: sqlite3.Connection | None = None
        try:
            imm_conn = sqlite3.connect(
                f"{uri_base}?mode=ro&immutable=1", uri=True, timeout=timeout
            )
            imm_conn.row_factory = sqlite3.Row
            imm_conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return imm_conn
        except sqlite3.Error:
            if imm_conn is not None:
                try:
                    imm_conn.close()
                except sqlite3.Error:
                    pass
            raise first_exc


def _sqlite_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {row[0] for row in rows}


def _sqlite_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _hermes_session_rows_with_activity(conn: sqlite3.Connection) -> list[tuple[dict[str, Any], float | None]]:
    """Return all Hermes session rows ordered by effective last-activity timestamp descending."""
    tables = _sqlite_tables(conn)
    if "sessions" not in tables:
        return []
    cols = _sqlite_columns(conn, "sessions")
    if "id" not in cols:
        return []
    rows = [dict(r) for r in conn.execute("SELECT * FROM sessions").fetchall()]
    max_msg_ts: dict[str, float] = {}
    if rows and "messages" in tables:
        msg_cols = _sqlite_columns(conn, "messages")
        if {"session_id", "timestamp"}.issubset(msg_cols):
            # Group by typeof(timestamp) as well so mixed ISO TEXT and numeric
            # REAL/INTEGER timestamps never distort SQLite's MAX().
            for mrow in conn.execute(
                "SELECT session_id, MAX(timestamp) AS max_ts FROM messages"
                " WHERE timestamp IS NOT NULL GROUP BY session_id, typeof(timestamp)"
            ).fetchall():
                sid = mrow["session_id"]
                parsed = _to_epoch_s(mrow["max_ts"])
                if sid and parsed is not None:
                    prev = max_msg_ts.get(sid)
                    if prev is None or parsed > prev:
                        max_msg_ts[sid] = parsed
    scored: list[tuple[int, float, dict[str, Any], float | None]] = []
    for idx, row in enumerate(rows):
        sid = row.get("id")
        candidates = [
            ts
            for ts in (
                _to_epoch_s(row.get("updated_at")),
                _to_epoch_s(row.get("ended_at")),
                max_msg_ts.get(sid) if sid else None,
                _to_epoch_s(row.get("started_at")),
            )
            if ts is not None
        ]
        updated_s = max(candidates) if candidates else None
        scored.append((idx, updated_s if updated_s is not None else float("-inf"), row, updated_s))
    scored.sort(key=lambda item: (item[1], item[0]), reverse=True)
    return [(row, updated_s) for _, _, row, updated_s in scored]


def list_hermes_sessions(db: Path, limit: int = 15) -> list[dict]:
    """List recent Hermes sessions from ``state.db`` without modifying it."""
    if not db.is_file():
        raise ValueError(f"Hermes database not found: {db}")
    with closing(connect_sqlite_readonly(db, timeout=2.0)) as conn:
        try:
            conn.execute("BEGIN")
        except sqlite3.Error:
            pass
        ranked = _hermes_session_rows_with_activity(conn)
    out: list[dict] = []
    for row, updated_s in ranked[: max(1, int(limit))]:
        sid = row["id"]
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
    return out


def find_hermes_session_matches(
    db: Path, session_id: str
) -> tuple[list[dict], list[dict]]:
    """Return ``(exact_matches, substring_matches)`` for ``session_id`` in a Hermes DB."""
    if not db.is_file():
        return [], []
    with closing(connect_sqlite_readonly(db, timeout=2.0)) as conn:
        try:
            conn.execute("BEGIN")
        except sqlite3.Error:
            pass
        ranked = _hermes_session_rows_with_activity(conn)
    exact: list[dict] = []
    partial: list[dict] = []
    for row, updated_s in ranked:
        sid = str(row.get("id") or "")
        if not sid:
            continue
        item = {
            "id": sid,
            "title": (row.get("title") or "")[:48],
            "directory": row.get("cwd") or row.get("directory"),
            "updated": updated_s,
            "client": "hermes",
            "source_path": str(db),
        }
        if sid == session_id:
            exact.append(item)
        elif session_id in sid:
            partial.append(item)
    return exact, partial


def load_hermes_session(
    db: Path, session_id: str | None = "latest", log: Path | None = None
) -> tuple[dict, list[dict]]:
    """Read Hermes' durable messages and API-call receipts, without modifying it.

    Hermes stores reasoning/tool arguments separately. Its log adds input/output
    counts and API latency; completion clocks plus both counts identify a request
    even when the engine assigned an anonymous, shared-prefix session id.
    """
    if not db.is_file():
        raise ValueError(f"Hermes database not found: {db}")
    with closing(connect_sqlite_readonly(db, timeout=2.0)) as conn:
        try:
            conn.execute("BEGIN")
        except sqlite3.Error:
            pass
        tables = _sqlite_tables(conn)
        if "sessions" not in tables:
            raise ValueError("No Hermes sessions found")
        cols = _sqlite_columns(conn, "sessions")
        if "id" not in cols:
            raise ValueError("No Hermes sessions found")
        ranked = _hermes_session_rows_with_activity(conn)
        if not ranked:
            raise ValueError("No Hermes sessions found")
        if not session_id or session_id == "latest":
            session = ranked[0][0]
        else:
            exact = [row for row, _ in ranked if str(row.get("id") or "") == session_id]
            if exact:
                session = exact[0]
            else:
                partial = [row for row, _ in ranked if session_id in str(row.get("id") or "")]
                if not partial:
                    raise ValueError(f"Hermes session not found: {session_id}")
                if len(partial) > 1:
                    preview = ", ".join(str(r["id"]) for r in partial[:5])
                    raise ValueError(
                        f"Ambiguous Hermes session ID {session_id!r} (matches: {preview})"
                    )
                session = partial[0]
        resolved_id = session["id"]
        records: list[dict] = []
        if "messages" in tables:
            msg_cols = _sqlite_columns(conn, "messages")
            if "session_id" in msg_cols:
                order_parts = [c for c in ("timestamp", "id") if c in msg_cols]
                order_sql = ", ".join(order_parts) if order_parts else "rowid"
                records = [
                    dict(r)
                    for r in conn.execute(
                        f"SELECT * FROM messages WHERE session_id = ? ORDER BY {order_sql}",
                        (resolved_id,),
                    ).fetchall()
                ]
                if "timestamp" in msg_cols and len(records) > 1:
                    # Re-sort in Python so mixed ISO text and numeric epochs stay chronological.
                    indexed = list(enumerate(records))
                    if any(_to_epoch_s(r.get("timestamp")) is not None for _, r in indexed):
                        indexed.sort(
                            key=lambda pair: (
                                _to_epoch_s(pair[1].get("timestamp")) is None,
                                _to_epoch_s(pair[1].get("timestamp")) or 0.0,
                                pair[0],
                            )
                        )
                        records = [r for _, r in indexed]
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
    for idx, r in enumerate(records):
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
        msg_id = r.get("id")
        messages.append(
            {
                **r,
                "_id": str(msg_id) if msg_id is not None else str(idx),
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


def _peek_pi_header(path: Path) -> tuple[bool, str | None]:
    """Check whether ``path`` is a Pi transcript and read its session header id without full parse."""
    saw_pi_record = False
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                kind = obj.get("type")
                if kind == "session":
                    hid = obj.get("id")
                    return True, str(hid) if hid is not None and str(hid) else None
                if kind in {"message", "compaction"}:
                    saw_pi_record = True
    except OSError:
        return False, None
    return saw_pi_record, None


def _pi_active_lineage(records: list[dict]) -> list[dict]:
    """Return records on Pi's active branch from root to the current leaf."""
    entries = {r["id"]: r for r in records if r.get("id") and r.get("type") != "session"}
    if not entries:
        return [r for r in records if r.get("type") != "session"]
    lineage: list[dict] = []
    seen: set[str] = set()
    current = next((r for r in reversed(records) if r.get("id") in entries), None)
    while current and current["id"] not in seen:
        seen.add(current["id"])
        lineage.append(current)
        current = entries.get(current.get("parentId"))
    lineage.reverse()
    return lineage


def _pi_file_matches_id(path: Path, header_id: str | None, session_id: str) -> str | None:
    """Return ``'exact'``, ``'partial'``, or ``None`` for a Pi transcript against ``session_id``."""
    stem = path.stem
    if (header_id is not None and header_id == session_id) or stem == session_id:
        return "exact"
    if (header_id is not None and session_id in header_id) or session_id in stem:
        return "partial"
    return None


def _resolve_pi_file(path: Path, session_id: str | None = None) -> Path:
    if not path.exists():
        raise ValueError(f"Pi session not found: {path}")
    if path.is_file():
        is_pi, hid = _peek_pi_header(path)
        if not is_pi:
            raise ValueError(f"Not a Pi session transcript: {path}")
        if session_id and session_id != "latest":
            if _pi_file_matches_id(path, hid, session_id) is None:
                actual = hid or path.stem
                raise ValueError(
                    f"Pi session ID {session_id!r} does not match file {path} (session id: {actual!r})"
                )
        return path
    candidates = sorted(
        (p for p in path.rglob("*.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not session_id or session_id == "latest":
        for candidate in candidates:
            is_pi, _ = _peek_pi_header(candidate)
            if is_pi:
                return candidate
        raise ValueError(f"No Pi sessions found in: {path}")

    exact: list[tuple[Path, str]] = []
    partial: list[tuple[Path, str]] = []
    saw_any = False
    for candidate in candidates:
        is_pi, hid = _peek_pi_header(candidate)
        if not is_pi:
            continue
        saw_any = True
        match_kind = _pi_file_matches_id(candidate, hid, session_id)
        if match_kind == "exact":
            exact.append((candidate, hid or candidate.stem))
        elif match_kind == "partial":
            partial.append((candidate, hid or candidate.stem))
    if not saw_any:
        raise ValueError(f"No Pi sessions found in: {path}")
    if len(exact) == 1:
        return exact[0][0]
    if len(exact) > 1:
        preview = ", ".join(str(p.name) for p, _ in exact[:5])
        raise ValueError(f"Ambiguous Pi session ID {session_id!r} in {path} (matches: {preview})")
    if len(partial) == 1:
        return partial[0][0]
    if len(partial) > 1:
        preview = ", ".join(label for _, label in partial[:5])
        raise ValueError(f"Ambiguous Pi session ID {session_id!r} in {path} (matches: {preview})")
    raise ValueError(f"Pi session not found: {session_id} in {path}")


def find_pi_session_matches(
    session_id: str, *, pi_dir: Path | None = None
) -> tuple[list[dict], list[dict]]:
    """Return ``(exact_matches, substring_matches)`` for ``session_id`` across discovered Pi files."""
    exact: list[dict] = []
    partial: list[dict] = []
    for candidate in discover_pi_session_files(pi_dir, limit=500):
        is_pi, hid = _peek_pi_header(candidate)
        if not is_pi:
            continue
        match_kind = _pi_file_matches_id(candidate, hid, session_id)
        if match_kind is None:
            continue
        item = {
            "id": hid or candidate.stem,
            "title": candidate.stem[:48],
            "updated": candidate.stat().st_mtime,
            "client": "pi",
            "source_path": str(candidate),
        }
        if match_kind == "exact":
            exact.append(item)
        else:
            partial.append(item)
    return exact, partial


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
        lineage = _pi_active_lineage(records)
        ts_sources = [header, *lineage]
        ts_values: list[float] = []
        for rec in ts_sources:
            ts = _to_epoch_s(rec.get("timestamp"))
            if ts is not None:
                ts_values.append(ts)
            msg = rec.get("message")
            if isinstance(msg, dict):
                mts = _to_epoch_s(msg.get("timestamp"))
                if mts is not None:
                    ts_values.append(mts)
        updated = max(ts_values) if ts_values else candidate.stat().st_mtime
        out_tokens = 0
        has_output_tokens = False
        for r in lineage:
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
            raw_out = usage.get("output")
            if (
                isinstance(raw_out, (int, float))
                and not isinstance(raw_out, bool)
                and math.isfinite(float(raw_out))
            ):
                out_tokens += int(raw_out)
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
    lineage = _pi_active_lineage(records)
    tool_results = {
        r["message"]["toolCallId"]: r["message"]
        for r in lineage
        if isinstance(r.get("message"), dict)
        and r["message"].get("role") == "toolResult"
        and r["message"].get("toolCallId")
    }
    messages = []
    for idx, record in enumerate(lineage):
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
        stamp_s = _to_epoch_s(message.get("timestamp"))
        if stamp_s is None:
            stamp_s = _to_epoch_s(record.get("timestamp"))
        stamp = stamp_s * 1000.0 if stamp_s is not None else 0.0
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
                "_id": str(record.get("id") or idx),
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
