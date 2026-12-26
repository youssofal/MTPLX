"""MTPLX trace: first-class diagnosis tooling for agent/coding sessions.

Joins three local data sources into one timeline so a slow or misbehaving run
can be diagnosed in seconds instead of ad-hoc scripts:

  1. Serve request receipts   ~/.mtplx/logs/request-log-<port>.jsonl
  2. Flight-recorder events   ~/.mtplx/metrics/flight-<port>.jsonl and its .sqlite3 history
     (per-second samples: ev "s"/"mem", lifecycle: "begin"/"prefill"/"end"/"pc")
  3. OpenCode's database      ~/.local/share/opencode/opencode.db

Receipts carry the OpenCode session id (ses_...) via the session-headers
plugin, so modern joins are exact; older data falls back to time + token
cross-foot matching. Every view takes --json for machine consumption.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import mmap
import os
import re
import sqlite3
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any

LOGS_DIR = Path(os.path.expanduser("~/.mtplx/logs"))
METRICS_DIR = Path(os.path.expanduser("~/.mtplx/metrics"))
OPENCODE_DB = Path(os.path.expanduser("~/.local/share/opencode/opencode.db"))
_DEFAULT_OPENCODE_DB = OPENCODE_DB
AUTOPSY_DIR = METRICS_DIR / "autopsy"

_SPARK = "▁▂▃▄▅▆▇█"


# ---------------------------------------------------------------------------
# formatting helpers


def _fmt_clock(ts: float | None) -> str:
    if not ts:
        return "-"
    return _dt.datetime.fromtimestamp(ts, tz=_dt.UTC).astimezone().strftime("%m-%d %H:%M:%S")


def _fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"


def _fmt_secs(value: Any) -> str:
    return "-" if value is None else f"{float(value):.2f}"


def _fmt_tok(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def _sparkline(values: list[float], width: int = 60) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return ""
    if len(vals) > width:
        # average into `width` buckets so long runs stay readable
        bucket = len(vals) / width
        vals = [
            sum(vals[int(i * bucket) : max(int(i * bucket) + 1, int((i + 1) * bucket))])
            / max(1, len(vals[int(i * bucket) : max(int(i * bucket) + 1, int((i + 1) * bucket))]))
            for i in range(width)
        ]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return "".join(_SPARK[min(7, int((v - lo) / span * 7.999))] for v in vals)


def _print_kv_block(title: str, pairs: list[tuple[str, Any]]) -> None:
    rows = [(k, v) for k, v in pairs if v is not None]
    if not rows:
        return
    print(f"  {title}")
    for key, val in rows:
        print(f"    {key:<34} {val}")


# ---------------------------------------------------------------------------
# priority / inter-chunk prefill preemption telemetry helpers


def _safe_session_filename(session_id: Any, *, fallback: str = "session") -> str:
    """Sanitize a session identifier into a single safe filename component."""
    raw = str(session_id or "").replace("\x00", "")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-")
    if len(cleaned) > 120:
        cleaned = cleaned[:120].rstrip("._-")
    return cleaned or fallback


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _format_priority(value: Any) -> str | None:
    """Format an X-MTPLX-Priority value (numeric rank or string label)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        lowered = cleaned.lower()
        if lowered in {"high", "urgent", "interactive"}:
            return "high"
        if lowered in {"normal", "default", "standard"}:
            return "normal"
        if lowered in {"low", "background", "batch"}:
            return "low"
        try:
            num = int(cleaned)
        except ValueError:
            return cleaned
    elif isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return None
        num = int(value)
    else:
        return str(value)
    if num == 1:
        return "high"
    if num == 0:
        return "normal"
    if num == -1:
        return "low"
    if num > 0:
        return f"high ({num})"
    return f"low ({num})"


def _extract_scheduler_preemption(payload: dict | None) -> dict[str, Any]:
    """Extract scheduler priority, queue, and prefill preemption counters from flight/health payloads."""
    if not isinstance(payload, dict):
        return {}
    sources: list[dict[str, Any]] = [payload]
    for container_key in ("health", "scheduler"):
        nested = payload.get(container_key)
        if isinstance(nested, dict):
            sources.append(nested)
            if isinstance(nested.get("telemetry"), dict):
                sources.append(nested["telemetry"])
            if isinstance(nested.get("scheduler"), dict):
                sched = nested["scheduler"]
                sources.append(sched)
                if isinstance(sched.get("telemetry"), dict):
                    sources.append(sched["telemetry"])
    out: dict[str, Any] = {}
    for src in sources:
        if "active_priority" not in out and src.get("active_priority") is not None:
            prio = src["active_priority"]
            if not isinstance(prio, bool) and (
                not isinstance(prio, float) or math.isfinite(prio)
            ):
                out["active_priority"] = prio
                label = _format_priority(prio)
                if label is not None:
                    out["active_priority_label"] = label
        if "prefill_preemptions" not in out and src.get("prefill_preemptions") is not None:
            val = src["prefill_preemptions"]
            if _is_finite_number(val):
                out["prefill_preemptions"] = int(val)
        if "prefill_preemption_wait_s" not in out and src.get("prefill_preemption_wait_s") is not None:
            val = src["prefill_preemption_wait_s"]
            if _is_finite_number(val):
                out["prefill_preemption_wait_s"] = round(float(val), 6)
        for int_key in ("foreground_pending", "idle_pending", "persistence_pending"):
            if int_key not in out and src.get(int_key) is not None:
                val = src[int_key]
                if _is_finite_number(val):
                    out[int_key] = int(val)
        if "active_queue_wait_s" not in out and src.get("active_queue_wait_s") is not None:
            val = src["active_queue_wait_s"]
            if _is_finite_number(val):
                out["active_queue_wait_s"] = round(float(val), 6)
    return out


def _extract_priority_telemetry(receipt: dict | None) -> dict[str, Any]:
    """Return per-request X-MTPLX-Priority and per-request preemption fields on a receipt.

    Deliberately reads only top-level per-request receipt fields and never descends into
    nested ``scheduler`` / ``health`` blocks, which hold cumulative daemon-lifetime counters.
    """
    if not isinstance(receipt, dict):
        return {}
    out: dict[str, Any] = {}
    raw_priority = receipt.get("request_priority")
    if raw_priority is None:
        raw_priority = receipt.get("x_mtplx_priority")
    if raw_priority is not None and not isinstance(raw_priority, bool):
        if not isinstance(raw_priority, float) or math.isfinite(raw_priority):
            out["request_priority"] = raw_priority
            label = _format_priority(raw_priority)
            if label is not None:
                out["priority_label"] = label
    active_prio = receipt.get("active_priority")
    if active_prio is not None and not isinstance(active_prio, bool):
        if not isinstance(active_prio, float) or math.isfinite(active_prio):
            out["active_priority"] = active_prio
            alabel = _format_priority(active_prio)
            if alabel is not None:
                out["active_priority_label"] = alabel
    raw_preempt = receipt.get("prefill_preemptions")
    if _is_finite_number(raw_preempt):
        out["prefill_preemptions"] = int(raw_preempt)
    raw_wait = receipt.get("prefill_preemption_wait_s")
    if _is_finite_number(raw_wait):
        out["prefill_preemption_wait_s"] = round(float(raw_wait), 6)
    return out


def _record_daemon_instance(record: dict[str, Any]) -> tuple[Any, Any] | None:
    """Return ``(pid, launch_id)`` when present on a runtime/health record."""
    if not isinstance(record, dict):
        return None
    health = record.get("health") if isinstance(record.get("health"), dict) else record
    startup = health.get("startup") if isinstance(health.get("startup"), dict) else None
    if not startup:
        return None
    pid = startup.get("pid")
    launch_id = startup.get("launch_id")
    if pid is None and not launch_id:
        return None
    return (pid, launch_id)


def _extract_record_port(record: dict[str, Any]) -> int | None:
    """Extract an explicit or embedded daemon port from a system/runtime record."""
    if not isinstance(record, dict):
        return None
    for key in ("port", "server_port", "daemon_port", "_inferred_port"):
        raw = record.get(key)
        if _is_finite_number(raw) and int(raw) > 0:
            return int(raw)
    for container_key in ("health", "startup"):
        nested = record.get(container_key)
        if isinstance(nested, dict):
            raw = nested.get("port")
            if _is_finite_number(raw) and int(raw) > 0:
                return int(raw)
            startup = nested.get("startup")
            if isinstance(startup, dict):
                raw = startup.get("port")
                if _is_finite_number(raw) and int(raw) > 0:
                    return int(raw)
    for url_key in ("url", "base_url", "server_url"):
        raw_url = record.get(url_key)
        if isinstance(raw_url, str) and raw_url.strip():
            match = re.search(r":(\d+)(?:/|$)", raw_url.strip())
            if match:
                parsed = int(match.group(1))
                if parsed > 0:
                    return parsed
    return None


def _scope_system_records(
    records: Iterable[dict],
    *,
    start_s: float | None,
    end_s: float | None,
    pad_s: float = 5.0,
    port: int | None = None,
) -> list[dict]:
    """Filter ``system.jsonl`` records to a session/request window and matching daemon port.

    Never leaks samples from another port: drops samples whose explicit or
    inferred runtime port differs from ``port``, as well as untagged samples
    in a port-tagged log whose runtime port does not match.
    """
    if start_s is None or end_s is None:
        return []
    lo = float(start_s) - float(pad_s)
    hi = float(end_s) + float(pad_s)
    rec_list = [rec for rec in records if isinstance(rec, dict)]
    target_port = int(port) if _is_finite_number(port) and int(port) > 0 else None

    first_runtime_port: int | None = None
    any_known_port = False
    for rec in rec_list:
        rec_port = _extract_record_port(rec)
        if rec_port is not None:
            any_known_port = True
            if first_runtime_port is None and rec.get("ev") == "runtime":
                first_runtime_port = rec_port

    scoped: list[dict] = []
    current_port: int | None = None
    current_instance: tuple[Any, Any] | None = None
    for rec in rec_list:
        if rec.get("ev") == "runtime":
            current_port = _extract_record_port(rec)
            current_instance = _record_daemon_instance(rec)
        rec_port = _extract_record_port(rec)
        effective_port = (
            rec_port
            if rec_port is not None
            else (current_port if current_port is not None else first_runtime_port)
        )
        if target_port is not None:
            if effective_port is not None and effective_port != target_port:
                continue
            if effective_port is None and any_known_port:
                continue
        raw_ts = rec.get("ts")
        if not _is_finite_number(raw_ts):
            continue
        ts = float(raw_ts)
        if lo <= ts <= hi:
            enriched = dict(rec)
            if current_instance is not None and "_daemon_instance" not in enriched:
                enriched["_daemon_instance"] = current_instance
            if effective_port is not None and "_inferred_port" not in enriched:
                enriched["_inferred_port"] = effective_port
            scoped.append(enriched)
    return scoped


def _monotonic_delta(
    samples: list[tuple[float, tuple[Any, Any] | None]],
) -> tuple[float | None, int]:
    """Compute a restart-safe cumulative counter delta across ordered ``(value, instance)`` samples.

    Returns ``(delta, restart_count)``. With fewer than 2 samples the delta is unknown (``None``).
    When a daemon restart occurs (either the daemon instance changes or the counter drops below
    the previous observation), the post-restart counter value is counted from zero rather than
    producing a negative or dropped delta.
    """
    if len(samples) < 2:
        return None, 0
    total = 0.0
    restarts = 0
    prev_val, prev_inst = samples[0]
    for val, inst in samples[1:]:
        inst_changed = inst is not None and prev_inst is not None and inst != prev_inst
        if inst_changed or val < prev_val:
            restarts += 1
            if val >= 0:
                total += val
        else:
            total += val - prev_val
        prev_val = val
        if inst is not None:
            prev_inst = inst
    return total, restarts


def _summarize_health_preemptions(records: Iterable[dict]) -> dict[str, Any] | None:
    """Aggregate scheduler priority and restart-safe prefill preemption deltas from system logs."""
    rows: list[tuple[float | None, int, dict[str, Any], tuple[Any, Any] | None]] = []
    current_instance: tuple[Any, Any] | None = None
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        inst = rec.get("_daemon_instance")
        if inst is None:
            detected = _record_daemon_instance(rec)
            if detected is not None:
                current_instance = detected
            inst = current_instance
        else:
            current_instance = inst
        item = _extract_scheduler_preemption(rec)
        if not item:
            continue
        raw_ts = rec.get("ts")
        ts = float(raw_ts) if _is_finite_number(raw_ts) else None
        rows.append((ts, idx, item, inst))
    if not rows:
        return None
    if any(ts is not None for ts, _, _, _ in rows):
        rows.sort(key=lambda r: (r[0] is None, r[0] or 0.0, r[1]))
    extracted = [r[2] for r in rows]
    count_samples = [
        (float(item["prefill_preemptions"]), inst)
        for _, _, item, inst in rows
        if _is_finite_number(item.get("prefill_preemptions"))
    ]
    wait_samples = [
        (float(item["prefill_preemption_wait_s"]), inst)
        for _, _, item, inst in rows
        if _is_finite_number(item.get("prefill_preemption_wait_s"))
    ]
    priorities = [
        item["active_priority"]
        for item in extracted
        if item.get("active_priority") is not None
    ]
    observed_labels: list[str] = []
    for prio in priorities:
        label = _format_priority(prio)
        if label and label not in observed_labels:
            observed_labels.append(label)
    summary: dict[str, Any] = {"samples": len(extracted)}
    restarts = 0
    if count_samples:
        counts = [int(v) for v, _ in count_samples]
        summary["prefill_preemptions"] = counts[-1]
        summary["max_prefill_preemptions"] = max(counts)
        delta_c, restarts_c = _monotonic_delta(count_samples)
        restarts = max(restarts, restarts_c)
        if delta_c is not None:
            summary["prefill_preemptions_delta"] = int(round(delta_c))
    if wait_samples:
        waits = [v for v, _ in wait_samples]
        summary["prefill_preemption_wait_s"] = round(waits[-1], 6)
        summary["max_prefill_preemption_wait_s"] = round(max(waits), 6)
        delta_w, restarts_w = _monotonic_delta(wait_samples)
        restarts = max(restarts, restarts_w)
        if delta_w is not None:
            summary["prefill_preemption_wait_delta_s"] = round(delta_w, 6)
    if restarts:
        summary["restarts"] = restarts
    if priorities:
        summary["active_priority"] = priorities[-1]
        summary["active_priority_label"] = _format_priority(priorities[-1])
    if observed_labels:
        summary["observed_priorities"] = observed_labels
    latest = extracted[-1]
    for qkey in ("foreground_pending", "idle_pending", "persistence_pending", "active_queue_wait_s"):
        if qkey in latest:
            summary[qkey] = latest[qkey]
    return summary


# ---------------------------------------------------------------------------
# data loading


def _detect_port(explicit: int | None) -> int | None:
    if explicit:
        return explicit
    candidates = sorted(
        LOGS_DIR.glob("request-log-*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for path in candidates:
        match = re.match(r"request-log-(\d+)\.jsonl", path.name)
        if match:
            return int(match.group(1))
    return None


def _load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return records


def _load_receipts(port: int, since_s: float | None = None, *, path: str | None = None) -> list[dict]:
    records = _load_rotated(Path(path).expanduser() if path else LOGS_DIR / f"request-log-{port}.jsonl")
    if since_s is not None:
        records = [r for r in records if float(r.get("logged_at_s") or 0) >= since_s]
    return records


def _log_parts(path: Path) -> list[Path]:
    generations = []
    for candidate in path.parent.glob(path.name + ".*"):
        suffix = candidate.name.rsplit(".", 1)[-1]
        if suffix.isdigit():
            generations.append((int(suffix), candidate))
    return [path, *(part for _, part in sorted(generations))]


def _load_rotated(path: Path) -> list[dict]:
    return [row for part in reversed(_log_parts(path)) for row in _load_jsonl(part)]


def _recent_rows(path: Path, needle: str = "") -> Iterable[dict]:
    """Read JSONL backwards, skipping unrelated lines before decoding large receipts."""
    key = needle.encode()
    for part in _log_parts(path):
        try:
            with part.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
                end = len(data)
                while end > 0:
                    hit = data.rfind(key, 0, end) if key else end - 1
                    if hit < 0:
                        break
                    start = data.rfind(b"\n", 0, hit) + 1
                    stop = data.find(b"\n", hit, end)
                    line = data[start:stop if stop >= 0 else end]
                    end = start - 1
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        yield row
        except (OSError, ValueError):  # Missing or empty rotation.
            continue


def _port_from_log_filename(path: str | Path | None) -> int | None:
    """Parse the daemon port from explicit ``request-log-<port>.jsonl`` / ``flight-<port>.jsonl`` paths."""
    if not path:
        return None
    name = Path(str(path)).expanduser().name
    match = re.match(r"^(?:request-log|flight)-(\d+)\.jsonl(?:\.\d+)?$", name)
    if match:
        parsed = int(match.group(1))
        return parsed if parsed > 0 else None
    return None


def _source_port(args: argparse.Namespace) -> int | None:
    port = getattr(args, "port", None)
    if port:
        return int(port)
    request_log = getattr(args, "request_log", None)
    if request_log:
        inferred = _port_from_log_filename(request_log)
        if inferred is not None:
            return inferred
        flight_log = getattr(args, "flight_log", None)
        inferred_flight = _port_from_log_filename(flight_log)
        if inferred_flight is not None:
            return inferred_flight
        return 0
    port = _detect_port(port)
    if port is None and getattr(args, "trace_action", None) in ("history", "request"):
        for db in sorted(METRICS_DIR.glob("flight-*.jsonl.sqlite3"), key=lambda p: p.stat().st_mtime, reverse=True):
            if inferred := _port_from_log_filename(db.stem):
                return inferred
    return port


def _resolve_opencode_db(args: argparse.Namespace) -> tuple[Path, bool]:
    db_arg = getattr(args, "db", None)
    if db_arg is None:
        return OPENCODE_DB, True
    candidate = Path(db_arg).expanduser()
    if candidate == _DEFAULT_OPENCODE_DB and OPENCODE_DB != _DEFAULT_OPENCODE_DB:
        return OPENCODE_DB, True
    return candidate, candidate == OPENCODE_DB


def _load_flight(port: int, since_s: float | None = None, *, path: str | None = None) -> list[dict]:
    """Flight events oldest-first across the rotation cascade
    (flight-<port>.jsonl.N .. .1, then the live file)."""
    events = _load_rotated(Path(path).expanduser() if path else METRICS_DIR / f"flight-{port}.jsonl")
    if since_s is not None:
        events = [e for e in events if float(e.get("ts") or 0) >= since_s]
    return events


def _flight_by_rid(events: Iterable[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for event in events:
        rid = event.get("rid")
        if rid:
            grouped.setdefault(rid, []).append(event)
    return grouped


def _opencode_connect(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.is_file():
        return None
    from .trace_clients import connect_sqlite_readonly

    return connect_sqlite_readonly(db_path, timeout=2.0)


def _opencode_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    return {row[0] for row in rows}


def _opencode_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _inline_parts_from_data(message_id: str, data: dict) -> list[dict]:
    content = data.get("content")
    parts: list[dict] = []
    if isinstance(content, list):
        for idx, item in enumerate(content):
            if isinstance(item, dict):
                part = dict(item)
                part.setdefault("_id", f"{message_id}:{idx}")
                parts.append(part)
            elif isinstance(item, str) and item:
                parts.append({"_id": f"{message_id}:{idx}", "type": "text", "text": item})
    if not parts and isinstance(data.get("text"), str) and data["text"]:
        parts.append({"_id": f"{message_id}:0", "type": "text", "text": data["text"]})
    return parts


def _opencode_session_sort_ts(row: dict) -> float:
    from .trace_clients import _to_epoch_s

    for key in ("time_updated", "time_created"):
        val = row.get(key)
        if _is_finite_number(val):
            return float(val)
        parsed = _to_epoch_s(val)
        if parsed is not None:
            return parsed * 1000.0
    return 0.0


def _opencode_session_updated_s(row: dict) -> float:
    from .trace_clients import _to_epoch_s

    for key in ("time_updated", "time_created"):
        val = row.get(key)
        if _is_finite_number(val):
            return float(val) / 1000.0
        parsed = _to_epoch_s(val)
        if parsed is not None:
            return parsed
    return 0.0


_OPENCODE_SESSION_COLS = (
    "id",
    "title",
    "directory",
    "time_created",
    "time_updated",
    "tokens_input",
    "tokens_output",
    "tokens_reasoning",
    "tokens_cache_read",
)


def _opencode_all_sessions(conn: sqlite3.Connection) -> list[dict]:
    """Union ``session_v2`` and legacy ``session``, preferring ``session_v2`` per id."""
    tables = _opencode_tables(conn)
    by_id: dict[str, dict] = {}
    for table in ("session_v2", "session"):
        if table not in tables:
            continue
        cols = _opencode_columns(conn, table)
        if "id" not in cols:
            continue
        select_cols = [c for c in _OPENCODE_SESSION_COLS if c in cols]
        rows = conn.execute(f"SELECT {', '.join(select_cols)} FROM {table}").fetchall()
        for r in rows:
            item = dict(r)
            sid = item.get("id")
            if sid and sid not in by_id:
                for col in _OPENCODE_SESSION_COLS:
                    item.setdefault(col, None)
                by_id[sid] = item
    merged = list(by_id.values())
    merged.sort(key=_opencode_session_sort_ts, reverse=True)
    return merged


def _opencode_sessions(conn: sqlite3.Connection, limit: int = 15) -> list[dict]:
    return _opencode_all_sessions(conn)[: max(1, int(limit))]


def _opencode_session_row(conn: sqlite3.Connection, session_id: str) -> dict | None:
    tables = _opencode_tables(conn)
    for table in ("session_v2", "session"):
        if table not in tables:
            continue
        cols = _opencode_columns(conn, table)
        if "id" not in cols:
            continue
        row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (session_id,)).fetchone()
        if row:
            return dict(row)
    return None


def _latest_opencode_session(conn: sqlite3.Connection) -> str | None:
    sessions = _opencode_sessions(conn, limit=1)
    return sessions[0]["id"] if sessions else None


def _opencode_messages(conn: sqlite3.Connection, session_id: str) -> list[dict]:
    tables = _opencode_tables(conn)
    if "session_message" in tables:
        msg_cols = _opencode_columns(conn, "session_message")
        has_updated = "time_updated" in msg_cols
        updated_expr = "time_updated" if has_updated else "NULL AS time_updated"
        rows = conn.execute(
            f"SELECT id, type, seq, time_created, {updated_expr}, data FROM session_message"
            " WHERE session_id = ? ORDER BY seq ASC, time_created ASC",
            (session_id,),
        ).fetchall()
        if rows:
            part_ids: set[str] = set()
            if "session_part" in tables:
                part_ids = {
                    r[0]
                    for r in conn.execute(
                        "SELECT DISTINCT message_id FROM session_part WHERE session_id = ?",
                        (session_id,),
                    ).fetchall()
                }
            messages = []
            for row in rows:
                try:
                    data = json.loads(row["data"])
                except (TypeError, json.JSONDecodeError):
                    continue
                if not isinstance(data, dict):
                    continue
                msg_type = row["type"]
                data["_id"] = row["id"]
                data.setdefault("_client", "opencode")
                if msg_type == "compaction":
                    data["_opencode_type"] = "compaction"
                    data["role"] = "assistant"
                    data["_request_kind"] = "compaction"
                    summary = data.get("summary")
                    data["_compaction"] = {
                        "status": data.get("status"),
                        "reason": data.get("reason"),
                        "summary_chars": len(summary) if isinstance(summary, str) else 0,
                    }
                    raw_time = data.get("time") if isinstance(data.get("time"), dict) else {}
                    created_ms = raw_time.get("created") or row["time_created"] or 0
                    completed_ms = raw_time.get("completed")
                    if completed_ms is None and row["time_updated"]:
                        if (
                            data.get("status") == "completed"
                            or row["time_updated"] != row["time_created"]
                        ):
                            completed_ms = row["time_updated"]
                    msg_time = {**raw_time, "created": created_ms}
                    if completed_ms is not None:
                        msg_time["completed"] = completed_ms
                    data["time"] = msg_time
                    data["_time_created_s"] = (created_ms or 0) / 1000.0
                    if data.get("status") in {"error", "aborted", "failed", "cancelled"}:
                        data.setdefault("error", data.get("status"))
                        data.setdefault("finish", data.get("status"))
                    if row["id"] not in part_ids:
                        inline = _inline_parts_from_data(row["id"], data)
                        if not inline and isinstance(summary, str) and summary:
                            inline = [{"_id": f"{row['id']}:0", "type": "text", "text": summary}]
                        if inline:
                            data.setdefault("_parts", inline)
                else:
                    if msg_type:
                        data.setdefault("role", msg_type)
                    data["_time_created_s"] = (row["time_created"] or 0) / 1000.0
                    if row["id"] not in part_ids:
                        inline = _inline_parts_from_data(row["id"], data)
                        if inline:
                            data.setdefault("_parts", inline)
                messages.append(data)
            return messages
    if "message" not in tables:
        return []
    rows = conn.execute(
        "SELECT id, time_created, data FROM message WHERE session_id = ?"
        " ORDER BY time_created ASC",
        (session_id,),
    ).fetchall()
    messages = []
    for row in rows:
        try:
            data = json.loads(row["data"])
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        data["_id"] = row["id"]
        data.setdefault("_client", "opencode")
        data["_time_created_s"] = (row["time_created"] or 0) / 1000.0
        messages.append(data)
    return messages


def _opencode_parts(
    conn: sqlite3.Connection | None,
    message_id: str,
    *,
    message: dict | None = None,
) -> list[dict]:
    if conn is None:
        if message is not None:
            if "_parts" in message and isinstance(message["_parts"], list):
                return list(message["_parts"])
            return _inline_parts_from_data(message_id, message)
        return []
    tables = _opencode_tables(conn)
    if "session_part" in tables:
        rows = conn.execute(
            "SELECT message_id, ordinal, type, call_id, time_created, data FROM session_part"
            " WHERE message_id = ? ORDER BY ordinal ASC, time_created ASC",
            (message_id,),
        ).fetchall()
        if rows:
            parts = []
            for row in rows:
                try:
                    data = json.loads(row["data"])
                except (TypeError, json.JSONDecodeError):
                    continue
                data["_id"] = f"{row['message_id']}:{row['ordinal']}"
                if row["type"]:
                    data.setdefault("type", row["type"])
                if row["call_id"]:
                    data.setdefault("callID", row["call_id"])
                parts.append(data)
            return parts
    if message is not None:
        if "_parts" in message and isinstance(message["_parts"], list):
            return list(message["_parts"])
        inline = _inline_parts_from_data(message_id, message)
        if inline:
            return inline
    if "session_message" in tables:
        row = conn.execute(
            "SELECT data FROM session_message WHERE id = ?",
            (message_id,),
        ).fetchone()
        if row:
            try:
                data = json.loads(row["data"])
            except (TypeError, json.JSONDecodeError):
                data = None
            if isinstance(data, dict):
                inline = _inline_parts_from_data(message_id, data)
                if inline:
                    return inline
    if "part" not in tables:
        return []
    rows = conn.execute(
        "SELECT id, time_created, data FROM part WHERE message_id = ?"
        " ORDER BY time_created ASC",
        (message_id,),
    ).fetchall()
    parts = []
    for row in rows:
        try:
            data = json.loads(row["data"])
        except (TypeError, json.JSONDecodeError):
            continue
        data["_id"] = row["id"]
        parts.append(data)
    return parts


def _message_parts(conn: sqlite3.Connection | None, message: dict) -> list[dict]:
    msg_id = str(message.get("_id") or "")
    if conn is None or isinstance(message.get("_parts"), list):
        if isinstance(message.get("_parts"), list):
            return list(message["_parts"])
        return _inline_parts_from_data(msg_id, message)
    return _opencode_parts(conn, msg_id, message=message)


# ---------------------------------------------------------------------------
# joining

def _msg_tokens(message: dict) -> dict:
    tokens = message.get("tokens") or {}
    cache = tokens.get("cache") or {}
    return {
        "input": tokens.get("input") or 0,
        "output": tokens.get("output") or 0,
        "reasoning": tokens.get("reasoning") or 0,
        "cache_read": cache.get("read") or 0,
    }


def _match_receipt(message: dict, receipts: list[dict], used: set[int]) -> dict | None:
    """Best receipt for an assistant message: exact session ids narrow the pool,
    then nearest logged_at_s to the message completion, with a token cross-foot
    tiebreak (completion_tokens ~ output+reasoning) for historical fuzzy joins."""
    if message.get("_request_kind") == "compaction":
        usage = message.get("usage") or {}
        has_usage = usage.get("input") is not None and usage.get("output") is not None
        if message.get("_client") == "pi" or has_usage:
            completed = (message.get("time", {}).get("completed") or 0) / 1000
            if not completed or not has_usage:
                return None
            prompt = usage["input"] + (usage.get("cacheRead") or 0)
            matches = [(i, r) for i, r in enumerate(receipts) if i not in used
                       and r.get("prompt_tokens") == prompt
                       and r.get("completion_tokens") == usage["output"]
                       and abs(float(r.get("logged_at_s") or 0) - completed) <= 3]
            if len(matches) != 1:
                return None
            used.add(matches[0][0])
            return matches[0][1]
    if message.get("_client") == "hermes":
        counts = message.get("_hermes_api_counts")
        if not counts:
            return None
        completed = message["time"]["completed"] / 1000
        created = message["time"].get("created", message["time"]["completed"]) / 1000
        matches = [(i, r) for i, r in enumerate(receipts) if i not in used
                   and [r.get("prompt_tokens"), r.get("completion_tokens")] == list(counts)
                   and created - 1 <= float(r.get("logged_at_s") or 0) <= completed + 3]
        if len(matches) != 1:
            return None
        used.add(matches[0][0])
        return matches[0][1]
    parent_entry = message.get("_parent_entry_id")
    if parent_entry:
        exact = [(i, r) for i, r in enumerate(receipts) if i not in used
                 and r.get("request_client_entry_id") == parent_entry]
        # Retries may share a leaf. Do not claim an exact join when ambiguous.
        if len(exact) == 1:
            used.add(exact[0][0])
            return exact[0][1]
    msg_time = message.get("time") or {}
    completed_s = (msg_time.get("completed") or 0) / 1000.0
    created_s = (msg_time.get("created") or 0) / 1000.0
    if not created_s:
        return None
    tokens = _msg_tokens(message)
    expected = tokens["output"] + tokens["reasoning"]
    best, best_score = None, None
    for idx, receipt in enumerate(receipts):
        if idx in used:
            continue
        turn = receipt.get("request_client_turn_id")
        if turn and message.get("parentID") and turn != message["parentID"]:
            continue
        logged = float(receipt.get("logged_at_s") or 0)
        anchor = completed_s or (created_s + float(receipt.get("request_elapsed_s") or 0))
        gap = abs(logged - anchor)
        if gap > 900:
            continue
        score = gap
        if expected:
            comp = int(receipt.get("completion_tokens") or 0)
            drift = abs(comp - expected)
            if drift <= 8:
                score -= 120  # strong cross-foot agreement dominates clock drift
            else:
                score += min(drift / 50.0, 120)
        if best_score is None or score < best_score:
            best, best_score = idx, score
    if best is None:
        return None
    used.add(best)
    return receipts[best]


def _join_session(
    conn: sqlite3.Connection | None, session_id: str, receipts: list[dict], flight: list[dict],
    *, session: dict | None = None, messages: list[dict] | None = None,
) -> dict:
    if session is None:
        session = _opencode_session_row(conn, session_id) or {"id": session_id}
    if messages is None:
        messages = _opencode_messages(conn, session_id)
    scoped = [r for r in receipts if r.get("session_id") == session_id]
    pool = scoped or receipts
    flight_rids = _flight_by_rid(flight)
    used: set[int] = set()
    turns = []
    turn_no = 0
    for message in messages:
        role = message.get("role")
        if role == "user":
            turns.append({"kind": "user", "message": message})
            continue
        if role == "compaction":
            message = {**message, "role": "assistant", "_request_kind": "compaction"}
            role = "assistant"
        if role != "assistant":
            continue
        turn_no += 1
        receipt = _match_receipt(message, pool, used)
        rid = (receipt or {}).get("request_id")
        if message.get("_request_kind") == "compaction" and (
            message.get("_client") == "pi"
            or not (message.get("time") or {}).get("created")
        ):
            begins = [e["ts"] for e in flight_rids.get(rid, []) if e.get("ev") == "begin" and e.get("ts")]
            elapsed = (receipt or {}).get("request_elapsed_s")
            started = (min(begins) if begins else
                       receipt["logged_at_s"] - elapsed if elapsed is not None else None)
            # Pi persists compaction only when it completes. Its entry clock
            # is not the request start; use engine evidence or leave it unknown.
            raw_time = message.get("time") if isinstance(message.get("time"), dict) else {}
            message = {**message, "_time_created_s": started,
                       "time": {**raw_time, "created": started * 1000 if started is not None else None}}
        is_pi_compaction = (
            message.get("_request_kind") == "compaction" and message.get("_client") == "pi"
        )
        is_oc_compaction = (
            message.get("_request_kind") == "compaction" and message.get("_client") != "pi"
        )
        turns.append(
            {
                "kind": "assistant",
                "turn": turn_no,
                "message": message,
                "receipt": receipt,
                "join": ("Pi compaction input/output tokens and completion clock" if receipt and is_pi_compaction
                         else "OpenCode compaction session/time" if receipt and is_oc_compaction
                         else "Hermes input/output tokens and completion clock" if receipt and message.get("_client") == "hermes"
                         else "exact Pi parent entry" if receipt and message.get("_parent_entry_id")
                         and receipt.get("request_client_entry_id") == message["_parent_entry_id"]
                         and sum(r.get("request_client_entry_id") == message["_parent_entry_id"] for r in pool) == 1
                         else "exact client turn; request by time/tokens" if receipt and receipt.get("request_client_turn_id")
                         else "session/time/tokens"),
                "flight": flight_rids.get(rid, []) if rid else [],
            }
        )
    modes = {t["join"] for t in turns if t["kind"] == "assistant" and t.get("receipt")}
    return {"session": session, "turns": turns, "receipt_pool_scoped": bool(scoped),
            "join_mode": next(iter(modes)) if len(modes) == 1 else "mixed joins; see per-request evidence",
            "unmatched_receipts": [r for i, r in enumerate(pool) if i not in used]}


def _opencode_session_entries(db_path: Path, *, limit: int = 15) -> list[dict]:
    if not db_path.is_file():
        return []
    conn = _opencode_connect(db_path)
    if conn is None:
        return []
    try:
        raw_rows = _opencode_sessions(conn, limit=limit)
    finally:
        conn.close()
    return [
        {
            "id": row["id"],
            "title": (row.get("title") or "")[:48],
            "directory": row.get("directory"),
            "updated": _opencode_session_updated_s(row),
            "tokens_output": row.get("tokens_output"),
            "tokens_reasoning": row.get("tokens_reasoning"),
            "client": "opencode",
            "_opencode_db": str(db_path),
        }
        for row in raw_rows
    ]


def _find_opencode_session_matches(
    conn: sqlite3.Connection, ident: str
) -> tuple[list[dict], list[dict]]:
    all_rows = _opencode_all_sessions(conn)
    exact: list[dict] = []
    partial: list[dict] = []
    for row in all_rows:
        sid = str(row.get("id") or "")
        if not sid:
            continue
        item = {
            "id": sid,
            "title": (row.get("title") or "")[:48],
            "directory": row.get("directory"),
            "updated": _opencode_session_updated_s(row),
            "client": "opencode",
        }
        if sid == ident:
            exact.append(item)
        elif ident in sid:
            partial.append(item)
    return exact, partial


def _open_selected_session(
    selected: dict,
    args: argparse.Namespace,
    *,
    opencode_db: Path | None = None,
) -> tuple[sqlite3.Connection | None, dict, list[dict]]:
    from .trace_clients import load_hermes_session, load_pi_session

    client = selected.get("client")
    if client == "opencode":
        db_path = Path(selected.get("_opencode_db") or opencode_db or OPENCODE_DB)
        conn = _opencode_connect(db_path)
        if conn is None:
            raise ValueError(f"OpenCode database not found: {db_path}")
        try:
            sid = selected["id"]
            session = _opencode_session_row(conn, sid)
            if session is None:
                conn.close()
                raise ValueError(f"OpenCode session not found: {sid}")
            session.setdefault("client", "opencode")
            messages = _opencode_messages(conn, sid)
            return conn, session, messages
        except Exception:
            conn.close()
            raise
    source_path = Path(selected["source_path"])
    if client == "hermes":
        log = getattr(args, "hermes_log", None)
        session, messages = load_hermes_session(
            source_path,
            selected["id"],
            Path(log).expanduser() if log else None,
        )
        return None, session, messages
    session, messages = load_pi_session(source_path, session_id=selected.get("id"))
    return None, session, messages


def _load_client_session(
    args: argparse.Namespace,
) -> tuple[sqlite3.Connection | None, dict, list[dict]]:
    from .trace_clients import (
        discover_hermes_dbs,
        discover_local_sessions,
        find_hermes_session_matches,
        find_pi_session_matches,
        load_hermes_session,
        load_pi_session,
    )

    session_arg = getattr(args, "session", None) or "latest"
    hermes_db = getattr(args, "hermes_db", None)
    if hermes_db:
        log = getattr(args, "hermes_log", None)
        session, messages = load_hermes_session(
            Path(hermes_db).expanduser(),
            session_arg,
            Path(log).expanduser() if log else None,
        )
        return None, session, messages
    pi_path = getattr(args, "pi_session", None)
    if pi_path:
        session, messages = load_pi_session(Path(pi_path).expanduser(), session_id=session_arg)
        return None, session, messages

    db_path, is_default_db = _resolve_opencode_db(args)
    if not is_default_db:
        if not db_path.is_file():
            raise ValueError(f"OpenCode database not found: {db_path}")
        conn = _opencode_connect(db_path)
        assert conn is not None
        try:
            session_id = _resolve_session_arg(conn, session_arg)
            if not session_id:
                if session_arg == "latest":
                    raise ValueError("no OpenCode sessions found")
                raise ValueError(f"OpenCode session not found: {session_arg}")
            session = _opencode_session_row(conn, session_id)
            if session is None:
                raise ValueError(f"OpenCode session not found: {session_arg}")
            session.setdefault("client", "opencode")
            messages = _opencode_messages(conn, session_id)
            return conn, session, messages
        except Exception:
            conn.close()
            raise

    # Default auto-discovery: merge OpenCode, Pi, and Hermes by recency.
    if session_arg == "latest":
        candidates: list[dict] = []
        if db_path.is_file():
            try:
                candidates.extend(_opencode_session_entries(db_path, limit=5))
            except (OSError, ValueError, sqlite3.Error):
                pass
        candidates.extend(discover_local_sessions(limit=5))
        if not candidates:
            if not db_path.is_file():
                raise ValueError(
                    f"No local sessions found (OpenCode database not found: {db_path}; "
                    "pass --pi-session, --hermes-db, or --db)"
                )
            raise ValueError("No local sessions found across OpenCode, Pi, or Hermes")
        candidates.sort(key=lambda item: float(item.get("updated") or 0.0), reverse=True)
        return _open_selected_session(candidates[0], args, opencode_db=db_path)

    exact_matches: list[dict] = []
    partial_matches: list[dict] = []
    if db_path.is_file():
        try:
            conn = _opencode_connect(db_path)
            if conn is not None:
                try:
                    oc_exact, oc_partial = _find_opencode_session_matches(conn, session_arg)
                finally:
                    conn.close()
                for item in oc_exact:
                    item["_opencode_db"] = str(db_path)
                    exact_matches.append(item)
                for item in oc_partial:
                    item["_opencode_db"] = str(db_path)
                    partial_matches.append(item)
        except (OSError, ValueError, sqlite3.Error):
            pass
    for hdb in discover_hermes_dbs():
        try:
            h_exact, h_partial = find_hermes_session_matches(hdb, session_arg)
            exact_matches.extend(h_exact)
            partial_matches.extend(h_partial)
        except (OSError, ValueError, sqlite3.Error):
            continue
    pi_exact, pi_partial = find_pi_session_matches(session_arg)
    exact_matches.extend(pi_exact)
    partial_matches.extend(pi_partial)

    if len(exact_matches) == 1:
        return _open_selected_session(exact_matches[0], args, opencode_db=db_path)
    if len(exact_matches) > 1:
        preview = ", ".join(
            f"{m.get('client')}:{m.get('id')}" for m in exact_matches[:5]
        )
        raise ValueError(
            f"Ambiguous session ID {session_arg!r} across clients ({preview}); "
            "pass --db, --pi-session, or --hermes-db"
        )
    if len(partial_matches) == 1:
        return _open_selected_session(partial_matches[0], args, opencode_db=db_path)
    if len(partial_matches) > 1:
        preview = ", ".join(
            f"{m.get('client')}:{m.get('id')}" for m in partial_matches[:5]
        )
        raise ValueError(
            f"Ambiguous session ID {session_arg!r} (matches: {preview}); "
            "pass a more specific ID or --db / --pi-session / --hermes-db"
        )
    raise ValueError(f"Session not found: {session_arg}")


def _load_joined(args: argparse.Namespace, receipts: list[dict], flight: list[dict]):
    from .trace_analysis import scope_since

    conn, joined = _load_joined_unscoped(args, receipts, flight)
    return conn, scope_since(joined, getattr(args, "since", None))


def _load_joined_unscoped(args: argparse.Namespace, receipts: list[dict], flight: list[dict]):
    conn, session, messages = _load_client_session(args)
    client = session.get("client")
    if client == "pi":
        if not session.get("id"):
            raise ValueError("Pi transcript has no session identity")
        return None, _join_session(
            None, session["id"], receipts, flight, session=session, messages=messages
        )
    if client == "hermes":
        if messages:
            start = min(m["time"]["created"] for m in messages) / 1000 - 3
            end = max(m["time"]["completed"] for m in messages) / 1000 + 90
            receipts = [r for r in receipts if start <= float(r.get("logged_at_s") or 0) <= end]
        return None, _join_session(
            None, session["id"], receipts, flight, session=session, messages=messages
        )
    return conn, _join_session(
        conn, session["id"], receipts, flight, session=session, messages=messages
    )


# ---------------------------------------------------------------------------
# spiral / pathology detectors (encode the hard-won forensic heuristics)


def _detect_pathologies(turns: list[dict]) -> list[str]:
    flags: list[str] = []
    assistant = [t for t in turns if t["kind"] == "assistant" and t.get("receipt")]
    receipts = [t["receipt"] for t in assistant]
    if not receipts:
        return flags

    # committed-stream starvation: committed_len growth lagging far behind the
    # generated stream (the true postcommit-starvation mechanism — committed froze
    # at 15,389 while 66k+ was generated on the receipted 08-21 spiral)
    canon_seq = [
        (
            (r.get("committed_reasoning_canonicalization") or {}).get("committed_len"),
            int(r.get("completion_tokens") or 0),
        )
        for r in receipts
    ]
    canon_seq = [(c, g) for c, g in canon_seq if c is not None]
    if len(canon_seq) >= 3:
        committed_growth = canon_seq[-1][0] - canon_seq[-3][0]
        generated = sum(g for _, g in canon_seq[-3:-1])  # last turn's output can't be committed yet
        if generated > 4_000 and committed_growth < generated * 0.2:
            flags.append(
                f"COMMITTED STARVATION: committed_len grew {_fmt_tok(committed_growth)} while "
                f"{_fmt_tok(generated)} tokens were generated over the prior turns "
                f"(saves not landing -> history renders thin -> re-derivation risk)"
            )

    # postcommit waits: starvation (timeouts / not-stored) vs a mere latency tax
    pcw_seq = [(r.get("postcommit_wait") or {}) for r in receipts]
    waits = [float(p.get("elapsed_s") or 0) for p in pcw_seq]
    rising = [w for w in waits if w > 0]
    starved = any(
        p.get("outcome") == "timeout" or p.get("job_stored") is False for p in pcw_seq
    )
    if rising and starved and rising[-1] > 10:
        flags.append(
            "POSTCOMMIT STARVATION WAITS (timeout/not-stored present): "
            + " -> ".join(f"{w:.1f}s" for w in rising[-6:])
        )
    elif rising and max(rising) > 10:
        flags.append(
            f"postcommit wait tax: max {max(rising):.1f}s (all stored — TTFT tax, not starvation)"
        )

    # substitution shortfall: canon covered fewer turns than history carries.
    # Dangerous only when the server can't fall back to client-echoed reasoning
    # (pre-2009005 builds dropped the echo; echo presence shows as rhc > 0).
    for turn in assistant[-3:]:
        receipt = turn["receipt"]
        canon = receipt.get("committed_reasoning_canonicalization") or {}
        substituted = canon.get("turns_substituted")
        history_msgs = receipt.get("transcript_assistant_reasoning_history_messages")
        echo_chars = receipt.get("transcript_assistant_reasoning_history_chars") or 0
        if substituted is not None and history_msgs and substituted < history_msgs - 1:
            tail = (
                "client echo present — safe on >=2009005 (echo-carry), EMPTY renders on older builds"
                if echo_chars
                else "no client echo — uncovered turns render EMPTY (re-derivation risk)"
            )
            flags.append(
                f"reasoning coverage gap turn {turn['turn']}: canon substituted {substituted} of "
                f"{history_msgs} history turns ({tail})"
            )
            break

    # cap hits
    caps = sum(1 for r in receipts if r.get("server_cap_applied") or r.get("context_cap_applied"))
    if caps:
        flags.append(f"CAP APPLIED on {caps} turn(s)")

    # think explosion after a small-think turn (re-derivation signature)
    thinks = [(t["message"].get("tokens") or {}).get("reasoning") for t in assistant]
    for i in range(1, len(thinks)):
        if thinks[i] is None or thinks[i - 1] is None:
            continue
        if thinks[i] > 20_000 and thinks[i] > 5 * max(thinks[i - 1], 1):
            flags.append(
                f"THINK EXPLOSION turn {assistant[i]['turn']}: {_fmt_tok(thinks[i])} reasoning tokens "
                f"(prev {_fmt_tok(thinks[i - 1])}) — check reasoning coverage above"
            )
            break

    # New file/tool content legitimately requires prefill. Flag a reduction
    # in reused prefix separately; a large suffix alone is not a cache fault.
    walls = [
        (t["turn"], int(t["receipt"].get("new_prefill_tokens") or 0))
        for previous, t in zip(assistant, assistant[1:])
        if int(t["receipt"].get("new_prefill_tokens") or 0) > 1_000
        and t["receipt"].get("cached_tokens") is not None
        and int(t["receipt"]["cached_tokens"]) < int(previous["receipt"].get("prompt_tokens") or 0)
    ]
    if walls:
        flags.append(
            "REDUCED PREFIX REUSE (inspect history edits, compaction and cache receipts): "
            + ", ".join(f"t{n}={_fmt_tok(w)}" for n, w in walls[:8])
        )
    return flags


# ---------------------------------------------------------------------------
# subcommand: sessions


def _cmd_sessions(args: argparse.Namespace) -> int:
    from .trace_clients import (
        discover_local_sessions,
        list_hermes_sessions,
        list_pi_sessions,
    )

    limit = max(1, int(getattr(args, "limit", None) or 15))
    hermes_db = getattr(args, "hermes_db", None)
    pi_path = getattr(args, "pi_session", None)
    db_path, is_default_db = _resolve_opencode_db(args)

    sessions: list[dict] = []
    source_labels: list[str] = []
    explicit_sources = bool(hermes_db or pi_path or not is_default_db)
    try:
        if explicit_sources:
            if not is_default_db:
                if not db_path.is_file():
                    print(f"opencode db not found: {db_path}", file=sys.stderr)
                    return 1
                sessions.extend(_opencode_session_entries(db_path, limit=limit))
                source_labels.append("OpenCode")
            if hermes_db:
                sessions.extend(list_hermes_sessions(Path(hermes_db).expanduser(), limit=limit))
                source_labels.append("Hermes")
            if pi_path:
                sessions.extend(list_pi_sessions(Path(pi_path).expanduser(), limit=limit))
                source_labels.append("Pi")
            sessions.sort(key=lambda item: float(item.get("updated") or 0.0), reverse=True)
            sessions = sessions[:limit]
        else:
            # Default auto-discovery: merge OpenCode + Pi + Hermes by recency.
            oc_present = db_path.is_file()
            oc_err: Exception | None = None
            if oc_present:
                try:
                    sessions.extend(_opencode_session_entries(db_path, limit=limit))
                except (OSError, ValueError, sqlite3.Error) as exc:
                    oc_err = exc
            sessions.extend(discover_local_sessions(limit=limit))
            if not sessions:
                if oc_err is not None:
                    print(str(oc_err), file=sys.stderr)
                    return 1
                if not oc_present:
                    print(
                        f"opencode db not found: {db_path}; no local Pi or Hermes sessions discovered "
                        "(pass --pi-session, --hermes-db, or --db)",
                        file=sys.stderr,
                    )
                    return 1
                source_labels.append("OpenCode")
            else:
                sessions.sort(key=lambda item: float(item.get("updated") or 0.0), reverse=True)
                sessions = sessions[:limit]
                client_display = {"opencode": "OpenCode", "pi": "Pi", "hermes": "Hermes"}
                seen_clients: list[str] = []
                for s in sessions:
                    lbl = client_display.get(str(s.get("client") or "").lower(), str(s.get("client") or "Local").capitalize())
                    if lbl not in seen_clients:
                        seen_clients.append(lbl)
                source_labels.extend(seen_clients)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    port = _source_port(args)
    receipts = _load_receipts(port, path=getattr(args, "request_log", None)) if port is not None else []
    by_session: dict[str, int] = {}
    for receipt in receipts:
        sid = receipt.get("session_id")
        if sid:
            by_session[sid] = by_session.get(sid, 0) + 1
    out = []
    for row in sessions:
        sid = row.get("id") or ""
        entry = {
            "id": sid,
            "title": (row.get("title") or "")[:48],
            "directory": row.get("directory"),
            "updated": row.get("updated"),
            "tokens_output": row.get("tokens_output"),
            "tokens_reasoning": row.get("tokens_reasoning"),
            "server_requests_matched": by_session.get(sid, 0),
            "client": row.get("client", "opencode"),
        }
        if row.get("source_path"):
            entry["source_path"] = row["source_path"]
        out.append(entry)
    if getattr(args, "json", False):
        print(json.dumps({"port": port, "sessions": out}, indent=2))
        return 0
    label = "/".join(source_labels) if source_labels else "Local"
    mixed = len({r["client"] for r in out}) > 1
    print(f"{label} sessions (newest first; server receipts matched on port {port})")
    print(f"{'session':<30} {'updated':<15} {'reqs':>5} {'out tok':>9} {'think tok':>10}  title")
    for row in out:
        title = f"[{row['client']}] {row['title']}".strip() if mixed else row["title"]
        print(
            f"{row['id']:<30} {_fmt_clock(row['updated']):<15} {row['server_requests_matched']:>5}"
            f" {_fmt_tok(row['tokens_output']):>9} {_fmt_tok(row['tokens_reasoning']):>10}  {title}"
        )
    return 0


# ---------------------------------------------------------------------------
# subcommand: session


def _resolve_session_arg(conn: sqlite3.Connection, ident: str | None) -> str | None:
    if not ident or ident == "latest":
        return _latest_opencode_session(conn)
    exact, partial = _find_opencode_session_matches(conn, ident)
    if exact:
        return exact[0]["id"]
    if len(partial) == 1:
        return partial[0]["id"]
    if len(partial) > 1:
        preview = ", ".join(m["id"] for m in partial[:5])
        raise ValueError(f"Ambiguous OpenCode session ID {ident!r} (matches: {preview})")
    return None


def _think_tokens(row: dict) -> Any:
    """The turn's reasoning tokens: the client's count when it reports one,
    else the server's (Pi and Hermes report none)."""

    client = row.get("client_reasoning_tokens")
    return client if client is not None else row.get("reasoning_tokens")


def _thinking_s(row: dict) -> float | None:
    """Thinking before the answer: from the request's arrival to its last
    reasoning delta (0 for a turn that streamed none); None for a row from a
    server that did not record it."""

    if row.get("reasoning_s") is not None:
        return float(row["reasoning_s"])
    if row.get("reasoning_tokens") is not None or row.get("first_visible_s") is not None:
        return 0.0
    return None


def _thinking_summary(rows: list[dict]) -> dict | None:
    """Thinking before the answer over a session's streamed turns."""

    waits = sorted(w for w in map(_thinking_s, rows) if w is not None)
    if not waits:
        return None
    return {
        "turns": len(waits),
        "median_s": round(statistics.median(waits), 2),
        "over_10s": sum(1 for wait in waits if wait > 10.0),
        "longest_s": round(waits[-1], 2),
    }


def _fmt_thinking(summary: dict | None) -> str:
    if not summary:
        return "-"
    return (
        f"median {summary['median_s']:.1f}s, {summary['over_10s']} of"
        f" {summary['turns']} turns over 10s (longest {_fmt_dur(summary['longest_s'])})"
    )


def _think_tokens(row: dict) -> Any:
    """The turn's reasoning tokens: the client's count when it reports one,
    else the server's (Pi and Hermes report none)."""

    client = row.get("client_reasoning_tokens")
    return client if client is not None else row.get("reasoning_tokens")


def _thinking_s(row: dict) -> float | None:
    """Thinking before the answer: from the request's arrival to its last
    reasoning delta (0 for a turn that streamed none); None for a row from a
    server that did not record it."""

    if row.get("reasoning_s") is not None:
        return float(row["reasoning_s"])
    if row.get("reasoning_tokens") is not None or row.get("first_visible_s") is not None:
        return 0.0
    return None


def _thinking_summary(rows: list[dict]) -> dict | None:
    """Thinking before the answer over a session's streamed turns."""

    waits = sorted(w for w in map(_thinking_s, rows) if w is not None)
    if not waits:
        return None
    return {
        "turns": len(waits),
        "median_s": round(statistics.median(waits), 2),
        "over_10s": sum(1 for wait in waits if wait > 10.0),
        "longest_s": round(waits[-1], 2),
    }


def _fmt_thinking(summary: dict | None) -> str:
    if not summary:
        return "-"
    return (
        f"median {summary['median_s']:.1f}s, {summary['over_10s']} of"
        f" {summary['turns']} turns over 10s (longest {_fmt_dur(summary['longest_s'])})"
    )


def _turn_row(turn: dict) -> dict:
    message = turn["message"]
    receipt = turn.get("receipt") or {}
    tokens = _msg_tokens(message)
    msg_time = message.get("time") or {}
    created_s = (msg_time.get("created") or 0) / 1000.0
    completed_s = (msg_time.get("completed") or 0) / 1000.0
    pcw = receipt.get("postcommit_wait") or {}
    canon = receipt.get("committed_reasoning_canonicalization") or {}
    samples = [e for e in turn.get("flight", []) if e.get("ev") == "s"]
    status = "ok"
    if message.get("error") or message.get("stopReason") in {"error", "aborted"}:
        status = "CANCEL/ERR"
    elif not receipt:
        status = "missing receipt" if completed_s else "in progress"
    prio_tel = _extract_priority_telemetry(receipt)
    return {
        "turn": turn["turn"],
        "start": created_s,
        "wall_s": (completed_s - created_s) if completed_s and created_s else None,
        "status": status,
        "join": turn.get("join"),
        "tool_errors": sum(p.get("state", {}).get("status") == "error"
                           for p in message.get("_parts", []) if p.get("type") == "tool"),
        "prompt_tokens": receipt.get("prompt_tokens"),
        "cached_tokens": receipt.get("cached_tokens"),
        "new_prefill_tokens": receipt.get("new_prefill_tokens"),
        "cache_source": receipt.get("cache_source"),
        "cache_miss_reason": receipt.get("cache_miss_reason"),
        "completion_tokens": receipt.get("completion_tokens"),
        "client_reasoning_tokens": None if message.get("_client") in {"pi", "hermes"} else tokens["reasoning"],
        "client_output_tokens": tokens["output"],
        "client_cache_read": tokens["cache_read"],
        "decode_tok_s": receipt.get("decode_tok_s"),
        "ttft_s": receipt.get("ttft_s"),
        # When the reader saw the model think and answer (streamed turns).
        "reasoning_tokens": receipt.get("reasoning_tokens"),
        "reasoning_s": receipt.get("reasoning_s"),
        "first_visible_s": receipt.get("first_visible_s"),
        "effort": receipt.get("resolved_reasoning_effort") or receipt.get("reasoning_effort") or receipt.get("effective_reasoning_effort"),
        "request_kind": message.get("_request_kind", "assistant"),
        "vision_images": receipt.get("request_vision_images"),
        "request_priority": prio_tel.get("request_priority"),
        "priority_label": prio_tel.get("priority_label"),
        "prefill_preemptions": prio_tel.get("prefill_preemptions"),
        "prefill_preemption_wait_s": prio_tel.get("prefill_preemption_wait_s"),
        "postcommit_wait": {k: pcw.get(k) for k in ("outcome", "elapsed_s", "job_stored", "job_mode", "job_reason") if k in pcw} or None,
        "canon": {k: canon.get(k) for k in ("applied", "cp_raw", "cp_canon", "committed_len", "turns_substituted") if k in canon} or None,
        "request_id": receipt.get("request_id"),
        # Rounds this request shared with other requests on the stream route, and the widest one.
        "streams": (
            {k: (receipt.get("inkling_streams") or {}).get(k)
             for k in ("rounds", "shared_rounds", "mean_streams_per_round", "max_streams_per_round",
                       "round_ms_mean", "routes", "queue_wait_s")}
            if isinstance(receipt.get("inkling_streams"), dict) else None
        ),
        "tps_sparkline": _sparkline([float(s["tps"]) for s in samples
                                    if isinstance(s.get("tps"), (int, float))], width=24) or None,
        "receipt_missing": not receipt,
    }


def _cmd_session(args: argparse.Namespace) -> int:
    port = _source_port(args)
    if port is None:
        print("no request logs found under ~/.mtplx/logs", file=sys.stderr)
        return 1
    receipts = _load_receipts(port, path=getattr(args, "request_log", None))
    flight = _load_flight(port, path=getattr(args, "flight_log", None))
    conn = None
    try:
        conn, joined = _load_joined(args, receipts, flight)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        session_id = joined["session"]["id"]
        rows = [_turn_row(t) for t in joined["turns"] if t["kind"] == "assistant"]
        flags = _detect_pathologies(joined["turns"])

        warm = [r for r in rows[1:] if r["prompt_tokens"] and r["cached_tokens"] is not None]
        reuse = (
            sum(r["cached_tokens"] or 0 for r in warm) / max(1, sum(r["prompt_tokens"] or 0 for r in warm))
            if warm
            else None
        )
        priority_turns = [r for r in rows if r.get("request_priority") is not None]
        preempt_turns = [r for r in rows if r.get("prefill_preemptions") is not None]
        priority_summary: dict[str, Any] | None = None
        if priority_turns or preempt_turns:
            counts_by_label: dict[str, int] = {}
            for row in priority_turns:
                lbl = row.get("priority_label") or str(row["request_priority"])
                counts_by_label[lbl] = counts_by_label.get(lbl, 0) + 1
            priority_summary = {
                "priority_counts": counts_by_label,
                "prefill_preemptions": (
                    sum(int(r["prefill_preemptions"] or 0) for r in preempt_turns)
                    if preempt_turns
                    else None
                ),
                "prefill_preemption_wait_s": (
                    round(sum(float(r["prefill_preemption_wait_s"] or 0.0) for r in preempt_turns), 6)
                    if any(r.get("prefill_preemption_wait_s") is not None for r in preempt_turns)
                    else None
                ),
            }
        summary = {
            "session_id": session_id,
            "title": joined["session"].get("title"),
            "directory": joined["session"].get("directory"),
            "port": port,
            "turns": len(rows),
            "join_mode": joined["join_mode"],
            "warm_cache_reuse": round(reuse, 4) if reuse is not None else None,
            "total_completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
            "total_client_reasoning_tokens": (None if any(r["client_reasoning_tokens"] is None for r in rows)
                                              else sum(r["client_reasoning_tokens"] for r in rows)),
            "thinking_before_answer": _thinking_summary(rows),
            "pathologies": flags,
        }
        if priority_summary is not None:
            summary["priority_preemption"] = priority_summary
        if getattr(args, "json", False):
            print(json.dumps({"summary": summary, "turns": rows}, indent=2))
            return 0

        print(f"session {session_id}  ({summary['title'] or 'untitled'})")
        print(f"  dir={summary['directory']}  port={port}  join={summary['join_mode']}")
        reuse_str = f"{reuse * 100:.1f}%" if reuse is not None else "-"
        print(
            f"  turns={summary['turns']}  warm-reuse={reuse_str}"
            f"  completion={_fmt_tok(summary['total_completion_tokens'])}"
            f"  client-think={_fmt_tok(summary['total_client_reasoning_tokens'])}"
        )
        print(f"  thinking before the answer: {_fmt_thinking(summary['thinking_before_answer'])}")
        if priority_summary is not None:
            prio_parts = [f"{n} {lbl}" for lbl, n in priority_summary["priority_counts"].items()]
            pre_parts = []
            if priority_summary["prefill_preemptions"] is not None:
                pre_str = f"{priority_summary['prefill_preemptions']} prefill preemptions"
                if priority_summary["prefill_preemption_wait_s"] is not None:
                    pre_str += f" ({priority_summary['prefill_preemption_wait_s']:.3f}s wait)"
                pre_parts.append(pre_str)
            joined_prio = " · ".join(
                p for p in (", ".join(prio_parts) if prio_parts else "", *pre_parts) if p
            )
            print(f"  priority / preemption: {joined_prio}")
        print()
        header = (
            f"{'t':>3} {'start':<15} {'wall':>8} {'st':<10} {'prompt':>8} {'cached':>8} {'+pre':>7}"
            f" {'comp':>7} {'think':>7} {'tok/s':>6} {'ttft':>6} {'thk-s':>6} {'vis-s':>6}"
            f" {'pcw':<22} {'canon':<20} tps"
        )
        print(header)
        for row in rows:
            pcw = row["postcommit_wait"] or {}
            pcw_str = "-"
            if pcw:
                stored = pcw.get("job_stored")
                pcw_str = f"{pcw.get('outcome','?')}/{pcw.get('elapsed_s',0):.1f}s"
                if stored is not None:
                    pcw_str += f"/{'stored' if stored else 'NOT-stored'}"
            canon = row["canon"] or {}
            canon_str = "-"
            if canon:
                canon_str = (
                    f"{'A' if canon.get('applied') else '.'}"
                    f" cl={_fmt_tok(canon.get('committed_len'))} sub={canon.get('turns_substituted', '-')}"
                )
            print(
                f"{row['turn']:>3} {_fmt_clock(row['start']):<15} {_fmt_dur(row['wall_s']):>8} {row['status']:<10}"
                f" {_fmt_tok(row['prompt_tokens']):>8} {_fmt_tok(row['cached_tokens']):>8} {_fmt_tok(row['new_prefill_tokens']):>7}"
                f" {_fmt_tok(row['completion_tokens']):>7} {_fmt_tok(_think_tokens(row)):>7}"
                f" {row['decode_tok_s'] or 0:>6.1f} {row['ttft_s'] or 0:>6.2f}"
                f" {_fmt_secs(row['reasoning_s']):>6} {_fmt_secs(row['first_visible_s']):>6}"
                f" {pcw_str:<22} {canon_str:<20} {row['tps_sparkline'] or ''}"
            )
        if flags:
            print("\n  PATHOLOGY FLAGS")
            for flag in flags:
                print(f"    !! {flag}")
        missing = [r["turn"] for r in rows if r["receipt_missing"]]
        if missing:
            print(f"\n  turns with no matched server receipt: {missing}")
        return 0
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# subcommand: history


_NATIVE_FIELDS = (
    "prefill_native_pct", "draft_native_pct", "verify_native_pct", "native_round_pct",
    "prefill_native_steps", "prefill_total_steps", "draft_native_rounds", "draft_total_rounds",
    "verify_native_rounds", "verify_total_rounds", "native_rounds", "total_rounds",
)


def _history_row(receipt: dict) -> dict:
    """Project only comparison metrics, even when reading pre-index request logs."""
    row = {k: receipt.get(k) for k in (
        "request_id", "served_model_id", "compute_mode", "generation_mode", "dtype",
        "energy_source", "energy_scope", "energy_basis", "thermal_pressure_prefill_max", "thermal_pressure_max",
        "thermal_pressure", "mtplx_version", "native_engine_version", "runtime_wheel_sha256",
        "resolved_reasoning_effort", "finish_reason", "executed_speculation_mode",
    )}
    for k in (
        "logged_at_s", "prompt_tokens", "cached_tokens", "completion_tokens", "context_len", "ttft_s",
        "prefill_tok_s", "decode_tok_s", "request_tok_s", "request_elapsed_s", "decode_elapsed_s",
        "energy_joules", "gpu_energy_joules", "cpu_energy_joules", "gpu_joules_per_token", "cpu_joules_per_token",
        "native_program_launches", "native_command_buffers", "actual_peak_bytes", "peak_memory_bytes",
        "reasoning_tokens", "first_answer_s", "effective_temperature", "effective_top_p",
        "effective_top_k", "effective_min_p", "mtp_depth", "accepted_drafts", "drafted_tokens",
        "verify_calls", "verify_time_s", "draft_time_s", *_NATIVE_FIELDS,
    ):
        value = receipt.get(k)
        row[k] = value if _is_finite_number(value) else None
    if row["total_rounds"] is None:
        row["total_rounds"] = row["verify_total_rounds"]
    if row["total_rounds"] == 0:
        row["native_round_pct"] = None
    energy, tokens = row["energy_joules"], row["completion_tokens"]
    measured = row["energy_source"] in ("ioreport", "powermetrics", 1, 2)
    if not row["energy_basis"] and energy is not None:
        row["energy_basis"] = "gpu_only" if energy == row["gpu_energy_joules"] else "legacy_unverified"
    if not measured or energy is None or energy <= 0 or row["energy_basis"] == "gpu_only":
        row["energy_joules"] = None
    row["joules_per_token"] = None
    if row["energy_joules"] is not None and tokens is not None and tokens > 0:
        # The server counts what other requests wrote on the same energy.
        stamped = receipt.get("joules_per_token")
        row["joules_per_token"] = stamped if _is_finite_number(stamped) else energy / tokens
    for source, dest, denominator in (
        ("native_program_launches", "native_launches_per_token", tokens),
        ("native_command_buffers", "native_command_buffers_per_token", tokens),
        ("completion_tokens", "tokens_per_round", row["total_rounds"]),
        ("verify_time_s", "verify_seconds_per_round", row["verify_calls"]),
    ):
        row[dest] = row[source] / denominator if denominator and denominator > 0 and row[source] is not None else None
    return row


def _cmd_history(args: argparse.Namespace) -> int:
    from ..server.flight_history import load_history

    port = _source_port(args)
    if port is None:
        print("no request history found", file=sys.stderr)
        return 1
    path = METRICS_DIR / f"flight-{port}.jsonl"
    limit, model = getattr(args, "limit", 20), getattr(args, "model", None)
    rows = [_history_row(r) for r in load_history(str(path), limit=limit, model=model)]
    if not rows and not Path(f"{path}.sqlite3").exists():
        # Older servers wrote only JSONL. Stop at the requested number of matches.
        for receipt in _recent_rows(LOGS_DIR / f"request-log-{port}.jsonl"):
            if receipt.get("warmup") or not receipt.get("request_id"):
                continue
            if model and model.casefold() not in str(receipt.get("served_model_id") or "").casefold():
                continue
            rows.append(_history_row(receipt))
            if len(rows) >= limit:
                break
    if args.json:
        print(json.dumps({"port": port, "requests": rows}, indent=2))
        return 0
    print(f"{len(rows)} requests on port {port} (newest first)")
    for row in rows:
        stages = "/".join(_fmt_secs(row[k]) for k in _NATIVE_FIELDS[:3])
        energy = row["joules_per_token"]
        cost = f"{energy:.4f}" if energy is not None else "-"
        basis = row.get("energy_basis") or "unavailable"
        mode = " ".join(str(row[k]) for k in ("dtype", "compute_mode", "generation_mode") if row[k])
        print(
            f"{_fmt_clock(row['logged_at_s'])}  {row['request_id']}  {row['served_model_id'] or '-'}  {mode or '-'}\n"
            f"  {_fmt_secs(row['decode_tok_s'])} tok/s  {cost} J/tok ({basis})  {_fmt_tok(row['context_len'])} context"
            f"  {_fmt_tok(row['completion_tokens'])} output  {_fmt_tok(row['total_rounds'])} rounds"
            f"  native % (prefill/draft/verify) {stages}"
        )
    return 0


# ---------------------------------------------------------------------------
# subcommand: request


_RECEIPT_GROUPS: list[tuple[str, list[str]]] = [
    ("identity", ["request_id", "session_id", "logged_at_s", "served_model_id", "compute_mode", "generation_mode", "warmup"]),
    ("energy", ["energy_source", "energy_scope", "energy_basis", "energy_joules", "joules_per_token", "gpu_joules_per_token", "cpu_joules_per_token"]),
    ("native", list(_NATIVE_FIELDS)),
    ("tokens", ["prompt_tokens", "cached_tokens", "new_prefill_tokens", "completion_tokens",
                "context_len", "remaining_context_tokens", "bonus_tokens", "correction_tokens"]),
    ("speed", ["ttft_s", "prefill_tok_s", "prefill_wall_tok_s", "prefill_compute_tok_s",
               "decode_tok_s", "display_decode_tok_s", "request_tok_s", "request_elapsed_s",
               "decode_elapsed_s", "sliding_decode_tok_s_first_64", "sliding_decode_tok_s_last_64",
               "sliding_decode_tok_s_last_256", "producer_gap_ms_p95", "producer_gap_ms_max"]),
    ("mtp", ["mtp_depth", "requested_mtp_depth", "accepted_by_depth", "drafted_by_depth",
             "mean_accept_probability_by_depth", "verify_calls", "draft_time_s", "verify_time_s",
             "accept_time_s", "target_forward_time_s", "verify_forward_time_s"]),
    ("sampling", ["effective_temperature", "effective_top_p", "effective_top_k",
                  "draft_sampler_policy", "draft_sampler_policy_source",
                  "draft_sampler_resolved_temperature",
                  # Adaptive-dtemp trajectory (MTPLX_ADAPTIVE_DTEMP): absent
                  # unless the gate is on; carries current temp, EMA,
                  # transitions, and the transition log.
                  "draft_sampler_adaptive_dtemp"]),
    ("caps", ["request_max_tokens", "effective_max_tokens", "server_max_response_tokens",
              "server_cap_applied", "context_cap_applied", "uncapped_response_requested",
              "uncapped_response_lease_applied", "uncapped_repetition_stop_enabled"]),
    ("cache/session", ["cache_source", "cache_miss_reason", "session_cache_hit",
                       "session_restore_mode", "session_restore_served", "session_prefill_store",
                       "session_prompt_prefix_bank_commit", "stable_prefix_len",
                       "cache_restore_time_s", "ssd_cache_hit", "ssd_cached_tokens", "ssd_restore_s"]),
    ("reasoning", ["committed_reasoning_canonicalization", "postcommit_wait",
                   "transcript_assistant_reasoning_history_chars",
                   "transcript_assistant_reasoning_history_messages",
                   "live_frontier_extended", "live_frontier_hit"]),
    ("guards", ["repetition_stop_triggered", "repetition_stop_reason", "loop_guard", "thinking_guard"]),
    ("priority / preemption", [
        "request_priority", "x_mtplx_priority", "active_priority",
        "prefill_preemptions", "prefill_preemption_wait_s",
    ]),
    # The stream route (Inkling 2 Mini): how many streams shared this request's rounds, what they took, how long it
    # waited for a slot or for memory.
    ("streams", ["scheduler_lane", "inkling_streams"]),
    ("memory", ["peak_memory_bytes", "active_memory_bytes", "cache_memory_bytes"]),
]


def _request_receipt(
    port: int, query: str, request_log: str | None, flight_path: Path,
) -> tuple[dict | None, int | None]:
    from ..server.flight_history import load_history

    # Numeric selectors still match the newest ID substring first, then the
    # zero-based index across rotations. Never replace an explicit receipt log.
    if query.isdigit():
        rows = _load_receipts(port, path=request_log)
        for i in reversed(range(len(rows))):
            if query in str(rows[i].get("request_id") or ""):
                return rows[i], i
        index = int(query)
        if index < len(rows):
            return rows[index], index
    else:
        path = Path(request_log).expanduser() if request_log else LOGS_DIR / f"request-log-{port}.jsonl"
        needle = "" if query == "latest" else query
        for row in _recent_rows(path, needle):
            if not needle or needle in str(row.get("request_id") or ""):
                return row, None
    if not request_log:
        archived = load_history(str(flight_path), request=query, limit=1)
        if archived:
            return archived[0], None
    return None, None


def _request_events(path: Path, rid: str, *, indexed: bool) -> list[dict]:
    from ..server.flight_history import load_events

    events = load_events(str(path), rid) if indexed else []
    if not events:
        events = list(_recent_rows(path, rid))
        events.reverse()
    scoped = []
    for event in events:
        if event.get("ev") == "mem":
            active = event.get("active") or []
            member = next((r for r in active if isinstance(r, dict) and r.get("rid") == rid), None)
            if member is None:
                continue
            # Preserve overlap for energy attribution without exposing other active requests.
            own = {k: v for k, v in member.items() if k in ("rid", "phase", "route") or _is_finite_number(v)}
            sample = {k: v for k, v in event.items() if _is_finite_number(v) or k in ("ev", "thermal", "energy_basis")}
            scoped.append({**sample, "active": [own], "active_count": sample.get("active_count", len(active))})
        elif event.get("rid") == rid:
            scoped.append(event)
    return scoped


def _cmd_request(args: argparse.Namespace) -> int:
    from .trace_dips import analyze_dips, format_dips

    port = _source_port(args)
    if port is None:
        print("no request logs found under ~/.mtplx/logs", file=sys.stderr)
        return 1
    req_arg = str(getattr(args, "request", None) or "latest")
    request_log, flight_log = getattr(args, "request_log", None), getattr(args, "flight_log", None)
    path = Path(flight_log).expanduser() if flight_log else METRICS_DIR / f"flight-{port}.jsonl"
    receipt, index = _request_receipt(port, req_arg, request_log, path)
    if receipt is None:
        print(f"request {req_arg!r} not found in receipts for port {port}", file=sys.stderr)
        return 1

    # Old receipts can carry interval joules without the normalized metric.
    if receipt.get("energy_joules") is not None:
        energy = _history_row(receipt)
        receipt.update({k: energy[k] for k in ("energy_basis", "joules_per_token")})

    # Older or content-enabled logs can carry literal previews. Keep normal digest fields intact.
    for key in ("request_last_user_preview", "text_preview", "stop_sequence_matched", "matched_stop",
                "prompt", "messages", "completion", "text", "api_key", "authorization"):
        if key in receipt and not re.fullmatch(r"sha256:[a-f0-9]{16}", str(receipt[key])):
            receipt.pop(key)
    rid = receipt.get("request_id")
    events = _request_events(path, rid, indexed=not (request_log or flight_log)) if rid else []
    dips = analyze_dips(receipt, events)
    flight = [e for e in events if e.get("ev") != "mem"]
    samples = [e for e in flight if e.get("ev") == "s"]
    prio_tel = _extract_priority_telemetry(receipt)
    system_log_path = getattr(args, "system_log", None)
    health_preemptions: dict[str, Any] | None = None
    if system_log_path:
        from .trace_analysis import load_system_log

        try:
            raw_sys = load_system_log(system_log_path)
            end_s = receipt.get("logged_at_s")
            if _is_finite_number(end_s):
                end_f = float(end_s)
                elapsed_f = (
                    float(receipt["request_elapsed_s"])
                    if _is_finite_number(receipt.get("request_elapsed_s"))
                    else 0.0
                )
                req_port = port if port else _extract_record_port(receipt)
                scoped_sys = _scope_system_records(
                    raw_sys,
                    start_s=end_f - max(0.0, elapsed_f),
                    end_s=end_f,
                    port=req_port,
                )
            else:
                scoped_sys = []
            health_preemptions = _summarize_health_preemptions(scoped_sys)
        except (OSError, ValueError):
            health_preemptions = None
    if getattr(args, "json", False):
        from .trace_metrics import mtp_economics, sample_intervals

        payload: dict[str, Any] = {
            "receipt": receipt,
            "flight": flight,
            "hardware": [e for e in events if e.get("ev") == "mem"],
            "dips": dips,
            "economics": mtp_economics(receipt, getattr(args, "ar_tok_s", None)),
            "intervals": sample_intervals(flight),
        }
        if prio_tel:
            payload["priority_preemption"] = prio_tel
        if health_preemptions:
            payload["health_preemptions"] = health_preemptions
        print(json.dumps(payload, indent=2))
        return 0

    label = f" #{index}" if index is not None else ""
    print(
        f"request{label} on port {port}  rid={rid or '-'}  at {_fmt_clock(receipt.get('logged_at_s'))}"
    )
    shown: set[str] = set()
    for title, keys in _RECEIPT_GROUPS:
        pairs = []
        for key in keys:
            has_top = key in receipt
            if has_top:
                shown.add(key)
                val = receipt[key]
            elif title == "priority / preemption" and key in prio_tel:
                val = prio_tel[key]
            else:
                continue
            if key in {"request_priority", "x_mtplx_priority", "active_priority"}:
                label = _format_priority(val)
                if label is not None:
                    hint = " (X-MTPLX-Priority)" if key in {"request_priority", "x_mtplx_priority"} else ""
                    val = f"{label} ({val}){hint}"
            elif key == "prefill_preemption_wait_s" and isinstance(val, (int, float)):
                val = f"{float(val):.3f}s"
            elif isinstance(val, dict):
                val = json.dumps(val, separators=(",", ":"))
            pairs.append((key, val))
        _print_kv_block(title, pairs)
    if health_preemptions:
        hp_pairs: list[tuple[str, Any]] = []
        if "prefill_preemptions" in health_preemptions:
            hp_pairs.append(("health_prefill_preemptions", health_preemptions["prefill_preemptions"]))
        if "prefill_preemption_wait_s" in health_preemptions:
            hp_pairs.append(("health_preemption_wait_s", f"{health_preemptions['prefill_preemption_wait_s']:.3f}s"))
        if "active_priority_label" in health_preemptions:
            hp_pairs.append(("health_active_priority", f"{health_preemptions['active_priority_label']} ({health_preemptions['active_priority']})"))
        _print_kv_block("health preemption", hp_pairs)
    rest = sorted(k for k in receipt if k not in shown)
    if rest and getattr(args, "all", False):
        _print_kv_block("other", [(k, receipt[k]) for k in rest])
    elif rest:
        print(f"  ({len(rest)} more fields; --all to show)")
    if samples:
        tps = [float(s["tps"]) for s in samples if isinstance(s.get("tps"), (int, float))]
        print("\n  per-second decode (flight recorder)")
        if tps:
            print(f"    tps  min={min(tps):.1f} mean={sum(tps)/len(tps):.1f} max={max(tps):.1f}  n={len(tps)} samples")
            print(f"    {_sparkline(tps, width=80)}")
        else:
            print("    no observed TPS values in these samples")
        rc = [int(s.get("rc") or 0) for s in samples]
        if rc and rc[-1]:
            print(f"    reasoning chars {_fmt_tok(rc[-1])} / content chars {_fmt_tok(int(samples[-1].get('cc') or 0))}")
    else:
        print("\n  (no flight samples for this request)")
    print(format_dips(dips))
    return 0


# ---------------------------------------------------------------------------
# subcommand: autopsy


def _ngram_repeat_mass(words: list[str], n: int = 8) -> float:
    if len(words) < n * 2:
        return 0.0
    shingles = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - (len(set(shingles)) / len(shingles))


def _cmd_autopsy(args: argparse.Namespace) -> int:
    conn = None
    try:
        conn, session, all_messages = _load_client_session(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        session_id = session.get("id") or Path(session.get("transcript_path") or "session").stem
        messages = [m for m in all_messages if m.get("role") == "assistant"]
        if not messages:
            print(f"no assistant messages in {session_id}", file=sys.stderr)
            return 1
        turn_arg = getattr(args, "turn", None)
        if turn_arg is not None:
            if not 1 <= turn_arg <= len(messages):
                print(f"turn out of range 1..{len(messages)}", file=sys.stderr)
                return 1
            targets = [(turn_arg, messages[turn_arg - 1])]
        else:
            # Default: the biggest think by ACTUAL part text length. Client token
            # accounting is zeroed on cancelled turns — exactly the marathons this
            # command exists for — so ranking by message.tokens would skip them.
            sized = []
            for i, message in enumerate(messages):
                parts = _message_parts(conn, message)
                chars = sum(
                    len(p.get("text") or "") for p in parts if p.get("type") == "reasoning"
                )
                sized.append((i + 1, message, chars))
            turn_no, message, _ = max(sized, key=lambda x: x[2])
            targets = [(turn_no, message)]

        results = []
        safe_sid = _safe_session_filename(session_id)
        for turn_no, message in targets:
            parts = _message_parts(conn, message)
            reasoning = "\n\n".join(p.get("text") or "" for p in parts if p.get("type") == "reasoning")
            text = "\n\n".join(p.get("text") or "" for p in parts if p.get("type") == "text")
            words = reasoning.split()
            paragraphs = [re.sub(r"\s+", " ", p).strip() for p in reasoning.split("\n\n")]
            paragraphs = [p for p in paragraphs if len(p) > 60]
            counts: dict[str, int] = {}
            for para in paragraphs:
                counts[para] = counts.get(para, 0) + 1
            dupes = sorted(
                ((c, p) for p, c in counts.items() if c > 1), key=lambda x: -x[0]
            )[:5]
            mass = _ngram_repeat_mass(words)
            msg_time = message.get("time") or {}
            wall_s = ((msg_time.get("completed") or 0) - (msg_time.get("created") or 0)) / 1000.0
            verdict = (
                "LOOP" if mass >= 0.40 else "mixed/suspicious" if mass >= 0.15 else "legitimate derivation"
            )
            AUTOPSY_DIR.mkdir(parents=True, exist_ok=True)
            dump_path = AUTOPSY_DIR / f"{safe_sid}-t{turn_no}.txt"
            dump_path.write_text(reasoning + "\n\n===== VISIBLE OUTPUT =====\n\n" + text, encoding="utf-8")
            is_err = (
                bool(message.get("error"))
                or message.get("stopReason") in {"error", "aborted"}
                or message.get("finish") in {"error", "aborted"}
            )
            results.append(
                {
                    "turn": turn_no,
                    "reasoning_chars": len(reasoning),
                    "reasoning_words": len(words),
                    "visible_chars": len(text),
                    "wall_s": wall_s if wall_s > 0 else None,
                    "eight_gram_repeat_mass": round(mass, 4),
                    "duplicated_paragraphs": [{"count": c, "head": p[:110]} for c, p in dupes],
                    "verdict": verdict,
                    "dump_path": str(dump_path),
                    "error": is_err,
                }
            )
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "session_id": session_id,
                        "client": session.get("client", "opencode"),
                        "results": results,
                    },
                    indent=2,
                )
            )
            return 0
        for res in results:
            print(f"autopsy {session_id} turn {res['turn']}  ({'CANCELLED/ERROR' if res['error'] else 'completed'})")
            print(
                f"  reasoning {_fmt_tok(res['reasoning_chars'])} chars / {_fmt_tok(res['reasoning_words'])} words"
                f"  visible {_fmt_tok(res['visible_chars'])} chars  wall {_fmt_dur(res['wall_s'])}"
            )
            print(f"  8-gram repeat mass: {res['eight_gram_repeat_mass'] * 100:.1f}%   verdict: {res['verdict']}")
            if res["duplicated_paragraphs"]:
                print("  repeated paragraphs:")
                for dup in res["duplicated_paragraphs"]:
                    print(f"    x{dup['count']}  {dup['head']}")
            print(f"  full text -> {res['dump_path']}")
        return 0
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# subcommand: live & record (auto-port discovery + Bearer auth)


class _TraceAuthError(RuntimeError):
    """Raised when a live MTPLX endpoint rejects a request with HTTP 401/403."""

    def __init__(self, status_code: int, url: str, *, has_key: bool) -> None:
        self.status_code = int(status_code)
        self.url = url
        self.has_key = has_key
        detail = (
            f"Authentication failed for {url} (HTTP {self.status_code}) — check --api-key or --api-key-file (or MTPLX_API_KEY)"
            if has_key
            else f"Authentication required — pass --api-key or --api-key-file (or set MTPLX_API_KEY) [{url}, HTTP {self.status_code}]"
        )
        super().__init__(detail)


def _resolve_trace_api_key(args: argparse.Namespace) -> str | None:
    from mtplx.runtime_options import resolve_api_key

    return resolve_api_key(
        explicit_api_key=getattr(args, "api_key", None),
        api_key_file=getattr(args, "api_key_file", None),
    ).value


def _http_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _http_get_json(
    host: str,
    port: int,
    endpoint: str,
    *,
    api_key: str | None = None,
    timeout: float = 3.0,
) -> dict[str, Any]:
    from mtplx import daemon_client

    url = f"http://{host}:{int(port)}{endpoint}"
    request = urllib.request.Request(url)
    try:
        with daemon_client.open_daemon_request(
            request, api_key=api_key, timeout=timeout
        ) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        if exc.code in (401, 403):
            raise _TraceAuthError(exc.code, url, has_key=bool(api_key)) from exc
        raise


def _resolve_live_port(
    explicit_port: int | None,
    *,
    host: str = "127.0.0.1",
    api_key: str | None = None,
) -> tuple[int, Any | None, bool]:
    """Return ``(port, daemon_or_none, auth_required)`` for live daemon commands.

    Probes candidate ports without sending credentials first so an API key is
    never forwarded to an unrelated listener; only retries with ``api_key`` on
    ports that explicitly challenge with HTTP 401/403.
    """
    if explicit_port is not None:
        return int(explicit_port), None, False

    from mtplx.daemon_client import (
        PORT_APP_DAEMON,
        PORT_AUTH_REQUIRED,
        PORT_MTPLX_SERVER,
        classify_port_occupant,
        default_probe_ports,
    )

    auth_port: int | None = None
    for candidate in default_probe_ports():
        occupant = classify_port_occupant(host, candidate)
        if occupant.kind in (PORT_APP_DAEMON, PORT_MTPLX_SERVER):
            return int(candidate), occupant.daemon, False
        if occupant.kind == PORT_AUTH_REQUIRED:
            if api_key:
                authed = classify_port_occupant(host, candidate, api_key=api_key)
                if authed.kind in (PORT_APP_DAEMON, PORT_MTPLX_SERVER):
                    return int(candidate), authed.daemon, False
            if auth_port is None:
                auth_port = int(candidate)
    if auth_port is not None:
        return auth_port, None, True
    return 8000, None, False


def _cmd_live(args: argparse.Namespace) -> int:
    try:
        api_key = _resolve_trace_api_key(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    host = str(getattr(args, "host", None) or "127.0.0.1")
    port, daemon, auth_required = _resolve_live_port(
        getattr(args, "port", None),
        host=host,
        api_key=api_key,
    )
    url = f"http://{host}:{port}/v1/mtplx/flight"
    if auth_required:
        print(str(_TraceAuthError(401, url, has_key=bool(api_key))), file=sys.stderr)
        return 1

    def fetch() -> dict | None:
        try:
            return _http_get_json(host, port, "/v1/mtplx/flight", api_key=api_key, timeout=3.0)
        except _TraceAuthError as exc:
            print(str(exc), file=sys.stderr)
            return None
        except Exception as exc:  # noqa: BLE001 — any failure means "not reachable"
            print(f"({url} not reachable: {exc})", file=sys.stderr)
            return None

    def fetch_health() -> dict | None:
        try:
            payload = _http_get_json(host, port, "/health", api_key=api_key, timeout=2.0)
            return payload if isinstance(payload, dict) else None
        except Exception:  # noqa: BLE001 — optional fallback telemetry
            return None

    as_json = bool(getattr(args, "json", False))
    watch = bool(getattr(args, "watch", False))
    interval = float(getattr(args, "interval", None) or 2.0)

    tick = 0
    try:
        while True:
            snapshot = fetch()
            if snapshot is None:
                return 1
            sched = _extract_scheduler_preemption(snapshot)
            health_payload: dict | None = None
            if not sched:
                if tick == 0 and daemon is not None and isinstance(daemon.health, dict):
                    health_payload = dict(daemon.health)
                else:
                    health_payload = fetch_health()
                if health_payload:
                    sched = _extract_scheduler_preemption(health_payload)
            if as_json:
                out_payload = snapshot
                if (
                    "scheduler" not in snapshot
                    and isinstance(health_payload, dict)
                    and isinstance(health_payload.get("scheduler"), dict)
                ):
                    out_payload = {**snapshot, "scheduler": health_payload["scheduler"]}
                print(json.dumps(out_payload, indent=2))
            else:
                active = snapshot.get("active") or []
                if not active:
                    print(f"{_fmt_clock(time.time())}  idle — no request in flight")
                for req in active:
                    tail = (req.get("tail") or "").replace("\n", " ")[-160:]
                    prio = req.get("request_priority")
                    if prio is None:
                        prio = req.get("priority")
                    prio_label = _format_priority(prio)
                    prio_part = f"  prio={prio_label}" if prio_label is not None else ""
                    print(
                        f"{_fmt_clock(time.time())}  rid={req.get('rid')}  session={req.get('session_id')}"
                        f"  phase={req.get('phase')}  {_fmt_dur(req.get('elapsed_s'))}"
                        f"  gen={_fmt_tok(req.get('gen_tokens'))}  tps={req.get('tps_now', 0):.1f}"
                        f"  think={_fmt_tok(req.get('reasoning_chars'))}c{prio_part}"
                    )
                    if tail:
                        print(f"    ...{tail}")
                if sched.get("prefill_preemptions"):
                    wait_s = sched.get("prefill_preemption_wait_s")
                    wait_str = f" ({wait_s:.3f}s wait)" if _is_finite_number(wait_s) else ""
                    print(
                        f"  scheduler prefill preemptions: {sched['prefill_preemptions']}{wait_str}"
                    )
                fg_p = sched.get("foreground_pending")
                idle_p = sched.get("idle_pending")
                pers_p = sched.get("persistence_pending")
                qwait = sched.get("active_queue_wait_s")
                has_queue_activity = any(
                    isinstance(v, (int, float)) and v > 0
                    for v in (fg_p, idle_p, pers_p, qwait)
                )
                if has_queue_activity:
                    qparts = []
                    if fg_p is not None:
                        qparts.append(f"fg={fg_p}")
                    if idle_p is not None:
                        qparts.append(f"idle={idle_p}")
                    if pers_p is not None:
                        qparts.append(f"persist={pers_p}")
                    if _is_finite_number(qwait) and float(qwait) > 0:
                        qparts.append(f"queue_wait={float(qwait):.3f}s")
                    if sched.get("active_priority_label"):
                        qparts.append(f"active_prio={sched['active_priority_label']}")
                    if qparts:
                        print(f"  scheduler queue: {'  '.join(qparts)}")
            if not watch:
                return 0
            tick += 1
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0


# ---------------------------------------------------------------------------
# dispatcher


def cmd_trace(args: argparse.Namespace) -> int:
    action = getattr(args, "trace_action", None)
    handlers = {
        "history": _cmd_history,
        "sessions": _cmd_sessions,
        "session": _cmd_session,
        "request": _cmd_request,
        "autopsy": _cmd_autopsy,
        "live": _cmd_live,
    }
    if action == "report":
        from .trace_report import cmd_trace_report

        return cmd_trace_report(args)
    if action == "record":
        from .trace_record import cmd_trace_record

        try:
            return cmd_trace_record(args)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    handler = handlers.get(action)
    if handler is None:
        print(f"unknown trace action: {action}", file=sys.stderr)
        return 2
    return handler(args)
