"""OpenCode 2.3 SQLite schema (`session_v2`, `session_message`, `session_part`) + legacy tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mtplx.commands.trace import (
    _join_session,
    _latest_opencode_session,
    _opencode_connect,
    _opencode_messages,
    _opencode_parts,
    _opencode_session_row,
    _opencode_sessions,
    _resolve_session_arg,
)


def _make_legacy_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE session ("
        "id TEXT PRIMARY KEY, title TEXT, directory TEXT, time_created INTEGER, time_updated INTEGER,"
        " tokens_input INTEGER, tokens_output INTEGER, tokens_reasoning INTEGER, tokens_cache_read INTEGER)"
    )
    conn.execute(
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT)"
    )
    conn.execute(
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, time_created INTEGER, data TEXT)"
    )
    conn.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_legacy_1", "Legacy work", "/tmp/work", 1000, 2000, 100, 40, 20, 80),
    )
    conn.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?)",
        ("msg_u1", "ses_legacy_1", 1100, json.dumps({"role": "user"})),
    )
    conn.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?)",
        ("msg_a1", "ses_legacy_1", 1200, json.dumps({"role": "assistant", "time": {"created": 1200, "completed": 1500}})),
    )
    conn.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?)",
        ("prt_1", "msg_a1", 1250, json.dumps({"type": "reasoning", "text": "step 1"})),
    )
    conn.commit()
    conn.close()
    conn = _opencode_connect(path)
    assert conn is not None
    return conn


def _make_v2_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE session_v2 ("
        "id TEXT PRIMARY KEY, project_id TEXT, title TEXT, directory TEXT, time_created INTEGER,"
        " time_updated INTEGER, tokens_input INTEGER, tokens_output INTEGER,"
        " tokens_reasoning INTEGER, tokens_cache_read INTEGER)"
    )
    conn.execute(
        "CREATE TABLE session_message ("
        "id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,"
        " time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    conn.execute(
        "CREATE TABLE session_part ("
        "message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT,"
        " call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT,"
        " PRIMARY KEY (message_id, ordinal))"
    )
    conn.execute(
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_v2_older", "proj_1", "Older task", "/tmp/a", 1000, 2000, 50, 20, 10, 0),
    )
    conn.execute(
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_v2_latest_abc", "proj_1", "Latest OpenCode 2.3 task", "/tmp/b", 3000, 5000, 200, 90, 45, 150),
    )
    # Note: OpenCode 2.3 stores role in `type` column, NOT in `data["role"]`.
    conn.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "msg_v2_u1",
            "ses_v2_latest_abc",
            "user",
            1,
            3100,
            3100,
            json.dumps({"text": "Please inspect trace.py", "time": {"created": 3100}}),
        ),
    )
    conn.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "msg_v2_idle",
            "ses_v2_latest_abc",
            "idle",
            2,
            3150,
            3150,
            json.dumps({"outcome": "interrupted"}),
        ),
    )
    # Assistant message with inline parts (when session_part has 0 rows)
    conn.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "msg_v2_a1_inline",
            "ses_v2_latest_abc",
            "assistant",
            3,
            3200,
            3600,
            json.dumps({
                "time": {"created": 3200, "completed": 3600},
                "content": [
                    {"type": "reasoning", "text": "checking tables"},
                    {"type": "text", "text": "Here is the schema."},
                ],
            }),
        ),
    )
    # Assistant message backed by session_part (no id column, ordered by ordinal)
    conn.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "msg_v2_a2_parts",
            "ses_v2_latest_abc",
            "assistant",
            4,
            3700,
            4000,
            json.dumps({"time": {"created": 3700, "completed": 4000}}),
        ),
    )
    conn.execute(
        "INSERT INTO session_part VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("msg_v2_a2_parts", "ses_v2_latest_abc", 1, "text", None, 3800, 3800, json.dumps({"text": "Done."})),
    )
    conn.execute(
        "INSERT INTO session_part VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("msg_v2_a2_parts", "ses_v2_latest_abc", 0, "tool", "call_9", 3750, 3750, json.dumps({"tool": "read", "state": {"status": "ok"}})),
    )
    conn.commit()
    conn.close()
    conn = _opencode_connect(path)
    assert conn is not None
    return conn


def test_legacy_opencode_schema_continues_to_work(tmp_path):
    conn = _make_legacy_db(tmp_path / "legacy.db")
    try:
        sessions = _opencode_sessions(conn)
        assert [s["id"] for s in sessions] == ["ses_legacy_1"]
        assert _latest_opencode_session(conn) == "ses_legacy_1"
        assert _resolve_session_arg(conn, "legacy_1") == "ses_legacy_1"
        assert _opencode_session_row(conn, "ses_legacy_1")["title"] == "Legacy work"
        msgs = _opencode_messages(conn, "ses_legacy_1")
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        parts = _opencode_parts(conn, "msg_a1")
        assert len(parts) == 1 and parts[0]["_id"] == "prt_1" and parts[0]["text"] == "step 1"
    finally:
        conn.close()


def test_opencode_v2_schema_reads_sessions_messages_and_inline_or_table_parts(tmp_path):
    conn = _make_v2_db(tmp_path / "v2.db")
    try:
        sessions = _opencode_sessions(conn, limit=10)
        assert [s["id"] for s in sessions] == ["ses_v2_latest_abc", "ses_v2_older"]
        assert _latest_opencode_session(conn) == "ses_v2_latest_abc"
        assert _resolve_session_arg(conn, "latest") == "ses_v2_latest_abc"
        assert _resolve_session_arg(conn, "ses_v2_older") == "ses_v2_older"
        assert _resolve_session_arg(conn, "latest_abc") == "ses_v2_latest_abc"
        assert _opencode_session_row(conn, "ses_v2_latest_abc")["title"] == "Latest OpenCode 2.3 task"

        msgs = _opencode_messages(conn, "ses_v2_latest_abc")
        assert [m["role"] for m in msgs] == ["user", "idle", "assistant", "assistant"]
        assert msgs[0]["_parts"][0]["text"] == "Please inspect trace.py"

        # Inline content parts populate both _parts on message and _opencode_parts(conn, id)
        assert [p["type"] for p in msgs[2]["_parts"]] == ["reasoning", "text"]
        assert [p["text"] for p in _opencode_parts(conn, "msg_v2_a1_inline")] == [
            "checking tables",
            "Here is the schema.",
        ]

        # session_part table rows use ordinal order and composite _id (no id column)
        assert "_parts" not in msgs[3]
        parts2 = _opencode_parts(conn, "msg_v2_a2_parts")
        assert [p["type"] for p in parts2] == ["tool", "text"]
        assert parts2[0]["_id"] == "msg_v2_a2_parts:0"
        assert parts2[0]["callID"] == "call_9"
        assert parts2[1]["_id"] == "msg_v2_a2_parts:1"
    finally:
        conn.close()


def test_mixed_v1_and_v2_opencode_db_unions_deduplicates_and_keeps_newer_legacy(tmp_path):
    db_path = tmp_path / "mixed.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE session ("
        "id TEXT PRIMARY KEY, title TEXT, directory TEXT, time_created INTEGER, time_updated INTEGER,"
        " tokens_input INTEGER, tokens_output INTEGER, tokens_reasoning INTEGER, tokens_cache_read INTEGER)"
    )
    conn.execute(
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT)"
    )
    conn.execute(
        "CREATE TABLE session_v2 ("
        "id TEXT PRIMARY KEY, project_id TEXT, title TEXT, directory TEXT, time_created INTEGER,"
        " time_updated INTEGER, tokens_input INTEGER, tokens_output INTEGER,"
        " tokens_reasoning INTEGER, tokens_cache_read INTEGER)"
    )
    conn.execute(
        "CREATE TABLE session_message ("
        "id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,"
        " time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    # Shared id present in both tables (v2 must win)
    conn.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_shared", "Old V1 title", "/tmp/old", 1000, 1500, 10, 5, 0, 0),
    )
    conn.execute(
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_shared", "p1", "Updated V2 title", "/tmp/new", 1000, 3000, 20, 10, 0, 0),
    )
    # V2-only row
    conn.execute(
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_v2_only", "p1", "V2 only", "/tmp/v2", 2000, 2500, 30, 15, 0, 0),
    )
    # Legacy-only rows: one NEWER than every v2 row, one older
    conn.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_legacy_newest", "Newest Legacy", "/tmp/leg-new", 4000, 6000, 50, 25, 0, 0),
    )
    conn.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_legacy_old", "Old Legacy", "/tmp/leg-old", 100, 200, 5, 2, 0, 0),
    )
    conn.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?)",
        ("msg_leg_1", "ses_legacy_newest", 4100, json.dumps({"role": "assistant", "time": {"created": 4100, "completed": 4500}})),
    )
    conn.commit()
    conn.close()

    ro = _opencode_connect(db_path)
    assert ro is not None
    try:
        sessions = _opencode_sessions(ro, limit=10)
        assert [s["id"] for s in sessions] == [
            "ses_legacy_newest",
            "ses_shared",
            "ses_v2_only",
            "ses_legacy_old",
        ]
        assert next(s for s in sessions if s["id"] == "ses_shared")["title"] == "Updated V2 title"
        assert _latest_opencode_session(ro) == "ses_legacy_newest"
        assert _resolve_session_arg(ro, "latest") == "ses_legacy_newest"
        assert _resolve_session_arg(ro, "legacy_newest") == "ses_legacy_newest"
        # Unknown session ID must return None (never fabricate an empty session)
        assert _resolve_session_arg(ro, "ses_does_not_exist") is None
        # Ambiguous abbreviation matching multiple sessions raises ValueError
        try:
            _resolve_session_arg(ro, "ses_legacy")
        except ValueError as exc:
            assert "Ambiguous" in str(exc)
        else:
            raise AssertionError("expected ValueError for ambiguous OpenCode session abbreviation")
        # Legacy-only session still loads messages from legacy `message` table
        msgs = _opencode_messages(ro, "ses_legacy_newest")
        assert len(msgs) == 1 and msgs[0]["_id"] == "msg_leg_1"
    finally:
        ro.close()


def test_opencode_v2_compaction_message_is_surfaced_and_joined(tmp_path):
    db_path = tmp_path / "compaction_v2.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE session_v2 ("
        "id TEXT PRIMARY KEY, project_id TEXT, title TEXT, directory TEXT, time_created INTEGER,"
        " time_updated INTEGER, tokens_input INTEGER, tokens_output INTEGER,"
        " tokens_reasoning INTEGER, tokens_cache_read INTEGER)"
    )
    conn.execute(
        "CREATE TABLE session_message ("
        "id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,"
        " time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    conn.execute(
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_compact", "p1", "Compaction run", "/tmp/c", 1700000000000, 1700000100000, 500, 100, 0, 0),
    )
    conn.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "msg_u1",
            "ses_compact",
            "user",
            1,
            1700000001000,
            1700000001000,
            json.dumps({"text": "Long coding session", "time": {"created": 1700000001000}}),
        ),
    )
    conn.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "msg_c1",
            "ses_compact",
            "compaction",
            2,
            1700000010000,
            1700000040000,
            json.dumps({
                "status": "completed",
                "reason": "auto",
                "summary": "## Objective\nKeep working on trace.",
                "time": {"created": 1700000010000},
            }),
        ),
    )
    conn.commit()
    conn.close()

    ro = _opencode_connect(db_path)
    assert ro is not None
    try:
        msgs = _opencode_messages(ro, "ses_compact")
        assert len(msgs) == 2
        comp = msgs[1]
        assert comp["role"] == "assistant"
        assert comp["_request_kind"] == "compaction"
        assert comp["_opencode_type"] == "compaction"
        assert comp["_compaction"]["reason"] == "auto"
        assert comp["_compaction"]["status"] == "completed"
        assert comp["time"]["created"] == 1700000010000
        assert comp["time"]["completed"] == 1700000040000
        assert comp["_parts"][0]["text"].startswith("## Objective")

        receipt = {
            "request_id": "req_compact_oc",
            "session_id": "ses_compact",
            "logged_at_s": 1700000040.5,
            "request_elapsed_s": 30.0,
            "prompt_tokens": 12000,
            "completion_tokens": 400,
        }
        joined = _join_session(ro, "ses_compact", [receipt], [])
        assistant_turns = [t for t in joined["turns"] if t["kind"] == "assistant"]
        assert len(assistant_turns) == 1
        assert assistant_turns[0]["receipt"] == receipt
        assert assistant_turns[0]["message"]["_request_kind"] == "compaction"
        assert assistant_turns[0]["message"]["time"]["created"] == 1700000010000
        assert "compaction" in assistant_turns[0]["join"].lower()
    finally:
        ro.close()


def test_opencode_connect_handles_uri_special_chars_and_readonly_wal_dir(tmp_path):
    special_dir = tmp_path / "dir #1?q=a%20b"
    special_dir.mkdir(parents=True)
    db_path = special_dir / "opencode.db"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE session_v2 ("
        "id TEXT PRIMARY KEY, title TEXT, directory TEXT, time_created INTEGER, time_updated INTEGER,"
        " tokens_input INTEGER, tokens_output INTEGER, tokens_reasoning INTEGER, tokens_cache_read INTEGER)"
    )
    conn.execute(
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ses_wal_1", "WAL test", "/tmp/w", 1000, 2000, 10, 5, 0, 0),
    )
    conn.commit()
    conn.close()

    # Remove -shm if present and lock directory read-only so ?mode=ro fails to mmap -shm
    shm = Path(f"{db_path}-shm")
    if shm.exists():
        shm.unlink()
    special_dir.chmod(0o555)
    try:
        ro = _opencode_connect(db_path)
        assert ro is not None
        try:
            sessions = _opencode_sessions(ro)
            assert [s["id"] for s in sessions] == ["ses_wal_1"]
        finally:
            ro.close()
    finally:
        special_dir.chmod(0o755)


def test_connect_sqlite_readonly_never_falls_back_to_immutable_on_live_lock(
    tmp_path, monkeypatch
):
    """Finding 10: live-writer 'database is locked' / 'busy' must NEVER retry with immutable=1."""
    import pytest
    from mtplx.commands import trace_clients

    db_path = tmp_path / "live.db"
    sqlite3.connect(db_path).close()

    uris_seen: list[str] = []

    def fake_connect(database: str, **_kw):
        uris_seen.append(database)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(trace_clients.sqlite3, "connect", fake_connect)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        trace_clients.connect_sqlite_readonly(db_path)

    assert len(uris_seen) == 1
    assert "immutable=1" not in uris_seen[0]

    # Also verify 'busy' error never falls back to immutable=1.
    uris_seen.clear()

    def fake_connect_busy(database: str, **_kw):
        uris_seen.append(database)
        raise sqlite3.OperationalError("database is busy")

    monkeypatch.setattr(trace_clients.sqlite3, "connect", fake_connect_busy)
    with pytest.raises(sqlite3.OperationalError, match="database is busy"):
        trace_clients.connect_sqlite_readonly(db_path)

    assert len(uris_seen) == 1
    assert "immutable=1" not in uris_seen[0]

    # R2.10: Extended SQLite lock codes (SQLITE_IOERR_LOCK, SQLITE_IOERR_RDLOCK,
    # SQLITE_READONLY_CANTLOCK) MUST NEVER trigger immutable=1 fallback, while
    # SQLITE_READONLY_DIRECTORY (1544) still allows readonly-dir WAL fallback.
    class _ExtendedOpError(sqlite3.OperationalError):
        def __init__(self, msg: str, code: int, name: str) -> None:
            super().__init__(msg)
            self.sqlite_errorcode = code
            self.sqlite_errorname = name

    for code, name, msg in (
        (3850, "SQLITE_IOERR_LOCK", "disk I/O error"),
        (2314, "SQLITE_IOERR_RDLOCK", "disk I/O error"),
        (520, "SQLITE_READONLY_CANTLOCK", "attempt to write a readonly database"),
        (5130, "SQLITE_IOERR_SHMLOCK", "disk I/O error"),
        (8, "SQLITE_READONLY", "unable to acquire cantlock on WAL"),
    ):
        err = _ExtendedOpError(msg, code, name)
        assert trace_clients._is_readonly_wal_fallback_error(err) is False, (code, name)
        uris_seen.clear()

        def fake_connect_lock(database: str, _err=err, **_kw):
            uris_seen.append(database)
            raise _err

        monkeypatch.setattr(trace_clients.sqlite3, "connect", fake_connect_lock)
        with pytest.raises(sqlite3.OperationalError):
            trace_clients.connect_sqlite_readonly(db_path)
        assert len(uris_seen) == 1
        assert "immutable=1" not in uris_seen[0]

    # Genuine readonly-directory error (SQLITE_READONLY_DIRECTORY = 1544) IS allowed to fallback.
    ro_dir_err = _ExtendedOpError(
        "attempt to write a readonly database", 1544, "SQLITE_READONLY_DIRECTORY"
    )
    assert trace_clients._is_readonly_wal_fallback_error(ro_dir_err) is True
