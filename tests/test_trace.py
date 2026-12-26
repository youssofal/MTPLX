"""Unit tests for mtplx trace Pi/Hermes sessions & autopsy, live/record auto-port & auth, and priority/preemption telemetry."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import urllib.error
from argparse import Namespace
from pathlib import Path

import pytest

from mtplx import daemon_client
from mtplx.commands import trace, trace_clients, trace_record, trace_report


def _patch_trace_http(monkeypatch, fake_urlopen):
    """Patch trace HTTP calls so tests pass both standalone and with Lane E1's open_daemon_request."""
    monkeypatch.setattr(trace.urllib.request, "urlopen", fake_urlopen)

    def fake_open_daemon_request(request, *, api_key=None, timeout=3.0):
        if api_key and not request.has_header("Authorization"):
            request.add_header("Authorization", f"Bearer {api_key}")
        return fake_urlopen(request, timeout=timeout)

    if hasattr(daemon_client, "open_daemon_request"):
        monkeypatch.setattr(daemon_client, "open_daemon_request", fake_open_daemon_request)


def _write_pi_transcript(
    path: Path,
    *,
    session_id: str,
    cwd: str = "/tmp/proj",
    reasoning_text: str = "step one check inputs\n\nstep two verify invariants",
    visible_text: str = "Everything looks ready.",
    output_tokens: int = 42,
    timestamp: str = "2026-11-25T12:00:00Z",
    stop_reason: str = "stop",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"type": "session", "id": session_id, "cwd": cwd, "timestamp": timestamp},
        {
            "type": "message",
            "id": f"{session_id}_u1",
            "parentId": None,
            "timestamp": timestamp,
            "message": {"role": "user", "content": "Inspect the build"},
        },
        {
            "type": "message",
            "id": f"{session_id}_a1",
            "parentId": f"{session_id}_u1",
            "timestamp": timestamp,
            "message": {
                "role": "assistant",
                "stopReason": stop_reason,
                "content": [
                    {"type": "thinking", "thinking": reasoning_text},
                    {"type": "text", "text": visible_text},
                ],
                "usage": {"input": 100, "output": output_tokens, "cacheRead": 20},
            },
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_hermes_db(path: Path, *, session_id: str = "hermes_ses_1", title: str = "Hermes task") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE sessions ("
        "id TEXT PRIMARY KEY, title TEXT, cwd TEXT, started_at REAL, updated_at REAL)"
    )
    conn.execute(
        "CREATE TABLE messages ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT,"
        " reasoning_content TEXT, tool_calls TEXT, tool_call_id TEXT, finish_reason TEXT, timestamp REAL)"
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
        (session_id, title, "/tmp/hermes-work", 1700000100.0, 1700000200.0),
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
        (session_id, "Run checks", 1700000105.0),
    )
    repeated_para = " ".join(["checking the same condition repeatedly across iterations"] * 4)
    conn.execute(
        "INSERT INTO messages (session_id, role, content, reasoning_content, finish_reason, timestamp) "
        "VALUES (?, 'assistant', ?, ?, 'stop', ?)",
        (
            session_id,
            "Completed analysis.",
            f"{repeated_para}\n\n{repeated_para}\n\n{repeated_para}",
            1700000180.0,
        ),
    )
    conn.commit()
    conn.close()
    return path


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Pi & Hermes support in `trace sessions` and `trace autopsy`


def test_trace_sessions_pi_file_and_dir_without_opencode_db(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trace, "OPENCODE_DB", tmp_path / "missing_opencode.db")
    monkeypatch.setattr(trace, "LOGS_DIR", tmp_path / "empty_logs")
    pi_dir = tmp_path / "pi_sessions" / "proj-a"
    pi_file = _write_pi_transcript(
        pi_dir / "2026-11-25_pi_alpha.jsonl",
        session_id="pi_alpha",
        output_tokens=77,
        timestamp="2026-11-25T10:00:00Z",
    )
    _write_pi_transcript(
        tmp_path / "pi_sessions" / "proj-b" / "2026-11-25_pi_beta.jsonl",
        session_id="pi_beta",
        output_tokens=15,
        timestamp="2026-11-25T11:00:00Z",
    )
    req_log = tmp_path / "request-log-18083.jsonl"
    req_log.write_text(
        json.dumps({"request_id": "r1", "session_id": "pi_alpha"}) + "\n",
        encoding="utf-8",
    )

    rc = trace.cmd_trace(
        Namespace(
            trace_action="sessions",
            pi_session=str(pi_file),
            request_log=str(req_log),
            json=True,
        )
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert [s["id"] for s in payload["sessions"]] == ["pi_alpha"]
    assert payload["sessions"][0]["client"] == "pi"
    assert payload["sessions"][0]["tokens_output"] == 77
    assert payload["sessions"][0]["server_requests_matched"] == 1

    rc_dir = trace.cmd_trace(
        Namespace(
            trace_action="sessions",
            pi_session=str(tmp_path / "pi_sessions"),
            json=True,
        )
    )
    assert rc_dir == 0
    dir_payload = json.loads(capsys.readouterr().out)
    assert [s["id"] for s in dir_payload["sessions"]] == ["pi_beta", "pi_alpha"]


def test_trace_sessions_hermes_db_and_auto_discovery_without_opencode(tmp_path, monkeypatch, capsys):
    missing_oc = tmp_path / "missing_opencode.db"
    monkeypatch.setattr(trace, "OPENCODE_DB", missing_oc)
    monkeypatch.setattr(trace, "LOGS_DIR", tmp_path / "empty_logs")
    hermes_db = _make_hermes_db(tmp_path / ".hermes" / "state.db", session_id="hermes_99", title="Hermes debug")

    # Explicit --hermes-db works even without opencode.db
    rc = trace.cmd_trace(
        Namespace(
            trace_action="sessions",
            hermes_db=str(hermes_db),
            db=str(missing_oc),
            json=False,
        )
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Hermes sessions" in out
    assert "hermes_99" in out

    # Auto-discovery finds Pi and Hermes when default opencode.db does not exist
    pi_root = tmp_path / ".pi" / "agent" / "sessions"
    _write_pi_transcript(
        pi_root / "2026-11-25_pi_auto.jsonl",
        session_id="pi_auto",
        timestamp="2026-11-25T15:00:00Z",
    )
    monkeypatch.setattr(trace_clients, "DEFAULT_PI_SESSIONS_DIR", pi_root)
    monkeypatch.setattr(trace_clients, "DEFAULT_HERMES_HOME", tmp_path / ".hermes")

    rc_auto = trace.cmd_trace(
        Namespace(
            trace_action="sessions",
            db=str(missing_oc),
            json=True,
        )
    )
    assert rc_auto == 0
    auto_payload = json.loads(capsys.readouterr().out)
    ids = [s["id"] for s in auto_payload["sessions"]]
    assert ids == ["pi_auto", "hermes_99"]

    # When OpenCode DB is missing and neither Pi nor Hermes sessions exist, fail cleanly
    monkeypatch.setattr(trace_clients, "DEFAULT_PI_SESSIONS_DIR", tmp_path / "no_pi")
    monkeypatch.setattr(trace_clients, "DEFAULT_HERMES_HOME", tmp_path / "no_hermes")
    rc_empty = trace.cmd_trace(Namespace(trace_action="sessions", db=str(missing_oc), json=False))
    assert rc_empty == 1
    assert "no local Pi or Hermes sessions discovered" in capsys.readouterr().err


def test_trace_autopsy_pi_and_hermes_without_opencode_db(tmp_path, monkeypatch, capsys):
    missing_oc = tmp_path / "missing_opencode.db"
    monkeypatch.setattr(trace, "OPENCODE_DB", missing_oc)
    monkeypatch.setattr(trace, "AUTOPSY_DIR", tmp_path / "autopsy")

    pi_file = _write_pi_transcript(
        tmp_path / "pi_autopsy.jsonl",
        session_id="pi_autopsy_1",
        reasoning_text="First inspect module layout and invariants carefully before editing.",
        visible_text="Patch ready.",
    )
    rc_pi = trace.cmd_trace(
        Namespace(
            trace_action="autopsy",
            pi_session=str(pi_file),
            db=str(missing_oc),
            json=True,
        )
    )
    assert rc_pi == 0
    pi_out = json.loads(capsys.readouterr().out)
    assert pi_out["session_id"] == "pi_autopsy_1"
    assert pi_out["client"] == "pi"
    assert pi_out["results"][0]["reasoning_chars"] > 0
    assert Path(pi_out["results"][0]["dump_path"]).exists()

    hermes_db = _make_hermes_db(tmp_path / "hermes_autopsy.db", session_id="hermes_loop_1")
    rc_hermes = trace.cmd_trace(
        Namespace(
            trace_action="autopsy",
            hermes_db=str(hermes_db),
            session="hermes_loop",
            db=str(missing_oc),
            json=True,
        )
    )
    assert rc_hermes == 0
    h_out = json.loads(capsys.readouterr().out)
    assert h_out["session_id"] == "hermes_loop_1"
    assert h_out["client"] == "hermes"
    assert h_out["results"][0]["verdict"] == "LOOP"
    assert h_out["results"][0]["duplicated_paragraphs"]
    assert Path(h_out["results"][0]["dump_path"]).exists()


def test_trace_autopsy_auto_discovers_pi_when_opencode_missing(tmp_path, monkeypatch, capsys):
    missing_oc = tmp_path / "missing_opencode.db"
    monkeypatch.setattr(trace, "OPENCODE_DB", missing_oc)
    monkeypatch.setattr(trace, "AUTOPSY_DIR", tmp_path / "autopsy")
    pi_root = tmp_path / ".pi" / "agent" / "sessions"
    _write_pi_transcript(pi_root / "auto_session.jsonl", session_id="pi_auto_autopsy")
    monkeypatch.setattr(trace_clients, "DEFAULT_PI_SESSIONS_DIR", pi_root)
    monkeypatch.setattr(trace_clients, "DEFAULT_HERMES_HOME", tmp_path / ".hermes_empty")

    rc = trace.cmd_trace(
        Namespace(
            trace_action="autopsy",
            db=str(missing_oc),
            session="latest",
            json=True,
        )
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["session_id"] == "pi_auto_autopsy"
    assert payload["client"] == "pi"


# ---------------------------------------------------------------------------
# 2. `trace live` & `trace record`: daemon auto-port, Bearer auth, 401/403


def test_trace_live_auto_discovers_daemon_port_and_forwards_bearer_auth(tmp_path, monkeypatch, capsys):
    key_file = tmp_path / "api.key"
    key_file.write_text("secret-live-token\n", encoding="utf-8")

    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (8000, 18083))
    seen_probe: list[tuple[int, str | None]] = []

    def fake_classify(host: str, port: int, *, timeout: float = 1.5, api_key: str | None = None):
        seen_probe.append((port, api_key))
        if port == 18083 and api_key == "secret-live-token":
            daemon = daemon_client.RunningDaemon(
                host=host,
                port=port,
                model="test-model",
                model_path="/models/test",
                launch_id=None,
                pid=1234,
                api_key_required=True,
                health={"ok": True, "scheduler": {"telemetry": {"prefill_preemptions": 2, "prefill_preemption_wait_s": 0.25}}},
            )
            return daemon_client.PortOccupant(kind=daemon_client.PORT_MTPLX_SERVER, daemon=daemon)
        if port == 18083:
            return daemon_client.PortOccupant(kind=daemon_client.PORT_AUTH_REQUIRED)
        return daemon_client.PortOccupant(kind=daemon_client.PORT_FREE)

    monkeypatch.setattr(daemon_client, "classify_port_occupant", fake_classify)
    seen_requests: list[tuple[str, str | None]] = []

    def fake_urlopen(req, timeout=3.0):
        seen_requests.append((req.full_url, req.get_header("Authorization")))
        return _FakeHTTPResponse(
            {
                "active": [
                    {
                        "rid": "req-1",
                        "session_id": "ses-1",
                        "phase": "prefill",
                        "elapsed_s": 1.2,
                        "gen_tokens": 0,
                        "tps_now": 0.0,
                        "reasoning_chars": 0,
                        "request_priority": 1,
                    }
                ]
            }
        )

    _patch_trace_http(monkeypatch, fake_urlopen)

    rc = trace.cmd_trace(
        Namespace(
            trace_action="live",
            port=None,
            api_key_file=str(key_file),
            watch=False,
            json=False,
        )
    )
    assert rc == 0
    out = capsys.readouterr().out
    # Port 8000 is free and must never receive the secret; 18083 challenges first, then authenticates.
    assert seen_probe == [(8000, None), (18083, None), (18083, "secret-live-token")]
    assert seen_requests == [("http://127.0.0.1:18083/v1/mtplx/flight", "Bearer secret-live-token")]
    assert "prio=high" in out
    assert "scheduler prefill preemptions: 2 (0.250s wait)" in out


def test_trace_live_falls_back_to_8000_and_distinguishes_401_403(monkeypatch, capsys):
    # When nothing is running, fallback port must be 8000 (never 8002).
    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (8000, 18083))
    monkeypatch.setattr(
        daemon_client,
        "classify_port_occupant",
        lambda host, port, **kw: daemon_client.PortOccupant(kind=daemon_client.PORT_FREE),
    )
    attempted_urls: list[str] = []

    def fake_urlopen_down(req, timeout=3.0):
        attempted_urls.append(req.full_url)
        raise urllib.error.URLError("Connection refused")

    _patch_trace_http(monkeypatch, fake_urlopen_down)
    rc_down = trace.cmd_trace(Namespace(trace_action="live", port=None, watch=False, json=False))
    assert rc_down == 1
    assert attempted_urls == ["http://127.0.0.1:8000/v1/mtplx/flight"]
    assert "not reachable" in capsys.readouterr().err

    # When probe detects PORT_AUTH_REQUIRED (e.g. /health returned 401), report auth required cleanly.
    monkeypatch.setattr(
        daemon_client,
        "classify_port_occupant",
        lambda host, port, **kw: (
            daemon_client.PortOccupant(kind=daemon_client.PORT_AUTH_REQUIRED)
            if port == 18083
            else daemon_client.PortOccupant(kind=daemon_client.PORT_FREE)
        ),
    )
    rc_probe_auth = trace.cmd_trace(Namespace(trace_action="live", port=None, watch=False, json=False))
    assert rc_probe_auth == 1
    err_probe = capsys.readouterr().err
    assert "Authentication required — pass --api-key or --api-key-file" in err_probe
    assert "not reachable" not in err_probe

    # Explicit port returning HTTP 403 on /v1/mtplx/flight also gives a clear auth message.
    def fake_urlopen_403(req, timeout=3.0):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b""))

    _patch_trace_http(monkeypatch, fake_urlopen_403)
    rc_403 = trace.cmd_trace(Namespace(trace_action="live", port=18085, watch=False, json=False))
    assert rc_403 == 1
    err_403 = capsys.readouterr().err
    assert "Authentication required — pass --api-key or --api-key-file" in err_403
    assert "not reachable" not in err_403


def test_trace_record_auto_port_auth_and_401_handling(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (8000, 18084))
    monkeypatch.setattr(
        daemon_client,
        "classify_port_occupant",
        lambda host, port, **kw: (
            daemon_client.PortOccupant(kind=daemon_client.PORT_AUTH_REQUIRED)
            if port == 18084 and kw.get("api_key") != "good-key"
            else daemon_client.PortOccupant(
                kind=daemon_client.PORT_MTPLX_SERVER,
                daemon=daemon_client.RunningDaemon(
                    host=host,
                    port=port,
                    model="m",
                    model_path="/m",
                    launch_id=None,
                    pid=42,
                    api_key_required=True,
                    health={
                        "ok": True,
                        "scheduler": {
                            "telemetry": {
                                "active_priority": 1,
                                "prefill_preemptions": 1,
                                "prefill_preemption_wait_s": 0.12,
                            }
                        },
                    },
                ),
            )
            if port == 18084
            else daemon_client.PortOccupant(kind=daemon_client.PORT_FREE)
        ),
    )
    out_auth_fail = tmp_path / "fail.jsonl"
    rc_fail = trace.cmd_trace(
        Namespace(
            trace_action="record",
            port=None,
            out=str(out_auth_fail),
            duration=1.0,
            interval=0.5,
        )
    )
    assert rc_fail == 1
    assert not out_auth_fail.exists()
    assert "Authentication required — pass --api-key or --api-key-file" in capsys.readouterr().err

    seen_auth: list[tuple[str, str | None]] = []

    def fake_urlopen_ok(req, timeout=5.0):
        seen_auth.append((req.full_url, req.get_header("Authorization")))
        if req.full_url.endswith("/v1/mtplx/snapshot"):
            return _FakeHTTPResponse(
                {
                    "ts": 1700000000.0,
                    "in_flight": [{"request_id": "req-1"}],
                    "scheduler": {
                        "telemetry": {
                            "active_priority": 1,
                            "prefill_preemptions": 3,
                            "prefill_preemption_wait_s": 0.45,
                        }
                    },
                }
            )
        return _FakeHTTPResponse({"ok": True})

    _patch_trace_http(monkeypatch, fake_urlopen_ok)
    ticks = iter([0.0, 0.0, 0.1, 0.6, 0.6])
    monkeypatch.setattr(trace.time, "monotonic", lambda: next(ticks, 10.0))
    monkeypatch.setattr(trace.time, "sleep", lambda _s: None)

    out_ok = tmp_path / "record.jsonl"
    rc_ok = trace.cmd_trace(
        Namespace(
            trace_action="record",
            port=None,
            api_key="good-key",
            out=str(out_ok),
            duration=0.5,
            interval=0.5,
        )
    )
    assert rc_ok == 0
    lines = [json.loads(line) for line in out_ok.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["ev"] == "runtime"
    assert lines[0]["port"] == 18084
    assert lines[1]["ev"] == "system"
    assert lines[1]["scheduler"]["prefill_preemptions"] == 3
    assert all(auth == "Bearer good-key" for _, auth in seen_auth)


# ---------------------------------------------------------------------------
# 3. X-MTPLX-Priority & inter-chunk prefill preemption telemetry


def test_trace_request_surfaces_priority_and_preemption_telemetry(tmp_path, capsys):
    req_log = tmp_path / "request-log-8000.jsonl"
    receipt = {
        "request_id": "req_prio_1",
        "session_id": "ses_1",
        "logged_at_s": 1700000010.0,
        "prompt_tokens": 512,
        "completion_tokens": 64,
        "ttft_s": 0.25,
        "decode_tok_s": 48.0,
        "request_priority": 1,
        "prefill_preemptions": 2,
        "prefill_preemption_wait_s": 0.415,
    }
    req_log.write_text(json.dumps(receipt) + "\n", encoding="utf-8")

    rc_text = trace.cmd_trace(
        Namespace(
            trace_action="request",
            port=8000,
            request_log=str(req_log),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            request="req_prio_1",
            all=False,
            json=False,
        )
    )
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "priority / preemption" in out_text
    assert "high (1) (X-MTPLX-Priority)" in out_text
    assert "prefill_preemptions" in out_text
    assert "0.415s" in out_text

    rc_json = trace.cmd_trace(
        Namespace(
            trace_action="request",
            port=8000,
            request_log=str(req_log),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            request="req_prio_1",
            all=False,
            json=True,
        )
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["priority_preemption"] == {
        "request_priority": 1,
        "priority_label": "high",
        "prefill_preemptions": 2,
        "prefill_preemption_wait_s": 0.415,
    }


def test_trace_report_renders_priority_and_health_preemptions_when_present(tmp_path, capsys):
    pi_ts = "2026-11-25T12:00:05Z"
    pi_epoch = trace_clients._to_epoch_s(pi_ts)
    assert pi_epoch is not None
    pi_file = _write_pi_transcript(
        tmp_path / "pi_prio.jsonl",
        session_id="pi_prio_ses",
        timestamp=pi_ts,
    )
    req_log = tmp_path / "request-log-8000.jsonl"
    receipt = {
        "request_id": "req_pi_1",
        "session_id": "pi_prio_ses",
        "logged_at_s": pi_epoch + 1.0,
        "prompt_tokens": 120,
        "cached_tokens": 80,
        "new_prefill_tokens": 40,
        "completion_tokens": 42,
        "decode_tok_s": 40.0,
        "decode_elapsed_s": 1.05,
        "ttft_s": 0.25,
        "request_priority": 1,
        "prefill_preemptions": 1,
        "prefill_preemption_wait_s": 0.18,
    }
    req_log.write_text(json.dumps(receipt) + "\n", encoding="utf-8")

    sys_log = tmp_path / "system.jsonl"
    sys_records = [
        {
            "ev": "runtime",
            "ts": pi_epoch - 1.0,
            "port": 8000,
            "health": {
                "ok": True,
                "scheduler": {
                    "telemetry": {
                        "active_priority": 0,
                        "prefill_preemptions": 1,
                        "prefill_preemption_wait_s": 0.10,
                    }
                },
            },
        },
        {
            "ev": "system",
            "ts": pi_epoch + 2.0,
            "scheduler": {
                "active_priority": 1,
                "prefill_preemptions": 3,
                "prefill_preemption_wait_s": 0.42,
            },
        },
    ]
    sys_log.write_text("\n".join(json.dumps(r) for r in sys_records) + "\n", encoding="utf-8")

    out_html = tmp_path / "report.html"
    rc = trace_report.cmd_trace_report(
        Namespace(
            port=8000,
            pi_session=str(pi_file),
            request_log=str(req_log),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            system_log=str(sys_log),
            out=str(out_html),
            open=False,
        )
    )
    assert rc == 0
    html_text = out_html.read_text(encoding="utf-8")
    assert "Priority &amp; inter-chunk prefill preemption" in html_text
    assert "X-MTPLX-Priority" in html_text
    assert "Prefill preemptions" in html_text
    assert "Scheduler prefill preemptions (health)" in html_text
    assert "0.420s (+0.320s in window)" in html_text
    assert "high (1)" in html_text
    assert "0.180s" in html_text
    assert "prio:high" in html_text
    assert "1 preempt" in html_text
    assert '"priority_preemption": {"request_priority": 1' in html_text

    # When absent from both request logs and health records, keep report clean without the extra section.
    req_log_plain = tmp_path / "request-log-plain.jsonl"
    plain_receipt = {k: v for k, v in receipt.items() if k not in {"request_priority", "prefill_preemptions", "prefill_preemption_wait_s"}}
    req_log_plain.write_text(json.dumps(plain_receipt) + "\n", encoding="utf-8")
    out_plain = tmp_path / "report_plain.html"
    rc_plain = trace_report.cmd_trace_report(
        Namespace(
            port=8000,
            pi_session=str(pi_file),
            request_log=str(req_log_plain),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            system_log=None,
            out=str(out_plain),
            open=False,
        )
    )
    assert rc_plain == 0
    assert "Priority &amp; inter-chunk prefill preemption" not in out_plain.read_text(encoding="utf-8")

    # Health records alone (even with plain request receipts) still surface scheduler preemptions.
    out_health_only = tmp_path / "report_health_only.html"
    rc_health = trace_report.cmd_trace_report(
        Namespace(
            port=8000,
            pi_session=str(pi_file),
            request_log=str(req_log_plain),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            system_log=str(sys_log),
            out=str(out_health_only),
            open=False,
        )
    )
    assert rc_health == 0
    health_html = out_health_only.read_text(encoding="utf-8")
    assert "Priority &amp; inter-chunk prefill preemption" in health_html
    assert "Scheduler prefill preemptions (health)" in health_html


# ---------------------------------------------------------------------------
# 4. Regression tests for audit findings


def _make_opencode_v2_db(
    path: Path, *, session_id: str = "ses_oc_1", title: str = "OpenCode task", updated_ms: int = 1700000150000
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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
        "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, "p1", title, "/tmp/oc", updated_ms - 10000, updated_ms, 100, 50, 10, 0),
    )
    conn.execute(
        "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            f"{session_id}_a1",
            session_id,
            "assistant",
            1,
            updated_ms - 5000,
            updated_ms,
            json.dumps({
                "time": {"created": updated_ms - 5000, "completed": updated_ms},
                "content": [{"type": "text", "text": "OpenCode reply"}],
            }),
        ),
    )
    conn.commit()
    conn.close()
    return path


def test_missing_explicit_db_raises_value_error_not_name_error(tmp_path, monkeypatch, capsys):
    missing_explicit = tmp_path / "does_not_exist.db"
    monkeypatch.setattr(trace, "OPENCODE_DB", tmp_path / "default_opencode.db")

    with pytest.raises(ValueError, match="OpenCode database not found"):
        trace._load_client_session(Namespace(db=str(missing_explicit), session="latest"))

    rc_autopsy = trace.cmd_trace(
        Namespace(trace_action="autopsy", db=str(missing_explicit), session="latest", json=False)
    )
    assert rc_autopsy == 1
    assert str(missing_explicit) in capsys.readouterr().err


def test_multi_client_auto_discovery_merges_opencode_pi_hermes_when_opencode_exists(
    tmp_path, monkeypatch, capsys
):
    # OpenCode DB EXISTS on disk (middle timestamp), Hermes is oldest, Pi is newest.
    oc_db = _make_opencode_v2_db(
        tmp_path / "opencode.db",
        session_id="ses_oc_mid",
        title="OpenCode middle",
        updated_ms=1700000500000,
    )
    hermes_db = _make_hermes_db(
        tmp_path / ".hermes" / "state.db",
        session_id="hermes_oldest",
        title="Hermes older",
    )
    assert hermes_db.exists()
    pi_root = tmp_path / ".pi" / "agent" / "sessions"
    _write_pi_transcript(
        pi_root / "pi_newest.jsonl",
        session_id="pi_newest",
        timestamp="2026-11-26T04:00:00Z",
    )

    monkeypatch.setattr(trace, "OPENCODE_DB", oc_db)
    monkeypatch.setattr(trace, "LOGS_DIR", tmp_path / "empty_logs")
    monkeypatch.setattr(trace, "AUTOPSY_DIR", tmp_path / "autopsy")
    monkeypatch.setattr(trace_clients, "DEFAULT_PI_SESSIONS_DIR", pi_root)
    monkeypatch.setattr(trace_clients, "DEFAULT_HERMES_HOME", tmp_path / ".hermes")

    rc = trace.cmd_trace(Namespace(trace_action="sessions", json=True))
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert [s["id"] for s in payload["sessions"]] == ["pi_newest", "ses_oc_mid", "hermes_oldest"]
    assert [s["client"] for s in payload["sessions"]] == ["pi", "opencode", "hermes"]

    # `latest` resolves to Pi (newest across all 3), even though opencode.db exists!
    conn, session, _msgs = trace._load_client_session(Namespace(session="latest"))
    assert conn is None
    assert session["id"] == "pi_newest"
    assert session["client"] == "pi"

    # Explicit Hermes ID is found automatically even though opencode.db exists!
    conn_h, session_h, _msgs_h = trace._load_client_session(Namespace(session="hermes_oldest"))
    assert conn_h is None
    assert session_h["id"] == "hermes_oldest"
    assert session_h["client"] == "hermes"

    # Explicit OpenCode ID is found too!
    conn_oc, session_oc, _msgs_oc = trace._load_client_session(Namespace(session="ses_oc_mid"))
    assert conn_oc is not None
    try:
        assert session_oc["id"] == "ses_oc_mid"
        assert session_oc["client"] == "opencode"
    finally:
        conn_oc.close()

    # Unknown session ID raises clean ValueError (never returns an empty fabricated session!)
    with pytest.raises(ValueError, match="Session not found: totally_unknown_xyz"):
        trace._load_client_session(Namespace(session="totally_unknown_xyz"))

    # Unknown session ID against explicit non-default --db also raises clean ValueError
    explicit_oc_db = _make_opencode_v2_db(
        tmp_path / "explicit_opencode.db",
        session_id="ses_explicit_1",
        title="Explicit OC",
        updated_ms=1700000500000,
    )
    with pytest.raises(ValueError, match="OpenCode session not found: ses_nope"):
        trace._load_client_session(Namespace(db=str(explicit_oc_db), session="ses_nope"))


def test_pi_file_id_mismatch_mtime_latest_branch_consistency_and_timestamps(tmp_path):
    # 1. File/ID mismatch when passing explicit --pi-session <file>
    pi_file = _write_pi_transcript(
        tmp_path / "alpha.jsonl",
        session_id="pi_alpha_real",
        timestamp="2026-11-25T12:00:00Z",
    )
    with pytest.raises(ValueError, match="does not match"):
        trace_clients.load_pi_session(pi_file, session_id="wrong_session_id")
    # Matching explicit ID succeeds
    ses, _ = trace_clients.load_pi_session(pi_file, session_id="pi_alpha_real")
    assert ses["id"] == "pi_alpha_real"

    # 2. Branch consistency: abandoned branch tokens excluded in BOTH list_pi_sessions & load_pi_session
    branched = tmp_path / "branched.jsonl"
    branched_rows = [
        {"type": "session", "id": "pi_branched", "cwd": str(tmp_path), "timestamp": "2026-11-25T12:00:00Z"},
        {"type": "message", "id": "u1", "parentId": None, "timestamp": 1700000001, "message": {"role": "user", "timestamp": 1700000001, "content": "hi"}},
        {"type": "message", "id": "abandoned_a", "parentId": "u1", "timestamp": 1700000002, "message": {"role": "assistant", "stopReason": "stop", "content": "old branch", "usage": {"input": 10, "output": 999}}},
        {"type": "message", "id": "active_a", "parentId": "u1", "timestamp": 1700000003, "message": {"role": "assistant", "stopReason": "stop", "content": "kept branch", "usage": {"input": 10, "output": 37}}},
    ]
    branched.write_text("\n".join(json.dumps(r) for r in branched_rows) + "\n", encoding="utf-8")
    listed = trace_clients.list_pi_sessions(branched, limit=5)
    assert listed[0]["tokens_output"] == 37  # NOT 999 + 37!
    _bses, bmsgs = trace_clients.load_pi_session(branched)
    assert sum(m["tokens"]["output"] for m in bmsgs if m["role"] == "assistant") == 37

    # 3. Pi timestamp parsing: seconds vs ms normalization, reject bool and NaN/Inf
    ts_file = tmp_path / "timestamps.jsonl"
    ts_rows = [
        {"type": "session", "id": "pi_ts", "cwd": str(tmp_path)},
        # Epoch seconds (1700000100) must normalize to 1700000100000 ms (NOT 1700000100 ms!)
        {"type": "message", "id": "m_sec", "parentId": None, "timestamp": 1700000100, "message": {"role": "user", "timestamp": 1700000100, "content": "sec"}},
        # Epoch ms (1700000200000) stays 1700000200000 ms
        {"type": "message", "id": "m_ms", "parentId": "m_sec", "timestamp": 1700000200000, "message": {"role": "assistant", "timestamp": 1700000200000, "stopReason": "stop", "content": "ms"}},
        # Boolean timestamp must be rejected and fall back to record timestamp
        {"type": "message", "id": "m_bool", "parentId": "m_ms", "timestamp": 1700000300, "message": {"role": "assistant", "timestamp": True, "stopReason": "stop", "content": "bool"}},
        # NaN string timestamp must be rejected and fall back to record timestamp
        {"type": "message", "id": "m_nan", "parentId": "m_bool", "timestamp": 1700000400, "message": {"role": "assistant", "timestamp": "NaN", "stopReason": "stop", "content": "nan"}},
    ]
    ts_file.write_text("\n".join(json.dumps(r) for r in ts_rows) + "\n", encoding="utf-8")
    _, tmsgs = trace_clients.load_pi_session(ts_file)
    assert tmsgs[0]["time"]["created"] == pytest.approx(1700000100000.0)
    assert tmsgs[0]["_time_created_s"] == pytest.approx(1700000100.0)
    assert tmsgs[1]["time"]["created"] == pytest.approx(1700000200000.0)
    assert tmsgs[2]["time"]["created"] == pytest.approx(1700000300000.0)
    assert tmsgs[3]["time"]["created"] == pytest.approx(1700000400000.0)
    assert trace_clients._to_epoch_s(True) is None
    assert trace_clients._to_epoch_s(False) is None
    assert trace_clients._to_epoch_s(float("nan")) is None
    assert trace_clients._to_epoch_s(float("inf")) is None
    assert trace_clients._to_epoch_s("inf") is None

    # 4. mtime-ordered `latest` lookup returns newest valid file without reading older files
    pi_dir = tmp_path / "pi_mtime_dir"
    older = _write_pi_transcript(pi_dir / "older.jsonl", session_id="pi_older")
    newer = _write_pi_transcript(pi_dir / "newer.jsonl", session_id="pi_newer")
    os.utime(older, (1700000100, 1700000100))
    os.utime(newer, (1700000900, 1700000900))
    # Even if older file is unreadable, mtime-ordered `latest` stops at `newer` without touching `older`
    older.chmod(0o000)
    try:
        resolved = trace_clients._resolve_pi_file(pi_dir, session_id="latest")
        assert resolved == newer
    finally:
        older.chmod(0o644)


def test_hermes_activity_ordering_readonly_wal_and_minimal_schema(tmp_path):
    # Active long-running session with updated_at=NULL & newer message timestamp must outrank newer inactive sessions
    wal_dir = tmp_path / "hermes_wal_ro"
    wal_dir.mkdir()
    db_path = wal_dir / "state.db"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, started_at REAL, updated_at REAL)"
    )
    # Minimal messages table WITHOUT an `id` column
    conn.execute(
        "CREATE TABLE messages (session_id TEXT, role TEXT, content TEXT, timestamp TEXT)"
    )
    # Session 1 started oldest, updated_at=NULL, but has the newest message (ISO timestamp!)
    conn.execute("INSERT INTO sessions VALUES ('h_active', 'Active long run', 1700000010.0, NULL)")
    conn.execute("INSERT INTO sessions VALUES ('h_idle_a', 'Idle A', 1700000100.0, 1700000100.0)")
    conn.execute("INSERT INTO sessions VALUES ('h_idle_b', 'Idle B', 1700000200.0, 1700000200.0)")
    conn.execute(
        "INSERT INTO messages VALUES ('h_active', 'assistant', 'still going', '2026-11-26T01:00:00Z')"
    )
    conn.execute(
        "INSERT INTO messages VALUES ('h_idle_b', 'assistant', 'done earlier', '1700000200.0')"
    )
    conn.commit()
    conn.close()

    shm = Path(f"{db_path}-shm")
    if shm.exists():
        shm.unlink()
    wal_dir.chmod(0o555)
    try:
        # Even with limit=1, active session must NOT be dropped by premature SQL LIMIT!
        listed = trace_clients.list_hermes_sessions(db_path, limit=1)
        assert [s["id"] for s in listed] == ["h_active"]
        ses, msgs = trace_clients.load_hermes_session(db_path, session_id="latest")
        assert ses["id"] == "h_active"
        assert len(msgs) == 1 and msgs[0]["content"] == "still going"
    finally:
        wal_dir.chmod(0o755)


def test_system_log_window_scoping_restart_deltas_and_no_cumulative_summation(tmp_path, capsys):
    # 1. Nested cumulative scheduler snapshots on receipts must NOT be summed across turns!
    receipt_t1 = {
        "request_id": "r1",
        "session_id": "pi_nosum",
        "logged_at_s": 1700000010.0,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "request_priority": 1,
        "scheduler": {"telemetry": {"prefill_preemptions": 12, "prefill_preemption_wait_s": 1.5}},
    }
    prio_tel = trace._extract_priority_telemetry(receipt_t1)
    assert prio_tel == {"request_priority": 1, "priority_label": "high"}
    assert "prefill_preemptions" not in prio_tel

    # 2. Restart-safe monotonic delta computation
    restart_records = [
        {"ev": "runtime", "ts": 100.0, "port": 8000, "health": {"startup": {"pid": 101}, "scheduler": {"telemetry": {"prefill_preemptions": 10, "prefill_preemption_wait_s": 1.0}}}},
        {"ev": "system", "ts": 102.0, "scheduler": {"prefill_preemptions": 12, "prefill_preemption_wait_s": 1.4}},
        # Daemon restarts (pid 202, counter resets to 0 then rises to 3)
        {"ev": "runtime", "ts": 104.0, "port": 8000, "health": {"startup": {"pid": 202}, "scheduler": {"telemetry": {"prefill_preemptions": 0, "prefill_preemption_wait_s": 0.0}}}},
        {"ev": "system", "ts": 106.0, "scheduler": {"prefill_preemptions": 3, "prefill_preemption_wait_s": 0.5}},
    ]
    summary = trace._summarize_health_preemptions(restart_records)
    assert summary is not None
    assert summary["prefill_preemptions"] == 3
    assert summary["prefill_preemptions_delta"] == 5  # (12 - 10) + 0 + (3 - 0)
    assert summary["prefill_preemption_wait_delta_s"] == pytest.approx(0.9)
    assert summary["restarts"] == 1

    # 3. Single sample -> delta is unknown (None), never reports daemon lifetime count as delta
    single = trace._summarize_health_preemptions([restart_records[0]])
    assert single is not None
    assert single["prefill_preemptions"] == 10
    assert "prefill_preemptions_delta" not in single

    # 4. trace report scopes system.jsonl to session window & never displays lifetime count on flat delta
    pi_ts = "2026-11-25T12:00:05Z"
    pi_epoch = trace_clients._to_epoch_s(pi_ts)
    assert pi_epoch is not None
    pi_file = _write_pi_transcript(tmp_path / "pi_win.jsonl", session_id="pi_win", timestamp=pi_ts)
    req_log = tmp_path / "request-log-8000.jsonl"
    req_log.write_text(
        json.dumps({
            "request_id": "req_win_1",
            "session_id": "pi_win",
            "logged_at_s": pi_epoch + 1.0,
            "prompt_tokens": 100,
            "completion_tokens": 42,
            "decode_tok_s": 40.0,
            "decode_elapsed_s": 1.0,
            "ttft_s": 0.2,
        }) + "\n",
        encoding="utf-8",
    )
    sys_log = tmp_path / "system_window.jsonl"
    sys_records = [
        # Out-of-window sample 1 hour BEFORE session (count 0 -> would fake +12 delta if unscoped!)
        {"ev": "runtime", "ts": pi_epoch - 3600.0, "port": 8000, "health": {"scheduler": {"telemetry": {"prefill_preemptions": 0, "prefill_preemption_wait_s": 0.0}}}},
        # In-window flat daemon counter (12 -> 12 = +0 observed!)
        {"ev": "system", "ts": pi_epoch - 1.0, "scheduler": {"prefill_preemptions": 12, "prefill_preemption_wait_s": 2.0}},
        {"ev": "system", "ts": pi_epoch + 2.0, "scheduler": {"prefill_preemptions": 12, "prefill_preemption_wait_s": 2.0}},
        # Out-of-window sample 1 hour AFTER session (count 99 -> must be excluded!)
        {"ev": "system", "ts": pi_epoch + 3600.0, "scheduler": {"prefill_preemptions": 99, "prefill_preemption_wait_s": 9.9}},
    ]
    sys_log.write_text("\n".join(json.dumps(r) for r in sys_records) + "\n", encoding="utf-8")

    out_html = tmp_path / "report_window.html"
    rc = trace_report.cmd_trace_report(
        Namespace(
            port=8000,
            pi_session=str(pi_file),
            request_log=str(req_log),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            system_log=str(sys_log),
            out=str(out_html),
            open=False,
        )
    )
    assert rc == 0
    html_text = out_html.read_text(encoding="utf-8")
    assert "Prefill preemptions (window)" in html_text
    assert "+0 (0.00s)" in html_text
    assert "(+0 observed in window)" in html_text
    # The report names its input files, and pytest numbers the folder they are
    # in (pytest-7990): only the report's own words may not say 99.
    assert "99" not in html_text.replace(str(tmp_path), "")


def test_trace_report_and_autopsy_sanitize_session_id_against_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "METRICS_DIR", tmp_path / "metrics")
    monkeypatch.setattr(trace_report, "METRICS_DIR", tmp_path / "metrics")
    monkeypatch.setattr(trace, "AUTOPSY_DIR", tmp_path / "metrics" / "autopsy")

    malicious_id = "../../etc/passwd\x00evil"
    pi_file = _write_pi_transcript(
        tmp_path / "traversal.jsonl",
        session_id=malicious_id,
        timestamp="2026-11-25T12:00:05Z",
    )
    req_log = tmp_path / "request-log-8000.jsonl"
    req_log.write_text(json.dumps({"request_id": "r1", "session_id": malicious_id}) + "\n", encoding="utf-8")

    rc = trace_report.cmd_trace_report(
        Namespace(
            port=8000,
            pi_session=str(pi_file),
            request_log=str(req_log),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            system_log=None,
            out=None,
            open=False,
        )
    )
    assert rc == 0
    reports_dir = (tmp_path / "metrics" / "reports").resolve()
    written = list(reports_dir.glob("*.html"))
    assert len(written) == 1
    assert written[0].resolve().parent == reports_dir
    assert ".." not in written[0].name
    assert "\x00" not in written[0].name

    # Pure traversal IDs sanitize safely to fallback
    assert trace._safe_session_filename("..") == "session"
    assert trace._safe_session_filename("../../") == "session"


def test_trace_live_watch_explicit_port_refreshes_health_and_reads_flight_scheduler(monkeypatch, capsys):
    # Case 1: Explicit --port + --host + --watch when /v1/mtplx/flight has no scheduler -> refreshes /health each tick
    seen_urls: list[str] = []
    health_calls = 0

    def fake_urlopen_fallback(req, timeout=3.0):
        nonlocal health_calls
        seen_urls.append(req.full_url)
        if req.full_url.endswith("/health"):
            health_calls += 1
            return _FakeHTTPResponse(
                {
                    "ok": True,
                    "scheduler": {
                        "telemetry": {
                            "prefill_preemptions": health_calls,
                            "prefill_preemption_wait_s": 0.1 * health_calls,
                        }
                    },
                }
            )
        return _FakeHTTPResponse({"active": []})

    _patch_trace_http(monkeypatch, fake_urlopen_fallback)
    sleeps = 0

    def stop_after_two(_interval):
        nonlocal sleeps
        sleeps += 1
        if sleeps >= 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(trace.time, "sleep", stop_after_two)

    rc = trace.cmd_trace(
        Namespace(
            trace_action="live",
            host="10.0.0.5",
            port=18085,
            watch=True,
            interval=0.1,
            json=False,
        )
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert seen_urls == [
        "http://10.0.0.5:18085/v1/mtplx/flight",
        "http://10.0.0.5:18085/health",
        "http://10.0.0.5:18085/v1/mtplx/flight",
        "http://10.0.0.5:18085/health",
    ]
    assert "scheduler prefill preemptions: 1 (0.100s wait)" in out
    assert "scheduler prefill preemptions: 2 (0.200s wait)" in out

    # Case 2: Production /v1/mtplx/flight with Lane C scheduler.telemetry + active[].request_priority
    flight_only_urls: list[str] = []

    def fake_urlopen_flight_sched(req, timeout=3.0):
        flight_only_urls.append(req.full_url)
        return _FakeHTTPResponse(
            {
                "active": [
                    {
                        "rid": "req-hi",
                        "session_id": "ses-hi",
                        "phase": "decode",
                        "elapsed_s": 2.5,
                        "gen_tokens": 50,
                        "tps_now": 45.0,
                        "reasoning_chars": 120,
                        "request_priority": 1,
                    }
                ],
                "scheduler": {
                    "telemetry": {
                        "foreground_pending": 2,
                        "idle_pending": 1,
                        "persistence_pending": 0,
                        "active_priority": 1,
                        "active_queue_wait_s": 0.085,
                        "prefill_preemptions": 4,
                        "prefill_preemption_wait_s": 0.62,
                    }
                },
            }
        )

    _patch_trace_http(monkeypatch, fake_urlopen_flight_sched)
    rc2 = trace.cmd_trace(Namespace(trace_action="live", port=8000, watch=False, json=False))
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert flight_only_urls == ["http://127.0.0.1:8000/v1/mtplx/flight"]
    assert "prio=high" in out2
    assert "scheduler prefill preemptions: 4 (0.620s wait)" in out2
    assert "scheduler queue: fg=2  idle=1  persist=0  queue_wait=0.085s  active_prio=high" in out2


def test_http_get_json_uses_open_daemon_request_when_present(monkeypatch):
    captured: list[tuple[str, str | None, str | None, float]] = []

    def fake_open(request, *, api_key=None, timeout=3.0):
        # Must NOT pre-attach Authorization header before open_daemon_request verifies origin
        captured.append((request.full_url, request.get_header("Authorization"), api_key, timeout))
        return _FakeHTTPResponse({"ok": True})

    monkeypatch.setattr(daemon_client, "open_daemon_request", fake_open, raising=False)
    payload = trace._http_get_json("127.0.0.1", 18083, "/v1/mtplx/flight", api_key="tok-123", timeout=4.0)
    assert payload == {"ok": True}
    assert captured == [("http://127.0.0.1:18083/v1/mtplx/flight", None, "tok-123", 4.0)]


def test_trace_record_consolidated_no_duplicate_in_trace_module():
    assert not hasattr(trace, "_cmd_record")
    assert callable(trace_record.cmd_trace_record)
    assert callable(trace_record.system_sample)


def test_trace_session_and_report_catch_sqlite_error_cleanly(tmp_path, capsys):
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database file")
    req_log = tmp_path / "request-log-8000.jsonl"
    req_log.write_text(json.dumps({"request_id": "r1"}) + "\n", encoding="utf-8")

    rc_session = trace.cmd_trace(
        Namespace(
            trace_action="session",
            port=8000,
            db=str(corrupt_db),
            request_log=str(req_log),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            session="latest",
            json=False,
        )
    )
    assert rc_session == 1
    assert capsys.readouterr().err.strip()

    rc_report = trace_report.cmd_trace_report(
        Namespace(
            port=8000,
            db=str(corrupt_db),
            request_log=str(req_log),
            flight_log=str(tmp_path / "missing_flight.jsonl"),
            system_log=None,
            session="latest",
            out=str(tmp_path / "out.html"),
            open=False,
        )
    )
    assert rc_report == 1
    assert capsys.readouterr().err.strip()


def test_trace_live_watch_auto_discovered_refreshes_health_on_later_ticks(monkeypatch, capsys):
    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (8000,))
    daemon = daemon_client.RunningDaemon(
        host="127.0.0.1",
        port=8000,
        model="m",
        model_path="/m",
        launch_id=None,
        pid=99,
        api_key_required=False,
        health={"ok": True, "scheduler": {"telemetry": {"prefill_preemptions": 1, "prefill_preemption_wait_s": 0.1}}},
    )
    monkeypatch.setattr(
        daemon_client,
        "classify_port_occupant",
        lambda host, port, **kw: daemon_client.PortOccupant(kind=daemon_client.PORT_MTPLX_SERVER, daemon=daemon),
    )
    seen: list[str] = []

    def fake_urlopen(req, timeout=3.0):
        seen.append(req.full_url)
        if req.full_url.endswith("/health"):
            return _FakeHTTPResponse(
                {"ok": True, "scheduler": {"telemetry": {"prefill_preemptions": 5, "prefill_preemption_wait_s": 0.75}}}
            )
        return _FakeHTTPResponse({"active": []})

    _patch_trace_http(monkeypatch, fake_urlopen)
    sleeps = 0

    def stop_on_second(_interval):
        nonlocal sleeps
        sleeps += 1
        if sleeps >= 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(trace.time, "sleep", stop_on_second)
    rc = trace.cmd_trace(Namespace(trace_action="live", port=None, watch=True, interval=0.1, json=False))
    assert rc == 0
    out = capsys.readouterr().out
    # Tick 0 uses startup daemon.health (no extra /health); tick 1 refreshes /health live!
    assert seen == [
        "http://127.0.0.1:8000/v1/mtplx/flight",
        "http://127.0.0.1:8000/v1/mtplx/flight",
        "http://127.0.0.1:8000/health",
    ]
    assert "scheduler prefill preemptions: 1 (0.100s wait)" in out
    assert "scheduler prefill preemptions: 5 (0.750s wait)" in out


def test_trace_http_get_json_always_routes_through_open_daemon_request(monkeypatch):
    """Finding 5: _http_get_json must always use open_daemon_request (no raw urlopen fallback)."""
    called: list[tuple[str, str | None]] = []

    def fake_open(req, *, api_key=None, timeout=5.0, verify_origin=True):
        assert req.get_header("Authorization") is None
        called.append((req.full_url, api_key))
        return _FakeHTTPResponse({"ok": True})

    monkeypatch.setattr(daemon_client, "open_daemon_request", fake_open)
    monkeypatch.setattr(
        trace.urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("raw urlopen must not run")),
    )
    data = trace._http_get_json("127.0.0.1", 18083, "/v1/mtplx/flight", api_key="secret")
    assert data == {"ok": True}
    assert called == [("http://127.0.0.1:18083/v1/mtplx/flight", "secret")]


def test_trace_inspector_and_diagnostics_exclude_foreign_port_system_samples():
    """Finding 10: foreign-port system.jsonl records must never be attributed to another port's request."""
    from mtplx.commands import trace_analysis, trace_report

    receipt = {
        "request_id": "req-8000",
        "port": 8000,
        "logged_at_s": 1010.0,
        "request_elapsed_s": 10.0,
        "prompt_tokens": 100,
        "completion_tokens": 20,
    }
    flight = [
        {"ev": "s", "ts": 1001.0, "gen": 0, "context_tokens": 100, "active_memory_bytes": 1000},
        {"ev": "s", "ts": 1005.0, "gen": 10, "context_tokens": 110, "active_memory_bytes": 1000},
        {"ev": "s", "ts": 1010.0, "gen": 20, "context_tokens": 120, "active_memory_bytes": 1000},
    ]
    raw_system = [
        {"ev": "runtime", "ts": 999.0, "port": 18083, "pid": 9999},
        {"ev": "system", "ts": 1004.0, "thermal_state": "critical", "swap_used_mb": 9000},
        {"ev": "system", "ts": 1009.0, "thermal_state": "critical", "swap_used_mb": 9000},
    ]

    # Direct request_diagnostics call filters out foreign port 18083 samples.
    diag = trace_analysis.request_diagnostics(receipt, flight, raw_system, port=8000)
    assert diag["system_sample_count"] == 0
    assert all("system" not in interval for interval in diag["intervals"])

    # _sec_inspector uses scoped_system (not raw system) for request_diagnostics too.
    scoped_system = trace._scope_system_records(
        raw_system, start_s=1000.0, end_s=1010.0, port=8000
    )
    assert scoped_system == []
    joined = {
        "session": {"id": "ses-1", "title": "t", "directory": "/tmp"},
        "turns": [
            {
                "turn": 1,
                "kind": "assistant",
                "receipt": receipt,
                "flight": flight,
                "message": {"_id": "m1", "_parts": [], "_request_kind": "assistant"},
                "join": "exact",
            }
        ],
        "unmatched_receipts": [],
    }
    html = trace_report._sec_inspector(
        joined, None, None, raw_system, scoped_system=scoped_system
    )
    assert "9000" not in html
    assert '"system_sample_count": 0' in html


def test_r2_10_source_port_parses_request_log_filename_and_drops_foreign_port_samples():
    """R2.10: request-log-<port>.jsonl parses port cleanly and foreign-port samples never leak."""
    from mtplx.commands import trace_analysis

    # 1) Explicit --request-log without --port parses port from filename (never 0!).
    assert (
        trace._source_port(Namespace(port=None, request_log="/tmp/logs/request-log-8000.jsonl"))
        == 8000
    )
    assert (
        trace._source_port(
            Namespace(port=None, request_log="/tmp/logs/request-log-18083.jsonl.1")
        )
        == 18083
    )
    assert (
        trace._source_port(
            Namespace(port=9000, request_log="/tmp/logs/request-log-8000.jsonl")
        )
        == 9000
    )

    # 2) Samples appearing BEFORE a foreign-port runtime event (inferred foreign runtime port)
    #    or tagged with another port must NEVER leak into port 8000 scoping or diagnostics.
    raw_system = [
        {"ev": "system", "ts": 1003.0, "thermal_state": "critical", "swap_used_mb": 7777},
        {"ev": "runtime", "ts": 1005.0, "port": 18083, "pid": 9999},
        {"ev": "system", "ts": 1007.0, "thermal_state": "critical", "swap_used_mb": 8888},
    ]
    assert (
        trace._scope_system_records(raw_system, start_s=1000.0, end_s=1010.0, port=8000)
        == []
    )
    receipt = {
        "request_id": "req-8000",
        "logged_at_s": 1010.0,
        "request_elapsed_s": 10.0,
        "prompt_tokens": 100,
        "completion_tokens": 20,
    }
    flight = [
        {"ev": "s", "ts": 1001.0, "gen": 0, "context_tokens": 100, "active_memory_bytes": 1000},
        {"ev": "s", "ts": 1008.0, "gen": 20, "context_tokens": 120, "active_memory_bytes": 1000},
    ]
    diag = trace_analysis.request_diagnostics(receipt, flight, raw_system, port=8000)
    assert diag["system_sample_count"] == 0
    assert all("system" not in interval for interval in diag["intervals"])

    # Matching port 18083 still keeps its own samples cleanly.
    diag_18083 = trace_analysis.request_diagnostics(receipt, flight, raw_system, port=18083)
    assert diag_18083["system_sample_count"] == 2
