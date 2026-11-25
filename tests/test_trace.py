"""Unit tests for mtplx trace Pi/Hermes sessions & autopsy, live/record auto-port & auth, and priority/preemption telemetry."""

from __future__ import annotations

import io
import json
import sqlite3
import urllib.error
from argparse import Namespace
from pathlib import Path

import pytest

from mtplx import daemon_client
from mtplx.commands import trace, trace_clients, trace_report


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

    monkeypatch.setattr(trace.urllib.request, "urlopen", fake_urlopen)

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
    assert seen_probe == [(8000, "secret-live-token"), (18083, "secret-live-token")]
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

    monkeypatch.setattr(trace.urllib.request, "urlopen", fake_urlopen_down)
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

    monkeypatch.setattr(trace.urllib.request, "urlopen", fake_urlopen_403)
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

    monkeypatch.setattr(trace.urllib.request, "urlopen", fake_urlopen_ok)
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
