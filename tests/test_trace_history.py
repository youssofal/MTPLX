import json
from contextlib import closing

import pytest

from mtplx import cli
from mtplx.commands import trace, trace_dips
from mtplx.server.flight_history import FlightHistory


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(trace, "METRICS_DIR", tmp_path)
    return tmp_path / "request-log-8000.jsonl", tmp_path / "flight-8000.jsonl"


def _json(capsys, *args):
    assert cli.main(["trace", *args, "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_history_compares_only_matching_receipts_after_rotation(logs, capsys, monkeypatch):
    _, flight = logs
    receipt = dict(served_model_id="Nano-BF16", compute_mode="lossless", decode_tok_s=54,
                   context_len=4100, completion_tokens=4, energy_joules=1, energy_source="ioreport",
                   prefill_native_pct=None, draft_native_pct=98, verify_native_pct=99,
                   native_round_pct=98, verify_total_rounds=100)
    with closing(FlightHistory(str(flight))) as history:
        history.append([
            dict(ev="end", ts=1, rid="older", _receipt=receipt),
            dict(ev="end", ts=2, rid="measured", _receipt=receipt),
            dict(ev="end", ts=3, rid="other", _receipt={"served_model_id": "Other"}),
        ])
    monkeypatch.setattr(trace, "_load_receipts", lambda *a, **kw: pytest.fail("loaded all receipts"))
    result = _json(capsys, "history", "--port", "8000", "--model", "nAnO", "--limit", "1")
    assert result["port"] == 8000
    row, = result["requests"]
    assert (row["request_id"], row["logged_at_s"], row["joules_per_token"]) == ("measured", 2, .25)
    assert receipt.items() <= row.items()
    assert cli.main(["trace", "history", "--model", "nano"]) == 0
    text = capsys.readouterr().out
    assert "J/tok" in text and "0.2500" in text and text.index("measured") < text.index("older")


def test_history_pre_index_projects_metrics_and_preserves_missing_energy(logs, capsys):
    requests, _ = logs
    base = dict(request_id="ok", energy_joules=2, completion_tokens=8, energy_source="ioreport",
                session_id="private", text_preview="private")
    requests.with_suffix(".jsonl.1").write_text(json.dumps(base))
    requests.write_text("\n".join(json.dumps(dict(base, **extra)) for extra in (
        dict(request_id="empty", completion_tokens=0),
        dict(request_id="missing", energy_source="unavailable"),
        dict(request_id="one_of_five", joules_per_token=.05),  # 40 tokens were written on its 2 joules
    )) + "\n{")
    rows = _json(capsys, "history")["requests"]
    assert [(r["request_id"], r["joules_per_token"]) for r in rows] == [
        ("one_of_five", .05), ("missing", None), ("empty", None), ("ok", .25),
    ]
    assert "private" not in json.dumps(rows)


def test_request_uses_archived_samples_and_keeps_current_receipt_and_explicit_logs(logs, capsys):
    requests, flight = logs
    rid = "archived"
    samples = [dict(ev="s", rid=rid, ts=t, gen=t*10) for t in (1, 2)]
    hardware = dict(ev="mem", ts=1.5, active=[dict(rid="unrelated"), dict(rid=rid)], gpu_freq_mhz=1600)
    with closing(FlightHistory(str(flight))) as history:
        history.append([*samples, hardware, dict(ev="end", rid=rid, ts=3, _receipt={"completion_tokens": 20})])
    result = _json(capsys, "request", "archiv")
    assert result["receipt"]["request_id"] == rid
    assert result["intervals"][0]["tok_s"] == 10
    assert result["dips"] == trace_dips.analyze_dips(result["receipt"], [*samples, hardware])
    assert result["hardware"][0]["gpu_freq_mhz"] == 1600
    assert "unrelated" not in json.dumps(result)

    raw = dict(request_id=rid, scheduler_lane="streams", inkling_streams={"rounds": 15})
    requests.with_suffix(".jsonl.1").write_text(json.dumps(dict(raw, text_preview="private")))
    requests.write_text('{"request_id":"new"}\n')
    assert _json(capsys, "request")["receipt"] == {"request_id": "new"}
    assert _json(capsys, "request", rid)["receipt"] == raw
    hardware["gpu_freq_mhz"] = 1200
    flight.write_text(json.dumps(hardware) + "\n")
    flight.with_suffix(".jsonl.1").write_text(json.dumps(samples[0]))
    result = _json(capsys, "request", "0", "--request-log", str(requests), "--flight-log", str(flight))
    assert result["receipt"] == raw and result["flight"] == samples[:1]
    assert result["hardware"] == [dict(hardware, active=[dict(rid=rid)], active_count=2)]
    assert cli.main(["trace", "request", "new"]) == 0
    assert trace_dips.format_dips(trace_dips.analyze_dips({"request_id": "new"}, [])) in capsys.readouterr().out
