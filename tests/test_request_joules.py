"""Request energy uses two device snapshots, including on partial streams."""

import json
import time

import pytest

from mtplx.engine.contracts import EnergySource
from mtplx.server import openai as srv
from test_request_observability_golden import BASE_HEADERS, _consume_sse, _stream_client
from test_server_openai import _fake_state


@pytest.mark.parametrize("stream", [True, False])
def test_request_interval_reaches_receipt_and_one_log_row(monkeypatch, tmp_path, stream):
    path = tmp_path / "requests.jsonl"
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(path))
    sampler = srv._IOReportEnergySampler()
    monkeypatch.setattr(srv, "_IOREPORT_ENERGY_SAMPLER", sampler)
    readings = [(100, 70, 20), (110, 76, 23)]

    def sample():
        total, sampler._cumulative_gpu_joules, sampler._cumulative_cpu_joules = readings.pop(0)
        return EnergySource.IOREPORT, total

    monkeypatch.setattr(srv, "detect_energy_telemetry", sample)
    client = _stream_client(monkeypatch, "OK")
    route = "/v1/chat/completions"
    body = {"model": "default", "messages": [{"role": "user", "content": "OK"}], "stream": stream}
    if stream:
        response = _consume_sse(client, route, {}, body)["final_frame"]
    else:
        response = client.post(route, headers=BASE_HEADERS, json=body).json()
    row = json.loads(path.read_text())
    assert row["completion_tokens"] == response["usage"]["completion_tokens"] == 2
    assert not readings
    for fields in (row, row["runtime_receipt"], response["mtplx_stats"]["runtime_receipt"]):
        assert fields["energy_scope"] == "device_interval"
        assert fields["energy_source"] == "ioreport"
        assert fields["energy_joules"] == 10 and fields["joules_per_token"] == 5
        assert fields["gpu_energy_joules"] == 6 and fields["gpu_joules_per_token"] == 3
        assert fields["cpu_energy_joules"] == 3 and fields["cpu_joules_per_token"] == 1.5
    if stream:
        assert row["first_visible_kind"] == "text"


@pytest.mark.parametrize("tokens, expected", [(4, 2.0), (0, None)])
def test_cancel_only_counts_streamed_tokens(monkeypatch, tokens, expected):
    state = _fake_state()
    readings = iter((100.0, 108.0))
    monkeypatch.setattr(srv, "detect_energy_telemetry", lambda: (EnergySource.IOREPORT, next(readings)))
    rid = f"partial-energy-{tokens}"
    srv._capture_request_telemetry_baseline(state, rid)
    srv._record_stream_cancellation_metric(
        state, response_id=rid, session_id=None, prompt_tokens=50,
        streamed_completion_tokens=tokens, stream_started_s=time.perf_counter(),
        reason="client_disconnected", request_observability={}, client_disconnected=True,
        mlx_finalize_scope="cohort_owner_after_decode",
    )
    row = state.last_metrics[-1]
    assert row["energy_joules"] == 8 and row["joules_per_token"] == expected
    assert row.get("gpu_joules_per_token") is None and row.get("cpu_joules_per_token") is None
    assert srv._pop_request_telemetry_baseline(rid) is None


@pytest.mark.parametrize("end", [None, 100.0, 90.0, float("nan"), float("inf")])
def test_missing_interval_cannot_borrow_health_counter(monkeypatch, end):
    readings = iter((100.0, end, 150.0))
    monkeypatch.setattr(srv, "detect_energy_telemetry", lambda: (EnergySource.IOREPORT, next(readings)))
    stats = srv._request_energy_delta(srv._request_energy_sample())
    fields = srv._request_runtime_receipt_fields(
        stats=stats, prompt_tokens=10, cached_tokens=0, new_prefill_tokens=10,
    )
    assert fields["energy_joules"] is fields["runtime_receipt"]["energy_joules"] is None
    assert fields.get("joules_per_token") is None
    assert srv.build_runtime_receipt().energy_joules == 150


def test_frozen_cpu_channel_does_not_promote_gpu_energy_to_package(monkeypatch):
    start = dict(energy_source="ioreport", energy_basis="energy_model",
                 cpu_energy_joules=0, gpu_energy_joules=15, energy_joules=15)
    monkeypatch.setattr(srv, "_request_energy_sample",
                        lambda: dict(start, gpu_energy_joules=25, energy_joules=25))
    row = dict(srv._request_energy_delta(start), completion_tokens=20)
    srv._stamp_request_energy(row)
    assert row["energy_basis"] == "gpu_only"
    assert row["gpu_joules_per_token"] == .5
    assert row.get("joules_per_token") is None and row.get("energy_joules") is None
