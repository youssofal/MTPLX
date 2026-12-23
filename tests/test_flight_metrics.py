import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from mtplx import os_memory, system_memory
from mtplx.server import flight_recorder as flight


def test_cached_hardware_on_writer_only(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    monkeypatch.setattr(os_memory, "phys_footprint_bytes", lambda: 123)
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: None)
    monkeypatch.setattr(flight.thermal_pressure, "current_level", lambda: "moderate")
    metrics = {
        "gpu_freq_mhz": 1310, "gpu_active_residency_pct": 96.25,
        "gpu_power_w": 17.81, "package_w": 26.5, "gpu_cltm_clamped_pct": 0,
        "gpu_temp_avg_c": 69.5, "soc_hotspot_temp_c": 76.1,
        "fan_rpm": 4100, "telemetry_age_s": 0.35,
    }
    sampled = threading.Event()
    calls = []

    def snapshot():
        calls.append(threading.current_thread())
        sampled.set()
        return {**metrics, "session_id": "private", "phys_footprint_bytes": 999}

    class State:
        pass

    state = State()
    path = tmp_path / "flight.jsonl"
    rec = flight.resolve_flight_recorder(SimpleNamespace(flight_recorder=str(path)), state=state)
    state.overdrive = SimpleNamespace(flight_telemetry_snapshot=snapshot)
    try:
        rec.begin("r", session_id=None, model=None, prompt_tokens=3, stream=True)
        assert sampled.wait(2)
    finally:
        rec.close()
    assert calls == [rec._writer]
    mem = next(row for row in map(json.loads, path.read_text().splitlines()) if row["ev"] == "mem")
    assert metrics.items() <= mem.items()
    assert mem["thermal"] == "moderate" and mem["phys_footprint_bytes"] == 123
    assert "session_id" not in mem
    state.overdrive = None
    assert metrics.keys().isdisjoint(flight._sample_memory(state))


def test_live_counter_alignment_and_invalid_samples(monkeypatch):
    sampler = Mock(return_value={
        "gpu_freq_mhz": float("nan"), "fan_rpm": True, "gpu_power_w": float("inf"),
        "package_w": "private", "telemetry_age_s": None, "mlx_active_bytes": 4,
    })
    off = flight.FlightRecorder(None, memory_sampler=sampler)
    off.begin("r", session_id=None, model=None, prompt_tokens=10, stream=True)
    assert off._writer is None and off._memory_sampler is None
    assert off._sample_memory_if_due() is None and off.live_depth_sink("r") is None
    sampler.assert_not_called()

    events = []
    rec = flight.FlightRecorder("unused", memory_sampler=sampler)
    monkeypatch.setattr(rec, "_emit", events.append)
    rec.begin("r", session_id=None, model=None, prompt_tokens=10, stream=True)
    counters = {
        "lookup_rounds": 2, "lookup_accepted_tokens": 5, "native_program_launches": 35,
        "native_command_buffers": 11, "draft_native_rounds": 4, "verify_native_rounds": 6,
        "engine_sample_ts": 1730000000.125,
    }
    rec.live_depth_sink("r")({
        **counters, "generated_tokens": 12, "verify_calls": 6, "draft_time_s": 0.1,
        "verify_time_s": 0.2, "accepted_by_depth": [2], "drafted_by_depth": [4],
        "accept_time_s": float("nan"), "session_id": "private", "commit_time_s": "private",
    })
    rec.on_tokens("r", 15, time.perf_counter() + 2)
    first, streamed = [e for e in events if e["ev"] == "s"]
    assert (first["gen"], streamed["gen"]) == (12, 15)
    for sample in (first, streamed):
        assert counters.items() <= sample.items()
        assert sample["counter_gen"] == 12 and sample["vc"] == 6
        assert (sample["dt"], sample["vt"], sample["acc"], sample["drf"]) == (0.1, 0.2, [2], [4])
        assert "at" not in sample and "ct" not in sample and "session_id" not in sample
    mem = rec._sample_memory_if_due()
    assert mem["mlx_active_bytes"] == 4
    assert (sampler.return_value.keys() - {"mlx_active_bytes"}).isdisjoint(mem)
    assert rec._sample_memory_if_due() is None
    sampler.assert_called_once_with()


def test_recorder_preserves_metrics_across_rotation_without_private_receipt(tmp_path, monkeypatch):
    from mtplx.server import flight_recorder
    from mtplx.server.flight_history import load_events, load_history

    path = tmp_path / "flight-8000.jsonl"
    monkeypatch.setattr(flight_recorder, "_FLIGHT_LOG_MAX_BYTES", 1)
    monkeypatch.setattr(flight_recorder, "_FLIGHT_LOG_KEEP_GENERATIONS", 1)
    for rid in ("chatcmpl-first", "chatcmpl-second", "chatcmpl-last"):
        rec = flight_recorder.FlightRecorder(str(path), text_mode="off")
        rec.begin(rid, session_id=None, model="nano", prompt_tokens=22, stream=True)
        rec.end(rid, {"request_id": rid, "completion_tokens": 24, "request_last_user_preview": "private-example",
                      "energy_source": "ioreport", "energy_joules": 6.0, "joules_per_token": 0.25})
        rec.close()
        assert not any(rec.snapshot()["write_errors"].values())
    assert "chatcmpl-first" not in path.read_text()
    assert "private-example" not in path.read_text()
    rows = load_history(str(path), request="chatcmpl-first")
    assert len(rows) == 1 and rows[0]["joules_per_token"] == 0.25
    events = load_events(str(path), "chatcmpl-first")
    assert [e["ev"] for e in events] == ["begin", "end"]
    assert "private-example" not in repr((rows, events, rec.snapshot()))


def test_device_watts_use_independent_aligned_samples_and_reject_idle_gaps():
    rec = flight.FlightRecorder(None)
    def sample(ts, package, gpu, cpu):
        m = dict(ts=ts, energy_basis="clpc_package", gpu_total_j=gpu, cpu_total_j=cpu,
                 package_total_j=package, package_w=99, gpu_power_w=99)
        rec._add_interval_power(m)
        return m

    assert "package_w" not in sample(1, 200, 100, 50)
    m = sample(2.5, 260, 145, 56)
    assert (m["package_w"], m["gpu_power_w"], m["cpu_power_w"]) == (40, 30, 4)
    assert "package_w" not in sample(3.5, 270, 155, 56)
    assert "package_w" not in sample(12, 900, 455, 180)


def test_each_second_says_how_much_of_the_cpu_power_is_our_own():
    from mtplx.server.chip_energy import own_cpu_joules

    rec = flight.FlightRecorder(None)
    first, second, no_reading = (
        dict(ts=ts, energy_basis="clpc_package", cpu_total_j=cpu, **own)
        for ts, cpu, own in ((1, 50, {"own_cpu_total_j": 7.0}), (2, 59, {"own_cpu_total_j": 7.5}), (3, 62, {}))
    )
    for sample in (first, second, no_reading):
        rec._add_interval_power(sample)
    assert (second["cpu_power_w"], second["own_cpu_w"]) == (9, 0.5)
    assert no_reading["cpu_power_w"] == 3 and "own_cpu_w" not in no_reading
    if sys.platform == "darwin":
        before = own_cpu_joules()
        sum(range(3_000_000))
        # A virtual Mac may count no energy at all.
        assert 0 <= before <= own_cpu_joules() < before + 100
