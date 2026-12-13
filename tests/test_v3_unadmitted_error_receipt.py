"""Causal CPU-only tests for unadmitted V3 error/cancel receipt attribution."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def _scoped_cpu_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert mx.default_device() == mx.cpu
        monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(tmp_path / "requests.jsonl"))
        with mx.stream(mx.cpu):
            yield
    finally:
        mx.set_default_device(prev)


def _setup_state(monkeypatch: pytest.MonkeyPatch, scheduler: Any = None):
    import mtplx.server.openai as srv
    from mtplx.server.flight_recorder import FlightRecorder
    from test_server_openai import _fake_state

    state = _fake_state()
    state.flight = FlightRecorder(None)
    state.v3_scheduler = SimpleNamespace(scheduler=scheduler) if scheduler is not None else None
    state.requests_cancelled = 0
    state.last_request_at = 0.0
    monkeypatch.setattr(
        srv, "_mlx_allocator_public_stats",
        lambda: {"active_memory_bytes": 92_137_971_704, "cache_memory_bytes": 0, "peak_memory_bytes": 96_427_527_606},
    )
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE, "snapshot", lambda *, trigger=True: {"power_source": "ac", "battery_pct": 79}
    )
    monkeypatch.setattr(srv, "_server_console_enabled", lambda _s: True)
    return srv, state


def _make_real_scheduler(*, max_lanes: int = 1, total_budget: int | None = None):
    from mtplx.batching.v3_scheduler import (
        V3ContinuousScheduler, V3DecodeStepResult, V3PrefillStepResult, V3SchedulerConfig,
    )

    cfg = V3SchedulerConfig(
        model_id="mtplx-test-model", profile_digest="test-prof",
        max_lanes=max_lanes, total_kv_budget_bytes=total_budget,
        kv_bytes_per_token=1024, fixed_slot_bytes=4096,
    )
    hooks = SimpleNamespace(
        prefill_chunk=lambda slot, *, token_budget, context: V3PrefillStepResult(
            tokens_consumed=min(slot.remaining_prefill_tokens, token_budget), done_prefill=True,
        ),
        decode_microbatch=lambda microbatch, *, contexts: [
            V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=1) for s in microbatch.slots
        ],
        postcommit=lambda slot, *, context: None,
    )
    return V3ContinuousScheduler(config=cfg, hooks=hooks)


def test_unadmitted_v3_507_refusal_blocks_peer_counters_cache_and_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real V3 pre-admission 507 (DiagC L65..L67 geometry) blocks peer counters, cache hits, and total mutation."""
    from mtplx.batching.v3_scheduler import V3RequestSpec
    from mtplx.engine.contracts import EnergySource

    sched = _make_real_scheduler(max_lanes=1, total_budget=64)
    srv, state = _setup_state(monkeypatch, scheduler=sched)
    state._session_native_stage_totals = {
        "prefill_native_steps": 2, "prefill_total_steps": 2,
        "draft_native_rounds": 130, "draft_total_rounds": 133,
        "verify_native_rounds": 130, "verify_total_rounds": 135,
    }
    before_native = dict(state._session_native_stage_totals)
    state._session_prefix_reuse_tracker = {
        "sess-pi": {"prev_context_tokens": 5138, "cum_prompt_tokens": 10000, "cum_cached_tokens": 7767, "cum_warm_cached_tokens": 5000, "cum_prev_context_tokens": 5000}
    }
    before_prefix = dict(state._session_prefix_reuse_tracker["sess-pi"])

    rid = "req-v3-unadmitted-507"
    slot = sched.submit(V3RequestSpec(request_id=rid, prompt_ids=(1, 2, 3), max_tokens=128))
    sched.step()
    assert slot.admitted_s is None and slot.slot_id == 0 and slot.error is not None

    health_seq = [
        {"prefill_coverage_basis": "custom_kernel_chunks", "sites": {"qwen4.draft": {"native": 1000}, "qwen4.verify": {"native": 1000}}},
        {"prefill_coverage_basis": "custom_kernel_chunks", "sites": {
            "qwen4.draft": {"native": 1130, "fallback": {"key_new": 1, "recording": 1, "verifying": 1}},
            "qwen4.verify": {"native": 1130, "fallback": {"key_new": 1, "recording": 2, "verifying": 2}},
        }},
    ]
    energy_seq = [(EnergySource.IOREPORT, 100.0), (EnergySource.IOREPORT, 282.144594)]
    monkeypatch.setattr(srv, "_native_engine_health", lambda *_a, **_k: health_seq.pop(0))
    monkeypatch.setattr(srv, "detect_energy_telemetry", lambda: energy_seq.pop(0))

    srv._capture_request_telemetry_baseline(state, rid)
    state.dashboard.prefill_outcomes.put(rid, {"session_cache_hit": True, "cached_tokens": 5000, "cache_source": "ram"})
    err = HTTPException(
        status_code=507,
        detail={
            "error": "v3_scheduler_admission_refused",
            "message": "v3 scheduler admission refused (live_memory_pressure)",
            "memory": {"refusal_reason": "live_memory_pressure"},
            "v3_admission_refusal": {"reason": "live_memory_pressure", "required_bytes": 773406720},
        },
    )
    err.__cause__ = slot.error
    srv._record_stream_error_metric(
        state, response_id=rid, session_id="sess-pi", prompt_tokens=5165,
        streamed_completion_tokens=0, stream_started_s=time.perf_counter() - 8.5, error=err,
        request_observability={"request_id": rid, "cached_tokens": 5000, "session_cache_hit": True},
    )

    row = state.last_metrics[-1]
    assert rid not in srv._ACTIVE_REQUEST_TELEMETRY_BASELINES
    assert state.dashboard.prefill_outcomes.get(rid) is None
    assert row["draft_native_rounds"] == 0 and row["draft_total_rounds"] == 0 and row["draft_native_pct"] is None
    assert row["verify_native_rounds"] == 0 and row["verify_total_rounds"] == 0 and row["verify_native_pct"] is None
    assert row["prefill_native_steps"] == 0 and row["prefill_total_steps"] == 0 and row["prefill_native_pct"] is None
    assert row["native_round_pct"] is None and row["decline_counters"] == {} and "energy_joules" not in row
    assert row["session_cache_hit"] is False and row["cached_tokens"] is None
    assert row["prefix_reuse_pct"] is None and row["prompt_cached_share_pct"] is None
    assert state._session_native_stage_totals == before_native
    assert state._session_prefix_reuse_tracker["sess-pi"] == before_prefix
    assert row["stream_error"] is True and row["memory_refusal"] is True
    assert row["error_kind"] == "memory_refusal" and row["error_status"] == 507
    assert row["refusal_reason"] == "live_memory_pressure" and "live_memory_pressure" in row["error_detail"]
    assert row["active_memory_bytes"] == 92_137_971_704

    # Also holds after finished-slot eviction (error payload / cause proves unadmitted V3).
    rid_evicted = "req-v3-evicted-507"
    health_seq.extend([
        {"sites": {"qwen4.draft": {"native": 10}, "qwen4.verify": {"native": 10}}},
        {"sites": {"qwen4.draft": {"native": 90}, "qwen4.verify": {"native": 90}}},
    ])
    energy_seq.extend([(EnergySource.IOREPORT, 10.0), (EnergySource.IOREPORT, 55.0)])
    srv._capture_request_telemetry_baseline(state, rid_evicted)
    srv._record_stream_error_metric(
        state, response_id=rid_evicted, session_id="sess-pi", prompt_tokens=4096,
        streamed_completion_tokens=0, stream_started_s=time.perf_counter() - 2.0,
        error=err, request_observability={"request_id": rid_evicted},
    )
    evicted_row = state.last_metrics[-1]
    assert rid_evicted not in srv._ACTIVE_REQUEST_TELEMETRY_BASELINES
    assert evicted_row["draft_total_rounds"] == 0 and evicted_row["verify_total_rounds"] == 0
    assert evicted_row["native_round_pct"] is None and evicted_row["decline_counters"] == {}
    assert "energy_joules" not in evicted_row and state._session_native_stage_totals == before_native


def test_unadmitted_v3_queued_cancel_blocks_peer_counters_and_cache_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real V3 queued cancellation before admission drops peer counters and stale cache outcomes."""
    from mtplx.batching.v3_scheduler import V3RequestSpec
    from mtplx.engine.contracts import EnergySource

    sched = _make_real_scheduler(max_lanes=1)
    srv, state = _setup_state(monkeypatch, scheduler=sched)
    peer = sched.submit(V3RequestSpec(request_id="req-peer", prompt_ids=(1, 2), max_tokens=16))
    sched.step()
    assert peer.admitted_s is not None and peer.slot_id > 0

    rid = "req-v3-queued-cancel"
    queued = sched.submit(V3RequestSpec(request_id=rid, prompt_ids=(3, 4, 5), max_tokens=16))
    sched.step()
    assert queued.admitted_s is None and queued.slot_id == 0 and sched.cancel(rid) is True

    health_seq = [
        {"sites": {"qwen4.draft": {"native": 20}, "qwen4.verify": {"native": 20}}},
        {"sites": {"qwen4.draft": {"native": 70, "fallback": {"recording": 2}}, "qwen4.verify": {"native": 70, "fallback": {"verifying": 2}}}},
    ]
    energy_seq = [(EnergySource.IOREPORT, 50.0), (EnergySource.IOREPORT, 90.0)]
    monkeypatch.setattr(srv, "_native_engine_health", lambda *_a, **_k: health_seq.pop(0))
    monkeypatch.setattr(srv, "detect_energy_telemetry", lambda: energy_seq.pop(0))

    state._session_native_stage_totals = {
        "prefill_native_steps": 1, "prefill_total_steps": 1,
        "draft_native_rounds": 10, "draft_total_rounds": 10,
        "verify_native_rounds": 10, "verify_total_rounds": 10,
    }
    before_native = dict(state._session_native_stage_totals)
    srv._capture_request_telemetry_baseline(state, rid)
    state.dashboard.prefill_outcomes.put(
        rid, {"session_cache_hit": True, "cached_tokens": 2000, "new_prefill_tokens": 48, "cache_source": "ram"}
    )
    srv._record_stream_cancellation_metric(
        state, response_id=rid, session_id="sess-q", prompt_tokens=2048,
        streamed_completion_tokens=0, stream_started_s=time.perf_counter() - 1.5,
        reason="client_disconnected", request_observability={"request_id": rid}, client_disconnected=True,
    )

    row = state.last_metrics[-1]
    assert rid not in srv._ACTIVE_REQUEST_TELEMETRY_BASELINES and state.dashboard.prefill_outcomes.get(rid) is None
    assert row["request_cancelled"] is True and row["draft_total_rounds"] == 0 and row["verify_total_rounds"] == 0
    assert row["draft_native_pct"] is None and row["verify_native_pct"] is None and row["native_round_pct"] is None
    assert row["decline_counters"] == {} and "energy_joules" not in row and state._session_native_stage_totals == before_native
    for key in ("session_cache_hit", "cached_tokens", "new_prefill_tokens", "cache_source", "cache_miss_reason", "ttft_s"):
        assert row[key] is None


def test_admitted_v3_and_serial_requests_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admitted V3 slots and genuine serial requests keep existing attribution behavior."""
    from mtplx.batching.v3_scheduler import V3RequestSpec
    from mtplx.engine.contracts import EnergySource

    sched = _make_real_scheduler(max_lanes=2)
    srv, state = _setup_state(monkeypatch, scheduler=sched)
    rid_v3 = "req-v3-admitted"
    admitted = sched.submit(V3RequestSpec(request_id=rid_v3, prompt_ids=(1, 2, 3), max_tokens=16))
    sched.step()
    assert admitted.admitted_s is not None and admitted.slot_id > 0
    admitted.metadata["qwen4_prefill"] = {"prefill_native_steps": 1, "prefill_total_steps": 1}

    health_seq = [
        {"sites": {"qwen4.draft": {"native": 10}, "qwen4.verify": {"native": 10}}},
        {"sites": {"qwen4.draft": {"native": 18, "fallback": {"q4_draft": 2}}, "qwen4.verify": {"native": 20}}},
        {"sites": {"qwen4.draft": {"native": 20}, "qwen4.verify": {"native": 20}}},
        {"sites": {"qwen4.draft": {"native": 40, "fallback": {"q4_draft": 5}}, "qwen4.verify": {"native": 44, "fallback": {"resting": 1}}}},
    ]
    energy_seq = [
        (EnergySource.IOREPORT, 10.0), (EnergySource.IOREPORT, 18.0),
        (EnergySource.IOREPORT, 100.0), (EnergySource.IOREPORT, 142.5),
    ]
    monkeypatch.setattr(srv, "_native_engine_health", lambda *_a, **_k: health_seq.pop(0))
    monkeypatch.setattr(srv, "detect_energy_telemetry", lambda: energy_seq.pop(0))

    srv._capture_request_telemetry_baseline(state, rid_v3)
    state.dashboard.prefill_outcomes.put(
        rid_v3, {"session_cache_hit": True, "cached_tokens": 120, "new_prefill_tokens": 8, "cache_source": "ram"}
    )
    srv._record_stream_cancellation_metric(
        state, response_id=rid_v3, session_id="sess-mixed", prompt_tokens=128,
        streamed_completion_tokens=0, stream_started_s=time.perf_counter() - 0.5,
        reason="client_disconnected", request_observability={"request_id": rid_v3}, client_disconnected=True,
    )
    row_v3 = state.last_metrics[-1]
    assert row_v3["session_cache_hit"] is True and row_v3["cached_tokens"] == 120
    assert row_v3["prefill_native_steps"] == 1 and row_v3["prefill_native_pct"] == 100.0
    assert row_v3["draft_native_rounds"] == 8 and row_v3["draft_total_rounds"] == 10 and row_v3["energy_joules"] == 8.0

    rid_serial = "req-serial-507"
    srv._capture_request_telemetry_baseline(state, rid_serial)
    serial_err = HTTPException(
        status_code=507,
        detail={"message": "insufficient memory: prefill pressure abort", "code": "insufficient_memory", "memory": {"refusal_reason": "system_memory_short_after_reclamation"}},
    )
    srv._record_stream_error_metric(
        state, response_id=rid_serial, session_id="sess-serial", prompt_tokens=1000,
        streamed_completion_tokens=0, stream_started_s=time.perf_counter() - 2.0,
        error=serial_err, request_observability={"request_id": rid_serial},
    )
    row_serial = state.last_metrics[-1]
    assert row_serial["draft_native_rounds"] == 20 and row_serial["draft_total_rounds"] == 25
    assert row_serial["verify_native_rounds"] == 24 and row_serial["verify_total_rounds"] == 25
    assert row_serial["decline_counters"] == {"q4_draft": 5, "resting": 1}
    assert row_serial["energy_joules"] == 42.5 and row_serial["refusal_reason"] == "system_memory_short_after_reclamation"
