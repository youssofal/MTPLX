"""The bounded wait a retryable admission refusal runs before it refuses.

The live failure (M4 Pro 48 GB, several agents in parallel, 2026-12-29): a
253k-token turn met ``system_memory_short_after_reclamation`` with
``retry_can_succeed: true`` — the Mac's free memory was 0.9 GiB short and
the engine's own queued SSD writes were still draining — and the request
was refused 86 ms after it landed. The client retried at once, met the same
short reading, and the storm repeated. The engine now waits for the memory
it lacked (bounded, ``MTPLX_ADMISSION_WAIT_S``, default 20 s) and re-prices
once before it refuses. The group scheduler's refusal tells the same story
honestly: a live-pressure refusal names what holds the memory (work in
flight, or the Mac's free memory), never the budget room it contradicts.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import mtplx.server.openai as srv
from test_w2_concurrency_scheduler import DeterministicV3Hooks

GIB = 1024**3


def _refused_receipt(**overrides):
    receipt = {
        "refused": True,
        "refusal_reason": "system_memory_short_after_reclamation",
        "retry_can_succeed": True,
        "retry_when": "after_other_apps_free_memory",
        "limit_bytes": 40 * GIB,
        "growth_bytes_after": GIB,
        "projected_bytes_after": 41 * GIB,
        "system_shortfall_bytes_after": GIB // 2,
        "system_available_bytes_after": 5 * GIB,
        "prompt_tokens": 253_533,
        "miss_tokens": 811,
    }
    receipt.update(overrides)
    return receipt


# --- the deadline knob ---


@pytest.mark.parametrize(
    ("env", "expected"),
    [(None, 20.0), ("5", 5.0), ("0", 0.0), ("", 20.0), ("nonsense", 20.0), ("2.5", 2.5)],
)
def test_admission_wait_deadline_reads_the_env(monkeypatch, env, expected):
    if env is None:
        monkeypatch.delenv("MTPLX_ADMISSION_WAIT_S", raising=False)
    else:
        monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", env)
    assert srv._admission_wait_deadline_s() == expected


# --- the wait itself ---


def test_a_refusal_that_cannot_succeed_never_waits(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "20")
    calls = []
    receipt = _refused_receipt(retry_can_succeed=False)
    out = srv._admission_wait_and_reprice(None, receipt, reprice=lambda: calls.append(1))
    assert out is receipt and calls == []


def test_a_zero_deadline_refuses_at_once(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "0")
    calls = []
    receipt = _refused_receipt()
    out = srv._admission_wait_and_reprice(None, receipt, reprice=lambda: calls.append(1))
    assert out is receipt and calls == []


def test_memory_back_reprices_once_and_the_request_proceeds(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "20")
    monkeypatch.setattr(srv, "_admission_memory_back", lambda state, receipt: True)
    fresh = {"refused": False, "prefill_chunk_tokens": 2048}
    calls = []
    observability = {}

    def reprice():
        calls.append(1)
        return fresh

    out = srv._admission_wait_and_reprice(
        None, _refused_receipt(), reprice=reprice, observability=observability
    )
    assert out is fresh and calls == [1]
    assert fresh["admission_wait"]["cleared"] is True
    assert observability["prefill_admission_wait"]["cleared"] is True


def test_a_reprice_that_finds_the_prompt_fits_returns_none(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "20")
    monkeypatch.setattr(srv, "_admission_memory_back", lambda state, receipt: True)
    out = srv._admission_wait_and_reprice(None, _refused_receipt(), reprice=lambda: None)
    assert out is None


def test_a_reprice_that_still_refuses_returns_the_fresh_receipt(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "20")
    monkeypatch.setattr(srv, "_admission_memory_back", lambda state, receipt: True)
    receipt = _refused_receipt()
    fresh = _refused_receipt()
    out = srv._admission_wait_and_reprice(None, receipt, reprice=lambda: fresh)
    # The fresh refusal carries the current numbers and the wait's story.
    assert out is fresh
    assert fresh["admission_wait"]["cleared"] is True
    assert "admission_wait" not in receipt


def test_a_wait_that_runs_out_returns_the_fresh_receipt(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "0.1")
    monkeypatch.setattr(srv, "_ADMISSION_WAIT_POLL_S", 0.02)
    monkeypatch.setattr(srv, "_admission_memory_back", lambda state, receipt: False)
    receipt = _refused_receipt()
    fresh = _refused_receipt()
    started = srv.time.monotonic()
    out = srv._admission_wait_and_reprice(None, receipt, reprice=lambda: fresh)
    assert out is fresh
    waited = fresh["admission_wait"]
    assert waited["cleared"] is False and waited["aborted"] is False
    assert waited["polls"] >= 2
    assert srv.time.monotonic() - started >= 0.1


def test_an_abort_ends_the_wait_without_spending_a_reprice(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "20")
    monkeypatch.setattr(srv, "_admission_memory_back", lambda state, receipt: False)
    calls = []
    receipt = _refused_receipt()
    out = srv._admission_wait_and_reprice(
        None, receipt, reprice=lambda: calls.append(1), abort_check=lambda: True
    )
    assert out is receipt and calls == []
    assert "admission_wait" not in receipt  # the client is gone; nothing attached


def test_critical_pressure_ends_the_wait_without_a_reprice(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "20")
    monkeypatch.setattr(srv, "_admission_memory_back", lambda state, receipt: False)
    monkeypatch.setattr(srv, "_pressure_abort_requested", lambda state: True)
    calls = []
    receipt = _refused_receipt()
    out = srv._admission_wait_and_reprice(None, receipt, reprice=lambda: calls.append(1))
    assert out is receipt and calls == []


def test_a_broken_reading_never_costs_the_request(monkeypatch):
    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "0.05")

    def boom(state, receipt):
        raise RuntimeError("unreadable")

    monkeypatch.setattr(srv, "_admission_memory_back", boom)
    calls = []
    receipt = _refused_receipt()
    out = srv._admission_wait_and_reprice(
        None, receipt, reprice=lambda: calls.append(1) or None
    )
    # The exception ends the wait; the re-price still runs and lets it through.
    assert out is None and calls == [1]


# --- the fresh-reading gate ---


def test_memory_back_needs_no_line_for_an_unpriced_request():
    assert srv._admission_memory_back(None, {"limit_bytes": 0}) is True


def test_memory_back_refuses_to_claim_an_unreadable_mac(monkeypatch):
    monkeypatch.setattr(srv, "_mlx_memory_stats_live", lambda: {"active_memory_bytes": 0})
    monkeypatch.setattr(srv, "_allocator_reading_failure", lambda stats: "reading failed")
    assert srv._admission_memory_back(None, _refused_receipt()) is False


def test_memory_back_reads_the_fresh_numbers(monkeypatch):
    receipt = _refused_receipt()  # limit 40 GiB, growth 1 GiB
    monkeypatch.setattr(srv, "_allocator_reading_failure", lambda stats: None)
    monkeypatch.setattr(
        srv,
        "_footprint_floor",
        lambda state, *, limit, allocator_bytes: (allocator_bytes, {}),
    )
    monkeypatch.setattr(srv, "_stream_reserved_bytes", lambda state: 0)
    # The engine line: active + cache - cache + growth = active + growth.
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {"active_memory_bytes": 30 * GIB, "cache_memory_bytes": 5 * GIB},
    )
    # The Mac's line: an unreadable Mac reports no shortfall (the real rule).
    monkeypatch.setattr(srv, "_read_system_memory", lambda: None)
    assert srv._admission_memory_back(None, receipt) is True

    # Over the engine line: 39.5 + 1 > 40.
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {"active_memory_bytes": int(39.5 * GIB), "cache_memory_bytes": 5 * GIB},
    )
    assert srv._admission_memory_back(None, receipt) is False

    # Under the engine line again, but the Mac's line is short.
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {"active_memory_bytes": 30 * GIB, "cache_memory_bytes": 5 * GIB},
    )
    monkeypatch.setattr(srv, "_read_system_memory", lambda: SimpleNamespace(available_bytes=0))
    monkeypatch.setattr(
        srv,
        "_system_admission_shortfall_bytes",
        lambda reading, *, growth_bytes, floor: max(0, growth_bytes - 1),
    )
    assert srv._admission_memory_back(None, receipt) is False


# --- the refusal's message says when it waited (D1) ---


def _plain_state():
    return SimpleNamespace(
        metal_memory_caps={"memory_limit_bytes": 40 * GIB},
        memory_plan=SimpleNamespace(kv_bytes_per_token=32 << 10),
        dashboard=SimpleNamespace(),
        allow_swap=False,
    )


def test_the_refusal_says_when_it_waited_and_memory_stayed_short():
    receipt = _refused_receipt(
        admission_wait={"waited_s": 12.3, "polls": 25, "cleared": False, "aborted": False}
    )
    exc = srv._prefill_admission_refusal(_plain_state(), receipt)
    assert (
        "The engine waited 12.3 s for the missing memory; it is still short."
        in exc.detail["message"]
    )
    assert exc.detail["memory"]["admission_wait"]["waited_s"] == 12.3


def test_the_refusal_says_when_it_waited_and_memory_came_back():
    receipt = _refused_receipt(
        admission_wait={"waited_s": 3.0, "polls": 7, "cleared": True, "aborted": False}
    )
    exc = srv._prefill_admission_refusal(_plain_state(), receipt)
    assert (
        "it came back, but the full admission still refuses this prompt."
        in exc.detail["message"]
    )


def test_an_aborted_wait_leaves_no_note():
    receipt = _refused_receipt(
        admission_wait={"waited_s": 5.0, "polls": 10, "cleared": False, "aborted": True}
    )
    exc = srv._prefill_admission_refusal(_plain_state(), receipt)
    assert "The engine waited" not in exc.detail["message"]


def test_the_projected_over_limit_refusal_also_says_when_it_waited(monkeypatch):
    monkeypatch.setattr(srv, "_prompt_tokens_that_fit", lambda state, pt, short: 1000)
    receipt = _refused_receipt(
        refusal_reason="projected_over_limit_after_reclamation",
        admission_wait={"waited_s": 20.0, "polls": 40, "cleared": False, "aborted": False},
    )
    exc = srv._prefill_admission_refusal(_plain_state(), receipt)
    assert "The engine waited 20.0 s" in exc.detail["message"]
    assert exc.detail["memory"]["admission_wait"]["polls"] == 40


# --- the group scheduler's refusal tells the truth (D2) ---


def _group_refusal(reason, detail):
    from mtplx.batching.v3_scheduler import V3AdmissionRefusalError

    return V3AdmissionRefusalError(reason, detail)


def test_a_busy_pressure_refusal_names_the_work_in_flight():
    refusal = _group_refusal(
        "live_memory_pressure",
        {
            "required_bytes": 6 * GIB,
            "remaining_budget_bytes": 12 * GIB,
            "machine_busy": True,
            "pressure_wait_s": 1.08,
            "pressure_wait_attempts": 9,
        },
    )
    exc = srv._group_admission_refusal(_plain_state(), refusal, 210_896)
    assert exc.status_code == 507
    message = exc.detail["message"]
    assert "work in flight holds the memory right now" in message
    # The budget room is not presented as the reason it contradicts.
    assert "and there is room for" not in message
    assert "needs 6.0 GiB beside the model" in message
    memory = exc.detail["memory"]
    assert memory["retry_when"] == "after_in_flight_requests_finish"
    assert memory["machine_busy"] is True
    assert memory["pressure_wait_s"] == 1.08
    assert memory["pressure_wait_attempts"] == 9


def test_an_empty_machine_pressure_refusal_names_the_mac():
    refusal = _group_refusal(
        "live_memory_pressure",
        {"required_bytes": 6 * GIB, "remaining_budget_bytes": 12 * GIB, "machine_busy": False},
    )
    exc = srv._group_admission_refusal(_plain_state(), refusal, 210_896)
    message = exc.detail["message"]
    assert "the Mac's free memory is short right now" in message
    memory = exc.detail["memory"]
    assert memory["retry_when"] == "after_other_apps_free_memory"
    assert memory["machine_busy"] is False
    assert "pressure_wait_s" not in memory


def test_a_budget_refusal_keeps_its_old_story():
    refusal = _group_refusal(
        "exceeds_total_budget",
        {"required_bytes": 9 * GIB, "remaining_budget_bytes": 8 * GIB},
    )
    exc = srv._group_admission_refusal(_plain_state(), refusal, 212_345)
    assert (
        "needs 9.0 GiB beside the model, and there is room for 8.0 GiB."
        in exc.detail["message"]
    )
    memory = exc.detail["memory"]
    assert memory["retry_when"] == "never_at_this_limit"
    assert memory["retry_can_succeed"] is False


# --- the scheduler side ---


def test_an_empty_machine_pressure_refusal_records_an_empty_machine():
    from mtplx.batching.admission import Qwen4BatchCapacity
    from mtplx.batching.v3_scheduler import (
        RequestPhase,
        V3ContinuousScheduler,
        V3RequestSpec,
        V3SchedulerConfig,
    )

    cfg = V3SchedulerConfig(
        max_lanes=2,
        total_kv_budget_bytes=100_000,
        kv_bytes_per_token=1,
        enable_cow_prefix=False,
        enable_prefix_coalescing=False,
        pressure_handoff_timeout_s=0.0,
    )
    sched = V3ContinuousScheduler(
        config=cfg, hooks=DeterministicV3Hooks(tokens_per_decode_step=4)
    )
    sched.qwen4_capacity = Qwen4BatchCapacity(
        1, 0, 100_000, 65_536, lambda _peak, _slot: False
    )
    slot = sched.submit(V3RequestSpec(request_id="r", prompt_ids=[1] * 100, max_tokens=8))
    assert sched.step() and slot.phase == RequestPhase.FAILED
    assert slot.refusal.reason == "live_memory_pressure"
    assert slot.error.detail["machine_busy"] is False


def test_the_admission_wait_env_sets_the_pressure_window(monkeypatch):
    from mtplx.batching.v3_scheduler import V3ServerSchedulerAdapter

    profile = {
        "model_type": "qwen4_exp",
        "hidden_size": 2560,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "num_nextn_predict_layers": 1,
        "fused_qsa_sparse_flash": True,
    }

    def build():
        return V3ServerSchedulerAdapter.from_memory_plan(
            ram_gb=48,
            model_profile=profile,
            context_len=32_768,
            hooks=SimpleNamespace(),
        )

    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "7.5")
    adapter = build()
    try:
        assert adapter.config.pressure_handoff_timeout_s == 7.5
    finally:
        adapter.shutdown()

    monkeypatch.setenv("MTPLX_ADMISSION_WAIT_S", "0")
    adapter = build()
    try:
        assert adapter.config.pressure_handoff_timeout_s == 0.0
    finally:
        adapter.shutdown()

    monkeypatch.delenv("MTPLX_ADMISSION_WAIT_S", raising=False)
    adapter = build()
    try:
        assert adapter.config.pressure_handoff_timeout_s == 1.0
    finally:
        adapter.shutdown()