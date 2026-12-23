# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for W1-C concurrency, prefix cache, telemetry, and 1M offsets.

Strictly avoids loading models, touching Metal/GPU, calling live thermalforge,
or using sleep/while polling loops.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
import contextvars
import os
from pathlib import Path
import queue as queue_mod
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx.batching.mtp_group_planner import MtpGroupPlanner
from mtplx.batching.v3_scheduler import (
    DEFAULT_SHORT_PREFILL_FAST_TRACK_TOKENS,
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    V3ServerSchedulerAdapter,
)
from mtplx.engine.contracts import ComputeMode, StopReason
from mtplx.kernels import qwen4_qsa_m4_fused_kv_gather as fused_kv_gather
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.server import openai as openai_mod


class _DummyStepHooks:
    """Pure-CPU deterministic stepwise V3 scheduler hooks."""

    def __init__(self) -> None:
        self.prefill_budgets: list[tuple[str, int]] = []
        self.decode_batches: list[tuple[str, ...]] = []
        self.postcommits: list[str] = []

    def prefill_chunk(self, slot: Any, *, token_budget: int, context: Any) -> V3PrefillStepResult:
        del context
        self.prefill_budgets.append((slot.request_id, int(token_budget)))
        done = (int(slot.prompt_tokens_done) + int(token_budget)) >= int(slot.prompt_len)
        return V3PrefillStepResult(
            tokens_consumed=int(token_budget),
            done_prefill=done,
            first_token_emitted=done,
            finished=False,
        )

    def decode_microbatch(self, microbatch: Any, *, contexts: Any) -> list[V3DecodeStepResult]:
        del contexts
        self.decode_batches.append(tuple(s.request_id for s in microbatch.slots))
        out: list[V3DecodeStepResult] = []
        for s in microbatch.slots:
            next_gen = int(s.tokens_generated) + 1
            done = next_gen >= int(s.max_tokens)
            out.append(
                V3DecodeStepResult(
                    slot_id=int(s.slot_id),
                    generated_tokens=1,
                    finished=done,
                    stop_reason=StopReason.MAX_TOKENS if done else StopReason.NONE,
                    emitted_token_ids=(100 + next_gen,),
                )
            )
        return out

    def postcommit(self, slot: Any, *, context: Any) -> None:
        del context
        self.postcommits.append(slot.request_id)


# ---------------------------------------------------------------------------
# 1(a). Lost-wakeup deadlock fix in V3ServerSchedulerAdapter._owner_pump (F1)
# ---------------------------------------------------------------------------


def test_owner_pump_no_lost_wakeup_when_submit_races_false_step() -> None:
    """Submitting a request right after step() returns False must never hang."""
    model_sched = ModelWorkScheduler(name="test-f1-owner")
    hooks = _DummyStepHooks()
    adapter = V3ServerSchedulerAdapter(
        config=V3SchedulerConfig(
            max_lanes=4,
            enable_cow_prefix=False,
            enable_prefix_coalescing=False,
        ),
        hooks=hooks,
        model_scheduler=model_sched,
    )
    entered_false = threading.Event()
    release_false = threading.Event()
    orig_step = adapter.scheduler.step
    injected = {"done": False}

    def _racy_step() -> bool:
        res = orig_step()
        if not res and not injected["done"]:
            injected["done"] = True
            entered_false.set()
            # Hold owner thread between step() returning False and re-acquiring _pump_lock.
            assert release_false.wait(timeout=3.0)
        return res

    adapter.scheduler.step = _racy_step  # type: ignore[method-assign]
    try:
        # Kick an empty pump run so step() deterministically returns False.
        adapter._maybe_schedule_owner_pump()
        assert entered_false.wait(timeout=3.0)

        # Peer thread submits while _pump_scheduled == True and step() already returned False.
        fut_late = adapter.submit_request(
            V3RequestSpec(request_id="late-racy", prompt_ids=(1, 2, 3, 4), max_tokens=2)
        )
        release_false.set()

        terminal = fut_late.result(timeout=3.0)
        assert terminal.request_id == "late-racy"
        assert terminal.tokens_generated == 2
        assert terminal.stop_reason == StopReason.MAX_TOKENS

        # Drain and confirm _pump_scheduled returns cleanly to False.
        model_sched.submit_foreground(lambda: None).result(timeout=2.0)
        with adapter._pump_lock:
            assert adapter._pump_scheduled is False
            assert adapter._pump_wakeup_pending is False
    finally:
        adapter.shutdown(timeout_s=2.0)
        model_sched.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 1(b) & 1(c). Solo lock-in (F2) & serial-lane starvation (F3) + inline pump (F10)
# ---------------------------------------------------------------------------


def test_qwen4_cohort_wait_default_matches_8ms_docstring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTPLX_QWEN4_COHORT_WAIT_MS", raising=False)
    assert openai_mod._qwen4_cohort_wait_seconds() == pytest.approx(0.008)


def test_concurrency_gate_routes_late_peer_into_v3_while_solo_or_vision_active() -> None:
    gate = openai_mod._Qwen4ConcurrencyGate()
    adapter = SimpleNamespace(
        max_lanes=4,
        scheduler=SimpleNamespace(has_pending_work=lambda: False),
    )
    state = SimpleNamespace(_http_active_generation_requests=0)

    # Vision / grammar / logprobs take the serial lane and mark active_solo.
    assert gate.enter_if_concurrent(state, adapter, {"vision_splice": object()}) is False
    assert gate.enter_if_concurrent(state, adapter, {"constraint_spec": object()}) is False
    assert gate.enter_if_concurrent(state, adapter, {"first_token_logprobs_top_k": 5}) is False

    gate.enter_solo()
    try:
        # Late text peer arriving after solo lock-in immediately enters V3 without waiting.
        started = time.perf_counter()
        assert gate.enter_if_concurrent(state, adapter, {}) is True
        elapsed = time.perf_counter() - started
        assert elapsed < 0.05
        assert gate.active_v3 == 1
        gate.leave_v3()
    finally:
        gate.leave_solo()
    assert gate.active_solo == 0


def test_cooperative_serial_yield_interleaves_v3_and_isolates_context() -> None:
    """A long serial turn (solo or vision/grammar/logprobs) advances V3 peers between rounds."""
    model_sched = ModelWorkScheduler(name="test-f2-f3-owner")
    hooks = _DummyStepHooks()
    adapter = V3ServerSchedulerAdapter(
        config=V3SchedulerConfig(
            max_lanes=4,
            prefill_chunk_tokens=4,
            enable_cow_prefix=False,
            enable_prefix_coalescing=False,
        ),
        hooks=hooks,
        model_scheduler=model_sched,
    )
    gate = openai_mod._Qwen4ConcurrencyGate()
    hooks.qwen4_concurrency_gate = gate  # type: ignore[attr-defined]
    state = SimpleNamespace(
        v3_scheduler=adapter,
        model_scheduler=model_sched,
        runtime=None,
    )

    sample_var: contextvars.ContextVar[str] = contextvars.ContextVar("serial_var", default="unset")
    serial_started = threading.Event()
    peer_submitted = threading.Event()
    timeline: list[str] = []

    orig_decode = hooks.decode_microbatch

    def _recording_decode(mb: Any, *, contexts: Any) -> list[V3DecodeStepResult]:
        # Verify serial ContextVar did not leak into the V3 step.
        assert sample_var.get() == "unset"
        sample_var.set("v3-mutated")
        timeline.append("v3_decode")
        return orig_decode(mb, contexts=contexts)

    hooks.decode_microbatch = _recording_decode  # type: ignore[method-assign]

    def _serial_vision_turn() -> str:
        tok = sample_var.set("serial-owner")
        try:
            serial_started.set()
            assert peer_submitted.wait(timeout=3.0)
            for round_idx in range(6):
                timeline.append(f"serial_{round_idx}")
                openai_mod._maybe_yield_serial_to_v3_step(state)
                assert sample_var.get() == "serial-owner"
            return "serial-done"
        finally:
            sample_var.reset(tok)

    try:
        fut_serial = model_sched.submit_foreground(_serial_vision_turn, batch_key="vision.serial")
        assert serial_started.wait(timeout=3.0)

        # Submit peer B while serial turn already owns the single model_scheduler thread.
        fut_peer = adapter.submit_request(
            V3RequestSpec(request_id="late-peer", prompt_ids=(10, 20, 30, 40), max_tokens=2)
        )
        peer_submitted.set()

        # Both peer and serial finish cleanly without peer waiting until serial exits.
        peer_slot = fut_peer.result(timeout=3.0)
        assert fut_serial.result(timeout=3.0) == "serial-done"
        assert peer_slot.tokens_generated == 2
        assert gate.serial_yield_steps >= 3
        first_v3_idx = timeline.index("v3_decode")
        assert first_v3_idx < timeline.index("serial_5")
    finally:
        adapter.shutdown(timeout_s=2.0)
        model_sched.shutdown(wait=True)


def test_cooperative_serial_yield_isolates_peer_exception() -> None:
    class _BrokenAdapter:
        scheduler = SimpleNamespace(
            has_pending_work=lambda: True,
            hooks=object(),
        )

        def pump_step(self, **_kw) -> bool:
            raise RuntimeError("boom")

    state = SimpleNamespace(v3_scheduler=_BrokenAdapter(), model_scheduler=None, runtime=None)
    assert openai_mod._maybe_yield_serial_to_v3_step(state) == 0


def test_inline_owner_loop_does_not_wedge_on_transient_false_step() -> None:
    """F10: When pump_step returns False once before resolving fut, inline caller keeps pumping."""
    done_fut: Future[Any] = Future()
    calls = {"n": 0}

    class _FakeAdapter:
        model_scheduler = None
        config = SimpleNamespace(min_coalesce_prefix_tokens=64)
        scheduler = SimpleNamespace(
            has_pending_work=lambda: not done_fut.done(),
            get_slot=lambda _rid: None,
        )

        def submit_request(self, spec: Any) -> Future[Any]:
            return done_fut

        def cancel_request(self, _rid: str) -> bool:
            return True

        def pump_step(self) -> bool:
            calls["n"] += 1
            if calls["n"] == 1:
                return False
            done_fut.set_result(
                SimpleNamespace(
                    slot_id=1,
                    phase=None,
                    stop_reason=StopReason.MAX_TOKENS,
                    metadata={"generated": {"text": "ok", "tokens": [7], "stats": {}}},
                    prefix_matched_tokens=0,
                    prefix_restored_tokens=0,
                    decode_rounds_run=1,
                    prefill_chunks_run=1,
                )
            )
            return True

    state = SimpleNamespace(
        v3_scheduler=_FakeAdapter(),
        args=SimpleNamespace(
            generation_mode="mtp",
            depth=2,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            max_response_tokens=16,
            seed=42,
        ),
        runtime=SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids: "ok")),
        context_window=4096,
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="digest",
        lock=threading.Lock(),
    )
    out = openai_mod._run_v3_scheduler_generation_dispatched(
        state,
        [1, 2, 3],
        response_id="req-f10",
        kwargs={"max_tokens": 2, "temperature": 1.0, "top_p": 0.95, "top_k": 20},
    )
    assert out["text"] == "ok"
    assert calls["n"] >= 2


# ---------------------------------------------------------------------------
# 2(a). Prefill hitch cap while active decoders are waiting (F6)
# ---------------------------------------------------------------------------


def test_prefill_chunk_capped_when_active_decoders_wait() -> None:

    now_box = [0.0]

    def _clock() -> float:
        now_box[0] += 0.01
        return now_box[0]

    class _TimedHooks(_DummyStepHooks):
        def prefill_chunk(self, slot: Any, *, token_budget: int, context: Any) -> V3PrefillStepResult:
            now_box[0] += token_budget * 0.0005
            return super().prefill_chunk(slot, token_budget=token_budget, context=context)

    hooks = _TimedHooks()
    cfg = V3SchedulerConfig(
        max_lanes=4,
        prefill_chunk_tokens=2048,
        enable_cow_prefix=False,
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=_clock)

    # First slot prefills with NO active decoders -> gets full wide chunk (up to 2048).
    sched.submit(V3RequestSpec(request_id="cold-solo", prompt_ids=tuple(range(1500)), max_tokens=4))
    sched.step()
    assert hooks.prefill_budgets[0] == ("cold-solo", 1500)

    # Now cold-solo is DECODE_READY. Submit a long 2048-token newcomer.
    sched.submit(V3RequestSpec(request_id="late-long", prompt_ids=tuple(range(2048)), max_tokens=2))
    sched.run_until_idle(max_steps=64)

    late_budgets = [b for rid, b in hooks.prefill_budgets if rid == "late-long"]
    # Beside a writer, a driver that cannot pause between layers reads narrow chunks.
    assert late_budgets[0] == 256


# ---------------------------------------------------------------------------
# 2(b). Bounded SSE _LoopFedStreamQueue backpressure & disconnect cleanup (F8)
# ---------------------------------------------------------------------------


def test_sse_stream_queue_bounded_backpressure_control_bypass_and_close() -> None:
    async def _run() -> None:
        loop = asyncio.get_running_loop()
        cancel_ev = openai_mod._AttributedCancelEvent()
        q = openai_mod._LoopFedStreamQueue(
            loop, maxsize=2, backpressure_timeout_s=1.0, cancel_event=cancel_ev
        )
        assert q.maxsize == 2

        q.put(("tokens", [1]))
        q.put(("tokens", [2]))
        assert q.pending_count == 2

        # 3rd token put from a worker thread waits until consumer reads one item.
        third_done = threading.Event()

        def _producer() -> None:
            q.put(("tokens", [3]))
            third_done.set()

        t = threading.Thread(target=_producer, daemon=True)
        t.start()
        await asyncio.sleep(0.02)
        assert not third_done.is_set()
        assert q.backpressure_waits >= 1

        # Control frame bypasses the token cap even while data queue is full.
        q.put(("discard_stream_attempt", None))

        first = await q.get(timeout=1.0)
        assert first == ("tokens", [1])
        await asyncio.to_thread(third_done.wait, 1.0)
        assert third_done.is_set()

        items = [
            await q.get(timeout=1.0),
            await q.get(timeout=1.0),
            await q.get(timeout=1.0),
        ]
        assert ("tokens", [2]) in items
        assert ("tokens", [3]) in items
        assert ("discard_stream_attempt", None) in items
        assert q.pending_count == 0

        # Stalled consumer past timeout sets cancel_event instead of hanging or growing RAM.
        q_slow = openai_mod._LoopFedStreamQueue(
            loop, maxsize=1, backpressure_timeout_s=0.03, cancel_event=cancel_ev
        )
        q_slow.put(("tokens", [10]))
        await asyncio.to_thread(q_slow.put, ("tokens", [11]))
        assert cancel_ev.is_set()
        assert cancel_ev.origin == "sse_backpressure_overflow"
        assert q_slow.overflow_disconnects == 1
        assert q_slow.pending_count == 1

        # close() drains buffered frames cleanly.
        q_slow.close()
        assert q_slow.closed is True
        assert q_slow.pending_count == 0
        with pytest.raises(queue_mod.Empty):
            await q_slow.get(timeout=0.01)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2(c). Whole-batch MTP drop fix & greedy B=2/4 MtpGroupPlanner behavior
# ---------------------------------------------------------------------------


def test_an_agent_near_its_token_limit_does_not_change_the_groups_step() -> None:
    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv._active_mtp_cache = [object()]
    drv._has_mtp = lambda slot=None: True  # type: ignore[method-assign]
    drv._is_gpu_batched_sampleable = lambda _slot: True  # type: ignore[method-assign]

    st_a = SimpleNamespace(
        slot_id=1,
        extra={
            "pending_widened": object(),
            "pending_token": 5,
            "pending_token_emitted": True,
            "stop_token_ids": {0},
        },
    )
    st_b = SimpleNamespace(
        slot_id=2,
        extra={
            "pending_widened": object(),
            "pending_token": 6,
            "pending_token_emitted": True,
            "stop_token_ids": {0},
        },
    )

    def depth(*left: int) -> int:
        slots = tuple(SimpleNamespace(slot_id=i + 1, verify_width=4, max_tokens=100, tokens_generated=100 - n) for i, n in enumerate(left))
        return drv._max_eligible_mtp_depth((st_a, st_b)[: len(left)], SimpleNamespace(slots=slots))

    # Another depth is another compiled step, recorded for one round while everybody waits.
    assert {depth(a, b) for a in (1, 2, 3, 90) for b in (1, 2, 3, 90)} == {3}
    assert {depth(n) for n in (1, 2, 3, 90)} == {3}  # the last agent of a group too
    assert depth(90, 0) == 0


def test_the_check_keeps_no_more_than_an_agent_may_still_write() -> None:
    import mlx.core as mx

    from mtplx.batching.qwen4_mtp_graph import _decide

    ids = mx.array([[50, 1, 2, 3]] * 5)  # the word already written, then three drafts, all accepted
    left = [1, 2, 3, 4, 90]
    meta = mx.array([[n, 1, -1] for n in left])
    keep, packet = _decide(ids, mx.array([3] * 5), mx.array([9] * 5), meta)
    rows = [[t for t in row[5:] if t >= 0] for row in packet.tolist()]
    assert rows == [[1], [1, 2], [1, 2, 3], [1, 2, 3, 9], [1, 2, 3, 9]]
    assert keep.tolist() == [2, 3, 4, 4, 4]  # the word before and what it wrote; a sampled last word is not read yet
    assert [row[3] for row in packet.tolist()] == [2, 2, 2, 2, 0]  # 2: the limit is reached


def test_mtp_group_planner_mode_isolation_and_untried_depths() -> None:
    planner = MtpGroupPlanner()

    # Sampled bucket prefers K=1.
    for _ in range(10):
        planner.observe(0, batch_size=2, drafted=0, accepted=0, wall_ms=10.0, completion_tokens=3, mode_key="sampled")
        planner.observe(1, batch_size=2, drafted=2, accepted=2, wall_ms=10.0, completion_tokens=3, mode_key="sampled")
        planner.observe(2, batch_size=2, drafted=4, accepted=1, wall_ms=18.0, completion_tokens=3, mode_key="sampled")
        planner.observe(3, batch_size=2, drafted=6, accepted=1, wall_ms=25.0, completion_tokens=3, mode_key="sampled")
    assert planner.choose_depth(2, max_depth=3, mode_key="sampled") == 1

    # The greedy bucket is completely isolated: two streams start at K=3, four at K=2 (its price, 23 December).
    assert planner.choose_depth(2, max_depth=3, mode_key="greedy") == 3
    assert planner.choose_depth(4, max_depth=3, mode_key="greedy") == 2
    # High acceptance (5/6 = 83%) stays there; nothing shallower is recorded to find out, on a slow Mac either.
    planner.observe(3, batch_size=2, drafted=6, accepted=5, wall_ms=12.0, completion_tokens=3, mode_key="greedy")
    assert planner.choose_depth(2, max_depth=3, mode_key="greedy") == 3
    hot = MtpGroupPlanner()
    hot.observe(2, batch_size=4, drafted=8, accepted=6, wall_ms=90.0, completion_tokens=3)
    assert hot.choose_depth(4, max_depth=3) == 2

    # Few kept drafts make shallow rounds the better guess, many make deep ones.
    low, high = MtpGroupPlanner(), MtpGroupPlanner()
    low.observe(3, batch_size=2, drafted=6, accepted=1, wall_ms=20.0, completion_tokens=3)
    assert low.choose_depth(2, max_depth=3) == 1
    for _ in range(8):
        high.observe(2, batch_size=4, drafted=8, accepted=8, wall_ms=34.0, completion_tokens=3)
    assert high.choose_depth(4, max_depth=3) == 3


def test_batched_decode_fn_isolates_ineligible_slot_without_dropping_cohort() -> None:
    """When 2 slots are MTP-eligible and 1 is trunk-only, the 2 eligible slots keep batched MTP."""
    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv._lock = threading.RLock()
    drv._active_cache = [object()]
    drv._active_mtp_cache = [object()]
    drv._active_slot_ids = (1, 2)
    drv._slot_single_caches = {3: [object()]}
    drv._slot_single_mtp_caches = {}
    drv._slot_mtp_position_bases = {}
    drv._warmed_mtp_shapes = set()
    drv._cohort_epoch = 1
    drv.mtp_planner = MtpGroupPlanner()
    drv.ar_batched_steps = 0
    drv.mtp_batched_steps = 0
    drv.isolated_ar_slot_steps = 0
    drv._has_mtp = lambda slot=None: True  # type: ignore[method-assign]
    drv._is_gpu_batched_sampleable = lambda _slot: True  # type: ignore[method-assign]
    drv._is_pure_greedy = lambda _slot: True  # type: ignore[method-assign]
    drv._sync_active_cohort = lambda _ids: None  # type: ignore[method-assign]

    called: dict[str, Any] = {}

    def _fake_plain(states: Any, mb: Any) -> list[V3DecodeStepResult]:
        assert drv._on_beside  # a group of its own, the drafting rows stay where they are
        called["ar_slots"] = [int(s.slot_id) for s in mb.slots]
        return [V3DecodeStepResult(slot_id=int(s.slot_id), generated_tokens=1, emitted_token_ids=(99,)) for s in mb.slots]

    def _fake_mtp(states: Any, mb: Any, k: int) -> list[V3DecodeStepResult]:
        called["mtp_slots"] = [int(s.slot_id) for s in mb.slots]
        called["mtp_k"] = k
        return [
            V3DecodeStepResult(slot_id=int(s.slot_id), generated_tokens=2, emitted_token_ids=(11, 12))
            for s in mb.slots
        ]

    drv._can_run_native_batched_ar_locked = lambda *_: True  # type: ignore[method-assign]
    drv._decode_batched_ar_native = _fake_plain  # type: ignore[method-assign]
    drv._decode_batched_mtp = _fake_mtp  # type: ignore[method-assign]

    def _mk(sid: int, *, vw: int = 4) -> tuple[Any, Any]:
        return (
            SimpleNamespace(
                slot_id=sid,
                extra={
                    "pending_widened": object(),
                    "pending_token": 7,
                    "pending_token_emitted": True,
                    "stop_token_ids": {0},
                },
            ),
            SimpleNamespace(slot_id=sid, verify_width=vw, max_tokens=50, tokens_generated=5),
        )

    st1, sl1 = _mk(1)
    st3, sl3 = _mk(3)  # trunk-only (no MTP cache)
    st2, sl2 = _mk(2)
    results = drv.batched_decode_fn((st1, st3, st2), SimpleNamespace(slots=(sl1, sl3, sl2)), ())
    assert [r.slot_id for r in results] == [1, 3, 2]
    assert called["mtp_slots"] == [1, 2]
    assert called["mtp_k"] == 3
    assert called["ar_slots"] == [3]


def test_a_lone_request_does_not_wait_for_a_peer_nobody_sent(monkeypatch) -> None:
    """The server counts requests from their HTTP arrival: with one counted, the
    gate lets it through at once; with two it waits for the second."""
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "3000")
    gate = openai_mod._Qwen4ConcurrencyGate()
    adapter = SimpleNamespace(max_lanes=4, scheduler=None)
    state = SimpleNamespace(_http_active_generation_requests=1)
    started = time.perf_counter()
    assert gate.enter_if_concurrent(state, adapter, {}) is False
    assert time.perf_counter() - started < 1.0
    assert (gate.waiting, gate.active_v3) == (0, 0)

    state._http_active_generation_requests = 2
    entered: list[bool] = []
    peers = [
        threading.Thread(target=lambda: entered.append(gate.enter_if_concurrent(state, adapter, {})))
        for _ in range(2)
    ]
    started = time.perf_counter()
    for peer in peers:
        peer.start()
    for peer in peers:
        peer.join(10)
    assert entered == [True, True] and time.perf_counter() - started < 2.0


# ---------------------------------------------------------------------------
# 2(d). Remove stale 50 ms .other ar_batch solo penalty
# ---------------------------------------------------------------------------


def test_ar_batch_solo_does_not_sleep_50ms() -> None:
    state = SimpleNamespace(
        args=SimpleNamespace(
            scheduler_mode="ar_batch",
            batching_preset="agent",
            batch_wait_ms=50.0,
        ),
        ar_batch_service=SimpleNamespace(snapshot=lambda: {"pending": 0, "active": 0}),
        _http_active_generation_requests=1,
    )
    started = time.perf_counter()
    assert openai_mod._ar_batch_mtp_fallback_reason(state) is None
    assert (time.perf_counter() - started) < 0.02

    state._http_active_generation_requests = 2
    assert openai_mod._ar_batch_mtp_fallback_reason(state) == "open_code_fair_burst"


# ---------------------------------------------------------------------------
# 3. Prefix-cache fixes C3, C4, C5, C6
# ---------------------------------------------------------------------------


def _fake_fp_state(*, adaptive_policy: str = "none", depth: int = 3, online_hidden: bool = False) -> Any:
    return SimpleNamespace(
        args=SimpleNamespace(
            generation_mode="mtp",
            depth=depth,
            adaptive_policy=adaptive_policy,
            adaptive_depth=adaptive_policy != "none",
            adaptive_min_depth=1,
            adaptive_max_depth=depth,
            tool_prompt_mode="native",
            strip_assistant_reasoning_history=False,
            preserve_thinking="auto",
            reasoning_history_mode="auto",
            online_correction_cache=False,
            online_correction_cache_min_depth=1,
            online_correction_cache_key="k",
            prompt_correction_cache=False,
            prompt_correction_cache_min_depth=1,
            online_hidden_corrector_alpha=0.1 if online_hidden else 0.0,
            online_hidden_corrector_decay=0.9,
            online_hidden_corrector_warmup=0,
            online_hidden_corrector_max_feed_depth=3,
            online_hidden_corrector_key="k",
            app_launch_id="launch-1",
        ),
        template_hash="tmpl-v1",
        draft_head_identity="draft-v1",
        runtime=SimpleNamespace(model_path="/tmp/fake-model", mtp_enabled=True),
    )


def test_c3_policy_fingerprint_splits_trunk_kv_from_decode_only_knobs() -> None:
    s_base = _fake_fp_state(adaptive_policy="none", depth=3, online_hidden=False)
    s_ev = _fake_fp_state(adaptive_policy="expected_value", depth=2, online_hidden=True)

    fp_d3 = openai_mod._policy_fingerprint(s_base, thinking_enabled=True, depth=3, generation_mode="mtp")
    fp_d2 = openai_mod._policy_fingerprint(s_base, thinking_enabled=True, depth=2, generation_mode="mtp")
    fp_ar = openai_mod._policy_fingerprint(s_base, thinking_enabled=True, depth=0, generation_mode="ar")
    fp_ev = openai_mod._policy_fingerprint(s_ev, thinking_enabled=True, depth=2, generation_mode="mtp")

    assert fp_d3 == fp_d2 == fp_ar == fp_ev
    for forbidden in ("depth=", "generation_mode=", "adaptive=", "proposal_cache=", "online_hidden="):
        assert forbidden not in fp_d3

    # Trunk helper excludes mtp_history_policy/draft_head; MTP helper captures decode-only knobs.
    trunk = openai_mod._trunk_kv_policy_fingerprint(s_base, thinking_enabled=True)
    assert "draft_head=" not in trunk
    assert "mtp_history_policy=" not in trunk
    mtp_d3 = openai_mod._mtp_policy_fingerprint(s_base, depth=3, generation_mode="mtp")
    mtp_d2 = openai_mod._mtp_policy_fingerprint(s_base, depth=2, generation_mode="mtp")
    assert mtp_d3 != mtp_d2


def test_c4_opencode_uses_stable_cache_scope_across_restarts() -> None:
    s1 = SimpleNamespace(args=SimpleNamespace(app_launch_id="launch-a"))
    s2 = SimpleNamespace(args=SimpleNamespace(app_launch_id="launch-b"))
    scope_a = openai_mod._session_cache_scope_for_request(
        s1, headers={"x-mtplx-client": "opencode"}, metadata={}
    )
    scope_b = openai_mod._session_cache_scope_for_request(
        s2, headers={"x-mtplx-client": "opencode"}, metadata={}
    )
    assert scope_a == "stable"
    assert scope_b == "stable"


def test_c5_non_cow_prefix_coalescing_keeps_follower_prompt_tokens_done_at_zero() -> None:
    """With enable_cow_prefix=False and enable_prefix_coalescing=True, followers wake cleanly at 0."""
    hooks = _DummyStepHooks()
    cfg = V3SchedulerConfig(
        max_lanes=4,
        prefill_chunk_tokens=128,
        min_coalesce_prefix_tokens=4,
        enable_cow_prefix=False,
        enable_prefix_coalescing=True,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    shared = (1, 2, 3, 4, 5, 6, 7, 8)
    s1 = sched.submit(
        V3RequestSpec(
            request_id="leader",
            prompt_ids=shared + (9, 10),
            shared_prefix_tokens=8,
            max_tokens=1,
        )
    )
    s2 = sched.submit(
        V3RequestSpec(
            request_id="follower",
            prompt_ids=shared + (11, 12),
            shared_prefix_tokens=8,
            max_tokens=1,
        )
    )
    sched.run_until_idle(max_steps=64)
    assert s1.stop_reason == StopReason.MAX_TOKENS
    assert s2.stop_reason == StopReason.MAX_TOKENS
    # Follower saw coalesced prefix hint WITHOUT skipping prefill when COW is off!
    assert s2.metadata.get("_coalesced_prefix_tokens") == 8
    follower_tokens_prefilled = sum(b for rid, b in hooks.prefill_budgets if rid == "follower")
    assert follower_tokens_prefilled == 10
    # Synthetic COW lease was released (no leak).
    assert sched.cow_store.stats()["active_leases"] == 0


def test_c6_preserves_prompt_and_partial_gdn_boundary_snapshots_on_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    puts: list[dict[str, Any]] = []

    class _Bank:
        def put(self, **kwargs: Any) -> Any:
            puts.append(kwargs)
            return SimpleNamespace(
                prefix_len=len(kwargs["token_ids"]),
                nbytes=128,
                held_nbytes=128,
                token_hash="hash-1",
            )

    def _mk_state() -> Any:
        return SimpleNamespace(
            runtime=SimpleNamespace(backend_id="qwen4_exp"),
            backend_descriptor=SimpleNamespace(backend_id="qwen4_exp"),
            template_hash="tmpl",
            draft_head_identity="draft",
            lock=threading.Lock(),
            sessions=SimpleNamespace(bank=_Bank()),
            args=SimpleNamespace(strip_assistant_reasoning_history=False),
        )

    monkeypatch.setattr(openai_mod, "_flight", lambda _s: SimpleNamespace(pc=lambda *_a, **_k: None))
    monkeypatch.setattr(
        openai_mod, "_generation_final_bank_metadata", lambda *_a, **_k: {"hidden_variant": "post_norm"}
    )
    monkeypatch.setattr(
        openai_mod,
        "_generation_final_postcommit_compatibility",
        lambda *_a, **_k: {
            "safe": False,
            "mode": "unsafe",
            "reason": "reasoning_history_stripping_mismatch",
            "history_tokens": 5,
            "generation_boundary_tokens": 7,
            "common_prefix_tokens": 4,
            "divergence_token": 4,
            "divergence_offset_in_turn": 0,
        },
    )

    # Case 1: Prompt-boundary cache present on non-Gemma4 backend -> preserved!
    final_prompt = SimpleNamespace(
        safe_to_commit=True,
        generated_token_ids=(50, 51, 52),
        prompt_boundary_cache=["p-cache"],
        prompt_boundary_logits="p-logits",
        prompt_boundary_hidden="p-hidden",
        prompt_boundary_extra_state=None,
        final_trunk_cache=["f-cache"],
        final_logits="f-logits",
        final_hidden="f-hidden",
    )
    out1 = openai_mod._store_generation_final_history_snapshot(
        _mk_state(),
        session_id="s1",
        prompt_ids=[1, 2, 3, 4],
        generated={"tokens": [50, 51, 52], "_final_state": final_prompt},
        messages=[],
        assistant_content="ans",
        thinking_enabled=True,
        policy_fingerprint="fp",
        prompt_vision_splice=None,
    )
    assert out1["stored"] is True
    assert out1["mode"] == "generation_prompt_boundary"
    assert out1["reason"] == "prompt_boundary_before_unsafe_history"
    assert puts[-1]["token_ids"] == [1, 2, 3, 4]
    assert puts[-1]["cache"] == ["p-cache"]

    # Case 2: No prompt_boundary_cache, but interior prompt_gdn_boundaries <= common_prefix -> preserved!
    final_gdn = SimpleNamespace(
        safe_to_commit=True,
        generated_token_ids=(50, 51, 52),
        prompt_boundary_cache=None,
        prompt_gdn_boundaries=[(2, "b2"), (4, "b4"), (6, "b6-after-div")],
        final_trunk_cache=["f-cache"],
        final_logits="f-logits",
        final_hidden="f-hidden",
    )
    out2 = openai_mod._store_generation_final_history_snapshot(
        _mk_state(),
        session_id="s1",
        prompt_ids=[1, 2, 3, 4],
        generated={"tokens": [50, 51, 52], "_final_state": final_gdn},
        messages=[],
        assistant_content="ans",
        thinking_enabled=True,
        policy_fingerprint="fp",
        prompt_vision_splice=None,
    )
    assert out2["stored"] is True
    assert out2["mode"] == "generation_partial_boundary"
    assert out2["reason"] == "partial_boundary_retained_on_mismatch"
    assert out2["preserved_prefix_tokens"] == 4

    # Case 3: Unknown vision splice still refuses cleanly.
    out3 = openai_mod._store_generation_final_history_snapshot(
        _mk_state(),
        session_id="s1",
        prompt_ids=[1, 2, 3, 4],
        generated={"tokens": [50, 51, 52], "_final_state": final_gdn},
        messages=[],
        assistant_content="ans",
        thinking_enabled=True,
        policy_fingerprint="fp",
    )
    assert out3["stored"] is False


# ---------------------------------------------------------------------------
# 4. Honest split /health telemetry, zero fabrications & CLI flags
# ---------------------------------------------------------------------------


def test_v3_scheduler_receipt_never_fabricates_native_rounds() -> None:
    hooks = _DummyStepHooks()
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=2), hooks=hooks)
    sched.stats.decode_rounds = 12
    receipt = sched.build_runtime_receipt(engine_active=True, native_rounds=None)
    assert receipt.total_rounds == 12
    assert receipt.native_rounds == 0


def test_health_telemetry_schema_null_at_zero_and_min_draft_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure mtplx.smode is not imported by lossless telemetry.
    monkeypatch.delitem(sys.modules, "mtplx.smode", raising=False)
    monkeypatch.delitem(sys.modules, "mtplx.smode.profile", raising=False)
    for var in ("MTPLX_QWEN4_HC_VERIFY_Q8", "MTPLX_QWEN4_HC_VERIFY_Q4", "MTPLX_BLOCK_DRAFTER", "MTPLX_PLE_GPU"):
        monkeypatch.delenv(var, raising=False)

    native_version = (
        Path(__file__).resolve().parents[1] / "native" / "VERSION"
    ).read_text(encoding="utf-8").strip()
    monkeypatch.setattr(
        openai_mod,
        "_native_engine_status_fields",
        lambda: {
            "native_engine_active": True,
            "native_engine_version": native_version,
            "native_engine_api": 2,
            "native_engine_reason": "",
        },
    )
    state = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="abc123",
        args=SimpleNamespace(model="qwen4-35b", generation_mode="mtp", load_mtp=True),
        runtime=SimpleNamespace(model_path="qwen4-35b", backend_id="qwen4_moe", mtp_enabled=True, config={"model_type": "qwen4_moe"}),
        v3_scheduler=None,
    )

    # Zero rounds -> all percentages MUST be None (never 100.0!).
    monkeypatch.setattr(openai_mod, "_native_engine_health", lambda *_a, **_k: {"serves": [], "sites": {}})
    h0 = openai_mod._runtime_receipt_health_fields(state)
    assert h0["prefill_native_pct"] is None
    assert h0["draft_native_pct"] is None
    assert h0["verify_native_pct"] is None
    assert h0["native_round_pct"] is None
    assert h0["runtime_receipt"]["native_round_pct"] is None
    assert set(h0["served_backends"]) >= {
        "inkling2_loop",
        "qwen4_exp",
        "qwen4_moe",
        "qwen4",
        "qwen3_5_moe",
        "qwen3_5",
    }
    expected_smode_rt = {
        "mode": "lossless",
        "speculation_active": "mtp",
        "attention_quant_active": "exact",
        "kv_quant_active": "off",
        "ngram_table_active": "ssd",
    }
    actual_smode_rt = dict(h0["smode_runtime"])
    if "block_drafter_unavailable_reason" in actual_smode_rt:
        assert actual_smode_rt.pop("block_drafter_unavailable_reason") == "drafter_not_installed"
    assert actual_smode_rt == expected_smode_rt
    assert "mtplx.smode" not in sys.modules

    # Draft 0/10, Verify 10/10 -> native_round_pct MUST be 0.0 (not 100.0!).
    monkeypatch.setattr(
        openai_mod,
        "_native_engine_health",
        lambda *_a, **_k: {
            "serves": ["qwen4.verify"],
            "sites": {
                "qwen4.draft": {"native": 0, "fallback": {"policy_metrics": 10}, "programs_built": 1},
                "qwen4.verify": {"native": 10, "fallback": {}, "programs_built": 2, "rerecord_count": 1},
            },
        },
    )
    h1 = openai_mod._runtime_receipt_health_fields(state)
    assert h1["draft_native_rounds"] == 0
    assert h1["draft_total_rounds"] == 10
    assert h1["draft_native_pct"] == 0.0
    assert h1["verify_native_rounds"] == 10
    assert h1["verify_total_rounds"] == 10
    assert h1["verify_native_pct"] == 100.0
    assert h1["native_round_pct"] == 0.0
    assert h1["decline_counters"] == {"policy_metrics": 10}
    assert h1["runtime_receipt"]["compile_count"] == 3
    assert h1["runtime_receipt"]["rerecord_count"] == 1

    # Pure AR (draft_total == 0, verify 9/10) -> native_round_pct == 90.0.
    req_ar = openai_mod._request_runtime_receipt_fields(
        stats={
            "generation_mode": "ar",
            "verify_calls": 10,
            "graphbank": {
                "compiled_verify": {
                    "native_engine": {"native": 9},
                    "fixed_m4_copy_windows": {"eager": {"capacity_not_bucketed": 1}},
                }
            },
        },
        prompt_tokens=32,
        cached_tokens=0,
        new_prefill_tokens=32,
        state=state,
    )
    assert req_ar["draft_native_pct"] is None
    assert req_ar["verify_native_pct"] == 90.0
    assert req_ar["native_round_pct"] == 90.0
    assert req_ar["decline_counters"] == {"capacity_not_bucketed": 1}

    # V3 decode rounds without native site data -> native_rounds == 0 (never fabricated!).
    state_v3 = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="abc123",
        args=state.args,
        runtime=state.runtime,
        v3_scheduler=SimpleNamespace(
            scheduler=SimpleNamespace(
                stats=SimpleNamespace(
                    decode_rounds=15,
                    prefix_matched_tokens=0,
                    prefix_restored_tokens=0,
                    prefix_recomputed_tokens=0,
                )
            )
        ),
    )
    monkeypatch.setattr(openai_mod, "_native_engine_health", lambda *_a, **_k: {"serves": [], "sites": {}})
    hv3 = openai_mod._runtime_receipt_health_fields(state_v3)
    assert hv3["verify_total_rounds"] == 15
    assert hv3["verify_native_rounds"] == 0
    assert hv3["verify_native_pct"] == 0.0
    assert hv3["native_round_pct"] is None


def test_cli_flags_and_runtime_env_overrides_strip_hc_q8_on_lossless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "MTPLX_QWEN4_HC_VERIFY_Q8",
        "MTPLX_QWEN4_HC_VERIFY_Q4",
        "MTPLX_QWEN4_HC_VERIFY_Q4_GROUP_SIZE",
        "MTPLX_BLOCK_DRAFTER",
        "MTPLX_PLE_GPU",
        "MTPLX_SPECULATION_MODE",
        "MTPLX_ATTENTION_QUANT",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(openai_mod, "_served_model_type_is_qwen3_5_moe", lambda _a: False)
    monkeypatch.setattr(openai_mod, "_served_model_type_is_qwen4_exp", lambda _a: False)
    monkeypatch.setattr(
        openai_mod,
        "_served_family_env_stamp",
        lambda _a: {"MTPLX_QWEN4_HC_VERIFY_Q8": "1"},
    )

    # Defensive SimpleNamespace WITHOUT new flags defaults to "auto" and strips HC_VERIFY_Q8 & BLOCK_DRAFTER on lossless.
    bare_args = SimpleNamespace(generation_mode="mtp", verify_strategy="capture_commit", scheduler_mode="serial")
    ov_default = openai_mod._server_runtime_env_overrides(
        bare_args, {"MTPLX_BLOCK_DRAFTER": "/fake/drafter"}
    )
    assert "MTPLX_QWEN4_HC_VERIFY_Q8" not in ov_default
    assert "MTPLX_BLOCK_DRAFTER" not in ov_default

    # Explicit --attention-quant hc-q8 stamps Q8=1; --ngram-table ssd stamps PLE_GPU=0; --speculation mtp forces BLOCK_DRAFTER=0.
    explicit_args = SimpleNamespace(
        generation_mode="mtp",
        verify_strategy="capture_commit",
        scheduler_mode="serial",
        speculation="mtp",
        attention_quant="hc-q8",
        ngram_table="ssd",
    )
    ov_explicit = openai_mod._server_runtime_env_overrides(explicit_args, {})
    assert ov_explicit["MTPLX_QWEN4_HC_VERIFY_Q8"] == "1"
    assert ov_explicit["MTPLX_BLOCK_DRAFTER"] == "0"
    assert ov_explicit["MTPLX_PLE_GPU"] == "0"

    # --ngram-table gpu -> MTPLX_PLE_GPU=1; --attention-quant exact -> Q8=0, Q4=0.
    gpu_exact_args = SimpleNamespace(
        generation_mode="mtp",
        verify_strategy="capture_commit",
        scheduler_mode="serial",
        speculation="off",
        attention_quant="exact",
        ngram_table="gpu",
    )
    ov_gpu = openai_mod._server_runtime_env_overrides(gpu_exact_args, {})
    assert ov_gpu["MTPLX_QWEN4_HC_VERIFY_Q8"] == "0"
    assert ov_gpu["MTPLX_QWEN4_HC_VERIFY_Q4"] == "0"
    assert ov_gpu["MTPLX_PLE_GPU"] == "1"
    assert ov_gpu["MTPLX_BLOCK_DRAFTER"] == "0"
    assert ov_gpu["MTPLX_SPECULATION_MODE"] == "off"

    # Arg parser exposes all 3 flags with exact defaults and allowed choices.
    parsed = openai_mod.parse_args(["--model", "fake-model"])
    assert parsed.speculation == "auto"
    assert parsed.attention_quant == "auto"
    assert parsed.ngram_table == "ssd"

    parsed_explicit = openai_mod.parse_args(
        [
            "--model",
            "fake-model",
            "--speculation",
            "block-drafter",
            "--attention-quant",
            "hc-q8",
            "--ngram-table",
            "ssd",
        ]
    )
    assert parsed_explicit.speculation == "block-drafter"
    assert parsed_explicit.attention_quant == "hc-q8"
    assert parsed_explicit.ngram_table == "ssd"


def test_fused_round_site_splits_draft_and_verify_without_double_declines() -> None:
    metrics = openai_mod._compute_stage_native_metrics(
        {
            "sites": {
                "qwen4.round": {"native": 8, "fallback": {"warming": 2}},
            }
        }
    )
    assert metrics["draft_native_rounds"] == 8
    assert metrics["draft_total_rounds"] == 10
    assert metrics["draft_native_pct"] == 80.0
    assert metrics["verify_native_rounds"] == 8
    assert metrics["verify_total_rounds"] == 10
    assert metrics["verify_native_pct"] == 80.0
    assert metrics["native_round_pct"] == 80.0
    assert metrics["decline_counters"] == {"warming": 2}


# ---------------------------------------------------------------------------
# 5. 1M-context 64-bit KV gather offset fix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("capacity", [32_768, 262_144, 524_288, 1_048_576])
def test_qsa_m4_fused_kv_gather_uses_64bit_offsets_past_16k(capacity: int) -> None:
    assert fused_kv_gather._legacy_flash_next_16k(capacity, 2, 4, 2052, 256) is False
    src = fused_kv_gather._source(capacity, 2, 4, 2052, 256)
    assert f"constexpr size_t CAPACITY = {capacity}ul;" in src
    assert "size_t token = size_t(ulong(token_idx[selected_offset]));" in src
    assert "size_t input = (head * CAPACITY + token) * VECTORS_PER_HEAD + dimension;" in src
    # Zero 32-bit uint offset casts on the 32K..1M path.
    assert "uint(" not in src
    assert "uint input" not in src
