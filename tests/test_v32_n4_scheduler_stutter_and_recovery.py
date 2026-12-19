"""Wave 1 (v3.2.0) N4 scheduler stutter, solo debt repayment, starvation recovery,
settled-work heartbeat, explicit memory-stop, and rolling capacity tests.

Strictly CPU-only: zero model loads, deterministic fake clocks.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import progress_heartbeat
from mtplx.batching.admission import QWEN4_GROWTH_ROWS, Qwen4BatchCapacity
from mtplx.batching.v3_scheduler import (
    AdmissionDenialKind,
    ChipTier,
    DEFAULT_ACTIVE_DECODE_TARGET_STALL_S,
    MAX_MICROBATCH_ROWS,
    MicrobatchPlan,
    RoundContext,
    V3AdmissionRefusalError,
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    V3SchedulerHooks,
    V3ServerSchedulerAdapter,
    V3Slot,
    device_work_profile_for_chip,
    owner_prefill_spans,
    round_context_scope,
)
from mtplx.batching.state import RequestPhase, RequestPriority
from mtplx.engine.contracts import ComputeMode, KvLayout, RngCounter, StopReason
from mtplx.memory_plan import GIB, MAX_CONCURRENT_LANES

MIB = 1024 * 1024
from mtplx.model_scheduler import ModelWorkScheduler


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += max(0.0, float(dt))
        return self.t


class _ControllableHooks(V3SchedulerHooks):
    """Deterministic CPU-only hooks with explicit prefill/decode timings & solo controls."""

    def __init__(
        self,
        clock: _FakeClock,
        *,
        prefill_s_per_1k: float = 0.80,
        prefill_fixed_s: float = 0.0,
        decode_s: float = 0.012,
        tokens_per_decode: int = 1,
        prefill_override_fn: Any = None,
        decode_override_fn: Any = None,
        postcommit_override_fn: Any = None,
    ) -> None:
        self.clock = clock
        self.prefill_s_per_1k = float(prefill_s_per_1k)
        self.prefill_fixed_s = float(prefill_fixed_s)
        self.decode_s = float(decode_s)
        self.tokens_per_decode = int(tokens_per_decode)
        self.prefill_override_fn = prefill_override_fn
        self.decode_override_fn = decode_override_fn
        self.postcommit_override_fn = postcommit_override_fn

        self.suspended_solo: bool = False
        self.suspended_solo_rows: int = 0
        self.suspended_solo_unread: int = 0
        self.suspended_solo_session_id: Any = None
        self.suspended_solo_session_ids: Any = None
        self.state: Any = None

        self.prefill_log: list[tuple[str, int, int, int, float]] = []
        self.decode_log: list[tuple[tuple[str, ...], int, float]] = []
        self.postcommit_log: list[str] = []

    def prefill_chunk(
        self,
        slot: V3Slot,
        *,
        token_budget: int,
        context: RoundContext,
    ) -> V3PrefillStepResult:
        if self.prefill_override_fn is not None:
            res = self.prefill_override_fn(slot, token_budget, context)
            if res is not None:
                return res
        take = min(slot.remaining_prefill_tokens, max(1, int(token_budget)))
        dt = self.prefill_fixed_s + (take / 1024.0) * self.prefill_s_per_1k
        self.clock.advance(dt)
        self.prefill_log.append(
            (slot.request_id, slot.prompt_tokens_done, take, int(token_budget), dt)
        )
        done = (slot.prompt_tokens_done + take) >= slot.prompt_len
        return V3PrefillStepResult(
            tokens_consumed=take,
            done_prefill=done,
            compute_elapsed_s=dt,
        )

    def decode_microbatch(
        self,
        microbatch: MicrobatchPlan,
        *,
        contexts: tuple[RoundContext, ...],
    ) -> list[V3DecodeStepResult]:
        if self.decode_override_fn is not None:
            res = self.decode_override_fn(microbatch, contexts)
            if res is not None:
                return res
        self.clock.advance(self.decode_s)
        rids = tuple(s.request_id for s in microbatch.slots)
        self.decode_log.append((rids, microbatch.batch_size, self.decode_s))
        out: list[V3DecodeStepResult] = []
        for s in microbatch.slots:
            rem = max(0, s.max_tokens - s.tokens_generated)
            gen = min(self.tokens_per_decode, rem)
            fin = (s.tokens_generated + gen) >= s.max_tokens
            out.append(
                V3DecodeStepResult(
                    slot_id=s.slot_id,
                    generated_tokens=gen,
                    emitted_token_ids=tuple(range(gen)),
                    finished=fin,
                    stop_reason=StopReason.MAX_TOKENS if fin else StopReason.NONE,
                )
            )
        return out

    def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
        if self.postcommit_override_fn is not None:
            self.postcommit_override_fn(slot, context)
        self.postcommit_log.append(slot.request_id)


# =====================================================================
# 1. Long solo + cold reader + short tool turn fairness
# =====================================================================


def test_long_solo_cold_reader_short_tool_fairness() -> None:
    """Long solo answer + 0.8 s/1K cold reader + short tool turn.

    Verifies:
    - Adaptive chunking drops below the old 64-tok floor (<= 48 tok, < 50 ms)
      while solo decode is active.
    - Settled solo decode repays _decode_due_s cleanly via record_external_decode
      (excluding peer yield time), while idle returns preserve unpaid debt.
    - Both readers make progress during solo, and the short tool turn emits
      tokens BEFORE solo exits.
    - Solo inter-token gaps and reader max wait stay bounded.
    - Serial prefill turn limit (decode_steps_for_prefill) stays bounded separately.
    """
    clock = _FakeClock()
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.80, decode_s=0.010)
    dev = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    cap = Qwen4BatchCapacity(budget_bytes=16 * GIB, fixed_bytes=64 * MIB, bytes_per_row=4096, context_rows=131_072)
    cfg = V3SchedulerConfig(
        max_lanes=8,
        device_profile=dev,
        prefill_chunk_tokens=1024,
        active_decode_prefill_chunk_tokens=512,
        active_decode_target_stall_s=0.040,
        max_decode_pause_s=0.120,
        prefill_time_share=0.5,
        enable_cow_prefix=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
    sched.qwen4_capacity = cap

    # Seed EWMA with one realistic chunk before solo starts (or let chunk 0 adapt too).
    hooks.suspended_solo = True
    hooks.suspended_solo_unread = 0
    hooks.suspended_solo_rows = 4096

    cold = sched.submit(V3RequestSpec(request_id="cold", prompt_ids=tuple(range(1024)), max_tokens=16))

    solo_decode_dt = 0.018
    solo_token_times: list[float] = []
    short_slot: V3Slot | None = None
    short_emitted_before_solo_exit = False
    max_cold_gap_s = 0.0
    last_cold_progress_t = clock.t

    # Run 90 solo decode rounds; short tool turn arrives on round 5 while cold reader is in flight.
    for solo_round in range(90):
        # Simulate one settled solo decode round (strictly solo compute time).
        clock.advance(solo_decode_dt)
        solo_token_times.append(clock.t)
        # Credit ONLY settled solo decode time (excluding any peer work!).
        sched.record_external_decode(solo_decode_dt)

        if solo_round == 5:
            short_slot = sched.submit(
                V3RequestSpec(
                    request_id="short_tool",
                    prompt_ids=tuple(range(32)),
                    max_tokens=4,
                    metadata={"tool_append": True},
                )
            )

        # Cooperative yield at solo decode boundary (budget=2 like openai.py).
        cold_before = cold.prompt_tokens_done
        for _ in range(2):
            if not sched.step():
                break
        if cold.prompt_tokens_done > cold_before:
            max_cold_gap_s = max(max_cold_gap_s, clock.t - last_cold_progress_t)
            last_cold_progress_t = clock.t

        # Verify unpaid debt is preserved across idle returns when only solo can repay.
        if cold.prompt_tokens_done < cold.prompt_len and (short_slot is None or short_slot.tokens_generated == 0):
            if sched.decode_due_s > 1e-6:
                assert not sched.step(), "scheduler must yield back to solo when only solo can repay"
                assert sched.decode_due_s > 1e-6, "idle return must not erase unpaid solo decode debt"

        if short_slot is not None and short_slot.tokens_generated > 0:
            short_emitted_before_solo_exit = True

    assert short_slot is not None
    assert short_emitted_before_solo_exit, "short tool reader must emit before solo exits"
    assert short_slot.is_terminal and short_slot.phase == RequestPhase.FINISHED
    assert cold.prompt_tokens_done >= 512, f"cold reader must make strong progress during solo, got {cold.prompt_tokens_done}"

    # Verify steady-state cold prefill chunks adapted below 64 tokens (<= 48 tok, < 50 ms).
    cold_chunks = [entry for entry in hooks.prefill_log if entry[0] == "cold"]
    assert len(cold_chunks) >= 6
    steady_cold_chunks = cold_chunks[1:]
    assert all(take <= 48 for _, _, take, _, _ in steady_cold_chunks), (
        f"expected steady active-decode chunks <= 48 tok at 0.8s/1K, got {[c[2] for c in steady_cold_chunks]}"
    )
    assert all(dt < 0.050 for _, _, _, _, dt in steady_cold_chunks), (
        f"expected steady active-decode chunks < 50ms, got {[round(c[4], 4) for c in steady_cold_chunks]}"
    )

    # Verify bounded solo inter-token gaps and bounded reader wait.
    solo_gaps = [b - a for a, b in zip(solo_token_times, solo_token_times[1:])]
    steady_solo_gaps = solo_gaps[2:]
    assert max(steady_solo_gaps) < 0.085, f"solo inter-token gap spiked to {max(steady_solo_gaps):.4f}s"
    assert max_cold_gap_s < 0.50, f"cold reader waited too long between chunks: {max_cold_gap_s:.4f}s"
    assert sched.stats.external_decode_rounds == 90
    assert sched.stats.external_decode_time_s == pytest.approx(90 * solo_decode_dt)

    # Finish remaining cold work after solo exits and confirm serial prefill turn limit stays bounded.
    hooks.suspended_solo = False
    sched.run_until_idle()
    assert cold.phase == RequestPhase.FINISHED

    # Serial prefill turn limit check (separate from uncapped _prefill_debt_s).
    dec_probe = sched.submit(V3RequestSpec(request_id="d_probe", prompt_ids=(1,), max_tokens=4))
    sched.step()  # move d_probe to DECODE_READY
    assert dec_probe.phase == RequestPhase.DECODE_READY
    sched._last_decode_time_s = 0.020
    assert sched.decode_steps_for_prefill(0.800) == 6  # bounded by max_decode_pause_s=0.120 / 0.020 = 6
    assert sched.decode_steps_for_prefill(5.000) <= 8  # hard cap of 8 turns preserved


# =====================================================================
# 2. Chunk 0 sizing, est/exec parity, uncontended width, cuts & EWMA
# =====================================================================


def test_adaptive_prefill_chunk0_cuts_overruns_and_ewma_separation() -> None:
    clock = _FakeClock()
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.80, decode_s=0.010)
    dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    dev_m1 = device_work_profile_for_chip("Apple M1 Pro", gpu_cores=16)
    cfg_m5 = V3SchedulerConfig(
        max_lanes=4,
        device_profile=dev_m5,
        prefill_chunk_tokens=1024,
        active_decode_prefill_chunk_tokens=512,
        active_decode_target_stall_s=0.040,
        enable_cow_prefix=True,
        enable_prefix_coalescing=True,
    )
    cfg = V3SchedulerConfig(
        max_lanes=4,
        device_profile=dev_m1,
        prefill_chunk_tokens=1024,
        active_decode_prefill_chunk_tokens=512,
        active_decode_target_stall_s=0.040,
        enable_cow_prefix=True,
        enable_prefix_coalescing=True,
    )
    sched = V3ContinuousScheduler(config=cfg_m5, hooks=hooks, clock=clock)

    # (a) Uncontended width untouched (no active decoder -> uses full device/user cap = 1024).
    solo_read = sched.submit(V3RequestSpec(request_id="uncontended", prompt_ids=tuple(range(1500)), max_tokens=1))
    sched.step()  # chunk 0 uncontended
    assert hooks.prefill_log[-1][0] == "uncontended"
    assert hooks.prefill_log[-1][2] == 1024, "uncontended chunk width must remain untouched"
    sched.run_until_idle()
    assert solo_read.phase == RequestPhase.FINISHED

    # (b) Fresh scheduler: chunk 0 with EMPTY EWMA sizes conservatively when a decoder is active
    # and estimated == executed chunk sizing!
    clock2 = _FakeClock()
    hooks2 = _ControllableHooks(clock2, prefill_s_per_1k=0.80, decode_s=0.010)
    sched2 = V3ContinuousScheduler(config=cfg, hooks=hooks2, clock=clock2)
    hooks2.suspended_solo = True
    hooks2.suspended_solo_unread = 0
    s0 = sched2.submit(V3RequestSpec(request_id="chunk0", prompt_ids=tuple(range(1024)), max_tokens=2))
    assert sched2._ewma_prefill_s_per_tok is None
    with sched2._lock:
        expected_chunk0 = sched2._active_decode_prefill_chunk_tokens_locked(1024, kv_len=0)
        est_s = sched2._estimate_prefill_chunk_s_locked(s0)
        rate0 = sched2._initial_prefill_s_per_tok_locked(kv_len=0)
    assert expected_chunk0 < 512, f"chunk 0 with empty EWMA must adapt below 512, got {expected_chunk0}"
    assert est_s == pytest.approx(expected_chunk0 * rate0)
    sched2.step()
    assert hooks2.prefill_log[-1][2] == expected_chunk0

    # (c) Preserve image-pad spans across adaptive cuts (never split a contiguous image span!).
    img_id = 999_999
    # Place a 20-token image span [40, 60) straddling the 48-token adaptive cut.
    prompt_with_img = tuple(
        img_id if 40 <= i < 60 else i for i in range(256)
    )
    s_img = sched2.submit(
        V3RequestSpec(
            request_id="img_req",
            prompt_ids=prompt_with_img,
            max_tokens=2,
            metadata={"image_token_id": img_id},
        )
    )
    sched2.record_external_decode(1.0)
    sched2.step()
    img_chunks = [c for c in hooks2.prefill_log if c[0] == "img_req"]
    assert img_chunks
    start_idx, take_len = img_chunks[0][1], img_chunks[0][2]
    cut_end = start_idx + take_len
    assert not (40 < cut_end < 60), f"image span [40, 60) was split at {cut_end}"
    assert cut_end == 40, f"expected cut cleanly before image span at 40, got {cut_end}"
    # Next chunk must consume the entire image span [40, 60) without splitting it either!
    sched2.record_external_decode(1.0)
    sched2.step()
    img_chunks = [c for c in hooks2.prefill_log if c[0] == "img_req"]
    assert img_chunks[-1][1] == 40
    assert img_chunks[-1][1] + img_chunks[-1][2] >= 60

    # (d) Prefix boundary alignment preserved under active decode (64 < M5 chunk0=128).
    clock3 = _FakeClock()
    hooks3 = _ControllableHooks(clock3, prefill_s_per_1k=0.20, decode_s=0.010)
    sched3 = V3ContinuousScheduler(config=cfg_m5, hooks=hooks3, clock=clock3)
    hooks3.suspended_solo = True
    hooks3.suspended_solo_unread = 0
    leader = sched3.submit(
        V3RequestSpec(
            request_id="leader",
            prompt_ids=tuple(range(300)),
            max_tokens=2,
            shared_prefix_tokens=64,
        )
    )
    sched3.step()
    assert hooks3.prefill_log[0][2] == 64, "prefix leader must align chunk onto shared_prefix_tokens=64"
    assert leader.prefix_published

    # (e) Overrun reporting (> 50 ms) + SSD / compile EWMA separation.
    clock4 = _FakeClock()
    call_idx = {"n": 0}

    def _custom_prefill(slot: V3Slot, token_budget: int, ctx: RoundContext) -> V3PrefillStepResult:
        call_idx["n"] += 1
        take = min(slot.remaining_prefill_tokens, token_budget)
        if call_idx["n"] == 1:
            # Fast compute (20 ms) + huge SSD IO (300 ms): must NOT poison EWMA, DOES report overrun!
            clock4.advance(0.320)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len),
                compute_elapsed_s=0.020,
                non_compute_elapsed_s=0.300,
            )
        if call_idx["n"] == 2:
            # One-shot Metal compile outlier: must NOT poison EWMA!
            clock4.advance(0.450)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len),
                is_compile_or_io_outlier=True,
            )
        # Normal compute: 20 ms
        clock4.advance(0.020)
        return V3PrefillStepResult(
            tokens_consumed=take,
            done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len),
            compute_elapsed_s=0.020,
        )

    hooks4 = _ControllableHooks(clock4, prefill_override_fn=_custom_prefill)
    sched4 = V3ContinuousScheduler(config=cfg, hooks=hooks4, clock=clock4)
    hooks4.suspended_solo = True
    hooks4.suspended_solo_unread = 0
    s_ov = sched4.submit(V3RequestSpec(request_id="ov", prompt_ids=tuple(range(1024)), max_tokens=2))
    sched4.step()  # call 1: 320 ms wall (20 ms compute + 300 ms SSD)
    rate_after_1 = sched4._ewma_prefill_s_per_tok
    assert rate_after_1 is not None and rate_after_1 < 0.001  # reflected 20 ms compute, not 320 ms SSD!
    assert sched4.stats.prefill_stall_overruns == 1
    assert sched4.stats.max_active_decode_prefill_chunk_s == pytest.approx(0.320)
    assert s_ov.metadata["v3_prefill_stall_overruns"] == 1

    sched4.record_external_decode(1.0)
    sched4.step()  # call 2: 450 ms compile outlier
    assert sched4._ewma_prefill_s_per_tok == pytest.approx(rate_after_1), "compile outlier must not poison EWMA"
    assert sched4.stats.prefill_stall_overruns == 2
    assert s_ov.metadata["v3_max_prefill_stall_s"] == pytest.approx(0.450)


# =====================================================================
# 3. Reverse peer_prefill_limit, failed debt, deadline & fast-track gate
# =====================================================================


def test_reverse_peer_prefill_limit_failed_debt_deadline_and_fast_track_gating() -> None:
    clock = _FakeClock()
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.80, decode_s=0.010)
    dev = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    cfg = V3SchedulerConfig(
        max_lanes=8,
        device_profile=dev,
        prefill_chunk_tokens=1024,
        active_decode_prefill_chunk_tokens=512,
        active_decode_target_stall_s=0.040,
        max_decode_pause_s=0.120,
        max_decode_debt_s=0.480,
        external_prefill_deadline_s=0.500,
        max_prefill_bypass_chunks=2,
        enable_cow_prefix=False,
    )
    adapter = V3ServerSchedulerAdapter(config=cfg, hooks=hooks, clock=clock)
    sched = adapter.scheduler

    # (a) peer_prefill_limit returns 0 when no runnable peer, shrinks with kv_len before EWMA,
    # and reflects record_external_prefill without repaying decode debt.
    assert adapter.peer_prefill_limit(kv_len=0) == 0
    dec = sched.submit(V3RequestSpec(request_id="dec", prompt_ids=tuple(range(16)), max_tokens=20))
    sched.step()  # dec prefill -> decode_ready
    lim_shallow = adapter.peer_prefill_limit(kv_len=0)
    lim_deep = adapter.peer_prefill_limit(kv_len=98_304)
    assert 16 <= lim_deep < lim_shallow <= 512

    # owner_prefill_spans consumes kv_len-aware peer_prefill_limit via RoundContext
    # (and preserves zero-arg callables!).
    ids_512 = list(range(512))
    ctx_kv = RoundContext(
        slot_id=1, generation=1, request_id="solo_owner", phase="prefill",
        prefill_len=512, prefill_done=0, request_width=512,
        peer_prefill_limit=adapter.peer_prefill_limit,
    )
    with round_context_scope(ctx_kv):
        spans = list(owner_prefill_spans([(0, 512)], ids_512, None, None))
    assert len(spans) >= 2
    assert spans[0][1] - spans[0][0] == lim_shallow

    ctx_zero = RoundContext(
        slot_id=1, generation=1, request_id="solo_owner2", phase="prefill",
        prefill_len=100, prefill_done=0, request_width=100,
        peer_prefill_limit=lambda: 32,
    )
    with round_context_scope(ctx_zero):
        spans_zero_arg = list(owner_prefill_spans([(0, 100)], list(range(100)), None, None))
    assert [e - s for s, e in spans_zero_arg] == [32, 32, 32, 4]

    # record_external_prefill seeds EWMA (0.8s/1K -> limit <= 48) and NEVER reduces _decode_due_s.
    with sched._lock:
        sched._decode_due_s = 0.250
    adapter.record_external_prefill(0.400, tokens=512)
    assert sched.decode_due_s == pytest.approx(0.250), "external prefill must never repay decode debt"
    assert adapter.peer_prefill_limit(kv_len=0) <= 48

    # (b) Failed prefill work STILL charges decode debt & reports overrun!
    clock_f = _FakeClock()

    def _boom_prefill(slot: V3Slot, token_budget: int, ctx: RoundContext) -> V3PrefillStepResult:
        clock_f.advance(0.095)
        raise RuntimeError("metal command buffer error")

    hooks_f = _ControllableHooks(clock_f, prefill_override_fn=_boom_prefill)
    sched_f = V3ContinuousScheduler(config=cfg, hooks=hooks_f, clock=clock_f)
    hooks_f.suspended_solo = True
    hooks_f.suspended_solo_unread = 0
    s_fail = sched_f.submit(V3RequestSpec(request_id="fail_pre", prompt_ids=tuple(range(256)), max_tokens=4))
    sched_f.step()
    assert s_fail.phase == RequestPhase.FAILED
    assert sched_f.decode_due_s == pytest.approx(0.095), "failed prefill work must still charge decode debt"
    assert sched_f.stats.prefill_stall_overruns == 1

    # (c) Uncapped debt (> max_decode_pause_s=0.120 up to max_decode_debt_s=0.480)
    # + finite external_prefill_deadline_s prevents eternal starvation if solo stalls.
    clock_d = _FakeClock()

    def _slow_800ms(slot: V3Slot, token_budget: int, ctx: RoundContext) -> V3PrefillStepResult:
        take = min(slot.remaining_prefill_tokens, token_budget)
        clock_d.advance(0.800)
        return V3PrefillStepResult(tokens_consumed=take, done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len))

    hooks_d = _ControllableHooks(clock_d, prefill_override_fn=_slow_800ms)
    sched_d = V3ContinuousScheduler(config=cfg, hooks=hooks_d, clock=clock_d)
    hooks_d.suspended_solo = True
    hooks_d.suspended_solo_unread = 0
    s_wait = sched_d.submit(V3RequestSpec(request_id="waiter", prompt_ids=tuple(range(512)), max_tokens=4))
    sched_d.step()  # runs 1 slow 800 ms chunk
    assert sched_d.decode_due_s == pytest.approx(0.480), "800ms chunk must charge >120ms up to max_decode_debt_s=0.480"
    done_after_1 = s_wait.prompt_tokens_done
    assert not sched_d.step(), "immediately after slow chunk, must return idle to solo"
    # Advance clock past external_prefill_deadline_s (0.500s) without solo repaying -> finite deadline grants 1 chunk!
    clock_d.advance(0.510)
    assert sched_d.step(), "finite external_prefill_deadline_s must unblock waiting prompt"
    assert s_wait.prompt_tokens_done > done_after_1

    # (d) FOREGROUND / warm_followup_hint flood CANNOT freeze active reasoning!
    clock_fg = _FakeClock()
    hooks_fg = _ControllableHooks(clock_fg, prefill_s_per_1k=0.80, decode_s=0.015)
    sched_fg = V3ContinuousScheduler(config=cfg, hooks=hooks_fg, clock=clock_fg)
    active_dec = sched_fg.submit(V3RequestSpec(request_id="reasoning", prompt_ids=tuple(range(64)), max_tokens=20))
    sched_fg.step()  # prefill reasoning -> decode_ready (also seeds EWMA to 0.8s/1K)
    assert active_dec.phase == RequestPhase.DECODE_READY

    # Submit a flood of 6 FOREGROUND + warm_followup_hint prompts at once.
    fg_slots = [
        sched_fg.submit(
            V3RequestSpec(
                request_id=f"fg_{i}",
                prompt_ids=tuple(range(48)),
                max_tokens=2,
                priority=RequestPriority.FOREGROUND,
                metadata={"tool_append": True},
            )
        )
        for i in range(6)
    ]
    # Run 12 steps: reasoning decoder MUST advance repeatedly (never frozen by FOREGROUND flood!).
    for _ in range(12):
        sched_fg.step()
    assert active_dec.tokens_generated >= 5, (
        f"active reasoning decoder was starved by FOREGROUND flood: only {active_dec.tokens_generated} tokens"
    )
    assert any(s.prefill_chunks_run > 0 for s in fg_slots)


# =====================================================================
# 4. Denial classes (HARD / STATIC_UNTIL_RELEASE / TRANSIENT_SOFT)
#    & starvation recovery with active decoder + suspended solo + empty
# =====================================================================


def test_denial_classes_transient_reprobe_and_starvation_recovery() -> None:
    clock = _FakeClock()
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.10, decode_s=0.010)
    allow_live = {"ok": True, "small_threshold": 0}

    def _guard(peak: int, slot: V3Slot) -> bool:
        if allow_live["ok"]:
            return True
        # Allow tiny peers below threshold (bounded useful bypass!) while denying big ones transiently.
        return allow_live["small_threshold"] > 0 and slot.prompt_len <= allow_live["small_threshold"]

    cap = Qwen4BatchCapacity(
        budget_bytes=2 * GIB,
        fixed_bytes=32 * MIB,
        bytes_per_row=4096,
        context_rows=65_536,
        growth_guard=_guard,
    )
    cfg = V3SchedulerConfig(
        max_lanes=6,
        total_kv_budget_bytes=2 * GIB,
        max_hol_bypass_count=2,
        pressure_handoff_timeout_s=0.50,
        enable_cow_prefix=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
    sched.qwen4_capacity = cap

    # (a) HARD denial on empty machine (impossible alone -> structured refusal immediately).
    hard_slot = sched.submit(
        V3RequestSpec(request_id="hard_big", prompt_ids=tuple(range(64)), max_tokens=4, explicit_memory_bytes=4 * GIB)
    )
    sched.step()
    assert hard_slot.phase == RequestPhase.FAILED
    assert hard_slot.denial_kind == AdmissionDenialKind.HARD
    assert isinstance(hard_slot.error, V3AdmissionRefusalError)
    assert hard_slot.error.detail["denial_kind"] == "hard"

    # (b) Active decoder running + TRANSIENT_SOFT denials + bounded useful bypass + SAME-EPOCH recovery.
    active = sched.submit(V3RequestSpec(request_id="active", prompt_ids=tuple(range(64)), max_tokens=100))
    sched.step()  # active -> DECODE_READY
    assert active.phase == RequestPhase.DECODE_READY

    # Trigger transient live pressure on big prompts while allowing tiny prompts (<= 32 tok).
    # Distinct prompts so soft1 and soft2 do not prefix-coalesce together.
    allow_live["ok"] = False
    allow_live["small_threshold"] = 32
    soft1 = sched.submit(V3RequestSpec(request_id="soft1", prompt_ids=tuple(range(1024)), max_tokens=4))
    soft2 = sched.submit(V3RequestSpec(request_id="soft2", prompt_ids=tuple(range(10_000, 11_024)), max_tokens=4))
    sched.step()  # initial evaluation: soft1 & soft2 classified as TRANSIENT_SOFT
    assert soft1.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
    assert soft2.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
    assert soft1.phase == RequestPhase.QUEUED
    assert soft2.phase == RequestPhase.QUEUED

    # Useful bypass: tiny peer behind soft1 & soft2 gets admitted immediately (kills 0.0 tok/s starvation!).
    # Keep max_tokens=40 so tiny stays alive and release_epoch stays constant!
    tiny = sched.submit(V3RequestSpec(request_id="tiny_bypass", prompt_ids=tuple(range(20_000, 20_016)), max_tokens=40))
    sched.step()
    assert tiny.phase in (RequestPhase.PREFILLING, RequestPhase.DECODE_READY)
    assert sched.stats.hol_bypasses >= 1
    epoch_before = sched._release_epoch

    # Advance past first backoff (50 ms): AT MOST 1 due TRANSIENT_SOFT slot retried per committed boundary!
    clock.advance(0.060)
    retries_before = sched.stats.transient_soft_retries
    sched.step()
    assert sched.stats.transient_soft_retries - retries_before == 1, "must retry at most 1 due TRANSIENT_SOFT slot per boundary"

    # Next boundary immediately: soft2 IS due while soft1 is backed off (100 ms), so soft2 gets retried!
    retries_before = sched.stats.transient_soft_retries
    sched.step()
    assert sched.stats.transient_soft_retries - retries_before == 1
    assert sched._release_epoch == epoch_before

    # Clear transient pressure WHILE active & tiny are STILL running (ZERO release epoch bump!):
    # Advance past soft1's 100ms backoff -> soft1 recovers on same-epoch transient reprobe!
    allow_live["ok"] = True
    clock.advance(0.110)
    sched.step()
    assert sched._release_epoch == epoch_before, "same-epoch transient recovery must not require a peer release"
    assert not active.is_terminal and not tiny.is_terminal
    assert soft1.phase in (RequestPhase.PREFILLING, RequestPhase.DECODE_READY)
    assert sched.stats.pressure_admission_recoveries >= 1

    # Next committed boundary: soft2 is already due (100ms elapsed) and recovers too!
    sched.step()
    assert sched._release_epoch == epoch_before
    assert soft2.phase in (RequestPhase.PREFILLING, RequestPhase.DECODE_READY)
    sched.run_until_idle()
    assert soft1.phase == RequestPhase.FINISHED and soft2.phase == RequestPhase.FINISHED

    # (c) STATIC_UNTIL_RELEASE classification (over_budget while peer active -> no transient retry churn).
    sched_st = V3ContinuousScheduler(
        config=V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=200, kv_bytes_per_token=1, enable_cow_prefix=False),
        hooks=hooks,
        clock=clock,
    )
    a1 = sched_st.submit(V3RequestSpec(request_id="a1", prompt_ids=tuple(range(100)), max_tokens=10))
    a2 = sched_st.submit(V3RequestSpec(request_id="a2", prompt_ids=tuple(range(120)), max_tokens=10))
    sched_st.step()  # a1 admitted (110 bytes), a2 needs 130 > 90 remaining -> STATIC_UNTIL_RELEASE
    assert a2.phase == RequestPhase.QUEUED
    assert a2.denial_kind == AdmissionDenialKind.STATIC_UNTIL_RELEASE
    clock.advance(1.0)
    sched_st.step()
    assert sched_st.stats.transient_soft_retries == 0
    sched_st.run_until_idle()
    assert a1.phase == RequestPhase.FINISHED and a2.phase == RequestPhase.FINISHED

    # (d) TRANSIENT_SOFT recovery while SUSPENDED SOLO runs (no active V3 peers!).
    clock_solo = _FakeClock()
    solo_allow = {"ok": False}
    cap_solo = Qwen4BatchCapacity(
        budget_bytes=2 * GIB,
        fixed_bytes=32 * MIB,
        bytes_per_row=4096,
        context_rows=65_536,
        growth_guard=lambda peak, slot: solo_allow["ok"],
    )
    hooks_solo = _ControllableHooks(clock_solo, prefill_s_per_1k=0.10, decode_s=0.010)
    hooks_solo.suspended_solo = True
    hooks_solo.suspended_solo_rows = 2048
    hooks_solo.suspended_solo_unread = 0
    sched_solo = V3ContinuousScheduler(config=cfg, hooks=hooks_solo, clock=clock_solo)
    sched_solo.qwen4_capacity = cap_solo
    w_solo = sched_solo.submit(V3RequestSpec(request_id="w_solo", prompt_ids=tuple(range(128)), max_tokens=2))
    sched_solo.step()
    assert w_solo.phase == RequestPhase.QUEUED
    assert w_solo.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT

    # Pressure clears while solo is STILL suspended -> recovers on backoff retry WITHOUT waiting for solo exit!
    solo_allow["ok"] = True
    clock_solo.advance(0.060)
    sched_solo.step()
    assert hooks_solo.suspended_solo is True
    assert w_solo.phase in (RequestPhase.PREFILLING, RequestPhase.DECODE_READY)
    assert sched_solo.stats.transient_soft_retries == 1
    assert sched_solo.stats.pressure_admission_recoveries == 1

    # (e) Empty-machine soft-pressure recovery preserved!
    clock_emp = _FakeClock()
    emp_allow = {"ok": False}
    cap_emp = Qwen4BatchCapacity(
        budget_bytes=2 * GIB,
        fixed_bytes=32 * MIB,
        bytes_per_row=4096,
        context_rows=65_536,
        growth_guard=lambda peak, slot: emp_allow["ok"],
    )
    hooks_emp = _ControllableHooks(clock_emp)
    sched_emp = V3ContinuousScheduler(config=cfg, hooks=hooks_emp, clock=clock_emp)
    sched_emp.qwen4_capacity = cap_emp
    w_emp = sched_emp.submit(V3RequestSpec(request_id="w_emp", prompt_ids=tuple(range(128)), max_tokens=2))
    sched_emp.step()
    assert w_emp.phase == RequestPhase.QUEUED
    assert w_emp.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
    delay = sched_emp.next_pressure_retry_delay_s()
    assert delay is not None and 0.0 < delay <= 0.10
    emp_allow["ok"] = True
    clock_emp.advance(delay + 0.005)
    sched_emp.step()
    assert w_emp.phase in (RequestPhase.PREFILLING, RequestPhase.DECODE_READY)
    assert sched_emp.stats.pressure_admission_recoveries == 1


# =====================================================================
# 5. other_waiting_only_session_ids strict exclusion contract
# =====================================================================


def test_other_waiting_only_session_ids_strict_exclusions() -> None:
    clock = _FakeClock()
    hooks = _ControllableHooks(clock)
    adapter = V3ServerSchedulerAdapter(
        config=V3SchedulerConfig(max_lanes=1, enable_cow_prefix=False),
        hooks=hooks,
        clock=clock,
    )
    sched = adapter.scheduler

    # Populate every queue/state to test strict exclusion rules!
    hooks.suspended_solo_session_id = "sess_solo_single"
    hooks.suspended_solo_session_ids = lambda: ("sess_solo_multi",)

    def _mk(req_id: str, slot_id: int, metadata: dict[str, Any]) -> V3Slot:
        return V3Slot(
            slot_id=slot_id,
            request_id=req_id,
            prompt_ids=(1,),
            max_tokens=1,
            verify_width=1,
            priority=RequestPriority.NORMAL,
            cohort_key=None,
            execution_profile_digest="test",
            compute_mode=ComputeMode.LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            bank_schema_version=1,
            rng=RngCounter(seed=1, position=0, draw=0),
            cancel_event=threading.Event(),
            submitted_s=clock.t,
            metadata=metadata,
        )

    with sched._lock:
        s_wait_a = _mk("wa", -1, {"session_id": "sess_wait_only_a"})
        s_wait_b = _mk("wb", -1, {"generation_kwargs": {"session_id": "sess_wait_only_b"}})
        s_wait_cand = _mk("wc", -1, {"session_id": "sess_candidate"})
        s_wait_cancelled = _mk("wcan", -1, {"session_id": "sess_cancelled"})
        s_wait_cancelled.cancel_event.set()
        s_wait_also_active = _mk("wact", -1, {"session_id": "sess_active"})
        s_wait_also_draining = _mk("wdrn", -1, {"session_id": "sess_draining"})
        s_wait_also_post = _mk("wpost", -1, {"session_id": "sess_postcommit"})
        s_wait_also_rel = _mk("wrel", -1, {"session_id": "sess_pending_rel"})
        s_wait_also_solo1 = _mk("ws1", -1, {"session_id": "sess_solo_single"})
        s_wait_also_solo2 = _mk("ws2", -1, {"session_id": "sess_solo_multi"})
        s_pfx_wait = _mk("wpfx", -1, {"session_id": "sess_prefix_waiting"})

        for sl in (
            s_wait_a, s_wait_b, s_wait_cand, s_wait_cancelled,
            s_wait_also_active, s_wait_also_draining, s_wait_also_post,
            s_wait_also_rel, s_wait_also_solo1, s_wait_also_solo2,
        ):
            sched._waiting.append(sl)
        sched._prefix_waiting["wpfx"] = s_pfx_wait

        sched._active["act1"] = _mk("act1", 1, {"session_id": "sess_active"})
        sched._draining = _mk("drn1", 2, {"session_id": "sess_draining"})
        sched._postcommit.append(_mk("post1", 3, {"session_id": "sess_postcommit"}))
        sched._pending_slot_releases.append(_mk("rel1", 4, {"session_id": "sess_pending_rel"}))

    res = adapter.other_waiting_only_session_ids(exclude_session_id="sess_candidate")
    assert res == frozenset({"sess_wait_only_a", "sess_wait_only_b", "sess_prefix_waiting"})
    # Without exclude_session_id, candidate is included while live/solo/cancelled stay strictly excluded.
    res_all = sched.other_waiting_only_session_ids()
    assert res_all == frozenset({"sess_wait_only_a", "sess_wait_only_b", "sess_prefix_waiting", "sess_candidate"})


# =====================================================================
# 6. Settled-work progress_heartbeat.tick() (zero forged ticks!)
# =====================================================================


def test_progress_heartbeat_ticks_strictly_on_settled_work(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = {"count": 0}
    orig_tick = progress_heartbeat.tick

    def _spy_tick() -> None:
        ticks["count"] += 1
        orig_tick()

    monkeypatch.setattr(progress_heartbeat, "tick", _spy_tick)

    clock = _FakeClock()
    mode = {"prefill": "noop", "decode": "noop", "postcommit": "ok"}

    def _prefill_fn(slot: V3Slot, token_budget: int, ctx: RoundContext) -> V3PrefillStepResult:
        if mode["prefill"] == "fail":
            raise RuntimeError("prefill failed")
        if mode["prefill"] == "noop":
            return V3PrefillStepResult(tokens_consumed=0, done_prefill=False, first_token_emitted=False)
        take = min(slot.remaining_prefill_tokens, token_budget)
        return V3PrefillStepResult(tokens_consumed=take, done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len))

    def _decode_fn(mb: MicrobatchPlan, ctxs: tuple[RoundContext, ...]) -> list[V3DecodeStepResult]:
        if mode["decode"] == "fail":
            raise RuntimeError("decode failed")
        if mode["decode"] == "noop":
            return [V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=0, finished=False) for s in mb.slots]
        return [
            V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=1, emitted_token_ids=(7,), finished=True, stop_reason=StopReason.EOS)
            for s in mb.slots
        ]

    def _post_fn(slot: V3Slot, ctx: RoundContext) -> None:
        if mode["postcommit"] == "fail":
            raise RuntimeError("postcommit failed")

    hooks = _ControllableHooks(
        clock,
        prefill_override_fn=_prefill_fn,
        decode_override_fn=_decode_fn,
        postcommit_override_fn=_post_fn,
    )
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=4, enable_cow_prefix=False), hooks=hooks, clock=clock)

    # Idle step -> 0 ticks!
    assert not sched.step()
    assert ticks["count"] == 0

    # No-op prefill (0 tokens consumed) -> 0 ticks!
    s1 = sched.submit(V3RequestSpec(request_id="s1", prompt_ids=tuple(range(16)), max_tokens=2))
    sched.step()
    assert ticks["count"] == 0

    # Real settled prefill -> +1 tick!
    mode["prefill"] = "ok"
    sched.step()
    assert ticks["count"] == 1
    assert s1.phase == RequestPhase.DECODE_READY

    # No-op decode (0 tokens) -> 0 ticks!
    sched.step()
    assert ticks["count"] == 1

    # Real settled decode + piggybacked settled postcommit -> +2 ticks!
    mode["decode"] = "ok"
    sched.step()
    assert ticks["count"] == 3
    assert s1.phase == RequestPhase.FINISHED

    # Failed prefill -> 0 ticks!
    mode["prefill"] = "fail"
    s_fail = sched.submit(V3RequestSpec(request_id="s_fail", prompt_ids=tuple(range(16)), max_tokens=2))
    sched.step()
    assert s_fail.phase == RequestPhase.FAILED
    assert ticks["count"] == 3

    # ModelWorkScheduler: zero forged ticks on v3.scheduler idle pumps or failed items;
    # genuine non-v3 succeeded items still tick!
    ms = ModelWorkScheduler()
    try:
        before = ticks["count"]
        # Idle / stalled v3.scheduler pump -> 0 ticks!
        ms.submit_foreground(lambda: None, batch_key="v3.scheduler").result(timeout=2.0)
        ms.submit_foreground(lambda: None, batch_key="v3.scheduler.shutdown").result(timeout=2.0)
        assert ticks["count"] == before, "ModelWorkScheduler must not forge ticks on v3.scheduler pumps"

        # Failed ordinary foreground item -> 0 ticks!
        def _fail_item() -> None:
            raise ValueError("boom")

        with pytest.raises(ValueError):
            ms.submit_foreground(_fail_item, batch_key="solo.step").result(timeout=2.0)
        assert ticks["count"] == before, "ModelWorkScheduler must not forge ticks on failed items"

        # Succeeded ordinary foreground item -> +1 tick!
        ms.submit_foreground(lambda: 42, batch_key="solo.step").result(timeout=2.0)
        assert ticks["count"] == before + 1
    finally:
        ms.shutdown()


# =====================================================================
# 7. Explicit memory stop (StopReason.MEMORY_STOP + 507/stream metadata)
# =====================================================================


def test_qwen4_cache_growth_refused_emits_explicit_memory_stop() -> None:
    # Verify C++ ABI header stays in exact lockstep with Python StopReason.MEMORY_STOP = 9.
    abi_text = (Path(__file__).resolve().parents[1] / "native" / "engine" / "v3_abi.h").read_text(encoding="utf-8")
    assert "kMemoryStop = 9" in abi_text
    assert int(StopReason.MEMORY_STOP) == 9

    clock = _FakeClock()
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.05, decode_s=0.005)
    # Allow initial admission + small growth, then deny any growth past 256 rows for the large slot.
    refuse_growth = {"active": False}

    def _guard(peak: int, slot: V3Slot) -> bool:
        if not refuse_growth["active"]:
            return True
        return slot.request_id == "survivor" and slot.reserved_tokens <= QWEN4_GROWTH_ROWS

    cap = Qwen4BatchCapacity(
        budget_bytes=512 * MIB,
        fixed_bytes=16 * MIB,
        bytes_per_row=4096,
        context_rows=65_536,
        growth_guard=_guard,
    )
    cfg = V3SchedulerConfig(
        max_lanes=4,
        prefill_chunk_tokens=4096,
        active_decode_prefill_chunk_tokens=4096,
        active_decode_target_stall_s=0.0,
        total_kv_budget_bytes=512 * MIB,
        enable_cow_prefix=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
    sched.qwen4_capacity = cap

    # Case A: Post-tokens memory stop (victim emitted tokens, then growth refused -> stream error metadata).
    victim = sched.submit(V3RequestSpec(request_id="victim_post", prompt_ids=tuple(range(QWEN4_GROWTH_ROWS - 4)), max_tokens=20))
    survivor = sched.submit(V3RequestSpec(request_id="survivor", prompt_ids=tuple(range(64)), max_tokens=10))
    sched.step()  # prefill survivor (SRPT)
    sched.step()  # decode survivor
    sched.step()  # prefill victim
    # Advance until victim has emitted tokens and needs growth past 4096 rows!
    for _ in range(12):
        if victim.tokens_generated > 0 and victim.needs_growth:
            break
        sched.step()
    assert victim.tokens_generated > 0
    assert victim.needs_growth
    refuse_growth["active"] = True
    sched.run_until_idle()

    assert victim.phase == RequestPhase.FINISHED
    assert victim.stop_reason == StopReason.MEMORY_STOP
    assert victim.stop_reason != StopReason.MAX_TOKENS
    assert victim.stop_reason != StopReason.EOS
    ms_meta = victim.metadata["memory_stop"]
    assert ms_meta["reason"] == "qwen4_cache_growth_refused"
    assert ms_meta["error_code"] == "insufficient_memory"
    assert ms_meta["http_status"] == 507
    assert ms_meta["explicit_error"] is True
    assert ms_meta["pre_headers"] is False
    assert ms_meta["tokens_emitted"] == victim.tokens_generated
    assert ms_meta["completion_tokens"] == victim.tokens_generated
    assert ms_meta["requested_tokens"] == 20
    assert "victim_post" in hooks.postcommit_log, "postcommit must run so slot KV state is freed"
    assert survivor.phase == RequestPhase.FINISHED and survivor.stop_reason == StopReason.MAX_TOKENS
    assert sched.stats.memory_stops == 1

    # Case B: Pre-headers memory stop (0 tokens emitted -> pre_headers=True -> HTTP 507).
    refuse_growth["active"] = False
    pre_victim = sched.submit(V3RequestSpec(request_id="victim_pre", prompt_ids=tuple(range(QWEN4_GROWTH_ROWS - 2)), max_tokens=10))
    sched.step()  # prefill pre_victim (4094 + verify_width 1 + 1 = 4096 reserved)
    pre_victim.verify_width = 4  # 4094 + 4 = 4098 > 4096 reserved -> needs_growth with 0 tokens emitted!
    assert pre_victim.tokens_generated == 0 and pre_victim.needs_growth
    refuse_growth["active"] = True
    sched.run_until_idle()
    assert pre_victim.stop_reason == StopReason.MEMORY_STOP
    assert pre_victim.metadata["memory_stop"]["pre_headers"] is True
    assert pre_victim.metadata["memory_stop"]["http_status"] == 507
    assert pre_victim.metadata["memory_stop"]["tokens_emitted"] == 0
    assert sched.stats.memory_stops == 2


# =====================================================================
# 8. Rolling capacity fixed deductions, explicit limits & 24+ clients
# =====================================================================


def test_rolling_capacity_fixed_commitments_explicit_limits_and_24_clients() -> None:
    # Realistic Qwen4-35B-A3B QSA profile (473 MB block drafter, 2.384 GiB PLE pin).
    bd_bytes = 473 * MIB
    ple_bytes = int(2.384 * GIB)
    qsa_profile: dict[str, Any] = {
        "model_type": "qwen4_moe",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_budget": 1024,
        "fused_qsa_sparse_flash": True,
        "block_drafter_bytes": bd_bytes,
    }
    weights_bytes = 22 * GIB

    # Base without block drafter or PLE pin
    dummy_hooks = _ControllableHooks(_FakeClock())
    qsa_no_bd = dict(qsa_profile, block_drafter_bytes=0)
    adapter_base = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=qsa_no_bd,
        context_len=32_768,
        model_weights_bytes=weights_bytes,
        hooks=dummy_hooks,
        enable_cow_prefix=True,  # must stay False on QSA/Qwen4!
    )
    adapter_bd = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=qsa_profile,
        context_len=32_768,
        model_weights_bytes=weights_bytes,
        hooks=dummy_hooks,
        block_drafter_bytes=bd_bytes,  # also present on profile -> MUST deduct ONCE, never twice!
        enable_cow_prefix=True,
    )
    adapter_bd_ple = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=qsa_profile,
        context_len=32_768,
        model_weights_bytes=weights_bytes,
        hooks=dummy_hooks,
        block_drafter_bytes=bd_bytes,
        ple_pinned_metadata_bytes=ple_bytes,
        enable_cow_prefix=True,
    )

    assert adapter_base.config.enable_cow_prefix is False, "enable_cow_prefix must remain False on Qwen4/QSA"
    assert adapter_bd.config.enable_cow_prefix is False
    assert adapter_bd.config.block_drafter_bytes == bd_bytes
    assert adapter_bd_ple.config.ple_pinned_metadata_bytes == ple_bytes
    assert adapter_base.config.total_kv_budget_bytes is not None
    assert adapter_bd.config.total_kv_budget_bytes is not None
    assert adapter_bd_ple.config.total_kv_budget_bytes is not None

    # Exact ONCE deduction (within transient peak delta of 0 when lanes match).
    if adapter_base.config.max_lanes == adapter_bd.config.max_lanes:
        assert adapter_base.config.total_kv_budget_bytes - adapter_bd.config.total_kv_budget_bytes == bd_bytes
    if adapter_bd.config.max_lanes == adapter_bd_ple.config.max_lanes:
        assert adapter_bd.config.total_kv_budget_bytes - adapter_bd_ple.config.total_kv_budget_bytes == ple_bytes

    # Explicit memory_limit_bytes (both higher 105 GiB and lower 48 GiB) & headless_max propagation,
    # clamping cleanly to hard physical OS headroom floors (112 GiB on 128 GiB, 12 GiB on 16 GiB).
    adapter_low = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=qsa_profile,
        context_len=32_768,
        model_weights_bytes=weights_bytes,
        hooks=dummy_hooks,
        memory_limit_bytes=48 * GIB,
    )
    adapter_high = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=qsa_profile,
        context_len=32_768,
        model_weights_bytes=weights_bytes,
        hooks=dummy_hooks,
        memory_limit_bytes=105 * GIB,
    )
    adapter_over_floor = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=qsa_profile,
        context_len=32_768,
        model_weights_bytes=weights_bytes,
        hooks=dummy_hooks,
        memory_limit_bytes=126 * GIB,
    )
    adapter_headless = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=qsa_profile,
        context_len=32_768,
        model_weights_bytes=weights_bytes,
        hooks=dummy_hooks,
        headless_max=True,
    )
    assert adapter_low.config.admission_budget is not None
    assert adapter_high.config.admission_budget is not None
    assert adapter_over_floor.config.admission_budget is not None
    assert adapter_headless.config.admission_budget is not None
    assert adapter_low.config.admission_budget.usable_engine_bytes == 48 * GIB
    assert adapter_high.config.admission_budget.usable_engine_bytes == 105 * GIB
    assert adapter_over_floor.config.admission_budget.usable_engine_bytes <= 112 * GIB
    assert adapter_headless.config.headless_max is True
    assert adapter_headless.config.admission_budget.usable_engine_bytes > adapter_bd.config.admission_budget.usable_engine_bytes

    # Small-Mac OS floor respected even with huge explicit memory_limit_bytes.
    adapter_16g = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=16,
        model_profile=qsa_no_bd,
        context_len=4096,
        model_weights_bytes=6 * GIB,
        hooks=dummy_hooks,
        memory_limit_bytes=15 * GIB,
    )
    assert adapter_16g.config.admission_budget is not None
    assert adapter_16g.config.admission_budget.usable_engine_bytes <= 12 * GIB

    # 24+ submitted clients smoothly served while executing microbatches stay <= 16!
    clock = _FakeClock()
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.10, decode_s=0.008)
    pressure_calls = {"n": 0}

    def _transient_spike_guard(peak: int, slot: V3Slot) -> bool:
        pressure_calls["n"] += 1
        # Inject brief transient soft pressure on early admissions to exercise recovery at 24 clients!
        return not (3 <= pressure_calls["n"] <= 6)

    cap = Qwen4BatchCapacity(
        budget_bytes=32 * GIB,
        fixed_bytes=32 * MIB,
        bytes_per_row=4096,
        context_rows=65_536,
        growth_guard=_transient_spike_guard,
    )
    cfg24 = V3SchedulerConfig(
        max_lanes=MAX_CONCURRENT_LANES,
        max_rows_per_microbatch=MAX_CONCURRENT_LANES,
        total_kv_budget_bytes=32 * GIB,
        enable_cow_prefix=False,
    )
    sched24 = V3ContinuousScheduler(config=cfg24, hooks=hooks, clock=clock)
    sched24.qwen4_capacity = cap
    slots = [
        sched24.submit(V3RequestSpec(request_id=f"c{i}", prompt_ids=tuple(range(64 + (i % 4) * 32)), max_tokens=6))
        for i in range(28)
    ]
    steps = 0
    while sched24.has_pending_work() and steps < 2000:
        steps += 1
        if not sched24.step():
            clock.advance(0.060)
    assert all(s.phase == RequestPhase.FINISHED for s in slots)
    assert sched24.stats.completed == 28
    assert sched24.stats.failed == 0 and sched24.stats.refused == 0
    assert sched24.stats.peak_active_lanes <= 16
    assert sched24.stats.peak_microbatch_rows <= 16
    assert all(batch_size <= 16 for _, batch_size, _ in hooks.decode_log)
