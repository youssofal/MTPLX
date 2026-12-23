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


def test_rolling_capacity_fixed_commitments_explicit_limits_and_24_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep default-wired assertions independent of this host's iogpu.wired_limit_mb.
    monkeypatch.setattr("mtplx.memory_plan.detect_iogpu_wired_limit_bytes", lambda: None)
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
        enable_cow_prefix=True,  # v3.2.1: paged sparse QSA + Qwen4PagedCapacity active on QSA/Qwen4!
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

    assert adapter_base.config.enable_cow_prefix is True, "v3.2.1 enables page-backed COW on Qwen4/QSA"
    assert adapter_bd.config.enable_cow_prefix is True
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

    # 24+ submitted clients smoothly served while executing microbatches stay <= MAX_CONCURRENT_LANES (24)!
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
    assert sched24.stats.peak_active_lanes <= MAX_CONCURRENT_LANES
    assert sched24.stats.peak_microbatch_rows <= MAX_CONCURRENT_LANES
    assert all(batch_size <= MAX_CONCURRENT_LANES for _, batch_size, _ in hooks.decode_log)


# =====================================================================
# 9. Review R1 P1 regressions (all 4 deterministic CPU reproductions)
# =====================================================================


def test_r1_p1_unified_soft_retry_idle_to_busy_aged_bypass_release_cap_and_solo_growth() -> None:
    # (a) Idle -> busy transition preserves soft retry for a denied 4,096-tok prompt.
    clock_a = _FakeClock(start=0.0)
    hooks_a = _ControllableHooks(clock_a, prefill_s_per_1k=0.05, decode_s=0.010)
    guard_calls_a: list[str] = []

    def _guard_a(peak: int, slot: V3Slot) -> bool:
        del peak
        guard_calls_a.append(slot.request_id)
        if slot.request_id == "large" and guard_calls_a.count("large") == 1:
            return False
        return True

    cap_a = Qwen4BatchCapacity(
        budget_bytes=2 * GIB, fixed_bytes=32 * MIB, bytes_per_row=4096, context_rows=65_536, growth_guard=_guard_a,
    )
    cfg_a = V3SchedulerConfig(
        max_lanes=4, total_kv_budget_bytes=2 * GIB, pressure_handoff_timeout_s=1.0, enable_cow_prefix=False,
    )
    sched_a = V3ContinuousScheduler(config=cfg_a, hooks=hooks_a, clock=clock_a)
    sched_a.qwen4_capacity = cap_a

    large = sched_a.submit(V3RequestSpec(request_id="large", prompt_ids=tuple(range(4096)), max_tokens=4))
    small = sched_a.submit(V3RequestSpec(request_id="small", prompt_ids=tuple(range(50_000, 50_016)), max_tokens=1000))
    sched_a.step()  # large denied once on empty machine, small admitted (idle -> busy!)
    assert large.phase == RequestPhase.QUEUED
    assert large.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
    assert small.phase in (RequestPhase.PREFILLING, RequestPhase.DECODE_READY)
    epoch_a = sched_a._release_epoch

    for _ in range(40):
        sched_a.step()
        if large.prompt_tokens_done == 4096:
            break
    assert not small.is_terminal and small.tokens_generated < 40
    assert sched_a._release_epoch == epoch_a, "large must recover in the same release epoch"
    assert guard_calls_a.count("large") == 2, f"expected initial + 1 retry guard call, got {guard_calls_a.count('large')}"
    assert large.prompt_tokens_done == 4096
    assert sched_a.stats.transient_soft_retries >= 1
    assert sched_a.stats.pressure_admission_recoveries >= 1

    # (b) Aged queue (> 5 s): bounded useful bypass unblocks fundable equal-priority peer
    # while capping concurrent aged-bypass peers to at most 1 so oldest head isn't starved.
    clock_b = _FakeClock(start=0.0)
    hooks_b = _ControllableHooks(clock_b, prefill_s_per_1k=0.05, decode_s=0.010)
    allow_b = {"r1": False, "r2": False, "r3": True}

    def _guard_b(peak: int, slot: V3Slot) -> bool:
        del peak
        if slot.request_id == "active":
            return True
        if slot.request_id == "r2" and clock_b.t >= 5.1:
            return True
        return allow_b.get(slot.request_id, False)

    cap_b = Qwen4BatchCapacity(
        budget_bytes=2 * GIB, fixed_bytes=32 * MIB, bytes_per_row=4096, context_rows=65_536, growth_guard=_guard_b,
    )
    cfg_b = V3SchedulerConfig(
        max_lanes=6, total_kv_budget_bytes=2 * GIB, starvation_threshold_s=5.0, enable_cow_prefix=False,
    )
    sched_b = V3ContinuousScheduler(config=cfg_b, hooks=hooks_b, clock=clock_b)
    sched_b.qwen4_capacity = cap_b

    active_b = sched_b.submit(V3RequestSpec(request_id="active", prompt_ids=tuple(range(64)), max_tokens=2000))
    sched_b.step()  # active -> DECODE_READY
    assert active_b.phase == RequestPhase.DECODE_READY

    r1 = sched_b.submit(V3RequestSpec(request_id="r1", prompt_ids=tuple(range(1_000, 1_128)), max_tokens=4))
    r2 = sched_b.submit(V3RequestSpec(request_id="r2", prompt_ids=tuple(range(2_000, 2_128)), max_tokens=40))
    while clock_b.t < 5.15:
        sched_b.step()
    assert r1.phase == RequestPhase.QUEUED and r2.phase == RequestPhase.QUEUED

    # Past 5.1 s: r2 becomes fundable and MUST be admitted via bounded useful bypass (not stranded at 10 s!).
    while clock_b.t < 6.0 and r2.phase == RequestPhase.QUEUED:
        sched_b.step()
    assert r2.phase in (RequestPhase.PREFILLING, RequestPhase.DECODE_READY), (
        f"equal-priority fundable peer r2 was starved past 5s (t={clock_b.t:.2f}s)"
    )

    # While r2 is active as the 1 aged-bypass peer, a third equal-priority peer r3 stays bounded in queue.
    r3 = sched_b.submit(V3RequestSpec(request_id="r3", prompt_ids=tuple(range(3_000, 3_128)), max_tokens=4))
    sched_b.step()
    assert r3.phase == RequestPhase.QUEUED, "at most 1 active aged-bypass peer may bypass an aged head at a time"

    # Once r2 finishes and r1 becomes fundable, r1 gets admitted ahead of r3!
    allow_b["r1"] = True
    while not r2.is_terminal:
        sched_b.step()
    for _ in range(80):
        sched_b.step()
        if r1.admitted_s is not None and r3.admitted_s is not None:
            break
    assert r1.admitted_s is not None and r3.admitted_s is not None
    assert r1.admitted_s <= r3.admitted_s

    # (c) Release boundary with 24 waiting readers: NEVER blast all 24 guard probes on release!
    clock_c = _FakeClock(start=0.0)
    hooks_c = _ControllableHooks(clock_c, prefill_s_per_1k=0.02, decode_s=0.010)
    guard_calls_c: list[str] = []
    deny_waiters = {"on": False}

    def _guard_c(peak: int, slot: V3Slot) -> bool:
        del peak
        guard_calls_c.append(slot.request_id)
        if deny_waiters["on"] and slot.request_id.startswith("w_"):
            return False
        return True

    cap_c = Qwen4BatchCapacity(
        budget_bytes=2 * GIB, fixed_bytes=32 * MIB, bytes_per_row=4096, context_rows=65_536, growth_guard=_guard_c,
    )
    cfg_c = V3SchedulerConfig(
        max_lanes=6, total_kv_budget_bytes=2 * GIB, enable_cow_prefix=False, enable_prefix_coalescing=False,
    )
    sched_c = V3ContinuousScheduler(config=cfg_c, hooks=hooks_c, clock=clock_c)
    sched_c.qwen4_capacity = cap_c

    long_dec = sched_c.submit(V3RequestSpec(request_id="long_dec", prompt_ids=tuple(range(32)), max_tokens=200))
    short_dec = sched_c.submit(V3RequestSpec(request_id="short_dec", prompt_ids=tuple(range(100, 132)), max_tokens=1))
    while long_dec.phase != RequestPhase.DECODE_READY or short_dec.phase != RequestPhase.DECODE_READY:
        sched_c.step()

    deny_waiters["on"] = True
    waiters_24 = [
        sched_c.submit(V3RequestSpec(request_id=f"w_{i}", prompt_ids=tuple(range(10_000 + i * 200, 10_000 + i * 200 + 64)), max_tokens=2))
        for i in range(24)
    ]
    epoch_before_rel = sched_c._release_epoch
    sched_c.step()  # initial classification of all 24 + short_dec decodes 1 token & releases!
    assert short_dec.phase == RequestPhase.FINISHED
    assert sched_c._release_epoch > epoch_before_rel
    assert all(w.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT for w in waiters_24)

    # Next step 10 ms later (across release boundary, BEFORE 50 ms backoff): 0 guard probes (<= 1)!
    guard_calls_c.clear()
    sched_c.step()
    assert len(guard_calls_c) == 0, f"release boundary blasted {len(guard_calls_c)} guard calls before 50ms backoff"

    # Once 50 ms backoff elapses across the release epoch: AT MOST 1 guard probe per boundary!
    clock_c.advance(0.050)
    for _ in range(4):
        guard_calls_c.clear()
        retries_before = sched_c.stats.transient_soft_retries
        sched_c.step()
        assert len(guard_calls_c) <= 1, f"expected <= 1 guard probe per boundary, got {len(guard_calls_c)}"
        assert sched_c.stats.transient_soft_retries - retries_before == len(guard_calls_c)

    # (d) Already decoding under a solo owner: soft-blocked decode growth recovers on backoff
    # AND shares the 1-due-probe-per-boundary allowance with queued TRANSIENT_SOFT waiters.
    clock_d = _FakeClock(start=0.0)
    hooks_d = _ControllableHooks(clock_d, prefill_s_per_1k=0.01, decode_s=0.005, tokens_per_decode=1)
    hooks_d.suspended_solo = True
    hooks_d.suspended_solo_rows = 4096
    hooks_d.suspended_solo_unread = 0
    growth_denials_d = {"reader_growth": 0}
    guard_log_d: list[tuple[float, str]] = []

    def _guard_d(peak: int, slot: V3Slot) -> bool:
        del peak
        guard_log_d.append((round(clock_d.t, 4), slot.request_id))
        if slot.request_id == "queued_soft":
            return False
        if slot.request_id == "reader" and slot.tokens_generated == 4 and growth_denials_d["reader_growth"] == 0:
            growth_denials_d["reader_growth"] += 1
            return False
        return True

    cap_d = Qwen4BatchCapacity(
        budget_bytes=2 * GIB, fixed_bytes=32 * MIB, bytes_per_row=4096, context_rows=65_536, growth_guard=_guard_d,
    )
    cfg_d = V3SchedulerConfig(
        max_lanes=4, total_kv_budget_bytes=2 * GIB, prefill_chunk_tokens=4096,
        active_decode_prefill_chunk_tokens=4096, active_decode_target_stall_s=0.0,
        enable_cow_prefix=False, enable_prefix_coalescing=False,
    )
    sched_d = V3ContinuousScheduler(config=cfg_d, hooks=hooks_d, clock=clock_d)
    sched_d.qwen4_capacity = cap_d

    reader = sched_d.submit(V3RequestSpec(request_id="reader", prompt_ids=tuple(range(4092)), max_tokens=10, verify_width=1))
    # Prefill and emit 4 tokens while solo owner runs.
    while reader.tokens_generated < 4:
        clock_d.advance(0.018)
        sched_d.record_external_decode(0.018)
        sched_d.step()
    assert reader.tokens_generated == 4 and reader.needs_growth

    # Also queue a TRANSIENT_SOFT waiter so both growth & waiter contend for the 1-probe allowance.
    q_soft = sched_d.submit(V3RequestSpec(request_id="queued_soft", prompt_ids=tuple(range(64)), max_tokens=2))
    clock_d.advance(0.018)
    sched_d.record_external_decode(0.018)
    sched_d.step()  # initial denial for queued_soft AND first growth denial for reader at 4 tokens!
    assert q_soft.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
    assert reader.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
    assert reader.tokens_generated == 4

    # Run bounded settled 18 ms solo turns: each boundary uses <= 1 guard probe and reader
    # recovers token 5 within ~54 ms WITHOUT waiting for solo exit!
    for _ in range(10):
        clock_d.advance(0.018)
        sched_d.record_external_decode(0.018)
        guard_log_d.clear()
        sched_d.step()
        assert len(guard_log_d) <= 1, f"shared allowance exceeded: {guard_log_d}"
        if reader.tokens_generated >= 5:
            break
    assert hooks_d.suspended_solo is True
    assert reader.tokens_generated >= 5, "soft-blocked decode row stayed stranded under solo owner"


def test_r1_p1_invalid_affine_negative_slope_preserves_rate_and_reverse_overruns() -> None:
    # (a) Exact R1 reproduction: M5 Max 40-core, 15 ms decode, 0.60 s / 1K prefill,
    # 64-tok decoder then 32-tok tool (+20 ms callback) + 4,096-tok cold reader,
    # production-shaped result (compute_elapsed_s=None).
    clock = _FakeClock(start=0.0)
    dev = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)

    def _prod_prefill(slot: V3Slot, token_budget: int, ctx: RoundContext) -> V3PrefillStepResult:
        del ctx
        take = min(slot.remaining_prefill_tokens, max(1, int(token_budget)))
        dt = (take / 1024.0) * 0.60
        if slot.request_id == "tool":
            dt += 0.020
        clock.advance(dt)
        hooks.prefill_log.append((slot.request_id, slot.prompt_tokens_done, take, int(token_budget), dt))
        done = (slot.prompt_tokens_done + take) >= slot.prompt_len
        return V3PrefillStepResult(tokens_consumed=take, done_prefill=done)

    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.60, decode_s=0.015, prefill_override_fn=_prod_prefill)
    cfg = V3SchedulerConfig(
        max_lanes=6,
        device_profile=dev,
        prefill_chunk_tokens=1024,
        active_decode_prefill_chunk_tokens=512,
        active_decode_target_stall_s=0.040,
        enable_cow_prefix=False,
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    dec = sched.submit(V3RequestSpec(request_id="dec", prompt_ids=tuple(range(64)), max_tokens=100))
    sched.step()  # 64 tok in 37.50 ms -> DECODE_READY
    assert dec.phase == RequestPhase.DECODE_READY

    tool = sched.submit(
        V3RequestSpec(request_id="tool", prompt_ids=tuple(range(32)), max_tokens=2, metadata={"tool_append": True})
    )
    cold = sched.submit(V3RequestSpec(request_id="cold", prompt_ids=tuple(range(4096)), max_tokens=4))
    for _ in range(40):
        sched.step()
        if cold.prefill_chunks_run >= 4:
            break
    assert tool.prompt_tokens_done == 32
    assert cold.prefill_chunks_run >= 4
    cold_chunks = [c for c in hooks.prefill_log if c[0] == "cold"]
    assert all(take <= 64 for _, _, take, _, _ in cold_chunks), (
        f"invalid negative slope reopened wide chunks: {[c[2] for c in cold_chunks]}"
    )
    assert all(dt < 0.050 for _, _, _, _, dt in cold_chunks), (
        f"cold prefill spiked past 50ms: {[round(c[4], 4) for c in cold_chunks]}"
    )
    assert sched.stats.max_decode_pause_observed_s < 0.080
    assert sched._ewma_prefill_s_per_tok is not None and sched._ewma_prefill_s_per_tok > 0.0004

    # (b) Even two full-width chunks (>= 64 tok) with negative slope preserve positive rate,
    # and a real 6x slowdown overrun is applied on the VERY FIRST sample (never dropped!).
    with sched._lock:
        rate_before = sched._ewma_prefill_s_per_tok
        assert rate_before is not None and rate_before > 0.0
        sched._last_ewma_chunk = (128, 0.075)
        sched._update_prefill_ewma_locked(consumed=64, chunk_cap=64, wall_dt=0.080)
        assert sched._ewma_prefill_s_per_tok is not None and sched._ewma_prefill_s_per_tok >= rate_before
        assert sched._active_decode_prefill_chunk_tokens_locked(512, kv_len=0) <= 64

        # Sudden 6x slowdown (300 ms on 64 tokens, compute_elapsed_s=None): first overrun must update!
        rate_pre_slow = sched._ewma_prefill_s_per_tok
        sched._update_prefill_ewma_locked(consumed=64, chunk_cap=64, wall_dt=0.300)
        assert sched._ewma_prefill_s_per_tok > rate_pre_slow * 2.0
        assert sched._active_decode_prefill_chunk_tokens_locked(512, kv_len=0) <= 32

    # (c) Reverse external-prefill wall overruns counted when peers are active,
    # while keeping decode_due_s strictly separate from prefill.
    clock_r = _FakeClock(start=0.0)
    hooks_r = _ControllableHooks(clock_r, prefill_s_per_1k=0.10, decode_s=0.010)
    adapter_r = V3ServerSchedulerAdapter(config=cfg, hooks=hooks_r, clock=clock_r)
    sched_r = adapter_r.scheduler
    dec_r = sched_r.submit(V3RequestSpec(request_id="dec_r", prompt_ids=tuple(range(8)), max_tokens=40))
    sched_r.step()  # 8-tok seed -> DECODE_READY (EWMA still unset)
    assert dec_r.phase == RequestPhase.DECODE_READY
    assert sched_r._ewma_prefill_s_per_tok is None
    with sched_r._lock:
        sched_r._decode_due_s = 0.125
    adapter_r.record_external_prefill(0.200, tokens=128)  # 1.6 s / 1K -> 200 ms overrun!
    assert sched_r.decode_due_s == pytest.approx(0.125), "external prefill must never repay decode debt"
    assert sched_r.stats.prefill_stall_overruns == 1
    assert sched_r.stats.max_active_decode_prefill_chunk_s == pytest.approx(0.200)
    assert adapter_r.peer_prefill_limit(kv_len=0) <= 32


def test_r1_p1_oversized_image_pad_stays_bounded_with_vision_cursor_and_position_parity() -> None:
    import mlx.core as mx
    from mtplx.attention_context import vision_rope_state
    from mtplx.batching.v3_scheduler import Qwen4SlotExecutionState
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver
    from mtplx.vision.mrope import build_mrope_positions
    from mtplx.vision.splice import VisionSplice

    pad_id = 151_655
    # Exact R1 shape: 8 text tokens + 768 image pads (grid 1x48x64, merge 2 -> 24x32 = 768) + 16 trailing text.
    prompt_ids = tuple(range(1, 9)) + (pad_id,) * 768 + tuple(range(100, 116))
    assert len(prompt_ids) == 792

    def _make_splice() -> VisionSplice:
        grids = [(1, 48, 64)]
        table, delta = build_mrope_positions(
            list(prompt_ids), image_token_id=pad_id, image_grids=grids, spatial_merge_size=2,
        )
        rows = mx.arange(10_000, 10_768, dtype=mx.float32)[:, None]
        return VisionSplice(
            image_pad_token_id=pad_id,
            embeddings=rows,
            image_digests=(0xABCDEF0123456789,),
            pad_counts=(768,),
            image_grids=tuple(grids),
            mrope_table=mx.array(table),
            mrope_delta=delta,
        )

    with mx.stream(mx.cpu):
        # (a) Uncontended 256-tok cap NEVER expands to 768; plain text keeps full cap untouched.
        clock_u = _FakeClock(start=0.0)
        hooks_u = _ControllableHooks(clock_u, prefill_s_per_1k=0.80, decode_s=0.010)
        dev = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
        cfg_u = V3SchedulerConfig(
            max_lanes=4,
            device_profile=dev,
            prefill_chunk_tokens=256,
            active_decode_prefill_chunk_tokens=112,
            active_decode_target_stall_s=0.040,
            enable_cow_prefix=False,
        )
        sched_u = V3ContinuousScheduler(config=cfg_u, hooks=hooks_u, clock=clock_u)
        s_img_u = sched_u.submit(
            V3RequestSpec(
                request_id="img_uncontended",
                prompt_ids=prompt_ids,
                max_tokens=1,
                metadata={"generation_kwargs": {"vision_splice": _make_splice()}},
            )
        )
        sched_u.run_until_idle()
        assert s_img_u.phase == RequestPhase.FINISHED
        uncontended_widths = [c[2] for c in hooks_u.prefill_log if c[0] == "img_uncontended"]
        assert uncontended_widths == [256, 256, 256, 24], f"unexpected uncontended widths: {uncontended_widths}"
        assert max(uncontended_widths) <= 256

        # Uncontended plain text preserves full configured width (1024).
        sched_txt = V3ContinuousScheduler(
            config=V3SchedulerConfig(max_lanes=2, device_profile=dev, prefill_chunk_tokens=1024, enable_cow_prefix=False),
            hooks=_ControllableHooks(_FakeClock()),
            clock=_FakeClock(),
        )
        sched_txt.submit(V3RequestSpec(request_id="plain_txt", prompt_ids=tuple(range(1500)), max_tokens=1))
        sched_txt.step()
        assert sched_txt.hooks.prefill_log[-1][2] == 1024

        # (b) Contended with active decoder: one bounded plan for estimation AND execution,
        # never exceeding the 112-tok contended cap (zero 600 ms stall!).
        clock_c = _FakeClock(start=0.0)
        hooks_c = _ControllableHooks(clock_c, prefill_s_per_1k=0.80, decode_s=0.010)
        sched_c = V3ContinuousScheduler(config=cfg_u, hooks=hooks_c, clock=clock_c)
        hooks_c.suspended_solo = True
        hooks_c.suspended_solo_unread = 0
        s_img_c = sched_c.submit(
            V3RequestSpec(
                request_id="img_contended",
                prompt_ids=prompt_ids,
                max_tokens=1,
                metadata={"generation_kwargs": {"vision_splice": _make_splice()}},
            )
        )
        est_vs_exec: list[tuple[int, int]] = []
        while s_img_c.remaining_prefill_tokens > 0:
            sched_c.record_external_decode(1.0)
            with sched_c._lock:
                planned_toks, _ = sched_c._plan_prefill_chunk_tokens_locked(s_img_c, has_live_decoders=True)
                est_s = sched_c._estimate_prefill_chunk_s_locked(s_img_c)
            before_n = len(hooks_c.prefill_log)
            sched_c.step()
            if len(hooks_c.prefill_log) > before_n:
                actual_toks = hooks_c.prefill_log[-1][2]
                est_vs_exec.append((planned_toks, actual_toks))
                assert actual_toks == planned_toks <= 112
                assert est_s < 0.100
        assert est_vs_exec and sum(a for _, a in est_vs_exec) == 792
        assert all(dt < 0.100 for _, _, _, _, dt in hooks_c.prefill_log), (
            f"contended image chunk stalled: {[round(c[4], 4) for c in hooks_c.prefill_log]}"
        )

        # (c) Image-safe prefix publication / restore boundary (mid-image clamped; post-image published as 1 unit).
        sched_p = V3ContinuousScheduler(
            config=V3SchedulerConfig(
                max_lanes=4, device_profile=dev, prefill_chunk_tokens=256,
                enable_cow_prefix=True, enable_prefix_coalescing=True, min_coalesce_prefix_tokens=64,
            ),
            hooks=_ControllableHooks(_FakeClock()),
            clock=_FakeClock(),
        )
        mid_img_slot = sched_p.submit(
            V3RequestSpec(
                request_id="mid_img_prefix",
                prompt_ids=prompt_ids,
                shared_prefix_tokens=200,  # inside [8, 776) image -> must clamp outside image!
                max_tokens=1,
                metadata={"generation_kwargs": {"vision_splice": _make_splice()}},
            )
        )
        assert mid_img_slot.shared_prefix_tokens == 0 and mid_img_slot.prefix_key is None
        sched_p.cancel("mid_img_prefix")
        sched_p.run_until_idle()
        whole_img_slot = sched_p.submit(
            V3RequestSpec(
                request_id="whole_img_prefix",
                prompt_ids=prompt_ids,
                shared_prefix_tokens=776,  # exact end of 768-pad image -> valid logical checkpoint unit!
                max_tokens=1,
                metadata={"generation_kwargs": {"vision_splice": _make_splice()}},
            )
        )
        assert whole_img_slot.shared_prefix_tokens == 776
        pub_at: int | None = None
        while whole_img_slot.remaining_prefill_tokens > 0:
            sched_p.step()
            if whole_img_slot.prefix_published and pub_at is None:
                pub_at = whole_img_slot.prompt_tokens_done
        assert pub_at == 776, f"image checkpoint must publish only after complete image (776), got {pub_at}"
        leader_widths = [c[2] for c in sched_p.hooks.prefill_log if c[0] == "whole_img_prefix"]
        assert leader_widths == [256, 256, 256, 8, 16] and max(leader_widths) <= 256

        # (d) End-to-end VisionPrompt row cursor, M-RoPE position, and output parity across chunking caps.
        class _VisionProbeModel:
            def __init__(self) -> None:
                self.model = SimpleNamespace(embed_tokens=lambda x: x.astype(mx.float32)[:, :, None])
                self.mtp = SimpleNamespace(fuse_and_run_history=self._history)

            def make_cache(self) -> list[Any]:
                return [SimpleNamespace(offset=0, ratio=4, values=[], pos_slices=[])]

            make_mtp_cache = make_cache

            def _history(self, hidden: Any, embeddings: Any, cache: list[Any]) -> None:
                assert hidden.shape[1] == embeddings.shape[1]
                assert vision_rope_state() is None
                cache[0].values.extend(embeddings[0, :, 0].tolist())
                cache[0].offset += int(embeddings.shape[1])

            def __call__(self, x: Any, *, cache: list[Any], input_embeddings: Any = None) -> Any:
                emb = self.model.embed_tokens(x) if input_embeddings is None else input_embeddings
                rope = vision_rope_state()
                assert rope is not None and rope[0] is cache[0]._mtplx_vision_rope[0]
                off = int(cache[0].offset)
                n = int(x.shape[1])
                cache[0].pos_slices.append(rope[0][:, off : off + n].tolist())
                cache[0].values.extend(emb[0, :, 0].tolist())
                cache[0].offset = off + n
                self.model._last_widened = emb
                return mx.zeros((*x.shape, 4))

        def _run_vision_chunks(chunk_widths: list[int]) -> tuple[list[float], list[float], int, int, list[list[int]]]:
            model = _VisionProbeModel()
            driver = _Qwen4BatchedExecutionDriver(SimpleNamespace(runtime=SimpleNamespace(model=model)), model, model)
            sc = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=2), hooks=None)
            splice = _make_splice()
            slot = sc.submit(
                V3RequestSpec(
                    request_id="vp",
                    prompt_ids=prompt_ids,
                    has_image_history=True,
                    max_tokens=2,
                    metadata={"generation_kwargs": {"vision_splice": splice, "stop_token_ids": set(), "session_bank": None}},
                )
            )
            slot.slot_id = 1
            st = Qwen4SlotExecutionState(1, "vp", len(prompt_ids))
            for width in chunk_widths:
                res = driver.prefill_fn(st, slot, width, None)
                slot.prompt_tokens_done += res.tokens_consumed
                assert vision_rope_state() is None
            pos_flat = [[], [], []]
            for sl in driver._slot_single_caches[1][0].pos_slices:
                for axis in range(3):
                    pos_flat[axis].extend(sl[axis])
            return (
                driver._slot_single_caches[1][0].values,
                driver._slot_single_mtp_caches[1][0].values,
                int(slot.metadata["v3_vision_rows"]),
                int(slot.rope_delta),
                pos_flat,
            )

        ref_vals, ref_mtp, ref_rows, ref_delta, ref_pos = _run_vision_chunks([792])
        assert ref_rows == 768
        for widths in (uncontended_widths, [a for _, a in est_vs_exec]):
            vals, mtp_vals, rows, delta, pos = _run_vision_chunks(widths)
            assert vals == ref_vals
            assert mtp_vals == ref_mtp
            assert rows == ref_rows == 768
            assert delta == ref_delta
            assert pos == ref_pos


def test_r1_p1_n1_canonical_explicit_limit_bytes_envelope_and_smode_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    import mtplx.batching.v3_scheduler as v3s
    from mtplx.memory_plan import (
        BANK_CAP_BYTES,
        UnifiedAdmissionBudget,
        admission_envelope_bytes,
        os_headroom_floor_bytes,
        plan_unified_admission as orig_plan,
        recommended_max_lanes as orig_rec,
    )

    # Faithful N1 (9cd37fc92) canonical explicit_limit_bytes + memory_budget_bytes + ple_pinned_metadata_bytes contract.
    calls: list[tuple[str, dict[str, Any]]] = []

    def _n1_plan_unified_admission(
        *,
        total_ram_bytes: int,
        model_profile: Any,
        context_len: int,
        lanes: int = 1,
        model_weights_bytes: int | None = None,
        compute_mode: Any = None,
        kv_mode: Any = None,
        chunk_size: int = 2048,
        wired_limit_bytes: int | None = None,
        resident_floor_bytes: int | None = None,
        headless_max: bool = False,
        explicit_limit_bytes: int | None = None,
        allow_raised_wired_uplift: bool | None = None,
        memory_budget_bytes: int | None = None,
        block_drafter_bytes: int | None = None,
        ple_pinned_metadata_bytes: int | None = None,
    ) -> UnifiedAdmissionBudget:
        calls.append((
            "plan",
            {
                "explicit_limit_bytes": explicit_limit_bytes,
                "memory_budget_bytes": memory_budget_bytes,
                "kv_mode": kv_mode,
                "lanes": lanes,
                "ple_pinned_metadata_bytes": ple_pinned_metadata_bytes,
                "block_drafter_bytes": block_drafter_bytes,
            },
        ))
        budget_tighter = memory_budget_bytes is not None and int(memory_budget_bytes) < int(total_ram_bytes)
        planning_ram = int(memory_budget_bytes) if budget_tighter else int(total_ram_bytes)
        eff_wired = 0 if (wired_limit_bytes is None and budget_tighter) else wired_limit_bytes
        base = orig_plan(
            total_ram_bytes=planning_ram,
            model_profile=model_profile,
            context_len=context_len,
            lanes=lanes,
            model_weights_bytes=model_weights_bytes,
            compute_mode=compute_mode,
            kv_mode=kv_mode,
            chunk_size=chunk_size,
            wired_limit_bytes=eff_wired,
            resident_floor_bytes=resident_floor_bytes,
            headless_max=headless_max,
            block_drafter_bytes=block_drafter_bytes,
        )
        floor = os_headroom_floor_bytes(planning_ram, headless_max=headless_max or (explicit_limit_bytes is not None and not budget_tighter))
        max_safe = max(0, planning_ram - floor)
        env = admission_envelope_bytes(
            planning_ram, resident_floor_bytes=resident_floor_bytes, wired_limit_bytes=eff_wired, headless_max=headless_max,
        )
        if explicit_limit_bytes is not None and explicit_limit_bytes > 0:
            usable = min(min(int(explicit_limit_bytes), env) if budget_tighter else int(explicit_limit_bytes), max_safe)
        else:
            usable = min(env, max_safe)
        ple_pin = max(0, int(ple_pinned_metadata_bytes or 0))
        peak = (
            base.resident_weights_bytes
            + base.coarse_draft_vocab_bytes
            + base.block_drafter_bytes
            + ple_pin
            + base.committed_kv_bytes
            + base.committed_aux_bytes
            + base.gdn_undo_snapshot_bytes
            + base.cow_tail_bytes
            + base.transient_peak_bytes
        )
        os_head = max(0, planning_ram - usable)
        admitted = base.resident_weights_bytes > 0 and usable > 0 and peak <= usable and os_head >= floor
        surplus = max(0, usable - peak)
        bank = min(BANK_CAP_BYTES, surplus) if admitted else 0
        from dataclasses import replace
        return replace(
            base,
            admitted=admitted,
            total_ram_bytes=int(total_ram_bytes),
            usable_engine_bytes=usable,
            os_headroom_bytes=os_head,
            bank_budget_bytes=bank,
            remaining_headroom_bytes=max(0, surplus - bank),
        )

    def _n1_recommended_max_lanes(
        ram_gb: int | float,
        model_profile: Any,
        context_len: int,
        *,
        model_weights_bytes: int | None = None,
        compute_mode: Any = None,
        kv_mode: Any = None,
        max_lanes_cap: int = MAX_CONCURRENT_LANES,
        chunk_size: int = 2048,
        wired_limit_bytes: int | None = None,
        resident_floor_bytes: int | None = None,
        headless_max: bool = False,
        explicit_limit_bytes: int | None = None,
        allow_raised_wired_uplift: bool | None = None,
        memory_budget_bytes: int | None = None,
        block_drafter_bytes: int | None = None,
        ple_pinned_metadata_bytes: int | None = None,
    ) -> int:
        calls.append((
            "rec",
            {
                "explicit_limit_bytes": explicit_limit_bytes,
                "memory_budget_bytes": memory_budget_bytes,
                "kv_mode": kv_mode,
            },
        ))
        best = 0
        for cand in range(1, max(1, min(MAX_CONCURRENT_LANES, int(max_lanes_cap))) + 1):
            b = _n1_plan_unified_admission(
                total_ram_bytes=int(float(ram_gb) * GIB),
                model_profile=model_profile,
                context_len=context_len,
                lanes=cand,
                model_weights_bytes=model_weights_bytes,
                compute_mode=compute_mode,
                kv_mode=kv_mode,
                chunk_size=chunk_size,
                wired_limit_bytes=wired_limit_bytes,
                resident_floor_bytes=resident_floor_bytes,
                headless_max=headless_max,
                explicit_limit_bytes=explicit_limit_bytes,
                allow_raised_wired_uplift=allow_raised_wired_uplift,
                memory_budget_bytes=memory_budget_bytes,
                block_drafter_bytes=block_drafter_bytes,
                ple_pinned_metadata_bytes=ple_pinned_metadata_bytes,
            )
            if not b.admitted:
                break
            best = cand
        return best

    monkeypatch.setattr(v3s, "plan_unified_admission", _n1_plan_unified_admission)
    monkeypatch.setattr(v3s, "recommended_max_lanes", _n1_recommended_max_lanes)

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

    # (a) Exact R1 reproduction: 128 GiB RAM + 48 GiB budget + 112 GiB limit -> 36 GiB, 7 lanes, 7.904 GiB!
    for limit_kw in ({"memory_limit_bytes": 112 * GIB}, {"explicit_limit_bytes": 112 * GIB}):
        calls.clear()
        cfg = V3SchedulerConfig.from_memory_plan(
            ram_gb=128,
            model_profile=qsa_profile,
            context_len=32_768,
            model_weights_bytes=22 * GIB,
            block_drafter_bytes=bd_bytes,
            ple_pinned_metadata_bytes=ple_bytes,
            memory_budget_bytes=48 * GIB,
            wired_limit_bytes=0,
            **limit_kw,
        )
        assert cfg.admission_budget is not None
        assert cfg.admission_budget.usable_engine_bytes == 36 * GIB
        assert cfg.max_lanes == 7 and cfg.planner_recommended_lanes == 7
        assert cfg.total_kv_budget_bytes == pytest.approx(7.904 * GIB, abs=2 * MIB)
        assert cfg.memory_limit_bytes == 112 * GIB
        # Direct N1 calls only (1 rec + 1 final plan; zero duplicate local fit loop!).
        rec_calls = [c for c in calls if c[0] == "rec"]
        assert len(rec_calls) == 1 and rec_calls[0][1]["explicit_limit_bytes"] == 112 * GIB
        assert calls[-1][0] == "plan" and calls[-1][1]["explicit_limit_bytes"] == 112 * GIB
        assert calls[-1][1]["lanes"] == 7

    # (b) Both S-Mode secondary pricing branches (below and above 64K fence) receive canonical explicit_limit_bytes!
    dense_profile: dict[str, Any] = {
        "model_type": "qwen3_5",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151_936,
    }
    for ctx in (32_768, 65_536):
        for limit_kw in ({"memory_limit_bytes": 112 * GIB}, {"explicit_limit_bytes": 112 * GIB}):
            calls.clear()
            cfg_sm = V3SchedulerConfig.from_memory_plan(
                ram_gb=128,
                model_profile=dense_profile,
                context_len=ctx,
                model_weights_bytes=16 * GIB,
                compute_mode="smode_std",
                memory_budget_bytes=48 * GIB,
                wired_limit_bytes=0,
                **limit_kw,
            )
            assert cfg_sm.smode_kv_fence_enabled is True
            assert cfg_sm.memory_limit_bytes == 112 * GIB
            assert cfg_sm.admission_budget is not None
            assert cfg_sm.admission_budget.usable_engine_bytes == 36 * GIB
            # Every single call (rec, primary plan, secondary S-Mode plan) saw explicit_limit_bytes=112 GiB!
            assert all(kw["explicit_limit_bytes"] == 112 * GIB for _, kw in calls)
            assert all(kw["memory_budget_bytes"] == 48 * GIB for _, kw in calls)
            # Confirm secondary S-Mode branch actually ran with opposite kv_mode.
            kv_modes = [kw["kv_mode"] for tag, kw in calls if tag == "plan"]
            assert "lossless" in kv_modes and None in kv_modes

    # Also verify pre-N1 fallback respects tighter memory_budget_bytes when planner lacks explicit_limit_bytes!
    monkeypatch.setattr(v3s, "plan_unified_admission", orig_plan)
    monkeypatch.setattr(v3s, "recommended_max_lanes", orig_rec)
    if "explicit_limit_bytes" not in inspect.signature(orig_plan).parameters:
        cfg_fb = V3SchedulerConfig.from_memory_plan(
            ram_gb=128,
            model_profile=qsa_profile,
            context_len=32_768,
            model_weights_bytes=22 * GIB,
            block_drafter_bytes=bd_bytes,
            ple_pinned_metadata_bytes=ple_bytes,
            memory_budget_bytes=48 * GIB,
            memory_limit_bytes=112 * GIB,
            wired_limit_bytes=0,
        )
        assert cfg_fb.admission_budget is not None
        assert cfg_fb.admission_budget.usable_engine_bytes == 36 * GIB
        assert cfg_fb.max_lanes == 7
        assert cfg_fb.memory_limit_bytes == 112 * GIB


# =====================================================================
# 10. Review R2 P1 regressions (fair 24-client retry + bounded timeout,
#     noisy affine/clipped-tail gaps, and bounded reverse image chunks)
# =====================================================================


def test_r2_p1_fair_due_retry_at_24_clients_and_bounded_empty_expiration() -> None:
    from collections import Counter

    dev = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    bd = 473 * MIB
    profile: dict[str, Any] = {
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
        "block_drafter_bytes": bd,
    }

    # (a) Exact R2 24-client repro: active 16-tok decoder (25 ms/round) + 22 large 8,192-tok
    # waiters + 1 small 64-tok waiter at index 22. Guard allows 0.65 GiB until 100 ms, then 1 GiB.
    clock = _FakeClock(0.0)
    hooks = _ControllableHooks(clock, decode_s=0.025, prefill_s_per_1k=0.05)
    guard_counts: Counter[str] = Counter()

    def _fits(peak: int, slot: V3Slot) -> bool:
        guard_counts[slot.request_id] += 1
        return peak <= (0.65 if clock.t < 0.10 else 1.0) * GIB

    adapter = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=profile,
        context_len=32_768,
        model_weights_bytes=22 * GIB,
        block_drafter_bytes=bd,
        ple_pinned_metadata_bytes=int(2.384 * GIB),
        memory_budget_bytes=48 * GIB,
        memory_limit_bytes=112 * GIB,
        wired_limit_bytes=0,
        device_profile=dev,
        hooks=hooks,
        clock=clock,
        enable_cow_prefix=False,
    )
    sched = adapter.scheduler
    sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(adapter.config, profile, 32_768, growth_guard=_fits)

    peer = sched.submit(V3RequestSpec(request_id="active", prompt_ids=[1] * 16, max_tokens=2000))
    sched.step()
    for i in range(22):
        sched.submit(V3RequestSpec(request_id=f"big_{i}", prompt_ids=[10 + i] * 8192, max_tokens=4))
    small = sched.submit(V3RequestSpec(request_id="small", prompt_ids=[1] * 64, max_tokens=4))

    for _ in range(1000):
        sched.step()

    assert small.phase == RequestPhase.FINISHED
    assert small.prompt_tokens_done == 64 and small.tokens_generated == 4
    assert guard_counts["small"] == 2, f"expected initial + 1 fair retry for small, got {guard_counts['small']}"
    assert peer.tokens_generated >= 990
    # Per-request fairness across all 22 unfundable waiters (no front-16 monopoly).
    large_counts = [guard_counts[f"big_{i}"] for i in range(22)]
    assert min(large_counts) >= 40 and (max(large_counts) - min(large_counts)) <= 1, (
        f"unfair soft-retry distribution across 22 waiters: {large_counts}"
    )

    # (b) Last-decoder exit with 24 waiters + 1 s sustained refusal: keep the 1-guard bound
    # through empty-machine timeout expiration (NO 24-guard synchronous burst!).
    clock2 = _FakeClock(0.0)
    hooks2 = _ControllableHooks(clock2, decode_s=0.010, prefill_s_per_1k=0.02)
    step_probes: list[str] = []
    deny_waiters = {"on": False}

    def _fits2(peak: int, slot: V3Slot) -> bool:
        del peak
        step_probes.append(slot.request_id)
        return not (deny_waiters["on"] and slot.request_id.startswith("w_"))

    adapter2 = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=profile,
        context_len=32_768,
        model_weights_bytes=22 * GIB,
        block_drafter_bytes=bd,
        ple_pinned_metadata_bytes=int(2.384 * GIB),
        memory_budget_bytes=48 * GIB,
        memory_limit_bytes=112 * GIB,
        wired_limit_bytes=0,
        device_profile=dev,
        hooks=hooks2,
        clock=clock2,
    )
    sched2 = adapter2.scheduler
    sched2.qwen4_capacity = Qwen4BatchCapacity.from_plan(adapter2.config, profile, 32_768, growth_guard=_fits2)
    last_dec = sched2.submit(V3RequestSpec(request_id="last_dec", prompt_ids=[1] * 32, max_tokens=1))
    sched2.step()
    deny_waiters["on"] = True
    waiters = [
        sched2.submit(V3RequestSpec(request_id=f"w_{i}", prompt_ids=[100 + i] * 64, max_tokens=2))
        for i in range(24)
    ]
    sched2.step()  # initial classification + last_dec finishes -> empty machine
    assert last_dec.phase == RequestPhase.FINISHED

    # Empty-machine transition step: <= 1 guard probe.
    step_probes.clear()
    retries_before = sched2.stats.transient_soft_retries
    sched2.step()
    assert len(step_probes) <= 1
    assert sched2.stats.transient_soft_retries - retries_before == len(step_probes)

    # Expire 1.0 s empty-machine timeout: <= 1 guard probe AND all 24 settle cleanly!
    clock2.advance(1.05)
    step_probes.clear()
    retries_before = sched2.stats.transient_soft_retries
    assert sched2.step()
    assert len(step_probes) == 1, f"empty-machine expiration ran {len(step_probes)} guard calls (expected 1)"
    assert sched2.stats.transient_soft_retries - retries_before == 1
    assert sched2.stats.pressure_admission_refusals == 24
    assert all(
        w.phase == RequestPhase.FAILED and w.refusal is not None and w.refusal.reason == "live_memory_pressure"
        for w in waiters
    )
    assert sched2.next_pressure_retry_delay_s() is None


def test_r2_p1_noisy_affine_slope_and_clipped_tail_keep_decoder_gaps_bounded() -> None:
    dev = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)

    def _run_case(
        *,
        seed_tokens: int,
        seed_rate: float,
        tool_tokens: int,
        rest_rate: float,
        tool_callback_s: float,
    ) -> tuple[int, float]:
        clock = _FakeClock(0.0)
        reads: list[int] = []

        def _read(slot: V3Slot, budget: int, ctx: RoundContext) -> V3PrefillStepResult:
            del ctx
            n = min(slot.remaining_prefill_tokens, max(1, int(budget)))
            rate = seed_rate if slot.request_id == "decoder" else rest_rate
            cb = tool_callback_s if slot.request_id == "tool" else 0.0
            clock.advance(n * rate / 1024.0 + cb)
            if slot.request_id == "cold":
                reads.append(n)
            return V3PrefillStepResult(tokens_consumed=n, done_prefill=(n == slot.remaining_prefill_tokens))

        hooks = _ControllableHooks(clock, prefill_s_per_1k=seed_rate, decode_s=0.015, prefill_override_fn=_read)
        cfg = V3SchedulerConfig(
            max_lanes=6,
            device_profile=dev,
            prefill_chunk_tokens=1024,
            active_decode_prefill_chunk_tokens=512,
            active_decode_target_stall_s=0.040,
            enable_cow_prefix=False,
            enable_prefix_coalescing=False,
        )
        sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
        dec = sched.submit(V3RequestSpec(request_id="decoder", prompt_ids=[1] * seed_tokens, max_tokens=2000))
        sched.step()
        sched.step()
        cb_times = [clock.t]
        sched.submit(V3RequestSpec(request_id="tool", prompt_ids=[2] * tool_tokens, max_tokens=2))
        sched.submit(V3RequestSpec(request_id="cold", prompt_ids=[3] * 4096, max_tokens=4))
        for _ in range(500):
            before = dec.tokens_generated
            sched.step()
            if dec.tokens_generated > before:
                cb_times.append(clock.t)
        assert reads
        max_gap_ms = 1000.0 * max(y - x for x, y in zip(cb_times, cb_times[1:]))
        return max(reads), max_gap_ms

    # (a) Exact R2 nearby case: seed=100, tool=64 (+20 ms callback) must NEVER reopen 512 or hit 315 ms gap.
    max_r1, max_gap1 = _run_case(
        seed_tokens=100, seed_rate=0.60, tool_tokens=64, rest_rate=0.60, tool_callback_s=0.020,
    )
    assert max_r1 <= 64, f"seed=100/tool=64 reopened wide cold read: {max_r1}"
    assert max_gap1 < 80.0, f"seed=100/tool=64 decoder callback gap spiked to {max_gap1:.2f} ms"

    # (b) Exact R2 clipped-tail case: seed=128 @ 0.50 s/1K -> 80-tok cap; 64-tok tool tail @ 0.60 s/1K + 22 ms
    # callback is clipped (< 80) and must NEVER poison 2-point affine slope fitting.
    max_r2, max_gap2 = _run_case(
        seed_tokens=128, seed_rate=0.50, tool_tokens=64, rest_rate=0.60, tool_callback_s=0.022,
    )
    max_r63, max_gap63 = _run_case(
        seed_tokens=128, seed_rate=0.50, tool_tokens=63, rest_rate=0.60, tool_callback_s=0.022,
    )
    assert max_r2 <= 80 and max_r63 <= 80, f"clipped tail reopened wide cold read: 64->{max_r2}, 63->{max_r63}"
    assert max_gap2 < 80.0 and max_gap63 < 80.0, (
        f"clipped tail decoder gap spiked: 64->{max_gap2:.2f} ms, 63->{max_gap63:.2f} ms"
    )

    # (c) Same-request noisy overrun (100 -> 64 with +20 ms spike) must never widen; real slowdown shrinks.
    clock_s = _FakeClock(0.0)
    sched_s = V3ContinuousScheduler(
        config=V3SchedulerConfig(
            max_lanes=4, device_profile=dev, prefill_chunk_tokens=1024,
            active_decode_prefill_chunk_tokens=512, active_decode_target_stall_s=0.040,
            enable_cow_prefix=False,
        ),
        hooks=_ControllableHooks(clock_s, prefill_s_per_1k=0.60, decode_s=0.015),
        clock=clock_s,
    )
    with sched_s._lock:
        sched_s._update_prefill_ewma_locked(
            consumed=100, chunk_cap=100, wall_dt=100 * 0.60 / 1024.0, request_id="same",
        )
        cap_before = sched_s._active_decode_prefill_chunk_tokens_locked(512)
        sched_s._update_prefill_ewma_locked(
            consumed=64, chunk_cap=64, wall_dt=64 * 0.60 / 1024.0 + 0.020, request_id="same",
        )
        cap_after = sched_s._active_decode_prefill_chunk_tokens_locked(512)
        assert cap_after <= cap_before <= 64
        # Real 6x slowdown shrinks immediately.
        sched_s._update_prefill_ewma_locked(
            consumed=64, chunk_cap=64, wall_dt=0.300, request_id="same",
        )
        assert sched_s._active_decode_prefill_chunk_tokens_locked(512) <= 32


def test_r2_p1_owner_prefill_spans_bounds_oversized_images_and_keeps_small_images_whole() -> None:
    import mlx.core as mx
    from mtplx.vision.splice import VisionSplice, spliced_chunk_embeddings

    pad_id = 120
    ids_792 = [1] * 8 + [pad_id] * 768 + [2] * 16
    assert len(ids_792) == 792

    # (a) Exact R2 reproduction with 48-token peer limit from live scheduler (0.80 s/1K) and 112-token limit.
    clock = _FakeClock(0.0)
    dev = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.80, decode_s=0.010)
    sched = V3ContinuousScheduler(
        config=V3SchedulerConfig(
            max_lanes=4, device_profile=dev, prefill_chunk_tokens=1024,
            active_decode_prefill_chunk_tokens=512, active_decode_target_stall_s=0.040,
            enable_cow_prefix=False,
        ),
        hooks=hooks,
        clock=clock,
    )
    sched.submit(V3RequestSpec(request_id="peer", prompt_ids=[1] * 64, max_tokens=1000))
    sched.step()
    assert sched.peer_prefill_limit() == 48

    ctx_48 = RoundContext(0, 0, "owner", "prefill", 792, 0, 4, peer_prefill_limit=sched.peer_prefill_limit)
    with round_context_scope(ctx_48):
        spans_48 = list(owner_prefill_spans([(0, 792)], ids_792, SimpleNamespace(image_pad_token_id=pad_id), None))
    widths_48 = [b - a for a, b in spans_48]
    assert max(widths_48) <= 48 and sum(widths_48) == 792
    assert spans_48[0][0] == 0 and spans_48[-1][1] == 792

    # 256-token original spans + 112-token peer limit: every slice <= 112 AND all checkpoints preserved.
    orig_256 = [(0, 256), (256, 512), (512, 768), (768, 792)]
    ctx_112 = RoundContext(0, 0, "owner", "prefill", 792, 0, 4, peer_prefill_limit=lambda: 112)
    with round_context_scope(ctx_112):
        spans_256_112 = list(owner_prefill_spans(orig_256, ids_792, SimpleNamespace(image_pad_token_id=pad_id), None))
        spans_1024_112 = list(owner_prefill_spans([(0, 792)], ids_792, SimpleNamespace(image_pad_token_id=pad_id), None))
    assert max(b - a for a, b in spans_256_112) <= 112 and sum(b - a for a, b in spans_256_112) == 792
    assert {256, 512, 768, 792}.issubset({b for _, b in spans_256_112})
    assert max(b - a for a, b in spans_1024_112) <= 112 and sum(b - a for a, b in spans_1024_112) == 792

    # (b) Late-arrival 8,984-token prompt (8,192 text + 792 image turn): peer joins at 4,096 ->
    # image tail splits cleanly to <= 48 tokens AND real spliced_chunk_embeddings consumes all 768 rows!
    ids_late = [1] * 8192 + ids_792
    orig_late = [(0, 4096), (4096, 8192), (8192, 8984)]
    peer_w = {"w": 0}
    ctx_late = RoundContext(0, 0, "owner", "prefill", len(ids_late), 0, 4, peer_prefill_limit=lambda: peer_w["w"])
    late_spans: list[tuple[int, int]] = []
    with round_context_scope(ctx_late):
        for a, b in owner_prefill_spans(orig_late, ids_late, SimpleNamespace(image_pad_token_id=pad_id), None):
            late_spans.append((a, b))
            if b == 4096:
                peer_w["w"] = 48
    img_tail_spans = [(a, b) for a, b in late_spans if a >= 8192]
    assert max(b - a for a, b in img_tail_spans) <= 48 and sum(b - a for a, b in img_tail_spans) == 792

    with mx.stream(mx.cpu):
        rows = mx.arange(10_000, 10_768, dtype=mx.float32)[:, None]
        splice = VisionSplice(
            image_pad_token_id=pad_id,
            embeddings=rows,
            image_digests=(0x123456789ABCDEF0,),
            pad_counts=(768,),
            image_grids=((1, 48, 64),),
        )
        embed_fn = lambda arr: arr.astype(mx.float32)[:, :, None]
        out_vals: list[float] = []
        for a, b in img_tail_spans:
            chunk = mx.array([ids_late[a:b]], dtype=mx.int32)
            emb = spliced_chunk_embeddings(embed_fn, chunk, splice)
            if emb is None:
                emb = embed_fn(chunk)
            out_vals.extend(emb[0, :, 0].tolist())
        assert splice.cursor == 768 and splice.remaining() == 0
        expected_vals = [1.0] * 8 + [float(10_000 + i) for i in range(768)] + [2.0] * 16
        assert out_vals == expected_vals

    # (c) Small image fitting width stays completely whole without exceeding width!
    small_img_ids = [1] * 30 + [pad_id] * 20 + [2] * 150
    ctx_small = RoundContext(0, 0, "owner", "prefill", len(small_img_ids), 0, 4, peer_prefill_limit=lambda: 48)
    with round_context_scope(ctx_small):
        small_spans = list(
            owner_prefill_spans([(0, len(small_img_ids))], small_img_ids, SimpleNamespace(image_pad_token_id=pad_id), None)
        )
    assert small_spans[0] == (0, 30)
    assert small_spans[1] == (30, 78)  # whole [30, 50) image intact, width == 48 <= 48
    assert all(b - a <= 48 for a, b in small_spans)
    assert not any(30 < b < 50 for _, b in small_spans)


# =====================================================================
# 8. Sparse MoE hardware knee: zero 16-tok collapse, Pi B=4, B=8 & 12K stutter
# =====================================================================


def test_moe_35b_prefill_knee_prevents_tiny_chunk_collapse_starvation_and_stutter() -> None:
    """Deterministic M5 Max 35B MoE CPU replay modeled on hardware Cell 1 telemetry.

    Models the observed 35B MoE prefill curve (~50 ms fixed routed-expert weight-read
    floor + marginal token compute slope) and verifies:
    1. Sparse MoE planner configs select the MoE hardware-knee floor (>= 128 tok),
       while dense model configs preserve the 16-tok floor and 40 ms target stall.
    2. Two-point affine EWMA learns the ~50 ms fixed floor cleanly (including after
       uncontended wide chunks and with separated restore/commit non-compute time)
       without ever spiraling chunks down to 16 tokens.
    3. B=4 with 3 waiting 26.5K prompts + 1 active decoder finishes all 3 waiting
       prefillers in < 15 s simulated TTFT (zero 195 s starvation) with 0 freezes >= 250 ms.
    4. Cold 12K peer stutter against a streaming solo decoder keeps inter-token
       p95 <= 80 ms, 0 freezes >= 250 ms, and chunks >= 128 tokens throughout.
    5. Concurrent B=8 warm follow-up wave (553 new tokens) completes in <= 3 chunks
       per slot with p95 TTFT < 4.0 s and no counterbalance throughput collapse.
    """
    import math
    from mtplx.memory_plan import ModelMemoryProfile

    def _pct(vals: list[float], p: float) -> float:
        assert vals
        ordered = sorted(vals)
        idx = min(len(ordered) - 1, max(0, int(math.ceil((p / 100.0) * len(ordered))) - 1))
        return ordered[idx]

    def _moe35b_prefill_s(tokens: int, kv_len: int) -> float:
        # M5 Max 35B MoE curve: ~50 ms fixed weight-read floor + ~0.18 ms/tok marginal slope.
        depth = 1.0 + (kv_len / 128_000.0) * 0.45
        return (0.050 + 0.00018 * float(tokens)) * depth

    def _moe35b_decode_s(batch_size: int) -> float:
        return 0.020 if batch_size <= 1 else (0.016 + 0.0055 * float(batch_size))

    dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    moe_profile = ModelMemoryProfile(
        model_weights_bytes=int(36.7 * GIB),
        config={
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
            },
        },
    )
    dense_profile = ModelMemoryProfile(
        model_weights_bytes=int(16.0 * GIB),
        config={
            "model_type": "qwen3_5",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        },
    )

    # (1) Sparse MoE vs dense defaults from V3SchedulerConfig.from_memory_plan.
    cfg_moe = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=moe_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=False,
        enable_prefix_coalescing=True,
    )
    cfg_dense = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=dense_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=False,
        enable_prefix_coalescing=True,
    )
    assert cfg_moe.active_decode_min_prefill_chunk_tokens >= 128
    assert cfg_moe.active_decode_prefill_chunk_tokens == 320
    assert cfg_moe.active_decode_target_stall_s >= 0.120
    assert cfg_dense.active_decode_min_prefill_chunk_tokens == 16
    assert cfg_dense.active_decode_target_stall_s == pytest.approx(0.040)

    class _MoEReplayHooks:
        def __init__(
            self,
            clock: _FakeClock,
            *,
            cached_by_req: dict[str, int] | None = None,
            restore_s_by_req: dict[str, float] | None = None,
            solo_active: bool = False,
        ) -> None:
            self.clock = clock
            self.cached_by_req = dict(cached_by_req or {})
            self.restore_s_by_req = dict(restore_s_by_req or {})
            self.suspended_solo = solo_active
            self.suspended_solo_unread = 0
            self.prefill_log: list[tuple[str, int, int, float, float]] = []
            self.decode_times: dict[str, list[float]] = {}

        def prefill_chunk(
            self, slot: V3Slot, *, token_budget: int, context: RoundContext
        ) -> V3PrefillStepResult:
            del context
            rid = slot.request_id
            non_compute = 0.0
            if rid in self.cached_by_req and slot.prompt_tokens_done == 0:
                restored = self.cached_by_req.pop(rid)
                slot.prompt_tokens_done = min(slot.prompt_len, restored)
                slot.prefix_restored_tokens = restored
                non_compute = self.restore_s_by_req.pop(rid, 0.0)
            rem = slot.remaining_prefill_tokens
            take = min(rem, max(1, int(token_budget))) if rem > 0 else 0
            kv = slot.prompt_tokens_done
            compute_dt = _moe35b_prefill_s(take, kv) if take > 0 else 0.004
            wall_dt = compute_dt + non_compute
            self.clock.advance(wall_dt)
            self.prefill_log.append((rid, take, kv, compute_dt, wall_dt))
            done = (slot.prompt_tokens_done + take) >= slot.prompt_len
            if done:
                self.decode_times.setdefault(rid, []).append(self.clock.t)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=done,
                first_token_emitted=done,
                finished=False,
                compute_elapsed_s=compute_dt,
                non_compute_elapsed_s=non_compute,
            )

        def decode_microbatch(
            self, microbatch: Any, *, contexts: tuple[RoundContext, ...]
        ) -> list[V3DecodeStepResult]:
            del contexts
            self.clock.advance(_moe35b_decode_s(microbatch.batch_size))
            out: list[V3DecodeStepResult] = []
            for s in microbatch.slots:
                self.decode_times.setdefault(s.request_id, []).append(self.clock.t)
                gen = min(2, max(1, s.max_tokens - s.tokens_generated))
                fin = (s.tokens_generated + gen) >= s.max_tokens
                out.append(
                    V3DecodeStepResult(
                        slot_id=s.slot_id,
                        generated_tokens=gen,
                        finished=fin,
                        stop_reason=StopReason.MAX_TOKENS if fin else StopReason.NONE,
                    )
                )
            return out

        def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
            del slot, context

    # (2) Direct V3SchedulerConfig (even with default min=16, target=40ms) learns fixed_s
    #     from the MoE affine curve and stops collapsing to 16 tokens!
    clock_aff = _FakeClock()
    cfg_direct = V3SchedulerConfig(
        max_lanes=8,
        device_profile=dev_m5,
        prefill_chunk_tokens=4096,
        active_decode_prefill_chunk_tokens=512,
        active_decode_target_stall_s=0.040,
        active_decode_min_prefill_chunk_tokens=16,
        enable_cow_prefix=False,
    )
    sched_aff = V3ContinuousScheduler(config=cfg_direct, hooks=_MoEReplayHooks(clock_aff), clock=clock_aff)
    with sched_aff._lock:
        # Uncontended 4096-tok chunk followed by contended 128-tok interior chunk.
        sched_aff._update_prefill_ewma_locked(
            consumed=4096, chunk_cap=0, wall_dt=_moe35b_prefill_s(4096, 0), request_id="lead",
        )
        sched_aff._update_prefill_ewma_locked(
            consumed=128, chunk_cap=128, wall_dt=_moe35b_prefill_s(128, 0), request_id="peer",
        )
        learned_fixed = sched_aff._ewma_prefill_fixed_s
        next_cap = sched_aff._active_decode_prefill_chunk_tokens_locked(0, kv_len=0)
    assert learned_fixed >= 0.040, f"expected learned MoE fixed floor >= 40ms, got {learned_fixed*1000:.1f}ms"
    assert next_cap >= 128, f"expected MoE affine knee >= 128 tok even on direct config, got {next_cap}"

    # Physical boundary for sparse MoE prefill pacing:
    # - 1 decoder + 1 background prefiller: smooth pacing keeps inter-token p95 <= 80 ms
    #   and max < 250 ms (0 freezes).
    # - Multi-reader wave (n_prefill >= 2, e.g. 4-client Pi / 8..24-client concurrency):
    #   on Qwen4-35B MoE every 128..320-tok chunk costs ~70-107 ms (shrinking below 128 tok
    #   collapses prefill throughput, and inserting 23 decode rounds per chunk across a wave
    #   would push waiting TTFT past 35-40 s). Multi-reader waves therefore enforce
    #   max < 250 ms (0 freezes, steady ~7-8 updates/s) and fast wall-clock TTFT (< 15 s).
    # (3) B=4 with 1 active decoder + 3 waiting 26.5K Pi prefillers (shared 26.2K system prompt):
    #     all 3 waiting prefillers finish in < 15 s simulated TTFT with chunks >= 128 and 0 freezes >= 250 ms.
    clock_pi = _FakeClock()
    shared_sys = tuple(range(26_257))
    hooks_pi = _MoEReplayHooks(
        clock_pi,
        cached_by_req={"pi_1": 26_257, "pi_2": 26_257},
        restore_s_by_req={"pi_1": 0.040, "pi_2": 0.040},
    )
    sched_pi = V3ContinuousScheduler(config=cfg_moe, hooks=hooks_pi, clock=clock_pi)
    dec_pi = sched_pi.submit(V3RequestSpec(request_id="pi_dec0", prompt_ids=tuple(range(128)), max_tokens=4000))
    while dec_pi.phase != RequestPhase.DECODE_READY:
        sched_pi.step()
    sched_pi.step()
    t0_pi = clock_pi.t
    pi_peers = [
        sched_pi.submit(
            V3RequestSpec(
                request_id="pi_0",
                prompt_ids=shared_sys + tuple(range(100_000, 100_301)),
                max_tokens=80,
                shared_prefix_tokens=26_257,
            )
        ),
        sched_pi.submit(
            V3RequestSpec(
                request_id="pi_1",
                prompt_ids=shared_sys + tuple(range(200_000, 200_293)),
                max_tokens=80,
                shared_prefix_tokens=26_257,
            )
        ),
        sched_pi.submit(
            V3RequestSpec(
                request_id="pi_2",
                prompt_ids=shared_sys + tuple(range(300_000, 300_298)),
                max_tokens=80,
                shared_prefix_tokens=26_257,
            )
        ),
    ]
    while any(p.first_token_s is None for p in pi_peers):
        sched_pi.step()
    pi_ttfts = [p.first_token_s - t0_pi for p in pi_peers if p.first_token_s is not None]
    pi0_chunks = [take for rid, take, _, _, _ in hooks_pi.prefill_log if rid == "pi_0"]
    dec_pi_ts = [t for t in hooks_pi.decode_times["pi_dec0"] if t >= t0_pi]
    dec_pi_gaps_ms = [(dec_pi_ts[i] - dec_pi_ts[i - 1]) * 1000.0 for i in range(1, len(dec_pi_ts))]
    assert len(pi_ttfts) == 3
    assert max(pi_ttfts) < 15.0, f"waiting Pi prefillers starved past 15s: {pi_ttfts}"
    assert all(sz >= 128 for sz in pi0_chunks[:-1]), f"MoE interior chunk collapsed below 128: {pi0_chunks[:10]}"
    assert all(g < 250.0 for g in dec_pi_gaps_ms), f"decoder froze >= 250ms: max={max(dec_pi_gaps_ms):.1f}ms"

    # (4) 12K cold peer stutter against streaming solo decoder (16.5 ms/round, seeded from 32K solo):
    #     chunks stay >= 128 tok, inter-token p95 <= 80 ms, 0 freezes >= 250 ms.
    clock_st = _FakeClock()
    hooks_st = _MoEReplayHooks(clock_st, solo_active=True)
    sched_st = V3ContinuousScheduler(config=cfg_moe, hooks=hooks_st, clock=clock_st)
    for _ in range(8):
        sched_st.record_external_prefill(2048 * 0.00018, tokens=2048)
    t0_st = clock_st.t
    peer_12k = sched_st.submit(
        V3RequestSpec(request_id="peer_12k", prompt_ids=tuple(range(12_349)), max_tokens=48)
    )
    solo_rd = 0.0165
    solo_ts = [clock_st.t]
    for _ in range(690):
        clock_st.advance(solo_rd)
        solo_ts.append(clock_st.t)
        sched_st.record_external_decode(solo_rd)
        sched_st.step()
    hooks_st.suspended_solo = False
    while peer_12k.first_token_s is None:
        sched_st.step()
    assert peer_12k.first_token_s is not None
    overlap_gaps_ms = [
        (solo_ts[i] - solo_ts[i - 1]) * 1000.0
        for i in range(1, len(solo_ts))
        if solo_ts[i - 1] <= peer_12k.first_token_s
    ]
    st_chunks = [take for rid, take, _, _, _ in hooks_st.prefill_log if rid == "peer_12k"]
    assert all(sz >= 128 for sz in st_chunks[:-1]), f"12K peer collapsed below 128 tok: {st_chunks[:10]}"
    assert _pct(overlap_gaps_ms, 95) <= 80.0, f"stutter p95 exceeded 80ms: {_pct(overlap_gaps_ms, 95):.1f}ms"
    assert all(g < 250.0 for g in overlap_gaps_ms), f"stutter freeze >= 250ms: max={max(overlap_gaps_ms):.1f}ms"
    assert (peer_12k.first_token_s - t0_st) < 18.0, f"12K peer TTFT regressed: {peer_12k.first_token_s - t0_st:.2f}s"

    # (5) B=8 warm concurrency wave (553 new tok @ 13.7K KV, with 80 ms RAM restore overhead):
    #     chunks never collapse to 16 (<= 3 chunks/slot), p95 TTFT < 4.0 s (vs 21 s collapse!).
    clock_b8 = _FakeClock()
    cached_b8 = {f"b8_{i}": 13_674 for i in range(8)}
    hooks_b8 = _MoEReplayHooks(
        clock_b8,
        cached_by_req=cached_b8,
        restore_s_by_req={k: 0.050 for k in cached_b8},
    )
    sched_b8 = V3ContinuousScheduler(config=cfg_moe, hooks=hooks_b8, clock=clock_b8)
    sched_b8.submit(V3RequestSpec(request_id="seed", prompt_ids=tuple(range(13_674)), max_tokens=2))
    sched_b8.run_until_idle()
    t0_b8 = clock_b8.t
    b8_slots = [
        sched_b8.submit(V3RequestSpec(request_id=f"b8_{i}", prompt_ids=tuple(range(14_227)), max_tokens=384))
        for i in range(8)
    ]
    sched_b8.run_until_idle()
    b8_ttfts = [s.first_token_s - t0_b8 for s in b8_slots if s.first_token_s is not None]
    assert len(b8_ttfts) == 8
    assert max(s.prefill_chunks_run for s in b8_slots) <= 3, (
        f"553-tok warm wave fragmented past 3 chunks: {[s.prefill_chunks_run for s in b8_slots]}"
    )
    assert _pct(b8_ttfts, 95) < 4.0, f"B=8 p95 TTFT regressed: {_pct(b8_ttfts, 95):.2f}s"


def test_dense_prefill_meeting_80ms_budget_keeps_existing_debt_policy() -> None:
    """Dense 4K prompt with 37.5 ms chunks + 40 ms decode (77.5 ms <= 80 ms) must never trigger MoE smooth debt."""
    from mtplx.memory_plan import GIB, ModelMemoryProfile

    dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    dense_profile = ModelMemoryProfile(
        model_weights_bytes=int(16.0 * GIB),
        has_mtp=True,
        config={
            "model_type": "qwen3_5",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
        },
    )
    cfg_dense = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=dense_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=False,
    )
    assert cfg_dense.active_decode_target_stall_s == pytest.approx(0.040)

    clock = _FakeClock()
    hooks = _ControllableHooks(clock, prefill_s_per_1k=0.60, decode_s=0.040)
    sched = V3ContinuousScheduler(config=cfg_dense, hooks=hooks, clock=clock)

    dec = sched.submit(V3RequestSpec(request_id="dense_dec", prompt_ids=tuple(range(128)), max_tokens=2000))
    sched.step()
    sched.step()
    assert dec.phase == RequestPhase.DECODE_READY
    assert dec.tokens_generated >= 1

    t0 = clock.t
    dec_ts = [t0]
    peer = sched.submit(V3RequestSpec(request_id="dense_4k", prompt_ids=tuple(range(4096)), max_tokens=48))
    prefill_done_s: float | None = None
    max_smooth_due_s = 0.0
    for _ in range(10_000):
        before = dec.tokens_generated
        sched.step()
        max_smooth_due_s = max(max_smooth_due_s, float(sched._smooth_cold_due_s))
        if prefill_done_s is None and peer.remaining_prefill_tokens == 0:
            prefill_done_s = clock.t - t0
        if dec.tokens_generated != before:
            dec_ts.append(clock.t)
        if peer.first_token_s is not None:
            break

    assert peer.error is None
    assert peer.first_token_s is not None
    assert prefill_done_s is not None
    gaps_ms = [(dec_ts[i] - dec_ts[i - 1]) * 1000.0 for i in range(1, len(dec_ts))]
    assert gaps_ms
    assert max_smooth_due_s == 0.0, f"dense model should never charge MoE smooth debt: {max_smooth_due_s}"
    assert sum(g >= 80.0 for g in gaps_ms) == 0, f"unexpected >=80ms dense gaps: max={max(gaps_ms):.2f}ms"
    assert max(gaps_ms) <= 78.0, f"dense gap regressed: max={max(gaps_ms):.2f}ms"
    assert prefill_done_s == pytest.approx(4.92, abs=0.25), (
        f"dense 4K prefill regressed past ~4.92s baseline: {prefill_done_s:.2f}s"
    )
    assert (peer.first_token_s - t0) == pytest.approx(4.96, abs=0.25), (
        f"dense 4K first token regressed past ~4.96s baseline: {peer.first_token_s - t0:.2f}s"
    )


def test_moe_30ms_solo_decoder_keeps_p95_under_80ms_and_stalled_owner_wakes() -> None:
    """30 ms solo MoE decoder keeps p95 <= 80 ms on a 12,349-tok cold peer while stalled owners still wake <= 1.0 s."""
    import math
    from mtplx.memory_plan import GIB, ModelMemoryProfile

    def _pct(vals: list[float], p: float) -> float:
        assert vals
        ordered = sorted(vals)
        idx = min(len(ordered) - 1, max(0, int(math.ceil((p / 100.0) * len(ordered))) - 1))
        return ordered[idx]

    def _moe35b_prefill_s(tokens: int, kv_len: int) -> float:
        depth = 1.0 + (kv_len / 128_000.0) * 0.45
        return (0.050 + 0.00018 * float(tokens)) * depth

    dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    moe_profile = ModelMemoryProfile(
        model_weights_bytes=int(36.7 * GIB),
        has_mtp=True,
        config={
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
            },
        },
    )
    cfg_moe = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=moe_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=False,
    )

    class _SoloMoEHooks:
        def __init__(self, clock: _FakeClock) -> None:
            self.clock = clock
            self.suspended_solo = True
            self.suspended_solo_unread = 0
            self.chunks: list[int] = []

        def prefill_chunk(
            self, slot: V3Slot, *, token_budget: int, context: RoundContext
        ) -> V3PrefillStepResult:
            del context
            take = min(slot.remaining_prefill_tokens, max(1, int(token_budget)))
            dt = _moe35b_prefill_s(take, slot.prompt_tokens_done)
            self.clock.advance(dt)
            self.chunks.append(take)
            done = (slot.prompt_tokens_done + take) >= slot.prompt_len
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=done,
                first_token_emitted=done,
                finished=False,
                compute_elapsed_s=dt,
                non_compute_elapsed_s=0.0,
            )

        def decode_microbatch(self, microbatch: Any, *, contexts: tuple[RoundContext, ...]) -> list[V3DecodeStepResult]:
            del microbatch, contexts
            return []

        def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
            del slot, context

    # Part A: Continuous 30 ms solo decoder + 12,349-tok cold MoE peer -> p95 == 30 ms <= 80 ms.
    clock = _FakeClock()
    hooks = _SoloMoEHooks(clock)
    sched = V3ContinuousScheduler(config=cfg_moe, hooks=hooks, clock=clock)
    for _ in range(8):
        sched.record_external_prefill(2048 * 0.00018, tokens=2048)

    solo_rd = 0.030
    t0 = clock.t
    peer = sched.submit(V3RequestSpec(request_id="moe_12k_30ms", prompt_ids=tuple(range(12_349)), max_tokens=48))
    ts = [t0]
    for _ in range(5000):
        clock.advance(solo_rd)
        ts.append(clock.t)
        if peer.first_token_s is not None:
            break
        sched.record_external_decode(solo_rd)
        sched.step()

    assert peer.error is None
    assert peer.first_token_s is not None
    gaps_ms = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
    assert all(sz >= 128 for sz in hooks.chunks[:-1]), f"MoE chunk collapsed below 128 tok: {hooks.chunks[:10]}"
    assert _pct(gaps_ms, 95) <= 80.0, f"30ms solo MoE p95 exceeded 80ms: {_pct(gaps_ms, 95):.3f}ms"
    assert _pct(gaps_ms, 95) == pytest.approx(30.0, abs=0.5), f"expected 30ms p95, got {_pct(gaps_ms, 95):.3f}ms"
    assert max(gaps_ms) < 250.0, f"30ms solo MoE froze >= 250ms: max={max(gaps_ms):.1f}ms"
    assert (peer.first_token_s - t0) < 35.0, f"30ms solo MoE peer starved: {peer.first_token_s - t0:.2f}s"

    # Part B: Stalled 30 ms solo owner still wakes waiting prefiller within <= 1.0 s.
    clock_stall = _FakeClock()
    hooks_stall = _SoloMoEHooks(clock_stall)
    sched_stall = V3ContinuousScheduler(config=cfg_moe, hooks=hooks_stall, clock=clock_stall)
    for _ in range(8):
        sched_stall.record_external_prefill(2048 * 0.00018, tokens=2048)
    sched_stall.record_external_decode(solo_rd)
    sched_stall.submit(V3RequestSpec(request_id="stalled_peer", prompt_ids=tuple(range(12_349)), max_tokens=48))
    assert sched_stall.step() is True
    assert len(hooks_stall.chunks) == 1
    assert sched_stall._smooth_cold_due_s == pytest.approx(23 * solo_rd, abs=1e-4)

    # At 0.50 s without decode progress, smooth pacing is still holding (not cut short at 0.48 s).
    clock_stall.advance(0.50)
    assert sched_stall.step() is False
    assert len(hooks_stall.chunks) == 1

    # By 1.00 s total stall (<= 1.0 s bound), external deadline wakes the prefiller.
    clock_stall.advance(0.50)
    assert sched_stall.step() is True
    assert len(hooks_stall.chunks) == 2

    # Part C: Cold replacement arriving before an empty step must not inherit
    # the cancelled slot's 690 ms smooth-cold target for 23 turns.
    clock_rep = _FakeClock()
    hooks_rep = _SoloMoEHooks(clock_rep)
    sched_rep = V3ContinuousScheduler(config=cfg_moe, hooks=hooks_rep, clock=clock_rep)
    for _ in range(8):
        sched_rep.record_external_prefill(2048 * 0.00018, tokens=2048)
    sched_rep.record_external_decode(solo_rd)
    sched_rep.submit(V3RequestSpec(request_id="old_cold", prompt_ids=tuple(range(12_349)), max_tokens=48))
    assert sched_rep.step() is True
    assert sched_rep._smooth_cold_due_s == pytest.approx(23 * solo_rd, abs=1e-4)
    sched_rep.cancel("old_cold")
    new_cold = sched_rep.submit(
        V3RequestSpec(request_id="new_cold", prompt_ids=tuple(range(12_349)), max_tokens=48)
    )
    # Normal debt (~107.6 ms) clears in 4 x 30 ms turns (120 ms), far below 23 turns (690 ms).
    for _ in range(4):
        clock_rep.advance(solo_rd)
        sched_rep.record_external_decode(solo_rd)
    assert sched_rep.step() is True
    assert new_cold.prompt_tokens_done >= 128, "replacement cold reader inherited stale smooth target"


def test_mixed_solo_repayment_cannot_starve_runnable_v3_peer_decoders() -> None:
    """External solo decode repayment must never starve runnable V3 peers across multi-reader waves."""
    from types import SimpleNamespace
    from mtplx.memory_plan import GIB, ModelMemoryProfile
    from mtplx.server import openai as srv

    def _moe35b_prefill_s(tokens: int, kv_len: int) -> float:
        depth = 1.0 + (kv_len / 128_000.0) * 0.45
        return (0.050 + 0.00018 * float(tokens)) * depth

    def _moe35b_decode_s(batch_size: int) -> float:
        return 0.020 if batch_size <= 1 else (0.016 + 0.0055 * float(batch_size))

    dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    moe_config = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "full_attention_interval": 4,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
        },
    }
    moe_profile = ModelMemoryProfile(
        model_weights_bytes=int(36.7 * GIB),
        block_drafter_bytes=488_131_072,
        has_mtp=True,
        config=moe_config,
    )
    cfg_moe = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=moe_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=False,
    )

    class _MixedHooks:
        def __init__(
            self,
            clock: _FakeClock,
            *,
            cached_by_req: dict[str, int] | None = None,
            restore_s_by_req: dict[str, float] | None = None,
        ) -> None:
            self.clock = clock
            self.cached_by_req = dict(cached_by_req or {})
            self.restore_s_by_req = dict(restore_s_by_req or {})
            self.suspended_solo = True
            self.suspended_solo_unread = 0
            self.suspended_solo_rows = 0
            self.prefill_log: list[tuple[str, int, float]] = []
            self.decode_times: dict[str, list[float]] = {}

        def prefill_chunk(
            self, slot: V3Slot, *, token_budget: int, context: RoundContext
        ) -> V3PrefillStepResult:
            del context
            rid = slot.request_id
            non_compute = 0.0
            if rid in self.cached_by_req and slot.prompt_tokens_done == 0:
                restored = self.cached_by_req.pop(rid)
                slot.prompt_tokens_done = min(slot.prompt_len, restored)
                slot.prefix_restored_tokens = restored
                non_compute = self.restore_s_by_req.pop(rid, 0.0)
            rem = slot.remaining_prefill_tokens
            take = min(rem, max(1, int(token_budget))) if rem > 0 else 0
            compute_dt = _moe35b_prefill_s(take, slot.prompt_tokens_done) if take > 0 else 0.004
            wall_dt = compute_dt + non_compute
            self.clock.advance(wall_dt)
            self.prefill_log.append((rid, take, wall_dt))
            done = (slot.prompt_tokens_done + take) >= slot.prompt_len
            if done:
                self.decode_times.setdefault(rid, []).append(self.clock.t)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=done,
                first_token_emitted=done,
                finished=False,
                compute_elapsed_s=compute_dt,
                non_compute_elapsed_s=non_compute,
            )

        def decode_microbatch(
            self, microbatch: Any, *, contexts: tuple[RoundContext, ...]
        ) -> list[V3DecodeStepResult]:
            del contexts
            self.clock.advance(_moe35b_decode_s(microbatch.batch_size))
            out: list[V3DecodeStepResult] = []
            for s in microbatch.slots:
                self.decode_times.setdefault(s.request_id, []).append(self.clock.t)
                gen = min(2, max(1, s.max_tokens - s.tokens_generated))
                fin = (s.tokens_generated + gen) >= s.max_tokens
                out.append(
                    V3DecodeStepResult(
                        slot_id=s.slot_id,
                        generated_tokens=gen,
                        finished=fin,
                        stop_reason=StopReason.MAX_TOKENS if fin else StopReason.NONE,
                    )
                )
            return out

        def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
            del slot, context

    def _run_mixed_cold(readers: int, rd: float, length: int) -> tuple[int, float, float]:
        clock = _FakeClock()
        hooks = _MixedHooks(clock)
        adapter = V3ServerSchedulerAdapter(config=cfg_moe, hooks=hooks, clock=clock)
        sched = adapter.scheduler
        state = SimpleNamespace(
            v3_scheduler=adapter,
            model_scheduler=None,
            runtime=SimpleNamespace(model=None),
        )
        sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(
            cfg_moe, moe_config, 1_048_576, growth_guard=lambda *_: True
        )
        hooks.suspended_solo_rows = sched.qwen4_capacity.solo_rows(71, 24, 0)
        for _ in range(8):
            sched.record_external_prefill(0.00018 * 2048, tokens=2048)

        active = sched.submit(
            V3RequestSpec(request_id="active", prompt_ids=[2] * 128, max_tokens=384, verify_width=4)
        )
        for _ in range(6):
            clock.advance(rd)
            assert srv._maybe_yield_serial_to_v3_step(state, decode_elapsed_s=rd) == 1
        assert active.last_decode_s == clock.t and active.tokens_generated > 0

        t0 = clock.t
        before_gen = active.tokens_generated
        before_reads = len(hooks.prefill_log)
        for j in range(readers):
            sched.submit(
                V3RequestSpec(request_id=f"r{j}", prompt_ids=[10 + j] * length, max_tokens=48, verify_width=4)
            )
        for _ in range(200):
            clock.advance(rd)
            assert srv._maybe_yield_serial_to_v3_step(state, decode_elapsed_s=rd) == 1
            if active.tokens_generated > before_gen:
                break
        assert active.tokens_generated > before_gen and active.error is None
        first_reads = len(hooks.prefill_log) - before_reads
        first_wait_ms = (clock.t - t0) * 1000.0

        # Continue running steady state to confirm no delayed starvation wave.
        for _ in range(60):
            if active.is_terminal:
                break
            clock.advance(rd)
            srv._maybe_yield_serial_to_v3_step(state, decode_elapsed_s=rd)
        act_ts = [t for t in hooks.decode_times["active"] if t >= t0]
        steady_max_ms = max((b - a) * 1000.0 for a, b in zip(act_ts, act_ts[1:]))
        return first_reads, first_wait_ms, steady_max_ms

    for readers, rd, length in (
        (14, 0.030, 4096),
        (14, 0.030, 12_349),
        (6, 0.040, 4096),
    ):
        reads, wait_ms, steady_ms = _run_mixed_cold(readers, rd, length)
        assert reads == 1, f"{readers}x{length}@{rd*1000:.0f}ms ran {reads} reads before V3 decode"
        assert wait_ms <= 190.0, f"{readers}x{length}@{rd*1000:.0f}ms waited {wait_ms:.1f}ms (>190ms)"
        assert steady_ms < 235.0, f"{readers}x{length}@{rd*1000:.0f}ms steady max {steady_ms:.1f}ms"

    # Mixed 6 warm arrivals (13,674 cached, 553 new, 50 ms restore) + 16.5 ms solo + V3 peer.
    clock_w = _FakeClock()
    cached_w = {f"w{j}": 13_674 for j in range(6)}
    hooks_w = _MixedHooks(
        clock_w,
        cached_by_req=cached_w,
        restore_s_by_req={k: 0.050 for k in cached_w},
    )
    adapter_w = V3ServerSchedulerAdapter(config=cfg_moe, hooks=hooks_w, clock=clock_w)
    sched_w = adapter_w.scheduler
    state_w = SimpleNamespace(
        v3_scheduler=adapter_w,
        model_scheduler=None,
        runtime=SimpleNamespace(model=None),
    )
    sched_w.qwen4_capacity = Qwen4BatchCapacity.from_plan(
        cfg_moe, moe_config, 1_048_576, growth_guard=lambda *_: True
    )
    hooks_w.suspended_solo_rows = sched_w.qwen4_capacity.solo_rows(71, 24, 0)
    for _ in range(8):
        sched_w.record_external_prefill(0.00018 * 2048, tokens=2048)

    active_w = sched_w.submit(
        V3RequestSpec(request_id="active", prompt_ids=[2] * 128, max_tokens=384, verify_width=4)
    )
    for _ in range(6):
        clock_w.advance(0.0165)
        srv._maybe_yield_serial_to_v3_step(state_w, decode_elapsed_s=0.0165)
    t0_w = clock_w.t
    warms = [
        sched_w.submit(
            V3RequestSpec(request_id=f"w{j}", prompt_ids=[10 + j] * 14_227, max_tokens=384, verify_width=4)
        )
        for j in range(6)
    ]
    for _ in range(600):
        if all(w.first_token_s is not None for w in warms):
            break
        clock_w.advance(0.0165)
        srv._maybe_yield_serial_to_v3_step(state_w, decode_elapsed_s=0.0165)
    assert all(w.first_token_s is not None and w.error is None for w in warms)
    assert active_w.error is None
    warm_gaps_ms = [
        (b - a) * 1000.0
        for ts in hooks_w.decode_times.values()
        for a, b in zip([t for t in ts if t >= t0_w], [t for t in ts if t >= t0_w][1:])
    ]
    assert warm_gaps_ms
    assert max(warm_gaps_ms) < 235.0, f"mixed 6-warm max gap regressed: {max(warm_gaps_ms):.1f}ms"


def test_wide_16_and_24_client_warm_restore_keeps_decode_gaps_under_235ms() -> None:
    """16- and 24-client warm restores tighten first-read chunk width above the 128-tok knee to stay < 235 ms."""
    from mtplx.memory_plan import GIB, ModelMemoryProfile

    def _moe35b_prefill_s(tokens: int, kv_len: int) -> float:
        depth = 1.0 + (kv_len / 128_000.0) * 0.45
        return (0.050 + 0.00018 * float(tokens)) * depth

    def _moe35b_decode_s(batch_size: int) -> float:
        return 0.020 if batch_size <= 1 else (0.016 + 0.0055 * float(batch_size))

    dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    moe_profile = ModelMemoryProfile(
        model_weights_bytes=int(36.7 * GIB),
        block_drafter_bytes=488_131_072,
        has_mtp=True,
        config={
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
            },
        },
    )
    cfg_moe = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=moe_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=False,
    )

    class _WideWarmHooks:
        def __init__(self, clock: _FakeClock, n_clients: int, *, verify_width: int = 4) -> None:
            self.clock = clock
            self.verify_width = int(verify_width)
            self.cached_by_req = {f"w_{i}": 13_674 for i in range(n_clients)}
            self.restore_s_by_req = {f"w_{i}": 0.050 for i in range(n_clients)}
            self.awaiting_first_suffix = {f"w_{i}" for i in range(n_clients)}
            self.first_chunks: list[int] = []
            self.restore_yields: int = 0
            self.decode_times: dict[str, list[float]] = {}

        def prefill_chunk(
            self, slot: V3Slot, *, token_budget: int, context: RoundContext
        ) -> V3PrefillStepResult:
            rid = slot.request_id
            non_compute = 0.0
            is_first_warm = rid in self.cached_by_req and slot.prompt_tokens_done == 0
            if is_first_warm:
                restored = self.cached_by_req.pop(rid)
                slot.prompt_tokens_done = min(slot.prompt_len, restored)
                slot.prefix_restored_tokens = restored
                non_compute = self.restore_s_by_req.pop(rid, 0.0)
            rem = slot.remaining_prefill_tokens
            take = min(rem, max(1, int(token_budget))) if rem > 0 else 0
            if (
                is_first_warm
                and take > 0
                and callable(context.should_yield_after_restore)
                and context.should_yield_after_restore(
                    non_compute, take, slot.prompt_tokens_done
                )
            ):
                self.clock.advance(non_compute)
                self.restore_yields += 1
                return V3PrefillStepResult(
                    tokens_consumed=0,
                    done_prefill=False,
                    first_token_emitted=False,
                    finished=False,
                    compute_elapsed_s=0.0,
                    non_compute_elapsed_s=non_compute,
                    yield_to_decode=True,
                )
            compute_dt = _moe35b_prefill_s(take, slot.prompt_tokens_done) if take > 0 else 0.004
            self.clock.advance(compute_dt + non_compute)
            if rid in self.awaiting_first_suffix and take > 0:
                self.awaiting_first_suffix.remove(rid)
                self.first_chunks.append(take)
            done = (slot.prompt_tokens_done + take) >= slot.prompt_len
            if done:
                self.decode_times.setdefault(rid, []).append(self.clock.t)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=done,
                first_token_emitted=done,
                finished=False,
                compute_elapsed_s=compute_dt,
                non_compute_elapsed_s=non_compute,
            )

        def decode_microbatch(
            self, microbatch: Any, *, contexts: tuple[RoundContext, ...]
        ) -> list[V3DecodeStepResult]:
            del contexts
            self.clock.advance(_moe35b_decode_s(microbatch.batch_size))
            out: list[V3DecodeStepResult] = []
            step_toks = 1 if self.verify_width <= 1 else 2
            for s in microbatch.slots:
                self.decode_times.setdefault(s.request_id, []).append(self.clock.t)
                gen = min(step_toks, max(1, s.max_tokens - s.tokens_generated))
                fin = (s.tokens_generated + gen) >= s.max_tokens
                out.append(
                    V3DecodeStepResult(
                        slot_id=s.slot_id,
                        generated_tokens=gen,
                        finished=fin,
                        stop_reason=StopReason.MAX_TOKENS if fin else StopReason.NONE,
                    )
                )
            return out

        def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
            del slot, context

    # Strict < 250 ms (0 pauses >= 250 ms) across ALL regimes:
    # 16-client live, 24-client 16-lane parity, 24-client full-width (width-4,
    # 16+7 split microbatches), and 24-client autoregressive (width-1, matching
    # live B>=6 AR collapse) via budgeted post-restore yield.
    from dataclasses import replace as _dc_replace

    cfg_moe_16 = _dc_replace(cfg_moe, max_lanes=16)
    cases = (
        (16, cfg_moe, 4, 10.0, 235.0, 3, False),
        (24, cfg_moe_16, 4, 35.0, 235.0, 3, None),
        (24, cfg_moe, 4, 20.0, 240.0, 5, True),
        (24, cfg_moe, 1, 18.0, 235.0, 5, True),
    )
    for (
        n_clients,
        case_cfg,
        verify_width,
        max_last_ttft_s,
        max_gap_ms,
        max_chunks,
        expect_yields,
    ) in cases:
        clock = _FakeClock()
        hooks = _WideWarmHooks(clock, n_clients, verify_width=verify_width)
        sched = V3ContinuousScheduler(config=case_cfg, hooks=hooks, clock=clock)
        sched.submit(V3RequestSpec(request_id="seed", prompt_ids=tuple(range(13_674)), max_tokens=2))
        sched.run_until_idle()
        t0 = clock.t
        slots = [
            sched.submit(
                V3RequestSpec(
                    request_id=f"w_{i}",
                    prompt_ids=[100 + i] * 14_227,
                    max_tokens=384,
                    verify_width=verify_width,
                )
            )
            for i in range(n_clients)
        ]
        sched.run_until_idle()
        assert all(s.first_token_s is not None and s.error is None for s in slots)
        gaps_ms = [
            (b - a) * 1000.0
            for s in slots
            for a, b in zip(hooks.decode_times[s.request_id], hooks.decode_times[s.request_id][1:])
        ]
        assert gaps_ms
        assert max(gaps_ms) < max_gap_ms, (
            f"{n_clients}-client (max_lanes={case_cfg.max_lanes}, w={verify_width}) warm max gap "
            f"exceeded {max_gap_ms}ms: {max(gaps_ms):.3f}ms"
        )
        assert sum(g >= 250.0 for g in gaps_ms) == 0, (
            f"{n_clients}-client (max_lanes={case_cfg.max_lanes}, w={verify_width}) had "
            f"{sum(g >= 250.0 for g in gaps_ms)} decode gaps >= 250ms (max={max(gaps_ms):.3f}ms)"
        )
        if expect_yields is False:
            assert hooks.restore_yields == 0, (
                f"unexpected restore yield at {n_clients} clients: {hooks.restore_yields}"
            )
        elif expect_yields is True:
            assert hooks.restore_yields > 0
        assert all(sz >= 128 for sz in hooks.first_chunks), (
            f"wide warm first chunk collapsed below 128-tok knee: {hooks.first_chunks}"
        )
        # Early B<=8 warm clients stay untouched at 320 tokens (slot 0 runs uncontended at 553).
        assert hooks.first_chunks[1:8] == [320] * 7, f"B<=8 unexpectedly tightened: {hooks.first_chunks[:9]}"
        assert max(s.prefill_chunks_run for s in slots) <= max_chunks
        last_ttft_s = max(s.first_token_s - t0 for s in slots if s.first_token_s is not None)
        assert last_ttft_s < max_last_ttft_s, f"{n_clients}-client last TTFT regressed: {last_ttft_s:.2f}s"


def test_qwen4_driver_partial_warm_restore_yields_under_budget_and_skips_solo_tiny_cold() -> None:
    """Real Qwen4 driver yields cleanly after slow partial restore under wide decode, never on solo/tiny/cold."""
    from threading import Lock
    from types import SimpleNamespace
    from unittest.mock import patch

    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    from mtplx.batching.v3_scheduler import Qwen4SlotExecutionState, RequestPhase, V3Slot
    from mtplx.memory_plan import GIB, ModelMemoryProfile
    from mtplx.server import openai as srv
    from mtplx.session_bank import SessionBank

    dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
    moe_profile = ModelMemoryProfile(
        model_weights_bytes=int(36.7 * GIB),
        block_drafter_bytes=488_131_072,
        has_mtp=True,
        config={
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
            },
        },
    )
    cfg = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=moe_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=False,
    )
    clock = _FakeClock()

    class _NoopHooks:
        def prefill_chunk(self, slot: V3Slot, *, token_budget: int, context: RoundContext) -> V3PrefillStepResult:
            del slot, token_budget, context
            return V3PrefillStepResult(tokens_consumed=1, done_prefill=True, first_token_emitted=True)

        def decode_microbatch(self, microbatch: Any, *, contexts: tuple[RoundContext, ...]) -> list[V3DecodeStepResult]:
            del contexts
            return [V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=1, finished=True) for s in microbatch.slots]

        def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
            del slot, context

    sched = V3ContinuousScheduler(config=cfg, hooks=_NoopHooks(), clock=clock)

    # 1. Solo (0 active decoders): NEVER yield even on 50 ms restore.
    assert sched.should_yield_after_partial_restore(0.050, 128, kv_len=13_674) is False

    # 2. Seed an active wide decode cohort (last_decode_time_s = 142.5 ms).
    dec_slot = sched.submit(
        V3RequestSpec(request_id="dec-0", prompt_ids=(1, 2, 3), max_tokens=64)
    )
    sched._waiting.clear()
    dec_slot.phase = RequestPhase.DECODE_READY
    sched._decode_ready.append(dec_slot)
    sched._last_decode_time_s = 0.1425
    sched._ewma_prefill_fixed_s = 0.0524
    sched._ewma_prefill_s_per_tok = 0.0001887
    sched._ewma_affine_samples = 2

    # Tiny restore (<= 10 ms) or 0 suffix tokens: NEVER yield.
    assert sched.should_yield_after_partial_restore(0.005, 128, kv_len=13_674) is False
    assert sched.should_yield_after_partial_restore(0.050, 0, kv_len=13_674) is False
    # 50 ms restore + 76.55 ms suffix + 142.5 ms decode = 269.05 ms > 230 ms -> YIELD!
    pf_slot = sched.submit(
        V3RequestSpec(request_id="pf-warm", prompt_ids=tuple(range(600)), max_tokens=16)
    )
    pf_slot.phase = RequestPhase.PREFILLING
    assert sched.should_yield_after_partial_restore(0.050, 128, kv_len=13_674, slot=pf_slot) is True
    # Already yielded once -> never yields twice for the same slot.
    pf_slot.warm_restore_yielded = True
    assert sched.should_yield_after_partial_restore(0.050, 128, kv_len=13_674, slot=pf_slot) is False

    # Narrow decode cohort (60 ms): 60 + 50 + 76.55 = 186.55 ms <= 230 ms -> NEVER yield.
    sched._last_decode_time_s = 0.060
    pf_slot.warm_restore_yielded = False
    assert sched.should_yield_after_partial_restore(0.050, 128, kv_len=13_674, slot=pf_slot) is False

    # 3. Real _Qwen4BatchedExecutionDriver.prefill_fn yields after partial restore on turn 1
    #    (zero forward calls) and executes suffix cleanly on turn 2 without re-restoring.
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        class _MiniModel:
            vocab = 16

            def __init__(self) -> None:
                self.calls: list[int] = []
                self.model = SimpleNamespace(
                    embed_tokens=lambda ids: mx.zeros((*ids.shape, 8), dtype=mx.float32),
                    _last_widened=None,
                )

            def make_cache(self):
                return [KVCache(), ArraysCache(size=2)]

            def __call__(self, x, cache=None, input_embeddings=None):
                del cache, input_embeddings
                self.calls.append(int(x.shape[1]))
                return mx.zeros((1, int(x.shape[1]), self.vocab), dtype=mx.float32)

        model = _MiniModel()
        state = SimpleNamespace(
            runtime=SimpleNamespace(
                model=model,
                model_path="qwen4",
                mtp_enabled=False,
                qwen4_fixed_m4_compiled_verify=False,
            ),
            args=SimpleNamespace(preserve_thinking="on", strip_assistant_reasoning_history=False),
            lock=Lock(),
            template_hash="tmpl-v1",
            draft_head_identity="head-v1",
            sessions=None,
        )
        driver = srv._Qwen4BatchedExecutionDriver(state, model, model)
        bank = SessionBank()
        restore_calls = 0

        def _fake_best_prefix(**_kw):
            nonlocal restore_calls
            restore_calls += 1
            restored_cache = model.make_cache()
            restored_cache[0].offset = 400
            return SimpleNamespace(
                cache=restored_cache,
                logits=None,
                hidden=None,
                mtp_history_cache=None,
                entry=SimpleNamespace(gdn_boundaries=(), has_recurrent=False),
                cache_source="ssd",
                restore_mode="clone",
            ), 400

        yield_checks: list[tuple[float, int, int]] = []
        t_vals = iter([100.0, 100.060, 100.200, 100.210, 100.220, 100.230])

        def _should_yield(restore_s: float, n_tok: int, kv_l: int) -> bool:
            yield_checks.append((restore_s, n_tok, kv_l))
            return restore_s > 0.010

        slot_drv = sched.submit(
            V3RequestSpec(request_id="drv-warm", prompt_ids=tuple(range(528)), max_tokens=8)
        )
        slot_drv.slot_id = 9
        slot_drv.phase = RequestPhase.PREFILLING
        slot_state = Qwen4SlotExecutionState(slot_id=9, request_id="drv-warm", prompt_len=528)
        ctx = RoundContext(
            slot_id=9,
            generation=0,
            request_id="drv-warm",
            phase="prefill",
            prefill_len=528,
            prefill_done=0,
            request_width=128,
            should_yield_after_restore=_should_yield,
        )
        with (
            patch.object(driver, "_resolve_session_bank", return_value=bank),
            patch.object(driver, "_restore_v3_best_prefix", side_effect=_fake_best_prefix),
            patch.object(srv.time, "perf_counter", side_effect=lambda: next(t_vals, 100.250)),
        ):
            res1 = driver.prefill_fn(slot_state, slot_drv, 128, ctx)
            assert res1.yield_to_decode is True
            assert res1.tokens_consumed == 0
            assert res1.done_prefill is False
            assert res1.non_compute_elapsed_s >= 0.050
            assert slot_drv.prefix_restored_tokens == 400
            assert slot_drv.prompt_tokens_done == 400
            assert restore_calls == 1
            assert model.calls == []
            assert len(yield_checks) == 1 and yield_checks[0][1:] == (128, 400)

            # Turn 2: runs the 128-token suffix directly without re-restoring or yielding again.
            res2 = driver.prefill_fn(slot_state, slot_drv, 128, ctx)
            assert res2.yield_to_decode is False
            assert res2.tokens_consumed == 128
            assert res2.done_prefill is True
            assert restore_calls == 1
            assert model.calls == [128]
            assert len(yield_checks) == 1
    finally:
        mx.set_default_device(prev_dev)


def test_wide_24_client_real_packed_prefill_keeps_decode_gaps_under_250ms() -> None:
    """Real packed prefill bridge keeps 24-client decode gaps < 250 ms with nonzero packed batches."""
    import threading
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import patch

    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    from mtplx.batching.admission import Qwen4PagedCapacity
    from mtplx.batching.v3_scheduler import Qwen4ConcurrentBatchCoordinator
    from mtplx.memory_plan import GIB, ModelMemoryProfile
    from mtplx.server import openai as srv
    from mtplx.session_bank import SessionBank

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        def _moe35b_prefill_s(tokens: int, kv_len: int) -> float:
            depth = 1.0 + (kv_len / 128_000.0) * 0.45
            return (0.050 + 0.00018 * float(tokens)) * depth

        def _moe35b_decode_s(batch_size: int) -> float:
            return 0.020 if batch_size <= 1 else (0.016 + 0.0055 * float(batch_size))

        dev_m5 = device_work_profile_for_chip("Apple M5 Max", gpu_cores=40)
        moe_profile = ModelMemoryProfile(
            model_weights_bytes=int(36.7 * GIB),
            block_drafter_bytes=488_131_072,
            has_mtp=True,
            config={
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                },
            },
        )
        cfg_moe = V3SchedulerConfig.from_memory_plan(
            ram_gb=128,
            model_profile=moe_profile,
            context_len=32_768,
            device_profile=dev_m5,
            enable_cow_prefix=True,
        )

        for width in (4, 1):
            clock = _FakeClock()
            decode_times: dict[str, list[float]] = {}

            class _PackedDecodeHooks:
                def decode_microbatch(self, microbatch, *, contexts):
                    clock.advance(_moe35b_decode_s(len(microbatch.slots)))
                    out = []
                    for s in microbatch.slots:
                        decode_times.setdefault(s.request_id, []).append(clock.t)
                        gen = min(width, max(1, s.max_tokens - s.tokens_generated))
                        fin = (s.tokens_generated + gen) >= s.max_tokens
                        out.append(
                            V3DecodeStepResult(
                                slot_id=s.slot_id,
                                generated_tokens=gen,
                                accepted_draft_tokens=max(0, gen - 1),
                                finished=fin,
                                stop_reason=StopReason.MAX_TOKENS if fin else StopReason.NONE,
                            )
                        )
                    return out

                def postcommit(self, slot, *, context):
                    return None

            hooks = _PackedDecodeHooks()
            sched = V3ContinuousScheduler(config=replace(cfg_moe, max_lanes=24), hooks=hooks, clock=clock)
            sched.qwen4_capacity = Qwen4PagedCapacity(
                bytes_per_row=27588,
                fixed_bytes=199458816,
                budget_bytes=69424119808,
                context_rows=1052672,
                growth_guard=lambda _p, _s: True,
                has_mtp=True,
                ar_cutoff_batch=6,
            )

            class _SyntheticModel:
                model = SimpleNamespace(
                    embed_tokens=lambda ids: mx.zeros((*ids.shape, 8)), _last_widened=None
                )

                def make_cache(self):
                    return [KVCache(), ArraysCache(size=2)]

                def __call__(self, x, cache, **_kw):
                    start = int(cache[0].offset)
                    cache[0].offset += int(x.shape[1])
                    clock.advance(_moe35b_prefill_s(int(x.shape[1]), start))
                    return mx.zeros((1, int(x.shape[1]), 16))

                def forward_packed_prefill(self, ids, parts, caches, return_hidden):
                    starts = []
                    for c, p in zip(caches, parts):
                        starts.append(int(c[0].offset))
                        c[0].offset += int(p.end - p.start)
                    clock.advance(_moe35b_prefill_s(len(ids), max(starts)))
                    logits = [mx.zeros((1, 1, 16)) if p.is_final_chunk else None for p in parts]
                    if return_hidden:
                        return logits, [mx.zeros((1, p.end - p.start, 8)) for p in parts]
                    return logits

            model = _SyntheticModel()
            state = SimpleNamespace(
                runtime=SimpleNamespace(
                    model=model,
                    model_path="qwen4",
                    mtp_enabled=False,
                    qwen4_fixed_m4_compiled_verify=False,
                ),
                args=SimpleNamespace(
                    generation_mode="ar",
                    preserve_thinking="on",
                    strip_assistant_reasoning_history=False,
                ),
                lock=threading.Lock(),
                sessions=None,
                session_bank=SessionBank(),
                v3_scheduler=SimpleNamespace(scheduler=sched),
            )
            drv = srv._Qwen4BatchedExecutionDriver(state, model, model)

            def _fake_restore(*, slot, **_kw):
                c = model.make_cache()
                c[0].offset = 13_674
                clock.advance(0.050)
                return (
                    SimpleNamespace(
                        cache=c,
                        logits=None,
                        hidden=None,
                        mtp_history_cache=None,
                        entry=SimpleNamespace(gdn_boundaries=(), has_recurrent=False),
                        cache_source="ram",
                        restore_mode="clone",
                    ),
                    13_674,
                )

            drv._restore_v3_best_prefix = _fake_restore
            coord = Qwen4ConcurrentBatchCoordinator(
                prefill_fn=drv.prefill_fn,
                prefill_packed_fn=drv.prefill_packed_fn,
                batched_decode_fn=drv.batched_decode_fn,
                free_slot_state_fn=drv.free_slot_state_fn,
            )
            bridge = object.__new__(srv._ServerV3SchedulerHooks)
            bridge.state = state
            bridge.qwen4_coordinator = coord
            bridge.qwen4_driver = drv

            def _note(slot, res):
                if res.first_token_emitted:
                    decode_times.setdefault(slot.request_id, []).append(clock.t)
                return res

            def _packed(batch):
                res_map = bridge.prefill_packed_batch(batch)
                for sl in batch.slots:
                    if sl.slot_id in res_map:
                        _note(sl, res_map[sl.slot_id])
                return res_map

            hooks.prefill_chunk = lambda slot, **kw: _note(slot, bridge.prefill_chunk(slot, **kw))
            hooks.supports_packed_prefill = bridge.supports_packed_prefill
            hooks.prefill_packed_batch = _packed

            slots = [
                sched.submit(
                    V3RequestSpec(
                        request_id=f"pw_{i}",
                        shared_prefix_tokens=13_470,
                        prompt_ids=[42] * 13_470 + [100 + i] * (13_674 + 553 - 13_470),
                        max_tokens=128,
                        verify_width=width,
                        metadata={
                            "generation_kwargs": {
                                "commit_prompt_prefix_to_bank": False,
                                "commit_final_state_to_bank": False,
                                "capture_final_state": False,
                            }
                        },
                    )
                )
                for i in range(24)
            ]
            with patch.object(
                srv, "time", SimpleNamespace(perf_counter=clock, monotonic=clock)
            ):
                sched.run_until_idle()
            assert drv.packed_prefill_batches > 0
            assert all(s.is_terminal and s.error is None and s.tokens_generated == 128 for s in slots)
            gaps = [
                (b - a) * 1000.0
                for s in slots
                for a, b in zip(decode_times[s.request_id], decode_times[s.request_id][1:])
            ]
            assert gaps and sum(g >= 250.0 for g in gaps) == 0, (
                f"24-client real packed bridge (w={width}) exceeded 250ms: max={max(gaps):.2f}ms"
            )
    finally:
        mx.set_default_device(prev_dev)
