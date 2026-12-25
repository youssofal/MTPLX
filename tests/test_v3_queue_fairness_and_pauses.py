"""Scoped CPU-only regression tests for V3 scheduler queue fairness, bounded
priority overrides, honest warm metadata, real-clock progress, and pause guards.
"""

from __future__ import annotations

import pytest

from mtplx.batching.admission import Qwen4BatchCapacity
from mtplx.batching.state import RequestPhase, RequestPriority
from mtplx.batching.v3_scheduler import (
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    device_work_profile_for_chip,
)
from mtplx.engine.contracts import StopReason


class _TickingClock:
    def __init__(self, start: float = 0.0, *, tick_s: float = 0.0) -> None:
        self._now = float(start)
        self._tick_s = max(0.0, float(tick_s))

    def __call__(self) -> float:
        if self._tick_s > 0.0:
            self._now += self._tick_s
        return self._now

    def advance(self, dt: float) -> None:
        self._now += max(0.0, float(dt))


class _TimedHooks:
    def __init__(self, clock: _TickingClock, *, cached_by_req=None, prefill_ms_fn=None, decode_ms_fn=None) -> None:
        self.clock = clock
        self.cached_by_req: dict[str, int] = dict(cached_by_req or {})
        self.prefill_ms_fn = prefill_ms_fn or (
            lambda n, kv: 15.0 if n == 0 else (75.0 if n < 64 else 40.0 + 0.34 * n + 0.008 * kv * (n / 512.0))
        )
        self.decode_ms_fn = decode_ms_fn or (lambda b: 20.0 + 3.0 * b)
        self.prefill_calls: list[tuple[str, int, int, float]] = []
        self.decode_batches: list[int] = []
        self.last_decode_t: dict[str, float] = {}
        self.max_decode_pause_s: float = 0.0

    def prefill_chunk(self, slot, *, token_budget: int, context) -> V3PrefillStepResult:
        del context
        cached = self.cached_by_req.pop(slot.request_id, 0)
        if cached > slot.prompt_tokens_done:
            slot.prompt_tokens_done = min(slot.prompt_len, cached)
            slot.prefix_restored_tokens = cached
        rem = slot.remaining_prefill_tokens
        n = min(rem, token_budget) if rem > 0 else 0
        kv = slot.prompt_tokens_done
        dt = self.prefill_ms_fn(n, kv) / 1000.0
        self.clock.advance(dt)
        self.prefill_calls.append((slot.request_id, n, kv, dt))
        done = (slot.prompt_tokens_done + n) >= slot.prompt_len
        fin = done and slot.max_tokens <= 1
        return V3PrefillStepResult(
            tokens_consumed=n,
            done_prefill=done,
            first_token_emitted=done,
            finished=fin,
            stop_reason=StopReason.MAX_TOKENS if fin else StopReason.NONE,
        )

    def decode_microbatch(self, mb, *, contexts) -> list[V3DecodeStepResult]:
        del contexts
        self.clock.advance(self.decode_ms_fn(mb.batch_size) / 1000.0)
        now = self.clock()
        self.decode_batches.append(mb.batch_size)
        out: list[V3DecodeStepResult] = []
        for s in mb.slots:
            prev = self.last_decode_t.get(s.request_id)
            if prev is not None and now - prev > self.max_decode_pause_s:
                self.max_decode_pause_s = now - prev
            self.last_decode_t[s.request_id] = now
            gen = min(2, max(1, s.max_tokens - s.tokens_generated))
            fin = (s.tokens_generated + gen) >= s.max_tokens
            out.append(
                V3DecodeStepResult(
                    slot_id=s.slot_id,
                    generated_tokens=gen,
                    accepted_draft_tokens=gen - 1,
                    finished=fin,
                    stop_reason=StopReason.EOS if fin else StopReason.NONE,
                    emitted_token_ids=tuple(10_000 + s.slot_id * 1000 + s.tokens_generated + i for i in range(gen)),
                )
            )
        return out

    def postcommit(self, slot, *, context) -> None:
        del slot, context


def _make_sched(
    clock: _TickingClock,
    hooks: _TimedHooks,
    *,
    pc: int = 1024,
    max_bypasses: int = 4,
    coalesce: bool = False,
) -> V3ContinuousScheduler:
    cfg = V3SchedulerConfig(
        max_lanes=16,
        device_profile=device_work_profile_for_chip("Apple M5 Max"),
        prefill_chunk_tokens=pc,
        max_prefill_bypass_chunks=max_bypasses,
        enable_cow_prefix=False,
        enable_prefix_coalescing=coalesce,
        min_coalesce_prefix_tokens=256,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 10**9, 1_048_576, lambda *_: True)
    return sched


def _start_decoder(sched: V3ContinuousScheduler, rid: str = "dec", max_tokens: int = 200):
    dec = sched.submit(V3RequestSpec(request_id=rid, prompt_ids=[9] * 128, max_tokens=max_tokens, verify_width=4))
    while dec.phase != RequestPhase.DECODE_READY:
        sched.step()
    sched.step()
    return dec


def _switches(calls: list[tuple[str, int, int, float]]) -> int:
    return sum(1 for i in range(1, len(calls)) if calls[i][0] != calls[i - 1][0])


def test_prompts_that_start_together_are_read_one_after_the_other():
    """In turns everybody starts as late as the last one: five agents with 34,700 tokens each had their
    first words after 48, 69, 73, 96 and 99 seconds."""
    clock = _TickingClock(tick_s=0.0002)
    hooks = _TimedHooks(clock)
    sched = _make_sched(clock, hooks, pc=4096)
    alone = 5 * hooks.prefill_ms_fn(4096, 8192) / 1000.0
    agents = [
        sched.submit(V3RequestSpec(request_id=f"a{i}", prompt_ids=[i] * (20_000 + 7 * i), max_tokens=1)) for i in range(5)
    ]
    sched.run_until_idle()
    assert _switches(hooks.prefill_calls) == 4
    for place, agent in enumerate(agents, 1):
        assert agent.first_token_s - agent.submitted_s <= 1.05 * place * alone


@pytest.mark.parametrize("with_live_decoder", [True, False])
def test_eight_normals_plus_tool_burst_bounds_forced_overrides_and_serves_tool5_by_read6(with_live_decoder: bool):
    """R2 burst: 8 older multi-chunk normals N1..N8 then 5 equal-cost 1-read tools T1..T5
    must advance a normal at read 5 and serve T5 by read 6 (never 14 normals ahead of T5)."""
    clock = _TickingClock(tick_s=0.0002)
    cached = {f"T{i}": 3642 for i in range(1, 11)}
    hooks = _TimedHooks(clock, cached_by_req=cached)
    sched = _make_sched(clock, hooks, max_bypasses=4)
    dec = _start_decoder(sched, max_tokens=300) if with_live_decoder else None
    hooks.prefill_calls.clear()

    normals = []
    for i in range(1, 9):
        clock.advance(0.0005)
        normals.append(sched.submit(V3RequestSpec(request_id=f"N{i}", prompt_ids=[100 + i] * 4096, max_tokens=6)))
    tools = []
    for i in range(1, 6):
        clock.advance(0.0005)
        tools.append(sched.submit(V3RequestSpec(
            request_id=f"T{i}", prompt_ids=[200 + i] * 3665, max_tokens=6 if with_live_decoder else 1,
            metadata={"tool_append": True, "request_observability": {
                "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool"],
            }},
        )))

    while any(t.first_token_s is None for t in tools):
        if dec is not None:
            assert not dec.is_terminal
        assert sched.step()

    order = [rid for rid, *_ in hooks.prefill_calls[:6]]
    assert order == ["T1", "T2", "T3", "T4", "N1", "T5"]
    if with_live_decoder:
        # Adaptive stall-budgeted chunking shrinks N1 below the 512-tok ceiling while dec is active.
        assert 0 < normals[0].prompt_tokens_done < 512
    else:
        # Uncontended prefill width stays completely untouched.
        assert normals[0].prompt_tokens_done == 1024
    done_after_first_burst = normals[0].prompt_tokens_done

    # Inject a second burst T6..T10 while N1..N8 remain: tools keep 4:1 service and N1 keeps progressing.
    more_tools = []
    for i in range(6, 11):
        clock.advance(0.0005)
        more_tools.append(sched.submit(V3RequestSpec(
            request_id=f"T{i}", prompt_ids=[200 + i] * 3665, max_tokens=6 if with_live_decoder else 1,
            metadata={"tool_append": True, "request_observability": {
                "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool"],
            }},
        )))
    while any(t.first_token_s is None for t in more_tools):
        assert sched.step()
    all_order = [rid for rid, *_ in hooks.prefill_calls]
    assert all_order.index("T5") + 1 == 6
    assert all_order.index("T10") + 1 <= 12
    assert normals[0].prompt_tokens_done > done_after_first_burst
    if not with_live_decoder:
        assert normals[0].prompt_tokens_done >= 2048
    sched.run_until_idle()
    assert all(s.phase == RequestPhase.FINISHED for s in (*normals, *tools, *more_tools))


def test_over_budget_cold_prefill_progresses_on_positive_ticks_first_during_and_after_tools():
    """Positive real-time clock ticks + over-budget chunks never starve cold work behind a long
    decoder: first (before tools), during warm tool/user turns, and after tools."""
    clock = _TickingClock(tick_s=0.0005)
    hooks = _TimedHooks(
        clock,
        cached_by_req={"warm_tool": 3642, "warm_user": 3750},
        prefill_ms_fn=lambda n, kv: 75.0 if n < 64 else 350.0,
    )
    # A driver that cannot pause and takes 350 ms for any chunk still gets its turn.
    sched = _make_sched(clock, hooks)
    sched.submit(V3RequestSpec(request_id="seed", prompt_ids=[1] * 512, max_tokens=2))
    sched.run_until_idle()

    # Proportional 50% decode payback for 8 x 350 ms cold chunks (2.8 s) requires a
    # decoder lifetime > 2.8 s (~122 rounds = 244 tokens); 320 keeps dec active throughout.
    dec = _start_decoder(sched, max_tokens=320)
    cold = sched.submit(V3RequestSpec(request_id="cold", prompt_ids=[3] * 4096, max_tokens=20))
    while cold.prompt_tokens_done < 1024:
        assert not dec.is_terminal, "cold starved before tools"
        assert sched.step()
    assert dec.tokens_generated < 80

    warm_tool = sched.submit(V3RequestSpec(
        request_id="warm_tool", prompt_ids=[4] * 3665, max_tokens=10,
        metadata={"tool_append": True, "request_observability": {
            "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool"],
        }},
    ))
    warm_user = sched.submit(V3RequestSpec(
        request_id="warm_user", prompt_ids=[5] * 4039, max_tokens=10,
        metadata={"tool_append": False, "request_observability": {
            "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool", "assistant", "user"],
        }},
    ))
    hooks.prefill_calls.clear()
    while warm_tool.first_token_s is None or warm_user.first_token_s is None:
        assert not dec.is_terminal and sched.step()
    assert {rid for rid, *_ in hooks.prefill_calls[:2]} == {"warm_tool", "warm_user"}

    while cold.first_token_s is None:
        assert not dec.is_terminal, "cold starved after tools"
        assert sched.step()
    assert dec.tokens_generated < dec.max_tokens
    sched.run_until_idle()
    assert all(s.phase == RequestPhase.FINISHED for s in (dec, cold, warm_tool, warm_user))


def test_no_stacking_heavy_reads_including_after_exact_restore_and_honest_exact_w16_coalesce():
    """Never stack a costly 512-tok chunk onto a warm turn (seeded/unseeded) or onto an exact
    restore burst (no guessing a cold peer is warm), while known-exact W=16 still coalesces."""
    for seeded in (False, True):
        clock = _TickingClock(tick_s=0.0005)
        hooks = _TimedHooks(clock, cached_by_req={"warm23": 1000})
        sched = _make_sched(clock, hooks)
        if seeded:
            sched.submit(V3RequestSpec(request_id="seed", prompt_ids=[5] * 512, max_tokens=2))
            sched.run_until_idle()
        dec = _start_decoder(sched, max_tokens=120)
        hooks.max_decode_pause_s = 0.0
        warm23 = sched.submit(V3RequestSpec(request_id="warm23", prompt_ids=[1] * 1023, max_tokens=10, metadata={"tool_append": True}))
        cold512 = sched.submit(V3RequestSpec(request_id="cold512", prompt_ids=[2] * 512, max_tokens=10))
        while cold512.first_token_s is None:
            assert not dec.is_terminal and sched.step()
        sched.run_until_idle()
        assert warm23.phase == RequestPhase.FINISHED and cold512.phase == RequestPhase.FINISHED
        assert hooks.max_decode_pause_s < 0.26

    # Previous peer's exact hit must NOT price a different cold 512-tok request as an exact hit.
    clock_m = _TickingClock(tick_s=0.0002)
    hooks_m = _TimedHooks(clock_m, cached_by_req={f"ex{i}": 234 for i in range(6)})
    sched_m = _make_sched(clock_m, hooks_m)
    sched_m.submit(V3RequestSpec(request_id="seed", prompt_ids=[7] * 512, max_tokens=2))
    sched_m.run_until_idle()
    _start_decoder(sched_m, max_tokens=120)
    hooks_m.max_decode_pause_s = 0.0
    for i in range(6):
        sched_m.submit(V3RequestSpec(
            request_id=f"ex{i}", prompt_ids=[1] * 234, max_tokens=10,
            metadata={"request_observability": {
                "request_session_prefix_diagnostic": {"exact_prefix_match": True, "matched_prefix_len": 234},
            }},
        ))
    cold_after_ex = sched_m.submit(V3RequestSpec(request_id="cold_after_ex", prompt_ids=[8] * 512, max_tokens=10))
    hooks_m.decode_batches.clear()
    sched_m.run_until_idle()
    assert cold_after_ex.phase == RequestPhase.FINISHED
    # Rounds come between the exact restores and the cold read: never all of them in one pause.
    assert max(hooks_m.decode_batches) >= 6 and hooks_m.max_decode_pause_s < 0.25

    # Known exact-match W=16 burst (honest diag metadata) coalesces cleanly without extra ramp-up.
    clock_w = _TickingClock(tick_s=0.0002)
    hooks_w = _TimedHooks(clock_w, cached_by_req={f"w{i}": 234 for i in range(16)})
    sched_w = _make_sched(clock_w, hooks_w)
    sched_w.submit(V3RequestSpec(request_id="seed", prompt_ids=[7] * 234, max_tokens=2))
    sched_w.run_until_idle()
    hooks_w.decode_batches.clear()
    ws = [
        sched_w.submit(V3RequestSpec(
            request_id=f"w{i}", prompt_ids=[1] * 234, max_tokens=20,
            metadata={"request_observability": {
                "request_session_prefix_diagnostic": {"exact_prefix_match": True, "matched_prefix_len": 234},
            }},
        ))
        for i in range(16)
    ]
    sched_w.run_until_idle()
    assert all(s.phase == RequestPhase.FINISHED for s in ws)
    # Several exact restores share one pause, so the group fills within a few rounds.
    assert hooks_w.decode_batches[1] >= 3 and max(hooks_w.decode_batches) >= 14


@pytest.mark.parametrize("with_live_decoder", [False, True])
@pytest.mark.parametrize("zero_work_fg", [False, True])
def test_sustained_priority_traffic_cannot_starve_normal_prefill(with_live_decoder: bool, zero_work_fg: bool):
    """5 queued FOREGROUND jobs continually replaced (1-token finishes or 0-work exact restores)
    with or without a live decoder still guarantee NORMAL progress every <= 5 prefill chunks."""
    clock = _TickingClock(tick_s=0.0002)
    hooks = _TimedHooks(clock, prefill_ms_fn=lambda n, kv: 15.0 if n == 0 else (30.0 if n <= 64 else 120.0))
    sched = _make_sched(clock, hooks, max_bypasses=4)
    if with_live_decoder:
        _start_decoder(sched, max_tokens=200)
    norm = sched.submit(V3RequestSpec(request_id="norm", prompt_ids=[1] * 4096, max_tokens=8))
    fg_i = 0

    def _enqueue_fg() -> None:
        nonlocal fg_i
        rid = f"fg-{fg_i}"
        fg_i += 1
        if zero_work_fg:
            hooks.cached_by_req[rid] = 64
        sched.submit(V3RequestSpec(
            request_id=rid, prompt_ids=[2] * (64 if zero_work_fg else 1),
            max_tokens=1, priority=RequestPriority.FOREGROUND,
        ))

    for _ in range(5):
        _enqueue_fg()
    hooks.prefill_calls.clear()
    for _ in range(400):
        if norm.first_token_s is not None:
            break
        assert sched.step()
        live_fg = sum(1 for s in (*sched._prefill, *sched._waiting) if s.request_id.startswith("fg-"))
        while live_fg < 5 and fg_i < 40:
            _enqueue_fg()
            live_fg += 1

    assert norm.first_token_s is not None
    norm_at = [i + 1 for i, (rid, *_) in enumerate(hooks.prefill_calls) if rid == "norm"]
    assert len(norm_at) >= 4 and norm_at[0] <= 5
    assert max(norm_at[i] - norm_at[i - 1] for i in range(1, len(norm_at))) <= 5

    # Older multi-chunk FOREGROUND must also yield on read 5 to a younger waiting NORMAL.
    c2 = _TickingClock(tick_s=0.0002)
    h2 = _TimedHooks(c2)
    s2 = _make_sched(c2, h2, pc=512, max_bypasses=4)
    fg_long = s2.submit(V3RequestSpec(request_id="fg_long", prompt_ids=[1] * 4096, max_tokens=4, priority=RequestPriority.FOREGROUND))
    c2.advance(0.001)
    norm_young = s2.submit(V3RequestSpec(request_id="norm_young", prompt_ids=[2] * 4096, max_tokens=4))
    for _ in range(5):
        assert s2.step()
    assert [rid for rid, *_ in h2.prefill_calls[:5]] == ["fg_long", "fg_long", "fg_long", "fg_long", "norm_young"]
    assert fg_long.prompt_tokens_done == 2048 and norm_young.prompt_tokens_done == 512


def test_warm_metadata_resolution_uses_existing_metadata_only_with_zero_token_retention():
    """Warm user/tool priority uses ONLY existing metadata (zero token store), suppresses known-long,
    diverged, and bypassed turns, and bounds a header user cache miss to 1 chunk."""
    clock = _TickingClock(tick_s=0.0002)
    hooks = _TimedHooks(clock, cached_by_req={
        "long0": 3102, "long_diag": 3243, "warm_tool": 3642, "warm_user": 3750, "warm_diag": 2962,
    })
    sched = _make_sched(clock, hooks)
    assert not hasattr(sched, "_recent_sessions")
    _start_decoder(sched, max_tokens=400)

    sched.submit(V3RequestSpec(request_id="long0", prompt_ids=[1] * 24_016, max_tokens=20))
    long_diag = sched.submit(V3RequestSpec(
        request_id="long_diag", prompt_ids=[2] * 24_157, max_tokens=20,
        metadata={"tool_append": True, "request_observability": {
            "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool"],
            "request_session_prefix_diagnostic": {"exact_prefix_match": True, "matched_prefix_len": 3243},
        }},
    ))
    diverged = sched.submit(V3RequestSpec(
        request_id="diverged", prompt_ids=[7] * 8192, max_tokens=10,
        metadata={"tool_append": True, "request_observability": {
            "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool"],
            "request_session_prefix_diagnostic": {"exact_prefix_match": False, "matched_prefix_len": 9},
        }},
    ))
    bypass = sched.submit(V3RequestSpec(
        request_id="bypass", prompt_ids=[3] * 8192, max_tokens=10,
        metadata={"tool_append": True, "request_observability": {
            "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool"],
            "request_session_bank_bypass": True,
        }},
    ))
    sched.step()
    assert long_diag.known_uncached_tokens == 20_914 and not long_diag.warm_followup_hint
    assert not diverged.warm_followup_hint and not bypass.warm_followup_hint

    w_tool = sched.submit(V3RequestSpec(request_id="warm_tool", prompt_ids=[4] * 3665, max_tokens=10, metadata={"tool_append": True}))
    w_user = sched.submit(V3RequestSpec(
        request_id="warm_user", prompt_ids=[5] * 4039, max_tokens=10,
        metadata={"request_observability": {
            "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool", "assistant", "user"],
        }},
    ))
    w_diag = sched.submit(V3RequestSpec(
        request_id="warm_diag", prompt_ids=[6] * 3034, max_tokens=10,
        metadata={"request_observability": {
            "live_frontier_result_turn": False, "request_message_roles": ["system", "user", "assistant", "user"],
            "request_session_prefix_diagnostic": {"exact_prefix_match": True, "matched_prefix_len": 2962},
        }},
    ))
    hooks.prefill_calls.clear()
    while any(s.first_token_s is None for s in (w_tool, w_user, w_diag)):
        assert sched.step()
    assert w_diag.known_uncached_tokens == 72
    # One long prompt may take the turn that keeps it from starving. The warm ones go first.
    order = [rid for rid, *_ in hooks.prefill_calls[:5]]
    assert {"warm_tool", "warm_user", "warm_diag"} <= set(order) and order[0].startswith("warm")

    # Bounded miss: header warm user turn that misses cache gets 1 chunk, then yields to shorter cold.
    c2 = _TickingClock()
    s2 = _make_sched(c2, _TimedHooks(c2), pc=512)
    cold_1k = s2.submit(V3RequestSpec(request_id="cold_1k", prompt_ids=[1] * 1024, max_tokens=4))
    miss_u = s2.submit(V3RequestSpec(
        request_id="miss_u", prompt_ids=[2] * 8192, max_tokens=4,
        metadata={"request_observability": {
            "live_frontier_result_turn": True, "request_message_roles": ["system", "user", "assistant", "tool", "assistant", "user"],
        }},
    ))
    assert s2.step() and miss_u.prompt_tokens_done == 512
    assert s2.step() and cold_1k.prompt_tokens_done == 512


def test_fairness_fifo_32k_128k_fast_track_cancel_depth_and_donor_preservation():
    """Preserve equal-read FIFO, idle 32K [9, 36] & 128K [56, 57] at full width on positive ticks,
    non-hijack fast-track, cancel-in-prefill non-stacking, verify_width, and donor boost."""
    # 1. Equal-read Qwen4 FIFO (1548 vs 1547 -> 4 reads each) + non-hijack under _decode_due_s > 0.
    c = _TickingClock(tick_s=0.0002)
    h = _TimedHooks(c)
    s = _make_sched(c, h)
    _start_decoder(s, max_tokens=300)
    h.prefill_calls.clear()
    older = s.submit(V3RequestSpec(request_id="older", prompt_ids=[1] * 1548, max_tokens=6))
    c.advance(0.001)
    younger = s.submit(V3RequestSpec(request_id="younger", prompt_ids=[2] * 1547, max_tokens=6))
    s.run_until_idle()
    assert older.first_token_s < younger.first_token_s and _switches(h.prefill_calls) == 1

    c2 = _TickingClock(tick_s=0.0002)
    s2 = _make_sched(c2, _TimedHooks(c2))
    _start_decoder(s2, max_tokens=200)
    lng = s2.submit(V3RequestSpec(request_id="long", prompt_ids=[1] * 8192, max_tokens=10))
    s2.step()
    s2.step()
    lng_done = lng.prompt_tokens_done
    assert 0 < lng_done <= 1024
    sht = s2.submit(V3RequestSpec(request_id="short", prompt_ids=[2] * 256, max_tokens=10))
    s2.step()
    s2.step()
    assert sht.prompt_tokens_done > 0 and lng.prompt_tokens_done == lng_done

    # 2. Idle dual 32K (x=9) and dual 128K (x=56, 2,048 tokens or wider at any depth) read at full width on positive ticks,
    #    then adapt y's chunks once x starts decoding so x's decode pause stays tightly bounded.
    for prompt_len, expected_x, min_y, max_pause in ((32_765, 9, 36, 0.30), (131_069, 56, 57, 0.70)):
        c3 = _TickingClock(tick_s=0.0002)
        h3 = _TimedHooks(c3)
        s3 = _make_sched(c3, h3, pc=4096)
        x = s3.submit(V3RequestSpec(request_id="x", prompt_ids=[0] * prompt_len, max_tokens=4096, verify_width=4))
        s3.step()
        y = s3.submit(V3RequestSpec(request_id="y", prompt_ids=[1] * prompt_len, max_tokens=4096, verify_width=4))
        for _ in range(8000):
            if y.first_token_s is not None:
                break
            s3.step()
        assert x.prefill_chunks_run == expected_x
        assert y.prefill_chunks_run >= min_y
        assert h3.max_decode_pause_s <= max_pause

    # 3. Cancelled prefill still guards active decoder against stacking and keeps verify_width.
    c4 = _TickingClock(tick_s=0.0002)
    h4 = _TimedHooks(c4)
    orig = h4.prefill_chunk

    def _cancel_pf(slot, *, token_budget, context):
        res = orig(slot, token_budget=token_budget, context=context)
        if slot.request_id == "cancel_me":
            slot.cancel_event.set()
            return V3PrefillStepResult(tokens_consumed=res.tokens_consumed, finished=True, stop_reason=StopReason.CANCELLED)
        return res

    h4.prefill_chunk = _cancel_pf
    s4 = _make_sched(c4, h4)
    s4.submit(V3RequestSpec(request_id="seed", prompt_ids=[1] * 512, max_tokens=2, verify_width=4))
    s4.run_until_idle()
    dec4 = _start_decoder(s4, max_tokens=60)
    h4.max_decode_pause_s = 0.0
    h4.cached_by_req["cancel_me"] = 1000
    cm = s4.submit(V3RequestSpec(request_id="cancel_me", prompt_ids=[3] * 1023, max_tokens=10, verify_width=4, metadata={"tool_append": True}))
    pr = s4.submit(V3RequestSpec(request_id="peer", prompt_ids=[4] * 512, max_tokens=10, verify_width=4))
    s4.run_until_idle()
    assert cm.phase == RequestPhase.CANCELLED and pr.phase == RequestPhase.FINISHED
    assert dec4.verify_width == 4 and pr.verify_width == 4 and h4.max_decode_pause_s < 0.26

    # 4. Prefix leader (donor) with waiting follower keeps donor boost and feeds _coalesced_prefix_tokens.
    c5 = _TickingClock(tick_s=0.0002)
    h5 = _TimedHooks(c5)
    s5 = _make_sched(c5, h5, pc=512, coalesce=True)
    shared = tuple(range(512))
    solo = s5.submit(V3RequestSpec(request_id="solo", prompt_ids=[10] * 1024, max_tokens=4))
    leader = s5.submit(V3RequestSpec(request_id="leader", prompt_ids=shared + (901,) * 512, shared_prefix_tokens=512, max_tokens=4))
    follower = s5.submit(V3RequestSpec(request_id="follower", prompt_ids=shared + (902,) * 512, shared_prefix_tokens=512, max_tokens=4))
    assert s5.step() and h5.prefill_calls[0][0] == "leader"
    s5.run_until_idle()
    assert all(sl.phase == RequestPhase.FINISHED for sl in (solo, leader, follower))
    assert follower.metadata.get("_coalesced_prefix_tokens") == 512 and follower.known_uncached_tokens == 512
