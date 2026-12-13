"""Qwen4 admission under a long allowed answer, including real prefix pressure."""

import pytest

from mtplx.batching.admission import Qwen4BatchCapacity
from mtplx.batching.v3_scheduler import (
    RequestPhase, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig,
)
from test_w2_concurrency_scheduler import DeterministicV3Hooks, VirtualClock


def test_pi_1m_prefix_pressure_preserves_window_and_overlaps_eight_rows():
    # A 1,580-token Pi prompt was refused with only 15,998,087,485 bytes
    # left after two reservations. The follower's suffix quote was 26,967,517,244.
    rate, fixed = 25_718, 135_362_048
    prompt, answer = 1_580, (26_967_517_244 - fixed) // rate
    budget = 69_987_104_055
    cfg = V3SchedulerConfig(
        max_lanes=8, total_kv_budget_bytes=budget, kv_bytes_per_token=rate,
        fixed_slot_bytes=fixed, enable_cow_prefix=False, prefill_chunk_tokens=512,
    )
    model = dict(model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4,
                 num_key_value_heads=2, head_dim=256, indexer_n_heads=4, indexer_head_dim=128)
    hooks = DeterministicV3Hooks()
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(cfg, model, 1_048_576)
    assert sched.qwen4_capacity.bytes_per_row > rate
    slots = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[1] * prompt, max_tokens=answer, verify_width=4,
    )) for i in range(8)]
    for _ in range(50):
        sched.step()
        if all(s.tokens_generated for s in slots):
            break
    assert all(s.max_tokens == answer and s.tokens_generated > 0 for s in slots)
    assert hooks.decode_microbatches[-1]["batch_size"] == 8
    assert sched.stats.refused == 0 and sched.remaining_budget_bytes() > 0
    for s in slots:
        sched.cancel(s.request_id)
    sched.run_until_idle()
    assert sched.remaining_budget_bytes() == budget
    impossible = sched.submit(V3RequestSpec(
        request_id="impossible", prompt_ids=[1], max_tokens=budget // rate + 1,
    ))
    sched.step()
    assert impossible.phase == RequestPhase.FAILED and impossible.admitted_s is None


def test_suspended_owner_holds_headroom_until_it_returns():
    hooks = DeterministicV3Hooks()
    hooks.suspended_solo = True
    cfg = V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=25_000, kv_bytes_per_token=1,
                            enable_cow_prefix=False, enable_prefix_coalescing=False)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 25_000, 8192)
    waiting = sched.submit(V3RequestSpec(request_id="large", prompt_ids=[3] * 6000, max_tokens=8))
    small = sched.submit(V3RequestSpec(request_id="small", prompt_ids=[1], max_tokens=2))
    sched.step()
    assert waiting.phase == RequestPhase.QUEUED and small.admitted_s is not None
    sched.step()
    assert waiting.admission_waits == 1
    hooks.suspended_solo = False
    sched.run_until_idle()
    assert waiting.tokens_generated == 8 and sched.remaining_budget_bytes() == 25_000


def test_bounded_turns_overlap_on_a_small_budget_without_cutting_an_answer():
    model = dict(model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4,
                 num_key_value_heads=2, head_dim=256, indexer_n_heads=4, indexer_head_dim=128)
    cfg = V3SchedulerConfig(
        max_lanes=8, total_kv_budget_bytes=28_000_000_000, kv_bytes_per_token=25_718,
        fixed_slot_bytes=135_362_048, enable_cow_prefix=False, enable_prefix_coalescing=False,
    )
    hooks = DeterministicV3Hooks()
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    cap = sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(cfg, model, 1_048_576)
    hooks.suspended_solo = True
    hooks.suspended_solo_rows = cap.solo_rows(2000, 4000)
    slots = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[i] * 128, max_tokens=128_000,
    )) for i in range(8)]
    for _ in range(10):
        sched.step()
    assert all(s.max_tokens == 128_000 and s.tokens_generated for s in slots)
    assert hooks.decode_microbatches[-1]["batch_size"] == 8
    for s in slots:
        sched.cancel(s.request_id)
    hooks.suspended_solo = False
    oversized = sched.submit(V3RequestSpec(request_id="over", prompt_ids=[1], max_tokens=600_000))
    sched.run_until_idle()
    assert oversized.refusal.reason == "exceeds_total_budget" and oversized.admitted_s is None


def test_draining_reservation_tracks_compact_peers_cancel_and_late_serial_owner():
    cfg = V3SchedulerConfig(max_lanes=3, total_kv_budget_bytes=50_000, kv_bytes_per_token=1,
                            enable_cow_prefix=False, enable_prefix_coalescing=False)
    # Wall-clock descheduling during a read can retire both short peers
    # before the page boundary, bypassing the drain this test exercises.
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock, tokens_per_decode_step=4)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 50_000, 16_384)
    slots = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[i] * n, max_tokens=64, verify_width=4,
    )) for i, n in enumerate((8185, 100, 100))]
    for _ in range(50):
        sched.step()
        if sched._draining:
            break
    assert sched._draining is slots[0]
    assert sched.snapshot()["reserved_bytes"] == 2 * 12_288 + 2 * 4096
    sched.cancel("1")
    assert sched.snapshot()["reserved_bytes"] == 2 * 12_288 + 4096
    hooks.suspended_solo = True
    hooks.suspended_solo_rows = 4096
    sched.step()
    assert sched.snapshot()["reserved_bytes"] == 2 * 12_288 + 2 * 4096
    hooks.suspended_solo_rows = 32_768
    assert not sched.step() and sched.remaining_budget_bytes() == 0
    assert sched.snapshot()["qwen4_deferred_peak_bytes"] > 50_000
    hooks.suspended_solo = False
    sched.run_until_idle()
    assert slots[0].tokens_generated == slots[2].tokens_generated == 64
    assert sched.remaining_budget_bytes() == 50_000


def test_one_blocked_growth_does_not_park_other_decoders():
    hooks = DeterministicV3Hooks(tokens_per_decode_step=4)
    hooks.suspended_solo = True
    hooks.suspended_solo_rows = 4096
    cfg = V3SchedulerConfig(max_lanes=2, total_kv_budget_bytes=26_000, kv_bytes_per_token=1,
                            enable_prefix_coalescing=False, enable_cow_prefix=False)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 26_000, 8192)
    large, small = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[i] * n, max_tokens=256, verify_width=4,
    )) for i, n in enumerate((4089, 128))]
    for _ in range(32):
        assert sched.step()
    assert large.metadata["v3_capacity_waits"] == 1 and large.tokens_generated == 4
    before = small.tokens_generated
    assert sched.step() and small.tokens_generated == before + 4
    hooks.suspended_solo = False
    sched.run_until_idle()
    assert small.tokens_generated == large.tokens_generated == 256


def test_live_join_pause_and_departure_use_admitted_rows_and_private_storage(monkeypatch):
    from types import SimpleNamespace

    import mlx.core as mx
    import numpy as np
    from mtplx.models.qwen4_exp import ArraysCache, QSACache
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    def cache(rows):
        c = QSACache()
        c.kv.offset = rows
        c.kv.keys = mx.arange(rows).reshape(1, 1, rows, 1)
        c.kv.values = c.kv.keys + 1
        c.raw_keys = c.kv.keys[:, 0]
        c.pooled_len = rows // c.ratio
        c.pooled = c.raw_keys[:, :c.pooled_len]
        return c

    driver = _Qwen4BatchedExecutionDriver(SimpleNamespace(), None, None)
    monkeypatch.setattr(driver, "_has_mtp", lambda slot=None: True)
    with mx.stream(mx.cpu):
        for i, n in enumerate((256, 4093, 8192), 1):
            driver._live_slots[i] = SimpleNamespace(reserved_tokens=4096 * i, verify_width=4)
            state = ArraysCache(size=1)
            state[0] = mx.arange(8)[None] + i
            driver._slot_single_caches[i] = [cache(n), state]
            driver._slot_single_mtp_caches[i] = [cache(n - 1)]
            driver._sync_active_cohort(tuple(range(1, i + 1)))
            target, recurrent = driver._active_cache
            expected = (2048, 8192, 12288)[i - 1]
            assert target.keys.shape[2] == target.raw_keys.shape[1] == target.pooled.shape[1] * 4 == expected
            assert driver._active_mtp_cache[0].keys.shape[2] == (2048, 4096, 12288)[i - 1]
        driver._sync_active_cohort((2,))
        assert driver._active_cache[0].keys.shape[2] == 8192
        paused, saved = driver._slot_single_caches[3]
        assert paused.kv.keys.shape[2] == 8192 and saved[0][0, 0].item() == 3
        for a, b in ((paused.kv.keys, target.keys), (saved[0], recurrent[0])):
            assert not np.shares_memory(np.asarray(a), np.asarray(b))
        driver._sync_active_cohort((1, 2, 3))
        driver.release_slot(3)
        driver.release_slot(2)
        assert driver._active_cache[0].keys.shape[2] == 2048
        assert driver._active_cache[0].keys[0, 0, 255, 0].item() == 255
        assert driver._active_cache[1][0][0, 0].item() == 1


@pytest.mark.parametrize("budget,cancel", [(25_000, False), (25_000, True), (50_000, False)])
def test_grow_before_verify_or_pause_at_a_committed_boundary(budget, cancel):
    cfg = V3SchedulerConfig(
        max_lanes=3, total_kv_budget_bytes=budget, kv_bytes_per_token=1,
        enable_prefix_coalescing=False, enable_cow_prefix=False,
    )
    hooks = DeterministicV3Hooks(tokens_per_decode_step=4)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, budget, 8192)
    slots = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[i] * 4089, max_tokens=32, verify_width=4,
    )) for i in range(3)]

    def check(mb, _contexts):
        assert all(s.total_context_tokens + s.verify_width <= s.reserved_tokens for s in mb.slots)
        assert 0 <= sched.snapshot()["reserved_bytes"] <= budget

    hooks.on_decode_hook = check
    for _ in range(100):
        if not sched.has_pending_work():
            break
        assert sched.step()
        if cancel and sched._draining is not None and not any(s.cancel_event.is_set() for s in slots):
            sched.cancel(sched._draining.request_id)
    assert not sched.has_pending_work()
    assert sum(s.phase == RequestPhase.CANCELLED for s in slots) == int(cancel)
    assert all(s.tokens_generated == 32 or s.phase == RequestPhase.CANCELLED for s in slots)
    assert any(s.metadata.get("v3_capacity_drain") for s in slots) == (budget == 25_000)
    assert sched.remaining_budget_bytes() == budget


def test_overdue_cold_prompts_with_the_same_read_cost_keep_arrival_order():
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock, emit_first_on_prefill_done=True)
    cfg = V3SchedulerConfig(max_lanes=8, enable_cow_prefix=False, total_kv_budget_bytes=1_000_000)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 1_000_000, 8192)
    # Eight cold requests, two system prefix lengths. The sixth request used
    # to get its first read after both later arrivals for one extra token.
    slots = []
    for i, n in enumerate((1368, 1368, 1368, 1368, 1547, 1548, 1547, 1547)):
        slots.append(sched.submit(V3RequestSpec(
            request_id=str(i), prompt_ids=[i] * n, shared_prefix_tokens=1217 if i < 4 else 1266,
            max_tokens=128, verify_width=4,
        )))
        if i == 0:
            sched.step()
    sched.run_until_idle()
    assert [s.first_token_s for s in slots[4:]] == sorted(s.first_token_s for s in slots[4:])
    assert all(s.tokens_generated == 128 for s in slots)


def test_live_admission_protects_solo_next_page_and_skips_impossible_requests():
    quotes = []
    hooks = DeterministicV3Hooks()
    hooks.suspended_solo = True
    hooks.suspended_solo_rows = 32_768
    hooks.suspended_solo_unread = 6_000
    cfg = V3SchedulerConfig(max_lanes=2, total_kv_budget_bytes=100_000, kv_bytes_per_token=1,
                            enable_cow_prefix=False, enable_prefix_coalescing=False)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(
        1, 0, 100_000, 1_048_576, lambda peak, slot: quotes.append((slot.request_id, peak)) or True,
    )
    impossible = sched.submit(V3RequestSpec(
        request_id="over", prompt_ids=[1], max_tokens=2, remaining_budget_override=50,
    ))
    peer = sched.submit(V3RequestSpec(request_id="peer", prompt_ids=[2], max_tokens=1_048_575))
    assert sched.step() and impossible.refusal.reason == "exceeds_total_budget"
    assert peer.max_tokens == 1_048_575
    assert quotes == [("peer", 2 * 4096 + 6000 + 16_384)]


def test_live_growth_preserves_idle_snapshots_if_reclaim_cannot_close_gap(monkeypatch):
    from types import SimpleNamespace
    from mtplx.server import openai as server

    # 400 bytes short. Even though the bank holds 1,000, all but 200
    # are protected (in flight or the current request's restore source).
    shrinks = []
    bank = SimpleNamespace(total_nbytes=1000, reclaimable_nbytes=lambda **kw: 200,
                           shrink_for_admission=lambda target, **kw: shrinks.append(target))
    state = SimpleNamespace(metal_memory_caps={"memory_limit_bytes": 10_000}, session_bank=bank)
    driver = server._Qwen4BatchedExecutionDriver(state, None, None)
    monkeypatch.setattr(server, "_mlx_memory_stats_live", lambda: dict(ok=True, active_memory_bytes=9100))
    monkeypatch.setattr(server, "_footprint_floor", lambda *a, **kw: (kw["allocator_bytes"], {}))
    monkeypatch.setattr(server, "_read_system_memory", lambda: None)
    monkeypatch.setattr(server, "_release_allocator_pool", lambda: None)
    slot = SimpleNamespace(metadata={}, prompt_ids=[1])
    assert not driver.growth_fits(1000, slot)
    assert not shrinks
    bank.reclaimable_nbytes = lambda **kw: 400
    assert not driver.growth_fits(1000, slot)  # allocator still reports no room
    assert shrinks == [600]


def test_memory_stop_releases_private_state_without_tail_forward_or_snapshot(monkeypatch):
    from types import SimpleNamespace
    from mtplx.engine.contracts import StopReason
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    calls = []
    slot = SimpleNamespace(stop_reason=StopReason.MAX_TOKENS, prompt_ids=[1], emitted_tokens=[2],
                           metadata={"memory_stop": {"completion_tokens": 1}})
    driver = _Qwen4BatchedExecutionDriver(SimpleNamespace(), lambda *a, **kw: calls.append("tail"), None)
    driver._live_slots[1] = slot
    driver._slot_single_caches[1] = []
    monkeypatch.setattr(driver, "_commit_slot_cache_to_bank", lambda **kw: calls.append("bank"))
    driver.free_slot_state_fn(SimpleNamespace(
        slot_id=1, extra=dict(slot_ref=slot, session_bank=object(), committed_tokens=[1]),
    ))
    assert not calls and not driver._live_slots and not driver._slot_single_caches
    assert slot.emitted_tokens == [2] and slot.metadata["memory_stop"]["completion_tokens"] == 1


def _start_merged_decode(sched):
    assert sched._admit_waiting()
    for _ in range(128):
        if not sched._prefill:
            break
        assert sched._run_one_prefill_chunk()
    assert not sched._prefill and sched._run_decode_round()
    assert all(slot.tokens_generated == 4 for slot in sched._active.values())


@pytest.mark.parametrize("short", [128, 4089])
def test_pressure_prices_detach_and_keeps_small_answers_when_only_one_row_must_stop(short):
    held = 2 * 32_768
    quotes = []
    limit = 1_000_000

    def fits(peak, slot):
        quotes.append(peak)
        return peak <= limit

    cfg = V3SchedulerConfig(max_lanes=2, total_kv_budget_bytes=limit, kv_bytes_per_token=1,
                            enable_cow_prefix=False, enable_prefix_coalescing=False)
    hooks = DeterministicV3Hooks(tokens_per_decode_step=4)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, limit, 1_048_576, fits)
    large, small = [sched.submit(V3RequestSpec(
        request_id=str(n), prompt_ids=[n] * n, max_tokens=12, verify_width=4,
    )) for n in (32_761, short)]
    _start_merged_decode(sched)
    # Enough scratch for the small survivor alone. It may already have
    # room to decode, or both rows may need a page on the same round.
    limit = held + 4096
    sched.run_until_idle()
    assert held + 32_768 + 4096 in quotes
    assert large.metadata["memory_stop"]["completion_tokens"] == large.tokens_generated == 4
    assert "memory_stop" not in small.metadata and small.tokens_generated == small.max_tokens
    assert sched.remaining_budget_bytes() == cfg.total_kv_budget_bytes


def test_parked_decoders_cannot_remerge_on_static_budget_alone():
    hooks = DeterministicV3Hooks(tokens_per_decode_step=4)
    cfg = V3SchedulerConfig(max_lanes=3, total_kv_budget_bytes=100_000, kv_bytes_per_token=1,
                            enable_cow_prefix=False, enable_prefix_coalescing=False)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    limit = 100_000
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, limit, 1_048_576, lambda n, slot: n <= limit)
    a, b, c = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[i] * n, max_tokens=length, verify_width=4,
    )) for i, (n, length) in enumerate(((8185, 12), (128, 8), (128, 12)))]
    _start_merged_decode(sched)
    limit = 41_000  # fit the detach, not the wider rectangle

    def pressure_on_departure(mb, contexts):
        nonlocal limit
        limit = 22_000  # fit the next private row, not the rejoin

    hooks.on_decode_hook = pressure_on_departure
    assert sched.step() and b.phase == RequestPhase.FINISHED
    assert sched.step() and (a.tokens_generated, c.tokens_generated) == (4, 8)
    hooks.on_decode_hook = None
    limit = 100_000
    sched.run_until_idle()
    assert a.tokens_generated == c.tokens_generated == 12


@pytest.mark.parametrize("read_s", [0.01, 0.20])
def test_repeated_solo_reads_repay_decode_then_allow_one_waiting_prompt(read_s):
    from types import SimpleNamespace
    from mtplx.batching.v3_scheduler import V3ServerSchedulerAdapter
    from mtplx.server.openai import _maybe_yield_serial_to_v3_step, _v3_request_priority_for_kwargs

    clock = VirtualClock()
    calls = []
    hooks = DeterministicV3Hooks(
        clock=clock, prefill_s_per_1k=0.08, decode_s_base=0.02, decode_s_per_slot=0,
        on_prefill_hook=lambda slot, *_: calls.append(slot.request_id),
        on_decode_hook=lambda *_: calls.append("decode"),
    )
    cfg = V3SchedulerConfig(max_lanes=3, total_kv_budget_bytes=100_000, kv_bytes_per_token=1,
                            enable_cow_prefix=False, enable_prefix_coalescing=False)
    adapter = V3ServerSchedulerAdapter(config=cfg, hooks=hooks)
    state = SimpleNamespace(v3_scheduler=adapter)
    sched = adapter.scheduler
    sched.clock = clock
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 100_000, 16_384)
    active = sched.submit(V3RequestSpec(request_id="active", prompt_ids=[1], max_tokens=256))
    assert adapter.pump_step() and adapter.pump_step()
    cold = sched.submit(V3RequestSpec(request_id="cold", prompt_ids=[2] * 8192, max_tokens=8))
    tool = sched.submit(V3RequestSpec(
        request_id="tool", prompt_ids=[3] * 64, max_tokens=8,
        priority=_v3_request_priority_for_kwargs({"request_observability": {"request_priority": 1}}),
    ))
    assert adapter.pump_step(decode_only=True)
    assert active.tokens_generated == 2 and tool.prompt_tokens_done == 0
    for _ in range(6):
        calls.clear()
        before = active.tokens_generated
        assert _maybe_yield_serial_to_v3_step(state, prefill_elapsed_s=read_s)
        assert calls[0] == "decode" and active.tokens_generated > before
        assert calls.count("cold") + calls.count("tool") <= 1
    assert tool.prompt_tokens_done == 64 and cold.prompt_tokens_done >= 512
    assert cold.prompt_tokens_done < cold.prompt_len


def test_tool_append_gets_one_restore_opportunity_then_obeys_actual_remainder():
    hooks = DeterministicV3Hooks()
    cfg = V3SchedulerConfig(max_lanes=2, enable_cow_prefix=False, enable_prefix_coalescing=False,
                            prefill_chunk_tokens=512, total_kv_budget_bytes=100_000, kv_bytes_per_token=1)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 100_000, 16_384)
    cold = sched.submit(V3RequestSpec(request_id="cold", prompt_ids=[1] * 1024, max_tokens=8))
    tool = sched.submit(V3RequestSpec(request_id="tool", prompt_ids=[2] * 8192, max_tokens=8,
                                      metadata={"tool_append": True}))
    assert sched.step() and tool.prompt_tokens_done == 512
    assert sched.step() and cold.prompt_tokens_done == 512
