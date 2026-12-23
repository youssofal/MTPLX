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
            if i == 1:  # one stream keeps a bank of its own, with room to grow
                assert target.keys.shape[2] == target.raw_keys.shape[1] == target.pooled.shape[1] * 4 == 2048
            else:  # from two on, one pool of everybody's own length: 1 + 16 pages, then 32 more
                assert target.slot_num_pages == [1, 16, 32][:i]
                assert target.k_pages.shape[0] == (32, 64)[i - 2]
            head = driver._active_mtp_cache[0]
            if i == 1:
                assert head.keys.shape[2] == 2048
            else:  # the draft head's bank follows the same rule, one row behind
                assert head.slot_num_pages == [1, 16, 32][:i]
                assert head.k_pages.shape[0] == (32, 64)[i - 2]
        driver._sync_active_cohort((2,))
        assert driver._active_cache[0].keys.shape[2] == 8192
        assert driver._active_cache[0].keys[0, 0, :4093, 0].tolist() == list(range(4093))
        paused, saved = driver._slot_single_caches[3]
        assert paused.kv.keys[0, 0, :, 0].tolist() == list(range(8192)) and saved[0][0, 0].item() == 3
        for a, b in ((paused.kv.keys, target.k_pages), (saved[0], recurrent[0])):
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
        assert calls[0] == calls[-1] == "decode" and active.tokens_generated > before
        assert calls.count("decode") <= 2 and calls.count("cold") <= 1
    assert tool.prompt_tokens_done == 64 and cold.prompt_tokens_done >= 512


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


@pytest.mark.parametrize("with_mtp", [False, True])
def test_disjoint_turn_rotation_drops_prior_active_buffers_before_merge(monkeypatch, with_mtp):
    """Prove _retain_cohort((), park=True) frees prior active buffers before merge_qwen4_caches."""
    import gc
    import weakref
    from types import SimpleNamespace
    import mlx.core as mx
    from mtplx.models.qwen4_exp import ArraysCache, QSACache
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    def qsa(rows):
        c = QSACache(compress_ratio=4)
        c.kv.offset = rows
        c.kv.keys = mx.ones((1, 2, rows, 64), dtype=mx.float16)
        c.kv.values = mx.ones((1, 2, rows, 64), dtype=mx.float16)
        c.raw_keys = mx.ones((1, rows, 64), dtype=mx.float16)
        c.pooled_len = rows // 4
        c.pooled = mx.ones((1, rows // 4, 64), dtype=mx.float16)
        mx.eval(c.kv.keys, c.kv.values, c.raw_keys, c.pooled)
        return c

    def bank(rows):
        st = ArraysCache(size=1)
        st[0] = mx.ones((1, 32, 32), dtype=mx.float16)
        mx.eval(st[0])
        return [qsa(rows), qsa(rows), st]

    row_bytes = (2 + int(with_mtp)) * (2 * 2 * 64 + 64 + 16) * 2
    driver = _Qwen4BatchedExecutionDriver(SimpleNamespace(), None, None)
    monkeypatch.setattr(driver, "_has_mtp", lambda slot=None: with_mtp)
    orig_retain = driver._retain_cohort
    snapshots = []

    def spy_retain(ids, *, park=False):
        orig_retain(ids, park=park)
        gc.collect()
        snapshots.append((ids, driver._active_cache is None, mx.get_active_memory()))

    monkeypatch.setattr(driver, "_retain_cohort", spy_retain)
    with mx.stream(mx.cpu):
        # Capture unrelated process-wide active MLX memory before constructing this fixture.
        gc.collect()
        baseline_active = mx.get_active_memory()

        for sid, rows in ((1, 6352), (2, 8190)):
            driver._live_slots[sid] = SimpleNamespace(reserved_tokens=8192, verify_width=4, metadata={})
            driver._slot_single_caches[sid] = bank(rows)
            if with_mtp:
                driver._slot_single_mtp_caches[sid] = [qsa(rows - 1)]
        driver._sync_active_cohort((1, 2))
        driver._materialize_cache_leaves(driver._active_cache, driver._active_mtp_cache)
        driver._sync_active_cohort((1,))  # compact detach: park 2, keep 1@8192

        # Turn rotation (1,)@8192 -> (2,)@12288, advance 2 to worst-case 12288, then rotate back (2,) -> (1,)@8192.
        driver._live_slots[2].reserved_tokens = 12_288
        ref_1 = weakref.ref(driver._active_cache[0])
        driver._sync_active_cohort((2,))
        assert ref_1() is None
        assert snapshots[-1][:2] == ((), True)
        driver._materialize_cache_leaves(driver._active_cache, driver._active_mtp_cache)
        for layer in driver._active_cache[:-1]:
            layer.offsets, layer.pooled_lens = [12_288], [3_072]
        if with_mtp:
            driver._active_mtp_cache[0].offsets, driver._active_mtp_cache[0].pooled_lens = [12_287], [3_071]
        del layer
        driver._slot_single_caches[1] = bank(8192)
        if with_mtp:
            driver._slot_single_mtp_caches[1] = [qsa(8191)]

        gc.collect()
        mx.reset_peak_memory()
        ref_2 = weakref.ref(driver._active_cache[0])
        ref_2_mtp = weakref.ref(driver._active_mtp_cache[0]) if with_mtp else None
        driver._sync_active_cohort((1,))
        assert ref_2() is None
        assert ref_2_mtp is None or ref_2_mtp() is None
        driver._materialize_cache_leaves(driver._active_cache, driver._active_mtp_cache)
        # Right after _retain_cohort((), park=True), active memory holds only the two parked caches (<= 20480 rows).
        assert snapshots[-1][:2] == ((), True)
        assert snapshots[-1][2] - baseline_active <= 20_544 * row_bytes
        # Full two-phase peak stays within detach_peak (32768 rows), far below the double-counted 40960-row sum.
        assert mx.get_peak_memory() - baseline_active <= 33_000 * row_bytes


_FLASH_ROW_BYTES = 32_604
_FLASH_FIXED_BYTES = 239_222_784
_FLASH_BUDGET_BYTES = 10_143_059_749
_FLASH_MAX_CONTEXT = 262_144


class _TrackingV3Hooks(DeterministicV3Hooks):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_ids: set[int] = set()

    @property
    def merged_slot_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.active_ids))

    def decode_microbatch(self, microbatch, *, contexts):
        self.active_ids = {s.slot_id for s in microbatch.slots}
        return super().decode_microbatch(microbatch, contexts=contexts)

    def release_slot(self, slot_id: int) -> None:
        self.active_ids.discard(int(slot_id))


def _unit_qwen4_config(*, max_lanes: int = 2, budget: int = 100_000, **overrides) -> V3SchedulerConfig:
    return V3SchedulerConfig(
        max_lanes=max_lanes,
        total_kv_budget_bytes=budget,
        kv_bytes_per_token=1,
        enable_cow_prefix=False,
        enable_prefix_coalescing=False,
        **overrides,
    )


def _unit_qwen4_scheduler(
    *,
    max_lanes: int = 2,
    budget: int = 100_000,
    max_context: int = 65_536,
    guard=None,
    hooks=None,
    clock=None,
    state=None,
    release_slot_fn=None,
    **cfg_overrides,
) -> tuple[V3ContinuousScheduler, DeterministicV3Hooks]:
    cfg = _unit_qwen4_config(max_lanes=max_lanes, budget=budget, **cfg_overrides)
    if hooks is None:
        hooks = DeterministicV3Hooks(clock=clock, tokens_per_decode_step=4)
    if state is not None:
        hooks.state = state
    sched_kwargs = {"config": cfg, "hooks": hooks}
    if clock is not None:
        sched_kwargs["clock"] = clock
    if release_slot_fn is not None:
        sched_kwargs["release_slot_fn"] = release_slot_fn
    sched = V3ContinuousScheduler(**sched_kwargs)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, budget, max_context, guard)
    return sched, hooks


def _flash_qwen4_scheduler(guard, *, hooks=None, clock=None, **cfg_overrides):
    clock = clock or VirtualClock()
    hooks = hooks or DeterministicV3Hooks(clock=clock, tokens_per_decode_step=4)
    cfg = V3SchedulerConfig(
        max_lanes=7,
        total_kv_budget_bytes=_FLASH_BUDGET_BYTES,
        kv_bytes_per_token=_FLASH_ROW_BYTES,
        fixed_slot_bytes=_FLASH_FIXED_BYTES,
        enable_cow_prefix=False,
        enable_prefix_coalescing=False,
        **cfg_overrides,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)
    sched.qwen4_capacity = Qwen4BatchCapacity(
        _FLASH_ROW_BYTES, _FLASH_FIXED_BYTES, _FLASH_BUDGET_BYTES, _FLASH_MAX_CONTEXT, guard,
    )
    return sched, hooks


def _flash_8192_sched(live_limit_box):
    clock = VirtualClock()
    hooks = _TrackingV3Hooks(clock=clock, tokens_per_decode_step=1)
    sched, _ = _flash_qwen4_scheduler(
        lambda peak, _s: peak <= live_limit_box[0],
        hooks=hooks,
        clock=clock,
        prefill_chunk_tokens=16_384,
    )
    funded = sched.submit(V3RequestSpec(request_id="funded", prompt_ids=[1] * 6203, max_tokens=1200, verify_width=4))
    growing = sched.submit(V3RequestSpec(request_id="growing", prompt_ids=[2] * 8041, max_tokens=380, verify_width=4))
    assert sched._admit_waiting()
    while sched._prefill:
        assert sched._run_one_prefill_chunk()
    assert sched._run_decode_round()
    hooks.tokens_per_decode_step = 4
    for _ in range(37):
        assert sched._run_decode_round()
    assert funded.tokens_generated == 149 and not funded.needs_growth and growing.needs_growth
    return sched, hooks, funded, growing


@pytest.mark.parametrize("clear_at", [10, None])
def test_flash_drain_rejoin_and_bounded_rotation(clear_at):
    from mtplx.batching.v3_scheduler import _QWEN4_DRAIN_TURN_ROUNDS

    live_limit_box = [_FLASH_BUDGET_BYTES]
    sched, hooks, funded, growing = _flash_8192_sched(live_limit_box)
    live_limit_box[0] = 1_750_000_000
    waiter = sched.submit(V3RequestSpec(request_id="waiter", prompt_ids=[3] * 9188, max_tokens=52, verify_width=4))

    rounds = {"funded": [], "growing": [], "waiter": []}
    step_num = 0
    b2_rounds = 0

    def on_decode(mb, _ctx):
        nonlocal step_num, b2_rounds
        step_num += 1
        if clear_at is not None and step_num == clear_at:
            live_limit_box[0] = _FLASH_BUDGET_BYTES
        b2_rounds += int(len(mb.slots) >= 2)
        for s in mb.slots:
            assert s.total_context_tokens + s.verify_width <= s.reserved_tokens
            rounds[s.request_id].append(step_num)

    hooks.on_decode_hook = on_decode
    if clear_at is not None:
        sched.run_until_idle()
        assert rounds["growing"][0] <= _QWEN4_DRAIN_TURN_ROUNDS + 2
        assert b2_rounds >= 50
    else:
        for _ in range(400):
            assert sched.step()
            if growing.phase == RequestPhase.FINISHED:
                break
        assert growing.phase == RequestPhase.FINISHED
        assert funded.tokens_generated < 600 and waiter.admitted_s is None
        for key in ("funded", "growing"):
            assert max(b - a for a, b in zip(rounds[key], rounds[key][1:])) <= _QWEN4_DRAIN_TURN_ROUNDS + 1
        live_limit_box[0] = _FLASH_BUDGET_BYTES
        sched.run_until_idle()
    assert funded.tokens_generated == 1200 and growing.tokens_generated == 380 and waiter.tokens_generated == 52
    assert sched.stats.refused == 0 and sched.stats.failed == 0
    assert sched.remaining_budget_bytes() == _FLASH_BUDGET_BYTES


def test_drain_permanent_tight_pressure_backoff_and_hard_refusal():
    import threading
    from types import SimpleNamespace

    limit = 100_000
    guard_calls: list[tuple[str, int]] = []
    abort_ev = threading.Event()

    def check_guard(peak, slot):
        guard_calls.append((slot.request_id, peak))
        return peak <= limit

    def make_sched():
        sched, _ = _unit_qwen4_scheduler(
            max_lanes=3,
            state=SimpleNamespace(pressure_abort_event=abort_ev),
            guard=check_guard,
        )
        return sched

    sched = make_sched()
    small = sched.submit(V3RequestSpec(request_id="small", prompt_ids=[1] * 128, max_tokens=2000, verify_width=4))
    big1 = sched.submit(V3RequestSpec(request_id="big1", prompt_ids=[2] * 12_281, max_tokens=16, verify_width=4))
    big2 = sched.submit(V3RequestSpec(request_id="big2", prompt_ids=[3] * 12_281, max_tokens=16, verify_width=4))
    _start_merged_decode(sched)
    limit = 66_000
    assert sched.step() and sched._draining is small
    limit = 40_000
    guard_calls.clear()
    for _ in range(505):
        assert sched.step()
        if small.phase == RequestPhase.FINISHED:
            break
    assert small.tokens_generated == 2000 and len(guard_calls) <= 10
    assert not any(rid == "big2" for rid, _ in guard_calls[:-1])

    # Armed pressure_abort_event skips smaller handoff probes immediately after rejoin fails.
    limit = 100_000
    sched2 = make_sched()
    s1 = sched2.submit(V3RequestSpec(request_id="s1", prompt_ids=[1] * 128, max_tokens=200, verify_width=4))
    s2 = sched2.submit(V3RequestSpec(request_id="s2", prompt_ids=[2] * 8185, max_tokens=200, verify_width=4))
    _start_merged_decode(sched2)
    limit = 34_000
    assert sched2.step() and sched2._draining is s1
    guard_calls.clear()
    abort_ev.set()
    for _ in range(32):
        assert sched2.step()
    assert len(guard_calls) == 1
    abort_ev.clear()
    limit = 100_000
    sched.run_until_idle()
    sched2.run_until_idle()
    assert big1.tokens_generated == big2.tokens_generated == 16
    assert s1.tokens_generated == s2.tokens_generated == 200


def test_drain_unguarded_rotation_and_no_proactive_prefill_promotion():
    from mtplx.batching.v3_scheduler import _QWEN4_DRAIN_TURN_ROUNDS

    # (a) Unguarded drain rotates ready decoders while keeping full-answer budget funding.
    sched_u, _ = _unit_qwen4_scheduler(budget=36_000, max_context=16_384)
    a = sched_u.submit(V3RequestSpec(request_id="a", prompt_ids=[1] * 8185, max_tokens=200, verify_width=4))
    b = sched_u.submit(V3RequestSpec(request_id="b", prompt_ids=[2] * 128, max_tokens=200, verify_width=4))
    _start_merged_decode(sched_u)
    assert sched_u.step() and sched_u._draining is a
    for _ in range(_QWEN4_DRAIN_TURN_ROUNDS):
        assert sched_u.step()
    assert sched_u._draining is b
    assert b.reserved_tokens >= b.prompt_len + b.max_tokens + b.verify_width
    sched_u.run_until_idle()
    assert a.tokens_generated == b.tokens_generated == 200
    assert sched_u.remaining_budget_bytes() == 36_000

    # (b) Guarded drain never hands off from a funded decoder to a partial prefill.
    limit = 100_000
    sched_g, _ = _unit_qwen4_scheduler(
        guard=lambda peak, _s: peak <= limit,
        prefill_chunk_tokens=512,
    )
    dec = sched_g.submit(V3RequestSpec(request_id="dec", prompt_ids=[1] * 8185, max_tokens=200, verify_width=4))
    _start_merged_decode(sched_g)
    pref = sched_g.submit(V3RequestSpec(request_id="pref", prompt_ids=[2] * 2048, max_tokens=16, verify_width=4))
    assert sched_g._admit_waiting() and sched_g._run_one_prefill_chunk()
    assert pref.phase == RequestPhase.PREFILLING
    limit = 34_000
    sched_g._round_due.add("group")
    assert sched_g.step() and sched_g._draining is dec
    for _ in range(_QWEN4_DRAIN_TURN_ROUNDS + 2):
        assert sched_g.step() and sched_g._draining is dec
        assert "memory_stop" not in dec.metadata
    limit = 28_000  # below detach: funded dec still advances without memory_stop
    before = dec.tokens_generated
    assert sched_g.step() and dec.tokens_generated == before + 4
    assert "memory_stop" not in dec.metadata
    limit = 100_000
    sched_g.run_until_idle()
    assert dec.tokens_generated == 200 and pref.tokens_generated == 16


def test_drain_and_admission_defer_until_pending_slot_releases_finish():
    hooks = _TrackingV3Hooks(tokens_per_decode_step=4)
    quotes: list[tuple[str, tuple[int, ...]]] = []
    limit: int | None = 100_000

    def record_guard(peak, slot):
        quotes.append((slot.request_id, hooks.merged_slot_ids))
        return limit is None or peak <= limit

    def inject_mid_step_cancel(sched, req_id):
        orig = sched._wake_prefix_followers
        fired = False

        def hook():
            nonlocal fired
            if not fired:
                fired = True
                assert sched.cancel(req_id)
            return orig()

        sched._wake_prefix_followers = hook

    # (a) Raced cancel of draining owner defers rejoin probe until driver releases slot.
    sched, _ = _unit_qwen4_scheduler(hooks=hooks, release_slot_fn=hooks.release_slot, guard=record_guard)
    a = sched.submit(V3RequestSpec(request_id="a", prompt_ids=[1] * 128, max_tokens=200, verify_width=4))
    b = sched.submit(V3RequestSpec(request_id="b", prompt_ids=[2] * 8185, max_tokens=200, verify_width=4))
    _start_merged_decode(sched)
    limit = 34_000
    assert sched.step() and sched._draining is a and hooks.active_ids == {a.slot_id}
    inject_mid_step_cancel(sched, "a")
    quotes.clear()
    limit = 100_000
    assert sched.step() and a.slot_id not in hooks.active_ids and quotes == []
    sched.run_until_idle()
    assert b.tokens_generated == 200
    assert quotes and all(a.slot_id not in ids for _, ids in quotes)

    # (b) Raced cancel of active solo defers waiter admission probe until driver releases slot.
    hooks.active_ids.clear()
    quotes.clear()
    limit = None
    sched_w, _ = _unit_qwen4_scheduler(hooks=hooks, release_slot_fn=hooks.release_slot, guard=record_guard)
    solo = sched_w.submit(V3RequestSpec(request_id="solo", prompt_ids=[1] * 128, max_tokens=16, verify_width=4))
    _start_merged_decode(sched_w)
    queued = sched_w.submit(V3RequestSpec(request_id="queued", prompt_ids=[2] * 128, max_tokens=8, verify_width=4))
    inject_mid_step_cancel(sched_w, "solo")
    quotes.clear()
    assert sched_w.step() and solo.slot_id not in hooks.active_ids and quotes == []
    sched_w.run_until_idle()
    assert queued.tokens_generated == 8
    assert quotes and all(solo.slot_id not in ids for _, ids in quotes)


def test_tied_pressure_stops_growing_peer_and_prefers_funded_handoff():
    live_limit_box = [_FLASH_BUDGET_BYTES]
    sched, _, funded, growing = _flash_8192_sched(live_limit_box)
    live_limit_box[0] = 1_200_000_000
    waiter = sched.submit(V3RequestSpec(request_id="waiter", prompt_ids=[3] * 9188, max_tokens=52, verify_width=4))
    sched.run_until_idle()
    assert growing.metadata.get("memory_stop", {}).get("reason") == "qwen4_cache_growth_refused"
    assert growing.tokens_generated == 149
    assert "memory_stop" not in funded.metadata
    assert funded.tokens_generated == 1200 and waiter.tokens_generated == 52
    assert sched.stats.refused == 0 and sched.remaining_budget_bytes() == _FLASH_BUDGET_BYTES

    # Drain-owner handoff on reserved_tokens tie prefers funded peer over growing peer.
    limit = 100_000
    sched2, _ = _unit_qwen4_scheduler(max_lanes=3, guard=lambda peak, _s: peak <= limit)
    owner = sched2.submit(V3RequestSpec(request_id="owner", prompt_ids=[1] * 128, max_tokens=12, verify_width=4))
    g_peer = sched2.submit(V3RequestSpec(request_id="g_peer", prompt_ids=[2] * 8185, max_tokens=16, verify_width=4))
    f_peer = sched2.submit(V3RequestSpec(request_id="f_peer", prompt_ids=[3] * 6000, max_tokens=16, verify_width=4))
    _start_merged_decode(sched2)
    limit = 50_000
    assert sched2.step() and sched2._draining is owner
    limit = 28_000
    while owner.phase != RequestPhase.FINISHED:
        assert sched2.step()
    assert sched2._draining is f_peer
    limit = 100_000
    sched2.run_until_idle()
    assert g_peer.tokens_generated == f_peer.tokens_generated == 16


def test_empty_machine_soft_pressure_recovery_backoff_and_hard_refusals():
    import threading
    from types import SimpleNamespace

    # (a) Flash-Next exact -56.5 MB transient shortage parks without 507 and recovers cleanly.
    live_limit = 2 * 12_288 * _FLASH_ROW_BYTES + _FLASH_FIXED_BYTES - 56_487_217
    sched, _ = _flash_qwen4_scheduler(lambda peak, _s: peak <= live_limit)
    solo = sched.submit(V3RequestSpec(request_id="solo", prompt_ids=[9] * 9188, max_tokens=52, verify_width=4))
    assert not sched.step() and solo.phase == RequestPhase.QUEUED
    assert sched.stats.pressure_admission_waits == 1
    live_limit = _FLASH_BUDGET_BYTES
    sched.run_until_idle()
    assert solo.tokens_generated == 52 and solo.metadata["v3_pressure_waits"] == 1
    assert sched.stats.refused == 0 and sched.stats.pressure_admission_recoveries == 1

    # (b) Shared deadline (zero stacking), independent per-peer probes, and serial-peer window reset.
    clock2 = VirtualClock()
    probed: list[tuple[float, str]] = []
    allow = {"p1": False, "p2": False, "p3": False}

    def record_probe(_peak, slot):
        probed.append((round(clock2(), 4), slot.request_id))
        return allow[slot.request_id]

    sched2, hooks2 = _unit_qwen4_scheduler(clock=clock2, pressure_handoff_timeout_s=1.0, guard=record_probe)
    p1 = sched2.submit(V3RequestSpec(request_id="p1", prompt_ids=[1] * 4000, max_tokens=8, verify_width=4))
    assert not sched2.step() and probed == [(0.0, "p1")]
    clock2.advance(0.01)
    p2 = sched2.submit(V3RequestSpec(request_id="p2", prompt_ids=[2] * 4000, max_tokens=8, verify_width=4))
    assert not sched2.step() and probed == [(0.0, "p1"), (0.01, "p2")]
    clock2.advance(0.04)
    assert not sched2.step() and probed[-1] == (0.05, "p1")
    clock2.advance(0.95)
    assert sched2.step() and p1.refusal.reason == p2.refusal.reason == "live_memory_pressure"
    assert sched2.stats.pressure_admission_refusals == 2 and sched2.next_pressure_retry_delay_s() is None

    p3 = sched2.submit(V3RequestSpec(request_id="p3", prompt_ids=[3] * 4000, max_tokens=8, verify_width=4))
    assert not sched2.step()
    hooks2.suspended_solo = True
    hooks2.suspended_solo_rows = 4096
    clock2.advance(2.5)
    sched2.step()
    hooks2.suspended_solo = False
    assert not sched2.step() and p3.phase == RequestPhase.QUEUED
    allow["p3"] = True
    clock2.advance(0.05)
    sched2.run_until_idle()
    assert p3.tokens_generated == 8

    # (c) Hard / static / zero-timeout refusals never wait.
    ev = threading.Event()
    ev.set()
    degraded_state = SimpleNamespace(
        dashboard=SimpleNamespace(
            memory_guard_health={"degraded": {"qwen4_batch_growth": {"error": "e"}}}
        )
    )
    cases = [
        (1.0, None, lambda _p, _s: True, {"remaining_budget_override": 10}, "exceeds_total_budget"),
        (1.0, SimpleNamespace(pressure_abort_event=ev), lambda _p, _s: False, {}, "live_memory_pressure"),
        (1.0, degraded_state, lambda _p, _s: False, {}, "live_memory_pressure"),
        (0.0, None, lambda _p, _s: False, {}, "live_memory_pressure"),
    ]
    for timeout_s, state, guard, extra, expected in cases:
        s, _ = _unit_qwen4_scheduler(state=state, pressure_handoff_timeout_s=timeout_s, guard=guard)
        r = s.submit(V3RequestSpec(request_id="r", prompt_ids=[1] * 100, max_tokens=8, **extra))
        assert s.step() and r.phase == RequestPhase.FAILED
        assert r.refusal.reason == expected and r.admission_waits == 0


def test_adapter_owner_pump_pressure_timer_recovery_cancel_and_timeout():
    import threading
    import time
    from mtplx.batching.v3_scheduler import V3AdmissionRefusalError, V3ServerSchedulerAdapter
    from mtplx.model_scheduler import ModelWorkScheduler

    owner = ModelWorkScheduler(name="test-qwen4-pressure-timer", idle_grace_s=0.0)
    allow = threading.Event()
    probed = threading.Event()

    def guard(_peak, _slot):
        probed.set()
        return allow.is_set()

    def fire_later(delay, fn):
        t = threading.Timer(delay, fn)
        t.daemon = True
        t.start()

    adapter = V3ServerSchedulerAdapter(
        config=_unit_qwen4_config(pressure_handoff_timeout_s=0.25),
        hooks=DeterministicV3Hooks(tokens_per_decode_step=4),
        model_scheduler=owner,
    )
    adapter.scheduler.qwen4_capacity = Qwen4BatchCapacity(1, 0, 100_000, 65_536, guard)

    try:
        # (a) Recovery via owner timer without busy-spinning.
        fut = adapter.submit_request(V3RequestSpec(request_id="ok", prompt_ids=[1] * 100, max_tokens=8))
        assert probed.wait(timeout=1.0)
        fire_later(0.04, allow.set)
        assert fut.result(timeout=2.0).tokens_generated == 8
        assert owner.stats()["started_by_batch_key"].get("v3.scheduler", 0) < 10

        # (b) Cancel one peer keeps survivor alive; cancel last parked clears timer.
        allow.clear()
        probed.clear()
        f1 = adapter.submit_request(V3RequestSpec(request_id="c1", prompt_ids=[2] * 100, max_tokens=8))
        assert probed.wait(timeout=1.0)
        f2 = adapter.submit_request(V3RequestSpec(request_id="c2", prompt_ids=[4] * 100, max_tokens=8))
        t0 = time.monotonic()
        assert adapter.cancel_request("c1")
        with pytest.raises(RuntimeError, match="cancelled"):
            f1.result(timeout=0.5)
        assert time.monotonic() - t0 < 0.15
        fire_later(0.04, allow.set)
        assert f2.result(timeout=2.0).tokens_generated == 8

        allow.clear()
        probed.clear()
        fc = adapter.submit_request(V3RequestSpec(request_id="cm", prompt_ids=[5] * 100, max_tokens=8))
        assert probed.wait(timeout=1.0)
        assert adapter.cancel_request("cm")
        with pytest.raises(RuntimeError, match="cancelled"):
            fc.result(timeout=0.5)
        assert adapter._pressure_deadline_timer is None

        # (c) Sustained shortage times out cleanly and clears timer.
        ff = adapter.submit_request(V3RequestSpec(request_id="fm", prompt_ids=[3] * 100, max_tokens=8))
        with pytest.raises(V3AdmissionRefusalError, match="live_memory_pressure"):
            ff.result(timeout=2.0)
        assert adapter.scheduler.stats.pressure_admission_refusals == 1
        assert adapter._pressure_deadline_timer is None
    finally:
        adapter.shutdown()
        owner.shutdown(wait=True)


def test_four_long_agents_fit_together_because_only_one_layer_exists_twice():
    # The founder's own workers: 152K, 70K, 91K and 111K tokens. Their rows take 16 GiB as one
    # rectangle. Charged twice they wanted 32 GiB, so one wrote while three waited.
    gib = 2**30
    model = dict(model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4,
                 num_key_value_heads=2, head_dim=256, indexer_n_heads=4, indexer_head_dim=128)
    cfg = V3SchedulerConfig(
        max_lanes=8, total_kv_budget_bytes=49 * gib, kv_bytes_per_token=25_718,
        fixed_slot_bytes=135_362_048, enable_cow_prefix=False, enable_prefix_coalescing=False,
        prefill_chunk_tokens=16_384,
    )
    hooks = DeterministicV3Hooks()
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(
        cfg, model, 1_048_576, growth_guard=lambda peak, _slot: peak <= 20 * gib,
    )
    slots = [
        sched.submit(V3RequestSpec(request_id=str(i), prompt_ids=[i] * n, max_tokens=8_000, verify_width=16))
        for i, n in enumerate((152_000, 70_000, 91_000, 111_000))
    ]
    for _ in range(400):
        sched.step()
        if all(s.tokens_generated for s in slots):
            break
    assert all(s.tokens_generated and not s.is_terminal for s in slots)
    assert hooks.decode_microbatches[-1]["batch_size"] == 4


@pytest.mark.parametrize("change", ["join", "leave", "split", "grow"])
def test_a_group_changes_without_a_second_copy_of_its_conversations(change):
    import mlx.core as mx

    from mtplx.models import qwen4_exp as m

    layers, rows = 12, 4096

    def conversation(seed, n):
        cache = []
        for layer in range(layers):
            entry = m.QSACache(compress_ratio=4)
            entry.kv.keys = mx.random.normal((1, 2, n, 64), key=mx.random.key(seed * 100 + layer))
            entry.kv.values = entry.kv.keys + 1
            entry.kv.offset = n
            entry.raw_keys = entry.kv.keys[:, 0, :, :32] * 2
            entry.pooled, entry.pooled_len = entry.raw_keys[:, ::4] * 3, n // 4
            mx.eval(m.qwen4_cache_arrays(entry))
            cache.append(entry)
        return cache

    def rows_of(cache, i):
        return [m.qwen4_cache_arrays(e) for e in m.extract_qwen4_slot_cache(cache, i)]

    with mx.stream(mx.cpu):
        singles = [conversation(s, n) for s, n in ((1, rows), (2, rows - 512), (3, rows - 1024))]
        limits = dict(reserved=rows, verify_width=1)
        if change == "join":
            want = m.append_qwen4_slot_caches(m.merge_qwen4_caches(singles[:2], **limits), singles[2:], **limits)
            sources = [m.merge_qwen4_caches(singles[:2], **limits), singles[2]]
            step = lambda group, *new: m.append_qwen4_slot_caches(group, new, **limits)  # noqa: E731
        else:
            want = sources = m.merge_qwen4_caches(singles, **limits)
            sources = [m.merge_qwen4_caches(singles, **limits)]
            step = lambda group: m.drop_qwen4_batch_slots(group, [0, 2], **limits)  # noqa: E731
            if change == "split":
                step = lambda group: [m.extract_qwen4_slot_cache(group, i)[0] for i in range(3)]  # noqa: E731
        mx.eval([a for e in want for a in m.qwen4_cache_arrays(e)])
        mx.eval([a for c in sources for e in c for a in m.qwen4_cache_arrays(e)])
        one_layer = sum(a.nbytes for a in m.qwen4_cache_arrays(want[0]))
        del singles
        mx.clear_cache()
        mx.reset_peak_memory()
        before = mx.get_active_memory()
        if change == "grow":
            group = sources.pop()
            for entry in group:
                entry._ensure_kv_capacity(rows + 256, entry.keys, entry.values)
                entry._ensure_raw_capacity(rows + 256, entry.raw_keys)
            made = [group]
        else:
            made = m.regroup_by_layer(step, *sources)
            assert all(entry is None for source in sources for entry in source)
        peak = mx.get_peak_memory() - max(before, mx.get_active_memory())
        assert peak <= 2 * one_layer < layers * one_layer / 4

        kept = {"join": (0, 1, 2), "leave": (0, 2), "split": (0, 1, 2), "grow": (0, 1, 2)}[change]
        for at, slot in enumerate(kept):
            got = [m.qwen4_cache_arrays(e) for e in made[at]] if change == "split" else rows_of(made[0], at)
            for mine, theirs in zip(got, rows_of(want, slot), strict=True):
                assert all(mx.array_equal(a, b) for a, b in zip(mine, theirs, strict=True))
