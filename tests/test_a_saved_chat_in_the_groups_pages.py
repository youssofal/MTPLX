"""A chat that left lives on in its group's page pool. Whoever needs its pages is asked for the memory first."""

from __future__ import annotations

import gc
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import pytest
from test_qwen4_group_sampling_and_memory import (
    ROW_BYTES, TRUNK, _capacity, _in_rows, _own_bank, _rows_at_peak, _streams,
)
from test_w2_concurrency_scheduler import DeterministicV3Hooks

from mtplx.batching.v3_scheduler import RequestPhase, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig
from mtplx.models import qwen4_exp as q4
from mtplx.server import openai as server


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch):
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(q4, "_REGROUP_IN_FLIGHT_BYTES", 0)  # a real layer is larger than the limit
    yield
    mx.set_default_device(before)


def _pools(driver) -> list:
    return [*driver._active_cache, *driver._active_mtp_cache]


def _long_chat_left(long: int = 128_000):
    """Two short agents write on. A long one has ended, and the store keeps its context and its draft history."""
    driver, slots = _streams([long, 510, 510])
    driver._sync_active_cohort((1, 2, 3))
    for pool in _pools(driver):
        pool.ensure_tail_pages_writable(4)
    driver._retain_cohort((2, 3), park=True)
    saved = [*driver._slot_single_caches.pop(1), *driver._slot_single_mtp_caches.pop(1)]
    del driver._live_slots[1]
    return driver, slots[1:], saved


def _arrives(driver, sid: int, rows: int):
    slot = SimpleNamespace(
        slot_id=sid, prompt_ids=range(rows), prompt_len=rows, tokens_generated=0, total_context_tokens=rows,
        max_tokens=500, verify_width=4, reserved_tokens=-(-(rows + 5) // 1024) * 1024, metadata={},
    )
    driver._live_slots[sid] = slot
    driver._slot_single_caches[sid] = [_own_bank(rows) for _ in range(TRUNK)]
    history = driver._slot_single_mtp_caches[sid] = [_own_bank(rows - 1)]
    driver._set_slot_mtp_position_base(sid, history, 0)
    return slot


def _writes(driver, ids) -> bool:
    for pool in _pools(driver):
        pool.ensure_tail_pages_writable(4)
    return driver._active_slot_ids == ids and all(pool.batch_size == len(ids) for pool in _pools(driver))


def test_a_newcomer_leaves_a_long_saved_chat_where_it_is_and_takes_what_was_asked_for() -> None:
    driver, writers, saved = _long_chat_left()
    newcomer = _arrives(driver, 4, 4_096)
    capacity = _capacity(driver, draft_base=driver.draft_base)
    group = [*writers, newcomer]
    before, asked = capacity.transition_peak(writers, group), capacity.saved_room(group)
    joined = _rows_at_peak(driver, lambda: driver._sync_active_cohort((2, 3, 4)))
    assert all(isinstance(layer, q4.HeldQSACache) for layer in saved)
    assert [pool.pool_cap for pool in _pools(driver)] == [576] * (TRUNK + 1)  # one step, not 128,000 rows a layer
    assert asked > 0 and joined <= _in_rows(capacity, before + asked) <= 1.02 * joined
    assert _writes(driver, (2, 3, 4))


def test_a_short_saved_chat_makes_room_and_costs_only_its_own_rows() -> None:
    driver, writers, saved = _long_chat_left(9_000)
    newcomer = _arrives(driver, 4, 6_000)
    capacity = _capacity(driver, draft_base=driver.draft_base)
    asked = capacity.saved_room([*writers, newcomer])
    driver._sync_active_cohort((2, 3, 4))
    assert [pool.pool_cap for pool in _pools(driver)] == [64] * (TRUNK + 1)
    assert all(type(layer) is q4.QSACache for layer in saved)
    assert sum(layer.nbytes for layer in saved) == asked * 37 * capacity.layers // capacity.bytes_per_row


def test_a_short_saved_chat_makes_room_though_a_long_one_left_before_it() -> None:
    driver, slots = _streams([128_000, 5_000, 510, 510])
    driver._sync_active_cohort((1, 2, 3, 4))
    for ids in ((2, 3, 4), (3, 4)):
        driver._retain_cohort(ids, park=True)
    long, short = driver._slot_single_caches.pop(1), driver._slot_single_caches.pop(2)
    pool = driver._active_cache[0]
    taken = pool.free_pages + 1
    assert pool._in_the_way(taken, ()) == [short[0]]
    pool._make_room(taken)
    assert isinstance(long[0], q4.HeldQSACache) and type(short[0]) is q4.QSACache and pool.free_pages >= taken


def test_a_tail_that_needs_a_page_is_asked_for_too() -> None:
    driver, writers, saved = _long_chat_left()
    capacity = _capacity(driver, draft_base=driver.draft_base)
    assert capacity.saved_room(writers) == 0
    for slot in writers:
        slot.total_context_tokens += 1_024
        slot.reserved_tokens += 1_024
    asked = capacity.saved_room(writers)
    step = (64 * (TRUNK + 1) + 512 - 64) * 256
    assert asked == step * capacity.bytes_per_row // capacity.layers

    def write_on():
        for pool in _pools(driver):
            pool.offsets = [o + 1_024 for o in pool.offsets]
            pool.ensure_tail_pages_writable(4)

    grown = _rows_at_peak(driver, write_on)
    assert grown <= _in_rows(capacity, capacity.peak(writers) + asked)
    assert all(isinstance(layer, q4.HeldQSACache) for layer in saved)


@pytest.fixture
def asks(monkeypatch):
    """The real scheduler asks the real memory check for a newcomer, on a Mac with ``room`` bytes left."""

    def ask(driver, writers, newcomer, room, bank=None):
        capacity = replace(_capacity(driver, draft_base=driver.draft_base), bytes_per_row=ROW_BYTES * (TRUNK + 1))
        config = V3SchedulerConfig(max_lanes=8, enable_prefix_coalescing=False, enable_cow_prefix=False)
        sched = V3ContinuousScheduler(config=config, hooks=DeterministicV3Hooks())
        sched.qwen4_capacity = replace(capacity, growth_guard=driver.growth_fits)
        group = [*writers, newcomer]
        peak = capacity.transition_peak(writers, group)
        held = sum(pool.nbytes for pool in _pools(driver))
        used = 10 * peak
        driver.state = SimpleNamespace(allow_swap=False, session_bank=bank, metal_memory_caps={
            "memory_limit_bytes": int((used + peak - held + room) / server._PREFILL_ADMISSION_PRESSURE_FRACTION) + 1})
        monkeypatch.setattr(driver, "_resolve_session_bank", lambda _slot: bank)
        kept = [*driver._pools()]
        whole = sum(pool.nbytes for pool in kept)
        monkeypatch.setattr(server, "_mlx_memory_stats_live", lambda: {
            "ok": True, "active_memory_bytes": used - whole + sum(pool.nbytes for pool in kept), "cache_memory_bytes": 0})
        monkeypatch.setattr(server, "phys_footprint_bytes", lambda: 0)
        monkeypatch.setattr(server, "_read_system_memory", lambda: None)
        monkeypatch.setattr(server, "_release_allocator_pool", lambda: None)
        return sched._qwen4_growth_fits(group, peak, newcomer), capacity.saved_room(group)

    return ask


def test_a_newcomer_waits_when_the_pages_of_a_saved_chat_cannot_be_paid_for(asks) -> None:
    driver, writers, saved = _long_chat_left()
    newcomer = _arrives(driver, 4, 4_096)
    del driver._slot_single_caches[4], driver._slot_single_mtp_caches[4]  # it has not read its prompt yet
    step = (64 * (TRUNK + 1) + 512 - 64) * 256 * ROW_BYTES  # one step more in every layer, one old layer meanwhile
    assert asks(driver, writers, newcomer, step) == (True, step)
    assert asks(driver, writers, newcomer, step - 1_000) == (False, step)
    assert all(isinstance(layer, q4.HeldQSACache) for layer in saved) and _writes(driver, (2, 3))


def test_a_saved_chat_the_store_can_drop_pays_for_the_newcomer(asks) -> None:
    driver, writers, saved = _long_chat_left()
    newcomer = _arrives(driver, 4, 4_096)
    del driver._slot_single_caches[4], driver._slot_single_mtp_caches[4]
    dropped = []

    class Store:
        total_nbytes = sum(layer.nbytes for layer in saved)

        def shrink_for_admission(self, target, **_):
            dropped.append(target)
            saved.clear()
            gc.collect()
            self.total_nbytes = 0

    assert asks(driver, writers, newcomer, 0, Store()) == (True, 0)
    assert len(dropped) == 1 and _writes(driver, (2, 3))


@pytest.mark.parametrize("short", (0, 1_000))
def test_the_pages_a_finished_group_gives_back_pay_for_a_newcomer_once(asks, short) -> None:
    """They are no part of what the group that writes now holds or is quoted."""
    driver, _ = _streams([30_000, 30_000])
    driver._sync_active_cohort((1, 2))
    driver._retain_cohort((), park=True)
    saved = [*driver._slot_single_caches.pop(1), *driver._slot_single_mtp_caches.pop(1)]
    del driver._slot_single_caches[2], driver._slot_single_mtp_caches[2]  # the store let this one go
    driver._live_slots.clear()
    driver._resting_pools = driver._resting_drafts = ()  # somebody has written on rows of his own since
    writers = [_arrives(driver, sid, 510) for sid in (3, 4)]
    driver._sync_active_cohort((3, 4))
    newcomer = _arrives(driver, 5, 40_000)
    del driver._slot_single_caches[5], driver._slot_single_mtp_caches[5]
    spare = driver.spare_page_bytes()
    assert spare > 29_000 * (TRUNK + 1) * ROW_BYTES
    assert asks(driver, writers, newcomer, -spare - short) == (not short, 0)
    assert driver.spare_page_bytes() == 0 and _writes(driver, (3, 4))
    assert all(isinstance(layer, q4.HeldQSACache) for layer in saved)


def test_when_the_join_finds_no_memory_only_the_newcomer_ends(monkeypatch) -> None:
    driver, _, saved = _long_chat_left()
    _arrives(driver, 4, 4_096)
    wait, calls = mx.eval, []

    def fifth_fails(*arrays):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("no memory")
        wait(*arrays)

    monkeypatch.setattr(mx, "eval", fifth_fails)
    with pytest.raises(server._NoRoomToJoin, match="no memory") as full:
        driver._sync_active_cohort((2, 3, 4))
    monkeypatch.undo()
    assert full.value.slot_ids == {4} and 4 in driver._slot_single_caches
    driver.release_slot(4)
    assert _writes(driver, (2, 3))
    driver.release_slot(2)
    driver.release_slot(3)
    assert driver.held_pools() == (0, 0, 0, (), (), None)
    saved.clear()  # the store drops the chat, the last one in those pools
    gc.collect()
    assert not driver._pools()


def test_a_regroup_that_fails_leaves_no_draft_pool_behind(monkeypatch) -> None:
    driver, _, saved = _long_chat_left()
    _arrives(driver, 4, 300)

    def fails(*_a, **_k):
        raise RuntimeError("no memory")

    monkeypatch.setattr(q4, "append_qwen4_slot_caches", fails)
    with pytest.raises(RuntimeError, match="no memory"):
        driver._sync_active_cohort((2, 3, 4))
    monkeypatch.undo()
    assert driver._active_mtp_cache is None and driver.held_pools().draft == 0
    assert all(isinstance(layer, q4.HeldQSACache) for layer in saved)


def test_the_scheduler_goes_on_with_the_others_when_one_finds_no_room() -> None:
    class Full(DeterministicV3Hooks):
        def decode_microbatch(self, microbatch, *, contexts):
            if any(s.request_id == "c" for s in microbatch.slots):
                raise server._NoRoomToJoin([s.slot_id for s in microbatch.slots if s.request_id == "c"], MemoryError("full"))
            return super().decode_microbatch(microbatch, contexts=contexts)

    config = V3SchedulerConfig(max_lanes=4, enable_prefix_coalescing=False, enable_cow_prefix=False)
    sched = V3ContinuousScheduler(config=config, hooks=Full())
    slots = {n: sched.submit(V3RequestSpec(request_id=n, prompt_ids=[7] * 9, max_tokens=16)) for n in "abc"}
    for _ in range(200):
        sched.step()
    assert slots["c"].phase == RequestPhase.FAILED and isinstance(slots["c"].error, server._NoRoomToJoin)
    assert [slots[n].phase for n in "ab"] == [RequestPhase.FINISHED] * 2
    assert [slots[n].tokens_generated for n in "ab"] == [16, 16]
