"""A chat that left lives on in its group's page pool. Whoever needs its pages is asked for the memory first."""

from __future__ import annotations

import functools
import gc
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import pytest
import test_v321_w2a3_native_ar_64lane as rig
from test_qwen4_group_sampling_and_memory import (
    ROW_BYTES, TRUNK, _capacity, _in_rows, _own_bank, _rows_at_peak, _streams,
)
from test_w2_concurrency_scheduler import DeterministicV3Hooks

from mtplx.batching.v3_scheduler import RequestPhase, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig
from mtplx.models import qwen4_exp as q4
from mtplx.server import openai as server


_MODEL = functools.cache(rig._build_mini_qwen4_lm)  # nobody here lets it speak


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch):
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(rig, "_build_mini_qwen4_lm", _MODEL)
    monkeypatch.setattr(q4, "_REGROUP_IN_FLIGHT_BYTES", 0)  # a real layer is larger than the limit
    yield
    mx.set_default_device(before)


def _pools(driver) -> list:
    return [*driver._active_cache, *driver._active_mtp_cache]


def _long_chat_left(long: int = 128_000, older: int = 0):
    """Two short agents write on. A long one has ended, and the store keeps its context and its draft history, and
    ``older`` states of the same chat that hold the first of its pages."""
    driver, slots = _streams([long, 510, 510])
    driver._sync_active_cohort((1, 2, 3))
    for pool in _pools(driver):
        pool.ensure_tail_pages_writable(4)
    driver._retain_cohort((2, 3), park=True)
    saved = [*driver._slot_single_caches.pop(1), *driver._slot_single_mtp_caches.pop(1)]
    del driver._live_slots[1]
    driver.older = [layer.lend() for layer in saved for _ in range(older)]
    for turn, state in enumerate(driver.older):
        state.trim(400 * (1 + turn % max(1, older)))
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


def _asked(capacity, writers, group) -> int:
    """What the scheduler asks the memory check for, in bytes, when the last of ``group`` joins ``writers``."""
    asked = []

    def guard(peak, _slot, saved_room=lambda: 0):
        asked.append(peak + saved_room())
        return True

    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=8), hooks=DeterministicV3Hooks())
    sched.qwen4_capacity = replace(capacity, growth_guard=guard)
    assert sched._qwen4_growth_fits(group, capacity.transition_peak(writers, group), group[-1])
    return asked[0]


@pytest.mark.parametrize("older", [0, 5], ids=["one state", "six states"])
@pytest.mark.parametrize("long, rows", [
    (None, 4_096), (None, 100_000), (None, 128_000), (40_000, 4_096), (40_000, 100_000), (128_000, 4_096), (128_000, 100_000),
])
def test_a_newcomer_takes_what_was_asked_for_and_leaves_a_long_saved_chat_where_it_is(long, rows, older) -> None:
    driver, writers, saved = _long_chat_left(long or 300, older)
    if long is None:
        saved.clear()
        driver.older.clear()
    newcomer = _arrives(driver, 4, rows)
    capacity = _capacity(driver, draft_base=driver.draft_base)
    asked = _in_rows(capacity, _asked(capacity, writers, [*writers, newcomer]))
    joined = _rows_at_peak(driver, lambda: driver._sync_active_cohort((2, 3, 4)))
    # A pool grows a layer at a time, and the newcomer's own rows go as it does: never all of both.
    assert joined <= 1.02 * asked and (long is None or asked <= 1.2 * joined)
    assert all(isinstance(layer, q4.HeldQSACache) for layer in (*saved, *driver.older))
    assert len({pool.pool_cap for pool in _pools(driver)}) == 1 and _writes(driver, (2, 3, 4))


@pytest.mark.parametrize("older", [0, 5])
def test_a_short_saved_chat_makes_room_and_costs_only_its_own_rows(older) -> None:
    driver, writers, saved = _long_chat_left(9_000, older)
    newcomer = _arrives(driver, 4, 6_000)
    capacity = _capacity(driver, draft_base=driver.draft_base)
    asked = capacity.saved_room([*writers, newcomer])
    driver._sync_active_cohort((2, 3, 4))
    assert [pool.pool_cap for pool in _pools(driver)] == [64] * (TRUNK + 1)
    assert all(type(layer) is q4.QSACache for layer in (*saved, *driver.older))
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
    step = (64 * (TRUNK + 1) + 576 - 64) * 256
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
        return sched._qwen4_growth_fits(group, peak, newcomer)

    return ask


def test_a_newcomer_waits_when_the_pages_of_a_saved_chat_cannot_be_paid_for(asks) -> None:
    driver, writers, saved = _long_chat_left()
    newcomer = _arrives(driver, 4, 4_096)
    del driver._slot_single_caches[4], driver._slot_single_mtp_caches[4]  # it has not read its prompt yet
    group = [*writers, newcomer]
    capacity = replace(_capacity(driver, draft_base=driver.draft_base), bytes_per_row=ROW_BYTES * (TRUNK + 1))
    more = _asked(capacity, writers, group) - capacity.transition_peak(writers, group)
    # One step more in every layer, with one layer twice, less what the newcomer's own rows took at the start.
    assert 0 < more < (64 * (TRUNK + 1) + 576 - 64) * 256 * ROW_BYTES == capacity.saved_room(group)
    assert asks(driver, writers, newcomer, more)
    assert not asks(driver, writers, newcomer, more - 1_000)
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

    assert asks(driver, writers, newcomer, 0, Store())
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
    assert asks(driver, writers, newcomer, -spare - short) is not bool(short)
    assert driver.spare_page_bytes() == 0 and _writes(driver, (3, 4))
    assert all(isinstance(layer, q4.HeldQSACache) for layer in saved)


def _join_that_fails(driver, ids, at, monkeypatch):
    """The step ``at`` of the join finds no memory. Returns what the driver said, or None when the join has no such step."""
    steps = iter(range(at + 1))

    def refuses(works):
        def call(*arrays):
            if next(steps, None) == at:
                raise RuntimeError("no memory")
            return works(*arrays)
        return call

    with monkeypatch.context() as mac:
        for name in ("eval", "async_eval"):
            mac.setattr(mx, name, refuses(getattr(mx, name)))
        try:
            driver._sync_active_cohort(ids)
        except RuntimeError as full:
            return full
    return None


@pytest.mark.parametrize("long, rows", [(9_000, 7_000), (17_000, 15_000)], ids=["a chat that makes room", "a pool that grows"])
def test_wherever_a_join_finds_no_memory_only_the_newcomer_ends(monkeypatch, long, rows) -> None:
    for at in range(99):
        driver, _, saved = _long_chat_left(long)
        before = [(pool.offsets, pool._slot_pages, pool.total_live_pages) for pool in _pools(driver)]
        _arrives(driver, 4, rows)
        full = _join_that_fails(driver, (2, 3, 4), at, monkeypatch)
        if full is None:
            break
        assert full.slot_ids == {4} and "no memory" in str(full)
        driver.release_slot(4)
        # The others have their contexts, their draft histories and their pages, and write on.
        for pool, (offsets, pages, live) in zip(_pools(driver), before, strict=True):
            pool._take_back_pages()
            assert (pool.offsets, pool._slot_pages) == (offsets, pages) and pool.total_live_pages <= live
        assert _writes(driver, (2, 3))
        driver.release_slot(2)
        driver.release_slot(3)
        assert driver.held_pools() == (0, 0, 0, (), (), None)
        saved.clear()  # the store drops the chat, the last one in those pools
        gc.collect()
        assert not driver._pools()
    assert at >= 2 * (TRUNK + 1)


def test_a_long_chat_that_wrote_alone_writes_on_when_a_second_one_finds_no_memory(monkeypatch) -> None:
    for at in range(99):
        driver, _ = _streams([9_000])
        driver.SHORT_CHAT_TOKENS = 0
        driver._sync_active_cohort((1,))
        _arrives(driver, 2, 4_096)
        full = _join_that_fails(driver, (1, 2), at, monkeypatch)
        if full is None:
            break
        driver.release_slot(2)
        assert full.slot_ids == {2} and driver._active_slot_ids == (1,) and not driver._active_cache_is_paged()
        for layer in _pools(driver):
            assert layer.batch_size == 1 and layer.offsets[0] in (9_000, 8_999)
            assert bool(mx.all(layer.keys[0, 0, : layer.offsets[0]] == 1))
    assert at >= TRUNK + 1


def test_a_new_group_that_finds_no_memory_leaves_nothing_the_next_agents_could_run_into(monkeypatch) -> None:
    for at in range(99):
        driver, _ = _streams([510, 300])
        if _join_that_fails(driver, (1, 2), at, monkeypatch) is None:
            break
        for sid in (1, 2):
            driver.release_slot(sid)
        assert driver._active_cache is None and driver.held_pools() == (0, 0, 0, (), (), None) and not driver._pools()
    assert at == 2 * (TRUNK + 1)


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
