"""An agent that joins, pauses or ends costs the others nothing: no wait, no copy of anybody's context."""

from __future__ import annotations

import copy
import gc
import weakref
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.batching.qwen4_mtp import _ensure_ar_padded_target, unpad_ar_target_cache
from mtplx.batching.v3_scheduler import Qwen4SlotExecutionState
from mtplx.models import qwen4_exp as q4
from mtplx.server import openai as server

LAYERS = 3  # attention, recurrent, attention


@pytest.fixture(autouse=True)
def _cpu():
    with mx.stream(mx.cpu):
        yield


def _bank(rows: int, seed: int) -> q4.QSACache:
    cache = q4.QSACache(4)
    keys = mx.random.split(mx.random.key(seed), 4)
    cap = q4.bank_rows(rows)
    cache.kv.keys = mx.random.normal((1, 2, cap, 8), key=keys[0]).astype(mx.bfloat16)
    cache.kv.values = mx.random.normal((1, 2, cap, 8), key=keys[1]).astype(mx.bfloat16)
    cache.raw_keys = mx.random.normal((1, cap, 4), key=keys[2]).astype(mx.bfloat16)
    cache.pooled = mx.random.normal((1, cap // 4, 4), key=keys[3]).astype(mx.bfloat16)
    cache.kv.offset, cache.pooled_len = rows, rows // 4
    mx.eval(q4.qwen4_cache_arrays(cache))
    return cache


def _recurrent(seed: int) -> q4.ArraysCache:
    cache = q4.ArraysCache(size=1)
    cache[0] = mx.full((1, 8), seed)
    return cache


def _context(rows: int, seed: int) -> list:
    return [_bank(rows, 10 * seed), _recurrent(seed), _bank(rows, 10 * seed + 1)]


def _share_start(driver, sids, rows: int = 512) -> None:
    """The first ``rows`` tokens of these chats are the same text, read once."""

    for layer in (0, 2):
        prefix = _bank(rows + 88, 500 + layer)
        pages = q4.pack_qsa_cow_pages(prefix, checkpoint_id=9, prefix_tokens=rows)
        for sid in sids:
            mine = driver._slot_single_caches[sid][layer]
            mine.kv.keys[:, :, :rows], mine.kv.values[:, :, :rows] = prefix.kv.keys[:, :, :rows], prefix.kv.values[:, :, :rows]
            mine.raw_keys[:, :rows], mine.pooled[:, : rows // 4] = prefix.raw_keys[:, :rows], prefix.pooled[:, : rows // 4]
            mine._cow_prefix_pages = pages


def _rows(cache: q4.QSACache) -> list[mx.array]:
    n = int(cache.offset)
    return [cache.kv.keys[:, :, :n], cache.kv.values[:, :, :n], cache.raw_keys[:, :n], cache.pooled[:, : n // 4]]


def _same(got, want) -> bool:
    return all(bool(mx.array_equal(a, b)) for a, b in zip(_rows(got), _rows(want), strict=True))


@pytest.fixture
def driver(monkeypatch):
    d = server._Qwen4BatchedExecutionDriver(SimpleNamespace(), None, None)
    monkeypatch.setattr(d, "_has_mtp", lambda slot=None: True)
    d.lengths = {}

    def arrive(sid: int, rows: int) -> None:
        d.lengths[sid] = rows
        d._live_slots[sid] = SimpleNamespace(slot_id=sid, reserved_tokens=rows + 512, verify_width=4, metadata={})
        d._slot_single_caches[sid] = _context(rows, sid)
        d._slot_single_mtp_caches[sid] = [_bank(rows - 1, 100 + sid)]

    d.arrive = arrive
    return d


@pytest.fixture
def cost(monkeypatch):
    """How often the group's thread waits for the GPU, and the bytes of attention context written meanwhile."""

    seen = SimpleNamespace(waits=0, written=0)
    wait, write = mx.eval, mx.array.__setitem__

    def counted_wait(*a):
        seen.waits += 1
        wait(*a)

    def counted_write(array, at, new):
        if getattr(new, "ndim", 0) > 2:
            seen.written += new.nbytes
        write(array, at, new)

    monkeypatch.setattr(mx, "eval", counted_wait)
    monkeypatch.setattr(mx.array, "__setitem__", counted_write)
    return seen


def _pools(driver) -> list[mx.array]:
    return [a for entry in driver._active_cache if entry is not None and getattr(entry, "is_paged", False)
            for a in q4.qwen4_cache_arrays(entry)]


def test_an_agent_that_ends_costs_the_others_no_wait_and_no_copy(driver, cost) -> None:
    for sid, rows in ((1, 700), (2, 1500), (3, 300)):
        driver.arrive(sid, rows)
    driver._sync_active_cohort((1, 2, 3))
    before, pages = _pools(driver), [list(p) for p in driver._active_cache[0]._slot_pages]
    cost.waits = cost.written = 0
    driver._retain_cohort((1, 3), park=True)
    assert (cost.waits, cost.written) == (0, 0)
    assert all(a is b for a, b in zip(_pools(driver), before, strict=True))
    assert driver._active_cache[0]._slot_pages == [pages[0], pages[2]]
    assert driver._active_mtp_cache[0].offsets == [699, 299]

    # Its context is all there, and gives its pages back once somebody has read it.
    left, want = driver._slot_single_caches[2], _context(1500, 2)
    assert left[0].offset == 1500 and left[0].nbytes > 0 and isinstance(left[0], q4.HeldQSACache)
    assert _same(left[0], want[0]) and _same(left[2], want[2]) and left[1][0].tolist() == want[1][0].tolist()
    assert type(left[0]) is q4.QSACache and left[0].kv.keys.shape[2] == q4.bank_rows(1500)
    group = driver._active_cache[0]
    group.ensure_tail_pages_writable(4)
    assert group.total_live_pages == len(pages[0]) + len(pages[2]) and not group._held
    for at, (sid, rows) in enumerate(((1, 700), (3, 300))):
        assert _same(group.extract_slot(at), _bank(rows, 10 * sid))


def test_an_agent_that_joins_waits_for_nobody_and_moves_nobody(driver, cost) -> None:
    for sid in (1, 2, 4):
        driver.arrive(sid, 600)
    driver._sync_active_cohort((1, 2, 4))
    pages = [list(p) for p in driver._active_cache[0]._slot_pages]
    driver.arrive(3, 900)
    cost.waits = cost.written = 0
    seen = []
    driver._decode_cohort_locked = lambda states, batch, **_: (
        driver._sync_active_cohort(tuple(s.slot_id for s in states)), seen.append([s.slot_id for s in batch.slots]),
        [f"tokens of {s.slot_id}" for s in states])[-1]
    slots = [driver._live_slots[sid] for sid in (1, 2, 3, 4)]
    # The scheduler names the agents by age, and the third one is the last to have read its prompt.
    done = driver.batched_decode_fn(tuple(slots), SimpleNamespace(slots=tuple(slots)), ())
    assert done == [f"tokens of {sid}" for sid in (1, 2, 3, 4)] and seen == [[1, 2, 4, 3]]
    assert cost.waits == 0
    assert driver._active_cache[0]._slot_pages[:3] == pages and driver._active_slot_ids == (1, 2, 4, 3)
    own = 2 * sum(a[..., : a.shape[-2] * 900 // q4.bank_rows(900), :].nbytes for a in q4.qwen4_cache_arrays(_bank(900, 1)))
    assert cost.written <= own * 1.01 + sum(a.nbytes for a in q4.qwen4_cache_arrays(driver._active_mtp_cache[0]))
    for at, sid in enumerate((1, 2, 4, 3)):
        assert _same(driver._active_cache[2].extract_slot(at), _bank(driver.lengths[sid], 10 * sid + 1))


def test_the_pool_moves_once_for_all_the_agents_that_were_let_in(driver, cost) -> None:
    from mtplx.batching.admission import qwen4_paged_pool_cap

    free = [None]
    price = SimpleNamespace(
        pool_needs=lambda slots: (qwen4_paged_pool_cap(sum(-(-s.reserved_tokens // 256) for s in slots)), 0, 192),
        pool_page_bytes=1,
    )
    driver.state = SimpleNamespace(v3_scheduler=SimpleNamespace(
        scheduler=SimpleNamespace(qwen4_capacity=price, remaining_budget_bytes=lambda: free[0])))
    for sid in (1, 2, 3, 4):
        driver.arrive(sid, 9000)
    sizes = []
    for ids in ((1, 2), (1, 2, 3), (1, 2, 3, 4)):
        cost.waits = 0
        driver._sync_active_cohort(ids)
        sizes.append((driver._active_cache[0].pool_cap, cost.waits))
    assert sizes == [(192, 0), (192, 0), (192, 0)]
    for at, sid in enumerate((1, 2, 3, 4)):
        assert _same(driver._active_cache[0].extract_slot(at), _bank(9000, 10 * sid))
    # A very long prompt is not paid for long before it is there: at most 512 pages early.
    driver.arrive(5, 14_000)
    driver.arrive(6, 200_000)
    driver._sync_active_cohort((1, 2, 3, 4, 5))
    assert driver._active_cache[0].pool_cap == qwen4_paged_pool_cap(4 * 36 + 55 + 512) == 768
    # And only as many as nobody has set aside for something else.
    for sid, rows, left, pages in ((7, 160_000, 100, 4 * 36 + 55 + 626 + 100), (8, 50_000, 0, 4 * 36 + 55 + 626 + 196)):
        free[0] = left
        driver.arrive(sid, rows)
        driver._sync_active_cohort((*driver._active_slot_ids, sid))
        assert driver._active_cache[0].pool_cap == qwen4_paged_pool_cap(pages)


@pytest.fixture
def free(driver):
    """What the scheduler tells the driver: the price of pages, and how many are free."""

    def pages(slots):
        return sum(-(-s.reserved_tokens // 256) for s in slots)

    free = SimpleNamespace(pages=None)
    price = SimpleNamespace(pool_page_bytes=1, pool_pages=lambda slots: (pages(slots), 0, pages(slots)),
                            pool_needs=lambda slots: (q4._bucket_pool_cap(pages(slots)), 0, q4._bucket_pool_cap(pages(slots))))
    driver.state = SimpleNamespace(v3_scheduler=SimpleNamespace(scheduler=SimpleNamespace(
        qwen4_capacity=price, remaining_budget_bytes=lambda: free.pages)))
    return free


@pytest.fixture
def writing(driver, free, monkeypatch):
    """Two agents write, and every layer of their pool is a part of its own. A round returns the size of each."""

    monkeypatch.setattr(q4, "_REGROUP_IN_FLIGHT_BYTES", 1_000)  # a layer between two rounds
    driver._decode_cohort_locked = lambda states, batch, **_: (
        driver._sync_active_cohort(tuple(s.slot_id for s in states)), list(states))[-1]

    def a_round(*ids):
        slots = tuple(driver._live_slots[sid] for sid in ids)
        driver.batched_decode_fn(slots, SimpleNamespace(slots=slots), ())
        return [pool.pool_cap for pool in (driver._active_cache[0], driver._active_cache[2], driver._active_mtp_cache[0])]

    for sid in (1, 2):
        driver.arrive(sid, 7_000)
    for _ in range(driver.ROUNDS_TO_SETTLE):
        assert a_round(1, 2) == [64] * 3
    return SimpleNamespace(round=a_round, free=free)


def test_a_pool_keeps_its_size_while_a_new_groups_steps_are_recorded(driver, writing) -> None:
    """It grew before each of the first rounds of three agents, and each was recorded again: 13 rounds of 140 to 390 ms
    instead of 3 (26 December)."""

    driver.arrive(3, 300)
    writing.round(1, 2, 3)
    driver.arrive(4, 14_000)  # is being read
    sizes = [writing.round(1, 2, 3)[0] for _ in range(driver.ROUNDS_TO_SETTLE)]
    assert sizes == [64] * (driver.ROUNDS_TO_SETTLE - 1) + [128]


def test_an_agent_finds_its_pages_ready_when_its_prompt_is_read(driver, writing, cost) -> None:
    """Every layer moved at its join, 370 to 730 ms on a 35B, and everybody who wrote waited for all of them."""

    driver.arrive(3, 14_000)  # its prompt is being read
    cost.waits = 0
    sizes = [(writing.round(1, 2), cost.waits) for _ in range(5)]
    assert sizes == [([128, 64, 64], 1), ([128, 128, 64], 2), ([128] * 3, 3), ([128] * 3, 3), ([128] * 3, 3)]
    driver.ask_pages_back()  # memory is short: what is spare goes, but not what is taken in a moment
    for _ in range(4):
        left = writing.round(1, 2)
    assert left == [56 + 57 + 2 * 2] * 3
    cost.waits = 0
    assert writing.round(1, 2, 3) == left and cost.waits == 0
    for at, (sid, rows) in enumerate(((1, 7_000), (2, 7_000), (3, 14_000))):
        assert _same(driver._active_cache[0].extract_slot(at), _bank(rows, 10 * sid))
    driver.release_slot(3)
    driver.ask_pages_back()
    for _ in range(4):
        left = writing.round(1, 2)
    assert left == [56 + 2 * 2] * 3  # it is gone, and so are its pages


def test_agents_that_write_find_their_next_pages_ready(driver, writing, cost) -> None:
    """The pool was full about once a minute, and every layer moved inside one round: 270 to 390 ms for everybody."""

    def write(tokens):
        for bank in (driver._active_cache[::2], driver._active_mtp_cache):
            for pool in bank:
                pool.ensure_tail_pages_writable(4)
                pool.offsets = [n + tokens for n in pool.offsets]
        return writing.round(1, 2)

    rounds = []
    for _ in range(12):  # from 56 pages to 64
        cost.waits = 0
        rounds.append((write(100), cost.waits, driver._active_cache[0].total_live_pages))
    grew = [r for r in rounds if r[1]]
    assert [caps for caps, _, _ in grew] == [[128, 64, 64], [128, 128, 64], [128] * 3]  # one layer between two rounds
    assert max(pages for _, _, pages in grew) < 64  # while there was still room


def test_pages_are_not_ready_early_where_their_memory_is_not_free_twice(driver, writing) -> None:
    writing.free.pages = 56  # it needs 57, and has rows of its own until it joins
    driver.arrive(3, 14_000)
    assert writing.round(1, 2) == [64] * 3
    assert writing.round(1, 2, 3) == [128] * 3


def test_nobody_who_writes_ends_when_there_is_no_memory_for_pages_early(driver, writing, monkeypatch) -> None:
    def full(*_a, **_kw):
        raise RuntimeError("no memory")

    tries = []
    driver.arrive(3, 14_000)
    with monkeypatch.context() as patch:
        patch.setattr(q4.PagedBatchedQSACache, "_grow_pool", lambda *_a, **_kw: (tries.append(1), full()))
        for _ in range(20):
            assert writing.round(1, 2) == [64] * 3
    assert len(tries) == 1  # not again before every round
    assert _same(driver._active_cache[0].extract_slot(0), _bank(7_000, 10))


def test_a_shorter_prompt_may_start_the_group_while_its_pages_are_made(driver, free) -> None:
    for sid, rows in ((1, 9_000), (2, 300)):
        driver.arrive(sid, rows)
    making = driver._make_first_pools(1, driver._slot_single_caches[1])
    next(making)
    first = driver._ready_pools[1][0]
    assert first.pool_cap == 64 and first.k_pages is not None and driver._ready_pools[1][2] is None
    driver._sync_active_cohort((2,))
    assert driver._ready_pools == (None, ())
    assert not list(making) and driver._ready_pools == (None, ()) and driver._resting_pools == ()


def test_the_last_agent_of_a_group_leaves_no_pages_behind_when_it_is_cancelled(driver, free) -> None:
    """With one word it still counted as a prompt that is being read, and the pool of its group stayed for it."""

    for sid in (1, 2):
        driver.arrive(sid, 9_000)
        driver._live_slots[sid].tokens_generated = 1
    driver._sync_active_cohort((1, 2))
    pools = [weakref.ref(pool) for pool in (driver._active_cache[0], driver._active_cache[2])]
    for sid in (1, 2):
        driver.release_slot(sid)
    gc.collect()
    assert driver._ready_pools == (None, ()) and not any(pool() for pool in pools)


def test_no_pages_are_made_early_when_somebody_is_about_to_start_the_group(driver, free, cost) -> None:
    for sid, rows in ((1, 9_000), (2, 300)):
        driver.arrive(sid, rows)
    driver._live_slots[2].tokens_generated = 1
    cost.waits = 0
    assert not list(driver._make_first_pools(1, driver._slot_single_caches[1])) and not cost.waits
    driver._live_slots[2].tokens_generated = 0
    assert len(list(driver._make_first_pools(1, driver._slot_single_caches[1]))) == cost.waits == 2


def test_a_prompt_takes_the_pages_of_a_group_that_ends_while_it_is_read(driver, free, cost) -> None:
    """Nobody else kept them, and the next group waited for 110 to 210 ms until it had its own."""

    for sid in (1, 2):
        driver.arrive(sid, 9_000)
        driver._live_slots[sid].tokens_generated = 9
    driver._sync_active_cohort((1, 2))
    pages = _pools(driver)
    driver.arrive(3, 9_000)  # is being read
    for sid in (1, 2):
        driver.release_slot(sid)
    assert driver._active_cache is None
    driver._sync_active_cohort((3,))
    assert all(a is b for a, b in zip(_pools(driver), pages, strict=True))
    assert driver._ready_pools == (None, ()) and _same(driver._active_cache[0].extract_slot(0), _bank(9_000, 30))


def test_pages_made_for_a_first_agent_go_when_the_mac_asks_and_are_not_made_again(driver, free) -> None:
    """The store was told that nothing could come back, and dropped a saved chat instead."""

    for sid in (1, 2):
        driver.arrive(sid, 9_000)
    made = lambda: len(list(driver._make_first_pools(1, driver._slot_single_caches[1])))
    assert made() == 2
    pools = [weakref.ref(pool) for pool in driver._ready_pools[1] if pool is not None]
    assert driver.spare_page_bytes() == sum(pool().nbytes for pool in pools) > 0
    driver.give_pages_back()
    gc.collect()
    assert driver.spare_page_bytes() == 0 and not any(pool() for pool in pools)
    assert made() == 0
    driver.release_slot(1)
    assert driver._ready_pools == (None, ()) and len(list(driver._make_first_pools(2, driver._slot_single_caches[2]))) == 0


def test_the_pages_made_for_a_first_agent_are_not_asked_for_again_when_it_joins(driver, monkeypatch) -> None:
    """Counted twice, they would make the agent wait, or cost saved chats, on a Mac that has room for them once."""

    driver.arrive(1, 5_000)
    rows = [entry for bank in (driver._slot_single_caches[1], driver._slot_single_mtp_caches[1]) for entry in bank]
    own = sum(entry.nbytes for entry in rows)
    ready = [q4.PagedBatchedQSACache.ready_for(entry, 20) if isinstance(entry, q4.QSACache) else None
             for entry in driver._slot_single_caches[1]]
    pages, used = sum(pool.nbytes for pool in ready if pool), 10**9
    driver.state = SimpleNamespace(metal_memory_caps={
        "memory_limit_bytes": int((used + own + pages) / server._PREFILL_ADMISSION_PRESSURE_FRACTION) + 10})
    for name, answer in (("_read_system_memory", None), ("phys_footprint_bytes", 0), ("_release_allocator_pool", None)):
        monkeypatch.setattr(server, name, lambda answer=answer: answer)
    monkeypatch.setattr(server, "_mlx_memory_stats_live", lambda: {
        "ok": True, "active_memory_bytes": used + own + pages, "cache_memory_bytes": 0})
    assert not driver.growth_fits(own + pages, driver._live_slots[1])
    driver._ready_pools = 1, ready
    assert driver.growth_fits(own + pages, driver._live_slots[1])


def test_a_larger_pool_has_room_for_the_chats_that_left_too(driver, writing) -> None:
    for sid in (3, 4):
        driver.arrive(sid, 14_000)
    writing.round(1, 2, 3)
    driver._retain_cohort((1, 2), park=True)
    saved = driver._slot_single_caches.pop(3), driver._slot_single_mtp_caches.pop(3)
    del driver._live_slots[3]
    driver.arrive(5, 9_000)
    for _ in range(4):
        size = writing.round(1, 2)
    assert size == [256] * 3  # 56 write, 55 are saved, and 57 and 38 come
    assert writing.round(1, 2, 4) == writing.round(1, 2, 4, 5) == size
    assert _same(saved[0][0], _bank(14_000, 30))


def test_a_newcomer_takes_the_place_of_a_chat_that_left_instead_of_moving_the_pool(driver, cost) -> None:
    for sid in (1, 2, 3, 4):
        driver.arrive(sid, 4000)
    driver._sync_active_cohort((1, 2, 3, 4))
    driver._retain_cohort((1, 3, 4), park=True)
    buffer, cap = driver._active_cache[0].k_pages.shape, driver._active_cache[0].pool_cap
    driver.arrive(5, 4000)
    cost.waits = 0
    driver._sync_active_cohort((1, 3, 4, 5))
    # One wait a layer (and one for the draft history) for the chat that left, and nobody who writes is copied.
    assert cap == 64 == driver._active_cache[0].pool_cap and driver._active_cache[0].k_pages.shape == buffer
    assert cost.waits == 3 and type(driver._slot_single_caches[2][0]) is q4.QSACache
    assert _same(driver._slot_single_caches[2][0], _bank(4000, 20))
    for at, sid in enumerate((1, 3, 4, 5)):
        assert _same(driver._active_cache[0].extract_slot(at), _bank(4000, 10 * sid))


def test_the_first_of_several_starts_where_the_others_will_join_it(driver, cost) -> None:
    driver.arrive(1, driver.SHORT_CHAT_TOKENS + 256)
    driver._sync_active_cohort((1,))
    assert not driver._active_cache_is_paged()  # long, and nobody else is here: its rows stay as they are
    driver._retain_cohort((), park=False)
    del driver._live_slots[1]
    driver.arrive(2, 1000)
    driver._sync_active_cohort((2,))  # the other one is on its way
    driver.arrive(3, 1000)
    group, drafts = driver._active_cache[0], driver._active_mtp_cache[0]
    assert group.is_paged and drafts.is_paged
    pages = [list(p) for p in group._slot_pages]
    cost.waits = 0
    driver._sync_active_cohort((2, 3))
    assert driver._active_cache[0]._slot_pages[:1] == pages and cost.waits == 0
    for at, sid in enumerate((2, 3)):
        assert _same(driver._active_cache[0].extract_slot(at), _bank(1000, 10 * sid))
        assert _same(driver._active_mtp_cache[0].extract_slot(at), _bank(999, 100 + sid))


def test_one_ends_as_another_joins(driver, cost) -> None:
    for sid in (1, 2, 3):
        driver.arrive(sid, 600)
    driver._sync_active_cohort((1, 2, 3))
    driver.arrive(4, 500)
    cost.waits = 0
    driver._sync_active_cohort((1, 3, 4))
    assert cost.waits == 0 and driver._active_slot_ids == (1, 3, 4)
    assert isinstance(driver._slot_single_caches[2][0], q4.HeldQSACache)
    for at, sid in enumerate((1, 3, 4)):
        assert _same(driver._active_cache[0].extract_slot(at), _bank(driver.lengths[sid], 10 * sid))


def test_a_paused_agent_gets_its_own_pages_back(driver, cost) -> None:
    for sid in (1, 2, 3):
        driver.arrive(sid, 600)
    driver._sync_active_cohort((1, 2, 3))
    pages = list(driver._active_cache[0]._slot_pages[1])
    driver._sync_active_cohort((1, 3))
    cost.waits = 0
    draft = sum(a.nbytes for a in q4.qwen4_cache_arrays(driver._active_mtp_cache[0]))
    cost.written = 0
    driver._sync_active_cohort((1, 3, 2))
    assert cost.waits == 0 and cost.written <= 3 * draft  # the draft bank alone
    assert driver._active_cache[0]._slot_pages[2] == pages
    assert not driver._active_cache[0]._held and driver._active_cache[0].total_live_pages == 9


def test_the_last_one_writes_on_in_its_pages_and_the_next_one_joins_them(driver, cost) -> None:
    for sid in (1, 2):
        driver.arrive(sid, 5000)
    driver._sync_active_cohort((1, 2))
    before = _pools(driver)
    cost.waits = cost.written = 0
    driver._retain_cohort((2,), park=True)
    assert (cost.waits, cost.written) == (0, 0) and driver._active_cache_is_paged()
    assert all(a is b for a, b in zip(_pools(driver), before, strict=True))
    driver.arrive(3, 200)
    cost.waits = 0
    driver._sync_active_cohort((2, 3))
    assert cost.waits == 0
    assert _same(driver._active_cache[0].extract_slot(0), _bank(5000, 20))


def test_a_group_that_stops_and_starts_again_keeps_its_pool(driver, cost) -> None:
    for sid in (1, 2, 3):
        driver.arrive(sid, 5000)
    driver._sync_active_cohort((1, 2, 3))
    before, pages = _pools(driver), [list(p) for p in driver._active_cache[0]._slot_pages]
    cost.waits = 0
    driver._retain_cohort((), park=True)
    driver._sync_active_cohort((3, 1, 2))
    assert cost.waits == 0
    assert all(a is b for a, b in zip(_pools(driver), before, strict=True))
    assert driver._active_cache[0]._slot_pages == [pages[2], pages[0], pages[1]]


def test_a_newcomer_without_room_leaves_the_old_pool_its_free_pages() -> None:
    """A main chat rests in its group's pages and one of its agents is gone. The next agent finds no room there and
    gets a pool of its own. The pages of the one that left counted as in use from then on, until the main chat went
    on: not even a Mac short of memory got them back."""

    pool = q4.PagedBatchedQSACache.from_single_caches([_bank(32 * 256, 1), _bank(32 * 256, 2)])
    main, agent = pool.extract_slot(0, parked=True), pool.extract_slot(1, parked=True)
    pool.retire()
    del agent
    gc.collect()
    group = q4.PagedBatchedQSACache.from_single_caches([_bank(96 * 256, 3)], existing=pool)
    assert group is not pool and main._pool is pool
    assert pool.total_live_pages == 32
    assert pool.shrink(tight=True) > 0 and _same(main.copy_out(), _bank(32 * 256, 1))


def test_a_small_chat_does_not_keep_a_large_pool(driver) -> None:
    for sid, rows in ((1, 9000), (2, 300)):
        driver.arrive(sid, rows)
    driver._sync_active_cohort((1, 2))
    del driver._live_slots[1]
    driver._retain_cohort((2,))
    driver._retain_cohort((), park=True)
    kept = driver._slot_single_caches[2][0]
    assert kept._pool.pool_cap == 64
    driver._live_slots.clear()
    driver._trim_pools(idle=True)  # the model's thread has had nothing to do for a second
    assert kept._pool.pool_cap == 2 and kept.nbytes == kept._pool.nbytes and _same(kept, _bank(300, 20))


def test_a_chat_that_comes_back_alone_copies_only_itself_and_waits_once(driver, cost) -> None:
    for sid in (1, 2, 3, 4):
        driver.arrive(sid, 3000)
    driver._sync_active_cohort((1, 2, 3, 4))
    driver._retain_cohort((), park=True)
    chats = {sid: driver._slot_single_caches[sid] for sid in (1, 2, 3, 4)}
    cost.waits = 0
    q4.bring_chats_home(chats[1], driver._slot_single_mtp_caches[1])
    assert cost.waits == 1 and type(chats[1][0]) is type(chats[1][2]) is q4.QSACache
    assert all(isinstance(chats[sid][at], q4.HeldQSACache) for sid in (2, 3, 4) for at in (0, 2))
    assert all(_same(chats[sid][2], _bank(3000, 10 * sid + 1)) for sid in (1, 2, 3, 4))


def test_a_group_that_writes_finishes_giving_its_pages_back(driver, monkeypatch) -> None:
    """Every round grew a trimmed pool to one of the usual sizes again, so the group trimmed and grew the same layers
    and emptied MLX's free list before every round, for as long as it wrote."""

    monkeypatch.setattr(q4, "_REGROUP_IN_FLIGHT_BYTES", 1)  # a layer between two rounds
    for sid, rows in ((1, 9000), (2, 9000), (3, 5000), (4, 7000)):
        driver.arrive(sid, rows)
    driver._sync_active_cohort((1, 2, 3, 4))
    driver.release_slot(4)
    pools = [driver._active_cache[0], driver._active_cache[2], driver._active_mtp_cache[0]]

    def a_round() -> list[int]:
        driver._trim_pools()
        for pool in pools:
            pool.ensure_tail_pages_writable(4)
        return [pool.pool_cap for pool in pools]

    before = a_round()
    driver.ask_pages_back()
    after = [a_round() for _ in range(7)]
    assert not driver._pages_asked
    assert after[4:] == [after[3]] * 3
    assert all(now < then for now, then in zip(after[3], before, strict=True))
    assert _same(pools[0].extract_slot(0), _bank(9000, 10)) and _same(pools[1].extract_slot(2), _bank(5000, 31))


def test_the_last_agent_does_not_keep_the_memory_of_those_that_were_cancelled(driver, monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(server.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(q4, "_REGROUP_IN_FLIGHT_BYTES", 1)  # a layer between two rounds
    for sid in (1, 2, 3, 4):
        driver.arrive(sid, 14_000)
    driver._sync_active_cohort((1, 2, 3, 4))
    group = [driver._active_cache[0], driver._active_cache[2], driver._active_mtp_cache[0]]
    held = sum(pool.nbytes for pool in group)
    for sid in (2, 3, 4):
        driver.release_slot(sid)
    writer = [driver._active_cache[0], driver._active_cache[2], driver._active_mtp_cache[0]]

    def rounds(n):
        for _ in range(n):
            driver._trim_pools()
        return [pool.pool_cap for pool in writer]

    assert rounds(3) == [256, 256, 256]  # another agent may come for them
    now[0] += driver.SPARE_PAGES_WAIT_S
    driver._live_slots[5] = SimpleNamespace(slot_id=5)  # and one is on its way, so they stay
    assert rounds(3) == [256, 256, 256]
    del driver._live_slots[5]
    rounds(1)
    now[0] += driver.SPARE_PAGES_WAIT_S
    assert [rounds(1), rounds(1), rounds(1)] == [[64, 256, 256], [64, 64, 256], [64, 64, 64]]
    assert 4 * sum(pool.nbytes for pool in writer) == held
    assert _same(writer[0].extract_slot(0), _bank(14_000, 10)) and _same(writer[1].extract_slot(0), _bank(14_000, 11))
    writer[0].ensure_tail_pages_writable(4)


def test_a_chat_dropped_while_its_pool_moves_gives_back_its_own_pages(driver, monkeypatch) -> None:
    for sid in (1, 2, 3, 4):
        driver.arrive(sid, 2000)
    driver._sync_active_cohort((1, 2, 3, 4))
    driver.release_slot(1)  # its pages are free, so the pool can be made smaller
    driver._retain_cohort((3, 4), park=True)
    saved, pool = driver._slot_single_caches.pop(2), driver._active_cache[0]
    take_back = q4.PagedBatchedQSACache._take_back_pages

    def then_dropped_on_another_thread(self):
        take_back(self)
        saved.clear()
        gc.collect()

    monkeypatch.setattr(q4.PagedBatchedQSACache, "_take_back_pages", then_dropped_on_another_thread)
    pool.shrink()
    monkeypatch.undo()
    pool._take_back_pages()
    live = [pid for pids in pool._slot_pages for pid in pids]
    assert not set(live) & set(pool._free_pages) and all(pool._page_refcounts[pid] == 1 for pid in live)
    assert _same(pool.extract_slot(0), _bank(2000, 30)) and _same(pool.extract_slot(1), _bank(2000, 40))


def test_a_chat_is_written_to_the_ssd_from_its_pages_one_layer_at_a_time(driver) -> None:
    from mtplx import session_bank
    from mtplx.cache_bank.codec import TreeCodec

    for sid in (1, 2):
        driver.arrive(sid, 3000)
    driver._sync_active_cohort((1, 2))
    driver._retain_cohort((1,), park=True)
    chat, group = driver._slot_single_caches.pop(2), driver._active_cache[0]
    view = session_bank._held_for_writing(chat)
    want = session_bank.snapshot_cache_lazy_hybrid(_context(3000, 2))
    # The writer has a hold of its own: what becomes of the chat meanwhile does not reach it.
    chat[0].trim(1000)
    q4.bring_chats_home(chat)
    del chat
    ours, plain = TreeCodec(block_size=256), TreeCodec(block_size=256)
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    spec = ours.encode(view.states)
    assert mx.get_peak_memory() - before < 1.5 * view.states[0].nbytes
    assert spec == plain.encode(want.states) and dict(ours.tensors) == dict(plain.tensors)
    assert group.total_live_pages == 24
    del view
    assert group.total_live_pages == 12


def test_a_chat_that_waits_for_its_write_is_written_though_the_group_took_the_pages(driver) -> None:
    from mtplx import session_bank
    from mtplx.cache_bank.codec import TreeCodec

    for sid in (1, 2):
        driver.arrive(sid, 3000)
    driver._sync_active_cohort((1, 2))
    driver._retain_cohort((1,), park=True)
    view = session_bank._held_for_writing(driver._slot_single_caches.pop(2))
    pool = driver._active_cache[0]
    pool._make_room(pool.free_pages + 1)
    assert type(view.states[0]) is q4.QSACache
    ours, plain = TreeCodec(block_size=256), TreeCodec(block_size=256)
    want = session_bank.snapshot_cache_lazy_hybrid(_context(3000, 2))
    assert ours.encode(view.states) == plain.encode(want.states) and dict(ours.tensors) == dict(plain.tensors)


def test_a_cancelled_or_forgotten_chat_frees_its_pages_at_once(driver) -> None:
    for sid in (1, 2, 3):
        driver.arrive(sid, 1000)
    driver._sync_active_cohort((1, 2, 3))
    driver.release_slot(2)
    assert len(driver._active_cache[0]._free_pages) == 4 and not driver._active_cache[0]._held
    driver._retain_cohort((1,), park=True)
    assert len(driver._active_cache[0]._free_pages) == 4  # still held for the third
    del driver._slot_single_caches[3]
    gc.collect()
    driver._active_cache[0].ensure_tail_pages_writable(4)
    assert driver._active_cache[0].total_live_pages == 4


def test_a_leave_that_fails_leaves_everybody_where_they_were(driver, monkeypatch) -> None:
    for sid in (1, 2, 3, 4):
        driver.arrive(sid, 1000)
    driver._sync_active_cohort((1, 2, 3, 4))
    driver._retain_cohort((1, 2, 3), park=True)
    group = driver._active_cache

    def fail(*_a, **_k):
        raise RuntimeError("no memory")

    monkeypatch.setattr(q4, "_drop_arrays_cache_slots", fail)
    with pytest.raises(RuntimeError, match="no memory"):
        driver._retain_cohort((1, 3), park=True)
    monkeypatch.undo()
    assert driver._active_cache is group and driver._active_slot_ids == (1, 2, 3)
    gone = driver._slot_single_caches[4][0]
    assert gone._pool is group[0]  # and not the group that never came to be
    group[0]._take_back_pages()
    assert group[0]._page_refcounts[:16] == [1] * 16
    driver._retain_cohort((1, 3), park=True)
    assert _same(driver._slot_single_caches[2][0], _bank(1000, 20)) and _same(gone, _bank(1000, 40))


def test_a_pool_that_grows_or_shrinks_takes_departed_chats_along(driver) -> None:
    for sid, rows in ((1, 6000), (2, 3000), (3, 6000)):
        driver.arrive(sid, rows)
    driver._sync_active_cohort((1, 2, 3))
    del driver._live_slots[1]
    driver._retain_cohort((2, 3))
    driver._retain_cohort((3,), park=True)
    group = driver._active_cache[0]
    assert group.reclaimable_free_pages == 0 or group.compact().pool_cap < group.pool_cap
    smaller = group.compact(bucket_pool=False)
    held = driver._slot_single_caches[2][0]
    assert held._pool is smaller and smaller.pool_cap == 12 + 24
    smaller._grow_pool(256, exact=True)
    copied = copy.copy(held)  # a second owner may not free the pages twice
    assert _same(copied, _bank(3000, 20)) and _same(smaller.extract_slot(0), _bank(6000, 30))


def test_chats_that_are_let_go_make_the_pool_smaller(driver) -> None:
    for sid, rows in ((1, 1000), (2, 20_000), (3, 30_000)):
        driver.arrive(sid, rows)
    driver._sync_active_cohort((1, 2, 3))
    driver._retain_cohort((1, 3), park=True)
    assert driver.held_pools().group == 256 and driver._reclaimable_paged_pool_bytes()[0] == 0
    before = sum(e.nbytes for e in driver._active_cache if getattr(e, "is_paged", False))
    del driver._slot_single_caches[2]
    assert driver._reclaimable_paged_pool_bytes()[0] > before // 4
    assert driver.compact_active_paged_pool() > before // 4 and driver.held_pools().group == 128
    # Everybody gone: the pool stays the home of the chats in it, and shrinks to them when memory is needed.
    driver._retain_cohort((), park=True)
    kept = driver._slot_single_caches[1][0]
    assert isinstance(kept, q4.HeldQSACache) and driver._resting_pools[0]() is kept._pool
    del driver._slot_single_caches[3]
    assert driver._reclaimable_paged_pool_bytes()[0] > 0 < driver.compact_active_paged_pool()
    assert driver._resting_pools[0]() is kept._pool and kept._pool.pool_cap == 4 and _same(kept, _bank(1000, 10))


@pytest.mark.parametrize("start", ("its own", "shared", "shared, only its tail in memory"))
def test_a_newcomer_the_pool_grows_for_keeps_every_row(driver, start) -> None:
    for sid, rows in ((1, 3000), (2, 3000), (3, 14_000)):
        driver.arrive(sid, rows)
    if start != "its own":
        _share_start(driver, (1, 2, 3))
    chats = {sid: (*driver._slot_single_caches[sid][::2], *driver._slot_single_mtp_caches[sid]) for sid in (1, 2, 3)}
    want = {sid: [[a + 0 for a in _rows(layer)] for layer in chat] for sid, chat in chats.items()}
    if start.endswith("memory"):
        assert all(layer.compact_to_parked_tail() for layer in chats[3][:2])
    driver._sync_active_cohort((1, 2))
    before = driver.held_pools()
    driver._sync_active_cohort((1, 2, 3))
    assert driver.held_pools().group > before.group and driver.held_pools().draft > before.draft
    for at, sid in enumerate((1, 2, 3)):
        for pool, rows in zip((*driver._active_cache[::2], *driver._active_mtp_cache), want[sid], strict=True):
            assert all(bool(mx.array_equal(a, b)) for a, b in zip(_rows(pool.extract_slot(at)), rows, strict=True))
    shared = 0 if start == "its own" else 2
    assert [pool.total_live_pages for pool in driver._active_cache[::2]] == [shared + 2 * (12 - shared) + 55 - shared] * 2


def test_a_shared_start_goes_into_a_new_pool_in_one_write_a_buffer(driver, monkeypatch) -> None:
    for sid in (1, 2):
        driver.arrive(sid, 5200)
    _share_start(driver, (1, 2), 5120)
    want = {sid: [[a + 0 for a in _rows(layer)] for layer in driver._slot_single_caches[sid][::2]] for sid in (1, 2)}
    writes, write = [], mx.array.__setitem__
    monkeypatch.setattr(mx.array, "__setitem__", lambda array, at, new: (writes.append(at), write(array, at, new))[1])
    driver._sync_active_cohort((1, 2))
    # Two layers and four buffers: the 20 pages of the start, and what follows them in either chat. Then the draft
    # history of both, whole pages and the rest. Each write waits for the one before it.
    assert len(writes) == 2 * 4 * (1 + 2) + 4 * 2 * 2
    for at, sid in enumerate((1, 2)):
        for pool, rows in zip(driver._active_cache[::2], want[sid], strict=True):
            assert pool.total_live_pages == 20 + 2
            assert all(bool(mx.array_equal(a, b)) for a, b in zip(_rows(pool.extract_slot(at)), rows, strict=True))


def test_saved_chats_give_their_memory_back_whoever_has_written_since(driver) -> None:
    for sid in (1, 2, 3):
        driver.arrive(sid, 20_000)
    driver._sync_active_cohort((1, 2, 3))
    driver._retain_cohort((), park=True)
    driver._live_slots.clear()
    first, second, third = (
        (driver._slot_single_caches.pop(sid), driver._slot_single_mtp_caches.pop(sid)) for sid in (1, 2, 3))
    home = [first[0][0]._pool, first[0][2]._pool, first[1][0]._pool]
    held = sum(pool.nbytes for pool in home)
    # Somebody else writes alone, on rows of his own, and the store lets a chat of the old group go.
    driver.arrive(4, 20_000)
    driver._sync_active_cohort((4,))
    assert not driver._active_cache_is_paged()
    del second
    gc.collect()
    assert driver.spare_page_bytes() > 0.3 * held
    # He ends too, so the last group is another one now.
    driver._retain_cohort((), park=True)
    del third
    gc.collect()
    assert driver.spare_page_bytes() > 0.6 * held
    assert driver.compact_active_paged_pool() > 0.6 * held and driver.spare_page_bytes() == 0
    assert [pool.pool_cap for pool in home] == [79] * 3
    assert _same(first[0][0], _bank(20_000, 10)) and _same(first[0][2], _bank(20_000, 11))
    assert _same(first[1][0], _bank(19_999, 101))


def test_shared_pages_stay_shared_while_a_chat_is_away_and_when_it_comes_back(driver) -> None:
    for sid in (1, 2, 3):
        driver.arrive(sid, 1000)
    _share_start(driver, (1, 2, 3))
    whole = [a + 0 for a in _rows(driver._slot_single_caches[3][0])]
    driver._sync_active_cohort((1, 2, 3))
    group = driver._active_cache[0]
    assert group.total_live_pages == 2 + 3 * 2
    driver._retain_cohort((1,), park=True)
    group, saved = driver._active_cache[0], driver._slot_single_caches.pop(3)
    assert group.total_live_pages == 2 + 3 * 2 and len(saved[0]._cow_prefix_pages) == 2

    # Its next turn starts from the same pages, and shares the common ones again when it joins.
    turn = [q4.QSACache(4), _recurrent(3), q4.QSACache(4)]
    turn[0].state, turn[2].state = saved[0], saved[2]
    assert turn[0].offset == 1000 and isinstance(turn[0], q4.HeldQSACache) and group.total_live_pages == 8
    assert all(bool(mx.array_equal(a, b)) for a, b in zip(_rows(turn[0]), whole, strict=True))
    assert type(turn[0]) is q4.QSACache and isinstance(saved[0], q4.HeldQSACache)
    driver._slot_single_caches[3] = turn
    del driver._slot_single_caches[2]
    assert driver.retained_extra_dense_cow_rows() == 0 and driver._dense_cow_rows_for_cache(turn) == 0
    driver._sync_active_cohort((1, 3))
    group = driver._active_cache[0]
    assert group._slot_pages[0][:2] == group._slot_pages[1][:2]
    assert all(bool(mx.array_equal(a, b)) for a, b in zip(_rows(group.extract_slot(1)), whole, strict=True))
    saved[0].trim(600)
    assert len(saved[0]._cow_prefix_pages) == 1


class _Bank:
    def put(self, **kw):
        self.kw = kw
        return SimpleNamespace(prefix_len=len(kw["token_ids"]))


def _ending(driver, writing=(1, 2)):
    """Two agents write, or the second alone, and the second reaches its limit."""

    from mtplx.engine.contracts import StopReason

    for sid in writing:
        driver.arrive(sid, 1000)
        driver._slot_mtp_position_bases[sid] = 0
    driver._sync_active_cohort(writing)
    driver.model = lambda *a, **k: pytest.fail("the client and the others would wait for this pass")
    prompt, answer = list(range(990)), list(range(11))
    slot = driver._live_slots[2]
    slot.prompt_ids, slot.emitted_tokens, slot.stop_reason, slot.error = tuple(prompt), answer, StopReason.MAX_TOKENS, None
    state = Qwen4SlotExecutionState(2, "2", len(prompt))
    state.extra.update(
        slot_ref=slot, session_bank=_Bank(), commit_final_state=False, capture_final_state=True,
        committed_tokens=prompt + answer[:-1], last_logits=mx.zeros((1, 1, 16)), pending_widened=mx.zeros((1, 1, 8)),
        session_bank_identity={"mtp_history_policy": "committed"},
    )
    return slot, state, answer


def test_a_save_that_fails_costs_only_the_saved_chat(driver, monkeypatch) -> None:
    slot, state, _ = _ending(driver)
    real = q4.extract_qwen4_slot_cache

    def fail(*_a, **_k):
        raise MemoryError("no room")

    monkeypatch.setattr(q4, "extract_qwen4_slot_cache", fail)
    driver.free_slot_state_fn(state)
    monkeypatch.setattr(q4, "extract_qwen4_slot_cache", real)
    assert slot.metadata["session_save_skipped"] == "no room" and "_final_state" not in slot.metadata
    assert driver._active_slot_ids == (1,)
    assert _same(driver._active_cache[0].extract_slot(0), _bank(1000, 10)) and not driver._active_cache[0]._held
    assert driver._active_mtp_cache[0].offsets == [999]


def test_an_answer_that_ends_beside_others_is_saved_without_a_pass_of_the_model(driver, cost) -> None:
    slot, state, answer = _ending(driver)
    cost.waits = 0
    driver.free_slot_state_fn(state)
    assert cost.waits == 0 and driver._active_slot_ids == (1,)
    final = slot.metadata["_final_state"]
    assert final.safe_to_commit and final.unread_tail_tokens == 1 and final.generated_token_ids == tuple(answer)
    assert final.captured_physical_offset == 1000 == len(final.captured_content_token_ids)
    assert isinstance(final.final_trunk_cache[0], q4.HeldQSACache) and final.final_committed_mtp_cache is not None
    assert _same(final.final_trunk_cache[2], _bank(1000, 21))


def test_the_last_agent_that_writes_is_saved_without_a_pass_of_the_model_too(driver) -> None:
    slot, state, answer = _ending(driver, writing=(2,))
    driver.free_slot_state_fn(state)
    final = slot.metadata["_final_state"]
    assert final.safe_to_commit and final.unread_tail_tokens == 1 and final.generated_token_ids == tuple(answer)
    assert final.captured_physical_offset == 1000 == len(final.captured_content_token_ids)
    assert final.final_committed_mtp_cache is not None and driver._active_slot_ids == ()
    assert _same(final.final_trunk_cache[2], _bank(1000, 21))


def test_joins_and_leaves_of_a_wide_group_take_no_new_memory(driver) -> None:
    """Nine or more agents write plainly, in steps of 12, 16, 24 and 32 rows. A recurrent bank of any other
    size is memory the group has never had, 2 MB a layer and agent, and the GPU waits until it is cleared."""

    def bank() -> mx.array:
        mx.eval(driver._active_cache[1][0])
        return driver._active_cache[1][0]

    def address() -> int:
        return np.frombuffer(memoryview(bank()), np.float32).ctypes.data

    def agents(*ids: int) -> tuple[int, ...]:
        for sid in ids:
            if sid not in driver._live_slots:
                driver.arrive(sid, 300 + sid)
                driver._live_slots[sid].verify_width = 1
        return ids

    layers = [SimpleNamespace(is_linear=i == 1) for i in range(LAYERS)]
    ids = agents(*range(1, 10))
    driver._sync_active_cohort(ids)
    _ensure_ar_padded_target(driver._active_cache, layers, 9, 12, is_paged=True)
    was = address()

    ids = agents(*ids, 10, 11)  # two take spare rows
    driver._sync_active_cohort(ids)
    assert bank().shape[0] == 12 and address() == was
    assert bank()[:11, 0].tolist() == list(ids)

    ids = tuple(sid for sid in ids if sid not in (4, 11))  # two leave
    driver._sync_active_cohort(ids)
    assert bank().shape[0] == 12 and bank()[:9, 0].tolist() == list(ids)
    assert driver._slot_single_caches[4][1][0].tolist() == _recurrent(4)[0].tolist()

    ids = agents(*ids, 12, 13, 14, 15)  # the next size, built once
    driver._sync_active_cohort(ids)
    assert bank().shape[0] == 16 and bank()[:13, 0].tolist() == list(ids)
    for at, sid in enumerate(ids):
        assert _same(driver._active_cache[0].extract_slot(at), _bank(300 + sid, 10 * sid))

    # Whoever needs one row for each agent gets that.
    assert unpad_ar_target_cache(driver._active_cache, 13) and bank()[:, 0].tolist() == list(ids)
    assert not unpad_ar_target_cache(driver._active_cache, 13)

    # Eight draft again, and a drafting group has no spare rows.
    for sid in ids:
        driver._live_slots[sid].verify_width = 4
    driver._sync_active_cohort(ids[:8])
    assert bank()[:, 0].tolist() == list(ids[:8])


def test_a_full_free_list_keeps_the_memory_the_next_round_needs() -> None:
    """Every round writes the group's state into new arrays and frees the old ones. MLX hands them back to
    macOS while its free list is full, so each round would wait for new memory."""

    mb = 1 << 20

    def from_the_list(room: bool) -> list[int]:
        mx.clear_cache()
        old = [mx.zeros((n, mb), dtype=mx.uint8) for n in (3, 5, 6, 7, 9, 10)]  # sizes nobody asks for again
        mx.eval(old)
        del old
        state, taken = [mx.zeros((4, mb), dtype=mx.uint8) for _ in range(4)], []
        mx.eval(state)
        for _ in range(4):
            if room:
                q4.free_list_room(16 * mb)
            before = mx.get_cache_memory()
            new = [a + 1 for a in state]
            mx.eval(new)
            taken.append((before - mx.get_cache_memory()) // mb)
            state = new
        return taken

    limit = mx.set_cache_limit(40 * mb)
    try:
        assert from_the_list(room=False)[-1] < 16
        assert from_the_list(room=True)[1:] == [16, 16, 16]
        q4.free_list_room(400 * mb)  # more than the list may hold: it stays as it is
        assert mx.get_cache_memory() >= 16 * mb and mx.set_cache_limit(40 * mb) == 40 * mb
    finally:
        mx.set_cache_limit(limit)
        mx.clear_cache()
