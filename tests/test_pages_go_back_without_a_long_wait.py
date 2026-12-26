"""Memory is short, and the group gives its spare pages back: nobody waits for macOS after every layer, and nothing is
copied for next to nothing or twice. Seen with five agents on a 35B, on a Mac that was full (26 December): 1.9 seconds in
which no prompt was read, and 270 copies of a layer in two minutes, more than half of them to win less than an eighth."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.models import qwen4_exp as q4
from mtplx.server import openai as server
from tests.test_qwen4_group_leave import _bank, _cpu, _same, driver, free, writing  # noqa: F401


@pytest.fixture
def mac(driver, monkeypatch):
    """What a layer leaves behind lies in MLX's free list until that is emptied, and still counts for the process until
    somebody has waited."""

    seen = SimpleNamespace(waits=0, cleared=0, unused=1 << 20, uncounted=0)
    shrink = q4.PagedBatchedQSACache.shrink

    def footprint() -> int:
        return (1 << 40) + sum(pool.nbytes for pool in driver._pools()) + seen.unused + seen.uncounted

    def leaves_its_old_layer(pool, **how) -> int:
        old, gone = pool.nbytes, shrink(pool, **how)
        seen.unused += old if gone else 0
        return gone

    def clear() -> None:
        seen.cleared, seen.uncounted, seen.unused = seen.cleared + 1, seen.uncounted + seen.unused, 0

    def wait(_seconds) -> None:
        seen.waits, seen.uncounted = seen.waits + 1, 0

    monkeypatch.setattr(q4.PagedBatchedQSACache, "shrink", leaves_its_old_layer)
    monkeypatch.setattr(server, "phys_footprint_bytes", footprint)
    monkeypatch.setattr(server, "_mlx_memory_stats_live", lambda: {
        "ok": True, "active_memory_bytes": 1, "cache_memory_bytes": seen.unused})
    monkeypatch.setattr(server, "_RELEASE_SETTLE_SLACK_BYTES", 0)
    monkeypatch.setattr(server.time, "sleep", wait)
    monkeypatch.setattr(mx, "clear_cache", clear)
    return seen


def _three_leave(driver) -> list:
    for sid in (1, 2, 3, 4):
        driver.arrive(sid, 7_000)
    driver._sync_active_cohort((1, 2, 3, 4))
    pools = [driver._active_cache[0], driver._active_cache[2], driver._active_mtp_cache[0]]
    driver._retain_cohort((), park=True)
    for sid in (2, 3, 4):
        driver.release_slot(sid)
    return pools


def test_a_prompt_that_is_read_waits_once_for_the_mac_and_not_for_every_layer(driver, mac) -> None:
    pools = _three_leave(driver)
    before = [pool.pool_cap for pool in pools]
    mac.waits = mac.cleared = 0
    driver.give_pages_back()
    assert [pool.pool_cap for pool in pools] == [28] * 3 and min(before) > 100 and not driver._pages_asked
    assert mac.cleared >= len(pools)  # each old layer goes before the next one is copied
    assert mac.waits <= 2  # what lay unused before, and all the layers together
    chat = driver._slot_single_caches[1]
    assert _same(chat[0], _bank(7_000, 10)) and _same(chat[2], _bank(7_000, 11))


def test_a_large_pool_is_counted_once_a_gigabyte(driver, mac, monkeypatch) -> None:
    """The old layers of a group with long chats do not pile up until the Mac has seen them go."""

    pools = _three_leave(driver)
    monkeypatch.setattr(server, "_UNCOUNTED_BYTES", 2 * pools[0].nbytes)
    mac.waits = 0
    driver.give_pages_back()
    assert mac.waits == 3  # what lay unused before, two layers, the last one


def test_no_layer_is_copied_for_next_to_nothing(driver, writing) -> None:
    pools = [driver._active_cache[0], driver._active_cache[2], driver._active_mtp_cache[0]]
    driver.ask_pages_back()
    for _ in range(4):
        writing.round(1, 2)
    assert [pool.pool_cap for pool in pools] == [60] * 3  # 56 in use, two more for each to write on: an exact fit
    for pool in pools:
        pool._grow_pool(63, exact=True)
    kept = [pool.k_pages for pool in pools]
    driver.ask_pages_back()
    assert driver.spare_page_bytes() > 0  # it is counted as what it is, and
    for _ in range(4):
        writing.round(1, 2)
    assert all(pool.k_pages is pages for pool, pages in zip(pools, kept, strict=True))  # three pages of 63 move nobody
    assert not driver._pages_asked
    driver.release_slot(2)
    driver.ask_pages_back()
    for _ in range(4):
        left = writing.round(1)
    assert left == [30] * 3  # with the next chat that leaves they go too
    assert _same(driver._active_cache[0].extract_slot(0), _bank(7_000, 10))


def test_a_pool_does_not_grow_for_everybody_right_after_the_mac_asked_for_pages(driver, writing, monkeypatch) -> None:
    """Every layer grew for all who had been let in and was cut back at once: copied twice, and nothing won."""

    now, moves = [100.0], []
    monkeypatch.setattr(server.time, "monotonic", lambda: now[0])
    for name in ("_grow_pool", "shrink"):
        def move(pool, *a, _do=getattr(q4.PagedBatchedQSACache, name), **how):
            before, out = pool.pool_cap, _do(pool, *a, **how)
            if pool.pool_cap != before:
                moves.append(pool.pool_cap)
            return out
        monkeypatch.setattr(q4.PagedBatchedQSACache, name, move)
    for sid in (3, 4, 5):
        driver.arrive(sid, 14_000)  # all are let in, and the first one is being read
    driver._being_read = lambda: [driver._live_slots[3]]
    driver.ask_pages_back()
    for _ in range(8):
        sizes = writing.round(1, 2)
    assert sizes == [128] * 3 and moves == [128] * 3  # room for the one that is read, each layer once
    now[0] += driver.MEMORY_IS_SHORT_S
    driver._being_read = lambda: [driver._live_slots[3], driver._live_slots[4]]
    for _ in range(8):
        sizes = writing.round(1, 2)
    assert sizes == [256] * 3 and moves[3:] == [256] * 3  # memory is not short any more: at once for all of them
