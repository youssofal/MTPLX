"""Agents in one group: each keeps its own sampling and its own answer, and the group is charged what it holds."""

from __future__ import annotations

import contextlib
import gc
from types import SimpleNamespace

import mlx.core as mx
import pytest
from test_v321_w2a3_native_ar_64lane import _build_live_cpu_driver_with_runner, _prefill_mini_slot
from test_w2_concurrency_scheduler import DeterministicV3Hooks

from mtplx.batching import qwen4_mtp
from mtplx.batching.admission import Qwen4BatchCapacity
from mtplx.batching.v3_scheduler import RequestPhase, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig
from mtplx.engine.contracts import StopReason
from mtplx.kernels import sampler_law
from mtplx.models import qwen4_exp as q4
from mtplx.sampling import SamplerConfig


@pytest.fixture(autouse=True)
def _on_the_cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


def _writing_group(driver, lm, slots, *, prompt_len=9):
    """The scheduler's own slots, read and merged into one page pool with their draft histories."""
    states = []
    for slot in slots:
        state, _ = _prefill_mini_slot(driver, lm, slot.slot_id, prompt_len=prompt_len)
        slot.tokens_generated = 1
        driver._live_slots[slot.slot_id] = slot
        states.append(state)
    driver._sync_active_cohort(tuple(s.slot_id for s in slots))
    return tuple(states)


@pytest.mark.parametrize("depth", [0, 1])
def test_a_cancel_during_a_round_leaves_later_requests_their_sampling(monkeypatch, depth) -> None:
    driver, lm, runner, _ = _build_live_cpu_driver_with_runner()
    sampler = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    config = V3SchedulerConfig(max_lanes=4, enable_prefix_coalescing=False, enable_cow_prefix=False)
    sched = V3ContinuousScheduler(config=config, hooks=DeterministicV3Hooks())
    slots = tuple(
        sched.submit(V3RequestSpec(request_id=name, prompt_ids=[7] * 9, max_tokens=32, metadata={"sampler": sampler}))
        for name in ("stopped", "stays")
    )
    while not all(s.slot_id for s in slots):
        sched.step()
    states = _writing_group(driver, lm, slots)

    # The user presses stop while the round makes room for its next rows.
    make_room = q4.PagedBatchedQSACache.ensure_tail_pages_writable

    def stopped_meanwhile(self, *args, **kwargs):
        pages = make_room(self, *args, **kwargs)
        sched.cancel("stopped")
        return pages

    monkeypatch.setattr(q4.PagedBatchedQSACache, "ensure_tail_pages_writable", stopped_meanwhile)
    bound = []

    class Watched(qwen4_mtp._Cohort):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            bound.append(self)

    monkeypatch.setattr(qwen4_mtp, "_Cohort", Watched)
    assert runner.run(driver, states, slots, depth) is not None
    assert slots[0].cancel_event.is_set()

    # A program is named by its streams and holds no setting, so the kept one serves every later pair. The settings
    # were read before the stop, and both streams drew by them.
    [program_key] = runner.programs
    assert program_key[0] == len(slots)
    [group] = bound
    assert not group.greedy
    assert mx.array_equal(mx.array(group.laws[0]), sampler_law.laws([sampler, sampler])).item()


# The 35B's shape: ten attention layers in the trunk, one in the draft head.
TRUNK = 10
MODEL = dict(
    model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4, num_key_value_heads=2,
    head_dim=256, indexer_n_heads=4, indexer_head_dim=128, mtp_num_hidden_layers=1,
)
ROW_BYTES = 37  # one row of one layer below


def _own_bank(rows: int) -> q4.QSACache:
    """One layer of a stream's own cache: as many rows as the real one, but narrow."""
    cap = -(-max(rows, 1) // 256) * 256
    bank = q4.QSACache(compress_ratio=4)
    bank.kv.keys, bank.kv.values = (mx.ones((1, 1, cap, 8), dtype=mx.bfloat16) for _ in range(2))
    bank.raw_keys, bank.pooled = (mx.ones((1, n, 2), dtype=mx.bfloat16) for n in (cap, cap // 4))
    bank.kv.offset, bank.pooled_len = rows, rows // 4
    mx.eval(q4.qwen4_cache_arrays(bank))
    return bank


def _streams(lengths):
    """The real driver with one finished prompt per length, and the scheduler's slot for each."""
    driver, *_ = _build_live_cpu_driver_with_runner()
    slots = []
    for sid, rows in enumerate(lengths, 1):
        slot = SimpleNamespace(
            slot_id=sid, prompt_ids=range(rows), prompt_len=rows, tokens_generated=0, total_context_tokens=rows,
            max_tokens=500, verify_width=4, reserved_tokens=-(-(rows + 5) // 1024) * 1024, metadata={},
        )
        kept = driver._resolve_mtp_window_tokens(rows)
        base = rows - kept - 1 if kept else 0
        driver._live_slots[sid] = slot
        driver._slot_single_caches[sid] = [_own_bank(rows) for _ in range(TRUNK)]
        history = driver._slot_single_mtp_caches[sid] = [_own_bank(rows - 1 - base)]
        driver._set_slot_mtp_position_base(sid, history, base)
        slots.append(slot)
    return driver, slots


def _settled(driver) -> int:
    """Bytes in use once everything the driver holds is computed and what it let go is freed."""
    mx.eval([a for e in (driver._active_cache or []) + (driver._active_mtp_cache or []) for a in q4.qwen4_cache_arrays(e)])
    mx.eval(mx.ones(1) + 1)  # the CPU stream lets go of its last inputs with its next task
    mx.synchronize()
    gc.collect()
    return mx.get_active_memory()


def _rows_at_peak(driver, change) -> float:
    """Rows of one layer in use at the highest point of ``change``, everything the driver holds included."""
    before = _settled(driver)
    held = sum(e.nbytes for bank in (
        driver._active_cache, driver._active_mtp_cache, *driver._slot_single_caches.values(),
        *driver._slot_single_mtp_caches.values(),
    ) if bank for e in bank)
    mx.reset_peak_memory()
    change()
    _settled(driver)
    return (mx.get_peak_memory() - before + held) / ROW_BYTES


def _capacity(driver, **more) -> Qwen4BatchCapacity:
    config = SimpleNamespace(
        total_kv_budget_bytes=2**40, kv_bytes_per_token=0, fixed_slot_bytes=0, enable_cow_prefix=True, page_size_tokens=256,
    )
    more.setdefault("held_pools", driver.held_pools)
    return Qwen4BatchCapacity.from_plan(
        config, MODEL, 1_048_576, growth_guard=lambda *_: True,
        ar_cutoff_batch=driver.mtp_planner.ar_cutoff_batch, **more,
    )


def _in_rows(capacity, price: int) -> float:
    return price * capacity.layers / capacity.bytes_per_row


def _write_until_the_pools_grow(driver, slots) -> None:
    """Every stream writes on until both pools have to grow, as the runner grows them."""
    pools = (*driver._active_cache, *driver._active_mtp_cache)
    step = max(p.page_size * (1 + (p.pool_cap - p._pool_used) // len(slots)) for p in pools)
    for slot in slots:
        slot.total_context_tokens += step
        slot.reserved_tokens = max(slot.reserved_tokens, -(-(slot.total_context_tokens + 4) // 1024) * 1024)
    caps = [p.pool_cap for p in pools]
    for pool in pools:
        for _ in range(-(-step // pool.page_size)):
            pool.offsets = [o + pool.page_size for o in pool.offsets]
            pool.ensure_tail_pages_writable(4)
    assert all(p.pool_cap > cap for p, cap in zip(pools, caps))


def test_one_long_agent_beside_seven_short_ones_pays_for_its_draft_history_once() -> None:
    # As one rectangle the draft head held 983,040 rows for 126,370 tokens: the length of the
    # long agent for each of the eight. In a pool each of them holds what it wrote.
    driver, slots = _streams([122_800] + [510] * 7)
    capacity = _capacity(driver)
    joined = _rows_at_peak(driver, lambda: driver._sync_active_cohort(tuple(s.slot_id for s in slots)))
    assert joined <= _in_rows(capacity, capacity.peak(slots))
    assert driver._active_mtp_cache[0].pool_cap * 256 <= capacity.pool_needs(slots)[2] * 256 <= 1.1 * 126_370
    grown = _rows_at_peak(driver, lambda: _write_until_the_pools_grow(driver, slots))
    assert grown <= _in_rows(capacity, capacity.peak(slots)) <= 1.05 * grown


def test_a_request_that_waits_for_the_disk_takes_nobodys_draft_history_off_the_bill(monkeypatch) -> None:
    monkeypatch.setattr(q4, "_REGROUP_IN_FLIGHT_BYTES", 0)
    # Seven write, one waits for the disk and a long chat joins from the cache: nine are active, eight write and draft.
    driver, slots = _streams([510] * 7 + [130_000, 510])
    capacity = _capacity(driver, draft_base=driver.draft_base)
    joined = _rows_at_peak(driver, lambda: driver._sync_active_cohort(tuple(s.slot_id for s in slots[:8])))
    assert driver.held_pools().draft * 256 >= 130_000
    assert joined <= _in_rows(capacity, capacity.peak(slots))
    assert capacity.peak(slots) >= capacity.peak(slots[:8])


def test_a_long_plain_agent_that_left_stays_on_the_bill_until_its_pages_are_taken_back() -> None:
    driver, slots = _streams([510, 510, 510, 190_000, 510, 510])
    capacity = _capacity(driver, draft_base=driver.draft_base)
    for slot in slots[3:]:
        slot.verify_width = 1
        del driver._slot_single_mtp_caches[slot.slot_id]
    driver._sync_active_cohort((1, 2, 3))
    with driver._beside_locked():
        driver._sync_active_cohort((4, 5, 6))
    driver.release_slot(4)
    left = [s for s in slots if s.slot_id != 4]

    def held():
        return sum(e.nbytes for bank in driver._pool_banks() for e in bank) / ROW_BYTES

    pools, price = driver.held_pools(), _in_rows(capacity, capacity.peak(left))
    assert pools.beside * 256 >= 190_000 and pools.group <= 64 and pools.plain == (5, 6)
    assert held() <= price
    assert driver._reclaimable_paged_pool_bytes()[0] > 0.9 * pools.beside * 256 * TRUNK * ROW_BYTES
    driver.compact_active_paged_pool()
    assert driver.held_pools().beside <= 64
    assert held() <= _in_rows(capacity, capacity.peak(left)) < price / 5


# The founder's own four workers.
WORKERS = (152_000, 70_000, 91_000, 111_000)


def test_four_long_agents_are_charged_what_they_take_and_no_more(monkeypatch) -> None:
    monkeypatch.setattr(q4, "_REGROUP_IN_FLIGHT_BYTES", 0)  # a real layer of theirs is larger than the limit
    driver, slots = _streams(WORKERS)
    capacity = _capacity(driver, draft_base=driver.draft_base)
    ids = tuple(s.slot_id for s in slots)
    joined = _rows_at_peak(driver, lambda: driver._sync_active_cohort(ids))
    assert joined <= _in_rows(capacity, capacity.peak(slots))
    # A chat past 128K keeps 8,192 tokens of draft history, the others all of theirs.
    held = driver._active_mtp_cache[0].pool_cap * 256
    assert held <= capacity.pool_needs(slots)[2] * 256 <= 1.1 * (8_192 + 70_000 + 91_000 + 111_000)
    grown = _rows_at_peak(driver, lambda: _write_until_the_pools_grow(driver, slots))
    assert grown <= _in_rows(capacity, capacity.peak(slots)) <= 1.05 * grown
    # When memory is short one of them goes on alone. The others take their rows out of the pools, once and
    # one layer at a time, and what is left is what a stream that writes alone is charged for.
    detach, alone = (_in_rows(capacity, price) for price in (
        capacity.detach_peak(slots, slots), capacity.peak(slots, draining=slots[-1])))
    monkeypatch.setattr(driver, "_memory_is_short", lambda: True)
    apart = _rows_at_peak(driver, lambda: driver._sync_active_cohort(ids[-1:]))
    assert apart <= 1.05 * detach <= 1.1 * apart
    assert driver.held_pools().group == -(-slots[-1].total_context_tokens // 256 // 64) * 64
    rows = sum(e.nbytes for bank in (driver._active_cache, driver._active_mtp_cache, *driver._slot_single_caches.values(),
                                     *driver._slot_single_mtp_caches.values()) for e in bank) / ROW_BYTES
    assert rows <= alone


def test_a_group_out_of_room_takes_turns_instead_of_losing_an_answer() -> None:
    config = V3SchedulerConfig(
        max_lanes=8, total_kv_budget_bytes=2**40, kv_bytes_per_token=25_718, fixed_slot_bytes=0,
        enable_cow_prefix=True, enable_prefix_coalescing=False, prefill_chunk_tokens=32_768,
    )
    sched = V3ContinuousScheduler(config=config, hooks=DeterministicV3Hooks())
    room = [2**40]
    capacity = sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(
        config, MODEL, 1_048_576, growth_guard=lambda peak, _slot: peak <= room[0], ar_cutoff_batch=9,
    )
    slots = [
        sched.submit(V3RequestSpec(request_id=str(i), prompt_ids=[i] * n, max_tokens=4_000, verify_width=4))
        for i, n in enumerate((WORKERS[0] + 1_024, *WORKERS[1:]))  # their pages leave the pool a rest
    ]
    while not all(s.phase == RequestPhase.DECODE_READY for s in slots):
        sched.step()
    sched.sync_qwen4_driver_layout([s.slot_id for s in slots], is_paged=True)
    # Another app takes the rest of the memory: enough is left to split the group, not to grow it.
    room[0] = capacity.detach_peak(slots, slots)
    assert room[0] < capacity.peak(slots)
    for _ in range(3_000):
        sched.step()
        if sched._draining is not None:
            break
    assert sched._draining is not None
    assert not any("memory_stop" in s.metadata for s in slots)


def _written(entry) -> list:
    """The rows of one layer of a stream's own cache, without the room behind them."""
    rows = entry.offset
    return [entry.kv.keys[:, :, :rows], entry.kv.values[:, :, :rows], entry.raw_keys[:, :rows], entry.pooled[:, :rows // 4]]


def _rows_of(driver, sid) -> list:
    """What one stream of the group has written, layer by layer."""
    idx = driver._active_slot_ids.index(sid)
    rows = [_written(entry) for entry in q4.extract_qwen4_slot_cache(driver._active_cache, idx)]
    mx.eval(rows)
    return rows


def _same(some, others) -> bool:
    return all(mx.array_equal(a, b) for x, y in zip(some, others, strict=True) for a, b in zip(x, y, strict=True))


def _end(driver, slot) -> list:
    """The stream's answer ends and its chat is to be saved. Returns the caches handed to the store."""
    saved = []
    driver._commit_slot_cache_to_bank = lambda **chat: saved.append(chat["cache"])
    slot.error, slot.stop_reason, slot.emitted_tokens = None, StopReason.EOS, []
    with contextlib.suppress(RuntimeError):
        driver.free_slot_state_fn(SimpleNamespace(slot_id=slot.slot_id, prompt_len=slot.prompt_len, extra={
            "slot_ref": slot, "session_bank": object(), "committed_tokens": slot.prompt_ids,
        }))
    return saved


def _leave_room_for(driver, nbytes: int) -> None:
    driver.state.metal_memory_caps = {"memory_limit_bytes": 1}
    driver.growth_fits = lambda _peak, _slot, checkpoint_bytes=0: checkpoint_bytes <= nbytes


@pytest.mark.parametrize("roomy", [True, False])
@pytest.mark.parametrize("lengths", [(900, 700), (900, 700, 500)])
def test_a_save_that_fails_costs_only_the_saved_chat(monkeypatch, lengths, roomy) -> None:
    driver, slots = _streams(lengths)
    driver._sync_active_cohort(tuple(s.slot_id for s in slots))
    staying = tuple(s.slot_id for s in slots[1:])
    before = [_rows_of(driver, sid) for sid in staying]
    if not roomy:
        _leave_room_for(driver, driver._active_cache[0].nbytes)

    copies = iter(range(1_000))
    copy = q4._pages_to_rows

    def runs_out_of_memory(*args):
        if next(copies) == 17:  # in the fifth layer
            raise RuntimeError("[malloc] Unable to allocate")
        return copy(*args)

    monkeypatch.setattr(q4, "_pages_to_rows", runs_out_of_memory)
    [chat] = _end(driver, slots[0])  # saved where it is, so nothing is copied yet
    assert next(copies) == 0 and "session_save_skipped" not in slots[0].metadata
    with pytest.raises(RuntimeError, match="Unable to allocate"):
        [_written(entry) for entry in chat]
    monkeypatch.undo()
    driver._sync_active_cohort(staying)  # the next round of the others
    assert all(_same(_rows_of(driver, sid), rows) for sid, rows in zip(staying, before, strict=True))


def test_a_long_chat_that_ends_short_of_room_is_not_held_twice() -> None:
    # 190,000 tokens beside two agents that have just begun.
    driver, slots = _streams((190_000, 510, 510))
    driver._sync_active_cohort(tuple(s.slot_id for s in slots))
    whole = _rows_of(driver, 1)
    pool = [entry.nbytes for entry in driver._active_cache]
    held = sum(pool) + driver._active_mtp_cache[0].nbytes
    _leave_room_for(driver, pool[0])
    saved = []
    peak = ROW_BYTES * _rows_at_peak(driver, lambda: saved.extend(_end(driver, slots[0])))
    assert peak - held < 2 * pool[0] < sum(pool) / 4
    [chat] = saved
    assert chat[0].offset == 190_000 and [entry.nbytes for entry in driver._active_cache] == pool
    assert driver._active_slot_ids == (2, 3)
    # Once it is read out or let go, the pool can shrink to the two that write.
    assert _same([_written(entry) for entry in chat], whole)
    assert driver._reclaimable_paged_pool_bytes()[0] > sum(pool) / 2
    assert driver.compact_active_paged_pool() > sum(pool) / 2 and driver._active_cache[0].pool_cap == 64


def test_a_long_chat_that_ends_with_room_to_spare_moves_nobody() -> None:
    driver, slots = _streams((9_000, 510, 510))
    driver._sync_active_cohort(tuple(s.slot_id for s in slots))
    pages = [entry.k_pages for entry in driver._active_cache]
    [chat] = _end(driver, slots[0])
    assert chat[0].offset == 9_000
    assert all(entry.k_pages is before for entry, before in zip(driver._active_cache, pages, strict=True))
