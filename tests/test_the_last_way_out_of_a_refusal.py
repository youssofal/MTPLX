"""When other programs have taken almost all memory, a request is not refused as long as a chat in memory could leave.

The store keeps the chats that waiting requests begin like, because they go on from there. With nothing else in memory
nobody could leave: three helpers of the only chat, and most helpers of two chats, were told "insufficient memory" after a
second (26 December 2026). Now such a chat leaves too, last of all and saved first.
"""

from __future__ import annotations

import json
import time
import urllib.request
from types import SimpleNamespace
from typing import Any

import pytest

import mtplx.server.openai as srv
from mtplx.batching.state import RequestPhase
from mtplx.batching.v3_scheduler import V3AdmissionRefusalError, V3RequestSpec
from mtplx.models.qwen4_exp import PagedBatchedQSACache, pack_qsa_cow_pages
from tests import test_memguard_admission as memguard
from tests.client_simulation import Talk, report
from tests.played_mac import play_clock
from tests.test_clients_find_their_cache import LINE, _chat_with_helpers, server  # noqa: F401  the fixture
from tests.test_chat_rows_held_once import _attention
from tests.test_group_growth_keeps_the_chat_that_just_ended import GROWTH, _slot, desk  # noqa: F401  the fixture
from tests.test_qwen4_capacity import _start_merged_decode, _unit_qwen4_scheduler
from tests.test_w2_concurrency_scheduler import VirtualClock

GIB, NOW = 1024**3, time.time()  # a chat nobody has used for an hour is no beginning for anybody


# ---------------------------------------------------------------- what leaves, and in which order


def _who_begins_like(chat: Any, name: str = "helper") -> SimpleNamespace:
    """A request in the line that goes on from ``chat``."""
    slot = _slot(name, 0)
    slot.prompt_ids = (*chat.token_ids, *range(7, 15))
    slot.prompt_len, slot.prompt_tokens_done, slot.phase = len(slot.prompt_ids), 0, RequestPhase.QUEUED
    return slot


@pytest.fixture
def line(desk: Any, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    """Nobody is at work. ``line(missing, *slots)``: these wait, and the first of them lacks ``missing`` bytes."""

    def wait(missing: int, *slots: Any) -> Any:
        drv, _ = desk.driver()
        drv.state.dashboard = SimpleNamespace()
        drv.state.v3_scheduler.scheduler._waiting = list(slots)
        monkeypatch.setattr(srv, "_in_flight_session_ids", lambda _state: {s.metadata["session_id"] for s in slots})
        desk.short_by(drv, missing)
        return drv

    return wait


def test_the_chat_a_helper_begins_like_leaves_only_when_the_other_way_is_a_refusal(desk: Any, line: Any) -> None:  # noqa: F811
    chat = desk.save("chat", 100, at=NOW - 30)
    helper = _who_begins_like(chat)
    drv = line(500, helper)
    assert drv.growth_fits(GROWTH, helper) is False
    assert desk.resident() == {"chat"}
    assert drv.growth_fits(GROWTH, helper, last_way_out=True) is True
    assert desk.resident() == set() and desk.bank.entry_is_durable(chat)
    assert (desk.bank.last_way_out_chats, desk.bank.last_way_out_unsaved) == (1, 0)


def test_everything_else_leaves_first_then_the_chats_of_the_others(desk: Any, line: Any) -> None:  # noqa: F811
    """The one the request itself begins like is the last: it would have to come back from the SSD at once."""
    its_own = desk.save("its own", 100, at=NOW - 30)
    another = desk.save("another helper's", 200, at=NOW - 20)
    desk.save("nobody's", 300, at=NOW - 10)
    size = int(its_own.held_nbytes)
    first, second = _who_begins_like(its_own), _who_begins_like(another, "second")
    for short, stay in ((500, {"its own", "another helper's"}), (500, {"its own"}), (500, set())):
        drv = line(short, first, second)
        assert drv.growth_fits(GROWTH, first, last_way_out=True) is True
        assert desk.resident() == stay
    assert size > 500 and desk.bank.entry_is_durable(its_own) and desk.bank.entry_is_durable(another)


def test_nothing_leaves_when_everything_would_not_be_enough(desk: Any, line: Any) -> None:  # noqa: F811
    chat = desk.save("chat", 100, at=NOW - 30)
    helper = _who_begins_like(chat)
    drv = line(int(desk.bank.total_nbytes) + 500, helper)
    assert drv.growth_fits(GROWTH, helper, last_way_out=True) is False
    assert desk.resident() == {"chat"} and desk.bank.last_way_out_chats == 0


def test_a_chat_with_a_turn_of_its_own_in_the_line_stays(desk: Any, line: Any) -> None:  # noqa: F811
    """A helper does not push it out. For that turn itself it may leave: it comes back from the SSD."""
    chat = desk.save("chat", 100, at=NOW - 30)
    helper, its_turn = _who_begins_like(chat), _who_begins_like(chat, "chat")
    drv = line(500, helper, its_turn)
    assert drv.its_chat_is_in_memory(its_turn) and not drv.its_chat_is_in_memory(helper)
    assert drv.growth_fits(GROWTH, helper, last_way_out=True) is False
    assert desk.resident() == {"chat"}
    assert drv.growth_fits(GROWTH, its_turn, last_way_out=True) is True
    assert desk.resident() == set() and desk.bank.entry_is_durable(chat)


def test_a_chat_is_put_away_when_its_request_is_under_way_and_not_in_the_line(desk: Any, line: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    drv = line(0, _slot("helper", 0))
    assert not drv.a_chat_is_put_away()
    monkeypatch.setattr(srv, "_in_flight_session_ids", lambda _state: {"helper", "chat"})
    assert drv.a_chat_is_put_away()


@pytest.mark.parametrize("why", ["switched off", "refused", "failed"])
def test_a_helper_is_served_when_the_ssd_cannot_take_the_chat(
    desk: Any, line: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], why: str  # noqa: F811
) -> None:
    """The chat is read again later. The log and the health page say so."""
    chat = desk.save("chat", 100, at=NOW - 30)
    if why == "switched off":
        desk.bank.cold_tier = None
    elif why == "refused":
        chat.save_refused = True
    else:
        monkeypatch.setattr(desk.bank.cold_tier, "spill_entry", lambda *_a, **_k: False)
    helper = _who_begins_like(chat)
    drv = line(500, helper)
    assert drv.growth_fits(GROWTH, helper, last_way_out=True) is True
    assert desk.resident() == set()
    counted = desk.bank.to_dict()
    assert (counted["last_way_out_chats"], counted["last_way_out_unsaved"]) == (1, 1)
    said = json.loads(capsys.readouterr().out.split("memory guard ", 1)[1].splitlines()[0])
    assert said["action"] == "last_way_out" and said["chats_the_ssd_could_not_take"] == 1 and said["room_found"] is True
    assert drv.state.dashboard.memory_guard_events[-1]["action"] == "last_way_out"


def test_a_pool_gives_its_free_pages_back_when_the_other_way_is_a_refusal(desk: Any, line: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The engine was over its line, so no layer was copied, and helpers were refused while half of a pool was free."""
    helper, pool = _slot("helper", 0), [6_000]
    drv = line(-1_500, helper)  # without that pool 1,500 bytes more than it needs
    monkeypatch.setattr(srv, "_mlx_memory_stats_live", lambda: {"ok": True, "active_memory_bytes": int(desk.bank.total_nbytes) + pool[-1], "cache_memory_bytes": 0})
    monkeypatch.setattr(drv, "_reclaimable_paged_pool_bytes", lambda: (pool[-1] - 1_000, 1_200))
    monkeypatch.setattr(drv, "compact_active_paged_pool", lambda: (pool.append(1_000), 5_000)[1])
    assert drv.growth_fits(GROWTH, helper) is False and pool == [6_000]
    assert drv.growth_fits(GROWTH, helper, last_way_out=True) is True and pool == [6_000, 1_000]


def test_the_pages_kept_for_a_prompt_go_back_before_an_answer_is_cut(line: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """A pool of 192 pages, 64 of them in use and the rest kept for a helper that was still reading: the writer was cut."""
    writer, reader = _slot("writer", 1), _slot("reader", 2)
    drv, pool = line(500, writer), SimpleNamespace(is_paged=True, nbytes=0, _awaited=128)
    monkeypatch.setattr(drv, "_pools", lambda: [pool])
    monkeypatch.setattr(drv, "_being_read", lambda: [reader])
    monkeypatch.setattr(drv, "_active_slot_ids", (1,), raising=False)
    monkeypatch.setattr(drv, "_pages_early", lambda: 512)
    capacity = SimpleNamespace(pool_pages=lambda slots: (64 * len(slots), 0, 64 * len(slots)))
    monkeypatch.setattr(drv, "_scheduler_obj", lambda: SimpleNamespace(qwen4_capacity=capacity, _draining=None))
    assert drv._awaited_pages() == (66, 66)
    assert drv.growth_fits(GROWTH, writer) is False and pool._awaited == 128
    drv.growth_fits(GROWTH, writer, last_way_out=True)
    assert pool._awaited == 0 and drv._awaited_pages() == (2, 2)  # two for the writer, and none for the reader again


def test_a_helper_is_served_when_a_closed_program_gives_its_memory_back(desk: Any, line: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Nothing of the engine's own is left to go, and 1.5 GiB come back while the refusal looks once more."""
    helper, missing = _slot("helper", 0), [3 * GIB // 2]
    drv = line(-1, helper)
    monkeypatch.setattr(srv, "_system_admission_shortfall_bytes", lambda *_a, **_k: missing[0])
    play_clock(monkeypatch, lambda: missing.__setitem__(0, max(0, missing[0] - GIB // 4)))
    assert drv.growth_fits(GROWTH, helper) is False and missing == [3 * GIB // 2]  # in the second before, the line asks again by itself
    assert drv.growth_fits(GROWTH, helper, last_way_out=True) is True


def test_a_newcomer_waits_when_the_answers_under_way_could_not_be_finished(desk: Any, line: Any) -> None:  # noqa: F811
    """What they may need later is asked for, and nobody leaves for it now."""
    desk.save("idle", 100, at=NOW - 30)
    could_leave, helper = int(desk.bank.total_nbytes), _slot("helper", 0)
    drv = line(-50_000, helper)
    assert drv.growth_fits(GROWTH, helper, later_bytes=49_000) is True  # there is plenty, and hardly a chat that could leave
    drv = line(-2_000, helper)  # 2,000 bytes more than it needs
    assert drv.growth_fits(GROWTH, helper, later_bytes=1_900) is True
    assert drv.growth_fits(GROWTH, helper, later_bytes=could_leave + 1_900) is True
    assert drv.growth_fits(GROWTH, helper, later_bytes=could_leave + 2_100) is False
    assert desk.resident() == {"idle"}


def test_an_answer_that_needs_nothing_new_goes_on_when_the_engine_is_over_its_line(desk: Any, line: Any) -> None:  # noqa: F811
    drv = line(GROWTH + 500)  # 500 bytes over it already
    writer = _slot("writer", 1)
    assert drv.growth_fits(0, writer) is True
    assert drv.growth_fits(GROWTH, writer) is False


# ---------------------------------------------------------------- when the scheduler takes it


def _ask(name: str, tokens: int, **more: Any) -> V3RequestSpec:
    return V3RequestSpec(request_id=name, prompt_ids=[1] * tokens, max_tokens=8, verify_width=4, **more)


def test_the_last_way_out_is_asked_for_after_the_second_of_waiting_and_once() -> None:
    clock, asked = VirtualClock(), []
    sched, hooks = _unit_qwen4_scheduler(clock=clock, guard=lambda _peak, _slot: False)
    hooks.growth_fits = lambda _peak, slot, **_: (asked.append(slot.request_id), True)[1]
    helper = sched.submit(_ask("helper", 4_000))
    assert not sched.step() and not asked
    clock.advance(0.5)
    assert not sched.step() and not asked
    clock.advance(0.5)
    assert sched.step() and asked == ["helper"]
    assert helper.refusal is None and sched.stats.refused == 0


def test_a_question_that_outlasts_the_second_is_not_the_last_one() -> None:
    """Asked just before the wait ended and answered just after, a helper was refused with the last way out untried."""
    clock, asked = VirtualClock(), []

    def slow(_peak: int, _slot: Any) -> bool:
        clock.advance(0.3)
        return False

    sched, hooks = _unit_qwen4_scheduler(clock=clock, guard=slow)
    hooks.growth_fits = lambda _peak, slot, **_: (asked.append(slot.request_id), True)[1]
    helper = sched.submit(_ask("helper", 4_000))
    for _ in range(8):
        sched.step()
        clock.advance(0.1)
    assert asked == ["helper"] and helper.refusal is None


@pytest.mark.parametrize("put_away_after_s, served", [(4.0, True), (60.0, False)])
def test_nobody_is_refused_while_a_chat_that_just_ended_is_put_away(put_away_after_s: float, served: bool) -> None:
    """Its last word was written and its state not in the store yet, so nothing could leave: both its helpers were refused."""
    clock = VirtualClock()
    sched, hooks = _unit_qwen4_scheduler(clock=clock, guard=lambda _peak, _slot: False)
    hooks.a_chat_is_put_away = lambda: clock() < put_away_after_s
    hooks.growth_fits = lambda _peak, _slot, **_: clock() >= put_away_after_s
    helper = sched.submit(_ask("helper", 4_000))
    while helper.refusal is None and not sched._active:
        sched.step()
        clock.advance(0.25)
    assert (helper.refusal is None) is served
    assert clock() < (put_away_after_s + 1.5 if served else 32.5)


def test_the_next_turn_of_a_chat_goes_before_a_helper_that_begins_like_it() -> None:
    """The smallest request was asked for first and the others refused with it, the chat's own turn too."""
    clock, asked, room = VirtualClock(), [], {"chat": False, "helper": True}
    sched, hooks = _unit_qwen4_scheduler(clock=clock, guard=lambda _peak, _slot: False)
    hooks.its_chat_is_in_memory = lambda slot: slot.request_id == "chat"
    hooks.growth_fits = lambda _peak, slot, **_: (asked.append(slot.request_id), room[slot.request_id])[1]
    helper, chat = sched.submit(_ask("helper", 4_000)), sched.submit(_ask("chat", 30_000))
    sched.step()
    clock.advance(1.0)
    sched.step()
    assert asked == ["chat"] and chat.refusal.reason == "live_memory_pressure"
    # It needed more than the helper, so the helper is asked for by itself and not refused with it.
    assert helper.refusal is None
    sched.step()
    assert asked == ["chat", "helper"] and helper.refusal is None and sched.stats.refused == 1


def test_nobody_is_let_in_who_could_not_write_a_short_answer() -> None:
    """Its prompt ended ten tokens under a page boundary. Let in for the prompt alone, its answer was cut after ten words."""
    clock, peaks = VirtualClock(), []
    sched, hooks = _unit_qwen4_scheduler(clock=clock, guard=lambda _peak, _slot: False)
    hooks.growth_fits = lambda peak, _slot, **_: (peaks.append(peak), peak <= 2 * 8_192)[1]
    helper = sched.submit(V3RequestSpec(request_id="helper", prompt_ids=[1] * 8_177, max_tokens=4_000, verify_width=4))
    sched.step()
    clock.advance(1.0)
    sched.step()
    assert peaks == [2 * 12_288] and helper.refusal.reason == "live_memory_pressure"


def test_no_answer_is_cut_while_a_chat_could_still_leave() -> None:
    """The store kept a chat for a request in the line, and the answer that needed the room was stopped in the middle."""
    limit, asked = 1_000_000, []
    sched, hooks = _unit_qwen4_scheduler(budget=limit, max_context=1_048_576, guard=lambda peak, _slot: peak <= limit)

    def a_chat_leaves(peak: int, _slot: Any, **_: Any) -> bool:
        nonlocal limit
        asked.append(peak)
        limit = 1_000_000
        return True

    hooks.growth_fits = a_chat_leaves
    slots = [sched.submit(V3RequestSpec(request_id=str(n), prompt_ids=[n] * n, max_tokens=12, verify_width=4)) for n in (32_761, 8_185)]
    _start_merged_decode(sched)
    limit = 2 * 32_768 + 4_096
    sched.run_until_idle()
    assert asked and all("memory_stop" not in slot.metadata and slot.tokens_generated == 12 for slot in slots)


@pytest.mark.parametrize("prompt, newcomer_waits", [(7_000, True), (8_180, False)])
def test_no_answer_under_way_is_cut_for_a_newcomer(prompt: int, newcomer_waits: bool) -> None:
    """There was no room for the two together, and the one that had written 129 words was stopped for the other's sake.
    It goes on, and the newcomer waits with the rows it has. When it needs more rows itself, the newcomer is stopped."""
    slots: dict[str, Any] = {}
    together = lambda: slots.get("newcomer") is not None and slots["newcomer"].phase == RequestPhase.DECODE_READY and len(sched._active) == 2  # noqa: E731
    sched, _hooks = _unit_qwen4_scheduler(budget=1_000_000, guard=lambda _peak, _slot: not together())
    slots["writer"] = sched.submit(V3RequestSpec(request_id="writer", prompt_ids=[1] * prompt, max_tokens=200, verify_width=4))
    while slots["writer"].tokens_generated < 5:
        sched.step()
    slots["newcomer"] = sched.submit(V3RequestSpec(request_id="newcomer", prompt_ids=[2] * 4_000, max_tokens=40, verify_width=4))
    joins = sched._qwen4_pre_merge_join_peak_locked
    sched._qwen4_pre_merge_join_peak_locked = lambda cohort: (  # the page pool's price for the two, which this capacity does not have
        ([slots["newcomer"]], True, 900_000) if len(cohort) == 2 and not slots["newcomer"].decode_rounds_run else joins(cohort)
    )
    sched.run_until_idle()
    assert "memory_stop" not in slots["writer"].metadata and slots["writer"].tokens_generated == 200
    assert ("memory_stop" not in slots["newcomer"].metadata) is newcomer_waits


@pytest.mark.parametrize("free_pages_for, waits", [(("writer", "newcomer"), False), (("writer",), True)])
def test_an_answer_goes_on_in_the_pages_its_pool_has(free_pages_for: tuple[str, ...], waits: bool) -> None:
    """There was no memory for a larger pool, and an answer was cut although its pool had a place for its next rows."""
    slots: dict[str, Any] = {}
    writes = lambda: "writer" in slots and slots["writer"].tokens_generated >= 5  # noqa: E731
    sched, hooks = _unit_qwen4_scheduler(budget=1_000_000, guard=lambda _peak, slot: not (writes() and slot.phase == RequestPhase.DECODE_READY))
    hooks.has_pages = lambda _active, streams, **_: {s.request_id for s in streams} <= set(free_pages_for)
    slots["writer"] = sched.submit(V3RequestSpec(request_id="writer", prompt_ids=[1] * 8_100, max_tokens=300, verify_width=4))
    while not writes():
        sched.step()
    slots["newcomer"] = sched.submit(V3RequestSpec(request_id="newcomer", prompt_ids=[2] * 4_000, max_tokens=40, verify_width=4))
    joins = sched._qwen4_pre_merge_join_peak_locked
    sched._qwen4_pre_merge_join_peak_locked = lambda cohort: (  # the page pool's price for the two, which this capacity does not have
        ([slots["newcomer"]], True, 900_000) if len(cohort) == 2 and not slots["newcomer"].decode_rounds_run else joins(cohort)
    )
    while not slots["writer"].is_terminal:
        sched.step()
    assert slots["writer"].tokens_generated == 300 and "memory_stop" not in slots["writer"].metadata
    assert (slots["newcomer"].tokens_generated == 0) is waits
    sched.run_until_idle()
    assert slots["newcomer"].tokens_generated == 40 and "memory_stop" not in slots["newcomer"].metadata


def test_a_pool_knows_whose_next_rows_it_has() -> None:
    """Two helpers have the pages of their common beginning only once. By the sum of their lengths the pool was full."""
    shared = [3 + at % 700 for at in range(1024)]
    copy = pack_qsa_cow_pages(_attention(shared), checkpoint_id=1, prefix_tokens=len(shared))
    chats = [_attention([*shared, *(1000 + 7 * name + at for at in range(300))]) for name in range(2)]
    for chat in chats:
        chat._cow_prefix_pages = copy
    pool = PagedBatchedQSACache.from_single_caches(chats)
    pool.widen(4)
    room = pool.free_pages * 256
    assert pool._pool_used == 8 and room >= 4 * 256  # 6 pages each, 4 of them the same
    assert pool.has_pages([1536 + room, 1324]) and not pool.has_pages([1537 + room, 1324])
    assert pool.has_pages([1324, 1324], joining=[room - 256]) and not pool.has_pages([1324, 1324], joining=[room])
    # The page a stream writes in next is somebody else's as well: it takes one of its own first.
    left = pool.extract_slot(0, parked=True)
    assert left and pool.has_pages([1536, 1324]) and not pool.has_pages([1536 + room, 1324])


def test_over_mlxs_limit_an_answer_goes_on_in_its_pages_only_before_it_would_be_cut(desk: Any, line: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Every step waits for the one before it there. One writer was cut a thousandth over the limit."""
    drv, writer = line(0), _slot("writer", 1)
    pool = SimpleNamespace(is_paged=True, has_pages=lambda rows, joining=(): True)
    monkeypatch.setattr(drv, "_groups", lambda: (([pool], [pool], (1,)), (None, None, ())))
    monkeypatch.setattr(drv, "draft_base", lambda _slot: 0)
    writer.verify_width, writer.reserved_tokens = 4, 2_048
    limit = int(drv.state.metal_memory_caps["memory_limit_bytes"])
    for active, goes_on in ((limit, True), (limit + 1, False)):
        monkeypatch.setattr(srv, "_mlx_memory_stats_live", lambda active=active: {"active_memory_bytes": active})
        assert drv.has_pages([writer], [writer]) is goes_on
        assert drv.has_pages([writer], [writer], last_way_out=True) is True


def test_a_newcomer_leaves_room_for_the_answers_under_way() -> None:
    """The longest of them can be written to its end, the others and its own for 4,096 tokens more."""
    asked: list[int] = []
    sched, hooks = _unit_qwen4_scheduler(max_lanes=3, budget=1_000_000, max_context=1_048_576, guard=lambda _peak, _slot: True)
    hooks.growth_fits = lambda _peak, _slot, later_bytes=0, **_: (asked.append(later_bytes), True)[1]
    for name, tokens in (("a", 10_000), ("b", 40_000), ("c", 500)):
        sched.submit(V3RequestSpec(request_id=name, prompt_ids=[1] * 100, max_tokens=tokens, verify_width=4))
    sched.step()
    assert [later for later in asked if later] == [16_384 + 4_096, 16_384 + 4_096 + 500]


# ---------------------------------------------------------------- what a refusal says


@pytest.mark.parametrize(
    "other_apps, says, when",
    [
        (True, "the other apps on this Mac leave 0.2 GiB free", "after_other_apps_free_memory"),
        (False, "the engine has 0.2 GiB free", "after_background_work_finishes"),
    ],
)
def test_a_refusal_names_what_is_really_free(monkeypatch: pytest.MonkeyPatch, other_apps: bool, says: str, when: str) -> None:
    """It said "needs 0.5 GiB beside the model, and there is room for 48.8 GiB": that was the plan."""
    monkeypatch.setattr(srv, "_admission_geometry", lambda _state: SimpleNamespace(live_bytes_per_token=GIB // 40_000))
    live = {"needed_bytes": GIB // 2, "free_bytes": GIB // 5, "other_apps": other_apps}
    refusal = V3AdmissionRefusalError(
        "live_memory_pressure", {"required_bytes": GIB // 2, "remaining_budget_bytes": 48 * GIB, "live_room": live}
    )
    told = srv._group_admission_refusal(SimpleNamespace(), refusal, 20_000).detail
    assert f"(20000 tokens) needs 0.5 GiB beside the model, and {says}." in told["message"]
    assert told["memory"]["retry_when"] == when and told["memory"]["limit_bytes"] == GIB // 5
    assert 7_900 < told["memory"]["prompt_tokens_that_fit"] < 8_100


def test_the_numbers_of_a_refusal_are_those_of_the_last_look(desk: Any, line: Any) -> None:  # noqa: F811
    helper = _slot("helper", 0)
    drv = line(500, helper)
    assert drv.growth_fits(GROWTH, helper, last_way_out=True) is False
    told = helper.metadata["live_room"]
    assert told["needed_bytes"] == GROWTH and told["free_bytes"] == pytest.approx(500, abs=5) and told["other_apps"] is False


# ---------------------------------------------------------------- the chat comes back


@pytest.mark.parametrize("saved, refused", [(0, True), (99_900, False)])
def test_a_chat_on_the_ssd_is_not_priced_as_one_to_be_read_again(monkeypatch: pytest.MonkeyPatch, saved: int, refused: bool) -> None:
    """Its helpers had taken its place. The SSD had all of it, but the check counted what memory had, the 9,042 tokens it
    shares with them, and refused its next turn (the real 35B on a Mac of 48 GB, 26 December 2026)."""
    monkeypatch.setattr(srv, "_record_guard_event", lambda *_: None)
    manager, prompt = memguard._manager(), list(range(100_000))
    monkeypatch.setattr(manager.bank, "cold_exact_prefix_metadata", lambda _ids, *, min_prefix_len, **_: {"prefix_len": saved} if saved >= min_prefix_len else None)
    chat = manager.get_or_create("chat")
    assert chat.try_begin_generation()
    memguard._install(monkeypatch, memguard._Machine(manager.bank, base_gib=91.0, cache_gib=0.0, host_gib=2.0))
    who = {"model_path": "models/flash-next", "mtp_enabled": True}
    told = srv._prefill_admission_shed(
        memguard._flash_next_state(manager), prompt_ids=prompt, session_bank=manager.bank, session_id="chat", restore_identity=who
    )
    chat.end_generation()
    assert bool(told.get("refused")) is refused and told["miss_tokens"] == len(prompt) - saved


# ---------------------------------------------------------------- the whole server; ``play`` fails when anybody is refused


def test_helpers_of_two_chats_at_once_are_served(server: Any) -> None:  # noqa: F811
    """Each request in the line had its chat kept, so every chat was. Four of six helpers were refused."""
    rules = {c: f"These are the rules of house {c}. " + LINE * (9_400 // 15) for c in "AB"}
    for c in "AB":
        turn = [{"role": "system", "content": rules[c]}, {"role": "user", "content": f"Read this for {c}. " + LINE * (20_600 // 15)}]
        server.play([Talk(f"chat-{c}", ("long", turn, "Read.</think>It is about a cart.", []))])
    server.room_for(2_000)
    rows = server.play([
        Talk(f"helper-{c}{k}", ("side", [{"role": "system", "content": rules[c]}, {"role": "user", "content": f"Helper {c}{k}. " + LINE * 400}], "Done.</think>" + LINE * 20, []))
        for k in range(3) for c in "AB"
    ])
    assert len(rows) == 8, report(rows)


def test_a_chats_next_turn_beside_its_helpers_is_served_with_them(server: Any) -> None:  # noqa: F811
    """OpenCode's summary comes beside the chat's next turn. All three were refused, the chat's own turn too."""
    rules, read = LINE * (9_400 // 15), "Read this. " + LINE * (50_600 // 15)
    turn = [{"role": "system", "content": rules}, {"role": "user", "content": read}]
    server.play([Talk("chat", ("long", turn, "Read.</think>It is about a cart.", []))])
    server.room_for(20_000)
    turn = [*turn, {"role": "assistant", "reasoning_content": "Read.", "content": "It is about a cart."}, {"role": "user", "content": "Go on. " + LINE * 12}]
    again = Talk("again", ("long", turn, "Yes.</think>" + LINE * 20, []))
    again.asks[0]["headers"]["x-mtplx-session-id"] = "chat-long"  # the same chat
    rows = server.play([
        again,
        *(Talk(f"helper-{k}", ("side", [{"role": "system", "content": rules}, {"role": "user", "content": f"Helper {k}. " + LINE * 400}], "Done.</think>" + LINE * 20, [])) for k in range(2)),
    ])
    assert len(rows) == 4, report(rows)


def test_a_helper_is_served_without_an_ssd_and_the_chat_is_read_again(server: Any) -> None:  # noqa: F811
    server.tier.mode = "off"
    _took, rows = _chat_with_helpers(server, 60_000, 2, room=10_000)
    again = next(row for row in rows if row["entry"].startswith("chat-again"))
    assert again["possible"] - again["reached"] > 40_000, report(rows)
    with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/health", timeout=30) as reply:
        store = json.load(reply)["session_bank"]
    assert store["last_way_out_chats"] >= 1 and store["last_way_out_unsaved"] >= 1
