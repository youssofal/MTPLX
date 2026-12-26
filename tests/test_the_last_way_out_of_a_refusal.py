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
from mtplx.batching.v3_scheduler import V3RequestSpec
from tests.client_simulation import Talk, report
from tests.test_clients_find_their_cache import LINE, _chat_with_helpers, server  # noqa: F401  the fixture
from tests.test_group_growth_keeps_the_chat_that_just_ended import GROWTH, _slot, desk  # noqa: F401  the fixture
from tests.test_qwen4_capacity import _start_merged_decode, _unit_qwen4_scheduler
from tests.test_w2_concurrency_scheduler import VirtualClock

NOW = time.time()  # a chat nobody has used for an hour is no beginning for anybody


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
