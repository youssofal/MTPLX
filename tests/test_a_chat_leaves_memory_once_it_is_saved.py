"""Memory lets go of a chat once the SSD has it, and of the right chat first.

A chat chosen to go used to leave the bank at once, saved or not (#795: two agents that do not fit in memory together
take turns; 25 December 2026: a main chat waited for its agents, the Mac ran short, and 91,375 tokens were read again).
Now the only copy of a chat stays, and serves its chat, until it is written. The real bank and the real store on disk.
"""

from __future__ import annotations

import gc
import threading
import time
import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.session_bank import SessionBank
from tests.test_v32_n6_bank_leak_pins_ssd import _ToyKV, _ToyRuntime

CHAT_A = list(range(100, 132))
CHAT_B = list(range(200, 232))
IDENTITY = {"hidden_variant": "post_norm", "mtp_history_policy": "cycle"}


class Desk:
    """A bank with room for one toy chat (or ``room`` for more), on an engine that never has a moment for itself."""

    def __init__(self, tmp_path: Path, *, room: int = 3500, ssd: str = "on") -> None:
        self.runtime = _ToyRuntime(recurrent=False)
        self.cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode=ssd, min_prefix_tokens=8, block_size=8)
        self.bank = SessionBank(max_entries=16, max_bytes=room, per_session_max_bytes=room, cold_tier=self.cold)
        self.bank.cold_enqueue_dispatch = lambda job: None

    def commit(
        self, session: str, tokens: list[int], cache: list[Any] | None = None, *, lease: bool = True, **more: Any
    ) -> Any:
        entry = self.bank.put(
            runtime=self.runtime,
            token_ids=tokens,
            cache=cache or [_ToyKV(len(tokens), seed=tokens[0], one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=lease,
            session_id=session,
            **{**IDENTITY, **more},
        )
        assert entry is not None and entry.live_ref_only is lease
        return entry

    def resume(self, session: str, prompt: list[int]) -> Any:
        return self.bank.restore(
            self.runtime, prompt, mode="reference", session_id=session, require_mtp_history=False, **IDENTITY
        )

    def rounds(self, until: Any, limit_s: float = 60.0) -> None:
        end = time.monotonic() + limit_s
        while not until():
            assert time.monotonic() < end, self.bank.eviction_log
            self.bank.save_between_rounds(set)
            time.sleep(0.0005)

    def resident(self) -> list[str]:
        return [str(entry.session_id) for entry in self.bank._entries.values()]


@pytest.fixture
def desk(tmp_path: Path):
    desks: list[Desk] = []

    def make(**more: Any) -> Desk:
        desks.append(Desk(tmp_path / str(len(desks)), **more))
        return desks[-1]

    yield make
    for one in desks:
        one.cold.close()


def test_a_chat_that_has_to_go_stays_until_the_ssd_has_it_and_then_nothing_of_it_is_left(desk) -> None:
    desk = desk()
    kv = _ToyKV(len(CHAT_A), seed=1, one_copy=True)
    gone = weakref.ref(kv)
    a = desk.commit("a", CHAT_A, [kv])
    del kv
    b = desk.commit("b", CHAT_B)
    assert desk.resident() == ["a", "b"] and a.leaves and not b.leaves
    assert desk.bank.leaving_nbytes == a.held_nbytes > 0
    plan = desk.bank.plan_restore(CHAT_A + [999], runtime=desk.runtime, require_mtp_history=False, **IDENTITY)
    assert (plan["source"], plan["ram_reuse_tokens"]) == ("ram", len(CHAT_A))
    gc.collect()
    gc.disable()
    try:
        desk.rounds(lambda: desk.resident() == ["b"])
        assert gone() is None
    finally:
        gc.enable()
    assert desk.bank.entry_is_durable(a) and not desk.bank.entry_is_durable(b) and desk.bank.leaving_nbytes == 0
    got = desk.resume("a", CHAT_A + [999])
    assert got.cache_source == "ssd" and got.entry.prefix_len == got.cache[0].offset == len(CHAT_A)


def test_the_draft_history_goes_with_its_chat(desk) -> None:
    desk = desk(room=5500)
    kv, draft = _ToyKV(len(CHAT_A), seed=1, one_copy=True), _ToyKV(len(CHAT_A) - 1, seed=2, one_copy=True)
    gone = weakref.ref(kv), weakref.ref(draft)
    a = desk.commit("a", CHAT_A, [kv], mtp_history_policy="committed", mtp_history_cache_ref=[draft])
    assert a.mtp_history_cache_ref == [draft]
    del kv, draft
    desk.commit("b", CHAT_B)
    desk.commit("c", [300 + i for i in range(32)])
    gc.collect()
    gc.disable()
    try:
        desk.rounds(lambda: "a" not in desk.resident())
        assert [ref() for ref in gone] == [None, None]
    finally:
        gc.enable()
    assert desk.bank.entry_is_durable(a)


@pytest.mark.parametrize("writer", ["has not started", "is at work"])
def test_a_chat_that_comes_back_in_time_goes_on_where_it_was_and_stays(desk, writer) -> None:
    desk = desk()
    kv = _ToyKV(len(CHAT_A), seed=1, one_copy=True)
    a = desk.commit("a", CHAT_A, [kv])
    desk.commit("b", CHAT_B)
    if writer == "is at work":
        desk.rounds(lambda: desk.bank._chat_save is not None and desk.bank._chat_save.waits)
    save = desk.bank._chat_save
    got = desk.resume("a", CHAT_A + [999])
    assert got.cache_source != "ssd" and got.cache[0] is kv and kv.offset == len(CHAT_A)
    assert not a.leaves
    desk.rounds(lambda: save is None or desk.bank._chat_save is not save)
    assert not desk.bank.entry_is_durable(a) and not a.save_refused
    # Its next turn is committed, and the other chat has to go now.
    desk.commit("a", CHAT_A + [999] * 8)
    desk.rounds(lambda: desk.resident() == ["a"])
    assert desk.resume("b", CHAT_B + [7]).cache_source == "ssd"


def test_of_the_chats_that_have_to_go_the_one_used_last_is_written_first(desk) -> None:
    """The Mac may stop waiting before all are written, and he is most likely to come back to that one."""

    desk = desk(room=1 << 20)
    entries = [desk.commit(name, [1000 * n + i for i in range(32)]) for n, name in enumerate("abc", start=1)]
    for entry, age in zip(entries, (50, 5, 500)):
        entry.last_access_s -= age
    assert desk.bank.shrink_to_bytes(0, reason="memory_pressure_critical") == 0
    left = []
    while desk.resident():
        now = desk.resident()
        desk.rounds(lambda: desk.resident() != now)
        left += set(now) - set(desk.resident())
    assert left == ["b", "a", "c"]


def _nobody_waits(desk: Desk) -> bool:
    return desk.bank._chat_save is None and not desk.bank.leaving_nbytes


@pytest.mark.parametrize(
    "why", ["the SSD is off", "there is no engine", "the disk is full", "it is on the SSD", "the chat went on"]
)
def test_nothing_waits_for_the_ssd_in_vain(desk, monkeypatch, why) -> None:
    desk = desk(room=1 << 20, ssd="off" if why == "the SSD is off" else "on")
    a = desk.commit("a", CHAT_A, lease=why != "the chat went on")
    if why == "it is on the SSD":
        a.last_access_s -= 60
        desk.rounds(lambda: a.cold_encode_completed_at is not None)
    elif why == "there is no engine":
        desk.bank.cold_enqueue_dispatch = None
    elif why == "the disk is full":
        monkeypatch.setattr(desk.cold, "_free_disk_bytes", lambda: 1 << 20)
    elif why == "the chat went on":
        desk.commit("a", CHAT_A[:30] + list(range(500, 540)))  # its answer came back without the reasoning
        assert len(desk.resident()) == 2
    gone = desk.bank.shrink_to_bytes(0, reason="memory_pressure_critical")
    if why == "the disk is full":
        assert gone == 0
        desk.rounds(lambda: a.save_refused)
        assert _nobody_waits(desk)
    else:
        assert gone == 1 and a.token_ids not in desk.bank._entries


def test_summary_keeps_a_parent_already_scheduled_to_leave(desk) -> None:
    desk = desk(room=1 << 20)
    entry = desk.commit("a", CHAT_A)
    bank = desk.bank
    bank.shrink_to_bytes(0, reason="memory_pressure_critical")
    assert entry.leaves
    with bank.protect_read_along_parent("a"):
        assert bank.leaving_nbytes == 0
        assert bank.stop_waiting_for_the_ssd() == 0
        desk.rounds(lambda: bank.entry_is_durable(entry) and bank._chat_save is None)
        assert not entry.leaves
        assert bank.move_durable_entries_to_ssd([entry.token_ids])["entries"] == 0
        assert desk.resident() == ["a"]
    assert bank.move_durable_entries_to_ssd([entry.token_ids])["entries"] == 1


def test_memory_that_cannot_wait_does_not(desk) -> None:
    desk = desk(room=1 << 20)
    desk.commit("a", CHAT_A)
    assert desk.bank.shrink_to_bytes(0, reason="memory_pressure_critical") == 0 and desk.resident() == ["a"]
    desk.rounds(lambda: desk.bank._chat_save is not None)
    save = desk.bank._chat_save
    assert desk.bank.stop_waiting_for_the_ssd() == 1 and desk.resident() == []
    desk.rounds(lambda: _nobody_waits(desk))
    assert save.stored is None and save.error is None


def test_who_goes_first(desk) -> None:
    """Older states of a chat that has a newer one, chats of agents whose main chat has gone on, the rest by age. A
    chat that waits for its agents is as recent as they are. What every new chat begins with goes last."""

    desk = desk(room=1 << 20, ssd="off")
    now = time.time()
    ages = {
        "waits": 1300,  # his main chat: the last thing it did was to start five agents
        "waits:agent:1": 40,
        "waits:agent:2": 5,
        "yesterday": 3000,
        "went on": 20,
        "went on:agent:1": 700,
        "anon-1": 25,
    }
    for number, (session, age) in enumerate(ages.items()):
        entry = desk.commit(session, [1000 * (number + 1) + i for i in range(32)])
        entry.last_access_s = now - age
        desk.bank._session_last_active[session] = time.monotonic() - age
    older = [90_000 + i for i in range(40)]
    for tokens, lease in ((older, False), ([*older[:38], *range(91_000, 91_020)], True)):
        desk.commit("talks", tokens, lease=lease).last_access_s = now
    beginning = desk.commit("start", [80_000 + i for i in range(32)])
    beginning.pinned_preamble, beginning.last_access_s = True, now - 9000

    left = []
    while desk.resident():
        before = {key: entry.session_id for key, entry in desk.bank._entries.items()}
        assert desk.bank.shrink_to_bytes(desk.bank.total_nbytes - 1) == 1
        left += [(session, len(key)) for key, session in before.items() if key not in desk.bank._entries]
    assert [f"{session} {length}" if session == "talks" else session for session, length in left] == [
        "talks 40", "went on:agent:1", "yesterday", "anon-1", "waits:agent:1", "went on", "waits:agent:2", "waits",
        "talks 58", "start",
    ]  # fmt: skip


def test_two_agents_that_do_not_fit_together_take_turns_without_a_pause(desk) -> None:
    """#795 on the real scheduler, with foreground work always waiting: every chat that has to go reaches the SSD, the
    others never wait for its write, and no lock of the server or the bank is held for it."""

    desk, scheduler, stop = desk(), ModelWorkScheduler(idle_grace_s=10.0, persistence_quiet_grace_s=10.0), []
    bank, writers = desk.bank, set()
    bank.cold_enqueue_dispatch = lambda job: scheduler.submit_idle_persistence(
        job, coalesce_key=getattr(job, "coalesce_key", None)
    )
    spill = desk.cold.spill_entry
    desk.cold.spill_entry = lambda *a, **k: (writers.add(threading.current_thread().name), spill(*a, **k))[1]

    def a_round() -> None:
        bank.save_between_rounds(set)
        if not stop:
            scheduler.submit_foreground(a_round)
        time.sleep(0.0005)

    try:
        scheduler.submit_foreground(lambda: mx.set_default_device(mx.cpu)).result(30)
        scheduler.submit_foreground(a_round)
        entries = [
            scheduler.submit_foreground(desk.commit, f"s{i}", [1000 * i + j for j in range(1, 33)]).result(30)
            for i in range(5)
        ]
        end = time.monotonic() + 60
        while desk.resident() != ["s4"] and time.monotonic() < end:
            time.sleep(0.01)
        assert desk.resident() == ["s4"] and writers == {"mtplx-chat-save"}
        assert all(scheduler.submit_foreground(bank.entry_is_durable, entry).result(30) for entry in entries[:4])
    finally:
        stop.append(True)
        scheduler.shutdown()


def test_a_lone_answer_leaves_a_gap_only_for_a_chat_that_waits(desk) -> None:
    """It has its next round on the GPU whenever it reports a token, and a copy made then would wait behind it."""

    desk, asked = desk(room=1 << 20), []
    a = desk.commit("a", CHAT_A)
    under_way = lambda: asked.append(True) or False  # noqa: E731
    desk.bank.save_between_rounds(set, under_way)
    assert not desk.bank.save_waits and not asked
    a.last_access_s -= 60
    desk.bank._next_save_look = 0.0
    desk.bank.save_between_rounds(set, under_way)
    assert desk.bank.save_waits and asked and desk.bank._chat_save is None
    desk.rounds(lambda: a.cold_encode_completed_at is not None)
    assert not desk.bank.save_waits
