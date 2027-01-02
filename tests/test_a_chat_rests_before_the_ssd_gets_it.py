"""A chat that goes on is not written to the SSD again and again.

3.2.0 wrote a chat after every turn that left the engine half a second, each time with its newest recurrent states, 64 MB
each on the 35B, which its next turn made old: 9 GB in seven minutes with five agents, 21 GB in an hour of an evening.
While the store has room a chat rests in memory now, and is saved after a long rest, when memory wants its place, or when
the server stops. The real scheduler with the server's own wiring, the real store on disk; only the model is a stand-in.
"""

from __future__ import annotations

import asyncio
import fcntl
import struct
import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import pytest

import mtplx.server.openai as srv
import mtplx.session_bank as bank_file
from mtplx.cache_bank import cold_tier
from mtplx.session_bank import cold_persistence_key
from tests.test_a_main_chat_waits_for_its_agents import IDENTITY, MAIN, Evening, _ToyKV

NEVER = 3600.0
F_LOG2PHYS_EXT = 65  # <sys/fcntl.h>


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """An engine that is idle between two turns. ``desk.rest(...)`` says how long a chat rests."""

    one = Evening(tmp_path)
    one.scheduler.idle_grace_s = one.scheduler.persistence_quiet_grace_s = 0.01
    srv._wire_saves_to_scheduler(one.bank, one.scheduler)
    one.state.session_bank_cold_tier = one.tier

    def rest(long=NEVER, short=0.05, longest=NEVER):
        monkeypatch.setattr(bank_file, "LONG_REST_S", long)
        monkeypatch.setattr(bank_file, "REST_S", short)
        monkeypatch.setattr(bank_file, "LONGEST_UNSAVED_S", longest)

    one.rest = rest
    rest()
    yield one
    one.scheduler.shutdown()
    one.tier.close()


def turn(desk, session, tokens, *, lease=True, dim=8):
    put = lambda: desk.bank.put(  # noqa: E731
        runtime=desk.runtime,
        token_ids=tokens,
        cache=[_ToyKV(len(tokens), dim=dim, seed=tokens[0], one_copy=lease)],
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=mx.ones((1, 1, 8), dtype=mx.float16),
        keep_live_ref=lease,
        session_id=session,
        **IDENTITY,
    )
    return desk.on_the_models_thread(put)


def saves(desk):
    stats = desk.tier.stats()
    return int(stats.get("spill_writes", 0)) + int(stats.get("writes_completed", 0))


def on_the_ssd(desk, *entries):
    return [desk.bank.entry_is_durable(entry) for entry in entries]


@pytest.mark.parametrize("lease", [True, False], ids=["one copy", "a snapshot"])
def test_a_chat_that_goes_on_is_saved_once_when_it_rests(desk, lease):
    desk.rest(long=3)  # far more than a turn takes, also on a Mac with forty other jobs
    for n in range(4):  # a quarter of a second between two turns, in which the engine has nothing to do
        newest = turn(desk, "chat", MAIN[: 128 + 64 * n], lease=lease)
        time.sleep(0.25)
        assert saves(desk) == 0
    assert desk.scheduler.persistence_pending() == 0 and not desk.scheduler.any_pending_or_active()  # the fans may stop
    # The manifest row lands before the tier counts the write; wait for both or the
    # counter can still be zero under load.
    desk.wait(lambda: desk.bank.entry_is_durable(newest) and saves(desk) >= 1)
    assert on_the_ssd(desk, newest) == [True] and saves(desk) == 1


def test_it_is_saved_as_soon_as_it_rests_when_room_gets_short(desk):
    chat = turn(desk, "chat", MAIN)
    desk.bank.hurry_saves()  # the guard looks: there is room
    time.sleep(0.3)
    assert saves(desk) == 0
    desk.bank.max_bytes = int(chat.held_nbytes / 0.8)
    desk.bank.hurry_saves()
    desk.wait(lambda: desk.bank.entry_is_durable(chat))
    assert on_the_ssd(desk, chat) == [True]
    other = turn(desk, "chat", MAIN + [7] * 64)  # and from now on without the guard
    desk.wait(lambda: desk.bank.entry_is_durable(other))
    assert on_the_ssd(desk, other) == [True]


def test_it_is_saved_as_soon_as_it_rests_when_other_apps_take_the_memory(desk, monkeypatch):
    """The guard's own loop, on a Mac that warns while an answer is under way. It trims nothing yet, but when the last
    memory goes in the middle of a prompt, chats go without a save."""

    chat = turn(desk, "chat", MAIN)
    monkeypatch.setattr(srv, "_memory_pressure_level", lambda: 2)
    monkeypatch.setattr(srv, "_engine_busy_signal", lambda _: True)

    async def watch():
        guard, end = asyncio.ensure_future(srv._memory_pressure_loop(desk.state, interval_s=0.01)), time.monotonic() + 5
        while not desk.bank.entry_is_durable(chat) and time.monotonic() < end:
            await asyncio.sleep(0.01)
        guard.cancel()
        await asyncio.wait([guard])

    asyncio.run(watch())
    assert on_the_ssd(desk, chat) == [True] and desk.bank._entries.get(chat.token_ids) is chat


def test_a_chat_that_never_rests_is_saved_now_and_then(desk):
    desk.rest(short=NEVER, longest=0.8)
    begun, tokens = time.monotonic(), MAIN[:64]
    while saves(desk) == 0 and time.monotonic() < begun + 20:
        tokens = [*tokens, 9, 9, 9, 9]
        turn(desk, "chat", tokens)
        time.sleep(0.15)
    assert saves(desk) == 1 and time.monotonic() - begun > 0.7
    assert desk.bank._persistence_pending_since.get("ssd_cold:chat", time.monotonic()) > begun + 0.7


def test_a_chat_that_rests_among_others_that_write_is_saved_after_the_same_rest(desk):
    chat = turn(desk, "chat", MAIN)
    look = lambda: next(iter(desk.bank._to_save({"somebody else"})), None)  # noqa: E731
    chat.last_access_s -= 60
    assert look() is None
    desk.rest(long=50)
    assert look() is chat


def test_the_rest_is_short_for_a_state_that_costs_minutes_to_rebuild(desk, monkeypatch):
    """The rest a chat gets before the SSD takes it, by size: over the line in tokens or bytes it
    rests only LARGE_STATE_REST_S, under it the long rest that spares small states from write
    wear; with no room, as soon as it rests."""

    monkeypatch.setattr(bank_file, "LONG_REST_S", 300.0)
    monkeypatch.setattr(bank_file, "REST_S", 0.05)
    key = "ssd_cold:chat"
    small = SimpleNamespace(prefix_len=99_999, held_nbytes=(1 << 30) - 1, nbytes=1)
    over_tokens = SimpleNamespace(prefix_len=100_000, held_nbytes=1, nbytes=1)
    over_bytes = SimpleNamespace(prefix_len=1, held_nbytes=1 << 30, nbytes=1 << 30)
    bank = desk.bank
    assert bank._rest_before_a_save(key, True, small) == pytest.approx(300.0)
    assert bank._rest_before_a_save(key, True, over_tokens) == pytest.approx(60.0)
    assert bank._rest_before_a_save(key, True, over_bytes) == pytest.approx(60.0)
    assert bank._rest_before_a_save(key, True, None) == pytest.approx(300.0)  # legacy wiring keeps the long rest
    assert bank._rest_before_a_save(key, False, over_tokens) == pytest.approx(0.05)  # room is short: as soon as it rests
    # A chat unsaved for LONGEST_UNSAVED_S is capped: its rest shrinks toward zero.
    monkeypatch.setattr(bank_file, "LONGEST_UNSAVED_S", 100.0)
    bank._persistence_pending_since[key] = time.monotonic() - 95
    assert bank._rest_before_a_save(key, True, over_tokens) == pytest.approx(5.0)


def test_a_large_state_reaches_the_ssd_on_its_short_rest_while_a_small_one_waits(desk, monkeypatch):
    """2027-01-02 live loss: a 6.9 GB state rested LONG_REST_S across turns that kept moving its
    window, the engine evicted it before the drive ever got it, and the next request re-prefilled
    all 256960 tokens of it (414 s). A state this large costs minutes to rebuild, so it rests only
    LARGE_STATE_REST_S; the long rest stays for the small ones."""

    monkeypatch.setattr(bank_file, "LARGE_STATE_MIN_TOKENS", 64)
    monkeypatch.setattr(bank_file, "LARGE_STATE_REST_S", 1.0)
    desk.rest(long=NEVER)  # room is there: a small state would rest forever
    small = turn(desk, "small", MAIN[:32])
    large = turn(desk, "large", MAIN[:128])
    assert not bank_file._is_a_costly_state(small) and bank_file._is_a_costly_state(large)
    begun = time.monotonic()
    while not desk.bank.entry_is_durable(large) and time.monotonic() - begun < 15:
        time.sleep(0.1)
    elapsed = time.monotonic() - begun
    assert on_the_ssd(desk, large) == [True] and elapsed < 10  # it went on its short rest
    assert on_the_ssd(desk, small) == [False] and saves(desk) == 1  # the small one never got its turn


def test_when_the_server_stops_every_chat_is_saved(desk, capsys):
    """Resting chats, one without a name, one whose last turn has just ended, and one that has left memory."""

    chats = [turn(desk, name, [1000 * n + at for at in range(64)]) for n, name in enumerate(("a", "b", None), start=1)]
    gone = turn(desk, "gone", [9000 + at for at in range(64)], lease=False)
    desk.bank.cold_enqueue_hurry = lambda *_a, **_k: None  # its save has not run when the server stops
    desk.on_the_models_thread(desk.bank._evict_entry, gone, reason="expired")
    srv._wire_saves_to_scheduler(desk.bank, desk.scheduler)
    assert saves(desk) == 0
    desk.scheduler.hurry_idle_persistence(coalesce_key="ssd_cold:gone")
    outcome = srv._shutdown_flush_cold_writes(desk.state)
    assert on_the_ssd(desk, *chats, gone) == [True] * 4
    assert outcome["pending_before"] == outcome["flushed"] in (3, 4) and outcome["remained"] == 0  # the fourth may be faster
    assert "remained" not in capsys.readouterr().out
    assert srv._shutdown_flush_cold_writes(desk.state)["pending_before"] == 0


def test_health_says_what_was_written(desk, monkeypatch):
    written, write = [], cold_tier.write_file
    monkeypatch.setattr(cold_tier, "write_file", lambda path, raw, **k: (written.append((path.suffix, len(raw))), write(path, raw, **k)))
    turn(desk, "a", MAIN), turn(desk, "b", MAIN + [7] * 64)
    assert srv._shutdown_flush_cold_writes(desk.state)["flushed"] == 2
    assert desk.tier.stats()["written_bytes_since_start"] == sum(size for kind, size in written if kind != ".json") > 0


def on_the_drive(path):
    """Whether every byte of a file has its place on the drive. One that is only in the Mac's memory has none."""

    size, at = path.stat().st_size, 0
    with open(path, "rb") as file:
        while at < size:
            try:
                answer = fcntl.fcntl(file, F_LOG2PHYS_EXT, struct.pack("=Iqq", 0, size - at, at))
            except OSError:
                return False
            at += struct.unpack("=Iqq", answer)[1]
    return True


@pytest.mark.skipif(sys.platform != "darwin", reason="asks the Mac's file system")
def test_a_chat_counts_as_saved_only_when_the_drive_has_it(desk, monkeypatch):
    """A power cut takes what the Mac or the drive still has in memory. Then the list of saved chats named a chat whose
    files were empty."""

    order, control, write, row = [], fcntl.fcntl, cold_tier.write_file, desk.tier._insert_manifest

    def install(meta):
        rows = [path for path in (desk.tier.base_dir / "blobs").rglob("*.bin") if path.stat().st_size > 1 << 16]
        order.append(("row", len(rows) >= 16 and all(map(on_the_drive, rows))))
        return row(meta)

    monkeypatch.setattr(fcntl, "fcntl", lambda fd, what, *more: (order.append("flush") if what == fcntl.F_FULLFSYNC else None, control(fd, what, *more))[1])
    monkeypatch.setattr(cold_tier, "write_file", lambda path, raw, **k: (order.append("file"), write(path, raw, **k)))
    monkeypatch.setattr(desk.tier, "_insert_manifest", install)
    turn(desk, "a", MAIN, dim=512)
    srv._shutdown_flush_cold_writes(desk.state)
    assert order[-3:] == ["file", "flush", ("row", True)] and set(order[:-3]) == {"file"}


def test_a_chat_no_disk_can_take_does_not_hold_up_the_stop(desk, monkeypatch):
    turn(desk, "chat", MAIN)
    monkeypatch.setattr(desk.tier, "_free_disk_bytes", lambda: 1 << 20)
    begun = time.monotonic()
    assert srv._shutdown_flush_cold_writes(desk.state)["remained"] == 0
    assert time.monotonic() - begun < 5


def test_a_chat_that_leaves_memory_is_saved_now_and_frees_its_rows(desk):
    chat = turn(desk, "chat", MAIN, lease=False)
    desk.on_the_models_thread(desk.bank._evict_entry, chat, reason="expired")
    desk.wait(lambda: desk.bank.entry_is_durable(chat) and not desk.bank._queued_holders())
    assert on_the_ssd(desk, chat) == [True] and not desk.bank._queued_holders()
    got = desk.on_the_models_thread(
        desk.bank.restore, desk.runtime, [*MAIN, 7], mode="reference", session_id="chat", require_mtp_history=False, **IDENTITY
    )
    assert got.cache_source == "ssd" and got.entry.prefix_len == len(MAIN)


def test_the_next_turn_of_a_chat_without_a_name_takes_the_place_of_the_last(desk):
    """Clients that send no session get a new name for every request. Each state would be written for nothing."""

    desk.rest(long=2)
    first = turn(desk, "anon-1", MAIN[:128], lease=False)
    newest = turn(desk, "anon-2", MAIN[:256], lease=False)
    assert first.token_ids not in desk.bank._entries
    desk.wait(lambda: desk.bank.entry_is_durable(newest))
    time.sleep(0.2)
    assert on_the_ssd(desk, first, newest) == [False, True] and saves(desk) == 1


def test_a_chat_that_has_to_make_room_for_its_own_next_prompt_is_written_first(desk):
    """The last step before a request is refused. The save used to be queued by then, or done."""

    chat = turn(desk, "chat", MAIN)
    move = desk.bank.move_durable_entries_to_ssd
    assert desk.on_the_models_thread(move, [chat.token_ids])["entries"] == 0
    assert desk.on_the_models_thread(lambda: move([chat.token_ids], write_first=True))["entries"] == 1
    assert on_the_ssd(desk, chat) == [True] and chat.token_ids not in desk.bank._entries
    assert cold_persistence_key(chat) in desk.bank._persistence_pending or not desk.bank._persistence_pending


# ---- helpers: a client starts one after the other, and nobody goes on from the chat of one that gave its report

RULES = 32  # tokens every helper begins with


def helper(desk, number, *, reported=True, begins="helpers"):
    session = f"main:agent:{number}"
    entry = turn(desk, session, [*range(500, 500 + RULES), *range(1000 * number, 1000 * number + 64)])
    entry.pinned_boundary_positions, entry._pinned_prefix_digests = {RULES}, {RULES: begins}
    desk.bank.note_answer(session, final=reported)
    return entry


def test_of_helpers_that_reported_the_ssd_gets_only_what_the_next_one_begins_with(desk):
    first, second, at_work = helper(desk, 1), helper(desk, 2), helper(desk, 3, reported=False)
    other_kind = helper(desk, 4, begins="reviewers")
    srv._shutdown_flush_cold_writes(desk.state)
    saved = on_the_ssd(desk, first, second, at_work, other_kind)
    assert saved[2:] == [True, True] and sum(saved[:2]) <= 1  # the beginning of 1 and 2 came with 3, or with one of them
    assert desk.bank._beginnings_saved == {"helpers", "reviewers"}


def test_memory_lets_go_of_a_helper_that_reported_without_a_save(desk):
    main, one, at_work = turn(desk, "main", MAIN), helper(desk, 1), helper(desk, 2, reported=False)
    desk.bank._beginnings_saved.add("helpers")
    assert desk.bank.shrink_to_bytes(0) == 1 and one.token_ids not in desk.bank._entries
    assert main.leaves and at_work.leaves  # they go once the SSD has them
    desk.wait(lambda: not desk.bank._entries)
    assert on_the_ssd(desk, main, one, at_work) == [True, False, True]


def test_a_helper_that_reported_leaves_memory_after_a_long_rest(desk):
    one, at_work = helper(desk, 1), helper(desk, 2, reported=False)
    desk.bank._beginnings_saved.add("helpers")
    turn(desk, "main", MAIN)
    desk.rest(long=200)

    def silent(entry, seconds):
        entry.last_access_s = time.time() - seconds
        desk.bank._session_last_active[entry.session_id] = time.monotonic() - seconds

    silent(one, 150), silent(at_work, 250)
    assert desk.bank.finished_agents() == []  # somebody may still ask the first one; the second has to be saved
    silent(one, 250)
    assert desk.bank.finished_agents() == [one.session_id]
    helper(desk, 1, reported=False)  # it was asked after all
    assert desk.bank.finished_agents() == []


@pytest.mark.parametrize("answer", ["a report", "a tool call", "cut off", "of the main chat"])
def test_the_server_says_which_answer_was_a_report(desk, monkeypatch, answer):
    session = "main" if answer == "of the main chat" else "main:agent:1"
    monkeypatch.setattr(srv, "_metric_for_request", lambda *_: {"session_id": session})
    finish = {"a tool call": "tool_calls", "cut off": "length"}.get(answer, "stop")
    srv._merge_final_bridge_stats_into_latest_metrics(desk.state, {"request_id": "r", "finish_reason": finish})
    assert desk.bank._reported == ({session} if answer == "a report" else set())
