"""A chat that waits reaches the SSD while the engine works for others.

25 December 2026, Claude Code on the 35B: the main chat waited 22 minutes for its five agents. The SSD writer ran only
while the model's thread had nothing to do, which was never, memory ran short, and 91,375 tokens were read again. The
writer has a thread of its own now and gets the rows between two rounds of the others. The real bank, the real store
on disk, the real page pool, and rows that spell their tokens.
"""

from __future__ import annotations

import errno
import gc
import io
import threading
import time
import weakref

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache
from test_a_chat_at_rest_in_its_groups_pages import OTHER, _third_turn
from test_chat_rows_held_once import Agents, _attention, _on_the_processor, _spells  # noqa: F401

from mtplx.cache_bank import SessionBankColdTier, chat_save, cold_tier
from mtplx.cache_bank.chat_save import REST_S, in_host_memory
from mtplx.cache_bank.codec import TreeCodec
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.models import qwen4_exp as q4


@pytest.fixture
def ssd(tmp_path):
    """Chats on a bank with an SSD, on an engine that never has a moment for itself."""

    tiers = []

    def start():
        tier = SessionBankColdTier(base_dir=tmp_path / "ssd", mode="on", min_prefix_tokens=1)
        tiers.append(tier)
        agents = Agents(cold_tier=tier)
        agents.bank.cold_enqueue_dispatch = lambda job: None
        return agents

    yield start
    for tier in tiers:
        tier.close()


def _waited(agents, seconds=REST_S + 1):
    for entry in agents.held():
        entry.last_access_s -= seconds


def _rounds(agents, between=lambda: None, *, until=None, busy=("agent",), limit_s=60.0):
    """The others' rounds, until the chat's newest state is on the SSD (or ``until``)."""

    bank, end = agents.bank, time.monotonic() + limit_s
    until = until or (lambda: agents.held()[-1].cold_encode_completed_at is not None)
    while not until():
        assert time.monotonic() < end, bank.eviction_log
        bank._next_save_look = 0.0
        bank.save_between_rounds(lambda: set(busy))
        between()
        time.sleep(0.0005)


def _recurrent_of(point):
    layer = ArraysCache(size=2)
    layer[0], layer[1] = point.states[1]
    return layer


def _comes_back_from_the_ssd(start, tokens):
    agents = start()
    got = agents.restore(tokens + [5, 6])
    assert got is not None and got.cache_source == "ssd" and got.entry.prefix_len == len(tokens)
    assert _spells(got.cache, got.mtp_history_cache, tokens) and float(got.logits[0, 0]) == float(len(tokens))
    return got


@pytest.mark.parametrize("home", ["rows of its own", "its group's pages"])
def test_a_chat_that_waits_for_its_agents_is_written_while_they_write(ssd, home):
    agents = ssd()
    states = agents.turns(2)
    if home == "its group's pages":
        _, by_length, *_ = _third_turn(agents, states)
        states = list(by_length.values())
        assert isinstance(agents.held()[-1].cache_ref[0], q4.HeldQSACache)
    longest = max(states, key=len)
    _waited(agents)
    _rounds(agents)
    assert agents.held()[-1].prefix_len == len(longest)  # still in memory as well
    assert _spells((again := agents.restore(longest + [5])).cache, again.mtp_history_cache, longest)
    got = _comes_back_from_the_ssd(ssd, longest)
    assert [r[0] for r in got.entry.gdn_boundaries or got.entry.gdn_boundary_loader()] == [r[0] for r in agents.checkpoints]


@pytest.mark.parametrize("writer", ["between the others' rounds", "while the engine is idle", "before memory lets go of it"])
def test_a_chat_that_rests_has_its_state_in_memory_once_after_the_save_too(ssd, writer):
    """A chat has a point at its end. Its copy of the state is only planned, for when the chat goes on. The save asked for
    it, and from then on the state was there twice: 64 MB on the 35B for every chat that rests."""

    def planned(point):
        mx.export_to_dot(graph := io.StringIO(), [leaf for row in point.states if row for leaf in row])
        return "rectangle" in graph.getvalue()  # something in it has still to be computed

    agents, tokens, jobs = ssd(), [1 + at % 700 for at in range(700)], []
    agents.bank.cold_enqueue_dispatch = jobs.append
    entry = agents.put(tokens, lease=True)
    place, point, _ = entry.gdn_boundaries[-1]
    assert place == len(tokens) and planned(point)
    if writer == "between the others' rounds":
        _waited(agents)
        _rounds(agents)
    elif writer == "while the engine is idle":
        jobs[-1]()
    else:
        assert agents.bank._write_out_before_release(entry, reason="test")
    assert entry.cold_encode_completed_at is not None and planned(point)
    again = _comes_back_from_the_ssd(ssd, tokens).entry
    place, point, _ = (again.gdn_boundaries or again.gdn_boundary_loader())[-1]
    assert place == len(tokens) and _spells([_attention(tokens), _recurrent_of(point)], None, tokens)


@pytest.mark.parametrize("home", ["rows of its own", "its group's pages", "a lease that names no attention layers"])
def test_a_round_waits_for_one_part_of_the_chat_at_a_time(ssd, monkeypatch, home):
    """A lease that is too large for a snapshot does not say which layers hold its rows. Copied whole, ten gigabytes
    would stand between two rounds."""

    agents, copied, copy = ssd(), [], chat_save.in_host_memory
    states = agents.turns(2)
    if home == "its group's pages":
        states = list(_third_turn(agents, states)[1].values())
    entry = agents.held()[-1]
    if home == "a lease that names no attention layers":
        entry.attention_layers = ()
    monkeypatch.setattr(chat_save, "PART_NBYTES", 1)
    monkeypatch.setattr(chat_save, "in_host_memory", lambda tree: (copied.append(tree), copy(tree))[1])
    _waited(agents)
    _rounds(agents)
    layers = [[key for key in part if isinstance(key, int)] for part in copied if isinstance(part, dict)]
    assert max(map(len, layers)) == 1 and sum(map(len, layers)) >= len(entry.cache_ref) + 1  # and the draft's
    _comes_back_from_the_ssd(ssd, max(states, key=len))


def test_the_group_goes_on_writing_in_its_own_pages(ssd):
    """A reader of the pool that is still there at the next write would make that write copy the whole pool."""

    agents, _, trunk, _ = _third_turn(chat := ssd(), chat.turns(2))
    where, at, wrote = lambda: np.array(trunk.k_pages, copy=False).__array_interface__["data"][0], [], [0]

    def a_round():
        if (rows := trunk.offsets[0]) < len(OTHER) + 60:
            row = _attention([77])
            trunk.k_pages[trunk._slot_pages[0][rows // 256], :, rows % 256] = row.state[0][0, :, 0]
            mx.eval(trunk.k_pages)
            trunk.offsets[0], wrote[0] = rows + 1, wrote[0] + 1
        at.append(where())

    a_round()
    _waited(agents)
    _rounds(agents, a_round)
    assert len(set(at)) == 1 and wrote[0] > 4


def test_a_chat_that_comes_back_in_the_middle_goes_first_and_the_next_save_goes_on(ssd):
    agents = ssd()
    longest = agents.turns(2)[-1]
    _waited(agents)
    bank, tier = agents.bank, agents.bank.cold_tier
    _rounds(agents, until=lambda: bank._chat_save is not None and tier._block_spill_cache)
    save, entry = bank._chat_save, agents.held()[-1]
    got = agents.restore(longest + [9], mode="reference")
    assert got.restore_mode == "reference_lease" and got.entry is entry
    keys = got.cache[0].kv.keys
    mx.eval(keys)
    assert keys.shape[2] == len(longest)  # his own buffer, whole
    _rounds(agents, until=lambda: bank._chat_save is not save)
    assert save.stored is None and not entry.save_refused and not tier.stats()["entries"]
    tokens = longest + [9] * 30
    agents.put(tokens, lease=True, prompt_len=len(longest))
    _waited(agents)
    _rounds(agents)
    assert tier.stats()["spill_resumed_blobs"] > 0
    _comes_back_from_the_ssd(ssd, tokens)


def test_a_save_its_chat_breaks_off_holds_nothing_of_it_any_more(ssd):
    """Its error held the calls it went through, and they held the chat's states until Python's collector came by, 64 MB
    each on the 35B: on a 36 GB Mac chats that had long left memory took the place of the others (29 December 2026)."""

    agents = ssd()
    longest = agents.turns(2)[-1]
    _waited(agents)
    bank, tier = agents.bank, agents.bank.cold_tier
    gc.collect()
    gc.disable()
    try:
        _rounds(agents, until=lambda: bank._chat_save is not None and tier._block_spill_cache)
        save = weakref.ref(bank._chat_save)
        agents.restore(longest + [9], mode="reference")
        _rounds(agents, until=lambda: save() is None, limit_s=10.0)
    finally:
        gc.enable()


def test_nobody_is_written_between_two_quick_turns_or_while_his_request_runs(ssd):
    agents = ssd()
    agents.turns(2)
    look = lambda busy: (setattr(agents.bank, "_next_save_look", 0.0), agents.bank.save_between_rounds(lambda: busy))
    look(set())
    assert agents.bank._chat_save is None
    _waited(agents)
    look({"chat"})
    assert agents.bank._chat_save is None
    look({"agent"})
    assert agents.bank._chat_save is not None


def test_a_chat_the_user_deletes_on_its_way_is_not_written(ssd):
    agents = ssd()
    agents.turns(2)
    _waited(agents)
    bank = agents.bank
    _rounds(agents, until=lambda: bank._chat_save is not None and bank._chat_save.waits)
    save = bank._chat_save
    bank.clear(session_id="chat")
    assert save.join(5.0) and save.stored is None and not bank.cold_tier.stats()["entries"]


def test_a_chat_the_disk_has_no_room_for_is_tried_once(ssd, monkeypatch):
    agents = ssd()
    agents.turns(2)
    _waited(agents)
    monkeypatch.setattr(agents.bank.cold_tier, "_free_disk_bytes", lambda: 1 << 20)
    entry = agents.held()[-1]
    _rounds(agents, until=lambda: entry.save_refused)
    assert agents.bank._next_to_save(set()) is None


def test_a_prompt_that_had_to_leave_its_groups_pages_is_copied_by_the_models_thread_too(ssd, monkeypatch):
    """Its layers are ordinary caches by then. The writer copied their rows itself, piece by piece, beside the rounds."""

    agents = ssd()
    _, by_length, *pools = _third_turn(agents, agents.turns(2))
    running = agents.restore(max(by_length.values(), key=len) + [9], mode="reference")  # it has the answer's rows
    for pool in pools:
        pool._make_room(pool.free_pages + 1)  # and the group needs the pages of the prompt
    prompt = next(entry for entry in reversed(agents.held()) if not entry.live_ref_only)
    assert running.restore_mode == "reference_lease" and type(prompt.cache_snapshot.states[0]) is q4.QSACache
    asked, ask = set(), mx.eval
    monkeypatch.setattr(mx, "eval", lambda *a, **k: (asked.add(threading.current_thread()), ask(*a, **k))[1])
    _waited(agents)
    _rounds(agents, until=lambda: prompt.cold_encode_completed_at is not None)
    assert asked == {threading.main_thread()}
    _comes_back_from_the_ssd(ssd, by_length[prompt.prefix_len])


@pytest.mark.parametrize("the_disk", ["takes them", "is full at the third"])
def test_the_pieces_of_a_chat_are_written_side_by_side(ssd, monkeypatch, the_disk):
    """A long chat is thousands of small files. One after the other, a chat of 88,000 tokens needed twelve seconds, and a
    Mac that is critically short of memory waits for ten."""

    agents, under_way = ssd(), threading.Barrier(4)
    longest = agents.turns(2)[-1]
    tier, write, pieces = agents.bank.cold_tier, agents.bank.cold_tier._write_blob, []

    def beside_three_others(digest, raw):
        pieces.append(digest)
        if (number := len(pieces)) <= 4:
            under_way.wait(30)
        if the_disk != "takes them" and number == 3:
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(digest, raw)

    monkeypatch.setattr(tier, "_write_blob", beside_three_others)
    _waited(agents)
    entry = agents.held()[-1]
    if the_disk == "takes them":
        _rounds(agents)
        _comes_back_from_the_ssd(ssd, longest)
    else:
        _rounds(agents, until=lambda: entry.save_refused)
        assert not under_way.broken and not tier.stats()["entries"] and tier.stats()["write_failures"] == 1
        assert _spells((again := agents.restore(longest + [5])).cache, again.mtp_history_cache, longest)
    assert not tier._inflight_blob_hashes and not tier._inflight_entry_dirs


def test_a_chat_the_ssd_has_is_not_copied_for_it_once_more(ssd, monkeypatch):
    """Every commit leaves a job for the first idle moment. For a chat that memory holds as a copy, as all of a dense
    model's, that job copied gigabytes that were on the SSD already."""

    agents, jobs, copied, copy = ssd(), [], [], cold_tier.stage_payload
    agents.bank.cold_enqueue_dispatch = jobs.append
    agents.put(tokens := [1 + i % 700 for i in range(900)], lease=False)
    _waited(agents)
    _rounds(agents)
    monkeypatch.setattr(cold_tier, "stage_payload", lambda **whole: (copied.append(whole), copy(**whole))[1])
    left = [job for job in jobs if job.coalesce_key != "chat_save"]
    for job in left:
        job()
    assert left and not copied
    _comes_back_from_the_ssd(ssd, tokens)


def test_an_engine_that_falls_idle_finishes_the_save_by_itself(ssd):
    agents, scheduler = ssd(), ModelWorkScheduler()
    bank, on_its_thread = agents.bank, lambda work: scheduler.submit_foreground(work).result(30)
    try:
        longest = on_its_thread(lambda: (mx.set_default_device(mx.cpu), agents.turns(2))[1])[-1]
        bank.cold_enqueue_dispatch = lambda job: scheduler.submit_idle_persistence(
            job, coalesce_key=getattr(job, "coalesce_key", None)
        )
        _waited(agents)
        on_its_thread(lambda: bank.save_between_rounds(set))
        save = bank._chat_save
        assert bank.flush_cold_tier(timeout_s=20) and save.stored  # what a server that is stopped waits for
        on_its_thread(lambda: None)
        assert bank._chat_save is None and agents.held()[-1].cold_encode_completed_at is not None
        _comes_back_from_the_ssd(ssd, longest)
    finally:
        scheduler.shutdown()


def test_the_writer_gets_the_same_bytes_as_from_mlx():
    rows = mx.random.normal((1, 2, 700, 8))
    int8 = tuple((rows[0, :, :, :4] * 9).astype(mx.int8) if i % 2 == 0 else rows[0, :, :, 0] for i in range(4))
    tree = {
        "half": rows.astype(mx.bfloat16),
        "part": (rows[:, :, :600, 1:], [rows.swapaxes(1, 3), None]),
        "s-mode": (*int8, rows[0].astype(mx.float16), None),
        "few": [mx.array(3), mx.array([True, False]), mx.zeros((0, 4)), 7, "text"],
    }
    ours, plain = TreeCodec(block_size=256), TreeCodec(block_size=256)
    assert ours.encode(in_host_memory(tree)) == plain.encode(tree)
    assert ours.tensors == plain.tensors and len(ours.tensors) > 20
