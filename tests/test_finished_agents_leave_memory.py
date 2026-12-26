"""Five agents did their work and the main chat went on: 1 to 4 GB each stayed in memory for the rest of the evening.

Once the SSD has them they go, and only then. The real scheduler, guard, bank and store on disk of the evening of 25
December (``test_a_main_chat_waits_for_its_agents``); only the model is a stand-in.
"""

from __future__ import annotations

import asyncio
import inspect
import re

import mlx.core as mx
import pytest

import mtplx.server.openai as srv
import mtplx.session_bank as bank_file
from tests.test_a_main_chat_waits_for_its_agents import AGENTS, IDENTITY, MAIN, Evening, _ToyKV

WORK = {session: list(range(10_000 * number, 10_000 * number + 96)) for number, session in enumerate(AGENTS, start=1)}
DONE_S = bank_file.FINISHED_AGENT_S + 5


@pytest.fixture
def evening(tmp_path):
    one = Evening(tmp_path)
    one.state.dashboard.in_flight.session_ids = lambda: {"somebody else"}
    for session, tokens in WORK.items():
        one.on_the_models_thread(one.commit, session, tokens)
    one.on_the_models_thread(one.commit, "main", MAIN)
    for session in AGENTS:
        silent(one, session, DONE_S)
    silent(one, "main", bank_file.REST_S + 1)
    yield one
    one.agents_write = False
    one.scheduler.shutdown()
    one.tier.close()


def silent(evening, session, seconds):
    """``session`` spoke last so many seconds ago."""

    bank = evening.bank
    bank._session_last_active[session] = bank_file.time.monotonic() - seconds
    for entry in bank._entries.values():
        if entry.session_id == session:
            entry.last_access_s = bank_file.time.time() - seconds


def let_go(evening):
    return evening.on_the_models_thread(evening.bank.let_finished_agents_go)


def in_memory(evening):
    return {entry.session_id for entry in evening.bank._entries.values()}


def saved(evening, sessions=(*AGENTS, "main")):
    entries = [entry for entry in evening.bank._entries.values() if entry.session_id in sessions]
    evening.wait(lambda: all(evening.bank.entry_is_durable(entry) for entry in entries))
    assert all(evening.bank.entry_is_durable(entry) for entry in entries)


def test_they_go_when_the_ssd_has_them_and_come_back_whole(evening):
    evening.scheduler.submit_foreground(evening.write)  # the main chat's answer
    saved(evening)
    before = evening.bank.total_nbytes
    assert let_go(evening) == len(AGENTS)
    assert in_memory(evening) == {"main"} and evening.bank.total_nbytes < before
    assert let_go(evening) == 0
    for session, tokens in WORK.items():
        got = evening.on_the_models_thread(
            evening.bank.restore,
            evening.runtime,
            [*tokens, 7, 8, 9],
            mode="reference",
            session_id=session,
            require_mtp_history=False,
            **IDENTITY,
        )
        assert got is not None and got.entry.prefix_len == len(tokens) and got.cache_source == "ssd"
        keys, values = got.cache[0].state
        want = _ToyKV(len(tokens), seed=tokens[0], one_copy=True).state
        same = evening.on_the_models_thread(
            lambda k=keys, v=values, w=want: bool(mx.array_equal(k, w[0]) and mx.array_equal(v, w[1]))
        )
        assert same


def test_an_agent_that_the_ssd_does_not_have_stays(evening, monkeypatch):
    unsaved = AGENTS[2]
    saved_by_tier = evening.bank.entry_is_durable
    monkeypatch.setattr(evening.bank, "entry_is_durable", lambda e: e.session_id != unsaved and saved_by_tier(e))
    evening.scheduler.submit_foreground(evening.write)
    saved(evening, {*AGENTS} - {unsaved})
    let_go(evening)
    assert in_memory(evening) == {"main", unsaved}


def test_without_an_ssd_cache_nobody_goes(evening):
    evening.bank.cold_tier = None
    assert let_go(evening) == 0
    assert in_memory(evening) == {"main", *AGENTS}


@pytest.mark.parametrize("still", ["the main chat waits for them", "it spoke a minute ago", "it writes", "it is read"])
def test_an_agent_that_may_go_on_stays(evening, still):
    evening.scheduler.submit_foreground(evening.write)
    saved(evening)
    one, rest = AGENTS[0], {*AGENTS[1:]}
    if still == "the main chat waits for them":
        silent(evening, "main", DONE_S + 60)
        rest = set()
    elif still == "it spoke a minute ago":
        silent(evening, one, 60)
    elif still == "it writes":
        evening.bank.touch_sessions({one})  # the guard does this at every look, for each chat a request runs for
    else:
        evening.bank._donor_holds[tuple(WORK[one])] = 1
    let_go(evening)
    assert in_memory(evening) == {"main", *AGENTS} - rest


def test_what_every_new_agent_begins_with_stays_in_memory(evening):
    evening.scheduler.submit_foreground(evening.write)
    saved(evening)
    begins = tuple(range(500, 532))
    for entry in evening.bank._entries.values():
        if entry.session_id != "main":  # the same first 32 tokens in every agent's chat
            entry.pinned_boundary_positions = (len(begins),)
            entry._pinned_prefix_digests = {len(begins): bank_file.token_prefix_hash(begins)}
    assert let_go(evening) == len(AGENTS) - 1
    assert len(in_memory(evening)) == 2


def test_no_walk_through_the_store_ends_because_a_chat_leaves():
    """The memory guard, "Clear" and the app's delete do not wait for the model's thread. Python ends a walk through a
    dict that changes, and the save or the restore that walked there was lost without a word."""

    walks = re.findall(r"^.*\bfor .* in .*self\._entries\b.*$", inspect.getsource(bank_file), re.MULTILINE)
    assert len(walks) > 40
    assert [walk for walk in walks if "list(self._entries" not in walk] == []


@pytest.mark.parametrize("somebody_writes", [True, False])
def test_the_guard_lets_them_go(evening, monkeypatch, somebody_writes):
    """Its loop looks every ten seconds. Their memory is for whoever writes; when nobody does, the Mac gets it back."""

    evening.scheduler.submit_foreground(evening.write)
    saved(evening)
    evening.bank.dynamic_ceiling_fn = lambda: 1 << 30
    evening.state.dashboard.in_flight.session_ids = lambda: {"main"}
    evening.state.memory_plan = srv.SimpleNamespace(usable_bytes=1)
    cleared = []
    monkeypatch.setattr(srv, "_memory_pressure_level", lambda: 1)
    monkeypatch.setattr(srv, "_v3_live_decoding_count", lambda _: int(somebody_writes))
    monkeypatch.setattr(srv, "_mlx_allocator_public_stats", lambda: {"cache_memory_bytes": 4 << 30})
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(True))

    async def look():
        loop = asyncio.ensure_future(srv._memory_pressure_loop(evening.state, interval_s=0.01))
        end = bank_file.time.monotonic() + 30
        while in_memory(evening) != {"main"} and bank_file.time.monotonic() < end:
            await asyncio.sleep(0.002)
        loop.cancel()
        await asyncio.wait([loop])

    asyncio.run(look())
    evening.on_the_models_thread(lambda: None)  # the trim comes right after they went, in the same job
    assert in_memory(evening) == {"main"} and bool(cleared) is not somebody_writes
