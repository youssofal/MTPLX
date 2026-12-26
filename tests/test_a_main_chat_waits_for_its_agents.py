"""The evening of 25 December 2026 in small: a main chat waits for its agents, and comes back.

Its 88,576 tokens were last used at 21:55:20. Five agents wrote without a pause, at 21:56:26 the Mac began to swap, and
the memory guard dropped every chat that was not running. Nothing of the main chat was on the SSD: when it came back,
91,375 tokens were read again, for 31 seconds. The real scheduler, the group's hooks, the guard, the bank and the store
on disk. Only the model is a stand-in.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import mlx.core as mx
import pytest

import mtplx.server.openai as srv
import mtplx.system_memory as sm
from mtplx.cache_bank import cold_tier
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.session_bank import SessionBank
from tests import test_memguard_admission as guard
from tests.test_v32_n6_bank_leak_pins_ssd import _ToyKV, _ToyRuntime

MAIN = list(range(1000, 1512))
AGENTS = [f"main:agent:{number}" for number in range(5)]
IDENTITY = {"hidden_variant": "post_norm", "mtp_history_policy": "cycle"}


class Evening:
    def __init__(self, tmp_path):
        self.scheduler, self.runtime, self.rounds = ModelWorkScheduler(), _ToyRuntime(recurrent=False), 0
        self.tier = cold_tier.SessionBankColdTier(base_dir=tmp_path / "ssd", mode="on", min_prefix_tokens=8, block_size=64)
        self.bank = SessionBank(max_entries=32, max_bytes=1 << 30, per_session_max_bytes=1 << 30, cold_tier=self.tier)
        self.bank.cold_enqueue_dispatch = lambda job: self.scheduler.submit_idle_persistence(
            job, coalesce_key=getattr(job, "coalesce_key", None), pinned_bytes=getattr(job, "pinned_bytes", 0)
        )
        srv._wire_cold_tier_to_scheduler(self.tier, self.scheduler)
        self.state = SimpleNamespace(
            sessions=SimpleNamespace(bank=self.bank),
            dashboard=SimpleNamespace(
                in_flight=SimpleNamespace(session_ids=lambda: set(AGENTS)), last_memory_pressure_level=0
            ),
            runtime=SimpleNamespace(v3_decode_microbatch=self._round),
            model_scheduler=self.scheduler,
        )
        self.hooks, self.agents_write = srv._ServerV3SchedulerHooks(self.state), True
        self.on_the_models_thread(mx.set_default_device, mx.cpu)

    def on_the_models_thread(self, work, *args, **kwargs):
        return self.scheduler.submit_foreground(work, *args, **kwargs).result(10)

    def _round(self, _batch, *, contexts):
        self.rounds += 1
        time.sleep(0.001)
        return []

    def write(self):
        """One round of the agents' group, with the next one waiting before it ends."""
        if self.agents_write:
            self.scheduler.submit_foreground(self.write)
            self.hooks.decode_microbatch(SimpleNamespace(slots=()), contexts=())

    def commit(self, session, tokens):
        return self.bank.put(
            runtime=self.runtime,
            token_ids=tokens,
            cache=[_ToyKV(len(tokens), seed=tokens[0], one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id=session,
            **IDENTITY,
        )

    def wait(self, until, limit_s):
        end = time.monotonic() + limit_s
        while not until() and time.monotonic() < end:
            time.sleep(0.005)

    def the_main_chat_returns(self):
        return self.on_the_models_thread(
            self.bank.restore,
            self.runtime,
            [*MAIN, 7, 8, 9],
            mode="reference",
            session_id="main",
            require_mtp_history=False,
            **IDENTITY,
        )


@pytest.fixture
def evening(tmp_path):
    one = Evening(tmp_path)
    yield one
    one.agents_write = False
    one.scheduler.shutdown()
    one.tier.close()


def _the_mac_is_short(evening, monkeypatch, **more):
    calm = guard.TestPerChunkSupplyCheck._reading(None, available_gib=20, free_gib=8, compressor_gib=10, at_s=0.0)
    monkeypatch.setattr(sm, "_reader", lambda: calm)
    guard._run_loop(evening.state, monkeypatch, seconds=0.1, macos_level=4, **more)


@pytest.mark.parametrize("waited_s", [66, 0])
def test_the_main_chat_comes_back_with_every_token(evening, monkeypatch, waited_s):
    main = evening.on_the_models_thread(evening.commit, "main", MAIN)
    for number, session in enumerate(AGENTS, start=1):
        evening.on_the_models_thread(evening.commit, session, list(range(10_000 * number, 10_000 * number + 64)))
    main.last_access_s -= waited_s
    evening.scheduler.submit_foreground(evening.write)
    if waited_s:
        evening.wait(lambda: evening.bank.entry_is_durable(main), 3)
    # The Mac swaps, once: everything that is not running has to go.
    _the_mac_is_short(evening, monkeypatch)
    evening.wait(lambda: main.token_ids not in evening.bank._entries, 3)
    assert {entry.session_id for entry in evening.bank._entries.values()} == set(AGENTS)
    rounds = evening.rounds
    got = evening.the_main_chat_returns()
    assert got is not None and got.entry.prefix_len == len(MAIN) and got.cache_source == "ssd"
    keys, values = got.cache[0].state
    want = _ToyKV(len(MAIN), seed=MAIN[0], one_copy=True).state
    assert evening.on_the_models_thread(lambda: bool(mx.array_equal(keys, want[0]) and mx.array_equal(values, want[1])))
    evening.wait(lambda: evening.rounds > rounds, 3)
    assert evening.rounds > rounds > 20  # and the agents never stopped


@pytest.mark.parametrize("readings", ["one", "several"])
def test_a_mac_that_stays_short_does_not_wait_for_the_ssd(evening, monkeypatch, readings):
    main, done = evening.on_the_models_thread(evening.commit, "main", MAIN), threading.Event()
    evening.scheduler.submit_foreground(done.wait, 10)  # a long read: nobody can hand the writer its rows
    try:
        _the_mac_is_short(evening, monkeypatch, interval_s=3600 if readings == "one" else 0.01)
        assert (main.token_ids in evening.bank._entries) is (readings == "one")
        events = [event["action"] for event in evening.state.dashboard.memory_guard_events]
        assert events == ["pressure_trim"] + ["pressure_unsaved_dropped"] * (readings == "several")
    finally:
        done.set()


@pytest.mark.parametrize("the_disk_is", ["slow", "stuck"])
def test_a_chat_has_ten_seconds_for_the_ssd_however_often_the_guard_looks(evening, monkeypatch, the_disk_is):
    """The guard looks every two seconds while the Mac itself is short, and his chat of 3 GB needs about five. Until the
    chat has gone, the trim is not over: no request that runs is stopped for want of what it holds."""

    write, moves, happened, looks = cold_tier.write_file, threading.Event(), [], []
    pause = 0.04 if the_disk_is == "slow" else 5
    monkeypatch.setattr(cold_tier, "write_file", lambda *a, **k: (moves.wait(pause), write(*a, **k))[1])
    monkeypatch.setattr(srv, "_record_guard_event", lambda _, event: happened.append((time.monotonic(), event["action"])))
    short = guard.TestPerChunkSupplyCheck._reading(None, available_gib=2, free_gib=1, compressor_gib=10, at_s=0.0)
    monkeypatch.setattr(sm, "_reader", lambda: (looks.append(time.monotonic()), short)[1])
    monkeypatch.setattr(srv, "_SYSTEM_SHORT_INTERVAL_S", 0.01)
    monkeypatch.setattr(srv, "_engine_busy_signal", lambda _: True)
    main = evening.on_the_models_thread(evening.commit, "main", MAIN)
    evening.scheduler.submit_foreground(evening.write)
    guard._run_loop(evening.state, monkeypatch, seconds=1.0, interval_s=0.6)
    moves.set()
    assert main.token_ids not in evening.bank._entries
    got = evening.the_main_chat_returns()
    if the_disk_is == "slow":
        assert [action for _, action in happened] == ["pressure_trim", "pressure_abort_armed"]
        assert got is not None and got.entry.prefix_len == len(MAIN)
    else:
        assert [action for _, action in happened] == ["pressure_trim", "pressure_unsaved_dropped", "pressure_abort_armed"]
        trimmed, dropped = happened[0][0], happened[1][0]
        assert dropped - trimmed >= 0.6 and sum(trimmed < look < dropped for look in looks) > 10 and got is None


@pytest.mark.parametrize("the_disk_is", ["slow", "stuck"])
def test_stop_waits_for_the_chat_that_is_on_its_way(evening, monkeypatch, capsys, the_disk_is):
    """The idle writer has nothing to do for it, so Stop used to see nothing to wait for. At its time limit Stop used to
    count a chat that was still being written as one the SSD has."""

    bank, submit, moves = evening.bank, evening.bank.cold_enqueue_dispatch, threading.Event()
    bank.cold_enqueue_dispatch = lambda job: submit(job) if job.coalesce_key == "chat_save" else None
    write, pause = cold_tier.write_file, 0.02 if the_disk_is == "slow" else 5
    monkeypatch.setattr(cold_tier, "write_file", lambda *a, **k: (moves.wait(pause), write(*a, **k))[1])
    main = evening.on_the_models_thread(evening.commit, "main", MAIN)
    main.last_access_s -= 66
    evening.scheduler.submit_foreground(evening.write)
    evening.wait(lambda: bank._chat_save is not None, 3)
    evening.agents_write = False
    assert not bank.entry_is_durable(main)
    evening.state.session_bank_cold_tier, evening.state.sessions.flush_cold_tier = evening.tier, bank.flush_cold_tier
    monkeypatch.setenv("MTPLX_SHUTDOWN_SSD_FLUSH_S", "10" if the_disk_is == "slow" else "0.2")
    outcome = srv._shutdown_flush_cold_writes(evening.state)
    written = bank.entry_is_durable(main)
    moves.set()
    assert outcome["pending_before"] and written is (the_disk_is == "slow")
    assert bool(outcome["remained"]) is ("remained" in capsys.readouterr().out) is not written
