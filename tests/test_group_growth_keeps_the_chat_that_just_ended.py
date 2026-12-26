"""Room for a group turn never costs the chat that spoke a second ago.

Several agents share the Mac. One of them ends its answer and asks again a
second later; its new state is in RAM and not on the SSD yet. When a turn that
is writing needs more room at that moment, the state it was restored from is
used up, so that one goes, not the other chat's.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

import mtplx.server.openai as srv
from mtplx.batching.state import RequestPhase
from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.session_bank import SessionBank
from tests.test_v32_n6_bank_leak_pins_ssd import _ToyKV, _ToyRuntime

GROWTH = 1_000


def _slot(session: str, slot_id: int) -> SimpleNamespace:
    return SimpleNamespace(
        slot_id=slot_id, request_id=f"r-{session}", prompt_ids=(slot_id,), prompt_len=1,
        prompt_tokens_done=1, phase=RequestPhase.DECODING,
        metadata={"session_id": session, "generation_kwargs": {}},
    )


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=8, block_size=8)
    bank = SessionBank(max_entries=8, max_bytes=1_000_000, per_session_max_bytes=500_000, cold_tier=cold)
    writes: list[Any] = []
    bank.cold_enqueue_dispatch = writes.append
    runtime = _ToyRuntime(recurrent=False)

    def save(session: str, first: int, at: float) -> Any:
        tokens = list(range(first, first + 32))
        entry = bank.put(
            runtime=runtime, token_ids=tokens, cache=[_ToyKV(32, seed=first, one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16), hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm", mtp_history_policy="cycle", keep_live_ref=True, session_id=session,
        )
        entry.last_access_s = at
        return entry

    def driver(*running: str) -> Any:
        slots = {i: _slot(session, i) for i, session in enumerate(running, 1)}
        drv = object.__new__(srv._Qwen4BatchedExecutionDriver)
        drv.state = SimpleNamespace(
            runtime=None, args=SimpleNamespace(), allow_swap=False, session_bank=bank,
            metal_memory_caps={"memory_limit_bytes": 1}, sessions=SimpleNamespace(_sessions={}),
            v3_scheduler=SimpleNamespace(scheduler=SimpleNamespace(
                _waiting=[], _prefix_waiting=[], _prefill=[], _decode_ready=[], _postcommit=[], _draining=None,
                _active=slots,
            )),
        )
        drv.lm, drv.model = SimpleNamespace(mtp=None), SimpleNamespace()
        drv._active_cache = drv._active_mtp_cache = None
        for name in ("_slot_single_caches", "_slot_single_mtp_caches", "_pending_retries",
                     "_queued_final_checkpoints", "_active_donor_holds", "_live_slots"):
            setattr(drv, name, {})
        monkeypatch.setattr(srv, "_in_flight_session_ids", lambda _state: set(running))
        return drv, slots

    def short_by(drv: Any, missing: int) -> None:
        """The Mac holds the bank and nothing else, ``missing`` bytes over the line."""
        line = int(bank.total_nbytes) + GROWTH - missing
        drv.state.metal_memory_caps["memory_limit_bytes"] = int(line / srv._PREFILL_ADMISSION_PRESSURE_FRACTION) + 1

    monkeypatch.setattr(srv, "_mlx_memory_stats_live", lambda: {
        "ok": True, "active_memory_bytes": int(bank.total_nbytes), "cache_memory_bytes": 0})
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda: 0)
    monkeypatch.setattr(srv, "_read_system_memory", lambda: None)
    monkeypatch.setattr(srv, "_release_allocator_pool", lambda: None)
    yield SimpleNamespace(bank=bank, save=save, driver=driver, short_by=short_by,
                          resident=lambda: {entry.session_id for entry in bank._entries.values()})
    cold.close()


def test_the_used_up_state_of_a_running_turn_goes_first(desk: Any) -> None:
    desk.save("writing", 100, at=1_000.0)
    desk.save("just ended", 200, at=1_060.0)
    drv, slots = desk.driver("writing")
    desk.short_by(drv, 500)
    assert drv.growth_fits(GROWTH, slots[1]) is True
    assert desk.resident() == {"just ended"}


def test_an_old_idle_chat_still_goes_before_a_recent_state(desk: Any) -> None:
    desk.save("left an hour ago", 100, at=1_000.0)
    desk.save("writing", 200, at=4_600.0)
    desk.save("just ended", 300, at=4_660.0)
    drv, slots = desk.driver("writing")
    desk.short_by(drv, 500)
    assert drv.growth_fits(GROWTH, slots[1]) is True
    assert desk.resident() == {"writing", "just ended"}


def test_every_state_can_still_go_when_the_turn_would_die_without_the_room(desk: Any) -> None:
    desk.save("writing", 100, at=1_000.0)
    held = int(desk.bank.total_nbytes)
    desk.save("just ended", 200, at=1_060.0)
    drv, slots = desk.driver("writing")
    desk.short_by(drv, held + 500)
    assert drv.growth_fits(GROWTH, slots[1]) is True
    assert desk.resident() == set()


def test_nothing_goes_when_everything_would_not_be_enough(desk: Any) -> None:
    desk.save("writing", 100, at=1_000.0)
    desk.save("just ended", 200, at=1_060.0)
    drv, slots = desk.driver("writing")
    desk.short_by(drv, int(desk.bank.total_nbytes) + 500)
    assert drv.growth_fits(GROWTH, slots[1]) is False
    assert desk.resident() == {"writing", "just ended"}


def test_a_chat_that_waits_for_its_helpers_is_on_the_ssd_before_it_goes(desk: Any) -> None:
    """A long chat sends out its helpers a second after its own answer, before it was saved. They need its
    room. Dropped, all of it is read again when they are done: 251,961 tokens on Flash-Next."""

    chat = desk.save("waits for its helpers", 100, at=1_000.0)
    drv, slots = desk.driver("helper")
    desk.short_by(drv, 500)
    assert drv.growth_fits(GROWTH, slots[1]) is True
    assert desk.resident() == set()
    assert desk.bank.entry_is_durable(chat)


def test_a_newcomer_waits_while_the_chat_is_saved_between_the_rounds(desk: Any) -> None:
    """Writing 8 GB in one go would hold up every answer for nine seconds. A newcomer can wait for its turn."""

    chat = desk.save("waits for its helpers", 100, at=1_000.0)
    also_idle = desk.save("needs no longer go", 300, at=1_010.0)
    drv, _slots = desk.driver("first helper")
    desk.short_by(drv, 500)
    newcomer = _slot("second helper", 0)
    assert drv.growth_fits(GROWTH, newcomer) is False
    assert drv.growth_fits(GROWTH, newcomer) is False
    assert chat.leaves and not also_idle.leaves
    assert desk.resident() == {"waits for its helpers", "needs no longer go"}
    end = time.monotonic() + 60
    while "waits for its helpers" in desk.resident():
        assert time.monotonic() < end, desk.bank.eviction_log
        desk.bank.save_between_rounds(set)
        time.sleep(0.0005)
    assert desk.bank.entry_is_durable(chat)
    assert drv.growth_fits(GROWTH, newcomer) is True
    assert desk.resident() == {"needs no longer go"}


def test_an_answer_that_has_to_grow_is_not_held_up_by_the_save_under_way(desk: Any) -> None:
    """The save's writer waits for this very thread to hand it the chat's next rows."""

    chat = desk.save("waits for its helpers", 100, at=1_000.0)
    drv, slots = desk.driver("first helper")
    desk.short_by(drv, 500)
    assert drv.growth_fits(GROWTH, _slot("second helper", 0)) is False
    desk.bank.save_between_rounds(set)
    save, end = desk.bank._chat_save, time.monotonic() + 60
    while not save.waits:
        assert time.monotonic() < end
        time.sleep(0.0005)
    assert drv.growth_fits(GROWTH, slots[1]) is True
    assert desk.resident() == set() and desk.bank.entry_is_durable(chat)
    desk.bank.save_between_rounds(set)  # the next round tells the writer that the chat is gone
    assert save.join(60) and save.error is None


def test_the_used_up_state_of_a_running_turn_is_not_written(desk: Any) -> None:
    used_up = desk.save("writing", 100, at=1_000.0)
    desk.save("just ended", 200, at=1_060.0)
    drv, slots = desk.driver("writing")
    desk.short_by(drv, 500)
    assert drv.growth_fits(GROWTH, slots[1]) is True
    assert desk.resident() == {"just ended"}
    assert not desk.bank.entry_is_durable(used_up)


def test_a_mac_that_is_out_of_memory_does_not_wait_for_the_write(desk: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    chat = desk.save("waits for its helpers", 100, at=1_000.0)
    drv, slots = desk.driver("helper")
    desk.short_by(drv, 500)
    monkeypatch.setattr(srv, "_should_write_out_before_release", lambda **_: False)
    assert drv.growth_fits(GROWTH, slots[1]) is True
    assert desk.resident() == set() and not desk.bank.entry_is_durable(chat)
