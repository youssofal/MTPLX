"""A chat that comes back while its eviction write still waits (#795).

Two agents that do not fit in RAM together take turns. Each turn pushes the
other chat out, and its SSD write waits for a gap between the engine's steps.
Until that write lands the SSD does not have the chat, yet the queued write
holds all of it in memory: the returning turn must continue on that memory,
without a copy, instead of reading the conversation again.
"""

from __future__ import annotations

import gc
import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.session_bank import SessionBank
from tests.test_v32_n6_bank_leak_pins_ssd import _ToyKV, _ToyRuntime

CHAT_A = list(range(100, 132))
CHAT_B = list(range(200, 232))
IDENTITY = {"hidden_variant": "post_norm", "mtp_history_policy": "cycle"}


class Desk:
    """A bank with room for one toy chat, and a write queue that only runs
    when the test says so."""

    def __init__(self, tmp_path: Path) -> None:
        self.runtime = _ToyRuntime(recurrent=False)
        self.cold = SessionBankColdTier(
            base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=8, block_size=8
        )
        self.bank = SessionBank(
            max_entries=8, max_bytes=3500, per_session_max_bytes=1500, cold_tier=self.cold
        )
        self.queue: list[Any] = []
        self.bank.cold_enqueue_dispatch = self.queue.append
        self.snapshots: list[weakref.ref] = []
        snapshot = self.bank._snapshot_live_ref_for_spill

        def spy(*args: Any, **kwargs: Any) -> Any:
            taken = snapshot(*args, **kwargs)
            if taken is not None:
                self.snapshots.append(weakref.ref(taken[0]))
            return taken

        self.bank._snapshot_live_ref_for_spill = spy  # type: ignore[method-assign]

    def commit(self, session: str, tokens: list[int], cache: list[Any]) -> None:
        entry = self.bank.put(
            runtime=self.runtime,
            token_ids=tokens,
            cache=cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id=session,
            **IDENTITY,
        )
        assert entry is not None and entry.live_ref_only

    def plan(self, prompt: list[int], **more: Any) -> dict[str, Any]:
        return self.bank.restore_plan(
            prompt,
            model_path=str(self.runtime.model_path),
            mtp_enabled=True,
            require_mtp_history=False,
            **IDENTITY,
            **{"returning": True, **more},
        )

    def resume(self, session: str, prompt: list[int]) -> Any:
        return self.bank.restore(
            self.runtime,
            prompt,
            mode="reference",
            session_id=session,
            require_mtp_history=False,
            **IDENTITY,
        )

    def resident(self) -> set[str]:
        return {str(entry.session_id) for entry in self.bank._entries.values()}

    def on_disk(self, tokens: list[int]) -> bool:
        return any(
            tuple(stream) == tuple(tokens)
            for session in ("a", "b")
            for stream in self.cold.session_streams(
                session, model_path=str(self.runtime.model_path), prompt=tokens, limit=4
            )
        )


@pytest.fixture
def desk(tmp_path: Path):
    desk = Desk(tmp_path)
    yield desk
    desk.cold.close()


def test_the_returning_chat_continues_on_the_memory_its_write_still_holds(desk: Desk) -> None:
    kv_a = _ToyKV(len(CHAT_A), seed=1, one_copy=True)
    desk.commit("a", CHAT_A, [kv_a])
    desk.commit("b", CHAT_B, [_ToyKV(len(CHAT_B), seed=2, one_copy=True)])
    assert desk.resident() == {"b"}
    assert not desk.on_disk(CHAT_A)
    writes_of_a = [job for job in desk.queue if job.coalesce_key == "ssd_cold:a"]

    prompt = CHAT_A + [999]
    plan = desk.plan(prompt)
    assert (plan["reuse_tokens"], plan["mode"]) == (len(CHAT_A), "exact")
    # B made room for it, by the same rule that pushed A out, and B can come
    # back the same way.
    assert desk.resident() == {"a"}
    assert desk.plan(CHAT_B + [999])["reuse_tokens"] == len(CHAT_B)
    assert desk.resident() == {"b"}
    assert desk.plan(prompt)["reuse_tokens"] == len(CHAT_A)

    restored = desk.resume("a", prompt)
    assert restored.cache_source != "ssd"
    # The very same cache, with nothing else holding its buffers: the next
    # write goes in place.
    assert restored.cache[0] is kv_a
    assert kv_a.offset == len(CHAT_A)
    assert desk.snapshots[0]() is None
    # The first write is void: running it now touches nothing.
    assert [job() for job in writes_of_a] == [False, False]
    assert not desk.on_disk(CHAT_A)


def test_a_chat_put_back_still_reaches_the_disk_when_it_is_pushed_out_again(desk: Desk) -> None:
    desk.commit("a", CHAT_A, [_ToyKV(len(CHAT_A), seed=1, one_copy=True)])
    desk.commit("b", CHAT_B, [_ToyKV(len(CHAT_B), seed=2, one_copy=True)])
    desk.plan(CHAT_A + [999])
    desk.plan(CHAT_B + [999])
    assert desk.resident() == {"b"}
    for job in list(desk.queue):
        job()
    assert desk.on_disk(CHAT_A)
    restored = desk.resume("a", CHAT_A + [999])
    assert restored.cache_source == "ssd"
    assert restored.entry.prefix_len == len(CHAT_A)


def test_asking_what_a_waiting_turn_needs_moves_nothing(desk: Desk) -> None:
    """The memory check asks this for every waiting turn, round after round."""
    desk.commit("a", CHAT_A, [_ToyKV(len(CHAT_A), seed=1, one_copy=True)])
    desk.commit("b", CHAT_B, [_ToyKV(len(CHAT_B), seed=2, one_copy=True)])
    queued = list(desk.queue)
    assert desk.plan(CHAT_A + [999], returning=False)["source"] is None
    assert desk.bank.restore_source_keys(CHAT_A + [999]) == set()
    assert desk.resident() == {"b"} and desk.queue == queued


def test_the_scheduler_asks_as_a_returning_turn(desk: Desk) -> None:
    desk.commit("a", CHAT_A, [_ToyKV(len(CHAT_A), seed=1, one_copy=True)])
    desk.commit("b", CHAT_B, [_ToyKV(len(CHAT_B), seed=2, one_copy=True)])
    plan = desk.bank.plan_restore(CHAT_A + [999], runtime=desk.runtime, require_mtp_history=False, **IDENTITY)
    assert (plan["source"], plan["ram_reuse_tokens"]) == ("ram", len(CHAT_A))
    assert desk.resident() == {"a"}


def test_another_conversation_leaves_it_where_it_is(desk: Desk) -> None:
    desk.commit("a", CHAT_A, [_ToyKV(len(CHAT_A), seed=1, one_copy=True)])
    desk.commit("b", CHAT_B, [_ToyKV(len(CHAT_B), seed=2, one_copy=True)])
    assert desk.plan(list(range(300, 333)))["source"] is None
    assert desk.plan(CHAT_B + [7])["reuse_tokens"] == len(CHAT_B)
    assert desk.resident() == {"b"}


@pytest.mark.parametrize("ending", ["written", "cancelled"])
def test_nothing_of_the_chat_stays_in_memory_once_its_write_is_over(desk: Desk, ending: str) -> None:
    kv_a = _ToyKV(len(CHAT_A), seed=1, one_copy=True)
    gone = weakref.ref(kv_a)
    desk.commit("a", CHAT_A, [kv_a])
    del kv_a
    gc.collect()
    gc.disable()
    try:
        desk.commit("b", CHAT_B, [_ToyKV(len(CHAT_B), seed=2, one_copy=True)])
        if ending == "written":
            assert [job() for job in desk.queue if job.coalesce_key == "ssd_cold:a"] == [False, True]
        else:
            desk.bank.cold_enqueue_cancel = lambda key: len(
                [desk.queue.remove(job) for job in list(desk.queue) if job.coalesce_key == key]
            )
            desk.bank.cancel_queued_persistence()
        assert gone() is None
        assert desk.bank._evicted_leases() == {}
    finally:
        gc.enable()
