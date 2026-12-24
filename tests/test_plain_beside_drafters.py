# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Streams that write plainly and streams that draft, in one group.

Every round is compiled, nobody's rows are disturbed, and a stream that takes a plain round keeps its draft history.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.models import qwen4_exp
from mtplx.models.qwen4_exp import extract_qwen4_slot_cache
from mtplx.sampling import SamplerConfig
from tests.test_v321_w2a3_native_ar_64lane import (
    _build_live_cpu_driver_with_runner,
    _prefill_mini_slot,
)

GREEDY = SamplerConfig(temperature=0.0)
PLAIN = 50


@pytest.fixture(autouse=True)
def _cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


class _Group:
    """A driver, its streams, and a count of the model passes that Python ran itself."""

    def __init__(self, seed: int = 511) -> None:
        self.driver, self.lm, self.runner, _ = _build_live_cpu_driver_with_runner(seed=seed)
        self.streams: dict[int, tuple] = {}
        self.said: dict[int, list[int]] = {}
        self.python_passes = 0
        lm = self.lm

        class _Counted:
            def __call__(_, *args, **kwargs):
                self.python_passes += 1
                return lm(*args, **kwargs)

            def __getattr__(_, name):
                return getattr(lm, name)

        self.driver.model = _Counted()
        self.carried: list[bool] = []
        native = self.runner.native

        class _Native:
            def __getattr__(_, name):
                return getattr(native, name)

            def batch_mtp_prepare(_, states, slots, depth, target, draft, carried, **kwargs):
                if depth:
                    self.carried.append(carried is not None)
                return native.batch_mtp_prepare(states, slots, depth, target, draft, carried, **kwargs)

        self.runner.native = _Native()

    def join(self, sid: int, *, plain: bool = False, sampler=GREEDY, prompt_len: int = 9) -> None:
        self.streams[sid] = _prefill_mini_slot(
            self.driver, self.lm, sid, prompt_len=prompt_len, sampler=sampler,
            verify_width=1 if plain else 4, max_tokens=64, with_mtp=not plain,
        )
        self.said[sid] = []

    def leave(self, sid: int) -> None:
        self.driver.release_slot(sid)
        del self.streams[sid]

    def rounds(self, n: int) -> None:
        for _ in range(n):
            ids = tuple(self.streams)
            states = tuple(self.streams[i][0] for i in ids)
            slots = tuple(self.streams[i][1] for i in ids)
            done = self.driver.batched_decode_fn(states, SimpleNamespace(slots=slots), ())
            assert [r.slot_id for r in done] == list(ids)
            for slot, result in zip(slots, done):
                slot.tokens_generated += result.generated_tokens
                slot.decode_rounds_run += 1
                self.said[slot.slot_id].extend(result.emitted_token_ids)

    def receipt(self, sid: int) -> dict:
        return self.streams[sid][1].metadata.get("qwen4_mtp_receipt", {})


def _alone(sid: int, rounds: int, **join) -> list[int]:
    group = _Group()
    group.join(sid, **join)
    group.rounds(rounds)
    return group.said[sid]


@pytest.mark.parametrize("drafting", [1, 3, 7])
def test_a_plain_stream_beside_drafting_ones_never_runs_in_python(drafting: int) -> None:
    group = _Group()
    for sid in range(1, drafting + 1):
        group.join(sid)
    group.join(PLAIN, plain=True)
    group.rounds(4)

    assert group.python_passes == 0
    assert group.receipt(PLAIN)["ar_rounds"] == 4
    assert group.driver.mtp_batched_steps == 4
    assert group.said[PLAIN] == _alone(PLAIN, 4, plain=True)
    # The drafting rows keep what the last round left on the GPU: their next round starts from it.
    assert group.carried == [False, True, True, True]
    apart = _Group()
    for sid in range(1, drafting + 1):
        apart.join(sid)
    apart.rounds(4)
    assert {sid: group.said[sid] for sid in apart.said} == apart.said


def test_agents_whose_draft_histories_are_a_few_tokens_long_draft_compiled() -> None:
    """Nine write plainly and keep no histories. Eight start them over, and split up before anybody has an index block."""
    group = _Group()
    for sid in range(1, 10):
        group.join(sid)
    group.rounds(1)
    group.leave(9)
    group.rounds(1)
    driver = group.driver
    driver._retain_cohort((), park=True)
    histories = list(driver._slot_single_mtp_caches.values())
    qwen4_exp.bring_chats_home(*histories)
    driver._resting_drafts = ()
    assert len(histories) == 8 and all(0 < history[0].offset < 4 for history in histories)
    group.rounds(3)
    assert group.python_passes == 0 and driver.mtp_batched_steps == 4
    assert {sid: group.said[sid] for sid in (1, 8)} == {sid: _alone(sid, 9)[: len(group.said[sid])] for sid in (1, 8)}


def test_plain_streams_join_late_leave_first_and_are_cancelled() -> None:
    group = _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    group.rounds(2)
    group.join(PLAIN, plain=True)
    group.join(PLAIN + 1, plain=True, prompt_len=14)  # two of them share pages, like any group
    group.rounds(2)
    driver = group.driver
    assert driver._active_slot_ids == (1, 2, 3)
    group.leave(PLAIN)  # cancelled in the middle of its answer
    group.rounds(2)
    assert group.said[PLAIN + 1] == _alone(PLAIN + 1, 4, plain=True, prompt_len=14)
    group.leave(PLAIN + 1)
    assert driver._beside == (None, None, ())
    group.rounds(2)

    assert group.python_passes == 0
    # Only the first round of the group starts from the streams' own state.
    assert group.carried == [False] + [True] * 7
    apart = _Group()
    for sid in (1, 2, 3):
        apart.join(sid)
    apart.rounds(8)
    assert {sid: group.said[sid] for sid in (1, 2, 3)} == apart.said


def test_the_plain_stream_goes_on_when_the_drafting_ones_end() -> None:
    group = _Group()
    group.join(1)
    group.join(PLAIN, plain=True)
    group.rounds(2)
    group.leave(1)
    group.rounds(2)
    assert group.driver._active_slot_ids == (PLAIN,)
    assert group.driver._beside[2] == ()
    assert group.python_passes == 0
    assert group.said[PLAIN] == _alone(PLAIN, 4, plain=True)


def test_a_finished_plain_stream_is_saved_whole() -> None:
    group = _Group()
    for sid in (1, 2):
        group.join(sid)
    group.join(PLAIN, plain=True)
    group.rounds(3)
    state, slot = group.streams.pop(PLAIN)
    prompt = list(slot.prompt_ids)
    slot.prompt_ids, slot.emitted_tokens = tuple(prompt), tuple(state.extra["committed_tokens"][len(prompt):])
    slot.stop_reason, slot.error = None, None
    state.extra.update(slot_ref=slot, capture_final_state=True, commit_final_state=False)
    group.driver.free_slot_state_fn(state)
    saved = slot.metadata["_final_state"]
    assert group.driver._cache_offset(saved.final_trunk_cache) == len(prompt) + 3
    assert group.driver._beside == (None, None, ())
    group.rounds(1)
    assert group.carried == [False, True, True, True]


def test_a_plain_stream_that_cannot_be_saved_costs_the_other_plain_ones_nothing(monkeypatch) -> None:
    group = _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    for sid in (PLAIN, PLAIN + 1, PLAIN + 2):
        group.join(sid, plain=True, prompt_len=14)
    group.rounds(2)
    assert group.driver._beside[2] == (PLAIN, PLAIN + 1, PLAIN + 2)
    state, slot = group.streams.pop(PLAIN)
    slot.stop_reason = slot.error = None
    state.extra.update(slot_ref=slot, capture_final_state=True, commit_final_state=False)
    leave, tries = qwen4_exp.extract_qwen4_slot_cache, iter([True])

    def out_of_memory_once(*args, **kwargs):
        if next(tries, False):
            raise RuntimeError("[malloc] Unable to allocate")
        return leave(*args, **kwargs)

    monkeypatch.setattr(qwen4_exp, "extract_qwen4_slot_cache", out_of_memory_once)
    group.driver.free_slot_state_fn(state)
    assert slot.metadata["session_save_skipped"]
    group.rounds(2)
    assert group.driver._beside[2] == (PLAIN + 1, PLAIN + 2)
    for sid in (PLAIN + 1, PLAIN + 2):
        assert group.said[sid] == _alone(sid, 4, plain=True, prompt_len=14)
    assert group.python_passes == 0


def test_a_plain_stream_with_min_p_is_compiled_and_nothing_is_said(caplog) -> None:
    group = _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    group.join(PLAIN, plain=True, sampler=SamplerConfig(temperature=0.7, top_p=0.95, top_k=20, min_p=0.05))
    with caplog.at_level(logging.WARNING, logger="mtplx.server.openai"):
        group.rounds(3)
    assert group.receipt(PLAIN)["ar_rounds"] == 3
    assert group.python_passes == 0 and not group.driver.decline_counters
    assert not [r for r in caplog.records if "eager Python" in r.message]
    assert group.carried == [False, True, True]


def test_an_engine_that_refuses_the_plain_step_says_so(caplog) -> None:
    group = _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    group.join(PLAIN, plain=True)
    run = group.runner.run
    group.runner.run = lambda driver, states, slots, depth: (
        run(driver, states, slots, depth) if depth else group.runner._decline(slots, "refused", depth=0)
    )
    with caplog.at_level(logging.WARNING, logger="mtplx.batching.qwen4_mtp"):
        group.rounds(3)
    assert group.python_passes == group.receipt(PLAIN)["decline.refused"] == 3
    assert sum("refused" in r.message for r in caplog.records) == 1
    assert group.said[PLAIN] == _alone(PLAIN, 3, plain=True)
    # The rows stay in the plain group: a refusal does not copy them back and forth.
    assert group.driver._beside[2] == (PLAIN,)


def test_a_restored_prompt_without_draft_history_drafts_after_one_compiled_round() -> None:
    group = _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    group.rounds(1)
    group.join(PLAIN)
    state, _ = group.streams[PLAIN]
    group.driver._slot_single_mtp_caches.pop(PLAIN)
    state.extra["seed_mtp_at"] = 9
    state.extra.pop("pending_widened")
    group.rounds(1)
    assert group.python_passes == 0 and "seed_mtp_at" not in state.extra
    group.rounds(2)
    assert group.driver._active_slot_ids == (1, 2, 3, PLAIN)
    assert group.driver._beside == (None, None, ())
    assert group.receipt(PLAIN)["ar_rounds"] == 1 and group.receipt(PLAIN)["rounds"] == 3
    assert group.driver._active_mtp_cache is not None


def test_plain_streams_beside_the_group_teach_the_depth_planner_nothing() -> None:
    group = _Group()
    group.join(1)
    group.join(PLAIN, plain=True)
    epoch = None
    seen = []
    observe = group.driver.mtp_planner.observe
    group.driver.mtp_planner.observe = lambda depth, **kw: seen.append(depth) or observe(depth, **kw)
    group.rounds(1)
    epoch = group.driver._cohort_epoch
    group.driver._observe_mtp_planner_locked(
        0, batch_size=1, all_greedy=True, drafted=0, accepted=0, wall_ms=1.0, min_decode_rounds=5)
    assert seen == [0]
    with group.driver._beside_locked():
        group.driver._observe_mtp_planner_locked(
            0, batch_size=1, all_greedy=True, drafted=0, accepted=0, wall_ms=1.0, min_decode_rounds=5)
    group.rounds(2)
    assert seen == [0] and group.driver._cohort_epoch == epoch


def test_a_cancel_during_a_plain_step_still_sees_the_drafting_groups_pool() -> None:
    group = _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    group.join(PLAIN, plain=True)
    group.rounds(1)
    driver = group.driver
    drafter = group.streams[1][1]

    def asked():
        return driver.held_pools(), driver.draft_base(drafter)

    outside, seen = asked(), []
    run = group.runner.run
    # A request thread asks without the driver's lock, whatever step the driver is in.
    group.runner.run = lambda *args: seen.append(asked()) or run(*args)
    group.rounds(1)
    pools, _ = outside
    assert pools.group > 0 and pools.draft > 0 and pools.streams == (1, 2, 3) and pools.plain == (PLAIN,)
    assert seen == [outside] * 2


def test_the_memory_check_counts_the_plain_streams_rows() -> None:
    group = _Group()
    for sid in (1, 2):
        group.join(sid)
    group.join(PLAIN, plain=True)
    group.rounds(1)
    driver = group.driver
    held = sum(e.nbytes for e in driver._beside[0] if hasattr(e, "nbytes"))
    assert held > 0
    # A stream that already holds rows is not charged as a newcomer.
    assert driver._newcomer_private_prefill_floor_bytes(
        SimpleNamespace(slot_id=PLAIN, reserved_bytes=10**9, metadata={})) == 0


def _history(group: _Group, sid: int):
    """One stream's draft history as private rows, whatever bank holds it now."""
    driver = group.driver
    if driver._active_mtp_cache is not None and sid in driver._active_slot_ids:
        return extract_qwen4_slot_cache(driver._active_mtp_cache, driver._active_slot_ids.index(sid))[0]
    return driver._slot_single_mtp_caches[sid][0]


def _is_the_whole_history(group: _Group, sid: int) -> bool:
    """Rebuild it in one pass over everything the stream has read, and compare the rows."""
    committed = group.streams[sid][0].extra["committed_tokens"]
    got = _history(group, sid)
    if int(got.offset) != len(committed) - 1 or group.driver._slot_mtp_position_bases.get(sid):
        return False
    ids, want = mx.array([committed], dtype=mx.int32), group.lm.make_mtp_cache()
    group.lm(ids, cache=group.lm.make_cache())
    group.lm.mtp.fuse_and_run_history(
        group.lm.model._last_widened[:, :-1], group.lm.model.embed_tokens(ids[:, 1:]), want)
    n = int(got.offset)
    return all(
        bool(mx.allclose(a.astype(mx.float32), b.astype(mx.float32), atol=0.08))
        for a, b in (
            (got.kv.keys[:, :, :n], want[0].kv.keys[:, :, :n]),
            (got.kv.values[:, :, :n], want[0].kv.values[:, :, :n]),
            (got.raw_keys[:, :n], want[0].raw_keys[:, :n]),
        )
    )


def _one_drafter_among_plain_streams(rounds: int) -> _Group:
    """Too few streams draft to split the group: it takes plain rounds together."""
    group = _Group()
    group.join(1)
    for sid in (PLAIN, PLAIN + 1):
        group.join(sid, plain=True)
    group.rounds(rounds)
    assert group.driver._active_slot_ids == (1, PLAIN, PLAIN + 1)
    assert group.receipt(1)["ar_rounds"] == rounds and group.python_passes == 0
    return group


def test_a_stream_keeps_its_draft_history_through_shared_plain_rounds() -> None:
    group = _one_drafter_among_plain_streams(3)
    group.leave(PLAIN + 1)  # one of each kind: the group splits and stream 1 drafts again
    group.rounds(1)
    assert group.driver.mtp_batched_steps == 1
    assert _is_the_whole_history(group, 1)
    group.rounds(2)
    assert group.driver.mtp_batched_steps == 3 and _is_the_whole_history(group, 1)
    assert not group.driver._draft_gaps and group.python_passes == 0


def test_the_draft_head_reads_a_long_gap_in_few_passes_and_holds_little() -> None:
    group = _Group()
    group.driver.DRAFT_GAP_TOKENS = 4
    passes, read = [], group.lm.mtp.fuse_and_run_history
    group.join(1)
    for sid in (PLAIN, PLAIN + 1):
        group.join(sid, plain=True)
    group.lm.mtp.fuse_and_run_history = lambda w, *a: passes.append(int(w.shape[1])) or read(w, *a)
    try:
        for _ in range(10):
            group.rounds(1)
            assert len(group.driver._draft_gaps.get(1, ())) < 4
        group.leave(PLAIN)
        group.rounds(1)
    finally:
        del group.lm.mtp.fuse_and_run_history
    assert passes == [4, 4, 2]
    assert _is_the_whole_history(group, 1)


def test_a_stream_that_returns_from_a_plain_round_costs_the_others_nothing() -> None:
    group = _Group()
    for sid in (1, 2, 3):
        group.join(sid)
    group.rounds(2)
    group.join(PLAIN)
    group.driver._slot_single_mtp_caches.pop(PLAIN)  # restored from a save without draft history
    group.rounds(3)
    # One compiled round of its own, then it drafts with the others. They never wrote plainly.
    assert group.receipt(PLAIN)["ar_rounds"] == 1 and group.receipt(PLAIN)["rounds"] == 3
    for sid in (1, 2, 3):
        assert "ar_rounds" not in group.receipt(sid) and _is_the_whole_history(group, sid)


def test_a_chat_that_ends_on_a_plain_round_is_saved_with_its_draft_history() -> None:
    group = _one_drafter_among_plain_streams(2)
    state, slot = group.streams.pop(1)
    committed = list(state.extra["committed_tokens"])
    slot.prompt_ids, slot.emitted_tokens = tuple(committed[:9]), tuple(committed[9:])
    slot.stop_reason, slot.error = None, None
    state.extra.update(slot_ref=slot, capture_final_state=True, commit_final_state=False)
    group.driver.free_slot_state_fn(state)
    saved = slot.metadata["_final_state"]
    assert group.driver._cache_offset(saved.final_trunk_cache) == len(committed)
    assert group.driver._cache_offset(saved.final_committed_mtp_cache) == len(committed) - 1


def test_a_group_too_wide_to_draft_holds_no_draft_history() -> None:
    group = _Group()
    for sid in range(1, 10):
        group.join(sid)
    group.rounds(2)
    assert group.driver.mtp_batched_steps == 0 and group.python_passes == 0
    assert not group.driver._slot_single_mtp_caches and not group.driver._draft_gaps
    assert group.driver._active_mtp_cache is None
