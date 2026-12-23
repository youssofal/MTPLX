"""Agents in one group: each keeps its own sampling, and the group is charged for what it really holds."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
from test_v321_w2a3_native_ar_64lane import _build_live_cpu_driver_with_runner, _prefill_mini_slot
from test_w2_concurrency_scheduler import DeterministicV3Hooks

from mtplx.batching import qwen4_mtp
from mtplx.batching.v3_scheduler import V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig
from mtplx.models import qwen4_exp as q4
from mtplx.sampling import SamplerConfig


@pytest.fixture(autouse=True)
def _on_the_cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


def _writing_group(driver, lm, slots, *, prompt_len=9):
    """The scheduler's own slots, read and merged into one page pool with their draft histories."""
    states = []
    for slot in slots:
        state, _ = _prefill_mini_slot(driver, lm, slot.slot_id, prompt_len=prompt_len)
        slot.tokens_generated = 1
        driver._live_slots[slot.slot_id] = slot
        states.append(state)
    driver._sync_active_cohort(tuple(s.slot_id for s in slots))
    return tuple(states)


@pytest.mark.parametrize("depth", [0, 1])
def test_a_cancel_during_a_round_leaves_later_requests_their_sampling(monkeypatch, depth) -> None:
    driver, lm, runner, _ = _build_live_cpu_driver_with_runner()
    sampler = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    config = V3SchedulerConfig(max_lanes=4, enable_prefix_coalescing=False, enable_cow_prefix=False)
    sched = V3ContinuousScheduler(config=config, hooks=DeterministicV3Hooks())
    slots = tuple(
        sched.submit(V3RequestSpec(request_id=name, prompt_ids=[7] * 9, max_tokens=32, metadata={"sampler": sampler}))
        for name in ("stopped", "stays")
    )
    while not all(s.slot_id for s in slots):
        sched.step()
    states = _writing_group(driver, lm, slots)

    # The user presses stop while the round makes room for its next rows.
    make_room = q4.PagedBatchedQSACache.ensure_tail_pages_writable

    def stopped_meanwhile(self, *args, **kwargs):
        pages = make_room(self, *args, **kwargs)
        sched.cancel("stopped")
        return pages

    monkeypatch.setattr(q4.PagedBatchedQSACache, "ensure_tail_pages_writable", stopped_meanwhile)
    built = []

    class Watched(qwen4_mtp.RoundGraph):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(qwen4_mtp, "RoundGraph", Watched)
    assert runner.run(driver, states, slots, depth) is not None
    assert slots[0].cancel_event.is_set()

    # The program is kept for every later pair that samples alike, so it has to sample alike.
    [program_key] = runner.programs
    assert not any(greedy for greedy, *_ in program_key[0])
    assert [graph.keys for graph in built] == [program_key[0]]
