"""The scheduler kept its last 4,096 finished requests, each with its whole prompt. A client's agents send their whole
chat with every turn: 2.6 MB of ids at 60,000 tokens, so 11 GB of host memory after 4,096 turns that no clearing gave
back (26 December 2026, a soak of agents that come and go; growth like that was reported in #546)."""

from __future__ import annotations

from types import SimpleNamespace

from mtplx.batching.scheduler import BatchSchedulerConfig, MTPContinuousScheduler
from mtplx.batching.state import RequestState, SchedulerMode, SchedulerPreset
from mtplx.batching.v3_scheduler import V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig

TURNS, PROMPT = 300, 2_000


def test_the_group_scheduler_keeps_only_the_newest_finished_requests() -> None:
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=4), hooks=SimpleNamespace())
    for turn in range(TURNS):
        sched.submit(V3RequestSpec(request_id=f"r{turn}", prompt_ids=tuple(range(turn, turn + PROMPT)), max_tokens=8))
        assert sched.cancel(f"r{turn}")
        # A stream that ends asks for its own request once more, by its id.
        assert sched.get_slot(f"r{turn}").is_terminal
    assert sum(len(slot.prompt_ids) for slot in sched._finished.values()) <= 64 * PROMPT
    assert sched.get_slot("r0") is None and sched._finished_total == TURNS


def test_the_plain_scheduler_does_the_same() -> None:
    sched = MTPContinuousScheduler(
        config=BatchSchedulerConfig(mode=SchedulerMode.SERIAL, preset=SchedulerPreset.LATENCY), hooks=SimpleNamespace())
    for turn in range(TURNS):
        sched._record_finished(RequestState(f"r{turn}", prompt_ids=list(range(PROMPT)), max_tokens=8))
    assert len(sched.finished) <= 64 and sched.finished_total == TURNS and f"r{TURNS - 1}" in sched.finished
