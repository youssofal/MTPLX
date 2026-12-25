"""A group's compiled steps last while its chats grow: a step is recorded once for each doubling of the longest chat."""

from __future__ import annotations

import functools

import mlx.core as mx
import pytest

from mtplx.batching import group_rehearsal, qwen4_mtp
from mtplx.batching.group_rehearsal import Step
from mtplx.batching.mtp_group_planner import MtpGroupPlanner
from mtplx.sampling import SamplerConfig
from tests.test_v321_w2a3_native_ar_64lane import _build_live_cpu_driver_with_runner

LAW = SamplerConfig(temperature=1.0, top_k=20, top_p=0.95)


@pytest.fixture(autouse=True)
def _cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


class _Site:
    """Notes what the engine would have to record. The rounds themselves run through the library."""

    last_decline = "cpu_test"

    def __init__(self) -> None:
        self.keys: list = []

    def plan(self, key, *, family=None) -> bool:
        self.keys.append(key)
        return False


@functools.cache
def _server() -> tuple:
    driver, _, runner, _ = _build_live_cpu_driver_with_runner(page_budget=2_048)
    return driver, runner, group_rehearsal._agent(driver)


def _steps(start: Step, pages: int, every: int) -> list:
    """The steps of a group whose chats grow from ``start`` by ``pages`` pages, ``every`` pages a round."""

    driver, runner, agent = _server()
    site = _Site()
    runner._site = lambda _stage: site
    stage, states, slots = group_rehearsal._group(driver, agent, start, LAW)
    trunk = [e for e in stage._active_cache if getattr(e, "is_paged", False)]
    [head] = stage._active_mtp_cache
    for _ in range(0, pages, every):
        assert qwen4_mtp.decode(stage, states, slots, start.drafts) is not None
        for entry in (*trunk, head):
            entry.repeat_first_page(every)
        qwen4_mtp.forget_carried(stage._active_cache)
    return site.keys


@pytest.mark.parametrize("recent", [False, True], ids=["whole history", "only its last tokens"])
def test_long_chats_keep_one_step_while_they_grow(recent) -> None:
    # From 66,000 to 100,000 tokens, where five agents used to need a new step for every 256 tokens.
    steps = _steps(Step(66_000, 2, 2, recent=recent), 130, 13)
    assert len(steps) == 10 and len(set(steps)) == 1


def test_a_doubling_is_one_new_step() -> None:
    assert len(set(_steps(Step(130_000, 1, 2), 16, 4))) == 2  # 131,072 tokens lie between


def test_a_very_long_chat_scans_only_the_history_it_kept() -> None:
    """Past 131,072 tokens a prompt keeps the last 8,192 tokens of its draft history: 32 pages and what is written."""

    steps = _steps(Step(140_000, 1, 2, recent=True), 30, 6)
    assert len(set(steps)) == 1 and steps[0][5] == ("paged", 64)
    steps = _steps(Step(140_000, 1, 2, recent=True), 48, 8)
    assert {step[5] for step in steps} == {("paged", 64), ("paged", 1_024)}  # no third width in between


def test_a_group_that_grows_meets_no_step_the_idle_server_did_not_prove() -> None:
    proved = {n: set() for n in (1, 5)}
    for step in group_rehearsal.steps(MtpGroupPlanner(), 2):
        if step.agents in proved and step.drafts == 2:
            proved[step.agents].update(_steps(step, 1, 1))
    for agents, steps in proved.items():
        met = set()
        for chat in (1_500, 2_500, 15_000, 20_000, 40_000, 70_000, 130_000, 132_000, 200_000, 261_000):
            for recent in (False, True)[: 1 + (chat > 131_072)]:
                met.update(_steps(Step(chat, agents, 2, recent=recent), 1, 1))
        assert met == steps, agents
