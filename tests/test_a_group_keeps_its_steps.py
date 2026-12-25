"""A group's compiled steps last while its chats grow: a step is recorded once for each doubling of the longest chat."""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.batching import group_rehearsal, qwen4_mtp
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


def _steps(agents: int, chat: int, pages: int, every: int, history: int | None = None) -> list:
    """The steps of a group whose chats grow from ``chat`` tokens by ``pages`` pages, ``every`` pages a round.
    ``history``: tokens of the chats that the draft head knows, all of them by default."""

    driver, _, runner, _ = _build_live_cpu_driver_with_runner(page_budget=2_048)
    site = _Site()
    runner._site = lambda _stage: site
    stage, states, slots = group_rehearsal._group(driver, group_rehearsal._agent(driver), agents, chat, LAW)
    trunk = [e for e in stage._active_cache if getattr(e, "is_paged", False)]
    [head] = stage._active_mtp_cache
    if history is not None:
        for slot, held in enumerate(head._slot_pages):
            del held[: (chat - history) // head.page_size]
            head.offsets[slot] -= (chat - history) // head.page_size * head.page_size
            head.pooled_lens[slot] = head.offsets[slot] // head.ratio
        head._invalidate_page_table()
    for _ in range(0, pages, every):
        assert qwen4_mtp.decode(stage, states, slots, 2) is not None
        for entry in (*trunk, head):
            entry.repeat_first_page(every)
        qwen4_mtp.forget_carried(stage._active_cache)
    return site.keys


@pytest.mark.parametrize("history", [None, 8_192], ids=["whole history", "only its last tokens"])
def test_long_chats_keep_one_step_while_they_grow(history) -> None:
    # From 66,000 to 100,000 tokens, where five agents used to need a new step for every 256 tokens.
    steps = _steps(2, 66_000, 130, 13, history)
    assert len(steps) == 10 and len(set(steps)) == 1


def test_a_doubling_is_one_new_step() -> None:
    assert len(set(_steps(1, 130_000, 16, 4))) == 2  # 131,072 tokens lie between


def test_a_very_long_chat_scans_only_the_history_it_kept() -> None:
    """Past 131,072 tokens a prompt keeps the last 8,192 tokens of its draft history: 32 pages and what is written."""

    steps = _steps(1, 140_000, 30, 6, history=8_192)
    assert len(set(steps)) == 1 and steps[0][5] == ("paged", 64)
    steps = _steps(1, 140_000, 48, 8, history=8_192)
    assert {step[5] for step in steps} == {("paged", 64), ("paged", 1_024)}  # no third width in between
