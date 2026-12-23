"""The idle server proves the rounds of several agents before the second agent arrives."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.batching import group_rehearsal as gr
from mtplx.batching import qwen4_mtp
from mtplx.batching.mtp_group_planner import MtpGroupPlanner, most_drafts
from tests.test_v321_w2a3_native_ar_64lane import _build_mini_qwen4_lm


def _server(lm, *, lanes: int = 32, drafts: int = 2):
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    args = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=20, depth=drafts, min_p=None)
    state = SimpleNamespace(args=args, context_window=262_144, runtime=None)
    driver = _Qwen4BatchedExecutionDriver(state, lm, lm)
    state.v3_scheduler = SimpleNamespace(max_lanes=lanes, scheduler=SimpleNamespace(hooks=SimpleNamespace(qwen4_driver=driver)))
    return state, driver


def test_a_fresh_groups_first_choice_comes_before_the_depths_it_may_move_to() -> None:
    planner = MtpGroupPlanner()
    plan = gr.steps(planner, 2)
    last = [s[:3] for s in plan if s[3]]
    assert [s[3] for s in plan] == sorted(s[3] for s in plan)
    plan = [s[:3] for s in plan if not s[3]]
    plan, plain = plan[:-len(gr.PLAIN)], plan[-len(gr.PLAIN):]
    assert plain == [(16_384, n, 0) for n in (12, 16, 24, 32)]
    assert len(plan) == len(set(plan)) == len(gr.CHATS) * (1 + sum(min(2, most_drafts(n)) for n in gr.AGENTS))
    assert all(d or n == 1 for _, n, d in plan)
    assert all(n * (1 + d) <= 16 for _, n, d in plan)
    first = {n: planner.choose_depth(n, min(2, most_drafts(n)), min_depth=1, mode_key="sampled") for n in gr.AGENTS}
    assert last == [(16_384, n, first[n]) for n in gr.AGENTS]  # the same picks, drafting from every word
    picks = [d == first[n] for _, n, d in plan]
    assert picks == sorted(picks, reverse=True)
    assert [n for _, n, _ in plan[:3]] == [2, 4, 1]


@pytest.fixture
def fake_engine(monkeypatch):
    """Every step is served compiled from its third round on. Returns what ran: (chat pages, blocks, agents, drafts)."""

    ran = []

    def decode(stage, states, slots, drafts):
        trunk = next(e for e in stage._active_cache if getattr(e, "is_paged", False))
        head = stage._active_mtp_cache[0]
        assert len(states) == len(slots) == trunk.batch_size == head.batch_size
        assert head.max_offset == trunk.max_offset - 1
        key = int(trunk.replay_page_table().shape[1]), trunk.max_offset, len(slots), drafts
        ran.append(key)
        if ran.count(key) >= 3:
            slots[0].metadata["qwen4_mtp_receipt"].update({"draft_replay" if drafts else "ar_replay": 1}, verify_replay=1)
        return ()

    monkeypatch.setattr(qwen4_mtp, "decode", decode)
    monkeypatch.setattr(qwen4_mtp._Runner, "__init__", lambda self, lm: self.__dict__.update(disabled=None, programs={}))
    return ran


def test_the_idle_server_proves_every_step_and_goes_on_where_a_request_stopped_it(fake_engine) -> None:
    state, driver = _server(_build_mini_qwen4_lm())
    count = sum(not all_words for *_, all_words in gr.steps(driver.mtp_planner, 2))  # this model has no short word list
    calls = iter([False] * 5 + [True])  # a request arrives during the second step
    assert gr.run(state, lambda: next(calls)) is False
    assert count - len(driver._batch_mtp_runner.unproved) == 1
    assert gr.run(state, lambda: False) is True
    assert driver._batch_mtp_runner.unproved == []
    assert gr.run(state, lambda: False) is True  # nothing is run twice
    assert len(set(fake_engine)) == count
    # The chats end just inside the size they stand for, and the driver's own group was never touched.
    assert {(pages, rows) for pages, rows, _, _ in fake_engine} == {(64, 16_172), (64, 300), (128, 32_556), (256, 65_324)}
    assert driver._active_cache is None and not driver._live_slots


def test_only_groups_that_fit_this_server_are_rehearsed(fake_engine) -> None:
    state, _ = _server(_build_mini_qwen4_lm(), lanes=3, drafts=1)
    state.context_window = 16_384
    assert gr.run(state, lambda: False) is True
    assert {n for *_, n, _ in fake_engine} == {1, 2, 3} and {d for *_, d in fake_engine} == {0, 1}
    assert {pages for pages, *_ in fake_engine} == {64}


def test_a_group_in_another_script_is_rehearsed_with_every_word(fake_engine, monkeypatch) -> None:
    drafted = []
    decode = qwen4_mtp.decode
    monkeypatch.setattr(qwen4_mtp, "decode", lambda stage, states, *a: drafted.append({s.extra["draft_vocabulary"].full for s in states}) or decode(stage, states, *a))
    monkeypatch.setattr(qwen4_mtp._Runner, "short_head", ("projection", "words"))
    monkeypatch.setattr(gr, "CHATS", (16_384,))
    state, driver = _server(_build_mini_qwen4_lm(), lanes=4)
    assert gr.run(state, lambda: False) is True
    # Drafts from the likely words first, then 2, 4, 1 and 3 agents once more from the whole vocabulary.
    assert drafted[0] == {False} and drafted[-4:] == [{True}] * 4 and drafted == sorted(drafted, key=lambda full: full == {True})


def test_a_long_chat_is_laid_out_without_its_memory() -> None:
    state, driver = _server(_build_mini_qwen4_lm())
    stage, _, _ = gr._group(driver, gr._agent(driver), 2, 32_768, None)
    for entry in (*stage._active_cache, *stage._active_mtp_cache):
        if getattr(entry, "is_paged", False):
            assert min(entry.slot_num_pages) == 128 and entry._pool_used == 4
            assert entry._page_refcounts[:4].count(127) == 2  # each agent's first page, named 127 times
            for slot in range(2):
                entry.release_slot_pages(slot) if hasattr(entry, "release_slot_pages") else [
                    entry._release_page_ref(pid) for pid in entry._slot_pages[slot]]
            assert not any(entry._page_refcounts)


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="the engine replays on the GPU")
def test_a_real_group_finds_its_steps_ready(monkeypatch) -> None:
    monkeypatch.setattr(gr, "CHATS", (16_384,))
    monkeypatch.setattr(gr, "AGENTS", (2,))
    monkeypatch.setattr(gr, "PLAIN", (4,))
    state, driver = _server(_build_mini_qwen4_lm())
    runner = qwen4_mtp.runner_of(driver)
    if runner.disabled:
        pytest.fail(f"no engine: {runner.disabled}")
    assert gr.run(state, lambda: False) is True
    monkeypatch.setattr(gr, "_PROMPT", 700)  # other chats, three pages long instead of two
    stage, states, slots = gr._group(driver, gr._agent(driver), 2, 2_048, slots_sampler(state))
    receipt = slots[0].metadata["qwen4_mtp_receipt"] = {}
    assert qwen4_mtp.decode(stage, states, slots, 2) is not None
    assert receipt["draft_replay"] == receipt["verify_replay"] == 1, receipt


def slots_sampler(state):
    from mtplx.sampling import SamplerConfig

    return SamplerConfig(temperature=state.args.temperature, top_p=state.args.top_p, top_k=state.args.top_k)
