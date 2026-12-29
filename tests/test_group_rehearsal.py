"""The idle server proves the rounds of several agents before the second agent arrives."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import system_memory
from mtplx.batching import group_rehearsal as gr
from mtplx.batching import qwen4_mtp
from mtplx.batching.mtp_group_planner import MtpGroupPlanner, most_drafts
from mtplx.engine.site import load_early
from tests.test_v321_w2a3_native_ar_64lane import _build_mini_qwen4_lm

# The engine must see every kernel this process compiles, or it refuses the steps that launch it.
load_early()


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
    last = [s[:3] for s in plan if s.all_words]
    assert [s.all_words for s in plan] == sorted(s.all_words for s in plan)
    first = {n: planner.choose_depth(n, min(2, most_drafts(n)), min_depth=1, mode_key="sampled") for n in gr.AGENTS}
    assert last == [(16_384, n, first[n]) for n in gr.AGENTS]  # the same picks, drafting from every word
    plan = [s for s in plan if not s.all_words]
    plan, plain = plan[:-len(gr.PLAIN)], plan[-len(gr.PLAIN):]
    assert plain == [(16_384, n, 0, False, False) for n in (12, 16, 24, 32)]
    assert len(plan) == len(set(plan)) and [s.agents for s in plan[:3]] == [2, 4, 1]
    assert all(n * (1 + d) <= 16 and (d or n == 1) for _, n, d, *_ in plan)
    short = [s for s in plan if s.chat <= 65_536]
    assert len(short) == 4 * (1 + sum(min(2, most_drafts(n)) for n in gr.AGENTS))
    # Past 65,536 tokens every size of group finds its pick ready: with its whole draft history, and past
    # 131,072 also with the recent part a prompt of that length keeps.
    long = [s for s in plan if s.chat > 65_536]
    assert sorted(long) == sorted((chat, n, d, False, recent) for n in gr.AGENTS for d in ((first[n], 0) if n == 1 else (first[n],))
                                  for chat, recent in ((131_072, False), (262_144, False), (262_144, True)))
    picks = [s for s in plan if s.drafts == first[s.agents]]
    assert plan[:len(picks)] == picks and picks[-24:] == [s for s in long if s in picks]  # nobody gets that far in the first minutes
    # The first agents after a start: up to four, then five, about as long as a coding client's prompt and the files it reads first.
    assert [s[:2] for s in picks[:11]] == [
        *((chat, n) for chat in (16_384, 32_768) for n in (2, 4, 1, 3)), (16_384, 5), (32_768, 5), (2_048, 2)]


@pytest.fixture
def fake_engine(monkeypatch):
    """Every step is served compiled from its third round on. Returns what ran: (chat pages, blocks, agents, drafts)."""

    ran = []

    def decode(stage, states, slots, drafts):
        trunk = next(e for e in stage._active_cache if getattr(e, "is_paged", False))
        head = stage._active_mtp_cache[0]
        assert len(states) == len(slots) == trunk.batch_size == head.batch_size
        recent = head.max_offset != trunk.max_offset - 1
        assert not recent or (trunk.max_offset > 131_072 and head.max_offset == 8_192 - 212 - 1)
        key = int(trunk.replay_page_table().shape[1]), trunk.max_offset, len(slots), drafts, *([recent] * recent)
        ran.append(key)
        if ran.count(key) >= 3:
            slots[0].metadata["qwen4_mtp_receipt"].update({"draft_replay" if drafts else "ar_replay": 1}, verify_replay=1)
        return ()

    macos = SimpleNamespace(new_to_mac=0, busy=0)  # kernels it had to build at this start, looks until it is done

    def done(wait_s):
        macos.busy -= 1
        return macos.busy < 0

    native = SimpleNamespace(
        side_by_side_count=lambda: {"new_to_mac": macos.new_to_mac}, side_by_side_done=done,
        build_side_by_side=lambda outputs, wait_s: 0, macos=macos)
    monkeypatch.setattr(qwen4_mtp, "decode", decode)
    monkeypatch.setattr(qwen4_mtp._Runner, "__init__", lambda self, lm: self.__dict__.update(disabled=None, programs={}, native=native))
    return ran


@pytest.fixture
def named(monkeypatch):
    """The steps traced for their kernels: (chat pages, agents, drafts)."""

    steps = []

    def name(stage, states, slots, drafts):
        trunk = next(e for e in stage._active_cache if getattr(e, "is_paged", False))
        steps.append((int(trunk.replay_page_table().shape[1]), trunk.max_offset, len(slots), drafts))

    monkeypatch.setattr(qwen4_mtp, "name", name)
    return steps


def test_a_second_chats_steps_are_proved_before_the_server_is_ready(fake_engine, named, monkeypatch) -> None:
    state, driver = _server(_build_mini_qwen4_lm())
    # Beside a chat that writes on its own the second one is a group of one.
    alone = driver.mtp_planner.choose_depth(1, 2, min_depth=1, mode_key="sampled")
    proved = [(64, 16_172, 1, alone)] * 3 + [(64, 300, 1, alone)] * 3
    monkeypatch.setattr(gr, "BEFORE_READY_S", (600.0, 600.0))  # what it proves, however busy this Mac is
    gr.before_ready(state)
    assert fake_engine == proved and named == []  # macOS has the kernels from an earlier start
    fake_engine.clear()
    qwen4_mtp.runner_of(driver).native.macos.new_to_mac = 600
    gr.before_ready(state)
    assert sorted(named) == sorted((64, rows, n, d) for rows in (16_172, 300) for n in (1, 2, 3, 4) for d in range(min(1, n - 1), 3))
    assert fake_engine == proved
    fake_engine.clear()
    monkeypatch.setattr(gr, "BEFORE_READY_S", (0.0, 0.0))
    gr.before_ready(state)
    assert fake_engine == []  # a Mac that is much slower does not wait for it


def test_a_request_does_not_wait_while_macos_builds_a_steps_kernels(fake_engine, named) -> None:
    state, driver = _server(_build_mini_qwen4_lm())
    macos = qwen4_mtp.runner_of(driver).native.macos
    macos.new_to_mac, macos.busy = 600, 100
    asked = iter([False] * 6 + [True])
    assert gr.run(state, lambda: next(asked)) is False
    assert len(named) == 1 and macos.busy > 90 and fake_engine == []
    macos.busy = 0
    calls = iter([False] * 12 + [True] * 9)
    assert gr.run(state, lambda: next(calls)) is False
    assert fake_engine and named[1] == named[0]  # built meanwhile, so the rounds begin


def test_the_idle_server_proves_every_step_and_goes_on_where_a_request_stopped_it(fake_engine) -> None:
    state, driver = _server(_build_mini_qwen4_lm())
    count = sum(not s.all_words for s in gr.steps(driver.mtp_planner, 2))  # this model has no short word list
    calls = iter([False] * 5 + [True])  # a request arrives during the second step
    assert gr.run(state, lambda: next(calls)) is False
    assert count - len(driver._batch_mtp_runner.unproved) == 1
    assert gr.run(state, lambda: False) is True
    assert driver._batch_mtp_runner.unproved == []
    assert gr.run(state, lambda: False) is True  # nothing is run twice
    assert len(set(fake_engine)) == count
    # The chats end just inside the size they stand for, and the driver's own group was never touched.
    assert {(pages, rows) for pages, rows, *_ in fake_engine} == {
        (64, 16_172), (64, 300), (128, 32_556), (256, 65_324), (512, 130_860), (1_024, 261_932)}
    assert driver._active_cache is None and not driver._live_slots


def test_the_first_agents_steps_are_a_short_step_of_the_plan_of_their_own(fake_engine) -> None:
    state, driver = _server(_build_mini_qwen4_lm())
    assert gr.run_opening(state, lambda: False) is True
    assert {(rows, n) for _, rows, n, _ in fake_engine} == {(rows, n) for rows in (16_172, 32_556) for n in (1, 2, 3, 4, 5)}
    left = list(driver._batch_mtp_runner.unproved)
    assert gr.run_opening(state, lambda: False) is True and driver._batch_mtp_runner.unproved == left
    ran = len(fake_engine)
    assert gr.run(state, lambda: False) is True and not driver._batch_mtp_runner.unproved
    assert not set(fake_engine[:ran]) & set(fake_engine[ran:])  # and the rest does none of it again


def test_no_step_finds_the_memory_the_one_before_it_used(fake_engine, monkeypatch) -> None:
    found, given_back, prove = [], [], gr._prove

    def proving(*args):
        found.append(mx.get_cache_memory() >> 20)
        mx.eval(mx.zeros((len(found), 1 << 18)))  # as many MB as steps so far: no two steps are of one size
        return prove(*args)

    monkeypatch.setattr(gr, "_prove", proving)
    monkeypatch.setattr(gr.engine_runtime, "release_idle_temporaries", lambda: given_back.append(len(found)))
    state, _ = _server(_build_mini_qwen4_lm(), lanes=2)
    assert gr.run(state, lambda: False) is True
    # At most the last step's, which the GPU may give back a moment after the pool was emptied. Of all steps: over 400 MB.
    assert len(found) > 10 and max(found) <= len(found), found
    assert given_back == [len(found)] and mx.get_cache_memory() >> 20 <= len(found)  # the engine's room too, once, at the end


def test_only_groups_that_fit_this_server_are_rehearsed(fake_engine) -> None:
    state, _ = _server(_build_mini_qwen4_lm(), lanes=3, drafts=1)
    state.context_window = 16_384
    assert gr.run(state, lambda: False) is True
    assert {n for *_, n, _ in fake_engine} == {1, 2, 3} and {d for *_, d in fake_engine} == {0, 1}
    assert {pages for pages, *_ in fake_engine} == {64}


def test_a_window_between_two_sizes_has_its_longest_chats_rehearsed(fake_engine) -> None:
    state, _ = _server(_build_mini_qwen4_lm(), lanes=2)
    state.context_window = 100_000
    assert gr.run(state, lambda: False) is True
    assert max(pages for pages, *_ in fake_engine) == 512  # 65,537 to 100,000 tokens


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


@pytest.fixture
def size_checks(monkeypatch):
    """40 expert layers whose check takes 0.2 s each on a stand-in clock. Returns (runtime, clock, checks that ran)."""

    from mtplx.kernels import launch_cuts, moe_grouped_verify

    now, ran = [0.0], []
    layers = [SimpleNamespace(mlp=SimpleNamespace(switch_mlp=object(), number=i)) for i in range(40)]
    for layer in layers:
        setattr(layer.mlp, moe_grouped_verify._ATTR, tuple(range(1, 17)))  # what the load proves

    def install(one, *, rows, **_):
        [layer] = one
        now[0] += 0.2
        ran.extend((layer.mlp.number, r) for r in rows)
        setattr(layer.mlp, moe_grouped_verify._ATTR, tuple(r for r in rows if (layer.mlp.number, r) != (7, 24)))
        return {}

    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(moe_grouped_verify, "install", install)
    return SimpleNamespace(model=SimpleNamespace(layers=layers)), now, ran


def test_a_request_never_waits_for_more_than_one_layer_of_a_size_check(fake_engine, size_checks) -> None:
    runtime, now, ran = size_checks
    state, driver = _server(_build_mini_qwen4_lm(), lanes=64)
    state.runtime = runtime
    waits, arrivals = [], [1.7, 5.0, 9.1, 9.2, 20.3, 31.9]
    for arrival in arrivals:
        now[0] = max(now[0], arrival - 1.0)
        assert gr.run(state, lambda: now[0] >= arrival) is False
        waits.append(now[0] - arrival)
    assert max(waits) <= 0.2 + 1e-9, waits
    assert gr.run(state, lambda: False) is True
    # Every size a group of more than 16 can have, on every layer, once: also the one a layer refused.
    assert sorted(ran) == sorted((layer, rows) for layer in range(40) for rows in (24, 32, 48, 64))
    assert gr.run(state, lambda: False) is True and len(ran) == 160


def test_a_request_during_the_last_layer_does_not_wait_for_the_invented_group(fake_engine, size_checks, monkeypatch) -> None:
    runtime, _, ran = size_checks
    monkeypatch.setattr(gr, "AGENTS", ())
    monkeypatch.setattr(gr, "PLAIN", (24,))
    monkeypatch.setattr(gr, "_agent", lambda driver: pytest.fail("somebody was waiting"))
    state, _ = _server(_build_mini_qwen4_lm())
    state.runtime = runtime
    assert gr.run(state, lambda: len(ran) == 40) is False


def test_a_group_whose_size_is_not_checked_yet_takes_another_step(size_checks) -> None:
    from mtplx.kernels import moe_grouped_verify
    from mtplx.runtime import extend_qwen4_moe_grouped_verify

    runtime, _, ran = size_checks
    runner = object.__new__(qwen4_mtp._Runner)
    runner.lm = SimpleNamespace(model=runtime.model)
    assert runner._in_pieces(24, 24) and runner._in_pieces(32, 32)
    assert not runner._in_pieces(16, 16) and not runner._in_pieces(1, 24)  # one agent's prompt never gets here
    asked = iter([False] * 30 + [True])
    assert extend_qwen4_moe_grouped_verify(runtime, (24,), should_stop=lambda: next(asked))["stopped"]
    assert len(ran) == 30 and runner._in_pieces(24, 24)  # ten layers to go
    assert "stopped" not in extend_qwen4_moe_grouped_verify(runtime, (24,), should_stop=lambda: False)
    assert len(ran) == 40 and not runner._in_pieces(24, 24) and runner._in_pieces(32, 32)
    refused = runtime.model.layers[7].mlp
    assert not moe_grouped_verify.serves(refused, 24) and moe_grouped_verify.serves_in_pieces(refused, 24)


def test_a_long_chat_is_laid_out_without_its_memory() -> None:
    state, driver = _server(_build_mini_qwen4_lm())
    stage, _, _ = gr._group(driver, gr._agent(driver), gr.Step(32_768, 2, 2), None)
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
    # The step's first check copies one bank and asks for the memory. The suite hides it from everybody else.
    monkeypatch.setattr(system_memory, "_reader", system_memory._read_kernel)
    state, driver = _server(_build_mini_qwen4_lm())
    runner = qwen4_mtp.runner_of(driver)
    if runner.disabled:
        pytest.fail(f"no engine: {runner.disabled}")
    assert gr.run(state, lambda: False) is True
    monkeypatch.setattr(gr, "_PROMPT", 700)  # other chats, three pages long instead of two
    stage, states, slots = gr._group(driver, gr._agent(driver), gr.Step(2_048, 2, 2), slots_sampler(state))
    receipt = slots[0].metadata["qwen4_mtp_receipt"] = {}
    assert qwen4_mtp.decode(stage, states, slots, 2) is not None
    assert receipt["draft_replay"] == receipt["verify_replay"] == 1, receipt


def slots_sampler(state):
    from mtplx.sampling import SamplerConfig

    return SamplerConfig(temperature=state.args.temperature, top_p=state.args.top_p, top_k=state.args.top_k)
