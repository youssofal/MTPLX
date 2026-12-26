# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano chats in turns, through the server's real request body, on a generator that stands in for the model."""

import threading
import time
from types import SimpleNamespace

import pytest

from mtplx import generation
from mtplx.batching.layer_slices import current_slices
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.server import openai
from mtplx.server.inkling_streams import StreamHub
from tests.test_inkling_streams_server import _install, _install_state, concurrently, hold_owner, request, token_for, wait_for
from tests.test_server_openai import _fake_streaming_session_state


@pytest.fixture
def nano(monkeypatch):
    state = _fake_streaming_session_state()
    state.draft_sampler = None
    state.requests_completed = 0
    state.runtime.backend_id = "nemochonk"
    state.model_scheduler = ModelWorkScheduler(name="test-turns", idle_grace_s=0.0)
    log = []  # who wrote a round, in order; "read" steps carry their chat too
    state.on_read = lambda chat: None
    state.round_s = 0.001

    def in_turns(runtime, prompt_ids, *, others_wait=lambda: False, **kwargs):
        chat, tokens = int(kwargs["seed"]), []
        for start in range(0, len(prompt_ids), 4):
            log.append(("read", chat))
            state.on_read(chat)
            generation._yield_prefill_chunk_to_higher_priority()
            generation._prefill_boundary()
        while len(tokens) < kwargs["max_tokens"]:
            if not tokens or others_wait():
                yield
            if chat == 13 and len(tokens) >= 4:
                raise FloatingPointError("non-finite logits row")
            log.append(("write", chat))
            time.sleep(state.round_s)
            new = [token_for(chat, len(prompt_ids) + len(tokens) + i) for i in range(2)]
            tokens += new
            kwargs["token_callback"](new)
        stats = {"prompt_eval_time_s": 0.001, "cache_restore_time_s": 0.0, "generated_tokens": len(tokens), "elapsed_s": 0.01, "tok_s": 100.0}
        return SimpleNamespace(tokens=tokens, text="".join(map(chr, tokens)), final_state=None, finish_reason="length",
                               stats=SimpleNamespace(to_dict=lambda: dict(stats)))

    monkeypatch.setattr(generation, "generate_mtpk_in_turns", in_turns)
    monkeypatch.setattr(openai, "generate_mtpk", generation._in_one_go(in_turns))
    state.inkling_streams = StreamHub(
        scheduler=state.model_scheduler, run_round=openai._nano_turn, cap=8, lock=state.lock, batch_key="nano.turns",
        module_slots=(openai._stream_module_slots_get, openai._stream_module_slots_set), read_share=None,
    )
    yield state, log
    state.inkling_streams.shutdown()
    state.model_scheduler.shutdown(wait=False, cancel_futures=True)


def words(chat, count, prompt=10):
    return [token_for(chat, prompt + i) for i in range(count)]


def test_chats_that_arrive_together_write_in_turns(nano):
    state, log = nano
    results, errors = concurrently(lambda chat: request(state, chat, max_tokens=24), [(i, (i,)) for i in (1, 2, 3)], state=state)
    assert not errors, errors
    assert all(results[i]["tokens"] == words(i, 24) for i in (1, 2, 3))
    assert results[1]["stats"]["scheduler_lane"] == "nano_turns"
    # Nobody waits for a whole answer: once all prompts are read, no chat writes twice while another has words left.
    last_read = max(i for i, (what, _) in enumerate(log) if what == "read")
    writes = [chat for what, chat in log[last_read:] if what == "write"]
    twice = [i for i in range(1, len(writes)) if writes[i] == writes[i - 1] and len(set(writes[i:])) > 1]
    assert len(set(writes)) > 1 and not twice, writes


def test_a_chat_alone_keeps_its_own_loop(nano):
    state, log = nano
    assert request(state, 7, max_tokens=24)["tokens"] == words(7, 24)
    seen = state.inkling_streams.snapshot()
    assert seen["streams_per_round"] == {"1": 1}, "the hub took it from the prompt to the end in one turn"


def test_a_late_chat_is_read_between_the_writers_rounds(nano):
    state, log = nano
    done = {}
    writer = threading.Thread(target=lambda: done.update(w=request(state, 1, max_tokens=200)))
    writer.start()
    wait_for(lambda: len(log) > 30)
    done["late"] = request(state, 2, max_tokens=8, prompt=list(range(1, 41)))
    assert writer.is_alive(), "the late chat waited for the writer's whole answer"
    writer.join(90)
    assert done["w"]["tokens"] == words(1, 200) and done["late"]["tokens"] == words(2, 8, prompt=40)
    reads = [i for i, entry in enumerate(log) if entry == ("read", 2)]
    assert all(("write", 1) in log[a:b] for a, b in zip(reads, reads[1:])), "the writer stood still during the read"


def test_a_prompt_read_beside_a_writer_shows_the_speed_of_the_reading(nano, monkeypatch):
    """The app shows how fast a prompt was read. What the others wrote in the middle of it is not reading."""
    state, log = nano
    state.round_s = 0.06
    plain, spent = generation.generate_mtpk_in_turns, {"reading": 0.0}

    def with_a_chunk(runtime, prompt_ids, **kwargs):
        if kwargs["seed"] == 2:
            slices, began = current_slices(), time.perf_counter()
            slices.begin(64, (1.0,) * 4)
            for layer in range(4):
                started = time.perf_counter()
                time.sleep(0.01)
                spent["reading"] += time.perf_counter() - started
                if slices.ends_at(layer):
                    for _ in slices.pause():
                        slices.give_turn()
            spent["wall"] = time.perf_counter() - began
            kwargs["prefill_callback"]({"phase": "chunk", "chunk_size": 64, "chunk_elapsed_s": spent["wall"]})
            kwargs["prefill_callback"]({"phase": "completed"})
        return (yield from plain(runtime, prompt_ids, **kwargs))

    monkeypatch.setattr(generation, "generate_mtpk_in_turns", with_a_chunk)
    writer = threading.Thread(target=lambda: request(state, 1, max_tokens=40))
    writer.start()
    wait_for(lambda: len(log) > 6)
    told = request(state, 2, max_tokens=4)["stats"]["prompt_eval_time_s"]
    writer.join(90)
    given = spent["wall"] - spent["reading"]
    assert given > 0.05, "the writer wrote nothing in the middle of the prompt"
    assert told == pytest.approx(spent["reading"], abs=given / 4)


def test_a_chat_that_fails_or_leaves_takes_nobody_with_it(nano):
    state, _log = nano
    gone = threading.Event()
    gone.set()
    results, errors = concurrently(
        lambda chat, event=None: request(state, chat, max_tokens=24, cancel_event=event),
        [(1, (1,)), (13, (13,)), (5, (5, gone))], state=state,
    )
    assert results[1]["tokens"] == words(1, 24)
    assert isinstance(errors[13], FloatingPointError) and isinstance(errors[5], openai._StreamCancelled)
    assert not state.lock.locked()


def test_a_priority_keeps_its_place_in_the_queue(nano):
    """high before everybody, low once nobody else writes: the header means what it meant before there were turns."""
    state, log = nano
    release, done, threads = hold_owner(state.model_scheduler), {}, []
    waiting = lambda: state.model_scheduler.foreground_pending() + state.inkling_streams.snapshot()["submitted"]
    for chat, priority, queued in ((8, -1, 1), (1, 0, 3), (2, 0, 4), (9, 1, 5)):  # the hub is one item and counts its chats
        threads.append(threading.Thread(target=lambda c=chat, p=priority: done.update({c: request(state, c, max_tokens=24, priority=p)})))
        threads[-1].start()
        wait_for(lambda: waiting() == queued)
    release.set()
    for thread in threads:
        thread.join(90)
    assert {chat: out["tokens"] for chat, out in done.items()} == {chat: words(chat, 24) for chat in (1, 2, 8, 9)}
    order = [chat for _, chat in log]
    assert order[:15] == [9] * 15 and order[-15:] == [8] * 15 and set(order[15:-15]) == {1, 2}, order
    assert state.inkling_streams.snapshot()["handbacks"] == 0, "a waiting low request took the thread from the others"


def test_a_request_of_high_priority_goes_between_two_steps_of_a_read(nano):
    """It runs inside the reader's prompt: the hub lets the lock go for it and takes it back."""
    state, log = nano
    done = {}
    urgent = threading.Thread(target=lambda: done.update(high=request(state, 9, max_tokens=8, priority=1)))

    def on_read(chat):
        if log == [("read", 4)] * 2:
            urgent.start()
            wait_for(lambda: state.model_scheduler.foreground_pending(1))

    state.on_read = on_read
    done["reader"] = request(state, 4, max_tokens=8)
    urgent.join(90)
    assert done["reader"]["tokens"] == words(4, 8) and done["high"]["tokens"] == words(9, 8)
    assert [chat for _, chat in log] == [4] * 2 + [9] * 7 + [4] * 5
    assert not state.lock.locked()


@pytest.mark.parametrize("plan, says", [("big", "up to 16 write in turns"), ("small", "up to 2 write in turns")])
def test_the_server_says_how_many_chats_write(monkeypatch, plan, says):
    state, lines = _install_state(plan=plan, backend="nemochonk"), []
    for name, value in dict(kv_bytes_per_token_effective=40_000, aux_bytes_per_token=0, mtp_history_bytes_per_token=5_000,
                            fixed_cache_bytes=24 << 20).items():
        setattr(state.memory_plan, name, value)
    hub, off = _install(state, monkeypatch, lines)
    assert off is None and hub.lane == "nano_turns" and says in lines[-1], lines


def test_a_mac_that_reads_experts_from_the_ssd_answers_one_chat_after_the_other(monkeypatch):
    state, lines = _install_state(backend="nemochonk"), []
    state.runtime.model = SimpleNamespace(expert_stream=object())
    hub, off = _install(state, monkeypatch, lines)
    assert hub is None and "SSD" in off and "one at a time" in lines[-1], lines
