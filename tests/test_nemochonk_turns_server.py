# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano chats in turns, through the server's real request body, on a generator that stands in for the model."""

import threading
import time
from types import SimpleNamespace

import pytest

from mtplx import generation
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.server import openai
from mtplx.server.inkling_streams import StreamHub
from tests.test_inkling_streams_server import _install, _install_state, concurrently, request, token_for, wait_for
from tests.test_server_openai import _fake_streaming_session_state


@pytest.fixture
def nano(monkeypatch):
    state = _fake_streaming_session_state()
    state.draft_sampler = None
    state.requests_completed = 0
    state.runtime.backend_id = "nemochonk"
    state.model_scheduler = ModelWorkScheduler(name="test-turns", idle_grace_s=0.0)
    log = []  # who wrote a round, in order; "read" steps carry their chat too

    def in_turns(runtime, prompt_ids, *, others_wait, **kwargs):
        chat, tokens = int(kwargs["seed"]), []
        for start in range(0, len(prompt_ids), 4):
            log.append(("read", chat))
            generation._prefill_boundary()
        while len(tokens) < kwargs["max_tokens"]:
            if not tokens or others_wait():
                yield
            if chat == 13 and len(tokens) >= 4:
                raise FloatingPointError("non-finite logits row")
            log.append(("write", chat))
            time.sleep(0.001)
            new = [token_for(chat, len(prompt_ids) + len(tokens) + i) for i in range(2)]
            tokens += new
            kwargs["token_callback"](new)
        stats = {"prompt_eval_time_s": 0.001, "cache_restore_time_s": 0.0, "generated_tokens": len(tokens), "elapsed_s": 0.01, "tok_s": 100.0}
        return SimpleNamespace(tokens=tokens, text="".join(map(chr, tokens)), final_state=None, finish_reason="length",
                               stats=SimpleNamespace(to_dict=lambda: dict(stats)))

    monkeypatch.setattr(generation, "generate_mtpk_in_turns", in_turns)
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


def test_a_request_of_higher_priority_gets_the_lock_during_a_read(nano):
    """It runs inside the reader's prompt; the hub lets the lock go for it and takes it back."""
    state, log = nano
    seen = []

    def urgent():
        with state.lock:
            seen.append(len(log))

    submit = state.model_scheduler.submit_foreground
    read = generation._prefill_boundary

    def boundary(elapsed_s=0.0):
        if not seen and len(log) == 2:
            submit(urgent, batch_key="test.urgent", priority=1)
            state.model_scheduler.yield_to_higher_priority()
        read(elapsed_s)

    generation._prefill_boundary = boundary
    try:
        assert request(state, 4, max_tokens=8)["tokens"] == words(4, 8)
    finally:
        generation._prefill_boundary = read
    assert seen == [2] and not state.lock.locked()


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
