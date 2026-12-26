"""Busy-session forking semantics for parallel clients without session ids (#94)."""

import threading
import time

import pytest

from mtplx.engine_session import (
    EngineSessionManager,
    _new_anon_session_id,
)


def test_prefix_receipt_belongs_to_the_request_even_after_another_resolution():
    manager = EngineSessionManager()
    anonymous = {}
    manager.resolve_session_id(prompt_ids=[1, 2, 3], diagnostic_out=anonymous)
    assert anonymous["prompt_len"] == 3
    explicit = {}
    manager.resolve_session_id(headers={"x-mtplx-session-id": "opencode"},
                               diagnostic_out=explicit)
    assert explicit == {}
    assert manager.last_prefix_diagnostic is None
    # The awaiting anonymous request keeps its own original evidence.
    manager.resolve_session_id(prompt_ids=[4, 5], diagnostic_out={})
    assert anonymous["prompt_len"] == 3


@pytest.mark.parametrize("source", ["longest_prefix", "vision_bank_prefix"])
def test_busy_implicit_session_forks_to_fresh_anonymous_session(source):
    manager = EngineSessionManager()
    shared = manager.get_or_create("anon-shared")
    assert shared.try_begin_generation()
    try:
        with manager.generation_slot(shared, source=source) as acquired:
            assert acquired.session_id != shared.session_id
            assert acquired.session_id.startswith("anon-")
            assert acquired.in_flight
        assert not acquired.in_flight
    finally:
        shared.end_generation()


def test_anonymous_text_child_cannot_take_an_idle_image_parent():
    from concurrent.futures import Future
    from types import SimpleNamespace
    from mtplx.vision.splice import vision_bank_key_ids

    manager = EngineSessionManager()
    parent = manager.get_or_create("anon-parent")
    shared = [1] * 7974
    splice = SimpleNamespace(image_pad_token_id=99, image_digests=(123,), pad_counts=(2,))
    keyed = vision_bank_key_ids(shared + [2, 99, 99, 3], splice)
    parent.commit(prompt_ids=keyed, generated_ids=[4], finish_reason="tool_calls")
    continuation = keyed + [4, 5]
    child = shared + [6] * 4200
    for pending in (False, True):
        if pending:
            parent.set_pending_postcommit(Future())
        diagnostic = {}
        branch, source = manager.resolve_session_id(prompt_ids=child, diagnostic_out=diagnostic)
        assert branch != parent.session_id and source == "new"
        assert diagnostic["matched_prefix_len"] == len(shared)
        with manager.generation_slot(manager.get_or_create(branch), source=source):
            assert manager.resolve_session_id(prompt_ids=continuation)[0] == parent.session_id
            with manager.generation_slot(parent, source="vision_bank_prefix") as acquired:
                assert acquired is parent
    assert parent.committed_token_ids == tuple(continuation[:-1])


def test_busy_pending_postcommit_source_also_forks():
    manager = EngineSessionManager()
    shared = manager.get_or_create("anon-shared")
    assert shared.try_begin_generation()
    try:
        with manager.generation_slot(
            shared, source="pending_postcommit_near_prefix"
        ) as acquired:
            assert acquired.session_id != shared.session_id
    finally:
        shared.end_generation()


def test_a_busy_named_session_forks_too():
    manager = EngineSessionManager()
    named = manager.get_or_create("user-42")
    assert named.try_begin_generation()
    try:
        with manager.generation_slot(named, source="header.x-mtplx-session-id") as acquired:
            assert acquired.session_id != "user-42" and acquired.in_flight
        assert not acquired.in_flight
    finally:
        named.end_generation()


def test_idle_session_is_acquired_directly_without_forking():
    manager = EngineSessionManager()
    shared = manager.get_or_create("anon-shared")

    with manager.generation_slot(shared, source="longest_prefix") as acquired:
        assert acquired is shared
        assert shared.in_flight
    assert not shared.in_flight


def test_parallel_prefix_matched_generations_all_complete():
    manager = EngineSessionManager()
    shared = manager.get_or_create("anon-shared")
    acquired_ids: list[str] = []
    errors: list[Exception] = []
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def worker() -> None:
        try:
            barrier.wait(timeout=5)
            with manager.generation_slot(shared, source="longest_prefix") as acquired:
                with lock:
                    acquired_ids.append(acquired.session_id)
                time.sleep(0.05)
        except Exception as error:  # pragma: no cover - failure detail
            with lock:
                errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    # The pre-fix behavior refused three of four.
    assert errors == []
    assert len(acquired_ids) == 4
    assert not shared.in_flight


def test_anonymous_session_ids_survive_burst_allocation():
    # The clock-derived scheme could collide inside one timer tick under
    # parallel bursts; random ids cannot.
    ids = {_new_anon_session_id() for _ in range(4096)}
    assert len(ids) == 4096
