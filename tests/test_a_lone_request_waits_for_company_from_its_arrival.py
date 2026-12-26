"""The 8 ms in which a lone request waits for a second one count from its arrival.

A long chat is read and tokenized for 20 ms before it gets to the gate; it then waited 8 ms more, every
turn. In six days of request logs 2,148 requests stood there alone, and in 4 of them somebody came.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mtplx.server import openai as oa
from mtplx.server import request_spans

ADAPTER = SimpleNamespace(max_lanes=4, scheduler=SimpleNamespace(has_pending_work=lambda: False))


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "300")
    gate = oa._Qwen4ConcurrencyGate()
    gate.waits = []
    wait = gate._cond.wait
    gate._cond.wait = lambda timeout: gate.waits.append(timeout) or wait(timeout)
    return gate


def _request(age_s):
    now = time.perf_counter()
    request_spans.open_clock("r1", arrival=now - age_s, handler_start=now)
    return {"request_observability": {"request_id": "r1"}}


def test_a_request_older_than_the_window_waits_only_for_who_is_not_counted_yet(gate):
    """The server's loop counts nobody while it tokenizes a request. Agents that start together come right then."""
    state = SimpleNamespace(_http_active_generation_requests=1)
    assert gate.enter_if_concurrent(state, ADAPTER, _request(age_s=0.4)) is False
    assert gate.waits == [0.002] and gate.waiting == 0
    wait = gate._cond.wait
    gate._cond.wait = lambda timeout: setattr(state, "_http_active_generation_requests", 2) or wait(timeout)
    assert gate.enter_if_concurrent(state, ADAPTER, _request(age_s=0.4)) is True


def test_a_new_request_waits_for_the_rest_of_it_and_finds_its_company(gate):
    state = SimpleNamespace(_http_active_generation_requests=1)
    assert gate.enter_if_concurrent(state, ADAPTER, _request(age_s=0.1)) is False
    assert 0 < gate.waits[0] <= 0.2

    second = threading.Timer(0.02, gate.enter_solo)
    second.start()
    assert gate.enter_if_concurrent(state, ADAPTER, _request(age_s=0.0)) is True
    second.join()


def test_who_came_meanwhile_is_company_at_any_age(gate):
    state = SimpleNamespace(_http_active_generation_requests=2)
    assert gate.enter_if_concurrent(state, ADAPTER, _request(age_s=0.4)) is True


def test_a_title_request_that_passes_by_is_still_waited_for(gate):
    """It is counted at first. Without the whole wait the chat would leave its own lane for it."""
    state = SimpleNamespace(_http_active_generation_requests=2)
    done = threading.Timer(0.02, lambda: setattr(state, "_http_active_generation_requests", 1))
    done.start()
    assert gate.enter_if_concurrent(state, ADAPTER, _request(age_s=0.4)) is False
    assert gate.waits == [0.3]
    done.join()
