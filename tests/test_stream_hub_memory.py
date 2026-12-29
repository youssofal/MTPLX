"""What the stream hub lets go of once a request is over, without waiting for Python's collector."""

from __future__ import annotations

import gc
import weakref

import pytest

from mtplx.server import openai
from mtplx.server.inkling_streams import StreamFinish, StreamRound, current_job
from tests.test_inkling_streams_hub import FakeEngine, FakeStream, make_hub, scheduler  # noqa: F401 - a fixture
from tests.test_inkling_streams_server import wait_for
from tests.test_nemochonk_turns_server import nano  # noqa: F401 - a fixture


class Caches:
    """Stands in for the arrays an answer holds."""


@pytest.fixture(autouse=True)
def no_collector():
    was_on = gc.isenabled()
    gc.disable()
    yield
    if was_on:
        gc.enable()


def test_a_finished_request_lets_go_of_what_its_reserve_held(scheduler):  # noqa: F811
    hub = make_hub(scheduler, FakeEngine())
    jobs, held = [], []

    def answer():
        caches, stream = Caches(), FakeStream("a", 2)
        held.append(weakref.ref(caches))
        jobs.append(current_job())
        jobs[0].reserve = lambda: 0 if caches is None else 10
        while not stream.done:
            yield StreamRound(stream)
        yield StreamFinish(stream)
        return "done"

    assert hub.submit(answer, request_id="a").result(5) == "done"
    wait_for(lambda: held[0]() is None, timeout=2.0)


def test_a_failed_request_lets_go_once_its_error_is_dropped(scheduler):  # noqa: F811
    hub = make_hub(scheduler, FakeEngine())
    held = []

    def answer():
        caches = Caches()
        held.append(weakref.ref(caches))
        yield StreamRound(FakeStream("a", 2))
        raise ValueError("broke off")

    error = hub.submit(answer, request_id="a").exception(5)
    assert isinstance(error, ValueError) and error.__traceback__ is not None
    assert held[0]() is not None, "whoever has the error can still look into its frames"
    del error
    wait_for(lambda: held[0]() is None, timeout=2.0)


@pytest.mark.parametrize("seed, outcome", [(7, type(None)), (13, FloatingPointError)], ids=["finished", "failed"])
def test_a_nano_chat_is_freed_once_it_is_over(nano, monkeypatch, seed, outcome):  # noqa: F811
    state, _log = nano
    chats = []

    class Chat(openai._NanoChat):
        def __init__(self, *args):
            super().__init__(*args)
            chats.append(weakref.ref(self))

    monkeypatch.setattr(openai, "_NanoChat", Chat)
    kwargs = {"seed": seed, "max_tokens": 24, "token_callback": lambda tokens: None}
    error = state.inkling_streams.submit(
        lambda: openai._nano_turn_steps(state, list(range(1, 11)), kwargs, written=lambda: 0), request_id="nano",
    ).exception(5)
    assert isinstance(error, outcome)
    del error
    wait_for(lambda: chats[0]() is None, timeout=2.0)
