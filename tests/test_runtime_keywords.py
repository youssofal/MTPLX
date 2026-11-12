"""The draft entry points ask a function for its keywords once, not before every draft step.

``mtplx.runtime._keywords`` answers what ``inspect.signature`` answers for
the two questions ``draft_mtp`` and ``update_mtp_cache`` ask (does the
backend take this keyword, does it take ``**kwargs``), and builds the
signature once per function.
"""

from __future__ import annotations

import functools
import inspect

import pytest

from mtplx import runtime


class _Backend:
    def plain(self, hidden_states, next_token_ids, mtp_cache=None, mtp_depth=None):
        return hidden_states

    def open_ended(self, hidden_states, next_token_ids, **kwargs):
        return hidden_states

    def narrow(self, hidden_states, next_token_ids, *, mtp_cache=None):
        return hidden_states


def _reference(fn):
    params = inspect.signature(fn).parameters
    return frozenset(params), any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


@pytest.mark.parametrize("name", ["plain", "open_ended", "narrow"])
def test_the_answer_is_the_signatures(name):
    backend = _Backend()
    names, accepts = runtime._keywords(getattr(backend, name))
    assert (names, accepts) == _reference(getattr(backend, name))
    assert ("mtp_depth" in names) == (name == "plain")
    assert accepts == (name == "open_ended")
    assert "self" not in names


def test_the_signature_is_built_once_per_function(monkeypatch):
    class Fresh:
        def forward(self, hidden_states, next_token_ids, mtp_depth=None):
            return hidden_states

    calls = []
    real = inspect.signature
    monkeypatch.setattr(runtime.py_inspect, "signature", lambda fn: calls.append(fn) or real(fn))
    first, second = Fresh(), Fresh()
    for owner in (first, second, first):
        assert "mtp_depth" in runtime._keywords(owner.forward)[0]
    assert len(calls) == 1


def test_a_replaced_function_is_asked_again():
    class Model:
        def mtp_forward(self, hidden_states, next_token_ids, mtp_depth=None):
            return hidden_states

    model = Model()
    assert "mtp_depth" in runtime._keywords(model.mtp_forward)[0]
    Model.mtp_forward = lambda self, hidden_states, next_token_ids, **kwargs: hidden_states
    names, accepts = runtime._keywords(model.mtp_forward)
    assert "mtp_depth" not in names and accepts


def test_callables_that_cannot_be_remembered_are_still_answered():
    partial = functools.partial(_Backend().plain, 1)
    assert runtime._keywords(partial) == _reference(partial)

    class Slotted:
        __slots__ = ()

        def __call__(self, hidden_states, **kwargs):
            return hidden_states

    names, accepts = runtime._keywords(Slotted())
    assert accepts and "hidden_states" in names
    assert runtime._keywords(len) in ((frozenset({"obj"}), False), (frozenset(), False))
