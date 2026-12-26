"""Inkling's checks proved on a stand-in chat before a chat needs them. No GPU, no model: a stand-in engine that
serves a step from its fourth call on."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.models.inkling.dflash2 import fast_verify


@pytest.fixture
def engine(monkeypatch):
    seen = SimpleNamespace(calls=Counter(), refused=(), drafts=0)

    class Verifier:
        native_rounds = w1_native_rounds = 0

        def __init__(self, rt):
            pass

        def verify_decode_state(self, tree, cache, *, capture_ids):
            assert capture_ids == (1, 2) and tree.width == len(tree.tokens)
            step = (cache, tree.width)
            seen.calls[step] += 1
            if seen.calls[step] >= 4 and step not in seen.refused:
                name = "native_rounds" if tree.width > 1 else "w1_native_rounds"
                setattr(self, name, getattr(self, name) + 1)
            return mx.zeros((1,)), [mx.zeros((1,))], None

    def draft(rt, taps):
        seen.drafts += 1
        return True

    monkeypatch.setattr(fast_verify, "FastTreeVerifier", Verifier)
    monkeypatch.setattr(fast_verify, "_prove_draft", draft)
    monkeypatch.setattr(fast_verify.engine_site, "_synthetic_cache", lambda rt, length, seed: length)
    seen.rt = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((300, 1)))),
        dflash2=SimpleNamespace(budget=SimpleNamespace(nax=True), capture_ids=[1, 2]))
    return seen


@pytest.mark.parametrize("nax, widths", [(True, (4, 8, 12, 16, 32)), (False, (4, 8, 32))])
@pytest.mark.parametrize("rows, lengths", [(0, (100,)), (4096, (100, 256, 1100, 3000)), (16384, (14336,))])
def test_every_step_a_chat_of_that_size_takes_is_proved(rows, lengths, nax, widths, engine):
    engine.rt.dflash2.budget.nax = nax
    assert fast_verify.prove(engine.rt, rows, lambda: False) is True
    if rows > 4096:  # the load proves the one-row step for the first capacity only
        widths = (1, *widths)
    assert engine.calls == {(length, width): 4 for length in lengths for width in widths}
    assert engine.drafts == (rows <= 4096)  # one program for chats of every length


def test_a_request_ends_it_at_once_and_what_is_live_stays_live(engine):
    left = iter([False] * 7)
    assert fast_verify.prove(engine.rt, 0, lambda: next(left, True)) is None
    assert sum(engine.calls.values()) == 6
    assert fast_verify.prove(engine.rt, 0, lambda: False) is True
    assert engine.calls[(100, 4)] == 5  # one call to see that it is live


def test_a_step_the_engine_refuses_is_said_and_does_not_hold_the_rest(engine):
    engine.refused = {(14336, 8)}
    assert fast_verify.prove(engine.rt, 16384, lambda: False) is False
    assert engine.calls[(14336, 8)] == fast_verify._WARM_TRIES and engine.calls[(14336, 16)] == 4
