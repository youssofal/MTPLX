"""Decoded and prefill state goes when its last reference does.

A helper that walks a tree of arrays with a closure that calls itself is a
reference cycle: the closure holds itself and whatever list it fills, so
every array it collected stays alive until Python's cyclic collector runs.
On 2026-10-01 the SSD decoder's walker kept a rejected 4.17 GB candidate
active through the cold prefill after it (the review of 425ffc58). These
tests run with the collector off: only reference counting may free them.
"""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import mlx.core as mx
import pytest

import mtplx.cache_bank.codec as codec
import mtplx.generation as generation
import mtplx.server.openai as server
import mtplx.session_bank as session_bank
from mtplx.cache_bank.chat_save import in_host_memory
from mtplx.cache_state import CacheSnapshot
from tests.test_mtp_final_state_covers_committed_tokens import COMMON, GREEDY, PROMPT, _runtime, _ScriptedModel


class _Leaf:
    """Stands in for an mx.array: weak-referenceable, holds nothing."""


@pytest.fixture
def no_cyclic_collector():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _payload(leaf):
    return SimpleNamespace(
        cache_snapshot=CacheSnapshot(states=([leaf],), meta_states=(None,)),
        logits={"rows": leaf},
        hidden=None,
        mtp_history_snapshot=None,
        gdn_boundaries=(),
    )


def test_a_rejected_decode_is_freed_without_a_collection(monkeypatch, no_cyclic_collector):
    evaluated = []
    monkeypatch.setattr(
        codec, "mx", SimpleNamespace(array=_Leaf, eval=lambda *a: evaluated.append(len(a)))
    )

    def decode_then_reject():
        leaf = _Leaf()
        codec._eval_decoded_arrays(_payload(leaf))
        return weakref.ref(leaf)

    ref = decode_then_reject()
    assert evaluated == [2]
    assert ref() is None


def test_a_decode_that_fails_to_evaluate_is_freed_with_its_error(monkeypatch, no_cyclic_collector):
    def refuse(*arrays):
        raise RuntimeError("[metal::malloc] Unable to allocate")

    monkeypatch.setattr(codec, "mx", SimpleNamespace(array=_Leaf, eval=refuse))

    def decode():
        leaf = _Leaf()
        ref = weakref.ref(leaf)
        try:
            codec._eval_decoded_arrays(_payload(leaf))
        except RuntimeError:
            pass
        return ref

    assert decode()() is None


def test_the_prefill_midloop_walk_is_freed_without_a_collection(monkeypatch, no_cyclic_collector):
    import mtplx.models.qwen4_exp as qwen4

    class _Recurrent:
        def __init__(self, leaf):
            self.cache = [leaf, [leaf]]

    monkeypatch.setattr(qwen4, "mx", SimpleNamespace(array=_Leaf))
    monkeypatch.setattr(qwen4, "ArraysCache", _Recurrent)

    def name_then_replace():
        leaf = _Leaf()
        entry = _Recurrent(leaf)
        found = qwen4._midloop_state_arrays([entry, object()])
        assert found == [leaf, leaf]
        # The next chunk's states replace this one's on the cache entry.
        entry.cache = []
        return weakref.ref(leaf)

    assert name_then_replace()() is None


@pytest.mark.parametrize("stop_index", [len(PROMPT) + 3, 1000])
def test_the_draft_history_of_an_answer_is_freed_with_it(no_cyclic_collector, stop_index):
    """Two functions of the answer's loop called each other: 72 MB of every 26,000-token chat on the tiny pack stayed
    after the chat had left memory (tests/engine/test_sessionless_lease_tiny.py), and on a real pack its draft
    layers' whole history."""

    model, histories = _ScriptedModel(stop_index, omniscient_draft=True), []
    make = model.make_mtp_cache

    def remember():
        histories.append(make())
        return histories[-1]

    model.make_mtp_cache = remember
    out = generation.generate_mtpk(
        _runtime(model), PROMPT, max_tokens=8, sampler=GREEDY, speculative_depth=2, seed=1, **COMMON
    )
    assert out.final_state.final_committed_mtp_cache in histories
    alive = [weakref.ref(layer) for history in histories for layer in history]
    histories.clear()
    del out
    assert [ref() for ref in alive] == [None] * len(alive)


def test_a_copy_for_the_ssd_is_freed_with_its_last_reader(no_cyclic_collector):
    """The writer takes a part of up to 256 MB piece by piece, so that each is gone once it is written."""

    part = in_host_memory({"keys": mx.ones((4, 8)), "values": (mx.zeros((4, 8)), [mx.ones((2,))])})
    alive = [weakref.ref(tensor.bits) for tensor in (part["keys"], part["values"][0], part["values"][1][0])]
    part.pop("keys")
    assert [ref() is None for ref in alive] == [True, False, False]
    del part
    assert [ref() is None for ref in alive] == [True, True, True]


@pytest.mark.parametrize(
    "evaluate, holder",
    [
        (generation._eval_snapshot_leaves, lambda leaf: CacheSnapshot(states=([leaf, None],), meta_states=(None,))),
        (server._eval_cache_mlx_leaves, lambda leaf: [SimpleNamespace(state=(leaf, {"rows": leaf})), None]),
    ],
)
def test_evaluated_state_is_freed_with_its_owner(monkeypatch, no_cyclic_collector, evaluate, holder):
    """A second owner of an attention buffer also makes the next write into it copy the whole buffer."""

    evaluated = []
    for module in (session_bank, generation):
        monkeypatch.setattr(module, "mx", SimpleNamespace(array=_Leaf, eval=lambda *a: evaluated.append(len(a))))
    monkeypatch.setattr(mx, "eval", lambda *a: evaluated.append(len(a)))
    leaf = _Leaf()
    alive = weakref.ref(leaf)
    evaluate(holder(leaf))
    del leaf
    assert evaluated and alive() is None
