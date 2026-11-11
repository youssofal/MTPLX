"""The recurrent layers' commit on the native executor, in the real loop.

A round that rejects a draft commits its kept rows by replaying each
recurrent layer's gated-delta update (``commit_verified_window``). With the
executor on, those replays are a program of their own (the commit site,
``mtplx/engine/commit_qwen4.py``). Here a tiny Flash-Next generates with the
engine off and on, sampled at the family's native settings and greedy: the
tokens and every round's verify logits must be the same bit for bit, the
commit site must have gone live and served, and nothing may be refused.
"""

from __future__ import annotations

import os

import mlx.core as mx
import pytest
from e2e_tiny import (
    GREEDY,
    NATIVE,
    bank_report,
    bind_runtime,
    build_pack,
    generate,
    native_report,
    real_engine_available,
)
from test_e2e_verify_site import _LogitTap

import mtplx.graphbank as graphbank
from mtplx import demotions
from mtplx.engine import commit_qwen4

pytestmark = [
    pytest.mark.skipif(
        not mx.metal.is_available(),
        reason="bfloat16 expert gathers need the GPU; the CPU has no exact full-model lane",
    ),
    pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built"),
]


# The first recurrent layer carries the n-gram embedding (the model commits
# that one itself); the two after it are the kind the commit site serves.
LAYERS = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]


@pytest.fixture(scope="module")
def pack():
    smoke, model, rows, restore = build_pack(LAYERS)
    yield smoke, model, rows, restore
    restore()


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_NATIVE_ENGINE")) or name in {
            "MTPLX_COMPILED_VERIFY",
            "MTPLX_STATE_REBASE_EVERY",
            "MTPLX_FAMILY_CAPTURE_COMMIT",
            "MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    # The lane the product runs Flash-Next on (its profile sets this): a
    # rejected window is committed by the model's capture-commit.
    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    demotions.reset()
    yield
    demotions.reset()


def _commit_site(rt):
    return commit_qwen4.commit_site(rt.model.language_model.model)


def _fresh_site(rt) -> None:
    """Each test starts with no commit program (the model outlives a test)."""

    model = rt.model.language_model.model
    if getattr(model, commit_qwen4._ATTRIBUTE, None) is not None:
        object.__setattr__(model, commit_qwen4._ATTRIBUTE, None)


@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
def test_commits_are_replayed_and_change_nothing(pack, monkeypatch, sampler):
    tap = _LogitTap(monkeypatch)
    request = dict(sampler=sampler, max_tokens=96)

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt_off, _site = bind_runtime(pack, monkeypatch, executor="native")
    _fresh_site(rt_off)
    reference = generate(pack, rt_off, monkeypatch, **request)
    reference_rounds = tap.take()
    off = _commit_site(rt_off)
    assert off.counters["native"] == 0 and set(off.counters["fallback"]) <= {"disabled"}
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")

    rt, _verify = bind_runtime(pack, monkeypatch, executor="native")
    _fresh_site(rt)
    result = generate(pack, rt, monkeypatch, **request)
    rounds = tap.take()
    assert list(result.tokens) == list(reference.tokens)
    assert rounds == reference_rounds

    site = _commit_site(rt)
    report = site.report()
    assert not report["programs_refused"], report
    assert report["programs_live"] >= 1, report
    assert report["native"] > 0, report
    # Every call that did not replay is one a new key owes (one warm call,
    # two recordings that agree, the sealing, the bit check).
    assert set(report["fallback"]) <= {
        "warming", "key_new", "recording", "sealing", "verifying", "request_start",
    }, report
    # The verify step still replays: its inputs are what the commit left.
    verify = native_report(result)
    assert verify["native"] > 0 and not verify["programs_refused"], verify
    # The request's own report carries its commits.
    mine = bank_report(result)["native_commit"]
    assert mine["site"] == "qwen4.commit" and mine["native"] == report["native"], mine

    # A second request on the same runtime: the commit programs are the
    # runtime's, so they serve from its first rejection.
    before = site.snapshot()
    again = generate(pack, rt, monkeypatch, **request)
    tap.take()
    assert list(again.tokens) == list(reference.tokens)
    second = site.report(since=before)
    assert second["native"] > 0, second
    assert not second["programs_refused"], second


def test_a_layer_without_its_conv_tail_is_the_models_to_commit(pack, monkeypatch):
    """A recurrent layer whose state before the verify has no convolution
    tail yet makes the model build that one from zeros: no program has that
    shape of call, so the model commits the window and the site is not asked."""

    rt, _verify = bind_runtime(pack, monkeypatch, executor="native")
    _fresh_site(rt)
    model = rt.model.language_model.model
    site = _commit_site(rt)
    calls = site.counters["calls"]
    made = []

    def replay(layer, rows, pre):
        made.append(layer)
        return (mx.zeros((1, 3, 4)), mx.zeros((1, 2, 2, 2)))

    rows = tuple(mx.zeros((1, 4, 4)) for _ in range(6))
    out = commit_qwen4.commit_recurrent(
        model, [("layer", rows, [None, mx.zeros((1, 2, 2, 2))])], replay,
        keep_tokens=1, verified_tokens=4,
    )
    assert made == ["layer"] and len(out) == 1
    assert site.counters["calls"] == calls
