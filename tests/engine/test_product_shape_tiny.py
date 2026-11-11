"""The tiny Flash-Next in the shape the product runs the real pack.

The other end-to-end files of this folder run a pack whose n-gram table is
all zeros and held on the device, with drafts from the serial reader. The
real pack is none of the three. Its table has values. It is read on the host
from a file and handed to the verify step as an input (the lane a request's
report names ``staged_sidecar`` with ``host_ledger`` inputs). Its drafts come
from the pipelined sampled chain. With a table of zeros no test can see
which rows a round read, and no test ran the engine, the lane's narrower
steps or a round's own draft depth together with the chain.

These tests put the tiny pack in the product's shape: a table with values,
read by the product's own host reader, the sampled chain, the batched read,
the model's capture-commit, the native executor. Tokens and the verify logits
of every round, whichever entry of the lane served it, must be the same bit
for bit with the engine on and off, and with a round's own draft depth
(``MTPLX_QWEN4_DRAFT_DEPTH_GATE``) on the lane's three-row step.

What this shape still is not: the real pack's kernels bound to the production
head geometry and its 4-bit table. (The n-gram layer's commit from its rows,
``qwen4_exp._PLE_COMMIT_FROM_ROWS``, changed the real pack's text on 11
November 2026 and still gives the whole-layer replay's tokens and logits on
this pack.)
"""

from __future__ import annotations

import hashlib
import os
import statistics

import mlx.core as mx
import numpy as np
import pytest
from e2e_tiny import (
    GREEDY,
    NATIVE,
    bank_report,
    bind_runtime,
    build_pack,
    generate,
    image_prompt,
    install_sampled_chain,
    native_report,
    real_engine_available,
)

import mtplx.graphbank as graphbank
from mtplx import demotions, fast_sampling

pytestmark = [
    pytest.mark.skipif(
        not mx.metal.is_available(),
        reason="bfloat16 expert gathers need the GPU; the CPU has no exact full-model lane",
    ),
    pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built"),
]

TABLES = ("zero", "device", "host")


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    built, restores = {}, []
    for table in TABLES:
        folder = tmp_path_factory.mktemp("ngram") if table == "host" else None
        smoke, model, rows, restore = build_pack(ngram=table, sidecar_dir=folder)
        built[table] = (smoke, model, rows, restore)
        restores.append(restore)
    yield built
    for restore in reversed(restores):
        restore()


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_NATIVE_ENGINE")) or name in {
            "MTPLX_COMPILED_VERIFY",
            "MTPLX_STATE_REBASE_EVERY",
            "MTPLX_FAMILY_CAPTURE_COMMIT",
            "MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",
            "MTPLX_DROP_EVENTS",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    # The product's Flash-Next lane: the batched read, the hidden rows
    # evaluated later, the model's capture-commit.
    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "1")
    monkeypatch.setenv("MTPLX_LAZY_TARGET_DISTRIBUTIONS", "0")
    monkeypatch.setenv("MTPLX_DEFER_VERIFY_HIDDEN_EVAL", "1")
    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "proven", set())
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", None)
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "recurring", set())
    monkeypatch.setitem(fast_sampling._STEP_READ, "verdict", None)
    monkeypatch.setitem(fast_sampling._STEP_READ, "checked", set())
    demotions.reset()
    yield
    demotions.reset()


class _RoundTap:
    """A hash of the verify logits and hidden of every round, in order,
    whichever of the lane's entries served it: the four-row step, the step at
    two or three rows, or the eager window."""

    ENTRIES = ("forward_fixed_m4", "replay_fixed_m4_narrow", "forward_ar_capture")

    def __init__(self, monkeypatch):
        self.rounds: list[str] = []
        self._inside = 0
        for name in self.ENTRIES:
            monkeypatch.setattr(graphbank.CompiledVerifyBank, name, self._tapped(name))

    def _tapped(self, name: str):
        real = getattr(graphbank.CompiledVerifyBank, name)
        tap = self

        def tapped(bank, *args, **kwargs):
            tap._inside += 1
            try:
                out = real(bank, *args, **kwargs)
            finally:
                tap._inside -= 1
            # (An entry that hands the round to another returns None, or is
            # the outer of two calls: the round is hashed once.)
            if out is not None and tap._inside == 0:
                arrays = [leaf for leaf in out[:2] if isinstance(leaf, mx.array)]
                mx.eval(*arrays)
                digest = hashlib.blake2b(digest_size=12)
                for array in arrays:
                    digest.update(np.asarray(array.astype(mx.float32)).tobytes())
                tap.rounds.append(digest.hexdigest())
            return out

        return tapped

    def take(self) -> list[str]:
        rounds, self.rounds = self.rounds, []
        return rounds


def _image_turn() -> dict:
    ids, table, delta = image_prompt()
    return dict(ids=ids, table=table, delta=delta)


# A text turn and a turn with an image in its prompt (the vision rows spliced
# in, M-RoPE positions): both take every path below.
TURNS = {"text": dict, "image": _image_turn}


def _serve(packs, ngram: str, monkeypatch, *, engine: bool = True, **request):
    """A runtime on the pack with that n-gram table, with the sampled chain,
    and one request.

    A sampled request drafts through the chain; a greedy one is the chain's
    to decline, as in the product, and drafts through the serial reader.
    """

    if not engine:
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(packs[ngram], monkeypatch, executor="native" if engine else "stand_in")
    install_sampled_chain(rt, monkeypatch)
    result = generate(packs[ngram], rt, monkeypatch, **request)
    if not engine:
        monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    status = result.stats.sampled_draft_chain_status
    if request.get("sampler", NATIVE) is GREEDY:
        assert status.startswith("declined:greedy"), status
    else:
        assert status == "installed" and result.stats.sampled_draft_chain_rounds > 0, status
    return rt, result


def _lane_of(result) -> tuple[str, str]:
    lane = bank_report(result)["fixed_m4"]
    return lane["aux_route"], lane["aux_inputs"]


def _narrow(result) -> dict:
    return bank_report(result).get("fixed_m4_narrow") or {"compiled": {}, "eager": {}, "traces": {}}


def test_the_table_read_on_the_host_is_the_products_lane_and_its_rows_reach_the_answer(
    packs, monkeypatch
):
    """The same table on the device and read on the host: two lanes, one
    answer, bit for bit. And a table of zeros gives another answer, so a round
    that read the wrong rows would show."""

    tap = _RoundTap(monkeypatch)
    request = dict(max_tokens=96)
    _rt, device = _serve(packs, "device", monkeypatch, engine=False, **request)
    device_rounds = tap.take()
    _rt, host = _serve(packs, "host", monkeypatch, engine=False, **request)
    host_rounds = tap.take()
    _rt, zero = _serve(packs, "zero", monkeypatch, engine=False, **request)

    assert _lane_of(device) == ("materialized", "device_history")
    assert _lane_of(zero) == ("materialized", "device_history")
    assert _lane_of(host) == ("staged_sidecar", "host_ledger")
    assert list(host.tokens) == list(device.tokens) and len(host.tokens) == 96
    assert host_rounds == device_rounds and len(host_rounds) > 8
    assert list(zero.tokens) != list(device.tokens)


@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
@pytest.mark.parametrize("turn", sorted(TURNS))
def test_engine_on_gives_the_tokens_and_logits_of_engine_off_in_the_products_shape(
    packs, monkeypatch, turn, sampler
):
    tap = _RoundTap(monkeypatch)
    request = dict(max_tokens=96, sampler=sampler, **TURNS[turn]())
    _rt, off = _serve(packs, "host", monkeypatch, engine=False, **request)
    off_rounds = tap.take()
    assert native_report(off)["native"] == 0

    rt, on = _serve(packs, "host", monkeypatch, **request)
    assert list(on.tokens) == list(off.tokens) and len(on.tokens) == 96
    assert tap.take() == off_rounds
    assert _lane_of(on) == ("staged_sidecar", "host_ledger")
    report = native_report(on)
    assert report["native"] > 0 and report["programs_refused"] == {}, report
    # Every round MLX served is one a new key owes.
    assert set(report["fallback"]) <= {
        "warming", "key_new", "recording", "sealing", "verifying", "request_start",
    }, report
    assert bank_report(on)["fallback_calls"] == 0

    # The next request of the runtime: native from its first rounds.
    again = generate(packs["host"], rt, monkeypatch, **request)
    assert list(again.tokens) == list(off.tokens)
    assert tap.take() == off_rounds
    later = native_report(again)
    assert later["native"] > 0 and not later["programs_refused"], later
    assert set(later["fallback"]) <= {"request_start"}, later


@pytest.mark.parametrize("turn", sorted(TURNS))
def test_a_rounds_own_draft_depth_on_the_products_lane_is_served_and_changes_nothing(
    packs, monkeypatch, turn
):
    """The depth gate, as an arm on the real pack runs it: the sampled chain
    stops some rounds at two drafts, those rounds verify three rows on the
    lane's step at that width, natively, with the table read on the host.
    Against the same request with the engine off and the three-row rounds on
    the eager window: same tokens, same logits every round."""

    request = dict(max_tokens=160, **TURNS[turn]())
    # A threshold that stops about half the rounds: the middle of what the
    # first draft's distribution looks like on this pack.
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_DEPTH_GATE", "observe")
    _rt, observed = _serve(packs, "host", monkeypatch, engine=False, **request)
    firsts = [
        float(event["drafts"][0]["top_probability"])
        for event in (observed.stats.events or [])
        if event.get("drafts") and "top_probability" in event["drafts"][0]
    ]
    assert len(firsts) > 16
    threshold = round(statistics.median(firsts), 6)
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_DEPTH_GATE", str(threshold))
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "proven", set())
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "recurring", set())
    demotions.reset()

    tap = _RoundTap(monkeypatch)
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", "the test's reference")
    _rt, reference = _serve(packs, "host", monkeypatch, engine=False, **request)
    reference_rounds = tap.take()
    assert not _narrow(reference)["compiled"]
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", None)
    demotions.reset()

    rt, result = _serve(packs, "host", monkeypatch, **request)
    assert list(result.tokens) == list(reference.tokens) and len(result.tokens) == 160
    assert tap.take() == reference_rounds

    gate = result.stats.sampled_draft_chain_gate
    assert gate["threshold"] == threshold
    assert 0 < gate["stopped_early"] < gate["rounds"], gate
    narrow = _narrow(result)
    assert narrow["compiled"].get("3", 0) > 0, narrow
    assert set(narrow["eager"]) <= {"width_new_to_request"}, narrow
    assert narrow["retired"] is None, narrow
    engine = native_report(result)
    assert engine["native"] > 0 and not engine["programs_refused"], engine

    # The next request: the three-row width is replayed from its first round.
    again = generate(packs["host"], rt, monkeypatch, **request)
    assert list(again.tokens) == list(reference.tokens)
    assert tap.take() == reference_rounds
    later = native_report(again)
    assert not later["programs_refused"], later
    assert set(later["fallback"]) <= {"request_start"}, later


@pytest.mark.parametrize("depth", [2, 1])
def test_a_draft_depth_below_three_with_the_chain_runs_the_lanes_narrower_step(
    packs, monkeypatch, depth
):
    """A draft depth of 2 or 1 with the sampled chain: every round verifies
    three or two rows, on the lane's step at that width, natively. Against the
    engine off and those rounds on the eager window: same tokens, same logits
    every round."""

    request = dict(max_tokens=128, speculative_depth=depth)
    tap = _RoundTap(monkeypatch)
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", "the test's reference")
    _rt, reference = _serve(packs, "host", monkeypatch, engine=False, **request)
    reference_rounds = tap.take()
    assert not _narrow(reference)["compiled"]
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", None)
    demotions.reset()

    _rt, result = _serve(packs, "host", monkeypatch, **request)
    assert list(result.tokens) == list(reference.tokens) and len(result.tokens) == 128
    assert tap.take() == reference_rounds and len(reference_rounds) > 16
    width = str(depth + 1)
    narrow = _narrow(result)
    assert narrow["compiled"].get(width, 0) > 16, narrow
    assert set(narrow["eager"]) <= {"width_new_to_request"}, narrow
    assert narrow["retired"] is None, narrow
    engine = native_report(result)
    assert engine["native"] > 0 and not engine["programs_refused"], engine
