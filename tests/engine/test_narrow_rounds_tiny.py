"""Verify rounds of two and three rows on the lane, in the real loop.

A round verifies the primary and the drafts it kept: four rows at draft depth
3. A round that kept fewer (a depth chosen for the round, a draft depth of 1
or 2) verifies two or three rows. The lane replays its verify step at that
width, on the compiled MLX path and on the native executor, from a width's
third round of a request. Here a tiny Flash-Next generates with rounds of
every width, three ways: the eager short window those rounds ran before (the
engine off and the widths retired), the compiled step, and the native
executor. Tokens and every round's verify logits must be the same bit for
bit, the narrow rounds must have been served, and nothing may be refused.
"""

from __future__ import annotations

import os

import mlx.core as mx
import pytest
from e2e_tiny import (
    GREEDY,
    NATIVE,
    RoundTap,
    bank_report,
    bind_runtime,
    build_pack,
    generate,
    native_report,
    real_engine_available,
)

import mtplx.graphbank as graphbank
from mtplx import demotions, fast_sampling

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="bfloat16 expert gathers need the GPU; the CPU has no exact full-model lane",
)


@pytest.fixture(scope="module")
def pack():
    smoke, model, rows, restore = build_pack()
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


class _Cycle:
    """A depth for each round, in turn: 1, 2, 3, 3, 2, ... (the loop's own
    policy interface, with nothing learned)."""

    DEPTHS = (1, 2, 3, 3, 2)

    def __init__(self) -> None:
        self.rounds = 0
        self.current_depth = self.DEPTHS[0]

    def observe(self, *, attempted_depth: int, accepted_depths: int, **_costs) -> dict:
        self.rounds += 1
        self.current_depth = self.DEPTHS[self.rounds % len(self.DEPTHS)]
        return {"attempted_depth": attempted_depth, "accepted_depths": accepted_depths}


def _narrow(result) -> dict:
    return bank_report(result).get("fixed_m4_narrow") or {"compiled": {}, "eager": {}, "traces": {}}


def _eager_reference(pack, monkeypatch, tap, **request):
    """The request with every narrow round on the eager short window."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", "the test's reference")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    result = generate(pack, rt, monkeypatch, **request)
    narrow = _narrow(result)
    assert not narrow["compiled"], narrow
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", None)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    demotions.reset()
    return result, tap.take()


EXECUTORS = [
    "mlx",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not real_engine_available(), reason="the compiled executor is not built"
        ),
    ),
]

REQUESTS = {
    "a_depth_for_each_round": lambda: dict(speculative_depth=3, adaptive_policy=_Cycle()),
    "draft_depth_two": lambda: dict(speculative_depth=2),
    "draft_depth_one": lambda: dict(speculative_depth=1),
}


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
@pytest.mark.parametrize("shape", sorted(REQUESTS))
def test_narrow_rounds_are_served_and_change_nothing(pack, monkeypatch, shape, sampler, executor):
    tap = RoundTap(monkeypatch)
    base = dict(sampler=sampler, max_tokens=160)
    reference, reference_rounds = _eager_reference(
        pack, monkeypatch, tap, **base, **REQUESTS[shape]()
    )

    if executor == "mlx":
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(pack, monkeypatch, executor="native" if executor == "native" else "stand_in")
    result = generate(pack, rt, monkeypatch, **base, **REQUESTS[shape]())
    rounds = tap.take()
    assert list(result.tokens) == list(reference.tokens)
    assert rounds == reference_rounds

    narrow = _narrow(result)
    widths = {"a_depth_for_each_round": {"2", "3"}, "draft_depth_two": {"3"}, "draft_depth_one": {"2"}}[shape]
    assert set(narrow["compiled"]) >= widths, narrow
    # A width's first two rounds of the request, and nothing else, ran eager.
    assert set(narrow["eager"]) <= {"width_new_to_request"}, narrow
    assert narrow["eager"].get("width_new_to_request", 0) <= 2 * len(graphbank._FIXED_M4_NARROW_WIDTHS), narrow
    assert narrow["retired"] is None, narrow
    assert sum(narrow["compiled"].values()) > 8, narrow
    assert graphbank._FIXED_M4_NARROW["proven"] >= {int(width) for width in widths}

    report = bank_report(result)
    reads = report["round_reads"]
    if sampler is NATIVE:
        # The narrow rounds read their own support as the four-row step does.
        assert reads["target_reads_in_verify_step"] >= sum(narrow["compiled"].values()), (reads, narrow)
        assert not reads["verify_step_reads_given_back"], reads
        assert reads["verify_step_read_off_reason"] is None, reads

    if executor == "native":
        engine = native_report(result)
        assert engine["native"] > 0 and not engine["programs_refused"], engine

    # The next request of the process: the widths this one came back to are
    # replayed from their first round, and the answer is still the eager one.
    assert graphbank._FIXED_M4_NARROW["recurring"] >= {int(width) for width in widths}
    again = generate(pack, rt, monkeypatch, **base, **REQUESTS[shape]())
    assert list(again.tokens) == list(reference.tokens)
    assert tap.take() == reference_rounds
    later = _narrow(again)
    for width in widths:
        # The two rounds the first request ran eager are replayed now.
        assert later["compiled"][width] == narrow["compiled"][width] + 2, (later, narrow)
    # (A width the request meets once, its short last round, is still eager.)
    assert set(later["eager"]) <= {"width_new_to_request"}, later
    assert later["eager"].get("width_new_to_request", 0) <= 1, later
    if executor == "native":
        # No new key for a width the site has: the request is native from its
        # first rounds (every call that is not is one the request's start owes).
        engine = native_report(again)
        assert not engine["programs_refused"], engine
        assert set(engine["fallback"]) <= {"request_start"}, engine


def test_a_trace_that_raises_retires_the_narrow_rounds_and_the_request_goes_on(pack, monkeypatch):
    """A width whose program cannot be traced: one line, one ledger entry, the
    round and every later narrow round on the eager forward, same output."""

    tap = RoundTap(monkeypatch)
    request = dict(sampler=NATIVE, max_tokens=96, speculative_depth=3)
    reference, reference_rounds = _eager_reference(
        pack, monkeypatch, tap, **request, adaptive_policy=_Cycle()
    )

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")

    def refuse(self, *args, **kwargs):
        raise RuntimeError("this width cannot be traced here")

    monkeypatch.setattr(graphbank.CompiledVerifyBank, "_trace_fixed_m4_copy_window", refuse)
    result = generate(pack, rt, monkeypatch, **request, adaptive_policy=_Cycle())
    assert list(result.tokens) == list(reference.tokens)
    assert tap.take() == reference_rounds
    narrow = _narrow(result)
    assert not narrow["compiled"], narrow
    assert narrow["eager"].get("narrow_rounds_retired", 0) >= 1, narrow
    assert graphbank.fixed_m4_narrow_retired_reason().startswith("RuntimeError")
    assert demotions.counts()["fixed_m4_narrow_retired"] == 1
    # The four-row lane is untouched.
    assert graphbank.fixed_m4_lane_retired_reason() is None


@pytest.mark.parametrize("depth", [2, 1])
def test_the_rollback_switch_keeps_those_rounds_on_the_eager_window(pack, monkeypatch, depth):
    """``MTPLX_QWEN4_FIXED_M4_NARROW=0``: no narrow program is traced or
    replayed, every such round is counted, and the answer is the one the
    narrower steps give, round for round."""

    tap = RoundTap(monkeypatch)
    request = dict(sampler=NATIVE, max_tokens=96, speculative_depth=depth)
    rt, _site = bind_runtime(pack, monkeypatch, executor="native" if real_engine_available() else "stand_in")
    on = generate(pack, rt, monkeypatch, **request)
    on_rounds = tap.take()
    assert _narrow(on)["compiled"].get(str(depth + 1), 0) > 8

    assert graphbank.fixed_m4_narrow_enabled()
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_NARROW", "0")
    assert not graphbank.fixed_m4_narrow_enabled()
    rt, _site = bind_runtime(pack, monkeypatch, executor="native" if real_engine_available() else "stand_in")
    off = generate(pack, rt, monkeypatch, **request)
    assert list(off.tokens) == list(on.tokens)
    assert tap.take() == on_rounds
    narrow = _narrow(off)
    assert not narrow["compiled"] and not narrow["traces"], narrow
    assert set(narrow["eager"]) == {"switched_off"} and narrow["eager"]["switched_off"] > 8, narrow
    assert narrow["retired"] is None and not demotions.counts().get("fixed_m4_narrow_retired")


def test_one_short_last_round_never_pays_for_a_trace(pack, monkeypatch):
    """Draft depth 3 and a token limit that leaves one short round at the end:
    it runs the eager short window, counted, and no narrow program is traced."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    seen = []
    for limit in range(40, 46):
        result = generate(pack, rt, monkeypatch, sampler=NATIVE, max_tokens=limit)
        narrow = _narrow(result)
        assert not narrow["compiled"] and not narrow["traces"], narrow
        seen.append(sum(narrow["eager"].values()))
    assert any(seen), "no request of the six ended on a short round"
    assert not graphbank._FIXED_M4_NARROW["proven"]
    assert not graphbank._FIXED_M4_NARROW["recurring"]
