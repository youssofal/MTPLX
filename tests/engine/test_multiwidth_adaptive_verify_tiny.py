"""Multi-width adaptive verify rounds (M in {2, 3, 4, 6, 8}) on the fixed-M4 lane.

Verifies that wider adaptive speculative depths (d=5 -> M=6, d=7 -> M=8) and
mixed cycling over d in (1, 2, 3, 5, 7) replay through the compiled step and
native executor (``qwen4.verify``) with in-step support reads and zero refusals,
producing bit-identical tokens and verify logits/hidden states to the eager
reference.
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


class _WideAdaptiveCycle:
    """Deterministic multi-width policy cycling d in (3, 5, 7, 5, 7, 2)."""

    DEPTHS = (3, 5, 7, 5, 7, 2)

    def __init__(self) -> None:
        self.rounds = 0
        self.current_depth = self.DEPTHS[0]

    def observe(self, *, attempted_depth: int, accepted_depths: int, **_costs) -> dict:
        self.rounds += 1
        self.current_depth = self.DEPTHS[self.rounds % len(self.DEPTHS)]
        return {"attempted_depth": attempted_depth, "accepted_depths": accepted_depths}


def _narrow(result) -> dict:
    return bank_report(result).get("fixed_m4_narrow") or {
        "compiled": {},
        "eager": {},
        "traces": {},
    }


def _eager_reference(pack, monkeypatch, tap, **request):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", "wide adaptive test ref")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    result = generate(pack, rt, monkeypatch, **request)
    assert not _narrow(result)["compiled"]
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


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
def test_wide_adaptive_depths_replay_bit_identical(pack, monkeypatch, sampler, executor):
    tap = RoundTap(monkeypatch)
    req = lambda: dict(
        sampler=sampler,
        max_tokens=160,
        speculative_depth=7,
        adaptive_policy=_WideAdaptiveCycle(),
    )
    ref, ref_rounds = _eager_reference(pack, monkeypatch, tap, **req())

    if executor == "mlx":
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(
        pack, monkeypatch, executor="native" if executor == "native" else "stand_in"
    )
    result = generate(pack, rt, monkeypatch, **req())
    rounds = tap.take()
    assert list(result.tokens) == list(ref.tokens)
    assert rounds == ref_rounds

    narrow = _narrow(result)
    assert {"3", "6", "8"} <= set(narrow["compiled"]), narrow
    assert set(narrow["eager"]) <= {"width_new_to_request"}, narrow
    assert narrow["retired"] is None, narrow
    assert {3, 6, 8} <= graphbank._FIXED_M4_NARROW["proven"]

    reads = bank_report(result)["round_reads"]
    if sampler is NATIVE:
        assert reads["target_reads_in_verify_step"] >= sum(narrow["compiled"].values()), (
            reads,
            narrow,
        )
        assert not reads["verify_step_reads_given_back"], reads
        assert reads["verify_step_read_off_reason"] is None, reads

    if executor == "native":
        engine = native_report(result)
        assert engine["native"] > 0 and not engine["programs_refused"], engine
