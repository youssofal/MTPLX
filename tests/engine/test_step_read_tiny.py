"""The support read made by the verify step itself, in the real loop.

A sampled round reads the top-k support of its verify rows right after the
forward. On the product's Flash-Next lane (the batched read) the four-row
verify step now makes that read itself and returns it with its other
outputs, so the round asks the GPU once. Here a tiny Flash-Next generates on
that lane three ways: with the read made the usual way (the switch takes the
step's read out), with the step's read on the compiled MLX path, and with it
on the native executor. Tokens and every round's verify logits must be the
same bit for bit, every four-row round must have been read by the step, and
nothing may have been given back or switched off.
"""

from __future__ import annotations

import os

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
    native_report,
    real_engine_available,
)
from test_e2e_verify_site import _LogitTap

import mtplx.graphbank as graphbank
from mtplx import demotions, fast_sampling
from mtplx.sampling import SamplerConfig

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
    # The product's Flash-Next lane: the batched read of all four rows, the
    # hidden rows evaluated later, the model's capture-commit.
    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "1")
    monkeypatch.setenv("MTPLX_LAZY_TARGET_DISTRIBUTIONS", "0")
    monkeypatch.setenv("MTPLX_DEFER_VERIFY_HIDDEN_EVAL", "1")
    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    monkeypatch.setitem(fast_sampling._STEP_READ, "verdict", None)
    monkeypatch.setitem(fast_sampling._STEP_READ, "checked", set())
    demotions.reset()
    yield
    demotions.reset()


def _reads(result) -> dict:
    return bank_report(result)["round_reads"]


def _usual(pack, monkeypatch, tap, **request):
    """The request with the step's read switched out: the read of 2.12.3."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "a,-verify_read")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    result = generate(pack, rt, monkeypatch, **request)
    reads = _reads(result)
    assert reads["target_reads_in_verify_step"] == 0, reads
    assert reads["target_reads_by_selection"] > 0, reads
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    monkeypatch.delenv("MTPLX_QWEN4_LAUNCH_CUTS")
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
def test_the_step_reads_its_own_support_and_changes_nothing(pack, monkeypatch, executor):
    tap = _LogitTap(monkeypatch)
    request = dict(sampler=NATIVE, max_tokens=96)
    reference, reference_rounds = _usual(pack, monkeypatch, tap, **request)

    if executor == "mlx":
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(pack, monkeypatch, executor="native" if executor == "native" else "stand_in")
    result = generate(pack, rt, monkeypatch, **request)
    rounds = tap.take()
    assert list(result.tokens) == list(reference.tokens)
    assert rounds == reference_rounds

    reads = _reads(result)
    usual = _reads(reference)
    # The same number of reads in all (the draft steps of this small pack
    # read by selection too), and the step made the read of every four-row
    # round (a request's last round can be shorter and reads the usual way).
    assert reads["target_reads_by_selection"] == usual["target_reads_by_selection"], (reads, usual)
    assert len(rounds) - 1 <= reads["target_reads_in_verify_step"] <= len(rounds), (reads, len(rounds))
    assert reads["target_reads_in_verify_step"] > 0, reads
    assert not reads["verify_step_reads_given_back"], reads
    assert reads["verify_step_read_off_reason"] is None, reads
    assert not reads["target_reads_sorted"], reads

    if executor == "native":
        report = native_report(result)
        assert report["native"] > 0 and not report["programs_refused"], report
        # The read's arrays are outputs of the program: every native round's
        # read was the step's.
        assert reads["target_reads_in_verify_step"] >= report["native"], (reads, report)


def test_greedy_and_a_switched_off_read_leave_the_step_alone(pack, monkeypatch):
    """Greedy has no support to read, and the switch takes the read out: the
    step is the one 2.12.3 traced (its key has no fifth element)."""

    assert fast_sampling.step_read_plan(GREEDY) is None
    assert fast_sampling.step_read_plan(NATIVE) == (20, 1.0, True)
    assert fast_sampling.step_read_plan(SamplerConfig(temperature=0.7, top_p=1.0, top_k=20)) == (20, 0.7, False)
    assert fast_sampling.step_read_plan(SamplerConfig(temperature=1.0, top_p=0.95, top_k=64)) is None
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "a,-verify_read")
    assert fast_sampling.step_read_plan(NATIVE) is None
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "0")
    assert fast_sampling.step_read_plan(NATIVE) is None
    monkeypatch.delenv("MTPLX_QWEN4_LAUNCH_CUTS")

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    result = generate(pack, rt, monkeypatch, sampler=GREEDY, max_tokens=24)
    assert _reads(result)["target_reads_in_verify_step"] == 0


def test_the_host_half_gives_back_what_it_cannot_serve():
    """Rows of another sampler, other logits, a non-finite value and a tie at
    the cut-off are the usual read's: None, counted, never a wrong support."""

    fast_sampling._STEP_READ["verdict"] = None
    plan = fast_sampling.step_read_plan(NATIVE)
    assert plan is not None
    mx.random.seed(5)
    logits = mx.random.normal((1, 4, 512)).astype(mx.bfloat16)
    arrays = fast_sampling.step_read(logits, plan)
    assert len(arrays) == 4
    mx.eval(*arrays)

    batch = fast_sampling.batched_distributions_from_step_read(arrays, plan, logits, NATIVE, 4)
    want = fast_sampling.batched_sparse_distributions_from_mlx_logits(logits, NATIVE)
    assert batch is not None
    assert np.array_equal(batch.token_ids, want.token_ids)
    assert batch.probs.tobytes() == want.probs.tobytes()
    # Fewer rows: the first rows of the same read.
    part = fast_sampling.batched_distributions_from_step_read(arrays, plan, logits, NATIVE, 2)
    assert np.array_equal(part.token_ids, want.token_ids[:2])
    assert part.probs.tobytes() == want.probs[:2].tobytes()

    other = SamplerConfig(temperature=0.7, top_p=0.95, top_k=20)
    assert fast_sampling.batched_distributions_from_step_read(arrays, plan, logits, other, 4) is None
    assert fast_sampling.batched_distributions_from_step_read(arrays[:3], plan, logits, NATIVE, 4) is None
    assert fast_sampling.batched_distributions_from_step_read(arrays, plan, logits, NATIVE, 5) is None

    # A row with more values at its cut-off than the reference's 4k superset
    # can prove: given back.
    tied = mx.zeros((1, 4, 512), dtype=mx.bfloat16)
    tied_arrays = fast_sampling.step_read(tied, plan)
    mx.eval(*tied_arrays)
    before = dict(fast_sampling._STEP_READ["declined"])
    assert fast_sampling.batched_distributions_from_step_read(tied_arrays, plan, tied, NATIVE, 4) is None
    after = fast_sampling._STEP_READ["declined"]
    assert after.get("cutoff_ties", 0) == before.get("cutoff_ties", 0) + 1


@pytest.mark.parametrize("executor", EXECUTORS)
def test_greedy_in_step_argmax_matches_reference_bit_for_bit(pack, monkeypatch, executor):
    """Greedy fixed-M4 verify computes argmax + finite guard inside the verify
    command buffer, matching the off-switch reference bit for bit and sealing
    cleanly on the native executor."""
    tap = _LogitTap(monkeypatch)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "a,-verify_read")
    rt_ref, _ = bind_runtime(pack, monkeypatch, executor="stand_in")
    reference = generate(pack, rt_ref, monkeypatch, sampler=GREEDY, max_tokens=64)
    reference_rounds = tap.take()
    assert bank_report(reference).get("greedy_argmax_in_verify_step", 0) == 0
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    monkeypatch.delenv("MTPLX_QWEN4_LAUNCH_CUTS")

    if executor == "mlx":
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _ = bind_runtime(
        pack, monkeypatch, executor="native" if executor == "native" else "stand_in"
    )
    result = generate(pack, rt, monkeypatch, sampler=GREEDY, max_tokens=64)
    rounds = tap.take()
    assert list(result.tokens) == list(reference.tokens)
    assert rounds == reference_rounds
    assert bank_report(result).get("greedy_argmax_in_verify_step", 0) > 0
    assert _reads(result)["target_reads_in_verify_step"] == 0
    if executor == "native":
        report = native_report(result)
        assert report["native"] > 0 and not report["programs_refused"], report


def test_greedy_step_read_flags_non_finite_rows():
    plan = fast_sampling.greedy_step_read_plan(GREEDY)
    assert plan == fast_sampling.GREEDY_STEP_READ_PLAN
    assert fast_sampling.greedy_step_read_plan(NATIVE) is None

    clean = mx.array([[[0.5, 2.0, -1.0], [3.0, 3.0, 1.0]]], dtype=mx.bfloat16)
    chosen, bad = fast_sampling.step_read(clean, plan)
    mx.eval(chosen, bad)
    assert chosen.tolist() == [1, 0]
    assert bad.tolist() == [False, False]

    nan_logits = mx.array([[[float("nan"), 1.0, 2.0]]], dtype=mx.float32)
    _, bad_nan = fast_sampling.step_read(nan_logits, plan)
    mx.eval(bad_nan)
    assert bad_nan.tolist() == [True]

    inf_logits = mx.array([[[float("inf"), 1.0, 2.0]]], dtype=mx.float32)
    _, bad_inf = fast_sampling.step_read(inf_logits, plan)
    mx.eval(bad_inf)
    assert bad_inf.tolist() == [True]
