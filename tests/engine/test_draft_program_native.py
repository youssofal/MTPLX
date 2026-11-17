"""The compiled draft step (K12) on an image turn and on the native executor.

On the tiny Qwen3.5-MoE with the fixtures of ``test_qwen35_verify_site.py``:

* an image turn (the dense position route, the draft head aligned with the
  prompt) takes the draft program with the request's delta as an input; its
  checks against the eager draft step (the capacity view, class B on the draft
  side) pass: written rows bit for bit, logits and hidden within tolerance;
* with ``MTPLX_DRAFT_PROGRAM_NATIVE=1`` the program's site records the step,
  seals it, checks it bit for bit against the compiled MLX step at first use
  and then replays it, and the answer is the compiled MLX program's (native
  off), token for token, with the depth choice seeing the same metrics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_tiny import real_engine_available  # noqa: E402
from test_qwen35_verify_site import (  # noqa: E402,F401 - fixtures by name
    _answer,
    _bank,
    _EveryStep,
    _lane,
    _policy_answer,
    image_runtime,
    runtime,
)

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU")


@gpu
@pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built")
def test_the_draft_program_replays_on_the_native_executor(runtime, monkeypatch):
    from mtplx import draft_program

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    # The reference: the program served by MLX (native executor off), the
    # computation the native site records and replays.
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM", "1")
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM_HISTORY_STEP", "256")
    monkeypatch.setattr(draft_program, "RECHECK_STEPS", 16)
    monkeypatch.setattr(runtime, "_mtplx_draft_programs", None, raising=False)
    eager_policy = _EveryStep(3)
    eager = _policy_answer(runtime, eager_policy)
    reference_report = _bank(eager)["draft_program"]
    assert reference_report["steps"] > 0
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM_NATIVE", "1")
    # A program and a site of this test's own (the runtime is the module's).
    monkeypatch.setattr(runtime, "_mtplx_draft_programs", None, raising=False)
    monkeypatch.setattr(runtime, draft_program._SITE_ATTRIBUTE, None, raising=False)
    policy = _EveryStep(3)
    answer = _policy_answer(runtime, policy)
    report = _bank(answer)["draft_program"]
    native = report.get("native_engine") or {}
    print(f"\n[qwen35-site] native draft program: {report}")
    assert answer.tokens == eager.tokens
    assert policy.seen == eager_policy.seen
    assert report["admission"] == "admitted" and report["steps"] > 0
    assert "check_differs" not in report["eager_steps"]
    assert native.get("native", 0) > 0, native
    assert native.get("programs_refused") == {}, native


@gpu
def test_an_image_turn_takes_the_draft_program_with_its_delta(image_runtime, monkeypatch):
    from mtplx import draft_program

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM", "1")
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM_HISTORY_STEP", "256")
    monkeypatch.setenv("MTPLX_DRAFT_PROGRAM_MIN_HISTORY", "1000000")
    eager = _answer(image_runtime, image=True)
    monkeypatch.delenv("MTPLX_DRAFT_PROGRAM_MIN_HISTORY")
    monkeypatch.setattr(draft_program, "RECHECK_STEPS", 16)
    monkeypatch.setattr(image_runtime, "_mtplx_draft_programs", None, raising=False)
    answer = _answer(image_runtime, image=True)
    report = _bank(answer)["draft_program"]
    same = sum(1 for a, b in zip(answer.tokens, eager.tokens) if a == b)
    print(f"\n[qwen35-site] image draft program: {report}; tokens equal to the eager step's: {same} of {len(eager.tokens)}")
    assert report["admission"] == "admitted" and report["steps"] > 0 and report["checks"] >= 1
    assert "check_differs" not in report["eager_steps"]
    assert report["check_max_relative_process"] <= draft_program.CHECK_TOLERANCE
    assert len(answer.tokens) == len(eager.tokens)
