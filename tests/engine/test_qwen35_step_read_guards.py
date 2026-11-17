"""A request with a steering guard configured makes no distribution read in its verify step.

While Loop Guard or Thinking Guard steers, a round reads its overlaid rows the
usual way, so a read made inside the verify step would be made and never
used. On the tiny Qwen3.5-MoE with the fixtures of
``test_qwen35_verify_site.py``: with Loop Guard configured the steps keep the
graph they had (no read in the step), and the answer is the one the request
gets with the step read off.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_qwen35_verify_site import (  # noqa: E402,F401 - fixtures by name
    EXECUTORS,
    _answer,
    _bank,
    _batched_read,
    _fresh_site,
    _lane,
    _reference,
    _RoundTap,
    runtime,
)

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU")


@gpu
@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_configured_guard_keeps_the_read_out_of_the_step(runtime, monkeypatch, executor):
    monkeypatch.setenv("MTPLX_LOOP_GUARD", "1")
    monkeypatch.setenv("MTPLX_LOOP_GUARD_MASK_TOOL_CALLS", "0")
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(runtime, monkeypatch, tap)
    _batched_read(monkeypatch)
    _fresh_site(runtime, monkeypatch, executor)
    on = _answer(runtime)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    assert _bank(on)["round_reads"]["target_reads_in_verify_step"] == 0
