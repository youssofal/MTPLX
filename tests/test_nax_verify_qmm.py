"""Tests for clean-room M5 NAX Q4 verify projections and S-Mode isolation."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx.block_draft.model import BlockProposal
from mtplx.block_draft.serve_loop import (
    _chain_step_confidences,
    _choose_dynamic_verify_width,
    _expected_tokens_for_width,
)
from mtplx.kernels.nax_verify_qmm import (
    nax_q4_matmul,
    nax_q4_supported,
    nax_verify_enabled,
    smode_nax_verify_active,
    smode_nax_verify_scope,
    smode_verify_q4_linear,
)


def test_smode_nax_verify_scope_isolation() -> None:
    assert smode_nax_verify_active() is False
    with smode_nax_verify_scope(True):
        assert smode_nax_verify_active() is True
        with smode_nax_verify_scope(False):
            assert smode_nax_verify_active() is False
        assert smode_nax_verify_active() is True
    assert smode_nax_verify_active() is False


def test_nax_q4_supported_bounds() -> None:
    w, s, b = mx.quantize(mx.zeros((2048, 2048), dtype=mx.bfloat16), group_size=64, bits=4)
    x1 = mx.zeros((1, 2048), dtype=mx.bfloat16)
    x2 = mx.zeros((2, 2048), dtype=mx.bfloat16)
    x4 = mx.zeros((4, 2048), dtype=mx.bfloat16)
    x8 = mx.zeros((8, 2048), dtype=mx.bfloat16)
    x16 = mx.zeros((16, 2048), dtype=mx.bfloat16)
    # Default min_n=8192 declines N=2048 so narrow shapes route to faster 4-bit qmv_wide.
    assert nax_q4_supported(x8, w, s, b, group_size=64, bits=4) is False
    # M=1 is below MIN_NAX_ROWS=2 even when N is wide; M=2..16 are supported on NAX GPUs.
    w_wide, s_wide, b_wide = mx.quantize(mx.zeros((8192, 2048), dtype=mx.bfloat16), group_size=64, bits=4)
    assert nax_q4_supported(x1, w_wide, s_wide, b_wide, group_size=64, bits=4) is False
    if nax_verify_enabled():
        for x_ok in (x2, x4, x8, x16):
            assert nax_q4_supported(x_ok, w_wide, s_wide, b_wide, group_size=64, bits=4) is True


@pytest.mark.skipif(not nax_verify_enabled(), reason="Apple M5+ NAX GPU required")
@pytest.mark.parametrize("rows", [5, 7, 8, 12])
@pytest.mark.parametrize("group_size", [32, 64])
def test_nax_q4_matmul_accuracy(rows: int, group_size: int) -> None:
    k, n = 2048, 8192
    x = (mx.random.normal((1, rows, k), key=mx.random.key(10 + rows)) * 0.25).astype(mx.bfloat16)
    w_f = (mx.random.normal((n, k), key=mx.random.key(20 + group_size)) * 0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(w_f, group_size=group_size, bits=4, mode="affine")
    mx.eval(x, w, s, b)

    got = nax_q4_matmul(x, w, s, b, group_size=group_size)
    ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=group_size, bits=4, mode="affine")
    mx.eval(got, ref)
    assert got.shape == ref.shape == (1, rows, n)
    assert got.dtype == mx.bfloat16
    max_err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_err <= 0.02, f"rows={rows} gs={group_size} max_err={max_err}"


def test_smode_verify_q4_linear_narrow_uses_qmm_fallback() -> None:
    w, s, b = mx.quantize(
        (mx.random.normal((2048, 1024), key=mx.random.key(77)) * 0.05).astype(mx.bfloat16),
        group_size=64,
        bits=4,
    )
    x = (mx.random.normal((1, 8, 1024), key=mx.random.key(78)) * 0.25).astype(mx.bfloat16)
    got = smode_verify_q4_linear(x, (w, s, b, 64))
    ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4, mode="affine")
    mx.eval(got, ref)
    assert mx.array_equal(got, ref)


def test_dynamic_verify_width_selector() -> None:
    # High-confidence chain: peak logit far above alternatives -> picks full width 8.
    cands = np.tile(np.arange(8, dtype=np.int64)[None, :], (7, 1))
    hi_table = np.full((7, 8, 8), -10.0, dtype=np.float32)
    for r in range(7):
        hi_table[r, :, 0] = 0.0
    hi_prop = BlockProposal(candidates=cands, transitions=hi_table, nucleus=False, vocab_size=100)
    hi_drafts = [0] * 7
    assert _choose_dynamic_verify_width(
        hi_prop, hi_drafts, block_size=8, remaining_tokens=64, cost_short_ms=12.3, cost_full_ms=16.2, temperature=0.0
    ) == 8

    # Low-confidence chain: flat uniform logits -> picks short width 4.
    lo_table = np.zeros((7, 8, 8), dtype=np.float32)
    lo_prop = BlockProposal(candidates=cands, transitions=lo_table, nucleus=False, vocab_size=100)
    lo_drafts = [0] * 7
    probs = _chain_step_confidences(lo_prop, lo_drafts, temperature=1.0)
    assert len(probs) == 7 and abs(probs[0] - 0.125) < 1e-6
    assert _expected_tokens_for_width(probs, 4) < 1.2
    assert _choose_dynamic_verify_width(
        lo_prop, lo_drafts, block_size=8, remaining_tokens=64, cost_short_ms=12.3, cost_full_ms=16.2, temperature=0.0
    ) == 4

    # Remaining tokens <= 4 always caps verify width to 4.
    assert _choose_dynamic_verify_width(
        hi_prop, hi_drafts, block_size=8, remaining_tokens=3, cost_short_ms=12.3, cost_full_ms=16.2, temperature=0.0
    ) == 4
