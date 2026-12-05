"""The GDN norm's sigmoid output gate as one kernel (2026-09-23).

Bit-identical to ``(sigmoid(gate.astype(f32)) * x.astype(f32)).astype(bf16)``
for bf16 and float32 norm outputs, reached only by prefill-width GDN norms,
and off with ``MTPLX_QWEN4_GDN_GATED_NORM=0``.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.attention_context import attention_phase
from mtplx.kernels.gdn_gated_norm import gated_eligible, sigmoid_gate
from mtplx.models import qwen4_exp


def _bits(a):
    mx.eval(a)
    return np.array(a.view(mx.uint16))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows,weight_dtype", [(4096, mx.bfloat16), (300, mx.float32), (64, mx.bfloat16)])
def test_bit_identical_to_the_stock_gate(dtype, rows, weight_dtype):
    mx.random.seed(rows)
    w_dtype = dtype if weight_dtype != mx.float32 else mx.float32
    out = (mx.random.normal((1, rows, 48, 128)) * 2).astype(dtype)
    weight = (1 + 0.1 * mx.random.normal((128,))).astype(w_dtype)
    z = (mx.random.normal((1, rows, 16480)) * 3).astype(dtype)[..., 10240:16384].reshape(1, rows, 48, 128)
    x = mx.fast.rms_norm(out, weight, 1e-6)
    want = (mx.sigmoid(z.astype(mx.float32)) * x.astype(mx.float32)).astype(dtype)
    assert gated_eligible(x, z)
    assert np.array_equal(_bits(sigmoid_gate(x, z)), _bits(want))


def test_the_module_uses_it_only_for_prefill_width(monkeypatch):
    import mtplx.kernels.gdn_gated_norm as gn

    norm = qwen4_exp.SigmoidRMSNormGated(128)
    norm.set_dtype(mx.bfloat16)
    calls = []
    real = gn.rms_norm_gated
    monkeypatch.setattr(gn, "rms_norm_gated", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    monkeypatch.delenv("MTPLX_QWEN4_GDN_GATED_NORM", raising=False)
    wide = mx.random.normal((1, 64, 48, 128)).astype(mx.bfloat16)
    gate = mx.random.normal((1, 64, 48, 128)).astype(mx.bfloat16)
    with attention_phase("prefill"):
        fused = norm(wide, gate)
    monkeypatch.setenv("MTPLX_QWEN4_GDN_GATED_NORM", "0")
    with attention_phase("prefill"):
        stock = norm(wide, gate)
    assert calls == [1]
    assert np.array_equal(_bits(fused), _bits(stock))
    monkeypatch.delenv("MTPLX_QWEN4_GDN_GATED_NORM", raising=False)
    with attention_phase("prefill"):
        norm(wide[:, :31], gate[:, :31])
    with attention_phase("verify"):
        norm(wide, gate)
    assert calls == [1]


@pytest.mark.parametrize("dv", [64, 128, 256])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@pytest.mark.parametrize("fp32_weight", [False, True])
def test_rms_norm_gated_general_head_dims_bit_identical(dv, dtype, activation, fp32_weight):
    """Single-pass rms_norm_gated matches stock MLX reduction order bit-for-bit
    across Dv=64, 128, 256 for both FP16 and BF16 (matching and FP32 weight)."""
    import mlx.nn as nn
    import mtplx.kernels.gdn_gated_norm as gn

    mx.random.seed(1000 + dv + (1 if dtype == mx.float16 else 0) + (10 if fp32_weight else 0))
    rows, heads = 40, 4
    w_dtype = mx.float32 if fp32_weight else dtype
    x = (mx.random.normal((1, rows, heads, dv)) * 1.75).astype(dtype)
    w = (1.0 + 0.1 * mx.random.normal((dv,))).astype(w_dtype)
    gate = (mx.random.normal((1, rows, heads, dv)) * 2.5).astype(dtype)
    mx.eval(x, w, gate)

    assert gn.rms_norm_gated_eligible(x, w, gate)
    got = gn.rms_norm_gated(x, w, gate, eps=1e-6, activation=activation)
    rn = mx.fast.rms_norm(x, w, 1e-6)
    g = mx.sigmoid(gate.astype(mx.float32)) if activation == "sigmoid" else nn.silu(gate.astype(mx.float32))
    want = (g * rn.astype(mx.float32)).astype(dtype)
    assert np.array_equal(_bits(got), _bits(want)), f"mismatch at Dv={dv} dtype={dtype} act={activation} fp32w={fp32_weight}"


def test_rms_norm_gated_selfcheck_exercises_kernel_and_fails_closed(monkeypatch):
    """First-use selfcheck exercises rms_norm_gated directly and disables
    eligibility cleanly if a broken kernel ever drifts from stock MLX."""
    import mtplx.kernels.gdn_gated_norm as gn

    gn.reset_selfcheck_for_tests()
    try:
        res = gn.selfcheck_rms_norm_gated(
            dtypes=(mx.float16, mx.bfloat16),
            head_dims=(64, 128, 256),
            force=True,
        )
        assert all(res.values()) and len(res) == 6, res

        # Simulate a broken kernel returning perturbed values -> must fail closed.
        gn.reset_selfcheck_for_tests()
        real_raw = gn._rms_norm_gated_raw_kernel()

        def _bad_call(**kwargs):
            out = real_raw(**kwargs)[0]
            return [out + mx.array(0.25, dtype=out.dtype)]

        bad_res = gn.selfcheck_rms_norm_gated(
            dtypes=(mx.float16,), head_dims=(64,), force=True, kernel=_bad_call
        )
        assert bad_res == {(mx.float16, 64): False}

        x = mx.ones((1, 40, 4, 64), dtype=mx.float16)
        w = mx.ones((64,), dtype=mx.float16)
        gate = mx.ones((1, 40, 4, 64), dtype=mx.float16)
        assert gn.rms_norm_gated_eligible(x, w, gate) is False
    finally:
        gn.reset_selfcheck_for_tests()
