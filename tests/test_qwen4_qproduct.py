# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for mtplx.kernels.qwen4_qproduct (row-stable multi-row affine QMV)."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from mtplx.kernels.qwen4_qproduct import (
    ENV_VAR,
    QProductFusedProjection,
    QProductQuantizedLinear,
    install_qwen4_qproduct,
    lane_vpt,
    qproduct_eligible,
    qproduct_linear,
    qproduct_matmul,
    qwen4_qproduct_enabled,
    reset_stats,
    select_launch_config,
    self_check_class,
    shared_projection_shapes,
    shape_has_any_fenced_win,
    shape_wins_fence,
    stats,
    uninstall_qwen4_qproduct,
)

needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal GPU")


@pytest.fixture(scope="module", autouse=True)
def _native_engine_first():
    """A server loads the native engine before its first kernel compiles; so does this file."""
    from mtplx.engine import runtime

    runtime.available()


def _bit_equal(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view_dtype = {2: mx.uint16, 4: mx.uint32}.get(a.dtype.size)
    if view_dtype is None:
        return bool(mx.array_equal(a, b).item())
    return bool(mx.array_equal(a.view(view_dtype), b.view(view_dtype)).item())


def _make_qlinear(
    n: int,
    k: int,
    *,
    bits: int,
    group_size: int,
    dtype: mx.Dtype = mx.bfloat16,
    bias: bool = False,
    seed: int = 42,
) -> nn.QuantizedLinear:
    w_dense = (mx.random.normal((n, k), key=mx.random.key(seed)) * 0.02).astype(dtype)
    lin = nn.Linear(k, n, bias=bias)
    lin.weight = w_dense
    if bias:
        lin.bias = (mx.random.normal((n,), key=mx.random.key(seed + 1)) * 0.05).astype(dtype)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode="affine")
    mx.eval(ql.weight, ql.scales, ql.biases)
    if bias:
        mx.eval(ql.bias)
    return ql


class _SyntheticFusedProj(nn.Module):
    """Minimal stand-in for qwen4_exp._FusedGDNInProj."""

    def __init__(
        self,
        splits: list[int],
        k: int,
        *,
        bits: int,
        group_size: int,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 77,
    ) -> None:
        super().__init__()
        n = splits[-1]
        ql = _make_qlinear(n, k, bits=bits, group_size=group_size, dtype=dtype, seed=seed)
        self.weight = ql.weight
        self.scales = ql.scales
        self.biases = ql.biases
        self.group_size = group_size
        self.bits = bits
        self.mode = "affine"
        self._splits = splits[:-1]

    def __call__(self, x: mx.array):
        y = mx.quantized_matmul(
            x,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return mx.split(y, self._splits, axis=-1)


# ---------------------------------------------------------------------------
# 1. Pure-logic geometry, env gating, and M5 Max empirical fence tests
# ---------------------------------------------------------------------------


def test_env_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert qwen4_qproduct_enabled() is False
    assert qwen4_qproduct_enabled(True) is True
    assert qwen4_qproduct_enabled(False) is False

    for val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv(ENV_VAR, val)
        assert qwen4_qproduct_enabled() is True
        assert qwen4_qproduct_enabled(False) is False

    for val in ("0", "false", "no", "off", ""):
        monkeypatch.setenv(ENV_VAR, val)
        assert qwen4_qproduct_enabled() is False


def test_lane_vpt_rules() -> None:
    # Fast path (qmv_fast): N % 8 == 0 and K % (pack * 64) == 0
    assert lane_vpt(4, 2048, 4096) == 16
    assert lane_vpt(4, 2560, 6144) == 16
    assert lane_vpt(4, 248320, 2048) == 16
    assert lane_vpt(4, 248320, 2560) == 16
    assert lane_vpt(4, 248320, 5120) == 16
    assert lane_vpt(8, 248320, 2048) == 8
    assert lane_vpt(8, 248320, 2560) == 8
    assert lane_vpt(8, 248320, 5120) == 8
    assert lane_vpt(8, 12352, 2048) == 8
    assert lane_vpt(8, 16544, 2560) == 8
    # Non-multiple-of-8 N -> qmv (VPT = pack)
    assert lane_vpt(4, 259, 512) == 8
    assert lane_vpt(8, 259, 256) == 4
    # Unsupported K <= 128 or bits not in (4, 8)
    assert lane_vpt(4, 256, 128) == 0
    assert lane_vpt(6, 2048, 4096) == 0
    assert lane_vpt(4, 256, 300) == 0


def test_m5_max_empirical_shape_fence() -> None:
    # Wide vocab LM head (248,320): Q8 wins M=1..12 on 35B/FN, fenced out at M>=13 on NAX GPU
    for k in (2048, 2560):
        for m in range(1, 13):
            assert shape_wins_fence(248320, k, 8, m, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
        for m in (13, 14, 15, 16):
            assert not shape_wins_fence(248320, k, 8, m, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
            # Non-NAX GPU (M1-M4) stays fenced ON through M=16
            assert shape_wins_fence(248320, k, 8, m, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=False)

    # Dense-5120 Q8 LM head wins M=2..12 on NAX GPU (ties at M=1)
    assert not shape_wins_fence(248320, 5120, 8, 1, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_wins_fence(248320, 5120, 8, 2, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_wins_fence(248320, 5120, 8, 8, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)

    # Q4 LM head wins M=2..12 on NAX GPU
    assert not shape_wins_fence(248320, 2048, 4, 1, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    for m in (2, 4, 8, 12):
        assert shape_wins_fence(248320, 2048, 4, m, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
        assert shape_wins_fence(248320, 2560, 4, m, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert not shape_wins_fence(248320, 2560, 4, 13, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)

    # FP32-widened LM head avoids 2 FP32 scale/bias casts -> wins at M=1..12
    assert shape_wins_fence(248320, 2048, 8, 1, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, widen=True, nax_gpu=True)
    assert shape_wins_fence(248320, 2560, 8, 4, input_dtype=mx.float32, scales_dtype=mx.bfloat16, nax_gpu=True)

    # Compact 64k draft head Q8 wins at M=6..12
    assert not shape_wins_fence(65536, 2048, 8, 4, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_wins_fence(65536, 2048, 8, 8, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert not shape_has_any_fenced_win(65536, 2048, 4, scales_dtype=mx.bfloat16, nax_gpu=True)

    # 35B o_proj / gdn.out_proj: Q8 wins at M=6..8, Q4 stays stock
    assert not shape_has_any_fenced_win(2048, 4096, 4, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_has_any_fenced_win(2048, 4096, 8, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_wins_fence(2048, 4096, 8, 6, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_wins_fence(2048, 4096, 8, 8, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert not shape_wins_fence(2048, 4096, 8, 4, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert not shape_wins_fence(2048, 4096, 8, 9, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)

    # in_proj_fused Q8 wins at M=6..12 on 35B (12352x2048) and Flash-Next (16544x2560)
    for n, k in ((12352, 2048), (16544, 2560)):
        assert not shape_wins_fence(n, k, 8, 4, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
        for m in (6, 8, 10, 12):
            assert shape_wins_fence(n, k, 8, m, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
        assert not shape_wins_fence(n, k, 8, 13, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)

    # FN in_proj_fused Q4 (16544x2560) wins at M=11..12; 35B in_proj_fused Q4 stays stock
    assert not shape_has_any_fenced_win(12352, 2048, 4, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_wins_fence(16544, 2560, 4, 11, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert shape_wins_fence(16544, 2560, 4, 12, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)
    assert not shape_wins_fence(16544, 2560, 4, 8, input_dtype=mx.bfloat16, scales_dtype=mx.bfloat16, nax_gpu=True)


def test_select_launch_config_sanity() -> None:
    # Wide vocab uses 256 threads and NR=4 (NR=2 for Q8 M<=2)
    assert select_launch_config(248320, 2048, 8, 1) == (1, 256, 2, 1)
    assert select_launch_config(248320, 2560, 8, 4) == (1, 256, 4, 4)
    assert select_launch_config(248320, 2560, 4, 8) == (1, 256, 4, 4)
    # Trunk Q8 uses 128 threads and NR=2
    assert select_launch_config(2048, 4096, 8, 8) == (1, 128, 2, 8)
    assert select_launch_config(12352, 2048, 8, 10) == (1, 128, 2, 6)


# ---------------------------------------------------------------------------
# 2. Bit-exactness & row-stable invariance across M=1..16 (Metal GPU)
# ---------------------------------------------------------------------------


QWEN4_SHAPES = [
    # Qwen4-35B-A3B
    pytest.param(2048, 4096, 4, 64, id="35b_oproj_q4_g64"),
    pytest.param(2048, 4096, 8, 64, id="35b_oproj_q8_g64"),
    pytest.param(2048, 4096, 4, 32, id="35b_oproj_q4_g32"),
    pytest.param(2048, 4096, 8, 32, id="35b_oproj_q8_g32"),
    pytest.param(12352, 2048, 4, 64, id="35b_in_proj_fused_q4_g64"),
    pytest.param(12352, 2048, 8, 64, id="35b_in_proj_fused_q8_g64"),
    pytest.param(8192, 2048, 4, 64, id="35b_q_proj_q4_g64"),
    pytest.param(512, 2048, 4, 64, id="35b_kv_proj_q4_g64"),
    # Qwen3.8-Flash-Next
    pytest.param(2560, 6144, 4, 64, id="fn_oproj_q4_g64"),
    pytest.param(2560, 6144, 8, 64, id="fn_oproj_q8_g64"),
    pytest.param(2560, 6144, 4, 32, id="fn_oproj_q4_g32"),
    pytest.param(16544, 2560, 4, 64, id="fn_in_proj_fused_q4_g64"),
    pytest.param(16544, 2560, 8, 64, id="fn_in_proj_fused_q8_g64"),
    # Qwen4 Dense H=5120
    pytest.param(5120, 6144, 4, 64, id="dense5120_oproj_q4_g64"),
    pytest.param(5120, 5120, 8, 64, id="dense5120_h5120_q8_g64"),
    # Unaligned N (exercises qmv VPT=pack and ALIGNED_N=False)
    pytest.param(259, 512, 4, 64, id="unaligned_n259_q4_g64"),
    pytest.param(259, 512, 8, 32, id="unaligned_n259_q8_g32"),
]


@needs_metal
@pytest.mark.parametrize("n,k,bits,group_size", QWEN4_SHAPES)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_qwen4_shapes_bit_exact_and_row_stable(
    n: int, k: int, bits: int, group_size: int, dtype: mx.Dtype
) -> None:
    ql = _make_qlinear(n, k, bits=bits, group_size=group_size, dtype=dtype, seed=n + k + bits)
    x_all = (mx.random.normal((1, 16, k), key=mx.random.key(301)) * 0.2).astype(dtype)
    mx.eval(x_all)

    # 1-row MLX reference for representative rows across 0..15.
    one_row_refs = {
        r: mx.quantized_matmul(
            x_all[:, r : r + 1, :],
            ql.weight,
            ql.scales,
            ql.biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
        )
        for r in (0, 3, 7, 12, 15)
    }
    mx.eval(*one_row_refs.values())

    for m in (1, 2, 4, 7, 8, 11, 13, 15, 16):
        got = qproduct_linear(x_all[:, :m, :], ql, fenced=False)
        assert got.shape == (1, m, n)
        assert got.dtype == dtype
        mx.eval(got)
        for r, ref in one_row_refs.items():
            if r < m:
                assert _bit_equal(got[:, r : r + 1, :], ref), (
                    f"bit mismatch for ({n}x{k}, b{bits}, g{group_size}, {dtype}) at M={m}, row={r}"
                )


@needs_metal
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_compiled_projection_shares_pipeline_across_matrix_shapes(bits, dtype):
    # Same lane and panel layout, different K and N in the same recording.
    layers = [_make_qlinear(n, k, bits=bits, group_size=64, dtype=dtype)
              for n, k in ((512, 3072), (3072, 1536))]

    @mx.compile
    def pair(x, y):
        with shared_projection_shapes():
            return qproduct_linear(x, layers[0]), qproduct_linear(y, layers[1])

    for rows in (3, 6):
        inputs = [(mx.random.normal((rows, k), key=mx.random.key(k)) * 0.25).astype(dtype)
                  for k in (3072, 1536)]
        outputs = pair(*inputs)
        for got, inp, layer in zip(outputs, inputs, layers, strict=True):
            assert _bit_equal(got, qproduct_linear(inp, layer))
            assert _bit_equal(got, mx.concatenate([layer(inp[i:i + 1]) for i in range(rows)]))

        # Same values in oversized packed storage and a genuinely strided view.
        packed = mx.concatenate([inputs[0], inputs[0]])[:rows]
        strided = mx.contiguous(inputs[1].T).T
        for got, ref in zip(pair(packed, strided), outputs, strict=True):
            assert _bit_equal(got, ref)


@needs_metal
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_full_m1_to_m16_row_stable_invariance(
    bits: int, group_size: int, dtype: mx.Dtype
) -> None:
    """Every row r across EVERY M in 1..16 must be bit-identical to M=1 for the same row."""
    n, k = 1024, 2048
    ql = _make_qlinear(n, k, bits=bits, group_size=group_size, dtype=dtype, seed=500 + bits + group_size)
    x_full = (mx.random.normal((16, k), key=mx.random.key(601)) * 0.25).astype(dtype)
    mx.eval(x_full)

    # Baseline: run each of the 16 rows individually at M=1 through qproduct_linear AND stock MLX.
    solo_qp = []
    solo_stock = []
    for r in range(16):
        y_q = qproduct_linear(x_full[r : r + 1], ql, fenced=False)
        y_s = mx.quantized_matmul(
            x_full[r : r + 1],
            ql.weight,
            ql.scales,
            ql.biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
        )
        solo_qp.append(y_q)
        solo_stock.append(y_s)
    mx.eval(*solo_qp, *solo_stock)
    for r in range(16):
        assert _bit_equal(solo_qp[r], solo_stock[r]), f"M=1 mismatch at row {r}"

    # Verify EVERY M in 1..16 matches solo_qp[r] bit-for-bit on ALL rows 0..M-1!
    for m in range(1, 17):
        got = qproduct_linear(x_full[:m], ql, fenced=False)
        stock_m = mx.quantized_matmul(
            x_full[:m],
            ql.weight,
            ql.scales,
            ql.biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
        )
        mx.eval(got, stock_m)
        for r in range(m):
            assert _bit_equal(got[r : r + 1], solo_qp[r]), (
                f"row-stability broken at bits={bits}, gs={group_size}, dtype={dtype}, M={m}, row={r}"
            )
            # Zero max_abs_diff against 1-row MLX reference
            diff_1row = float(mx.max(mx.abs(got[r : r + 1].astype(mx.float32) - solo_stock[r].astype(mx.float32))).item())
            assert diff_1row == 0.0
        # Tight tolerance against multi-row MLX quantized_matmul (differs only by MLX's multi-row K-reduction order)
        max_multi_diff = float(mx.max(mx.abs(got.astype(mx.float32) - stock_m.astype(mx.float32))).item())
        tol = 0.05 if dtype == mx.bfloat16 else 0.01
        assert max_multi_diff <= tol, f"Unexpected multi-row drift {max_multi_diff} > {tol}"


@needs_metal
@pytest.mark.parametrize(
    "n,k,bits",
    [
        pytest.param(248320, 2048, 8, id="35b_lm_head_q8"),
        pytest.param(248320, 2560, 8, id="fn_lm_head_q8"),
        pytest.param(65536, 2048, 8, id="35b_draft64k_q8"),
        pytest.param(65536, 2560, 4, id="fn_draft64k_q4"),
    ],
)
def test_wide_lm_head_exact_and_widened_fp32(n: int, k: int, bits: int) -> None:
    """Real Qwen4-35B / Flash-Next vocabulary head dimensions (BF16 + FP32 widened)."""
    ql = _make_qlinear(n, k, bits=bits, group_size=64, dtype=mx.bfloat16, seed=700 + k + bits)
    x = (mx.random.normal((1, 8, k), key=mx.random.key(711)) * 0.15).astype(mx.bfloat16)
    mx.eval(x)

    # Native BF16 across M=1, 4, 8
    for m in (1, 4, 8):
        got = qproduct_linear(x[:, :m, :], ql, fenced=False)
        ref0 = mx.quantized_matmul(x[:, 0:1, :], ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits)
        refL = mx.quantized_matmul(x[:, m - 1 : m, :], ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits)
        mx.eval(got, ref0, refL)
        assert _bit_equal(got[:, 0:1, :], ref0)
        assert _bit_equal(got[:, m - 1 : m, :], refL)

    # Widened BF16 -> FP32 logits (avoids MLX's 2 extra FP32 scale/bias cast launches!)
    got_w = qproduct_linear(x[:, :4, :], ql, widen=True, fenced=False)
    ref0_w = mx.quantized_matmul(
        x[:, 0:1, :].astype(mx.float32), ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits
    )
    ref3_w = mx.quantized_matmul(
        x[:, 3:4, :].astype(mx.float32), ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits
    )
    mx.eval(got_w, ref0_w, ref3_w)
    assert got_w.dtype == mx.float32
    assert _bit_equal(got_w[:, 0:1, :], ref0_w)
    assert _bit_equal(got_w[:, 3:4, :], ref3_w)

    # Direct FP32 input with BF16 scales/biases
    x_f32 = x[:, :4, :].astype(mx.float32)
    got_f32 = qproduct_linear(x_f32, ql, fenced=False)
    mx.eval(got_f32)
    assert got_f32.dtype == mx.float32
    assert _bit_equal(got_f32, got_w)


@needs_metal
def test_mode0_bias_ndims_and_non_contiguous_inputs() -> None:
    """Verify mode=0 override, additive bias, 1D/2D/3D/4D inputs, and non-contiguous views."""
    n, k = 1024, 2048
    ql = _make_qlinear(n, k, bits=8, group_size=64, dtype=mx.bfloat16, bias=True, seed=801)

    # Mode 0 (full-block unpack) bit-exact match
    x = (mx.random.normal((4, k), key=mx.random.key(802)) * 0.2).astype(mx.bfloat16)
    y_m1 = qproduct_linear(x, ql, fenced=False, launch_override=(1, 128, 2, 4))
    y_m0 = qproduct_linear(x, ql, fenced=False, launch_override=(0, 128, 2, 4))
    ref0 = ql(x[0:1])
    mx.eval(y_m1, y_m0, ref0)
    assert _bit_equal(y_m1, y_m0)
    assert _bit_equal(y_m1[0:1], ref0)

    # 1D, 3D, 4D shapes
    y1 = qproduct_linear(x[0], ql, fenced=False)
    assert y1.shape == (n,)
    mx.eval(y1)
    assert _bit_equal(y1[None, :], ref0)

    x4 = x.reshape(2, 1, 2, k)
    y4 = qproduct_linear(x4, ql, fenced=False)
    assert y4.shape == (2, 1, 2, n)
    mx.eval(y4)
    assert _bit_equal(y4.reshape(4, n), y_m1)

    # Non-contiguous transposed + strided input view
    base = (mx.random.normal((k, 8), key=mx.random.key(803)) * 0.2).astype(mx.bfloat16)
    x_nc = base.T[::2, :]  # shape (4, k), non-contiguous!
    x_c = mx.contiguous(x_nc)
    y_nc = qproduct_linear(x_nc, ql, fenced=False)
    y_c = qproduct_linear(x_c, ql, fenced=False)
    mx.eval(y_nc, y_c)
    assert _bit_equal(y_nc, y_c)


@needs_metal
def test_ineligible_and_prefill_fallback() -> None:
    """M > 16 (prefill), 6-bit, and tiny K cleanly fall back to stock quantized_matmul."""
    ql_ok = _make_qlinear(1024, 2048, bits=4, group_size=64, dtype=mx.bfloat16, seed=901)
    x_prefill = (mx.random.normal((1, 32, 2048), key=mx.random.key(902)) * 0.1).astype(mx.bfloat16)
    assert not qproduct_eligible(
        x_prefill, ql_ok.weight, ql_ok.scales, ql_ok.biases, bits=4, group_size=64
    )
    reset_stats()
    y_pf = qproduct_linear(x_prefill, ql_ok, fenced=False)
    y_ref = ql_ok(x_prefill)
    mx.eval(y_pf, y_ref)
    assert _bit_equal(y_pf, y_ref)
    assert stats()["fallback_calls"] == 1
    assert stats()["kernel_calls"] == 0

    # 6-bit unsupported -> fallback
    ql_6 = _make_qlinear(512, 2048, bits=6, group_size=64, dtype=mx.bfloat16, seed=903)
    x4 = x_prefill[:, :4, :]
    assert not qproduct_eligible(
        x4, ql_6.weight, ql_6.scales, ql_6.biases, bits=6, group_size=64
    )
    y6 = qproduct_linear(x4, ql_6, fenced=False)
    y6_ref = ql_6(x4)
    mx.eval(y6, y6_ref)
    assert _bit_equal(y6, y6_ref)


# ---------------------------------------------------------------------------
# 3. Drop-in installer, parameter preservation, idempotency, and uninstall
# ---------------------------------------------------------------------------


class _SyntheticQwen4Model(nn.Module):
    """Minimal Qwen4-shaped model tree (language_model.{model.layers, lm_head, mtp})."""

    def __init__(self) -> None:
        super().__init__()
        self.language_model = _SyntheticTextModel()


class _SyntheticTextModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Layer 0: QSA attention (Q4 o_proj, Q8 q_proj, Q4 k/v)
        attn0 = nn.Module()
        attn0.o_proj = _make_qlinear(2048, 4096, bits=4, group_size=64, seed=10)
        attn0.q_proj = _make_qlinear(12288, 2560, bits=8, group_size=64, seed=11)
        attn0.k_proj = _make_qlinear(512, 2048, bits=4, group_size=64, seed=12)
        attn0.v_proj = _make_qlinear(512, 2048, bits=4, group_size=64, seed=13)
        layer0 = nn.Module()
        layer0.self_attn = attn0

        # Layer 1: GDN linear attention (Q8 out_proj 2048x4096 + Q8 in_proj_fused 12352x2048)
        gdn1 = nn.Module()
        gdn1.out_proj = _make_qlinear(2048, 4096, bits=8, group_size=64, seed=14)
        gdn1.in_proj_fused = _SyntheticFusedProj([8192, 12288, 12320, 12352], 2048, bits=8, group_size=64, seed=15)
        layer1 = nn.Module()
        layer1.linear_attn = gdn1

        # Layer 2: dense non-quantized Linear (must be skipped cleanly)
        attn2 = nn.Module()
        attn2.o_proj = nn.Linear(4096, 2048, bias=False)
        layer2 = nn.Module()
        layer2.self_attn = attn2

        inner = nn.Module()
        inner.layers = [layer0, layer1, layer2]
        self.model = inner

        # Compact 65536 Q8 LM head + MTP draft layer
        self.lm_head = _make_qlinear(65536, 2048, bits=8, group_size=64, seed=16)

        mtp_attn = nn.Module()
        mtp_attn.o_proj = _make_qlinear(2048, 4096, bits=8, group_size=64, seed=17)
        mtp_layer = nn.Module()
        mtp_layer.self_attn = mtp_attn
        mtp = nn.Module()
        mtp.layers = [mtp_layer]
        self.mtp = mtp


@needs_metal
def test_installer_gating_fencing_parameters_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _SyntheticQwen4Model()
    orig_params = [(k, id(v)) for k, v in tree_flatten(model.parameters())]

    # Disabled when env var is unset
    monkeypatch.delenv(ENV_VAR, raising=False)
    rep_off = install_qwen4_qproduct(model)
    assert rep_off["enabled"] is False
    assert rep_off["installed"] == 0

    # Enable via env var with default M5 Max fence (nax_gpu=True)
    monkeypatch.setenv(ENV_VAR, "1")
    rep = install_qwen4_qproduct(model, fenced=True, nax_gpu=True)
    assert rep["enabled"] is True
    assert rep["self_check_passed"] is True
    assert rep["max_rows"] == 12
    # Wrapped: lm_head (65536 Q8), layer0.q_proj (12288 Q8), layer1.out_proj (2048x4096 Q8),
    # layer1.in_proj_fused (12352x2048 Q8), mtp.layers.0.self_attn.o_proj (2048x4096 Q8) = 5!
    assert rep["installed"] == 5
    # Skipped: layer0.o_proj (Q4 2048x4096), k_proj (Q4 512), v_proj (Q4 512) -> fenced_stock_faster;
    # layer2.o_proj -> not_quantized_linear
    assert rep["skipped"]["fenced_stock_faster"] == 3
    assert rep["skipped"]["not_quantized_linear"] == 1

    text = model.language_model
    assert isinstance(text.lm_head, QProductQuantizedLinear)
    assert isinstance(text.lm_head, nn.QuantizedLinear)
    assert not isinstance(text.model.layers[0].self_attn.o_proj, QProductQuantizedLinear)
    assert isinstance(text.model.layers[1].linear_attn.out_proj, QProductQuantizedLinear)
    assert isinstance(text.model.layers[1].linear_attn.in_proj_fused, QProductFusedProjection)

    # Exact same parameter tree keys & buffer identities (ZERO weight copies / duplication!)
    after_params = [(k, id(v)) for k, v in tree_flatten(model.parameters())]
    assert after_params == orig_params

    # Forward pass on wrapped fused projection & Q8 out_proj matches 1-row stock bit-for-bit
    x_gdn = (mx.random.normal((1, 8, 2048), key=mx.random.key(99)) * 0.1).astype(mx.bfloat16)
    reset_stats()
    parts = text.model.layers[1].linear_attn.in_proj_fused(x_gdn)
    assert len(parts) == 4
    assert [int(p.shape[-1]) for p in parts] == [8192, 4096, 32, 32]
    assert stats()["kernel_calls"] == 1
    joined = mx.concatenate(parts, axis=-1)
    ref0 = mx.quantized_matmul(
        x_gdn[:, 0:1, :],
        text.model.layers[1].linear_attn.in_proj_fused.weight,
        text.model.layers[1].linear_attn.in_proj_fused.scales,
        text.model.layers[1].linear_attn.in_proj_fused.biases,
        transpose=True,
        group_size=64,
        bits=8,
    )
    mx.eval(joined, ref0)
    assert _bit_equal(joined[:, 0:1, :], ref0)

    # At M=13 on NAX GPU, fenced wrapper automatically falls back to stock (zero kernel_calls)
    x_13 = (mx.random.normal((1, 13, 2048), key=mx.random.key(100)) * 0.1).astype(mx.bfloat16)
    reset_stats()
    _ = text.lm_head(x_13)
    assert stats()["kernel_calls"] == 0
    assert stats()["fallback_calls"] == 1

    # Idempotency: second call does not double-wrap
    rep2 = install_qwen4_qproduct(model, fenced=True, nax_gpu=True)
    assert rep2["installed"] == 0
    assert rep2["already_installed"] == 5

    # Uninstall restores every module cleanly
    restored = uninstall_qwen4_qproduct(model)
    assert restored == 5
    assert type(text.lm_head) is nn.QuantizedLinear
    assert type(text.model.layers[1].linear_attn.in_proj_fused) is _SyntheticFusedProj


@needs_metal
def test_installer_wraps_compact_mtp_draft_heads() -> None:
    """Verify both frspec_draft_head.head (65536) and direct _mtp_draft_head_logits binding."""
    model = _SyntheticQwen4Model()
    text = model.language_model

    # Case A: _mtplx_frspec_draft_head holding a 65536 Q8 QuantizedLinear
    frspec = SimpleNamespace(head=_make_qlinear(65536, 2048, bits=8, group_size=64, seed=210))
    object.__setattr__(text, "_mtplx_frspec_draft_head", frspec)

    # Case B: standalone bound _mtp_draft_head_logits on a separate 65536 Q8 QuantizedLinear
    standalone_draft = _make_qlinear(65536, 2048, bits=8, group_size=64, seed=211)
    object.__setattr__(text, "_mtp_draft_head_logits", standalone_draft.__call__)

    rep = install_qwen4_qproduct(model, enabled=True, fenced=True, nax_gpu=True)
    assert "mtp.frspec_draft_head" in rep["wrapped_paths"]
    assert "mtp.draft_lm_head" in rep["wrapped_paths"]
    assert isinstance(frspec.head, QProductQuantizedLinear)
    assert isinstance(text._mtp_draft_head_logits.__self__, QProductQuantizedLinear)

    x6 = (mx.random.normal((1, 6, 2048), key=mx.random.key(212)) * 0.1).astype(mx.bfloat16)
    reset_stats()
    out_fr = frspec.head(x6)
    out_st = text._mtp_draft_head_logits(x6)
    mx.eval(out_fr, out_st)
    assert stats()["kernel_calls"] == 2

    restored = uninstall_qwen4_qproduct(model)
    assert restored == rep["installed"]
    assert type(frspec.head) is nn.QuantizedLinear
    assert type(text._mtp_draft_head_logits.__self__) is nn.QuantizedLinear


# ---------------------------------------------------------------------------
# 4. mx.compile AND mtplx.engine.ReplaySite compatibility
# ---------------------------------------------------------------------------


@needs_metal
def test_mx_compile_compatibility() -> None:
    """Wrapped QProductQuantizedLinear + QProductFusedProjection compile cleanly via mx.compile."""
    out_proj = QProductQuantizedLinear.wrap(
        _make_qlinear(2048, 4096, bits=8, group_size=64, dtype=mx.bfloat16, seed=1101),
        fenced=False,
    )
    in_fused = QProductFusedProjection.wrap(
        _SyntheticFusedProj([8192, 12288, 12320, 12352], 2048, bits=8, group_size=64, seed=1102),
        fenced=False,
    )

    def step(h: mx.array) -> tuple[mx.array, mx.array]:
        y = out_proj(h)
        qkv, z, b, a = in_fused(y)
        return y, mx.concatenate([qkv, z, b, a], axis=-1)

    compiled_step = mx.compile(step)
    for m in (1, 4, 8, 12, 16):
        h = (mx.random.normal((1, m, 4096), key=mx.random.key(1200 + m)) * 0.1).astype(mx.bfloat16)
        mx.eval(h)
        # Prove zero host syncs (zero mx.eval calls) during graph construction / forward!
        orig_eval = mx.eval
        def _forbid_eval(*args, **kwargs):
            raise AssertionError("qproduct hot path must never invoke mx.eval")
        mx.eval = _forbid_eval
        try:
            e_y, e_in = step(h)
            c_y, c_in = compiled_step(h)
        finally:
            mx.eval = orig_eval
        mx.eval(e_y, e_in, c_y, c_in)
        assert _bit_equal(e_y, c_y), f"mx.compile y mismatch at M={m}"
        assert _bit_equal(e_in, c_in), f"mx.compile in_fused mismatch at M={m}"


@needs_metal
def test_replay_site_native_recording_and_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 100% mtplx.engine.ReplaySite compatibility: record, verify bit-for-bit, native replay."""
    from mtplx.engine import runtime as engine_runtime
    from mtplx.engine.site import ReplaySite, compare_outputs
    from mtplx.engine.sites import module_weights

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.o_proj = QProductQuantizedLinear.wrap(
                _make_qlinear(2048, 4096, bits=8, group_size=64, dtype=mx.bfloat16, seed=1301),
                fenced=False,
            )
            self.in_fused = QProductFusedProjection.wrap(
                _SyntheticFusedProj([4096, 8192, 8224, 8256], 2048, bits=4, group_size=64, seed=1302),
                fenced=False,
            )

        def __call__(self, h: mx.array) -> list[mx.array]:
            y = self.o_proj(h)
            qkv, z, b, a = self.in_fused(y)
            return [y, qkv, z, b, a]

    block = _MiniBlock()
    # Run install-time class self-checks outside the replay site.
    assert self_check_class(8, 64, mx.bfloat16, fast_vpt=True)
    assert self_check_class(4, 64, mx.bfloat16, fast_vpt=True)

    site = ReplaySite("test_qwen4_qproduct_site")
    site.pin_from(lambda: module_weights(block))

    for width in (4, 8):
        kinds: list[str] = []
        for step_idx in range(6):
            rng = np.random.default_rng(1400 + width * 100 + step_idx)
            h = mx.array(rng.standard_normal((1, width, 4096)).astype(np.float32) * 0.1).astype(mx.bfloat16)
            mx.eval(h)
            expected = block(h)
            mx.eval(*expected)

            ticket = site.begin(f"qproduct_m{width}", [h])
            if ticket.native:
                outputs = list(ticket.outputs)
            else:
                outputs = block(h)
            ticket.finish(outputs)
            mx.eval(*outputs)

            assert compare_outputs(outputs, expected) is None, (
                f"ReplaySite bit mismatch at M={width}, step={step_idx}, kind={ticket.kind}"
            )
            kinds.append(ticket.kind)

        assert len(kinds) == 6
        if engine_runtime.enabled():
            assert "native" in kinds, f"Expected native replay engagement, got kinds={kinds}"
