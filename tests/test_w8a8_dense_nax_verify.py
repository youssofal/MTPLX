# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, Metal compile, and GPU CLI parity/bench for W8A8 NAX dense verify.

Pure-CPU tests (``-m "not gpu"``) perform zero live GPU or Metal execution:
- Contract checks for ``mtplx.kernels.nax_dense_w8a8_inline`` (``MIN_ROWS=4``,
  ``MAX_ROWS=16``, ``EXACTNESS_CLASS="C"``, adaptive ``split_k`` occupancy for
  40-core M5 Max, opt-in default OFF, forced GPU family fallback, non-NAX fallback).
- Integration checks for ``mtplx.kernels.nax_verify_qmm`` helpers
  (``smode_w8a8_supported``, ``smode_verify_w8a8_linear``, preserved
  ``DEFAULT_MIN_N=8192``, and optional ``min_n`` override on
  ``smode_verify_q4_linear``).
- Exhaustive NumPy integer recentering tests (``(q ^ 0x80)`` signed ``int8`` vs
  ``uint8 - 128``), exact ``beff * sum_x`` affine bias identity, split-K FP32
  partial equivalence, zero-row / ``absmax == 0`` / subnormal / extreme-scale /
  NaN / ``+/-inf`` guards.
- Threadgroup memory (``<= 18432 B``) and thread ceiling (``<= 256 << 704``).
- Offline ``xcrun -sdk macosx metal -Wall -Werror`` compilation for BOTH
  ``-std=metal3.1`` (``MTPLX_HAS_METAL4_MPP == 0``) and ``-std=metal4.0``
  (``MTPLX_HAS_METAL4_MPP == 1``), across BF16/FP16, all tiles,
  ``split_k in (1, 2, 4)``, and both ``const device`` and ``const constant``
  input buffer address spaces (zero lambdas).
- Law 4 clean-room checks (zero external engine names, zero em dashes).

Lead GPU CLI modes (run under ``~/.mtplx/locks/gpu-model.lock``):
- ``python tests/test_w8a8_dense_nax_verify.py --gpu-parity [--json out.json]``
- ``python tests/test_w8a8_dense_nax_verify.py --gpu-bench [--dtype bf16|fp16] [--include-sk1] [--json out.json]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import mlx.core as mx

_CLI_GPU_MODE = __name__ == "__main__" and any(
    flag in sys.argv[1:] for flag in ("--gpu-parity", "--gpu-bench")
)
if __name__ == "__main__" and not _CLI_GPU_MODE:
    # MLX 0.32 ignores MLX_DEFAULT_DEVICE=cpu; force CPU right after import.
    mx.set_default_device(mx.cpu)

import mlx.nn as nn
import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)

from mtplx import nax_detect
from mtplx.kernels import nax_dense_w8a8_inline as w8a8
from mtplx.kernels import nax_verify_qmm as nvq

ROOT = Path(__file__).resolve().parents[1]
MODULE_REL = "mtplx/kernels/nax_dense_w8a8_inline.py"
VERIFY_QMM_REL = "mtplx/kernels/nax_verify_qmm.py"
TEST_REL = "tests/test_w8a8_dense_nax_verify.py"

# Split literals so clean-room scans of this test file stay clean.
_DISALLOWED_ENGINE_PARTS = (
    ("mlx", "-", "serve"),
    ("mlx", "_", "serve"),
    ("o", "mlx"),
    ("spl", "ash"),
    ("u", "zu"),
    ("mir", "ai"),
    ("mlx", "fast"),
)

# Qwen 4 35B-A3B 40L dense 8b/g64 verify stack: (name, count, N, K).
QWEN4_35B_DENSE_STACK: tuple[tuple[str, int, int, int], ...] = (
    ("GDN.in_proj_qkv", 30, 8192, 2048),
    ("GDN.in_proj_z", 30, 4096, 2048),
    ("GDN.out_proj", 30, 2048, 4096),
    ("QSA.q_proj", 10, 8192, 2048),
    ("QSA.o_proj", 10, 2048, 4096),
    ("lm_head", 1, 248320, 2048),
)


# ---------------------------------------------------------------------------
# Pure-CPU NumPy reference mirroring the Metal kernel 1-to-1
# ---------------------------------------------------------------------------


def _round_bf16(x: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even float32 -> bfloat16 -> float32."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32).copy()
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    nan_bits = (u | np.uint32(0x00400000)) & np.uint32(0xFFFF0000)
    out_u = np.where(is_nan, nan_bits, rounded)
    return out_u.view(np.float32)


def _round_io(x: np.ndarray, io_dtype: str) -> np.ndarray:
    if io_dtype == "bf16":
        return _round_bf16(x)
    if io_dtype == "fp16":
        return np.asarray(x, dtype=np.float16).astype(np.float32)
    raise ValueError(f"Unknown io_dtype={io_dtype!r}")


def _quantize_affine_pack_numpy(
    w_fp32: np.ndarray,
    *,
    bits: int = 8,
    group_size: int = 64,
    io_dtype: str = "bf16",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [N, K] float32 weights into MLX-layout LSB-first affine packs."""
    n, k = w_fp32.shape
    assert k % group_size == 0
    ng = k // group_size
    wg = w_fp32.astype(np.float32).reshape(n, ng, group_size)
    w_min = wg.min(axis=-1)
    w_max = wg.max(axis=-1)
    qmax = float((1 << bits) - 1)
    span = np.maximum(w_max - w_min, np.float32(0.0))
    eps = np.float32(1e-12)
    scales_raw = np.where(span > eps, span / np.float32(qmax), np.float32(0.0))
    scales = _round_io(scales_raw, io_dtype)
    biases = _round_io(w_min, io_dtype)
    inv_s = np.where(scales > np.float32(0.0), np.float32(1.0) / scales, np.float32(0.0))
    q = np.clip(
        np.rint((wg - biases[..., None]) * inv_s[..., None]),
        np.float32(0.0),
        np.float32(qmax),
    ).astype(np.uint8)
    q_flat = q.reshape(n, k)
    if bits == 8:
        q4 = q_flat.reshape(n, k // 4, 4).astype(np.uint32)
        packed = q4[..., 0] | (q4[..., 1] << 8) | (q4[..., 2] << 16) | (q4[..., 3] << 24)
    elif bits == 4:
        q8 = q_flat.reshape(n, k // 8, 8).astype(np.uint32)
        packed = np.zeros((n, k // 8), dtype=np.uint32)
        for j in range(8):
            packed |= q8[..., j] << np.uint32(4 * j)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return packed, q_flat, scales, biases


def _dequantize_affine_numpy(
    q_u8: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    group_size: int = 64,
) -> np.ndarray:
    n, k = q_u8.shape
    ng = k // group_size
    qg = q_u8.reshape(n, ng, group_size).astype(np.float32)
    return (qg * scales[..., None] + biases[..., None]).reshape(n, k)


def _reference_w8a8_inline_numpy(
    x_io: np.ndarray,
    w_packed_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    split_k: int = 1,
) -> tuple[np.ndarray, int]:
    """Exact pure-CPU model of ``mtplx_nax_dense_w8a8_inline`` (FP32 accumulator)."""
    m, k = x_io.shape
    n, packed_k = w_packed_u32.shape
    assert k % 64 == 0 and packed_k == k // 4
    ng = k // 64
    assert scales.shape == (n, ng) and biases.shape == (n, ng)
    assert split_k in (1, 2, 4)

    # Exact single-op uint4 XOR 0x80808080u weight recentering (little-endian bytes).
    w_xor = (w_packed_u32 ^ np.uint32(0x80808080)).view(np.int8).reshape(n, ng, 64)

    x_f32 = np.asarray(x_io, dtype=np.float32).reshape(m, ng, 64)
    partials = np.zeros((split_k, m, n), dtype=np.float32)
    max_abs_dot = 0

    inv_127 = np.float32(1.0 / 127.0)
    f127 = np.float32(127.0)
    f128 = np.float32(128.0)

    kb_per_sk = (ng + split_k - 1) // split_k
    for sk in range(split_k):
        g_start = min(ng, sk * kb_per_sk)
        g_end = min(ng, (sk + 1) * kb_per_sk)
        acc = partials[sk]
        for g in range(g_start, g_end):
            xg = x_f32[:, g, :]
            is_nan = np.isnan(xg)
            any_nan = is_nan.any(axis=-1)
            clean_x = np.where(is_nan, np.float32(0.0), xg)
            gmax = np.max(np.abs(clean_x), axis=-1)
            gsum = np.sum(clean_x, axis=-1, dtype=np.float32)
            gmax_finite = np.isfinite(gmax)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                raw_inv = np.where(gmax > np.float32(0.0), f127 / gmax, np.float32(0.0))
            nonfinite = any_nan | (~gmax_finite)
            valid_scale = (~nonfinite) & (gmax > np.float32(0.0)) & np.isfinite(raw_inv)

            sa = np.where(
                nonfinite,
                np.float32(np.nan),
                np.where(valid_scale, gmax * inv_127, np.float32(0.0)),
            )
            sx = np.where(nonfinite, np.float32(np.nan), gsum)

            qx = np.zeros((m, 64), dtype=np.int8)
            for r in range(m):
                if valid_scale[r]:
                    qx[r] = np.clip(np.rint(xg[r] * raw_inv[r]), -f127, f127).astype(np.int8)

            qs = w_xor[:, g, :]
            dot_i32 = qx.astype(np.int32) @ qs.astype(np.int32).T
            if dot_i32.size:
                max_abs_dot = max(max_abs_dot, int(np.max(np.abs(dot_i32))))

            sw = scales[:, g].astype(np.float32)
            bw = biases[:, g].astype(np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                beff = f128 * sw + bw
                for r in range(m):
                    if np.isnan(sa[r]):
                        acc[r, :] = np.float32(np.nan)
                    elif sa[r] != np.float32(0.0) or sx[r] != np.float32(0.0):
                        acc[r, :] = (
                            (sa[r] * sw) * dot_i32[r].astype(np.float32)
                            + (beff * sx[r] + acc[r, :])
                        )

    out = partials.sum(axis=0, dtype=np.float32) if split_k > 1 else partials[0]
    return out, max_abs_dot


def _error_metrics(got: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    g = np.asarray(got, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    diff = g - r
    ref_norm = float(np.linalg.norm(r))
    got_norm = float(np.linalg.norm(g))
    if ref_norm == 0.0:
        max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
        return {
            "cos": 1.0 if max_abs == 0.0 else 0.0,
            "rel_rmse": 0.0 if max_abs == 0.0 else float("inf"),
            "nmse": 0.0 if max_abs == 0.0 else float("inf"),
            "max_abs": max_abs,
        }
    nmse = float(np.dot(diff, diff) / (ref_norm * ref_norm))
    rel_rmse = float(np.sqrt(nmse))
    cos = float(np.dot(g, r) / (got_norm * ref_norm)) if got_norm > 0.0 else 0.0
    max_abs = float(np.max(np.abs(diff)))
    return {"cos": cos, "rel_rmse": rel_rmse, "nmse": nmse, "max_abs": max_abs}


def _compile_metal_offline(
    source: str,
    *,
    std: str,
    extra_flags: tuple[str, ...] = (),
) -> None:
    assert shutil.which("xcrun") is not None, "xcrun toolchain required on macOS"
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={std}",
        "-Wall",
        "-Werror",
        *extra_flags,
        "-c",
        "-x",
        "metal",
        "-",
        "-o",
        "/dev/null",
    ]
    proc = subprocess.run(
        cmd,
        input=source,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Metal {std} compile failed (flags={extra_flags}):\n{proc.stderr}\n{proc.stdout}"
    )
    assert proc.stderr.strip() == "", (
        f"Unexpected Metal {std} warnings (flags={extra_flags}):\n{proc.stderr}"
    )


def _make_tiny_cpu_w8(m: int, k: int, n: int, dtype: mx.Dtype = mx.bfloat16):
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((m, k)).astype(np.float32) * 0.2
        w_np = rng.standard_normal((n, k)).astype(np.float32) * 0.05
        x = mx.array(x_np, dtype=dtype)
        w, s, b = mx.quantize(mx.array(w_np, dtype=dtype), group_size=64, bits=8, mode="affine")
        mx.eval(x, w, s, b)
    return x, w, s, b


def _fake_arr(shape: tuple[int, ...], dtype: mx.Dtype) -> SimpleNamespace:
    return SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Exact NumPy integer recentering, affine bias & special-value math tests
# ---------------------------------------------------------------------------


def test_xor_recentering_exhaustive_uint8_to_int8() -> None:
    """(q ^ 0x80) viewed as signed int8 equals int32(q) - 128 for all 256 byte values."""
    q_all = np.arange(256, dtype=np.uint8)
    xor_i8 = (q_all ^ np.uint8(0x80)).view(np.int8)
    expected = q_all.astype(np.int32) - 128
    np.testing.assert_array_equal(xor_i8.astype(np.int32), expected)
    assert int(xor_i8.min()) == -128
    assert int(xor_i8.max()) == 127

    # Packed little-endian uint32 ^ 0x80808080u matches bytewise recentering exactly.
    q4 = q_all.reshape(64, 4).astype(np.uint32)
    packed = q4[:, 0] | (q4[:, 1] << 8) | (q4[:, 2] << 16) | (q4[:, 3] << 24)
    unpacked_i8 = (packed ^ np.uint32(0x80808080)).view(np.int8)
    np.testing.assert_array_equal(unpacked_i8, xor_i8)


@pytest.mark.parametrize("m", [4, 8, 9, 12, 16])
@pytest.mark.parametrize("io_dtype", ["bf16", "fp16"])
def test_cpu_w8a8_inline_accuracy_and_dot_range(m: int, io_dtype: str) -> None:
    """Inline per-group symmetric INT8 quant on 8b/g64 meets cos > 0.9999, NMSE < 1e-4."""
    rng = np.random.default_rng(1000 + m * 17 + (1 if io_dtype == "fp16" else 0))
    k, n = 512, 128
    x_io = _round_io((rng.standard_normal((m, k)) * 0.3).astype(np.float32), io_dtype)
    w_f32 = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    w_u32, q_u8, s8, b8 = _quantize_affine_pack_numpy(w_f32, bits=8, group_size=64, io_dtype=io_dtype)
    w_deq = _dequantize_affine_numpy(q_u8, s8, b8, group_size=64)
    ref = x_io.astype(np.float64) @ w_deq.astype(np.float64).T

    got, max_abs_dot = _reference_w8a8_inline_numpy(x_io, w_u32, s8, b8)
    assert max_abs_dot <= 64 * 127 * 128 < (1 << 23)
    metrics = _error_metrics(got, ref)
    assert metrics["cos"] > 0.9999, f"m={m} dtype={io_dtype} metrics={metrics}"
    assert metrics["nmse"] < 1e-4, f"m={m} dtype={io_dtype} metrics={metrics}"
    assert metrics["rel_rmse"] < 1e-2, f"m={m} dtype={io_dtype} metrics={metrics}"


def test_cpu_exact_bias_term_and_recentering_identity() -> None:
    """Exact unquantized sum_x * fma(128, sw, bw) preserves large bias shifts and grid exactness."""
    rng = np.random.default_rng(42)
    m, k, n = 4, 256, 64
    ng = k // 64
    x = _round_bf16((rng.standard_normal((m, k)) * 0.4).astype(np.float32))
    q_u8 = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
    q4 = q_u8.reshape(n, k // 4, 4).astype(np.uint32)
    w_u32 = q4[..., 0] | (q4[..., 1] << 8) | (q4[..., 2] << 16) | (q4[..., 3] << 24)
    scales = _round_bf16(rng.uniform(0.001, 0.02, size=(n, ng)).astype(np.float32))
    zero_bias = np.zeros((n, ng), dtype=np.float32)
    large_bias = _round_bf16(rng.uniform(-40.0, 40.0, size=(n, ng)).astype(np.float32))

    # Case A: Adding arbitrary affine bias shifts output by exact sum_x @ bias.T.
    y0, _ = _reference_w8a8_inline_numpy(x, w_u32, scales, zero_bias)
    y1, _ = _reference_w8a8_inline_numpy(x, w_u32, scales, large_bias)
    sum_x = x.reshape(m, ng, 64).sum(axis=-1, dtype=np.float32)
    np.testing.assert_allclose(y1 - y0, sum_x @ large_bias.T, rtol=1e-5, atol=1e-3)

    # Case B: Exact INT8 grid activations match FP64 dequant matmul with zero quant error.
    sa_grid = rng.uniform(0.01, 0.2, size=(m, ng)).astype(np.float32)
    qx_grid = rng.integers(-127, 128, size=(m, ng, 64), dtype=np.int32)
    qx_grid[:, :, 0] = 127
    x_exact = (qx_grid.astype(np.float32) * sa_grid[..., None]).reshape(m, k)
    y_got, _ = _reference_w8a8_inline_numpy(x_exact, w_u32, scales, large_bias)
    w_f64 = (
        q_u8.reshape(n, ng, 64).astype(np.float64) * scales[..., None].astype(np.float64)
        + large_bias[..., None].astype(np.float64)
    ).reshape(n, k)
    y_f64 = x_exact.astype(np.float64) @ w_f64.T
    assert _error_metrics(y_got, y_f64)["nmse"] < 1e-13

    # Case C: Midpoint q == 128 -> XOR recentered qs == 0 -> exact sum_x * (128*sw + bw).
    q_mid = np.full((n, k), 128, dtype=np.uint8)
    qm4 = q_mid.reshape(n, k // 4, 4).astype(np.uint32)
    w_mid = qm4[..., 0] | (qm4[..., 1] << 8) | (qm4[..., 2] << 16) | (qm4[..., 3] << 24)
    y_mid, max_dot_mid = _reference_w8a8_inline_numpy(x, w_mid, scales, large_bias)
    assert max_dot_mid == 0
    w_mid_f64 = (
        q_mid.reshape(n, ng, 64).astype(np.float64) * scales[..., None].astype(np.float64)
        + large_bias[..., None].astype(np.float64)
    ).reshape(n, k)
    assert _error_metrics(y_mid, x.astype(np.float64) @ w_mid_f64.T)["nmse"] < 1e-13


@pytest.mark.parametrize("split_k", [2, 4])
def test_cpu_split_k_equivalence_and_empty_slices(split_k: int) -> None:
    """Split-K FP32 partial summation matches split_k=1 and handles small K slices."""
    rng = np.random.default_rng(77 + split_k)
    for k in (128, 512):
        m, n = 6, 64
        x = _round_bf16((rng.standard_normal((m, k)) * 0.25).astype(np.float32))
        w_f32 = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
        w_u32, _, s8, b8 = _quantize_affine_pack_numpy(w_f32, bits=8, group_size=64, io_dtype="bf16")
        y1, _ = _reference_w8a8_inline_numpy(x, w_u32, s8, b8, split_k=1)
        ysk, _ = _reference_w8a8_inline_numpy(x, w_u32, s8, b8, split_k=split_k)
        np.testing.assert_allclose(ysk, y1, rtol=1e-5, atol=1e-5)


def test_cpu_zero_row_absmax_zero_subnormal_extreme_scale_nan_inf() -> None:
    """absmax==0 produces exact 0 (even under extreme BF16 scales); NaN/inf propagate."""
    rng = np.random.default_rng(99)
    m, k, n = 8, 256, 32
    w_fp32 = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    w_u32, _, s8, b8 = _quantize_affine_pack_numpy(w_fp32, bits=8, group_size=64, io_dtype="bf16")

    # Inject extreme BF16 scale in column 0 where 128 * sw overflows FP32 to +inf.
    s8_ext = s8.copy()
    s8_ext[0, 0] = _round_bf16(np.array([1e37], dtype=np.float32))[0]

    x = _round_bf16((rng.standard_normal((m, k)) * 0.2).astype(np.float32))
    x[0, :] = 0.0                    # all-zero row (absmax == 0)
    x[1, :64] = np.float32(1e-40)    # BF16 subnormal group (127 / gmax overflows FP32)
    x[1, 64:] = 0.0
    x[2, 17] = np.float32(np.nan)    # NaN in slice 0
    x[3, 199] = np.float32(np.inf)   # +inf in last split-K slice
    x[4, 135] = np.float32(-np.inf)  # -inf in middle split-K slice

    for sk in (1, 2, 4):
        out, _ = _reference_w8a8_inline_numpy(x, w_u32, s8, b8, split_k=sk)
        assert np.all(out[0] == 0.0), f"sk={sk}: zero row must be exact 0.0"
        assert np.all(np.isfinite(out[1])), f"sk={sk}: subnormal row must stay finite"
        assert np.all(np.isnan(out[2])), f"sk={sk}: NaN row must propagate NaN"
        assert np.all(np.isnan(out[3])), f"sk={sk}: +inf row must propagate NaN"
        assert np.all(np.isnan(out[4])), f"sk={sk}: -inf row must propagate NaN"
        assert np.all(np.isfinite(out[5:])), f"sk={sk}: normal rows must stay finite"

        # All-zero row stays exact 0.0 (no 0 * inf NaN) even when 128 * sw overflows.
        out_ext, _ = _reference_w8a8_inline_numpy(x[:1], w_u32, s8_ext, b8, split_k=sk)
        assert np.all(out_ext[0] == 0.0)


# ---------------------------------------------------------------------------
# 2. Contract, fallback guards, telemetry, occupancy & split-K dispatch tests
# ---------------------------------------------------------------------------


def test_defaults_and_min_rows_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """MIN_ROWS defaults to 4 (covering M=4..16) and env overrides work cleanly."""
    monkeypatch.delenv(w8a8.ENV_MIN_ROWS, raising=False)
    monkeypatch.delenv(w8a8.ENV_MAX_ROWS, raising=False)
    monkeypatch.delenv(w8a8.ENV_MIN_N, raising=False)

    assert w8a8.EXACTNESS_CLASS == "C"
    assert w8a8.BITS == 8
    assert w8a8.GROUP_SIZE == 64
    assert w8a8.MIN_ROWS == 4
    assert w8a8.MAX_ROWS == 16
    assert w8a8.DEFAULT_MIN_N == 512
    assert w8a8.resolved_min_rows() == 4
    assert w8a8.resolved_max_rows() == 16
    assert w8a8.resolved_min_n() == 512

    monkeypatch.setenv(w8a8.ENV_MIN_ROWS, "8")
    assert w8a8.resolved_min_rows() == 8
    monkeypatch.setenv(w8a8.ENV_MIN_ROWS, "not-an-int")
    assert w8a8.resolved_min_rows() == 4


def test_default_off_routes_to_qmm_and_counts_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without MTPLX_SMODE_DENSE_W8A8_INLINE=1, kernel stays OFF and delegates to qmm."""
    monkeypatch.delenv(w8a8.ENV_ENABLED, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    w8a8.reset_telemetry_counters()

    assert w8a8.smode_dense_w8a8_inline_flag_enabled() is False
    assert w8a8.nax_dense_w8a8_inline_enabled() is False

    x, w, s, b = _make_tiny_cpu_w8(4, 128, 64)
    assert w8a8.dense_w8a8_inline_supported(x, w, s, b, min_n=64) is False

    got = w8a8.dense_w8a8_inline_linear(x, w, s, b, min_n=64)
    ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine")
    mx.eval(got, ref)
    assert mx.array_equal(got, ref)

    c = w8a8.telemetry_counters()
    assert c["engaged"] == 0
    assert c["fallback_disabled"] == 1
    assert c["fallback_total"] == 1
    assert w8a8.decline_counters() == {"fallback_disabled": 1}


def test_force_gpu_family_fallback_routes_to_qmm(monkeypatch: pytest.MonkeyPatch) -> None:
    """MTPLX_FORCE_GPU_FAMILY_FALLBACK=1 routes cleanly to mx.quantized_matmul."""
    monkeypatch.setenv(w8a8.ENV_ENABLED, "1")
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    w8a8.reset_telemetry_counters()

    assert w8a8.smode_dense_w8a8_inline_flag_enabled() is True
    assert w8a8.nax_dense_w8a8_inline_enabled() is False

    x, w, s, b = _make_tiny_cpu_w8(4, 128, 64)
    assert w8a8.dense_w8a8_inline_supported(x, w, s, b, min_n=64) is False

    def _boom(*_args, **_kwargs):
        raise AssertionError("NAX Metal kernel must never be built under forced fallback")

    monkeypatch.setattr(w8a8, "_nax_dense_w8a8_inline_kernel", _boom)

    ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine")
    got_lin = w8a8.dense_w8a8_inline_linear(x, w, s, b, min_n=64)
    got_dir = w8a8.nax_dense_w8a8_inline_matmul(x, w, s, b)
    mx.eval(ref, got_lin, got_dir)

    assert mx.array_equal(got_lin, ref)
    assert mx.array_equal(got_dir, ref)

    c = w8a8.telemetry_counters()
    assert c["engaged"] == 0
    assert c["fallback_non_nax"] == 2
    assert c["fallback_forced_gpu_family"] == 2
    assert c["fallback_total"] == 2


@pytest.mark.parametrize(
    ("macos", "arch"),
    [
        ("26.2", "applegpu_g13g"),  # M1
        ("26.2", "applegpu_g14s"),  # M2 Max
        ("26.2", "applegpu_g15s"),  # M3 Max
        ("26.2", "applegpu_g16s"),  # M4 Max
        ("15.5", "applegpu_g17s"),  # M5 on pre-Metal-4 macOS
    ],
)
def test_non_nax_m1_to_m4_fallback(
    monkeypatch: pytest.MonkeyPatch, macos: str, arch: str
) -> None:
    """M1-M4 GPUs and pre-26.2 macOS automatically route to mx.quantized_matmul."""
    assert nax_detect.nax_available_for_platform(macos, arch) is False
    monkeypatch.setenv(w8a8.ENV_ENABLED, "1")
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    w8a8.reset_telemetry_counters()

    x, w, s, b = _make_tiny_cpu_w8(8, 128, 64)
    got = w8a8.dense_w8a8_inline_linear(x, w, s, b, min_n=64)
    ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine")
    mx.eval(got, ref)
    assert mx.array_equal(got, ref)

    c = w8a8.telemetry_counters()
    assert c["engaged"] == 0
    assert c["fallback_non_nax"] == 1
    assert c["fallback_forced_gpu_family"] == 0


def test_target_shapes_m4_to_m16_eligibility_and_mock_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All Qwen4-35B 8b/g64 shapes qualify for M=4..16; split-K and single-launch dispatch match."""
    monkeypatch.setenv(w8a8.ENV_ENABLED, "1")
    monkeypatch.delenv(w8a8.ENV_MIN_ROWS, raising=False)
    monkeypatch.delenv(w8a8.ENV_MAX_ROWS, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    w8a8.reset_telemetry_counters()

    for proj, (k, n) in w8a8.TARGET_SHAPES_QWEN4_35B.items():
        w = _fake_arr((n, k // 4), mx.uint32)
        s = _fake_arr((n, k // 64), mx.bfloat16)
        b = _fake_arr((n, k // 64), mx.bfloat16)
        for m in (4, 5, 8, 9, 12, 16):
            assert w8a8.dense_w8a8_inline_supported(_fake_arr((1, m, k), mx.bfloat16), w, s, b) is True, (
                f"{proj} ({k}x{n}) M={m} should be eligible"
            )
        for bad_m in (1, 2, 3, 17):
            assert w8a8.dense_w8a8_inline_supported(_fake_arr((bad_m, k), mx.bfloat16), w, s, b) is False

    # Reject wrong bits, group size, mode, biases, dtypes, alignment, narrow N.
    ok_x = _fake_arr((4, 2048), mx.bfloat16)
    ok_w = _fake_arr((512, 512), mx.uint32)
    ok_s = _fake_arr((512, 32), mx.bfloat16)
    ok_b = _fake_arr((512, 32), mx.bfloat16)
    assert w8a8.dense_w8a8_inline_supported(ok_x, ok_w, ok_s, ok_b) is True
    assert w8a8.dense_w8a8_inline_supported(ok_x, ok_w, ok_s, ok_b, bits=4) is False
    assert w8a8.dense_w8a8_inline_supported(ok_x, ok_w, ok_s, ok_b, group_size=32) is False
    assert w8a8.dense_w8a8_inline_supported(ok_x, ok_w, ok_s, ok_b, mode="mxfp4") is False
    assert w8a8.dense_w8a8_inline_supported(ok_x, ok_w, ok_s, None) is False
    assert w8a8.dense_w8a8_inline_supported(ok_x, ok_w, ok_s, _fake_arr((512, 16), mx.bfloat16)) is False
    assert w8a8.dense_w8a8_inline_supported(_fake_arr((4, 2048), mx.float32), ok_w, ok_s, ok_b) is False
    assert w8a8.dense_w8a8_inline_supported(ok_x, _fake_arr((512, 512), mx.int32), ok_s, ok_b) is False
    assert w8a8.dense_w8a8_inline_supported(ok_x, ok_w, _fake_arr((512, 32), mx.float16), ok_b) is False
    assert w8a8.dense_w8a8_inline_supported(
        _fake_arr((4, 96), mx.bfloat16), _fake_arr((512, 24), mx.uint32), ok_s, ok_b
    ) is False
    assert w8a8.dense_w8a8_inline_supported(
        ok_x, _fake_arr((256, 512), mx.uint32), _fake_arr((256, 32), mx.bfloat16), _fake_arr((256, 32), mx.bfloat16)
    ) is False

    # Mock kernel factory verifying both split_k=1 and split_k=4 partial reduction.
    launches: list[dict[str, Any]] = []

    def _fake_kernel_factory(dtype, bm, n_sgs, sg_n, split_k=1):
        bn = n_sgs * sg_n
        threads = n_sgs * 32
        out_dtype = dtype if split_k == 1 else mx.float32

        def _launch(**kwargs):
            launches.append(
                {"dtype": dtype, "bm": bm, "n_sgs": n_sgs, "sg_n": sg_n, "split_k": split_k, **kwargs}
            )
            osh = kwargs["output_shapes"][0]
            odt = kwargs["output_dtypes"][0]
            with mx.stream(mx.cpu):
                return (mx.ones(osh, dtype=odt),)

        return _launch, bn, threads, out_dtype

    monkeypatch.setattr(w8a8, "_nax_dense_w8a8_inline_kernel", _fake_kernel_factory)

    # M=4 -> BM=8, K=128 -> split_k=1 single launch.
    x4, w4, s4, b4 = _make_tiny_cpu_w8(4, 128, 512, dtype=mx.float16)
    with mx.stream(mx.cpu):
        y4 = w8a8.dense_w8a8_inline_linear(x4.reshape(1, 4, 128), w4, s4, b4)
        mx.eval(y4)
    assert len(launches) == 1
    assert launches[0]["bm"] == 8
    assert launches[0]["split_k"] == 1
    assert launches[0]["grid"][2] == 1
    assert launches[0]["output_dtypes"] == [mx.float16]
    assert y4.shape == (1, 4, 512) and y4.dtype == mx.float16

    # M=12 -> BM=16, explicit split_k=4 -> FP32 partial sum back to bfloat16 (4 * 1.0 == 4.0).
    x12, w12, s12, b12 = _make_tiny_cpu_w8(12, 256, 512, dtype=mx.bfloat16)
    with mx.stream(mx.cpu):
        y12 = w8a8.dense_w8a8_inline_linear(x12.reshape(1, 12, 256), w12, s12, b12, split_k=4)
        mx.eval(y12)
    assert len(launches) == 2
    assert launches[1]["bm"] == 16
    assert launches[1]["split_k"] == 4
    assert launches[1]["grid"][2] == 4
    assert launches[1]["output_shapes"] == [(4, 12, 512)]
    assert launches[1]["output_dtypes"] == [mx.float32]
    assert y12.shape == (1, 12, 512) and y12.dtype == mx.bfloat16
    assert float(y12[0, 0, 0].item()) == 4.0

    # Ineligible M=3 records fallback_shape_or_dtype.
    x3, _, _, _ = _make_tiny_cpu_w8(3, 128, 512, dtype=mx.float16)
    with mx.stream(mx.cpu):
        _ = w8a8.dense_w8a8_inline_linear(x3, w4, s4, b4)
    c = w8a8.telemetry_counters()
    assert c["engaged"] == 2
    assert c["rows_total"] == 16
    assert c["fallback_shape_or_dtype"] == 1


def test_nax_verify_qmm_w8a8_helpers_and_q4_min_n(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify smode_w8a8_supported, smode_verify_w8a8_linear, and smode_verify_q4_linear min_n."""
    assert nvq.DEFAULT_MIN_N == 8192

    # Build real QuantizedLinear modules on CPU (bf16 & fp16 scales/biases, plus default fp32).
    def _make_ql(
        in_d: int,
        out_d: int,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        bias: bool = False,
        group_size: int = 64,
        bits: int = 8,
    ) -> nn.QuantizedLinear:
        lin = nn.Linear(in_d, out_d, bias=bias)
        lin.set_dtype(dtype)
        return nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode="affine")

    with mx.stream(mx.cpu):
        ql_ok = _make_ql(128, 512, dtype=mx.bfloat16)
        ql_fp16 = _make_ql(128, 512, dtype=mx.float16)
        ql_f32_scales = nn.QuantizedLinear(128, 512, bias=False, group_size=64, bits=8, mode="affine")
        ql_bias = _make_ql(128, 512, bias=True)
        ql_q4 = _make_ql(128, 512, bits=4)
        ql_g32 = _make_ql(128, 512, group_size=32)
        ql_had = _make_ql(128, 512)
        ql_had.hadamard_in_signs = mx.ones((128,), dtype=mx.int8)
        ql_lut4 = _make_ql(128, 512)
        ql_lut4.lut4_weight = mx.zeros((512, 16), dtype=mx.uint32)
        emb = nn.QuantizedEmbedding(512, 128, group_size=64, bits=8, mode="affine")
        emb.scales = emb.scales.astype(mx.bfloat16)
        emb.biases = emb.biases.astype(mx.bfloat16)
        x4 = mx.zeros((1, 4, 128), dtype=mx.bfloat16)
        x4_fp16 = mx.zeros((1, 4, 128), dtype=mx.float16)
        x3 = mx.zeros((1, 3, 128), dtype=mx.bfloat16)
        mx.eval(x4, x4_fp16, x3)

    # Disabled by default -> False.
    monkeypatch.delenv(w8a8.ENV_ENABLED, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    assert nvq.smode_w8a8_supported(x4, ql_ok) is False

    # Enable flag + mock NAX GPU ready.
    monkeypatch.setenv(w8a8.ENV_ENABLED, "1")
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

    assert nvq.smode_w8a8_supported(x4, ql_ok) is True
    assert nvq.smode_w8a8_supported(x4_fp16, ql_fp16) is True
    assert nvq.smode_w8a8_supported(x4, ql_fp16) is False
    assert nvq.smode_w8a8_supported(x4, ql_f32_scales) is False
    assert nvq.smode_w8a8_supported(x3, ql_ok) is False
    assert nvq.smode_w8a8_supported(x4, ql_bias) is False
    assert nvq.smode_w8a8_supported(x4, ql_q4) is False
    assert nvq.smode_w8a8_supported(x4, ql_g32) is False
    assert nvq.smode_w8a8_supported(x4, ql_had) is False
    assert nvq.smode_w8a8_supported(x4, ql_lut4) is False
    assert nvq.smode_w8a8_supported(x4, emb) is False
    assert nvq.smode_w8a8_supported(x4, None) is False

    # Forced fallback turns smode_w8a8_supported False.
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert nvq.smode_w8a8_supported(x4, ql_ok) is False
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    # Disabled fallback on CPU matches module(x) exactly.
    monkeypatch.delenv(w8a8.ENV_ENABLED, raising=False)
    with mx.stream(mx.cpu):
        got_fb = nvq.smode_verify_w8a8_linear(x4, ql_ok)
        ref_fb = ql_ok(x4)
        mx.eval(got_fb, ref_fb)
    assert mx.array_equal(got_fb, ref_fb)
    monkeypatch.setenv(w8a8.ENV_ENABLED, "1")

    # smode_verify_w8a8_linear forwards to dense_w8a8_inline_linear with module tensors.
    called: list[dict[str, Any]] = []

    def _spy_w8(x, weight, scales, biases, **kwargs):
        called.append({"x": x, "w": weight, "s": scales, "b": biases, **kwargs})
        with mx.stream(mx.cpu):
            return mx.zeros((*x.shape[:-1], int(weight.shape[0])), dtype=x.dtype)

    monkeypatch.setattr(w8a8, "dense_w8a8_inline_linear", _spy_w8)
    out = nvq.smode_verify_w8a8_linear(x4, ql_ok, min_n=512, split_k=2)
    assert len(called) == 1
    assert called[0]["bits"] == 8 and called[0]["group_size"] == 64
    assert called[0]["min_n"] == 512 and called[0]["split_k"] == 2
    assert out.shape == (1, 4, 512)

    # smode_verify_q4_linear keeps DEFAULT_MIN_N=8192 when min_n is None,
    # and routes N=2048/4096 to nax_q4_matmul when min_n=2048 is explicitly given.
    q4_calls: list[tuple[int, int]] = []
    monkeypatch.delenv(nvq.ENV_NAX_INT8, raising=False)
    monkeypatch.delenv(nvq.ENV_NAX_MIN_N, raising=False)
    monkeypatch.setattr(
        nvq,
        "nax_q4_matmul",
        lambda x, w, s, b, *, group_size=64: (
            q4_calls.append((int(x.shape[-2]), int(w.shape[0])))
            or mx.zeros((*x.shape[:-1], int(w.shape[0])), dtype=x.dtype)
        ),
    )
    with mx.stream(mx.cpu):
        xw = mx.zeros((1, 8, 64), dtype=mx.bfloat16)
        w2k, s2k, b2k = mx.quantize(mx.zeros((2048, 64), dtype=mx.bfloat16), group_size=64, bits=4)
        mx.eval(xw, w2k, s2k, b2k)
        _ = nvq.smode_verify_q4_linear(xw, (w2k, s2k, b2k, 64))
        assert q4_calls == [], "Default min_n=8192 must keep N=2048 on qmm fallback"
        _ = nvq.smode_verify_q4_linear(xw, (w2k, s2k, b2k, 64), min_n=2048)
        assert q4_calls == [(8, 2048)], "Explicit min_n=2048 must route N=2048 to nax_q4_matmul"


# ---------------------------------------------------------------------------
# 3. Occupancy, TG memory (<= 18432 B), thread ceiling (<= 256 << 704)
# ---------------------------------------------------------------------------


def test_tile_selector_occupancy_tg_memory_and_threads() -> None:
    """All tiles satisfy TG <= 18432 B, threads <= 256 << 704, and >= 80 TGs for K >= 2048."""
    for narrow in (False, True):
        for m in (4, 8, 9, 12, 16):
            for k in (512, 2048, 4096):
                for n in (512, 1024, 2048, 4096, 8192, 12288, 16384, 65536, 248320):
                    bm, n_sgs, sg_n, sk = w8a8.select_w8a8_tile(
                        m, n, k, narrow_tiles=narrow
                    )
                    threads = n_sgs * 32
                    assert bm == (8 if m <= 8 else 16)
                    assert 32 <= threads <= 256
                    assert threads < 704
                    assert bm % n_sgs == 0
                    assert sg_n in (16, 32)
                    assert sk in (1, 2, 4)
                    tg_bytes = w8a8.estimate_tg_bytes(bm, n_sgs, sg_n)
                    assert tg_bytes <= 18432, f"({bm},{n_sgs},{sg_n}) uses {tg_bytes} B > 18432 B"
                    assert tg_bytes % 16 == 0

    # Verify M5 Max (40 GPU cores) saturation: >= 80 TGs across all key Qwen4-35B shapes.
    expected_sk = {
        (2048, 4096): 4,    # 32 * 4 = 128 TGs (BN=64)
        (4096, 2048): 2,    # 64 * 2 = 128 TGs (BN=64)
        (8192, 2048): 1,    # 128 * 1 = 128 TGs (BN=64)
        (248320, 2048): 1,  # 3880 * 1 = 3880 TGs (BN=64)
    }
    for (n, k), want_sk in expected_sk.items():
        for m in (4, 8, 12, 16):
            bm, n_sgs, sg_n, sk = w8a8.select_w8a8_tile(m, n, k, narrow_tiles=False)
            bn = n_sgs * sg_n
            total_tgs = ((n + bn - 1) // bn) * sk
            assert bn == 64
            assert sk == want_sk, f"N={n}, K={k}, M={m}: got sk={sk}, want {want_sk}"
            assert total_tgs >= 80, f"N={n}, K={k}, M={m}: only {total_tgs} TGs (< 80)"

    # Static scanner used across repository for Apple7/M1 704-thread ceiling.
    from tests.test_metal_thread_ceiling_m1 import scan_python_source

    src = (ROOT / MODULE_REL).read_text(encoding="utf-8")
    unguarded = [site for site in scan_python_source(MODULE_REL, src) if not site.guarded]
    assert not unguarded, f"Unguarded >704 thread sites found: {unguarded}"


# ---------------------------------------------------------------------------
# 4. Offline xcrun Metal 3.1 & Metal 4.0 compile (device + constant buffers)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    ("bm", "n_sgs", "sg_n", "split_k"),
    [
        (8, 1, 16, 4),   # shared_expert gate/up M=4..8 (32 threads, sk=4)
        (8, 2, 16, 1),   # shared_expert down M=4..8 (64 threads, sk=1)
        (8, 4, 16, 1),   # in_proj_qkv / q_proj M=4..8 (128 threads, sk=1)
        (8, 4, 16, 2),   # in_proj_z M=4..8 (128 threads, sk=2)
        (8, 4, 16, 4),   # out_proj / o_proj M=4..8 (128 threads, sk=4)
        (8, 2, 32, 1),   # lm_head M=4..8 (64 threads, sk=1)
        (8, 8, 16, 1),   # wide dense M=4..8 (256 threads, sk=1)
        (16, 1, 16, 4),  # shared_expert gate/up M=9..16 (32 threads, sk=4)
        (16, 2, 16, 1),  # shared_expert down M=9..16 (64 threads, sk=1)
        (16, 4, 16, 1),  # in_proj_qkv / q_proj M=9..16 (128 threads, sk=1)
        (16, 4, 16, 2),  # in_proj_z M=9..16 (128 threads, sk=2)
        (16, 4, 16, 4),  # out_proj / o_proj M=9..16 (128 threads, sk=4)
        (16, 2, 32, 1),  # lm_head M=9..16 (64 threads, sk=1)
        (16, 8, 16, 1),  # wide dense M=9..16 (256 threads, sk=1)
    ],
)
def test_offline_metal_compile_m4_mpp_and_m31(
    dtype: mx.Dtype, bm: int, n_sgs: int, sg_n: int, split_k: int
) -> None:
    """Offline xcrun Metal compile passes -Wall -Werror on Metal 4.0 MPP and Metal 3.1."""
    body = w8a8.build_metal_source(dtype, bm, n_sgs, sg_n, split_k=split_k)
    assert "[&]" not in body and "[=]" not in body, "Metal 3.1 forbids lambda captures"

    # 1. Metal 4.0 MPP path (assert MTPLX_HAS_METAL4_MPP == 1).
    src_m4 = (
        w8a8.build_standalone_metal_translation_unit(
            dtype, bm, n_sgs, sg_n, split_k=split_k, use_mpp=True, m=bm, k=2048, n=2048
        )
        + "\n#if !MTPLX_HAS_METAL4_MPP\n"
        + '#error "Expected MTPLX_HAS_METAL4_MPP == 1 under Metal 4.0 + __HAVE_TENSOR__"\n'
        + "#endif\n"
    )
    _compile_metal_offline(src_m4, std="metal4.0", extra_flags=("-D__HAVE_TENSOR__=1",))

    # 2. Metal 3.1 with runtime use_mpp=True header (must auto-guard to MPP == 0).
    src_m31 = (
        w8a8.build_standalone_metal_translation_unit(
            dtype, bm, n_sgs, sg_n, split_k=split_k, use_mpp=True, m=bm, k=2048, n=2048
        )
        + "\n#if MTPLX_HAS_METAL4_MPP\n"
        + '#error "Expected MTPLX_HAS_METAL4_MPP == 0 under Metal 3.1"\n'
        + "#endif\n"
    )
    _compile_metal_offline(src_m31, std="metal3.1")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("split_k", [1, 2, 4])
def test_offline_metal_compile_constant_address_space(
    dtype: mx.Dtype, split_k: int
) -> None:
    """Regression guard: compiles cleanly when MLX binds small read-only buffers as constant."""
    for addr_space in (
        "constant",
        {"x": "constant", "w": "device", "scales": "constant", "biases": "constant"},
    ):
        src_m4 = w8a8.build_standalone_metal_translation_unit(
            dtype, 8, 4, 16, split_k=split_k, use_mpp=True, addr_space=addr_space, m=4, k=512, n=512
        )
        _compile_metal_offline(src_m4, std="metal4.0", extra_flags=("-D__HAVE_TENSOR__=1",))

        src_m31 = w8a8.build_standalone_metal_translation_unit(
            dtype, 8, 4, 16, split_k=split_k, use_mpp=True, addr_space=addr_space, m=4, k=512, n=512
        )
        _compile_metal_offline(src_m31, std="metal3.1")


# ---------------------------------------------------------------------------
# 5. Syntax & Law 4 clean-room hygiene
# ---------------------------------------------------------------------------


def test_py_compile_and_law4_hygiene() -> None:
    """Zero external engine names and zero em dashes across touched/new modules."""
    patterns = [
        re.compile(r"\b" + re.escape("".join(parts)) + r"\b", re.IGNORECASE)
        for parts in _DISALLOWED_ENGINE_PARTS
    ]
    for rel in (MODULE_REL, VERIFY_QMM_REL, TEST_REL):
        path = ROOT / rel
        py_compile.compile(str(path), doraise=True)
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found disallowed em dash (U+2014) in {rel}"
        for pat in patterns:
            match = pat.search(text)
            assert match is None, f"Found disallowed external name {match.group(0)!r} in {rel}"


# ---------------------------------------------------------------------------
# 6. Lead GPU CLI: --gpu-parity and --gpu-bench (run under gpu-model.lock)
# ---------------------------------------------------------------------------


def _read_thermal_pressure() -> str:
    """Best-effort read-only macOS thermal pressure probe (never touches thermalforge)."""
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.xcpm.thermal_level"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return f"thermal_level={proc.stdout.strip()}"
    except Exception:
        pass
    return "unknown"


def _require_nax_gpu() -> None:
    mx.set_default_device(mx.gpu)
    if not (mx.metal.is_available() and nax_detect.nax_available()):
        raise RuntimeError(
            f"Apple M5+ NAX GPU required (metal={mx.metal.is_available()}, "
            f"arch={nax_detect.gpu_architecture()}, forced_fallback={nax_detect.gpu_family_fallback_forced()})"
        )


def run_gpu_parity(*, json_path: str | None = None) -> dict[str, Any]:
    """Run live GPU parity checks across M=(4,8,12,16), BF16/FP16, zero rows & extreme scales."""
    _require_nax_gpu()
    shapes = (
        (2048, 4096),
        (4096, 2048),
        (8192, 2048),
        (2064, 2048),  # non-tile-multiple N tail guard
    )
    rows_list = (4, 8, 12, 16)
    dtypes = (("bf16", mx.bfloat16), ("fp16", mx.float16))
    results: list[dict[str, Any]] = []
    failures: list[str] = []

    print(
        f"{'dtype':<5} {'case':<14} {'M':>2} {'N':>6} {'K':>4} {'tile':<12} "
        f"{'cos':>10} {'rel_rmse':>10} {'max_abs':>10} {'status':<6}"
    )
    print("-" * 88)

    for dt_name, dt in dtypes:
        dt_seed = 0 if dt_name == "bf16" else 10000
        for n, k in shapes:
            seed_w = dt_seed + n * 7 + k
            wf = (mx.random.normal((n, k), key=mx.random.key(seed_w)) * 0.04).astype(dt)
            w, s, b = mx.quantize(wf, group_size=64, bits=8, mode="affine")
            mx.eval(w, s, b)
            del wf

            for m in rows_list:
                bm, n_sgs, sg_n, sk = w8a8.select_w8a8_tile(m, n, k)
                tile_str = f"{bm}x{n_sgs * sg_n}_sk{sk}"
                seed_x = dt_seed + m * 101 + n * 3 + k
                x = (mx.random.normal((1, m, k), key=mx.random.key(seed_x)) * 0.3).astype(dt)
                mx.eval(x)

                got = w8a8.nax_dense_w8a8_inline_matmul(x, w, s, b)
                ref = mx.quantized_matmul(
                    x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine"
                )
                mx.eval(got, ref)
                met = _error_metrics(
                    np.array(got.astype(mx.float32)),
                    np.array(ref.astype(mx.float32)),
                )
                ok = (
                    got.shape == ref.shape == (1, m, n)
                    and got.dtype == dt
                    and met["cos"] > 0.9995
                    and np.isfinite(met["max_abs"])
                )
                row = {
                    "dtype": dt_name,
                    "case": "normal",
                    "m": m,
                    "n": n,
                    "k": k,
                    "tile": tile_str,
                    "split_k": sk,
                    **{kk: round(vv, 8) for kk, vv in met.items()},
                    "ok": ok,
                }
                results.append(row)
                if not ok:
                    failures.append(f"{dt_name} normal M={m} N={n} K={k}: cos={met['cos']}")
                print(
                    f"{dt_name:<5} {'normal':<14} {m:>2} {n:>6} {k:>4} {tile_str:<12} "
                    f"{met['cos']:>10.7f} {met['rel_rmse']:>10.6f} {met['max_abs']:>10.5f} "
                    f"{'PASS' if ok else 'FAIL':<6}"
                )

            # Edge cases at M=4 and M=12: all-zero row, extreme per-row/group scales, NaN row.
            for m in (4, 12):
                bm, n_sgs, sg_n, sk = w8a8.select_w8a8_tile(m, n, k)
                tile_str = f"{bm}x{n_sgs * sg_n}_sk{sk}"
                rng = np.random.default_rng(dt_seed + m * 503 + n + k)
                x_np = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
                x_np[0, :] = 0.0  # all-zero row
                x_np[1, :] *= 1e-3
                x_np[2, :64] *= 50.0
                x_np[2, 64:] *= 1e-2
                if dt_name == "bf16":
                    x_np[3, :64] = 1e-40  # subnormal group
                    x_np[3, 64:] = 0.0
                x_edge = mx.array(x_np, dtype=dt)
                got_e = w8a8.nax_dense_w8a8_inline_matmul(x_edge, w, s, b)
                ref_e = mx.quantized_matmul(
                    x_edge, w, s, b, transpose=True, group_size=64, bits=8, mode="affine"
                )
                mx.eval(got_e, ref_e)
                got_e_np = np.array(got_e.astype(mx.float32))
                ref_e_np = np.array(ref_e.astype(mx.float32))
                zero_ok = bool(np.all(got_e_np[0] == 0.0))
                finite_ok = bool(np.all(np.isfinite(got_e_np)))
                met_e = _error_metrics(got_e_np[1:3], ref_e_np[1:3])
                ok_e = zero_ok and finite_ok and met_e["cos"] > 0.9995
                results.append(
                    {
                        "dtype": dt_name,
                        "case": "zero_extreme",
                        "m": m,
                        "n": n,
                        "k": k,
                        "tile": tile_str,
                        "split_k": sk,
                        "zero_row_exact": zero_ok,
                        "all_finite": finite_ok,
                        **{kk: round(vv, 8) for kk, vv in met_e.items()},
                        "ok": ok_e,
                    }
                )
                if not ok_e:
                    failures.append(
                        f"{dt_name} zero_extreme M={m} N={n} K={k}: "
                        f"zero={zero_ok} finite={finite_ok} cos={met_e['cos']}"
                    )
                print(
                    f"{dt_name:<5} {'zero_extreme':<14} {m:>2} {n:>6} {k:>4} {tile_str:<12} "
                    f"{met_e['cos']:>10.7f} {met_e['rel_rmse']:>10.6f} {met_e['max_abs']:>10.5f} "
                    f"{'PASS' if ok_e else 'FAIL':<6}"
                )

                # NaN isolation check: row 0 has NaN, rows 1..M-1 remain finite.
                x_nan_np = x_np.copy()
                x_nan_np[0, 17] = np.nan
                out_nan = w8a8.nax_dense_w8a8_inline_matmul(mx.array(x_nan_np, dtype=dt), w, s, b)
                mx.eval(out_nan)
                out_nan_np = np.array(out_nan.astype(mx.float32))
                ok_nan = bool(np.all(np.isnan(out_nan_np[0])) and np.all(np.isfinite(out_nan_np[1:])))
                results.append(
                    {
                        "dtype": dt_name,
                        "case": "nan_row",
                        "m": m,
                        "n": n,
                        "k": k,
                        "tile": tile_str,
                        "split_k": sk,
                        "ok": ok_nan,
                    }
                )
                if not ok_nan:
                    failures.append(f"{dt_name} nan_row M={m} N={n} K={k}")

            del w, s, b
            mx.clear_cache()

    # Extreme weight scale check on (N=2048, K=4096) in BF16 and FP16.
    for dt_name, dt in dtypes:
        n, k, m = 2048, 4096, 8
        rng = np.random.default_rng(8800 + (0 if dt_name == "bf16" else 1))
        col_scale = (10.0 ** rng.uniform(-3.0, 1.5, size=(n, 1))).astype(np.float32)
        wf_np = rng.standard_normal((n, k)).astype(np.float32) * col_scale
        if dt_name == "fp16":
            wf_np = np.clip(wf_np, -1000.0, 1000.0)
        w, s, b = mx.quantize(mx.array(wf_np, dtype=dt), group_size=64, bits=8, mode="affine")
        x = mx.array((rng.standard_normal((m, k)) * 0.1).astype(np.float32), dtype=dt)
        mx.eval(x, w, s, b)
        got = w8a8.nax_dense_w8a8_inline_matmul(x, w, s, b)
        ref = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine")
        mx.eval(got, ref)
        met = _error_metrics(np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32)))
        ok = met["cos"] > 0.9995 and np.isfinite(met["max_abs"])
        results.append(
            {
                "dtype": dt_name,
                "case": "extreme_wscale",
                "m": m,
                "n": n,
                "k": k,
                "tile": "8x64_sk4",
                "split_k": 4,
                **{kk: round(vv, 8) for kk, vv in met.items()},
                "ok": ok,
            }
        )
        if not ok:
            failures.append(f"{dt_name} extreme_wscale: cos={met['cos']}")
        del w, s, b, x
        mx.clear_cache()

    payload = {
        "mode": "gpu_parity",
        "architecture": nax_detect.gpu_architecture(),
        "total_cases": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "failed": len(failures),
        "failures": failures,
        "results": results,
    }
    print(json.dumps(payload, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else o.item() if isinstance(o, np.generic) else str(o)))
    if json_path:
        Path(json_path).write_text(
            json.dumps(payload, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else o.item() if isinstance(o, np.generic) else str(o)) + "\n",
            encoding="utf-8",
        )
    return payload


def run_gpu_bench(
    *,
    dtype_name: str = "bf16",
    warmup: int = 10,
    iters: int = 40,
    include_sk1: bool = False,
    json_path: str | None = None,
) -> dict[str, Any]:
    """Benchmark 40L Qwen4-35B dense stack at M=(4,8,12,16): 8b qmm vs W8A8 NAX vs Q4 NAX."""
    _require_nax_gpu()
    dt = mx.bfloat16 if dtype_name == "bf16" else mx.float16
    rows_list = (4, 8, 12, 16)
    therm_start = _read_thermal_pressure()

    # Deduplicate weight generation across identical (N, K) shapes (e.g. qkv/q_proj, out/o_proj).
    unique_shapes = sorted({(n, k) for _, _, n, k in QWEN4_35B_DENSE_STACK})
    per_shape: dict[tuple[int, int, int], dict[str, Any]] = {}

    for n, k in unique_shapes:
        wf = (mx.random.normal((n, k), key=mx.random.key(n * 13 + k)) * 0.04).astype(dt)
        w8, s8, b8 = mx.quantize(wf, group_size=64, bits=8, mode="affine")
        w4, s4, b4 = mx.quantize(wf, group_size=64, bits=4, mode="affine")
        mx.eval(w8, s8, b8, w4, s4, b4)
        del wf

        for m in rows_list:
            x = (mx.random.normal((m, k), key=mx.random.key(m * 97 + n + k)) * 0.3).astype(dt)
            mx.eval(x)
            bm, n_sgs, sg_n, sk = w8a8.select_w8a8_tile(m, n, k)

            arms: list[tuple[str, Any]] = [
                (
                    "qmm_8b",
                    lambda x=x, w=w8, s=s8, b=b8: mx.quantized_matmul(
                        x, w, s, b, transpose=True, group_size=64, bits=8, mode="affine"
                    ),
                ),
                (
                    "w8a8_inline",
                    lambda x=x, w=w8, s=s8, b=b8: w8a8.nax_dense_w8a8_inline_matmul(x, w, s, b),
                ),
                (
                    "nax_q4_shadow",
                    lambda x=x, w=w4, s=s4, b=b4: nvq.nax_q4_matmul(x, w, s, b, group_size=64),
                ),
            ]
            if include_sk1 and sk > 1:
                arms.append(
                    (
                        "w8a8_sk1",
                        lambda x=x, w=w8, s=s8, b=b8: w8a8.nax_dense_w8a8_inline_matmul(
                            x, w, s, b, split_k=1
                        ),
                    )
                )

            for _ in range(warmup):
                for _tag, fn in arms:
                    mx.eval(fn())

            samples: dict[str, list[float]] = {tag: [] for tag, _ in arms}
            for step in range(iters):
                shift = step % len(arms)
                for tag, fn in arms[shift:] + arms[:shift]:
                    t0 = time.perf_counter()
                    mx.eval(fn())
                    samples[tag].append((time.perf_counter() - t0) * 1e3)

            qmm_ms = float(np.median(samples["qmm_8b"]))
            w8_ms = float(np.median(samples["w8a8_inline"]))
            q4_ms = float(np.median(samples["nax_q4_shadow"]))
            entry: dict[str, Any] = {
                "tile": f"{bm}x{n_sgs * sg_n}_sk{sk}",
                "split_k": sk,
                "qmm_8b_ms": qmm_ms,
                "w8a8_inline_ms": w8_ms,
                "nax_q4_shadow_ms": q4_ms,
                "w8a8_vs_qmm_x": qmm_ms / w8_ms if w8_ms > 0 else 0.0,
                "q4_vs_qmm_x": qmm_ms / q4_ms if q4_ms > 0 else 0.0,
                "w8a8_vs_q4_x": q4_ms / w8_ms if w8_ms > 0 else 0.0,
            }
            if "w8a8_sk1" in samples:
                sk1_ms = float(np.median(samples["w8a8_sk1"]))
                entry["w8a8_sk1_ms"] = sk1_ms
                entry["sk_gain_x"] = sk1_ms / w8_ms if w8_ms > 0 else 0.0
            per_shape[(m, n, k)] = entry
            del x

        del w8, s8, b8, w4, s4, b4
        mx.clear_cache()

    therm_end = _read_thermal_pressure()

    rows_out: list[dict[str, Any]] = []
    totals_out: list[dict[str, Any]] = []

    print(
        f"\nQwen4-35B 40L Dense Verify Stack ({dtype_name}, warmup={warmup}, iters={iters}, "
        f"thermal {therm_start} -> {therm_end})"
    )
    print(
        f"{'M':>2} {'projection':<16} {'cnt':>3} {'shape':<12} {'tile':<11} "
        f"{'qmm8(ms)':>9} {'w8a8(ms)':>9} {'q4(ms)':>9} "
        f"{'tot_qmm8':>9} {'tot_w8a8':>9} {'tot_q4':>9} {'w8/qmm':>7}"
    )
    print("-" * 116)

    for m in rows_list:
        tot_qmm = 0.0
        tot_w8 = 0.0
        tot_q4 = 0.0
        for name, cnt, n, k in QWEN4_35B_DENSE_STACK:
            e = per_shape[(m, n, k)]
            t_qmm = cnt * e["qmm_8b_ms"]
            t_w8 = cnt * e["w8a8_inline_ms"]
            t_q4 = cnt * e["nax_q4_shadow_ms"]
            tot_qmm += t_qmm
            tot_w8 += t_w8
            tot_q4 += t_q4
            rec = {
                "m": m,
                "projection": name,
                "count": cnt,
                "n": n,
                "k": k,
                "tile": e["tile"],
                "split_k": e["split_k"],
                "qmm_8b_ms": round(e["qmm_8b_ms"], 4),
                "w8a8_inline_ms": round(e["w8a8_inline_ms"], 4),
                "nax_q4_shadow_ms": round(e["nax_q4_shadow_ms"], 4),
                "total_qmm_8b_ms": round(t_qmm, 3),
                "total_w8a8_inline_ms": round(t_w8, 3),
                "total_nax_q4_shadow_ms": round(t_q4, 3),
                "speedup_w8a8_vs_qmm_8b": round(e["w8a8_vs_qmm_x"], 3),
                "speedup_nax_q4_vs_qmm_8b": round(e["q4_vs_qmm_x"], 3),
                "speedup_w8a8_vs_nax_q4": round(e["w8a8_vs_q4_x"], 3),
            }
            if "w8a8_sk1_ms" in e:
                rec["w8a8_sk1_ms"] = round(e["w8a8_sk1_ms"], 4)
                rec["split_k_gain_x"] = round(e["sk_gain_x"], 3)
            rows_out.append(rec)
            print(
                f"{m:>2} {name:<16} {cnt:>3} {f'{n}x{k}':<12} {e['tile']:<11} "
                f"{e['qmm_8b_ms']:>9.4f} {e['w8a8_inline_ms']:>9.4f} {e['nax_q4_shadow_ms']:>9.4f} "
                f"{t_qmm:>9.3f} {t_w8:>9.3f} {t_q4:>9.3f} {e['w8a8_vs_qmm_x']:>6.2f}x"
            )
        tot_rec = {
            "m": m,
            "total_qmm_8b_ms": round(tot_qmm, 3),
            "total_w8a8_inline_ms": round(tot_w8, 3),
            "total_nax_q4_shadow_ms": round(tot_q4, 3),
            "speedup_w8a8_vs_qmm_8b": round(tot_qmm / tot_w8 if tot_w8 > 0 else 0.0, 3),
            "speedup_nax_q4_vs_qmm_8b": round(tot_qmm / tot_q4 if tot_q4 > 0 else 0.0, 3),
            "saved_vs_qmm_8b_ms": round(tot_qmm - tot_w8, 3),
        }
        totals_out.append(tot_rec)
        print(
            f"{m:>2} {'TOTAL':<16} {111:>3} {'40L+lm_head':<12} {'-':<11} "
            f"{'-':>9} {'-':>9} {'-':>9} "
            f"{tot_qmm:>9.3f} {tot_w8:>9.3f} {tot_q4:>9.3f} {tot_rec['speedup_w8a8_vs_qmm_8b']:>6.2f}x"
        )
        print("-" * 116)

    payload = {
        "mode": "gpu_bench",
        "architecture": nax_detect.gpu_architecture(),
        "dtype": dtype_name,
        "warmup": warmup,
        "iters": iters,
        "thermal_start": therm_start,
        "thermal_end": therm_end,
        "totals": totals_out,
        "rows": rows_out,
    }
    print(json.dumps(payload, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else o.item() if isinstance(o, np.generic) else str(o)))
    if json_path:
        Path(json_path).write_text(
            json.dumps(payload, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else o.item() if isinstance(o, np.generic) else str(o)) + "\n",
            encoding="utf-8",
        )
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="W8A8 inline NAX dense verify GPU parity and benchmark runner."
    )
    parser.add_argument("--gpu-parity", action="store_true", help="Run live GPU parity checks.")
    parser.add_argument("--gpu-bench", action="store_true", help="Run live GPU stack benchmark.")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--include-sk1", action="store_true", help="Also bench split_k=1 ablation.")
    parser.add_argument("--json", dest="json_path", default=None, help="Optional JSON output path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not (args.gpu_parity or args.gpu_bench):
        print("Pass --gpu-parity and/or --gpu-bench (or run with pytest -m 'not gpu').")
        return 2
    rc = 0
    if args.gpu_parity:
        parity = run_gpu_parity(json_path=args.json_path if not args.gpu_bench else None)
        if parity["failed"] > 0:
            rc = 1
    if args.gpu_bench:
        run_gpu_bench(
            dtype_name=args.dtype,
            warmup=args.warmup,
            iters=args.iters,
            include_sk1=args.include_sk1,
            json_path=args.json_path,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
