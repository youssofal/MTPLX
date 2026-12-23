# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, Metal 4.0 compile/AIR gates, and GPU CLI harness for ``nax_q8_matmul``.

Pure-CPU pytest suite (``pytest -m "not gpu" -rs tests/test_nax_q8_matmul.py``):
- Zero live GPU or Metal execution, zero skipped tests.
- Saves and restores ``mx.default_device()`` via a module-scoped autouse fixture
  (never leaks ``mx.set_default_device(mx.cpu)`` at module import level).
- Verifies API contracts, ``serves()`` matrix, fail-closed ``RuntimeError`` on
  CPU / non-NAX / forced fallback (zero silent fallback), input validation,
  tile geometry, threadgroup memory (``<= 24 KiB``), thread ceiling
  (``<= 256 < 704``), repo-wide M1 704-thread static scanner, single weight-read
  invariant, and 1-to-1 NumPy arithmetic mirror (FP16 fused FMA + BF16 FP32-FMA
  single-round, outliers, BF16 ``> 65504`` non-overflow, partial M/N tails,
  NaN isolation, uneven ``split_k``).
- Runs strict offline ``xcrun -sdk macosx metal -std=metal4.0 -Wall -Wextra -Werror``
  across FP16 + BF16, ``BM in (8, 16)``, ``group_size in (32, 64)``,
  ``split_k in (1, 2, 4)``, all supported tiles, aligned/unaligned shapes, and
  ``device`` + ``constant`` input address spaces, plus fail-closed ``metal3.1``
  check and AIR NAX intrinsic verification.
- Verifies Law 4 hygiene (zero third-party engine names, zero em dashes, zero
  C++ capture lambdas, clean ``py_compile``).

Lead live-GPU CLI modes (run under ``~/.mtplx/locks/gpu-model.lock``):
- ``python tests/test_nax_q8_matmul.py --gpu-parity [--json out.json]``
- ``python tests/test_nax_q8_matmul.py --gpu-bench [--dtype both|fp16|bf16] [--group-size 64] [--banks 4] [--warmup 8] [--iters 32] [--sweep-tiles] [--json out.json]``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import nax_q8_matmul as q8
from tests.metal_source import module_source

_ROOT = Path(__file__).resolve().parents[1]
_MODULE_REL = "mtplx/kernels/nax_q8_matmul.py"
_TEST_REL = "tests/test_nax_q8_matmul.py"
_MODULE_PATH = _ROOT / _MODULE_REL
_TEST_PATH = _ROOT / _TEST_REL

# Qwen4-35B-A3B 8-bit affine dense benchmark targets: (label, K, N).
QWEN4_TARGET_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("GDN.in_proj_fused", 2048, 12352),
    ("QSA.qkv_fused", 2048, 9856),
    ("QSA.q_proj", 2048, 8192),
    ("dense_6144", 2048, 6144),
    ("GDN.in_proj_z", 2048, 4096),
    ("GDN.out_proj/o_proj", 4096, 2048),
    ("lm_head", 2048, 248320),
)

# Representative 40L fused trunk weights per round: (label, count, K, N).
QWEN4_FUSED_TRUNK_COUNTS: tuple[tuple[str, int, int, int], ...] = (
    ("GDN.in_proj_fused", 30, 2048, 12352),
    ("GDN.out_proj/o_proj", 40, 4096, 2048),
    ("QSA.qkv_fused", 10, 2048, 9856),
)


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    """Force CPU inside pytest and restore the previous default device on exit."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Pure-CPU helpers (NumPy arithmetic mirror + offline Metal compiler wrappers)
# ---------------------------------------------------------------------------


def _round_bf16_np(x: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even float32 -> bfloat16 -> float32."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32).copy()
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    nan_bits = (u | np.uint32(0x00400000)) & np.uint32(0xFFFF0000)
    return np.where(is_nan, nan_bits, rounded).view(np.float32)


def _round_fp16_np(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(x, dtype=np.float16).astype(np.float32)


def _round_io_np(x: np.ndarray, dtype: mx.Dtype) -> np.ndarray:
    if dtype == mx.bfloat16:
        return _round_bf16_np(x)
    if dtype == mx.float16:
        return _round_fp16_np(x)
    raise ValueError(f"Unsupported dtype={dtype!r}")


def _metrics_np(got: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    g = np.asarray(got, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if g.size == 0:
        return {"cos": 1.0, "rel_rmse": 0.0, "max_abs": 0.0}
    diff = g - r
    g_norm = float(np.linalg.norm(g))
    r_norm = float(np.linalg.norm(r))
    if g_norm == 0.0 and r_norm == 0.0:
        cos = 1.0
    elif g_norm == 0.0 or r_norm == 0.0:
        cos = 0.0
    else:
        cos = float(np.dot(g, r) / (g_norm * r_norm))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ref_rms = float(np.sqrt(np.mean(r * r)))
    rel_rmse = rmse / ref_rms if ref_rms > 0.0 else rmse
    max_abs = float(np.max(np.abs(diff)))
    return {"cos": cos, "rel_rmse": rel_rmse, "max_abs": max_abs}


def _unpack_q8_u32_lsb(w_u32: np.ndarray) -> np.ndarray:
    """Mirror ``as_type<uchar4>(word)`` LSB-first byte extraction on little-endian."""
    n, pk = w_u32.shape
    return np.ascontiguousarray(w_u32, dtype=np.dtype("<u4")).view(np.uint8).reshape(n, pk * 4)


def _mirror_nax_q8_np(
    x_io: np.ndarray,
    w_u32: np.ndarray,
    scales_io: np.ndarray,
    biases_io: np.ndarray,
    *,
    dtype: mx.Dtype,
    group_size: int,
    split_k: int = 1,
) -> np.ndarray:
    """1-to-1 NumPy mirror of ``nax_q8_matmul`` staged dequant + FP32 accumulation."""
    m, k = x_io.shape
    n, pk = w_u32.shape
    assert k % 64 == 0 and pk == k // 4
    assert group_size in (32, 64)
    assert split_k in (1, 2, 4)

    q_u8 = _unpack_q8_u32_lsb(w_u32).reshape(n, k // group_size, group_size)
    sc = np.asarray(scales_io, dtype=np.float32)[..., None]
    bi = np.asarray(biases_io, dtype=np.float32)[..., None]

    # Exact single-round affine unpack (fma in FP64 -> half mirrors fused half4
    # FMA for FP16; FP32 FMA clamped to [-65504, 65504] -> half mirrors BF16
    # mixed-precision dv_b16_tg_f16_f32 weight staging without 7-bit LSB loss).
    if dtype == mx.float16:
        w_exact = q_u8.astype(np.float64) * sc.astype(np.float64) + bi.astype(np.float64)
        w_staged = _round_fp16_np(w_exact).reshape(n, k)
    else:
        w_f32 = np.clip(
            (q_u8.astype(np.float32) * sc + bi).astype(np.float32),
            -65504.0,
            65504.0,
        )
        w_staged = _round_fp16_np(w_f32).reshape(n, k)

    xf = _round_io_np(x_io, dtype)
    k_blocks = k // 64
    kb_per_sk = (k_blocks + split_k - 1) // split_k
    partials = np.zeros((split_k, m, n), dtype=np.float32)
    for sk in range(split_k):
        ks = min(k, sk * kb_per_sk * 64)
        ke = min(k, (sk + 1) * kb_per_sk * 64)
        acc = np.zeros((m, n), dtype=np.float32)
        for k0 in range(ks, ke, 64):
            xt = xf[:, k0 : k0 + 64].astype(np.float32)
            wt = w_staged[:, k0 : k0 + 64].astype(np.float32)
            acc = acc + (xt @ wt.T).astype(np.float32)
        partials[sk] = acc

    if split_k == 1:
        total = partials[0]
    elif split_k == 2:
        total = partials[0] + partials[1]
    else:
        total = (partials[0] + partials[1]) + (partials[2] + partials[3])
    return _round_io_np(total, dtype)


def _compile_metal_stdin(source: str, std: str = "metal4.0") -> tuple[bool, str]:
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "metal",
            "-c",
            "-",
            "-o",
            "/dev/null",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=60.0,
        check=False,
    )
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def _emit_metal_air(source: str, std: str = "metal4.0") -> tuple[bool, str, str]:
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-S",
            "-x",
            "metal",
            "-",
            "-o",
            "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=60.0,
        check=False,
    )
    return proc.returncode == 0, proc.stdout, proc.stderr.strip()


def _q8_weight_bytes(k: int, n: int, group_size: int) -> int:
    """Total weight + scale + bias bytes for one 8-bit affine [N, K] projection."""
    w_bytes = n * k
    sb_bytes = 2 * n * (k // group_size) * 2  # FP16/BF16 scale + bias
    return w_bytes + sb_bytes


# ---------------------------------------------------------------------------
# 1. Public API Contract, Serves Matrix, and Fail-Closed Non-GPU/Non-NAX Guard
# ---------------------------------------------------------------------------


def test_public_api_contract_and_signatures() -> None:
    assert mx.default_device() == mx.cpu
    assert q8.EXACTNESS_CLASS == "C"
    assert q8.BITS == 8
    assert q8.MODE == "affine"
    assert q8.BK == 64
    assert q8.MIN_ROWS == 1 and q8.MAX_ROWS == 16
    assert q8.MAX_TG_BYTES == 24 * 1024
    assert q8.MAX_THREADS_PER_TG == 256 < q8.M1_THREAD_CEILING == 704
    assert q8.SUPPORTED_GROUPS == (32, 64)
    assert q8.SUPPORTED_DTYPES == (mx.float16, mx.bfloat16)
    assert q8.SUPPORTED_SPLIT_K == (1, 2, 4)
    assert q8.SUPPORTED_STAGE_K == (32, 64, 128)

    sig_avail = inspect.signature(q8.available)
    assert list(sig_avail.parameters.keys()) == []

    sig_serves = inspect.signature(q8.serves)
    assert list(sig_serves.parameters.keys()) == [
        "m",
        "k",
        "n",
        "bits",
        "group_size",
        "mode",
        "dtype",
    ]
    for kw in ("bits", "group_size", "mode", "dtype"):
        assert sig_serves.parameters[kw].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_serves.parameters["bits"].default == 8
    assert sig_serves.parameters["group_size"].default == 64
    assert sig_serves.parameters["mode"].default == "affine"
    assert sig_serves.parameters["dtype"].default == mx.float16

    sig_mm = inspect.signature(q8.nax_q8_matmul)
    assert list(sig_mm.parameters.keys()) == [
        "x",
        "w",
        "scales",
        "biases",
        "group_size",
        "split_k",
        "nontemporal_w",
    ]
    assert sig_mm.parameters["group_size"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_mm.parameters["group_size"].default == 64
    assert sig_mm.parameters["split_k"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_mm.parameters["split_k"].default is None
    assert sig_mm.parameters["nontemporal_w"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_mm.parameters["nontemporal_w"].default is True

    # Zero host sync calls inside dispatch (mx.compile safe).
    disp_src = inspect.getsource(q8._dispatch_tile) + inspect.getsource(q8.nax_q8_matmul)
    assert ".item(" not in disp_src
    assert "mx.eval(" not in disp_src


def test_serves_accept_and_reject_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    # All Qwen4 targets + general shapes across M=1..16, gs in (32, 64), fp16/bf16.
    valid_kn = [
        (k, n) for _, k, n in QWEN4_TARGET_SHAPES
    ] + [(64, 32), (128, 96), (192, 160), (2048, 2080)]
    for k, n in valid_kn:
        for m in (1, 4, 6, 8, 9, 12, 16):
            for gs in (32, 64):
                for dt in (mx.float16, mx.bfloat16):
                    assert q8.serves(m, k, n, bits=8, group_size=gs, mode="affine", dtype=dt)
    # Case-insensitive affine mode.
    assert q8.serves(8, 2048, 12352, mode="AFFINE", dtype=mx.bfloat16)

    # Invalid M.
    for bad_m in (-1, 0, 17, 32, 64, True, False):
        assert not q8.serves(bad_m, 2048, 8192)  # type: ignore[arg-type]
    # Invalid K.
    for bad_k in (0, 32, 96, 100, 2016, -64):
        assert not q8.serves(8, bad_k, 8192)
    # Invalid N.
    for bad_n in (0, 16, 48, 100, 2064, -32):
        assert not q8.serves(8, 2048, bad_n)
    # Invalid bits.
    for bad_bits in (2, 3, 4, 5, 6, 16, True):
        assert not q8.serves(8, 2048, 8192, bits=bad_bits)  # type: ignore[arg-type]
    # Invalid group_size.
    for bad_gs in (0, 16, 48, 128, 256):
        assert not q8.serves(8, 2048, 8192, group_size=bad_gs)
    # Invalid mode.
    for bad_mode in ("mxfp4", "lut4_lm", "symmetric", "", None):
        assert not q8.serves(8, 2048, 8192, mode=bad_mode)  # type: ignore[arg-type]
    # Invalid dtype (incl. non-Dtype objects such as None and strings).
    for bad_dt in (mx.float32, mx.int8, mx.uint32, None, "float16"):
        assert not q8.serves(8, 2048, 8192, dtype=bad_dt)

    # Forced GPU family fallback disables both available() and serves().
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert not q8.available()
    assert not q8.serves(8, 2048, 12352, dtype=mx.float16)
    assert not q8.serves(8, 2048, 12352, dtype=mx.bfloat16)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    # Apple9+ (M3+) BF16 hardware guard rejects M1/M2 for BF16 while allowing FP16.
    for old_arch in ("applegpu_g13g", "applegpu_g14s", "applegpu_g15p"):
        assert not q8.bf16_hardware_supported(old_arch)
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda a=old_arch: a)
        assert q8.serves(8, 2048, 12352, dtype=mx.float16)
        assert not q8.serves(8, 2048, 12352, dtype=mx.bfloat16)
    for new_arch in ("applegpu_g15g", "applegpu_g16s", "applegpu_g17s", "applegpu_g16p"):
        assert q8.bf16_hardware_supported(new_arch)
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda a=new_arch: a)
        assert q8.serves(8, 2048, 12352, dtype=mx.bfloat16)


def test_zero_silent_fallback_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling nax_q8_matmul on CPU, non-NAX GPU, or forced fallback raises RuntimeError."""
    q8.reset_stats()
    assert mx.default_device() == mx.cpu
    assert not q8.available()

    x = mx.zeros((4, 64), dtype=mx.float16)
    w = mx.zeros((32, 16), dtype=mx.uint32)
    s = mx.ones((32, 1), dtype=mx.float16)
    b = mx.zeros((32, 1), dtype=mx.float16)
    mx.eval(x, w, s, b)

    # 1. CPU default device -> RuntimeError.
    with pytest.raises(RuntimeError, match="Metal GPU"):
        q8.nax_q8_matmul(x, w, s, b, group_size=64)

    # 2. Forced GPU family fallback -> RuntimeError.
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    with pytest.raises(RuntimeError, match=nax_detect.FORCE_FALLBACK_ENV):
        q8.nax_q8_matmul(x, w, s, b, group_size=64)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    # 3. Simulated GPU default device on non-NAX Mac (M1-M4) -> RuntimeError.
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert not q8.available()
    with pytest.raises(RuntimeError, match="NAX"):
        q8.nax_q8_matmul(x, w, s, b, group_size=64)

    # 4. Launch counters remain strictly zero across all refused calls.
    assert q8.stats() == {
        "calls": 0,
        "rows_total": 0,
        "split_k_calls": 0,
        "fp16_calls": 0,
        "bf16_calls": 0,
    }


def test_input_validation_errors_when_nax_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate ValueError checks with _require_nax_gpu stubbed (zero GPU touch)."""
    monkeypatch.setattr(q8, "_require_nax_gpu", lambda *_args, **_kw: None)

    x = mx.zeros((4, 64), dtype=mx.float16)
    w = mx.zeros((32, 16), dtype=mx.uint32)
    s = mx.ones((32, 1), dtype=mx.float16)
    b = mx.zeros((32, 1), dtype=mx.float16)

    with pytest.raises(ValueError, match="group_size"):
        q8.nax_q8_matmul(x, w, s, b, group_size=128)
    with pytest.raises(ValueError, match="group_size"):
        q8.nax_q8_matmul(x, w, s, b, group_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="split_k"):
        q8.nax_q8_matmul(x, w, s, b, split_k=8)
    with pytest.raises(ValueError, match="split_k"):
        q8.nax_q8_matmul(x, w, s, b, split_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="biases"):
        q8.nax_q8_matmul(x, w, s, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="x.dtype"):
        q8.nax_q8_matmul(x.astype(mx.float32), w, s.astype(mx.float32), b.astype(mx.float32))
    with pytest.raises(ValueError, match="match x.dtype"):
        q8.nax_q8_matmul(x, w, s.astype(mx.bfloat16), b)
    with pytest.raises(ValueError, match="w.dtype"):
        q8.nax_q8_matmul(x, w.astype(mx.int32), s, b)
    with pytest.raises(ValueError, match="1 <= M <= 16"):
        q8.nax_q8_matmul(mx.zeros((17, 64), dtype=mx.float16), w, s, b)
    with pytest.raises(ValueError, match="1 <= M <= 16"):
        q8.nax_q8_matmul(mx.zeros((0, 64), dtype=mx.float16), w, s, b)
    with pytest.raises(ValueError, match="ndim"):
        q8.nax_q8_matmul(mx.zeros((64,), dtype=mx.float16), w, s, b)
    with pytest.raises(ValueError, match="K % 64"):
        q8.nax_q8_matmul(mx.zeros((4, 96), dtype=mx.float16), w, s, b)
    with pytest.raises(ValueError, match="N % 32"):
        q8.nax_q8_matmul(
            x,
            mx.zeros((48, 16), dtype=mx.uint32),
            mx.ones((48, 1), dtype=mx.float16),
            mx.zeros((48, 1), dtype=mx.float16),
        )
    with pytest.raises(ValueError, match="w.shape"):
        q8.nax_q8_matmul(x, mx.zeros((32, 8), dtype=mx.uint32), s, b)
    with pytest.raises(ValueError, match="scales.shape"):
        q8.nax_q8_matmul(x, w, mx.ones((32, 2), dtype=mx.float16), b, group_size=64)
    with pytest.raises(ValueError, match="biases.shape"):
        q8.nax_q8_matmul(x, w, s, mx.zeros((32, 2), dtype=mx.float16), group_size=64)


# ---------------------------------------------------------------------------
# 2. Tile Geometry, TG SRAM <= 24 KiB, Thread Ceiling <= 256 < 704, 1x W Read
# ---------------------------------------------------------------------------


def test_tile_geometry_tg_budget_and_single_weight_read() -> None:
    """Every supported tile fits <= 24 KiB TG SRAM and <= 256 (< 704) threads."""
    expected_tg_k32 = {
        (1, 16): 2048,
        (1, 32): 4096,
        (2, 16): 4096,
        (2, 32): 8192,
        (4, 16): 8192,
        (4, 32): 16384,
        (8, 16): 16384,
    }
    expected_tg_k64 = {
        (1, 16): 4096,
        (1, 32): 8192,
        (2, 16): 8192,
        (2, 32): 16384,
        (4, 16): 16384,
        (4, 32): 16384,
        (8, 16): 16384,
    }
    expected_tg_k128 = {
        (1, 16): 4096,
        (1, 32): 8192,
        (2, 16): 8192,
        (2, 32): 16384,
        (4, 16): 16384,
        (4, 32): 32768,
        (8, 16): 32768,
    }
    for bm in (8, 16):
        for n_sgs, sg_n in q8.SUPPORTED_TILES:
            tg32 = q8.estimate_tg_bytes(bm, n_sgs, sg_n, stage_k=32)
            tg64 = q8.estimate_tg_bytes(bm, n_sgs, sg_n, stage_k=64)
            tg128 = q8.estimate_tg_bytes(bm, n_sgs, sg_n, stage_k=128)
            threads = n_sgs * 32
            assert tg32 == expected_tg_k32[(n_sgs, sg_n)] <= q8.MAX_TG_BYTES
            assert tg64 == expected_tg_k64[(n_sgs, sg_n)] <= q8.MAX_TG_BYTES
            assert tg128 == expected_tg_k128[(n_sgs, sg_n)]
            if n_sgs * sg_n <= 64:
                assert tg128 <= q8.MAX_TG_BYTES
            else:
                with pytest.raises(ValueError, match="TG memory"):
                    q8.build_metal_source(mx.float16, 64, bm, n_sgs, sg_n, stage_k=128)
            assert tg32 % 16 == 0 and tg64 % 16 == 0 and tg128 % 16 == 0
            assert 32 <= threads <= q8.MAX_THREADS_PER_TG < q8.M1_THREAD_CEILING

    # Device-A sources must never emit threadgroup_barrier (simdgroup_barrier only).
    for dt in (mx.float16, mx.bfloat16):
        for sk_k in (32, 64, 128):
            tile_set = ((1, 32), (2, 32)) if sk_k == 128 else ((1, 32), (2, 32), (4, 32))
            for n_sgs, sg_n in tile_set:
                src = q8.build_metal_source(dt, 64, 8, n_sgs, sg_n, stage_k=sk_k)
                assert "threadgroup_barrier" not in src
                assert "simdgroup_barrier(mem_flags::mem_threadgroup);" in src
                assert "half w[" in src

    # Verify select_tile across all Qwen4 targets + general shapes, M=1..16.
    for narrow in (False, True):
        for _, k, n in list(QWEN4_TARGET_SHAPES) + [
            ("tiny", 64, 32),
            ("unaligned", 192, 96),
            ("small_512", 2048, 512),
        ]:
            for m in range(1, 17):
                bm, n_sgs, sg_n, sk = q8.select_tile(m, k, n, narrow_tiles=narrow)
                assert bm == (8 if m <= 8 else 16)
                bn = n_sgs * sg_n
                gy = (m + bm - 1) // bm
                assert gy == 1, "Must never re-read weights across M rows for M <= 16"
                assert sk in q8.SUPPORTED_SPLIT_K
                assert q8.estimate_tg_bytes(bm, n_sgs, sg_n) <= q8.MAX_TG_BYTES
                assert n_sgs * 32 <= q8.MAX_THREADS_PER_TG < q8.M1_THREAD_CEILING

                # Disjoint split_k K-ranges cover [0, K) with zero overlap or gap.
                k_blocks = k // 64
                kb_per_sk = (k_blocks + sk - 1) // sk
                covered: list[int] = []
                for s_idx in range(sk):
                    ks = min(k, s_idx * kb_per_sk * 64)
                    ke = min(k, (s_idx + 1) * kb_per_sk * 64)
                    assert ks % 64 == 0 and ke % 64 == 0 and ks <= ke
                    covered.extend(range(ks, ke, 64))
                assert covered == list(range(0, k, 64))

                if not narrow and (k, n) in {(tk, tn) for _, tk, tn in QWEN4_TARGET_SHAPES}:
                    n_tiles = (n + bn - 1) // bn
                    assert n % bn == 0, f"Unexpected N tail waste on (K={k}, N={n}) with BN={bn}"
                    assert n_tiles * sk >= 32

    # Qwen4 targets auto-select single-launch BN=32 (1x32, sk=1, paired with k_sgs=8 stage_k=32)
    # on <= 64-core Macs so >= 64 TGs saturate all 40 M5 Max cores and kAlignedN==true everywhere;
    # explicit split_k in (1, 2, 4) overrides are still honored.
    assert q8.select_tile(8, 4096, 2048, narrow_tiles=False, gpu_cores=40) == (8, 1, 32, 1)
    assert q8.select_tile(16, 4096, 2048, narrow_tiles=False, gpu_cores=40) == (16, 1, 32, 1)
    for sk in (1, 2, 4):
        assert q8.select_tile(8, 4096, 2048, split_k=sk, narrow_tiles=False, gpu_cores=40)[3] == sk

    assert q8.select_tile(8, 2048, 12352, narrow_tiles=False, gpu_cores=40) == (8, 1, 32, 1)
    assert q8.select_tile(8, 2048, 248320, narrow_tiles=False, gpu_cores=40) == (8, 1, 32, 1)
    assert q8.select_tile(8, 2048, 9856, narrow_tiles=False, gpu_cores=40) == (8, 1, 32, 1)
    assert q8.select_tile(8, 2048, 4096, narrow_tiles=False, gpu_cores=40) == (8, 1, 32, 1)
    assert q8.select_tile(8, 2048, 6144, narrow_tiles=False, gpu_cores=40) == (8, 1, 32, 1)
    assert q8.select_tile(8, 6144, 2560, narrow_tiles=False, gpu_cores=40) == (8, 1, 16, 1)

    # Auto stage_k selection: k_sgs=1 uses 128 when K%128==0 and BN<=64, else 64;
    # k_sgs>1 uses 32 (BN=32) or double-buffered 64 (BN=16).
    assert q8._auto_stage_k(2048, bn=64) == 128
    assert q8._auto_stage_k(2560, bn=64) == 128
    assert q8._auto_stage_k(4096, bn=64) == 128
    assert q8._auto_stage_k(128, bn=32) == 128
    assert q8._auto_stage_k(64, bn=64) == 64
    assert q8._auto_stage_k(192, bn=64) == 64
    assert q8._auto_stage_k(2048, bn=128) == 64
    assert q8._auto_stage_k(4096, bn=32, k_sgs=8, sg_n=32) == 32
    assert q8._auto_stage_k(6144, bn=16, k_sgs=4, sg_n=16) == 64


def test_wins_smode_fence_boundaries() -> None:
    """Empirical M5 Max S-Mode fence routes strictly winning (M, K, N, dtype) cells."""
    # M <= 5 stays on faster scalar QMV / qproduct (zero M=4..5 regression).
    for dt in (mx.float16, mx.bfloat16):
        for m_low in (4, 5):
            for k, n in (
                (2048, 12352),
                (2048, 10240),
                (2048, 9856),
                (2048, 8192),
                (2048, 6144),
                (2048, 4096),
                (4096, 2048),
                (2048, 65536),
                (2048, 248320),
            ):
                assert not q8.wins_smode_fence(m_low, k, n, dtype=dt)

    # M=6..16 wins EVERY Qwen4-35B trunk dense shape + vocab head on BOTH BF16 & FP16.
    for dt in (mx.float16, mx.bfloat16):
        for m_hi in (6, 7, 8, 9, 12, 16):
            for k, n in (
                (2048, 12352),
                (2048, 10240),
                (2048, 9856),
                (2048, 9216),
                (2048, 8192),
                (2048, 6144),
                (2048, 4096),
                (4096, 2048),
                (6144, 2560),
                (2048, 65536),
                (2048, 248320),
            ):
                assert q8.wins_smode_fence(m_hi, k, n, dtype=dt), f"Expected ON: {dt} M={m_hi} {k}->{n}"

    # Odd-32 width (N % 64 == 32, e.g. 2560->16544): BN=32 aligns cleanly -> M=7..16 ON both dtypes.
    assert not q8.wins_smode_fence(6, 2560, 16544, dtype=mx.float16)
    assert not q8.wins_smode_fence(6, 2560, 16544, dtype=mx.bfloat16)
    assert q8.wins_smode_fence(7, 2560, 16544, dtype=mx.float16)
    assert q8.wins_smode_fence(8, 2560, 16544, dtype=mx.float16)
    assert q8.wins_smode_fence(7, 2560, 16544, dtype=mx.bfloat16)
    assert q8.wins_smode_fence(8, 2560, 16544, dtype=mx.bfloat16)
    assert q8.wins_smode_fence(9, 2560, 16544, dtype=mx.bfloat16)
    assert q8.wins_smode_fence(12, 2560, 16544, dtype=mx.bfloat16)

    # K % 256 != 0 stays conservatively fenced to M=9..16.
    assert not q8.wins_smode_fence(8, 2112, 8192, dtype=mx.float16)
    assert not q8.wins_smode_fence(8, 2112, 248320, dtype=mx.bfloat16)
    assert q8.wins_smode_fence(9, 2112, 8192, dtype=mx.bfloat16)

    # Unsupported width / bits stay rejected.
    assert not q8.wins_smode_fence(12, 2048, 1024, dtype=mx.float16)
    assert not q8.wins_smode_fence(12, 2048, 2048, dtype=mx.bfloat16)
    assert not q8.wins_smode_fence(12, 2048, 12352, bits=4, dtype=mx.float16)


def test_nax_verify_qmm_apple10_tiles_and_dead_w8a8_removed() -> None:
    """Confirm Apple10 M5 avoids s8x16, drafter fence guards M<=4, and dead w8a8 is gone."""
    from mtplx.kernels import nax_verify_qmm as nvq

    assert not (_ROOT / "mtplx/kernels/nax_dense_w8a8_inline.py").exists()
    assert not (_ROOT / "tests/test_w8a8_dense_nax_verify.py").exists()
    assert not hasattr(nvq, "smode_w8a8_supported")
    assert not hasattr(nvq, "smode_verify_w8a8_linear")
    assert "smode_w8a8_supported" not in nvq.__all__
    assert "smode_verify_w8a8_linear" not in nvq.__all__

    # Apple10 (narrow_tiles=False) picks native sg_n=32 (never s8x16) for n >= 12288 on 40c.
    assert nvq._select_q4_tile(8, 12288, 2048, narrow_tiles=False, gpu_cores=40) == (8, 4, 32, 1)
    assert nvq._select_q4_tile(12, 12352, 2048, narrow_tiles=False, gpu_cores=40) == (16, 4, 32, 1)
    assert nvq._select_q4_tile(8, 65536, 2048, narrow_tiles=False) == (8, 4, 32, 1)
    assert nvq._select_q4_tile(8, 248320, 2048, narrow_tiles=False) == (8, 4, 32, 1)
    assert nvq._select_q4_tile(12, 248320, 2048, narrow_tiles=False) == (16, 4, 32, 1)
    assert nvq._select_q4_tile(4, 248320, 2048, narrow_tiles=False) == (8, 2, 32, 1)
    assert nvq._select_q4_tile(4, 248320, 2048, narrow_tiles=True) == (8, 4, 16, 1)

    # Drafter fence keeps M<=4 on qmm4 and engages winning M>=5..9 cells.
    assert not nvq.drafter_nax_q4_wins(4, 2048, 12288)
    assert nvq.drafter_nax_q4_wins(5, 2048, 12288)
    assert nvq.drafter_nax_q4_wins(8, 6144, 2048)
    assert nvq.drafter_nax_q4_wins(8, 10240, 2048)
    assert nvq.drafter_nax_q4_wins(8, 2048, 512)
    assert not nvq.drafter_nax_q4_wins(8, 2048, 2560)
    assert nvq.drafter_nax_q4_wins(12, 2048, 2560)
    assert nvq.drafter_nax_q4_wins(12, 2048, 2048)


def test_repo_m1_704_thread_ceiling_static_scanner() -> None:
    """Confirm nax_q8_matmul.py passes the repo-wide Apple7/M1 704-thread scanner."""
    from tests.test_metal_thread_ceiling_m1 import scan_python_source

    src = module_source(_MODULE_PATH)
    unguarded = [site for site in scan_python_source(_MODULE_REL, src) if not site.guarded]
    assert not unguarded, f"Unguarded >704 thread sites found: {unguarded}"


# ---------------------------------------------------------------------------
# 3. Pure-CPU Arithmetic Mirror (FP16 & BF16, Outliers, BF16 > 65504, Split-K)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64])
def test_cpu_mirror_accuracy_and_mlx_packing(dtype: mx.Dtype, group_size: int) -> None:
    """Verify LSB-first uint32->uchar4 packing vs mx.quantize and cos >= 0.99999."""
    rng = np.random.default_rng(20261207 + group_size + (0 if dtype == mx.float16 else 1000))
    for m, k, n, outlier in (
        (1, 64, 32, 1.0),
        (4, 192, 96, 1.0),
        (8, 2048, 256, 1.0),
        (12, 512, 128, 10.0),
        (16, 1024, 192, 50.0),
    ):
        wf = rng.normal(0.0, 0.04, size=(n, k)).astype(np.float32)
        if outlier > 1.0:
            wf[:, ::group_size] *= outlier
        xf = rng.normal(0.0, 0.3, size=(m, k)).astype(np.float32)

        wm = mx.array(wf, dtype=dtype)
        xm = mx.array(xf, dtype=dtype)
        wq, sc, bi = mx.quantize(wm, group_size=group_size, bits=8, mode="affine")
        deq_mx = mx.dequantize(wq, sc, bi, group_size=group_size, bits=8, mode="affine")
        mx.eval(wq, sc, bi, deq_mx, xm)

        wq_np = np.array(wq)
        sc_np = np.array(sc.astype(mx.float32))
        bi_np = np.array(bi.astype(mx.float32))
        x_np = np.array(xm.astype(mx.float32))

        # Reference: exact FP32 affine dequant + FP32 matmul + round to io dtype.
        q_u8 = _unpack_q8_u32_lsb(wq_np).reshape(n, k // group_size, group_size).astype(np.float32)
        w_ref_f32 = (q_u8 * sc_np[..., None] + bi_np[..., None]).reshape(n, k)
        # Packing matches MLX's own mx.dequantize within 1 io-dtype ULP.
        deq_err = np.max(np.abs(np.array(deq_mx.astype(mx.float32)) - _round_io_np(w_ref_f32, dtype)))
        assert deq_err <= (2e-2 if dtype == mx.bfloat16 else 2e-3)

        y_ref = _round_io_np((x_np @ w_ref_f32.T).astype(np.float32), dtype)
        for sk in (1, 2, 4):
            y_got = _mirror_nax_q8_np(
                x_np, wq_np, sc_np, bi_np, dtype=dtype, group_size=group_size, split_k=sk
            )
            met = _metrics_np(y_got, y_ref)
            assert met["cos"] >= 0.99999, (
                f"dtype={dtype} gs={group_size} (m={m},k={k},n={n},out={outlier}) "
                f"sk={sk}: cos={met['cos']:.8f}"
            )


def test_cpu_mirror_bf16_large_magnitude_no_half_overflow() -> None:
    """Native bfloat path avoids half 65504 overflow on large weights/activations."""
    rng = np.random.default_rng(99)
    m, k, n, gs = 8, 512, 128, 64
    wf = rng.normal(0.0, 2000.0, size=(n, k)).astype(np.float32)
    xf = rng.normal(0.0, 500.0, size=(m, k)).astype(np.float32)
    wm = mx.array(wf, dtype=mx.bfloat16)
    xm = mx.array(xf, dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(wm, group_size=gs, bits=8, mode="affine")
    mx.eval(wq, sc, bi, xm)

    wq_np = np.array(wq)
    sc_np = np.array(sc.astype(mx.float32))
    bi_np = np.array(bi.astype(mx.float32))
    x_np = np.array(xm.astype(mx.float32))

    # Confirm values genuinely exceed half max (65504) after matmul.
    q_u8 = _unpack_q8_u32_lsb(wq_np).reshape(n, k // gs, gs).astype(np.float32)
    w_ref = (q_u8 * sc_np[..., None] + bi_np[..., None]).reshape(n, k)
    y_ref = _round_bf16_np((x_np @ w_ref.T).astype(np.float32))
    assert float(np.max(np.abs(y_ref))) > 1e7

    y_got = _mirror_nax_q8_np(
        x_np, wq_np, sc_np, bi_np, dtype=mx.bfloat16, group_size=gs, split_k=4
    )
    assert np.all(np.isfinite(y_got))
    assert _metrics_np(y_got, y_ref)["cos"] >= 0.99999


def test_cpu_mirror_nan_row_isolation() -> None:
    """A NaN in one activation row must not poison finite sibling rows."""
    rng = np.random.default_rng(123)
    m, k, n, gs = 6, 128, 64, 64
    wf = rng.normal(0.0, 0.05, size=(n, k)).astype(np.float32)
    xf = rng.normal(0.0, 0.2, size=(m, k)).astype(np.float32)
    xf[2, 17] = np.nan
    wq, sc, bi = mx.quantize(mx.array(wf, dtype=mx.float16), group_size=gs, bits=8, mode="affine")
    mx.eval(wq, sc, bi)
    y = _mirror_nax_q8_np(
        xf,
        np.array(wq),
        np.array(sc.astype(mx.float32)),
        np.array(bi.astype(mx.float32)),
        dtype=mx.float16,
        group_size=gs,
        split_k=2,
    )
    assert np.all(np.isnan(y[2]))
    for r in (0, 1, 3, 4, 5):
        assert np.all(np.isfinite(y[r]))


def test_cpu_mirror_bf16_half_staging_preserves_q8_lsb_and_cuts_kl() -> None:
    """Mixed dv_b16_tg_f16_f32 cuts lm_head weight RMSE ~8x and excess KL >8x vs bfloat4."""
    rng = np.random.default_rng(20261208)
    m, k, n, gs = 8, 512, 2048, 64
    q_u8 = rng.integers(0, 256, size=(n, k // gs, gs), dtype=np.uint8)
    sc = _round_bf16_np(rng.uniform(1.0e-4, 1.7e-3, size=(n, k // gs)).astype(np.float32))
    bi = _round_bf16_np(-128.0 * sc)
    # All lm_head-range scales remain strictly normal in FP16 (no subnormal loss).
    assert float(np.min(np.abs(sc))) >= 2.0**-14
    assert np.array_equal(sc, sc.astype(np.float16).astype(np.float32))

    w_u32 = np.ascontiguousarray(q_u8.reshape(n, k)).view(np.dtype("<u4"))
    w_ref = (q_u8.astype(np.float32) * sc[..., None] + bi[..., None]).reshape(n, k)
    w_bf = _round_bf16_np(w_ref)
    w_hf = _round_fp16_np(np.clip(w_ref, -65504.0, 65504.0))
    rmse_bf = float(np.sqrt(np.mean((w_bf - w_ref) ** 2)))
    rmse_hf = float(np.sqrt(np.mean((w_hf - w_ref) ** 2)))
    assert rmse_bf / rmse_hf >= 6.0

    def _kl(r_l: np.ndarray, c_l: np.ndarray) -> float:
        r = r_l.astype(np.float64) - np.max(r_l, axis=-1, keepdims=True)
        c = c_l.astype(np.float64) - np.max(c_l, axis=-1, keepdims=True)
        lpr = r - np.log(np.sum(np.exp(r), axis=-1, keepdims=True))
        lpc = c - np.log(np.sum(np.exp(c), axis=-1, keepdims=True))
        return float(np.mean(np.sum(np.exp(lpr) * (lpr - lpc), axis=-1)))

    x = _round_bf16_np(rng.normal(0.0, 2.5, size=(m, k)).astype(np.float32))
    y_fp32 = x.astype(np.float64) @ w_ref.astype(np.float64).T
    y_floor = _round_bf16_np(y_fp32.astype(np.float32))
    y_old = _round_bf16_np((x @ w_bf.T).astype(np.float32))
    y_new = _mirror_nax_q8_np(x, w_u32, sc, bi, dtype=mx.bfloat16, group_size=gs, split_k=1)

    excess_old = max(0.0, _kl(y_fp32, y_old) - _kl(y_fp32, y_floor))
    excess_new = max(1e-12, _kl(y_fp32, y_new) - _kl(y_fp32, y_floor))
    assert excess_old / excess_new >= 8.0
    assert _metrics_np(y_new, y_fp32)["cos"] > _metrics_np(y_old, y_fp32)["cos"]


def test_cpu_mirror_bf16_extreme_weight_clamp_and_subnormal_scale() -> None:
    """Clamped FP32-FMA half staging avoids |w|>65504 Inf, 0*Inf NaN, and scale flush."""
    m, k, n, gs = 8, 128, 64, 64
    w_u32 = np.tile(np.array([0x00FF00FF], dtype=np.dtype("<u4")), (n, k // 4))
    sc_huge = np.full((n, k // gs), 1.0e6, dtype=np.float32)
    bi_huge = np.full((n, k // gs), -1.0e5, dtype=np.float32)
    x_ones = np.ones((m, k), dtype=np.float32)
    y_huge = _mirror_nax_q8_np(x_ones, w_u32, sc_huge, bi_huge, dtype=mx.bfloat16, group_size=gs)
    assert np.all(np.isfinite(y_huge))
    assert np.all(y_huge == 0.0)

    rng = np.random.default_rng(707)
    q_sub = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
    w_sub = np.ascontiguousarray(q_sub).view(np.dtype("<u4"))
    sc_sub = _round_bf16_np(np.full((n, k // gs), 1.7e-6, dtype=np.float32))
    bi_sub = _round_bf16_np(np.full((n, k // gs), 1.0e-3, dtype=np.float32))
    x_sub = _round_bf16_np(rng.normal(0.0, 1.0, size=(m, k)).astype(np.float32))
    w_ref = (q_sub.reshape(n, k // gs, gs).astype(np.float32) * sc_sub[..., None] + bi_sub[..., None]).reshape(n, k)
    y_ref = _round_bf16_np((x_sub @ w_ref.T).astype(np.float32))
    y_got = _mirror_nax_q8_np(x_sub, w_sub, sc_sub, bi_sub, dtype=mx.bfloat16, group_size=gs)
    assert _metrics_np(y_got, y_ref)["cos"] >= 0.99999


# ---------------------------------------------------------------------------
# 4. Strict Offline Metal 4.0 Compile Gate & AIR NAX Intrinsic Verification
# ---------------------------------------------------------------------------


def test_offline_metal40_strict_compile_full_matrix() -> None:
    """Compile FP16+BF16, BM in (8,16), gs in (32,64), sk in (1,2,4) with -Werror."""
    specs = q8.kernel_specs_for_offline_compile(
        dtypes=(mx.float16, mx.bfloat16),
        group_sizes=(32, 64),
        bms=(8, 16),
        tiles=q8.SUPPORTED_TILES,
        split_ks=(1, 2, 4),
        include_reduce=True,
    )
    # 2 dtypes * 2 gs * 2 bm * 7 tiles * 3 sk = 168 matmul + 2 * 2 reduce = 172 specs.
    assert len(specs) == 172

    jobs: list[tuple[str, str]] = []
    for spec in specs:
        assert spec.threads <= q8.MAX_THREADS_PER_TG < q8.M1_THREAD_CEILING
        assert spec.tg_bytes <= q8.MAX_TG_BYTES
        jobs.append((spec.name, q8.render_offline_metal_source(spec)))

    # Also verify unaligned M/N tails (e.g. M=5/12, N=96, N=32, K=192, K=64)
    # and constant input buffer address space under -Wall -Wextra -Werror.
    extra_specs = q8.kernel_specs_for_offline_compile(
        dtypes=(mx.float16, mx.bfloat16),
        group_sizes=(32, 64),
        bms=(8, 16),
        tiles=((1, 32), (2, 32), (4, 16)),
        split_ks=(1, 4),
        include_reduce=True,
    )
    for spec in extra_specs:
        if spec.kind == "matmul":
            unaligned_m = 5 if spec.bm == 8 else 12
            unaligned_n = 32 if (spec.n_sgs * spec.sg_n == 32) else 96
            unaligned_k = 64 if spec.split_k == 4 else 192
            jobs.append((
                f"{spec.name}_tail_const",
                q8.render_offline_metal_source(
                    spec,
                    m=unaligned_m,
                    k=unaligned_k,
                    n=unaligned_n,
                    input_addr_space="constant",
                ),
            ))
        else:
            jobs.append((
                f"{spec.name}_const",
                q8.render_offline_metal_source(
                    spec, m=1, n=32, input_addr_space="constant"
                ),
            ))

    # Also verify stage_k=64 and stage_k=128 device-A specs (incl. unaligned constant) under -Werror.
    for spec in q8.kernel_specs_for_offline_compile(
        dtypes=(mx.float16, mx.bfloat16),
        group_sizes=(32, 64),
        bms=(8, 16),
        tiles=((2, 32), (4, 32)),
        split_ks=(1,),
        stage_k=64,
        include_reduce=False,
    ):
        jobs.append((spec.name, q8.render_offline_metal_source(spec)))

    for spec in q8.kernel_specs_for_offline_compile(
        dtypes=(mx.float16, mx.bfloat16),
        group_sizes=(32, 64),
        bms=(8, 16),
        tiles=((1, 32), (2, 16), (2, 32), (4, 16)),
        split_ks=(1, 2, 4),
        stage_k=128,
        include_reduce=False,
    ):
        jobs.append((spec.name, q8.render_offline_metal_source(spec)))
    for spec in q8.kernel_specs_for_offline_compile(
        dtypes=(mx.float16, mx.bfloat16),
        group_sizes=(64,),
        bms=(8, 16),
        tiles=((2, 32),),
        split_ks=(1, 4),
        stage_k=128,
        include_reduce=False,
    ):
        jobs.append((
            f"{spec.name}_tail_const",
            q8.render_offline_metal_source(
                spec,
                m=5 if spec.bm == 8 else 12,
                k=128 if spec.split_k == 4 else 256,
                n=96,
                input_addr_space="constant",
            ),
        ))

    def _run(item: tuple[str, str]) -> str | None:
        name, src = item
        ok, err = _compile_metal_stdin(src, std="metal4.0")
        return None if ok else f"{name}:\n{err}"

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for res in pool.map(_run, jobs):
            if res is not None:
                failures.append(res)

    assert not failures, (
        f"{len(failures)}/{len(jobs)} Metal 4.0 compiles failed:\n"
        + "\n\n".join(failures[:4])
    )


def test_offline_metal31_fails_closed_no_silent_fallback() -> None:
    """Confirm compiling the NAX shader under Metal 3.1 triggers #error."""
    spec = q8.kernel_specs_for_offline_compile(
        dtypes=(mx.float16,),
        group_sizes=(64,),
        bms=(8,),
        tiles=((2, 32),),
        split_ks=(1,),
        include_reduce=False,
    )[0]
    ok, out = _compile_metal_stdin(q8.render_offline_metal_source(spec), std="metal3.1")
    assert not ok
    assert "Metal 4.0" in out


def test_offline_metal40_air_emits_nax_tensor_op_intrinsics() -> None:
    """Verify Metal 4.0 AIR lowers device-A matmul2d, !nontemporal loads, and vector FMA."""
    cases = (
        (
            mx.float16,
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_tg_f16_f32",
            "@air.fma.v4f16",
        ),
        (
            mx.bfloat16,
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_f16_f32",
            "@air.fma.v4f32",
        ),
    )
    jobs: list[tuple[q8.OfflineKernelSpec, str, str, int, str]] = []
    for dt, expected_mm, expected_fma in cases:
        for sk_k, min_calls in ((32, 2), (128, 1)):
            specs = q8.kernel_specs_for_offline_compile(
                dtypes=(dt,),
                group_sizes=(32, 64),
                bms=(8, 16),
                tiles=((2, 32), (4, 16)),
                split_ks=(1, 2, 4),
                stage_k=sk_k,
                nontemporal_w=True,
                include_reduce=False,
            )
            for spec in specs:
                jobs.append((
                    spec,
                    expected_mm,
                    expected_fma,
                    min_calls,
                    q8.render_offline_metal_source(spec),
                ))

    def _check(item: tuple[q8.OfflineKernelSpec, str, str, int, str]) -> str | None:
        spec, expected_mm, expected_fma, min_calls, src = item
        ok, ir, err = _emit_metal_air(src, std="metal4.0")
        if not ok:
            return f"{spec.name} AIR emit failed:\n{err}"
        mm_calls = ir.count(expected_mm)
        if mm_calls < min_calls:
            return f"{spec.name}: expected >= {min_calls} refs to {expected_mm}, got {mm_calls}"
        if expected_fma not in ir:
            return f"{spec.name}: missing vectorized FMA intrinsic {expected_fma}"
        if "!nontemporal" not in ir:
            return f"{spec.name}: missing !nontemporal metadata on cold weight load"
        return None

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for res in pool.map(_check, jobs):
            if res is not None:
                failures.append(res)

    assert not failures, f"{len(failures)}/{len(jobs)} AIR checks failed:\n" + "\n".join(failures[:6])


# ---------------------------------------------------------------------------
# 5. Law 4 Clean-Room Hygiene & Syntax Verification
# ---------------------------------------------------------------------------


def test_law4_hygiene_and_py_compile() -> None:
    """Zero third-party engine names, zero em dashes, zero capture lambdas."""
    # ASCII byte tuples so no external identifier appears literally in source.
    encoded_tokens = (
        (109, 108, 120, 45, 115, 101, 114, 118, 101),
        (109, 108, 120, 95, 115, 101, 114, 118, 101),
        (111, 109, 108, 120),
        (115, 112, 108, 97, 115, 104),
        (117, 122, 117),
        (109, 105, 114, 97, 105),
        (109, 108, 120, 102, 97, 115, 116),
    )
    banned = [bytes(tok).decode("ascii") for tok in encoded_tokens]

    for path in (_MODULE_PATH, _TEST_PATH):
        text = module_source(path)
        assert "\u2014" not in text, f"Found disallowed em dash (U+2014) in {path.name}"
        low = text.lower()
        for word in banned:
            pat = rf"\b{re.escape(word)}\b" if word.isalpha() and len(word) <= 4 else re.escape(word)
            assert re.search(pat, low) is None, f"Disallowed token in {path.name}"
        py_compile.compile(str(path), doraise=True)

    mod_src = module_source(_MODULE_PATH)
    assert "[&]" not in mod_src and "[=]" not in mod_src, "Disallowed C++ capture lambda"


# ---------------------------------------------------------------------------
# 6. Standalone Live-GPU CLI (--gpu-parity and --gpu-bench; Lead runs directly)
# ---------------------------------------------------------------------------


def _read_thermal_pressure() -> str:
    """Read-only macOS thermal level probe (never invokes thermalforge)."""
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


def _require_live_nax_gpu() -> None:
    mx.set_default_device(mx.gpu)
    if not q8.available():
        raise RuntimeError(
            "Apple M5+ NAX GPU required "
            f"(metal={mx.metal.is_available()}, "
            f"default_device={mx.default_device()!r}, "
            f"arch={nax_detect.gpu_architecture()!r}, "
            f"forced_fallback={nax_detect.gpu_family_fallback_forced()})"
        )


def _dump_json(payload: dict[str, Any], json_path: str | None) -> None:
    def _default(obj: Any) -> Any:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.generic):
            return obj.item()
        return str(obj)

    text = json.dumps(payload, indent=2, default=_default)
    print(text)
    if json_path:
        out = Path(json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


def run_gpu_parity(
    *,
    cos_min: float = 0.99999,
    json_path: str | None = None,
) -> dict[str, Any]:
    """Verify FP16 & BF16 cos >= 0.99999 vs mx.quantized_matmul on Qwen4 + tail shapes."""
    _require_live_nax_gpu()
    therm_start = _read_thermal_pressure()
    rows_list = (4, 6, 8, 12, 16)
    parity_shapes = list(QWEN4_TARGET_SHAPES) + [
        ("tail_192x96", 192, 96),
        ("tail_64x32", 64, 32),
    ]
    results: list[dict[str, Any]] = []
    failures: list[str] = []

    print(
        f"{'dtype':<5} {'gs':>2} {'label':<20} {'M':>2} {'shape':<13} {'tile':<13} "
        f"{'cos':>11} {'rel_rmse':>10} {'max_abs':>10} {'status':<6}"
    )
    print("-" * 108)

    for dt_name, dt in (("fp16", mx.float16), ("bf16", mx.bfloat16)):
        dt_seed = 1000 if dt_name == "fp16" else 2000
        for label, k, n in parity_shapes:
            # Test both gs=64 and gs=32 (skip gs=32 duplicate on 508 MB lm_head? Keep quick!).
            gs_list = (64,) if n >= 65536 else (32, 64)
            wf = (mx.random.normal((n, k), key=mx.random.key(dt_seed + k * 3 + n)) * 0.04).astype(dt)
            mx.eval(wf)
            for gs in gs_list:
                wq, sc, bi = mx.quantize(wf, group_size=gs, bits=8, mode="affine")
                mx.eval(wq, sc, bi)
                for m in rows_list:
                    x = (
                        mx.random.normal((1, m, k), key=mx.random.key(dt_seed + m * 131 + n + gs))
                        * 0.3
                    ).astype(dt)
                    mx.eval(x)
                    ref = mx.quantized_matmul(
                        x, wq, sc, bi, transpose=True, group_size=gs, bits=8, mode="affine"
                    )
                    sk_list: tuple[int | None, ...] = (
                        (1, 2, 4) if (k == 4096 and n == 2048 and m in (8, 16) and gs == 64) else (None,)
                    )
                    for sk_arg in sk_list:
                        bm, n_sgs, sg_n, eff_sk = q8.select_tile(m, k, n, split_k=sk_arg)
                        got = q8.nax_q8_matmul(x, wq, sc, bi, group_size=gs, split_k=sk_arg)
                        mx.eval(ref, got)
                        met = _metrics_np(
                            np.array(got.astype(mx.float32)),
                            np.array(ref.astype(mx.float32)),
                        )
                        ok = (
                            tuple(got.shape) == (1, m, n)
                            and got.dtype == dt
                            and np.isfinite(met["max_abs"])
                            and met["cos"] >= cos_min
                        )
                        tile_str = f"{bm}x{n_sgs * sg_n}_s{n_sgs}_k{eff_sk}"
                        rec = {
                            "dtype": dt_name,
                            "group_size": gs,
                            "label": label,
                            "m": m,
                            "k": k,
                            "n": n,
                            "tile": tile_str,
                            "split_k": eff_sk,
                            **{kk: round(vv, 9) for kk, vv in met.items()},
                            "ok": ok,
                        }
                        results.append(rec)
                        if not ok:
                            failures.append(
                                f"{dt_name} g{gs} {label} M={m} sk={eff_sk}: cos={met['cos']:.8f}"
                            )
                        print(
                            f"{dt_name:<5} {gs:>2} {label:<20} {m:>2} {f'{k}->{n}':<13} {tile_str:<13} "
                            f"{met['cos']:>11.8f} {met['rel_rmse']:>10.6f} {met['max_abs']:>10.5f} "
                            f"{'PASS' if ok else 'FAIL':<6}"
                        )
                    del x, ref
                del wq, sc, bi
            del wf
            mx.clear_cache()

        # Verify M=1 and all-supported-tile sweep on (256 -> 128).
        wf = (mx.random.normal((128, 256), key=mx.random.key(dt_seed + 77)) * 0.04).astype(dt)
        wq, sc, bi = mx.quantize(wf, group_size=64, bits=8, mode="affine")
        x1 = (mx.random.normal((1, 256), key=mx.random.key(dt_seed + 79)) * 0.3).astype(dt)
        ref1 = mx.quantized_matmul(
            x1, wq, sc, bi, transpose=True, group_size=64, bits=8, mode="affine"
        )
        mx.eval(wq, sc, bi, x1, ref1)
        for n_sgs, sg_n in q8.SUPPORTED_TILES:
            for sk in (1, 2, 4):
                got1 = q8._dispatch_tile(
                    x1, wq, sc, bi, group_size=64, n_sgs=n_sgs, sg_n=sg_n, split_k=sk
                )
                mx.eval(got1)
                met = _metrics_np(
                    np.array(got1.astype(mx.float32)),
                    np.array(ref1.astype(mx.float32)),
                )
                ok = met["cos"] >= cos_min and np.isfinite(met["max_abs"])
                tile_str = f"8x{n_sgs * sg_n}_s{n_sgs}_k{sk}"
                results.append({
                    "dtype": dt_name,
                    "group_size": 64,
                    "label": "tile_sweep_m1",
                    "m": 1,
                    "k": 256,
                    "n": 128,
                    "tile": tile_str,
                    "split_k": sk,
                    **{kk: round(vv, 9) for kk, vv in met.items()},
                    "ok": ok,
                })
                if not ok:
                    failures.append(f"{dt_name} tile_sweep_m1 {tile_str}: cos={met['cos']:.8f}")
        del wf, wq, sc, bi, x1, ref1
        mx.clear_cache()

    # BF16 > 65504 non-overflow check (would overflow to inf/NaN under half staging).
    wf_big = (mx.random.normal((256, 512), key=mx.random.key(9001)) * 2000.0).astype(mx.bfloat16)
    x_big = (mx.random.normal((8, 512), key=mx.random.key(9002)) * 500.0).astype(mx.bfloat16)
    wq_b, sc_b, bi_b = mx.quantize(wf_big, group_size=64, bits=8, mode="affine")
    ref_b = mx.quantized_matmul(
        x_big, wq_b, sc_b, bi_b, transpose=True, group_size=64, bits=8, mode="affine"
    )
    got_b = q8.nax_q8_matmul(x_big, wq_b, sc_b, bi_b, group_size=64, split_k=2)
    mx.eval(ref_b, got_b)
    got_b_np = np.array(got_b.astype(mx.float32))
    ref_b_np = np.array(ref_b.astype(mx.float32))
    met_b = _metrics_np(got_b_np, ref_b_np)
    ok_b = bool(np.all(np.isfinite(got_b_np)) and met_b["cos"] >= cos_min)
    bm_b, ns_b, sn_b, sk_b = q8.select_tile(8, 512, 256, split_k=2)
    results.append({
        "dtype": "bf16",
        "group_size": 64,
        "label": "bf16_gt_65504",
        "m": 8,
        "k": 512,
        "n": 256,
        "tile": f"{bm_b}x{ns_b * sn_b}_s{ns_b}_k{sk_b}",
        "split_k": sk_b,
        **{kk: round(vv, 9) for kk, vv in met_b.items()},
        "ok": ok_b,
    })
    if not ok_b:
        failures.append(f"bf16_gt_65504: finite={np.all(np.isfinite(got_b_np))} cos={met_b['cos']:.8f}")
    del wf_big, x_big, wq_b, sc_b, bi_b, ref_b, got_b
    mx.clear_cache()

    therm_end = _read_thermal_pressure()
    payload = {
        "mode": "gpu_parity",
        "architecture": nax_detect.gpu_architecture(),
        "cos_min": cos_min,
        "thermal_start": therm_start,
        "thermal_end": therm_end,
        "total_cases": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "failed": len(failures),
        "failures": failures,
        "results": results,
    }
    _dump_json(payload, json_path)
    return payload


def run_gpu_bench(
    *,
    dtype_choice: str = "both",
    group_size: int = 64,
    banks: int = 4,
    warmup: int = 8,
    iters: int = 32,
    sweep_tiles: bool = False,
    json_path: str | None = None,
) -> dict[str, Any]:
    """Cold/rotated interleaved A B A B benchmark: nax_q8_matmul vs mx.quantized_matmul."""
    _require_live_nax_gpu()
    therm_start = _read_thermal_pressure()
    rows_list = (4, 6, 8, 12, 16)
    dtypes = (
        (("fp16", mx.float16), ("bf16", mx.bfloat16))
        if dtype_choice == "both"
        else (("fp16", mx.float16),)
        if dtype_choice == "fp16"
        else (("bf16", mx.bfloat16),)
    )
    all_rows: list[dict[str, Any]] = []
    rollups: list[dict[str, Any]] = []
    max_bank_budget = 512 * 1024 * 1024  # Keep peak per-shape RAM gentle (Law 5).

    for dt_name, dt in dtypes:
        per_shape: dict[tuple[str, int], dict[str, float]] = {}
        print(
            f"\n=== nax_q8_matmul GPU Bench ({dt_name}, g{group_size}, "
            f"banks<={banks}, warmup={warmup}, iters={iters}) ==="
        )
        print(
            f"{'M':>2} {'label':<20} {'shape':<13} {'bnk':>3} {'MB':>6} {'tile':<12} "
            f"{'qmm(ms)':>8} {'nax(ms)':>8} {'qmm GB/s':>9} {'nax GB/s':>9} {'speedup':>8}"
        )
        print("-" * 108)

        for label, k, n in QWEN4_TARGET_SHAPES:
            w_bytes = _q8_weight_bytes(k, n, group_size)
            if n >= 65536:
                eff_banks = max(1, min(int(banks), 2))
            else:
                # Rotate enough banks to exceed L2/SLC while staying <= 512 MiB.
                min_cold = max(int(banks), (128 * 1024 * 1024 + w_bytes - 1) // w_bytes)
                cap_banks = max(1, max_bank_budget // w_bytes)
                eff_banks = max(1, min(min_cold, cap_banks))

            bank_weights: list[tuple[mx.array, mx.array, mx.array]] = []
            for bi_idx in range(eff_banks):
                seed = (100 if dt_name == "fp16" else 200) + k + n * 7 + bi_idx * 997
                wf = (mx.random.normal((n, k), key=mx.random.key(seed)) * 0.04).astype(dt)
                wq, sc, bi = mx.quantize(wf, group_size=group_size, bits=8, mode="affine")
                mx.eval(wq, sc, bi)
                bank_weights.append((wq, sc, bi))
                del wf

            for m in rows_list:
                x = (mx.random.normal((m, k), key=mx.random.key(m * 313 + n)) * 0.3).astype(dt)
                mx.eval(x)
                bm, n_sgs, sg_n, sk = q8.select_tile(m, k, n)
                tile_str = f"{bm}x{n_sgs * sg_n}_k{sk}"
                io_bytes = w_bytes + (m * k + m * n) * 2

                # Warmup both arms.
                for w_step in range(warmup):
                    wq, sc, bi = bank_weights[w_step % eff_banks]
                    mx.eval(
                        mx.quantized_matmul(
                            x, wq, sc, bi, transpose=True, group_size=group_size, bits=8, mode="affine"
                        )
                    )
                    mx.eval(q8.nax_q8_matmul(x, wq, sc, bi, group_size=group_size))

                qmm_ms_list: list[float] = []
                nax_ms_list: list[float] = []
                for step in range(iters):
                    b_a = bank_weights[(step * 2) % eff_banks]
                    b_b = bank_weights[(step * 2 + 1) % eff_banks]
                    if step % 2 == 0:
                        t0 = time.perf_counter()
                        mx.eval(
                            mx.quantized_matmul(
                                x, b_a[0], b_a[1], b_a[2],
                                transpose=True, group_size=group_size, bits=8, mode="affine",
                            )
                        )
                        qmm_ms_list.append((time.perf_counter() - t0) * 1e3)
                        t1 = time.perf_counter()
                        mx.eval(q8.nax_q8_matmul(x, b_b[0], b_b[1], b_b[2], group_size=group_size))
                        nax_ms_list.append((time.perf_counter() - t1) * 1e3)
                    else:
                        t1 = time.perf_counter()
                        mx.eval(q8.nax_q8_matmul(x, b_a[0], b_a[1], b_a[2], group_size=group_size))
                        nax_ms_list.append((time.perf_counter() - t1) * 1e3)
                        t0 = time.perf_counter()
                        mx.eval(
                            mx.quantized_matmul(
                                x, b_b[0], b_b[1], b_b[2],
                                transpose=True, group_size=group_size, bits=8, mode="affine",
                            )
                        )
                        qmm_ms_list.append((time.perf_counter() - t0) * 1e3)

                qmm_ms = float(np.median(qmm_ms_list))
                nax_ms = float(np.median(nax_ms_list))
                qmm_gbs = (io_bytes / (qmm_ms * 1e-3)) / 1e9 if qmm_ms > 0 else 0.0
                nax_gbs = (io_bytes / (nax_ms * 1e-3)) / 1e9 if nax_ms > 0 else 0.0
                spd = qmm_ms / nax_ms if nax_ms > 0 else 0.0

                rec: dict[str, Any] = {
                    "dtype": dt_name,
                    "group_size": group_size,
                    "label": label,
                    "m": m,
                    "k": k,
                    "n": n,
                    "banks": eff_banks,
                    "weight_mb": round(w_bytes / 1e6, 2),
                    "tile": tile_str,
                    "qmm_ms": round(qmm_ms, 4),
                    "nax_ms": round(nax_ms, 4),
                    "qmm_gbs": round(qmm_gbs, 1),
                    "nax_gbs": round(nax_gbs, 1),
                    "speedup_x": round(spd, 3),
                }

                if sweep_tiles and m in (8, 16):
                    sweep: dict[str, float] = {}
                    sk_cands = (1, 2, 4) if n <= 4096 else (1,)
                    for c_sgs, c_sgn in q8.SUPPORTED_TILES:
                        for c_sk in sk_cands:
                            for ws in range(3):
                                bw = bank_weights[ws % eff_banks]
                                mx.eval(
                                    q8._dispatch_tile(
                                        x, bw[0], bw[1], bw[2],
                                        group_size=group_size,
                                        n_sgs=c_sgs, sg_n=c_sgn, split_k=c_sk,
                                    )
                                )
                            ts: list[float] = []
                            for si in range(max(8, iters // 2)):
                                bw = bank_weights[si % eff_banks]
                                ta = time.perf_counter()
                                mx.eval(
                                    q8._dispatch_tile(
                                        x, bw[0], bw[1], bw[2],
                                        group_size=group_size,
                                        n_sgs=c_sgs, sg_n=c_sgn, split_k=c_sk,
                                    )
                                )
                                ts.append((time.perf_counter() - ta) * 1e3)
                            sweep[f"s{c_sgs}x{c_sgn}_sk{c_sk}"] = round(float(np.median(ts)), 4)
                    rec["tile_sweep_ms"] = sweep

                all_rows.append(rec)
                per_shape[(label, m)] = {"qmm_ms": qmm_ms, "nax_ms": nax_ms}
                print(
                    f"{m:>2} {label:<20} {f'{k}->{n}':<13} {eff_banks:>3} "
                    f"{w_bytes / 1e6:>6.1f} {tile_str:<12} "
                    f"{qmm_ms:>8.4f} {nax_ms:>8.4f} {qmm_gbs:>9.1f} {nax_gbs:>9.1f} {spd:>7.2f}x"
                )
                del x

            del bank_weights
            mx.clear_cache()

        print(f"\n40L Fused Trunk (80 launches) + lm_head Rollup ({dt_name}, g{group_size}):")
        for m in rows_list:
            t_qmm = sum(cnt * per_shape[(lbl, m)]["qmm_ms"] for lbl, cnt, _, _ in QWEN4_FUSED_TRUNK_COUNTS)
            t_nax = sum(cnt * per_shape[(lbl, m)]["nax_ms"] for lbl, cnt, _, _ in QWEN4_FUSED_TRUNK_COUNTS)
            lm_qmm = per_shape[("lm_head", m)]["qmm_ms"]
            lm_nax = per_shape[("lm_head", m)]["nax_ms"]
            tot_qmm = t_qmm + lm_qmm
            tot_nax = t_nax + lm_nax
            roll = {
                "dtype": dt_name,
                "group_size": group_size,
                "m": m,
                "trunk_qmm_ms": round(t_qmm, 3),
                "trunk_nax_ms": round(t_nax, 3),
                "trunk_speedup_x": round(t_qmm / t_nax if t_nax > 0 else 0.0, 3),
                "lm_head_qmm_ms": round(lm_qmm, 3),
                "lm_head_nax_ms": round(lm_nax, 3),
                "total_qmm_ms": round(tot_qmm, 3),
                "total_nax_ms": round(tot_nax, 3),
                "total_speedup_x": round(tot_qmm / tot_nax if tot_nax > 0 else 0.0, 3),
                "saved_ms": round(tot_qmm - tot_nax, 3),
            }
            rollups.append(roll)
            print(
                f"  M={m:>2}: trunk {t_qmm:.3f} -> {t_nax:.3f} ms ({roll['trunk_speedup_x']:.2f}x) | "
                f"lm_head {lm_qmm:.3f} -> {lm_nax:.3f} ms | "
                f"total {tot_qmm:.3f} -> {tot_nax:.3f} ms ({roll['total_speedup_x']:.2f}x, "
                f"saved {roll['saved_ms']:+.3f} ms)"
            )

    therm_end = _read_thermal_pressure()
    payload = {
        "mode": "gpu_bench",
        "architecture": nax_detect.gpu_architecture(),
        "dtype": dtype_choice,
        "group_size": group_size,
        "warmup": warmup,
        "iters": iters,
        "thermal_start": therm_start,
        "thermal_end": therm_end,
        "rollups": rollups,
        "rows": all_rows,
    }
    _dump_json(payload, json_path)
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="nax_q8_matmul live-GPU parity and cold/rotated benchmark runner."
    )
    parser.add_argument("--gpu-parity", action="store_true", help="Run live GPU parity checks.")
    parser.add_argument("--gpu-bench", action="store_true", help="Run live GPU microbenchmark.")
    parser.add_argument("--dtype", choices=("both", "fp16", "bf16"), default="both")
    parser.add_argument("--group-size", type=int, choices=(32, 64), default=64)
    parser.add_argument("--banks", type=int, default=4, help="Min rotated weight banks.")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--cos-min", type=float, default=0.99999)
    parser.add_argument(
        "--sweep-tiles",
        action="store_true",
        help="Also sweep all SUPPORTED_TILES and split_k at M=(8, 16).",
    )
    parser.add_argument("--json", dest="json_path", default=None, help="Optional JSON output path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not (args.gpu_parity or args.gpu_bench):
        mx.set_default_device(mx.cpu)
        print("Pass --gpu-parity and/or --gpu-bench (or run pytest -m 'not gpu').")
        return 2
    rc = 0
    if args.gpu_parity:
        parity = run_gpu_parity(
            cos_min=args.cos_min,
            json_path=args.json_path if not args.gpu_bench else None,
        )
        if parity["failed"] > 0:
            rc = 1
    if args.gpu_bench:
        run_gpu_bench(
            dtype_choice=args.dtype,
            group_size=args.group_size,
            banks=args.banks,
            warmup=args.warmup,
            iters=args.iters,
            sweep_tiles=args.sweep_tiles,
            json_path=args.json_path,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
