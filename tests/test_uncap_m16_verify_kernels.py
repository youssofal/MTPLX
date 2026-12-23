# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, offline Metal compile, and CLI GPU parity tests for M=1..16 verify kernels.

Default pytest run (``-m "not gpu"``) executes strictly on CPU plus offline
``xcrun -sdk macosx metal`` compiler checks (zero live GPU / Metal dispatch).

Lead runs GPU parity under ``~/.mtplx/locks/gpu-model.lock`` via:
    PYTHONPATH=$(pwd) .venv/bin/python tests/test_uncap_m16_verify_kernels.py --gpu-parity
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import mlx.core as mx

if __name__ == "__main__" and "--gpu-parity" not in sys.argv:
    mx.set_default_device(mx.cpu)

import numpy as np
import pytest

from tests.metal_source import module_source


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)

from mtplx import nax_detect
from mtplx.kernels import (
    gdn_rows_fused,
    hc_verify_read,
    hc_verify_read_q4,
    hc_verify_read_q8,
    qsa_dense_band_sdpa,
    qsa_nax_split_verify,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
M1_MAX_THREADS = 704
TG_SOFT_LIMIT_BYTES = 18 * 1024
TG_HARD_LIMIT_BYTES = 32 * 1024

OWNED_KERNEL_FILES = (
    "mtplx/kernels/hc_verify_read_q4.py",
    "mtplx/kernels/hc_verify_read_q8.py",
    "mtplx/kernels/hc_verify_read.py",
    "mtplx/kernels/gdn_rows_fused.py",
    "mtplx/kernels/qsa_nax_split_verify.py",
    "mtplx/kernels/qsa_dense_band_sdpa.py",
)


def _wrap_metal_kernel(header: str, sig: str, body: str, name: str = "test_kern") -> str:
    return f"{header}\nkernel void {name}(\n{sig}\n) {{\n{body}\n}}\n"


def _compile_metal_offline(
    source: str,
    *,
    std: str = "metal3.1",
    label: str = "",
    include_dirs: tuple[str, ...] = (),
) -> None:
    """Compile MSL offline via stdin (zero GPU execution, zero /tmp files)."""
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-x",
        "metal",
        f"-std={std}",
        *[f"-I{inc}" for inc in include_dirs],
        "-c",
        "-",
        "-o",
        "/dev/null",
    ]
    proc = subprocess.run(
        cmd,
        input=source,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Offline Metal compile failed ({label}, std={std}, rc={proc.returncode}):\n"
            f"{proc.stderr}"
        )


# ---------------------------------------------------------------------------
# 1. Support predicates & M=4, 8, 12, 16 contracts (pure CPU)
# ---------------------------------------------------------------------------


def test_hc_q4_m16_support_and_nr2_default_8(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    assert hc_verify_read_q4.MIN_ROWS == 1
    assert hc_verify_read_q4.MAX_ROWS == 16
    assert hc_verify_read_q4.DEFAULT_NR2_MAX_ROWS == 8
    assert hc_verify_read_q4.ENV_NR2_MAX_ROWS == "MTPLX_HC_Q4_NR2_MAX_ROWS"

    for gs in (32, 64):
        for hc in (2, 4, 8):
            for rows in (1, 4, 8, 12, 15, 16):
                for dt in (mx.bfloat16, mx.float16):
                    assert hc_verify_read_q4.hc_verify_q4_supported(
                        hc, 2048, 256, rows, dt, group_size=gs
                    )
        assert hc_verify_read_q4.hc_verify_q4_supported(4, 2560, 320, 16, mx.bfloat16, group_size=gs)
        assert not hc_verify_read_q4.hc_verify_q4_supported(4, 2048, 256, 0, mx.bfloat16, group_size=gs)
        assert not hc_verify_read_q4.hc_verify_q4_supported(4, 2048, 256, 17, mx.bfloat16, group_size=gs)

    monkeypatch.delenv(hc_verify_read_q4.ENV_NR2_MAX_ROWS, raising=False)
    assert hc_verify_read_q4.hc_verify_q4_nr2_max_rows() == 8
    for r in (1, 2, 4, 5, 8):
        assert hc_verify_read_q4._fused_l1_nr(r) == 2
    for r in (9, 12, 15, 16):
        assert hc_verify_read_q4._fused_l1_nr(r) == 1

    monkeypatch.setenv(hc_verify_read_q4.ENV_NR2_MAX_ROWS, "-5")
    assert hc_verify_read_q4.hc_verify_q4_nr2_max_rows() == 0
    assert hc_verify_read_q4._fused_l1_nr(1) == 1

    monkeypatch.setenv(hc_verify_read_q4.ENV_NR2_MAX_ROWS, "99")
    assert hc_verify_read_q4.hc_verify_q4_nr2_max_rows() == 16
    assert hc_verify_read_q4._fused_l1_nr(16) == 2

    monkeypatch.setenv(hc_verify_read_q4.ENV_NR2_MAX_ROWS, "bad")
    assert hc_verify_read_q4.hc_verify_q4_nr2_max_rows() == 8


def test_hc_q4_kernel_cache_and_name_distinct_by_nr(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str] = []

    def _fake_metal_kernel(*, name: str, **kwargs):
        created.append(name)
        return SimpleNamespace(name=name, header=kwargs["header"])

    monkeypatch.setattr(mx.fast, "metal_kernel", _fake_metal_kernel)
    hc_verify_read_q4._fused_l1_q4_kernel.cache_clear()
    try:
        monkeypatch.setenv(hc_verify_read_q4.ENV_NR2_MAX_ROWS, "8")
        k_nr2 = hc_verify_read_q4._fused_l1_q4_kernel(4, 2048, 256, 8, 64, "1.000000000e-06f", True, True)
        monkeypatch.setenv(hc_verify_read_q4.ENV_NR2_MAX_ROWS, "4")
        k_nr1 = hc_verify_read_q4._fused_l1_q4_kernel(4, 2048, 256, 8, 64, "1.000000000e-06f", True, True)
        assert k_nr2 is not k_nr1
        assert k_nr2.name != k_nr1.name
        assert "_nr2_" in k_nr2.name and "#define NR 2\n" in k_nr2.header
        assert "_nr1_" in k_nr1.name and "#define NR 1\n" in k_nr1.header
        assert len(created) == 2
    finally:
        hc_verify_read_q4._fused_l1_q4_kernel.cache_clear()


def test_hc_q8_m16_support_and_nr2_unroll2_default_8(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    assert hc_verify_read_q8.MIN_ROWS == 1
    assert hc_verify_read_q8.MAX_ROWS == 64
    assert hc_verify_read_q8._SMALL_MAX_ROWS == 16
    assert hc_verify_read_q8.DEFAULT_NR2_MAX_ROWS == 8
    assert hc_verify_read_q8.ENV_NR2_MAX_ROWS == "MTPLX_HC_Q8_NR2_MAX_ROWS"

    for hc in (2, 4, 8):
        for rows in (1, 4, 8, 12, 15, 16, 17, 24, 32, 48, 64):
            for dt in (mx.bfloat16, mx.float16):
                assert hc_verify_read_q8.hc_verify_q8_supported(hc, 2048, 256, rows, dt)
    assert hc_verify_read_q8.hc_verify_q8_supported(4, 2560, 320, 16, mx.bfloat16)
    assert hc_verify_read_q8.hc_verify_q8_supported(4, 2560, 320, 64, mx.bfloat16)
    assert not hc_verify_read_q8.hc_verify_q8_supported(4, 2048, 256, 0, mx.bfloat16)
    assert not hc_verify_read_q8.hc_verify_q8_supported(4, 2048, 256, 65, mx.bfloat16)

    monkeypatch.delenv(hc_verify_read_q8.ENV_NR2_MAX_ROWS, raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_HC_VERIFY_Q8_NR", raising=False)
    assert hc_verify_read_q8.hc_verify_q8_nr2_max_rows() == 8
    for r in (1, 4, 5, 8):
        assert hc_verify_read_q8._fused_l1_nr(r) == 2
        assert hc_verify_read_q8._down_unroll2(r) == 1
    for r in (9, 12, 15, 16):
        assert hc_verify_read_q8._fused_l1_nr(r) == 1
        assert hc_verify_read_q8._down_unroll2(r) == 0

    monkeypatch.setenv(hc_verify_read_q8.ENV_NR2_MAX_ROWS, "-1")
    assert hc_verify_read_q8.hc_verify_q8_nr2_max_rows() == 0
    assert hc_verify_read_q8._fused_l1_nr(4) == 1
    assert hc_verify_read_q8._down_unroll2(4) == 0

    monkeypatch.setenv(hc_verify_read_q8.ENV_NR2_MAX_ROWS, "32")
    assert hc_verify_read_q8.hc_verify_q8_nr2_max_rows() == 16
    assert hc_verify_read_q8._fused_l1_nr(16) == 2
    assert hc_verify_read_q8._down_unroll2(16) == 1

    monkeypatch.setenv(hc_verify_read_q8.ENV_NR2_MAX_ROWS, "not_an_int")
    assert hc_verify_read_q8.hc_verify_q8_nr2_max_rows() == 8

    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_Q8_NR", "4")
    assert hc_verify_read_q8._fused_l1_nr(16) == 4


def test_hc_q8_kernel_cache_and_name_distinct_by_nr_and_unroll2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_metal_kernel(*, name: str, **kwargs):
        return SimpleNamespace(name=name, header=kwargs["header"])

    monkeypatch.setattr(mx.fast, "metal_kernel", _fake_metal_kernel)
    monkeypatch.delenv("MTPLX_QWEN4_HC_VERIFY_Q8_NR", raising=False)
    hc_verify_read_q8._fused_l1_kernel.cache_clear()
    hc_verify_read_q8._down_kernel.cache_clear()
    try:
        monkeypatch.setenv(hc_verify_read_q8.ENV_NR2_MAX_ROWS, "8")
        l1_nr2 = hc_verify_read_q8._fused_l1_kernel(4, 2048, 256, 8, "1.000000000e-06f", True, True)
        d_u1 = hc_verify_read_q8._down_kernel(4, 2048, 256, 8, True)
        monkeypatch.setenv(hc_verify_read_q8.ENV_NR2_MAX_ROWS, "4")
        l1_nr1 = hc_verify_read_q8._fused_l1_kernel(4, 2048, 256, 8, "1.000000000e-06f", True, True)
        d_u0 = hc_verify_read_q8._down_kernel(4, 2048, 256, 8, True)

        assert l1_nr2 is not l1_nr1 and l1_nr2.name != l1_nr1.name
        assert "_nr2_" in l1_nr2.name and "#define NR 2\n" in l1_nr2.header
        assert "_nr1_" in l1_nr1.name and "#define NR 1\n" in l1_nr1.header

        assert d_u1 is not d_u0 and d_u1.name != d_u0.name
        assert "_u1_" in d_u1.name and "#define HC_DOWN_UNROLL2 1\n" in d_u1.header
        assert "_u0_" in d_u0.name and "#define HC_DOWN_UNROLL2 0\n" in d_u0.header
    finally:
        hc_verify_read_q8._fused_l1_kernel.cache_clear()
        hc_verify_read_q8._down_kernel.cache_clear()


def test_hc_verify_read_m16_bounds_and_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hc_verify_read.MIN_ROWS == 1
    assert hc_verify_read.MAX_ROWS == 64
    assert hc_verify_read._GEMV_WIDE_MAX_ROWS == 15
    assert hc_verify_read._COMPILED_WIDE_GEMV_MAX_ROWS == 64
    assert hc_verify_read.EAGER_MAX_ROWS == 64

    monkeypatch.delenv(hc_verify_read.ENV_ROW_REUSE, raising=False)
    for rows in (4, 8, 12, 16):
        assert hc_verify_read._effective_nv(rows) == rows
    assert hc_verify_read._effective_nv(16, reuse=False) == 4
    assert hc_verify_read._passes(16) == (4, 4)
    assert hc_verify_read._k_lanes(16, 256) == 16
    assert hc_verify_read._k_lanes(16, 64) == 32
    assert hc_verify_read.down_split_parts(4, 2048, 256, 16) == 0

    # _NORM_SOURCE SHA-256 contract remains unchanged.
    assert hashlib.sha256(hc_verify_read._NORM_SOURCE.encode()).hexdigest()[:16] == "dc3f6d0539842b48"


def test_gdn_rows_fused_m16_contract_and_tg_budget() -> None:
    assert gdn_rows_fused.MIN_ROWS == 2
    assert gdn_rows_fused.MAX_ROWS == 16
    assert gdn_rows_fused.geometry_supported(32, 16, 128)
    assert gdn_rows_fused.geometry_supported(48, 16, 128)
    for t in gdn_rows_fused.THREAD_LAYOUTS:
        assert t <= M1_MAX_THREADS
    for rows in (4, 8, 12, 16):
        tg_bytes = gdn_rows_fused.threadgroup_memory_bytes(rows, head_dim=128)
        assert tg_bytes <= TG_SOFT_LIMIT_BYTES
        assert tg_bytes <= TG_HARD_LIMIT_BYTES
    assert gdn_rows_fused.threadgroup_memory_bytes(16, head_dim=128) == 17_024


def test_qsa_nax_split_verify_m16_default_on_and_kill_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(qsa_nax_split_verify.ENV_SWITCH, raising=False)
    monkeypatch.delenv(qsa_nax_split_verify.ENV_WIDE_M16, raising=False)

    assert qsa_nax_split_verify.MIN_ROWS == 2
    assert qsa_nax_split_verify.MAX_ROWS == 16
    assert qsa_nax_split_verify.NSPLIT_LOW == 32
    assert qsa_nax_split_verify.NSPLIT_HIGH == 16
    assert qsa_nax_split_verify.NSPLIT_WIDE == 8
    assert qsa_nax_split_verify.wide_m16_enabled() is True
    assert qsa_nax_split_verify.effective_max_rows() == 16

    assert qsa_nax_split_verify.choose_n_splits(4) == 32
    assert qsa_nax_split_verify.choose_n_splits(8) == 16
    assert qsa_nax_split_verify.choose_n_splits(12) == 16
    assert qsa_nax_split_verify.choose_n_splits(15) == 16
    assert qsa_nax_split_verify.choose_n_splits(16) == 8

    g16 = qsa_nax_split_verify.dispatch_geometry(heads=16, kv_heads=2, rows=16)
    g16_ns16 = qsa_nax_split_verify.dispatch_geometry(heads=16, kv_heads=2, rows=16, n_splits=16)
    assert g16["n_splits"] == 8
    assert g16["pass1_total_tgs"] == 256
    assert g16["pass1_threads"] == 64 <= M1_MAX_THREADS
    assert g16["pass2_threads"] == 256 <= M1_MAX_THREADS
    assert g16["pass1_tg_bytes"] == 2048 <= TG_SOFT_LIMIT_BYTES
    assert g16["pacc_bytes_f32"] == g16_ns16["pacc_bytes_f32"] // 2

    kv = mx.zeros((1, 2, 512, 256), dtype=mx.bfloat16)
    for rows in (4, 8, 12, 16):
        q = mx.zeros((1, 16, rows, 256), dtype=mx.bfloat16)
        idx = mx.zeros((rows, 64), dtype=mx.int32)
        ok = mx.ones((rows, 64), dtype=mx.bool_)
        gate = mx.zeros((1, rows, 16, 256), dtype=mx.bfloat16)
        assert qsa_nax_split_verify.serves_tokens(q, kv, kv, idx, ok, check_device=False)
        assert qsa_nax_split_verify.serves_blocks(q, kv, kv, idx, ok, check_device=False)
        assert qsa_nax_split_verify.serves_dense(q, kv, kv, gate, check_device=False)

    q17 = mx.zeros((1, 16, 17, 256), dtype=mx.bfloat16)
    assert not qsa_nax_split_verify.serves_tokens(
        q17, kv, kv, mx.zeros((17, 64), dtype=mx.int32), mx.ones((17, 64), dtype=mx.bool_),
        check_device=False,
    )

    # Kill switch MTPLX_QSA_NAX_SPLIT_VERIFY_M16=0 restores legacy MAX=15.
    monkeypatch.setenv(qsa_nax_split_verify.ENV_WIDE_M16, "0")
    assert qsa_nax_split_verify.wide_m16_enabled() is False
    assert qsa_nax_split_verify.effective_max_rows() == 15
    q16 = mx.zeros((1, 16, 16, 256), dtype=mx.bfloat16)
    idx16 = mx.zeros((16, 64), dtype=mx.int32)
    ok16 = mx.ones((16, 64), dtype=mx.bool_)
    gate16 = mx.zeros((1, 16, 16, 256), dtype=mx.bfloat16)
    assert not qsa_nax_split_verify.serves_tokens(q16, kv, kv, idx16, ok16, check_device=False)
    assert not qsa_nax_split_verify.serves_blocks(q16, kv, kv, idx16, ok16, check_device=False)
    assert not qsa_nax_split_verify.serves_dense(q16, kv, kv, gate16, check_device=False)

    # Non-NAX GPUs remain rejected.
    monkeypatch.delenv(qsa_nax_split_verify.ENV_WIDE_M16, raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert qsa_nax_split_verify.available() is False


def test_vector_sdpa_qlen_heads_limit_m16_16384(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(qsa_dense_band_sdpa.VECTOR_SDPA_LIMIT_ENV, raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    assert qsa_dense_band_sdpa.VECTOR_SDPA_WIDE_KV_MAX_LEN == 16384

    for kv_len in (4096, 8192, 12288, 16384, 24576):
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(
            chip_tier="M1_M2", kv_len=kv_len
        ) == 32

    for tier in ("M3_M4", "M5_NAX"):
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=4096) == 384
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=8192) == 128
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=12288) == 128
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=16384) == 128
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=16385) == 32
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=24576) == 32

    # At M=16, GQA=8 (35B), 16*8 == 128 fits single launch up to 16384 KV (8 MiB bf16 score plane).
    limit_16k = qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier="M5_NAX", kv_len=16384)
    assert 16 * 8 <= limit_16k
    assert 16 * 16 * 16384 * 2 == 8 * 1024 * 1024


def test_threadgroup_byte_and_thread_ceilings_all_hc_and_rows() -> None:
    for hc in (1, 2, 4, 8):
        threads_hc = hc * 32
        assert threads_hc <= M1_MAX_THREADS
        for rows in (4, 8, 12, 16):
            # hc_verify_read_q4 L1 tg_red[NR][HC][ROWS]
            for nr in (1, 2):
                tg_q4_l1 = nr * hc * rows * 4
                assert tg_q4_l1 <= TG_SOFT_LIMIT_BYTES
            # hc_verify_read_q4 L2 tg_mix[HC][ROWS][COLS_PER_TG] (lpc in {2, 4} -> cols in {16, 8})
            for cols in (8, 16):
                tg_q4_l2 = hc * rows * cols * 4
                assert tg_q4_l2 <= TG_SOFT_LIMIT_BYTES
            # hc_verify_read_q8 L1 tg_red[NR][HC][ROWS] (incl. NR=4 override)
            for nr in (1, 2, 4):
                tg_q8_l1 = nr * hc * rows * 4
                assert tg_q8_l1 <= TG_SOFT_LIMIT_BYTES
            # hc_verify_read_q8 L2 & 3L up tg_mix[HC][ROWS][COLS_PER_TG] (cols in {2, 4, 8})
            for cols in (2, 4, 8):
                tg_q8_l2 = hc * rows * cols * 4
                assert tg_q8_l2 <= TG_SOFT_LIMIT_BYTES
            # hc_verify_read_q8 3L down tg_red[4][ROWS]
            assert 4 * rows * 4 <= TG_SOFT_LIMIT_BYTES
            # gdn_rows_fused
            assert gdn_rows_fused.threadgroup_memory_bytes(rows, 128) <= TG_SOFT_LIMIT_BYTES


# ---------------------------------------------------------------------------
# 2. Offline Metal compiler checks (Metal 3.1 + Metal 4.0 NAX pass 1)
# ---------------------------------------------------------------------------


def test_offline_metal31_compile_hc_verify_read_q4() -> None:
    sig_l1_pending = (
        "const device T* x [[buffer(0)]],\n"
        "const device T* gamma [[buffer(1)]],\n"
        "const device uint32_t* w1_q [[buffer(2)]],\n"
        "const device T* w1_s [[buffer(3)]],\n"
        "const device T* w1_b [[buffer(4)]],\n"
        "const device T* block_out [[buffer(5)]],\n"
        "const device T* inject_in [[buffer(6)]],\n"
        "device T* small_out [[buffer(7)]],\n"
        "device T* inject_out [[buffer(8)]],\n"
        "device float* inv_rms_out [[buffer(9)]],\n"
        "device T* written [[buffer(10)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for t_name, hc, hidden, lowrank, gs, rows, nr in (
        ("bfloat", 4, 2048, 256, 64, 8, 2),
        ("bfloat", 4, 2048, 256, 64, 16, 1),
        ("half", 4, 2560, 320, 32, 8, 2),
        ("half", 8, 1024, 256, 32, 16, 2),
        ("bfloat", 2, 1024, 96, 32, 16, 1),
    ):
        hcd = hc * hidden
        hdr = (
            hc_verify_read_q4._HEADER
            + f"using T = {t_name};\n"
            + f"constant constexpr int HC = {hc};\n"
            + f"constant constexpr int D = {hidden};\n"
            + f"constant constexpr int K = {hcd};\n"
            + f"constant constexpr int QGS = {gs};\n"
            + f"constant constexpr int NG = {hcd // gs};\n"
            + f"constant constexpr int LOWRANK = {lowrank};\n"
            + f"constant constexpr int N_TOTAL = {lowrank + hc};\n"
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
            + "constant constexpr float NORM_EPS = 1.0e-6f;\n"
            + f"#define NR {nr}\n"
            + "#define HC_PENDING 1\n"
            + "#define HC_HAS_INJECT 1\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr, sig_l1_pending, hc_verify_read_q4._FUSED_L1_Q4_SOURCE),
            std="metal3.1",
            label=f"hc_q4_l1_{t_name}_h{hc}_gs{gs}_m{rows}_nr{nr}",
        )

    sig_l2 = (
        "const device T* small_in [[buffer(0)]],\n"
        "const device T* stream_in [[buffer(1)]],\n"
        "const device T* gamma [[buffer(2)]],\n"
        "const device float* inv_rms_in [[buffer(3)]],\n"
        "const device uint32_t* w2_q [[buffer(4)]],\n"
        "const device T* w2_s [[buffer(5)]],\n"
        "const device T* w2_b [[buffer(6)]],\n"
        "device T* mixed [[buffer(7)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for t_name, hc, hidden, lowrank, gs, rows in (
        ("bfloat", 4, 2048, 256, 64, 8),
        ("bfloat", 4, 2048, 256, 64, 16),
        ("half", 8, 1024, 96, 32, 16),  # lpc=2 -> 16 cols/TG, worst-case 8 KiB tg_mix
    ):
        lpc = hc_verify_read_q4._up_lanes_per_col_q4(lowrank, gs)
        hdr = (
            hc_verify_read_q4._HEADER
            + f"using T = {t_name};\n"
            + f"constant constexpr int HC = {hc};\n"
            + f"constant constexpr int D = {hidden};\n"
            + f"constant constexpr int HCD = {hc * hidden};\n"
            + f"constant constexpr int QGS = {gs};\n"
            + f"constant constexpr int LOWRANK = {lowrank};\n"
            + f"constant constexpr int NG = {lowrank // gs};\n"
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
            + f"#define LANES_PER_COL {lpc}\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr, sig_l2, hc_verify_read_q4._FUSED_L2_Q4_SOURCE),
            std="metal3.1",
            label=f"hc_q4_l2_{t_name}_h{hc}_gs{gs}_m{rows}_l{lpc}",
        )


def test_offline_metal31_compile_hc_verify_read_q8() -> None:
    sig_l1 = (
        "const device T* x [[buffer(0)]],\n"
        "const device T* gamma [[buffer(1)]],\n"
        "const device uint32_t* w1_q [[buffer(2)]],\n"
        "const device T* w1_s [[buffer(3)]],\n"
        "const device T* w1_b [[buffer(4)]],\n"
        "const device T* block_out [[buffer(5)]],\n"
        "const device T* inject_in [[buffer(6)]],\n"
        "device T* small_out [[buffer(7)]],\n"
        "device T* inject_out [[buffer(8)]],\n"
        "device float* inv_rms_out [[buffer(9)]],\n"
        "device T* written [[buffer(10)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for t_name, hc, hidden, lowrank, rows, nr in (
        ("bfloat", 4, 2048, 256, 8, 2),
        ("bfloat", 4, 2048, 256, 16, 1),
        ("half", 4, 2560, 320, 8, 2),
        ("half", 8, 1024, 256, 16, 1),
    ):
        hcd = hc * hidden
        hdr = (
            hc_verify_read_q8._HEADER
            + f"using T = {t_name};\n"
            + f"constant constexpr int HC = {hc};\n"
            + f"constant constexpr int D = {hidden};\n"
            + f"constant constexpr int K = {hcd};\n"
            + f"constant constexpr int NG = {hcd // 64};\n"
            + f"constant constexpr int LOWRANK = {lowrank};\n"
            + f"constant constexpr int N_TOTAL = {lowrank + hc};\n"
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
            + "constant constexpr float NORM_EPS = 1.0e-6f;\n"
            + f"#define NR {nr}\n"
            + "#define HC_PENDING 1\n"
            + "#define HC_HAS_INJECT 1\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr, sig_l1, hc_verify_read_q8._FUSED_L1_SOURCE),
            std="metal3.1",
            label=f"hc_q8_l1_{t_name}_h{hc}_m{rows}_nr{nr}",
        )

    sig_l2 = (
        "const device T* small_in [[buffer(0)]],\n"
        "const device T* stream_in [[buffer(1)]],\n"
        "const device T* gamma [[buffer(2)]],\n"
        "const device float* inv_rms_in [[buffer(3)]],\n"
        "const device uint32_t* w2_q [[buffer(4)]],\n"
        "const device T* w2_s [[buffer(5)]],\n"
        "const device T* w2_b [[buffer(6)]],\n"
        "device T* mixed [[buffer(7)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for t_name, hc, hidden, lowrank, rows in (
        ("bfloat", 4, 2048, 256, 8),
        ("bfloat", 4, 2048, 256, 16),
        ("half", 8, 1024, 256, 16),
    ):
        hdr = (
            hc_verify_read_q8._HEADER
            + f"using T = {t_name};\n"
            + f"constant constexpr int HC = {hc};\n"
            + f"constant constexpr int D = {hidden};\n"
            + f"constant constexpr int HCD = {hc * hidden};\n"
            + f"constant constexpr int LOWRANK = {lowrank};\n"
            + f"constant constexpr int NG = {lowrank // 64};\n"
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
            + "#define LANES_PER_COL 4\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr, sig_l2, hc_verify_read_q8._FUSED_L2_SOURCE),
            std="metal3.1",
            label=f"hc_q8_l2_{t_name}_h{hc}_m{rows}",
        )

    sig_down = (
        "const device T* normed [[buffer(0)]],\n"
        "const device uint32_t* w1_q [[buffer(1)]],\n"
        "const device T* w1_s [[buffer(2)]],\n"
        "const device T* w1_b [[buffer(3)]],\n"
        "device T* small_out [[buffer(4)]],\n"
        "device T* inject_out [[buffer(5)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for rows, u2 in ((8, 1), (16, 0)):
        hdr = (
            hc_verify_read_q8._HEADER
            + "using T = bfloat;\n"
            + "constant constexpr int HC = 4;\n"
            + "constant constexpr int K = 8192;\n"
            + "constant constexpr int NG = 128;\n"
            + "constant constexpr int LOWRANK = 256;\n"
            + "constant constexpr int N_TOTAL = 260;\n"
            + f"constant constexpr int ROWS = {rows};\n"
            + "constant constexpr float INV_HC = 0.25f;\n"
            + "#define SG_PER_TG 4\n"
            + "#define HC_HAS_INJECT 1\n"
            + f"#define HC_DOWN_UNROLL2 {u2}\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr, sig_down, hc_verify_read_q8._DOWN_SOURCE),
            std="metal3.1",
            label=f"hc_q8_down_m{rows}_u{u2}",
        )

    sig_up = (
        "const device T* small_in [[buffer(0)]],\n"
        "const device T* normed [[buffer(1)]],\n"
        "const device uint32_t* w2_q [[buffer(2)]],\n"
        "const device T* w2_s [[buffer(3)]],\n"
        "const device T* w2_b [[buffer(4)]],\n"
        "device T* mixed [[buffer(5)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for lpc in (4, 8, 16):
        hdr = (
            hc_verify_read_q8._HEADER
            + "using T = bfloat;\n"
            + "constant constexpr int HC = 4;\n"
            + "constant constexpr int D = 2048;\n"
            + "constant constexpr int HCD = 8192;\n"
            + "constant constexpr int LOWRANK = 256;\n"
            + "constant constexpr int NG = 4;\n"
            + "constant constexpr int ROWS = 16;\n"
            + "constant constexpr float INV_HC = 0.25f;\n"
            + f"#define LANES_PER_COL {lpc}\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr, sig_up, hc_verify_read_q8._UP_SOURCE),
            std="metal3.1",
            label=f"hc_q8_up_m16_l{lpc}",
        )


def test_offline_metal31_compile_hc_verify_read() -> None:
    gemv_src, reason = hc_verify_read._gemv_template()
    assert gemv_src is not None, reason
    prelude = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "#define METAL_FUNC\n"
        "#define MLX_MTL_PRAGMA_UNROLL _Pragma(\"clang loop unroll(full)\")\n"
        "struct complex64_t { float real; float imag; };\n"
    )
    sig_down = (
        "const device T* normed [[buffer(0)]],\n"
        "const device T* w_down [[buffer(1)]],\n"
        "const device T* w_inject [[buffer(2)]],\n"
        "const device T* sigmoid [[buffer(3)]],\n"
        "device T* mix [[buffer(4)]],\n"
        "device T* inject [[buffer(5)]],\n"
        "device T* down_raw [[buffer(6)]],\n"
        "device T* inject_raw [[buffer(7)]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "uint3 threadgroups_per_grid [[threadgroups_per_grid]]"
    )
    sig_up = (
        "const device T* mix [[buffer(0)]],\n"
        "const device T* w_up [[buffer(1)]],\n"
        "const device T* normed [[buffer(2)]],\n"
        "const device T* sigmoid [[buffer(3)]],\n"
        "device T* mixed [[buffer(4)]],\n"
        "device T* up_raw [[buffer(5)]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for t_name, rows, nv in (("bfloat", 8, 8), ("bfloat", 16, 16), ("half", 16, 4)):
        hdr_down = (
            prelude
            + f"using T = {t_name};\n"
            + hc_verify_read._header(4, 2048, 256, 1e-6)
            + hc_verify_read._COMMON
            + gemv_src
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr int NV = {nv};\n"
            + f"constant constexpr int KL_DOWN = {hc_verify_read._k_lanes(rows, 256)};\n"
            + "constant constexpr uint DOWN_BLOCKS = 64u;\n"
            + "constant constexpr uint INJECT_BLOCKS = 1u;\n"
            + "constant constexpr bool INJECT = true;\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr_down, sig_down, hc_verify_read._DOWN_SOURCE),
            std="metal3.1",
            label=f"hc_dense_down_{t_name}_m{rows}_nv{nv}",
        )
        hdr_up = (
            prelude
            + f"using T = {t_name};\n"
            + hc_verify_read._header(4, 2048, 256, 1e-6)
            + hc_verify_read._COMMON
            + gemv_src
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr int NV = {nv};\n"
            + f"constant constexpr int KL_UP = {hc_verify_read._k_lanes(rows, 8192)};\n"
            + "constant constexpr int UP_BLOCKS = 1;\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr_up, sig_up, hc_verify_read._UP_SOURCE),
            std="metal3.1",
            label=f"hc_dense_up_{t_name}_m{rows}_nv{nv}",
        )


def test_offline_metal31_compile_gdn_rows_fused() -> None:
    ops, why = gdn_rows_fused._library_ops()
    assert ops is not None, why
    sig = (
        "const device T* xnew [[buffer(0)]],\n"
        "const device T* zrow [[buffer(1)]],\n"
        "const device T* arow [[buffer(2)]],\n"
        "const device T* brow [[buffer(3)]],\n"
        "const device T* state [[buffer(4)]],\n"
        "const device T* cw [[buffer(5)]],\n"
        "const device float* A_log [[buffer(6)]],\n"
        "const device T* dt_bias [[buffer(7)]],\n"
        "const device StT* dstate [[buffer(8)]],\n"
        "const device T* norm_w [[buffer(9)]],\n"
        "const device T* beta_table [[buffer(10)]],\n"
        "const device float* gate_table [[buffer(11)]],\n"
        "device T* y [[buffer(12)]],\n"
        "device T* state_out [[buffer(13)]],\n"
        "device StT* dstate_out [[buffer(14)]],\n"
        "device T* q_out [[buffer(15)]],\n"
        "device T* k_out [[buffer(16)]],\n"
        "device T* v_out [[buffer(17)]],\n"
        "const constant int64_t* xnew_strides [[buffer(18)]],\n"
        "const constant int64_t* zrow_strides [[buffer(19)]],\n"
        "const constant int64_t* arow_strides [[buffer(20)]],\n"
        "const constant int64_t* brow_strides [[buffer(21)]],\n"
        "const constant int64_t* state_strides [[buffer(22)]],\n"
        "const constant int64_t* dstate_strides [[buffer(23)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    mlx_include = str(Path(mx.__file__).resolve().parent / "include")
    for t_name, hv, hk, hd, threads, rows in (
        ("bfloat16_t", 32, 16, 128, 512, 8),
        ("bfloat16_t", 32, 16, 128, 512, 16),
        ("half", 48, 16, 128, 512, 8),
        ("half", 48, 16, 128, 256, 16),
    ):
        qk = hk * hd
        c = 2 * qk + hv * hd
        hdr = (
            "#include <metal_stdlib>\n"
            '#include "mlx/backend/metal/kernels/utils.h"\n'
            "using namespace metal;\n"
            + ops
            + gdn_rows_fused._DECAY
            + f"using T = {t_name};\n"
            + "using StT = float;\n"
            + f"constant constexpr int S = {rows};\n"
            + "constant constexpr float NORM_EPS = 1.0e-6f;\n"
            + f"constant constexpr int THREADS = {threads};\n"
            + f"constant constexpr int C = {c};\n"
            + f"constant constexpr int QK = {qk};\n"
            + f"constant constexpr int HD = {hd};\n"
            + f"constant constexpr int HV = {hv};\n"
            + f"constant constexpr int HV_PER_HK = {hv // hk};\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr, sig, gdn_rows_fused._SOURCE),
            std="metal3.1",
            label=f"gdn_rows_{t_name}_hv{hv}_t{threads}_s{rows}",
            include_dirs=(mlx_include,),
        )


def test_offline_metal_compile_qsa_nax_split_verify() -> None:
    # Pass 2 merge kernels compile cleanly under strict Metal 3.1 at M=8 (NSPLIT=16) and M=16 (NSPLIT=8).
    sig_mp = (
        "const device float* pacc [[buffer(0)]],\n"
        "const device float* pml [[buffer(1)]],\n"
        "device OUT_T* out [[buffer(2)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    sig_mg_reg = (
        "const device float* pacc [[buffer(0)]],\n"
        "const device float* pml [[buffer(1)]],\n"
        "const device T* gate [[buffer(2)]],\n"
        "device T* out [[buffer(3)]],\n"
        "const constant int64_t* gate_strides [[buffer(4)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    sig_mg_lut = (
        "const device float* pacc [[buffer(0)]],\n"
        "const device float* pml [[buffer(1)]],\n"
        "const device T* gate [[buffer(2)]],\n"
        "const device T* gate_table [[buffer(3)]],\n"
        "device T* out [[buffer(4)]],\n"
        "const constant int64_t* gate_strides [[buffer(5)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for t_name, hq, rows, nsplit in (
        ("bfloat", 16, 8, 16),
        ("bfloat", 16, 16, 8),
        ("half", 24, 16, 8),
    ):
        hdr_mp = (
            qsa_nax_split_verify._MERGE_HEADER
            + f"using OUT_T = {t_name};\n"
            + f"constant constexpr int NSPLIT = {nsplit};\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr_mp, sig_mp, qsa_nax_split_verify._MERGE_PLAIN_SOURCE),
            std="metal3.1",
            label=f"qsv_merge_plain_{t_name}_m{rows}_ns{nsplit}",
        )
        for has_table, sig in ((0, sig_mg_reg), (1, sig_mg_lut)):
            hdr_mg = (
                qsa_nax_split_verify._MERGE_HEADER
                + f"using T = {t_name};\n"
                + f"constant constexpr int NSPLIT = {nsplit};\n"
                + f"constant constexpr int HQ = {hq};\n"
                + f"constant constexpr int ROWS = {rows};\n"
                + f"#define QSV_HAS_TABLE {has_table}\n"
            )
            _compile_metal_offline(
                _wrap_metal_kernel(hdr_mg, sig, qsa_nax_split_verify._MERGE_GATED_SOURCE),
                std="metal3.1",
                label=f"qsv_merge_gated_{t_name}_m{rows}_ns{nsplit}_lut{has_table}",
            )

    # Pass 1 uses Metal 4.0 MPP matmul2d (Apple10 / M5+ NAX only).
    sig_p1 = (
        "const device T* q [[buffer(0)]],\n"
        "const device T* k [[buffer(1)]],\n"
        "const device T* v [[buffer(2)]],\n"
        "const device int* idx_buf [[buffer(3)]],\n"
        "const device bool* idx_valid [[buffer(4)]],\n"
        "const device int* params [[buffer(5)]],\n"
        "device float* pacc [[buffer(6)]],\n"
        "device float* pml [[buffer(7)]],\n"
        "const constant int* q_shape [[buffer(8)]],\n"
        "const constant int64_t* q_strides [[buffer(9)]],\n"
        "const constant int* k_shape [[buffer(10)]],\n"
        "const constant int64_t* k_strides [[buffer(11)]],\n"
        "const constant int64_t* v_strides [[buffer(12)]],\n"
        "const constant int* idx_buf_shape [[buffer(13)]],\n"
        "const constant int64_t* idx_buf_strides [[buffer(14)]],\n"
        "const constant int64_t* idx_valid_strides [[buffer(15)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    for t_name, gqa, mode, nsplit in (
        ("bfloat", 8, 0, 8),
        ("bfloat", 8, 1, 8),
        ("bfloat", 8, 2, 8),
        ("half", 12, 0, 8),
        ("half", 12, 1, 16),
        ("half", 12, 2, 8),
    ):
        hdr_p1 = (
            qsa_nax_split_verify._PASS1_HEADER
            + f"using T = {t_name};\n"
            + f"constant constexpr int GQA = {gqa};\n"
            + f"constant constexpr int MODE = {mode};\n"
            + f"constant constexpr int NSPLIT = {nsplit};\n"
            + "constant constexpr uint SCALE_LOG2_BITS = 0x3db8aa3bu;\n"
        )
        _compile_metal_offline(
            _wrap_metal_kernel(hdr_p1, sig_p1, qsa_nax_split_verify._PASS1_SOURCE),
            std="metal4.0",
            label=f"qsv_p1_{t_name}_gqa{gqa}_mode{mode}_ns{nsplit}",
        )


def test_hygiene_no_em_dashes_or_metal_capture_lambdas() -> None:
    lambda_re = re.compile(r"\[\s*&")
    for rel in (*OWNED_KERNEL_FILES, "tests/test_uncap_m16_verify_kernels.py"):
        text = module_source(REPO_ROOT / rel)
        assert "\u2014" not in text, f"Found U+2014 em dash in {rel}"
    for label, src in (
        ("hc_q4_l1", hc_verify_read_q4._FUSED_L1_Q4_SOURCE),
        ("hc_q4_l2", hc_verify_read_q4._FUSED_L2_Q4_SOURCE),
        ("hc_q8_l1", hc_verify_read_q8._FUSED_L1_SOURCE),
        ("hc_q8_l2", hc_verify_read_q8._FUSED_L2_SOURCE),
        ("hc_q8_down", hc_verify_read_q8._DOWN_SOURCE),
        ("hc_q8_up", hc_verify_read_q8._UP_SOURCE),
        ("gdn_rows", gdn_rows_fused._SOURCE),
        ("qsv_p1", qsa_nax_split_verify._PASS1_SOURCE),
        ("qsv_mp", qsa_nax_split_verify._MERGE_PLAIN_SOURCE),
        ("qsv_mg", qsa_nax_split_verify._MERGE_GATED_SOURCE),
    ):
        assert lambda_re.search(src) is None, f"Found [&] lambda in Metal source {label}"


# ---------------------------------------------------------------------------
# 3. GPU parity CLI mode (executed ONLY via --gpu-parity under gpu-model.lock)
# ---------------------------------------------------------------------------


def _err_stats(got: mx.array, ref: mx.array) -> tuple[float, float, float]:
    a = np.asarray(got.astype(mx.float32), dtype=np.float64).reshape(-1)
    b = np.asarray(ref.astype(mx.float32), dtype=np.float64).reshape(-1)
    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff * diff)))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 0.0 else 1.0
    return max_abs, rms, cos


def _hc_fp32_dequant_ref(
    pack: tuple,
    norm_w: mx.array,
    hyper: mx.array,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    bits: int,
    group_size: int,
    eps: float = 1e-6,
    pending: tuple[mx.array, mx.array] | None = None,
    has_inject: bool = True,
):
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    w1 = mx.dequantize(w1_q, w1_s, w1_b, group_size=group_size, bits=bits).astype(mx.float32)
    w2 = mx.dequantize(w2_q, w2_s, w2_b, group_size=group_size, bits=bits).astype(mx.float32)
    x = hyper
    if pending is not None:
        bo, pj = pending
        x = x + (bo[..., None, :] * pj[..., :, None]).reshape(*x.shape)
    rows = x.size // (hc * hidden)
    x2 = x.reshape(rows, hc, hidden).astype(mx.float32)
    inv = mx.rsqrt(mx.mean(x2 * x2, axis=-1, keepdims=True) + eps)
    normed = (x2 * inv).reshape(rows, hc * hidden) * norm_w.astype(mx.float32)
    z1 = (normed @ w1.T) / float(hc)
    small = z1[:, :lowrank] * mx.sigmoid(z1[:, :lowrank])
    gates = mx.sigmoid(small @ w2.T).reshape(rows, hc, hidden)
    mixed = mx.mean(gates * normed.reshape(rows, hc, hidden), axis=1).reshape(*hyper.shape[:-1], hidden)
    if not has_inject:
        return mixed
    inject = (2.0 * mx.sigmoid(z1[:, lowrank : lowrank + hc])).reshape(*hyper.shape[:-1], hc)
    return mixed, x, inject


def _run_gpu_parity(widths: tuple[int, ...] = (8, 12, 16)) -> int:
    import mlx.nn as nn
    from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY
    from mtplx.models.qwen4_exp import GatedResidual, SigmoidRMSNormGated

    if not mx.metal.is_available():
        print("FAIL: Metal GPU unavailable")
        return 1
    mx.set_default_device(mx.gpu)

    # 1. hc_verify_read_q4 parity (M=8, 12, 16; gs=32, 64; bf16 & fp16)
    for dt in (mx.bfloat16, mx.float16):
        for gs in (32, 64):
            args = SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6)
            hcd = 4 * 2048
            mod = GatedResidual(args, use_combine=True)
            ks = mx.random.split(mx.random.key(100 + gs + (0 if dt == mx.bfloat16 else 1)), 4)
            mod.hc_norm.weight = (1.0 + 0.05 * mx.random.normal((hcd,), key=ks[0])).astype(dt)
            mod.input_mix_weight_down.weight = (0.02 * mx.random.normal((256, hcd), key=ks[1])).astype(dt)
            mod.input_mix_weight_up.weight = (0.02 * mx.random.normal((hcd, 256), key=ks[2])).astype(dt)
            mod.block_inject_weight.weight = (0.02 * mx.random.normal((4, hcd), key=ks[3])).astype(dt)
            mx.eval(mod.parameters())
            pack = hc_verify_read_q4.prepare_q4_verify_pack(mod, group_size=gs)
            for rows in widths:
                ik = mx.random.split(mx.random.key(200 + rows + gs), 3)
                x = (1.5 * mx.random.normal((1, rows, hcd), key=ik[0])).astype(dt)
                bo = (1.0 * mx.random.normal((1, rows, 2048), key=ik[1])).astype(dt)
                pj = mx.random.uniform(0.0, 2.0, (1, rows, 4), key=ik[2]).astype(dt)
                for pending in (False, True):
                    rm, rs, ri = _hc_fp32_dequant_ref(
                        pack, mod.hc_norm.weight, x, hc=4, hidden=2048, lowrank=256,
                        bits=4, group_size=gs, pending=(bo, pj) if pending else None,
                    )
                    gm, gs_out, gi = hc_verify_read_q4.hc_verify_read_q4(
                        x, mod.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256,
                        pending_block_out=bo if pending else None,
                        pending_inject=pj if pending else None,
                    )
                    mx.eval(rm, rs, ri, gm, gs_out, gi)
                    if pending:
                        np.testing.assert_array_equal(
                            np.asarray(mx.view(gs_out, mx.uint16)),
                            np.asarray(mx.view(rs, mx.uint16)),
                        )
                    _, m_rms, m_cos = _err_stats(gm, rm)
                    _, i_rms, i_cos = _err_stats(gi, ri)
                    assert m_rms < 5e-3 and m_cos > 0.99998, (dt, gs, rows, pending, m_rms, m_cos)
                    assert i_rms < 8e-3 and i_cos > 0.9999, (dt, gs, rows, pending, i_rms, i_cos)
            mx.clear_cache()
    print(f"PASS hc_verify_read_q4 parity for M={widths}")

    # 2. hc_verify_read_q8 parity (2-launch vs 3-launch vs FP32 dequant oracle)
    for dt in (mx.bfloat16, mx.float16):
        args = SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6)
        hcd = 4 * 2048
        mod = GatedResidual(args, use_combine=True)
        ks = mx.random.split(mx.random.key(300 + (0 if dt == mx.bfloat16 else 1)), 4)
        mod.hc_norm.weight = (1.0 + 0.05 * mx.random.normal((hcd,), key=ks[0])).astype(dt)
        mod.input_mix_weight_down.weight = (0.02 * mx.random.normal((256, hcd), key=ks[1])).astype(dt)
        mod.input_mix_weight_up.weight = (0.02 * mx.random.normal((hcd, 256), key=ks[2])).astype(dt)
        mod.block_inject_weight.weight = (0.02 * mx.random.normal((4, hcd), key=ks[3])).astype(dt)
        mx.eval(mod.parameters())
        pack = hc_verify_read_q8.prepare_q8_verify_pack(mod)
        for rows in widths:
            ik = mx.random.split(mx.random.key(400 + rows), 3)
            x = (1.5 * mx.random.normal((1, rows, hcd), key=ik[0])).astype(dt)
            bo = (1.0 * mx.random.normal((1, rows, 2048), key=ik[1])).astype(dt)
            pj = mx.random.uniform(0.0, 2.0, (1, rows, 4), key=ik[2]).astype(dt)
            for pending in (False, True):
                rm, rs, ri = _hc_fp32_dequant_ref(
                    pack, mod.hc_norm.weight, x, hc=4, hidden=2048, lowrank=256,
                    bits=8, group_size=64, pending=(bo, pj) if pending else None,
                )
                g2m, g2s, g2i = hc_verify_read_q8.hc_verify_read_q8(
                    x, mod.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256,
                    pending_block_out=bo if pending else None,
                    pending_inject=pj if pending else None,
                    use_2launch=True,
                )
                g3m, g3s, g3i = hc_verify_read_q8.hc_verify_read_q8(
                    x, mod.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256,
                    pending_block_out=bo if pending else None,
                    pending_inject=pj if pending else None,
                    use_2launch=False,
                )
                mx.eval(rm, rs, ri, g2m, g2s, g2i, g3m, g3s, g3i)
                if pending:
                    np.testing.assert_array_equal(
                        np.asarray(mx.view(g2s, mx.uint16)),
                        np.asarray(mx.view(rs, mx.uint16)),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(mx.view(g3s, mx.uint16)),
                        np.asarray(mx.view(rs, mx.uint16)),
                    )
                for tag, gm, gi in (("2L", g2m, g2i), ("3L", g3m, g3i)):
                    _, m_rms, m_cos = _err_stats(gm, rm)
                    _, i_rms, i_cos = _err_stats(gi, ri)
                    assert m_rms < 5e-3 and m_cos > 0.99999, (tag, dt, rows, pending, m_rms, m_cos)
                    assert i_rms < 5e-3 and i_cos > 0.99999, (tag, dt, rows, pending, i_rms, i_cos)
        mx.clear_cache()
    print(f"PASS hc_verify_read_q8 2L & 3L parity for M={widths}")

    # 3. hc_verify_read pre-quantized Q8 install + extend at M=8, 12, 16
    args = SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6)
    reader = GatedResidual(args, use_combine=True)
    mixer = GatedResidual(args, use_combine=False)
    for m in (reader, mixer):
        m.set_dtype(mx.bfloat16)
        m.input_mix_weight_down = nn.QuantizedLinear.from_linear(m.input_mix_weight_down, group_size=64, bits=8)
        m.input_mix_weight_up = nn.QuantizedLinear.from_linear(m.input_mix_weight_up, group_size=64, bits=8)
        if "block_inject_weight" in m:
            m.block_inject_weight = nn.QuantizedLinear.from_linear(m.block_inject_weight, group_size=64, bits=8)
    mx.eval(reader.parameters(), mixer.parameters())
    fake_model = SimpleNamespace(
        layers=[SimpleNamespace(attn_hyper_connection=reader)],
        hyper_connection_mixer=mixer,
    )
    hc_verify_read.reset_for_tests()
    rep = hc_verify_read.install(fake_model, rows=(4,))
    assert rep["installed"] and rep["prequant_q8"], rep
    for ctx in (COMPILED, EAGER_VERIFY):
        ext = hc_verify_read.extend(fake_model, widths, ctx)
        assert ext["added"] == list(widths), (ctx, ext)
        for rows in widths:
            assert hc_verify_read.serves(reader, mx.bfloat16, rows, ctx)
    hc_verify_read.reset_for_tests()
    mx.clear_cache()
    print(f"PASS hc_verify_read prequant Q8 install/extend for M={widths}")

    # 4. gdn_rows_fused Class A bit-identical parity for M=8, 12, 16
    for hv, hk, hd in ((32, 16, 128), (48, 16, 128)):
        for dt in (mx.bfloat16, mx.float16):
            gdn_rows_fused._build_tables(dt)
            norm = SigmoidRMSNormGated(hd)
            norm.weight = (1.0 + 0.2 * mx.random.normal((hd,), key=mx.random.key(11))).astype(dt)
            mx.eval(norm.weight)
            for ctx in (COMPILED, EAGER_VERIFY):
                for rows in widths:
                    wide, cs, cw, a_log, dt_b, delta = gdn_rows_fused._random_case(
                        rows, dt, 7919 * rows + hv, 0, hv=hv, hk=hk, hd=hd
                    )
                    want = gdn_rows_fused._in_context(
                        ctx,
                        lambda w, c, d: gdn_rows_fused.stock_rows(
                            *gdn_rows_fused._split(w, hv=hv, hk=hk, hd=hd), c, cw, a_log, dt_b, d, norm
                        ),
                        wide, cs, delta,
                    )
                    got = gdn_rows_fused._in_context(
                        ctx,
                        lambda w, c, d: gdn_rows_fused.rows_step(
                            *gdn_rows_fused._split(w, hv=hv, hk=hk, hd=hd),
                            c, cw, a_log, dt_b, d, norm.weight, eps=float(norm.eps), context=ctx,
                        ),
                        wide, cs, delta,
                    )
                    diff = gdn_rows_fused._first_difference(want, got)
                    assert diff is None, f"gdn_rows_fused mismatch on {diff}: hv={hv} dt={dt} ctx={ctx} S={rows}"
            mx.clear_cache()
    print(f"PASS gdn_rows_fused bit-exact parity for M={widths}")

    # 5. qsa_nax_split_verify parity (M=8, 12, 16; NAX GPU required)
    if nax_detect.nax_available():
        scale = 256.0 ** -0.5
        for hq in (16, 24):
            hkv = 2
            rep_gqa = hq // hkv
            for dt in (mx.bfloat16, mx.float16):
                for rows in widths:
                    cap = 1024
                    ks = mx.random.split(mx.random.key(900 + hq + rows), 4)
                    q = (mx.random.normal((1, hq, rows, 256), key=ks[0]) * 0.5).astype(dt)
                    k = (mx.random.normal((1, hkv, cap, 256), key=ks[1]) * 0.5).astype(dt)
                    v = (mx.random.normal((1, hkv, cap, 256), key=ks[2]) * 0.5).astype(dt)
                    gate = (mx.random.normal((1, rows, hq, 256), key=ks[3]) * 0.5).astype(dt)
                    kv_len = 777
                    mx.eval(q, k, v, gate)

                    # Dense causal reference in FP32
                    kf = mx.repeat(k[:, :, :kv_len, :].astype(mx.float32), rep_gqa, axis=1)
                    vf = mx.repeat(v[:, :, :kv_len, :].astype(mx.float32), rep_gqa, axis=1)
                    qf = q.astype(mx.float32)
                    scores = (qf @ mx.swapaxes(kf, -1, -2)) * scale
                    qpos = (kv_len - rows) + mx.arange(rows)[:, None]
                    tpos = mx.arange(kv_len)[None, :]
                    scores = mx.where(tpos <= qpos, scores, -1e30)
                    probs = mx.softmax(scores, axis=-1)
                    ref_o = (probs @ vf).astype(dt)
                    ref_gated = (
                        mx.swapaxes(ref_o, 1, 2).astype(mx.float32)
                        * mx.sigmoid(gate.astype(mx.float32))
                    ).astype(dt).reshape(1, rows, hq * 256)

                    got_d = qsa_nax_split_verify.qsa_nax_split_verify_dense(
                        q, k, v, gate, scale=scale, kv_len=kv_len
                    )
                    tidx = mx.broadcast_to(mx.arange(128, dtype=mx.int32)[None, :], (rows, 128))
                    tok = mx.ones((rows, 128), dtype=mx.bool_)
                    got_t = qsa_nax_split_verify.qsa_nax_split_verify_tokens(
                        q, k, v, tidx, tok, scale=scale
                    )
                    ref_t = (
                        mx.softmax((qf @ mx.swapaxes(kf[:, :, :128, :], -1, -2)) * scale, axis=-1)
                        @ vf[:, :, :128, :]
                    ).astype(dt)
                    bids = mx.broadcast_to(mx.arange(32, dtype=mx.int32)[None, :], (rows, 32))
                    bval = mx.ones((rows, 32), dtype=mx.bool_)
                    got_b = qsa_nax_split_verify.qsa_nax_split_verify_blocks(
                        q, k, v, bids, bval, pos_start=128, total_tokens=128 + rows, scale=scale
                    )
                    mx.eval(ref_gated, got_d, ref_t, got_t, got_b)
                    _, d_rms, d_cos = _err_stats(got_d, ref_gated)
                    _, t_rms, t_cos = _err_stats(got_t, ref_t)
                    assert d_rms < 5e-3 and d_cos > 0.9999, (hq, dt, rows, d_rms, d_cos)
                    assert t_rms < 5e-3 and t_cos > 0.9999, (hq, dt, rows, t_rms, t_cos)
                    assert bool(mx.all(mx.isfinite(got_b)).item())
                mx.clear_cache()
        print(f"PASS qsa_nax_split_verify dense/tokens/blocks parity for M={widths}")
    else:
        print("SKIP qsa_nax_split_verify GPU parity (non-NAX GPU)")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify M=8/12/16 kernel GPU parity")
    parser.add_argument("--gpu-parity", action="store_true", help="Run live GPU parity checks")
    ns = parser.parse_args()
    if ns.gpu_parity:
        raise SystemExit(_run_gpu_parity())
    raise SystemExit(pytest.main(["-rs", "-m", "not gpu", __file__]))
