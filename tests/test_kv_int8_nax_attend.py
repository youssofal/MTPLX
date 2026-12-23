# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests, offline Metal 3.1/4.0 compile gates, and GPU CLI for
``mtplx.kernels.kv_int8_nax_attend``.

Under ``pytest -m "not gpu"``, strictly zero GPU / Metal execution occurs
(``mx.set_default_device(mx.cpu)`` is set immediately after importing
``mlx.core``). Offline compilation runs ``xcrun -sdk macosx metal`` via stdin
to ``/dev/null`` (zero temp files) on both ``-std=metal3.1`` and
``-std=metal4.0`` with ``-Wall -Werror``.

CLI modes (run manually by Lead under ``~/.mtplx/locks/gpu-model.lock``):
  - ``python tests/test_kv_int8_nax_attend.py --gpu-parity``
  - ``python tests/test_kv_int8_nax_attend.py --gpu-bench [--json-out PATH]``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx

from tests.metal_source import module_source

_CLI_GPU_MODE = __name__ == "__main__" and any(
    flag in sys.argv[1:] for flag in ("--gpu-parity", "--gpu-bench")
)
if __name__ == "__main__" and not _CLI_GPU_MODE:
    mx.set_default_device(mx.cpu)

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

from mtplx.kernels import kv_int8_nax_attend as kva
from mtplx.kernels import qsa_kv_int8_cache as kvc

_REPO_ROOT = Path(__file__).resolve().parents[1]
_KERNEL_PATH = _REPO_ROOT / "mtplx" / "kernels" / "kv_int8_nax_attend.py"
_CACHE_PATH = _REPO_ROOT / "mtplx" / "kernels" / "qsa_kv_int8_cache.py"
_TEST_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Offline Metal compilation helper (exact mx.fast.metal_kernel ABI, zero disk)
# ---------------------------------------------------------------------------


def _wrap_offline_metal(spec: kva.OfflineKernelSpec) -> str:
    """Wrap an ``OfflineKernelSpec`` with MLX's exact kernel parameter ABI."""
    params: list[str] = []
    buf_idx = 0
    for name, ctype in spec.input_params:
        params.append(f"    const device {ctype}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1
    for name, ctype in spec.output_params:
        params.append(f"    device {ctype}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1

    # Add only the MLX implicit builtins actually referenced by spec.source
    # so -Wall -Werror passes with zero unused-parameter warnings.
    builtins = (
        ("threadgroup_position_in_grid", "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"),
        ("thread_position_in_threadgroup", "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]"),
        ("simdgroup_index_in_threadgroup", "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]"),
        ("thread_index_in_simdgroup", "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]"),
    )
    for token, decl in builtins:
        if token in spec.source:
            params.append(f"    {decl}")

    sig = ",\n".join(params)
    return (
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup>\n"
        "using namespace metal;\n"
        f"{spec.header}\n"
        f"kernel void {spec.name}(\n"
        f"{sig}\n"
        ") {\n"
        f"{spec.source}\n"
        "}\n"
    )


def _compile_metal_stdin(source: str, std: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
            "-Wall",
            "-Werror",
            "-Wno-unused-const-variable",
            "-c",
            "-x",
            "metal",
            "-",
            "-o",
            "/dev/null",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()


def _extract_kv_loop_body(source: str) -> str:
    marker = "for (uint32_t ti = 0u; ti < num_tiles; ++ti) {"
    start = source.find(marker)
    assert start >= 0, "KV tile loop header not found"
    brace_start = source.find("{", start)
    depth = 0
    for idx in range(brace_start, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[brace_start + 1 : idx]
    raise AssertionError("Unmatched brace in KV tile loop")


# ---------------------------------------------------------------------------
# 1. Pure CPU Contract, Geometry, SRAM, and Split-KV Saturation Tests
# ---------------------------------------------------------------------------


def test_select_bm_and_row_tiles() -> None:
    for fm in (1, 8, 16, 24, 32):
        assert kva.select_bm(fm) == 32
    for fm in (33, 40, 64, 96, 128, 256, 512, 1024):
        assert kva.select_bm(fm) == 64

    # Qwen4-35B-A3B verify shapes (Hq=16, Hkv=2, GQA=8, D=256):
    # M=4 -> 1 tile (BM=32), M=8 -> 1 tile (BM=64), M=12/16 -> 2 tiles (BM=64).
    g4 = kva.dispatch_geometry(hq=16, hkv=2, q_len=4, head_dim=256, kv_len=4096)
    g8 = kva.dispatch_geometry(hq=16, hkv=2, q_len=8, head_dim=256, kv_len=4096)
    g12 = kva.dispatch_geometry(hq=16, hkv=2, q_len=12, head_dim=256, kv_len=4096)
    g16 = kva.dispatch_geometry(hq=16, hkv=2, q_len=16, head_dim=256, kv_len=4096)
    assert (g4["bm"], g4["row_tiles"]) == (32, 1)
    assert (g8["bm"], g8["row_tiles"]) == (64, 1)
    assert (g12["bm"], g12["row_tiles"], g12["padded_m"]) == (64, 2, 128)
    assert (g16["bm"], g16["row_tiles"], g16["padded_m"]) == (64, 2, 128)

    with pytest.raises(ValueError):
        kva.select_bm(0)


def test_tg_sram_and_thread_ceilings() -> None:
    expected = {
        (32, 128): 13_216,
        (32, 256): 21_408,
        (64, 128): 17_856,
        (64, 256): 26_048,
    }
    for (bm, d), exp_bytes in expected.items():
        actual = kva.attend_tg_bytes(bm, d)
        assert actual == exp_bytes
        assert actual % 16 == 0
        assert actual <= kva.MAX_TG_BYTES  # <= 28 KiB
        assert actual < 32 * 1024

    assert kva.quant_kv_tg_bytes() == 32
    assert kva.quant_q_tg_bytes() == 32
    assert kva.combine_tg_bytes() == 288
    assert kva.ATTEND_THREADS == 256
    assert kva.QUANT_THREADS == 128
    assert kva.ATTEND_THREADS <= 256 < kva.M1_MAX_THREADS
    assert kva.QUANT_THREADS <= 256 < kva.M1_MAX_THREADS
    for d in kva.SUPPORTED_HEAD_DIMS:
        assert d <= 256 < kva.M1_MAX_THREADS


def test_choose_num_splits_saturation_and_alignment() -> None:
    # Short contexts bypass split-KV (zero combine launch).
    for kv_len in (0, 1, 32, 64, 128):
        assert kva.choose_num_splits(kv_len, hkv=2, row_tiles=1) == 1
        assert kva.choose_num_splits(kv_len, hkv=2, row_tiles=2) == 1

    # Long contexts on Hkv=2 (40-core M5 Max): saturate in [80, 160] active TGs.
    for kv_len in (4096, 12288, 16384, 32768, 65536):
        for q_len in (1, 4, 8, 12, 16, 32, 64):
            geom = kva.dispatch_geometry(
                hq=16, hkv=2, q_len=q_len, head_dim=256, kv_len=kv_len
            )
            ns = geom["num_splits"]
            total_tgs = geom["attend_total_tgs"]
            assert 1 <= ns <= kva.MAX_SPLITS
            assert geom["chunk_tokens"] % kva.BK_TOK == 0
            assert 80 <= total_tgs <= 160, (kv_len, q_len, ns, total_tgs)
            # Zero empty trailing splits.
            assert (ns - 1) * geom["chunk_tokens"] < kv_len
            assert ns * geom["chunk_tokens"] >= kv_len

    # Non-power-of-two KV length produces zero dead splits and 32-aligned chunks.
    for kv_len in (500, 1500, 5000, 10_003):
        ns = kva.choose_num_splits(kv_len, hkv=2, row_tiles=1)
        geom = kva.dispatch_geometry(hq=16, hkv=2, q_len=4, head_dim=256, kv_len=kv_len)
        assert geom["num_splits"] == ns
        assert geom["chunk_tokens"] % 32 == 0
        assert (ns - 1) * geom["chunk_tokens"] < kv_len

    # Direct single-split dispatch skips combine launch.
    g_short = kva.dispatch_geometry(hq=16, hkv=2, q_len=4, head_dim=256, kv_len=64)
    assert g_short["num_splits"] == 1
    assert g_short["uses_combine"] is False
    assert g_short["dispatches"] == 2

    # When base_tgs already meets target, num_splits collapses to 1.
    assert kva.choose_num_splits(16384, hkv=16, row_tiles=8) == 1

    # Sparse geometry uses num_blocks * block_size.
    g_sp = kva.dispatch_geometry(
        hq=16, hkv=2, q_len=8, head_dim=256, kv_len=65536, num_blocks=512, block_size=4
    )
    assert g_sp["eff_tokens"] == 2048
    assert g_sp["chunk_tokens"] % 32 == 0
    assert g_sp["num_splits"] == 32


def test_shape_and_contract_validation_cpu() -> None:
    assert mx.default_device() == mx.cpu
    q = mx.zeros((1, 16, 4, 256), dtype=mx.bfloat16)
    k_i8 = mx.zeros((2, 64, 256), dtype=mx.int8)
    v_i8 = mx.zeros((2, 64, 256), dtype=mx.int8)
    k_sc = mx.ones((2, 64), dtype=mx.float32)
    v_sc = mx.ones((2, 64), dtype=mx.float32)

    # Bad batch size
    with pytest.raises(ValueError, match="batch size"):
        kva.kv_int8_nax_attend(mx.zeros((2, 16, 4, 256), dtype=mx.bfloat16), k_i8, k_sc, v_i8, v_sc)
    # Unsupported head_dim
    with pytest.raises(ValueError, match="head_dim"):
        kva.kv_int8_nax_attend(
            mx.zeros((1, 16, 4, 96), dtype=mx.bfloat16),
            mx.zeros((2, 64, 96), dtype=mx.int8),
            k_sc,
            mx.zeros((2, 64, 96), dtype=mx.int8),
            v_sc,
        )
    # Unsupported q.dtype
    with pytest.raises(ValueError, match="q.dtype"):
        kva.kv_int8_nax_attend(mx.zeros((1, 16, 4, 256), dtype=mx.float32), k_i8, k_sc, v_i8, v_sc)
    # Bad KV dtype
    with pytest.raises(ValueError, match="int8"):
        kva.kv_int8_nax_attend(q, k_i8.astype(mx.uint8), k_sc, v_i8, v_sc)
    with pytest.raises(ValueError, match="float32"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc.astype(mx.float16), v_i8, v_sc)
    # GQA > 16
    with pytest.raises(ValueError, match="gqa"):
        kva.kv_int8_nax_attend(
            mx.zeros((1, 32, 4, 256), dtype=mx.bfloat16),
            mx.zeros((1, 64, 256), dtype=mx.int8),
            mx.ones((1, 64), dtype=mx.float32),
            mx.zeros((1, 64, 256), dtype=mx.int8),
            mx.ones((1, 64), dtype=mx.float32),
        )
    # q_len > 64
    with pytest.raises(ValueError, match="q_len"):
        kva.kv_int8_nax_attend(mx.zeros((1, 16, 65, 256), dtype=mx.bfloat16), k_i8, k_sc, v_i8, v_sc)
    # kv_len > t_cap
    with pytest.raises(ValueError, match="kv_len"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, kv_len=65)
    # Bad num_splits
    with pytest.raises(ValueError, match="num_splits"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, num_splits=65)
    # Bad sparse block_size / dtype
    with pytest.raises(ValueError, match="block_size"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, block_ids=mx.zeros((4,), dtype=mx.int32), block_size=6)
    with pytest.raises(ValueError, match="int32"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, block_ids=mx.zeros((4,), dtype=mx.int64))
    # Bad tree mask length / dtype / q_len > 32
    with pytest.raises(ValueError, match="ancestors_u32"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, ancestors_u32=mx.ones((3,), dtype=mx.uint32))
    with pytest.raises(ValueError, match="uint32"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, ancestors_u32=mx.ones((4,), dtype=mx.int32))
    with pytest.raises(ValueError, match="q_len <="):
        kva.kv_int8_nax_attend(
            mx.zeros((1, 16, 33, 256), dtype=mx.bfloat16),
            k_i8,
            k_sc,
            v_i8,
            v_sc,
            ancestors_u32=mx.ones((33,), dtype=mx.uint32),
        )
    # Empty kv_len returns zeros (and preserves NaN query rows) without touching GPU.
    empty_out = kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, kv_len=0)
    assert empty_out.shape == (1, 16, 4, 256)
    assert empty_out.dtype == mx.bfloat16
    assert np.all(np.asarray(empty_out.astype(mx.float32)) == 0.0)

    empty_sp = kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, block_ids=mx.zeros((0,), dtype=mx.int32))
    assert empty_sp.shape == (1, 16, 4, 256)

    # On CPU default device, non-empty calls fail loudly (zero silent fallback).
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc)
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kva.quantize_kv_sym_int8(
            mx.zeros((1, 2, 8, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 8, 256), dtype=mx.bfloat16),
        )
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kva.quantize_q_sym_int8(q, hkv=2, pad_to_multiple=32)

    # Empty quantize_kv_sym_int8 returns empty typed arrays cleanly.
    ek, eks, ev, evs = kva.quantize_kv_sym_int8(
        mx.zeros((1, 2, 0, 128), dtype=mx.float16),
        mx.zeros((1, 2, 0, 128), dtype=mx.float16),
    )
    assert ek.shape == (2, 0, 128) and ek.dtype == mx.int8
    assert eks.shape == (2, 0) and eks.dtype == mx.float32
    assert ev.shape == (2, 0, 128) and evs.shape == (2, 0)

    # append_kv_sym_int8 bounds check
    with pytest.raises(ValueError, match="out of bounds"):
        kva.append_kv_sym_int8(
            mx.zeros((1, 2, 8, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 8, 256), dtype=mx.bfloat16),
            k_i8,
            k_sc,
            v_i8,
            v_sc,
            offset=60,
        )


def test_barriers_per_kv_tile_exact_count() -> None:
    specs = kva.kernel_specs_for_offline_compile(
        use_mpp=True, dtypes=(mx.bfloat16,), head_dims=(128, 256)
    )
    tok_specs = [s for s in specs if "tok_attend" in s.name]
    attend_specs = [s for s in specs if "attend" in s.name and "tok_attend" not in s.name]
    assert len(attend_specs) == 32  # 2 dims * 2 bm * 2 sparse * 2 tree * 2 split
    assert len(tok_specs) == 4  # 2 dims * 2 split
    for spec in (*attend_specs, *tok_specs):
        loop_body = _extract_kv_loop_body(spec.source)
        barriers = loop_body.count("threadgroup_barrier(")
        assert barriers == kva.BARRIERS_PER_KV_TILE == 3, (spec.name, barriers)


def test_dynamic_params_geometry_and_zero_host_sync() -> None:
    assert mx.default_device() == mx.cpu
    t_cap = 40960
    q_len = 8
    scale = 1.0 / math.sqrt(256.0)

    # Static vs dynamic parity across scalar () and (1,) int32/uint32 tensors.
    for kv_i, anc_i in ((64, None), (4096, 4088), (2, None), (100, -5), (0, 0)):
        p_static = kva.build_attend_params(
            hkv=2,
            gqa=8,
            q_len=q_len,
            fused_m=64,
            padded_m=64,
            kv_len=kv_i,
            t_cap=t_cap,
            num_splits=64,
            chunk_tokens=0,
            causal=True,
            anchor_pos=anc_i,
            scale=scale,
        )
        mx.eval(p_static)
        ref = np.asarray(p_static, dtype=np.uint32)
        assert ref.shape == (16,)
        assert int(ref[5]) == kv_i
        assert int(ref[8]) == 0
        expected_anc = (kv_i - q_len) if anc_i is None else anc_i
        assert int(np.int32(ref[10])) == expected_anc

        for kv_dt in (mx.int32, mx.uint32):
            for kv_shape in ((), (1,)):
                kv_t = mx.array(kv_i, dtype=kv_dt).reshape(kv_shape)
                anc_arg: int | mx.array | None
                if anc_i is None:
                    anc_arg = None
                elif anc_i < 0:
                    anc_arg = mx.array(anc_i, dtype=mx.int32).reshape(kv_shape)
                else:
                    anc_arg = mx.array(anc_i, dtype=kv_dt).reshape(kv_shape)
                p_dyn = kva.build_attend_params(
                    hkv=2,
                    gqa=8,
                    q_len=q_len,
                    fused_m=64,
                    padded_m=64,
                    kv_len=kv_t,
                    t_cap=t_cap,
                    num_splits=64,
                    chunk_tokens=0,
                    causal=True,
                    anchor_pos=anc_arg,
                    scale=scale,
                )
                mx.eval(p_dyn)
                assert p_dyn.dtype == mx.uint32 and p_dyn.shape == (16,)
                assert np.array_equal(np.asarray(p_dyn, dtype=np.uint32), ref)

    # Clamping of out-of-range dynamic kv_len (negative int32 -> 0, > t_cap -> t_cap).
    p_neg = kva.build_attend_params(
        hkv=2, gqa=8, q_len=4, fused_m=32, padded_m=32,
        kv_len=mx.array(-11, dtype=mx.int32), t_cap=128, num_splits=2,
        chunk_tokens=0, causal=True, anchor_pos=None, scale=scale,
    )
    p_hi_i32 = kva.build_attend_params(
        hkv=2, gqa=8, q_len=4, fused_m=32, padded_m=32,
        kv_len=mx.array(999, dtype=mx.int32), t_cap=128, num_splits=2,
        chunk_tokens=0, causal=True, anchor_pos=None, scale=scale,
    )
    p_hi_u32 = kva.build_attend_params(
        hkv=2, gqa=8, q_len=4, fused_m=32, padded_m=32,
        kv_len=mx.array([999], dtype=mx.uint32), t_cap=128, num_splits=2,
        chunk_tokens=0, causal=True, anchor_pos=None, scale=scale,
    )
    mx.eval(p_neg, p_hi_i32, p_hi_u32)
    assert int(p_neg[5]) == 0 and int(np.int32(np.uint32(int(p_neg[10])))) == -4
    assert int(p_hi_i32[5]) == 128 and int(np.int32(np.uint32(int(p_hi_i32[10])))) == 124
    assert int(p_hi_u32[5]) == 128 and int(np.int32(np.uint32(int(p_hi_u32[10])))) == 124

    # Single mx.compile trace across advancing dynamic offsets (zero recompiles).
    traces = 0

    @mx.compile
    def _pack(kv_t: mx.array, anc_t: mx.array) -> mx.array:
        nonlocal traces
        traces += 1
        return kva.build_attend_params(
            hkv=2, gqa=8, q_len=8, fused_m=64, padded_m=64,
            kv_len=kv_t, t_cap=t_cap, num_splits=64, chunk_tokens=0,
            causal=True, anchor_pos=anc_t, scale=scale,
        )

    for pos in (0, 32, 513, 4096, 39999):
        out_p = _pack(mx.array(pos + 8, dtype=mx.int32), mx.array(pos, dtype=mx.int32))
        mx.eval(out_p)
        assert int(out_p[5]) == pos + 8
        assert int(np.int32(np.uint32(int(out_p[10])))) == pos
    assert traces == 1, f"expected single compile trace, got {traces}"

    # Runtime chunk_tokens formula matches bucketed Metal split balancing.
    assert kva.runtime_chunk_tokens(0, 64) == 32
    assert kva.runtime_chunk_tokens(1, 64) == 32
    assert kva.runtime_chunk_tokens(128, 64) == 32
    assert kva.runtime_chunk_tokens(4096, 64) == 64  # 128 tiles / 64 splits = 2 tiles each
    assert kva.runtime_chunk_tokens(4097, 64) == 96  # 129 tiles -> 3 tiles/split
    for active in (0, 1, 31, 32, 33, 100, 513, 4096, 12288, 40960):
        for ns in (1, 2, 3, 8, 16, 32, 64):
            ct = kva.runtime_chunk_tokens(active, ns)
            assert ct >= 32 and ct % 32 == 0
            if active > 0:
                assert ns * ct >= active
                assert ns * (ct - 32) < active or ct == 32

    # _validate_attend_args picks static num_splits from t_cap and chunk_tokens_param=0 for dense dynamic.
    q = mx.zeros((1, 16, 8, 256), dtype=mx.bfloat16)
    k_i8 = mx.zeros((2, 4096, 256), dtype=mx.int8)
    v_i8 = mx.zeros((2, 4096, 256), dtype=mx.int8)
    k_sc = mx.ones((2, 4096), dtype=mx.float32)
    v_sc = mx.ones((2, 4096), dtype=mx.float32)
    g_dyn = kva._validate_attend_args(
        q, k_i8, k_sc, v_i8, v_sc,
        scale=None, kv_len=mx.array(128, dtype=mx.int32), causal=True,
        anchor_pos=None, ancestors_u32=None, block_ids=None, block_size=4, num_splits=None,
    )
    assert g_dyn["kv_is_dynamic"] is True
    assert g_dyn["use_runtime_chunk"] is True
    assert g_dyn["chunk_tokens_param"] == 0
    assert g_dyn["num_splits"] == kva.choose_num_splits(4096, 2, 1)

    g_anc = kva._validate_attend_args(
        q, k_i8, k_sc, v_i8, v_sc,
        scale=None, kv_len=None, causal=True,
        anchor_pos=mx.array(120, dtype=mx.int32), ancestors_u32=None,
        block_ids=None, block_size=4, num_splits=None,
    )
    assert g_anc["anchor_is_dynamic"] is True
    assert g_anc["use_runtime_chunk"] is True
    assert g_anc["chunk_tokens_param"] == 0

    g_sp_dyn = kva._validate_attend_args(
        q, k_i8, k_sc, v_i8, v_sc,
        scale=None, kv_len=mx.array(2048, dtype=mx.int32), causal=True,
        anchor_pos=None, ancestors_u32=None,
        block_ids=mx.zeros((128,), dtype=mx.int32), block_size=4, num_splits=None,
    )
    assert g_sp_dyn["use_runtime_chunk"] is False
    assert g_sp_dyn["chunk_tokens_param"] == g_sp_dyn["chunk_tokens"]
    assert g_sp_dyn["num_splits"] == kva.choose_num_splits(512, 2, 1)

    g_static = kva._validate_attend_args(
        q, k_i8, k_sc, v_i8, v_sc,
        scale=None, kv_len=128, causal=True,
        anchor_pos=None, ancestors_u32=None, block_ids=None, block_size=4, num_splits=None,
    )
    assert g_static["use_runtime_chunk"] is False
    assert g_static["chunk_tokens_param"] == g_static["chunk_tokens"]

    # Metal source guards runtime kv_len clamp and params[8] == 0 chunk computation.
    for spec in kva.kernel_specs_for_offline_compile(
        use_mpp=True, dtypes=(mx.bfloat16,), head_dims=(256,)
    ):
        if "attend" in spec.name:
            assert "min(params[5], t_cap)" in spec.source, spec.name
            assert "if (chunk_tokens == 0u)" in spec.source, spec.name

    # Invalid dynamic tensor shapes/dtypes and bool reject loudly.
    for bad in (
        mx.array(16, dtype=mx.int64),
        mx.array(16.0, dtype=mx.float32),
        mx.array(True, dtype=mx.bool_),
        mx.array([16, 32], dtype=mx.int32),
        mx.array([[16]], dtype=mx.int32),
    ):
        with pytest.raises(ValueError):
            kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, kv_len=bad)
        with pytest.raises(ValueError):
            kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, anchor_pos=bad)
    with pytest.raises(TypeError):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, kv_len=True)
    with pytest.raises(TypeError):
        kva.kv_int8_nax_attend(q, k_i8, k_sc, v_i8, v_sc, anchor_pos=False)

    # Empty capacity short-circuits without GPU; non-empty raises RuntimeError on CPU.
    empty_cap_out = kva.kv_int8_nax_attend(
        q,
        mx.zeros((2, 0, 256), dtype=mx.int8),
        mx.zeros((2, 0), dtype=mx.float32),
        mx.zeros((2, 0, 256), dtype=mx.int8),
        mx.zeros((2, 0), dtype=mx.float32),
        kv_len=mx.array(0, dtype=mx.int32),
    )
    mx.eval(empty_cap_out)
    assert empty_cap_out.shape == (1, 16, 8, 256)
    assert np.all(np.asarray(empty_cap_out.astype(mx.float32)) == 0.0)
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kva.kv_int8_nax_attend(
            q, k_i8, k_sc, v_i8, v_sc, kv_len=mx.array(0, dtype=mx.int32)
        )


def test_append_kv_tensor_offset_validation_cpu() -> None:
    assert mx.default_device() == mx.cpu
    k_i8 = mx.zeros((2, 64, 256), dtype=mx.int8)
    k_sc = mx.zeros((2, 64), dtype=mx.float32)
    v_i8 = mx.zeros((2, 64, 256), dtype=mx.int8)
    v_sc = mx.zeros((2, 64), dtype=mx.float32)
    k_new = mx.zeros((1, 2, 4, 256), dtype=mx.bfloat16)
    v_new = mx.zeros((1, 2, 4, 256), dtype=mx.bfloat16)

    for bad_off in (
        mx.array(0, dtype=mx.int64),
        mx.array(0.0, dtype=mx.float32),
        mx.array([0, 1], dtype=mx.int32),
        mx.array([[0]], dtype=mx.int32),
    ):
        with pytest.raises(ValueError, match="offset"):
            kva.append_kv_sym_int8(k_new, v_new, k_i8, k_sc, v_i8, v_sc, offset=bad_off)
    with pytest.raises(TypeError, match="bool"):
        kva.append_kv_sym_int8(k_new, v_new, k_i8, k_sc, v_i8, v_sc, offset=True)
    with pytest.raises(ValueError, match="exceeds cache capacity"):
        kva.append_kv_sym_int8(
            mx.zeros((1, 2, 65, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 65, 256), dtype=mx.bfloat16),
            k_i8, k_sc, v_i8, v_sc,
            offset=mx.array(0, dtype=mx.int32),
        )

    # Zero-length append with tensor offset succeeds inside mx.compile (zero sync).
    k_empty = mx.zeros((1, 2, 0, 256), dtype=mx.bfloat16)
    v_empty = mx.zeros((1, 2, 0, 256), dtype=mx.bfloat16)
    for dt in (mx.int32, mx.uint32):
        for sh in ((), (1,)):
            out = kva.append_kv_sym_int8(
                k_empty, v_empty, k_i8, k_sc, v_i8, v_sc,
                offset=mx.array(12, dtype=dt).reshape(sh),
            )
            assert out[0] is k_i8 and out[1] is k_sc

    # Non-empty append with tensor offset reaches GPU guard without .item().
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kva.append_kv_sym_int8(
            k_new, v_new, k_i8, k_sc, v_i8, v_sc, offset=mx.array(8, dtype=mx.int32)
        )


def test_tok_attend_geometry_contract_and_reference_cpu() -> None:
    assert mx.default_device() == mx.cpu
    assert kva.tok_attend_tg_bytes(128) == 10_896
    assert kva.tok_attend_tg_bytes(256) == 19_088
    assert kva.TOK_ATTEND_THREADS == 128 < kva.M1_MAX_THREADS
    for d in kva.SUPPORTED_HEAD_DIMS:
        tgb = kva.tok_attend_tg_bytes(d)
        assert tgb % 16 == 0 and tgb <= kva.MAX_TG_BYTES

    # Qwen4-35B-A3B sparse-2K rows-gather verify geometry (K_sel = 512 * 4 + 4 = 2052).
    for ql in (1, 4, 8, 12, 16):
        g = kva.tok_dispatch_geometry(hq=16, hkv=2, q_len=ql, head_dim=256, k_sel=2052)
        assert g["bm"] == 16
        assert g["padded_m"] == (ql - 1) * 8 + 16
        assert g["chunk_tokens"] % 32 == 0
        assert 1 <= g["num_splits"] <= kva.MAX_SPLITS
        assert g["attend_tgs"] == (ql, 2, g["num_splits"])
        if ql >= 4:
            assert 80 <= g["attend_total_tgs"] <= 160, (ql, g)

    g_short = kva.tok_dispatch_geometry(hq=16, hkv=2, q_len=4, head_dim=128, k_sel=64)
    assert g_short["num_splits"] == 1 and g_short["uses_combine"] is False

    # Contract validation for kv_int8_nax_attend_tokens.
    q = mx.zeros((1, 16, 4, 256), dtype=mx.bfloat16)
    k_i8 = mx.zeros((2, 64, 256), dtype=mx.int8)
    v_i8 = mx.zeros((2, 64, 256), dtype=mx.int8)
    k_sc = mx.ones((2, 64), dtype=mx.float32)
    v_sc = mx.ones((2, 64), dtype=mx.float32)
    tok_idx = mx.zeros((4, 16), dtype=mx.int32)
    tok_ok = mx.ones((4, 16), dtype=mx.bool_)

    with pytest.raises(ValueError, match="int32"):
        kva.kv_int8_nax_attend_tokens(q, k_i8, k_sc, v_i8, v_sc, tok_idx.astype(mx.int64), tok_ok)
    with pytest.raises(ValueError, match="bool"):
        kva.kv_int8_nax_attend_tokens(q, k_i8, k_sc, v_i8, v_sc, tok_idx, tok_ok.astype(mx.uint8))
    with pytest.raises(ValueError, match="tok_idx"):
        kva.kv_int8_nax_attend_tokens(q, k_i8, k_sc, v_i8, v_sc, mx.zeros((3, 16), dtype=mx.int32), tok_ok)
    with pytest.raises(ValueError, match="shape"):
        kva.kv_int8_nax_attend_tokens(q, k_i8, k_sc, v_i8, v_sc, tok_idx, mx.ones((4, 12), dtype=mx.bool_))

    # Empty k_sel or kv_len=0 short-circuits on CPU and preserves NaN query rows.
    q_nan_np = np.zeros((1, 16, 4, 256), dtype=np.float32)
    q_nan_np[:, :, 2, 0] = np.nan
    q_nan = mx.array(q_nan_np, dtype=mx.bfloat16)
    out_empty = kva.kv_int8_nax_attend_tokens(
        q_nan, k_i8, k_sc, v_i8, v_sc,
        mx.zeros((1, 4, 0), dtype=mx.int32),
        mx.zeros((1, 4, 0), dtype=mx.bool_),
    )
    mx.eval(out_empty)
    out_np = np.asarray(out_empty.astype(mx.float32))
    assert np.all(out_np[:, :, [0, 1, 3], :] == 0.0)
    assert np.all(np.isnan(out_np[:, :, 2, :]))

    # Non-empty raises RuntimeError on CPU (both 2D and 3D sel, static and dynamic kv_len).
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kva.kv_int8_nax_attend_tokens(q, k_i8, k_sc, v_i8, v_sc, tok_idx, tok_ok)
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kva.kv_int8_nax_attend_tokens(
            q, k_i8, k_sc, v_i8, v_sc,
            tok_idx[None, :, :], tok_ok[None, :, :],
            kv_len=mx.array(40, dtype=mx.int32),
        )

    # Pure NumPy per-row reference checks distinct masks, sentinels, duplicates, NaN isolation.
    rng = np.random.default_rng(99)
    qf = rng.standard_normal((1, 8, 4, 128)).astype(np.float32)
    kf = rng.standard_normal((1, 2, 100, 128)).astype(np.float32)
    vf = rng.standard_normal((1, 2, 100, 128)).astype(np.float32)
    kf[0, :, 99, 0] = np.nan  # masked-out NaN key
    tidx = np.stack([
        rng.integers(0, 80, size=40, dtype=np.int32),
        rng.integers(10, 95, size=40, dtype=np.int32),
        np.full(40, 5, dtype=np.int32),
        np.array([99, -1, 150, 7] + [3] * 36, dtype=np.int32),
    ])
    tok = np.ones((4, 40), dtype=np.bool_)
    tok[2, :] = False  # all-masked row -> exact zeros
    tok[3, 0] = False  # masks NaN key 99
    ref_fp = kva.kv_int8_attend_tokens_reference_np(qf, kf, vf, tidx, tok, kv_len=96, quantized=False)
    ref_q = kva.kv_int8_attend_tokens_reference_np(qf, kf, vf, tidx, tok, kv_len=96, quantized=True)
    assert np.all(ref_q[:, :, 2, :] == 0.0)
    assert np.all(np.isfinite(ref_q))
    for r in (0, 1, 3):
        cos_r, _, _ = _cosine_metrics(ref_q[:, :, r, :], ref_fp[:, :, r, :])
        assert cos_r >= 0.999, (r, cos_r)
    # Distinct row selections produce distinct outputs even on identical queries.
    q_same = np.repeat(qf[:, :, :1, :], 2, axis=2)
    out_diff = kva.kv_int8_attend_tokens_reference_np(q_same, kf, vf, tidx[:2], tok[:2], kv_len=96)
    assert not np.allclose(out_diff[:, :, 0, :], out_diff[:, :, 1, :])


def test_sym_int8_kv_bank_api_and_env_gate_cpu(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    assert mx.default_device() == mx.cpu

    # Env gate: unset / 0 / 1 / auto / invalid.
    monkeypatch.delenv(kvc.ENV_QSA_KV_INT8, raising=False)
    assert kvc.kv_int8_env_mode() == "off"
    assert kvc.kv_int8_smode_enabled() is False
    assert kvc.kv_int8_smode_enabled(smode=True) is False

    for val in ("0", "off", "false", "no", "disabled"):
        monkeypatch.setenv(kvc.ENV_QSA_KV_INT8, val)
        assert kvc.kv_int8_env_mode() == "off"
        assert kvc.kv_int8_smode_enabled(smode=True) is False

    for val in ("1", "on", "true", "yes"):
        monkeypatch.setenv(kvc.ENV_QSA_KV_INT8, val)
        assert kvc.kv_int8_env_mode() == "on"
        assert kvc.kv_int8_smode_enabled(smode=False) is True

    monkeypatch.setenv(kvc.ENV_QSA_KV_INT8, "auto")
    assert kvc.kv_int8_env_mode() == "auto"
    assert kvc.kv_int8_smode_enabled(smode=False) is False
    monkeypatch.setattr(kvc.nax_detect, "nax_available", lambda: True)
    assert kvc.kv_int8_smode_enabled(smode=True) is True
    monkeypatch.setattr(kvc.nax_detect, "nax_available", lambda: False)
    assert kvc.kv_int8_smode_enabled(smode=True) is False

    kvc._WARNED_BAD_VALUES.discard("bogus_mode")
    monkeypatch.setenv(kvc.ENV_QSA_KV_INT8, "bogus_mode")
    with caplog.at_level("WARNING"):
        assert kvc.kv_int8_env_mode() == "off"
        assert kvc.kv_int8_smode_enabled(smode=True) is False
    assert any("bogus_mode" in rec.message for rec in caplog.records)

    # Empty bank, byte accounting (~2x smaller than BF16), and page alignment.
    bank = kvc.SymInt8KVBank.empty(hkv=2, capacity=256, head_dim=256)
    assert (bank.hkv, bank.capacity, bank.head_dim) == (2, 256, 256)
    assert bank.bytes_per_token == 2 * 2 * (256 + 4)
    assert bank.nbytes == 256 * bank.bytes_per_token
    bf16_bytes = 2 * 2 * 256 * 256 * 2
    assert bf16_bytes / bank.nbytes > 1.96
    assert bank.k_i8.nbytes % 16384 == 0 and bank.v_i8.nbytes % 16384 == 0

    bank128 = kvc.SymInt8KVBank.empty(hkv=2, capacity=256, head_dim=128)
    assert (2 * 2 * 256 * 128 * 2) / bank128.nbytes > 1.93

    # from_bf16_kv: T=0 works without GPU; T>0 fails loudly on CPU (no silent fallback).
    empty_b = kvc.SymInt8KVBank.from_bf16_kv(
        mx.zeros((1, 2, 0, 256), dtype=mx.bfloat16),
        mx.zeros((1, 2, 0, 256), dtype=mx.bfloat16),
        capacity=512,
    )
    assert empty_b.capacity == 512 and empty_b.nbytes == 512 * empty_b.bytes_per_token
    with pytest.raises(ValueError, match="capacity"):
        kvc.SymInt8KVBank.from_bf16_kv(
            mx.zeros((1, 2, 16, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 16, 256), dtype=mx.bfloat16),
            capacity=8,
        )
    with pytest.raises(RuntimeError, match="Metal GPU"):
        kvc.SymInt8KVBank.from_bf16_kv(
            mx.zeros((1, 2, 4, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 4, 256), dtype=mx.bfloat16),
            capacity=256,
        )

    # dequant_slice parity + NaN / zero preservation + geometric growth.
    rng = np.random.default_rng(42)
    k_np = rng.standard_normal((2, 10, 256)).astype(np.float32) * 2.0
    v_np = rng.standard_normal((2, 10, 256)).astype(np.float32) * 2.0
    k_np[0, 3] = 0.0
    v_np[1, 7, 11] = np.nan
    ki, ks = kva.quantize_sym_int8_np(k_np)
    vi, vs = kva.quantize_sym_int8_np(v_np)
    b_q = kvc.SymInt8KVBank(
        mx.array(ki), mx.array(ks), mx.array(vi), mx.array(vs), step=16
    )
    dk, dv = b_q.dequant_slice(0, 10, dtype=mx.float32)
    mx.eval(dk, dv)
    assert dk.shape == (1, 2, 10, 256) and dk.dtype == mx.float32
    dk_np = np.asarray(dk)[0]
    dv_np = np.asarray(dv)[0]
    assert np.all(dk_np[0, 3] == 0.0)
    assert np.all(np.isnan(dv_np[1, 7]))
    assert np.max(np.abs(dk_np[0, 0] - k_np[0, 0])) <= ks[0, 0] * 0.5001

    dk_empty, dv_empty = b_q.dequant_slice(4, 4, dtype=mx.bfloat16)
    assert dk_empty.shape == (1, 2, 0, 256) and dv_empty.dtype == mx.bfloat16
    with pytest.raises(ValueError, match="out of bounds"):
        b_q.dequant_slice(5, 11)
    with pytest.raises(TypeError, match="bool"):
        b_q.dequant_slice(False, 2)

    assert kvc.SymInt8KVBank.grown_capacity(10, 10, 256) == 10
    assert kvc.SymInt8KVBank.grown_capacity(257, 256, 256) == 512
    assert kvc.SymInt8KVBank.grown_capacity(900, 256, 256) == 1024
    assert b_q.ensure_capacity(10) is False
    assert b_q.ensure_capacity(12, valid_len=10) is True
    assert b_q.capacity == 32  # max(12, 20) rounded up to step=16 -> 32
    dk2, _ = b_q.dequant_slice(0, 12, dtype=mx.float32)
    mx.eval(dk2)
    assert np.array_equal(np.asarray(dk2)[0, :, :10], dk_np)
    assert np.all(np.asarray(dk2)[0, :, 10:12] == 0.0)

    # leaves() / restore_leaves() 4-tuple contract and compiled slice_update simulation.
    l0 = b_q.leaves()
    assert len(l0) == 4
    with pytest.raises(ValueError, match="4 leaves"):
        b_q.restore_leaves(l0[:3])
    with pytest.raises(ValueError, match="incompatible"):
        b_q.restore_leaves(bank128.leaves())
    with pytest.raises(ValueError, match="int8"):
        b_q.restore_leaves((l0[0].astype(mx.uint8), l0[1], l0[2], l0[3]))

    step_traces = 0

    @mx.compile
    def _write_leaves(ki_b, ks_b, vi_b, vs_b, u_i8, u_sc, off):
        nonlocal step_traces
        step_traces += 1
        s = off.reshape((1,))
        return (
            mx.slice_update(ki_b, u_i8, s, axes=(1,)),
            mx.slice_update(ks_b, u_sc, s, axes=(1,)),
            mx.slice_update(vi_b, u_i8, s, axes=(1,)),
            mx.slice_update(vs_b, u_sc, s, axes=(1,)),
        )

    for pos in (10, 14, 18):
        new_l = _write_leaves(
            *b_q.leaves(),
            mx.full((2, 4, 256), pos, dtype=mx.int8),
            mx.full((2, 4), float(pos), dtype=mx.float32),
            mx.array(pos, dtype=mx.int32),
        )
        mx.eval(*new_l)
        b_q.restore_leaves(new_l)
    assert step_traces == 1
    assert int(b_q.k_i8[0, 10, 0]) == 10 and int(b_q.k_i8[0, 18, 0]) == 18
    assert float(b_q.v_sc[1, 14]) == 14.0

    # append: invalid slice must NOT mutate capacity; empty append is a no-op; bad offset fails.
    cap_before = b_q.capacity
    with pytest.raises(ValueError, match="incompatible"):
        b_q.append(
            mx.zeros((1, 4, 40, 256), dtype=mx.bfloat16),
            mx.zeros((1, 4, 40, 256), dtype=mx.bfloat16),
            offset=0,
        )
    assert b_q.capacity == cap_before
    b_q.append(
        mx.zeros((1, 2, 0, 256), dtype=mx.bfloat16),
        mx.zeros((1, 2, 0, 256), dtype=mx.bfloat16),
        offset=mx.array(5, dtype=mx.int32),
    )
    with pytest.raises(ValueError, match="exceeds cache capacity"):
        b_q.append(
            mx.zeros((1, 2, 64, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 64, 256), dtype=mx.bfloat16),
            offset=mx.array(0, dtype=mx.int32),
        )
    assert b_q.capacity == cap_before
    with pytest.raises(TypeError, match="offset"):
        b_q.append(
            mx.zeros((1, 2, 2, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 2, 256), dtype=mx.bfloat16),
            offset=True,
        )
    with pytest.raises(RuntimeError, match="Metal GPU"):
        b_q.append(
            mx.zeros((1, 2, 2, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 2, 256), dtype=mx.bfloat16),
            offset=mx.array(2, dtype=mx.int32),
        )


# ---------------------------------------------------------------------------
# 2. Exact NumPy Quantizer, Causal & Tree Ancestor Mask, and Simulator Tests
# ---------------------------------------------------------------------------


def test_quantize_sym_int8_np_exact_and_edge_cases() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 256)).astype(np.float32) * 3.5
    # Row 1: exact all-zeros
    x[1] = 0.0
    # Row 2: contains NaN
    x[2, 17] = np.nan
    # Row 3: contains +Inf
    x[3, 99] = np.inf

    codes, scales = kva.quantize_sym_int8_np(x)
    assert codes.dtype == np.int8 and codes.shape == (4, 256)
    assert scales.dtype == np.float32 and scales.shape == (4,)

    # Row 0: symmetric range [-127, 127], exact scale = amax / 127, tight recon.
    amax0 = np.max(np.abs(x[0]))
    assert np.isclose(scales[0], amax0 / 127.0, rtol=1e-6, atol=0.0)
    assert int(codes[0].min()) >= -127 and int(codes[0].max()) <= 127
    assert int(np.max(np.abs(codes[0]))) == 127
    recon0 = codes[0].astype(np.float32) * scales[0]
    assert np.max(np.abs(recon0 - x[0])) <= scales[0] * 0.5001

    # Exact odd symmetry: quant(-x) == -quant(x)
    neg_codes, neg_scales = kva.quantize_sym_int8_np(-x[:1])
    assert np.array_equal(neg_codes[0], -codes[0])
    assert neg_scales[0] == scales[0]

    # Zero row -> scale 0, codes 0 (no NaN)
    assert scales[1] == 0.0 and np.isfinite(scales[1])
    assert np.all(codes[1] == 0)

    # NaN and Inf rows -> NaN scale, zero codes
    assert np.isnan(scales[2]) and np.all(codes[2] == 0)
    assert np.isnan(scales[3]) and np.all(codes[3] == 0)

    # Tiny BF16-range subnormal row (127 / amax overflows FP32 -> div path).
    tiny = np.zeros((1, 128), dtype=np.float32)
    tiny[0, 0] = np.float32(1.0e-38)
    tiny[0, 1] = np.float32(-0.5e-38)
    tc, ts = kva.quantize_sym_int8_np(tiny)
    assert np.isfinite(ts[0]) and ts[0] > 0.0
    assert int(tc[0, 0]) == 127
    assert abs(int(tc[0, 1]) - (-64)) <= 1


def test_causal_and_tree_ancestor_masks() -> None:
    # Chain tree matches standard causal attention exactly.
    ql = 8
    chain_bool = np.tril(np.ones((ql, ql), dtype=np.bool_))
    chain_u32 = kva.build_tree_ancestors_u32(chain_bool)
    kv_len = 40
    anchor = kv_len - ql
    for qr in range(ql):
        for kp in range(-2, kv_len + 2):
            v_causal = kva.eval_key_visible(
                kp, qr, kv_len=kv_len, q_len=ql, anchor_pos=anchor, causal=True
            )
            v_tree = kva.eval_key_visible(
                kp,
                qr,
                kv_len=kv_len,
                q_len=ql,
                anchor_pos=anchor,
                causal=True,
                ancestor_mask=int(chain_u32[qr]),
            )
            assert v_causal == v_tree, (qr, kp, v_causal, v_tree)

    # Branching tree: 0 -> 1 -> 2, 0 -> 3 -> 4 (no cross-branch attention).
    parents = [-1, 0, 1, 0, 3]
    n = len(parents)
    branch_bool = np.zeros((n, n), dtype=np.bool_)
    for node in range(n):
        cur = node
        while cur >= 0:
            branch_bool[node, cur] = True
            cur = parents[cur]
    anc = kva.build_tree_ancestors_u32(branch_bool)
    assert list(int(x) for x in anc) == [0b00001, 0b00011, 0b00111, 0b01001, 0b11001]

    # Prefix (< anchor=10) visible to all nodes; branches isolated; >= anchor+5 masked.
    for node in range(n):
        for kp in range(10):
            assert kva.eval_key_visible(
                kp, node, kv_len=20, q_len=n, anchor_pos=10, ancestor_mask=int(anc[node])
            )
        for j in range(n):
            got = kva.eval_key_visible(
                10 + j, node, kv_len=20, q_len=n, anchor_pos=10, ancestor_mask=int(anc[node])
            )
            assert got == bool(branch_bool[node, j])
        for kp in range(15, 20):
            assert not kva.eval_key_visible(
                kp, node, kv_len=20, q_len=n, anchor_pos=10, ancestor_mask=int(anc[node])
            )

    # Negative anchor_pos when kv_len < q_len: leading rows have zero visible keys.
    assert not kva.eval_key_visible(0, 0, kv_len=2, q_len=4, anchor_pos=-2, causal=True)
    assert not kva.eval_key_visible(0, 1, kv_len=2, q_len=4, anchor_pos=-2, causal=True)
    assert kva.eval_key_visible(0, 2, kv_len=2, q_len=4, anchor_pos=-2, causal=True)
    assert not kva.eval_key_visible(1, 2, kv_len=2, q_len=4, anchor_pos=-2, causal=True)
    assert kva.eval_key_visible(1, 3, kv_len=2, q_len=4, anchor_pos=-2, causal=True)


def test_numpy_kernel_simulator_matches_fp32_reference() -> None:
    rng = np.random.default_rng(123)
    hkv, gqa, d, t_len, ql = 2, 4, 128, 192, 6
    hq = hkv * gqa
    q = rng.standard_normal((1, hq, ql, d)).astype(np.float32)
    k = rng.standard_normal((1, hkv, t_len, d)).astype(np.float32)
    v = rng.standard_normal((1, hkv, t_len, d)).astype(np.float32)
    # Inject a strong late peak to force lazy rescaling across tiles and splits.
    k[0, :, t_len - 10] = q[0, 0, 0] * 2.5

    ref = kva.kv_int8_attend_reference_np(q, k, v, causal=True, quantized=False)
    sim1 = kva.kv_int8_attend_reference_np(
        q, k, v, causal=True, simulate_kernel=True, num_splits=1
    )
    sim6 = kva.kv_int8_attend_reference_np(
        q, k, v, causal=True, simulate_kernel=True, num_splits=6
    )

    cos1 = float(np.sum(sim1 * ref) / (np.linalg.norm(sim1) * np.linalg.norm(ref)))
    cos16 = float(np.sum(sim1 * sim6) / (np.linalg.norm(sim1) * np.linalg.norm(sim6)))
    assert cos1 >= 0.9995, f"cos1={cos1}"
    # Different split shift my_m shifts FP16 rounding of half(p * v_sc) by ~1e-4.
    assert cos16 >= 0.999999, f"cos16={cos16}"
    assert float(np.max(np.abs(sim1 - sim6))) < 5e-4

    # Sparse unsorted block_ids with -1 padding and tail clip + branching tree.
    parents = [-1, 0, 1, 0, 3, 3]
    bmask = np.zeros((ql, ql), dtype=np.bool_)
    for i in range(ql):
        c = i
        while c >= 0:
            bmask[i, c] = True
            c = parents[c]
    anc = kva.build_tree_ancestors_u32(bmask)
    bids = np.array([47, 10, -1, 46, 0, 100, 22, 45, 5], dtype=np.int32)
    ref_sp = kva.kv_int8_attend_reference_np(
        q, k, v, kv_len=190, anchor_pos=184, ancestors_u32=anc, block_ids=bids, block_size=4
    )
    sim_sp = kva.kv_int8_attend_reference_np(
        q,
        k,
        v,
        kv_len=190,
        anchor_pos=184,
        ancestors_u32=anc,
        block_ids=bids,
        block_size=4,
        simulate_kernel=True,
        num_splits=2,
    )
    cos_sp = float(np.sum(sim_sp * ref_sp) / (np.linalg.norm(sim_sp) * np.linalg.norm(ref_sp)))
    assert cos_sp >= 0.999, f"cos_sp={cos_sp}"

    # Masked future NaN must not poison earlier causal query rows.
    k_nan = k.copy()
    k_nan[0, :, t_len - 1, 0] = np.nan
    sim_nan = kva.kv_int8_attend_reference_np(
        q, k_nan, v, causal=True, simulate_kernel=True, num_splits=3
    )
    assert np.all(np.isfinite(sim_nan[:, :, :-1, :]))
    assert np.all(np.isnan(sim_nan[:, :, -1, :]))

    # All-masked row produces exact zeros (never NaN).
    zero_anc = np.zeros((ql,), dtype=np.uint32)
    sim_zero = kva.kv_int8_attend_reference_np(
        q, k, v, anchor_pos=0, ancestors_u32=zero_anc, simulate_kernel=True, num_splits=2
    )
    assert np.all(sim_zero == 0.0)


# ---------------------------------------------------------------------------
# 3. Offline Metal 3.1 AND Metal 4.0 Compiler Gates (ALL Kernels & Variants)
# ---------------------------------------------------------------------------


def test_offline_metal_compile_metal31_and_metal40() -> None:
    assert shutil.which("xcrun") is not None, "xcrun toolchain required for offline Metal compile"

    # Build representative matrix covering EVERY kernel family, BM=32/64,
    # D=128/256, bfloat16/float16 (+ float32 quant), dense/sparse, causal/tree,
    # direct (split_out=False) and split-KV (split_out=True), plus use_mpp=False.
    specs_mpp = kva.kernel_specs_for_offline_compile(
        use_mpp=True,
        dtypes=(mx.bfloat16, mx.float16),
        head_dims=(128, 256),
    )
    # Also include forced-fallback (use_mpp=False) under metal4.0 to validate
    # M1-M4 fallback rehearsal directly on Metal 4.0 toolchains.
    specs_forced_simd = [
        s
        for s in kva.kernel_specs_for_offline_compile(
            use_mpp=False,
            dtypes=(mx.bfloat16,),
            head_dims=(256,),
        )
        if "attend" in s.name and "_dr_" in s.name
    ]

    jobs: list[tuple[str, str, str]] = []
    for spec in specs_mpp:
        wrapped = _wrap_offline_metal(spec)
        assert spec.threads <= 256 < kva.M1_MAX_THREADS
        assert spec.tg_bytes <= kva.MAX_TG_BYTES
        jobs.append((spec.name, "metal4.0", wrapped))
        jobs.append((spec.name, "metal3.1", wrapped))
    for spec in specs_forced_simd:
        jobs.append((spec.name + "_on_m4", "metal4.0", _wrap_offline_metal(spec)))

    failures: list[str] = []

    def _run_job(item: tuple[str, str, str]) -> str | None:
        name, std, src = item
        ok, err = _compile_metal_stdin(src, std)
        if not ok:
            return f"[{std}] {name}:\n{err}"
        return None

    max_workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_run_job, jobs):
            if res is not None:
                failures.append(res)

    assert not failures, f"{len(failures)}/{len(jobs)} offline Metal compiles failed:\n" + "\n\n".join(
        failures[:4]
    )


def test_offline_metal40_emits_mixed_half_int8_pv_and_int8_qk_intrinsics() -> None:
    specs = kva.kernel_specs_for_offline_compile(
        use_mpp=True, dtypes=(mx.bfloat16,), head_dims=(256,)
    )
    for target_name in (
        "mtplx_kv_i8_nax_attend_bf16_d256_bm64_dn_ca_sk_mpp",
        "mtplx_kv_i8_nax_tok_attend_bf16_d256_sk_mpp",
    ):
        target = next(s for s in specs if s.name == target_name)
        wrapped = _wrap_offline_metal(target)
        proc = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-S", "-x", "metal", "-", "-o", "-"],
            input=wrapped,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"{target_name}: {proc.stderr}"
        ir = proc.stdout
        assert "dv_i8_tg_i8_i32" in ir, f"{target_name}: expected native int8 x int8 -> int32 QK MPP op in AIR"
        assert "tg_f16_tg_i8_f32" in ir, f"{target_name}: expected native mixed half x int8 -> float PV MPP op in AIR"


# ---------------------------------------------------------------------------
# 4. Law 4 Hygiene & Cleanliness Checks
# ---------------------------------------------------------------------------


def test_law4_hygiene_no_rivals_em_dash_or_capture_lambdas() -> None:
    # Encoded as ASCII byte tuples so no third-party identifier appears literally.
    encoded_tokens = (
        (109, 108, 120, 45, 115, 101, 114, 118, 101),
        (109, 108, 120, 95, 115, 101, 114, 118, 101),
        (111, 109, 108, 120),
        (115, 112, 108, 97, 115, 104),
        (109, 108, 120, 102, 97, 115, 116),
        (117, 122, 117),
        (99, 105, 100, 101, 114),
    )
    forbidden = [bytes(tok).decode("ascii") for tok in encoded_tokens]

    for path in (_KERNEL_PATH, _CACHE_PATH, _TEST_PATH):
        text = module_source(path)
        assert "\u2014" not in text, f"Forbidden em dash (U+2014) found in {path.name}"
        lower = text.lower()
        for word in forbidden:
            pattern = rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])"
            assert re.search(pattern, lower) is None, (
                f"Forbidden identifier {word!r} found in {path.name}"
            )

    # Zero [&] capture lambdas in any generated Metal header or source.
    for spec in kva.kernel_specs_for_offline_compile(use_mpp=True):
        assert "[&]" not in spec.source, f"Capture lambda in source of {spec.name}"
        assert "[&]" not in spec.header, f"Capture lambda in header of {spec.name}"


# ---------------------------------------------------------------------------
# 5. Manual GPU CLI: --gpu-parity and --gpu-bench (NOT run in pytest -m "not gpu")
# ---------------------------------------------------------------------------


def _cosine_metrics(got: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    g = got.astype(np.float64).reshape(-1)
    r = ref.astype(np.float64).reshape(-1)
    diff = g - r
    denom = float(np.linalg.norm(g) * np.linalg.norm(r))
    cos = float(np.dot(g, r) / denom) if denom > 0.0 else (1.0 if np.allclose(g, r) else 0.0)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    return cos, rmse, max_abs


def _read_thermal_pressure() -> str:
    """Read macOS thermal pressure passively (zero live thermalforge calls)."""
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.xcpm.cpu_thermal_level"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        level = proc.stdout.strip()
        if proc.returncode == 0 and level.isdigit():
            lv = int(level)
            if lv == 0:
                return "Nominal (0)"
            if lv <= 30:
                return f"Moderate ({lv})"
            return f"Heavy ({lv})"
    except Exception:
        pass
    try:
        proc = subprocess.run(
            [
                "python3",
                "-c",
                "import Foundation; print(Foundation.NSProcessInfo.processInfo().thermalState())",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        mapping = {"0": "Nominal", "1": "Fair", "2": "Serious", "3": "Critical"}
        if proc.returncode == 0 and proc.stdout.strip() in mapping:
            return mapping[proc.stdout.strip()]
    except Exception:
        pass
    return "unknown"


def _make_branching_tree_ancestors(q_len: int) -> np.ndarray:
    parents = [-1]
    for i in range(1, q_len):
        if i <= 3:
            parents.append(i - 1)
        elif i == 4:
            parents.append(0)
        elif i == 8:
            parents.append(1)
        elif i == 12:
            parents.append(4)
        else:
            parents.append(i - 1)
    mat = np.zeros((q_len, q_len), dtype=np.bool_)
    for node in range(q_len):
        cur = node
        while cur >= 0:
            mat[node, cur] = True
            cur = parents[cur]
    return kva.build_tree_ancestors_u32(mat)


def _fp32_sdpa_ref_gpu(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    causal: bool = True,
    ancestors_u32: np.ndarray | None = None,
    block_ids: np.ndarray | None = None,
    block_size: int = 4,
    kv_len: int | None = None,
    anchor_pos: int | None = None,
) -> np.ndarray:
    """Fast exact FP32 reference on GPU for large T parity verification."""
    _, hq, ql, d = (int(x) for x in q.shape)
    _, hkv, t_cap, _ = (int(x) for x in k.shape)
    gqa = hq // hkv
    n_kv = t_cap if kv_len is None else int(kv_len)
    eff_anchor = (n_kv - ql) if anchor_pos is None else int(anchor_pos)

    if block_ids is not None:
        bids = np.asarray(block_ids, dtype=np.int64)
        offs = np.arange(block_size, dtype=np.int64)[None, :]
        cand = (bids[:, None] * block_size + offs).reshape(-1)
        valid = (np.repeat(bids, block_size) >= 0) & (cand >= 0) & (cand < n_kv) & (cand < t_cap)
        key_pos = np.where(valid, cand, -1)
        safe_idx = mx.array(np.maximum(key_pos, 0), dtype=mx.int32)
        kf = mx.take(k[:, :, :t_cap, :].astype(mx.float32), safe_idx, axis=2)
        vf = mx.take(v[:, :, :t_cap, :].astype(mx.float32), safe_idx, axis=2)
    else:
        key_pos = np.arange(n_kv, dtype=np.int64)
        kf = k[:, :, :n_kv, :].astype(mx.float32)
        vf = v[:, :, :n_kv, :].astype(mx.float32)

    n_cand = int(key_pos.shape[0])
    if gqa > 1:
        kf = mx.repeat(kf, gqa, axis=1)
        vf = mx.repeat(vf, gqa, axis=1)

    qf = q.astype(mx.float32)
    mask_np = np.zeros((ql, n_cand), dtype=np.float32)
    if ancestors_u32 is not None:
        for qr in range(ql):
            am = int(ancestors_u32[qr])
            vis = np.array(
                [
                    kva.eval_key_visible(
                        int(kp), qr, kv_len=n_kv, q_len=ql, anchor_pos=eff_anchor, ancestor_mask=am
                    )
                    for kp in key_pos
                ],
                dtype=np.bool_,
            )
            mask_np[qr] = np.where(vis, 0.0, -1e9)
    elif causal:
        kp_row = key_pos[None, :]
        lim_col = (eff_anchor + np.arange(ql, dtype=np.int64))[:, None]
        vis = (kp_row >= 0) & (kp_row < n_kv) & (kp_row <= lim_col)
        mask_np = np.where(vis, 0.0, -1e9).astype(np.float32)
    else:
        vis = (key_pos >= 0) & (key_pos < n_kv)
        mask_np[:] = np.where(vis, 0.0, -1e9).astype(np.float32)

    scores = (qf @ mx.swapaxes(kf, -1, -2)) * float(scale) + mx.array(mask_np)[None, None, :, :]
    probs = mx.softmax(scores, axis=-1)
    # Zero out rows with no visible key.
    any_vis = mx.array(np.any(mask_np > -1e8, axis=-1), dtype=mx.float32)[None, None, :, None]
    out = (probs @ vf) * any_vis
    mx.eval(out)
    return np.asarray(out, dtype=np.float32)


def run_gpu_parity(*, json_out: str | None = None) -> int:
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(20261207)
    hq, hkv = 16, 2
    dims = (128, 256)
    ms = (1, 4, 8, 12, 16)
    ts = (64, 512, 2048, 4096, 12288)
    min_cos = 0.999
    results: list[dict[str, Any]] = []
    failures: list[str] = []

    print(f"=== kv_int8_nax_attend GPU Parity (thermal={_read_thermal_pressure()}) ===")
    for d in dims:
        scale = 1.0 / math.sqrt(float(d))
        for t_len in ts:
            k_np = rng.standard_normal((1, hkv, t_len, d)).astype(np.float32)
            v_np = rng.standard_normal((1, hkv, t_len, d)).astype(np.float32)
            k_mx = mx.array(k_np, dtype=mx.bfloat16)
            v_mx = mx.array(v_np, dtype=mx.bfloat16)
            k_i8, k_sc, v_i8, v_sc = kva.quantize_kv_sym_int8(k_mx, v_mx)
            mx.eval(k_i8, k_sc, v_i8, v_sc)

            for m in ms:
                q_np = rng.standard_normal((1, hq, m, d)).astype(np.float32)
                q_mx = mx.array(q_np, dtype=mx.bfloat16)
                got = kva.kv_int8_nax_attend(q_mx, k_i8, k_sc, v_i8, v_sc, scale=scale, causal=True)
                mx.eval(got)
                ref = _fp32_sdpa_ref_gpu(q_mx, k_mx, v_mx, scale=scale, causal=True)
                cos, rmse, mabs = _cosine_metrics(np.asarray(got.astype(mx.float32)), ref)
                row = {
                    "case": "dense_causal_bf16",
                    "D": d,
                    "T": t_len,
                    "M": m,
                    "cos": cos,
                    "rmse": rmse,
                    "max_abs": mabs,
                    "ok": cos >= min_cos,
                }
                results.append(row)
                status = "PASS" if row["ok"] else "FAIL"
                print(
                    f"[{status}] dense bf16 D={d:3d} T={t_len:5d} M={m:2d}  "
                    f"cos={cos:.6f}  rmse={rmse:.3e}  max_abs={mabs:.3e}"
                )
                if not row["ok"]:
                    failures.append(f"dense D={d} T={t_len} M={m} cos={cos:.6f}")

            # Split-KV consistency (num_splits=1 vs num_splits=16) at T >= 512.
            if t_len in (512, 4096):
                q_mx = mx.array(rng.standard_normal((1, hq, 12, d)).astype(np.float32), dtype=mx.bfloat16)
                o1 = kva.kv_int8_nax_attend(q_mx, k_i8, k_sc, v_i8, v_sc, scale=scale, num_splits=1)
                o16 = kva.kv_int8_nax_attend(q_mx, k_i8, k_sc, v_i8, v_sc, scale=scale, num_splits=16)
                mx.eval(o1, o16)
                cos_s, rmse_s, mabs_s = _cosine_metrics(
                    np.asarray(o1.astype(mx.float32)), np.asarray(o16.astype(mx.float32))
                )
                ok_s = cos_s >= 0.9999 and mabs_s <= 0.02
                results.append(
                    {
                        "case": "split1_vs_split16",
                        "D": d,
                        "T": t_len,
                        "M": 12,
                        "cos": cos_s,
                        "rmse": rmse_s,
                        "max_abs": mabs_s,
                        "ok": ok_s,
                    }
                )
                print(
                    f"[{'PASS' if ok_s else 'FAIL'}] split1_vs_16 D={d:3d} T={t_len:5d} M=12  "
                    f"cos={cos_s:.6f}  rmse={rmse_s:.3e}  max_abs={mabs_s:.3e}"
                )
                if not ok_s:
                    failures.append(f"split1_vs_16 D={d} T={t_len} cos={cos_s:.6f} max_abs={mabs_s:.3e}")

            mx.clear_cache()

        # Sparse block-list parity (unsorted, non-multiple of 8, padded -1, tail clip).
        t_sp = 2048
        k_mx = mx.array(rng.standard_normal((1, hkv, t_sp, d)).astype(np.float32), dtype=mx.bfloat16)
        v_mx = mx.array(rng.standard_normal((1, hkv, t_sp, d)).astype(np.float32), dtype=mx.bfloat16)
        k_i8, k_sc, v_i8, v_sc = kva.quantize_kv_sym_int8(k_mx, v_mx)
        chosen = rng.choice(t_sp // 4, size=133, replace=False).astype(np.int32)
        chosen[7] = -1
        bids_mx = mx.array(chosen, dtype=mx.int32)
        for m in (4, 8, 16):
            q_mx = mx.array(rng.standard_normal((1, hq, m, d)).astype(np.float32), dtype=mx.bfloat16)
            got = kva.kv_int8_nax_attend(
                q_mx,
                k_i8,
                k_sc,
                v_i8,
                v_sc,
                scale=scale,
                kv_len=t_sp - 2,
                causal=True,
                block_ids=bids_mx,
                block_size=4,
            )
            mx.eval(got)
            ref = _fp32_sdpa_ref_gpu(
                q_mx,
                k_mx,
                v_mx,
                scale=scale,
                kv_len=t_sp - 2,
                causal=True,
                block_ids=chosen,
                block_size=4,
            )
            cos, rmse, mabs = _cosine_metrics(np.asarray(got.astype(mx.float32)), ref)
            ok = cos >= min_cos
            results.append(
                {
                    "case": "sparse_block_list",
                    "D": d,
                    "T": t_sp - 2,
                    "M": m,
                    "cos": cos,
                    "rmse": rmse,
                    "max_abs": mabs,
                    "ok": ok,
                }
            )
            print(
                f"[{'PASS' if ok else 'FAIL'}] sparse_blk D={d:3d} blocks=133 M={m:2d}  "
                f"cos={cos:.6f}  rmse={rmse:.3e}  max_abs={mabs:.3e}"
            )
            if not ok:
                failures.append(f"sparse D={d} M={m} cos={cos:.6f}")

        # Branching tree ancestor bitmask parity + chain equivalence.
        for m in (8, 12, 16):
            anc_np = _make_branching_tree_ancestors(m)
            anc_mx = mx.array(anc_np, dtype=mx.uint32)
            q_mx = mx.array(rng.standard_normal((1, hq, m, d)).astype(np.float32), dtype=mx.bfloat16)
            got = kva.kv_int8_nax_attend(
                q_mx,
                k_i8,
                k_sc,
                v_i8,
                v_sc,
                scale=scale,
                anchor_pos=t_sp - m,
                ancestors_u32=anc_mx,
            )
            mx.eval(got)
            ref = _fp32_sdpa_ref_gpu(
                q_mx,
                k_mx,
                v_mx,
                scale=scale,
                anchor_pos=t_sp - m,
                ancestors_u32=anc_np,
            )
            cos, rmse, mabs = _cosine_metrics(np.asarray(got.astype(mx.float32)), ref)
            ok = cos >= min_cos
            results.append(
                {
                    "case": "tree_ancestor",
                    "D": d,
                    "T": t_sp,
                    "M": m,
                    "cos": cos,
                    "rmse": rmse,
                    "max_abs": mabs,
                    "ok": ok,
                }
            )
            print(
                f"[{'PASS' if ok else 'FAIL'}] tree_mask  D={d:3d} T={t_sp:5d} M={m:2d}  "
                f"cos={cos:.6f}  rmse={rmse:.3e}  max_abs={mabs:.3e}"
            )
            if not ok:
                failures.append(f"tree D={d} M={m} cos={cos:.6f}")

        # FP16 + Metal 3.1 portable SIMD fallback path rehearsal + incremental append.
        k_f16 = k_mx[:, :, :512, :].astype(mx.float16)
        v_f16 = v_mx[:, :, :512, :].astype(mx.float16)
        q_f16 = mx.array(rng.standard_normal((1, hq, 8, d)).astype(np.float32), dtype=mx.float16)
        ki_f, ks_f, vi_f, vs_f = kva.quantize_kv_sym_int8(k_f16, v_f16)
        # Incremental append check
        ck = mx.zeros((hkv, 512, d), dtype=mx.int8)
        cks = mx.zeros((hkv, 512), dtype=mx.float32)
        cv = mx.zeros((hkv, 512, d), dtype=mx.int8)
        cvs = mx.zeros((hkv, 512), dtype=mx.float32)
        ck, cks, cv, cvs = kva.append_kv_sym_int8(
            k_f16[:, :, :500, :], v_f16[:, :, :500, :], ck, cks, cv, cvs, offset=0
        )
        ck, cks, cv, cvs = kva.append_kv_sym_int8(
            k_f16[:, :, 500:, :], v_f16[:, :, 500:, :], ck, cks, cv, cvs, offset=500
        )
        mx.eval(ki_f, ks_f, vi_f, vs_f, ck, cks, cv, cvs)
        app_ok = (
            np.array_equal(np.asarray(ki_f), np.asarray(ck))
            and np.array_equal(np.asarray(ks_f), np.asarray(cks))
            and np.array_equal(np.asarray(vi_f), np.asarray(cv))
            and np.array_equal(np.asarray(vs_f), np.asarray(cvs))
        )
        results.append({"case": "append_bit_exact", "D": d, "T": 512, "M": 0, "ok": app_ok})
        print(f"[{'PASS' if app_ok else 'FAIL'}] append_kv  D={d:3d} T=  512")
        if not app_ok:
            failures.append(f"append D={d}")

        o_mpp = kva.kv_int8_nax_attend(q_f16, ki_f, ks_f, vi_f, vs_f, scale=scale, use_mpp=True)
        o_simd = kva.kv_int8_nax_attend(q_f16, ki_f, ks_f, vi_f, vs_f, scale=scale, use_mpp=False)
        mx.eval(o_mpp, o_simd)
        cos_ms, rmse_ms, mabs_ms = _cosine_metrics(
            np.asarray(o_mpp.astype(mx.float32)), np.asarray(o_simd.astype(mx.float32))
        )
        ok_ms = cos_ms >= 0.9999
        results.append(
            {
                "case": "fp16_mpp_vs_simd",
                "D": d,
                "T": 512,
                "M": 8,
                "cos": cos_ms,
                "rmse": rmse_ms,
                "max_abs": mabs_ms,
                "ok": ok_ms,
            }
        )
        print(
            f"[{'PASS' if ok_ms else 'FAIL'}] mpp_vs_simd fp16 D={d:3d} T=  512 M= 8  "
            f"cos={cos_ms:.6f}  rmse={rmse_ms:.3e}  max_abs={mabs_ms:.3e}"
        )
        if not ok_ms:
            failures.append(f"mpp_vs_simd D={d} cos={cos_ms:.6f}")

        # Dynamic tensor kv_len / anchor_pos inside mx.compile (single trace across advancing offsets).
        t_cap_dyn = 2048
        k_dyn = mx.array(rng.standard_normal((1, hkv, t_cap_dyn, d)).astype(np.float32), dtype=mx.bfloat16)
        v_dyn = mx.array(rng.standard_normal((1, hkv, t_cap_dyn, d)).astype(np.float32), dtype=mx.bfloat16)
        bank = kvc.SymInt8KVBank.from_bf16_kv(k_dyn[:, :, :500, :], v_dyn[:, :, :500, :], capacity=t_cap_dyn)
        mx.eval(*bank.leaves())

        append_traces = 0

        @mx.compile
        def _compiled_append(k_sl, v_sl, ki_b, ks_b, vi_b, vs_b, off_t):
            nonlocal append_traces
            append_traces += 1
            return kva.append_kv_sym_int8(k_sl, v_sl, ki_b, ks_b, vi_b, vs_b, off_t)

        for off_i in range(500, t_cap_dyn, 12):
            step = min(12, t_cap_dyn - off_i)
            if step == 12:
                new_l = _compiled_append(
                    k_dyn[:, :, off_i : off_i + 12, :],
                    v_dyn[:, :, off_i : off_i + 12, :],
                    *bank.leaves(),
                    mx.array(off_i, dtype=mx.int32),
                )
                mx.eval(*new_l)
                bank.restore_leaves(new_l)
            else:
                bank.append(
                    k_dyn[:, :, off_i : off_i + step, :],
                    v_dyn[:, :, off_i : off_i + step, :],
                    offset=off_i,
                )
                mx.eval(*bank.leaves())

        ki_ref, ks_ref, vi_ref, vs_ref = kva.quantize_kv_sym_int8(k_dyn, v_dyn)
        mx.eval(ki_ref, ks_ref, vi_ref, vs_ref)
        capp_ok = (
            append_traces == 1
            and np.array_equal(np.asarray(bank.k_i8), np.asarray(ki_ref))
            and np.array_equal(np.asarray(bank.k_sc), np.asarray(ks_ref))
            and np.array_equal(np.asarray(bank.v_i8), np.asarray(vi_ref))
            and np.array_equal(np.asarray(bank.v_sc), np.asarray(vs_ref))
        )
        results.append(
            {
                "case": "compiled_tensor_offset_append",
                "D": d,
                "T": t_cap_dyn,
                "M": 12,
                "traces": append_traces,
                "ok": capp_ok,
            }
        )
        print(f"[{'PASS' if capp_ok else 'FAIL'}] compiled_append D={d:3d} T={t_cap_dyn} traces={append_traces}")
        if not capp_ok:
            failures.append(f"compiled_append D={d} traces={append_traces}")

        dk_rt, dv_rt = bank.dequant_slice(0, 64, dtype=mx.bfloat16)
        mx.eval(dk_rt, dv_rt)
        cos_dk, _, _ = _cosine_metrics(
            np.asarray(dk_rt.astype(mx.float32)),
            np.asarray(k_dyn[:, :, :64, :].astype(mx.float32)),
        )
        cos_dv, _, _ = _cosine_metrics(
            np.asarray(dv_rt.astype(mx.float32)),
            np.asarray(v_dyn[:, :, :64, :].astype(mx.float32)),
        )
        ok_dq = cos_dk >= 0.9995 and cos_dv >= 0.9995
        results.append({"case": "bank_dequant_slice", "D": d, "T": 64, "M": 0, "cos": min(cos_dk, cos_dv), "ok": ok_dq})
        if not ok_dq:
            failures.append(f"bank_dequant_slice D={d} cos={min(cos_dk, cos_dv):.6f}")

        for m_dyn in (8, 16):
            dyn_traces = 0

            @mx.compile
            def _compiled_attend(q_t, ki_b, ks_b, vi_b, vs_b, kvl_t, anc_t):
                nonlocal dyn_traces
                dyn_traces += 1
                return kva.kv_int8_nax_attend(
                    q_t, ki_b, ks_b, vi_b, vs_b,
                    scale=scale, kv_len=kvl_t, anchor_pos=anc_t, causal=True,
                )

            q_dyn = mx.array(rng.standard_normal((1, hq, m_dyn, d)).astype(np.float32), dtype=mx.bfloat16)
            for kvl_i in (0, 2, 64, 513, 1777, t_cap_dyn):
                anc_i = kvl_i - m_dyn
                got_d = _compiled_attend(
                    q_dyn, *bank.leaves(),
                    mx.array(kvl_i, dtype=mx.int32),
                    mx.array(anc_i, dtype=mx.int32),
                )
                mx.eval(got_d)
                got_np = np.asarray(got_d.astype(mx.float32))
                if kvl_i == 0:
                    ok_d = bool(np.all(got_np == 0.0))
                    cos_d, rmse_d, mabs_d = (1.0 if ok_d else 0.0), 0.0, float(np.max(np.abs(got_np)))
                else:
                    ref_d = _fp32_sdpa_ref_gpu(
                        q_dyn, k_dyn, v_dyn, scale=scale, kv_len=kvl_i, anchor_pos=anc_i, causal=True
                    )
                    cos_d, rmse_d, mabs_d = _cosine_metrics(got_np, ref_d)
                    ok_d = cos_d >= min_cos
                results.append(
                    {
                        "case": "compiled_dynamic_kv_len",
                        "D": d,
                        "T": kvl_i,
                        "M": m_dyn,
                        "cos": cos_d,
                        "rmse": rmse_d,
                        "max_abs": mabs_d,
                        "traces": dyn_traces,
                        "ok": ok_d and dyn_traces == 1,
                    }
                )
                print(
                    f"[{'PASS' if (ok_d and dyn_traces == 1) else 'FAIL'}] dyn_compile D={d:3d} "
                    f"kv={kvl_i:4d}/{t_cap_dyn} M={m_dyn:2d} tr={dyn_traces} cos={cos_d:.6f}"
                )
                if not (ok_d and dyn_traces == 1):
                    failures.append(f"dyn_compile D={d} kv={kvl_i} M={m_dyn} cos={cos_d:.6f} tr={dyn_traces}")

        # Per-row sparse token-list attention parity (distinct selections, masks, -1, OOB, dupes, all-masked).
        for m_tok, k_sel in ((1, 64), (4, 64), (4, 517), (8, 517), (16, 517)):
            q_tok = mx.array(rng.standard_normal((1, hq, m_tok, d)).astype(np.float32), dtype=mx.bfloat16)
            tidx_np = np.stack([
                rng.integers(0, t_cap_dyn, size=k_sel, dtype=np.int32) for _ in range(m_tok)
            ])
            tok_np = rng.random((m_tok, k_sel)) > 0.1
            tidx_np[:, 0] = -1
            if k_sel > 3:
                tidx_np[:, 2] = t_cap_dyn + 50  # out-of-bounds
                tidx_np[:, 3] = tidx_np[:, 1]  # duplicate token index
            if m_tok >= 4:
                tok_np[m_tok - 1, :] = False  # all-masked row -> exact zeros
            kvl_tok = t_cap_dyn - 17
            tok_traces = 0

            @mx.compile
            def _compiled_tok(q_t, ki_b, ks_b, vi_b, vs_b, ti_t, to_t, kvl_t):
                nonlocal tok_traces
                tok_traces += 1
                return kva.kv_int8_nax_attend_tokens(
                    q_t, ki_b, ks_b, vi_b, vs_b, ti_t, to_t,
                    scale=scale, kv_len=kvl_t, use_mpp=True,
                )

            ti_mx = mx.array(tidx_np, dtype=mx.int32)
            to_mx = mx.array(tok_np, dtype=mx.bool_)
            got_tok = _compiled_tok(q_tok, *bank.leaves(), ti_mx, to_mx, mx.array(kvl_tok, dtype=mx.int32))
            got_tok_zero = _compiled_tok(q_tok, *bank.leaves(), ti_mx, to_mx, mx.array(0, dtype=mx.int32))
            got_tok_3d = kva.kv_int8_nax_attend_tokens(
                q_tok, *bank.leaves(), ti_mx[None, :, :], to_mx[None, :, :],
                scale=scale, kv_len=kvl_tok, use_mpp=False,
            )
            mx.eval(got_tok, got_tok_zero, got_tok_3d)
            ref_tok = kva.kv_int8_attend_tokens_reference_np(
                np.asarray(q_tok.astype(mx.float32)),
                np.asarray(k_dyn.astype(mx.float32)),
                np.asarray(v_dyn.astype(mx.float32)),
                tidx_np,
                tok_np,
                scale=scale,
                kv_len=kvl_tok,
                quantized=False,
            )
            got_tok_np = np.asarray(got_tok.astype(mx.float32))
            got_zero_np = np.asarray(got_tok_zero.astype(mx.float32))
            got_simd_np = np.asarray(got_tok_3d.astype(mx.float32))
            cos_t, rmse_t, mabs_t = _cosine_metrics(got_tok_np, ref_tok)
            cos_ts, _, _ = _cosine_metrics(got_tok_np, got_simd_np)
            zero_row_ok = (m_tok < 4) or bool(np.all(got_tok_np[:, :, m_tok - 1, :] == 0.0))
            zero_kv_ok = bool(np.all(got_zero_np == 0.0))
            ok_t = cos_t >= min_cos and cos_ts >= 0.9999 and zero_row_ok and zero_kv_ok and tok_traces == 1
            results.append(
                {
                    "case": "sparse_tokens_per_row",
                    "D": d,
                    "T": kvl_tok,
                    "M": m_tok,
                    "k_sel": k_sel,
                    "cos": cos_t,
                    "cos_mpp_vs_simd": cos_ts,
                    "rmse": rmse_t,
                    "max_abs": mabs_t,
                    "ok": ok_t,
                }
            )
            print(
                f"[{'PASS' if ok_t else 'FAIL'}] tok_attend D={d:3d} K={k_sel:3d} M={m_tok:2d}  "
                f"cos={cos_t:.6f}  mpp_vs_simd={cos_ts:.6f}"
            )
            if not ok_t:
                failures.append(f"tok_attend D={d} K={k_sel} M={m_tok} cos={cos_t:.6f} simd={cos_ts:.6f}")

        mx.clear_cache()

    payload = {
        "mode": "gpu_parity",
        "thermal_end": _read_thermal_pressure(),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "failed": len(failures),
        "rows": results,
    }
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved parity JSON -> {out_p}")

    print(f"Summary: {payload['passed']}/{payload['total']} passed, {len(failures)} failed.")
    return 0 if not failures else 1


def _time_10l_banked(fn, n_banks: int, *, warmup: int, iters: int) -> float:
    """Return median milliseconds per 10-layer attention pass."""
    for w in range(warmup):
        outs = fn(w % n_banks)
        mx.eval(*outs)
    times_ms: list[float] = []
    for it in range(iters):
        b = it % n_banks
        t0 = time.perf_counter()
        outs = fn(b)
        mx.eval(*outs)
        times_ms.append((time.perf_counter() - t0) * 1e3)
    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def run_gpu_bench(
    *,
    lengths: tuple[int, ...] = (2048, 4096, 12288, 16384, 32768, 65536),
    ms: tuple[int, ...] = (4, 8, 12, 16),
    warmup: int = 3,
    iters: int = 10,
    peak_gbps: float = 540.0,
    json_out: str | None = None,
) -> int:
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(20261207)
    layers = 10
    hq, hkv, d = 16, 2, 256
    scale = 1.0 / math.sqrt(float(d))
    sparse_tokens = 2048
    sparse_block_size = 4
    sparse_blocks = sparse_tokens // sparse_block_size

    thermal_start = _read_thermal_pressure()
    print(
        f"=== 10L Qwen4-35B-A3B Attention Bench (Hq={hq}, Hkv={hkv}, D={d}, "
        f"thermal_start={thermal_start}) ==="
    )
    rows: list[dict[str, Any]] = []

    for t_len in lengths:
        bf16_10l_bytes = layers * 2 * hkv * t_len * d * 2
        i8_10l_bytes = layers * 2 * hkv * t_len * (d + 4)
        sp_10l_bytes = layers * 2 * hkv * min(t_len, sparse_tokens) * (d + 4)
        # Keep >= 256 MiB total BF16 KV resident across banks to bust SLC.
        n_banks = max(1, min(8, (256 * 1024 * 1024 + bf16_10l_bytes - 1) // bf16_10l_bytes))

        # Allocate BF16 banks
        k_bf16 = [
            [mx.random.normal((1, hkv, t_len, d), dtype=mx.bfloat16) for _ in range(layers)]
            for _ in range(n_banks)
        ]
        v_bf16 = [
            [mx.random.normal((1, hkv, t_len, d), dtype=mx.bfloat16) for _ in range(layers)]
            for _ in range(n_banks)
        ]
        for b in range(n_banks):
            mx.eval(*k_bf16[b], *v_bf16[b])

        # Quantize into INT8 banks
        k_i8: list[list[mx.array]] = []
        k_sc: list[list[mx.array]] = []
        v_i8: list[list[mx.array]] = []
        v_sc: list[list[mx.array]] = []
        for b in range(n_banks):
            bk, bks, bv, bvs = [], [], [], []
            for ly in range(layers):
                qi, qs, vi, vs = kva.quantize_kv_sym_int8(k_bf16[b][ly], v_bf16[b][ly])
                bk.append(qi)
                bks.append(qs)
                bv.append(vi)
                bvs.append(vs)
            mx.eval(*bk, *bks, *bv, *bvs)
            k_i8.append(bk)
            k_sc.append(bks)
            v_i8.append(bv)
            v_sc.append(bvs)

        has_sparse = t_len > sparse_tokens
        bids_mx = None
        if has_sparse:
            max_blk = t_len // sparse_block_size
            chosen = np.sort(rng.choice(max_blk, size=sparse_blocks, replace=False)).astype(np.int32)
            bids_mx = mx.array(chosen, dtype=mx.int32)
            mx.eval(bids_mx)

        for m in ms:
            qs = [mx.random.normal((1, hq, m, d), dtype=mx.bfloat16) for _ in range(layers)]
            pad_m = (16 - m) % 16
            if pad_m > 0:
                pad_z = mx.zeros((1, hq, pad_m, d), dtype=mx.bfloat16)
                qs_pad = [mx.concatenate([pad_z, q], axis=2) for q in qs]
            else:
                qs_pad = qs
            mx.eval(*qs, *qs_pad)

            def _run_stock(bi: int) -> list[mx.array]:
                return [
                    mx.fast.scaled_dot_product_attention(
                        qs[ly], k_bf16[bi][ly], v_bf16[bi][ly], scale=scale, mask="causal"
                    )
                    for ly in range(layers)
                ]

            def _run_lpad16(bi: int) -> list[mx.array]:
                return [
                    mx.fast.scaled_dot_product_attention(
                        qs_pad[ly], k_bf16[bi][ly], v_bf16[bi][ly], scale=scale, mask="causal"
                    )[:, :, pad_m:, :]
                    for ly in range(layers)
                ]

            def _run_i8_dense(bi: int) -> list[mx.array]:
                return [
                    kva.kv_int8_nax_attend(
                        qs[ly],
                        k_i8[bi][ly],
                        k_sc[bi][ly],
                        v_i8[bi][ly],
                        v_sc[bi][ly],
                        scale=scale,
                        causal=True,
                    )
                    for ly in range(layers)
                ]

            ms_stock = _time_10l_banked(_run_stock, n_banks, warmup=warmup, iters=iters)
            ms_lpad = _time_10l_banked(_run_lpad16, n_banks, warmup=warmup, iters=iters)
            ms_i8 = _time_10l_banked(_run_i8_dense, n_banks, warmup=warmup, iters=iters)

            gbps_stock = (bf16_10l_bytes / 1e9) / (ms_stock / 1e3)
            gbps_lpad = (bf16_10l_bytes / 1e9) / (ms_lpad / 1e3)
            gbps_i8 = (i8_10l_bytes / 1e9) / (ms_i8 / 1e3)
            best_bf16 = min(ms_stock, ms_lpad)

            ms_sp = None
            gbps_sp = None
            if has_sparse and bids_mx is not None:
                def _run_i8_sparse(bi: int) -> list[mx.array]:
                    return [
                        kva.kv_int8_nax_attend(
                            qs[ly],
                            k_i8[bi][ly],
                            k_sc[bi][ly],
                            v_i8[bi][ly],
                            v_sc[bi][ly],
                            scale=scale,
                            causal=True,
                            block_ids=bids_mx,
                            block_size=sparse_block_size,
                        )
                        for ly in range(layers)
                    ]

                ms_sp = _time_10l_banked(_run_i8_sparse, n_banks, warmup=warmup, iters=iters)
                gbps_sp = (sp_10l_bytes / 1e9) / (ms_sp / 1e3)

            entry = {
                "T": t_len,
                "M": m,
                "banks": n_banks,
                "stock_bf16_ms": round(ms_stock, 4),
                "stock_bf16_gbps": round(gbps_stock, 1),
                "stock_bf16_pct_peak": round(100.0 * gbps_stock / peak_gbps, 1),
                "lpad16_bf16_ms": round(ms_lpad, 4),
                "lpad16_bf16_gbps": round(gbps_lpad, 1),
                "lpad16_bf16_pct_peak": round(100.0 * gbps_lpad / peak_gbps, 1),
                "int8_dense_ms": round(ms_i8, 4),
                "int8_dense_gbps": round(gbps_i8, 1),
                "int8_dense_pct_peak": round(100.0 * gbps_i8 / peak_gbps, 1),
                "speedup_vs_stock": round(ms_stock / ms_i8, 2),
                "speedup_vs_best_bf16": round(best_bf16 / ms_i8, 2),
                "int8_sparse2k_ms": None if ms_sp is None else round(ms_sp, 4),
                "int8_sparse2k_gbps": None if gbps_sp is None else round(gbps_sp, 1),
                "int8_sparse2k_pct_peak": None if gbps_sp is None else round(100.0 * gbps_sp / peak_gbps, 1),
                "sparse2k_speedup_vs_best_bf16": None if ms_sp is None else round(best_bf16 / ms_sp, 2),
            }
            rows.append(entry)
            sp_str = (
                f" | sp2K={ms_sp:6.3f}ms ({gbps_sp:5.1f} GB/s, {100.0 * gbps_sp / peak_gbps:4.1f}%, {best_bf16 / ms_sp:5.2f}x)"
                if ms_sp is not None and gbps_sp is not None
                else ""
            )
            print(
                f"T={t_len:5d} M={m:2d} (b={n_banks}) | "
                f"bf16={ms_stock:6.3f}ms ({gbps_stock:5.1f} GB/s) | "
                f"lp16={ms_lpad:6.3f}ms ({gbps_lpad:5.1f} GB/s) | "
                f"i8={ms_i8:6.3f}ms ({gbps_i8:5.1f} GB/s, {100.0 * gbps_i8 / peak_gbps:4.1f}%, "
                f"{ms_stock / ms_i8:4.2f}x stk, {best_bf16 / ms_i8:4.2f}x best)"
                f"{sp_str}"
            )

        del k_bf16, v_bf16, k_i8, k_sc, v_i8, v_sc, bids_mx
        mx.clear_cache()

    thermal_end = _read_thermal_pressure()
    payload = {
        "mode": "gpu_bench",
        "layers": layers,
        "hq": hq,
        "hkv": hkv,
        "head_dim": d,
        "peak_gbps_ref": peak_gbps,
        "warmup": warmup,
        "iters": iters,
        "thermal_start": thermal_start,
        "thermal_end": thermal_end,
        "rows": rows,
    }
    out_path = (
        Path(json_out)
        if json_out
        else (_REPO_ROOT / "outputs" / "v3-nax-m16-20261207" / "kv_int8_nax_bench.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved bench JSON (thermal_end={thermal_end}) -> {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-parity", action="store_true", help="Run GPU parity suite")
    parser.add_argument("--gpu-bench", action="store_true", help="Run 10L GPU bandwidth benchmark")
    parser.add_argument("--lengths", default="2048,4096,12288,16384,32768,65536")
    parser.add_argument("--ms", default="4,8,12,16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    if not args.gpu_parity and not args.gpu_bench:
        parser.print_help()
        return 2

    rc = 0
    if args.gpu_parity:
        rc |= run_gpu_parity(json_out=args.json_out if not args.gpu_bench else None)
    if args.gpu_bench:
        lens = tuple(int(x) for x in args.lengths.split(",") if x.strip())
        ms = tuple(int(x) for x in args.ms.split(",") if x.strip())
        rc |= run_gpu_bench(
            lengths=lens,
            ms=ms,
            warmup=args.warmup,
            iters=args.iters,
            json_out=args.json_out,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
