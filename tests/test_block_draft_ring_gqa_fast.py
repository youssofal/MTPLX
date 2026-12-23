# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests, offline Metal 3.1/4.0 compile gates, and GPU CLI for
Split-KV FlashAttention in ``mtplx.block_draft.kernels.ring_gqa_attention``.

Under ``pytest -m "not gpu"``, strictly zero GPU / Metal execution occurs
(``mx.set_default_device(mx.cpu)`` is set immediately after importing
``mlx.core``). Offline compilation invokes ``xcrun -sdk macosx metal`` via
stdin to ``/dev/null`` (zero temp files) on both ``-std=metal3.1`` and
``-std=metal4.0`` with ``-Wall -Wextra -Werror``.

Manual GPU CLI modes (run by Lead under ``~/.mtplx/locks/gpu-model.lock``):
  - ``python tests/test_block_draft_ring_gqa_fast.py --gpu-parity``
  - ``python tests/test_block_draft_ring_gqa_fast.py --gpu-bench [--json-out PATH]``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import math
import os
from pathlib import Path
import re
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

from mtplx.block_draft import kernels as bdk

_REPO_ROOT = Path(__file__).resolve().parents[1]
_KERNEL_PATH = _REPO_ROOT / "mtplx" / "block_draft" / "kernels.py"
_TEST_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Offline Metal template compilation helper (mirrors MLX metal_kernel ABI)
# ---------------------------------------------------------------------------


def _wrap_offline_metal(spec: bdk.RingGqaKernelSpec) -> str:
    """Wrap ``RingGqaKernelSpec`` with MLX's exact template kernel ABI."""
    tpl_decl = ", ".join(f"{kind} {name}" for kind, name in spec.template_params)
    tpl_args = ", ".join(spec.template_args)

    params: list[str] = []
    buf_idx = 0
    for name, ctype in spec.input_params:
        params.append(f"    const device {ctype}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1
    for name, ctype in spec.output_params:
        params.append(f"    device {ctype}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1

    builtins = (
        (
            "threadgroup_position_in_grid",
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        ),
        (
            "thread_position_in_threadgroup",
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        ),
        (
            "simdgroup_index_in_threadgroup",
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        ),
        (
            "thread_index_in_simdgroup",
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ),
    )
    for token, decl in builtins:
        if token in spec.source:
            params.append(f"    {decl}")

    t_concrete = spec.template_args[0]
    inst_params: list[str] = []
    buf_idx = 0
    for name, ctype in spec.input_params:
        ct = t_concrete if ctype == "T" else ctype
        inst_params.append(f"    const device {ct}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1
    for name, ctype in spec.output_params:
        ct = t_concrete if ctype == "T" else ctype
        inst_params.append(f"    device {ct}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1
    for token, decl in builtins:
        if token in spec.source:
            inst_params.append(f"    {decl}")

    sig = ",\n".join(params)
    inst_sig = ",\n".join(inst_params)
    return (
        f"{spec.header}\n"
        f"template <{tpl_decl}>\n"
        f"[[kernel]] void {spec.name}_impl(\n"
        f"{sig}\n"
        ") {\n"
        f"{spec.source}\n"
        "}\n"
        f'template [[host_name("{spec.name}")]] [[kernel]] void {spec.name}_impl<{tpl_args}>(\n'
        f"{inst_sig}\n"
        ");\n"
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
            "-Wextra",
            "-Werror",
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


def _emit_metal_air(source: str, std: str) -> tuple[bool, str, str]:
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
        timeout=60,
        check=False,
    )
    return proc.returncode == 0, proc.stdout, proc.stderr.strip()


def _extract_brace_block(source: str, marker: str, *, start_at: int = 0) -> str:
    idx = source.find(marker, start_at)
    assert idx >= 0, f"Marker not found: {marker!r}"
    brace_start = source.find("{", idx)
    depth = 0
    for pos in range(brace_start, len(source)):
        ch = source[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[brace_start + 1 : pos]
    raise AssertionError(f"Unmatched brace after {marker!r}")


# ---------------------------------------------------------------------------
# Pure-NumPy reference & algorithmic mirror (for CPU unit tests & GPU parity)
# ---------------------------------------------------------------------------


def _to_bf16_f32(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = (u + bias) & np.uint32(0xFFFF0000)
    qnan = (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000)
    return np.where(is_nan, qnan, rounded).astype(np.uint32).view(np.float32)


def _round_dtype_f32(x: np.ndarray, is_bf16: bool) -> np.ndarray:
    if is_bf16:
        return _to_bf16_f32(x)
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def _ref_ring_gqa_fp64(
    q: np.ndarray,
    ring_k: np.ndarray,
    ring_v: np.ndarray,
    block_k: np.ndarray,
    block_v: np.ndarray,
    ring_start: int,
    ring_end: int,
    pos: int,
    *,
    window: int | None,
    causal: bool,
    scale: float | None = None,
) -> np.ndarray:
    """Exact FP64 reference matching ``ring_gqa_attention`` semantics.

    Input shapes:
      - q: [1, M, Hq, D]
      - ring_k, ring_v: [1, Hkv, ring_cap, D]
      - block_k, block_v: [1, M, Hkv, D]
    Output shape: [1, M, Hq * D] float64.
    """
    _, m_rows, hq, d = q.shape
    _, hkv, cap, _ = ring_k.shape
    gqa = hq // hkv
    eff_scale = (d**-0.5) if scale is None else float(scale)

    qf = q[0].astype(np.float64)
    rkf = ring_k[0].astype(np.float64)
    rvf = ring_v[0].astype(np.float64)
    bkf = block_k[0].astype(np.float64)
    bvf = block_v[0].astype(np.float64)

    n_ctx = max(0, int(ring_end) - int(ring_start))
    ctx_pos = np.arange(ring_start, ring_start + n_ctx, dtype=np.int64)
    ctx_slots = np.mod(ctx_pos, cap)

    out = np.zeros((1, m_rows, hq * d), dtype=np.float64)
    win = 0 if window is None else int(window)

    for qr in range(m_rows):
        qpos = int(pos) + qr
        ring_vis = np.ones(n_ctx, dtype=bool)
        if win > 0 and n_ctx > 0:
            ring_vis = (qpos - ctx_pos) < win
        b_lim = (qr + 1) if causal else m_rows
        vis_slots = ctx_slots[ring_vis]
        for h in range(hq):
            kh = h // gqa
            parts_k = []
            parts_v = []
            if vis_slots.size > 0:
                parts_k.append(rkf[kh, vis_slots, :])
                parts_v.append(rvf[kh, vis_slots, :])
            if b_lim > 0:
                parts_k.append(bkf[:b_lim, kh, :])
                parts_v.append(bvf[:b_lim, kh, :])
            if not parts_k:
                continue
            k_all = np.concatenate(parts_k, axis=0)
            v_all = np.concatenate(parts_v, axis=0)
            sc = (qf[qr, h] @ k_all.T) * eff_scale
            if np.any(np.isnan(sc)) or np.any(np.isinf(sc)):
                out[0, qr, h * d : (h + 1) * d] = np.nan
                continue
            smax = np.max(sc)
            w = np.exp(sc - smax)
            wsum = np.sum(w)
            out[0, qr, h * d : (h + 1) * d] = (w / wsum) @ v_all
    return out


def _mirror_split_kv_np(
    q: np.ndarray,
    ring_k: np.ndarray,
    ring_v: np.ndarray,
    block_k: np.ndarray,
    block_v: np.ndarray,
    ring_start: int,
    ring_end: int,
    pos: int,
    *,
    window: int | None,
    causal: bool,
    is_bf16: bool,
    use_mpp: bool,
    scale: float | None = None,
) -> np.ndarray:
    """Bit-faithful NumPy mirror of the Split-KV Metal algorithm."""
    _, bsz, hq, d = q.shape
    _, hkv, cap, _ = ring_k.shape
    gqa = hq // hkv
    fused_m = bsz * gqa
    bm = bdk.select_ring_gqa_bm(fused_m)
    rt = (fused_m + bm - 1) // bm
    ns = bdk.choose_ring_gqa_splits(cap, window, bsz, hkv, rt)
    win = 0 if window is None else int(window)
    eff_scale = (d**-0.5) if scale is None else float(scale)
    scale_log2e = np.float32(eff_scale * 1.4426950408889634)

    qf = _round_dtype_f32(q[0], is_bf16)
    rkf = _round_dtype_f32(ring_k[0], is_bf16)
    rvf = _round_dtype_f32(ring_v[0], is_bf16)
    bkf = _round_dtype_f32(block_k[0], is_bf16)
    bvf = _round_dtype_f32(block_v[0], is_bf16)

    part_o = np.zeros((hkv, fused_m, ns, d), dtype=np.float32)
    part_m = np.full((hkv, fused_m, ns), np.float32(-1.0e38), dtype=np.float32)
    part_l = np.zeros((hkv, fused_m, ns), dtype=np.float32)

    for kh in range(hkv):
        for rti in range(rt):
            m_tile = rti * bm
            m_valid = min(bm, fused_m - m_tile)
            tile_q_min = m_tile // gqa
            tile_win_start = ring_start
            if win > 0:
                tile_win_start = max(tile_win_start, (pos + tile_q_min) - win + 1)
            n_ring = max(0, ring_end - tile_win_start)
            total_keys = n_ring + bsz
            total_tiles = (total_keys + 31) // 32
            for sp in range(ns):
                tile_lo = (sp * total_tiles) // ns
                tile_hi = ((sp + 1) * total_tiles) // ns
                if tile_lo >= tile_hi:
                    continue
                for r in range(m_valid):
                    gr = m_tile + r
                    qr = gr // gqa
                    gh = gr - qr * gqa
                    qh = kh * gqa + gh
                    my_win_off = 0
                    if win > 0 and n_ring > 0:
                        ws = max(ring_start, (pos + qr) - win + 1)
                        wc = min(ring_end, ws)
                        my_win_off = max(0, wc - tile_win_start)
                    my_c_hi = n_ring + ((qr + 1) if causal else bsz)
                    my_m = np.float32(-3.402823466e38)
                    my_l = np.float32(0.0)
                    my_nan = False
                    acc = np.zeros(d, dtype=np.float32)
                    for ti in range(tile_lo, tile_hi):
                        t0 = ti * 32
                        kt = np.zeros((32, d), dtype=np.float32)
                        vt = np.zeros((32, d), dtype=np.float32)
                        for tok in range(32):
                            c = t0 + tok
                            if c < n_ring:
                                sl = (tile_win_start + c) % cap
                                kt[tok] = rkf[kh, sl]
                                vt[tok] = rvf[kh, sl]
                            elif c < total_keys:
                                b = c - n_ring
                                kt[tok] = bkf[b, kh]
                                vt[tok] = bvf[b, kh]
                        scores = (qf[qr, qh] @ kt.T).astype(np.float32) * scale_log2e
                        cs = np.arange(t0, t0 + 32)
                        vis = (cs >= my_win_off) & (cs < my_c_hi)
                        if not np.any(vis):
                            continue
                        if my_nan or np.any(np.isnan(scores[vis])):
                            my_nan = True
                            continue
                        tmax = np.float32(np.max(scores[vis]))
                        if not np.isfinite(tmax):
                            my_nan = True
                            continue
                        alpha = np.float32(1.0)
                        if my_l == np.float32(0.0):
                            my_m = tmax
                        elif float(tmax - my_m) > bdk.RING_GQA_LAZY_RESCALE_LOG2_DELTA:
                            md = np.float32(my_m - tmax)
                            alpha = np.float32(np.exp2(md)) if float(md) > -126.0 else np.float32(0.0)
                            my_m = tmax
                        diff = scores - my_m
                        safe_diff = np.where(vis & (diff > np.float32(-126.0)), diff, np.float32(-126.0))
                        p_raw = np.where(
                            vis & (diff > np.float32(-126.0)),
                            np.exp2(safe_diff),
                            np.float32(0.0),
                        ).astype(np.float32)
                        pq = _round_dtype_f32(p_raw, is_bf16) if use_mpp else p_raw
                        my_l = np.float32(alpha * my_l + np.sum(pq, dtype=np.float32))
                        acc = (acc * alpha + (pq @ vt).astype(np.float32)).astype(np.float32)
                    if my_nan:
                        part_m[kh, gr, sp] = np.float32(np.nan)
                        part_l[kh, gr, sp] = np.float32(np.nan)
                    elif my_l > np.float32(0.0):
                        part_m[kh, gr, sp] = my_m
                        part_l[kh, gr, sp] = my_l
                        part_o[kh, gr, sp] = acc

    out = np.zeros((1, bsz, hq * d), dtype=np.float32)
    for kh in range(hkv):
        for r in range(fused_m):
            qr = r // gqa
            gh = r - qr * gqa
            qh = kh * gqa + gh
            ms = part_m[kh, r]
            ls = part_l[kh, r]
            if np.any(np.isnan(ms)) or np.any(np.isnan(ls)):
                out[0, qr, qh * d : (qh + 1) * d] = np.nan
                continue
            has = ls > np.float32(0.0)
            if not np.any(has):
                continue
            gmax = np.float32(np.max(ms[has]))
            diff = ms - gmax
            safe = np.where(has & (diff > np.float32(-126.0)), diff, np.float32(-126.0))
            ws = np.where(
                has & (diff > np.float32(-126.0)), np.exp2(safe), np.float32(0.0)
            ).astype(np.float32)
            tot_l = np.float32(np.sum(ws * ls, dtype=np.float32))
            if tot_l > np.float32(0.0):
                acc = np.zeros(d, dtype=np.float32)
                for sp in range(ns):
                    if ws[sp] != np.float32(0.0):
                        acc = (acc + ws[sp] * part_o[kh, r, sp]).astype(np.float32)
                out[0, qr, qh * d : (qh + 1) * d] = _round_dtype_f32(
                    acc * np.float32(1.0 / tot_l), is_bf16
                )
    return out


def _cosine_metrics(got: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    g = got.astype(np.float64).reshape(-1)
    r = ref.astype(np.float64).reshape(-1)
    diff = g - r
    denom = float(np.linalg.norm(g) * np.linalg.norm(r))
    cos = float(np.dot(g, r) / denom) if denom > 0.0 else (1.0 if np.allclose(g, r) else 0.0)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    return cos, rmse, max_abs


# ---------------------------------------------------------------------------
# 1. Pure CPU Geometry, SRAM, Thread Ceiling & Contract Tests
# ---------------------------------------------------------------------------


def test_geometry_sram_and_thread_ceilings() -> None:
    assert mx.default_device() == mx.cpu

    # Exact BM tile selection
    for fm in (1, 4, 8, 16, 24, 32):
        assert bdk.select_ring_gqa_bm(fm) == 32
    for fm in (33, 48, 64, 96, 128, 256):
        assert bdk.select_ring_gqa_bm(fm) == 64

    # Exact threadgroup memory bytes (strictly <= 28 KiB and 16-byte aligned)
    assert bdk.ring_gqa_split_tg_bytes(32, use_mpp=True) == 20_992
    assert bdk.ring_gqa_split_tg_bytes(64, use_mpp=True) == 25_600
    assert bdk.ring_gqa_split_tg_bytes(32, use_mpp=False) == 16_384
    assert bdk.ring_gqa_split_tg_bytes(64, use_mpp=False) == 16_384
    assert bdk.ring_gqa_combine_tg_bytes() == 144

    for bm in (32, 64):
        for use_mpp in (True, False):
            tb = bdk.ring_gqa_split_tg_bytes(bm, use_mpp=use_mpp)
            assert tb % 16 == 0
            assert tb <= bdk.RING_GQA_MAX_TG_BYTES
        th = bdk.ring_gqa_split_threads(bm)
        assert th <= 256 < bdk.RING_GQA_M1_MAX_THREADS
    assert bdk.RING_GQA_HEAD_DIM <= 256 < bdk.RING_GQA_M1_MAX_THREADS

    # Qwen4-35B-A3B DFlash2 shapes: Hq=16, Hkv=2, gqa=8, D=128, ring_cap=2056, window=2048
    expected_geom = {
        1: (32, 1, 32, 64),
        4: (32, 1, 32, 64),
        6: (64, 1, 32, 64),
        8: (64, 1, 32, 64),
        12: (64, 2, 20, 80),
        16: (64, 2, 20, 80),
    }
    for m, (exp_bm, exp_rt, exp_ns, exp_tgs) in expected_geom.items():
        g = bdk.ring_gqa_dispatch_geometry(
            block_size=m,
            num_heads=16,
            num_kv_heads=2,
            ring_cap=2056,
            window=2048,
        )
        assert (g["bm"], g["row_tiles"], g["n_splits"], g["pass1_total_tgs"]) == (
            exp_bm,
            exp_rt,
            exp_ns,
            exp_tgs,
        )
        assert 64 <= g["pass1_total_tgs"] <= 128
        assert g["uses_combine"] is True
        assert g["dispatches"] == 2
        assert g["barriers_per_kv_tile"] == 2
        assert g["pass1_tg_bytes"] <= bdk.RING_GQA_MAX_TG_BYTES

    # Small rings bypass combine cleanly (single dispatch)
    for cap, win in ((16, 16), (32, 24), (64, 48)):
        gs = bdk.ring_gqa_dispatch_geometry(
            block_size=8,
            num_heads=16,
            num_kv_heads=2,
            ring_cap=cap,
            window=win,
        )
        assert gs["n_splits"] == 1
        assert gs["uses_combine"] is False
        assert gs["dispatches"] == 1
        assert gs["part_o_bytes_f32"] == 0

    # Validation errors on bad geometry
    with pytest.raises(ValueError):
        bdk.select_ring_gqa_bm(0)
    with pytest.raises(ValueError):
        bdk.ring_gqa_split_threads(48)
    with pytest.raises(ValueError):
        bdk.ring_gqa_split_tg_bytes(16, use_mpp=True)
    with pytest.raises(ValueError):
        bdk.choose_ring_gqa_splits(2056, 2048, 4, 2, 1, num_splits=33)
    with pytest.raises(ValueError):
        bdk.ring_gqa_dispatch_geometry(
            block_size=4, num_heads=16, num_kv_heads=2, ring_cap=2056, head_dim=64
        )


def test_env_kill_switch_and_signature_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(bdk.ENV_RING_GQA_SPLIT, raising=False)
    assert bdk.ring_gqa_split_enabled() is True
    for on_val in ("1", "true", "ON", "yes"):
        monkeypatch.setenv(bdk.ENV_RING_GQA_SPLIT, on_val)
        assert bdk.ring_gqa_split_enabled() is True
    for off_val in ("0", "false", "OFF", "no", "disabled"):
        monkeypatch.setenv(bdk.ENV_RING_GQA_SPLIT, off_val)
        assert bdk.ring_gqa_split_enabled() is False

    # Preserve exact ring_gqa_attention signature
    sig = inspect.signature(bdk.ring_gqa_attention)
    assert list(sig.parameters.keys()) == [
        "q",
        "ring_k",
        "ring_v",
        "block_k",
        "block_v",
        "ring_start",
        "ring_end",
        "pos",
        "window",
        "causal",
        "scale",
    ]
    assert sig.parameters["window"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["causal"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["scale"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["scale"].default is None

    # Zero host .item() calls in Split-KV dispatch or ring_gqa_attention (mx.compile safe)
    src_attn = inspect.getsource(bdk.ring_gqa_attention)
    src_disp = inspect.getsource(bdk._ring_gqa_split_dispatch)
    assert ".item(" not in src_attn
    assert ".item(" not in src_disp

    # Exactly 2 threadgroup_barriers per KV tile in both MPP and SIMD branches
    for bm in (32, 64):
        for split_out in (True, False):
            metal_src = bdk._build_ring_gqa_split_source("1.275179923e-01f", bm=bm, split_out=split_out)
            else_idx = metal_src.find("\n#else\n")
            assert else_idx > 0
            mpp_loop = _extract_brace_block(
                metal_src[:else_idx], "for (uint32_t ti = tile_lo; ti < tile_hi; ++ti)"
            )
            simd_loop = _extract_brace_block(
                metal_src[else_idx:], "for (uint32_t ti = tile_lo; ti < tile_hi; ++ti)"
            )
            assert mpp_loop.count("threadgroup_barrier(") == 2
            assert simd_loop.count("threadgroup_barrier(") == 2


def test_algorithmic_mirror_wrap_window_empty_and_nan() -> None:
    """Verify Split-KV interval math, wraparound, lazy rescale, and NaN edges on CPU."""
    rng = np.random.default_rng(20261207)
    cases = [
        # (M, Hq, Hkv, cap, r_start, r_end, pos, window, causal, is_bf16)
        (4, 16, 2, 2056, 0, 0, 0, 2048, True, True),         # empty ring
        (4, 16, 2, 2056, 0, 0, 0, 2048, False, False),       # empty ring bidirectional
        (4, 16, 2, 2056, 0, 17, 17, 2048, True, True),       # partial ring < BN
        (8, 16, 2, 2056, 0, 100, 100, 2048, True, False),    # partial ring
        (8, 16, 2, 128, 90, 210, 210, 64, True, True),       # wrapped ring + window
        (12, 16, 2, 128, 50, 60, 118, 64, True, True),       # window excludes ring for partial q_rows
        (8, 16, 2, 128, 0, 20, 200, 64, True, False),        # window excludes ring for ALL q_rows
        (4, 16, 2, 16, 10, 24, 24, None, False, True),       # tiny ring_cap < 32 wrap
        (8, 12, 2, 96, 70, 150, 150, 48, True, True),        # non-power-of-two gqa=6
        (4, 16, 2, 256, 200, 450, 450, 200, False, True),    # wrapped multi-split
    ]
    for m, hq, hkv, cap, rs, re_pos, pos, win, ca, is_bf16 in cases:
        q = _round_dtype_f32(rng.normal(0.0, 0.8, size=(1, m, hq, 128)), is_bf16)
        rk = _round_dtype_f32(rng.normal(0.0, 0.8, size=(1, hkv, cap, 128)), is_bf16)
        rv = _round_dtype_f32(rng.normal(0.0, 0.8, size=(1, hkv, cap, 128)), is_bf16)
        bk = _round_dtype_f32(rng.normal(0.0, 0.8, size=(1, m, hkv, 128)), is_bf16)
        bv = _round_dtype_f32(rng.normal(0.0, 0.8, size=(1, m, hkv, 128)), is_bf16)
        ref = _ref_ring_gqa_fp64(q, rk, rv, bk, bv, rs, re_pos, pos, window=win, causal=ca)
        for use_mpp in (True, False):
            got = _mirror_split_kv_np(
                q, rk, rv, bk, bv, rs, re_pos, pos, window=win, causal=ca, is_bf16=is_bf16, use_mpp=use_mpp
            )
            cos, _, max_abs = _cosine_metrics(got, ref)
            assert cos >= 0.9999, f"case={(m, cap, rs, re_pos, win, ca, is_bf16, use_mpp)} cos={cos}"
            limit = 2e-2 if is_bf16 else 5e-3
            assert max_abs <= limit, (
                f"case={(m, cap, rs, re_pos, win, ca, is_bf16, use_mpp)} max_abs={max_abs}"
            )

    # NaN in expired ring slot / future causal key must NOT poison earlier rows
    q = _round_dtype_f32(rng.normal(0.0, 0.4, size=(1, 4, 16, 128)), True)
    rk = _round_dtype_f32(rng.normal(0.0, 0.4, size=(1, 2, 128, 128)), True)
    rv = _round_dtype_f32(rng.normal(0.0, 0.4, size=(1, 2, 128, 128)), True)
    bk = _round_dtype_f32(rng.normal(0.0, 0.4, size=(1, 4, 2, 128)), True)
    bv = _round_dtype_f32(rng.normal(0.0, 0.4, size=(1, 4, 2, 128)), True)
    rk[:, :, 5, :] = np.nan  # outside [10, 80) window
    bk[:, 3, :, :] = np.nan  # future causal block key for rows 0..2
    got = _mirror_split_kv_np(
        q, rk, rv, bk, bv, 10, 80, 80, window=64, causal=True, is_bf16=True, use_mpp=True
    )
    assert np.all(np.isfinite(got[0, :3, :]))
    assert np.all(np.isnan(got[0, 3, :]))


# ---------------------------------------------------------------------------
# 2. Offline Metal 3.1 & 4.0 Compile Gates (-Wall -Wextra -Werror)
# ---------------------------------------------------------------------------


def test_offline_metal31_and_metal40_compile_strict() -> None:
    """Compile every bf16/fp16 x M in (1,4,8,12,16) x causal in (0,1) spec on M3.1 and M4.0."""
    specs_mpp = bdk.ring_gqa_offline_kernel_specs(
        dtypes=(mx.bfloat16, mx.float16),
        block_sizes=(1, 4, 8, 12, 16),
        causals=(0, 1),
        windows=(2048, 0),
        use_mpp=True,
        include_direct=True,
        include_combine=True,
    )
    specs_forced_simd = bdk.ring_gqa_offline_kernel_specs(
        dtypes=(mx.bfloat16, mx.float16),
        block_sizes=(4, 8),
        causals=(0, 1),
        windows=(2048,),
        use_mpp=False,
        include_direct=True,
        include_combine=False,
    )

    jobs: list[tuple[str, str, str]] = []
    for spec in specs_mpp:
        assert spec.threads <= 256 < bdk.RING_GQA_M1_MAX_THREADS
        assert spec.tg_bytes <= bdk.RING_GQA_MAX_TG_BYTES
        wrapped = _wrap_offline_metal(spec)
        jobs.append((spec.name, "metal3.1", wrapped))
        jobs.append((spec.name, "metal4.0", wrapped))
    for spec in specs_forced_simd:
        assert spec.threads <= 256 < bdk.RING_GQA_M1_MAX_THREADS
        assert spec.tg_bytes <= bdk.RING_GQA_MAX_TG_BYTES
        jobs.append((spec.name + "_on_m4", "metal4.0", _wrap_offline_metal(spec)))

    def _run(item: tuple[str, str, str]) -> str | None:
        name, std, src = item
        ok, err = _compile_metal_stdin(src, std)
        return None if ok else f"[{std}] {name}:\n{err}"

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for res in pool.map(_run, jobs):
            if res is not None:
                failures.append(res)

    assert not failures, f"{len(failures)}/{len(jobs)} compiles failed:\n" + "\n\n".join(failures[:4])


def test_offline_metal40_emits_mpp_tensor_op_intrinsics() -> None:
    """Verify Metal 4.0 AIR emits native MPP matmul2d ops for both bf16 and fp16."""
    for dt, expected_sym in (
        (mx.bfloat16, "__tensorops_impl_matmul2d_op_run_cooperative_b16_tg_b16_f32"),
        (mx.float16, "__tensorops_impl_matmul2d_op_run_cooperative_f16_tg_f16_f32"),
    ):
        specs = bdk.ring_gqa_offline_kernel_specs(
            dtypes=(dt,),
            block_sizes=(4, 8),
            causals=(1,),
            windows=(2048,),
            use_mpp=True,
            include_direct=False,
            include_combine=False,
        )
        assert len(specs) == 2
        for spec in specs:
            ok, ir, err = _emit_metal_air(_wrap_offline_metal(spec), "metal4.0")
            assert ok, f"{spec.name} AIR emit failed:\n{err}"
            # Both QK (4 K-steps) and PV (4 D-steps) lower to register x TG MPP matmul2d
            count = ir.count(expected_sym)
            assert count >= 8, f"Expected >= 8 calls to {expected_sym} in {spec.name}, got {count}"

    # Forced SIMD path must emit zero MPP tensor ops even under -std=metal4.0
    simd_spec = bdk.ring_gqa_offline_kernel_specs(
        dtypes=(mx.bfloat16,),
        block_sizes=(8,),
        causals=(1,),
        windows=(2048,),
        use_mpp=False,
        include_direct=False,
        include_combine=False,
    )[0]
    ok, ir, err = _emit_metal_air(_wrap_offline_metal(simd_spec), "metal4.0")
    assert ok, err
    assert "__tensorops_impl_matmul2d" not in ir


# ---------------------------------------------------------------------------
# 3. Law 4 Hygiene Checks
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

    for path in (_KERNEL_PATH, _TEST_PATH):
        text = module_source(path)
        assert "\u2014" not in text, f"Forbidden em dash (U+2014) found in {path.name}"
        lower = text.lower()
        for word in forbidden:
            pattern = rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])"
            assert re.search(pattern, lower) is None, f"Forbidden identifier {word!r} in {path.name}"

    for use_mpp in (True, False):
        for spec in bdk.ring_gqa_offline_kernel_specs(
            dtypes=(mx.bfloat16,), block_sizes=(4, 8), causals=(1,), use_mpp=use_mpp
        ):
            assert "[&]" not in spec.header, f"Capture lambda in header of {spec.name}"
            assert "[&]" not in spec.source, f"Capture lambda in source of {spec.name}"


# ---------------------------------------------------------------------------
# 4. Manual GPU CLI: --gpu-parity and --gpu-bench (NOT run under pytest)
# ---------------------------------------------------------------------------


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
                sys.executable,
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


def _run_mode_attn(
    mode: str,
    q: mx.array,
    rk: mx.array,
    rv: mx.array,
    bk: mx.array,
    bv: mx.array,
    rs: mx.array,
    re_arr: mx.array,
    pos: mx.array,
    *,
    window: int | None,
    causal: bool,
) -> mx.array:
    prev_split = os.environ.get(bdk.ENV_RING_GQA_SPLIT)
    prev_fb = os.environ.get("MTPLX_FORCE_GPU_FAMILY_FALLBACK")
    try:
        if mode == "shared4":
            os.environ[bdk.ENV_RING_GQA_SPLIT] = "0"
            os.environ.pop("MTPLX_FORCE_GPU_FAMILY_FALLBACK", None)
        elif mode == "split_simd":
            os.environ[bdk.ENV_RING_GQA_SPLIT] = "1"
            os.environ["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = "1"
        elif mode == "split_mpp":
            os.environ[bdk.ENV_RING_GQA_SPLIT] = "1"
            os.environ.pop("MTPLX_FORCE_GPU_FAMILY_FALLBACK", None)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return bdk.ring_gqa_attention(
            q, rk, rv, bk, bv, rs, re_arr, pos, window=window, causal=causal
        )
    finally:
        if prev_split is None:
            os.environ.pop(bdk.ENV_RING_GQA_SPLIT, None)
        else:
            os.environ[bdk.ENV_RING_GQA_SPLIT] = prev_split
        if prev_fb is None:
            os.environ.pop("MTPLX_FORCE_GPU_FAMILY_FALLBACK", None)
        else:
            os.environ["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = prev_fb


def _run_gpu_parity() -> dict[str, Any]:
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        raise RuntimeError("--gpu-parity requires Metal GPU default device")

    from mtplx import nax_detect

    has_nax = bool(nax_detect.nax_available())
    modes = ["split_mpp", "split_simd"] if has_nax else ["split_simd"]
    print(f"[gpu-parity] nax_available={has_nax} modes={modes} thermal={_read_thermal_pressure()}")

    rng = np.random.default_rng(314159)
    # Build matrix covering: empty, partial (17, 100), full (2048), wrapped (1500..3548),
    # windows (2048, 512, None), tight window exclusion, tiny cap<32, causal T/F, bf16/fp16,
    # M in (1, 4, 6, 8, 12, 16), 0D scalar vs 1D [1] int32 tensors.
    scenarios: list[tuple[str, int, int, int, int, int | None, bool, int, int]] = [
        # (label, cap, r_start, r_end, pos, window, causal, hq, hkv)
        ("empty_0", 2056, 0, 0, 0, 2048, True, 16, 2),
        ("empty_mid_bidir", 2056, 1500, 1500, 1500, 2048, False, 16, 2),
        ("partial_17_causal", 2056, 0, 17, 17, 2048, True, 16, 2),
        ("partial_100_bidir", 2056, 0, 100, 100, 2048, False, 16, 2),
        ("full_2048_win2048_c1", 2056, 0, 2048, 2048, 2048, True, 16, 2),
        ("full_2048_win512_c1", 2056, 0, 2048, 2048, 512, True, 16, 2),
        ("full_2048_winNone_c0", 2056, 0, 2048, 2048, None, False, 16, 2),
        ("wrapped_win2048_c1", 2056, 1500, 3548, 3548, 2048, True, 16, 2),
        ("wrapped_win2048_c0", 2056, 1500, 3548, 3548, 2048, False, 16, 2),
        ("wrapped_win512_c1", 2056, 1500, 3548, 3548, 512, True, 16, 2),
        ("wrapped_winNone_c1", 2056, 1500, 3548, 3548, None, True, 16, 2),
        ("win_partial_excl", 128, 50, 60, 118, 64, True, 16, 2),
        ("win_all_excl", 128, 0, 20, 200, 64, True, 16, 2),
        ("tiny_cap16_wrap", 16, 10, 24, 24, None, True, 16, 2),
        ("gqa4_cap32_wrap", 32, 20, 44, 44, 24, True, 8, 2),
        ("gqa6_nonpow2", 128, 90, 200, 200, 64, True, 12, 2),
    ]

    block_sizes = (1, 4, 6, 8, 12, 16)
    dtypes = (mx.bfloat16, mx.float16)

    # Reuse pooled ring tensors for cap=2056 to keep parity fast
    pool_ring: dict[tuple[str, int, int], tuple[mx.array, mx.array, np.ndarray, np.ndarray]] = {}
    for dt in dtypes:
        for cap, hkv in ((2056, 2), (128, 2), (32, 2), (16, 2)):
            rk = mx.array(rng.normal(0.0, 0.4, size=(1, hkv, cap, 128)).astype(np.float32), dtype=dt)
            rv = mx.array(rng.normal(0.0, 0.4, size=(1, hkv, cap, 128)).astype(np.float32), dtype=dt)
            mx.eval(rk, rv)
            pool_ring[(str(dt), cap, hkv)] = (
                rk,
                rv,
                np.asarray(rk.astype(mx.float32)),
                np.asarray(rv.astype(mx.float32)),
            )

    worst_cos = 1.0
    worst_abs_bf16 = 0.0
    worst_abs_fp16 = 0.0
    worst_vs_s4 = 0.0
    checked = 0

    for dt in dtypes:
        is_bf16 = dt == mx.bfloat16
        dtag = "bf16" if is_bf16 else "fp16"
        for m in block_sizes:
            for label, cap, r_start, r_end, pos, win, ca, hq, hkv in scenarios:
                # Sweep all M on core 2056 scenarios; run M in (4, 8, 12) on smaller edge scenarios
                if cap != 2056 and m not in (4, 8, 12):
                    continue
                rk, rv, rk_np, rv_np = pool_ring[(str(dt), cap, hkv)]
                q = mx.array(rng.normal(0.0, 0.4, size=(1, m, hq, 128)).astype(np.float32), dtype=dt)
                bk = mx.array(rng.normal(0.0, 0.4, size=(1, m, hkv, 128)).astype(np.float32), dtype=dt)
                bv = mx.array(rng.normal(0.0, 0.4, size=(1, m, hkv, 128)).astype(np.float32), dtype=dt)
                use_0d = (checked % 5) == 0
                rs_arr = mx.array(r_start if use_0d else [r_start], dtype=mx.int32)
                re_arr = mx.array(r_end if use_0d else [r_end], dtype=mx.int32)
                pos_arr = mx.array(pos if use_0d else [pos], dtype=mx.int32)
                mx.eval(q, bk, bv, rs_arr, re_arr, pos_arr)

                ref_np = _ref_ring_gqa_fp64(
                    np.asarray(q.astype(mx.float32)),
                    rk_np,
                    rv_np,
                    np.asarray(bk.astype(mx.float32)),
                    np.asarray(bv.astype(mx.float32)),
                    r_start,
                    r_end,
                    pos,
                    window=win,
                    causal=ca,
                )
                s4 = _run_mode_attn(
                    "shared4", q, rk, rv, bk, bv, rs_arr, re_arr, pos_arr, window=win, causal=ca
                )
                mx.eval(s4)
                s4_np = np.asarray(s4.astype(mx.float32))

                for mode in modes:
                    got = _run_mode_attn(
                        mode, q, rk, rv, bk, bv, rs_arr, re_arr, pos_arr, window=win, causal=ca
                    )
                    mx.eval(got)
                    assert got.shape == (1, m, hq * 128), got.shape
                    assert got.dtype == dt, got.dtype
                    got_np = np.asarray(got.astype(mx.float32))
                    assert np.all(np.isfinite(got_np)), f"Non-finite in {mode}/{dtag}/M={m}/{label}"
                    cos, _, max_abs = _cosine_metrics(got_np, ref_np)
                    _, _, diff_s4 = _cosine_metrics(got_np, s4_np)
                    worst_cos = min(worst_cos, cos)
                    worst_vs_s4 = max(worst_vs_s4, diff_s4)
                    if is_bf16:
                        worst_abs_bf16 = max(worst_abs_bf16, max_abs)
                    else:
                        worst_abs_fp16 = max(worst_abs_fp16, max_abs)
                    assert cos >= 0.9999, f"FAIL {mode} {dtag} M={m} {label}: cos={cos}"
                    assert max_abs <= 2e-2, f"FAIL {mode} {dtag} M={m} {label}: max_abs={max_abs}"
                    if not is_bf16:
                        assert max_abs <= 5e-3, f"FAIL {mode} fp16 M={m} {label}: max_abs={max_abs}"
                    checked += 1

    # NaN isolation test on GPU
    rk_nan = np.array(pool_ring[(str(mx.bfloat16), 128, 2)][2], copy=True)
    rv_nan = np.array(pool_ring[(str(mx.bfloat16), 128, 2)][3], copy=True)
    rk_nan[:, :, 5, :] = np.nan
    q_n = mx.array(rng.normal(0.0, 0.4, size=(1, 4, 16, 128)).astype(np.float32), dtype=mx.bfloat16)
    bk_np = rng.normal(0.0, 0.4, size=(1, 4, 2, 128)).astype(np.float32)
    bk_np[:, 3, :, :] = np.nan
    bk_n = mx.array(bk_np, dtype=mx.bfloat16)
    bv_n = mx.array(rng.normal(0.0, 0.4, size=(1, 4, 2, 128)).astype(np.float32), dtype=mx.bfloat16)
    rk_m = mx.array(rk_nan, dtype=mx.bfloat16)
    rv_m = mx.array(rv_nan, dtype=mx.bfloat16)
    for mode in modes:
        got_n = _run_mode_attn(
            mode,
            q_n,
            rk_m,
            rv_m,
            bk_n,
            bv_n,
            mx.array([10], dtype=mx.int32),
            mx.array([80], dtype=mx.int32),
            mx.array([80], dtype=mx.int32),
            window=64,
            causal=True,
        )
        mx.eval(got_n)
        gn = np.asarray(got_n.astype(mx.float32))
        assert np.all(np.isfinite(gn[0, :3, :])), f"NaN leaked into rows 0..2 in {mode}"
        assert np.all(np.isnan(gn[0, 3, :])), f"NaN did not propagate to row 3 in {mode}"

    # mx.compile replay stability across advancing pos (empty -> partial -> full -> wrapped)
    @mx.compile
    def _compiled_step(
        q_c: mx.array,
        rk_c: mx.array,
        rv_c: mx.array,
        bk_c: mx.array,
        bv_c: mx.array,
        rs_c: mx.array,
        re_c: mx.array,
        pos_c: mx.array,
    ) -> mx.array:
        return bdk.ring_gqa_attention(
            q_c, rk_c, rv_c, bk_c, bv_c, rs_c, re_c, pos_c, window=2048, causal=True
        )

    rk_c, rv_c, rk_c_np, rv_c_np = pool_ring[(str(mx.bfloat16), 2056, 2)]
    q_c = mx.array(rng.normal(0.0, 0.4, size=(1, 8, 16, 128)).astype(np.float32), dtype=mx.bfloat16)
    bk_c = mx.array(rng.normal(0.0, 0.4, size=(1, 8, 2, 128)).astype(np.float32), dtype=mx.bfloat16)
    bv_c = mx.array(rng.normal(0.0, 0.4, size=(1, 8, 2, 128)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(q_c, bk_c, bv_c)
    replay_steps = [(0, 0, 0), (0, 17, 17), (0, 100, 100), (0, 2048, 2048), (1500, 3548, 3548)]
    for rs_v, re_v, p_v in replay_steps:
        out_c = _compiled_step(
            q_c,
            rk_c,
            rv_c,
            bk_c,
            bv_c,
            mx.array([rs_v], dtype=mx.int32),
            mx.array([re_v], dtype=mx.int32),
            mx.array([p_v], dtype=mx.int32),
        )
        mx.eval(out_c)
        ref_c = _ref_ring_gqa_fp64(
            np.asarray(q_c.astype(mx.float32)),
            rk_c_np,
            rv_c_np,
            np.asarray(bk_c.astype(mx.float32)),
            np.asarray(bv_c.astype(mx.float32)),
            rs_v,
            re_v,
            p_v,
            window=2048,
            causal=True,
        )
        cos_c, _, abs_c = _cosine_metrics(np.asarray(out_c.astype(mx.float32)), ref_c)
        assert cos_c >= 0.9999 and abs_c <= 2e-2, f"compile step {(rs_v, re_v, p_v)}: {cos_c}, {abs_c}"

    mx.clear_cache()
    summary = {
        "checked_cells": checked,
        "modes": modes,
        "worst_cos": worst_cos,
        "worst_max_abs_bf16": worst_abs_bf16,
        "worst_max_abs_fp16": worst_abs_fp16,
        "worst_diff_vs_shared4": worst_vs_s4,
        "compile_replay_steps": len(replay_steps),
        "status": "PASS",
    }
    print(f"[gpu-parity] PASS: {json.dumps(summary)}")
    return summary


def _run_gpu_bench(iters: int, warmup: int) -> dict[str, Any]:
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        raise RuntimeError("--gpu-bench requires Metal GPU default device")

    from mtplx import nax_detect

    has_nax = bool(nax_detect.nax_available())
    arms = ["shared4", "split_simd", "split_mpp"] if has_nax else ["shared4", "split_simd"]
    therm_start = _read_thermal_pressure()
    print(
        f"[gpu-bench] 5-layer Qwen4-35B-A3B DFlash2 (Hq=16, Hkv=2, D=128, cap=2056, win=2048, causal=1) "
        f"iters={iters} warmup={warmup} thermal_start={therm_start}"
    )

    n_layers = 5
    hq, hkv, d, cap, win = 16, 2, 128, 2056, 2048
    kv_bytes_5l = n_layers * hkv * win * d * 2 * 2  # K + V, 2 bytes each (~10.49 MB)
    rng = np.random.default_rng(271828)
    rs = mx.array([1500], dtype=mx.int32)
    re_arr = mx.array([3548], dtype=mx.int32)
    pos = mx.array([3548], dtype=mx.int32)

    rows: list[dict[str, Any]] = []
    for dt in (mx.bfloat16, mx.float16):
        dtag = "bf16" if dt == mx.bfloat16 else "fp16"
        rings = [
            (
                mx.array(rng.normal(0.0, 0.3, size=(1, hkv, cap, d)).astype(np.float32), dtype=dt),
                mx.array(rng.normal(0.0, 0.3, size=(1, hkv, cap, d)).astype(np.float32), dtype=dt),
            )
            for _ in range(n_layers)
        ]
        mx.eval(*[x for pair in rings for x in pair])

        for m in (1, 4, 8, 12, 16):
            qkv = [
                (
                    mx.array(rng.normal(0.0, 0.3, size=(1, m, hq, d)).astype(np.float32), dtype=dt),
                    mx.array(rng.normal(0.0, 0.3, size=(1, m, hkv, d)).astype(np.float32), dtype=dt),
                    mx.array(rng.normal(0.0, 0.3, size=(1, m, hkv, d)).astype(np.float32), dtype=dt),
                )
                for _ in range(n_layers)
            ]
            mx.eval(*[x for triple in qkv for x in triple])

            def _exec_5l(arm_name: str) -> None:
                outs = [
                    _run_mode_attn(
                        arm_name,
                        qkv[li][0],
                        rings[li][0],
                        rings[li][1],
                        qkv[li][1],
                        qkv[li][2],
                        rs,
                        re_arr,
                        pos,
                        window=win,
                        causal=True,
                    )
                    for li in range(n_layers)
                ]
                mx.eval(*outs)

            for arm in arms:
                for _ in range(warmup):
                    _exec_5l(arm)

            # Interleaved A B C A B C timing rounds
            samples: dict[str, list[float]] = {arm: [] for arm in arms}
            for _ in range(iters):
                for arm in arms:
                    t0 = time.perf_counter()
                    _exec_5l(arm)
                    samples[arm].append((time.perf_counter() - t0) * 1e3)  # ms for 5 layers

            med_ms = {arm: float(np.median(samples[arm])) for arm in arms}
            base = med_ms["shared4"]
            geom = bdk.ring_gqa_dispatch_geometry(
                block_size=m, num_heads=hq, num_kv_heads=hkv, ring_cap=cap, window=win
            )
            rec: dict[str, Any] = {
                "dtype": dtag,
                "block_size": m,
                "bm": geom["bm"],
                "n_splits": geom["n_splits"],
                "tgs": geom["pass1_total_tgs"],
            }
            parts = [f"{dtag} M={m:2d} (BM={geom['bm']}, S={geom['n_splits']:2d}, TGs={geom['pass1_total_tgs']:2d}):"]
            for arm in arms:
                ms = med_ms[arm]
                bw = (kv_bytes_5l / 1e9) / max(ms * 1e-3, 1e-9)
                sp = base / max(ms, 1e-9)
                rec[f"{arm}_5l_ms"] = round(ms, 4)
                rec[f"{arm}_1l_us"] = round(ms * 1e3 / n_layers, 2)
                rec[f"{arm}_kv_gbs"] = round(bw, 1)
                rec[f"{arm}_speedup"] = round(sp, 2)
                parts.append(f"{arm}={ms:.3f}ms ({ms * 200.0:.1f}us/L, {sp:.2f}x, {bw:.1f}GB/s)")
            print("  " + " | ".join(parts))
            rows.append(rec)
        mx.clear_cache()

    therm_end = _read_thermal_pressure()
    print(f"[gpu-bench] thermal_end={therm_end}")
    return {
        "nax_available": has_nax,
        "thermal_start": therm_start,
        "thermal_end": therm_end,
        "kv_bytes_5l": kv_bytes_5l,
        "iters": iters,
        "warmup": warmup,
        "rows": rows,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Split-KV ring_gqa_attention GPU parity & bench CLI")
    parser.add_argument("--gpu-parity", action="store_true", help="Run GPU parity suite vs FP64 & shared4")
    parser.add_argument("--gpu-bench", action="store_true", help="Run interleaved 5-layer GPU microbench")
    parser.add_argument("--iters", type=int, default=40, help="Interleaved timing iterations per cell")
    parser.add_argument("--warmup", type=int, default=6, help="Warmup iterations per arm")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON report")
    args = parser.parse_args()

    if not (args.gpu_parity or args.gpu_bench):
        parser.error("Specify --gpu-parity and/or --gpu-bench")

    report: dict[str, Any] = {}
    if args.gpu_parity:
        report["parity"] = _run_gpu_parity()
    if args.gpu_bench:
        report["bench"] = _run_gpu_bench(iters=args.iters, warmup=args.warmup)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[cli] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
