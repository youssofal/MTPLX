# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 2B (v3.3.0) Mistral 5 Nano Pure-Metal V3 Kernel Parity, Compilation & Micro-Latency Suite.

Covers:
  1. Offline Metal AIR compilation matrix across all 4 new shaders in native/kernels/v3/
     x all 3 Apple Silicon Metal language standards (macos-metal2.3, metal3.1, metal4.0)
     with -Wall -Werror.
  2. Static safety, M1 <= 704-thread limit, packaging (setup.py, pyproject.toml,
     native/CMakeLists.txt), and Law 4 clean-room invariants.
  3. Exact GPU numerical parity vs pure-MLX FP32/BF16 reference math (BF16 & FP16):
       - GDP H=3 (fused gates, 4-tap conv+SiLU+split, strictly ordered Householder updates,
         O(1) 1-launch snapshot rollback, Mamba2 gated norm, 6-in-1 fused step, token-step
         prefill, and 3-stream wide_residual read/read2/write/write_read_norm).
       - DSA H=4 d=128 FP8 Lightning indexer (Q/K LayerNorms, 132 B/tok index cache,
         528 B/tok KV cache, tiled early-causal-skip scores, atomic-free exact radix top-k)
         + 16:1 d=256 NoPE sparse/dense MQA decode (split-KV) & dual-path MMA prefill
         (M5 NAX MPP + M1-M4 portable SIMD).
       - Native MXFP4 Latent MoE (NORMALIZED_SIGMOID + bias router, paired-expert dedup
         worklist across M=1..4 verify rows, fused mxUp + tanh-clamped ReLU^2, mxDown,
         post-agg learned latent RMSNorm, and dual-path CSR panel on M5 NAX & M1-M4 SIMD).
       - Fused BF16/FP16 -> FP32 lm_head (decode & dual-path tiled) + Class-B lossless
         draft-only 2-bit/4-bit shortlist + exact top-32 rerank + full-vocab exact target
         correction identity (even under deliberate shortlist misses!).
  4. Serialized GPU micro-latency measurements (guarded by ~/.mtplx/locks/gpu-model.lock;
     NO full model loads).
"""

from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import math
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Iterator

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import (
    nemochonk_dsa as nc_dsa,
    nemochonk_gdp as nc_gdp,
    nemochonk_lm_head as nc_lm,
    nemochonk_moe as nc_moe,
)
from mtplx.kernels.one_read_rows import _generation

REPO_ROOT = Path(__file__).resolve().parents[1]
#: M1 and M2 keep MLX's product, whose bits differ there.
OLDER_GPU = (_generation() or 0) < 15
V3_KERNEL_DIR = REPO_ROOT / "native" / "kernels" / "v3"
GPU_LOCK_PATH = Path.home() / ".mtplx" / "locks" / "gpu-model.lock"

NEMOCHONK_SHADERS = (
    "nemochonk_gdp.metal",
    "nemochonk_dsa.metal",
    "nemochonk_moe.metal",
    "nemochonk_lm_head.metal",
)

NEMOCHONK_WRAPPERS = (
    "nemochonk_gdp.py",
    "nemochonk_dsa.py",
    "nemochonk_moe.py",
    "nemochonk_lm_head.py",
)

METAL_STANDARDS = (
    "macos-metal2.3",
    "metal3.1",
    "metal4.0",
)


def _load_repo_hygiene_guards():
    """Reuse existing repository Law 4 regexes without duplicating forbidden literals."""
    guard_path = REPO_ROOT / "tests" / "test_v3_packaging_fresh_install.py"
    spec = importlib.util.spec_from_file_location("_mtplx_repo_hygiene_guards", guard_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COMPETITOR_RE, mod.PROVENANCE_RE, mod.PRIVATE_PATH_RE


@contextlib.contextmanager
def _gpu_model_lock() -> Iterator[None]:
    """Re-entrant single-owner GPU serialization via ~/.mtplx/locks/gpu-model.lock."""
    if os.environ.get("MTPLX_GPU_LOCK_HELD") == "1":
        yield
        return
    GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GPU_LOCK_PATH, "a+") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)


@pytest.fixture(scope="module", autouse=True)
def _serialize_gpu_module() -> Iterator[None]:
    with _gpu_model_lock():
        yield


def _strip_cpp_comments(source: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _rng_mx(rng: np.random.Generator, shape: tuple[int, ...], dtype: mx.Dtype, scale: float = 0.5) -> mx.array:
    arr = (rng.standard_normal(shape).astype(np.float32) * scale)
    return mx.array(arr, dtype=mx.float32).astype(dtype)


# ===========================================================================
# 1. Offline Metal Compilation Matrix (4 shaders x 3 standards = 12 AIR builds)
# ===========================================================================


@pytest.mark.parametrize("shader_name", NEMOCHONK_SHADERS)
@pytest.mark.parametrize("metal_std", METAL_STANDARDS)
def test_nemochonk_metal_offline_compile_matrix(
    shader_name: str, metal_std: str, tmp_path: Path
) -> None:
    shader_path = V3_KERNEL_DIR / shader_name
    assert shader_path.is_file(), f"Missing Nemochonk shader: {shader_path}"
    air_out = tmp_path / f"{shader_path.stem}_{metal_std.replace('.', '_')}.air"
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={metal_std}",
        "-Wall",
        "-Werror",
        "-c",
        str(shader_path),
        "-o",
        str(air_out),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, (
            f"Metal compile failed for {shader_name} with -std={metal_std}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert air_out.is_file() and air_out.stat().st_size > 0
    finally:
        if air_out.exists():
            air_out.unlink()


# ===========================================================================
# 2. Static Safety, M1 Thread Limit, Packaging & Law 4 Clean-Room Checks
# ===========================================================================


def test_nemochonk_static_invariants_and_law4_cleanroom() -> None:
    competitor_re, provenance_re, private_path_re = _load_repo_hygiene_guards()
    targets = [V3_KERNEL_DIR / name for name in NEMOCHONK_SHADERS]
    targets += [REPO_ROOT / "mtplx" / "kernels" / name for name in NEMOCHONK_WRAPPERS]
    targets += [
        REPO_ROOT / "setup.py",
        REPO_ROOT / "native" / "CMakeLists.txt",
        Path(__file__).resolve(),
    ]
    for path in targets:
        assert path.is_file(), f"Missing deliverable file: {path}"
        raw = path.read_text(encoding="utf-8")
        assert private_path_re.search(raw) is None, f"Private path found in {path}"
        assert competitor_re.search(raw) is None, f"Forbidden third-party engine name found in {path}"
        assert provenance_re.search(raw) is None, f"Forbidden provenance marker found in {path}"
        if path.suffix == ".metal":
            code = _strip_cpp_comments(raw)
            plain_chars = re.findall(r"(?<!signed\s)(?<!unsigned\s)\bchar\b", code)
            assert not plain_chars, f"Plain `char` found in {path.name}"
            shared = [line for line in code.splitlines() if "atomic_" in line and "device" in line.split("atomic_")[0]]
            assert not shared, f"Atomic in memory all threads share found in {path.name}: {shared}"
            assert "pick >> 3" not in code, f"Hardcoded top_k=8 shift found in {path.name}"
        elif path.suffix == ".py" and path.parent.name == "kernels":
            # Verify all threadgroup launches stay <= 256 threads (strictly <= M1 704 limit).
            for m in re.finditer(r"threadgroup=\((\d+),\s*(\d+),\s*(\d+)\)", raw):
                tg_size = int(m.group(1)) * int(m.group(2)) * int(m.group(3))
                assert tg_size <= 704, f"Threadgroup {tg_size} exceeds M1 704 limit in {path.name}"

    attr = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_ai_attribution.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert attr.returncode == 0, f"Attribution guard failed:\n{attr.stdout}\n{attr.stderr}"


def test_nemochonk_packaging_registration(tmp_path: Path) -> None:
    # 1. pyproject.toml package-data includes nemochonk_*.metal
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]["mtplx"]
    assert "native/kernels/v3/*.metal" in pkg_data
    assert "native/kernels/v3/nemochonk_*.metal" in pkg_data
    assert "native/kernels/v3/*.h" in pkg_data

    # 2. native/CMakeLists.txt explicitly lists & stages all 4 nemochonk_*.metal shaders
    cmake_txt = (REPO_ROOT / "native" / "CMakeLists.txt").read_text(encoding="utf-8")
    for shader in NEMOCHONK_SHADERS:
        assert shader in cmake_txt, f"{shader} not registered in native/CMakeLists.txt"

    # 3. Every wheel carries them: tests/test_metal_files.py builds one and compares it with the tree.

    # Verify shader_path() resolution from all 4 wrappers
    for mod, expected in (
        (nc_gdp, "nemochonk_gdp.metal"),
        (nc_dsa, "nemochonk_dsa.metal"),
        (nc_moe, "nemochonk_moe.metal"),
        (nc_lm, "nemochonk_lm_head.metal"),
    ):
        p = mod.shader_path()
        assert p.name == expected and p.is_file()


# ===========================================================================
# 3. Family 1: GDP H=3 + Rollback + 3-Stream Wide Residual Parity
# ===========================================================================


def _ref_gdp_householder_h3(
    s_in: mx.array,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    *,
    l2_norm_qk: bool = True,
    l2_eps: float = 1e-6,
    q_scale: float | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pure-MLX FP32 reference for exact single-decay + H ordered Householder updates."""
    B, Hv, Dv, Dk = s_in.shape
    T = q.shape[1]
    Hk = q.shape[2]
    H = k.shape[3]
    scale = (1.0 / math.sqrt(float(Dk))) if q_scale is None else float(q_scale)

    S = s_in.astype(mx.float32)
    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    dec_f = decay.astype(mx.float32)
    bet_f = beta.astype(mx.float32)

    if Hk != Hv:
        rep = Hv // Hk
        q_f = mx.repeat(q_f, rep, axis=2)
        k_f = mx.repeat(k_f, rep, axis=2)

    snaps = [S]
    ys = []
    for t in range(T):
        # 1. Single decay applied ONCE per token
        S = S * dec_f[:, t, :, None, None]
        # 2. H strictly ordered Householder updates
        for h in range(H):
            kh = k_f[:, t, :, h, :]  # [B, Hv, Dk]
            if l2_norm_qk:
                kh = kh * mx.rsqrt(mx.sum(kh * kh, axis=-1, keepdims=True) + l2_eps)
            vh = v_f[:, t, :, h, :]  # [B, Hv, Dv]
            bh = bet_f[:, t, :, h]   # [B, Hv]
            v_hat = mx.sum(S * kh[:, :, None, :], axis=-1)  # [B, Hv, Dv]
            delta = bh[:, :, None] * (vh - v_hat)           # [B, Hv, Dv]
            S = S + delta[:, :, :, None] * kh[:, :, None, :]
        # 3. Scaled q read strictly AFTER update H-1
        qt = q_f[:, t, :, :]
        if l2_norm_qk:
            qt = qt * mx.rsqrt(mx.sum(qt * qt, axis=-1, keepdims=True) + l2_eps)
        yt = mx.sum(S * (qt * scale)[:, :, None, :], axis=-1)  # [B, Hv, Dv]
        ys.append(yt)
        snaps.append(S)

    return mx.stack(ys, axis=1), S, mx.stack(snaps, axis=1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gdp_gates_and_conv_silu_split_parity(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(101)
    B, T, Hk, Hv, Dk, Dv, H, conv_k = 2, 5, 4, 4, 64, 32, 3, 4
    q_dim = Hk * Dk
    k_dim = Hk * H * Dk
    v_dim = Hv * H * Dv
    c_qkv = q_dim + k_dim + v_dim
    out_dim = Hv * Dv
    c_total = c_qkv + out_dim + Hv + Hv * H

    packed = _rng_mx(rng, (B, T, c_total), dtype, scale=0.8)
    conv_state = _rng_mx(rng, (B, conv_k - 1, c_qkv), dtype, scale=0.5)
    conv_w = _rng_mx(rng, (c_qkv, conv_k), dtype, scale=0.3)
    a_log = mx.array(rng.uniform(-2.0, 0.5, size=(Hv,)).astype(np.float32))
    dt_bias = mx.array(rng.uniform(-1.0, 1.0, size=(Hv,)).astype(np.float32))

    # 1. Gates directly from packed projection (both unbounded and bounded)
    for lb in (None, -2.5):
        dec_m, bet_m = nc_gdp.gdp_gates(
            packed,
            packed,
            a_log,
            dt_bias,
            num_householder=H,
            lower_bound=lb,
            n_v_heads=Hv,
            decay_stride_t=c_total,
            decay_offset=c_qkv + out_dim,
            beta_stride_t=c_total,
            beta_offset=c_qkv + out_dim + Hv,
        )
        d_raw = packed[:, :, c_qkv + out_dim : c_qkv + out_dim + Hv].astype(mx.float32)
        b_raw = packed[:, :, c_qkv + out_dim + Hv : c_total].reshape(B, T, Hv, H).astype(mx.float32)
        x = d_raw + dt_bias
        sp = mx.where(x > 20.0, x, mx.log(1.0 + mx.exp(mx.minimum(x, 20.0))))
        log_d = -mx.exp(a_log) * sp
        if lb is not None:
            log_d = mx.maximum(log_d, mx.array(lb, dtype=mx.float32))
        dec_ref = mx.exp(log_d)
        bet_ref = mx.sigmoid(b_raw)
        mx.eval(dec_m, bet_m, dec_ref, bet_ref)
        assert float(mx.max(mx.abs(dec_m - dec_ref))) < 1e-5
        assert float(mx.max(mx.abs(bet_m - bet_ref))) < 1e-5

    # 2. Conv1d + SiLU + Q/K/V split + contiguous rollback history
    q_m, k_m, v_m, st_m, hist_m = nc_gdp.gdp_conv_silu_split(
        packed,
        conv_state,
        conv_w,
        n_qk_heads=Hk,
        n_v_heads=Hv,
        qk_head_dim=Dk,
        v_head_dim=Dv,
        num_householder=H,
        capture_history=True,
    )
    assert hist_m is not None
    raw_qkv = packed[:, :, :c_qkv]
    full_seq = mx.concatenate([conv_state, raw_qkv], axis=1)  # [B, T + 3, c_qkv]
    conv_acc = mx.zeros((B, T, c_qkv), dtype=mx.float32)
    w_f32 = conv_w.astype(mx.float32)
    full_f32 = full_seq.astype(mx.float32)
    for tap in range(conv_k):
        conv_acc = conv_acc + full_f32[:, tap : tap + T, :] * w_f32[:, tap][None, None, :]
    silu_ref = (conv_acc * mx.sigmoid(conv_acc)).astype(dtype)
    q_ref = silu_ref[:, :, :q_dim].reshape(B, T, Hk, Dk)
    k_ref = silu_ref[:, :, q_dim : q_dim + k_dim].reshape(B, T, Hk, H, Dk)
    v_ref = silu_ref[:, :, q_dim + k_dim :].reshape(B, T, Hv, H, Dv)
    st_ref = full_seq[:, T : T + conv_k - 1, :]
    mx.eval(q_m, k_m, v_m, st_m, hist_m, q_ref, k_ref, v_ref, st_ref, full_seq)

    tol = 2e-2 if dtype == mx.bfloat16 else 3e-3
    assert float(mx.max(mx.abs(q_m.astype(mx.float32) - q_ref.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(k_m.astype(mx.float32) - k_ref.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(v_m.astype(mx.float32) - v_ref.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(st_m.astype(mx.float32) - st_ref.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(hist_m.astype(mx.float32) - full_seq.astype(mx.float32)))) == 0.0


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gdp_householder_h3_order_rollback_prefill_and_fused_step(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(202)
    B, T, Hv, Hk, Dv, Dk, H = 3, 4, 24, 24, 64, 128, 3
    s_in = _rng_mx(rng, (B, Hv, Dv, Dk), mx.float32, scale=0.2)
    q = _rng_mx(rng, (B, T, Hk, Dk), dtype, scale=0.6)
    k = _rng_mx(rng, (B, T, Hk, H, Dk), dtype, scale=0.6)
    v = _rng_mx(rng, (B, T, Hv, H, Dv), dtype, scale=0.6)
    decay = mx.array(rng.uniform(0.7, 0.99, size=(B, T, Hv)).astype(np.float32))
    beta = mx.array(rng.uniform(0.1, 0.95, size=(B, T, Hv, H)).astype(np.float32))

    # 1. Exact H=3 Householder step + snapshot capture
    y_m, s_m, snaps_m = nc_gdp.gdp_householder_h3(
        s_in, q, k, v, decay, beta, l2_norm_qk=True, capture_snapshots=True
    )
    y_ref, s_ref, snaps_ref = _ref_gdp_householder_h3(s_in, q, k, v, decay, beta, l2_norm_qk=True)
    mx.eval(y_m, s_m, snaps_m, y_ref, s_ref, snaps_ref)
    assert snaps_m is not None
    assert float(mx.max(mx.abs(y_m - y_ref))) < 1e-4
    assert float(mx.max(mx.abs(s_m - s_ref))) < 1e-4
    assert float(mx.max(mx.abs(snaps_m - snaps_ref))) < 1e-4

    # Verify non-commutativity: reversing Householder order (2->1->0) MUST diverge >> kernel error!
    k_rev = k[:, :, :, ::-1, :]
    v_rev = v[:, :, :, ::-1, :]
    b_rev = beta[:, :, :, ::-1]
    y_rev, _, _ = _ref_gdp_householder_h3(s_in, q, k_rev, v_rev, decay, b_rev, l2_norm_qk=True)
    mx.eval(y_rev)
    assert float(mx.max(mx.abs(y_m - y_rev))) > 5e-3

    # 2. Single-launch O(1) rollback with DIFFERENT accepted counts per batch lane!
    c_qkv = 256
    conv_hist = _rng_mx(rng, (B, T + 3, c_qkv), dtype, scale=0.5)
    n_accepted = mx.array([0, 2, 4], dtype=mx.int32)
    s_rb, conv_rb = nc_gdp.gdp_rollback_o1(
        snaps_m, n_accepted, conv_history=conv_hist, conv_state_len=3
    )
    mx.eval(s_rb, conv_rb)
    assert conv_rb is not None
    for b, acc in enumerate([0, 2, 4]):
        assert float(mx.max(mx.abs(s_rb[b] - snaps_m[b, acc]))) == 0.0
        assert float(mx.max(mx.abs(conv_rb[b].astype(mx.float32) - conv_hist[b, acc : acc + 3].astype(mx.float32)))) == 0.0

    # 3. The prompt kernel, one pass over a state row per token (T >= 32), two prompts at once
    T_pre = 40
    q_p = _rng_mx(rng, (2, T_pre, 8, 128), dtype, scale=0.5)
    k_p = _rng_mx(rng, (2, T_pre, 8, 3, 128), dtype, scale=0.5)
    v_p = _rng_mx(rng, (2, T_pre, 8, 3, 64), dtype, scale=0.5)
    dec_p = mx.array(rng.uniform(0.8, 0.99, size=(2, T_pre, 8)).astype(np.float32))
    bet_p = mx.array(rng.uniform(0.05, 0.9, size=(2, T_pre, 8, 3)).astype(np.float32))
    s_p0 = _rng_mx(rng, (2, 8, 64, 128), mx.float32, scale=0.1)
    nc_gdp.reset_route_counters()
    y_pre_m, s_pre_m, _ = nc_gdp.gdp_householder_h3(s_p0, q_p, k_p, v_p, dec_p, bet_p)
    assert nc_gdp.route_counters()["gdp_recurrence"] == 1
    y_pre_r, s_pre_r, _ = _ref_gdp_householder_h3(s_p0, q_p, k_p, v_p, dec_p, bet_p)
    mx.eval(y_pre_m, s_pre_m, y_pre_r, s_pre_r)
    assert float(mx.max(mx.abs(y_pre_m - y_pre_r))) < 2e-4
    assert float(mx.max(mx.abs(s_pre_m - s_pre_r))) < 2e-4

    # 4. Mamba2 output gate THEN grouped RMSNorm (exact order check)
    gate = _rng_mx(rng, (B, T, Hv, Dv), dtype, scale=1.0)
    nw = _rng_mx(rng, (Hv * Dv,), dtype, scale=1.0) + mx.array(1.0, dtype=dtype)
    out_m = nc_gdp.gdp_gated_norm(y_m, gate, nw, eps=1e-5)
    g_f = gate.astype(mx.float32)
    gated = y_m * (g_f * mx.sigmoid(g_f))
    inv_rms = mx.rsqrt(mx.mean(gated * gated, axis=-1, keepdims=True) + 1e-5)
    out_ref = (gated * inv_rms * nw.reshape(1, 1, Hv, Dv).astype(mx.float32)).astype(dtype)
    # Wrong order (norm before gate) must diverge!
    inv_wrong = mx.rsqrt(mx.mean(y_m * y_m, axis=-1, keepdims=True) + 1e-5)
    out_wrong = (y_m * inv_wrong * nw.reshape(1, 1, Hv, Dv).astype(mx.float32) * (g_f * mx.sigmoid(g_f))).astype(dtype)
    mx.eval(out_m, out_ref, out_wrong)
    tol = 3e-2 if dtype == mx.bfloat16 else 5e-3
    assert float(mx.max(mx.abs(out_m.astype(mx.float32) - out_ref.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(out_m.astype(mx.float32) - out_wrong.astype(mx.float32)))) > 0.1

    # 5. End-to-end 6-in-1 fused GDP step (full Nano 24h qk=128 v=64 H=3 conv=4)
    c_qkv_full = 24 * 128 + 24 * 3 * 128 + 24 * 3 * 64
    out_dim_full = 24 * 64
    c_tot_full = c_qkv_full + out_dim_full + 24 + 24 * 3
    packed_full = _rng_mx(rng, (1, 4, c_tot_full), dtype, scale=0.4)
    conv_st_full = _rng_mx(rng, (1, 3, c_qkv_full), dtype, scale=0.4)
    conv_w_full = _rng_mx(rng, (c_qkv_full, 4), dtype, scale=0.2)
    s0_full = _rng_mx(rng, (1, 24, 64, 128), mx.float32, scale=0.1)
    a_log_full = mx.array(rng.uniform(-1.5, 0.5, size=(24,)).astype(np.float32))
    dt_b_full = mx.array(rng.uniform(-0.5, 0.5, size=(24,)).astype(np.float32))
    nw_full = _rng_mx(rng, (out_dim_full,), dtype, scale=0.5) + mx.array(1.0, dtype=dtype)
    res = nc_gdp.gdp_fused_step(
        packed_full,
        conv_st_full,
        s0_full,
        conv_w_full,
        a_log_full,
        dt_b_full,
        nw_full,
        capture_rollback=True,
    )
    from mtplx.quant_hadamard import fwht_block

    signs = mx.array(rng.choice([-1, 1], out_dim_full), dtype=mx.int8)
    rotated = nc_gdp.gdp_fused_step(
        packed_full, conv_st_full, s0_full, conv_w_full, a_log_full, dt_b_full, nw_full,
        capture_rollback=True, output_signs=signs,
    )
    expected = fwht_block(res["out"], 32, signs)
    assert mx.array_equal(rotated["rotated_out"].view(mx.uint16), expected.view(mx.uint16)).item()
    assert mx.array_equal(rotated["state_snapshots"], res["state_snapshots"]).item()
    mx.eval(res["out"], res["s_out"], res["conv_state_out"], res["state_snapshots"], res["conv_history"])
    assert res["out"].shape == (1, 4, out_dim_full)
    assert res["state_snapshots"].shape == (1, 5, 24, 64, 128)
    assert res["conv_history"].shape == (1, 7, c_qkv_full)
    assert not bool(mx.any(mx.isnan(res["out"])))

    # A wide copy round is one launch and equals the same rows taken four at a time.
    wide = _rng_mx(rng, (1, nc_gdp.VERIFY_ROWS, c_tot_full), dtype, scale=0.4)
    rest = (conv_w_full, a_log_full, dt_b_full, nw_full)
    before = nc_gdp.route_counters()["gdp_verify"]
    one = nc_gdp.gdp_fused_step(wide, conv_st_full, s0_full, *rest, capture_rollback=True)
    assert nc_gdp.route_counters()["gdp_verify"] == before + 1
    first = nc_gdp.gdp_fused_step(wide[:, :4], conv_st_full, s0_full, *rest)
    second = nc_gdp.gdp_fused_step(wide[:, 4:], first["conv_state_out"], first["s_out"], *rest)
    parts = mx.concatenate([first["out"], second["out"]], axis=1)
    assert mx.array_equal(one["out"].view(mx.uint16), parts.view(mx.uint16)).item()
    assert mx.array_equal(one["s_out"], second["s_out"]).item()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_wide_residual_3stream_parity(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(303)
    N, S, H = 4, 3, 3072
    streams = _rng_mx(rng, (N, S, H), dtype, scale=0.6)
    read_la = mx.array(rng.uniform(-1.5, 1.5, size=(S,)).astype(np.float32))
    read_lb = mx.array(rng.uniform(-1.5, 1.5, size=(S,)).astype(np.float32))
    write_l = mx.array(rng.uniform(-1.5, 1.5, size=(S,)).astype(np.float32))
    ret_l = mx.array(rng.uniform(-1.5, 1.5, size=(S,)).astype(np.float32))
    nw_a = _rng_mx(rng, (H,), dtype, scale=0.5) + mx.array(1.0, dtype=dtype)
    nw_b = _rng_mx(rng, (H,), dtype, scale=0.5) + mx.array(1.0, dtype=dtype)
    upd = _rng_mx(rng, (N, H), dtype, scale=0.5)
    extra = _rng_mx(rng, (N, H), dtype, scale=0.5)

    # Read + RMSNorm (reference rounds sigmoid read factors to stream dtype AND completed mix before mean square)
    out_r = nc_gdp.wide_residual_read_norm(streams, read_la, nw_a, eps=1e-5)
    f_a = mx.sigmoid(read_la).astype(dtype).astype(mx.float32)
    h_a = mx.sum(streams.astype(mx.float32) * f_a[None, :, None], axis=1).astype(dtype).astype(mx.float32)
    inv_a = mx.rsqrt(mx.mean(h_a * h_a, axis=-1, keepdims=True) + 1e-5)
    ref_a = (h_a * inv_a * nw_a.astype(mx.float32)[None, :]).astype(dtype)

    # Dual read2 + RMSNorm
    out_2a, out_2b = nc_gdp.wide_residual_read2_norm(streams, read_la, read_lb, nw_a, nw_b, eps=1e-5)
    f_b = mx.sigmoid(read_lb).astype(dtype).astype(mx.float32)
    h_b = mx.sum(streams.astype(mx.float32) * f_b[None, :, None], axis=1).astype(dtype).astype(mx.float32)
    inv_b = mx.rsqrt(mx.mean(h_b * h_b, axis=-1, keepdims=True) + 1e-5)
    ref_b = (h_b * inv_b * nw_b.astype(mx.float32)[None, :]).astype(dtype)

    # Write with extra_update (write & retention coefficients remain FP32!)
    max_forget = 0.1
    out_w = nc_gdp.wide_residual_write(streams, upd, write_l, ret_l, extra_update=extra, max_forget=max_forget)
    w_fac = 2.0 * mx.sigmoid(write_l)
    r_fac = 1.0 - max_forget * mx.sigmoid(-ret_l)
    u_sum = upd.astype(mx.float32) + extra.astype(mx.float32)
    ref_w = (streams.astype(mx.float32) * r_fac[None, :, None] + u_sum[:, None, :] * w_fac[None, :, None]).astype(dtype)

    # Fused write + next read + RMSNorm (FP32 write/retention, rounded read factors + rounded mix!)
    out_fw, out_fn = nc_gdp.wide_residual_write_read_norm(
        streams, upd, write_l, ret_l, read_lb, nw_b, extra_update=extra, max_forget=max_forget, eps=1e-5
    )
    h_next = mx.sum(ref_w.astype(mx.float32) * f_b[None, :, None], axis=1).astype(dtype).astype(mx.float32)
    inv_n = mx.rsqrt(mx.mean(h_next * h_next, axis=-1, keepdims=True) + 1e-5)
    ref_fn = (h_next * inv_n * nw_b.astype(mx.float32)[None, :]).astype(dtype)

    # The shared expert add must round before the residual write.
    combined = nc_gdp.wide_residual_write_read_norm(
        streams, upd, write_l, ret_l, read_la, nw_a, shortcut=(read_lb, nw_b), shared_update=extra,
    )
    split = nc_gdp.wide_residual_write_read_norm(
        streams, upd + extra, write_l, ret_l, read_la, nw_a, shortcut=(read_lb, nw_b),
    )
    for actual, expected in zip(combined, split, strict=True):
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()

    # Single-read blocks also round the shared sum. The two H32 inputs use
    # different signs and retain the raw mixer/shortcut tensors for routing.
    single = nc_gdp.wide_residual_write_read_norm(
        streams, upd, write_l, ret_l, read_la, nw_a, shared_update=extra,
    )
    for actual, expected in zip(single, split[:2], strict=True):
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()

    from mtplx.quant_hadamard import fwht32_pair, fwht_block

    sa, sb = (mx.array(rng.choice([-1, 1], H), dtype=mx.int8) for _ in range(2))
    pair = fwht32_pair(combined[1], sa, combined[2], sb)
    separate = fwht_block(split[1], 32, sa), fwht_block(split[2], 32, sb)
    for actual, expected in zip(pair, separate, strict=True):
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()

    mx.eval(out_r, ref_a, out_2a, out_2b, ref_b, out_w, ref_w, out_fw, out_fn, ref_fn)
    tol = 3e-2 if dtype == mx.bfloat16 else 4e-3
    assert float(mx.max(mx.abs(out_r.astype(mx.float32) - ref_a.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(out_2a.astype(mx.float32) - ref_a.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(out_2b.astype(mx.float32) - ref_b.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(out_w.astype(mx.float32) - ref_w.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(out_fw.astype(mx.float32) - ref_w.astype(mx.float32)))) < tol
    assert float(mx.max(mx.abs(out_fn.astype(mx.float32) - ref_fn.astype(mx.float32)))) < tol


def test_wide_residual_reference_rounding_points() -> None:
    """Verify exact wide-residual read factor + completed-mix rounding and FP32 write/retention."""
    H = 3072
    ones_h = mx.ones((H,), dtype=mx.bfloat16)
    # 1. Exact [+1, -1, 0] streams with read logits [1/256, 0, 0]:
    #    Both BF16-rounded sigmoid factors are 0.5 -> exact 0.0 across all 3 norm paths!
    s_cancel = mx.stack(
        [
            mx.ones((1, H), dtype=mx.bfloat16),
            -mx.ones((1, H), dtype=mx.bfloat16),
            mx.zeros((1, H), dtype=mx.bfloat16),
        ],
        axis=1,
    )
    read_l = mx.array([1.0 / 256.0, 0.0, 0.0], dtype=mx.float32)
    out_r = nc_gdp.wide_residual_read_norm(s_cancel, read_l, ones_h, eps=1e-5)
    out_2a, out_2b = nc_gdp.wide_residual_read2_norm(s_cancel, read_l, read_l, ones_h, ones_h, eps=1e-5)
    zeros_u = mx.zeros((1, H), dtype=mx.bfloat16)
    write_zero = mx.zeros((3,), dtype=mx.float32)
    ret_keep = mx.array([20.0, 20.0, 20.0], dtype=mx.float32)
    _, out_fn = nc_gdp.wide_residual_write_read_norm(
        s_cancel, zeros_u, write_zero, ret_keep, read_l, ones_h, max_forget=0.1, eps=1e-5
    )
    mx.eval(out_r, out_2a, out_2b, out_fn)
    assert float(mx.max(mx.abs(out_r.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(out_2a.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(out_2b.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(out_fn.astype(mx.float32)))) == 0.0

    # 2. Completed-mix rounding point (read factors exact [1.0, 1.0, 0.5] in BF16):
    #    stream0 = 1.0, stream1 = [2^-9 for first half, 3*2^-9 for second half]
    #    BF16-rounded mix is [1.0, 1.0078125] (distinct from unrounded [1.001953125, 1.005859375]).
    half_h = H // 2
    s1_np = np.concatenate(
        [np.full(half_h, 2.0**-9, dtype=np.float32), np.full(H - half_h, 3.0 * (2.0**-9), dtype=np.float32)]
    )
    s_mix = mx.stack(
        [
            mx.ones((1, H), dtype=mx.bfloat16),
            mx.array(s1_np, dtype=mx.float32).astype(mx.bfloat16).reshape(1, H),
            mx.zeros((1, H), dtype=mx.bfloat16),
        ],
        axis=1,
    )
    read_exact = mx.array([20.0, 20.0, 0.0], dtype=mx.float32)
    m_r = nc_gdp.wide_residual_read_norm(s_mix, read_exact, ones_h, eps=1e-5)
    m_2a, m_2b = nc_gdp.wide_residual_read2_norm(s_mix, read_exact, read_exact, ones_h, ones_h, eps=1e-5)
    _, m_fn = nc_gdp.wide_residual_write_read_norm(
        s_mix, zeros_u, write_zero, ret_keep, read_exact, ones_h, max_forget=0.1, eps=1e-5
    )
    f_ex = mx.sigmoid(read_exact).astype(mx.bfloat16).astype(mx.float32)
    h_rounded = mx.sum(s_mix.astype(mx.float32) * f_ex[None, :, None], axis=1).astype(mx.bfloat16).astype(mx.float32)
    ref_mix = (h_rounded * mx.rsqrt(mx.mean(h_rounded * h_rounded, axis=-1, keepdims=True) + 1e-5)).astype(mx.bfloat16)
    mx.eval(m_r, m_2a, m_2b, m_fn, ref_mix)
    assert float(mx.max(mx.abs(m_r.astype(mx.float32) - ref_mix.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(m_2a.astype(mx.float32) - ref_mix.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(m_2b.astype(mx.float32) - ref_mix.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(m_fn.astype(mx.float32) - ref_mix.astype(mx.float32)))) == 0.0

    # 3. Fused write/read preserves FP32 write and retention coefficients (NOT rounded to BF16):
    #    write_logit = 1/128 -> 2*sigmoid(1/128) = 1.0039062... (would round to 1.0 in BF16!)
    #    retention_logit = 0 with max_forget = 2^-8 -> r = 1 - 2^-9 (would round to 1.0 in BF16!)
    s_wtest = mx.stack(
        [
            -mx.ones((1, H), dtype=mx.bfloat16),
            mx.ones((1, H), dtype=mx.bfloat16),
            mx.zeros((1, H), dtype=mx.bfloat16),
        ],
        axis=1,
    )
    upd_w = mx.ones((1, H), dtype=mx.bfloat16)
    w_logit = mx.array([1.0 / 128.0, 0.0, 0.0], dtype=mx.float32)
    r_logit = mx.array([20.0, 0.0, 20.0], dtype=mx.float32)
    x_fw, _ = nc_gdp.wide_residual_write_read_norm(
        s_wtest, upd_w, w_logit, r_logit, read_l, ones_h, max_forget=2.0**-8, eps=1e-5
    )
    # Stream 0: fma(1.0039062, 1.0, 1.0 * (-1.0)) = +0.00390625 (0.0 if write coeff were BF16-rounded!)
    # Stream 1: fma(1.0, 1.0, (1 - 2^-9) * 1.0) = 1.998046875 vs check cancellation with upd = -1.0:
    x_rtest = mx.stack(
        [
            mx.ones((1, H), dtype=mx.bfloat16),
            mx.zeros((1, H), dtype=mx.bfloat16),
            mx.zeros((1, H), dtype=mx.bfloat16),
        ],
        axis=1,
    )
    x_fr, _ = nc_gdp.wide_residual_write_read_norm(
        x_rtest,
        -mx.ones((1, H), dtype=mx.bfloat16),
        mx.zeros((3,), dtype=mx.float32),
        mx.zeros((3,), dtype=mx.float32),
        read_l,
        ones_h,
        max_forget=2.0**-8,
        eps=1e-5,
    )
    mx.eval(x_fw, x_fr)
    assert float(mx.min(x_fw[0, 0].astype(mx.float32))) > 3e-3
    assert float(mx.max(x_fr[0, 0].astype(mx.float32))) < -1e-3


# ===========================================================================
# 4. Family 2: DSA H=4 FP8 Indexer + 16:1 d=256 NoPE Sparse MQA Parity
# ===========================================================================


def _fp8_e4m3_lut_np() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            lut[b] = np.nan
        elif e == 0:
            lut[b] = s * (m / 512.0)
        else:
            lut[b] = s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
    return lut


def _dequant_kv_fp8_np(kv_cache_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode [T, 528] uint8 native FP8 KV cache into FP32 (K [T, 256], V [T, 256])."""
    lut = _fp8_e4m3_lut_np()
    T = kv_cache_u8.shape[0]
    scales = kv_cache_u8[:, 512:528].copy().view(np.float32).reshape(T, 4)
    k_raw = lut[kv_cache_u8[:, 0:256]]
    v_raw = lut[kv_cache_u8[:, 256:512]]
    K = np.concatenate([k_raw[:, :128] * scales[:, 0:1], k_raw[:, 128:] * scales[:, 1:2]], axis=-1)
    V = np.concatenate([v_raw[:, :128] * scales[:, 2:3], v_raw[:, 128:] * scales[:, 3:4]], axis=-1)
    return K, V


def _dequant_idx_k_fp8_np(k_idx_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lut = _fp8_e4m3_lut_np()
    T = k_idx_u8.shape[0]
    scales = k_idx_u8[:, 128:132].copy().view(np.float32).reshape(T)
    return lut[k_idx_u8[:, 0:128]], scales


def _ref_mqa_attend_np(
    q_f32: np.ndarray,
    K_f32: np.ndarray,
    V_f32: np.ndarray,
    q_pos: np.ndarray,
    topk_indices: np.ndarray | None,
    softmax_scale: float,
) -> np.ndarray:
    Q, Hq, D = q_f32.shape
    out = np.zeros((Q, Hq, D), dtype=np.float32)
    for qi in range(Q):
        qp = int(q_pos[qi])
        if topk_indices is None:
            idxs = np.arange(0, min(K_f32.shape[0], qp + 1), dtype=np.int32)
        else:
            raw = topk_indices[qi]
            idxs = raw[(raw >= 0) & (raw <= qp) & (raw < K_f32.shape[0])]
        if len(idxs) == 0:
            continue
        ks = K_f32[idxs]  # [S, 256]
        vs = V_f32[idxs]  # [S, 256]
        scores = (q_f32[qi] @ ks.T) * softmax_scale  # [16, S]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        out[qi] = probs @ vs
    return out


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_dsa_layernorm_fp8_cache_indexer_and_exact_topk(dtype: mx.Dtype) -> None:
    # Verify exact 5,280 B/tok trunk geometry constant (8 layers x 660 B/layer/tok)
    assert nc_dsa.KV_FP8_ROW_BYTES == 528
    assert nc_dsa.IDX_FP8_ROW_BYTES == 132
    assert 8 * nc_dsa.DSA_BYTES_PER_LAYER_PER_TOKEN == 5280

    rng = np.random.default_rng(404)
    # 1. LayerNorm at full D = 3072
    x = _rng_mx(rng, (4, 3072), dtype, scale=1.0)
    ln_w = _rng_mx(rng, (3072,), dtype, scale=0.4) + mx.array(1.0, dtype=dtype)
    ln_b = _rng_mx(rng, (3072,), dtype, scale=0.2)
    ln_out = nc_dsa.dsa_layernorm(x, ln_w, ln_b, eps=1e-6)
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    ln_ref = ((xf - mean) * mx.rsqrt(var + 1e-6) * ln_w.astype(mx.float32) + ln_b.astype(mx.float32)).astype(dtype)
    mx.eval(ln_out, ln_ref)
    tol = 3e-2 if dtype == mx.bfloat16 else 4e-3
    assert float(mx.max(mx.abs(ln_out.astype(mx.float32) - ln_ref.astype(mx.float32)))) < tol

    # 2. Indexer Q/K quant + 132 B/tok cache + 528 B/tok KV cache + scores + exact topk=2048
    kv_len = 2600
    Q = 6
    q_idx = _rng_mx(rng, (Q, 4, 128), dtype, scale=0.8)
    w_idx = _rng_mx(rng, (Q, 4), dtype, scale=0.5)
    k_idx_in = _rng_mx(rng, (kv_len, 128), dtype, scale=0.8)
    k_ln_w = _rng_mx(rng, (128,), dtype, scale=0.3) + mx.array(1.0, dtype=dtype)
    k_ln_b = _rng_mx(rng, (128,), dtype, scale=0.1)

    q_fp8, w_scaled = nc_dsa.dsa_indexer_q_quant(q_idx, w_idx)
    k_idx_cache = nc_dsa.dsa_indexer_k_norm_quant(k_idx_in, k_ln_w, k_ln_b, eps=1e-6)
    assert k_idx_cache.shape == (kv_len, 132) and k_idx_cache.dtype == mx.uint8

    # Query positions spanning dense (< 2048) and sparse (> 2048) causal boundaries!
    q_pos = mx.array([15, 512, 2047, 2048, 2400, kv_len - 1], dtype=mx.int32)
    scores_m = nc_dsa.dsa_indexer_scores(q_fp8, w_scaled, k_idx_cache, q_pos)
    topk_m = nc_dsa.dsa_topk_select(scores_m, q_pos, topk=2048)
    topk_stream = nc_dsa.dsa_indexer_select_topk(
        q_fp8, w_scaled, k_idx_cache, q_pos, topk=2048, q_tile=2
    )
    mx.eval(q_fp8, w_scaled, k_idx_cache, scores_m, topk_m, topk_stream)

    # Exact NumPy reference for scores from decoded FP8 tensors
    lut = _fp8_e4m3_lut_np()
    q_deq = lut[np.array(q_fp8)]  # [Q, 4, 128]
    k_deq, k_sc = _dequant_idx_k_fp8_np(np.array(k_idx_cache))  # [kv_len, 128], [kv_len]
    w_np = np.array(w_scaled)
    q_pos_np = np.array(q_pos)
    scores_np = np.array(scores_m)
    for qi in range(Q):
        dots = np.einsum("hd,kd->hk", q_deq[qi], k_deq)  # [4, kv_len]
        relu_dots = np.maximum(0.0, dots)
        ref_sc = np.einsum("h,hk->k", w_np[qi], relu_dots) * k_sc
        ref_sc[q_pos_np[qi] + 1 :] = -np.inf
        finite_mask = np.isfinite(ref_sc)
        assert np.max(np.abs(scores_np[qi, finite_mask] - ref_sc[finite_mask])) < 2e-4
        assert np.all(np.isneginf(scores_np[qi, ~finite_mask]))

    # Exact topk=2048 verification (set equality + causal bounds + exact match with streaming)
    topk_np = np.array(topk_m)
    assert np.array_equal(topk_np, np.array(topk_stream))
    for qi in range(Q):
        qp = int(q_pos_np[qi])
        valid = min(kv_len, qp + 1)
        row = topk_np[qi]
        if valid <= 2048:
            assert np.array_equal(row[:valid], np.arange(valid, dtype=np.int32))
            assert np.all(row[valid:] == -1)
        else:
            assert np.all((row >= 0) & (row <= qp))
            assert len(set(row.tolist())) == 2048
            # Exact threshold check against numpy sort
            valid_scores = scores_np[qi, :valid]
            kth = np.partition(valid_scores, valid - 2048)[valid - 2048]
            chosen_scores = valid_scores[row]
            assert np.all(chosen_scores >= kth)
            strictly_above = set(np.nonzero(valid_scores > kth)[0].tolist())
            assert strictly_above.issubset(set(row.tolist()))

    # Deliberate tie-breaking test on radix top-k
    tied = mx.zeros((1, 4096), dtype=mx.float32)
    tied_qpos = mx.array([4095], dtype=mx.int32)
    tied_idx = nc_dsa.dsa_topk_select(tied, tied_qpos, topk=2048)
    mx.eval(tied_idx)
    assert np.array_equal(np.array(tied_idx)[0], np.arange(2048, dtype=np.int32))


def _topk_reference(scores: np.ndarray, q_pos: np.ndarray, kv_len: int, k: int) -> np.ndarray:
    """Keys above the k-th largest in index order, then the lowest indices that tie with it."""
    out = np.full((scores.shape[0], k), -1, dtype=np.int32)
    for r, pos in enumerate(q_pos):
        n = max(0, min(kv_len, int(pos) + 1))
        if n <= k:
            out[r, :n] = np.arange(n)
            continue
        bits = scores[r, :n].view(np.uint32)
        key = np.where(np.isnan(scores[r, :n]), 0, np.where(bits >> 31, ~bits, bits ^ 0x80000000)).astype(np.uint32)
        cut = np.partition(key, n - k)[n - k]
        above, ties = np.flatnonzero(key > cut), np.flatnonzero(key == cut)
        out[r] = np.concatenate([above, ties[: k - above.size]])
    return out


def _topk_score_shapes(rng: np.random.Generator, q: int, n: int) -> Iterator[tuple[str, np.ndarray]]:
    base = rng.standard_normal((q, n)).astype(np.float32)
    yield "random", base
    yield "many ties", np.round(base * 2) / 2
    yield "two values", np.where(base > 0, 1.0, -1.0).astype(np.float32)
    yield "all equal", np.full((q, n), 0.75, dtype=np.float32)
    yield "zeros of both signs", np.where(base > 0, 0.0, -0.0).astype(np.float32)
    yield "mostly zero", np.where(base > 1.9, base, 0.0).astype(np.float32)
    blocks = base.copy()
    blocks[:, n // 5 : n // 2] = -np.inf
    blocks[:, -(n // 7) :] = -np.inf
    yield "blocks of -inf", blocks
    few = np.full((q, n), -np.inf, dtype=np.float32)
    few[:, rng.choice(n, 900, replace=False)] = 1.5
    yield "fewer finite scores than k", few
    odd = base.copy()
    odd[:, rng.choice(n, 700)] = np.nan
    odd[:, rng.choice(n, 50)] = np.inf
    yield "nan and inf", odd
    passage = base * 0.01  # high scores side by side: a few stripes hold most of the list
    passage[:, n // 3 : n // 3 + 2500] += 5
    yield "one hot passage", passage
    yield "a hot passage of ties", np.round(passage)
    recent = base.copy()
    recent[:, -3000:] += 4
    yield "the last part matters most", recent
    yield "rising", np.tile(np.arange(n, dtype=np.float32), (q, 1))
    yield "falling", np.tile(np.arange(n, 0, -1, dtype=np.float32), (q, 1))
    yield "any bits", rng.integers(0, 2**32, (q, n), dtype=np.uint64).astype(np.uint32).view(np.float32).copy()
    # The scores dsa_topk_bracket looks at say the opposite of the rest of the row,
    # so its range misses the cut and dsa_topk_cut has to search the row itself.
    span = np.arange(257, dtype=np.int64) * n >> 8
    seen = span[:-1] + ((np.arange(256) * 40503) & 0xFFFF) % np.diff(span)
    low, high = np.abs(base) + 10, -np.abs(base)
    low[:, seen], high[:, seen] = -5, 9
    yield "sample sees only losers", low
    yield "sample sees only winners", high


@pytest.mark.parametrize("kv_len", [2049, 4097, 4272, 8193, 17088, 34176, 65536, 65537, 68352, 136704])
def test_dsa_topk_split_route_returns_the_same_rows_in_the_same_order(kv_len: int) -> None:
    rng = np.random.default_rng(kv_len)
    stride = kv_len + 7  # a bank with room behind the live rows
    for case, q in enumerate((1, 3, 4, 6) if kv_len <= 34176 else (3,)):
        for name, scores in _topk_score_shapes(rng, q, stride):
            q_pos = np.arange(kv_len - q, kv_len)
            if case % 2:  # a query with no row, short rows, and one past the bank
                q_pos = np.array([-1, 2047, 2048, kv_len + 3, kv_len // 2, 5])[:q]
            want = _topk_reference(scores, q_pos, kv_len, 2048)
            sc, pos = mx.array(scores), mx.array(q_pos.astype(np.int32))
            for split in (True, False):
                got = nc_dsa.dsa_topk_select(sc, pos, topk=2048, kv_len=kv_len, split=split)
                assert np.array_equal(np.array(got), want), (name, q, split)


@pytest.mark.parametrize("kv_len", [12288, 12289, 16384])
def test_dsa_topk_picks_the_same_rows_for_a_whole_prefill_tile(kv_len: int) -> None:
    """A tile of a prompt chunk switches search past 12,288 keys. Its rows may be shorter than k."""
    q = 40
    q_pos = np.concatenate([np.arange(2038, 2058), np.arange(kv_len - 20, kv_len)])
    for name, scores in _topk_score_shapes(np.random.default_rng(kv_len), q, kv_len):
        nc_dsa.reset_route_counters()
        got = nc_dsa.dsa_topk_select(mx.array(scores), mx.array(q_pos.astype(np.int32)), topk=2048)
        assert np.array_equal(np.array(got), _topk_reference(scores, q_pos, kv_len, 2048)), name
        assert nc_dsa.route_counters()["dsa_topk_select_multi_tg"] == int(kv_len > 12288)


def test_dsa_select_ignores_reserve_rows_and_neighbour_queries() -> None:
    """A bank doubles its rows as it fills. Neither the spare rows nor the width may change a pick."""
    rng = np.random.default_rng(34176)
    live, q = 9000, 9
    q_fp8 = mx.array(rng.integers(0, 0x70, (q, 4, 128), dtype=np.uint8))
    weights = mx.array(rng.standard_normal((q, 4)).astype(np.float32))
    rows = rng.integers(0, 0x70, (live, 132), dtype=np.uint8) | (rng.integers(0, 2, (live, 132), dtype=np.uint8) << 7)
    rows[:, 128:] = np.frombuffer(np.float32(0.25).tobytes(), dtype=np.uint8)
    bank = np.full((4 * live, 132), 0xFF, dtype=np.uint8)  # NaN keys with NaN scales behind the live rows
    bank[:live] = rows
    pos = np.arange(live - q, live, dtype=np.int32)
    want = nc_dsa.dsa_indexer_select_topk(q_fp8, weights, mx.array(rows), mx.array(pos), topk=2048)
    want = np.array(want)
    assert np.all((want >= 0) & (want <= pos[:, None]))
    for width in (1, 3, 4, 6, 9):
        got = nc_dsa.dsa_indexer_select_topk(
            q_fp8[:width], weights[:width], mx.array(bank), mx.array(pos[:width]), topk=2048
        )
        assert np.array_equal(np.array(got), want[:width]), width
    scores = np.array(nc_dsa.dsa_indexer_scores(q_fp8, weights, mx.array(bank), mx.array(pos)))
    seen = np.arange(4 * live)[None, :] <= pos[:, None]
    assert np.all(np.isfinite(scores[seen])) and np.all(np.isneginf(scores[~seen]))


@pytest.mark.parametrize("tensor_units", [True, False])
def test_dsa_wide_prefill_scores_are_as_exact_as_the_decode_scores(tensor_units: bool, monkeypatch) -> None:
    """32 rows or more score on the tensor units where the Mac has them, else with matrix instructions.
    Each must sit within FP32 rounding of the exact sum, and may only swap picks that tie to that precision."""
    if not tensor_units:
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    rng = np.random.default_rng(512)
    live, q = 5003, 75  # neither fills its last tile
    signs = lambda shape: rng.integers(0, 2, shape, dtype=np.uint8) << 7
    q_np = rng.integers(0, 0x78, (q, 4, 128), dtype=np.uint8) | signs((q, 4, 128))
    w_np = rng.standard_normal((q, 4)).astype(np.float32)
    k_np = rng.integers(0, 0x78, (live, 128), dtype=np.uint8) | signs((live, 128))
    scale = np.exp2(rng.integers(-6, 3, live)).astype(np.float32)
    bank = np.full((live + 900, 132), 0xFF, dtype=np.uint8)  # reserve rows of NaN keys
    bank[:live] = np.concatenate([k_np, scale.view(np.uint8).reshape(live, 4)], axis=1)
    pos = np.concatenate([np.arange(2030, 2065), np.arange(live - q + 35, live)]).astype(np.int32)
    seen = np.arange(live)[None, :] <= pos[:, None]

    lut = _fp8_e4m3_lut_np().astype(np.float64)
    dots = np.einsum("qhd,kd->qhk", lut[q_np], lut[k_np])
    exact = np.einsum("qh,qhk->qk", w_np.astype(np.float64), np.maximum(dots, 0.0)) * scale
    size = np.einsum("qh,qhk->qk", np.abs(w_np), np.einsum("qhd,kd->qhk", np.abs(lut[q_np]), np.abs(lut[k_np]))) * scale

    args = [mx.array(q_np), mx.array(w_np), mx.array(bank), mx.array(pos)]
    nc_dsa.reset_route_counters()
    wide = np.array(nc_dsa.dsa_indexer_scores(*args))[:, :live]
    picks = np.array(nc_dsa.dsa_indexer_select_topk(*args, topk=2048))
    assert nc_dsa.route_counters()["dsa_indexer_scores_nax"] == (2 if nax_detect.nax_available() else 0)
    few = [[args[0][i : i + 5], args[1][i : i + 5], args[2], args[3][i : i + 5]] for i in range(0, q, 5)]
    narrow = np.concatenate([np.array(nc_dsa.dsa_indexer_scores(*part)) for part in few])[:, :live]
    for got in (wide, narrow):
        assert np.max((np.abs(got - exact) / size)[seen]) < 2.0**-21
    for r in range(q):
        if pos[r] < 2048:
            assert np.array_equal(picks[r], np.where(np.arange(2048) <= pos[r], np.arange(2048), -1))
            continue
        cut = np.argpartition(exact[r, : pos[r] + 1], -2048)[-2048]
        want = np.flatnonzero(exact[r, : pos[r] + 1] >= exact[r, cut])
        assert len(set(picks[r])) == 2048
        for k in set(want) ^ set(picks[r]):
            assert abs(exact[r, k] - exact[r, cut]) <= 2.0**-20 * (size[r, k] + size[r, cut])


@pytest.mark.parametrize("live", [40_000, 140_001])  # past the last length each scorer splits the same way
@pytest.mark.parametrize("rows, tensor_units", [(3, True), (40, True), (40, False)])
def test_dsa_search_reaches_every_token_of_a_long_chat(rows: int, tensor_units: bool, live: int, monkeypatch) -> None:
    """One nonzero number a key makes every score exact, whatever the order of the sum: a token that was skipped shows."""
    if not tensor_units:
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    one = 0x38  # 1.0 in FP8 E4M3
    q_np, w_np = np.zeros((rows, 4, 128), dtype=np.uint8), np.zeros((rows, 4), dtype=np.float32)
    q_np[:, 1, 77], w_np[:, 1] = one, 1.0
    want = np.random.default_rng(live).random(live, dtype=np.float32) + 0.5
    bank = np.full((live + 900, 132), 0xFF, dtype=np.uint8)  # reserve rows of NaN keys
    bank[:live, :128] = np.where(np.arange(128) == 77, one, 0)
    bank[:live, 128:] = want.view(np.uint8).reshape(live, 4)
    pos = np.arange(live - rows, live, dtype=np.int32)

    args = [mx.array(q_np), mx.array(w_np), mx.array(bank), mx.array(pos)]
    scores = np.array(nc_dsa.dsa_indexer_scores(*args))[:, :live]
    picks = np.array(nc_dsa.dsa_indexer_select_topk(*args, topk=2048))
    for r in range(rows):
        assert np.array_equal(scores[r, : pos[r] + 1], want[: pos[r] + 1])
    assert np.array_equal(picks, _topk_reference(np.broadcast_to(want, (rows, live)), pos, live, 2048))


def test_dsa_padded_score_stride_kv_bounds_and_cache_guards() -> None:
    """Verify padded score row stride, short-context clamp, oversize kv_len, and format guards."""
    # 1. Padded 2-row score matrix [2, 2050] with logical kv_len = 2049, topk = 2048:
    #    Row 0 padding = -inf; Row 1 valid scores descend from 2048..0, padding = +1e9.
    #    Row 1 MUST keep ID 0 (best score) and drop ID 2048 (and ignore padding ID 2049)!
    scores_np = np.full((2, 2050), -np.inf, dtype=np.float32)
    scores_np[0, :2048] = np.arange(2048, dtype=np.float32)
    scores_np[1, :2049] = np.arange(2048, -1, -1, dtype=np.float32)
    scores_np[1, 2049] = 1e9
    q_pos = mx.array([2047, 2048], dtype=mx.int32)
    sel = nc_dsa.dsa_topk_select(mx.array(scores_np), q_pos, topk=2048, kv_len=2049)
    mx.eval(sel)
    sel_np = np.array(sel)
    assert np.array_equal(sel_np[0], np.arange(2048, dtype=np.int32))
    row1_set = set(sel_np[1].tolist())
    assert len(row1_set) == 2048
    assert 0 in row1_set, "Padded score stride shifted row 1 and dropped best ID 0"
    assert 2048 not in row1_set, "Worst valid ID 2048 should have been dropped"
    assert 2049 not in row1_set, "Padding slot 2049 past kv_len=2049 leaked into selection"
    assert row1_set == set(range(2048))

    # 2. Short-context shortcut MUST clamp to min(pos + 1, kv_len)
    q_fp8_small = mx.zeros((4, 4, 128), dtype=mx.uint8)
    w_small = mx.ones((4, 4), dtype=mx.float32)
    k_idx_16 = mx.zeros((16, 132), dtype=mx.uint8)
    q_pos_clamp = mx.array([-1, 4, 10, 50], dtype=mx.int32)
    short_sel = nc_dsa.dsa_indexer_select_topk(
        q_fp8_small, w_small, k_idx_16, q_pos_clamp, kv_len=10, topk=32
    )
    mx.eval(short_sel)
    short_np = np.array(short_sel)
    assert np.all(short_np[0] == -1)
    assert np.array_equal(short_np[1, :5], np.arange(5, dtype=np.int32)) and np.all(short_np[1, 5:] == -1)
    assert np.array_equal(short_np[2, :10], np.arange(10, dtype=np.int32)) and np.all(short_np[2, 10:] == -1)
    assert np.array_equal(short_np[3, :10], np.arange(10, dtype=np.int32)) and np.all(short_np[3, 10:] == -1)

    # 3. Oversize / negative kv_len & cache format mixups rejected at host boundary (zero GPU dispatch!)
    nc_dsa.reset_route_counters()
    q_fp8_1 = mx.zeros((1, 4, 128), dtype=mx.uint8)
    w_1 = mx.ones((1, 4), dtype=mx.float32)
    q_pos_2048 = mx.array([2048], dtype=mx.int32)
    k_idx_2048 = mx.zeros((2048, 132), dtype=mx.uint8)
    kv_fp8_2048 = mx.zeros((2048, 528), dtype=mx.uint8)
    kv_mtp_16 = mx.zeros((16, 512), dtype=mx.bfloat16)
    q_mqa_1 = mx.zeros((1, 16, 256), dtype=mx.bfloat16)

    with pytest.raises(ValueError, match="out of bounds"):
        nc_dsa.dsa_indexer_scores(q_fp8_1, w_1, k_idx_2048, q_pos_2048, kv_len=2049)
    with pytest.raises(ValueError, match="out of bounds"):
        nc_dsa.dsa_indexer_scores(q_fp8_1, w_1, k_idx_2048, q_pos_2048, kv_len=-1)
    with pytest.raises(ValueError, match="out of bounds"):
        nc_dsa.dsa_topk_select(mx.array(scores_np), q_pos, topk=2048, kv_len=2051)
    with pytest.raises(ValueError, match="out of bounds"):
        nc_dsa.dsa_indexer_select_topk(q_fp8_1, w_1, k_idx_2048, q_pos_2048, kv_len=2049, topk=2048)
    with pytest.raises(ValueError, match="out of bounds"):
        nc_dsa.dsa_indexer_select_topk(q_fp8_1, w_1, k_idx_2048, q_pos_2048, kv_len=2049, topk=4096)
    with pytest.raises(ValueError, match="out of bounds"):
        nc_dsa.dsa_sparse_mqa_decode(q_mqa_1, kv_fp8_2048, q_pos_2048, kv_len=2049, kv_is_fp8=True)
    with pytest.raises(ValueError, match="out of bounds"):
        nc_dsa.dsa_sparse_mqa_prefill(q_mqa_1, kv_fp8_2048, q_pos_2048, kv_len=2049, kv_is_fp8=True)

    # Cache format mixups (16-bit MTP cache passed as FP8, wrong uint8 widths, FP8 passed as 16-bit)
    with pytest.raises(TypeError, match="uint8"):
        nc_dsa.dsa_sparse_mqa_decode(q_mqa_1, kv_mtp_16, mx.array([0], dtype=mx.int32), kv_is_fp8=True)
    with pytest.raises(TypeError, match="uint8"):
        nc_dsa.dsa_sparse_mqa_prefill(q_mqa_1, kv_mtp_16, mx.array([0], dtype=mx.int32), kv_is_fp8=True)
    with pytest.raises(ValueError, match="528"):
        nc_dsa.dsa_sparse_mqa_decode(
            q_mqa_1, mx.zeros((16, 512), dtype=mx.uint8), mx.array([0], dtype=mx.int32), kv_is_fp8=True
        )
    with pytest.raises(TypeError, match="bfloat16 or float16"):
        nc_dsa.dsa_sparse_mqa_decode(q_mqa_1, kv_fp8_2048, mx.array([0], dtype=mx.int32), kv_is_fp8=False)
    with pytest.raises(TypeError, match="uint8"):
        nc_dsa.dsa_indexer_scores(q_fp8_1, w_1, mx.zeros((16, 132), dtype=mx.bfloat16), mx.array([0], dtype=mx.int32))
    with pytest.raises(ValueError, match="132"):
        nc_dsa.dsa_indexer_scores(q_fp8_1, w_1, mx.zeros((16, 128), dtype=mx.uint8), mx.array([0], dtype=mx.int32))

    # Zero GPU dispatches occurred across all invalid calls!
    assert all(cnt == 0 for cnt in nc_dsa.route_counters().values())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_dsa_sparse_mqa_decode_and_dual_path_mma_prefill(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(505)
    kv_len = 2304
    topk = 2048
    Q = 12
    sm_scale = 1.0 / math.sqrt(256.0)

    k_raw = _rng_mx(rng, (kv_len, 256), dtype, scale=1.2)
    v_raw = _rng_mx(rng, (kv_len, 256), dtype, scale=0.8)
    kv_fp8 = nc_dsa.dsa_kv_fp8_quant(k_raw, v_raw)
    assert kv_fp8.shape == (kv_len, 528) and kv_fp8.dtype == mx.uint8

    q = _rng_mx(rng, (Q, 16, 256), dtype, scale=0.6)
    q_pos = mx.array([kv_len - Q + i for i in range(Q)], dtype=mx.int32)

    packed = mx.concatenate([q.reshape(Q, -1), k_raw[-Q:], v_raw[-Q:]], axis=-1)[None, ...]
    prepared, rows, positions, end = nc_dsa.dsa_prepare_qkv(packed, mx.array(kv_len - Q))
    assert mx.array_equal(prepared.view(mx.uint16), q.view(mx.uint16)).item()
    assert mx.array_equal(rows[0], kv_fp8[-Q:]).item()
    assert mx.array_equal(positions, q_pos).item()
    assert end.item() == kv_len

    # Synthetic valid causal sparse top-2048 indices per query
    topk_np = np.full((Q, topk), -1, dtype=np.int32)
    for qi in range(Q):
        qp = int(q_pos[qi])
        perm = rng.choice(qp + 1, size=topk, replace=False).astype(np.int32)
        topk_np[qi] = perm
    topk_mx = mx.array(topk_np)

    mx.eval(kv_fp8, q, q_pos, topk_mx)
    K_deq, V_deq = _dequant_kv_fp8_np(np.array(kv_fp8))
    ref_sparse = _ref_mqa_attend_np(
        np.array(q.astype(mx.float32)), K_deq, V_deq, np.array(q_pos), topk_np, sm_scale
    )

    # 1. Decode single-split & split-KV=8
    out_dec1 = nc_dsa.dsa_sparse_mqa_decode(q[:4], kv_fp8, q_pos[:4], topk_indices=topk_mx[:4], split_kv=1)
    out_dec8 = nc_dsa.dsa_sparse_mqa_decode(q[:4], kv_fp8, q_pos[:4], topk_indices=topk_mx[:4], split_kv=8)
    # 2. Prefill MMA: BOTH M5 NAX MPP (use_mpp=True) AND M1-M4 Portable SIMD (use_mpp=False)
    out_pre_mpp = nc_dsa.dsa_sparse_mqa_prefill(q, kv_fp8, q_pos, topk_indices=topk_mx, use_mpp=True)
    out_pre_simd = nc_dsa.dsa_sparse_mqa_prefill(q, kv_fp8, q_pos, topk_indices=topk_mx, use_mpp=False)
    mx.eval(out_dec1, out_dec8, out_pre_mpp, out_pre_simd)

    tol_dec = 2e-2 if dtype == mx.bfloat16 else 3e-3
    tol_mma = 3e-2 if dtype == mx.bfloat16 else 6e-3
    assert np.max(np.abs(np.array(out_dec1.astype(mx.float32)) - ref_sparse[:4])) < tol_dec
    assert np.max(np.abs(np.array(out_dec8.astype(mx.float32)) - ref_sparse[:4])) < tol_dec
    assert np.max(np.abs(np.array(out_pre_mpp.astype(mx.float32)) - ref_sparse)) < tol_mma
    assert np.max(np.abs(np.array(out_pre_simd.astype(mx.float32)) - ref_sparse)) < tol_mma

    # 3. BF16/FP16 KV cache mode (MTP layer with fp8_kv_cache: false) + dense mode
    kv_f16 = mx.concatenate([k_raw[:128], v_raw[:128]], axis=-1)  # [128, 512]
    q_pos_d = mx.array([31, 63, 95, 127], dtype=mx.int32)
    out_mtp_dec = nc_dsa.dsa_sparse_mqa_decode(
        q[:4], kv_f16, q_pos_d, topk_indices=None, kv_is_fp8=False, split_kv=2
    )
    out_mtp_pre = nc_dsa.dsa_sparse_mqa_prefill(
        q[:4], kv_f16, q_pos_d, topk_indices=None, kv_is_fp8=False, use_mpp=False
    )
    mx.eval(out_mtp_dec, out_mtp_pre, kv_f16)
    ref_dense = _ref_mqa_attend_np(
        np.array(q[:4].astype(mx.float32)),
        np.array(k_raw[:128].astype(mx.float32)),
        np.array(v_raw[:128].astype(mx.float32)),
        np.array(q_pos_d),
        None,
        sm_scale,
    )
    assert np.max(np.abs(np.array(out_mtp_dec.astype(mx.float32)) - ref_dense)) < tol_dec
    assert np.max(np.abs(np.array(out_mtp_pre.astype(mx.float32)) - ref_dense)) < tol_mma


# ===========================================================================
# 5. Family 3: Native MXFP4 Latent MoE (NAX + Portable SIMD + Paired Dedup)
# ===========================================================================


def _ref_mxfp4_latent_moe(
    z: mx.array,
    w1_q_u32: mx.array,
    w1_s: mx.array,
    w2_q_u32: mx.array,
    w2_s: mx.array,
    topk_ids: mx.array,
    topk_weights: mx.array,
    norm_w: mx.array,
    *,
    clamp_scale: float = 16.0,
    eps: float = 1e-5,
) -> mx.array:
    """Exact pure-MLX FP32 reference for MXFP4 768->4096->768 + clamped_relu2 + post-agg RMSNorm."""
    dtype = z.dtype
    T, D = z.shape
    top_k = topk_ids.shape[1]
    w1_f = mx.dequantize(w1_q_u32, w1_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    w2_f = mx.dequantize(w2_q_u32, w2_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    z_f = z.astype(mx.float32)
    w_f = topk_weights.astype(mx.float32)
    out_rows = []
    for t in range(T):
        acc = mx.zeros((D,), dtype=mx.float32)
        for k_i in range(top_k):
            eid = int(topk_ids[t, k_i])
            h = z_f[t] @ w1_f[eid].T
            clamped = (clamp_scale * mx.tanh(h / clamp_scale)).astype(dtype).astype(mx.float32)
            act = mx.maximum(clamped, 0.0) ** 2
            act_io = act.astype(dtype).astype(mx.float32)
            y = (act_io @ w2_f[eid].T).astype(dtype).astype(mx.float32)
            acc = acc + w_f[t, k_i] * y
        # Post-aggregation learned latent RMSNorm (strictly AFTER expert sum!)
        inv_rms = mx.rsqrt(mx.mean(acc * acc) + eps)
        out_rows.append((acc * inv_rms * norm_w.astype(mx.float32)).astype(dtype))
    return mx.stack(out_rows, axis=0)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_moe_router_and_mxfp4_latent_all_paths(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(606)

    # 1. Exact 512E top-10 NORMALIZED_SIGMOID + score-space bias router parity (FP32 logits directly!)
    T_r, E_r, top_k = 4, 512, 10
    logits_f32 = mx.array(rng.standard_normal((T_r, E_r)).astype(np.float32) * 1.5, dtype=mx.float32)
    biases = mx.array(rng.uniform(-0.3, 0.3, size=(E_r,)).astype(np.float32))
    ids_m, wts_m = nc_moe.moe_router_topk(logits_f32, biases, top_k=top_k, routed_scale=3.16, bias_space="score")
    ids, weights, groups = nc_moe.moe_router_topk(
        logits_f32, biases, top_k=top_k, routed_scale=3.16, bias_space="score", paired=True
    )
    assert mx.array_equal(ids, ids_m).item()
    assert mx.array_equal(weights, wts_m).item()
    for actual, expected in zip(groups, nc_moe.moe_build_paired_worklist(ids_m), strict=True):
        assert mx.array_equal(actual, expected).item()
    scores_r = mx.sigmoid(logits_f32)
    keys_r = scores_r + biases[None, :]
    order = mx.argsort(-keys_r, axis=-1)[:, :top_k].astype(mx.int32)
    sel_sc = mx.take_along_axis(scores_r, order, axis=-1)
    wts_r = sel_sc / mx.sum(sel_sc, axis=-1, keepdims=True) * 3.16
    mx.eval(ids_m, wts_m, order, wts_r)
    assert np.array_equal(np.array(ids_m), np.array(order))
    assert float(mx.max(mx.abs(wts_m - wts_r))) < 1e-5

    # Close-pair FP32 precision check:
    # Slots 0..8 = 2.0, slot 9 = 1.0 (+ bias 1e-5), slot 10 = 1.0 + 2^-12 (bias 0), rest = -2.0.
    # BF16/FP16 pre-rounding collapses slot 10 to 1.0 and picks slot 9; FP32 MUST pick slot 10!
    close_logits_np = np.full((1, 512), -2.0, dtype=np.float32)
    close_logits_np[0, :9] = 2.0
    close_logits_np[0, 9] = 1.0
    close_logits_np[0, 10] = 1.0 + (2.0**-12)
    close_bias_np = np.zeros((512,), dtype=np.float32)
    close_bias_np[9] = 1e-5
    close_ids, close_wts = nc_moe.moe_router_topk(
        mx.array(close_logits_np, dtype=mx.float32),
        mx.array(close_bias_np, dtype=mx.float32),
        top_k=10,
        routed_scale=3.16,
        bias_space="score",
    )
    mx.eval(close_ids, close_wts)
    close_ids_list = np.array(close_ids)[0].tolist()
    assert close_ids_list == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10], (
        f"FP32 close-pair router picked {close_ids_list}, expected slot 10 instead of slot 9"
    )

    # Also verify exact power-of-two rescaling in MXFP4 panel on repeating [1, 3] . [-3, 1] * (1/8) == 0.0
    x_zero = mx.array(np.tile(np.array([1.0, 3.0], dtype=np.float32), 384).reshape(1, 768)).astype(dtype)
    # E2M1 nibble encoding: -3.0 -> 0xD (low nibble), +1.0 -> 0x2 (high nibble) => byte 0x2D
    w1_zero_u8 = mx.full((2, 64, 384), 0x2D, dtype=mx.uint8)
    w1_zero_sc = mx.full((2, 64, 24), 124, dtype=mx.uint8)  # 2^(124 - 127) = 1/8
    ids_zero = mx.zeros((1, 1), dtype=mx.int32)
    up_paired = nc_moe.moe_mxfp4_up_act(x_zero, w1_zero_u8, w1_zero_sc, ids_zero, apply_act=False)
    assert float(mx.max(mx.abs(up_paired.astype(mx.float32)))) == 0.0
    tensor_units = nax_detect.nax_hardware_available()

    # 2. Exact MXFP4 768 -> 4096 -> 768 Latent MoE parity across:
    #    - Paired-expert dedup (M=1..4)
    #    - M5 NAX MPP panel (M=1, 2, 4), where there are tensor units
    # Use E=16 synthetic expert bank at EXACT Nano inner dims 768 -> 4096 -> 768 (top_k=10)
    # so paired-expert dedup gets heavy multi-row overlap across M=4 verify rows!
    E, D_lat, D_mid = 16, 768, 4096
    w1_bf = _rng_mx(rng, (E, D_mid, D_lat), mx.bfloat16, scale=0.08)
    w2_bf = _rng_mx(rng, (E, D_lat, D_mid), mx.bfloat16, scale=0.05)
    w1_q_u32, w1_s = mx.quantize(w1_bf, group_size=32, bits=4, mode="mxfp4")
    w2_q_u32, w2_s = mx.quantize(w2_bf, group_size=32, bits=4, mode="mxfp4")
    # Also test native safetensors uint8 layout [E, N, K/2]
    w1_q_u8 = w1_q_u32.view(mx.uint8).reshape(E, D_mid, D_lat // 2)
    w2_q_u8 = w2_q_u32.view(mx.uint8).reshape(E, D_lat, D_mid // 2)
    norm_w = _rng_mx(rng, (D_lat,), dtype, scale=0.4) + mx.array(1.0, dtype=dtype)
    mx.eval(w1_q_u32, w1_s, w2_q_u32, w2_s, w1_q_u8, w2_q_u8, norm_w)

    for M in (1, 2, 4):
        z = _rng_mx(rng, (M, D_lat), dtype, scale=0.5)
        r_logits = _rng_mx(rng, (M, E), dtype, scale=1.2)
        t_ids, t_wts = nc_moe.moe_router_topk(r_logits, None, top_k=top_k, routed_scale=3.16)
        mx.eval(z, t_ids, t_wts)

        # Verify paired worklist deduplicates repeated experts when M >= 2
        w_eid, w_cnt, _, _ = nc_moe.moe_build_paired_worklist(t_ids)
        mx.eval(w_eid, w_cnt)
        active_items = int(np.sum(np.array(w_eid) >= 0))
        total_packed = int(np.sum(np.array(w_cnt)))
        assert total_packed == M * top_k
        if M == 4:
            assert active_items < M * top_k, "Expected paired dedup to merge overlapping experts"

        ref = _ref_mxfp4_latent_moe(z, w1_q_u32, w1_s, w2_q_u32, w2_s, t_ids, t_wts, norm_w)
        # Path A: Paired-expert deduplicated decode/verify (using uint8 HF layout)
        out_paired = nc_moe.moe_mxfp4_latent_forward(
            z, w1_q_u8, w1_s, w2_q_u8, w2_s, t_ids, t_wts, norm_w
        )
        if M == 4:
            from mtplx.quant_hadamard import fwht_block

            signs = mx.where(mx.arange(D_lat) % 5 == 0, -1, 1).astype(mx.int8)
            rotated = nc_moe.moe_mxfp4_latent_forward(
                z, w1_q_u8, w1_s, w2_q_u8, w2_s, t_ids, t_wts, norm_w, output_signs=signs
            )
            expected = fwht_block(out_paired, 32, signs)
            assert mx.array_equal(rotated.view(mx.uint16), expected.view(mx.uint16)).item()
        mx.eval(ref, out_paired)

        ref_np = np.array(ref.astype(mx.float32))
        tol_paired = 6e-2 if dtype == mx.bfloat16 else 1.5e-2
        tol_panel = 8e-2 if dtype == mx.bfloat16 else 2e-2
        assert np.max(np.abs(np.array(out_paired.astype(mx.float32)) - ref_np)) < tol_paired
        if tensor_units:
            # Path B: the sorted prompt pass on tensor units (using uint32 MLX layout zero-copy)
            out_mpp = nc_moe.moe_mxfp4_latent_forward(
                z, w1_q_u32, w1_s, w2_q_u32, w2_s, t_ids, t_wts, norm_w, wide=True
            )
            assert np.max(np.abs(np.array(out_mpp.astype(mx.float32)) - ref_np)) < tol_panel


# ===========================================================================
# 6. Family 4: Fused BF16->FP32 LM Head & Class-B Lossless Draft Shortlist
# ===========================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_lm_head_f32_and_class_b_lossless_shortlist(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(707)
    V, K = 4096, 3072
    w_full = _rng_mx(rng, (V, K), dtype, scale=0.15)
    x_dec = _rng_mx(rng, (3, K), dtype, scale=0.5)
    x_tile = _rng_mx(rng, (16, K), dtype, scale=0.5)
    mx.eval(w_full, x_dec, x_tile)

    # 1. Full BF16/FP16 -> FP32 LM head: M=1 decode GEMV + M>=2 auto-tiled MMA
    ref_dec = x_dec.astype(mx.float32) @ w_full.astype(mx.float32).T
    ref_tile = x_tile.astype(mx.float32) @ w_full.astype(mx.float32).T
    out_dec = nc_lm.lm_head_f32(x_dec, w_full, force_tiled=False)
    out_wide = nc_lm.lm_head_f32(x_tile, w_full)
    out_mpp = nc_lm.lm_head_f32(x_tile, w_full, use_mpp=True, force_tiled=True)
    out_simd = nc_lm.lm_head_f32(x_tile, w_full, use_mpp=False, force_tiled=True)
    mx.eval(ref_dec, ref_tile, out_dec, out_wide, out_mpp, out_simd)

    assert (
        out_dec.dtype == mx.float32
        and out_wide.dtype == mx.float32
        and out_mpp.dtype == mx.float32
        and out_simd.dtype == mx.float32
    )
    assert float(mx.max(mx.abs(out_dec - ref_dec))) < 2e-4
    assert float(mx.max(mx.abs(out_wide - ref_tile))) < 2e-4
    assert float(mx.max(mx.abs(out_mpp - ref_tile))) < 5e-3
    assert float(mx.max(mx.abs(out_simd - ref_tile))) < 5e-3

    # Identical-row M=1 vs M=9 greedy parity check:
    # x[:3] = [1, 3, 1], w[0,:3] = [1, 0, 1/8192], w[1,:3] = [0, 1/4, 1/4].
    # Exact logits are [1.0001220703125, 1.0], winning token 0 at BOTH M=1 and M=9!
    x1_np = np.zeros((1, K), dtype=np.float32)
    x1_np[0, :3] = [1.0, 3.0, 1.0]
    w_cmp_np = np.zeros((64, K), dtype=np.float32)
    w_cmp_np[0, :3] = [1.0, 0.0, 1.0 / 8192.0]
    w_cmp_np[1, :3] = [0.0, 0.25, 0.25]
    x1_cmp = mx.array(x1_np, dtype=mx.float32).astype(dtype)
    x9_cmp = mx.repeat(x1_cmp, 9, axis=0)
    w_cmp = mx.array(w_cmp_np, dtype=mx.float32).astype(dtype)
    nc_lm.reset_route_counters()
    logits_m1 = nc_lm.lm_head_f32(x1_cmp, w_cmp)
    logits_m9 = nc_lm.lm_head_f32(x9_cmp, w_cmp)
    logits_m9_mpp = nc_lm.lm_head_f32(x9_cmp, w_cmp, use_mpp=True, force_tiled=True)
    logits_m9_simd = nc_lm.lm_head_f32(x9_cmp, w_cmp, use_mpp=False, force_tiled=True)
    mx.eval(logits_m1, logits_m9, logits_m9_mpp, logits_m9_simd)
    rc_lm = nc_lm.route_counters()
    # 64 outputs are a single tile, so nine rows stay on the direct kernel unless told otherwise.
    assert rc_lm["lm_head_f32_decode"] == 2
    assert rc_lm["lm_head_f32_tiled_mpp"] + rc_lm["lm_head_f32_tiled_simd"] == 2
    assert float(logits_m1[0, 0]) == 1.0001220703125 and float(logits_m1[0, 1]) == 1.0
    assert float(mx.max(mx.abs(logits_m9 - logits_m1))) == 0.0
    assert np.all(np.argmax(np.array(logits_m9), axis=-1) == 0)
    assert float(mx.max(mx.abs(logits_m9_mpp[:, :2] - logits_m1[:, :2]))) == 0.0
    assert float(mx.max(mx.abs(logits_m9_simd[:, :2] - logits_m1[:, :2]))) == 0.0
    assert np.all(np.argmax(np.array(logits_m9_mpp), axis=-1) == 0)
    assert np.all(np.argmax(np.array(logits_m9_simd), axis=-1) == 0)

    # 2. Draft-only 2-bit and 4-bit shortlist + exact top-32 rerank
    for bits in (2, 4):
        wq, sc, bi = nc_lm.quantize_shortlist_head(w_full, bits=bits, group_size=64)
        cand_ids, coarse_vals = nc_lm.lm_head_shortlist_q24(
            x_dec, wq, sc, bi, bits=bits, group_size=64, top_r=32
        )
        # Verify coarse shortlist matches exact FP32 affine dequantization (scale_f32 * q + bias_f32)
        wq_np = np.array(wq)
        sc_np = np.array(sc.astype(mx.float32))
        bi_np = np.array(bi.astype(mx.float32))
        x_np = np.array(x_dec.astype(mx.float32))
        vals_per_word = 32 // bits
        mask = (1 << bits) - 1
        q_unpacked = np.empty((V, K), dtype=np.float32)
        for j in range(vals_per_word):
            q_unpacked[:, j::vals_per_word] = (wq_np >> (j * bits)) & mask
        w_exact_f32 = (q_unpacked.reshape(V, -1, 64) * sc_np[:, :, None] + bi_np[:, :, None]).reshape(V, K)
        coarse_ref_np = x_np @ w_exact_f32.T
        mx.eval(cand_ids, coarse_vals)
        cand_np = np.array(cand_ids)
        vals_np = np.array(coarse_vals)
        chosen_ref = np.take_along_axis(coarse_ref_np, cand_np, axis=-1)
        assert float(np.max(np.abs(vals_np - chosen_ref))) < 1e-4
        # Verify global top-32 set matches exact top-32 of coarse_ref_np
        ref_top32 = np.argsort(-coarse_ref_np, axis=-1)[:, :32]
        for m in range(3):
            kth = coarse_ref_np[m, ref_top32[m, -1]]
            assert float(np.min(chosen_ref[m])) >= kth - 1e-4

        # Exact top-32 rerank & normalized proposal distribution
        sorted_ids, exact_logits, cand_probs = nc_lm.draft_shortlist_rerank(
            x_dec,
            w_full,
            wq,
            sc,
            bi,
            bits=bits,
            group_size=64,
            top_r=32,
            temperature=1.0,
            top_p=1.0,
            min_p=0.005,
            top_k=0,
        )
        ref_at_ids = mx.take_along_axis(ref_dec, sorted_ids, axis=-1)
        mx.eval(sorted_ids, exact_logits, cand_probs, ref_at_ids)
        assert float(mx.max(mx.abs(exact_logits - ref_at_ids))) < 2e-4
        assert float(mx.max(mx.abs(mx.sum(cand_probs, axis=-1) - 1.0))) < 1e-6

        # 3. Class-B Lossless Speculative Verification Identity Proof (normal + deliberate miss!)
        # Deliberately spike an out-of-shortlist token in target logits to prove exact recovery!
        target_spiked = np.array(ref_dec)
        for m in range(3):
            in_set = set(np.array(sorted_ids[m]).tolist())
            missed_tok = next(v for v in range(V) if v not in in_set)
            target_spiked[m, missed_tok] = float(np.max(target_spiked[m])) + 4.0
        target_mx = mx.array(target_spiked, dtype=mx.float32)

        for temp in (1.0, 0.0):
            q_cand = (
                cand_probs
                if temp > 0
                else nc_lm.apply_native_sampling_probs(exact_logits, temperature=0.0)
            )
            ver = nc_lm.exact_speculative_verify_probs(
                target_mx,
                sorted_ids,
                q_cand,
                temperature=temp,
                top_p=1.0,
                min_p=0.005,
                top_k=0,
            )
            p_full = ver["target_probs"]
            q_full = ver["draft_full_probs"]
            acc_p = ver["accept_probs"]
            res_p = ver["residual_probs"]
            e_acc = ver["expected_accept"]

            # Validate returned acceptance ratios directly AND reconstruct marginal distribution from them!
            p_at_cand = mx.take_along_axis(p_full, sorted_ids, axis=-1)
            expected_ratios = mx.where(
                q_cand > 0.0,
                mx.minimum(mx.ones_like(q_cand), p_at_cand / mx.maximum(q_cand, 1e-30)),
                mx.zeros_like(q_cand),
            )
            acc_mass_cand = q_cand * acc_p
            e_acc_from_ratios = mx.sum(acc_mass_cand, axis=-1)
            p_acc_via_ratios = mx.zeros_like(p_full)
            row_idx = mx.broadcast_to(mx.arange(3, dtype=mx.int32).reshape(3, 1), sorted_ids.shape)
            p_acc_via_ratios = p_acc_via_ratios.at[row_idx, sorted_ids].add(acc_mass_cand)
            p_spec_via_ratios = p_acc_via_ratios + (1.0 - e_acc_from_ratios)[:, None] * res_p
            p_spec = mx.minimum(p_full, q_full) + (1.0 - e_acc)[:, None] * res_p
            mx.eval(
                p_full, acc_p, expected_ratios, e_acc, e_acc_from_ratios, p_spec_via_ratios, p_spec
            )
            assert float(mx.min(acc_p)) >= 0.0 and float(mx.max(acc_p)) <= 1.0
            assert float(mx.max(mx.abs(acc_p - expected_ratios))) < 1e-6
            assert float(mx.max(mx.abs(e_acc_from_ratios - e_acc))) < 1e-6
            assert float(mx.max(mx.abs(p_spec_via_ratios - p_full))) < 1e-6
            assert float(mx.max(mx.abs(p_spec - p_full))) < 1e-6


def test_lm_head_shortlist_and_rerank_host_guards() -> None:
    """Verify cheap host shape/dtype guards reject mismatched shortlist/rerank buffers before dispatch."""
    V, K = 512, 3072
    w_full = mx.zeros((V, K), dtype=mx.bfloat16)
    wq2, sc2, bi2 = nc_lm.quantize_shortlist_head(w_full, bits=2, group_size=64)
    x = mx.zeros((1, K), dtype=mx.bfloat16)
    cand_ids = mx.zeros((1, 32), dtype=mx.int32)
    mx.eval(wq2, sc2, bi2)

    nc_lm.reset_route_counters()
    # 2-bit packed head (192 words) scanned as 4-bit (expects 384 words) MUST fail before dispatch
    with pytest.raises(ValueError, match="w_packed width"):
        nc_lm.lm_head_shortlist_q24(x, wq2, sc2, bi2, bits=4, group_size=64, top_r=32)
    # Wrong group_size (scales/biases built for gs=64 -> 48 groups, passed as gs=32 -> expects 96)
    with pytest.raises(ValueError, match="scales shape"):
        nc_lm.lm_head_shortlist_q24(x, wq2, sc2, bi2, bits=2, group_size=32, top_r=32)
    # Wrong biases shape
    with pytest.raises(ValueError, match="biases shape"):
        nc_lm.lm_head_shortlist_q24(x, wq2, sc2, mx.zeros((V, 24), dtype=mx.bfloat16), bits=2, group_size=64)
    # Wrong w_packed dtype
    with pytest.raises(TypeError, match="uint32"):
        nc_lm.lm_head_shortlist_q24(x, wq2.view(mx.uint8), sc2, bi2, bits=2, group_size=64)
    # Mismatched rerank K width
    with pytest.raises(ValueError, match="weight_full K"):
        nc_lm.lm_head_exact_rerank(mx.zeros((1, 2048), dtype=mx.bfloat16), w_full, cand_ids)
    # Mismatched cand_ids batch shape
    with pytest.raises(ValueError, match="leading shape"):
        nc_lm.lm_head_exact_rerank(x, w_full, mx.zeros((2, 32), dtype=mx.int32))

    # Zero GPU dispatches occurred across all invalid calls!
    assert all(cnt == 0 for cnt in nc_lm.route_counters().values())


# ===========================================================================
# 7. GPU Micro-Latency Sanity Benchmark (Serialized, Tiny Memory Footprint)
# ===========================================================================


def _bench_ms(fn, *, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def test_nemochonk_gpu_micro_latencies() -> None:
    rng = np.random.default_rng(909)
    nc_gdp.reset_route_counters()
    nc_dsa.reset_route_counters()
    nc_moe.reset_route_counters()
    nc_lm.reset_route_counters()

    # 1. GDP H=3 decode/verify (24h qk=128 v=64 H=3) & O(1) rollback
    s0 = _rng_mx(rng, (1, 24, 64, 128), mx.float32, scale=0.1)
    q = _rng_mx(rng, (1, 4, 24, 128), mx.bfloat16, scale=0.5)
    k = _rng_mx(rng, (1, 4, 24, 3, 128), mx.bfloat16, scale=0.5)
    v = _rng_mx(rng, (1, 4, 24, 3, 64), mx.bfloat16, scale=0.5)
    dec = mx.full((1, 4, 24), 0.95, dtype=mx.float32)
    bet = mx.full((1, 4, 24, 3), 0.3, dtype=mx.float32)
    _, _, snaps = nc_gdp.gdp_householder_h3(s0, q, k, v, dec, bet, capture_snapshots=True)
    conv_hist = _rng_mx(rng, (1, 7, 16896), mx.bfloat16, scale=0.2)
    n_acc = mx.array([2], dtype=mx.int32)
    mx.eval(snaps, conv_hist, n_acc)

    gdp_h3_t4_ms = _bench_ms(
        lambda: nc_gdp.gdp_householder_h3(s0, q, k, v, dec, bet, capture_snapshots=True)
    )
    gdp_rb_ms = _bench_ms(
        lambda: nc_gdp.gdp_rollback_o1(snaps, n_acc, conv_history=conv_hist, conv_state_len=3)
    )

    # 2. DSA FP8 indexer (kv_len=8192) + topk=2048 + 16:1 d=256 sparse MQA decode
    kv_len = 8192
    kv_fp8 = nc_dsa.dsa_kv_fp8_quant(
        _rng_mx(rng, (kv_len, 256), mx.bfloat16, scale=0.8),
        _rng_mx(rng, (kv_len, 256), mx.bfloat16, scale=0.8),
    )
    k_idx_fp8 = nc_dsa.dsa_indexer_k_norm_quant(
        _rng_mx(rng, (kv_len, 128), mx.bfloat16, scale=0.8),
        mx.ones((128,), dtype=mx.bfloat16),
        mx.zeros((128,), dtype=mx.bfloat16),
    )
    q_idx_fp8, w_idx_sc = nc_dsa.dsa_indexer_q_quant(
        _rng_mx(rng, (1, 4, 128), mx.bfloat16, scale=0.6),
        mx.ones((1, 4), dtype=mx.bfloat16),
    )
    q_mqa = _rng_mx(rng, (1, 16, 256), mx.bfloat16, scale=0.6)
    q_pos = mx.array([kv_len - 1], dtype=mx.int32)
    scores = nc_dsa.dsa_indexer_scores(q_idx_fp8, w_idx_sc, k_idx_fp8, q_pos)
    topk_idx = nc_dsa.dsa_topk_select(scores, q_pos, topk=2048)
    mx.eval(kv_fp8, k_idx_fp8, q_idx_fp8, w_idx_sc, q_mqa, topk_idx)

    dsa_idx_ms = _bench_ms(
        lambda: nc_dsa.dsa_indexer_select_topk(q_idx_fp8, w_idx_sc, k_idx_fp8, q_pos, topk=2048)
    )
    dsa_mqa_ms = _bench_ms(
        lambda: nc_dsa.dsa_sparse_mqa_decode(q_mqa, kv_fp8, q_pos, topk_indices=topk_idx)
    )

    # 3. MXFP4 Latent MoE (exact active 768->4096->768, top_k=10, M=1 & M=4 paired-dedup)
    E_bench = 24
    w1_q, w1_s = mx.quantize(_rng_mx(rng, (E_bench, 4096, 768), mx.bfloat16, 0.08), 32, 4, "mxfp4")
    w2_q, w2_s = mx.quantize(_rng_mx(rng, (E_bench, 768, 4096), mx.bfloat16, 0.05), 32, 4, "mxfp4")
    nw_moe = mx.ones((768,), dtype=mx.bfloat16)
    z1 = _rng_mx(rng, (1, 768), mx.bfloat16, 0.5)
    z4 = _rng_mx(rng, (4, 768), mx.bfloat16, 0.5)
    ids1 = mx.arange(10, dtype=mx.int32).reshape(1, 10)
    ids4 = mx.array([[i % 16 for i in range(r * 4, r * 4 + 10)] for r in range(4)], dtype=mx.int32)
    wts1 = mx.full((1, 10), 0.316, dtype=mx.float32)
    wts4 = mx.full((4, 10), 0.316, dtype=mx.float32)
    mx.eval(w1_q, w1_s, w2_q, w2_s, z1, z4, ids1, ids4, wts1, wts4)

    moe_m1_ms = _bench_ms(
        lambda: nc_moe.moe_mxfp4_latent_forward(z1, w1_q, w1_s, w2_q, w2_s, ids1, wts1, nw_moe)
    )
    moe_m4_ms = _bench_ms(
        lambda: nc_moe.moe_mxfp4_latent_forward(z4, w1_q, w1_s, w2_q, w2_s, ids4, wts4, nw_moe)
    )

    # 4. LM Head BF16->FP32 vs 2-bit shortlist + exact top-32 rerank (V=32768, K=3072)
    w_lm = _rng_mx(rng, (32768, 3072), mx.bfloat16, 0.1)
    wq2, sc2, bi2 = nc_lm.quantize_shortlist_head(w_lm, bits=2, group_size=64)
    x_lm = _rng_mx(rng, (1, 3072), mx.bfloat16, 0.5)
    mx.eval(w_lm, wq2, sc2, bi2, x_lm)

    lm_full_ms = _bench_ms(lambda: nc_lm.lm_head_f32(x_lm, w_lm))
    lm_q2_ms = _bench_ms(
        lambda: nc_lm.draft_shortlist_rerank(x_lm, w_lm, wq2, sc2, bi2, bits=2, group_size=64, top_r=32)
    )

    # Assert all route counters engaged cleanly and latencies are finite & fast
    assert nc_gdp.route_counters()["gdp_rollback_o1"] > 0
    assert nc_dsa.route_counters()["dsa_topk_select"] > 0
    assert nc_moe.route_counters()["moe_up_act_paired"] > 0
    assert nc_lm.route_counters()["shortlist_q2"] > 0
    assert gdp_rb_ms < 2.0, f"O(1) rollback unexpectedly slow: {gdp_rb_ms:.3f} ms"
    assert gdp_h3_t4_ms > 0.0 and dsa_idx_ms > 0.0 and dsa_mqa_ms > 0.0
    assert moe_m1_ms > 0.0 and moe_m4_ms > 0.0 and lm_full_ms > 0.0 and lm_q2_ms > 0.0
    print(
        f"\n[N9 micro-latency median ms] "
        f"gdp_h3(T=4)={gdp_h3_t4_ms:.3f}ms "
        f"gdp_rollback={gdp_rb_ms:.3f}ms "
        f"dsa_idx(8K->2K)={dsa_idx_ms:.3f}ms "
        f"dsa_mqa(2K)={dsa_mqa_ms:.3f}ms "
        f"moe_mxfp4(M=1)={moe_m1_ms:.3f}ms "
        f"moe_mxfp4(M=4,dedup)={moe_m4_ms:.3f}ms "
        f"lm_f32(32K)={lm_full_ms:.3f}ms "
        f"lm_q2_rerank(32K)={lm_q2_ms:.3f}ms"
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 8])
def test_verify_ffn_matches_rotated_split_projections(dtype: mx.Dtype, bits: int) -> None:
    from mlx import nn
    from mtplx.attention_context import row_stable_verify
    from mtplx.kernels import nemochonk_trunk
    from mtplx.models.nemochonk import NemoChonkDenseFFN, clamped_relu2
    from mtplx.quant_hadamard import HadamardRotatedQuantizedLinear

    assert nemochonk_trunk.prove(dtype, bits) == ()
    mx.random.seed(393)
    ffn = NemoChonkDenseFFN(3072, 4096)
    for attr in ("w1", "w2"):
        linear = getattr(ffn, attr)
        linear.set_dtype(dtype)
        q = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=bits)
        signs = mx.where(mx.arange(linear.weight.shape[1]) % 3 == 0, -1, 1).astype(mx.int8)
        setattr(ffn, attr, HadamardRotatedQuantizedLinear(q, signs=signs))
    layer = ffn.w1
    for rows in (*range(1, 9), 16):
        x = mx.random.normal((1, rows, 3072)).astype(dtype)
        for greedy in (False, True):
            with row_stable_verify(greedy):
                assert nemochonk_trunk.supported(
                    x, layer.weight, layer.scales, layer.biases, layer.group_size, bits, layer.mode
                ) == (rows in nemochonk_trunk.FASTER[bits] and not greedy and not OLDER_GPU)
        before = nc_moe.route_counters()["clamped_relu2_h32"]
        result = ffn(x)
        assert nc_moe.route_counters()["clamped_relu2_h32"] == before + 1
        expected = ffn.w2(clamped_relu2(ffn.w1(x)))
        assert mx.array_equal(result.view(mx.uint16), expected.view(mx.uint16)).item(), rows


def _same_bits(a: mx.array, b: mx.array) -> bool:
    return mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


def _largest_gap(a: mx.array, b: mx.array) -> float:
    """Largest difference relative to the rms. Half a BF16 step of a value of three rms is 0.008."""
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.sqrt(mx.mean(b**2))).item()


@pytest.fixture
def nano_bytes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The dense module as a process sees it that was started with the byte path switched on."""
    from mtplx.kernels import launch_cuts, nemochonk_trunk

    monkeypatch.setenv(launch_cuts.ENV, "a,+nemochonk_bytes")
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_CACHE_PATH", str(tmp_path / "checks.json"))
    monkeypatch.setattr(nemochonk_trunk, "_PROVEN", set())
    monkeypatch.setattr(nemochonk_trunk, "_generation", lambda: 17)
    nemochonk_trunk.prove.cache_clear()
    yield nemochonk_trunk
    nemochonk_trunk.prove.cache_clear()


@pytest.mark.skipif(OLDER_GPU, reason="M1 and M2 never run it")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 8])
def test_one_pass_multiplies_match_stock_at_every_width(dtype: mx.Dtype, bits: int) -> None:
    """Ordinary cores: MLX's bits for two to eight rows, and the same bits for a row on its own."""
    from mtplx.kernels import nemochonk_trunk as trunk

    assert trunk.prove(dtype, bits) == ()
    rng = np.random.default_rng(bits)
    gate = _rng_mx(rng, (96, 3072), dtype)
    for k, n in ((3072, 18432), (3072, 768), (768, 3072), (12288, 3072)):
        w, s, b = mx.quantize(_rng_mx(rng, (n, k), dtype), group_size=64, bits=bits)
        x8 = _rng_mx(rng, (1, 8, k), dtype)
        product = lambda x: trunk.affine(x, w, s, b, bits, (x, gate) if n == 18432 else None)
        alone = [mx.concatenate(outs, axis=1) for outs in zip(*(product(x8[:, r : r + 1]) for r in range(8)))]
        for rows in range(1, 9):
            x = x8[:, :rows]
            out = product(x)
            assert all(_same_bits(got, one[:, :rows]) for got, one in zip(out, alone)), (k, n, rows)
            stock = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=bits)
            assert rows == 1 or _same_bits(out[0], stock), (k, n, rows)
            assert len(out) == 1 or not 2 <= rows <= 5 or _same_bits(out[1], x @ gate.T), rows


@pytest.mark.skipif(not nax_detect.nax_available(), reason="M1 to M4 have no tensor units")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 8])
def test_tensor_units_round_like_the_ordinary_cores_at_every_width(dtype: mx.Dtype, bits: int, nano_bytes) -> None:
    """One read of the weights in whole numbers: the ordinary answer within a rounding step, a row's bits the same alone or in company."""
    from mtplx.attention_context import row_stable_verify
    from mtplx.kernels import launch_cuts
    from mtplx.quant_hadamard import fwht_block

    trunk = nano_bytes
    assert trunk.prove(dtype, 4) == trunk.prove(dtype, 8) == ()
    assert launch_cuts.report()[trunk.BYTES]["proven"] is True
    rng = np.random.default_rng(40 + bits)
    for k, n in ((3072, 18432), (3072, 768), (768, 3072), (12288, 3072)):
        w, s, b = mx.quantize(_rng_mx(rng, (n, k), dtype), group_size=64, bits=bits)
        signs = mx.array(rng.choice((-1, 1), k).astype(np.int8))
        x16 = _rng_mx(rng, (1, 16, k), dtype) * mx.array([1, 40, 0.02, 1, 1, 0, 1, 1] * 2, dtype).reshape(1, 16, 1)
        x16[0, 3, 5] = 900  # one value far above the rest of its group
        x8 = x16[:, :8]
        alone = mx.concatenate([trunk.project(trunk.rotate(x16[:, r : r + 1], signs, bits), w, s, b, bits)[0] for r in range(16)], axis=1)
        for rows in (*range(1, 9), 9, 12, 16, 17):
            for greedy in (False, True):  # one row is cheaper in MLX; temperature 0 must repeat the bits of one-word steps
                with row_stable_verify(greedy):
                    assert trunk.supported(mx.zeros((1, rows, k), dtype), w, s, b, 64, bits, "affine") == (1 < rows <= 16 and not greedy)
            if rows <= 16:
                out = trunk.project(trunk.rotate(x16[:, :rows], signs, bits), w, s, b, bits)[0]
                assert _same_bits(out, alone[:, :rows]), (k, n, rows)
        halves = [trunk.affine(fwht_block(x, 32, signs), w, s, b, bits)[0] for x in (x8, x16[:, 8:])]
        ordinary = mx.concatenate(halves, axis=1)
        assert max(_largest_gap(alone[:, r], ordinary[:, r]) for r in range(16) if r % 8 != 5) < 0.03, (k, n)
        assert not alone[:, 5::8].any().item()
        # Two inputs in one launch, and the feed-forward activation on the way in.
        pair = trunk.rotate_pair((x8, signs, bits), (x8[:, ::-1], signs, 12 - bits))
        single = trunk.rotate(x8, signs, bits), trunk.rotate(x8[:, ::-1], signs, 12 - bits)
        assert all(mx.array_equal(a, b).item() for two, one in zip(pair, single) for a, b in zip(two, one))
        squared, = trunk.turn((x8, signs, bits), square=True)
        ordinary = trunk.affine(nc_moe.clamped_relu2_h32(x8, signs), w, s, b, bits)[0]
        out = trunk.project(squared, w, s, b, bits)[0]
        assert max(_largest_gap(out[:, r], ordinary[:, r]) for r in range(8) if r != 5) < 0.03, (k, n)
    x8[0, 2, 7] = mx.nan
    broken = trunk.project(trunk.rotate(x8, signs, bits), w, s, b, bits)[0]
    assert mx.isnan(broken).all(axis=-1).tolist() == [[r == 2 for r in range(8)]]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_eight_bit_float_layers_read_their_weights_once(dtype: mx.Dtype) -> None:
    """Optimized-Quality's shared experts and dense layers, with MLX's bits at two to eight rows."""
    from mtplx.kernels import nemochonk_trunk as trunk
    from mtplx.models.nemochonk import NemoChonkMXFP8Linear

    assert trunk.prove(dtype, "fp8") == ()
    rng = np.random.default_rng(88)
    layer = NemoChonkMXFP8Linear(3072, 512, dynamic_act=False)
    codes = rng.integers(0, 127, (512, 3072)) | rng.integers(0, 2, (512, 3072)) << 7
    layer.weight = mx.array(codes.astype(np.uint8)).view(mx.uint32)
    layer.scales = mx.array(rng.integers(112, 120, (512, 96)).astype(np.uint8))
    for rows in range(1, 9):
        x = _rng_mx(rng, (1, rows, 3072), dtype)
        assert trunk.supported(x, layer.weight, layer.scales, None, 32, 8, "mxfp8") == (rows in trunk.FASTER["fp8"] and not OLDER_GPU)
        stock = mx.quantized_matmul(x, layer.weight, layer.scales, None, transpose=True, group_size=32, bits=8, mode="mxfp8")
        assert _same_bits(layer(x), stock), rows
        assert OLDER_GPU or rows == 1 or _same_bits(trunk.fp8(x, layer.weight, layer.scales), stock), rows


@pytest.mark.parametrize("wrong", [("affine", 6), ("bytes", 16)])
def test_a_multiply_that_fails_its_load_check_is_never_used(wrong: tuple[str, int], monkeypatch: pytest.MonkeyPatch, nano_bytes) -> None:
    trunk = nano_bytes
    monkeypatch.setattr(trunk, "nax_available", lambda: wrong[0] == "bytes")
    monkeypatch.setattr(trunk, "_error", lambda kind, dtype, bits, rows, k: float((kind, rows) == wrong))
    failed = trunk.prove(mx.float16, 4)
    assert len(failed) == 1 and failed[0].startswith("%s at %d rows" % wrong)
    assert not trunk.in_bytes(mx.float16, 4) and ("affine", mx.float16, 4, 5) in trunk._PROVEN
    assert (("affine", mx.float16, 4, 6) in trunk._PROVEN) == (wrong[0] == "bytes")


def test_tensor_units_wait_for_their_switch(monkeypatch: pytest.MonkeyPatch, nano_bytes) -> None:
    from mtplx.kernels import launch_cuts

    monkeypatch.setattr(nano_bytes, "_error", lambda *of: 0.0)
    monkeypatch.delenv(launch_cuts.ENV)
    assert nano_bytes.prove(mx.bfloat16, 4) == ()
    assert not any(kind == "bytes" for kind, *_ in nano_bytes._PROVEN)
    assert launch_cuts.report()[nano_bytes.BYTES]["default"] is False


def test_m1_and_m2_keep_their_own_multiply(monkeypatch: pytest.MonkeyPatch, nano_bytes) -> None:
    """MLX adds up in another order there, so the one-read kernels would change an answer; nothing else may switch them on."""
    monkeypatch.setenv("MTPLX_OLDER_GPU_KERNELS", "0")
    monkeypatch.setattr(nano_bytes, "nax_available", lambda: False)
    for generation in (13, 14, None):
        monkeypatch.setattr(nano_bytes, "_generation", lambda: generation)
        nano_bytes.prove.cache_clear()
        assert nano_bytes.prove(mx.float16, 4) == nano_bytes.prove(mx.float16, "fp8") == () and not nano_bytes._PROVEN


def test_a_pack_checks_every_number_format_it_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels import nemochonk_trunk
    from mtplx.models import nemochonk as nc

    class Pack(nc.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            q = nc.nn.QuantizedLinear(64, 32, bias=False, group_size=64, bits=4)
            q.scales, q.biases = q.scales.astype(mx.float16), q.biases.astype(mx.float16)
            self.head = nc.HadamardRotatedQuantizedLinear(q, signs=mx.ones((64,), mx.int8))
            self.indexer = nc.NemoChonkMXFP8Linear(64, 32)

    seen = []
    monkeypatch.setattr(nc, "_gpu_metal_active", lambda: True)
    monkeypatch.setattr(nemochonk_trunk, "prove", lambda dtype, bits: seen.append((dtype, bits)) or ())
    nc.Model._prove_trunk_kernels(Pack())
    assert len(seen) == 2 and set(seen) == {(mx.float16, 4), (mx.float16, "fp8")}


def test_nano_compiled_verify_reads_the_rotated_head_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the target call with the shipping H32 Q4 head and no model load."""
    from types import SimpleNamespace
    from mtplx.kernels import nemochonk_trunk
    from mtplx.models import nemochonk as nc

    rng = np.random.default_rng(381)
    dtype = mx.bfloat16 if nax_detect.nax_available() else mx.float16
    assert nemochonk_trunk.prove(dtype, 4) == ()
    w, s, b = mx.quantize(_rng_mx(rng, (64, 3072), dtype), group_size=64, bits=4)
    q = SimpleNamespace(weight=mx.tile(w, (4096, 1)), scales=mx.tile(s, (4096, 1)),
                        biases=mx.tile(b, (4096, 1)), bits=4, mode="affine", group_size=64)
    signs = mx.where(mx.arange(3072) % 3 == 0, -1, 1).astype(mx.int8)
    head = nc.HadamardRotatedQuantizedLinear(q, signs=signs)
    mx.eval(head.parameters())
    model = SimpleNamespace(model=lambda x, **kw: x, lm_head=head,
                            args=SimpleNamespace(unemb_logits_in_fp32=True))
    x = _rng_mx(rng, (1, 3, 3072), dtype)
    seen = []
    project = nemochonk_trunk.project

    def record(*args, **kw):
        seen.append(args[1].shape)
        return project(*args, **kw)

    monkeypatch.setattr(nemochonk_trunk, "project", record)
    verify = mx.compile(lambda h: nc.Model.__call__(model, h, capture_rollback=True))
    assert mx.array_equal(verify(x), head(x).astype(mx.float32)).item()
    assert seen == ([] if OLDER_GPU else [(262144, 384)])
