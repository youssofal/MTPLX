# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit/compiler tests + Lead CLI GPU parity/bench harness for ``moe_staged_nax``.

Pytest (``pytest -rs -m "not gpu" tests/test_moe_staged_nax.py``) runs strictly on
CPU (``mx.set_default_device(mx.cpu)``) plus offline ``xcrun -sdk macosx metal``
compilation checks for both ``-std=metal3.1`` and ``-std=metal4.0`` with zero
live Metal execution and zero skipped tests.

Lead executes live GPU checks directly under ``~/.mtplx/locks/gpu-model.lock``:
  python tests/test_moe_staged_nax.py --gpu-parity
  python tests/test_moe_staged_nax.py --gpu-bench [--banks 4] [--iters 40] [--json out.json]
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Optional

import mlx.core as mx
import numpy as np

if __name__ == "__main__":
    # Only the explicit --gpu-parity / --gpu-bench CLI switches back to mx.gpu.
    mx.set_default_device(mx.cpu)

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
from mtplx.kernels import moe_grouped_verify as _mgv
from mtplx.kernels import moe_staged_nax as _snax

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _REPO_ROOT / "mtplx" / "kernels" / "moe_staged_nax.py"
_TEST_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Pure-CPU helpers for CSR tables, dequantization, and reference math
# ---------------------------------------------------------------------------


def _build_csr_from_expert_ids(
    expert_ids: np.ndarray,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Build static-shape CSR ``ExpertGroups`` arrays from ``[M, top_k]`` int IDs."""

    m, tk = expert_ids.shape
    pairs = m * tk
    flat = expert_ids.reshape(pairs)
    buckets: dict[int, list[int]] = {}
    for p_idx, e_id in enumerate(flat.tolist()):
        buckets.setdefault(int(e_id), []).append(p_idx)
    uniq = sorted(buckets.keys())
    u_arr = np.zeros((pairs,), dtype=np.uint32)
    off_arr = np.zeros((pairs + 1,), dtype=np.uint32)
    pidx_arr = np.zeros((pairs,), dtype=np.uint32)
    cursor = 0
    for g, e_id in enumerate(uniq):
        u_arr[g] = np.uint32(e_id)
        off_arr[g] = np.uint32(cursor)
        ps = buckets[e_id]
        for p in ps:
            pidx_arr[cursor] = np.uint32(p)
            cursor += 1
    for g in range(len(uniq), pairs + 1):
        off_arr[g] = np.uint32(cursor)
    n_arr = np.array([len(uniq)], dtype=np.uint32)
    return (
        mx.array(u_arr, dtype=mx.uint32),
        mx.array(off_arr, dtype=mx.uint32),
        mx.array(pidx_arr, dtype=mx.uint32),
        mx.array(n_arr, dtype=mx.uint32),
    )


def _make_mixed_multiplicity_routing(
    rows: int, top_k: int, num_experts: int, *, seed: int = 0
) -> np.ndarray:
    """Create ``[rows, top_k]`` distinct-per-row expert IDs spanning cnt=1,2,3,5,8,11,16."""

    rng = np.random.default_rng(seed)
    target_counts: list[int]
    if rows == 16:
        target_counts = [16, 11, 8, 5, 3, 2, 1]
    elif rows == 12:
        target_counts = [12, 9, 8, 5, 3, 2, 1]
    elif rows == 8:
        target_counts = [8, 5, 3, 2, 1]
    elif rows == 6:
        target_counts = [6, 4, 3, 2, 1]
    elif rows == 4:
        target_counts = [4, 3, 2, 1]
    else:
        target_counts = [rows, 1]

    assigned: list[list[int]] = [[] for _ in range(rows)]
    next_expert = 1  # Start at 1 to also verify non-zero expert offsets (and e_id near num_experts-1).
    special_experts = [num_experts - 1, 0, num_experts // 2, 7, 13, 19, 23]
    for idx, cnt in enumerate(target_counts):
        if cnt > rows:
            continue
        eid = special_experts[idx] % num_experts
        chosen_rows = rng.choice(rows, size=cnt, replace=False)
        for r in chosen_rows.tolist():
            if len(assigned[r]) < top_k and eid not in assigned[r]:
                assigned[r].append(eid)

    used_special = {e % num_experts for e in special_experts[: len(target_counts)]}
    for r in range(rows):
        while len(assigned[r]) < top_k:
            cand = int(next_expert % num_experts)
            next_expert += 1
            if cand not in assigned[r] and cand not in used_special:
                assigned[r].append(cand)
    return np.array(assigned, dtype=np.int32)


def _make_overlap_routing(
    rows: int, top_k: int, num_experts: int, target_unique: int, *, seed: int = 42
) -> np.ndarray:
    """Build ``[rows, top_k]`` routing with approximately ``target_unique`` unique experts."""

    rng = np.random.default_rng(seed)
    pool_size = max(top_k, min(num_experts, target_unique))
    pool = rng.choice(num_experts, size=pool_size, replace=False)
    # Zipf-like weights produce realistic head (cnt >= 3) + tail (cnt <= 2) mix.
    ranks = np.arange(1, pool_size + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, 0.75)
    probs /= probs.sum()
    table = np.empty((rows, top_k), dtype=np.int32)
    for r in range(rows):
        table[r] = rng.choice(pool, size=top_k, replace=False, p=probs)
    return table


def _compile_metal_offline(source: str, std: str) -> tuple[int, str]:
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
        timeout=30.0,
        check=False,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _inline_w8a8_ref_np(
    h_f32: np.ndarray,
    w_u8: np.ndarray,
    sw_f32: np.ndarray,
    bw_f32: np.ndarray,
    *,
    group_size: int = 64,
) -> np.ndarray:
    """Exact NumPy mirror of the inline W8A8 XOR-0x80 + exact sum_x Metal math."""

    rows, k = h_f32.shape
    out_n = w_u8.shape[0]
    ng = k // group_size
    acc = np.zeros((rows, out_n), dtype=np.float32)
    w_s8 = np.bitwise_xor(w_u8.astype(np.uint8), np.uint8(0x80)).view(np.int8)
    for g in range(ng):
        ks = g * group_size
        ke = ks + group_size
        hg = h_f32[:, ks:ke].astype(np.float32)
        wg = w_s8[:, ks:ke].astype(np.int32)
        swg = sw_f32[:, g].astype(np.float32)
        bwg = bw_f32[:, g].astype(np.float32)
        off = np.float32(128.0) * swg + bwg
        for r in range(rows):
            row = hg[r]
            if not np.all(np.isfinite(row)):
                acc[r, :] = np.float32(np.nan)
                continue
            gmax = float(np.max(np.abs(row)))
            if gmax == 0.0:
                continue
            sa = np.float32(gmax * (1.0 / 127.0))
            inv = np.float32(127.0 / gmax)
            q = np.clip(np.rint(row * inv), -127.0, 127.0).astype(np.int8).astype(np.int32)
            rsum = np.float32(np.sum(row, dtype=np.float32))
            ct = (q[None, :] @ wg.T)[0].astype(np.float32)
            acc[r, :] = (sa * swg) * ct + (rsum * off + acc[r, :])
    return acc


def _compile_metal_offline_ir(source: str, std: str) -> tuple[int, str, str]:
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
            "-emit-llvm",
            "-x",
            "metal",
            "-",
            "-o",
            "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr.strip()


def _unpack_u8_from_u32_np(w_u32: np.ndarray) -> np.ndarray:
    """Unpack little-endian uint8 lanes matching Metal ``as_type<uchar4>``."""

    w = np.asarray(w_u32, dtype=np.uint32)
    lanes = np.stack(
        [
            (w >> 0) & 0xFF,
            (w >> 8) & 0xFF,
            (w >> 16) & 0xFF,
            (w >> 24) & 0xFF,
        ],
        axis=-1,
    ).astype(np.uint8)
    return lanes.reshape(*w.shape[:-1], w.shape[-1] * 4)


def _dequant_affine8_f32_np(
    w_u32: mx.array, scales: mx.array, biases: mx.array, *, group_size: int
) -> np.ndarray:
    """Exact float32 affine 8-bit dequant ``q * float32(sc) + float32(bi)``."""

    q = _unpack_u8_from_u32_np(np.array(w_u32)).astype(np.float32)
    sc = np.array(scales.astype(mx.float32))
    bi = np.array(biases.astype(mx.float32))
    lead = q.shape[:-1]
    k = q.shape[-1]
    ng = k // group_size
    return (q.reshape(*lead, ng, group_size) * sc[..., None] + bi[..., None]).reshape(*lead, k)


def _dequant_affine8_staged_np(
    w_u32: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    stage_dtype: Any,
) -> np.ndarray:
    """Mirror staged NAX unpack for ``half`` (FP16) and native ``bfloat`` (BF16)."""

    q = _unpack_u8_from_u32_np(np.array(w_u32)).astype(np.float32)
    if stage_dtype == mx.float16:
        sc = np.array(scales.astype(mx.float16).astype(mx.float32))
        bi = np.array(biases.astype(mx.float16).astype(mx.float32))
    elif stage_dtype == mx.bfloat16:
        sc = np.array(scales.astype(mx.float32))
        bi = np.array(biases.astype(mx.float32))
    else:
        raise ValueError(f"unsupported stage_dtype {stage_dtype!r}")
    lead = q.shape[:-1]
    k = q.shape[-1]
    ng = k // group_size
    val = (q.reshape(*lead, ng, group_size) * sc[..., None] + bi[..., None]).reshape(*lead, k)
    return np.array(mx.array(val, dtype=mx.float32).astype(stage_dtype).astype(mx.float32))


def _silu_np(g: np.ndarray) -> np.ndarray:
    out = np.empty_like(g, dtype=np.float32)
    mask = g < -88.0
    out[mask] = 0.0
    safe = np.where(mask, 0.0, g)
    out[~mask] = (safe / (1.0 + np.exp(-safe)))[~mask]
    return out


# ---------------------------------------------------------------------------
# CPU-only pytest suite (zero GPU touches, zero skips)
# ---------------------------------------------------------------------------


def test_contract_symbols_and_signatures() -> None:
    assert mx.default_device() == mx.cpu
    assert _snax.EXACTNESS_CLASS == "C"

    sig_serves = inspect.signature(_snax.serves)
    for name in (
        "rows",
        "hidden",
        "inter",
        "top_k",
        "routed_mode",
        "routed_bits",
        "routed_group",
        "down_mode",
        "down_bits",
        "down_group",
        "dtype",
    ):
        assert name in sig_serves.parameters

    sig_fwht = inspect.signature(_snax.fwht32_prerotate_rows)
    assert list(sig_fwht.parameters.keys()) == ["x", "signs", "out_dtype"]

    sig_gu = inspect.signature(_snax.moe_staged_nax_gate_up_glu)
    for name in (
        "x_rot",
        "gu_w",
        "gu_scales",
        "gu_biases",
        "unique_experts",
        "pair_offsets",
        "pair_indices",
        "num_unique",
        "top_k",
        "inter",
        "mode",
        "bits",
        "group_size",
        "out_h32",
        "out_h32_signs",
        "column_max_rows",
    ):
        assert name in sig_gu.parameters
    assert sig_gu.parameters["column_max_rows"].default == 2

    sig_gush = inspect.signature(_snax.moe_staged_nax_gate_up_glu_shared)
    for name in (
        "x_rot",
        "gu_w",
        "gu_scales",
        "gu_biases",
        "unique_experts",
        "pair_offsets",
        "pair_indices",
        "num_unique",
        "shared_x",
        "shared_gu_w",
        "shared_gu_scales",
        "shared_gu_biases",
        "top_k",
        "inter",
        "mode",
        "bits",
        "group_size",
        "shared_bits",
        "shared_group",
        "shared_inter",
        "out_h32",
        "out_h32_signs",
        "column_max_rows",
        "out_dtype",
        "stream_hint",
    ):
        assert name in sig_gush.parameters
    assert sig_gush.parameters["column_max_rows"].default == 2
    assert callable(_snax.serves_shared)
    assert callable(_snax.standalone_gate_up_glu_shared_metal)

    sig_dn = inspect.signature(_snax.moe_staged_nax_down)
    for name in (
        "h_grouped",
        "dn_w",
        "dn_scales",
        "dn_biases",
        "unique_experts",
        "pair_offsets",
        "pair_indices",
        "num_unique",
        "route_scores",
        "rows",
        "top_k",
        "hidden",
        "mode",
        "bits",
        "group_size",
        "out_dtype",
        "accumulate",
        "use_int8_nax",
        "column_max_rows",
    ):
        assert name in sig_dn.parameters
    assert sig_dn.parameters["column_max_rows"].default == 2


def test_lm4_lut16_bit_exact_against_moe_grouped_verify() -> None:
    assert _snax.LM4_MAG_EXACT == _mgv.LM4_MAG_EXACT
    assert len(_snax.LM4_LUT16_EXACT) == 16

    ref_pos = np.array(_mgv.LM4_MAG_EXACT, dtype=np.float16)
    ref_lut = np.concatenate([ref_pos, -ref_pos])
    got_lut = np.array(_snax.LM4_LUT16_EXACT, dtype=np.float16)
    assert np.array_equal(got_lut.view(np.uint16), ref_lut.view(np.uint16))

    # Also parse kLm4Lut16 directly from emitted Metal header text.
    msl = _snax.standalone_gate_up_glu_metal(2048, 512, 8, mode="lut4_lm", bits=4, group_size=32)
    match = re.search(r"kLm4Lut16\[16\]\s*=\s*\{([^}]+)\}", msl, flags=re.S)
    assert match is not None, "kLm4Lut16[16] declaration missing in Metal header"
    literals = re.findall(r"-?\d+\.\d+h", match.group(1))
    assert len(literals) == 16
    parsed = np.array([float(tok[:-1]) for tok in literals], dtype=np.float16)
    assert np.array_equal(parsed.view(np.uint16), ref_lut.view(np.uint16))

    # Verify kInvSqrt32 matches 1 / sqrt(32) bit-for-bit in float32.
    want_inv = np.float32(1.0 / math.sqrt(32.0))
    got_inv = np.float32(_snax.INV_SQRT32_F32)
    assert int(got_inv.view(np.uint32)) == int(want_inv.view(np.uint32))


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("out_dtype", [None, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("use_signs", [False, True])
@pytest.mark.parametrize("shape", [(1, 32), (2, 64), (4, 512), (16, 2048)])
def test_fwht32_cpu_ref_matches_moe_grouped_verify(
    dtype: Any, out_dtype: Optional[Any], use_signs: bool, shape: tuple[int, int]
) -> None:
    rng = np.random.default_rng(1234 + shape[0] * 17 + shape[1])
    x_np = rng.standard_normal(shape).astype(np.float32) * 0.75
    x = mx.array(x_np).astype(dtype)
    signs = None
    if use_signs:
        s_np = rng.choice(np.array([-1, 1], dtype=np.int8), size=(shape[1],))
        signs = mx.array(s_np, dtype=mx.int8)

    got = _snax.fwht32_prerotate_rows_ref(x, signs, out_dtype=out_dtype)
    target = dtype if out_dtype is None else out_dtype
    ref = _mgv._fwht32_pre_f32(x, signs).astype(target)
    mx.eval(got, ref)
    assert got.shape == shape
    assert got.dtype == target
    got_bits = np.array(mx.view(got, mx.uint16))
    ref_bits = np.array(mx.view(ref, mx.uint16))
    assert np.array_equal(got_bits, ref_bits)


def test_fwht32_cpu_ref_orthogonality_and_empty() -> None:
    rng = np.random.default_rng(77)
    x_np = rng.standard_normal((4, 128)).astype(np.float32)
    x = mx.array(x_np, dtype=mx.float16)
    y = _mgv._fwht32_pre_f32(x, None)
    z = _mgv._fwht32_pre_f32(y, None)
    mx.eval(x, z)
    assert float(np.max(np.abs(np.array(z) - np.array(x.astype(mx.float32))))) < 1e-5

    empty = _snax.fwht32_prerotate_rows_ref(mx.zeros((0, 64), dtype=mx.bfloat16), out_dtype=mx.float16)
    mx.eval(empty)
    assert empty.shape == (0, 64)
    assert empty.dtype == mx.float16


def test_serves_and_gate_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.delenv(_snax.ENV_MOE_STAGED_NAX, raising=False)

    base = dict(
        hidden=2048,
        inter=512,
        top_k=8,
        routed_mode="lut4_lm",
        routed_bits=4,
        routed_group=32,
        down_mode="lut4_lm",
        down_bits=4,
        down_group=32,
        dtype=mx.bfloat16,
    )

    # Row boundaries M=0..18
    for m in range(0, 19):
        want = 2 <= m <= 16
        assert _snax.serves(m, **base) is want, f"rows={m}"

    # top_k and pairs boundaries
    assert _snax.serves(16, **{**base, "top_k": 16}) is True
    assert _snax.serves(16, **{**base, "top_k": 17}) is False
    assert _snax.serves(4, **{**base, "top_k": 0}) is False
    assert _snax.serves(4, **{**base, "top_k": 1}) is True

    # hidden / inter divisibility by 64
    for bad in (-64, 0, 16, 32, 48, 96, 500, 2000, 2080):
        assert _snax.serves(8, **{**base, "hidden": bad}) is False
        assert _snax.serves(8, **{**base, "inter": bad}) is False
    for good in (64, 128, 192, 512, 640, 1024, 2048, 2560):
        assert _snax.serves(8, **{**base, "hidden": good}) is True
        assert _snax.serves(8, **{**base, "inter": good}) is True

    # dtype checks
    assert _snax.serves(8, **{**base, "dtype": mx.float16}) is True
    assert _snax.serves(8, **{**base, "dtype": mx.bfloat16}) is True
    assert _snax.serves(8, **{**base, "dtype": mx.float32}) is False
    assert _snax.serves(8, **{**base, "dtype": mx.int8}) is False

    # routed_mode / bits / group combinations (including affine 8b/g32 and 8b/g64).
    assert _snax.serves(8, **{**base, "routed_mode": "lut4_lm", "routed_bits": 4, "routed_group": 32}) is True
    assert _snax.serves(8, **{**base, "routed_mode": "lut4_lm", "routed_bits": 4, "routed_group": 64}) is False
    assert _snax.serves(8, **{**base, "routed_mode": "lut4_lm", "routed_bits": 8, "routed_group": 32}) is False
    for rg in (32, 64):
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 4, "routed_group": rg}) is True
        # P0-1: mixed 8b gate_up + 4b down in BF16 must be rejected (4b down stages in half,
        # where SiLU(256)*256 = 65536 overflows to inf). FP16 and 8b/8b BF16 stay enabled.
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 8, "routed_group": rg, "dtype": mx.bfloat16}) is False
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 8, "routed_group": rg, "down_mode": "affine", "down_bits": 4, "down_group": rg, "dtype": mx.bfloat16}) is False
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 8, "routed_group": rg, "dtype": mx.float16}) is True
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 8, "routed_group": rg, "down_mode": "affine", "down_bits": 4, "down_group": rg, "dtype": mx.float16}) is True
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 8, "routed_group": rg, "down_mode": "affine", "down_bits": 8, "down_group": rg, "dtype": mx.bfloat16}) is True
    for bad_rb in (2, 3, 6, 16):
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": bad_rb, "routed_group": 64}) is False
    for bad_rg in (16, 48, 128):
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 4, "routed_group": bad_rg}) is False
        assert _snax.serves(8, **{**base, "routed_mode": "affine", "routed_bits": 8, "routed_group": bad_rg}) is False
    assert _snax.serves(8, **{**base, "routed_mode": "unknown"}) is False

    # P1-4: explicit disable tokens force enabled(smode=True) -> False so install probe skips.
    monkeypatch.setattr(_snax, "available", lambda: True)
    assert _snax.enabled(smode=True) is True
    for tok in ("0", "false", "no", "off", "disabled"):
        monkeypatch.setenv(_snax.ENV_MOE_STAGED_NAX, tok)
        assert _snax.enabled(smode=True) is False
    monkeypatch.delenv(_snax.ENV_MOE_STAGED_NAX, raising=False)
    monkeypatch.undo()
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.delenv(_snax.ENV_MOE_STAGED_NAX, raising=False)
    assert "_snax.enabled(smode=True)" in inspect.getsource(_mgv.install)

    # Full 8b/g64 and 8b/g32 affine (gate_up + down) at M >= 9 for BOTH BF16 and FP16
    for dt in (mx.bfloat16, mx.float16):
        for m in (9, 12, 16):
            for grp in (32, 64):
                assert _snax.serves(
                    m,
                    **{
                        **base,
                        "routed_mode": "affine",
                        "routed_bits": 8,
                        "routed_group": grp,
                        "down_mode": "affine",
                        "down_bits": 8,
                        "down_group": grp,
                        "dtype": dt,
                    },
                ) is True

    # down_mode / bits / group combinations (including affine 8b/g64 mixed layer layout!)
    assert _snax.serves(8, **{**base, "down_mode": "lut4_lm", "down_bits": 4, "down_group": 32}) is True
    assert _snax.serves(8, **{**base, "down_mode": "lut4_lm", "down_bits": 4, "down_group": 64}) is False
    assert _snax.serves(8, **{**base, "down_mode": "lut4_lm", "down_bits": 8, "down_group": 32}) is False
    for db in (4, 8):
        for dg in (32, 64):
            assert _snax.serves(8, **{**base, "down_mode": "affine", "down_bits": db, "down_group": dg}) is True
    assert _snax.serves(8, **{**base, "down_mode": "affine", "down_bits": 2, "down_group": 32}) is False
    assert _snax.serves(8, **{**base, "down_mode": "affine", "down_bits": 8, "down_group": 128}) is False
    assert _snax.serves(8, **{**base, "down_mode": "mxfp4"}) is False

    # On CPU default device, available() and enabled() must be False (never claim GPU NAX).
    assert _snax.available() is False
    assert _snax.enabled() is False
    assert _snax.enabled(smode=True) is False

    # Forced non-NAX family fallback disables serves(), available(), and enabled().
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert _snax.serves(8, **base) is False
    assert _snax.available() is False
    assert _snax.enabled() is False

    # Explicit kill switch MTPLX_MOE_STAGED_NAX=0
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setenv(_snax.ENV_MOE_STAGED_NAX, "0")
    assert _snax.enabled() is False
    assert _snax.enabled(smode=True) is False

    # Strict S-Mode gate: even with available()=True and MTPLX_MOE_STAGED_NAX=1,
    # enabled() stays False unless smode=True or _smode_active() is True.
    monkeypatch.setattr(_snax, "available", lambda: True)
    monkeypatch.setattr(_snax, "_smode_active", lambda: False)
    monkeypatch.setenv(_snax.ENV_MOE_STAGED_NAX, "1")
    assert _snax.enabled() is False
    assert _snax.enabled(smode=True) is True
    monkeypatch.setattr(_snax, "_smode_active", lambda: True)
    assert _snax.enabled() is True
    monkeypatch.setenv(_snax.ENV_MOE_STAGED_NAX, "0")
    assert _snax.enabled() is False
    assert _snax.enabled(smode=True) is False


def test_input_validation_and_zero_silent_cpu_fallback() -> None:
    m, h, ni, tk = 4, 128, 64, 2
    p = m * tk
    x = mx.zeros((m, h), dtype=mx.bfloat16)
    gu_w = mx.zeros((1, 2 * ni, h // 8), dtype=mx.uint32)
    gu_s = mx.zeros((1, 2 * ni, h // 32), dtype=mx.bfloat16)
    gu_b = mx.zeros((1, 2 * ni, h // 32), dtype=mx.bfloat16)
    ue, po, pi, nu = _build_csr_from_expert_ids(np.zeros((m, tk), dtype=np.int32))
    scores = mx.ones((m, tk), dtype=mx.float32)

    # fwht32 rejects bad shapes/dtypes and raises RuntimeError on CPU
    with pytest.raises(ValueError):
        _snax.fwht32_prerotate_rows(mx.zeros((4, 48), dtype=mx.float16))
    with pytest.raises(ValueError):
        _snax.fwht32_prerotate_rows(x, signs=mx.ones((h,), dtype=mx.float16))
    with pytest.raises(RuntimeError):
        _snax.fwht32_prerotate_rows(x)

    # gate_up rejects lut4_lm with biases, affine without biases, out_h32_signs without out_h32
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu(
            x, gu_w, gu_s, gu_b, ue, po, pi, nu,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu(
            x, gu_w, gu_s, None, ue, po, pi, nu,
            top_k=tk, inter=ni, mode="affine", bits=4, group_size=32,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu(
            x, gu_w, gu_s, None, ue, po, pi, nu,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            out_h32=False, out_h32_signs=mx.ones((ni,), dtype=mx.int8),
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu(
            x, gu_w, gu_s, None, ue, po, pi, nu,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            column_max_rows=-1,
        )
    # [:1] view passes validation and fails closed on CPU device (no silent fallback)
    with pytest.raises(RuntimeError):
        _snax.moe_staged_nax_gate_up_glu(
            x, gu_w, gu_s, None, ue, po, pi, nu,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
        )

    # gate_up affine 8b/g64 and 8b/g32 shape/bias validation + fail-closed CPU guard
    gu_w8 = mx.zeros((1, 2 * ni, h // 4), dtype=mx.uint32)
    for dt in (mx.bfloat16, mx.float16):
        xd = mx.zeros((m, h), dtype=dt)
        other_dt = mx.float16 if dt == mx.bfloat16 else mx.bfloat16
        for gs in (32, 64):
            s8 = mx.zeros((1, 2 * ni, h // gs), dtype=dt)
            b8 = mx.zeros((1, 2 * ni, h // gs), dtype=dt)
            # Reject 4b packed width (h // 8) when bits=8 requested
            with pytest.raises(ValueError):
                _snax.moe_staged_nax_gate_up_glu(
                    xd, gu_w, s8, b8, ue, po, pi, nu,
                    top_k=tk, inter=ni, mode="affine", bits=8, group_size=gs,
                )
            # Reject missing biases
            with pytest.raises(ValueError):
                _snax.moe_staged_nax_gate_up_glu(
                    xd, gu_w8, s8, None, ue, po, pi, nu,
                    top_k=tk, inter=ni, mode="affine", bits=8, group_size=gs,
                )
            # Reject mismatched bias dtype
            with pytest.raises(ValueError):
                _snax.moe_staged_nax_gate_up_glu(
                    xd, gu_w8, s8, mx.zeros((1, 2 * ni, h // gs), dtype=other_dt),
                    ue, po, pi, nu,
                    top_k=tk, inter=ni, mode="affine", bits=8, group_size=gs,
                )
            # Valid [:1] 8b view fails closed on CPU (zero silent fallback)
            with pytest.raises(RuntimeError):
                _snax.moe_staged_nax_gate_up_glu(
                    xd, gu_w8, s8, b8, ue, po, pi, nu,
                    top_k=tk, inter=ni, mode="affine", bits=8, group_size=gs,
                )

    # down rejects use_int8_nax=True on non-affine-8b/g64, bad accumulate, bad biases
    hg = mx.zeros((p, ni), dtype=mx.float16)
    dn_w4 = mx.zeros((1, h, ni // 8), dtype=mx.uint32)
    dn_s32 = mx.zeros((1, h, ni // 32), dtype=mx.float16)
    dn_b32 = mx.zeros((1, h, ni // 32), dtype=mx.float16)
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_down(
            hg, dn_w4, dn_s32, dn_b32, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h, mode="affine", bits=4, group_size=32,
            out_dtype=mx.float16, use_int8_nax=True,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_down(
            hg, dn_w4, dn_s32, None, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h, mode="lut4_lm", bits=4, group_size=32,
            out_dtype=mx.float16, accumulate="invalid",
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_down(
            hg, dn_w4, dn_s32, dn_b32, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h, mode="lut4_lm", bits=4, group_size=32,
            out_dtype=mx.float16,
        )
    with pytest.raises(RuntimeError):
        _snax.moe_staged_nax_down(
            hg, dn_w4, dn_s32, None, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h, mode="lut4_lm", bits=4, group_size=32,
            out_dtype=mx.bfloat16, accumulate="atomic",
        )


def test_serves_shared_and_validation() -> None:
    for bad_si in (-64, 0, 16, 32, 96, 500):
        assert _snax.serves_shared(bad_si, shared_bits=8, shared_group=64) is False
    for good_si in (64, 128, 256, 512, 640):
        for sb in (4, 8):
            for sg in (32, 64):
                assert _snax.serves_shared(good_si, shared_bits=sb, shared_group=sg) is True
    for bad_sb in (2, 3, 6, 16):
        assert _snax.serves_shared(512, shared_bits=bad_sb, shared_group=64) is False
    for bad_sg in (16, 48, 128):
        assert _snax.serves_shared(512, shared_bits=8, shared_group=bad_sg) is False

    m, h, ni, tk = 4, 128, 64, 2
    x_rot = mx.zeros((m, h), dtype=mx.float16)
    sx = mx.zeros((m, h), dtype=mx.bfloat16)
    gu_w = mx.zeros((1, 2 * ni, h // 8), dtype=mx.uint32)
    gu_s = mx.zeros((1, 2 * ni, h // 32), dtype=mx.bfloat16)
    gu_b = mx.zeros((1, 2 * ni, h // 32), dtype=mx.bfloat16)
    ue, po, pi, nu = _build_csr_from_expert_ids(np.zeros((m, tk), dtype=np.int32))
    sgu_w8 = mx.zeros((2 * ni, h // 4), dtype=mx.uint32)
    sgu_s64 = mx.zeros((2 * ni, h // 64), dtype=mx.bfloat16)
    sgu_b64 = mx.zeros((2 * ni, h // 64), dtype=mx.bfloat16)

    # Unsupported shared packing
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=6, shared_group=64,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=128,
        )
    # Bad shared_x shape / dtype
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            mx.zeros((m + 1, h), dtype=mx.bfloat16), sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            mx.zeros((m, h), dtype=mx.float32), sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
        )
    # Odd or non-64-multiple shared_inter, and mismatched explicit shared_inter
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, mx.zeros((2 * ni + 1, h // 4), dtype=mx.uint32), sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, mx.zeros((64, h // 4), dtype=mx.uint32),
            mx.zeros((64, h // 64), dtype=mx.bfloat16),
            mx.zeros((64, h // 64), dtype=mx.bfloat16),
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64, shared_inter=128,
        )
    # Wrong packed width (4b requested with 8b weight), missing/mismatched biases, routed bias
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=4, shared_group=64,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, None,  # type: ignore[arg-type]
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, mx.zeros((2 * ni, h // 64), dtype=mx.float16),
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
        )
    with pytest.raises(ValueError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, gu_b, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
        )
    # standalone helper bounds
    with pytest.raises(ValueError):
        _snax.standalone_gate_up_glu_shared_metal(1, 2048, 512, 8)
    with pytest.raises(ValueError):
        _snax.standalone_gate_up_glu_shared_metal(17, 2048, 512, 8)
    with pytest.raises(ValueError):
        _snax.standalone_gate_up_glu_shared_metal(8, 2048, 512, 8, shared_bits=2)
    with pytest.raises(ValueError):
        _snax.standalone_gate_up_glu_shared_metal(8, 2048, 512, 8, shared_inter=96)

    # Valid mixed-dtype [:1] view and unequal shared_inter fail closed on CPU (zero silent fallback)
    with pytest.raises(RuntimeError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64, out_h32=True,
        )
    si_big = 128
    with pytest.raises(RuntimeError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot, gu_w, gu_s, None, ue, po, pi, nu,
            sx,
            mx.zeros((2 * si_big, h // 8), dtype=mx.uint32),
            mx.zeros((2 * si_big, h // 64), dtype=mx.float16),
            mx.zeros((2 * si_big, h // 64), dtype=mx.float16),
            top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=4, shared_group=64, shared_inter=si_big,
        )


    # Valid routed affine 8b/g64 [:1] view + shared 8b/g64 fails closed on CPU
    with pytest.raises(RuntimeError):
        _snax.moe_staged_nax_gate_up_glu_shared(
            sx,
            mx.zeros((1, 2 * ni, h // 4), dtype=mx.uint32),
            mx.zeros((1, 2 * ni, h // 64), dtype=mx.bfloat16),
            mx.zeros((1, 2 * ni, h // 64), dtype=mx.bfloat16),
            ue, po, pi, nu,
            sx, sgu_w8, sgu_s64, sgu_b64,
            top_k=tk, inter=ni, mode="affine", bits=8, group_size=64,
            shared_bits=8, shared_group=64,
        )


def test_tg_memory_and_threadgroup_budgets() -> None:
    assert _snax.FWHT_THREADS <= 256 < _snax.MAX_M1_THREADS
    assert _snax.MOE_THREADS <= 256 < _snax.MAX_M1_THREADS

    assert _snax.tg_memory_bytes("fwht32_prerotate") == 0
    assert _snax.tg_memory_bytes("gate_up_glu", metal4=True) == 10304
    assert _snax.tg_memory_bytes("gate_up_glu", metal4=False, out_h32=False) == 0
    assert _snax.tg_memory_bytes("gate_up_glu", metal4=False, out_h32=True) == 512
    assert _snax.tg_memory_bytes("gate_up_glu_shared", metal4=True) == 10304
    assert _snax.tg_memory_bytes("gate_up_glu_shared", metal4=False, out_h32=False) == 0
    assert _snax.tg_memory_bytes("gate_up_glu_shared", metal4=False, out_h32=True) == 512
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="grouped_buf", use_int8_nax=False) == 10304
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="atomic", use_int8_nax=False) == 10368
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="grouped_buf", use_int8_nax=True) == 6976
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="atomic", use_int8_nax=True) == 7040
    assert _snax.tg_memory_bytes("down", metal4=False) == 0

    for m4 in (False, True):
        for oh in (False, True):
            assert _snax.tg_memory_bytes("gate_up_glu", metal4=m4, out_h32=oh) <= _snax.MAX_TG_BYTES
            assert _snax.tg_memory_bytes("gate_up_glu_shared", metal4=m4, out_h32=oh) <= _snax.MAX_TG_BYTES
        for acc in ("grouped_buf", "atomic"):
            for i8 in (False, True):
                assert (
                    _snax.tg_memory_bytes("down", metal4=m4, accumulate=acc, use_int8_nax=i8)
                    <= _snax.MAX_TG_BYTES
                )


def test_inline_w8a8_math_cpu_exactness() -> None:
    rng = np.random.default_rng(2026)
    rows, k, out_n, gs = 16, 512, 128, 64
    # Intentionally skewed post-SwiGLU activations + large non-centered biases.
    h = (rng.standard_normal((rows, k)) * 0.8 + 0.6).astype(np.float32)
    h[3, :] = 0.0  # Exact zero row check
    w_u8 = rng.integers(0, 256, size=(out_n, k), dtype=np.uint8)
    sw = (rng.uniform(0.002, 0.02, size=(out_n, k // gs))).astype(np.float32)
    bw = (rng.uniform(-5.0, 5.0, size=(out_n, k // gs))).astype(np.float32)

    w_deq = (
        w_u8.reshape(out_n, k // gs, gs).astype(np.float32) * sw[:, :, None] + bw[:, :, None]
    ).reshape(out_n, k)
    ref = h @ w_deq.T
    got = _inline_w8a8_ref_np(h, w_u8, sw, bw, group_size=gs)

    assert np.all(got[3] == 0.0)
    cos = float(np.sum(ref * got) / (np.linalg.norm(ref) * np.linalg.norm(got)))
    rel_rmse = float(np.sqrt(np.mean((ref - got) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    assert cos > 0.99999, f"cos={cos}"
    assert rel_rmse < 5e-3, f"rel_rmse={rel_rmse}"

    # Verify NaN and Inf propagate as NaN rather than silently zeroing.
    h_bad = h.copy()
    h_bad[1, 10] = np.nan
    h_bad[2, 70] = np.inf
    got_bad = _inline_w8a8_ref_np(h_bad, w_u8, sw, bw, group_size=gs)
    assert np.all(np.isnan(got_bad[1]))
    assert np.all(np.isnan(got_bad[2]))
    assert np.all(np.isfinite(got_bad[0]))


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("shape", [(16, 256, 128, 8), (12, 192, 64, 4)])
def test_affine_8bit_gate_up_and_down_cpu_ref(
    dtype: Any, group_size: int, shape: tuple[int, int, int, int]
) -> None:
    """CPU reference verification for 8-bit affine gate_up + SwiGLU and down (FP16 & BF16)."""

    m, h_dim, i_dim, tk = shape
    e_cnt = 16
    rng = np.random.default_rng(8800 + h_dim + group_size + (1 if dtype == mx.bfloat16 else 0))

    gu_w, gu_s, gu_b = _pack_affine_random(
        rng, e_cnt, 2 * i_dim, h_dim, bits=8, group_size=group_size, scale_dtype=dtype
    )
    dn_w, dn_s, dn_b = _pack_affine_random(
        rng, e_cnt, h_dim, i_dim, bits=8, group_size=group_size, scale_dtype=dtype
    )
    assert tuple(gu_w.shape) == (e_cnt, 2 * i_dim, h_dim // 4)
    assert tuple(gu_s.shape) == (e_cnt, 2 * i_dim, h_dim // group_size)

    # Verify exact little-endian uchar4 lane unpack matches MLX dequantize in float32.
    gu_f32 = _dequant_affine8_f32_np(gu_w, gu_s, gu_b, group_size=group_size)
    gu_mlx_f32 = np.array(
        mx.dequantize(
            gu_w, gu_s.astype(mx.float32), gu_b.astype(mx.float32),
            group_size=group_size, bits=8, mode="affine",
        )
    )
    assert np.allclose(gu_f32, gu_mlx_f32, rtol=1e-6, atol=1e-7)

    gu_stage = _dequant_affine8_staged_np(
        gu_w, gu_s, gu_b, group_size=group_size, stage_dtype=dtype
    )
    dn_f32 = _dequant_affine8_f32_np(dn_w, dn_s, dn_b, group_size=group_size)
    dn_stage = _dequant_affine8_staged_np(
        dn_w, dn_s, dn_b, group_size=group_size, stage_dtype=dtype
    )

    eids = _make_mixed_multiplicity_routing(m, tk, e_cnt, seed=400 + m + group_size)
    ue, po, pi, nu = _build_csr_from_expert_ids(eids)
    ue_np, po_np, pi_np, nu_n = np.array(ue), np.array(po), np.array(pi), int(np.array(nu)[0])
    x = mx.array((rng.standard_normal((m, h_dim)) * 0.6).astype(np.float32)).astype(dtype)
    xf = np.array(x.astype(mx.float32))
    q_u8 = _unpack_u8_from_u32_np(np.array(gu_w)).astype(np.float32)
    sc_f = np.array(gu_s.astype(mx.float32))
    bi_f = np.array(gu_b.astype(mx.float32))
    ng = h_dim // group_size

    # Verify CSR column-dot factored formula: sum_g (sc * (x_g . q_g) + bi * sum(x_g)).
    col_ref = np.empty((m * tk, i_dim), dtype=np.float32)
    true_hg = np.empty((m * tk, i_dim), dtype=np.float32)
    stage_hg = np.empty((m * tk, i_dim), dtype=np.float32)
    true_dn = np.empty((m * tk, h_dim), dtype=np.float32)
    stage_dn = np.empty((m * tk, h_dim), dtype=np.float32)
    for g_i in range(nu_n):
        eid = int(ue_np[g_i])
        for pos in range(int(po_np[g_i]), int(po_np[g_i + 1])):
            rr = int(pi_np[pos]) // tk
            xr = xf[rr]
            xg = xr.reshape(ng, group_size)
            qg = q_u8[eid].reshape(2 * i_dim, ng, group_size)
            dots = np.einsum("gk,ngk->ng", xg, qg)
            xsum = np.sum(xg, axis=-1)[None, :]
            gv_col = np.sum(sc_f[eid] * dots + bi_f[eid] * xsum, axis=-1)
            col_ref[pos] = _silu_np(gv_col[:i_dim]) * gv_col[i_dim:]

            gv_t = xr @ gu_f32[eid].T
            true_hg[pos] = _silu_np(gv_t[:i_dim]) * gv_t[i_dim:]
            gv_s = xr @ gu_stage[eid].T
            act_s = _silu_np(gv_s[:i_dim]) * gv_s[i_dim:]
            stage_hg[pos] = np.array(mx.array(act_s).astype(dtype).astype(mx.float32))

            p_out = int(pi_np[pos])
            true_dn[p_out] = true_hg[pos] @ dn_f32[eid].T
            stage_dn[p_out] = np.array(
                mx.array(stage_hg[pos] @ dn_stage[eid].T).astype(dtype).astype(mx.float32)
            )

    col_rel = float(np.linalg.norm(col_ref - true_hg) / (np.linalg.norm(true_hg) + 1e-12))
    assert col_rel < 1e-5, f"col_dot rel_l2={col_rel}"

    max_rel = 0.008 if dtype == mx.bfloat16 else 0.002
    min_cos = 0.9999 if dtype == mx.bfloat16 else 0.99999
    for tag, got, ref in (("gate_up", stage_hg, true_hg), ("down", stage_dn, true_dn)):
        rel = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        assert rel < max_rel, f"{tag} rel_l2={rel} >= {max_rel}"
        assert cos > min_cos, f"{tag} cos={cos} <= {min_cos}"


def test_affine_8bit_bf16_native_avoids_half_overflow_and_underflow() -> None:
    """Native bfloat staging stays finite > 65504 and accurate on sub-half-normal 8b scales."""

    rng = np.random.default_rng(9123)
    m, k, n, gs = 16, 256, 128, 64

    # 1. Outlier activation exceeding FP16 max (65504)
    x_np = (rng.standard_normal((m, k)) * 0.5).astype(np.float32)
    x_np[0, 7] = 80000.0
    x_bf = mx.array(x_np).astype(mx.bfloat16)
    wq, sc, bi = _pack_affine_2d_random(rng, n, k, bits=8, group_size=gs, scale_dtype=mx.bfloat16)
    w_f32 = _dequant_affine8_f32_np(wq, sc, bi, group_size=gs)
    w_bf = _dequant_affine8_staged_np(wq, sc, bi, group_size=gs, stage_dtype=mx.bfloat16)
    xf = np.array(x_bf.astype(mx.float32))
    ref_out = xf @ w_f32.T
    got_bf = xf @ w_bf.T
    assert np.all(np.isfinite(got_bf))
    cos_out = float(np.sum(got_bf * ref_out) / (np.linalg.norm(got_bf) * np.linalg.norm(ref_out)))
    assert cos_out > 0.9999, f"outlier cos={cos_out}"
    # Confirm half downcast would have overflowed on the same input.
    assert not np.all(np.isfinite(np.array(x_bf.astype(mx.float16).astype(mx.float32))))

    # 2. Tiny weights whose 8-bit affine scales fall below FP16 min normal (6.1e-5)
    w_tiny = mx.array((rng.standard_normal((n, k)) * 1e-4).astype(np.float32)).astype(mx.bfloat16)
    wt_q, wt_s, wt_b = mx.quantize(w_tiny, group_size=gs, bits=8, mode="affine")
    assert float(np.max(np.abs(np.array(wt_s.astype(mx.float32))))) < 6.1e-5
    wt_f32 = _dequant_affine8_f32_np(wt_q, wt_s, wt_b, group_size=gs)
    wt_bf = _dequant_affine8_staged_np(wt_q, wt_s, wt_b, group_size=gs, stage_dtype=mx.bfloat16)
    x_unit = np.array(mx.array(rng.standard_normal((m, k)).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32))
    ref_t = x_unit @ wt_f32.T
    got_t = x_unit @ wt_bf.T
    rel_t = float(np.linalg.norm(got_t - ref_t) / (np.linalg.norm(ref_t) + 1e-12))
    cos_t = float(np.sum(got_t * ref_t) / (np.linalg.norm(got_t) * np.linalg.norm(ref_t)))
    assert rel_t < 0.005, f"tiny-scale rel_l2={rel_t}"
    assert cos_t > 0.9999, f"tiny-scale cos={cos_t}"


def _all_metal_compile_cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = [
        # 1. fwht32_prerotate
        ("fwht_bf16_bf16_sg", _snax.standalone_fwht32_metal(16, 2048, mx.bfloat16, mx.bfloat16, has_signs=True)),
        ("fwht_bf16_fp16_nosg", _snax.standalone_fwht32_metal(8, 2048, mx.bfloat16, mx.float16, has_signs=False)),
        ("fwht_fp16_fp16_sg", _snax.standalone_fwht32_metal(4, 512, mx.float16, mx.float16, has_signs=True)),
        ("fwht_fp16_bf16_nosg", _snax.standalone_fwht32_metal(2, 64, mx.float16, mx.bfloat16, has_signs=False)),
        # 2. gate_up_glu
        ("gu_lm4_bf16_h32sg", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            x_dtype=mx.bfloat16, scale_dtype=mx.bfloat16, out_dtype=mx.float16,
            out_h32=True, has_out_h32_signs=True, stream_hint=True,
        )),
        ("gu_lm4_bf16_fp16sc_h32", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            x_dtype=mx.bfloat16, scale_dtype=mx.float16, out_dtype=mx.bfloat16,
            out_h32=True, has_out_h32_signs=False, stream_hint=False,
        )),
        ("gu_lm4_fp16_noh32", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            x_dtype=mx.float16, scale_dtype=mx.float16, out_dtype=mx.float16,
            out_h32=False, stream_hint=True,
        )),
        ("gu_lm4_k192_tail", _snax.standalone_gate_up_glu_metal(
            192, 64, 4, mode="lut4_lm", bits=4, group_size=32,
            x_dtype=mx.bfloat16, out_h32=True, has_out_h32_signs=True, stream_hint=True,
        )),
        ("gu_aff4_g32_bf16", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="affine", bits=4, group_size=32,
            x_dtype=mx.bfloat16, out_h32=False, stream_hint=True,
        )),
        ("gu_aff4_g64_fp16_h32", _snax.standalone_gate_up_glu_metal(
            2560, 640, 10, mode="affine", bits=4, group_size=64,
            x_dtype=mx.float16, out_h32=True, has_out_h32_signs=True, stream_hint=False,
        )),
        ("gu_aff8_g64_bf16", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            x_dtype=mx.bfloat16, out_h32=False, stream_hint=True,
        )),
        ("gu_aff8_g64_fp16", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            x_dtype=mx.float16, out_h32=False, stream_hint=True,
        )),
        ("gu_aff8_g32_bf16_h32sg", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=32,
            x_dtype=mx.bfloat16, out_h32=True, has_out_h32_signs=True, stream_hint=False,
        )),
        ("gu_aff8_g32_fp16_h32", _snax.standalone_gate_up_glu_metal(
            2560, 640, 10, mode="affine", bits=8, group_size=32,
            x_dtype=mx.float16, out_h32=True, has_out_h32_signs=False, stream_hint=True,
        )),
        ("gu_aff8_g64_bf16_k192_tail", _snax.standalone_gate_up_glu_metal(
            192, 64, 4, mode="affine", bits=8, group_size=64,
            x_dtype=mx.bfloat16, out_h32=False, stream_hint=True,
        )),
        ("gu_aff8_g32_fp16_k64_min", _snax.standalone_gate_up_glu_metal(
            64, 64, 2, mode="affine", bits=8, group_size=32,
            x_dtype=mx.float16, out_h32=False, stream_hint=True,
        )),
        ("gu_aff8_g64_bf16_fp16sc", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            x_dtype=mx.bfloat16, scale_dtype=mx.float16, out_dtype=mx.bfloat16,
            out_h32=False, stream_hint=True,
        )),
        # 2b. gate_up_glu_shared (wave-1 group_idx==0 fused affine shared expert)
        ("gu_shared_lm4_bf16_sa8_g64_h32sg", _snax.standalone_gate_up_glu_shared_metal(
            8, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
            x_dtype=mx.float16, scale_dtype=mx.bfloat16, out_dtype=mx.float16,
            shared_x_dtype=mx.bfloat16, shared_scale_dtype=mx.bfloat16,
            out_h32=True, has_out_h32_signs=True, stream_hint=True,
        )),
        ("gu_shared_lm4_fp16_sa8_g64_h32sg", _snax.standalone_gate_up_glu_shared_metal(
            16, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
            x_dtype=mx.float16, scale_dtype=mx.float16, out_dtype=mx.float16,
            shared_x_dtype=mx.float16, shared_scale_dtype=mx.float16,
            out_h32=True, has_out_h32_signs=True, stream_hint=True,
        )),
        ("gu_shared_lm4_bf16_sa4_g64_h32", _snax.standalone_gate_up_glu_shared_metal(
            12, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=4, shared_group=64,
            x_dtype=mx.bfloat16, scale_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
            shared_x_dtype=mx.bfloat16, shared_scale_dtype=mx.bfloat16,
            out_h32=True, has_out_h32_signs=False, stream_hint=True,
        )),
        ("gu_shared_lm4_fp16_sa4_g64_noh32", _snax.standalone_gate_up_glu_shared_metal(
            4, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=4, shared_group=64,
            x_dtype=mx.float16, shared_x_dtype=mx.float16,
            out_h32=False, stream_hint=False,
        )),
        ("gu_shared_aff4_g64_fp16_sa8_g64", _snax.standalone_gate_up_glu_shared_metal(
            8, 2048, 512, 8, mode="affine", bits=4, group_size=64,
            shared_bits=8, shared_group=64,
            x_dtype=mx.float16, shared_x_dtype=mx.float16,
            out_h32=False, stream_hint=True,
        )),
        ("gu_shared_aff4_g32_bf16_sa4_g64", _snax.standalone_gate_up_glu_shared_metal(
            16, 2048, 512, 8, mode="affine", bits=4, group_size=32,
            shared_bits=4, shared_group=64,
            x_dtype=mx.bfloat16, shared_x_dtype=mx.bfloat16,
            out_h32=False, stream_hint=True,
        )),
        ("gu_shared_aff4_g32_bf16_sa8_g32_lt", _snax.standalone_gate_up_glu_shared_metal(
            5, 2048, 512, 8, mode="affine", bits=4, group_size=32,
            shared_inter=256, shared_bits=8, shared_group=32,
            x_dtype=mx.bfloat16, shared_x_dtype=mx.bfloat16,
            out_h32=False, stream_hint=False,
        )),
        ("gu_shared_lm4_k192_sa4_g32_gt", _snax.standalone_gate_up_glu_shared_metal(
            2, 192, 64, 4, mode="lut4_lm", bits=4, group_size=32,
            shared_inter=128, shared_bits=4, shared_group=32,
            x_dtype=mx.float16, shared_x_dtype=mx.float16,
            out_h32=True, has_out_h32_signs=True, stream_hint=True,
        )),
        ("gu_shared_lm4_k192_sa8_g64_m9", _snax.standalone_gate_up_glu_shared_metal(
            9, 192, 128, 4, mode="lut4_lm", bits=4, group_size=32,
            shared_inter=128, shared_bits=8, shared_group=64,
            x_dtype=mx.bfloat16, shared_x_dtype=mx.bfloat16,
            out_h32=False, stream_hint=True,
        )),
        ("gu_shared_aff8_g64_bf16_sa8_g64", _snax.standalone_gate_up_glu_shared_metal(
            16, 2048, 512, 8, mode="affine", bits=8, group_size=64,
            shared_bits=8, shared_group=64,
            x_dtype=mx.bfloat16, shared_x_dtype=mx.bfloat16,
            out_h32=False, stream_hint=True,
        )),
        ("gu_shared_aff8_g64_fp16_sa8_g64", _snax.standalone_gate_up_glu_shared_metal(
            16, 2048, 512, 8, mode="affine", bits=8, group_size=64,
            shared_bits=8, shared_group=64,
            x_dtype=mx.float16, shared_x_dtype=mx.float16,
            out_h32=False, stream_hint=True,
        )),
        ("gu_shared_aff8_g64_bf16_sa8_g32_mixed", _snax.standalone_gate_up_glu_shared_metal(
            12, 2048, 512, 8, mode="affine", bits=8, group_size=64,
            shared_bits=8, shared_group=32,
            x_dtype=mx.bfloat16, shared_x_dtype=mx.float16,
            out_h32=True, has_out_h32_signs=True, stream_hint=False,
        )),
        # 3. down
        ("dn_lm4_gb_fp16_bf16", _snax.standalone_down_metal(
            2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            h_dtype=mx.float16, scale_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
            accumulate="grouped_buf", stream_hint=True,
        )),
        ("dn_lm4_atomic_bf16", _snax.standalone_down_metal(
            2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            h_dtype=mx.bfloat16, scale_dtype=mx.float16, out_dtype=mx.float32,
            score_dtype=mx.bfloat16, accumulate="atomic", stream_hint=True,
        )),
        ("dn_lm4_k192_tail", _snax.standalone_down_metal(
            128, 192, 4, mode="lut4_lm", bits=4, group_size=32,
            h_dtype=mx.float16, out_dtype=mx.float16, accumulate="grouped_buf",
            stream_hint=True,
        )),
        ("dn_aff4_g32_gb", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=4, group_size=32,
            h_dtype=mx.bfloat16, out_dtype=mx.bfloat16, accumulate="grouped_buf",
            stream_hint=False,
        )),
        ("dn_aff4_g64_atomic", _snax.standalone_down_metal(
            2560, 640, 10, mode="affine", bits=4, group_size=64,
            h_dtype=mx.float16, out_dtype=mx.float16, score_dtype=mx.float32,
            accumulate="atomic", stream_hint=True,
        )),
        ("dn_aff8_g32_half_gb", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=32,
            h_dtype=mx.float16, out_dtype=mx.float16, accumulate="grouped_buf",
            use_int8_nax=False, stream_hint=True,
        )),
        ("dn_aff8_g32_bf16_gb", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=32,
            h_dtype=mx.bfloat16, out_dtype=mx.bfloat16, accumulate="grouped_buf",
            use_int8_nax=False, stream_hint=True,
        )),
        ("dn_aff8_g64_fp16_gb", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.float16, out_dtype=mx.float16, accumulate="grouped_buf",
            use_int8_nax=False, stream_hint=True,
        )),
        ("dn_aff8_g64_bf16_gb", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.bfloat16, out_dtype=mx.bfloat16, accumulate="grouped_buf",
            use_int8_nax=False, stream_hint=True,
        )),
        ("dn_aff8_g64_half_atomic", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.float16, out_dtype=mx.float32, score_dtype=mx.float16,
            accumulate="atomic", use_int8_nax=False, stream_hint=False,
        )),
        ("dn_aff8_g64_i8_gb_fp16", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.float16, out_dtype=mx.bfloat16, accumulate="grouped_buf",
            use_int8_nax=True, stream_hint=True,
        )),
        ("dn_aff8_g64_i8_atomic_bf16", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.bfloat16, out_dtype=mx.bfloat16, score_dtype=mx.float32,
            accumulate="atomic", use_int8_nax=True, stream_hint=True,
        )),
        ("dn_aff8_g64_i8_k192_tail", _snax.standalone_down_metal(
            128, 192, 4, mode="affine", bits=8, group_size=64,
            h_dtype=mx.bfloat16, out_dtype=mx.float32, score_dtype=mx.float32,
            accumulate="atomic", use_int8_nax=True, stream_hint=False,
        )),
    ]
    return cases


_METAL_CASES = _all_metal_compile_cases()


@pytest.mark.parametrize("std", ["metal3.1", "metal4.0"])
@pytest.mark.parametrize("case_name,source", _METAL_CASES, ids=[c[0] for c in _METAL_CASES])
def test_offline_metal_compile(std: str, case_name: str, source: str) -> None:
    rc, diag = _compile_metal_offline(source, std)
    assert rc == 0, f"{case_name} failed under -std={std} (rc={rc}):\n{diag}"


@pytest.mark.parametrize(
    "case_name,source,want_stage,want_unpack,want_sym",
    [
        (
            "gu_aff8_g64_bf16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=64, x_dtype=mx.bfloat16
            ),
            "tensor<threadgroup bfloat,",
            "mtplx_unpack_aff8_32_bfloat(",
            "__tensorops_impl_matmul2d_op_run_cooperative_tg_b16_tg_b16_f32",
        ),
        (
            "gu_aff8_g32_bf16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=32, x_dtype=mx.bfloat16
            ),
            "tensor<threadgroup bfloat,",
            "mtplx_unpack_aff8_32_bfloat(",
            "__tensorops_impl_matmul2d_op_run_cooperative_tg_b16_tg_b16_f32",
        ),
        (
            "gu_aff8_g64_fp16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=64, x_dtype=mx.float16
            ),
            "tensor<threadgroup half,",
            "mtplx_unpack_aff8_32_half(",
            "__tensorops_impl_matmul2d_op_run_cooperative_tg_f16_tg_f16_f32",
        ),
        (
            "gu_aff8_g32_fp16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=32, x_dtype=mx.float16
            ),
            "tensor<threadgroup half,",
            "mtplx_unpack_aff8_32_half(",
            "__tensorops_impl_matmul2d_op_run_cooperative_tg_f16_tg_f16_f32",
        ),
        (
            "dn_aff8_g64_bf16",
            _snax.standalone_down_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=64,
                h_dtype=mx.bfloat16, out_dtype=mx.bfloat16, use_int8_nax=False,
            ),
            "tensor<threadgroup bfloat,",
            "mtplx_unpack_aff8_32_bfloat(",
            "__tensorops_impl_matmul2d_op_run_cooperative_tg_b16_tg_b16_f32",
        ),
        (
            "dn_aff8_g64_fp16",
            _snax.standalone_down_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=64,
                h_dtype=mx.float16, out_dtype=mx.float16, use_int8_nax=False,
            ),
            "tensor<threadgroup half,",
            "mtplx_unpack_aff8_32_half(",
            "__tensorops_impl_matmul2d_op_run_cooperative_tg_f16_tg_f16_f32",
        ),
    ],
    ids=[
        "gu_aff8_g64_bf16",
        "gu_aff8_g32_bf16",
        "gu_aff8_g64_fp16",
        "gu_aff8_g32_fp16",
        "dn_aff8_g64_bf16",
        "dn_aff8_g64_fp16",
    ],
)
def test_offline_metal40_aff8_native_nax_intrinsics(
    case_name: str, source: str, want_stage: str, want_unpack: str, want_sym: str
) -> None:
    """Prove BF16 8b emits native bfloat NAX matmul2d and FP16 8b emits native half."""

    assert want_stage in source, f"{case_name} missing {want_stage}"
    assert want_unpack in source, f"{case_name} missing {want_unpack}"
    rc, ir, err = _compile_metal_offline_ir(source, "metal4.0")
    assert rc == 0, f"{case_name} IR compile failed (rc={rc}):\n{err}"
    assert want_sym in ir, f"{case_name} missing AIR intrinsic {want_sym}"


def test_law4_and_msl_hygiene() -> None:
    # Encoded tokens keep forbidden identifiers out of this test file itself.
    forbidden_b64 = (
        "bWx4LXNlcnZl",
        "bWx4X3NlcnZl",
        "b21seA==",
        "c3BsYXNo",
        "dXp1",
        "bWx4ZmFzdA==",
        "bGxhbWEuY3Bw",
        "dmxseA==",
    )
    forbidden = [base64.b64decode(t).decode("ascii") for t in forbidden_b64]

    for path in (_MODULE_PATH, _TEST_PATH):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash (U+2014) found in {path.name}"
        low = text.lower()
        for tok in forbidden:
            assert re.search(rf"\b{re.escape(tok)}\b", low) is None, (
                f"forbidden identifier hit in {path.name}"
            )
        fan_tool = "thermal" + "forge"
        assert fan_tool not in low, f"{fan_tool} reference in {path.name}"

    # Verify generated MSL has zero C++ lambdas, proper buffer omissions, and 64-bit expert indexing.
    for case_name, src in _METAL_CASES:
        assert "[&]" not in src, f"C++ capture lambda in {case_name}"
        assert "[=]" not in src, f"C++ capture lambda in {case_name}"
        assert "[](" not in src, f"C++ lambda in {case_name}"
        assert "\u2014" not in src, f"em dash in {case_name}"
        if "lm4" in case_name:
            assert re.search(r"\bgu_biases\b", src) is None and re.search(r"\bdn_biases\b", src) is None, (
                f"lut4_lm kernel {case_name} must omit routed biases parameter"
            )
        if case_name.startswith("gu_shared_"):
            assert src.count("threadgroup TgGateUpNax tg;") == 1, (
                f"{case_name} must share a single TgGateUpNax instance (no doubled TG SRAM)"
            )
            assert "TgGateUpSgScratch u[2];" in src, (
                f"{case_name} must preserve per-SG disjoint TgGateUpSgScratch u[2]"
            )
            assert "static_assert(sizeof(TgGateUpNax) == 10304u" in src
            assert "if (raw_group_idx == 0u)" in src
            assert "const uint32_t group_idx = raw_group_idx - 1u;" in src
            assert re.search(r"\bshared_gu_biases\b", src) is not None
        if case_name.startswith("dn_") and "_gb" in case_name:
            assert "route_scores" not in src, (
                f"grouped_buf kernel {case_name} must omit route_scores parameter"
            )
        if case_name.startswith(("gu_", "dn_")):
            assert "uint64_t(unique_experts[group_idx])" in src
            assert "static_assert(sizeof(" in src or "MTPLX_HAS_METAL4_MPP" in src


# ---------------------------------------------------------------------------
# Lead GPU parity & benchmark CLI (NEVER executed by pytest -m "not gpu")
# ---------------------------------------------------------------------------


def _pack_lm4_random(
    rng: np.random.Generator, e: int, out_dim: int, in_dim: int, *, scale_dtype: Any
) -> tuple[mx.array, mx.array]:
    w_u32 = rng.integers(0, 1 << 32, size=(e, out_dim, in_dim // 8), dtype=np.uint32)
    sc = (rng.uniform(0.01, 0.08, size=(e, out_dim, in_dim // 32))).astype(np.float32)
    return mx.array(w_u32, dtype=mx.uint32), mx.array(sc).astype(scale_dtype)


def _pack_affine_random(
    rng: np.random.Generator,
    e: int,
    out_dim: int,
    in_dim: int,
    *,
    bits: int,
    group_size: int,
    scale_dtype: Any,
) -> tuple[mx.array, mx.array, mx.array]:
    dense = (rng.standard_normal((e, out_dim, in_dim)) * 0.05).astype(np.float32)
    w, s, b = mx.quantize(
        mx.array(dense).astype(scale_dtype), group_size=group_size, bits=bits, mode="affine"
    )
    mx.eval(w, s, b)
    return w, s, b


def _pack_affine_2d_random(
    rng: np.random.Generator,
    out_dim: int,
    in_dim: int,
    *,
    bits: int,
    group_size: int,
    scale_dtype: Any,
) -> tuple[mx.array, mx.array, mx.array]:
    dense = (rng.standard_normal((out_dim, in_dim)) * 0.05).astype(np.float32)
    w, s, b = mx.quantize(
        mx.array(dense).astype(scale_dtype), group_size=group_size, bits=bits, mode="affine"
    )
    mx.eval(w, s, b)
    return w, s, b


def _check_metrics(name: str, got: np.ndarray, ref: np.ndarray, *, max_abs_tol: float, min_cos: float, max_rel_rmse: float) -> None:
    got_f = got.astype(np.float32)
    ref_f = ref.astype(np.float32)
    assert np.all(np.isfinite(got_f)), f"{name}: non-finite output"
    max_abs = float(np.max(np.abs(got_f - ref_f)))
    rmse = float(np.sqrt(np.mean((got_f - ref_f) ** 2)))
    ref_rms = float(np.sqrt(np.mean(ref_f ** 2))) + 1e-12
    rel_rmse = rmse / ref_rms
    denom = float(np.linalg.norm(got_f) * np.linalg.norm(ref_f)) + 1e-12
    cos = float(np.sum(got_f * ref_f) / denom)
    ok = max_abs <= max_abs_tol and cos >= min_cos and rel_rmse <= max_rel_rmse
    status = "PASS" if ok else "FAIL"
    print(
        f"  [{status}] {name:<44} max_abs={max_abs:.5f} rel_rmse={rel_rmse:.5f} cos={cos:.6f}"
    )
    if not ok:
        raise AssertionError(
            f"{name} out of tolerance: max_abs={max_abs} (tol {max_abs_tol}), "
            f"rel_rmse={rel_rmse} (tol {max_rel_rmse}), cos={cos} (min {min_cos})"
        )


def _run_gpu_parity() -> int:
    mx.set_default_device(mx.gpu)
    print(f"GPU parity on device={mx.default_device()} arch={nax_detect.gpu_architecture()} nax={nax_detect.nax_available()}")
    rng = np.random.default_rng(314159)

    # 1. fwht32_prerotate_rows parity
    for dt in (mx.float16, mx.bfloat16):
        for odt in (mx.float16, mx.bfloat16):
            for use_s in (False, True):
                x = mx.array(rng.standard_normal((16, 2048)).astype(np.float32) * 0.5).astype(dt)
                sg = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(2048,)), dtype=mx.int8) if use_s else None
                got = _snax.fwht32_prerotate_rows(x, sg, out_dtype=odt)
                ref = _mgv._fwht32_pre_f32(x, sg).astype(odt)
                mx.eval(got, ref)
                tol = 1e-2 if odt == mx.bfloat16 else 2e-3
                _check_metrics(
                    f"fwht32_{_snax._dtype_tag(dt)}->{_snax._dtype_tag(odt)}_sg{int(use_s)}",
                    np.array(got.astype(mx.float32)),
                    np.array(ref.astype(mx.float32)),
                    max_abs_tol=tol,
                    min_cos=0.9999,
                    max_rel_rmse=0.01,
                )

    e_cnt, h_dim, i_dim, tk = 32, 256, 128, 8
    gu_lm4_w, gu_lm4_s = _pack_lm4_random(rng, e_cnt, 2 * i_dim, h_dim, scale_dtype=mx.bfloat16)
    dn_lm4_w, dn_lm4_s = _pack_lm4_random(rng, e_cnt, h_dim, i_dim, scale_dtype=mx.bfloat16)
    gu_a4_32 = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=4, group_size=32, scale_dtype=mx.bfloat16)
    gu_a4_64 = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=4, group_size=64, scale_dtype=mx.float16)
    gu_a8_32_bf = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=8, group_size=32, scale_dtype=mx.bfloat16)
    gu_a8_32_fp = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=8, group_size=32, scale_dtype=mx.float16)
    gu_a8_64_bf = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=8, group_size=64, scale_dtype=mx.bfloat16)
    gu_a8_64_fp = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=8, group_size=64, scale_dtype=mx.float16)
    dn_a4_32 = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=4, group_size=32, scale_dtype=mx.bfloat16)
    dn_a4_64 = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=4, group_size=64, scale_dtype=mx.float16)
    dn_a8_32 = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=8, group_size=32, scale_dtype=mx.float16)
    dn_a8_32_bf = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=8, group_size=32, scale_dtype=mx.bfloat16)
    dn_a8_64 = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=8, group_size=64, scale_dtype=mx.bfloat16)
    dn_a8_64_fp = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=8, group_size=64, scale_dtype=mx.float16)
    gu_signs = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(h_dim,)), dtype=mx.int8)
    dn_signs = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(i_dim,)), dtype=mx.int8)
    mx.eval(gu_lm4_w, gu_lm4_s, dn_lm4_w, dn_lm4_s, gu_signs, dn_signs)

    # Pre-dequant float32 references for exact comparison
    gu_lm4_f32 = np.array(_mgv._dequant_lm4_subset_f32(gu_lm4_w, gu_lm4_s, 32))
    dn_lm4_f32 = np.array(_mgv._dequant_lm4_subset_f32(dn_lm4_w, dn_lm4_s, 32))
    gu_a4_32_f32 = np.array(mx.dequantize(*gu_a4_32, group_size=32, bits=4).astype(mx.float32))
    gu_a4_64_f32 = np.array(mx.dequantize(*gu_a4_64, group_size=64, bits=4).astype(mx.float32))
    gu_a8_32_bf_f32 = _dequant_affine8_f32_np(*gu_a8_32_bf, group_size=32)
    gu_a8_32_fp_f32 = _dequant_affine8_f32_np(*gu_a8_32_fp, group_size=32)
    gu_a8_64_bf_f32 = _dequant_affine8_f32_np(*gu_a8_64_bf, group_size=64)
    gu_a8_64_fp_f32 = _dequant_affine8_f32_np(*gu_a8_64_fp, group_size=64)
    dn_a4_32_f32 = np.array(mx.dequantize(*dn_a4_32, group_size=32, bits=4).astype(mx.float32))
    dn_a4_64_f32 = np.array(mx.dequantize(*dn_a4_64, group_size=64, bits=4).astype(mx.float32))
    dn_a8_32_f32 = np.array(mx.dequantize(*dn_a8_32, group_size=32, bits=8).astype(mx.float32))
    dn_a8_32_bf_f32 = _dequant_affine8_f32_np(*dn_a8_32_bf, group_size=32)
    dn_a8_64_f32 = np.array(mx.dequantize(*dn_a8_64, group_size=64, bits=8).astype(mx.float32))
    dn_a8_64_bf_exact = _dequant_affine8_f32_np(*dn_a8_64, group_size=64)
    dn_a8_64_fp_f32 = _dequant_affine8_f32_np(*dn_a8_64_fp, group_size=64)

    # 2. Mixed multiplicity parity across M in (2, 4, 6, 8, 12, 16)
    for m in (2, 4, 6, 8, 12, 16):
        eids = _make_mixed_multiplicity_routing(m, tk, e_cnt, seed=100 + m)
        ue, po, pi, nu = _build_csr_from_expert_ids(eids)
        groups = _mgv.ExpertGroups(ue, po, pi, nu)
        sc_np = rng.uniform(0.05, 0.25, size=(m, tk)).astype(np.float32)
        sc_np /= sc_np.sum(axis=-1, keepdims=True)
        scores = mx.array(sc_np, dtype=mx.float32)
        x_bf = mx.array(rng.standard_normal((m, h_dim)).astype(np.float32) * 0.4).astype(mx.bfloat16)
        x_fp = x_bf.astype(mx.float16)
        mx.eval(ue, po, pi, nu, scores, x_bf, x_fp)

        # (a) lut4_lm + H32 chained into down (grouped_buf + atomic + [:1] view)
        x_rot = _snax.fwht32_prerotate_rows(x_bf, gu_signs, out_dtype=mx.float16)
        h_grp = _snax.moe_staged_nax_gate_up_glu(
            x_rot, _mgv.one_expert_view(gu_lm4_w), _mgv.one_expert_view(gu_lm4_s), None,
            ue, po, pi, nu, top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
            out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16,
        )
        y_gb = _snax.moe_staged_nax_down(
            h_grp, _mgv.one_expert_view(dn_lm4_w), _mgv.one_expert_view(dn_lm4_s), None,
            ue, po, pi, nu, scores, rows=m, top_k=tk, hidden=h_dim,
            mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.bfloat16, accumulate="grouped_buf",
        )
        y_at = _snax.moe_staged_nax_down(
            h_grp, _mgv.one_expert_view(dn_lm4_w), _mgv.one_expert_view(dn_lm4_s), None,
            ue, po, pi, nu, scores, rows=m, top_k=tk, hidden=h_dim,
            mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.float32, accumulate="atomic",
        )
        # Also compare against moe_grouped_verify on exact same inputs
        rh_mgv = _mgv.grouped_routed_glu(
            x_bf, gu_lm4_w, gu_lm4_s, None, groups,
            top_k=tk, bits=4, group_size=32, routed_mode="lut4_lm", routed_h32=True, signs=gu_signs,
        )
        dn_mgv = _mgv.grouped_routed_down(
            rh_mgv, dn_lm4_w, dn_lm4_s, None, groups,
            bits=4, group_size=32, routed_mode="lut4_lm", routed_h32=True, signs=dn_signs,
        )
        mx.eval(y_gb, y_at, dn_mgv)
        # Exact f32 reference
        xr_f32 = np.array(_mgv._fwht32_pre_f32(x_bf, gu_signs))
        ref_gb = np.empty((m, tk, h_dim), dtype=np.float32)
        for r in range(m):
            for k_s in range(tk):
                e_id = int(eids[r, k_s])
                gu_v = xr_f32[r] @ gu_lm4_f32[e_id].T
                act = _silu_np(gu_v[:i_dim]) * gu_v[i_dim:]
                act_rot = np.array(_mgv._fwht32_pre_f32(mx.array(act[None, :]), dn_signs))[0]
                ref_gb[r, k_s] = act_rot @ dn_lm4_f32[e_id].T
        ref_sum = np.sum(ref_gb * sc_np[:, :, None], axis=1)
        _check_metrics(f"m{m}_lm4_h32_gb_vs_f32_view1", np.array(y_gb.astype(mx.float32)), ref_gb, max_abs_tol=0.08, min_cos=0.999, max_rel_rmse=0.02)
        _check_metrics(f"m{m}_lm4_h32_gb_vs_mgv", np.array(y_gb.astype(mx.float32)), np.array(dn_mgv.astype(mx.float32)), max_abs_tol=0.10, min_cos=0.999, max_rel_rmse=0.025)
        _check_metrics(f"m{m}_lm4_h32_atomic_vs_f32_view1", np.array(y_at), ref_sum, max_abs_tol=0.05, min_cos=0.999, max_rel_rmse=0.02)

        # (b) affine 4b/g32 (bf16)
        hg_a32 = _snax.moe_staged_nax_gate_up_glu(
            x_bf, *gu_a4_32, ue, po, pi, nu,
            top_k=tk, inter=i_dim, mode="affine", bits=4, group_size=32, out_dtype=mx.bfloat16,
        )
        yd_a32 = _snax.moe_staged_nax_down(
            hg_a32, *dn_a4_32, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=4, group_size=32,
            out_dtype=mx.bfloat16, accumulate="atomic",
        )
        mx.eval(yd_a32)
        xb_f32 = np.array(x_bf.astype(mx.float32))
        ref_a32 = np.zeros((m, h_dim), dtype=np.float32)
        for r in range(m):
            for k_s in range(tk):
                e_id = int(eids[r, k_s])
                gv = xb_f32[r] @ gu_a4_32_f32[e_id].T
                act = _silu_np(gv[:i_dim]) * gv[i_dim:]
                ref_a32[r] += sc_np[r, k_s] * (act @ dn_a4_32_f32[e_id].T)
        _check_metrics(f"m{m}_aff4_g32_atomic_vs_f32", np.array(yd_a32.astype(mx.float32)), ref_a32, max_abs_tol=0.05, min_cos=0.999, max_rel_rmse=0.02)

        # (c) affine 4b/g64 (fp16) + affine 8b/g32 down
        hg_a64 = _snax.moe_staged_nax_gate_up_glu(
            x_fp, *gu_a4_64, ue, po, pi, nu,
            top_k=tk, inter=i_dim, mode="affine", bits=4, group_size=64, out_dtype=mx.float16,
        )
        yd_a64 = _snax.moe_staged_nax_down(
            hg_a64, *dn_a4_64, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=4, group_size=64,
            out_dtype=mx.float16, accumulate="grouped_buf",
        )
        yd_a8_32 = _snax.moe_staged_nax_down(
            hg_a64, *dn_a8_32, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=32,
            out_dtype=mx.float16, accumulate="grouped_buf", use_int8_nax=False,
        )
        mx.eval(yd_a64, yd_a8_32)
        xf_f32 = np.array(x_fp.astype(mx.float32))
        ref_a64 = np.empty((m, tk, h_dim), dtype=np.float32)
        ref_a8_32 = np.empty((m, tk, h_dim), dtype=np.float32)
        for r in range(m):
            for k_s in range(tk):
                e_id = int(eids[r, k_s])
                gv = xf_f32[r] @ gu_a4_64_f32[e_id].T
                act = _silu_np(gv[:i_dim]) * gv[i_dim:]
                ref_a64[r, k_s] = act @ dn_a4_64_f32[e_id].T
                ref_a8_32[r, k_s] = act @ dn_a8_32_f32[e_id].T
        _check_metrics(f"m{m}_aff4_g64_gb_vs_f32", np.array(yd_a64.astype(mx.float32)), ref_a64, max_abs_tol=0.04, min_cos=0.9995, max_rel_rmse=0.01)
        _check_metrics(f"m{m}_aff8_g32_half_gb_vs_f32", np.array(yd_a8_32.astype(mx.float32)), ref_a8_32, max_abs_tol=0.04, min_cos=0.9995, max_rel_rmse=0.01)

        # (d) affine 8b/g64 down: half NAX AND inline W8A8 INT8 NAX (grouped_buf + atomic)
        hg_raw = mx.array(rng.standard_normal((m * tk, i_dim)).astype(np.float32) * 0.5 + 0.2).astype(mx.float16)
        mx.eval(hg_raw)
        yd_8_half = _snax.moe_staged_nax_down(
            hg_raw, *dn_a8_64, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
            out_dtype=mx.bfloat16, accumulate="grouped_buf", use_int8_nax=False,
        )
        yd_8_i8_gb = _snax.moe_staged_nax_down(
            hg_raw, *dn_a8_64, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
            out_dtype=mx.bfloat16, accumulate="grouped_buf", use_int8_nax=True,
        )
        yd_8_i8_at = _snax.moe_staged_nax_down(
            hg_raw, *dn_a8_64, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
            out_dtype=mx.float32, accumulate="atomic", use_int8_nax=True,
        )
        mx.eval(yd_8_half, yd_8_i8_gb, yd_8_i8_at)
        hg_np = np.array(hg_raw.astype(mx.float32))
        pi_np = np.array(pi)
        po_np = np.array(po)
        ue_np = np.array(ue)
        nu_int = int(np.array(nu)[0])
        ref_8_gb = np.empty((m * tk, h_dim), dtype=np.float32)
        for g_idx in range(nu_int):
            e_id = int(ue_np[g_idx])
            for pos in range(int(po_np[g_idx]), int(po_np[g_idx + 1])):
                ref_8_gb[int(pi_np[pos])] = hg_np[pos] @ dn_a8_64_f32[e_id].T
        ref_8_gb = ref_8_gb.reshape(m, tk, h_dim)
        ref_8_sum = np.sum(ref_8_gb * sc_np[:, :, None], axis=1)
        _check_metrics(f"m{m}_aff8_g64_half_gb_vs_f32", np.array(yd_8_half.astype(mx.float32)), ref_8_gb, max_abs_tol=0.05, min_cos=0.9995, max_rel_rmse=0.015)
        _check_metrics(f"m{m}_aff8_g64_i8_gb_vs_f32", np.array(yd_8_i8_gb.astype(mx.float32)), ref_8_gb, max_abs_tol=0.08, min_cos=0.999, max_rel_rmse=0.025)
        _check_metrics(f"m{m}_aff8_g64_i8_atomic_vs_f32", np.array(yd_8_i8_at), ref_8_sum, max_abs_tol=0.05, min_cos=0.999, max_rel_rmse=0.025)

        # (e) Opt-Quality affine 8b/g64 gate_up + down chained (BF16 native bfloat & FP16 half, [:1] views)
        for tag, x_cur, x_cur_f, gu_p, gu_ref, dn_p, dn_ref, dt_cur, tol_abs, tol_cos, tol_rel in (
            ("bf16", x_bf, xb_f32, gu_a8_64_bf, gu_a8_64_bf_f32, dn_a8_64, dn_a8_64_bf_exact, mx.bfloat16, 0.04, 0.9995, 0.015),
            ("fp16", x_fp, xf_f32, gu_a8_64_fp, gu_a8_64_fp_f32, dn_a8_64_fp, dn_a8_64_fp_f32, mx.float16, 0.02, 0.9999, 0.005),
        ):
            hg_8 = _snax.moe_staged_nax_gate_up_glu(
                x_cur,
                _mgv.one_expert_view(gu_p[0]),
                _mgv.one_expert_view(gu_p[1]),
                _mgv.one_expert_view(gu_p[2]),
                ue, po, pi, nu,
                top_k=tk, inter=i_dim, mode="affine", bits=8, group_size=64, out_dtype=dt_cur,
            )
            yd_8_gb = _snax.moe_staged_nax_down(
                hg_8,
                _mgv.one_expert_view(dn_p[0]),
                _mgv.one_expert_view(dn_p[1]),
                _mgv.one_expert_view(dn_p[2]),
                ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
                out_dtype=dt_cur, accumulate="grouped_buf", use_int8_nax=False,
            )
            yd_8_at = _snax.moe_staged_nax_down(
                hg_8,
                _mgv.one_expert_view(dn_p[0]),
                _mgv.one_expert_view(dn_p[1]),
                _mgv.one_expert_view(dn_p[2]),
                ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
                out_dtype=mx.float32, accumulate="atomic", use_int8_nax=False,
            )
            mx.eval(hg_8, yd_8_gb, yd_8_at)
            ref_gb8 = np.empty((m, tk, h_dim), dtype=np.float32)
            for r in range(m):
                for k_s in range(tk):
                    e_id = int(eids[r, k_s])
                    gv = x_cur_f[r] @ gu_ref[e_id].T
                    act = _silu_np(gv[:i_dim]) * gv[i_dim:]
                    ref_gb8[r, k_s] = act @ dn_ref[e_id].T
            ref_sum8 = np.sum(ref_gb8 * sc_np[:, :, None], axis=1)
            _check_metrics(f"m{m}_aff8_g64_{tag}_gb_view1", np.array(yd_8_gb.astype(mx.float32)), ref_gb8, max_abs_tol=tol_abs, min_cos=tol_cos, max_rel_rmse=tol_rel)
            _check_metrics(f"m{m}_aff8_g64_{tag}_at_view1", np.array(yd_8_at), ref_sum8, max_abs_tol=tol_abs, min_cos=tol_cos, max_rel_rmse=tol_rel)

        # (f) affine 8b/g32 gate_up (BF16 with out_h32 + signs, FP16 plain) & BF16 down
        hg_8_32_bf = _snax.moe_staged_nax_gate_up_glu(
            x_bf, *gu_a8_32_bf, ue, po, pi, nu,
            top_k=tk, inter=i_dim, mode="affine", bits=8, group_size=32,
            out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.bfloat16,
        )
        yd_8_32_bf = _snax.moe_staged_nax_down(
            hg_8_32_bf, *dn_a8_32_bf, ue, po, pi, nu, scores,
            rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=32,
            out_dtype=mx.bfloat16, accumulate="grouped_buf", use_int8_nax=False,
        )
        hg_8_32_fp = _snax.moe_staged_nax_gate_up_glu(
            x_fp, *gu_a8_32_fp, ue, po, pi, nu,
            top_k=tk, inter=i_dim, mode="affine", bits=8, group_size=32, out_dtype=mx.float16,
        )
        mx.eval(hg_8_32_bf, yd_8_32_bf, hg_8_32_fp)
        ref_832_bf = np.empty((m, tk, h_dim), dtype=np.float32)
        for r in range(m):
            for k_s in range(tk):
                e_id = int(eids[r, k_s])
                gv = xb_f32[r] @ gu_a8_32_bf_f32[e_id].T
                act = _silu_np(gv[:i_dim]) * gv[i_dim:]
                act_rot = np.array(_mgv._fwht32_pre_f32(mx.array(act[None, :]), dn_signs))[0]
                ref_832_bf[r, k_s] = act_rot @ dn_a8_32_bf_f32[e_id].T
        ref_hg832_fp = np.empty((m * tk, i_dim), dtype=np.float32)
        for g_idx in range(nu_int):
            e_id = int(ue_np[g_idx])
            for pos in range(int(po_np[g_idx]), int(po_np[g_idx + 1])):
                rr = int(pi_np[pos]) // tk
                gv = xf_f32[rr] @ gu_a8_32_fp_f32[e_id].T
                ref_hg832_fp[pos] = _silu_np(gv[:i_dim]) * gv[i_dim:]
        _check_metrics(f"m{m}_aff8_g32_bf16_h32_gb", np.array(yd_8_32_bf.astype(mx.float32)), ref_832_bf, max_abs_tol=0.05, min_cos=0.9995, max_rel_rmse=0.015)
        _check_metrics(f"m{m}_aff8_g32_fp16_gu", np.array(hg_8_32_fp.astype(mx.float32)), ref_hg832_fp, max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.005)

    # 3. Non-128-multiple K=192 tail + column_max_rows=0 / 16 sweep
    m_t, h_t, i_t, tk_t = 12, 192, 192, 4
    eids_t = _make_mixed_multiplicity_routing(m_t, tk_t, 16, seed=999)
    ue_t, po_t, pi_t, nu_t = _build_csr_from_expert_ids(eids_t)
    w_t, s_t = _pack_lm4_random(rng, 16, 2 * i_t, h_t, scale_dtype=mx.float16)
    x_t = mx.array(rng.standard_normal((m_t, h_t)).astype(np.float32) * 0.4).astype(mx.float16)
    mx.eval(ue_t, po_t, pi_t, nu_t, w_t, s_t, x_t)
    out_cm0 = _snax.moe_staged_nax_gate_up_glu(
        x_t, w_t, s_t, None, ue_t, po_t, pi_t, nu_t,
        top_k=tk_t, inter=i_t, mode="lut4_lm", bits=4, group_size=32, column_max_rows=0,
    )
    out_cm16 = _snax.moe_staged_nax_gate_up_glu(
        x_t, w_t, s_t, None, ue_t, po_t, pi_t, nu_t,
        top_k=tk_t, inter=i_t, mode="lut4_lm", bits=4, group_size=32, column_max_rows=16,
    )
    mx.eval(out_cm0, out_cm16)
    _check_metrics(
        "k192_tail_cm0_nax_vs_cm16_col",
        np.array(out_cm0.astype(mx.float32)),
        np.array(out_cm16.astype(mx.float32)),
        max_abs_tol=0.05,
        min_cos=0.9995,
        max_rel_rmse=0.01,
    )
    for tag, dt_t, tol_abs, tol_cos, tol_rel in (
        ("bf16", mx.bfloat16, 0.04, 0.9995, 0.012),
        ("fp16", mx.float16, 0.02, 0.9999, 0.005),
    ):
        gu8_t = _pack_affine_random(rng, 16, 2 * i_t, h_t, bits=8, group_size=64, scale_dtype=dt_t)
        x8_t = mx.array(rng.standard_normal((m_t, h_t)).astype(np.float32) * 0.4).astype(dt_t)
        mx.eval(x8_t)
        o_cm0 = _snax.moe_staged_nax_gate_up_glu(
            x8_t, *gu8_t, ue_t, po_t, pi_t, nu_t,
            top_k=tk_t, inter=i_t, mode="affine", bits=8, group_size=64, column_max_rows=0,
        )
        o_cm16 = _snax.moe_staged_nax_gate_up_glu(
            x8_t, *gu8_t, ue_t, po_t, pi_t, nu_t,
            top_k=tk_t, inter=i_t, mode="affine", bits=8, group_size=64, column_max_rows=16,
        )
        mx.eval(o_cm0, o_cm16)
        _check_metrics(
            f"k192_aff8_g64_{tag}_cm0_vs_cm16",
            np.array(o_cm0.astype(mx.float32)),
            np.array(o_cm16.astype(mx.float32)),
            max_abs_tol=tol_abs,
            min_cos=tol_cos,
            max_rel_rmse=tol_rel,
        )

    # 3b. Native BF16 range check: |x| > 65504 and sub-half-normal 8b scales stay finite & accurate
    x_big_np = (rng.standard_normal((m_t, h_t)) * 0.2).astype(np.float32)
    x_big_np[0, 3] = 80000.0
    x_big = mx.array(x_big_np).astype(mx.bfloat16)
    gu8_tiny_dense = mx.array((rng.standard_normal((16, 2 * i_t, h_t)) * 1e-5).astype(np.float32)).astype(mx.bfloat16)
    gu8_tiny = mx.quantize(gu8_tiny_dense, group_size=64, bits=8, mode="affine")
    dn8_tiny_dense = mx.array((rng.standard_normal((16, h_t, i_t)) * 1e-5).astype(np.float32)).astype(mx.bfloat16)
    dn8_tiny = mx.quantize(dn8_tiny_dense, group_size=64, bits=8, mode="affine")
    h_big_np = (rng.standard_normal((m_t * tk_t, i_t)) * 0.2).astype(np.float32)
    h_big_np[0, 5] = 80000.0
    h_big = mx.array(h_big_np).astype(mx.bfloat16)
    scores_t = mx.full((m_t, tk_t), 1.0 / tk_t, dtype=mx.float32)
    mx.eval(x_big, *gu8_tiny, *dn8_tiny, h_big, scores_t)
    o_big_nax = _snax.moe_staged_nax_gate_up_glu(
        x_big, *gu8_tiny, ue_t, po_t, pi_t, nu_t,
        top_k=tk_t, inter=i_t, mode="affine", bits=8, group_size=64, column_max_rows=0,
    )
    o_big_col = _snax.moe_staged_nax_gate_up_glu(
        x_big, *gu8_tiny, ue_t, po_t, pi_t, nu_t,
        top_k=tk_t, inter=i_t, mode="affine", bits=8, group_size=64, column_max_rows=16,
    )
    d_big_nax = _snax.moe_staged_nax_down(
        h_big, *dn8_tiny, ue_t, po_t, pi_t, nu_t, scores_t,
        rows=m_t, top_k=tk_t, hidden=h_t, mode="affine", bits=8, group_size=64,
        out_dtype=mx.bfloat16, accumulate="grouped_buf", use_int8_nax=False, column_max_rows=0,
    )
    d_big_col = _snax.moe_staged_nax_down(
        h_big, *dn8_tiny, ue_t, po_t, pi_t, nu_t, scores_t,
        rows=m_t, top_k=tk_t, hidden=h_t, mode="affine", bits=8, group_size=64,
        out_dtype=mx.bfloat16, accumulate="grouped_buf", use_int8_nax=False, column_max_rows=16,
    )
    mx.eval(o_big_nax, o_big_col, d_big_nax, d_big_col)
    _check_metrics(
        "bf16_aff8_gu_outlier80k_tinysc",
        np.array(o_big_nax.astype(mx.float32)),
        np.array(o_big_col.astype(mx.float32)),
        max_abs_tol=0.1,
        min_cos=0.9995,
        max_rel_rmse=0.015,
    )
    _check_metrics(
        "bf16_aff8_dn_outlier80k_tinysc",
        np.array(d_big_nax.astype(mx.float32)),
        np.array(d_big_col.astype(mx.float32)),
        max_abs_tol=0.05,
        min_cos=0.9995,
        max_rel_rmse=0.015,
    )

    # 4. Fused wave-1 shared expert (moe_staged_nax_gate_up_glu_shared) parity
    sgu_8_64_bf = _pack_affine_2d_random(rng, 2 * i_dim, h_dim, bits=8, group_size=64, scale_dtype=mx.bfloat16)
    sgu_8_64_fp = _pack_affine_2d_random(rng, 2 * i_dim, h_dim, bits=8, group_size=64, scale_dtype=mx.float16)
    sgu_4_64_bf = _pack_affine_2d_random(rng, 2 * i_dim, h_dim, bits=4, group_size=64, scale_dtype=mx.bfloat16)
    sgu_4_64_fp = _pack_affine_2d_random(rng, 2 * i_dim, h_dim, bits=4, group_size=64, scale_dtype=mx.float16)
    sgu_8_32_lt = _pack_affine_2d_random(rng, 2 * 64, h_dim, bits=8, group_size=32, scale_dtype=mx.bfloat16)
    sgu_4_32_gt = _pack_affine_2d_random(rng, 2 * 192, h_dim, bits=4, group_size=32, scale_dtype=mx.float16)
    sgu_8_64_bf_f32 = np.array(mx.dequantize(*sgu_8_64_bf, group_size=64, bits=8).astype(mx.float32))
    sgu_8_64_fp_f32 = np.array(mx.dequantize(*sgu_8_64_fp, group_size=64, bits=8).astype(mx.float32))
    sgu_4_64_bf_f32 = np.array(mx.dequantize(*sgu_4_64_bf, group_size=64, bits=4).astype(mx.float32))
    sgu_4_64_fp_f32 = np.array(mx.dequantize(*sgu_4_64_fp, group_size=64, bits=4).astype(mx.float32))
    sgu_8_32_lt_f32 = np.array(mx.dequantize(*sgu_8_32_lt, group_size=32, bits=8).astype(mx.float32))
    sgu_4_32_gt_f32 = np.array(mx.dequantize(*sgu_4_32_gt, group_size=32, bits=4).astype(mx.float32))

    def _ref_csr_gu(
        x_f32: np.ndarray,
        gu_f32: np.ndarray,
        ue_a: np.ndarray,
        po_a: np.ndarray,
        pi_a: np.ndarray,
        nu_n: int,
        top_k_v: int,
        inter_v: int,
        *,
        out_h32: bool,
        signs_arr: Optional[mx.array],
    ) -> np.ndarray:
        out_ref = np.empty((x_f32.shape[0] * top_k_v, inter_v), dtype=np.float32)
        for g_i in range(nu_n):
            e_id = int(ue_a[g_i])
            for pos in range(int(po_a[g_i]), int(po_a[g_i + 1])):
                rr = int(pi_a[pos]) // top_k_v
                gv = x_f32[rr] @ gu_f32[e_id].T
                act = _silu_np(gv[:inter_v]) * gv[inter_v:]
                if out_h32:
                    act = np.array(_mgv._fwht32_pre_f32(mx.array(act[None, :]), signs_arr))[0]
                out_ref[pos] = act
        return out_ref

    def _ref_shared_glu(sx_f32: np.ndarray, sw_f32: np.ndarray, si_v: int) -> np.ndarray:
        sgv = sx_f32 @ sw_f32.T
        return _silu_np(sgv[:, :si_v]) * sgv[:, si_v:]

    for m in (2, 4, 5, 8, 12, 16):
        eids = _make_mixed_multiplicity_routing(m, tk, e_cnt, seed=700 + m)
        ue, po, pi, nu = _build_csr_from_expert_ids(eids)
        x_bf = mx.array(rng.standard_normal((m, h_dim)).astype(np.float32) * 0.4).astype(mx.bfloat16)
        x_fp = x_bf.astype(mx.float16)
        x_rot_fp = _snax.fwht32_prerotate_rows(x_bf, gu_signs, out_dtype=mx.float16)
        x_rot_bf = _snax.fwht32_prerotate_rows(x_bf, gu_signs, out_dtype=mx.bfloat16)
        mx.eval(ue, po, pi, nu, x_bf, x_fp, x_rot_fp, x_rot_bf)
        ue_np, po_np, pi_np = np.array(ue), np.array(po), np.array(pi)
        nu_int = int(np.array(nu)[0])
        xbf_f32 = np.array(x_bf.astype(mx.float32))
        xfp_f32 = np.array(x_fp.astype(mx.float32))
        xrf_f32 = np.array(x_rot_fp.astype(mx.float32))
        xrb_f32 = np.array(x_rot_bf.astype(mx.float32))

        # (a) lut4_lm + out_h32 + signs ([:1] view, mixed x_rot=fp16 / shared_x=bf16) + affine 8b/g64 shared
        hg_m, sh_m = _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot_fp, _mgv.one_expert_view(gu_lm4_w), _mgv.one_expert_view(gu_lm4_s), None,
            ue, po, pi, nu,
            x_bf, *sgu_8_64_bf,
            top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
            out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16,
        )
        hg_solo = _snax.moe_staged_nax_gate_up_glu(
            x_rot_fp, _mgv.one_expert_view(gu_lm4_w), _mgv.one_expert_view(gu_lm4_s), None,
            ue, po, pi, nu,
            top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
            out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16,
        )
        mx.eval(hg_m, sh_m, hg_solo)
        assert hg_m.shape == (m * tk, i_dim) and hg_m.dtype == mx.float16
        assert sh_m.shape == (m, i_dim) and sh_m.dtype == mx.bfloat16
        assert np.array_equal(np.array(mx.view(hg_m, mx.uint16)), np.array(mx.view(hg_solo, mx.uint16)))
        ref_hg_lm4_fp = _ref_csr_gu(
            xrf_f32, gu_lm4_f32, ue_np, po_np, pi_np, nu_int, tk, i_dim,
            out_h32=True, signs_arr=dn_signs,
        )
        _check_metrics(f"m{m}_gush_lm4_h32_hg_fp16", np.array(hg_m.astype(mx.float32)), ref_hg_lm4_fp, max_abs_tol=0.05, min_cos=0.9999, max_rel_rmse=0.015)
        _check_metrics(f"m{m}_gush_sa8_g64_sh_bf16", np.array(sh_m.astype(mx.float32)), _ref_shared_glu(xbf_f32, sgu_8_64_bf_f32, i_dim), max_abs_tol=0.05, min_cos=0.9999, max_rel_rmse=0.015)

        # (b) lut4_lm + out_h32 + signs (fp16) + affine 8b/g64 fp16 shared
        hg_fp, sh_fp = _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot_fp, gu_lm4_w, gu_lm4_s, None,
            ue, po, pi, nu,
            x_fp, *sgu_8_64_fp,
            top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=8, shared_group=64,
            out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16,
        )
        mx.eval(hg_fp, sh_fp)
        assert sh_fp.dtype == mx.float16
        _check_metrics(f"m{m}_gush_sa8_g64_sh_fp16", np.array(sh_fp.astype(mx.float32)), _ref_shared_glu(xfp_f32, sgu_8_64_fp_f32, i_dim), max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.008)

        # (c) lut4_lm + out_h32 (no signs, bf16) + affine 4b/g64 bf16 shared
        hg_b4, sh_b4 = _snax.moe_staged_nax_gate_up_glu_shared(
            x_rot_bf, gu_lm4_w, gu_lm4_s, None,
            ue, po, pi, nu,
            x_bf, *sgu_4_64_bf,
            top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
            shared_bits=4, shared_group=64,
            out_h32=True, out_dtype=mx.bfloat16,
        )
        mx.eval(hg_b4, sh_b4)
        assert hg_b4.dtype == mx.bfloat16 and sh_b4.dtype == mx.bfloat16
        ref_hg_lm4_bf = _ref_csr_gu(
            xrb_f32, gu_lm4_f32, ue_np, po_np, pi_np, nu_int, tk, i_dim,
            out_h32=True, signs_arr=None,
        )
        _check_metrics(f"m{m}_gush_lm4_h32_hg_bf16", np.array(hg_b4.astype(mx.float32)), ref_hg_lm4_bf, max_abs_tol=0.06, min_cos=0.9999, max_rel_rmse=0.015)
        _check_metrics(f"m{m}_gush_sa4_g64_sh_bf16", np.array(sh_b4.astype(mx.float32)), _ref_shared_glu(xbf_f32, sgu_4_64_bf_f32, i_dim), max_abs_tol=0.05, min_cos=0.9999, max_rel_rmse=0.015)

        # (d) affine 4b/g64 routed (fp16) + affine 4b/g64 fp16 shared (aliased x_rot is shared_x)
        hg_af, sh_af = _snax.moe_staged_nax_gate_up_glu_shared(
            x_fp, *gu_a4_64, ue, po, pi, nu,
            x_fp, *sgu_4_64_fp,
            top_k=tk, inter=i_dim, mode="affine", bits=4, group_size=64,
            shared_bits=4, shared_group=64, out_dtype=mx.float16,
        )
        mx.eval(hg_af, sh_af)
        ref_hg_af = _ref_csr_gu(
            xfp_f32, gu_a4_64_f32, ue_np, po_np, pi_np, nu_int, tk, i_dim,
            out_h32=False, signs_arr=None,
        )
        _check_metrics(f"m{m}_gush_aff4_g64_hg_fp16", np.array(hg_af.astype(mx.float32)), ref_hg_af, max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.008)
        _check_metrics(f"m{m}_gush_sa4_g64_sh_fp16", np.array(sh_af.astype(mx.float32)), _ref_shared_glu(xfp_f32, sgu_4_64_fp_f32, i_dim), max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.008)

        # (e) Unequal shared_inter (< inter and > inter) with g32 shared packing
        if m in (4, 8, 12, 16):
            hg_lt, sh_lt = _snax.moe_staged_nax_gate_up_glu_shared(
                x_bf, *gu_a4_32, ue, po, pi, nu,
                x_bf, *sgu_8_32_lt,
                top_k=tk, inter=i_dim, mode="affine", bits=4, group_size=32,
                shared_bits=8, shared_group=32, shared_inter=64, out_dtype=mx.bfloat16,
            )
            hg_gt, sh_gt = _snax.moe_staged_nax_gate_up_glu_shared(
                x_fp, *gu_a4_64, ue, po, pi, nu,
                x_fp, *sgu_4_32_gt,
                top_k=tk, inter=i_dim, mode="affine", bits=4, group_size=64,
                shared_bits=4, shared_group=32, shared_inter=192, out_dtype=mx.float16,
            )
            mx.eval(hg_lt, sh_lt, hg_gt, sh_gt)
            assert sh_lt.shape == (m, 64) and sh_gt.shape == (m, 192)
            ref_hg_a32 = _ref_csr_gu(
                xbf_f32, gu_a4_32_f32, ue_np, po_np, pi_np, nu_int, tk, i_dim,
                out_h32=False, signs_arr=None,
            )
            _check_metrics(f"m{m}_gush_lt64_hg_bf16", np.array(hg_lt.astype(mx.float32)), ref_hg_a32, max_abs_tol=0.05, min_cos=0.9999, max_rel_rmse=0.015)
            _check_metrics(f"m{m}_gush_lt64_sa8_g32_sh", np.array(sh_lt.astype(mx.float32)), _ref_shared_glu(xbf_f32, sgu_8_32_lt_f32, 64), max_abs_tol=0.05, min_cos=0.9999, max_rel_rmse=0.015)
            _check_metrics(f"m{m}_gush_gt192_hg_fp16", np.array(hg_gt.astype(mx.float32)), ref_hg_af, max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.008)
            _check_metrics(f"m{m}_gush_gt192_sa4_g32_sh", np.array(sh_gt.astype(mx.float32)), _ref_shared_glu(xfp_f32, sgu_4_32_gt_f32, 192), max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.008)

            # (e2) affine 8b/g64 routed + affine 8b/g64 shared (BF16 native, FP16, and mixed BF16/FP16)
            hg_8b, sh_8b = _snax.moe_staged_nax_gate_up_glu_shared(
                x_bf, *gu_a8_64_bf, ue, po, pi, nu,
                x_bf, *sgu_8_64_bf,
                top_k=tk, inter=i_dim, mode="affine", bits=8, group_size=64,
                shared_bits=8, shared_group=64, out_dtype=mx.bfloat16,
            )
            hg_8b_solo = _snax.moe_staged_nax_gate_up_glu(
                x_bf, *gu_a8_64_bf, ue, po, pi, nu,
                top_k=tk, inter=i_dim, mode="affine", bits=8, group_size=64,
                out_dtype=mx.bfloat16,
            )
            hg_8f, sh_8f = _snax.moe_staged_nax_gate_up_glu_shared(
                x_fp, *gu_a8_64_fp, ue, po, pi, nu,
                x_fp, *sgu_8_64_fp,
                top_k=tk, inter=i_dim, mode="affine", bits=8, group_size=64,
                shared_bits=8, shared_group=64, out_dtype=mx.float16,
            )
            hg_8mix, sh_8mix = _snax.moe_staged_nax_gate_up_glu_shared(
                x_bf, *gu_a8_64_bf, ue, po, pi, nu,
                x_fp, *sgu_8_64_fp,
                top_k=tk, inter=i_dim, mode="affine", bits=8, group_size=64,
                shared_bits=8, shared_group=64, out_dtype=mx.bfloat16,
            )
            mx.eval(hg_8b, sh_8b, hg_8b_solo, hg_8f, sh_8f, hg_8mix, sh_8mix)
            assert np.array_equal(np.array(mx.view(hg_8b, mx.uint16)), np.array(mx.view(hg_8b_solo, mx.uint16)))
            assert np.array_equal(np.array(mx.view(hg_8mix, mx.uint16)), np.array(mx.view(hg_8b_solo, mx.uint16)))
            ref_hg_8b = _ref_csr_gu(xbf_f32, gu_a8_64_bf_f32, ue_np, po_np, pi_np, nu_int, tk, i_dim, out_h32=False, signs_arr=None)
            ref_hg_8f = _ref_csr_gu(xfp_f32, gu_a8_64_fp_f32, ue_np, po_np, pi_np, nu_int, tk, i_dim, out_h32=False, signs_arr=None)
            _check_metrics(f"m{m}_gush_aff8_g64_hg_bf16", np.array(hg_8b.astype(mx.float32)), ref_hg_8b, max_abs_tol=0.04, min_cos=0.9995, max_rel_rmse=0.015)
            _check_metrics(f"m{m}_gush_aff8_g64_hg_fp16", np.array(hg_8f.astype(mx.float32)), ref_hg_8f, max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.005)
            _check_metrics(f"m{m}_gush_aff8_mix_sh_fp16", np.array(sh_8mix.astype(mx.float32)), _ref_shared_glu(xfp_f32, sgu_8_64_fp_f32, i_dim), max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.008)

    # (f) Non-128-multiple K=192 tail + num_unique==0 shared-only sanity
    sgu_k192 = _pack_affine_2d_random(rng, 2 * i_t, h_t, bits=8, group_size=64, scale_dtype=mx.float16)
    sgu_k192_f32 = np.array(mx.dequantize(*sgu_k192, group_size=64, bits=8).astype(mx.float32))
    hg_k192, sh_k192 = _snax.moe_staged_nax_gate_up_glu_shared(
        x_t, w_t, s_t, None, ue_t, po_t, pi_t, nu_t,
        x_t, *sgu_k192,
        top_k=tk_t, inter=i_t, mode="lut4_lm", bits=4, group_size=32,
        shared_bits=8, shared_group=64,
    )
    _, sh_nu0 = _snax.moe_staged_nax_gate_up_glu_shared(
        x_t, w_t, s_t, None, ue_t, po_t, pi_t, mx.array([0], dtype=mx.uint32),
        x_t, *sgu_k192,
        top_k=tk_t, inter=i_t, mode="lut4_lm", bits=4, group_size=32,
        shared_bits=8, shared_group=64,
    )
    mx.eval(hg_k192, sh_k192, sh_nu0)
    ref_sh_k192 = _ref_shared_glu(np.array(x_t.astype(mx.float32)), sgu_k192_f32, i_t)
    _check_metrics("k192_gush_hg_vs_cm16_col", np.array(hg_k192.astype(mx.float32)), np.array(out_cm16.astype(mx.float32)), max_abs_tol=0.05, min_cos=0.9999, max_rel_rmse=0.01)
    _check_metrics("k192_gush_sa8_g64_sh_fp16", np.array(sh_k192.astype(mx.float32)), ref_sh_k192, max_abs_tol=0.02, min_cos=0.9999, max_rel_rmse=0.008)
    assert np.array_equal(np.array(mx.view(sh_nu0, mx.uint16)), np.array(mx.view(sh_k192, mx.uint16)))
    print("ALL GPU PARITY CHECKS PASSED.")
    return 0


def _time_fn_ms(fn, *, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        samples.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(samples, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p10_ms": float(np.percentile(arr, 10)),
        "p90_ms": float(np.percentile(arr, 90)),
    }


def _run_gpu_bench(banks: int, warmup: int, iters: int, json_path: Optional[str]) -> int:
    mx.set_default_device(mx.gpu)
    e_cnt, h_dim, i_dim, tk = 256, 2048, 512, 8
    rng = np.random.default_rng(20261207)
    print(
        f"Allocating {banks} rotating Qwen4 expert banks (E={e_cnt}, H={h_dim}, I={i_dim}, K={tk})..."
    )
    gu_banks = [_pack_lm4_random(rng, e_cnt, 2 * i_dim, h_dim, scale_dtype=mx.bfloat16) for _ in range(banks)]
    dn4_banks = [_pack_lm4_random(rng, e_cnt, h_dim, i_dim, scale_dtype=mx.bfloat16) for _ in range(banks)]
    dn8_banks = [
        _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=8, group_size=64, scale_dtype=mx.bfloat16)
        for _ in range(max(1, banks // 2))
    ]
    gu_v1 = [(_mgv.one_expert_view(w), _mgv.one_expert_view(s)) for w, s in gu_banks]
    dn4_v1 = [(_mgv.one_expert_view(w), _mgv.one_expert_view(s)) for w, s in dn4_banks]
    dn8_v1 = [(_mgv.one_expert_view(w), _mgv.one_expert_view(s), _mgv.one_expert_view(b)) for w, s, b in dn8_banks]
    gu_signs = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(h_dim,)), dtype=mx.int8)
    dn_signs = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(i_dim,)), dtype=mx.int8)
    mx.eval(
        gu_signs,
        dn_signs,
        *[t for pair in gu_banks + dn4_banks + gu_v1 + dn4_v1 for t in pair],
        *[t for tri in dn8_banks + dn8_v1 for t in tri],
    )

    overlap_map = {4: 20, 8: 30, 12: 35, 16: 42}
    rows_out: list[dict[str, Any]] = []
    for m, tgt_u in overlap_map.items():
        eids = _make_overlap_routing(m, tk, e_cnt, tgt_u, seed=500 + m)
        ue, po, pi, nu = _build_csr_from_expert_ids(eids)
        groups = _mgv.ExpertGroups(ue, po, pi, nu)
        actual_u = int(np.array(nu)[0])
        sc_np = rng.uniform(0.05, 0.25, size=(m, tk)).astype(np.float32)
        sc_np /= sc_np.sum(axis=-1, keepdims=True)
        scores = mx.array(sc_np, dtype=mx.float32)
        x = mx.array(rng.standard_normal((m, h_dim)).astype(np.float32) * 0.4).astype(mx.bfloat16)
        mx.eval(ue, po, pi, nu, scores, x)

        idx_box = [0]

        def run_mgv_lm4():
            bi = idx_box[0] % banks
            idx_box[0] += 1
            gw, gs = gu_v1[bi]
            dw, ds = dn4_v1[bi]
            rh = _mgv.grouped_routed_glu(
                x, gw, gs, None, groups, top_k=tk, bits=4, group_size=32,
                routed_mode="lut4_lm", routed_h32=True, signs=gu_signs, use_one_expert_view=False,
            )
            return _mgv.grouped_routed_down(
                rh, dw, ds, None, groups, bits=4, group_size=32,
                routed_mode="lut4_lm", routed_h32=True, signs=dn_signs, use_one_expert_view=False,
            )

        def run_snax_lm4_gb():
            bi = idx_box[0] % banks
            idx_box[0] += 1
            gw, gs = gu_v1[bi]
            dw, ds = dn4_v1[bi]
            xr = _snax.fwht32_prerotate_rows(x, gu_signs, out_dtype=mx.float16)
            hg = _snax.moe_staged_nax_gate_up_glu(
                xr, gw, gs, None, ue, po, pi, nu, top_k=tk, inter=i_dim,
                mode="lut4_lm", bits=4, group_size=32,
                out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16,
            )
            return _snax.moe_staged_nax_down(
                hg, dw, ds, None, ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32,
                out_dtype=mx.bfloat16, accumulate="grouped_buf",
            )

        def run_snax_lm4_atomic():
            bi = idx_box[0] % banks
            idx_box[0] += 1
            gw, gs = gu_v1[bi]
            dw, ds = dn4_v1[bi]
            xr = _snax.fwht32_prerotate_rows(x, gu_signs, out_dtype=mx.float16)
            hg = _snax.moe_staged_nax_gate_up_glu(
                xr, gw, gs, None, ue, po, pi, nu, top_k=tk, inter=i_dim,
                mode="lut4_lm", bits=4, group_size=32,
                out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16,
            )
            return _snax.moe_staged_nax_down(
                hg, dw, ds, None, ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32,
                out_dtype=mx.float32, accumulate="atomic",
            )

        n8 = len(dn8_v1)
        hg_bench = mx.array(rng.standard_normal((m * tk, i_dim)).astype(np.float32) * 0.4).astype(mx.float16)
        mx.eval(hg_bench)

        def run_snax_dn8_half():
            bi = idx_box[0] % n8
            idx_box[0] += 1
            dw, ds, db = dn8_v1[bi]
            return _snax.moe_staged_nax_down(
                hg_bench, dw, ds, db, ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
                out_dtype=mx.float32, accumulate="atomic", use_int8_nax=False,
            )

        def run_snax_dn8_i8():
            bi = idx_box[0] % n8
            idx_box[0] += 1
            dw, ds, db = dn8_v1[bi]
            return _snax.moe_staged_nax_down(
                hg_bench, dw, ds, db, ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
                out_dtype=mx.float32, accumulate="atomic", use_int8_nax=True,
            )

        t_mgv = _time_fn_ms(run_mgv_lm4, warmup=warmup, iters=iters)
        t_gb = _time_fn_ms(run_snax_lm4_gb, warmup=warmup, iters=iters)
        t_at = _time_fn_ms(run_snax_lm4_atomic, warmup=warmup, iters=iters)
        t_d8h = _time_fn_ms(run_snax_dn8_half, warmup=warmup, iters=iters)
        t_d8i = _time_fn_ms(run_snax_dn8_i8, warmup=warmup, iters=iters)
        rec = {
            "M": m,
            "unique_experts": actual_u,
            "mgv_lm4_40L_ms": t_mgv["median_ms"] * 40.0,
            "snax_lm4_gb_40L_ms": t_gb["median_ms"] * 40.0,
            "snax_lm4_atomic_40L_ms": t_at["median_ms"] * 40.0,
            "speedup_gb_vs_mgv": t_mgv["median_ms"] / max(t_gb["median_ms"], 1e-9),
            "speedup_at_vs_mgv": t_mgv["median_ms"] / max(t_at["median_ms"], 1e-9),
            "dn8_half_8L_ms": t_d8h["median_ms"] * 8.0,
            "dn8_i8_8L_ms": t_d8i["median_ms"] * 8.0,
            "raw": {
                "mgv_lm4": t_mgv,
                "snax_lm4_gb": t_gb,
                "snax_lm4_atomic": t_at,
                "dn8_half": t_d8h,
                "dn8_i8": t_d8i,
            },
        }
        rows_out.append(rec)
        print(
            f"M={m:2d} (u={actual_u:2d}): mgv_40L={rec['mgv_lm4_40L_ms']:.2f} ms | "
            f"snax_gb_40L={rec['snax_lm4_gb_40L_ms']:.2f} ms ({rec['speedup_gb_vs_mgv']:.2f}x) | "
            f"snax_at_40L={rec['snax_lm4_atomic_40L_ms']:.2f} ms ({rec['speedup_at_vs_mgv']:.2f}x) | "
            f"dn8_8L half={rec['dn8_half_8L_ms']:.2f} vs i8={rec['dn8_i8_8L_ms']:.2f} ms"
        )
        mx.clear_cache()

    if json_path:
        out_p = Path(json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"banks": banks, "iters": iters, "rows": rows_out}, indent=2))
        print(f"Wrote {out_p}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="moe_staged_nax GPU parity and benchmark runner")
    parser.add_argument("--gpu-parity", action="store_true", help="Run live GPU parity checks")
    parser.add_argument("--gpu-bench", action="store_true", help="Run live GPU 40L rotating-bank bench")
    parser.add_argument("--banks", type=int, default=4, help="Rotating expert banks (default: 4)")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations (default: 8)")
    parser.add_argument("--iters", type=int, default=40, help="Timed iterations (default: 40)")
    parser.add_argument("--json", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)
    if not args.gpu_parity and not args.gpu_bench:
        parser.print_help()
        return 2
    if args.gpu_parity:
        rc = _run_gpu_parity()
        if rc != 0:
            return rc
    if args.gpu_bench:
        rc = _run_gpu_bench(args.banks, args.warmup, args.iters, args.json)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
