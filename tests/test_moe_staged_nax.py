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

    assert _snax.DEFAULT_MIN_ROWS == 5
    assert _snax.ENV_MOE_STAGED_NAX == "MTPLX_MOE_STAGED_NAX"
    assert _snax.ENV_MOE_STAGED_NAX_MIN_ROWS == "MTPLX_MOE_STAGED_NAX_MIN_ROWS"
    assert _snax.MOE_GU_BN == 32
    assert _snax.MOE_BN == 64
    assert _snax.INDIRECT_GRID_U32 == 6
    assert _snax.gate_up_col_tiles(512) == 16
    assert _snax.down_col_tiles(2048) == 32

    # Dead regressed moe_staged_nax_gate_up_glu_shared must stay removed.
    for removed in (
        "moe_staged_nax_gate_up_glu_shared",
        "standalone_gate_up_glu_shared_metal",
        "serves_shared",
        "_gate_up_glu_shared_kernel",
    ):
        assert not hasattr(_snax, removed), f"dead symbol {removed} reintroduced"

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
        "indirect_grid",
    ):
        assert name in sig_gu.parameters
    assert sig_gu.parameters["column_max_rows"].default == 2
    assert sig_gu.parameters["indirect_grid"].default is None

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
        "indirect_grid",
    ):
        assert name in sig_dn.parameters
    assert sig_dn.parameters["column_max_rows"].default == 2
    assert sig_dn.parameters["indirect_grid"].default is None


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

    # Row boundaries M=0..66 (MAX_ROWS=64, MAX_PAIRS=640)
    for m in (0, 1, 2, 4, 8, 16, 17, 24, 32, 48, 64, 65, 66):
        want = 2 <= m <= 64
        assert _snax.serves(m, **base) is want, f"rows={m}"

    # top_k and pairs boundaries (MAX_PAIRS=640)
    assert _snax.serves(16, **{**base, "top_k": 16}) is True
    assert _snax.serves(40, **{**base, "top_k": 16}) is True
    assert _snax.serves(41, **{**base, "top_k": 16}) is False
    assert _snax.serves(64, **{**base, "top_k": 10}) is True
    assert _snax.serves(64, **{**base, "top_k": 11}) is False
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


def test_indirect_grid_validation_and_unified_min_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(_snax.ENV_MOE_STAGED_NAX_MIN_ROWS, raising=False)
    assert _snax.min_rows() == _snax.DEFAULT_MIN_ROWS == 5
    monkeypatch.setenv(_snax.ENV_MOE_STAGED_NAX_MIN_ROWS, "4")
    assert _snax.min_rows() == 4
    monkeypatch.setenv(_snax.ENV_MOE_STAGED_NAX_MIN_ROWS, "9")
    assert _snax.min_rows() == 9
    monkeypatch.delenv(_snax.ENV_MOE_STAGED_NAX_MIN_ROWS, raising=False)

    # moe_grouped_verify must read unified _snax.min_rows() with zero hardcoded "or 9".
    fwd_src = inspect.getsource(_mgv.forward)
    inst_src = inspect.getsource(_mgv.install)
    assert "_snax.min_rows()" in fwd_src
    assert "_snax.min_rows()" in inst_src
    assert "or 9)" not in fwd_src
    assert "or 9)" not in inst_src

    # Hardware gate must use Apple10+ nax_detect, never MTLGPUFamilyMetal4.
    mod_src = _MODULE_PATH.read_text(encoding="utf-8")
    assert "MTLGPUFamilyMetal4" not in mod_src or "never ``MTLGPUFamilyMetal4``" in mod_src
    assert "nax_detect.nax_available()" in mod_src
    assert "MTLGPUFamilyMetal4" not in (_REPO_ROOT / "mtplx" / "kernels" / "moe_grouped_verify.py").read_text(
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        _snax.gate_up_col_tiles(48)
    with pytest.raises(ValueError):
        _snax.down_col_tiles(96)
    with pytest.raises(ValueError):
        _snax.standalone_gate_up_glu_metal(2048, 512, 8, rows=1)
    assert "r_off < cnt; r_off += 16u" in _snax.standalone_gate_up_glu_metal(2048, 512, 8, rows=64)
    with pytest.raises(ValueError):
        _snax.standalone_gate_up_glu_metal(2048, 512, 8, rows=65)
    # Retain fused-down cap (DOWN_FUSED_MAX_ROWS=16, DOWN_FUSED_MAX_PAIRS=256).
    assert _snax.DOWN_FUSED_MAX_ROWS == 16
    assert _snax.DOWN_FUSED_MAX_PAIRS == 256
    with pytest.raises(ValueError, match=r"rows must be in \[2, 16\]"):
        _snax.standalone_down_fused_metal(17, 2048, 512, 8)

    m, h, ni, tk = 8, 128, 64, 2
    x_rot = mx.zeros((m, h), dtype=mx.float16)
    gu_w = mx.zeros((1, 2 * ni, h // 8), dtype=mx.uint32)
    gu_s = mx.zeros((1, 2 * ni, h // 32), dtype=mx.float16)
    dn_w = mx.zeros((1, h, ni // 8), dtype=mx.uint32)
    dn_s = mx.zeros((1, h, ni // 32), dtype=mx.float16)
    hg = mx.zeros((m * tk, ni), dtype=mx.float16)
    scores = mx.zeros((m, tk), dtype=mx.float32)
    ue, po, pi, nu = _build_csr_from_expert_ids(np.zeros((m, tk), dtype=np.int32))

    # Bad indirect_grid shape / dtype rejected before GPU call
    for bad_ig in (
        mx.zeros((2,), dtype=mx.uint32),
        mx.zeros((2, 3), dtype=mx.uint32),
        mx.zeros((6,), dtype=mx.int32),
        mx.zeros((3,), dtype=mx.float32),
    ):
        with pytest.raises(ValueError):
            _snax.moe_staged_nax_gate_up_glu(
                x_rot, gu_w, gu_s, None, ue, po, pi, nu,
                top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
                indirect_grid=bad_ig,
            )
        with pytest.raises(ValueError):
            _snax.moe_staged_nax_down(
                hg, dn_w, dn_s, None, ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h, mode="lut4_lm", bits=4, group_size=32,
                out_dtype=mx.float16, indirect_grid=bad_ig,
            )

    # Valid (6,) and (3,) uint32 indirect grids fail closed on CPU (zero silent fallback)
    for good_ig in (mx.zeros((3,), dtype=mx.uint32), mx.zeros((6,), dtype=mx.uint32)):
        with pytest.raises(RuntimeError):
            _snax.moe_staged_nax_gate_up_glu(
                x_rot, gu_w, gu_s, None, ue, po, pi, nu,
                top_k=tk, inter=ni, mode="lut4_lm", bits=4, group_size=32,
                indirect_grid=good_ig,
            )
        with pytest.raises(RuntimeError):
            _snax.moe_staged_nax_down(
                hg, dn_w, dn_s, None, ue, po, pi, nu, scores,
                rows=m, top_k=tk, hidden=h, mode="lut4_lm", bits=4, group_size=32,
                out_dtype=mx.float16, indirect_grid=good_ig,
            )


def test_tg_memory_and_threadgroup_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _snax.FWHT_THREADS <= 256 < _snax.MAX_M1_THREADS
    assert _snax.MOE_THREADS <= 256 < _snax.MAX_M1_THREADS

    assert _snax.tg_memory_bytes("fwht32_prerotate") == 0
    assert _snax.tg_memory_bytes("gate_up_glu", metal4=True) == 8192
    assert _snax.tg_memory_bytes("gate_up_glu", metal4=False, out_h32=False) == 512
    assert _snax.tg_memory_bytes("gate_up_glu", metal4=False, out_h32=True) == 512
    with pytest.raises(ValueError):
        _snax.tg_memory_bytes("gate_up_glu_shared", metal4=True)
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="grouped_buf", use_int8_nax=False) == 8192
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="atomic", use_int8_nax=False) == 8192
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="grouped_buf", use_int8_nax=True) == 6976
    assert _snax.tg_memory_bytes("down", metal4=True, accumulate="atomic", use_int8_nax=True) == 7040
    assert _snax.tg_memory_bytes("down", metal4=False) == 0
    assert _snax.tg_memory_bytes("down_fused", metal4=True, rows=8) == 10240
    assert _snax.tg_memory_bytes("down_fused", metal4=True, rows=5) == 9472
    assert _snax.tg_memory_bytes("down_fused", metal4=True, rows=16) == 12288
    assert _snax.tg_memory_bytes("down_fused", metal4=False, rows=8) == 2048
    for r in (2, 5, 8, 12, 16):
        assert _snax.tg_memory_bytes("down_fused", metal4=True, rows=r) <= _snax.MAX_TG_BYTES
        assert _snax.tg_memory_bytes("down_fused", metal4=False, rows=r) <= _snax.MAX_TG_BYTES
    with pytest.raises(ValueError, match="down_fused rows"):
        _snax.tg_memory_bytes("down_fused", metal4=True, rows=17)

    for m4 in (False, True):
        for oh in (False, True):
            assert _snax.tg_memory_bytes("gate_up_glu", metal4=m4, out_h32=oh) <= _snax.MAX_TG_BYTES
        for acc in ("grouped_buf", "atomic"):
            for i8 in (False, True):
                assert (
                    _snax.tg_memory_bytes("down", metal4=m4, accumulate=acc, use_int8_nax=i8)
                    <= _snax.MAX_TG_BYTES
                )

    # Non-NAX (Apple7/M1) fallback must keep every TG strictly <= 704 threads.
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert _snax.available() is False
    assert _mgv._route_tail_max_tg_threads() <= _snax.MAX_M1_THREADS
    for m in (1, 4, 5, 8, 12, 16):
        _, rt_thr = _mgv._route_tail_grouped_kernel(
            m, 256, 8, True, True, mx.float16,
            col_tiles_gu=16, col_tiles_dn=32,
            shared_down_cfg=(2048, 512, 8, 64) if m >= 2 else None,
        )
        assert rt_thr <= _snax.MAX_M1_THREADS, f"route_tail M={m} threads={rt_thr} > 704"
        _, red_thr, _ = _mgv._reduce_precomputed_shared_residual_kernel(
            m, 2048, 8, True, 4, True, mx.float16
        )
        assert red_thr <= _snax.MAX_M1_THREADS, f"reduce M={m} threads={red_thr} > 704"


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
        # 2b. Zero-gather indirect & non-multiple-of-8 dynamic_extent gate_up_glu
        ("gu_ind_m5_lm4_fp16_h32sg", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, rows=5, mode="lut4_lm", bits=4, group_size=32,
            x_dtype=mx.float16, scale_dtype=mx.float16, out_dtype=mx.float16,
            out_h32=True, has_out_h32_signs=True, stream_hint=True, use_indirect=True,
        )),
        ("gu_ind_m8_lm4_bf16_h32sg", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, rows=8, mode="lut4_lm", bits=4, group_size=32,
            x_dtype=mx.bfloat16, scale_dtype=mx.bfloat16, out_dtype=mx.float16,
            out_h32=True, has_out_h32_signs=True, stream_hint=True, use_indirect=True,
        )),
        ("gu_ind_m12_aff4_g64_fp16", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, rows=12, mode="affine", bits=4, group_size=64,
            x_dtype=mx.float16, out_h32=False, stream_hint=True, use_indirect=True,
        )),
        ("gu_ind_m16_aff8_g64_bf16", _snax.standalone_gate_up_glu_metal(
            2048, 512, 8, rows=16, mode="affine", bits=8, group_size=64,
            x_dtype=mx.bfloat16, out_h32=False, stream_hint=True, use_indirect=True,
        )),
        ("gu_ind_m12_k192_lm4_bf16", _snax.standalone_gate_up_glu_metal(
            192, 64, 4, rows=12, mode="lut4_lm", bits=4, group_size=32,
            x_dtype=mx.bfloat16, out_h32=True, has_out_h32_signs=True, stream_hint=True, use_indirect=True,
        )),
        # 3. down
        ("dn_ind_lm4_gb_fp16", _snax.standalone_down_metal(
            2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            h_dtype=mx.float16, scale_dtype=mx.float16, out_dtype=mx.float16,
            accumulate="grouped_buf", stream_hint=True, use_indirect=True,
        )),
        ("dn_ind_aff8_g64_gb_bf16", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.bfloat16, scale_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
            accumulate="grouped_buf", stream_hint=True, use_indirect=True,
        )),
        ("dn_ind_aff8_g64_i8_at_bf16", _snax.standalone_down_metal(
            2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.bfloat16, out_dtype=mx.float32,
            accumulate="atomic", use_int8_nax=True, stream_hint=True, use_indirect=True,
        )),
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
        ("dnf_m8_lm4_bf16_shy_res4", _snax.standalone_down_fused_metal(
            8, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            h_dtype=mx.float16, scale_dtype=mx.float16, score_dtype=mx.bfloat16,
            out_dtype=mx.bfloat16, shared_y_dtype=mx.bfloat16, has_residual=True, hc_count=4,
            stream_hint=True,
        )),
        ("dnf_m5_lm4_fp16_nosh_blk", _snax.standalone_down_fused_metal(
            5, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
            h_dtype=mx.float16, scale_dtype=mx.float16, score_dtype=mx.float16,
            out_dtype=mx.float16, shared_y_dtype=None, has_residual=False,
            stream_hint=True,
        )),
        ("dnf_m8_aff4_g64_fp16_shy_res4", _snax.standalone_down_fused_metal(
            8, 2560, 640, 10, mode="affine", bits=4, group_size=64,
            h_dtype=mx.float16, scale_dtype=mx.float16, score_dtype=mx.float16,
            out_dtype=mx.float16, shared_y_dtype=mx.float16, has_residual=True, hc_count=4,
            stream_hint=True,
        )),
        ("dnf_m8_aff8_g64_bf16_shy_res4", _snax.standalone_down_fused_metal(
            8, 2048, 512, 8, mode="affine", bits=8, group_size=64,
            h_dtype=mx.bfloat16, scale_dtype=mx.bfloat16, score_dtype=mx.bfloat16,
            out_dtype=mx.bfloat16, shared_y_dtype=mx.bfloat16, has_residual=True, hc_count=4,
            stream_hint=True,
        )),
        ("dnf_m5_lm4_k192_tail", _snax.standalone_down_fused_metal(
            5, 128, 192, 4, mode="lut4_lm", bits=4, group_size=32,
            h_dtype=mx.float16, scale_dtype=mx.float16, score_dtype=mx.float16,
            out_dtype=mx.float16, shared_y_dtype=None, has_residual=False,
            stream_hint=False,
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
                2048, 512, 8, rows=8, mode="affine", bits=8, group_size=64, x_dtype=mx.bfloat16
            ),
            "tensor<device bfloat,",
            "mtplx_unpack_aff8_32_bfloat(",
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32",
        ),
        (
            "gu_aff8_g32_bf16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, rows=12, mode="affine", bits=8, group_size=32, x_dtype=mx.bfloat16
            ),
            "tensor<device bfloat,",
            "mtplx_unpack_aff8_32_bfloat(",
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32",
        ),
        (
            "gu_aff8_g64_fp16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, rows=8, mode="affine", bits=8, group_size=64, x_dtype=mx.float16
            ),
            "tensor<device half,",
            "mtplx_unpack_aff8_32_half(",
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_tg_f16_f32",
        ),
        (
            "gu_lm4_g32_bf16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, rows=8, mode="lut4_lm", bits=4, group_size=32, x_dtype=mx.bfloat16
            ),
            "tensor<device bfloat,",
            "mtplx_unpack_lm4_32_half(",
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_f16_f32",
        ),
        (
            "dn_aff8_g64_bf16",
            _snax.standalone_down_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=64,
                h_dtype=mx.bfloat16, out_dtype=mx.bfloat16, use_int8_nax=False,
            ),
            "tensor<device bfloat,",
            "mtplx_unpack_aff8_32_bfloat(",
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32",
        ),
        (
            "dn_aff8_g64_fp16",
            _snax.standalone_down_metal(
                2048, 512, 8, mode="affine", bits=8, group_size=64,
                h_dtype=mx.float16, out_dtype=mx.float16, use_int8_nax=False,
            ),
            "tensor<device half,",
            "mtplx_unpack_aff8_32_half(",
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_tg_f16_f32",
        ),
    ],
    ids=[
        "gu_aff8_g64_bf16",
        "gu_aff8_g32_bf16",
        "gu_aff8_g64_fp16",
        "gu_lm4_g32_bf16",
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


def test_offline_metal40_nontemporal_nax_weight_loads() -> None:
    """Prove __builtin_nontemporal_load emits AIR !nontemporal on NAX weight loads too."""

    cases = [
        (
            "gu_lm4",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, rows=8, mode="lut4_lm", bits=4, group_size=32,
                x_dtype=mx.float16, stream_hint=True,
            ),
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, rows=8, mode="lut4_lm", bits=4, group_size=32,
                x_dtype=mx.float16, stream_hint=False,
            ),
        ),
        (
            "dn_lm4",
            _snax.standalone_down_metal(
                2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, out_dtype=mx.float32, stream_hint=True,
            ),
            _snax.standalone_down_metal(
                2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, out_dtype=mx.float32, stream_hint=False,
            ),
        ),
        (
            "dnf_lm4",
            _snax.standalone_down_fused_metal(
                8, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, score_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
                stream_hint=True,
            ),
            _snax.standalone_down_fused_metal(
                8, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, score_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
                stream_hint=False,
            ),
        ),
        (
            "dnf_aff8_bf16",
            _snax.standalone_down_fused_metal(
                8, 2048, 512, 8, mode="affine", bits=8, group_size=64,
                h_dtype=mx.bfloat16, score_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
                stream_hint=True,
            ),
            _snax.standalone_down_fused_metal(
                8, 2048, 512, 8, mode="affine", bits=8, group_size=64,
                h_dtype=mx.bfloat16, score_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
                stream_hint=False,
            ),
        ),
    ]
    for label, src_nt, src_ca in cases:
        rc_nt, ir_nt, err_nt = _compile_metal_offline_ir(src_nt, "metal4.0")
        assert rc_nt == 0, f"{label} nt compile failed: {err_nt}"
        rc_ca, ir_ca, err_ca = _compile_metal_offline_ir(src_ca, "metal4.0")
        assert rc_ca == 0, f"{label} ca compile failed: {err_ca}"
        # Both col_1r/2r (2) and NAX init+next (>=2) emit !nontemporal metadata.
        nt_hits = ir_nt.count("!nontemporal")
        assert nt_hits >= 4, f"{label}: expected >= 4 !nontemporal loads (col + NAX), got {nt_hits}"
        assert ir_ca.count("!nontemporal") == 0, f"{label}: stream_hint=False leaked !nontemporal"
        if label == "dnf_aff8_bf16":
            assert "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32" in ir_nt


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
        if case_name.startswith("gu_ind_") or case_name.startswith("dn_ind_"):
            assert "indirect_grid[1]" in src, f"{case_name} must read indirect_grid[1]"
        if case_name.startswith("gu_"):
            assert "static_assert(sizeof(TgGateUpNax) == 8192u" in src
            assert "kLm4Lut16" in src if "lm4" in case_name else True
            assert "simd_shuffle(kLm4" not in src
        if case_name.startswith("dn_") and "_i8" not in case_name:
            assert "static_assert(sizeof(TgDownNax) == 8192u" in src
        if case_name.startswith("dn_") and "_gb" in case_name:
            assert "route_scores" not in src, (
                f"grouped_buf kernel {case_name} must omit route_scores parameter"
            )
        if case_name.startswith(("gu_", "dn_")):
            assert "uint64_t(unique_experts[group_idx])" in src
            assert "static_assert(sizeof(" in src or "MTPLX_HAS_METAL4_MPP" in src
        if case_name.startswith("dnf_"):
            assert "static_assert(sizeof(TgDownFusedNax) ==" in src
            assert "uint64_t(unique_experts[g])" in src


def _softmax_kl_f64(ref: np.ndarray, cand: np.ndarray) -> float:
    """Mean row-wise KL(softmax(ref) || softmax(cand)) in float64 nats."""

    r = ref.astype(np.float64)
    c = cand.astype(np.float64)
    r = r - r.max(axis=-1, keepdims=True)
    c = c - c.max(axis=-1, keepdims=True)
    lr = r - np.log(np.exp(r).sum(axis=-1, keepdims=True))
    lc = c - np.log(np.exp(c).sum(axis=-1, keepdims=True))
    p = np.exp(lr)
    return float(np.mean(np.sum(p * (lr - lc), axis=-1)))


def _make_tiny_moe_block(
    rng: np.random.Generator,
    *,
    hidden: int,
    inter: int,
    shared_inter: int,
    num_experts: int,
    top_k: int,
    routed_mode: str,
    routed_bits: int,
    routed_group: int,
    down_mode: str,
    down_bits: int,
    down_group: int,
    dtype: mx.Dtype,
    has_shared: bool = True,
    with_h32: bool = True,
):
    from types import SimpleNamespace
    import mlx.nn as nn

    def _qlinear_2d(out_d: int, in_d: int, bits: int, gs: int, scale: float = 0.06):
        ql = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=gs, bits=bits)
        wf = mx.array((rng.standard_normal((out_d, in_d)) * scale).astype(np.float32)).astype(dtype)
        w, s, b = mx.quantize(wf, group_size=gs, bits=bits)
        ql.weight, ql.scales, ql.biases = w, s, b
        return ql

    gate = _qlinear_2d(num_experts, hidden, 8, 64, scale=0.25)
    if routed_mode == "lut4_lm":
        gu_w, gu_s = _pack_lm4_random(rng, num_experts, 2 * inter, hidden, scale_dtype=dtype)
        gu_b = None
        gu_signs = (
            mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(hidden,)), dtype=mx.int8)
            if with_h32
            else None
        )
    else:
        gu_w, gu_s, gu_b = _pack_affine_random(
            rng, num_experts, 2 * inter, hidden, bits=routed_bits, group_size=routed_group, scale_dtype=dtype
        )
        gu_signs = None

    if down_mode == "lut4_lm":
        dn_w, dn_s = _pack_lm4_random(rng, num_experts, hidden, inter, scale_dtype=dtype)
        dn_b = None
        dn_signs = (
            mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(inter,)), dtype=mx.int8)
            if with_h32
            else None
        )
    else:
        dn_w, dn_s, dn_b = _pack_affine_random(
            rng, num_experts, hidden, inter, bits=down_bits, group_size=down_group, scale_dtype=dtype
        )
        dn_signs = None

    class _CallableSwitch(SimpleNamespace):
        def __call__(self, xin, inds):
            b_sz, seq, _ = xin.shape
            flat = xin.reshape(b_sz * seq, hidden)
            gu_all = mx.gather_qmm(
                flat[:, None, None, :], gu_w, gu_s, gu_b,
                rhs_indices=inds.reshape(b_sz * seq, top_k),
                transpose=True, group_size=routed_group, bits=routed_bits,
            ).reshape(b_sz, seq, top_k, 2 * inter)
            gp = gu_all[..., :inter]
            up = gu_all[..., inter:]
            act = nn.silu(gp) * up
            return mx.gather_qmm(
                act[..., None, :], dn_w, dn_s, dn_b,
                rhs_indices=inds,
                transpose=True, group_size=down_group, bits=down_bits,
            ).reshape(b_sz, seq, top_k, hidden)

    down_proj = SimpleNamespace(
        weight=None if down_mode == "lut4_lm" else dn_w,
        lut4_weight=dn_w if down_mode == "lut4_lm" else None,
        scales=dn_s,
        biases=dn_b,
        bits=down_bits,
        group_size=down_group,
        mode=down_mode,
        hadamard_block=32 if (down_mode == "lut4_lm" and with_h32) else 0,
        hadamard_in_signs=dn_signs,
    )
    switch_mlp = _CallableSwitch(
        gu_weight=None if routed_mode == "lut4_lm" else gu_w,
        gu_lut4_weight=gu_w if routed_mode == "lut4_lm" else None,
        gu_scales=gu_s,
        gu_biases=gu_b,
        gate_proj=SimpleNamespace(weight=gu_w[:, :inter, :], scales=gu_s[:, :inter, :], biases=None if gu_b is None else gu_b[:, :inter, :]),
        up_proj=SimpleNamespace(weight=gu_w[:, inter:, :], scales=gu_s[:, inter:, :], biases=None if gu_b is None else gu_b[:, inter:, :]),
        down_proj=down_proj,
        bits=routed_bits,
        group_size=routed_group,
        mode=routed_mode,
        hadamard_block=32 if (routed_mode == "lut4_lm" and with_h32) else 0,
        gu_hadamard_in_signs=gu_signs,
    )

    if has_shared:
        sgate = _qlinear_2d(1, hidden, 8, 64, scale=0.2)
        sgu_f = mx.array((rng.standard_normal((2 * shared_inter, hidden)) * 0.06).astype(np.float32)).astype(dtype)
        sgu_w, sgu_s, sgu_b = mx.quantize(sgu_f, group_size=64, bits=8)
        sdn = _qlinear_2d(hidden, shared_inter, 8, 64, scale=0.06)
        class _CallableShared(SimpleNamespace):
            def __call__(self, xin):
                gu_s_out = mx.quantized_matmul(
                    xin, sgu_w, sgu_s, sgu_b, transpose=True, group_size=64, bits=8
                )
                return sdn(nn.silu(gu_s_out[..., :shared_inter]) * gu_s_out[..., shared_inter:])

        shared_expert = _CallableShared(
            gu_weight=sgu_w,
            gu_scales=sgu_s,
            gu_biases=sgu_b,
            gate_proj=SimpleNamespace(bits=8, group_size=64, weight=sgu_w[:shared_inter], scales=sgu_s[:shared_inter], biases=sgu_b[:shared_inter]),
            up_proj=SimpleNamespace(bits=8, group_size=64, weight=sgu_w[shared_inter:], scales=sgu_s[shared_inter:], biases=sgu_b[shared_inter:]),
            down_proj=sdn,
            bits=8,
            group_size=64,
            mode="affine",
        )
    else:
        sgate = None
        shared_expert = None

    block = SimpleNamespace(
        gate=gate,
        switch_mlp=switch_mlp,
        shared_expert=shared_expert,
        shared_expert_gate=sgate,
        top_k=top_k,
        num_experts=num_experts,
        norm_topk_prob=True,
    )
    return block


@pytest.mark.gpu
def test_gpu_synthetic_kernels_parity_and_boundaries() -> None:
    """Tiny synthetic Metal unit test: M=4,5,8,12,16, FP16/BF16, lut4_lm + affine 4b/8b, empty & NaN OOB."""

    assert mx.metal.is_available(), "Metal GPU required for synthetic GPU parity gate"
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        if _snax.available():
            from mtplx.engine.runtime import engine as _get_engine

            _get_engine()
        rng = np.random.default_rng(20261208)
        e_cnt, h_dim, i_dim, tk = 16, 128, 64, 4
        proj = rng.standard_normal((h_dim, 64)).astype(np.float32) * (1.0 / math.sqrt(h_dim))

        for dt in (mx.float16, mx.bfloat16):
            gu_lm4_w, gu_lm4_s = _pack_lm4_random(rng, e_cnt, 2 * i_dim, h_dim, scale_dtype=dt)
            dn_lm4_w, dn_lm4_s = _pack_lm4_random(rng, e_cnt, h_dim, i_dim, scale_dtype=dt)
            gu_a4 = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=4, group_size=32, scale_dtype=dt)
            dn_a4 = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=4, group_size=64, scale_dtype=dt)
            gu_a8 = _pack_affine_random(rng, e_cnt, 2 * i_dim, h_dim, bits=8, group_size=64, scale_dtype=dt)
            dn_a8 = _pack_affine_random(rng, e_cnt, h_dim, i_dim, bits=8, group_size=64, scale_dtype=dt)
            gu_signs = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(h_dim,)), dtype=mx.int8)
            dn_signs = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(i_dim,)), dtype=mx.int8)
            gu_lm4_f32 = np.array(_mgv._dequant_lm4_subset_f32(gu_lm4_w, gu_lm4_s, 32))
            dn_lm4_f32 = np.array(_mgv._dequant_lm4_subset_f32(dn_lm4_w, dn_lm4_s, 32))
            gu_a4_f32 = np.array(mx.dequantize(*gu_a4, group_size=32, bits=4).astype(mx.float32))
            dn_a4_f32 = np.array(mx.dequantize(*dn_a4, group_size=64, bits=4).astype(mx.float32))
            gu_a8_f32 = _dequant_affine8_f32_np(*gu_a8, group_size=64)
            dn_a8_f32 = _dequant_affine8_f32_np(*dn_a8, group_size=64)

            for m in (4, 5, 8, 12, 16):
                eids = _make_mixed_multiplicity_routing(m, tk, e_cnt, seed=900 + m)
                ue, po, pi, nu = _build_csr_from_expert_ids(eids)
                u_int = int(np.array(nu)[0])
                ig = mx.array(
                    [_snax.gate_up_col_tiles(i_dim), u_int, 1, _snax.down_col_tiles(h_dim), u_int, 1],
                    dtype=mx.uint32,
                )
                sc_np = rng.uniform(0.05, 0.35, size=(m, tk)).astype(np.float32)
                sc_np /= sc_np.sum(axis=-1, keepdims=True)
                scores = mx.array(sc_np, dtype=dt)
                # Append NaN sentinel rows right after row m-1 to verify dynamic_extent clamping!
                x_pad = mx.concatenate(
                    [
                        mx.array((rng.standard_normal((m, h_dim)) * 0.4).astype(np.float32)).astype(dt),
                        mx.full((4, h_dim), float("nan"), dtype=dt),
                    ],
                    axis=0,
                )
                mx.eval(ue, po, pi, nu, ig, scores, x_pad)
                x = x_pad[:m]

                # 1. lut4_lm + Hadamard signs + [:1] views + indirect_grid (6,)
                xr = _snax.fwht32_prerotate_rows(x, gu_signs, out_dtype=mx.float16)
                hg = _snax.moe_staged_nax_gate_up_glu(
                    xr, _mgv.one_expert_view(gu_lm4_w), _mgv.one_expert_view(gu_lm4_s), None,
                    ue, po, pi, nu, top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
                    out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16, indirect_grid=ig,
                )
                hg_dir = _snax.moe_staged_nax_gate_up_glu(
                    xr, gu_lm4_w, gu_lm4_s, None,
                    ue, po, pi, nu, top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
                    out_h32=True, out_h32_signs=dn_signs, out_dtype=mx.float16,
                )
                yd = _snax.moe_staged_nax_down(
                    hg, _mgv.one_expert_view(dn_lm4_w), _mgv.one_expert_view(dn_lm4_s), None,
                    ue, po, pi, nu, scores, rows=m, top_k=tk, hidden=h_dim,
                    mode="lut4_lm", bits=4, group_size=32, out_dtype=dt,
                    accumulate="grouped_buf", indirect_grid=ig,
                )
                yd_at = _snax.moe_staged_nax_down(
                    hg, dn_lm4_w, dn_lm4_s, None,
                    ue, po, pi, nu, scores, rows=m, top_k=tk, hidden=h_dim,
                    mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.float32,
                    accumulate="atomic", indirect_grid=ig[3:6],
                )
                mx.eval(hg, hg_dir, yd, yd_at)
                assert np.array_equal(np.array(mx.view(hg, mx.uint16)), np.array(mx.view(hg_dir, mx.uint16)))

                xr_f32 = np.array(_mgv._fwht32_pre_f32(x, gu_signs))
                ref = np.zeros((m, h_dim), dtype=np.float32)
                for r_i in range(m):
                    for k_i in range(tk):
                        e_i = int(eids[r_i, k_i])
                        gv = xr_f32[r_i] @ gu_lm4_f32[e_i].T
                        act = _silu_np(gv[:i_dim]) * gv[i_dim:]
                        ar = np.array(_mgv._fwht32_pre_f32(mx.array(act[None, :]), dn_signs))[0]
                        ref[r_i] += float(np.array(scores[r_i, k_i].astype(mx.float32))) * (ar @ dn_lm4_f32[e_i].T)
                got_gb = np.sum(
                    np.array(yd.astype(mx.float32)) * np.array(scores.astype(mx.float32))[:, :, None],
                    axis=1,
                )
                got_at = np.array(yd_at)
                assert np.all(np.isfinite(got_gb)) and np.all(np.isfinite(got_at))
                ref_log = ref @ proj
                got_log = got_gb @ proj
                kl_gb = _softmax_kl_f64(ref_log, got_log)
                assert kl_gb <= 0.002, f"lm4 {dt} M={m} KL={kl_gb:.6g} > 0.002"
                assert np.array_equal(np.argmax(ref_log, axis=-1), np.argmax(got_log, axis=-1)), (
                    f"lm4 {dt} M={m} T=0 argmax mismatch"
                )
                min_cos = 0.9999 if dt == mx.float16 else 0.999
                max_rel = 0.01 if dt == mx.float16 else 0.025
                _check_metrics(f"lm4_{_snax._dtype_tag(dt)}_m{m}_gb", got_gb, ref, max_abs_tol=0.08, min_cos=min_cos, max_rel_rmse=max_rel)
                _check_metrics(f"lm4_{_snax._dtype_tag(dt)}_m{m}_at", got_at, ref, max_abs_tol=0.08, min_cos=min_cos, max_rel_rmse=max_rel)

                # 2. affine 4b/g32 -> 4b/g64 (tests native mixed dv_b16_tg_f16 on BF16 + NaN-sentinel x!)
                hg4 = _snax.moe_staged_nax_gate_up_glu(
                    x, *gu_a4, ue, po, pi, nu, top_k=tk, inter=i_dim,
                    mode="affine", bits=4, group_size=32, out_dtype=dt, indirect_grid=ig,
                )
                yd4 = _snax.moe_staged_nax_down(
                    hg4, *dn_a4, ue, po, pi, nu, scores, rows=m, top_k=tk, hidden=h_dim,
                    mode="affine", bits=4, group_size=64, out_dtype=mx.float32,
                    accumulate="atomic", indirect_grid=ig,
                )
                # 3. affine 8b/g64 -> 8b/g64 (tests native dv_b16_tg_b16 on BF16 + NaN-sentinel x!)
                hg8 = _snax.moe_staged_nax_gate_up_glu(
                    x, *gu_a8, ue, po, pi, nu, top_k=tk, inter=i_dim,
                    mode="affine", bits=8, group_size=64, out_dtype=dt, indirect_grid=ig,
                )
                yd8 = _snax.moe_staged_nax_down(
                    hg8, *dn_a8, ue, po, pi, nu, scores, rows=m, top_k=tk, hidden=h_dim,
                    mode="affine", bits=8, group_size=64, out_dtype=mx.float32,
                    accumulate="atomic", indirect_grid=ig,
                )
                mx.eval(yd4, yd8)
                x_f32 = np.array(x.astype(mx.float32))
                ref4 = np.zeros((m, h_dim), dtype=np.float32)
                ref8 = np.zeros((m, h_dim), dtype=np.float32)
                sc_f32 = np.array(scores.astype(mx.float32))
                for r_i in range(m):
                    for k_i in range(tk):
                        e_i = int(eids[r_i, k_i])
                        g4 = x_f32[r_i] @ gu_a4_f32[e_i].T
                        ref4[r_i] += sc_f32[r_i, k_i] * ((_silu_np(g4[:i_dim]) * g4[i_dim:]) @ dn_a4_f32[e_i].T)
                        g8 = x_f32[r_i] @ gu_a8_f32[e_i].T
                        ref8[r_i] += sc_f32[r_i, k_i] * ((_silu_np(g8[:i_dim]) * g8[i_dim:]) @ dn_a8_f32[e_i].T)
                r4_log, g4_log = ref4 @ proj, np.array(yd4) @ proj
                r8_log, g8_log = ref8 @ proj, np.array(yd8) @ proj
                assert _softmax_kl_f64(r4_log, g4_log) <= 0.002
                assert _softmax_kl_f64(r8_log, g8_log) <= 0.002
                assert np.array_equal(np.argmax(r4_log, axis=-1), np.argmax(g4_log, axis=-1))
                assert np.array_equal(np.argmax(r8_log, axis=-1), np.argmax(g8_log, axis=-1))
                _check_metrics(f"aff4_{_snax._dtype_tag(dt)}_m{m}", np.array(yd4), ref4, max_abs_tol=0.06, min_cos=min_cos, max_rel_rmse=max_rel)
                _check_metrics(f"aff8_{_snax._dtype_tag(dt)}_m{m}", np.array(yd8), ref8, max_abs_tol=0.06, min_cos=min_cos, max_rel_rmse=max_rel)

        # Empty experts (num_unique == 0) + zero-count CSR slot + non-128-multiple K=192 boundary
        m_b, h_b, i_b, tk_b = 5, 192, 64, 4
        p_b = m_b * tk_b
        wb, sb = _pack_lm4_random(rng, 4, 2 * i_b, h_b, scale_dtype=mx.float16)
        dw_b, ds_b = _pack_lm4_random(rng, 4, h_b, i_b, scale_dtype=mx.float16)
        xb = mx.array((rng.standard_normal((m_b, h_b)) * 0.3).astype(np.float16))
        sc_b = mx.full((m_b, tk_b), 0.25, dtype=mx.float16)
        ue0 = mx.zeros((p_b,), dtype=mx.uint32)
        po0 = mx.zeros((p_b + 1,), dtype=mx.uint32)
        pi0 = mx.arange(p_b, dtype=mx.uint32)
        nu0 = mx.array([0], dtype=mx.uint32)
        ig0 = mx.array([i_b // 32, 0, 1, h_b // 64, 0, 1], dtype=mx.uint32)
        h_empty = _snax.moe_staged_nax_gate_up_glu(
            xb, wb, sb, None, ue0, po0, pi0, nu0,
            top_k=tk_b, inter=i_b, mode="lut4_lm", bits=4, group_size=32, indirect_grid=ig0,
        )
        d_empty = _snax.moe_staged_nax_down(
            mx.zeros((p_b, i_b), dtype=mx.float16), dw_b, ds_b, None, ue0, po0, pi0, nu0, sc_b,
            rows=m_b, top_k=tk_b, hidden=h_b, mode="lut4_lm", bits=4, group_size=32,
            out_dtype=mx.float32, accumulate="atomic", indirect_grid=ig0,
        )
        mx.eval(h_empty, d_empty)
        assert np.all(np.array(d_empty) == 0.0)
        # Zero-count slot interleaved between live experts at K=192
        po_z = mx.array([0, 0, 5, 5, p_b] + [p_b] * (p_b - 4), dtype=mx.uint32)
        ue_z = mx.array([0, 1, 2, 3] + [0] * (p_b - 4), dtype=mx.uint32)
        nu_z = mx.array([4], dtype=mx.uint32)
        h_nax = _snax.moe_staged_nax_gate_up_glu(
            xb, wb, sb, None, ue_z, po_z, pi0, nu_z,
            top_k=tk_b, inter=i_b, mode="lut4_lm", bits=4, group_size=32, column_max_rows=2,
        )
        h_col = _snax.moe_staged_nax_gate_up_glu(
            xb, wb, sb, None, ue_z, po_z, pi0, nu_z,
            top_k=tk_b, inter=i_b, mode="lut4_lm", bits=4, group_size=32, column_max_rows=32,
        )
        mx.eval(h_nax, h_col)
        _check_metrics("k192_zero_slot_nax_vs_col", np.array(h_nax.astype(mx.float32)), np.array(h_col.astype(mx.float32)), max_abs_tol=0.05, min_cos=0.9999, max_rel_rmse=0.01)
    finally:
        mx.set_default_device(prev)


@pytest.mark.gpu
def test_gpu_end_to_end_forward_m1_to_m16_and_indirect_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M=1,4,5,8,12,16 routing, auto==fused at M=4, 4L (M<=8) / 5L FP32 (M>=9) Engine replay."""

    assert mx.metal.is_available(), "Metal GPU required for end-to-end replay gate"
    from mtplx.engine.runtime import engine as get_engine
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.nax_verify_qmm import smode_nax_verify_scope

    monkeypatch.delenv(_snax.ENV_MOE_STAGED_NAX, raising=False)
    monkeypatch.delenv(_snax.ENV_MOE_STAGED_NAX_MIN_ROWS, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        eng = get_engine() if _snax.available() else None
        rng = np.random.default_rng(20261209)
        h_dim, i_dim, si_dim, e_cnt, tk, hc = 128, 64, 64, 128, 4, 4
        proj = rng.standard_normal((h_dim, 64)).astype(np.float32) * (1.0 / math.sqrt(h_dim))

        configs = [
            ("lm4_fp16", "lut4_lm", 4, 32, "lut4_lm", 4, 32, mx.float16, True),
            ("lm4_bf16", "lut4_lm", 4, 32, "lut4_lm", 4, 32, mx.bfloat16, True),
            ("mix_bf16", "lut4_lm", 4, 32, "affine", 8, 64, mx.bfloat16, True),
            ("aff8_fp16_nosh", "affine", 8, 64, "affine", 8, 64, mx.float16, False),
        ]
        for label, rm, rb, rg, dm, db, dg, dt, has_sh in configs:
            blk = _make_tiny_moe_block(
                rng,
                hidden=h_dim, inter=i_dim, shared_inter=si_dim, num_experts=e_cnt, top_k=tk,
                routed_mode=rm, routed_bits=rb, routed_group=rg,
                down_mode=dm, down_bits=db, down_group=dg,
                dtype=dt, has_shared=has_sh,
            )
            inst_rows = (1, 4, 5, 8, 12, 16) if (rm == "lut4_lm" or dm == "lut4_lm") else (1, 4, 5, 8)
            rep = _mgv.install([blk], rows=inst_rows, down_mode="auto")
            assert rep["bound"] == 1, f"{label} install failed: {rep}"
            assert rep["shared_fused"] == (1 if has_sh else 0), f"{label} shared_fused mismatch: {rep}"
            assert bool(getattr(blk, "_mtplx_moe_staged_nax_ok", False)) == _snax.available()
            staged_rows = getattr(blk, _mgv._STAGED_NAX_ROWS_ATTR, frozenset())
            assert bool(staged_rows) == _snax.available()

            for m in (1, 4, 5, 8, 12, 16):
                x = mx.array((rng.standard_normal((1, m, h_dim)) * 0.4).astype(np.float32)).astype(dt)
                hyper = mx.array((rng.standard_normal((1, m, hc * h_dim)) * 0.2).astype(np.float32)).astype(dt)
                inject = mx.array((rng.standard_normal((1, m, hc)) * 0.5).astype(np.float32)).astype(dt)
                mx.eval(x, hyper, inject)

                with smode_nax_verify_scope(True), launch_cuts.capture_forward() as routes:
                    y_auto = _mgv.forward(blk, x, hyper, inject, down_mode="auto")
                    mx.eval(y_auto)

                if m in (1, 4):
                    y_fused = _mgv.forward(blk, x, hyper, inject, down_mode="fused")
                    mx.eval(y_fused)
                    assert np.array_equal(
                        np.array(mx.view(y_auto, mx.uint16)),
                        np.array(mx.view(y_fused, mx.uint16)),
                    ), f"{label} M={m}: auto drifted from fused"
                    assert "moe_staged_nax" not in routes.used
                elif _snax.available() and m in inst_rows:
                    assert "moe_staged_nax" in routes.used, f"{label} M={m}: expected moe_staged_nax engaged"
                elif _snax.available():
                    assert "moe_staged_nax" not in routes.used, (
                        f"{label} M={m}: unproved width must not engage moe_staged_nax"
                    )

                if rm == "lut4_lm" or dm == "lut4_lm":
                    ref = _mgv._lut4_block_reference(blk, x, hyper, inject)
                else:
                    ref = _mgv._stock_block_forward(blk, x, hyper, inject)
                mx.eval(ref)
                err = _mgv._lut4_outputs_close(ref, y_auto, dt)
                assert err is None, f"{label} M={m} failed parity: {err}"
                r_np = np.array(ref.astype(mx.float32)).reshape(m * hc, h_dim)
                g_np = np.array(y_auto.astype(mx.float32)).reshape(m * hc, h_dim)
                r_log, g_log = r_np @ proj, g_np @ proj
                assert _softmax_kl_f64(r_log, g_log) <= 0.002
                argmax_rate = float(np.mean(np.argmax(r_log, axis=-1) == np.argmax(g_log, axis=-1)))
                assert argmax_rate >= 0.985, f"{label} M={m}: T=0 argmax agreement {argmax_rate:.4f} < 0.985"

            # Verify exact Engine native replay dispatch count (4L/1ind at M<=8, 5L/2ind FP32 at M>=9).
            if eng is not None:
                for m_rep in (8, 12):
                    xr = mx.array((rng.standard_normal((1, m_rep, h_dim)) * 0.4).astype(np.float32)).astype(dt)
                    hr = mx.array((rng.standard_normal((1, m_rep, hc * h_dim)) * 0.2).astype(np.float32)).astype(dt)
                    ir_in = mx.array((rng.standard_normal((1, m_rep, hc)) * 0.5).astype(np.float32)).astype(dt)
                    mx.eval(xr, hr, ir_in)

                    def _step(a, b, c):
                        with smode_nax_verify_scope(True):
                            return [
                                _mgv.forward(
                                    blk,
                                    a,
                                    b,
                                    c,
                                    down_mode="auto",
                                    force_staged_nax=(m_rep not in inst_rows),
                                )
                            ]

                    eager_out = _step(xr, hr, ir_in)
                    mx.eval(eager_out)
                    eng.record_begin()
                    rec_out = _step(xr, hr, ir_in)
                    mx.eval(rec_out)
                    tr = eng.record_end()
                    prog_ir = eng.build(tr, inputs=[xr, hr, ir_in], outputs=rec_out, name=f"k1_{label}_m{m_rep}")
                    step_names = [s.kernel_name for s in prog_ir.steps]
                    assert not any("s_copy" in n or "gather_front" in n or "fwht32_prerotate" in n for n in step_names), step_names
                    ind_steps = [s for s in prog_ir.steps if s.dispatch[0] == "indirect"]
                    if m_rep <= _snax.DEFAULT_FUSED_DOWN_MAX_ROWS:
                        assert len(prog_ir.steps) == 4, (
                            f"{label} M={m_rep}: expected 4 dispatches (fused FP32 down), "
                            f"got {len(step_names)}: {step_names}"
                        )
                        assert not any("snax_reduce" in n for n in step_names), step_names
                        assert any("snax_dnf_" in n for n in step_names), step_names
                        assert len(ind_steps) == 1, f"{label} M={m_rep}: expected 1 indirect step, got {ind_steps}"
                        offs = [int(s.indirect_grid[1]) for s in ind_steps if s.indirect_grid is not None]
                        assert offs == [0], f"unexpected gate_up indirect offset: {offs}"
                    else:
                        assert len(prog_ir.steps) == 5, (
                            f"{label} M={m_rep}: expected 5 dispatches (FP32 down_buf + reduce), "
                            f"got {len(step_names)}: {step_names}"
                        )
                        assert any("snax_dn_" in n and "_fp32_" in n for n in step_names), step_names
                        assert any("_dbf32_" in n for n in step_names), step_names
                        assert len(ind_steps) == 2, f"{label} M={m_rep}: expected 2 indirect steps, got {ind_steps}"
                        offs = sorted(int(s.indirect_grid[1]) for s in ind_steps if s.indirect_grid is not None)
                        assert offs == [0, 12], f"unexpected MtplxMoeIndirectGrid offsets: {offs}"
                        buf_ids = {int(s.indirect_grid[0]) for s in ind_steps if s.indirect_grid is not None}
                        assert len(buf_ids) == 1, "gate_up and down must share one 24-byte MtplxMoeIndirectGrid"
                    sealed = eng.seal(prog_ir)
                    rep_out = eng.run(sealed, [xr, hr, ir_in])
                    mx.eval(rep_out)
                    assert np.array_equal(
                        np.array(mx.view(rep_out[0], mx.uint16)),
                        np.array(mx.view(eager_out[0], mx.uint16)),
                    ), f"{label} M={m_rep}: indirect replay differed from eager"

        # Verify forced non-NAX fallback skips staged NAX cleanly and preserves output parity.
        monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
        blk_fb = _make_tiny_moe_block(
            rng, hidden=h_dim, inter=i_dim, shared_inter=si_dim, num_experts=e_cnt, top_k=tk,
            routed_mode="lut4_lm", routed_bits=4, routed_group=32,
            down_mode="lut4_lm", down_bits=4, down_group=32, dtype=mx.float16,
        )
        rep_fb = _mgv.install([blk_fb], rows=(8,), down_mode="auto")
        assert rep_fb["bound"] == 1
        assert getattr(blk_fb, "_mtplx_moe_staged_nax_ok", False) is False
    finally:
        mx.set_default_device(prev)


@pytest.mark.gpu
def test_gpu_down_fused_lpc8_and_xrot_bf16_clamp() -> None:
    """Verify fused FP32 down (lpc=8 128B burst, num_unique==0, cnt>8, [:1] view) and BF16->FP16 x_rot clamp."""

    assert mx.metal.is_available(), "Metal GPU required"
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(202612082)
        # 1. Exercise lpc=8 (inter=256) and lpc=4 tail (inter=192) on down_fused vs FP32 down_buf + reduce.
        for inter_dim, m in ((256, 8), (256, 12), (192, 8)):
            e_cnt, h_dim, tk, hc = 16, 128, 4, 4
            pairs = m * tk
            eids = _make_mixed_multiplicity_routing(m, tk, e_cnt, seed=400 + inter_dim + m)
            # At m=12, force 10 distinct rows to route to expert 3 (cnt=10 > 8) to exercise
            # the <16u> chunked NAX path while keeping top_k experts distinct within each row.
            if m == 12:
                eids_big = eids.copy()
                for r_i in range(10):
                    if 3 not in eids_big[r_i]:
                        eids_big[r_i, 0] = 3
                ue, po, pi, nu = _build_csr_from_expert_ids(eids_big)
            else:
                ue, po, pi, nu = _build_csr_from_expert_ids(eids)
            sc_np = rng.uniform(0.05, 0.35, size=(m, tk)).astype(np.float32)
            sc_np /= sc_np.sum(axis=-1, keepdims=True)
            for dt in (mx.bfloat16, mx.float16):
                scores = mx.array(sc_np, dtype=dt)
                sy = mx.array((rng.standard_normal((m, h_dim)) * 0.2).astype(np.float32)).astype(dt)
                hy = mx.array((rng.standard_normal((1, m, hc * h_dim)) * 0.2).astype(np.float32)).astype(dt)
                inj = mx.array((rng.standard_normal((1, m, hc)) * 0.5).astype(np.float32)).astype(dt)
                hg_f16 = mx.array((rng.standard_normal((pairs, inter_dim)) * 0.3).astype(np.float32)).astype(mx.float16)
                dw, ds = _pack_lm4_random(rng, e_cnt, h_dim, inter_dim, scale_dtype=mx.float16)
                got_f = _snax.moe_staged_nax_down_fused(
                    hg_f16, _mgv.one_expert_view(dw), _mgv.one_expert_view(ds), None,
                    ue, po, pi, nu, scores,
                    shared_y=sy, hyper=hy, inject=inj,
                    rows=m, top_k=tk, hidden=h_dim,
                    mode="lut4_lm", bits=4, group_size=32, out_dtype=dt,
                )
                got_f_det = _snax.moe_staged_nax_down_fused(
                    hg_f16, dw, ds, None, ue, po, pi, nu, scores,
                    shared_y=sy, hyper=hy, inject=inj,
                    rows=m, top_k=tk, hidden=h_dim,
                    mode="lut4_lm", bits=4, group_size=32, out_dtype=dt,
                )
                db_f32 = _snax.moe_staged_nax_down(
                    hg_f16, dw, ds, None, ue, po, pi, nu, scores,
                    rows=m, top_k=tk, hidden=h_dim,
                    mode="lut4_lm", bits=4, group_size=32,
                    out_dtype=mx.float32, accumulate="grouped_buf",
                )
                ref_f = _mgv.reduce_precomputed_shared_residual(
                    db_f32, scores, sy, hy, inj, out_dtype=dt
                )
                mx.eval(got_f, got_f_det, ref_f)
                assert np.array_equal(
                    np.array(mx.view(got_f, mx.uint16)),
                    np.array(mx.view(got_f_det, mx.uint16)),
                ), f"down_fused non-deterministic or [:1] view mismatch ({dt}, I={inter_dim})"
                _check_metrics(
                    f"dnf_vs_f32_{_snax._dtype_tag(dt)}_i{inter_dim}",
                    np.array(got_f.astype(mx.float32)),
                    np.array(ref_f.astype(mx.float32)),
                    max_abs_tol=0.02,
                    min_cos=0.99999,
                    max_rel_rmse=0.002,
                )

                # affine 8b/g64 (native bfloat NAX on BF16) + no-shared no-residual branch
                hg_dt = mx.array((rng.standard_normal((pairs, inter_dim)) * 0.3).astype(np.float32)).astype(dt)
                dw8, ds8, db8 = _pack_affine_random(rng, e_cnt, h_dim, inter_dim, bits=8, group_size=64, scale_dtype=dt)
                got_8 = _snax.moe_staged_nax_down_fused(
                    hg_dt, _mgv.one_expert_view(dw8), _mgv.one_expert_view(ds8), _mgv.one_expert_view(db8),
                    ue, po, pi, nu, scores,
                    rows=m, top_k=tk, hidden=h_dim,
                    mode="affine", bits=8, group_size=64, out_dtype=dt,
                )
                db8_f32 = _snax.moe_staged_nax_down(
                    hg_dt, dw8, ds8, db8, ue, po, pi, nu, scores,
                    rows=m, top_k=tk, hidden=h_dim,
                    mode="affine", bits=8, group_size=64,
                    out_dtype=mx.float32, accumulate="grouped_buf",
                )
                ref_8 = _mgv.reduce_precomputed_shared_residual(db8_f32, scores, out_dtype=dt)
                mx.eval(got_8, ref_8)
                _check_metrics(
                    f"dnf_aff8_{_snax._dtype_tag(dt)}_i{inter_dim}",
                    np.array(got_8.astype(mx.float32)),
                    np.array(ref_8.astype(mx.float32)),
                    max_abs_tol=0.02,
                    min_cos=0.99999,
                    max_rel_rmse=0.002,
                )

                # num_unique == 0 preserves shared_y + hyper residual exactly.
                nu0 = mx.array([0], dtype=mx.uint32)
                po0 = mx.zeros((pairs + 1,), dtype=mx.uint32)
                got_0 = _snax.moe_staged_nax_down_fused(
                    hg_f16, dw, ds, None, ue, po0, pi, nu0, scores,
                    shared_y=sy, hyper=hy, inject=inj,
                    rows=m, top_k=tk, hidden=h_dim,
                    mode="lut4_lm", bits=4, group_size=32, out_dtype=dt,
                )
                ref_0 = (hy.astype(mx.float32).reshape(m, hc, h_dim) + sy.astype(mx.float32)[:, None, :] * inj.astype(mx.float32).reshape(m, hc, 1)).astype(dt).reshape(1, m, hc * h_dim)
                mx.eval(got_0, ref_0)
                assert np.array_equal(np.array(mx.view(got_0, mx.uint16)), np.array(mx.view(ref_0, mx.uint16)))

        # 2. Verify BF16 -> FP16 x_rot outlier clamp prevents Inf overflow while preserving NaN.
        h_dim = 64
        x_np = np.zeros((4, h_dim), dtype=np.float32)
        # Constant +20000 across 32 elements -> FWHT-32 lane 0 = 20000 * sqrt(32) = +113137 > 65504!
        x_np[0, :32] = 20000.0
        x_np[1, :32] = -20000.0
        x_np[2, 0] = float("nan")
        x_np[3, :] = 0.5
        x_bf = mx.array(x_np).astype(mx.bfloat16)
        xr_fw = _snax.fwht32_prerotate_rows(x_bf, out_dtype=mx.float16)
        mx.eval(xr_fw)
        xr_fw_np = np.array(xr_fw.astype(mx.float32))
        assert np.isfinite(xr_fw_np[0, 0]) and xr_fw_np[0, 0] == 65504.0
        assert np.isfinite(xr_fw_np[1, 0]) and xr_fw_np[1, 0] == -65504.0
        assert np.isnan(xr_fw_np[2, 0])
        assert np.all(np.isfinite(xr_fw_np[3]))

        blk = _make_tiny_moe_block(
            rng, hidden=h_dim, inter=64, shared_inter=64, num_experts=128, top_k=4,
            routed_mode="lut4_lm", routed_bits=4, routed_group=32,
            down_mode="lut4_lm", down_bits=4, down_group=32, dtype=mx.bfloat16, has_shared=True,
        )
        packing = _mgv.packing_of(blk)
        geom = _mgv.geometry_of(blk)
        rt_pack = (blk.gate.weight, blk.gate.scales, blk.gate.biases)
        sg_pack = (blk.shared_expert_gate.weight, blk.shared_expert_gate.scales, blk.shared_expert_gate.biases)
        sgu_pack = (blk.shared_expert.gu_weight, blk.shared_expert.gu_scales, blk.shared_expert.gu_biases)
        silu_tbl, _ = _mgv._tables_for_context(mx.bfloat16, None)
        _, _, xr_p = _mgv.route_logits_prerotate(x_bf, rt_pack, sg_pack, None, packing=packing, geom=geom)
        _, _, _, xr_sp = _mgv.route_logits_shared_prerotate(
            x_bf, rt_pack, sg_pack, sgu_pack, silu_tbl, None, packing=packing, geom=geom
        )
        mx.eval(xr_p, xr_sp)
        for tag, arr in (("route_logits_prerotate", xr_p), ("route_logits_shared_prerotate", xr_sp)):
            an = np.array(arr.astype(mx.float32))
            assert np.isfinite(an[0, 0]) and an[0, 0] == 65504.0, f"{tag} +outlier not clamped: {an[0, 0]}"
            assert np.isfinite(an[1, 0]) and an[1, 0] == -65504.0, f"{tag} -outlier not clamped: {an[1, 0]}"
            assert np.isnan(an[2, 0]), f"{tag} NaN corrupted to {an[2, 0]}"
            assert np.all(np.isfinite(an[3]))
    finally:
        mx.set_default_device(prev)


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
