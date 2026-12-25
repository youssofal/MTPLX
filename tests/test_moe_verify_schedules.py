"""Focused tests for Qwen4-35B NAX wide LUT4 ``decode_verify`` direct tile schedules.

CPU tests run safely under ``MLX_DEFAULT_DEVICE=cpu`` with zero GPU execution.
GPU tests (``@nax_gpu_only``) verify Class-A zero-tolerance bit-exactness,
live ``SparseMoeBlock.__call__`` activation (with real int8 Hadamard signs,
8-bit/g64 shared expert, and mixed affine 8b/g64 down layers), load-time
canary warmup, and native ``ReplaySite`` indirect dispatch.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx

if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
    mx.set_default_device(mx.cpu)

import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx import moe_sorted_gather as msg
from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.compile_state import compiled_step_body
from mtplx.kernels import moe_grouped_verify as mgv
from mtplx.kernels import prefill_moe_tiles as pmt
from tests.metal_source import module_source

ROOT = Path(__file__).resolve().parents[1]


def _gpu_nax_ready() -> bool:
    try:
        return (
            mx.metal.is_available()
            and mx.default_device() == mx.gpu
            and nax_detect.nax_available()
            and pmt._path() == "tensor_units"
        )
    except Exception:
        return False


nax_gpu_only = pytest.mark.skipif(
    not _gpu_nax_ready(),
    reason="requires Metal GPU with NAX tensor units",
)


# ---------------------------------------------------------------------------
# Helpers: NumPy schedule oracle, routing patterns, offline Metal compiler
# ---------------------------------------------------------------------------


def _make_routing(rows: int, top_k: int, experts: int, dist: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if dist == "collapse":
        return np.full((rows, top_k), 7, dtype=np.uint32)
    if dist == "boundary":
        out = np.zeros((rows, top_k), dtype=np.uint32)
        out[:, 1::2] = experts - 1
        return out
    if dist == "ties":
        out = np.empty((rows, top_k), dtype=np.uint32)
        for r in range(rows):
            base = int(rng.integers(0, experts // 4)) * 4
            out[r] = np.array([base, base, base + 1, base + 1, base + 2, base + 2, base + 3, base + 3], dtype=np.uint32)[:top_k]
        return out
    if dist == "coherent":
        hot = np.arange(top_k, dtype=np.uint32) * 3
        out = np.tile(hot, (rows, 1))
        flip = rng.random((rows, top_k)) < 0.25
        out[flip] = rng.integers(0, experts, size=int(flip.sum()), dtype=np.uint32)
        return out
    if dist == "zipf":
        probs = 1.0 / np.power(np.arange(1, experts + 1, dtype=np.float64), 1.25)
        probs /= probs.sum()
        out = np.empty((rows, top_k), dtype=np.uint32)
        for r in range(rows):
            out[r] = rng.choice(experts, size=top_k, replace=False, p=probs).astype(np.uint32)
        return out
    out = np.empty((rows, top_k), dtype=np.uint32)
    for r in range(rows):
        out[r] = rng.choice(experts, size=top_k, replace=False).astype(np.uint32)
    return out


def _oracle_direct_schedule(
    indices_flat: np.ndarray, *, experts: int = 256, bm: int = 32, top_k: int = 8, col_gu: int = 16, col_dn: int = 32
) -> dict[str, np.ndarray]:
    ids = np.asarray(indices_flat, dtype=np.uint32).reshape(-1)
    pairs = int(ids.size)
    order = np.argsort(ids, kind="stable").astype(np.uint32)
    sorted_ids = ids[order]
    row_map = (order // np.uint32(top_k)).astype(np.uint32)
    inverse = np.empty(pairs, dtype=np.uint32)
    inverse[order] = np.arange(pairs, dtype=np.uint32)

    mt = pmt.direct_max_tiles(pairs, experts, bm)
    tile_desc = np.zeros((mt, 4), dtype=np.uint32)
    counts = np.bincount(sorted_ids, minlength=experts)
    row0 = 0
    t_idx = 0
    for e in range(experts):
        c = int(counts[e])
        if c == 0:
            continue
        nt = (c + bm - 1) // bm
        for t in range(nt):
            r0 = row0 + t * bm
            tr = min(bm, row0 + c - r0)
            tile_desc[t_idx] = (r0, e, tr, 0)
            t_idx += 1
        row0 += c
    return {
        "row_map": row_map,
        "sorted_ids": sorted_ids,
        "inverse": inverse,
        "tile_desc": tile_desc,
        "tile_count": np.array([t_idx], dtype=np.uint32),
        "indirect_grid": np.array([col_gu, t_idx, 1, col_dn, t_idx, 1], dtype=np.uint32),
    }


def _compile_metal_offline(source: str, *, std: str, work_dir: Path, extra_flags: tuple[str, ...] = ()) -> None:
    with tempfile.TemporaryDirectory(prefix="metal_", dir=work_dir) as td:
        src_p = Path(td) / "kernel.metal"
        air_p = Path(td) / "kernel.air"
        lib_p = Path(td) / "kernel.metallib"
        src_p.write_text(source, encoding="utf-8")
        res = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-Wall", "-Werror", *extra_flags, "-c", str(src_p), "-o", str(air_p)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"metal compile ({std}) failed:\n{res.stderr}"
        res2 = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metallib", str(air_p), "-o", str(lib_p)],
            capture_output=True, text=True, check=False,
        )
        assert res2.returncode == 0, f"metallib failed:\n{res2.stderr}"


def _wrap_tile_scan_metal(*, rows: int, col_gu: int = 16, col_dn: int = 32) -> str:
    mt = pmt.direct_max_tiles(rows, 256, 32)
    return (
        "#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n"
        f"constant constexpr int ROWS = {rows};\n"
        f"constant constexpr int MAX_TILES = {mt};\n"
        f"constant constexpr int COL_GU = {col_gu};\n"
        f"constant constexpr int COL_DN = {col_dn};\n"
        "[[kernel, max_total_threads_per_threadgroup(256)]]\n"
        "void tile_scan_check(\n"
        "    const device uint* idx [[buffer(0)]],\n"
        "    device uint* tile_desc [[buffer(1)]],\n"
        "    device uint* tile_count [[buffer(2)]],\n"
        "    device uint* indirect_grid [[buffer(3)]],\n"
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n"
        ") {\n"
        f"{pmt._TILE_SCAN_SOURCE}\n"
        "}\n"
    )


def _wrap_wide_direct_metal(*, pairs: int) -> str:
    return (
        "#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n"
        f"constant constexpr int PAIRS = {pairs};\n"
        "[[kernel, max_total_threads_per_threadgroup(256)]]\n"
        "void wide_direct_check(\n"
        "    const device uint* ids [[buffer(0)]],\n"
        "    device uint* row_map [[buffer(1)]],\n"
        "    device uint* sorted_ids [[buffer(2)]],\n"
        "    device uint* inverse [[buffer(3)]],\n"
        "    device uint* tile_desc [[buffer(4)]],\n"
        "    device uint* tile_count [[buffer(5)]],\n"
        "    device uint* indirect_grid [[buffer(6)]],\n"
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n"
        ") {\n"
        f"{mgv._WIDE_DIRECT_SCHEDULE_SOURCE}\n"
        "}\n"
    )


# ---------------------------------------------------------------------------
# 1. CPU-only tests (bounds, strict shipping guards, offline Metal, clean-room)
# ---------------------------------------------------------------------------


def test_direct_max_tiles_tight_bound() -> None:
    assert pmt.direct_max_tiles(144, 256, 32) == 144
    assert pmt.direct_max_tiles(168, 256, 32) == 168
    assert pmt.direct_max_tiles(192, 256, 32) == 192
    assert pmt.direct_max_tiles(240, 256, 32) == 240
    assert pmt.direct_max_tiles(384, 256, 32) == 260
    assert pmt.direct_max_tiles(512, 256, 32) == 264
    assert pmt.direct_max_tiles(1023, 256, 32) == 279
    for bad in ((0, 256, 32), (144, 0, 32), (144, 256, 0)):
        with pytest.raises(ValueError):
            pmt.direct_max_tiles(*bad)


def test_shipping_guard_strict_scope_and_no_new_env_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    # No new rollback env vars or BM=16 probe variant.
    assert not hasattr(pmt, "ENV_VERIFY_SCHEDULE")
    assert not hasattr(mgv, "ENV_GROUPED_INDIRECT")
    assert not pmt.Plan(1, 2, 1, False, 0).valid()
    assert pmt._VERIFY_WIDE_PLAN == pmt.Plan(2, 2, 1, False, 0)
    assert pmt._VERIFY_WIDE_PLAN.valid() and pmt._VERIFY_WIDE_PLAN.threads == 64

    for env in (pmt.ENV_PLAN, pmt.ENV_PLAN_GATEUP, pmt.ENV_PLAN_DOWN):
        monkeypatch.delenv(env, raising=False)

    # Simulate GPU NAX ready for pure-CPU guard truth-table testing.
    monkeypatch.setattr(pmt, "_verify_wide_direct_ready", lambda: True)

    with attention_phase("decode_verify"):
        for dt in (mx.bfloat16, mx.float16):
            for rows in (136, 144, 168, 192, 240, 384, 512, 1023):
                assert pmt._verify_wide_lut4_applies(
                    rows, 256, paired=True, k=2048, out_cols=512, bits=4, group_size=32, dtype=dt, is_lut4=True
                )
                assert pmt._verify_wide_lut4_applies(
                    rows, 256, paired=False, k=512, out_cols=2048, bits=4, group_size=32, dtype=dt, is_lut4=True
                )
        # Reject small ungrouped widths (M <= 16 -> P <= 128) and wide prefill (>= 1024).
        for rows in (8, 96, 128, 135, 1024, 2048):
            assert not pmt._verify_wide_lut4_applies(
                rows, 256, paired=True, k=2048, out_cols=512, bits=4, group_size=32, dtype=mx.bfloat16, is_lut4=True
            )
        # Reject affine, wrong bits/group_size, other geometries (Flash-Next / Inkling / Qwen3.6), separate up, mapped down.
        assert not pmt._verify_wide_lut4_applies(
            384, 256, paired=True, k=2048, out_cols=512, bits=4, group_size=32, dtype=mx.bfloat16, is_lut4=False
        )
        assert not pmt._verify_wide_lut4_applies(
            384, 256, paired=True, k=2048, out_cols=512, bits=8, group_size=64, dtype=mx.bfloat16, is_lut4=True
        )
        assert not pmt._verify_wide_lut4_applies(
            384, 256, paired=True, k=2048, out_cols=512, bits=4, group_size=64, dtype=mx.bfloat16, is_lut4=True
        )
        assert not pmt._verify_wide_lut4_applies(
            384, 512, paired=True, k=2560, out_cols=640, bits=4, group_size=32, dtype=mx.bfloat16, is_lut4=True
        )
        assert not pmt._verify_wide_lut4_applies(
            384, 256, paired=True, k=2048, out_cols=512, bits=4, group_size=32, dtype=mx.bfloat16, is_lut4=True, up=(1, 2, 3)
        )
        assert not pmt._verify_wide_lut4_applies(
            384, 256, paired=False, k=512, out_cols=2048, bits=4, group_size=32, dtype=mx.bfloat16, is_lut4=True, row_map=object()
        )

    # Reject non-decode_verify phases (prefill, decode, ar_decode, unknown).
    for phase in ("prefill", "decode", "ar_decode", "unknown"):
        with attention_phase(phase):
            assert not pmt._verify_wide_lut4_applies(
                384, 256, paired=True, k=2048, out_cols=512, bits=4, group_size=32, dtype=mx.bfloat16, is_lut4=True
            )

    # Non-NAX / SIMD / CPU / forced ENV_PLAN must stay off.
    monkeypatch.undo()
    monkeypatch.setattr(pmt, "_path", lambda: "simd")
    assert not pmt._verify_wide_direct_ready()
    monkeypatch.setattr(pmt, "_path", lambda: "tensor_units")
    monkeypatch.setenv(pmt.ENV_PLAN, "tm=2,tn=2,rg=2,db=1,tx=32")
    assert not pmt._verify_wide_direct_ready()
    assert pmt.plan(384, 256, paired=True, bits=4, lut4=True, verify=True) == pmt.Plan(2, 2, 2, True, 32)
    monkeypatch.delenv(pmt.ENV_PLAN, raising=False)
    assert pmt.plan(384, 256, paired=True, bits=4, lut4=True, verify=True) == pmt._VERIFY_WIDE_PLAN
    assert pmt.plan(384, 256, paired=True, bits=4, lut4=False, verify=True) == pmt.Plan(2, 2, 2, True, 32)
    assert pmt.plan(384, 256, paired=True, bits=4, lut4=True, verify=False) == pmt.Plan(2, 2, 2, True, 32)


def test_offline_metal_compilation_all_variants(tmp_path: Path) -> None:
    # 1. tile_scan (Metal 3.1)
    for rows, col_dn in ((240, 32), (384, 32), (384, 0), (512, 32)):
        _compile_metal_offline(_wrap_tile_scan_metal(rows=rows, col_gu=16, col_dn=col_dn), std="metal3.1", work_dir=tmp_path)
    # 2. wide_direct_schedule (Metal 3.1)
    for pairs in (144, 168, 192):
        _compile_metal_offline(_wrap_wide_direct_metal(pairs=pairs), std="metal3.1", work_dir=tmp_path)
    # 3. prefill_moe_tiles NAX (Metal 4.0): direct BM=32 indirect/static + legacy BM=64 + signed out_h32 + mixed + down
    for dt in (mx.bfloat16, mx.float16):
        for direct, ind in ((True, True), (True, False), (False, False)):
            pl = pmt._VERIFY_WIDE_PLAN if direct else pmt.Plan(2, 2, 2, True, 32)
            for paired, mapped, out_h32, has_signs, kd, nd in (
                (True, True, True, True, 2048, 1024),
                (True, True, False, False, 2048, 1024),
                (False, False, False, False, 512, 2048),
            ):
                src = pmt.prefill_moe_tiles_nax_standalone_metal(
                    dtype=dt, scale_dtype=mx.float16, group_size=32, bits=4,
                    kd=kd, nd=nd, ed=256, mapped=mapped, paired=paired, lut4=True,
                    tiling=pl, out_h32=out_h32, has_out_signs=has_signs, out_sign_dtype=mx.int8,
                    direct_tiles=direct, use_indirect=ind,
                )
                _compile_metal_offline(src, std="metal4.0", work_dir=tmp_path, extra_flags=("-Wno-unused-const-variable",))
    # 4. Verify SIMD path stayed 100% intact (Metal 3.1)
    simd_src = pmt.prefill_moe_tiles_simd_standalone_metal(
        dtype=mx.float16, scale_dtype=mx.float16, group_size=32, bits=4,
        kd=2048, nd=1024, ed=256, mapped=True, paired=True, lut4=True, out_h32=True, has_out_signs=True,
    )
    _compile_metal_offline(
        simd_src, std="metal3.1", work_dir=tmp_path,
        extra_flags=("-Wno-unused-const-variable", "-Wno-c++17-extensions"),
    )


def test_clean_room_no_rival_names() -> None:
    parts = (
        ("mlx", "-", "serve"),
        ("mlx", "_", "serve"),
        ("o", "mlx"),
        ("spl", "ash"),
        ("u", "zu"),
        ("mir", "ai"),
        ("mlx", "fast"),
    )
    banned = tuple("".join(p) for p in parts)
    for rel in (
        "mtplx/kernels/prefill_moe_tiles.py",
        "mtplx/kernels/moe_grouped_verify.py",
        "tests/test_moe_verify_schedules.py",
    ):
        txt = module_source(ROOT / rel).lower()
        for tok in banned:
            pat = rf"\b{re.escape(tok)}\b" if tok == ("u" + "zu") else re.escape(tok)
            assert re.search(pat, txt) is None, f"disallowed token {tok!r} in {rel}"


# ---------------------------------------------------------------------------
# 2. GPU fixtures & Class-A zero-tolerance parity + live ReplaySite tests
# ---------------------------------------------------------------------------


def _synth_lut4(key, shape_prefix: tuple[int, ...], in_dims: int, *, gs: int = 32, scale_dtype=mx.float16):
    k1, k2 = mx.random.split(key, 2)
    w = mx.random.randint(-(2**31), 2**31 - 1, (*shape_prefix, in_dims // 8), dtype=mx.int32, key=k1).view(mx.uint32)
    s = (0.015 + 0.03 * mx.random.uniform(shape=(*shape_prefix, in_dims // gs), key=k2)).astype(scale_dtype)
    mx.eval(w, s)
    return w, s


def _synth_affine(key, shape_prefix: tuple[int, ...], in_dims: int, *, bits: int, gs: int, dtype):
    k1, k2, k3 = mx.random.split(key, 3)
    w = mx.random.randint(-(2**31), 2**31 - 1, (*shape_prefix, in_dims * bits // 32), dtype=mx.int32, key=k1).view(mx.uint32)
    span = 0.05 * (0.7 + 0.6 * mx.random.uniform(shape=(*shape_prefix, in_dims // gs), key=k2))
    s = (2.0 * span / float((1 << bits) - 1)).astype(dtype)
    b = (-span * (0.9 + 0.2 * mx.random.uniform(shape=(*shape_prefix, in_dims // gs), key=k3))).astype(dtype)
    mx.eval(w, s, b)
    return w, s, b


def _synth_signs(key, dim: int) -> mx.array:
    s = (mx.random.randint(0, 2, (dim,), key=key) * 2 - 1).astype(mx.int8)
    mx.eval(s)
    return s


def _build_shipping_qwen4_bare_block(seed: int, *, dtype, down_affine8: bool = False):
    """Exact Qwen4-35B-A3B Bare-Speed layer: signed int8 H32, 8b/g64 shared expert, LUT4 or affine8 down."""
    from mtplx.models.qwen4_exp import SparseMoeBlock, _FusedGateUpMLP, _FusedGateUpSwitchGLU

    experts, hidden, inter, top_k = 256, 2048, 512, 8
    keys = mx.random.split(mx.random.key(seed), 8)
    block = SparseMoeBlock.__new__(SparseMoeBlock)
    nn.Module.__init__(block)
    block.num_experts = experts
    block.top_k = top_k
    block.norm_topk_prob = True
    block.sharding_group = None
    block._mtplx_moe_grouped_verify = True
    block._mtplx_moe_grouped_down_mode = "auto"

    gw, gs, gb = _synth_affine(keys[0], (experts,), hidden, bits=8, gs=64, dtype=dtype)
    gate = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(gate)
    gate.weight, gate.scales, gate.biases, gate.bits, gate.group_size, gate.mode = gw, gs, gb, 8, 64, "affine"
    block.gate = gate

    sgw, sgs, sgb = _synth_affine(keys[1], (1,), hidden, bits=8, gs=64, dtype=dtype)
    sgate = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(sgate)
    sgate.weight, sgate.scales, sgate.biases, sgate.bits, sgate.group_size, sgate.mode = sgw, sgs, sgb, 8, 64, "affine"
    block.shared_expert_gate = sgate

    # Real shipping Bare-Speed shared expert is affine 8-bit group-64.
    sgu_w, sgu_s, sgu_b = _synth_affine(keys[2], (2 * inter,), hidden, bits=8, gs=64, dtype=dtype)
    sd_w, sd_s, sd_b = _synth_affine(keys[3], (hidden,), inter, bits=8, gs=64, dtype=dtype)
    sdown = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(sdown)
    sdown.weight, sdown.scales, sdown.biases, sdown.bits, sdown.group_size, sdown.mode = sd_w, sd_s, sd_b, 8, 64, "affine"
    block.shared_expert = _FusedGateUpMLP(sdown, sgu_w, sgu_s, sgu_b, group_size=64, bits=8, mode="affine")

    rgu_w, rgu_s = _synth_lut4(keys[4], (experts, 2 * inter), hidden, gs=32, scale_dtype=mx.float16)
    gu_signs = _synth_signs(keys[6], hidden)
    rdown = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(rdown)
    if down_affine8:
        rd_w, rd_s, rd_b = _synth_affine(keys[5], (experts, hidden), inter, bits=8, gs=64, dtype=dtype)
        rdown.weight, rdown.scales, rdown.biases = rd_w, rd_s, rd_b
        rdown.group_size, rdown.bits, rdown.mode = 64, 8, "affine"
        rdown.hadamard_block, rdown.hadamard_in_signs = 0, None
    else:
        rd_w, rd_s = _synth_lut4(keys[5], (experts, hidden), inter, gs=32, scale_dtype=mx.float16)
        dn_signs = _synth_signs(keys[7], inter)
        rdown.lut4_weight, rdown.scales, rdown.biases = rd_w, rd_s, None
        rdown.group_size, rdown.bits, rdown.mode = 32, 4, "lut4_lm"
        rdown.hadamard_block, rdown.hadamard_in_signs, rdown.sign_mode = 32, dn_signs, "pre"

    sw = _FusedGateUpSwitchGLU.__new__(_FusedGateUpSwitchGLU)
    nn.Module.__init__(sw)
    sw.down_proj = rdown
    sw.gu_lut4_weight, sw.gu_scales, sw.gu_biases = rgu_w, rgu_s, None
    sw.group_size, sw.bits, sw.mode = 32, 4, "lut4_lm"
    sw.hadamard_block, sw.gu_hadamard_in_signs, sw.sign_mode = 32, gu_signs, "pre"
    block.switch_mlp = sw

    pins = [
        sw.gu_lut4_weight, sw.gu_scales, sw.gu_hadamard_in_signs,
        block.gate.weight, block.gate.scales, block.gate.biases,
        block.shared_expert_gate.weight, block.shared_expert_gate.scales, block.shared_expert_gate.biases,
        block.shared_expert.gu_weight, block.shared_expert.gu_scales, block.shared_expert.gu_biases,
        block.shared_expert.down_proj.weight, block.shared_expert.down_proj.scales, block.shared_expert.down_proj.biases,
    ]
    if down_affine8:
        pins.extend([rdown.weight, rdown.scales, rdown.biases])
    else:
        pins.extend([rdown.lut4_weight, rdown.scales, rdown.hadamard_in_signs])
    mx.eval(*pins)
    return block, pins


@nax_gpu_only
@pytest.mark.parametrize("dist", ("uniform", "zipf", "coherent", "collapse", "boundary", "ties"))
def test_gpu_schedule_kernels_match_numpy_oracle(dist: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for env in (pmt.ENV_PLAN, pmt.ENV_PLAN_GATEUP, pmt.ENV_PLAN_DOWN):
        monkeypatch.delenv(env, raising=False)

    # (a) wide_schedule (B=6, 7, 8 D=2 -> P=144, 168, 192) under decode_verify
    for batch in (6, 7, 8):
        inds_np = _make_routing(batch * 3, 8, 256, dist, seed=100 + batch)
        inds = mx.array(inds_np.reshape(batch, 3, 8))
        want = _oracle_direct_schedule(inds_np, experts=256, bm=32, top_k=8, col_gu=16, col_dn=32)
        with attention_phase("decode_verify"):
            rm, sid, inv, sched = mgv.wide_schedule(inds)
        assert isinstance(sched, pmt.DirectTileSchedule)
        assert sched.bm == 32 and sched.experts == 256 and sched.rows == batch * 24
        mx.eval(rm, sid, inv, sched.tile_desc, sched.tile_count, sched.indirect_grid)
        for name, got in (
            ("row_map", rm), ("sorted_ids", sid), ("inverse", inv),
            ("tile_desc", sched.tile_desc), ("tile_count", sched.tile_count), ("indirect_grid", sched.indirect_grid),
        ):
            assert np.array_equal(np.asarray(got), want[name]), f"wide_schedule {name} mismatch dist={dist} B={batch}"

        # Also prove exact match with moe_sorted_gather.sort_rows (prior sort permutation).
        _, rm_s, sid_s, inv_s = msg.sort_rows(mx.zeros((batch, 3, 1), dtype=mx.bfloat16), inds)
        mx.eval(rm_s, sid_s, inv_s)
        assert mx.array_equal(rm, rm_s).item()
        assert mx.array_equal(sid, sid_s).item()
        assert mx.array_equal(inv, inv_s).item()

    # (b) direct_tile_schedule_from_sorted (P=216, 240, 384, 512)
    for m_rows in (27, 30, 48, 64):
        inds_np = _make_routing(m_rows, 8, 256, dist, seed=200 + m_rows)
        want = _oracle_direct_schedule(inds_np, experts=256, bm=32, top_k=8, col_gu=16, col_dn=32)
        sched = pmt.direct_tile_schedule_from_sorted(mx.array(want["sorted_ids"]), 256, 32, col_gu=16, col_dn=32)
        mx.eval(sched.tile_desc, sched.tile_count, sched.indirect_grid)
        for name, got in (
            ("tile_desc", sched.tile_desc), ("tile_count", sched.tile_count), ("indirect_grid", sched.indirect_grid),
        ):
            assert np.array_equal(np.asarray(got), want[name]), f"tile_scan {name} mismatch dist={dist} M={m_rows}"


@nax_gpu_only
@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
def test_gpu_class_a_bit_exact_shipping_block_and_warmup(dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    for env in (pmt.ENV_PLAN, pmt.ENV_PLAN_GATEUP, pmt.ENV_PLAN_DOWN):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(pmt, "_CHECKED", {})
    monkeypatch.setattr(pmt, "_STATS", dict.fromkeys(pmt._STATS, 0))

    # 1. Load-time warmup pre-latches direct BM=32 keys (signed out_h32 + mixed no_out_h32 + down).
    verified = pmt.warmup_lut4_canary(
        dtype=dtype, scale_dtype=mx.float16, group_size=32, bits=4,
        experts=256, hidden_size=2048, inter_size=512,
        rows_samples=(256 * 8,), in_sign_dtypes=(mx.int8,),
        out_h32_specs=((True, mx.int8), (False, None)), warm_down=True,
    )
    assert verified >= 6
    checks_after_warm = pmt.stats()["checks"]

    block, _ = _build_shipping_qwen4_bare_block(301 if dtype == mx.bfloat16 else 302, dtype=dtype, down_affine8=False)
    sw = block.switch_mlp

    # 2. Class-A ZERO-TOLERANCE bit-exactness across live SparseMoeBlock.__call__ (B=6, 8, 10, 16 D=2)
    #    and gate_up / down / inverse vs legacy BM=64 static plan.
    for batch, dist in ((6, "coherent"), (8, "uniform"), (10, "zipf"), (16, "collapse")):
        x = (mx.random.normal((batch, 3, 2048), key=mx.random.key(350 + batch)) * 0.2).astype(dtype)
        inds = mx.array(_make_routing(batch * 3, 8, 256, dist, seed=370 + batch).reshape(batch, 3, 8))
        mx.eval(x, inds)

        # Candidate (shipping default) vs Legacy BM=64 (via existing ENV_PLAN) on gate_up + down + inverse.
        with attention_phase("decode_verify"), compiled_step_body():
            if batch in (6, 8):
                rm_c, id_c, inv_c, sc_c = mgv.wide_schedule(inds)
                tok_c = x.reshape(-1, 1, 2048)
            else:
                tok_c, rm_c, id_c, inv_c = msg.sort_rows(x, inds)
                sc_c = None
            h_c = pmt.switch_gate_up(sw, tok_c, rm_c, id_c, verify_schedule=sc_c)
            y_c = pmt.switch_down(sw.down_proj, h_c, id_c, verify_schedule=sc_c)
            out_c = block(x)
        mx.eval(h_c, y_c, inv_c, out_c)
        assert bool(mx.all(mx.isfinite(h_c)).item()) and bool(mx.all(mx.isfinite(y_c)).item()) and bool(mx.all(mx.isfinite(out_c)).item())

        monkeypatch.setenv(pmt.ENV_PLAN, "tm=2,tn=2,rg=2,db=1,tx=32")
        try:
            with attention_phase("decode_verify"), compiled_step_body():
                if batch in (6, 8):
                    rm_b, id_b, inv_b, sc_b = mgv.wide_schedule(inds)
                    tok_b = x.reshape(-1, 1, 2048)
                else:
                    tok_b, rm_b, id_b, inv_b = msg.sort_rows(x, inds)
                    sc_b = None
                h_b = pmt.switch_gate_up(sw, tok_b, rm_b, id_b, verify_schedule=sc_b)
                y_b = pmt.switch_down(sw.down_proj, h_b, id_b, verify_schedule=sc_b)
                out_b = block(x)
            mx.eval(h_b, y_b, inv_b, out_b)
        finally:
            monkeypatch.delenv(pmt.ENV_PLAN, raising=False)

        assert mx.array_equal(inv_c, inv_b).item(), f"inverse mismatch B={batch} {dtype}"
        assert mx.array_equal(h_c.view(mx.uint16), h_b.view(mx.uint16)).item(), f"gate_up bit mismatch B={batch} {dtype}"
        assert mx.array_equal(y_c.view(mx.uint16), y_b.view(mx.uint16)).item(), f"down bit mismatch B={batch} {dtype}"
        assert mx.array_equal(out_c.view(mx.uint16), out_b.view(mx.uint16)).item(), f"block out bit mismatch B={batch} {dtype}"

    # Eager (non-compiled) decode_verify call must also hit pre-latched canary with zero new checks.
    xe = (mx.random.normal((48, 2048), key=mx.random.key(399)) * 0.2).astype(dtype)
    ie = mx.array(_make_routing(48, 8, 256, "uniform", seed=399))
    te, rme, ide, _ = msg.sort_rows(xe, ie)
    with attention_phase("decode_verify"):
        he = pmt.switch_gate_up(sw, te, rme, ide)
        ye = pmt.switch_down(sw.down_proj, he, ide)
        mx.eval(ye)

    # Zero mid-request canary checks after warmup!
    assert pmt.stats()["checks"] == checks_after_warm
    assert pmt.stats()["direct_tile_scans"] >= 2
    assert pmt.stats()["direct_schedule_reuses"] >= 2
    assert pmt.stats()["direct_tile_indirect_launches"] >= 8

    # 3. Mixed affine 8b/g64 down layer (Bare-Speed's 3 exact affine down layers): bit-exact!
    mixed_block, _ = _build_shipping_qwen4_bare_block(401 if dtype == mx.bfloat16 else 402, dtype=dtype, down_affine8=True)
    for batch in (8, 16):
        xm = (mx.random.normal((batch, 3, 2048), key=mx.random.key(410 + batch)) * 0.2).astype(dtype)
        mx.eval(xm)
        with attention_phase("decode_verify"), compiled_step_body():
            om_c = mixed_block(xm)
        monkeypatch.setenv(pmt.ENV_PLAN, "tm=2,tn=2,rg=2,db=1,tx=32")
        try:
            with attention_phase("decode_verify"), compiled_step_body():
                om_b = mixed_block(xm)
        finally:
            monkeypatch.delenv(pmt.ENV_PLAN, raising=False)
        mx.eval(om_c, om_b)
        assert bool(mx.all(mx.isfinite(om_c)).item())
        assert mx.array_equal(om_c.view(mx.uint16), om_b.view(mx.uint16)).item(), f"mixed affine8 bit mismatch B={batch}"

    # 4. Prefill phase does NOT engage direct verify schedule.
    s_before = pmt.stats()
    xp = (mx.random.normal((48, 2048), key=mx.random.key(420)) * 0.2).astype(dtype)
    ip = mx.array(_make_routing(48, 8, 256, "uniform", seed=421))
    tp, rmp, idp, _ = msg.sort_rows(xp, ip)
    with attention_phase("prefill"):
        hp = pmt.switch_gate_up(sw, tp, rmp, idp)
        yp = pmt.switch_down(sw.down_proj, hp, idp)
        mx.eval(yp)
    s_after = pmt.stats()
    assert s_after["direct_tile_scans"] == s_before["direct_tile_scans"]
    assert s_after["direct_tile_indirect_launches"] == s_before["direct_tile_indirect_launches"]


@nax_gpu_only
def test_gpu_replaysite_live_block_indirect_dispatch_and_dynamic_routes(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from mtplx.engine import runtime as engine_runtime
    from mtplx.engine.site import ReplaySite

    if not engine_runtime.available():
        pytest.skip(engine_runtime.unavailable())

    for env in (pmt.ENV_PLAN, pmt.ENV_PLAN_GATEUP, pmt.ENV_PLAN_DOWN):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.setenv(engine_runtime.DUMP_ENV, str(tmp_path))  # keeps what a live program was recorded from
    engine_runtime.native_module()

    block, pins = _build_shipping_qwen4_bare_block(501, dtype=mx.bfloat16, down_affine8=False)
    mixed_block, mixed_pins = _build_shipping_qwen4_bare_block(502, dtype=mx.bfloat16, down_affine8=True)
    pmt.warmup_lut4_canary(
        dtype=mx.bfloat16, scale_dtype=mx.float16, group_size=32, bits=4,
        experts=256, hidden_size=2048, inter_size=512,
        rows_samples=(256 * 8,), in_sign_dtypes=(mx.int8,),
        out_h32_specs=((True, mx.int8), (False, None)), warm_down=True,
    )

    def _seal(label: str, fn, use_pins: list[mx.array], sample_inputs: list[mx.array]):
        eng = engine_runtime.Engine(label=label)
        site = ReplaySite(label, engine=eng)
        site.pin(use_pins)
        key = (label, *(tuple(a.shape) for a in sample_inputs))
        ticket = None
        for _ in range(8):
            ticket = site.begin(key, list(sample_inputs), quiet=False)
            if ticket.native:
                outs = ticket.outputs
                ticket.finish(outs)
                mx.eval(*outs)
                break
            outs = list(fn(*sample_inputs))
            ticket.finish(outs)
            mx.eval(*outs)
        assert ticket is not None and ticket.native, f"{label} did not seal native: {site.report()}"
        ir = ticket.entry.ir
        return eng, site, key, ir

    # (a) B=6, 8 D=2 live SparseMoeBlock.__call__ -> wide_schedule direct + 2 indirect NAX tiles
    x6 = (mx.random.normal((6, 3, 2048), key=mx.random.key(509)) * 0.2).astype(mx.bfloat16)
    x8 = (mx.random.normal((8, 3, 2048), key=mx.random.key(510)) * 0.2).astype(mx.bfloat16)
    x10 = (mx.random.normal((10, 3, 2048), key=mx.random.key(512)) * 0.2).astype(mx.bfloat16)
    x16 = (mx.random.normal((16, 3, 2048), key=mx.random.key(511)) * 0.2).astype(mx.bfloat16)
    mx.eval(x6, x8, x10, x16)

    def _run_block(blk):
        def _fn(x_in: mx.array) -> list[mx.array]:
            with attention_phase("decode_verify"), compiled_step_body():
                return [blk(x_in)]
        return _fn

    # Pre-warm any unrelated combine canaries outside ReplaySite recording.
    for fn, inp in ((_run_block(block), x8), (_run_block(block), x16), (_run_block(mixed_block), x16)):
        mx.eval(*fn(inp))

    _e6, s6, k6, ir6 = _seal("live_blk_b6", _run_block(block), pins, [x6])
    _e8, s8, k8, ir8 = _seal("live_blk_b8", _run_block(block), pins, [x8])
    for ir_w in (ir6, ir8):
        ind_w = [st for st in ir_w.steps if st.dispatch[0] == "indirect"]
        assert any("mtplx_moe_wide_direct_schedule" in st.kernel_name for st in ir_w.steps)
        assert len(ind_w) == 2
        assert all("mtplx_prefill_moe_tiles_ind64" in st.kernel_name for st in ind_w)
        assert ind_w[0].indirect_grid[0] == ind_w[1].indirect_grid[0]
        assert (ind_w[0].indirect_grid[1], ind_w[1].indirect_grid[1]) == (0, 12)

    # (b) B=10, 16 D=2 live SparseMoeBlock.__call__ -> 1 shared tile_scan + 2 indirect NAX tiles (-21 launches vs BM=64)
    _e10, s10, k10, ir10 = _seal("live_blk_b10", _run_block(block), pins, [x10])
    _e16, s16, k16, ir16 = _seal("live_blk_b16", _run_block(block), pins, [x16])
    for ir_s in (ir10, ir16):
        ind_s = [st for st in ir_s.steps if st.dispatch[0] == "indirect"]
        scan_s = [st for st in ir_s.steps if "mtplx_prefill_moe_tile_scan" in st.kernel_name]
        assert len(scan_s) == 1
        assert len(ind_s) == 2
        assert ind_s[0].indirect_grid[0] == ind_s[1].indirect_grid[0]
        assert (ind_s[0].indirect_grid[1], ind_s[1].indirect_grid[1]) == (0, 12)

    monkeypatch.setenv(pmt.ENV_PLAN, "tm=2,tn=2,rg=2,db=1,tx=32")
    try:
        _eb, _sb, _kb, ir16_base = _seal("live_blk_b16_bm64", _run_block(block), pins, [x16])
    finally:
        monkeypatch.delenv(pmt.ENV_PLAN, raising=False)
    assert len(ir16_base.steps) - len(ir16.steps) >= 20, f"expected >=20 fewer launches ({len(ir16_base.steps)} -> {len(ir16.steps)})"

    # (c) Mixed affine 8b/g64 down layer at B=8, 16: 1 indirect gate_up (offset 0), affine down untouched.
    _em8, sm8, km8, irm8 = _seal("live_mixed_b8", _run_block(mixed_block), mixed_pins, [x8])
    _em, sm, km, irm = _seal("live_mixed_b16", _run_block(mixed_block), mixed_pins, [x16])
    for ir_m in (irm8, irm):
        indm = [st for st in ir_m.steps if st.dispatch[0] == "indirect"]
        assert len(indm) == 1 and indm[0].indirect_grid[1] == 0

    # (d) Dynamic inputs on sealed native tickets: bit-identical to eager across B=6, 8, 10, 16 and mixed.
    for site, key, blk, shape in (
        (s6, k6, block, (6, 3, 2048)),
        (s8, k8, block, (8, 3, 2048)),
        (s10, k10, block, (10, 3, 2048)),
        (s16, k16, block, (16, 3, 2048)),
        (sm8, km8, mixed_block, (8, 3, 2048)),
        (sm, km, mixed_block, (16, 3, 2048)),
    ):
        for seed, scale in ((520, 0.2), (521, 0.4)):
            xd = (mx.random.normal(shape, key=mx.random.key(seed)) * scale).astype(mx.bfloat16)
            mx.eval(xd)
            tk = site.begin(key, [xd], quiet=False)
            assert tk.native
            nat_out = tk.outputs
            tk.finish(nat_out)
            mx.eval(*nat_out)
            with attention_phase("decode_verify"), compiled_step_body():
                ref_out = blk(xd)
            mx.eval(ref_out)
            assert mx.array_equal(nat_out[0].view(mx.uint16), ref_out.view(mx.uint16)).item()

    # (e) Replayed inverse permutation + live tile_count variation (collapse vs uniform) on native ReplaySite.
    sw = block.switch_mlp
    inds_u = mx.array(_make_routing(48, 8, 256, "uniform", seed=530))
    inds_c = mx.array(_make_routing(48, 8, 256, "collapse", seed=531))
    x48 = (mx.random.normal((48, 2048), key=mx.random.key(532)) * 0.2).astype(mx.bfloat16)
    mx.eval(x48, inds_u, inds_c)

    def _run_sorted_with_meta(x_in: mx.array, inds_in: mx.array) -> list[mx.array]:
        with attention_phase("decode_verify"), compiled_step_body():
            tok, rm, ix, inv = msg.sort_rows(x_in, inds_in)
            sched = pmt.direct_tile_schedule_from_sorted(ix, 256, 32, col_gu=16, col_dn=32)
            h = pmt.switch_gate_up(sw, tok, rm, ix, verify_schedule=sched)
            y = pmt.switch_down(sw.down_proj, h, ix, verify_schedule=sched)
            return [y, inv, sched.tile_count]

    _ed, sd, kd, ird = _seal("live_dyn_b16", _run_sorted_with_meta, pins, [x48, inds_u])
    assert len([st for st in ird.steps if st.dispatch[0] == "indirect"]) == 2
    counts_seen = []
    for inds_d in (inds_u, inds_c):
        tk = sd.begin(kd, [x48, inds_d], quiet=False)
        assert tk.native
        nout = tk.outputs
        tk.finish(nout)
        mx.eval(*nout)
        rout = _run_sorted_with_meta(x48, inds_d)
        mx.eval(*rout)
        assert mx.array_equal(nout[0].view(mx.uint16), rout[0].view(mx.uint16)).item()
        assert mx.array_equal(nout[1], rout[1]).item()
        assert mx.array_equal(nout[2], rout[2]).item()
        counts_seen.append(int(nout[2].item()))
    assert counts_seen[0] > counts_seen[1] and counts_seen[1] == 12  # 384 / 32 = 12 tiles collapsed
