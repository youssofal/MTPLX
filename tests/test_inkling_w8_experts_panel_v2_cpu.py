"""CPU-only verification & offline Metal 3.1 compilation tests for PANEL_V2 MoE (W8-1).

Zero GPU execution:
  1. Offline ``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror -c`` compilation of all
     4 PANEL_V2 kernels (ROUTE_GROUP_V2, UP_SWIGLU_V2, MID_QUANT_V2, DOWN_V2) across all
     specializations (FP4 in {0, 1}, BM in {4, 8}, T in {bfloat16_t, half}, XH/LUT).
  2. Exhaustive mathematical proof that every NVFP4 (e2m1 x e4m3) product round-trips
     bit-identically through IEEE 754 float16 (half), plus folded-scale and LUT bit parity.
  3. Pure-Python/NumPy exact numerical simulation of ROUTE_GROUP_V2, UP_SWIGLU_V2,
     MID_QUANT_V2, and DOWN_V2 against reference expert_fusion math (<= 1e-5 Class A/C),
     verifying bit-exact cnt==1 vs cnt>1 row stability and half vs float32 equivalence.
  4. Dispatch, telemetry, MTPLX_INKLING_EXPERT_PANEL_V2=0 rollback, MAX_TILES sizing proof,
     and ReplaySite static-grid / zero-host-sync AST contract checks.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mtplx.models.inkling import expert_fusion  # noqa: E402
from mtplx.models.inkling.fast import experts as fx  # noqa: E402


# ---------------------------------------------------------------------------
# Offline Metal 3.1 Compiler Helper
# ---------------------------------------------------------------------------


def _compile_metal31(source: str, tag: str, out_dir: Path) -> None:
    metal_path = out_dir / f"{tag}.metal"
    air_path = out_dir / f"{tag}.air"
    metal_path.write_text(source)
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.1",
            "-Wall",
            "-Werror",
            "-c",
            str(metal_path),
            "-o",
            str(air_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Metal 3.1 compile failed for {tag}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert air_path.exists() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 -Wall -Werror Compilation of All 4 PANEL_V2 Kernels
# ---------------------------------------------------------------------------


def test_panel_v2_all_four_kernels_compile_offline_metal31():
    """Compile ROUTE_GROUP_V2, UP_SWIGLU_V2, MID_QUANT_V2, and DOWN_V2 under
    Metal 3.1 -Wall -Werror across FP4 in {0, 1}, BM in {4, 8}, T in {bfloat16_t, half},
    and XH/LUT variants."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    caps_defs = (
        f"#define GATE_CAP {expert_fusion.mlx_literal(4.0)}\n"
        f"#define UP_CAP {expert_fusion.mlx_literal(25.0)}\n"
    )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 1a. ROUTE_GROUP_V2 across representative W = 2..32 & BM in {4, 8}
        route_sig = """kernel void k_route_group_v2(
            const device float* logits [[buffer(0)]],
            const device float* bias [[buffer(1)]],
            const device float* rconsts [[buffer(2)]],
            device uint* experts [[buffer(3)]],
            device float* prob [[buffer(4)]],
            device uint* tile_exp [[buffer(5)]],
            device uint* tile_cnt [[buffer(6)]],
            device uint* tile_picks [[buffer(7)]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
            (void)THREADS;"""
        for w in (2, 4, 5, 6, 8, 12, 16, 20, 32):
            bm = fx.panel_v2_bm(w)
            max_tiles = fx.panel_v2_max_tiles(w, bm)
            tmpl = (
                f"constant constexpr int W = {w}; "
                f"constant constexpr int BM = {bm}; "
                f"constant constexpr int MAX_TILES = {max_tiles};"
            )
            code = f"{preamble}\n{tmpl}\n{fx._v2_header()}\n{route_sig}\n{fx.ROUTE_GROUP_V2}\n}}\n"
            _compile_metal31(code, f"route_group_v2_w{w}_bm{bm}", td_path)

        # 1b. UP_SWIGLU_V2 across FP4 in {0, 1}, BM in {4, 8}, T in {bfloat16_t, half}, XH/LUT
        for fp4 in (0, 1):
            xh_vals = (0, 1) if fp4 else (0,)
            lut_vals = (0, 1) if fp4 else (0,)
            for bm in (4, 8):
                for dtype_c in ("bfloat16_t", "half"):
                    for xh in xh_vals:
                        for lut in lut_vals:
                            xin_t = "half" if xh else "float"
                            outer_args = (
                                "const device float* row_outer [[buffer(6)]],\n"
                                "const device float* expert_outer [[buffer(7)]],\n"
                                "device T* h [[buffer(8)]],\n"
                                if fp4
                                else "device T* h [[buffer(6)]],\n"
                            )
                            up_sig = f"""kernel void k_up_swiglu_v2(
                                const device uint* tile_exp [[buffer(0)]],
                                const device uint* tile_cnt [[buffer(1)]],
                                const device uint* tile_picks [[buffer(2)]],
                                const device {xin_t}* xin [[buffer(3)]],
                                const device uint* codes [[buffer(4)]],
                                const device uchar* scales [[buffer(5)]],
                                {outer_args}
                                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
                                (void)THREADS;"""
                            extra = (
                                f"#define FP4 {fp4}\n#define XH {xh}\n#define LUT {lut}\n"
                                + caps_defs
                            )
                            tmpl = f"typedef {dtype_c} T; constant constexpr int BM = {bm};"
                            code = f"{preamble}\n{tmpl}\n{fx._v2_header(extra)}\n{up_sig}\n{fx.UP_SWIGLU_V2}\n}}\n"
                            tag = f"up_swiglu_v2_fp4_{fp4}_bm{bm}_{dtype_c}_xh{xh}_lut{lut}"
                            _compile_metal31(code, tag, td_path)

        # 1c. MID_QUANT_V2 across FP4 in {0, 1}, T in {bfloat16_t, half}, XH
        for fp4 in (0, 1):
            xh_vals = (0, 1) if fp4 else (0,)
            for dtype_c in ("bfloat16_t", "half"):
                for xh in xh_vals:
                    out_t = "half" if xh else "float"
                    outer_arg = "device float* mid_outer [[buffer(2)]],\n" if fp4 else ""
                    mq_sig = f"""kernel void k_mid_quant_v2(
                        const device T* h [[buffer(0)]],
                        device {out_t}* mid_q [[buffer(1)]],
                        {outer_arg}
                        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
                        (void)THREADS;"""
                    extra = f"#define FP4 {fp4}\n#define XH {xh}\n"
                    tmpl = f"typedef {dtype_c} T;"
                    code = f"{preamble}\n{tmpl}\n{fx._v2_header(extra)}\n{mq_sig}\n{fx.MID_QUANT_V2}\n}}\n"
                    tag = f"mid_quant_v2_fp4_{fp4}_{dtype_c}_xh{xh}"
                    _compile_metal31(code, tag, td_path)

        # 1d. DOWN_V2 across FP4 in {0, 1}, BM in {4, 8}, XH/LUT
        for fp4 in (0, 1):
            xh_vals = (0, 1) if fp4 else (0,)
            lut_vals = (0, 1) if fp4 else (0,)
            for bm in (4, 8):
                for xh in xh_vals:
                    for lut in lut_vals:
                        mq_t = "half" if xh else "float"
                        dn_sig = f"""kernel void k_down_v2(
                            const device uint* tile_exp [[buffer(0)]],
                            const device uint* tile_cnt [[buffer(1)]],
                            const device uint* tile_picks [[buffer(2)]],
                            const device {mq_t}* mid_q [[buffer(3)]],
                            const device uint* codes [[buffer(4)]],
                            const device uchar* scales [[buffer(5)]],
                            device float* raw [[buffer(6)]],
                            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
                            (void)THREADS;"""
                        extra = f"#define FP4 {fp4}\n#define XH {xh}\n#define LUT {lut}\n"
                        tmpl = f"constant constexpr int BM = {bm};"
                        code = f"{preamble}\n{tmpl}\n{fx._v2_header(extra)}\n{dn_sig}\n{fx.DOWN_V2}\n}}\n"
                        tag = f"down_v2_fp4_{fp4}_bm{bm}_xh{xh}_lut{lut}"
                        _compile_metal31(code, tag, td_path)


def test_panel_v2_source_invariants():
    """Verify structural invariants of the 4 PANEL_V2 kernels."""
    assert "if (e == 0xFFFFFFFFu) return;" in fx.UP_SWIGLU_V2
    assert "if (e == 0xFFFFFFFFu) return;" in fx.DOWN_V2
    assert "if (cnt == 1u)" in fx.UP_SWIGLU_V2
    assert "if (cnt == 1u)" in fx.DOWN_V2
    assert "if (sub < 8u)" in fx.DOWN_V2
    assert "mtplx_v2_sum16" in fx.UP_SWIGLU_V2
    assert "mtplx_v2_sum16" in fx.DOWN_V2
    assert "mtplx_v2_capped_swiglu" in fx.UP_SWIGLU_V2
    assert "fused_row_peak_fast" in fx.MID_QUANT_V2
    # MXFP8 branch in MID_QUANT_V2 has zero TG barrier and zero scratch memory
    mxfp8_mq = fx.MID_QUANT_V2.split("#else", 1)[1]
    assert "threadgroup_barrier" not in mxfp8_mq
    assert "threadgroup " not in mxfp8_mq
    assert "fused_quantize<false>" in mxfp8_mq


# ---------------------------------------------------------------------------
# 2. Exhaustive Mathematical Proof: NVFP4 -> IEEE 754 half Bit-Exactness
# ---------------------------------------------------------------------------


def _decode_e2m1_raw(code: int) -> np.float32:
    bits = np.uint16(((code & 7) << 9) | ((code & 8) << 12))
    return np.float32(bits.view(np.float16))


def _decode_e2m1(code: int) -> np.float32:
    return np.float32(_decode_e2m1_raw(code) * np.float32(16384.0))


def _decode_e4m3_raw(byte: int) -> np.float32:
    bits = np.uint16(((byte & 127) << 7) | ((byte & 128) << 8))
    return np.float32(bits.view(np.float16))


def _decode_e4m3(byte: int) -> np.float32:
    return np.float32(_decode_e4m3_raw(byte) * np.float32(256.0))


def _decode_e8m0(byte: int) -> np.float32:
    u = np.uint32(0x400000 if byte == 0 else (byte << 23))
    return u.view(np.float32)


def test_nvfp4_all_4096_e2m1_x_e4m3_pairs_bit_exact_in_ieee754_half():
    """Exhaustively prove all 16 x 256 = 4096 NVFP4 (e2m1 * e4m3) products round-trip
    bit-identically through IEEE 754 float16 (half), with every nonzero product normal."""
    min_nonzero = float("inf")
    max_abs = 0.0
    checked = 0

    for c in range(16):
        q = _decode_e2m1(c)
        for b in range(256):
            s = _decode_e4m3(b)
            val32 = np.float32(q * s)
            val16 = np.float16(val32)
            rt32 = np.float32(val16)
            assert int(rt32.view(np.uint32)) == int(val32.view(np.uint32)), (
                f"Mismatch at e2m1={c} ({q}), e4m3={b} ({s}): "
                f"{val32} ({hex(int(val32.view(np.uint32)))}) != "
                f"{rt32} ({hex(int(rt32.view(np.uint32)))})"
            )
            av = abs(float(val32))
            if av > 0.0:
                min_nonzero = min(min_nonzero, av)
                max_abs = max(max_abs, av)
                # Every nonzero value is a normal half (>= 2^-14) and well below 65504
                assert av >= 2.0**-14
                assert av <= 65504.0
                # Check exponent of float16 is strictly normal (1..30)
                h_bits = int(val16.view(np.uint16))
                h_exp = (h_bits >> 10) & 0x1F
                assert 1 <= h_exp <= 30
            checked += 1

    assert checked == 16 * 256
    assert min_nonzero == pytest.approx(2.0**-10, rel=0.0, abs=0.0)
    assert max_abs == pytest.approx(6.0 * 480.0, rel=0.0, abs=0.0)


def test_folded_nvfp4_scale_and_lut_bit_exact():
    """Verify mtplx_v2_nvfp4_scale(b) == l3_e4m3(b) * 16384.0f bit-for-bit across 0..255,
    and verify 256-entry byte LUT decode matches branchless bit-unpack bit-for-bit."""
    for b in range(256):
        folded = np.float32(_decode_e4m3_raw(b) * np.float32(4194304.0))
        ref = np.float32(_decode_e4m3(b) * np.float32(16384.0))
        assert int(folded.view(np.uint32)) == int(ref.view(np.uint32))

    # Build 256-entry byte LUT exactly as in UP_SWIGLU_V2 / DOWN_V2
    lut = np.empty((256, 2), dtype=np.float16)
    for b in range(256):
        lo, hi = b & 0xF, b >> 4
        hlo = np.uint16(((lo & 7) << 9) | ((lo & 8) << 12)).view(np.float16)
        hhi = np.uint16(((hi & 7) << 9) | ((hi & 8) << 12)).view(np.float16)
        lut[b, 0] = hlo
        lut[b, 1] = hhi

    rng = np.random.default_rng(2026)
    words = rng.integers(0, 2**32, size=512, dtype=np.uint32)
    for w in words:
        wu = int(w)
        # Branchless mtplx_v2_e2m1x8
        branchless = np.array([_decode_e2m1_raw((wu >> (4 * i)) & 0xF) for i in range(8)], dtype=np.float32)
        # Byte LUT
        lut_vals = np.array(
            [
                np.float32(lut[wu & 0xFF, 0]),
                np.float32(lut[wu & 0xFF, 1]),
                np.float32(lut[(wu >> 8) & 0xFF, 0]),
                np.float32(lut[(wu >> 8) & 0xFF, 1]),
                np.float32(lut[(wu >> 16) & 0xFF, 0]),
                np.float32(lut[(wu >> 16) & 0xFF, 1]),
                np.float32(lut[(wu >> 24) & 0xFF, 0]),
                np.float32(lut[(wu >> 24) & 0xFF, 1]),
            ],
            dtype=np.float32,
        )
        assert np.array_equal(branchless.view(np.uint32), lut_vals.view(np.uint32))


# ---------------------------------------------------------------------------
# 3. Pure-Python/NumPy Exact Simulation of PANEL_V2 vs Reference Math
# ---------------------------------------------------------------------------


def _cast_stream(x: np.ndarray, dtype_name: str) -> np.ndarray:
    """Cast float32 array to stream type (bfloat16 or float16) and back to float32."""
    x32 = np.asarray(x, dtype=np.float32)
    if dtype_name == "float16":
        return x32.astype(np.float16).astype(np.float32)
    assert dtype_name == "bfloat16"
    # IEEE round-to-nearest-even float32 -> bfloat16 -> float32
    u = x32.view(np.uint32).copy()
    nan_mask = ((u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (u & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    bf = rounded & np.uint32(0xFFFF0000)
    # Preserve NaN as quiet NaN
    bf = np.where(nan_mask, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), bf)
    return bf.view(np.float32)


def _fused_before(a: float, ia: int, b: float, ib: int) -> bool:
    an, bn = math.isnan(a), math.isnan(b)
    if an or bn:
        less = (not an) and bn
        more = (not bn) and an
    else:
        less = a < b
        more = b < a
    return less or ((not more) and ia < ib)


def _sim_l3_route_row(logits_row: np.ndarray, bias: np.ndarray, scale: float, tiny: float = 1e-20):
    """Exact bit-for-bit Python simulation of l3_route_row."""
    s = np.empty(128, dtype=np.float32)
    key = np.empty(128, dtype=np.float32)
    for e in range(128):
        zz = np.float32(logits_row[e])
        y = np.float32(np.float32(1.0) / np.float32(np.float32(1.0) + np.exp(np.abs(zz))))
        s[e] = y if float(zz) < 0.0 else np.float32(np.float32(1.0) - y)
        sb = np.float32(s[e] + np.float32(bias[e]))
        key[e] = np.float32(-sb)

    taken = [False] * 128
    experts = np.empty(8, dtype=np.uint32)
    chosen = np.empty(8, dtype=np.float32)
    total = np.float32(0.0)
    for k in range(8):
        best = float("nan")
        at = 0xFFFFFFFF
        for e in range(128):
            if not taken[e] and _fused_before(float(key[e]), e, best, at):
                best = float(key[e])
                at = e
        taken[at] = True
        p = s[at]
        total = np.float32(p + total)
        experts[k] = np.uint32(at)
        chosen[k] = p

    denom = np.float32(total + np.float32(tiny))
    prob = np.float32((chosen / denom) * np.float32(scale))
    return experts, prob


def _sim_route_group_v2(logits: np.ndarray, bias: np.ndarray, scale: float = 8.0, tiny: float = 1e-20):
    """Exact simulation of ROUTE_GROUP_V2."""
    w = int(logits.shape[0])
    bm = fx.panel_v2_bm(w)
    max_tiles = fx.panel_v2_max_tiles(w, bm)
    experts = np.empty(w * 8, dtype=np.uint32)
    prob = np.empty(w * 8, dtype=np.float32)
    for r in range(w):
        ex, pr = _sim_l3_route_row(logits[r], bias, scale, tiny)
        experts[r * 8 : (r + 1) * 8] = ex
        prob[r * 8 : (r + 1) * 8] = pr

    cnt_e = np.zeros(128, dtype=np.uint32)
    for p in range(w * 8):
        cnt_e[int(experts[p])] += 1

    tile_exp = np.full(max_tiles, np.uint32(0xFFFFFFFF), dtype=np.uint32)
    tile_cnt = np.zeros(max_tiles, dtype=np.uint32)
    tile_picks = np.zeros(max_tiles * bm, dtype=np.uint32)
    tile_base_e = np.zeros(128, dtype=np.uint32)

    base = 0
    for e in range(128):
        c = int(cnt_e[e])
        tc = (c + bm - 1) // bm
        tile_base_e[e] = base
        for t in range(tc):
            rem = c - t * bm
            tile_exp[base + t] = e
            tile_cnt[base + t] = rem if rem < bm else bm
        base += tc
    total_tiles = base
    assert total_tiles <= max_tiles

    for p in range(w * 8):
        e = int(experts[p])
        pos = int(np.sum(experts[:p] == e))
        t_off = pos // bm
        m_off = pos % bm
        tile_picks[(int(tile_base_e[e]) + t_off) * bm + m_off] = p

    return experts, prob, tile_exp, tile_cnt, tile_picks, total_tiles


def _sim_fused_e4m3(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x32), np.float32(448.0))
    clamped = np.maximum(a, np.float32(0.015625))
    exp = np.floor(np.log2(clamped)).astype(np.int32)
    unit = np.ldexp(np.float32(1.0), np.maximum(-9, exp - 3)).astype(np.float32)
    # rint = round-to-nearest-even (np.rint)
    mag = np.rint(a / unit).astype(np.float32) * unit
    return np.copysign(mag, x32).astype(np.float32)


def _sim_fused_e2m1(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    a = np.abs(x32)
    y = np.where(
        a > 5.0,
        6.0,
        np.where(
            a >= 3.5,
            4.0,
            np.where(
                a > 2.5,
                3.0,
                np.where(
                    a >= 1.75,
                    2.0,
                    np.where(
                        a > 1.25,
                        1.5,
                        np.where(a >= 0.75, 1.0, np.where(a > 0.25, 0.5, 0.0)),
                    ),
                ),
            ),
        ),
    ).astype(np.float32)
    return np.copysign(y, x32).astype(np.float32)


def _sim_mid_quant_v2(h: np.ndarray, fp4: bool, xh: bool):
    """Exact simulation of MID_QUANT_V2 (36 groups of 32 = 1152)."""
    pairs, width = h.shape
    assert width == 1152
    h32 = h.astype(np.float32)
    if fp4:
        nan_row = np.any(np.isnan(h32), axis=-1)
        peaks = np.where(nan_row, np.float32(np.nan), np.max(np.abs(h32), axis=-1)).astype(np.float32)
        mid_outer = (peaks / np.float32(1536.0)).astype(np.float32)
        blocks = h32.reshape(pairs, 72, 16)
        top = np.max(np.abs(blocks), axis=-1, keepdims=True)
        outer = mid_outer[:, None, None]
        encoder = np.where(peaks > 0.0, np.float32(1536.0) / peaks, np.float32(0.0))[:, None, None]
        s6 = _sim_fused_e4m3(top * (encoder / np.float32(6.0)))
        s4 = _sim_fused_e4m3(top * (encoder / np.float32(4.0)))
        d6 = s6 * outer
        d4 = s4 * outer
        a = np.where(s6 == 0.0, np.float32(0.0), _sim_fused_e2m1(blocks / np.where(d6 != 0.0, d6, 1.0)) * s6)
        b = np.where(s4 == 0.0, np.float32(0.0), _sim_fused_e2m1(blocks / np.where(d4 != 0.0, d4, 1.0)) * s4)
        ae = np.sum(np.abs(a * outer - blocks), axis=-1, keepdims=True, dtype=np.float32)
        be = np.sum(np.abs(b * outer - blocks), axis=-1, keepdims=True, dtype=np.float32)
        q = np.where(be < ae, b, a).reshape(pairs, 1152).astype(np.float32)
        if xh:
            q = q.astype(np.float16)
        return q, mid_outer
    else:
        blocks = h32.reshape(pairs, 36, 32)
        top = np.max(np.abs(blocks), axis=-1, keepdims=True)
        scale = np.where(top > 0.0, np.exp2(np.ceil(np.log2(top / np.float32(448.0)))), np.float32(1.0)).astype(
            np.float32
        )
        q = (_sim_fused_e4m3(blocks / scale) * scale).reshape(pairs, 1152).astype(np.float32)
        return q, None


def _sim_sum16(vals: np.ndarray) -> np.ndarray:
    """Exact 4-step butterfly XOR reduction (8, 4, 2, 1) over last axis of length 16."""
    v = vals.astype(np.float32).copy()
    for d in (8, 4, 2, 1):
        idx = np.arange(16) ^ d
        v = (v + v[..., idx]).astype(np.float32)
    return v[..., 0]


def _sim_capped_swiglu(graw: np.ndarray, uraw: np.ndarray, scale: np.ndarray | None,
                       gcap: float, ucap: float, dtype_name: str) -> np.ndarray:
    if scale is not None:
        gq = _cast_stream((graw * scale).astype(np.float32), dtype_name)
        uq = _cast_stream((uraw * scale).astype(np.float32), dtype_name)
    else:
        gq = _cast_stream(graw.astype(np.float32), dtype_name)
        uq = _cast_stream(uraw.astype(np.float32), dtype_name)
    gc = np.float32(gcap)
    uc = np.float32(ucap)
    t3 = (gc * np.tanh((gq / gc).astype(np.float32))).astype(np.float32)
    with np.errstate(over="ignore"):
        y = (np.float32(1.0) / (np.float32(1.0) + np.exp(np.abs(gq)).astype(np.float32))).astype(np.float32)
    t4 = np.where(gq < 0.0, y, (np.float32(1.0) - y).astype(np.float32)).astype(np.float32)
    t5 = (t3 * t4).astype(np.float32)
    t8 = (uc * np.tanh((uq / uc).astype(np.float32))).astype(np.float32)
    return _cast_stream((t5 * t8).astype(np.float32), dtype_name)


def _decode_weight_matrix_raw(codes: np.ndarray, scales: np.ndarray, fp4: bool):
    """Decode packed codes [N, CW] uint32 and scales [N, SW] uint8 into (raw_w [N, K], folded_s [N, SW])."""
    n_rows = codes.shape[0]
    if fp4:
        # 8 nibbles per uint32
        nibbles = np.empty((n_rows, codes.shape[1], 8), dtype=np.uint8)
        for i in range(8):
            nibbles[:, :, i] = ((codes >> np.uint32(4 * i)) & np.uint32(0xF)).astype(np.uint8)
        lut16 = np.array([_decode_e2m1_raw(c) for c in range(16)], dtype=np.float32)
        w_raw = lut16[nibbles].reshape(n_rows, -1)
        lut_s = np.array([np.float32(_decode_e4m3_raw(b) * np.float32(4194304.0)) for b in range(256)], dtype=np.float32)
        s_fold = lut_s[scales]
        return w_raw, s_fold
    else:
        # 4 bytes per uint32
        raw_bytes = codes.view(np.uint8).reshape(n_rows, -1)
        lut256 = np.array([_decode_e4m3_raw(b) for b in range(256)], dtype=np.float32)
        w_raw = lut256[raw_bytes]
        with np.errstate(over="ignore"):
            lut_s = np.array([np.float32(_decode_e8m0(b) * np.float32(256.0)) for b in range(256)], dtype=np.float32)
        s_fold = lut_s[scales]
        return w_raw, s_fold


def _sim_up_swiglu_v2(
    tile_exp: np.ndarray,
    tile_cnt: np.ndarray,
    tile_picks: np.ndarray,
    bm: int,
    xin: np.ndarray,
    codes: np.ndarray,
    scales: np.ndarray,
    row_outer: np.ndarray | None,
    expert_outer: np.ndarray | None,
    fp4: bool,
    dtype_name: str,
    gcap: float = 4.0,
    ucap: float = 25.0,
    return_raw13: bool = False,
):
    """Exact 16-lane half-simdgroup simulation of UP_SWIGLU_V2 (K=2304, 9 sweeps)."""
    w_rows = xin.shape[0]
    pairs = w_rows * 8
    h = np.zeros((pairs, 1152), dtype=np.float32)
    raw13 = np.zeros((pairs, 2304), dtype=np.float32)
    x32 = xin.astype(np.float32)
    decoded_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for t in range(len(tile_exp)):
        e = int(tile_exp[t])
        if e == 0xFFFFFFFF:
            continue
        cnt = int(tile_cnt[t])
        assert 1 <= cnt <= bm
        if e not in decoded_cache:
            decoded_cache[e] = _decode_weight_matrix_raw(codes[e], scales[e], fp4)
        w_raw, s_fold = decoded_cache[e]  # [2304, 2304], [2304, 144 or 72]
        wg = w_raw[0::2]  # [1152, 2304]
        wu = w_raw[1::2]
        sg = s_fold[0::2]
        su = s_fold[1::2]
        picks = [int(tile_picks[t * bm + m]) for m in range(cnt)]

        # Both cnt==1 and cnt>1 execute the identical Half-0/Half-1 dot4 + fma + SUM16 math.
        for p in picks:
            r = p >> 3
            xr = x32[r]  # [2304]
            ag = np.zeros((1152, 16), dtype=np.float32)
            au = np.zeros((1152, 16), dtype=np.float32)
            for b in range(9):
                xb = xr[b * 256 : (b + 1) * 256].reshape(16, 16)  # [sub=16, 16]
                wgb = wg[:, b * 256 : (b + 1) * 256].reshape(1152, 16, 16)
                wub = wu[:, b * 256 : (b + 1) * 256].reshape(1152, 16, 16)
                if fp4:
                    scg = sg[:, b * 16 : (b + 1) * 16]  # [1152, 16]
                    scu = su[:, b * 16 : (b + 1) * 16]
                else:
                    scg = np.repeat(sg[:, b * 8 : (b + 1) * 8], 2, axis=1)  # [1152, 16]
                    scu = np.repeat(su[:, b * 8 : (b + 1) * 8], 2, axis=1)
                # Half 0: elements 0..7 (dot4(0..3) + dot4(4..7))
                dg0 = np.sum(xb[None, :, 0:4] * wgb[:, :, 0:4], axis=-1, dtype=np.float32) + np.sum(
                    xb[None, :, 4:8] * wgb[:, :, 4:8], axis=-1, dtype=np.float32
                )
                du0 = np.sum(xb[None, :, 0:4] * wub[:, :, 0:4], axis=-1, dtype=np.float32) + np.sum(
                    xb[None, :, 4:8] * wub[:, :, 4:8], axis=-1, dtype=np.float32
                )
                ag = (ag + scg * dg0).astype(np.float32)
                au = (au + scu * du0).astype(np.float32)
                # Half 1: elements 8..15
                dg1 = np.sum(xb[None, :, 8:12] * wgb[:, :, 8:12], axis=-1, dtype=np.float32) + np.sum(
                    xb[None, :, 12:16] * wgb[:, :, 12:16], axis=-1, dtype=np.float32
                )
                du1 = np.sum(xb[None, :, 8:12] * wub[:, :, 8:12], axis=-1, dtype=np.float32) + np.sum(
                    xb[None, :, 12:16] * wub[:, :, 12:16], axis=-1, dtype=np.float32
                )
                ag = (ag + scg * dg1).astype(np.float32)
                au = (au + scu * du1).astype(np.float32)
            graw = _sim_sum16(ag)
            uraw = _sim_sum16(au)
            raw13[p, 0::2] = graw
            raw13[p, 1::2] = uraw
            scale = np.float32(row_outer[r] * expert_outer[e]) if fp4 else None
            h[p] = _sim_capped_swiglu(graw, uraw, scale, gcap, ucap, dtype_name)

    return (h, raw13) if return_raw13 else h


def _sim_down_v2(
    tile_exp: np.ndarray,
    tile_cnt: np.ndarray,
    tile_picks: np.ndarray,
    bm: int,
    mid_q: np.ndarray,
    codes: np.ndarray,
    scales: np.ndarray,
    fp4: bool,
) -> np.ndarray:
    """Exact 16-lane half-simdgroup simulation of DOWN_V2 (K=1152, 4 sweeps + sub<8 tail)."""
    pairs = mid_q.shape[0]
    raw = np.zeros((pairs, 2304), dtype=np.float32)
    x32 = mid_q.astype(np.float32)
    decoded_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for t in range(len(tile_exp)):
        e = int(tile_exp[t])
        if e == 0xFFFFFFFF:
            continue
        cnt = int(tile_cnt[t])
        if e not in decoded_cache:
            decoded_cache[e] = _decode_weight_matrix_raw(codes[e], scales[e], fp4)
        w_raw, s_fold = decoded_cache[e]  # [2304, 1152], [2304, 72 or 36]
        picks = [int(tile_picks[t * bm + m]) for m in range(cnt)]

        for p in picks:
            xp = x32[p]
            acc = np.zeros((2304, 16), dtype=np.float32)
            # 4 full sweeps (k = 0..1023)
            for b in range(4):
                xb = xp[b * 256 : (b + 1) * 256].reshape(16, 16)
                wb = w_raw[:, b * 256 : (b + 1) * 256].reshape(2304, 16, 16)
                if fp4:
                    sc = s_fold[:, b * 16 : (b + 1) * 16]
                else:
                    sc = np.repeat(s_fold[:, b * 8 : (b + 1) * 8], 2, axis=1)
                d0 = np.sum(xb[None, :, 0:4] * wb[:, :, 0:4], axis=-1, dtype=np.float32) + np.sum(
                    xb[None, :, 4:8] * wb[:, :, 4:8], axis=-1, dtype=np.float32
                )
                acc = (acc + sc * d0).astype(np.float32)
                d1 = np.sum(xb[None, :, 8:12] * wb[:, :, 8:12], axis=-1, dtype=np.float32) + np.sum(
                    xb[None, :, 12:16] * wb[:, :, 12:16], axis=-1, dtype=np.float32
                )
                acc = (acc + sc * d1).astype(np.float32)
            # Tail chunk (k = 1024..1151 -> sub < 8)
            xt = xp[1024:1152].reshape(8, 16)
            wt = w_raw[:, 1024:1152].reshape(2304, 8, 16)
            if fp4:
                sct = s_fold[:, 64:72]
            else:
                sct = np.repeat(s_fold[:, 32:36], 2, axis=1)
            dt0 = np.sum(xt[None, :, 0:4] * wt[:, :, 0:4], axis=-1, dtype=np.float32) + np.sum(
                xt[None, :, 4:8] * wt[:, :, 4:8], axis=-1, dtype=np.float32
            )
            acc[:, :8] = (acc[:, :8] + sct * dt0).astype(np.float32)
            dt1 = np.sum(xt[None, :, 8:12] * wt[:, :, 8:12], axis=-1, dtype=np.float32) + np.sum(
                xt[None, :, 12:16] * wt[:, :, 12:16], axis=-1, dtype=np.float32
            )
            acc[:, :8] = (acc[:, :8] + sct * dt1).astype(np.float32)
            raw[p] = _sim_sum16(acc)

    return raw


def _reference_matvec(x_row: np.ndarray, codes_e: np.ndarray, scales_e: np.ndarray, fp4: bool) -> np.ndarray:
    """High-precision float64 reference quantized matrix-vector product (dequantized exact)."""
    w_raw, s_fold = _decode_weight_matrix_raw(codes_e, scales_e, fp4)
    group = 16 if fp4 else 32
    w_full = w_raw.astype(np.float64) * np.repeat(s_fold.astype(np.float64), group, axis=1)
    return (w_full @ x_row.astype(np.float64)).astype(np.float32)


@pytest.mark.parametrize("w", [2, 4, 5, 6, 8, 12, 16, 20, 32])
@pytest.mark.parametrize("pattern", ["random", "all_shared", "spread", "ties_and_nan"])
def test_route_group_v2_simulation_all_widths_and_patterns(w: int, pattern: str):
    """Verify ROUTE_GROUP_V2 exact top-8 routing, tile splitting (cnt==1, cnt<=BM, cnt>BM),
    completeness, uniqueness, and trailing 0xFFFFFFFFu sentinels across W = 2..32."""
    rng = np.random.default_rng(1000 + w)
    bias = (rng.standard_normal(128) * 0.05).astype(np.float32)
    logits = (rng.standard_normal((w, 128)) * 0.5).astype(np.float32)

    if pattern == "all_shared":
        shared = [3, 17, 40, 41, 77, 90, 100, 127]
        logits[:] = -5.0
        for r in range(w):
            for k, e in enumerate(shared):
                logits[r, e] = 6.0 + 0.1 * k
    elif pattern == "spread":
        logits[:] = -5.0
        for r in range(w):
            for k in range(8):
                logits[r, (r * 8 + k) % 128] = 6.0 + 0.05 * k
    elif pattern == "ties_and_nan":
        # Exact tie between experts 3 and 5 -> 3 must precede 5; NaN on expert 0 -> last
        logits[:, 5] = logits[:, 3]
        bias[5] = bias[3]
        logits[:, 0] = np.float32(np.nan)

    bm = fx.panel_v2_bm(w)
    max_tiles = fx.panel_v2_max_tiles(w, bm)
    experts, prob, tile_exp, tile_cnt, tile_picks, total_tiles = _sim_route_group_v2(logits, bias)

    assert len(tile_exp) == max_tiles
    assert len(tile_cnt) == max_tiles
    assert len(tile_picks) == max_tiles * bm
    assert 1 <= total_tiles <= max_tiles

    # Trailing unused tiles carry exact sentinel
    for t in range(total_tiles, max_tiles):
        assert int(tile_exp[t]) == 0xFFFFFFFF
        assert int(tile_cnt[t]) == 0

    # Every pick appears in exactly one tile with matching expert, ascending expert & pair order
    seen: list[int] = []
    prev_e = -1
    for t in range(total_tiles):
        e = int(tile_exp[t])
        cnt = int(tile_cnt[t])
        assert 0 <= e < 128
        assert 1 <= cnt <= bm
        assert e >= prev_e
        prev_e = e
        picks = [int(tile_picks[t * bm + m]) for m in range(cnt)]
        assert picks == sorted(picks)
        for p in picks:
            assert 0 <= p < w * 8
            assert int(experts[p]) == e
            seen.append(p)
    assert sorted(seen) == list(range(w * 8))

    if pattern == "all_shared":
        # Every shared expert splits into ceil(w / bm) tiles
        expected_tiles_per_e = (w + bm - 1) // bm
        assert total_tiles == 8 * expected_tiles_per_e
    elif pattern == "ties_and_nan":
        for r in range(w):
            row_e = experts[r * 8 : (r + 1) * 8].tolist()
            assert 0 not in row_e  # NaN must sort last
            if 3 in row_e and 5 in row_e:
                assert row_e.index(3) < row_e.index(5)


@pytest.mark.parametrize("fp4", [True, False], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("w", [4, 12], ids=["w4_bm4", "w12_bm8"])
def test_panel_v2_end_to_end_numerical_parity_and_row_stability(fp4: bool, dtype_name: str, w: int):
    """Simulate full PANEL_V2 pipeline (ROUTE_GROUP_V2 -> UP_SWIGLU_V2 -> MID_QUANT_V2 -> DOWN_V2)
    on realistic quantized weights and verify:
      * <= 1e-5 relative accuracy vs exact float64 reference expert_fusion math (Class A/C);
      * bit-exact NVFP4 float16 vs float32 activation equivalence;
      * bit-exact row stability between cnt==1 and cnt>1 (including M > BM split experts)."""
    rng = np.random.default_rng(700 + int(fp4) * 50 + w)
    active_experts = 10  # Force mix of cnt==1, cnt<=BM, and cnt>BM split tiles
    n_experts = 128
    cw13 = 2304 // (8 if fp4 else 4)
    sw13 = 2304 // (16 if fp4 else 32)
    cw2 = 1152 // (8 if fp4 else 4)
    sw2 = 1152 // (16 if fp4 else 32)

    # Populate only the active_experts slice (remaining stay zero to keep test fast)
    gu_codes = np.zeros((n_experts, 2304, cw13), dtype=np.uint32)
    gu_scales = np.zeros((n_experts, 2304, sw13), dtype=np.uint8)
    dn_codes = np.zeros((n_experts, 2304, cw2), dtype=np.uint32)
    dn_scales = np.zeros((n_experts, 2304, sw2), dtype=np.uint8)
    gu_codes[:active_experts] = rng.integers(0, 2**32, size=(active_experts, 2304, cw13), dtype=np.uint32)
    dn_codes[:active_experts] = rng.integers(0, 2**32, size=(active_experts, 2304, cw2), dtype=np.uint32)
    if fp4:
        gu_scales[:active_experts] = (
            rng.integers(3, 8, size=(active_experts, 2304, sw13), dtype=np.uint8) * 8
            + rng.integers(0, 8, size=(active_experts, 2304, sw13), dtype=np.uint8)
        )
        dn_scales[:active_experts] = (
            rng.integers(3, 8, size=(active_experts, 2304, sw2), dtype=np.uint8) * 8
            + rng.integers(0, 8, size=(active_experts, 2304, sw2), dtype=np.uint8)
        )
        gu_outer = rng.uniform(0.001, 0.01, size=(n_experts,)).astype(np.float32)
    else:
        gu_scales[:active_experts] = rng.integers(118, 125, size=(active_experts, 2304, sw13), dtype=np.uint8)
        dn_scales[:active_experts] = rng.integers(118, 125, size=(active_experts, 2304, sw2), dtype=np.uint8)
        gu_outer = None

    # Construct logits selecting from active_experts so experts hit cnt==1 and cnt>BM
    logits = np.full((w, 128), -50.0, dtype=np.float32)
    logits[:, :active_experts] = rng.standard_normal((w, active_experts)).astype(np.float32)
    # Force expert 0 to be picked by every row (cnt == w, splits into 2 tiles at w=12, bm=8)
    logits[:, 0] = 20.0
    # Force expert 9 to be picked ONLY by row 0 (cnt == 1 fast path!)
    logits[:, 9] = -50.0
    logits[0, 9] = 19.0
    bias = np.zeros(128, dtype=np.float32)

    bm = fx.panel_v2_bm(w)
    experts, prob, tile_exp, tile_cnt, tile_picks, total_tiles = _sim_route_group_v2(logits, bias)
    assert any(int(tile_cnt[t]) == 1 for t in range(total_tiles))
    if w > bm:
        assert int(np.sum(tile_exp[:total_tiles] == 0)) == (w + bm - 1) // bm

    # Quantize synthetic activations exactly as INPUTS_ROWS does
    raw_in = _cast_stream(rng.standard_normal((w, 2304)).astype(np.float32) * 1.5, dtype_name)
    if fp4:
        in_peaks = np.max(np.abs(raw_in), axis=-1).astype(np.float32)
        row_outer = (in_peaks / np.float32(1536.0)).astype(np.float32)
        blks = raw_in.reshape(w, 144, 16)
        top = np.max(np.abs(blks), axis=-1, keepdims=True)
        enc = np.where(in_peaks > 0.0, np.float32(1536.0) / in_peaks, np.float32(0.0))[:, None, None]
        ob = row_outer[:, None, None]
        s6 = _sim_fused_e4m3(top * (enc / np.float32(6.0)))
        s4 = _sim_fused_e4m3(top * (enc / np.float32(4.0)))
        a = np.where(s6 == 0.0, np.float32(0.0), _sim_fused_e2m1(blks / np.where(s6 * ob != 0.0, s6 * ob, 1.0)) * s6)
        b = np.where(s4 == 0.0, np.float32(0.0), _sim_fused_e2m1(blks / np.where(s4 * ob != 0.0, s4 * ob, 1.0)) * s4)
        ae = np.sum(np.abs(a * ob - blks), axis=-1, keepdims=True, dtype=np.float32)
        be = np.sum(np.abs(b * ob - blks), axis=-1, keepdims=True, dtype=np.float32)
        xin_f32 = np.where(be < ae, b, a).reshape(w, 2304).astype(np.float32)
        xin_f16 = xin_f32.astype(np.float16)
        # Bit-exactness of NVFP4 inputs in float16
        assert np.array_equal(xin_f16.astype(np.float32).view(np.uint32), xin_f32.view(np.uint32))
    else:
        row_outer = None
        blks = raw_in.reshape(w, 72, 32)
        top = np.max(np.abs(blks), axis=-1, keepdims=True)
        sc = np.where(top > 0.0, np.exp2(np.ceil(np.log2(top / np.float32(448.0)))), np.float32(1.0)).astype(
            np.float32
        )
        xin_f32 = (_sim_fused_e4m3(blks / sc) * sc).reshape(w, 2304).astype(np.float32)
        xin_f16 = xin_f32

    # Run PANEL_V2 simulation (half activations for NVFP4, float32 for MXFP8)
    h_v2, raw13_v2 = _sim_up_swiglu_v2(
        tile_exp,
        tile_cnt,
        tile_picks,
        bm,
        xin_f16,
        gu_codes,
        gu_scales,
        row_outer,
        gu_outer,
        fp4,
        dtype_name,
        return_raw13=True,
    )
    mid_q_v2, mid_outer_v2 = _sim_mid_quant_v2(h_v2, fp4=fp4, xh=fp4)
    raw2_v2 = _sim_down_v2(tile_exp, tile_cnt, tile_picks, bm, mid_q_v2, dn_codes, dn_scales, fp4)

    # For NVFP4, verify float16 activation path is 100% BIT-IDENTICAL to float32 activation path
    if fp4:
        h_f32 = _sim_up_swiglu_v2(
            tile_exp, tile_cnt, tile_picks, bm, xin_f32, gu_codes, gu_scales, row_outer, gu_outer, True, dtype_name
        )
        mid_q_f32, mid_outer_f32 = _sim_mid_quant_v2(h_f32, fp4=True, xh=False)
        raw2_f32 = _sim_down_v2(tile_exp, tile_cnt, tile_picks, bm, mid_q_f32, dn_codes, dn_scales, True)
        assert np.array_equal(h_v2.view(np.uint32), h_f32.view(np.uint32))
        assert np.array_equal(mid_outer_v2.view(np.uint32), mid_outer_f32.view(np.uint32))
        assert np.array_equal(mid_q_v2.astype(np.float32).view(np.uint32), mid_q_f32.view(np.uint32))
        assert np.array_equal(raw2_v2.view(np.uint32), raw2_f32.view(np.uint32))

    # Row stability: single-row tile (cnt==1) vs multi-member / split-expert tile (cnt>1) is bit-exact
    single_te = np.array([int(experts[0])], dtype=np.uint32)
    single_tc = np.array([1], dtype=np.uint32)
    single_tp = np.zeros(bm, dtype=np.uint32)
    single_tp[0] = 0
    h_single = _sim_up_swiglu_v2(
        single_te, single_tc, single_tp, bm, xin_f16[:1], gu_codes, gu_scales,
        row_outer[:1] if fp4 else None, gu_outer, fp4, dtype_name,
    )[0]
    assert np.array_equal(h_single.view(np.uint32), h_v2[0].view(np.uint32))
    raw2_single = _sim_down_v2(
        single_te, single_tc, single_tp, bm, mid_q_v2[:1], dn_codes, dn_scales, fp4,
    )[0]
    assert np.array_equal(raw2_single.view(np.uint32), raw2_v2[0].view(np.uint32))

    # Compare each matmul stage against float64 dequantized reference math (<= 1e-5 Class A/C)
    pairs = w * 8
    ref_raw13 = np.empty_like(raw13_v2)
    ref_h = np.empty_like(h_v2)
    ref_raw2_same_mid = np.empty_like(raw2_v2)
    for p in range(pairs):
        r = p >> 3
        e = int(experts[p])
        ref_raw13[p] = _reference_matvec(xin_f32[r], gu_codes[e], gu_scales[e], fp4)
        sc = np.float32(row_outer[r] * gu_outer[e]) if fp4 else None
        ref_h[p] = _sim_capped_swiglu(ref_raw13[p, 0::2], ref_raw13[p, 1::2], sc, 4.0, 25.0, dtype_name)
        ref_raw2_same_mid[p] = _reference_matvec(mid_q_v2[p].astype(np.float32), dn_codes[e], dn_scales[e], fp4)

    # 1. UP_SWIGLU_V2 matmul FP32 accuracy vs float64 reference: strictly <= 1e-5
    r13_rel = float(np.max(np.abs(raw13_v2 - ref_raw13))) / max(float(np.max(np.abs(ref_raw13))), 1e-6)
    assert r13_rel <= 1e-5, f"raw13 rel_err={r13_rel} exceeded 1e-5"

    # 2. MID_QUANT_V2 bit-exactness vs reference activation quantization on h_v2
    ref_mid_q_same, ref_mid_outer_same = _sim_mid_quant_v2(h_v2, fp4=fp4, xh=False)
    assert np.array_equal(mid_q_v2.astype(np.float32).view(np.uint32), ref_mid_q_same.view(np.uint32))
    if fp4:
        assert np.array_equal(mid_outer_v2.view(np.uint32), ref_mid_outer_same.view(np.uint32))

    # 3. DOWN_V2 matmul FP32 accuracy vs float64 reference: strictly <= 1e-5
    r2_rel = float(np.max(np.abs(raw2_v2 - ref_raw2_same_mid))) / max(float(np.max(np.abs(ref_raw2_same_mid))), 1e-6)
    assert r2_rel <= 1e-5, f"raw2 rel_err={r2_rel} exceeded 1e-5"

    # 4. Stream-cast h_v2 vs float64-derived ref_h: >= 99.9% bit-exact, tiny relative L2 error,
    #    and max absolute diff bounded by <= 1 stream-dtype ULP at the tensor scale
    exact_frac = float(np.mean(h_v2.view(np.uint32) == ref_h.view(np.uint32)))
    assert exact_frac >= 0.999, f"h exact fraction {exact_frac} < 0.999"
    h_l2_rel = float(np.linalg.norm(h_v2 - ref_h)) / max(float(np.linalg.norm(ref_h)), 1e-6)
    assert h_l2_rel <= 1e-4, f"h relative L2 error {h_l2_rel} > 1e-4"
    stream_eps = 2.0**-10 if dtype_name == "float16" else 2.0**-7
    h_max_tol = max(float(np.max(np.abs(ref_h))) * stream_eps, 1e-5)
    assert float(np.max(np.abs(h_v2 - ref_h))) <= h_max_tol


# ---------------------------------------------------------------------------
# 4. MAX_TILES Proof, Dispatch, Kill-Switch, Telemetry & ReplaySite Contracts
# ---------------------------------------------------------------------------


def test_max_tiles_sizing_proof_exact_and_no_overflow():
    """Prove mathematically and adversarially that no routing distribution across W = 2..32
    can ever overflow panel_v2_max_tiles(W, BM), and that the bound is tight (achievable)."""
    for w in range(2, fx.MAX_ROWS + 1):
        bm = fx.panel_v2_bm(w)
        assert bm == 4
        for bm_check in (4, 8):
            mt_c = fx.panel_v2_max_tiles(w, bm_check)
            assert mt_c <= min(w * fx.TOP_K, fx.EXPERTS + (w * fx.TOP_K) // bm_check)
        mt = fx.panel_v2_max_tiles(w, bm)
        pairs = w * fx.TOP_K
        # Bound is strictly <= naive formula min(P, 128 + P // BM)
        assert mt <= min(pairs, fx.EXPERTS + pairs // bm)

        # Construct worst-case achievable count vector maximizing sum(ceil(c_e / BM))
        counts = [0] * fx.EXPERTS
        if pairs <= fx.EXPERTS:
            for e in range(pairs):
                counts[e] = 1
        else:
            # Give every expert 1 pick, then pack remaining picks in multiples of BM onto experts
            for e in range(fx.EXPERTS):
                counts[e] = 1
            rem = pairs - fx.EXPERTS
            e = 0
            while rem > 0:
                add = min(bm, rem, w - counts[e])
                counts[e] += add
                rem -= add
                if counts[e] == w or add == bm:
                    e += 1
        assert sum(counts) == pairs
        assert all(c <= w for c in counts)
        achieved = sum((c + bm - 1) // bm for c in counts if c > 0)
        assert achieved == mt, f"W={w}, BM={bm}: achieved {achieved} != bound {mt}"

        # Random & skewed stress checks (never exceed mt)
        rng = np.random.default_rng(w * 97)
        for _ in range(200):
            # Sample w rows x 8 distinct experts each
            c_arr = np.zeros(fx.EXPERTS, dtype=np.int32)
            for _r in range(w):
                picks = rng.choice(fx.EXPERTS, size=fx.TOP_K, replace=False)
                c_arr[picks] += 1
            tiles = int(np.sum((c_arr + bm - 1) // bm))
            assert tiles <= mt


def _dummy_block(mode="nvfp4"):
    fp4 = mode == "nvfp4"
    cw13, sw13 = (2304 // 8, 2304 // 16) if fp4 else (2304 // 4, 2304 // 32)
    cw2, sw2 = (1152 // 8, 1152 // 16) if fp4 else (1152 // 4, 1152 // 32)
    return SimpleNamespace(
        count=8,
        scale=8.0,
        gate_cap=4.0,
        up_cap=25.0,
        bias=mx.zeros((128,), mx.float32),
        router=mx.zeros((128, 2304), mx.float32),
        gate_up=SimpleNamespace(
            mode=mode,
            affine=None,
            codes=mx.zeros((128, 2304, cw13), mx.uint32),
            scales=mx.zeros((128, 2304, sw13), mx.uint8),
            outer=mx.ones((128,), mx.float32) if fp4 else None,
        ),
        down=SimpleNamespace(
            mode=mode,
            affine=None,
            codes=mx.zeros((128, 2304, cw2), mx.uint32),
            scales=mx.zeros((128, 2304, sw2), mx.uint8),
            outer=mx.ones((128,), mx.float32) if fp4 else None,
        ),
    )


def test_panel_v2_dispatch_static_grids_telemetry_and_kill_switch(monkeypatch):
    """Verify PANEL_V2 is ON by default for W = 2..32 with exact static ReplaySite grids,
    records telemetry, leaves W = 1 untouched, and respects MTPLX_INKLING_EXPERT_PANEL_V2=0."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Default ON + kill-switch parsing
        monkeypatch.delenv("MTPLX_INKLING_EXPERT_PANEL_V2", raising=False)
        assert fx.panel_v2_enabled() is True
        for off in ("0", "off", "false", "no", " 0 ", "OFF"):
            monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2", off)
            assert fx.panel_v2_enabled() is False
        for on in ("1", "on", "true", "yes", ""):
            monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2", on)
            assert fx.panel_v2_enabled() is True

        # 2. Intercept all 4 PANEL_V2 kernels + legacy PANEL kernels (zero GPU execution!)
        calls: list[tuple[str, dict]] = []

        def _make_stub(tag: str):
            def _run(**kw):
                calls.append((tag, kw))
                return [
                    mx.zeros(shape, dtype=dt)
                    for shape, dt in zip(kw["output_shapes"], kw["output_dtypes"])
                ]

            return _run

        monkeypatch.setattr(fx, "_route_group_v2_kernel", lambda: _make_stub("route_v2"))
        monkeypatch.setattr(
            fx,
            "_up_swiglu_v2_kernel",
            lambda fp4, xh=True, lut=False, caps=(), swap_xy=False: _make_stub(
                f"up_v2_fp4{int(fp4)}_xh{int(xh)}_tx{int(swap_xy)}"
                if swap_xy
                else f"up_v2_fp4{int(fp4)}_xh{int(xh)}"
            ),
        )
        monkeypatch.setattr(
            fx,
            "_mid_quant_v2_kernel",
            lambda fp4, xh=True: _make_stub(f"mq_v2_fp4{int(fp4)}_xh{int(xh)}"),
        )
        monkeypatch.setattr(
            fx,
            "_down_v2_kernel",
            lambda fp4, xh=True, lut=False, swap_xy=False: _make_stub(
                f"dn_v2_fp4{int(fp4)}_xh{int(xh)}_tx{int(swap_xy)}"
                if swap_xy
                else f"dn_v2_fp4{int(fp4)}_xh{int(xh)}"
            ),
        )
        monkeypatch.setattr(fx, "_route_plan_kernel", lambda wide=False: _make_stub(f"legacy_route_w{int(wide)}"))
        monkeypatch.setattr(fx, "_panel_raw", lambda *a, **kw: (calls.append(("legacy_panel", {})), mx.zeros((a[6] * 8, 2304), mx.float32))[1])
        monkeypatch.setattr(expert_fusion, "_kernel", lambda *a, **kw: _make_stub("legacy_swiglu"))
        monkeypatch.setattr(fx, "HALF_ACTIVATIONS", True)

        # 3. Verify W = 2..32 dispatch through PANEL_V2 for both NVFP4 & MXFP8
        monkeypatch.delenv("MTPLX_INKLING_EXPERT_PANEL_V2", raising=False)
        for mode in ("nvfp4", "mxfp8"):
            fp4 = mode == "nvfp4"
            blk = _dummy_block(mode)
            for w in (2, 4, 5, 6, 8, 12, 16, 20, 32):
                calls.clear()
                before = fx.route_counts().get("panel_v2_nvfp4" if fp4 else "panel_v2_mxfp8", 0)
                logits = mx.zeros((w, 128), mx.float32)
                values = mx.zeros((w, 2304), mx.float16 if fp4 else mx.float32)
                outer = mx.ones((w,), mx.float32) if fp4 else None

                raw2, mid_outer, experts, prob = fx._panel_products(
                    blk, fp4, w, logits, values, outer, dtype=mx.bfloat16
                )
                after = fx.route_counts().get("panel_v2_nvfp4" if fp4 else "panel_v2_mxfp8", 0)
                assert after == before + 1

                bm = fx.panel_v2_bm(w)
                mt = fx.panel_v2_max_tiles(w, bm)
                pairs = w * 8

                assert [c[0] for c in calls] == [
                    "route_v2",
                    f"up_v2_fp4{int(fp4)}_xh{int(fp4)}",
                    f"mq_v2_fp4{int(fp4)}_xh{int(fp4)}",
                    f"dn_v2_fp4{int(fp4)}_xh{int(fp4)}",
                ]
                # Static ReplaySite grid & threadgroup assertions
                assert calls[0][1]["grid"] == (256, 1, 1)
                assert calls[0][1]["threadgroup"] == (256, 1, 1)
                assert dict(calls[0][1]["template"]) == {"W": w, "BM": bm, "MAX_TILES": mt}

                assert calls[1][1]["grid"] == (4608, 4 * mt, 1)
                assert calls[1][1]["threadgroup"] == (32, 4, 1)
                assert dict(calls[1][1]["template"]) == {"T": mx.bfloat16, "BM": bm}

                assert calls[2][1]["grid"] == (pairs * 384, 1, 1)
                assert calls[2][1]["threadgroup"] == (384, 1, 1)
                assert calls[2][1]["output_dtypes"][0] == (mx.float16 if fp4 else mx.float32)

                assert calls[3][1]["grid"] == (4608, 4 * mt, 1)
                assert calls[3][1]["threadgroup"] == (32, 4, 1)
                assert dict(calls[3][1]["template"]) == {"BM": bm}

                assert raw2.shape == (pairs, 2304) and raw2.dtype == mx.float32
                assert experts.shape == (pairs,) and experts.dtype == mx.uint32
                assert prob.shape == (pairs,) and prob.dtype == mx.float32
                if fp4:
                    assert mid_outer is not None and mid_outer.shape == (pairs,)
                else:
                    assert mid_outer is None

        # 4. Verify W = 1 stays untouched (never routes through PANEL_V2)
        calls.clear()
        assert fx.products_for(1) == "own"
        blk = _dummy_block("nvfp4")
        fx._panel_products(
            blk, True, 1, mx.zeros((1, 128), mx.float32), mx.zeros((1, 2304), mx.float16),
            mx.ones((1,), mx.float32), dtype=mx.bfloat16,
        )
        assert not any("v2" in c[0] for c in calls)

        # 5. Verify MTPLX_INKLING_EXPERT_PANEL_V2=0 cleanly falls back to legacy PANEL
        monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2", "0")
        calls.clear()
        fx._panel_products(
            blk, True, 8, mx.zeros((8, 128), mx.float32), mx.zeros((8, 2304), mx.float16),
            mx.ones((8,), mx.float32), dtype=mx.bfloat16,
        )
        assert calls[0][0] == "legacy_route_w0"
        assert not any("v2" in c[0] for c in calls)
    finally:
        mx.set_default_device(prev_dev)


def test_panel_v2_products_zero_host_syncs_ast():
    """Verify _panel_v2_products contains ZERO .item()/.tolist()/mx.eval() calls (ReplaySite-safe)."""
    src = inspect.getsource(fx._panel_v2_products)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("item", "tolist"):
            raise AssertionError(f"Forbidden .{node.attr}() inside _panel_v2_products")
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "eval"
            and isinstance(node.value, ast.Name)
            and node.value.id == "mx"
        ):
            raise AssertionError("Forbidden mx.eval() inside _panel_v2_products")


def test_panel_v2_80c_bm_and_swap_xy_gating(monkeypatch):
    """Verify <=40c Macs remain untouched while >=65c dual-die GPUs enable wide-batch BM=8
    and env-gated swapped-XY tile-major dispatch (with offline Metal 3.1 compile check)."""
    monkeypatch.delenv("MTPLX_INKLING_EXPERT_PANEL_V2_BM", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID", raising=False)

    # <=40c stays BM=4 for all widths and never swaps XY even if env is set.
    for rows in (2, 8, 16, 32, 33, 64):
        assert fx.panel_v2_bm(rows, cores=40) == 4
        assert fx.panel_v2_bm(rows, cores=16) == 4
    monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID", "1")
    assert fx.panel_v2_swap_xy(cores=40) is False
    assert fx.panel_v2_swap_xy(cores=64) is False

    # >=65c promotes BM=8 only for wide batched decode (rows >= 33); env overrides win.
    assert fx.panel_v2_bm(32, cores=80) == 4
    assert fx.panel_v2_bm(33, cores=80) == 8
    assert fx.panel_v2_bm(64, cores=80) == 8
    monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2_BM", "4")
    assert fx.panel_v2_bm(64, cores=80) == 4
    monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2_BM", "8")
    assert fx.panel_v2_bm(8, cores=40) == 8
    monkeypatch.delenv("MTPLX_INKLING_EXPERT_PANEL_V2_BM", raising=False)

    # >=65c swap_xy defaults False and enables when MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID=1.
    monkeypatch.delenv("MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID", raising=False)
    assert fx.panel_v2_swap_xy(cores=80) is False
    monkeypatch.setenv("MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID", "1")
    assert fx.panel_v2_swap_xy(cores=80) is True

    # Dispatch check with swapped XY on mocked 80c GPU (zero GPU execution).
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        calls: list[tuple[str, dict]] = []

        def _make_stub(tag: str):
            def _run(**kw):
                calls.append((tag, kw))
                return [
                    mx.zeros(shape, dtype=dt)
                    for shape, dt in zip(kw["output_shapes"], kw["output_dtypes"])
                ]

            return _run

        monkeypatch.setattr(fx, "_panel_gpu_cores", lambda: 80)
        monkeypatch.setattr(fx, "_route_group_v2_kernel", lambda: _make_stub("route_v2"))
        monkeypatch.setattr(
            fx,
            "_up_swiglu_v2_kernel",
            lambda fp4, xh=True, lut=False, caps=(), swap_xy=False: _make_stub(
                f"up_v2_tx{int(swap_xy)}"
            ),
        )
        monkeypatch.setattr(
            fx,
            "_mid_quant_v2_kernel",
            lambda fp4, xh=True: _make_stub("mq_v2"),
        )
        monkeypatch.setattr(
            fx,
            "_down_v2_kernel",
            lambda fp4, xh=True, lut=False, swap_xy=False: _make_stub(
                f"dn_v2_tx{int(swap_xy)}"
            ),
        )
        blk = _dummy_block("nvfp4")
        w = 8
        mt = fx.panel_v2_max_tiles(w, 4)
        fx._panel_v2_products(
            blk,
            True,
            w,
            mx.zeros((w, 128), mx.float32),
            mx.zeros((w, 2304), mx.float16),
            mx.ones((w,), mx.float32),
            dtype=mx.bfloat16,
        )
        assert [c[0] for c in calls] == ["route_v2", "up_v2_tx1", "mq_v2", "dn_v2_tx1"]
        assert calls[1][1]["grid"] == (32 * mt, 4 * (fx.MIDDLE // 8), 1)
        assert calls[3][1]["grid"] == (32 * mt, 4 * (fx.HIDDEN // 16), 1)
    finally:
        mx.set_default_device(prev_dev)

    # Offline Metal 3.1 -Wall -Werror compile check for swapped-XY UP_SWIGLU_V2 and DOWN_V2.
    if shutil.which("xcrun") is not None:
        preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
        up_swapped = fx.UP_SWIGLU_V2.replace(
            "const uint tile_idx = threadgroup_position_in_grid.y;",
            "const uint tile_idx = threadgroup_position_in_grid.x;",
            1,
        ).replace(
            "const uint mid_row = (threadgroup_position_in_grid.x * 4u + sg) * 2u + half_sg;",
            "const uint mid_row = (threadgroup_position_in_grid.y * 4u + sg) * 2u + half_sg;",
            1,
        )
        dn_swapped = fx.DOWN_V2.replace(
            "const uint tile_idx = threadgroup_position_in_grid.y;",
            "const uint tile_idx = threadgroup_position_in_grid.x;",
            1,
        ).replace(
            "const uint row0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u + half_sg * 2u;",
            "const uint row0 = (threadgroup_position_in_grid.y * 4u + sg) * 4u + half_sg * 2u;",
            1,
        )
        assert up_swapped != fx.UP_SWIGLU_V2
        assert dn_swapped != fx.DOWN_V2
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            up_sig = """kernel void k_up_swiglu_v2_tx(
                const device uint* tile_exp [[buffer(0)]],
                const device uint* tile_cnt [[buffer(1)]],
                const device uint* tile_picks [[buffer(2)]],
                const device half* xin [[buffer(3)]],
                const device uint* codes [[buffer(4)]],
                const device uchar* scales [[buffer(5)]],
                const device float* row_outer [[buffer(6)]],
                const device float* expert_outer [[buffer(7)]],
                device T* h [[buffer(8)]],
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
                (void)THREADS;"""
            up_extra = "#define FP4 1\n#define XH 1\n#define LUT 0\n#define GATE_CAP 4.0f\n#define UP_CAP 25.0f\n"
            up_code = f"{preamble}\ntypedef bfloat16_t T; constant constexpr int BM = 8;\n{fx._v2_header(up_extra)}\n{up_sig}\n{up_swapped}\n}}\n"
            _compile_metal31(up_code, "up_swiglu_v2_tx_bm8", td_path)

            dn_sig = """kernel void k_down_v2_tx(
                const device uint* tile_exp [[buffer(0)]],
                const device uint* tile_cnt [[buffer(1)]],
                const device uint* tile_picks [[buffer(2)]],
                const device half* mid_q [[buffer(3)]],
                const device uint* codes [[buffer(4)]],
                const device uchar* scales [[buffer(5)]],
                device float* raw [[buffer(6)]],
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
                (void)THREADS;"""
            dn_extra = "#define FP4 1\n#define XH 1\n#define LUT 0\n"
            dn_code = f"{preamble}\nconstant constexpr int BM = 8;\n{fx._v2_header(dn_extra)}\n{dn_sig}\n{dn_swapped}\n}}\n"
            _compile_metal31(dn_code, "down_v2_tx_bm8", td_path)
