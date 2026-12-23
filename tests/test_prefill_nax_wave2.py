# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 2 prefill regression, parity, warmup, and PLE lookahead tests (W2-PREF2).

Covers:
  1. Fused ``out_h32`` block-32 FWHT epilogue in ``prefill_moe_tiles`` (NAX + SIMD,
     ``lut4_lm`` + ``affine``, ``bfloat16`` + ``float16``, with/without signs,
     multiple plans including TNF=2 fast path, TNF=4 zero-barrier path, DB=False,
     partial tiles, empty row groups, and separate ``up``).
  2. ``switch_gate_up`` -> ``switch_down`` prerotated handoff (zero duplicate
     FWHT launch, mixed ``lut4_lm -> affine`` safety, stale/modified ``h`` safety,
     kill switch ``MTPLX_PREFILL_MOE_FUSED_OUT_H32=0``).
  3. Offline ``xcrun metal`` compilation of standalone Metal 4.0 (NAX) and Metal 3.1
     (SIMD) units with ``OUT_H32=true`` and ``HAS_OUT_SIGNS={false,true}``.
  4. Load-time warmup: ``warmup_lut4_canary`` (incl. ``HAS_SIGNS={True,False}`` and
     BF16 activation + FP16 scale mixed packs), ``gdn_chunked_wy_nax`` banner +
     ``wy_calls`` counter + ``warmup_chunked_wy_nax``, and
     ``runtime._warmup_qwen4_prefill_kernels`` guards & geometry dispatch.
  5. ``ple_prefill_lookahead`` RAM-bounded double-buffering (1 slot <= 36 GiB,
     2 slots >= 48 GiB) and low-entropy async read-only bypass solving the
     repetitive multi-chunk ``ineligible`` stall without touching owner-thread LRU.
  6. Preserved ``red_s[8]`` WAR barrier fix in ``gdn_chunked_wy_nax.py`` and
     clean-room static checks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import moe_sorted_gather
from mtplx import nax_detect
from mtplx import ple_prefill_lookahead as lookahead_mod
from mtplx import runtime as rt_mod
from mtplx.attention_context import attention_phase
from mtplx.kernels import gdn_chunked_wy_nax as wy
from mtplx.kernels import gdn_recurrence_wide as wide
from mtplx.kernels import prefill_moe_tiles as pmt
from tests.metal_source import module_source

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def _bits_u16(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.asarray(arr.view(mx.uint16))


def _make_lut4_weights(
    experts: int, out_dim: int, in_dim: int, gs: int, scale_dtype: mx.Dtype, seed: int
) -> tuple[mx.array, mx.array]:
    rng = mx.random.key(seed)
    kw, ks = mx.random.split(rng, 2)
    w = mx.random.randint(0, 0x7FFFFFFF, (experts, out_dim, in_dim // 8), key=kw).astype(mx.uint32)
    s = (mx.abs(mx.random.normal((experts, out_dim, in_dim // gs), key=ks)) * 0.05).astype(scale_dtype)
    mx.eval(w, s)
    return w, s


def _make_signs(dim: int, dtype: mx.Dtype, seed: int) -> mx.array:
    rng = mx.random.key(seed)
    vals = (mx.random.randint(0, 2, (dim,), key=rng) * 2 - 1).astype(dtype)
    mx.eval(vals)
    return vals


def _make_sorted_inputs(
    n_tok: int, h_dim: int, experts: int, top_k: int, dtype: mx.Dtype, seed: int
) -> tuple[mx.array, mx.array, mx.array]:
    mx.random.seed(seed)
    x = (mx.random.normal((n_tok, h_dim)) * 0.2).astype(dtype)
    inds = mx.random.randint(0, experts, (n_tok, top_k)).astype(mx.uint32)
    tokens, row_map, idx, _ = moe_sorted_gather.sort_rows(x, inds)
    mx.eval(tokens, row_map, idx)
    return tokens, row_map, idx


class _StubLut4Down:
    def __init__(self, w, s, gs=32, signs=None, hb=32, sign_mode="pre"):
        self.mode = "lut4_lm"
        self.lut4_weight = w
        self.scales = s
        self.biases = None
        self.group_size = gs
        self.bits = 4
        self.hadamard_in_signs = signs
        self.hadamard_block = hb
        self.sign_mode = sign_mode

    def __contains__(self, key):
        return False


class _StubAffineDown:
    def __init__(self, w, s, b, gs=64, bits=8):
        self.mode = "affine"
        self.weight = w
        self.scales = s
        self.biases = b
        self.group_size = gs
        self.bits = bits

    def __contains__(self, key):
        return key in ("weight", "scales", "biases")

    def get(self, key, default=None):
        return getattr(self, key, default)


class _StubSwitchGLU:
    def __init__(
        self,
        *,
        mode,
        down_proj,
        w,
        s,
        b=None,
        gs=32,
        bits=4,
        in_signs=None,
        hb=32,
        sign_mode="pre",
    ):
        self.mode = mode
        self.down_proj = down_proj
        self.group_size = gs
        self.bits = bits
        self.gu_scales = s
        self.gu_biases = b
        if mode == "lut4_lm":
            self.gu_lut4_weight = w
            self.gu_hadamard_in_signs = in_signs
            self.hadamard_block = hb
            self.sign_mode = sign_mode
        else:
            self.gu_weight = w


# ---------------------------------------------------------------------------
# 1. Fused out_h32 FWHT-32 epilogue parity (NAX + SIMD, lut4_lm + affine)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("scale_dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("sign_dtype", [None, mx.int8, mx.float16])
@pytest.mark.parametrize("gs", [32, 64])
def test_nax_lut4_fused_out_h32_bit_exact(
    dtype: mx.Dtype, scale_dtype: mx.Dtype, sign_dtype: mx.Dtype | None, gs: int
) -> None:
    if dtype == mx.float16 and scale_dtype == mx.bfloat16:
        scale_dtype = mx.float16
    if not nax_detect.nax_available():
        return
    experts, h_dim, i_dim = 4, 256, 128
    # Skewed/partial expert counts including 1-row and odd counts.
    tokens, row_map, idx = _make_sorted_inputs(37, h_dim, experts, 2, dtype, seed=101 + gs)
    in_signs = _make_signs(h_dim, mx.int8, seed=11)
    out_signs = None if sign_dtype is None else _make_signs(i_dim, sign_dtype, seed=12)
    w_gu, s_gu = _make_lut4_weights(experts, 2 * i_dim, h_dim, gs, scale_dtype, seed=13)

    h_plain = pmt.gate_up(
        tokens, row_map, w_gu, s_gu, None, idx,
        group_size=gs, bits=4, mode="lut4_lm",
        signs=in_signs, hadamard_block=32, sign_mode="pre",
        out_hadamard_block=0,
    )
    h_ref = pmt._rotate_lut4_input(h_plain, signs=out_signs, hadamard_block=32, sign_mode="pre")
    h_fused = pmt.gate_up(
        tokens, row_map, w_gu, s_gu, None, idx,
        group_size=gs, bits=4, mode="lut4_lm",
        signs=in_signs, hadamard_block=32, sign_mode="pre",
        out_hadamard_block=32, out_signs=out_signs, out_sign_mode="pre",
    )
    assert np.array_equal(_bits_u16(h_fused), _bits_u16(h_ref))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("has_signs", [False, True])
def test_nax_affine_fused_out_h32_bit_exact(
    dtype: mx.Dtype, bits: int, has_signs: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not nax_detect.nax_available():
        return
    monkeypatch.setenv(pmt.ENV_GATE_UP, "1")
    experts, h_dim, i_dim, gs = 4, 256, 128, 64
    # Exceed affine min_rows so gate_up engages.
    n_tok = max(160, (pmt.min_rows(mode="affine") + 1) // 2)
    tokens, row_map, idx = _make_sorted_inputs(n_tok, h_dim, experts, 2, dtype, seed=201 + bits)
    mx.random.seed(202 + bits)
    raw = (mx.random.normal((experts, 2 * i_dim, h_dim)) * 0.08).astype(dtype)
    wg, sg, bg = mx.quantize(raw, group_size=gs, bits=bits)
    out_signs = _make_signs(i_dim, mx.int8, seed=203) if has_signs else None
    mx.eval(wg, sg, bg)

    h_plain = pmt.gate_up(
        tokens, row_map, wg, sg, bg, idx, group_size=gs, bits=bits, mode="affine"
    )
    assert h_plain is not None
    h_ref = pmt._rotate_lut4_input(h_plain, signs=out_signs, hadamard_block=32, sign_mode="pre")
    h_fused = pmt.gate_up(
        tokens, row_map, wg, sg, bg, idx, group_size=gs, bits=bits, mode="affine",
        out_hadamard_block=32, out_signs=out_signs, out_sign_mode="pre",
    )
    assert h_fused is not None
    assert np.array_equal(_bits_u16(h_fused), _bits_u16(h_ref))


@pytest.mark.parametrize(
    "tiling",
    [
        pmt.Plan(2, 2, 2, True, 32),   # TNF=2 fast 1-barrier path (narrow default)
        pmt.Plan(2, 2, 3, True, 0),    # TNF=2 RG=3 fast 1-barrier path (wide default)
        pmt.Plan(2, 4, 2, True, 0),    # TNF=4 zero-barrier in-register path
        pmt.Plan(2, 2, 2, False, 0),   # DB=False pre-barrier path
        pmt.Plan(2, 2, 5, True, 0),    # Slabbed fallback (5*32*36 > 4608 floats)
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_nax_fused_out_h32_all_plans_and_empty_row_groups(
    tiling: pmt.Plan, dtype: mx.Dtype
) -> None:
    if not nax_detect.nax_available():
        return
    experts, h_dim, i_dim, gs = 4, 256, 128, 32
    # Expert 0 has 1 row (leaves higher row groups empty: rows == 0 barrier test!),
    # expert 1 has 17 rows, expert 2 has 0 rows, expert 3 has 65 rows.
    e_list = [0] * 1 + [1] * 17 + [3] * 65
    n_rows = len(e_list)
    mx.random.seed(303)
    tokens = (mx.random.normal((32, 1, h_dim)) * 0.18).astype(dtype)
    row_map = mx.array([r % 32 for r in range(n_rows)], dtype=mx.uint32)
    idx = mx.array(e_list, dtype=mx.uint32)
    w_gu, s_gu = _make_lut4_weights(experts, 2 * i_dim, h_dim, gs, mx.float16, seed=304)
    out_signs = _make_signs(i_dim, mx.int8, seed=305)

    h_plain = pmt._launch(
        tokens, row_map, w_gu, s_gu, None, idx,
        group_size=gs, bits=4, paired=True, tiling=tiling, lut4=True,
    )
    h_ref = pmt._rotate_lut4_input(h_plain, signs=out_signs, hadamard_block=32, sign_mode="pre")
    h_fused = pmt._launch(
        tokens, row_map, w_gu, s_gu, None, idx,
        group_size=gs, bits=4, paired=True, tiling=tiling, lut4=True,
        out_h32=True, out_signs=out_signs,
    )
    assert np.array_equal(_bits_u16(h_fused), _bits_u16(h_ref))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("lut4", [True, False])
@pytest.mark.parametrize("has_signs", [False, True])
@pytest.mark.parametrize("wn", [2, 4])
def test_simd_fused_out_h32_bit_exact(
    dtype: mx.Dtype, lut4: bool, has_signs: bool, wn: int
) -> None:
    if pmt._simd_kernel() is None:
        return
    experts, h_dim, i_dim = 4, 256, 128
    # Expert 0 has 3 rows (< 32, leaving rg=1 completely empty -> barrier safety).
    e_list = [0] * 3 + [1] * 35 + [3] * 19
    mx.random.seed(401)
    tokens = (mx.random.normal((24, 1, h_dim)) * 0.15).astype(dtype)
    row_map = mx.array([r % 24 for r in range(len(e_list))], dtype=mx.uint32)
    idx = mx.array(e_list, dtype=mx.uint32)
    out_signs = _make_signs(i_dim, mx.int8, seed=402) if has_signs else None
    if lut4:
        gs, bits = 32, 4
        w, s = _make_lut4_weights(experts, 2 * i_dim, h_dim, gs, mx.float16, seed=403)
        b = None
    else:
        gs, bits = 64, 8
        raw = (mx.random.normal((experts, 2 * i_dim, h_dim)) * 0.06).astype(dtype)
        w, s, b = mx.quantize(raw, group_size=gs, bits=bits)
    rg = 2 if (lut4 and wn == 2) else 1
    assert 32 * rg * wn <= 256  # well below Apple7 704-thread ceiling
    h_plain = pmt._launch_simd(
        tokens, row_map, w, s, b, idx,
        group_size=gs, bits=bits, rg=rg, wn=wn, paired=True, lut4=lut4,
    )
    h_ref = pmt._rotate_lut4_input(h_plain, signs=out_signs, hadamard_block=32, sign_mode="pre")
    h_fused = pmt._launch_simd(
        tokens, row_map, w, s, b, idx,
        group_size=gs, bits=bits, rg=rg, wn=wn, paired=True, lut4=lut4,
        out_h32=True, out_signs=out_signs,
    )
    assert np.array_equal(_bits_u16(h_fused), _bits_u16(h_ref))


def test_nax_fused_out_h32_separate_up_and_validation() -> None:
    experts, h_dim, i_dim, gs = 2, 256, 128, 32
    tokens, row_map, idx = _make_sorted_inputs(20, h_dim, experts, 2, mx.bfloat16, seed=501)
    wg, sg = _make_lut4_weights(experts, i_dim, h_dim, gs, mx.float16, seed=502)
    wu, su = _make_lut4_weights(experts, i_dim, h_dim, gs, mx.float16, seed=503)
    out_signs = _make_signs(i_dim, mx.int8, seed=504)

    h_plain = pmt.gate_up(
        tokens, row_map, wg, sg, None, idx,
        group_size=gs, bits=4, mode="lut4_lm", up=(wu, su, None),
    )
    h_ref = pmt._rotate_lut4_input(h_plain, signs=out_signs, hadamard_block=32, sign_mode="pre")
    h_fused = pmt.gate_up(
        tokens, row_map, wg, sg, None, idx,
        group_size=gs, bits=4, mode="lut4_lm", up=(wu, su, None),
        out_hadamard_block=32, out_signs=out_signs, out_sign_mode="pre",
    )
    assert np.array_equal(_bits_u16(h_fused), _bits_u16(h_ref))

    with pytest.raises(ValueError, match="out_signs"):
        pmt.gate_up(
            tokens, row_map, wg, sg, None, idx,
            group_size=gs, bits=4, mode="lut4_lm", up=(wu, su, None),
            out_hadamard_block=0, out_signs=out_signs,
        )
    with pytest.raises(ValueError, match="out_hadamard_block"):
        pmt.gate_up(
            tokens, row_map, wg, sg, None, idx,
            group_size=gs, bits=4, mode="lut4_lm", up=(wu, su, None),
            out_hadamard_block=16,
        )
    with pytest.raises(ValueError, match="out_sign_mode"):
        pmt.gate_up(
            tokens, row_map, wg, sg, None, idx,
            group_size=gs, bits=4, mode="lut4_lm", up=(wu, su, None),
            out_hadamard_block=32, out_sign_mode="post",
        )
    with pytest.raises(ValueError, match="out_signs"):
        pmt.gate_up(
            tokens, row_map, wg, sg, None, idx,
            group_size=gs, bits=4, mode="lut4_lm", up=(wu, su, None),
            out_hadamard_block=32, out_signs=mx.ones((i_dim - 32,), dtype=mx.int8),
        )


# ---------------------------------------------------------------------------
# 2. switch_gate_up -> switch_down handoff & safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_switch_gate_up_down_handoff_skips_second_fwht_and_is_bit_exact(
    dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    experts, h_dim, i_dim, gs = 4, 256, 128, 32
    tokens, row_map, idx = _make_sorted_inputs(40, h_dim, experts, 2, dtype, seed=601)
    in_s = _make_signs(h_dim, mx.int8, seed=602)
    dn_s = _make_signs(i_dim, mx.int8, seed=603)
    w_gu, s_gu = _make_lut4_weights(experts, 2 * i_dim, h_dim, gs, mx.float16, seed=604)
    w_dn, s_dn = _make_lut4_weights(experts, h_dim, i_dim, gs, mx.float16, seed=605)
    dp = _StubLut4Down(w_dn, s_dn, gs=gs, signs=dn_s, hb=32)
    sw = _StubSwitchGLU(mode="lut4_lm", down_proj=dp, w=w_gu, s=s_gu, gs=gs, in_signs=in_s, hb=32)

    # Unfused baseline via kill switch.
    monkeypatch.setenv(pmt.ENV_FUSED_OUT_H32, "0")
    h_unfused = pmt.switch_gate_up(sw, tokens, row_map, idx)
    y_unfused = pmt.switch_down(dp, h_unfused, idx)

    # Fused path (default ON): count _rotate_lut4_input calls with hadamard_block==32.
    monkeypatch.delenv(pmt.ENV_FUSED_OUT_H32, raising=False)
    # Prime canary first so we count steady-state rotate calls cleanly.
    _h_warm = pmt.switch_gate_up(sw, tokens, row_map, idx)
    _y_warm = pmt.switch_down(dp, _h_warm, idx)
    mx.eval(_y_warm)

    rot_calls: list[int] = []
    orig_rot = pmt._rotate_lut4_input

    def spy_rot(x, *, signs, hadamard_block, sign_mode):
        if int(hadamard_block) == 32:
            rot_calls.append(int(x.shape[-1]))
        return orig_rot(x, signs=signs, hadamard_block=hadamard_block, sign_mode=sign_mode)

    monkeypatch.setattr(pmt, "_rotate_lut4_input", spy_rot)
    before = pmt.stats()["fused_out_h32_calls"]
    h_fused = pmt.switch_gate_up(sw, tokens, row_map, idx)
    assert pmt._PREROTATED_H.get() is not None
    y_fused = pmt.switch_down(dp, h_fused, idx)
    assert pmt._PREROTATED_H.get() is None
    assert pmt.stats()["fused_out_h32_calls"] == before + 1
    # Only tokens (width h_dim=256) were rotated; h (width i_dim=128) skipped FWHT!
    assert rot_calls == [h_dim]
    assert np.array_equal(_bits_u16(y_fused), _bits_u16(y_unfused))


def test_switch_handoff_mixed_affine_down_and_stale_h_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(pmt.ENV_FUSED_OUT_H32, raising=False)
    experts, h_dim, i_dim = 4, 256, 128
    tokens, row_map, idx = _make_sorted_inputs(32, h_dim, experts, 2, mx.bfloat16, seed=701)
    w_gu, s_gu = _make_lut4_weights(experts, 2 * i_dim, h_dim, 32, mx.float16, seed=702)
    raw_dn = (mx.random.normal((experts, h_dim, i_dim)) * 0.05).astype(mx.bfloat16)
    wd, sd, bd = mx.quantize(raw_dn, group_size=64, bits=8)
    dp_aff = _StubAffineDown(wd, sd, bd, gs=64, bits=8)
    sw_mix = _StubSwitchGLU(mode="lut4_lm", down_proj=dp_aff, w=w_gu, s=s_gu, gs=32, hb=32)

    before = pmt.stats()["fused_out_h32_calls"]
    h_mix = pmt.switch_gate_up(sw_mix, tokens, row_map, idx)
    assert pmt._PREROTATED_H.get() is None
    h_ref = pmt.gate_up(
        tokens, row_map, w_gu, s_gu, None, idx,
        group_size=32, bits=4, mode="lut4_lm", hadamard_block=32,
    )
    assert np.array_equal(_bits_u16(h_mix), _bits_u16(h_ref))
    assert pmt.stats()["fused_out_h32_calls"] == before

    # Calling switch_down with a fresh un-rotated tensor after a fused switch_gate_up
    # must NOT skip rotation and must clear the ContextVar slot.
    w_dn, s_dn = _make_lut4_weights(experts, h_dim, i_dim, 32, mx.float16, seed=703)
    dp_lut = _StubLut4Down(w_dn, s_dn, gs=32, signs=_make_signs(i_dim, mx.int8, 704), hb=32)
    sw_lut = _StubSwitchGLU(mode="lut4_lm", down_proj=dp_lut, w=w_gu, s=s_gu, gs=32, hb=32)
    _ = pmt.switch_gate_up(sw_lut, tokens, row_map, idx)
    assert pmt._PREROTATED_H.get() is not None
    other_h = (mx.random.normal((int(idx.shape[0]), 1, i_dim)) * 0.1).astype(mx.bfloat16)
    y_got = pmt.switch_down(dp_lut, other_h, idx)
    assert pmt._PREROTATED_H.get() is None
    y_want = pmt.down(
        other_h, w_dn, s_dn, None, idx,
        group_size=32, bits=4, mode="lut4_lm",
        signs=dp_lut.hadamard_in_signs, hadamard_block=32,
    )
    assert np.array_equal(_bits_u16(y_got), _bits_u16(y_want))


# ---------------------------------------------------------------------------
# 3. Offline xcrun metal compilation with OUT_H32=true
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_out_signs", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_xcrun_metal_standalone_out_h32_nax_and_simd(
    has_out_signs: bool, dtype: mx.Dtype
) -> None:
    nax_src = pmt.prefill_moe_tiles_nax_standalone_metal(
        dtype=dtype, scale_dtype=mx.float16, group_size=32, bits=4,
        kd=2048, nd=1024, ed=256, mapped=True, paired=True, lut4=True,
        tiling=pmt.Plan(2, 2, 3, True, 0),
        out_h32=True, has_out_signs=has_out_signs, out_sign_dtype=mx.int8,
    )
    p_nax = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-fsyntax-only", "-x", "metal", "-"],
        input=nax_src, text=True, capture_output=True, timeout=30, check=False,
    )
    assert p_nax.returncode == 0, (p_nax.stderr or p_nax.stdout)[:2000]

    simd_src = pmt.prefill_moe_tiles_simd_standalone_metal(
        dtype=dtype, scale_dtype=mx.float16, group_size=32, bits=4,
        kd=2048, nd=1024, ed=256, mapped=True, paired=True, lut4=True,
        rg=2, wn=2,
        out_h32=True, has_out_signs=has_out_signs, out_sign_dtype=mx.int8,
    )
    p_simd = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fsyntax-only", "-x", "metal", "-"],
        input=simd_src, text=True, capture_output=True, timeout=30, check=False,
    )
    assert p_simd.returncode == 0, (p_simd.stderr or p_simd.stdout)[:2000]


# ---------------------------------------------------------------------------
# 4. Warmup hoisting, gdn_chunked_wy_nax banner & wy_calls
# ---------------------------------------------------------------------------


def test_warmup_lut4_canary_covers_signed_and_out_h32_bf16_fp16_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pmt, "_CHECKED", {})
    monkeypatch.setattr(pmt, "_STATS", dict.fromkeys(pmt._STATS, 0))
    verified = pmt.warmup_lut4_canary(
        dtype=mx.bfloat16,
        scale_dtype=mx.float16,
        group_size=32,
        bits=4,
        experts=8,
        hidden_size=256,
        inter_size=128,
        rows_samples=(8 * 64, 8 * 8),
        in_sign_dtypes=(mx.int8, None),
        out_h32_specs=((True, mx.int8), (False, None)),
        warm_down=True,
    )
    assert verified >= 3
    checks_after = pmt.stats()["checks"]
    tokens, row_map, idx = _make_sorted_inputs(16, 256, 8, 2, mx.bfloat16, seed=801)
    w_gu, s_gu = _make_lut4_weights(8, 256, 256, 32, mx.float16, seed=802)
    w_dn, s_dn = _make_lut4_weights(8, 256, 128, 32, mx.float16, seed=803)
    dp = _StubLut4Down(w_dn, s_dn, gs=32, signs=_make_signs(128, mx.int8, 804), hb=32)
    sw = _StubSwitchGLU(
        mode="lut4_lm", down_proj=dp, w=w_gu, s=s_gu, gs=32,
        in_signs=_make_signs(256, mx.int8, 805), hb=32,
    )
    h = pmt.switch_gate_up(sw, tokens, row_map, idx)
    y = pmt.switch_down(dp, h, idx)
    mx.eval(y)
    # Zero mid-request canary checks after load-time warmup!
    assert pmt.stats()["checks"] == checks_after


def test_gdn_wy_banner_wy_calls_and_warmup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if not nax_detect.nax_available():
        return
    monkeypatch.setattr(wy, "_CHECKED", {})
    monkeypatch.setattr(wy, "_STATS", dict.fromkeys(wy._STATS, 0))
    monkeypatch.setattr(wide, "_STATS", dict.fromkeys(wide._STATS, 0))

    assert wy.warmup_chunked_wy_nax(
        dtype=mx.bfloat16, key_heads=2, key_dim=64, value_heads=4, value_dim=64,
        gate_dtype=mx.float32, beta_dtype=mx.bfloat16, is_log_g=True,
    ) is True
    err1 = capsys.readouterr().err
    assert "[gdn-chunked-wy-nax] on for " in err1
    assert wy.stats()["checks"] == 1
    assert wy.stats()["wy_calls"] == 0

    # Second warmup is an idempotent no-op (no duplicate banner or check).
    assert wy.warmup_chunked_wy_nax(
        dtype=mx.bfloat16, key_heads=2, key_dim=64, value_heads=4, value_dim=64,
        gate_dtype=mx.float32, beta_dtype=mx.bfloat16, is_log_g=True,
    ) is False
    assert capsys.readouterr().err == ""
    assert wy.stats()["checks"] == 1

    # Live T=256 gated_delta_update hits pre-latched key with ZERO new checks.
    mx.random.seed(901)
    q = (mx.random.normal((1, 256, 2, 64)) * 0.1).astype(mx.bfloat16)
    k = (mx.random.normal((1, 256, 2, 64)) * 0.1).astype(mx.bfloat16)
    v = (mx.random.normal((1, 256, 4, 64)) * 0.2).astype(mx.bfloat16)
    a = mx.random.normal((1, 256, 4)).astype(mx.bfloat16)
    b = mx.random.normal((1, 256, 4)).astype(mx.bfloat16)
    a_log = mx.zeros((4,), dtype=mx.float32)
    dt_bias = mx.zeros((4,), dtype=mx.bfloat16)
    with attention_phase("prefill"):
        y, st = wide.gated_delta_update(q, k, v, a, b, a_log, dt_bias)
    mx.eval(y, st)
    assert wy.stats()["checks"] == 1
    assert wy.stats()["wy_calls"] == 1
    assert wy.stats()["calls"] == 1
    assert wide.stats()["wy_calls"] == 1
    assert capsys.readouterr().err == ""


def test_runtime_warmup_guards_and_mixed_pack_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = {"text_config": {"hidden_size": 256, "num_hidden_layers": 4, "num_experts_per_tok": 2}}
    w_gu, s_gu = _make_lut4_weights(4, 256, 256, 32, mx.float16, seed=910)
    w_dn, s_dn = _make_lut4_weights(4, 256, 128, 32, mx.float16, seed=911)
    in_s = _make_signs(256, mx.int8, seed=912)
    dn_s = _make_signs(128, mx.int8, seed=913)
    norm_bf16 = SimpleNamespace(weight=mx.ones((256,), dtype=mx.bfloat16))
    gdn_stub = SimpleNamespace(num_k_heads=2, head_k_dim=64, num_v_heads=4, head_v_dim=64)
    sw_lut = _StubSwitchGLU(
        mode="lut4_lm",
        down_proj=_StubLut4Down(w_dn, s_dn, gs=32, signs=dn_s, hb=32),
        w=w_gu, s=s_gu, gs=32, in_signs=in_s, hb=32,
    )
    sw_mix = _StubSwitchGLU(
        mode="lut4_lm",
        down_proj=_StubAffineDown(w_dn, s_dn, s_dn, gs=64, bits=8),
        w=w_gu, s=s_gu, gs=32, in_signs=in_s, hb=32,
    )
    layers = [
        SimpleNamespace(input_layernorm=norm_bf16, mlp=SimpleNamespace(switch_mlp=sw_lut), linear_attn=gdn_stub),
        SimpleNamespace(input_layernorm=norm_bf16, mlp=SimpleNamespace(switch_mlp=sw_lut), linear_attn=gdn_stub),
        SimpleNamespace(input_layernorm=norm_bf16, mlp=SimpleNamespace(switch_mlp=sw_mix), linear_attn=gdn_stub),
        SimpleNamespace(input_layernorm=norm_bf16, mlp=SimpleNamespace(switch_mlp=sw_mix), linear_attn=None),
    ]
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))

    # Guard 1: env opt-out.
    monkeypatch.setenv("MTPLX_SKIP_PREFILL_WARMUP", "1")
    r_env = rt_mod._warmup_qwen4_prefill_kernels(model, cfg)
    assert r_env["skipped"] == "env"
    monkeypatch.delenv("MTPLX_SKIP_PREFILL_WARMUP", raising=False)

    # Guard 2: non-NAX Mac (M1-M4).
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    r_nax = rt_mod._warmup_qwen4_prefill_kernels(model, cfg)
    assert r_nax["skipped"] == "no_nax"
    monkeypatch.undo()

    # Guard 3: tiny test model (< 4 layers or hidden_size < 256).
    tiny_model = SimpleNamespace(layers=layers[:2])
    assert rt_mod._warmup_qwen4_prefill_kernels(tiny_model, {"hidden_size": 128})["skipped"] == "tiny_model"

    if not nax_detect.nax_available():
        return
    # Full dispatch on mixed pack: activation dtype is BF16 even though scales are FP16.
    monkeypatch.setattr(pmt, "_CHECKED", {})
    monkeypatch.setattr(wy, "_CHECKED", {})
    rep = rt_mod._warmup_qwen4_prefill_kernels(model, cfg)
    assert rep["skipped"] is None
    assert rep["dtype"] == str(mx.bfloat16)
    assert rep["lut4_geoms"] == 1
    assert rep["lut4_verified"] >= 3  # both out_h32=(True, int8) and (False, None) + down
    assert rep["gdn_geoms"] == 1
    assert rep["gdn_wy_verified"] == 1
    assert "errors" not in rep


# ---------------------------------------------------------------------------
# 5. PLE prefill lookahead: RAM-bounded double buffering & low-entropy bypass
# ---------------------------------------------------------------------------


def test_ple_default_max_in_flight_ram_tiers_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(lookahead_mod.SLOTS_ENV_FLAG, raising=False)
    for gib in (8, 16, 24, 32, 36):
        assert lookahead_mod.default_max_in_flight(gib * GIB) == 1
    for gib in (48, 64, 96, 128, 512):
        assert lookahead_mod.default_max_in_flight(gib * GIB) == 2

    monkeypatch.setenv(lookahead_mod.SLOTS_ENV_FLAG, "3")
    assert lookahead_mod.default_max_in_flight(16 * GIB) == 3
    monkeypatch.setenv(lookahead_mod.SLOTS_ENV_FLAG, "99")
    assert lookahead_mod.default_max_in_flight(16 * GIB) == 4
    for bad in ("0", "-2", "two"):
        monkeypatch.setenv(lookahead_mod.SLOTS_ENV_FLAG, bad)
        with pytest.raises(ValueError, match=lookahead_mod.SLOTS_ENV_FLAG):
            lookahead_mod.default_max_in_flight(64 * GIB)


def test_ple_double_buffered_lookahead_lifecycle() -> None:
    lookahead_mod.reset_counters()
    ids = np.arange(160, dtype=np.int64)
    spans = [(s, s + 16) for s in range(0, 160, 16)]
    calls: list[tuple[int, int]] = []

    class _Done:
        def __init__(self, v):
            self._v = v

        def result(self):
            return self._v

        def cancel(self):
            return False

    def prep(a, b):
        calls.append((a, b))
        return (ids[a:b], {"weight": ids[a:b] * 3})

    look = lookahead_mod.PrefillLookahead(
        ids, spans, prep, submit=lambda fn, *a: _Done(fn(*a)), max_in_flight=2
    )
    with lookahead_mod.prefill_lookahead_scope(look):
        # Span 0 and span 1 are immediately double-buffered.
        assert calls == [(0, 16), (16, 32)]
        for i in range(len(spans)):
            got = look.take(i)
            assert got is not None
            np.testing.assert_array_equal(got[0], ids[i * 16 : (i + 1) * 16])
            look.submit(look.next_index(i))
    assert look.engagement() == {
        "spans": 10,
        "submits": 10,
        "hits": 10,
        "misses": 0,
        "ineligible": 0,
        "ineligible_small": 0,
        "required": 10,
    }

    # Skipped-span hit: take(1) while {0, 1} queued discards 0 and serves 1.
    look_skip = lookahead_mod.PrefillLookahead(
        ids, spans, prep, submit=lambda fn, *a: _Done(fn(*a)), max_in_flight=2
    )
    look_skip.submit(0)
    assert look_skip.take(1) is not None
    assert look_skip.hits == 1 and look_skip.misses == 0
    # Wrong-span jump: take(5) while {2, 3} queued discards all and returns None.
    look_skip.submit(2)
    assert look_skip.take(5) is None
    assert look_skip.misses == 1
    assert look_skip._pending is None
    look_skip.close()


def test_ple_low_entropy_bypass_native_ssd_and_early_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx import ple_row_gather

    monkeypatch.setenv(lookahead_mod.ENV_FLAG, "1")
    monkeypatch.setenv(lookahead_mod.EARLY_ENV_FLAG, "1")
    monkeypatch.setenv(lookahead_mod.STRICT_ENV_FLAG, "1")
    ple_row_gather.enabled.cache_clear()
    lookahead_mod.enabled.cache_clear()
    lookahead_mod.early_enabled.cache_clear()
    lookahead_mod.strict_enabled.cache_clear()
    lookahead_mod.reset_counters()
    try:
        rng = np.random.default_rng(88)
        w_tbl = rng.integers(0, 2**31, size=(128, 4), dtype=np.uint32)
        s_tbl = rng.integers(0, 65535, size=(128, 1), dtype=np.uint16)
        b_tbl = rng.integers(0, 65535, size=(128, 1), dtype=np.uint16)

        class _MockNative:
            closed = False

            def __init__(self):
                self.calls = 0

            def stats(self):
                return {"cold_pread_rows": 0}

        class _NativeSidecar:
            _HOT_PATH_MAX_ROWS = 128
            _use_segmented_gather = False
            _hot_cap_rows = 256
            bits = 4
            prefill_warm = "advise"

            def __init__(self):
                self._native_ssd = _MockNative()
                self._maps = {"weight": (w_tbl, "U32"), "scales": (s_tbl, "BF16"), "biases": (b_tbl, "BF16")}
                self.vectorized_gathers = 0
                self.pread_gathers = 0

            def _native_gather_mats(self, flat, names):
                self._native_ssd.calls += 1
                raw = {"weight": w_tbl[flat], "scales": s_tbl[flat], "biases": b_tbl[flat]}
                return {n: raw[n].copy() for n in names}

        sc = _NativeSidecar()

        class _Emb:
            ngram_heads = 4
            _gpu_ple_table = None

            def __init__(self):
                self.ngram_embedding = SimpleNamespace(_sidecar=sc)

            def _np_consts(self):
                return ()

            def _sidecar_map_names(self, _sc):
                return ("weight", "scales", "biases")

            def _prefill_span_rows(self, plan_ids, start, end):
                sl = np.asarray(plan_ids[start:end], dtype=np.int64)
                return np.concatenate([(sl + h * 8) % 128 for h in range(self.ngram_heads)])

            def prefill_lookahead_prepare(self, plan_ids, start, end, **kwargs):
                return None  # simulates low-entropy decline

            def first_gather_prefetch_rest(self, plan_ids, start, record):
                return 0

        emb = _Emb()

        class _Model:
            _ple_stage_idx = 0

            def __init__(self):
                self.layers = [SimpleNamespace(ple=SimpleNamespace(ple_embedding=emb))]

            def ple_prefill_lookahead(self, token_ids, sp):
                return None

            def ple_first_gather_early(self, token_ids, span):
                return None

        m = _Model()
        assert lookahead_mod.install_low_entropy_lookahead(m, total_ram_bytes=128 * GIB) is True
        ids = np.tile(np.arange(8, dtype=np.int64), 32)  # 256 tokens, very low entropy
        spans = [(0, 64), (64, 128), (128, 192), (192, 256)]
        early = m.ple_first_gather_early(ids, spans[0])
        assert early is not None
        with lookahead_mod.first_gather_early_scope(early):
            look = m.ple_prefill_lookahead(ids, spans)
            with lookahead_mod.prefill_lookahead_scope(look):
                for i, (a, b) in enumerate(spans):
                    flat, mats = look.take(i)
                    exp = emb._prefill_span_rows(ids, a, b)
                    np.testing.assert_array_equal(mats["weight"], w_tbl[exp])
                    look.submit(look.next_index(i))
        assert look.engagement()["hits"] == 4
        assert sc._native_ssd.calls == 4
        assert sc.vectorized_gathers == 4
        assert early.outcome == "adopted_hit"
    finally:
        ple_row_gather.enabled.cache_clear()
        lookahead_mod.enabled.cache_clear()
        lookahead_mod.early_enabled.cache_clear()
        lookahead_mod.strict_enabled.cache_clear()
        lookahead_mod.reset_counters()


def test_ple_low_entropy_bypass_turns_8_of_10_ineligible_into_10_of_10_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(lookahead_mod.ENV_FLAG, "1")
    monkeypatch.setenv(lookahead_mod.STRICT_ENV_FLAG, "1")
    lookahead_mod.enabled.cache_clear()
    lookahead_mod.strict_enabled.cache_clear()
    lookahead_mod.reset_counters()
    try:
        # Build real read-only memmaps mirroring _SidecarGather layout.
        n_table = 512
        rng = np.random.default_rng(77)
        w_data = rng.integers(0, 2**31, size=(n_table, 4), dtype=np.uint32)
        s_data = rng.integers(0, 65535, size=(n_table, 1), dtype=np.uint16)
        b_data = rng.integers(0, 65535, size=(n_table, 1), dtype=np.uint16)
        maps = {}
        for name, arr, tag in (("weight", w_data, "U32"), ("scales", s_data, "BF16"), ("biases", b_data, "BF16")):
            fp = tmp_path / f"{name}.bin"
            fp.write_bytes(arr.tobytes())
            maps[name] = (np.memmap(fp, mode="r", dtype=arr.dtype, shape=arr.shape), tag)

        hot_lru_touched = [False]

        class _GuardHot:
            def __getitem__(self, _k):
                hot_lru_touched[0] = True
                raise AssertionError("worker must never touch owner-thread hot LRU")

        class _LowEntropySidecar:
            _HOT_PATH_MAX_ROWS = 128
            _use_segmented_gather = False
            _native_ssd = None
            bits = 4
            prefill_warm = "advise"

            def __init__(self):
                self._maps = maps
                self._hot_cap_rows = 256
                self._flat_hot = _GuardHot()
                self._hot = self._flat_hot
                self._pool = ThreadPoolExecutor(max_workers=2)
                self.vectorized_gathers = 0
                self.pread_gathers = 0
                self.advised_gathers = 0

            def _warm(self, uniq, counted=False, only=None):
                return None

            def prepare_rows_np(self, flat, names, *, vectorized=None, record=None, warm=None):
                uniq, inv = np.unique(flat, return_inverse=True)
                # Mirror qwen4_exp.py:11224 decline rule for len(uniq) <= _HOT_PATH_MAX_ROWS.
                if 0 < len(uniq) <= self._HOT_PATH_MAX_ROWS and self._hot_cap_rows:
                    return None
                mats = {n: np.ascontiguousarray(self._maps[n][0][uniq])[inv] for n in names}
                return (int(len(uniq)), mats)

        sc = _LowEntropySidecar()

        class _Emb:
            ngram_heads = 4
            _gpu_ple_table = None

            def __init__(self):
                self.ngram_embedding = SimpleNamespace(_sidecar=sc)

            def _np_consts(self):
                return ()

            def _sidecar_map_names(self, _sc):
                return ("weight", "scales", "biases")

            def _prefill_span_rows(self, plan_ids, start, end):
                sl = np.asarray(plan_ids[start:end], dtype=np.int64)
                return np.concatenate([(sl + h * 128) % n_table for h in range(self.ngram_heads)])

            def prefill_lookahead_prepare(self, plan_ids, start, end, *, vectorized=None, record=None, warm=None):
                flat = self._prefill_span_rows(plan_ids, start, end)
                prep = sc.prepare_rows_np(flat, self._sidecar_map_names(sc), vectorized=vectorized, record=record, warm=warm)
                if prep is None:
                    return None
                return (flat, prep[1])

        emb = _Emb()
        # 10 spans of 64 tokens (64 * 4 = 256 rows > 128 threshold).
        # Spans 0, 1 are high entropy (> 128 unique rows); spans 2..9 repeat only 12 tokens (<= 48 unique rows).
        high = np.arange(128, dtype=np.int64)
        low = np.tile(np.arange(12, dtype=np.int64), 64)[: 8 * 64]
        ids = np.concatenate([high, low])
        spans = [(s, s + 64) for s in range(0, len(ids), 64)]

        # Confirm raw prepare_rows_np declines 8/10 spans (exact production bug).
        raw_hits = sum(emb.prefill_lookahead_prepare(ids, a, b) is not None for a, b in spans)
        assert raw_hits == 2

        class _Model:
            _ple_stage_idx = 0

            def __init__(self):
                self.layers = [SimpleNamespace(ple=SimpleNamespace(ple_embedding=emb))]

            def ple_prefill_lookahead(self, token_ids, sp):
                return lookahead_mod.PrefillLookahead(
                    token_ids, sp,
                    prepare=lambda a, b: emb.prefill_lookahead_prepare(token_ids, a, b),
                    rows_per_token=emb.ngram_heads,
                    min_servable_rows=sc._HOT_PATH_MAX_ROWS,
                )

        m = _Model()
        assert lookahead_mod.install_low_entropy_lookahead(m, total_ram_bytes=128 * GIB) is True
        # Idempotent re-install.
        assert lookahead_mod.install_low_entropy_lookahead(m, total_ram_bytes=128 * GIB) is False

        look = m.ple_prefill_lookahead(ids, spans)
        assert look.max_in_flight == 2
        try:
            with lookahead_mod.prefill_lookahead_scope(look):
                for i, (a, b) in enumerate(spans):
                    payload = look.take(i)
                    assert payload is not None, f"span {i} declined!"
                    flat, mats = payload
                    expected_flat = emb._prefill_span_rows(ids, a, b)
                    np.testing.assert_array_equal(flat, expected_flat)
                    np.testing.assert_array_equal(mats["weight"], w_data[expected_flat])
                    np.testing.assert_array_equal(mats["scales"], s_data[expected_flat])
                    np.testing.assert_array_equal(mats["biases"], b_data[expected_flat])
                    look.submit(look.next_index(i))
        finally:
            sc._pool.shutdown(wait=True)

        assert look.engagement()["hits"] == 10
        assert look.engagement()["misses"] == 0
        assert look.engagement()["ineligible"] == 0
        assert lookahead_mod.COUNTERS["low_entropy_bypass_hit"] == 8
        assert not hot_lru_touched[0]

        # Truly small sub-threshold spans (32 * 4 = 128 <= 128) still decline to owner LRU.
        assert lookahead_mod.prepare_sidecar_span_rows(
            emb, ids, 0, 32, min_servable_rows=sc._HOT_PATH_MAX_ROWS
        ) is None
    finally:
        lookahead_mod.enabled.cache_clear()
        lookahead_mod.strict_enabled.cache_clear()
        lookahead_mod.reset_counters()


# ---------------------------------------------------------------------------
# 6. Static invariants: red_s[8] WAR fix, PLE no-mlx/no-4096, clean-room
# ---------------------------------------------------------------------------


def test_static_invariants_red_s_ple_and_clean_room() -> None:
    wy_src = module_source(ROOT / "mtplx" / "kernels" / "gdn_chunked_wy_nax.py")
    assert wy_src.count("threadgroup float red_s[8];") == 2
    assert "red_s[4 + sg] = r_lm;" in wy_src
    assert "red_s[sg] = u_lm;" in wy_src

    ple_src = (ROOT / "mtplx" / "ple_prefill_lookahead.py").read_text("utf-8")
    assert "mlx" not in ple_src
    assert "4096" not in ple_src

    owned = (
        "mtplx/kernels/prefill_moe_tiles.py",
        "mtplx/kernels/gdn_chunked_wy_nax.py",
        "mtplx/ple_prefill_lookahead.py",
        "mtplx/runtime.py",
    )
    banned = (
        "mlx" + "-serve",
        "mlx" + "_serve",
        "o" + "mlx",
        "spl" + "ash",
        "u" + "zu",
        "mir" + "ai",
        "mlx" + "fast",
    )
    import re

    for rel in owned:
        txt = module_source(ROOT / rel).lower()
        for tok in banned:
            pat = rf"\b{re.escape(tok)}\b" if tok == ("u" + "zu") else re.escape(tok)
            assert re.search(pat, txt) is None, f"disallowed token {tok!r} in {rel}"
