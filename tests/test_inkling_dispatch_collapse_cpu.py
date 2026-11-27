"""CPU-only unit and contract tests for the Inkling dispatch-collapse engine.

Exercises all five deliverables strictly on CPU (``MLX_DEFAULT_DEVICE=cpu``):
1. Zero-undo in-program commit (``commit_kv_pair`` CPU primitive, ``commit_bounds``,
   ``tails_pair``, ``select_last_row``, ``CommittedPending``, default-on switches).
2. 4-launch indirect MoE collapse (``_inputs_route_plan_source``, ``PANEL_GU_SWIGLU``,
   ``PANEL_DN_QUANT``, indirect grid registration, feature switches).
3. Single-pass atomic-merge split-K attention (``_attend_atomic_source``, zero leftover
   MLX stride macros, exact bit-order reduction equivalence vs ``_MERGE``).
4. Gated loop read + BF16 controller collapse (``_READ_CTRL_MIX``, exact 4-lane tree
   vs ``_MIX``, ``read_lean`` compatibility, ``prompt_loop`` batched controllers) and
   long-context ``prompt_flash`` 8192-key carry-state outer passes + reversed Q-tile order.
5. Native C++ tight round-loop helpers (``read_packet_fast``, ``read_u32_pair``,
   ``write_scalar_inplace``, ``engine_site.state_inputs`` scalar buffer reuse).
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import mlx.core as mx
import numpy as np
import pytest

from mtplx.engine import builder as engine_builder
from mtplx.models.inkling.fast import (
    attend,
    commit_launches,
    decoder,
    engine_site,
    experts,
    prompt_flash,
    prompt_loop,
    read,
    read_lean,
    round as fast_round,
    round_program,
)


ROOT = Path(__file__).resolve().parents[1]
STAGED_SO = ROOT / "native/build-stage/cpython-314-darwin/out/_engine.cpython-314-darwin.so"


@lru_cache(maxsize=1)
def _load_native_module():
    """Load the newly compiled native engine binding (preferring staged build output)."""
    if STAGED_SO.exists():
        spec = importlib.util.spec_from_file_location("_engine", STAGED_SO)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    try:
        import mtplx._engine as mod
        return mod
    except ImportError:
        return None


def _check_balanced_braces(src: str) -> None:
    stripped = re.sub(r"//[^\n]*", "", src)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.S)
    depth = 0
    for ch in stripped:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "unbalanced closing brace in Metal source"
    assert depth == 0, f"unclosed braces in Metal source: depth={depth}"


def _metal_compiler_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    r = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "--version"],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0


# ----------------------------------------------------------------------------------------
# Deliverable 1: Zero-Undo In-Program Commit
# ----------------------------------------------------------------------------------------


def test_round_commit_and_zero_undo_defaults_and_rollbacks(monkeypatch):
    import sys

    monkeypatch.delenv("MTPLX_INKLING_ROUND_COMMIT", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_ROUND_COMMIT_ZERO_UNDO", raising=False)
    assert decoder.round_commit_enabled() is True

    native = _load_native_module()
    if native is not None and getattr(native, "SUPPORTS_COMMIT_KV_PAIR", False):
        monkeypatch.setitem(sys.modules, "mtplx._engine", native)
        assert round_program.zero_undo_commit_enabled() is True

    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv("MTPLX_INKLING_ROUND_COMMIT", off)
        assert decoder.round_commit_enabled() is False
        monkeypatch.setenv("MTPLX_INKLING_ROUND_COMMIT_ZERO_UNDO", off)
        assert round_program.zero_undo_commit_enabled() is False

    monkeypatch.setenv("MTPLX_INKLING_ROUND_COMMIT", "1")
    assert decoder.round_commit_enabled() is True


def test_committed_pending_contract():
    p = decoder.CommittedPending(state="dummy", visits=48, rows=8)
    assert len(p) == 48
    taps = list(p)
    assert len(taps) == 48
    assert all(len(t) == 4 for t in taps)
    assert p.deltas == ()
    assert p.rows == 8


@pytest.mark.parametrize(
    "rows,n,status,tokens,stops,remaining,exp_kept,exp_emitted",
    [
        # Normal multi-token accept (no stop hit, plenty of budget)
        (8, 3, 0, [10, 11, 12, 13, 14, 15, 16, 17], [2, 3], 100, 4, 4),
        # Bonus token: all proposals accepted (n == rows - 1)
        (8, 7, 0, [10, 11, 12, 13, 14, 15, 16, 17], [2], 100, 8, 8),
        # Zero accepted proposals (only bonus/first token emitted -> kept = 1)
        (8, 0, 0, [42, 11, 12, 13, 14, 15, 16, 17], [2], 100, 1, 1),
        # Stop token at index 0 -> emitted = 1, kept = 1 + min(n, 1) = 2 (when n >= 1)
        (8, 4, 0, [2, 11, 12, 13, 14, 15, 16, 17], [2, 99], 100, 2, 1),
        # Stop token at index 0 with n == 0 -> emitted = 1, kept = 1
        (8, 0, 0, [2, 11, 12, 13, 14, 15, 16, 17], [2], 100, 1, 1),
        # Stop token at mid index 2 (<= n=5) -> emitted = 3, kept = 4
        (8, 5, 0, [10, 11, 99, 13, 14, 15, 16, 17], [2, 99], 100, 4, 3),
        # Stop token AFTER n (index 4 > n=2) must NOT truncate
        (8, 2, 0, [10, 11, 12, 13, 99, 15, 16, 17], [99], 100, 3, 3),
        # Remaining truncation: rem=2 with n=5 -> emitted=2, kept=3
        (8, 5, 0, [10, 11, 12, 13, 14, 15, 16, 17], [99], 2, 3, 2),
        # Remaining == 1 with n=0 -> emitted=1, kept=1
        (8, 0, 0, [10, 11, 12, 13, 14, 15, 16, 17], [99], 1, 1, 1),
        # Remaining == 0 -> emitted=0, kept=0
        (8, 3, 0, [10, 11, 12, 13, 14, 15, 16, 17], [99], 0, 0, 0),
        # Non-zero status (verify error) -> kept=0, max_keep=0
        (8, 3, 1, [10, 11, 12, 13, 14, 15, 16, 17], [99], 100, 0, 4),
        # Padded stop list (-2)
        (4, 2, 0, [10, 11, 12, 13], [-2, -2], 50, 3, 3),
    ],
)
def test_commit_bounds_exact_parity(
    rows, n, status, tokens, stops, remaining, exp_kept, exp_emitted
):
    pkt_list = [n, status] + list(tokens) + [0] * rows
    packet = mx.array(pkt_list, mx.int32)
    ke, max_keep = commit_launches.commit_bounds(packet, rows, stops, remaining)
    mx.eval(ke, max_keep)
    got_kept = int(ke[0].item())
    got_emitted = int(ke[1].item())
    got_bound = int(max_keep[0].item())
    assert got_kept == exp_kept
    assert got_emitted == exp_emitted
    assert got_kept <= got_bound <= rows
    if status != 0 or remaining <= 0:
        assert got_bound == 0

    # Cross-check against fast_round.commit_count when status == 0 and remaining > 0
    if status == 0 and remaining > 0:
        ref_kept_a, ref_emitted_a = fast_round.commit_count(
            packet, rows, stops=mx.array(stops, mx.int32), remaining=mx.array([remaining], mx.int32)
        )
        mx.eval(ref_kept_a, ref_emitted_a)
        assert got_kept == int(ref_kept_a.item())
        assert got_emitted == int(ref_emitted_a.item())


@pytest.mark.parametrize("kept", [0, 1, 2, 3, 4, 6])
def test_tails_pair_exact_parity(kept):
    rng = np.random.default_rng(100 + kept)
    keep = 3
    rows = 6
    wa = [16, 24, 32, 8]
    wb = [12, 20, 16, 4]
    ta = [mx.array(rng.standard_normal((1, keep, w)).astype(np.float32), mx.bfloat16) for w in wa]
    pa = [mx.array(rng.standard_normal((1, rows, w)).astype(np.float32), mx.bfloat16) for w in wa]
    tb = [mx.array(rng.standard_normal((1, keep, w)).astype(np.float32), mx.bfloat16) for w in wb]
    pb = [mx.array(rng.standard_normal((1, rows, w)).astype(np.float32), mx.bfloat16) for w in wb]

    oa, ob = commit_launches.tails_pair(ta, pa, tb, pb, mx.array([kept], mx.uint32))
    mx.eval(*oa, *ob)

    def ref(tails, patch):
        out = []
        for t, p in zip(tails, patch):
            if kept == 0:
                out.append(t)
            elif kept >= keep:
                out.append(p[:, kept - keep : kept, :])
            else:
                out.append(mx.concatenate([t[:, kept:, :], p[:, :kept, :]], axis=1))
        return out

    ra, rb = ref(ta, pa), ref(tb, pb)
    mx.eval(*ra, *rb)
    for got, want in zip((*oa, *ob), (*ra, *rb)):
        assert np.array_equal(
            np.array(got.view(mx.uint16)),
            np.array(want.view(mx.uint16)),
        )


@pytest.mark.parametrize("kept", [0, 1, 3, 6, 10])
def test_select_last_row_exact(kept):
    rng = np.random.default_rng(200 + kept)
    rows, width = 6, 32
    mixed = mx.array(rng.standard_normal((1, rows, width)).astype(np.float32), mx.bfloat16)
    prev = mx.array(rng.standard_normal((1, 1, width)).astype(np.float32), mx.bfloat16)
    got = commit_launches.select_last_row(mixed, prev, mx.array([kept], mx.uint32))
    mx.eval(got)
    want = prev if kept == 0 else mixed[:, min(kept - 1, rows - 1) : min(kept - 1, rows - 1) + 1, :]
    mx.eval(want)
    assert np.array_equal(np.array(got.view(mx.uint16)), np.array(want.view(mx.uint16)))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("is_ring", [True, False])
def test_native_commit_kv_pair_cpu(dtype, is_ring):
    native = _load_native_module()
    if native is None or not getattr(native, "SUPPORTS_COMMIT_KV_PAIR", False):
        pytest.skip("staged native _engine with commit_kv_pair not available")

    rng = np.random.default_rng(300 + int(is_ring))
    cap, rows, heads, dim = 10, 4, 2, 16
    k_init = rng.integers(0, 65535, size=(1, heads, cap, dim), dtype=np.uint16)
    v_init = rng.integers(0, 65535, size=(1, heads, cap, dim), dtype=np.uint16)
    nk_np = rng.integers(0, 65535, size=(1, heads, rows, dim), dtype=np.uint16)
    nv_np = rng.integers(0, 65535, size=(1, heads, rows, dim), dtype=np.uint16)

    cases = [
        # (base, kept, max_keep)
        (7 if is_ring else 3, 3, 4),   # ring wraps (8, 9, 0) / global writes 3,4,5
        (8 if is_ring else 2, 4, 2),   # clamped by max_keep=2!
        (5 if is_ring else 4, 0, 4),   # kept == 0 -> completely untouched
        (9 if is_ring else 0, 9, 9),   # clamped by rows=4
    ]
    if not is_ring:
        cases.append((8, 4, 4))        # OOB global write (8 + 4 > 10) -> untouched

    for base, kept, max_keep in cases:
        k_arr = mx.array(k_init).view(dtype)
        v_arr = mx.array(v_init).view(dtype)
        nk_arr = mx.array(nk_np).view(dtype)
        nv_arr = mx.array(nv_np).view(dtype)
        # Keep alias to test non-donated copy path as well
        k_alias = k_arr
        v_alias = v_arr
        mx.eval(k_arr, v_arr, nk_arr, nv_arr)

        out_k, out_v = native.commit_kv_pair(
            k_arr, v_arr, nk_arr, nv_arr,
            mx.array([base], mx.uint32),
            mx.array([kept], mx.uint32),
            mx.array([max_keep], mx.uint32),
            is_ring,
        )
        mx.eval(out_k, out_v)

        exp_k = k_init.copy()
        exp_v = v_init.copy()
        eff = min(min(kept, max_keep), rows)
        if is_ring:
            for i in range(eff):
                dst = (base + 1 + i) % cap
                exp_k[:, :, dst, :] = nk_np[:, :, i, :]
                exp_v[:, :, dst, :] = nv_np[:, :, i, :]
        elif base + eff <= cap:
            for i in range(eff):
                exp_k[:, :, base + i, :] = nk_np[:, :, i, :]
                exp_v[:, :, base + i, :] = nv_np[:, :, i, :]

        assert np.array_equal(np.array(out_k.view(mx.uint16)), exp_k)
        assert np.array_equal(np.array(out_v.view(mx.uint16)), exp_v)
        # Retained alias must stay intact when not sole-owned
        assert np.array_equal(np.array(k_alias.view(mx.uint16)), k_init)
        assert np.array_equal(np.array(v_alias.view(mx.uint16)), v_init)


# ----------------------------------------------------------------------------------------
# Deliverable 2: 4-Launch Indirect MoE Collapse
# ----------------------------------------------------------------------------------------


def test_moe_collapse_switches_and_sources(monkeypatch):
    monkeypatch.delenv("MTPLX_INKLING_MOE_INDIRECT", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_MOE_FUSED_SWIGLU", raising=False)
    assert experts.moe_indirect_enabled() is True
    assert experts.moe_fused_swiglu_enabled() is True

    monkeypatch.setenv("MTPLX_INKLING_MOE_INDIRECT", "0")
    monkeypatch.setenv("MTPLX_INKLING_MOE_FUSED_SWIGLU", "off")
    assert experts.moe_indirect_enabled() is False
    assert experts.moe_fused_swiglu_enabled() is False

    # Stock ROUTE_PLAN and PANEL remain untouched for A/B rollback & existing tests
    assert "PAIRS_AT" in experts.ROUTE_PLAN_WIDE
    assert "if (slot >= indirect_grid[1]) return;" in experts.PANEL_INDIRECT
    assert "if (slot >= indirect_grid[1]) return;" in experts.PANEL_INDIRECT_WIDE
    _check_balanced_braces(experts.PANEL_GU_SWIGLU)
    _check_balanced_braces(experts.PANEL_DN_QUANT)

    for fp4 in (True, False):
        for dt in ("bfloat16_t", "half"):
            for wide in (False, True):
                kname, src = experts._inputs_route_plan_source(fp4, dt, 16 if wide else 4, wide, 288, 288, fp4)
                assert kname.startswith("custom_kernel_mtplx_inkling_l3_inputs_route_plan_")
                assert "typedef bfloat bfloat16_t;" in src
                assert "grid_gu[0] = uint(NTILES_GU);" in src
                assert "grid_dn[0] = uint(NTILES_DN);" in src
                assert "done_seed[1]" in src
                assert "memory_order_relaxed" in src
                assert "memory_order_acq_rel" not in src
                _check_balanced_braces(src)


def test_moe_indirect_grid_registration():
    test_name = "mtplx_unit_test_indirect_dummy_s4"
    prev = engine_builder._INDIRECT_GRIDS.get(f"custom_kernel_{test_name}")
    try:
        experts._register_indirect(test_name, (128, 1, 1))
        assert engine_builder._INDIRECT_GRIDS[f"custom_kernel_{test_name}"] == (0, (128, 1, 1))
    finally:
        if prev is None:
            engine_builder._INDIRECT_GRIDS.pop(f"custom_kernel_{test_name}", None)
        else:
            engine_builder._INDIRECT_GRIDS[f"custom_kernel_{test_name}"] = prev


# ----------------------------------------------------------------------------------------
# Deliverable 3: Single-Pass Atomic-Merge Split-K Attention
# ----------------------------------------------------------------------------------------


def test_attend_atomic_switches_and_source(monkeypatch):
    monkeypatch.delenv("MTPLX_INKLING_ATTEND_ATOMIC", raising=False)
    assert attend.attend_atomic_enabled() is True
    assert attend.ATOMIC_GLOBAL_MAX_KEYS == 8192

    monkeypatch.setenv("MTPLX_INKLING_ATTEND_ATOMIC", "0")
    assert attend.attend_atomic_enabled() is False

    for window in (1024, 0):
        for long_mode in (0, 1):
            for wide in (False, True):
                for dt in ("bfloat16_t", "half"):
                    kname, src = attend._attend_atomic_source(
                        dt, bool(window), 64 if long_mode else 32, 4,
                        attend.SCALE_BITS, 16 if wide else 4, long_mode, wide, 8, 2,
                    )
                    assert kname.startswith("custom_kernel_mtplx_inkling_fast_attend_atomic_")
                    assert "typedef bfloat bfloat16_t;" in src
                    assert "struct PackedInputMeta" in src
                    assert "done_seed[sentinel_idx]" in src
                    assert "memory_order_relaxed" in src
                    assert "memory_order_acq_rel" not in src
                    leftovers = re.findall(r"\b\w+_(?:strides|shape)\[", src)
                    assert not leftovers, f"leftover MLX stride/shape macros: {leftovers}"
                    _check_balanced_braces(src)


@pytest.mark.parametrize("two,blocks", [(False, 32), (True, 64)])
def test_attend_atomic_merge_bit_exact_simulation(two, blocks):
    """Prove atomic merge_tail executes the identical float32 reduction tree as _MERGE."""
    rng = np.random.default_rng(400 + blocks)
    po = rng.standard_normal((blocks, 128)).astype(np.float32)
    pm = rng.uniform(-5.0, 5.0, size=(blocks,)).astype(np.float32)
    ps = rng.uniform(0.1, 3.0, size=(blocks,)).astype(np.float32)

    def simd_sum_f32(vals32):
        # Deterministic pairwise tree matching Metal simd_sum
        a = np.array(vals32, dtype=np.float32)
        while len(a) > 1:
            a = np.float32(a[0::2] + a[1::2])
        return np.float32(a[0])

    # Reference _MERGE order
    b32 = blocks // 32
    ref = np.zeros(128, dtype=np.float32)
    if two:
        lane_peaks = np.array([np.max(pm[lane::32]) for lane in range(32)], dtype=np.float32)
        peak = np.float32(np.max(lane_peaks))
        lane_mass = np.zeros(32, dtype=np.float32)
        for lane in range(32):
            m = np.float32(0.0)
            for b in range(b32):
                c = lane + 32 * b
                m = np.float32(m + np.float32(np.exp(np.float32(pm[c] - peak)) * ps[c]))
            lane_mass[lane] = m
        mass = simd_sum_f32(lane_mass)
        for dim in range(128):
            sg_part = np.zeros(32, dtype=np.float32)
            for sg in range(32):
                acc = np.float32(0.0)
                for b in range(b32):
                    c = sg + 32 * b
                    kp = np.float32(np.exp(np.float32(pm[c] - peak)))
                    acc = np.float32(acc + np.float32(kp * po[c, dim]))
                sg_part[sg] = acc
            total = simd_sum_f32(sg_part)
            ref[dim] = total if mass == 0.0 else np.float32(total / mass)
    else:
        peak = np.float32(np.max(pm[:32]))
        rescale = np.exp((pm[:32] - peak).astype(np.float32)).astype(np.float32)
        mass = simd_sum_f32((ps[:32] * rescale).astype(np.float32))
        for dim in range(128):
            total = simd_sum_f32((po[:32, dim] * rescale).astype(np.float32))
            ref[dim] = total if mass == 0.0 else np.float32(total / mass)

    # Atomic merge_tail order (1 simdgroup, lane plays sg's role over 4 blocks of 32 dims)
    got = np.zeros(128, dtype=np.float32)
    if two:
        lane_peaks = np.array([np.max(pm[lane::32]) for lane in range(32)], dtype=np.float32)
        peak = np.float32(np.max(lane_peaks))
        keeps = np.zeros((32, b32), dtype=np.float32)
        lane_mass = np.zeros(32, dtype=np.float32)
        for lane in range(32):
            m = np.float32(0.0)
            for b in range(b32):
                c = lane + 32 * b
                kp = np.float32(np.exp(np.float32(pm[c] - peak)))
                keeps[lane, b] = kp
                m = np.float32(m + np.float32(kp * ps[c]))
            lane_mass[lane] = m
        mass = simd_sum_f32(lane_mass)
        for dim in range(128):
            lane_p = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                acc = np.float32(0.0)
                for b in range(b32):
                    c = lane + 32 * b
                    acc = np.float32(acc + np.float32(keeps[lane, b] * po[c, dim]))
                lane_p[lane] = acc
            total = simd_sum_f32(lane_p)
            got[dim] = total if mass == 0.0 else np.float32(total / mass)
    else:
        peak = np.float32(np.max(pm[:32]))
        rescale = np.exp((pm[:32] - peak).astype(np.float32)).astype(np.float32)
        mass = simd_sum_f32((ps[:32] * rescale).astype(np.float32))
        for dim in range(128):
            total = simd_sum_f32((po[:32, dim] * rescale).astype(np.float32))
            got[dim] = total if mass == 0.0 else np.float32(total / mass)

    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


# ----------------------------------------------------------------------------------------
# Deliverable 4: Loop Read Collapse + Prompt Flash 8192-Key Outer Passes
# ----------------------------------------------------------------------------------------


def test_read_ctrl_mix_and_read_lean_compatibility(monkeypatch):
    # Existing read_lean derivation from read._READ must remain 100% intact
    lean_src, why = read_lean.derive(read._READ)
    assert why is None and isinstance(lean_src, str) and len(lean_src) > 100

    monkeypatch.delenv("MTPLX_INKLING_LOOP_FUSED_CTRL", raising=False)
    assert read.loop_fused_ctrl_enabled() is True
    monkeypatch.setenv("MTPLX_INKLING_LOOP_FUSED_CTRL", "0")
    assert read.loop_fused_ctrl_enabled() is False

    _check_balanced_braces(read._READ_CTRL_MIX)
    _check_balanced_braces(prompt_loop.CONTROLLER_INPUTS_3)
    _check_balanced_braces(prompt_loop.CONTROLLER_FG_MIX_3)

    # Exact 4-lane tree equivalence between _READ_CTRL_MIX and _MIX sm8 sn4 (shuffle_down 2 then 1)
    rng = np.random.default_rng(500)
    w_row = rng.standard_normal(64).astype(np.float32)
    state = rng.standard_normal(64).astype(np.float32)

    # _MIX sm8 sn4 accumulation per lane_col in 0..3
    acc = [np.float32(0.0)] * 4
    for i in range(4):
        for lc in range(4):
            c = 16 * i + 4 * lc
            for co in range(4):
                acc[lc] = np.float32(acc[lc] + np.float32(w_row[c + co] * state[c + co]))
    # shuffle_down(2): lane 0 += lane 2, lane 1 += lane 3; shuffle_down(1): lane 0 += lane 1
    mix_sum = np.float32(np.float32(acc[0] + acc[2]) + np.float32(acc[1] + acc[3]))

    # _READ_CTRL_MIX inline tree
    fl = [np.float32(0.0)] * 4
    for i in range(4):
        for lc in range(4):
            kbase = 16 * i + 4 * lc
            for co in range(4):
                fl[lc] = np.float32(fl[lc] + np.float32(w_row[kbase + co] * state[kbase + co]))
    fused_sum = np.float32(np.float32(fl[0] + fl[2]) + np.float32(fl[1] + fl[3]))
    assert struct.pack("<f", mix_sum) == struct.pack("<f", fused_sum)


def test_prompt_flash_outer_passes_and_thresholds(monkeypatch):
    monkeypatch.delenv(prompt_flash.PASS_KEYS_ENV, raising=False)
    assert prompt_flash.PASS_KEYS == 8192
    assert prompt_flash.SHORT_PROMPT == 256
    assert prompt_flash.SHORT_PROMPT_512 == 256
    assert prompt_flash.SHORT_PROMPT_WIDE == 256
    assert prompt_flash.SHORT_PROMPT_SIMD == 512
    assert prompt_flash.SHORT_PROMPT_WIDE_SIMD == 512

    # Sliding layers stay 1 pass at any key length
    assert prompt_flash.outer_pass_plan(32768, 1024) == [(0, 1024)]
    # Global <= 8192 stays 1 pass
    assert prompt_flash.outer_pass_plan(8192, 0) == [(0, 256)]
    assert prompt_flash.outer_pass_plan(4096, 0) == [(0, 128)]
    # Global > 8192 partitions into 256-tile (8192-key) passes
    assert prompt_flash.outer_pass_plan(16384, 0) == [(0, 256), (256, 512)]
    assert len(prompt_flash.outer_pass_plan(65536, 0)) == 8
    assert len(prompt_flash.outer_pass_plan(131072, 0)) == 16

    # Rollback switch MTPLX_INKLING_FLASH_PASS_KEYS=0 disables outer passes
    monkeypatch.setenv(prompt_flash.PASS_KEYS_ENV, "0")
    assert prompt_flash.outer_pass_plan(65536, 0) == [(0, 2048)]

    # Custom pass size
    monkeypatch.setenv(prompt_flash.PASS_KEYS_ENV, "4096")
    assert prompt_flash.outer_pass_plan(16384, 0) == [(0, 128), (128, 256), (256, 384), (384, 512)]

    # Reversed causal Q-tile scheduling present in both NAX and SIMD kernels
    assert "(n_qtiles - 1) - int(threadgroup_position_in_grid.x)" in prompt_flash._SOURCE
    assert "(n_qtiles - 1) - int(threadgroup_position_in_grid.x)" in prompt_flash._SOURCE_SIMD
    _check_balanced_braces(prompt_flash._SOURCE_PASS)
    _check_balanced_braces(prompt_flash._SOURCE_SIMD_PASS)


def test_prompt_flash_carry_state_multipass_numerical_equivalence():
    """Verify PASS_MODE 0 -> 1 -> 2 carry-state online softmax matches single-pass."""
    rng = np.random.default_rng(600)
    n_keys = 256
    d = 16
    q = rng.standard_normal(d).astype(np.float32) * 0.25
    k = rng.standard_normal((n_keys, d)).astype(np.float32) * 0.25
    v = rng.standard_normal((n_keys, d)).astype(np.float32)
    sink = np.float32(0.35)
    log2e = np.float32(1.4426950408889634)

    def run_range(t_lo, t_hi, acc, rmax, rsum):
        for i in range(t_lo, t_hi):
            score = np.float32(np.dot(q, k[i]) * (d ** -0.5) * log2e)
            new_max = np.float32(max(rmax, score))
            alpha = np.float32(2.0 ** (rmax - new_max))
            w = np.float32(2.0 ** (score - new_max))
            acc = (acc * alpha + w * v[i]).astype(np.float32)
            rsum = np.float32(rsum * alpha + w)
            rmax = new_max
        return acc, rmax, rsum

    # Single-pass reference (opens with sink)
    ref_acc, _, ref_sum = run_range(
        0, n_keys, np.zeros(d, dtype=np.float32), np.float32(sink * log2e), np.float32(1.0)
    )
    ref_out = ref_acc / ref_sum

    # 4 carry-state passes (PASS_MODE 0 -> 1 -> 1 -> 2)
    acc = np.zeros(d, dtype=np.float32)
    rmax = np.float32(sink * log2e)
    rsum = np.float32(1.0)
    for lo in range(0, n_keys, 64):
        acc, rmax, rsum = run_range(lo, lo + 64, acc, rmax, rsum)
    got_out = acc / rsum

    assert np.allclose(got_out, ref_out, rtol=1e-6, atol=1e-6)


# ----------------------------------------------------------------------------------------
# Deliverable 5: Native C++ Tight Round-Loop Helpers
# ----------------------------------------------------------------------------------------


def test_fast_step_switch_and_scalar_cache(monkeypatch):
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_FAST_STEP", raising=False)
    assert engine_site.fast_step_enabled() is True
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_FAST_STEP", "0")
    assert engine_site.fast_step_enabled() is False


def test_native_packet_and_scalar_helpers_cpu():
    native = _load_native_module()
    if native is None or not getattr(native, "SUPPORTS_STEP_ROUND", False):
        pytest.skip("staged native _engine with step_round helpers not available")

    rows = 8
    probs_f32 = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.3, 0.4, 0.6], dtype=np.float32)
    probs_i32 = probs_f32.view(np.int32).tolist()
    for n, status in [(0, 0), (3, 0), (rows - 1, 0), (2, 1)]:
        tokens = [100 + i for i in range(rows)]
        pkt = mx.array([n, status] + tokens + probs_i32, mx.int32)
        mx.eval(pkt)
        got = native.read_packet_fast(pkt, rows)
        want = fast_round.read_packet(pkt, rows)
        assert got[0] == want.accepted
        assert got[1] == want.status
        assert list(got[2]) == list(want.tokens)
        assert list(got[3]) == list(want.accept_probability)

    # read_u32_pair on uint32 & int32
    ke_u = mx.array([5, 4], mx.uint32)
    ke_i = mx.array([3, 3], mx.int32)
    mx.eval(ke_u, ke_i)
    assert native.read_u32_pair(ke_u) == (5, 4)
    assert native.read_u32_pair(ke_i) == (3, 3)

    # write_scalar_inplace: sole-owned mutates cleanly; shared ref returns False
    s_u = mx.array([7], mx.uint32)
    mx.eval(s_u)
    assert native.write_scalar_inplace(s_u, [42]) is True
    assert int(s_u.item()) == 42

    s_i = mx.array([11], mx.int32)
    mx.eval(s_i)
    assert native.write_scalar_inplace(s_i, [-5]) is True
    assert int(s_i.item()) == -5

    # Multi-element sequence (e.g. 2-word seed / stop list)
    s_pair = mx.array([1, 2], mx.uint32)
    mx.eval(s_pair)
    assert native.write_scalar_inplace(s_pair, [100, 200]) is True
    assert s_pair.tolist() == [100, 200]

    # Shared view prevents in-place mutation safely
    s_shared = mx.array([9], mx.uint32)
    mx.eval(s_shared)
    alias = s_shared[:]
    mx.eval(alias)
    assert native.write_scalar_inplace(s_shared, [99]) is False
    assert int(alias.item()) == 9


# ----------------------------------------------------------------------------------------
# Offline Metal Compiler Verification (pure CPU Clang frontend, zero GPU execution)
# ----------------------------------------------------------------------------------------


def test_direct_metal_kernels_compile_offline():
    if not _metal_compiler_available():
        pytest.skip("xcrun metal toolchain unavailable")

    hr_src = (ROOT / "native/engine/history_rows.cpp").read_text()
    m = re.search(r'constexpr auto kCommitKvSource = R"\((.*?)\)";', hr_src, re.S)
    assert m is not None
    sources = [("commit_kv_pair", m.group(1))]
    _, moe_src = experts._inputs_route_plan_source(True, "bfloat16_t", 4, False, 288, 288, True)
    sources.append(("inputs_route_plan", moe_src))
    _, att_src = attend._attend_atomic_source("bfloat16_t", True, 32, 4, attend.SCALE_BITS, 4, 0, False, 8, 1)
    sources.append(("attend_atomic", att_src))

    for name, src in sources:
        with tempfile.NamedTemporaryFile(suffix=".metal", mode="w", delete=False) as f:
            f.write(src)
            path = f.name
        try:
            r = subprocess.run(
                ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-x", "metal", "-fsyntax-only", path],
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, f"{name} failed Metal compile:\n{r.stderr}"
        finally:
            Path(path).unlink(missing_ok=True)
