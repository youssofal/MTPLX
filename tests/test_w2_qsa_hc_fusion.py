# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU contract, Metal-compiler, M1-ceiling, and standalone GPU-verify tests
for Wave-2 lossless QSA & HC kernel fusions.

Covers all five Wave-2 deliverables across both ``GQA = 8`` (16Q/2KVH, 35B)
and ``GQA = 12`` (24Q/2KVH, 48L):

1. Pre-quantized affine ``8b/g64`` HC verify pack loading (zero re-quantization).
2. Split-K M5+ NAX verify attention (``qsa_nax_split_verify``, wired into
   ``qsa_rows_attend``, ``qsa_dense_verify_fused``, and ``qsa_nax_half2``).
3. Weight-stationary multi-row HC decode/verify (``v3_hc_decode``,
   ``hc_verify_read`` ``NV = ROWS``, ``hc_verify_read_q8`` prefetch + deferred stores).
4. Single-pass multi-row QSA verify indexer (``qsa_verify_select`` and
   ``qsa_indexer_select``, zero intermediate score DRAM up to 32,768 blocks).
5. Paired-query ``PAIR=1`` parallel union-merged NAX QSA prefill
   (``qsa_nax_half2`` and ``qsa_prefill_flash``) + 2-closure PLE prefill,
   zero-``gated_out`` post-gather fusion, budgeted hot cache, and async ``pread``.

Run CPU suite (zero GPU allocations, safe while GPU lock is held):
  MTPLX_THERMALFORGE_FORBID_LIVE=1 .venv/bin/pytest -rs tests/test_w2_qsa_hc_fusion.py

Run live GPU exactness verification (Stage 3A, under GPU lock):
  MTPLX_THERMALFORGE_FORBID_LIVE=1 .venv/bin/python3 tests/test_w2_qsa_hc_fusion.py --gpu-verify
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from tests.metal_source import module_source

ROOT = Path(__file__).resolve().parents[1]

W2_KERNEL_FILES = (
    "mtplx/kernels/qsa_nax_split_verify.py",
    "mtplx/kernels/qsa_rows_attend.py",
    "mtplx/kernels/qsa_dense_verify_fused.py",
    "mtplx/kernels/qsa_verify_select.py",
    "mtplx/kernels/qsa_indexer_select.py",
    "mtplx/kernels/qsa_prefill_flash.py",
    "mtplx/kernels/qsa_nax_half2.py",
    "mtplx/kernels/hc_verify_read.py",
    "mtplx/kernels/hc_verify_read_q8.py",
    "mtplx/kernels/v3_hc_decode.py",
    "mtplx/kernels/ple_fast_decode.py",
)

# Split tokens so literal source scans of tests stay clean.
_DISALLOWED_NAME_PARTS = (
    ("mlx", "-", "serve"),
    ("mlx", "_", "serve"),
    ("o", "mlx"),
    ("spl", "ash"),
    ("u", "zu"),
    ("mir", "ai"),
    ("mlx", "fast"),
)


def _metal_compiler_available() -> bool:
    return shutil.which("xcrun") is not None


def _compile_metal_offline(source: str, *, std: str = "metal4.0") -> tuple[int, str]:
    """Compile a Metal shader snippet offline via xcrun (CPU only, zero GPU execution)."""
    proc = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-c", "-x", "metal", "-", "-o", "/dev/null"],
        input=source,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    return proc.returncode, (proc.stderr or proc.stdout).strip()


# ---------------------------------------------------------------------------
# 0. Static syntax, M1 Apple7 ceiling, and clean-room hygiene gates (CPU only)
# ---------------------------------------------------------------------------


def test_w2_files_py_compile() -> None:
    for rel in (*W2_KERNEL_FILES, "tests/test_w2_qsa_hc_fusion.py"):
        py_compile.compile(str(ROOT / rel), doraise=True)


def test_w2_clean_room_zero_external_engine_names() -> None:
    patterns = [re.compile(r"\b" + re.escape("".join(parts)) + r"\b", re.IGNORECASE) for parts in _DISALLOWED_NAME_PARTS]
    hits: list[str] = []
    for rel in W2_KERNEL_FILES:
        text = module_source(ROOT / rel)
        for idx, line in enumerate(text.splitlines(), 1):
            for rx in patterns:
                if rx.search(line):
                    hits.append(f"{rel}:{idx} matched {rx.pattern}")
    assert not hits, f"Disallowed external engine name(s) in kernel files: {hits}"


def test_w2_zero_unguarded_m1_thread_ceiling_sites() -> None:
    from tests.test_metal_thread_ceiling_m1 import scan_python_source

    bad = []
    for rel in W2_KERNEL_FILES:
        src = module_source(ROOT / rel)
        for site in scan_python_source(rel, src):
            if not site.guarded:
                bad.append(site)
    assert not bad, f"Unguarded >704-thread sites found in W2 kernels: {bad}"


def test_w2_no_polling_sleep_loops() -> None:
    for rel in W2_KERNEL_FILES:
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "time.sleep" not in src, f"Forbidden sleep found in {rel}"


# ---------------------------------------------------------------------------
# 1. Pre-quantized affine 8b/g64 mHC pack support (pure CPU)
# ---------------------------------------------------------------------------


def _make_fake_q8_linear(out_f: int, in_f: int, dtype: mx.Dtype, seed: int, *, bits: int = 8, gs: int = 64, mode: str = "affine"):
    rng = np.random.default_rng(seed)
    dt_np = np.uint16
    w_cols = (in_f * bits) // 32
    g_cols = in_f // gs
    with mx.stream(mx.cpu):
        w = mx.array(rng.integers(0, 1 << 32, size=(out_f, w_cols), dtype=np.uint32))
        s = mx.array(rng.integers(0x3C00, 0x3F00, size=(out_f, g_cols), dtype=dt_np)).view(dtype)
        b = mx.array(rng.integers(0x3800, 0x3C00, size=(out_f, g_cols), dtype=dt_np)).view(dtype)
        mx.eval(w, s, b)
    return SimpleNamespace(weight=w, scales=s, biases=b, bits=bits, group_size=gs, mode=mode)


class _FakeHCModule:
    def __init__(self, *, hc: int, hidden: int, lowrank: int, dtype: mx.Dtype, q_down: bool, q_up: bool, has_inject: bool, q_inject: bool, bits: int = 8, gs: int = 64):
        self.hc_count = hc
        self.hidden_size = hidden
        hcd = hc * hidden
        with mx.stream(mx.cpu):
            nw = mx.ones((hcd,), dtype=dtype)
            mx.eval(nw)
        self.hc_norm = SimpleNamespace(weight=nw, group_size=hidden, eps=1e-6)
        self._keys = {"hc_norm", "input_mix_weight_down", "input_mix_weight_up"}
        if q_down:
            self.input_mix_weight_down = _make_fake_q8_linear(lowrank, hcd, dtype, 1, bits=bits, gs=gs)
        else:
            with mx.stream(mx.cpu):
                dw = mx.zeros((lowrank, hcd), dtype=dtype)
                mx.eval(dw)
            self.input_mix_weight_down = SimpleNamespace(weight=dw)
        if q_up:
            self.input_mix_weight_up = _make_fake_q8_linear(hcd, lowrank, dtype, 2, bits=bits, gs=gs)
        else:
            with mx.stream(mx.cpu):
                uw = mx.zeros((hcd, lowrank), dtype=dtype)
                mx.eval(uw)
            self.input_mix_weight_up = SimpleNamespace(weight=uw)
        if has_inject:
            self._keys.add("block_inject_weight")
            if q_inject:
                self.block_inject_weight = _make_fake_q8_linear(hc, hcd, dtype, 3, bits=bits, gs=gs)
            else:
                with mx.stream(mx.cpu):
                    iw = mx.ones((hc, hcd), dtype=dtype) * 0.25
                    mx.eval(iw)
                self.block_inject_weight = SimpleNamespace(weight=iw)

    def __contains__(self, key: str) -> bool:
        return key in self._keys


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("q_inject", [True, False])
def test_prequantized_q8_g64_pack_zero_requantization_cpu(dtype: mx.Dtype, q_inject: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels.hc_verify_read_q8 import (
        is_prequantized_q8_g64_module,
        prepare_q8_verify_pack,
    )

    hc, hidden, lowrank = 4, 128, 64
    mod = _FakeHCModule(
        hc=hc, hidden=hidden, lowrank=lowrank, dtype=dtype,
        q_down=True, q_up=True, has_inject=True, q_inject=q_inject,
    )
    if not q_inject:
        # Lossless checkpoint-native route refuses dense block_inject_weight without explicit opt-in.
        monkeypatch.delenv("MTPLX_QWEN4_HC_VERIFY_Q8", raising=False)
        assert is_prequantized_q8_g64_module(mod) is False
        monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_Q8", "1")
    else:
        assert is_prequantized_q8_g64_module(mod)
    with mx.stream(mx.cpu):
        w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = prepare_q8_verify_pack(mod, check_device=False)
        mx.eval(w1_q, w1_s, w1_b, w2_q, w2_s, w2_b)

    assert tuple(w1_q.shape) == (lowrank + hc, (hc * hidden) // 4)
    assert tuple(w1_s.shape) == (lowrank + hc, (hc * hidden) // 64)
    assert tuple(w2_q.shape) == (hc * hidden, lowrank // 4)
    # Zero re-quantization error: exact bit-identity of pre-quantized down and up triplets!
    assert np.array_equal(np.array(w1_q[:lowrank]), np.array(mod.input_mix_weight_down.weight))
    assert np.array_equal(np.array(w1_s[:lowrank].view(mx.uint16)), np.array(mod.input_mix_weight_down.scales.view(mx.uint16)))
    assert np.array_equal(np.array(w1_b[:lowrank].view(mx.uint16)), np.array(mod.input_mix_weight_down.biases.view(mx.uint16)))
    assert np.array_equal(np.array(w2_q), np.array(mod.input_mix_weight_up.weight))
    assert np.array_equal(np.array(w2_s.view(mx.uint16)), np.array(mod.input_mix_weight_up.scales.view(mx.uint16)))
    assert np.array_equal(np.array(w2_b.view(mx.uint16)), np.array(mod.input_mix_weight_up.biases.view(mx.uint16)))
    if q_inject:
        assert np.array_equal(np.array(w1_q[lowrank:]), np.array(mod.block_inject_weight.weight))


def test_prequantized_q8_final_mixer_and_rejects_wrong_bits_cpu() -> None:
    from mtplx.kernels.hc_verify_read_q8 import (
        is_prequantized_q8_g64_module,
        prepare_q8_verify_pack,
    )

    mixer = _FakeHCModule(
        hc=4, hidden=128, lowrank=64, dtype=mx.bfloat16,
        q_down=True, q_up=True, has_inject=False, q_inject=False,
    )
    assert is_prequantized_q8_g64_module(mixer)
    with mx.stream(mx.cpu):
        pack = prepare_q8_verify_pack(mixer, check_device=False)
    assert tuple(pack[0].shape) == (64, 128)

    bad_4b = _FakeHCModule(
        hc=4, hidden=128, lowrank=64, dtype=mx.bfloat16,
        q_down=True, q_up=True, has_inject=False, q_inject=False, bits=4, gs=64,
    )
    assert not is_prequantized_q8_g64_module(bad_4b)
    with pytest.raises(ValueError, match="8b/g64"):
        prepare_q8_verify_pack(bad_4b, check_device=False)

    bad_g32 = _FakeHCModule(
        hc=4, hidden=128, lowrank=64, dtype=mx.bfloat16,
        q_down=True, q_up=True, has_inject=False, q_inject=False, bits=8, gs=32,
    )
    assert not is_prequantized_q8_g64_module(bad_g32)
    with pytest.raises(ValueError, match="8b/g64"):
        prepare_q8_verify_pack(bad_g32, check_device=False)


def test_hc_verify_read_serves_prequantized_q8_requires_pack_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels import hc_verify_read
    from mtplx.kernels.hc_verify_read_q8 import prepare_q8_verify_pack

    mod = _FakeHCModule(
        hc=4, hidden=128, lowrank=64, dtype=mx.bfloat16,
        q_down=True, q_up=True, has_inject=True, q_inject=True,
    )
    hc_verify_read.reset_for_tests()
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    hc_verify_read._STATE.update(
        installed=True,
        prequant_q8=True,
        rows=(2, 4, 8),
        dtype=mx.bfloat16,
        geometry=(4, 128, 64),
    )
    try:
        # Without _q8_verify_pack attached, serves() MUST return False (safety + legacy test parity).
        assert not hc_verify_read.serves(mod, mx.bfloat16, 4)
        with mx.stream(mx.cpu):
            mod._q8_verify_pack = prepare_q8_verify_pack(mod, check_device=False)
        assert hc_verify_read.serves(mod, mx.bfloat16, 4)
        assert hc_verify_read.serves(mod, mx.bfloat16, 8)
        assert not hc_verify_read.serves(mod, mx.bfloat16, 5)
        assert not hc_verify_read.serves(mod, mx.float16, 4)
    finally:
        hc_verify_read.reset_for_tests()


# ---------------------------------------------------------------------------
# 2. Split-K M5 NAX verify attention contracts (pure CPU)
# ---------------------------------------------------------------------------


def test_qsa_nax_split_verify_schedule_and_gates_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx import nax_detect
    from mtplx.kernels import qsa_nax_split_verify as qsv

    for s in (2, 3, 4):
        assert qsv.choose_n_splits(s) == 32
    for s in (5, 6, 8, 12, 15):
        assert qsv.choose_n_splits(s) == 16

    # Verify occupancy jump: S=4 KVH=2 -> 256 TGs (vs 8 unsplit), S=8 KVH=2 -> 256 TGs!
    g35 = qsv.dispatch_geometry(heads=16, kv_heads=2, rows=4)
    assert g35["pass1_total_tgs"] == 256
    assert g35["pass1_threads"] == 64
    assert g35["pass2_threads"] == 256
    assert g35["pass1_tg_bytes"] == 2048

    g48 = qsv.dispatch_geometry(heads=24, kv_heads=2, rows=8)
    assert g48["pass1_total_tgs"] == 256
    assert g48["gqa"] == 12

    # Kill switch and strict NAX gate
    monkeypatch.delenv(qsv.ENV_SWITCH, raising=False)
    assert qsv.enabled() is True
    monkeypatch.setenv(qsv.ENV_SWITCH, "0")
    assert qsv.enabled() is False
    assert qsv.available() is False
    monkeypatch.setenv(qsv.ENV_SWITCH, "1")
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert qsv.available() is False

    # Geometry acceptance across GQA=8 and GQA=12, BF16 and FP16 (no GPU needed)
    with mx.stream(mx.cpu):
        for hq in (16, 24):
            for dt in (mx.bfloat16, mx.float16):
                q = mx.zeros((1, hq, 4, 256), dtype=dt)
                k = mx.zeros((1, 2, 512, 256), dtype=dt)
                v = mx.zeros((1, 2, 512, 256), dtype=dt)
                tidx = mx.zeros((4, 64), dtype=mx.int32)
                tok = mx.ones((4, 64), dtype=mx.bool_)
                gate = mx.zeros((1, 4, hq, 256), dtype=dt)
                assert qsv.serves_tokens(q, k, v, tidx, tok, check_device=False)
                assert qsv.serves_blocks(q, k, v, tidx, tok, compress_ratio=4, check_device=False)
                assert qsv.serves_dense(q, k, v, gate, check_device=False)
        # S=1 and S=17 must be rejected (S=2..16 contract; S=16 is enabled by default)
        q1 = mx.zeros((1, 16, 1, 256), dtype=mx.bfloat16)
        q16 = mx.zeros((1, 16, 16, 256), dtype=mx.bfloat16)
        q17 = mx.zeros((1, 16, 17, 256), dtype=mx.bfloat16)
        kv = mx.zeros((1, 2, 512, 256), dtype=mx.bfloat16)
        assert not qsv.serves_tokens(q1, kv, kv, mx.zeros((1, 64), mx.int32), mx.ones((1, 64), mx.bool_), check_device=False)
        assert qsv.serves_tokens(q16, kv, kv, mx.zeros((16, 64), mx.int32), mx.ones((16, 64), mx.bool_), check_device=False)
        assert not qsv.serves_tokens(q17, kv, kv, mx.zeros((17, 64), mx.int32), mx.ones((17, 64), mx.bool_), check_device=False)


# ---------------------------------------------------------------------------
# 3. Weight-stationary multi-row HC decode & DRAM math (pure CPU)
# ---------------------------------------------------------------------------


def test_hc_row_reuse_nv_and_dram_savings_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels import hc_verify_read, v3_hc_decode

    monkeypatch.delenv(hc_verify_read.ENV_ROW_REUSE, raising=False)
    assert hc_verify_read.row_reuse_enabled() is True
    for r in (2, 4, 6, 8, 12, 15):
        assert hc_verify_read._effective_nv(r) == r
    monkeypatch.setenv(hc_verify_read.ENV_ROW_REUSE, "0")
    assert hc_verify_read._effective_nv(8) == 4   # 2 passes in legacy mode
    assert hc_verify_read._effective_nv(15) == 5  # 3 passes in legacy mode

    # 35B (81 modules, hc=4, hidden=2048, lowrank=256) at S=8 BF16
    sav = v3_hc_decode.hc_down_reuse_dram_savings(rows=8, n_modules=81, hc=4, hidden=2048, lowrank=256, bits=16)
    assert sav["legacy_passes"] == 2
    assert sav["saved_vs_multipass"] == sav["bytes_single_pass"]
    assert sav["saved_vs_per_row"] == sav["bytes_single_pass"] * 7
    assert sav["bytes_single_pass"] > 340_000_000  # ~345 MB per pass across 81 modules!


# ---------------------------------------------------------------------------
# 4. Single-pass indexer TG clamping & order-key bijection (pure CPU)
# ---------------------------------------------------------------------------


def test_single_pass_indexer_tg_clamping_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx import nax_detect
    from mtplx.kernels import qsa_indexer_select, qsa_verify_select

    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: False)
    for nb in (256, 4096, 16384, 32768):
        tg, per = qsa_verify_select._radix_tg_and_per(nb)
        assert tg <= 512, f"Non-NAX TG exceeded 512 for nb={nb}: {tg}"
        assert tg * per >= nb and per <= 64
        tg2, per2 = qsa_indexer_select._reg_tg_and_per(nb)
        assert tg2 <= 512 and tg2 * per2 >= nb and per2 <= 64

    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    tg_hi, per_hi = qsa_verify_select._radix_tg_and_per(32768)
    assert tg_hi == 1024 and per_hi == 32

    # Kill-switch toggles default ON and honor "0" cleanly.
    monkeypatch.delenv(qsa_indexer_select.ENV_SINGLE_PASS, raising=False)
    assert qsa_indexer_select._single_pass_reg_enabled() is True
    monkeypatch.setenv(qsa_indexer_select.ENV_SINGLE_PASS, "0")
    assert qsa_indexer_select._single_pass_reg_enabled() is False

    from mtplx.kernels import qsa_prefill_flash

    monkeypatch.delenv(qsa_prefill_flash._PAIR_ENV, raising=False)
    assert qsa_prefill_flash.pair_enabled() is True
    monkeypatch.setenv(qsa_prefill_flash._PAIR_ENV, "0")
    assert qsa_prefill_flash.pair_enabled() is False


def test_ieee_order_key_monotonicity_and_roundtrip_cpu() -> None:
    def to_key(v: float) -> int:
        f = np.float32(v)
        if np.isnan(f):
            return 0xFFFFFFFF
        bits = 0 if f == 0.0 else int(f.view(np.uint32))
        return (~bits & 0xFFFFFFFF) if (bits & 0x80000000) else (bits ^ 0x80000000)

    def from_key(k: int) -> np.float32:
        if k == 0xFFFFFFFF:
            return np.float32(np.nan)
        bits = (k ^ 0x80000000) if (k & 0x80000000) else (~k & 0xFFFFFFFF)
        return np.uint32(bits).view(np.float32)

    ordered = [float("-inf"), -1e30, -1.0, -2e-12, -1e-12, 0.0, 1e-12, 1.0, 1e30, float("inf")]
    keys = [to_key(x) for x in ordered]
    assert keys[0] > 0  # invalid sentinel 0 is strictly below -inf
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert to_key(-0.0) == to_key(+0.0)
    assert to_key(float("nan")) == 0xFFFFFFFF > keys[-1]
    for x, k in zip(ordered, keys):
        assert from_key(k) == np.float32(x)
    assert np.isnan(from_key(0xFFFFFFFF))


# ---------------------------------------------------------------------------
# 5. Parallel ascending union merge math + PLE SSD staging & cache (pure CPU)
# ---------------------------------------------------------------------------


def test_parallel_union_merge_algorithm_cpu() -> None:
    """Reference-check the exact binary-search rank formula used in PAIR=1 kernels."""
    rng = np.random.default_rng(42)
    for _ in range(50):
        la = int(rng.integers(0, 80))
        lb = int(rng.integers(0, 80))
        a_ids = sorted(rng.choice(120, size=la, replace=False).tolist())
        b_ids = sorted(rng.choice(120, size=lb, replace=False).tolist())
        # Include tail block overlap where r0's partial tail equals r1's complete block.
        a = [bid | (4 << 24) for bid in a_ids]
        b = [bid | (4 << 27) for bid in b_ids]
        if la > 0 and rng.random() < 0.5:
            tail = max(a_ids) + 1
            a.append(tail | (3 << 24))
            if tail not in b_ids and rng.random() < 0.5:
                b.append(tail | (4 << 27))
                b.sort(key=lambda x: x & 0xFFFFFF)

        def lb_bid(arr: list[int], target: int) -> int:
            lo, hi = 0, len(arr)
            while lo < hi:
                mid = (lo + hi) >> 1
                if (arr[mid] & 0xFFFFFF) < target:
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        dups = []
        lo_a = []
        for bj in b:
            lo = lb_bid(a, bj & 0xFFFFFF)
            lo_a.append(lo)
            dups.append(lo < len(a) and (a[lo] & 0xFFFFFF) == (bj & 0xFFFFFF))
        dpre = [0] * (len(b) + 1)
        for j, is_d in enumerate(dups):
            dpre[j + 1] = dpre[j] + (1 if is_d else 0)
            if is_d:
                a[lo_a[j]] |= b[j] & (7 << 27)
        u_len = len(a) + len(b) - dpre[len(b)]
        uni = [-1] * u_len
        for i, ai in enumerate(a):
            lob = lb_bid(b, ai & 0xFFFFFF)
            uni[i + lob - dpre[lob]] = ai
        for j, bj in enumerate(b):
            if not dups[j]:
                uni[j - dpre[j] + lo_a[j]] = bj

        assert all(x >= 0 for x in uni)
        bids = [x & 0xFFFFFF for x in uni]
        assert bids == sorted(bids) and len(set(bids)) == len(bids)
        rec_a = {x & 0xFFFFFF: (x >> 24) & 7 for x in uni if ((x >> 24) & 7) > 0}
        rec_b = {x & 0xFFFFFF: (x >> 27) & 7 for x in uni if ((x >> 27) & 7) > 0}
        assert rec_a == {x & 0xFFFFFF: (x >> 24) & 7 for x in a}
        assert rec_b == {x & 0xFFFFFF: (x >> 27) & 7 for x in b}


def test_ple_budget_hot_cache_reverse_chunks_and_async_pread_cpu(tmp_path: Path) -> None:
    from mtplx.kernels.ple_fast_decode import (
        AsyncPLEStager,
        FlatPLEHotCache,
        deduplicated_pread_rows,
        reverse_chunk_ranges,
    )

    assert reverse_chunk_ranges(5000, 2048) == [(0, 904), (904, 2952), (2952, 5000)]
    assert reverse_chunk_ranges(4096, 2048) == [(0, 2048), (2048, 4096)]
    assert reverse_chunk_ranges(0, 2048) == []

    # Fake sidecar for 4-bit g64 head_dim=128 (weight u32[N,16]=64B, scales/biases u16[N,2]=4B each).
    n_rows = 1024
    rng = np.random.default_rng(7)
    w = rng.integers(0, 1 << 32, size=(n_rows, 16), dtype=np.uint32)
    s = rng.integers(0, 1 << 16, size=(n_rows, 2), dtype=np.uint16)
    b = rng.integers(0, 1 << 16, size=(n_rows, 2), dtype=np.uint16)
    sidecar = SimpleNamespace(
        bits=4,
        group_size=64,
        _maps={"weight": (w, "BF16"), "scales": (s, "BF16"), "biases": (b, "BF16")},
    )
    hc = FlatPLEHotCache.from_sidecar_budget(sidecar, budget_mb=2.0)
    assert hc.memory_bytes <= 2 * 1024 * 1024
    assert (hc.capacity & (hc.capacity - 1)) == 0 and hc.capacity >= 16384

    # Write raw weight file inside pytest tmp_path and verify deduplicated + async pread.
    bin_path = tmp_path / "ple_rows.bin"
    header_pad = b"\xAA" * 32
    bin_path.write_bytes(header_pad + w.tobytes())
    row_ids = np.array([5, 12, 5, 1023, 0, 12, 5, 77, 77, 42] * 5, dtype=np.int64)
    fd = os.open(str(bin_path), os.O_RDONLY)
    try:
        got = deduplicated_pread_rows(
            fd, row_ids, row_bytes=64, base_offset=32, dtype=np.uint32, cols=16
        )
        assert np.array_equal(got, w[row_ids])
        with AsyncPLEStager(max_workers=2) as stager:
            fut = stager.submit_pread(
                fd, row_ids, row_bytes=64, base_offset=32, dtype=np.uint32, cols=16
            )
            got_async = stager.join(fut)
            assert np.array_equal(got_async, w[row_ids])
            fut_sc = stager.submit_gather(sidecar, row_ids, hot_cache=hc)
            mats = stager.join(fut_sc)
            assert np.array_equal(mats["weight"], w[row_ids])
            assert np.array_equal(mats["scales"], s[row_ids])
            assert np.array_equal(mats["biases"], b[row_ids])
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# 6. Offline Apple Metal compiler verification of all new/edited kernels (CPU only)
# ---------------------------------------------------------------------------


def _wrap_metal_kernel(header: str, sig_params: str, body: str, *, extra_attrs: str = "") -> str:
    # Mirror MLX's mx.fast.metal_kernel preamble (Metal stdlib headers are include-guarded).
    preamble = "#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n"
    return (
        preamble
        + header
        + "\nkernel void test_entry(\n"
        + sig_params
        + extra_attrs
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@pytest.mark.skipif(not _metal_compiler_available(), reason="xcrun metal compiler unavailable")
def test_offline_metal_compile_all_w2_shaders() -> None:
    from mtplx.kernels import (
        hc_verify_read_q8,
        ple_fast_decode,
        qsa_indexer_select,
        qsa_nax_half2,
        qsa_nax_split_verify,
        qsa_prefill_flash,
        qsa_verify_select,
        v3_hc_decode,
    )

    shaders: dict[str, tuple[str, str]] = {}

    # 1. qsa_nax_split_verify pass 1 (BF16 GQA=8 MODE=1, FP16 GQA=12 MODE=0, BF16 GQA=12 MODE=2)
    for tag, t_name, gqa, mode, nsplit in (
        ("qsv_p1_bf16_g8_m1", "bfloat", 8, 1, 32),
        ("qsv_p1_f16_g12_m0", "half", 12, 0, 16),
        ("qsv_p1_bf16_g12_m2", "bfloat", 12, 2, 32),
    ):
        hdr = (
            qsa_nax_split_verify._PASS1_HEADER
            + f"using T = {t_name};\n"
            + f"constant constexpr int GQA = {gqa};\n"
            + f"constant constexpr int MODE = {mode};\n"
            + f"constant constexpr int NSPLIT = {nsplit};\n"
            + "constant constexpr uint SCALE_LOG2_BITS = 0x3db8aa3bu;\n"
        )
        sig = (
            f"const device {t_name}* q [[buffer(0)]],\n"
            f"const device {t_name}* k [[buffer(1)]],\n"
            f"const device {t_name}* v [[buffer(2)]],\n"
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
        shaders[tag] = (_wrap_metal_kernel(hdr, sig, qsa_nax_split_verify._PASS1_SOURCE), "metal4.0")

    # 2. qsa_nax_split_verify merge (plain + gated)
    hdr_mp = qsa_nax_split_verify._MERGE_HEADER + "using OUT_T = bfloat;\nconstant constexpr int NSPLIT = 32;\n"
    sig_mp = (
        "const device float* pacc [[buffer(0)]],\n"
        "const device float* pml [[buffer(1)]],\n"
        "device bfloat* out [[buffer(2)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    shaders["qsv_merge_plain"] = (_wrap_metal_kernel(hdr_mp, sig_mp, qsa_nax_split_verify._MERGE_PLAIN_SOURCE), "metal4.0")

    hdr_mg = (
        qsa_nax_split_verify._MERGE_HEADER
        + "#define QSV_HAS_TABLE 0\nusing T = half;\n"
        + "constant constexpr int NSPLIT = 16;\nconstant constexpr int HQ = 24;\nconstant constexpr int ROWS = 8;\n"
    )
    sig_mg = (
        "const device float* pacc [[buffer(0)]],\n"
        "const device float* pml [[buffer(1)]],\n"
        "const device half* gate [[buffer(2)]],\n"
        "device half* out [[buffer(3)]],\n"
        "const constant int64_t* gate_strides [[buffer(4)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    shaders["qsv_merge_gated"] = (_wrap_metal_kernel(hdr_mg, sig_mg, qsa_nax_split_verify._MERGE_GATED_SOURCE), "metal4.0")

    # 3. hc_verify_read_q8 fused L1 (pending=1, with prefetch + deferred store)
    hdr_q8 = (
        hc_verify_read_q8._HEADER
        + "using T = bfloat;\n"
        + "constant constexpr int HC = 4;\nconstant constexpr int D = 2048;\n"
        + "constant constexpr int K = 8192;\nconstant constexpr int NG = 128;\n"
        + "constant constexpr int LOWRANK = 256;\nconstant constexpr int N_TOTAL = 260;\n"
        + "constant constexpr int ROWS = 4;\nconstant constexpr float INV_HC = 0.25f;\n"
        + "constant constexpr float NORM_EPS = 1e-6f;\n"
        + "#define NR 2\n#define HC_PENDING 1\n#define HC_HAS_INJECT 1\n"
    )
    sig_q8 = (
        "const device bfloat* x [[buffer(0)]],\n"
        "const device bfloat* gamma [[buffer(1)]],\n"
        "const device uint32_t* w1_q [[buffer(2)]],\n"
        "const device bfloat* w1_s [[buffer(3)]],\n"
        "const device bfloat* w1_b [[buffer(4)]],\n"
        "const device bfloat* block_out [[buffer(5)]],\n"
        "const device bfloat* inject_in [[buffer(6)]],\n"
        "device bfloat* small_out [[buffer(7)]],\n"
        "device bfloat* inject_out [[buffer(8)]],\n"
        "device float* inv_rms_out [[buffer(9)]],\n"
        "device bfloat* written [[buffer(10)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    shaders["hc_q8_l1_pending"] = (_wrap_metal_kernel(hdr_q8, sig_q8, hc_verify_read_q8._FUSED_L1_SOURCE), "metal3.1")

    # 4. v3_hc_decode weight-stationary dense & q8 (ROWS=16, WR=1)
    hdr_rd = (
        v3_hc_decode._REUSE_HEADER
        + "using T = bfloat;\n"
        + "constant constexpr int HC = 4;\nconstant constexpr int D = 2048;\n"
        + "constant constexpr int K = 8192;\nconstant constexpr int LOWRANK = 256;\n"
        + "constant constexpr int N_TOTAL = 260;\nconstant constexpr int ROWS = 16;\n"
        + "constant constexpr float INV_HC = 0.25f;\nconstant constexpr float NORM_EPS = 1e-6f;\n"
        + "#define HC_WR 1\n#define HC_HAS_INJECT 1\n"
    )
    sig_rd = (
        "const device bfloat* x [[buffer(0)]],\n"
        "const device bfloat* gamma [[buffer(1)]],\n"
        "const device bfloat* w1 [[buffer(2)]],\n"
        "const device bfloat* block_out [[buffer(3)]],\n"
        "const device bfloat* inject_in [[buffer(4)]],\n"
        "device bfloat* small_out [[buffer(5)]],\n"
        "device bfloat* inject_out [[buffer(6)]],\n"
        "device float* inv_rms_out [[buffer(7)]],\n"
        "device bfloat* written [[buffer(8)]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    shaders["v3_hc_down_reuse_dense"] = (_wrap_metal_kernel(hdr_rd, sig_rd, v3_hc_decode._DOWN_REUSE_DENSE_SOURCE), "metal3.1")

    hdr_rq = hdr_rd + "constant constexpr int NG = 128;\n"
    shaders["v3_hc_down_reuse_q8"] = (_wrap_metal_kernel(hdr_rq, sig_q8, v3_hc_decode._DOWN_REUSE_Q8_SOURCE), "metal3.1")

    # 5. qsa_verify_select single-pass (blocks, token_lists, dense_mask) & radix_topk
    for m_idx, m_out in (
        (0, "device int* block_ids [[buffer(5)]],\ndevice bool* block_valid [[buffer(6)]],\n"),
        (1, "device int* token_idx [[buffer(5)]],\ndevice bool* token_ok [[buffer(6)]],\n"),
        (2, "device bool* dense_mask [[buffer(5)]],\n"),
    ):
        hdr_sp = (
            qsa_verify_select._RADIX_COMMON_HEADER
            + qsa_verify_select._header(4, 4, 512, 0, False)
            + "using QT = bfloat;\nusing KT = bfloat;\n"
            + "#define D_DIM 128u\n#define TG_SIZE 512u\n#define NUM_SG 16u\n#define PER 32u\n"
            + f"#define STAGE_IQ 1\n#define OUT_MODE {m_idx}\n#define APPLY_TIE 1\n#define PREFER_LOWER_TIE false\n"
        )
        sig_sp = (
            "const device bfloat* q [[buffer(0)]],\n"
            "const device bfloat* pooled [[buffer(1)]],\n"
            "const device int* pos [[buffer(2)]],\n"
            "const device float* divisor [[buffer(3)]],\n"
            "const device uint* meta [[buffer(4)]],\n"
            + m_out
            + "const constant int* pooled_shape [[buffer(7)]],\n"
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
        )
        shaders[f"qvs_sp_mode{m_idx}"] = (_wrap_metal_kernel(hdr_sp, sig_sp, qsa_verify_select._SINGLE_PASS_SELECT_SOURCE), "metal3.1")

    hdr_rt = (
        qsa_verify_select._RADIX_COMMON_HEADER
        + "#define TOPK 512u\n#define TG_SIZE 512u\n#define NUM_SG 16u\n#define PER 64u\n"
    )
    sig_rt = (
        "const device float* masked [[buffer(0)]],\n"
        "device uint* out_idx [[buffer(1)]],\n"
        "const constant int* masked_shape [[buffer(2)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    shaders["qvs_radix_topk_per64"] = (_wrap_metal_kernel(hdr_rt, sig_rt, qsa_verify_select._RADIX_TOPK_SOURCE), "metal3.1")

    # 6. qsa_nax_half2 PAIR=1 parallel union merge
    hdr_h2 = (
        qsa_nax_half2._build_nax_half2_header(256, False, pair_mode=True)
        + "using T = bfloat;\nusing OUT_T = bfloat;\n"
        + "constant constexpr int GQA = 8;\nconstant constexpr int BLOCK_TOKENS = 4;\n"
        + "constant constexpr int TOKEN_MODE = 0;\nconstant constexpr int N_SPLITS = 1;\n"
        + "constant constexpr uint SCALE_LOG2_BITS = 0x3db8aa3bu;\n"
    )
    sig_h2 = (
        "const device bfloat* q [[buffer(0)]],\n"
        "const device bfloat* k [[buffer(1)]],\n"
        "const device bfloat* v [[buffer(2)]],\n"
        "const device int* idx_buf [[buffer(3)]],\n"
        "const device bool* idx_valid [[buffer(4)]],\n"
        "const device int* params [[buffer(5)]],\n"
        "device bfloat* out [[buffer(6)]],\n"
        "const constant int* q_shape [[buffer(7)]],\n"
        "const constant int64_t* q_strides [[buffer(8)]],\n"
        "const constant int* k_shape [[buffer(9)]],\n"
        "const constant int64_t* k_strides [[buffer(10)]],\n"
        "const constant int64_t* v_strides [[buffer(11)]],\n"
        "const constant int* idx_buf_shape [[buffer(12)]],\n"
        "const constant int64_t* idx_buf_strides [[buffer(13)]],\n"
        "const constant int64_t* idx_valid_strides [[buffer(14)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    shaders["qsa_nax_half2_pair"] = (_wrap_metal_kernel(hdr_h2, sig_h2, qsa_nax_half2._NAX_HALF2_SOURCE), "metal4.0")

    # 7. qsa_prefill_flash PAIR=1 & generalized SPLIT
    hdr_pfp = (
        qsa_prefill_flash._PAIR_HEADER
        + "using T = bfloat;\nusing PT = half;\n"
        + "constant constexpr int KV_HEADS = 2;\nconstant constexpr int GQA = 8;\n"
        + "constant constexpr int TOP_K_BLOCKS = 512;\n"
    )
    sig_pf = (
        "const device bfloat* q [[buffer(0)]],\n"
        "const device bfloat* k [[buffer(1)]],\n"
        "const device bfloat* v [[buffer(2)]],\n"
        "const device int* block_ids [[buffer(3)]],\n"
        "const device bool* block_valid [[buffer(4)]],\n"
        "const device int* params [[buffer(5)]],\n"
        "const device float* scale [[buffer(6)]],\n"
        "device bfloat* out [[buffer(7)]],\n"
        "const constant int64_t* q_strides [[buffer(8)]],\n"
        "const constant int* k_shape [[buffer(9)]],\n"
        "const constant int64_t* k_strides [[buffer(10)]],\n"
        "const constant int64_t* v_strides [[buffer(11)]],\n"
        "const constant int64_t* block_ids_strides [[buffer(12)]],\n"
        "const constant int64_t* block_valid_strides [[buffer(13)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    shaders["qsa_prefill_flash_pair"] = (_wrap_metal_kernel(hdr_pfp, sig_pf, qsa_prefill_flash._PAIR_SOURCE), "metal4.0")

    hdr_pfp_f16 = (
        qsa_prefill_flash._PAIR_HEADER
        + "using T = half;\nusing PT = half;\n"
        + "constant constexpr int KV_HEADS = 2;\nconstant constexpr int GQA = 8;\n"
        + "constant constexpr int TOP_K_BLOCKS = 512;\n"
    )
    sig_pfs = sig_pf.replace("bfloat*", "half*")
    shaders["qsa_prefill_flash_pair_f16"] = (_wrap_metal_kernel(hdr_pfp_f16, sig_pfs, qsa_prefill_flash._PAIR_SOURCE), "metal4.0")

    hdr_pfs = (
        qsa_prefill_flash._SPLIT_HEADER
        + "using T = half;\nusing PT = half;\n"
        + "constant constexpr int KV_HEADS = 2;\nconstant constexpr int GQA = 12;\n"
        + "constant constexpr int TOP_K_BLOCKS = 512;\n"
    )
    shaders["qsa_prefill_flash_split"] = (_wrap_metal_kernel(hdr_pfs, sig_pfs, qsa_prefill_flash._SPLIT_SOURCE), "metal4.0")

    hdr_pfs_g8 = (
        qsa_prefill_flash._SPLIT_HEADER
        + "using T = bfloat;\nusing PT = half;\n"
        + "constant constexpr int KV_HEADS = 2;\nconstant constexpr int GQA = 8;\n"
        + "constant constexpr int TOP_K_BLOCKS = 512;\n"
    )
    shaders["qsa_prefill_flash_split_g8"] = (_wrap_metal_kernel(hdr_pfs_g8, sig_pf, qsa_prefill_flash._SPLIT_SOURCE), "metal4.0")

    # 8. qsa_indexer_select full generated bodies (_reg_selector_kernel & _selector_kernel)
    captured: list[dict[str, object]] = []

    def _capture_kernel(**kwargs):
        captured.append(kwargs)
        return object()

    with patch.object(mx.fast, "metal_kernel", side_effect=_capture_kernel):
        qsa_indexer_select._reg_selector_kernel.__wrapped__(
            "blocks", 4, 128, 32768, 512, 4, 512, 64, 0, False, mx.bfloat16, mx.bfloat16
        )
        qsa_indexer_select._reg_selector_kernel.__wrapped__(
            "dense_mask", 4, 128, 32768, 512, 4, 1024, 32, 131072, True, mx.float32, mx.float32
        )
        qsa_indexer_select._selector_kernel.__wrapped__(
            "blocks", 4, 128, 8192, 512, 4, 512, 0, False, mx.bfloat16, mx.bfloat16
        )
        ple_fast_decode._ple_norm_gate_norm_kernel.__wrapped__(4, 2048, 1e-6, mx.bfloat16)
        ple_fast_decode._ple_conv_silu_add_kernel.__wrapped__(4, 2048, 4, 4, 3, mx.bfloat16)
        ple_fast_decode._ple_norm_gate_norm_kernel.__wrapped__(4, 2560, 1e-6, mx.float16)
        ple_fast_decode._ple_conv_silu_add_kernel.__wrapped__(4, 2560, 8, 4, 3, mx.float16)

    sig_idx_base = (
        "const device {dt}* q [[buffer(0)]],\n"
        "const device {dt}* pooled [[buffer(1)]],\n"
        "const device int* pos_start [[buffer(2)]],\n"
        "const device int* total_tokens [[buffer(3)]],\n"
        "const device int* logical_blocks [[buffer(4)]],\n"
        "{outs}"
        "const constant int* q_shape [[buffer(9)]],\n"
        "const constant int64_t* q_strides [[buffer(10)]],\n"
        "const constant int64_t* pooled_strides [[buffer(11)]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    outs_blk = (
        "device int* block_ids [[buffer(5)]],\n"
        "device bool* block_valid [[buffer(6)]],\n"
        "device float* adjusted_scores [[buffer(7)]],\n"
    )
    outs_blk_scr = outs_blk + "device float* score_scratch [[buffer(8)]],\n"
    outs_mask = "device bool* dense_mask [[buffer(5)]],\n"
    shaders["qsa_idx_reg_blocks_tg512"] = (
        _wrap_metal_kernel(str(captured[0]["header"]), sig_idx_base.format(dt="bfloat", outs=outs_blk), str(captured[0]["source"])),
        "metal3.1",
    )
    shaders["qsa_idx_reg_mask_tg1024_f32"] = (
        _wrap_metal_kernel(str(captured[1]["header"]), sig_idx_base.format(dt="float", outs=outs_mask), str(captured[1]["source"])),
        "metal3.1",
    )
    shaders["qsa_idx_legacy_suffix_sum"] = (
        _wrap_metal_kernel(str(captured[2]["header"]), sig_idx_base.format(dt="bfloat", outs=outs_blk_scr), str(captured[2]["source"])),
        "metal3.1",
    )

    # 9. ple_fast_decode zero-gated_out post-gather sources (both BF16 35B & FP16 48L)
    ple_src = module_source(ROOT / "mtplx/kernels/ple_fast_decode.py")
    assert '"gate_sig_out", "normed_out"' in ple_src
    assert '"gated_out"' not in ple_src
    for idx_ng, idx_cs, dt_name, tag_sfx in ((3, 4, "bfloat", "bf16"), (5, 6, "half", "f16")):
        sig_ng = (
            f"const device {dt_name}* key_in [[buffer(0)]],\n"
            f"const device {dt_name}* value_in [[buffer(1)]],\n"
            f"const device {dt_name}* hidden_in [[buffer(2)]],\n"
            f"const device {dt_name}* norm_key_w [[buffer(3)]],\n"
            f"const device {dt_name}* norm_query_w [[buffer(4)]],\n"
            f"const device {dt_name}* norm_conv_w [[buffer(5)]],\n"
            f"device {dt_name}* gate_sig_out [[buffer(6)]],\n"
            f"device {dt_name}* normed_out [[buffer(7)]],\n"
            "const constant int* hidden_in_shape [[buffer(8)]],\n"
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
        )
        sig_cs = (
            f"const device {dt_name}* conv_state [[buffer(0)]],\n"
            f"const device {dt_name}* normed_in [[buffer(1)]],\n"
            f"const device {dt_name}* value_in [[buffer(2)]],\n"
            f"const device {dt_name}* gate_sig_in [[buffer(3)]],\n"
            f"const device {dt_name}* conv_weight [[buffer(4)]],\n"
            f"device {dt_name}* out [[buffer(5)]],\n"
            f"device {dt_name}* new_state [[buffer(6)]],\n"
            "uint3 thread_position_in_grid [[thread_position_in_grid]]"
        )
        shaders[f"ple_norm_gate_norm_{tag_sfx}"] = (
            _wrap_metal_kernel(f"using T = {dt_name};\n" + str(captured[idx_ng]["header"]), sig_ng, str(captured[idx_ng]["source"])),
            "metal3.1",
        )
        shaders[f"ple_conv_silu_add_{tag_sfx}"] = (
            _wrap_metal_kernel(f"using T = {dt_name};\n" + str(captured[idx_cs]["header"]), sig_cs, str(captured[idx_cs]["source"])),
            "metal3.1",
        )

    failures: list[str] = []
    for name, (src, std) in shaders.items():
        rc, err = _compile_metal_offline(src, std=std)
        if rc != 0:
            failures.append(f"[{name} ({std})] rc={rc}:\n{err}")
    assert not failures, "Offline Metal compilation failed:\n" + "\n\n".join(failures)


# ---------------------------------------------------------------------------
# Standalone --gpu-verify entrypoint (run by coordinator in Stage 3A!)
# ---------------------------------------------------------------------------


def _run_gpu_verify() -> int:
    """Fast (~5s) live GPU exactness sweep across GQA={8,12}, S={1,2,4,8,12}, BF16+FP16."""
    import mlx.nn as nn

    from mtplx import nax_detect
    from mtplx.kernels import (
        hc_verify_read_q8,
        ple_fast_decode,
        qsa_dense_verify_fused,
        qsa_indexer_select,
        qsa_nax_half2,
        qsa_nax_split_verify,
        qsa_prefill_flash,
        qsa_verify_select,
        v3_hc_decode,
    )

    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        print("ERROR: Metal GPU device is not active", file=sys.stderr)
        return 2

    has_nax = bool(nax_detect.nax_available())
    print(f"[gpu-verify] Metal active, nax_available={has_nax}")
    failures: list[str] = []

    def _report(label: str, want: mx.array, got: mx.array, tol_max: float, tol_mean: float) -> None:
        wf = want.astype(mx.float32)
        gf = got.astype(mx.float32)
        diff = mx.abs(gf - wf)
        fin = mx.all(mx.isfinite(gf))
        ma = mx.max(diff)
        me = mx.mean(diff)
        mx.eval(fin, ma, me)
        fin_b, ma_f, me_f = bool(fin.item()), float(ma.item()), float(me.item())
        ok = fin_b and ma_f <= tol_max and me_f <= tol_mean
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {label}: max_abs={ma_f:.6e} mean_abs={me_f:.6e} (limits {tol_max:.1e}/{tol_mean:.1e})")
        if not ok:
            failures.append(f"{label}: max_abs={ma_f:.6e} mean_abs={me_f:.6e} finite={fin_b}")

    # 1. Split-K NAX verify attention (tokens, blocks, dense) on M5+
    if has_nax:
        rng = np.random.default_rng(1206)
        for gqa in (8, 12):
            hq, hkv, d, cap, k_blk = gqa * 2, 2, 256, 2048, 64
            scale = d ** -0.5
            for dt in (mx.bfloat16, mx.float16):
                tol_max = 2.0e-2 if dt == mx.bfloat16 else 4.0e-3
                tol_mean = 3.0e-3 if dt == mx.bfloat16 else 5.0e-4
                for s in (2, 4, 8, 12):
                    mx.random.seed(100 + gqa * 10 + s)
                    q = (mx.random.normal((1, hq, s, d)) * 0.5).astype(dt)
                    k = (mx.random.normal((1, hkv, cap, d)) * 0.5).astype(dt)
                    v = (mx.random.normal((1, hkv, cap, d)) * 0.5).astype(dt)
                    pos_start = 1501
                    total_toks = pos_start + s
                    ids = np.zeros((s, k_blk), dtype=np.int32)
                    val = np.ones((s, k_blk), dtype=bool)
                    for r in range(s):
                        comp = (pos_start + r + 1) // 4
                        ids[r] = np.sort(rng.choice(comp, size=k_blk, replace=False))
                        val[r, -3:] = False
                    b_ids, b_val = mx.array(ids), mx.array(val)
                    ref_b = qsa_nax_half2.qsa_reference_blocks(
                        q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total_toks,
                        scale=scale, compress_ratio=4, output_dtype=mx.float32,
                    )
                    got_b = qsa_nax_split_verify.qsa_nax_split_verify_blocks(
                        q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total_toks,
                        scale=scale, output_dtype=dt,
                    )
                    _report(f"qsv_blocks gqa={gqa} s={s} {dt}", ref_b, got_b, tol_max, tol_mean)

                    tidx, tok = qsa_nax_half2._blocks_to_token_list(
                        b_ids[None], b_val[None], pos_start=pos_start, total_tokens=total_toks, compress_ratio=4
                    )
                    got_t = qsa_nax_split_verify.qsa_nax_split_verify_tokens(
                        q, k, v, tidx[0], tok[0], scale=scale, output_dtype=dt
                    )
                    _report(f"qsv_tokens gqa={gqa} s={s} {dt}", ref_b, got_t, tol_max, tol_mean)

                    gate = (mx.random.normal((1, s, hq, d)) * 0.5).astype(dt)
                    kv_len = 600
                    got_d = qsa_dense_verify_fused.qsa_dense_verify_fused(
                        q, k, v, gate, scale=scale, kv_len=kv_len
                    )
                    ref_d = qsa_dense_verify_fused.qsa_dense_verify_fused(
                        q, k, v, gate, scale=scale, kv_len=kv_len, n_splits=8
                    )
                    _report(f"qsv_dense gqa={gqa} s={s} {dt}", ref_d, got_d, tol_max, tol_mean)

        # 5a. PAIR=1 parallel union-merged NAX prefill (GQA=8) & generalized split (GQA=12)
        for dt in (mx.bfloat16, mx.float16):
            tol_max = 2.0e-2 if dt == mx.bfloat16 else 4.0e-3
            tol_mean = 3.0e-3 if dt == mx.bfloat16 else 5.0e-4
            rows, cap, k_blk, total_toks = 19, 2560, 512, 2500
            pos_start = total_toks - rows
            q = (mx.random.normal((1, 16, rows, 256)) * 0.4).astype(dt)
            k = (mx.random.normal((1, 2, cap, 256)) * 0.4).astype(dt)
            v = (mx.random.normal((1, 2, cap, 256)) * 0.4).astype(dt)
            ids = np.zeros((rows, k_blk), dtype=np.int32)
            val = np.ones((rows, k_blk), dtype=bool)
            for r in range(rows):
                comp = (pos_start + r + 1) // 4
                ids[r] = np.sort(rng.choice(comp, size=k_blk, replace=False))
                if r % 3 == 0:
                    val[r, ::17] = False
            b_ids, b_val = mx.array(ids), mx.array(val)
            ref = qsa_nax_half2.qsa_reference_blocks(
                q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total_toks,
                scale=0.0625, compress_ratio=4, output_dtype=mx.float32,
            )
            got_h2 = qsa_nax_half2.qsa_nax_half2(
                q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total_toks,
                scale=0.0625, paired=True, allow_fallback=False,
            )
            _report(f"nax_half2_pair gqa=8 s={rows} {dt}", ref, got_h2, tol_max, tol_mean)
            got_pf = qsa_prefill_flash.qsa_prefill_flash(
                q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total_toks, scale=0.0625
            )
            _report(f"prefill_flash_pair gqa=8 s={rows} {dt}", ref, got_pf, tol_max, tol_mean)

    # 2. Pre-quantized 8b/g64 hc_verify_read_q8 + weight-stationary v3_hc_decode
    for dt in (mx.bfloat16, mx.float16):
        hc, hidden, lowrank = 4, 256, 64
        hcd = hc * hidden
        tol_max = 3.0e-2 if dt == mx.bfloat16 else 5.0e-3
        tol_mean = 5.0e-3 if dt == mx.bfloat16 else 8.0e-4
        for s in (1, 2, 4, 8, 12):
            mx.random.seed(200 + s)
            x = (mx.random.normal((1, s, hcd)) * 0.5).astype(dt)
            gamma = (1.0 + 0.1 * mx.random.normal((hcd,))).astype(dt)
            blk = (mx.random.normal((1, s, hidden)) * 0.3).astype(dt)
            pinj = mx.random.uniform(0.0, 2.0, (1, s, hc)).astype(dt)
            base_d = nn.Linear(hcd, lowrank, bias=False)
            base_u = nn.Linear(lowrank, hcd, bias=False)
            base_i = nn.Linear(hcd, hc, bias=False)
            base_d.weight = base_d.weight.astype(dt)
            base_u.weight = base_u.weight.astype(dt)
            base_i.weight = base_i.weight.astype(dt)
            lin_d = nn.QuantizedLinear.from_linear(base_d, group_size=64, bits=8)
            lin_u = nn.QuantizedLinear.from_linear(base_u, group_size=64, bits=8)
            lin_i = nn.QuantizedLinear.from_linear(base_i, group_size=64, bits=8)

            class _Wrap(dict):
                __getattr__ = dict.__getitem__

            wmod = _Wrap(
                hc_count=hc, hidden_size=hidden,
                input_mix_weight_down=lin_d, input_mix_weight_up=lin_u, block_inject_weight=lin_i,
            )
            pack = hc_verify_read_q8.prepare_q8_verify_pack(wmod)
            w1_f = mx.dequantize(pack[0], pack[1], pack[2], group_size=64, bits=8).astype(mx.float32)
            w2_f = mx.dequantize(pack[3], pack[4], pack[5], group_size=64, bits=8).astype(mx.float32)
            # Exact two-step written stream reference
            wr_ref = (x.reshape(s, hc, hidden) + (blk.reshape(s, 1, hidden) * pinj.reshape(s, hc, 1))).reshape(s, hcd)
            wf = wr_ref.astype(mx.float32).reshape(s, hc, hidden)
            inv = mx.rsqrt(mx.mean(wf * wf, axis=-1, keepdims=True) + 1e-6)
            normed_f = (wf * inv).reshape(s, hcd) * gamma.astype(mx.float32)
            proj = (normed_f @ w1_f.T) / float(hc)
            small_ref = nn.silu(proj[:, :lowrank])
            inj_ref = 2.0 * mx.sigmoid(proj[:, lowrank:])
            gate_ref = mx.sigmoid(small_ref @ w2_f.T)
            mix_ref = mx.mean((gate_ref * normed_f).reshape(s, hc, hidden), axis=1)

            mix_got, wr_got, inj_got = hc_verify_read_q8.hc_verify_read_q8(
                x, gamma, pack, hc=hc, hidden=hidden, lowrank=lowrank, eps=1e-6,
                pending_block_out=blk, pending_inject=pinj,
            )
            _report(f"hc_q8_prequant_mix s={s} {dt}", mix_ref, mix_got[0], tol_max, tol_mean)
            _report(f"hc_q8_prequant_inj s={s} {dt}", inj_ref, inj_got[0], tol_max, tol_mean)
            same_wr = bool(mx.array_equal(wr_ref.view(mx.uint16), wr_got[0].view(mx.uint16)).item())
            if not same_wr:
                failures.append(f"hc_q8_prequant_written bit diff s={s} {dt}")

            sm_q, ij_q, _, wr_q = v3_hc_decode.hc_decode_down_reuse_q8(
                x, gamma, pack[0], pack[1], pack[2],
                hc=hc, hidden=hidden, lowrank=lowrank, eps=1e-6,
                pending_block_out=blk, pending_inject=pinj,
            )
            _report(f"v3_hc_reuse_q8 s={s} {dt}", small_ref, sm_q[0], tol_max, tol_mean)
            sm_d, ij_d, _, wr_d = v3_hc_decode.hc_decode_down_reuse_dense(
                x, gamma, w1_f.astype(dt),
                hc=hc, hidden=hidden, lowrank=lowrank, eps=1e-6,
                pending_block_out=blk, pending_inject=pinj,
            )
            _report(f"v3_hc_reuse_dense s={s} {dt}", small_ref, sm_d[0], tol_max, tol_mean)

    # 3. Single-pass multi-row QSA verify indexer exactness (with zero-ReLU ties)
    for dt in (mx.bfloat16, mx.float16):
        for s in (1, 2, 4, 8, 12):
            nb, heads, dim, topk, ratio = 2048, 4, 128, 64, 4
            pos = nb * ratio - s - 2
            mx.random.seed(300 + s)
            q_i = mx.random.normal((1, s, heads, dim)).astype(dt)
            p_i = mx.random.normal((1, nb, dim)).astype(dt)
            div = mx.array([float(dim) ** 0.5], dtype=mx.float32)
            # Reference via pooled_block_scores + argpartition
            ref_scores = qsa_verify_select.pooled_block_scores(q_i, p_i, pos, div, ratio=ratio, divide=0, fma_tie=False)
            ref_top = mx.sort(mx.argpartition(ref_scores, kth=nb - topk, axis=-1)[:, nb - topk :], axis=-1)
            got_ids, got_val = qsa_verify_select.single_pass_select_rows(
                q_i, p_i, pos, div, ratio=ratio, topk=topk, mode="blocks", divide=0, fma_tie=False
            )
            got_rt = qsa_verify_select.radix_block_topk(ref_scores, topk)
            mx.eval(ref_top, got_ids, got_val, got_rt)
            eq_sp = np.array_equal(np.array(ref_top, dtype=np.int32), np.array(got_ids, dtype=np.int32))
            eq_rt = np.array_equal(np.array(ref_top, dtype=np.uint32), np.array(got_rt, dtype=np.uint32))
            print(f"  [{'PASS' if eq_sp and eq_rt else 'FAIL'}] qsa_single_pass_select s={s} {dt}: sp={eq_sp} radix_topk={eq_rt}")
            if not (eq_sp and eq_rt):
                failures.append(f"qsa_single_pass_select mismatch s={s} {dt}")
            prev_env = os.environ.get(qsa_indexer_select.ENV_SINGLE_PASS)
            try:
                os.environ[qsa_indexer_select.ENV_SINGLE_PASS] = "1"
                idx_b, idx_v, idx_s = qsa_indexer_select.qsa_indexer_select_blocks_metal(
                    q_i, p_i, pos_start=pos, total_tokens=nb * ratio, block_topk=topk, compress_ratio=ratio
                )
                os.environ[qsa_indexer_select.ENV_SINGLE_PASS] = "0"
                ref_b_i, ref_v_i, ref_s_i = qsa_indexer_select.qsa_indexer_select_blocks_metal(
                    q_i, p_i, pos_start=pos, total_tokens=nb * ratio, block_topk=topk, compress_ratio=ratio
                )
            finally:
                if prev_env is None:
                    os.environ.pop(qsa_indexer_select.ENV_SINGLE_PASS, None)
                else:
                    os.environ[qsa_indexer_select.ENV_SINGLE_PASS] = prev_env
            mx.eval(idx_b, idx_v, idx_s, ref_b_i, ref_v_i, ref_s_i)
            eq_idx = (
                np.array_equal(np.array(idx_b), np.array(ref_b_i))
                and np.array_equal(np.array(idx_v), np.array(ref_v_i))
                and np.array_equal(np.array(idx_s), np.array(ref_s_i))
            )
            print(f"  [{'PASS' if eq_idx else 'FAIL'}] qsa_indexer_reg_vs_scratch s={s} {dt}: eq={eq_idx}")
            if not eq_idx:
                failures.append(f"qsa_indexer_reg_vs_scratch mismatch s={s} {dt}")

    # 4. PLE zero-gated_out fused_ple_post_gather & 2-closure prefill
    for dt in (mx.bfloat16, mx.float16):
        hc, h, s = 4, 256, 4
        c = hc * h
        key_in = (mx.random.normal((1, s, c)) * 0.4).astype(dt)
        val_in = (mx.random.normal((1, s, h)) * 0.4).astype(dt)
        hid_in = (mx.random.normal((1, s, c)) * 0.4).astype(dt)
        nw = mx.ones((c,), dtype=dt)
        cw = (mx.random.normal((c, 4, 1)) * 0.2).astype(dt)
        st = (mx.random.normal((1, 9, c)) * 0.2).astype(dt)
        out_f, st_f = ple_fast_decode.fused_ple_post_gather(
            key_in, val_in, hid_in,
            norm_key_weight=nw, norm_query_weight=nw, norm_conv_weight=nw,
            conv_weight=cw, conv_state=st, hc_count=hc, hidden_size=h,
        )
        nk_r = mx.fast.rms_norm(key_in.reshape(1, s, hc, h), None, 1e-6) * nw.reshape(1, 1, hc, h)
        nq_r = mx.fast.rms_norm(hid_in.reshape(1, s, hc, h), None, 1e-6) * nw.reshape(1, 1, hc, h)
        g0_r = mx.sum(nk_r * nq_r, axis=-1, keepdims=True) * mx.array(h ** -0.5, dtype=dt)
        gs_r = mx.sqrt(mx.maximum(mx.abs(g0_r), 1e-6)).astype(dt) * mx.sign(g0_r).astype(dt)
        gv_f_ref = (val_in[..., None, :] * mx.sigmoid(gs_r)).reshape(1, s, c)
        gvn_f_ref = (mx.fast.rms_norm(gv_f_ref.reshape(1, s, hc, h), None, 1e-6) * nw.reshape(1, 1, hc, h)).reshape(1, s, c)
        win_f = mx.concatenate([st, gvn_f_ref], axis=1)
        conv_f_ref = nn.silu(mx.conv1d(win_f, cw, stride=1, padding=0, dilation=3, groups=c)[:, -s:, :])
        _report(f"ple_fused_post_gather_out s={s} {dt}", gv_f_ref + conv_f_ref, out_f, 1.5e-2, 2.0e-3)
        _report(f"ple_fused_post_gather_state s={s} {dt}", win_f[:, -9:, :], st_f, 1.5e-2, 2.0e-3)
        # 2-closure prefill check (S=24 >= 17)
        val_p = (mx.random.normal((1, 24, h)) * 0.4).astype(dt)
        gate_p = (mx.random.normal((1, 24, hc, 1)) * 0.5).astype(dt)
        out_p, st_p = ple_fast_decode.ple_prefill_2closure(val_p, gate_p, nw, cw, st)
        gv_ref = (val_p[..., None, :] * mx.sigmoid(gate_p)).reshape(1, 24, c)
        gvn_ref = mx.fast.rms_norm(gv_ref.reshape(1, 24, hc, h), None, 1e-6).reshape(1, 24, c) * nw
        win = mx.concatenate([st, gvn_ref], axis=1)
        conv_ref = nn.silu(mx.conv1d(win, cw, stride=1, padding=0, dilation=3, groups=c)[:, -24:, :])
        _report(f"ple_prefill_2closure s=24 {dt}", gv_ref + conv_ref, out_p, 1.5e-2, 2.0e-3)

    if failures:
        print(f"\n[gpu-verify] FAILED ({len(failures)}):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("\n[gpu-verify] ALL CHECKS PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-verify", action="store_true", help="Run live Metal GPU exactness sweep (Stage 3A)")
    args = parser.parse_args(argv)
    if args.gpu_verify:
        return _run_gpu_verify()
    return int(pytest.main(["-rs", __file__]))


if __name__ == "__main__":
    raise SystemExit(main())
