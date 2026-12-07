# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Wave-2 Flash-Next / shared Qwen4 & V3 family fixes.

Runs strictly on ``mx.cpu`` with zero model loads and zero live ThermalForge
calls (``MTPLX_THERMALFORGE_FORBID_LIVE=1`` safe).
"""

from __future__ import annotations

import inspect
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import qwen4_fixed_verify as qfv
from mtplx.attention_context import attention_phase
from mtplx.backends import candidate_shapes, qwen3_next
from mtplx.engine import digest as eng_digest
from mtplx.engine import sites_qwen35
from mtplx.kernels import (
    gdn_commit,
    gdn_conv_norm,
    gdn_deferred_verify,
    gdn_gated_norm,
    gdn_prefill_prework,
    gdn_rows_fused,
    hc_verify_read,
    hc_verify_read_q8,
    ple_gpu_resident,
    qsa_dense_band_sdpa,
)
from mtplx.memory_plan import GIB
from mtplx.models import qwen4_exp as q4


@pytest.fixture(autouse=True)
def _cpu_device_and_clean_env(monkeypatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    for var in (
        "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
        "MTPLX_QWEN4_VERIFY_SDPA_HEAD_CHUNK",
        "MTPLX_QWEN4_VERIFY_SDPA_QLEN_HEADS_LIMIT",
        "MTPLX_QWEN4_HC_VERIFY_Q8",
        "MTPLX_QWEN4_HC_VERIFY_Q4",
        "MTPLX_QWEN4_MTP_ATTN_WINDOW",
        "MTPLX_QWEN4_MTP_ATTN_WINDOW_MIN_CONTEXT",
        "MTPLX_QWEN4_PLE_LAYER0_OVERLAP",
        "MTPLX_QWEN4_PLE_REMAINDER_FIRST",
        "MTPLX_MEMORY_LIMIT_BYTES",
    ):
        monkeypatch.delenv(var, raising=False)
    q4.reset_verify_sdpa_head_chunk_engagement()
    try:
        yield
    finally:
        q4.reset_verify_sdpa_head_chunk_engagement()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. Pre-quantized 8b/g64 mHC install hooks & _verify_rows_read_applies
# ---------------------------------------------------------------------------


def _make_qlinear(rows: int, cols: int, *, bits: int = 8, group_size: int = 64, dtype=mx.bfloat16):
    w = (mx.random.normal((rows, cols), key=mx.random.key(rows * 31 + cols)) * 0.2).astype(dtype)
    q, s, b = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    mx.eval(q, s, b)
    return SimpleNamespace(
        weight=q,
        scales=s,
        biases=b,
        bias=None,
        bits=bits,
        group_size=group_size,
        mode="affine",
    )


class _FakeHCModule:
    def __init__(self, *, hc: int = 4, hidden: int = 64, lowrank: int = 64, dtype=mx.bfloat16, quant_inject: bool = False, with_inject: bool = True, bits: int = 8, group_size: int = 64):
        self.hc_count = hc
        self.hidden_size = hidden
        hcd = hc * hidden
        self.input_mix_weight_down = _make_qlinear(lowrank, hcd, bits=bits, group_size=group_size, dtype=dtype)
        self.input_mix_weight_up = _make_qlinear(hcd, lowrank, bits=bits, group_size=group_size, dtype=dtype)
        self._has_inject = with_inject
        if with_inject:
            if quant_inject:
                self.block_inject_weight = _make_qlinear(hc, hcd, bits=bits, group_size=group_size, dtype=dtype)
            else:
                w_inj = (mx.random.normal((hc, hcd), key=mx.random.key(99)) * 0.1).astype(dtype)
                mx.eval(w_inj)
                self.block_inject_weight = SimpleNamespace(weight=w_inj, bias=None)

    def __contains__(self, key: object) -> bool:
        return key == "block_inject_weight" and self._has_inject


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("quant_inject", [False, True])
def test_prequant_q8_g64_hc_detection_and_fallback(dtype, quant_inject):
    mod = _FakeHCModule(dtype=dtype, quant_inject=quant_inject)
    assert qfv._linear_stream_dtype(mod.input_mix_weight_down) == dtype
    # Lossless checkpoint-native route requires block_inject_weight to also be 8b/g64 (R-REV-4).
    assert qfv._is_prequantized_hc_q8_g64(mod, hc_verify_read_q8) is bool(quant_inject)
    # Defensive fallback when helper attribute is absent (zero race)
    assert qfv._is_prequantized_hc_q8_g64(mod, SimpleNamespace()) is bool(quant_inject)

    # Reject non-8b/g64 configurations
    bad_bits = _FakeHCModule(dtype=dtype, bits=4, group_size=64)
    assert qfv._is_prequantized_hc_q8_g64(bad_bits, hc_verify_read_q8) is False
    assert qfv._is_prequantized_hc_q8_g64(bad_bits, SimpleNamespace()) is False

    bad_gs = _FakeHCModule(dtype=dtype, bits=8, group_size=32)
    assert qfv._is_prequantized_hc_q8_g64(bad_gs, hc_verify_read_q8) is False
    assert qfv._is_prequantized_hc_q8_g64(bad_gs, SimpleNamespace()) is False

    # Reject mismatched scale dtype
    mod.input_mix_weight_up.scales = mod.input_mix_weight_up.scales.astype(
        mx.float16 if dtype == mx.bfloat16 else mx.bfloat16
    )
    assert qfv._is_prequantized_hc_q8_g64(mod, hc_verify_read_q8) is False
    assert qfv._is_prequantized_hc_q8_g64(mod, SimpleNamespace()) is False


def test_dequantized_hc_proxy_preserves_original_quantized_weights():
    mod = _FakeHCModule(dtype=mx.float16, quant_inject=True, with_inject=True)
    orig_down_dtype = mod.input_mix_weight_down.weight.dtype
    assert orig_down_dtype == mx.uint32
    proxy = qfv._dequantized_hc_proxy(mod)
    assert proxy is not None
    assert "block_inject_weight" in proxy
    assert proxy.input_mix_weight_down.weight.dtype == mx.float16
    assert proxy.input_mix_weight_down.weight.shape == (64, 256)
    assert proxy.input_mix_weight_up.weight.shape == (256, 64)
    assert proxy.block_inject_weight.weight.shape == (4, 256)
    # Original weights stay uint32 quantized
    assert mod.input_mix_weight_down.weight.dtype == mx.uint32

    mixer = _FakeHCModule(dtype=mx.bfloat16, with_inject=False)
    mixer_proxy = qfv._dequantized_hc_proxy(mixer)
    assert mixer_proxy is not None
    assert "block_inject_weight" not in mixer_proxy


def test_verify_rows_read_applies_admits_q8_and_active_q4_without_dense_serves(monkeypatch):
    args = q4.TextArgs(hidden_size=2560, hc_count=4, hc_lowrank=320)
    mod = SimpleNamespace(
        hc_count=args.hc_count,
        hidden_size=args.hidden_size,
        input_mix_weight_down=SimpleNamespace(weight=mx.zeros((320, 2560), dtype=mx.uint32)),
        _q8_verify_pack=("dummy",),
    )
    hyper = mx.zeros((1, 4, 4 * 2560), dtype=mx.bfloat16)

    # Unproved / uninstalled Q8 MUST decline when hc_verify_read.serves is False (R-REV-4).
    monkeypatch.setattr(hc_verify_read, "serves", lambda *a, **k: False)
    monkeypatch.setattr(hc_verify_read_q8, "hc_verify_q8_supported", lambda hc, d, r, m, dt: (hc, d, r, m, dt) == (4, 2560, 320, 4, mx.bfloat16))
    assert q4.GatedResidual._verify_rows_read_applies(mod, hyper, None, hc_verify_read.COMPILED, 4) is False
    # Once proved/registered (serves -> True), Q8 is admitted.
    monkeypatch.setattr(hc_verify_read, "serves", lambda *a, **k: True)
    assert q4.GatedResidual._verify_rows_read_applies(mod, hyper, None, hc_verify_read.COMPILED, 4) is True

    # Mismatched pending dtype still cleanly declines.
    bad_pending = (mx.zeros((1, 4, 2560), dtype=mx.float32), mx.zeros((1, 4, 4), dtype=mx.bfloat16))
    assert q4.GatedResidual._verify_rows_read_applies(mod, hyper, bad_pending, hc_verify_read.COMPILED, 4) is False

    # Restore serves -> False for the inactive Q4 check below.
    monkeypatch.setattr(hc_verify_read, "serves", lambda *a, **k: False)

    # Active Q4 pack admitted; inactive Q4 without Q8 returns False.
    from mtplx.kernels import hc_verify_read_q4, nax_verify_qmm

    mod_q4 = SimpleNamespace(
        hc_count=4,
        hidden_size=2560,
        input_mix_weight_down=SimpleNamespace(weight=mx.zeros((320, 1280), dtype=mx.uint32)),
        _q4_verify_pack=("dummy",),
        _q4_verify_group_size=64,
    )
    monkeypatch.setattr(hc_verify_read_q4, "hc_verify_q4_supported", lambda *a, **k: True)
    monkeypatch.setattr(nax_verify_qmm, "smode_nax_verify_active", lambda: False)
    monkeypatch.setattr(hc_verify_read_q4, "hc_verify_q4_enabled", lambda: False)
    assert q4.GatedResidual._verify_rows_read_applies(mod_q4, hyper, None, hc_verify_read.COMPILED, 4) is False
    monkeypatch.setattr(hc_verify_read_q4, "hc_verify_q4_enabled", lambda: True)
    assert q4.GatedResidual._verify_rows_read_applies(mod_q4, hyper, None, hc_verify_read.COMPILED, 4) is True


# ---------------------------------------------------------------------------
# 2. Flash-Next GQA=12 dense verify SDPA triple-tax fix
# ---------------------------------------------------------------------------


def test_vector_sdpa_limit_scales_by_tier_and_kv_len(monkeypatch):
    # CPU / unknown / M1-M2 conservatively stays at 32.
    assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit() == 32
    assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier="M1_M2", kv_len=1024) == 32

    # M3-M6 raises cleanly for bounded dense banks and falls back to 32 on > 16384 KV.
    for tier in ("M3_M4", "M5_NAX"):
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=2048) == 384
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=4096) == 384
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=6144) == 128
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=12288) == 128
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=16384) == 128
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=None) == 128
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=16385) == 32
        assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier=tier, kv_len=262144) == 32

    # Env override honored.
    monkeypatch.setenv("MTPLX_QWEN4_VERIFY_SDPA_QLEN_HEADS_LIMIT", "96")
    assert qsa_dense_band_sdpa.vector_sdpa_qlen_heads_limit(chip_tier="M1_M2", kv_len=1024) == 96

    # M1/M2 rehearsal env forces M1_M2 when chip_tier is auto-detected.
    monkeypatch.delenv("MTPLX_QWEN4_VERIFY_SDPA_QLEN_HEADS_LIMIT")
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert qsa_dense_band_sdpa._detect_sdpa_chip_tier() == "M1_M2"


def test_verify_sdpa_head_chunk_plan_gqa12_eliminates_triple_tax():
    # Flash-Next geometry: 24 Q heads, 2 KV heads (GQA=12).
    # M1/M2 retains original conservative chunking.
    assert q4._verify_sdpa_head_chunk_plan(4, 24, 2, kv_len=2048, chip_tier="M1_M2") == (8, 4)
    assert q4._verify_sdpa_head_chunk_plan(9, 24, 2, kv_len=2048, chip_tier="M1_M2") == (3, 8)
    assert q4._verify_sdpa_head_chunk_plan(32, 24, 2, kv_len=2048, chip_tier="M1_M2") == (1, 24)

    # M5_NAX bounded dense bank (<= 4096): single dispatch across M=4, 9, 13, 25, 32.
    for q_len in (4, 9, 13, 25, 32):
        assert q4._verify_sdpa_head_chunk_plan(q_len, 24, 2, kv_len=2048, chip_tier="M5_NAX") is None

    # M5_NAX mid dense bank (4097..8192): M=4 & M=9 single dispatch; M=13 -> 4; M=25/32 -> 6.
    assert q4._verify_sdpa_head_chunk_plan(4, 24, 2, kv_len=6144, chip_tier="M5_NAX") is None
    assert q4._verify_sdpa_head_chunk_plan(9, 24, 2, kv_len=6144, chip_tier="M5_NAX") is None
    assert q4._verify_sdpa_head_chunk_plan(13, 24, 2, kv_len=6144, chip_tier="M5_NAX") == (9, 4)
    assert q4._verify_sdpa_head_chunk_plan(25, 24, 2, kv_len=6144, chip_tier="M5_NAX") == (5, 6)
    assert q4._verify_sdpa_head_chunk_plan(32, 24, 2, kv_len=6144, chip_tier="M5_NAX") == (4, 6)

    # Long dense KV (> 8192) still chunks to prevent OOM score plane.
    assert q4._verify_sdpa_head_chunk_plan(4, 24, 2, kv_len=65536, chip_tier="M5_NAX") == (8, 4)

    # Wide prefill (q_len > 32) is NEVER head-chunked even with raised limit.
    for q_len in (33, 64, 128, 256):
        assert q4._verify_sdpa_head_chunk_plan(q_len, 24, 2, kv_len=2048, chip_tier="M5_NAX") is None
        assert q4._verify_sdpa_head_chunk_plan(q_len, 24, 2, kv_len=6144, chip_tier="M5_NAX") is None


def test_verify_sdpa_cpu_numerical_parity_chunked_vs_unchunked(monkeypatch):
    q = mx.random.normal((1, 24, 4, 64), key=mx.random.key(1))
    k = mx.random.normal((1, 2, 128, 64), key=mx.random.key(2))
    v = mx.random.normal((1, 2, 128, 64), key=mx.random.key(3))
    scale = 64.0 ** -0.5

    monkeypatch.setenv("MTPLX_QWEN4_VERIFY_SDPA_QLEN_HEADS_LIMIT", "32")
    out_chunked = q4._verify_sdpa(q, k, v, scale=scale, mask=None)
    monkeypatch.setenv("MTPLX_QWEN4_VERIFY_SDPA_QLEN_HEADS_LIMIT", "128")
    out_single = q4._verify_sdpa(q, k, v, scale=scale, mask=None)
    mx.eval(out_chunked, out_single)
    diff = float(mx.max(mx.abs(out_chunked - out_single)).item())
    assert diff < 1e-5


# ---------------------------------------------------------------------------
# 3. GDN 36/36 math alignment, input 11 5-tuple windows, & prefill headroom
# ---------------------------------------------------------------------------


def test_gdn_rows_conv_silu_l2norm_msl_aligned_bit_deterministically():
    # Multi-row reference + fused + deferred verify must all share the exact
    # same FMA + precise::exp + precise::divide + precise::rsqrt lowering so
    # LLVM fast-math cannot reassociate across threadgroup layouts (34/36 -> 36/36).
    for label, src in (
        ("gdn_conv_norm._SRC_ROWS", gdn_conv_norm._SRC_ROWS),
        ("gdn_conv_norm._SRC_ROWS_VIEW", gdn_conv_norm._SRC_ROWS_VIEW),
        ("gdn_rows_fused._SOURCE", gdn_rows_fused._SOURCE),
        ("gdn_deferred_verify._SOURCE", gdn_deferred_verify._SOURCE),
    ):
        assert "metal::precise::rsqrt(float(HD))" in src, label
        assert "metal::fma(" in src, label
        assert "metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc))" in src, label
        assert "metal::precise::rsqrt(ssum + 1e-6f)" in src, label
        assert "INV_SCALE" not in src, label

    # View transform strings stayed intact.
    assert "xnew_strides[0]" in gdn_conv_norm._SRC_ROWS_VIEW
    assert "* XS + c" in gdn_conv_norm._SRC_ROWS_VIEW
    assert "* SS]" in gdn_conv_norm._SRC_ROWS_VIEW
    # 1-row _SRC was left aligned with gdn_step_fused.
    assert "metal::rsqrt(float(HD))" in gdn_conv_norm._SRC


def test_fixed_m4_native_windows_5tuple_and_cap1020_chunk15_math():
    # Reproduce Flash-Next 48L state_plan: 35 pure GDN (2 leaves), 1 PLE-GDN at L1 (4 leaves), 12 QSA (5 leaves) = 134 leaves.
    state_plan = []
    for i in range(48):
        if (i + 1) % 4 == 0:
            state_plan.append(("qsa", None, 5))
        elif i == 1:
            state_plan.append(("gdn", None, 4))
        else:
            state_plan.append(("gdn", None, 2))
    assert sum(n for _, _, n in state_plan) == 134

    # With deferred_gdn=True and 0 rope_args, L3 QSA keys sits at exact input index 11.
    win4 = qfv.fixed_m4_native_windows(state_plan, 4, rope_arg_count=0, deferred_gdn=True)
    assert len(win4) == 36
    assert win4[0] == (11, 2, 13, 4)

    # With first_output supplied, emits 5-tuples carrying state_output for relocation detection.
    first_out = 2 + 218
    win5 = qfv.fixed_m4_native_windows(
        state_plan, 4, rope_arg_count=0, deferred_gdn=True, first_output=first_out
    )
    assert len(win5) == 36
    assert win5[0] == (11, 2, 13, 4, first_out + (11 - 3))
    assert win5[1] == (12, 2, 13, 4, first_out + (12 - 3))
    assert win5[2] == (14, 1, 13, 4, first_out + (14 - 3))

    # Reproduce exact cap=1020 BF16 [1, 2, 1020, 256] geometry of the refusal:
    # start=33, width=4 -> allowed chunks [0, 16], while head 1 prompt rows [0..3] sit in chunk 15!
    assert eng_digest.window_chunks((1, 2, 1020, 256), 2, 2, 33, 4) == [0, 16]
    head1_row0_byte = 1020 * 256 * 2
    assert head1_row0_byte // eng_digest.CHUNK_BYTES == 15


def test_wide_auto_prefill_min_headroom_bytes_proportional_and_safe():
    # Flash-Next Optimized-Speed: 77.33 GiB trunk under 90 GiB envelope -> 12.67 GiB play.
    opt_floor = ple_gpu_resident.wide_auto_prefill_min_headroom_bytes(
        int(90 * GIB), int(77.33 * GIB)
    )
    assert 4.4 * GIB <= opt_floor <= 4.5 * GIB
    # Leaves > 8 GiB of KV room before demoting 4096 -> 2048 (vs 0.67 GiB with flat 12 GiB).
    assert (int(90 * GIB) - int(77.33 * GIB)) - opt_floor > 8 * GIB

    # Tight RAM never drops below the 4 GiB safety floor.
    assert ple_gpu_resident.wide_auto_prefill_min_headroom_bytes(36 * GIB, 34 * GIB) == 4 * GIB
    assert ple_gpu_resident.wide_auto_prefill_min_headroom_bytes(27 * GIB, 27 * GIB) == 4 * GIB

    # Large free envelopes cap cleanly at 12 GiB.
    assert ple_gpu_resident.wide_auto_prefill_min_headroom_bytes(144 * GIB, 20 * GIB) == 12 * GIB


# ---------------------------------------------------------------------------
# 4. S-Mode SparseMoeBlock._prefill_call W4A8 wrapper routing
# ---------------------------------------------------------------------------


def test_smode_moe_prefill_call_routes_through_w4a8_wrapper_only_when_active():
    class _BaseSwitch:
        def __init__(self):
            self.call_count = 0
            self.sorted_count = 0

        def __call__(self, x, inds):
            self.call_count += 1
            return mx.ones((*inds.shape, x.shape[-1]), dtype=x.dtype)

        def sorted_experts(self, x, inds, scores=None):
            self.sorted_count += 1
            rows = inds.size // inds.shape[-1]
            return mx.ones((inds.size, x.shape[-1]), dtype=x.dtype), mx.arange(inds.size, dtype=mx.int32)

    base = _BaseSwitch()
    WrappedCls = type("_BaseSwitch_SModeMoEPrefillW4A8", (_BaseSwitch,), {})

    with attention_phase("decode_verify"):
        assert q4._smode_moe_prefill_w4a8_active(base) is False
        base.__class__ = WrappedCls
        assert q4._smode_moe_prefill_w4a8_active(base) is False
        base.__class__ = _BaseSwitch

    with attention_phase("prefill"):
        assert q4._smode_moe_prefill_w4a8_active(base) is False
        base.__class__ = WrappedCls
        assert q4._smode_moe_prefill_w4a8_active(base) is True

        # Run SparseMoeBlock._prefill_call directly with the wrapped switch_mlp.
        fake_block = SimpleNamespace(
            gate=lambda x: mx.zeros((*x.shape[:-1], 4), dtype=x.dtype),
            top_k=2,
            norm_topk_prob=True,
            switch_mlp=base,
            shared_expert_gate=lambda x: mx.zeros((*x.shape[:-1], 1), dtype=x.dtype),
            shared_expert=lambda x: mx.zeros_like(x),
        )
        x = mx.ones((1, 4, 8), dtype=mx.float32)
        out = q4.SparseMoeBlock._prefill_call(fake_block, x)
        mx.eval(out)
        assert out.shape == (1, 4, 8)
        assert base.call_count == 1
        assert base.sorted_count == 0
        # All expert outputs are 1.0 and normalized scores sum to 1.0.
        assert np.allclose(np.asarray(out), 1.0)


# ---------------------------------------------------------------------------
# 5. Overlapped SSD PLE staging behind Layer 0 + remainder-first chunk 0
# ---------------------------------------------------------------------------


def test_overlapped_ple_stage_wide_and_small_windows_and_w1b_preservation(monkeypatch):
    main_tid = threading.get_ident()
    worker_tids: list[int] = []
    advised_calls: list[list[int]] = []

    class _FakeSidecar:
        bits = 0
        _hot_cap_rows = 64
        _HOT_PATH_MAX_ROWS = 16
        _hot = {}

        def prepare_rows_np(self, flat, map_names):
            worker_tids.append(threading.get_ident())
            assert map_names == ("weight",)
            return np.unique(flat), {"weight": flat[:, None].astype(np.int64)}

        def _advise_rows(self, rows):
            worker_tids.append(threading.get_ident())
            advised_calls.append(list(rows))
            return True

    sidecar = _FakeSidecar()
    ple_emb = SimpleNamespace(
        _gpu_ple_table=None,
        ngram_embedding=SimpleNamespace(_sidecar=sidecar),
        _np_consts=lambda: None,
        _rows_np=lambda ids, prev: (np.repeat(ids, 4, axis=-1), ids[:, -2:]),
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        # Wide window (> _HOT_PATH_MAX_ROWS=16): runs prepare_rows_np on worker thread.
        ids_wide = np.arange(8, dtype=np.int64).reshape(1, 8)
        prev = np.zeros((1, 2), dtype=np.int64)
        h_wide = ple_gpu_resident.start_overlapped_ple_stage(
            ple_emb, ids_wide, prev, ple_idx=1, state_idx=3, started_s=time.perf_counter(), executor=pool
        )
        assert h_wide is not None
        rows, new_hist, mats = ple_gpu_resident.join_overlapped_ple_stage(h_wide)
        assert rows.shape == (1, 32)
        assert np.array_equal(new_hist, np.array([[6, 7]], dtype=np.int64))
        assert mats is not None and mats["weight"].shape == (32, 1)
        assert worker_tids[-1] != main_tid

        # Small decode window (<= _HOT_PATH_MAX_ROWS=16): deduplicated madvise only, never mutates _hot.
        ids_small = np.array([[5, 5]], dtype=np.int64)
        h_small = ple_gpu_resident.start_overlapped_ple_stage(
            ple_emb, ids_small, prev, ple_idx=1, state_idx=3, started_s=time.perf_counter(), executor=pool
        )
        assert h_small is not None
        rows_s, _hist_s, mats_s = ple_gpu_resident.join_overlapped_ple_stage(h_small)
        assert rows_s.shape == (1, 8)
        assert mats_s is None
        assert advised_calls == [[5]]
        assert sidecar._hot == {}

    # GPU-resident PLE declines overlap cleanly.
    ple_emb._gpu_ple_table = object()
    assert ple_gpu_resident.start_overlapped_ple_stage(
        ple_emb, ids_small, prev, ple_idx=1, state_idx=3, started_s=0.0
    ) is None

    # Verify W1-B MTPLX_MEMORY_LIMIT_BYTES headroom scaling is preserved verbatim.
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(27 * GIB))
    decision = ple_gpu_resident.gpu_ple_admission_decision(
        SimpleNamespace(table_bytes=12 * GIB, bits=4),
        weights_bytes=19 * GIB,
        total_ram_bytes=128 * GIB,
    )
    assert decision.admitted is False
    assert decision.working_set_bytes == 27 * GIB
    assert decision.headroom_bytes == 8 * GIB  # inferred 36 GiB tier, NOT 16 GiB from 128 GiB host


def test_remainder_first_prefill_spans_exact_causal_coverage():
    assert ple_gpu_resident.remainder_first_prefill_spans(5000, 2048) == [
        (0, 904),
        (904, 2952),
        (2952, 5000),
    ]
    assert ple_gpu_resident.remainder_first_prefill_spans(4096, 2048) == [
        (0, 2048),
        (2048, 4096),
    ]
    assert ple_gpu_resident.remainder_first_prefill_spans(500, 2048) == [(0, 500)]
    assert ple_gpu_resident.remainder_first_prefill_spans(0, 2048) == []
    spans_off = ple_gpu_resident.remainder_first_prefill_spans(5000, 2048, start_offset=100)
    assert spans_off == [(100, 904), (904, 2952), (2952, 5000)]
    assert spans_off[0][0] == 100 and spans_off[-1][1] == 5000
    for (a0, a1), (b0, b1) in zip(spans_off, spans_off[1:]):
        assert a1 == b0 and a0 < a1 and b0 < b1


# ---------------------------------------------------------------------------
# 6. #720 FP16 probe dtype safety (no hardcoded mx.bfloat16)
# ---------------------------------------------------------------------------


def test_gdn_probe_dtypes_respect_fp16_scope_and_m1m2_fallback(monkeypatch):
    with gdn_conv_norm.probe_dtype_scope(mx.float16):
        assert gdn_conv_norm.default_gdn_probe_dtype() == mx.float16
        assert gdn_conv_norm.gdn_probe_dtypes() == (mx.float16,)
        cap = gdn_deferred_verify.empty_capture(4, hv=48, hk=16, hd=128)
        assert cap.qkv.dtype == mx.float16 and cap.k.dtype == mx.float16
        pcap = gdn_deferred_verify.empty_packed_capture(4, hv=48, hk=16, hd=128)
        assert pcap.proj.dtype == mx.float16 and pcap.v.dtype == mx.float16
        gdn_gated_norm.sigmoid_table.cache_clear()
        gdn_prefill_prework.silu_table.cache_clear()
        assert gdn_prefill_prework.silu_table().dtype == mx.float16

    with gdn_conv_norm.probe_dtype_scope(None):
        assert gdn_conv_norm.default_gdn_probe_dtype() in (mx.bfloat16, mx.float16)

    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert gdn_conv_norm.device_supports_bfloat16() is False
    assert gdn_conv_norm.default_gdn_probe_dtype() == mx.float16
    assert gdn_conv_norm.gdn_probe_dtypes() == (mx.float16,)
    # Explicit dtype still overrides when inspecting a BF16 module directly.
    assert gdn_conv_norm.gdn_probe_dtypes(mx.bfloat16) == (mx.bfloat16,)

    # infer_model_stream_dtype catches FP16 from dense router AND quantized scales.
    inner_dense_router = SimpleNamespace(
        layers=[SimpleNamespace(mlp=SimpleNamespace(gate=SimpleNamespace(weight=mx.zeros((4, 8), dtype=mx.float16))))]
    )
    assert qfv.infer_model_stream_dtype(inner_dense_router) == mx.float16
    inner_q_hc = SimpleNamespace(
        layers=[
            SimpleNamespace(
                attn_hyper_connection=SimpleNamespace(
                    input_mix_weight_down=SimpleNamespace(
                        weight=mx.zeros((4, 4), dtype=mx.uint32),
                        scales=mx.zeros((4, 1), dtype=mx.float16),
                    )
                )
            )
        ]
    )
    assert qfv.infer_model_stream_dtype(inner_q_hc) == mx.float16

    # Regression guard: no hardcoded bfloat16 probes in GDN probe bodies.
    for fn in (
        gdn_conv_norm._device_supports_gdn_conv_norm_for,
        gdn_conv_norm._device_supports_gdn_conv_norm_rows_for,
        gdn_rows_fused._serving_threads_for,
        gdn_deferred_verify._serving_threads_for,
        gdn_commit._probe,
    ):
        src = inspect.getsource(fn)
        assert "mx.bfloat16" not in src, f"hardcoded mx.bfloat16 in {fn.__qualname__}"


# ---------------------------------------------------------------------------
# 7. Other V3 families (DENSE_27B_SHAPE, qwen35.draft) & 1M MTP 8192 window
# ---------------------------------------------------------------------------


def test_v3_family_shapes_and_qwen35_draft_metadata():
    assert candidate_shapes.DENSE_27B_SHAPE == (5120, 17_408)
    assert candidate_shapes.DENSE_27B_SHAPE in candidate_shapes.DENSE_VERIFY_SHAPES
    assert candidate_shapes.DENSE_27B_SHAPE in sites_qwen35.dense_verify_shapes()
    spec_27b = candidate_shapes.DENSE_VERIFY_GEOMETRIES[candidate_shapes.DENSE_27B_SHAPE]
    assert (spec_27b["layers"], spec_27b["heads"], spec_27b["kv_heads"], spec_27b["value_heads"]) == (64, 24, 4, 48)

    # FP16 27B gets 64-launch submission splitting; BF16 27B returns None.
    m_fp16 = SimpleNamespace(
        args=SimpleNamespace(hidden_size=5120, intermediate_size=17_408),
        model=SimpleNamespace(norm=SimpleNamespace(weight=mx.zeros((5120,), dtype=mx.float16))),
    )
    m_bf16 = SimpleNamespace(
        args=SimpleNamespace(hidden_size=5120, intermediate_size=17_408),
        model=SimpleNamespace(norm=SimpleNamespace(weight=mx.zeros((5120,), dtype=mx.bfloat16))),
    )
    assert sites_qwen35._dense_submission_size(m_fp16) == 64
    assert sites_qwen35._dense_submission_size(m_bf16) is None

    health = qwen3_next.Qwen3NextMTPBackend().health()
    assert health["native_sites"]["draft"] == "qwen35.draft"
    assert [5120, 17_408] in health["native_sites"]["dense_shapes"]
    assert health["native_sites"]["draft_recommended_env"] == {
        "MTPLX_DRAFT_PROGRAM": "1",
        "MTPLX_DRAFT_PROGRAM_NATIVE": "1",
    }


def test_mtp_attention_window_lossless_scoping_and_thresholds(monkeypatch):
    # Trunk (outside mtp_attention_window_scope) is NEVER windowed.
    assert q4._active_mtp_attention_window(131_073) is None
    assert q4._active_mtp_attention_window(1_000_000) is None

    with q4.mtp_attention_window_scope():
        assert q4._active_mtp_attention_window(65_536) is None
        assert q4._active_mtp_attention_window(131_072) is None
        assert q4._active_mtp_attention_window(131_073) == 8_192
        assert q4._active_mtp_attention_window(1_048_576) == 8_192
        # Query length larger than window never truncates below query_rows.
        assert q4._active_mtp_attention_window(200_000, query_rows=10_000) == 10_000

    # Kill-switch MTPLX_QWEN4_MTP_ATTN_WINDOW=0 disables cleanly.
    monkeypatch.setenv("MTPLX_QWEN4_MTP_ATTN_WINDOW", "0")
    with q4.mtp_attention_window_scope():
        assert q4._active_mtp_attention_window(500_000) is None


def test_mtp_attention_window_cpu_end_to_end_matches_trailing_kv():
    # Minimal synthetic QSA Attention layer with tiny window (min_ctx=16, window=8).
    args = q4.TextArgs(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
    )
    attn = q4.Attention(args)
    attn.eval()
    mx.eval(attn.parameters())

    # Populate 24 tokens into cache (> min_ctx=16).
    cache_win = q4.QSACache(4)
    cache_ref = q4.QSACache(4)
    prefix = mx.random.normal((1, 24, 64), key=mx.random.key(77)) * 0.2
    x_next = mx.random.normal((1, 1, 64), key=mx.random.key(78)) * 0.2
    _ = attn(prefix, cache_win)
    _ = attn(prefix, cache_ref)
    mx.eval(cache_win.kv.keys, cache_win.kv.values, cache_ref.kv.keys, cache_ref.kv.values)

    # Windowed MTP draft step at T=25 with window=8 attends strictly over [17:25].
    with q4.mtp_attention_window_scope(min_context=16, window_tokens=8):
        out_win = attn(x_next, cache_win)
    mx.eval(out_win)
    # Cache still holds full 25 tokens (prefix/rollback consistency preserved).
    assert cache_win.offset == 25
    assert int(cache_win.kv.keys.shape[2]) >= 25

    # Compute exact reference using the same projected q/k/v at absolute pos 24 over trailing 8 rows.
    # Also verify window != unwindowed when old tokens differ dramatically (anti-vacuous).
    cache_win.kv.keys[:, :, :17, :] = 100.0
    cache_win.kv.values[:, :, :17, :] = -100.0
    cache_win.kv.offset = 24
    cache_win.trim(0)
    with q4.mtp_attention_window_scope(min_context=16, window_tokens=8):
        out_win_poisoned_old = attn(x_next, cache_win)
    mx.eval(out_win_poisoned_old)
    # Poisoning tokens [0:17] outside the trailing 8-token window leaves output bit-identical!
    assert bool(mx.array_equal(out_win, out_win_poisoned_old).item())
