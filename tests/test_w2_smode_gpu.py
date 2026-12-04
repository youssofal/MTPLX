# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Live M5 Max Metal GPU Verification & Provisional Long-Context Benchmark Suite for W2-7 S-Mode.

Run strictly under the Law-5 GPU lock:
  python3 /Users/youssof/Projects/MTPLX-release/mtplx/outputs/v3-plan-20261203/run_with_gpu_lock.py \
      pytest -v -s tests/test_w2_smode_gpu.py
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
import re
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from mtplx.engine.contracts import ChipTier, ComputeMode, ExecutionProfile, KvLayout
from mtplx.smode import (
    KV_MODE_LOSSLESS,
    KV_MODE_ROT_INT8,
    KV_MODE_ROT_K5V4,
    MODEL_FAMILY_DENSE_FULL_KV,
    MODEL_FAMILY_QSA_SPARSE,
    PrefillW4A8RefusedError,
    QSA_INDEX_MODE_OFF,
    QSA_INDEX_MODE_ROT_INT8,
    SModeDisabledError,
    SModeProfile,
    VISION_PRECISION_BF16_UNTOUCHED,
    VISION_PRECISION_FP16_UNTOUCHED,
    assert_smode_zero_leak,
    build_smode_profile,
    build_smode_profile_from_execution_profile,
    evaluate_relaxed_speculative_acceptance,
    kl_divergence_from_logits,
    reset_smode_telemetry,
    select_kv_num_splits,
    smode_bytes_allocated,
    smode_pipelines_built,
    smode_telemetry_snapshot,
)
from mtplx.smode.compare_runner import (
    ArmOutcome,
    ConcurrentArmError,
    format_compare_receipt_markdown,
    run_paired_kv_compare,
    run_paired_qsa_compare,
    run_sequential_compare,
)
from mtplx.smode.gdn_state_dv import (
    dequantize_gdn_state_dv,
    quantize_gdn_state_dv,
    reset_gdn_dv_caches,
)
from mtplx.smode.kv_tiered_rot import (
    TieredRotKVCache,
    quantize_kv_pages_rot_int8_gpu,
    quantize_kv_pages_rot_k5v4_gpu,
    reset_kv_tiered_rot_caches,
    smode_kv_rot_int8_attention,
    smode_kv_rot_k5v4_attention,
)
from mtplx.smode.prefill_w4a8 import (
    ExecutionPhase,
    pack_affine_weights_u32,
    prefill_w4a8_linear,
    quantize_activations_int8_gpu,
    reset_prefill_w4a8_caches,
    should_use_prefill_w4a8,
)
from mtplx.smode.qsa_index_rot8 import (
    QsaRot8Mirror,
    measure_qsa_rot8_quality,
    qsa_fp32_reference_scores,
    reset_qsa_rot8_caches,
)


def _clear_mlx_cache() -> None:
    mx.synchronize()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def _wht_cpu_reference(x: np.ndarray) -> np.ndarray:
    """Exact 32-lane SIMD WHT mirror of mtplx::wht_d128_inplace / wht_d256_inplace."""
    d = x.shape[-1]
    assert d in (128, 256)
    epl = d // 32
    lanes = x.astype(np.float32).reshape(-1, 32, epl).copy()
    if epl == 4:
        a0 = lanes[:, :, 0] + lanes[:, :, 1]
        a1 = lanes[:, :, 0] - lanes[:, :, 1]
        a2 = lanes[:, :, 2] + lanes[:, :, 3]
        a3 = lanes[:, :, 2] - lanes[:, :, 3]
        lanes[:, :, 0] = a0 + a2
        lanes[:, :, 1] = a1 + a3
        lanes[:, :, 2] = a0 - a2
        lanes[:, :, 3] = a1 - a3
    else:
        s0 = lanes[:, :, 0] + lanes[:, :, 1]
        s1 = lanes[:, :, 0] - lanes[:, :, 1]
        s2 = lanes[:, :, 2] + lanes[:, :, 3]
        s3 = lanes[:, :, 2] - lanes[:, :, 3]
        s4 = lanes[:, :, 4] + lanes[:, :, 5]
        s5 = lanes[:, :, 4] - lanes[:, :, 5]
        s6 = lanes[:, :, 6] + lanes[:, :, 7]
        s7 = lanes[:, :, 6] - lanes[:, :, 7]
        t0, t1 = s0 + s2, s1 + s3
        t2, t3 = s0 - s2, s1 - s3
        t4, t5 = s4 + s6, s5 + s7
        t6, t7 = s4 - s6, s5 - s7
        lanes[:, :, 0], lanes[:, :, 1] = t0 + t4, t1 + t5
        lanes[:, :, 2], lanes[:, :, 3] = t2 + t6, t3 + t7
        lanes[:, :, 4], lanes[:, :, 5] = t0 - t4, t1 - t5
        lanes[:, :, 6], lanes[:, :, 7] = t2 - t6, t3 - t7

    lane_ids = np.arange(32)
    for shift in range(5):
        mask = 1 << shift
        partners = lanes[:, lane_ids ^ mask, :]
        signs = np.where((lane_ids & mask) != 0, -1.0, 1.0).astype(np.float32)[None, :, None]
        lanes = partners + signs * lanes
    lanes *= np.float32(1.0 / math.sqrt(d))
    return lanes.reshape(x.shape)


# ===========================================================================
# 1. Zero-Leak Lossless Isolation (P1-15), Immutability, Family Matrix & Law 1
# ===========================================================================


def test_smode_import_does_not_touch_mlx_in_lossless_process() -> None:
    """Importing mtplx.smode in a fresh lossless process must not import mlx or build pipelines."""
    code = (
        "import sys, mtplx.smode as sm; "
        "assert 'mlx' not in sys.modules, f'mlx imported eagerly: {list(sys.modules)}'; "
        "p = sm.build_smode_profile(sm.ComputeMode.LOSSLESS, model_type='qwen3_5_moe', chip_tier=sm.profile.ChipTier.M5_NAX, is_dual_die=False); "
        "assert p.is_lossless; "
        "sm.assert_smode_zero_leak(); "
        "assert sm.smode_pipelines_built() == 0; "
        "assert sm.smode_bytes_allocated() == 0; "
        "print('ZERO_LEAK_SUBPROCESS_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "ZERO_LEAK_SUBPROCESS_OK" in proc.stdout


def test_lossless_zero_leak_isolation_all_entrypoints() -> None:
    """P1-15: Full lossless run + every S-Mode entrypoint refuses LOSSLESS with 0 pipelines & 0 bytes."""
    reset_kv_tiered_rot_caches()
    reset_qsa_rot8_caches()
    reset_prefill_w4a8_caches()
    reset_gdn_dv_caches()
    reset_smode_telemetry()

    dense_lossless = build_smode_profile(ComputeMode.LOSSLESS, model_type="qwen3_5_moe")
    qsa_lossless = build_smode_profile(ComputeMode.LOSSLESS, model_type="qwen4_exp")

    # Run a genuine lossless MLX GPU attention + linear workload
    rng = np.random.default_rng(101)
    q_mx = mx.array(rng.standard_normal((1, 8, 1, 128)).astype(np.float16), dtype=mx.bfloat16)
    k_mx = mx.array(rng.standard_normal((1, 2, 512, 128)).astype(np.float16), dtype=mx.bfloat16)
    v_mx = mx.array(rng.standard_normal((1, 2, 512, 128)).astype(np.float16), dtype=mx.bfloat16)
    out = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=1.0 / math.sqrt(128))
    mx.eval(out)

    # Verify every S-Mode entrypoint fails closed under LOSSLESS
    with pytest.raises(SModeDisabledError):
        TieredRotKVCache(dense_lossless, num_q_heads=8, num_kv_heads=2, head_dim=128)
    with pytest.raises(SModeDisabledError):
        quantize_kv_pages_rot_int8_gpu(k_mx[0], v_mx[0], dense_lossless)
    with pytest.raises(SModeDisabledError):
        quantize_kv_pages_rot_k5v4_gpu(k_mx[0], v_mx[0], dense_lossless)
    with pytest.raises(SModeDisabledError):
        QsaRot8Mirror(qsa_lossless, head_dim=128)
    with pytest.raises(SModeDisabledError):
        quantize_activations_int8_gpu(mx.zeros((16, 128), dtype=mx.float32), dense_lossless)
    with pytest.raises(SModeDisabledError):
        prefill_w4a8_linear(
            mx.zeros((16, 128), dtype=mx.float32),
            mx.zeros((64, 16), dtype=mx.uint32),
            mx.ones((64, 2), dtype=mx.float16),
            mx.zeros((64, 2), dtype=mx.float16),
            dense_lossless,
            phase=ExecutionPhase.PREFILL,
            request_prompt_len=256,
        )
    with pytest.raises(SModeDisabledError):
        quantize_gdn_state_dv(mx.zeros((1, 4, 128, 128), dtype=mx.float32), dense_lossless)

    # P1-15 hard proof: strictly 0 pipelines built and 0 bytes allocated!
    assert smode_pipelines_built() == 0
    assert smode_bytes_allocated() == 0
    assert_smode_zero_leak()


def test_smode_profile_immutability_family_matrix_law1_and_t4_hook() -> None:
    """Verify immutable profile, family-aware asymmetric levers, Law 1 vision, dual-die splits, and T4."""
    # Dense & Full-KV family (4B, 9B, 27B, 35B-A3B, Inkling)
    for mt, has_gdn in [
        ("qwen3_5", True),
        ("qwen3_5_moe", True),
        ("inkling", False),
    ]:
        p_off = build_smode_profile(ComputeMode.LOSSLESS, model_type=mt)
        p_std = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type=mt)
        p_ext = build_smode_profile(ComputeMode.SMODE_EXTREME, model_type=mt)

        assert p_off.model_family == MODEL_FAMILY_DENSE_FULL_KV
        assert p_off.kv_mode == KV_MODE_LOSSLESS
        assert p_off.qsa_index_mode == QSA_INDEX_MODE_OFF
        assert not p_off.prefill_w4a8_enabled
        assert p_off.gdn_state_bits == 0

        assert p_std.kv_mode == KV_MODE_ROT_INT8
        assert p_std.kv_layout == KvLayout.TIERED_ROT8
        assert p_std.qsa_index_mode == QSA_INDEX_MODE_OFF
        assert p_std.prefill_w4a8_enabled
        assert p_std.gdn_state_bits == (8 if has_gdn else 0)
        assert not p_std.relaxed_spec_accept_enabled
        assert p_std.vision_precision == VISION_PRECISION_BF16_UNTOUCHED

        assert p_ext.kv_mode == KV_MODE_ROT_K5V4
        assert p_ext.kv_layout == KvLayout.TIERED_ROT_K5V4
        assert p_ext.prefill_w4a8_enabled
        assert p_ext.gdn_state_bits == (4 if has_gdn else 0)
        assert p_ext.relaxed_spec_accept_enabled
        assert p_ext.relaxed_spec_kl_receipt_required
        assert p_ext.vision_precision == VISION_PRECISION_BF16_UNTOUCHED

        # Distinct immutable digests across modes
        assert len({p_off.profile_digest, p_std.profile_digest, p_ext.profile_digest}) == 3

        # Immutability check (load-time frozen)
        with pytest.raises(FrozenInstanceError):
            p_std.compute_mode = ComputeMode.LOSSLESS  # type: ignore[misc]

    # QSA family (Flash-Next, Qwen4 Dense & MoE): S-Mode enables BOTH INT8 rotated
    # QSA index mirror AND compressed tiered rotated KV storage (Standard: rot_int8,
    # Extreme: rot_k5v4) while LOSSLESS stays strictly untouched.
    for mt in ("qwen4_exp", "qwen4", "qwen4_moe"):
        q_off = build_smode_profile(ComputeMode.LOSSLESS, model_type=mt)
        q_std = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type=mt)
        q_ext = build_smode_profile(
            ComputeMode.SMODE_EXTREME, model_type=mt, vision_is_fp16_sibling=True
        )
        assert q_off.model_family == MODEL_FAMILY_QSA_SPARSE
        assert q_off.qsa_index_mode == QSA_INDEX_MODE_OFF
        assert q_off.kv_mode == KV_MODE_LOSSLESS
        assert q_off.kv_layout == KvLayout.TOKEN_MAJOR

        assert q_std.model_family == MODEL_FAMILY_QSA_SPARSE
        assert q_std.qsa_index_mode == QSA_INDEX_MODE_ROT_INT8
        assert q_std.kv_mode == KV_MODE_ROT_INT8
        assert q_std.kv_layout == KvLayout.TIERED_ROT8
        assert q_std.prefill_w4a8_enabled
        assert q_std.gdn_state_bits == 8
        assert not q_std.relaxed_spec_accept_enabled
        assert q_std.vision_precision == VISION_PRECISION_BF16_UNTOUCHED

        assert q_ext.qsa_index_mode == QSA_INDEX_MODE_ROT_INT8
        assert q_ext.kv_mode == KV_MODE_ROT_K5V4
        assert q_ext.kv_layout == KvLayout.TIERED_ROT_K5V4
        assert q_ext.prefill_w4a8_enabled
        assert q_ext.gdn_state_bits == 4
        assert q_ext.relaxed_spec_accept_enabled
        assert q_ext.vision_precision == VISION_PRECISION_FP16_UNTOUCHED

    # Law 1 hard invariant: attempting to quantize vision tower raises ValueError!
    with pytest.raises(ValueError, match="Law 1"):
        SModeProfile(
            compute_mode=ComputeMode.SMODE_EXTREME,
            vision_precision="int8_quantized",
        )

    # C1 ExecutionProfile bridge
    exec_qwen4 = ExecutionProfile(
        model_type="qwen4_moe",
        hidden_size=2048,
        num_layers=40,
        num_attention_layers=10,
        num_recurrent_layers=30,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248320,
        indexer_n_heads=4,
        indexer_head_dim=256,
        compute_mode=ComputeMode.SMODE_EXTREME,
    )
    bridged = build_smode_profile_from_execution_profile(exec_qwen4)
    assert bridged.model_family == MODEL_FAMILY_QSA_SPARSE
    assert bridged.qsa_index_mode == QSA_INDEX_MODE_ROT_INT8
    assert bridged.kv_mode == KV_MODE_ROT_K5V4
    assert bridged.kv_layout == KvLayout.TIERED_ROT_K5V4
    assert bridged.gdn_state_bits == 4
    assert bridged.relaxed_spec_accept_enabled

    # M5 Ultra dual-die split scaling saturates >= 160 TGs on long context
    splits_ultra = select_kv_num_splits(
        65536, num_kv_heads=4, total_q_rows=4, chip_tier=ChipTier.M5_NAX, is_dual_die=True
    )
    splits_max = select_kv_num_splits(
        65536, num_kv_heads=4, total_q_rows=4, chip_tier=ChipTier.M5_NAX, is_dual_die=False
    )
    assert splits_ultra >= 40  # 4 * 40 = 160 TGs
    assert splits_ultra > splits_max >= 20  # 4 * 20 = 80 TGs

    # T4 Extreme relaxed speculative acceptance hook with measured KL receipt
    target_p = [0.55, 0.25, 0.15, 0.05, 0.0]
    draft_q = [0.40, 0.35, 0.20, 0.04, 0.01]
    p_std = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen4_exp")
    p_ext = build_smode_profile(ComputeMode.SMODE_EXTREME, model_type="qwen4_exp")

    a_std, r_std = evaluate_relaxed_speculative_acceptance(target_p, draft_q, p_std)
    a_ext, r_ext = evaluate_relaxed_speculative_acceptance(target_p, draft_q, p_ext)
    assert not r_std.enabled and r_std.expected_kl_divergence == 0.0
    assert r_ext.enabled and r_ext.relaxed_accept_prob > r_ext.exact_accept_prob
    assert a_ext[4] == 0.0  # Zero-support target token is NEVER accepted!
    assert 0.0 < r_ext.expected_kl_divergence < 0.05


# ===========================================================================
# 2. Real M5 Max GPU: Tiered Rotated KV Attention (mtplx_smode_kv_rot.metal)
# ===========================================================================


@pytest.mark.parametrize(
    "decode_fast_path,force_simd",
    [(False, False), (False, True), (True, False)],
)
def test_gpu_kv_rot_extreme_scale_exact_0_50048828125(
    decode_fast_path: bool, force_simd: bool
) -> None:
    """Real Metal GPU proof (verbatim v3 MPP, v3 SIMD, and decode fast-path): exact 0.50048828125."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_5")
    d = 256  # kInvSqrt256 = 1/16 is bit-exact in FP32!
    # V_rot = [16, 0, ..., 0] -> WHT(V_rot) = [1, 1, ..., 1] bit-exact in FP32!
    v_rot_i8 = np.zeros((1, 2, d), dtype=np.int8)
    v_rot_i8[:, :, 0] = 16
    v_rot_u8 = (v_rot_i8.astype(np.int32) + 128).astype(np.uint8)
    v_scales = np.array([[1.0 / 1024.0, 1.0]], dtype=np.float32)

    # K_rot = 0 -> exact equal logits [0.0, 0.0]
    k_rot_i8 = np.zeros((1, 2, d), dtype=np.int8)
    k_scales = np.ones((1, 2), dtype=np.float32)
    q = np.ones((1, 1, d), dtype=np.float16)

    out = smode_kv_rot_int8_attention(
        mx.array(q),
        mx.array(k_rot_i8),
        mx.array(k_scales),
        mx.array(v_rot_u8),
        mx.array(v_scales),
        prof,
        num_q_heads=1,
        num_kv_heads=1,
        quant_len=2,
        softmax_scale=1.0,
        causal=False,
        num_splits=1,
        decode_fast_path=decode_fast_path,
        force_simd=force_simd,
    )
    mx.eval(out)
    out_np = np.asarray(out, dtype=np.float32)
    expected = 0.50048828125  # 0.5 * (1/1024) + 0.5 * 1.0 (broken P_u8 denom returns 1.0!)
    max_err = float(np.max(np.abs(out_np - expected)))
    assert max_err == 0.0, (
        f"Expected bit-exact 0.50048828125 on GPU (fast={decode_fast_path}, simd={force_simd}), "
        f"got {out_np[0, 0, 0]!r} (max_err={max_err})"
    )


@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize("decode_fast_path", [False, True])
def test_gpu_kv_rot_nan_propagation(num_splits: int, decode_fast_path: bool) -> None:
    """Real Metal GPU proof: NaNs in Q, K scales, V scales, or tail propagate as NaN."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_5")
    d = 128
    n_quant = 64
    q = np.ones((2, 1, d), dtype=np.float16)
    k_i8 = np.ones((1, n_quant, d), dtype=np.int8)
    k_s = np.ones((1, n_quant), dtype=np.float32)
    v_u8 = np.full((1, n_quant, d), 129, dtype=np.uint8)
    v_s = np.ones((1, n_quant), dtype=np.float32)

    # 1. NaN in Q row 0 only (row 1 stays finite!)
    q_nan = q.copy()
    q_nan[0, 0, 17] = np.float16("nan")
    out_q = smode_kv_rot_int8_attention(
        mx.array(q_nan), mx.array(k_i8), mx.array(k_s), mx.array(v_u8), mx.array(v_s),
        prof, num_q_heads=2, num_kv_heads=1, quant_len=n_quant, causal=False,
        num_splits=num_splits, decode_fast_path=decode_fast_path,
    )
    mx.eval(out_q)
    out_q_np = np.asarray(out_q)
    assert np.all(np.isnan(out_q_np[0])), "NaN in Q head 0 must propagate to all dims"
    assert np.all(np.isfinite(out_q_np[1])), "Clean Q head 1 must stay finite"

    # 2. NaN in k_scales
    ks_nan = k_s.copy()
    ks_nan[0, 39] = np.nan
    out_ks = smode_kv_rot_int8_attention(
        mx.array(q), mx.array(k_i8), mx.array(ks_nan), mx.array(v_u8), mx.array(v_s),
        prof, num_q_heads=2, num_kv_heads=1, quant_len=n_quant, causal=False,
        num_splits=num_splits, decode_fast_path=decode_fast_path,
    )
    mx.eval(out_ks)
    assert np.all(np.isnan(np.asarray(out_ks)))

    # 3. NaN in v_scales
    vs_nan = v_s.copy()
    vs_nan[0, 5] = np.nan
    out_vs = smode_kv_rot_int8_attention(
        mx.array(q), mx.array(k_i8), mx.array(k_s), mx.array(v_u8), mx.array(vs_nan),
        prof, num_q_heads=2, num_kv_heads=1, quant_len=n_quant, causal=False,
        num_splits=num_splits, decode_fast_path=decode_fast_path,
    )
    mx.eval(out_vs)
    assert np.all(np.isnan(np.asarray(out_vs)))

    # 4. NaN in uncompressed FP16 tail K
    k_tail = np.ones((1, 8, d), dtype=np.float16)
    v_tail = np.ones((1, 8, d), dtype=np.float16)
    k_tail[0, 3, 21] = np.float16("nan")
    out_kt = smode_kv_rot_int8_attention(
        mx.array(q), mx.array(k_i8), mx.array(k_s), mx.array(v_u8), mx.array(v_s),
        prof, num_q_heads=2, num_kv_heads=1, quant_len=n_quant,
        k_tail=mx.array(k_tail), v_tail=mx.array(v_tail), causal=False,
        num_splits=num_splits, decode_fast_path=decode_fast_path,
    )
    mx.eval(out_kt)
    assert np.all(np.isnan(np.asarray(out_kt)))


@pytest.mark.parametrize("num_splits", [1, 8])
@pytest.mark.parametrize(
    "decode_fast_path,force_simd",
    [(False, False), (False, True), (True, False)],
)
def test_gpu_kv_rot_256_tile_exact_int32_bias_subtraction(
    num_splits: int, decode_fast_path: bool, force_simd: bool
) -> None:
    """Real Metal GPU proof: 256 tiles (8,192 keys, raw u8 sum >> 2^23) exact via int32 bias."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_5")
    rng = np.random.default_rng(555)
    num_tiles = 256
    total_keys = num_tiles * 32  # 8,192 keys
    d = 128

    v_i8 = rng.integers(-127, 128, size=(1, total_keys, d), dtype=np.int8)
    v_u8 = (v_i8.astype(np.int32) + 128).astype(np.uint8)
    # Confirm raw accumulated u8 product genuinely exceeds 2^23 = 8,388,608!
    assert int(np.sum(255 * v_u8[0, :, 0].astype(np.int64))) > (1 << 23)

    k_i8 = np.zeros((1, total_keys, d), dtype=np.int8)  # equal logits 0 -> every p_u8 == 255
    k_s = np.ones((1, total_keys), dtype=np.float32)
    v_s = np.ones((1, total_keys), dtype=np.float32)
    q = np.ones((1, 1, d), dtype=np.float16)

    out = smode_kv_rot_int8_attention(
        mx.array(q), mx.array(k_i8), mx.array(k_s), mx.array(v_u8), mx.array(v_s),
        prof, num_q_heads=1, num_kv_heads=1, quant_len=total_keys,
        softmax_scale=1.0, causal=False, num_splits=num_splits,
        decode_fast_path=decode_fast_path, force_simd=force_simd,
    )
    mx.eval(out)
    got = np.asarray(out, dtype=np.float32)[0, 0]
    # Kernel applies inverse WHT at end -> compare against WHT(FP64 exact mean of v_i8)
    mean_v_rot_f64 = np.mean(v_i8[0].astype(np.float64), axis=0)
    expected = _wht_cpu_reference(mean_v_rot_f64.astype(np.float32))
    max_err = float(np.max(np.abs(got - expected)))
    assert max_err < 1e-4, (
        f"256-tile int32 bias drift on GPU (splits={num_splits}, fast={decode_fast_path}, "
        f"simd={force_simd}): {max_err}"
    )


def test_gpu_kv_rot_sink_heavy_head_kl_and_tiered_paged_cache() -> None:
    """Real Metal GPU proof: sink-heavy head KL, short-turn bypass, tiered rot_int8 & rot_k5v4, paged KV."""
    rng = np.random.default_rng(888)
    d = 128
    n_keys = 128
    scale = 1.0 / math.sqrt(d)

    # 1. Sink-heavy head: token 0 carries ~95% softmax mass with tiny value norm (1e-3).
    # Construct q and k so dot(q, k[0]) * scale = ln(19 * 127) and dot(q, k[1:]) = 0!
    q_dir = np.zeros(d, dtype=np.float32)
    q_dir[0] = 1.0
    target_sink_logit = math.log(19.0 * (n_keys - 1))  # ~7.7886
    k_float = np.zeros((1, n_keys, d), dtype=np.float32)
    k_float[0, 0, 0] = target_sink_logit / scale  # dot(q, k[0]) * scale == target_sink_logit
    v_float = rng.standard_normal((1, n_keys, d)).astype(np.float32)
    v_float[0, 0] *= 1e-3  # Tiny sink value norm!

    prof_std = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type="qwen3_5", kv_tail_tokens=32, kv_crossover_tokens=64
    )
    k_i8, k_s, v_u8, v_s = quantize_kv_pages_rot_int8_gpu(
        mx.array(k_float, dtype=mx.float16), mx.array(v_float, dtype=mx.float16), prof_std
    )
    q_mx = mx.array(q_dir.reshape(1, 1, d), dtype=mx.float16)
    o_s1 = smode_kv_rot_int8_attention(
        q_mx, k_i8, k_s, v_u8, v_s, prof_std,
        num_q_heads=1, num_kv_heads=1, quant_len=n_keys, softmax_scale=scale, causal=False, num_splits=1,
    )
    o_s4 = smode_kv_rot_int8_attention(
        q_mx, k_i8, k_s, v_u8, v_s, prof_std,
        num_q_heads=1, num_kv_heads=1, quant_len=n_keys, softmax_scale=scale, causal=False, num_splits=4,
    )
    mx.eval(o_s1, o_s4)
    assert float(np.max(np.abs(np.asarray(o_s1) - np.asarray(o_s4)))) < 1e-5

    # Exact FP32 sink attention output
    logits_exact = (k_float[0] @ q_dir) * scale
    p_exact = np.exp(logits_exact - np.max(logits_exact))
    p_exact /= np.sum(p_exact)
    assert abs(float(p_exact[0]) - 0.95) < 1e-3
    o_exact = p_exact @ v_float[0]

    proj = (rng.standard_normal((d, 128)) / math.sqrt(d)).astype(np.float32)
    kl_sink = kl_divergence_from_logits(o_exact @ proj, np.asarray(o_s1)[0, 0] @ proj)
    assert kl_sink < 1e-3, f"Sink-heavy head GPU KL too large: {kl_sink}"
    print(f"\n[GPU] Sink-heavy head KL (rot_int8): {kl_sink:.3e}")

    # 2. TieredRotKVCache: short-turn crossover bypass + tiered rot_int8 + rot_k5v4 + paged indirection
    for mode, dim in [
        (ComputeMode.SMODE_STANDARD, 128),
        (ComputeMode.SMODE_STANDARD, 256),
        (ComputeMode.SMODE_EXTREME, 128),
        (ComputeMode.SMODE_EXTREME, 256),
    ]:
        prof = build_smode_profile(
            mode, model_type="qwen3_5_moe", kv_tail_tokens=32, kv_crossover_tokens=64
        )
        cache = TieredRotKVCache(prof, num_q_heads=8, num_kv_heads=2, head_dim=dim, page_size=32)

        # Short turn (48 <= 64): MUST keep quant_len == 0 (lossless BF16 tail)!
        k_short = mx.array((rng.standard_normal((2, 48, dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
        v_short = mx.array((rng.standard_normal((2, 48, dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
        cache.append(k_short, v_short)
        st_short = cache.stats()
        assert st_short.quant_len == 0 and st_short.tail_len == 48 and st_short.short_turn_lossless_active

        q_test = mx.array((rng.standard_normal((8, 1, dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
        o_short = cache.attend(q_test, num_splits=1)
        o_ref_short = mx.fast.scaled_dot_product_attention(
            q_test[None], k_short[None], v_short[None], scale=1.0 / math.sqrt(dim)
        )[0].astype(mx.float32)
        mx.eval(o_short, o_ref_short)
        assert float(np.max(np.abs(np.asarray(o_short) - np.asarray(o_ref_short)))) < 2e-3

        # Grow past crossover (+512 tokens -> total 560 > 64 -> compresses 512 oldest tokens, keeps 48 tail)
        k_more = mx.array((rng.standard_normal((2, 512, dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
        v_more = mx.array((rng.standard_normal((2, 512, dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
        cache.append(k_more, v_more)
        st_long = cache.stats()
        assert st_long.quant_len == 512 and st_long.tail_len == 48
        assert st_long.compression_ratio > (1.75 if mode == ComputeMode.SMODE_STANDARD else 2.40)

        o_s1 = cache.attend(q_test, num_splits=1, decode_fast_path=True)
        o_s4 = cache.attend(q_test, num_splits=4, decode_fast_path=True)
        o_v3 = cache.attend(q_test, num_splits=4, decode_fast_path=False)
        k_all = mx.concatenate([k_short, k_more], axis=1)
        v_all = mx.concatenate([v_short, v_more], axis=1)
        o_ref_long = mx.fast.scaled_dot_product_attention(
            q_test[None], k_all[None], v_all[None], scale=1.0 / math.sqrt(dim)
        )[0].astype(mx.float32)
        mx.eval(o_s1, o_s4, o_v3, o_ref_long)

        # Split-KV parity (num_splits=1 vs num_splits=4) & decode vs verbatim v3 kernel parity
        assert float(np.max(np.abs(np.asarray(o_s1) - np.asarray(o_s4)))) < 1e-4
        assert float(np.max(np.abs(np.asarray(o_s4) - np.asarray(o_v3)))) < (
            3e-2 if mode == ComputeMode.SMODE_STANDARD else 1e-4
        )
        # High cosine similarity vs exact BF16 attention
        a = np.asarray(o_s1).reshape(-1)
        b = np.asarray(o_ref_long).reshape(-1)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert cos > (0.995 if mode == ComputeMode.SMODE_STANDARD else 0.985), (
            f"Low cosine sim for {mode.wire_name} D={dim}: {cos}"
        )

    # 3. Verify shuffled non-identity page_table matches contiguous output identically on GPU
    prof_pg = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_5")
    k_c = mx.array((rng.standard_normal((2, 128, 128)) * 0.4).astype(np.float16))
    v_c = mx.array((rng.standard_normal((2, 128, 128)) * 0.4).astype(np.float16))
    ki8, ksc, vu8, vsc = quantize_kv_pages_rot_int8_gpu(k_c, v_c, prof_pg)
    mx.eval(ki8, ksc, vu8, vsc)
    # Permute 4 pages of size 32: logical page [0,1,2,3] -> physical [2,0,3,1]
    perm = [2, 0, 3, 1]
    inv_perm = [0] * 4
    for log_p, phys_p in enumerate(perm):
        inv_perm[phys_p] = log_p
    ki8_phys = mx.concatenate([ki8[:, p * 32 : (p + 1) * 32, :] for p in inv_perm], axis=1)
    ksc_phys = mx.concatenate([ksc[:, p * 32 : (p + 1) * 32] for p in inv_perm], axis=1)
    vu8_phys = mx.concatenate([vu8[:, p * 32 : (p + 1) * 32, :] for p in inv_perm], axis=1)
    vsc_phys = mx.concatenate([vsc[:, p * 32 : (p + 1) * 32] for p in inv_perm], axis=1)
    q_pg = mx.array((rng.standard_normal((8, 1, 128)) * 0.4).astype(np.float16))

    o_contig = smode_kv_rot_int8_attention(
        q_pg, ki8, ksc, vu8, vsc, prof_pg, num_q_heads=8, num_kv_heads=2, quant_len=128, num_splits=2
    )
    o_paged = smode_kv_rot_int8_attention(
        q_pg, ki8_phys, ksc_phys, vu8_phys, vsc_phys, prof_pg,
        num_q_heads=8, num_kv_heads=2, quant_len=128,
        page_table=mx.array(perm, dtype=mx.int32), page_size=32, num_splits=2,
    )
    mx.eval(o_contig, o_paged)
    np.testing.assert_array_equal(np.asarray(o_contig), np.asarray(o_paged))


# ===========================================================================
# 3. Real M5 Max GPU: INT8 Rotated QSA Pooled-Key Indexer (qsa_index_rot8.py)
# ===========================================================================


@pytest.mark.parametrize(
    "h_idx,d_idx,model_type",
    [
        (4, 128, "qwen4_exp"),
        (4, 256, "qwen4_moe"),
        (16, 256, "qwen4"),
    ],
)
def test_gpu_qsa_index_rot8_arbitrary_geometries_and_causal_nan(
    h_idx: int, d_idx: int, model_type: str
) -> None:
    """Real Metal GPU proof across Flash-Next (4x128), Qwen4 MoE (4x256), Qwen4 Dense (16x256)."""
    prof = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type=model_type, has_qsa=True, indexer_n_heads=h_idx
    )
    rng = np.random.default_rng(3000 + h_idx * 100 + d_idx)
    n_blocks = 2048
    q_rows = 3
    q_np = (rng.standard_normal((q_rows, h_idx, d_idx)) * 0.5).astype(np.float32)
    k_np = (rng.standard_normal((n_blocks, d_idx)) * 0.5).astype(np.float32)

    receipt = measure_qsa_rot8_quality(mx.array(q_np), mx.array(k_np), prof, topk=256)
    assert receipt.memory_reduction_ratio > 3.7  # 4.0 / 1.0625 = 3.7647x
    assert receipt.topk_recall_mean > 0.96, f"Low QSA rot8 recall ({h_idx}x{d_idx}): {receipt}"
    assert receipt.topk_jaccard_mean > 0.92, f"Low QSA rot8 Jaccard ({h_idx}x{d_idx}): {receipt}"
    assert receipt.attention_kl_nats < 1e-3, f"High QSA rot8 KL ({h_idx}x{d_idx}): {receipt}"

    # Causal frontier masking + NaN propagation
    mirror = QsaRot8Mirror(prof, head_dim=d_idx)
    k_nan = k_np.copy()
    k_nan[17, 5] = np.nan
    mirror.append(mx.array(k_nan))
    cmb = mx.array([500, 1000, 1500], dtype=mx.int32)
    sc = mirror.score(mx.array(q_np), causal_max_block=cmb, apply_tie_break=True)
    mx.eval(sc)
    sc_np = np.asarray(sc)
    assert np.all(np.isnan(sc_np[:, 17])), "NaN pooled key must propagate NaN score"
    assert np.all(sc_np[0, 501:] == -np.inf), "Causal frontier must mask blocks > 500"
    assert np.all(sc_np[1, 1001:] == -np.inf), "Causal frontier must mask blocks > 1000"
    assert np.all(np.isfinite(sc_np[0, :17])) and np.all(np.isfinite(sc_np[0, 18:501]))


def test_gpu_qsa_index_rot8_32k_to_128k_topk_overlap_and_kl() -> None:
    """Real Metal GPU verification of QSA rot8 top-k overlap & KL at 32K and 128K pooled blocks."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen4_exp")
    rng = np.random.default_rng(4242)
    for n_blocks in (32768, 131072):
        q = mx.array((rng.standard_normal((1, 4, 128)) * 0.5).astype(np.float32))
        k = mx.array((rng.standard_normal((n_blocks, 128)) * 0.5).astype(np.float32))
        rec = measure_qsa_rot8_quality(q, k, prof, topk=512)
        print(
            f"\n[GPU] QSA rot8 N={n_blocks}: recall@512={rec.topk_recall_mean:.4f}, "
            f"jaccard={rec.topk_jaccard_mean:.4f}, KL={rec.attention_kl_nats:.3e}, "
            f"mem_ratio={rec.memory_reduction_ratio:.2f}x"
        )
        assert rec.memory_reduction_ratio > 3.75
        assert rec.topk_recall_mean > 0.95
        assert rec.attention_kl_nats < 1e-3
        _clear_mlx_cache()


# ===========================================================================
# 4. Real M5 Max GPU: Prefill-Only W4A8/W8A8 (mtplx_smode_w4a8_prefill.metal)
# ===========================================================================


@pytest.mark.parametrize("force_simd", [False, True])
def test_gpu_prefill_w4a8_scalebias_757_vs_neg11_and_nan_guard(force_simd: bool) -> None:
    """Real Metal GPU proof (MPP + SIMD): exact -11.0 (eliminates 757 drift) + NaN preservation."""
    prof = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type="qwen3_5", prefill_w4a8_min_prompt_len=1
    )

    # Exact 757 vs -11 reproduction on real M5 Max GPU!
    # Row 0: a_q[:6]=1, rest 0 -> sum(a_q)=6; q_s=[-2,-2,-2,-2,-2,-1,0..], s_w=1, b=-128, z_w=128
    # True weight w = 1 * q + (-128) = q_s -> exact dot = -11.0 (uncompensated drift = +757.0!)
    # Scale x_row0 by 1/127 so amax=1/127? Easier: x_row0[:6]=1.0, x_row0[6]=127.0 -> amax=127 -> s_a=1.0, a_q[:6]=1, a_q[6]=127 with q_s[6]=0!
    k = 32
    x_np = np.zeros((2, k), dtype=np.float32)
    x_np[0, :6] = 1.0
    x_np[0, 6] = 127.0  # Ensures row amax = 127 -> exact s_a = 1.0, a_q = [1,1,1,1,1,1,127,0..]!
    x_np[1, 3] = np.nan  # Row 1: NaN guard check!

    q_s = np.zeros((1, k), dtype=np.int8)
    q_s[0, :5] = -2
    q_s[0, 5] = -1
    q_unsigned = (q_s.astype(np.int32) + 128).astype(np.uint32)
    w_packed = pack_affine_weights_u32(q_unsigned, w_bits=8, xor_recentered=True)
    w_scales = np.ones((1, 1), dtype=np.float16)
    w_biases = np.full((1, 1), -128.0, dtype=np.float16)

    # Check activation quantizer directly on GPU
    act_q, act_scales = quantize_activations_int8_gpu(
        mx.array(x_np), prof, phase=ExecutionPhase.PREFILL, request_prompt_len=2, force_simd=force_simd
    )
    mx.eval(act_q, act_scales)
    aq_np, asc_np = np.asarray(act_q), np.asarray(act_scales)
    assert float(asc_np[0]) == 1.0
    assert np.isnan(asc_np[1]), "NaN row must set act_scales[1] = quiet_nan"
    assert not np.any(aq_np[1] == 127), "NaN row must NEVER clamp NaN to 127!"

    # Run full W8A8 XOR-recentered matmul on GPU
    out = prefill_w4a8_linear(
        mx.array(x_np),
        mx.array(w_packed),
        mx.array(w_scales),
        mx.array(w_biases),
        prof,
        phase=ExecutionPhase.PREFILL,
        request_prompt_len=2,
        w_bits=8,
        group_size=32,
        xor_recentered=True,
        split_k=1,
        force_simd=force_simd,
    )
    mx.eval(out)
    out_np = np.asarray(out, dtype=np.float32)
    assert float(out_np[0, 0]) == -11.0, (
        f"Expected exact -11.0 (not uncompensated 757.0!) on GPU, got {out_np[0, 0]}"
    )
    assert np.isnan(out_np[1, 0]), "NaN activation row must propagate NaN to output"


@pytest.mark.parametrize("w_bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("xor_recentered", [False, True])
@pytest.mark.parametrize("split_k", [1, 4])
def test_gpu_prefill_w4a8_full_matrix_parity(
    w_bits: int, group_size: int, xor_recentered: bool, split_k: int
) -> None:
    """Real Metal GPU parity across W4/W8, group_size 32/64, XOR recentering, and split_k 1/4."""
    prof = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type="qwen3_5_moe", prefill_w4a8_min_prompt_len=16
    )
    rng = np.random.default_rng(6000 + w_bits * 100 + group_size + int(xor_recentered) * 10 + split_k)
    m, n, k = 37, 96, 256
    num_groups = k // group_size

    x_np = (rng.standard_normal((m, k)) * 0.5).astype(np.float32)
    x_np[11, 41] = np.nan

    q_u = rng.integers(0, 1 << w_bits, size=(n, k), dtype=np.uint32)
    w_packed = pack_affine_weights_u32(q_u, w_bits=w_bits, xor_recentered=xor_recentered)
    w_scales = rng.uniform(0.005, 0.04, size=(n, num_groups)).astype(np.float16)
    w_biases = rng.uniform(-0.2, 0.2, size=(n, num_groups)).astype(np.float16)

    act_q, act_scales = quantize_activations_int8_gpu(
        mx.array(x_np), prof, phase=ExecutionPhase.PREFILL, request_prompt_len=m
    )
    out = prefill_w4a8_linear(
        mx.array(x_np),
        mx.array(w_packed),
        mx.array(w_scales),
        mx.array(w_biases),
        prof,
        phase=ExecutionPhase.PREFILL,
        request_prompt_len=m,
        w_bits=w_bits,
        group_size=group_size,
        xor_recentered=xor_recentered,
        split_k=split_k,
    )
    mx.eval(act_q, act_scales, out)

    out_np = np.asarray(out, dtype=np.float32)
    assert np.all(np.isnan(out_np[11]))

    a_deq = np.asarray(act_scales)[:, None] * np.asarray(act_q).astype(np.float32)
    w_deq = (
        np.repeat(w_scales.astype(np.float32), group_size, axis=-1) * q_u.astype(np.float32)
        + np.repeat(w_biases.astype(np.float32), group_size, axis=-1)
    )
    ref = a_deq @ w_deq.T
    valid = [r for r in range(m) if r != 11]
    max_err = float(np.max(np.abs(out_np[valid] - ref[valid])))
    assert max_err < 1e-4, f"W{w_bits}A8 GPU parity failed: {max_err}"


def test_prefill_w4a8_hard_refusal_decode_verify_and_batch_invariance() -> None:
    """Hard-refuse decode/verify/draft AND short request prompts even when concurrent batch M=256!"""
    reset_prefill_w4a8_caches()
    reset_smode_telemetry()
    prof = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type="qwen4_exp", prefill_w4a8_min_prompt_len=128
    )

    # 1. Decode / Verify / Draft ALWAYS refused even if M=256!
    for bad_phase in (ExecutionPhase.DECODE, ExecutionPhase.VERIFY, ExecutionPhase.DRAFT):
        ok, reason = should_use_prefill_w4a8(
            prof, phase=bad_phase, request_prompt_len=512, concurrent_batch_m=256
        )
        assert not ok and "refused_non_prefill_phase" in reason

    # 2. Short request prompt (len=16 < 128) MUST be refused even if 16 concurrent requests make M=256!
    ok_short, reason_short = should_use_prefill_w4a8(
        prof, phase=ExecutionPhase.PREFILL, request_prompt_len=16, concurrent_batch_m=256
    )
    assert not ok_short and "refused_short_request_prompt" in reason_short

    # 3. Calling prefill_w4a8_linear during decode raises PrefillW4A8RefusedError with 0 pipelines!
    x_batched = mx.zeros((256, 128), dtype=mx.float32)
    w_p = mx.zeros((64, 16), dtype=mx.uint32)
    ws = mx.ones((64, 2), dtype=mx.float16)
    wb = mx.zeros((64, 2), dtype=mx.float16)
    with pytest.raises(PrefillW4A8RefusedError):
        prefill_w4a8_linear(
            x_batched, w_p, ws, wb, prof,
            phase=ExecutionPhase.DECODE, request_prompt_len=1,
        )
    with pytest.raises(PrefillW4A8RefusedError):
        prefill_w4a8_linear(
            x_batched, w_p, ws, wb, prof,
            phase=ExecutionPhase.PREFILL, request_prompt_len=32,  # M=256 concurrent, request len=32 < 128!
        )
    res_none = prefill_w4a8_linear(
        x_batched, w_p, ws, wb, prof,
        phase=ExecutionPhase.VERIFY, request_prompt_len=4,
        allow_refusal_return_none=True,
    )
    assert res_none is None
    snap = smode_telemetry_snapshot()
    assert snap["smode_refused_decode_w4a8"] >= 7
    assert snap["smode_pipelines_built"] == 0
    assert snap["smode_bytes_allocated"] == 0


# ===========================================================================
# 5. Real M5 Max GPU: GDN Dv-Axis State Compression (mtplx_smode_gdn_dv.metal)
# ===========================================================================


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_gpu_gdn_dv_axis_beats_naive_dk_axis_and_nan_isolation(
    bits: int, dtype: mx.Dtype
) -> None:
    """Real Metal GPU proof: Dv-axis block-32 beats naive Dk-axis >= 2x RMS + NaN isolation."""
    mode = ComputeMode.SMODE_EXTREME if bits == 4 else ComputeMode.SMODE_STANDARD
    prof = build_smode_profile(mode, model_type="qwen4_exp")
    rng = np.random.default_rng(9000 + bits)
    b_sz, hv, dv, dk = 1, 8, 128, 128
    q_max = 7.0 if bits == 4 else 127.0

    # Anisotropic key-channel scales across Dk (high-energy rotary/feature channels 6x-10x)
    key_scales = rng.uniform(0.7, 1.3, size=(b_sz, hv, 1, dk)).astype(np.float32)
    for h in range(hv):
        key_scales[0, h, 0, ::16] = rng.uniform(6.0, 10.0, size=dk // 16)
        key_scales[0, h, 0, 1::16] = rng.uniform(0.05, 0.2, size=dk // 16)
    state_f32 = (rng.uniform(-1.0, 1.0, size=(b_sz, hv, dv, dk)) * key_scales).astype(np.float32)

    s_mx = mx.array(state_f32, dtype=dtype)
    state_ref = np.asarray(s_mx.astype(mx.float32), dtype=np.float32)

    comp = quantize_gdn_state_dv(s_mx, prof, bits=bits)
    rec = dequantize_gdn_state_dv(comp, prof)
    mx.eval(rec)
    deq_dv_gpu = np.asarray(rec.astype(mx.float32), dtype=np.float32)
    rms_dv = float(np.sqrt(np.mean((deq_dv_gpu - state_ref) ** 2)))

    # Naive contiguous Dk-axis block-32 baseline
    s_dk = state_ref.reshape(b_sz, hv, dv, dk // 32, 32)
    amax_dk = np.max(np.abs(s_dk), axis=4, keepdims=True)
    scale_dk = np.where(amax_dk > 0.0, amax_dk / q_max, 0.0).astype(np.float32)
    inv_dk = np.where(amax_dk > 0.0, q_max / amax_dk, 0.0).astype(np.float32)
    deq_dk = (np.clip(np.rint(s_dk * inv_dk), -int(q_max), int(q_max)) * scale_dk).reshape(b_sz, hv, dv, dk)
    rms_dk = float(np.sqrt(np.mean((deq_dk - state_ref) ** 2)))

    ratio = rms_dk / max(rms_dv, 1e-12)
    assert ratio >= 2.0, (
        f"GPU Dv-axis must beat naive Dk-axis >=2x (bits={bits}, dtype={dtype}): "
        f"rms_dv={rms_dv:.6e}, rms_dk={rms_dk:.6e}, ratio={ratio:.2f}x"
    )

    # Downstream S @ q retrieval RMS advantage (>= 2x)
    q_probe = rng.standard_normal((b_sz, hv, dk)).astype(np.float32)
    q_probe /= np.linalg.norm(q_probe, axis=-1, keepdims=True)
    y_true = np.einsum("bhvk,bhk->bhv", state_ref, q_probe)
    y_dv = np.einsum("bhvk,bhk->bhv", deq_dv_gpu, q_probe)
    y_dk = np.einsum("bhvk,bhk->bhv", deq_dk, q_probe)
    y_ratio = float(np.sqrt(np.mean((y_dk - y_true) ** 2))) / max(
        float(np.sqrt(np.mean((y_dv - y_true) ** 2))), 1e-12
    )
    assert y_ratio >= 2.0, f"Downstream S@q RMS ratio < 2x: {y_ratio:.2f}x"

    if dtype == mx.float32:
        print(
            f"\n[GPU] GDN Dv vs Dk (bits={bits}): RMS ratio={ratio:.2f}x, "
            f"S@q ratio={y_ratio:.2f}x, mem_ratio={comp.compression_ratio:.2f}x"
        )
        # NaN block isolation on real Metal GPU
        s_nan = state_f32.copy()
        s_nan[0, 3, 45, 19] = np.nan
        c_nan = quantize_gdn_state_dv(mx.array(s_nan), prof, bits=bits)
        r_nan = dequantize_gdn_state_dv(c_nan, prof)
        mx.eval(r_nan)
        r_nan_np = np.asarray(r_nan)
        assert np.all(np.isnan(r_nan_np[0, 3, 32:64, 19]))
        assert not np.any(np.isnan(r_nan_np[0, 3, 32:64, 18]))
        assert not np.any(np.isnan(r_nan_np[0, 3, 0:32, 19]))


# ===========================================================================
# 6. Sequential Paired --compare-s-mode Harness & Provisional GPU Benchmarks
# ===========================================================================


def test_compare_runner_enforces_strict_sequential_law5() -> None:
    """Verify compare_runner rejects concurrent arms (Law 5) and verifies zero-leak on Lossless."""
    lo_prof = build_smode_profile(ComputeMode.LOSSLESS, model_type="qwen3_5")
    sm_prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_5")

    order: list[str] = []

    def _run_lo(_p: SModeProfile) -> ArmOutcome:
        order.append("lossless_start")
        # Attempting to start a nested arm concurrently MUST raise ConcurrentArmError!
        with pytest.raises(ConcurrentArmError):
            run_sequential_compare(
                workload_name="nested_illegal",
                context_tokens=1024,
                lossless_profile=lo_prof,
                smode_profile=sm_prof,
                run_lossless_arm=lambda _: ArmOutcome(1, 1, 1, 1, 1, 1),
                run_smode_arm=lambda _: ArmOutcome(1, 1, 1, 1, 1, 1),
            )
        order.append("lossless_end")
        return ArmOutcome(
            tok_per_s=100.0, ttft_ms=10.0, step_us=10000.0,
            peak_memory_bytes=1024, kv_or_state_bytes=1024, effective_gb_s=200.0,
            logits=np.array([[1.0, 2.0, 0.5]], dtype=np.float32),
        )

    def _run_sm(_p: SModeProfile) -> ArmOutcome:
        order.append("smode_start")
        order.append("smode_end")
        return ArmOutcome(
            tok_per_s=180.0, ttft_ms=8.0, step_us=5555.0,
            peak_memory_bytes=512, kv_or_state_bytes=512, effective_gb_s=360.0,
            logits=np.array([[1.01, 1.99, 0.50]], dtype=np.float32),
        )

    receipt = run_sequential_compare(
        workload_name="seq_guard_test",
        context_tokens=4096,
        lossless_profile=lo_prof,
        smode_profile=sm_prof,
        run_lossless_arm=_run_lo,
        run_smode_arm=_run_sm,
    )
    assert order == ["lossless_start", "lossless_end", "smode_start", "smode_end"]
    assert receipt.sequential_verified
    assert receipt.zero_leak_verified
    assert receipt.provisional
    assert receipt.lossless_arm.profile_digest != receipt.smode_arm.profile_digest
    assert receipt.tok_s_speedup == pytest.approx(1.8, rel=1e-3)
    assert receipt.memory_reduction_ratio == pytest.approx(2.0, rel=1e-3)
    assert receipt.kl_divergence_mean < 1e-3
    assert "PROVISIONAL" in format_compare_receipt_markdown([receipt])


def test_provisional_m5_max_gpu_long_context_microbenchmark_32k_64k_128k() -> None:
    """PROVISIONAL M5 Max GPU long-context microbenchmark (32K, 64K, 128K KV & QSA).

    Clearly labeled PROVISIONAL per Law 5/6 (run during interactive session without
    overnight max-fan thermal calibration). Uses real Metal GPU execution on M5 Max.
    """
    receipts = []

    # 1. Tiered Rotated KV Attention (rot_int8 Standard & rot_k5v4 Extreme) vs BF16 SDPA
    #    Geometry representative of Qwen 35B/27B full-KV layer: Hq=16, Hkv=4, D=128, tail=256.
    for kv_len in (32768, 65536, 131072):
        rec_i8 = run_paired_kv_compare(
            kv_len=kv_len,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=128,
            tail_tokens=256,
            smode_mode=ComputeMode.SMODE_STANDARD,
            warmup_iters=6,
            timed_iters=32,
            provisional=True,
        )
        assert rec_i8.zero_leak_verified and rec_i8.sequential_verified
        assert rec_i8.memory_reduction_ratio > 1.85
        assert rec_i8.kl_divergence_mean < 1e-2
        receipts.append(rec_i8)
        _clear_mlx_cache()

        rec_k5 = run_paired_kv_compare(
            kv_len=kv_len,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=128,
            tail_tokens=256,
            smode_mode=ComputeMode.SMODE_EXTREME,
            warmup_iters=6,
            timed_iters=32,
            provisional=True,
        )
        assert rec_k5.zero_leak_verified and rec_k5.sequential_verified
        assert rec_k5.memory_reduction_ratio > 2.6
        assert rec_k5.kl_divergence_mean < 2e-2
        receipts.append(rec_k5)
        _clear_mlx_cache()

    # 2. QSA INT8 Rotated Pooled-Key Indexer vs FP32 QSA Scorer at 32K, 64K, 128K blocks
    #    Flash-Next (4x128) & Qwen4 Dense (16x256).
    for n_blocks in (32768, 65536, 131072):
        rec_qsa_fn = run_paired_qsa_compare(
            num_pooled_blocks=n_blocks,
            num_heads=4,
            head_dim=128,
            q_rows=1,
            topk=512,
            model_type="qwen4_exp",
            warmup_iters=8,
            timed_iters=64,
            provisional=True,
        )
        assert rec_qsa_fn.zero_leak_verified and rec_qsa_fn.sequential_verified
        assert rec_qsa_fn.memory_reduction_ratio > 3.7
        assert rec_qsa_fn.topk_overlap is not None and rec_qsa_fn.topk_overlap > 0.95
        assert rec_qsa_fn.kl_divergence_mean < 1e-3
        receipts.append(rec_qsa_fn)
        _clear_mlx_cache()

    rec_qsa_dense = run_paired_qsa_compare(
        num_pooled_blocks=65536,
        num_heads=16,
        head_dim=256,
        q_rows=1,
        topk=512,
        model_type="qwen4",
        warmup_iters=8,
        timed_iters=64,
        provisional=True,
    )
    assert rec_qsa_dense.zero_leak_verified and rec_qsa_dense.sequential_verified
    assert rec_qsa_dense.memory_reduction_ratio > 3.7
    assert rec_qsa_dense.topk_overlap is not None and rec_qsa_dense.topk_overlap > 0.95
    assert rec_qsa_dense.kl_divergence_mean < 1e-3
    receipts.append(rec_qsa_dense)
    _clear_mlx_cache()

    table = format_compare_receipt_markdown(receipts)
    print("\n\n=== PROVISIONAL M5 Max GPU Long-Context S-Mode Benchmark Table ===")
    print(table)
    print("==================================================================\n")


# ===========================================================================
# 7. Static Clean-Room & Metal Guard Verification for mtplx/smode/
# ===========================================================================


def test_smode_package_static_hardware_and_cleanroom_invariants() -> None:
    """Verify clean-room isolation, zero plain `char` in inline Metal, zero atomics."""
    smode_dir = Path(__file__).resolve().parents[1] / "mtplx" / "smode"
    expected_files = {
        "__init__.py",
        "profile.py",
        "kv_tiered_rot.py",
        "qsa_index_rot8.py",
        "prefill_w4a8.py",
        "gdn_state_dv.py",
        "compare_runner.py",
    }
    actual_files = {p.name for p in smode_dir.glob("*.py")}
    assert actual_files == expected_files, f"Unexpected smode files: {actual_files}"

    for p in sorted(smode_dir.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        # Ensure zero global Metal atomics in any inline Metal source
        assert "atomic_" not in text, f"Global atomic found in {p.name}"
        # Ensure zero plain Metal `char` declarations in inline Metal strings
        metal_blocks = re.findall(r'r"""(.*?)"""', text, flags=re.DOTALL)
        for blk in metal_blocks:
            clean = re.sub(r"//[^\n]*", "", blk)
            assert not re.findall(r"(?<!signed\s)(?<!unsigned\s)\bchar\b", clean), (
                f"Plain `char` found in Metal block of {p.name}"
            )
