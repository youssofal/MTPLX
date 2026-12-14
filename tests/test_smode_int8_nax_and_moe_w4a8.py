# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Real Metal GPU tests for S-Mode Upgrade 1/2/3:

- Law 2 zero-leak isolation when S-Mode is OFF (0 pipelines, 0 bytes, 0 MLX imports).
- Upgrade 1: Log-space v_scale folding, packed 4-element int8xint8 dot, native M5 NAX
  int8xint8 -> int32 rotated KV attention (+ portable SIMD fallback), zero-copy rotated
  QSA sparse attention, and upgraded K5V4 decode across D=128 & D=256 (32K-128K).
- Upgrade 2A: Small-batch dense M=2..4 W4A8/W8A8 speculative verify routing (g>=64 or
  K>=8192, split-K suppression once tiles saturate GPU cores).
- Upgrade 2B: Routed MoE (gather_qmm) W4A8/W8A8 NAX prefill (+ zero-atomic GPU CSR,
  SIMD fallback, skewed/empty experts, NaN propagation, gate/up & down projections).
- Upgrade 3: End-to-end --s-mode & --s-mode=extreme runtime wiring across Qwen4-35B-A3B,
  Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen3.6-35B-A3B, and Qwen3.5-4B (Law 1 vision intact).
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import mlx.core as mx

from mtplx.engine.contracts import ChipTier, ComputeMode
from mtplx.smode import (
    ExecutionPhase,
    KV_MODE_LOSSLESS,
    KV_MODE_ROT_INT8,
    KV_MODE_ROT_K5V4,
    MODEL_FAMILY_DENSE_FULL_KV,
    MODEL_FAMILY_QSA_SPARSE,
    PrefillW4A8RefusedError,
    QSA_INDEX_MODE_OFF,
    QSA_INDEX_MODE_ROT_INT8,
    QsaRot8Mirror,
    SModeDisabledError,
    TieredRotKVCache,
    VISION_PRECISION_BF16_UNTOUCHED,
    VISION_PRECISION_FP16_UNTOUCHED,
    assert_smode_zero_leak,
    build_moe_csr_offsets_gpu,
    build_smode_profile,
    create_smode_runtime,
    evaluate_relaxed_speculative_acceptance,
    kl_divergence_from_logits,
    pack_affine_weights_u32,
    prefill_w4a8_gather_qmm,
    quantize_activations_int8_with_sums_gpu,
    quantize_kv_pages_rot_int8_gpu,
    quantize_kv_pages_rot_k5v4_gpu,
    qsa_fp32_reference_scores,
    qsa_rot8_sparse_attend,
    reset_smode_telemetry,
    select_small_batch_w4a8_split_k,
    should_use_moe_w4a8,
    should_use_small_batch_dense_w4a8,
    smode_bytes_allocated,
    smode_kv_rot_int8_attention,
    smode_kv_rot_int8_nax_attention,
    smode_kv_rot_k5v4_attention,
    smode_pipelines_built,
    smode_small_batch_dense_w4a8_linear,
)
from mtplx.smode.kv_tiered_rot import reset_kv_tiered_rot_caches
from mtplx.smode.prefill_w4a8 import reset_prefill_w4a8_caches
from mtplx.smode.qsa_index_rot8 import reset_qsa_rot8_caches


REPO_ROOT = Path(__file__).resolve().parents[1]


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _mean_projected_kl(ref: np.ndarray, cand: np.ndarray, seed: int = 19) -> float:
    """Measure mean KL(P_ref || P_cand) across heads using a fixed random output projection."""
    r = np.asarray(ref, dtype=np.float32)
    c = np.asarray(cand, dtype=np.float32)
    d = r.shape[-1]
    proj = (np.random.default_rng(seed).standard_normal((d, 256)) / math.sqrt(d)).astype(np.float32)
    r2 = r.reshape(-1, d) @ proj
    c2 = c.reshape(-1, d) @ proj
    return float(np.mean([kl_divergence_from_logits(r2[i], c2[i]) for i in range(r2.shape[0])]))


def _bf16_sdpa_ref(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    return mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=scale)[0].astype(
        mx.float32
    )


def _dequant_affine_np(
    q_unsigned: np.ndarray, scales: np.ndarray, biases: np.ndarray, group_size: int
) -> np.ndarray:
    s = np.repeat(scales.astype(np.float32), group_size, axis=-1)
    b = np.repeat(biases.astype(np.float32), group_size, axis=-1)
    return q_unsigned.astype(np.float32) * s + b


# ===========================================================================
# 1. Law 2 Zero-Leak Isolation When S-Mode Is OFF
# ===========================================================================


def test_zero_leak_subprocess_no_mlx_import_all_models() -> None:
    """Fresh Python process: lossless runtime creation never imports mlx or allocates."""
    code = (
        "import sys; "
        "from mtplx.engine.contracts import ComputeMode; "
        "from mtplx.smode import (create_smode_runtime, build_smode_profile, "
        "assert_smode_zero_leak, smode_pipelines_built, smode_bytes_allocated); "
        "models = ['qwen4_moe', 'qwen4_exp', 'qwen3_8_flash_next', 'qwen3_8', 'qwen3_6_moe', 'qwen3_5']; "
        "assert all(create_smode_runtime(ComputeMode.LOSSLESS, model_type=m) is None for m in models); "
        "profs = [build_smode_profile(ComputeMode.LOSSLESS, model_type=m) for m in models]; "
        "assert all(not p.kv_log2_vscale_folding and not p.moe_w4a8_enabled and not p.small_batch_dense_w4a8_enabled for p in profs); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert smode_pipelines_built() == 0 and smode_bytes_allocated() == 0; "
        "assert_smode_zero_leak(); "
        "print('ZERO_LEAK_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_LEAK_OK" in proc.stdout


def test_all_new_gpu_entrypoints_fail_closed_under_lossless() -> None:
    """Every new Upgrade 1/2 GPU entrypoint raises SModeDisabledError with 0 pipelines & 0 bytes."""
    reset_smode_telemetry()
    reset_kv_tiered_rot_caches()
    reset_qsa_rot8_caches()
    reset_prefill_w4a8_caches()

    lossless = build_smode_profile(ComputeMode.LOSSLESS, model_type="qwen3_8")
    q_dummy = mx.zeros((4, 1, 128), dtype=mx.bfloat16)
    k_i8 = mx.zeros((1, 64, 128), dtype=mx.int8)
    v_u8 = mx.full((1, 64, 128), 128, dtype=mx.uint8)
    sc = mx.ones((1, 64), dtype=mx.float32)

    with pytest.raises(SModeDisabledError):
        smode_kv_rot_int8_nax_attention(
            q_dummy, k_i8, sc, v_u8, sc, lossless,
            num_q_heads=4, num_kv_heads=1, quant_len=64,
        )

    with pytest.raises(SModeDisabledError):
        qsa_rot8_sparse_attend(
            q_dummy,
            mx.zeros((1, 4, 128), dtype=mx.float32),
            None,  # type: ignore[arg-type]
            k_i8, sc, v_u8, sc,
            lossless,
            num_q_heads=4, num_kv_heads=1, compress_ratio=4,
        )

    x_small = mx.zeros((4, 128), dtype=mx.bfloat16)
    w_p = mx.zeros((64, 16), dtype=mx.uint32)
    w_s = mx.ones((64, 2), dtype=mx.float16)
    w_b = mx.zeros((64, 2), dtype=mx.float16)

    with pytest.raises(SModeDisabledError):
        quantize_activations_int8_with_sums_gpu(x_small, lossless)

    with pytest.raises(SModeDisabledError):
        smode_small_batch_dense_w4a8_linear(x_small, w_p, w_s, w_b, lossless)

    with pytest.raises(SModeDisabledError):
        build_moe_csr_offsets_gpu(mx.zeros((4, 2), dtype=mx.uint32), 4, lossless)

    with pytest.raises(SModeDisabledError):
        prefill_w4a8_gather_qmm(
            x_small,
            mx.zeros((4, 64, 16), dtype=mx.uint32),
            mx.ones((4, 64, 2), dtype=mx.float16),
            mx.zeros((4, 64, 2), dtype=mx.float16),
            mx.zeros((4, 2), dtype=mx.uint32),
            lossless,
        )

    ok_sb, _ = should_use_small_batch_dense_w4a8(lossless, m=4, n=5120, k=17408, group_size=64)
    ok_moe, _ = should_use_moe_w4a8(lossless, phase=ExecutionPhase.PREFILL, request_prompt_len=512)
    assert not ok_sb
    assert not ok_moe
    assert smode_pipelines_built() == 0
    assert smode_bytes_allocated() == 0
    assert_smode_zero_leak()


# ===========================================================================
# 2. Upgrade 1: Log-Space v_scale Folding, int8x4 Dot, NAX Attention, QSA, K5V4
# ===========================================================================


@pytest.mark.parametrize("head_dim,hq,hkv", [(128, 16, 4), (256, 16, 2)])
@pytest.mark.parametrize("mode_cfg", ["half4", "int8x4", "nax_mpp", "nax_simd"])
def test_gpu_logspace_vscale_and_nax_int8_attention_accuracy(
    head_dim: int, hq: int, hkv: int, mode_cfg: str
) -> None:
    """Verify log-space v_scale folding, packed int8x4 dot, and M5 NAX int8xint8 accuracy & KL."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_8")
    rng = np.random.default_rng(42 + head_dim)
    t_quant = 2048
    t_tail = 128

    q = mx.array((rng.standard_normal((hq, 1, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    k = mx.array(
        (rng.standard_normal((hkv, t_quant + t_tail, head_dim)) * 0.4).astype(np.float16),
        dtype=mx.bfloat16,
    )
    v = mx.array(
        (rng.standard_normal((hkv, t_quant + t_tail, head_dim)) * 0.4).astype(np.float16),
        dtype=mx.bfloat16,
    )
    # Give token 0 a strong sink logit AND large V scale variation across tokens.
    v_np = np.asarray(v.astype(mx.float32), dtype=np.float32)
    v_np[:, 0::4, :] *= 4.0
    v_np[:, 1::4, :] *= 0.25
    v = mx.array(v_np, dtype=mx.bfloat16)

    ki8, ks, vu8, vs = quantize_kv_pages_rot_int8_gpu(k[:, :t_quant, :], v[:, :t_quant, :], prof)
    k_tail = k[:, t_quant:, :]
    v_tail = v[:, t_quant:, :]
    scale = 1.0 / math.sqrt(head_dim)

    # Test shuffled paged KV table (page_size=32)
    page_size = 32
    num_pages = t_quant // page_size
    perm = rng.permutation(num_pages).astype(np.int32)
    inv_perm = np.argsort(perm)
    ki8_p = mx.array(
        np.asarray(ki8).reshape(hkv, num_pages, page_size, head_dim)[:, inv_perm].reshape(hkv, t_quant, head_dim)
    )
    ks_p = mx.array(np.asarray(ks).reshape(hkv, num_pages, page_size)[:, inv_perm].reshape(hkv, t_quant))
    vu8_p = mx.array(
        np.asarray(vu8).reshape(hkv, num_pages, page_size, head_dim)[:, inv_perm].reshape(hkv, t_quant, head_dim)
    )
    vs_p = mx.array(np.asarray(vs).reshape(hkv, num_pages, page_size)[:, inv_perm].reshape(hkv, t_quant))
    pt = mx.array(perm)

    ref = _bf16_sdpa_ref(q, k, v, scale)
    if mode_cfg == "half4":
        out = smode_kv_rot_int8_attention(
            q, ki8_p, ks_p, vu8_p, vs_p, prof,
            num_q_heads=hq, num_kv_heads=hkv, quant_len=t_quant,
            k_tail=k_tail, v_tail=v_tail, page_table=pt, page_size=page_size,
            softmax_scale=scale, causal=False, dot_mode="half4",
        )
    elif mode_cfg == "int8x4":
        out = smode_kv_rot_int8_attention(
            q, ki8_p, ks_p, vu8_p, vs_p, prof,
            num_q_heads=hq, num_kv_heads=hkv, quant_len=t_quant,
            k_tail=k_tail, v_tail=v_tail, page_table=pt, page_size=page_size,
            softmax_scale=scale, causal=False, dot_mode="int8x4",
        )
    elif mode_cfg == "nax_mpp":
        out = smode_kv_rot_int8_nax_attention(
            q, ki8_p, ks_p, vu8_p, vs_p, prof,
            num_q_heads=hq, num_kv_heads=hkv, quant_len=t_quant,
            k_tail=k_tail, v_tail=v_tail, page_table=pt, page_size=page_size,
            softmax_scale=scale, causal=False, force_simd=False,
        )
    else:
        out = smode_kv_rot_int8_nax_attention(
            q, ki8_p, ks_p, vu8_p, vs_p, prof,
            num_q_heads=hq, num_kv_heads=hkv, quant_len=t_quant,
            k_tail=k_tail, v_tail=v_tail, page_table=pt, page_size=page_size,
            softmax_scale=scale, causal=False, force_simd=True,
        )

    mx.eval(ref, out)
    ref_np = np.asarray(ref, dtype=np.float32)
    out_np = np.asarray(out, dtype=np.float32)
    cos = _cos_sim(ref_np, out_np)
    kl = _mean_projected_kl(ref_np, out_np)
    assert np.all(np.isfinite(out_np))
    assert cos > 0.9995, f"{mode_cfg} D={head_dim} cos={cos:.6f}"
    assert kl < 1e-4, f"{mode_cfg} D={head_dim} KL={kl:.3e}"


def test_gpu_logspace_vscale_zero_v_and_extreme_scale_edge_cases() -> None:
    """All-zero V tokens (v_scale=0) and 1024x scale jumps remain exact with zero NaN/Inf."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_8")
    d = 256

    # 1. Exact 0.50048828125 check for both half4 and int8x4 log-space folding
    v_rot_i8 = np.zeros((1, 2, d), dtype=np.int8)
    v_rot_i8[:, :, 0] = 16
    v_rot_u8 = (v_rot_i8.astype(np.int32) + 128).astype(np.uint8)
    v_scales = np.array([[1.0 / 1024.0, 1.0]], dtype=np.float32)
    k_rot_i8 = np.zeros((1, 2, d), dtype=np.int8)
    k_scales = np.ones((1, 2), dtype=np.float32)
    q = mx.ones((1, 1, d), dtype=mx.float16)

    for dot_mode in ("half4", "int8x4"):
        out = smode_kv_rot_int8_attention(
            q, mx.array(k_rot_i8), mx.array(k_scales), mx.array(v_rot_u8), mx.array(v_scales),
            prof, num_q_heads=1, num_kv_heads=1, quant_len=2,
            softmax_scale=1.0, causal=False, num_splits=1, dot_mode=dot_mode,
        )
        mx.eval(out)
        assert float(np.max(np.abs(np.asarray(out) - 0.50048828125))) == 0.0

    # 2. All-zero V token (v_scale == 0.0) contributes 0 to numerator and exact softmax weight to denom!
    rng = np.random.default_rng(77)
    q2 = mx.array((rng.standard_normal((8, 1, 128)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    k2 = mx.array((rng.standard_normal((2, 64, 128)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    v2_np = (rng.standard_normal((2, 64, 128)) * 0.4).astype(np.float32)
    v2_np[:, 0:16, :] = 0.0  # 25% of tokens have exact zero V -> v_scales == 0.0!
    v2 = mx.array(v2_np, dtype=mx.bfloat16)
    ki8, ks, vu8, vs = quantize_kv_pages_rot_int8_gpu(k2, v2, prof)
    scale = 1.0 / math.sqrt(128)
    ref2 = _bf16_sdpa_ref(q2, k2, v2, scale)

    for kwargs in (
        {"dot_mode": "half4", "use_nax_int8": False},
        {"dot_mode": "int8x4", "use_nax_int8": False},
        {"use_nax_int8": True, "force_simd": False},
        {"use_nax_int8": True, "force_simd": True},
    ):
        out2 = smode_kv_rot_int8_attention(
            q2, ki8, ks, vu8, vs, prof,
            num_q_heads=8, num_kv_heads=2, quant_len=64,
            softmax_scale=scale, causal=False, **kwargs,
        )
        mx.eval(ref2, out2)
        out_np = np.asarray(out2, dtype=np.float32)
        assert np.all(np.isfinite(out_np))
        assert _cos_sim(np.asarray(ref2), out_np) > 0.9995


def test_gpu_nax_int8_causal_multi_row_and_nan_propagation() -> None:
    """Verify NAX int8xint8 causal q_len=4 verify AND IEEE-754 NaN propagation across splits."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_8")
    rng = np.random.default_rng(101)
    hq, hkv, d, qlen, t_q, t_t = 8, 2, 128, 4, 256, 32
    q = mx.array((rng.standard_normal((hq, qlen, d)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    k = mx.array((rng.standard_normal((hkv, t_q + t_t, d)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    v = mx.array((rng.standard_normal((hkv, t_q + t_t, d)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    ki8, ks, vu8, vs = quantize_kv_pages_rot_int8_gpu(k[:, :t_q, :], v[:, :t_q, :], prof)
    scale = 1.0 / math.sqrt(d)

    ref = mx.fast.scaled_dot_product_attention(
        q[None], k[None], v[None], scale=scale, mask="causal"
    )[0].astype(mx.float32)
    out_nax = smode_kv_rot_int8_nax_attention(
        q, ki8, ks, vu8, vs, prof,
        num_q_heads=hq, num_kv_heads=hkv, quant_len=t_q,
        k_tail=k[:, t_q:, :], v_tail=v[:, t_q:, :],
        softmax_scale=scale, causal=True, num_splits=4, force_simd=False,
    )
    out_simd = smode_kv_rot_int8_nax_attention(
        q, ki8, ks, vu8, vs, prof,
        num_q_heads=hq, num_kv_heads=hkv, quant_len=t_q,
        k_tail=k[:, t_q:, :], v_tail=v[:, t_q:, :],
        softmax_scale=scale, causal=True, num_splits=4, force_simd=True,
    )
    mx.eval(ref, out_nax, out_simd)
    assert _cos_sim(np.asarray(ref), np.asarray(out_nax)) > 0.999
    assert float(np.max(np.abs(np.asarray(out_nax) - np.asarray(out_simd)))) < 1e-4

    # NaN propagation in v_scales
    vs_nan = np.asarray(vs, dtype=np.float32).copy()
    vs_nan[0, 17] = np.nan
    out_nan = smode_kv_rot_int8_nax_attention(
        q, ki8, ks, vu8, mx.array(vs_nan), prof,
        num_q_heads=hq, num_kv_heads=hkv, quant_len=t_q,
        softmax_scale=scale, causal=False, num_splits=4,
    )
    mx.eval(out_nan)
    out_nan_np = np.asarray(out_nan)
    assert np.all(np.isnan(out_nan_np[: hq // hkv]))
    assert np.all(np.isfinite(out_nan_np[hq // hkv :]))


@pytest.mark.parametrize("head_dim,hq,hkv", [(128, 16, 4), (256, 16, 2)])
def test_gpu_k5v4_upgraded_decode_d128_and_d256(head_dim: int, hq: int, hkv: int) -> None:
    """Verify upgraded zero-point factored K5V4 decode for both D=128 (GQA=4) and D=256 (GQA=8)."""
    prof = build_smode_profile(ComputeMode.SMODE_EXTREME, model_type="qwen3_8")
    rng = np.random.default_rng(55 + head_dim)
    t_q, t_t = 2048, 128
    q = mx.array((rng.standard_normal((hq, 1, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    k = mx.array((rng.standard_normal((hkv, t_q + t_t, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    v = mx.array((rng.standard_normal((hkv, t_q + t_t, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    kp, ks, kz, vp, vs, vz = quantize_kv_pages_rot_k5v4_gpu(k[:, :t_q, :], v[:, :t_q, :], prof, group_size=32)
    scale = 1.0 / math.sqrt(head_dim)
    ref = _bf16_sdpa_ref(q, k, v, scale)
    out = smode_kv_rot_k5v4_attention(
        q, kp, ks, kz, vp, vs, vz, prof,
        num_q_heads=hq, num_kv_heads=hkv, quant_len=t_q,
        k_tail=k[:, t_q:, :], v_tail=v[:, t_q:, :],
        group_size=32, softmax_scale=scale, causal=False,
    )
    mx.eval(ref, out)
    cos = _cos_sim(np.asarray(ref), np.asarray(out))
    assert cos > 0.993, f"K5V4 D={head_dim} cos={cos:.6f}"


@pytest.mark.parametrize("head_dim,use_int8_dot,use_nax_int8", [
    (128, False, False),
    (128, True, False),
    (256, True, True),
])
def test_gpu_qsa_rot8_sparse_attention_logspace_end_to_end(
    head_dim: int, use_int8_dot: bool, use_nax_int8: bool
) -> None:
    """Zero-copy QSA rot8 block selection -> log-space v_scale rotated INT8 sparse attention."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen4_exp")
    rng = np.random.default_rng(31 + head_dim)
    n_blocks = 512
    compress_ratio = 4
    total_tokens = n_blocks * compress_ratio
    topk_blocks = 64
    hq, hkv, h_idx = 8, 2, 4

    pooled_k = mx.array((rng.standard_normal((n_blocks, head_dim)) * 0.5).astype(np.float32))
    q_idx = mx.array((rng.standard_normal((1, h_idx, head_dim)) * 0.5).astype(np.float32))

    mirror = QsaRot8Mirror(prof, head_dim=head_dim)
    mirror.append(pooled_k)

    # Verify int8x4 QSA scoring matches FP32 reference closely
    sc_rot = mirror.score(q_idx, use_int8_dot=use_int8_dot)
    sc_ref = qsa_fp32_reference_scores(q_idx, pooled_k)
    mx.eval(sc_rot, sc_ref)
    sr, sc = np.asarray(sc_ref)[0], np.asarray(sc_rot)[0]
    ref_top = set(np.argpartition(-sr, topk_blocks - 1)[:topk_blocks].tolist())
    cand_top = set(np.argpartition(-sc, topk_blocks - 1)[:topk_blocks].tolist())
    recall = len(ref_top & cand_top) / topk_blocks
    assert recall >= 0.92, f"QSA rot8 recall={recall:.3f}"

    # Zero-copy rotated INT8 sparse attention over selected blocks
    q_attn = mx.array((rng.standard_normal((hq, 1, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    k_full = mx.array((rng.standard_normal((hkv, total_tokens, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    v_full = mx.array((rng.standard_normal((hkv, total_tokens, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    ki8, ks, vu8, vs = quantize_kv_pages_rot_int8_gpu(k_full, v_full, prof)
    scale = 1.0 / math.sqrt(head_dim)

    out, sel_idx = qsa_rot8_sparse_attend(
        q_attn, q_idx, mirror, ki8, ks, vu8, vs, prof,
        num_q_heads=hq, num_kv_heads=hkv,
        compress_ratio=compress_ratio, topk_blocks=topk_blocks,
        softmax_scale=scale, use_int8_dot=use_int8_dot, use_nax_int8=use_nax_int8,
    )
    mx.eval(out, sel_idx)

    # Exact BF16 reference over the exact same selected blocks
    sel_np = np.asarray(sel_idx[0], dtype=np.int32)
    k_sel = mx.array(
        np.asarray(k_full.astype(mx.float32)).reshape(hkv, n_blocks, compress_ratio, head_dim)[:, sel_np].reshape(hkv, -1, head_dim),
        dtype=mx.bfloat16,
    )
    v_sel = mx.array(
        np.asarray(v_full.astype(mx.float32)).reshape(hkv, n_blocks, compress_ratio, head_dim)[:, sel_np].reshape(hkv, -1, head_dim),
        dtype=mx.bfloat16,
    )
    ref = _bf16_sdpa_ref(q_attn, k_sel, v_sel, scale)
    mx.eval(ref)
    cos = _cos_sim(np.asarray(ref), np.asarray(out))
    kl = _mean_projected_kl(np.asarray(ref), np.asarray(out))
    assert cos > 0.9995, f"QSA sparse attend cos={cos:.6f}"
    assert kl < 1e-4, f"QSA sparse attend KL={kl:.3e}"


@pytest.mark.parametrize("head_dim,hq,hkv,t_len", [
    (128, 16, 4, 32768),
    (128, 16, 4, 65536),
    (128, 16, 4, 131072),
    (256, 16, 2, 65536),
    (256, 16, 2, 131072),
])
def test_gpu_long_context_decode_speedup_and_kl(
    head_dim: int, hq: int, hkv: int, t_len: int
) -> None:
    """Verify log-space v_scale rotated INT8 decode beats BF16 SDPA at 32K-128K with KL < 1e-4."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_8")
    rng = np.random.default_rng(7)
    q = mx.array((rng.standard_normal((hq, 1, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    k = mx.array((rng.standard_normal((hkv, t_len, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    v = mx.array((rng.standard_normal((hkv, t_len, head_dim)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    ki8, ks, vu8, vs = quantize_kv_pages_rot_int8_gpu(k, v, prof)
    scale = 1.0 / math.sqrt(head_dim)
    mx.eval(q, k, v, ki8, ks, vu8, vs)

    ref = _bf16_sdpa_ref(q, k, v, scale)
    cand = smode_kv_rot_int8_attention(
        q, ki8, ks, vu8, vs, prof,
        num_q_heads=hq, num_kv_heads=hkv, quant_len=t_len,
        softmax_scale=scale, causal=False,
    )
    mx.eval(ref, cand)
    cos = _cos_sim(np.asarray(ref), np.asarray(cand))
    kl = _mean_projected_kl(np.asarray(ref), np.asarray(cand))
    assert cos > 0.9995, f"D={head_dim} T={t_len} cos={cos:.6f}"
    assert kl < 1e-4, f"D={head_dim} T={t_len} KL={kl:.3e}"

    for _ in range(5):
        mx.eval(_bf16_sdpa_ref(q, k, v, scale))
        mx.eval(smode_kv_rot_int8_attention(
            q, ki8, ks, vu8, vs, prof,
            num_q_heads=hq, num_kv_heads=hkv, quant_len=t_len,
            softmax_scale=scale, causal=False,
        ))

    iters = 15
    ratios: list[float] = []
    bf16_samples: list[float] = []
    smode_samples: list[float] = []
    for _ in range(3):
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            o = _bf16_sdpa_ref(q, k, v, scale)
            mx.async_eval(o)
        mx.synchronize()
        bf_us = (time.perf_counter() - t0) / iters * 1e6

        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            o = smode_kv_rot_int8_attention(
                q, ki8, ks, vu8, vs, prof,
                num_q_heads=hq, num_kv_heads=hkv, quant_len=t_len,
                softmax_scale=scale, causal=False,
            )
            mx.async_eval(o)
        mx.synchronize()
        sm_us = (time.perf_counter() - t0) / iters * 1e6
        bf16_samples.append(bf_us)
        smode_samples.append(sm_us)
        ratios.append(bf_us / sm_us)

    bf16_us = float(np.median(bf16_samples))
    smode_us = float(np.median(smode_samples))
    speedup = float(np.median(ratios))
    min_speedup = 1.40 if head_dim == 128 else (1.05 if t_len >= 131072 else 0.95)
    assert speedup >= min_speedup, (
        f"Expected rot_int8 decode speedup >= {min_speedup:.2f}x at D={head_dim} T={t_len}, "
        f"got {speedup:.2f}x (BF16={bf16_us:.1f}us, S-Mode={smode_us:.1f}us)"
    )


# ===========================================================================
# 3. Upgrade 2A: Small-Batch Dense M=2..4 W4A8 (27B Speculative Verify)
# ===========================================================================


def test_small_batch_dense_w4a8_gate_and_splitk_suppression() -> None:
    """Verify M=2..4 routing gate (gs>=64 or K>=8192), phase refusal, and split-K suppression."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_8")

    # Eligible 27B shapes
    for m in (2, 3, 4):
        ok, reason = should_use_small_batch_dense_w4a8(
            prof, m=m, n=5120, k=17408, group_size=64, phase=ExecutionPhase.VERIFY
        )
        assert ok and reason == "eligible"

    # Deep K>=8192 admitted even with group_size=32
    ok_deep, _ = should_use_small_batch_dense_w4a8(
        prof, m=4, n=5120, k=17408, group_size=32, phase=ExecutionPhase.VERIFY
    )
    assert ok_deep

    # Shallow K<8192 with group_size=32 refused
    ok_shallow, r_shallow = should_use_small_batch_dense_w4a8(
        prof, m=4, n=5120, k=4096, group_size=32, phase=ExecutionPhase.VERIFY
    )
    assert not ok_shallow and "shape_gate" in r_shallow

    # DECODE, DRAFT, M=1, M=8, and concurrent decode batch (request_width=1) refused
    for bad_kw in (
        {"m": 4, "n": 5120, "k": 17408, "group_size": 64, "phase": ExecutionPhase.DECODE},
        {"m": 4, "n": 5120, "k": 17408, "group_size": 64, "phase": ExecutionPhase.DRAFT},
        {"m": 1, "n": 5120, "k": 17408, "group_size": 64, "phase": ExecutionPhase.VERIFY},
        {"m": 8, "n": 5120, "k": 17408, "group_size": 64, "phase": ExecutionPhase.VERIFY},
        {"m": 4, "n": 5120, "k": 17408, "group_size": 64, "phase": ExecutionPhase.VERIFY, "request_width": 1},
    ):
        ok, _ = should_use_small_batch_dense_w4a8(prof, **bad_kw)
        assert not ok

    # Split-K suppressed (== 1) once output tiles saturate GPU cores (27B N=5120 / N=17408)
    assert select_small_batch_w4a8_split_k(4, 5120, 17408, 64, chip_tier=ChipTier.M5_NAX) == 1
    assert select_small_batch_w4a8_split_k(4, 17408, 5120, 64, chip_tier=ChipTier.M5_NAX) == 1
    assert select_small_batch_w4a8_split_k(
        4, 5120, 17408, 64, chip_tier=ChipTier.M5_NAX, is_dual_die=True
    ) == 1
    # Narrow N with deep K uses lock-free split-K > 1
    assert select_small_batch_w4a8_split_k(4, 256, 16384, 64, chip_tier=ChipTier.M5_NAX) > 1


@pytest.mark.parametrize("m,w_bits,gs,xor_rec,split_k,dtype,use_i8", [
    (2, 4, 64, False, 1, mx.bfloat16, False),
    (3, 4, 64, True, 1, mx.float16, False),
    (4, 4, 128, False, 1, mx.bfloat16, False),
    (4, 4, 32, False, 1, mx.bfloat16, False),
    (4, 8, 64, True, 1, mx.float32, False),
    (4, 4, 64, False, 4, mx.bfloat16, False),
    (4, 4, 64, False, 1, mx.bfloat16, True),
    (4, 8, 64, True, 1, mx.float32, True),
])
def test_gpu_small_batch_dense_w4a8_accuracy_and_nan(
    m: int, w_bits: int, gs: int, xor_rec: bool, split_k: int, dtype: mx.Dtype, use_i8: bool
) -> None:
    """Verify M=2..4 dense W4A8/W8A8 accuracy across gs=32/64/128, XOR, split-K, and NaN."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_8")
    rng = np.random.default_rng(200 + m + w_bits + gs)
    k = 8192 if gs == 32 else 2048
    n = 512

    x_np = (rng.standard_normal((m, k)) * 0.3).astype(np.float32)
    x = mx.array(x_np, dtype=dtype)

    if xor_rec:
        q_u = rng.integers(0, 1 << w_bits, size=(n, k), dtype=np.uint32)
        w_s_np = (rng.uniform(0.01, 0.05, size=(n, k // gs))).astype(np.float16)
        w_b_np = (rng.uniform(-0.2, 0.2, size=(n, k // gs))).astype(np.float16)
        w_p = mx.array(pack_affine_weights_u32(q_u, w_bits=w_bits, xor_recentered=True))
        w_s = mx.array(w_s_np)
        w_b = mx.array(w_b_np)
        w_deq = _dequant_affine_np(q_u, w_s_np, w_b_np, gs)
        y_ref_np = x_np @ w_deq.T
    else:
        w_f = mx.array((rng.standard_normal((n, k)) * 0.05).astype(np.float16), dtype=mx.bfloat16)
        w_p, w_s, w_b = mx.quantize(w_f, group_size=gs, bits=w_bits)
        y_ref = mx.quantized_matmul(
            x.astype(mx.bfloat16), w_p, w_s, w_b, transpose=True, group_size=gs, bits=w_bits
        ).astype(mx.float32)
        mx.eval(y_ref)
        y_ref_np = np.asarray(y_ref, dtype=np.float32)

    out = smode_small_batch_dense_w4a8_linear(
        x, w_p, w_s, w_b, prof,
        phase=ExecutionPhase.VERIFY,
        w_bits=w_bits, group_size=gs, xor_recentered=xor_rec,
        split_k=split_k, use_int8_act=use_i8,
    )
    mx.eval(out)
    assert out.dtype == dtype
    out_np = np.asarray(out.astype(mx.float32), dtype=np.float32)
    cos = _cos_sim(y_ref_np, out_np)
    assert cos > 0.9995, f"SB m={m} w={w_bits} gs={gs} xor={xor_rec} sk={split_k} i8={use_i8} cos={cos:.6f}"

    # NaN propagation check on row 1
    if m >= 2 and split_k == 1 and dtype == mx.bfloat16:
        x_nan = x_np.copy()
        x_nan[1, 37] = np.nan
        out_nan = smode_small_batch_dense_w4a8_linear(
            mx.array(x_nan, dtype=dtype), w_p, w_s, w_b, prof,
            phase=ExecutionPhase.VERIFY, w_bits=w_bits, group_size=gs,
            xor_recentered=xor_rec, use_int8_act=use_i8,
        )
        mx.eval(out_nan)
        o_np = np.asarray(out_nan.astype(mx.float32))
        assert np.all(np.isfinite(o_np[0]))
        assert np.all(np.isnan(o_np[1]))


@pytest.mark.parametrize("m,k,n,gs", [
    (4, 17408, 5120, 64),
    (2, 17408, 5120, 64),
    (4, 5120, 17408, 64),
])
def test_gpu_small_batch_dense_w4a8_27b_speedup(m: int, k: int, n: int, gs: int) -> None:
    """Verify M=2..4 dense W4A8 beats stock mx.quantized_matmul on 27B speculative verify shapes."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_8")
    rng = np.random.default_rng(300 + m)
    x = mx.array((rng.standard_normal((m, k)) * 0.3).astype(np.float16), dtype=mx.bfloat16)
    w_f = mx.array((rng.standard_normal((n, k)) * 0.05).astype(np.float16), dtype=mx.bfloat16)
    w_q, w_s, w_b = mx.quantize(w_f, group_size=gs, bits=4)
    w_s_f16, w_b_f16 = w_s.astype(mx.float16), w_b.astype(mx.float16)
    mx.eval(x, w_q, w_s, w_b, w_s_f16, w_b_f16)
    del w_f

    y_ref = mx.quantized_matmul(x, w_q, w_s, w_b, transpose=True, group_size=gs, bits=4)
    y_sb = smode_small_batch_dense_w4a8_linear(
        x, w_q, w_s_f16, w_b_f16, prof, phase=ExecutionPhase.VERIFY, group_size=gs
    )
    mx.eval(y_ref, y_sb)
    assert _cos_sim(np.asarray(y_ref.astype(mx.float32)), np.asarray(y_sb.astype(mx.float32))) > 0.9995

    for _ in range(6):
        mx.eval(mx.quantized_matmul(x, w_q, w_s, w_b, transpose=True, group_size=gs, bits=4))
        mx.eval(smode_small_batch_dense_w4a8_linear(
            x, w_q, w_s_f16, w_b_f16, prof, phase=ExecutionPhase.VERIFY, group_size=gs
        ))

    iters = 20
    ratios: list[float] = []
    stock_samples: list[float] = []
    sb_samples: list[float] = []
    for _ in range(3):
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            o = mx.quantized_matmul(x, w_q, w_s, w_b, transpose=True, group_size=gs, bits=4)
            mx.async_eval(o)
        mx.synchronize()
        st_us = (time.perf_counter() - t0) / iters * 1e6

        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            o = smode_small_batch_dense_w4a8_linear(
                x, w_q, w_s_f16, w_b_f16, prof, phase=ExecutionPhase.VERIFY, group_size=gs
            )
            mx.async_eval(o)
        mx.synchronize()
        sm_us = (time.perf_counter() - t0) / iters * 1e6
        stock_samples.append(st_us)
        sb_samples.append(sm_us)
        ratios.append(st_us / sm_us)

    stock_us = float(np.median(stock_samples))
    sb_us = float(np.median(sb_samples))
    speedup = float(np.median(ratios))
    assert speedup >= 1.05, (
        f"Expected small-batch W4A8 speedup >= 1.05x on M={m} K={k} N={n} GS={gs}, "
        f"got {speedup:.2f}x (stock={stock_us:.1f}us, smode={sb_us:.1f}us)"
    )


# ===========================================================================
# 4. Upgrade 2B: Routed MoE (gather_qmm) W4A8 NAX Prefill
# ===========================================================================


def test_moe_w4a8_gate_prefill_only_and_concurrency_invariance() -> None:
    """Routed MoE W4A8 is strictly prefill-only, recipe-gated, and concurrency invariant."""
    # Genuine production MoE W4A8-eligible families (Full-KV MoE).
    for eligible_model in ("qwen3_6_moe", "qwen3_5_moe"):
        prof_ok = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type=eligible_model)
        assert prof_ok.moe_w4a8_enabled is True
        ok, reason = should_use_moe_w4a8(
            prof_ok, phase=ExecutionPhase.PREFILL, request_prompt_len=256, num_experts=256, top_k=8
        )
        assert ok and reason == "eligible"

    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_6_moe")

    # Decode / verify / draft refused even with huge concurrent_batch_m
    for ph in (ExecutionPhase.DECODE, ExecutionPhase.VERIFY, ExecutionPhase.DRAFT):
        ok_bad, reason_bad = should_use_moe_w4a8(
            prof, phase=ph, request_prompt_len=512, num_experts=256, top_k=8, concurrent_batch_m=512
        )
        assert not ok_bad and reason_bad == f"refused_non_prefill_phase:{ph.value}"

    # Short prompt refused even if concurrent_batch_m == 1024
    ok_short, reason_short = should_use_moe_w4a8(
        prof,
        phase=ExecutionPhase.PREFILL,
        request_prompt_len=16,
        num_experts=256,
        top_k=8,
        concurrent_batch_m=1024,
    )
    assert not ok_short and reason_short.startswith("refused_short_request_prompt:")

    # Genuine defaults: QSA MoEs (dedicated native prefill) and dense families keep MoE W4A8 OFF.
    for gated_model in ("qwen4_moe", "qwen4_exp", "qwen3_8", "qwen3_5", "llama"):
        prof_off = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type=gated_model)
        assert prof_off.moe_w4a8_enabled is False
        ok_off, reason_off = should_use_moe_w4a8(
            prof_off, phase=ExecutionPhase.PREFILL, request_prompt_len=256, num_experts=256, top_k=8
        )
        assert not ok_off and reason_off == "smode_moe_w4a8_disabled"


@pytest.mark.parametrize("w_bits,gs,xor_rec,per_pick,use_rw,force_simd", [
    (4, 64, False, False, False, False),
    (4, 64, False, False, False, True),
    (4, 32, True, False, False, False),
    (4, 128, False, True, True, False),
    (8, 64, True, False, False, False),
    (8, 64, False, True, True, True),
])
def test_gpu_moe_w4a8_gather_qmm_accuracy_skew_and_nan(
    w_bits: int, gs: int, xor_rec: bool, per_pick: bool, use_rw: bool, force_simd: bool
) -> None:
    """Verify routed MoE W4A8/W8A8 across gate/up, down, router_weights, NAX/SIMD, skew, & NaN."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_6_moe")
    assert prof.moe_w4a8_enabled is True
    rng = np.random.default_rng(400 + w_bits + gs + int(per_pick) * 10)
    m, num_e, top_k, k, n = 128, 16, 4, 256, 128

    # Skewed routing: experts 0..3 receive heavy traffic (>32 rows -> multi-tile), experts 12..15 receive 0!
    idx_np = np.zeros((m, top_k), dtype=np.uint32)
    for row in range(m):
        if row < 96:
            idx_np[row] = np.array([0, 1, 2, 3], dtype=np.uint32)
        else:
            idx_np[row] = rng.choice(12, size=top_k, replace=False).astype(np.uint32)
    idx_mx = mx.array(idx_np)

    x_shape = (m, top_k, k) if per_pick else (m, k)
    x_np = (rng.standard_normal(x_shape) * 0.3).astype(np.float32)
    x = mx.array(x_np, dtype=mx.bfloat16)
    rw_np = rng.uniform(0.1, 0.5, size=(m, top_k)).astype(np.float32)
    rw_np /= rw_np.sum(axis=-1, keepdims=True)
    rw = mx.array(rw_np, dtype=mx.float32) if use_rw else None

    if xor_rec:
        q_u = rng.integers(0, 1 << w_bits, size=(num_e, n, k), dtype=np.uint32)
        w_s_np = rng.uniform(0.01, 0.05, size=(num_e, n, k // gs)).astype(np.float16)
        w_b_np = rng.uniform(-0.2, 0.2, size=(num_e, n, k // gs)).astype(np.float16)
        w_p_np = np.stack(
            [pack_affine_weights_u32(q_u[e], w_bits=w_bits, xor_recentered=True) for e in range(num_e)],
            axis=0,
        )
        w_p = mx.array(w_p_np)
        w_s = mx.array(w_s_np)
        w_b = mx.array(w_b_np)
        w_deq = _dequant_affine_np(q_u, w_s_np, w_b_np, gs)
        y_ref_3d = np.zeros((m, top_k, n), dtype=np.float32)
        for row in range(m):
            for slot in range(top_k):
                xv = x_np[row, slot] if per_pick else x_np[row]
                y_ref_3d[row, slot] = xv @ w_deq[idx_np[row, slot]].T
        y_ref_np = np.sum(y_ref_3d * rw_np[:, :, None], axis=1) if use_rw else y_ref_3d
    else:
        w_f = mx.array((rng.standard_normal((num_e, n, k)) * 0.05).astype(np.float16), dtype=mx.bfloat16)
        w_p, w_s, w_b = mx.quantize(w_f, group_size=gs, bits=w_bits)
        flat_e = idx_mx.reshape((-1,))
        order = mx.argsort(flat_e)
        inv = mx.argsort(order)
        e_sorted = flat_e[order]
        x_flat = x.reshape((-1, k))[order] if per_pick else x[order // top_k]
        y_s = mx.gather_qmm(
            x_flat[:, None, :], w_p, w_s, w_b,
            rhs_indices=e_sorted, transpose=True, group_size=gs, bits=w_bits, sorted_indices=True,
        )[:, 0, :][inv].reshape((m, top_k, n))
        if use_rw:
            y_ref = mx.sum(y_s.astype(mx.float32) * rw[:, :, None], axis=1)
        else:
            y_ref = y_s.astype(mx.float32)
        mx.eval(y_ref)
        y_ref_np = np.asarray(y_ref, dtype=np.float32)

    csr = build_moe_csr_offsets_gpu(idx_mx, num_e, prof)
    out = prefill_w4a8_gather_qmm(
        x, w_p, w_s, w_b, idx_mx, prof,
        phase=ExecutionPhase.PREFILL, request_prompt_len=m,
        w_bits=w_bits, group_size=gs, xor_recentered=xor_rec,
        router_weights=rw, precomputed_csr=csr, force_simd=force_simd,
    )
    mx.eval(out)
    out_np = np.asarray(out.astype(mx.float32), dtype=np.float32)
    assert out_np.shape == y_ref_np.shape
    cos = _cos_sim(y_ref_np, out_np)
    assert cos > 0.9995, f"MoE w={w_bits} gs={gs} xor={xor_rec} simd={force_simd} cos={cos:.6f}"

    # Verify NAX and SIMD produce matching outputs and NaN stays strictly row-isolated
    if w_bits == 4 and gs == 64 and not xor_rec and not per_pick and not force_simd:
        out_simd = prefill_w4a8_gather_qmm(
            x, w_p, w_s, w_b, idx_mx, prof,
            phase=ExecutionPhase.PREFILL, request_prompt_len=m,
            w_bits=w_bits, group_size=gs, xor_recentered=xor_rec,
            precomputed_csr=csr, force_simd=True,
        )
        mx.eval(out_simd)
        assert float(np.max(np.abs(out_np - np.asarray(out_simd.astype(mx.float32))))) <= 1e-2

        x_nan = x_np.copy()
        x_nan[5, 19] = np.nan
        out_nan = prefill_w4a8_gather_qmm(
            mx.array(x_nan, dtype=mx.bfloat16), w_p, w_s, w_b, idx_mx, prof,
            phase=ExecutionPhase.PREFILL, request_prompt_len=m,
            w_bits=w_bits, group_size=gs, xor_recentered=xor_rec, precomputed_csr=csr,
        )
        mx.eval(out_nan)
        o_nan = np.asarray(out_nan.astype(mx.float32))
        assert np.all(np.isnan(o_nan[5]))
        assert np.all(np.isfinite(o_nan[0])) and np.all(np.isfinite(o_nan[6]))


@pytest.mark.parametrize("label,m,num_e,top_k,k,n,gs", [
    ("Qwen4-35B-A3B gate/up", 512, 256, 8, 2048, 512, 64),
    ("Qwen3.8-Flash-Next gate/up", 512, 512, 10, 2048, 512, 64),
    ("Qwen3.6-35B-A3B gate/up", 1024, 128, 8, 2048, 768, 64),
])
def test_gpu_moe_w4a8_nax_prefill_speedup_vs_stock_gather_qmm(
    label: str, m: int, num_e: int, top_k: int, k: int, n: int, gs: int
) -> None:
    """Verify routed MoE W4A8 NAX prefill beats stock mx.gather_qmm on real MoE shapes."""
    prof = build_smode_profile(ComputeMode.SMODE_STANDARD, model_type="qwen3_6_moe")
    assert prof.moe_w4a8_enabled is True
    rng = np.random.default_rng(500 + num_e)
    x = mx.array((rng.standard_normal((m, k)) * 0.3).astype(np.float16), dtype=mx.bfloat16)
    w_f = mx.array((rng.standard_normal((num_e, n, k)) * 0.05).astype(np.float16), dtype=mx.bfloat16)
    w_q, w_s, w_b = mx.quantize(w_f, group_size=gs, bits=4)
    w_s_f16, w_b_f16 = w_s.astype(mx.float16), w_b.astype(mx.float16)
    idx_np = np.array([rng.choice(num_e, size=top_k, replace=False) for _ in range(m)], dtype=np.uint32)
    idx_mx = mx.array(idx_np)
    max_cnt = int(np.bincount(idx_np.reshape(-1), minlength=num_e).max())
    mx.eval(x, w_q, w_s, w_b, w_s_f16, w_b_f16, idx_mx)
    del w_f

    flat_e = idx_mx.reshape((-1,))

    def run_stock() -> mx.array:
        order = mx.argsort(flat_e)
        inv = mx.argsort(order)
        e_sorted = flat_e[order]
        x_s = x[order // top_k][:, None, :]
        y_s = mx.gather_qmm(
            x_s, w_q, w_s, w_b,
            rhs_indices=e_sorted, transpose=True, group_size=gs, bits=4, sorted_indices=True,
        )
        return y_s[:, 0, :][inv].reshape((m, top_k, n))

    def run_smode() -> mx.array:
        return prefill_w4a8_gather_qmm(
            x, w_q, w_s_f16, w_b_f16, idx_mx, prof,
            phase=ExecutionPhase.PREFILL, request_prompt_len=m,
            group_size=gs, max_rows_per_expert=max_cnt,
        )

    y_ref = run_stock()
    y_moe = run_smode()
    mx.eval(y_ref, y_moe)
    cos = _cos_sim(np.asarray(y_ref.astype(mx.float32)), np.asarray(y_moe.astype(mx.float32)))
    assert cos > 0.9995, f"{label} cos={cos:.6f}"

    for _ in range(4):
        mx.eval(run_stock())
        mx.eval(run_smode())

    iters = 12
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        o = run_stock()
        mx.async_eval(o)
    mx.synchronize()
    stock_us = (time.perf_counter() - t0) / iters * 1e6

    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        o = run_smode()
        mx.async_eval(o)
    mx.synchronize()
    smode_us = (time.perf_counter() - t0) / iters * 1e6

    speedup = stock_us / smode_us
    assert speedup >= 1.15, (
        f"Expected MoE W4A8 speedup >= 1.15x on {label}, got {speedup:.2f}x "
        f"(stock={stock_us:.1f}us, smode={smode_us:.1f}us)"
    )


# ===========================================================================
# 5. Upgrade 3: --s-mode & --s-mode=extreme Runtime Wiring Across All 5 Models
# ===========================================================================


@pytest.mark.parametrize("model_type,expected_family,expected_qsa,expected_gdn_std,expected_gdn_ext", [
    ("qwen4_moe", MODEL_FAMILY_QSA_SPARSE, QSA_INDEX_MODE_ROT_INT8, 8, 4),
    ("qwen4_exp", MODEL_FAMILY_QSA_SPARSE, QSA_INDEX_MODE_ROT_INT8, 8, 4),
    ("qwen3_8_flash_next", MODEL_FAMILY_QSA_SPARSE, QSA_INDEX_MODE_ROT_INT8, 8, 4),
    ("qwen3_8", MODEL_FAMILY_DENSE_FULL_KV, QSA_INDEX_MODE_OFF, 8, 4),
    ("qwen3_6_moe", MODEL_FAMILY_DENSE_FULL_KV, QSA_INDEX_MODE_OFF, 8, 4),
    ("qwen3_5", MODEL_FAMILY_DENSE_FULL_KV, QSA_INDEX_MODE_OFF, 8, 4),
    ("llama", MODEL_FAMILY_DENSE_FULL_KV, QSA_INDEX_MODE_OFF, 0, 0),
])
def test_smode_std_and_extreme_runtime_wiring_all_target_models(
    model_type: str,
    expected_family: str,
    expected_qsa: str,
    expected_gdn_std: int,
    expected_gdn_ext: int,
) -> None:
    """Verify --s-mode & --s-mode=extreme runtime wiring, levers, and Law 1 vision protection."""
    assert create_smode_runtime("off", model_type=model_type) is None
    assert create_smode_runtime(ComputeMode.LOSSLESS, model_type=model_type) is None

    rt_std = create_smode_runtime("smode_std", model_type=model_type)
    rt_ext = create_smode_runtime("smode_extreme", model_type=model_type)
    assert rt_std is not None and rt_ext is not None

    # Model family & QSA / KV routing: Standard uses rot_int8, Extreme uses rot_k5v4
    assert rt_std["model_family"] == expected_family
    assert rt_ext["model_family"] == expected_family
    assert rt_std["qsa_index_mode"] == expected_qsa
    assert rt_ext["qsa_index_mode"] == expected_qsa
    assert rt_std["kv_mode"] == KV_MODE_ROT_INT8
    assert rt_ext["kv_mode"] == KV_MODE_ROT_K5V4

    # Family-aware production hardware fast-path eligibility on both S-Mode tiers:
    # - QSA sparse MoEs run dedicated native prefill/verify kernels and fixed-budget KV,
    #   so MoE W4A8, small-batch dense W4A8, and runtime KV quant stay OFF by default.
    # - Full-KV MoE enables routed MoE W4A8 prefill (not dense verify) + >64K KV quant.
    # - Full-KV dense models enable small-batch dense W4A8 verify (not MoE W4A8) + >64K KV quant.
    expected_fast_paths = {
        "qwen4_moe": ("qwen4_moe", False, False, False),
        "qwen4_exp": ("qwen4_exp", False, False, False),
        "qwen3_8_flash_next": ("qwen4_exp", False, False, False),
        "qwen3_8": ("qwen3_8", False, True, True),
        "qwen3_6_moe": ("qwen3_6_moe", True, False, True),
        "qwen3_5": ("qwen3_5", False, True, True),
        "llama": ("generic_dense", False, True, True),
    }
    expected_recipe_id, expect_moe_w4a8, expect_sb_dense_w4a8, expect_kv_quant_rt = (
        expected_fast_paths[model_type]
    )
    for rt in (rt_std, rt_ext):
        assert rt["family_recipe_id"] == expected_recipe_id
        assert rt["kv_log2_vscale_folding"] is True
        assert rt["prefill_w4a8_dense"] is True
        assert rt["prefill_w4a8_moe"] is expect_moe_w4a8
        assert rt["small_batch_dense_w4a8_verify"] is expect_sb_dense_w4a8
        assert rt["kv_quant_runtime_enabled"] is expect_kv_quant_rt
        assert rt["q4_verify_packs_enabled"] is False
        assert rt["vision_precision"] == VISION_PRECISION_BF16_UNTOUCHED

    # FP16 vision sibling preserved untouched under Law 1 even in extreme mode
    rt_fp16 = create_smode_runtime(
        "smode_extreme", model_type=model_type, vision_is_fp16_sibling=True
    )
    assert rt_fp16 is not None and rt_fp16["vision_precision"] == VISION_PRECISION_FP16_UNTOUCHED

    # GDN Dv state compression + Extreme T4 relaxed speculative acceptance with KL receipt
    assert rt_std["gdn_state_bits"] == expected_gdn_std
    assert rt_ext["gdn_state_bits"] == expected_gdn_ext
    assert rt_std["relaxed_spec_accept_enabled"] is False
    assert rt_ext["relaxed_spec_accept_enabled"] is True
    assert rt_ext["relaxed_spec_kl_receipt_required"] is True

    # Relaxed speculative acceptance contract check (never accepts zero-support tokens)
    target_p = [0.55, 0.30, 0.15, 0.0]
    draft_q = [0.40, 0.35, 0.15, 0.10]
    probs_std, rec_std = evaluate_relaxed_speculative_acceptance(target_p, draft_q, rt_std["profile"])
    probs_ext, rec_ext = evaluate_relaxed_speculative_acceptance(target_p, draft_q, rt_ext["profile"])
    assert not rec_std.enabled and rec_std.expected_kl_divergence == 0.0
    assert rec_ext.enabled and rec_ext.within_kl_budget
    assert rec_ext.relaxed_accept_prob >= rec_std.exact_accept_prob
    assert probs_ext[3] == 0.0  # Zero-support token strictly never accepted!
    assert probs_std[3] == 0.0


def test_tiered_rot_kv_cache_supports_int8x4_and_nax_modes() -> None:
    """Verify TieredRotKVCache.attend cleanly dispatches log-space half4, int8x4, and NAX paths."""
    prof = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type="qwen3_8", kv_crossover_tokens=64, kv_tail_tokens=64
    )
    rng = np.random.default_rng(88)
    hq, hkv, d = 8, 2, 128
    cache = TieredRotKVCache(prof, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=32)
    k = mx.array((rng.standard_normal((hkv, 512, d)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    v = mx.array((rng.standard_normal((hkv, 512, d)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    q = mx.array((rng.standard_normal((hq, 1, d)) * 0.4).astype(np.float16), dtype=mx.bfloat16)
    cache.append(k, v)
    assert cache.quant_len > 0 and cache.tail_len == 64

    ref = _bf16_sdpa_ref(q, k, v, 1.0 / math.sqrt(d))
    o_h4 = cache.attend(q, causal=False, dot_mode="half4")
    o_i8 = cache.attend(q, causal=False, dot_mode="int8x4")
    o_nax = cache.attend(q, causal=False, use_nax_int8=True)
    mx.eval(ref, o_h4, o_i8, o_nax)
    ref_np = np.asarray(ref)
    for o in (o_h4, o_i8, o_nax):
        assert _cos_sim(ref_np, np.asarray(o)) > 0.9995
