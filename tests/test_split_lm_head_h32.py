"""Unit tests for clean-room block FWHT, non-negative ALS/WLS, split vocab, and forge v5."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwitchLinear

from mtplx.commands.forge_split_h32 import (
    EXPECTED_VISION_TENSORS,
    ForgeSplitH32Error,
    QWEN4_NATIVE_SAMPLER,
    V5SplitH32Config,
    build_mtplx_runtime_json,
    module_policy,
    plan_v5_split_h32,
)
from mtplx.kernels.split_lm_head import (
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_HOT_COUNT,
    DEFAULT_VOCAB_SIZE,
    SplitPrecisionEmbedding,
    SplitPrecisionLMHead,
    SplitPrecisionVocabSpec,
    TokenFrequencyRanking,
    build_token_frequency_ranking,
    validate_permutation,
)
from mtplx.quant_hadamard import (
    HADAMARD_SIGNS_SUFFIX,
    HadamardRotatedQuantizedLinear,
    HadamardRotatedSwitchQuantizedLinear,
    M1_THREADGROUP_LIMIT,
    affine_wls_quantize,
    fwht_block,
    fwht_block_mlx,
    fwht_threadgroup_size,
    hadamard_dequantize_affine,
    hadamard_quantize_affine,
    has_active_hadamard_modules,
    install_hadamard_wrappers,
    load_hadamard_pack_compat,
    make_incoherence_signs,
    rotate_diagonal_imatrix,
)


def _explicit_sylvester_hadamard(size: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < size:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(size)


def _no_negative_zero_or_neg(scales: mx.array) -> None:
    s_np = np.asarray(scales.astype(mx.float32))
    assert np.all(s_np >= 0.0), f"Found negative scales: min={s_np.min()}"
    assert not np.any(np.signbit(s_np)), "Found negative zero (-0.0) scale"


# ---------------------------------------------------------------------------
# FWHT tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("shape", [(256,), (7, 256), (2, 5, 256)])
@pytest.mark.parametrize("use_signs", [False, True])
def test_fwht_involution_and_orthogonality_fp32(
    block_size: int,
    shape: tuple[int, ...],
    use_signs: bool,
) -> None:
    mx.random.seed(100 + block_size + len(shape) + int(use_signs))
    x = mx.random.normal(shape).astype(mx.float32)
    signs = make_incoherence_signs(shape[-1], seed=f"test:{block_size}", dtype=mx.int8) if use_signs else None

    y_metal = fwht_block(x, block_size, signs, use_metal=True)
    y_mlx = fwht_block_mlx(x, block_size, signs)
    rt = fwht_block(y_metal, block_size, signs, use_metal=True)
    mx.eval(y_metal, y_mlx, rt)

    # Exact parity between Metal simd_shuffle_xor kernel and vectorized MLX fallback.
    max_parity = float(mx.max(mx.abs(y_metal - y_mlx)))
    assert max_parity < 1e-6, f"Metal vs MLX mismatch: {max_parity}"

    # Involution: Q(Q(x)) == x.
    max_inv = float(mx.max(mx.abs(rt - x)))
    assert max_inv < 1e-5, f"Involution error {max_inv} for B={block_size}, shape={shape}"

    # Orthogonality: ||Q(x)||_2 == ||x||_2 per vector.
    norm_x = mx.sqrt(mx.sum(x * x, axis=-1))
    norm_y = mx.sqrt(mx.sum(y_metal * y_metal, axis=-1))
    norm_err = float(mx.max(mx.abs(norm_y - norm_x)))
    assert norm_err < 1e-5, f"Norm drift {norm_err} for B={block_size}"


@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("dtype,atol", [(mx.float16, 2e-2), (mx.bfloat16, 8e-2)])
@pytest.mark.parametrize("shape", [(128,), (3, 4, 256)])
def test_fwht_involution_low_precision(
    block_size: int,
    dtype: mx.Dtype,
    atol: float,
    shape: tuple[int, ...],
) -> None:
    mx.random.seed(777 + block_size)
    x = (mx.random.normal(shape) * 0.5).astype(dtype)
    signs = make_incoherence_signs(shape[-1], seed=42, dtype=mx.float32)

    y_metal = fwht_block(x, block_size, signs, use_metal=True)
    y_mlx = fwht_block_mlx(x, block_size, signs)
    rt = fwht_block(y_metal, block_size, signs, use_metal=True)
    mx.eval(y_metal, y_mlx, rt)

    assert y_metal.dtype == dtype
    assert rt.dtype == dtype
    assert float(mx.max(mx.abs(y_metal.astype(mx.float32) - y_mlx.astype(mx.float32)))) <= atol * 0.25
    assert float(mx.max(mx.abs(rt.astype(mx.float32) - x.astype(mx.float32)))) <= atol


@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_fwht_matches_explicit_sylvester_and_dot_product(block_size: int) -> None:
    rng = np.random.default_rng(block_size)
    x_np = rng.standard_normal((5, block_size)).astype(np.float32)
    w_np = rng.standard_normal((9, block_size)).astype(np.float32)
    signs = make_incoherence_signs(block_size, seed=99, dtype=mx.int8)
    s_np = np.asarray(signs, dtype=np.float64)

    h = _explicit_sylvester_hadamard(block_size)
    q = (s_np[:, None] * h) * s_np[None, :]
    ref = (x_np.astype(np.float64) @ q.T).astype(np.float32)

    x_mx = mx.array(x_np)
    w_mx = mx.array(w_np)
    rx = fwht_block(x_mx, block_size, signs)
    rw = fwht_block(w_mx, block_size, signs)
    mx.eval(rx, rw)

    np.testing.assert_allclose(np.asarray(rx), ref, atol=1e-5, rtol=1e-5)

    # Exact IEEE-754 FP32 dot-product equivalence: <Qx, Qw> == <x, w>
    # (NumPy computes true 24-bit FP32, avoiding GPU TF32 matmul rounding).
    dot_unrot = x_np @ w_np.T
    dot_rot = np.asarray(rx, dtype=np.float32) @ np.asarray(rw, dtype=np.float32).T
    np.testing.assert_allclose(dot_rot, dot_unrot, atol=1e-4, rtol=1e-5)

    # One-sided pre/post inverse pairing.
    y_pre = fwht_block(x_mx, block_size, signs, sign_mode="pre")
    x_back = fwht_block(y_pre, block_size, signs, sign_mode="post")
    mx.eval(x_back)
    assert float(mx.max(mx.abs(x_back - x_mx))) < 1e-5


def test_signs_determinism_and_m1_threadgroup_cap() -> None:
    s1 = make_incoherence_signs(2048, seed="layer.0.gate_proj", dtype=mx.int8)
    s2 = make_incoherence_signs(2048, seed="layer.0.gate_proj", dtype=mx.int8)
    s3 = make_incoherence_signs(2048, seed="layer.1.gate_proj", dtype=mx.int8)
    mx.eval(s1, s2, s3)
    assert bool(mx.array_equal(s1, s2))
    assert not bool(mx.array_equal(s1, s3))
    uniq = set(np.asarray(s1).tolist())
    assert uniq == {-1, 1}

    for n_blocks in (1, 2, 7, 64, 4096, 1_000_000):
        tg = fwht_threadgroup_size(n_blocks)
        assert 32 <= tg <= M1_THREADGROUP_LIMIT
        assert tg % 32 == 0


def test_rotate_diagonal_imatrix_matches_exact_q_diag_qt() -> None:
    rng = np.random.default_rng(123)
    h_vec = rng.uniform(0.1, 10.0, size=(128,)).astype(np.float32)
    h_rot = np.asarray(rotate_diagonal_imatrix(mx.array(h_vec), block_size=32))
    h32 = _explicit_sylvester_hadamard(32)
    expected = []
    for i in range(0, 128, 32):
        blk = h_vec[i : i + 32].astype(np.float64)
        expected.append(np.diag(h32 @ np.diag(blk) @ h32.T))
    np.testing.assert_allclose(h_rot, np.concatenate(expected), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Hadamard quantization & non-negative scale guard tests
# ---------------------------------------------------------------------------


def test_h32_beats_unrotated_affine_4bit_on_outliers_and_no_neg_scales() -> None:
    rng = np.random.default_rng(2026)
    base = rng.normal(0.0, 0.04, size=(256, 512)).astype(np.float32)
    # Inject heavy-tailed channel + sparse element outliers (classic LLM profile).
    hot_cols = rng.choice(512, size=16, replace=False)
    base[:, hot_cols] *= 22.0
    spike_r = rng.integers(0, 256, size=128)
    spike_c = rng.integers(0, 512, size=128)
    base[spike_r, spike_c] += rng.choice([-1.0, 1.0], size=128) * 1.8

    w = mx.array(base, dtype=mx.bfloat16)
    w_f32 = w.astype(mx.float32)

    # Naive unrotated 4-bit g=64 affine baseline.
    qn, sn, bn = mx.quantize(w, group_size=64, bits=4, mode="affine")
    rn = mx.dequantize(qn, sn, bn, group_size=64, bits=4, mode="affine").astype(mx.float32)
    naive_mse = float(mx.mean(mx.square(rn - w_f32)))

    # Hadamard-32 rotated 4-bit g=64 + ALS/WLS.
    res = hadamard_quantize_affine(
        w,
        bits=4,
        group_size=64,
        block_size=32,
        seed=4042,
        als_iters=3,
    )
    q_w, scales, biases, signs = res
    w_rec = hadamard_dequantize_affine(
        q_w,
        scales,
        biases,
        signs,
        bits=4,
        group_size=64,
        block_size=32,
        dtype=mx.float32,
    )
    mx.eval(w_rec, scales)
    h32_mse = float(mx.mean(mx.square(w_rec - w_f32)))

    _no_negative_zero_or_neg(scales)
    assert res.stats["neg_scales"] == 0.0
    assert abs(res.stats["mse"] - h32_mse) / max(1e-12, h32_mse) < 1e-4
    # On 22x channel spikes, H32 rotation should slash MSE dramatically (> 3x lower).
    assert h32_mse < naive_mse / 3.0, f"Expected H32 MSE << naive MSE: {h32_mse} vs {naive_mse}"
    assert res.stats["cos"] > 0.99


def test_negative_scale_groups_canonicalized_never_zeroed() -> None:
    """Regression guard for mx.quantize emitting negative affine group scales."""
    mx.random.seed(0)
    w = (mx.random.normal((256, 64)) * 0.05).astype(mx.bfloat16)
    qp, sp, bp = mx.quantize(w, group_size=64, bits=4, mode="affine")
    neg_in_stock = int(mx.sum(sp < 0))
    assert neg_in_stock > 50, f"Expected stock mx.quantize negative scales, saw {neg_in_stock}"

    rp = mx.dequantize(qp, sp, bp, group_size=64, bits=4, mode="affine").astype(mx.float32)
    w_f32 = w.astype(mx.float32)
    plain_rmse = math.sqrt(float(mx.mean(mx.square(rp - w_f32))))

    # Unweighted ALS.
    qw, sw, bw = affine_wls_quantize(w, bits=4, group_size=64, als_iters=4)
    rw = mx.dequantize(qw, sw, bw, group_size=64, bits=4, mode="affine").astype(mx.float32)
    mx.eval(rw, sw)
    _no_negative_zero_or_neg(sw)
    refit_rmse = math.sqrt(float(mx.mean(mx.square(rw - w_f32))))
    cos = float(mx.sum(w_f32 * rw) / (mx.sqrt(mx.sum(w_f32 * w_f32)) * mx.sqrt(mx.sum(rw * rw))))
    assert cos > 0.99, f"Broken negative-scale refit cos={cos}"
    assert refit_rmse < plain_rmse, f"Expected refit RMSE {refit_rmse} < plain {plain_rmse}"

    # Importance-weighted ALS.
    rng = np.random.default_rng(7)
    im = mx.array(rng.lognormal(0.0, 1.0, size=(64,)).astype(np.float32))
    qw2, sw2, bw2 = affine_wls_quantize(w, bits=4, group_size=64, imatrix=im, als_iters=4)
    rw2 = mx.dequantize(qw2, sw2, bw2, group_size=64, bits=4, mode="affine").astype(mx.float32)
    mx.eval(rw2, sw2)
    _no_negative_zero_or_neg(sw2)
    plain_wrmse = math.sqrt(float(mx.mean(im * mx.square(rp - w_f32))))
    refit_wrmse = math.sqrt(float(mx.mean(im * mx.square(rw2 - w_f32))))
    assert refit_wrmse < plain_wrmse


def test_hadamard_double_rotation_and_3d_expert_chunking() -> None:
    mx.random.seed(11)
    w2 = (mx.random.normal((128, 256)) * 0.05).astype(mx.bfloat16)
    res2 = hadamard_quantize_affine(
        w2,
        bits=8,
        group_size=64,
        block_size=32,
        rotate_output=True,
        out_block_size=64,
        seed="double-rot",
        als_iters=1,
    )
    rec2 = hadamard_dequantize_affine(
        res2.weight,
        res2.scales,
        res2.biases,
        res2.signs,
        bits=8,
        group_size=64,
        block_size=32,
        out_signs=res2.out_signs,
        out_block_size=res2.out_block_size,
        dtype=mx.float32,
    )
    mx.eval(rec2, res2.scales)
    _no_negative_zero_or_neg(res2.scales)
    assert res2.stats["cos"] > 0.9999
    rel = float(mx.sqrt(mx.mean(mx.square(rec2 - w2.astype(mx.float32)))) / mx.sqrt(mx.mean(mx.square(w2.astype(mx.float32)))))
    assert rel < 0.01

    # 3D MoE tensor chunked vs unchunked exact match.
    w3 = (mx.random.normal((10, 32, 128)) * 0.05).astype(mx.bfloat16)
    im3 = mx.abs(mx.random.normal((10, 1, 128)).astype(mx.float32)) + 0.1
    r_full = hadamard_quantize_affine(w3, bits=4, group_size=64, block_size=32, seed=5, imatrix=im3, expert_chunk=32)
    r_chunk = hadamard_quantize_affine(w3, bits=4, group_size=64, block_size=32, seed=5, imatrix=im3, expert_chunk=3)
    mx.eval(*r_full, *r_chunk)
    assert bool(mx.array_equal(r_full.weight, r_chunk.weight))
    assert bool(mx.array_equal(r_full.scales, r_chunk.scales))
    assert bool(mx.array_equal(r_full.biases, r_chunk.biases))
    _no_negative_zero_or_neg(r_chunk.scales)


# ---------------------------------------------------------------------------
# SplitPrecisionLMHead & SplitPrecisionEmbedding tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name,mx_dtype", [("bfloat16", mx.bfloat16), ("float16", mx.float16), ("float32", mx.float32)])
@pytest.mark.parametrize("rotated", [True, False])
def test_split_lm_head_bit_exact_forward_and_gather(
    dtype_name: str,
    mx_dtype: mx.Dtype,
    rotated: bool,
) -> None:
    vocab_size = 512
    hidden_size = 256
    hot_count = 32  # multiple of 8, cold_count = 480 multiple of 8
    rng = np.random.default_rng(1234 + int(rotated))
    w_np = (rng.standard_normal((vocab_size, hidden_size)) * 0.05).astype(np.float32)
    w = mx.array(w_np, dtype=mx_dtype)

    order = rng.permutation(vocab_size).astype(np.uint32)
    row_pos = np.empty_like(order)
    row_pos[order] = np.arange(vocab_size, dtype=np.uint32)

    spec = SplitPrecisionVocabSpec(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        hot_count=hot_count,
        hot_bits=8,
        cold_bits=4,
        hot_group_size=64,
        cold_group_size=64,
        hot_block_size=128 if rotated else 0,
        cold_block_size=32 if rotated else 0,
        scale_dtype=dtype_name,
        seed=4042,
    )
    head = SplitPrecisionLMHead.from_weight(
        w,
        spec,
        row_pos,
        order,
        als_iters=2,
        row_chunk=128,
    )
    mx.eval(head.parameters())
    _no_negative_zero_or_neg(head.hot_scales)
    _no_negative_zero_or_neg(head.cold_scales)
    assert not hasattr(head, "to_quantized")

    # Live parameter byte count matches exact formula.
    assert head.nbytes() == spec.byte_budget(include_inv_positions=True)["total_bytes"]

    # Build unpermuted quantized reference independently.
    for x_shape in [(hidden_size,), (4, hidden_size), (2, 3, hidden_size)]:
        x = mx.array((rng.standard_normal(x_shape) * 0.4).astype(np.float32), dtype=mx_dtype)
        y_metal = head.forward(x, use_metal_merge=True)
        y_take = head.forward(x, use_metal_merge=False)
        mx.eval(y_metal, y_take)
        assert y_metal.shape == (*x_shape[:-1], vocab_size)
        assert bool(mx.array_equal(y_metal, y_take)), "Metal merge != mx.take fallback"

        x_2d = x.reshape(-1, hidden_size)
        xh = fwht_block(x_2d, 128, head.hot_signs) if rotated else x_2d
        xc = fwht_block(x_2d, 32, head.cold_signs) if rotated else x_2d
        ref_h = mx.quantized_matmul(
            xh, head.hot_weight, head.hot_scales, head.hot_biases,
            transpose=True, group_size=64, bits=8, mode="affine",
        )
        ref_c = mx.quantized_matmul(
            xc, head.cold_weight, head.cold_scales, head.cold_biases,
            transpose=True, group_size=64, bits=4, mode="affine",
        )
        ref_full = mx.zeros((int(x_2d.shape[0]), vocab_size), dtype=mx_dtype)
        ref_full_np = np.asarray(ref_full.astype(mx.float32))
        ref_full_np[:, order[:hot_count]] = np.asarray(ref_h.astype(mx.float32))
        ref_full_np[:, order[hot_count:]] = np.asarray(ref_c.astype(mx.float32))
        ref_mx = mx.array(ref_full_np, dtype=mx_dtype).reshape(*x_shape[:-1], vocab_size)
        assert bool(mx.array_equal(y_metal, ref_mx)), "Split forward != unpermuted quantized ref"

        # Candidate-set forward_gather bit-exactness across mixed, all-hot, all-cold, dupes, odd C, empty.
        mixed_odd = mx.array(
            [int(order[0]), int(order[hot_count]), int(order[5]), int(order[vocab_size - 1]),
             int(order[5]), int(order[hot_count + 11]), int(order[17])],
            dtype=mx.uint32,
        )
        mixed_16 = mx.array(
            np.concatenate([order[:6], order[hot_count : hot_count + 10]]),
            dtype=mx.uint32,
        )
        all_hot = mx.array(order[:5], dtype=mx.uint32)
        all_cold = mx.array(order[hot_count : hot_count + 9], dtype=mx.uint32)
        empty = mx.array([], dtype=mx.uint32)

        for cand in (mixed_odd, mixed_16, all_hot, all_cold, empty):
            yg = head.forward_gather(x, cand)
            mx.eval(yg)
            expected = y_metal[..., cand] if cand.size > 0 else mx.zeros((*x_shape[:-1], 0), dtype=mx_dtype)
            assert yg.shape == expected.shape
            assert bool(mx.array_equal(yg, expected)), f"forward_gather mismatch for C={cand.size}"

    # Per-row batched 3D token_ids.
    x3 = mx.array((rng.standard_normal((2, 3, hidden_size)) * 0.4).astype(np.float32), dtype=mx_dtype)
    ids3 = mx.array(rng.integers(0, vocab_size, size=(2, 3, 7), dtype=np.uint32))
    y_full3 = head(x3)
    y_g3 = head.forward_gather(x3, ids3)
    ref_g3 = mx.take_along_axis(y_full3, ids3, axis=-1)
    mx.eval(y_g3, ref_g3)
    assert bool(mx.array_equal(y_g3, ref_g3))

    # Class A decode equivalence vs true IEEE-754 FP32 unrotated dot product
    # of dequantized canonical weights (avoids GPU TF32 matmul rounding).
    if mx_dtype == mx.float32:
        w_canon = np.asarray(head.dequantize_canonical(dtype=mx.float32), dtype=np.float32)
        dot_ref = np.asarray(x3, dtype=np.float32) @ w_canon.T
        y_np = np.asarray(y_full3, dtype=np.float32)
        rel_err = float(np.max(np.abs(y_np - dot_ref)) / max(float(np.max(np.abs(dot_ref))), 1e-8))
        assert rel_err < 1e-5, f"Split rotated logits vs unrotated FP32 dot rel_err={rel_err}"


@pytest.mark.parametrize("rotated", [True, False])
def test_split_embedding_exact_and_as_linear(rotated: bool) -> None:
    vocab_size = 384
    hidden_size = 256
    hot_count = 32
    rng = np.random.default_rng(55 + int(rotated))
    w = mx.array((rng.standard_normal((vocab_size, hidden_size)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    order = rng.permutation(vocab_size).astype(np.uint32)
    row_pos = np.empty_like(order)
    row_pos[order] = np.arange(vocab_size, dtype=np.uint32)

    spec = SplitPrecisionVocabSpec(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        hot_count=hot_count,
        hot_bits=8,
        cold_bits=4,
        hot_group_size=64,
        cold_group_size=64,
        hot_block_size=128 if rotated else 0,
        cold_block_size=32 if rotated else 0,
        scale_dtype="bfloat16",
        seed=4042,
    )
    emb = SplitPrecisionEmbedding.from_weight(w, spec, row_pos, order, als_iters=2)
    head = SplitPrecisionLMHead.from_weight(
        w, spec, row_pos, order, als_iters=2, seed_prefix="embed_tokens"
    )
    mx.eval(emb.parameters(), head.parameters())
    assert not hasattr(emb, "to_quantized")
    assert emb.nbytes() == spec.byte_budget(include_inv_positions=False)["total_bytes"]

    # Build reference table row by row.
    ref_h = mx.dequantize(emb.hot_weight, emb.hot_scales, emb.hot_biases, group_size=64, bits=8, mode="affine")
    ref_c = mx.dequantize(emb.cold_weight, emb.cold_scales, emb.cold_biases, group_size=64, bits=4, mode="affine")
    if rotated:
        ref_h = fwht_block(ref_h, 128, emb.hot_signs)
        ref_c = fwht_block(ref_c, 32, emb.cold_signs)
    ref_table = mx.take(mx.concatenate([ref_h, ref_c], axis=0), emb.row_positions, axis=0)

    ids = mx.array([[int(order[0]), int(order[hot_count]), int(order[31]), int(order[vocab_size - 1])]], dtype=mx.int32)
    got = emb(ids)
    want = ref_table[ids]
    mx.eval(got, want)
    assert bool(mx.array_equal(got, want))

    # as_linear matches SplitPrecisionLMHead bit-exactly when sharing same seed_prefix.
    x = mx.array((rng.standard_normal((2, hidden_size)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    assert bool(mx.array_equal(emb.as_linear(x), head(x)))


@pytest.mark.parametrize("hot_count", [0, 128])
def test_split_vocab_boundary_all_hot_or_all_cold(hot_count: int) -> None:
    vocab_size = 128
    hidden_size = 128
    mx.random.seed(9 + hot_count)
    w = (mx.random.normal((vocab_size, hidden_size)) * 0.05).astype(mx.bfloat16)
    ident = np.arange(vocab_size, dtype=np.uint32)
    spec = SplitPrecisionVocabSpec(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        hot_count=hot_count,
        hot_block_size=128,
        cold_block_size=32,
    )
    head = SplitPrecisionLMHead.from_weight(w, spec, ident, ident, als_iters=1)
    emb = SplitPrecisionEmbedding.from_weight(w, spec, ident, ident, als_iters=1)
    x = (mx.random.normal((2, hidden_size)) * 0.2).astype(mx.bfloat16)
    ids = mx.array([0, 7, 63, 127], dtype=mx.uint32)
    y = head(x)
    yg = head.forward_gather(x, ids)
    e = emb(ids)
    mx.eval(y, yg, e)
    assert bool(mx.array_equal(y[:, ids], yg))
    assert e.shape == (4, hidden_size)
    assert head.nbytes() == spec.byte_budget(include_inv_positions=True)["total_bytes"]
    assert emb.nbytes() == spec.byte_budget(include_inv_positions=False)["total_bytes"]


def test_production_vocab_memory_savings() -> None:
    spec = SplitPrecisionVocabSpec(
        vocab_size=DEFAULT_VOCAB_SIZE,
        hidden_size=DEFAULT_HIDDEN_SIZE,
        hot_count=DEFAULT_HOT_COUNT,
        hot_bits=8,
        cold_bits=4,
        hot_group_size=64,
        cold_group_size=64,
        hot_block_size=128,
        cold_block_size=32,
        scale_dtype="bfloat16",
        signs_dtype="int8",
    )
    assert spec.cold_count == 235_904
    assert math.isclose(spec.hot_fraction, 0.05, rel_tol=0.0, abs_tol=1e-9)

    lm = spec.byte_budget(include_inv_positions=True)
    em = spec.byte_budget(include_inv_positions=False)
    assert lm["uniform_8bit_bytes"] == 540_344_320
    assert lm["hot_bytes"] == 12_416 * 2_176
    assert lm["cold_bytes"] == 235_904 * 1_152
    assert lm["weight_payload_bytes"] == 298_778_624
    assert lm["row_positions_bytes"] == 993_280
    assert lm["inv_row_positions_bytes"] == 993_280
    assert lm["signs_bytes"] == 4_096
    assert lm["total_bytes"] == 300_769_280
    assert 44.0 < lm["saved_vs_uniform_8bit_pct"] < 45.0
    assert 44.5 < lm["payload_saved_vs_uniform_8bit_pct"] < 45.0
    assert em["total_bytes"] == lm["total_bytes"] - 993_280


def test_build_token_frequency_ranking_and_roundtrip(tmp_path: Path) -> None:
    # Synthetic Pi JSONL session + excluded eval file.
    pi_dir = tmp_path / "sessions"
    pi_dir.mkdir()
    pi_file = pi_dir / "session1.jsonl"
    records = [
        {"type": "session", "version": 3, "id": "abc"},
        {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "def foo bar foo foo"}]}},
        {"type": "message", "message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "foo bar baz"},
            {"type": "toolCall", "name": "read", "arguments": {"path": "foo"}},
        ]}},
        {"type": "compaction", "summary": "foo"},
    ]
    pi_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Sealed eval file must be excluded via exclude_substrings.
    sealed_dir = tmp_path / "kld_stage3b"
    sealed_dir.mkdir()
    (sealed_dir / "eval.txt").write_text("secret " * 500, encoding="utf-8")

    vocab_map = {"foo": 90, "bar": 80, "def": 70, "baz": 60, "read": 50, "secret": 99}

    class _DummyTokenizer:
        def encode(self, text: str) -> list[int]:
            out = []
            for tok in text.replace("{", " ").replace("}", " ").replace('"', " ").replace(":", " ").split():
                if tok in vocab_map:
                    out.append(vocab_map[tok])
            return out

    ranking = build_token_frequency_ranking(
        _DummyTokenizer(),
        vocab_size=100,
        hot_count=8,
        trace_paths=[pi_dir, sealed_dir],
        pin_token_ids=[95],
    )
    validate_permutation(ranking.row_positions, ranking.inv_row_positions, 100)
    assert ranking.hot_token_ids[0] == 95  # pinned first
    assert ranking.hot_token_ids[1] == 90  # "foo" most frequent
    assert 99 not in ranking.hot_token_ids  # sealed file excluded!
    # Unseen tokens fill remaining hot slots in canonical ascending ID order (0, 1, ...).
    assert int(ranking.hot_token_ids[-1]) == 1
    assert ranking.hot_token_coverage == 1.0

    saved = ranking.save_npz(tmp_path / "ranking.npz")
    loaded = TokenFrequencyRanking.load_npz(saved)
    np.testing.assert_array_equal(loaded.row_positions, ranking.row_positions)
    np.testing.assert_array_equal(loaded.inv_row_positions, ranking.inv_row_positions)

    # Canonical fallback when source is None.
    canon = build_token_frequency_ranking(None, vocab_size=64, hot_count=8)
    np.testing.assert_array_equal(canon.row_positions, np.arange(64, dtype=np.uint32))


# ---------------------------------------------------------------------------
# Forge v5 policy, runtime JSON, and synthetic header dry-run tests
# ---------------------------------------------------------------------------


def test_forge_v5_policy_and_runtime_json() -> None:
    cfg_h32 = V5SplitH32Config()
    cfg_compat = V5SplitH32Config(runtime_compat=True)

    assert module_policy("language_model.lm_head", cfg_h32)["kind"] == "split_vocab"
    assert module_policy("language_model.model.embed_tokens", cfg_h32)["kind"] == "split_vocab"
    for bf16_path in (
        "language_model.model.layers.0.linear_attn.in_proj_a",
        "language_model.model.layers.0.linear_attn.in_proj_b",
        "language_model.model.layers.0.attn_hyper_connection.block_inject_weight",
    ):
        assert module_policy(bf16_path, cfg_h32)["kind"] == "bf16"
    for gate_path in (
        "language_model.model.layers.0.mlp.gate",
        "language_model.model.layers.0.mlp.shared_expert_gate",
    ):
        gp = module_policy(gate_path, cfg_h32)
        assert gp["kind"] == "affine" and gp["bits"] == 8 and gp["group_size"] == 64

    gdn = module_policy("language_model.model.layers.0.linear_attn.in_proj_qkv", cfg_h32)
    assert gdn["bits"] == 8 and gdn["block_size"] == 32
    assert module_policy("language_model.model.layers.0.linear_attn.in_proj_qkv", cfg_compat)["block_size"] == 0

    exp = module_policy("language_model.model.layers.0.mlp.switch_mlp.down_proj", cfg_h32)
    assert exp["bits"] == 4 and exp["block_size"] == 32 and exp["use_als"] is True
    exp_c = module_policy("language_model.model.layers.0.mlp.switch_mlp.down_proj", cfg_compat)
    assert exp_c["bits"] == 4 and exp_c["block_size"] == 0 and exp_c["use_als"] is True

    spec = cfg_h32.vocab_spec(DEFAULT_VOCAB_SIZE, DEFAULT_HIDDEN_SIZE)
    rt = build_mtplx_runtime_json(
        source=Path("/fake/abc123"),
        cfg=cfg_h32,
        vocab_spec=spec,
        ranking=None,
        rotated_module_count=372,
    )
    assert rt["recommended_profile"] == "turbo"
    assert rt["mtp_depth_max"] == 3
    assert rt["sampler"] == QWEN4_NATIVE_SAMPLER
    assert rt["split_vocab"]["enabled"] is True
    assert rt["split_vocab"]["hot_count"] == 12_416
    assert rt["split_vocab"]["cold_count"] == 235_904
    assert rt["hadamard"]["enabled"] is True
    assert rt["hadamard"]["dense_block_size"] == 32
    assert rt["hadamard"]["vocab_hot_block_size"] == 128
    assert rt["forge_provenance"]["vision_policy"] == "law1_untouched_bf16_333_tensors"
    assert rt["kl_vs_bf16"]["status"] == "pending_eval"


def _write_fake_safetensors(path: Path, entries: dict[str, tuple[str, list[int]]]) -> None:
    item_sz = {"BF16": 2, "I64": 8}
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    off = 0
    for k, (dt, shape) in entries.items():
        nb = math.prod(shape) * item_sz[dt]
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw_hdr)))
        handle.write(raw_hdr)
        handle.truncate(8 + len(raw_hdr) + off)


def test_plan_v5_dry_run_law1_fail_closed(tmp_path: Path) -> None:
    cfg_json = {
        "model_type": "qwen4_moe",
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 128,
            "moe_intermediate_size": 64,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    entries: dict[str, tuple[str, list[int]]] = {
        "model.language_model.embed_tokens.weight": ("BF16", [256, 128]),
        "lm_head.weight": ("BF16", [256, 128]),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [128, 128]),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": ("BF16", [16, 128]),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": ("BF16", [4, 128, 128]),
        "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", [4, 128, 64]),
    }
    # Fewer than 333 vision tensors must fail closed!
    for i in range(10):
        entries[f"model.visual.t{i}"] = ("BF16", [4])
    _write_fake_safetensors(tmp_path / "model-00001-of-00001.safetensors", entries)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in entries}}),
        encoding="utf-8",
    )
    cfg = V5SplitH32Config(hot_count=16)
    with pytest.raises(ForgeSplitH32Error, match="Law 1"):
        plan_v5_split_h32(tmp_path, cfg)

    # Top up to exact 333 BF16 vision tensors -> succeeds!
    for i in range(10, EXPECTED_VISION_TENSORS):
        entries[f"model.visual.t{i}"] = ("BF16", [4])
    _write_fake_safetensors(tmp_path / "model-00001-of-00001.safetensors", entries)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in entries}}),
        encoding="utf-8",
    )
    plan = plan_v5_split_h32(tmp_path, cfg)
    assert plan["vision_source_check"]["ok"] is True
    assert plan["vision_source_check"]["count"] == 333
    assert plan["bytes"]["trunk_bytes"] > 0
    assert plan["rotated_module_count"] == 6  # embed, lm_head, in_proj_qkv, gate, up, down


# ---------------------------------------------------------------------------
# Runtime Hadamard wrapper & checkpoint installer tests
# ---------------------------------------------------------------------------


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 1.0


def test_hadamard_rotated_quantized_linear_outlier_accuracy() -> None:
    rng = np.random.default_rng(20261206)
    base = rng.normal(0.0, 0.025, size=(128, 256)).astype(np.float32)
    # One bipolar outlier column per 32-element Hadamard block (two per g=64 group).
    hot_cols = np.arange(0, 256, 32)
    base[:, hot_cols] += rng.choice([-1.0, 1.0], size=(128, hot_cols.size)).astype(np.float32) * 4.0

    w_bf16 = mx.array(base, dtype=mx.bfloat16)
    x_bf16 = mx.array(rng.normal(0.0, 0.3, size=(2, 6, 256)).astype(np.float32), dtype=mx.bfloat16)
    w_ref_np = np.asarray(w_bf16.astype(mx.float32), dtype=np.float32)
    x_ref_np = np.asarray(x_bf16.astype(mx.float32), dtype=np.float32)
    y_ref_np = x_ref_np @ w_ref_np.T

    # Unrotated 4-bit g=64 affine baseline.
    lin_naive = nn.Linear(256, 128, bias=False)
    lin_naive.weight = w_bf16
    q_naive = lin_naive.to_quantized(group_size=64, bits=4, mode="affine")
    y_naive = q_naive(x_bf16)

    # H32-rotated 4-bit g=64 + ALS/WLS wrapped in HadamardRotatedQuantizedLinear.
    res = hadamard_quantize_affine(
        w_bf16,
        bits=4,
        group_size=64,
        block_size=32,
        seed="runtime-linear-outlier",
        als_iters=3,
        scale_dtype=mx.bfloat16,
        sign_mode="sandwich",
    )
    q_rot = nn.Linear(256, 128, bias=False).to_quantized(group_size=64, bits=4, mode="affine")
    q_rot.weight, q_rot.scales, q_rot.biases = res.weight, res.scales, res.biases
    wrapped = HadamardRotatedQuantizedLinear(
        q_rot,
        block_size=32,
        signs=res.signs,
        sign_mode="sandwich",
        use_metal=True,
    )
    assert not isinstance(wrapped, nn.QuantizedLinear)
    assert not hasattr(wrapped, "to_quantized")
    assert wrapped.input_dims == 256
    assert wrapped.output_dims == 128
    assert wrapped.group_size == 64
    assert wrapped.bits == 4
    assert wrapped.mode == "affine"
    assert wrapped.block_size == 32
    assert wrapped.sign_mode == "sandwich"
    assert tuple(wrapped.hadamard_in_signs.shape) == (256,)

    y_h32 = wrapped(x_bf16)
    mx.eval(y_naive, y_h32)
    assert y_h32.shape == (2, 6, 128)
    assert y_h32.dtype == mx.bfloat16

    y_naive_np = np.asarray(y_naive.astype(mx.float32), dtype=np.float32)
    y_h32_np = np.asarray(y_h32.astype(mx.float32), dtype=np.float32)
    naive_mse = float(np.mean((y_naive_np - y_ref_np) ** 2))
    h32_mse = float(np.mean((y_h32_np - y_ref_np) ** 2))
    cos = _cosine_np(y_h32_np, y_ref_np)

    assert cos > 0.999, f"Expected H32 linear dot cos > 0.999, got {cos:.6f}"
    assert h32_mse < naive_mse / 4.0, (
        f"Expected H32 linear MSE > 4x lower than unrotated 4-bit: {h32_mse:.6f} vs {naive_mse:.6f}"
    )


@pytest.mark.parametrize("sign_mode", ["sandwich", "pre", "post"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_hadamard_rotated_quantized_linear_exact_sign_modes(
    sign_mode: str,
    with_bias: bool,
) -> None:
    rng = np.random.default_rng(310 + len(sign_mode) + int(with_bias))
    w = mx.array((rng.standard_normal((64, 128)) * 0.05).astype(np.float32), dtype=mx.float32)
    x = mx.array((rng.standard_normal((2, 3, 128)) * 0.4).astype(np.float32), dtype=mx.float32)
    res = hadamard_quantize_affine(
        w,
        bits=4,
        group_size=64,
        block_size=32,
        seed=f"lin:{sign_mode}",
        als_iters=2,
        scale_dtype=mx.float32,
        sign_mode=sign_mode,
    )
    q_lin = nn.Linear(128, 64, bias=with_bias).to_quantized(group_size=64, bits=4, mode="affine")
    q_lin.weight, q_lin.scales, q_lin.biases = res.weight, res.scales, res.biases
    bias_np = np.zeros((64,), dtype=np.float32)
    if with_bias:
        bias_np = (rng.standard_normal((64,)) * 0.1).astype(np.float32)
        q_lin.bias = mx.array(bias_np, dtype=mx.float32)

    wrapped = HadamardRotatedQuantizedLinear(
        q_lin,
        block_size=32,
        signs=res.signs,
        sign_mode=sign_mode,
        use_metal=True,
    )
    got = wrapped(x)
    x_rot = fwht_block(x, 32, res.signs, sign_mode=sign_mode, use_metal=True)
    ref_manual = q_lin(x_rot)
    w_unrot = hadamard_dequantize_affine(
        res.weight,
        res.scales,
        res.biases,
        res.signs,
        bits=4,
        group_size=64,
        block_size=32,
        sign_mode=sign_mode,
        dtype=mx.float32,
    )
    mx.eval(got, ref_manual, w_unrot)

    assert bool(mx.array_equal(got, ref_manual))
    dot_ref = np.asarray(x, dtype=np.float32) @ np.asarray(w_unrot, dtype=np.float32).T + bias_np
    np.testing.assert_allclose(np.asarray(got, dtype=np.float32), dot_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("sign_mode", ["sandwich", "pre", "post"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_hadamard_rotated_switch_quantized_linear_all_sign_modes(
    sign_mode: str,
    with_bias: bool,
) -> None:
    rng = np.random.default_rng(910 + len(sign_mode) + int(with_bias))
    num_experts, out_dims, in_dims = 4, 64, 128
    w = mx.array(
        (rng.standard_normal((num_experts, out_dims, in_dims)) * 0.05).astype(np.float32),
        dtype=mx.float32,
    )
    res = hadamard_quantize_affine(
        w,
        bits=4,
        group_size=64,
        block_size=32,
        seed=f"switch:{sign_mode}",
        als_iters=2,
        scale_dtype=mx.float32,
        sign_mode=sign_mode,
    )
    q_sw = SwitchLinear(
        input_dims=in_dims,
        output_dims=out_dims,
        num_experts=num_experts,
        bias=with_bias,
    ).to_quantized(group_size=64, bits=4, mode="affine")
    q_sw.weight, q_sw.scales, q_sw.biases = res.weight, res.scales, res.biases
    bias_np = np.zeros((num_experts, out_dims), dtype=np.float32)
    if with_bias:
        bias_np = (rng.standard_normal((num_experts, out_dims)) * 0.1).astype(np.float32)
        q_sw.bias = mx.array(bias_np, dtype=mx.float32)

    wrapped = HadamardRotatedSwitchQuantizedLinear(
        q_sw,
        block_size=32,
        signs=res.signs,
        sign_mode=sign_mode,
        use_metal=True,
    )
    assert not isinstance(wrapped, QuantizedSwitchLinear)
    assert not hasattr(wrapped, "to_quantized")
    assert wrapped.input_dims == in_dims
    assert wrapped.output_dims == out_dims
    assert wrapped.num_experts == num_experts
    assert wrapped.bits == 4
    assert wrapped.group_size == 64
    assert wrapped.mode == "affine"
    assert wrapped.block_size == 32
    assert wrapped.sign_mode == sign_mode

    w_unrot = hadamard_dequantize_affine(
        res.weight,
        res.scales,
        res.biases,
        res.signs,
        bits=4,
        group_size=64,
        block_size=32,
        sign_mode=sign_mode,
        dtype=mx.float32,
    )
    mx.eval(w_unrot)
    w_unrot_np = np.asarray(w_unrot, dtype=np.float32)

    # 1. Unsorted 5D SwitchGLU decode/verify input shape.
    x_unsorted_np = (rng.standard_normal((2, 3, 1, 1, in_dims)) * 0.4).astype(np.float32)
    idx_unsorted_np = rng.integers(0, num_experts, size=(2, 3, 2), dtype=np.uint32)
    x_unsorted = mx.array(x_unsorted_np, dtype=mx.float32)
    idx_unsorted = mx.array(idx_unsorted_np, dtype=mx.uint32)

    got_u = wrapped(x_unsorted, idx_unsorted, sorted_indices=False)
    ref_u_manual = q_sw(
        fwht_block(x_unsorted, 32, res.signs, sign_mode=sign_mode, use_metal=True),
        idx_unsorted,
        sorted_indices=False,
    )
    mx.eval(got_u, ref_u_manual)
    assert bool(mx.array_equal(got_u, ref_u_manual))

    ref_u_np = np.empty((2, 3, 2, 1, out_dims), dtype=np.float32)
    for b in range(2):
        for s in range(3):
            for k in range(2):
                e = int(idx_unsorted_np[b, s, k])
                ref_u_np[b, s, k, 0, :] = x_unsorted_np[b, s, 0, 0, :] @ w_unrot_np[e].T + bias_np[e]
    np.testing.assert_allclose(np.asarray(got_u, dtype=np.float32), ref_u_np, atol=1e-4, rtol=1e-4)

    # 2. Sorted 3D SwitchGLU prefill input shape (sorted_indices=True).
    x_sorted_np = (rng.standard_normal((72, 1, in_dims)) * 0.4).astype(np.float32)
    idx_sorted_np = np.sort(rng.integers(0, num_experts, size=(72,), dtype=np.uint32))
    x_sorted = mx.array(x_sorted_np, dtype=mx.float32)
    idx_sorted = mx.array(idx_sorted_np, dtype=mx.uint32)

    got_s = wrapped(x_sorted, idx_sorted, sorted_indices=True)
    ref_s_manual = q_sw(
        fwht_block(x_sorted, 32, res.signs, sign_mode=sign_mode, use_metal=True),
        idx_sorted,
        sorted_indices=True,
    )
    mx.eval(got_s, ref_s_manual)
    assert bool(mx.array_equal(got_s, ref_s_manual))

    ref_s_np = np.empty((72, 1, out_dims), dtype=np.float32)
    for r in range(72):
        e = int(idx_sorted_np[r])
        ref_s_np[r, 0, :] = x_sorted_np[r, 0, :] @ w_unrot_np[e].T + bias_np[e]
    # mx.array_equal(got_s, ref_s_manual) above proves 0-ULP parity with QuantizedSwitchLinear;
    # sorted gather_qmm on Apple Silicon accumulates within ~8e-4 of NumPy float32 matmul.
    np.testing.assert_allclose(np.asarray(got_s, dtype=np.float32), ref_s_np, atol=1.5e-3, rtol=1.5e-3)


def test_hadamard_switch_glu_end_to_end_unsorted_and_sorted_bf16() -> None:
    rng = np.random.default_rng(4242)
    glu = SwitchGLU(input_dims=128, hidden_dims=64, num_experts=4, bias=False)
    nn.quantize(glu, group_size=64, bits=4, mode="affine")

    unrot: dict[str, np.ndarray] = {}
    for name, shape in (
        ("gate_proj", (4, 64, 128)),
        ("up_proj", (4, 64, 128)),
        ("down_proj", (4, 128, 64)),
    ):
        w = mx.array((rng.standard_normal(shape) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        res = hadamard_quantize_affine(
            w,
            bits=4,
            group_size=64,
            block_size=32,
            seed=f"glu:{name}",
            als_iters=2,
            scale_dtype=mx.bfloat16,
            sign_mode="sandwich",
        )
        proj = getattr(glu, name)
        proj.weight, proj.scales, proj.biases = res.weight, res.scales, res.biases
        setattr(
            glu,
            name,
            HadamardRotatedSwitchQuantizedLinear(
                proj, block_size=32, signs=res.signs, sign_mode="sandwich"
            ),
        )
        w_u = hadamard_dequantize_affine(
            res.weight,
            res.scales,
            res.biases,
            res.signs,
            bits=4,
            group_size=64,
            block_size=32,
            sign_mode="sandwich",
            dtype=mx.float32,
        )
        mx.eval(w_u)
        unrot[name] = np.asarray(w_u, dtype=np.float32)

    for bsz, seq in ((1, 4), (2, 20)):  # indices.size = 8 (unsorted) and 80 (sorted)
        x_mx = mx.array((rng.standard_normal((bsz, seq, 128)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
        idx_np = rng.integers(0, 4, size=(bsz, seq, 2), dtype=np.uint32)
        y_mx = glu(x_mx, mx.array(idx_np, dtype=mx.uint32))
        mx.eval(y_mx)
        assert y_mx.shape == (bsz, seq, 2, 128)
        assert y_mx.dtype == mx.bfloat16

        x_f = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)
        ref = np.empty((bsz, seq, 2, 128), dtype=np.float32)
        for b in range(bsz):
            for s in range(seq):
                for k in range(2):
                    e = int(idx_np[b, s, k])
                    g = x_f[b, s] @ unrot["gate_proj"][e].T
                    u = x_f[b, s] @ unrot["up_proj"][e].T
                    h = (g / (1.0 + np.exp(-g))) * u
                    ref[b, s, k] = h @ unrot["down_proj"][e].T
        cos = _cosine_np(np.asarray(y_mx.astype(mx.float32), dtype=np.float32), ref)
        assert cos > 0.999, f"SwitchGLU rotated parity failed for ({bsz}, {seq}): cos={cos:.6f}"


def test_install_hadamard_wrappers_schema_prefix_and_strict_load() -> None:
    vocab_spec = SplitPrecisionVocabSpec(
        vocab_size=128,
        hidden_size=128,
        hot_count=16,
        hot_bits=8,
        cold_bits=4,
        hot_group_size=64,
        cold_group_size=64,
        hot_block_size=128,
        cold_block_size=32,
        scale_dtype="bfloat16",
        signs_dtype="int8",
        seed=4042,
    )

    class _LinearAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkv = nn.Linear(128, 128, bias=False)
            self.in_proj_a = nn.Linear(128, 32, bias=False)

    class _SharedExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(128, 64, bias=False)

    class _MoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared_expert = _SharedExpert()
            self.switch_mlp = SwitchGLU(input_dims=128, hidden_dims=64, num_experts=4, bias=False)

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_attn = _LinearAttn()
            self.mlp = _MoeBlock()

    class _InnerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = SplitPrecisionEmbedding(vocab_spec)
            self.layers = [_Layer()]

    class _TextModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _InnerModel()
            self.lm_head = SplitPrecisionLMHead(vocab_spec)

    class _HouseModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _TextModel()

    # Exact forge_split_h32.py quantization + hadamard emission layout.
    rng = np.random.default_rng(7070)
    src = _HouseModel()
    per_module_bits = {
        "language_model.model.layers.0.linear_attn.in_proj_qkv": 8,
        "language_model.model.layers.0.mlp.shared_expert.gate_proj": 4,
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj": 4,
        "language_model.model.layers.0.mlp.switch_mlp.up_proj": 4,
        "language_model.model.layers.0.mlp.switch_mlp.down_proj": 4,
    }
    extra_signs: dict[str, mx.array] = {}
    hadamard_modules: dict[str, dict[str, object]] = {
        "language_model.model.embed_tokens": {"axis": "in", "block_size": 32},
        "language_model.lm_head": {"axis": "in", "block_size": 32},
    }
    for path, bits in per_module_bits.items():
        parts = path.split(".")
        parent: object = src
        for seg in parts[:-1]:
            parent = parent[int(seg)] if seg.isdigit() else getattr(parent, seg)  # type: ignore[index]
        leaf = parts[-1]
        orig = getattr(parent, leaf)
        w = mx.array((rng.standard_normal(orig.weight.shape) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        mode = "pre" if path.endswith("shared_expert.gate_proj") else "sandwich"
        res = hadamard_quantize_affine(
            w,
            bits=bits,
            group_size=64,
            block_size=32,
            seed=f"4042:{path}",
            als_iters=1,
            scale_dtype=mx.bfloat16,
            sign_mode=mode,
            signs_dtype=mx.int8,
            compute_stats=False,
        )
        q_mod = orig.to_quantized(group_size=64, bits=bits, mode="affine")
        q_mod.weight, q_mod.scales, q_mod.biases = res.weight, res.scales, res.biases
        setattr(parent, leaf, q_mod)
        extra_signs[f"{path}.{HADAMARD_SIGNS_SUFFIX}"] = res.signs
        entry: dict[str, object] = {"axis": "in", "block_size": 32}
        if mode != "sandwich":
            entry["sign_mode"] = mode
        hadamard_modules[path] = entry

    saved_weights: dict[str, mx.array] = dict(tree_flatten(src.parameters()))
    saved_weights.update(extra_signs)
    mx.eval(list(saved_weights.values()))

    # Exact config.json["hadamard"] schema from forge_split_h32.py.
    hadamard_cfg = {
        "enabled": True,
        "version": 1,
        "sign_mode": "sandwich",
        "signs_dtype": "int8",
        "signs_suffix": "hadamard_in_signs",
        "dense_block_size": 32,
        "expert_block_size": 32,
        "vocab_hot_block_size": 128,
        "vocab_cold_block_size": 32,
        "seed": 4042,
        "runtime_compat": False,
        "modules": hadamard_modules,
    }
    full_config = {
        "model_type": "qwen4_moe",
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "language_model.model.layers.0.linear_attn.in_proj_qkv": {"group_size": 64, "bits": 8},
        },
        "hadamard": hadamard_cfg,
    }

    assert has_active_hadamard_modules(full_config) is True
    assert has_active_hadamard_modules(None) is False
    assert has_active_hadamard_modules({"hadamard": {"enabled": False, "modules": hadamard_modules}}) is False
    assert has_active_hadamard_modules({"hadamard": {"enabled": True, "modules": {}}}) is False

    def _quantize_for_weights(m: nn.Module, w_map: dict[str, mx.array]) -> None:
        def _pred(p: str, mod: nn.Module) -> bool | dict[str, int]:
            if not hasattr(mod, "to_quantized"):
                return False
            if f"{p}.scales" not in w_map:
                return False
            if p.endswith("in_proj_qkv"):
                return {"group_size": 64, "bits": 8}
            return True

        nn.quantize(m, group_size=64, bits=4, mode="affine", class_predicate=_pred)

    # 1. Full Model (with language_model. prefix): exact key match + load_weights(strict=True).
    dst = _HouseModel()
    _quantize_for_weights(dst, saved_weights)
    summary = install_hadamard_wrappers(dst, hadamard_cfg, strict=True)
    assert summary == {"installed": 5, "linear": 2, "switch": 3, "skipped_split_vocab": 2}

    dst_keys = set(tree_flatten(dst.parameters(), destination={}).keys())
    src_keys = set(saved_weights.keys())
    assert dst_keys - src_keys == set(), f"Missing weights: {sorted(dst_keys - src_keys)}"
    assert src_keys - dst_keys == set(), f"Extra weights: {sorted(src_keys - dst_keys)}"
    for path in per_module_bits:
        for suffix in ("weight", "scales", "biases", "hadamard_in_signs"):
            assert f"{path}.{suffix}" in dst_keys
        assert f"{path}.inner.weight" not in dst_keys

    dst.load_weights(list(saved_weights.items()), strict=True)
    layer0 = dst.language_model.model.layers[0]
    assert isinstance(layer0.linear_attn.in_proj_qkv, HadamardRotatedQuantizedLinear)
    assert isinstance(layer0.linear_attn.in_proj_a, nn.Linear)
    assert isinstance(layer0.mlp.shared_expert.gate_proj, HadamardRotatedQuantizedLinear)
    assert layer0.mlp.shared_expert.gate_proj.sign_mode == "pre"
    assert isinstance(layer0.mlp.switch_mlp.gate_proj, HadamardRotatedSwitchQuantizedLinear)
    assert isinstance(dst.language_model.model.embed_tokens, SplitPrecisionEmbedding)
    assert isinstance(dst.language_model.lm_head, SplitPrecisionLMHead)

    qkv_key = "language_model.model.layers.0.linear_attn.in_proj_qkv.hadamard_in_signs"
    assert bool(mx.array_equal(layer0.linear_attn.in_proj_qkv.hadamard_in_signs, saved_weights[qkv_key]))

    # Forward matches manually rotated source quantized projection bit-exactly.
    x = mx.array((rng.standard_normal((2, 128)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    src_qkv = src.language_model.model.layers[0].linear_attn.in_proj_qkv
    y_got = layer0.linear_attn.in_proj_qkv(x)
    y_ref = src_qkv(fwht_block(x, 32, saved_weights[qkv_key], sign_mode="sandwich"))
    mx.eval(y_got, y_ref)
    assert bool(mx.array_equal(y_got, y_ref))

    # Idempotent re-install with matching config; fail closed on conflicting block_size.
    assert install_hadamard_wrappers(dst, hadamard_cfg, strict=True) == {
        "installed": 0,
        "linear": 0,
        "switch": 0,
        "skipped_split_vocab": 2,
    }
    bad_block_cfg = {
        **hadamard_cfg,
        "modules": {"language_model.model.layers.0.linear_attn.in_proj_qkv": {"axis": "in", "block_size": 64}},
    }
    with pytest.raises(ValueError, match="already wrapped"):
        install_hadamard_wrappers(dst, bad_block_cfg, strict=True)

    # 2. Bare TextModel (strips language_model. prefix) via load_hadamard_pack_compat.
    stripped_weights = {
        k[len("language_model.") :]: v for k, v in saved_weights.items()
    }
    dst_text = _HouseModel().language_model
    _quantize_for_weights(dst_text, stripped_weights)
    sum_text = load_hadamard_pack_compat(dst_text, stripped_weights, full_config, strict=True)
    assert sum_text == {"installed": 5, "linear": 2, "switch": 3, "skipped_split_vocab": 2}

    # 3. Unprefixed metadata on full Model (adds language_model. prefix).
    unprefixed_cfg = {
        **hadamard_cfg,
        "modules": {k[len("language_model.") :]: v for k, v in hadamard_modules.items()},
    }
    dst_house2 = _HouseModel()
    _quantize_for_weights(dst_house2, saved_weights)
    sum_h2 = load_hadamard_pack_compat(dst_house2, saved_weights, unprefixed_cfg, strict=True)
    assert sum_h2 == {"installed": 5, "linear": 2, "switch": 3, "skipped_split_vocab": 2}

    # 4. Preserves pre-attached hadamard_in_signs tensor when signs=None.
    q_pre = nn.Linear(128, 64, bias=False).to_quantized(group_size=64, bits=4, mode="affine")
    custom_signs = make_incoherence_signs(128, seed="pre-attached", dtype=mx.int8)
    q_pre.hadamard_in_signs = custom_signs
    wrapped_pre = HadamardRotatedQuantizedLinear(q_pre, block_size=32)
    assert bool(mx.array_equal(wrapped_pre.hadamard_in_signs, custom_signs))

    # 5. Disabled / empty no-ops and fail-closed guards.
    fresh = _HouseModel()
    assert install_hadamard_wrappers(fresh, None) == {
        "installed": 0, "linear": 0, "switch": 0, "skipped_split_vocab": 0,
    }
    assert install_hadamard_wrappers(fresh, {**hadamard_cfg, "enabled": False}) == {
        "installed": 0, "linear": 0, "switch": 0, "skipped_split_vocab": 0,
    }
    # Unquantized nn.Linear fails closed under strict=True, skipped under strict=False.
    with pytest.raises(TypeError, match="unsupported type"):
        install_hadamard_wrappers(fresh, hadamard_cfg, strict=True)
    assert install_hadamard_wrappers(fresh, hadamard_cfg, strict=False) == {
        "installed": 0, "linear": 0, "switch": 0, "skipped_split_vocab": 2,
    }
    with pytest.raises(KeyError, match="not found"):
        install_hadamard_wrappers(
            fresh,
            {"enabled": True, "modules": {"language_model.model.layers.99.nope": {"axis": "in", "block_size": 32}}},
            strict=True,
        )
    assert install_hadamard_wrappers(
        fresh,
        {"enabled": True, "modules": {"language_model.model.layers.99.nope": {"axis": "in", "block_size": 32}}},
        strict=False,
    ) == {"installed": 0, "linear": 0, "switch": 0, "skipped_split_vocab": 0}
    with pytest.raises(ValueError, match="axis"):
        install_hadamard_wrappers(
            dst,
            {"enabled": True, "modules": {"language_model.model.layers.0.linear_attn.in_proj_qkv": {"axis": "out", "block_size": 32}}},
        )
    with pytest.raises(ValueError, match="signs_suffix"):
        install_hadamard_wrappers(dst, {**hadamard_cfg, "signs_suffix": "wrong_suffix"})
