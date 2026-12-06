"""Unit tests for clean-room block FWHT, non-negative ALS/WLS, split vocab, and forge v5."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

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
    M1_THREADGROUP_LIMIT,
    affine_wls_quantize,
    fwht_block,
    fwht_block_mlx,
    fwht_threadgroup_size,
    hadamard_dequantize_affine,
    hadamard_quantize_affine,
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
        "language_model.model.layers.0.mlp.gate",
        "language_model.model.layers.0.mlp.shared_expert_gate",
        "language_model.model.layers.0.attn_hyper_connection.block_inject_weight",
    ):
        assert module_policy(bf16_path, cfg_h32)["kind"] == "bf16"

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
