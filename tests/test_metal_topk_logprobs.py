# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the 2-stage fused Metal top-k + logprobs kernel."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels.metal_topk_logprobs import (
    MAX_ROWS,
    MAX_TOP_K,
    MAX_VOCAB_SIZE,
    MIN_VOCAB_SIZE,
    fused_topk_logprobs,
    fused_topk_logprobs_with_logits,
    fused_topk_topp_probs,
    probe_supported,
    supported,
)
from mtplx.sampling import apply_top_p_top_k, min_p_filter, softmax

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="Metal GPU required for fused Metal top-k kernel tests",
)


def _reference_topk_logprobs_mlx(
    logits: mx.array,
    k: int,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference exact top-k (value desc, id asc) + exact log_softmax on float32 scaled logits."""
    vocab = int(logits.shape[-1])
    rows = int(logits.size) // vocab
    scaled = logits.reshape(rows, vocab).astype(mx.float32) * np.float32(1.0 / float(temperature))
    mx.eval(scaled)

    scaled_np = np.asarray(scaled, dtype=np.float32)
    ids_out = np.empty((rows, k), dtype=np.int32)
    lp_out = np.empty((rows, k), dtype=np.float32)
    vals_out = np.empty((rows, k), dtype=np.float32)
    arange_v = np.arange(vocab, dtype=np.int32)

    for r in range(rows):
        row = scaled_np[r]
        row64 = row.astype(np.float64)
        # Exact total order: value descending, lowest token id on exact ties.
        order = np.lexsort((arange_v, -row64))[:k]
        ids_out[r] = order
        vals_out[r] = row[order]

        max_v = float(np.max(row64))
        if math.isnan(max_v) or math.isinf(max_v):
            with np.errstate(invalid="ignore"):
                lp_out[r] = (row64[order] - max_v).astype(np.float32)
        else:
            log_sum = math.log(float(np.sum(np.exp(row64 - max_v))))
            lp_out[r] = ((row64[order] - max_v) - log_sum).astype(np.float32)

    return ids_out, lp_out, vals_out


def _reference_sampling_probs(
    logits: mx.array,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference probabilities from mtplx.sampling over the top-k support."""
    vocab = int(logits.shape[-1])
    rows = int(logits.size) // vocab
    raw_f32 = np.asarray(logits.reshape(rows, vocab).astype(mx.float32), dtype=np.float32)
    ids_out = np.empty((rows, top_k), dtype=np.int32)
    probs_out = np.empty((rows, top_k), dtype=np.float64)
    arange_v = np.arange(vocab, dtype=np.int32)

    for r in range(rows):
        row = raw_f32[r].astype(np.float64)
        scaled = row if temperature <= 0.0 else row * float(np.float32(1.0 / temperature))
        order = np.lexsort((arange_v, -scaled))[:top_k]
        dense = softmax(row, temperature=temperature)
        dense = apply_top_p_top_k(dense, top_p=top_p, top_k=top_k)
        if min_p > 0.0:
            dense = min_p_filter(dense, min_p)
        ids_out[r] = order
        probs_out[r] = dense[order]

    return ids_out, probs_out


def test_probe_supported() -> None:
    assert probe_supported(force=True) is True
    assert probe_supported() is True


def test_supported_predicate_and_validation() -> None:
    # Supported geometries: 1D, 2D, 3D; rows 1..16; vocab 256..262144; k 1..64.
    assert supported(mx.zeros((256,), dtype=mx.float32), 1)
    assert supported(mx.zeros((16, 1000), dtype=mx.bfloat16), 64)
    assert supported(mx.zeros((1, 4, 248_320), dtype=mx.bfloat16), 20)
    assert supported(mx.zeros((1, 1, 262_144), dtype=mx.float16), 40)

    # Unsupported geometries
    assert not supported(mx.zeros((255,), dtype=mx.float32), 20)
    assert not supported(mx.zeros((1, 262_145), dtype=mx.float32), 20)
    assert not supported(mx.zeros((17, 512), dtype=mx.float32), 20)
    assert not supported(mx.zeros((0, 512), dtype=mx.float32), 20)
    assert not supported(mx.zeros((1, 1, 1, 512), dtype=mx.float32), 20)
    assert not supported(mx.zeros((4, 512), dtype=mx.float32), 0)
    assert not supported(mx.zeros((4, 512), dtype=mx.float32), 65)
    assert not supported(mx.zeros((4, 512), dtype=mx.float32), True)
    assert not supported(mx.zeros((4, 512), dtype=mx.int32), 20)

    with mx.stream(mx.cpu):
        old = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            assert not supported(mx.zeros((2, 512), dtype=mx.float32), 20)
        finally:
            mx.set_default_device(old)

    # Invalid runtime parameters raise ValueError
    x = mx.zeros((2, 512), dtype=mx.float32)
    with pytest.raises(ValueError):
        fused_topk_logprobs(x, 20, temperature=0.0)
    with pytest.raises(ValueError):
        fused_topk_logprobs(x, 20, temperature=-1.0)
    with pytest.raises(ValueError):
        fused_topk_logprobs(x, 20, temperature=float("nan"))
    with pytest.raises(ValueError):
        fused_topk_logprobs(x, 20, temperature=1e-45)
    with pytest.raises(ValueError):
        fused_topk_logprobs(x, 65, temperature=1.0)
    with pytest.raises(ValueError):
        fused_topk_topp_probs(x, top_k=20, top_p=1.5)
    with pytest.raises(ValueError):
        fused_topk_topp_probs(x, top_k=20, min_p=-0.1)


@pytest.mark.parametrize("vocab", [256, 300, 1000, 997, 65_536, 151_936, 248_320, 262_144])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_vocab_sizes_and_dtypes_k20(vocab: int, dtype: mx.Dtype) -> None:
    rows = 4 if vocab <= 151_936 else 2
    rng = np.random.default_rng(1000 + vocab + (1 if dtype == mx.bfloat16 else 2))
    raw = rng.standard_normal((rows, vocab)).astype(np.float32) * 3.0
    x = mx.array(raw).astype(dtype)
    mx.eval(x)

    got_ids, got_lp, got_vals = fused_topk_logprobs_with_logits(x, 20, temperature=1.0)
    mx.eval(got_ids, got_lp, got_vals)

    want_ids, want_lp, want_vals = _reference_topk_logprobs_mlx(x, 20, temperature=1.0)
    assert got_ids.shape == (rows, 20)
    assert got_ids.dtype == mx.int32
    assert got_lp.dtype == mx.float32
    assert got_vals.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(got_ids), want_ids)
    np.testing.assert_array_equal(np.asarray(got_vals), want_vals)
    max_err = float(np.max(np.abs(np.asarray(got_lp) - want_lp)))
    assert max_err < 1e-5, f"vocab={vocab} dtype={dtype} max_err={max_err}"


@pytest.mark.parametrize("k", [1, 5, 20, 40, 64])
@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_k_and_rows_sweep(k: int, rows: int) -> None:
    vocab = 4099  # prime non-multiple of 128
    rng = np.random.default_rng(3000 + k * 31 + rows)
    x = mx.array(rng.standard_normal((rows, vocab)).astype(np.float32) * 2.5).astype(mx.bfloat16)
    mx.eval(x)

    got_ids, got_lp = fused_topk_logprobs(x, k, temperature=0.85)
    mx.eval(got_ids, got_lp)

    want_ids, want_lp, _ = _reference_topk_logprobs_mlx(x, k, temperature=0.85)
    np.testing.assert_array_equal(np.asarray(got_ids), want_ids)
    max_err = float(np.max(np.abs(np.asarray(got_lp) - want_lp)))
    assert max_err < 1e-5, f"k={k} rows={rows} max_err={max_err}"


@pytest.mark.parametrize("k", [1, 5, 20, 40, 64])
def test_large_vocab_all_k_buckets(k: int) -> None:
    rng = np.random.default_rng(4200 + k)
    x = mx.array(rng.standard_normal((4, 248_320)).astype(np.float32) * 3.0).astype(mx.bfloat16)
    mx.eval(x)

    got_ids, got_lp = fused_topk_logprobs(x, k, temperature=1.0)
    mx.eval(got_ids, got_lp)

    want_ids, want_lp, _ = _reference_topk_logprobs_mlx(x, k, temperature=1.0)
    np.testing.assert_array_equal(np.asarray(got_ids), want_ids)
    assert float(np.max(np.abs(np.asarray(got_lp) - want_lp))) < 1e-5


@pytest.mark.parametrize("temperature", [0.6, 0.85, 1.0, 1.5])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_temperatures(temperature: float, dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(5100 + int(temperature * 100))
    x = mx.array(rng.standard_normal((4, 65_536)).astype(np.float32) * 2.0).astype(dtype)
    mx.eval(x)

    got_ids, got_lp, got_vals = fused_topk_logprobs_with_logits(x, 20, temperature=temperature)
    mx.eval(got_ids, got_lp, got_vals)

    want_ids, want_lp, want_vals = _reference_topk_logprobs_mlx(x, 20, temperature=temperature)
    np.testing.assert_array_equal(np.asarray(got_ids), want_ids)
    np.testing.assert_array_equal(np.asarray(got_vals), want_vals)
    assert float(np.max(np.abs(np.asarray(got_lp) - want_lp))) < 1e-5


def test_1d_2d_3d_and_non_contiguous_shapes() -> None:
    rng = np.random.default_rng(6001)
    base = mx.array(rng.standard_normal((6, 1000)).astype(np.float32) * 2.5).astype(mx.bfloat16)
    mx.eval(base)

    # 1D [V]
    x1 = base[0]
    ids1, lp1 = fused_topk_logprobs(x1, 20, temperature=1.0)
    mx.eval(ids1, lp1)
    w_ids1, w_lp1, _ = _reference_topk_logprobs_mlx(x1, 20, temperature=1.0)
    assert ids1.shape == (20,) and lp1.shape == (20,)
    np.testing.assert_array_equal(np.asarray(ids1), w_ids1[0])
    assert float(np.max(np.abs(np.asarray(lp1) - w_lp1[0]))) < 1e-5

    # 2D [R, V]
    x2 = base[:4]
    ids2, lp2 = fused_topk_logprobs(x2, 20, temperature=1.0)
    mx.eval(ids2, lp2)
    w_ids2, w_lp2, _ = _reference_topk_logprobs_mlx(x2, 20, temperature=1.0)
    assert ids2.shape == (4, 20) and lp2.shape == (4, 20)
    np.testing.assert_array_equal(np.asarray(ids2), w_ids2)
    assert float(np.max(np.abs(np.asarray(lp2) - w_lp2))) < 1e-5

    # 3D [1, R, V]
    x3 = base[:4].reshape(1, 4, 1000)
    ids3, lp3 = fused_topk_logprobs(x3, 20, temperature=1.0)
    mx.eval(ids3, lp3)
    assert ids3.shape == (1, 4, 20) and lp3.shape == (1, 4, 20)
    np.testing.assert_array_equal(np.asarray(ids3)[0], np.asarray(ids2))
    np.testing.assert_array_equal(np.asarray(lp3)[0], np.asarray(lp2))

    # Non-contiguous strided view (every 2nd row, every 2nd column -> [3, 500])
    x_nc = base[::2, ::2]
    ids_nc, lp_nc = fused_topk_logprobs(x_nc, 20, temperature=0.85)
    mx.eval(ids_nc, lp_nc)
    w_ids_nc, w_lp_nc, _ = _reference_topk_logprobs_mlx(x_nc, 20, temperature=0.85)
    assert ids_nc.shape == (3, 20)
    np.testing.assert_array_equal(np.asarray(ids_nc), w_ids_nc)
    assert float(np.max(np.abs(np.asarray(lp_nc) - w_lp_nc))) < 1e-5

    # Row independence: row 0 inside [4, V] matches row 0 alone [V] bit-for-bit.
    np.testing.assert_array_equal(np.asarray(ids2)[0], np.asarray(ids1))
    np.testing.assert_array_equal(np.asarray(lp2)[0], np.asarray(lp1))


def test_ties_duplicates_and_signed_zeros() -> None:
    vocab = 1000
    k = 20

    # 1. All-equal constant row -> must select [0, 1, ..., k-1]
    flat = mx.full((2, vocab), -7.5, dtype=mx.float32)
    ids, lp = fused_topk_logprobs(flat, k, temperature=1.0)
    mx.eval(ids, lp)
    expected_ids = np.tile(np.arange(k, dtype=np.int32), (2, 1))
    np.testing.assert_array_equal(np.asarray(ids), expected_ids)
    expected_lp = -math.log(vocab)
    assert float(np.max(np.abs(np.asarray(lp) - expected_lp))) < 1e-5

    # 2. Signed zeros: -0.0 and +0.0 are equal, tie-broken strictly by lowest id
    zeros = np.full((1, vocab), -5.0, dtype=np.float32)
    zeros[0, 5] = np.float32(-0.0)
    zeros[0, 127] = np.float32(+0.0)
    zeros[0, 128] = np.float32(-0.0)
    zeros[0, 500] = np.float32(+0.0)
    zeros[0, 999] = np.float32(-0.0)
    xz = mx.array(zeros, dtype=mx.float32)
    ids_z, lp_z = fused_topk_logprobs(xz, 5, temperature=1.0)
    mx.eval(ids_z, lp_z)
    np.testing.assert_array_equal(np.asarray(ids_z)[0], np.array([5, 127, 128, 500, 999], dtype=np.int32))
    _, w_lp_z, _ = _reference_topk_logprobs_mlx(xz, 5, temperature=1.0)
    assert float(np.max(np.abs(np.asarray(lp_z) - w_lp_z))) < 1e-5

    # 3. Massive tie group (> 128 ties) spanning chunk 0, middle chunks, and tail chunk
    raw = np.full((1, vocab), -10.0, dtype=np.float32)
    # 3 top values strictly above the tie cutoff
    raw[0, 999] = 12.0
    raw[0, 300] = 11.0
    raw[0, 150] = 10.5
    # 200 tied values at 8.0 spread across chunks 0, 2, 5, 7
    tie_spots = list(range(10, 25)) + list(range(260, 320)) + list(range(650, 750)) + list(range(920, 945))
    raw[0, tie_spots] = 8.0
    xt = mx.array(raw, dtype=mx.float32)
    ids_t, lp_t = fused_topk_logprobs(xt, 20, temperature=1.0)
    mx.eval(ids_t, lp_t)
    w_ids_t, w_lp_t, _ = _reference_topk_logprobs_mlx(xt, 20, temperature=1.0)
    np.testing.assert_array_equal(np.asarray(ids_t), w_ids_t)
    assert float(np.max(np.abs(np.asarray(lp_t) - w_lp_t))) < 1e-5

    # 4. Coarse quantized bf16 grid (thousands of exact duplicates)
    rng = np.random.default_rng(7777)
    coarse = np.round(rng.standard_normal((4, 65_536)) * 2.0) * 0.5
    xc = mx.array(coarse.astype(np.float32)).astype(mx.bfloat16)
    mx.eval(xc)
    ids_c, lp_c = fused_topk_logprobs(xc, 40, temperature=0.85)
    mx.eval(ids_c, lp_c)
    w_ids_c, w_lp_c, _ = _reference_topk_logprobs_mlx(xc, 40, temperature=0.85)
    np.testing.assert_array_equal(np.asarray(ids_c), w_ids_c)
    assert float(np.max(np.abs(np.asarray(lp_c) - w_lp_c))) < 1e-5


def test_negative_large_dynamic_range_and_infinities() -> None:
    vocab = 2000
    k = 20

    # 1. All large negative logits
    rng = np.random.default_rng(8001)
    neg = -500.0 + rng.standard_normal((2, vocab)).astype(np.float32) * 5.0
    x_neg = mx.array(neg, dtype=mx.float32)
    ids_n, lp_n = fused_topk_logprobs(x_neg, k, temperature=1.0)
    mx.eval(ids_n, lp_n)
    w_ids_n, w_lp_n, _ = _reference_topk_logprobs_mlx(x_neg, k, temperature=1.0)
    np.testing.assert_array_equal(np.asarray(ids_n), w_ids_n)
    assert float(np.max(np.abs(np.asarray(lp_n) - w_lp_n))) < 1e-5

    # 2. Huge dynamic range: FR-Spec style -1e30 sentinel lanes + active finite logits
    fr = np.full((2, 4096), -1e30, dtype=np.float32)
    active = np.arange(0, 4096, 4)
    fr[:, active] = rng.standard_normal((2, active.size)).astype(np.float32) * 4.0 + 12.0
    x_fr = mx.array(fr, dtype=mx.float32)
    ids_fr, lp_fr = fused_topk_logprobs(x_fr, k, temperature=0.85)
    mx.eval(ids_fr, lp_fr)
    w_ids_fr, w_lp_fr, _ = _reference_topk_logprobs_mlx(x_fr, k, temperature=0.85)
    np.testing.assert_array_equal(np.asarray(ids_fr), w_ids_fr)
    assert float(np.max(np.abs(np.asarray(lp_fr) - w_lp_fr))) < 1e-5

    # 3. Extreme magnitude (+1e30 tied pair) verifying zero catastrophic cancellation
    ext = np.zeros((1, 512), dtype=np.float32)
    ext[0, 17] = 1e30
    ext[0, 400] = 1e30
    x_ext = mx.array(ext, dtype=mx.float32)
    ids_e, lp_e = fused_topk_logprobs(x_ext, 4, temperature=1.0)
    mx.eval(ids_e, lp_e)
    np.testing.assert_array_equal(np.asarray(ids_e)[0, :2], np.array([17, 400], dtype=np.int32))
    assert abs(float(np.asarray(lp_e)[0, 0]) - (-math.log(2.0))) < 1e-5
    assert abs(float(np.asarray(lp_e)[0, 1]) - (-math.log(2.0))) < 1e-5

    # 4. Grammar-masked row: mostly -inf, only 5 finite entries (< k=20)
    masked = np.full((2, vocab), -np.inf, dtype=np.float32)
    masked[0, [13, 250, 777, 1500, 1999]] = [4.0, 2.5, 6.0, 1.0, 3.0]
    masked[1, [0, 128, 129, 1024, 1998]] = [1.0, 1.0, 5.0, 2.0, 5.0]
    x_m = mx.array(masked, dtype=mx.float32)
    ids_m, lp_m = fused_topk_logprobs(x_m, k, temperature=1.0)
    mx.eval(ids_m, lp_m)
    w_ids_m, w_lp_m, _ = _reference_topk_logprobs_mlx(x_m, k, temperature=1.0)
    np.testing.assert_array_equal(np.asarray(ids_m), w_ids_m)
    got_lp_m = np.asarray(lp_m)
    # Finite top-5 match < 1e-5; remaining 15 are exact -inf
    assert float(np.max(np.abs(got_lp_m[:, :5] - w_lp_m[:, :5]))) < 1e-5
    assert np.all(np.isneginf(got_lp_m[:, 5:]))

    # 5. All -inf row -> logprobs are NaN (matching mx.logsumexp)
    all_ninf = mx.full((1, 512), -float("inf"), dtype=mx.float32)
    ids_ai, lp_ai = fused_topk_logprobs(all_ninf, 10, temperature=1.0)
    mx.eval(ids_ai, lp_ai)
    np.testing.assert_array_equal(np.asarray(ids_ai)[0], np.arange(10, dtype=np.int32))
    assert np.all(np.isnan(np.asarray(lp_ai)))

    # 6. Single NaN in row -> surfaces NaN in top_logprobs and top_probs
    has_nan = rng.standard_normal((1, 512)).astype(np.float32)
    has_nan[0, 333] = np.nan
    x_nan = mx.array(has_nan, dtype=mx.float32)
    _, lp_nan = fused_topk_logprobs(x_nan, 10, temperature=1.0)
    _, p_nan = fused_topk_topp_probs(x_nan, temperature=1.0, top_k=10, top_p=0.95)
    mx.eval(lp_nan, p_nan)
    assert np.all(np.isnan(np.asarray(lp_nan)))
    assert np.all(np.isnan(np.asarray(p_nan)))

    # 7. +inf entry -> wins slot 0, logprob is NaN on +inf and -inf on finite
    has_pinf = rng.standard_normal((1, 512)).astype(np.float32)
    has_pinf[0, 275] = np.inf
    x_pinf = mx.array(has_pinf, dtype=mx.float32)
    ids_pi, lp_pi = fused_topk_logprobs(x_pinf, 5, temperature=1.0)
    mx.eval(ids_pi, lp_pi)
    assert int(np.asarray(ids_pi)[0, 0]) == 275
    assert np.isnan(np.asarray(lp_pi)[0, 0])
    assert np.all(np.isneginf(np.asarray(lp_pi)[0, 1:]))


@pytest.mark.parametrize("vocab", [300, 1000, 65_536, 248_320])
@pytest.mark.parametrize("temperature", [0.6, 0.85, 1.0, 1.5])
@pytest.mark.parametrize("top_p", [0.5, 0.95, 1.0])
def test_fused_topk_topp_probs_matches_sampling_py(
    vocab: int,
    temperature: float,
    top_p: float,
) -> None:
    rows = 2 if vocab >= 65_536 else 4
    rng = np.random.default_rng(9000 + vocab + int(temperature * 100) + int(top_p * 100))
    # Peaked distribution so top_p actively truncates a subset of top-20 tokens.
    raw = rng.standard_normal((rows, vocab)).astype(np.float32) * 2.5
    for r in range(rows):
        hot = rng.choice(vocab, size=12, replace=False)
        raw[r, hot] += np.linspace(14.0, 6.0, num=12, dtype=np.float32)
    x = mx.array(raw).astype(mx.bfloat16)
    mx.eval(x)

    got_ids, got_probs = fused_topk_topp_probs(
        x,
        temperature=temperature,
        top_k=20,
        top_p=top_p,
        min_p=0.0,
    )
    mx.eval(got_ids, got_probs)

    want_ids, want_probs = _reference_sampling_probs(
        x,
        temperature=temperature,
        top_k=20,
        top_p=top_p,
        min_p=0.0,
    )
    got_ids_np = np.asarray(got_ids)
    got_probs_np = np.asarray(got_probs, dtype=np.float64)
    np.testing.assert_array_equal(got_ids_np, want_ids)
    np.testing.assert_allclose(got_probs_np.sum(axis=-1), 1.0, atol=1e-5)
    max_err = float(np.max(np.abs(got_probs_np - want_probs)))
    assert max_err < 1e-5, f"vocab={vocab} T={temperature} top_p={top_p} max_err={max_err}"


@pytest.mark.parametrize("min_p", [0.02, 0.1, 0.5, 1.0])
def test_fused_topk_topp_probs_with_min_p_and_greedy(min_p: float) -> None:
    rng = np.random.default_rng(9500 + int(min_p * 1000))
    raw = rng.standard_normal((4, 2048)).astype(np.float32) * 2.0
    for r in range(4):
        hot = rng.choice(2048, size=10, replace=False)
        raw[r, hot] += np.linspace(12.0, 6.5, num=10, dtype=np.float32)
    x = mx.array(raw, dtype=mx.float32)
    mx.eval(x)

    got_ids, got_probs = fused_topk_topp_probs(
        x, temperature=0.85, top_k=20, top_p=0.95, min_p=min_p
    )
    mx.eval(got_ids, got_probs)
    want_ids, want_probs = _reference_sampling_probs(
        x, temperature=0.85, top_k=20, top_p=0.95, min_p=min_p
    )
    np.testing.assert_array_equal(np.asarray(got_ids), want_ids)
    assert float(np.max(np.abs(np.asarray(got_probs, dtype=np.float64) - want_probs))) < 1e-5

    # Greedy (temperature=0.0) returns one-hot on argmax (lowest id tie-break)
    raw_tie = raw.copy()
    raw_tie[0, 50] = 50.0
    raw_tie[0, 1500] = 50.0
    xg = mx.array(raw_tie, dtype=mx.float32)
    g_ids, g_probs = fused_topk_topp_probs(xg, temperature=0.0, top_k=20, top_p=0.95, min_p=min_p)
    mx.eval(g_ids, g_probs)
    g_ids_np = np.asarray(g_ids)
    g_probs_np = np.asarray(g_probs)
    assert g_ids_np[0, 0] == 50
    assert g_ids_np[0, 1] == 1500
    np.testing.assert_allclose(g_probs_np[:, 0], 1.0, atol=0.0)
    np.testing.assert_allclose(g_probs_np[:, 1:], 0.0, atol=0.0)


def test_fused_topk_topp_probs_masked_neg_inf() -> None:
    masked = np.full((2, 1000), -np.inf, dtype=np.float32)
    masked[0, [10, 200, 800]] = [6.0, 5.0, 4.0]
    masked[1, [5, 500]] = [3.0, 3.0]
    x = mx.array(masked, dtype=mx.float32)

    got_ids, got_probs = fused_topk_topp_probs(x, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)
    mx.eval(got_ids, got_probs)
    want_ids, want_probs = _reference_sampling_probs(x, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)
    np.testing.assert_array_equal(np.asarray(got_ids), want_ids)
    assert float(np.max(np.abs(np.asarray(got_probs, dtype=np.float64) - want_probs))) < 1e-5


def test_matches_mlx_logsumexp_directly() -> None:
    """Direct comparison against float32 logits - mx.logsumexp(logits) on production shapes."""
    rng = np.random.default_rng(12345)
    for rows, vocab, dtype in (
        (4, 248_320, mx.bfloat16),
        (4, 248_320, mx.float32),
        (1, 65_536, mx.bfloat16),
        (1, 65_536, mx.float32),
        (2, 151_936, mx.float16),
    ):
        x = mx.array(rng.standard_normal((rows, vocab)).astype(np.float32) * 3.0).astype(dtype)
        mx.eval(x)
        got_ids, got_lp = fused_topk_logprobs(x, 20, temperature=1.0)
        xf = x.astype(mx.float32)
        ref_lp_all = xf - mx.logsumexp(xf, axis=-1, keepdims=True)
        ref_lp = mx.take_along_axis(ref_lp_all, got_ids, axis=-1)
        mx.eval(got_ids, got_lp, ref_lp)
        max_err = float(np.max(np.abs(np.asarray(got_lp) - np.asarray(ref_lp))))
        assert max_err < 1e-5, f"[{rows}, {vocab}] {dtype} max_err={max_err}"


def test_mx_compile_compatibility() -> None:
    comp_logprobs = mx.compile(lambda a: fused_topk_logprobs(a, 20, temperature=0.85))
    comp_probs = mx.compile(
        lambda a: fused_topk_topp_probs(a, temperature=1.0, top_k=20, top_p=0.95, min_p=0.05)
    )

    for seed in (101, 102, 103):
        rng = np.random.default_rng(seed)
        x = mx.array(rng.standard_normal((1, 4, 65_536)).astype(np.float32) * 3.0).astype(mx.bfloat16)
        mx.eval(x)

        e_ids, e_lp = fused_topk_logprobs(x, 20, temperature=0.85)
        c_ids, c_lp = comp_logprobs(x)
        ep_ids, ep_p = fused_topk_topp_probs(x, temperature=1.0, top_k=20, top_p=0.95, min_p=0.05)
        cp_ids, cp_p = comp_probs(x)
        mx.eval(e_ids, e_lp, c_ids, c_lp, ep_ids, ep_p, cp_ids, cp_p)

        assert c_ids.shape == (1, 4, 20)
        assert c_lp.shape == (1, 4, 20)
        assert cp_ids.shape == (1, 4, 20)
        assert cp_p.shape == (1, 4, 20)
        np.testing.assert_array_equal(np.asarray(c_ids), np.asarray(e_ids))
        np.testing.assert_array_equal(np.asarray(c_lp), np.asarray(e_lp))
        np.testing.assert_array_equal(np.asarray(cp_ids), np.asarray(ep_ids))
        np.testing.assert_array_equal(np.asarray(cp_p), np.asarray(ep_p))


def test_replay_site_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.engine import runtime as engine_runtime
    from mtplx.engine.site import ReplaySite, compare_outputs

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    site = ReplaySite("test_metal_topk_logprobs_site")
    kinds: list[str] = []
    for step in range(6):
        rng = np.random.default_rng(7000 + step)
        x = mx.array(rng.standard_normal((1, 4, 4096)).astype(np.float32) * 3.0).astype(mx.bfloat16)
        mx.eval(x)
        expected = list(fused_topk_logprobs(x, 20, temperature=0.85))
        mx.eval(*expected)

        ticket = site.begin("verify_topk_k20", [x])
        if ticket.native:
            outputs = list(ticket.outputs)
        else:
            outputs = list(fused_topk_logprobs(x, 20, temperature=0.85))
        ticket.finish(outputs)
        mx.eval(*outputs)
        assert compare_outputs(outputs, expected) is None
        kinds.append(ticket.kind)

    assert len(kinds) == 6
    if engine_runtime.enabled():
        assert "native" in kinds or "record" in kinds

