"""Parity tests for clean-room Metal block-drafter propose kernels."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mtplx.block_draft.kernels import (
    gated_conv_causal,
    metal_propose_kernels_available,
    qkv_split_norm_rope,
    ring_gqa_attention,
)


pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device() == mx.gpu),
    reason="Metal GPU required for block_draft Metal kernels",
)


def _rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return (x64 * inv) * w64


def _rope_neox_np(x: np.ndarray, pos0: int, base: float) -> np.ndarray:
    # x: [B, H, D]
    b, _, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (float(base) ** (np.arange(0, half, dtype=np.float64) * 2.0 / d))
    positions = (pos0 + np.arange(b, dtype=np.float64))[:, None]
    theta = positions * inv_freq[None, :]
    c = np.cos(theta)[:, None, :]
    s = np.sin(theta)[:, None, :]
    x0 = x[..., :half].astype(np.float64)
    x1 = x[..., half:].astype(np.float64)
    out0 = x0 * c - x1 * s
    out1 = x1 * c + x0 * s
    return np.concatenate([out0, out1], axis=-1)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("window", [None, 64])
def test_ring_gqa_attention_wraparound_fp64_parity(causal: bool, window: int | None) -> None:
    assert metal_propose_kernels_available(128, mx.bfloat16)
    hq, hkv, b, d, cap = 16, 2, 8, 128, 128
    # Exercise circular wraparound: ring_start=90, ring_end=210 (120 valid ctx rows wrapping cap=128)
    ring_start = 90
    ring_end = 210
    pos0 = 210

    rng = np.random.default_rng(100 + int(causal) * 10 + (window or 0))
    q_np = rng.normal(0.0, 0.5, size=(1, b, hq, d)).astype(np.float32)
    ck_np = rng.normal(0.0, 0.5, size=(1, hkv, cap, d)).astype(np.float32)
    cv_np = rng.normal(0.0, 0.5, size=(1, hkv, cap, d)).astype(np.float32)
    bk_np = rng.normal(0.0, 0.5, size=(1, b, hkv, d)).astype(np.float32)
    bv_np = rng.normal(0.0, 0.5, size=(1, b, hkv, d)).astype(np.float32)

    q = mx.array(q_np, dtype=mx.bfloat16)
    ck = mx.array(ck_np, dtype=mx.bfloat16)
    cv = mx.array(cv_np, dtype=mx.bfloat16)
    bk = mx.array(bk_np, dtype=mx.bfloat16)
    bv = mx.array(bv_np, dtype=mx.bfloat16)
    got = ring_gqa_attention(
        q,
        ck,
        cv,
        bk,
        bv,
        mx.array([ring_start], dtype=mx.int32),
        mx.array([ring_end], dtype=mx.int32),
        mx.array([pos0], dtype=mx.int32),
        window=window,
        causal=causal,
    )
    mx.eval(got)

    # Exact FP64 reference directly on the quantized BF16 inputs
    qf = np.array(q.astype(mx.float32), dtype=np.float64)[0]  # [B, HQ, D]
    ckf = np.array(ck.astype(mx.float32), dtype=np.float64)[0]  # [HKV, CAP, D]
    cvf = np.array(cv.astype(mx.float32), dtype=np.float64)[0]
    bkf = np.array(bk.astype(mx.float32), dtype=np.float64)[0]  # [B, HKV, D]
    bvf = np.array(bv.astype(mx.float32), dtype=np.float64)[0]

    n_ctx = ring_end - ring_start
    ctx_positions = np.arange(ring_start, ring_end, dtype=np.int64)
    ctx_slots = ctx_positions % cap
    ref = np.zeros((b, hq * d), dtype=np.float64)
    scale = 1.0 / math.sqrt(d)
    group = hq // hkv

    for h in range(hq):
        kh = h // group
        k_ctx = ckf[kh, ctx_slots, :]
        v_ctx = cvf[kh, ctx_slots, :]
        k_all = np.concatenate([k_ctx, bkf[:, kh, :]], axis=0)
        v_all = np.concatenate([v_ctx, bvf[:, kh, :]], axis=0)
        for bi in range(b):
            rpos = pos0 + bi
            scores = (qf[bi, h] @ k_all.T) * scale
            mask = np.ones(n_ctx + b, dtype=bool)
            if window is not None:
                mask[:n_ctx] = (rpos - ctx_positions) < window
            if causal:
                mask[n_ctx:] = np.arange(b) <= bi
            scores = np.where(mask, scores, -np.inf)
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= np.sum(probs)
            ref[bi, h * d : (h + 1) * d] = probs @ v_all

    ref_bf16 = mx.array(ref.astype(np.float32)[None, :, :], dtype=mx.bfloat16)
    mx.eval(ref_bf16)
    max_err = float(mx.max(mx.abs(got.astype(mx.float32) - ref_bf16.astype(mx.float32))).item())
    assert max_err <= 0.016, f"ring_gqa_attention max_err={max_err}"


def test_qkv_split_norm_rope_parity() -> None:
    hq, hkv, b, d = 16, 2, 8, 128
    pos0 = 37
    eps = 1e-6
    rope_base = 1000000.0
    rng = np.random.default_rng(7)
    qkv = mx.array(rng.normal(0.0, 0.5, size=(1, b, (hq + 2 * hkv) * d)).astype(np.float32), dtype=mx.bfloat16)
    qw = mx.array(rng.uniform(0.5, 1.5, size=(d,)).astype(np.float32), dtype=mx.bfloat16)
    kw = mx.array(rng.uniform(0.5, 1.5, size=(d,)).astype(np.float32), dtype=mx.bfloat16)

    q_out, k_out, v_out = qkv_split_norm_rope(
        qkv,
        qw,
        kw,
        mx.array([pos0], dtype=mx.int32),
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        rms_eps=eps,
        rope_base=rope_base,
    )
    mx.eval(q_out, k_out, v_out)

    qkv_np = np.array(qkv.astype(mx.float32))[0]
    qw_np = np.array(qw.astype(mx.float32))
    kw_np = np.array(kw.astype(mx.float32))
    q_raw = qkv_np[:, : hq * d].reshape(b, hq, d)
    k_raw = qkv_np[:, hq * d : (hq + hkv) * d].reshape(b, hkv, d)
    v_raw = qkv_np[:, (hq + hkv) * d :].reshape(b, hkv, d)

    q_ref = _rope_neox_np(
        np.array(mx.array(_rms_norm_np(q_raw, qw_np, eps).astype(np.float32), dtype=mx.bfloat16).astype(mx.float32)),
        pos0,
        rope_base,
    )
    k_ref = _rope_neox_np(
        np.array(mx.array(_rms_norm_np(k_raw, kw_np, eps).astype(np.float32), dtype=mx.bfloat16).astype(mx.float32)),
        pos0,
        rope_base,
    )
    q_ref_bf16 = np.array(mx.array(q_ref.astype(np.float32), dtype=mx.bfloat16).astype(mx.float32))
    k_ref_bf16 = np.array(mx.array(k_ref.astype(np.float32), dtype=mx.bfloat16).astype(mx.float32))
    assert np.allclose(np.array(q_out.astype(mx.float32))[0], q_ref_bf16, rtol=1e-2, atol=2e-2)
    assert np.allclose(np.array(k_out.astype(mx.float32))[0], k_ref_bf16, rtol=1e-2, atol=2e-2)
    assert np.array_equal(np.array(v_out.astype(mx.float32))[0], v_raw)

    # Also prove < 1e-5 FP32 parity directly against FP64
    q_f, k_f, v_f = qkv_split_norm_rope(
        qkv.astype(mx.float32),
        qw.astype(mx.float32),
        kw.astype(mx.float32),
        mx.array([pos0], dtype=mx.int32),
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        rms_eps=eps,
        rope_base=rope_base,
    )
    mx.eval(q_f, k_f, v_f)
    assert np.max(np.abs(np.array(q_f)[0] - _rope_neox_np(_rms_norm_np(q_raw, qw_np, eps), pos0, rope_base))) < 1e-5
    assert np.max(np.abs(np.array(k_f)[0] - _rope_neox_np(_rms_norm_np(k_raw, kw_np, eps), pos0, rope_base))) < 1e-5


@pytest.mark.parametrize("with_residual", [False, True])
def test_gated_conv_causal_parity(with_residual: bool) -> None:
    b, hidden, kernel_size, group_size = 8, 512, 2, 16
    groups = hidden // group_size
    rng = np.random.default_rng(19 + int(with_residual))
    x = mx.array(rng.normal(0.0, 0.5, size=(1, b, hidden)).astype(np.float32), dtype=mx.bfloat16)
    base = mx.array(rng.normal(0.0, 0.5, size=(2, kernel_size, hidden)).astype(np.float32), dtype=mx.bfloat16)
    kerns = mx.array(rng.normal(0.0, 0.5, size=(1, b, 2, kernel_size, groups)).astype(np.float32), dtype=mx.bfloat16)
    res = mx.array(rng.normal(0.0, 0.5, size=(1, b, hidden)).astype(np.float32), dtype=mx.bfloat16) if with_residual else None

    for side in (0, 1):
        got = gated_conv_causal(x, base, kerns, side=side, kernel_size=kernel_size, group_size=group_size, residual=res)
        mx.eval(got)

        x_np = np.array(x.astype(mx.float32))[0].astype(np.float64)  # [b, hidden]
        base_np = np.array(base.astype(mx.float32))[side].astype(np.float64)  # [kernel_size, hidden]
        k_np = np.array(kerns.astype(mx.float32))[0, :, side, :, :].astype(np.float64)  # [b, kernel_size, groups]
        ref = np.zeros_like(x_np, dtype=np.float64)
        for bi in range(b):
            for o in range(kernel_size):
                if bi >= o:
                    d_exp = np.repeat(k_np[bi, o], group_size)
                    ref[bi] += (base_np[o] + d_exp) * x_np[bi - o]
        if res is not None:
            ref = ref + np.array(res.astype(mx.float32))[0].astype(np.float64)
        max_err = float(np.max(np.abs(np.array(got.astype(mx.float32))[0] - ref)))
        assert max_err < 2e-2, f"side={side} with_residual={with_residual} max_err={max_err}"


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block_size", [4, 8])
def test_ring_gqa_shared4_kernel_parity(causal: bool, block_size: int) -> None:
    """Exercise the shared-4 GQA Metal kernel (head_dim=128, gqa=8, bf16, wrapped ring)."""

    hq, hkv, d, cap, window = 16, 2, 128, 64, 48
    ring_start, ring_end = 50, 95  # wraps past cap=64
    pos0 = ring_end

    rng = np.random.default_rng(701 + 17 * int(causal) + block_size)
    q = mx.array(rng.normal(0.0, 0.25, size=(1, block_size, hq, d)).astype(np.float32), dtype=mx.bfloat16)
    ctx_k = mx.array(rng.normal(0.0, 0.25, size=(1, hkv, cap, d)).astype(np.float32), dtype=mx.bfloat16)
    ctx_v = mx.array(rng.normal(0.0, 0.25, size=(1, hkv, cap, d)).astype(np.float32), dtype=mx.bfloat16)
    bk = mx.array(rng.normal(0.0, 0.25, size=(1, block_size, hkv, d)).astype(np.float32), dtype=mx.bfloat16)
    bv = mx.array(rng.normal(0.0, 0.25, size=(1, block_size, hkv, d)).astype(np.float32), dtype=mx.bfloat16)

    got = ring_gqa_attention(
        q,
        ctx_k,
        ctx_v,
        bk,
        bv,
        mx.array([ring_start], dtype=mx.int32),
        mx.array([ring_end], dtype=mx.int32),
        mx.array([pos0], dtype=mx.int32),
        window=window,
        causal=causal,
    )
    mx.eval(got)

    # Eager FP64 reference over wrapped ring + block keys/values
    q_np = np.array(q.astype(mx.float32))[0].astype(np.float64)
    ck_np = np.array(ctx_k.astype(mx.float32))[0].astype(np.float64)
    cv_np = np.array(ctx_v.astype(mx.float32))[0].astype(np.float64)
    bk_np = np.array(bk.astype(mx.float32))[0].astype(np.float64)
    bv_np = np.array(bv.astype(mx.float32))[0].astype(np.float64)
    scale = 1.0 / np.sqrt(float(d))
    gqa = hq // hkv

    ref = np.zeros((block_size, hq, d), dtype=np.float64)
    for b_i in range(block_size):
        qpos = pos0 + b_i
        for h_i in range(hq):
            kvh = h_i // gqa
            ks = []
            vs = []
            for p in range(ring_start, ring_end):
                if qpos - p < window:
                    slot = p % cap
                    ks.append(ck_np[kvh, slot])
                    vs.append(cv_np[kvh, slot])
            for j in range(block_size):
                if not causal or j <= b_i:
                    ks.append(bk_np[j, kvh])
                    vs.append(bv_np[j, kvh])
            k_mat = np.stack(ks, axis=0)
            v_mat = np.stack(vs, axis=0)
            scores = (k_mat @ q_np[b_i, h_i]) * scale
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= np.sum(probs)
            ref[b_i, h_i] = probs @ v_mat

    got_np = np.array(got.astype(mx.float32))[0].reshape(block_size, hq, d)
    max_err = float(np.max(np.abs(got_np - ref)))
    assert max_err < 2e-2, f"causal={causal} block_size={block_size} max_err={max_err}"


@pytest.mark.parametrize("width", [20, 64])
@pytest.mark.parametrize(
    "top_p, top_k, min_p",
    [(1.0, 0, 0.0), (0.92, 0, 0.0), (1.0, 5, 0.0), (1.0, 0, 0.04), (0.92, 12, 0.02), (1.0, 1, 0.0)],
    ids=["nothing", "top-p", "top-k", "min-p", "all three", "greedy"],
)
@pytest.mark.parametrize("independent", [False, True])
def test_sampled_chain_walk_matches_python_draft_chain(
    width: int, top_p: float, top_k: int, min_p: float, independent: bool
):
    from mtplx.block_draft.kernels import sampled_chain_walk
    from mtplx.sampling import apply_top_p_top_k, min_p_filter, softmax

    rng = np.random.default_rng(100 + width + (10 if top_p < 1.0 else 0) + (1 if independent else 0))
    drafts = 7
    anchor = 42
    cands = rng.integers(0, 248320, size=(drafts, width), dtype=np.int32)
    table = rng.normal(0.0, 2.5, size=(drafts, width, width)).astype(np.float32)
    us = rng.random(drafts).astype(np.float32)
    temp = 0.6

    b_ids, q_p, sure = sampled_chain_walk(
        mx.array([[anchor]], dtype=mx.int32),
        mx.array(cands, dtype=mx.int32),
        mx.array(table, dtype=mx.float32),
        mx.array(us, dtype=mx.float32),
        mx.array([1.0 / temp, top_p, float(top_p < 1.0), min_p, top_k], dtype=mx.float32),
        independent=independent,
    )
    mx.eval(b_ids, q_p, sure)
    got_ids = np.array(b_ids)[0].tolist()
    got_q = np.array(q_p, dtype=np.float64)

    ref_ids = [anchor]
    ref_qs = []
    sender = 0
    for r in range(drafts):
        lg = table[r, 0 if independent else sender]
        pr = whole = softmax(lg, temperature=temp)
        pr = min_p_filter(apply_top_p_top_k(pr, top_p=top_p, top_k=top_k), min_p)
        cdf = np.cumsum(pr, dtype=np.float64)
        hits = np.flatnonzero((pr > 0.0) & (cdf > float(us[r])))
        pick = int(hits[0]) if hits.size else int(np.flatnonzero(pr > 0.0)[-1])
        ref_ids.append(int(cands[r, pick]))
        ref_qs.append(pr)
        # How sure the drafter is, whatever the request cuts: of the row's best word and of the drawn one.
        np.testing.assert_allclose(np.asarray(sure)[r], [whole.max(), whole[pick]], rtol=1e-4)
        sender = pick
    ref_q = np.stack(ref_qs, axis=0)
    assert float(np.max(np.abs(got_q - ref_q))) < 1e-5
    assert got_ids == ref_ids
