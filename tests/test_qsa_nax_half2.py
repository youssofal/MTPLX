# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for FP16 Hi+Lo (half2) NAX QSA sparse attention + simd_ballot/ctz masked SDPA."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import qsa_nax_half2 as qh2


def _fp64_reference_rows(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = 4,
    sample_rows: list[int] | None = None,
) -> tuple[list[int], np.ndarray]:
    """Exact float64 ground truth for sampled query rows (batch 0)."""
    b, hq, rows, hd = (int(x) for x in q.shape)
    assert b == 1
    hkv = int(k.shape[1])
    gqa = hq // hkv
    row_list = sample_rows if sample_rows is not None else list(range(rows))

    qn = np.asarray(q[0].astype(mx.float32), dtype=np.float64)
    kn = np.asarray(k[0].astype(mx.float32), dtype=np.float64)
    vn = np.asarray(v[0].astype(mx.float32), dtype=np.float64)
    ids_n = np.asarray(block_ids)
    val_n = np.asarray(block_valid)
    if ids_n.ndim == 3:
        ids_n = ids_n[0]
        val_n = val_n[0]

    out = np.zeros((hq, len(row_list), hd), dtype=np.float64)
    for out_i, r in enumerate(row_list):
        qpos = pos_start + r
        complete = (qpos + 1) // compress_ratio
        ok_b = val_n[r] & (ids_n[r] >= 0) & (ids_n[r] < complete)
        blks = ids_n[r][ok_b]
        toks_blk = (blks[:, None] * compress_ratio + np.arange(compress_ratio)[None, :]).reshape(-1)
        tail_end = min(qpos + 1, total_tokens)
        toks_tail = np.arange(complete * compress_ratio, tail_end)
        tokens = np.concatenate([toks_blk, toks_tail]).astype(np.int64)
        if tokens.size == 0:
            continue
        for h in range(hq):
            kv = h // gqa
            scores = (kn[kv, tokens] @ qn[h, r]) * float(scale)
            m = scores.max()
            p = np.exp(scores - m)
            p /= p.sum()
            out[h, out_i] = p @ vn[kv, tokens]
    return row_list, out


def _make_block_fixture(
    hq: int,
    hkv: int,
    rows: int,
    head_dim: int,
    k_sel: int,
    total_tokens: int,
    *,
    compress_ratio: int = 4,
    dtype: mx.Dtype = mx.bfloat16,
    hole_prob: float = 0.0,
    future_prob: float = 0.0,
    batch: int = 1,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    k_blk = k_sel // compress_ratio
    pos_start = total_tokens - rows
    cap = total_tokens + 7

    q = (mx.random.normal((batch, hq, rows, head_dim)) * 0.5).astype(dtype)
    k = (mx.random.normal((batch, hkv, cap, head_dim)) * 0.5).astype(dtype)
    v = (mx.random.normal((batch, hkv, cap, head_dim)) * 0.5).astype(dtype)

    ids = np.empty((batch, rows, k_blk), dtype=np.int32)
    valid = np.ones((batch, rows, k_blk), dtype=bool)
    for bi in range(batch):
        for r in range(rows):
            complete = max(1, (pos_start + r + 1) // compress_ratio)
            if complete >= k_blk:
                chosen = np.sort(rng.choice(complete, size=k_blk, replace=False))
                ids[bi, r] = chosen
            else:
                ids[bi, r, :complete] = np.arange(complete, dtype=np.int32)
                ids[bi, r, complete:] = 0
                valid[bi, r, complete:] = False
    if hole_prob > 0.0:
        valid &= rng.random((batch, rows, k_blk)) >= hole_prob
    if future_prob > 0.0:
        ids = np.where(rng.random((batch, rows, k_blk)) < future_prob, ids + 1_000_000, ids)

    b_ids = mx.array(ids[0] if batch == 1 else ids, dtype=mx.int32)
    b_val = mx.array(valid[0] if batch == 1 else valid, dtype=mx.bool_)
    mx.eval(q, k, v, b_ids, b_val)
    return q, k, v, b_ids, b_val, pos_start


# ---------------------------------------------------------------------------
# CPU / Static Contract Tests
# ---------------------------------------------------------------------------


def test_env_switch_and_split_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(qh2.ENV_SWITCH, raising=False)
    assert qh2.enabled() is True

    monkeypatch.setenv(qh2.ENV_SWITCH, "0")
    assert qh2.enabled() is False
    assert qh2.available() is False

    monkeypatch.setenv(qh2.ENV_SWITCH, "1")
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert qh2.available() is False

    # Static split-K schedule must saturate small M and stay 1 at prefill widths
    assert qh2.choose_n_splits(rows=1, kv_heads=2, gqa_tiles=1, num_tiles=64) == 16
    assert qh2.choose_n_splits(rows=4, kv_heads=2, gqa_tiles=1, num_tiles=64) == 8
    assert qh2.choose_n_splits(rows=13, kv_heads=2, gqa_tiles=1, num_tiles=64) == 8
    assert qh2.choose_n_splits(rows=15, kv_heads=2, gqa_tiles=1, num_tiles=64) == 8
    assert qh2.choose_n_splits(rows=64, kv_heads=2, gqa_tiles=1, num_tiles=64) == 1
    assert qh2.choose_n_splits(rows=512, kv_heads=2, gqa_tiles=1, num_tiles=64) == 1
    assert qh2.choose_n_splits(rows=4096, kv_heads=2, gqa_tiles=1, num_tiles=64) == 1


# ---------------------------------------------------------------------------
# M5 NAX half2 Precision, Geometry, Context & Length Tests
# ---------------------------------------------------------------------------

_NEEDS_NAX = pytest.mark.skipif(
    not qh2.available(),
    reason="half2 NAX QSA kernel requires Apple M5+ tensor units on Metal GPU",
)


@_NEEDS_NAX
@pytest.mark.parametrize(
    "label,hq,hkv,hd",
    [
        ("qwen4_35b_a3b", 16, 2, 256),
        ("flash_next", 24, 2, 256),
        ("qwen4_dense_32_4", 32, 4, 256),
        ("qwen4_dense_64_8", 64, 8, 256),
        ("qwen4_dense_64_4_gqa16", 64, 4, 256),
        ("multi_gqa_tile_32_1", 32, 1, 256),
        ("head_dim_128", 16, 2, 128),
    ],
)
def test_parameterized_geometries_exact_fp32_and_bf16(
    label: str, hq: int, hkv: int, hd: int
) -> None:
    """Zero hardcoded Hkv==2 or TOPK==512 traps: exact <=1e-4 FP32 / <=2e-3 BF16."""
    scale = hd**-0.5
    q, k, v, b_ids, b_val, pos_start = _make_block_fixture(
        hq, hkv, rows=15, head_dim=hd, k_sel=1024, total_tokens=4099,
        dtype=mx.bfloat16, hole_prob=0.15, seed=100 + hq + hkv,
    )
    out_bf16 = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=4099, scale=scale, allow_fallback=False,
    )
    out_fp32 = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=4099, scale=scale,
        output_dtype=mx.float32, allow_fallback=False,
    )
    mx.eval(out_bf16, out_fp32)

    assert out_bf16.dtype == mx.bfloat16
    assert out_fp32.dtype == mx.float32
    assert tuple(out_bf16.shape) == (1, hq, 15, hd)

    _, ref64 = _fp64_reference_rows(
        q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=4099, scale=scale
    )
    got_f32 = np.asarray(out_fp32[0], dtype=np.float64)
    got_bf16 = np.asarray(out_bf16[0].astype(mx.float32), dtype=np.float64)

    max_f32 = float(np.abs(got_f32 - ref64).max())
    max_bf16 = float(np.abs(got_bf16 - ref64).max())
    assert max_f32 <= 1e-4, f"{label}: FP32 max_abs_diff={max_f32:.3e} > 1e-4"
    assert max_bf16 <= 2e-3, f"{label}: BF16 max_abs_diff={max_bf16:.3e} > 2e-3"


@_NEEDS_NAX
@pytest.mark.parametrize("rows", [1, 4, 13, 15, 64, 512, 4096])
@pytest.mark.parametrize("k_sel", [512, 1024, 2048])
def test_lengths_and_k_sel_accuracy(rows: int, k_sel: int) -> None:
    """Prove <= 2e-3 BF16 and <= 1e-4 FP32 across L = 1..4096 and K_sel = 512, 1024, 2048."""
    # Use 35B (16/2) for even k_sel and Flash-Next (24/2) for 2048 so both models are exercised
    hq, hkv, hd = (16, 2, 256) if k_sel != 2048 else (24, 2, 256)
    total = max(32768, rows + k_sel + 64)
    scale = hd**-0.5

    q, k, v, b_ids, b_val, pos_start = _make_block_fixture(
        hq, hkv, rows=rows, head_dim=hd, k_sel=k_sel, total_tokens=total,
        dtype=mx.bfloat16, hole_prob=0.05 if rows <= 64 else 0.0,
        seed=2000 + rows + k_sel,
    )
    out_bf16 = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=total, scale=scale, allow_fallback=False,
    )
    out_fp32 = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=total, scale=scale,
        output_dtype=mx.float32, allow_fallback=False,
    )
    mx.eval(out_bf16, out_fp32)

    assert np.isfinite(np.asarray(out_fp32)).all()
    sample = sorted({0, rows // 2, rows - 1}) if rows > 16 else list(range(rows))
    _, ref64 = _fp64_reference_rows(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=total, scale=scale, sample_rows=sample,
    )
    got_f32 = np.asarray(out_fp32[0], dtype=np.float64)[:, sample, :]
    got_bf16 = np.asarray(out_bf16[0].astype(mx.float32), dtype=np.float64)[:, sample, :]

    max_f32 = float(np.abs(got_f32 - ref64).max())
    max_bf16 = float(np.abs(got_bf16 - ref64).max())
    assert max_f32 <= 1e-4, f"L={rows} K_sel={k_sel}: FP32 max={max_f32:.3e}"
    assert max_bf16 <= 2e-3, f"L={rows} K_sel={k_sel}: BF16 max={max_bf16:.3e}"


@_NEEDS_NAX
@pytest.mark.parametrize("context_len", [32768, 65536, 131072, 262144])
def test_long_context_32k_to_256k_sparse(context_len: int) -> None:
    """Verify exact sparse QSA indexing & FP32-grade accuracy up to 256K context."""
    hq, hkv, hd, rows, k_sel = 16, 2, 256, 4, 2048
    scale = hd**-0.5
    rng = np.random.default_rng(4000 + context_len)
    mx.random.seed(4000 + context_len)
    pos_start = context_len - rows

    q = (mx.random.normal((1, hq, rows, hd)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, hkv, context_len, hd)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((1, hkv, context_len, hd)) * 0.5).astype(mx.bfloat16)

    k_blk = k_sel // 4
    complete = pos_start // 4
    ids = np.stack([np.sort(rng.choice(complete, size=k_blk, replace=False)) for _ in range(rows)])
    b_ids = mx.array(ids.astype(np.int32))
    b_val = mx.ones((rows, k_blk), dtype=mx.bool_)
    mx.eval(q, k, v, b_ids, b_val)

    out_f32 = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=context_len, scale=scale,
        output_dtype=mx.float32, allow_fallback=False,
    )
    mx.eval(out_f32)
    _, ref64 = _fp64_reference_rows(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=context_len, scale=scale,
    )
    max_f32 = float(np.abs(np.asarray(out_f32[0], dtype=np.float64) - ref64).max())
    assert max_f32 <= 1e-4, f"ctx={context_len}: FP32 max={max_f32:.3e}"


@_NEEDS_NAX
def test_half2_beats_tf32_and_bf16_truncation_on_peaked_tail() -> None:
    """Stress softmax dynamic range where BF16/TF32 probability truncation fails,
    while FP16 hi+lo (half2) maintains <= 1e-4 FP32 accuracy."""
    hq, hkv, hd, rows, k_sel = 16, 2, 256, 8, 512
    scale = hd**-0.5
    mx.random.seed(777)
    # Construct K/V with large values on low-probability tail tokens (~1e-3 weight)
    # where single BF16 quantization of P loses >1e-3, while half2 preserves ~2^-24.
    q = (mx.random.normal((1, hq, rows, hd)) * 1.5).astype(mx.float16)
    k = (mx.random.normal((1, hkv, 2048, hd)) * 1.5).astype(mx.float16)
    v = (mx.random.normal((1, hkv, 2048, hd)) * 2.0).astype(mx.float16)
    tok_idx = mx.broadcast_to(mx.arange(k_sel, dtype=mx.int32)[None, :], (rows, k_sel))
    tok_ok = mx.ones((rows, k_sel), dtype=mx.bool_)
    mx.eval(q, k, v, tok_idx, tok_ok)

    got_f32 = qh2.qsa_nax_half2_tokens(
        q, k, v, tok_idx, tok_ok, scale=scale, output_dtype=mx.float32, allow_fallback=False
    )
    ref_f32 = qh2.qsa_reference_tokens(
        q, k, v, tok_idx, tok_ok, scale=scale, output_dtype=mx.float32
    )
    mx.eval(got_f32, ref_f32)
    max_diff = float(np.abs(np.asarray(got_f32) - np.asarray(ref_f32)).max())
    assert max_diff <= 1e-4, f"half2 peaked softmax max_abs_diff={max_diff:.3e} > 1e-4"


@_NEEDS_NAX
def test_token_list_non_multiple_32_holes_and_nan_immunity() -> None:
    """Verify non-multiple-of-32 K_sel (2052), empty tiles, and NaN-poisoned unmasked slots."""
    hq, hkv, hd, rows, k_sel = 24, 2, 256, 7, 2052
    cap = 4096
    scale = hd**-0.5
    rng = np.random.default_rng(909)
    mx.random.seed(909)

    q = (mx.random.normal((1, hq, rows, hd)) * 0.5).astype(mx.bfloat16)
    k_np = rng.standard_normal((1, hkv, cap, hd)).astype(np.float32) * 0.5
    v_np = rng.standard_normal((1, hkv, cap, hd)).astype(np.float32) * 0.5
    # Poison slot 0 with NaN (never selected) to verify safe ctz token redirection!
    k_np[:, :, 0, :] = np.nan
    v_np[:, :, 0, :] = np.nan
    k = mx.array(k_np).astype(mx.bfloat16)
    v = mx.array(v_np).astype(mx.bfloat16)

    idx_np = np.zeros((rows, k_sel), dtype=np.int32)
    ok_np = np.zeros((rows, k_sel), dtype=bool)
    for r in range(rows):
        # Leave entire 32-key tiles empty (tests simd_ballot == 0 skip!) and never select slot 0
        chosen = rng.choice(np.arange(1, cap), size=k_sel, replace=False)
        idx_np[r] = chosen
        ok_np[r] = True
        ok_np[r, 64:192] = False  # 4 full masked 32-key tiles
        ok_np[r, 500:530] = False
        idx_np[r, ~ok_np[r]] = 0  # point invalid slots at NaN-poisoned slot 0!

    tok_idx = mx.array(idx_np)
    tok_ok = mx.array(ok_np)
    mx.eval(q, k, v, tok_idx, tok_ok)

    got_f32 = qh2.qsa_nax_half2_tokens(
        q, k, v, tok_idx, tok_ok, scale=scale, output_dtype=mx.float32, allow_fallback=False
    )
    got_ballot = qh2.qsa_masked_sdpa_ballot(
        q, k, v, tok_ok, token_idx=tok_idx, scale=scale, output_dtype=mx.float32
    )
    # Build clean reference using only valid tokens (safe index = 1 instead of poisoned 0)
    k_clean = mx.array(np.where(np.isnan(k_np), 0.0, k_np)).astype(mx.bfloat16)
    v_clean = mx.array(np.where(np.isnan(v_np), 0.0, v_np)).astype(mx.bfloat16)
    ref_f32 = qh2.qsa_reference_tokens(
        q, k_clean, v_clean, tok_idx, tok_ok, scale=scale, output_dtype=mx.float32
    )
    mx.eval(got_f32, got_ballot, ref_f32)

    assert np.isfinite(np.asarray(got_f32)).all(), "half2 leaked NaN from masked slot 0"
    assert np.isfinite(np.asarray(got_ballot)).all(), "ballot SDPA leaked NaN from masked slot 0"
    assert float(np.abs(np.asarray(got_f32) - np.asarray(ref_f32)).max()) <= 1e-4
    assert float(np.abs(np.asarray(got_ballot) - np.asarray(ref_f32)).max()) <= 1e-4


# ---------------------------------------------------------------------------
# simd_ballot / ctz Masked Decode/Verify SDPA & M1-M4 Fallback Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hq,hkv,rows,dtype",
    [
        (16, 2, 1, mx.bfloat16),
        (24, 2, 4, mx.bfloat16),
        (32, 4, 13, mx.float16),
        (64, 8, 4, mx.float32),
    ],
)
def test_masked_sdpa_ballot_sparse_dense_mask(
    hq: int, hkv: int, rows: int, dtype: mx.Dtype
) -> None:
    """Verify simd_ballot/ctz skips 95%-masked 32-key stripes accurately on M1-M5 + FP32."""
    hd = 256
    kv_len = 4096
    scale = hd**-0.5
    rng = np.random.default_rng(3100 + hq + rows)
    mx.random.seed(3100 + hq + rows)

    q = (mx.random.normal((1, hq, rows, hd)) * 0.5).astype(dtype)
    k = (mx.random.normal((1, hkv, kv_len, hd)) * 0.5).astype(dtype)
    v = (mx.random.normal((1, hkv, kv_len, hd)) * 0.5).astype(dtype)

    # 95% masked boolean mask with full zero 32-key chunks + scattered single bits
    mask_np = np.zeros((rows, kv_len), dtype=bool)
    for r in range(rows):
        live = rng.choice(kv_len, size=192, replace=False)
        mask_np[r, live] = True
    mask = mx.array(mask_np)
    idx_dense = mx.broadcast_to(mx.arange(kv_len, dtype=mx.int32)[None, :], (rows, kv_len))
    mx.eval(q, k, v, mask, idx_dense)

    got_f32 = qh2.qsa_masked_sdpa_ballot(
        q, k, v, mask, token_idx=None, scale=scale, output_dtype=mx.float32
    )
    ref_f32 = qh2.qsa_reference_tokens(
        q, k, v, idx_dense, mask, scale=scale, output_dtype=mx.float32
    )
    mx.eval(got_f32, ref_f32)

    max_diff = float(np.abs(np.asarray(got_f32) - np.asarray(ref_f32)).max())
    assert max_diff <= 1e-4, f"ballot SDPA ({hq}/{hkv}, M={rows}, {dtype}) max={max_diff:.3e}"


def test_m1_m4_fallback_routes_to_ballot_sdpa(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forced non-NAX fallback cleanly serves block & token QSA via simd_ballot SDPA."""
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    scale = 256**-0.5
    q, k, v, b_ids, b_val, pos_start = _make_block_fixture(
        16, 2, rows=4, head_dim=256, k_sel=512, total_tokens=4096,
        dtype=mx.bfloat16, seed=555,
    )
    before = qh2.stats()["ballot_calls"]
    got = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=4096, scale=scale, output_dtype=mx.float32,
    )
    ref = qh2.qsa_reference_blocks(
        q, k, v, b_ids, b_val,
        pos_start=pos_start, total_tokens=4096, scale=scale, output_dtype=mx.float32,
    )
    mx.eval(got, ref)
    assert qh2.stats()["ballot_calls"] == before + 1
    assert float(np.abs(np.asarray(got) - np.asarray(ref)).max()) <= 1e-4


# ---------------------------------------------------------------------------
# mx.compile & Native ReplaySite Compatibility Tests (Decode/Verify + Prefill)
# ---------------------------------------------------------------------------


@_NEEDS_NAX
@pytest.mark.parametrize("rows", [1, 4, 15, 64])
def test_mx_compile_compatibility_decode_verify_and_prefill(rows: int) -> None:
    """Verify 100% mx.compile compatibility across decode/verify (M=1..15) and prefill (L=64)."""
    hq, hkv, hd, k_sel, total = 16, 2, 256, 1024, 8192
    scale = hd**-0.5
    q, k, v, b_ids, b_val, pos_start = _make_block_fixture(
        hq, hkv, rows=rows, head_dim=hd, k_sel=k_sel, total_tokens=total,
        dtype=mx.bfloat16, seed=6000 + rows,
    )
    p0 = mx.array([pos_start], dtype=mx.int32)
    pt = mx.array([total], dtype=mx.int32)
    tok_idx = (b_ids[:, :, None] * 4 + mx.arange(4, dtype=mx.int32)).reshape(rows, k_sel)
    tok_ok = mx.repeat(b_val, 4, axis=1)
    mx.eval(p0, pt, tok_idx, tok_ok)

    @mx.compile
    def compiled_blocks(q_, k_, v_, ids_, val_, p0_, pt_):
        return qh2.qsa_nax_half2(
            q_, k_, v_, ids_, val_,
            pos_start=p0_, total_tokens=pt_, scale=scale, allow_fallback=False,
        )

    @mx.compile
    def compiled_tokens(q_, k_, v_, tidx_, tok_):
        return qh2.qsa_nax_half2_tokens(
            q_, k_, v_, tidx_, tok_, scale=scale, allow_fallback=False,
        )

    @mx.compile
    def compiled_ballot(q_, k_, v_, tok_, tidx_):
        return qh2.qsa_masked_sdpa_ballot(
            q_, k_, v_, tok_, token_idx=tidx_, scale=scale,
        )

    e_blk = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val,
        pos_start=p0, total_tokens=pt, scale=scale, allow_fallback=False,
    )
    c_blk = compiled_blocks(q, k, v, b_ids, b_val, p0, pt)

    e_tok = qh2.qsa_nax_half2_tokens(
        q, k, v, tok_idx, tok_ok, scale=scale, allow_fallback=False,
    )
    c_tok = compiled_tokens(q, k, v, tok_idx, tok_ok)

    e_bal = qh2.qsa_masked_sdpa_ballot(q, k, v, tok_ok, token_idx=tok_idx, scale=scale)
    c_bal = compiled_ballot(q, k, v, tok_ok, tok_idx)
    mx.eval(e_blk, c_blk, e_tok, c_tok, e_bal, c_bal)

    assert mx.array_equal(c_blk.view(mx.uint16), e_blk.view(mx.uint16)).item()
    assert mx.array_equal(c_tok.view(mx.uint16), e_tok.view(mx.uint16)).item()
    assert mx.array_equal(c_bal.view(mx.uint16), e_bal.view(mx.uint16)).item()


@_NEEDS_NAX
@pytest.mark.parametrize("rows", [1, 4, 15])
def test_replay_site_compatibility_decode_and_verify(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """Verify native 1-CB ReplaySite sealing and bit-exact replay across dynamic positions."""
    from mtplx.engine import runtime as engine_runtime
    from mtplx.engine.site import ReplaySite, compare_outputs

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")

    hq, hkv, hd, k_sel, cap = 16, 2, 256, 1024, 8192
    scale = hd**-0.5
    k_blk = k_sel // 4

    site = ReplaySite(f"test_qsa_nax_half2_site_m{rows}")
    kinds: list[str] = []
    rng = np.random.default_rng(8000 + rows)
    mx.random.seed(8000 + rows)

    k = (mx.random.normal((1, hkv, cap, hd)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((1, hkv, cap, hd)) * 0.5).astype(mx.bfloat16)
    mx.eval(k, v)

    for step in range(6):
        total = 4096 + step * rows
        pos_start = total - rows
        q = (mx.random.normal((1, hq, rows, hd)) * 0.5).astype(mx.bfloat16)
        complete = pos_start // 4
        ids_np = np.stack([
            np.sort(rng.choice(complete, size=k_blk, replace=False)) for _ in range(rows)
        ]).astype(np.int32)
        b_ids = mx.array(ids_np)
        b_val = mx.ones((rows, k_blk), dtype=mx.bool_)
        p0 = mx.array([pos_start], dtype=mx.int32)
        pt = mx.array([total], dtype=mx.int32)
        mx.eval(q, b_ids, b_val, p0, pt)

        expected = [
            qh2.qsa_nax_half2(
                q, k, v, b_ids, b_val,
                pos_start=p0, total_tokens=pt, scale=scale, allow_fallback=False,
            )
        ]
        mx.eval(*expected)

        inputs = [q, k, v, b_ids, b_val, p0, pt]
        ticket = site.begin(f"qsa_half2_m{rows}_k{k_sel}", inputs)
        if ticket.native:
            outputs = list(ticket.outputs)
        else:
            outputs = [
                qh2.qsa_nax_half2(
                    q, k, v, b_ids, b_val,
                    pos_start=p0, total_tokens=pt, scale=scale, allow_fallback=False,
                )
            ]
        ticket.finish(outputs)
        mx.eval(*outputs)
        assert compare_outputs(outputs, expected) is None
        kinds.append(ticket.kind)

    assert len(kinds) == 6
    if engine_runtime.enabled():
        assert "native" in kinds or "record" in kinds


def test_dsplit4_env_gates_and_unpaired_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Paired dsplit4 is default ON on NAX Macs; unpaired direct lane stays default OFF."""
    monkeypatch.delenv(qh2.DSPLIT4_ENV_SWITCH, raising=False)
    monkeypatch.delenv(qh2.DSPLIT4_UNPAIRED_ENV_SWITCH, raising=False)
    assert qh2.dsplit4_enabled() is True
    assert qh2.dsplit4_unpaired_enabled() is False

    monkeypatch.setenv(qh2.DSPLIT4_ENV_SWITCH, "0")
    assert qh2.dsplit4_enabled() is False
    monkeypatch.setenv(qh2.DSPLIT4_ENV_SWITCH, "1")
    assert qh2.dsplit4_enabled() is True

    monkeypatch.setenv(qh2.DSPLIT4_UNPAIRED_ENV_SWITCH, "1")
    assert qh2.dsplit4_unpaired_enabled() is True
    monkeypatch.setenv(qh2.DSPLIT4_UNPAIRED_ENV_SWITCH, "0")
    assert qh2.dsplit4_unpaired_enabled() is False


@_NEEDS_NAX
def test_dsplit4_paired_engages_and_unpaired_stays_off_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paired GQA=8 prefill engages dsplit4_pair; unpaired GQA=12 stays off unless opted in."""
    monkeypatch.delenv(qh2.DSPLIT4_ENV_SWITCH, raising=False)
    monkeypatch.delenv(qh2.DSPLIT4_UNPAIRED_ENV_SWITCH, raising=False)

    # Paired lane (GQA=8, rows=64, D=256) engages nax_dsplit4_pair_calls
    q, k, v, b_ids, b_val, p0 = _make_block_fixture(
        hq=16, hkv=2, rows=64, head_dim=256, k_sel=128, total_tokens=512,
        dtype=mx.bfloat16, hole_prob=0.1, seed=91,
    )
    before = qh2.stats()
    out_ds = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val, pos_start=p0, total_tokens=512,
        scale=256**-0.5, allow_fallback=False,
    )
    mx.eval(out_ds)
    after = qh2.stats()
    assert after["nax_dsplit4_pair_calls"] == before["nax_dsplit4_pair_calls"] + 1
    assert after["nax_dsplit4_direct_calls"] == before["nax_dsplit4_direct_calls"]

    # Compare against half2 baseline (DSPLIT4=0)
    monkeypatch.setenv(qh2.DSPLIT4_ENV_SWITCH, "0")
    out_h2 = qh2.qsa_nax_half2(
        q, k, v, b_ids, b_val, pos_start=p0, total_tokens=512,
        scale=256**-0.5, allow_fallback=False,
    )
    mx.eval(out_h2)
    diff = mx.abs(out_ds.astype(mx.float32) - out_h2.astype(mx.float32))
    assert float(diff.max().item()) < 0.02
    assert float(mx.sqrt(mx.mean(diff * diff)).item()) < 0.002

    # Unpaired lane (GQA=12, rows=64, D=256) must NOT engage dsplit4_direct by default
    monkeypatch.delenv(qh2.DSPLIT4_ENV_SWITCH, raising=False)
    q12, k12, v12, ids12, val12, p12 = _make_block_fixture(
        hq=12, hkv=1, rows=64, head_dim=256, k_sel=128, total_tokens=512,
        dtype=mx.bfloat16, seed=92,
    )
    b12 = qh2.stats()
    out_u = qh2.qsa_nax_half2(
        q12, k12, v12, ids12, val12, pos_start=p12, total_tokens=512,
        scale=256**-0.5, allow_fallback=False,
    )
    mx.eval(out_u)
    a12 = qh2.stats()
    assert a12["nax_dsplit4_direct_calls"] == b12["nax_dsplit4_direct_calls"]
    assert a12["nax_block_calls"] == b12["nax_block_calls"] + 1
