# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Synthetic tiny-tensor unit tests for V3 prefill accelerations.

Covers:
1. Paired-query NAX QSA prefill (``QSA_H2_PAIR=1`` for ``GQA <= 8``, BF16 & FP16)
   with overlapping, disjoint, hole-punctured, causal-tail-straddling, and odd-row
   selections plus ``qwen4_exp.Attention`` default-ON wiring.
2. Fused PLE prefill norm+conv tail (``PLELayer.__call__``, ``S > 16``, BF16 & FP16)
   across ``S = 32 / 256 / 512`` and multi-chunk ``conv_state`` continuity.
3. Single-pass fused GDN ``RMSNorm + Sigmoid/SiLU Gate`` (``rms_norm_gated``,
   ``threadgroup=(32, 2, 1)`` for ``rows >= 32`` and ``(32, 1, 1)`` otherwise,
   BF16 & FP16) wired into ``SigmoidRMSNormGated`` and ``SiLURMSNormGated``.
4. Ultra-long context (``>= 128K``) QSA MTP auto-windowing to ``8192`` tokens and
   V3 scheduler M5 Max ``4096`` prefill chunk (with smaller RAM/chip tiers safe).
5. BF16 ``a3b_whole_moe`` stage-1 finalizer WAR barrier coverage.

All Metal tensors stay strictly below 10 MB so these tests run safely alongside
other GPU workloads.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx.attention_context import attention_phase
from mtplx.backends import family_settings as fs
from mtplx.batching.v3_scheduler import (
    V3SchedulerConfig,
    device_work_profile_for_chip,
)
from mtplx import generation
from mtplx.kernels import a3b_whole_moe as a3b_kernels
from mtplx.kernels import gdn_gated_norm as gn
from mtplx.kernels import qsa_nax_half2 as qh2
from mtplx.models import qwen4_exp


_NEEDS_NAX = pytest.mark.skipif(
    not qh2.available(),
    reason="paired NAX QSA kernel requires Apple M5+ tensor units on Metal GPU",
)
_NEEDS_METAL = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device() == mx.gpu),
    reason="requires Metal GPU",
)


# ---------------------------------------------------------------------------
# 1. Paired-Query NAX QSA Prefill (GQA <= 8, BF16 & FP16)
# ---------------------------------------------------------------------------


def _build_qsa_case(
    *,
    hq: int,
    hkv: int,
    rows: int,
    head_dim: int,
    k_blk: int,
    total_tokens: int,
    dtype: mx.Dtype,
    pattern: str,
    seed: int,
    compress_ratio: int = 4,
):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    pos_start = total_tokens - rows
    cap = total_tokens + 5

    q = (mx.random.normal((1, hq, rows, head_dim)) * 0.5).astype(dtype)
    k = (mx.random.normal((1, hkv, cap, head_dim)) * 0.5).astype(dtype)
    v = (mx.random.normal((1, hkv, cap, head_dim)) * 0.5).astype(dtype)

    ids = np.zeros((rows, k_blk), dtype=np.int32)
    val = np.ones((rows, k_blk), dtype=bool)
    for r in range(rows):
        comp = (pos_start + r + 1) // compress_ratio
        if pattern == "overlap":
            if r % 2 == 0:
                chosen = np.sort(rng.choice(comp, size=k_blk, replace=False))
                ids[r] = chosen
            else:
                # 75% shared blocks + 25% distinct blocks.
                shared = ids[r - 1, : (3 * k_blk) // 4]
                remain = np.setdiff1d(np.arange(comp, dtype=np.int32), shared)
                extra = rng.choice(remain, size=k_blk - shared.size, replace=False)
                ids[r] = np.sort(np.concatenate([shared, extra]))
        elif pattern == "disjoint":
            pool = np.arange(0, comp, 2, dtype=np.int32) if (r % 2 == 0) else np.arange(1, comp, 2, dtype=np.int32)
            ids[r] = np.sort(rng.choice(pool, size=k_blk, replace=False))
        elif pattern == "holes":
            ids[r] = np.sort(rng.choice(comp, size=k_blk, replace=False))
            val[r] = rng.random(k_blk) >= 0.35
            ids[r, ~val[r]] = 0
        elif pattern == "odd_k_and_tail":
            ids[r] = np.sort(rng.choice(comp, size=k_blk, replace=False))
            # Leave one row in a pair completely empty to verify zero-mask safety.
            if r == 2:
                val[r] = False
                ids[r] = 0
        else:
            ids[r] = np.sort(rng.choice(comp, size=k_blk, replace=False))

    b_ids = mx.array(ids, dtype=mx.int32)
    b_val = mx.array(val, dtype=mx.bool_)
    mx.eval(q, k, v, b_ids, b_val)
    return q, k, v, b_ids, b_val, pos_start


@_NEEDS_NAX
@pytest.mark.parametrize("dtype,tol", [(mx.bfloat16, 1e-2), (mx.float16, 2e-3)])
@pytest.mark.parametrize(
    "pattern,rows,k_blk,total_tokens",
    [
        ("overlap", 32, 32, 515),
        ("disjoint", 32, 24, 515),
        ("holes", 33, 29, 514),
        ("odd_k_and_tail", 35, 19, 513),
    ],
)
def test_paired_qsa_nax_half2_parity_bf16_and_fp16(
    dtype: mx.Dtype,
    tol: float,
    pattern: str,
    rows: int,
    k_blk: int,
    total_tokens: int,
) -> None:
    """Paired-query NAX QSA prefill matches single-query and FP32 ref across BF16 & FP16."""
    hq, hkv, hd = 16, 2, 256
    scale = hd**-0.5
    q, k, v, b_ids, b_val, pos_start = _build_qsa_case(
        hq=hq,
        hkv=hkv,
        rows=rows,
        head_dim=hd,
        k_blk=k_blk,
        total_tokens=total_tokens,
        dtype=dtype,
        pattern=pattern,
        seed=100 + rows + k_blk,
    )

    before = qh2.stats()["nax_paired_calls"]
    out_paired = qh2.qsa_nax_half2(
        q,
        k,
        v,
        b_ids,
        b_val,
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        allow_fallback=False,
    )
    after = qh2.stats()["nax_paired_calls"]
    assert after == before + 1, "expected paired NAX path to engage automatically"

    out_single = qh2.qsa_nax_half2(
        q,
        k,
        v,
        b_ids,
        b_val,
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        paired=False,
        allow_fallback=False,
    )
    ref = qh2.qsa_reference_blocks(
        q,
        k,
        v,
        b_ids,
        b_val,
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        output_dtype=mx.float32,
    )
    mx.eval(out_paired, out_single, ref)

    assert out_paired.dtype == dtype
    assert tuple(out_paired.shape) == (1, hq, rows, hd)
    got_f32 = np.asarray(out_paired.astype(mx.float32))
    single_f32 = np.asarray(out_single.astype(mx.float32))
    ref_f32 = np.asarray(ref)

    assert np.isfinite(got_f32).all()
    assert float(np.abs(got_f32 - single_f32).max()) <= tol
    assert float(np.abs(got_f32 - ref_f32).max()) <= tol


@_NEEDS_NAX
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_paired_qsa_nax_odd_small_rows_and_mx_compile(dtype: mx.Dtype) -> None:
    """Explicit paired=True handles odd rows (e.g. rows=5) and compiles cleanly."""
    hq, hkv, hd, rows, total = 16, 2, 256, 5, 258
    scale = hd**-0.5
    q, k, v, b_ids, b_val, pos_start = _build_qsa_case(
        hq=hq,
        hkv=hkv,
        rows=rows,
        head_dim=hd,
        k_blk=17,
        total_tokens=total,
        dtype=dtype,
        pattern="disjoint",
        seed=701,
    )
    p0 = mx.array([pos_start], dtype=mx.int32)
    pt = mx.array([total], dtype=mx.int32)

    @mx.compile
    def _compiled(q_, k_, v_, ids_, val_, p0_, pt_):
        return qh2.qsa_nax_half2(
            q_,
            k_,
            v_,
            ids_,
            val_,
            pos_start=p0_,
            total_tokens=pt_,
            scale=scale,
            paired=True,
            allow_fallback=False,
        )

    eager = qh2.qsa_nax_half2(
        q,
        k,
        v,
        b_ids,
        b_val,
        pos_start=p0,
        total_tokens=pt,
        scale=scale,
        paired=True,
        allow_fallback=False,
    )
    compiled = _compiled(q, k, v, b_ids, b_val, p0, pt)
    single = qh2.qsa_nax_half2(
        q,
        k,
        v,
        b_ids,
        b_val,
        pos_start=p0,
        total_tokens=pt,
        scale=scale,
        paired=False,
        allow_fallback=False,
    )
    mx.eval(eager, compiled, single)

    assert mx.array_equal(compiled.view(mx.uint16), eager.view(mx.uint16)).item()
    tol = 1e-2 if dtype == mx.bfloat16 else 2e-3
    assert (
        float(np.abs(np.asarray(eager.astype(mx.float32)) - np.asarray(single.astype(mx.float32))).max())
        <= tol
    )


@_NEEDS_NAX
def test_gqa_gt_8_stays_unpaired() -> None:
    """GQA=12 (24/2) never routes to paired mode and preserves exact output."""
    hq, hkv, hd, rows, total = 24, 2, 256, 32, 512
    scale = hd**-0.5
    q, k, v, b_ids, b_val, pos_start = _build_qsa_case(
        hq=hq,
        hkv=hkv,
        rows=rows,
        head_dim=hd,
        k_blk=16,
        total_tokens=total,
        dtype=mx.bfloat16,
        pattern="overlap",
        seed=808,
    )
    before = qh2.stats()["nax_paired_calls"]
    out = qh2.qsa_nax_half2(
        q,
        k,
        v,
        b_ids,
        b_val,
        pos_start=pos_start,
        total_tokens=total,
        scale=scale,
        allow_fallback=False,
    )
    ref = qh2.qsa_reference_blocks(
        q,
        k,
        v,
        b_ids,
        b_val,
        pos_start=pos_start,
        total_tokens=total,
        scale=scale,
        output_dtype=mx.float32,
    )
    mx.eval(out, ref)
    assert qh2.stats()["nax_paired_calls"] == before
    assert float(np.abs(np.asarray(out.astype(mx.float32)) - np.asarray(ref)).max()) <= 2e-3


@_NEEDS_NAX
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_qwen4_attention_prefill_uses_paired_nax_on_by_default(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype
) -> None:
    """Qwen4-35B-A3B Attention (Hq=16, Hkv=2, D=256) prefill automatically uses paired NAX."""
    monkeypatch.delenv(qh2.ENV_SWITCH, raising=False)
    monkeypatch.delenv(qh2.PAIR_ENV_SWITCH, raising=False)
    monkeypatch.setattr(qwen4_exp, "_qsa_prefill_flash_attention_enabled", lambda s, t: True)

    args = qwen4_exp.TextArgs(
        model_type="qwen4_moe_text",
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=64,
        indexer_budget=64,
        indexer_compress_ratio=4,
        layer_types=["indexed_attention"],
    )
    mx.random.seed(909)
    attn = qwen4_exp.Attention(args)
    attn.set_dtype(dtype)
    attn.eval()
    mx.eval(attn.parameters())

    rows = 32
    history = 256
    total = history + rows
    cache = qwen4_exp.QSACache(compress_ratio=4)
    k_hist = (mx.random.normal((1, 2, history, 256)) * 0.25).astype(dtype)
    v_hist = (mx.random.normal((1, 2, history, 256)) * 0.25).astype(dtype)
    cache.kv.update_and_fetch(k_hist, v_hist)
    mx.eval(cache.kv.keys, cache.kv.values)

    rng = np.random.default_rng(909)
    k_blk = 16
    ids = np.stack([np.sort(rng.choice((history + r + 1) // 4, size=k_blk, replace=False)) for r in range(rows)])
    block_ids = mx.array(ids, dtype=mx.int32)
    block_valid = mx.ones((rows, k_blk), dtype=mx.bool_)

    # Stub indexer call to return the flash_prefill tuple directly (avoids large history setup).
    monkeypatch.setattr(
        attn.indexer,
        "_call_rows",
        lambda hidden_, pos_start_, cache_, qk_rows_, *, decode: ("flash_prefill", block_ids, block_valid),
    )

    x = (mx.random.normal((1, rows, 256)) * 0.25).astype(dtype)
    mx.eval(x, block_ids, block_valid)

    before = qh2.stats()["nax_paired_calls"]
    with attention_phase("prefill"):
        y = attn(x, cache)
    mx.eval(y)
    assert qh2.stats()["nax_paired_calls"] == before + 1
    assert y.dtype == dtype and tuple(y.shape) == (1, rows, 256)
    assert np.isfinite(np.asarray(y.astype(mx.float32))).all()


# ---------------------------------------------------------------------------
# 2. Fused Prefill PLE Norm+Conv Tail (PLELayer.__call__, S > 16)
# ---------------------------------------------------------------------------


def _make_tiny_ple_layer(dtype: mx.Dtype, *, hidden_size: int = 128, hc_count: int = 4) -> qwen4_exp.PLELayer:
    mx.random.seed(123)
    args = qwen4_exp.TextArgs(
        model_type="qwen4_moe_text",
        hidden_size=hidden_size,
        num_hidden_layers=2,
        hc_count=hc_count,
        ple_embed_dim=hidden_size,
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        vocab_size=256,
    )
    layer = qwen4_exp.PLELayer(args, ple_index=0)
    # NGramTable initializes its embedding weight to zeros; seed nonzero values
    # so the PLE prefill parity tests exercise real nonzero activations and
    # conv_state rather than identically-zero tensors.
    layer.ple_embedding.ngram_embedding.weight = (
        mx.random.normal(layer.ple_embedding.ngram_embedding.weight.shape) * 0.25
    ).astype(dtype)
    layer.conv_weight = (mx.random.normal(layer.conv_weight.shape) * 0.25).astype(dtype)
    layer.norm_key.weight = (1.0 + 0.1 * mx.random.normal(layer.norm_key.weight.shape)).astype(dtype)
    layer.norm_query.weight = (1.0 + 0.1 * mx.random.normal(layer.norm_query.weight.shape)).astype(dtype)
    layer.norm_conv.weight = (1.0 + 0.1 * mx.random.normal(layer.norm_conv.weight.shape)).astype(dtype)
    layer.set_dtype(dtype)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def _eager_ple_reference(
    layer: qwen4_exp.PLELayer,
    hidden: mx.array,
    input_ids: mx.array,
    cache,
) -> mx.array:
    """Original eager PLELayer.__call__ math for exact parity comparison."""
    emb = layer.ple_embedding(input_ids, cache, layer.NGRAM_IDX).astype(hidden.dtype)
    key = layer.norm_key(layer.key_proj(emb))
    key = key.reshape(*key.shape[:-1], layer.hc_count, layer.hidden_size)
    value = layer.value_proj(emb)
    query = layer.norm_query(hidden)
    query = query.reshape(*query.shape[:-1], layer.hc_count, layer.hidden_size)
    gate = (key * query).sum(axis=-1, keepdims=True) / (layer.hidden_size**0.5)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (value[..., None, :] * mx.sigmoid(gate)).reshape(*hidden.shape)
    return gated + layer._short_conv(layer.norm_conv(gated), cache, None)


@_NEEDS_METAL
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [32, 256, 512])
def test_ple_prefill_fused_tail_parity_bf16_and_fp16(dtype: mx.Dtype, seq_len: int) -> None:
    """Fused PLE prefill closures match original eager math within < 1e-3 for BF16 & FP16."""
    layer = _make_tiny_ple_layer(dtype, hidden_size=128, hc_count=4)
    c_dim = 128 * 4
    mx.random.seed(400 + seq_len)
    hidden = (mx.random.normal((1, seq_len, c_dim)) * 0.5).astype(dtype)
    input_ids = mx.random.randint(0, 256, (1, seq_len), dtype=mx.int32)
    mx.eval(hidden, input_ids)

    cache_fused = [None, None, None, None]
    cache_eager = [None, None, None, None]

    with attention_phase("prefill"):
        got = layer(hidden, input_ids, cache_fused)
    ref = _eager_ple_reference(layer, hidden, input_ids, cache_eager)
    mx.eval(got, ref, cache_fused[layer.CONV_IDX], cache_eager[layer.CONV_IDX])

    assert got.dtype == dtype and tuple(got.shape) == (1, seq_len, c_dim)
    got_np = np.asarray(got.astype(mx.float32))
    ref_np = np.asarray(ref.astype(mx.float32))
    state_fused_np = np.asarray(cache_fused[layer.CONV_IDX].astype(mx.float32))
    state_eager_np = np.asarray(cache_eager[layer.CONV_IDX].astype(mx.float32))
    assert float(np.abs(got_np).max()) > 1e-2, "PLE output must be genuinely nonzero"
    assert float(np.abs(state_fused_np).max()) > 1e-2, "PLE conv_state must be genuinely nonzero"
    max_diff = float(np.abs(got_np - ref_np).max())
    state_diff = float(np.abs(state_fused_np - state_eager_np).max())
    assert max_diff < 1e-3, f"PLE prefill {dtype} S={seq_len}: max_diff={max_diff:.3e}"
    assert state_diff < 1e-3, f"PLE conv_state {dtype} S={seq_len}: state_diff={state_diff:.3e}"


@_NEEDS_METAL
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_ple_prefill_fused_tail_mixed_fp32_conv_weight_matches_eager(dtype: mx.Dtype) -> None:
    """When conv_weight is FP32 and activations are BF16/FP16, fused PLE prefill
    must promote to FP32 just like eager mx.conv1d and match within < 1e-3."""
    layer = _make_tiny_ple_layer(dtype, hidden_size=128, hc_count=4)
    layer.conv_weight = layer.conv_weight.astype(mx.float32)
    mx.eval(layer.conv_weight)
    c_dim = 128 * 4
    seq_len = 64
    mx.random.seed(901)
    hidden = (mx.random.normal((1, seq_len, c_dim)) * 0.5).astype(dtype)
    input_ids = mx.random.randint(0, 256, (1, seq_len), dtype=mx.int32)
    mx.eval(hidden, input_ids)

    cache_fused = [None, None, None, None]
    cache_eager = [None, None, None, None]
    with attention_phase("prefill"):
        got = layer(hidden, input_ids, cache_fused)
    ref = _eager_ple_reference(layer, hidden, input_ids, cache_eager)
    mx.eval(got, ref)

    assert got.dtype == ref.dtype == mx.float32
    got_np = np.asarray(got)
    ref_np = np.asarray(ref)
    assert float(np.abs(got_np).max()) > 1e-2
    max_diff = float(np.abs(got_np - ref_np).max())
    assert max_diff < 1e-3, f"PLE mixed fp32 conv_weight ({dtype}): max_diff={max_diff:.3e}"


@_NEEDS_METAL
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_ple_prefill_multi_chunk_conv_state_continuity(dtype: mx.Dtype) -> None:
    """Multi-chunk prefill (32 + 48 + 32) matches single-shot S=112 and eager chunked ref."""
    layer = _make_tiny_ple_layer(dtype, hidden_size=128, hc_count=4)
    c_dim = 128 * 4
    mx.random.seed(512)
    hidden = (mx.random.normal((1, 112, c_dim)) * 0.5).astype(dtype)
    input_ids = mx.random.randint(0, 256, (1, 112), dtype=mx.int32)
    mx.eval(hidden, input_ids)

    cache_full = [None, None, None, None]
    with attention_phase("prefill"):
        full_out = layer(hidden, input_ids, cache_full)

    cache_chunked = [None, None, None, None]
    cache_eager = [None, None, None, None]
    chunk_outs = []
    eager_outs = []
    for start, end in ((0, 32), (32, 80), (80, 112)):
        with attention_phase("prefill"):
            chunk_outs.append(layer(hidden[:, start:end], input_ids[:, start:end], cache_chunked))
        eager_outs.append(_eager_ple_reference(layer, hidden[:, start:end], input_ids[:, start:end], cache_eager))

    cat_chunked = mx.concatenate(chunk_outs, axis=1)
    cat_eager = mx.concatenate(eager_outs, axis=1)
    mx.eval(
        full_out,
        cat_chunked,
        cat_eager,
        cache_full[layer.CONV_IDX],
        cache_chunked[layer.CONV_IDX],
        cache_eager[layer.CONV_IDX],
    )

    assert float(np.abs(np.asarray(cat_chunked.astype(mx.float32)) - np.asarray(full_out.astype(mx.float32))).max()) < 1e-3
    assert float(np.abs(np.asarray(cat_chunked.astype(mx.float32)) - np.asarray(cat_eager.astype(mx.float32))).max()) < 1e-3
    assert (
        float(
            np.abs(
                np.asarray(cache_chunked[layer.CONV_IDX].astype(mx.float32))
                - np.asarray(cache_full[layer.CONV_IDX].astype(mx.float32))
            ).max()
        )
        < 1e-3
    )


# ---------------------------------------------------------------------------
# 3. Single-Pass Fused GDN RMSNorm + Sigmoid/SiLU Gate (BF16 & FP16)
# ---------------------------------------------------------------------------


@_NEEDS_METAL
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@pytest.mark.parametrize("rows,heads,dv", [(64, 32, 128), (33, 3, 128), (8, 16, 128), (32, 8, 64)])
def test_gdn_rms_norm_gated_single_pass_parity_bf16_and_fp16(
    dtype: mx.Dtype,
    activation: str,
    rows: int,
    heads: int,
    dv: int,
) -> None:
    """Single-pass rms_norm_gated matches two-pass RMSNorm + sigmoid/silu bit-for-bit."""
    mx.random.seed(600 + rows + dv)
    x = (mx.random.normal((1, rows, heads, dv)) * 1.5).astype(dtype)
    w = (1.0 + 0.1 * mx.random.normal((dv,))).astype(dtype)
    # Non-contiguous sliced gate view matching GDN projection layout.
    wide_gate = (mx.random.normal((1, rows, heads * dv + 64)) * 2.5).astype(dtype)
    gate = wide_gate[..., 32 : 32 + heads * dv].reshape(1, rows, heads, dv)
    mx.eval(x, w, gate)

    assert gn.rms_norm_gated_eligible(x, w, gate)
    got = gn.rms_norm_gated(x, w, gate, eps=1e-6, activation=activation)
    rn = mx.fast.rms_norm(x, w, 1e-6)
    g = mx.sigmoid(gate.astype(mx.float32)) if activation == "sigmoid" else nn.silu(gate.astype(mx.float32))
    want = (g * rn.astype(mx.float32)).astype(dtype)
    mx.eval(got, want)

    assert got.dtype == dtype and tuple(got.shape) == (1, rows, heads, dv)
    assert np.array_equal(np.asarray(got.view(mx.uint16)), np.asarray(want.view(mx.uint16)))


@_NEEDS_METAL
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("norm_cls", [qwen4_exp.SigmoidRMSNormGated, qwen4_exp.SiLURMSNormGated])
def test_gdn_norm_modules_wire_single_pass_and_threadgroup_schedule(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    norm_cls,
) -> None:
    """SigmoidRMSNormGated & SiLURMSNormGated use rms_norm_gated ON by default at prefill,
    using threadgroup=(32, 2, 1) for rows>=32 and (32, 1, 1) for rows<32."""
    monkeypatch.delenv(gn.ENV, raising=False)
    norm = norm_cls(128)
    norm.set_dtype(dtype)
    mx.eval(norm.parameters())

    tgs_seen: list[tuple[int, int, int]] = []
    real_kernel = gn._rms_norm_gated_kernel()

    def _spy_kernel():
        def _wrap(**kwargs):
            tgs_seen.append(tuple(kwargs["threadgroup"]))
            return real_kernel(**kwargs)

        return _wrap

    monkeypatch.setattr(gn, "_rms_norm_gated_kernel", _spy_kernel)

    mx.random.seed(777)
    x_wide = (mx.random.normal((1, 48, 16, 128)) * 1.5).astype(dtype)
    g_wide = (mx.random.normal((1, 48, 16, 128)) * 2.0).astype(dtype)
    with attention_phase("prefill"):
        fused = norm(x_wide, g_wide)
    assert tgs_seen == [(32, 2, 1)]

    # Direct call with rows < 32 uses threadgroup=(32, 1, 1).
    x_narrow = x_wide[:, :8]
    g_narrow = g_wide[:, :8]
    _ = gn.rms_norm_gated(x_narrow, norm.weight, g_narrow, eps=norm.eps, activation="sigmoid")
    assert tgs_seen[-1] == (32, 1, 1)
    assert all(tg[0] * tg[1] * tg[2] <= 512 for tg in tgs_seen)

    monkeypatch.setenv(gn.ENV, "0")
    with attention_phase("prefill"):
        stock = norm(x_wide, g_wide)
    mx.eval(fused, stock)
    assert np.array_equal(np.asarray(fused.view(mx.uint16)), np.asarray(stock.view(mx.uint16)))


# ---------------------------------------------------------------------------
# 4. Ultra-Long Context (128K) MTP Auto-Window + V3 M5 Max 4096 Prefill Chunk
# ---------------------------------------------------------------------------


def test_128k_qsa_mtp_history_auto_window_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """QSA models auto-window MTP prefill history to 8192 at >=128K; <128K, non-QSA,
    and explicit MTPLX_MTP_HISTORY_POLICY=committed remain untouched."""
    monkeypatch.delenv("MTPLX_MTP_HISTORY_POLICY", raising=False)
    monkeypatch.delenv("MTPLX_MTP_HISTORY_LAST_WINDOW", raising=False)

    assert fs.QSA_MTP_HISTORY_AUTO_WINDOW_MIN_CONTEXT == 131_072
    assert fs.QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS == 8_192
    assert generation._mtp_history_last_window_tokens() == 8_192

    for fam in ("qwen4_exp", "qwen4_moe", "qwen4"):
        pol = fs.fast_lane_policy(fam)
        assert pol is not None
        assert pol["mtp_history_auto_window_min_context"] == 131_072
        assert pol["mtp_history_auto_window_tokens"] == 8_192

    # QSA model (indexer_budget > 0): >=128K switches committed -> last_window.
    assert generation._resolve_mtp_history_policy("committed", 131_072, indexer_budget=2048) == "last_window"
    assert generation._resolve_mtp_history_policy("committed", 262_144, indexer_budget=2048) == "last_window"
    # Below 128K stays committed.
    assert generation._resolve_mtp_history_policy("committed", 131_071, indexer_budget=2048) == "committed"
    assert generation._resolve_mtp_history_policy("committed", 65_536, indexer_budget=2048) == "committed"
    # Non-QSA model (indexer_budget == 0) stays committed even at >=128K.
    assert generation._resolve_mtp_history_policy("committed", 131_072, indexer_budget=0) == "committed"
    assert generation._resolve_mtp_history_policy("committed", 262_144, indexer_budget=0) == "committed"
    # Cycle stays cycle.
    assert generation._resolve_mtp_history_policy("cycle", 262_144, indexer_budget=2048) == "cycle"

    # Explicit MTPLX_MTP_HISTORY_POLICY=committed forces full history even at >=128K QSA.
    monkeypatch.setenv("MTPLX_MTP_HISTORY_POLICY", "committed")
    assert generation._resolve_mtp_history_policy("committed", 131_072, indexer_budget=2048) == "committed"
    assert generation._resolve_mtp_history_policy("committed", 262_144, indexer_budget=2048) == "committed"

    # Runtime indexer_budget extraction helper covers QSA and non-QSA runtimes.
    rt_qsa = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(indexer_budget=2048)))
    )
    rt_dense = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(hidden_size=2048)))
    )
    assert generation._runtime_indexer_budget(rt_qsa) == 2048
    assert generation._runtime_indexer_budget(rt_dense) == 0


def test_v3_scheduler_m5_max_4096_prefill_chunk_keeps_smaller_tiers_safe() -> None:
    """M5 Max uses 4096 max_prefill_chunk_tokens while smaller chips and <64 GB RAM stay safe."""
    m5_max = device_work_profile_for_chip("Apple M5 Max")
    assert m5_max.max_prefill_chunk_tokens == 4096
    assert m5_max.prefill_chunk_tokens_for_context(8192, kv_len=0) == 4096

    assert device_work_profile_for_chip("Apple M1").max_prefill_chunk_tokens == 512
    assert device_work_profile_for_chip("Apple M2").max_prefill_chunk_tokens == 512
    assert device_work_profile_for_chip("Apple M4").max_prefill_chunk_tokens == 1024
    assert device_work_profile_for_chip("Apple M4 Pro").max_prefill_chunk_tokens == 1536
    assert device_work_profile_for_chip("Apple M4 Max").max_prefill_chunk_tokens == 2048
    assert device_work_profile_for_chip("Apple M5").max_prefill_chunk_tokens == 2048  # its faster attention starts there

    # Smaller RAM tier (<64 GB) caps prefill_chunk_tokens at 2048 even with an M5 Max profile.
    from mtplx.memory_plan import ModelMemoryProfile

    tiny_profile = ModelMemoryProfile(
        model_weights_bytes=8 * 1024**3,
        kv_bytes_per_token_override=24_576,
    )
    cfg_128g = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=tiny_profile,
        context_len=8192,
        device_profile=m5_max,
    )
    cfg_36g = V3SchedulerConfig.from_memory_plan(
        ram_gb=36,
        model_profile=tiny_profile,
        context_len=8192,
        device_profile=m5_max,
    )
    assert cfg_128g.prefill_chunk_tokens == 4096
    assert cfg_36g.prefill_chunk_tokens == 2048


# ---------------------------------------------------------------------------
# 5. BF16 a3b_whole_moe Stage-1 Finalizer Barrier Audit
# ---------------------------------------------------------------------------


def test_a3b_whole_moe_bf16_stage1_finalizers_guard_simd_values_war_hazards() -> None:
    """target_m2_stage1_finalizer & target_m3_stage1_finalizer eliminate simd_values[0] WAR races via register simd_max/simd_sum."""
    sources = a3b_kernels.all_whole_moe_sources()
    for key in ("target_m2_stage1_finalizer", "target_m3_stage1_finalizer"):
        src = sources[key]
        assert "simd_values[0] =" not in src
        assert "float row_max_val = simd_max(maximum_candidate);" in src
        assert src.count("threadgroup_barrier(mem_flags::mem_threadgroup)") == 6, (
            f"{key} expected 6 barriers after register simd_max/simd_sum broadcast, got "
            f"{src.count('threadgroup_barrier(mem_flags::mem_threadgroup)')}"
        )


# ---------------------------------------------------------------------------
# 6. Bounded-Chunk TieredRotKVCache Banking Dequantization (Item 3)
# ---------------------------------------------------------------------------


def _legacy_butterfly_fwht_last_axis(x: mx.array) -> mx.array:
    """Reference multi-stage FP32 butterfly FWHT (old whole-prefix path)."""
    d = int(x.shape[-1])
    y = x.astype(mx.float32)
    orig_shape = y.shape
    stride = 1
    while stride < d:
        y = y.reshape(*orig_shape[:-1], d // (2 * stride), 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = mx.stack([a + b, a - b], axis=-2).reshape(orig_shape)
        stride *= 2
    return y * (1.0 / (d**0.5))


@_NEEDS_METAL
@pytest.mark.parametrize("head_dim,kv_mode", [(128, "rot_int8"), (256, "rot_int8"), (128, "rot_k5v4"), (256, "rot_k5v4")])
def test_tiered_rot_kv_to_standard_chunked_dequant_parity(head_dim: int, kv_mode: str) -> None:
    """Bounded 1024-token chunked dequantization with mx.hadamard_transform matches
    single-shot dequantization within < 1e-4 across D=128/256 and rot_int8/rot_k5v4."""
    from mtplx.engine.contracts import ComputeMode
    from mtplx.smode.kv_tiered_rot import TieredRotKVCache
    from mtplx.smode.profile import build_smode_profile

    mode = ComputeMode.SMODE_STANDARD if kv_mode == "rot_int8" else ComputeMode.SMODE_EXTREME
    profile = build_smode_profile(mode)
    # 2,560 tokens > 2 chunks of 1,024 + unquantized tail so both quantized & tail paths run.
    hkv = 2
    t_total = 2560
    mx.random.seed(300 + head_dim)
    k = (mx.random.normal((hkv, t_total, head_dim)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((hkv, t_total, head_dim)) * 0.5).astype(mx.bfloat16)
    mx.eval(k, v)

    tiered = TieredRotKVCache(
        num_q_heads=4, num_kv_heads=hkv, head_dim=head_dim, profile=profile
    )
    tiered.append(k, v)
    assert tiered.quant_len > 1024
    adapter = generation._SModeTieredRotKVCacheAdapter(tiered)

    kv_chunked = adapter.to_standard_kv_cache(chunk_tokens=1024)
    kv_whole = adapter.to_standard_kv_cache(chunk_tokens=t_total)
    mx.eval(kv_chunked.keys, kv_chunked.values, kv_whole.keys, kv_whole.values)

    assert kv_chunked.offset == t_total
    assert tuple(kv_chunked.keys.shape) == (1, hkv, t_total, head_dim)
    assert kv_chunked.keys.dtype == mx.bfloat16

    k_diff = float(
        np.abs(
            np.asarray(kv_chunked.keys.astype(mx.float32))
            - np.asarray(kv_whole.keys.astype(mx.float32))
        ).max()
    )
    v_diff = float(
        np.abs(
            np.asarray(kv_chunked.values.astype(mx.float32))
            - np.asarray(kv_whole.values.astype(mx.float32))
        ).max()
    )
    assert k_diff < 1e-4, f"{kv_mode} D={head_dim} K diff={k_diff:.3e}"
    assert v_diff < 1e-4, f"{kv_mode} D={head_dim} V diff={v_diff:.3e}"

    # Verify mx.hadamard_transform helper matches exact Sylvester butterfly reference.
    sample = mx.random.normal((2, 64, head_dim)).astype(mx.float32)
    ref_wht = _legacy_butterfly_fwht_last_axis(sample)
    got_wht = generation._fwht_last_axis(sample)
    mx.eval(ref_wht, got_wht)
    assert float(np.abs(np.asarray(got_wht) - np.asarray(ref_wht)).max()) < 1e-5


@_NEEDS_METAL
def test_tiered_rot_kv_to_standard_8k_peak_memory_below_whole_prefix_butterfly() -> None:
    """Chunked 1024-token hadamard dequant on an 8,192-token synthetic layer cuts
    peak Metal scratch allocation dramatically vs whole-prefix FP32 butterfly."""
    from mtplx.engine.contracts import ComputeMode
    from mtplx.smode.kv_tiered_rot import TieredRotKVCache
    from mtplx.smode.profile import build_smode_profile

    profile = build_smode_profile(ComputeMode.SMODE_STANDARD)
    hkv, t_total, head_dim = 2, 8192, 256  # ~8 MiB BF16 K/V (stays <10 MB)
    mx.random.seed(8192)
    k = (mx.random.normal((hkv, t_total, head_dim)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((hkv, t_total, head_dim)) * 0.5).astype(mx.bfloat16)
    mx.eval(k, v)

    tiered = TieredRotKVCache(
        num_q_heads=4, num_kv_heads=hkv, head_dim=head_dim, profile=profile
    )
    tiered.append(k, v)
    mx.eval(tiered.k_rot_i8, tiered.k_scales_f32, tiered.v_rot_u8, tiered.v_scales_f32)
    del k, v
    mx.synchronize()
    mx.clear_cache()

    # Measure legacy whole-prefix multi-stage FP32 butterfly scratch peak.
    base_before_legacy = mx.get_active_memory()
    mx.reset_peak_memory()
    k_rot = tiered.k_rot_i8[:, : tiered.quant_len].astype(mx.float32) * tiered.k_scales_f32[
        :, : tiered.quant_len
    ].astype(mx.float32)[..., None]
    v_rot = (tiered.v_rot_u8[:, : tiered.quant_len].astype(mx.float32) - 128.0) * tiered.v_scales_f32[
        :, : tiered.quant_len
    ].astype(mx.float32)[..., None]
    k_old = _legacy_butterfly_fwht_last_axis(k_rot).astype(mx.bfloat16)
    v_old = _legacy_butterfly_fwht_last_axis(v_rot).astype(mx.bfloat16)
    mx.eval(k_old, v_old)
    mx.synchronize()
    legacy_delta = mx.get_peak_memory() - base_before_legacy
    del k_rot, v_rot, k_old, v_old
    mx.synchronize()
    mx.clear_cache()

    # Measure new bounded 1024-token chunked mx.hadamard_transform demotion.
    adapter = generation._SModeTieredRotKVCacheAdapter(tiered)
    base_before_chunked = mx.get_active_memory()
    mx.reset_peak_memory()
    kv_std = adapter.to_standard_kv_cache(chunk_tokens=1024)
    mx.eval(kv_std.keys, kv_std.values)
    mx.synchronize()
    chunked_delta = mx.get_peak_memory() - base_before_chunked

    assert kv_std.offset == t_total
    assert chunked_delta < legacy_delta * 0.5, (
        f"Expected >2x peak scratch reduction: chunked={chunked_delta / 1e6:.1f} MB "
        f"vs legacy={legacy_delta / 1e6:.1f} MB"
    )


# ---------------------------------------------------------------------------
# 7. Block-Draft Prompt Snapshot & Ring Clone Eligibility (Item 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_store_on_prefill,store_prefix_snapshot,put_accepts,expect_put,expect_ring_cloned",
    [
        ("0", None, True, False, False),
        ("1", False, True, False, False),
        ("1", None, True, True, True),
        ("0", True, True, True, True),
        ("1", None, False, True, False),
        ("0", True, False, True, False),
    ],
)
def test_block_draft_prompt_snapshot_and_ring_clone_respect_storage_eligibility(
    monkeypatch: pytest.MonkeyPatch,
    env_store_on_prefill: str,
    store_prefix_snapshot: bool | None,
    put_accepts: bool,
    expect_put: bool,
    expect_ring_cloned: bool,
) -> None:
    """_maybe_generate_block_draft resolves prompt-storage eligibility ONCE
    (consulting both store_prefix_snapshot and MTPLX_SESSION_STORE_ON_PREFILL),
    skips BOTH session_bank.put and ring.clone when disabled, and skips
    ring.clone when session_bank.put returns None (over-budget refusal)."""
    import mtplx.block_draft as bd_pkg
    from mtplx.sampling import SamplerConfig

    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL", env_store_on_prefill)
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda model_path: "/fake/drafter")
    monkeypatch.setattr(
        bd_pkg,
        "load_or_cached_block_drafter",
        lambda rt, path: SimpleNamespace(model_path=path),
    )

    put_calls: list[dict] = []
    ring_clone_calls: list[int] = []
    ring_cache_puts: list[tuple] = []

    class _FakeBank:
        def restore(self, *a, **kw):
            return None

        def put(self, **kw):
            put_calls.append(kw)
            return SimpleNamespace(stored=True) if put_accepts else None

    class _FakeRing:
        def clone(self):
            ring_clone_calls.append(1)
            return SimpleNamespace(cloned=True)

    def _fake_generate_block_draft(
        rt,
        prompt_ids,
        *,
        on_prompt_prefilled=None,
        on_prompt_ring_ready=None,
        **kw,
    ):
        if not expect_put:
            assert on_prompt_ring_ready is None
        if on_prompt_prefilled is not None:
            on_prompt_prefilled([], mx.zeros((1, 16), dtype=mx.float32))
        if on_prompt_ring_ready is not None:
            on_prompt_ring_ready(_FakeRing())
        return SimpleNamespace(
            tokens=[7],
            text="ok",
            prompt_tokens=len(prompt_ids),
            generated_tokens=1,
            prefill_s=0.01,
            decode_s=0.01,
            total_s=0.02,
            rounds=1,
            accepted_drafts=0,
            propose_s=0.0,
            verify_s=0.0,
            commit_s=0.0,
            block_size=4,
            head="fake",
            quant_bits=None,
            tokens_per_round=1.0,
            accepted_per_round=0.0,
            propose_ms_per_round=0.0,
            verify_ms_per_round=0.0,
            commit_ms_per_round=0.0,
            native_propose_rounds=0,
            compiled_propose_rounds=0,
            eager_propose_rounds=0,
            native_verify_rounds=0,
            compiled_verify_rounds=0,
            eager_verify_rounds=1,
            extra={},
            exactness_class="lossless",
            vision_active=False,
            rope_delta=0,
            ttft_s=0.01,
            smode_receipt=None,
            finish_reason="length",
        )

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_generate_block_draft)
    monkeypatch.setattr(
        generation,
        "_put_block_draft_ring_cache",
        lambda rt, key, ring, session_id=None: ring_cache_puts.append((key, ring)),
    )
    monkeypatch.setattr(generation, "_get_block_draft_ring_cache", lambda rt, key: None)

    fake_rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        block_drafter_runtime=SimpleNamespace(model_path="/fake/drafter"),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path="/fake/target",
        diagnostic_counters={},
    )
    out = generation._maybe_generate_block_draft(
        fake_rt,
        [1, 2, 3, 4],
        mode="mtp",
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=1,
        seed=0,
        stop_token_ids=None,
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=_FakeBank(),
        session_id="sess-1",
        session_template_hash="tmpl",
        session_policy_fingerprint="fp",
        commit_prompt_state_to_bank=True,
        capture_final_state=False,
        store_prefix_snapshot=store_prefix_snapshot,
        speculation_mode="block-drafter",
    )
    assert out is not None
    assert len(put_calls) == (1 if expect_put else 0)
    assert len(ring_clone_calls) == (1 if expect_ring_cloned else 0)
    assert len(ring_cache_puts) == (1 if expect_ring_cloned else 0)
