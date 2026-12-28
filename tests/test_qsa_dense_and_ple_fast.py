# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Parity, bit-exactness, and mx.compile tests for ple_fast_decode and qsa_dense_verify_fused."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx.kernels import qsa_epilogue
from mtplx.kernels.ple_fast_decode import (
    FlatPLEHotCache,
    cpu_dequantize_ple_rows_np,
    fast_decode_ple_gather,
    fast_decode_ple_layer,
    fast_gather_sidecar_rows_np,
    fast_ngram_rows_np,
    fast_sidecar_gather_rows,
    fused_ple_post_gather,
    metal_dequantize_ple_rows,
    ple_fast_decode_eligible,
)
from mtplx.kernels.qsa_dense_verify_fused import (
    choose_n_splits,
    dense_qsa_max_tokens,
    dense_qsa_shortcut_eligible,
    fuse_qsa_qkv_projections,
    fused_qk_norm_mrope,
    qsa_dense_verify_fused,
    qsa_dense_verify_supported,
)
from mtplx.models.qwen4_exp import (
    NGramEmbedding,
    PLELayer,
    TextArgs,
    _apply_partial_rope,
    _build_layer_multipliers,
    _head_vocab_layout,
    _mrope_cos_sin,
    _ngram_rows_np,
    _rope_cos_sin,
)

_HAS_METAL_GPU = mx.metal.is_available() and mx.default_device() == mx.gpu
_NEED_GPU = pytest.mark.skipif(not _HAS_METAL_GPU, reason="Metal GPU required")


def _bits_equal(a: mx.array, b: mx.array) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (mx.bfloat16, mx.float16):
        return bool(mx.all(mx.view(mx.contiguous(a), mx.uint16) == mx.view(mx.contiguous(b), mx.uint16)).item())
    if a.dtype == mx.float32:
        return bool(mx.all(mx.view(mx.contiguous(a), mx.uint32) == mx.view(mx.contiguous(b), mx.uint32)).item())
    return bool(mx.all(a == b).item())


def _write_synthetic_ngram_safetensors(
    path: Path,
    *,
    n_rows: int,
    head_dim: int = 128,
    bits: int = 4,
    group_size: int = 32,
    dtype_tag: str = "BF16",
    seed: int = 12345,
) -> None:
    rng = np.random.default_rng(seed)
    if bits == 0:
        if dtype_tag == "BF16":
            vals = rng.uniform(-1.0, 1.0, size=(n_rows, head_dim)).astype(np.float32)
            raw = (vals.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        else:
            raw = rng.uniform(-1.0, 1.0, size=(n_rows, head_dim)).astype(np.float16).view(np.uint16)
        raw_bytes = raw.tobytes()
        header = {
            "__metadata__": {"ngram_bits": "0", "ngram_group_size": str(group_size)},
            "ngram.weight": {
                "dtype": dtype_tag,
                "shape": [n_rows, head_dim],
                "data_offsets": [0, len(raw_bytes)],
            },
        }
        hbytes = json.dumps(header).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hbytes)))
            f.write(hbytes)
            f.write(raw_bytes)
        return

    w_cols = (head_dim * bits) // 32
    g_cols = head_dim // group_size
    w = rng.integers(0, 1 << 32, size=(n_rows, w_cols), dtype=np.uint32)
    s_f32 = rng.uniform(0.01, 0.15, size=(n_rows, g_cols)).astype(np.float32)
    b_f32 = rng.uniform(-0.3, 0.3, size=(n_rows, g_cols)).astype(np.float32)
    if dtype_tag == "BF16":
        s = (s_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        b = (b_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    else:
        s = s_f32.astype(np.float16).view(np.uint16)
        b = b_f32.astype(np.float16).view(np.uint16)

    w_bytes, s_bytes, b_bytes = w.tobytes(), s.tobytes(), b.tobytes()
    o0 = 0
    o1 = o0 + len(w_bytes)
    o2 = o1 + len(s_bytes)
    o3 = o2 + len(b_bytes)
    header = {
        "__metadata__": {"ngram_bits": str(bits), "ngram_group_size": str(group_size)},
        "ngram.weight": {"dtype": "U32", "shape": [n_rows, w_cols], "data_offsets": [o0, o1]},
        "ngram.scales": {"dtype": dtype_tag, "shape": [n_rows, g_cols], "data_offsets": [o1, o2]},
        "ngram.biases": {"dtype": dtype_tag, "shape": [n_rows, g_cols], "data_offsets": [o2, o3]},
    }
    hbytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(w_bytes)
        f.write(s_bytes)
        f.write(b_bytes)


def _tiny_ple_args(*, hidden_size: int = 256, ple_embed_dim: int = 2048, vocab_base: int = 512) -> TextArgs:
    return TextArgs(
        hidden_size=hidden_size,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        ple_layer_ids=[2],
        ple_embed_dim=ple_embed_dim,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=vocab_base,
        make_ngram_vocab_size_divisible_by=128,
        ngram_sidecar=True,
        vocab_size=248320,
    )


# ---------------------------------------------------------------------------
# Part A: ple_fast_decode tests
# ---------------------------------------------------------------------------


def test_ple_fast_decode_eligible():
    assert ple_fast_decode_eligible(1, 1, 16)
    assert ple_fast_decode_eligible(1, 4, 16)
    assert ple_fast_decode_eligible(1, 16, 16)
    assert not ple_fast_decode_eligible(1, 17, 16)
    assert not ple_fast_decode_eligible(1, 16, 17)
    assert not ple_fast_decode_eligible(2, 10, 16)
    assert not ple_fast_decode_eligible(0, 4, 16)
    assert not ple_fast_decode_eligible(1, 0, 16)


@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("ngram_size", [2, 3, 4])
def test_fast_ngram_rows_np_bit_exact(seq_len: int, ngram_size: int):
    heads_per = 8
    ngram_heads = (ngram_size - 1) * heads_per
    mult = np.array(_build_layer_multipliers(248320, ngram_size, 0, 1234), dtype=np.int64)
    sizes_l, offs_l, _ = _head_vocab_layout(20_000_000, ngram_heads, 0)
    sizes = np.array(sizes_l, dtype=np.int64)
    offs = np.array(offs_l, dtype=np.int64)
    eos = 151645
    ctx = ngram_size - 1

    rng = np.random.default_rng(100 + seq_len * 17 + ngram_size)
    cases = [
        (rng.integers(0, 248320, size=(1, ctx), dtype=np.int64), rng.integers(0, 248320, size=(1, seq_len), dtype=np.int64)),
        (np.full((1, ctx), eos, dtype=np.int64), rng.integers(0, 248320, size=(1, seq_len), dtype=np.int64)),
        (np.full((1, ctx), eos, dtype=np.int64), np.full((1, seq_len), eos, dtype=np.int64)),
        (rng.integers(0, 248320, size=(2, ctx), dtype=np.int64), rng.integers(0, 248320, size=(2, seq_len), dtype=np.int64)),
    ]
    # Inject EOS in the middle of prev and ids for B=1.
    mid_prev = rng.integers(0, 248320, size=(1, ctx), dtype=np.int64)
    mid_prev[0, -1] = eos
    mid_ids = rng.integers(0, 248320, size=(1, seq_len), dtype=np.int64)
    mid_ids[0, seq_len // 2] = eos
    cases.append((mid_prev, mid_ids))

    for prev_np, ids_np in cases:
        ref_rows, ref_hist = _ngram_rows_np(
            ids_np,
            prev_np,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos=eos,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per,
        )
        got_rows, got_hist = fast_ngram_rows_np(
            ids_np,
            prev_np,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos=eos,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per,
        )
        assert np.array_equal(ref_rows, got_rows)
        assert np.array_equal(ref_hist, got_hist)


@_NEED_GPU
@pytest.mark.parametrize("bits,group_size", [(4, 32), (4, 64), (8, 32), (2, 32), (4, 128)])
@pytest.mark.parametrize("src_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("out_dtype", [mx.bfloat16, mx.float16])
def test_cpu_and_metal_dequantize_bit_exact(bits: int, group_size: int, src_dtype, out_dtype):
    n_rows = 64
    head_dim = 128
    raw = (mx.random.normal((n_rows, head_dim), key=mx.random.key(bits * 100 + group_size)) * 2.5).astype(src_dtype)
    qw, qs, qb = mx.quantize(raw, group_size=group_size, bits=bits)
    ref = mx.dequantize(qw, qs, qb, group_size=group_size, bits=bits).astype(out_dtype).reshape(1, 4, 2048)
    mx.eval(qw, qs, qb, ref)

    w_np = np.asarray(qw, dtype=np.uint32)
    s_np = np.asarray(qs.view(mx.uint16), dtype=np.uint16)
    b_np = np.asarray(qb.view(mx.uint16), dtype=np.uint16)
    tag = "BF16" if src_dtype == mx.bfloat16 else "F16"

    cpu_u16, cpu_dt = cpu_dequantize_ple_rows_np(
        w_np, s_np, b_np, bits=bits, group_size=group_size, dtype_tag=tag, out_dtype=out_dtype
    )
    cpu_out = mx.array(cpu_u16.reshape(1, 4, 2048)).view(cpu_dt)
    metal_out = metal_dequantize_ple_rows(
        qw,
        qs.view(mx.uint16),
        qb.view(mx.uint16),
        bits=bits,
        group_size=group_size,
        out_shape=(1, 4, 2048),
        src_dtype=src_dtype,
        out_dtype=out_dtype,
    )
    mx.eval(cpu_out, metal_out)

    assert _bits_equal(ref, cpu_out), f"CPU dequant mismatch bits={bits} gs={group_size} {src_dtype}->{out_dtype}"
    assert _bits_equal(ref, metal_out), f"Metal dequant mismatch bits={bits} gs={group_size} {src_dtype}->{out_dtype}"


@_NEED_GPU
@pytest.mark.parametrize("backend", ["auto", "cpu", "metal"])
@pytest.mark.parametrize("mode", ["planar", "segmented", "sharded"])
def test_fast_decode_ple_gather_bit_exact(tmp_path: Path, monkeypatch, backend: str, mode: str):
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    args = _tiny_ple_args(hidden_size=256, ple_embed_dim=2048, vocab_base=512)
    emb_ref = NGramEmbedding(args, ple_index=0)
    emb_fast = NGramEmbedding(args, ple_index=0)
    n_rows = emb_ref.ngram_embedding.rows

    if mode == "sharded":
        n0 = n_rows // 2
        n1 = n_rows - n0
        p0 = tmp_path / "shard0.safetensors"
        p1 = tmp_path / "shard1.safetensors"
        _write_synthetic_ngram_safetensors(p0, n_rows=n0, head_dim=128, bits=4, group_size=32, seed=11)
        _write_synthetic_ngram_safetensors(p1, n_rows=n1, head_dim=128, bits=4, group_size=32, seed=22)
        emb_ref.ngram_embedding.attach_sidecar([p0, p1])
        emb_fast.ngram_embedding.attach_sidecar([p0, p1])
    else:
        p = tmp_path / "ngram-table.safetensors"
        _write_synthetic_ngram_safetensors(p, n_rows=n_rows, head_dim=128, bits=4, group_size=32, seed=33)
        seg_cap = (128 * 1024) if mode == "segmented" else None
        emb_ref.ngram_embedding.attach_sidecar(p, max_segment_bytes=seg_cap)
        emb_fast.ngram_embedding.attach_sidecar(p, max_segment_bytes=seg_cap)

    try:
        # Tiny capacity=8 forces heavy slot collisions within a single 64-row gather!
        hot = FlatPLEHotCache.from_sidecar(emb_fast.ngram_embedding._sidecar, capacity_rows=8)
        cache_ref = [None, None, None, None]
        cache_fast = [None, None, None, None]

        rng = np.random.default_rng(2026)
        for step, seq_len in enumerate((4, 1, 8, 4, 16)):
            toks = rng.integers(0, 248320, size=(1, seq_len), dtype=np.int32)
            # Duplicate tokens to stress duplicate row IDs
            if seq_len >= 4:
                toks[0, 1] = toks[0, 0]
            x_ids = mx.array(toks)
            mx.eval(x_ids)

            ref_out = emb_ref(x_ids, cache_ref, 3)
            got_out = fast_decode_ple_gather(
                emb_fast,
                x_ids,
                cache_fast,
                3,
                dequant_backend=backend,
                hot_cache=hot if step % 2 == 0 else None,
            )
            assert got_out is not None
            mx.eval(ref_out, got_out, cache_ref[3], cache_fast[3])

            assert _bits_equal(ref_out, got_out), f"PLE gather mismatch step={step} S={seq_len} {mode}/{backend}"
            assert _bits_equal(cache_ref[3], cache_fast[3])
        assert hot.misses > 0
    finally:
        emb_ref.ngram_embedding.close()
        emb_fast.ngram_embedding.close()


@_NEED_GPU
def test_fast_sidecar_gather_bits0_raw_rows(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    args = _tiny_ple_args(hidden_size=256, ple_embed_dim=2048, vocab_base=256)
    emb = NGramEmbedding(args, ple_index=0)
    n_rows = emb.ngram_embedding.rows
    p = tmp_path / "ngram-raw.safetensors"
    _write_synthetic_ngram_safetensors(p, n_rows=n_rows, head_dim=128, bits=0, dtype_tag="BF16", seed=99)
    emb.ngram_embedding.attach_sidecar(p)
    try:
        sc = emb.ngram_embedding._sidecar
        flat = np.arange(64, dtype=np.int64) * 7 % n_rows
        ref = sc.gather_np(flat).reshape(1, 4, 2048)
        got = fast_sidecar_gather_rows(sc, flat, out_shape=(1, 4, 2048))
        mx.eval(ref, got)
        assert _bits_equal(ref, got)
    finally:
        emb.ngram_embedding.close()


@_NEED_GPU
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [1, 4, 8])
def test_fused_ple_post_gather_and_layer_parity_and_compile(tmp_path: Path, monkeypatch, dtype, seq_len: int):
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    args = _tiny_ple_args(hidden_size=256, ple_embed_dim=512, vocab_base=256)
    layer_ref = PLELayer(args, ple_index=0)
    layer_fast = PLELayer(args, ple_index=0)

    # Populate identical random weights in target dtype.
    k1, k2, k3, k4, k5, k6 = mx.random.split(mx.random.key(555 + seq_len), 6)
    layer_ref.key_proj.weight = (mx.random.normal(layer_ref.key_proj.weight.shape, key=k1) * 0.05).astype(dtype)
    layer_ref.value_proj.weight = (mx.random.normal(layer_ref.value_proj.weight.shape, key=k2) * 0.05).astype(dtype)
    layer_ref.norm_key.weight = (1.0 + 0.1 * mx.random.normal(layer_ref.norm_key.weight.shape, key=k3)).astype(dtype)
    layer_ref.norm_query.weight = (1.0 + 0.1 * mx.random.normal(layer_ref.norm_query.weight.shape, key=k4)).astype(dtype)
    layer_ref.norm_conv.weight = (1.0 + 0.1 * mx.random.normal(layer_ref.norm_conv.weight.shape, key=k5)).astype(dtype)
    layer_ref.conv_weight = (mx.random.normal(layer_ref.conv_weight.shape, key=k6) * 0.2).astype(dtype)

    layer_fast.key_proj.weight = layer_ref.key_proj.weight
    layer_fast.value_proj.weight = layer_ref.value_proj.weight
    layer_fast.norm_key.weight = layer_ref.norm_key.weight
    layer_fast.norm_query.weight = layer_ref.norm_query.weight
    layer_fast.norm_conv.weight = layer_ref.norm_conv.weight
    layer_fast.conv_weight = layer_ref.conv_weight
    mx.eval(layer_ref.parameters(), layer_fast.parameters())

    n_rows = layer_ref.ple_embedding.ngram_embedding.rows
    head_dim = layer_ref.ple_embedding.ngram_embedding.dim
    p = tmp_path / f"ple-layer-{seq_len}.safetensors"
    tag = "BF16" if dtype == mx.bfloat16 else "F16"
    _write_synthetic_ngram_safetensors(p, n_rows=n_rows, head_dim=head_dim, bits=4, group_size=32, dtype_tag=tag, seed=77)
    layer_ref.ple_embedding.ngram_embedding.attach_sidecar(p)
    layer_fast.ple_embedding.ngram_embedding.attach_sidecar(p)

    try:
        cache_ref = [None, None, None, None]
        cache_fast = [None, None, None, None]
        for step in range(3):
            hidden = (mx.random.normal((1, seq_len, 4 * 256), key=mx.random.key(900 + step)) * 0.8).astype(dtype)
            ids = mx.array([[10 + step * 7 + j for j in range(seq_len)]], dtype=mx.int32)
            mx.eval(hidden, ids)

            ref_out = layer_ref(hidden, ids, cache_ref)
            got_out = fast_decode_ple_layer(layer_fast, hidden, ids, cache_fast, dequant_backend="metal")
            mx.eval(ref_out, got_out, cache_ref[layer_ref.CONV_IDX], cache_fast[layer_fast.CONV_IDX])

            out_diff = mx.abs(ref_out.astype(mx.float32) - got_out.astype(mx.float32))
            st_diff = mx.abs(
                cache_ref[layer_ref.CONV_IDX].astype(mx.float32)
                - cache_fast[layer_fast.CONV_IDX].astype(mx.float32)
            )
            out_err = float(mx.max(out_diff).item())
            out_mean = float(mx.mean(out_diff).item())
            st_err = float(mx.max(st_diff).item())
            st_mean = float(mx.mean(st_diff).item())
            # Stock PLELayer sums (key * query) in T (bf16/fp16) whereas
            # fused_ple_post_gather accumulates the dot product in float32;
            # check tight parity vs stock plus bit-exact parity vs fp32-summed MLX below.
            max_tol = 3.5e-2 if dtype == mx.bfloat16 else 5e-3
            mean_tol = 3e-3 if dtype == mx.bfloat16 else 5e-4
            assert out_err < max_tol and out_mean < mean_tol, (
                f"PLELayer out_err={out_err} out_mean={out_mean} dtype={dtype} S={seq_len} step={step}"
            )
            assert st_err < max_tol and st_mean < mean_tol, (
                f"PLELayer state_err={st_err} st_mean={st_mean} dtype={dtype} S={seq_len} step={step}"
            )

        # Verify bit-exact parity of fused_ple_post_gather vs float32-summed MLX reference
        # (proves exact GroupedRMSNorm, gate shaping, sigmoid, dilated conv1d, silu, and add).
        k_t = mx.random.normal((1, seq_len, 1024), key=mx.random.key(11)).astype(dtype)
        v_t = mx.random.normal((1, seq_len, 256), key=mx.random.key(12)).astype(dtype)
        h_t = mx.random.normal((1, seq_len, 1024), key=mx.random.key(13)).astype(dtype)
        st_t = mx.random.normal((1, 9, 1024), key=mx.random.key(14)).astype(dtype)
        mx.eval(k_t, v_t, h_t, st_t)

        k_rn = layer_fast.norm_key(k_t).reshape(1, seq_len, 4, 256)
        q_rn = layer_fast.norm_query(h_t).reshape(1, seq_len, 4, 256)
        dot_f32 = (k_rn * q_rn).astype(mx.float32).sum(axis=-1, keepdims=True).astype(dtype)
        g0 = (dot_f32.astype(mx.float32) * (1.0 / math.sqrt(256))).astype(dtype)
        g_shaped = mx.sqrt(mx.maximum(mx.abs(g0), mx.array(1e-6, dtype=mx.float32))).astype(dtype) * mx.sign(g0)
        gated_ref = (v_t[..., None, :] * mx.sigmoid(g_shaped)).reshape(1, seq_len, 1024)
        normed_ref = layer_fast.norm_conv(gated_ref)
        win_ref = mx.concatenate([st_t, normed_ref], axis=1)
        conv_ref = mx.conv1d(win_ref, layer_fast.conv_weight, stride=1, padding=0, dilation=3, groups=1024)
        exact_o = gated_ref + conv_ref * mx.sigmoid(conv_ref)
        exact_s = win_ref[:, -9:, :]

        # Verify mx.compile compatibility of fused_ple_post_gather
        @mx.compile
        def compiled_post(k, v, h, st):
            return fused_ple_post_gather(
                k,
                v,
                h,
                norm_key_weight=layer_fast.norm_key.weight,
                norm_query_weight=layer_fast.norm_query.weight,
                norm_conv_weight=layer_fast.norm_conv.weight,
                conv_weight=layer_fast.conv_weight,
                conv_state=st,
                hc_count=4,
                hidden_size=256,
                conv_kernel_size=4,
                conv_dilation=3,
                eps=1e-6,
            )

        eager_o, eager_s = fused_ple_post_gather(
            k_t,
            v_t,
            h_t,
            norm_key_weight=layer_fast.norm_key.weight,
            norm_query_weight=layer_fast.norm_query.weight,
            norm_conv_weight=layer_fast.norm_conv.weight,
            conv_weight=layer_fast.conv_weight,
            conv_state=st_t,
            hc_count=4,
            hidden_size=256,
        )
        comp_o, comp_s = compiled_post(k_t, v_t, h_t, st_t)
        mx.eval(exact_o, exact_s, eager_o, eager_s, comp_o, comp_s)
        assert _bits_equal(exact_o, eager_o), f"fused_ple_post_gather out mismatch vs exact ref ({dtype} S={seq_len})"
        assert _bits_equal(exact_s, eager_s), f"fused_ple_post_gather state mismatch vs exact ref ({dtype} S={seq_len})"
        assert _bits_equal(eager_o, comp_o)
        assert _bits_equal(eager_s, comp_s)
    finally:
        layer_ref.ple_embedding.ngram_embedding.close()
        layer_fast.ple_embedding.ngram_embedding.close()


# ---------------------------------------------------------------------------
# Part B: qsa_dense_verify_fused tests
# ---------------------------------------------------------------------------


def test_dense_qsa_shortcut_eligible():
    assert dense_qsa_max_tokens(4, 512) == 2051
    assert dense_qsa_shortcut_eligible(0, 1, 4, 512)
    assert dense_qsa_shortcut_eligible(60, 4, 4, 512)
    assert dense_qsa_shortcut_eligible(2044, 4, 4, 512)
    assert dense_qsa_shortcut_eligible(2047, 4, 4, 512)
    assert not dense_qsa_shortcut_eligible(2048, 4, 4, 512)
    assert not dense_qsa_shortcut_eligible(4096, 1, 4, 512)
    assert not dense_qsa_shortcut_eligible(-1, 4, 4, 512)
    assert not dense_qsa_shortcut_eligible(0, 0, 4, 512)
    assert not dense_qsa_shortcut_eligible(0, 4, 0, 512)
    assert not dense_qsa_shortcut_eligible(0, 4, 4, 0)


@_NEED_GPU
@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("index_k_only", [False, True])
def test_fuse_qsa_qkv_projections(quantized: bool, index_k_only: bool):
    H = 2048
    dt = mx.bfloat16
    q_proj = nn.Linear(H, 16 * 256 * 2, bias=False)
    k_proj = nn.Linear(H, 2 * 256, bias=False)
    v_proj = nn.Linear(H, 2 * 256, bias=False)
    idx_proj = nn.Linear(H, 5 * 128, bias=False)
    for idx, mod in enumerate((q_proj, k_proj, v_proj, idx_proj)):
        mod.weight = (mx.random.normal(mod.weight.shape, key=mx.random.key(300 + idx)) * 0.02).astype(dt)
    if quantized:
        q_proj = nn.QuantizedLinear.from_linear(q_proj, group_size=64, bits=4)
        k_proj = nn.QuantizedLinear.from_linear(k_proj, group_size=64, bits=4)
        v_proj = nn.QuantizedLinear.from_linear(v_proj, group_size=64, bits=4)
        idx_proj = nn.QuantizedLinear.from_linear(idx_proj, group_size=64, bits=4)

    fused = fuse_qsa_qkv_projections(
        q_proj,
        k_proj,
        v_proj,
        idx_proj,
        index_k_only=index_k_only,
        index_k_dim=128 if index_k_only else None,
    )
    assert fused is not None

    x = (mx.random.normal((1, 4, H), key=mx.random.key(399)) * 0.5).astype(dt)
    mx.eval(
        q_proj.parameters(),
        k_proj.parameters(),
        v_proj.parameters(),
        idx_proj.parameters(),
        fused.parameters(),
        x,
    )
    ref_q, ref_k, ref_v, ref_idx = q_proj(x), k_proj(x), v_proj(x), idx_proj(x)
    if index_k_only:
        ref_idx = ref_idx[..., -128:]
    got_q, got_k, got_v, got_idx = fused(x)

    compiled = mx.compile(fused)
    cq, ck, cv, cidx = compiled(x)
    mx.eval(ref_q, ref_k, ref_v, ref_idx, got_q, got_k, got_v, got_idx, cq, ck, cv, cidx)

    for ref, got, comp in (
        (ref_q, got_q, cq),
        (ref_k, got_k, ck),
        (ref_v, got_v, cv),
        (ref_idx, got_idx, cidx),
    ):
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        assert err <= 1e-2
        assert _bits_equal(got, comp)


@_NEED_GPU
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hq", [16, 24])
@pytest.mark.parametrize("M", [1, 4, 8, 16])
@pytest.mark.parametrize("attention_scaling", [1.0, 1.1386294])
def test_fused_qk_norm_mrope_bit_exact_and_compile(dtype, hq: int, M: int, attention_scaling: float):
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    mrope_axes = mx.array([0, 1, 2] * 10 + [0, 1], dtype=mx.int32)
    k1, k2, k3, k4 = mx.random.split(mx.random.key(1200 + hq * 19 + M), 4)
    q_wide = (mx.random.normal((1, M, hq, 512), key=k1) * 2.0).astype(dtype)
    q_strided = q_wide[..., :256]
    k_in = (mx.random.normal((1, M, 2, 256), key=k2) * 2.0).astype(dtype)
    qw = (1.0 + 0.25 * mx.random.normal((256,), key=k3)).astype(dtype)
    kw = (1.0 + 0.25 * mx.random.normal((256,), key=k4)).astype(dtype)
    mx.eval(q_wide, k_in, qw, kw, inv_freq, mrope_axes)

    qn = mx.fast.rms_norm(q_strided, qw, 1e-6)
    kn = mx.fast.rms_norm(k_in, kw, 1e-6)

    @mx.compile
    def compiled_text_rope(q_arr, k_arr, pos_arr):
        return fused_qk_norm_mrope(
            q_arr,
            k_arr,
            qw,
            kw,
            inv_freq,
            pos_start=pos_arr,
            eps=1e-6,
            attention_scaling=attention_scaling,
            head_major=True,
        )

    # Replay compiled graph across multiple dynamic offsets.
    for pos_start in (0, 64, 17405):
        cos, sin = _rope_cos_sin(
            mx.arange(pos_start, pos_start + M, dtype=mx.int32), inv_freq, attention_scaling
        )
        ref_q = _apply_partial_rope(qn, cos, sin).transpose(0, 2, 1, 3)
        ref_k = _apply_partial_rope(kn, cos, sin).transpose(0, 2, 1, 3)
        pos_arr = mx.array([pos_start], dtype=mx.int32)
        got_q, got_k = compiled_text_rope(q_strided, k_in, pos_arr)
        mx.eval(ref_q, ref_k, got_q, got_k)
        assert _bits_equal(ref_q, got_q)
        assert _bits_equal(ref_k, got_k)

    # 3-axis M-RoPE (row-major output)
    pos3 = mx.array(
        [
            [5 + i for i in range(M)],
            [17 + (i // 2) for i in range(M)],
            [41 + (i % 3) for i in range(M)],
        ],
        dtype=mx.int32,
    )
    mcos, msin = _mrope_cos_sin(pos3, inv_freq, mrope_axes)
    mcos = mcos * attention_scaling
    msin = msin * attention_scaling
    ref_mq = _apply_partial_rope(qn, mcos, msin)
    ref_mk = _apply_partial_rope(kn, mcos, msin)
    got_mq, got_mk = fused_qk_norm_mrope(
        q_strided,
        k_in,
        qw,
        kw,
        inv_freq,
        eps=1e-6,
        attention_scaling=attention_scaling,
        positions3=pos3,
        mrope_axes=mrope_axes,
        head_major=False,
    )
    mx.eval(ref_mq, ref_mk, got_mq, got_mk)
    assert _bits_equal(ref_mq, got_mq)
    assert _bits_equal(ref_mk, got_mk)


@_NEED_GPU
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hq", [16, 24])
@pytest.mark.parametrize("M", [1, 4, 8, 16])
@pytest.mark.parametrize("kv_len", [16, 64, 256, 1024, 2048])
def test_qsa_dense_verify_fused_parity_grid(dtype, hq: int, M: int, kv_len: int):
    k1, k2, k3, k4 = mx.random.split(mx.random.key(2000 + hq * 97 + M * 13 + kv_len), 4)
    q = (mx.random.normal((1, hq, M, 256), key=k1) * 0.5).astype(dtype)
    k = (mx.random.normal((1, 2, kv_len, 256), key=k2) * 0.5).astype(dtype)
    v = (mx.random.normal((1, 2, kv_len, 256), key=k3) * 0.5).astype(dtype)
    q_wide = (mx.random.normal((1, M, hq, 512), key=k4) * 1.5).astype(dtype)
    gate = q_wide[..., 256:]  # strided view directly from q_proj!

    assert qsa_dense_verify_supported(q, k, v, gate)
    scale = 256**-0.5
    mask = "causal" if M > 1 else None
    ref_attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    ref_out = ref_attn.transpose(0, 2, 1, 3).reshape(1, M, hq * 256) * mx.sigmoid(
        gate.reshape(1, M, hq * 256)
    )
    got_out = qsa_dense_verify_fused(q, k, v, gate, scale=scale)
    mx.eval(ref_out, got_out)

    diff = mx.abs(ref_out.astype(mx.float32) - got_out.astype(mx.float32))
    max_err = float(mx.max(diff).item())
    mean_err = float(mx.mean(diff).item())
    max_tol = 8e-3 if dtype == mx.bfloat16 else 1.5e-3
    mean_tol = 1e-3 if dtype == mx.bfloat16 else 2e-4
    assert max_err <= max_tol, f"max_err={max_err} > {max_tol} ({dtype}, Hq={hq}, M={M}, kv={kv_len})"
    assert mean_err <= mean_tol, f"mean_err={mean_err} > {mean_tol} ({dtype}, Hq={hq}, M={M}, kv={kv_len})"


@_NEED_GPU
def test_qsa_dense_verify_fused_gate_table_flat_gate_and_odd_M():
    dtype = mx.bfloat16
    hq, M, kv_len = 16, 5, 300
    k1, k2, k3, k4 = mx.random.split(mx.random.key(4242), 4)
    q = (mx.random.normal((1, hq, M, 256), key=k1) * 0.5).astype(dtype)
    k = (mx.random.normal((1, 2, kv_len, 256), key=k2) * 0.5).astype(dtype)
    v = (mx.random.normal((1, 2, kv_len, 256), key=k3) * 0.5).astype(dtype)
    gate_3d = (mx.random.normal((1, M, hq * 256), key=k4) * 2.0).astype(dtype)

    tbl = qsa_epilogue.plain_table(dtype)
    out_reg = qsa_dense_verify_fused(q, k, v, gate_3d)
    out_lut = qsa_dense_verify_fused(q, k, v, gate_3d, gate_table=tbl)
    mx.eval(out_reg, out_lut)
    # Exact register sigmoid and plain_table match bit-for-bit on all 65,536 inputs!
    assert _bits_equal(out_reg, out_lut)


@_NEED_GPU
def test_qsa_dense_verify_fused_fp16_no_partial_overflow():
    # Large value magnitudes in fp16 that would overflow fp16 unnormalized partials
    # if Pass 1 stored fp16 partials instead of fp32.
    hq, M, kv_len = 16, 4, 512
    q = mx.zeros((1, hq, M, 256), dtype=mx.float16)
    k = mx.zeros((1, 2, kv_len, 256), dtype=mx.float16)
    v = mx.full((1, 2, kv_len, 256), 1024.0, dtype=mx.float16)
    gate = mx.zeros((1, M, hq, 256), dtype=mx.float16)

    out = qsa_dense_verify_fused(q, k, v, gate, n_splits=4)
    mx.eval(out)
    assert bool(mx.all(mx.isfinite(out)).item())
    # Equal scores -> avg(v) = 1024.0, sigmoid(0) = 0.5 -> 512.0
    max_err = float(mx.max(mx.abs(out.astype(mx.float32) - 512.0)).item())
    assert max_err < 1e-2


@_NEED_GPU
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_qsa_dense_verify_fused_compile_dynamic_kv_len_replaysite_pattern(dtype):
    """Static-shape backing KV bank [1, 2, 2048, 256] with dynamic kv_len tensor under mx.compile."""

    hq, hkv, M, cap = 16, 2, 4, 2048
    k1, k2, k3, k4 = mx.random.split(mx.random.key(7777), 4)
    q = (mx.random.normal((1, hq, M, 256), key=k1) * 0.5).astype(dtype)
    k_bank = (mx.random.normal((1, hkv, cap, 256), key=k2) * 0.5).astype(dtype)
    v_bank = (mx.random.normal((1, hkv, cap, 256), key=k3) * 0.5).astype(dtype)
    gate = (mx.random.normal((1, M, hq, 512), key=k4) * 1.5).astype(dtype)[..., 256:]
    scale = 256**-0.5

    assert choose_n_splits(cap, hq, hkv, M) >= 2

    @mx.compile
    def compiled_step(q_in, k_in, v_in, g_in, live_len):
        return qsa_dense_verify_fused(q_in, k_in, v_in, g_in, scale=scale, kv_len=live_len)

    # Replay the exact same compiled graph across lengths from tiny (< n_splits!) to full capacity.
    for live in (8, 16, 64, 257, 513, 1024, 2048):
        live_arr = mx.array([live], dtype=mx.int32)
        got = compiled_step(q, k_bank, v_bank, gate, live_arr)
        # The stock cache exposes only live rows. A common reduction plan
        # must reproduce the padded bank even across the split-K threshold.
        eager = qsa_dense_verify_fused(
            q,
            k_bank[:, :, :live, :],
            v_bank[:, :, :live, :],
            gate,
            scale=scale,
            kv_len=live,
            split_capacity=cap,
        )
        assert _bits_equal(got, eager), (dtype, live)
        ref_attn = mx.fast.scaled_dot_product_attention(
            q, k_bank[:, :, :live, :], v_bank[:, :, :live, :], scale=scale, mask="causal"
        )
        ref = ref_attn.transpose(0, 2, 1, 3).reshape(1, M, hq * 256) * mx.sigmoid(
            gate.reshape(1, M, hq * 256)
        )
        mx.eval(got, ref)
        diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
        max_tol = 8e-3 if dtype == mx.bfloat16 else 1.5e-3
        assert float(mx.max(diff).item()) <= max_tol, f"dynamic kv_len={live} failed ({dtype})"
