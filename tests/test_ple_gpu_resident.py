# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive tests for Auto GPU-Resident PLE (ple_gpu_resident)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels.ple_gpu_resident import (
    GIB,
    GPUPLEAdmission,
    GpuResidentPLETable,
    default_gpu_ple_headroom_bytes,
    estimate_sidecar_table_bytes,
    gpu_ple_admission_decision,
    gpu_ple_hash_gather_dequant,
    parse_ple_gpu_mode,
    recommended_working_set_bytes,
    should_use_gpu_ple,
)
from mtplx.models.qwen4_exp import (
    NGramEmbedding,
    TextArgs,
    _build_layer_multipliers,
    _head_vocab_layout,
    _ngram_rows_np,
)

_HAS_METAL_GPU = mx.metal.is_available() and mx.default_device() == mx.gpu
_NEED_GPU = pytest.mark.skipif(not _HAS_METAL_GPU, reason="Metal GPU required")


def _assert_bit_exact(ref: mx.array, got: mx.array, context: str = "") -> None:
    """Assert Class-A bit-exact equality: 0 bit mismatches and 0.0 max_abs_diff."""

    assert ref.shape == got.shape, f"shape mismatch {context}: {ref.shape} vs {got.shape}"
    assert ref.dtype == got.dtype, f"dtype mismatch {context}: {ref.dtype} vs {got.dtype}"
    ref_c = mx.contiguous(ref)
    got_c = mx.contiguous(got)
    if ref.dtype in (mx.bfloat16, mx.float16):
        mismatches = int(
            mx.sum(mx.view(ref_c, mx.uint16) != mx.view(got_c, mx.uint16)).item()
        )
    elif ref.dtype == mx.float32:
        mismatches = int(
            mx.sum(mx.view(ref_c, mx.uint32) != mx.view(got_c, mx.uint32)).item()
        )
    else:
        mismatches = int(mx.sum(ref_c != got_c).item())
    max_abs_diff = float(
        mx.max(mx.abs(ref_c.astype(mx.float32) - got_c.astype(mx.float32))).item()
    ) if ref_c.size > 0 else 0.0
    assert mismatches == 0, f"{mismatches} bit mismatches ({context}), max_abs_diff={max_abs_diff}"
    assert max_abs_diff == 0.0, f"max_abs_diff={max_abs_diff} != 0.0 ({context})"


def _reference_ple_gather(
    token_window_np: np.ndarray,
    *,
    mult_np: np.ndarray,
    sizes_np: np.ndarray,
    offs_np: np.ndarray,
    eos_id: int,
    ngram_size: int,
    heads_per_ngram: int,
    weight: mx.array,
    scales: mx.array | None,
    biases: mx.array | None,
    bits: int,
    group_size: int,
    out_dtype: mx.Dtype,
    flatten_heads: bool = False,
) -> mx.array:
    """Ground-truth reference using qwen4_exp._ngram_rows_np + mx.dequantize."""

    ctx = ngram_size - 1
    prev_np = np.asarray(token_window_np[:, :ctx], dtype=np.int64)
    ids_np = np.asarray(token_window_np[:, ctx:], dtype=np.int64)
    B, S = ids_np.shape
    total_heads = ctx * heads_per_ngram

    with np.errstate(over="ignore"):
        rows_np, _ = _ngram_rows_np(
            ids_np,
            prev_np,
            mult=np.asarray(mult_np, dtype=np.int64),
            sizes=np.asarray(sizes_np, dtype=np.int64),
            offs=np.asarray(offs_np, dtype=np.int64),
            eos=eos_id,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
        )
    flat_mx = mx.array(rows_np.reshape(-1), dtype=mx.int64)
    if bits == 0:
        gathered = weight[flat_mx].astype(out_dtype)
        head_dim = int(weight.shape[1])
    else:
        assert scales is not None and biases is not None
        gathered = mx.dequantize(
            weight[flat_mx],
            scales[flat_mx],
            biases[flat_mx],
            group_size=group_size,
            bits=bits,
        ).astype(out_dtype)
        head_dim = (int(weight.shape[1]) * 32) // bits

    out_shape = (
        (B, S, total_heads * head_dim)
        if flatten_heads
        else (B, S, total_heads, head_dim)
    )
    return gathered.reshape(out_shape)


def _make_synthetic_table(
    n_rows: int,
    head_dim: int,
    *,
    bits: int,
    group_size: int,
    src_dtype: mx.Dtype,
    seed: int = 42,
) -> tuple[mx.array, mx.array | None, mx.array | None]:
    raw = (
        mx.random.normal((n_rows, head_dim), key=mx.random.key(seed)) * 1.75
    ).astype(src_dtype)
    if bits == 0:
        mx.eval(raw)
        return raw, None, None
    qw, qs, qb = mx.quantize(raw, group_size=group_size, bits=bits)
    mx.eval(qw, qs, qb)
    return qw, qs, qb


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
            vals = rng.uniform(-1.5, 1.5, size=(n_rows, head_dim)).astype(np.float32)
            raw = (vals.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        else:
            raw = (
                rng.uniform(-1.5, 1.5, size=(n_rows, head_dim))
                .astype(np.float16)
                .view(np.uint16)
            )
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
    s_f32 = rng.uniform(0.01, 0.25, size=(n_rows, g_cols)).astype(np.float32)
    b_f32 = rng.uniform(-0.5, 0.5, size=(n_rows, g_cols)).astype(np.float32)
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
        "ngram.weight": {
            "dtype": "U32",
            "shape": [n_rows, w_cols],
            "data_offsets": [o0, o1],
        },
        "ngram.scales": {
            "dtype": dtype_tag,
            "shape": [n_rows, g_cols],
            "data_offsets": [o1, o2],
        },
        "ngram.biases": {
            "dtype": dtype_tag,
            "shape": [n_rows, g_cols],
            "data_offsets": [o2, o3],
        },
    }
    hbytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(w_bytes)
        f.write(s_bytes)
        f.write(b_bytes)


def _tiny_ple_args(
    *,
    hidden_size: int = 256,
    ple_embed_dim: int = 2048,
    vocab_base: int = 256,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> TextArgs:
    return TextArgs(
        hidden_size=hidden_size,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        ple_layer_ids=[2],
        ple_embed_dim=ple_embed_dim,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=vocab_base,
        make_ngram_vocab_size_divisible_by=128,
        ngram_sidecar=True,
        vocab_size=248320,
    )


# ---------------------------------------------------------------------------
# 1. Bit-exactness across quantization formats, dtypes, and sequence lengths
# ---------------------------------------------------------------------------


@_NEED_GPU
@pytest.mark.parametrize(
    "bits,group_size,src_dtype,out_dtype",
    [
        (4, 32, mx.bfloat16, mx.bfloat16),
        (4, 64, mx.bfloat16, mx.bfloat16),
        (8, 64, mx.bfloat16, mx.bfloat16),
        (8, 32, mx.float16, mx.float16),
        (2, 32, mx.bfloat16, mx.bfloat16),
        (0, 32, mx.bfloat16, mx.bfloat16),
        (0, 32, mx.float16, mx.float16),
        (4, 32, mx.bfloat16, mx.float16),
        (4, 64, mx.float16, mx.bfloat16),
    ],
)
@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 15, 64])
def test_gpu_ple_hash_gather_dequant_bit_exact_formats_and_lengths(
    bits: int,
    group_size: int,
    src_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
    seq_len: int,
):
    ngram_size = 3
    heads_per = 8
    total_heads = (ngram_size - 1) * heads_per
    head_dim = 128
    eos_id = 151645

    mult_np = np.array(_build_layer_multipliers(248320, ngram_size, 0, 1234), dtype=np.int64)
    sizes_l, offs_l, total_rows = _head_vocab_layout(128, total_heads, 0)
    sizes_np = np.array(sizes_l, dtype=np.int64)
    offs_np = np.array(offs_l, dtype=np.int64)

    w, s, b = _make_synthetic_table(
        total_rows,
        head_dim,
        bits=bits,
        group_size=group_size,
        src_dtype=src_dtype,
        seed=1000 + bits * 13 + group_size + seq_len,
    )
    mult_mx = mx.array(mult_np, dtype=mx.int64)
    sizes_mx = mx.array(sizes_np, dtype=mx.int64)
    offs_mx = mx.array(offs_np, dtype=mx.int64)

    rng = np.random.default_rng(700 + seq_len * 31 + bits)
    win_np = rng.integers(0, 248320, size=(1, seq_len + ngram_size - 1), dtype=np.int32)
    # Inject EOS boundaries when sequence is long enough.
    if seq_len >= 4:
        win_np[0, ngram_size - 1 + seq_len // 2] = eos_id
    win_mx = mx.array(win_np, dtype=mx.int32)
    mx.eval(mult_mx, sizes_mx, offs_mx, win_mx)

    ref = _reference_ple_gather(
        win_np,
        mult_np=mult_np,
        sizes_np=sizes_np,
        offs_np=offs_np,
        eos_id=eos_id,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        weight=w,
        scales=s,
        biases=b,
        bits=bits,
        group_size=group_size,
        out_dtype=out_dtype,
        flatten_heads=False,
    )
    got = gpu_ple_hash_gather_dequant(
        win_mx,
        mult_mx,
        sizes_mx,
        offs_mx,
        w,
        s,
        b,
        eos_id=eos_id,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        bits=bits,
        group_size=group_size,
        out_dtype=out_dtype,
        flatten_heads=False,
    )
    mx.eval(ref, got)

    assert got.shape == (1, seq_len, total_heads, head_dim)
    assert got.dtype == out_dtype
    _assert_bit_exact(
        ref,
        got,
        f"bits={bits} gs={group_size} {src_dtype}->{out_dtype} S={seq_len}",
    )


@_NEED_GPU
@pytest.mark.parametrize("head_dim", [64, 128, 160])
@pytest.mark.parametrize("ngram_size", [2, 3, 4])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_gpu_ple_geometries_batched_prefill_and_flattened(
    head_dim: int, ngram_size: int, batch_size: int
):
    """Test Flash-Next head_dim=160, 35B head_dim=128, ngram_size 2..4, B>1, flatten_heads=True."""

    heads_per = 4
    total_heads = (ngram_size - 1) * heads_per
    eos_id = 248044
    seq_len = 23

    mult_np = np.array(_build_layer_multipliers(248320, ngram_size, 1, 999), dtype=np.int64)
    sizes_l, offs_l, total_rows = _head_vocab_layout(96, total_heads, 0)
    sizes_np = np.array(sizes_l, dtype=np.int64)
    offs_np = np.array(offs_l, dtype=np.int64)

    w, s, b = _make_synthetic_table(
        total_rows, head_dim, bits=4, group_size=32, src_dtype=mx.bfloat16, seed=head_dim + ngram_size
    )
    mult_mx = mx.array(mult_np, dtype=mx.uint64)
    sizes_mx = mx.array(sizes_np, dtype=mx.uint64)
    offs_mx = mx.array(offs_np, dtype=mx.uint64)

    rng = np.random.default_rng(420 + head_dim + batch_size)
    win_np = rng.integers(0, 248320, size=(batch_size, seq_len + ngram_size - 1), dtype=np.int64)
    # Different EOS placement per batch row to verify batch isolation.
    for row_b in range(batch_size):
        win_np[row_b, (row_b * 5 + 1) % win_np.shape[1]] = eos_id
    # Pass a non-contiguous slice to confirm row-contiguity safety.
    padded = np.concatenate([win_np, win_np[:, :3]], axis=1)
    win_mx = mx.array(padded, dtype=mx.int64)[:, : win_np.shape[1]]
    mx.eval(mult_mx, sizes_mx, offs_mx, win_mx)

    ref = _reference_ple_gather(
        win_np,
        mult_np=mult_np,
        sizes_np=sizes_np,
        offs_np=offs_np,
        eos_id=eos_id,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        weight=w,
        scales=s,
        biases=b,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
        flatten_heads=True,
    )
    got = gpu_ple_hash_gather_dequant(
        win_mx,
        mult_mx,
        sizes_mx,
        offs_mx,
        w,
        s,
        b,
        eos_id=eos_id,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
        flatten_heads=True,
    )
    mx.eval(ref, got)
    assert got.shape == (batch_size, seq_len, total_heads * head_dim)
    _assert_bit_exact(ref, got, f"head_dim={head_dim} ng={ngram_size} B={batch_size}")


# ---------------------------------------------------------------------------
# 2. EOS boundary resets & large uint64/int64 hash wrap-around stress tests
# ---------------------------------------------------------------------------


@_NEED_GPU
@pytest.mark.parametrize("ngram_size", [2, 3, 4])
def test_gpu_ple_eos_boundary_resets_exhaustive(ngram_size: int):
    """Verify every EOS placement matches _ngram_rows_np and NGramEmbedding._graph_path."""

    heads_per = 4
    total_heads = (ngram_size - 1) * heads_per
    head_dim = 64
    eos = 151645
    ctx = ngram_size - 1

    mult_np = np.array(_build_layer_multipliers(248320, ngram_size, 0, 55), dtype=np.int64)
    sizes_l, offs_l, total_rows = _head_vocab_layout(100, total_heads, 0)
    sizes_np = np.array(sizes_l, dtype=np.int64)
    offs_np = np.array(offs_l, dtype=np.int64)
    w, s, b = _make_synthetic_table(
        total_rows, head_dim, bits=4, group_size=32, src_dtype=mx.bfloat16, seed=77
    )

    mult_mx = mx.array(mult_np, dtype=mx.int64)
    sizes_mx = mx.array(sizes_np, dtype=mx.int64)
    offs_mx = mx.array(offs_np, dtype=mx.int64)

    # Every tricky EOS pattern: all EOS, leading EOS, trailing prev EOS,
    # consecutive EOS, EOS at index 0 of ids, alternating EOS, single EOS.
    patterns = [
        [eos] * (ctx + 8),
        [eos] * ctx + [10, 20, 30, 40, 50, 60],
        [100] * max(0, ctx - 1) + [eos] + [11, 22, 33, 44],
        [eos] + [200] * max(0, ctx - 1) + [12, 23, 34, 45],
        [7, 8, 9][:ctx] + [eos, 1, eos, eos, 2, 3, 4, eos],
        [1, 2, 3][:ctx] + [10, eos, 20, 30, eos, 40, 50, 60, 70],
        [eos] * ctx + [eos],
    ]
    for idx, seq in enumerate(patterns):
        win_np = np.array([seq], dtype=np.int32)
        win_mx = mx.array(win_np, dtype=mx.int32)
        ref = _reference_ple_gather(
            win_np,
            mult_np=mult_np,
            sizes_np=sizes_np,
            offs_np=offs_np,
            eos_id=eos,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per,
            weight=w,
            scales=s,
            biases=b,
            bits=4,
            group_size=32,
            out_dtype=mx.bfloat16,
        )
        got = gpu_ple_hash_gather_dequant(
            win_mx,
            mult_mx,
            sizes_mx,
            offs_mx,
            w,
            s,
            b,
            eos_id=eos,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per,
            bits=4,
            group_size=32,
            out_dtype=mx.bfloat16,
        )
        mx.eval(ref, got)
        _assert_bit_exact(ref, got, f"eos pattern #{idx} ng={ngram_size}")


@_NEED_GPU
@pytest.mark.parametrize("param_dtype", [mx.int64, mx.uint64])
def test_gpu_ple_large_uint64_hash_wraparound_bit_exact(param_dtype: mx.Dtype):
    """Stress-test 64-bit multiplication overflow, bit-63 sign flip, and INT64_MIN."""

    ngram_size = 3
    heads_per = 4
    total_heads = (ngram_size - 1) * heads_per
    head_dim = 64
    eos = 151645

    sizes_l, offs_l, total_rows = _head_vocab_layout(128, total_heads, 0)
    sizes_np = np.array(sizes_l, dtype=np.int64)
    offs_np = np.array(offs_l, dtype=np.int64)

    # Deliberately craft huge multipliers that wrap past 2^63 and 2^64,
    # including a case where tok * mult == INT64_MIN (0x8000_0000_0000_0000).
    mult_u64 = np.array(
        [
            (1 << 62) + 987654321012345,   # 3 * mult flips bit 63 negative!
            (1 << 63) - 1,                 # max int64; tok * mult wraps modulo 2^64!
            (1 << 61) + 0x123456789ABCDEF, # large 62-bit multiplier
        ],
        dtype=np.uint64,
    )
    mult_i64 = mult_u64.view(np.int64)

    w, s, b = _make_synthetic_table(
        total_rows, head_dim, bits=4, group_size=32, src_dtype=mx.bfloat16, seed=314
    )

    # Craft tokens that trigger positive overflow, negative int64, and wrap-around.
    # Also test INT64_MIN directly in a second sub-case below.
    win_np = np.array(
        [[3, 248319, 3, 200000, 151645, 7, 131071, 248318, 2, 1, 0, 99999]],
        dtype=np.int32,
    )
    # Confirm our test inputs actually produce negative signed int64 hashes!
    with np.errstate(over="ignore"):
        mixed_check = (win_np[0, 2:].astype(np.int64) * mult_i64[0]) ^ (
            win_np[0, 1:-1].astype(np.int64) * mult_i64[1]
        )
    assert np.any(mixed_check < 0), "test must exercise negative signed int64 hash wrap-around"

    mult_mx = mx.array(mult_u64 if param_dtype == mx.uint64 else mult_i64, dtype=param_dtype)
    sizes_mx = mx.array(sizes_np, dtype=param_dtype)
    offs_mx = mx.array(offs_np, dtype=param_dtype)
    win_mx = mx.array(win_np, dtype=mx.int32)
    mx.eval(mult_mx, sizes_mx, offs_mx, win_mx)

    ref = _reference_ple_gather(
        win_np,
        mult_np=mult_i64,
        sizes_np=sizes_np,
        offs_np=offs_np,
        eos_id=eos,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        weight=w,
        scales=s,
        biases=b,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    got = gpu_ple_hash_gather_dequant(
        win_mx,
        mult_mx,
        sizes_mx,
        offs_mx,
        w,
        s,
        b,
        eos_id=eos,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    mx.eval(ref, got)
    _assert_bit_exact(ref, got, f"uint64 wraparound param_dtype={param_dtype}")

    # Explicit INT64_MIN (acc_u == 0x8000000000000000) check:
    # tok0 = 2, mult0 = 2^62 -> acc_u = 2^63 (INT64_MIN); tok1 = 0 -> XOR 0.
    mult_min_u64 = np.array([1 << 62, 1, 1], dtype=np.uint64)
    mult_min_i64 = mult_min_u64.view(np.int64)
    win_min_np = np.array([[0, 0, 2, 0]], dtype=np.int32)
    mult_min_mx = mx.array(
        mult_min_u64 if param_dtype == mx.uint64 else mult_min_i64,
        dtype=param_dtype,
    )
    ref_min = _reference_ple_gather(
        win_min_np,
        mult_np=mult_min_i64,
        sizes_np=sizes_np,
        offs_np=offs_np,
        eos_id=eos,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        weight=w,
        scales=s,
        biases=b,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    got_min = gpu_ple_hash_gather_dequant(
        mx.array(win_min_np, dtype=mx.int32),
        mult_min_mx,
        sizes_mx,
        offs_mx,
        w,
        s,
        b,
        eos_id=eos,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    mx.eval(ref_min, got_min)
    _assert_bit_exact(ref_min, got_min, f"INT64_MIN param_dtype={param_dtype}")


# ---------------------------------------------------------------------------
# 3. GpuResidentPLETable.from_sidecar, from_safetensors, pin_arrays & cache
# ---------------------------------------------------------------------------


@_NEED_GPU
@pytest.mark.parametrize(
    "bits,group_size,dtype_tag,mode",
    [
        (4, 32, "BF16", "planar"),
        (4, 64, "BF16", "planar"),
        (8, 64, "BF16", "planar"),
        (0, 32, "BF16", "planar"),
        (4, 32, "F16", "planar"),
        (4, 32, "BF16", "sharded"),
    ],
)
def test_gpu_resident_ple_table_from_sidecar_and_stateful_parity(
    tmp_path: Path,
    monkeypatch,
    bits: int,
    group_size: int,
    dtype_tag: str,
    mode: str,
):
    """Prove GpuResidentPLETable.from_sidecar matches NGramEmbedding + _SidecarGather bit-for-bit."""

    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    args = _tiny_ple_args(hidden_size=256, ple_embed_dim=2048, vocab_base=256)
    emb_ref = NGramEmbedding(args, ple_index=0)
    emb_gpu = NGramEmbedding(args, ple_index=0)
    n_rows = emb_ref.ngram_embedding.rows

    if mode == "sharded":
        n0 = n_rows // 2
        n1 = n_rows - n0
        p0 = tmp_path / "ngram-table-shard-0.safetensors"
        p1 = tmp_path / "ngram-table-shard-1.safetensors"
        _write_synthetic_ngram_safetensors(
            p0, n_rows=n0, head_dim=128, bits=bits, group_size=group_size, dtype_tag=dtype_tag, seed=11
        )
        _write_synthetic_ngram_safetensors(
            p1, n_rows=n1, head_dim=128, bits=bits, group_size=group_size, dtype_tag=dtype_tag, seed=22
        )
        emb_ref.ngram_embedding.attach_sidecar([p0, p1])
        emb_gpu.ngram_embedding.attach_sidecar([p0, p1])
    else:
        p = tmp_path / "ngram-table.safetensors"
        _write_synthetic_ngram_safetensors(
            p, n_rows=n_rows, head_dim=128, bits=bits, group_size=group_size, dtype_tag=dtype_tag, seed=33
        )
        emb_ref.ngram_embedding.attach_sidecar(p)
        emb_gpu.ngram_embedding.attach_sidecar(p)

    try:
        sidecar = emb_gpu.ngram_embedding._sidecar
        if mode == "sharded":
            est_total, est_max = estimate_sidecar_table_bytes([p0, p1])
            assert est_total == estimate_sidecar_table_bytes(sidecar)[0]
            assert est_total <= p0.stat().st_size + p1.stat().st_size
            assert (est_max < est_total) if bits > 0 else (est_max == est_total)
            assert should_use_gpu_ple([p0, p1], 1 * GIB, 64 * GIB) is True
        table = GpuResidentPLETable.from_sidecar(sidecar, emb_gpu)
        if mode == "sharded":
            assert table.load_kind == "mx_load_sharded"
        else:
            assert table.load_kind in ("mx_load_safetensors", "mmap_zero_copy")

        pins = table.pin_arrays()
        assert len(pins) == (4 if bits == 0 else 6)
        assert all(isinstance(arr, mx.array) and arr.nbytes > 0 for arr in pins)
        assert table.table_bytes == estimate_sidecar_table_bytes(sidecar)[0]

        receipt = table.receipt()
        assert receipt["gpu_resident"] is True
        assert receipt["pinned_arrays"] == len(pins)
        assert receipt["bits"] == bits

        cache_ref = [None, None, None, None]
        cache_gpu = [None, None, None, None]
        rng = np.random.default_rng(2026 + bits)
        for step, seq_len in enumerate((4, 1, 2, 8, 15, 64)):
            toks = rng.integers(0, 248320, size=(1, seq_len), dtype=np.int32)
            if seq_len >= 4:
                toks[0, seq_len // 2] = emb_ref.eos_id
            x_ids = mx.array(toks, dtype=mx.int32)
            mx.eval(x_ids)

            ref_out = emb_ref(x_ids, cache_ref, 3)
            got_out = table.forward_cache(x_ids, cache_gpu, 3)
            mx.eval(ref_out, got_out, cache_ref[3], cache_gpu[3])

            _assert_bit_exact(
                ref_out,
                got_out,
                f"from_sidecar step={step} S={seq_len} bits={bits} gs={group_size} {mode}",
            )
            _assert_bit_exact(cache_ref[3], cache_gpu[3], f"cache history step={step}")
    finally:
        emb_ref.ngram_embedding.close()
        emb_gpu.ngram_embedding.close()


@_NEED_GPU
def test_gpu_resident_ple_table_numpy_memmap_fallback():
    """Verify from_sidecar handles in-memory NumPy _maps sidecars without a safetensors path."""

    args = _tiny_ple_args(hidden_size=128, ple_embed_dim=1024, vocab_base=128)
    emb = NGramEmbedding(args, ple_index=0)
    n_rows = emb.ngram_embedding.rows
    w, s, b = _make_synthetic_table(
        n_rows, 64, bits=4, group_size=32, src_dtype=mx.bfloat16, seed=91
    )
    mock_sidecar = SimpleNamespace(
        bits=4,
        group_size=32,
        row_layout="interleaved",
        _maps={
            "weight": (np.asarray(w, dtype=np.uint32), "U32"),
            "scales": (np.asarray(s.view(mx.uint16), dtype=np.uint16), "BF16"),
            "biases": (np.asarray(b.view(mx.uint16), dtype=np.uint16), "BF16"),
        },
    )
    table = GpuResidentPLETable.from_sidecar(mock_sidecar, emb)
    assert table.load_kind == "numpy_memmap"
    assert len(table.pin_arrays()) == 6

    win_np = np.array([[emb.eos_id, 42, 100, 200, 300, 400]], dtype=np.int32)
    ref = _reference_ple_gather(
        win_np,
        mult_np=np.asarray(emb.layer_multipliers, dtype=np.int64),
        sizes_np=np.asarray(emb.ngram_heads_vocab_sizes, dtype=np.int64),
        offs_np=np.asarray(emb.ngram_heads_offsets, dtype=np.int64),
        eos_id=int(emb.eos_id),
        ngram_size=int(emb.ngram_size),
        heads_per_ngram=int(emb.heads_per_ngram),
        weight=w,
        scales=s,
        biases=b,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    got = table(mx.array(win_np, dtype=mx.int32))
    mx.eval(ref, got)
    _assert_bit_exact(ref, got, "numpy_memmap fallback")


# ---------------------------------------------------------------------------
# 4. mx.compile compatibility (0 graph breaks, static shapes, deterministic)
# ---------------------------------------------------------------------------


@_NEED_GPU
@pytest.mark.parametrize("bits,group_size", [(4, 32), (8, 64), (0, 32)])
@pytest.mark.parametrize("seq_len", [1, 4, 15])
def test_gpu_ple_mx_compile_zero_breaks_and_deterministic(
    tmp_path: Path, bits: int, group_size: int, seq_len: int
):
    """Verify mx.compile traces cleanly with zero graph breaks and bit-exact determinism."""

    args = _tiny_ple_args(hidden_size=256, ple_embed_dim=2048, vocab_base=128)
    emb = NGramEmbedding(args, ple_index=0)
    n_rows = emb.ngram_embedding.rows
    p = tmp_path / f"table_b{bits}_g{group_size}.safetensors"
    _write_synthetic_ngram_safetensors(
        p, n_rows=n_rows, head_dim=128, bits=bits, group_size=group_size, dtype_tag="BF16", seed=505
    )
    table = GpuResidentPLETable.from_safetensors(p, emb)

    trace_calls = [0]

    @mx.compile
    def compiled_verify_step(input_ids: mx.array, prev_tokens: mx.array):
        trace_calls[0] += 1
        return table.gather_with_history(
            input_ids, prev_tokens, out_dtype=mx.bfloat16, flatten_heads=True
        )

    rng = np.random.default_rng(888 + seq_len + bits)
    prev = mx.full((1, table.context_len), table.eos_id, dtype=mx.int64)
    mx.eval(prev)

    for step in range(4):
        toks = rng.integers(0, 248320, size=(1, seq_len), dtype=np.int32)
        if step == 2:
            toks[0, 0] = table.eos_id
        ids = mx.array(toks, dtype=mx.int32)
        mx.eval(ids)

        c_emb1, c_hist1 = compiled_verify_step(ids, prev)
        c_emb2, c_hist2 = compiled_verify_step(ids, prev)
        e_emb, e_hist = table.gather_with_history(
            ids, prev, out_dtype=mx.bfloat16, flatten_heads=True
        )
        mx.eval(c_emb1, c_hist1, c_emb2, c_hist2, e_emb, e_hist)

        assert c_emb1.shape == (1, seq_len, table.ple_embed_dim)
        assert c_hist1.shape == (1, table.context_len)
        _assert_bit_exact(e_emb, c_emb1, f"compiled vs eager step={step}")
        _assert_bit_exact(c_emb1, c_emb2, f"compiled determinism step={step}")
        _assert_bit_exact(e_hist, c_hist1, f"compiled hist vs eager step={step}")
        _assert_bit_exact(c_hist1, c_hist2, f"compiled hist determinism step={step}")
        prev = c_hist1

    # Static shape across 8 invocations must trace exactly once (0 graph breaks / retraces).
    assert trace_calls[0] == 1, f"expected 1 mx.compile trace, got {trace_calls[0]}"


# ---------------------------------------------------------------------------
# 5. Memory-aware auto admission tests (16, 32, 48, 64, 96, 128, 512 GB Macs)
# ---------------------------------------------------------------------------


def _mock_sidecar(table_gib: float, *, bits: int = 4, weight_fraction: float = 0.8) -> SimpleNamespace:
    total = int(round(table_gib * GIB))
    max_t = int(round(total * weight_fraction))
    return SimpleNamespace(bits=bits, group_size=32, table_bytes=total, max_tensor_bytes=max_t)


@pytest.mark.parametrize(
    "ram_gb,expected",
    [
        (16, False),
        (32, False),
        (48, False),
        (64, True),
        (96, True),
        (128, True),
        (512, True),
    ],
)
def test_should_use_gpu_ple_35b_across_mac_profiles(monkeypatch, ram_gb: int, expected: bool):
    """35B pack (20.2 GiB weights + 11.9 GiB PLE table) across 16..512 GB Mac tiers."""

    monkeypatch.delenv("MTPLX_PLE_GPU", raising=False)
    sidecar = _mock_sidecar(11.9)
    weights = int(round(20.2 * GIB))
    kv = int(round(4.0 * GIB))

    decision = gpu_ple_admission_decision(sidecar, weights, ram_gb * GIB, kv_bytes=kv)
    assert isinstance(decision, GPUPLEAdmission)
    assert decision.admitted is expected
    assert should_use_gpu_ple(sidecar, weights, ram_gb * GIB, kv_bytes=kv) is expected
    assert decision.reason == ("admitted_auto" if expected else "exceeds_working_set")


def test_should_use_gpu_ple_flash_next_bare_speed_and_quality_tiers(monkeypatch):
    """Flash-Next (~29.8 GiB table): Bare-Speed fits 128 GB safely, Quality stays SSD on 128 GB."""

    monkeypatch.delenv("MTPLX_PLE_GPU", raising=False)
    fn_table = _mock_sidecar(29.8)
    bare_weights = int(round(45.0 * GIB))
    quality_weights = int(round(69.0 * GIB))

    # 16/32/64 GB Macs: always SSD streaming for Flash-Next.
    for ram_gb in (16, 32, 64):
        assert should_use_gpu_ple(fn_table, bare_weights, ram_gb * GIB) is False

    # 128 GB Mac (working_set = 96 GiB, headroom = 16 GiB):
    # Bare-Speed (45.0 + 29.8 + 16.0 + 4.0 KV = 94.8 <= 96.0) fits safely!
    assert should_use_gpu_ple(fn_table, bare_weights, 128 * GIB, kv_bytes=4 * GIB) is True
    # Bare-Speed with huge 8 GiB KV reservation (98.8 > 96.0) falls back to SSD safely!
    assert should_use_gpu_ple(fn_table, bare_weights, 128 * GIB, kv_bytes=8 * GIB) is False
    # Optimized-Quality (69.0 + 29.8 + 16.0 = 114.8 > 96.0) stays SSD streaming!
    assert should_use_gpu_ple(fn_table, quality_weights, 128 * GIB) is False

    # 512 GB Mac (working_set = 384 GiB): both Bare-Speed and Optimized-Quality fit easily!
    assert should_use_gpu_ple(fn_table, bare_weights, 512 * GIB, kv_bytes=16 * GIB) is True
    assert should_use_gpu_ple(fn_table, quality_weights, 512 * GIB, kv_bytes=16 * GIB) is True


def test_should_use_gpu_ple_env_override_and_safety_guards(monkeypatch):
    """Verify MTPLX_PLE_GPU=0|1|auto, maxBufferLength guard, and invalid inputs."""

    sidecar_35b = _mock_sidecar(11.9)
    weights_35b = int(round(20.2 * GIB))

    # MTPLX_PLE_GPU=0 forces SSD streaming even on a 512 GB Mac.
    monkeypatch.setenv("MTPLX_PLE_GPU", "0")
    d0 = gpu_ple_admission_decision(sidecar_35b, weights_35b, 512 * GIB)
    assert d0.admitted is False
    assert d0.reason == "disabled_by_env"
    assert should_use_gpu_ple(sidecar_35b, weights_35b, 512 * GIB) is False

    # MTPLX_PLE_GPU=1 forces GPU residency even on a 32 GB Mac (unless hardware limit hit).
    monkeypatch.setenv("MTPLX_PLE_GPU", "1")
    d1 = gpu_ple_admission_decision(sidecar_35b, weights_35b, 32 * GIB)
    assert d1.admitted is True
    assert d1.reason == "forced_on"

    # Hardware maxBufferLength is ALWAYS respected (even under MTPLX_PLE_GPU=1).
    d_buf = gpu_ple_admission_decision(
        sidecar_35b, weights_35b, 512 * GIB, max_buffer_length=8 * GIB
    )
    assert d_buf.admitted is False
    assert d_buf.reason == "exceeds_max_buffer_length"

    # No sidecar / unsupported bits / unknown RAM fail safely.
    monkeypatch.setenv("MTPLX_PLE_GPU", "auto")
    assert gpu_ple_admission_decision(None, weights_35b, 128 * GIB).reason == "no_sidecar"
    bad_bits = SimpleNamespace(bits=3, group_size=32, table_bytes=GIB)
    assert gpu_ple_admission_decision(bad_bits, weights_35b, 128 * GIB).reason == "unsupported_bits:3"
    assert gpu_ple_admission_decision(sidecar_35b, weights_35b, 0).reason == "ram_unknown"

    # Parse validation.
    assert parse_ple_gpu_mode("auto") == "auto"
    assert parse_ple_gpu_mode("1") == "on"
    assert parse_ple_gpu_mode("0") == "off"
    with pytest.raises(ValueError):
        parse_ple_gpu_mode("maybe")

    # Sanity-check tier helpers.
    assert recommended_working_set_bytes(16 * GIB) == 12 * GIB
    assert recommended_working_set_bytes(64 * GIB) == 48 * GIB
    assert recommended_working_set_bytes(128 * GIB) == 96 * GIB
    assert recommended_working_set_bytes(512 * GIB) == 384 * GIB
    assert default_gpu_ple_headroom_bytes(64 * GIB) == 8 * GIB
    assert default_gpu_ple_headroom_bytes(128 * GIB) == 16 * GIB
    assert default_gpu_ple_headroom_bytes(512 * GIB) == 16 * GIB


def test_gpu_ple_admission_memory_limit_kib_gib_raw_bytes_match(monkeypatch):
    """MTPLX_MEMORY_LIMIT_BYTES delegates to memory_plan.parse_memory_limit_bytes so
    KiB/MiB/GiB/KB/MB/GB and raw byte integers yield identical admission decisions."""

    monkeypatch.delenv("MTPLX_PLE_GPU", raising=False)
    sidecar = _mock_sidecar(11.9)
    weights = int(round(20.2 * GIB))

    # 16 GiB limit expressed in KiB, MiB, GiB, GB, G, and raw bytes -> identical rejection.
    decisions_16g = []
    for raw in ("16777216KiB", "16777216KB", "16384MiB", "16GiB", "16GB", "16G", str(16 * GIB)):
        monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", raw)
        d = gpu_ple_admission_decision(sidecar, weights, 128 * GIB, kv_bytes=4 * GIB)
        assert d.working_set_bytes == 16 * GIB, raw
        assert d.admitted is False, raw
        assert d.reason == "exceeds_working_set", raw
        decisions_16g.append(d)
    assert all(d == decisions_16g[0] for d in decisions_16g[1:])

    # 64 GiB limit expressed in KiB, GiB, and raw bytes -> identical admission.
    decisions_64g = []
    for raw in ("67108864KiB", "64GiB", str(64 * GIB)):
        monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", raw)
        d = gpu_ple_admission_decision(sidecar, weights, 128 * GIB, kv_bytes=4 * GIB)
        assert d.working_set_bytes == 64 * GIB, raw
        assert d.admitted is True, raw
        assert d.reason == "admitted_auto", raw
        decisions_64g.append(d)
    assert all(d == decisions_64g[0] for d in decisions_64g[1:])


@_NEED_GPU
def test_gpu_ple_prefill_large_s_and_empty_s():
    """Verify prefill S=257 (>16) and empty S=0 work cleanly and bit-exactly."""

    ngram_size = 3
    heads_per = 8
    total_heads = (ngram_size - 1) * heads_per
    head_dim = 128
    eos_id = 151645

    mult_np = np.array(_build_layer_multipliers(248320, ngram_size, 0, 777), dtype=np.int64)
    sizes_l, offs_l, total_rows = _head_vocab_layout(128, total_heads, 0)
    sizes_np = np.array(sizes_l, dtype=np.int64)
    offs_np = np.array(offs_l, dtype=np.int64)

    w, s, b = _make_synthetic_table(
        total_rows, head_dim, bits=4, group_size=32, src_dtype=mx.bfloat16, seed=777
    )
    mult_mx = mx.array(mult_np, dtype=mx.int64)
    sizes_mx = mx.array(sizes_np, dtype=mx.int64)
    offs_mx = mx.array(offs_np, dtype=mx.int64)

    # Prefill S = 257 with multiple EOS segment resets.
    rng = np.random.default_rng(257)
    win_np = rng.integers(0, 248320, size=(1, 257 + ngram_size - 1), dtype=np.int32)
    win_np[0, [0, 31, 32, 128, 255]] = eos_id
    win_mx = mx.array(win_np, dtype=mx.int32)
    ref = _reference_ple_gather(
        win_np,
        mult_np=mult_np,
        sizes_np=sizes_np,
        offs_np=offs_np,
        eos_id=eos_id,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        weight=w,
        scales=s,
        biases=b,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    got = gpu_ple_hash_gather_dequant(
        win_mx,
        mult_mx,
        sizes_mx,
        offs_mx,
        w,
        s,
        b,
        eos_id=eos_id,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    mx.eval(ref, got)
    assert got.shape == (1, 257, total_heads, head_dim)
    _assert_bit_exact(ref, got, "prefill S=257")

    # Empty S = 0.
    empty_win = mx.zeros((1, ngram_size - 1), dtype=mx.int32)
    empty_out = gpu_ple_hash_gather_dequant(
        empty_win,
        mult_mx,
        sizes_mx,
        offs_mx,
        w,
        s,
        b,
        eos_id=eos_id,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per,
        bits=4,
        group_size=32,
        out_dtype=mx.bfloat16,
    )
    mx.eval(empty_out)
    assert empty_out.shape == (1, 0, total_heads, head_dim)
    assert empty_out.dtype == mx.bfloat16


@_NEED_GPU
def test_gpu_ple_replay_site_pinning_and_module_weights(tmp_path: Path, monkeypatch):
    """Verify table.pin_arrays() integrates cleanly with sites.module_weights and ReplaySite."""

    from mtplx.engine import runtime as engine_runtime
    from mtplx.engine.site import ReplaySite
    from mtplx.engine.sites import module_weights

    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    args = _tiny_ple_args(hidden_size=256, ple_embed_dim=2048, vocab_base=128)
    emb = NGramEmbedding(args, ple_index=0)
    p = tmp_path / "ngram-table.safetensors"
    _write_synthetic_ngram_safetensors(
        p, n_rows=emb.ngram_embedding.rows, head_dim=128, bits=4, group_size=32, seed=606
    )
    emb.ngram_embedding.attach_sidecar(p)
    try:
        sidecar = emb.ngram_embedding._sidecar
        assert should_use_gpu_ple(sidecar, 1 * GIB, 64 * GIB) is True
        table = GpuResidentPLETable.from_sidecar(sidecar, emb)
        # Attaching pin_arrays() to _v3_pack makes sites.module_weights pin all 6 buffers automatically.
        emb._v3_pack = table.pin_arrays()
        pinned = module_weights(emb)
        pinned_ids = {id(arr) for arr in pinned}
        for arr in table.pin_arrays():
            assert id(arr) in pinned_ids

        # If the compiled native ReplaySite engine is available, prove full native 1-CB replay!
        if engine_runtime.available() and engine_runtime.mode() != "0":
            site = ReplaySite("test.gpu_ple_gather", fence_strided=False)
            site.pin(list(table.pin_arrays()))

            @mx.compile
            def step_fn(input_ids: mx.array, prev_tokens: mx.array):
                emb_out, next_hist = table.gather_with_history(
                    input_ids, prev_tokens, out_dtype=mx.bfloat16, flatten_heads=True
                )
                return emb_out, next_hist

            rng = np.random.default_rng(606)
            prev = mx.full((1, table.context_len), table.eos_id, dtype=mx.int64)
            mx.eval(prev)
            native_hits = 0
            for i in range(40):
                ids = mx.array(rng.integers(0, 248320, size=(1, 4), dtype=np.int32))
                mx.eval(ids, prev)
                ticket = site.begin(("S4",), [ids, prev], quiet=False)
                if ticket is not None and ticket.native:
                    got_emb, got_hist = ticket.outputs
                    native_hits += 1
                else:
                    got_emb, got_hist = step_fn(ids, prev)
                if ticket is not None:
                    ticket.finish([got_emb, got_hist])
                ref_emb, ref_hist = table.gather_with_history(
                    ids, prev, out_dtype=mx.bfloat16, flatten_heads=True
                )
                mx.eval(got_emb, got_hist, ref_emb, ref_hist)
                _assert_bit_exact(ref_emb, got_emb, f"ReplaySite step={i}")
                _assert_bit_exact(ref_hist, got_hist, f"ReplaySite hist step={i}")
                prev = got_hist
            assert native_hits > 0, f"expected native ReplaySite hits, report={site.report()}"
    finally:
        emb.ngram_embedding.close()

