# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests and microbenchmark for native mtplx._engine.PleSsdTable (Class A exact)."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import struct
import sys
import time

import mlx.core as mx
import numpy as np
import pytest

from mtplx import ngram_row_layout
from mtplx import ple_row_gather
from mtplx.engine import runtime as engine_runtime
from mtplx.kernels.ple_fast_decode import cpu_dequantize_ple_rows_np

F_NOCACHE = 48  # macOS fcntl flag to bypass unified buffer cache on write


def _write_safetensors_raw(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
    *,
    nocache: bool = False,
) -> tuple[dict, int]:
    """Write a raw safetensors file supporting BF16/F16/F32/U32 directly."""

    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    cursor = 0
    payloads: list[bytes] = []
    for name, (dtype_tag, shape, raw) in tensors.items():
        nbytes = len(raw)
        header[name] = {
            "dtype": dtype_tag,
            "shape": [int(x) for x in shape],
            "data_offsets": [cursor, cursor + nbytes],
        }
        payloads.append(raw)
        cursor += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    prefix = struct.pack("<Q", len(hdr_bytes))
    data_start = 8 + len(hdr_bytes)

    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        if nocache and sys.platform == "darwin":
            fcntl.fcntl(fd, F_NOCACHE, 1)
        os.write(fd, prefix)
        os.write(fd, hdr_bytes)
        for chunk in payloads:
            mv = memoryview(chunk)
            sent = 0
            while sent < len(mv):
                sent += os.write(fd, mv[sent:])
    finally:
        os.close(fd)
    return header, data_start


def _make_quant_fixture(
    path: Path,
    *,
    num_rows: int,
    dim: int,
    bits: int,
    group_size: int,
    dtype_tag: str,
    seed: int = 17,
    nocache: bool = False,
):
    rng = np.random.default_rng(seed)
    w_cols = (dim * bits) // 32
    g_cols = dim // group_size
    w_np = rng.integers(0, 2**32, size=(num_rows, w_cols), dtype=np.uint32)

    s_f32 = rng.normal(0.0, 1.75, size=(num_rows, g_cols)).astype(np.float32)
    b_f32 = rng.normal(0.0, 1.75, size=(num_rows, g_cols)).astype(np.float32)
    # Seed edge finite cases (zeros, negative zero, tiny subnormal-adjacent, large normal).
    if num_rows >= 4:
        s_f32[0, :] = 0.0
        b_f32[0, :] = -0.0
        s_f32[1, :] = -3.125
        b_f32[1, :] = 0.0009765625
        s_f32[2, :] = 1e-4
        b_f32[2, :] = -1e-4
        s_f32[3, :] = 256.0
        b_f32[3, :] = -1024.0

    if dtype_tag == "BF16":
        s_mx = mx.array(s_f32).astype(mx.bfloat16)
        b_mx = mx.array(b_f32).astype(mx.bfloat16)
        mx.eval(s_mx, b_mx)
        s_np = np.ascontiguousarray(np.asarray(s_mx.view(mx.uint16)), dtype=np.uint16)
        b_np = np.ascontiguousarray(np.asarray(b_mx.view(mx.uint16)), dtype=np.uint16)
    elif dtype_tag == "F16":
        s_mx = mx.array(s_f32).astype(mx.float16)
        b_mx = mx.array(b_f32).astype(mx.float16)
        mx.eval(s_mx, b_mx)
        s_np = np.ascontiguousarray(np.asarray(s_mx.view(mx.uint16)), dtype=np.uint16)
        b_np = np.ascontiguousarray(np.asarray(b_mx.view(mx.uint16)), dtype=np.uint16)
    elif dtype_tag == "F32":
        s_np = np.ascontiguousarray(s_f32, dtype=np.float32)
        b_np = np.ascontiguousarray(b_f32, dtype=np.float32)
    else:
        raise ValueError(dtype_tag)

    hdr, data_start = _write_safetensors_raw(
        path,
        {
            "ngram.weight": ("U32", w_np.shape, w_np.tobytes()),
            "ngram.scales": (dtype_tag, s_np.shape, s_np.tobytes()),
            "ngram.biases": (dtype_tag, b_np.shape, b_np.tobytes()),
        },
        metadata={
            "ngram_bits": str(bits),
            "ngram_group_size": str(group_size),
            "rows": str(num_rows),
            "dim": str(dim),
        },
        nocache=nocache,
    )
    entries = {
        k.removeprefix("ngram."): (hdr[k], data_start)
        for k in ("ngram.weight", "ngram.scales", "ngram.biases")
    }
    return hdr, data_start, entries, w_np, s_np, b_np


def _mlx_dequant_ref(
    w_rows: np.ndarray,
    s_rows: np.ndarray,
    b_rows: np.ndarray,
    *,
    bits: int,
    group_size: int,
    src_tag: str,
    out_tag: str,
) -> np.ndarray:
    """Bit-exact MLX GPU mx.dequantize reference returned as raw uint16 or float32."""

    w_mx = mx.array(w_rows)
    if src_tag == "BF16":
        s_mx = mx.array(s_rows).view(mx.bfloat16)
        b_mx = mx.array(b_rows).view(mx.bfloat16)
    elif src_tag == "F16":
        s_mx = mx.array(s_rows).view(mx.float16)
        b_mx = mx.array(b_rows).view(mx.float16)
    else:
        s_mx = mx.array(s_rows)
        b_mx = mx.array(b_rows)
    dq = mx.dequantize(w_mx, s_mx, b_mx, group_size=group_size, bits=bits, stream=mx.gpu)
    if out_tag == "BF16":
        dq = dq.astype(mx.bfloat16).view(mx.uint16)
    elif out_tag == "F16":
        dq = dq.astype(mx.float16)
    else:
        dq = dq.astype(mx.float32)
    mx.eval(dq)
    return np.asarray(dq)


def test_engine_exports_ple_ssd_table():
    mod = engine_runtime.native_module()
    assert getattr(mod, "SUPPORTS_PLE_SSD_TABLE", False) is True
    assert hasattr(mod, "PleSsdTable")
    assert hasattr(mod, "PleAsyncHandle")


@pytest.mark.parametrize(
    "bits,group_size,dim,dtype_tag",
    [
        (4, 32, 128, "BF16"),
        (4, 32, 128, "F16"),
        (4, 32, 128, "F32"),
        (4, 64, 128, "BF16"),
        (4, 64, 128, "F16"),
        (4, 128, 256, "BF16"),
        (4, 128, 256, "F16"),
        (8, 64, 128, "BF16"),
        (8, 64, 128, "F16"),
        (8, 64, 128, "F32"),
        (2, 32, 128, "BF16"),
        (2, 32, 128, "F16"),
    ],
)
@pytest.mark.parametrize("pin_metadata", [True, False])
def test_bit_exact_gather_and_neon_dequant(
    tmp_path: Path, bits: int, group_size: int, dim: int, dtype_tag: str, pin_metadata: bool
):
    mod = engine_runtime.native_module()
    num_rows = 1024
    path = tmp_path / f"ng_b{bits}_g{group_size}_{dtype_tag}_{int(pin_metadata)}.safetensors"
    hdr, data_start, _entries, w_gt, s_gt, b_gt = _make_quant_fixture(
        path,
        num_rows=num_rows,
        dim=dim,
        bits=bits,
        group_size=group_size,
        dtype_tag=dtype_tag,
        seed=100 + bits * 7 + group_size,
    )
    w_info = hdr["ngram.weight"]
    s_info = hdr["ngram.scales"]
    b_info = hdr["ngram.biases"]
    tbl = mod.PleSsdTable(
        str(path),
        data_start + w_info["data_offsets"][0],
        w_info["data_offsets"][1] - w_info["data_offsets"][0],
        w_gt.shape[1] * 4,
        num_rows,
        dim,
        bits,
        group_size,
        data_start + s_info["data_offsets"][0],
        s_info["data_offsets"][1] - s_info["data_offsets"][0],
        data_start + b_info["data_offsets"][0],
        b_info["data_offsets"][1] - b_info["data_offsets"][0],
        dtype_tag.lower(),
        pin_metadata,
    )
    try:
        expected_pinned = (s_gt.nbytes + b_gt.nbytes) if pin_metadata else 0
        assert tbl.pinned_meta_bytes == expected_pinned
        assert tbl.stats()["pinned_meta_bytes"] == expected_pinned
        assert tbl.pin_metadata is pin_metadata

        rng = np.random.default_rng(999)
        cases = [
            ("empty", np.array([], dtype=np.int64)),
            ("single", np.array([0], dtype=np.int64)),
            ("edge_rows", np.array([3, 0, 2, 1], dtype=np.int64)),
            ("unique_small", np.array([1023, 512, 7, 0, 99, 42, 300, 15], dtype=np.int64)),
            ("dup_small", np.array([12, 0, 12, 1023, 0, 12, 5, 5, 1, 1023], dtype=np.int64)),
            ("prefill_4096", rng.integers(0, num_rows, size=4096, dtype=np.int64)),
        ]
        for label, ids in cases:
            got_w, got_s, got_b = tbl.gather_u4_sync(ids)
            assert got_w.tobytes() == w_gt[ids].tobytes(), f"{label} weight mismatch"
            assert got_s.tobytes() == s_gt[ids].tobytes(), f"{label} scales mismatch"
            assert got_b.tobytes() == b_gt[ids].tobytes(), f"{label} biases mismatch"

            if ids.size == 0:
                dq_f16 = tbl.gather_dequant_f16_sync(ids)
                dq_bf16 = tbl.gather_dequant_bf16_sync(ids)
                dq_mlx = tbl.gather_dequant_mlx_sync(ids)
                assert dq_f16.shape == (0, dim) and dq_f16.dtype == np.float16
                assert dq_bf16.shape == (0, dim) and dq_bf16.dtype == np.uint16
                assert tuple(dq_mlx.shape) == (0, dim)
                continue

            # Native F16 dequant matches mx.dequantize(...).astype(mx.float16) bit-for-bit.
            got_f16 = tbl.gather_dequant_f16_sync(ids)
            ref_f16 = _mlx_dequant_ref(
                w_gt[ids], s_gt[ids], b_gt[ids],
                bits=bits, group_size=group_size, src_tag=dtype_tag, out_tag="F16",
            )
            assert got_f16.dtype == np.float16
            assert got_f16.view(np.uint16).tobytes() == ref_f16.view(np.uint16).tobytes(), (
                f"{label} f16 bit mismatch"
            )

            # Native BF16 dequant matches mx.dequantize(...).astype(mx.bfloat16) bit-for-bit.
            got_bf16 = tbl.gather_dequant_bf16_sync(ids)
            ref_bf16 = _mlx_dequant_ref(
                w_gt[ids], s_gt[ids], b_gt[ids],
                bits=bits, group_size=group_size, src_tag=dtype_tag, out_tag="BF16",
            )
            assert got_bf16.dtype == np.uint16
            assert got_bf16.tobytes() == ref_bf16.tobytes(), f"{label} bf16 bit mismatch"

            # Native F32 dequant matches mx.dequantize(...).astype(mx.float32) bit-for-bit.
            got_f32 = tbl.gather_dequant_sync(ids, out_dtype="f32")
            ref_f32 = _mlx_dequant_ref(
                w_gt[ids], s_gt[ids], b_gt[ids],
                bits=bits, group_size=group_size, src_tag=dtype_tag, out_tag="F32",
            )
            assert got_f32.dtype == np.float32
            assert got_f32.view(np.uint32).tobytes() == ref_f32.view(np.uint32).tobytes(), (
                f"{label} f32 bit mismatch"
            )

            # Cross-check against existing cpu_dequantize_ple_rows_np for BF16/F16.
            if dtype_tag in ("BF16", "F16") and ids.size <= 64:
                ref_cpu_u16, _dt = cpu_dequantize_ple_rows_np(
                    w_gt[ids], s_gt[ids], b_gt[ids],
                    bits=bits, group_size=group_size, dtype_tag=dtype_tag,
                )
                got_native = tbl.gather_dequant_sync(ids)
                assert got_native.view(np.uint16).tobytes() == ref_cpu_u16.tobytes()

            # Zero-copy unified-memory MLX output matches exact dtype and bits.
            got_mlx = tbl.gather_dequant_mlx_sync(ids)
            mx.eval(got_mlx)
            if dtype_tag == "BF16":
                assert got_mlx.dtype == mx.bfloat16
                assert np.asarray(got_mlx.view(mx.uint16)).tobytes() == ref_bf16.tobytes()
            elif dtype_tag == "F16":
                assert got_mlx.dtype == mx.float16
                assert (
                    np.asarray(got_mlx.view(mx.uint16)).tobytes()
                    == ref_f16.view(np.uint16).tobytes()
                )
            else:
                assert got_mlx.dtype == mx.float32
                assert (
                    np.asarray(got_mlx.view(mx.uint32)).tobytes()
                    == ref_f32.view(np.uint32).tobytes()
                )
    finally:
        tbl.close()
    assert tbl.closed is True
    assert tbl.pinned_meta_bytes == 0


def test_input_id_dtypes_strided_and_preallocated_buffers(tmp_path: Path):
    path = tmp_path / "inputs.safetensors"
    _hdr, _ds, _entries, w_gt, s_gt, b_gt = _make_quant_fixture(
        path, num_rows=256, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=55
    )
    with ple_row_gather.open_native_ple_table_from_safetensors(path, pin_metadata=True) as tbl:
        base = np.array([255, 0, 17, 17, 128, 3, 99, 64], dtype=np.int64)
        for variant in (
            base,
            base.astype(np.int32),
            base.astype(np.uint32),
            base.astype(np.uint64),
            base.reshape(2, 4),
            np.repeat(base, 2)[::2],  # non-contiguous strided
            base.tolist(),
        ):
            w, s, b = tbl.gather_u4_sync(variant)
            assert w.tobytes() == w_gt[base].tobytes()
            assert s.tobytes() == s_gt[base].tobytes()
            assert b.tobytes() == b_gt[base].tobytes()

        # Pre-allocated writable NumPy output buffers (zero-copy in place).
        out_w = np.empty((len(base), w_gt.shape[1]), dtype=np.uint32)
        out_s = np.empty((len(base), s_gt.shape[1]), dtype=np.uint16)
        out_b = np.empty((len(base), b_gt.shape[1]), dtype=np.uint16)
        rw, rs, rb = tbl.gather_batch(base, out_weight=out_w, out_scales=out_s, out_biases=out_b)
        assert rw is out_w and rs is out_s and rb is out_b
        assert out_w.tobytes() == w_gt[base].tobytes()
        assert out_s.tobytes() == s_gt[base].tobytes()
        assert out_b.tobytes() == b_gt[base].tobytes()

        # Pre-allocated evaluated MLX shared buffers (zero-copy unified RAM).
        mx_w = mx.zeros((len(base), w_gt.shape[1]), dtype=mx.uint32)
        mx_s = mx.zeros((len(base), s_gt.shape[1]), dtype=mx.uint16)
        mx_b = mx.zeros((len(base), b_gt.shape[1]), dtype=mx.uint16)
        mx.eval(mx_w, mx_s, mx_b)
        tbl.gather_batch(base, out_weight=mx_w, out_scales=mx_s, out_biases=mx_b)
        assert np.asarray(mx_w).tobytes() == w_gt[base].tobytes()
        assert np.asarray(mx_s).tobytes() == s_gt[base].tobytes()
        assert np.asarray(mx_b).tobytes() == b_gt[base].tobytes()

        # Pre-allocated dequant output buffer.
        out_dq = np.empty((len(base), 128), dtype=np.uint16)
        ret = tbl.gather_dequant_sync(base, out_dtype="bf16", out=out_dq)
        assert ret is out_dq
        ref = _mlx_dequant_ref(
            w_gt[base], s_gt[base], b_gt[base],
            bits=4, group_size=32, src_tag="BF16", out_tag="BF16",
        )
        assert out_dq.tobytes() == ref.tobytes()


def test_stage_async_concurrency_and_close_safety(tmp_path: Path):
    path = tmp_path / "async.safetensors"
    _hdr, _ds, _entries, w_gt, s_gt, b_gt = _make_quant_fixture(
        path, num_rows=2048, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=77
    )
    tbl = ple_row_gather.open_native_ple_table_from_safetensors(path, pin_metadata=True)
    other = ple_row_gather.open_native_ple_table_from_safetensors(path, pin_metadata=False)
    try:
        rng = np.random.default_rng(314)
        batches = [rng.integers(0, 2048, size=512 if i % 2 == 0 else 24, dtype=np.int64) for i in range(8)]
        expected = [arr.copy() for arr in batches]

        # Launch concurrent raw and dequant async jobs, then mutate caller arrays immediately.
        raw_handles = []
        dq_handles = []
        for arr in batches:
            raw_handles.append(tbl.stage_async(arr, dequant=False))
            dq_handles.append(tbl.stage_async(arr, dequant=True, out_dtype="f16"))
            arr[:] = 0  # must not affect in-flight GCD tasks

        # Wrong-table join fails cleanly without consuming the handle.
        with pytest.raises(ValueError, match="different table"):
            other.join(raw_handles[0])

        for idx, (rh, dh, exp_ids) in enumerate(zip(raw_handles, dq_handles, expected)):
            gw, gs, gb = tbl.join(rh)
            assert rh.joined is True
            assert gw.tobytes() == w_gt[exp_ids].tobytes(), f"async raw batch {idx}"
            assert gs.tobytes() == s_gt[exp_ids].tobytes()
            assert gb.tobytes() == b_gt[exp_ids].tobytes()

            gdq = tbl.join(dh)
            ref_f16 = _mlx_dequant_ref(
                w_gt[exp_ids], s_gt[exp_ids], b_gt[exp_ids],
                bits=4, group_size=32, src_tag="BF16", out_tag="F16",
            )
            assert gdq.dtype == np.float16
            assert gdq.view(np.uint16).tobytes() == ref_f16.view(np.uint16).tobytes()

        with pytest.raises(ValueError, match="already joined"):
            tbl.join(raw_handles[0])

        # Async out-of-bounds propagates cleanly on join.
        bad_h = tbl.stage_async(np.array([1, 2048], dtype=np.int64))
        with pytest.raises(IndexError):
            tbl.join(bad_h)

        # Unjoined in-flight handles + immediate close() must drain safely without crashing.
        dangling = [tbl.stage_async(exp_ids, dequant=(i % 2 == 1)) for i, exp_ids in enumerate(expected)]
        tbl.close()
        assert tbl.closed is True
        assert tbl.stats()["async_calls"] == len(batches) * 2 + 1 + len(dangling)
        del dangling
    finally:
        tbl.close()
        other.close()


def test_bounds_checks_and_invalid_configs(tmp_path: Path):
    mod = engine_runtime.native_module()
    path = tmp_path / "bounds.safetensors"
    hdr, data_start, _entries, w_gt, _s_gt, _b_gt = _make_quant_fixture(
        path, num_rows=64, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=11
    )
    w_info = hdr["ngram.weight"]
    s_info = hdr["ngram.scales"]
    b_info = hdr["ngram.biases"]
    w_off = data_start + w_info["data_offsets"][0]
    w_nb = w_info["data_offsets"][1] - w_info["data_offsets"][0]
    s_off = data_start + s_info["data_offsets"][0]
    s_nb = s_info["data_offsets"][1] - s_info["data_offsets"][0]
    b_off = data_start + b_info["data_offsets"][0]
    b_nb = b_info["data_offsets"][1] - b_info["data_offsets"][0]

    # Truncated file / excessive nbytes rejected at init.
    with pytest.raises(ValueError, match="truncated"):
        mod.PleSsdTable(str(path), w_off, w_nb + 10_000_000, w_gt.shape[1] * 4, 64, 128, 4, 32, s_off, s_nb, b_off, b_nb, "bf16", True)
    with pytest.raises(ValueError, match="non-negative"):
        mod.PleSsdTable(str(path), -1, w_nb, w_gt.shape[1] * 4, 64, 128, 4, 32, s_off, s_nb, b_off, b_nb, "bf16", True)
    with pytest.raises(ValueError, match="bits"):
        mod.PleSsdTable(str(path), w_off, w_nb, w_gt.shape[1] * 4, 64, 128, 3, 32, s_off, s_nb, b_off, b_nb, "bf16", True)
    with pytest.raises(ValueError, match="divisible"):
        mod.PleSsdTable(str(path), w_off, w_nb, w_gt.shape[1] * 4, 64, 128, 4, 48, s_off, s_nb, b_off, b_nb, "bf16", True)

    with ple_row_gather.open_native_ple_table_from_safetensors(path) as tbl:
        for bad in (
            np.array([64], dtype=np.int64),
            np.array([0, 999999], dtype=np.int64),
            np.array([-1], dtype=np.int64),
            np.array([5, -10**9], dtype=np.int64),
            np.array([1 << 63], dtype=np.uint64),
            np.array([(1 << 64) - 1], dtype=np.uint64),
            [-1],
        ):
            with pytest.raises(IndexError):
                tbl.gather_u4_sync(bad)
            with pytest.raises(IndexError):
                tbl.gather_dequant_f16_sync(bad)

        for bad_type in (
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([True, False], dtype=np.bool_),
            [True],
            "012",
        ):
            with pytest.raises(TypeError):
                tbl.gather_u4_sync(bad_type)

    # Closed table rejects every gather cleanly (including empty row_ids).
    with pytest.raises(ValueError, match="closed"):
        tbl.gather_u4_sync(np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="closed"):
        tbl.gather_dequant_mlx_sync(np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="closed"):
        tbl.stage_async(np.array([0], dtype=np.int64))

    # Zero-row table opens safely without mmap EINVAL.
    empty_p = tmp_path / "empty.bin"
    empty_p.write_bytes(b"")
    with mod.PleSsdTable(str(empty_p), 0, 0, 64, 0, 128, 4, 32, 0, 0, 0, 0, "bf16", True) as zt:
        w, s, b = zt.gather_u4_sync(np.array([], dtype=np.int64))
        assert w.shape == (0, 16) and s.shape == (0, 4) and b.shape == (0, 4)
        with pytest.raises(IndexError):
            zt.gather_u4_sync(np.array([0], dtype=np.int64))


def test_cold_coalescing_warm_residency_and_pin_syscall_reduction(tmp_path: Path):
    """F_NOCACHE fresh file proves cold coalescing, 2/3 metadata syscall drop, and warm mmap hits."""

    num_rows = 16384
    dim = 128
    bits = 4
    gs = 32
    # Start well past page 0 (header) so every probed page is uncached on macOS F_NOCACHE.
    adjacent_ids = np.arange(2048, 2080, dtype=np.int64)  # 32 * 64 B = 2048 B -> 1 page block!
    # Two distinct far-apart clusters (each 16 adjacent rows inside a single 16 KiB page).
    clustered_ids = np.concatenate([
        np.arange(2048, 2064, dtype=np.int64),
        np.arange(10240, 10256, dtype=np.int64),
    ])

    # File A: pinned metadata -> zero metadata pread calls on cold read!
    path_pin = tmp_path / "cold_pin.safetensors"
    _h1, _d1, e1, w1, s1, b1 = _make_quant_fixture(
        path_pin, num_rows=num_rows, dim=dim, bits=bits, group_size=gs,
        dtype_tag="BF16", seed=201, nocache=True,
    )
    with ple_row_gather.open_native_ple_table(
        path_pin, e1, bits=bits, group_size=gs, pin_metadata=True
    ) as t_pin:
        gw, gs_arr, gb_arr = t_pin.gather_u4_sync(clustered_ids)
        assert gw.tobytes() == w1[clustered_ids].tobytes()
        assert gs_arr.tobytes() == s1[clustered_ids].tobytes()
        assert gb_arr.tobytes() == b1[clustered_ids].tobytes()
        st_cold = t_pin.stats()
        assert st_cold["native_calls"] == 1
        assert st_cold["total_rows"] == 32
        assert st_cold["unique_rows"] == 32
        assert st_cold["meta_pread_calls"] == 0
        assert st_cold["pinned_meta_bytes"] == s1.nbytes + b1.nbytes
        assert st_cold["total_gather_us"] >= 0.0
        assert st_cold["last_gather_us"] >= 0.0
        assert st_cold["cold_pread_rows"] == 32
        assert st_cold["warm_mmap_rows"] == 0
        assert st_cold["hits_memmap"] == 0
        assert st_cold["reads_pread"] == 32
        # 32 clustered rows across 2 far-apart pages coalesce into exactly 2 pread syscalls!
        assert st_cold["weight_pread_calls"] == 2
        assert st_cold["coalesced_pread_calls"] == 2

        # Second gather of the exact same rows hits resident page cache (0 preads!).
        t_pin.reset_stats()
        gw2, _, _ = t_pin.gather_u4_sync(clustered_ids)
        assert gw2.tobytes() == w1[clustered_ids].tobytes()
        st_warm = t_pin.stats()
        assert st_warm["warm_mmap_rows"] == 32
        assert st_warm["cold_pread_rows"] == 0
        assert st_warm["coalesced_pread_calls"] == 0

    # File B: unpinned metadata on fresh F_NOCACHE file -> proves pin_metadata cuts 2/3 of syscalls.
    path_unpin = tmp_path / "cold_unpin.safetensors"
    _h2, _d2, e2, w2, s2, b2 = _make_quant_fixture(
        path_unpin, num_rows=num_rows, dim=dim, bits=bits, group_size=gs,
        dtype_tag="BF16", seed=202, nocache=True,
    )
    with ple_row_gather.open_native_ple_table(
        path_unpin, e2, bits=bits, group_size=gs, pin_metadata=False
    ) as t_unpin:
        gw, gs_arr, gb_arr = t_unpin.gather_u4_sync(adjacent_ids)
        assert gw.tobytes() == w2[adjacent_ids].tobytes()
        assert gs_arr.tobytes() == s2[adjacent_ids].tobytes()
        assert gb_arr.tobytes() == b2[adjacent_ids].tobytes()
        st_u = t_unpin.stats()
        assert st_u["pinned_meta_bytes"] == 0
        assert st_u["cold_pread_rows"] == 32
        # 32 adjacent rows fit in a single 16 KiB block -> 1 weight + 1 scales + 1 biases = 3 preads!
        assert st_u["weight_pread_calls"] == 1
        assert st_u["meta_pread_calls"] == 2
        assert st_u["coalesced_pread_calls"] == 3


def test_interleaved_row_layout_and_separate_shards(tmp_path: Path):
    src = tmp_path / "ngram-table.safetensors"
    cache = tmp_path / "ngram-rows.safetensors"
    hdr, data_start, entries, w_gt, s_gt, b_gt = _make_quant_fixture(
        src, num_rows=320, dim=128, bits=4, group_size=32, dtype_tag="F16", seed=449
    )
    ngram_row_layout.convert(src, cache, chunk_rows=64)

    ids = np.array([319, 0, 17, 17, 200, 5, 64], dtype=np.int64)
    for pin in (True, False):
        with ngram_row_layout.open_native_rows(
            cache, src, entries, bits=4, group_size=32, pin_metadata=pin
        ) as tbl:
            assert tbl is not None
            gw, gs, gb = tbl.gather_u4_sync(ids)
            assert gw.tobytes() == w_gt[ids].tobytes()
            assert gs.tobytes() == s_gt[ids].tobytes()
            assert gb.tobytes() == b_gt[ids].tobytes()
            dq = tbl.gather_dequant_f16_sync(ids)
            ref = _mlx_dequant_ref(
                w_gt[ids], s_gt[ids], b_gt[ids],
                bits=4, group_size=32, src_tag="F16", out_tag="F16",
            )
            assert dq.view(np.uint16).tobytes() == ref.view(np.uint16).tobytes()

    # Auto-open interleaved cache from safetensors path directly.
    with ple_row_gather.open_native_ple_table_from_safetensors(cache, pin_metadata=False) as tbl2:
        gw, gs, gb = tbl2.gather_u4_sync(ids)
        assert gw.tobytes() == w_gt[ids].tobytes()
        assert gs.tobytes() == s_gt[ids].tobytes()
        assert gb.tobytes() == b_gt[ids].tobytes()

    # Separate per-map shard files.
    w_f = tmp_path / "w.bin"
    s_f = tmp_path / "s.bin"
    b_f = tmp_path / "b.bin"
    w_f.write_bytes(w_gt.tobytes())
    s_f.write_bytes(s_gt.tobytes())
    b_f.write_bytes(b_gt.tobytes())
    mod = engine_runtime.native_module()
    with mod.PleSsdTable(
        str(w_f), 0, w_gt.nbytes, w_gt.shape[1] * 4, 320, 128, 4, 32,
        0, s_gt.nbytes, 0, b_gt.nbytes, "f16", True,
        scales_path=str(s_f), biases_path=str(b_f),
    ) as stbl:
        gw, gs, gb = stbl.gather_u4_sync(ids)
        assert gw.tobytes() == w_gt[ids].tobytes()
        assert gs.tobytes() == s_gt[ids].tobytes()
        assert gb.tobytes() == b_gt[ids].tobytes()


def test_python_wiring_env_optout_decline_telemetry_and_segmented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    ple_row_gather.close_cached_native_ple_tables()
    ple_row_gather.reset_native_ssd_decline_counters()

    path = tmp_path / "wired.safetensors"
    hdr, data_start, entries, w_gt, s_gt, b_gt = _make_quant_fixture(
        path, num_rows=512, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=88
    )
    maps = {
        "weight": np.memmap(
            path, mode="r", dtype=np.uint32,
            offset=data_start + hdr["ngram.weight"]["data_offsets"][0],
            shape=w_gt.shape,
        ),
        "scales": np.memmap(
            path, mode="r", dtype=np.uint16,
            offset=data_start + hdr["ngram.scales"]["data_offsets"][0],
            shape=s_gt.shape,
        ),
        "biases": np.memmap(
            path, mode="r", dtype=np.uint16,
            offset=data_start + hdr["ngram.biases"]["data_offsets"][0],
            shape=b_gt.shape,
        ),
    }
    flat = np.array([511, 0, 33, 33, 128, 7, 511], dtype=np.int64)
    uniq, inverse = np.unique(flat, return_inverse=True)

    # Default ON with pinned metadata.
    monkeypatch.delenv(ple_row_gather.NATIVE_SSD_ENV, raising=False)
    monkeypatch.delenv(ple_row_gather.PIN_META_ENV, raising=False)
    before_calls = ple_row_gather.native_ple_ssd_stats()["native_calls"]
    got_native = ple_row_gather.gather_matrices(maps, uniq, inverse, ("weight", "scales", "biases"))
    st_after = ple_row_gather.native_ple_ssd_stats()
    assert st_after["native_calls"] == before_calls + 1
    assert st_after["pinned_meta_bytes"] == s_gt.nbytes + b_gt.nbytes

    # Direct flat gather matches exact bytes.
    got_flat = ple_row_gather.gather_rows_native(maps, flat)
    for k in ("weight", "scales", "biases"):
        assert got_native[k].tobytes() == got_flat[k].tobytes()

    # ABBA opt-out: MTPLX_PLE_NATIVE_SSD=0 produces identical bytes without calling native.
    monkeypatch.setenv(ple_row_gather.NATIVE_SSD_ENV, "0")
    calls_before_off = ple_row_gather.native_ple_ssd_stats()["native_calls"]
    got_py = ple_row_gather.gather_matrices(maps, uniq, inverse, ("weight", "scales", "biases"))
    assert ple_row_gather.native_ple_ssd_stats()["native_calls"] == calls_before_off
    for k in ("weight", "scales", "biases"):
        assert got_native[k].tobytes() == got_py[k].tobytes()

    # MTPLX_PLE_PIN_META=0 disables pinning cleanly.
    ple_row_gather.close_cached_native_ple_tables()
    monkeypatch.setenv(ple_row_gather.NATIVE_SSD_ENV, "1")
    monkeypatch.setenv(ple_row_gather.PIN_META_ENV, "0")
    got_unpin = ple_row_gather.gather_matrices(maps, uniq, inverse, ("weight", "scales", "biases"))
    assert ple_row_gather.native_ple_ssd_stats()["pinned_meta_bytes"] == 0
    assert got_unpin["weight"].tobytes() == got_py["weight"].tobytes()

    # SegmentedPLETable routes through native PleSsdTable and still catches file mutations.
    seg_tbl = ple_row_gather.SegmentedPLETable.from_safetensors(
        path, entries, max_segment_bytes=4096
    )
    try:
        seg_out = seg_tbl.gather_rows(flat, verify_revision=True)
        assert seg_tbl.native_gathers > 0
        assert seg_tbl.receipt()["native_gathers"] == seg_tbl.native_gathers
        for k in ("weight", "scales", "biases"):
            assert seg_out[k].tobytes() == got_py[k].tobytes()

        with path.open("ab") as fh:
            fh.write(b"\x00" * 16)
        with pytest.raises(ple_row_gather.PLEFileRevisionError):
            seg_tbl.gather_rows(flat, verify_revision=True)
    finally:
        seg_tbl.close()
        ple_row_gather.close_cached_native_ple_tables()

    # Missing _engine.PleSsdTable emits ONE loud warning and increments decline counter (Law 2).
    ple_row_gather.reset_native_ssd_decline_counters()
    monkeypatch.setitem(sys.modules, "mtplx._engine", object())
    _ = ple_row_gather.gather_matrices(maps, uniq, inverse, ("weight",))
    _ = ple_row_gather.gather_matrices(maps, uniq, inverse, ("weight",))
    declines = ple_row_gather.native_ssd_decline_counters()
    assert declines.get("symbol_missing") == 2
    stderr_out = capsys.readouterr().err
    assert stderr_out.count("native PLE SSD gather fell back") == 1


@pytest.mark.parametrize("dtype_tag", ["BF16", "F16", "F32", "U32"])
def test_unquantized_raw_table_and_stale_cache_invalidation(tmp_path: Path, dtype_tag: str):
    rng = np.random.default_rng(600)
    num_rows, dim = 128, 64
    path = tmp_path / f"raw_{dtype_tag}.safetensors"
    if dtype_tag == "U32":
        arr = rng.integers(0, 2**32, size=(num_rows, dim), dtype=np.uint32)
    elif dtype_tag == "F32":
        arr = rng.normal(0, 1.5, size=(num_rows, dim)).astype(np.float32)
    elif dtype_tag == "BF16":
        t = mx.array(rng.normal(0, 1.5, size=(num_rows, dim)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(t)
        arr = np.ascontiguousarray(np.asarray(t.view(mx.uint16)), dtype=np.uint16)
    else:
        t = mx.array(rng.normal(0, 1.5, size=(num_rows, dim)).astype(np.float32)).astype(mx.float16)
        mx.eval(t)
        arr = np.ascontiguousarray(np.asarray(t.view(mx.uint16)), dtype=np.uint16)

    _write_safetensors_raw(
        path,
        {"ngram.weight": (dtype_tag, arr.shape, arr.tobytes())},
        metadata={"ngram_bits": "0"},
    )
    ids = np.array([127, 0, 5, 5, 63], dtype=np.int64)
    with ple_row_gather.open_native_ple_table_from_safetensors(path) as tbl:
        w, s, b = tbl.gather_u4_sync(ids)
        assert s is None and b is None
        assert w.tobytes() == arr[ids].tobytes()
        if dtype_tag == "U32":
            with pytest.raises(ValueError, match="integer raw table"):
                tbl.gather_dequant_f16_sync(ids)
        else:
            out_mlx = tbl.gather_dequant_mlx_sync(ids)
            mx.eval(out_mlx)
            if dtype_tag == "F32":
                assert np.asarray(out_mlx).tobytes() == arr[ids].tobytes()
            else:
                assert np.asarray(out_mlx.view(mx.uint16)).tobytes() == arr[ids].tobytes()

    # Stale cache invalidation: rewriting a file in place must yield new bytes.
    if dtype_tag == "U32":
        ple_row_gather.close_cached_native_ple_tables()
        bin_p = tmp_path / "rewrite.bin"
        a1 = np.arange(32 * 16, dtype=np.uint32).reshape(32, 16)
        a2 = (a1 + 99999).astype(np.uint32)
        bin_p.write_bytes(a1.tobytes())
        mm1 = np.memmap(bin_p, mode="r", dtype=np.uint32, shape=a1.shape)
        uniq, inv = np.unique(np.array([0, 3, 3, 31], dtype=np.int64), return_inverse=True)
        g1 = ple_row_gather.gather_matrices({"weight": mm1}, uniq, inv, ("weight",))["weight"]
        assert g1.tobytes() == a1[[0, 3, 3, 31]].tobytes()
        bin_p.write_bytes(a2.tobytes())
        st = bin_p.stat()
        os.utime(bin_p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        mm2 = np.memmap(bin_p, mode="r", dtype=np.uint32, shape=a2.shape)
        g2 = ple_row_gather.gather_matrices({"weight": mm2}, uniq, inv, ("weight",))["weight"]
        assert g2.tobytes() == a2[[0, 3, 3, 31]].tobytes()
        ple_row_gather.close_cached_native_ple_tables()


def test_microbenchmark_native_vs_python_pread(tmp_path: Path):
    """Microbenchmark: 16-row decode and 8,192-row prefill (native C++ vs Python os.pread)."""

    from concurrent.futures import ThreadPoolExecutor

    num_rows = 65_536  # ~5.2 MB realistic 4-bit g=32 dim=128 BF16 table
    dim = 128
    bits = 4
    gs = 32
    path = tmp_path / "bench_ngram.safetensors"
    hdr, data_start, _entries, w_gt, s_gt, b_gt = _make_quant_fixture(
        path, num_rows=num_rows, dim=dim, bits=bits, group_size=gs, dtype_tag="BF16", seed=2026
    )
    w_off = data_start + hdr["ngram.weight"]["data_offsets"][0]
    s_off = data_start + hdr["ngram.scales"]["data_offsets"][0]
    b_off = data_start + hdr["ngram.biases"]["data_offsets"][0]
    w_rb = w_gt.shape[1] * 4
    m_rb = s_gt.shape[1] * 2

    rng = np.random.default_rng(42)
    decode_ids = rng.integers(0, num_rows, size=16, dtype=np.int64)
    prefill_ids = rng.integers(0, num_rows, size=8192, dtype=np.int64)

    mm_w = np.memmap(path, mode="r", dtype=np.uint32, offset=w_off, shape=w_gt.shape)
    mm_s = np.memmap(path, mode="r", dtype=np.uint16, offset=s_off, shape=s_gt.shape)
    mm_b = np.memmap(path, mode="r", dtype=np.uint16, offset=b_off, shape=b_gt.shape)
    fd = os.open(str(path), os.O_RDONLY)

    def _py_pread_gather(ids: np.ndarray):
        uniq, inv = np.unique(ids, return_inverse=True)
        for r in uniq.tolist():
            os.pread(fd, w_rb, w_off + r * w_rb)
            os.pread(fd, m_rb, s_off + r * m_rb)
            os.pread(fd, m_rb, b_off + r * m_rb)
        return (
            np.ascontiguousarray(mm_w[uniq])[inv],
            np.ascontiguousarray(mm_s[uniq])[inv],
            np.ascontiguousarray(mm_b[uniq])[inv],
        )

    def _py_pool_pread_gather(pool: ThreadPoolExecutor, ids: np.ndarray):
        uniq, inv = np.unique(ids, return_inverse=True)
        metas = ((w_off, w_rb), (s_off, m_rb), (b_off, m_rb))

        def _touch(chunk):
            for r in chunk:
                for base, rb in metas:
                    os.pread(fd, rb, base + int(r) * rb)

        step = max(1, min(64, (len(uniq) + 31) // 32))
        futs = [pool.submit(_touch, uniq[i : i + step]) for i in range(0, len(uniq), step)]
        for f in futs:
            f.result()
        return (
            np.ascontiguousarray(mm_w[uniq])[inv],
            np.ascontiguousarray(mm_s[uniq])[inv],
            np.ascontiguousarray(mm_b[uniq])[inv],
        )

    with ple_row_gather.open_native_ple_table_from_safetensors(path, pin_metadata=True) as tbl:
        # Warm up both paths.
        tbl.gather_u4_sync(prefill_ids)
        ref_dec = _py_pread_gather(decode_ids)
        got_dec = tbl.gather_u4_sync(decode_ids)
        assert got_dec[0].tobytes() == ref_dec[0].tobytes()

        # 16-row decode (200 iterations).
        iters_dec = 200
        t0 = time.perf_counter()
        for _ in range(iters_dec):
            tbl.gather_u4_sync(decode_ids)
        cpp_dec_raw_us = (time.perf_counter() - t0) * 1e6 / iters_dec

        t0 = time.perf_counter()
        for _ in range(iters_dec):
            tbl.gather_dequant_bf16_sync(decode_ids)
        cpp_dec_dq_us = (time.perf_counter() - t0) * 1e6 / iters_dec

        t0 = time.perf_counter()
        for _ in range(iters_dec):
            tbl.gather_dequant_mlx_sync(decode_ids)
        cpp_dec_mlx_us = (time.perf_counter() - t0) * 1e6 / iters_dec

        t0 = time.perf_counter()
        for _ in range(iters_dec):
            _py_pread_gather(decode_ids)
        py_dec_raw_us = (time.perf_counter() - t0) * 1e6 / iters_dec

        t0 = time.perf_counter()
        for _ in range(iters_dec):
            pw, ps, pb = _py_pread_gather(decode_ids)
            cpu_dequantize_ple_rows_np(pw, ps, pb, bits=4, group_size=32, dtype_tag="BF16")
        py_dec_dq_us = (time.perf_counter() - t0) * 1e6 / iters_dec

        # 8,192-row prefill (20 iterations).
        iters_pre = 20
        t0 = time.perf_counter()
        for _ in range(iters_pre):
            tbl.gather_u4_sync(prefill_ids)
        cpp_pre_ms = (time.perf_counter() - t0) * 1e3 / iters_pre

        with ThreadPoolExecutor(max_workers=16) as pool:
            t0 = time.perf_counter()
            for _ in range(iters_pre):
                _py_pool_pread_gather(pool, prefill_ids)
            py_pre_ms = (time.perf_counter() - t0) * 1e3 / iters_pre

    os.close(fd)

    # Cold F_NOCACHE 8,192-row single-shot comparison (fresh uncached files).
    cold_cpp_p = tmp_path / "cold_bench_cpp.safetensors"
    cold_py_p = tmp_path / "cold_bench_py.safetensors"
    _hc, _dsc, _, _, _, _ = _make_quant_fixture(
        cold_cpp_p, num_rows=num_rows, dim=dim, bits=bits, group_size=gs,
        dtype_tag="BF16", seed=2027, nocache=True,
    )
    hp, dsp, _, wp, sp, bp = _make_quant_fixture(
        cold_py_p, num_rows=num_rows, dim=dim, bits=bits, group_size=gs,
        dtype_tag="BF16", seed=2027, nocache=True,
    )
    with ple_row_gather.open_native_ple_table_from_safetensors(cold_cpp_p, pin_metadata=True) as ctbl:
        t0 = time.perf_counter()
        ctbl.gather_u4_sync(prefill_ids)
        cpp_cold_pre_ms = (time.perf_counter() - t0) * 1e3
        cold_st = ctbl.stats()

    fd_c = os.open(str(cold_py_p), os.O_RDONLY)
    wo_c = dsp + hp["ngram.weight"]["data_offsets"][0]
    so_c = dsp + hp["ngram.scales"]["data_offsets"][0]
    bo_c = dsp + hp["ngram.biases"]["data_offsets"][0]
    mw_c = np.memmap(cold_py_p, mode="r", dtype=np.uint32, offset=wo_c, shape=wp.shape)
    ms_c = np.memmap(cold_py_p, mode="r", dtype=np.uint16, offset=so_c, shape=sp.shape)
    mb_c = np.memmap(cold_py_p, mode="r", dtype=np.uint16, offset=bo_c, shape=bp.shape)
    with ThreadPoolExecutor(max_workers=16) as pool:
        t0 = time.perf_counter()
        u_c, inv_c = np.unique(prefill_ids, return_inverse=True)
        metas_c = ((wo_c, w_rb), (so_c, m_rb), (bo_c, m_rb))

        def _touch_c(chunk):
            for r in chunk:
                for base, rb in metas_c:
                    os.pread(fd_c, rb, base + int(r) * rb)

        step_c = max(1, min(64, (len(u_c) + 31) // 32))
        for f in [pool.submit(_touch_c, u_c[i : i + step_c]) for i in range(0, len(u_c), step_c)]:
            f.result()
        _ = (
            np.ascontiguousarray(mw_c[u_c])[inv_c],
            np.ascontiguousarray(ms_c[u_c])[inv_c],
            np.ascontiguousarray(mb_c[u_c])[inv_c],
        )
        py_cold_pre_ms = (time.perf_counter() - t0) * 1e3
    os.close(fd_c)

    print(
        f"\n[ple_ssd_bench] 16-row decode raw (warm):     C++={cpp_dec_raw_us:6.1f} us  vs  Py os.pread={py_dec_raw_us:6.1f} us  ({py_dec_raw_us / max(cpp_dec_raw_us, 1e-6):.1f}x)"
        f"\n[ple_ssd_bench] 16-row decode dequant (warm): C++={cpp_dec_dq_us:6.1f} us  vs  Py pread+LUT={py_dec_dq_us:6.1f} us  ({py_dec_dq_us / max(cpp_dec_dq_us, 1e-6):.1f}x)"
        f"\n[ple_ssd_bench] 16-row decode MLX (warm):     C++={cpp_dec_mlx_us:6.1f} us  (zero-copy MTL shared buffer, 0 Metal dispatches)"
        f"\n[ple_ssd_bench] 8192-row prefill raw (warm):  C++={cpp_pre_ms:6.2f} ms  vs  Py pool pread={py_pre_ms:6.2f} ms  ({py_pre_ms / max(cpp_pre_ms, 1e-6):.1f}x)"
        f"\n[ple_ssd_bench] 8192-row prefill raw (cold):  C++={cpp_cold_pre_ms:6.2f} ms  vs  Py pool pread={py_cold_pre_ms:6.2f} ms  ({py_cold_pre_ms / max(cpp_cold_pre_ms, 1e-6):.1f}x; cold_rows={cold_st['cold_pread_rows']}, pread_calls={cold_st['coalesced_pread_calls']})"
    )
    assert cpp_dec_raw_us < py_dec_raw_us
    assert cpp_pre_ms < py_pre_ms
