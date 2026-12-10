# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Class A bit-exact parity and fast-path tests for SSD n-gram PleSsdTable."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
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
from mtplx import runtime as rt_mod
from mtplx.engine import runtime as engine_runtime
from mtplx.kernels import ple_fast_decode
from mtplx.kernels.ple_fast_decode import (
    FlatPLEHotCache,
    fast_gather_sidecar_rows_np,
    fast_sidecar_gather_rows,
)
from mtplx.kernels.ple_gpu_resident import (
    join_overlapped_ple_stage,
    start_overlapped_ple_stage,
)
from mtplx.models.qwen4_exp import NGramEmbedding, NGramTable, TextArgs

GIB = 1024**3
F_NOCACHE = 48


def _write_safetensors_raw(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
    *,
    nocache: bool = False,
) -> tuple[dict, int]:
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


def _make_quant_table(
    path: Path,
    *,
    num_rows: int,
    dim: int = 128,
    bits: int = 4,
    group_size: int = 32,
    dtype_tag: str = "BF16",
    seed: int = 123,
    nocache: bool = False,
):
    rng = np.random.default_rng(seed)
    w_cols = (dim * bits) // 32
    g_cols = dim // group_size
    w_np = rng.integers(0, 2**32, size=(num_rows, w_cols), dtype=np.uint32)
    s_f32 = rng.normal(0.0, 1.25, size=(num_rows, g_cols)).astype(np.float32)
    b_f32 = rng.normal(0.0, 1.25, size=(num_rows, g_cols)).astype(np.float32)
    if num_rows >= 4:
        s_f32[0, :] = 0.0
        b_f32[0, :] = -0.0
        s_f32[-1, :] = -2.5
        b_f32[-1, :] = 0.25

    mx_dt = mx.bfloat16 if dtype_tag == "BF16" else mx.float16
    s_mx = mx.array(s_f32).astype(mx_dt)
    b_mx = mx.array(b_f32).astype(mx_dt)
    mx.eval(s_mx, b_mx)
    s_np = np.ascontiguousarray(np.asarray(s_mx.view(mx.uint16)), dtype=np.uint16)
    b_np = np.ascontiguousarray(np.asarray(b_mx.view(mx.uint16)), dtype=np.uint16)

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
    return entries, w_np, s_np, b_np


def _ref_dequant_u16(
    w_rows: np.ndarray,
    s_rows: np.ndarray,
    b_rows: np.ndarray,
    *,
    bits: int,
    group_size: int,
    src_tag: str,
    out_tag: str,
) -> np.ndarray:
    src_dt = mx.bfloat16 if src_tag == "BF16" else mx.float16
    out_dt = mx.bfloat16 if out_tag == "BF16" else mx.float16
    dq = mx.dequantize(
        mx.array(w_rows),
        mx.array(s_rows).view(src_dt),
        mx.array(b_rows).view(src_dt),
        group_size=group_size,
        bits=bits,
    ).astype(out_dt)
    mx.eval(dq)
    return np.ascontiguousarray(np.asarray(dq.view(mx.uint16)), dtype=np.uint16)


def _tiny_ple_args(vocab_base: int = 256, heads_per_ngram: int = 8) -> TextArgs:
    return TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=1024,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        ple_layer_ids=[2],
        ngram_vocab_size_base=vocab_base,
        heads_per_ngram=heads_per_ngram,
        ple_embed_dim=(3 - 1) * heads_per_ngram * 128,
        ple_conv_kernel_size=4,
    )


def test_ple_ssd_config_defaults_and_ram_tier_nocache_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ple_row_gather.NOCACHE_ENV, raising=False)
    monkeypatch.delenv(ple_row_gather.HOT_CACHE_MB_ENV, raising=False)

    # Low-RAM Macs (<= 36 GiB) enable F_NOCACHE=1; >= 48 GiB keep OS page cache.
    for ram_gib, expected in (
        (8, True),
        (16, True),
        (24, True),
        (32, True),
        (36, True),
        (48, False),
        (64, False),
        (96, False),
        (128, False),
        (512, False),
    ):
        assert rt_mod.ple_nocache_enabled(ram_gib * GIB) is expected
        assert ple_row_gather.nocache_enabled(ram_gib * GIB) is expected

    # Load-time helper sets MTPLX_PLE_NOCACHE=1 only on <= 36 GiB Macs when unset.
    assert rt_mod._apply_small_mac_ple_nocache_default(36 * GIB) is True
    assert os.environ.get(ple_row_gather.NOCACHE_ENV) == "1"
    assert ple_row_gather.nocache_enabled(128 * GIB) is True

    monkeypatch.setenv(ple_row_gather.NOCACHE_ENV, "0")
    assert rt_mod.ple_nocache_enabled(16 * GIB) is False
    assert ple_row_gather.nocache_enabled(16 * GIB) is False

    monkeypatch.delenv(ple_row_gather.NOCACHE_ENV, raising=False)
    assert rt_mod._apply_small_mac_ple_nocache_default(48 * GIB) is False
    assert ple_row_gather.NOCACHE_ENV not in os.environ

    assert ple_row_gather.hot_cache_mb_default(16 * GIB) == 64
    assert ple_row_gather.hot_cache_mb_default(64 * GIB) == 64
    assert ple_row_gather.hot_cache_mb_default(128 * GIB) == 256
    assert ple_row_gather.hot_cache_mb_default(256 * GIB) == 512
    monkeypatch.setenv(ple_row_gather.HOT_CACHE_MB_ENV, "0")
    assert ple_row_gather.hot_cache_mb_default() == 0
    monkeypatch.setenv(ple_row_gather.HOT_CACHE_MB_ENV, "-4")
    with pytest.raises(ValueError, match="non-negative"):
        ple_row_gather.hot_cache_mb_default()
    monkeypatch.delenv(ple_row_gather.HOT_CACHE_MB_ENV, raising=False)

    # Native PleSsdTable defaults and explicit config overrides.
    path = tmp_path / "cfg.safetensors"
    entries, w_gt, s_gt, b_gt = _make_quant_table(path, num_rows=128, seed=10)
    with ple_row_gather.open_native_ple_table(
        path, entries, bits=4, group_size=32, pin_metadata=True, nocache=False
    ) as tbl:
        assert tbl.disable_readahead is True
        assert tbl.nocache is False
        assert tbl.small_mincore_limit == 512
        assert tbl.hot_cache_mb == ple_row_gather.hot_cache_mb_default()
        assert tbl.hot_cache_slots == 128
        assert tbl.hot_cache_bytes == 128 * (8 + 64)
        st = tbl.stats()
        assert st["small_mincore_limit"] == 512
        assert st["disable_readahead"] is True
        assert st["nocache"] is False
        if sys.platform == "darwin":
            assert st["disable_readahead_applied"] is True
            assert st["nocache_applied"] is False
        assert st["hot_cache_slots"] == 128
        assert st["hot_cache_bytes"] == 128 * (8 + 64)
    assert tbl.hot_cache_slots == 0
    assert tbl.hot_cache_bytes == 0
    assert tbl.stats()["hot_cache_bytes"] == 0

    with ple_row_gather.open_native_ple_table(
        path,
        entries,
        bits=4,
        group_size=32,
        pin_metadata=False,
        disable_readahead=False,
        nocache=True,
        small_mincore_limit=272,
        hot_cache_mb=0,
    ) as tbl_nc:
        assert tbl_nc.disable_readahead is False
        assert tbl_nc.nocache is True
        assert tbl_nc.small_mincore_limit == 272
        assert tbl_nc.hot_cache_mb == 0
        assert tbl_nc.hot_cache_slots == 0
        assert tbl_nc.hot_cache_bytes == 0
        st_nc = tbl_nc.stats()
        if sys.platform == "darwin":
            assert st_nc["nocache_applied"] is True
            assert st_nc["disable_readahead_applied"] is False
        ids = np.array([0, 17, 127], dtype=np.int64)
        gw, gs, gb = tbl_nc.gather_u4_sync(ids)
        assert gw.tobytes() == w_gt[ids].tobytes()
        assert gs.tobytes() == s_gt[ids].tobytes()
        assert gb.tobytes() == b_gt[ids].tobytes()

    mod = engine_runtime.native_module()
    w_info, ds = entries["weight"]
    s_info, _ = entries["scales"]
    b_info, _ = entries["biases"]
    with pytest.raises(ValueError, match="non-negative"):
        mod.PleSsdTable(
            str(path),
            ds + w_info["data_offsets"][0],
            w_info["data_offsets"][1] - w_info["data_offsets"][0],
            w_gt.shape[1] * 4,
            128,
            128,
            4,
            32,
            ds + s_info["data_offsets"][0],
            s_info["data_offsets"][1] - s_info["data_offsets"][0],
            ds + b_info["data_offsets"][0],
            b_info["data_offsets"][1] - b_info["data_offsets"][0],
            "bf16",
            True,
            hot_cache_mb=-1,
        )
    with pytest.raises(ValueError, match="non-negative"):
        mod.PleSsdTable(
            str(path),
            ds + w_info["data_offsets"][0],
            w_info["data_offsets"][1] - w_info["data_offsets"][0],
            w_gt.shape[1] * 4,
            128,
            128,
            4,
            32,
            ds + s_info["data_offsets"][0],
            s_info["data_offsets"][1] - s_info["data_offsets"][0],
            ds + b_info["data_offsets"][0],
            b_info["data_offsets"][1] - b_info["data_offsets"][0],
            "bf16",
            True,
            small_mincore_limit=-1,
        )


@pytest.mark.parametrize("dtype_tag", ["BF16", "F16"])
@pytest.mark.parametrize("pin_metadata", [True, False])
@pytest.mark.parametrize("nocache", [False, True])
@pytest.mark.parametrize("hot_cache_mb", [0, 64])
def test_ple_ssd_bit_exact_decode_widths_m1_to_m16_cold_and_hot(
    tmp_path: Path,
    dtype_tag: str,
    pin_metadata: bool,
    nocache: bool,
    hot_cache_mb: int,
) -> None:
    num_rows = 8192
    path = tmp_path / f"t_{dtype_tag}_{int(pin_metadata)}_{int(nocache)}_{hot_cache_mb}.safetensors"
    entries, w_gt, s_gt, b_gt = _make_quant_table(
        path,
        num_rows=num_rows,
        dim=128,
        bits=4,
        group_size=32,
        dtype_tag=dtype_tag,
        seed=500 + int(pin_metadata) * 10 + int(nocache) * 3 + hot_cache_mb,
        nocache=True,
    )
    rng = np.random.default_rng(77)
    out_str = "bfloat16" if dtype_tag == "BF16" else "float16"

    with ple_row_gather.open_native_ple_table(
        path,
        entries,
        bits=4,
        group_size=32,
        pin_metadata=pin_metadata,
        nocache=nocache,
        small_mincore_limit=512,
        hot_cache_mb=hot_cache_mb,
    ) as tbl:
        # M=1, 4, 8, 12, 16 (anchor + M draft -> 16, 80, 144, 208, 272 rows; 272 > old 256 cap).
        for m_width, row_count in ((1, 16), (4, 80), (8, 144), (12, 208), (16, 272)):
            ids = rng.integers(0, num_rows, size=row_count, dtype=np.int64)
            if row_count >= 16:
                ids[0] = 0
                ids[1] = num_rows - 1
                ids[2] = ids[0]
                ids[-1] = ids[3]

            # Pass 1: cold gather.
            tbl.reset_stats()
            gw, gs, gb = tbl.gather_u4_sync(ids)
            assert gw.tobytes() == w_gt[ids].tobytes(), f"M={m_width} weight mismatch"
            assert gs.tobytes() == s_gt[ids].tobytes(), f"M={m_width} scales mismatch"
            assert gb.tobytes() == b_gt[ids].tobytes(), f"M={m_width} biases mismatch"
            st1 = tbl.stats()
            assert st1["warm_mmap_rows"] == st1["mmap_warm_rows"] + st1["hot_cache_hits"]
            if nocache:
                assert st1["mmap_warm_rows"] == 0

            # Pass 2: repeat same IDs (hits C++ hot cache when enabled).
            tbl.reset_stats()
            gw2, gs2, gb2 = tbl.gather_u4_sync(ids)
            assert gw2.tobytes() == w_gt[ids].tobytes()
            assert gs2.tobytes() == s_gt[ids].tobytes()
            assert gb2.tobytes() == b_gt[ids].tobytes()
            st2 = tbl.stats()
            if hot_cache_mb > 0:
                assert st2["hot_cache_hits"] == st2["unique_rows"]
                assert st2["coalesced_pread_calls"] == 0
                assert st2["cold_pread_rows"] == 0
            elif nocache:
                assert st2["mmap_warm_rows"] == 0
                assert st2["cold_pread_rows"] == st2["unique_rows"]

            # Partial hot-cache hit: half seen IDs, half fresh IDs.
            fresh = rng.integers(0, num_rows, size=row_count // 2, dtype=np.int64)
            mixed = np.concatenate([ids[: row_count // 2], fresh])
            mw, ms, mb = tbl.gather_u4_sync(mixed)
            assert mw.tobytes() == w_gt[mixed].tobytes()
            assert ms.tobytes() == s_gt[mixed].tobytes()
            assert mb.tobytes() == b_gt[mixed].tobytes()

            # gather_indexed_sync parity (including partial metadata-only fetch).
            uniq, inv = np.unique(mixed, return_inverse=True)
            iw, is_, ib = tbl.gather_indexed_sync(uniq, inv, True, True, True)
            assert iw.tobytes() == w_gt[mixed].tobytes()
            assert is_.tobytes() == s_gt[mixed].tobytes()
            assert ib.tobytes() == b_gt[mixed].tobytes()
            pw, ps, pb = tbl.gather_indexed_sync(uniq, inv, False, True, False)
            assert pw is None and pb is None
            assert ps.tobytes() == s_gt[mixed].tobytes()

            # Inline NEON dequant into unified MLX shared buffer matches mx.dequantize bit-exact.
            dq_mlx = tbl.gather_dequant_mlx_sync(mixed, out_str)
            mx.eval(dq_mlx)
            ref_u16 = _ref_dequant_u16(
                w_gt[mixed],
                s_gt[mixed],
                b_gt[mixed],
                bits=4,
                group_size=32,
                src_tag=dtype_tag,
                out_tag=dtype_tag,
            )
            assert np.asarray(dq_mlx.view(mx.uint16)).tobytes() == ref_u16.tobytes()


def test_ple_ssd_boundaries_512_513_interleaved_and_unpinned_partial_cache(
    tmp_path: Path,
) -> None:
    num_rows = 2048
    src = tmp_path / "src.safetensors"
    inter = tmp_path / "inter.safetensors"
    entries, w_gt, s_gt, b_gt = _make_quant_table(
        src, num_rows=num_rows, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=909
    )
    ngram_row_layout.convert(src, inter, chunk_rows=512)

    for nocache in (False, True):
        with ple_row_gather.open_native_ple_table_from_safetensors(
            inter, pin_metadata=False, nocache=nocache, hot_cache_mb=64
        ) as tbl:
            # Partial scales-only miss must NOT insert half-initialized weight bytes.
            part_ids = np.array([10, 20, 30], dtype=np.int64)
            u_p, inv_p = np.unique(part_ids, return_inverse=True)
            pw, ps, pb = tbl.gather_indexed_sync(u_p, inv_p, False, True, False)
            assert pw is None and pb is None
            assert ps.tobytes() == s_gt[part_ids].tobytes()

            # Follow-up full gather on same rows must return exact weights and biases.
            fw, fs, fb = tbl.gather_u4_sync(part_ids)
            assert fw.tobytes() == w_gt[part_ids].tobytes()
            assert fs.tobytes() == s_gt[part_ids].tobytes()
            assert fb.tobytes() == b_gt[part_ids].tobytes()

            # Exact 512 (small stack path), 513 (large prefill path), and 1024 rows.
            for n_uniq in (0, 1, 272, 512, 513, 1024):
                ids = np.arange(n_uniq, dtype=np.int64)
                if n_uniq >= 2:
                    ids[-1] = num_rows - 1
                gw, gs, gb = tbl.gather_u4_sync(ids)
                assert gw.tobytes() == w_gt[ids].tobytes()
                assert gs.tobytes() == s_gt[ids].tobytes()
                assert gb.tobytes() == b_gt[ids].tobytes()
                dq = tbl.gather_dequant_mlx_sync(ids, "bfloat16")
                mx.eval(dq)
                if n_uniq == 0:
                    assert tuple(dq.shape) == (0, 128)
                else:
                    ref = _ref_dequant_u16(
                        w_gt[ids], s_gt[ids], b_gt[ids],
                        bits=4, group_size=32, src_tag="BF16", out_tag="BF16",
                    )
                    assert np.asarray(dq.view(mx.uint16)).tobytes() == ref.tobytes()

            for bad in ([-1], [num_rows], [num_rows + 77], np.array([1 << 63], dtype=np.uint64)):
                with pytest.raises(IndexError):
                    tbl.gather_u4_sync(bad)


def test_ple_ssd_thread_safety_and_stage_async_into_metal_buffer(tmp_path: Path) -> None:
    num_rows = 4096
    path = tmp_path / "mt.safetensors"
    entries, w_gt, s_gt, b_gt = _make_quant_table(
        path, num_rows=num_rows, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=4242,
        nocache=True,
    )
    with ple_row_gather.open_native_ple_table(
        path, entries, bits=4, group_size=32, pin_metadata=True, hot_cache_mb=1
    ) as tbl:
        # Zero-copy async staging directly into pre-bound unified-memory MLX buffer.
        ids = np.array([0, 7, 7, 1024, 4095, 255, 512, 19], dtype=np.int64)
        for dt_name, mx_dt, out_tag in (
            ("bfloat16", mx.bfloat16, "BF16"),
            ("float16", mx.float16, "F16"),
        ):
            prebound = mx.zeros((len(ids), 128), dtype=mx_dt)
            mx.eval(prebound)
            h = tbl.stage_async(ids, dequant=True, out_dtype=dt_name, out=prebound)
            ret = tbl.join(h)
            assert ret is prebound
            ref = _ref_dequant_u16(
                w_gt[ids], s_gt[ids], b_gt[ids],
                bits=4, group_size=32, src_tag="BF16", out_tag=out_tag,
            )
            assert np.asarray(prebound.view(mx.uint16)).tobytes() == ref.tobytes()

        # Pre-bound writable NumPy buffer.
        np_out = np.empty((len(ids), 128), dtype=np.uint16)
        h_np = tbl.stage_async(ids, dequant=True, out_dtype="bf16", out=np_out)
        assert tbl.join(h_np) is np_out
        ref_bf16 = _ref_dequant_u16(
            w_gt[ids], s_gt[ids], b_gt[ids],
            bits=4, group_size=32, src_tag="BF16", out_tag="BF16",
        )
        assert np_out.tobytes() == ref_bf16.tobytes()

        # Validation errors for invalid stage_async(..., out=...) usage.
        with pytest.raises(ValueError, match="requires dequant=True"):
            tbl.stage_async(ids, dequant=False, out=np_out)
        with pytest.raises(ValueError, match="size mismatch"):
            tbl.stage_async(ids, dequant=True, out_dtype="bf16", out=np.empty((2, 128), dtype=np.uint16))
        bad_h = tbl.stage_async(np.array([0, num_rows], dtype=np.int64), dequant=True, out_dtype="bf16", out=np.empty((2, 128), dtype=np.uint16))
        with pytest.raises(IndexError):
            tbl.join(bad_h)

        # Dropping an unjoined handle referencing an external buffer drains safely.
        drop_buf = np.empty((272, 128), dtype=np.uint16)
        drop_ids = np.arange(272, dtype=np.int64)
        h_drop = tbl.stage_async(drop_ids, dequant=True, out_dtype="bf16", out=drop_buf)
        del h_drop

        # 8 concurrent threads exercising PleIoPool + striped HotRowCache + stage_async.
        errors: list[str] = []

        def _worker(tid: int) -> None:
            rng = np.random.default_rng(1000 + tid)
            for step in range(40):
                n = 272 if step % 3 == 0 else 80
                batch = rng.integers(0, num_rows, size=n, dtype=np.int64)
                batch[:4] = [0, 1, num_rows - 1, tid]
                gw, gs, gb = tbl.gather_u4_sync(batch)
                if (
                    gw.tobytes() != w_gt[batch].tobytes()
                    or gs.tobytes() != s_gt[batch].tobytes()
                    or gb.tobytes() != b_gt[batch].tobytes()
                ):
                    errors.append(f"raw mismatch tid={tid} step={step}")
                    return
                if step % 4 == 0:
                    ah = tbl.stage_async(batch, dequant=False)
                    aw, as_, ab = tbl.join(ah)
                    if aw.tobytes() != w_gt[batch].tobytes() or as_.tobytes() != s_gt[batch].tobytes() or ab.tobytes() != b_gt[batch].tobytes():
                        errors.append(f"async mismatch tid={tid} step={step}")
                        return

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_worker, t) for t in range(8)]
            for f in futs:
                f.result()
        assert not errors, errors


def test_ple_ssd_stage_async_out_rejects_non_available_and_pins_buffer(
    tmp_path: Path,
) -> None:
    num_rows = 4096
    path = tmp_path / "pin_sched.safetensors"
    entries, w_gt, s_gt, b_gt = _make_quant_table(
        path, num_rows=num_rows, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=5150,
        nocache=True,
    )
    ids = np.arange(num_rows, dtype=np.int64)
    small_ids = np.array([0, 7, 1024, 4095], dtype=np.int64)
    ref = _ref_dequant_u16(
        w_gt[ids], s_gt[ids], b_gt[ids],
        bits=4, group_size=32, src_tag="BF16", out_tag="BF16",
    )

    with ple_row_gather.open_native_ple_table(
        path, entries, bits=4, group_size=32, pin_metadata=True, nocache=True, hot_cache_mb=0
    ) as tbl:
        # 1. Reject Status::unscheduled MLX output buffer.
        unsched = mx.zeros((len(small_ids), 128), dtype=mx.bfloat16)
        with pytest.raises(ValueError, match="must be evaluated and available"):
            tbl.stage_async(small_ids, dequant=True, out_dtype="bf16", out=unsched)
        with pytest.raises(ValueError, match="must be evaluated and available"):
            tbl.gather_dequant_sync(small_ids, "bf16", out=unsched)

        # 2. Reject in-flight async_eval (not yet available) on both CPU and GPU streams,
        # and accept the exact same buffer once mx.eval() completes.
        seed = mx.ones((1024, 1024), dtype=mx.float32)
        mx.eval(seed)
        x = seed
        for _ in range(40):
            x = mx.sin(x, stream=mx.cpu)
        slow_cpu = mx.reshape(x[:1, : len(small_ids) * 128], (len(small_ids), 128)).astype(
            mx.bfloat16, stream=mx.cpu
        )
        mx.async_eval(slow_cpu)
        try:
            with pytest.raises(ValueError, match="must be evaluated and available"):
                tbl.stage_async(small_ids, dequant=True, out_dtype="bf16", out=slow_cpu)
            with pytest.raises(ValueError, match="must be evaluated and available"):
                tbl.gather_dequant_sync(small_ids, "bf16", out=slow_cpu)
        finally:
            mx.eval(slow_cpu)
            del seed, x, slow_cpu

        g_seed = mx.ones((1024, 1024), dtype=mx.float16)
        mx.eval(g_seed)
        gx = g_seed
        for _ in range(32):
            gx = gx @ g_seed
        slow_gpu = mx.reshape(gx[:1, : len(small_ids) * 128], (len(small_ids), 128)).astype(
            mx.bfloat16
        )
        mx.async_eval(slow_gpu)
        try:
            with pytest.raises(ValueError, match="must be evaluated and available"):
                tbl.stage_async(small_ids, dequant=True, out_dtype="bf16", out=slow_gpu)
        finally:
            mx.eval(slow_gpu)
        h_done = tbl.stage_async(small_ids, dequant=True, out_dtype="bf16", out=slow_gpu)
        assert tbl.join(h_done) is slow_gpu
        del g_seed, gx, slow_gpu, h_done

        # 3. Pin underlying Metal buffer across aliased slice-assign while handle is live,
        # and release it cleanly on join() and on unjoined handle drop.
        gc.collect()
        mx.synchronize()
        b = mx.zeros((num_rows, 128), dtype=mx.bfloat16)
        mx.eval(b)
        mx.synchronize()
        buf_bytes = b.nbytes
        m_base = mx.get_active_memory()

        b_view = b[:]
        h = tbl.stage_async(ids, dequant=True, out_dtype="bf16", out=b)
        b[0] = 1.0
        mx.eval(b)
        del b_view
        gc.collect()
        mx.synchronize()
        m_pinned = mx.get_active_memory()
        assert m_pinned - m_base >= buf_bytes

        ret = tbl.join(h)
        assert ret is b
        del ret, h
        gc.collect()
        mx.synchronize()
        m_after_join = mx.get_active_memory()
        assert m_pinned - m_after_join >= buf_bytes
        assert m_after_join <= m_base

        # Same alias replacement with view retained verifies exact bytes landed in old buffer.
        b_view2 = b[:]
        h2 = tbl.stage_async(ids, dequant=True, out_dtype="bf16", out=b)
        b[0] = 2.0
        mx.eval(b)
        tbl.join(h2)
        assert np.asarray(b_view2.view(mx.uint16)).tobytes() == ref.tobytes()
        assert float(b[0, 0].item()) == 2.0
        del b_view2, h2

        # Unjoined drop after descriptor replacement drains safely and frees the pinned buffer.
        gc.collect()
        mx.synchronize()
        m_pre_drop = mx.get_active_memory()
        h3 = tbl.stage_async(ids, dequant=True, out_dtype="bf16", out=b)
        b[0] = 3.0
        mx.eval(b)
        gc.collect()
        mx.synchronize()
        m_pinned_drop = mx.get_active_memory()
        assert m_pinned_drop - m_pre_drop >= buf_bytes
        del h3
        gc.collect()
        mx.synchronize()
        m_after_drop = mx.get_active_memory()
        assert m_pinned_drop - m_after_drop >= buf_bytes
        assert m_after_drop <= m_pre_drop


def test_fast_decode_hot_cache_routes_misses_to_native_ssd_not_serial_memmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    path = tmp_path / "ngram-table.safetensors"
    _entries, w_gt, s_gt, b_gt = _make_quant_table(
        path, num_rows=512, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=3141
    )
    table = NGramTable(512, 128, sidecar=True)
    table.attach_sidecar(path)
    sidecar = table._sidecar
    assert sidecar is not None
    assert sidecar._native_ssd is not None
    assert isinstance(sidecar._flat_hot, FlatPLEHotCache)

    memmap_calls = [0]
    orig_mm_fetch = ple_fast_decode._direct_memmap_fetch

    def _forbid_mm(*args, **kwargs):
        memmap_calls[0] += 1
        return orig_mm_fetch(*args, **kwargs)

    monkeypatch.setattr(ple_fast_decode, "_direct_memmap_fetch", _forbid_mm)

    try:
        rows = np.array([0, 17, 17, 254, 511, 33, 99], dtype=np.int64)
        # 1. fast_gather_sidecar_rows_np with hot_cache routes misses to native_ssd.gather_u4_sync.
        assert sidecar._flat_hot.capacity >= 512 or len(set(int(r) & int(sidecar._flat_hot._mask) for r in rows)) == len(set(rows.tolist()))
        sidecar._native_ssd.reset_stats()
        out1 = fast_gather_sidecar_rows_np(sidecar, rows, hot_cache=sidecar._flat_hot)
        assert memmap_calls[0] == 0
        assert sidecar._native_ssd.stats()["native_calls"] == 1
        assert sidecar._flat_hot.misses == len(rows)
        assert out1["weight"].tobytes() == w_gt[rows].tobytes()
        assert out1["scales"].tobytes() == s_gt[rows].tobytes()
        assert out1["biases"].tobytes() == b_gt[rows].tobytes()

        # Repeat hits FlatPLEHotCache with 0 extra native or memmap calls.
        out2 = fast_gather_sidecar_rows_np(sidecar, rows, hot_cache=sidecar._flat_hot)
        assert memmap_calls[0] == 0
        assert sidecar._native_ssd.stats()["native_calls"] == 1
        assert sidecar._flat_hot.hits == len(rows)
        assert out2["weight"].tobytes() == w_gt[rows].tobytes()

        # 2. fast_gather_sidecar_rows_np with hot_cache=None also uses native_ssd.
        out_no_hot = fast_gather_sidecar_rows_np(sidecar, rows, hot_cache=None)
        assert memmap_calls[0] == 0
        assert sidecar._native_ssd.stats()["native_calls"] == 2
        assert out_no_hot["weight"].tobytes() == w_gt[rows].tobytes()

        # 3. fast_sidecar_gather_rows with sidecar._flat_hot goes straight to gather_dequant_mlx_sync.
        sidecar._native_ssd.reset_stats()
        m16_rows = np.arange(272, dtype=np.int64) % 512
        emb_direct = fast_sidecar_gather_rows(
            sidecar, m16_rows, out_shape=(1, 17, 16 * 128), hot_cache=sidecar._flat_hot
        )
        mx.eval(emb_direct)
        assert memmap_calls[0] == 0
        st_dq = sidecar._native_ssd.stats()
        assert st_dq["dequant_calls"] == 1
        ref_u16 = _ref_dequant_u16(
            w_gt[m16_rows], s_gt[m16_rows], b_gt[m16_rows],
            bits=4, group_size=32, src_tag="BF16", out_tag="BF16",
        ).reshape(1, 17, 16 * 128)
        assert np.asarray(emb_direct.view(mx.uint16)).tobytes() == ref_u16.tobytes()

        # 4. External FlatPLEHotCache preserves its own miss/hit stats and routes misses to native_ssd.
        ext_hot = FlatPLEHotCache.from_sidecar(sidecar, capacity_rows=16)
        sidecar._native_ssd.reset_stats()
        emb_ext = fast_sidecar_gather_rows(sidecar, rows, hot_cache=ext_hot)
        mx.eval(emb_ext)
        assert memmap_calls[0] == 0
        assert ext_hot.misses == len(rows)
        assert sidecar._native_ssd.stats()["native_calls"] == 1
        ref_small = _ref_dequant_u16(
            w_gt[rows], s_gt[rows], b_gt[rows],
            bits=4, group_size=32, src_tag="BF16", out_tag="BF16",
        )
        assert np.asarray(emb_ext.view(mx.uint16)).tobytes() == ref_small.tobytes()

        # 5. Unexpected native_ssd error records loud decline counter before falling back (Law 2).
        ple_row_gather.reset_native_ssd_decline_counters()

        class _BrokenNative:
            closed = False
            hot_cache_slots = 64

            def gather_u4_sync(self, _ids):
                raise RuntimeError("boom_raw")

            def gather_dequant_mlx_sync(self, _ids, _dt):
                raise RuntimeError("boom_dq")

        real_native = sidecar._native_ssd
        sidecar._native_ssd = _BrokenNative()
        try:
            fb = fast_sidecar_gather_rows(sidecar, rows, hot_cache=sidecar._flat_hot)
            mx.eval(fb)
            assert np.asarray(fb.view(mx.uint16)).tobytes() == ref_small.tobytes()
            fb_raw = fast_gather_sidecar_rows_np(sidecar, rows, hot_cache=None)
            assert fb_raw["weight"].tobytes() == w_gt[rows].tobytes()
            dec = ple_row_gather.native_ssd_decline_counters()
            assert dec.get("fast_decode_dequant_mlx_error", 0) == 1
            assert dec.get("fast_decode_gather_error", 0) == 1
            err_txt = capsys.readouterr().err
            assert "fast_decode_dequant_mlx_error" in err_txt
            assert "fast_decode_gather_error" in err_txt
        finally:
            sidecar._native_ssd = real_native

        # 6. Strict verify_revision catches mutated file even on fast native MLX path.
        time.sleep(0.02)
        path.write_bytes(path.read_bytes())
        with pytest.raises(ple_row_gather.PLEFileRevisionError):
            fast_sidecar_gather_rows(
                sidecar, rows, hot_cache=sidecar._flat_hot, verify_revision=True
            )
    finally:
        table.close()


@pytest.mark.parametrize("dtype_tag", ["BF16", "F16"])
def test_start_overlapped_ple_stage_uses_native_stage_async_with_hot_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype_tag: str
) -> None:
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    args = _tiny_ple_args(vocab_base=256, heads_per_ngram=8)
    emb = NGramEmbedding(args, ple_index=0)
    n_rows = int(emb.ngram_embedding.rows)
    path = tmp_path / f"ov_{dtype_tag}.safetensors"
    _entries, w_gt, s_gt, b_gt = _make_quant_table(
        path, num_rows=n_rows, dim=128, bits=4, group_size=32, dtype_tag=dtype_tag, seed=808
    )
    emb.ngram_embedding.attach_sidecar(path)
    sidecar = emb.ngram_embedding._sidecar
    assert sidecar is not None
    assert sidecar._native_ssd is not None
    # Confirm hot_cache IS active (previously this suppressed native_ssd.stage_async!).
    assert int(getattr(sidecar, "_hot_cap_rows", 0)) > 0

    try:
        rng = np.random.default_rng(99)
        prev = np.full((1, emb.context_len), int(emb.eos_id), dtype=np.int64)
        sidecar._native_ssd.reset_stats()
        expected_async = 0
        for seq_len in (0, 1, 4, 8, 12, 16):
            ids = rng.integers(0, 1024, size=(1, seq_len), dtype=np.int64)
            handle = start_overlapped_ple_stage(
                emb, ids, prev, ple_idx=2, state_idx=1, started_s=time.perf_counter()
            )
            assert handle is not None
            assert handle.future is None
            assert handle._native_handle is not None
            rows, new_hist, prepared = join_overlapped_ple_stage(handle)
            expected_async += 1
            assert prepared is not None
            flat = rows.reshape(-1)
            assert prepared["weight"].tobytes() == w_gt[flat].tobytes()
            assert prepared["scales"].tobytes() == s_gt[flat].tobytes()
            assert prepared["biases"].tobytes() == b_gt[flat].tobytes()
            if seq_len > 0:
                got_emb = sidecar.gather_np(flat, prepared=prepared)
                mx.eval(got_emb)
                ref = _ref_dequant_u16(
                    w_gt[flat], s_gt[flat], b_gt[flat],
                    bits=4, group_size=32, src_tag=dtype_tag, out_tag=dtype_tag,
                )
                assert np.asarray(got_emb.view(mx.uint16)).tobytes() == ref.tobytes()
                prev = new_hist

        assert sidecar._native_ssd.stats()["async_calls"] == expected_async

        # Cancel path drains/clears cleanly.
        ids_c = rng.integers(0, 1024, size=(1, 8), dtype=np.int64)
        hc = start_overlapped_ple_stage(
            emb, ids_c, prev, ple_idx=2, state_idx=1, started_s=time.perf_counter()
        )
        assert hc is not None
        hc.cancel()
        assert hc._native_handle is None and hc._native_sidecar is None
    finally:
        emb.ngram_embedding.close()


def test_ple_ssd_decode_latency_profile_m1_to_m16(tmp_path: Path) -> None:
    """Quick unit latency readout for cold vs C++ hot-cache decode gathers (M=1..16)."""
    num_rows = 65_536
    path = tmp_path / "lat.safetensors"
    entries, w_gt, _s_gt, _b_gt = _make_quant_table(
        path, num_rows=num_rows, dim=128, bits=4, group_size=32, dtype_tag="BF16", seed=612,
        nocache=True,
    )
    rng = np.random.default_rng(612)
    summary = []
    with ple_row_gather.open_native_ple_table(
        path, entries, bits=4, group_size=32, pin_metadata=True, nocache=False, hot_cache_mb=64
    ) as tbl:
        for label, n in (("M1(16)", 16), ("M4(80)", 80), ("M8(144)", 144), ("M12(208)", 208), ("M16(272)", 272)):
            ids = rng.integers(0, num_rows, size=n, dtype=np.int64)
            t0 = time.perf_counter()
            out_cold = tbl.gather_dequant_mlx_sync(ids, "bfloat16")
            cold_us = (time.perf_counter() - t0) * 1e6
            mx.eval(out_cold)
            iters = 100
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = tbl.gather_dequant_mlx_sync(ids, "bfloat16")
            hot_us = (time.perf_counter() - t0) * 1e6 / iters
            gw, _, _ = tbl.gather_u4_sync(ids)
            assert gw.tobytes() == w_gt[ids].tobytes()
            summary.append(f"{label}: cold={cold_us:.1f}us hot={hot_us:.1f}us")
    print("\n[ple_ssd_fast_path] " + " | ".join(summary))
