"""Unit tests for u3_04: safetensors max_tensor_bytes, zero-copy mmap, & SSD hot cache."""

from __future__ import annotations

import json
from pathlib import Path
import struct

from mtplx import ple_row_gather
from mtplx.kernels import ple_gpu_resident as pgr

GIB = 1024**3


def _write_header_only_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    """Write a minimal valid safetensors header recording arbitrary tensor spans."""
    header: dict[str, object] = {"__metadata__": {"ngram_bits": "4", "ngram_group_size": "32"}}
    off = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)


def test_estimate_sidecar_table_bytes_uses_exact_max_single_tensor_bytes(tmp_path):
    # Mimics Flash-Next 4-bit n-gram table: 23.8 GiB weight + 3.0 GiB scales + 3.0 GiB biases = 29.8 GiB.
    w_bytes = int(23.8 * GIB)
    s_bytes = int(3.0 * GIB)
    b_bytes = int(3.0 * GIB)
    st = tmp_path / "ngram-table.safetensors"
    _write_header_only_safetensors(
        st,
        {
            "ngram.weight": ("U32", [1000, 16], w_bytes),
            "ngram.scales": ("BF16", [1000, 4], s_bytes),
            "ngram.biases": ("BF16", [1000, 4], b_bytes),
        },
    )

    total_b, max_t = pgr.estimate_sidecar_table_bytes(st)
    assert total_b == w_bytes + s_bytes + b_bytes
    assert max_t == w_bytes
    assert max_t < total_b

    # With Metal maxBufferLength = 26 GiB (< 29.8 GiB file size, > 23.8 GiB weight),
    # admission MUST succeed instead of falsely reporting exceeds_max_buffer_length.
    decision = pgr.gpu_ple_admission_decision(
        st,
        weights_bytes=110 * GIB,
        total_ram_bytes=256 * GIB,
        max_buffer_length=26 * GIB,
    )
    assert decision.admitted is True
    assert decision.max_tensor_bytes == w_bytes
    assert decision.reason == "admitted_auto"


def test_estimate_sidecar_table_bytes_sums_per_tensor_across_shards(tmp_path):
    s0 = tmp_path / "ngram-table-shard-0.safetensors"
    s1 = tmp_path / "ngram-table-shard-1.safetensors"
    _write_header_only_safetensors(
        s0,
        {
            "ngram.weight": ("U32", [500, 16], 12 * GIB),
            "ngram.scales": ("BF16", [500, 4], 1500 * 1024**2),
            "ngram.biases": ("BF16", [500, 4], 1500 * 1024**2),
        },
    )
    _write_header_only_safetensors(
        s1,
        {
            "ngram.weight": ("U32", [500, 16], 12 * GIB),
            "ngram.scales": ("BF16", [500, 4], 1500 * 1024**2),
            "ngram.biases": ("BF16", [500, 4], 1500 * 1024**2),
        },
    )
    total_b, max_t = pgr.estimate_sidecar_table_bytes([s0, s1])
    assert max_t == 24 * GIB
    assert total_b == 24 * GIB + 6000 * 1024**2


def test_hot_cache_mb_default_scales_cleanly_by_host_ram(monkeypatch):
    monkeypatch.delenv(ple_row_gather.HOT_CACHE_MB_ENV, raising=False)
    assert ple_row_gather.hot_cache_mb_default(16 * GIB) == 64
    assert ple_row_gather.hot_cache_mb_default(48 * GIB) == 64
    assert ple_row_gather.hot_cache_mb_default(64 * GIB) == 64
    assert ple_row_gather.hot_cache_mb_default(96 * GIB) == 256
    assert ple_row_gather.hot_cache_mb_default(128 * GIB) == 256
    assert ple_row_gather.hot_cache_mb_default(192 * GIB) == 512
    assert ple_row_gather.hot_cache_mb_default(512 * GIB) == 512

    monkeypatch.setenv(ple_row_gather.HOT_CACHE_MB_ENV, "128")
    assert ple_row_gather.hot_cache_mb_default(128 * GIB) == 128


def test_ple_io_pool_uses_targeted_notify_one_wakeups():
    pool = Path("native/engine/io_pool.h").read_text()
    assert "wake_count = std::min(job.helper_limit, threads_.size());" in pool
    assert "for (size_t i = 0; i < wake_count; ++i)" in pool
    assert "mmap_file_region_zero_copy(" in Path("native/engine/ple_ssd.mm").read_text()


def test_ple_gpu_mmap_defaults_off_and_supports_opt_in(monkeypatch):
    monkeypatch.delenv(pgr.PLE_GPU_MMAP_ENV, raising=False)
    assert pgr.parse_ple_gpu_mmap_mode() == "off"
    monkeypatch.setenv(pgr.PLE_GPU_MMAP_ENV, "1")
    assert pgr.parse_ple_gpu_mmap_mode() == "on"
    monkeypatch.setenv(pgr.PLE_GPU_MMAP_ENV, "auto")
    assert pgr.parse_ple_gpu_mmap_mode() == "auto"
