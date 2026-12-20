# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Auto GPU-resident PLE (hashed n-gram embedding) single-launch Metal gather.

On Macs with sufficient unified memory (for example 64-512 GB Macs running
35B-class models where ``weights + ple_table + headroom + kv <= working_set``),
keeping the quantized n-gram table resident in GPU memory lets PLE hashing,
table gather, and dequantization execute in a **single Metal kernel launch**
directly inside ``mx.compile`` and native ``ReplaySite`` (``qwen4.verify``).

Benefits over SSD-streamed memmap gathers:
* **Zero CPU token-ID readback** (no ``np.asarray(input_ids)`` stall).
* **Zero host-GPU synchronization barrier** between draft and verify steps.
* **Single Metal dispatch** fusing exact 64-bit polynomial rolling n-gram
  hashing (including ``eos_id`` segment resets and signed 64-bit floored
  modulo wrap-around), row gather across ``4-bit``, ``8-bit``, ``2-bit``, or
  unquantized ``BF16``/``FP16`` tables, and inline affine dequantization.
* **Memory-safe auto admission** (:func:`should_use_gpu_ple`): automatically
  enables GPU residency when weights + table + headroom + KV fit safely within
  the Metal working set and ``maxBufferLength``, and seamlessly keeps SSD
  memmap streaming on tighter Macs (16-32 GB) with zero crash risk.
  Controlled by ``MTPLX_PLE_GPU=0|1|auto`` (default ``auto``).
"""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import struct
import threading
from typing import Any, Callable, Optional, Sequence, Union

import mlx.core as mx
import numpy as np

from mtplx.memory_plan import (
    GIB,
    detect_total_ram_bytes,
    os_headroom_floor_bytes,
    parse_memory_limit_bytes,
)

__all__ = [
    "DEFAULT_GPU_PLE_HEADROOM_MAX_BYTES",
    "DEFAULT_GPU_PLE_HEADROOM_MIN_BYTES",
    "GPUPLEAdmission",
    "GpuResidentPLETable",
    "OverlappedPLEStageHandle",
    "PLE_GPU_ENV",
    "PLE_GPU_MMAP_ENV",
    "PLE_LAYER0_OVERLAP_ENV",
    "PLE_REMAINDER_FIRST_ENV",
    "WIDE_AUTO_PREFILL_HEADROOM_FRACTION",
    "WIDE_AUTO_PREFILL_HEADROOM_MAX_BYTES",
    "WIDE_AUTO_PREFILL_HEADROOM_MIN_BYTES",
    "default_gpu_ple_headroom_bytes",
    "estimate_sidecar_table_bytes",
    "gpu_ple_admission_decision",
    "gpu_ple_hash_gather_dequant",
    "join_overlapped_ple_stage",
    "parse_ple_gpu_mmap_mode",
    "parse_ple_gpu_mode",
    "ple_layer0_overlap_enabled",
    "ple_remainder_first_enabled",
    "recommended_working_set_bytes",
    "remainder_first_prefill_spans",
    "should_use_gpu_ple",
    "start_overlapped_ple_stage",
    "wide_auto_prefill_min_headroom_bytes",
]

PLE_GPU_ENV = "MTPLX_PLE_GPU"
PLE_GPU_MMAP_ENV = "MTPLX_PLE_GPU_MMAP"
PLE_LAYER0_OVERLAP_ENV = "MTPLX_QWEN4_PLE_LAYER0_OVERLAP"
PLE_REMAINDER_FIRST_ENV = "MTPLX_QWEN4_PLE_REMAINDER_FIRST"

WIDE_AUTO_PREFILL_HEADROOM_MIN_BYTES = 4 * GIB
WIDE_AUTO_PREFILL_HEADROOM_MAX_BYTES = 12 * GIB
WIDE_AUTO_PREFILL_HEADROOM_FRACTION = 0.35

DEFAULT_GPU_PLE_HEADROOM_MIN_BYTES = 8 * GIB
DEFAULT_GPU_PLE_HEADROOM_MAX_BYTES = 16 * GIB

_SUPPORTED_BITS = (0, 2, 4, 8)
_SUPPORTED_FLOAT_DTYPES = (mx.bfloat16, mx.float16)
_SUPPORTED_TOK_DTYPES = (mx.int32, mx.int64)
_SUPPORTED_PARAM_DTYPES = (mx.int64, mx.uint64)

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_AUTO_VALUES = frozenset({"", "auto"})


def parse_ple_gpu_mode(raw: Optional[str] = None) -> str:
    """Parse ``MTPLX_PLE_GPU`` into ``'auto'``, ``'on'``, or ``'off'``."""

    val = os.environ.get(PLE_GPU_ENV, "auto") if raw is None else raw
    norm = str(val).strip().lower()
    if norm in _AUTO_VALUES:
        return "auto"
    if norm in _TRUE_VALUES:
        return "on"
    if norm in _FALSE_VALUES:
        return "off"
    raise ValueError(
        f"{PLE_GPU_ENV} must be one of '0', '1', or 'auto' (got {val!r})"
    )


def parse_ple_gpu_mmap_mode(raw: Optional[str] = None) -> str:
    """Parse ``MTPLX_PLE_GPU_MMAP`` into ``'auto'``, ``'on'``, or ``'off'``.

    Defaults to ``'off'`` (explicit opt-in via ``MTPLX_PLE_GPU_MMAP=1``) so
    file-backed ``MAP_PRIVATE`` page-table wiring never introduces boot or
    warm-prefill page-fault stalls.
    """

    val = os.environ.get(PLE_GPU_MMAP_ENV, "off") if raw is None else raw
    norm = str(val).strip().lower()
    if norm in _AUTO_VALUES:
        return "auto"
    if norm in _TRUE_VALUES:
        return "on"
    if norm in _FALSE_VALUES:
        return "off"
    raise ValueError(
        f"{PLE_GPU_MMAP_ENV} must be one of '0', '1', or 'auto' (got {val!r})"
    )


_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024


def _safetensors_header_info(path: Path) -> Optional[tuple[int, dict[str, Any]]]:
    """Read ``(data_base_offset, header_dict)`` from a safetensors file without loading tensors."""

    try:
        with path.open("rb") as fh:
            prefix = fh.read(8)
            if len(prefix) != 8:
                return None
            (hdr_len,) = struct.unpack("<Q", prefix)
            if hdr_len == 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            raw = fh.read(hdr_len)
            if len(raw) != hdr_len:
                return None
        header = json.loads(raw.decode("utf-8"))
        if not isinstance(header, dict):
            return None
        return 8 + int(hdr_len), header
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _safetensors_tensor_sizes(path: Path) -> Optional[dict[str, int]]:
    """Return ``{tensor_name: nbytes}`` from a safetensors header, or ``None``."""

    info = _safetensors_header_info(path)
    if info is None:
        return None
    _base, header = info
    sizes: dict[str, int] = {}
    for name, entry in header.items():
        if name == "__metadata__" or not isinstance(entry, dict):
            continue
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            return None
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start:
            return None
        sizes[str(name)] = end - start
    return sizes if sizes else None


def recommended_working_set_bytes(total_ram_bytes: int) -> int:
    """Conservative Metal working-set envelope (~75% of unified RAM).

    Matches Apple Silicon's standard ~75% GPU working-set rule while never
    exceeding ``total_ram_bytes - os_headroom_floor_bytes(total, headless_max=True)``
    so small Macs always preserve their OS headroom floor:
    - 16 GiB  ->  12 GiB
    - 32 GiB  ->  24 GiB
    - 36 GiB  ->  27 GiB (auto SSD n-gram streaming for Qwen4-35B-A3B)
    - 48 GiB  ->  36 GiB
    - 64 GiB  ->  48 GiB (auto GPU-pinned n-gram for Qwen4-35B-A3B Bare/Speed)
    - 96 GiB  ->  72 GiB (auto GPU-pinned n-gram for all Qwen4-35B-A3B tiers)
    - 128 GiB ->  96 GiB
    - 192 GiB -> 144 GiB
    - 256 GiB -> 192 GiB
    - 512 GiB -> 384 GiB
    """

    total = max(0, int(total_ram_bytes))
    if total <= 0:
        return 0
    share_75 = int(total * 0.75)
    os_floor = os_headroom_floor_bytes(total, headless_max=True)
    return min(share_75, max(0, total - os_floor))


def default_gpu_ple_headroom_bytes(total_ram_bytes: int) -> int:
    """Default runtime + activation headroom kept inside the GPU working set.

    Scales smoothly from 8 GiB on <=64 GiB Macs (12 GiB on 96 GiB) up to
    16 GiB on 128 GiB+ Macs, leaving ample room for activations, transients,
    and session working memory alongside weights, GPU-resident PLE, and KV.
    """

    total = max(0, int(total_ram_bytes))
    return int(
        min(
            DEFAULT_GPU_PLE_HEADROOM_MAX_BYTES,
            max(DEFAULT_GPU_PLE_HEADROOM_MIN_BYTES, total // 8),
        )
    )


def _detect_host_max_buffer_length(total_ram_bytes: int) -> Optional[int]:
    """Query live Metal ``max_buffer_length`` only when inspecting the live host tier."""

    host_ram = detect_total_ram_bytes()
    if host_ram is None or int(total_ram_bytes) != int(host_ram):
        return None
    try:
        if not mx.metal.is_available():
            return None
        info = mx.device_info()
        if isinstance(info, dict):
            raw = info.get("max_buffer_length")
            if isinstance(raw, int) and raw > 0:
                return int(raw)
    except Exception:
        return None
    return None


def estimate_sidecar_table_bytes(sidecar: Any) -> tuple[int, int]:
    """Return ``(total_table_bytes, max_single_tensor_bytes)`` for a PLE sidecar.

    Supports production ``_SidecarGather`` instances (single-file planar,
    interleaved, segmented, and multi-shard), ``Path``/string safetensors
    paths, and lightweight duck-typed test sidecars exposing ``table_bytes``
    or ``nbytes``.
    """

    if sidecar is None:
        return 0, 0

    if isinstance(sidecar, (str, Path)):
        p = Path(sidecar)
        tensor_sizes = _safetensors_tensor_sizes(p)
        if tensor_sizes:
            return sum(tensor_sizes.values()), max(tensor_sizes.values())
        try:
            sz = int(p.stat().st_size)
            return sz, sz
        except OSError:
            return 0, 0

    if isinstance(sidecar, (list, tuple)) and sidecar and all(
        isinstance(item, (str, Path)) for item in sidecar
    ):
        per_tensor: dict[str, int] = {}
        header_ok = True
        for item in sidecar:
            shard_sizes = _safetensors_tensor_sizes(Path(item))
            if not shard_sizes:
                header_ok = False
                break
            for name, nbytes in shard_sizes.items():
                per_tensor[name] = per_tensor.get(name, 0) + int(nbytes)
        if header_ok and per_tensor:
            return sum(per_tensor.values()), max(per_tensor.values())
        total = 0
        for item in sidecar:
            try:
                total += int(Path(item).stat().st_size)
            except OSError:
                return 0, 0
        return total, total

    # Multi-shard or segmented sidecars know exact per-map byte totals.
    seg_table = getattr(sidecar, "_segmented_table", None)
    if seg_table is not None and getattr(sidecar, "_use_segmented_gather", False):
        per_map: dict[str, int] = {}
        for name, segs in getattr(seg_table, "segments_by_map", {}).items():
            per_map[name] = sum(
                int(
                    getattr(s, "byte_length", None)
                    or getattr(s, "nbytes", None)
                    or (int(getattr(s, "num_rows", 0)) * int(getattr(s, "row_bytes", 0)))
                )
                for s in segs
            )
        total = sum(per_map.values())
        if total > 0:
            return total, max(per_map.values())

    maps = getattr(sidecar, "_maps", None)
    if isinstance(maps, dict) and maps:
        per_map = {}
        for name, entry in maps.items():
            arr = entry[0] if isinstance(entry, tuple) and len(entry) >= 1 else entry
            nbytes = getattr(arr, "nbytes", None)
            if isinstance(nbytes, (int, np.integer)) and int(nbytes) > 0:
                per_map[name] = int(nbytes)
        total = sum(per_map.values())
        if total > 0:
            return total, max(per_map.values())

    # Fallback: explicit byte metadata (duck-typed mocks or precomputed descriptors).
    for attr in ("table_bytes", "nbytes"):
        raw = getattr(sidecar, attr, None)
        if isinstance(raw, (int, np.integer)) and int(raw) > 0:
            total = int(raw)
            max_tensor = getattr(sidecar, "max_tensor_bytes", None)
            if isinstance(max_tensor, (int, np.integer)) and int(max_tensor) > 0:
                return total, int(max_tensor)
            return total, total

    return 0, 0


@dataclass(frozen=True)
class GPUPLEAdmission:
    """Auditable admission decision for GPU-resident PLE."""

    admitted: bool
    mode: str
    reason: str
    table_bytes: int
    weights_bytes: int
    headroom_bytes: int
    kv_bytes: int
    working_set_bytes: int
    total_ram_bytes: int
    max_tensor_bytes: int
    max_buffer_length: Optional[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "mode": self.mode,
            "reason": self.reason,
            "table_bytes": self.table_bytes,
            "weights_bytes": self.weights_bytes,
            "headroom_bytes": self.headroom_bytes,
            "kv_bytes": self.kv_bytes,
            "working_set_bytes": self.working_set_bytes,
            "total_ram_bytes": self.total_ram_bytes,
            "max_tensor_bytes": self.max_tensor_bytes,
            "max_buffer_length": self.max_buffer_length,
        }


def _parse_memory_limit_bytes(raw: Optional[str]) -> Optional[int]:
    """Parse ``MTPLX_MEMORY_LIMIT_BYTES`` via the unified ``memory_plan`` parser."""

    return parse_memory_limit_bytes(raw)


def gpu_ple_admission_decision(
    sidecar: Any,
    weights_bytes: int,
    total_ram_bytes: Optional[int] = None,
    *,
    kv_bytes: int = 0,
    headroom_bytes: Optional[int] = None,
    working_set_bytes: Optional[int] = None,
    max_buffer_length: Optional[int] = None,
    env_override: Optional[str] = None,
) -> GPUPLEAdmission:
    """Evaluate whether a PLE sidecar should be loaded GPU-resident.

    Admission rule in ``auto`` mode:
        ``weights_bytes + table_bytes + headroom_bytes + kv_bytes <= working_set_bytes``
    plus ``max_tensor_bytes <= max_buffer_length`` (when known) so no single
    GPU buffer ever exceeds Metal's hardware limit.  Honors
    ``MTPLX_MEMORY_LIMIT_BYTES`` when ``working_set_bytes`` is not explicitly
    overridden by the caller.
    """

    mode = parse_ple_gpu_mode(env_override)
    w_bytes = int(weights_bytes)
    kv_b = max(0, int(kv_bytes))
    ram = (
        int(total_ram_bytes)
        if total_ram_bytes is not None
        else int(detect_total_ram_bytes() or 0)
    )
    eff_ram = ram
    eff_ws = (
        max(0, int(working_set_bytes))
        if working_set_bytes is not None
        else recommended_working_set_bytes(ram)
    )
    if working_set_bytes is None:
        env_limit = parse_memory_limit_bytes(os.environ.get("MTPLX_MEMORY_LIMIT_BYTES"))
        if env_limit is not None:
            if eff_ws <= 0 or env_limit < eff_ws:
                inferred_ram = int(round(float(env_limit) / 0.75))
                eff_ram = min(ram, inferred_ram) if ram > 0 else inferred_ram
            eff_ws = min(eff_ws, env_limit) if eff_ws > 0 else env_limit
    eff_headroom = (
        max(0, int(headroom_bytes))
        if headroom_bytes is not None
        else default_gpu_ple_headroom_bytes(eff_ram)
    )
    eff_max_buf = (
        int(max_buffer_length)
        if max_buffer_length is not None
        else _detect_host_max_buffer_length(ram)
    )
    table_bytes, max_tensor_bytes = estimate_sidecar_table_bytes(sidecar)

    def _make(admitted: bool, reason: str) -> GPUPLEAdmission:
        return GPUPLEAdmission(
            admitted=admitted,
            mode=mode,
            reason=reason,
            table_bytes=table_bytes,
            weights_bytes=w_bytes,
            headroom_bytes=eff_headroom,
            kv_bytes=kv_b,
            working_set_bytes=eff_ws,
            total_ram_bytes=ram,
            max_tensor_bytes=max_tensor_bytes,
            max_buffer_length=eff_max_buf,
        )

    if mode == "off":
        return _make(False, "disabled_by_env")
    if sidecar is None:
        return _make(False, "no_sidecar")

    bits = getattr(sidecar, "bits", None)
    if bits is not None and int(bits) not in _SUPPORTED_BITS:
        return _make(False, f"unsupported_bits:{int(bits)}")

    if table_bytes <= 0:
        return _make(False, "empty_table")

    if eff_max_buf is not None and eff_max_buf > 0 and max_tensor_bytes > eff_max_buf:
        return _make(False, "exceeds_max_buffer_length")

    if mode == "on":
        return _make(True, "forced_on")

    if eff_ws <= 0:
        return _make(False, "ram_unknown")
    if w_bytes < 0:
        return _make(False, "invalid_weights_bytes")

    needed = w_bytes + table_bytes + eff_headroom + kv_b
    if needed <= eff_ws:
        return _make(True, "admitted_auto")
    return _make(False, "exceeds_working_set")


def should_use_gpu_ple(
    sidecar: Any,
    weights_bytes: int,
    total_ram_bytes: Optional[int] = None,
    *,
    kv_bytes: int = 0,
    headroom_bytes: Optional[int] = None,
    working_set_bytes: Optional[int] = None,
    max_buffer_length: Optional[int] = None,
    env_override: Optional[str] = None,
) -> bool:
    """Return True when the PLE table should be promoted to GPU-resident buffers.

    Respects ``MTPLX_PLE_GPU=0|1|auto`` (default ``auto``) and guarantees
    automatic fallback to SSD memmap streaming whenever
    ``weights_bytes + table_bytes + headroom_bytes + kv_bytes > working_set``
    or a single tensor would exceed Metal ``maxBufferLength``.
    """

    return gpu_ple_admission_decision(
        sidecar,
        weights_bytes,
        total_ram_bytes,
        kv_bytes=kv_bytes,
        headroom_bytes=headroom_bytes,
        working_set_bytes=working_set_bytes,
        max_buffer_length=max_buffer_length,
        env_override=env_override,
    ).admitted


# ---------------------------------------------------------------------------
# Pure-GPU single-launch Metal kernel: hash + gather + dequantize
# ---------------------------------------------------------------------------

_METAL_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_HASH_AND_BROADCAST_BODY = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint h = threadgroup_position_in_grid.x;
        const uint s = threadgroup_position_in_grid.y;
        const uint b = threadgroup_position_in_grid.z;
        const uint seq_len = threadgroups_per_grid.y;

        uint32_t row_lo = 0u;
        uint32_t row_hi = 0u;
        if (lane == 0u) {
            const uint ngram_group = h / HEADS_PER_NGRAM;
            const uint ngram_order = ngram_group + 2u;
            const size_t win_stride = static_cast<size_t>(seq_len) + static_cast<size_t>(CTX_LEN);
            const size_t idx =
                static_cast<size_t>(b) * win_stride +
                static_cast<size_t>(CTX_LEN) +
                static_cast<size_t>(s);

            const int64_t tok0 = static_cast<int64_t>(token_window[idx]);
            uint64_t acc_u =
                static_cast<uint64_t>(tok0) * static_cast<uint64_t>(mult[0]);

            bool hit_eos = false;
            for (uint p = 1u; p < ngram_order; ++p) {
                const int64_t raw_tok =
                    static_cast<int64_t>(token_window[idx - static_cast<size_t>(p)]);
                if (raw_tok == EOS_ID) {
                    hit_eos = true;
                }
                const int64_t tok = hit_eos ? EOS_ID : raw_tok;
                acc_u ^= static_cast<uint64_t>(tok) * static_cast<uint64_t>(mult[p]);
            }

            // Exact two's-complement signed 64-bit floored remainder matching
            // NumPy ``mixed % sizes`` and MLX ``mx.remainder(mixed, sizes)``,
            // including full 64-bit wrap-around into bit 63 (negative int64)
            // and INT64_MIN without signed overflow UB.
            const int64_t acc_s = static_cast<int64_t>(acc_u);
            const uint64_t u_sz = static_cast<uint64_t>(sizes[h]);
            const uint64_t mag = (acc_s < 0ll) ? (0ull - acc_u) : acc_u;
            const uint64_t r = mag % u_sz;
            const uint64_t rem = (acc_s < 0ll && r != 0ull) ? (u_sz - r) : r;
            const uint64_t row_idx = rem + static_cast<uint64_t>(offs[h]);

            row_lo = static_cast<uint32_t>(row_idx);
            row_hi = static_cast<uint32_t>(row_idx >> 32);
        }
        const uint64_t row_idx =
            (static_cast<uint64_t>(simd_broadcast(row_hi, ushort(0))) << 32) |
            static_cast<uint64_t>(simd_broadcast(row_lo, ushort(0)));

        const size_t out_row_off =
            ((static_cast<size_t>(b) * static_cast<size_t>(seq_len) +
              static_cast<size_t>(s)) *
                 static_cast<size_t>(TOTAL_HEADS) +
             static_cast<size_t>(h)) *
            static_cast<size_t>(HEAD_DIM);
"""


def _dtype_tag(dtype: mx.Dtype) -> str:
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float16:
        return "f16"
    if dtype == mx.int32:
        return "i32"
    if dtype == mx.int64:
        return "i64"
    if dtype == mx.uint64:
        return "u64"
    return str(dtype).replace(".", "_")


def _eos_tag(eos_id: int) -> str:
    return f"neg{-eos_id}" if eos_id < 0 else str(eos_id)


@lru_cache(maxsize=64)
def _gpu_ple_quant_kernel(
    ngram_size: int,
    heads_per_ngram: int,
    head_dim: int,
    eos_id: int,
    bits: int,
    group_size: int,
    tok_dtype: mx.Dtype,
    param_dtype: mx.Dtype,
    src_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
    raw_byte_buffers: bool = False,
    w_byte_offset: int = 0,
    s_byte_offset: int = 0,
    b_byte_offset: int = 0,
):
    ctx_len = ngram_size - 1
    total_heads = ctx_len * heads_per_ngram
    w_cols = (head_dim * bits) // 32
    g_cols = head_dim // group_size
    vals_per_word = 32 // bits
    q_mask = (1 << bits) - 1

    header = (
        _METAL_HEADER
        + f"constant constexpr uint NGRAM_SIZE = {ngram_size}u;\n"
        + f"constant constexpr uint CTX_LEN = {ctx_len}u;\n"
        + f"constant constexpr uint HEADS_PER_NGRAM = {heads_per_ngram}u;\n"
        + f"constant constexpr uint TOTAL_HEADS = {total_heads}u;\n"
        + f"constant constexpr uint HEAD_DIM = {head_dim}u;\n"
        + f"constant constexpr int64_t EOS_ID = {int(eos_id)}ll;\n"
        + f"constant constexpr uint W_COLS = {w_cols}u;\n"
        + f"constant constexpr uint G_COLS = {g_cols}u;\n"
        + f"constant constexpr uint BITS = {bits}u;\n"
        + f"constant constexpr uint GROUP_SIZE = {group_size}u;\n"
        + f"constant constexpr uint VALS_PER_WORD = {vals_per_word}u;\n"
        + f"constant constexpr uint Q_MASK = {q_mask}u;\n"
    )
    if raw_byte_buffers:
        header += (
            f"constant constexpr size_t W_BYTE_OFF = {int(w_byte_offset)}ul;\n"
            + f"constant constexpr size_t S_BYTE_OFF = {int(s_byte_offset)}ul;\n"
            + f"constant constexpr size_t B_BYTE_OFF = {int(b_byte_offset)}ul;\n"
        )
        ptr_setup = """
        const device uint* w_ptr = reinterpret_cast<const device uint*>(weight + W_BYTE_OFF);
        const device SrcT* s_ptr = reinterpret_cast<const device SrcT*>(scales + S_BYTE_OFF);
        const device SrcT* b_ptr = reinterpret_cast<const device SrcT*>(biases + B_BYTE_OFF);
        """
        suffix = f"_mm_w{int(w_byte_offset)}_s{int(s_byte_offset)}_b{int(b_byte_offset)}"
    else:
        ptr_setup = """
        const device uint* w_ptr = weight;
        const device SrcT* s_ptr = scales;
        const device SrcT* b_ptr = biases;
        """
        suffix = ""
    source = (
        _HASH_AND_BROADCAST_BODY
        + ptr_setup
        + """
        const size_t w_row_off = static_cast<size_t>(row_idx) * static_cast<size_t>(W_COLS);
        const size_t g_row_off = static_cast<size_t>(row_idx) * static_cast<size_t>(G_COLS);

        for (uint col = lane; col < HEAD_DIM; col += 32u) {
            const uint word_idx = col / VALS_PER_WORD;
            const uint shift = (col - word_idx * VALS_PER_WORD) * BITS;
            const uint word = w_ptr[w_row_off + static_cast<size_t>(word_idx)];
            const uint q = (word >> shift) & Q_MASK;
            const uint g = col / GROUP_SIZE;
            const SrcT sc = s_ptr[g_row_off + static_cast<size_t>(g)];
            const SrcT bi = b_ptr[g_row_off + static_cast<size_t>(g)];
            const SrcT deq = static_cast<SrcT>(float(q) * float(sc) + float(bi));
            out[out_row_off + static_cast<size_t>(col)] = static_cast<OutT>(deq);
        }
    """
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_gpu_ple_q_n{ngram_size}_hp{heads_per_ngram}_d{head_dim}_"
            f"e{_eos_tag(eos_id)}_b{bits}_g{group_size}_"
            f"{_dtype_tag(tok_dtype)}_{_dtype_tag(param_dtype)}_"
            f"{_dtype_tag(src_dtype)}_{_dtype_tag(out_dtype)}{suffix}"
        ),
        input_names=[
            "token_window",
            "mult",
            "sizes",
            "offs",
            "weight",
            "scales",
            "biases",
        ],
        output_names=["out"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=64)
def _gpu_ple_raw_kernel(
    ngram_size: int,
    heads_per_ngram: int,
    head_dim: int,
    eos_id: int,
    tok_dtype: mx.Dtype,
    param_dtype: mx.Dtype,
    src_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
    raw_byte_buffers: bool = False,
    w_byte_offset: int = 0,
):
    ctx_len = ngram_size - 1
    total_heads = ctx_len * heads_per_ngram

    header = (
        _METAL_HEADER
        + f"constant constexpr uint NGRAM_SIZE = {ngram_size}u;\n"
        + f"constant constexpr uint CTX_LEN = {ctx_len}u;\n"
        + f"constant constexpr uint HEADS_PER_NGRAM = {heads_per_ngram}u;\n"
        + f"constant constexpr uint TOTAL_HEADS = {total_heads}u;\n"
        + f"constant constexpr uint HEAD_DIM = {head_dim}u;\n"
        + f"constant constexpr int64_t EOS_ID = {int(eos_id)}ll;\n"
    )
    if raw_byte_buffers:
        header += f"constant constexpr size_t W_BYTE_OFF = {int(w_byte_offset)}ul;\n"
        ptr_setup = """
        const device SrcT* w_ptr = reinterpret_cast<const device SrcT*>(weight + W_BYTE_OFF);
        """
        suffix = f"_mm_w{int(w_byte_offset)}"
    else:
        ptr_setup = """
        const device SrcT* w_ptr = weight;
        """
        suffix = ""
    source = (
        _HASH_AND_BROADCAST_BODY
        + ptr_setup
        + """
        const size_t w_row_off = static_cast<size_t>(row_idx) * static_cast<size_t>(HEAD_DIM);

        for (uint col = lane; col < HEAD_DIM; col += 32u) {
            const SrcT val = w_ptr[w_row_off + static_cast<size_t>(col)];
            out[out_row_off + static_cast<size_t>(col)] = static_cast<OutT>(val);
        }
    """
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_gpu_ple_raw_n{ngram_size}_hp{heads_per_ngram}_d{head_dim}_"
            f"e{_eos_tag(eos_id)}_"
            f"{_dtype_tag(tok_dtype)}_{_dtype_tag(param_dtype)}_"
            f"{_dtype_tag(src_dtype)}_{_dtype_tag(out_dtype)}{suffix}"
        ),
        input_names=["token_window", "mult", "sizes", "offs", "weight"],
        output_names=["out"],
        header=header,
        source=source,
    )


def _normalize_param_arrays(
    mult: mx.array, sizes: mx.array, offs: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.Dtype]:
    """Ensure ``mult``, ``sizes``, ``offs`` share a single 64-bit integer dtype."""

    if (
        mult.dtype == sizes.dtype == offs.dtype
        and mult.dtype in _SUPPORTED_PARAM_DTYPES
    ):
        return mult, sizes, offs, mult.dtype
    target = (
        mx.uint64
        if mx.uint64 in (mult.dtype, sizes.dtype, offs.dtype)
        else mx.int64
    )
    return (
        mult if mult.dtype == target else mult.astype(target),
        sizes if sizes.dtype == target else sizes.astype(target),
        offs if offs.dtype == target else offs.astype(target),
        target,
    )


def gpu_ple_hash_gather_dequant(
    token_window: mx.array,
    mult: mx.array,
    sizes: mx.array,
    offs: mx.array,
    weight: mx.array,
    scales: Optional[mx.array] = None,
    biases: Optional[mx.array] = None,
    *,
    eos_id: int,
    ngram_size: int,
    heads_per_ngram: int,
    bits: int,
    group_size: int = 32,
    src_dtype: Optional[mx.Dtype] = None,
    out_dtype: Optional[mx.Dtype] = None,
    flatten_heads: bool = False,
    raw_byte_buffers: bool = False,
    w_byte_offset: int = 0,
    s_byte_offset: int = 0,
    b_byte_offset: int = 0,
    explicit_head_dim: Optional[int] = None,
) -> mx.array:
    """Single-launch GPU PLE hash + gather + dequantize kernel.

    All inputs are MLX GPU arrays, making this 100% compatible with
    ``mx.compile`` and native ``ReplaySite`` pinning with zero CPU readback
    and zero host-GPU synchronization.

    Args:
        token_window: ``[B, S + ngram_size - 1]`` ``int32`` or ``int64`` GPU
            array holding the ``ngram_size - 1`` previous tokens prepended to
            the current ``S`` token IDs.
        mult: ``[ngram_size]`` ``int64`` or ``uint64`` hash multipliers.
        sizes: ``[total_heads]`` ``int64`` or ``uint64`` per-head table sizes.
        offs: ``[total_heads]`` ``int64`` or ``uint64`` per-head row offsets.
        weight: ``[V_total, w_cols]`` ``uint32`` packed table (``bits > 0``)
            or ``[V_total, head_dim]`` ``bf16``/``fp16`` table (``bits == 0``).
        scales: ``[V_total, g_cols]`` ``bf16``/``fp16`` scales (required when
            ``bits > 0``; ``None`` when ``bits == 0``).
        biases: ``[V_total, g_cols]`` ``bf16``/``fp16`` biases (required when
            ``bits > 0``; ``None`` when ``bits == 0``).
        eos_id: EOS token ID for n-gram segment resets.
        ngram_size: Maximum n-gram order (e.g. ``3`` for bigrams + trigrams).
        heads_per_ngram: Number of hash heads per n-gram order.
        bits: Quantization bit-width (``0`` for BF16/FP16, or ``2``, ``4``, ``8``).
        group_size: Quantization group size (ignored when ``bits == 0``).
        src_dtype: Optional explicit source float dtype when ``weight`` (raw)
            or ``scales``/``biases`` are passed as raw ``uint16`` views.
        out_dtype: Output float dtype (``mx.bfloat16`` or ``mx.float16``;
            defaults to ``src_dtype``).
        flatten_heads: If ``False`` (default), returns shape
            ``[B, S, total_heads, head_dim]``. If ``True``, writes directly
            into ``[B, S, total_heads * head_dim]`` with zero reshape dispatch.
    """

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(
            "gpu_ple_hash_gather_dequant requires an active Metal GPU device"
        )

    ng = int(ngram_size)
    hp = int(heads_per_ngram)
    bits_i = int(bits)
    gs = int(group_size)
    if ng < 2:
        raise ValueError(f"ngram_size must be >= 2, got {ng}")
    if hp <= 0:
        raise ValueError(f"heads_per_ngram must be positive, got {hp}")
    if bits_i not in _SUPPORTED_BITS:
        raise ValueError(
            f"Unsupported bits={bits_i}; expected one of {_SUPPORTED_BITS}"
        )

    ctx_len = ng - 1
    total_heads = ctx_len * hp

    if token_window.ndim != 2:
        raise ValueError(
            f"token_window must be 2-D [B, S + ngram_size - 1], got {tuple(token_window.shape)}"
        )
    B = int(token_window.shape[0])
    W = int(token_window.shape[1])
    if W < ctx_len:
        raise ValueError(
            f"token_window width {W} < ngram_size - 1 ({ctx_len})"
        )
    S = W - ctx_len

    if mult.shape != (ng,):
        raise ValueError(f"mult shape {tuple(mult.shape)} != ({ng},)")
    if sizes.shape != (total_heads,):
        raise ValueError(f"sizes shape {tuple(sizes.shape)} != ({total_heads},)")
    if offs.shape != (total_heads,):
        raise ValueError(f"offs shape {tuple(offs.shape)} != ({total_heads},)")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D, got {tuple(weight.shape)}")

    if raw_byte_buffers:
        if weight.dtype != mx.uint8:
            raise TypeError(f"raw_byte_buffers weight must be uint8, got {weight.dtype}")
        if explicit_head_dim is None or int(explicit_head_dim) <= 0:
            raise ValueError("raw_byte_buffers requires positive explicit_head_dim")
        if src_dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise TypeError(f"raw_byte_buffers requires bf16/fp16 src_dtype, got {src_dtype}")
        head_dim = int(explicit_head_dim)
        eff_src_dt = src_dtype
        w_in = weight
        if bits_i == 0:
            if int(w_byte_offset) % 2 != 0:
                raise ValueError(f"w_byte_offset={w_byte_offset} must be 2-byte aligned")
            s_in = None
            b_in = None
        else:
            if scales is None or biases is None:
                raise ValueError("scales and biases are required when bits > 0")
            if scales.dtype != mx.uint8 or biases.dtype != mx.uint8:
                raise TypeError("raw_byte_buffers scales/biases must be uint8")
            if int(w_byte_offset) % 4 != 0 or int(s_byte_offset) % 2 != 0 or int(b_byte_offset) % 2 != 0:
                raise ValueError("raw_byte_buffers offsets must respect element alignment")
            if gs <= 0 or head_dim % gs != 0:
                raise ValueError(f"head_dim={head_dim} is not divisible by group_size={gs}")
            s_in, b_in = scales, biases
    elif bits_i == 0:
        head_dim = int(weight.shape[1])
        if weight.dtype in _SUPPORTED_FLOAT_DTYPES:
            eff_src_dt = weight.dtype
            if src_dtype is not None and src_dtype != eff_src_dt:
                raise ValueError(
                    f"src_dtype={src_dtype} mismatches weight.dtype={weight.dtype}"
                )
            w_in = weight
        elif weight.dtype == mx.uint16 and src_dtype in _SUPPORTED_FLOAT_DTYPES:
            eff_src_dt = src_dtype
            w_in = weight.view(eff_src_dt)
        else:
            raise TypeError(
                f"Unquantized weight must be bf16/fp16 (or uint16 with src_dtype), got {weight.dtype}"
            )
        s_in = None
        b_in = None
    else:
        if weight.dtype != mx.uint32:
            raise TypeError(
                f"Quantized weight must have dtype uint32, got {weight.dtype}"
            )
        if scales is None or biases is None:
            raise ValueError("scales and biases are required when bits > 0")
        if gs <= 0:
            raise ValueError(f"group_size must be positive, got {gs}")
        w_cols = int(weight.shape[1])
        if (w_cols * 32) % bits_i != 0:
            raise ValueError(
                f"w_cols={w_cols} * 32 is not divisible by bits={bits_i}"
            )
        head_dim = (w_cols * 32) // bits_i
        if head_dim % gs != 0:
            raise ValueError(
                f"head_dim={head_dim} is not divisible by group_size={gs}"
            )
        g_cols = head_dim // gs
        expected_sb_shape = (int(weight.shape[0]), g_cols)
        if tuple(scales.shape) != expected_sb_shape or tuple(biases.shape) != expected_sb_shape:
            raise ValueError(
                f"scales/biases shape mismatch: expected {expected_sb_shape}, "
                f"got scales={tuple(scales.shape)} biases={tuple(biases.shape)}"
            )
        if scales.dtype in _SUPPORTED_FLOAT_DTYPES and biases.dtype == scales.dtype:
            eff_src_dt = scales.dtype
            if src_dtype is not None and src_dtype != eff_src_dt:
                raise ValueError(
                    f"src_dtype={src_dtype} mismatches scales.dtype={scales.dtype}"
                )
            s_in, b_in = scales, biases
        elif (
            scales.dtype == mx.uint16
            and biases.dtype == mx.uint16
            and src_dtype in _SUPPORTED_FLOAT_DTYPES
        ):
            eff_src_dt = src_dtype
            s_in = scales.view(eff_src_dt)
            b_in = biases.view(eff_src_dt)
        else:
            raise TypeError(
                f"scales/biases must match and be bf16/fp16 (or uint16 with src_dtype), "
                f"got scales={scales.dtype}, biases={biases.dtype}"
            )
        w_in = weight

    tgt_dt = eff_src_dt if out_dtype is None else out_dtype
    if tgt_dt not in _SUPPORTED_FLOAT_DTYPES:
        raise TypeError(
            f"out_dtype must be bfloat16 or float16, got {tgt_dt}"
        )

    out_shape = (
        (B, S, total_heads * head_dim)
        if flatten_heads
        else (B, S, total_heads, head_dim)
    )
    if B == 0 or S == 0:
        return mx.zeros(out_shape, dtype=tgt_dt)

    tw = (
        token_window
        if token_window.dtype in _SUPPORTED_TOK_DTYPES
        else token_window.astype(mx.int64)
    )
    m_in, sz_in, of_in, param_dt = _normalize_param_arrays(mult, sizes, offs)

    grid = (32 * total_heads, S, B)
    threadgroup = (32, 1, 1)

    if bits_i == 0:
        kernel = _gpu_ple_raw_kernel(
            ng,
            hp,
            head_dim,
            int(eos_id),
            tw.dtype,
            param_dt,
            eff_src_dt,
            tgt_dt,
            bool(raw_byte_buffers),
            int(w_byte_offset) if raw_byte_buffers else 0,
        )
        (out,) = kernel(
            inputs=[tw, m_in, sz_in, of_in, w_in],
            template=[
                ("TokT", tw.dtype),
                ("ParamT", param_dt),
                ("SrcT", eff_src_dt),
                ("OutT", tgt_dt),
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[out_shape],
            output_dtypes=[tgt_dt],
        )
        return out

    kernel = _gpu_ple_quant_kernel(
        ng,
        hp,
        head_dim,
        int(eos_id),
        bits_i,
        gs,
        tw.dtype,
        param_dt,
        eff_src_dt,
        tgt_dt,
        bool(raw_byte_buffers),
        int(w_byte_offset) if raw_byte_buffers else 0,
        int(s_byte_offset) if raw_byte_buffers else 0,
        int(b_byte_offset) if raw_byte_buffers else 0,
    )
    (out,) = kernel(
        inputs=[tw, m_in, sz_in, of_in, w_in, s_in, b_in],
        template=[
            ("TokT", tw.dtype),
            ("ParamT", param_dt),
            ("SrcT", eff_src_dt),
            ("OutT", tgt_dt),
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[out_shape],
        output_dtypes=[tgt_dt],
    )
    return out


# ---------------------------------------------------------------------------
# GpuResidentPLETable: sidecar binding + ReplaySite pinning
# ---------------------------------------------------------------------------


def _dtype_tag_to_mlx(tag: str) -> mx.Dtype:
    norm = str(tag).strip().upper()
    if norm == "BF16":
        return mx.bfloat16
    if norm == "F16":
        return mx.float16
    if norm == "U32":
        return mx.uint32
    raise ValueError(f"Unsupported PLE safetensors dtype tag: {tag!r}")


def _unwrap_ngram_embedding(embedding: Any) -> Any:
    if hasattr(embedding, "ple_embedding"):
        return embedding.ple_embedding
    return embedding


def _extract_embedding_params(
    embedding: Any,
) -> tuple[mx.array, mx.array, mx.array, int, int, int]:
    emb = _unwrap_ngram_embedding(embedding)
    mult = emb.layer_multipliers
    sizes = emb.ngram_heads_vocab_sizes
    offs = emb.ngram_heads_offsets
    if not isinstance(mult, mx.array):
        mult = mx.array(np.asarray(mult, dtype=np.int64), dtype=mx.int64)
    if not isinstance(sizes, mx.array):
        sizes = mx.array(np.asarray(sizes, dtype=np.int64), dtype=mx.int64)
    if not isinstance(offs, mx.array):
        offs = mx.array(np.asarray(offs, dtype=np.int64), dtype=mx.int64)
    return (
        mult,
        sizes,
        offs,
        int(emb.eos_id),
        int(emb.ngram_size),
        int(emb.heads_per_ngram),
    )


def _load_safetensors_table_arrays(
    paths: Sequence[Path],
    *,
    bits: Optional[int] = None,
    group_size: Optional[int] = None,
) -> tuple[mx.array, Optional[mx.array], Optional[mx.array], int, int]:
    """Load ``ngram.{weight,scales,biases}`` via mmap-backed ``mx.load``."""

    if not paths:
        raise ValueError("paths must be non-empty")

    weights: list[mx.array] = []
    scales_list: list[mx.array] = []
    biases_list: list[mx.array] = []
    eff_bits = bits
    eff_gs = group_size

    for idx, p in enumerate(paths):
        loaded, meta = mx.load(str(p), return_metadata=True)
        if idx == 0:
            if eff_bits is None:
                eff_bits = int(meta.get("ngram_bits", 4))
            if eff_gs is None:
                eff_gs = int(meta.get("ngram_group_size", 32))
        if "ngram.weight" not in loaded:
            raise KeyError(f"{p} is missing 'ngram.weight'")
        weights.append(loaded["ngram.weight"])
        if int(eff_bits) > 0:
            if "ngram.scales" not in loaded or "ngram.biases" not in loaded:
                raise KeyError(
                    f"{p} is missing 'ngram.scales' or 'ngram.biases' for bits={eff_bits}"
                )
            scales_list.append(loaded["ngram.scales"])
            biases_list.append(loaded["ngram.biases"])

    assert eff_bits is not None and eff_gs is not None
    w = weights[0] if len(weights) == 1 else mx.concatenate(weights, axis=0)
    if int(eff_bits) == 0:
        return w, None, None, 0, int(eff_gs)
    s = scales_list[0] if len(scales_list) == 1 else mx.concatenate(scales_list, axis=0)
    b = biases_list[0] if len(biases_list) == 1 else mx.concatenate(biases_list, axis=0)
    return w, s, b, int(eff_bits), int(eff_gs)


def _try_mmap_safetensors_table_arrays(
    path: Path,
    *,
    bits: Optional[int] = None,
    group_size: Optional[int] = None,
) -> Optional[tuple[mx.array, Optional[mx.array], Optional[mx.array], int, int, dict[str, Any]]]:
    """Attempt zero-copy page-aligned ``mmap`` GPU wrapping via ``mtplx._engine``.

    Returns ``None`` whenever ``MTPLX_PLE_GPU_MMAP=0``, the native engine lacks
    ``mmap_safetensors_buffer``, tensor alignment is unsuitable, or MLX declines
    no-copy buffer adoption (caller falls back cleanly to ``mx.load``).
    """

    if parse_ple_gpu_mmap_mode() == "off":
        return None
    try:
        from mtplx import _engine as native_engine  # type: ignore[attr-defined]
    except Exception:
        return None
    mmap_fn = getattr(native_engine, "mmap_safetensors_buffer", None)
    if not callable(mmap_fn):
        return None
    info = _safetensors_header_info(path)
    if info is None:
        return None
    data_base, header = info
    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    eff_bits = int(meta.get("ngram_bits", 4)) if bits is None else int(bits)
    eff_gs = int(meta.get("ngram_group_size", 32)) if group_size is None else int(group_size)
    if eff_bits not in _SUPPORTED_BITS:
        return None
    w_entry = header.get("ngram.weight")
    if not isinstance(w_entry, dict):
        return None
    w_shape = w_entry.get("shape")
    w_offsets = w_entry.get("data_offsets")
    if not isinstance(w_shape, list) or len(w_shape) != 2 or not isinstance(w_offsets, list) or len(w_offsets) != 2:
        return None
    rows = int(w_shape[0])
    w_cols = int(w_shape[1])
    w_start, w_end = int(w_offsets[0]), int(w_offsets[1])
    w_nbytes = w_end - w_start
    if rows <= 0 or w_cols <= 0 or w_nbytes <= 0:
        return None
    try:
        w_res = mmap_fn(str(path), data_base + w_start, w_nbytes)
    except Exception:
        return None
    if w_res is None:
        return None
    w_arr, w_pad = w_res
    w_pad_i = int(w_pad)
    if eff_bits == 0:
        if w_pad_i % 2 != 0:
            return None
        try:
            src_dt = _dtype_tag_to_mlx(str(w_entry.get("dtype", "")))
        except ValueError:
            return None
        if src_dt not in _SUPPORTED_FLOAT_DTYPES:
            return None
        return (
            w_arr,
            None,
            None,
            0,
            eff_gs,
            {
                "raw_byte_buffers": True,
                "w_byte_offset": w_pad_i,
                "s_byte_offset": 0,
                "b_byte_offset": 0,
                "src_dtype": src_dt,
                "head_dim": w_cols,
                "rows": rows,
                "table_bytes": w_nbytes,
            },
        )
    if w_pad_i % 4 != 0 or (w_cols * 32) % eff_bits != 0:
        return None
    head_dim = (w_cols * 32) // eff_bits
    s_entry = header.get("ngram.scales")
    b_entry = header.get("ngram.biases")
    if not isinstance(s_entry, dict) or not isinstance(b_entry, dict):
        return None
    s_offsets = s_entry.get("data_offsets")
    b_offsets = b_entry.get("data_offsets")
    if (
        not isinstance(s_offsets, list)
        or len(s_offsets) != 2
        or not isinstance(b_offsets, list)
        or len(b_offsets) != 2
    ):
        return None
    s_start, s_end = int(s_offsets[0]), int(s_offsets[1])
    b_start, b_end = int(b_offsets[0]), int(b_offsets[1])
    s_nbytes = s_end - s_start
    b_nbytes = b_end - b_start
    if s_nbytes <= 0 or b_nbytes <= 0:
        return None
    try:
        src_dt = _dtype_tag_to_mlx(str(s_entry.get("dtype", "")))
        b_dt = _dtype_tag_to_mlx(str(b_entry.get("dtype", "")))
    except ValueError:
        return None
    if src_dt not in _SUPPORTED_FLOAT_DTYPES or b_dt != src_dt:
        return None
    try:
        s_res = mmap_fn(str(path), data_base + s_start, s_nbytes)
        b_res = mmap_fn(str(path), data_base + b_start, b_nbytes)
    except Exception:
        return None
    if s_res is None or b_res is None:
        return None
    s_arr, s_pad = s_res
    b_arr, b_pad = b_res
    s_pad_i, b_pad_i = int(s_pad), int(b_pad)
    if s_pad_i % 2 != 0 or b_pad_i % 2 != 0:
        return None
    return (
        w_arr,
        s_arr,
        b_arr,
        eff_bits,
        eff_gs,
        {
            "raw_byte_buffers": True,
            "w_byte_offset": w_pad_i,
            "s_byte_offset": s_pad_i,
            "b_byte_offset": b_pad_i,
            "src_dtype": src_dt,
            "head_dim": head_dim,
            "rows": rows,
            "table_bytes": w_nbytes + s_nbytes + b_nbytes,
        },
    )


def _sidecar_safetensors_paths(sidecar: Any) -> Optional[list[Path]]:
    """Return ordered safetensors file path(s) backing ``sidecar``, or ``None``."""

    layout = getattr(sidecar, "row_layout", "planar")
    if layout == "interleaved":
        return None

    seg_table = getattr(sidecar, "_segmented_table", None)
    if layout == "segmented_sharded" and seg_table is not None:
        weight_segs = getattr(seg_table, "segments_by_map", {}).get("weight", ())
        seen: set[tuple[int, str]] = set()
        ordered: list[tuple[int, Path]] = []
        for seg in weight_segs:
            p_str = str(getattr(seg, "path", ""))
            s_idx = int(getattr(seg, "shard_idx", 0))
            key = (s_idx, p_str)
            if p_str and key not in seen:
                seen.add(key)
                ordered.append((s_idx, Path(p_str)))
        ordered.sort(key=lambda item: item[0])
        if ordered and all(p.is_file() for _, p in ordered):
            return [p for _, p in ordered]
        return None

    maps = getattr(sidecar, "_maps", None)
    if isinstance(maps, dict) and "weight" in maps:
        mm = maps["weight"][0]
        fname = getattr(mm, "filename", None)
        if fname:
            p = Path(str(fname))
            if p.is_file() and p.suffix == ".safetensors":
                return [p]
    return None


def _sidecar_numpy_to_mlx(sidecar: Any) -> tuple[mx.array, Optional[mx.array], Optional[mx.array]]:
    """Fallback conversion from a sidecar's ``_maps`` memmaps/ndarrays to MLX arrays."""

    bits = int(sidecar.bits)
    maps = sidecar._maps

    def _to_mx(name: str) -> mx.array:
        arr_np, tag = maps[name]
        if arr_np is None:
            raise ValueError(f"sidecar._maps[{name!r}] has no backing array")
        c_arr = np.ascontiguousarray(arr_np)
        dt = _dtype_tag_to_mlx(tag)
        if dt in (mx.bfloat16, mx.float16):
            if c_arr.dtype != np.uint16:
                c_arr = c_arr.view(np.uint16)
            return mx.array(c_arr).view(dt)
        return mx.array(c_arr)

    w = _to_mx("weight")
    if bits == 0:
        return w, None, None
    return w, _to_mx("scales"), _to_mx("biases")


class GpuResidentPLETable:
    """GPU-resident PLE table with pinned buffers for ``mx.compile`` & ``ReplaySite``.

    Holds the contiguous, evaluated GPU table arrays (``weight``, plus
    ``scales``/``biases`` when quantized) alongside the evaluated hash
    parameter arrays (``mult``, ``sizes``, ``offs``).  Callers attach this
    object to ``NGramEmbedding`` and expose :meth:`pin_arrays` to
    ``ReplaySite`` (for example via ``_v3_pack``) so native command-buffer
    replay binds the table buffers directly without copying them.
    """

    def __init__(
        self,
        *,
        weight: mx.array,
        scales: Optional[mx.array],
        biases: Optional[mx.array],
        mult: mx.array,
        sizes: mx.array,
        offs: mx.array,
        eos_id: int,
        ngram_size: int,
        heads_per_ngram: int,
        bits: int,
        group_size: int = 32,
        source_path: Optional[str] = None,
        load_kind: str = "arrays",
        eval_now: bool = True,
        raw_byte_buffers: bool = False,
        w_byte_offset: int = 0,
        s_byte_offset: int = 0,
        b_byte_offset: int = 0,
        src_dtype: Optional[mx.Dtype] = None,
        explicit_head_dim: Optional[int] = None,
        explicit_rows: Optional[int] = None,
        explicit_table_bytes: Optional[int] = None,
    ) -> None:
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.eos_id = int(eos_id)
        self.ngram_size = int(ngram_size)
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = int(heads_per_ngram)
        self.total_heads = self.context_len * self.heads_per_ngram
        self.source_path = source_path
        self.load_kind = str(load_kind)
        self.raw_byte_buffers = bool(raw_byte_buffers)
        self.w_byte_offset = int(w_byte_offset)
        self.s_byte_offset = int(s_byte_offset)
        self.b_byte_offset = int(b_byte_offset)

        if self.bits not in _SUPPORTED_BITS:
            raise ValueError(
                f"Unsupported bits={self.bits}; expected one of {_SUPPORTED_BITS}"
            )

        m_in, sz_in, of_in, _param_dt = _normalize_param_arrays(mult, sizes, offs)
        self.mult = mx.contiguous(m_in)
        self.sizes = mx.contiguous(sz_in)
        self.offs = mx.contiguous(of_in)

        if self.raw_byte_buffers:
            # Preserve zero-copy mmap MTLBuffers untouched (never mx.contiguous).
            self.weight = weight
            self.scales = None if self.bits == 0 else scales
            self.biases = None if self.bits == 0 else biases
            if self.bits > 0 and (self.scales is None or self.biases is None):
                raise ValueError("scales and biases are required when bits > 0")
            if src_dtype not in _SUPPORTED_FLOAT_DTYPES:
                raise TypeError(f"raw_byte_buffers requires bf16/fp16 src_dtype, got {src_dtype}")
            if explicit_head_dim is None or explicit_rows is None:
                raise ValueError("raw_byte_buffers requires explicit_head_dim and explicit_rows")
            self.src_dtype = src_dtype
            self.head_dim = int(explicit_head_dim)
            self.rows = int(explicit_rows)
        else:
            self.weight = mx.contiguous(weight)
            if self.bits == 0:
                self.scales = None
                self.biases = None
                if self.weight.dtype not in _SUPPORTED_FLOAT_DTYPES:
                    raise TypeError(
                        f"Raw GPU PLE weight must be bf16/fp16, got {self.weight.dtype}"
                    )
                self.src_dtype = self.weight.dtype
                self.head_dim = int(self.weight.shape[1])
            else:
                if scales is None or biases is None:
                    raise ValueError("scales and biases are required when bits > 0")
                self.scales = mx.contiguous(scales)
                self.biases = mx.contiguous(biases)
                if self.scales.dtype not in _SUPPORTED_FLOAT_DTYPES:
                    raise TypeError(
                        f"scales must be bf16/fp16, got {self.scales.dtype}"
                    )
                if self.biases.dtype != self.scales.dtype:
                    raise TypeError(
                        f"biases dtype {self.biases.dtype} != scales dtype {self.scales.dtype}"
                    )
                self.src_dtype = self.scales.dtype
                self.head_dim = (int(self.weight.shape[1]) * 32) // self.bits
            self.rows = int(self.weight.shape[0])

        self.ple_embed_dim = self.total_heads * self.head_dim

        # Materialize every buffer up front so ReplaySite can pin stable Metal
        # pointers on the very first recording without triggering deferred loads.
        if eval_now:
            for _arr in self.pin_arrays():
                mx.eval(_arr)

        if explicit_table_bytes is not None:
            self.table_bytes = int(explicit_table_bytes)
        else:
            self.table_bytes = int(self.weight.nbytes) + (
                int(self.scales.nbytes) + int(self.biases.nbytes)
                if self.scales is not None and self.biases is not None
                else 0
            )

    def with_embedding(self, embedding: Any, *, eval_now: bool = True) -> "GpuResidentPLETable":
        """Create a view sharing this table's GPU ``weight``/``scales``/``biases`` buffers
        with another PLE layer's hash parameters (zero multi-GiB GPU buffer duplication).
        """
        mult, sizes, offs, eos_id, ngram_size, heads_per_ngram = (
            _extract_embedding_params(embedding)
        )
        m_in, sz_in, of_in, _param_dt = _normalize_param_arrays(mult, sizes, offs)
        view = object.__new__(type(self))
        view.bits = self.bits
        view.group_size = self.group_size
        view.eos_id = int(eos_id)
        view.ngram_size = int(ngram_size)
        view.context_len = view.ngram_size - 1
        view.heads_per_ngram = int(heads_per_ngram)
        view.total_heads = view.context_len * view.heads_per_ngram
        view.source_path = self.source_path
        view.load_kind = "shared_gpu_table"
        view.mult = mx.contiguous(m_in)
        view.sizes = mx.contiguous(sz_in)
        view.offs = mx.contiguous(of_in)
        view.raw_byte_buffers = self.raw_byte_buffers
        view.w_byte_offset = self.w_byte_offset
        view.s_byte_offset = self.s_byte_offset
        view.b_byte_offset = self.b_byte_offset
        view.weight = self.weight
        view.scales = self.scales
        view.biases = self.biases
        view.src_dtype = self.src_dtype
        view.head_dim = self.head_dim
        view.rows = self.rows
        view.ple_embed_dim = view.total_heads * view.head_dim
        view.table_bytes = self.table_bytes
        if eval_now:
            mx.eval(view.mult, view.sizes, view.offs)
        return view

    @classmethod
    def from_safetensors(
        cls,
        path: Union[str, Path, Sequence[Union[str, Path]]],
        embedding: Any,
        *,
        eval_now: bool = True,
    ) -> "GpuResidentPLETable":
        """Load a GPU-resident PLE table directly from safetensors file(s)."""

        if isinstance(path, (str, Path)):
            paths = [Path(path)]
        else:
            paths = [Path(p) for p in path]

        mmap_meta: dict[str, Any] = {}
        mmap_loaded = (
            _try_mmap_safetensors_table_arrays(paths[0])
            if len(paths) == 1
            else None
        )
        if mmap_loaded is not None:
            w, s, b, bits, gs, mmap_meta = mmap_loaded
            load_kind = "mmap_zero_copy"
        else:
            load_kind = "mx_load_safetensors" if len(paths) == 1 else "mx_load_sharded"
            w, s, b, bits, gs = _load_safetensors_table_arrays(paths)
        mult, sizes, offs, eos_id, ngram_size, heads_per_ngram = (
            _extract_embedding_params(embedding)
        )
        return cls(
            weight=w,
            scales=s,
            biases=b,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos_id=eos_id,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            bits=bits,
            group_size=gs,
            source_path=str(paths[0]),
            load_kind=load_kind,
            eval_now=eval_now,
            raw_byte_buffers=bool(mmap_meta.get("raw_byte_buffers", False)),
            w_byte_offset=int(mmap_meta.get("w_byte_offset", 0)),
            s_byte_offset=int(mmap_meta.get("s_byte_offset", 0)),
            b_byte_offset=int(mmap_meta.get("b_byte_offset", 0)),
            src_dtype=mmap_meta.get("src_dtype"),
            explicit_head_dim=mmap_meta.get("head_dim"),
            explicit_rows=mmap_meta.get("rows"),
            explicit_table_bytes=mmap_meta.get("table_bytes"),
        )

    @classmethod
    def from_sidecar(
        cls,
        sidecar: Any,
        embedding: Any,
        *,
        eval_now: bool = True,
    ) -> "GpuResidentPLETable":
        """Promote an attached ``_SidecarGather`` into a GPU-resident PLE table.

        Uses mmap-backed ``mx.load`` directly on the backing ``.safetensors``
        file(s) whenever available (single-file planar or multi-shard), and
        falls back cleanly to converting ``sidecar._maps`` for interleaved or
        in-memory test sidecars.
        """

        if sidecar is None:
            raise ValueError("sidecar must not be None")

        mult, sizes, offs, eos_id, ngram_size, heads_per_ngram = (
            _extract_embedding_params(embedding)
        )
        bits = int(sidecar.bits)
        group_size = int(sidecar.group_size)

        mmap_meta: dict[str, Any] = {}
        st_paths = _sidecar_safetensors_paths(sidecar)
        if st_paths is not None:
            mmap_loaded = (
                _try_mmap_safetensors_table_arrays(
                    st_paths[0], bits=bits, group_size=group_size
                )
                if len(st_paths) == 1
                else None
            )
            if mmap_loaded is not None:
                w, s, b, bits, group_size, mmap_meta = mmap_loaded
                load_kind = "mmap_zero_copy"
            else:
                w, s, b, bits, group_size = _load_safetensors_table_arrays(
                    st_paths, bits=bits, group_size=group_size
                )
                load_kind = (
                    "mx_load_safetensors" if len(st_paths) == 1 else "mx_load_sharded"
                )
            source_path = str(st_paths[0])
        else:
            w, s, b = _sidecar_numpy_to_mlx(sidecar)
            source_path = None
            load_kind = "numpy_memmap"

        return cls(
            weight=w,
            scales=s,
            biases=b,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos_id=eos_id,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            bits=bits,
            group_size=group_size,
            source_path=source_path,
            load_kind=load_kind,
            eval_now=eval_now,
            raw_byte_buffers=bool(mmap_meta.get("raw_byte_buffers", False)),
            w_byte_offset=int(mmap_meta.get("w_byte_offset", 0)),
            s_byte_offset=int(mmap_meta.get("s_byte_offset", 0)),
            b_byte_offset=int(mmap_meta.get("b_byte_offset", 0)),
            src_dtype=mmap_meta.get("src_dtype"),
            explicit_head_dim=mmap_meta.get("head_dim"),
            explicit_rows=mmap_meta.get("rows"),
            explicit_table_bytes=mmap_meta.get("table_bytes"),
        )

    def pin_arrays(self) -> tuple[mx.array, ...]:
        """Return every persistent GPU array for ``ReplaySite`` buffer pinning."""

        if self.bits == 0:
            return (self.weight, self.mult, self.sizes, self.offs)
        assert self.scales is not None and self.biases is not None
        return (
            self.weight,
            self.scales,
            self.biases,
            self.mult,
            self.sizes,
            self.offs,
        )

    def gather_window(
        self,
        token_window: mx.array,
        *,
        out_dtype: Optional[mx.Dtype] = None,
        flatten_heads: bool = False,
    ) -> mx.array:
        """Hash, gather, and dequantize directly from a GPU ``token_window``.

        Args:
            token_window: ``[B, S + ngram_size - 1]`` ``int32`` or ``int64``.
            out_dtype: Target float dtype (default: table's ``src_dtype``).
            flatten_heads: If ``False`` returns ``[B, S, total_heads, head_dim]``;
                if ``True`` returns ``[B, S, ple_embed_dim]``.
        """

        return gpu_ple_hash_gather_dequant(
            token_window,
            self.mult,
            self.sizes,
            self.offs,
            self.weight,
            self.scales,
            self.biases,
            eos_id=self.eos_id,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            bits=self.bits,
            group_size=self.group_size,
            src_dtype=self.src_dtype if self.raw_byte_buffers else None,
            out_dtype=out_dtype,
            flatten_heads=flatten_heads,
            raw_byte_buffers=self.raw_byte_buffers,
            w_byte_offset=self.w_byte_offset,
            s_byte_offset=self.s_byte_offset,
            b_byte_offset=self.b_byte_offset,
            explicit_head_dim=self.head_dim if self.raw_byte_buffers else None,
        )

    __call__ = gather_window

    def gather_with_history(
        self,
        input_ids: mx.array,
        prev_tokens: Optional[mx.array] = None,
        *,
        out_dtype: Optional[mx.Dtype] = None,
        flatten_heads: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Pure-GPU gather + trailing n-gram context update (0 host syncs).

        Suitable for direct execution inside ``mx.compile`` and ``ReplaySite``
        with ``prev_tokens = cache[state_idx]``.
        """

        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must be 2-D [B, S], got {tuple(input_ids.shape)}"
            )
        B = int(input_ids.shape[0])
        if prev_tokens is None:
            prev = mx.full((B, self.context_len), self.eos_id, dtype=mx.int64)
            ids = (
                input_ids
                if input_ids.dtype == mx.int64
                else input_ids.astype(mx.int64)
            )
        else:
            prev = prev_tokens
            ids = (
                input_ids
                if input_ids.dtype == prev.dtype
                else input_ids.astype(prev.dtype)
            )
        token_window = mx.concatenate([prev, ids], axis=1)
        new_hist = mx.contiguous(token_window[:, -self.context_len :])
        emb = self.gather_window(
            token_window, out_dtype=out_dtype, flatten_heads=flatten_heads
        )
        return emb, new_hist

    def forward_cache(
        self,
        input_ids: mx.array,
        cache: Optional[Any],
        state_idx: int,
        *,
        out_dtype: Optional[mx.Dtype] = None,
    ) -> mx.array:
        """Drop-in GPU-resident path for ``NGramEmbedding.__call__``."""

        prev = (
            cache[state_idx]
            if (cache is not None and cache[state_idx] is not None)
            else None
        )
        emb, new_hist = self.gather_with_history(
            input_ids,
            prev,
            out_dtype=out_dtype,
            flatten_heads=True,
        )
        if cache is not None:
            cache[state_idx] = new_hist
        return emb

    def receipt(self) -> dict[str, Any]:
        """Structured diagnostics receipt for startup logs and ``/health``."""

        return {
            "gpu_resident": True,
            "bits": self.bits,
            "group_size": self.group_size,
            "rows": self.rows,
            "head_dim": self.head_dim,
            "total_heads": self.total_heads,
            "ple_embed_dim": self.ple_embed_dim,
            "table_bytes": self.table_bytes,
            "src_dtype": _dtype_tag(self.src_dtype),
            "load_kind": self.load_kind,
            "source_path": self.source_path,
            "pinned_arrays": len(self.pin_arrays()),
        }


# ---------------------------------------------------------------------------
# Proportional wide-prefill headroom floor & SSD PLE overlap helpers
# ---------------------------------------------------------------------------


def wide_auto_prefill_min_headroom_bytes(
    usable_bytes: int,
    weights_bytes: int,
    *,
    min_floor_bytes: int = WIDE_AUTO_PREFILL_HEADROOM_MIN_BYTES,
    max_cap_bytes: int = WIDE_AUTO_PREFILL_HEADROOM_MAX_BYTES,
    fraction: float = WIDE_AUTO_PREFILL_HEADROOM_FRACTION,
) -> int:
    """Honest proportional headroom gate for auto 4,096-row wide prefill chunks.

    A flat 12 GiB gate starves large packs whose resident trunk already sits
    close to the Metal envelope (e.g. a 77.33 GiB trunk under a 90 GiB cap has
    only 12.67 GiB of total play, so any KV > 0.67 GiB silently demotes 4096 ->
    2048 chunks). Scaling to ``min(12 GiB, max(4 GiB, (usable - weights) * 0.35))``
    keeps a strict 4 GiB safety floor against OOM while preserving wide chunks
    where ample KV headroom exists.
    """
    play = max(0, int(usable_bytes) - max(0, int(weights_bytes)))
    scaled = int(play * float(fraction))
    floor_b = max(0, int(min_floor_bytes))
    cap_b = max(floor_b, int(max_cap_bytes))
    return min(cap_b, max(floor_b, scaled))


def ple_layer0_overlap_enabled(raw: Optional[str] = None) -> bool:
    """Return True unless ``MTPLX_QWEN4_PLE_LAYER0_OVERLAP`` disables Layer-0 overlap."""
    val = os.environ.get(PLE_LAYER0_OVERLAP_ENV, "1") if raw is None else raw
    return str(val).strip().lower() not in _FALSE_VALUES


def ple_remainder_first_enabled(raw: Optional[str] = None) -> bool:
    """Return True unless ``MTPLX_QWEN4_PLE_REMAINDER_FIRST`` disables remainder-first chunk 0."""
    val = os.environ.get(PLE_REMAINDER_FIRST_ENV, "1") if raw is None else raw
    return str(val).strip().lower() not in _FALSE_VALUES


def remainder_first_prefill_spans(
    total_tokens: int,
    chunk_size: int,
    *,
    start_offset: int = 0,
) -> list[tuple[int, int]]:
    """Partition ``[start_offset, total_tokens)`` with any remainder chunk FIRST.

    For example, ``total_tokens=5000, chunk_size=2048`` yields
    ``[(0, 904), (904, 2952), (2952, 5000)]`` (exact left-to-right causal
    order, Class A bit-identical token coverage). Launching the smaller
    remainder chunk first requires fewer initial random SSD PLE seeks and lets
    chunk 1's full-width async PLE ``pread`` overlap with chunk 0's GPU compute.
    Exact multiples and single-chunk prompts are unchanged.
    """
    start = max(0, int(start_offset))
    total = max(start, int(total_tokens))
    width = int(chunk_size)
    if width <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    remaining = total - start
    if remaining <= 0:
        return []
    if remaining <= width:
        return [(start, total)]
    rem = remaining % width
    spans: list[tuple[int, int]] = []
    pos = start
    if rem > 0:
        spans.append((pos, pos + rem))
        pos += rem
    while pos < total:
        nxt = min(total, pos + width)
        spans.append((pos, nxt))
        pos = nxt
    return spans


_PLE_OVERLAP_LOCK = threading.Lock()
_PLE_OVERLAP_POOL: Optional[ThreadPoolExecutor] = None


def _ple_overlap_executor() -> ThreadPoolExecutor:
    global _PLE_OVERLAP_POOL
    pool = _PLE_OVERLAP_POOL
    if pool is not None:
        return pool
    with _PLE_OVERLAP_LOCK:
        if _PLE_OVERLAP_POOL is None:
            _PLE_OVERLAP_POOL = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="mtplx-ple-l0",
            )
            atexit.register(_shutdown_ple_overlap_executor)
        return _PLE_OVERLAP_POOL


def _shutdown_ple_overlap_executor() -> None:
    global _PLE_OVERLAP_POOL
    with _PLE_OVERLAP_LOCK:
        pool = _PLE_OVERLAP_POOL
        _PLE_OVERLAP_POOL = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


@dataclass
class OverlappedPLEStageHandle:
    """In-flight CPU/SSD PLE row prefetch launched before Layer 0 executes."""

    ple_idx: int
    state_idx: int
    batch_size: int
    seq_len: int
    ids_np: np.ndarray
    prev_np: np.ndarray
    future: Optional[Future]
    started_s: float
    _native_ssd: Any = None
    _native_handle: Any = None
    _native_sidecar: Any = None
    _native_rows: Optional[np.ndarray] = None
    _native_new_hist: Optional[np.ndarray] = None
    _native_map_names: tuple[str, ...] = ()
    _result: Optional[tuple[np.ndarray, np.ndarray, Optional[dict[str, np.ndarray]]]] = None
    _done: bool = False

    def cancel(self) -> None:
        fut = self.future
        if fut is not None and not self._done:
            fut.cancel()
            self._done = True
        elif self._native_handle is not None and not self._done:
            self._native_handle = None
            self._native_ssd = None
            self._native_sidecar = None
            self._done = True


def _overlap_worker(
    rows_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    sidecar: Any,
    map_names: tuple[str, ...],
    ids_np: np.ndarray,
    prev_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Optional[dict[str, np.ndarray]]]:
    """Pure-NumPy + GIL-releasing SSD read helper (never touches MLX or hot LRU)."""
    rows, new_hist = rows_fn(ids_np, prev_np)
    flat = np.ascontiguousarray(rows.reshape(-1), dtype=np.int64)
    prepared_mats: Optional[dict[str, np.ndarray]] = None
    prepare_fn = getattr(sidecar, "prepare_rows_np", None)
    if callable(prepare_fn) and flat.size > 0:
        hot_cap = int(getattr(sidecar, "_hot_cap_rows", 0) or 0)
        hot_max = int(getattr(sidecar, "_HOT_PATH_MAX_ROWS", 0) or 0)
        if not hot_cap or flat.size > hot_max:
            out = prepare_fn(flat, map_names)
            if out is not None:
                _unique, prepared_mats = out
            return rows, new_hist, prepared_mats
    # Decode/verify small window: issue deduplicated non-blocking kernel
    # madvise(WILLNEED) without touching the owner-thread hot LRU dict.
    advise_fn = getattr(sidecar, "_advise_rows", None)
    if callable(advise_fn) and flat.size > 0:
        unique_rows = np.unique(flat).tolist()
        if unique_rows:
            advise_fn(unique_rows)
    return rows, new_hist, prepared_mats


def start_overlapped_ple_stage(
    ple_embedding: Any,
    ids_np: np.ndarray,
    prev_np: np.ndarray,
    *,
    ple_idx: int,
    state_idx: int,
    started_s: float,
    executor: Optional[ThreadPoolExecutor] = None,
) -> Optional[OverlappedPLEStageHandle]:
    """Begin async CPU hashing & SSD row read for Layer ``ple_idx`` behind Layer 0.

    Returns ``None`` when the embedding is GPU-resident or has no SSD sidecar.
    Pre-warms NumPy hash constants on the caller thread so the worker never
    touches MLX arrays or owner-thread caches.
    """
    if getattr(ple_embedding, "_gpu_ple_table", None) is not None:
        return None
    table = getattr(ple_embedding, "ngram_embedding", None)
    sidecar = getattr(table, "_sidecar", None) if table is not None else None
    if sidecar is None:
        return None
    # Materialize NumPy hash constants on the main thread before dispatch.
    consts_fn = getattr(ple_embedding, "_np_consts", None)
    if callable(consts_fn):
        consts_fn()
    names_fn = getattr(ple_embedding, "_sidecar_map_names", None)
    map_names = (
        tuple(names_fn(sidecar))
        if callable(names_fn)
        else (("weight",) if int(getattr(sidecar, "bits", 0) or 0) == 0 else ("weight", "scales", "biases"))
    )
    batch_size, seq_len = int(ids_np.shape[0]), int(ids_np.shape[1])
    native_ssd = getattr(sidecar, "_native_ssd", None)
    sidecar_bits = int(getattr(sidecar, "bits", 0) or 0)
    allowed_maps = ("weight",) if sidecar_bits == 0 else ("weight", "scales", "biases")
    if (
        native_ssd is not None
        and executor is None
        and not getattr(sidecar, "_use_segmented_gather", False)
        and all(name in allowed_maps for name in map_names)
        and callable(getattr(native_ssd, "stage_async", None))
        and callable(getattr(native_ssd, "join", None))
        and not getattr(native_ssd, "closed", False)
    ):
        if getattr(sidecar, "_verify_revision_on_gather", False):
            seg_table = getattr(sidecar, "_segmented_table", None)
            if seg_table is not None:
                seg_table.verify_revisions()
        rows, new_hist = ple_embedding._rows_np(ids_np, prev_np)
        flat = np.ascontiguousarray(rows.reshape(-1), dtype=np.int64)
        nh = native_ssd.stage_async(flat, False)
        return OverlappedPLEStageHandle(
            ple_idx=int(ple_idx),
            state_idx=int(state_idx),
            batch_size=batch_size,
            seq_len=seq_len,
            ids_np=ids_np,
            prev_np=prev_np,
            future=None,
            started_s=float(started_s),
            _native_ssd=native_ssd,
            _native_handle=nh,
            _native_sidecar=sidecar,
            _native_rows=rows,
            _native_new_hist=new_hist,
            _native_map_names=map_names,
        )
    pool = _ple_overlap_executor() if executor is None else executor
    fut = pool.submit(
        _overlap_worker,
        ple_embedding._rows_np,
        sidecar,
        map_names,
        ids_np,
        prev_np,
    )
    return OverlappedPLEStageHandle(
        ple_idx=int(ple_idx),
        state_idx=int(state_idx),
        batch_size=batch_size,
        seq_len=seq_len,
        ids_np=ids_np,
        prev_np=prev_np,
        future=fut,
        started_s=float(started_s),
    )


def join_overlapped_ple_stage(
    handle: OverlappedPLEStageHandle,
) -> tuple[np.ndarray, np.ndarray, Optional[dict[str, np.ndarray]]]:
    """Wait on ``handle`` right before Layer ``ple_idx`` executes (zero polling)."""
    if handle._done and handle._result is not None:
        return handle._result
    if handle._native_handle is not None and handle._native_ssd is not None:
        sidecar = handle._native_sidecar
        raw_out = handle._native_ssd.join(handle._native_handle)
        handle._native_handle = None
        handle._native_ssd = None
        handle._native_sidecar = None
        if sidecar is not None and hasattr(sidecar, "native_gathers"):
            try:
                sidecar.native_gathers += 1
            except Exception:
                pass
        sidecar_maps = getattr(sidecar, "_maps", None) if sidecar is not None else None
        if isinstance(raw_out, tuple) and len(raw_out) == 3:
            w_arr, s_arr, b_arr = raw_out
            full_map = {"weight": w_arr, "scales": s_arr, "biases": b_arr}
            prepared_mats: Optional[dict[str, np.ndarray]] = {}
            for k in handle._native_map_names:
                arr = full_map.get(k)
                if arr is None:
                    continue
                if sidecar_maps is not None and k in sidecar_maps:
                    mm = sidecar_maps[k][0]
                    if mm is not None and arr.dtype != mm.dtype:
                        arr = arr.view(mm.dtype)
                prepared_mats[k] = arr
        else:
            arr = raw_out
            if sidecar_maps is not None and "weight" in sidecar_maps:
                mm = sidecar_maps["weight"][0]
                if mm is not None and arr.dtype != mm.dtype:
                    arr = arr.view(mm.dtype)
            prepared_mats = {"weight": arr}
        assert handle._native_rows is not None and handle._native_new_hist is not None
        result = (handle._native_rows, handle._native_new_hist, prepared_mats)
        handle._result = result
        handle._done = True
        return result
    if handle.future is None:
        raise RuntimeError("OverlappedPLEStageHandle has no active future")
    result = handle.future.result()
    handle._result = result
    handle._done = True
    return result
