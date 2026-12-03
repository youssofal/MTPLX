# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Opt-In S-Mode: Prefill-Only Dynamic INT8 Activation Linear (W4A8 / W8A8).

Wires ``native/kernels/v3/mtplx_smode_w4a8_prefill.metal`` directly on Metal GPU:
  1. **Prefill-ONLY Hard Gate (P1-7 / H7):** Refuses ``DECODE``, ``VERIFY``, and
     ``DRAFT`` phases unconditionally. Low-M decode/verify is DRAM-bandwidth-bound
     and sensitive to activation quantization drift; W4A8/W8A8 runs exclusively
     during prompt prefill.
  2. **Request-Local Width Selection (Concurrency Invariance):** Eligibility is
     keyed strictly on ``request_prompt_len >= profile.prefill_w4a8_min_prompt_len``
     — NEVER on concurrent batch ``M``. Batching 16 single-token decode slots
     (``M = 16`` or ``256``) still has ``request_prompt_len == 1`` and is refused,
     so concurrency never alters numerics.
  3. **Exact XOR-Recentered ScaleBias Fix:** Compensates ``(b + z_w * s_w) * sum(a_q)``
     algebraically in FP32 (`z_w = 128` for W8, `z_w = 8` for W4), eliminating
     the uncompensated recentering drift (757 vs -11).
  4. **IEEE-754 NaN Preservation:** Dynamic INT8 activation quantization checks
     bit-level NaN and sets ``act_scales[m] = quiet_nan`` without clamping NaN to 127.
  5. **M5 Ultra Dual-Die Split-K Scaling:** Lock-free ``split_k`` reduction via
     ``mtplx_smode_w4a8_splitk_reduce`` with zero cross-die atomics.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
import struct
from typing import Any

import numpy as np

from mtplx.engine.contracts import ChipTier
from mtplx.smode.profile import (
    PrefillW4A8RefusedError,
    SModeProfile,
    extract_v3_metal_kernel,
    record_smode_allocation,
    record_smode_dispatch,
    record_smode_pipeline,
    record_smode_refused_decode_w4a8,
)

W4A8_BM: int = 32
W4A8_BN: int = 64
W4A8_BK: int = 32


class ExecutionPhase(str, Enum):
    """Serving phase passed to the prefill-only W4A8/W8A8 admission gate."""

    PREFILL = "prefill"
    DECODE = "decode"
    VERIFY = "verify"
    DRAFT = "draft"


def should_use_prefill_w4a8(
    profile: SModeProfile,
    *,
    phase: ExecutionPhase | str,
    request_prompt_len: int,
    concurrent_batch_m: int | None = None,
) -> tuple[bool, str]:
    """Decide prefill-only W4A8 eligibility strictly from request-local prompt length.

    ``concurrent_batch_m`` is intentionally ignored for precision selection so
    concurrent batching can NEVER alter per-request numerics.
    """
    _ = concurrent_batch_m  # Explicitly ignored by contract (H7).

    if profile.is_lossless or not profile.prefill_w4a8_enabled:
        return False, "smode_w4a8_disabled"

    resolved_phase = (
        phase
        if isinstance(phase, ExecutionPhase)
        else ExecutionPhase(str(phase).strip().lower())
    )
    if resolved_phase != ExecutionPhase.PREFILL:
        record_smode_refused_decode_w4a8()
        return False, f"refused_non_prefill_phase:{resolved_phase.value}"

    req_len = int(request_prompt_len)
    if req_len < int(profile.prefill_w4a8_min_prompt_len):
        record_smode_refused_decode_w4a8()
        return (
            False,
            f"refused_short_request_prompt:{req_len}<{profile.prefill_w4a8_min_prompt_len}",
        )

    return True, "eligible"


def select_w4a8_split_k(
    m: int,
    n: int,
    k: int,
    group_size: int,
    *,
    chip_tier: ChipTier = ChipTier.M5_NAX,
    is_dual_die: bool = False,
) -> int:
    """Select lock-free split-K count to keep Max/Ultra dual-die GPUs saturated."""
    m_tiles = (max(1, int(m)) + W4A8_BM - 1) // W4A8_BM
    n_tiles = (max(1, int(n)) + W4A8_BN - 1) // W4A8_BN
    base_tgs = m_tiles * n_tiles
    num_groups = max(1, int(k) // max(1, int(group_size)))

    target_tgs = 160 if is_dual_die else (80 if chip_tier == ChipTier.M5_NAX else 40)
    if base_tgs >= target_tgs or num_groups < 8:
        return 1
    desired = (target_tgs + base_tgs - 1) // base_tgs
    max_by_k = max(1, num_groups // 4)
    return max(1, min(desired, max_by_k, 8))


def pack_affine_weights_u32(
    q_unsigned: np.ndarray,
    w_bits: int,
    *,
    xor_recentered: bool = True,
) -> np.ndarray:
    """Pack unsigned affine integer codes ``[N, K]`` LSB-first into ``uint32``.

    When ``xor_recentered=True``, applies XOR with ``1 << (w_bits - 1)`` before
    packing (matching MLX / MTPLX XOR-recentered W4/W8 layout).
    """
    if w_bits not in (4, 8):
        raise ValueError(f"w_bits must be 4 or 8, got {w_bits}")
    q = np.asarray(q_unsigned, dtype=np.uint32)
    if q.ndim != 2:
        raise ValueError(f"q_unsigned must be 2D [N, K], got {q.shape}")
    n_dim, k_dim = q.shape
    if (k_dim * w_bits) % 32 != 0:
        raise ValueError(f"K * w_bits must be divisible by 32, got K={k_dim}, w_bits={w_bits}")

    mask = np.uint32((1 << w_bits) - 1)
    q_masked = q & mask
    if xor_recentered:
        q_masked = q_masked ^ np.uint32(1 << (w_bits - 1))

    if w_bits == 8:
        packed = (
            q_masked[:, 0::4]
            | (q_masked[:, 1::4] << np.uint32(8))
            | (q_masked[:, 2::4] << np.uint32(16))
            | (q_masked[:, 3::4] << np.uint32(24))
        )
        return np.ascontiguousarray(packed, dtype=np.uint32)

    # w_bits == 4: 8 nibbles per uint32 word
    packed = (
        q_masked[:, 0::8]
        | (q_masked[:, 1::8] << np.uint32(4))
        | (q_masked[:, 2::8] << np.uint32(8))
        | (q_masked[:, 3::8] << np.uint32(12))
        | (q_masked[:, 4::8] << np.uint32(16))
        | (q_masked[:, 5::8] << np.uint32(20))
        | (q_masked[:, 6::8] << np.uint32(24))
        | (q_masked[:, 7::8] << np.uint32(28))
    )
    return np.ascontiguousarray(packed, dtype=np.uint32)


@lru_cache(maxsize=4)
def _dummy_buffers():
    import mlx.core as mx

    return {
        "f32": mx.array(np.zeros(32, dtype=np.float32)),
        "u16": mx.array(np.zeros(32, dtype=np.uint16)),
    }


@lru_cache(maxsize=4)
def _quant_act_int8_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_w4a8_prefill.metal",
        "mtplx_smode_quant_act_int8",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_quant_act_int8_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeW4A8Desc desc = *reinterpret_cast<const device MtplxSmodeW4A8Desc*>(desc_u32);
    const uint tgid = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x_f32", "x_16", "desc_u32"],
        output_names=["act_q", "act_scales"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _w4a8_prefill_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_w4a8_prefill.metal",
        "mtplx_smode_w4a8_prefill",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_w4a8_prefill_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeW4A8Desc desc = *reinterpret_cast<const device MtplxSmodeW4A8Desc*>(desc_u32);
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["act_q", "act_scales", "w_packed", "w_scales", "w_biases", "desc_u32"],
        output_names=["out_f32", "out_16", "out_partials"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _w4a8_splitk_reduce_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_w4a8_prefill.metal",
        "mtplx_smode_w4a8_splitk_reduce",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_w4a8_splitk_reduce_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeW4A8Desc desc = *reinterpret_cast<const device MtplxSmodeW4A8Desc*>(desc_u32);
    const uint2 gid = thread_position_in_grid.xy;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["out_partials", "act_scales", "desc_u32"],
        output_names=["out_f32", "out_16"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


def _io_dtype_code(arr: Any) -> int:
    import mlx.core as mx

    if arr.dtype == mx.float16:
        return 0
    if arr.dtype == mx.bfloat16:
        return 1
    if arr.dtype == mx.float32:
        return 2
    raise TypeError(f"Unsupported activation dtype {arr.dtype}; expected fp16/bf16/fp32")


def _pack_w4a8_desc(
    m: int,
    n: int,
    k: int,
    w_bits: int,
    group_size: int,
    xor_recentered: bool,
    io_dtype: int,
    split_k: int,
) -> Any:
    import mlx.core as mx

    raw = struct.pack(
        "<16I",
        int(m),
        int(n),
        int(k),
        int(w_bits),
        int(group_size),
        1 if xor_recentered else 0,
        int(io_dtype),
        max(1, int(split_k)),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    return mx.array(np.frombuffer(raw, dtype=np.uint32).copy())


def _ensure_device_min_size(arr: Any, min_elems: int = 16) -> Any:
    """Pad tiny (<16-element) flat input arrays on the unused tail so MLX binds `device`."""
    import mlx.core as mx

    if int(arr.size) >= min_elems:
        return arr
    flat = arr.reshape((-1,))
    pad = mx.zeros((min_elems - int(flat.size),), dtype=arr.dtype)
    return mx.concatenate([flat, pad], axis=0)


def quantize_activations_int8_gpu(
    x: Any,
    profile: SModeProfile,
    *,
    phase: ExecutionPhase | str = ExecutionPhase.PREFILL,
    request_prompt_len: int | None = None,
    force_simd: bool = False,
) -> tuple[Any, Any]:
    """Run ``mtplx_smode_quant_act_int8`` on Metal GPU with IEEE-754 NaN preservation."""
    profile.require_enabled("prefill_w4a8.quant_act")
    if x.ndim != 2:
        raise ValueError(f"x must have shape [M, K], got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    req_len = m if request_prompt_len is None else int(request_prompt_len)
    ok, reason = should_use_prefill_w4a8(
        profile, phase=phase, request_prompt_len=req_len, concurrent_batch_m=m
    )
    if not ok:
        raise PrefillW4A8RefusedError(reason)

    import mlx.core as mx

    io_code = _io_dtype_code(x)
    dummies = _dummy_buffers()
    x_f32 = _ensure_device_min_size(x) if io_code == 2 else dummies["f32"]
    x_16 = _ensure_device_min_size(x.view(mx.uint16)) if io_code != 2 else dummies["u16"]
    desc = _pack_w4a8_desc(m, 1, k, 8, 32, False, io_code, 1)

    kernel = _quant_act_int8_kernel(force_simd=force_simd)
    act_q, act_scales = kernel(
        inputs=[x_f32, x_16, desc],
        grid=(m * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k), (m,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    record_smode_dispatch(1)
    record_smode_allocation("prefill_w4a8_act", m * k + m * 4)
    return act_q, act_scales


def prefill_w4a8_linear(
    x: Any,
    w_packed: Any,
    w_scales: Any,
    w_biases: Any,
    profile: SModeProfile,
    *,
    phase: ExecutionPhase | str,
    request_prompt_len: int,
    w_bits: int = 4,
    group_size: int = 64,
    xor_recentered: bool = True,
    split_k: int | None = None,
    allow_refusal_return_none: bool = False,
    force_simd: bool = False,
) -> Any | None:
    """Execute prefill-only W4A8/W8A8 linear projection on real Metal GPU.

    Enforces:
      - Fail-closed under ``ComputeMode.LOSSLESS`` (zero pipelines, zero allocs).
      - Hard refusal during ``DECODE`` / ``VERIFY`` / ``DRAFT`` phases.
      - Hard refusal when ``request_prompt_len < profile.prefill_w4a8_min_prompt_len``,
        even if the concurrent batch dimension ``M = x.shape[0]`` is large!
    """
    profile.require_enabled("prefill_w4a8.linear")
    if x.ndim != 2:
        raise ValueError(f"x must have shape [M, K], got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])

    ok, reason = should_use_prefill_w4a8(
        profile,
        phase=phase,
        request_prompt_len=request_prompt_len,
        concurrent_batch_m=m,
    )
    if not ok:
        if allow_refusal_return_none:
            return None
        raise PrefillW4A8RefusedError(reason)

    if w_bits not in (4, 8):
        raise ValueError(f"w_bits must be 4 or 8, got {w_bits}")
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")
    if k <= 0 or (k % group_size) != 0:
        raise ValueError(f"K={k} must be a positive multiple of group_size={group_size}")

    n = int(w_packed.shape[0])
    expected_packed_k = (k * w_bits) // 32
    if w_packed.ndim != 2 or int(w_packed.shape[1]) != expected_packed_k:
        raise ValueError(
            f"w_packed must have shape [{n}, {expected_packed_k}], got {tuple(w_packed.shape)}"
        )
    num_groups = k // group_size
    if tuple(int(d) for d in w_scales.shape) != (n, num_groups):
        raise ValueError(f"w_scales must have shape {(n, num_groups)}, got {tuple(w_scales.shape)}")
    if tuple(int(d) for d in w_biases.shape) != (n, num_groups):
        raise ValueError(f"w_biases must have shape {(n, num_groups)}, got {tuple(w_biases.shape)}")

    import mlx.core as mx

    io_code = _io_dtype_code(x)
    resolved_split_k = (
        max(1, int(split_k))
        if split_k is not None
        else select_w4a8_split_k(
            m,
            n,
            k,
            group_size,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
        )
    )

    # 1. Dynamic per-token INT8 activation quantization (NaN-safe).
    act_q, act_scales = quantize_activations_int8_gpu(
        x,
        profile,
        phase=phase,
        request_prompt_len=request_prompt_len,
        force_simd=force_simd,
    )

    # 2. W4A8/W8A8 matmul with exact (b + z_w * s_w) * sum(a_q) compensation.
    w_packed_dev = _ensure_device_min_size(w_packed)
    w_scales_f16 = w_scales.astype(mx.float16)
    w_biases_f16 = w_biases.astype(mx.float16)
    desc = _pack_w4a8_desc(
        m, n, k, w_bits, group_size, xor_recentered, io_code, resolved_split_k
    )

    mm_kernel = _w4a8_prefill_kernel(force_simd=force_simd)
    n_tiles = (n + W4A8_BN - 1) // W4A8_BN
    m_tiles = (m + W4A8_BM - 1) // W4A8_BM

    if resolved_split_k == 1:
        f32_shape = (m, n) if io_code == 2 else (32,)
        u16_shape = (m, n) if io_code != 2 else (32,)
        partials_shape = (32,)
    else:
        f32_shape = (32,)
        u16_shape = (32,)
        partials_shape = (resolved_split_k, m, n)
        record_smode_allocation("prefill_w4a8_partials", resolved_split_k * m * n * 4)

    out_f32, out_16, out_partials = mm_kernel(
        inputs=[act_q, act_scales, w_packed_dev, w_scales_f16, w_biases_f16, desc],
        grid=(n_tiles * 128, m_tiles, resolved_split_k),
        threadgroup=(128, 1, 1),
        output_shapes=[f32_shape, u16_shape, partials_shape],
        output_dtypes=[mx.float32, mx.uint16, mx.float32],
    )
    record_smode_dispatch(1)

    if resolved_split_k > 1:
        red_kernel = _w4a8_splitk_reduce_kernel(force_simd=force_simd)
        f32_shape_r = (m, n) if io_code == 2 else (32,)
        u16_shape_r = (m, n) if io_code != 2 else (32,)
        out_f32, out_16 = red_kernel(
            inputs=[out_partials, act_scales, desc],
            grid=(n, m, 1),
            threadgroup=(min(n, 16), min(m, 16), 1),
            output_shapes=[f32_shape_r, u16_shape_r],
            output_dtypes=[mx.float32, mx.uint16],
        )
        record_smode_dispatch(1)

    if io_code == 2:
        return out_f32
    if io_code == 1:
        return out_16.view(mx.bfloat16)
    return out_16.view(mx.float16)


def reset_prefill_w4a8_caches() -> None:
    """Clear compiled kernel caches (for clean test isolation)."""
    _quant_act_int8_kernel.cache_clear()
    _w4a8_prefill_kernel.cache_clear()
    _w4a8_splitk_reduce_kernel.cache_clear()
    _dummy_buffers.cache_clear()


__all__ = [
    "ExecutionPhase",
    "W4A8_BK",
    "W4A8_BM",
    "W4A8_BN",
    "pack_affine_weights_u32",
    "prefill_w4a8_linear",
    "quantize_activations_int8_gpu",
    "reset_prefill_w4a8_caches",
    "select_w4a8_split_k",
    "should_use_prefill_w4a8",
]
