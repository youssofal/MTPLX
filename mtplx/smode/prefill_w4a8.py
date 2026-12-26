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
from mtplx.metal_files import metal_beside
from mtplx.smode.profile import (
    PrefillW4A8RefusedError,
    SModeProfile,
    _effective_force_simd,
    extract_v3_metal_kernel,
    load_v3_common_header,
    record_smode_allocation,
    record_smode_dispatch,
    record_smode_pipeline,
    record_smode_refused_decode_w4a8,
)

_METAL = metal_beside(__file__)

W4A8_BM: int = 32
W4A8_BN: int = 64
W4A8_BK: int = 32

SMALL_BATCH_DENSE_MIN_M: int = 2
SMALL_BATCH_DENSE_MAX_M: int = 4
SMALL_BATCH_DENSE_MIN_GROUP_SIZE: int = 64
SMALL_BATCH_DENSE_DEEP_K: int = 8192
SMALL_BATCH_DENSE_ROWS_PER_SG: int = 4
SMALL_BATCH_DENSE_NUM_SGS: int = 8
SMALL_BATCH_DENSE_ROWS_PER_TG: int = SMALL_BATCH_DENSE_ROWS_PER_SG * SMALL_BATCH_DENSE_NUM_SGS  # 32

MOE_W4A8_BM: int = 32
MOE_W4A8_BN: int = 64
MOE_W4A8_BK: int = 64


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

    effective_simd = _effective_force_simd(force_simd)
    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_w4a8_prefill.metal",
        "mtplx_smode_quant_act_int8",
        force_simd=effective_simd,
    )
    tag = "simd" if effective_simd else "mpp"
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

    effective_simd = _effective_force_simd(force_simd)
    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_w4a8_prefill.metal",
        "mtplx_smode_w4a8_prefill",
        force_simd=effective_simd,
    )
    tag = "simd" if effective_simd else "mpp"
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

    effective_simd = _effective_force_simd(force_simd)
    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_w4a8_prefill.metal",
        "mtplx_smode_w4a8_splitk_reduce",
        force_simd=effective_simd,
    )
    tag = "simd" if effective_simd else "mpp"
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


# ===========================================================================
# Upgrade 2A: Small-Batch Dense M=2..4 W4A8 (27B Speculative Verify)
# Upgrade 2B: Routed MoE (gather_qmm) W4A8 NAX Prefill
# ===========================================================================


def should_use_small_batch_dense_w4a8(
    profile: SModeProfile,
    *,
    m: int,
    n: int,
    k: int,
    group_size: int = 64,
    phase: ExecutionPhase | str = ExecutionPhase.VERIFY,
    request_width: int | None = None,
) -> tuple[bool, str]:
    """Gate small-batch dense W4A8 routing (``M=2..4`` speculative verify).

    Strict invariants:
      - Fail-closed under ``ComputeMode.LOSSLESS`` or when disabled on profile.
      - Refuses ``DECODE`` and ``DRAFT`` phases unconditionally (records refusal).
      - Uses request-local width ``request_width`` (defaults to ``m``) so concurrent
        decode batching cannot leak into small-batch W4A8 (requires ``2 <= width <= 4``).
      - Admits only when ``group_size >= 64`` OR deep ``K >= 8192`` (the exact
        shapes where small-batch W4A8 beats FP16/BF16 affine matmul on Apple GPU).
    """
    if profile.is_lossless or not profile.small_batch_dense_w4a8_enabled:
        return False, "smode_small_batch_w4a8_disabled"

    resolved_phase = (
        phase
        if isinstance(phase, ExecutionPhase)
        else ExecutionPhase(str(phase).strip().lower())
    )
    if resolved_phase not in (ExecutionPhase.VERIFY, ExecutionPhase.PREFILL):
        record_smode_refused_decode_w4a8()
        return False, f"refused_small_batch_phase:{resolved_phase.value}"

    width = int(m if request_width is None else request_width)
    if width < SMALL_BATCH_DENSE_MIN_M or width > SMALL_BATCH_DENSE_MAX_M:
        record_smode_refused_decode_w4a8()
        return (
            False,
            f"refused_small_batch_width:{width}_outside_[{SMALL_BATCH_DENSE_MIN_M},{SMALL_BATCH_DENSE_MAX_M}]",
        )

    gs = int(group_size)
    k_dim = int(k)
    n_dim = int(n)
    if gs not in (32, 64, 128):
        return False, f"refused_unsupported_group_size:{gs}"
    if n_dim <= 0 or k_dim <= 0 or (k_dim % gs) != 0:
        return False, f"refused_invalid_shape:N={n_dim},K={k_dim},gs={gs}"
    if gs < SMALL_BATCH_DENSE_MIN_GROUP_SIZE and k_dim < SMALL_BATCH_DENSE_DEEP_K:
        return (
            False,
            f"refused_small_batch_shape_gate:gs={gs}<{SMALL_BATCH_DENSE_MIN_GROUP_SIZE}_and_K={k_dim}<{SMALL_BATCH_DENSE_DEEP_K}",
        )
    return True, "eligible"


def select_small_batch_w4a8_split_k(
    m: int,
    n: int,
    k: int,
    group_size: int,
    *,
    chip_tier: ChipTier = ChipTier.M5_NAX,
    is_dual_die: bool = False,
) -> int:
    """Select split-K for small-batch dense W4A8, suppressing split-K once tiles fill GPU cores."""
    _ = m
    out_tiles = (max(1, int(n)) + SMALL_BATCH_DENSE_ROWS_PER_TG - 1) // SMALL_BATCH_DENSE_ROWS_PER_TG
    num_groups = max(1, int(k) // max(1, int(group_size)))
    core_target = 80 if is_dual_die else (40 if chip_tier == ChipTier.M5_NAX else 20)
    if out_tiles >= core_target or num_groups < 8:
        return 1
    desired = (core_target + out_tiles - 1) // out_tiles
    max_by_k = max(1, num_groups // 4)
    return max(1, min(desired, max_by_k, 8))


def should_use_moe_w4a8(
    profile: SModeProfile,
    *,
    phase: ExecutionPhase | str,
    request_prompt_len: int,
    num_experts: int = 1,
    top_k: int = 1,
    group_size: int = 64,
    concurrent_batch_m: int | None = None,
) -> tuple[bool, str]:
    """Gate routed MoE (``gather_qmm``) W4A8 prefill strictly from request-local prompt length."""
    _ = concurrent_batch_m  # Explicitly ignored for concurrency invariance.
    if profile.is_lossless or not profile.moe_w4a8_enabled:
        return False, "smode_moe_w4a8_disabled"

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
    if int(num_experts) <= 0 or int(top_k) <= 0:
        return False, f"refused_invalid_moe_routing:E={num_experts},top_k={top_k}"
    if int(group_size) not in (32, 64, 128):
        return False, f"refused_unsupported_group_size:{group_size}"
    return True, "eligible"


_W4A8_FAST_HEADER_EXTRA = _METAL["_W4A8_FAST_HEADER_EXTRA"]


# Vectorized NaN-safe dynamic per-row INT8 quantizer (4-element coalesced loads).
_QUANT_ACT_INT8_FAST_SOURCE = _METAL["_QUANT_ACT_INT8_FAST_SOURCE"]


# Fused vectorized NaN-safe INT8 activation quantizer + per-32-block int32 sums
# (eliminates TG barrier #2 inside the routed MoE W4A8 inner K loop).
_QUANT_ACT_INT8_WITH_SUM32_SOURCE = _METAL["_QUANT_ACT_INT8_WITH_SUM32_SOURCE"]


# Single-Launch Small-Batch Dense M=2..4 Fused Kernel (Split-Half uint2, M-Vectorized):
#   - 2 simdgroups x 4 output rows/SG = 8 rows/TG (64 threads/TG -> 640 TGs on N=5120,
#     2176 TGs on N=17408 -> saturates 40-core Max and 80-core Ultra with split_k=1!).
#   - Transposes the M=2..4 batch rows into MHalf=vec<half, kM> vectors xv[8] (only 16
#     32-bit regs for M=4!), eliminating ALL horizontal dot reductions and issuing a single
#     MHalf FMA per weight nibble across all M rows simultaneously!
#   - Zero-shift 2-op byte unpack (w & 0x0F0F0F0Fu for even nibbles, w & 0xF0F0F0F0u for
#     odd nibbles paired with 1/16-prescaled odd activations via kOddScale), reusing xv[8]
#     across Half 0 (ww.x) and Half 1 (ww.y) for ZERO register spills and half the scale/bias
#     DRAM traffic.
#   - Compile-time IO_DTYPE and SPLIT_K_ONE eliminate all inner-loop branches and extra
#     pointer registers while preserving automatic IEEE-754 NaN propagation.
_SMALL_BATCH_DENSE_FUSED_SOURCE = _METAL["_SMALL_BATCH_DENSE_FUSED_SOURCE"]


# Small-Batch Dense M=2..4 W4A8/W8A8 GEMM (for prequantized INT8 activations):
#   - 8 simdgroups x 4 output rows/SG = 32 rows/TG (saturates 40-80 GPU cores
#     with split_k=1 on 27B projections!).
#   - Zero inner simd_shuffle_xor, zero act_gsum buffer, coalesced uint2 W4 /
#     uint4 W8 + uint4 A8 loads, register-reused activations across 4 rows!
_SMALL_BATCH_DENSE_W4A8_SOURCE = _METAL["_SMALL_BATCH_DENSE_W4A8_SOURCE"]


# Zero-atomic GPU binary-search lower_bound CSR offset builder for routed MoE.
_MOE_CSR_OFFSETS_SOURCE = r"""
  const uint32_t P = meta[0];
  const uint32_t E = meta[1];
  const uint32_t e = thread_position_in_grid.x;
  if (e > E) { return; }
  if (e == E) { expert_offsets[E] = P; return; }
  uint32_t lo = 0u, hi = P;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (sorted_experts[mid] < e) { lo = mid + 1u; }
    else { hi = mid; }
  }
  expert_offsets[e] = lo;
"""


_MOE_W4A8_HEADER_EXTRA = _METAL["_MOE_W4A8_HEADER_EXTRA"]


# Routed MoE W4A8/W8A8 Prefill Kernel (BM=32, BN=64, BK=64, 4 SGs = 128 threads):
#   - Zero TG barrier #2 (consumes precomputed act_sum32 directly!).
#   - Fast 2-op W4 nibble unpack (`int8_t(nib) - int8_t(8)`) & 1-store W8 unpack.
#   - Native Metal 4.0 M5 NAX `mpp::tensor_ops::matmul2d(16, 32, 32)` int8xint8 -> int32
#     with bit-exact packed int8x4 SIMD fallback when force_simd=True.
_MOE_W4A8_PREFILL_SOURCE = _METAL["_MOE_W4A8_PREFILL_SOURCE"]


@lru_cache(maxsize=64)
def _pack_u32_meta(values: tuple[int, ...]) -> Any:
    import mlx.core as mx

    padded = list(values) + [0] * max(0, 16 - len(values))
    return mx.array(np.asarray(padded, dtype=np.uint32))


@lru_cache(maxsize=4)
def _quant_act_int8_fast_kernel():
    import mlx.core as mx

    name = "mtplx_smode_quant_act_int8_fast"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x_f32", "x_16", "meta"],
        output_names=["act_q", "act_scales"],
        header=hdr,
        source=_QUANT_ACT_INT8_FAST_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _quant_act_int8_with_sum32_kernel():
    import mlx.core as mx

    name = "mtplx_smode_quant_act_int8_sum32"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x_f32", "x_16", "meta"],
        output_names=["act_q", "act_scales", "act_sum32"],
        header=hdr,
        source=_QUANT_ACT_INT8_WITH_SUM32_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=64)
def _small_batch_dense_fused_kernel(
    m_fixed: int,
    group_size: int,
    w_bits: int,
    xor_rec: int,
    io_dtype: int,
    split_k_one: int,
):
    import mlx.core as mx

    name = (
        f"mtplx_smode_sb_dense_fused_w{w_bits}_m{m_fixed}_g{group_size}"
        f"_x{xor_rec}_io{io_dtype}_sk{split_k_one}"
    )
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False) + "\n" + _W4A8_FAST_HEADER_EXTRA
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x_f32", "x_16", "w_packed", "w_scales", "w_biases", "meta"],
        output_names=["out_f32", "out_16", "out_partials"],
        header=hdr,
        source=_SMALL_BATCH_DENSE_FUSED_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=32)
def _small_batch_dense_w4a8_kernel(
    m_fixed: int,
    group_size: int,
    w_bits: int,
    xor_rec: int,
):
    import mlx.core as mx

    name = f"mtplx_smode_sb_dense_w{w_bits}a8_m{m_fixed}_g{group_size}_x{xor_rec}"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False) + "\n" + _W4A8_FAST_HEADER_EXTRA
    return mx.fast.metal_kernel(
        name=name,
        input_names=["act_q", "act_scales", "w_packed", "w_scales", "w_biases", "meta"],
        output_names=["out_f32", "out_16", "out_partials"],
        header=hdr,
        source=_SMALL_BATCH_DENSE_W4A8_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _moe_csr_offsets_kernel():
    import mlx.core as mx

    name = "mtplx_smode_moe_csr_offsets"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["sorted_experts", "meta"],
        output_names=["expert_offsets"],
        header=hdr,
        source=_MOE_CSR_OFFSETS_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=32)
def _moe_w4a8_prefill_kernel(
    group_size: int,
    w_bits: int,
    xor_rec: int,
    force_simd: bool = False,
):
    import mlx.core as mx

    effective_simd = _effective_force_simd(force_simd)
    tag = "simd" if effective_simd else "nax"
    name = f"mtplx_smode_moe_w{w_bits}a8_g{group_size}_x{xor_rec}_{tag}"
    record_smode_pipeline(name)
    hdr = (
        load_v3_common_header(force_simd=effective_simd)
        + "\n"
        + _W4A8_FAST_HEADER_EXTRA
        + "\n"
        + _MOE_W4A8_HEADER_EXTRA
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "act_q",
            "act_scales",
            "act_sum32",
            "w_packed",
            "w_scales",
            "w_biases",
            "sorted_picks",
            "expert_offsets",
            "meta",
        ],
        output_names=["out_f32", "out_16"],
        header=hdr,
        source=_MOE_W4A8_PREFILL_SOURCE,
        ensure_row_contiguous=True,
    )


def quantize_activations_int8_with_sums_gpu(
    x: Any,
    profile: SModeProfile,
) -> tuple[Any, Any, Any]:
    """Quantize ``x [M, K]`` to symmetric INT8 + per-row FP32 scale + per-32-block int32 sums."""
    profile.require_enabled("prefill_w4a8.quant_act_with_sums")
    if x.ndim != 2:
        raise ValueError(f"x must have shape [M, K], got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"K={k} must be a positive multiple of 32")

    import mlx.core as mx

    io_code = _io_dtype_code(x)
    dummies = _dummy_buffers()
    x_f32 = _ensure_device_min_size(x) if io_code == 2 else dummies["f32"]
    x_16 = _ensure_device_min_size(x.view(mx.uint16)) if io_code != 2 else dummies["u16"]
    meta = _pack_u32_meta((m, k, io_code))

    kernel = _quant_act_int8_with_sum32_kernel()
    act_q, act_scales, act_sum32 = kernel(
        inputs=[x_f32, x_16, meta],
        grid=(m * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k), (m,), (m, k // 32)],
        output_dtypes=[mx.int8, mx.float32, mx.int32],
    )
    record_smode_dispatch(1)
    record_smode_allocation("prefill_w4a8_act_sum32", m * (k + 4 + (k // 32) * 4))
    return act_q, act_scales, act_sum32


def smode_small_batch_dense_w4a8_linear(
    x: Any,
    w_packed: Any,
    w_scales: Any,
    w_biases: Any,
    profile: SModeProfile,
    *,
    phase: ExecutionPhase | str = ExecutionPhase.VERIFY,
    request_width: int | None = None,
    w_bits: int = 4,
    group_size: int = 64,
    xor_recentered: bool = False,
    split_k: int | None = None,
    prequantized_act: tuple[Any, Any] | None = None,
    use_int8_act: bool = False,
    allow_refusal_return_none: bool = False,
) -> Any | None:
    """Execute S-Mode small-batch (``M=2..4``) dense W4A8/W8A8 GEMM for speculative verify.

    Suppresses split-K automatically once output tiles saturate GPU cores, uses a
    single-launch 128-bit ``uint4`` 32-nibble fused path by default (or explicit
    dynamic INT8 activation path via ``use_int8_act=True`` / ``prequantized_act``),
    and fails closed with zero pipelines / zero bytes under ``LOSSLESS``.
    """
    profile.require_enabled("prefill_w4a8.small_batch_dense")
    if x.ndim != 2:
        raise ValueError(f"x must have shape [M, K], got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(w_packed.shape[0])

    ok, reason = should_use_small_batch_dense_w4a8(
        profile,
        m=m,
        n=n,
        k=k,
        group_size=group_size,
        phase=phase,
        request_width=request_width,
    )
    if not ok:
        if allow_refusal_return_none:
            return None
        raise PrefillW4A8RefusedError(reason)

    if w_bits not in (4, 8):
        raise ValueError(f"w_bits must be 4 or 8, got {w_bits}")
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
        else select_small_batch_w4a8_split_k(
            m,
            n,
            k,
            group_size,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
        )
    )

    dummies = _dummy_buffers()
    w_scales_f16 = w_scales if w_scales.dtype == mx.float16 else w_scales.astype(mx.float16)
    w_biases_f16 = w_biases if w_biases.dtype == mx.float16 else w_biases.astype(mx.float16)
    xor_int = 1 if xor_recentered else 0
    m_meta = _pack_u32_meta((m, n, k, io_code, resolved_split_k))

    if resolved_split_k == 1:
        f32_shape = (m, n) if io_code == 2 else (32,)
        u16_shape = (m, n) if io_code != 2 else (32,)
        partials_shape = (32,)
    else:
        f32_shape = (32,)
        u16_shape = (32,)
        partials_shape = (resolved_split_k, m, n)
        record_smode_allocation("smode_sb_dense_partials", resolved_split_k * m * n * 4)

    if prequantized_act is None and not use_int8_act:
        # Default single-launch split-half uint2 M-vectorized fused path (zero quant launch,
        # zero act_q DRAM, zero horizontal reductions, zero register spills on M=2..4).
        x_f32 = _ensure_device_min_size(x) if io_code == 2 else dummies["f32"]
        x_16 = _ensure_device_min_size(x.view(mx.uint16)) if io_code != 2 else dummies["u16"]
        sk_one = 1 if resolved_split_k == 1 else 0
        mm_kern = _small_batch_dense_fused_kernel(
            m, group_size, w_bits, xor_int, io_code, sk_one
        )
        tgs_x = (n + 7) // 8  # 2 SGs x 4 rows/SG = 8 rows/TG
        out_f32, out_16, out_partials = mm_kern(
            inputs=[
                x_f32,
                x_16,
                _ensure_device_min_size(w_packed),
                _ensure_device_min_size(w_scales_f16),
                _ensure_device_min_size(w_biases_f16),
                m_meta,
            ],
            template=[
                ("M_FIXED", m),
                ("GROUP_SIZE", group_size),
                ("W_BITS", w_bits),
                ("XOR_REC", xor_int),
                ("IO_DTYPE", io_code),
                ("SPLIT_K_ONE", sk_one),
            ],
            grid=(tgs_x * 64, 1, resolved_split_k),
            threadgroup=(64, 1, 1),
            output_shapes=[f32_shape, u16_shape, partials_shape],
            output_dtypes=[mx.float32, mx.uint16, mx.float32],
        )
        record_smode_dispatch(1)
        act_scales = mx.ones((m,), dtype=mx.float32) if resolved_split_k > 1 else None
    else:
        if prequantized_act is not None:
            act_q, act_scales = prequantized_act
        else:
            x_f32 = _ensure_device_min_size(x) if io_code == 2 else dummies["f32"]
            x_16 = _ensure_device_min_size(x.view(mx.uint16)) if io_code != 2 else dummies["u16"]
            q_meta = _pack_u32_meta((m, k, io_code))
            q_kern = _quant_act_int8_fast_kernel()
            act_q, act_scales = q_kern(
                inputs=[x_f32, x_16, q_meta],
                grid=(m * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, k), (m,)],
                output_dtypes=[mx.int8, mx.float32],
            )
            record_smode_dispatch(1)
            record_smode_allocation("smode_sb_dense_act", m * k + m * 4)

        mm_kern = _small_batch_dense_w4a8_kernel(m, group_size, w_bits, xor_int)
        tgs_x = (n + SMALL_BATCH_DENSE_ROWS_PER_TG - 1) // SMALL_BATCH_DENSE_ROWS_PER_TG
        out_f32, out_16, out_partials = mm_kern(
            inputs=[
                act_q,
                act_scales,
                _ensure_device_min_size(w_packed),
                _ensure_device_min_size(w_scales_f16),
                _ensure_device_min_size(w_biases_f16),
                m_meta,
            ],
            template=[
                ("M_FIXED", m),
                ("GROUP_SIZE", group_size),
                ("W_BITS", w_bits),
                ("XOR_REC", xor_int),
            ],
            grid=(tgs_x * 256, 1, resolved_split_k),
            threadgroup=(256, 1, 1),
            output_shapes=[f32_shape, u16_shape, partials_shape],
            output_dtypes=[mx.float32, mx.uint16, mx.float32],
        )
        record_smode_dispatch(1)

    if resolved_split_k > 1:
        red_desc = _pack_w4a8_desc(
            m, n, k, w_bits, group_size, xor_recentered, io_code, resolved_split_k
        )
        red_kern = _w4a8_splitk_reduce_kernel(force_simd=False)
        out_f32, out_16 = red_kern(
            inputs=[out_partials, act_scales, red_desc],
            grid=(n, m, 1),
            threadgroup=(min(n, 16), min(m, 16), 1),
            output_shapes=[
                (m, n) if io_code == 2 else (32,),
                (m, n) if io_code != 2 else (32,),
            ],
            output_dtypes=[mx.float32, mx.uint16],
        )
        record_smode_dispatch(1)

    if io_code == 2:
        return out_f32
    if io_code == 1:
        return out_16.view(mx.bfloat16)
    return out_16.view(mx.float16)


def build_moe_csr_offsets_gpu(
    expert_indices: Any,
    num_experts: int,
    profile: SModeProfile,
) -> tuple[Any, Any]:
    """Build zero-atomic GPU CSR ``(sorted_picks_u32 [P], expert_offsets_u32 [E+1])``."""
    profile.require_enabled("prefill_w4a8.moe_csr_offsets")
    import mlx.core as mx

    e_cnt = int(num_experts)
    if e_cnt <= 0:
        raise ValueError(f"num_experts must be positive, got {e_cnt}")
    flat_e = expert_indices.reshape((-1,))
    p_len = int(flat_e.shape[0])
    if p_len == 0:
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((e_cnt + 1,), dtype=mx.uint32)

    flat_u32 = flat_e if flat_e.dtype == mx.uint32 else flat_e.astype(mx.uint32)
    order = mx.argsort(flat_u32)
    e_sorted = flat_u32[order]
    meta_o = _pack_u32_meta((p_len, e_cnt))
    off_kern = _moe_csr_offsets_kernel()
    tgs = (e_cnt + 1 + 255) // 256
    expert_offsets = off_kern(
        inputs=[_ensure_device_min_size(e_sorted), meta_o],
        grid=(tgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(e_cnt + 1,)],
        output_dtypes=[mx.uint32],
    )[0]
    record_smode_dispatch(1)
    record_smode_allocation("prefill_w4a8_moe_csr", (p_len + e_cnt + 1) * 4)
    return order.astype(mx.uint32), expert_offsets


def prefill_w4a8_gather_qmm(
    x: Any,
    w_packed: Any,
    w_scales: Any,
    w_biases: Any,
    expert_indices: Any,
    profile: SModeProfile,
    *,
    phase: ExecutionPhase | str = ExecutionPhase.PREFILL,
    request_prompt_len: int | None = None,
    w_bits: int = 4,
    group_size: int = 64,
    xor_recentered: bool = False,
    router_weights: Any | None = None,
    precomputed_csr: tuple[Any, Any] | None = None,
    max_rows_per_expert: int | None = None,
    allow_refusal_return_none: bool = False,
    force_simd: bool = False,
) -> Any | None:
    """Execute opt-in S-Mode Routed MoE (``gather_qmm``) W4A8/W8A8 prefill on Metal GPU.

    Accepts ``x`` of shape ``[M, K]`` (gate/up projection) or ``[M, top_k, K]``
    (down projection), expert weights ``[E, N, K_packed]`` + ``[E, N, K // group_size]``
    scales/biases, and routing ``expert_indices [M, top_k]``.

    Returns ``[M, top_k, N]`` (or weighted-reduced ``[M, N]`` when ``router_weights``
    of shape ``[M, top_k]`` is provided). Fails closed with zero pipelines & zero bytes
    under ``ComputeMode.LOSSLESS`` and refuses non-prefill or short prompts.
    """
    profile.require_enabled("prefill_w4a8.gather_qmm")
    if expert_indices.ndim != 2:
        raise ValueError(
            f"expert_indices must have shape [M, top_k], got {tuple(expert_indices.shape)}"
        )
    m_tokens, top_k = int(expert_indices.shape[0]), int(expert_indices.shape[1])
    if w_packed.ndim != 3:
        raise ValueError(
            f"w_packed must have shape [E, N, K_packed], got {tuple(w_packed.shape)}"
        )
    num_experts, n_dim = int(w_packed.shape[0]), int(w_packed.shape[1])

    req_len = m_tokens if request_prompt_len is None else int(request_prompt_len)
    ok, reason = should_use_moe_w4a8(
        profile,
        phase=phase,
        request_prompt_len=req_len,
        num_experts=num_experts,
        top_k=top_k,
        group_size=group_size,
        concurrent_batch_m=m_tokens,
    )
    if not ok:
        if allow_refusal_return_none:
            return None
        raise PrefillW4A8RefusedError(reason)

    if w_bits not in (4, 8):
        raise ValueError(f"w_bits must be 4 or 8, got {w_bits}")
    if x.ndim == 2:
        if int(x.shape[0]) != m_tokens:
            raise ValueError(f"x rows {x.shape[0]} != expert_indices rows {m_tokens}")
        k_dim = int(x.shape[1])
        x_2d = x
        act_is_per_pick = 0
    elif x.ndim == 3:
        if int(x.shape[0]) != m_tokens or int(x.shape[1]) != top_k:
            raise ValueError(
                f"3D x shape {tuple(x.shape)} incompatible with [M={m_tokens}, top_k={top_k}, K]"
            )
        k_dim = int(x.shape[2])
        x_2d = x.reshape((m_tokens * top_k, k_dim))
        act_is_per_pick = 1
    else:
        raise ValueError(f"x must be [M, K] or [M, top_k, K], got {tuple(x.shape)}")

    min_k_align = max(MOE_W4A8_BK, int(group_size))
    if k_dim <= 0 or (k_dim % min_k_align) != 0:
        raise ValueError(f"K={k_dim} must be a positive multiple of {min_k_align}")
    expected_packed_k = (k_dim * w_bits) // 32
    if int(w_packed.shape[2]) != expected_packed_k:
        raise ValueError(
            f"w_packed must have shape [{num_experts}, {n_dim}, {expected_packed_k}], "
            f"got {tuple(w_packed.shape)}"
        )
    num_groups = k_dim // group_size
    if tuple(int(d) for d in w_scales.shape) != (num_experts, n_dim, num_groups):
        raise ValueError(
            f"w_scales must have shape {(num_experts, n_dim, num_groups)}, got {tuple(w_scales.shape)}"
        )
    if tuple(int(d) for d in w_biases.shape) != (num_experts, n_dim, num_groups):
        raise ValueError(
            f"w_biases must have shape {(num_experts, n_dim, num_groups)}, got {tuple(w_biases.shape)}"
        )

    import mlx.core as mx

    io_code = _io_dtype_code(x_2d)
    act_q, act_scales, act_sum32 = quantize_activations_int8_with_sums_gpu(x_2d, profile)

    if precomputed_csr is not None:
        sorted_picks, expert_offsets = precomputed_csr
    else:
        sorted_picks, expert_offsets = build_moe_csr_offsets_gpu(
            expert_indices, num_experts, profile
        )

    p_total = m_tokens * top_k
    if max_rows_per_expert is not None:
        max_cnt = max(1, int(max_rows_per_expert))
    else:
        counts = expert_offsets[1:] - expert_offsets[:-1]
        max_cnt = max(1, int(mx.max(counts).item()))

    max_m_tiles = (max_cnt + MOE_W4A8_BM - 1) // MOE_W4A8_BM
    n_tiles = (n_dim + MOE_W4A8_BN - 1) // MOE_W4A8_BN
    xor_int = 1 if xor_recentered else 0

    w_scales_f16 = w_scales if w_scales.dtype == mx.float16 else w_scales.astype(mx.float16)
    w_biases_f16 = w_biases if w_biases.dtype == mx.float16 else w_biases.astype(mx.float16)
    meta = _pack_u32_meta(
        (m_tokens, num_experts, top_k, k_dim, n_dim, io_code, act_is_per_pick)
    )

    moe_kern = _moe_w4a8_prefill_kernel(
        group_size, w_bits, xor_int, force_simd=force_simd
    )
    out_f32, out_16 = moe_kern(
        inputs=[
            act_q,
            act_scales,
            act_sum32,
            _ensure_device_min_size(w_packed),
            _ensure_device_min_size(w_scales_f16),
            _ensure_device_min_size(w_biases_f16),
            _ensure_device_min_size(sorted_picks),
            _ensure_device_min_size(expert_offsets),
            meta,
        ],
        template=[
            ("GROUP_SIZE", group_size),
            ("W_BITS", w_bits),
            ("XOR_REC", xor_int),
        ],
        grid=(n_tiles * 128, max_m_tiles, num_experts),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (p_total, n_dim) if io_code == 2 else (32,),
            (p_total, n_dim) if io_code != 2 else (32,),
        ],
        output_dtypes=[mx.float32, mx.uint16],
    )
    record_smode_dispatch(1)

    if io_code == 2:
        out_3d = out_f32.reshape((m_tokens, top_k, n_dim))
    elif io_code == 1:
        out_3d = out_16.view(mx.bfloat16).reshape((m_tokens, top_k, n_dim))
    else:
        out_3d = out_16.view(mx.float16).reshape((m_tokens, top_k, n_dim))

    if router_weights is not None:
        rw = router_weights.astype(mx.float32)[:, :, None]
        combined = mx.sum(out_3d.astype(mx.float32) * rw, axis=1)
        if io_code == 1:
            return combined.astype(mx.bfloat16)
        if io_code == 0:
            return combined.astype(mx.float16)
        return combined
    return out_3d


smode_moe_w4a8_gather_qmm = prefill_w4a8_gather_qmm


def reset_prefill_w4a8_caches() -> None:
    """Clear compiled kernel caches (for clean test isolation)."""
    _quant_act_int8_kernel.cache_clear()
    _w4a8_prefill_kernel.cache_clear()
    _w4a8_splitk_reduce_kernel.cache_clear()
    _quant_act_int8_fast_kernel.cache_clear()
    _quant_act_int8_with_sum32_kernel.cache_clear()
    _small_batch_dense_fused_kernel.cache_clear()
    _small_batch_dense_w4a8_kernel.cache_clear()
    _moe_csr_offsets_kernel.cache_clear()
    _moe_w4a8_prefill_kernel.cache_clear()
    _pack_u32_meta.cache_clear()
    _dummy_buffers.cache_clear()


__all__ = [
    "ExecutionPhase",
    "MOE_W4A8_BK",
    "MOE_W4A8_BM",
    "MOE_W4A8_BN",
    "SMALL_BATCH_DENSE_DEEP_K",
    "SMALL_BATCH_DENSE_MAX_M",
    "SMALL_BATCH_DENSE_MIN_GROUP_SIZE",
    "SMALL_BATCH_DENSE_MIN_M",
    "SMALL_BATCH_DENSE_NUM_SGS",
    "SMALL_BATCH_DENSE_ROWS_PER_SG",
    "SMALL_BATCH_DENSE_ROWS_PER_TG",
    "W4A8_BK",
    "W4A8_BM",
    "W4A8_BN",
    "build_moe_csr_offsets_gpu",
    "pack_affine_weights_u32",
    "prefill_w4a8_gather_qmm",
    "prefill_w4a8_linear",
    "quantize_activations_int8_gpu",
    "quantize_activations_int8_with_sums_gpu",
    "reset_prefill_w4a8_caches",
    "select_small_batch_w4a8_split_k",
    "select_w4a8_split_k",
    "should_use_moe_w4a8",
    "should_use_prefill_w4a8",
    "should_use_small_batch_dense_w4a8",
    "smode_moe_w4a8_gather_qmm",
    "smode_small_batch_dense_w4a8_linear",
]
