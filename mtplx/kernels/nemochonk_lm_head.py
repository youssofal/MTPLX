# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal V3 Kernels for Mistral 5 Nano BF16/FP16 -> FP32 LM Head & Class-B Draft Shortlist.

Wraps ``native/kernels/v3/nemochonk_lm_head.metal`` through ``mx.fast.metal_kernel``:

  - :func:`lm_head_f32` : Fused BF16/FP16 -> FP32 LM head honoring
    ``unemb_logits_in_fp32: true`` with 0 B FP32 weight copy (-3.22 GB RAM!).
    Uses direct GEMV for decode and native matrix multiplication for
    verification where supported, including a small-output Nano router.
  - :func:`lm_head_shortlist_q24` : Draft-only 2-bit / 4-bit affine vocab scan
    + atomic-free global top-R merge (R = 32 default).
  - :func:`lm_head_exact_rerank` : Exact FP32 rerank of ONLY the top-R shortlist
    candidates against full BF16/FP16 ``output.weight`` (~192 KiB read!).
  - :func:`draft_shortlist_rerank` & :func:`exact_speculative_verify_probs` :
    Class-B 100% distribution-exact draft proposal + exact full-vocab target
    rejection-sampling correction (including native ``T=1.0, top_p=1.0,
    min_p=0.005, top_k=0``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import mlx.core as mx

from mtplx import nax_detect

__all__ = [
    "apply_native_sampling_probs",
    "draft_shortlist_rerank",
    "exact_speculative_verify_probs",
    "lm_head_exact_rerank",
    "lm_head_f32",
    "lm_head_shortlist_q24",
    "quantize_shortlist_head",
    "reset_route_counters",
    "route_counters",
    "shader_path",
]

_PKG_V3_SHADER_DIR = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
_V3_SHADER_DIR = (
    _PKG_V3_SHADER_DIR
    if (_PKG_V3_SHADER_DIR / "nemochonk_lm_head.metal").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)
_STANDALONE_MARKER = "// --- MTPLX_STANDALONE_ENTRY_POINTS ---"
_SHORTLIST_V_TILE = 256

_ROUTE_COUNTERS: dict[str, int] = {
    "lm_head_f32_decode": 0,
    "lm_head_f32_router_mpp": 0,
    "lm_head_f32_tiled_mpp": 0,
    "lm_head_f32_tiled_simd": 0,
    "shortlist_q2": 0,
    "shortlist_q4": 0,
    "exact_rerank": 0,
}


def shader_path() -> Path:
    """Return canonical path to ``native/kernels/v3/nemochonk_lm_head.metal``."""
    return _V3_SHADER_DIR / "nemochonk_lm_head.metal"


def route_counters() -> dict[str, int]:
    """Return explicit route engagement counters for Nemochonk LM head kernels."""
    return dict(_ROUTE_COUNTERS)


def reset_route_counters() -> None:
    """Reset route counters (tests only)."""
    for k in _ROUTE_COUNTERS:
        _ROUTE_COUNTERS[k] = 0


def _io_is_bf16(dtype: mx.Dtype) -> int:
    if dtype == mx.bfloat16:
        return 1
    if dtype == mx.float16:
        return 0
    raise TypeError(f"Expected bfloat16 or float16, got {dtype}")


def _as_u16_contiguous(arr: mx.array, dtype: mx.Dtype) -> mx.array:
    if arr.dtype != dtype:
        arr = arr.astype(dtype)
    return arr.view(mx.uint16)


@lru_cache(maxsize=2)
def _load_lm_header(force_simd: bool) -> str:
    common_path = _V3_SHADER_DIR / "mtplx_v3_common.h"
    metal_path = _V3_SHADER_DIR / "nemochonk_lm_head.metal"
    if not common_path.is_file():
        raise FileNotFoundError(f"Missing v3 common header: {common_path}")
    if not metal_path.is_file():
        raise FileNotFoundError(f"Missing Nemochonk LM head shader: {metal_path}")
    common_src = common_path.read_text(encoding="utf-8")
    if force_simd:
        common_src = common_src.replace(
            "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)",
            "#if 0",
            1,
        )
    metal_src = metal_path.read_text(encoding="utf-8")
    idx = metal_src.find(_STANDALONE_MARKER)
    if idx < 0:
        raise RuntimeError(f"Missing standalone marker in {metal_path}")
    impl_src = metal_src[:idx].replace('#include "mtplx_v3_common.h"', "")
    return common_src + "\n" + impl_src


@lru_cache(maxsize=1)
def _kernel_lm_head_decode():
    return mx.fast.metal_kernel(
        name="nc_lm_head_f32_decode",
        input_names=["x_in", "w_in", "params"],
        output_names=["logits_out"],
        header=_load_lm_header(True),
        source="""
          nemochonk_lm::LmHeadDesc desc;
          desc.M = params[0];
          desc.V = params[1];
          desc.K = params[2];
          desc.io_is_bf16 = params[3];
          nemochonk_lm::lm_head_f32_decode_impl(
              x_in, w_in, logits_out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_lm_head_router():
    return mx.fast.metal_kernel(
        name="nc_lm_head_f32_router_mpp",
        input_names=["x_in", "w_in"],
        output_names=["logits_out"],
        header=_load_lm_header(False),
        source="""
          threadgroup nemochonk_lm::RouterPanels tg;
          nemochonk_lm::lm_head_f32_router_impl(
              tg, x_in, w_in, logits_out, x_in_shape[0], threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=2)
def _kernel_lm_head_tiled(force_simd: bool):
    suffix = "simd" if force_simd else "mpp"
    return mx.fast.metal_kernel(
        name=f"nc_lm_head_f32_tiled_{suffix}",
        input_names=["x_in", "w_in", "params"],
        output_names=["logits_out"],
        header=_load_lm_header(force_simd),
        source="""
          threadgroup nemochonk_lm::LmPanelTgStorage tg;
          nemochonk_lm::LmHeadDesc desc;
          desc.M = params[0];
          desc.V = params[1];
          desc.K = params[2];
          desc.io_is_bf16 = params[3];
          nemochonk_lm::lm_head_f32_tiled_impl(
              tg, x_in, w_in, logits_out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_shortlist_tile():
    return mx.fast.metal_kernel(
        name="nc_lm_head_shortlist_q24_tile",
        input_names=["x_in", "w_packed", "scales", "biases", "params"],
        output_names=["tile_vals", "tile_ids"],
        header=_load_lm_header(True),
        source="""
          threadgroup nemochonk_lm::ShortlistTileTgStorage tg;
          nemochonk_lm::ShortlistTileDesc desc;
          desc.M = params[0];
          desc.V = params[1];
          desc.K = params[2];
          desc.bits = params[3];
          desc.group_size = params[4];
          desc.top_r = params[5];
          desc.num_tiles = params[6];
          desc.io_is_bf16 = params[7];
          nemochonk_lm::lm_head_shortlist_q24_tile_impl(
              tg, x_in, w_packed, scales, biases, tile_vals, tile_ids, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_shortlist_merge():
    return mx.fast.metal_kernel(
        name="nc_lm_head_shortlist_merge",
        input_names=["tile_vals", "tile_ids", "params"],
        output_names=["out_ids", "out_vals"],
        header=_load_lm_header(True),
        source="""
          threadgroup nemochonk_lm::ShortlistMergeTgStorage tg;
          nemochonk_lm::ShortlistMergeDesc desc;
          desc.M = params[0];
          desc.num_tiles = params[6];
          desc.top_r = params[5];
          desc._pad0 = 0u;
          nemochonk_lm::lm_head_shortlist_merge_impl(
              tg, tile_vals, tile_ids, out_ids, out_vals, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_exact_rerank():
    return mx.fast.metal_kernel(
        name="nc_lm_head_exact_rerank",
        input_names=["x_in", "w_full", "cand_ids", "params"],
        output_names=["exact_logits"],
        header=_load_lm_header(True),
        source="""
          nemochonk_lm::ExactRerankDesc desc;
          desc.M = params[0];
          desc.V = params[1];
          desc.K = params[2];
          desc.top_r = params[3];
          desc.io_is_bf16 = params[4];
          desc._pad0 = 0u;
          nemochonk_lm::lm_head_exact_rerank_impl(
              x_in, w_full, cand_ids, exact_logits, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def lm_head_f32(
    x: mx.array,
    weight: mx.array,
    *,
    use_mpp: Optional[bool] = None,
    force_tiled: Optional[bool] = None,
) -> mx.array:
    """Fused BF16/FP16 -> FP32 LM head (0 B FP32 weight copy).

    Automatically routes ``M >= 2`` (MTP/DFlash2 verify and prefill) through the
    tiled M5 NAX MPP / M1-M4 SIMD MMA kernel while keeping ``M == 1`` decode on
    direct FP32 GEMV (explicit ``force_tiled=True/False`` always overrides).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [V, K], got {weight.shape}")
    dtype = weight.dtype
    io_bf16 = _io_is_bf16(dtype)
    lead_shape = x.shape[:-1]
    K = int(x.shape[-1])
    V, Kw = int(weight.shape[0]), int(weight.shape[1])
    if K != Kw:
        raise ValueError(f"x dim {K} != weight K {Kw}")
    M = 1
    for dim in lead_shape:
        M *= int(dim)
    if M == 0 or V == 0:
        return mx.zeros((*lead_shape, V), dtype=mx.float32)
    want_mpp = nax_detect.nax_available() if use_mpp is None else bool(use_mpp)
    if force_tiled is None and want_mpp and 2 <= M <= 8 and V == 512 and K == 3072:
        x_rows = x.reshape(M, K)
        logits = _kernel_lm_head_router()(
            inputs=[x_rows if x.dtype == dtype else x_rows.astype(dtype), weight],
            grid=(V // 16 * 160, 1, 1),
            threadgroup=(160, 1, 1),
            output_shapes=[(M, V)],
            output_dtypes=[mx.float32],
        )[0]
        _ROUTE_COUNTERS["lm_head_f32_router_mpp"] += 1
        return logits.reshape(*lead_shape, V)

    params = mx.array([M, V, K, io_bf16], dtype=mx.uint32)
    x_u16 = _as_u16_contiguous(x.reshape(M, K), dtype)
    w_u16 = _as_u16_contiguous(weight, dtype)
    # Auto-tile M >= 2 only when hardware MMA matches input dtype natively without
    # FP16 staging loss (M5 NAX MPP supports native BF16 & FP16; M1-M4 SIMD MMA
    # supports native FP16). Non-NAX BF16 stays on direct FP32 GEMV (< 2e-4 exact).
    # The SIMD tiles are 64 outputs wide: the 512 expert scores would fill eight
    # threadgroups and leave most GPU cores idle, so small heads stay direct too.
    use_tiled = (
        ((M >= 2) and (want_mpp or (io_bf16 == 0 and V >= 8192)))
        if force_tiled is None
        else bool(force_tiled)
    )
    if not use_tiled:
        v_tgs = (V + 3) // 4
        m_tgs = (M + 15) // 16
        logits = _kernel_lm_head_decode()(
            inputs=[x_u16, w_u16, params],
            grid=(v_tgs * 128, m_tgs, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(M, V)],
            output_dtypes=[mx.float32],
        )[0]
        _ROUTE_COUNTERS["lm_head_f32_decode"] += 1
    else:
        force_simd = not want_mpp
        v_tgs = (V + 63) // 64
        m_tgs = (M + 15) // 16
        logits = _kernel_lm_head_tiled(force_simd)(
            inputs=[x_u16, w_u16, params],
            grid=(v_tgs * 128, m_tgs, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(M, V)],
            output_dtypes=[mx.float32],
        )[0]
        _ROUTE_COUNTERS["lm_head_f32_tiled_simd" if force_simd else "lm_head_f32_tiled_mpp"] += 1

    return logits.reshape(*lead_shape, V)


def quantize_shortlist_head(
    weight: mx.array,
    *,
    bits: int = 2,
    group_size: int = 64,
) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize BF16/FP16 ``output.weight [V, K]`` into draft-only 2-bit/4-bit affine shortlist."""
    if bits not in (2, 4):
        raise ValueError(f"Shortlist bits must be 2 or 4, got {bits}")
    if group_size not in (32, 64):
        raise ValueError(f"Shortlist group_size must be 32 or 64, got {group_size}")
    w_q, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits, mode="affine")
    return mx.contiguous(w_q), mx.contiguous(scales), mx.contiguous(biases)


def lm_head_shortlist_q24(
    x: mx.array,
    w_packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int = 2,
    group_size: int = 64,
    top_r: int = 32,
) -> tuple[mx.array, mx.array]:
    """Draft-only coarse 2-bit/4-bit vocab shortlist scan + atomic-free global top-R merge."""
    if bits not in (2, 4):
        raise ValueError(f"Shortlist bits must be 2 or 4, got {bits}")
    if group_size not in (32, 64):
        raise ValueError(f"Shortlist group_size must be 32 or 64, got {group_size}")
    if not (1 <= int(top_r) <= 64):
        raise ValueError(f"top_r must be in 1..64, got {top_r}")
    if w_packed.dtype != mx.uint32:
        raise TypeError(f"w_packed must have dtype uint32, got {w_packed.dtype}")
    if w_packed.ndim != 2:
        raise ValueError(f"w_packed must be 2D [V, words_per_row], got {w_packed.shape}")

    dtype = scales.dtype
    io_bf16 = _io_is_bf16(dtype)
    if biases.dtype != dtype:
        raise TypeError(f"biases dtype {biases.dtype} != scales dtype {dtype}")
    lead_shape = x.shape[:-1]
    K = int(x.shape[-1])
    if K <= 0 or (K % int(group_size)) != 0:
        raise ValueError(f"x dim K={K} must be a positive multiple of group_size={group_size}")
    num_groups = K // int(group_size)
    if num_groups > 256:
        raise ValueError(f"K // group_size = {num_groups} exceeds max 256 shortlist groups")
    V = int(w_packed.shape[0])
    if V <= 0:
        raise ValueError(f"w_packed must have V > 0, got {w_packed.shape}")
    expected_words = (K * int(bits)) // 32
    if int(w_packed.shape[1]) != expected_words:
        raise ValueError(
            f"w_packed width {int(w_packed.shape[1])} != expected {expected_words} "
            f"for K={K}, bits={bits}"
        )
    if scales.shape != (V, num_groups):
        raise ValueError(
            f"scales shape {scales.shape} != expected {(V, num_groups)} "
            f"for V={V}, K={K}, group_size={group_size}"
        )
    if biases.shape != (V, num_groups):
        raise ValueError(
            f"biases shape {biases.shape} != expected {(V, num_groups)} "
            f"for V={V}, K={K}, group_size={group_size}"
        )
    M = 1
    for dim in lead_shape:
        M *= int(dim)
    R = min(int(top_r), V)
    if M == 0:
        return (
            mx.zeros((*lead_shape, R), dtype=mx.int32),
            mx.zeros((*lead_shape, R), dtype=mx.float32),
        )
    num_tiles = (V + _SHORTLIST_V_TILE - 1) // _SHORTLIST_V_TILE

    tile_params = mx.array(
        [M, V, K, int(bits), int(group_size), R, num_tiles, io_bf16],
        dtype=mx.uint32,
    )
    tile_vals, tile_ids = _kernel_shortlist_tile()(
        inputs=[
            _as_u16_contiguous(x.reshape(M, K), dtype),
            w_packed,
            _as_u16_contiguous(scales, dtype),
            _as_u16_contiguous(biases, dtype),
            tile_params,
        ],
        grid=(num_tiles * 128, (M + 1) // 2, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, num_tiles * R), (M, num_tiles * R)],
        output_dtypes=[mx.float32, mx.int32],
    )

    out_ids, out_vals = _kernel_shortlist_merge()(
        inputs=[tile_vals, tile_ids, tile_params],
        grid=(M * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, R), (M, R)],
        output_dtypes=[mx.int32, mx.float32],
    )

    _ROUTE_COUNTERS["shortlist_q2" if bits == 2 else "shortlist_q4"] += 1
    return out_ids.reshape(*lead_shape, R), out_vals.reshape(*lead_shape, R)


def lm_head_exact_rerank(
    x: mx.array,
    weight_full: mx.array,
    cand_ids: mx.array,
) -> mx.array:
    """Compute exact FP32 logits for ONLY the ``R`` shortlist candidates against full ``weight_full``."""
    if weight_full.ndim != 2:
        raise ValueError(f"Expected 2D weight_full [V, K], got {weight_full.shape}")
    dtype = weight_full.dtype
    io_bf16 = _io_is_bf16(dtype)
    lead_shape = x.shape[:-1]
    if cand_ids.shape[:-1] != lead_shape:
        raise ValueError(
            f"cand_ids leading shape {cand_ids.shape[:-1]} != x leading shape {lead_shape}"
        )
    K = int(x.shape[-1])
    V, Kw = int(weight_full.shape[0]), int(weight_full.shape[1])
    if K != Kw:
        raise ValueError(f"x dim {K} != weight_full K {Kw}")
    R = int(cand_ids.shape[-1])
    M = 1
    for dim in lead_shape:
        M *= int(dim)
    if M == 0 or R == 0:
        return mx.zeros((*lead_shape, R), dtype=mx.float32)
    params = mx.array([M, V, K, R, io_bf16], dtype=mx.uint32)
    r_tgs = (R + 3) // 4
    exact_logits = _kernel_exact_rerank()(
        inputs=[
            _as_u16_contiguous(x.reshape(M, K), dtype),
            _as_u16_contiguous(weight_full, dtype),
            (
                cand_ids.reshape(M, R)
                if cand_ids.dtype == mx.int32
                else cand_ids.reshape(M, R).astype(mx.int32)
            ),
            params,
        ],
        grid=(r_tgs * 128, M, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, R)],
        output_dtypes=[mx.float32],
    )[0]
    _ROUTE_COUNTERS["exact_rerank"] += 1
    return exact_logits.reshape(*lead_shape, R)


def apply_native_sampling_probs(
    logits_f32: mx.array,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    top_k: int = 0,
) -> mx.array:
    """Compute exact FP32 sampling probabilities matching Nano's native sampler.

    Supports ``temperature == 0.0`` (exact one-hot greedy), ``top_k == 0`` (disabled,
    never ``None``), ``min_p`` filtering relative to ``max_prob``, and ``top_p`` nucleus.
    """
    logits = logits_f32.astype(mx.float32)
    last_dim = int(logits.shape[-1])
    flat = logits.reshape(-1, last_dim)
    M = int(flat.shape[0])

    if float(temperature) <= 0.0:
        best = mx.argmax(flat, axis=-1, keepdims=True)
        idx = mx.arange(last_dim, dtype=best.dtype).reshape(1, last_dim)
        probs = (idx == best).astype(mx.float32)
        return probs.reshape(logits_f32.shape)

    scaled = flat / float(temperature)
    shifted = scaled - mx.max(scaled, axis=-1, keepdims=True)
    raw_probs = mx.softmax(shifted, axis=-1)
    mask = mx.ones_like(raw_probs, dtype=mx.bool_)

    # Optional top_k (disabled when top_k <= 0)
    k = int(top_k)
    if 0 < k < last_dim:
        part = mx.sort(shifted, axis=-1)
        thresh = part[:, last_dim - k : last_dim - k + 1]
        mask = mask & (shifted >= thresh)

    # min_p relative to top token probability (Nano default: 0.005)
    mp = float(min_p)
    if mp > 0.0:
        max_p = mx.max(raw_probs, axis=-1, keepdims=True)
        min_mask = raw_probs >= (max_p * mp)
        # Always keep at least the argmax token even under extreme min_p.
        best = mx.argmax(raw_probs, axis=-1, keepdims=True)
        idx = mx.arange(last_dim, dtype=best.dtype).reshape(1, last_dim)
        mask = mask & (min_mask | (idx == best))

    # Optional top_p nucleus filtering
    tp = float(top_p)
    if 0.0 < tp < 1.0:
        masked_p = mx.where(mask, raw_probs, mx.zeros_like(raw_probs))
        order = mx.argsort(-masked_p, axis=-1)
        sorted_p = mx.take_along_axis(masked_p, order, axis=-1)
        cdf = mx.cumsum(sorted_p, axis=-1)
        # Keep tokens up to and including the first token pushing cumulative mass >= top_p.
        keep_sorted = (cdf - sorted_p) < tp
        first_col = mx.arange(last_dim).reshape(1, last_dim) == 0
        keep_sorted = keep_sorted | first_col
        inv_order = mx.argsort(order, axis=-1)
        mask = mask & mx.take_along_axis(keep_sorted, inv_order, axis=-1)

    filtered = mx.where(mask, raw_probs, mx.zeros_like(raw_probs))
    denom = mx.sum(filtered, axis=-1, keepdims=True)
    probs = filtered / mx.maximum(denom, mx.array(1e-30, dtype=mx.float32))
    return probs.reshape(logits_f32.shape)


def draft_shortlist_rerank(
    x: mx.array,
    weight_full: mx.array,
    w_packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int = 2,
    group_size: int = 64,
    top_r: int = 32,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    top_k: int = 0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Class-B lossless draft proposal: coarse 2b/4b shortlist -> exact top-R rerank -> normalized q.

    Returns ``(cand_ids [..., R], exact_logits [..., R], cand_probs [..., R])`` sorted
    descending by exact FP32 logit, where ``sum(cand_probs, axis=-1) == 1.0``.
    """
    cand_ids, _ = lm_head_shortlist_q24(
        x, w_packed, scales, biases, bits=bits, group_size=group_size, top_r=top_r
    )
    exact_logits = lm_head_exact_rerank(x, weight_full, cand_ids)
    # Re-sort shortlist candidates strictly by exact FP32 rerank logits descending.
    order = mx.argsort(-exact_logits, axis=-1)
    sorted_ids = mx.take_along_axis(cand_ids, order, axis=-1)
    sorted_logits = mx.take_along_axis(exact_logits, order, axis=-1)
    cand_probs = apply_native_sampling_probs(
        sorted_logits,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
    )
    return sorted_ids, sorted_logits, cand_probs


def exact_speculative_verify_probs(
    target_logits_f32: mx.array,
    draft_cand_ids: mx.array,
    draft_cand_probs: mx.array,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    top_k: int = 0,
) -> dict[str, mx.array]:
    """Class-B distribution-exact speculative verification over full vocabulary.

    Given full target FP32 logits ``[M, V]`` and sparse shortlist draft proposal
    ``(draft_cand_ids [M, R], draft_cand_probs [M, R])``, returns:
      - ``target_probs``     : ``[M, V]`` exact full-vocab target distribution ``p``
      - ``draft_full_probs`` : ``[M, V]`` full-vocab proposal ``q`` (0 outside shortlist)
      - ``accept_probs``     : ``[M, R]`` ``min(1, p(id) / q(id))`` per shortlist candidate
      - ``residual_probs``   : ``[M, V]`` normalized ``max(0, p - q)`` restoring 100% of
                               any target probability mass outside the draft shortlist!
      - ``expected_accept``  : ``[M]`` exact acceptance rate ``sum_v min(p(v), q(v))``
    """
    V = int(target_logits_f32.shape[-1])
    R = int(draft_cand_ids.shape[-1])
    target_2d = target_logits_f32.reshape(-1, V)
    M = int(target_2d.shape[0])
    ids_2d = draft_cand_ids.reshape(M, R).astype(mx.int32)
    q_cand_2d = draft_cand_probs.reshape(M, R).astype(mx.float32)

    p_full = apply_native_sampling_probs(
        target_2d, temperature=temperature, top_p=top_p, min_p=min_p, top_k=top_k
    )

    # Scatter sparse shortlist proposal into full-vocab q (valid ids >= 0).
    q_full = mx.zeros((M, V), dtype=mx.float32)
    row_idx = mx.broadcast_to(mx.arange(M, dtype=mx.int32).reshape(M, 1), (M, R))
    valid = (ids_2d >= 0) & (ids_2d < V)
    safe_ids = mx.where(valid, ids_2d, mx.zeros_like(ids_2d))
    safe_q = mx.where(valid, q_cand_2d, mx.zeros_like(q_cand_2d))
    q_full = q_full.at[row_idx, safe_ids].add(safe_q)

    p_at_cand = mx.take_along_axis(p_full, safe_ids, axis=-1)
    ratio = mx.where(safe_q > 0.0, p_at_cand / mx.maximum(safe_q, 1e-30), mx.zeros_like(safe_q))
    accept_probs = mx.minimum(mx.ones_like(ratio), ratio)

    diff = mx.maximum(p_full - q_full, mx.zeros_like(p_full))
    diff_sum = mx.sum(diff, axis=-1, keepdims=True)
    residual_probs = mx.where(
        diff_sum > 0.0,
        diff / mx.maximum(diff_sum, mx.array(1e-30, dtype=mx.float32)),
        p_full,
    )
    expected_accept = mx.sum(mx.minimum(p_full, q_full), axis=-1)
    return {
        "target_probs": p_full,
        "draft_full_probs": q_full,
        "accept_probs": accept_probs,
        "residual_probs": residual_probs,
        "expected_accept": expected_accept,
    }
