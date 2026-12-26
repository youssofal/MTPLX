# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal Parameterized 2-Launch Hyper-Connections (Class A/C).

Wraps ``native/kernels/v3/mtplx_hc_decode_fused.metal`` directly for MLX/Metal
GPU execution with ZERO closed-set shape fences across arbitrary:
  - ``hc_count`` (e.g. 2, 4, 8, 12, 16, or any ``C >= 1``)
  - ``hidden_dim`` (e.g. 2048, 2560, 4096, 5120, 8192+, any multiple of 32)
  - ``num_rows`` (``W >= 1``)
  - ``float16`` and ``bfloat16`` streams (zero-copy ``uint16`` bit views)

Exposes:
  - Launch 1a (:func:`hc_pre_mix` with ``split_h == 1``): single-launch fused
    stream contraction + RMSNorm.
  - Launch 1b/1c (:func:`hc_pre_mix` with ``split_h > 1``): lock-free M5 Ultra
    dual-die ``split_h`` pair (zero cross-die global atomics).
  - Launch 2 (:func:`hc_post_mix`): fused residual stream mix + branch writeback
    with 32-col TGs (128-160+ TGs at ``W=1``) and Metal 4 MPP acceleration for
    ``8 <= C <= 16`` (with portable SIMD fallback on M1-M4).
  - :func:`hc_residual_write`: Qwen4 flat-stream residual write convenience
    entry point (``w_res = I_C``).
"""

from __future__ import annotations

import re
import struct
from functools import lru_cache
from pathlib import Path
from typing import Optional

import mlx.core as mx

from mtplx.metal_files import metal_beside
from mtplx.nax_detect import dual_die_gpu, nax_available

_METAL = metal_beside(__file__)

__all__ = [
    "MAX_REUSE_ROWS",
    "hc_decode_down_reuse_dense",
    "hc_decode_down_reuse_q8",
    "hc_decode_supported",
    "hc_down_reuse_dram_savings",
    "hc_post_mix",
    "hc_pre_mix",
    "hc_residual_write",
    "reset_route_counters",
    "route_counters",
    "select_hc_split_h",
]

MAX_REUSE_ROWS = 16
_REUSE_SUPPORTED_HC = (2, 4, 8)
_REUSE_GROUP_SIZE = 64

_PKG_V3_SHADER_DIR = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
_V3_SHADER_DIR = (
    _PKG_V3_SHADER_DIR
    if (_PKG_V3_SHADER_DIR / "mtplx_v3_common.h").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)

_ROUTE_COUNTERS: dict[str, int] = {
    "pre_mix_single": 0,
    "pre_mix_split_h": 0,
    "post_mix_mpp": 0,
    "post_mix_simd": 0,
    "residual_write": 0,
    "down_reuse_dense": 0,
    "down_reuse_q8": 0,
    "capability_declined": 0,
}


def route_counters() -> dict[str, int]:
    """Return explicit route engagement counters for V3 HC decode kernels."""

    return dict(_ROUTE_COUNTERS)


def reset_route_counters() -> None:
    """Reset route counters (tests only)."""

    for key in _ROUTE_COUNTERS:
        _ROUTE_COUNTERS[key] = 0


def hc_decode_supported(
    hc_count: int,
    hidden_dim: int,
    dtype: mx.Dtype,
) -> bool:
    """Hardware-capability predicate with zero closed-set shape fences."""

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    if dtype not in (mx.float16, mx.bfloat16):
        return False
    c = int(hc_count)
    h = int(hidden_dim)
    if c <= 0 or h <= 0 or (h % 32) != 0:
        return False
    return True


def select_hc_split_h(
    num_rows: int,
    hidden_dim: int,
    *,
    split_h: Optional[int] = None,
) -> int:
    """Choose lock-free hidden-dim split count for multi-die M5 Ultra saturation."""

    if split_h is not None:
        s = int(split_h)
        if s < 1:
            raise ValueError(f"split_h must be >= 1, got {s}")
        return min(s, max(1, int(hidden_dim)))
    if not dual_die_gpu():
        return 1
    if int(num_rows) <= 2 and int(hidden_dim) >= 2048:
        # 80-160 TGs saturates both M5 Ultra dies cleanly at W=1..2.
        return min(80, max(1, int(hidden_dim) // 32))
    return 1


def _strip_metal_attributes(src: str) -> str:
    return re.sub(r"\s*\[\[\s*[^\]]+\s*\]\]", "", src)


@lru_cache(maxsize=2)
def _build_hc_header(force_simd: bool) -> str:
    common_path = _V3_SHADER_DIR / "mtplx_v3_common.h"
    shader_path = _V3_SHADER_DIR / "mtplx_hc_decode_fused.metal"
    common_src = common_path.read_text(encoding="utf-8")
    shader_src = shader_path.read_text(encoding="utf-8")

    if force_simd:
        common_src = common_src.replace(
            "#define MTPLX_HAS_METAL4_MPP 1",
            "#define MTPLX_HAS_METAL4_MPP 0",
        )

    # Make load_f16_or_bf16 accept both `const device uint16_t*` and `const constant uint16_t*`
    # (MLX 0.32+ promotes small read-only buffers to `constant` address space).
    common_src = common_src.replace(
        "inline float load_f16_or_bf16(const device uint16_t* ptr, uint64_t idx, bool is_bf16)",
        "template <typename Ptr>\ninline float load_f16_or_bf16(Ptr ptr, uint64_t idx, bool is_bf16)",
        1,
    )

    shader_src = shader_src.replace('#include "mtplx_v3_common.h"', "")
    shader_src = _strip_metal_attributes(shader_src)

    # Preserve address space when slicing read-only mixing weight pointers.
    shader_src = shader_src.replace("const device float* wp =", "auto wp =")
    shader_src = shader_src.replace("const device float* wr =", "auto wr =")

    # Adapt Kernel 1a: mtplx_hc_pre_mix
    shader_src = re.sub(
        r"kernel void mtplx_hc_pre_mix\(\s*"
        r"const device uint16_t\* x_streams,[^\n]*\n\s*"
        r"const device float\* w_pre,[^\n]*\n\s*"
        r"const device uint16_t\* norm_weight,[^\n]*\n\s*"
        r"device uint16_t\* branch_in,[^\n]*\n\s*"
        r"device float\* inv_rms_out,[^\n]*\n\s*"
        r"constant MtplxHcDecodeDesc& desc,",
        "template <typename PtrX, typename PtrW, typename PtrNW>\n"
        "inline void mtplx_hc_pre_mix_impl(\n"
        "    threadgroup float* tg_wpre,\n"
        "    threadgroup float* tg_sg_sum,\n"
        "    PtrX x_streams,\n"
        "    PtrW w_pre,\n"
        "    PtrNW norm_weight,\n"
        "    device uint16_t* branch_in,\n"
        "    device float* inv_rms_out,\n"
        "    thread const MtplxHcDecodeDesc& desc,",
        shader_src,
        count=1,
    )
    shader_src = shader_src.replace(
        "  threadgroup float tg_wpre[kHcMaxFastStreams];\n"
        "  threadgroup float tg_sg_sum[kHcPreNumSGs];\n",
        "",
        1,
    )

    # Adapt Kernel 1b: mtplx_hc_pre_mix_split_stage1
    shader_src = re.sub(
        r"kernel void mtplx_hc_pre_mix_split_stage1\(\s*"
        r"const device uint16_t\* x_streams,\s*"
        r"const device float\* w_pre,\s*"
        r"device float\* h_tmp,[^\n]*\n\s*"
        r"device float\* partial_sq,[^\n]*\n\s*"
        r"constant MtplxHcDecodeDesc& desc,",
        "template <typename PtrX, typename PtrW>\n"
        "inline void mtplx_hc_pre_mix_split_stage1_impl(\n"
        "    PtrX x_streams,\n"
        "    PtrW w_pre,\n"
        "    device float* h_tmp,\n"
        "    device float* partial_sq,\n"
        "    thread const MtplxHcDecodeDesc& desc,",
        shader_src,
        count=1,
    )

    # Adapt Kernel 1c: mtplx_hc_pre_mix_split_stage2
    shader_src = re.sub(
        r"kernel void mtplx_hc_pre_mix_split_stage2\(\s*"
        r"const device float\* h_tmp,\s*"
        r"const device float\* partial_sq,\s*"
        r"const device uint16_t\* norm_weight,\s*"
        r"device uint16_t\* branch_in,\s*"
        r"device float\* inv_rms_out,\s*"
        r"constant MtplxHcDecodeDesc& desc,",
        "template <typename PtrH, typename PtrP, typename PtrNW>\n"
        "inline void mtplx_hc_pre_mix_split_stage2_impl(\n"
        "    PtrH h_tmp,\n"
        "    PtrP partial_sq,\n"
        "    PtrNW norm_weight,\n"
        "    device uint16_t* branch_in,\n"
        "    device float* inv_rms_out,\n"
        "    thread const MtplxHcDecodeDesc& desc,",
        shader_src,
        count=1,
    )

    # Adapt Kernel 2: mtplx_hc_post_mix (hoist TG storage into kernel entry)
    shader_src = re.sub(
        r"kernel void mtplx_hc_post_mix\(\s*"
        r"const device uint16_t\* x_in,[^\n]*\n\s*"
        r"const device uint16_t\* branch_out,[^\n]*\n\s*"
        r"const device float\* w_res,[^\n]*\n\s*"
        r"const device float\* w_post,[^\n]*\n\s*"
        r"device uint16_t\* x_out,[^\n]*\n\s*"
        r"constant MtplxHcDecodeDesc& desc,",
        "struct HcPostTgStorage {\n"
        "  float wr[256];\n"
        "  float wp[16];\n"
        "  float x[512];\n"
        "  float b[32];\n"
        "};\n\n"
        "template <typename PtrX, typename PtrB, typename PtrR, typename PtrP>\n"
        "inline void mtplx_hc_post_mix_impl(\n"
        "    threadgroup HcPostTgStorage& tg,\n"
        "    PtrX x_in,\n"
        "    PtrB branch_out,\n"
        "    PtrR w_res,\n"
        "    PtrP w_post,\n"
        "    device uint16_t* x_out,\n"
        "    thread const MtplxHcDecodeDesc& desc,",
        shader_src,
        count=1,
    )
    shader_src = shader_src.replace(
        "    threadgroup float tg_wr[16u * 16u];  // 1,024 B\n"
        "    threadgroup float tg_wp[16u];        //    64 B\n"
        "    threadgroup float tg_x[16u * 32u];   // 2,048 B\n"
        "    threadgroup float tg_b[32u];         //   128 B (Total = 3,264 B = 3.19 KiB)\n",
        "    threadgroup float* tg_wr = tg.wr;\n"
        "    threadgroup float* tg_wp = tg.wp;\n"
        "    threadgroup float* tg_x = tg.x;\n"
        "    threadgroup float* tg_b = tg.b;\n",
        1,
    )
    shader_src = shader_src.replace(
        "    threadgroup float tg_wr[kHcMaxFastStreams * kHcMaxFastStreams];\n"
        "    threadgroup float tg_wp[kHcMaxFastStreams];\n",
        "    threadgroup float* tg_wr = tg.wr;\n"
        "    threadgroup float* tg_wp = tg.wp;\n",
        1,
    )

    desc_unpack = r"""
template <typename PtrDesc>
inline MtplxHcDecodeDesc unpack_hc_desc(PtrDesc d) {
  MtplxHcDecodeDesc desc;
  desc.num_rows = d[0];
  desc.hc_count = d[1];
  desc.hidden_dim = d[2];
  desc.rms_eps = as_type<float>(d[3]);
  desc.flags = d[4];
  desc.io_is_bf16 = d[5];
  desc.split_h = d[6];
  desc._pad0 = 0u;
  return desc;
}
"""
    return common_src + "\n" + shader_src + "\n" + desc_unpack


@lru_cache(maxsize=1)
def _pre_mix_single_kernel():
    source = r"""
  threadgroup float tg_wpre[kHcMaxFastStreams];
  threadgroup float tg_sg_sum[kHcPreNumSGs];
  const MtplxHcDecodeDesc desc = unpack_hc_desc(desc_u32);
  const uint lid = thread_position_in_threadgroup.x;
  const uint sg = lid >> 5;
  const uint lane = lid & 31u;
  mtplx_hc_pre_mix_impl(
      tg_wpre,
      tg_sg_sum,
      x_streams,
      w_pre,
      norm_weight,
      branch_in,
      inv_rms_out,
      desc,
      threadgroup_position_in_grid.x,
      lid,
      sg,
      lane);
"""
    return mx.fast.metal_kernel(
        name="mtplx_v3_hc_pre_mix_single",
        input_names=["x_streams", "w_pre", "norm_weight", "desc_u32"],
        output_names=["branch_in", "inv_rms_out"],
        header=_build_hc_header(False),
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _pre_mix_split_stage1_kernel():
    source = r"""
  const MtplxHcDecodeDesc desc = unpack_hc_desc(desc_u32);
  const uint lane = thread_position_in_threadgroup.x & 31u;
  mtplx_hc_pre_mix_split_stage1_impl(
      x_streams,
      w_pre,
      h_tmp,
      partial_sq,
      desc,
      uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
      lane);
"""
    return mx.fast.metal_kernel(
        name="mtplx_v3_hc_pre_mix_split_stage1",
        input_names=["x_streams", "w_pre", "desc_u32"],
        output_names=["h_tmp", "partial_sq"],
        header=_build_hc_header(False),
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _pre_mix_split_stage2_kernel():
    source = r"""
  const MtplxHcDecodeDesc desc = unpack_hc_desc(desc_u32);
  const uint lane = thread_position_in_threadgroup.x & 31u;
  mtplx_hc_pre_mix_split_stage2_impl(
      h_tmp,
      partial_sq,
      norm_weight,
      branch_in,
      inv_rms_out,
      desc,
      uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
      lane);
"""
    return mx.fast.metal_kernel(
        name="mtplx_v3_hc_pre_mix_split_stage2",
        input_names=["h_tmp", "partial_sq", "norm_weight", "desc_u32"],
        output_names=["branch_in", "inv_rms_out"],
        header=_build_hc_header(False),
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _post_mix_kernel(force_simd: bool):
    tag = "simd" if force_simd else "mpp"
    source = r"""
  threadgroup HcPostTgStorage tg;
  const MtplxHcDecodeDesc desc = unpack_hc_desc(desc_u32);
  const uint lane = thread_position_in_threadgroup.x & 31u;
  mtplx_hc_post_mix_impl(
      tg,
      x_in,
      branch_out,
      w_res,
      w_post,
      x_out,
      desc,
      uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
      lane);
"""
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_hc_post_mix_{tag}",
        input_names=["x_in", "branch_out", "w_res", "w_post", "desc_u32"],
        output_names=["x_out"],
        header=_build_hc_header(force_simd),
        source=source,
        ensure_row_contiguous=True,
    )


def _make_hc_desc(
    *,
    num_rows: int,
    hc_count: int,
    hidden_dim: int,
    rms_eps: float,
    flags: int,
    io_is_bf16: bool,
    split_h: int,
) -> mx.array:
    eps_bits = struct.unpack("<I", struct.pack("<f", float(rms_eps)))[0]
    return mx.array(
        [
            int(num_rows),
            int(hc_count),
            int(hidden_dim),
            int(eps_bits),
            int(flags),
            1 if io_is_bf16 else 0,
            int(split_h),
            0,
        ],
        dtype=mx.uint32,
    )


def _as_u16_bits(arr: mx.array) -> tuple[mx.array, bool]:
    if arr.dtype == mx.bfloat16:
        return mx.contiguous(arr).view(mx.uint16), True
    if arr.dtype == mx.float16:
        return mx.contiguous(arr).view(mx.uint16), False
    raise TypeError(f"v3_hc_decode requires float16 or bfloat16, got {arr.dtype}")


def hc_pre_mix(
    x_streams: mx.array,
    w_pre: mx.array,
    norm_weight: mx.array,
    *,
    rms_eps: float = 1e-6,
    return_inv_rms: bool = False,
    split_h: Optional[int] = None,
) -> mx.array | tuple[mx.array, mx.array]:
    """Launch 1: Parameterized fused HC stream contraction + RMSNorm.

    Args:
        x_streams: ``[..., C, H]`` in ``float16`` or ``bfloat16``.
        w_pre: ``[C]`` (shared across rows) or ``[..., C]`` (per-row).
        norm_weight: ``[H]`` in the same half/bfloat dtype as ``x_streams``.
        rms_eps: RMSNorm epsilon.
        return_inv_rms: If True, also return ``inv_rms`` of shape ``[...]`` FP32.
        split_h: Lock-free hidden-dim split count (``>= 1``). ``1`` uses the
            single-launch kernel; ``> 1`` runs the lock-free 2-stage M5 Ultra
            dual-die path.
    """

    if x_streams.ndim < 2:
        raise ValueError(f"x_streams must have shape [..., C, H], got {tuple(x_streams.shape)}")
    lead = tuple(int(d) for d in x_streams.shape[:-2])
    C = int(x_streams.shape[-2])
    H = int(x_streams.shape[-1])
    W = 1
    for d in lead:
        W *= d
    if not hc_decode_supported(C, H, x_streams.dtype):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise RuntimeError(
            f"v3_hc_pre_mix unsupported on device/shape: C={C}, H={H}, dtype={x_streams.dtype}"
        )
    if norm_weight.dtype != x_streams.dtype or tuple(int(d) for d in norm_weight.shape) != (H,):
        raise ValueError(
            f"norm_weight must be shape ({H},) and dtype {x_streams.dtype}, "
            f"got {tuple(norm_weight.shape)} {norm_weight.dtype}"
        )

    per_row = w_pre.ndim > 1
    w_pre_f32 = w_pre.astype(mx.float32)
    if per_row:
        w_pre_f32 = w_pre_f32.reshape((W, C))
    else:
        if int(w_pre_f32.shape[0]) != C:
            raise ValueError(f"w_pre shape mismatch: expected ({C},), got {tuple(w_pre.shape)}")

    x_u16, is_bf16 = _as_u16_bits(x_streams.reshape((W, C, H)))
    nw_u16, _ = _as_u16_bits(norm_weight)
    eff_split_h = select_hc_split_h(W, H, split_h=split_h)
    flags = (1 if per_row else 0) | (2 if return_inv_rms else 0)

    desc = _make_hc_desc(
        num_rows=W,
        hc_count=C,
        hidden_dim=H,
        rms_eps=rms_eps,
        flags=flags,
        io_is_bf16=is_bf16,
        split_h=eff_split_h,
    )
    inv_rms_shape = (W,) if return_inv_rms else (1,)

    if eff_split_h <= 1:
        _ROUTE_COUNTERS["pre_mix_single"] += 1
        out_u16, inv_rms = _pre_mix_single_kernel()(
            inputs=[x_u16, w_pre_f32, nw_u16, desc],
            grid=(W * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(W, H), inv_rms_shape],
            output_dtypes=[mx.uint16, mx.float32],
        )
    else:
        _ROUTE_COUNTERS["pre_mix_split_h"] += 1
        h_tmp, partial_sq = _pre_mix_split_stage1_kernel()(
            inputs=[x_u16, w_pre_f32, desc],
            grid=(eff_split_h * 32, W, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(W, H), (W, eff_split_h)],
            output_dtypes=[mx.float32, mx.float32],
        )
        h_tiles = (H + 31) // 32
        out_u16, inv_rms = _pre_mix_split_stage2_kernel()(
            inputs=[h_tmp, partial_sq, nw_u16, desc],
            grid=(h_tiles * 32, W, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(W, H), inv_rms_shape],
            output_dtypes=[mx.uint16, mx.float32],
        )

    out_dtype = mx.bfloat16 if is_bf16 else mx.float16
    branch_in = out_u16.view(out_dtype).reshape((*lead, H))
    if return_inv_rms:
        return branch_in, inv_rms.reshape(lead)
    return branch_in


def hc_post_mix(
    x_in: mx.array,
    branch_out: mx.array,
    w_res: mx.array,
    w_post: mx.array,
    *,
    force_simd: Optional[bool] = None,
) -> mx.array:
    """Launch 2: Parameterized fused HC residual mix + branch writeback.

    Computes ``X_out[w, c_out, d] = sum_{c_in} w_res[w, c_out, c_in] * X_in[w, c_in, d]
    + w_post[w, c_out] * branch_out[w, d]`` in 32-column TGs (128-160+ TGs even at W=1).
    """

    if x_in.ndim < 2:
        raise ValueError(f"x_in must have shape [..., C, H], got {tuple(x_in.shape)}")
    lead = tuple(int(d) for d in x_in.shape[:-2])
    C = int(x_in.shape[-2])
    H = int(x_in.shape[-1])
    W = 1
    for d in lead:
        W *= d
    if not hc_decode_supported(C, H, x_in.dtype):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise RuntimeError(
            f"v3_hc_post_mix unsupported on device/shape: C={C}, H={H}, dtype={x_in.dtype}"
        )
    if branch_out.dtype != x_in.dtype:
        raise ValueError(
            f"branch_out dtype {branch_out.dtype} must match x_in dtype {x_in.dtype}"
        )

    wr_per_row = w_res.ndim > 2
    wp_per_row = w_post.ndim > 1
    per_row = wr_per_row or wp_per_row

    w_res_f32 = w_res.astype(mx.float32)
    w_post_f32 = w_post.astype(mx.float32)
    if per_row:
        if not wr_per_row:
            w_res_f32 = mx.broadcast_to(w_res_f32[None, :, :], (W, C, C))
        else:
            w_res_f32 = w_res_f32.reshape((W, C, C))
        if not wp_per_row:
            w_post_f32 = mx.broadcast_to(w_post_f32[None, :], (W, C))
        else:
            w_post_f32 = w_post_f32.reshape((W, C))
    else:
        w_res_f32 = w_res_f32.reshape((C, C))
        w_post_f32 = w_post_f32.reshape((C,))

    x_u16, is_bf16 = _as_u16_bits(x_in.reshape((W, C, H)))
    b_u16, _ = _as_u16_bits(branch_out.reshape((W, H)))
    use_simd = (not nax_available()) if force_simd is None else bool(force_simd)
    desc = _make_hc_desc(
        num_rows=W,
        hc_count=C,
        hidden_dim=H,
        rms_eps=1e-6,
        flags=1 if per_row else 0,
        io_is_bf16=is_bf16,
        split_h=1,
    )

    h_tiles = (H + 31) // 32
    _ROUTE_COUNTERS["post_mix_simd" if use_simd else "post_mix_mpp"] += 1
    (out_u16,) = _post_mix_kernel(use_simd)(
        inputs=[x_u16, b_u16, w_res_f32, w_post_f32, desc],
        grid=(h_tiles * 32, W, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(W, C, H)],
        output_dtypes=[mx.uint16],
    )
    out_dtype = mx.bfloat16 if is_bf16 else mx.float16
    return out_u16.view(out_dtype).reshape((*lead, C, H))


_RESIDUAL_WRITE_SOURCE = _METAL["_RESIDUAL_WRITE_SOURCE"]


@lru_cache(maxsize=1)
def _residual_write_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_hc_residual_write_exact",
        input_names=["hyper", "block_out", "inject"],
        output_names=["out"],
        source=_RESIDUAL_WRITE_SOURCE,
        ensure_row_contiguous=True,
    )


def hc_residual_write(
    hyper: mx.array,
    block_out: mx.array,
    inject: mx.array,
    *,
    force_simd: Optional[bool] = None,
) -> mx.array:
    """Qwen4 flat-stream residual write ``hyper + inject * block_out`` (Class A, 1 launch).

    Computes the exact two-step native 16-bit rounding
    ``hyper + (block_out[..., None, :] * inject[..., :, None])`` in a single
    32-column TG Metal launch without an identity matrix multiply or intermediate
    product materialization, preserving bit-identity with stock MLX across BF16
    and FP16.
    """

    C = int(inject.shape[-1])
    H = int(block_out.shape[-1])
    lead = hyper.shape[:-1]
    W = 1
    for d in lead:
        W *= int(d)
    if not hc_decode_supported(C, H, hyper.dtype):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise RuntimeError(
            f"v3_hc_residual_write unsupported on device/shape: C={C}, H={H}, dtype={hyper.dtype}"
        )
    if block_out.dtype != hyper.dtype:
        raise ValueError(
            f"block_out dtype {block_out.dtype} must match hyper dtype {hyper.dtype}"
        )
    inj = inject if inject.dtype == hyper.dtype else inject.astype(hyper.dtype)
    if inj.ndim == 1:
        inj_2d = mx.broadcast_to(inj[None, :], (W, C))
    else:
        inj_2d = inj.reshape((W, C))
    hyper_2d = hyper.reshape((W, C * H))
    block_2d = block_out.reshape((W, H))

    use_simd = (not nax_available()) if force_simd is None else bool(force_simd)
    h_tiles = (H + 31) // 32
    _ROUTE_COUNTERS["post_mix_simd" if use_simd else "post_mix_mpp"] += 1
    _ROUTE_COUNTERS["residual_write"] += 1
    (out_2d,) = _residual_write_kernel()(
        inputs=[hyper_2d, block_2d, inj_2d],
        template=[("T", hyper.dtype)],
        grid=(h_tiles * 32, W, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(W, C * H)],
        output_dtypes=[hyper.dtype],
    )
    return out_2d.reshape(hyper.shape)


# ---------------------------------------------------------------------------
# Weight-Stationary Multi-Row HC Decode / Verify (ROWS = 1..16, TG <= 256)
# ---------------------------------------------------------------------------
# Prefetches down_w (+ scales/biases when quantized) into thread registers
# BEFORE RMSNorm accumulation and reuses each weight load across all ROWS
# token rows (1/ROWS DRAM weight traffic). Optional WR=1 fuses the pending
# residual write with exact two-rounding 16-bit parity:
#   stream' = T(stream + T(block_out * pending_inject))
# All device stores execute at the bottom of the kernel after the row loop so
# memory-aliasing checks never stall subsequent device loads.

_REUSE_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_DOWN_REUSE_DENSE_SOURCE = _METAL["_DOWN_REUSE_DENSE_SOURCE"]

_DOWN_REUSE_Q8_SOURCE = _METAL["_DOWN_REUSE_Q8_SOURCE"]


def _eps_f32_lit(eps: float) -> str:
    val = struct.unpack("<f", struct.pack("<f", float(eps)))[0]
    return format(val, ".9e") + "f"


@lru_cache(maxsize=None)
def _down_reuse_dense_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    eps_lit: str,
    pending: bool,
    has_inject: bool,
):
    hcd = hc * hidden
    n_total = lowrank + (hc if has_inject else 0)
    header = (
        _REUSE_HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int K = {hcd};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int N_TOTAL = {n_total};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"constant constexpr float NORM_EPS = {eps_lit};\n"
        + f"#define HC_WR {1 if pending else 0}\n"
        + f"#define HC_HAS_INJECT {1 if has_inject else 0}\n"
    )
    inputs = ["x", "gamma", "w1", "block_out", "inject_in"] if pending else ["x", "gamma", "w1"]
    outputs = ["small_out"]
    if has_inject:
        outputs.append("inject_out")
    outputs.append("inv_rms_out")
    if pending:
        outputs.append("written")
    eps_tag = eps_lit.replace(".", "_").replace("-", "m").replace("+", "p")
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_hc_down_reuse_dense_h{hc}_d{hidden}_r{lowrank}_m{rows}_e{eps_tag}_p{int(pending)}_i{int(has_inject)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_DOWN_REUSE_DENSE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _down_reuse_q8_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    eps_lit: str,
    pending: bool,
    has_inject: bool,
):
    hcd = hc * hidden
    n_total = lowrank + (hc if has_inject else 0)
    header = (
        _REUSE_HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int K = {hcd};\n"
        + f"constant constexpr int NG = {hcd // _REUSE_GROUP_SIZE};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int N_TOTAL = {n_total};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"constant constexpr float NORM_EPS = {eps_lit};\n"
        + f"#define HC_WR {1 if pending else 0}\n"
        + f"#define HC_HAS_INJECT {1 if has_inject else 0}\n"
    )
    inputs = (
        ["x", "gamma", "w1_q", "w1_s", "w1_b", "block_out", "inject_in"]
        if pending
        else ["x", "gamma", "w1_q", "w1_s", "w1_b"]
    )
    outputs = ["small_out"]
    if has_inject:
        outputs.append("inject_out")
    outputs.append("inv_rms_out")
    if pending:
        outputs.append("written")
    eps_tag = eps_lit.replace(".", "_").replace("-", "m").replace("+", "p")
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_hc_down_reuse_q8_h{hc}_d{hidden}_r{lowrank}_m{rows}_e{eps_tag}_p{int(pending)}_i{int(has_inject)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_DOWN_REUSE_Q8_SOURCE,
        ensure_row_contiguous=True,
    )


def hc_decode_down_reuse_dense(
    hyper: mx.array,
    norm_w: mx.array,
    w1: mx.array,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float = 1e-6,
    has_inject: bool = True,
    pending_block_out: Optional[mx.array] = None,
    pending_inject: Optional[mx.array] = None,
) -> tuple[mx.array, Optional[mx.array], mx.array, mx.array]:
    """Weight-stationary multi-row dense BF16/FP16 HC down (+inject) + norm (``ROWS = 1..16``).

    Reads ``w1`` once per threadgroup and reuses it in registers across all
    ``ROWS`` rows (``TG = hc * 32 <= 256``, Apple7-safe). Returns
    ``(small [..., lowrank], inject [..., hc] or None, inv_rms [..., hc], stream [..., hc*D])``.
    """
    if (pending_block_out is None) != (pending_inject is None):
        raise ValueError("pending_block_out and pending_inject must both be set or both be None")
    hc_i, hidden_i, lowrank_i = int(hc), int(hidden), int(lowrank)
    if hc_i not in _REUSE_SUPPORTED_HC or hidden_i <= 0 or (hidden_i % 32) != 0 or lowrank_i <= 0:
        raise ValueError(f"unsupported hc_decode_down_reuse_dense geometry: hc={hc_i}, hidden={hidden_i}, lowrank={lowrank_i}")
    hcd = hc_i * hidden_i
    lead = tuple(int(d) for d in hyper.shape[:-1])
    rows = 1
    for d in lead:
        rows *= d
    dtype = hyper.dtype
    if not (1 <= rows <= MAX_REUSE_ROWS) or not hc_decode_supported(hc_i, hidden_i, dtype):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise ValueError(f"unsupported rows={rows} or device/dtype={dtype}")
    if int(hyper.shape[-1]) != hcd or w1.dtype != dtype:
        raise ValueError(f"shape/dtype mismatch: hyper={tuple(hyper.shape)}/{dtype}, w1={tuple(w1.shape)}/{w1.dtype}")
    n_total = lowrank_i + (hc_i if has_inject else 0)
    if tuple(int(d) for d in w1.shape) != (n_total, hcd):
        raise ValueError(f"w1 must have shape ({n_total}, {hcd}), got {tuple(w1.shape)}")

    pending = pending_block_out is not None
    gamma = (norm_w if norm_w.dtype == dtype else norm_w.astype(dtype)).reshape((hcd,))
    x_2d = hyper.reshape((rows, hcd))
    inputs = [x_2d, gamma, w1]
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        inputs.append(pending_block_out.reshape((rows, hidden_i)))
        inputs.append(pending_inject.reshape((rows, hc_i)))
    out_shapes: list[tuple[int, int]] = [(rows, lowrank_i)]
    out_dtypes: list[mx.Dtype] = [dtype]
    if has_inject:
        out_shapes.append((rows, hc_i))
        out_dtypes.append(dtype)
    out_shapes.append((rows, hc_i))
    out_dtypes.append(mx.float32)
    if pending:
        out_shapes.append((rows, hcd))
        out_dtypes.append(dtype)

    threads = min(hc_i * 32, 512)
    _ROUTE_COUNTERS["down_reuse_dense"] += 1
    outs = _down_reuse_dense_kernel(hc_i, hidden_i, lowrank_i, rows, _eps_f32_lit(eps), pending, has_inject)(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(n_total * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    idx = 0
    small = outs[idx].reshape((*lead, lowrank_i))
    idx += 1
    inject_out = outs[idx].reshape((*lead, hc_i)) if has_inject else None
    if has_inject:
        idx += 1
    inv_rms = outs[idx].reshape((*lead, hc_i))
    idx += 1
    stream_out = outs[idx].reshape(hyper.shape) if pending else hyper
    return small, inject_out, inv_rms, stream_out


def hc_decode_down_reuse_q8(
    hyper: mx.array,
    norm_w: mx.array,
    w1_q: mx.array,
    w1_s: mx.array,
    w1_b: mx.array,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float = 1e-6,
    has_inject: bool = True,
    pending_block_out: Optional[mx.array] = None,
    pending_inject: Optional[mx.array] = None,
) -> tuple[mx.array, Optional[mx.array], mx.array, mx.array]:
    """Weight-stationary multi-row 8b/g64 HC down (+inject) + norm (``ROWS = 1..16``).

    Reads ``(w1_q, w1_s, w1_b)`` once per threadgroup with 1-group register
    prefetch and deferred device stores (``TG = hc * 32 <= 256``, Apple7-safe).
    Returns ``(small [..., lowrank], inject [..., hc] or None, inv_rms [..., hc], stream [..., hc*D])``.
    """
    if (pending_block_out is None) != (pending_inject is None):
        raise ValueError("pending_block_out and pending_inject must both be set or both be None")
    hc_i, hidden_i, lowrank_i = int(hc), int(hidden), int(lowrank)
    if hc_i not in _REUSE_SUPPORTED_HC or hidden_i <= 0 or (hidden_i % _REUSE_GROUP_SIZE) != 0 or lowrank_i <= 0:
        raise ValueError(f"unsupported hc_decode_down_reuse_q8 geometry: hc={hc_i}, hidden={hidden_i}, lowrank={lowrank_i}")
    hcd = hc_i * hidden_i
    lead = tuple(int(d) for d in hyper.shape[:-1])
    rows = 1
    for d in lead:
        rows *= d
    dtype = hyper.dtype
    if not (1 <= rows <= MAX_REUSE_ROWS) or not hc_decode_supported(hc_i, hidden_i, dtype):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise ValueError(f"unsupported rows={rows} or device/dtype={dtype}")
    if int(hyper.shape[-1]) != hcd or w1_s.dtype != dtype or w1_b.dtype != dtype or w1_q.dtype != mx.uint32:
        raise ValueError("input/pack shape or dtype mismatch in hc_decode_down_reuse_q8")
    n_total = lowrank_i + (hc_i if has_inject else 0)
    if tuple(int(d) for d in w1_q.shape) != (n_total, hcd // 4):
        raise ValueError(f"w1_q must have shape ({n_total}, {hcd // 4}), got {tuple(w1_q.shape)}")
    ng = hcd // _REUSE_GROUP_SIZE
    if tuple(int(d) for d in w1_s.shape) != (n_total, ng) or tuple(int(d) for d in w1_b.shape) != (n_total, ng):
        raise ValueError(f"w1_s/w1_b must have shape ({n_total}, {ng})")

    pending = pending_block_out is not None
    gamma = (norm_w if norm_w.dtype == dtype else norm_w.astype(dtype)).reshape((hcd,))
    x_2d = hyper.reshape((rows, hcd))
    inputs = [x_2d, gamma, w1_q, w1_s, w1_b]
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        inputs.append(pending_block_out.reshape((rows, hidden_i)))
        inputs.append(pending_inject.reshape((rows, hc_i)))
    out_shapes: list[tuple[int, int]] = [(rows, lowrank_i)]
    out_dtypes: list[mx.Dtype] = [dtype]
    if has_inject:
        out_shapes.append((rows, hc_i))
        out_dtypes.append(dtype)
    out_shapes.append((rows, hc_i))
    out_dtypes.append(mx.float32)
    if pending:
        out_shapes.append((rows, hcd))
        out_dtypes.append(dtype)

    threads = min(hc_i * 32, 512)
    _ROUTE_COUNTERS["down_reuse_q8"] += 1
    outs = _down_reuse_q8_kernel(hc_i, hidden_i, lowrank_i, rows, _eps_f32_lit(eps), pending, has_inject)(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(n_total * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    idx = 0
    small = outs[idx].reshape((*lead, lowrank_i))
    idx += 1
    inject_out = outs[idx].reshape((*lead, hc_i)) if has_inject else None
    if has_inject:
        idx += 1
    inv_rms = outs[idx].reshape((*lead, hc_i))
    idx += 1
    stream_out = outs[idx].reshape(hyper.shape) if pending else hyper
    return small, inject_out, inv_rms, stream_out


def hc_down_reuse_dram_savings(
    *,
    rows: int,
    n_modules: int = 81,
    hc: int = 4,
    hidden: int = 2048,
    lowrank: int = 256,
    bits: int = 16,
    group_size: int = _REUSE_GROUP_SIZE,
) -> dict[str, int | float]:
    """Pure-arithmetic DRAM weight-read comparison (per-row vs multi-pass vs 1-pass reuse)."""
    r = max(1, int(rows))
    k = int(hc) * int(hidden)
    n_out = int(lowrank) + int(hc)
    if int(bits) == 16:
        bytes_once = n_modules * n_out * k * 2
    else:
        bytes_once = n_modules * n_out * ((k * int(bits)) // 8 + (k // int(group_size)) * 4)
    naive_per_row = bytes_once * r
    legacy_passes = (r + 4) // 5
    legacy_multipass = bytes_once * legacy_passes
    return {
        "rows": r,
        "bytes_single_pass": bytes_once,
        "bytes_legacy_multipass": legacy_multipass,
        "bytes_naive_per_row": naive_per_row,
        "saved_vs_multipass": legacy_multipass - bytes_once,
        "saved_vs_per_row": naive_per_row - bytes_once,
        "legacy_passes": legacy_passes,
        "reduction_vs_per_row_x": float(r),
    }
