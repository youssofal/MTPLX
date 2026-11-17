"""4-bit weight products at prefill width with 8-bit activation operands.

The dial's Speed position (``mtplx.precision``): on GPUs with tensor units an
8-bit integer product runs at about twice the 16-bit rate, and a prompt chunk's
wide products are bound by that rate, not by bytes. This module computes
``x @ dequantize(w).T`` for 4-bit affine weights with the activations rounded to
8 bits, one scale per row per weight group:

    x[m, k]  ~  a[m, g] * xq[m, k]           xq in [-127, 127], a = max|x| / 127
    w[n, k]  =  s[n, g] * q[n, k] + b[n, g]  q in [0, 15]  (the pack's codes)
            =   s[n, g] * (q - 8) + (8 s + b)[n, g]

    y[m, n]  ~  sum_g a[m, g] * ( s[n, g] * sum_k xq (q - 8) + (8 s + b)[n, g] * sum_k xq )

The inner sums are int8 x int8 products into 32-bit integers on the tensor
units, one weight group (32 or 64 columns of k) at a time; each group's integer
tile is scaled and added into a float accumulator in registers; the output is
written once in the activation dtype. The weights are read as the pack stores
them (eight 4-bit codes to a 32-bit word) and widened to int8 in threadgroup
memory, so nothing about the pack changes.

Lossy (the activations lose precision), so it is never on by default: it runs
only where the resolved precision has ``operand_bits == 8``. Two kernels:
``_quantize_kernel`` (one simdgroup per row and group: the absolute maximum,
the rounding, the integer sum) and ``_product_kernel`` (64 x 64 output tiles,
four simdgroups, each two 16 x 32 tensor-op fragments).
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

ENV = "MTPLX_OPERAND8"
#: Forwards narrower than this keep the 16-bit product (decode and verify widths
#: are bound by bytes, where 8-bit operands buy nothing).
MIN_ROWS = 64
_TILE = 64
_SUPPORTED_GROUPS = (32, 64)

_STATS: dict[str, int] = {"calls": 0, "declined": 0}

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Lane -> (column, row) of its elements in a 16 x 16 tensor-op fragment.
inline short2 operand8_coord(ushort lane) {
  short quad = short(lane >> 2);
  short row = ((quad & 4) | ((short(lane) >> 1) & 3));
  short col = ((quad & 2) | (short(lane) & 1)) * 4;
  return short2{col, row};
}
"""

# Inputs: x [M, K] (InT), K (int). Outputs: xq [M, K] int8, xs [M, K/G] float,
# xsum [M, K/G] int32. Grid (32, K/G, M), threadgroup (32, 1, 1).
_QUANTIZE_SOURCE = r"""
    constexpr int PER_LANE = G / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.y;
    const uint m = threadgroup_position_in_grid.z;
    const int k_dim = int(K);
    const int groups = k_dim / G;
    const device InT* row = x + (size_t)m * k_dim + g * G;
    float v[PER_LANE];
    float amax = 0.0f;
    for (int i = 0; i < PER_LANE; ++i) {
      v[i] = float(row[lane + i * 32]);
      amax = metal::max(amax, metal::fabs(v[i]));
    }
    amax = simd_max(amax);
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = 1.0f / scale;
    int total = 0;
    device int8_t* out = xq + (size_t)m * k_dim + g * G;
    for (int i = 0; i < PER_LANE; ++i) {
      int q = int(metal::rint(v[i] * inv));
      q = metal::clamp(q, -127, 127);
      out[lane + i * 32] = int8_t(q);
      total += q;
    }
    total = simd_sum(total);
    if (lane == 0) {
      xs[(size_t)m * groups + g] = scale;
      xsum[(size_t)m * groups + g] = total;
    }
"""

# Inputs: xq [M, K] int8, xs [M, K/G] float, xsum [M, K/G] int32,
# w [N, K/8] uint32 (4-bit codes), scales/biases [N, K/G], M, K, N (int).
# Output: y [M, N] OutT. Grid (128 * N/64, ceil(M/64), 1), threadgroup (128,1,1).
_PRODUCT_SOURCE = r"""
    constexpr int TILE = 64;
    constexpr int KSTEPS = G / 16;
    constexpr int WORDS = G / 8;              // 32-bit words of codes per row and group
    const uint tid = thread_position_in_threadgroup.x;   // 0..127
    const uint sg = tid >> 5;
    const ushort lane = ushort(tid & 31);
    const int sg_m = int(sg >> 1);            // 0..1: rows sg_m*32 ..
    const int sg_n = int(sg & 1);             // 0..1: cols sg_n*32 ..
    const int n0 = int(threadgroup_position_in_grid.x) * TILE;
    const int m0 = int(threadgroup_position_in_grid.y) * TILE;
    const int m_dim = int(M);
    const int k_dim = int(K);
    const int n_dim = int(N);
    const int groups = k_dim / G;
    const short2 sc = operand8_coord(lane);

    threadgroup int8_t tg_a[TILE * G];
    threadgroup int8_t tg_b[TILE * G];
    threadgroup float tg_as[TILE];
    threadgroup float tg_asum[TILE];
    threadgroup float tg_s[TILE];
    threadgroup float tg_sb[TILE];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
    auto ct_a = mm.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = mm.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_c0 = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto ct_c1 = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    float acc0[16];
    float acc1[16];
    for (int e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

    for (int g = 0; g < groups; ++g) {
      // Activation tile: TILE rows x G int8, 16 bytes a thread a pass.
      for (int p = int(tid); p < TILE * G / 16; p += 128) {
        const int r = p / (G / 16);
        const int c = (p % (G / 16)) * 16;
        uint4 v = uint4(0);
        if (m0 + r < m_dim) {
          v = *reinterpret_cast<const device uint4*>(xq + (size_t)(m0 + r) * k_dim + g * G + c);
        }
        *reinterpret_cast<threadgroup uint4*>(tg_a + r * G + c) = v;
      }
      // Weight tile: TILE rows x WORDS words of eight codes, widened to q - 8.
      for (int p = int(tid); p < TILE * WORDS; p += 128) {
        const int r = p / WORDS;
        const int wd = p % WORDS;
        const uint word = w[(size_t)(n0 + r) * (k_dim / 8) + g * WORDS + wd];
        threadgroup int8_t* dst = tg_b + r * G + wd * 8;
        for (int i = 0; i < 8; ++i) {
          dst[i] = int8_t(int((word >> (4 * i)) & 0xFu) - 8);
        }
      }
      if (tid < TILE) {
        const int n = n0 + int(tid);
        const float s = float(scales[(size_t)n * groups + g]);
        tg_s[tid] = s;
        tg_sb[tid] = 8.0f * s + float(biases[(size_t)n * groups + g]);
      } else {
        const int r = int(tid) - TILE;
        const int m = m0 + r;
        tg_as[r] = m < m_dim ? xs[(size_t)m * groups + g] : 0.0f;
        tg_asum[r] = m < m_dim ? float(xsum[(size_t)m * groups + g]) : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (short e = 0; e < 16; ++e) { ct_c0[e] = 0; ct_c1[e] = 0; }
      for (int kk = 0; kk < KSTEPS; ++kk) {
        // A lane's four elements of a fragment row are four adjacent bytes.
        for (short hh = 0; hh < 2; ++hh)
          for (short i = 0; i < 2; ++i) {
            const char4 v = *reinterpret_cast<const threadgroup char4*>(
                tg_b + (sg_n * 32 + hh * 16 + sc.y + i * 8) * G + kk * 16 + sc.x);
            for (short j = 0; j < 4; ++j) ct_b[hh * 8 + i * 4 + j] = int8_t(v[j]);
          }
        for (short i = 0; i < 2; ++i) {
          const char4 v = *reinterpret_cast<const threadgroup char4*>(
              tg_a + (sg_m * 32 + sc.y + i * 8) * G + kk * 16 + sc.x);
          for (short j = 0; j < 4; ++j) ct_a[i * 4 + j] = int8_t(v[j]);
        }
        mm.run(ct_a, ct_b, ct_c0);
        for (short i = 0; i < 2; ++i) {
          const char4 v = *reinterpret_cast<const threadgroup char4*>(
              tg_a + (sg_m * 32 + 16 + sc.y + i * 8) * G + kk * 16 + sc.x);
          for (short j = 0; j < 4; ++j) ct_a[i * 4 + j] = int8_t(v[j]);
        }
        mm.run(ct_a, ct_b, ct_c1);
      }
      for (short hh = 0; hh < 2; ++hh)
        for (short i = 0; i < 2; ++i)
          for (short j = 0; j < 4; ++j) {
            const int e = hh * 8 + i * 4 + j;
            const int col = sg_n * 32 + hh * 16 + sc.x + j;
            const int r0 = sg_m * 32 + sc.y + i * 8;
            const int r1 = r0 + 16;
            acc0[e] += tg_as[r0] * (tg_s[col] * float(ct_c0[e]) + tg_sb[col] * tg_asum[r0]);
            acc1[e] += tg_as[r1] * (tg_s[col] * float(ct_c1[e]) + tg_sb[col] * tg_asum[r1]);
          }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short hh = 0; hh < 2; ++hh)
      for (short i = 0; i < 2; ++i)
        for (short j = 0; j < 4; ++j) {
          const int e = hh * 8 + i * 4 + j;
          const int col = n0 + sg_n * 32 + hh * 16 + sc.x + j;
          const int r0 = m0 + sg_m * 32 + sc.y + i * 8;
          const int r1 = r0 + 16;
          if (r0 < m_dim) y[(size_t)r0 * n_dim + col] = OutT(acc0[e]);
          if (r1 < m_dim) y[(size_t)r1 * n_dim + col] = OutT(acc1[e]);
        }
"""


def stats() -> dict[str, int]:
    return dict(_STATS)


def switched_on() -> bool:
    """The kill switch alone (default on: the dial decides whether it is used)."""

    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def available() -> bool:
    """Tensor units on this GPU and the switch not off."""

    if not switched_on():
        return False
    try:
        from mtplx.nax_detect import nax_available

        return bool(nax_available()) and mx.metal.is_available()
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize=None)
def _quantize_kernel(group: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_operand8_quantize_g{group}",
        input_names=["x", "K"],
        output_names=["xq", "xs", "xsum"],
        header=_HEADER,
        source=_QUANTIZE_SOURCE,
    )


@lru_cache(maxsize=None)
def _product_kernel(group: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_operand8_qmm_g{group}",
        input_names=["xq", "xs", "xsum", "w", "scales", "biases", "M", "K", "N"],
        output_names=["y"],
        header=_HEADER,
        source=_PRODUCT_SOURCE,
    )


def quantize_rows(x: mx.array, group: int):
    """``(xq, xs, xsum)``: ``x`` ``[M, K]`` rounded to int8 with one scale per
    row and ``group`` columns, and each group's integer sum."""

    rows, k_dim = (int(d) for d in x.shape)
    groups = k_dim // group
    return _quantize_kernel(group)(
        inputs=[x, k_dim],
        template=[("InT", x.dtype), ("G", group)],
        grid=(32, groups, rows),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, k_dim), (rows, groups), (rows, groups)],
        output_dtypes=[mx.int8, mx.float32, mx.int32],
    )


def product(xq, xs, xsum, w, scales, biases, *, group: int, out_dtype) -> mx.array:
    rows, k_dim = (int(d) for d in xq.shape)
    n_dim = int(w.shape[0])
    tiles_m = (rows + _TILE - 1) // _TILE
    (y,) = _product_kernel(group)(
        inputs=[xq, xs, xsum, w, scales, biases, rows, k_dim, n_dim],
        template=[("OutT", out_dtype), ("G", group)],
        grid=(128 * (n_dim // _TILE), tiles_m, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, n_dim)],
        output_dtypes=[out_dtype],
    )
    return y


def applies(x, w, scales, biases, *, group_size, bits, mode="affine") -> bool:
    """Metadata only: the layouts this kernel is written for."""

    if bits != 4 or mode != "affine" or biases is None or group_size not in _SUPPORTED_GROUPS:
        return False
    if x.dtype not in (mx.bfloat16, mx.float16) or w.dtype != mx.uint32 or w.ndim != 2:
        return False
    k_dim = int(x.shape[-1])
    n_dim = int(w.shape[0])
    if k_dim % 64 or n_dim % _TILE or int(w.shape[1]) * 8 != k_dim:
        return False
    rows = int(x.size) // max(k_dim, 1)
    return rows >= MIN_ROWS


def quantized_matmul(x, w, scales, biases, *, group_size: int, bits: int = 4) -> mx.array:
    """``mx.quantized_matmul(x, w, scales, biases, transpose=True, ...)`` with
    8-bit activation operands, for inputs :func:`applies` accepts."""

    k_dim = int(x.shape[-1])
    flat = x.reshape(-1, k_dim)
    xq, xs, xsum = quantize_rows(flat, group_size)
    y = product(xq, xs, xsum, w, scales, biases, group=group_size, out_dtype=x.dtype)
    _STATS["calls"] += 1
    return y.reshape(*x.shape[:-1], int(w.shape[0]))


def reference(x, w, scales, biases, *, group_size: int) -> mx.array:
    """What the kernels compute, in float32 MLX ops (for tests and the probe)."""

    k_dim = int(x.shape[-1])
    flat = x.reshape(-1, k_dim).astype(mx.float32)
    rows = int(flat.shape[0])
    grouped = flat.reshape(rows, -1, group_size)
    amax = mx.abs(grouped).max(axis=-1, keepdims=True)
    scale = mx.where(amax > 0, amax / 127.0, 1.0)
    xq = mx.clip(mx.round(grouped * (1.0 / scale)), -127, 127)
    deq_x = (xq * scale).reshape(rows, k_dim)
    deq_w = mx.dequantize(w, scales, biases, group_size=group_size, bits=4).astype(mx.float32)
    return (deq_x @ deq_w.T).astype(x.dtype).reshape(*x.shape[:-1], int(w.shape[0]))


__all__ = ["ENV", "MIN_ROWS", "applies", "available", "quantized_matmul", "reference", "stats"]
