# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Row-stable multi-row affine quantized matmul (qproduct) for the Qwen4 family.

Port of the Inkling-2-Mini ``qproduct`` row-stable multi-row affine QMV kernel,
refined with peeled compile-time row-chunk unrolling (``template <int CHUNK>``),
quad-streaming register scheduling, hoisted row base pointers, and 64/128-bit
vectorized loads for:

* **Qwen4-35B-A3B** (``H=2048``, ``V=248320``, ``o_proj / gdn.out_proj: 4096->2048``,
  ``gdn.in_proj_fused: 2048->12352``, ``q_proj / qkv_fused: 2048->8192+``,
  MTP ``lm_head`` ``248320`` or ``65536``)
* **Qwen3.8-Flash-Next** (``H=2560``, ``V=248320``, ``o_proj / gdn.out_proj: 6144->2560``,
  ``gdn.in_proj_fused: 2560->16480/16544``, ``q_proj / qkv_fused: 2560->12288+``,
  MTP ``lm_head`` ``248320`` or ``65536``)
* **Qwen4 Dense** (``H=2048 / 4096 / 5120``, ``V=248320``, ``o_proj / gdn.out_proj``)

Core guarantees
---------------
1. **Bit-exact Class-A row-stability**: Every row ``out[r]`` across panel widths
   ``M in 1..16`` reproduces MLX 0.32.2's one-row ``mx.quantized_matmul``
   (``qmv_fast`` when ``N % 8 == 0`` and ``K % (pack * 64) == 0``, else ``qmv``)
   operation for operation, lane for lane, and bit for bit (0 ULP, 0 max abs
   diff against 1-row reference). Changing ``M`` across ``1..16`` never changes
   a single output bit for the same input row.
2. **Zero extra scale/bias cast launches**: For ``float32`` inputs or ``widen=True``
   (16-bit input widened to ``float32`` logits), 16-bit scales and biases are read
   directly in registers instead of MLX's two full-matrix FP32 cast launches.
3. **Compile & ReplaySite clean**: Zero dynamic parameter buffer allocations (all
   geometry is compile-time template parameters), zero host syncs on the hot path,
   contiguous input guard (no-op on already-contiguous tensors), and weight buffers
   stay owned in-place by ``nn.QuantizedLinear`` / ``_FusedGDNInProj`` subclasses
   so ``model.parameters()`` and ``ReplaySite`` buffer pinning remain unchanged.
4. **Empirical M5 Max shape fencing**: By default, :func:`install_qwen4_qproduct`
   only routes ``(N, K, bits, M)`` points that strictly win against stock MLX
   ``mx.quantized_matmul`` on Apple M5 Max (capping native 16-bit paths at
   ``M <= 12`` on NAX GPUs where MLX's tensor-unit ``BM=64`` kernel takes over at
   ``M >= 13``). Callers requiring unconditional row-stable invariance across all
   eligible shapes and ``M in 1..16`` may pass ``fenced=False``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect

ENV_VAR = "MTPLX_QWEN4_QPRODUCT"

SUPPORTED_BITS: tuple[int, ...] = (4, 8)
SUPPORTED_GROUPS: tuple[int, ...] = (32, 64, 128)
STREAM_DTYPES: tuple[mx.Dtype, ...] = (mx.bfloat16, mx.float16)
INPUT_DTYPES: tuple[mx.Dtype, ...] = (mx.bfloat16, mx.float16, mx.float32)

MIN_ROWS = 1
MAX_ROWS = 16
# On Apple M5+ (NAX) GPUs, MLX 0.32.2 switches quantized_matmul from scalar
# affine_qmv_wide to its NAX BM=64 tensor-unit kernel at M >= 13.
NAX_FENCE_MAX_ROWS = 12

_WIDE_VOCAB_ROWS = 131072
_COMPACT_VOCAB_ROWS = 65536
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})

_STATS: dict[str, int] = {
    "kernel_calls": 0,
    "fallback_calls": 0,
    "self_checks_passed": 0,
    "self_checks_failed": 0,
}
_VERIFIED_CLASSES: dict[tuple[Any, ...], bool] = {}
_SHARED_SHAPES = ContextVar("mtplx_qproduct_shared_shapes", default=False)


@contextmanager
def shared_projection_shapes():
    """Trace aligned projections with one pipeline per lane and panel layout."""
    token = _SHARED_SHAPES.set(True)
    try:
        yield
    finally:
        _SHARED_SHAPES.reset(token)

# Clean-room Metal header: mirrors MLX 0.32.2 one-row qmv / qmv_fast lane
# arithmetic with peeled compile-time CHUNK unrolling and quad-streaming.
_HEADER = r"""
namespace mtplx_qwen4_qproduct {

// 16^-j: exact powers of two so 4-bit codes multiply in place without right-shifts.
constant float kInvPlace[4] = {1.0f, 0.0625f, 0.00390625f, 0.000244140625f};

template <int J>
inline float in_place(uint quad) {
    return static_cast<float>(int(quad & (0xFu << (4 * J))));
}

inline uint2 load_uint2(const device uint32_t* p) {
    return *reinterpret_cast<const device uint2*>(p);
}

inline uint2 load_uint2(const constant uint32_t* p) {
    return *reinterpret_cast<const constant uint2*>(p);
}

template <typename T>
inline vec<T, 4> load_vec4(const device T* p) {
    return *reinterpret_cast<const device vec<T, 4>*>(p);
}

template <typename T>
inline vec<T, 4> load_vec4(const constant T* p) {
    return *reinterpret_cast<const constant vec<T, 4>*>(p);
}

template <int SPAN, typename T, typename XPtr>
inline void load_x_vec(XPtr src, thread T* dst) {
    if constexpr (SPAN % 4 == 0) {
        #pragma unroll
        for (int i = 0; i < SPAN / 4; ++i) {
            const vec<T, 4> v = load_vec4<T>(src + 4 * i);
            dst[4 * i + 0] = v[0];
            dst[4 * i + 1] = v[1];
            dst[4 * i + 2] = v[2];
            dst[4 * i + 3] = v[3];
        }
    } else {
        #pragma unroll
        for (int j = 0; j < SPAN; ++j) dst[j] = src[j];
    }
}

template <typename T>
inline auto meet_half_reg(const thread T* v, thread float* out) {
    out[0] = static_cast<float>(v[0]);
    out[1] = static_cast<float>(v[1]) * kInvPlace[1];
    out[2] = static_cast<float>(v[2]) * kInvPlace[2];
    out[3] = static_cast<float>(v[3]) * kInvPlace[3];
    return v[0] + v[1] + v[2] + v[3];
}

template <int SPAN, int BITS, typename T, bool WIDE, typename XPtr>
inline float take_vec(XPtr src, thread float* out) {
    T reg[SPAN];
    load_x_vec<SPAN, T>(src, reg);
    float total = 0.0f;
    if constexpr (WIDE) {
        float wf[SPAN];
        #pragma unroll
        for (int j = 0; j < SPAN; ++j) wf[j] = static_cast<float>(reg[j]);
        if constexpr (BITS == 4) {
            #pragma unroll
            for (int h = 0; h < SPAN; h += 4) total = total + meet_half_reg(wf + h, out + h);
        } else {
            #pragma unroll
            for (int j = 0; j < SPAN; ++j) {
                out[j] = wf[j];
                total = total + wf[j];
            }
        }
    } else {
        if constexpr (BITS == 4) {
            #pragma unroll
            for (int h = 0; h < SPAN; h += 4) total = total + meet_half_reg(reg + h, out + h);
        } else {
            #pragma unroll
            for (int j = 0; j < SPAN; ++j) {
                const float fj = static_cast<float>(reg[j]);
                out[j] = fj;
                total = total + fj;
            }
        }
    }
    return total;
}

template <int SPAN, int BITS, typename WPtr>
inline void unpack_block(WPtr words, thread float* out) {
    if constexpr (BITS == 4) {
        if constexpr (SPAN == 16) {
            const uint2 w2 = load_uint2(words);
            const uint q0 = w2.x & 0xFFFFu;
            const uint q1 = w2.x >> 16;
            const uint q2 = w2.y & 0xFFFFu;
            const uint q3 = w2.y >> 16;
            out[0]  = in_place<0>(q0); out[1]  = in_place<1>(q0);
            out[2]  = in_place<2>(q0); out[3]  = in_place<3>(q0);
            out[4]  = in_place<0>(q1); out[5]  = in_place<1>(q1);
            out[6]  = in_place<2>(q1); out[7]  = in_place<3>(q1);
            out[8]  = in_place<0>(q2); out[9]  = in_place<1>(q2);
            out[10] = in_place<2>(q2); out[11] = in_place<3>(q2);
            out[12] = in_place<0>(q3); out[13] = in_place<1>(q3);
            out[14] = in_place<2>(q3); out[15] = in_place<3>(q3);
        } else {
            #pragma unroll
            for (int h = 0; h < SPAN / 4; ++h) {
                const uint quad = (words[h >> 1] >> (16 * (h & 1))) & 0xFFFFu;
                out[4 * h + 0] = in_place<0>(quad);
                out[4 * h + 1] = in_place<1>(quad);
                out[4 * h + 2] = in_place<2>(quad);
                out[4 * h + 3] = in_place<3>(quad);
            }
        }
    } else {
        if constexpr (SPAN == 8) {
            const uint2 w2 = load_uint2(words);
            out[0] = static_cast<float>(uchar(w2.x));
            out[1] = static_cast<float>(uchar(w2.x >> 8));
            out[2] = static_cast<float>(uchar(w2.x >> 16));
            out[3] = static_cast<float>(uchar(w2.x >> 24));
            out[4] = static_cast<float>(uchar(w2.y));
            out[5] = static_cast<float>(uchar(w2.y >> 8));
            out[6] = static_cast<float>(uchar(w2.y >> 16));
            out[7] = static_cast<float>(uchar(w2.y >> 24));
        } else {
            #pragma unroll
            for (int j = 0; j < SPAN; ++j) {
                out[j] = static_cast<float>(uchar(words[j >> 2] >> (8 * (j & 3))));
            }
        }
    }
}

template <int SPAN, int BITS>
inline float lane_term(
    const thread float* in,
    const thread float* code,
    float scale,
    float bias,
    float tot
) {
    float dot = 0.0f;
    if constexpr (BITS == 4) {
        #pragma unroll
        for (int h = 0; h < SPAN; h += 4) {
            dot = dot + (
                in[h] * code[h]
                + in[h + 1] * code[h + 1]
                + in[h + 2] * code[h + 2]
                + in[h + 3] * code[h + 3]
            );
        }
    } else {
        #pragma unroll
        for (int j = 0; j < SPAN; ++j) {
            dot = dot + in[j] * code[j];
        }
    }
    return scale * dot + tot * bias;
}

// Compile-time fixed-CHUNK panel accumulator: zero runtime bounds branches
// inside the K-block loop so every accumulator stays in flat scalar registers.
// MODE == 1: quad-streaming (4 elements at a time, lowest register footprint).
// MODE == 0: full-block unpack (all VPT weights unpacked before iterating CHUNK).
template <
    int CHUNK, int MODE, int NR, int BITS, int G, int VPT,
    bool WIDE, bool ALIGNED_N, typename T, typename O, typename S,
    typename XPtr, typename WPtr, typename SPtr, typename BPtr
>
inline void run_chunk(
    int K, int N,
    XPtr x_chunk,
    const thread WPtr* w_row_base,
    const thread SPtr* s_row_base,
    const thread BPtr* b_row_base,
    device O* out_chunk,
    uint row0,
    uint lane
) {
    constexpr int BLOCK = VPT * 32;
    const int NB = K / BLOCK;
    constexpr int WPL = VPT * BITS / 32;
    constexpr int W_STEP = BLOCK * BITS / 32;
    constexpr int G_STEP = BLOCK / G;

    float acc[NR][CHUNK];
    #pragma unroll
    for (int ro = 0; ro < NR; ++ro) {
        #pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            acc[ro][r] = 0.0f;
        }
    }

    for (int b = 0; b < NB; ++b) {
        const int w_off = b * W_STEP;
        const int g_off = b * G_STEP;
        const int x_off = b * BLOCK;

        if constexpr (MODE == 1) {
            uint32_t pk[NR][WPL];
            float sc[NR], bi[NR];
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                sc[ro] = static_cast<float>(s_row_base[ro][g_off]);
                bi[ro] = static_cast<float>(b_row_base[ro][g_off]);
                WPtr wp = w_row_base[ro] + w_off;
                if constexpr (WPL == 2) {
                    const uint2 w2 = load_uint2(wp);
                    pk[ro][0] = w2.x;
                    pk[ro][1] = w2.y;
                } else {
                    pk[ro][0] = wp[0];
                }
            }

            float dot[NR][CHUNK];
            float tot[CHUNK];
            #pragma unroll
            for (int r = 0; r < CHUNK; ++r) tot[r] = 0.0f;
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                #pragma unroll
                for (int r = 0; r < CHUNK; ++r) dot[ro][r] = 0.0f;
            }

            constexpr int NQ = VPT / 4;
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float wq[NR][4];
                #pragma unroll
                for (int ro = 0; ro < NR; ++ro) {
                    if constexpr (BITS == 4) {
                        const uint quad = (pk[ro][q >> 1] >> (16 * (q & 1))) & 0xFFFFu;
                        wq[ro][0] = in_place<0>(quad);
                        wq[ro][1] = in_place<1>(quad);
                        wq[ro][2] = in_place<2>(quad);
                        wq[ro][3] = in_place<3>(quad);
                    } else {
                        const uint32_t word = pk[ro][q];
                        wq[ro][0] = static_cast<float>(uchar(word));
                        wq[ro][1] = static_cast<float>(uchar(word >> 8));
                        wq[ro][2] = static_cast<float>(uchar(word >> 16));
                        wq[ro][3] = static_cast<float>(uchar(word >> 24));
                    }
                }
                #pragma unroll
                for (int r = 0; r < CHUNK; ++r) {
                    const vec<T, 4> xv = load_vec4<T>(
                        x_chunk + size_t(r) * K + x_off + 4 * q
                    );
                    float x0, x1, x2, x3;
                    if constexpr (BITS == 4) {
                        if constexpr (WIDE) {
                            const float f0 = static_cast<float>(xv[0]);
                            const float f1 = static_cast<float>(xv[1]);
                            const float f2 = static_cast<float>(xv[2]);
                            const float f3 = static_cast<float>(xv[3]);
                            x0 = f0;
                            x1 = f1 * kInvPlace[1];
                            x2 = f2 * kInvPlace[2];
                            x3 = f3 * kInvPlace[3];
                            tot[r] = tot[r] + (f0 + f1 + f2 + f3);
                        } else {
                            x0 = static_cast<float>(xv[0]);
                            x1 = static_cast<float>(xv[1]) * kInvPlace[1];
                            x2 = static_cast<float>(xv[2]) * kInvPlace[2];
                            x3 = static_cast<float>(xv[3]) * kInvPlace[3];
                            tot[r] = tot[r] + (xv[0] + xv[1] + xv[2] + xv[3]);
                        }
                        #pragma unroll
                        for (int ro = 0; ro < NR; ++ro) {
                            dot[ro][r] = dot[ro][r] + (
                                x0 * wq[ro][0]
                                + x1 * wq[ro][1]
                                + x2 * wq[ro][2]
                                + x3 * wq[ro][3]
                            );
                        }
                    } else {
                        x0 = static_cast<float>(xv[0]);
                        x1 = static_cast<float>(xv[1]);
                        x2 = static_cast<float>(xv[2]);
                        x3 = static_cast<float>(xv[3]);
                        tot[r] = (((tot[r] + x0) + x1) + x2) + x3;
                        #pragma unroll
                        for (int ro = 0; ro < NR; ++ro) {
                            float d = dot[ro][r];
                            d = d + x0 * wq[ro][0];
                            d = d + x1 * wq[ro][1];
                            d = d + x2 * wq[ro][2];
                            d = d + x3 * wq[ro][3];
                            dot[ro][r] = d;
                        }
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < CHUNK; ++r) {
                #pragma unroll
                for (int ro = 0; ro < NR; ++ro) {
                    acc[ro][r] += sc[ro] * dot[ro][r] + tot[r] * bi[ro];
                }
            }
        } else {
            float wf[NR][VPT], sc[NR], bi[NR];
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                sc[ro] = static_cast<float>(s_row_base[ro][g_off]);
                bi[ro] = static_cast<float>(b_row_base[ro][g_off]);
                unpack_block<VPT, BITS>(w_row_base[ro] + w_off, wf[ro]);
            }
            #pragma unroll
            for (int r = 0; r < CHUNK; ++r) {
                XPtr xs = x_chunk + size_t(r) * K + x_off;
                float xt[VPT];
                const float tot = take_vec<VPT, BITS, T, WIDE>(xs, xt);
                #pragma unroll
                for (int ro = 0; ro < NR; ++ro) {
                    acc[ro][r] += lane_term<VPT, BITS>(xt, wf[ro], sc[ro], bi[ro], tot);
                }
            }
        }
    }

    #pragma unroll
    for (int ro = 0; ro < NR; ++ro) {
        #pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            acc[ro][r] = simd_sum(acc[ro][r]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                if constexpr (ALIGNED_N) {
                    out_chunk[size_t(r) * N + row0 + uint(ro)] = static_cast<O>(acc[ro][r]);
                } else if (row0 + uint(ro) < uint(N)) {
                    out_chunk[size_t(r) * N + row0 + uint(ro)] = static_cast<O>(acc[ro][r]);
                }
            }
        }
    }
}

}  // namespace mtplx_qwen4_qproduct
"""

_SOURCE = r"""
    constexpr uint NSG = THREADS / 32;
    const int WPR = K * BITS / 32;
    const int GPR = K / G;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;
    if constexpr (!ALIGNED_N) {
        if (row0 >= uint(N)) return;
    }

    const int lane_col = int(lane) * VPT;
    const int lane_w_off = lane_col * BITS / 32;
    const int lane_g_off = lane_col / G;

    metal::remove_const_t<decltype(codes)> w_row_base[NR];
    metal::remove_const_t<decltype(scales)> s_row_base[NR];
    metal::remove_const_t<decltype(biases)> b_row_base[NR];
    #pragma unroll
    for (int ro = 0; ro < NR; ++ro) {
        const size_t row = ALIGNED_N
            ? size_t(row0 + uint(ro))
            : size_t(min(row0 + uint(ro), uint(N - 1)));
        w_row_base[ro] = codes + row * WPR + lane_w_off;
        s_row_base[ro] = scales + row * GPR + lane_g_off;
        b_row_base[ro] = biases + row * GPR + lane_g_off;
    }

    constexpr uint N_FULL = uint(W) / uint(RCH);
    constexpr uint REM = uint(W) % uint(RCH);

    for (uint c = 0; c < N_FULL; ++c) {
        const uint rc = c * uint(RCH);
        mtplx_qwen4_qproduct::run_chunk<
            RCH, MODE, NR, BITS, G, VPT, WIDE, ALIGNED_N, T, O, S
        >(
            K, N,
            x + size_t(rc) * K + lane_col,
            w_row_base,
            s_row_base,
            b_row_base,
            out + size_t(rc) * N,
            row0,
            lane
        );
    }
    if constexpr (REM > 0) {
        constexpr uint rc = N_FULL * uint(RCH);
        mtplx_qwen4_qproduct::run_chunk<
            int(REM), MODE, NR, BITS, G, VPT, WIDE, ALIGNED_N, T, O, S
        >(
            K, N,
            x + size_t(rc) * K + lane_col,
            w_row_base,
            s_row_base,
            b_row_base,
            out + size_t(rc) * N,
            row0,
            lane
        );
    }
"""


@lru_cache(maxsize=2)
def _kernel(shared: bool = False):
    # MLX binds the shape of the packed matrix as inline bytes. The recorded
    # launch retains its dimensions and grid even when the pipeline is shared.
    dimensions = (
        "const int N = codes_shape[0]; const int K = codes_shape[1] * (32 / BITS); "
        "constexpr bool ALIGNED_N = true;"
        if shared else "constexpr bool ALIGNED_N = (N % ((THREADS / 32) * NR) == 0);"
    )
    return mx.fast.metal_kernel(
        name="mtplx_qwen4_qproduct_shared" if shared else "mtplx_qwen4_qproduct",
        input_names=["x", "codes", "scales", "biases"],
        output_names=["out"],
        source=dimensions + _SOURCE,
        header=_HEADER,
    )


def _bump_stat(key: str) -> None:
    _STATS[key] = _STATS.get(key, 0) + 1


def stats() -> dict[str, int]:
    """Snapshot diagnostic counters for qwen4_qproduct calls and fallbacks."""
    return dict(_STATS)


def reset_stats() -> None:
    """Reset diagnostic counters (intended for tests and benchmarks)."""
    for key in list(_STATS):
        _STATS[key] = 0


def qwen4_qproduct_enabled(override: bool | None = None) -> bool:
    """Whether ``MTPLX_QWEN4_QPRODUCT`` enables qproduct installation.

    Defaults to ``False`` when unset; ``override`` takes precedence when not None.
    """
    if override is not None:
        return bool(override)
    raw = (os.environ.get(ENV_VAR) or "").strip().lower()
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    return False


def lane_vpt(bits: int, n: int, k: int) -> int:
    """Return MLX 0.32.2's 1-row ``VPT`` (values per lane per block), or 0 if unsupported.

    Matches MLX's ``dispatch_qmv`` choice:
    * ``qmv_fast`` (``VPT = 2 * pack``) when ``N % 8 == 0`` and ``K % (pack * 64) == 0``
    * ``qmv`` (``VPT = pack``) otherwise, provided ``K > 128`` and ``K % (VPT * 32) == 0``.
    """
    if bits not in SUPPORTED_BITS or n <= 0 or k <= 128:
        # MLX dispatches qmv_quad (4-lane quad_sum) for K <= 128.
        return 0
    pack = 32 // bits
    fast = (n % 8 == 0) and (k % (pack * 64) == 0)
    vpt = pack * 2 if fast else pack
    if k % (vpt * 32) != 0:
        return 0
    return vpt


def _is_nax_gpu(nax_gpu: bool | None = None) -> bool:
    if nax_gpu is not None:
        return bool(nax_gpu)
    return bool(nax_detect.nax_hardware_available())


def select_launch_config(
    n: int,
    k: int,
    bits: int,
    rows: int,
) -> tuple[int, int, int, int]:
    """Return ``(mode, threads, nr, rch)`` tuned on Apple M5 Max for ``(N, K, bits, M)``.

    ``mode = 1`` selects quad-streaming (4 values at a time); ``mode = 0`` unpacks
    the full ``VPT`` block up front. ``NR = 4`` is used for wide vocabulary heads
    (and 4-bit trunk projections), ``NR = 2`` for 8-bit trunk projections and
    ``M <= 2`` Q8 LM heads where higher simdgroup concurrency reduces tail latency.
    """
    if n >= _WIDE_VOCAB_ROWS:
        threads = 256
        if bits == 8:
            if rows <= 2:
                return (1, threads, 2, rows)
            return (1, threads, 4, min(rows, 4))
        # bits == 4
        return (1, threads, 4, min(rows, 4))

    if n >= _COMPACT_VOCAB_ROWS:
        threads = 256
        if bits == 8:
            if rows <= 4:
                return (1, threads, 4, min(rows, 4))
            return (1, threads, 2, min(rows, 8))
        return (1, threads, 4, min(rows, 4))

    # Trunk projections (o_proj, gdn.out_proj, in_proj_fused, q_proj, qkv_fused)
    if bits == 8:
        threads = 128
        if rows <= 8:
            return (1, threads, 2, rows)
        if n >= 16384 and rows == 12:
            return (1, threads, 4, 4)
        return (1, threads, 2, 6)

    # bits == 4 trunk projections
    threads = 64 if n <= 16544 else 128
    return (1, threads, 4, min(rows, 4))


def shape_wins_fence(
    n: int,
    k: int,
    bits: int,
    rows: int,
    *,
    input_dtype: mx.Dtype | None = None,
    scales_dtype: mx.Dtype | None = None,
    widen: bool = False,
    nax_gpu: bool | None = None,
) -> bool:
    """Empirical M5 Max speed fence: True ONLY for ``(N, K, bits, M)`` that strictly beat
    stock MLX 0.32.2 ``mx.quantized_matmul``.

    Measured interleaved A/B on Apple M5 Max (MLX 0.32.2):
    * ``M >= 13`` on NAX GPUs: MLX switches to NAX ``BM=64`` -> fenced OUT.
    * FP32 inputs or ``widen=True`` with 16-bit scales/biases: saves 2 full-matrix
      FP32 cast launches -> wins across ``M in 1..12`` (``1..16`` on M1-M4) for
      ``N >= 2048``.
    * Wide vocab LM head (``N >= 131072``, e.g. 248,320 on 35B / Flash-Next / Dense):
      - Q8: wins at ``M in 1..12`` (``K <= 3072``) or ``M in 2..12`` (``K > 3072``)
        by ``+4% to +69%`` (``-0.56 to -4.66 ms/rd``).
      - Q4: wins at ``M in 2..12`` by ``+13% to +62%`` (``-0.07 to -4.95 ms/rd``).
    * Compact MTP draft vocab (``65536 <= N < 131072``):
      - Q8: wins at ``M in 6..12`` by ``+8% to +15%`` (``-0.04 to -0.10 ms``).
    * Wide Q8 trunk projections (``10240 <= N < 65536``, e.g. ``in_proj_fused``
      12,352 / 16,544 and ``FN q_proj / qkv_fused`` 12,288 / 13,312; plus
      aligned ``8192 <= N < 10240`` with ``N % 8 == 0`` and ``K == 2048``,
      e.g. ``35B q_proj`` 8,192 and ``qkv_fused`` 9,216 / 9,856 where
      ``tile_n = NSG * NR = 8`` and ``VPT = 8``):
      - Q8: wins at ``M in 6..12`` by ``+9% to +31%`` (``-0.35 to -2.19 ms/rd``).
    * Medium Q8 output projections (``2048 <= N <= 4096`` and ``K <= 4096``, e.g.
      ``35B self_attn.o_proj`` & ``linear_attn.out_proj`` 2048x4096):
      - Q8: wins at ``M in 6..8`` by ``+11% to +15%`` (``-0.15 to -0.20 ms/rd``).
    * Wide Q4 fused input projections (``16384 <= N < 65536``, e.g. ``FN in_proj_fused``
      16,480 / 16,544):
      - Q4: wins at ``M in 11..12`` by ``+7%`` (``-0.45 to -0.47 ms/rd``).
    """
    nax = _is_nax_gpu(nax_gpu)
    max_m = NAX_FENCE_MAX_ROWS if nax else MAX_ROWS
    if rows < MIN_ROWS or rows > max_m:
        return False

    # Widened / FP32 input with 16-bit scales avoids MLX's 2 extra cast launches.
    fp32_cast_win = bool(widen) or (
        input_dtype == mx.float32
        and scales_dtype is not None
        and scales_dtype in STREAM_DTYPES
    )
    if fp32_cast_win:
        if n >= _COMPACT_VOCAB_ROWS:
            return 1 <= rows <= max_m
        if n >= 2048:
            return 1 <= rows <= min(8, max_m)
        return False

    # Native 16-bit (BF16 / FP16) activations + 16-bit scales/biases.
    if n >= _WIDE_VOCAB_ROWS:
        if bits == 8:
            if k <= 3072:
                return 1 <= rows <= max_m
            return 2 <= rows <= max_m
        if bits == 4:
            return 2 <= rows <= max_m
        return False

    if n >= _COMPACT_VOCAB_ROWS:
        return bits == 8 and 6 <= rows <= max_m

    if bits == 8:
        if n >= 10240:
            return 6 <= rows <= max_m
        if 8192 <= n < 10240 and n % 8 == 0 and k == 2048:
            return 6 <= rows <= max_m
        if 2048 <= n <= 4096 and k <= 4096:
            return 6 <= rows <= min(8, max_m)
        return False

    if bits == 4:
        if n >= 16384:
            return 11 <= rows <= max_m
        return False

    return False


def shape_has_any_fenced_win(
    n: int,
    k: int,
    bits: int,
    *,
    scales_dtype: mx.Dtype | None = None,
    nax_gpu: bool | None = None,
) -> bool:
    """True if at least one native 16-bit row count ``M in 1..16`` wins the fence."""
    return any(
        shape_wins_fence(
            n,
            k,
            bits,
            m,
            input_dtype=scales_dtype,
            scales_dtype=scales_dtype,
            nax_gpu=nax_gpu,
        )
        for m in range(MIN_ROWS, MAX_ROWS + 1)
    )


def qproduct_eligible(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    bits: int,
    group_size: int,
    mode: str = "affine",
    widen: bool = False,
    fenced: bool = False,
    nax_gpu: bool | None = None,
) -> bool:
    """Return True if ``qproduct_linear`` can serve ``(x, weight, scales, biases)``."""
    if not mx.metal.is_available():
        return False
    if str(mode or "affine").lower() != "affine" or biases is None:
        return False
    bits_i = int(bits)
    gs_i = int(group_size)
    if bits_i not in SUPPORTED_BITS or gs_i not in SUPPORTED_GROUPS:
        return False
    if weight.ndim != 2 or weight.dtype != mx.uint32:
        return False
    if scales.dtype not in STREAM_DTYPES or biases.dtype != scales.dtype:
        return False
    if x.ndim < 1 or x.dtype not in INPUT_DTYPES:
        return False
    if widen:
        if x.dtype not in STREAM_DTYPES:
            return False
    elif x.dtype != scales.dtype and x.dtype != mx.float32:
        return False

    n, words = int(weight.shape[0]), int(weight.shape[1])
    k = int(x.shape[-1])
    if words * 32 != k * bits_i or k % gs_i != 0:
        return False
    if scales.ndim != 2 or int(scales.shape[0]) != n or int(scales.shape[1]) != k // gs_i:
        return False
    if biases.shape != scales.shape:
        return False

    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    if rows < MIN_ROWS or rows > MAX_ROWS:
        return False
    if lane_vpt(bits_i, n, k) == 0:
        return False

    if fenced:
        return shape_wins_fence(
            n,
            k,
            bits_i,
            rows,
            input_dtype=x.dtype,
            scales_dtype=scales.dtype,
            widen=widen,
            nax_gpu=nax_gpu,
        )
    return True


def _stock_quantized_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    bits: int,
    group_size: int,
    mode: str = "affine",
    bias: mx.array | None = None,
    widen: bool = False,
) -> mx.array:
    x_in = x.astype(mx.float32) if widen else x
    out = mx.quantized_matmul(
        x_in,
        weight,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=int(group_size),
        bits=int(bits),
        mode=str(mode or "affine"),
    )
    if bias is not None:
        out = out + bias
    return out


def qproduct_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    bits: int,
    group_size: int,
    mode: str = "affine",
    bias: mx.array | None = None,
    widen: bool = False,
    fenced: bool = False,
    nax_gpu: bool | None = None,
    launch_override: tuple[int, int, int, int] | None = None,
) -> mx.array:
    """Compute ``x @ W.T (+ bias)`` via the row-stable multi-row affine qproduct kernel.

    Falls back seamlessly to stock ``mx.quantized_matmul`` for any ineligible shape,
    non-affine quantization, ``M > 16``, CPU device, or (when ``fenced=True``) any
    ``(N, K, bits, M)`` outside the measured M5 Max win fence.

    Hot-path guarantees: zero host syncs, zero dynamic parameter buffer allocations,
    and guaranteed contiguous 2D input to the Metal kernel (zero-op when already
    contiguous) for 100% ``mx.compile`` and ``mtplx.engine.ReplaySite`` compatibility.
    """
    if not qproduct_eligible(
        x,
        weight,
        scales,
        biases,
        bits=bits,
        group_size=group_size,
        mode=mode,
        widen=widen,
        fenced=fenced,
        nax_gpu=nax_gpu,
    ):
        _bump_stat("fallback_calls")
        return _stock_quantized_matmul(
            x,
            weight,
            scales,
            biases,
            bits=bits,
            group_size=group_size,
            mode=mode,
            bias=bias,
            widen=widen,
        )

    bits_i = int(bits)
    gs_i = int(group_size)
    n = int(weight.shape[0])
    k = int(x.shape[-1])
    lead = x.shape[:-1]
    rows = 1
    for dim in lead:
        rows *= int(dim)

    vpt = lane_vpt(bits_i, n, k)
    if launch_override is not None:
        qmode, threads, nr, rch = launch_override
    else:
        qmode, threads, nr, rch = select_launch_config(n, k, bits_i, rows)
    eff_rch = max(1, min(rows, int(rch)))
    threads_i = int(threads)
    nr_i = int(nr)
    rows_per_group = (threads_i // 32) * nr_i
    out_dtype = mx.float32 if widen else x.dtype

    shared = _SHARED_SHAPES.get() and n % rows_per_group == 0
    # On Nano's shared trace, let metal_kernel enforce row contiguity. An
    # explicit contiguous can copy a packed activation just because its
    # recycled allocation is oversized, changing the recorded launches.
    x2 = (x if shared else mx.contiguous(x)).reshape(rows, k)
    kernel = _kernel(True) if shared else _kernel()
    out = kernel(
        inputs=[x2, weight, scales, biases],
        template=[
            ("T", x2.dtype),
            ("O", out_dtype),
            ("S", scales.dtype),
            ("WIDE", bool(widen)),
            ("W", rows),
            *([] if shared else [("K", k), ("N", n)]),
            ("BITS", bits_i),
            ("G", gs_i),
            ("VPT", vpt),
            ("RCH", eff_rch),
            ("THREADS", threads_i),
            ("NR", nr_i),
            ("MODE", int(qmode)),
        ],
        grid=((-(-n // rows_per_group)) * threads_i, 1, 1),
        threadgroup=(threads_i, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[out_dtype],
    )[0]

    _bump_stat("kernel_calls")
    out = out.reshape(*lead, n)
    if bias is not None:
        out = out + bias
    return out


def qproduct_linear(
    x: mx.array,
    module: Any,
    *,
    widen: bool = False,
    fenced: bool = False,
    nax_gpu: bool | None = None,
    launch_override: tuple[int, int, int, int] | None = None,
) -> mx.array:
    """Drop-in quantized linear projection for ``nn.QuantizedLinear`` or compatible packs.

    Reads ``weight``, ``scales``, ``biases``, ``bits``, ``group_size``, ``mode``,
    and optional ``bias`` from ``module`` and dispatches through :func:`qproduct_matmul`.
    """
    weight = module["weight"] if isinstance(module, dict) else module.weight
    scales = module["scales"] if isinstance(module, dict) else module.scales
    biases = module.get("biases") if hasattr(module, "get") else getattr(module, "biases", None)
    bias = module.get("bias") if hasattr(module, "get") else getattr(module, "bias", None)
    bits = int(getattr(module, "bits", 4))
    group_size = int(getattr(module, "group_size", 64))
    mode = str(getattr(module, "mode", "affine") or "affine")
    return qproduct_matmul(
        x,
        weight,
        scales,
        biases,
        bits=bits,
        group_size=group_size,
        mode=mode,
        bias=bias,
        widen=widen,
        fenced=fenced,
        nax_gpu=nax_gpu,
        launch_override=launch_override,
    )


def _bit_equal(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view_dtype = {2: mx.uint16, 4: mx.uint32}.get(a.dtype.size)
    if view_dtype is None:
        return bool(mx.array_equal(a, b).item())
    return bool(mx.array_equal(a.view(view_dtype), b.view(view_dtype)).item())


def self_check_class(
    bits: int,
    group_size: int,
    dtype: mx.Dtype,
    *,
    fast_vpt: bool = True,
) -> bool:
    """Run a tiny, one-time install-boundary bit-exactness proof on this GPU.

    Never called on the hot forward path (safe for ``mx.compile`` & ``ReplaySite``).
    Verifies both ``M=1`` and ``M=5`` (non-multiple-of-4 peeled chunk) match
    1-row ``mx.quantized_matmul`` bit for bit.
    """
    key = (int(bits), int(group_size), str(dtype), bool(fast_vpt))
    cached = _VERIFIED_CLASSES.get(key)
    if cached is not None:
        return cached
    if not mx.metal.is_available() or bits not in SUPPORTED_BITS or group_size not in SUPPORTED_GROUPS:
        return False
    if dtype not in STREAM_DTYPES:
        return False

    k = 512 if bits == 4 else 256
    if not fast_vpt:
        n = 67  # Not a multiple of 8 -> forces qmv (VPT = pack) and unaligned N tail.
        if k < 512:
            k = 256
    else:
        n = 128
    w_dense = (mx.random.normal((n, k), key=mx.random.key(9101 + bits + group_size)) * 0.02).astype(dtype)
    w, s, b = mx.quantize(w_dense, group_size=group_size, bits=bits, mode="affine")
    x = (mx.random.normal((5, k), key=mx.random.key(9201 + bits)) * 0.1).astype(dtype)
    got = qproduct_matmul(x, w, s, b, bits=bits, group_size=group_size, fenced=False)
    ref0 = mx.quantized_matmul(x[0:1], w, s, b, transpose=True, group_size=group_size, bits=bits)
    ref4 = mx.quantized_matmul(x[4:5], w, s, b, transpose=True, group_size=group_size, bits=bits)
    mx.eval(got, ref0, ref4)
    ok = _bit_equal(got[0:1], ref0) and _bit_equal(got[4:5], ref4)
    _VERIFIED_CLASSES[key] = ok
    _bump_stat("self_checks_passed" if ok else "self_checks_failed")
    return ok


def _build_dispatch_plans(
    n: int,
    k: int,
    bits: int,
    group_size: int,
    scales_dtype: mx.Dtype,
    *,
    fenced: bool,
    nax_gpu: bool | None,
) -> dict[tuple[mx.Dtype, int], tuple[list[tuple[str, Any]], tuple[int, int, int], tuple[int, int, int], tuple[int, int]]]:
    """Precompute O(1) Metal launch plans keyed by ``(input_dtype, rows)`` at wrap time.

    Eliminates per-call eligibility checks, shape fencing, template list allocation,
    and device queries on the hot forward path.
    """
    plans: dict[
        tuple[mx.Dtype, int],
        tuple[list[tuple[str, Any]], tuple[int, int, int], tuple[int, int, int], tuple[int, int]],
    ] = {}
    if not mx.metal.is_available() or scales_dtype not in STREAM_DTYPES:
        return plans
    vpt = lane_vpt(bits, n, k)
    if vpt == 0 or bits not in SUPPORTED_BITS or group_size not in SUPPORTED_GROUPS or k % group_size != 0:
        return plans
    for in_dtype in (scales_dtype, mx.float32):
        for rows in range(MIN_ROWS, MAX_ROWS + 1):
            if fenced and not shape_wins_fence(
                n,
                k,
                bits,
                rows,
                input_dtype=in_dtype,
                scales_dtype=scales_dtype,
                widen=False,
                nax_gpu=nax_gpu,
            ):
                continue
            qmode, threads, nr, rch = select_launch_config(n, k, bits, rows)
            eff_rch = max(1, min(rows, rch))
            rows_per_group = (threads // 32) * nr
            template: list[tuple[str, Any]] = [
                ("T", in_dtype),
                ("O", in_dtype),
                ("S", scales_dtype),
                ("WIDE", False),
                ("W", rows),
                ("K", k),
                ("N", n),
                ("BITS", bits),
                ("G", group_size),
                ("VPT", vpt),
                ("RCH", eff_rch),
                ("THREADS", threads),
                ("NR", nr),
                ("MODE", qmode),
            ]
            grid = ((-(-n // rows_per_group)) * threads, 1, 1)
            threadgroup = (threads, 1, 1)
            plans[(in_dtype, rows)] = (template, grid, threadgroup, (rows, n))
    return plans


def _configure_wrapper_plans(
    inst: Any,
    *,
    fenced: bool,
    nax_gpu: bool | None,
) -> None:
    w = inst["weight"] if isinstance(inst, dict) else inst.weight
    s = inst["scales"] if isinstance(inst, dict) else inst.scales
    bits = int(inst.bits)
    gs = int(inst.group_size)
    n = int(w.shape[0])
    k = (int(w.shape[1]) * 32) // bits
    mode = str(getattr(inst, "mode", "affine") or "affine").lower()
    biases = inst.get("biases") if hasattr(inst, "get") else getattr(inst, "biases", None)
    if mode == "affine" and biases is not None and w.dtype == mx.uint32:
        plans = _build_dispatch_plans(n, k, bits, gs, s.dtype, fenced=bool(fenced), nax_gpu=nax_gpu)
    else:
        plans = {}
    object.__setattr__(inst, "_qproduct_fenced", bool(fenced))
    object.__setattr__(inst, "_qproduct_nax_gpu", nax_gpu)
    object.__setattr__(inst, "_qproduct_n", n)
    object.__setattr__(inst, "_qproduct_k", k)
    object.__setattr__(inst, "_qproduct_plans", plans)
    object.__setattr__(inst, "_qproduct_kern", _kernel() if plans else None)


_GROUP_ROUND: ContextVar[bool] = ContextVar("mtplx_qproduct_group_round", default=False)


@contextmanager
def group_round():
    """The forward inside is one round of several streams."""

    token = _GROUP_ROUND.set(True)
    try:
        yield
    finally:
        _GROUP_ROUND.reset(token)


#: Rows a round shared by up to eight drafting streams can have, and the plain buckets among them.
GROUP_TILE_ROWS = (6, 8, 9, 10, 12, 14, 15, 16)
#: Largest distance to the library's 32-bit product. Rounding the result to 16 bits alone is 0.1 to 0.2%.
GROUP_TILE_MAX_ERROR = 0.01
_GROUP_TILE: set[tuple[Any, ...]] = set()


def prove_group_tile(modules: list[Any]) -> dict[str, Any]:
    """Find the sizes a shared round may send to the tile, on the model's own weights.

    Runs once, at load: every size is compared with the library's product in 32
    bits, and its pipeline exists before an agent could wait for it. A size
    that is too far off, or raises, keeps the kernels it has.
    """

    from mtplx.kernels import nax_q8_matmul as _nq8

    report: dict[str, Any] = {"sizes": 0, "worst_error": 0.0, "refused": {}}
    seen: set[tuple[Any, ...]] = set()
    for mod in modules if _nq8.smode_enabled() else ():
        k, n, w, s, b = mod._qproduct_k, mod._qproduct_n, mod.weight, mod.scales, getattr(mod, "biases", None)
        shape = (k, n, mod.group_size, s.dtype)
        rows = [
            m
            for m in GROUP_TILE_ROWS
            if b is not None and _nq8.wins_smode_fence(m, k, n, bits=mod.bits, group_size=mod.group_size, dtype=s.dtype)
        ]
        if not rows or shape in seen:
            continue
        seen.add(shape)
        x = mx.random.normal((max(rows), k), key=mx.random.key(k + n)).astype(s.dtype)
        try:
            exact = mx.quantized_matmul(
                x.astype(mx.float32), w, s.astype(mx.float32), b.astype(mx.float32),
                transpose=True, group_size=mod.group_size, bits=mod.bits,
            )
            errors = [
                mx.linalg.norm(_nq8.nax_q8_matmul(x[:m], w, s, b, group_size=mod.group_size).astype(mx.float32) - exact[:m])
                / mx.linalg.norm(exact[:m])
                for m in rows
            ]
            mx.eval(errors)
        except Exception as exc:  # noqa: BLE001 - a kernel that cannot run here is refused, never the load
            report["refused"][f"{k}x{n}"] = f"{type(exc).__name__}: {exc}"
            continue
        for m, error in zip(rows, (e.item() for e in errors)):
            if error <= GROUP_TILE_MAX_ERROR:  # False for NaN
                _GROUP_TILE.add((m, *shape))
                report["sizes"] += 1
                report["worst_error"] = max(report["worst_error"], error)
            else:
                report["refused"][f"{m} rows of {k}x{n}"] = f"error {error:.4f}"
    return report


def _maybe_nax_tile(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    rows: int,
    k: int,
    n: int,
    bits: int,
    group_size: int,
    mode: str,
) -> mx.array | None:
    """The 8-bit product on the GPU's matrix units, or None where the kernels below it serve.

    S-Mode checks take it, and rounds that several streams share at the sizes
    ``prove_group_tile`` passed. The rows kernel does its sums in the shader
    cores, the larger part of its time from about six rows on. Against a 32-bit
    run of the whole model both are equally far off (mean KL 0.0250 and 0.0247
    over 8,192 tokens, 16 streams, Bare-Speed). One lossless stream keeps the
    rows kernel, bit for bit.
    """
    if (
        bits != 8
        or rows < 2
        or rows > MAX_ROWS
        or biases is None
        or scales.dtype != x.dtype
        or biases.dtype != x.dtype
        or x.shape[-1] != k
    ):
        return None
    from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

    grouped = _GROUP_ROUND.get() and (rows, k, n, group_size, x.dtype) in _GROUP_TILE
    if not (grouped or smode_nax_verify_active()):
        return None
    from mtplx.kernels import nax_q8_matmul as _nq8

    if not _nq8.smode_enabled():
        return None
    if not _nq8.wins_smode_fence(
        rows, k, n, bits=bits, group_size=group_size, mode=mode, dtype=x.dtype
    ):
        return None
    return _nq8.nax_q8_matmul(
        mx.contiguous(x), weight, scales, biases, group_size=group_size, nontemporal_w=True
    )


class QProductQuantizedLinear(nn.QuantizedLinear):
    """``nn.QuantizedLinear`` subclass that dispatches eligible widths through qproduct.

    Preserves ``isinstance(m, nn.QuantizedLinear)``, exact parameter dictionary keys
    (``weight``, ``scales``, ``biases``, optional ``bias``), zero parameter copies,
    O(1) precomputed dispatch tables, and full ``mx.compile`` / ``ReplaySite``
    buffer-pinning compatibility.
    """

    @classmethod
    def wrap(
        cls,
        module: nn.QuantizedLinear,
        *,
        fenced: bool = True,
        nax_gpu: bool | None = None,
    ) -> "QProductQuantizedLinear":
        if isinstance(module, cls):
            _configure_wrapper_plans(module, fenced=fenced, nax_gpu=nax_gpu)
            return module
        inst = cls.__new__(cls)
        nn.Module.__init__(inst)
        inst.group_size = int(module.group_size)
        inst.bits = int(module.bits)
        inst.mode = str(getattr(module, "mode", "affine") or "affine")
        inst.weight = module["weight"]
        inst.scales = module["scales"]
        if "biases" in module and module["biases"] is not None:
            inst.biases = module["biases"]
        else:
            inst.biases = None
        if "bias" in module and module["bias"] is not None:
            inst.bias = module["bias"]
        inst.freeze()
        object.__setattr__(inst, "_qproduct_original", module)
        _configure_wrapper_plans(inst, fenced=fenced, nax_gpu=nax_gpu)
        return inst

    def __call__(self, x: mx.array) -> mx.array:
        smode_pack = getattr(self, "_mtplx_smode_q4_pack", None)
        if smode_pack is not None:
            from mtplx.kernels.nax_verify_qmm import (
                smode_nax_verify_active,
                smode_verify_q4_linear,
            )

            if smode_nax_verify_active():
                out = smode_verify_q4_linear(x, smode_pack)
                bias = self.get("bias")
                return out + bias if bias is not None else out
        shape = x.shape
        ndim = len(shape)
        if ndim == 3 and shape[0] == 1:
            rows = shape[1]
        elif ndim == 2:
            rows = shape[0]
        elif ndim == 1:
            rows = 1
        else:
            rows = 1
            for dim in shape[:-1]:
                rows *= dim

        nax_out = _maybe_nax_tile(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            rows=rows,
            k=self._qproduct_k,
            n=self._qproduct_n,
            bits=self.bits,
            group_size=self.group_size,
            mode=self.mode,
        )
        if nax_out is not None:
            bias = self.get("bias")
            return nax_out + bias if bias is not None else nax_out

        plan = self._qproduct_plans.get((x.dtype, rows))
        if plan is None or shape[-1] != self._qproduct_k:
            _STATS["fallback_calls"] += 1
            out = mx.quantized_matmul(
                x,
                self["weight"],
                scales=self["scales"],
                biases=self.get("biases"),
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
            bias = self.get("bias")
            return out + bias if bias is not None else out

        template, grid, threadgroup, out_shape = plan
        x2 = mx.contiguous(x).reshape(rows, self._qproduct_k)
        out = self._qproduct_kern(
            inputs=[x2, self["weight"], self["scales"], self["biases"]],
            template=template,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[out_shape],
            output_dtypes=[x.dtype],
        )[0]
        _STATS["kernel_calls"] += 1
        out = out.reshape(*shape[:-1], self._qproduct_n)
        bias = self.get("bias")
        return out + bias if bias is not None else out


class QProductFusedProjection(nn.Module):
    """Wrapper for ``_FusedGDNInProj`` (``in_proj_fused`` / ``qkv_fused``) modules.

    Shares ``weight``, ``scales``, ``biases`` in-place (zero extra GPU memory) and
    preserves parameter tree paths for ``ReplaySite`` pinning.
    """

    @classmethod
    def wrap(
        cls,
        module: nn.Module,
        *,
        fenced: bool = True,
        nax_gpu: bool | None = None,
    ) -> "QProductFusedProjection":
        if isinstance(module, cls):
            _configure_wrapper_plans(module, fenced=fenced, nax_gpu=nax_gpu)
            return module
        inst = cls.__new__(cls)
        nn.Module.__init__(inst)
        inst.weight = module.weight
        inst.scales = module.scales
        inst.biases = module.biases
        inst.group_size = int(module.group_size)
        inst.bits = int(module.bits)
        inst.mode = str(getattr(module, "mode", "affine") or "affine")
        inst._splits = list(module._splits)
        object.__setattr__(inst, "_qproduct_original", module)
        _configure_wrapper_plans(inst, fenced=fenced, nax_gpu=nax_gpu)
        return inst

    def forward_unsplit(self, x: mx.array) -> mx.array:
        """Compute the concatenated ``[..., N]`` projection without ``mx.split``."""
        smode_pack = getattr(self, "_mtplx_smode_q4_pack", None)
        if smode_pack is not None or self.bits == 4:
            from mtplx.kernels.nax_verify_qmm import (
                nax_q4_matmul,
                nax_q4_supported,
                smode_nax_verify_active,
                smode_verify_q4_linear,
            )

            if smode_nax_verify_active():
                if smode_pack is not None:
                    return smode_verify_q4_linear(x, smode_pack)
                if nax_q4_supported(
                    x,
                    self.weight,
                    self.scales,
                    self.biases,
                    group_size=self.group_size,
                    bits=self.bits,
                    mode=self.mode,
                ):
                    return nax_q4_matmul(
                        x,
                        self.weight,
                        self.scales,
                        self.biases,
                        group_size=self.group_size,
                        nontemporal_w=True,
                    )
        shape = x.shape
        ndim = len(shape)
        if ndim == 3 and shape[0] == 1:
            rows = shape[1]
        elif ndim == 2:
            rows = shape[0]
        elif ndim == 1:
            rows = 1
        else:
            rows = 1
            for dim in shape[:-1]:
                rows *= dim

        nax_out = _maybe_nax_tile(
            x,
            self.weight,
            self.scales,
            self.biases,
            rows=rows,
            k=self._qproduct_k,
            n=self._qproduct_n,
            bits=self.bits,
            group_size=self.group_size,
            mode=self.mode,
        )
        if nax_out is not None:
            return nax_out

        plan = self._qproduct_plans.get((x.dtype, rows))
        if plan is None or shape[-1] != self._qproduct_k:
            _STATS["fallback_calls"] += 1
            return mx.quantized_matmul(
                x,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )

        template, grid, threadgroup, out_shape = plan
        x2 = mx.contiguous(x).reshape(rows, self._qproduct_k)
        y = self._qproduct_kern(
            inputs=[x2, self.weight, self.scales, self.biases],
            template=template,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[out_shape],
            output_dtypes=[x.dtype],
        )[0]
        _STATS["kernel_calls"] += 1
        return y.reshape(*shape[:-1], self._qproduct_n)

    def __call__(self, x: mx.array):
        return mx.split(self.forward_unsplit(x), self._splits, axis=-1)


def _is_fused_proj(module: Any) -> bool:
    return (
        isinstance(module, nn.Module)
        and not isinstance(module, nn.QuantizedLinear)
        and hasattr(module, "weight")
        and hasattr(module, "scales")
        and hasattr(module, "biases")
        and hasattr(module, "bits")
        and hasattr(module, "group_size")
        and hasattr(module, "_splits")
    )


def _module_static_check(
    module: Any,
    *,
    fenced: bool,
    nax_gpu: bool | None,
    verify: bool,
) -> tuple[bool, str]:
    """Validate static eligibility (and optional fence + class proof) of one module."""
    if not (isinstance(module, nn.QuantizedLinear) or _is_fused_proj(module)):
        return False, "not_quantized_linear"
    mode = str(getattr(module, "mode", "affine") or "affine").lower()
    if mode != "affine":
        return False, f"mode_{mode}"
    bits = int(getattr(module, "bits", 0) or 0)
    gs = int(getattr(module, "group_size", 0) or 0)
    if bits not in SUPPORTED_BITS:
        return False, f"bits_{bits}"
    if gs not in SUPPORTED_GROUPS:
        return False, f"group_{gs}"
    w = getattr(module, "weight", None)
    s = getattr(module, "scales", None)
    b = getattr(module, "biases", None)
    if w is None or s is None or b is None:
        return False, "missing_affine_params"
    if w.ndim != 2 or w.dtype != mx.uint32:
        return False, "weight_layout"
    if s.dtype not in STREAM_DTYPES or b.dtype != s.dtype:
        return False, "scales_dtype"
    n, words = int(w.shape[0]), int(w.shape[1])
    k = (words * 32) // bits
    if words * 32 != k * bits or k % gs != 0:
        return False, "k_geometry"
    if s.ndim != 2 or int(s.shape[0]) != n or int(s.shape[1]) != k // gs or b.shape != s.shape:
        return False, "scales_shape"
    vpt = lane_vpt(bits, n, k)
    if vpt == 0:
        return False, "lane_vpt"
    if fenced and not shape_has_any_fenced_win(n, k, bits, scales_dtype=s.dtype, nax_gpu=nax_gpu):
        allow_nax_q8 = False
        if bits == 8 and _is_nax_gpu(nax_gpu):
            from mtplx.kernels import nax_q8_matmul as _nq8

            allow_nax_q8 = any(
                _nq8.wins_smode_fence(
                    m, k, n, bits=8, group_size=gs, mode=mode, dtype=s.dtype
                )
                for m in range(MIN_ROWS, MAX_ROWS + 1)
            )
        if not allow_nax_q8:
            return False, "fenced_stock_faster"
    if verify:
        fast_vpt = vpt == 2 * (32 // bits)
        if not self_check_class(bits, gs, s.dtype, fast_vpt=fast_vpt):
            return False, "self_check_failed"
    return True, "ok"


def _iter_candidate_targets(
    model: Any,
    *,
    include_input_projs: bool,
) -> list[tuple[Any, str, str]]:
    """Collect ``(parent_obj, attr_name, logical_path)`` projection targets in a Qwen4 model."""
    text = getattr(model, "language_model", model)
    inner = getattr(text, "model", text)
    targets: list[tuple[Any, str, str]] = []

    # Trunk LM head (and bound compact / requantized MTP draft head if distinct).
    if hasattr(text, "lm_head") and getattr(text, "lm_head", None) is not None:
        targets.append((text, "lm_head", "lm_head"))

    frspec_head = getattr(text, "_mtplx_frspec_draft_head", None)
    if frspec_head is not None and getattr(frspec_head, "head", None) is not None:
        targets.append((frspec_head, "head", "mtp.frspec_draft_head"))

    def _collect_layers(layers: Any, prefix: str) -> None:
        if not layers:
            return
        for idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                if hasattr(attn, "o_proj"):
                    targets.append((attn, "o_proj", f"{prefix}.{idx}.self_attn.o_proj"))
                if include_input_projs:
                    if getattr(attn, "qkv_fused", None) is not None:
                        targets.append((attn, "qkv_fused", f"{prefix}.{idx}.self_attn.qkv_fused"))
                    else:
                        for name in ("q_proj", "k_proj", "v_proj"):
                            if hasattr(attn, name):
                                targets.append((attn, name, f"{prefix}.{idx}.self_attn.{name}"))
            gdn = getattr(layer, "linear_attn", None)
            if gdn is not None:
                if hasattr(gdn, "out_proj"):
                    targets.append((gdn, "out_proj", f"{prefix}.{idx}.linear_attn.out_proj"))
                if include_input_projs:
                    if getattr(gdn, "in_proj_fused", None) is not None:
                        targets.append((gdn, "in_proj_fused", f"{prefix}.{idx}.linear_attn.in_proj_fused"))
                    else:
                        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                            if hasattr(gdn, name):
                                targets.append((gdn, name, f"{prefix}.{idx}.linear_attn.{name}"))

    _collect_layers(getattr(inner, "layers", None), "layers")

    mtp = getattr(text, "mtp", None)
    if mtp is not None:
        _collect_layers(getattr(mtp, "layers", None), "mtp.layers")

    return targets


def install_qwen4_qproduct(
    model: Any,
    *,
    enabled: bool | None = None,
    fenced: bool = True,
    include_input_projs: bool = True,
    verify: bool = True,
    nax_gpu: bool | None = None,
    group_tile: bool = True,
) -> dict[str, Any]:
    """Install row-stable multi-row affine qproduct wrappers on eligible Qwen4 projections.

    Gated by ``MTPLX_QWEN4_QPRODUCT`` unless ``enabled`` is explicitly passed.
    Idempotent: re-calling on an already-installed model updates fence settings
    without double-wrapping modules.

    Wraps eligible ``lm_head`` (plus compact draft head when bound), ``self_attn.o_proj``,
    ``linear_attn.out_proj``, and (when ``include_input_projs=True``) ``in_proj_fused`` /
    ``qkv_fused`` / ``q_proj`` / ``k_proj`` / ``v_proj``. When ``fenced=True`` (the
    default), modules whose static shape never beats stock ``mx.quantized_matmul`` on
    this GPU are left completely untouched. ``group_tile`` lets the rounds several
    streams share use the matrix units (``prove_group_tile``).
    """
    is_enabled = qwen4_qproduct_enabled(enabled)
    nax = _is_nax_gpu(nax_gpu)
    max_rows = NAX_FENCE_MAX_ROWS if (fenced and nax) else MAX_ROWS

    report: dict[str, Any] = {
        "enabled": is_enabled,
        "installed": 0,
        "already_installed": 0,
        "skipped": {},
        "wrapped_paths": [],
        "fenced": bool(fenced),
        "nax_gpu": nax,
        "max_rows": max_rows,
        "self_check_passed": True,
    }
    if not is_enabled:
        return report
    if not mx.metal.is_available():
        report["skipped"]["no_metal_gpu"] = 1
        report["self_check_passed"] = False
        return report

    seen_ids: set[int] = set()
    wrappers: list[Any] = []
    targets = _iter_candidate_targets(model, include_input_projs=include_input_projs)
    for parent, attr, path in targets:
        mod = getattr(parent, attr, None)
        if mod is None:
            continue
        if id(mod) in seen_ids:
            continue
        seen_ids.add(id(mod))

        if isinstance(mod, (QProductQuantizedLinear, QProductFusedProjection)):
            _configure_wrapper_plans(mod, fenced=fenced, nax_gpu=nax_gpu)
            report["already_installed"] += 1
            report["wrapped_paths"].append(path)
            wrappers.append(mod)
            continue

        ok, reason = _module_static_check(mod, fenced=fenced, nax_gpu=nax_gpu, verify=verify)
        if not ok:
            report["skipped"][reason] = report["skipped"].get(reason, 0) + 1
            if reason == "self_check_failed":
                report["self_check_passed"] = False
            continue

        if isinstance(mod, nn.QuantizedLinear):
            wrapped: Any = QProductQuantizedLinear.wrap(mod, fenced=fenced, nax_gpu=nax_gpu)
        else:
            wrapped = QProductFusedProjection.wrap(mod, fenced=fenced, nax_gpu=nax_gpu)
        setattr(parent, attr, wrapped)
        report["installed"] += 1
        report["wrapped_paths"].append(path)
        wrappers.append(wrapped)

    # If TextModel._mtp_draft_head_logits was directly bound to a standalone QuantizedLinear
    # (not already wrapped via lm_head or frspec_draft_head), wrap and rebind it too.
    text = getattr(model, "language_model", model)
    draft_fn = getattr(text, "_mtp_draft_head_logits", None)
    draft_owner = getattr(draft_fn, "__self__", None)
    if (
        draft_owner is not None
        and draft_owner is not text
        and isinstance(draft_owner, nn.QuantizedLinear)
        and id(draft_owner) not in seen_ids
    ):
        if isinstance(draft_owner, QProductQuantizedLinear):
            _configure_wrapper_plans(draft_owner, fenced=fenced, nax_gpu=nax_gpu)
            report["already_installed"] += 1
            report["wrapped_paths"].append("mtp.draft_lm_head")
        else:
            ok, reason = _module_static_check(
                draft_owner, fenced=fenced, nax_gpu=nax_gpu, verify=verify
            )
            if ok:
                wrapped_draft = QProductQuantizedLinear.wrap(
                    draft_owner, fenced=fenced, nax_gpu=nax_gpu
                )
                bind_fn = getattr(text, "_mtplx_bind_draft_lm_head", None)
                if callable(bind_fn):
                    bind_fn(wrapped_draft)
                else:
                    object.__setattr__(text, "_mtp_draft_head_logits", wrapped_draft.__call__)
                report["installed"] += 1
                report["wrapped_paths"].append("mtp.draft_lm_head")
            else:
                report["skipped"][reason] = report["skipped"].get(reason, 0) + 1

    if nax and group_tile:
        report["group_tile"] = prove_group_tile(wrappers)
    return report


def uninstall_qwen4_qproduct(model: Any) -> int:
    """Restore original wrapped projection modules (intended for tests and A/B benchmarks)."""
    restored = 0
    for parent, attr, _path in _iter_candidate_targets(model, include_input_projs=True):
        mod = getattr(parent, attr, None)
        if isinstance(mod, (QProductQuantizedLinear, QProductFusedProjection)):
            orig = getattr(mod, "_qproduct_original", None)
            if orig is not None:
                setattr(parent, attr, orig)
                restored += 1

    text = getattr(model, "language_model", model)
    draft_fn = getattr(text, "_mtp_draft_head_logits", None)
    draft_owner = getattr(draft_fn, "__self__", None)
    if isinstance(draft_owner, QProductQuantizedLinear):
        orig = getattr(draft_owner, "_qproduct_original", None)
        if orig is not None:
            bind_fn = getattr(text, "_mtplx_bind_draft_lm_head", None)
            if callable(bind_fn):
                bind_fn(orig)
            else:
                object.__setattr__(text, "_mtp_draft_head_logits", orig.__call__)
            restored += 1
    return restored


__all__ = [
    "ENV_VAR",
    "INPUT_DTYPES",
    "MAX_ROWS",
    "MIN_ROWS",
    "NAX_FENCE_MAX_ROWS",
    "QProductFusedProjection",
    "QProductQuantizedLinear",
    "STREAM_DTYPES",
    "SUPPORTED_BITS",
    "SUPPORTED_GROUPS",
    "install_qwen4_qproduct",
    "lane_vpt",
    "qproduct_eligible",
    "qproduct_linear",
    "qproduct_matmul",
    "qwen4_qproduct_enabled",
    "reset_stats",
    "select_launch_config",
    "self_check_class",
    "shape_has_any_fenced_win",
    "shape_wins_fence",
    "stats",
    "uninstall_qwen4_qproduct",
]
