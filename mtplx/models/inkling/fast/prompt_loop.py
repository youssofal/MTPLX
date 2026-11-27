"""The loop passes' glue at a prompt chunk, as our launches: the cross-pass controllers and the input norms.

On passes two and three every visit drives each of its sources (three for attention, one for the experts)
through a low-rank controller fed by the visit's cross-pass message (``model.Controller``): two gain-free
norms, their concatenation and cast, a down product, the forget and gain products, and the tanh mix; then
each source is normed with its input gain. The prompt path writes that as about fifteen MLX launches a
controller and two a norm. On M5 NAX GPUs, ``controller_rms_inv`` / ``controller_rms_inv_3`` emits only
the tiny per-row reciprocal RMS scalars (``(rows, 2)`` or ``(rows, 6)`` FP32) and
``prompt_loop_nax.controller_down_nax`` / ``controller_down_nax_3`` fuses the on-the-fly norm + cast +
down-projection directly on tensor units (eliminating the ``(rows, 2D)`` ``mixed`` buffer completely),
followed by ``controller_fg_mix_nax`` / ``controller_fg_mix_nax_3``; non-NAX GPUs fall back cleanly to
``controller_inputs`` + ``shared_linear`` + ``controller_fg_mix``:

``controller_rms_inv`` / ``controller_rms_inv_3``
    MLX's single-row RMS reciprocal ``rsqrt(mean(x^2) + eps)`` for source and message into ``(rows, 2)``
    or ``(rows, 6)`` FP32 (bit-identical to ``rms_single_row``, 1 barrier, coalesced ``float4`` loads).
``controller_inputs``
    MLX's single-row RMS norm of the source and of the message, each four values a thread multiplied and
    added from zero, summed across the simdgroup, then across the simdgroups' totals (zero-padded to 32),
    precise reciprocal square root, ``1 * (x * inv)``; both halves cast to bfloat16 as the concatenation is.
``controller_mix``
    ``(1 - tanh(forget)) * x + tanh(gain) * message``, precise tanh, each operation rounded on its own.
``input_norms``
    the same norm with each source's bfloat16 gain, ``gain * (x * inv)``, cast to the stream's type.

The arithmetic is the decode step's (``fast/read.py``, which serves one row at a time with the same norms
and mix), so every value has the prompt path's bits. The visit's one-query depth read (window visits, and
the expert input) is that file's read kernel; the three-query read of a global visit and the four-query
message read stay MLX's matrix products (their sums are the tensor units'), and their outputs feed these
launches. ``visit_inputs`` and ``expert_input`` are what ``model.Layer`` calls on passes two and three;
``input_norms`` also serves a global visit's three norms on the first pass.

Chunks of more than 32 rows, bfloat16 or float16 streams; anything else keeps the Layer's statements
(counted under its reason).
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import struct
from threading import Lock

import mlx.core as mx
from .. import launch_limits

_lock = Lock()
_counts: Counter = Counter()


def counts():
    with _lock:
        return dict(_counts)


def _count(key):
    with _lock:
        _counts[key] += 1
    if ".mlx." in key:  # a decline: also in the request's attention receipt and /health
        from .. import attention

        attention._note_route("prompt_loop." + key)


def _f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _threads(width):
    """Threadgroup size for single-row RMS norms: <= 256 threads (high occupancy, 1-barrier
    reduction) while preserving MLX's exact 32-lane x 4-element simdgroup reduction order."""
    ng = max(1, (int(width) + 127) // 128)
    if ng <= 6:
        nsg = ng
    elif ng % 6 == 0:
        nsg = 6
    elif ng % 4 == 0:
        nsg = 8 if ng >= 16 else 4
    else:
        nsg = min(ng, 8)
    return nsg * 32


# Single-row RMS helpers matching MLX's rms_single_row bit for bit:
# Every 128-element group g (32 lanes x 4 consecutive values) computes the exact sequential
# sum-of-squares from 0.0f and simd_sum(acc) into totals[slot][g]. After ONE threadgroup_barrier
# for all slots at once, every simdgroup independently reduces totals[slot][0..NG-1] (zero-padded
# to 32 lanes) via simd_sum and metal::precise::rsqrt — eliminating the second barrier and keeping
# threadgroup sizes <= 256 (up to 5-8 resident TGs/core) with coalesced float4 loads and vec4 stores.
_RMS = """
inline float mtplx_sq4(float4 v) {
    float acc = 0.0f;
    acc += v.x * v.x;
    acc += v.y * v.y;
    acc += v.z * v.z;
    acc += v.w * v.w;
    return acc;
}

inline float mtplx_rms_finish(const threadgroup float (*totals)[32], uint slot, uint lane,
                              uint ng, uint width, float eps) {
    const float total = simd_sum(lane < ng ? totals[slot][lane] : 0.0f);
    return metal::precise::rsqrt(total / float(width) + eps);
}

template <typename E>
inline float4 mtplx_load4_f32(const device E* row, uint col, uint width) {
    if (col + 4u <= width) {
        const vec<E, 4> v = *reinterpret_cast<const device vec<E, 4>*>(row + col);
        return float4(float(v.x), float(v.y), float(v.z), float(v.w));
    }
    float4 out = float4(0.0f);
    for (uint i = 0u; i < 4u; ++i) {
        if (col + i < width)
            out[i] = float(row[col + i]);
    }
    return out;
}

template <typename O>
inline void mtplx_store4_norm(device O* dst, uint col, uint width, float4 v, float inv) {
    if (col + 4u <= width) {
        const vec<O, 4> out(
            static_cast<O>(1.0f * (v.x * inv)),
            static_cast<O>(1.0f * (v.y * inv)),
            static_cast<O>(1.0f * (v.z * inv)),
            static_cast<O>(1.0f * (v.w * inv)));
        *reinterpret_cast<device vec<O, 4>*>(dst + col) = out;
    } else {
        for (uint i = 0u; i < 4u; ++i) {
            if (col + i < width)
                dst[col + i] = static_cast<O>(1.0f * (v[i] * inv));
        }
    }
}
"""

CONTROLLER_INPUTS = """
    // One threadgroup (TPG <= 256 threads) a row: source SRC of x (rows, NS, D) and message MSG
    // of msg (rows, NM, D), both float32, into mixed (rows, 2D) in the down product's type M.
    // Coalesced float4 loads, coalesced vec<M,4> stores, 1 barrier total, bit-identical to MLX rms_norm.
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float totals[2][32];
    const device float* x_row = x + (size_t(r) * NS + SRC) * D;
    const device float* m_row = msg + (size_t(r) * NM + MSG) * D;
    float4 xv[CHUNKS];
    float4 mv[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            xv[k] = mtplx_load4_f32(x_row, col, uint(D));
            mv[k] = mtplx_load4_f32(m_row, col, uint(D));
            const float sx = simd_sum(mtplx_sq4(xv[k]));
            const float sm = simd_sum(mtplx_sq4(mv[k]));
            if (lane == 0u) {
                totals[0][g] = sx;
                totals[1][g] = sm;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float eps = as_type<float>(uint(EPS));
    const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
    const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
    device M* dst_x = mixed + size_t(r) * (2u * uint(D));
    device M* dst_m = dst_x + uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            mtplx_store4_norm(dst_x, col, uint(D), xv[k], inv_x);
            mtplx_store4_norm(dst_m, col, uint(D), mv[k], inv_m);
        }
    }
"""

CONTROLLER_RMS_INV = """
    // One threadgroup (TPG <= 256 threads) a row: exact reciprocal RMS (inv_x, inv_m) of source SRC
    // of x (rows, NS, D) and message MSG of msg (rows, NM, D), both float32, into inv (rows, 2) float32.
    // Coalesced float4 loads, 1 barrier total, zero register retention across the barrier, bit-identical
    // to MLX rms_single_row.
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float totals[2][32];
    const device float* x_row = x + (size_t(r) * uint(NS) + uint(SRC)) * uint(D);
    const device float* m_row = msg + (size_t(r) * uint(NM) + uint(MSG)) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 xv = mtplx_load4_f32(x_row, col, uint(D));
            const float4 mv = mtplx_load4_f32(m_row, col, uint(D));
            const float sx = simd_sum(mtplx_sq4(xv));
            const float sm = simd_sum(mtplx_sq4(mv));
            if (lane == 0u) {
                totals[0][g] = sx;
                totals[1][g] = sm;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float eps = as_type<float>(uint(EPS));
        const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
        const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
        if (lane == 0u)
            *reinterpret_cast<device float2*>(inv + size_t(r) * 2u) = float2(inv_x, inv_m);
    }
"""

CONTROLLER_MIX = """
    // One thread a value: (1 - tanh(forget)) * x + tanh(gain) * message, each operation rounded on its own.
    const uint at = thread_position_in_grid.x;
    const uint total = uint(forget_shape[0]) * uint(D);
    if (at >= total)
        return;
    const uint r = at / uint(D);
    const uint c = at % uint(D);
    const float t1 = metal::precise::tanh(forget[at]);
    const float a = 1.0f - t1;
    const float b = a * x[(size_t(r) * NS + SRC) * D + c];
    const float t2 = metal::precise::tanh(gain[at]);
    const float m = t2 * msg[(size_t(r) * NM + MSG) * D + c];
    h[at] = b + m;
"""

# Fused 16-bit/32-bit loop-controller forget/gain matmul + tanh mix for prompt chunks:
# reads stored BF16/FP16/FP32 forget_w and gain_w (D, 64) directly into FP32 simdgroup_float8x8
# accumulators over 32x64 output tiles (4 simdgroups = 128 threads, M1-M5 safe), avoiding both
# FP32 weight widening and intermediate (rows, D) forget/gain DRAM buffers.
CONTROLLER_FG_MIX = """
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint RANK = 64;
    const uint rows = uint(state_shape[0]);
    const uint row0 = threadgroup_position_in_grid.y * BM;
    const uint col0 = threadgroup_position_in_grid.x * BN;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_r = (sg >> 1) * 16;
    const uint sg_c = (sg & 1) * 32;

    threadgroup float st_tile[BM * RANK];    // 8 KB: [32, 64]
    threadgroup float w_tile[BK * BN];       // 8 KB: [32, 64] transposed weights, later gain tile [32, 64]
    threadgroup float f_out[BM * BN];        // 8 KB: [32, 64] forget tile

    // Stage state[row0..row0+31, 0..63] once for both forget and gain products.
    for (uint i = tid; i < BM * RANK; i += 128) {
        const uint lr = i / RANK;
        const uint lk = i % RANK;
        const uint gr = row0 + lr;
        st_tile[i] = gr < rows ? static_cast<float>(state[size_t(gr) * RANK + lk]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 f_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            f_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(fw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(f_acc[0][c], a0, b, f_acc[0][c]);
                simdgroup_multiply_accumulate(f_acc[1][c], a1, b, f_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(f_acc[r][c], f_out + (sg_r + r * 8) * BN + sg_c + c * 8, BN);

    simdgroup_float8x8 g_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            g_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(gw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(g_acc[0][c], a0, b, g_acc[0][c]);
                simdgroup_multiply_accumulate(g_acc[1][c], a1, b, g_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(g_acc[r][c], w_tile + (sg_r + r * 8) * BN + sg_c + c * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < BM * BN; i += 128) {
        const uint lr = i / BN;
        const uint lc = i % BN;
        const uint gr = row0 + lr;
        if (gr < rows) {
            const uint gc = col0 + lc;
            const float t1 = metal::precise::tanh(f_out[i]);
            const float a = 1.0f - t1;
            const float b = a * x[(size_t(gr) * NS + SRC) * D + gc];
            const float t2 = metal::precise::tanh(w_tile[i]);
            const float m = t2 * msg[(size_t(gr) * NM + MSG) * D + gc];
            h[size_t(gr) * D + gc] = b + m;
        }
    }
"""

INPUT_NORMS = """
    // One threadgroup (TPG <= 256 threads) a row and source: source s normed with its gain gs into
    // outs (the stream's type T). The sources are h0, h1, h2 ((rows, D) float32 each) or, PACKED,
    // the NS rows of h0 ((rows, NS, D)). Coalesced float4/vec4 loads & stores, 1 barrier, bit-exact.
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x / uint(NS);
    const uint s = threadgroup_position_in_grid.x % uint(NS);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float totals[1][32];
    const auto src = PACKED ? h0 + size_t(s) * D : (s == 0u ? h0 : s == 1u ? h1 : h2);
    const size_t stride = PACKED ? size_t(NS) * D : size_t(D);
    const auto src_row = src + size_t(r) * stride;
    float4 v[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            v[k] = mtplx_load4_f32(src_row, col, uint(D));
            const float acc = simd_sum(mtplx_sq4(v[k]));
            if (lane == 0u)
                totals[0][g] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), as_type<float>(uint(EPS)));
    const auto gain = s == 0u ? g0 : s == 1u ? g1 : g2;
    device T* dst_row = (s == 0u ? out0 : s == 1u ? out1 : out2) + size_t(r) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            if (col + 4u <= uint(D)) {
                const float4 gv = mtplx_load4_f32(gain, col, uint(D));
                const vec<T, 4> out(
                    static_cast<T>(gv.x * (v[k].x * inv)),
                    static_cast<T>(gv.y * (v[k].y * inv)),
                    static_cast<T>(gv.z * (v[k].z * inv)),
                    static_cast<T>(gv.w * (v[k].w * inv)));
                *reinterpret_cast<device vec<T, 4>*>(dst_row + col) = out;
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    if (col + i < uint(D))
                        dst_row[col + i] = static_cast<T>(static_cast<float>(gain[col + i]) * (v[k][i] * inv));
                }
            }
        }
    }
"""


# Batched 3-controller input norms for attention sources in one launch.
# - Window visits (NS == 1, grid = rows TGs): reads shared x[r, 0, :] and computes its norm ONCE,
#   writing the normalized x half to m0/m1/m2 simultaneously (3x less x DRAM bandwidth + 3x less
#   norm/cast work, only 2 barriers total across 4 disjoint totals slots with zero WAR races).
# - Global visits (NS == 3, grid = rows * 3 TGs): 1 TG per (row, c), 1 barrier, coalesced float4/vec4.
CONTROLLER_INPUTS_3 = """
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));
    threadgroup float totals[4][32];
    if (NS == 1) {
        const uint r = threadgroup_position_in_grid.x;
        const device float* x_row = x + size_t(r) * uint(D);
        const device float* msg_base = msg + size_t(r) * uint(NM) * uint(D);
        const device float* msg0 = msg_base;
        const device float* msg1 = msg_base + uint(D);
        const device float* msg2 = msg_base + 2u * uint(D);
        device M* dst0 = m0 + size_t(r) * (2u * uint(D));
        device M* dst1 = m1 + size_t(r) * (2u * uint(D));
        device M* dst2 = m2 + size_t(r) * (2u * uint(D));
        float4 av[CHUNKS];
        float4 bv[CHUNKS];
        // Phase 1: shared x + msg[0] -> totals[0..1], 1 barrier -> store x to m0/m1/m2 & msg[0] to m0.
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                av[k] = mtplx_load4_f32(x_row, col, uint(D));
                bv[k] = mtplx_load4_f32(msg0, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(av[k]));
                const float sm0 = simd_sum(mtplx_sq4(bv[k]));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
        const float inv_m0 = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                if (col + 4u <= uint(D)) {
                    const vec<M, 4> ox(
                        static_cast<M>(1.0f * (av[k].x * inv_x)),
                        static_cast<M>(1.0f * (av[k].y * inv_x)),
                        static_cast<M>(1.0f * (av[k].z * inv_x)),
                        static_cast<M>(1.0f * (av[k].w * inv_x)));
                    *reinterpret_cast<device vec<M, 4>*>(dst0 + col) = ox;
                    *reinterpret_cast<device vec<M, 4>*>(dst1 + col) = ox;
                    *reinterpret_cast<device vec<M, 4>*>(dst2 + col) = ox;
                } else {
                    for (uint i = 0u; i < 4u; ++i) {
                        if (col + i < uint(D)) {
                            const M ox = static_cast<M>(1.0f * (av[k][i] * inv_x));
                            dst0[col + i] = ox;
                            dst1[col + i] = ox;
                            dst2[col + i] = ox;
                        }
                    }
                }
                mtplx_store4_norm(dst0 + uint(D), col, uint(D), bv[k], inv_m0);
            }
        }
        // Phase 2: msg[1] + msg[2] -> disjoint totals[2..3] (no WAR barrier needed!), 1 barrier -> store.
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                av[k] = mtplx_load4_f32(msg1, col, uint(D));
                bv[k] = mtplx_load4_f32(msg2, col, uint(D));
                const float sm1 = simd_sum(mtplx_sq4(av[k]));
                const float sm2 = simd_sum(mtplx_sq4(bv[k]));
                if (lane == 0u) {
                    totals[2][g] = sm1;
                    totals[3][g] = sm2;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_m1 = mtplx_rms_finish(totals, 2u, lane, NG, uint(D), eps);
        const float inv_m2 = mtplx_rms_finish(totals, 3u, lane, NG, uint(D), eps);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                mtplx_store4_norm(dst1 + uint(D), col, uint(D), av[k], inv_m1);
                mtplx_store4_norm(dst2 + uint(D), col, uint(D), bv[k], inv_m2);
            }
        }
    } else {
        const uint g_id = threadgroup_position_in_grid.x;
        const uint r = g_id / 3u;
        const uint c = g_id % 3u;
        const device float* x_row = x + (size_t(r) * NS + c) * D;
        const device float* m_row = msg + (size_t(r) * NM + c) * D;
        float4 xv[CHUNKS];
        float4 mv[CHUNKS];
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                xv[k] = mtplx_load4_f32(x_row, col, uint(D));
                mv[k] = mtplx_load4_f32(m_row, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(xv[k]));
                const float sm = simd_sum(mtplx_sq4(mv[k]));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
        const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
        device M* dst = (c == 0u ? m0 : (c == 1u ? m1 : m2)) + size_t(r) * (2u * uint(D));
        device M* dst_m = dst + uint(D);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                mtplx_store4_norm(dst, col, uint(D), xv[k], inv_x);
                mtplx_store4_norm(dst_m, col, uint(D), mv[k], inv_m);
            }
        }
    }
"""

# Batched 1-launch reciprocal RMS for all 3 attention controllers into inv (rows, 6) float32:
# layout per row is [inv_x0, inv_m0, inv_x1, inv_m1, inv_x2, inv_m2].
# - Window visits (NS == 1, grid = rows TGs): reads shared x[r, 0, :] and msg[r, 0..2, :] in one
#   pass with 1 barrier total (computing inv_x ONCE and writing it to slots 0, 2, 4).
# - Global visits (NS == 3, grid = rows * 3 TGs): 1 TG per (row, c), 1 barrier total.
CONTROLLER_RMS_INV_3 = """
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));
    threadgroup float totals[4][32];
    if (NS == 1) {
        const uint r = threadgroup_position_in_grid.x;
        const device float* x_row = x + size_t(r) * uint(D);
        const device float* msg_base = msg + size_t(r) * uint(NM) * uint(D);
        const device float* msg0 = msg_base;
        const device float* msg1 = msg_base + uint(D);
        const device float* msg2 = msg_base + 2u * uint(D);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                const float4 vx = mtplx_load4_f32(x_row, col, uint(D));
                const float4 vm0 = mtplx_load4_f32(msg0, col, uint(D));
                const float4 vm1 = mtplx_load4_f32(msg1, col, uint(D));
                const float4 vm2 = mtplx_load4_f32(msg2, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(vx));
                const float sm0 = simd_sum(mtplx_sq4(vm0));
                const float sm1 = simd_sum(mtplx_sq4(vm1));
                const float sm2 = simd_sum(mtplx_sq4(vm2));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm0;
                    totals[2][g] = sm1;
                    totals[3][g] = sm2;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
            const float inv_m0 = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
            const float inv_m1 = mtplx_rms_finish(totals, 2u, lane, NG, uint(D), eps);
            const float inv_m2 = mtplx_rms_finish(totals, 3u, lane, NG, uint(D), eps);
            if (lane == 0u) {
                device float* dst = inv + size_t(r) * 6u;
                *reinterpret_cast<device float2*>(dst + 0u) = float2(inv_x, inv_m0);
                *reinterpret_cast<device float2*>(dst + 2u) = float2(inv_x, inv_m1);
                *reinterpret_cast<device float2*>(dst + 4u) = float2(inv_x, inv_m2);
            }
        }
    } else {
        const uint g_id = threadgroup_position_in_grid.x;
        const uint r = g_id / 3u;
        const uint c = g_id % 3u;
        const device float* x_row = x + (size_t(r) * uint(NS) + c) * uint(D);
        const device float* m_row = msg + (size_t(r) * uint(NM) + c) * uint(D);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                const float4 xv = mtplx_load4_f32(x_row, col, uint(D));
                const float4 mv = mtplx_load4_f32(m_row, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(xv));
                const float sm = simd_sum(mtplx_sq4(mv));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
            const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
            if (lane == 0u) {
                device float* dst = inv + size_t(r) * 6u + size_t(c) * 2u;
                *reinterpret_cast<device float2*>(dst) = float2(inv_x, inv_m);
            }
        }
    }
"""

# Batched 3-controller forget/gain matmul + tanh mix for attention sources in one launch (grid.z = 3).
CONTROLLER_FG_MIX_3 = """
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint RANK = 64;
    const uint rows = uint(s0_shape[0]);
    const uint row0 = threadgroup_position_in_grid.y * BM;
    const uint col0 = threadgroup_position_in_grid.x * BN;
    const uint ctrl = threadgroup_position_in_grid.z;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_r = (sg >> 1) * 16;
    const uint sg_c = (sg & 1) * 32;

    const auto st = ctrl == 0u ? s0 : (ctrl == 1u ? s1 : s2);
    const auto fw = ctrl == 0u ? fw0 : (ctrl == 1u ? fw1 : fw2);
    const auto gw = ctrl == 0u ? gw0 : (ctrl == 1u ? gw1 : gw2);
    auto h = ctrl == 0u ? h0 : (ctrl == 1u ? h1 : h2);
    const uint src = NS == 1 ? 0u : ctrl;

    threadgroup float st_tile[BM * RANK];
    threadgroup float w_tile[BK * BN];
    threadgroup float f_out[BM * BN];

    for (uint i = tid; i < BM * RANK; i += 128) {
        const uint lr = i / RANK;
        const uint lk = i % RANK;
        const uint gr = row0 + lr;
        st_tile[i] = gr < rows ? static_cast<float>(st[size_t(gr) * RANK + lk]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 f_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            f_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(fw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(f_acc[0][c], a0, b, f_acc[0][c]);
                simdgroup_multiply_accumulate(f_acc[1][c], a1, b, f_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(f_acc[r][c], f_out + (sg_r + r * 8) * BN + sg_c + c * 8, BN);

    simdgroup_float8x8 g_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            g_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(gw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(g_acc[0][c], a0, b, g_acc[0][c]);
                simdgroup_multiply_accumulate(g_acc[1][c], a1, b, g_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(g_acc[r][c], w_tile + (sg_r + r * 8) * BN + sg_c + c * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < BM * BN; i += 128) {
        const uint lr = i / BN;
        const uint lc = i % BN;
        const uint gr = row0 + lr;
        if (gr < rows) {
            const uint gc = col0 + lc;
            const float t1 = metal::precise::tanh(f_out[i]);
            const float a = 1.0f - t1;
            const float b = a * x[(size_t(gr) * NS + src) * D + gc];
            const float t2 = metal::precise::tanh(w_tile[i]);
            const float m = t2 * msg[(size_t(gr) * NM + ctrl) * D + gc];
            h[size_t(gr) * D + gc] = b + m;
        }
    }
"""


@lru_cache(maxsize=None)
def _kernel(which):
    spec = {
        "inputs": (["x", "msg"], ["mixed"], CONTROLLER_INPUTS, _RMS),
        "inputs3": (["x", "msg"], ["m0", "m1", "m2"], CONTROLLER_INPUTS_3, _RMS),
        "rms_inv": (["x", "msg"], ["inv"], CONTROLLER_RMS_INV, _RMS),
        "rms_inv3": (["x", "msg"], ["inv"], CONTROLLER_RMS_INV_3, _RMS),
        "mix": (["forget", "gain", "x", "msg"], ["h"], CONTROLLER_MIX, ""),
        "fg_mix": (["state", "fw", "gw", "x", "msg"], ["h"], CONTROLLER_FG_MIX, "#include <metal_simdgroup_matrix>\n"),
        "fg_mix3": (
            ["s0", "s1", "s2", "fw0", "fw1", "fw2", "gw0", "gw1", "gw2", "x", "msg"],
            ["h0", "h1", "h2"],
            CONTROLLER_FG_MIX_3,
            "#include <metal_simdgroup_matrix>\n",
        ),
        "norms": (["h0", "h1", "h2", "g0", "g1", "g2"], ["out0", "out1", "out2"], INPUT_NORMS, _RMS),
    }[which]
    return launch_limits.kernel(name=f"mtplx_inkling_prompt_loop_{which}", input_names=spec[0], output_names=spec[1],
                                source=spec[2], header=spec[3])


def controller_rms_inv(x, source, message, index, eps):
    """float32 ``(rows, 2)``: exact per-row reciprocal RMS ``(inv_x, inv_m)`` for ``x[:, source]``
    and ``message[:, index]`` (``x`` ``(rows, NS, D)``, ``message`` ``(rows, NM, D)``, float32)."""
    if x.ndim != 3 or message.ndim != 3:
        raise ValueError("controller_rms_inv expects 3D x and message")
    if x.dtype != mx.float32 or message.dtype != mx.float32:
        raise ValueError("controller_rms_inv expects float32 x and message")
    rows, ns, width = x.shape
    nm = message.shape[1]
    if rows <= 0 or message.shape[0] != rows or message.shape[-1] != width:
        raise ValueError("controller_rms_inv shape mismatch between x and message")
    if not 1 <= width <= 4096:
        raise ValueError(f"controller_rms_inv width={width} out of range [1, 4096]")
    src_i = int(source)
    msg_i = int(index)
    if not 0 <= src_i < ns:
        raise ValueError(f"controller_rms_inv source={src_i} out of range for NS={ns}")
    if not 0 <= msg_i < nm:
        raise ValueError(f"controller_rms_inv index={msg_i} out of range for NM={nm}")
    tpg = _threads(width)
    (inv,) = _kernel("rms_inv")(
        inputs=[x, message],
        template=[
            ("D", width),
            ("NS", ns),
            ("SRC", src_i),
            ("NM", nm),
            ("MSG", msg_i),
            ("EPS", _f32_bits(eps)),
            ("TPG", tpg),
        ],
        grid=(rows * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, 2)],
        output_dtypes=[mx.float32],
    )
    return inv


def controller_rms_inv_3(x, message, eps):
    """Batched 1-launch float32 ``(rows, 6)`` reciprocal RMS for all 3 attention controllers:
    ``[inv_x0, inv_m0, inv_x1, inv_m1, inv_x2, inv_m2]`` per row."""
    if x.ndim != 3 or message.ndim != 3:
        raise ValueError("controller_rms_inv_3 expects 3D x and message")
    if x.dtype != mx.float32 or message.dtype != mx.float32:
        raise ValueError("controller_rms_inv_3 expects float32 x and message")
    rows, ns, width = x.shape
    nm = message.shape[1]
    if rows <= 0 or message.shape[0] != rows or message.shape[-1] != width:
        raise ValueError("controller_rms_inv_3 shape mismatch between x and message")
    if ns not in (1, 3):
        raise ValueError(f"controller_rms_inv_3 requires NS in (1, 3), got {ns}")
    if nm < 3:
        raise ValueError(f"controller_rms_inv_3 requires NM >= 3, got {nm}")
    if not 1 <= width <= 4096:
        raise ValueError(f"controller_rms_inv_3 width={width} out of range [1, 4096]")
    tpg = _threads(width)
    tgs = rows if ns == 1 else rows * 3
    (inv,) = _kernel("rms_inv3")(
        inputs=[x, message],
        template=[
            ("D", width),
            ("NS", ns),
            ("NM", nm),
            ("EPS", _f32_bits(eps)),
            ("TPG", tpg),
        ],
        grid=(tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, 6)],
        output_dtypes=[mx.float32],
    )
    return inv


def controller_inputs(x, source, message, index, eps, dtype=mx.bfloat16):
    """``dtype`` ``(rows, 2D)``: the controller's concatenated gain-free norms of ``x[:, source]`` and
    ``message[:, index]`` (``x`` ``(rows, NS, D)``, ``message`` ``(rows, NM, D)``, float32), cast as the
    down product's operand is."""
    rows, ns, width = x.shape
    tpg = _threads(width)
    (mixed,) = _kernel("inputs")(
        inputs=[x, message],
        template=[("M", dtype), ("D", width), ("NS", ns), ("SRC", source), ("NM", message.shape[1]),
                  ("MSG", index), ("EPS", _f32_bits(eps)), ("TPG", tpg)],
        grid=(rows * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, 2 * width)],
        output_dtypes=[dtype],
    )
    return mixed


def controller_mix(forget, gain, x, source, message, index):
    """float32 ``(rows, D)``: ``(1 - tanh(forget)) * x[:, source] + tanh(gain) * message[:, index]``."""
    rows, ns, width = x.shape
    (h,) = _kernel("mix")(
        inputs=[forget, gain, x, message],
        template=[("D", width), ("NS", ns), ("SRC", source), ("NM", message.shape[1]), ("MSG", index)],
        grid=(rows * width, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )
    return h


def input_norms(sources, gains, eps, dtype):
    """Each float32 source normed with its gain (``model.norm(h, gain, eps).astype(dtype)``), one launch for up
    to three: ``sources`` a list of ``(rows, D)`` arrays or one ``(rows, NS, D)`` array. Returns a list."""
    packed = isinstance(sources, mx.array)
    if packed:
        rows, ns, width = sources.shape
        hs = [sources] * 3
    else:
        rows, width = sources[0].shape
        ns = len(sources)
        hs = list(sources) + [sources[0]] * (3 - ns)
    gs = list(gains) + [gains[0]] * (3 - len(gains))
    tpg = _threads(width)
    outs = _kernel("norms")(
        inputs=[*hs, *gs],
        template=[("T", dtype), ("D", width), ("NS", ns), ("PACKED", packed), ("EPS", _f32_bits(eps)), ("TPG", tpg)],
        grid=(rows * ns * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, width)] * ns + [(1,)] * (3 - ns),
        output_dtypes=[dtype] * 3,
    )
    return list(outs[:ns])


_STREAMS = (mx.bfloat16, mx.float16)


def served(rows, width, dtype, *arrays):
    """Why the loop glue cannot serve this call, or None."""
    import os

    from .prompt_glue import min_rows

    if rows < min_rows():
        return "rows"
    if os.environ.get("MTPLX_INKLING_PROMPT_KERNELS", "ours").strip().lower() in ("mlx", "0", "off", "stock"):
        return "disabled"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return "cpu"
    if dtype not in _STREAMS or width % 128 or width > 4096:
        return "stream"
    if any(a.dtype not in (*_STREAMS, mx.float32) for a in arrays):
        return "operand"
    return None


def _operand(weight):
    """The type the controller's concatenation is cast to before its down product (``Controller.__call__``)."""
    dtype = getattr(weight, "dtype", None)
    return dtype if dtype in _STREAMS else None


def _fused_fg_enabled():
    import os

    return os.environ.get("MTPLX_INKLING_PROMPT_LOOP_FUSED", "1").strip().lower() not in ("0", "off", "false", "no")


def controller_fg_mix(state, forget_w, gain_w, x, source, message, index):
    """Fused 16-bit/32-bit forget/gain matmul + tanh mix into float32 ``(rows, D)`` in one launch."""
    rows, ns, width = x.shape
    (h,) = _kernel("fg_mix")(
        inputs=[state, forget_w, gain_w, x, message],
        template=[("D", width), ("NS", ns), ("SRC", source), ("NM", message.shape[1]), ("MSG", index)],
        grid=((width // 64) * 128, -(-rows // 32), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )
    return h


def controller(ctrl, x, source, message, index, eps):
    """``model.Controller.__call__(x[:, source], message[:, index], eps)`` as three launches (float32
    ``(rows, D)``): on M5 NAX, ``controller_rms_inv`` + ``controller_down_nax`` (eliminating the
    ``(rows, 2D)`` ``mixed`` DRAM buffer) + ``controller_fg_mix_nax``; otherwise ``controller_inputs``,
    ``controller_down``, and fused ``controller_fg_mix`` reading stored 16-bit forget/gain weights
    directly into FP32 accumulators (or four launches when ``MTPLX_INKLING_PROMPT_LOOP_FUSED=0``)."""
    from ..model import shared_linear

    fused = _fused_fg_enabled()
    state = None
    if fused:
        from . import prompt_loop_nax

        if prompt_loop_nax.down_eligible(x, message, ctrl.down)[0]:
            inv = controller_rms_inv(x, source, message, index, eps)
            state = prompt_loop_nax.controller_down_nax(x, source, message, index, inv, ctrl.down)
    if state is None:
        mixed = controller_inputs(x, source, message, index, eps, _operand(ctrl.down))
        (state,) = shared_linear(mixed, [ctrl.down], "controller_down")
    width = x.shape[-1]
    if (
        fused
        and state.shape[-1] == 64
        and width % 64 == 0
        and ctrl.forget.dtype == ctrl.gain.dtype
        and ctrl.forget.dtype in (*_STREAMS, mx.float32)
    ):
        from . import prompt_loop_nax

        if prompt_loop_nax.eligible(state, ctrl.forget, ctrl.gain, x, message)[0]:
            return prompt_loop_nax.controller_fg_mix_nax(
                state, ctrl.forget, ctrl.gain, x, source, message, index, ctrl.forget.dtype
            )
        return controller_fg_mix(state, ctrl.forget, ctrl.gain, x, source, message, index)
    forget_w = ctrl.forget if ctrl.forget.dtype == mx.float32 else ctrl.forget.astype(mx.float32)
    gain_w = ctrl.gain if ctrl.gain.dtype == mx.float32 else ctrl.gain.astype(mx.float32)
    forget, gain = shared_linear(state.astype(mx.float32), [forget_w, gain_w], "controller_mix")
    return controller_mix(forget, gain, x, source, message, index)


def _one_query_read(partial, closed, query, gain, eps, where):
    """The one-query depth read ``read_blocks(closed, partial, query, eps, True)`` as ``(rows, 1, D)`` float32:
    the read kernel's launch where it serves (``fast/read.py``), else MLX's chain (counted)."""
    from . import prompt_glue

    rows, width = partial.shape[1], partial.shape[-1]
    reason = prompt_glue._unserved(partial, closed, gain, where)
    if reason is None:
        from ..launch_limits import GroupRefused
        from .read import read

        try:
            (out,) = read(partial, closed, query, eps, mode=1)
        except GroupRefused:  # issue #706: above this GPU's thread-group limit for the read's pipeline
            reason = "threadgroup"
        else:
            _count(f"{where}.read.ours")
            return out
    from ..model import read_blocks

    _count(f"{where}.read.mlx.{reason}")
    return read_blocks(closed, partial, query, eps, True).reshape(rows, 1, width)


def controller_inputs_3(x, message, eps, dtype=mx.bfloat16):
    """Batched 1-launch ``controller_inputs`` for all 3 attention controllers."""
    rows, ns, width = x.shape
    tpg = _threads(width)
    tgs = rows if ns == 1 else rows * 3
    return list(
        _kernel("inputs3")(
            inputs=[x, message],
            template=[
                ("M", dtype),
                ("D", width),
                ("NS", ns),
                ("NM", message.shape[1]),
                ("EPS", _f32_bits(eps)),
                ("TPG", tpg),
            ],
            grid=(tgs * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, 2 * width)] * 3,
            output_dtypes=[dtype] * 3,
        )
    )


def controller_fg_mix_3(states, forgets, gains, x, message):
    """Batched 1-launch ``controller_fg_mix`` for all 3 attention controllers."""
    rows, ns, width = x.shape
    return list(
        _kernel("fg_mix3")(
            inputs=[*states, *forgets, *gains, x, message],
            template=[("D", width), ("NS", ns), ("NM", message.shape[1])],
            grid=((width // 64) * 128, -(-rows // 32), 3),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, width)] * 3,
            output_dtypes=[mx.float32] * 3,
        )
    )


def _controllers_batched(ctrls, x, message, eps):
    """Run 3 attention controllers in 3 launches on M5 NAX (1 rms_inv3 + 1 down_nax3 + 1 fg_mix_nax3),
    eliminating the ``(rows, 2D)`` ``mixed3`` DRAM intermediates, or 5 launches otherwise
    (1 inputs3 + 3 down + 1 fg_mix3/nax3)."""
    from ..model import shared_linear
    from . import prompt_loop_nax

    op = _operand(ctrls[0].down)
    width = x.shape[-1]
    if (
        not _fused_fg_enabled()
        or op is None
        or width % 64 != 0
        or any(_operand(c.down) != op for c in ctrls)
        or any(c.forget.dtype != ctrls[0].forget.dtype or c.gain.dtype != ctrls[0].forget.dtype for c in ctrls)
        or ctrls[0].forget.dtype not in (*_STREAMS, mx.float32)
    ):
        return None
    downs = [c.down for c in ctrls]
    if (
        x.shape[1] in (1, 3)
        and message.shape[1] >= 3
        and all(prompt_loop_nax.down_eligible(x, message, d)[0] for d in downs)
    ):
        inv3 = controller_rms_inv_3(x, message, eps)
        states = prompt_loop_nax.controller_down_nax_3(x, message, inv3, downs)
    else:
        mixed3 = controller_inputs_3(x, message, eps, op)
        states = [shared_linear(mixed3[i], [ctrls[i].down], "controller_down")[0] for i in range(3)]
    if any(s.shape[-1] != 64 or s.dtype != states[0].dtype for s in states):
        return None

    if prompt_loop_nax.eligible(states[0], ctrls[0].forget, ctrls[0].gain, x, message)[0]:
        if x.shape[1] in (1, 3) and message.shape[1] >= 3:
            return prompt_loop_nax.controller_fg_mix_nax_3(
                states, [c.forget for c in ctrls], [c.gain for c in ctrls], x, message, ctrls[0].forget.dtype
            )
        return [
            prompt_loop_nax.controller_fg_mix_nax(
                states[i],
                ctrls[i].forget,
                ctrls[i].gain,
                x,
                0 if x.shape[1] == 1 else i,
                message,
                i,
                ctrls[i].forget.dtype,
            )
            for i in range(3)
        ]
    return controller_fg_mix_3(states, [c.forget for c in ctrls], [c.gain for c in ctrls], x, message)


def visit_inputs(layer, x, closed, message):
    """Passes two and three: the visit's attention inputs ``q, k, v`` (``(1, W, D)`` in x's type), each source
    through its controller and its input norm (``model.Layer.__call__``'s statements, same bits), or None when
    this call is not served (counted). ``message``: the visit's ``(1, W, 4, D)`` float32 cross-pass message."""
    rows, width = x.shape[1], x.shape[-1]
    reason = served(rows, width, x.dtype, x, message, *closed)
    if reason is None and (len(layer.controllers) < 4 or layer.attn_query is None
                           or not layer.cfg["attn_res_normalize_values"]):
        reason = "layer"
    if reason is None and any(_operand(c.down) is None for c in layer.controllers[:3]):
        reason = "controller_operand"
    if reason is not None:
        _count(f"attention_sources.mlx.{reason}")
        return None
    from ..launch_limits import GroupRefused

    ms = message.reshape(rows, message.shape[-2], width)
    try:
        if layer.sliding:
            xs = _one_query_read(x, closed, layer.attn_query, layer.qkv_norm[0], layer.eps, "attention_sources")
            picks, gains = (0, 0, 0), [layer.qkv_norm[0]] * 3
        else:
            # the three-query read stays MLX's products (``read_blocks``); its output feeds the controllers
            from ..model import read_blocks

            xs = read_blocks(closed, x, layer.attn_query, layer.eps, True).reshape(rows, 3, width)
            picks, gains = (0, 1, 2), list(layer.qkv_norm)
        hs = _controllers_batched(layer.controllers[:3], xs, ms, layer.eps)
        if hs is None:
            hs = [controller(layer.controllers[i], xs, picks[i], ms, i, layer.eps) for i in range(3)]
        outs = input_norms(hs, gains, layer.eps, x.dtype)
    except GroupRefused:  # issue #706: a launch above this GPU's thread-group limit for its pipeline
        _count("attention_sources.mlx.threadgroup")
        return None
    _count("attention_sources.ours." + ("window" if layer.sliding else "global"))
    return [o.reshape(1, rows, width) for o in outs]


def expert_input(layer, residual, closed, message, dtype):
    """Passes two and three: the expert block's input (``(1, W, D)`` in ``dtype``): the MLP read, the MLP
    controller and the norm (``model.Layer.__call__``'s statements, same bits), or None (counted)."""
    rows, width = residual.shape[1], residual.shape[-1]
    reason = served(rows, width, dtype, residual, message, *closed)
    if reason is None and (len(layer.controllers) < 4 or not layer.cfg["attn_res_normalize_values"]):
        reason = "layer"
    if reason is None and _operand(layer.controllers[3].down) is None:
        reason = "controller_operand"
    if reason is not None:
        _count(f"expert_source.mlx.{reason}")
        return None
    from ..launch_limits import GroupRefused

    ms = message.reshape(rows, message.shape[-2], width)
    try:
        xs = _one_query_read(residual, closed, layer.mlp_query, layer.ffn_norm, layer.eps, "expert_source")
        h = controller(layer.controllers[3], xs, 0, ms, 3, layer.eps)
        (out,) = input_norms([h], [layer.ffn_norm], layer.eps, dtype)
    except GroupRefused:  # issue #706: a launch above this GPU's thread-group limit for its pipeline
        _count("expert_source.mlx.threadgroup")
        return None
    _count("expert_source.ours")
    return out.reshape(1, rows, width)


def global_norms(layer, read, dtype):
    """A global visit's first-pass input norms (``norm(read[..., i, :], qkv_norm[i]).astype(dtype)``) as one
    launch from its ``(1, W, 3, D)`` float32 three-query read, or None (counted)."""
    rows, width = read.shape[1], read.shape[-1]
    reason = served(rows, width, dtype, read, *layer.qkv_norm)
    if reason is None and (read.ndim != 4 or read.shape[2] != 3 or len(layer.qkv_norm) != 3):
        reason = "layer"
    if reason is not None:
        _count(f"global_norms.mlx.{reason}")
        return None
    from ..launch_limits import GroupRefused

    try:
        outs = input_norms(read.reshape(rows, 3, width), list(layer.qkv_norm), layer.eps, dtype)
    except GroupRefused:  # issue #706: above this GPU's thread-group limit for the norms' pipeline
        _count("global_norms.mlx.threadgroup")
        return None
    _count("global_norms.ours")
    return [o.reshape(1, rows, width) for o in outs]
