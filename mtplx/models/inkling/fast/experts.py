"""Inkling 2 Mini expert block (stages D and E of a layer visit) in four launches for a panel.

A visit's tail in RC6 (`model.py` 533-536) is: the MLP norm, the router product, top 8,
the expert input rounding, two gathered quantised products with glue around them, the
combine, the MLP convolution and the residual add: 13 launches, and each verify row
re-reads all eight of its experts. Here the same arithmetic runs in four launches for
1 to 32 rows, and each distinct expert of the panel is read once:

    inputs   RMS norm, bf16 round, router logits, expert input rounding (FP4 / FP8)
    gate_up  top 8 per row, the panel's distinct experts, gate/up product on the native
             codes read in place, capped SwiGLU, per-tile peaks for the down rounding
    down     down-input rounding per (row, expert), down product on the native codes
    combine  outer scale, round, route weight, ordered 8-way sum, MLP convolution with
             the committed tail, 32-bit add with `partial`, cast

Exactness (class A, proven per specialisation by bits against RC6's own statements):
every operation repeats the order of the MLX 0.32.2 kernel RC6 runs there.
  * norm: `rms_single_row` (576 threads of 4 values, fused square-accumulate from zero,
    two levels of `simd_sum`, `precise::rsqrt`, `w * (x * inv)`), then the bf16 cast;
  * router: the one-row `gemv` (bm1 bn8 sm1 sn32 tm4 tn4): blocks of 1024 plus a padded
    tail, per-thread fused multiply-add, shuffle-down tree, then the 8 simdgroup partials
    in order. RC6's 2-8 row projection proves itself against exactly these bits, so the
    logits, and therefore the routing, are identical at every width;
  * top 8, probabilities, input rounding, SwiGLU, combine: RC6's own fused statements
    (`expert_fusion.py`), whose bits RC6 proves against its stock body;
  * products: each (row, expert, output) dot product keeps `gather_qmv`'s lane slices
    (8 values a lane in 256-value blocks for FP4 and FP8 gate-up, 4 a lane in 128-value
    blocks for FP8 down, the half block of FP4 down on lanes 0-15), its statement forms
    (FP4 quads, FP8 one product per value), `scale * accum` then a plain add into the
    lane's sum, and `simd_sum`. Every product of a rounded activation and a code is exact
    in float32, so sharing one decoded weight between the rows that chose its expert
    changes nothing;
  * convolution and residual: `short_conv`'s static form, then one float32 add and a cast.
Row stability holds by construction: no row's arithmetic depends on how many rows a
launch carries.

Kernels are pure: state is read, never written. The caller passes the MLP convolution's
committed tail and gets back the panel's convolution input rows beside the visit output.

Which products serve a width (`products_for`): one row the four launches above; 2 to 8 rows the
panel products (`PANEL`): a route launch writes RC6's routing and a plan of the panel's distinct
experts, then each product threadgroup takes one distinct expert and a tile of output rows and
computes every member pair from the same decoded weights, so each distinct expert is read once
per panel instead of once per pair (a 4-row decode panel names about 19 distinct experts for its
32 pairs). Per pair the arithmetic is MLX's gathered product exactly, so each pair's raw product
is MLX's bit for bit; RC6's SwiGLU and down-input rounding and the combine above are unchanged.
9 to 32 rows take MLX's gathered product with the same glue.
"""

from __future__ import annotations

from functools import lru_cache
import math
import os
import struct
from threading import Lock

import mlx.core as mx
from .. import launch_limits

from mtplx.models.inkling import expert_fusion

HIDDEN = 2304
MIDDLE = 1152
EXPERTS = 128
TOP_K = 8
MAX_ROWS = 32
TILE_GATE_UP = 128    # w13 rows per gate-up threadgroup (64 mid outputs), 8 simdgroups
TILE_DOWN = 128       # w2 rows per down threadgroup, 8 simdgroups

_lock = Lock()
_routes: dict[str, int] = {}


def _count(name):
    with _lock:
        _routes[name] = _routes.get(name, 0) + 1


def route_counts():
    with _lock:
        return dict(_routes)


# ----------------------------------------------------------------------------------------
# Metal text
# ----------------------------------------------------------------------------------------

_HELPERS = """
// MLX fp4.h: e2m1 magnitude through half precision, then the sign (code 8 is -0).
inline float l3_e2m1(uint c) {
    return float(as_type<half>(ushort(((c & 7u) << 9) | ((c & 8u) << 12)))) * 16384.0f;
}
// MLX fp8.h: e4m3 through half precision (0x7F decodes to 480, 0x80 to -0).
inline float l3_e4m3(uint b) {
    return float(as_type<half>(ushort(((b & 127u) << 7) | ((b & 128u) << 8)))) * 256.0f;
}
// MLX fp8.h: e8m0 (code 0 is 2^-127).
inline float l3_e8m0(uint b) {
    return as_type<float>(b == 0u ? 0x400000u : (b << 23));
}
// The same codes without MLX's final power-of-two multiply (x 2^14 for e2m1, x 256 for e4m3).
// Products of rounded activations and codes are exact in float32, so a sum of such products
// is exactly 2^-k times MLX's sum; multiplying the sum by 2^k restores MLX's value bit for bit.
inline float l3_e2m1_raw(uint c) {
    return float(as_type<half>(ushort(((c & 7u) << 9) | ((c & 8u) << 12))));
}
inline float l3_e4m3_raw(uint b) {
    return float(as_type<half>(ushort(((b & 127u) << 7) | ((b & 128u) << 8))));
}

// Eight e2m1 codes of a word (code v in bits 4v..4v+3) as the raw table values, two a half2:
// magnitude bits moved to half bits 9-11, the sign to bit 15 (MLX's fp4.h before its x 2^14).
inline void l3_e2m1x8(uint w, thread float* v) {
    const float2 f04 = float2(as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12)));
    const float2 f15 = float2(as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8)));
    const float2 f26 = float2(as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4)));
    const float2 f37 = float2(as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u)));
    v[0] = f04.x; v[1] = f15.x; v[2] = f26.x; v[3] = f37.x;
    v[4] = f04.y; v[5] = f15.y; v[6] = f26.y; v[7] = f37.y;
}
// Exact 256-entry byte LUT equivalent of l3_e2m1x8: each byte maps two E2M1 nibbles (low, high)
// straight to the exact half2 bit patterns produced by l3_e2m1x8 (1 KB threadgroup memory).
inline void l3_e2m1x8_lut(uint w, threadgroup const half2* lut, thread float* v) {
    const float2 p0 = float2(lut[w & 0xFFu]);
    const float2 p1 = float2(lut[(w >> 8) & 0xFFu]);
    const float2 p2 = float2(lut[(w >> 16) & 0xFFu]);
    const float2 p3 = float2(lut[w >> 24]);
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}
// Four e4m3 codes of a word as the raw table values (MLX's fp8.h before its x 256).
inline void l3_e4m3x4(uint w, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8)));
    const float2 f13 = float2(as_type<half2>(((w & 0x7F007F00u) >> 1) | (w & 0x80008000u)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}

// Gate-up dot products of NM member rows with R consecutive w13 rows (gather_qmv lane slices).
template <int NM, int R, bool NV4>
inline void l3_gate_up_dots(const device uint* wexp, const device uchar* sexp, const device float* values,
                            threadgroup const uint* rows_of, uint m0, uint nb, uint lane,
                            thread float (&out)[4][R]) {
    const device float* xm[NM];
    for (int m = 0; m < NM; ++m) xm[m] = values + rows_of[m0 + m] * 2304 + 8 * lane;
    float res[NM][R];
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
    for (uint b = 0; b < 9; ++b) {
        float xv[NM][8];
        for (int m = 0; m < NM; ++m) {
            const float4 a = *(const device float4*)(xm[m] + 256 * b);
            const float4 c = *(const device float4*)(xm[m] + 256 * b + 4);
            xv[m][0] = a.x; xv[m][1] = a.y; xv[m][2] = a.z; xv[m][3] = a.w;
            xv[m][4] = c.x; xv[m][5] = c.y; xv[m][6] = c.z; xv[m][7] = c.w;
        }
        for (int q = 0; q < R; ++q) {
            const uint n = nb + q;
            if (NV4) {
                const uint word = wexp[n * 288 + 32 * b + lane];
                const float s = l3_e4m3(sexp[n * 144 + 16 * b + lane / 2]);
                float w8[8];
                l3_e2m1x8(word, w8);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    accum += (xv[m][0] * w8[0] + xv[m][1] * w8[1] + xv[m][2] * w8[2] + xv[m][3] * w8[3]);
                    accum += (xv[m][4] * w8[4] + xv[m][5] * w8[5] + xv[m][6] * w8[6] + xv[m][7] * w8[7]);
                    const float full = accum * 16384.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            } else {
                const uint w0 = wexp[n * 576 + 64 * b + 2 * lane];
                const uint w1 = wexp[n * 576 + 64 * b + 2 * lane + 1];
                const float s = l3_e8m0(sexp[n * 72 + 8 * b + lane / 4]);
                float wv[8];
                l3_e4m3x4(w0, wv);
                l3_e4m3x4(w1, wv + 4);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    for (int i = 0; i < 8; ++i) accum += xv[m][i] * wv[i];
                    const float full = accum * 256.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            }
        }
    }
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) out[m][q] = simd_sum(res[m][q]);
}

// Down dot products of NM member inputs (lane-major in threadgroup memory) with R w2 rows.
template <int NM, int R, bool NV4>
inline void l3_down_dots(const device uint* wexp, const device uchar* sexp, threadgroup const float* xs,
                         uint nb, uint lane, thread float (&out)[4][R]) {
    float res[NM][R];
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
    if (NV4) {
        for (uint b = 0; b < 5; ++b) {
            if (b == 4 && lane >= 16) break;
            float xv[NM][8];
            for (int m = 0; m < NM; ++m)
                for (int v = 0; v < 8; ++v) xv[m][v] = xs[m * 1280 + (b * 8 + v) * 32 + lane];
            for (int q = 0; q < R; ++q) {
                const uint n = nb + q;
                const uint word = wexp[n * 144 + 32 * b + lane];
                const float s = l3_e4m3(sexp[n * 72 + 16 * b + lane / 2]);
                float w8[8];
                l3_e2m1x8(word, w8);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    accum += (xv[m][0] * w8[0] + xv[m][1] * w8[1] + xv[m][2] * w8[2] + xv[m][3] * w8[3]);
                    accum += (xv[m][4] * w8[4] + xv[m][5] * w8[5] + xv[m][6] * w8[6] + xv[m][7] * w8[7]);
                    const float full = accum * 16384.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            }
        }
    } else {
        for (uint b = 0; b < 9; ++b) {
            float xv[NM][4];
            for (int m = 0; m < NM; ++m)
                for (int v = 0; v < 4; ++v) xv[m][v] = xs[m * 1280 + (b * 4 + v) * 32 + lane];
            for (int q = 0; q < R; ++q) {
                const uint n = nb + q;
                const uint word = wexp[n * 288 + 32 * b + lane];
                const float s = l3_e8m0(sexp[n * 36 + 4 * b + lane / 8]);
                float wv[4];
                l3_e4m3x4(word, wv);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    for (int i = 0; i < 4; ++i) accum += xv[m][i] * wv[i];
                    const float full = accum * 256.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            }
        }
    }
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) out[m][q] = simd_sum(res[m][q]);
}

// RC6's fused route (expert_fusion ROUTE, fused variant) for one row on one simdgroup.
// Lanes 0..K-1 return the k-th chosen expert and its scaled probability.
inline void l3_route_row(const device float* z, const device float* bias, float scale,
                         float tiny, uint lane, thread uint& e_out, thread float& p_out) {
    float s[4], key[4];
    bool taken[4];
    for (int i = 0; i < 4; ++i) {
        uint e = i * 32 + lane;
        float zz = z[e];
        float y = 1 / (1 + metal::precise::exp(metal::abs(zz)));
        s[i] = (zz < 0) ? y : 1 - y;
        float sb = s[i] + float(bias[e]);
        key[i] = -sb;
        taken[i] = false;
    }
    float chosen = 0, total = 0;
    uint expert = 0;
    for (int k = 0; k < 8; ++k) {
        float best = NAN;
        uint at = 0xffffffffu;
        for (int i = 0; i < 4; ++i)
            if (!taken[i] && fused_before(key[i], i * 32 + lane, best, at)) {
                best = key[i];
                at = i * 32 + lane;
            }
        for (uint d = 16; d > 0; d /= 2) {
            float ob = simd_shuffle_xor(best, d);
            uint oa = simd_shuffle_xor(at, d);
            if (fused_before(ob, oa, best, at)) {
                best = ob;
                at = oa;
            }
        }
        uint slot = at / 32;
        float p = 0;
        for (int i = 0; i < 4; ++i) {
            if (i == int(slot)) p = s[i];
            if (i == int(slot) && lane == at % 32) taken[i] = true;
        }
        p = simd_shuffle(p, at % 32);
        total = p + total;
        if (lane == uint(k)) {
            chosen = p;
            expert = at;
        }
    }
    float denominator = total + tiny;
    float share = chosen / denominator;
    float scaled = share * scale;
    e_out = expert;
    p_out = scaled;
}
"""

# One shared plan: the panel's distinct experts in ascending id, the slot's expert and its
# member rows in ascending row order. Every threadgroup computes it from the same data.
_PLAN = """
    threadgroup uint pl_used[128];
    threadgroup uint pl_info[4];
    threadgroup uint pl_row[W];
    threadgroup uint pl_pair[W];
    // One writer per expert flag (review 2, F5, as in ROUTE_PLAN): thread e scans the W x 8 choices.
    for (uint e = tid; e < 128u; e += NT) {
        uint f = 0u;
        for (uint i = 0; i < uint(W) * 8u; ++i) f |= PAIR_EXPERT(i) == e ? 1u : 0u;
        pl_used[e] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint c = pl_used[4 * lane] + pl_used[4 * lane + 1] + pl_used[4 * lane + 2] + pl_used[4 * lane + 3];
        uint base = simd_prefix_exclusive_sum(c);
        uint total = simd_sum(c);
        if (base <= slot && slot < base + c) {
            uint want = slot - base;
            uint found = 0;
            for (uint q = 0; q < 4; ++q) {
                if (pl_used[4 * lane + q] != 0u) {
                    if (want == 0u) found = 4 * lane + q;
                    want -= 1u;
                }
            }
            pl_info[0] = found;
        }
        if (lane == 0) pl_info[1] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot >= pl_info[1]) return;
    const uint e = pl_info[0];
    if (sg == 0) {
        uint k_hit = 8u;
        if (lane < uint(W)) {
            for (uint k = 0; k < 8u; ++k) if (PAIR_EXPERT(lane * 8u + k) == e) k_hit = k;
        }
        uint has = k_hit < 8u ? 1u : 0u;
        uint at = simd_prefix_exclusive_sum(has);
        if (has != 0u) {
            pl_row[at] = lane;
            pl_pair[at] = lane * 8u + k_hit;
        }
        uint members = simd_sum(has);
        if (lane == 0) pl_info[2] = members;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint M = pl_info[2];
"""

INPUTS = """
    const uint j = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float normed[2304];
    threadgroup float sums[32];
    threadgroup float red[64];
    threadgroup float scratch[32];
    threadgroup float inv_mean[1];
    const float eps = consts[0];
    // This threadgroup's four router rows. A thread owns four columns in each 1,024-wide span of
    // the 2,304; the last span holds 256, so only the first 64 threads reach into it.
    const int col = int(32 * sg + lane) * 4;
    const bool in_last = 2048 + col + 4 <= 2304;
    float wt[3][4][4];
    for (int e = 0; e < 4; ++e) {
        const device float* wrow = router + (4 * j + e) * 2304;
        for (int c = 0; c < 4; ++c) {
            wt[0][e][c] = wrow[col + c];
            wt[1][e][c] = wrow[1024 + col + c];
            wt[2][e][c] = in_last ? wrow[2048 + col + c] : 0.0f;
        }
    }
    if (t < 32) sums[t] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint r = threadgroup_position_in_grid.y;
        const device float* xr = source + r * 2304;
        // The row's sum of squares in the reference norm's order: 576 slices of four values, each
        // summed in index order from zero, 18 sums of 32 slices, then one sum of those (zeros past
        // the 18). This threadgroup has 8 simdgroups, so each takes the partials 8 apart.
        for (uint part = sg; part < 18; part += 8) {
            const device float* four = xr + 4 * (32 * part + lane);
            float sq = 0;
            for (int i = 0; i < 4; i++) {
                const float v = four[i];
                sq += v * v;
            }
            sq = simd_sum(sq);
            if (lane == 0) sums[part] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float row_sq = simd_sum(sums[lane]);
            if (lane == 0) inv_mean[0] = metal::precise::rsqrt(row_sq / 2304.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_mean[0];
        float local = 0;
        bool nan_seen = false;
        for (uint i = t; i < 2304; i += 256) {
            const float xi = xr[i];
            const float wi = float(norm_w[i]);
            const float y = wi * static_cast<float>(xi * inv);
            const float v = float(static_cast<T>(y));     // the stream's 16-bit type, as RC6 casts
            normed[i] = v;
            const float a = abs(v);
            nan_seen = nan_seen || isnan(a);
            local = max(local, a);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Router logits, bit for bit the one-row product's: a thread's sum starts at zero and takes
        // its three spans in order, one product a statement; the 32 lanes meet by halving (16, 8, 4,
        // 2, 1); the eight simdgroups' sums are added in order onto the first.
        float xs[3][4];
        for (int c = 0; c < 4; ++c) {
            xs[0][c] = normed[col + c];
            xs[1][c] = normed[1024 + col + c];
            xs[2][c] = in_last ? normed[2048 + col + c] : 0.0f;
        }
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int span = 0; span < 3; ++span)
            for (int e = 0; e < 4; ++e)
                for (int c = 0; c < 4; ++c)
                    dot[e] += wt[span][e][c] * xs[span][c];
        for (int e = 0; e < 4; ++e)
            for (ushort hop = 16; hop != 0; hop /= 2)
                dot[e] += simd_shuffle_down(dot[e], hop);
        if (lane == 0)
            for (int e = 0; e < 4; ++e) red[sg * 8 + e] = dot[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            for (int e = 0; e < 4; ++e) {
                float total = dot[e];
                for (int s = 1; s < 8; ++s) total += red[s * 8 + e];
                logits[r * 128 + 4 * j + e] = total;
            }
        }
        // Expert input rounding: RC6's per-lane quantiser on 32 consecutive values a simdgroup.
#if FP4
        const float peak = fused_row_peak(local, nan_seen, scratch, sg, lane, 8);
        if (j == 0 && t == 0) outer[r] = peak / 1536.0f;
#else
        const float peak = 0.0f;
#endif
        if (sg < 3) {
            const uint g = j + 32 * sg;
            if (g < 72) {
                const uint i = 32 * g + lane;
                values[r * 2304 + i] = fused_quantize<bool(FP4)>(normed[i], peak, lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# The inputs launch for a panel, the router read once: threadgroup j owns router rows 4j .. 4j+3 for
# every row of the panel (INPUTS gives each row its own 32 threadgroups, so a W-row panel read the
# 1.2 MB router W times, and its threadgroups held a whole normed row each). A thread keeps its
# router values in registers and computes, per panel row, the twelve normed values its router
# columns need (the same statement as INPUTS: the weight times the input times the inverse root
# mean square, rounded to the stream's type); the sums of squares, the router sums and the
# rounding of each value are INPUTS's, in the same order, on the same lanes. The row peak is the
# maximum of |normed| over all 2,304 values, taken here over the threads' router columns (the same
# set: max is exact), with INPUTS's NaN rule.
INPUTS_ROWS = """
    const uint j = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint RG = W < 4 ? W : 4;             // rows whose router sums a thread runs side by side
    threadgroup float sums[W * 32];
    threadgroup float inv_mean[W];
    threadgroup float red[W * 32];
    threadgroup float tpeak[W * 8];
    const float eps = consts[0];
    const int col = int(32 * sg + lane) * 4;
    const bool in_last = 2048 + col + 4 <= 2304;
    float wt[3][4][4];
    for (int e = 0; e < 4; ++e) {
        const device float* wrow = router + (4 * j + e) * 2304;
        for (int c = 0; c < 4; ++c) {
            wt[0][e][c] = wrow[col + c];
            wt[1][e][c] = wrow[1024 + col + c];
            wt[2][e][c] = in_last ? wrow[2048 + col + c] : 0.0f;
        }
    }
    for (uint i = t; i < uint(W) * 32u; i += 256u) sums[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each row's 18 sums of 32 slices of four values (INPUTS's order), spread over the simdgroups.
    for (uint job = sg; job < uint(W) * 18u; job += 8u) {
        const uint r = job / 18u, part = job % 18u;
        const device float* four = source + r * 2304 + 4 * (32 * part + lane);
        float sq = 0;
        for (int i = 0; i < 4; i++) {
            const float v = four[i];
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0) sums[r * 32 + part] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < uint(W); r += 8u) {
        const float row_sq = simd_sum(sums[r * 32 + lane]);
        if (lane == 0) inv_mean[r] = metal::precise::rsqrt(row_sq / 2304.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Router sums, RG rows side by side (independent chains; each row's sums in INPUTS's order).
    for (uint r0 = 0; r0 < uint(W); r0 += RG) {
        float xs[RG][3][4];
        float local[RG];
        bool nan_seen[RG];
        for (uint g = 0; g < RG; ++g) {
            local[g] = 0;
            nan_seen[g] = false;
            const uint r = min(r0 + g, uint(W) - 1);
            const float inv = inv_mean[r];
            const device float* xr = source + r * 2304;
            for (int span = 0; span < 3; ++span) {
                for (int c = 0; c < 4; ++c) {
                    float v = 0.0f;
                    if (span < 2 || in_last) {
                        const int i = 1024 * span + col + c;
                        const float xi = xr[i];
                        const float wi = float(norm_w[i]);
                        const float y = wi * static_cast<float>(xi * inv);
                        v = float(static_cast<T>(y));
                        const float a = abs(v);
                        nan_seen[g] = nan_seen[g] || isnan(a);
                        local[g] = max(local[g], a);
                    }
                    xs[g][span][c] = v;
                }
            }
        }
        for (uint g = 0; g < RG; ++g) {
            const uint r = r0 + g;
            float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int span = 0; span < 3; ++span)
                for (int e = 0; e < 4; ++e)
                    for (int c = 0; c < 4; ++c)
                        dot[e] += wt[span][e][c] * xs[g][span][c];
            for (int e = 0; e < 4; ++e)
                for (ushort hop = 16; hop != 0; hop /= 2)
                    dot[e] += simd_shuffle_down(dot[e], hop);
            const float m = simd_max(local[g]);
            const bool n = simd_any(nan_seen[g]);
            if (r < uint(W) && lane == 0) {
                for (int e = 0; e < 4; ++e) red[(r * 4 + e) * 8 + sg] = dot[e];
                tpeak[r * 8 + sg] = n ? NAN : m;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = t; q < uint(W) * 4u; q += 256u) {
        const uint r = q / 4u, e = q % 4u;
        float total = red[(r * 4 + e) * 8];
        for (int s = 1; s < 8; ++s) total += red[(r * 4 + e) * 8 + s];
        logits[r * 128 + 4 * j + e] = total;
    }
#if FP4
    if (j == 0)
        for (uint r = t; r < uint(W); r += 256u) {
            float peak = 0;
            bool any = false;
            for (uint s = 0; s < 8; ++s) {
                any = any || isnan(tpeak[r * 8 + s]);
                peak = max(peak, tpeak[r * 8 + s]);
            }
            outer[r] = (any ? NAN : peak) / 1536.0f;
        }
#endif
    // Input rounding: this threadgroup's (row, 32-value group) jobs spread over the simdgroups.
    for (uint job = sg; job < uint(W) * 3u; job += 8u) {
        const uint r = job / 3u;
        const uint g = j + 32 * (job % 3u);
        if (g < 72) {
#if FP4
            float peak = 0;
            bool any = false;
            for (uint s = 0; s < 8; ++s) {
                any = any || isnan(tpeak[r * 8 + s]);
                peak = max(peak, tpeak[r * 8 + s]);
            }
            peak = any ? NAN : peak;
#else
            const float peak = 0.0f;
#endif
            const uint i = 32 * g + lane;
            const float xi = source[r * 2304 + i];
            const float wi = float(norm_w[i]);
            const float y = wi * static_cast<float>(xi * inv_mean[r]);
            const float v = float(static_cast<T>(y));
            values[r * 2304 + i] = fused_quantize<bool(FP4)>(v, peak, lane);
        }
    }
"""

GATE_UP = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint pe[W * 8];
    threadgroup float pp[W * 8];
    for (uint r = sg; r < uint(W); r += S) {
        uint ex; float pr;
        l3_route_row(logits + r * 128, bias, rconsts[0], rconsts[1], lane, ex, pr);
        if (lane < 8) {
            pe[r * 8 + lane] = ex;
            pp[r * 8 + lane] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define PAIR_EXPERT(i) pe[(i)]
""" + _PLAN + """
#undef PAIR_EXPERT
    if (tile == 0 && slot == 0) {
        for (uint i = tid; i < uint(W) * 8u; i += NT) {
            experts_out[i] = pe[i];
            prob_out[i] = pp[i];
        }
    }
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4
    const float eo = expert_outer[e];
#endif
    threadgroup float tpk[S * 32];
    threadgroup uint tnan[S * 32];
    for (uint i = tid; i < S * 32u; i += NT) { tpk[i] = 0.0f; tnan[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NB = TILE / R;
    for (uint it = sg; it < M * NB; it += S) {
        const uint m = it % M;
        const uint nb = tile * TILE + (it / M) * R;
        float res[4][R];
        for (uint q = 0; q < R; ++q) res[0][q] = 0.0f;
        l3_gate_up_dots<1, R, bool(FP4)>(wexp, sexp, values, pl_row, m, nb, lane, res);
        // Capped SwiGLU (RC6 SWIGLU statements); lane jj takes mid nb/2 + jj of member m.
        float graw = 0, uraw = 0;
        for (uint jj = 0; jj < R / 2; ++jj)
            if (lane == jj) { graw = res[0][2 * jj]; uraw = res[0][2 * jj + 1]; }
        const bool active = lane < R / 2;
        float hv = 0.0f;
        if (active) {
            const uint pair = pl_pair[m];
#if FP4
            const float scale = row_outer[pl_row[m]] * eo;
            const float gs = graw * scale;
            const float us = uraw * scale;
            const T gq = static_cast<T>(gs);
            const T uq = static_cast<T>(us);
#else
            const T gq = static_cast<T>(graw);
            const T uq = static_cast<T>(uraw);
#endif
            const float gate = float(gq);
            const float up = float(uq);
            const float gcap = static_cast<float>(GATE_CAP);
            const float ucap = static_cast<float>(UP_CAP);
            const float t1 = gate / gcap;
            const float t2 = metal::precise::tanh(t1);
            const float t3 = gcap * t2;
            const float y = 1 / (1 + metal::exp(metal::abs(gate)));
            const float t4 = (gate < 0) ? y : 1 - y;
            const float t5 = t3 * t4;
            const float t6 = up / ucap;
            const float t7 = metal::precise::tanh(t6);
            const float t8 = ucap * t7;
            const float t9 = t5 * t8;
            const T mid = static_cast<T>(t9);
            h[pair * 1152 + nb / 2 + lane] = mid;
            hv = float(mid);
        }
        const float a = active ? abs(hv) : 0.0f;
        const float top = simd_max(a);
        const bool bad = simd_any(active && isnan(a));
        if (lane == 0) {
            tpk[sg * 32 + m] = max(tpk[sg * 32 + m], top);
            tnan[sg * 32 + m] = tnan[sg * 32 + m] | (bad ? 1u : 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = tid; m < M; m += NT) {
        float best = 0.0f;
        bool any = false;
        for (uint s2 = 0; s2 < S; ++s2) {
            best = max(best, tpk[s2 * 32 + m]);
            any = any || tnan[s2 * 32 + m] != 0u;
        }
        peaks[pl_pair[m] * NTILE + tile] = any ? NAN : best;
    }
"""

DOWN = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
#define PAIR_EXPERT(i) experts_in[(i)]
""" + _PLAN + """
#undef PAIR_EXPERT
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
    threadgroup float xs[MC * 1280];
    threadgroup float tpeak[MC];
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
        if (tid < mc) {
            const uint pair = pl_pair[m0 + tid];
            float best = 0.0f;
            bool any = false;
            for (uint i = 0; i < uint(NTILE13); ++i) {
                const float v = peaks[pair * NTILE13 + i];
                any = any || isnan(v);
                best = max(best, v);
            }
            const float peak = any ? NAN : best;
            tpeak[tid] = peak;
#if FP4
            if (tile == 0) mid_outer[pair] = peak / 1536.0f;
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The down input of each member, rounded as RC6 rounds it, laid out lane-major.
        for (uint m = 0; m < mc; ++m) {
            const uint pair = pl_pair[m0 + m];
#if FP4
            const float peak = tpeak[m];
#else
            const float peak = 0.0f;
#endif
            for (uint g = sg; g < 36; g += S) {
                const uint i = 32 * g + lane;
                const float hv = float(h[pair * 1152 + i]);
                const float qv = fused_quantize<bool(FP4)>(hv, peak, lane);
#if FP4
                const uint b = i / 256, l = (i % 256) / 8, v = i % 8;
                xs[m * 1280 + (b * 8 + v) * 32 + l] = qv;
#else
                const uint b = i / 128, l = (i % 128) / 4, v = i % 4;
                xs[m * 1280 + (b * 4 + v) * 32 + l] = qv;
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint NB = TILE / R;
        for (uint it = sg; it < mc * NB; it += S) {
            const uint ml = it % mc;
            const uint nb = tile * TILE + (it / mc) * R;
            float res[4][R];
            for (uint q = 0; q < R; ++q) res[0][q] = 0.0f;
            l3_down_dots<1, R, bool(FP4)>(wexp, sexp, xs + ml * 1280, nb, lane, res);
            for (uint q = 0; q < R; ++q)
                if (lane == q) raw[pl_pair[m0 + ml] * 2304 + nb + q] = res[0][q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

COMBINE = """
    const uint c = thread_position_in_grid.x;
    if (c >= 2304) return;
    float h0 = tail[0 * tail_strides[0] + c * tail_strides[1]];
    float h1 = tail[1 * tail_strides[0] + c * tail_strides[1]];
    float h2 = tail[2 * tail_strides[0] + c * tail_strides[1]];
    const float w0 = conv_w[0 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w1 = conv_w[1 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w2 = conv_w[2 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w3 = conv_w[3 * conv_w_strides[0] + c * conv_w_strides[1]];
    for (uint r = 0; r < uint(W); ++r) {
        float acc = 0;
        for (int k = 0; k < 8; ++k) {
            const uint p = r * 8 + k;
            const float v = raw[p * 2304 + c];
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            const float vs = v * scale;
            const T q = static_cast<T>(vs);
#else
            const T q = static_cast<T>(v);
#endif
            const float w = float(q) * prob[p];
            const float u = w + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = float(routed);
        rows[r * 2304 + c] = x3;
        float cacc = 0.0f;
#if CONV_FORM == 0
        cacc += h0 * w0;
        cacc += h1 * w1;
        cacc += h2 * w2;
        cacc += x3 * w3;
#else
        cacc = metal::fma(h0, w0, cacc);
        cacc = metal::fma(h1, w1, cacc);
        cacc = metal::fma(h2, w2, cacc);
        cacc = metal::fma(x3, w3, cacc);
#endif
        const float total = x3 + cacc;
        const float value = total / as_type<float>(uint(DIVISOR));
        const T conv = static_cast<T>(value);
        const float sum = partial[r * partial_strides[0] + c * partial_strides[1]] + float(conv);
        out[r * 2304 + c] = static_cast<T>(sum);
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
"""


# The combine for a panel, rows side by side: a threadgroup owns COLS columns of every row; a thread
# makes its (row, column)'s routed value (COMBINE's ordered 8-way sum, the same statements), shares
# it, then takes the convolution over positions r-3 .. r from its neighbours' routed values (the
# committed tail before row 0), as COMBINE does walking the rows. COMBINE gave one thread all rows
# of its column: 36 threadgroups whatever the width.
COMBINE_ROWS = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint cl = tid % uint(COLS);
    const uint r = tid / uint(COLS);
    const uint c = threadgroup_position_in_grid.x * uint(COLS) + cl;
    threadgroup float xrow[W * COLS];
    float acc = 0;
    for (int k = 0; k < 8; ++k) {
        const uint p = r * 8 + k;
        const float v = raw[p * 2304 + c];
#if FP4
        const float scale = mid_outer[p] * expert_outer[experts[p]];
        const float vs = v * scale;
        const T q = static_cast<T>(vs);
#else
        const T q = static_cast<T>(v);
#endif
        const float w = float(q) * prob[p];
        const float u = w + 0.0f;
        acc = u + acc;
    }
    const T routed = static_cast<T>(acc);
    const float x3 = float(routed);
    rows[r * 2304 + c] = x3;
    xrow[r * COLS + cl] = x3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float h[3];
    for (int d = 0; d < 3; ++d) {
        const int pr = int(r) - 3 + d;
        h[d] = pr >= 0 ? xrow[uint(pr) * COLS + cl] : tail[uint(3 + pr) * tail_strides[0] + c * tail_strides[1]];
    }
    const float w0 = conv_w[0 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w1 = conv_w[1 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w2 = conv_w[2 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w3 = conv_w[3 * conv_w_strides[0] + c * conv_w_strides[1]];
    float cacc = 0.0f;
#if CONV_FORM == 0
    cacc += h[0] * w0;
    cacc += h[1] * w1;
    cacc += h[2] * w2;
    cacc += x3 * w3;
#else
    cacc = metal::fma(h[0], w0, cacc);
    cacc = metal::fma(h[1], w1, cacc);
    cacc = metal::fma(h[2], w2, cacc);
    cacc = metal::fma(x3, w3, cacc);
#endif
    const float total = x3 + cacc;
    const float value = total / as_type<float>(uint(DIVISOR));
    const T conv = static_cast<T>(value);
    const float sum = partial[r * partial_strides[0] + c * partial_strides[1]] + float(conv);
    out[r * 2304 + c] = static_cast<T>(sum);
"""


def _rewrite_once(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise AssertionError(f"expected one {old!r} in the kernel text")
        text = text.replace(old, new)
    return text


#: Several streams' panels side by side (``fast.shared``): COMBINE_ROWS with each row's convolution taking its
#: three earlier inputs from its own stream's panel rows or, before them, its own stream's committed tail
#: (``seg``: a row's stream in the high half, its place in its stream's panel in the low half; the tails stacked
#: ``(S * 3, 2304)``). The same statements on the same values, so each row's bits are its stream's alone.
COMBINE_ROWS_STREAMS = _rewrite_once(COMBINE_ROWS, [
    ("""    float h[3];
    for (int d = 0; d < 3; ++d) {
        const int pr = int(r) - 3 + d;
        h[d] = pr >= 0 ? xrow[uint(pr) * COLS + cl] : tail[uint(3 + pr) * tail_strides[0] + c * tail_strides[1]];
    }""",
     """    float h[3];
    const uint seg_word = seg[r];
    const int seg_row = int(seg_word & 0xFFFFu);
    const uint seg_tail = (seg_word >> 16) * 3u;
    for (int d = 0; d < 3; ++d) {
        const int back = seg_row - 3 + d;
        h[d] = back >= 0 ? xrow[uint(int(r) - 3 + d) * COLS + cl]
                         : tail[(seg_tail + uint(3 + back)) * tail_strides[0] + c * tail_strides[1]];
    }"""),
])


# Panels of 2 to 8 rows: each distinct expert of the panel read once. A route launch writes
# RC6's routing and a plan (distinct experts ascending; each one's member rows and pairs in row
# order); each product threadgroup takes one (distinct expert, tile of output rows) and computes
# every member from the same decoded weights. Per (pair, output) the arithmetic is MLX 0.32.2's
# gathered product exactly (`fp_qmv_impl` / `fp_qmv_fast_impl` lane slices, statement forms,
# simd_sum), so each pair's raw product equals the gathered product's bit for bit; codes are
# decoded straight into half bit patterns (two codes a half2), the values the byte tables hold.
PLAN_STRIDE = 18   # per slot: expert, members, member rows[8], member pairs[8]
PANEL_ROWS = 8     # widest panel the plan describes (an expert has at most one member a row)
#: The plan of a wide panel (9 to MAX_ROWS rows, a copy round's verify): the same slots with room
#: for MAX_ROWS members, member rows at 2 and member pairs at WIDE_PAIRS_AT.
WIDE_PAIRS_AT = 2 + MAX_ROWS
PLAN_STRIDE_WIDE = 2 + 2 * MAX_ROWS

ROUTE_PLAN = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint pe[W * 8];
    threadgroup uint used[128];
    threadgroup uint slot_of[128];
    for (uint r = sg; r < uint(W); r += 8u) {
        uint ex;
        float pr;
        l3_route_row(logits + r * 128, bias, rconsts[0], rconsts[1], lane, ex, pr);
        if (lane < 8u) {
            pe[r * 8 + lane] = ex;
            experts[r * 8 + lane] = ex;
            prob[r * 8 + lane] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One writer per expert flag (thread e scans the panel's W x 8 choices for e), so no
    // two threads store to one flag, even when every row picks the same experts.
    for (uint e = tid; e < 128u; e += 256u) {
        uint f = 0u;
        for (uint i = 0; i < uint(W) * 8u; ++i) f |= pe[i] == e ? 1u : 0u;
        used[e] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint c[4];
        uint mine = 0;
        for (int q = 0; q < 4; ++q) {
            c[q] = used[4 * lane + q];
            mine += c[q];
        }
        uint at = simd_prefix_exclusive_sum(mine);
        const uint total = simd_sum(mine);
        for (int q = 0; q < 4; ++q) {
            if (c[q] != 0u) {
                slot_of[4 * lane + q] = at;
                plan[1 + at * PLAN_STRIDE] = 4 * lane + q;
                at += 1u;
            }
        }
        if (lane == 0) plan[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < uint(W) * 8u; p += 256u) {
        const uint e = pe[p];
        uint before = 0, after = 0;
        for (uint q = 0; q < uint(W) * 8u; ++q) {
            const uint same = pe[q] == e ? 1u : 0u;
            before += q < p ? same : 0u;
            after += q > p ? same : 0u;
        }
        const uint base = 1 + slot_of[e] * PLAN_STRIDE;
        plan[base + 2 + before] = p / 8u;
        plan[base + 10 + before] = p;
        if (after == 0u) plan[base + 1] = before + 1u;
    }
"""

# A wide panel's plan: the same launch, each slot's member pairs at WIDE_PAIRS_AT (an expert may
# have a member in every one of up to MAX_ROWS rows). The 2-8 row plan's text stays as it is.
ROUTE_PLAN_WIDE = ROUTE_PLAN.replace("plan[base + 10 + before] = p;", "plan[base + PAIRS_AT + before] = p;")
assert ROUTE_PLAN_WIDE.count("PAIRS_AT") == 1

PANEL = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    if (slot >= plan[0]) return;
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4 && LUT
    threadgroup half2 l3_nvfp4_lut[256];
    {
        const uint tid_ = thread_position_in_threadgroup.x;
        for (uint b_ = tid_; b_ < 256u; b_ += uint(S) * 32u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            l3_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for (uint st = 0; st < RPS / R; ++st) {
        const uint n0 = tile * (S * RPS) + sg * RPS + st * R;
        for (uint m0 = 0; m0 < M; m0 += MC) {
            const uint mc = min(uint(MC), M - m0);
            float res[MC][R];
            for (int m = 0; m < MC; ++m)
                for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
            for (uint b = 0; b < NBLK; ++b) {
#if HALF_LAST
                if (b == NBLK - 1 && lane >= 16) break;
#endif
                float wv[R][NV];
                float sv[R];
                for (int q = 0; q < R; ++q) {
                    const uint n = n0 + q;
                    const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
#if FP4
                    sv[q] = l3_e4m3(sb) * SFOLD;
#if LUT
                    l3_e2m1x8_lut(wexp[n * CW + 32 * b + lane], l3_nvfp4_lut, wv[q]);
#else
                    l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv[q]);
#endif
#else
                    sv[q] = l3_e8m0(sb) * SFOLD;
                    for (int j = 0; j < WPL; ++j)
                        l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv[q] + 4 * j);
#endif
                }
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float xv[NV];
#if XH
                        // NVFP4 activations stored as float16 (exact: e2m1 x e4m3, at most 6 significant
                        // bits, between 2^-10 and 2,688): a lane's 8 values in one 16-byte load.
                        const device half* xr = xin + ps[XSEL + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const uint4 u = *(const device uint4*)xr;
                        const float2 h0 = float2(as_type<half2>(u.x)), h1 = float2(as_type<half2>(u.y));
                        const float2 h2 = float2(as_type<half2>(u.z)), h3 = float2(as_type<half2>(u.w));
                        xv[0] = h0.x; xv[1] = h0.y; xv[2] = h1.x; xv[3] = h1.y;
                        xv[4] = h2.x; xv[5] = h2.y; xv[6] = h3.x; xv[7] = h3.y;
#else
                        const device float* xr = xin + ps[XSEL + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const float4 a = *(const device float4*)xr;
                        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
#if NV == 8
                        const float4 c = *(const device float4*)(xr + 4);
                        xv[4] = c.x; xv[5] = c.y; xv[6] = c.z; xv[7] = c.w;
#endif
#endif
                        for (int q = 0; q < R; ++q) {
                            float accum = 0;
#if FP4
                            accum += (xv[0] * wv[q][0] + xv[1] * wv[q][1] + xv[2] * wv[q][2] + xv[3] * wv[q][3]);
                            accum += (xv[4] * wv[q][4] + xv[5] * wv[q][5] + xv[6] * wv[q][6] + xv[7] * wv[q][7]);
#else
                            for (int i = 0; i < NV; ++i) accum += xv[i] * wv[q][i];
#endif
#if FOLD
                            const float tt = sv[q] * accum;
#else
                            const float full = accum * POW;
                            const float tt = sv[q] * full;
#endif
                            res[m][q] = res[m][q] + tt;
                        }
                    }
                }
            }
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const uint pair = ps[10 + m0 + m];
                    for (int q = 0; q < R; ++q) {
                        const float v = simd_sum(res[m][q]);
                        if (lane == uint(q)) raw[pair * 2304 + n0 + q] = v;
                    }
                }
            }
        }
    }
"""

# A wide panel (9 to MAX_ROWS rows): the same products over the wide plan, whose member pairs sit
# at PAIRS_AT (XSEL is 2 for gate-up, member rows, and PAIRS_AT for down, member pairs). Each
# member's arithmetic is the same statement sequence whatever the member count, so every pair's
# raw product is MLX's gathered product bit for bit, as for 2 to 8 rows.
PANEL_WIDE = PANEL.replace("const uint pair = ps[10 + m0 + m];", "const uint pair = ps[PAIRS_AT + m0 + m];")
assert PANEL_WIDE.count("PAIRS_AT") == 1

# Prompt chunks: the same products for pairs sorted by expert (the stock body's sort). The
# threadgroup of expert e finds its members, a contiguous run of the sorted pairs, by binary
# search, and writes each member's raw product at its sorted position.
PANEL_PROMPT = (PANEL
                .replace("""    if (slot >= plan[0]) return;
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];""", """    const uint e = slot;
    uint lo = 0;
    for (uint a = 0, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] < e) a = mid + 1; else z = mid;
        lo = a;
    }
    uint hi = lo;
    for (uint a = lo, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] <= e) a = mid + 1; else z = mid;
        hi = a;
    }
    if (hi == lo) return;
    const uint M = hi - lo;""")
                .replace("ps[XSEL + m0 + m] * K", "sorted_rows[lo + m0 + m] * K")
                .replace("const uint pair = ps[10 + m0 + m];", "const uint pair = lo + m0 + m;"))
assert PANEL_PROMPT.count("sorted_rows[lo + m0 + m]") == 2 and "ps[" not in PANEL_PROMPT

# Prompt chunks name about 32 pairs an expert. Here the loop runs blocks outside rows: each
# block's inputs of a chunk of MC members sit in registers while every row of the simdgroup is
# decoded once and applied to all of them, so an input slice is loaded once for RPS rows.
PANEL_PROMPT2 = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint e = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    uint lo = 0;
    for (uint a = 0, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] < e) a = mid + 1; else z = mid;
        lo = a;
    }
    uint hi = lo;
    for (uint a = lo, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] <= e) a = mid + 1; else z = mid;
        hi = a;
    }
    if (hi == lo) return;
    const uint M = hi - lo;
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
    const uint n0 = tile * (S * RPS) + sg * RPS;
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
        float res[MC][RPS];
        for (int m = 0; m < MC; ++m)
            for (int q = 0; q < RPS; ++q) res[m][q] = 0.0f;
        for (uint b = 0; b < NBLK; ++b) {
            float xv[MC][NV];
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const device float* xr = xin + sorted_rows[lo + m0 + m] * K + (32 * NV) * b + NV * lane;
                    const float4 a = *(const device float4*)xr;
                    xv[m][0] = a.x; xv[m][1] = a.y; xv[m][2] = a.z; xv[m][3] = a.w;
#if NV == 8
                    const float4 c = *(const device float4*)(xr + 4);
                    xv[m][4] = c.x; xv[m][5] = c.y; xv[m][6] = c.z; xv[m][7] = c.w;
#endif
                }
            }
            for (int q = 0; q < RPS; ++q) {
                const uint n = n0 + q;
                const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
                float wv[NV];
#if FP4
                const float sv = l3_e4m3(sb) * SFOLD;
                l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv);
#else
                const float sv = l3_e8m0(sb) * SFOLD;
                for (int j = 0; j < WPL; ++j)
                    l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv + 4 * j);
#endif
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float accum = 0;
#if FP4
                        accum += (xv[m][0] * wv[0] + xv[m][1] * wv[1] + xv[m][2] * wv[2] + xv[m][3] * wv[3]);
                        accum += (xv[m][4] * wv[4] + xv[m][5] * wv[5] + xv[m][6] * wv[6] + xv[m][7] * wv[7]);
#else
                        for (int i = 0; i < NV; ++i) accum += xv[m][i] * wv[i];
#endif
#if FOLD
                        const float tt = sv * accum;
#else
                        const float full = accum * POW;
                        const float tt = sv * full;
#endif
                        res[m][q] = res[m][q] + tt;
                    }
                }
            }
        }
        for (uint m = 0; m < uint(MC); ++m) {
            if (m < mc) {
                const uint pair = lo + m0 + m;
                for (int q = 0; q < RPS; ++q) {
                    const float v = simd_sum(res[m][q]);
                    if (lane == uint(q)) raw[pair * 2304 + n0 + q] = v;
                }
            }
        }
    }
"""

# Per (product, fp4): K, words a row, scale bytes a row, values a lane, words a lane, blocks,
# lanes per scale byte, and the power of two the decoded codes leave out (MLX's dispatch:
# gate-up NVFP4 and both MXFP8 down use `fp_qmv_impl`, gate-up MXFP8 `fp_qmv_fast_impl`).
PANEL_GEOMETRY = {
    ("gu", True): dict(K=2304, CW=288, SW=144, NV=8, WPL=1, NBLK=9, SPL=2, POW="16384.0f"),
    ("gu", False): dict(K=2304, CW=576, SW=72, NV=8, WPL=2, NBLK=9, SPL=4, POW="256.0f"),
    ("dn", True): dict(K=1152, CW=144, SW=72, NV=8, WPL=1, NBLK=5, SPL=2, POW="16384.0f"),
    ("dn", False): dict(K=1152, CW=288, SW=36, NV=4, WPL=1, NBLK=9, SPL=8, POW="256.0f"),
}

def _header(extra=""):
    return expert_fusion.HEADER + "constexpr constant int THREADS = 384;\n" + _HELPERS + extra


@lru_cache(maxsize=None)
def _divisor_bits(size=4):
    return struct.unpack("<I", struct.pack("<f", math.sqrt(size + 1)))[0]


@lru_cache(maxsize=None)
def _kernel(stage, fp4, defines=()):
    """One kernel object per (stage, format, compile-time switches)."""
    fp4_only = lambda *names: list(names) if fp4 else []
    inputs, outputs, body, contiguous = {
        "inputs": (["source", "norm_w", "router", "consts"], ["logits", "values", *fp4_only("outer")], INPUTS, True),
        "inputs_rows": (["source", "norm_w", "router", "consts"], ["logits", "values", *fp4_only("outer")],
                        INPUTS_ROWS, True),
        "gate_up": (
            ["logits", "bias", "rconsts", "values", *fp4_only("row_outer"), "codes", "scales", *fp4_only("expert_outer")],
            ["h", "peaks", "experts_out", "prob_out"], GATE_UP, True,
        ),
        "down": (
            ["experts_in", "h", "peaks", "codes", "scales"],
            ["raw", *fp4_only("mid_outer")], DOWN, True,
        ),
        "combine": (
            ["raw", *fp4_only("mid_outer"), "experts", "prob", *fp4_only("expert_outer"), "conv_w", "tail", "partial"],
            ["out", "rows"], COMBINE, False,
        ),
        "combine_rows": (
            ["raw", *fp4_only("mid_outer"), "experts", "prob", *fp4_only("expert_outer"), "conv_w", "tail", "partial"],
            ["out", "rows"], COMBINE_ROWS, False,
        ),
        "combine_rows_streams": (
            ["raw", *fp4_only("mid_outer"), "experts", "prob", *fp4_only("expert_outer"), "conv_w", "tail", "partial",
             "seg"],
            ["out", "rows"], COMBINE_ROWS_STREAMS, False,
        ),
    }[stage]
    extra = f"#define FP4 {int(fp4)}\n" + "".join(f"#define {k} {v}\n" for k, v in defines)
    tag = "_".join(f"{k.lower()}{v}" for k, v in defines)
    name = f"mtplx_inkling_l3_{stage}_{'nvfp4' if fp4 else 'mxfp8'}" + (f"_{tag}" if tag else "")
    return launch_limits.kernel(
        name=name, input_names=inputs, output_names=outputs, source=body,
        header=_header(extra), ensure_row_contiguous=contiguous,
    )


@lru_cache(maxsize=None)
def _caps(gate_cap, up_cap):
    """The SwiGLU caps as MLX's compiler writes them, computed once per value (one host read each)."""
    return (("GATE_CAP", expert_fusion.mlx_literal(gate_cap)), ("UP_CAP", expert_fusion.mlx_literal(up_cap)))


@lru_cache(maxsize=None)
def _consts(eps):
    return mx.array([eps], mx.float32)


@lru_cache(maxsize=None)
def _route_consts(scale):
    return mx.array([scale, 1e-20], mx.float32)


#: The stream types the block serves: bf16, and float16 on the FP16 packs (M1 and M2 Macs). Its kernels
#: round to the stream's type wherever RC6 casts to it (`.astype(x.dtype)`), in no other place.
STREAM_TYPES = (mx.bfloat16, mx.float16)


def unserved(block, rows, dtype=mx.bfloat16):
    """Why the fast path cannot serve this visit, or None. `dtype` is the visit's stream type."""
    if os.environ.get("MTPLX_INKLING_FAST_EXPERTS", "on").lower() in {"0", "off", "stock"}:
        return "disabled"
    if dtype not in STREAM_TYPES:
        return "dtype"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return "cpu"
    if not 1 <= rows <= MAX_ROWS:
        return "rows"
    gu, dn = block.gate_up, block.down
    if gu.mode not in {"nvfp4", "mxfp8"} or gu.mode != dn.mode:
        return "format"
    if gu.affine is not None or dn.affine is not None:
        return "affine_experts"
    if block.router.shape != (EXPERTS, HIDDEN) or block.router.dtype != mx.float32 or block.count != TOP_K:
        return "geometry"
    fp4 = gu.mode == "nvfp4"
    cw13, cw2 = (HIDDEN // 8, MIDDLE // 8) if fp4 else (HIDDEN // 4, MIDDLE // 4)
    if gu.codes.shape != (EXPERTS, 2 * MIDDLE, cw13) or dn.codes.shape != (EXPERTS, HIDDEN, cw2):
        return "geometry"
    return None


def _member_chunk(rows):
    return 1 if rows == 1 else 2 if rows <= 2 else 4


DEFAULT_TILES = {"gu_tile": TILE_GATE_UP, "gu_s": 8, "gu_r": 8, "dn_tile": TILE_DOWN, "dn_s": 8, "dn_r": 8}


def _mlx_products(block, fp4, rows, logits, values, outer, dtype=mx.bfloat16):
    """RC6's route kernel, MLX's gathered quantised products and RC6's SwiGLU kernel (4 launches)."""
    pairs = rows * block.count
    bits, group = (4, 16) if fp4 else (8, 32)
    experts, row_ids, prob = expert_fusion.route(logits, block.bias, block.count, block.scale, "fused")
    raw13 = mx.gather_qmm(values.reshape(rows, 1, HIDDEN), block.gate_up.codes, scales=block.gate_up.scales,
                          lhs_indices=row_ids, rhs_indices=experts, group_size=group, bits=bits,
                          mode=block.gate_up.mode)
    mid, *mid_outer = expert_fusion._kernel("swiglu", fp4, _caps(float(block.gate_cap), float(block.up_cap)))(
        inputs=[raw13.reshape(pairs, 2 * MIDDLE), *([outer, block.gate_up.outer] if fp4 else []), experts, row_ids],
        template=[("T", dtype), ("W", MIDDLE), ("E", MIDDLE // expert_fusion.THREADS)],
        grid=(pairs * expert_fusion.THREADS, 1, 1), threadgroup=(expert_fusion.THREADS, 1, 1),
        output_shapes=[(pairs, 1, MIDDLE), *([(pairs,)] if fp4 else [])],
        output_dtypes=[mx.float32] * (2 if fp4 else 1),
    )
    raw2 = mx.gather_qmm(mid, block.down.codes, scales=block.down.scales, lhs_indices=expert_fusion._pair_ids(pairs),
                         rhs_indices=experts, group_size=group, bits=bits, mode=block.down.mode)
    return raw2.reshape(pairs, HIDDEN), (mid_outer[0] if fp4 else None), experts, prob


# Threadgroup layout of the panel products per (product, fp4): S simdgroups, RPS output rows a
# simdgroup, R rows a step, MC members a pass, FOLD the scale times the codes' left-out power of
# two (one multiply fewer a product; the same real product, rounded once). Measured on real
# routing, cold weights (lanes/l2/xbench-*.json).
PANEL_LAYOUT = {
    ("gu", True): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
    ("dn", True): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
    ("gu", False): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
    ("dn", False): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
}


@lru_cache(maxsize=1)
def _nvfp4_lut_default() -> bool:
    """Auto-detect NVFP4 TG byte LUT default by Apple GPU generation (cached once).

    The 256-entry threadgroup LUT (1 KB TG + barrier) wins +10-15% on M1/M2
    (``applegpu_g13*`` / ``g14*``), and hurts occupancy on M3/M4/M5 (``g15+``)
    where live M5 Max profiles proved LUT=0 beats LUT=1 across every panel width.
    Unknown/CPU defaults OFF.
    """
    try:
        from .prompt_flash import gpu_generation

        gen = int(gpu_generation())
    except Exception:
        gen = 0
    return 1 <= gen <= 14


def _nvfp4_lut_enabled() -> bool:
    """Exact 256-entry threadgroup NVFP4 byte LUT (1 KB TG mem, bit-identical to l3_e2m1x8).

    Auto-enabled on M1/M2 (``1 <= gen <= 14``) and disabled on M3+ (``gen >= 15``) and
    unknown/CPU when ``MTPLX_INKLING_EXPERT_NVFP4_LUT`` is unset; explicit ``1``/``0``
    overrides for testing.
    """
    raw = os.environ.get("MTPLX_INKLING_EXPERT_NVFP4_LUT")
    if raw is not None and raw.strip() != "":
        val = raw.strip().lower()
        if val in ("0", "off", "false", "no"):
            return False
        if val in ("1", "on", "true", "yes"):
            return True
    return _nvfp4_lut_default()


_nvfp4_lut_enabled.cache_clear = _nvfp4_lut_default.cache_clear  # type: ignore[attr-defined]


def moe_indirect_enabled():
    """Metal indirect dispatch for MoE panel products (zero wasted threadgroups for unused
    experts, fusing ROUTE_PLAN into Launch 1). OFF by default (measured -5.5% vs direct
    dispatch on M5 Max in 10-arm bisect); ``MTPLX_INKLING_MOE_INDIRECT=1`` opts in."""
    return os.environ.get("MTPLX_INKLING_MOE_INDIRECT", "0").strip().lower() in ("1", "on", "true", "yes")


def moe_fused_swiglu_enabled():
    """Fused SwiGLU epilogue inside PANEL gate_up + inline activation quantization inside PANEL
    down. OFF by default (measured -40.5% regression on M5 Max due to redundant per-tile
    re-quantization and register pressure); ``MTPLX_INKLING_MOE_FUSED_SWIGLU=1`` opts in."""
    return os.environ.get("MTPLX_INKLING_MOE_FUSED_SWIGLU", "0").strip().lower() in ("1", "on", "true", "yes")


# ----------------------------------------------------------------------------------------
# 4-Launch Indirect MoE Collapse (W = 2..32):
#   1. INPUTS_ROUTE_PLAN: norm + router GEMV (32 TGs) + atomic finish -> top-8 route +
#      expert plan + 12-byte indirect dispatch descriptors (grid_gu, grid_dn)
#   2. PANEL_GU_SWIGLU  : indirect-dispatched gate_up + exact SwiGLU epilogue -> h + FP4 peaks
#   3. PANEL_DN_QUANT   : indirect-dispatched FP4 mid_outer + TG quantize + down -> raw2
#   4. COMBINE_ROWS     : combine + short_conv + residual add
# ----------------------------------------------------------------------------------------

PANEL_GU_SWIGLU = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
#if INDIRECT
    if (slot >= indirect_grid[1]) return;
#else
    if (slot >= plan[0]) return;
#endif
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4
    const float eo = expert_outer[e];
#endif
#if FP4 && LUT
    threadgroup half2 l3_nvfp4_lut[256];
    {
        const uint tid_ = thread_position_in_threadgroup.x;
        for (uint b_ = tid_; b_ < 256u; b_ += uint(S) * 32u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            l3_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#if FP4
    threadgroup float tpk[S * MC];
    threadgroup uint tnan[S * MC];
#endif
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
#if FP4
        float mpk[MC];
        bool mnan[MC];
        for (int m = 0; m < MC; ++m) {
            mpk[m] = 0.0f;
            mnan[m] = false;
        }
#endif
        for (uint st = 0; st < RPS / R; ++st) {
            const uint n0 = tile * (S * RPS) + sg * RPS + st * R;
            float res[MC][R];
            for (int m = 0; m < MC; ++m)
                for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
            for (uint b = 0; b < NBLK; ++b) {
                float wv[R][NV];
                float sv[R];
                for (int q = 0; q < R; ++q) {
                    const uint n = n0 + q;
                    const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
#if FP4
                    sv[q] = l3_e4m3(sb) * SFOLD;
#if LUT
                    l3_e2m1x8_lut(wexp[n * CW + 32 * b + lane], l3_nvfp4_lut, wv[q]);
#else
                    l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv[q]);
#endif
#else
                    sv[q] = l3_e8m0(sb) * SFOLD;
                    for (int j = 0; j < WPL; ++j)
                        l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv[q] + 4 * j);
#endif
                }
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float xv[NV];
#if XH
                        const device half* xr = xin + ps[2 + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const uint4 u = *(const device uint4*)xr;
                        const float2 h0 = float2(as_type<half2>(u.x)), h1 = float2(as_type<half2>(u.y));
                        const float2 h2 = float2(as_type<half2>(u.z)), h3 = float2(as_type<half2>(u.w));
                        xv[0] = h0.x; xv[1] = h0.y; xv[2] = h1.x; xv[3] = h1.y;
                        xv[4] = h2.x; xv[5] = h2.y; xv[6] = h3.x; xv[7] = h3.y;
#else
                        const device float* xr = xin + ps[2 + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const float4 a = *(const device float4*)xr;
                        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
#if NV == 8
                        const float4 c = *(const device float4*)(xr + 4);
                        xv[4] = c.x; xv[5] = c.y; xv[6] = c.z; xv[7] = c.w;
#endif
#endif
                        for (int q = 0; q < R; ++q) {
                            float accum = 0;
#if FP4
                            accum += (xv[0] * wv[q][0] + xv[1] * wv[q][1] + xv[2] * wv[q][2] + xv[3] * wv[q][3]);
                            accum += (xv[4] * wv[q][4] + xv[5] * wv[q][5] + xv[6] * wv[q][6] + xv[7] * wv[q][7]);
#else
                            for (int i = 0; i < NV; ++i) accum += xv[i] * wv[q][i];
#endif
#if FOLD
                            const float tt = sv[q] * accum;
#else
                            const float full = accum * POW;
                            const float tt = sv[q] * full;
#endif
                            res[m][q] = res[m][q] + tt;
                        }
                    }
                }
            }
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const uint pair = ps[PAIRS_AT + m0 + m];
                    const uint row_idx = ps[2 + m0 + m];
                    for (int jj = 0; jj < R / 2; ++jj) {
                        const float graw = simd_sum(res[m][2 * jj]);
                        const float uraw = simd_sum(res[m][2 * jj + 1]);
                        if (lane == 0u) {
#if FP4
                            const float scale = row_outer[row_idx] * eo;
                            const float gs = graw * scale;
                            const float us = uraw * scale;
                            const T gq = static_cast<T>(gs);
                            const T uq = static_cast<T>(us);
#else
                            const T gq = static_cast<T>(graw);
                            const T uq = static_cast<T>(uraw);
#endif
                            const float gate = float(gq);
                            const float up = float(uq);
                            const float gcap = static_cast<float>(GATE_CAP);
                            const float ucap = static_cast<float>(UP_CAP);
                            const float t1 = gate / gcap;
                            const float t2 = metal::precise::tanh(t1);
                            const float t3 = gcap * t2;
                            const float y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
                            const float t4 = (gate < 0.0f) ? y : 1.0f - y;
                            const float t5 = t3 * t4;
                            const float t6 = up / ucap;
                            const float t7 = metal::precise::tanh(t6);
                            const float t8 = ucap * t7;
                            const float t9 = t5 * t8;
                            const T mid = static_cast<T>(t9);
                            h[pair * 1152u + (n0 >> 1) + uint(jj)] = mid;
#if FP4
                            const float a = abs(float(mid));
                            mnan[m] = mnan[m] || isnan(a);
                            mpk[m] = max(mpk[m], a);
#endif
                        }
                    }
                }
            }
        }
#if FP4
        if (lane == 0u) {
            for (uint m = 0; m < uint(MC); ++m) {
                tpk[sg * uint(MC) + m] = m < mc ? mpk[m] : 0.0f;
                tnan[sg * uint(MC) + m] = (m < mc && mnan[m]) ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < mc) {
            float best = 0.0f;
            bool any = false;
            for (uint s2 = 0; s2 < uint(S); ++s2) {
                best = max(best, tpk[s2 * uint(MC) + lane]);
                any = any || (tnan[s2 * uint(MC) + lane] != 0u);
            }
            const uint pair = ps[PAIRS_AT + m0 + lane];
            peaks[pair * uint(NTILE) + tile] = any ? NAN : best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
"""

PANEL_DN_QUANT = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
#if INDIRECT
    if (slot >= indirect_grid[1]) return;
#else
    if (slot >= plan[0]) return;
#endif
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4 && LUT
    threadgroup half2 l3_nvfp4_lut[256];
    {
        const uint tid_ = thread_position_in_threadgroup.x;
        for (uint b_ = tid_; b_ < 256u; b_ += uint(S) * 32u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            l3_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#if FP4
    threadgroup half xs[MC * 1152];
    threadgroup float tpeak[MC];
#else
    threadgroup float xs[MC * 1152];
#endif
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
#if FP4
        for (uint m = sg; m < mc; m += uint(S)) {
            const uint pair = ps[PAIRS_AT + m0 + m];
            float best = 0.0f;
            bool any = false;
            for (uint i = lane; i < uint(NTILE13); i += 32u) {
                const float v = peaks[pair * uint(NTILE13) + i];
                any = any || isnan(v);
                best = max(best, v);
            }
            best = simd_max(best);
            any = simd_any(any);
            if (lane == 0u) {
                const float pk = any ? NAN : best;
                tpeak[m] = pk;
                if (tile == 0u) mid_outer[pair] = pk / 1536.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        for (uint m = 0; m < mc; ++m) {
            const uint pair = ps[PAIRS_AT + m0 + m];
#if FP4
            const float peak = tpeak[m];
#else
            const float peak = 0.0f;
#endif
            for (uint g = sg; g < 36u; g += uint(S)) {
                const uint i = 32u * g + lane;
                const float hv = float(h[pair * 1152u + i]);
                const float qv = fused_quantize<bool(FP4)>(hv, peak, lane);
#if FP4
                xs[m * 1152u + i] = static_cast<half>(qv);
#else
                xs[m * 1152u + i] = qv;
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 0; st < RPS / R; ++st) {
            const uint n0 = tile * (S * RPS) + sg * RPS + st * R;
            float res[MC][R];
            for (int m = 0; m < MC; ++m)
                for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
            for (uint b = 0; b < NBLK; ++b) {
#if HALF_LAST
                if (b == NBLK - 1 && lane >= 16) break;
#endif
                float wv[R][NV];
                float sv[R];
                for (int q = 0; q < R; ++q) {
                    const uint n = n0 + q;
                    const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
#if FP4
                    sv[q] = l3_e4m3(sb) * SFOLD;
#if LUT
                    l3_e2m1x8_lut(wexp[n * CW + 32 * b + lane], l3_nvfp4_lut, wv[q]);
#else
                    l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv[q]);
#endif
#else
                    sv[q] = l3_e8m0(sb) * SFOLD;
                    for (int j = 0; j < WPL; ++j)
                        l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv[q] + 4 * j);
#endif
                }
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float xv[NV];
                        const uint xoff = m * 1152u + (32u * uint(NV)) * b + uint(NV) * lane;
                        for (int i = 0; i < NV; ++i) xv[i] = float(xs[xoff + uint(i)]);
                        for (int q = 0; q < R; ++q) {
                            float accum = 0;
#if FP4
                            accum += (xv[0] * wv[q][0] + xv[1] * wv[q][1] + xv[2] * wv[q][2] + xv[3] * wv[q][3]);
                            accum += (xv[4] * wv[q][4] + xv[5] * wv[q][5] + xv[6] * wv[q][6] + xv[7] * wv[q][7]);
#else
                            for (int i = 0; i < NV; ++i) accum += xv[i] * wv[q][i];
#endif
#if FOLD
                            const float tt = sv[q] * accum;
#else
                            const float full = accum * POW;
                            const float tt = sv[q] * full;
#endif
                            res[m][q] = res[m][q] + tt;
                        }
                    }
                }
            }
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const uint pair = ps[PAIRS_AT + m0 + m];
                    for (int q = 0; q < R; ++q) {
                        const float v = simd_sum(res[m][q]);
                        if (lane == uint(q)) raw[pair * 2304u + n0 + uint(q)] = v;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# Indirect-dispatched copy of PANEL (for MTPLX_INKLING_MOE_FUSED_SWIGLU=0 + INDIRECT=1 A/B).
PANEL_INDIRECT = PANEL.replace("if (slot >= plan[0]) return;", "if (slot >= indirect_grid[1]) return;")
PANEL_INDIRECT_WIDE = PANEL_WIDE.replace("if (slot >= plan[0]) return;", "if (slot >= indirect_grid[1]) return;")


def _dtype_c(dtype):
    return "bfloat16_t" if dtype == mx.bfloat16 else "half"


@lru_cache(maxsize=None)
def _inputs_route_plan_source(fp4, dtype_c, rows, wide, n_tiles_gu, n_tiles_dn, half_values):
    """Build complete MSL kernel source for Launch 1: norm + router GEMV (32 TGs) + atomic
    finish -> top-8 route + expert plan + 12-byte indirect dispatch descriptors."""
    plan_stride = PLAN_STRIDE_WIDE if wide else PLAN_STRIDE
    pairs_at = WIDE_PAIRS_AT if wide else 10
    xout_t = "half" if half_values else "float"
    kname = (
        f"custom_kernel_mtplx_inkling_l3_inputs_route_plan_"
        f"{'nvfp4' if fp4 else 'mxfp8'}_{dtype_c}_w{rows}_"
        f"{'xh' if half_values else 'xf'}_gu{n_tiles_gu}_dn{n_tiles_dn}"
    )
    outer_arg = "device float* outer [[buffer(13)]],\n" if fp4 else ""
    seed_slot = 14 if fp4 else 13
    done_slot = 15 if fp4 else 14
    route_body = ROUTE_PLAN_WIDE if wide else ROUTE_PLAN
    route_body = (
        route_body
        .replace(
            "    const uint tid = thread_position_in_threadgroup.x;\n"
            "    const uint lane = thread_index_in_simdgroup;\n"
            "    const uint sg = simdgroup_index_in_threadgroup;\n"
            "    threadgroup uint pe[W * 8];\n"
            "    threadgroup uint used[128];\n"
            "    threadgroup uint slot_of[128];\n",
            "    const uint tid = t;\n",
        )
        .replace(
            "        if (lane == 0) plan[0] = total;\n",
            "        if (lane == 0) {\n"
            "            plan[0] = total;\n"
            "            grid_gu[0] = uint(NTILES_GU);\n"
            "            grid_gu[1] = total;\n"
            "            grid_gu[2] = 1u;\n"
            "            grid_dn[0] = uint(NTILES_DN);\n"
            "            grid_dn[1] = total;\n"
            "            grid_dn[2] = 1u;\n"
            "        }\n",
        )
    )
    defines = (
        f"#include <metal_stdlib>\n"
        f"#include <metal_atomic>\n"
        f"using namespace metal;\n"
        f"typedef bfloat bfloat16_t;\n"
        f"typedef {dtype_c} T;\n"
        f"#define FP4 {int(fp4)}\n"
        f"#define W {int(rows)}\n"
        f"#define PLAN_STRIDE {int(plan_stride)}\n"
        f"#define PAIRS_AT {int(pairs_at)}\n"
        f"#define NTILES_GU {int(n_tiles_gu)}\n"
        f"#define NTILES_DN {int(n_tiles_dn)}\n"
    )
    src = (
        defines
        + _header("")
        + f"""
kernel void {kname}(
    const device float* source [[buffer(0)]],
    const device T* norm_w [[buffer(1)]],
    const device float* router [[buffer(2)]],
    const device float* consts [[buffer(3)]],
    const device float* bias [[buffer(4)]],
    const device float* rconsts [[buffer(5)]],
    device float* logits [[buffer(6)]],
    device {xout_t}* values [[buffer(7)]],
    device uint* experts [[buffer(8)]],
    device float* prob [[buffer(9)]],
    device uint* plan [[buffer(10)]],
    device uint* grid_gu [[buffer(11)]],
    device uint* grid_dn [[buffer(12)]],
    {outer_arg}const device uint* done_seed [[buffer({seed_slot})]],
    device atomic_uint* done [[buffer({done_slot})]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
    threadgroup uint pe[W * 8];
    threadgroup uint used[128];
    threadgroup uint slot_of[128];
    threadgroup uint is_last_tg[1];
"""
        + INPUTS_ROWS
        + """
    // Flush every thread's writes to logits/values/outer to device scope, synchronize the
    // threadgroup, then fence before thread 0 increments the completion counter.
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
    threadgroup_barrier(mem_flags::mem_device);
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
    if (t == 0u) {
        const uint zero_guard = done_seed[1];
        const uint prev = atomic_fetch_add_explicit(&done[0], 1u, memory_order_relaxed);
        const uint won = (prev == 31u + zero_guard) ? 1u : 0u;
#if defined(__HAVE_ATOMIC_FENCE__)
        if (won != 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
#endif
        is_last_tg[0] = won;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (is_last_tg[0] == 0u) return;
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
"""
        + route_body
        + """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        atomic_store_explicit(&done[0], 0u, memory_order_relaxed);
    }
}
"""
    )
    return kname, src


def _register_indirect(name, group):
    from mtplx.engine.builder import register_indirect_grid

    register_indirect_grid(name, 0, group)


@lru_cache(maxsize=None)
def _panel_gu_swiglu_kernel(fp4, fold, s_val, wide=False, xh=False, lut=True, indirect=True, caps=()):
    g = PANEL_GEOMETRY[("gu", fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    fp4_only = lambda *names: list(names) if fp4 else []
    defines = {
        "FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
        "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"], "K": g["K"], "POW": g["POW"],
        "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
        "PAIRS_AT": pairs_at,
        "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"),
        "XH": int(bool(xh and fp4)), "LUT": use_lut, "INDIRECT": int(bool(indirect)),
    }
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    extra += "".join(f"#define {k} {v}\n" for k, v in caps)
    cap_tag = "_".join(f"{k.lower()}{str(v).replace('.', 'p')}" for k, v in caps)
    name = (
        f"mtplx_inkling_panel_gu_swiglu_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}_s{int(s_val)}"
        + ("_wide" if wide else "")
        + ("_xh" if xh and fp4 else "")
        + ("_lut" if use_lut else "")
        + ("_ind" if indirect else "")
        + (f"_{cap_tag}" if cap_tag else "")
    )
    if indirect:
        _register_indirect(name, (32 * int(s_val), 1, 1))
    inputs = (["indirect_grid"] if indirect else []) + [
        "plan", "xin", "codes", "scales", *fp4_only("row_outer", "expert_outer")
    ]
    outputs = ["h", *fp4_only("peaks")]
    return launch_limits.kernel(
        name=name, input_names=inputs, output_names=outputs,
        source=PANEL_GU_SWIGLU, header=_header(extra), ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _panel_dn_quant_kernel(fp4, fold, s_val, wide=False, lut=True, indirect=True):
    g = PANEL_GEOMETRY[("dn", fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    fp4_only = lambda *names: list(names) if fp4 else []
    defines = {
        "FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
        "HALF_LAST": int(fp4), "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"],
        "K": g["K"], "POW": g["POW"],
        "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
        "PAIRS_AT": pairs_at,
        "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"),
        "LUT": use_lut, "INDIRECT": int(bool(indirect)),
    }
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = (
        f"mtplx_inkling_panel_dn_quant_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}_s{int(s_val)}"
        + ("_wide" if wide else "")
        + ("_lut" if use_lut else "")
        + ("_ind" if indirect else "")
    )
    if indirect:
        _register_indirect(name, (32 * int(s_val), 1, 1))
    inputs = (["indirect_grid"] if indirect else []) + ["plan", "h", *fp4_only("peaks"), "codes", "scales"]
    outputs = ["raw", *fp4_only("mid_outer")]
    return launch_limits.kernel(
        name=name, input_names=inputs, output_names=outputs,
        source=PANEL_DN_QUANT, header=_header(extra), ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _panel_indirect_kernel(product, fp4, fold, s_val, wide=False, xh=False, lut=True):
    g = PANEL_GEOMETRY[(product, fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    defines = {
        "FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
        "HALF_LAST": int(product == "dn" and fp4), "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"],
        "K": g["K"], "POW": g["POW"], "XSEL": 2 if product == "gu" else pairs_at,
        "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
        "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"),
        "XH": int(bool(xh and fp4)), "LUT": use_lut,
    }
    if wide:
        defines["PAIRS_AT"] = pairs_at
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = (
        f"mtplx_inkling_panel_ind_{product}_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}_s{int(s_val)}"
        + ("_wide" if wide else "") + ("_xh" if xh and fp4 else "") + ("_lut" if use_lut else "")
    )
    _register_indirect(name, (32 * int(s_val), 1, 1))
    return launch_limits.kernel(
        name=name, input_names=["indirect_grid", "plan", "xin", "codes", "scales"], output_names=["raw"],
        source=PANEL_INDIRECT_WIDE if wide else PANEL_INDIRECT, header=_header(extra), ensure_row_contiguous=True,
    )


def _native_launch_atomic():
    from mtplx.engine import runtime as engine_runtime

    if not engine_runtime.available():
        return None
    return engine_runtime.native_module().launch_atomic


def _collapsed_panel_visit(block, norm_weight, src, fp4, rows, eps, layouts, dtype):
    """Run Stage E Launches 1..3 in 3 launches (4 total with combine) when fused SwiGLU is on,
    using atomic inputs+route_plan + Metal indirect dispatch for gate_up and down."""
    use_ind = moe_indirect_enabled()
    use_fused = moe_fused_swiglu_enabled()
    launch_atomic = _native_launch_atomic()
    if launch_atomic is None or (not use_ind and not use_fused):
        return None
    lay = layouts or {}
    gu_lay = lay.get("gu") or PANEL_LAYOUT[("gu", fp4)]
    dn_lay = lay.get("dn") or PANEL_LAYOUT[("dn", fp4)]
    if use_fused and (gu_lay["R"] % 2 != 0 or dn_lay["MC"] > 4):
        use_fused = False
        if not use_ind:
            return None
    tgr_gu = gu_lay["S"] * gu_lay["RPS"]
    tgr_dn = dn_lay["S"] * dn_lay["RPS"]
    ntiles_gu = HIDDEN // tgr_gu
    ntiles_dn = HIDDEN // tgr_dn
    pairs = rows * block.count
    wide = rows > PANEL_ROWS
    half_values = fp4 and HALF_ACTIVATIONS
    plan_len = 1 + EXPERTS * (PLAN_STRIDE_WIDE if wide else PLAN_STRIDE)
    kname, ksrc = _inputs_route_plan_source(
        fp4, _dtype_c(dtype), rows, wide, ntiles_gu, ntiles_dn, half_values
    )
    out_shapes = [(rows, EXPERTS), (rows, HIDDEN), (pairs,), (pairs,), (plan_len,), (3,), (3,)]
    out_dtypes = [mx.float32, mx.float16 if half_values else mx.float32,
                  mx.uint32, mx.float32, mx.uint32, mx.uint32, mx.uint32]
    if fp4:
        out_shapes.append((rows,))
        out_dtypes.append(mx.float32)
    outs = launch_atomic(
        kname,
        ksrc,
        [src, norm_weight, block.router, _consts(float(eps)), block.bias, _route_consts(float(block.scale))],
        out_shapes,
        out_dtypes,
        [],
        2,  # done[0] atomic counter + done_seed[1] untouched zero sentinel
        (32, 1, 1),
        (256, 1, 1),
        False,
        False,
    )
    logits, values, experts, prob, plan, grid_gu, grid_dn = outs[:7]
    outer = outs[7] if fp4 else None
    slots = min(TOP_K * rows, EXPERTS)
    lut = _nvfp4_lut_enabled()
    if use_fused:
        caps = _caps(float(block.gate_cap), float(block.up_cap))
        gu_kern = _panel_gu_swiglu_kernel(
            fp4, gu_lay.get("FOLD", 1), gu_lay["S"], wide=wide, xh=half_values,
            lut=lut, indirect=use_ind, caps=caps,
        )
        gu_in = ([grid_gu] if use_ind else []) + [
            plan, values, block.gate_up.codes, block.gate_up.scales,
            *([outer, block.gate_up.outer] if fp4 else []),
        ]
        gu_outs = gu_kern(
            inputs=gu_in,
            template=[
                ("T", dtype), ("S", gu_lay["S"]), ("RPS", gu_lay["RPS"]),
                ("R", gu_lay["R"]), ("MC", gu_lay["MC"]), ("NTILE", ntiles_gu),
            ],
            grid=(ntiles_gu * 32 * gu_lay["S"], slots, 1),
            threadgroup=(32 * gu_lay["S"], 1, 1),
            output_shapes=[(pairs, MIDDLE), *([(pairs, ntiles_gu)] if fp4 else [])],
            output_dtypes=[dtype, *([mx.float32] if fp4 else [])],
        )
        h_mid = gu_outs[0]
        peaks = gu_outs[1] if fp4 else None
        dn_kern = _panel_dn_quant_kernel(
            fp4, dn_lay.get("FOLD", 1), dn_lay["S"], wide=wide, lut=lut, indirect=use_ind,
        )
        dn_in = ([grid_dn] if use_ind else []) + [
            plan, h_mid, *([peaks] if fp4 else []), block.down.codes, block.down.scales,
        ]
        dn_outs = dn_kern(
            inputs=dn_in,
            template=[
                ("T", dtype), ("S", dn_lay["S"]), ("RPS", dn_lay["RPS"]),
                ("R", dn_lay["R"]), ("MC", dn_lay["MC"]), ("NTILE13", ntiles_gu),
            ],
            grid=(ntiles_dn * 32 * dn_lay["S"], slots, 1),
            threadgroup=(32 * dn_lay["S"], 1, 1),
            output_shapes=[(pairs, HIDDEN), *([(pairs,)] if fp4 else [])],
            output_dtypes=[mx.float32] * (2 if fp4 else 1),
        )
        raw2 = dn_outs[0]
        mid_outer = dn_outs[1] if fp4 else None
        _count("panel.4launch_indirect" if use_ind else "panel.4launch_direct")
        return logits, values, ([outer] if fp4 else []), raw2, mid_outer, experts, prob, h_mid, peaks

    # Indirect dispatch with separate SwiGLU (MTPLX_INKLING_MOE_FUSED_SWIGLU=0 rollback).
    gu_ind = _panel_indirect_kernel("gu", fp4, gu_lay.get("FOLD", 1), gu_lay["S"], wide=wide, xh=half_values, lut=lut)
    (raw13,) = gu_ind(
        inputs=[grid_gu, plan, values, block.gate_up.codes, block.gate_up.scales],
        template=[("S", gu_lay["S"]), ("RPS", gu_lay["RPS"]), ("R", gu_lay["R"]), ("MC", gu_lay["MC"])],
        grid=(ntiles_gu * 32 * gu_lay["S"], slots, 1),
        threadgroup=(32 * gu_lay["S"], 1, 1),
        output_shapes=[(pairs, HIDDEN)],
        output_dtypes=[mx.float32],
    )
    mid, *mid_outer_l = expert_fusion._kernel("swiglu", fp4, _caps(float(block.gate_cap), float(block.up_cap)))(
        inputs=[raw13, *([outer, block.gate_up.outer] if fp4 else []), experts, _pair_rows(rows)],
        template=[("T", dtype), ("W", MIDDLE), ("E", MIDDLE // expert_fusion.THREADS)],
        grid=(pairs * expert_fusion.THREADS, 1, 1),
        threadgroup=(expert_fusion.THREADS, 1, 1),
        output_shapes=[(pairs, 1, MIDDLE), *([(pairs,)] if fp4 else [])],
        output_dtypes=[mx.float16 if fp4 and HALF_ACTIVATIONS else mx.float32] + ([mx.float32] if fp4 else []),
    )
    dn_ind = _panel_indirect_kernel(
        "dn", fp4, dn_lay.get("FOLD", 1), dn_lay["S"], wide=wide, xh=(mid.dtype == mx.float16), lut=lut,
    )
    (raw2,) = dn_ind(
        inputs=[grid_dn, plan, mid.reshape(pairs, MIDDLE), block.down.codes, block.down.scales],
        template=[("S", dn_lay["S"]), ("RPS", dn_lay["RPS"]), ("R", dn_lay["R"]), ("MC", dn_lay["MC"])],
        grid=(ntiles_dn * 32 * dn_lay["S"], slots, 1),
        threadgroup=(32 * dn_lay["S"], 1, 1),
        output_shapes=[(pairs, HIDDEN)],
        output_dtypes=[mx.float32],
    )
    _count("panel.5launch_indirect")
    return logits, values, ([outer] if fp4 else []), raw2, (mid_outer_l[0] if fp4 else None), experts, prob, None, None


@lru_cache(maxsize=None)
def _panel_kernel(product, fp4, fold, wide=False, xh=False, lut=True):
    g = PANEL_GEOMETRY[(product, fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    defines = {"FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
               "HALF_LAST": int(product == "dn" and fp4), "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"],
               "K": g["K"], "POW": g["POW"], "XSEL": 2 if product == "gu" else pairs_at,
               "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
               "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"), "XH": int(bool(xh and fp4)),
               "LUT": use_lut}
    if wide:
        defines["PAIRS_AT"] = pairs_at
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = (f"mtplx_inkling_panel_{product}_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}" + ("_wide" if wide else "")
            + ("_xh" if xh and fp4 else "") + ("_lut" if use_lut else ""))
    return launch_limits.kernel(name=name, input_names=["plan", "xin", "codes", "scales"], output_names=["raw"],
                                source=PANEL_WIDE if wide else PANEL, header=_header(extra), ensure_row_contiguous=True)


@lru_cache(maxsize=None)
def _panel_prompt_kernel(fp4, fold, body=1, lut=True):
    g = PANEL_GEOMETRY[("gu", fp4)]
    use_lut = int(bool(lut and fp4))
    defines = {"FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"], "HALF_LAST": 0,
               "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"], "K": g["K"], "POW": g["POW"],
               "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"), "LUT": use_lut}
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = f"mtplx_inkling_panel_prompt{body}_gu_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}" + ("_lut" if use_lut else "")
    return launch_limits.kernel(name=name, input_names=["sorted_experts", "sorted_rows", "xin", "codes", "scales"],
                                output_names=["raw"], source=PANEL_PROMPT if body == 1 else PANEL_PROMPT2,
                                header=_header(extra), ensure_row_contiguous=True)


# Measured on real layer weights at 512 rows (lanes/l6/xprefill-5.json): MXFP8 gate-up 12.9 ms
# against 17.9 for the row-step body and 19.4 for the stock body's indexed gather.
PROMPT_LAYOUT = dict(BODY=2, S=4, RPS=4, MC=4, FOLD=1)


def prompt_gate_up(block, values, sorted_experts, sorted_rows, layout=None):
    """Gate-up raw products of a prompt chunk's pairs sorted by expert, (pairs, 2304) float32 at
    their sorted positions: each pair MLX's gathered (one-row) product bit for bit, each expert
    read once for all its members. `values` (rows, 2304) or (rows, 1, 2304) float32."""
    fp4 = block.gate_up.mode == "nvfp4"
    lay = layout or PROMPT_LAYOUT
    pairs = sorted_experts.shape[0]
    tgr = lay["S"] * lay["RPS"]
    body = lay.get("BODY", 1)
    template = [("S", lay["S"]), ("RPS", lay["RPS"]), ("MC", lay["MC"]), ("PAIRS", pairs)]
    if body == 1:
        template.insert(2, ("R", lay["R"]))
    return _panel_prompt_kernel(fp4, lay.get("FOLD", 1), body, lut=_nvfp4_lut_enabled())(
        inputs=[sorted_experts, sorted_rows, values.reshape(-1, HIDDEN), block.gate_up.codes, block.gate_up.scales],
        template=template,
        grid=((HIDDEN // tgr) * 32 * lay["S"], block.gate_up.codes.shape[0], 1), threadgroup=(32 * lay["S"], 1, 1),
        output_shapes=[(pairs, HIDDEN)], output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=None)
def _route_plan_kernel(wide=False):
    if wide:
        return launch_limits.kernel(
            name="mtplx_inkling_panel_route_plan_wide", input_names=["logits", "bias", "rconsts"],
            output_names=["experts", "prob", "plan"], source=ROUTE_PLAN_WIDE,
            header=_header(f"#define PLAN_STRIDE {PLAN_STRIDE_WIDE}\n#define PAIRS_AT {WIDE_PAIRS_AT}\n"),
            ensure_row_contiguous=True)
    return launch_limits.kernel(name="mtplx_inkling_panel_route_plan", input_names=["logits", "bias", "rconsts"],
                                output_names=["experts", "prob", "plan"], source=ROUTE_PLAN,
                                header=_header(f"#define PLAN_STRIDE {PLAN_STRIDE}\n"), ensure_row_contiguous=True)


def _panel_raw(product, fp4, plan, xin, codes, scales, rows, layout=None):
    lay = layout or PANEL_LAYOUT[(product, fp4)]
    tgr = lay["S"] * lay["RPS"]
    return _panel_kernel(product, fp4, lay.get("FOLD", 1), rows > PANEL_ROWS, xin.dtype == mx.float16,
                         lut=_nvfp4_lut_enabled())(
        inputs=[plan, xin, codes, scales],
        template=[("S", lay["S"]), ("RPS", lay["RPS"]), ("R", lay["R"]), ("MC", lay["MC"])],
        grid=((HIDDEN // tgr) * 32 * lay["S"], min(TOP_K * rows, EXPERTS), 1), threadgroup=(32 * lay["S"], 1, 1),
        output_shapes=[(rows * TOP_K, HIDDEN)], output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=None)
def _pair_rows(rows):
    return mx.repeat(mx.arange(rows, dtype=mx.uint32), TOP_K)


# ----------------------------------------------------------------------------------------
# PANEL_V2: Half-Simdgroup Grouped Decode/Verify MoE (W = 2..32, NVFP4 & MXFP8)
#   1. ROUTE_GROUP_V2 : top-8 routing + compact expert-tile packing (BM=4 for W<=4, BM=8 for W=5..32)
#   2. UP_SWIGLU_V2   : 16-lane half-simdgroups (16 K-vals/lane = 256/sweep), fused gate+up+SwiGLU -> h[T]
#   3. MID_QUANT_V2   : 1 TG/pair (384 threads = 12 simdgroups x 3 groups of 32) exact NVFP4/MXFP8 quant
#   4. DOWN_V2        : 16-lane half-simdgroups (2 output rows/half-sg, 4 sweeps + sub<8 tail) -> raw2
# ----------------------------------------------------------------------------------------

_V2_HELPERS = """
// 4-step butterfly reduction within each 16-lane half-simdgroup (lanes 0..15 and 16..31
// stay strictly isolated because every XOR mask is < 16).
inline float mtplx_v2_sum16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Branchless unpack of 8 E2M1 nibbles (raw table values: e2m1 * 2^-14) into two float4s.
inline void mtplx_v2_e2m1x8(uint w, thread float4& lo, thread float4& hi) {
    const float2 f04 = float2(as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12)));
    const float2 f15 = float2(as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8)));
    const float2 f26 = float2(as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4)));
    const float2 f37 = float2(as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u)));
    lo = float4(f04.x, f15.x, f26.x, f37.x);
    hi = float4(f04.y, f15.y, f26.y, f37.y);
}

// 256-entry threadgroup byte LUT unpack of 8 E2M1 nibbles (bit-identical to mtplx_v2_e2m1x8).
inline void mtplx_v2_e2m1x8_lut(uint w, threadgroup const half2* lut,
                                thread float4& lo, thread float4& hi) {
    const float2 p0 = float2(lut[w & 0xFFu]);
    const float2 p1 = float2(lut[(w >> 8) & 0xFFu]);
    const float2 p2 = float2(lut[(w >> 16) & 0xFFu]);
    const float2 p3 = float2(lut[w >> 24]);
    lo = float4(p0.x, p0.y, p1.x, p1.y);
    hi = float4(p2.x, p2.y, p3.x, p3.y);
}

// Branchless unpack of 4 E4M3 bytes (raw table values: e4m3 * 2^-8) into one float4.
inline float4 mtplx_v2_e4m3x4(uint w) {
    const float2 f02 = float2(as_type<half2>(((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8)));
    const float2 f13 = float2(as_type<half2>(((w & 0x7F007F00u) >> 1) | (w & 0x80008000u)));
    return float4(f02.x, f13.x, f02.y, f13.y);
}

// Folded NVFP4 block scale: l3_e4m3(b) * 16384.0f == l3_e4m3_raw(b) * 2^22 (bit-exact in FP32).
inline float mtplx_v2_nvfp4_scale(uint b) {
    return float(as_type<half>(ushort(((b & 127u) << 7) | ((b & 128u) << 8)))) * 4194304.0f;
}

// Folded MXFP8 block scale: l3_e8m0(b) * 256.0f.
inline float mtplx_v2_mxfp8_scale(uint b) {
    return l3_e8m0(b) * 256.0f;
}

// Load 8 contiguous half activations (16-byte aligned) as two float4s.
inline void mtplx_v2_load_x8_half(const device half* p, thread float4& x0, thread float4& x1) {
    const uint4 u = *(const device uint4*)(p);
    x0 = float4(float2(as_type<half2>(u.x)), float2(as_type<half2>(u.y)));
    x1 = float4(float2(as_type<half2>(u.z)), float2(as_type<half2>(u.w)));
}

// Load 8 contiguous float activations (16-byte aligned) as two float4s.
inline void mtplx_v2_load_x8_float(const device float* p, thread float4& x0, thread float4& x1) {
    x0 = *(const device float4*)(p);
    x1 = *(const device float4*)(p + 4u);
}

// Exact capped SwiGLU returning stream type T (matches expert_fusion.SWIGLU statements).
template <typename T>
inline T mtplx_v2_capped_swiglu(T gq, T uq, float gcap, float ucap) {
    const float gate = float(gq);
    const float up = float(uq);
    const float t1 = gate / gcap;
    const float t2 = metal::precise::tanh(t1);
    const float t3 = gcap * t2;
    const float y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
    const float t4 = (gate < 0.0f) ? y : 1.0f - y;
    const float t5 = t3 * t4;
    const float t6 = up / ucap;
    const float t7 = metal::precise::tanh(t6);
    const float t8 = ucap * t7;
    const float t9 = t5 * t8;
    return static_cast<T>(t9);
}
"""

ROUTE_GROUP_V2 = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint pe[W * 8];
    threadgroup uint cnt_e[128];
    threadgroup uint tile_base_e[128];
    threadgroup uint total_tiles_tg[1];
    for (uint r = sg; r < uint(W); r += 8u) {
        uint ex;
        float pr;
        l3_route_row(logits + r * 128u, bias, rconsts[0], rconsts[1], lane, ex, pr);
        if (lane < 8u) {
            pe[r * 8u + lane] = ex;
            experts[r * 8u + lane] = ex;
            prob[r * 8u + lane] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        uint c = 0u;
        for (uint i = 0u; i < uint(W) * 8u; ++i) {
            c += (pe[i] == tid) ? 1u : 0u;
        }
        cnt_e[tid] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint tc[4];
        uint mine = 0u;
        for (uint q = 0u; q < 4u; ++q) {
            const uint c = cnt_e[4u * lane + q];
            tc[q] = (c + uint(BM) - 1u) / uint(BM);
            mine += tc[q];
        }
        uint base = simd_prefix_exclusive_sum(mine);
        const uint total_tiles = simd_sum(mine);
        for (uint q = 0u; q < 4u; ++q) {
            const uint e = 4u * lane + q;
            tile_base_e[e] = base;
            const uint c = cnt_e[e];
            for (uint t = 0u; t < tc[q]; ++t) {
                const uint rem = c - t * uint(BM);
                tile_exp[base + t] = e;
                tile_cnt[base + t] = rem < uint(BM) ? rem : uint(BM);
            }
            base += tc[q];
        }
        if (lane == 0u) {
            total_tiles_tg[0] = total_tiles;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_tiles = total_tiles_tg[0];
    for (uint t = total_tiles + tid; t < uint(MAX_TILES); t += 256u) {
        tile_exp[t] = 0xFFFFFFFFu;
        tile_cnt[t] = 0u;
    }
    for (uint p = tid; p < uint(W) * 8u; p += 256u) {
        const uint e = pe[p];
        uint pos = 0u;
        for (uint q = 0u; q < p; ++q) {
            pos += (pe[q] == e) ? 1u : 0u;
        }
        const uint t_off = pos / uint(BM);
        const uint m_off = pos % uint(BM);
        tile_picks[(tile_base_e[e] + t_off) * uint(BM) + m_off] = p;
    }
"""

UP_SWIGLU_V2 = """
    const uint tile_idx = threadgroup_position_in_grid.y;
    const uint e = tile_exp[tile_idx];
    if (e == 0xFFFFFFFFu) return;
    const uint cnt = tile_cnt[tile_idx];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const uint mid_row = (threadgroup_position_in_grid.x * 4u + sg) * 2u + half_sg;
    const uint gate_row = 2u * mid_row;
    const uint up_row = gate_row + 1u;
#if FP4
    constexpr uint CW = 288u;
    constexpr uint SW = 144u;
    const float eo = expert_outer[e];
#else
    constexpr uint CW = 576u;
    constexpr uint SW = 72u;
#endif
    const device uint* wgate = codes + (size_t(e) * 2304u + gate_row) * CW;
    const device uint* wup = codes + (size_t(e) * 2304u + up_row) * CW;
    const device uchar* sgate = scales + (size_t(e) * 2304u + gate_row) * SW;
    const device uchar* sup = scales + (size_t(e) * 2304u + up_row) * SW;
#if FP4 && LUT
    threadgroup half2 v2_nvfp4_lut[256];
    {
        const uint tid_ = sg * 32u + lane;
        for (uint b_ = tid_; b_ < 256u; b_ += 128u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            v2_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    const device uint* tp = tile_picks + tile_idx * uint(BM);
    if (cnt == 1u) {
        const uint p0 = tp[0];
        const uint r0 = p0 >> 3;
        const uint xbase = r0 * 2304u + sub * 16u;
        float ag0 = 0.0f;
        float au0 = 0.0f;
        for (uint b = 0u; b < 9u; ++b) {
            const uint xoff = xbase + b * 256u;
#if FP4
            const float sc_g = mtplx_v2_nvfp4_scale(sgate[b * 16u + sub]);
            const float sc_u = mtplx_v2_nvfp4_scale(sup[b * 16u + sub]);
            const uint2 gw = *(const device uint2*)(wgate + b * 32u + sub * 2u);
            const uint2 uw = *(const device uint2*)(wup + b * 32u + sub * 2u);
#else
            const float sc_g = mtplx_v2_mxfp8_scale(sgate[b * 8u + (sub >> 1)]);
            const float sc_u = mtplx_v2_mxfp8_scale(sup[b * 8u + (sub >> 1)]);
            const uint4 gw = *(const device uint4*)(wgate + b * 64u + sub * 4u);
            const uint4 uw = *(const device uint4*)(wup + b * 64u + sub * 4u);
#endif
            float4 x0, x1, f0, f1;
#if XH
            mtplx_v2_load_x8_half(xin + xoff, x0, x1);
#else
            mtplx_v2_load_x8_float(xin + xoff, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(gw.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(gw.x);
            f1 = mtplx_v2_e4m3x4(gw.y);
#endif
            ag0 = metal::fma(sc_g, metal::dot(x0, f0) + metal::dot(x1, f1), ag0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(uw.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(uw.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(uw.x);
            f1 = mtplx_v2_e4m3x4(uw.y);
#endif
            au0 = metal::fma(sc_u, metal::dot(x0, f0) + metal::dot(x1, f1), au0);
#if XH
            mtplx_v2_load_x8_half(xin + xoff + 8u, x0, x1);
#else
            mtplx_v2_load_x8_float(xin + xoff + 8u, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(gw.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(gw.z);
            f1 = mtplx_v2_e4m3x4(gw.w);
#endif
            ag0 = metal::fma(sc_g, metal::dot(x0, f0) + metal::dot(x1, f1), ag0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(uw.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(uw.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(uw.z);
            f1 = mtplx_v2_e4m3x4(uw.w);
#endif
            au0 = metal::fma(sc_u, metal::dot(x0, f0) + metal::dot(x1, f1), au0);
        }
        const float graw = mtplx_v2_sum16(ag0);
        const float uraw = mtplx_v2_sum16(au0);
        if (sub == 0u) {
#if FP4
            const float scale = row_outer[r0] * eo;
            const T gq = static_cast<T>(graw * scale);
            const T uq = static_cast<T>(uraw * scale);
#else
            const T gq = static_cast<T>(graw);
            const T uq = static_cast<T>(uraw);
#endif
            h[p0 * 1152u + mid_row] = mtplx_v2_capped_swiglu<T>(
                gq, uq, static_cast<float>(GATE_CAP), static_cast<float>(UP_CAP));
        }
    } else {
        uint m_off[BM];
        float ag[BM];
        float au[BM];
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            m_off[m] = (m < cnt) ? ((tp[m] >> 3) * 2304u + sub * 16u) : 0u;
            ag[m] = 0.0f;
            au[m] = 0.0f;
        }
        for (uint b = 0u; b < 9u; ++b) {
#if FP4
            const float sc_g = mtplx_v2_nvfp4_scale(sgate[b * 16u + sub]);
            const float sc_u = mtplx_v2_nvfp4_scale(sup[b * 16u + sub]);
            const uint2 gw = *(const device uint2*)(wgate + b * 32u + sub * 2u);
            const uint2 uw = *(const device uint2*)(wup + b * 32u + sub * 2u);
#else
            const float sc_g = mtplx_v2_mxfp8_scale(sgate[b * 8u + (sub >> 1)]);
            const float sc_u = mtplx_v2_mxfp8_scale(sup[b * 8u + (sub >> 1)]);
            const uint4 gw = *(const device uint4*)(wgate + b * 64u + sub * 4u);
            const uint4 uw = *(const device uint4*)(wup + b * 64u + sub * 4u);
#endif
            float4 fg0, fg1, fu0, fu1;
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.x, v2_nvfp4_lut, fg0, fg1);
            mtplx_v2_e2m1x8_lut(uw.x, v2_nvfp4_lut, fu0, fu1);
#else
            mtplx_v2_e2m1x8(gw.x, fg0, fg1);
            mtplx_v2_e2m1x8(uw.x, fu0, fu1);
#endif
#else
            fg0 = mtplx_v2_e4m3x4(gw.x);
            fg1 = mtplx_v2_e4m3x4(gw.y);
            fu0 = mtplx_v2_e4m3x4(uw.x);
            fu1 = mtplx_v2_e4m3x4(uw.y);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(xin + m_off[m] + b * 256u, x0, x1);
#else
                    mtplx_v2_load_x8_float(xin + m_off[m] + b * 256u, x0, x1);
#endif
                    ag[m] = metal::fma(sc_g, metal::dot(x0, fg0) + metal::dot(x1, fg1), ag[m]);
                    au[m] = metal::fma(sc_u, metal::dot(x0, fu0) + metal::dot(x1, fu1), au[m]);
                }
            }
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.y, v2_nvfp4_lut, fg0, fg1);
            mtplx_v2_e2m1x8_lut(uw.y, v2_nvfp4_lut, fu0, fu1);
#else
            mtplx_v2_e2m1x8(gw.y, fg0, fg1);
            mtplx_v2_e2m1x8(uw.y, fu0, fu1);
#endif
#else
            fg0 = mtplx_v2_e4m3x4(gw.z);
            fg1 = mtplx_v2_e4m3x4(gw.w);
            fu0 = mtplx_v2_e4m3x4(uw.z);
            fu1 = mtplx_v2_e4m3x4(uw.w);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(xin + m_off[m] + b * 256u + 8u, x0, x1);
#else
                    mtplx_v2_load_x8_float(xin + m_off[m] + b * 256u + 8u, x0, x1);
#endif
                    ag[m] = metal::fma(sc_g, metal::dot(x0, fg0) + metal::dot(x1, fg1), ag[m]);
                    au[m] = metal::fma(sc_u, metal::dot(x0, fu0) + metal::dot(x1, fu1), au[m]);
                }
            }
        }
        float my_g = 0.0f;
        float my_u = 0.0f;
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            if (m < cnt) {
                const float gv = mtplx_v2_sum16(ag[m]);
                const float uv = mtplx_v2_sum16(au[m]);
                if (sub == m) {
                    my_g = gv;
                    my_u = uv;
                }
            }
        }
        if (sub < cnt) {
            const uint p = tp[sub];
#if FP4
            const uint r = p >> 3;
            const float scale = row_outer[r] * eo;
            const T gq = static_cast<T>(my_g * scale);
            const T uq = static_cast<T>(my_u * scale);
#else
            const T gq = static_cast<T>(my_g);
            const T uq = static_cast<T>(my_u);
#endif
            h[p * 1152u + mid_row] = mtplx_v2_capped_swiglu<T>(
                gq, uq, static_cast<float>(GATE_CAP), static_cast<float>(UP_CAP));
        }
    }
"""

MID_QUANT_V2 = """
    const uint pair = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const device T* hrow = h + pair * 1152u;
#if FP4
    threadgroup float scratch[12];
    float hv[3];
    float local = 0.0f;
    bool nan_seen = false;
    #pragma unroll
    for (uint c = 0u; c < 3u; ++c) {
        const uint idx = (c * 12u + sg) * 32u + lane;
        const float v = float(hrow[idx]);
        hv[c] = v;
        const float a = abs(v);
        nan_seen = nan_seen || isnan(a);
        local = max(local, a);
    }
    const float peak = fused_row_peak_fast(local, nan_seen, scratch, sg, lane, 12u);
    if (sg == 0u && lane == 0u) {
        mid_outer[pair] = peak / 1536.0f;
    }
    #pragma unroll
    for (uint c = 0u; c < 3u; ++c) {
        const uint idx = (c * 12u + sg) * 32u + lane;
        const float q = fused_quantize<true>(hv[c], peak, lane);
#if XH
        mid_q[pair * 1152u + idx] = static_cast<half>(q);
#else
        mid_q[pair * 1152u + idx] = q;
#endif
    }
#else
    #pragma unroll
    for (uint c = 0u; c < 3u; ++c) {
        const uint idx = (c * 12u + sg) * 32u + lane;
        const float v = float(hrow[idx]);
        mid_q[pair * 1152u + idx] = fused_quantize<false>(v, 0.0f, lane);
    }
#endif
"""

DOWN_V2 = """
    const uint tile_idx = threadgroup_position_in_grid.y;
    const uint e = tile_exp[tile_idx];
    if (e == 0xFFFFFFFFu) return;
    const uint cnt = tile_cnt[tile_idx];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const uint row0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u + half_sg * 2u;
    const uint row1 = row0 + 1u;
#if FP4
    constexpr uint CW = 144u;
    constexpr uint SW = 72u;
#else
    constexpr uint CW = 288u;
    constexpr uint SW = 36u;
#endif
    const device uint* w0 = codes + (size_t(e) * 2304u + row0) * CW;
    const device uint* w1 = codes + (size_t(e) * 2304u + row1) * CW;
    const device uchar* s0 = scales + (size_t(e) * 2304u + row0) * SW;
    const device uchar* s1 = scales + (size_t(e) * 2304u + row1) * SW;
#if FP4 && LUT
    threadgroup half2 v2_nvfp4_lut[256];
    {
        const uint tid_ = sg * 32u + lane;
        for (uint b_ = tid_; b_ < 256u; b_ += 128u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            v2_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    const device uint* tp = tile_picks + tile_idx * uint(BM);
    if (cnt == 1u) {
        const uint p0 = tp[0];
        const uint xbase = p0 * 1152u + sub * 16u;
        float a0 = 0.0f;
        float a1 = 0.0f;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const uint xoff = xbase + b * 256u;
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[b * 16u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[b * 16u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + b * 32u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + b * 32u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[b * 8u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[b * 8u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + b * 64u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + b * 64u + sub * 4u);
#endif
            float4 x0, x1, f0, f1;
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.x);
            f1 = mtplx_v2_e4m3x4(dw0.y);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.x);
            f1 = mtplx_v2_e4m3x4(dw1.y);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff + 8u, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff + 8u, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.z);
            f1 = mtplx_v2_e4m3x4(dw0.w);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.z);
            f1 = mtplx_v2_e4m3x4(dw1.w);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
        }
        if (sub < 8u) {
            const uint xoff = xbase + 1024u;
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[64u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[64u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + 128u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + 128u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[32u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[32u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + 256u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + 256u + sub * 4u);
#endif
            float4 x0, x1, f0, f1;
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.x);
            f1 = mtplx_v2_e4m3x4(dw0.y);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.x);
            f1 = mtplx_v2_e4m3x4(dw1.y);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff + 8u, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff + 8u, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.z);
            f1 = mtplx_v2_e4m3x4(dw0.w);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.z);
            f1 = mtplx_v2_e4m3x4(dw1.w);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
        }
        const float v0 = mtplx_v2_sum16(a0);
        const float v1 = mtplx_v2_sum16(a1);
        if (sub == 0u) {
            *(device float2*)(raw + p0 * 2304u + row0) = float2(v0, v1);
        }
    } else {
        uint m_off[BM];
        float a0[BM];
        float a1[BM];
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            m_off[m] = (m < cnt) ? (tp[m] * 1152u + sub * 16u) : 0u;
            a0[m] = 0.0f;
            a1[m] = 0.0f;
        }
        for (uint b = 0u; b < 4u; ++b) {
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[b * 16u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[b * 16u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + b * 32u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + b * 32u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[b * 8u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[b * 8u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + b * 64u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + b * 64u + sub * 4u);
#endif
            float4 f00, f01, f10, f11;
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.x, f00, f01);
            mtplx_v2_e2m1x8(dw1.x, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.x);
            f01 = mtplx_v2_e4m3x4(dw0.y);
            f10 = mtplx_v2_e4m3x4(dw1.x);
            f11 = mtplx_v2_e4m3x4(dw1.y);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + b * 256u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + b * 256u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.y, f00, f01);
            mtplx_v2_e2m1x8(dw1.y, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.z);
            f01 = mtplx_v2_e4m3x4(dw0.w);
            f10 = mtplx_v2_e4m3x4(dw1.z);
            f11 = mtplx_v2_e4m3x4(dw1.w);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + b * 256u + 8u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + b * 256u + 8u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
        }
        if (sub < 8u) {
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[64u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[64u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + 128u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + 128u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[32u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[32u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + 256u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + 256u + sub * 4u);
#endif
            float4 f00, f01, f10, f11;
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.x, f00, f01);
            mtplx_v2_e2m1x8(dw1.x, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.x);
            f01 = mtplx_v2_e4m3x4(dw0.y);
            f10 = mtplx_v2_e4m3x4(dw1.x);
            f11 = mtplx_v2_e4m3x4(dw1.y);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + 1024u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + 1024u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.y, f00, f01);
            mtplx_v2_e2m1x8(dw1.y, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.z);
            f01 = mtplx_v2_e4m3x4(dw0.w);
            f10 = mtplx_v2_e4m3x4(dw1.z);
            f11 = mtplx_v2_e4m3x4(dw1.w);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + 1024u + 8u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + 1024u + 8u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
        }
        float my_v0 = 0.0f;
        float my_v1 = 0.0f;
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            if (m < cnt) {
                const float v0 = mtplx_v2_sum16(a0[m]);
                const float v1 = mtplx_v2_sum16(a1[m]);
                if (sub == m) {
                    my_v0 = v0;
                    my_v1 = v1;
                }
            }
        }
        if (sub < cnt) {
            const uint p = tp[sub];
            *(device float2*)(raw + p * 2304u + row0) = float2(my_v0, my_v1);
        }
    }
"""


def _v2_header(extra=""):
    return _header(_V2_HELPERS + extra)


def panel_v2_enabled() -> bool:
    """Half-simdgroup grouped decode/verify MoE (PANEL_V2, W = 2..32).

    ON by default; set ``MTPLX_INKLING_EXPERT_PANEL_V2=0`` (or ``off``/``false``/``no``)
    to fall back to the legacy ``PANEL`` path for A/B bisecting.
    """
    raw = os.environ.get("MTPLX_INKLING_EXPERT_PANEL_V2")
    if raw is None or raw.strip() == "":
        return True
    return raw.strip().lower() not in ("0", "off", "false", "no")


def _panel_gpu_cores() -> int:
    try:
        from mtplx.kernels.moe_persistent_m27 import gpu_core_count

        return int(gpu_core_count())
    except Exception:
        return 40


def panel_v2_swap_xy(*, cores: int | None = None) -> bool:
    """Arm-gated 80c dual-die grid axis swap (tile-major X) for PANEL_V2 SLC A/B.

    Leaves ``<=40c`` Macs untouched (False). Set ``MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID=1``
    on ``>=65c`` dual-die GPUs to place expert tiles along ``grid.x``.
    """
    nc = _panel_gpu_cores() if cores is None else int(cores)
    if nc < 65:
        return False
    raw = os.environ.get("MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID", "0").strip().lower()
    return raw in ("1", "on", "true", "yes", "tile_x")


def panel_v2_bm(rows: int, *, cores: int | None = None) -> int:
    """Tile member cap BM for PANEL_V2.

    Keeps ``BM = 4`` across all widths on ``<=40c`` Macs (measured fastest on M5 Max).
    On ``>=65c`` dual-die GPUs, promotes to ``BM = 8`` for wide batched decode
    (``rows >= 33``, cutting expert weight reloads in half while saturating 80 cores).
    """
    raw = os.environ.get("MTPLX_INKLING_EXPERT_PANEL_V2_BM", "").strip()
    if raw in ("4", "8"):
        return int(raw)
    nc = _panel_gpu_cores() if cores is None else int(cores)
    if nc >= 65 and int(rows) >= 33:
        return 8
    return 4


def panel_v2_max_tiles(rows: int, bm: int | None = None) -> int:
    """Tight, compile-time static upper bound on expert tiles for ``rows`` tokens.

    For P = rows * TOP_K picks across EXPERTS=128 experts, with each active expert
    split into ceil(c_e / BM) tiles:
      * P <= 128: at most P tiles (every pick on a distinct expert);
      * P > 128:  at most 128 + (P - 128) // BM tiles (exact achievable maximum).
    """
    bm_val = panel_v2_bm(rows) if bm is None else int(bm)
    pairs = int(rows) * TOP_K
    if pairs <= EXPERTS:
        return pairs
    return EXPERTS + (pairs - EXPERTS) // bm_val


@lru_cache(maxsize=None)
def _route_group_v2_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_panel_v2_route_group",
        input_names=["logits", "bias", "rconsts"],
        output_names=["experts", "prob", "tile_exp", "tile_cnt", "tile_picks"],
        source=ROUTE_GROUP_V2,
        header=_v2_header(),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _up_swiglu_v2_kernel(fp4, xh=True, lut=False, caps=(), swap_xy=False):
    use_xh = int(bool(fp4 and xh))
    use_lut = int(bool(fp4 and lut))
    fp4_only = lambda *names: list(names) if fp4 else []
    extra = f"#define FP4 {int(fp4)}\n#define XH {use_xh}\n#define LUT {use_lut}\n"
    extra += "".join(f"#define {k} {v}\n" for k, v in caps)
    cap_tag = "_".join(
        f"{k.lower()}{str(v).replace('.', 'p').replace('-', 'm')}" for k, v in caps
    )
    name = (
        f"mtplx_inkling_panel_v2_up_swiglu_{'nvfp4' if fp4 else 'mxfp8'}"
        + ("_xh" if use_xh else "")
        + ("_lut" if use_lut else "")
        + ("_tx" if swap_xy else "")
        + (f"_{cap_tag}" if cap_tag else "")
    )
    src = UP_SWIGLU_V2
    if swap_xy:
        src = src.replace(
            "const uint tile_idx = threadgroup_position_in_grid.y;",
            "const uint tile_idx = threadgroup_position_in_grid.x;",
            1,
        ).replace(
            "const uint mid_row = (threadgroup_position_in_grid.x * 4u + sg) * 2u + half_sg;",
            "const uint mid_row = (threadgroup_position_in_grid.y * 4u + sg) * 2u + half_sg;",
            1,
        )
    return launch_limits.kernel(
        name=name,
        input_names=[
            "tile_exp", "tile_cnt", "tile_picks", "xin", "codes", "scales",
            *fp4_only("row_outer", "expert_outer"),
        ],
        output_names=["h"],
        source=src,
        header=_v2_header(extra),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _mid_quant_v2_kernel(fp4, xh=True):
    use_xh = int(bool(fp4 and xh))
    fp4_only = lambda *names: list(names) if fp4 else []
    extra = f"#define FP4 {int(fp4)}\n#define XH {use_xh}\n"
    name = (
        f"mtplx_inkling_panel_v2_mid_quant_{'nvfp4' if fp4 else 'mxfp8'}"
        + ("_xh" if use_xh else "")
    )
    return launch_limits.kernel(
        name=name,
        input_names=["h"],
        output_names=["mid_q", *fp4_only("mid_outer")],
        source=MID_QUANT_V2,
        header=_v2_header(extra),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _down_v2_kernel(fp4, xh=True, lut=False, swap_xy=False):
    use_xh = int(bool(fp4 and xh))
    use_lut = int(bool(fp4 and lut))
    extra = f"#define FP4 {int(fp4)}\n#define XH {use_xh}\n#define LUT {use_lut}\n"
    name = (
        f"mtplx_inkling_panel_v2_down_{'nvfp4' if fp4 else 'mxfp8'}"
        + ("_xh" if use_xh else "")
        + ("_lut" if use_lut else "")
        + ("_tx" if swap_xy else "")
    )
    src = DOWN_V2
    if swap_xy:
        src = src.replace(
            "const uint tile_idx = threadgroup_position_in_grid.y;",
            "const uint tile_idx = threadgroup_position_in_grid.x;",
            1,
        ).replace(
            "const uint row0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u + half_sg * 2u;",
            "const uint row0 = (threadgroup_position_in_grid.y * 4u + sg) * 4u + half_sg * 2u;",
            1,
        )
    return launch_limits.kernel(
        name=name,
        input_names=["tile_exp", "tile_cnt", "tile_picks", "mid_q", "codes", "scales"],
        output_names=["raw"],
        source=src,
        header=_v2_header(extra),
        ensure_row_contiguous=True,
    )


def _panel_v2_products(block, fp4, rows, logits, values, outer, dtype=mx.bfloat16):
    """Half-simdgroup grouped decode/verify MoE products for W = 2..32 (4 launches).

    Static grids depend solely on (rows, BM, MAX_TILES) for full ReplaySite compatibility.
    Strictly preserves exact NVFP4 and MXFP8 activation quantization on both gate_up and down.
    """
    pairs = rows * block.count
    bm = panel_v2_bm(rows)
    max_tiles = panel_v2_max_tiles(rows, bm)
    lut = _nvfp4_lut_enabled()
    in_xh = bool(fp4 and values.dtype == mx.float16)
    mid_xh = bool(fp4 and HALF_ACTIVATIONS)

    experts, prob, tile_exp, tile_cnt, tile_picks = _route_group_v2_kernel()(
        inputs=[logits, block.bias, _route_consts(float(block.scale))],
        template=[("W", rows), ("BM", bm), ("MAX_TILES", max_tiles)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(pairs,), (pairs,), (max_tiles,), (max_tiles,), (max_tiles * bm,)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.uint32, mx.uint32],
    )
    swap_xy = panel_v2_swap_xy()
    caps = _caps(float(block.gate_cap), float(block.up_cap))
    up_grid = (32 * max_tiles, 4 * (MIDDLE // 8), 1) if swap_xy else (32 * (MIDDLE // 8), 4 * max_tiles, 1)
    (h_mid,) = _up_swiglu_v2_kernel(fp4, xh=in_xh, lut=lut, caps=caps, swap_xy=swap_xy)(
        inputs=[
            tile_exp, tile_cnt, tile_picks, values,
            block.gate_up.codes, block.gate_up.scales,
            *([outer, block.gate_up.outer] if fp4 else []),
        ],
        template=[("T", dtype), ("BM", bm)],
        grid=up_grid,
        threadgroup=(32, 4, 1),
        output_shapes=[(pairs, MIDDLE)],
        output_dtypes=[dtype],
    )
    mid_outs = _mid_quant_v2_kernel(fp4, xh=mid_xh)(
        inputs=[h_mid],
        template=[("T", dtype)],
        grid=(pairs * 384, 1, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(pairs, MIDDLE), *([(pairs,)] if fp4 else [])],
        output_dtypes=[mx.float16 if mid_xh else mx.float32, *([mx.float32] if fp4 else [])],
    )
    mid_q = mid_outs[0]
    mid_outer_m = mid_outs[1] if fp4 else None
    dn_grid = (32 * max_tiles, 4 * (HIDDEN // 16), 1) if swap_xy else (32 * (HIDDEN // 16), 4 * max_tiles, 1)
    (raw2,) = _down_v2_kernel(fp4, xh=mid_xh, lut=lut, swap_xy=swap_xy)(
        inputs=[tile_exp, tile_cnt, tile_picks, mid_q, block.down.codes, block.down.scales],
        template=[("BM", bm)],
        grid=dn_grid,
        threadgroup=(32, 4, 1),
        output_shapes=[(pairs, HIDDEN)],
        output_dtypes=[mx.float32],
    )
    _count("panel_v2_nvfp4" if fp4 else "panel_v2_mxfp8")
    return raw2, mid_outer_m, experts, prob


def _panel_products(block, fp4, rows, logits, values, outer, layouts=None, dtype=mx.bfloat16):
    """Route + plan, gate-up products, SwiGLU and down-input rounding, down products
    (4 launches), each distinct expert of the panel read once.

    Routes W = 2..32 through half-simdgroup ``PANEL_V2`` by default (disable via
    ``MTPLX_INKLING_EXPERT_PANEL_V2=0`` for A/B comparison against legacy ``PANEL``).
    """
    if layouts is None and 2 <= rows <= MAX_ROWS and panel_v2_enabled():
        return _panel_v2_products(block, fp4, rows, logits, values, outer, dtype=dtype)
    pairs = rows * block.count
    wide = rows > PANEL_ROWS
    experts, prob, plan = _route_plan_kernel(wide)(
        inputs=[logits, block.bias, _route_consts(float(block.scale))],
        template=[("W", rows)], grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(pairs,), (pairs,), (1 + EXPERTS * (PLAN_STRIDE_WIDE if wide else PLAN_STRIDE),)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32],
    )
    lay = layouts or {}
    raw13 = _panel_raw("gu", fp4, plan, values, block.gate_up.codes, block.gate_up.scales, rows, lay.get("gu"))
    mid, *mid_outer = expert_fusion._kernel("swiglu", fp4, _caps(float(block.gate_cap), float(block.up_cap)))(
        inputs=[raw13, *([outer, block.gate_up.outer] if fp4 else []), experts, _pair_rows(rows)],
        template=[("T", dtype), ("W", MIDDLE), ("E", MIDDLE // expert_fusion.THREADS)],
        grid=(pairs * expert_fusion.THREADS, 1, 1), threadgroup=(expert_fusion.THREADS, 1, 1),
        output_shapes=[(pairs, 1, MIDDLE), *([(pairs,)] if fp4 else [])],
        # NVFP4 down inputs in float16 when the panel products read them so (exact, see PANEL's XH).
        output_dtypes=[mx.float16 if fp4 and HALF_ACTIVATIONS else mx.float32] + ([mx.float32] if fp4 else []),
    )
    raw2 = _panel_raw("dn", fp4, plan, mid.reshape(pairs, MIDDLE), block.down.codes, block.down.scales, rows,
                      lay.get("dn"))
    return raw2, (mid_outer[0] if fp4 else None), experts, prob


#: Which expert products serve a panel (all exact, class A):
#:   "auto" (default): one row takes the block's own products (4 launches); 2 to 32 rows the panel
#:   products, each distinct expert read once with every member computed from the same decoded
#:   weights (6 launches; 9 to 32 rows, a copy round's verify, over the wide plan). Before the wide
#:   plan, 9 to 32 rows took MLX's gathered product, which reads an expert once per (row, expert)
#:   pair: a 25-row copy panel read about twice the expert bytes of its distinct experts.
#:   "mlx", "own" or "panel" pin one ("mlx" is the rollback for every width).
PRODUCTS = os.environ.get("MTPLX_INKLING_FAST_EXPERT_PRODUCTS", "auto").lower()

#: The inputs and combine launches: "rows" (default) reads the router once for all rows of a panel and
#: spreads the combine over rows (INPUTS_ROWS, COMBINE_ROWS); "row" is the earlier form (one set of router
#: threadgroups a row; one combine thread walking every row of its column) and the rollback. Both are
#: RC6's bits. Measured (engine GPU time, M5 Max, d1/receipts/ebench-e-11.json): the rows combine is level
#: at one row and faster from two (4 rows 4.9 -> 2.4 us a visit, 25 rows 28.2 -> 8.0); the rows inputs are
#: faster at one row and from four (6.8 -> 5.9, 11.1 -> 9.8, 8 rows 26.0 -> 15.5) but level or slower at
#: two and three (7.0 -> 6.9, 7.6 -> 8.6), so those two widths keep the per-row inputs (inputs_rows_at).
GLUE = os.environ.get("MTPLX_INKLING_EXPERT_GLUE", "rows").lower()


def inputs_rows_at(rows):
    """Whether the rows-together inputs launch serves a panel of ``rows`` (see GLUE)."""
    return GLUE == "rows" and (rows == 1 or rows >= 4)


#: NVFP4 panels: expert and down inputs written and read as float16 (exact: an NVFP4-rounded activation,
#: e2m1 times an e4m3 group scale, has at most 6 significant bits and lies in [2^-10, 2688]); the panel
#: products then move half the activation bytes. On by default (measured faster at every width from four
#: rows, gate-up 2-8%, down 2-8%, d1/receipts/ebench-e-10.json); "0" keeps float32 (the rollback).
HALF_ACTIVATIONS = os.environ.get("MTPLX_INKLING_EXPERT_HALF_X", "1").lower() not in ("0", "off", "no")


def products_for(rows):
    if PRODUCTS in ("mlx", "own", "panel_v2"):
        return PRODUCTS
    if PRODUCTS == "panel":
        return "panel"
    return "own" if rows == 1 else "panel"


def expert_visit_parts(block, norm_weight, conv_weight, source, partial, tail, *, eps, conv_form=0, trace=None,
                       tiles=None, stop_after=None, products=None, panel_layouts=None, dtype=mx.bfloat16):
    """Shapes: source/partial (1, W, 2304) float32, tail (1, 3, 2304) float32; ``dtype`` the stream's
    16-bit type (bf16, float16 on the FP16 packs).

    Returns (out (1, W, 2304) in ``dtype``, conv_rows float32 (1, W, 2304)).
    """
    products = products or products_for(source.shape[-2])
    rows = source.shape[-2]
    fp4 = block.gate_up.mode == "nvfp4"
    tl = DEFAULT_TILES if tiles is None else {**DEFAULT_TILES, **tiles}
    src = source.reshape(rows, HIDDEN)
    part = partial.reshape(rows, HIDDEN)
    mc = _member_chunk(rows)
    common = (("W", rows),)

    if products == "panel" and stop_after is None:
        collapsed = _collapsed_panel_visit(block, norm_weight, src, fp4, rows, eps, panel_layouts, dtype)
        if collapsed is not None:
            logits, values, outer, raw, mid_outer_m, experts, prob, h, peaks = collapsed
            mid_outer = [mid_outer_m] if fp4 else []
            return _combine(fp4, rows, raw, mid_outer, experts, prob, block.down, conv_weight, tail, part,
                            conv_form, source, trace, logits, values, outer, h, peaks, dtype)

    rows_form = inputs_rows_at(rows)
    half_values = fp4 and HALF_ACTIVATIONS and products in ("panel", "panel_v2")
    logits, values, *outer = _kernel("inputs_rows" if rows_form else "inputs", fp4)(
        inputs=[src, norm_weight, block.router, _consts(float(eps))],
        template=[*common, ("T", dtype)],
        grid=(32 * 256, 1 if rows_form else rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, EXPERTS), (rows, HIDDEN), *([(rows,)] if fp4 else [])],
        # NVFP4 expert inputs in float16 when the panel products read them (exact, see PANEL's XH).
        output_dtypes=[mx.float32, mx.float16 if half_values else mx.float32] + ([mx.float32] if fp4 else []),
    )

    if stop_after == "inputs":
        return logits, values
    dn = block.down
    if products in ("mlx", "panel", "panel_v2"):
        if products == "panel_v2":
            raw, mid_outer_m, experts, prob = _panel_v2_products(block, fp4, rows, logits, values,
                                                                 outer[0] if fp4 else None, dtype=dtype)
        elif products == "panel":
            raw, mid_outer_m, experts, prob = _panel_products(block, fp4, rows, logits, values,
                                                              outer[0] if fp4 else None, panel_layouts, dtype)
        else:
            raw, mid_outer_m, experts, prob = _mlx_products(block, fp4, rows, logits, values,
                                                            outer[0] if fp4 else None, dtype)
        mid_outer = [mid_outer_m] if fp4 else []
        h = peaks = None
        return _combine(fp4, rows, raw, mid_outer, experts, prob, dn, conv_weight, tail, part, conv_form, source,
                        trace, logits, values, outer, h, peaks, dtype)
    gu = block.gate_up
    cw13, sw13 = (HIDDEN // 8, HIDDEN // 16) if fp4 else (HIDDEN // 4, HIDDEN // 32)
    s_gu, r_gu, tile_gu = tl["gu_s"], tl["gu_r"], tl["gu_tile"]
    slots = min(TOP_K * rows, EXPERTS)
    ntile13 = 2 * MIDDLE // tile_gu
    caps = _caps(float(block.gate_cap), float(block.up_cap))
    h, peaks, experts, prob = _kernel("gate_up", fp4, caps)(
        inputs=[logits, block.bias, _route_consts(float(block.scale)), values,
                *([outer[0]] if fp4 else []), gu.codes, gu.scales, *([gu.outer] if fp4 else [])],
        template=[*common, ("T", dtype), ("S", s_gu), ("NT", 32 * s_gu), ("TILE", tile_gu),
                  ("R", r_gu), ("MC", mc), ("CW", cw13), ("SW", sw13), ("NTILE", ntile13)],
        grid=(ntile13 * 32 * s_gu, slots, 1), threadgroup=(32 * s_gu, 1, 1),
        output_shapes=[(rows * TOP_K, MIDDLE), (rows * TOP_K, ntile13), (rows * TOP_K,), (rows * TOP_K,)],
        output_dtypes=[dtype, mx.float32, mx.uint32, mx.float32],
    )

    if stop_after == "gate_up":
        return h, peaks
    dn = block.down
    cw2, sw2 = (MIDDLE // 8, MIDDLE // 16) if fp4 else (MIDDLE // 4, MIDDLE // 32)
    s_dn, r_dn, tile_dn = tl["dn_s"], tl["dn_r"], tl["dn_tile"]
    ntile2 = HIDDEN // tile_dn
    raw, *mid_outer = _kernel("down", fp4)(
        inputs=[experts, h, peaks, dn.codes, dn.scales],
        template=[*common, ("S", s_dn), ("NT", 32 * s_dn), ("TILE", tile_dn), ("R", r_dn), ("MC", mc),
                  ("CW", cw2), ("SW", sw2), ("NTILE13", ntile13)],
        grid=(ntile2 * 32 * s_dn, slots, 1), threadgroup=(32 * s_dn, 1, 1),
        output_shapes=[(rows * TOP_K, HIDDEN), *([(rows * TOP_K,)] if fp4 else [])],
        output_dtypes=[mx.float32] * (2 if fp4 else 1),
    )

    if stop_after == "down":
        return raw, experts
    return _combine(fp4, rows, raw, mid_outer, experts, prob, dn, conv_weight, tail, part, conv_form, source,
                    trace, logits, values, outer, h, peaks, dtype)


def _combine(fp4, rows, raw, mid_outer, experts, prob, dn, conv_weight, tail, part, conv_form, source,
             trace, logits, values, outer, h, peaks, dtype=mx.bfloat16):
    defines = (("CONV_FORM", conv_form), ("DIVISOR", _divisor_bits()))
    glue = GLUE
    if glue == "rows":
        cols = 64 if rows == 1 else 32
        launch = dict(inputs=[raw, *([mid_outer[0]] if fp4 else []), experts, prob, *([dn.outer] if fp4 else []),
                              conv_weight, tail.reshape(3, HIDDEN), part],
                      template=[("W", rows), ("T", dtype), ("COLS", cols)],
                      grid=(HIDDEN * rows, 1, 1), threadgroup=(cols * rows, 1, 1),
                      output_shapes=[(rows, HIDDEN), (rows, HIDDEN)],
                      output_dtypes=[dtype, mx.float32])
        rows_combine = _kernel("combine_rows", fp4, defines)
        if rows_combine.runs(f"a {rows}-row panel's combine runs as the column combine (the same bits)", **launch):
            out, conv_rows = rows_combine(**launch)
        else:
            # Issue #706: this GPU cannot run cols x rows threads in one group for this pipeline (a copy
            # round's 25-row panel asks 800). The column combine is RC6's bits too (see GLUE).
            glue = "row"
    if glue != "rows":
        out, conv_rows = _kernel("combine", fp4, defines)(
            inputs=[raw, *([mid_outer[0]] if fp4 else []), experts, prob, *([dn.outer] if fp4 else []),
                    conv_weight, tail.reshape(3, HIDDEN), part],
            template=[("W", rows), ("T", dtype)],
            grid=(HIDDEN, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(rows, HIDDEN), (rows, HIDDEN)],
            output_dtypes=[dtype, mx.float32],
        )
    if trace is not None:
        trace.update(logits=logits, values=values, outer=outer[0] if fp4 else None, h=h, peaks=peaks,
                     experts=experts, prob=prob, raw=raw, mid_outer=mid_outer[0] if fp4 else None)
    return out.reshape(source.shape), conv_rows.reshape(source.shape)


@lru_cache(maxsize=4)
def _zero_tail(width=HIDDEN):
    return mx.zeros((1, 3, width), mx.float32)


def reference_visit(layer, source, partial, tail, dtype=mx.bfloat16):
    """RC6's own statements for the same edge (model.py 533-536), for fallback and proofs."""
    from mtplx.models.inkling import model as rc6

    hidden = rc6.norm(source, layer.ffn_norm, layer.eps).astype(dtype)
    routed = layer.experts(hidden)
    cache = [None, None, None, tail]
    conv = layer.convs[3](routed, cache, 3, tape={} if source.shape[-2] > 1 else None)
    return (partial + conv.astype(mx.float32)).astype(dtype), routed.astype(mx.float32)


def prove(layer, source, partial, tail, dtype=mx.bfloat16):
    """(True, None) when the fast block gives RC6's bits on these operands, else (False, why).

    Host reads: call it outside a compiled step (at load or first use per format and width).
    """
    want = reference_visit(layer, source, partial, tail, dtype)
    got = expert_visit(layer, source, partial, tail, dtype)
    mx.eval(want, got)
    for name, a, b in zip(("output", "convolution rows"), got, want):
        view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
        if a.shape != b.shape or a.dtype != b.dtype or not bool(mx.array_equal(a.view(view), b.view(view)).item()):
            return False, f"{name} differs from RC6 at {source.shape[-2]} rows"
    return True, None


def expert_visit(layer, source, partial, tail, dtype=mx.bfloat16):
    """Stages D and E of one layer visit for a 1-32 row panel (SIGNATURES.md section 3).

    `layer` is the RC6 `model.Layer`; `source` the float32 MLP input after the depth read
    and controller, before the norm; `partial` the float32 attention-side partial sum; `tail`
    the MLP convolution's committed (1, 3, 2304) float32 tail, oldest first (zeros before
    position 3); `dtype` the stream's 16-bit type. Returns (visit output in `dtype`, the panel's
    MLP convolution input rows float32).
    """
    tail = tail if tail is not None else _zero_tail()
    _count("fast." + products_for(source.shape[-2]))
    return expert_visit_parts(layer.experts, layer.ffn_norm, layer.convs[3].weight, source, partial, tail,
                              eps=layer.eps, dtype=dtype)
