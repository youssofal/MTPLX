# Portions of this file are adapted from MLX.
# Copyright (c) 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Fixed-M4 MoE routing scaffold as two kernels (MTPLX_QWEN4_ROUTE_KERNEL).

WHAT IT REPLACES
----------------
Every one of the 48 MoE blocks runs the same ten-dispatch routing head between
the hyper read and the retained gather kernels.  From the Step-8 census
(``G-opdiet-census.md`` §2.1, rows 35-50; ``qwen4_m4_stage3.py:89-97`` and
``:127``):

  35  affine_qmv_wide_gs_64_b_8        [1,64,1]   block.gate(x)          q8/g64
  36  block_softmax_precise_bfloat16   [512,1,1]  mx.softmax(precise)
  37  arangeuint32                     [4,1,1]    argpartition scaffold
  38  carg_block_sort_bf16_u32_bn128_tn4 [1,4,1]  mx.argpartition(kth=-10)
  42  arangeuint32                     [40,1,1]   take_along_axis scaffold
  43  gather_axisbfloat16uint32        [1,10,4]   mx.take_along_axis
  45  affine_qmv_wide_gs_64_b_8        [1,1,1]    block.shared_expert_gate(x)
  46  row_reduce_small_1_reduce_sum    [4,1,1]    route_scores.sum(-1)
  49  v_Sigmoidbfloat16                [4,1,1]    mx.sigmoid(shared logit)
  50  CV2IBroadcastBD..Divide          [10,4,1]   route_scores / sum

Ten dispatches per layer, 480 per verify cycle, to produce 44 numbers and 40
indices.  This module emits the same
``(expert_ids[4,10] uint32, route_scores[4,10] bf16, shared_factor[4] bf16)``
tuple -- exactly what ``qwen4_m4_routed_glu`` and ``qwen4_m4_routed_down``
consume -- in TWO dispatches: **-8 launches/layer, -384/cycle**.

WHY TWO AND NOT ONE
-------------------
The softmax normaliser and the top-10 both reduce over all 512 experts of a
row, so a single dispatch would have to hold the whole row in one threadgroup.
That threadgroup would then also own the router GEMV -- 1.393 MB of q8 weights
read by 4 threadgroups (one per verifier row) instead of 64.  A single
threadgroup sustains order 20-40 GB/s on this part, so the fused-into-one
arrangement lands near 100 GB/s against the 294 GB/s the split GEMV measures
today: roughly 3x SLOWER on the byte-moving half to save one 0.8 us dispatch.
The split is K1 = the GEMV at MLX's own occupancy or better, K2 = the whole
44-number tail in one 4-threadgroup kernel.

BIT-EXACTNESS -- WHAT IS CLAIMED, AND FROM WHAT
-----------------------------------------------
Every boundary below is transcribed from the MLX 0.32.2 headers shipped in the
interpreter's own site-packages
(``mlx/include/mlx/backend/metal/kernels/{quantized,softmax,sort,unary_ops,
reduction/reduce_row}.h``), not from memory.  The claim is bit-identity, not a
rounding class -- a flipped near-tie changes the visible expert set, which is
not a rounding-class difference.

1. ROUTER GEMV -- ``qmv_wide_impl<bfloat16_t, 64, 8, vecs_per_tg, k_lanes>``
   (quantized.h:989).  The trace grid ``[1,64,1]`` is 64 threadgroups over
   512 output rows = 8 rows/threadgroup; the impl fixes
   ``num_simdgroups = 2`` and ``results_per_simdgroup = 32 / k_lanes``, so
   ``2 * 32 / k_lanes == 8`` pins **k_lanes = 8**.  Per output row and vector:

     lane k_lane owns groups g = k_lane, k_lane+8, ... < 40 (5 of the 40)
     per group: scale/bias widened to fp32 once, then 8 sub-chunks of 8
     per sub-chunk: w_dq[i] = fp32(scale * q[i] + bias)     (dequantize<>, bits==8)
                    acc = sum_{i=0..7} fp32(x[i]) * w_dq[i] (sequential)
                    result += acc                           (fp32)
     then a shuffle ladder down(4), down(2), down(1) -- NOT simd_sum
     then one static_cast<bfloat> on the store.

   ``vecs_per_tg`` never enters the arithmetic: each vector accumulates
   independently.  That is what lets ``VEC_LANES`` below add threads without
   moving a single rounding boundary.

2. SHARED-EXPERT GATE -- the same ``affine_qmv_wide`` instantiation at
   ``out_vec_size = 1`` (trace grid ``[1,1,1]``), folded into K1 as virtual
   output row 512 (the folded-inject trick from ``qwen4_m4_hyper_read``) and
   written to a separate ``[4]`` output so the ``[4,512]`` logits stay
   contiguous for K2.

   This is the one place the k_lanes = 8 reading is not pinned by a grid:
   ``ceil(1 / rows_per_tg) == 1`` for any rows_per_tg, so ``[1,1,1]`` says
   nothing. The supporting evidence is that EVERY other ``affine_qmv_wide``
   dispatch in the census runs 8 output rows per threadgroup regardless of N
   and of the quantization -- ``[1,320,1]`` at N=2560 (out_proj and shared
   down), ``[1,160,1]`` at N=1280 (shared gu), ``[1,2060,1]`` at N=16480
   (fused GDN in_proj, q4/g32) -- i.e. ``results_per_simdgroup`` is a constant
   of the instantiation, not a function of the output width. If that is wrong
   for N == 1, the folded row's accumulation order differs and the install
   gate's ``array_equal`` on ``shared_factor`` fails loudly on layer 0.

3. SOFTMAX -- ``softmax_single_row<bfloat16_t, float, SOFTMAX_N_READS=4>``
   (softmax.h), dispatched as 4 threadgroups x 128 threads (trace grid
   ``[512,1,1]`` is threads; 512/4 = 128 threads/row).  K2 reproduces the
   layout thread-for-thread so ``simd_max``/``simd_sum`` see the same values in
   the same lanes: per-thread max over 4 contiguous elements, simd_max, a
   32-slot threadgroup array pre-filled with -inf, a second simd_max in
   simdgroup 0; then ``fast::exp`` (softmax.h's ``softmax_exp``, explicitly the
   fast flavour), a sequential 4-term fp32 partial, simd_sum, the same
   threadgroup relay, and ``bfloat(ld[i] * (1/normalizer))``.

4. TOP-10 -- ``mx.argpartition`` is routed to the sort kernel on Metal; the
   trace kernel is ``carg_block_sort_bfloat16_uint32_bn128_tn4``, i.e. a FULL
   argsort of the 512-wide axis (128 threads x 4 per thread = 512 = one block,
   no multi-block merge).  ``BlockMergeSort`` (sort.h) is STABLE ascending:
   ``ThreadSort`` swaps only on strict ``op(vals[j+1], vals[j])``,
   ``merge_step`` takes from B only when ``op(b, a)`` is strict, and
   ``merge_partition`` is the matching stable merge-path search.  Indices enter
   as ``tgp_idxs[i] = i``.

   So ``argpartition(gates, kth=-10)[..., -10:]`` is exactly
   ``argsort(gates)[..., -10:]``: the ten greatest under the lexicographic key
   (value, index), emitted in ASCENDING (value, index) order.  Ties resolve to
   the HIGHER index -- slot 9 is the largest value and, among equal largest,
   the largest index.

   K2 encodes that key directly: ``(order_preserving_u16(gate) << 16) | index``
   in a uint32, then ten rounds of threadgroup max-extract writing slot
   ``9 - s``.  The map is exact for every non-negative finite bfloat, which is
   every softmax output.  (For a NEGATIVE NaN it would disagree with sort.h's
   NaN-last rule; softmax cannot emit one, and the install-time self-check
   compares against the stock scaffold on the real weights.)

   NOTE FOR TESTS: this is the METAL rule.  MLX's CPU ``argpartition`` is an
   unstable partial selection -- same SET, different slot ORDER (proved in
   tests/test_qwen4_route_kernel.py).  ``mx.argsort`` is stable on both
   backends, so the CPU-side reference for this kernel is argsort, never
   argpartition.

5. RENORMALISE -- ``row_reduce_small_1_reduce_sumbfloat16`` instantiates
   T == U == bfloat16 (reduce_row.h ``thread_reduce``: N_READS=4 blocks then
   the remainder, strictly ascending index order), so the 10-term sum
   accumulates IN bf16 and rounds at every add.  Then ``Divide`` (binary_ops.h
   ``return x / y`` at T = bfloat) widens to fp32 for the divide and rounds
   once on the store.  Both are pinned by CPU tests.

6. SHARED GATE SIGMOID -- ``unary_ops.h`` ``Sigmoid`` at T = bfloat16_t:

       auto y = 1 / (1 + metal::exp(metal::abs(x)));
       return (x < 0) ? y : 1 - y;

   ``metal::abs``/``metal::exp`` on bfloat are the bf16_math.h overloads that
   round the result back to bfloat, so ``exp`` rounds to bf16 BEFORE the
   reciprocal; the ``1 +`` and ``1 -`` then run in fp32 (bfloat promotes) and
   round once at the return.  An fp32 sigmoid rounded once disagrees on ~13%
   of bf16 inputs (measured on the CPU backend, test in the suite).  This is
   the same idiom the retained ``qwen4_m4_routed_glu`` kernel already ships.

RESIDUAL RISK (cannot be closed without a GPU)
----------------------------------------------
``metal::exp`` and ``1.0f/x`` resolve to ``__METAL_MAYBE_FAST_MATH__``; the
kernel therefore uses the SAME spelling MLX uses (plain ``metal::exp``, plain
``fast::exp`` inside the softmax) so both compile under whatever flag
``mx.fast.metal_kernel`` and the shipped metallib share.  Metal's ``simd_sum``
and ``simd_max`` reduction trees are reproduced by CALLING the same intrinsics
with the same lane assignment rather than by modelling them.  The gate is
construction-bound: ``install`` compares the kernel's whole tuple against the
stock scaffold on the real per-layer weights with ``mx.array_equal`` and raises
on the first mismatch, so an untrue assumption fails loudly at model build
instead of silently changing which experts run.
"""

from __future__ import annotations

from typing import Any, Callable

import mlx.core as mx

from . import hc_prefill
from .qwen4_stream_dtype import SUPPORTED_STREAM_DTYPES, kernel_suffix, specialize

ROWS = 4
TOP_K = 10
HIDDEN = 2560
NUM_EXPERTS = 512
GROUP_SIZE = 64
BITS = 8
GROUPS_PER_ROW = HIDDEN // GROUP_SIZE  # 40
BYTES_PER_ROW = HIDDEN * BITS // 8  # 2560

#: Fixed by bit-exactness, not by tuning.  ``qmv_wide_impl`` hardcodes
#: ``num_simdgroups = 2`` and derives ``results_per_simdgroup`` from
#: ``k_lanes``; the trace's 8 output rows per threadgroup leave k_lanes = 8 as
#: the only solution, and k_lanes is what fixes which of the 40 groups each
#: lane accumulates.  Changing it changes the reduction order.
K_LANES = 8
ROWS_PER_TG = 8
NTOT = NUM_EXPERTS + 1  # + the folded shared-expert gate row

#: Threads that share one output row's k-stripe set.  ``1`` is MLX's own
#: layout (all four verifier vectors live in one lane's registers, 4,160
#: threads); ``4`` gives each vector its own lane octet (16,640 threads) for
#: the same per-vector accumulation order -- bit-identical, four times the
#: threads, and the weight octet each vector lane loads is the same address in
#: the same threadgroup on the same cycle, so DRAM traffic is unchanged.
#: Which one is faster is a measurement (the PR #391 harness micro_route_kernel.py);
#: neither can change a number.
VEC_LANES_CHOICES = (1, 4)
DEFAULT_VEC_LANES = 4

#: Softmax geometry, transcribed from softmax_single_row.
SOFTMAX_N_READS = 4
TAIL_THREADS = NUM_EXPERTS // SOFTMAX_N_READS  # 128

#: Dispatches this module removes, for the microbench's launch column.
EAGER_DISPATCHES_PER_LAYER = 10
FUSED_DISPATCHES_PER_LAYER = 2

#: Bits of the shared-expert gate's group-64 pack, the row K1 folds in beside
#: the router rows: 8 (Optimized Speed) or 4 (Bare Speed).  The router itself
#: is 8-bit group 64 in both packs.
SHARED_GATE_BITS = (8, 4)

#: Compiled (logits, tail) kernels per (shared_gate_bits, stream dtype); BF16
#: 8-bit keeps the original names.
_KERNELS: dict[tuple[int, Any], tuple[Any, Any]] = {}
#: Compiled standalone tail-only kernels (ROUTE_TAIL_ONLY) per stream dtype for
#: non-stage-3 Qwen4 packs (e.g. Bare-Speed Q4/g64 and Q2 on M1/M2).
_TAIL_ONLY_KERNELS: dict[Any, Any] = {}


def router_bytes_per_layer() -> int:
    """q8 router pack + the folded shared gate, in bytes.

    1,392,640 for the router (the census's ``router 1.393 MB``) plus 2,720 for
    the shared-expert gate.  This is the DRAM floor K1 reads once per layer at
    any ``VEC_LANES``.
    """

    router = (
        NUM_EXPERTS * BYTES_PER_ROW + 2 * NUM_EXPERTS * GROUPS_PER_ROW * 2
    )
    shared = BYTES_PER_ROW + 2 * GROUPS_PER_ROW * 2
    return router + shared


_LOGITS_HEADER = """
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
"""


# ---------------------------------------------------------------------------
# K1 -- router GEMV + folded shared-expert-gate GEMV.
#
# Transcribes qmv_wide_impl<bfloat16_t, 64, 8, ., k_lanes = 8>.  VEC_LANES
# only decides how many of the four verifier vectors a lane keeps in
# registers; the per-(row, vector) accumulation is byte-for-byte the same
# sequence in both arms.
# ---------------------------------------------------------------------------
_LOGITS_SOURCE = """
    constexpr int RK = 2560;
    constexpr int RGS = 64;
    constexpr int RNG = RK / RGS;                // 40
    constexpr int RSUB = 8;
    constexpr int RNEXP = 512;
    constexpr int RNTOT = RNEXP + 1;
    constexpr int RKLANES = 8;
    constexpr int RROWS_PER_TG = 8;
    constexpr int RVECS = 4;

    constexpr int VL = VEC_LANES;
    constexpr int RV = RVECS / VL;               // vectors per lane
    constexpr int RPR = RKLANES * VL;            // threads per output row

    constexpr int RPS = 32 / RPR;                // output rows per simdgroup

    // Indexed off the simdgroup attributes, not off a linear thread id, so the
    // eight k-lanes that feed one shuffle ladder are provably inside one
    // simdgroup. At VL == 1 this is qmv_wide_impl's own mapping verbatim
    // (k_lane = simd_lid % 8, sg_row = simd_lid / 8, four rows per simdgroup,
    // two simdgroups per threadgroup).
    const uint blk = threadgroup_position_in_grid.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;

    const int row_in_tg = int(sgid) * RPS + int(slid) / RPR;
    const int rem = int(slid) % RPR;
    const int v_lane = rem / RKLANES;
    const int k_lane = rem % RKLANES;

    const int out_row = int(blk) * RROWS_PER_TG + row_in_tg;
    // qmv_wide_impl clamps with min(out_row, out_vec_size - 1) and drops the
    // store; the clamped lanes read a valid row so the loop stays branch-free.
    const int row = out_row < RNTOT ? out_row : (RNTOT - 1);
    const bool is_shared = (row == RNEXP);

    const device uchar* wrow = is_shared
        ? ((const device uchar*)gate_weights)
        : ((const device uchar*)router_weights + (size_t)row * RK);
    const device bfloat* srow = is_shared
        ? gate_scales
        : (router_scales + (size_t)row * RNG);
    const device bfloat* brow = is_shared
        ? gate_biases
        : (router_biases + (size_t)row * RNG);

    float result[RV];
    #pragma clang loop unroll(full)
    for (int j = 0; j < RV; ++j) result[j] = 0.0f;

    for (int g = k_lane; g < RNG; g += RKLANES) {
        const float scale = float(srow[g]);
        const float bias = float(brow[g]);
        #pragma clang loop unroll(full)
        for (int sc = 0; sc < RGS / RSUB; ++sc) {
            const int k0 = g * RGS + sc * RSUB;
            const device uchar* wc = wrow + k0;
            float w_dq[RSUB];
            #pragma clang loop unroll(full)
            for (int i = 0; i < RSUB; ++i) {
                // dequantize<float, 8, 8>: static_cast<U>(s * w[i] + b)
                w_dq[i] = float(scale * wc[i] + bias);
            }
            #pragma clang loop unroll(full)
            for (int j = 0; j < RV; ++j) {
                const int v = v_lane * RV + j;
                const device bfloat* xc = x + (size_t)v * RK + k0;
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < RSUB; ++i) {
                    acc += float(xc[i]) * w_dq[i];
                }
                result[j] += acc;
            }
        }
    }

    // The k_lanes == 8 arm of qmv_wide_impl's shuffle ladder, verbatim.
    // simd_sum would mix the four output rows a simdgroup spans.
    #pragma clang loop unroll(full)
    for (int j = 0; j < RV; ++j) {
        result[j] += simd_shuffle_down(result[j], 4);
        result[j] += simd_shuffle_down(result[j], 2);
        result[j] += simd_shuffle_down(result[j], 1);
    }

    if (k_lane == 0 && out_row < RNTOT) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < RV; ++j) {
            const int v = v_lane * RV + j;
            if (is_shared) {
                shared_logits[v] = bfloat(result[j]);
            } else {
                logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);
            }
        }
    }
"""


_TAIL_HEADER = """
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    // Order-preserving map from a bfloat to a uint16 so that
    //   key(a) < key(b)  <=>  a < b
    // for every non-NaN bfloat.  Softmax outputs are finite and >= 0, so the
    // sign branch is only exercised by the tests' constructed inputs.
    inline uint route_sort_key(bfloat v, uint idx) {
        const ushort u = as_type<ushort>(v);
        const ushort k = (u & 0x8000) ? (ushort)(~u) : (ushort)(u | 0x8000);
        return ((uint)k << 16) | idx;
    }
"""


# ---------------------------------------------------------------------------
# K2 -- softmax -> stable top-10 -> gather -> bf16 renormalise -> shared
# sigmoid, one threadgroup per verifier row.
# ---------------------------------------------------------------------------
_TAIL_SOURCE = """
    constexpr int TNEXP = 512;
    constexpr int TTOPK = 10;
    constexpr int TNR = 4;
    constexpr int TNT = 128;
    constexpr int TNSG = TNT / 32;

    const uint gid = threadgroup_position_in_grid.x;      // verifier row
    const uint lid = thread_position_in_threadgroup.x;
    const uint slid = thread_index_in_simdgroup;
    const uint sgid = simdgroup_index_in_threadgroup;

    threadgroup float local_max[32];
    threadgroup float local_norm[32];
    threadgroup uint keys[TNEXP];
    threadgroup bfloat gate_values[TNEXP];
    threadgroup uint partial[TNSG];
    threadgroup uint selected[TTOPK];

    const device bfloat* in = logits + (size_t)gid * TNEXP + lid * TNR;

    // ---- softmax_single_row<bfloat16_t, float, 4>, layout-for-layout -----
    float ld[TNR];
    #pragma clang loop unroll(full)
    for (int i = 0; i < TNR; ++i) ld[i] = float(in[i]);

    if (sgid == 0) {
        local_max[slid] = -metal::numeric_limits<float>::infinity();
        local_norm[slid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Limits<AccT>::finite_min, exactly as softmax_single_row seeds it.
    float maxval = -metal::numeric_limits<float>::max();
    #pragma clang loop unroll(full)
    for (int i = 0; i < TNR; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
    maxval = simd_max(maxval);
    if (slid == 0) local_max[sgid] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        maxval = simd_max(local_max[slid]);
        if (slid == 0) local_max[0] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];

    float normalizer = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < TNR; ++i) {
        // softmax.h softmax_exp() is fast::exp, explicitly.
        const float e = fast::exp(ld[i] - maxval);
        ld[i] = e;
        normalizer += e;
    }
    normalizer = simd_sum(normalizer);
    if (slid == 0) local_norm[sgid] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        normalizer = simd_sum(local_norm[slid]);
        if (slid == 0) local_norm[0] = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = 1.0f / local_norm[0];

    #pragma clang loop unroll(full)
    for (int i = 0; i < TNR; ++i) {
        const int idx = int(lid) * TNR + i;
        const bfloat g = bfloat(ld[i] * normalizer);
        gate_values[idx] = g;
        keys[idx] = route_sort_key(g, (uint)idx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- top-10 under the stable ascending sort's (value, index) key ----
    // Slot 9 is written first: the stock path slices the LAST ten of an
    // ascending argsort, so slot j holds the (10 - j)-th largest.
    // Two barriers per round (20 total vs 40): the loop-end barrier already
    // separates each round's read of partial[] and write to keys[] from the
    // next round's reads and writes, and only lid == 0 computes winner.
    for (int s = 0; s < TTOPK; ++s) {
        uint best = 0u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < TNR; ++i) {
            best = max(best, keys[lid * TNR + i]);
        }
        best = simd_max(best);
        if (slid == 0) partial[sgid] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0) {
            uint winner = partial[0];
            for (int g = 1; g < TNSG; ++g) winner = max(winner, partial[g]);
            selected[TTOPK - 1 - s] = winner;
            // Keys are unique in their low 16 bits, and every real key has the
            // order-map's sign bit set, so 0 can never win a later round.
            keys[winner & 0xFFFFu] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- gather, bf16 renormalise, shared-gate sigmoid ------------------
    if (lid == 0) {
        bfloat picked[TTOPK];
        #pragma clang loop unroll(full)
        for (int j = 0; j < TTOPK; ++j) {
            const uint idx = selected[j] & 0xFFFFu;
            expert_ids[gid * TTOPK + j] = idx;
            picked[j] = gate_values[idx];
        }
        // row_reduce_small instantiates T == U == bfloat: Sum::init, then one
        // rounded bf16 add per element in ascending slot order.
        bfloat total = bfloat(0.0f);
        #pragma clang loop unroll(full)
        for (int j = 0; j < TTOPK; ++j) total = picked[j] + total;
        #pragma clang loop unroll(full)
        for (int j = 0; j < TTOPK; ++j) {
            route_scores[gid * TTOPK + j] = picked[j] / total;
        }
#ifndef ROUTE_TAIL_ONLY
        // unary_ops.h Sigmoid at T = bfloat16_t, exactly as spelled there.
        const bfloat sx = shared_logits[gid];
        auto sigmoid_y = 1 / (1 + metal::exp(metal::abs(sx)));
        shared_factor[gid] = sx < bfloat(0.0f)
            ? bfloat(sigmoid_y)
            : bfloat(1 - sigmoid_y);
#endif
    }
"""


# The one place K1 decodes weights.  A 4-bit shared-gate row is decoded the
# way ``dequantize<float, 8, 4>`` decodes it inside ``qmv_wide_impl``
# (quantized.h): two values a byte, low nibble first, scaled by {s, s / 16},
# from byte ``k0 / 2`` of the row; the router rows keep the 8-bit decode.
_Q8_DEQUANT = """            const device uchar* wc = wrow + k0;
            float w_dq[RSUB];
            #pragma clang loop unroll(full)
            for (int i = 0; i < RSUB; ++i) {
                // dequantize<float, 8, 8>: static_cast<U>(s * w[i] + b)
                w_dq[i] = float(scale * wc[i] + bias);
            }
"""
_Q4_SHARED_DEQUANT = """            const device uchar* wc = wrow + (is_shared ? k0 / 2 : k0);
            float w_dq[RSUB];
            if (is_shared) {
                // dequantize<float, 8, 4>: two values a byte at {s, s / 16}
                const float sc4[2] = {scale, scale / 16.0f};
                #pragma clang loop unroll(full)
                for (int i = 0; i < RSUB / 2; ++i) {
                    w_dq[2 * i] = float(sc4[0] * (wc[i] & 0x0f) + bias);
                    w_dq[2 * i + 1] = float(sc4[1] * (wc[i] & 0xf0) + bias);
                }
            } else {
                #pragma clang loop unroll(full)
                for (int i = 0; i < RSUB; ++i) {
                    // dequantize<float, 8, 8>: static_cast<U>(s * w[i] + b)
                    w_dq[i] = float(scale * wc[i] + bias);
                }
            }
"""


def _check_shared_gate_bits(shared_gate_bits: int) -> int:
    if int(shared_gate_bits) not in SHARED_GATE_BITS:
        raise ValueError(
            f"route kernel: shared gate bits {shared_gate_bits} is not one of {SHARED_GATE_BITS}"
        )
    return int(shared_gate_bits)


def logits_body(shared_gate_bits: int = 8) -> str:
    """K1's body for the shared gate's width (8 is the shipped text, byte for byte)."""

    if _check_shared_gate_bits(shared_gate_bits) == 8:
        return _LOGITS_SOURCE
    if _LOGITS_SOURCE.count(_Q8_DEQUANT) != 1:
        raise RuntimeError("route kernel: K1's weight decode changed; the 4-bit edit no longer applies once")
    return _LOGITS_SOURCE.replace(_Q8_DEQUANT, _Q4_SHARED_DEQUANT)


def logits_kernel_name(shared_gate_bits: int = 8) -> str:
    base = "mtplx_qwen4_m4_route_logits"
    return base if _check_shared_gate_bits(shared_gate_bits) == 8 else f"{base}_sg{int(shared_gate_bits)}"


def route_tail_supported(
    num_experts: int,
    top_k: int,
    *,
    rows: int = ROWS,
) -> bool:
    """Hardware capability gate for the fused softmax + top-k + renormalise tail."""

    e = int(num_experts)
    k = int(top_k)
    r = int(rows)
    if r <= 0 or e <= 0 or k <= 0 or k > e:
        return False
    # softmax_single_row tiles 4 elements per thread across 32-lane simdgroups.
    if e % (SOFTMAX_N_READS * 32) != 0:
        return False
    threads = e // SOFTMAX_N_READS
    if threads <= 0 or threads > hc_prefill.device_threadgroup_cap():
        return False
    nsg = threads // 32
    # TG memory: local_max[32] + local_norm[32] + keys[E] + gate_values[E] + partial[nsg] + selected[K]
    tg_bytes = (32 + 32) * 4 + e * 4 + e * 2 + nsg * 4 + k * 4
    return tg_bytes <= 32768


def route_geometry_supported(
    rows: int,
    hidden: int,
    num_experts: int,
    top_k: int,
    *,
    group_size: int = GROUP_SIZE,
    bits: int = BITS,
) -> bool:
    """Hardware capability gate for the full two-dispatch Q8 MoE route head."""

    r = int(rows)
    h = int(hidden)
    gs = int(group_size)
    if r not in (1, 2, 4) or int(bits) != 8:
        return False
    if gs <= 0 or gs % 8 != 0 or h <= 0 or h % gs != 0:
        return False
    return route_tail_supported(num_experts, top_k, rows=r)


def logits_source(
    shared_gate_bits: int = 8,
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    num_experts: int = NUM_EXPERTS,
    group_size: int = GROUP_SIZE,
) -> str:
    """Return the folded router/shared-gate GEMV source for the given geometry."""

    body = logits_body(shared_gate_bits)
    if (rows, hidden, num_experts, group_size) != (ROWS, HIDDEN, NUM_EXPERTS, GROUP_SIZE):
        body = (
            body.replace("constexpr int RK = 2560;", f"constexpr int RK = {int(hidden)};", 1)
            .replace("constexpr int RGS = 64;", f"constexpr int RGS = {int(group_size)};", 1)
            .replace("constexpr int RNEXP = 512;", f"constexpr int RNEXP = {int(num_experts)};", 1)
            .replace("constexpr int RVECS = 4;", f"constexpr int RVECS = {int(rows)};", 1)
        )
    return _LOGITS_HEADER + body


def tail_source(
    *,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
) -> str:
    """Return the softmax/top-k/renormalise/sigmoid tail source for the given geometry."""

    body = _TAIL_SOURCE
    if (num_experts, top_k) != (NUM_EXPERTS, TOP_K):
        tnt = int(num_experts) // SOFTMAX_N_READS
        body = (
            body.replace("constexpr int TNEXP = 512;", f"constexpr int TNEXP = {int(num_experts)};", 1)
            .replace("constexpr int TTOPK = 10;", f"constexpr int TTOPK = {int(top_k)};", 1)
            .replace("constexpr int TNT = 128;", f"constexpr int TNT = {tnt};", 1)
        )
    return _TAIL_HEADER + body


def logits_geometry(
    vec_lanes: int = DEFAULT_VEC_LANES,
    *,
    num_experts: int = NUM_EXPERTS,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return ``(grid, threadgroup)`` in THREADS for K1."""

    if vec_lanes not in VEC_LANES_CHOICES:
        raise ValueError(
            f"route kernel vec_lanes={vec_lanes}: want one of {VEC_LANES_CHOICES}"
        )
    threads = ROWS_PER_TG * K_LANES * vec_lanes
    ntot = int(num_experts) + 1
    blocks = (ntot + ROWS_PER_TG - 1) // ROWS_PER_TG
    return ((threads * blocks, 1, 1), (threads, 1, 1))


def tail_geometry(
    *,
    rows: int = ROWS,
    num_experts: int = NUM_EXPERTS,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return ``(grid, threadgroup)`` in THREADS for K2."""

    tail_threads = int(num_experts) // SOFTMAX_N_READS
    return ((tail_threads * int(rows), 1, 1), (tail_threads, 1, 1))


def _projection_fields(projection: Any, name: str) -> tuple[Any, Any, Any]:
    weight = getattr(projection, "weight", None)
    scales = getattr(projection, "scales", None)
    biases = getattr(projection, "biases", None)
    if weight is None or scales is None or biases is None:
        raise ValueError(
            f"MTPLX_QWEN4_ROUTE_KERNEL: {name} is not an affine-quantized "
            "projection; the kernel reads a q8/g64 pack directly"
        )
    return weight, scales, biases


def _check_routing(block: Any, label: str) -> tuple[int, int]:
    num_experts = int(getattr(block, "num_experts", -1))
    top_k = int(getattr(block, "top_k", -1))
    if not route_tail_supported(num_experts, top_k, rows=ROWS):
        raise ValueError(
            f"{label}: unsupported routing geometry (num_experts={num_experts}, "
            f"top_k={top_k}); requires num_experts divisible by 128 within TG budget "
            "and 1 <= top_k <= num_experts"
        )
    if not bool(getattr(block, "norm_topk_prob", False)):
        raise ValueError(
            f"{label}: requires top-k probability normalization; the kernel "
            "always renormalises"
        )
    return num_experts, top_k


def check_contract(block: Any, *, index: int) -> tuple[int, int, int, int]:
    """Validate the router and shared-gate packs dynamically. Raises on mismatch.

    Returns ``(hidden, num_experts, top_k, group_size)`` when valid.
    """

    label = f"MTPLX_QWEN4_ROUTE_KERNEL layer {index}"
    num_experts, top_k = _check_routing(block, label)
    gate = block.gate
    group_size = int(getattr(gate, "group_size", -1))
    if int(getattr(gate, "bits", -1)) != BITS:
        raise ValueError(
            f"{label}: mlp.gate bits={getattr(gate, 'bits', None)} (want {BITS})"
        )
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError(
            f"{label}: mlp.gate group_size={getattr(gate, 'group_size', None)} "
            "(want positive multiple of 8)"
        )
    gate_w, _, _ = _projection_fields(gate, f"{label}: mlp.gate")
    if gate_w.ndim != 2 or int(gate_w.shape[0]) != num_experts:
        raise ValueError(
            f"{label}: mlp.gate.weight shape {tuple(gate_w.shape)} "
            f"(want ({num_experts}, hidden // 4))"
        )
    hidden = int(gate_w.shape[1]) * 4
    if not route_geometry_supported(
        ROWS, hidden, num_experts, top_k, group_size=group_size, bits=BITS
    ):
        raise ValueError(
            f"{label}: unsupported geometry hidden={hidden}, num_experts={num_experts}, "
            f"top_k={top_k}, group_size={group_size}"
        )
    shared_gate_bits = int(getattr(block.shared_expert_gate, "bits", -1))
    if shared_gate_bits not in SHARED_GATE_BITS:
        raise ValueError(
            f"{label}: mlp.shared_expert_gate bits={shared_gate_bits} "
            f"(want one of {SHARED_GATE_BITS})"
        )
    groups_per_row = hidden // group_size
    specs = (
        ("mlp.gate", block.gate, BITS, (num_experts, hidden // 4)),
        (
            "mlp.shared_expert_gate",
            block.shared_expert_gate,
            shared_gate_bits,
            (1, hidden * shared_gate_bits // 32),
        ),
    )
    expected_stream_dtype = None
    for name, projection, bits, weight_shape in specs:
        if int(getattr(projection, "bits", -1)) != bits:
            raise ValueError(
                f"{label}: {name} bits={getattr(projection, 'bits', None)} "
                f"(want {bits})"
            )
        if int(getattr(projection, "group_size", -1)) != group_size:
            raise ValueError(
                f"{label}: {name} group_size="
                f"{getattr(projection, 'group_size', None)} (want {group_size})"
            )
        if str(getattr(projection, "mode", "")) != "affine":
            raise ValueError(
                f"{label}: {name} mode={getattr(projection, 'mode', None)!r} "
                "(want 'affine')"
            )
        weight, scales, biases = _projection_fields(projection, f"{label}: {name}")
        meta_shape = (weight_shape[0], groups_per_row)
        for field, arr, want in (
            ("weight", weight, weight_shape),
            ("scales", scales, meta_shape),
            ("biases", biases, meta_shape),
        ):
            if tuple(arr.shape) != want:
                raise ValueError(
                    f"{label}: {name}.{field} shape {tuple(arr.shape)} "
                    f"(want {want})"
                )
            if field == "weight":
                if arr.dtype != mx.uint32:
                    raise ValueError(
                        f"{label}: {name}.{field} dtype {arr.dtype} "
                        f"(want {mx.uint32})"
                    )
                continue
            if arr.dtype not in SUPPORTED_STREAM_DTYPES:
                raise ValueError(
                    f"{label}: {name}.{field} dtype {arr.dtype} "
                    "(want bfloat16, or float16 on an FP16 pack)"
                )
            if expected_stream_dtype is None:
                expected_stream_dtype = arr.dtype
            elif arr.dtype != expected_stream_dtype:
                raise ValueError(
                    f"{label}: {name}.{field} dtype {arr.dtype} "
                    f"(want {expected_stream_dtype})"
                )
    return hidden, num_experts, top_k, group_size


def check_input(x: mx.array, *, rows: int = ROWS, hidden: int = HIDDEN) -> None:
    """Validate the hidden-state view handed to the route kernel."""

    actual_rows = 1
    for s in x.shape[:-1]:
        actual_rows *= int(s)
    if int(x.shape[-1]) != int(hidden) or actual_rows != int(rows):
        raise ValueError(
            f"MTPLX_QWEN4_ROUTE_KERNEL is wired for exactly [{rows}, {hidden}]; "
            f"got {tuple(x.shape)}"
        )
    if x.dtype not in SUPPORTED_STREAM_DTYPES:
        raise ValueError(
            f"MTPLX_QWEN4_ROUTE_KERNEL: hidden dtype {x.dtype} "
            "(want bfloat16, or float16 on an FP16 pack)"
        )


def bind(
    vec_lanes: int = DEFAULT_VEC_LANES,
    shared_gate_bits: int = 8,
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
    group_size: int = GROUP_SIZE,
) -> Callable[..., tuple]:
    """Bind the two-dispatch route head for any supported geometry.

    The returned callable takes the MoE block's own hidden view and the two
    quantized packs and returns the tuple the retained kernels consume:
    ``(expert_ids [rows,top_k] uint32, route_scores [rows,top_k] bf16,
    shared_factor [rows] bf16)``.  ``shared_gate_bits`` is the width of the
    shared-expert gate's pack (``SHARED_GATE_BITS``).
    """

    if vec_lanes not in VEC_LANES_CHOICES:
        raise ValueError(
            f"route kernel vec_lanes={vec_lanes}: want one of {VEC_LANES_CHOICES}"
        )
    shared_gate_bits = _check_shared_gate_bits(shared_gate_bits)
    if not route_geometry_supported(
        rows, hidden, num_experts, top_k, group_size=group_size, bits=BITS
    ):
        raise ValueError(
            f"route kernel unsupported geometry: rows={rows}, hidden={hidden}, "
            f"num_experts={num_experts}, top_k={top_k}, group_size={group_size}"
        )

    logits_grid, logits_threadgroup = logits_geometry(
        vec_lanes, num_experts=num_experts
    )
    tail_grid, tail_threadgroup = tail_geometry(rows=rows, num_experts=num_experts)
    geom_key = (int(rows), int(hidden), int(num_experts), int(top_k), int(group_size))
    is_default = geom_key == (ROWS, HIDDEN, NUM_EXPERTS, TOP_K, GROUP_SIZE)
    geom_tag = "" if is_default else f"_r{rows}_h{hidden}_e{num_experts}_k{top_k}_g{group_size}"

    def _kernels(dtype):
        key = (shared_gate_bits, dtype) if is_default else (shared_gate_bits, dtype, geom_key)
        kernels = _KERNELS.get(key)
        if kernels is None:
            if is_default and shared_gate_bits == 8:
                l_body = _LOGITS_SOURCE
            else:
                l_src = logits_source(
                    shared_gate_bits,
                    rows=rows,
                    hidden=hidden,
                    num_experts=num_experts,
                    group_size=group_size,
                )
                l_body = l_src[len(_LOGITS_HEADER) :]
            if is_default:
                t_body = _TAIL_SOURCE
            else:
                t_src = tail_source(num_experts=num_experts, top_k=top_k)
                t_body = t_src[len(_TAIL_HEADER) :]
            logits_kernel = mx.fast.metal_kernel(
                name=logits_kernel_name(shared_gate_bits) + geom_tag + kernel_suffix(dtype),
                input_names=[
                    "x",
                    "router_weights",
                    "router_scales",
                    "router_biases",
                    "gate_weights",
                    "gate_scales",
                    "gate_biases",
                ],
                output_names=["logits", "shared_logits"],
                header=specialize(_LOGITS_HEADER, dtype),
                source=specialize(l_body, dtype),
                ensure_row_contiguous=True,
            )
            tail_kernel = mx.fast.metal_kernel(
                name="mtplx_qwen4_m4_route_tail" + geom_tag + kernel_suffix(dtype),
                input_names=["logits", "shared_logits"],
                output_names=["expert_ids", "route_scores", "shared_factor"],
                header=specialize(_TAIL_HEADER, dtype),
                source=specialize(t_body, dtype),
                ensure_row_contiguous=True,
            )
            kernels = (logits_kernel, tail_kernel)
            _KERNELS[key] = kernels
        return kernels

    def route(
        x,
        router_weights,
        router_scales,
        router_biases,
        gate_weights,
        gate_scales,
        gate_biases,
    ):
        dtype = x.dtype
        logits_kernel, tail_kernel = _kernels(dtype)
        logits, shared_logits = logits_kernel(
            inputs=[
                x,
                router_weights,
                router_scales,
                router_biases,
                gate_weights,
                gate_scales,
                gate_biases,
            ],
            template=[("VEC_LANES", vec_lanes)],
            grid=logits_grid,
            threadgroup=logits_threadgroup,
            output_shapes=[(rows, num_experts), (rows,)],
            output_dtypes=[dtype, dtype],
        )
        expert_ids, route_scores, shared_factor = tail_kernel(
            inputs=[logits, shared_logits],
            grid=tail_grid,
            threadgroup=tail_threadgroup,
            output_shapes=[(rows, top_k), (rows, top_k), (rows,)],
            output_dtypes=[mx.uint32, dtype, dtype],
        )
        return expert_ids, route_scores, shared_factor

    return route


def tail_kernel(dtype: Any = mx.bfloat16):
    """Return the compiled default-geometry route tail kernel for ``dtype``."""

    key = (8, dtype)
    kernels = _KERNELS.get(key)
    if kernels is None:
        logits_k = mx.fast.metal_kernel(
            name=logits_kernel_name(8) + kernel_suffix(dtype),
            input_names=[
                "x",
                "router_weights",
                "router_scales",
                "router_biases",
                "gate_weights",
                "gate_scales",
                "gate_biases",
            ],
            output_names=["logits", "shared_logits"],
            header=specialize(_LOGITS_HEADER, dtype),
            source=specialize(_LOGITS_SOURCE, dtype),
            ensure_row_contiguous=True,
        )
        tail_k = mx.fast.metal_kernel(
            name="mtplx_qwen4_m4_route_tail" + kernel_suffix(dtype),
            input_names=["logits", "shared_logits"],
            output_names=["expert_ids", "route_scores", "shared_factor"],
            header=specialize(_TAIL_HEADER, dtype),
            source=specialize(_TAIL_SOURCE, dtype),
            ensure_row_contiguous=True,
        )
        kernels = (logits_k, tail_k)
        _KERNELS[key] = kernels
    return kernels[1]


def tail_only_source(
    dtype: Any = mx.float16,
    *,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
) -> tuple[str, str]:
    """Return ``(header, source)`` for the standalone ROUTE_TAIL_ONLY kernel."""

    header = "#define ROUTE_TAIL_ONLY\n" + specialize(_TAIL_HEADER, dtype)
    raw = tail_source(num_experts=num_experts, top_k=top_k)[len(_TAIL_HEADER) :]
    source = specialize(raw, dtype)
    return header, source


def _block_gate_stream_dtype(block: Any) -> Any | None:
    gate = getattr(block, "gate", None)
    if gate is None:
        return None
    scales = getattr(gate, "scales", None)
    if scales is not None:
        return scales.dtype
    weight = getattr(gate, "weight", None)
    if weight is not None:
        return weight.dtype
    return None


def check_tail_contract(
    block: Any, *, index: int, allowed_dtypes: tuple[Any, ...] = SUPPORTED_STREAM_DTYPES
) -> Any:
    """Validate an MoE block for standalone routing-tail fusion; returns its stream dtype."""

    label = f"MTPLX_QWEN4_ROUTE_TAIL layer {index}"
    _check_routing(block, label)
    dtype = _block_gate_stream_dtype(block)
    if dtype not in allowed_dtypes:
        raise ValueError(
            f"{label}: mlp.gate stream dtype {dtype!r} not in {allowed_dtypes!r}"
        )
    return dtype


def _bind_tail_only(
    dtype: Any,
    *,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
    rows: int = ROWS,
) -> Callable[[mx.array], tuple[mx.array, mx.array]]:
    geom = (int(num_experts), int(top_k), int(rows))
    is_default = geom == (NUM_EXPERTS, TOP_K, ROWS)
    key = dtype if is_default else (dtype, geom)
    kernel = _TAIL_ONLY_KERNELS.get(key)
    if kernel is None:
        header, source = tail_only_source(dtype, num_experts=num_experts, top_k=top_k)
        tag = "" if is_default else f"_e{num_experts}_k{top_k}_r{rows}"
        kernel = mx.fast.metal_kernel(
            name="mtplx_qwen4_m4_route_tail_only" + tag + kernel_suffix(dtype),
            input_names=["logits"],
            output_names=["expert_ids", "route_scores"],
            header=header,
            source=source,
            ensure_row_contiguous=True,
        )
        _TAIL_ONLY_KERNELS[key] = kernel
    tail_grid, tail_threadgroup = tail_geometry(rows=rows, num_experts=num_experts)

    def tail(logits: mx.array) -> tuple[mx.array, mx.array]:
        return kernel(
            inputs=[logits],
            grid=tail_grid,
            threadgroup=tail_threadgroup,
            output_shapes=[(rows, top_k), (rows, top_k)],
            output_dtypes=[mx.uint32, dtype],
        )

    return tail


def _stock_tail_only(logits: mx.array, *, top_k: int = TOP_K) -> tuple[mx.array, mx.array]:
    gates = mx.softmax(logits, axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-int(top_k), axis=-1)[..., -int(top_k) :]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    return inds.astype(mx.uint32), scores.astype(logits.dtype)


def _probe_tail_only_exact(
    tail: Callable[[mx.array], tuple[mx.array, mx.array]],
    *,
    dtype: Any,
    representative_block: Any | None = None,
    hidden_size: int | None = None,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
) -> tuple[bool, str | None]:
    """Prove bit-exact parity of the standalone routing-tail kernel on this GPU."""

    from mtplx.compile_state import compiled_step_body
    from mtplx.qwen4_m4_stage3 import _same_bits

    # Probe logits directly (covers normal scale, near-ties, tiny scale, and all-zeros ties).
    base = mx.sin(
        mx.arange(ROWS * num_experts, dtype=mx.float32) * 0.0009765625
    ).reshape(ROWS, num_experts)
    noise = mx.random.normal((ROWS, num_experts), key=mx.random.key(0))
    logit_probes = [
        rows.astype(dtype)
        for rows in (
            base,
            noise,
            noise * 0.001,
            mx.zeros((ROWS, num_experts), dtype=mx.float32),
        )
    ]
    stock_fn = mx.compile(lambda l: _stock_tail_only(l, top_k=top_k))
    fused_fn = mx.compile(tail)
    for idx, probe in enumerate(logit_probes):
        with compiled_step_body():
            checks = [_same_bits(w, g) for w, g in zip(stock_fn(probe), fused_fn(probe))]
        mx.eval(checks)
        for name, ok in zip(("expert_ids", "route_scores"), checks):
            if not ok.item():
                return False, f"logit_probe_{idx}_{name}_mismatch"

    # Also verify end-to-end through one representative block's `_verify_route`
    # when available, matching PR #660's exact compiled path.
    if (
        representative_block is not None
        and hasattr(representative_block, "_verify_route")
        and hidden_size is not None
        and hidden_size > 0
    ):
        sample = mx.sin(mx.arange(ROWS * hidden_size, dtype=mx.float32) * 0.0009765625).reshape(
            1, ROWS, hidden_size
        )
        h_noise = mx.random.normal(sample.shape, key=mx.random.key(0))
        h_probes = [
            rows.astype(dtype)
            for rows in (sample, h_noise, h_noise * 0.001, mx.zeros_like(sample))
        ]
        stock_block = mx.compile(lambda h: representative_block._verify_route(h))
        fused_block = mx.compile(lambda h: representative_block._verify_route(h, tail))
        for idx, probe in enumerate(h_probes):
            with compiled_step_body():
                checks = [
                    _same_bits(w, g)
                    for w, g in zip(stock_block(probe), fused_block(probe))
                ]
            mx.eval(checks)
            for name, ok in zip(("expert_ids", "route_scores"), checks):
                if not ok.item():
                    return False, f"block_probe_{idx}_{name}_mismatch"
    return True, None


def install_route_tail(inner: Any) -> dict[str, Any]:
    """Install the bit-exact standalone routing-tail kernel on eligible Qwen4 MoE blocks.

    Supports any MoE routing geometry that satisfies :func:`route_tail_supported`.
    Safe by construction: non-matching configs, non-Metal environments, or any
    failed GPU bit-exactness probe leave stock routing untouched.
    """

    if not mx.metal.is_available():
        return {"installed": False, "reason": "no_metal"}
    layers = getattr(inner, "layers", None) or ()
    blocks = [getattr(layer, "mlp", None) for layer in layers]
    blocks = [b for b in blocks if b is not None and hasattr(b, "_verify_route")]
    if not blocks:
        return {"installed": False, "reason": "no_eligible_blocks"}

    stream_dtype: Any | None = None
    expected_geom: tuple[int, int] | None = None
    for index, block in enumerate(blocks):
        try:
            dtype = check_tail_contract(block, index=index)
        except ValueError as exc:
            return {"installed": False, "reason": f"contract_mismatch:{exc}"}
        geom = (int(block.num_experts), int(block.top_k))
        if expected_geom is None:
            expected_geom = geom
        elif geom != expected_geom:
            return {"installed": False, "reason": "mixed_routing_geometry"}
        if stream_dtype is None:
            stream_dtype = dtype
        elif dtype != stream_dtype:
            return {"installed": False, "reason": "mixed_stream_dtypes"}

    assert expected_geom is not None
    num_experts, top_k = expected_geom
    if (num_experts, top_k) == (NUM_EXPERTS, TOP_K):
        tail = _bind_tail_only(stream_dtype)
    else:
        tail = _bind_tail_only(stream_dtype, num_experts=num_experts, top_k=top_k)
    hidden_size = int(getattr(getattr(inner, "args", None), "hidden_size", 0) or 0)
    try:
        if (num_experts, top_k) == (NUM_EXPERTS, TOP_K):
            ok, mismatch = _probe_tail_only_exact(
                tail,
                dtype=stream_dtype,
                representative_block=blocks[0],
                hidden_size=hidden_size or None,
            )
        else:
            ok, mismatch = _probe_tail_only_exact(
                tail,
                dtype=stream_dtype,
                representative_block=blocks[0],
                hidden_size=hidden_size or None,
                num_experts=num_experts,
                top_k=top_k,
            )
    except Exception as exc:
        return {"installed": False, "reason": f"probe_error:{type(exc).__name__}"}
    if not ok:
        return {"installed": False, "reason": mismatch or "probe_mismatch"}

    for block in blocks:
        block._mtplx_route_tail = tail
    return {
        "installed": True,
        "layers": len(blocks),
        "dtype": str(stream_dtype),
        "num_experts": num_experts,
        "top_k": top_k,
    }


def install_tail_fp16(inner: Any) -> None:
    """Strict FP16 routing-tail installer (PR #660 API). Raises on mismatch."""

    blocks = [layer.mlp for layer in inner.layers]
    for index, block in enumerate(blocks):
        check_tail_contract(block, index=index, allowed_dtypes=(mx.float16,))
    num_experts = int(blocks[0].num_experts) if blocks else NUM_EXPERTS
    top_k = int(blocks[0].top_k) if blocks else TOP_K
    if (num_experts, top_k) == (NUM_EXPERTS, TOP_K):
        tail = _bind_tail_only(mx.float16)
    else:
        tail = _bind_tail_only(mx.float16, num_experts=num_experts, top_k=top_k)
    hidden_size = int(inner.args.hidden_size)
    ok, mismatch = _probe_tail_only_exact(
        tail,
        dtype=mx.float16,
        representative_block=blocks[0] if blocks else None,
        hidden_size=hidden_size,
        num_experts=num_experts,
        top_k=top_k,
    )
    if not ok:
        raise ValueError(
            f"MTPLX_QWEN4_ROUTE_KERNEL_FP16: {mismatch} "
            "(not bit-exact with the stock routing scaffold)"
        )
    for block in blocks:
        block._mtplx_route_tail = tail


def stock_route(block: Any, x: mx.array) -> tuple:
    """The ten-dispatch scaffold, isolated, as the kernel's reference."""

    rows = int(x.size // x.shape[-1])
    top_k = int(block.top_k)
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
    if block.norm_topk_prob:
        route_scores = route_scores / route_scores.sum(axis=-1, keepdims=True)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(rows)
    return (
        expert_ids.reshape(rows, top_k),
        route_scores.reshape(rows, top_k).astype(x.dtype),
        shared_factor.astype(x.dtype),
    )


def metal_order_reference(block: Any, x: mx.array) -> tuple:
    """``stock_route`` with ``argsort`` in place of ``argpartition``."""

    rows = int(x.size // x.shape[-1])
    top_k = int(block.top_k)
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argsort(gates, axis=-1)[..., -top_k:]
    route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
    if block.norm_topk_prob:
        route_scores = route_scores / route_scores.sum(axis=-1, keepdims=True)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(rows)
    return (
        expert_ids.reshape(rows, top_k).astype(mx.uint32),
        route_scores.reshape(rows, top_k).astype(x.dtype),
        shared_factor.astype(x.dtype),
    )


__all__ = [
    "DEFAULT_VEC_LANES",
    "EAGER_DISPATCHES_PER_LAYER",
    "FUSED_DISPATCHES_PER_LAYER",
    "K_LANES",
    "NUM_EXPERTS",
    "ROWS",
    "SHARED_GATE_BITS",
    "TOP_K",
    "VEC_LANES_CHOICES",
    "bind",
    "check_contract",
    "check_input",
    "check_tail_contract",
    "install_route_tail",
    "install_tail_fp16",
    "logits_body",
    "logits_geometry",
    "logits_kernel_name",
    "logits_source",
    "metal_order_reference",
    "route_geometry_supported",
    "route_tail_supported",
    "router_bytes_per_layer",
    "stock_route",
    "tail_geometry",
    "tail_only_source",
    "tail_source",
]
