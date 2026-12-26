// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_decode.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Portions of this file are adapted from MLX.
// Copyright (c) 2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// MARK: - _SOFTPLUS

    inline float mtplx_softplus(float x) {
        if (metal::isnan(x)) {
            return metal::numeric_limits<float>::quiet_NaN();
        }
        constexpr float inf = metal::numeric_limits<float>::infinity();
        float maxval = metal::max(x, 0.0f);
        float minval = metal::min(x, 0.0f);
        if (minval == -inf || maxval == inf) {
            return maxval;
        }
        // log1p is unqualified here on purpose: MLX's own LogAddExp calls it
        // that way, and metal:: has no such member in the JIT context.
        return maxval + log1p(metal::exp(minval - maxval));
    }

// END _SOFTPLUS

// MARK: - _ROUTER_SELECT_EPILOGUE

        tg_score[lid] = score;
        tg_choice[lid] = score + correction_bias[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TOP_K; ++k) {
            red_val[lid] = tg_choice[lid];
            red_idx[lid] = lid;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = NUM_EXPERTS / 2; stride > 0; stride >>= 1) {
                if (lid < stride) {
                    float mine = red_val[lid];
                    float theirs = red_val[lid + stride];
                    uint mine_idx = red_idx[lid];
                    uint their_idx = red_idx[lid + stride];
                    // Ties resolve toward the lower expert index so the
                    // selection is at least deterministic run to run.
                    if (theirs > mine || (theirs == mine && their_idx < mine_idx)) {
                        red_val[lid] = theirs;
                        red_idx[lid] = their_idx;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lid == 0) {
                sel_idx[k] = red_idx[0];
                sel_score[k] = tg_score[red_idx[0]];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid == sel_idx[k]) {
                tg_choice[lid] = -metal::numeric_limits<float>::infinity();
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lid == 0) {
            float total = 0.0f;
            for (uint k = 0; k < TOP_K; ++k) {
                total += sel_score[k];
            }
            float inv = (total == 0.0f) ? 0.0f : (1.0f / total);
            for (uint k = 0; k < TOP_K; ++k) {
                indices[row * TOP_K + k] = sel_idx[k];
                weights[row * TOP_K + k] =
                    normalize ? (sel_score[k] * inv * scale)
                              : (sel_score[k] * scale);
            }
        }

// END _ROUTER_SELECT_EPILOGUE

// MARK: - _router_gemv_logits_kernel.source

        uint tg = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint part = lid / uint(SIMD);
        uint lane = lid - part * uint(SIMD);

        uint row = tg / uint(NUM_EXPERTS);
        uint expert = tg - row * uint(NUM_EXPERTS);

        threadgroup float partials[SPLIT];

        // x is one short row and every threadgroup wants all of it, so it is
        // read straight from global memory: it was written by the kernel just
        // before this one and is in cache, and staging it in threadgroup memory
        // measured slower than the re-reads it saves.
        //
        // `auto`, not `const device T*`: MLX hands a small enough input to the
        // kernel in the CONSTANT address space instead of device, and a pointer
        // declared with an address space it did not pick fails to compile.  At
        // the real shape both are device; at the smallest shape the gate admits,
        // x is constant.  Inferring costs nothing and covers both.
        auto x_row = x + (size_t)row * (size_t)DIMS;
        auto w_row = gate_weight + (size_t)expert * (size_t)DIMS;

        // This simdgroup's slice of the expert's row, walked in blocks of four:
        // at every step its 32 lanes want 128 CONSECUTIVE weights, which is a
        // handful of wide reads rather than 32 scattered ones.  The slice is
        // ceil-sized, so the last one may be short and a surplus one empty.
        uint kbeg = part * uint(PER_PART) + lane;
        uint kend = metal::min((part + 1u) * uint(PER_PART), uint(BLOCKS));
        float acc = 0.0f;
        for (uint b = kbeg; b < kend; b += uint(SIMD)) {
            uint k = b * 4u;
            acc += static_cast<float>(w_row[k]) * static_cast<float>(x_row[k]);
            acc += static_cast<float>(w_row[k + 1u]) *
                   static_cast<float>(x_row[k + 1u]);
            acc += static_cast<float>(w_row[k + 2u]) *
                   static_cast<float>(x_row[k + 2u]);
            acc += static_cast<float>(w_row[k + 3u]) *
                   static_cast<float>(x_row[k + 3u]);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            partials[part] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0) {
            // Ascending slice order, so the sum is one fixed order run to run.
            float total = 0.0f;
            for (uint p = 0; p < uint(SPLIT); ++p) {
                total += partials[p];
            }
            // The stock gemv writes T and the stock chain then widens it to
            // float, so round HERE — carrying the raw float dot forward would be
            // a different number, not a different last bit.  See the note above.
            float logit = static_cast<float>(static_cast<T>(total));
            logits[(size_t)row * (size_t)NUM_EXPERTS + (size_t)expert] = logit;
        }
    
// END _router_gemv_logits_kernel.source

// MARK: - _per_head_gate_kernel.source

        uint index = thread_position_in_grid.x;
        uint width = N_HEADS * HEAD_DIM;
        uint row = index / width;
        uint within = index - row * width;
        uint head = within / HEAD_DIM;

        float logit = static_cast<float>(gate_logits[row * N_HEADS + head]);
        // Cast the softplus back to the tensor dtype BEFORE multiplying, which
        // is what the shipped expression does.
        T gate = static_cast<T>(mtplx_softplus(logit));
        gated[index] = attention_output[index] * gate;
    
// END _per_head_gate_kernel.source

// MARK: - _qk_norm_rope_kernel.source

        uint tg = threadgroup_position_in_grid.x;
        uint lane = thread_position_in_threadgroup.x;
        constexpr int TOTAL_HEADS = HQ + HKV;

        uint b = tg / uint(TOTAL_HEADS);
        uint hg = tg - b * uint(TOTAL_HEADS);
        bool is_q = hg < uint(HQ);
        uint h = is_q ? hg : (hg - uint(HQ));

        // [B, 1, H*D] in and [B, H, 1, D] out are the same linear layout at
        // T == 1, so the stock transpose is free here.
        size_t head_offset = is_q
            ? ((size_t)b * (size_t)(HQ * HEAD_DIM) + (size_t)h * HEAD_DIM)
            : ((size_t)b * (size_t)(HKV * HEAD_DIM) + (size_t)h * HEAD_DIM);
        const device T* src = (is_q ? q_in : k_in) + head_offset;
        const device T* w = is_q ? q_w : k_w;
        device T* dst = (is_q ? q_out : k_out) + head_offset;

        // RMS statistic, exactly as MLX's rms_single_row lays it out for a
        // 128-wide axis: 32 lanes x 4 sequential float squares, one simd_sum.
        float acc = 0.0f;
        uint base = lane * 4;
        for (int i = 0; i < 4; ++i) {
            float xi = static_cast<float>(src[base + i]);
            acc += xi * xi;
        }
        acc = simd_sum(acc);
        float inv = metal::precise::rsqrt(acc / float(HEAD_DIM) + eps);

        float L = float(position);

        if (ROT_DIMS == HEAD_DIM) {
            for (uint p = lane; p < uint(HALF_ROT); p += 32u) {
                float inv_freq;
                if (USE_FREQS) {
                    inv_freq = 1.0 / (freqs[p]);
                } else {
                    float d = float(p) / float(HALF_ROT);
                    inv_freq = metal::exp2(-d * BASE_LOG2);
                }
                float theta = L * inv_freq;
                float costheta = metal::fast::cos(theta);
                float sintheta = metal::fast::sin(theta);
                T v1 = w[p] * static_cast<T>(src[p] * inv);
                T v2 = w[p + uint(HALF_ROT)] *
                    static_cast<T>(src[p + uint(HALF_ROT)] * inv);
                if (HAS_MSCALE) {
                    v1 = static_cast<T>(MSCALE_F) * v1;
                    v2 = static_cast<T>(MSCALE_F) * v2;
                }
                float x1 = static_cast<float>(v1);
                float x2 = static_cast<float>(v2);
                dst[p] = static_cast<T>(x1 * costheta - x2 * sintheta);
                dst[p + uint(HALF_ROT)] =
                    static_cast<T>(x1 * sintheta + x2 * costheta);
            }
        } else {
            // Partial rotary: rotate pairs (p, p + HALF_ROT) inside the first
            // ROT_DIMS dims; the tail is normed output with NO mscale, which
            // is exactly what the stock chain produces (the YaRN pre-scale
            // slices [..., :dims]).
            if (lane < uint(HALF_ROT)) {
                uint p = lane;
                float inv_freq;
                if (USE_FREQS) {
                    inv_freq = 1.0 / (freqs[p]);
                } else {
                    float d = float(p) / float(HALF_ROT);
                    inv_freq = metal::exp2(-d * BASE_LOG2);
                }
                float theta = L * inv_freq;
                float costheta = metal::fast::cos(theta);
                float sintheta = metal::fast::sin(theta);
                T v1 = w[p] * static_cast<T>(src[p] * inv);
                T v2 = w[p + uint(HALF_ROT)] *
                    static_cast<T>(src[p + uint(HALF_ROT)] * inv);
                if (HAS_MSCALE) {
                    v1 = static_cast<T>(MSCALE_F) * v1;
                    v2 = static_cast<T>(MSCALE_F) * v2;
                }
                float x1 = static_cast<float>(v1);
                float x2 = static_cast<float>(v2);
                dst[p] = static_cast<T>(x1 * costheta - x2 * sintheta);
                dst[p + uint(HALF_ROT)] =
                    static_cast<T>(x1 * sintheta + x2 * costheta);
            }
            constexpr int TAIL = HEAD_DIM - ROT_DIMS;
            constexpr int PER_LANE = TAIL / 32;
            for (int i = 0; i < PER_LANE; ++i) {
                uint t = uint(ROT_DIMS) + lane * uint(PER_LANE) + uint(i);
                dst[t] = w[t] * static_cast<T>(src[t] * inv);
            }
        }
    
// END _qk_norm_rope_kernel.source

// MARK: - _moe_combine_kernel.source

        uint idx = thread_position_in_grid.x;
        uint row = idx / uint(HIDDEN);
        uint c = idx - row * uint(HIDDEN);

        const device T* base_ptr =
            expert_out + (size_t)row * (size_t)(TOP_K * HIDDEN) + c;

        // Reproduce col_reduce_small's threadgroup_y=TY accumulation exactly:
        // partial y takes rows {y, y+TY, ...} in order, then partials combine
        // in ascending y as op(partial, running).
        T totals[TY];
        for (int y = 0; y < TY; ++y) {
            totals[y] = T(0);
        }
        for (int r = 0; r < TOP_K; ++r) {
            T wv = static_cast<T>(weights[(size_t)row * TOP_K + r]);
            T prod = base_ptr[(size_t)r * HIDDEN] * wv;
            totals[r % TY] = prod + totals[r % TY];
        }
        T total = totals[0];
        for (int y = 1; y < TY; ++y) {
            total = totals[y] + total;
        }
        combined[idx] = total + shared_in[idx];
    
// END _moe_combine_kernel.source

// MARK: - _GLU_OPS

    // mlx/backend/metal/kernels/unary_ops.h, struct Sigmoid, verbatim.
    template <typename T>
    inline T mtplx_sigmoid(T x) {
        auto y = 1 / (1 + metal::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
    }

    // mlx/backend/metal/kernels/binary_ops.h, struct Multiply, applied the two
    // times the stock expression applies it.  `silu` is a T variable rather
    // than an expression on purpose: that is the rounding `nn.silu`'s own
    // output carries into the second multiply.
    template <typename T>
    inline T mtplx_silu_mul(T gate, T up) {
        T silu = gate * mtplx_sigmoid<T>(gate);
        return silu * up;
    }

// END _GLU_OPS
