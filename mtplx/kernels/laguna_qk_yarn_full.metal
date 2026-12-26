// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_qk_yarn_full.py. Each piece between MARK and END reaches Metal exactly as written.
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
//
// Adapted from the **Laguna XS2.1** fused QK-norm + partial-YaRN RoPE design,
// re-expressed as a Python ``mx.fast.metal_kernel`` for Laguna S-2.1,
// which differs from XS2.1:
//
// The mscale IS the single load-bearing S-2.1 customization.  mlx-lm's
// ``YarnRoPE`` computes ``mscale = yarn_get_mscale(factor, 1) /
// yarn_get_mscale(factor, 0) = 0.1 * log(factor) + 1``; XS2.1 used ``factor 32``
// (``1.3465735912322998``) and S-2.1 uses ``factor 128``
// (``0.1*log(128)+1 == 1.4852030263919618``), which is exactly the
// ``rope_parameters.full_attention.attention_factor`` the pinned oQ4e config
// carries (see ``models/laguna_config.py``).  Everything else — 48+8 heads at
// head_dim 128, partial-rotary 0.5 (64 rotary dims == 32 pairs), theta 500000,
// original_max_position 8192 — is identical to the challenge shape.
//
// * **RMSNorm** mirrors ``rms_single_row`` (rms_norm.metal) at a 128-wide axis:
//   32 lanes x 4 sequential FP32 squares, one ``simd_sum`` (which returns the total
//   to *every* lane, so each derives the same ``precise::rsqrt`` locally — the
//   barrier-elided form the challenge uses, no threadgroup slot).  The output is
//   ``w[i] * bfloat(float(x[i]) * inv)`` — the same double rounding
//   ``mx.fast.rms_norm`` writes.
//
// * **The rotary angles** (cos/sin) are supplied as a precomputed ``angles``
//   table rather than re-derived: :func:`build_full_yarn_angles` runs the layer's
//   own ``mx.fast.rope`` over a ``[ones, zeros]`` seed at the current offset, so
//   the table holds the EXACT ``cos``/``sin`` bits ``mx.fast.rope`` itself uses at
//   those positions (a length-64 vector: 32 cos then 32 sin).  This is the
//   challenge's ``_slidingRoPEAngleSeed`` trick, minus one rounding: the challenge
//   seeds ``1/mscale`` through the *mscale-applying* rope so the atlas cancels back
//   to cos/sin, whereas seeding ``1`` through a bare ``mx.fast.rope`` yields pure
//   cos/sin directly and applies mscale only once, in this kernel, exactly where
//   ``YarnRoPE`` applies it.
//
// One 32-lane simdgroup per head; lane `l` owns the contiguous block
// [4l, 4l+4).  simd_sum returns the whole RMS statistic to every lane, so no
// threadgroup slot or barrier is needed (the challenge's "barrier-elision").

// MARK: - _qk_yarn_full_kernel.source

        uint head = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;

        const device T* input;
        const device T* weight;
        if (head < QUERY_HEADS) {
            input = raw_queries + head * HEAD_DIM;
            weight = query_weight;
        } else {
            input = raw_keys + (head - QUERY_HEADS) * HEAD_DIM;
            weight = key_weight;
        }

        uint base = lane * 4;
        thread T normalized[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            float value = float(input[base + i]);
            sum += value * value;
        }
        sum = simd_sum(sum);
        float inverse_rms = metal::precise::rsqrt(sum / float(HEAD_DIM) + RMS_EPS);

        for (uint i = 0; i < 4; ++i) {
            normalized[i] =
                weight[base + i] *
                static_cast<T>(float(input[base + i]) * inverse_rms);
        }

        // Element `p + ROT_PAIRS` is the rotary partner of pair `p`.  With
        // base == lane*4 and ROT_PAIRS == 32, the partner lives 8 lanes away.
        thread float paired[4];
        for (uint i = 0; i < 4; ++i) {
            paired[i] = simd_shuffle(float(normalized[i]), lane ^ 8);
        }

        device T* output =
            head < QUERY_HEADS
            ? queries + head * HEAD_DIM
            : keys + (head - QUERY_HEADS) * HEAD_DIM;

        // Lanes 0..7 own elements [0, 32): every rotary pair (p, p+32).  They
        // apply mscale (bf16), read the pure cos/sin from `angles`, and write
        // BOTH halves of each pair.
        if (lane < ROT_PAIRS / 4u) {
            T rounded_mscale = static_cast<T>(YARN_MSCALE);
            for (uint i = 0; i < 4; ++i) {
                uint pair = base + i;
                float first = float(static_cast<T>(normalized[i] * rounded_mscale));
                float second =
                    float(static_cast<T>(static_cast<T>(paired[i]) * rounded_mscale));
                float cosine = angles[pair];
                float sine = angles[pair + ROT_PAIRS];
                output[pair] = static_cast<T>(first * cosine - second * sine);
                output[pair + ROT_PAIRS] =
                    static_cast<T>(first * sine + second * cosine);
            }
        } else if (lane >= HEAD_DIM / 8u) {
            // Lanes 16..31 own the non-rotary tail [64, 128): normed, no mscale.
            for (uint i = 0; i < 4; ++i) {
                output[base + i] = normalized[i];
            }
        }
    
// END _qk_yarn_full_kernel.source
