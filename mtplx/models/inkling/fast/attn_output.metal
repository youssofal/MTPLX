// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of attn_output.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    const int group = int(threadgroup_position_in_grid.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int hidden = int(wo_shape[1]);           // 3072 gated values a row
    const int width = int(wo_shape[0]);            // 2304 outputs
    const int first = group * 16 + sg * 4;         // this simdgroup's four outputs
    const size_t pitch = wo_strides[0];
    const device T* weights = wo + size_t(first) * pitch;

    // The projection of the panel in register-bounded chunks of at most RCH = min(W, 8) rows.
    // A lane holds four consecutive gated values of each 128-wide span and walks the spans in
    // order; a sum starts at zero and takes one product a statement, so each row repeats the
    // one-row product's sequence. Chunking avoids register spills for W > 8 at the cost of
    // reading wo once per chunk (ceil(W / 8) times per panel).
    float prev[4][3];
    if (lane == 0) {
        for (int o = 0; o < 4; ++o) {
            const int c = first + o;
            for (int t = 0; t < 3; ++t) {
                prev[o][t] = tail[t * tail_strides[1] + c * tail_strides[2]];
            }
        }
    }
    const float divisor = as_type<float>(uint(DIVISOR));
    for (int r0 = 0; r0 < W; r0 += RCH) {
        const int cnt = (r0 + RCH <= W) ? RCH : (W - r0);
        float sum[RCH][4];
        for (int w = 0; w < cnt; ++w) {
            for (int o = 0; o < 4; ++o) {
                sum[w][o] = 0;
            }
        }
        for (int span = 0; span < hidden / 128; ++span) {
            const int col = span * 128 + 4 * lane;
            float gated[RCH][4];
            for (int w = 0; w < cnt; ++w) {
                for (int k = 0; k < 4; ++k) {
                    gated[w][k] = static_cast<float>(hg[(r0 + w) * hg_strides[1] + col + k]);
                }
            }
            for (int o = 0; o < 4; ++o) {
                T wt[4];
                for (int k = 0; k < 4; ++k) {
                    wt[k] = weights[o * pitch + col + k];
                }
                for (int w = 0; w < cnt; ++w) {
                    for (int k = 0; k < 4; ++k) {
                        sum[w][o] += wt[k] * gated[w][k];
                    }
                }
            }
        }
        // The 32 lanes' sums meet in lane 0 by halving: a lane adds the lane 16 above it, then 8, 4,
        // 2 and 1.
        for (int w = 0; w < cnt; ++w) {
            for (int o = 0; o < 4; ++o) {
                for (ushort hop = 16; hop != 0; hop /= 2) {
                    sum[w][o] += simd_shuffle_down(sum[w][o], hop);
                }
            }
        }
        if (lane == 0) {
            for (int o = 0; o < 4; ++o) {
                const int c = first + o;
                float hist[RCH + 3];
                for (int t = 0; t < 3; ++t) {
                    hist[t] = prev[o][t];
                }
                for (int w = 0; w < cnt; ++w) {
                    hist[3 + w] = static_cast<float>(static_cast<T>(sum[w][o]));
                }
                const float w0 = cw[0 * cw_strides[0] + c * cw_strides[1]];
                const float w1 = cw[1 * cw_strides[0] + c * cw_strides[1]];
                const float w2 = cw[2 * cw_strides[0] + c * cw_strides[1]];
                const float w3 = cw[3 * cw_strides[0] + c * cw_strides[1]];
                for (int w = 0; w < cnt; ++w) {
                    const size_t at = size_t(r0 + w) * size_t(width) + size_t(c);
                    rows[at] = hist[3 + w];
                    float acc = 0.0f;
                    acc += hist[w + 0] * w0;
                    acc += hist[w + 1] * w1;
                    acc += hist[w + 2] * w2;
                    acc += hist[w + 3] * w3;
                    const float total = hist[w + 3] + acc;
                    const float value = total / divisor;
                    const float conv = static_cast<float>(static_cast<T>(value));
                    if (BOUNDARY) {
                        partial[at] = conv;
                    } else {
                        partial[at] = conv + static_cast<float>(x[(r0 + w) * x_strides[1] + c * x_strides[2]]);
                    }
                }
                for (int t = 0; t < 3; ++t) {
                    prev[o][t] = hist[cnt + t];
                }
            }
        }
    }

// END _SOURCE
