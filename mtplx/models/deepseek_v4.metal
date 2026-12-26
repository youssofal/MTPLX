// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of deepseek_v4.py. Each piece between MARK and END reaches Metal exactly as written.
//
// * Streaming decode runs off ``DeepseekV4Cache`` (``make_cache``): a sliding-window
//   per-position KV buffer, the growing compressed-KV rows, the compressor's
//   in-progress window frontier, and the same pair again for the indexer's own
//   compressor lane.  Prompt-prefill + token-by-token decode reproduces the one-shot
//   forward (tests/test_deepseek_v4_decode.py), including partial prompt windows,
//   both compress ratios, context past ``window_size``, and crossing ``index_topk``
//   mid-generation.  The state machine is adapted from ds4.c (antirez/DwarfStar4,
//   MIT), which carries ``index_state_kv``/``index_comp_kv`` beside the attention
//   lane's for exactly this reason.

// MARK: - _gather_qmm_wide_m4_olora_kernel.source

        using namespace metal;
        constexpr int M = 4;
        constexpr int GROUPS = 8;
        constexpr int K = 4096;
        constexpr int N = 1024;
        constexpr int GS = 64;
        constexpr int K_LANES = 8;
        constexpr int RESULTS_PER_SIMDGROUP = 32 / K_LANES;
        constexpr int NUM_SIMDGROUPS = 2;
        constexpr int ROWS_PER_TG = RESULTS_PER_SIMDGROUP * NUM_SIMDGROUPS;
        constexpr int SUB = 8;

        uint lane = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint tg_n = threadgroup_position_in_grid.y;
        uint lhs_group = threadgroup_position_in_grid.z;
        short k_lane = short(lane % K_LANES);
        short sg_row = short(lane / K_LANES);
        int out_row = int(tg_n) * ROWS_PER_TG
            + RESULTS_PER_SIMDGROUP * int(simd_gid) + int(sg_row);
        int row = min(out_row, N - 1);
        int rhs_group = int(rhs_ids[lhs_group]);
        int K_by_gs = K / GS;
        int K_bytes = K / 2;
        const device uint8_t* wrow = (const device uint8_t*)w
            + (rhs_group * N + row) * K_bytes;
        const device T* srow = scales + (rhs_group * N + row) * K_by_gs;
        const device T* brow = biases + (rhs_group * N + row) * K_by_gs;

        float result[M] = {0.0f};
        for (int g = int(k_lane); g < K_by_gs; g += K_LANES) {
            float scale = float(srow[g]);
            float bias = float(brow[g]);
            float scaled_hi = scale / 16.0f;
            _Pragma("unroll")
            for (int sc = 0; sc < GS / SUB; ++sc) {
                int k0 = g * GS + sc * SUB;
                const device uint8_t* wc = wrow + k0 / 2;
                float w_dq[SUB];
                w_dq[0] = scale * float(wc[0] & 0x0f) + bias;
                w_dq[1] = scaled_hi * float(wc[0] & 0xf0) + bias;
                w_dq[2] = scale * float(wc[1] & 0x0f) + bias;
                w_dq[3] = scaled_hi * float(wc[1] & 0xf0) + bias;
                w_dq[4] = scale * float(wc[2] & 0x0f) + bias;
                w_dq[5] = scaled_hi * float(wc[2] & 0xf0) + bias;
                w_dq[6] = scale * float(wc[3] & 0x0f) + bias;
                w_dq[7] = scaled_hi * float(wc[3] & 0xf0) + bias;
                _Pragma("unroll")
                for (int v = 0; v < M; ++v) {
                    const device T* xc = x + (v * GROUPS + int(lhs_group)) * K + k0;
                    float acc = 0.0f;
                    _Pragma("unroll")
                    for (int i = 0; i < SUB; ++i) {
                        acc += float(xc[i]) * w_dq[i];
                    }
                    result[v] += acc;
                }
            }
        }
        _Pragma("unroll")
        for (int v = 0; v < M; ++v) {
            result[v] += simd_shuffle_down(result[v], 4);
            result[v] += simd_shuffle_down(result[v], 2);
            result[v] += simd_shuffle_down(result[v], 1);
        }
        if (k_lane == 0 && out_row < N) {
            _Pragma("unroll")
            for (int v = 0; v < M; ++v) {
                y[(int(lhs_group) * M + v) * N + out_row] = T(result[v]);
            }
        }
    
// END _gather_qmm_wide_m4_olora_kernel.source
