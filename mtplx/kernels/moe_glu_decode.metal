// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of moe_glu_decode.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Weights are the sanitize-fused 4-bit affine gu pack ([E, 2N, K/8] uint32,
// scales/biases [E, 2N, K/gs]) and the stock down pack. bits=4 only;
// group_size is a kernel template (32 and 64 are the shipped forges — the
// 2026-08-27 01:35 reforge moved the family pack from g32 to g64 and silently
// disarmed the g32-hardcoded first cut of these kernels, so the group size now
// travels with the pack). Anything else falls back to the stock path. Built
// in-house on the affine dequant contract (w = scale*q + bias, little-endian
// nibbles), with mlx's quantized.h as the reference for the packing order
// (Apache-2.0, upstream dependency).

// MARK: - _SRC_A

    constexpr int K = K_C;
    constexpr int GS = GS_GU;                 // quant group size (32/64 forges)
    constexpr int NGROUPS = K / GS;
    constexpr int WPG = GS / 8;               // uint32 words per group (8 nibbles/word)

    constexpr uint NUM_SG = TG / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint gsid = threadgroup_position_in_grid.x * NUM_SG + sg;  // global simd id
    const int n_inter = n_inter_c;
    const int topk = topk_c;
    if (gsid >= (uint)(topk * n_inter)) return;
    const int e_slot = gsid / n_inter;
    const int j = gsid % n_inter;
    const uint e = experts[e_slot];

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int hh = 0; hh < 2; ++hh) {
        const int row = hh * n_inter + j;
        const device uint32_t* wrow = gw + ((size_t)e * 2 * n_inter + row) * (K / 8);
        const device T* srow = gs + ((size_t)e * 2 * n_inter + row) * NGROUPS;
        const device T* brow = gb + ((size_t)e * 2 * n_inter + row) * NGROUPS;
        float acc = 0.0f;
        for (int g = lane; g < NGROUPS; g += 32) {
            const float s = (float)srow[g];
            const float b = (float)brow[g];
            const device uint32_t* wg = wrow + g * WPG;
            const device T* xg = x + g * GS;
            float qacc = 0.0f;
            float xsum = 0.0f;
            for (int wi = 0; wi < WPG; ++wi) {
                uint32_t word = wg[wi];
                const device T* xv = xg + wi * 8;
                for (int nib = 0; nib < 8; ++nib) {
                    const float xf = (float)xv[nib];
                    qacc += (float)((word >> (4 * nib)) & 0xF) * xf;
                    xsum += xf;
                }
            }
            acc += s * qacc + b * xsum;
        }
        acc = simd_sum(acc);
        if (hh == 0) acc_g = acc; else acc_u = acc;
    }
    if (lane == 0) {
        const float gv = (float)((T)acc_g);
        const float uv = (float)((T)acc_u);
        const float sw = gv / (1.0f + metal::exp(-gv));   // silu
        h[(size_t)e_slot * n_inter + j] = (T)((float)((T)sw) * uv);
    }

// END _SRC_A

// MARK: - _SRC_B

    constexpr int GS = GS_DN;                 // quant group size (32/64 forges)

    constexpr uint NUM_SG = TG / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint d = threadgroup_position_in_grid.x * NUM_SG + sg;
    const int dmodel = dmodel_c;
    const int n_inter = n_inter_c;
    const int topk = topk_c;
    if (d >= (uint)dmodel) return;

    const int ngroups = n_inter / GS;
    float acc = 0.0f;
    for (int e_slot = 0; e_slot < topk; ++e_slot) {
        const uint e = experts[e_slot];
        const device uint32_t* wrow = dw + ((size_t)e * dmodel + d) * (n_inter / 8);
        const device T* srow = ds + ((size_t)e * dmodel + d) * ngroups;
        const device T* brow = db + ((size_t)e * dmodel + d) * ngroups;
        const device T* he = h + (size_t)e_slot * n_inter;
        float dot = 0.0f;
        for (int k = (int)lane; k < n_inter; k += 32) {
            const uint32_t word = wrow[k / 8];
            const float q = (float)((word >> (4 * (k % 8))) & 0xF);
            const int g = k / GS;
            dot = metal::fma((float)srow[g] * q + (float)brow[g], (float)he[k], dot);
        }
        dot = simd_sum(dot);
        acc += (float)rw[e_slot] * (float)((T)dot);
    }
    if (lane == 0) {
        y[d] = (T)acc;
    }

// END _SRC_B

// MARK: - _SRC_A_M

    constexpr int K = K_C;
    constexpr int GS = GS_GU;                 // quant group size (32/64 forges)
    constexpr int NGROUPS = K / GS;
    constexpr int WPG = GS / 8;               // uint32 words per group (8 nibbles/word)

    constexpr uint NUM_SG = TG / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint gsid = threadgroup_position_in_grid.x * NUM_SG + sg;  // global simd id
    const int n_inter = n_inter_c;
    const int topk = topk_c;
    const int m_rows = m_rows_c;
    if (gsid >= (uint)(m_rows * topk * n_inter)) return;
    const int m = gsid / (topk * n_inter);
    const int rem = gsid % (topk * n_inter);
    const int e_slot = rem / n_inter;
    const int j = rem % n_inter;
    const uint e = experts[m * topk + e_slot];
    const device T* xm = x + (size_t)m * K;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int hh = 0; hh < 2; ++hh) {
        const int row = hh * n_inter + j;
        const device uint32_t* wrow = gw + ((size_t)e * 2 * n_inter + row) * (K / 8);
        const device T* srow = gs + ((size_t)e * 2 * n_inter + row) * NGROUPS;
        const device T* brow = gb + ((size_t)e * 2 * n_inter + row) * NGROUPS;
        float acc = 0.0f;
        for (int g = lane; g < NGROUPS; g += 32) {
            const float s = (float)srow[g];
            const float b = (float)brow[g];
            const device uint32_t* wg = wrow + g * WPG;
            const device T* xg = xm + g * GS;
            float qacc = 0.0f;
            float xsum = 0.0f;
            for (int wi = 0; wi < WPG; ++wi) {
                uint32_t word = wg[wi];
                const device T* xv = xg + wi * 8;
                for (int nib = 0; nib < 8; ++nib) {
                    const float xf = (float)xv[nib];
                    qacc += (float)((word >> (4 * nib)) & 0xF) * xf;
                    xsum += xf;
                }
            }
            acc += s * qacc + b * xsum;
        }
        acc = simd_sum(acc);
        if (hh == 0) acc_g = acc; else acc_u = acc;
    }
    if (lane == 0) {
        const float gv = (float)((T)acc_g);
        const float uv = (float)((T)acc_u);
        const float sw = gv / (1.0f + metal::exp(-gv));   // silu
        h[((size_t)m * topk + e_slot) * n_inter + j] = (T)((float)((T)sw) * uv);
    }

// END _SRC_A_M

// MARK: - _SRC_B_M

    constexpr int GS = GS_DN;                 // quant group size (32/64 forges)

    constexpr uint NUM_SG = TG / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint gid = threadgroup_position_in_grid.x * NUM_SG + sg;
    const int dmodel = dmodel_c;
    const int n_inter = n_inter_c;
    const int topk = topk_c;
    const int m_rows = m_rows_c;
    if (gid >= (uint)(m_rows * dmodel)) return;
    const int m = gid / dmodel;
    const uint d = gid % dmodel;

    const int ngroups = n_inter / GS;
    float acc = 0.0f;
    for (int e_slot = 0; e_slot < topk; ++e_slot) {
        const uint e = experts[m * topk + e_slot];
        const device uint32_t* wrow = dw + ((size_t)e * dmodel + d) * (n_inter / 8);
        const device T* srow = ds + ((size_t)e * dmodel + d) * ngroups;
        const device T* brow = db + ((size_t)e * dmodel + d) * ngroups;
        const device T* he = h + ((size_t)m * topk + e_slot) * n_inter;
        float dot = 0.0f;
        for (int k = (int)lane; k < n_inter; k += 32) {
            const uint32_t word = wrow[k / 8];
            const float q = (float)((word >> (4 * (k % 8))) & 0xF);
            const int g = k / GS;
            dot = metal::fma((float)srow[g] * q + (float)brow[g], (float)he[k], dot);
        }
        dot = simd_sum(dot);
        acc += (float)rw[m * topk + e_slot] * (float)((T)dot);
    }
    if (lane == 0) {
        y[(size_t)m * dmodel + d] = (T)acc;
    }

// END _SRC_B_M
