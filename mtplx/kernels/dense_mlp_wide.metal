// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of dense_mlp_wide.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _DOT

template <typename T, int Bits, int Group, int Inputs, int Rows>
inline void dense_dot_rows(const device uint *weights, const device T *scales,
                           const device T *biases, const device T *x,
                           uint channel, uint lane, thread float (&result)[Rows]) {
    constexpr uint groups = Inputs / Group;
    const device uchar *codes = reinterpret_cast<const device uchar *>(weights)
                              + channel * (Inputs * Bits / 8);
    for (uint group = lane % 8; group < groups; group += 8) {
        const uint at = channel * groups + group;
        const float scale = float(scales[at]), bias = float(biases[at]);
        for (uint k = group * Group; k < (group + 1) * Group; k += 8) {
            float dequantized[8];
            dequantize<float, 8, Bits>(codes + k * Bits / 8, scale, bias, dequantized);
            for (uint row = 0; row < Rows; ++row) {
                float dot = 0;
                for (uint i = 0; i < 8; ++i)
                    dot += float(x[row * Inputs + k + i]) * dequantized[i];
                result[row] += dot;
            }
        }
    }
    for (uint row = 0; row < Rows; ++row)
        for (uint distance = 4; distance; distance >>= 1)
            result[row] += simd_shuffle_down(result[row], distance);
}

// END _DOT
