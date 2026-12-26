// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of token_embedding.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _kernel.source

            const uint col = thread_position_in_grid.x, r = thread_position_in_grid.y;
            long id = long(ids[r]);
            if (id < 0) id += VOCAB;
            if (id < 0 || id >= VOCAB) {
                out[r * D + col] = T(0);
                return;
            }
            const uint bit = col * BITS, at = bit / 32, shift = bit % 32;
            const device uint *row = words + ulong(id) * WORDS;
            uint code = row[at] >> shift;
            if (shift + BITS > 32) code |= row[at+1] << (32-shift);
            const T value = T(code & ((1u << BITS) - 1));
            const ulong group = ulong(id) * (D / GS) + col / GS;
            // The affine product rounds to its element type before the bias.
            out[r * D + col] = T(T(value * scales[group]) + biases[group]);
        
// END _kernel.source
