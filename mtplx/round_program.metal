// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of round_program.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _verdict_kernel.helpers

    struct Candidate { uint id; float value, mass; };
    inline void normalize(thread Candidate *row, float top_p) {
        for (uint i = 1; i < K; ++i) {
            Candidate c = row[i];
            uint j = i;
            while (j && (row[j-1].value < c.value ||
                   (row[j-1].value == c.value && row[j-1].id > c.id))) {
                row[j] = row[j-1];
                --j;
            }
            row[j] = c;
        }
        float prefix = 0, total = 0;
        for (uint j = 0; j < K; ++j) {
            const float mass = row[j].mass;
            if (prefix >= top_p) row[j].mass = 0;
            prefix += mass;
            total += row[j].mass;
        }
        for (uint j = 0; j < K; ++j) row[j].mass /= total;
    }
    inline void by_id(thread Candidate *row) {
        for (uint i = 1; i < K; ++i) {
            Candidate c = row[i];
            uint j = i;
            while (j && row[j-1].id > c.id) { row[j] = row[j-1]; --j; }
            row[j] = c;
        }
    }
    inline float probability(thread Candidate *row, uint id) {
        for (uint j = 0; j < K; ++j) if (row[j].id == id) return row[j].mass;
        return 0;
    }
    inline uint pick(thread Candidate *row, float u) {
        float total = 0;
        uint last = row[0].id;
        for (uint j = 0; j < K; ++j) total += row[j].mass;
        float prefix = 0;
        for (uint j = 0; j < K; ++j) {
            if (row[j].mass > 0) last = row[j].id;
            prefix += row[j].mass;
            if (u < prefix / total) return row[j].id;
        }
        return last;
    }
    
// END _verdict_kernel.helpers

// MARK: - _verdict_kernel.source

        Candidate p[K], q[K];
        for (uint i = 0; i <= D; ++i) {
            for (uint j = 0; j < K; ++j) {
                const uint at = i*K+j;
                p[j] = {uint(target_ids[at]), target_vals[at], target_probs[at]};
                if (i < D) q[j] = {uint(vocab[draft_local[at]]), draft_vals[at], draft_probs[at]};
            }
            normalize(p, nucleus[0]);
            by_id(p);
            if (i == D) {
                accepted[0] = D;
                next_id[0] = pick(p, uniforms[D]);
                break;
            }
            normalize(q, nucleus[0]);
            const uint token = proposals[i];
            const float qp = probability(q, token), pp = probability(p, token);
            const float alpha = qp > 0 ? min(1.0f, pp / qp) : float(pp > 0);
            if (uniforms[i] <= alpha) continue;
            float sum = 0;
            Candidate residual[K];
            for (uint j = 0; j < K; ++j) {
                residual[j] = p[j];
                residual[j].mass = max(0.0f, p[j].mass - probability(q, p[j].id));
                sum += residual[j].mass;
            }
            accepted[0] = i;
            next_id[0] = pick(sum > 0 ? residual : p, uniforms[i+1]);
            break;
        }
    
// END _verdict_kernel.source
