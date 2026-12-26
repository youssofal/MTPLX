// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_step_fused.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SRC

    constexpr int ELEMS_PER_LANE = HD / 32;
    const float inv_scale = metal::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV_PER_HK);

    threadgroup float qn[HD];
    threadgroup float kn[HD];
    threadgroup float vraw[HD];
    threadgroup float outv[HD];
    threadgroup float part[8];

    // ---- phase 1: conv + silu over this head's 3*HD channels ----
    for (uint i = tid; i < uint(3 * HD); i += 256u) {
      uint g;
      if (i < uint(HD)) {
        g = hk * uint(HD) + i;                         // q section
      } else if (i < uint(2 * HD)) {
        g = uint(QK) + hk * uint(HD) + (i - uint(HD)); // k section
      } else {
        g = uint(2 * QK) + hv * uint(HD) + (i - uint(2 * HD)); // v section
      }
      float acc = 0.0f;
      for (int t = 0; t < KSIZE - 1; ++t) {
        acc += (float)cw[g * uint(KSIZE) + uint(t)] * (float)state[uint(t) * uint(C) + g];
      }
      acc += (float)cw[g * uint(KSIZE) + uint(KSIZE - 1)] * (float)xnew[g];
      const float sv = acc / (1.0f + metal::exp(-acc));

      // rolled conv state: v channels owned uniquely; q/k written by the
      // hv%HV_PER_HK==0 sibling so each channel has exactly one writer.
      if (i >= uint(2 * HD) || (hv % uint(HV_PER_HK)) == 0u) {
        for (int t = 0; t < KSIZE - 2; ++t) {
          state_out[uint(t) * uint(C) + g] = state[uint(t + 1) * uint(C) + g];
        }
        state_out[uint(KSIZE - 2) * uint(C) + g] = xnew[g];
      }

      if (i < uint(HD)) {
        qn[i] = sv;
      } else if (i < uint(2 * HD)) {
        kn[i - uint(HD)] = sv;
      } else {
        // stock path rounds v to T at the conv-kernel boundary
        vraw[i - uint(2 * HD)] = (float)(T)sv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- phase 1b: per-head l2norm (fp32, eps on sum of squares) ----
    {
      float pq = 0.0f;
      float pk = 0.0f;
      for (uint i = tid; i < uint(HD); i += 256u) {
        pq += qn[i] * qn[i];
        pk += kn[i] * kn[i];
      }
      pq = simd_sum(pq);
      if (lane == 0) part[sg] = pq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float qsum = part[0] + part[1] + part[2] + part[3]
                       + part[4] + part[5] + part[6] + part[7];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      pk = simd_sum(pk);
      if (lane == 0) part[sg] = pk;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float ksum = part[0] + part[1] + part[2] + part[3]
                       + part[4] + part[5] + part[6] + part[7];
      const float qinv = metal::rsqrt(qsum + 1e-6f) * inv_scale;
      const float kinv = metal::rsqrt(ksum + 1e-6f);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < uint(HD); i += 256u) {
        qn[i] = (float)(T)(qn[i] * qinv);
        kn[i] = (float)(T)(kn[i] * kinv);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- g / beta (redundant per thread; matches compute_g + sigmoid) ----
    const float a_v = (float)a_row[hv] + (float)dt_bias[hv];
    // softplus = logaddexp(x, 0) = max(x,0) + log1p(exp(-|x|))
    const float sp = metal::max(a_v, 0.0f)
                   + metal::log(1.0f + metal::exp(-metal::abs(a_v)));
    const float g_dec = metal::exp(-metal::exp((float)A_log[hv]) * sp);
    const float b_v = (float)b_row[hv];
    const float beta = 1.0f / (1.0f + metal::exp(-b_v));

    // ---- phase 2: delta recurrence, one simdgroup per row, stride 8 ----
    for (uint dv = sg; dv < uint(HD); dv += 8u) {
      const uint srow = (hv * uint(HD) + dv) * uint(HD);
      float s[ELEMS_PER_LANE];
      float kv_mem = 0.0f;
      for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        const uint kidx = uint(ELEMS_PER_LANE) * lane + uint(e);
        s[e] = (float)dstate[srow + kidx] * g_dec;
        kv_mem += s[e] * kn[kidx];
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = (vraw[dv] - kv_mem) * beta;
      float out = 0.0f;
      for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        const uint kidx = uint(ELEMS_PER_LANE) * lane + uint(e);
        s[e] += kn[kidx] * delta;
        out += s[e] * qn[kidx];
        dstate_out[srow + kidx] = (StT)s[e];
      }
      out = simd_sum(out);
      if (lane == 0) {
        // the stock kernel emits InT here; keep that rounding
        outv[dv] = (float)(T)out;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- phase 3: SigmoidRMSNormGated / SiLURMSNormGated epilogue ----
    {
      float e = 0.0f;
      for (uint i = tid; i < uint(HD); i += 256u) {
        e += outv[i] * outv[i];
      }
      e = simd_sum(e);
      if (lane == 0) part[sg] = e;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float total_e = part[0] + part[1] + part[2] + part[3]
                          + part[4] + part[5] + part[6] + part[7];
      const float mean = total_e / float(HD);
      const float rinv = metal::rsqrt(mean + 1e-6f);
      for (uint i = tid; i < uint(HD); i += 256u) {
        const float normed = (float)(T)(outv[i] * rinv * (float)norm_w[i]);
        const float zf = (float)z_row[hv * uint(HD) + i];
        const float gate = GATE_SILU
            ? (zf / (1.0f + metal::exp(-zf)))
            : (1.0f / (1.0f + metal::exp(-zf)));
        y[hv * uint(HD) + i] = (T)(gate * normed);
      }
    }

// END _SRC
