// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_tape_headquarter.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    auto n = thread_position_in_grid.z;           // b_idx*Hv + hv_idx
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    auto quarter = thread_position_in_grid.y;      // 0..Quarters-1
    uint tptg = thread_position_in_threadgroup.x;  // 0..(Simds*32-1)
    uint simd_id = tptg / 32u;                     // 0..Simds-1
    uint dk_idx = thread_index_in_simdgroup;       // 0..31
    constexpr int n_per_t = Dk / 32;               // fp32 elements per lane
    constexpr int QSIZE = Dv / Quarters;           // dv rows per threadgroup
    constexpr int RPS = QSIZE / Simds;             // dv rows per simdgroup
    int base_dv = int(quarter) * QSIZE + int(simd_id) * RPS;

    float inv_scale = 1.0f / metal::sqrt(float(Dk));
    float q_scale = inv_scale * inv_scale;
    float k_scale = static_cast<float>(static_cast<InT>(inv_scale));

    threadgroup float q_shared[Dk];
    threadgroup float k_shared[Dk];

    // Running fp32 state for this simdgroup's RPS rows, register resident.
    float S[RPS][n_per_t];
    for (int r = 0; r < RPS; ++r) {
      const device StT* s_ptr = state_in + (n * Dv + (base_dv + r)) * Dk;
      for (int i = 0; i < n_per_t; ++i) {
        S[r][i] = static_cast<float>(s_ptr[n_per_t * dk_idx + i]);
      }
    }

    for (int t = 0; t < T; ++t) {
      auto conv_t = conv_out + (b_idx * T + t) * ConvDim;
      auto q_t = conv_t + hk_idx * Dk;
      auto k_t = conv_t + KeyDim + hk_idx * Dk;
      auto v_t = conv_t + 2 * KeyDim + hv_idx * Dv;
      auto g_t = g + (b_idx * T + t) * Hv;
      auto beta_t = beta + (b_idx * T + t) * Hv;

      // Producer: simd 0 computes the shared normed q/k once per threadgroup.
      if (simd_id == 0u) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        float q_raw[n_per_t];
        float k_raw[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          q_raw[i] = static_cast<float>(q_t[s_idx]);
          k_raw[i] = static_cast<float>(k_t[s_idx]);
          q_sum += q_raw[i] * q_raw[i];
          k_sum += k_raw[i] * k_raw[i];
        }
        q_sum = simd_sum(q_sum);
        k_sum = simd_sum(k_sum);
        float q_inv = metal::precise::rsqrt(q_sum / float(Dk) + 1.0e-6f);
        float k_inv = metal::precise::rsqrt(k_sum / float(Dk) + 1.0e-6f);
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          auto q_norm = static_cast<InT>(q_raw[i] * q_inv);
          auto k_norm = static_cast<InT>(k_raw[i] * k_inv);
          q_shared[s_idx] =
            static_cast<float>(static_cast<InT>(static_cast<float>(q_norm) * q_scale));
          k_shared[s_idx] =
            static_cast<float>(static_cast<InT>(static_cast<float>(k_norm) * k_scale));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float g_local = g_t[hv_idx];
      float beta_local = beta_t[hv_idx];
      float qloc[n_per_t];
      float kloc[n_per_t];
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        qloc[i] = q_shared[s_idx];
        kloc[i] = k_shared[s_idx];
      }

      float kv[RPS];
      for (int r = 0; r < RPS; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
          S[r][i] = S[r][i] * g_local;
          acc += S[r][i] * kloc[i];
        }
        kv[r] = acc;
      }
      for (int r = 0; r < RPS; ++r) { kv[r] = simd_sum(kv[r]); }

      float delta[RPS];
      for (int r = 0; r < RPS; ++r) {
        delta[r] = (static_cast<float>(v_t[base_dv + r]) - kv[r]) * beta_local;
      }

      float out[RPS];
      for (int r = 0; r < RPS; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
          S[r][i] = S[r][i] + kloc[i] * delta[r];
          acc += S[r][i] * qloc[i];
        }
        out[r] = acc;
      }
      for (int r = 0; r < RPS; ++r) { out[r] = simd_sum(out[r]); }

      auto y_t = y + ((b_idx * T + t) * Hv + hv_idx) * Dv;
      for (int r = 0; r < RPS; ++r) {
        int dv = base_dv + r;
        if (dk_idx == 0u) {
          y_t[dv] = static_cast<InT>(out[r]);
          tape[((b_idx * T + t) * Hv + hv_idx) * Dv + dv] = delta[r];
        }
      }

      // Inter-step state rounding through StT, exactly as the incumbent.
      for (int r = 0; r < RPS; ++r) {
        for (int i = 0; i < n_per_t; ++i) {
          S[r][i] = static_cast<float>(static_cast<StT>(S[r][i]));
        }
      }

      if (t + 1 < T) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR guard on q/k_shared
      }
    }

    for (int r = 0; r < RPS; ++r) {
      device StT* state_t = final_state + (n * Dv + (base_dv + r)) * Dk;
      for (int i = 0; i < n_per_t; ++i) {
        state_t[n_per_t * dk_idx + i] = static_cast<StT>(S[r][i]);
      }
    }

// END _SOURCE
