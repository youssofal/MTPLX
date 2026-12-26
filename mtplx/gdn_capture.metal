// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_capture.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _make_linear_conv1d_kernel.source

        auto c_idx = thread_position_in_grid.x;
        auto b_idx = thread_position_in_grid.y;

        if (c_idx >= ConvDim) {
          return;
        }

        for (int t = 0; t < T; ++t) {
          auto parent_idx = t - 1;

          float acc = 0.0f;
          for (int k = 0; k < Keep; ++k) {
            float x;
            if (parent_idx < 0) {
              x = static_cast<float>(
                base_conv_state[(b_idx * Keep + k) * ConvDim + c_idx]
              );
            } else {
              x = static_cast<float>(
                conv_states[
                  (((b_idx * T + parent_idx) * Keep + k) * ConvDim) + c_idx
                ]
              );
            }
            auto w = static_cast<float>(conv_weight[c_idx * (Keep + 1) + k]);
            acc += x * w;
          }

          auto qkv_t = qkv + (b_idx * T + t) * ConvDim;
          acc += static_cast<float>(qkv_t[c_idx])
            * static_cast<float>(conv_weight[c_idx * (Keep + 1) + Keep]);

          conv_out[(b_idx * T + t) * ConvDim + c_idx] =
            static_cast<InT>(acc);

          for (int k = 0; k < Keep; ++k) {
            InT value;
            if (k + 1 < Keep) {
              if (parent_idx < 0) {
                value = base_conv_state[(b_idx * Keep + k + 1) * ConvDim + c_idx];
              } else {
                value = conv_states[
                  (((b_idx * T + parent_idx) * Keep + k + 1) * ConvDim) + c_idx
                ];
              }
            } else {
              value = qkv_t[c_idx];
            }
            conv_states[
              (((b_idx * T + t) * Keep + k) * ConvDim) + c_idx
            ] = value;
          }
        }
    
// END _make_linear_conv1d_kernel.source

// MARK: - _make_linear_gated_delta_kernel.source

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        for (int t = 0; t < T; ++t) {
          auto parent_idx = t - 1;

          const device StT* parent_state;
          if (parent_idx < 0) {
            parent_state = state_in + (n * Dv + dv_idx) * Dk;
          } else {
            parent_state = states
              + (((b_idx * T + parent_idx) * Hv + hv_idx) * Dv + dv_idx) * Dk;
          }

          float state[n_per_t];
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = static_cast<float>(parent_state[s_idx]);
          }

          auto q_t = q + ((b_idx * T + t) * Hk + hk_idx) * Dk;
          auto k_t = k + ((b_idx * T + t) * Hk + hk_idx) * Dk;
          auto v_t = v + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          auto g_t = g + (b_idx * T + t) * Hv;
          auto beta_t = beta + (b_idx * T + t) * Hv;

          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_t[hv_idx];
            kv_mem += state[i] * k_t[s_idx];
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (v_t[dv_idx] - kv_mem) * beta_t[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_t[s_idx] * delta;
            out += state[i] * q_t[s_idx];
          }
          out = simd_sum(out);

          auto y_t = y + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          if (thread_index_in_simdgroup == 0) {
            y_t[dv_idx] = static_cast<InT>(out);
          }

          auto state_t = states
            + (((b_idx * T + t) * Hv + hv_idx) * Dv + dv_idx) * Dk;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state_t[s_idx] = static_cast<StT>(state[i]);
          }
        }
    
// END _make_linear_gated_delta_kernel.source

// MARK: - _make_linear_gated_delta_final_kernel.source

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        const device StT* state_ptr = state_in + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(state_ptr[s_idx]);
        }

        for (int t = 0; t < T; ++t) {
          auto q_t = q + ((b_idx * T + t) * Hk + hk_idx) * Dk;
          auto k_t = k + ((b_idx * T + t) * Hk + hk_idx) * Dk;
          auto v_t = v + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          auto g_t = g + (b_idx * T + t) * Hv;
          auto beta_t = beta + (b_idx * T + t) * Hv;

          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_t[hv_idx];
            kv_mem += state[i] * k_t[s_idx];
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (v_t[dv_idx] - kv_mem) * beta_t[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_t[s_idx] * delta;
            out += state[i] * q_t[s_idx];
          }
          out = simd_sum(out);

          auto y_t = y + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          if (thread_index_in_simdgroup == 0) {
            y_t[dv_idx] = static_cast<InT>(out);
          }
        }

        auto state_out_ptr = state_out + (n * Dv + dv_idx) * Dk;
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state_out_ptr[s_idx] = static_cast<StT>(state[i]);
        }
    
// END _make_linear_gated_delta_final_kernel.source

// MARK: - _make_linear_gated_delta_from_conv_kernel.source

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto local_dv_idx = thread_position_in_threadgroup.y;
        auto dv_idx = thread_position_in_grid.y;
        float inv_scale = 1.0f / metal::sqrt(float(Dk));
        float q_scale = inv_scale * inv_scale;
        float k_scale = static_cast<float>(static_cast<InT>(inv_scale));
        threadgroup float q_shared[Dk];
        threadgroup float k_shared[Dk];

        for (int t = 0; t < T; ++t) {
          auto parent_idx = t - 1;

          const device StT* parent_state;
          if (parent_idx < 0) {
            parent_state = state_in + (n * Dv + dv_idx) * Dk;
          } else {
            parent_state = states
              + (((b_idx * T + parent_idx) * Hv + hv_idx) * Dv + dv_idx) * Dk;
          }

          float state[n_per_t];
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = static_cast<float>(parent_state[s_idx]);
          }

          auto conv_t = conv_out + (b_idx * T + t) * ConvDim;
          auto q_t = conv_t + hk_idx * Dk;
          auto k_t = conv_t + KeyDim + hk_idx * Dk;
          auto v_t = conv_t + 2 * KeyDim + hv_idx * Dv;
          auto g_t = g + (b_idx * T + t) * Hv;
          auto beta_t = beta + (b_idx * T + t) * Hv;

          if (local_dv_idx == 0) {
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

          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            state[i] = state[i] * g_t[hv_idx];
            kv_mem += state[i] * k_val;
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (static_cast<float>(v_t[dv_idx]) - kv_mem) * beta_t[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            auto q_val = q_shared[s_idx];
            state[i] = state[i] + k_val * delta;
            out += state[i] * q_val;
          }
          out = simd_sum(out);

          auto y_t = y + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          if (thread_index_in_simdgroup == 0) {
            y_t[dv_idx] = static_cast<InT>(out);
          }

          auto state_t = states
            + (((b_idx * T + t) * Hv + hv_idx) * Dv + dv_idx) * Dk;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state_t[s_idx] = static_cast<StT>(state[i]);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    
// END _make_linear_gated_delta_from_conv_kernel.source

// MARK: - _make_linear_gated_delta_from_conv_stream_kernel.source

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto local_dv_idx = thread_position_in_threadgroup.y;
        auto dv_idx = thread_position_in_grid.y;
        float inv_scale = 1.0f / metal::sqrt(float(Dk));
        float q_scale = inv_scale * inv_scale;
        float k_scale = static_cast<float>(static_cast<InT>(inv_scale));
        threadgroup float q_shared[Dk];
        threadgroup float k_shared[Dk];

        const device StT* state_ptr = state_in + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(state_ptr[s_idx]);
        }

        for (int t = 0; t < T; ++t) {
          auto conv_t = conv_out + (b_idx * T + t) * ConvDim;
          auto q_t = conv_t + hk_idx * Dk;
          auto k_t = conv_t + KeyDim + hk_idx * Dk;
          auto v_t = conv_t + 2 * KeyDim + hv_idx * Dv;
          auto g_t = g + (b_idx * T + t) * Hv;
          auto beta_t = beta + (b_idx * T + t) * Hv;

          if (local_dv_idx == 0) {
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

          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            state[i] = state[i] * g_t[hv_idx];
            kv_mem += state[i] * k_val;
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (static_cast<float>(v_t[dv_idx]) - kv_mem) * beta_t[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            auto q_val = q_shared[s_idx];
            state[i] = state[i] + k_val * delta;
            out += state[i] * q_val;
          }
          out = simd_sum(out);

          auto y_t = y + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          if (thread_index_in_simdgroup == 0) {
            y_t[dv_idx] = static_cast<InT>(out);
          }

          int capture_t = t - CaptureStart;
          if (capture_t >= 0) {
            auto state_t = states
              + (((b_idx * CaptureT + capture_t) * Hv + hv_idx) * Dv + dv_idx) * Dk;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              auto rounded = static_cast<StT>(state[i]);
              state_t[s_idx] = rounded;
              state[i] = static_cast<float>(rounded);
            }
          } else {
            for (int i = 0; i < n_per_t; ++i) {
              state[i] = static_cast<float>(static_cast<StT>(state[i]));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    
// END _make_linear_gated_delta_from_conv_stream_kernel.source

// MARK: - _make_linear_gated_delta_from_conv_tape_kernel.source

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto local_dv_idx = thread_position_in_threadgroup.y;
        auto dv_idx = thread_position_in_grid.y;
        float inv_scale = 1.0f / metal::sqrt(float(Dk));
        float q_scale = inv_scale * inv_scale;
        float k_scale = static_cast<float>(static_cast<InT>(inv_scale));
        threadgroup float q_shared[Dk];
        threadgroup float k_shared[Dk];

        const device StT* state_ptr = state_in + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(state_ptr[s_idx]);
        }

        for (int t = 0; t < T; ++t) {
          auto conv_t = conv_out + (b_idx * T + t) * ConvDim;
          auto q_t = conv_t + hk_idx * Dk;
          auto k_t = conv_t + KeyDim + hk_idx * Dk;
          auto v_t = conv_t + 2 * KeyDim + hv_idx * Dv;
          auto g_t = g + (b_idx * T + t) * Hv;
          auto beta_t = beta + (b_idx * T + t) * Hv;

          if (local_dv_idx == 0) {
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

          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            state[i] = state[i] * g_t[hv_idx];
            kv_mem += state[i] * k_val;
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (static_cast<float>(v_t[dv_idx]) - kv_mem) * beta_t[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            auto q_val = q_shared[s_idx];
            state[i] = state[i] + k_val * delta;
            out += state[i] * q_val;
          }
          out = simd_sum(out);

          auto y_t = y + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          if (thread_index_in_simdgroup == 0) {
            y_t[dv_idx] = static_cast<InT>(out);
            tape[((b_idx * T + t) * Hv + hv_idx) * Dv + dv_idx] = delta;
          }

          for (int i = 0; i < n_per_t; ++i) {
            state[i] = static_cast<float>(static_cast<StT>(state[i]));
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto state_t = final_state + (n * Dv + dv_idx) * Dk;
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state_t[s_idx] = static_cast<StT>(state[i]);
        }
    
// END _make_linear_gated_delta_from_conv_tape_kernel.source

// MARK: - _tape_replay_source.read_key

          auto conv_t = conv_out + (b_idx * T + t) * ConvDim;
          auto k_t = conv_t + KeyDim + hk_idx * Dk;

          if (local_dv_idx == 0) {
            float k_sum = 0.0f;
            float k_raw[n_per_t];
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              k_raw[i] = static_cast<float>(k_t[s_idx]);
              k_sum += k_raw[i] * k_raw[i];
            }
            k_sum = simd_sum(k_sum);
            float k_inv = metal::precise::rsqrt(k_sum / float(Dk) + 1.0e-6f);

            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              auto k_norm = static_cast<InT>(k_raw[i] * k_inv);
              KEY(s_idx) =
                static_cast<float>(static_cast<InT>(static_cast<float>(k_norm) * k_scale));
            }
          }
    
// END _tape_replay_source.read_key

// MARK: - _tape_replay_source

            const size_t elements = size_t(WindowRows) * ConvDim;
            const size_t worker = (size_t(dv_idx) * Hv + hv_idx) * 32 + dk_idx;
            for (size_t at = worker; at < elements; at += size_t(Hv) * Dv * 32) {
                const size_t src = b_idx * window_strides[0] + (
                    window_strides[1] == ConvDim && window_strides[2] == 1 ? at :
                    (at / ConvDim) * window_strides[1] + (at % ConvDim) * window_strides[2]);
                window_out[b_idx * elements + at] = window[src];
            }
        
// END _tape_replay_source

// MARK: - _make_linear_gated_delta_from_conv_inline_g_kernel.source

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto local_dv_idx = thread_position_in_threadgroup.y;
        auto dv_idx = thread_position_in_grid.y;
        float inv_scale = 1.0f / metal::sqrt(float(Dk));
        float q_scale = inv_scale * inv_scale;
        float k_scale = static_cast<float>(static_cast<InT>(inv_scale));
        threadgroup float q_shared[Dk];
        threadgroup float k_shared[Dk];
        threadgroup float g_shared;
        threadgroup float beta_shared;

        for (int t = 0; t < T; ++t) {
          auto parent_idx = t - 1;

          const device StT* parent_state;
          if (parent_idx < 0) {
            parent_state = state_in + (n * Dv + dv_idx) * Dk;
          } else {
            parent_state = states
              + (((b_idx * T + parent_idx) * Hv + hv_idx) * Dv + dv_idx) * Dk;
          }

          float state[n_per_t];
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = static_cast<float>(parent_state[s_idx]);
          }

          auto conv_t = conv_out + (b_idx * T + t) * ConvDim;
          auto q_t = conv_t + hk_idx * Dk;
          auto k_t = conv_t + KeyDim + hk_idx * Dk;
          auto v_t = conv_t + 2 * KeyDim + hv_idx * Dv;
          auto a_t = a + (b_idx * T + t) * Hv;
          auto b_t = b + (b_idx * T + t) * Hv;

          if (dk_idx == 0 && local_dv_idx == 0) {
            InT b_val = b_t[hv_idx];
            auto beta_y = 1 / (1 + metal::exp(metal::abs(b_val)));
            InT beta_val = (b_val < InT(0)) ? beta_y : 1 - beta_y;

            InT a_val = a_t[hv_idx] + dt_bias[hv_idx];
            constexpr InT inf = metal::numeric_limits<InT>::infinity();
            InT maxval = metal::max(a_val, InT(0));
            InT minval = metal::min(a_val, InT(0));
            InT softplus_val = (minval == -inf || maxval == inf)
              ? maxval
              : (maxval + log1p(metal::exp(minval - maxval)));
            float decay_a = metal::exp(float(A_log[hv_idx]));
            beta_shared = static_cast<float>(beta_val);
            g_shared = metal::exp(-decay_a * float(softplus_val));
          }

          if (local_dv_idx == 0) {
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

          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            state[i] = state[i] * g_shared;
            kv_mem += state[i] * k_val;
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (static_cast<float>(v_t[dv_idx]) - kv_mem)
            * beta_shared;

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto k_val = k_shared[s_idx];
            auto q_val = q_shared[s_idx];
            state[i] = state[i] + k_val * delta;
            out += state[i] * q_val;
          }
          out = simd_sum(out);

          auto y_t = y + ((b_idx * T + t) * Hv + hv_idx) * Dv;
          if (thread_index_in_simdgroup == 0) {
            y_t[dv_idx] = static_cast<InT>(out);
          }

          auto state_t = states
            + (((b_idx * T + t) * Hv + hv_idx) * Dv + dv_idx) * Dk;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state_t[s_idx] = static_cast<StT>(state[i]);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    
// END _make_linear_gated_delta_from_conv_inline_g_kernel.source

// MARK: - _make_linear_gated_delta_from_conv_headquarter_kernel.source

    // --- geometry -----------------------------------------------------------
    auto n = thread_position_in_grid.z;          // b_idx*Hv + hv_idx
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    auto quarter = thread_position_in_grid.y;     // 0..QUARTERS-1
    uint tptg = thread_position_in_threadgroup.x; // 0..(SIMDS*32-1)
    uint simd_id = tptg / 32u;                     // 0..SIMDS-1
    uint dk_idx = thread_index_in_simdgroup;       // 0..31
    constexpr int n_per_t = Dk / 32;               // 4  (float4 per lane)
    constexpr int QSIZE = Dv / Quarters;           // dv rows per quarter (32)
    constexpr int RPS = QSIZE / Simds;             // dv rows per simdgroup (4)
    int base_dv = int(quarter) * QSIZE + int(simd_id) * RPS;

    float inv_scale = 1.0f / metal::sqrt(float(Dk));
    float q_scale = inv_scale * inv_scale;
    float k_scale = static_cast<float>(static_cast<InT>(inv_scale));

    threadgroup float q_shared[Dk];
    threadgroup float k_shared[Dk];
    threadgroup float g_shared;
    threadgroup float beta_shared;

    // running fp32 state for this simdgroup's RPS rows, resident in registers
    float S[RPS][n_per_t];
    for (int r = 0; r < RPS; ++r) {
      const device float4* s4 = reinterpret_cast<const device float4*>(
        state_in + (n * Dv + (base_dv + r)) * Dk);
      float4 sv = s4[dk_idx];
      S[r][0] = sv.x; S[r][1] = sv.y; S[r][2] = sv.z; S[r][3] = sv.w;
    }

    for (int t = 0; t < T; ++t) {
      auto conv_t = conv_out + (b_idx * T + t) * ConvDim;
      auto q_t = conv_t + hk_idx * Dk;
      auto k_t = conv_t + KeyDim + hk_idx * Dk;
      auto v_t = conv_t + 2 * KeyDim + hv_idx * Dv;
      auto a_t = a + (b_idx * T + t) * Hv;
      auto b_t = b + (b_idx * T + t) * Hv;

      // --- producer: simd 0 computes shared q/k (+ g/beta) once -------------
      if (simd_id == 0u) {
        if (dk_idx == 0u) {
          InT b_val = b_t[hv_idx];
          auto beta_y = 1 / (1 + metal::exp(metal::abs(b_val)));
          InT beta_val = (b_val < InT(0)) ? beta_y : 1 - beta_y;

          InT a_val = a_t[hv_idx] + dt_bias[hv_idx];
          constexpr InT inf = metal::numeric_limits<InT>::infinity();
          InT maxval = metal::max(a_val, InT(0));
          InT minval = metal::min(a_val, InT(0));
          InT softplus_val = (minval == -inf || maxval == inf)
            ? maxval
            : (maxval + log1p(metal::exp(minval - maxval)));
          float decay_a = metal::exp(float(A_log[hv_idx]));
          beta_shared = static_cast<float>(beta_val);
          g_shared = metal::exp(-decay_a * float(softplus_val));
        }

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
      threadgroup_barrier(mem_flags::mem_threadgroup);   // BARRIER 1 (producer->consumer)

      // --- consumer: each simdgroup drives its RPS rows --------------------
      float g_local = g_shared;
      float beta_local = beta_shared;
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
        }
        device float4* o4 = reinterpret_cast<device float4*>(
          states + (((b_idx * T + t) * Hv + hv_idx) * Dv + dv) * Dk);
        o4[dk_idx] = float4(S[r][0], S[r][1], S[r][2], S[r][3]);
      }

      if (t + 1 < T) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // BARRIER 2 (WAR guard, T>1 only)
      }
    }
    
// END _make_linear_gated_delta_from_conv_headquarter_kernel.source
