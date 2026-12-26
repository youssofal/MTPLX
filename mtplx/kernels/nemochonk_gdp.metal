// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nemochonk_gdp.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _kernel_gdp_gates.source

          nemochonk_gdp::GdpGatesDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hv = params[2];
          desc.H = params[3];
          desc.has_lower_bound = params[4];
          desc.lower_bound_bits = params[5];
          desc.io_is_bf16 = params[6];
          desc.decay_stride_t = params[7];
          desc.decay_offset = params[8];
          desc.beta_stride_t = params[9];
          desc.beta_offset = params[10];
          desc._pad0 = 0u;
          nemochonk_gdp::gdp_gates_impl(
              decay_logits, beta_logits, a_log, dt_bias,
              decay_out, beta_out, desc, thread_position_in_grid.x);
        
// END _kernel_gdp_gates.source

// MARK: - _kernel_gdp_conv_split.source

          nemochonk_gdp::GdpConvSplitDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hk = params[2];
          desc.Hv = params[3];
          desc.Dk = params[4];
          desc.Dv = params[5];
          desc.H = params[6];
          desc.conv_k = params[7];
          desc.in_stride_t = params[8];
          desc.io_is_bf16 = params[9];
          desc.flags = params[10];
          desc._pad0 = 0u;
          nemochonk_gdp::gdp_conv_silu_split_impl(
              packed_in, conv_state_in, conv_weight,
              q_out, k_out, v_out, conv_state_out, conv_history,
              desc, thread_position_in_grid);
        
// END _kernel_gdp_conv_split.source

// MARK: - _kernel_gdp_householder_h3.source

          nemochonk_gdp::GdpStepDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hv = params[2];
          desc.Hk = params[3];
          desc.Dv = params[4];
          desc.Dk = params[5];
          desc.H = params[6];
          desc.flags = params[7];
          desc.l2_eps_bits = params[8];
          desc.q_scale_bits = params[9];
          desc.io_is_bf16 = params[10];
          desc._pad0 = 0u;
          nemochonk_gdp::gdp_householder_h3_impl(
              s_in, q_buf, k_buf, v_buf, decay_buf, beta_buf,
              y_out, s_out, state_snapshots, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_gdp_householder_h3.source

// MARK: - _kernel_gdp_rollback_o1.source

          nemochonk_gdp::GdpRollbackDesc desc;
          desc.B = params[0];
          desc.T_snap = params[1];
          desc.s_elem_count = params[2];
          desc.conv_state_len = params[3];
          desc.conv_channels = params[4];
          desc.has_conv = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_gdp::gdp_rollback_o1_impl(
              state_snapshots, conv_history, n_accepted_buf,
              s_out, conv_out, desc,
              uint2(thread_position_in_grid.x, thread_position_in_grid.y));
        
// END _kernel_gdp_rollback_o1.source

// MARK: - _kernel_gdp_gated_norm.source

          nemochonk_gdp::GdpGatedNormDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hv = params[2];
          desc.Dv = params[3];
          desc.eps_bits = params[4];
          desc.io_is_bf16 = params[5];
          desc.gate_stride_t = params[6];
          desc.gate_offset = params[7];
          nemochonk_gdp::gdp_gated_norm_impl(
              y_in, gate_in, norm_weight, out, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_gdp_gated_norm.source

// MARK: - _kernel_wide_read_norm.source

          threadgroup float tg_sg_sum[nemochonk_gdp::kWidePreNumSGs];
          nemochonk_gdp::WideResidualReadDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.eps_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_gdp::wide_residual_read_norm_impl(
              tg_sg_sum, x_streams, read_logit, norm_weight, out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_wide_read_norm.source

// MARK: - _kernel_wide_read2_norm.source

          threadgroup float tg_sg_a[nemochonk_gdp::kWidePreNumSGs];
          threadgroup float tg_sg_b[nemochonk_gdp::kWidePreNumSGs];
          nemochonk_gdp::WideResidualReadDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.eps_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_gdp::wide_residual_read2_norm_impl(
              tg_sg_a, tg_sg_b, x_streams,
              read_logit_a, read_logit_b, norm_weight_a, norm_weight_b,
              out_a, out_b, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_wide_read2_norm.source

// MARK: - _kernel_wide_write.source

          nemochonk_gdp::WideResidualWriteDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.max_forget_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc.eps_bits = 0u;
          desc.read_flags = 0u;
          nemochonk_gdp::wide_residual_write_impl(
              x_streams, update, extra_update, write_logit, retention_logit, x_out, desc,
              threadgroup_position_in_grid.x, thread_index_in_threadgroup);
        
// END _kernel_wide_write.source

// MARK: - _kernel_wide_write_read_norm.source

          threadgroup float tg_sg_sum[nemochonk_gdp::kWidePreNumSGs];
          nemochonk_gdp::WideResidualWriteDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.max_forget_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc.eps_bits = params[6];
          desc.read_flags = params[7];
          nemochonk_gdp::wide_residual_write_read_norm_impl(
              tg_sg_sum, x_streams, update, extra_update,
              write_logit, retention_logit, next_read_logit, next_norm_weight,
              x_out, next_out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_wide_write_read_norm.source
