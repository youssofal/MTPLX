// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nemochonk_dsa.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _kernel_dsa_layernorm.source

          threadgroup float tg_mean[nemochonk_dsa::kLnNumSGs];
          threadgroup float tg_var[nemochonk_dsa::kLnNumSGs];
          nemochonk_dsa::DsaLayerNormDesc desc;
          desc.N = params[0];
          desc.D = params[1];
          desc.eps_bits = params[2];
          desc.io_is_bf16 = params[3];
          nemochonk_dsa::dsa_layernorm_impl(
              tg_mean, tg_var, x_in, weight, bias, out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_dsa_layernorm.source

// MARK: - _kernel_dsa_indexer_q_quant.source

          nemochonk_dsa::DsaIndexerQQuantDesc desc;
          desc.T = params[0];
          desc.n_heads = params[1];
          desc.head_dim = params[2];
          desc.weights_scale_bits = params[3];
          desc.amax_floor_bits = params[4];
          desc.io_is_bf16 = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_dsa::dsa_indexer_q_quant_impl(
              q_in, weights_in, q_fp8_out, weights_out, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_dsa_indexer_q_quant.source

// MARK: - _kernel_dsa_indexer_k_norm_write.source

          nemochonk_dsa::DsaIndexerKWriteDesc desc;
          desc.T = params[0];
          desc.head_dim = params[1];
          desc.eps_bits = params[2];
          desc.amax_floor_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc._pad0 = 0u;
          nemochonk_dsa::dsa_indexer_k_norm_write_impl(
              k_in, ln_weight, ln_bias, 0u, k_idx_cache, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_dsa_indexer_k_norm_write.source

// MARK: - _kernel_dsa_prepare_qkv.source

          const uint t = threadgroup_position_in_grid.y;
          const uint group = threadgroup_position_in_grid.x;
          const device uint16_t* row = qkv_in + t * 4608u;
          if (group < 8u) {
            // Eight groups copy the 16 query heads without converting any bits.
            const uint i = group * 128u + thread_index_in_threadgroup;
            reinterpret_cast<device ushort4*>(q_out)[t * 1024u + i] =
                reinterpret_cast<const device ushort4*>(row)[i];
          } else {
            // The existing four SIMD groups see one contiguous K/V pair.
            nemochonk_dsa::DsaKvWriteDesc desc = {1u, 256u, params[1], params[2]};
            nemochonk_dsa::dsa_kv_fp8_write_impl(
                row + 4096u, row + 4352u, t, kv_rows, desc, 0u,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            if (thread_index_in_threadgroup == 0u) {
              positions[t] = start + int(t);
              if (t == 0u) next_offset[0] = start + int(params[0]);
            }
          }
        
// END _kernel_dsa_prepare_qkv.source

// MARK: - _kernel_dsa_mqa_decode.source

          threadgroup nemochonk_dsa::DsaMqaDecodeTgStorage tg;
          nemochonk_dsa::DsaMqaDecodeDesc desc;
          desc.Q = params[0];
          desc.Hq = params[1];
          desc.D = params[2];
          desc.kv_len = params[3];
          desc.topk = params[4];
          desc.use_topk = params[5];
          desc.kv_is_fp8 = params[6];
          desc.split_kv = params[7];
          desc.softmax_scale_bits = params[8];
          desc.io_is_bf16 = params[9];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_dsa::dsa_sparse_mqa_decode_impl(
              tg, q_in, kv_fp8_cache, kv_f16_cache, topk_indices, q_positions,
              out_direct, partial_out, partial_lse, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_dsa_mqa_decode.source

// MARK: - _kernel_dsa_mqa_split_reduce.source

          nemochonk_dsa::DsaMqaSplitReduceDesc desc;
          desc.Q = params[0];
          desc.Hq = params[1];
          desc.D = params[2];
          desc.split_kv = params[3];
          desc.io_is_bf16 = params[4];
          desc._pad0 = 0u;
          nemochonk_dsa::dsa_mqa_split_reduce_impl(
              partial_out, partial_lse, out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_dsa_mqa_split_reduce.source

// MARK: - _kernel_dsa_mqa_prefill.source

          threadgroup nemochonk_dsa::DsaMqaPrefillTgStorage tg;
          nemochonk_dsa::DsaMqaPrefillDesc desc;
          desc.Q = params[0];
          desc.Hq = params[1];
          desc.D = params[2];
          desc.kv_len = params[3];
          desc.topk = params[4];
          desc.use_topk = params[5];
          desc.kv_is_fp8 = params[6];
          desc.softmax_scale_bits = params[7];
          desc.io_is_bf16 = params[8];
          desc._pad0 = 0u;
          nemochonk_dsa::dsa_sparse_mqa_prefill_impl(
              tg, q_in, kv_fp8_cache, kv_f16_cache, topk_indices, q_positions, out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_dsa_mqa_prefill.source
