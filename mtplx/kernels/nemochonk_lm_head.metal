// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nemochonk_lm_head.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _kernel_lm_head_tiled.source

          threadgroup nemochonk_lm::LmPanelTgStorage tg;
          nemochonk_lm::LmHeadDesc desc;
          desc.M = params[0];
          desc.V = params[1];
          desc.K = params[2];
          desc.io_is_bf16 = params[3];
          nemochonk_lm::lm_head_f32_tiled_impl(
              tg, x_in, w_in, logits_out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_lm_head_tiled.source

// MARK: - _kernel_shortlist_tile.source

          threadgroup nemochonk_lm::ShortlistTileTgStorage tg;
          nemochonk_lm::ShortlistTileDesc desc;
          desc.M = params[0];
          desc.V = params[1];
          desc.K = params[2];
          desc.bits = params[3];
          desc.group_size = params[4];
          desc.top_r = params[5];
          desc.num_tiles = params[6];
          desc.io_is_bf16 = params[7];
          nemochonk_lm::lm_head_shortlist_q24_tile_impl(
              tg, x_in, w_packed, scales, biases, tile_vals, tile_ids, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_shortlist_tile.source

// MARK: - _kernel_shortlist_merge.source

          threadgroup nemochonk_lm::ShortlistMergeTgStorage tg;
          nemochonk_lm::ShortlistMergeDesc desc;
          desc.M = params[0];
          desc.num_tiles = params[6];
          desc.top_r = params[5];
          desc._pad0 = 0u;
          nemochonk_lm::lm_head_shortlist_merge_impl(
              tg, tile_vals, tile_ids, out_ids, out_vals, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_shortlist_merge.source

// MARK: - _kernel_exact_rerank.source

          nemochonk_lm::ExactRerankDesc desc;
          desc.M = params[0];
          desc.V = params[1];
          desc.K = params[2];
          desc.top_r = params[3];
          desc.io_is_bf16 = params[4];
          desc._pad0 = 0u;
          nemochonk_lm::lm_head_exact_rerank_impl(
              x_in, w_full, cand_ids, exact_logits, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_exact_rerank.source
