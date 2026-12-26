// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nemochonk_moe.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _kernel_router_topk.source

          threadgroup nemochonk_moe::MoeRouterTgStorage tg;
          nemochonk_moe::MoeRouterDesc desc;
          desc.T = params[0];
          desc.E = params[1];
          desc.top_k = params[2];
          desc.has_bias = params[3];
          desc.bias_in_logit_space = params[4];
          desc.routed_scale_bits = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_moe::moe_router_topk_impl(
              tg, router_logits, router_biases, topk_ids, topk_weights, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        
// END _kernel_router_topk.source
