// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_route_csort.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Stable counting sort for the MoE route table, ported to Laguna S-2.1.
//
// Adapted from the **Laguna XS2.1** counting-sort router design
// ``DARKBLOOM_ROUTE_COUNTING_SORT`` (the ``routeTileHistKernel`` /
// ``routeScanKernel`` / ``routeScatterKernel`` chain in
// ``Vendor/mlx-swift-lm/Libraries/MLXLMCommon/SwitchLayers.swift``), re-expressed
// as three Python ``mx.fast.metal_kernel`` dispatches.

// MARK: - _hist_kernel.source

        uint t = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        threadgroup atomic_uint counts[EXPERTS];
        atomic_store_explicit(&counts[lid], 0u, memory_order_relaxed);
        atomic_store_explicit(&counts[lid + TILE], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint key = keys[t * TILE + lid];
        atomic_fetch_add_explicit(&counts[key], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile_hist[t * EXPERTS + lid] =
            atomic_load_explicit(&counts[lid], memory_order_relaxed);
        tile_hist[t * EXPERTS + lid + TILE] =
            atomic_load_explicit(&counts[lid + TILE], memory_order_relaxed);
    
// END _hist_kernel.source

// MARK: - _scan_kernel.source

        uint k = thread_position_in_threadgroup.x;
        uint nt = uint(tiles);
        uint total = 0;
        for (uint t = 0; t < nt; ++t) {
            total += tile_hist[t * EXPERTS + k];
        }
        threadgroup uint totals[EXPERTS];
        totals[k] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k == 0) {
            uint acc = 0;
            for (uint i = 0; i < EXPERTS; ++i) {
                uint c = totals[i];
                totals[i] = acc;
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        base[k] = totals[k];
    
// END _scan_kernel.source

// MARK: - _scatter_kernel.source

        uint t = threadgroup_position_in_grid.x;
        uint k = thread_position_in_threadgroup.x;
        // Rank base for key k in tile t: global base + counts in earlier tiles.
        uint off = base[k];
        for (uint tp = 0; tp < t; ++tp) {
            off += tile_hist[tp * EXPERTS + k];
        }
        // Walk this tile's slice in input order: stability by construction.
        for (uint i = 0; i < TILE; ++i) {
            uint idx = t * TILE + i;
            if (keys[idx] == k) {
                order[off++] = idx;
            }
        }
    
// END _scatter_kernel.source
