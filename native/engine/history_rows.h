#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "mlx/array.h"

namespace mtplx_engine {

// The caller has reserved enough rows at this logical cache offset.
mlx::core::array write_history_rows(
    const mlx::core::array& history, const mlx::core::array& rows, const mlx::core::array& offset);

// In-place zero-undo commit of a K/V pair into either a sliding window ring
// (is_ring=true, base_idx=newest) or a global KV bank (is_ring=false, base_idx=start).
// Writes ONLY rows i < min(kept, max_keep, new_k.shape(2)), donating keys/values in place
// when sole-owned. Works on both CPU (for deterministic verification) and Metal GPU.
std::pair<mlx::core::array, mlx::core::array> commit_kv_pair(
    const mlx::core::array& keys,
    const mlx::core::array& values,
    const mlx::core::array& new_k,
    const mlx::core::array& new_v,
    const mlx::core::array& base_idx,
    const mlx::core::array& kept,
    const mlx::core::array& max_keep,
    bool is_ring);

// Single-launch Metal compute primitive with a host-zeroed Role::Seed atomic counter
// buffer (zero GPU fill launches) and optional pooled Role::Temp scratch buffers.
// Buffer slot layout:
//   [0 .. N_in-1]                        : inputs
//   [N_in .. N_in+N_out-1]               : outputs
//   [N_in+N_out .. +N_scratch-1]         : temporary scratch buffers (device-only)
//   [N_in+N_out+N_scratch]               : const device uint* done_seed (read-only alias)
//   [N_in+N_out+N_scratch+1]             : device atomic_uint* done (read-write atomic)
//   [N_in+N_out+N_scratch+2] (if pass_meta): packed int64 strides[N_in][4] + uint32 shapes[N_in][4]
std::vector<mlx::core::array> launch_atomic(
    const std::string& kernel_name,
    const std::string& source,
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::Shape>& output_shapes,
    const std::vector<mlx::core::Dtype>& output_dtypes,
    const std::vector<uint64_t>& scratch_bytes,
    uint32_t counter_uints,
    const uint64_t grid[3],
    const uint64_t group[3],
    bool dispatch_threads,
    bool pass_meta);

// Several streams' rows of one shared panel, each into its own history, in one launch (at most
// kMaxManyStreams). plan[s] = {offset, start, count, ring}: the panel's rows [start, start + count)
// go to history s's rows offset + i, modulo ring when ring > 0 (a window ring) and as they come when
// ring = 0 (a bank whose caller reserved the rows). The same bytes as one write_history_rows a stream.
inline constexpr size_t kMaxManyStreams = 8;
std::vector<mlx::core::array> write_history_rows_many(
    const std::vector<mlx::core::array>& histories, const mlx::core::array& panel,
    const std::vector<std::array<uint32_t, 4>>& plan);

} // namespace mtplx_engine
