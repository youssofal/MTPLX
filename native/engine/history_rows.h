#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "mlx/array.h"

namespace mtplx_engine {

// The caller has reserved enough rows at this logical cache offset.
mlx::core::array write_history_rows(
    const mlx::core::array& history, const mlx::core::array& rows, const mlx::core::array& offset);

// Several streams' rows of one shared panel, each into its own history, in one launch (at most
// kMaxManyStreams). plan[s] = {offset, start, count, ring}: the panel's rows [start, start + count)
// go to history s's rows offset + i, modulo ring when ring > 0 (a window ring) and as they come when
// ring = 0 (a bank whose caller reserved the rows). The same bytes as one write_history_rows a stream.
inline constexpr size_t kMaxManyStreams = 8;
std::vector<mlx::core::array> write_history_rows_many(
    const std::vector<mlx::core::array>& histories, const mlx::core::array& panel,
    const std::vector<std::array<uint32_t, 4>>& plan);

} // namespace mtplx_engine
