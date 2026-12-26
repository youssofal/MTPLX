// Gives a compiled step's graph back when the step is dropped.

#pragma once

#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mlx/array.h"

namespace mtplx_engine {

// MLX frees the graph of a compiled function by counting references, and the outputs of one
// operation refer to each other. Where nobody used one of them, that operation stays for good, and
// everything computed before it with it. Made at the end of a trace, this holds an output of every
// operation that has several, and takes them apart when it goes: with the function that was traced.
class TracedGraph {
 public:
  explicit TracedGraph(std::vector<mlx::core::array> open) {
    std::unordered_set<std::uintptr_t> seen;
    while (!open.empty()) {
      mlx::core::array a = std::move(open.back());
      open.pop_back();
      // An array that does not hang on the function's inputs was made outside and lives on.
      if (!a.is_tracer() || !seen.insert(a.id()).second) {
        continue;
      }
      open.insert(open.end(), a.inputs().begin(), a.inputs().end());
      if (!a.siblings().empty()) {
        several_.push_back(std::move(a));
      }
    }
  }
  ~TracedGraph() {
    for (auto& a : several_) {
      a.detach();
    }
  }
  TracedGraph(const TracedGraph&) = delete;
  TracedGraph& operator=(const TracedGraph&) = delete;

  size_t size() const {
    return several_.size();
  }

 private:
  std::vector<mlx::core::array> several_;
};

}  // namespace mtplx_engine
