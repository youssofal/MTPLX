// Replay only a live, bit-checked qwen35.round program. All bindings below
// are native. No Python objects, callbacks or model graph construction.
#pragma once
#include "dense_decode.h"
#include "executor.h"
#include <chrono>
#include <stdexcept>
#include <utility>

namespace mtplx_engine::dense {

using Inputs = std::vector<const mx::array*>;

inline bool same_view(const mx::array& a, const mx::array& b) {
  return a.buffer().ptr() == b.buffer().ptr() && a.offset() == b.offset() &&
         a.shape() == b.shape() && a.strides() == b.strides();
}

struct Burst {
  std::vector<mx::array> outputs;
  std::vector<Decision> records;
  int executed = 0;
  int consumed = 0;
  RunStats stats{};
  std::string reason;
};

template <typename T>
inline const T* read(const mx::array& a, size_t count) {
  const bool type = std::is_same_v<T, float> ? a.dtype() == mx::float32 :
                    a.dtype() == mx::int32 || a.dtype() == mx::uint32;
  if (!type || !a.flags().row_contiguous || a.size() != count || a.data_size() < count ||
      !a.is_available() || !a.buffer().ptr())
    throw std::invalid_argument("dense round read layout");
  return a.data<T>();
}

class Loop {
 public:
  Loop(std::vector<int32_t> ids, int vocab, std::vector<int32_t> stops,
       const std::vector<int32_t>& prompt)
      : table_(std::move(ids)), vocab_(vocab), stops_(std::move(stops)) {
    if (table_.empty() || !std::is_sorted(table_.begin(), table_.end()))
      throw std::invalid_argument("dense proposal vocabulary");
    for (auto id : prompt) frontier_.push(id);
  }

  // Resync after the outer driver served an intervening copy or cold round.
  int prepare(const std::vector<int32_t>& added, const std::vector<double>& ev) {
    for (auto id : added) frontier_.push(id);
    // If a later speculative width was wrong, the first two proposals
    // already gave us the exact width for this cursor. An intervening
    // stock or copy round invalidates it. Commit still rechecks the EV.
    const int retry = std::exchange(retry_depth_, 0);
    policy_ = {};
    if (ev.empty()) return max_depth;
    if (ev.size() != 12) throw std::invalid_argument("dense depth policy");
    policy_ = {int(ev[0]), int(ev[1]), int(ev[2]), true, bool(ev[3]),
               ev[4], ev[5], ev[6], ev[7], ev[8], {ev[9], ev[10], ev[11]}};
    return retry && added.empty() ? retry : policy_.depth(1.);
  }

  const char* check(const Inputs& out, const double* u, int depth, Decision& r) const {
    // [ids, accepted, anchor, hidden, logits, K, V, state..., draft reads..., target read]
    if (depth < 2 || depth > max_depth || out.size() < 7 + 3 * size_t(depth) + 4)
      throw std::invalid_argument("dense round outputs");
    const size_t t = out.size() - 4;
    Support q[max_depth], p[max_depth + 1];
    auto ids = read<uint32_t>(*out[t], (depth + 1) * k);
    auto values = read<float>(*out[t + 1], (depth + 1) * k);
    auto probs = read<float>(*out[t + 2], (depth + 1) * k);
    auto reach = read<uint32_t>(*out[t + 3], depth + 1);
    for (int i = 0; i <= depth; ++i) {
      p[i] = {ids + i * k, values + i * k, probs + i * k};
      if (i < depth) {
        size_t j = t - 3 * (depth - i);
        q[i] = {read<uint32_t>(*out[j], k), read<float>(*out[j + 1], k), read<float>(*out[j + 2], k)};
      }
    }
    if (auto why = confirm(q, p, reach, u, depth, max_depth, vocab_, table_, policy_, r))
      return why;
    auto proposals = read<int32_t>(*out[0], depth);
    if (!std::equal(proposals, proposals + depth, r.drafts.begin()) ||
        *read<int32_t>(*out[1], 1) != r.accepted || *read<int32_t>(*out[2], 1) != r.anchor)
      return "host_draw_differs";
    for (int i = 0; i < r.accepted; ++i)
      if (stop(r.drafts[i])) return "accepted_stop";
    return nullptr;
  }

  template <class Executor, class Recorded>
  Burst replay(Executor& engine, Recorded& program, Inputs inputs, RunOptions options,
               const std::vector<double>& draws, int depth, int first_leaf, bool rotary,
               int max_rows, int limit, const std::vector<int>& banks, bool streaming = true) {
    Burst result;
    const int width = depth + 1;
    const int leaves = int(inputs.size()) - first_leaf;
    if (depth < 2 || depth > max_depth || first_leaf < 6 + int(rotary) || first_leaf > 8 ||
        leaves <= 0 || inputs.size() != program.inputs.size() || limit < 1 || limit > 8 ||
        program.outputs.size() != size_t(7 + leaves + 3 * depth + 4) ||
        draws.size() < size_t(7 * limit) || max_rows < width)
      throw std::invalid_argument("dense round geometry");
    // Undo is free only for append-only K/V. Never donate recurrent state,
    // pending hidden, offsets or RNG inputs, even if a recording reused one.
    for (int i : program.clobbered_inputs) {
      if (std::find(banks.begin(), banks.end(), i) == banks.end()) {
        result.reason = "unsafe_donation";
        return result;
      }
    }
    // Bound delivery lag for streaming and cancellation lag for buffered
    // requests. A slow round always finishes before handing back its state.
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(streaming ? 32 : 80);
    options.patient_default_floor = true;
    int offset = *read<int32_t>(*inputs[4], 1);
    int position = rotary ? *read<int32_t>(*inputs[5], 1) : offset;
    const Inputs original = inputs;
    std::vector<std::optional<mx::array>> last;
    std::vector<mx::array> scalars;
    scalars.reserve(4);
    int cursor = 0;
    for (int round = 0; round < limit && result.consumed + width <= max_rows; ++round) {
      const double* u = draws.data() + cursor;
      if (round) {
        if (policy_.depth(1.) != depth) break;
        scalars.clear();
        int32_t anchor = result.records.back().anchor;
        scalars.emplace_back(&anchor, mx::Shape{1, 1});
        inputs[1] = &scalars.back();
        scalars.emplace_back(offset + result.consumed);
        inputs[4] = &scalars.back();
        if (rotary) {
          scalars.emplace_back(position + result.consumed);
          inputs[5] = &scalars.back();
        }
        float uniforms[7];
        for (int j = 0; j < depth; ++j) uniforms[j] = float(u[j]);
        for (int j = 0; j <= depth; ++j) uniforms[depth + j] = float(u[max_depth + j]);
        scalars.emplace_back(uniforms, mx::Shape{2 * depth + 1});
        inputs[first_leaf - 1] = &scalars.back();
      }
      std::vector<mx::array> out;
      out.reserve(program.outputs.size());
      result.reason = engine.run(program, inputs, &out, options);
      if (!result.reason.empty()) break;
      ++result.executed;
      const auto& stats = engine.last();
      auto& total = result.stats;
      total.launches += stats.launches;
      total.command_buffers += stats.command_buffers;
      total.wall_ns += stats.wall_ns;
      total.gpu_ns += stats.gpu_ns;
      total.cpu_ns += stats.cpu_ns;
      total.encode_ns += stats.encode_ns;
      total.grown += stats.grown;
      total.grown_bytes += stats.grown_bytes;

      Decision r;
      Inputs reads;
      reads.reserve(out.size());
      for (auto& a : out) reads.push_back(&a);
      if (auto why = check(reads, u, depth, r)) {
        if (r.chosen && r.chosen != depth) retry_depth_ = r.chosen;
        result.reason = why;
        // The logical K/V writes are append-only, but a recording may have
        // recycled an input buffer as scratch and returned its bank elsewhere.
        // Keep those output banks with the last confirmed offsets and state.
        for (int i : banks) {
          const int j = i < first_leaf ? i + 3 : 7 + i - first_leaf;
          if (same_view(out.at(j), *inputs.at(i))) continue;
          if (last.empty()) {
            // No confirmed round: the caller still owns the starting state.
            result.outputs = std::move(out);
            break;
          }
          last[j] = std::move(out[j]);
        }
        break;
      }
      last.clear();
      last.reserve(out.size());
      // Release an alias of a donated bank before the next legality check.
      // Its original handle remains the sole owner. A copied or grown bank
      // instead feeds its new handle to the next replay.
      for (size_t j = 0; j < out.size(); ++j) {
        int input = j == 3 ? 0 : j == 5 ? 2 : j == 6 ? 3 :
                    j >= 7 && j < size_t(7 + leaves) ? first_leaf + int(j) - 7 : -1;
        if (input >= 0 && program.outputs[j].alias_input == input && same_view(out[j], *original[input])) {
          last.emplace_back(std::nullopt);
          inputs[input] = original[input];
        } else {
          last.emplace_back(std::move(out[j]));
          if (input >= 0) inputs[input] = &*last.back();
        }
      }
      result.records.push_back(r);
      result.consumed += r.accepted + 1;
      cursor += max_depth + r.accepted + 1 + (r.accepted < depth);
      policy_.observe(depth, r.accepted);
      for (int j = 0; j < r.accepted; ++j) frontier_.push(r.drafts[j]);
      bool hit = frontier_.push(r.anchor);
      if (stop(r.anchor) || hit || !std::binary_search(table_.begin(), table_.end(), r.anchor) ||
          std::chrono::steady_clock::now() >= deadline) break;
    }
    for (size_t j = 0; j < last.size(); ++j) {
      if (last[j]) result.outputs.push_back(std::move(*last[j]));
      else result.outputs.push_back(*inputs[program.outputs[j].alias_input]);
    }
    return result;
  }

 private:
  bool stop(int32_t id) const {
    return std::find(stops_.begin(), stops_.end(), id) != stops_.end();
  }
  std::vector<int32_t> table_;
  int vocab_;
  std::vector<int32_t> stops_;
  CopyFrontier frontier_;
  Policy policy_;
  int retry_depth_ = 0;
};

}  // namespace mtplx_engine::dense
