// The checked split round, including its SSD bridge. No Python objects here.
#pragma once

#include "executor.h"
#include "ple_ssd.h"
#include "mlx/transforms.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <stdexcept>

namespace mtplx_engine::batch_mtp {

inline constexpr int kMaxBatch = 64;
inline constexpr int kMaxCopyTokens = kMaxBatch * 4;

inline constexpr uint64_t full_batch_mask(int n) {
  return (n >= 64) ? ~uint64_t(0) : ((uint64_t(1) << n) - uint64_t(1));
}

// SSD execution already needs the draft ids. Hash from their shared buffer,
// respecting the two-token context and EOS reset even in a partially kept row.
// No Python/NumPy copy of the ids and no gather for a rejected suffix at commit.
inline mx::array gather(PleSsdTable& table, const mx::array& ids, const mx::array& prev,
                        const std::vector<int64_t>& mult, const std::vector<int64_t>& sizes,
                        const std::vector<int64_t>& offsets, int eos) {
  int h = int(sizes.size());
  if (ids.dtype() != mx::int32 || ids.ndim() != 2 || prev.dtype() != mx::int64 ||
      prev.ndim() != 2 || prev.shape(1) != 2 || prev.shape(0) != ids.shape(0) ||
      mult.size() != 3 || h < 2 || h % 2 || offsets.size() != sizes.size() ||
      *std::min_element(sizes.begin(), sizes.end()) <= 0 ||
      ids.shape(0) < 1 || ids.shape(0) > kMaxBatch || ids.shape(1) < 1 || ids.shape(1) > 4) {
    throw std::invalid_argument("MTP SSD n-gram shape mismatch");
  }
  int n = ids.shape(0), width = ids.shape(1);
  auto dtype = table.scales_dtype();
  if (dtype != PleDtype::kBF16 && dtype != PleDtype::kF16)
    throw std::invalid_argument("MTP SSD requires a BF16 or FP16 table");
  mx::array out({n, width, int(table.dim()) * h},
                dtype == PleDtype::kBF16 ? mx::bfloat16 : mx::float16, nullptr, {});
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (!ids.is_available() || !prev.is_available()) mx::eval(ids, prev);
  std::vector<uint64_t> rows;
  rows.reserve(n * width * h);
  for (int b = 0; b < n; ++b) {
    auto prior = prev.data<int64_t>() + b * prev.strides(0);
    uint64_t older = prior[0], last = prior[prev.strides(1)];
    for (int i = 0; i < width; ++i) {
      uint64_t x = ids.data<int32_t>()[b * ids.strides(0) + i * ids.strides(1)];
      uint64_t hash = (x * mult[0]) ^ (last * mult[1]);
      for (int j = 0; j < h; ++j) {
        if (j == h / 2) hash ^= (last == uint64_t(eos) ? uint64_t(eos) : older) * mult[2];
        int64_t rem = std::bit_cast<int64_t>(hash) % sizes[j];
        rows.push_back(uint64_t(rem < 0 ? rem + sizes[j] : rem) + uint64_t(offsets[j]));
      }
      older = last;
      last = x;
    }
  }
  table.gather_dequant_into(rows.data(), rows.size(), dtype, out.data<uint8_t>());
  out.set_status(mx::array::Status::available);
  return out;
}

// The SSD bridge already owns the completed draft's tiny shared-memory
// supports. Form fresh arrays so no replay output, view or pin is mutated.
// Untouched rows retain every bit of their original learned distribution.
inline void overlay(std::vector<mx::array>& draft, uint64_t mask, const mx::array& copy,
                    const std::vector<std::vector<int>>& groups, int limit) {
  if (copy.ndim() != 2 || copy.dtype() != mx::int32 || !copy.is_available() ||
      !copy.flags().row_contiguous || copy.shape(0) < 1 || copy.shape(0) > kMaxBatch ||
      copy.shape(1) < 2 || copy.shape(1) > 4)
    throw std::invalid_argument("Invalid copy rows");
  int n = copy.shape(0), width = copy.shape(1);
  const uint64_t full_mask = full_batch_mask(n);
  if (mask == 0ull || (mask & ~full_mask) != 0ull || groups.size() > size_t(n) ||
      draft.size() != 5 + 2 * groups.size() * (width - 1))
    throw std::invalid_argument("Invalid mixed draft layout");
  auto candidate = copy.data<int32_t>();
  const auto& tokens = draft[0];
  if (tokens.shape() != copy.shape() || tokens.dtype() != mx::int32 || !tokens.is_available())
    throw std::invalid_argument("Expected completed draft tokens");
  int32_t ids[kMaxCopyTokens];
  for (int b = 0; b < n; ++b) {
    auto row = tokens.data<int32_t>() + b * tokens.strides(0);
    const uint64_t bit = uint64_t(1) << b;
    if ((mask & bit) && candidate[b * width] != row[0])
      throw std::invalid_argument("Copy anchor mismatch");
    for (int j = 0; j < width; ++j)
      ids[b * width + j] = (mask & bit) ? candidate[b * width + j] : row[j * tokens.strides(1)];
  }
  draft[0] = mx::array(ids, {n, width}, mx::int32);
  int pos = 1;
  for (int step = 1; step < width; ++step) {
    for (const auto& rows : groups) {
      auto& tok = draft[pos++];
      auto& prob = draft[pos++];
      if (tok.ndim() != 2 || tok.shape() != prob.shape() || tok.dtype() != mx::int32 ||
          prob.dtype() != mx::float32 || !tok.is_available() || !prob.is_available() ||
          tok.shape(0) != int(rows.size()) || tok.shape(1) < 1 || tok.shape(1) > 256 ||
          tok.shape(1) > limit)
        throw std::invalid_argument("Expected completed sparse supports");
      int k = tok.shape(1);
      std::vector<int32_t> support(tok.size());
      std::vector<float> mass(tok.size());
      for (int i = 0; i < tok.shape(0); ++i) {
        int b = rows[i];
        if (b < 0 || b >= n) throw std::invalid_argument("Invalid sparse support row");
        for (int j = 0; j < k; ++j) {
          if (mask & (uint64_t(1) << b)) {
            support[i * k + j] = (ids[b * width + step] + j) % limit;
            mass[i * k + j] = float(j == 0);
          } else {
            support[i * k + j] = tok.data<int32_t>()[i * tok.strides(0) + j * tok.strides(1)];
            mass[i * k + j] = prob.data<float>()[i * prob.strides(0) + j * prob.strides(1)];
          }
        }
      }
      tok = mx::array(support.data(), tok.shape(), mx::int32);
      prob = mx::array(mass.data(), prob.shape(), mx::float32);
    }
  }
}

using Inputs = std::vector<const mx::array*>;

struct Step {
  std::string reason;
  bool drafted = false;
  RunStats draft, verify;
  uint64_t bridge_ns = 0;
  std::vector<mx::array> outputs;
};

// The all-copy tape (inputs.size() == 7) consumes candidate ids and the
// previous hidden state directly. The AR SSD tape (inputs.size() == 3) skips
// the draft head and consumes only (cursor, meta, draws, aux, target, extra).
template <class Executor, class Tape, class Gather>
Step replay_copy(Executor& engine, Tape& verify, RunOptions options, const Inputs& inputs,
                 const mx::array& meta, const Inputs& target, const mx::array& ids, Gather&& gather,
                 const Inputs& extra = {}) {
  const bool ar_mode = inputs.size() == 3;
  if ((!ar_mode && inputs.size() != 7) ||
      verify.inputs.size() != (ar_mode ? 4 : 10) + target.size() + extra.size() ||
      verify.outputs.size() != (ar_mode ? 4 : 8) + target.size())
    throw std::invalid_argument("MTP copy program layout mismatch");
  Step step;
  auto start = std::chrono::steady_clock::now();
  auto aux = gather(ids);
  Inputs args;
  args.reserve(verify.inputs.size());
  if (ar_mode) {
    args.push_back(inputs[0]);
    args.push_back(&meta);
    args.push_back(inputs[2]);
    args.push_back(&aux);
  } else {
    args.push_back(inputs[0]);
    args.push_back(&meta);
    args.push_back(inputs[2]);
    args.push_back(&ids);
    args.push_back(inputs[1]);
    args.push_back(&aux);
    args.insert(args.end(), inputs.begin() + 3, inputs.end());
  }
  args.insert(args.end(), target.begin(), target.end());
  args.insert(args.end(), extra.begin(), extra.end());
  step.bridge_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start).count();
  options.patient_default_floor = true;
  step.outputs.reserve(verify.outputs.size());
  step.reason = engine.run(verify, args, &step.outputs, options);
  if (step.reason.empty()) {
    step.verify = engine.last();
  } else {
    step.outputs.clear();
    step.outputs.push_back(std::move(aux));
  }
  return step;
}

inline bool same_view(const mx::array& a, const mx::array& b) {
  if (a.buffer().ptr() != b.buffer().ptr() || a.offset() != b.offset() ||
      a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
  // As in the executor, a survivor's singleton strides address no elements.
  for (size_t d = 0; d < a.ndim(); ++d)
    if (a.shape(d) > 1 && a.strides(d) != b.strides(d)) return false;
  return true;
}

// One indivisible scheduler step. The executor checks actual layout, alias,
// ownership, queue and buffer bounds at BOTH launches, including relocated
// draft banks. Only an unsubmitted verifier can resume at the SSD boundary.
template <class Executor, class Tape, class Bridge>
Step replay(Executor& engine, Tape& draft, Tape& verify, RunOptions first, RunOptions last,
            const Inputs& inputs, const mx::array& meta, const Inputs& target, Bridge&& bridge,
            const Inputs& extra = {}, size_t draft_extra = 0) {
  // The last `draft_extra` of `extra` say where the draft head's pages are:
  // both launches read them.
  if (inputs.size() != 7 || draft_extra > extra.size() ||
      draft.inputs.size() != inputs.size() + draft_extra || draft.outputs.size() < 5 ||
      verify.inputs.size() != 4 + draft.outputs.size() + target.size() + extra.size() ||
      verify.outputs.size() != 8 + target.size())
    throw std::invalid_argument("MTP split program layout mismatch");
  Step step;
  first.patient_default_floor = last.patient_default_floor = true;
  std::vector<mx::array> proposed;
  proposed.reserve(draft.outputs.size());
  Inputs head = inputs;
  head.insert(head.end(), extra.end() - draft_extra, extra.end());
  step.reason = engine.run(draft, head, &proposed, first);
  if (!step.reason.empty()) return step;
  step.drafted = true;
  step.draft = engine.last();
  auto start = std::chrono::steady_clock::now();
  auto aux = bridge(proposed);
  Inputs args{inputs[0], &meta, inputs[2], &aux};
  args.reserve(verify.inputs.size());
  for (size_t j = 0; j < proposed.size(); ++j) {
    auto& out = proposed[j];
    const int i = draft.outputs[j].alias_input;
    // A returned view would make its source look shared. Drop that view
    // only for exact aliases and keep passing the original sole owner.
    if (i >= 3 && same_view(out, *inputs[i])) {
      args.push_back(inputs[i]);
      auto release = std::move(out);
    } else {
      args.push_back(&out);
    }
  }
  args.insert(args.end(), target.begin(), target.end());
  args.insert(args.end(), extra.begin(), extra.end());
  step.bridge_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start).count();
  step.outputs.reserve(verify.outputs.size());
  step.reason = engine.run(verify, args, &step.outputs, last);
  if (step.reason.empty()) {
    step.verify = engine.last();
  } else {
    // The caller classifies fatal errors before touching any of these.
    step.outputs.clear();
    for (size_t i = 3; i < 4 + proposed.size(); ++i) step.outputs.push_back(*args[i]);
  }
  return step;
}

} // namespace mtplx_engine::batch_mtp
