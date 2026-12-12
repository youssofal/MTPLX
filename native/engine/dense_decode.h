// Host half of the sampled dense Metal round. The GPU predicts the draws.
// Only a prefix confirmed with the original FP64 uniforms can feed another round.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace mtplx_engine::dense {

constexpr int k = 20;
constexpr double nucleus = 0.95;
constexpr int max_depth = 3;

// Same pairwise reduction as the contiguous NumPy float64 sum for 1..20
// entries. The order matters at a nucleus or residual sampling boundary.
inline double sum(const double* p, int n) {
  double s = 0;
  int i = 0;
  if (n >= 8) {
    double lanes[8];
    std::copy_n(p, 8, lanes);
    i = 8;
    if (n >= 16) {
      for (int j = 0; j < 8; ++j) lanes[j] += p[8 + j];
      i = 16;
    }
    s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
        ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
  }
  for (; i < n; ++i) s += p[i];
  return s;
}

struct Support {
  const uint32_t* ids;
  const float* values;
  const float* probs;
};

struct Row {
  int n = 0;
  int32_t ids[k];
  double probs[k];

  bool normalize() {
    double total = sum(probs, n);
    if (!(total > 0 && std::isfinite(total))) return false;
    for (int i = 0; i < n; ++i) probs[i] /= total;
    return true;
  }

  bool read(Support src, int vocab, std::span<const int32_t> table = {}) {
    struct Item { int32_t id; float score; double mass; };
    Item items[k];
    for (int j = 0; j < k; ++j) {
      uint32_t pos = src.ids[j];
      if (!table.empty() && pos >= table.size()) return false;
      int32_t id = table.empty() ? int32_t(pos) : table[pos];
      if (id < 0 || id >= vocab || !std::isfinite(src.values[j]) ||
          !std::isfinite(src.probs[j]) || src.probs[j] < 0) return false;
      items[j] = {id, src.values[j], src.probs[j]};
    }
    std::sort(items, items + k, [](auto a, auto b) {
      return a.score != b.score ? a.score > b.score : a.id < b.id;
    });
    double prefix = 0, kept[k] = {};
    for (auto item : items) {
      if (prefix >= nucleus) break;
      prefix += item.mass;
      if (item.mass > 0) {
        kept[n] = item.mass;
        items[n++] = item;
      }
    }
    // The target normalizes its fixed width row. The compact proposal
    // discards zero mass first and then constructs a SparseDistribution.
    double total = sum(kept, table.empty() ? k : n);
    if (!(total > 0)) return false;
    std::sort(items, items + n, [](auto a, auto b) { return a.id < b.id; });
    for (int j = 0; j < n; ++j) {
      ids[j] = items[j].id;
      probs[j] = items[j].mass / total;
    }
    return table.empty() || normalize();
  }

  double probability(int32_t id) const {
    for (int i = 0; i < n; ++i) if (ids[i] == id) return probs[i];
    return 0;
  }

  int32_t pick(double u) const {
    double total = 0, prefix = 0;
    for (int i = 0; i < n; ++i) total += probs[i];
    for (int i = 0; i < n; ++i) {
      prefix += probs[i];
      if (u < prefix / total) return ids[i];
    }
    return ids[n - 1];
  }

  int32_t correction(const Row& q, double u) {
    normalize();  // BatchedSparseDistributions.to_distribution
    Row residual;
    for (int i = 0; i < n; ++i) {
      double d = probs[i] - q.probability(ids[i]);
      if (d > 0) {
        residual.ids[residual.n] = ids[i];
        residual.probs[residual.n++] = d;
      }
    }
    if (!residual.normalize()) return pick(u);
    residual.normalize();  // SparseDistribution on the positive residual
    return residual.pick(u);
  }
};

// Only the lossless depth-2/3 prior-cost policy. Other policies keep their
// own planner. A width forecast never authorizes commit: check the actual
// second-row confidence, including periodic full-width exploration.
struct Policy {
  int cycles = 0, warm = 0, interval = 0;
  bool adaptive = false, measured_third = false;
  double alpha = 0, required = 0, center = 0, scale = 1, weight = 0;
  std::array<double, max_depth> rate{};

  int depth(double factor) const {
    if (!adaptive || !measured_third || cycles < warm ||
        (interval > 0 && cycles > 0 && cycles % interval == 0)) return 3;
    double expected = rate[0] * rate[1] * rate[2] * factor;
    return std::clamp(expected, 0., 0.999) >= required ? 3 : 2;
  }

  void observe(int attempted, int accepted) {
#pragma clang fp contract(off)
    ++cycles;
    measured_third |= attempted == 3;
    for (int i = 0; i < attempted && i <= accepted; ++i)
      rate[i] = (1. - alpha) * rate[i] + alpha * double(i < accepted);
  }
};

struct Decision {
  std::array<int32_t, max_depth> drafts{};
  int accepted = 0, anchor = 0;
  std::array<double, max_depth> alphas{};
  double margin = 0, top = 0;
  int chosen = 0;
};

// Inputs are the unfiltered top-k reads, never the GPU's proposed verdict.
// 'planned' draws were reserved by the draft chain even when the policy
// stopped after its second row.
inline const char* confirm(
    const Support* proposals, const Support* targets, const uint32_t* reach,
    const double* uniforms, int depth, int planned, int vocab,
    std::span<const int32_t> table, const Policy& policy, Decision& result) {
#pragma clang fp contract(off)
  Row q[max_depth], p[max_depth + 1];
  for (int i = 0; i < depth; ++i) {
    if (!q[i].read(proposals[i], vocab, table)) return "draft_support";
    result.drafts[i] = q[i].pick(uniforms[i]);
  }
  result.chosen = depth;
  if (policy.adaptive) {
    auto second = proposals[1];
    double hi = -INFINITY, lo = -INFINITY, mass[k], best = 0;
    for (int j = 0; j < k; ++j) {
      double value = second.values[j];
      mass[j] = second.probs[j];
      if (value >= hi) { lo = hi; hi = value; best = mass[j]; }
      else if (value > lo) lo = value;
    }
    result.margin = hi - lo;
    result.top = best / sum(mass, k);
    double scaled = (result.margin - policy.center) / std::max(policy.scale, 1e-6);
    double factor = 1. + policy.weight * (0.75 * std::tanh(scaled) + 0.25 * (2. * result.top - 1.));
    result.chosen = policy.depth(std::clamp(factor, 0.25, 1.75));
    if (result.chosen != depth) return "adaptive_width";
  }
  for (int i = 0; i <= depth; ++i) {
    if (reach[i] >= 4 * k) return "cutoff_ties";
    if (!p[i].read(targets[i], vocab)) return "target_support";
  }
  const double* draws = uniforms + planned;
  for (int i = 0; i < depth; ++i) {
    auto token = result.drafts[i];
    double denom = q[i].probability(token);
    double alpha = std::min(1., p[i].probability(token) / denom);
    result.alphas[i] = alpha;
    if (draws[i] > alpha) {
      result.accepted = i;
      result.anchor = p[i].correction(q[i], draws[i + 1]);
      return nullptr;
    }
  }
  result.accepted = depth;
  result.anchor = p[depth].pick(draws[depth]);
  return nullptr;
}

// A conservative front end to the existing exact prompt/self-copy indexes.
// Every match of length >= 4 must repeat the last four IDs. Hash collisions
// only return to the exact indexes earlier. Storage stays fixed at 128 KiB.
class CopyFrontier {
 public:
  bool push(uint32_t token) {
    tail_[seen_++ % 4] = token;
    if (seen_ < 4) return false;
    uint64_t hash = 0;
    for (int i = 0; i < 4; ++i) hash = (hash ^ tail_[(seen_ + i) % 4]) * 0x9e3779b97f4a7c15ull;
    uint32_t slot = hash >> 44;
    uint64_t mask = 1ull << (slot & 63);
    auto& word = bits_[slot / 64];
    bool hit = word & mask;
    word |= mask;
    return hit;
  }

 private:
  uint32_t tail_[4] = {}, seen_ = 0;
  uint64_t bits_[16384] = {};
};

}  // namespace mtplx_engine::dense
