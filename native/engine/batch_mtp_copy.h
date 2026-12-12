// Prompt-only substitution. A hash chooses candidates, never accepted ids.
// The index is owned by the slot, so joins and exits need no shared registry.
#pragma once

#include "batch_mtp.h"
#include <array>

namespace mtplx_engine::batch_mtp {

struct PromptIndex {
  static constexpr int span = 10;
  static constexpr uint64_t base = 1000003;
  static constexpr int chunk = 2048;
  struct Chain { int first = -1, last = -1; };
  nb::tuple prompt;
  std::vector<Chain> chains;
  std::vector<int> next;
  std::array<uint64_t, span> ring{};
  uint64_t hash = 0, power = 1;
  int run = 0, indexed_limit = 0;

  explicit PromptIndex(nb::tuple ids)
      : prompt(std::move(ids)), chains(std::min<size_t>(std::bit_ceil(prompt.size()), 65536)) {
    next.reserve(prompt.size());
    for (int j = 0; j < span; ++j) power *= base;
  }

  // Start with the latest tool output. Bound both construction and collision
  // work per probe, including long repeated image pads, without truncating
  // the searchable prompt or splitting matches at chunk boundaries.
  int extend(int limit) {
    if (indexed_limit && limit > indexed_limit) {
      std::fill(chains.begin(), chains.end(), Chain{});
      next.clear();
      run = 0;
      hash = 0;
    }
    indexed_limit = std::max(indexed_limit, limit);
    int n = int(prompt.size()), before = int(next.size());
    for (int j = before; j < std::min(n, before + chunk); ++j) {
      next.push_back(-1);
      auto t = nb::cast<int64_t>(prompt[n - 1 - j]);
      if (t < 0 || t >= indexed_limit) {
        run = 0;
        hash = 0;
        continue;
      }
      hash = hash * base + t;
      if (run >= span) hash -= ring[run % span] * power;
      ring[run++ % span] = t;
      if (run < span) continue;
      auto& chain = chains[bucket(hash)];
      if (chain.first < 0) chain.first = j;
      else next[chain.last] = j;
      chain.last = j;
    }
    return int(next.size()) - before;
  }

  size_t bucket(uint64_t hash) const {
    return (hash ^ (hash >> 32)) & (chains.size() - 1);
  }

  bool find(nb::list history, int pending, int depth, int limit, int32_t* row,
            int trailing = 0) const {
    std::array<int, span> suffix;
    uint64_t hash = 0;
    for (int j = span - 1; j >= 0; --j) {
      int t = j + 1 == span ? pending :
          nb::cast<int>(history[history.size() - trailing - (span - 1) + j]);
      if (t < 0 || t >= limit) return false;
      suffix[j] = t;
      hash = hash * base + t;
    }
    int remaining = 32;
    for (int node = chains[bucket(hash)].first; node >= 0 && remaining--; node = next[node]) {
      int i = int(prompt.size()) - 1 - node + span - 1;
      if (i + depth >= int(prompt.size())) continue;
      int j = 0;
      for (; j < span && nb::cast<int64_t>(prompt[i - span + 1 + j]) == suffix[j]; ++j) {}
      if (j != span) continue;
      row[0] = pending;
      for (j = 1; j <= depth; ++j) {
        auto t = nb::cast<int64_t>(prompt[i + j]);
        if (t < 0 || t >= limit) break;
        row[j] = int(t);
      }
      if (j > depth) return true;
    }
    return false;
  }

  // Solo DFlash2 keeps the anchor in tokens. Preserve the neural support's
  // width and layout so a hit can reuse the very same sealed verifier.
  nb::object block(nb::list tokens, int width, int limit, int support) {
    if ((width != 4 && width != 8) || support < 0 || support > 64 || limit < support)
      throw nb::value_error("Invalid block copy shape");
    if (tokens.size() < span) return nb::none();
    extend(limit);
    int32_t ids[8];
    int depth = width - 1, anchor = nb::cast<int>(tokens[tokens.size() - 1]);
    if (!find(tokens, anchor, depth, limit, ids, 1)) return nb::none();
    nb::list drafts;
    for (int i = 1; i <= depth; ++i) drafts.append(ids[i]);
    mx::array input(ids, {1, width}, mx::int32);
    if (!support) return nb::make_tuple(drafts, input, nb::none(), nb::none());
    int32_t cand[7 * 64];
    float mass[7 * 64] = {};
    for (int i = 0; i < depth; ++i) {
      mass[i * support] = 1;
      for (int j = 0; j < support; ++j)
        cand[i * support + j] = (ids[i + 1] + j) % limit;
    }
    return nb::make_tuple(drafts, input, mx::array(cand, {depth, support}, mx::int32),
                          mx::array(mass, {depth, support}, mx::float32));
  }
};

inline nb::object copy_proposals(nb::tuple states, nb::tuple slots, int depth,
                                 int limit, bool shadow, bool mixed) {
  int n = int(slots.size());
  if (n < 1 || n > 16 || slots.size() != states.size() || depth < 1 || depth > 3)
    throw nb::value_error("MTP copy shape mismatch");
  std::array<int32_t, 64> ids{};
  int mask = 0;
  for (int i = 0; i < n; ++i) {
    auto extra = dict_attr(states[i], "extra");
    auto metadata = dict_attr(slots[i], "metadata");
    if (!metadata.contains("qwen4_mtp_receipt")) metadata["qwen4_mtp_receipt"] = nb::dict();
    auto counts = nb::cast<nb::dict>(metadata["qwen4_mtp_receipt"]);
    if (!limit) {
      add(counts, "copy_disabled", 1);
      continue;
    }
    auto prompt = nb::cast<nb::tuple>(slots[i].attr("prompt_ids"));
    auto committed = get(extra, "committed_tokens");
    if (nb::cast<int>(slots[i].attr("tokens_generated")) < PromptIndex::span ||
        int(prompt.size()) < PromptIndex::span + depth || !nb::isinstance<nb::list>(committed) ||
        nb::len(committed) < PromptIndex::span - 1) {
      add(counts, "copy_short", 1);
      continue;
    }
    if (!extra.contains("_batch_mtp_prompt")) {
      extra["_batch_mtp_prompt"] = nb::cast(PromptIndex(prompt));
    }
    auto& index = nb::cast<PromptIndex&>(extra["_batch_mtp_prompt"]);
    if (int added = index.extend(limit)) add(counts, "copy_indexed_tokens", added);
    bool hit = index.find(nb::borrow<nb::list>(committed), nb::cast<int>(extra["pending_token"]),
                          depth, limit, ids.data() + i * (depth + 1));
    if (hit) mask |= 1 << i;
    add(counts, "copy_probes", 1);
    add(counts, hit ? "copy_matches" : "copy_misses", 1);
  }
  if (!mask) return nb::none();
  if (mask != (1 << n) - 1 || shadow) {
    for (int i = 0; i < n; ++i)
      if (mask & (1 << i)) add(nb::cast<nb::dict>(slots[i].attr("metadata")["qwen4_mtp_receipt"]),
                               shadow ? "copy_shadow" : "copy_mixed", 1);
    if (!mixed || shadow) return nb::none();
    return nb::make_tuple(mask, mx::array(ids.data(), {n, depth + 1}, mx::int32));
  }
  return nb::cast(mx::array(ids.data(), {n, depth + 1}, mx::int32));
}

// The SSD bridge already owns the completed draft's tiny shared-memory
// supports. Form fresh arrays so no replay output, view or pin is mutated.
// Untouched rows retain every bit of their original learned distribution.
inline nb::list overlay(nb::sequence draft, int mask, const mx::array& copy,
                        nb::tuple groups, int limit) {
  if (copy.ndim() != 2 || copy.dtype() != mx::int32 || !copy.is_available() ||
      !copy.flags().row_contiguous || copy.shape(0) < 1 || copy.shape(0) > 16 ||
      copy.shape(1) < 2 || copy.shape(1) > 4)
    throw nb::value_error("Invalid copy rows");
  int n = copy.shape(0), width = copy.shape(1);
  if (mask <= 0 || mask >= (1 << n) || groups.size() > size_t(n) ||
      nb::len(draft) != 5 + 2 * groups.size() * (width - 1))
    throw nb::value_error("Invalid mixed draft layout");
  auto candidate = copy.data<int32_t>();
  auto tokens = nb::cast<mx::array>(draft[0]);
  if (tokens.shape() != copy.shape() || tokens.dtype() != mx::int32 || !tokens.is_available())
    throw nb::value_error("Expected completed draft tokens");
  int32_t ids[64];
  for (int b = 0; b < n; ++b) {
    auto row = tokens.data<int32_t>() + b * tokens.strides(0);
    if ((mask & (1 << b)) && candidate[b * width] != row[0])
      throw nb::value_error("Copy anchor mismatch");
    for (int j = 0; j < width; ++j)
      ids[b * width + j] = mask & (1 << b) ? candidate[b * width + j] : row[j * tokens.strides(1)];
  }
  nb::list result;
  result.append(mx::array(ids, {n, width}, mx::int32));
  int pos = 1;
  for (int step = 1; step < width; ++step) {
    for (auto group : groups) {
      auto rows = nb::cast<nb::tuple>(group);
      auto tok = nb::cast<mx::array>(draft[pos++]);
      auto prob = nb::cast<mx::array>(draft[pos++]);
      if (tok.ndim() != 2 || tok.shape() != prob.shape() || tok.dtype() != mx::int32 ||
          prob.dtype() != mx::float32 || !tok.is_available() || !prob.is_available() ||
          tok.shape(0) != int(rows.size()) || tok.shape(1) < 1 || tok.shape(1) > 256 ||
          tok.shape(1) > limit)
        throw nb::value_error("Expected completed sparse supports");
      int k = tok.shape(1);
      std::vector<int32_t> support(tok.size());
      std::vector<float> mass(tok.size());
      for (int i = 0; i < tok.shape(0); ++i) {
        int b = nb::cast<int>(rows[i]);
        if (b < 0 || b >= n) throw nb::value_error("Invalid sparse support row");
        for (int j = 0; j < k; ++j) {
          if (mask & (1 << b)) {
            support[i * k + j] = (ids[b * width + step] + j) % limit;
            mass[i * k + j] = float(j == 0);
          } else {
            support[i * k + j] = tok.data<int32_t>()[i * tok.strides(0) + j * tok.strides(1)];
            mass[i * k + j] = prob.data<float>()[i * prob.strides(0) + j * prob.strides(1)];
          }
        }
      }
      result.append(mx::array(support.data(), tok.shape(), mx::int32));
      result.append(mx::array(mass.data(), prob.shape(), mx::float32));
    }
  }
  return result;
}

} // namespace mtplx_engine::batch_mtp
