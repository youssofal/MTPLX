// Prompt-only substitution. A hash chooses candidates, never accepted ids.
// The index is owned by the slot, so joins and exits need no shared registry.
#pragma once

#include "batch_mtp.h"
#include <array>

namespace mtplx_engine::batch_mtp {

struct PromptIndex {
  static constexpr int span = 10;
  static constexpr uint64_t base = 1000003;
  nb::tuple prompt;
  std::vector<int> latest;
  std::vector<int> previous;

  explicit PromptIndex(nb::tuple ids)
      : prompt(std::move(ids)), latest(std::bit_ceil(prompt.size()), -1),
        previous(prompt.size(), -1) {
    uint64_t hash = 0, power = 1;
    std::array<uint64_t, span> ring{};
    for (int j = 0; j < span; ++j) power *= base;
    for (int i = 0; i + 1 < int(prompt.size()); ++i) {
      // The hash may wrap. Match all ten original integers before using it.
      auto next = uint64_t(nb::cast<int64_t>(prompt[i]));
      hash = hash * base + next - ring[i % span] * power;
      ring[i % span] = next;
      if (i + 1 < span) continue;
      auto& entry = latest[bucket(hash)];
      previous[i] = entry;
      entry = i;
    }
  }

  size_t bucket(uint64_t hash) const {
    return (hash ^ (hash >> 32)) & (latest.size() - 1);
  }

  bool find(nb::list history, int pending, int depth, int limit, int32_t* row) const {
    std::array<int, span> suffix;
    uint64_t hash = 0;
    for (int j = 0; j < span; ++j) {
      int t = j + 1 == span ? pending : nb::cast<int>(history[history.size() - (span - 1) + j]);
      if (t < 0 || t >= limit) return false;
      suffix[j] = t;
      hash = hash * base + t;
    }
    for (int i = latest[bucket(hash)]; i >= 0; i = previous[i]) {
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
};

inline nb::object copy_proposals(nb::tuple states, nb::tuple slots, int depth,
                                 int limit, bool shadow) {
  int n = int(slots.size());
  if (n < 1 || n > 16 || slots.size() != states.size() || depth < 1 || depth > 3)
    throw nb::value_error("MTP copy shape mismatch");
  std::array<int32_t, 64> ids{};
  std::array<bool, 16> hit{};
  int hits = 0;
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
      add(counts, "copy_indexed_tokens", int(prompt.size()));
    }
    auto& index = nb::cast<PromptIndex&>(extra["_batch_mtp_prompt"]);
    hit[i] = index.find(nb::borrow<nb::list>(committed), nb::cast<int>(extra["pending_token"]),
                        depth, limit, ids.data() + i * (depth + 1));
    hits += int(hit[i]);
    add(counts, "copy_probes", 1);
    add(counts, hit[i] ? "copy_matches" : "copy_misses", 1);
  }
  if (hits != n || shadow) {
    for (int i = 0; i < n; ++i)
      if (hit[i]) add(nb::cast<nb::dict>(slots[i].attr("metadata")["qwen4_mtp_receipt"]),
                      shadow ? "copy_shadow" : "copy_mixed", 1);
    return nb::none();
  }
  return nb::cast(mx::array(ids.data(), {n, depth + 1}, mx::int32));
}

} // namespace mtplx_engine::batch_mtp
