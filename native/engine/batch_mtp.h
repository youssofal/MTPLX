// One bounded exchange with the server's stream owner. Proposals, kept
// lengths and recurrent history stay in the compiled graph. Only the result
// packet is read to publish tokens and mirror logical offsets for churn.
#pragma once

#include "batch_mtp_step.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstring>
#include <limits>

namespace mtplx_engine::batch_mtp {
namespace nb = nanobind;
namespace mx = mlx::core;

inline float uniform(uint64_t seed, uint64_t pos, uint64_t channel) {
  uint64_t x = seed ^ ((pos + 1) * 0x9E3779B97F4A7C15ULL)
                    ^ ((channel + 1) * 0xD1B54A32D192ED03ULL);
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return float((x ^ (x >> 31)) >> 40) * 0x1p-24f;
}

inline nb::dict dict_attr(nb::handle obj, const char* attr) {
  return nb::cast<nb::dict>(obj.attr(attr));
}

inline nb::object get(nb::dict d, const char* key) {
  return d.contains(key) ? nb::borrow<nb::object>(d[key]) : nb::none();
}

inline bool emitted(nb::dict state) {
  return !state.contains("pending_token_emitted") || nb::cast<bool>(state["pending_token_emitted"]);
}

inline nb::tuple prepare(nb::tuple states, nb::tuple slots, int depth, nb::list target,
                         nb::list draft, nb::object carried, int bucket_n = 0,
                         int pad_offset_stride = 0) {
  int n = int(slots.size()), width = depth + 1, cols = 3;
  int out_n = bucket_n > 0 ? bucket_n : n;
  const bool draft_ok = (draft.size() == slots.size()) || (depth == 0 && draft.size() == 0);
  if (n < 1 || n > kMaxBatch || out_n < n || out_n > kMaxBatch ||
      (out_n > n && depth != 0) || depth < 0 || depth > 3 ||
      states.size() != slots.size() || target.size() != slots.size() || !draft_ok) {
    throw nb::value_error("MTP batch shape mismatch");
  }
  for (auto st : states) {
    auto stops = get(dict_attr(st, "extra"), "stop_token_ids");
    if (!stops.is_none()) cols = std::max(cols, 2 + int(nb::len(stops)));
  }
  std::vector<int32_t> meta(out_n * cols, -1), cursor(out_n * 4, 0);
  std::vector<float> draws(out_n * 3 * width, 0.0f);
  std::vector<mx::array> hidden;
  nb::list samplers;
  int rounds = std::numeric_limits<int>::max();
  for (int i = 0; i < n; ++i) {
    auto st = states[i], slot = slots[i];
    auto extra = dict_attr(st, "extra");
    if (nb::cast<int>(st.attr("slot_id")) != nb::cast<int>(slot.attr("slot_id")))
      throw nb::value_error("MTP slot order mismatch");
    auto pos = nb::cast<int64_t>(slot.attr("tokens_generated"));
    auto remaining = nb::cast<int64_t>(slot.attr("max_tokens")) - pos;
    if (remaining < 1) throw nb::value_error("MTP slot has no remaining budget");
    rounds = std::min(rounds, nb::cast<int>(slot.attr("decode_rounds_run")));
    samplers.append(get(dict_attr(slot, "metadata"), "sampler"));
    auto rng = nb::getattr(slot, "rng", nb::none());
    auto value = nb::getattr(rng, "seed", nb::none());
    uint64_t seed = value.is_none() ? 0 : PyLong_AsUnsignedLongLongMask(value.ptr());
    if (PyErr_Occurred()) throw nb::python_error();
    for (int ch = 0; ch < 3; ++ch)
      for (int j = 0; j < width; ++j)
        draws[(3 * i + ch) * width + j] = uniform(seed, pos + j, ch);
    meta[cols * i] = int(std::min<int64_t>(remaining, width + 1));
    meta[cols * i + 1] = emitted(extra);
    auto stops = get(extra, "stop_token_ids");
    if (!stops.is_none()) {
      int j = 2;
      for (auto tok : stops) meta.at(i * cols + j++) = nb::cast<int32_t>(tok);
    }
    if (carried.is_none()) {
      cursor[4 * i] = nb::cast<int32_t>(extra["pending_token"]);
      cursor[4 * i + 1] = nb::cast<int32_t>(target[i]);
      cursor[4 * i + 2] = draft.size() ? nb::cast<int32_t>(draft[i]) : 0;
      cursor[4 * i + 3] = nb::cast<int32_t>(nb::getattr(slot, "rope_delta", nb::int_(0)));
      if (depth > 0) hidden.push_back(nb::cast<mx::array>(extra["pending_widened"]));
    }
  }
  // Inactive padded AR lanes (b in [n, out_n)): budget=0 signals inactive,
  // dummy token 0, offset_delta=0, sampler cloned from lane 0 so sampler
  // groups and compiled bucket geometry stay pinned across tail drain.
  nb::object pad_sampler = samplers[0];
  for (int i = n; i < out_n; ++i) {
    meta[cols * i] = 0;
    meta[cols * i + 1] = 0;
    samplers.append(pad_sampler);
    if (carried.is_none()) {
      cursor[4 * i] = 0;
      cursor[4 * i + 1] = pad_offset_stride > 0 ? pad_offset_stride * (i - n) : 0;
      cursor[4 * i + 2] = 0;
      cursor[4 * i + 3] = 0;
    }
  }
  if (carried.is_none()) {
    nb::object h_out = depth > 0 ? nb::cast(mx::concatenate(std::move(hidden), 0)) : nb::none();
    carried = nb::make_tuple(mx::array(cursor.data(), {out_n, 4}, mx::int32), std::move(h_out));
  }
  return nb::make_tuple(carried, mx::array(meta.data(), {out_n, cols}, mx::int32),
                        mx::array(draws.data(), {out_n, 3, width}, mx::float32),
                        nb::tuple(samplers), rounds);
}

// Bind existing array objects, never copy a KV slab. Installing the returned
// arrays before evaluation lets MLX donate the private input banks.
constexpr const char* banks[] = {"keys", "values", "raw_keys", "pooled"};
constexpr const char* paged_banks[] = {"k_pages", "v_pages", "raw_pages", "pooled_pages"};

inline bool is_paged_entry(nb::handle entry) {
  return nb::hasattr(entry, "is_paged") && nb::cast<bool>(entry.attr("is_paged"));
}

inline void feed(nb::list inputs, nb::list cache) {
  for (auto entry : cache) {
    if (nb::hasattr(entry, "offsets")) {
      const auto& names = is_paged_entry(entry) ? paged_banks : banks;
      for (auto name : names) inputs.append(entry.attr(name));
    } else {
      for (auto leaf : entry.attr("cache")) inputs.append(leaf);
    }
  }
}

template <class At>
inline int install_leaves(int index, nb::list cache, At at) {
  for (auto entry : cache) {
    if (nb::hasattr(entry, "offsets")) {
      const auto& names = is_paged_entry(entry) ? paged_banks : banks;
      for (auto name : names) entry.attr(name) = at(index++);
    } else {
      auto leaves = nb::cast<nb::list>(entry.attr("cache"));
      for (size_t i = 0; i < leaves.size(); ++i) leaves[i] = at(index++);
    }
  }
  return index;
}

inline int install(nb::sequence outputs, int index, nb::list cache) {
  return install_leaves(index, cache, [&](int j) { return outputs[j]; });
}

inline void advance(nb::list cache, const int32_t* packet, int stride, int n) {
  for (auto entry : cache) {
    if (!nb::hasattr(entry, "offsets")) continue;
    auto off = nb::cast<nb::list>(entry.attr("offsets"));
    auto pooled = nb::cast<nb::list>(entry.attr("pooled_lens"));
    int ratio = nb::cast<int>(entry.attr("ratio"));
    const int lim = std::min<int>(n, int(off.size()));
    for (int i = 0; i < lim; ++i) {
      int next = nb::cast<int>(off[i]) + packet[i * stride + 1];
      off[i] = next;
      pooled[i] = next / ratio;
    }
  }
}

inline void add(nb::dict counts, const char* key, int64_t delta) {
  counts[key] = delta + (counts.contains(key) ? nb::cast<int64_t>(counts[key]) : 0);
}

// A contiguous slice can still own the whole batch allocation. Only rows
// destined for a terminal snapshot need an independent, materialized buffer.
inline mx::array terminal_logits(const mx::array& logits, int row, int token) {
  if (token >= logits.shape(1)) throw nb::value_error("Invalid MTP logits row");
  if (!logits.is_available()) mx::eval(logits);
  const size_t bytes = logits.itemsize(), n = logits.shape(2);
  const auto* src = logits.data<uint8_t>() + bytes * (row * logits.strides(0) + token * logits.strides(1));
  mx::array out(mx::allocator::malloc(bytes * n), {1, 1, int(n)}, logits.dtype());
  auto* dst = out.data<uint8_t>();
  if (logits.strides(2) == 1) {
    std::memcpy(dst, src, bytes * n);
  } else {
    for (size_t j = 0; j < n; ++j)
      std::memcpy(dst + j * bytes, src + j * logits.strides(2) * bytes, bytes);
  }
  return out;
}

inline nb::tuple publish(nb::tuple states, nb::tuple slots, nb::list target, nb::list draft,
                         const mx::array& packet, const mx::array& hidden, const mx::array& logits,
                         nb::handle result_type, nb::tuple reasons, nb::dict stages,
                         uint64_t mixed_mask = 0ull, uint64_t active_mask = 0ull) {
  int n = int(slots.size());
  if (n < 1 || n > kMaxBatch || states.size() != slots.size() || packet.dtype() != mx::int32 ||
      packet.ndim() != 2 || packet.shape(0) < n || packet.shape(0) > kMaxBatch ||
      packet.shape(1) < 6 || packet.shape(1) > 9 ||
      !packet.is_available() || !packet.flags().row_contiguous || reasons.size() != 4 ||
      hidden.ndim() != 3 || hidden.shape(0) != packet.shape(0) ||
      logits.ndim() != 3 || logits.shape(0) != packet.shape(0))
    throw nb::value_error("Invalid MTP result packet");
  const int n_rows = packet.shape(0);
  const int stride = packet.shape(1), k = stride - 6;
  const uint64_t amask = active_mask ? active_mask : full_batch_mask(n);
  if (n_rows > n && k != 0)
    throw nb::value_error("Bucketed padded rows are supported for AR (depth=0) only");
  if ((amask & ~full_batch_mask(n_rows)) != 0ull)
    throw nb::value_error("Invalid MTP active_mask");
  auto raw = packet.data<int32_t>();
  for (int i = 0; i < n_rows; ++i) {
    auto p = raw + i * stride;
    if (amask & (uint64_t(1) << i)) {
      if (p[0] < 0 || p[0] > k || p[1] < 1 || p[1] > p[0] + 1 ||
          p[2] < 0 || p[2] > p[0] + 1 || p[3] < 0 || p[3] > 2 || p[4] < 0)
        throw nb::value_error("Invalid MTP accepted prefix");
    } else {
      if (p[0] != 0 || p[1] != 0 || p[2] != 0 || p[3] != -1)
        throw nb::value_error("Invalid inactive padded packet row");
    }
  }
  advance(target, raw, stride, n);
  if (k > 0 && draft.size() > 0) advance(draft, raw, stride, n);
  auto rows = mx::split(hidden, n_rows, 0);
  int accepted = 0;
  nb::list results;
  for (int i = 0; i < n; ++i) {
    auto p = raw + i * stride;
    auto slot = slots[i];
    auto extra = dict_attr(states[i], "extra");
    auto metadata = dict_attr(slot, "metadata");
    add(metadata, "qwen4_drafted_tokens", k);
    if (!metadata.contains("qwen4_mtp_receipt")) metadata["qwen4_mtp_receipt"] = nb::dict();
    auto receipt = nb::cast<nb::dict>(metadata["qwen4_mtp_receipt"]);
    for (auto [key, value] : stages) add(receipt, nb::cast<const char*>(key), nb::cast<int64_t>(value));
    add(receipt, "rounds", 1);
    if (k == 0) add(receipt, "ar_rounds", 1);
    add(receipt, "verified_tokens", k + 1);
    add(receipt, "accepted_before_stop", p[0]);
    auto ev = nb::getattr(slot, "cancel_event", nb::none());
    bool cancelled = !ev.is_none() && nb::cast<bool>(ev.attr("is_set")());
    int count = cancelled ? 0 : p[2];
    int reason = cancelled ? 3 : p[3];
    int kept = cancelled ? 0 : p[1] - 1;
    accepted += kept;
    add(receipt, "accepted_tokens", kept);
    bool substituted = (mixed_mask & (uint64_t(1) << i)) != 0ull;
    // A cancelled all-copy round still skipped the neural draft.
    if (cancelled && stages.contains("copy_rounds")) add(receipt, "copy_cancelled", 1);
    if (!cancelled && substituted) add(receipt, "copy_substitutions", 1);
    if (substituted || stages.contains("copy_rounds")) {
      add(receipt, "copy_drafted", cancelled ? 0 : k);
      add(receipt, "copy_accepted", kept);
      add(receipt, "copy_full", int(kept == k));
    }
    add(receipt, "committed_tokens", cancelled ? 0 : p[1]);
    add(receipt, "emitted_tokens", count);
    add(receipt, "cancelled", cancelled);
    nb::tuple out = nb::steal<nb::tuple>(PyTuple_New(count));
    if (!out.is_valid()) throw nb::python_error();
    if (!cancelled) {
      auto committed = get(extra, "committed_tokens");
      auto counts = get(extra, "token_counts");
      int first = emitted(extra) ? 0 : 1;
      if (nb::isinstance<nb::list>(committed))
        nb::borrow<nb::list>(committed).append(extra["pending_token"]);
      for (int j = 0; j < count; ++j) {
        nb::int_ token(p[5 + j]);
        PyTuple_SET_ITEM(out.ptr(), j, token.inc_ref().ptr());
        if (j >= first && j < first + kept && nb::isinstance<nb::list>(committed))
          nb::borrow<nb::list>(committed).append(token);
        if (nb::isinstance<nb::dict>(counts)) {
          auto hist = nb::borrow<nb::dict>(counts);
          hist[token] = hist.contains(token) ? nb::cast<int>(hist[token]) + 1 : 1;
        }
      }
      extra["pending_token"] = p[4];
      extra["pending_widened"] = nb::cast(std::move(rows[i]));
      if (k == 0) {
        extra["mtp_hidden_stale"] = true;
      } else if (extra.contains("mtp_hidden_stale")) {
        extra["mtp_hidden_stale"] = false;
      }
      if (reason && (!get(extra, "session_bank").is_none() ||
                     nb::cast<bool>(extra.attr("get")("capture_final_state", false)))) {
        extra["last_logits"] = terminal_logits(logits, i, p[1] - 1);
      }
    }
    results.append(result_type(slot.attr("slot_id"), count, kept, reason != 0,
                               reasons[reason], nb::none(), out));
  }
  return nb::make_tuple(results, accepted);
}

} // namespace mtplx_engine::batch_mtp
