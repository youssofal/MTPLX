// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0

#include "ple_ssd.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define MTPLX_PLE_ARM64_NEON 1
#else
#define MTPLX_PLE_ARM64_NEON 0
#endif

namespace mtplx_engine {
namespace {

constexpr size_t kSmallBatchStackLimit = 512;
constexpr size_t kSmallMincoreLimit = 512;
constexpr uint32_t kMaxConfigurableSmallMincoreLimit = 4096;
constexpr size_t kSmallBounceBytes = 32768;
constexpr size_t kMaxMincoreRunPages = 256; // 4 MiB @ 16 KiB pages
constexpr size_t kMincoreGapPages = 4;
constexpr size_t kPinChunkBytes = 32ull * 1024ull * 1024ull;
constexpr size_t kMaxIoWorkersSmall = 16;
constexpr size_t kMaxIoWorkersLarge = 32;
constexpr size_t kParallelScatterMinRows = 2048;
constexpr size_t kParallelWarmCopyMinRows = 1024;
constexpr size_t kParallelDequantMinRows = 256;
constexpr uint64_t kEmptySlotKey = std::numeric_limits<uint64_t>::max();

std::string to_lower_ascii(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

inline uint64_t now_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

inline bool checked_extent_end(
    uint64_t offset,
    uint64_t num_rows,
    uint64_t stride,
    uint64_t row_bytes,
    uint64_t* out_end) noexcept {
  if (num_rows == 0) {
    *out_end = offset;
    return true;
  }
  const unsigned __int128 span =
      static_cast<unsigned __int128>(num_rows - 1) * static_cast<unsigned __int128>(stride) +
      static_cast<unsigned __int128>(row_bytes);
  const unsigned __int128 end = static_cast<unsigned __int128>(offset) + span;
  if (end > std::numeric_limits<uint64_t>::max()) {
    return false;
  }
  *out_end = static_cast<uint64_t>(end);
  return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) {
    return false;
  }
  *out = a + b;
  return true;
}

inline size_t next_pow2(size_t n) noexcept {
  size_t cap = 16;
  while (cap < n) {
    cap <<= 1;
  }
  return cap;
}

inline uint64_t hash_row_id(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  return x;
}

std::string errno_message(const char* op, int err_num, uint64_t offset, size_t nbytes) {
  return std::string(op) + " failed at offset=" + std::to_string(offset) +
      " nbytes=" + std::to_string(nbytes) + ": " + std::strerror(err_num);
}

// Reliable pread handling EINTR and partial reads. Returns empty string on success.
std::string pread_full(int fd, uint8_t* dst, size_t nbytes, uint64_t offset) noexcept {
  size_t done = 0;
  while (done < nbytes) {
    const size_t want = nbytes - done;
    const off_t pos = static_cast<off_t>(offset + done);
    const ssize_t got = ::pread(fd, dst + done, want, pos);
    if (got > 0) {
      done += static_cast<size_t>(got);
      continue;
    }
    if (got == 0) {
      return "short pread (unexpected EOF) at offset=" + std::to_string(offset + done) +
          " remaining=" + std::to_string(want);
    }
    const int e = errno;
    if (e == EINTR) {
      continue;
    }
    return errno_message("pread", e, offset + done, want);
  }
  return {};
}

// Persistent blocking-I/O threadpool for parallel random pread bursts (QD16/QD32).
// Unlike GCD's global concurrent queue, worker threads are ready immediately
// without waiting for workqueue overcommit ticks, and the calling thread always
// participates as worker 0 (zero wakeup latency on single-span reads).
class PleIoPool {
 public:
  static constexpr size_t kMaxThreads = kMaxIoWorkersLarge;

  // Immortal singleton matching libdispatch global queue lifetime so process
  // exit never destroys mu_ while a detached stage_async block is running.
  static PleIoPool& instance() {
    static PleIoPool* pool = new PleIoPool();
    return *pool;
  }

  ~PleIoPool() = delete;
  PleIoPool(const PleIoPool&) = delete;
  PleIoPool& operator=(const PleIoPool&) = delete;

  template <typename Fn>
  void parallel_for(size_t count, size_t max_workers, Fn&& fn) {
    if (count == 0) {
      return;
    }
    const size_t workers = std::min(count, std::max<size_t>(1, max_workers));
    if (workers <= 1) {
      for (size_t i = 0; i < count; ++i) {
        fn(i);
      }
      return;
    }

    JobState job;
    job.run = [](void* raw, size_t idx) noexcept { (*static_cast<Fn*>(raw))(idx); };
    job.ctx = static_cast<void*>(&fn);
    job.count = count;
    job.helper_limit = std::min(workers - 1, kMaxThreads);

    bool queued = false;
    size_t wake_count = 0;
    bool wake_all = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      ensure_threads_locked(job.helper_limit);
      if (!threads_.empty()) {
        queue_.push_back(&job);
        queued = true;
        wake_count = std::min(job.helper_limit, threads_.size());
        wake_all = (wake_count >= threads_.size() && wake_count > 1);
      }
    }
    if (queued) {
      if (wake_all) {
        wake_cv_.notify_all();
      } else {
        for (size_t i = 0; i < wake_count; ++i) {
          wake_cv_.notify_one();
        }
      }
    }

    while (true) {
      const size_t idx = job.next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= count) {
        break;
      }
      fn(idx);
    }

    if (!queued) {
      return;
    }

    std::unique_lock<std::mutex> lk(mu_);
    erase_job_locked(&job);
    job.exhausted = true;
    if (job.active_helpers > 0) {
      job.caller_waiting = true;
      job.done_cv.wait(lk, [&]() { return job.active_helpers == 0; });
    }
  }

 private:
  struct JobState {
    void (*run)(void*, size_t) noexcept = nullptr;
    void* ctx = nullptr;
    size_t count = 0;
    size_t helper_limit = 0;
    size_t helpers_joined = 0;
    size_t active_helpers = 0;
    bool exhausted = false;
    bool caller_waiting = false;
    std::atomic<size_t> next_idx{0};
    std::condition_variable done_cv;
  };

  PleIoPool() = default;

  void ensure_threads_locked(size_t needed) {
    const size_t target = std::min(needed, kMaxThreads);
    while (threads_.size() < target) {
      try {
        threads_.emplace_back([this]() { worker_loop(); });
      } catch (const std::system_error&) {
        break;
      }
    }
  }

  void erase_job_locked(const JobState* job) noexcept {
    for (size_t i = 0; i < queue_.size(); ++i) {
      if (queue_[i] == job) {
        queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(i));
        return;
      }
    }
  }

  JobState* claim_job_locked() noexcept {
    while (!queue_.empty()) {
      JobState* j = queue_.front();
      if (j->exhausted || j->helpers_joined >= j->helper_limit) {
        queue_.erase(queue_.begin());
        continue;
      }
      ++j->helpers_joined;
      ++j->active_helpers;
      if (j->helpers_joined >= j->helper_limit) {
        queue_.erase(queue_.begin());
      }
      return j;
    }
    return nullptr;
  }

  void worker_loop() {
#if defined(__APPLE__)
    ::pthread_setname_np("mtplx-ple-io");
    ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      JobState* job = claim_job_locked();
      if (job == nullptr) {
        wake_cv_.wait(lk, [&]() { return !queue_.empty(); });
        continue;
      }
      lk.unlock();
      while (true) {
        const size_t idx = job->next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= job->count) {
          break;
        }
        job->run(job->ctx, idx);
      }
      lk.lock();
      job->exhausted = true;
      erase_job_locked(job);
      --job->active_helpers;
      if (job->active_helpers == 0 && job->caller_waiting) {
        job->done_cv.notify_one();
      }
    }
  }

  std::mutex mu_;
  std::condition_variable wake_cv_;
  std::vector<JobState*> queue_;
  std::vector<std::thread> threads_;
};

// Row-ID deduplication with inline stack scratch for <= 512 rows (0 heap allocs).
struct DedupPlan {
  uint64_t stack_unique[kSmallBatchStackLimit];
  uint32_t stack_inverse[kSmallBatchStackLimit];
  uint64_t stack_keys[kSmallBatchStackLimit * 2];
  uint32_t stack_vals[kSmallBatchStackLimit * 2];

  std::vector<uint64_t> heap_unique;
  std::vector<uint32_t> heap_inverse;
  std::vector<uint64_t> heap_keys;
  std::vector<uint32_t> heap_vals;

  uint64_t* unique_ids = nullptr;
  uint32_t* inverse = nullptr;
  size_t unique_count = 0;
  size_t total_count = 0;

  void build(const uint64_t* row_ids, size_t count, uint64_t num_rows) {
    total_count = count;
    unique_count = 0;
    if (count == 0) {
      return;
    }
    const size_t cap = next_pow2(count * 2);
    const size_t mask = cap - 1;
    uint64_t* keys = nullptr;
    uint32_t* vals = nullptr;

    if (count <= kSmallBatchStackLimit) {
      unique_ids = stack_unique;
      inverse = stack_inverse;
      keys = stack_keys;
      vals = stack_vals;
      std::memset(keys, 0xFF, cap * sizeof(uint64_t));
    } else {
      heap_unique.resize(count);
      heap_inverse.resize(count);
      heap_keys.assign(cap, kEmptySlotKey);
      heap_vals.resize(cap);
      unique_ids = heap_unique.data();
      inverse = heap_inverse.data();
      keys = heap_keys.data();
      vals = heap_vals.data();
    }

    size_t u = 0;
    for (size_t i = 0; i < count; ++i) {
      const uint64_t rid = row_ids[i];
      if (rid >= num_rows) {
        throw std::out_of_range(
            "PleSsdTable row_id out of bounds: " + std::to_string(rid) +
            " (num_rows=" + std::to_string(num_rows) + ")");
      }
      size_t slot = static_cast<size_t>(hash_row_id(rid)) & mask;
      while (true) {
        const uint64_t k = keys[slot];
        if (k == rid) {
          inverse[i] = vals[slot];
          break;
        }
        if (k == kEmptySlotKey) {
          const uint32_t uid = static_cast<uint32_t>(u++);
          keys[slot] = rid;
          vals[slot] = uid;
          unique_ids[uid] = rid;
          inverse[i] = uid;
          break;
        }
        slot = (slot + 1) & mask;
      }
    }
    unique_count = u;
  }
};

struct RowReadReq {
  uint64_t file_off;
  uint32_t uniq_idx;
};

struct PreadSpan {
  uint64_t start;
  uint64_t end;
  uint32_t first_idx;
  uint32_t count;
};

inline size_t build_coalesced_spans(
    const RowReadReq* sorted_cold,
    size_t cold_count,
    size_t row_bytes,
    unsigned page_shift,
    uint64_t coalesce_gap_bytes,
    uint64_t max_span_bytes,
    PreadSpan* out_spans) noexcept {
  if (cold_count == 0) {
    return 0;
  }
  size_t out_n = 0;
  uint64_t cur_start = sorted_cold[0].file_off;
  uint64_t cur_end = cur_start + row_bytes;
  uint32_t first = 0;
  for (size_t i = 1; i < cold_count; ++i) {
    const uint64_t off = sorted_cold[i].file_off;
    const uint64_t end = off + row_bytes;
    const bool same_page = (off >> page_shift) <= ((cur_end - 1) >> page_shift);
    const bool close_gap = (off <= cur_end) || ((off - cur_end) <= coalesce_gap_bytes);
    const uint64_t new_end = std::max(cur_end, end);
    if ((same_page || close_gap) && (new_end - cur_start) <= max_span_bytes) {
      cur_end = new_end;
    } else {
      out_spans[out_n++] = PreadSpan{cur_start, cur_end, first, static_cast<uint32_t>(i - first)};
      cur_start = off;
      cur_end = end;
      first = static_cast<uint32_t>(i);
    }
  }
  out_spans[out_n++] =
      PreadSpan{cur_start, cur_end, first, static_cast<uint32_t>(cold_count - first)};
  return out_n;
}

inline void execute_pread_spans_single(
    int fd,
    const RowReadReq* cold,
    const PreadSpan* spans,
    size_t span_count,
    size_t row_bytes,
    uint8_t* dst_unique) {
  if (span_count == 0) {
    return;
  }
  auto run_span = [&](const PreadSpan& sp) noexcept -> std::string {
    if (sp.count == 1) {
      const RowReadReq& req = cold[sp.first_idx];
      return pread_full(
          fd, dst_unique + static_cast<size_t>(req.uniq_idx) * row_bytes, row_bytes, req.file_off);
    }
    const size_t span_len = static_cast<size_t>(sp.end - sp.start);
    uint8_t stack_bounce[kSmallBounceBytes];
    std::vector<uint8_t> heap_bounce;
    uint8_t* buf = stack_bounce;
    if (span_len > kSmallBounceBytes) {
      try {
        heap_bounce.resize(span_len);
      } catch (const std::exception& e) {
        return std::string("bounce allocation failed: ") + e.what();
      }
      buf = heap_bounce.data();
    }
    std::string err = pread_full(fd, buf, span_len, sp.start);
    if (!err.empty()) {
      return err;
    }
    for (uint32_t k = 0; k < sp.count; ++k) {
      const RowReadReq& req = cold[sp.first_idx + k];
      const size_t delta = static_cast<size_t>(req.file_off - sp.start);
      std::memcpy(
          dst_unique + static_cast<size_t>(req.uniq_idx) * row_bytes, buf + delta, row_bytes);
    }
    return {};
  };

  if (span_count == 1) {
    std::string err = run_span(spans[0]);
    if (!err.empty()) {
      throw std::runtime_error("PleSsdTable: " + err);
    }
    return;
  }

  const size_t max_workers = (span_count >= 128) ? kMaxIoWorkersLarge : kMaxIoWorkersSmall;
  struct IoShared {
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
  } shared;

  PleIoPool::instance().parallel_for(span_count, max_workers, [&](size_t idx) noexcept {
    if (shared.failed.load(std::memory_order_relaxed)) {
      return;
    }
    std::string err = run_span(spans[idx]);
    if (!err.empty()) {
      if (!shared.failed.exchange(true, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lock(shared.err_mu);
        shared.first_err = std::move(err);
      }
    }
  });

  if (shared.failed.load(std::memory_order_acquire)) {
    throw std::runtime_error("PleSsdTable: " + shared.first_err);
  }
}

inline void scatter_rows(
    const uint8_t* src_unique,
    const uint32_t* inverse,
    size_t out_count,
    size_t row_bytes,
    uint8_t* dst_out) noexcept {
  if (out_count == 0 || row_bytes == 0 || dst_out == nullptr) {
    return;
  }
  if (out_count < kParallelScatterMinRows) {
    for (size_t i = 0; i < out_count; ++i) {
      std::memcpy(
          dst_out + i * row_bytes,
          src_unique + static_cast<size_t>(inverse[i]) * row_bytes,
          row_bytes);
    }
    return;
  }
  const size_t workers = std::min<size_t>(8, (out_count + 1023) / 1024);
  const size_t chunk = (out_count + workers - 1) / workers;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
  dispatch_apply(workers, q, ^(size_t w) {
    const size_t lo = w * chunk;
    const size_t hi = std::min(out_count, lo + chunk);
    for (size_t i = lo; i < hi; ++i) {
      std::memcpy(
          dst_out + i * row_bytes,
          src_unique + static_cast<size_t>(inverse[i]) * row_bytes,
          row_bytes);
    }
  });
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 scalar & ARM64 NEON conversions matching Metal mx.dequantize
// ---------------------------------------------------------------------------

inline float bf16_to_f32_scalar(uint16_t bits) noexcept {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
}

inline uint16_t f32_to_bf16_rtne_scalar(float v) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(uint32_t));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float f16_to_f32_scalar(uint16_t bits) noexcept {
#if MTPLX_PLE_ARM64_NEON
  float16_t h{};
  std::memcpy(&h, &bits, sizeof(uint16_t));
  return static_cast<float>(h);
#else
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
    if (mant != 0) u |= 0x00400000u;
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
#endif
}

inline uint16_t f32_to_f16_rtne_scalar(float v) noexcept {
#if MTPLX_PLE_ARM64_NEON
  const float16_t h = static_cast<float16_t>(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(uint16_t));
  return bits;
#else
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(uint32_t));
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) {
    return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));
  }
  if (abs_u >= 0x47800000u) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (abs_u < 0x38800000u) {
    const float shifted = std::abs(v) + 0.5f * std::ldexp(1.0f, 10 - 14);
    (void)shifted;
    // Subnormal RTNE fallback.
    if (abs_u < 0x33000000u) return sign;
    const uint32_t shift = 113u - (abs_u >> 23);
    const uint32_t sig = (abs_u & 0x007FFFFFu) | 0x00800000u;
    const uint32_t mask = (1u << (shift + 13u)) - 1u;
    const uint32_t half = 1u << (shift + 12u);
    const uint32_t rem = sig & mask;
    uint32_t q = sig >> (shift + 13u);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | q);
  }
  const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
  const uint32_t mant = (abs_u >> 13) & 0x03FFu;
  const uint32_t rem = abs_u & 0x1FFFu;
  uint32_t res = exp | mant;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
#endif
}

inline float load_meta_f32(const uint8_t* row, uint32_t group_idx, PleDtype dt) noexcept {
  if (dt == PleDtype::kBF16) {
    uint16_t raw = 0;
    std::memcpy(&raw, row + static_cast<size_t>(group_idx) * 2, 2);
    return bf16_to_f32_scalar(raw);
  }
  if (dt == PleDtype::kF16) {
    uint16_t raw = 0;
    std::memcpy(&raw, row + static_cast<size_t>(group_idx) * 2, 2);
    return f16_to_f32_scalar(raw);
  }
  float raw = 0.0f;
  std::memcpy(&raw, row + static_cast<size_t>(group_idx) * 4, 4);
  return raw;
}

inline void store_rounded_scalar(
    float val, PleDtype src_dt, PleDtype out_dt, uint8_t* out_ptr) noexcept {
  // Preserve intermediate rounding to src_dt (matching mx.dequantize(...).astype(out_dt)).
  if (src_dt == PleDtype::kBF16) {
    const uint16_t b = f32_to_bf16_rtne_scalar(val);
    if (out_dt == PleDtype::kBF16) {
      std::memcpy(out_ptr, &b, 2);
    } else if (out_dt == PleDtype::kF16) {
      const uint16_t h = f32_to_f16_rtne_scalar(bf16_to_f32_scalar(b));
      std::memcpy(out_ptr, &h, 2);
    } else {
      const float f = bf16_to_f32_scalar(b);
      std::memcpy(out_ptr, &f, 4);
    }
    return;
  }
  if (src_dt == PleDtype::kF16) {
    const uint16_t h = f32_to_f16_rtne_scalar(val);
    if (out_dt == PleDtype::kF16) {
      std::memcpy(out_ptr, &h, 2);
    } else if (out_dt == PleDtype::kBF16) {
      const uint16_t b = f32_to_bf16_rtne_scalar(f16_to_f32_scalar(h));
      std::memcpy(out_ptr, &b, 2);
    } else {
      const float f = f16_to_f32_scalar(h);
      std::memcpy(out_ptr, &f, 4);
    }
    return;
  }
  // src_dt == kF32
  if (out_dt == PleDtype::kF32) {
    std::memcpy(out_ptr, &val, 4);
  } else if (out_dt == PleDtype::kBF16) {
    const uint16_t b = f32_to_bf16_rtne_scalar(val);
    std::memcpy(out_ptr, &b, 2);
  } else {
    const uint16_t h = f32_to_f16_rtne_scalar(val);
    std::memcpy(out_ptr, &h, 2);
  }
}

#if MTPLX_PLE_ARM64_NEON
inline uint16x4_t f32x4_to_bf16_rtne(float32x4_t v) noexcept {
  const uint32x4_t u = vreinterpretq_u32_f32(v);
  const uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu));
  const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000u));
  const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
  const uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7FFFu), lsb)), 16);
  const uint32x4_t qnan = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040u));
  return vmovn_u32(vbslq_u32(is_nan, qnan, rounded));
}

inline void store_f32x16_neon(
    float32x4_t f0,
    float32x4_t f1,
    float32x4_t f2,
    float32x4_t f3,
    PleDtype src_dt,
    PleDtype out_dt,
    uint8_t* dst) noexcept {
  if (src_dt == PleDtype::kBF16) {
    const uint16x4_t b0 = f32x4_to_bf16_rtne(f0);
    const uint16x4_t b1 = f32x4_to_bf16_rtne(f1);
    const uint16x4_t b2 = f32x4_to_bf16_rtne(f2);
    const uint16x4_t b3 = f32x4_to_bf16_rtne(f3);
    if (out_dt == PleDtype::kBF16) {
      vst1q_u16(reinterpret_cast<uint16_t*>(dst), vcombine_u16(b0, b1));
      vst1q_u16(reinterpret_cast<uint16_t*>(dst + 16), vcombine_u16(b2, b3));
      return;
    }
    const float32x4_t r0 = vreinterpretq_f32_u32(vshll_n_u16(b0, 16));
    const float32x4_t r1 = vreinterpretq_f32_u32(vshll_n_u16(b1, 16));
    const float32x4_t r2 = vreinterpretq_f32_u32(vshll_n_u16(b2, 16));
    const float32x4_t r3 = vreinterpretq_f32_u32(vshll_n_u16(b3, 16));
    if (out_dt == PleDtype::kF16) {
      vst1q_f16(reinterpret_cast<float16_t*>(dst), vcombine_f16(vcvt_f16_f32(r0), vcvt_f16_f32(r1)));
      vst1q_f16(
          reinterpret_cast<float16_t*>(dst + 16), vcombine_f16(vcvt_f16_f32(r2), vcvt_f16_f32(r3)));
      return;
    }
    vst1q_f32(reinterpret_cast<float*>(dst), r0);
    vst1q_f32(reinterpret_cast<float*>(dst + 16), r1);
    vst1q_f32(reinterpret_cast<float*>(dst + 32), r2);
    vst1q_f32(reinterpret_cast<float*>(dst + 48), r3);
    return;
  }

  if (src_dt == PleDtype::kF16) {
    const float16x4_t h0 = vcvt_f16_f32(f0);
    const float16x4_t h1 = vcvt_f16_f32(f1);
    const float16x4_t h2 = vcvt_f16_f32(f2);
    const float16x4_t h3 = vcvt_f16_f32(f3);
    if (out_dt == PleDtype::kF16) {
      vst1q_f16(reinterpret_cast<float16_t*>(dst), vcombine_f16(h0, h1));
      vst1q_f16(reinterpret_cast<float16_t*>(dst + 16), vcombine_f16(h2, h3));
      return;
    }
    const float32x4_t r0 = vcvt_f32_f16(h0);
    const float32x4_t r1 = vcvt_f32_f16(h1);
    const float32x4_t r2 = vcvt_f32_f16(h2);
    const float32x4_t r3 = vcvt_f32_f16(h3);
    if (out_dt == PleDtype::kBF16) {
      vst1q_u16(
          reinterpret_cast<uint16_t*>(dst),
          vcombine_u16(f32x4_to_bf16_rtne(r0), f32x4_to_bf16_rtne(r1)));
      vst1q_u16(
          reinterpret_cast<uint16_t*>(dst + 16),
          vcombine_u16(f32x4_to_bf16_rtne(r2), f32x4_to_bf16_rtne(r3)));
      return;
    }
    vst1q_f32(reinterpret_cast<float*>(dst), r0);
    vst1q_f32(reinterpret_cast<float*>(dst + 16), r1);
    vst1q_f32(reinterpret_cast<float*>(dst + 32), r2);
    vst1q_f32(reinterpret_cast<float*>(dst + 48), r3);
    return;
  }

  // src_dt == kF32
  if (out_dt == PleDtype::kF32) {
    vst1q_f32(reinterpret_cast<float*>(dst), f0);
    vst1q_f32(reinterpret_cast<float*>(dst + 16), f1);
    vst1q_f32(reinterpret_cast<float*>(dst + 32), f2);
    vst1q_f32(reinterpret_cast<float*>(dst + 48), f3);
    return;
  }
  if (out_dt == PleDtype::kBF16) {
    vst1q_u16(
        reinterpret_cast<uint16_t*>(dst),
        vcombine_u16(f32x4_to_bf16_rtne(f0), f32x4_to_bf16_rtne(f1)));
    vst1q_u16(
        reinterpret_cast<uint16_t*>(dst + 16),
        vcombine_u16(f32x4_to_bf16_rtne(f2), f32x4_to_bf16_rtne(f3)));
    return;
  }
  vst1q_f16(reinterpret_cast<float16_t*>(dst), vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
  vst1q_f16(
      reinterpret_cast<float16_t*>(dst + 16), vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3)));
}

template <PleDtype SrcDt, PleDtype OutDt>
inline void dequant_u4_row_neon(
    const uint8_t* w_row,
    const uint8_t* s_row,
    const uint8_t* b_row,
    uint32_t n_groups,
    uint32_t group_size,
    uint8_t* out_row) noexcept {
  const size_t out_elem = (OutDt == PleDtype::kF32) ? 4 : 2;
  const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
  const uint8_t* wp = w_row;
  uint8_t* op = out_row;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const float sc = load_meta_f32(s_row, g, SrcDt);
    const float bi = load_meta_f32(b_row, g, SrcDt);
    const float32x4_t vs = vdupq_n_f32(sc);
    const float32x4_t vb = vdupq_n_f32(bi);
    uint32_t k = 0;
    for (; k + 16 <= group_size; k += 16) {
      const uint8x8_t packed = vld1_u8(wp);
      wp += 8;
      const uint8x8_t lo = vand_u8(packed, mask_lo);
      const uint8x8_t hi = vshr_n_u8(packed, 4);
      const uint16x8_t u16_0 = vmovl_u8(vzip1_u8(lo, hi));
      const uint16x8_t u16_1 = vmovl_u8(vzip2_u8(lo, hi));
      const float32x4_t f0 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0))), vs);
      const float32x4_t f1 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_high_u16(u16_0)), vs);
      const float32x4_t f2 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1))), vs);
      const float32x4_t f3 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_high_u16(u16_1)), vs);
      store_f32x16_neon(f0, f1, f2, f3, SrcDt, OutDt, op);
      op += 16 * out_elem;
    }
    for (; k < group_size; k += 2) {
      const uint8_t byte = *wp++;
      store_rounded_scalar(std::fmaf(float(byte & 0x0Fu), sc, bi), SrcDt, OutDt, op);
      op += out_elem;
      store_rounded_scalar(std::fmaf(float(byte >> 4), sc, bi), SrcDt, OutDt, op);
      op += out_elem;
    }
  }
}

template <PleDtype SrcDt, PleDtype OutDt>
inline void dequant_u8_row_neon(
    const uint8_t* w_row,
    const uint8_t* s_row,
    const uint8_t* b_row,
    uint32_t n_groups,
    uint32_t group_size,
    uint8_t* out_row) noexcept {
  const size_t out_elem = (OutDt == PleDtype::kF32) ? 4 : 2;
  const uint8_t* wp = w_row;
  uint8_t* op = out_row;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const float sc = load_meta_f32(s_row, g, SrcDt);
    const float bi = load_meta_f32(b_row, g, SrcDt);
    const float32x4_t vs = vdupq_n_f32(sc);
    const float32x4_t vb = vdupq_n_f32(bi);
    uint32_t k = 0;
    for (; k + 16 <= group_size; k += 16) {
      const uint8x16_t raw = vld1q_u8(wp);
      wp += 16;
      const uint16x8_t u16_0 = vmovl_u8(vget_low_u8(raw));
      const uint16x8_t u16_1 = vmovl_high_u8(raw);
      const float32x4_t f0 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0))), vs);
      const float32x4_t f1 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_high_u16(u16_0)), vs);
      const float32x4_t f2 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1))), vs);
      const float32x4_t f3 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_high_u16(u16_1)), vs);
      store_f32x16_neon(f0, f1, f2, f3, SrcDt, OutDt, op);
      op += 16 * out_elem;
    }
    for (; k < group_size; ++k) {
      store_rounded_scalar(std::fmaf(float(*wp++), sc, bi), SrcDt, OutDt, op);
      op += out_elem;
    }
  }
}

template <PleDtype SrcDt, PleDtype OutDt>
inline void dequant_u2_row_neon(
    const uint8_t* w_row,
    const uint8_t* s_row,
    const uint8_t* b_row,
    uint32_t n_groups,
    uint32_t group_size,
    uint8_t* out_row) noexcept {
  const size_t out_elem = (OutDt == PleDtype::kF32) ? 4 : 2;
  const uint8_t* wp = w_row;
  uint8_t* op = out_row;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const float sc = load_meta_f32(s_row, g, SrcDt);
    const float bi = load_meta_f32(b_row, g, SrcDt);
    const float32x4_t vs = vdupq_n_f32(sc);
    const float32x4_t vb = vdupq_n_f32(bi);
    uint32_t k = 0;
    for (; k + 16 <= group_size; k += 16) {
      alignas(16) uint8_t qbuf[16];
      for (int b = 0; b < 4; ++b) {
        const uint8_t byte = wp[b];
        qbuf[b * 4 + 0] = byte & 0x03u;
        qbuf[b * 4 + 1] = (byte >> 2) & 0x03u;
        qbuf[b * 4 + 2] = (byte >> 4) & 0x03u;
        qbuf[b * 4 + 3] = (byte >> 6) & 0x03u;
      }
      wp += 4;
      const uint8x16_t raw = vld1q_u8(qbuf);
      const uint16x8_t u16_0 = vmovl_u8(vget_low_u8(raw));
      const uint16x8_t u16_1 = vmovl_high_u8(raw);
      const float32x4_t f0 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0))), vs);
      const float32x4_t f1 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_high_u16(u16_0)), vs);
      const float32x4_t f2 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1))), vs);
      const float32x4_t f3 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_high_u16(u16_1)), vs);
      store_f32x16_neon(f0, f1, f2, f3, SrcDt, OutDt, op);
      op += 16 * out_elem;
    }
    for (; k < group_size; k += 4) {
      const uint8_t byte = *wp++;
      for (int s = 0; s < 4; ++s) {
        store_rounded_scalar(std::fmaf(float((byte >> (2 * s)) & 0x03u), sc, bi), SrcDt, OutDt, op);
        op += out_elem;
      }
    }
  }
}
#endif // MTPLX_PLE_ARM64_NEON

void convert_raw_float_row(
    const uint8_t* src, uint32_t dim, PleDtype src_dt, PleDtype out_dt, uint8_t* dst) noexcept {
  if (src_dt == out_dt) {
    std::memcpy(dst, src, static_cast<size_t>(dim) * ple_dtype_itemsize(src_dt));
    return;
  }
  const size_t src_sz = ple_dtype_itemsize(src_dt);
  const size_t dst_sz = ple_dtype_itemsize(out_dt);
  for (uint32_t i = 0; i < dim; ++i) {
    float v = 0.0f;
    if (src_dt == PleDtype::kBF16) {
      uint16_t raw = 0;
      std::memcpy(&raw, src + i * src_sz, 2);
      v = bf16_to_f32_scalar(raw);
    } else if (src_dt == PleDtype::kF16) {
      uint16_t raw = 0;
      std::memcpy(&raw, src + i * src_sz, 2);
      v = f16_to_f32_scalar(raw);
    } else {
      std::memcpy(&v, src + i * src_sz, 4);
    }
    store_rounded_scalar(v, src_dt, out_dt, dst + i * dst_sz);
  }
}

void read_pinned_metadata(
    int fd,
    uint64_t offset,
    uint64_t row_stride,
    size_t row_bytes,
    uint64_t num_rows,
    uint8_t* dst) {
  if (num_rows == 0 || row_bytes == 0) {
    return;
  }
  if (row_stride == row_bytes) {
    const uint64_t total_bytes = num_rows * static_cast<uint64_t>(row_bytes);
    if (total_bytes <= kPinChunkBytes) {
      std::string err = pread_full(fd, dst, static_cast<size_t>(total_bytes), offset);
      if (!err.empty()) {
        throw std::runtime_error("PleSsdTable pin metadata: " + err);
      }
      return;
    }
    const size_t num_chunks =
        static_cast<size_t>((total_bytes + kPinChunkBytes - 1) / kPinChunkBytes);
    const size_t workers = std::min<size_t>(num_chunks, 8);
    struct PinShared {
      std::atomic<size_t> next_chunk{0};
      std::atomic<bool> failed{false};
      std::mutex err_mu;
      std::string first_err;
    } shared;
    PinShared* shared_p = &shared;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(workers, q, ^(size_t /*w*/) {
      while (!shared_p->failed.load(std::memory_order_relaxed)) {
        const size_t c = shared_p->next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (c >= num_chunks) {
          break;
        }
        const uint64_t pos = static_cast<uint64_t>(c) * kPinChunkBytes;
        const size_t len = static_cast<size_t>(std::min<uint64_t>(kPinChunkBytes, total_bytes - pos));
        std::string err = pread_full(fd, dst + pos, len, offset + pos);
        if (!err.empty()) {
          if (!shared_p->failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lock(shared_p->err_mu);
            shared_p->first_err = std::move(err);
          }
          break;
        }
      }
    });
    if (shared.failed.load(std::memory_order_acquire)) {
      throw std::runtime_error("PleSsdTable pin metadata: " + shared.first_err);
    }
    return;
  }

  // Strided (interleaved) layout: read sequentially in bounded chunks and compact rows.
  const uint64_t rows_per_chunk = std::max<uint64_t>(1, kPinChunkBytes / row_stride);
  std::vector<uint8_t> scratch;
  uint64_t cursor = 0;
  while (cursor < num_rows) {
    const uint64_t take = std::min(rows_per_chunk, num_rows - cursor);
    const size_t span_bytes = static_cast<size_t>((take - 1) * row_stride + row_bytes);
    if (scratch.size() < span_bytes) {
      scratch.resize(span_bytes);
    }
    std::string err = pread_full(fd, scratch.data(), span_bytes, offset + cursor * row_stride);
    if (!err.empty()) {
      throw std::runtime_error("PleSsdTable pin interleaved metadata: " + err);
    }
    for (uint64_t i = 0; i < take; ++i) {
      std::memcpy(
          dst + (cursor + i) * row_bytes,
          scratch.data() + static_cast<size_t>(i * row_stride),
          row_bytes);
    }
    cursor += take;
  }
}

} // namespace

// ---------------------------------------------------------------------------
// Dtype helpers
// ---------------------------------------------------------------------------

size_t ple_dtype_itemsize(PleDtype dt) noexcept {
  switch (dt) {
    case PleDtype::kBF16:
    case PleDtype::kF16:
    case PleDtype::kU16:
      return 2;
    case PleDtype::kF32:
    case PleDtype::kU32:
      return 4;
    case PleDtype::kU8:
      return 1;
  }
  return 0;
}

const char* ple_dtype_name(PleDtype dt) noexcept {
  switch (dt) {
    case PleDtype::kBF16: return "bf16";
    case PleDtype::kF16: return "f16";
    case PleDtype::kF32: return "f32";
    case PleDtype::kU32: return "u32";
    case PleDtype::kU16: return "u16";
    case PleDtype::kU8: return "u8";
  }
  return "unknown";
}

bool ple_dtype_from_name(const std::string& name, PleDtype* out) noexcept {
  const std::string low = to_lower_ascii(name);
  if (low == "bf16" || low == "bfloat16") {
    *out = PleDtype::kBF16;
    return true;
  }
  if (low == "f16" || low == "fp16" || low == "float16") {
    *out = PleDtype::kF16;
    return true;
  }
  if (low == "f32" || low == "fp32" || low == "float32") {
    *out = PleDtype::kF32;
    return true;
  }
  if (low == "u32" || low == "uint32") {
    *out = PleDtype::kU32;
    return true;
  }
  if (low == "u16" || low == "uint16") {
    *out = PleDtype::kU16;
    return true;
  }
  if (low == "u8" || low == "uint8") {
    *out = PleDtype::kU8;
    return true;
  }
  return false;
}

bool ple_dtype_is_float(PleDtype dt) noexcept {
  return dt == PleDtype::kBF16 || dt == PleDtype::kF16 || dt == PleDtype::kF32;
}

// ---------------------------------------------------------------------------
// Active external-buffer stage registry (for Layer-0 split-CB overlap)
// ---------------------------------------------------------------------------

namespace {

struct ActiveStageEntry {
  const PleAsyncTask* raw = nullptr;
  const uint8_t* ptr = nullptr;
  size_t nbytes = 0;
  std::weak_ptr<PleAsyncTask> task;
};

struct ActiveStageRegistry {
#if defined(__APPLE__)
  os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
#else
  std::mutex lock;
#endif
  std::atomic<uint32_t> count{0};
  std::vector<ActiveStageEntry> entries;

  void acquire_lock() noexcept {
#if defined(__APPLE__)
    os_unfair_lock_lock(&lock);
#else
    lock.lock();
#endif
  }

  void release_lock() noexcept {
#if defined(__APPLE__)
    os_unfair_lock_unlock(&lock);
#else
    lock.unlock();
#endif
  }
};

ActiveStageRegistry& active_stage_registry() noexcept {
  // Intentionally leaked so process teardown never races a detached GCD block.
  static auto* reg = new ActiveStageRegistry();
  return *reg;
}

void ple_register_active_stage(
    const uint8_t* ptr, size_t nbytes, const std::shared_ptr<PleAsyncTask>& task) {
  if (ptr == nullptr || nbytes == 0 || !task) {
    return;
  }
  auto& reg = active_stage_registry();
  reg.acquire_lock();
  reg.entries.push_back(ActiveStageEntry{task.get(), ptr, nbytes, task});
  reg.count.store(static_cast<uint32_t>(reg.entries.size()), std::memory_order_release);
  reg.release_lock();
}

inline bool ranges_overlap(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen) noexcept {
  if (a == nullptr || b == nullptr || alen == 0 || blen == 0) {
    return false;
  }
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
  const uintptr_t a1 = (alen > std::numeric_limits<uintptr_t>::max() - a0)
                           ? std::numeric_limits<uintptr_t>::max()
                           : a0 + alen;
  const uintptr_t b1 = (blen > std::numeric_limits<uintptr_t>::max() - b0)
                           ? std::numeric_limits<uintptr_t>::max()
                           : b0 + blen;
  return a0 < b1 && b0 < a1;
}

} // namespace

bool ple_has_active_stages() noexcept {
  return active_stage_registry().count.load(std::memory_order_acquire) != 0;
}

void ple_unregister_active_stage(const PleAsyncTask* raw) noexcept {
  if (raw == nullptr) {
    return;
  }
  auto& reg = active_stage_registry();
  if (reg.count.load(std::memory_order_relaxed) == 0) {
    return;
  }
  reg.acquire_lock();
  auto& vec = reg.entries;
  for (size_t i = 0; i < vec.size();) {
    if (vec[i].raw == raw || vec[i].task.expired()) {
      vec[i] = std::move(vec.back());
      vec.pop_back();
    } else {
      ++i;
    }
  }
  reg.count.store(static_cast<uint32_t>(vec.size()), std::memory_order_release);
  reg.release_lock();
}

void ple_snapshot_active_stages(std::vector<std::shared_ptr<PleAsyncTask>>* out) {
  if (out == nullptr || !ple_has_active_stages()) {
    return;
  }
  auto& reg = active_stage_registry();
  reg.acquire_lock();
  auto& vec = reg.entries;
  out->reserve(out->size() + vec.size());
  for (size_t i = 0; i < vec.size();) {
    auto sp = vec[i].task.lock();
    if (!sp) {
      vec[i] = std::move(vec.back());
      vec.pop_back();
      continue;
    }
    out->push_back(std::move(sp));
    ++i;
  }
  reg.count.store(static_cast<uint32_t>(vec.size()), std::memory_order_release);
  reg.release_lock();
}

bool ple_collect_overlapping_stages(
    const uint8_t* base,
    size_t nbytes,
    std::vector<std::shared_ptr<PleAsyncTask>>* out) {
  if (base == nullptr || nbytes == 0 || out == nullptr || !ple_has_active_stages()) {
    return false;
  }
  bool matched = false;
  // Keep non-overlapping/duplicate locked tasks alive until after unlock so
  // ~PleAsyncTask never re-enters ple_unregister_active_stage under this lock.
  std::vector<std::shared_ptr<PleAsyncTask>> keep_alive;
  auto& reg = active_stage_registry();
  reg.acquire_lock();
  auto& vec = reg.entries;
  for (size_t i = 0; i < vec.size();) {
    auto sp = vec[i].task.lock();
    if (!sp) {
      vec[i] = std::move(vec.back());
      vec.pop_back();
      continue;
    }
    if (ranges_overlap(base, nbytes, vec[i].ptr, vec[i].nbytes)) {
      matched = true;
      bool dup = false;
      for (const auto& existing : *out) {
        if (existing.get() == sp.get()) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        out->push_back(std::move(sp));
      }
    }
    if (sp) {
      keep_alive.push_back(std::move(sp));
    }
    ++i;
  }
  reg.count.store(static_cast<uint32_t>(vec.size()), std::memory_order_release);
  reg.release_lock();
  return matched;
}

void ple_wait_async_task(const std::shared_ptr<PleAsyncTask>& task, uint64_t spin_us) noexcept {
  if (!task) {
    return;
  }
  if (task->finished.load(std::memory_order_acquire)) {
    return;
  }
  if (spin_us > 0) {
    const uint64_t start = now_ns();
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const uint64_t budget_ns = spin_us * 1000ull;
    const uint64_t deadline = (budget_ns > max_u64 - start) ? max_u64 : start + budget_ns;
    while (now_ns() < deadline) {
      if (task->finished.load(std::memory_order_acquire)) {
        return;
      }
#if defined(__arm64__) || defined(__aarch64__)
      __asm__ volatile("yield");
#endif
    }
  }
  dispatch_semaphore_wait(task->done_sem, DISPATCH_TIME_FOREVER);
  // Broadcast latch: re-signal so subsequent join_async() or ~PyPleAsyncHandle()
  // never deadlocks when Engine already awaited this task.
  dispatch_semaphore_signal(task->done_sem);
}

// ---------------------------------------------------------------------------
// PleAsyncTask
// ---------------------------------------------------------------------------

PleAsyncTask::PleAsyncTask() : done_sem(dispatch_semaphore_create(0)) {}
PleAsyncTask::~PleAsyncTask() {
  ple_unregister_active_stage(this);
}

// ---------------------------------------------------------------------------
// PleSsdTable::HotRowCache (striped fixed-budget direct-mapped cache)
// ---------------------------------------------------------------------------

PleSsdTable::HotRowCache::HotRowCache() {
#if defined(__APPLE__)
  for (size_t i = 0; i < kStripes; ++i) {
    stripes[i] = OS_UNFAIR_LOCK_INIT;
  }
#endif
}

void PleSsdTable::HotRowCache::reset() noexcept {
  num_slots = 0;
  mask = 0;
  weight_bytes = 0;
  meta_bytes = 0;
  payload_bytes = 0;
  memory_bytes = 0;
  store_meta = false;
  direct_index = false;
  keys_buf = PleAlignedBuffer{};
  data_buf = PleAlignedBuffer{};
}

void PleSsdTable::HotRowCache::init(
    uint64_t num_rows,
    size_t w_bytes,
    size_t m_bytes,
    bool include_meta,
    uint32_t budget_mb) {
  reset();
  if (budget_mb == 0 || num_rows == 0 || w_bytes == 0) {
    return;
  }
  const bool keep_meta = include_meta && m_bytes > 0;
  const unsigned __int128 payload_128 =
      static_cast<unsigned __int128>(w_bytes) +
      (keep_meta ? (static_cast<unsigned __int128>(m_bytes) * 2u) : 0u);
  if (payload_128 == 0 || payload_128 > std::numeric_limits<size_t>::max()) {
    return;
  }
  const size_t p_bytes = static_cast<size_t>(payload_128);
  const uint64_t entry_bytes = static_cast<uint64_t>(sizeof(uint64_t)) + p_bytes;
  const uint64_t budget = static_cast<uint64_t>(budget_mb) * 1024ull * 1024ull;
  const uint64_t max_by_budget = budget / entry_bytes;
  if (max_by_budget == 0) {
    return;
  }
  uint64_t np2 = 1;
  while (np2 < num_rows && np2 <= (max_by_budget >> 1)) {
    np2 <<= 1;
  }
  const size_t max_item = std::max(p_bytes, sizeof(uint64_t));
  if (np2 > std::numeric_limits<size_t>::max() / max_item) {
    return;
  }
  const size_t slots = static_cast<size_t>(np2);
  const size_t k_bytes = slots * sizeof(uint64_t);
  const size_t d_bytes = slots * p_bytes;
  keys_buf = PleAlignedBuffer(k_bytes);
  data_buf = PleAlignedBuffer(d_bytes);
  std::memset(keys_buf.ptr, 0xFF, k_bytes);
  num_slots = slots;
  mask = slots - 1;
  weight_bytes = w_bytes;
  meta_bytes = keep_meta ? m_bytes : 0;
  payload_bytes = p_bytes;
  memory_bytes = static_cast<uint64_t>(k_bytes) + static_cast<uint64_t>(d_bytes);
  store_meta = keep_meta;
  direct_index = (static_cast<uint64_t>(slots) >= num_rows);
}

bool PleSsdTable::HotRowCache::lookup(
    uint64_t rid, uint8_t* out_w, uint8_t* out_s, uint8_t* out_b) const noexcept {
  if (num_slots == 0) {
    return false;
  }
  const size_t slot = static_cast<size_t>(direct_index ? rid : hash_row_id(rid)) & mask;
  const uint64_t* keys = reinterpret_cast<const uint64_t*>(keys_buf.ptr);
#if defined(__APPLE__)
  os_unfair_lock* lk = &stripes[slot & (kStripes - 1)];
  os_unfair_lock_lock(lk);
#else
  std::lock_guard<std::mutex> lk(stripes[slot & (kStripes - 1)]);
#endif
  const bool hit = (keys[slot] == rid);
  if (hit) {
    const uint8_t* src = data_buf.ptr + slot * payload_bytes;
    if (out_w != nullptr) {
      std::memcpy(out_w, src, weight_bytes);
    }
    if (store_meta) {
      if (out_s != nullptr) {
        std::memcpy(out_s, src + weight_bytes, meta_bytes);
      }
      if (out_b != nullptr) {
        std::memcpy(out_b, src + weight_bytes + meta_bytes, meta_bytes);
      }
    }
  }
#if defined(__APPLE__)
  os_unfair_lock_unlock(lk);
#endif
  return hit;
}

void PleSsdTable::HotRowCache::insert(
    uint64_t rid, const uint8_t* w, const uint8_t* s, const uint8_t* b) noexcept {
  if (num_slots == 0 || w == nullptr) {
    return;
  }
  if (store_meta && (s == nullptr || b == nullptr)) {
    return;
  }
  const size_t slot = static_cast<size_t>(direct_index ? rid : hash_row_id(rid)) & mask;
  uint64_t* keys = reinterpret_cast<uint64_t*>(keys_buf.ptr);
#if defined(__APPLE__)
  os_unfair_lock* lk = &stripes[slot & (kStripes - 1)];
  os_unfair_lock_lock(lk);
#else
  std::lock_guard<std::mutex> lk(stripes[slot & (kStripes - 1)]);
#endif
  keys[slot] = rid;
  uint8_t* dst = data_buf.ptr + slot * payload_bytes;
  std::memcpy(dst, w, weight_bytes);
  if (store_meta) {
    std::memcpy(dst + weight_bytes, s, meta_bytes);
    std::memcpy(dst + weight_bytes + meta_bytes, b, meta_bytes);
  }
#if defined(__APPLE__)
  os_unfair_lock_unlock(lk);
#endif
}

// ---------------------------------------------------------------------------
// PleSsdTable lifecycle
// ---------------------------------------------------------------------------

struct PleSsdTable::OpGuard {
  PleSsdTable* table = nullptr;
  explicit OpGuard(PleSsdTable* t) : table(t) {
    if (!table->try_enter_op()) {
      table = nullptr;
      throw std::invalid_argument("PleSsdTable is closed");
    }
  }
  ~OpGuard() {
    if (table != nullptr) {
      table->exit_op();
    }
  }
  OpGuard(const OpGuard&) = delete;
  OpGuard& operator=(const OpGuard&) = delete;
};

bool PleSsdTable::try_enter_op() noexcept {
  uint64_t s = lifecycle_state_.load(std::memory_order_acquire);
  while ((s & kClosedBit) == 0) {
    if (lifecycle_state_.compare_exchange_weak(
            s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

void PleSsdTable::exit_op() noexcept {
  const uint64_t prev = lifecycle_state_.fetch_sub(1, std::memory_order_acq_rel);
  if ((prev & kClosedBit) != 0 && (prev & ~kClosedBit) == 1) {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    lifecycle_cv_.notify_all();
  }
}

std::shared_ptr<PleSsdTable> PleSsdTable::open(const PleSsdConfig& cfg) {
  std::shared_ptr<PleSsdTable> tbl(new PleSsdTable());
  try {
    tbl->init(cfg);
  } catch (...) {
    tbl->close();
    throw;
  }
  return tbl;
}

PleSsdTable::~PleSsdTable() {
  close();
}

bool PleSsdTable::is_closed() const noexcept {
  return (lifecycle_state_.load(std::memory_order_acquire) & kClosedBit) != 0;
}

void PleSsdTable::close() noexcept {
  lifecycle_state_.fetch_or(kClosedBit, std::memory_order_acq_rel);
  std::unique_lock<std::mutex> lock(lifecycle_mu_);
  lifecycle_cv_.wait(lock, [&]() {
    return (lifecycle_state_.load(std::memory_order_acquire) & ~kClosedBit) == 0;
  });
  if (resources_freed_) {
    return;
  }
  resources_freed_ = true;

  auto unmap_region = [](MappedRegion& r) noexcept {
    if (r.map_base != nullptr && r.map_len > 0) {
      ::munmap(r.map_base, r.map_len);
    }
    r.map_base = nullptr;
    r.map_len = 0;
    r.fd = -1;
  };
  unmap_region(weight_region_);
  unmap_region(scales_region_);
  unmap_region(biases_region_);
  unmap_region(interleaved_region_);

  for (OpenFile& f : files_) {
    if (f.fd >= 0) {
      ::close(f.fd);
      f.fd = -1;
    }
  }
  files_.clear();
  pinned_scales_ = PleAlignedBuffer{};
  pinned_biases_ = PleAlignedBuffer{};
  hot_cache_.reset();
}

void PleSsdTable::init(const PleSsdConfig& cfg) {
  const long ps = ::sysconf(_SC_PAGESIZE);
  if (ps <= 0 || (ps & (ps - 1)) != 0) {
    throw std::runtime_error("PleSsdTable: invalid system page size");
  }
  page_size_ = static_cast<size_t>(ps);
  page_shift_ = static_cast<unsigned>(__builtin_ctzll(static_cast<unsigned long long>(page_size_)));

  if (cfg.path.empty()) {
    throw std::invalid_argument("PleSsdTable: path must be non-empty");
  }
  if (cfg.bits != 0 && cfg.bits != 2 && cfg.bits != 4 && cfg.bits != 8) {
    throw std::invalid_argument("PleSsdTable: bits must be 0, 2, 4, or 8");
  }
  if (cfg.dim == 0 && cfg.num_rows > 0) {
    throw std::invalid_argument("PleSsdTable: dim must be positive when num_rows > 0");
  }

  num_rows_ = cfg.num_rows;
  dim_ = cfg.dim;
  bits_ = cfg.bits;
  group_size_ = cfg.group_size;
  scales_dtype_ = cfg.scales_dtype;
  pin_metadata_ = cfg.pin_metadata;
  disable_readahead_ = cfg.disable_readahead;
  nocache_ = cfg.nocache;
  disable_readahead_applied_ = cfg.disable_readahead;
  nocache_applied_ = cfg.nocache;
  small_mincore_limit_ = std::min<uint32_t>(cfg.small_mincore_limit, kMaxConfigurableSmallMincoreLimit);
  hot_cache_mb_ = cfg.hot_cache_mb;
  coalesce_gap_bytes_ = cfg.coalesce_gap_bytes;
  max_coalesce_span_bytes_ = std::max<uint64_t>(cfg.max_coalesce_span_bytes, page_size_);

  if (bits_ == 0) {
    has_metadata_ = false;
    weight_dtype_ = scales_dtype_;
    weight_cols_ = dim_;
    weight_row_bytes_ = static_cast<size_t>(dim_) * ple_dtype_itemsize(weight_dtype_);
    meta_cols_ = 0;
    meta_row_bytes_ = 0;
  } else {
    if (!ple_dtype_is_float(scales_dtype_)) {
      throw std::invalid_argument(
          "PleSsdTable: quantized scales_dtype must be bf16, f16, or f32");
    }
    if (group_size_ == 0) {
      throw std::invalid_argument("PleSsdTable: group_size must be positive when bits > 0");
    }
    if (dim_ > 0 && (static_cast<uint64_t>(dim_) * bits_) % 32 != 0) {
      throw std::invalid_argument("PleSsdTable: dim * bits must be divisible by 32");
    }
    if (dim_ > 0 && (dim_ % group_size_) != 0) {
      throw std::invalid_argument("PleSsdTable: dim must be divisible by group_size");
    }
    has_metadata_ = true;
    weight_dtype_ = PleDtype::kU32;
    weight_cols_ = static_cast<uint32_t>((static_cast<uint64_t>(dim_) * bits_) / 32);
    weight_row_bytes_ = static_cast<size_t>(weight_cols_) * sizeof(uint32_t);
    meta_cols_ = (dim_ > 0) ? (dim_ / group_size_) : 0;
    meta_row_bytes_ = static_cast<size_t>(meta_cols_) * ple_dtype_itemsize(scales_dtype_);
  }

  const uint64_t w_stride =
      (cfg.row_stride_bytes == 0) ? static_cast<uint64_t>(weight_row_bytes_) : cfg.row_stride_bytes;
  if (w_stride < weight_row_bytes_) {
    throw std::invalid_argument("PleSsdTable: row_stride_bytes is smaller than packed weight row");
  }
  const uint64_t s_stride =
      (cfg.scales_stride_bytes == 0) ? static_cast<uint64_t>(meta_row_bytes_) : cfg.scales_stride_bytes;
  const uint64_t b_stride =
      (cfg.biases_stride_bytes == 0) ? static_cast<uint64_t>(meta_row_bytes_) : cfg.biases_stride_bytes;
  if (has_metadata_ && (s_stride < meta_row_bytes_ || b_stride < meta_row_bytes_)) {
    throw std::invalid_argument("PleSsdTable: metadata stride is smaller than metadata row bytes");
  }

  auto open_or_reuse = [&](const std::string& p) -> const OpenFile& {
    for (const OpenFile& existing : files_) {
      if (existing.path == p) {
        return existing;
      }
    }
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("PleSsdTable: open('" + p + "') failed: " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      const int e = errno;
      ::close(fd);
      throw std::runtime_error("PleSsdTable: fstat('" + p + "') failed: " + std::strerror(e));
    }
    if (!S_ISREG(st.st_mode)) {
      ::close(fd);
      throw std::invalid_argument("PleSsdTable: path is not a regular file: " + p);
    }
#ifdef F_RDAHEAD
    if (cfg.disable_readahead) {
      if (::fcntl(fd, F_RDAHEAD, 0) != 0) {
        disable_readahead_applied_ = false;
      }
    }
#else
    disable_readahead_applied_ = false;
#endif
#ifdef F_NOCACHE
    if (cfg.nocache) {
      if (::fcntl(fd, F_NOCACHE, 1) != 0) {
        nocache_applied_ = false;
      }
    }
#else
    nocache_applied_ = false;
#endif
    files_.push_back(OpenFile{p, fd, static_cast<uint64_t>(st.st_size)});
    return files_.back();
  };

  const std::string s_path = cfg.scales_path.empty() ? cfg.path : cfg.scales_path;
  const std::string b_path = cfg.biases_path.empty() ? cfg.path : cfg.biases_path;

  // Pre-reserve so references stay valid across calls.
  files_.reserve(3);
  const OpenFile& w_file = open_or_reuse(cfg.path);
  const OpenFile* s_file = has_metadata_ ? &open_or_reuse(s_path) : nullptr;
  const OpenFile* b_file = has_metadata_ ? &open_or_reuse(b_path) : nullptr;

  auto validate_region = [&](const char* label,
                             const OpenFile& f,
                             uint64_t offset,
                             uint64_t declared_nbytes,
                             uint64_t stride,
                             size_t row_bytes) {
    uint64_t declared_end = 0;
    if (!checked_add_u64(offset, declared_nbytes, &declared_end)) {
      throw std::invalid_argument(std::string("PleSsdTable: ") + label + " offset+nbytes overflow");
    }
    if (declared_end > f.file_size) {
      throw std::invalid_argument(
          std::string("PleSsdTable: truncated file for ") + label + " (need " +
          std::to_string(declared_end) + " B, file is " + std::to_string(f.file_size) + " B)");
    }
    uint64_t required_end = 0;
    if (!checked_extent_end(offset, num_rows_, stride, row_bytes, &required_end)) {
      throw std::invalid_argument(std::string("PleSsdTable: ") + label + " extent overflow");
    }
    if (required_end > declared_end) {
      throw std::invalid_argument(
          std::string("PleSsdTable: ") + label + " nbytes (" + std::to_string(declared_nbytes) +
          ") smaller than required row extent (" + std::to_string(required_end - offset) + ")");
    }
    if (required_end > f.file_size) {
      throw std::invalid_argument(
          std::string("PleSsdTable: truncated file for ") + label + " rows");
    }
  };

  validate_region("weights", w_file, cfg.weights_offset, cfg.weights_nbytes, w_stride, weight_row_bytes_);
  if (has_metadata_) {
    validate_region("scales", *s_file, cfg.scales_offset, cfg.scales_nbytes, s_stride, meta_row_bytes_);
    validate_region("biases", *b_file, cfg.biases_offset, cfg.biases_nbytes, b_stride, meta_row_bytes_);
  }

  auto map_region = [&](int fd,
                        uint64_t offset,
                        uint64_t nbytes,
                        uint64_t stride,
                        size_t row_bytes) -> MappedRegion {
    MappedRegion r;
    r.fd = fd;
    r.region_offset = offset;
    r.row_stride = stride;
    r.row_bytes = row_bytes;
    if (num_rows_ == 0 || nbytes == 0 || row_bytes == 0 || nocache_) {
      return r;
    }
    const uint64_t page_mask = static_cast<uint64_t>(page_size_) - 1;
    const uint64_t aligned_off = offset & ~page_mask;
    const uint64_t lead = offset - aligned_off;
    const uint64_t span = lead + nbytes;
    if (span > std::numeric_limits<size_t>::max()) {
      throw std::runtime_error("PleSsdTable: mapping size exceeds address space");
    }
    void* base = ::mmap(
        nullptr, static_cast<size_t>(span), PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(aligned_off));
    if (base == MAP_FAILED) {
      throw std::runtime_error(
          std::string("PleSsdTable: mmap failed: ") + std::strerror(errno));
    }
    if (cfg.madvise_mode >= 0) {
      (void)::madvise(base, static_cast<size_t>(span), cfg.madvise_mode);
    }
    r.map_base = static_cast<uint8_t*>(base);
    r.map_len = static_cast<size_t>(span);
    r.map_aligned_offset = aligned_off;
    return r;
  };

  if (num_rows_ == 0) {
    return;
  }

  weight_region_ = map_region(
      w_file.fd, cfg.weights_offset, cfg.weights_nbytes, w_stride, weight_row_bytes_);

  if (has_metadata_) {
    if (pin_metadata_) {
      const unsigned __int128 each =
          static_cast<unsigned __int128>(num_rows_) * static_cast<unsigned __int128>(meta_row_bytes_);
      if (each > std::numeric_limits<size_t>::max() / 2) {
        throw std::bad_alloc();
      }
      const size_t each_sz = static_cast<size_t>(each);
      pinned_scales_ = PleAlignedBuffer(each_sz);
      pinned_biases_ = PleAlignedBuffer(each_sz);
      read_pinned_metadata(
          s_file->fd, cfg.scales_offset, s_stride, meta_row_bytes_, num_rows_, pinned_scales_.ptr);
      read_pinned_metadata(
          b_file->fd, cfg.biases_offset, b_stride, meta_row_bytes_, num_rows_, pinned_biases_.ptr);
      pinned_meta_bytes_ = static_cast<uint64_t>(each_sz) * 2ull;
    } else {
      // Detect tight single-file interleaved records (weight | scales | biases).
      const size_t rec_bytes = weight_row_bytes_ + 2 * meta_row_bytes_;
      if (s_file->fd == w_file.fd && b_file->fd == w_file.fd &&
          s_stride == w_stride && b_stride == w_stride &&
          cfg.scales_offset == cfg.weights_offset + weight_row_bytes_ &&
          cfg.biases_offset == cfg.scales_offset + meta_row_bytes_ &&
          w_stride >= rec_bytes) {
        uint64_t rec_end = 0;
        if (checked_extent_end(cfg.weights_offset, num_rows_, w_stride, rec_bytes, &rec_end) &&
            rec_end <= w_file.file_size) {
          interleaved_single_io_ = true;
          interleaved_record_bytes_ = rec_bytes;
          interleaved_region_ = map_region(
              w_file.fd, cfg.weights_offset, rec_end - cfg.weights_offset, w_stride, rec_bytes);
        }
      }
      scales_region_ = map_region(
          s_file->fd, cfg.scales_offset, cfg.scales_nbytes, s_stride, meta_row_bytes_);
      biases_region_ = map_region(
          b_file->fd, cfg.biases_offset, cfg.biases_nbytes, b_stride, meta_row_bytes_);
    }
  }

  hot_cache_.init(
      num_rows_,
      weight_row_bytes_,
      meta_row_bytes_,
      has_metadata_ && !pin_metadata_,
      hot_cache_mb_);
  hot_cache_slots_ = hot_cache_.num_slots;
  hot_cache_bytes_ = hot_cache_.memory_bytes;
}

// ---------------------------------------------------------------------------
// Hybrid residency-aware region gather (mincore + mmap memcpy + GCD pread)
// ---------------------------------------------------------------------------

void PleSsdTable::gather_region_unique(
    const MappedRegion& region,
    const uint64_t* unique_ids,
    size_t unique_count,
    uint8_t* dst_unique,
    uint64_t* out_warm,
    uint64_t* out_cold,
    uint64_t* out_pread_calls) const {
  *out_warm = 0;
  *out_cold = 0;
  *out_pread_calls = 0;
  if (unique_count == 0 || region.row_bytes == 0) {
    return;
  }

  const size_t rb = region.row_bytes;
  const uint64_t stride = region.row_stride;
  const uint64_t reg_off = region.region_offset;
  const uint64_t map_off = region.map_aligned_offset;
  const uint8_t* map_base = region.map_base;
  const uint64_t page_mask = static_cast<uint64_t>(page_size_) - 1;
  const bool can_mincore = (!nocache_ && map_base != nullptr);

  // Fast decode/verify path (<= small_mincore_limit_, default 512 unique rows):
  // direct stack mincore + memcpy with zero heap allocations up to 512 rows.
  if (unique_count <= small_mincore_limit_) {
    RowReadReq stack_cold[kSmallMincoreLimit];
    std::vector<RowReadReq> heap_cold;
    RowReadReq* cold = stack_cold;
    if (unique_count > kSmallMincoreLimit) {
      heap_cold.resize(unique_count);
      cold = heap_cold.data();
    }
    size_t cold_count = 0;
    uint64_t warm_count = 0;

    if (!can_mincore) {
      for (size_t u = 0; u < unique_count; ++u) {
        cold[cold_count++] = RowReadReq{reg_off + unique_ids[u] * stride, static_cast<uint32_t>(u)};
      }
    } else {
      char stack_vec[16];
      std::vector<char> heap_vec;

      for (size_t u = 0; u < unique_count; ++u) {
        const uint64_t file_off = reg_off + unique_ids[u] * stride;
        const uint64_t rel_off = file_off - map_off;
        const uint64_t p_start = rel_off & ~page_mask;
        const uint64_t p_end = (rel_off + rb + page_mask) & ~page_mask;
        const size_t span_len = static_cast<size_t>(p_end - p_start);
        const size_t n_pages = span_len >> page_shift_;

        char* vec = stack_vec;
        if (n_pages > sizeof(stack_vec)) {
          if (heap_vec.size() < n_pages) {
            heap_vec.resize(n_pages);
          }
          vec = heap_vec.data();
        }
        bool resident = (::mincore(map_base + p_start, span_len, vec) == 0);
        if (resident) {
          for (size_t p = 0; p < n_pages; ++p) {
            if ((static_cast<unsigned char>(vec[p]) & MINCORE_INCORE) == 0) {
              resident = false;
              break;
            }
          }
        }
        if (resident) {
          std::memcpy(dst_unique + u * rb, map_base + rel_off, rb);
          ++warm_count;
        } else {
          cold[cold_count++] = RowReadReq{file_off, static_cast<uint32_t>(u)};
        }
      }
    }

    *out_warm = warm_count;
    *out_cold = cold_count;
    if (cold_count > 0) {
      if (cold_count > 1) {
        std::sort(
            cold,
            cold + cold_count,
            [](const RowReadReq& a, const RowReadReq& b) { return a.file_off < b.file_off; });
      }
      PreadSpan stack_spans[kSmallMincoreLimit];
      std::vector<PreadSpan> heap_spans;
      PreadSpan* spans = stack_spans;
      if (cold_count > kSmallMincoreLimit) {
        heap_spans.resize(cold_count);
        spans = heap_spans.data();
      }
      const size_t span_count = build_coalesced_spans(
          cold,
          cold_count,
          rb,
          page_shift_,
          coalesce_gap_bytes_,
          max_coalesce_span_bytes_,
          spans);
      *out_pread_calls = span_count;
      execute_pread_spans_single(region.fd, cold, spans, span_count, rb, dst_unique);
    }
    return;
  }

  // Large prefill path (> small_mincore_limit_ unique rows): sort once by file_off,
  // batch mincore across page runs when cached, parallel warm memcpy + cold pread.
  std::vector<RowReadReq> ordered(unique_count);
  for (size_t u = 0; u < unique_count; ++u) {
    ordered[u] = RowReadReq{reg_off + unique_ids[u] * stride, static_cast<uint32_t>(u)};
  }
  std::sort(
      ordered.begin(),
      ordered.end(),
      [](const RowReadReq& a, const RowReadReq& b) { return a.file_off < b.file_off; });

  if (!can_mincore) {
    *out_warm = 0;
    *out_cold = ordered.size();
    std::vector<PreadSpan> spans(ordered.size());
    const size_t span_count = build_coalesced_spans(
        ordered.data(),
        ordered.size(),
        rb,
        page_shift_,
        coalesce_gap_bytes_,
        max_coalesce_span_bytes_,
        spans.data());
    *out_pread_calls = span_count;
    execute_pread_spans_single(region.fd, ordered.data(), spans.data(), span_count, rb, dst_unique);
    return;
  }

  std::vector<RowReadReq> warm;
  std::vector<RowReadReq> cold;
  warm.reserve(unique_count);
  std::vector<char> vec(kMaxMincoreRunPages);

  size_t i = 0;
  while (i < unique_count) {
    const uint64_t rel0 = ordered[i].file_off - map_off;
    const uint64_t run_p_start = rel0 >> page_shift_;
    uint64_t run_p_end = ((rel0 + rb + page_mask) >> page_shift_);
    size_t j = i + 1;
    while (j < unique_count) {
      const uint64_t relj = ordered[j].file_off - map_off;
      const uint64_t pj_start = relj >> page_shift_;
      const uint64_t pj_end = (relj + rb + page_mask) >> page_shift_;
      if (pj_start > run_p_end + kMincoreGapPages) {
        break;
      }
      const uint64_t next_end = std::max(run_p_end, pj_end);
      if ((next_end - run_p_start) > kMaxMincoreRunPages) {
        break;
      }
      run_p_end = next_end;
      ++j;
    }

    const size_t n_pages = static_cast<size_t>(run_p_end - run_p_start);
    if (vec.size() < n_pages) {
      vec.resize(n_pages);
    }
    const uint64_t addr_off = run_p_start << page_shift_;
    const bool mc_ok = (::mincore(map_base + addr_off, n_pages << page_shift_, vec.data()) == 0);
    for (size_t k = i; k < j; ++k) {
      bool resident = mc_ok;
      if (resident) {
        const uint64_t relk = ordered[k].file_off - map_off;
        const size_t p0 = static_cast<size_t>((relk >> page_shift_) - run_p_start);
        const size_t p1 = static_cast<size_t>(((relk + rb + page_mask) >> page_shift_) - run_p_start);
        for (size_t p = p0; p < p1; ++p) {
          if ((static_cast<unsigned char>(vec[p]) & MINCORE_INCORE) == 0) {
            resident = false;
            break;
          }
        }
      }
      if (resident) {
        warm.push_back(ordered[k]);
      } else {
        cold.push_back(ordered[k]);
      }
    }
    i = j;
  }

  *out_warm = warm.size();
  *out_cold = cold.size();

  if (!warm.empty()) {
    const RowReadReq* wp = warm.data();
    const size_t wn = warm.size();
    if (wn < kParallelWarmCopyMinRows) {
      for (size_t k = 0; k < wn; ++k) {
        std::memcpy(
            dst_unique + static_cast<size_t>(wp[k].uniq_idx) * rb,
            map_base + (wp[k].file_off - map_off),
            rb);
      }
    } else {
      const size_t workers = std::min<size_t>(8, (wn + 511) / 512);
      const size_t chunk = (wn + workers - 1) / workers;
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
      dispatch_apply(workers, q, ^(size_t w) {
        const size_t lo = w * chunk;
        const size_t hi = std::min(wn, lo + chunk);
        for (size_t k = lo; k < hi; ++k) {
          std::memcpy(
              dst_unique + static_cast<size_t>(wp[k].uniq_idx) * rb,
              map_base + (wp[k].file_off - map_off),
              rb);
        }
      });
    }
  }

  if (!cold.empty()) {
    std::vector<PreadSpan> spans(cold.size());
    const size_t span_count = build_coalesced_spans(
        cold.data(),
        cold.size(),
        rb,
        page_shift_,
        coalesce_gap_bytes_,
        max_coalesce_span_bytes_,
        spans.data());
    *out_pread_calls = span_count;
    execute_pread_spans_single(region.fd, cold.data(), spans.data(), span_count, rb, dst_unique);
  }
}

void PleSsdTable::gather_unique_with_hot_cache(
    const uint64_t* unique_ids,
    size_t unique_count,
    uint8_t* dst_w,
    uint8_t* dst_s,
    uint8_t* dst_b,
    GatherCounts* counts) {
  const bool want_w = (dst_w != nullptr);
  const bool want_s = (has_metadata_ && dst_s != nullptr);
  const bool want_b = (has_metadata_ && dst_b != nullptr);
  if (unique_count == 0 || (!want_w && !want_s && !want_b)) {
    return;
  }

  const size_t wb = weight_row_bytes_;
  const size_t mb = meta_row_bytes_;

  auto gather_raw_uncached = [&](const uint64_t* ids,
                                 size_t n,
                                 uint8_t* out_w,
                                 uint8_t* out_s,
                                 uint8_t* out_b) {
    const bool rw = (out_w != nullptr);
    const bool rs = (has_metadata_ && out_s != nullptr);
    const bool rb = (has_metadata_ && out_b != nullptr);
    if (interleaved_single_io_ && (rs || rb) && (rw || (rs && rb))) {
      gather_interleaved_unique(
          ids, n, out_w, out_s, out_b, &counts->w_mmap, &counts->w_cold, &counts->w_calls);
      return;
    }
    if (rw) {
      gather_region_unique(
          weight_region_, ids, n, out_w, &counts->w_mmap, &counts->w_cold, &counts->w_calls);
    }
    if (rs) {
      if (pin_metadata_) {
        gather_pinned_meta_unique(pinned_scales_.ptr, ids, n, out_s);
      } else {
        gather_region_unique(
            scales_region_, ids, n, out_s, &counts->s_warm, &counts->s_cold, &counts->s_calls);
      }
    }
    if (rb) {
      if (pin_metadata_) {
        gather_pinned_meta_unique(pinned_biases_.ptr, ids, n, out_b);
      } else {
        gather_region_unique(
            biases_region_, ids, n, out_b, &counts->b_warm, &counts->b_cold, &counts->b_calls);
      }
    }
  };

  if (!hot_cache_.enabled() || unique_count > small_mincore_limit_) {
    gather_raw_uncached(unique_ids, unique_count, dst_w, dst_s, dst_b);
    return;
  }

  uint64_t stack_miss_ids[kSmallMincoreLimit];
  uint32_t stack_miss_idx[kSmallMincoreLimit];
  std::vector<uint64_t> heap_miss_ids;
  std::vector<uint32_t> heap_miss_idx;
  uint64_t* miss_ids = stack_miss_ids;
  uint32_t* miss_idx = stack_miss_idx;
  if (unique_count > kSmallMincoreLimit) {
    heap_miss_ids.resize(unique_count);
    heap_miss_idx.resize(unique_count);
    miss_ids = heap_miss_ids.data();
    miss_idx = heap_miss_idx.data();
  }
  size_t miss_count = 0;

  if (!hot_cache_.store_meta) {
    // Metadata is pinned (or bits == 0): hot cache holds weight rows only.
    if (want_w) {
      for (size_t u = 0; u < unique_count; ++u) {
        const uint64_t rid = unique_ids[u];
        if (hot_cache_.lookup(rid, dst_w + u * wb, nullptr, nullptr)) {
          ++counts->w_hot;
        } else {
          miss_ids[miss_count] = rid;
          miss_idx[miss_count] = static_cast<uint32_t>(u);
          ++miss_count;
          ++counts->w_hot_miss;
        }
      }
    }
    if (want_s) {
      gather_pinned_meta_unique(pinned_scales_.ptr, unique_ids, unique_count, dst_s);
    }
    if (want_b) {
      gather_pinned_meta_unique(pinned_biases_.ptr, unique_ids, unique_count, dst_b);
    }
    if (miss_count == 0) {
      return;
    }
    if (miss_count == unique_count) {
      gather_region_unique(
          weight_region_,
          unique_ids,
          unique_count,
          dst_w,
          &counts->w_mmap,
          &counts->w_cold,
          &counts->w_calls);
      for (size_t u = 0; u < unique_count; ++u) {
        hot_cache_.insert(unique_ids[u], dst_w + u * wb, nullptr, nullptr);
      }
      return;
    }
    uint8_t stack_mw[kSmallBounceBytes];
    std::vector<uint8_t> heap_mw;
    const size_t mw_bytes = miss_count * wb;
    uint8_t* mw = stack_mw;
    if (mw_bytes > sizeof(stack_mw)) {
      heap_mw.resize(mw_bytes);
      mw = heap_mw.data();
    }
    gather_region_unique(
        weight_region_,
        miss_ids,
        miss_count,
        mw,
        &counts->w_mmap,
        &counts->w_cold,
        &counts->w_calls);
    for (size_t k = 0; k < miss_count; ++k) {
      const uint8_t* src = mw + k * wb;
      std::memcpy(dst_w + static_cast<size_t>(miss_idx[k]) * wb, src, wb);
      hot_cache_.insert(miss_ids[k], src, nullptr, nullptr);
    }
    return;
  }

  // Unpinned quantized table: each cached slot holds complete (weight, scales, biases).
  for (size_t u = 0; u < unique_count; ++u) {
    const uint64_t rid = unique_ids[u];
    uint8_t* pw = want_w ? (dst_w + u * wb) : nullptr;
    uint8_t* ps = want_s ? (dst_s + u * mb) : nullptr;
    uint8_t* pb = want_b ? (dst_b + u * mb) : nullptr;
    if (hot_cache_.lookup(rid, pw, ps, pb)) {
      if (want_w) ++counts->w_hot;
      if (want_s) ++counts->s_warm;
      if (want_b) ++counts->b_warm;
    } else {
      miss_ids[miss_count] = rid;
      miss_idx[miss_count] = static_cast<uint32_t>(u);
      ++miss_count;
      if (want_w) ++counts->w_hot_miss;
    }
  }
  if (miss_count == 0) {
    return;
  }
  const bool can_insert = want_w && want_s && want_b;
  if (miss_count == unique_count) {
    gather_raw_uncached(unique_ids, unique_count, dst_w, dst_s, dst_b);
    if (can_insert) {
      for (size_t u = 0; u < unique_count; ++u) {
        hot_cache_.insert(unique_ids[u], dst_w + u * wb, dst_s + u * mb, dst_b + u * mb);
      }
    }
    return;
  }
  uint8_t stack_mw[kSmallBounceBytes];
  uint8_t stack_ms[8192];
  uint8_t stack_mb[8192];
  std::vector<uint8_t> heap_mw, heap_ms, heap_mb;
  uint8_t* mw = nullptr;
  uint8_t* ms = nullptr;
  uint8_t* mbb = nullptr;
  if (want_w) {
    const size_t nbytes = miss_count * wb;
    if (nbytes <= sizeof(stack_mw)) {
      mw = stack_mw;
    } else {
      heap_mw.resize(nbytes);
      mw = heap_mw.data();
    }
  }
  if (want_s) {
    const size_t nbytes = miss_count * mb;
    if (nbytes <= sizeof(stack_ms)) {
      ms = stack_ms;
    } else {
      heap_ms.resize(nbytes);
      ms = heap_ms.data();
    }
  }
  if (want_b) {
    const size_t nbytes = miss_count * mb;
    if (nbytes <= sizeof(stack_mb)) {
      mbb = stack_mb;
    } else {
      heap_mb.resize(nbytes);
      mbb = heap_mb.data();
    }
  }
  uint64_t sw = 0, sc = 0, scl = 0, bw = 0, bc = 0, bcl = 0;
  uint64_t wm = 0, wc = 0, wcl = 0;
  if (interleaved_single_io_ && (want_s || want_b) && (want_w || (want_s && want_b))) {
    gather_interleaved_unique(miss_ids, miss_count, mw, ms, mbb, &wm, &wc, &wcl);
  } else {
    if (want_w) gather_region_unique(weight_region_, miss_ids, miss_count, mw, &wm, &wc, &wcl);
    if (want_s) gather_region_unique(scales_region_, miss_ids, miss_count, ms, &sw, &sc, &scl);
    if (want_b) gather_region_unique(biases_region_, miss_ids, miss_count, mbb, &bw, &bc, &bcl);
  }
  counts->w_mmap += wm;
  counts->w_cold += wc;
  counts->w_calls += wcl;
  counts->s_warm += sw;
  counts->s_cold += sc;
  counts->s_calls += scl;
  counts->b_warm += bw;
  counts->b_cold += bc;
  counts->b_calls += bcl;
  for (size_t k = 0; k < miss_count; ++k) {
    const size_t u = static_cast<size_t>(miss_idx[k]);
    if (want_w) std::memcpy(dst_w + u * wb, mw + k * wb, wb);
    if (want_s) std::memcpy(dst_s + u * mb, ms + k * mb, mb);
    if (want_b) std::memcpy(dst_b + u * mb, mbb + k * mb, mb);
    if (can_insert) {
      hot_cache_.insert(miss_ids[k], mw + k * wb, ms + k * mb, mbb + k * mb);
    }
  }
}

void PleSsdTable::gather_interleaved_unique(
    const uint64_t* unique_ids,
    size_t unique_count,
    uint8_t* dst_w,
    uint8_t* dst_s,
    uint8_t* dst_b,
    uint64_t* out_warm,
    uint64_t* out_cold,
    uint64_t* out_pread_calls) const {
  const size_t rec_bytes = interleaved_record_bytes_;
  const size_t total_bytes = unique_count * rec_bytes;
  uint8_t stack_tmp[kSmallBounceBytes];
  std::vector<uint8_t> heap_tmp;
  uint8_t* tmp = stack_tmp;
  if (total_bytes > sizeof(stack_tmp)) {
    heap_tmp.resize(total_bytes);
    tmp = heap_tmp.data();
  }
  gather_region_unique(
      interleaved_region_,
      unique_ids,
      unique_count,
      tmp,
      out_warm,
      out_cold,
      out_pread_calls);
  const size_t wb = weight_row_bytes_;
  const size_t mb = meta_row_bytes_;
  for (size_t u = 0; u < unique_count; ++u) {
    const uint8_t* rec = tmp + u * rec_bytes;
    if (dst_w != nullptr) {
      std::memcpy(dst_w + u * wb, rec, wb);
    }
    if (dst_s != nullptr) {
      std::memcpy(dst_s + u * mb, rec + wb, mb);
    }
    if (dst_b != nullptr) {
      std::memcpy(dst_b + u * mb, rec + wb + mb, mb);
    }
  }
}

void PleSsdTable::gather_pinned_meta_unique(
    const uint8_t* pinned_base,
    const uint64_t* unique_ids,
    size_t unique_count,
    uint8_t* dst_unique) const noexcept {
  const size_t mb = meta_row_bytes_;
  if (unique_count == 0 || mb == 0 || dst_unique == nullptr) {
    return;
  }
  if (unique_count < kParallelScatterMinRows) {
    for (size_t u = 0; u < unique_count; ++u) {
      std::memcpy(dst_unique + u * mb, pinned_base + unique_ids[u] * mb, mb);
    }
    return;
  }
  const size_t workers = std::min<size_t>(8, (unique_count + 1023) / 1024);
  const size_t chunk = (unique_count + workers - 1) / workers;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
  dispatch_apply(workers, q, ^(size_t w) {
    const size_t lo = w * chunk;
    const size_t hi = std::min(unique_count, lo + chunk);
    for (size_t u = lo; u < hi; ++u) {
      std::memcpy(dst_unique + u * mb, pinned_base + unique_ids[u] * mb, mb);
    }
  });
}

// ---------------------------------------------------------------------------
// Row dequant dispatch
// ---------------------------------------------------------------------------

void PleSsdTable::dequant_row(
    const uint8_t* w_row,
    const uint8_t* s_row,
    const uint8_t* b_row,
    PleDtype out_dtype,
    uint8_t* out_row) const noexcept {
  if (bits_ == 0) {
    convert_raw_float_row(w_row, dim_, weight_dtype_, out_dtype, out_row);
    return;
  }
  const uint32_t ng = meta_cols_;
  const uint32_t gs = group_size_;

#if MTPLX_PLE_ARM64_NEON
#define MTPLX_DISPATCH_DQ(SRC, OUT)                                            \
  do {                                                                         \
    if (bits_ == 4) {                                                          \
      dequant_u4_row_neon<SRC, OUT>(w_row, s_row, b_row, ng, gs, out_row);     \
      return;                                                                  \
    }                                                                          \
    if (bits_ == 8) {                                                          \
      dequant_u8_row_neon<SRC, OUT>(w_row, s_row, b_row, ng, gs, out_row);     \
      return;                                                                  \
    }                                                                          \
    dequant_u2_row_neon<SRC, OUT>(w_row, s_row, b_row, ng, gs, out_row);       \
    return;                                                                    \
  } while (0)

  if (scales_dtype_ == PleDtype::kBF16) {
    if (out_dtype == PleDtype::kBF16) MTPLX_DISPATCH_DQ(PleDtype::kBF16, PleDtype::kBF16);
    if (out_dtype == PleDtype::kF16) MTPLX_DISPATCH_DQ(PleDtype::kBF16, PleDtype::kF16);
    MTPLX_DISPATCH_DQ(PleDtype::kBF16, PleDtype::kF32);
  } else if (scales_dtype_ == PleDtype::kF16) {
    if (out_dtype == PleDtype::kF16) MTPLX_DISPATCH_DQ(PleDtype::kF16, PleDtype::kF16);
    if (out_dtype == PleDtype::kBF16) MTPLX_DISPATCH_DQ(PleDtype::kF16, PleDtype::kBF16);
    MTPLX_DISPATCH_DQ(PleDtype::kF16, PleDtype::kF32);
  } else {
    if (out_dtype == PleDtype::kF32) MTPLX_DISPATCH_DQ(PleDtype::kF32, PleDtype::kF32);
    if (out_dtype == PleDtype::kF16) MTPLX_DISPATCH_DQ(PleDtype::kF32, PleDtype::kF16);
    MTPLX_DISPATCH_DQ(PleDtype::kF32, PleDtype::kBF16);
  }
#undef MTPLX_DISPATCH_DQ
#else
  const size_t out_elem = ple_dtype_itemsize(out_dtype);
  const uint32_t vals_per_byte = 8u / bits_;
  const uint32_t qmask = (1u << bits_) - 1u;
  uint8_t* op = out_row;
  for (uint32_t g = 0; g < ng; ++g) {
    const float sc = load_meta_f32(s_row, g, scales_dtype_);
    const float bi = load_meta_f32(b_row, g, scales_dtype_);
    const uint32_t base_col = g * gs;
    for (uint32_t k = 0; k < gs; ++k) {
      const uint32_t col = base_col + k;
      const uint8_t byte = w_row[col / vals_per_byte];
      const uint32_t shift = (col % vals_per_byte) * bits_;
      const float q = static_cast<float>((byte >> shift) & qmask);
      store_rounded_scalar(std::fmaf(q, sc, bi), scales_dtype_, out_dtype, op);
      op += out_elem;
    }
  }
#endif
}

void PleSsdTable::record_timing_us(uint64_t elapsed_ns) noexcept {
  stat_total_gather_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
  stat_last_gather_ns_.store(elapsed_ns, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Core synchronous execution
// ---------------------------------------------------------------------------

void PleSsdTable::execute_raw_locked(
    const uint64_t* row_ids,
    size_t count,
    uint8_t* out_weights,
    uint8_t* out_scales,
    uint8_t* out_biases) {
  const uint64_t t0 = now_ns();
  stat_native_calls_.fetch_add(1, std::memory_order_relaxed);
  if (count == 0) {
    record_timing_us(now_ns() - t0);
    return;
  }

  DedupPlan plan;
  plan.build(row_ids, count, num_rows_);
  const size_t ucount = plan.unique_count;
  const bool all_unique = (ucount == count);

  const bool want_w = (out_weights != nullptr);
  const bool want_s = (has_metadata_ && out_scales != nullptr);
  const bool want_b = (has_metadata_ && out_biases != nullptr);

  GatherCounts counts;

  if (all_unique) {
    // Write straight into caller output buffers with zero intermediate copy or scatter!
    gather_unique_with_hot_cache(
        plan.unique_ids, ucount, out_weights, want_s ? out_scales : nullptr, want_b ? out_biases : nullptr, &counts);
  } else {
    // Gather unique rows once, then single scatter pass into output positions.
    // For small decode batches, use stack scratch for zero heap allocation.
    std::vector<uint8_t> uniq_w_heap;
    std::vector<uint8_t> uniq_s_heap;
    std::vector<uint8_t> uniq_b_heap;
    uint8_t stack_w[kSmallBounceBytes];
    uint8_t stack_s[8192];
    uint8_t stack_b[8192];

    uint8_t* uniq_w = nullptr;
    uint8_t* uniq_s = nullptr;
    uint8_t* uniq_b = nullptr;
    if (want_w) {
      const size_t bytes = ucount * weight_row_bytes_;
      if (bytes <= sizeof(stack_w)) {
        uniq_w = stack_w;
      } else {
        uniq_w_heap.resize(bytes);
        uniq_w = uniq_w_heap.data();
      }
    }
    if (want_s) {
      const size_t bytes = ucount * meta_row_bytes_;
      if (bytes <= sizeof(stack_s)) {
        uniq_s = stack_s;
      } else {
        uniq_s_heap.resize(bytes);
        uniq_s = uniq_s_heap.data();
      }
    }
    if (want_b) {
      const size_t bytes = ucount * meta_row_bytes_;
      if (bytes <= sizeof(stack_b)) {
        uniq_b = stack_b;
      } else {
        uniq_b_heap.resize(bytes);
        uniq_b = uniq_b_heap.data();
      }
    }

    gather_unique_with_hot_cache(plan.unique_ids, ucount, uniq_w, uniq_s, uniq_b, &counts);

    if (want_w) {
      scatter_rows(uniq_w, plan.inverse, count, weight_row_bytes_, out_weights);
    }
    if (want_s) {
      scatter_rows(uniq_s, plan.inverse, count, meta_row_bytes_, out_scales);
    }
    if (want_b) {
      scatter_rows(uniq_b, plan.inverse, count, meta_row_bytes_, out_biases);
    }
  }

  stat_total_rows_.fetch_add(count, std::memory_order_relaxed);
  stat_unique_rows_.fetch_add(ucount, std::memory_order_relaxed);
  stat_warm_mmap_rows_.fetch_add(counts.w_mmap + counts.w_hot, std::memory_order_relaxed);
  stat_mmap_warm_rows_.fetch_add(counts.w_mmap, std::memory_order_relaxed);
  stat_hot_cache_hits_.fetch_add(counts.w_hot, std::memory_order_relaxed);
  stat_hot_cache_misses_.fetch_add(counts.w_hot_miss, std::memory_order_relaxed);
  stat_cold_pread_rows_.fetch_add(counts.w_cold, std::memory_order_relaxed);
  stat_weight_pread_calls_.fetch_add(counts.w_calls, std::memory_order_relaxed);
  stat_meta_pread_calls_.fetch_add(counts.s_calls + counts.b_calls, std::memory_order_relaxed);
  stat_meta_warm_rows_.fetch_add(counts.s_warm + counts.b_warm, std::memory_order_relaxed);
  stat_meta_cold_rows_.fetch_add(counts.s_cold + counts.b_cold, std::memory_order_relaxed);
  record_timing_us(now_ns() - t0);
}

void PleSsdTable::gather_raw_into(
    const uint64_t* row_ids,
    size_t count,
    uint8_t* out_weights,
    uint8_t* out_scales,
    uint8_t* out_biases) {
  OpGuard guard(this);
  execute_raw_locked(row_ids, count, out_weights, out_scales, out_biases);
}

void PleSsdTable::gather_indexed_into(
    const uint64_t* unique_ids,
    size_t unique_count,
    const uint32_t* inverse,
    size_t out_count,
    uint8_t* out_weights,
    uint8_t* out_scales,
    uint8_t* out_biases) {
  OpGuard guard(this);
  const uint64_t t0 = now_ns();
  stat_native_calls_.fetch_add(1, std::memory_order_relaxed);
  if (out_count == 0) {
    record_timing_us(now_ns() - t0);
    return;
  }
  for (size_t u = 0; u < unique_count; ++u) {
    if (unique_ids[u] >= num_rows_) {
      throw std::out_of_range(
          "PleSsdTable unique row_id out of bounds: " + std::to_string(unique_ids[u]) +
          " (num_rows=" + std::to_string(num_rows_) + ")");
    }
  }
  for (size_t i = 0; i < out_count; ++i) {
    if (inverse[i] >= unique_count) {
      throw std::out_of_range(
          "PleSsdTable inverse index out of bounds: " + std::to_string(inverse[i]) +
          " (unique_count=" + std::to_string(unique_count) + ")");
    }
  }

  const bool want_w = (out_weights != nullptr);
  const bool want_s = (has_metadata_ && out_scales != nullptr);
  const bool want_b = (has_metadata_ && out_biases != nullptr);

  std::vector<uint8_t> uniq_w(want_w ? unique_count * weight_row_bytes_ : 0);
  std::vector<uint8_t> uniq_s(want_s ? unique_count * meta_row_bytes_ : 0);
  std::vector<uint8_t> uniq_b(want_b ? unique_count * meta_row_bytes_ : 0);

  GatherCounts counts;
  gather_unique_with_hot_cache(
      unique_ids,
      unique_count,
      want_w ? uniq_w.data() : nullptr,
      want_s ? uniq_s.data() : nullptr,
      want_b ? uniq_b.data() : nullptr,
      &counts);

  if (want_w) {
    scatter_rows(uniq_w.data(), inverse, out_count, weight_row_bytes_, out_weights);
  }
  if (want_s) {
    scatter_rows(uniq_s.data(), inverse, out_count, meta_row_bytes_, out_scales);
  }
  if (want_b) {
    scatter_rows(uniq_b.data(), inverse, out_count, meta_row_bytes_, out_biases);
  }

  stat_total_rows_.fetch_add(out_count, std::memory_order_relaxed);
  stat_unique_rows_.fetch_add(unique_count, std::memory_order_relaxed);
  stat_warm_mmap_rows_.fetch_add(counts.w_mmap + counts.w_hot, std::memory_order_relaxed);
  stat_mmap_warm_rows_.fetch_add(counts.w_mmap, std::memory_order_relaxed);
  stat_hot_cache_hits_.fetch_add(counts.w_hot, std::memory_order_relaxed);
  stat_hot_cache_misses_.fetch_add(counts.w_hot_miss, std::memory_order_relaxed);
  stat_cold_pread_rows_.fetch_add(counts.w_cold, std::memory_order_relaxed);
  stat_weight_pread_calls_.fetch_add(counts.w_calls, std::memory_order_relaxed);
  stat_meta_pread_calls_.fetch_add(counts.s_calls + counts.b_calls, std::memory_order_relaxed);
  stat_meta_warm_rows_.fetch_add(counts.s_warm + counts.b_warm, std::memory_order_relaxed);
  stat_meta_cold_rows_.fetch_add(counts.s_cold + counts.b_cold, std::memory_order_relaxed);
  record_timing_us(now_ns() - t0);
}

void PleSsdTable::execute_dequant_locked(
    const uint64_t* row_ids, size_t count, PleDtype out_dtype, uint8_t* out_buf) {
  if (!ple_dtype_is_float(out_dtype)) {
    throw std::invalid_argument("PleSsdTable: dequant out_dtype must be bf16, f16, or f32");
  }
  if (bits_ == 0 && !ple_dtype_is_float(weight_dtype_)) {
    throw std::invalid_argument("PleSsdTable: cannot dequantize integer raw table");
  }
  const uint64_t t0 = now_ns();
  stat_native_calls_.fetch_add(1, std::memory_order_relaxed);
  stat_dequant_calls_.fetch_add(1, std::memory_order_relaxed);
  if (count == 0) {
    record_timing_us(now_ns() - t0);
    return;
  }

  DedupPlan plan;
  plan.build(row_ids, count, num_rows_);
  const size_t ucount = plan.unique_count;
  const bool all_unique = (ucount == count);
  const size_t out_row_bytes = static_cast<size_t>(dim_) * ple_dtype_itemsize(out_dtype);

  // Fast fused L1 decode path: when metadata is pinned (or bits == 0) and batch is small,
  // hot-cache and warm-mmap rows dequantize straight into out without extra buffers.
  if (ucount <= small_mincore_limit_ && (!has_metadata_ || pin_metadata_)) {
    std::vector<uint8_t> uniq_out_heap;
    uint8_t stack_out[kSmallBounceBytes];
    uint8_t* target = out_buf;
    if (!all_unique) {
      const size_t bytes = ucount * out_row_bytes;
      if (bytes <= sizeof(stack_out)) {
        target = stack_out;
      } else {
        uniq_out_heap.resize(bytes);
        target = uniq_out_heap.data();
      }
    }

    const size_t wb = weight_row_bytes_;
    const size_t mb = meta_row_bytes_;
    const uint64_t stride = weight_region_.row_stride;
    const uint64_t reg_off = weight_region_.region_offset;
    const uint64_t map_off = weight_region_.map_aligned_offset;
    const uint8_t* map_base = weight_region_.map_base;
    const uint64_t page_mask = static_cast<uint64_t>(page_size_) - 1;
    const bool can_mincore = (!nocache_ && map_base != nullptr);
    const bool use_hot = hot_cache_.enabled();

    RowReadReq stack_cold[kSmallMincoreLimit];
    std::vector<RowReadReq> heap_cold;
    RowReadReq* cold = stack_cold;
    if (ucount > kSmallMincoreLimit) {
      heap_cold.resize(ucount);
      cold = heap_cold.data();
    }
    size_t cold_count = 0;
    uint64_t mmap_warm_count = 0;
    uint64_t hot_hits = 0;
    uint64_t hot_misses = 0;
    char stack_vec[16];
    std::vector<char> heap_vec;
    alignas(16) uint8_t stack_w_tmp[256];
    std::vector<uint8_t> heap_w_tmp;
    uint8_t* w_tmp = stack_w_tmp;
    if (use_hot && wb > sizeof(stack_w_tmp)) {
      heap_w_tmp.resize(wb);
      w_tmp = heap_w_tmp.data();
    }

    for (size_t u = 0; u < ucount; ++u) {
      const uint64_t rid = plan.unique_ids[u];
      if (use_hot) {
        if (hot_cache_.lookup(rid, w_tmp, nullptr, nullptr)) {
          const uint8_t* s_ptr = has_metadata_ ? (pinned_scales_.ptr + rid * mb) : nullptr;
          const uint8_t* b_ptr = has_metadata_ ? (pinned_biases_.ptr + rid * mb) : nullptr;
          dequant_row(w_tmp, s_ptr, b_ptr, out_dtype, target + u * out_row_bytes);
          ++hot_hits;
          continue;
        }
        ++hot_misses;
      }
      const uint64_t file_off = reg_off + rid * stride;
      if (can_mincore) {
        const uint64_t rel_off = file_off - map_off;
        const uint64_t p_start = rel_off & ~page_mask;
        const uint64_t p_end = (rel_off + wb + page_mask) & ~page_mask;
        const size_t span_len = static_cast<size_t>(p_end - p_start);
        const size_t n_pages = span_len >> page_shift_;

        char* vec = stack_vec;
        if (n_pages > sizeof(stack_vec)) {
          if (heap_vec.size() < n_pages) heap_vec.resize(n_pages);
          vec = heap_vec.data();
        }
        bool resident = (::mincore(map_base + p_start, span_len, vec) == 0);
        if (resident) {
          for (size_t p = 0; p < n_pages; ++p) {
            if ((static_cast<unsigned char>(vec[p]) & MINCORE_INCORE) == 0) {
              resident = false;
              break;
            }
          }
        }
        if (resident) {
          const uint8_t* w_ptr = map_base + rel_off;
          if (use_hot) {
            hot_cache_.insert(rid, w_ptr, nullptr, nullptr);
          }
          const uint8_t* s_ptr = has_metadata_ ? (pinned_scales_.ptr + rid * mb) : nullptr;
          const uint8_t* b_ptr = has_metadata_ ? (pinned_biases_.ptr + rid * mb) : nullptr;
          dequant_row(w_ptr, s_ptr, b_ptr, out_dtype, target + u * out_row_bytes);
          ++mmap_warm_count;
          continue;
        }
      }
      cold[cold_count++] = RowReadReq{file_off, static_cast<uint32_t>(u)};
    }

    uint64_t pread_calls = 0;
    if (cold_count > 0) {
      if (cold_count > 1) {
        std::sort(
            cold,
            cold + cold_count,
            [](const RowReadReq& a, const RowReadReq& b) { return a.file_off < b.file_off; });
      }
      PreadSpan stack_spans[kSmallMincoreLimit];
      std::vector<PreadSpan> heap_spans;
      PreadSpan* spans = stack_spans;
      if (cold_count > kSmallMincoreLimit) {
        heap_spans.resize(cold_count);
        spans = heap_spans.data();
      }
      const size_t span_count = build_coalesced_spans(
          cold,
          cold_count,
          wb,
          page_shift_,
          coalesce_gap_bytes_,
          max_coalesce_span_bytes_,
          spans);
      pread_calls = span_count;

      auto run_cold_span = [&](const PreadSpan& sp) noexcept -> std::string {
        const size_t span_len = static_cast<size_t>(sp.end - sp.start);
        uint8_t stack_buf[kSmallBounceBytes];
        std::vector<uint8_t> bounce;
        uint8_t* buf = stack_buf;
        if (span_len > kSmallBounceBytes) {
          try {
            bounce.resize(span_len);
          } catch (const std::exception& e) {
            return std::string("bounce allocation failed: ") + e.what();
          }
          buf = bounce.data();
        }
        std::string err = pread_full(weight_region_.fd, buf, span_len, sp.start);
        if (!err.empty()) {
          return err;
        }
        // Populate hot cache and dequantize each row immediately while hot in L1 cache.
        for (uint32_t k = 0; k < sp.count; ++k) {
          const RowReadReq& req = cold[sp.first_idx + k];
          const uint64_t rid = plan.unique_ids[req.uniq_idx];
          const uint8_t* w_ptr = buf + static_cast<size_t>(req.file_off - sp.start);
          if (use_hot) {
            hot_cache_.insert(rid, w_ptr, nullptr, nullptr);
          }
          const uint8_t* s_ptr = has_metadata_ ? (pinned_scales_.ptr + rid * mb) : nullptr;
          const uint8_t* b_ptr = has_metadata_ ? (pinned_biases_.ptr + rid * mb) : nullptr;
          dequant_row(
              w_ptr,
              s_ptr,
              b_ptr,
              out_dtype,
              target + static_cast<size_t>(req.uniq_idx) * out_row_bytes);
        }
        return {};
      };

      if (span_count == 1) {
        std::string err = run_cold_span(spans[0]);
        if (!err.empty()) {
          throw std::runtime_error("PleSsdTable: " + err);
        }
      } else {
        const size_t max_workers = (span_count >= 128) ? kMaxIoWorkersLarge : kMaxIoWorkersSmall;
        struct ColdShared {
          std::atomic<bool> failed{false};
          std::mutex err_mu;
          std::string first_err;
        } shared;
        PleIoPool::instance().parallel_for(span_count, max_workers, [&](size_t idx) noexcept {
          if (shared.failed.load(std::memory_order_relaxed)) {
            return;
          }
          std::string err = run_cold_span(spans[idx]);
          if (!err.empty()) {
            if (!shared.failed.exchange(true, std::memory_order_acq_rel)) {
              std::lock_guard<std::mutex> lock(shared.err_mu);
              shared.first_err = std::move(err);
            }
          }
        });
        if (shared.failed.load(std::memory_order_acquire)) {
          throw std::runtime_error("PleSsdTable: " + shared.first_err);
        }
      }
    }

    if (!all_unique) {
      scatter_rows(target, plan.inverse, count, out_row_bytes, out_buf);
    }

    stat_total_rows_.fetch_add(count, std::memory_order_relaxed);
    stat_unique_rows_.fetch_add(ucount, std::memory_order_relaxed);
    stat_warm_mmap_rows_.fetch_add(mmap_warm_count + hot_hits, std::memory_order_relaxed);
    stat_mmap_warm_rows_.fetch_add(mmap_warm_count, std::memory_order_relaxed);
    stat_hot_cache_hits_.fetch_add(hot_hits, std::memory_order_relaxed);
    stat_hot_cache_misses_.fetch_add(hot_misses, std::memory_order_relaxed);
    stat_cold_pread_rows_.fetch_add(cold_count, std::memory_order_relaxed);
    stat_weight_pread_calls_.fetch_add(pread_calls, std::memory_order_relaxed);
    record_timing_us(now_ns() - t0);
    return;
  }

  // Fast fused L1 decode path for unpinned single-IO interleaved records:
  // hot-cache hits, warm interleaved mmap rows, and cold single-IO pread spans
  // dequantize straight into out without intermediate field-unpack copies.
  if (ucount <= small_mincore_limit_ && has_metadata_ && !pin_metadata_ && interleaved_single_io_) {
    std::vector<uint8_t> uniq_out_heap;
    uint8_t stack_out[kSmallBounceBytes];
    uint8_t* target = out_buf;
    if (!all_unique) {
      const size_t bytes = ucount * out_row_bytes;
      if (bytes <= sizeof(stack_out)) {
        target = stack_out;
      } else {
        uniq_out_heap.resize(bytes);
        target = uniq_out_heap.data();
      }
    }

    const size_t wb = weight_row_bytes_;
    const size_t mb = meta_row_bytes_;
    const size_t rec_bytes = interleaved_record_bytes_;
    const uint64_t stride = interleaved_region_.row_stride;
    const uint64_t reg_off = interleaved_region_.region_offset;
    const uint64_t map_off = interleaved_region_.map_aligned_offset;
    const uint8_t* map_base = interleaved_region_.map_base;
    const uint64_t page_mask = static_cast<uint64_t>(page_size_) - 1;
    const bool can_mincore = (!nocache_ && map_base != nullptr);
    const bool use_hot = hot_cache_.enabled();

    RowReadReq stack_cold[kSmallMincoreLimit];
    std::vector<RowReadReq> heap_cold;
    RowReadReq* cold = stack_cold;
    if (ucount > kSmallMincoreLimit) {
      heap_cold.resize(ucount);
      cold = heap_cold.data();
    }
    size_t cold_count = 0;
    uint64_t mmap_warm_count = 0;
    uint64_t hot_hits = 0;
    uint64_t hot_misses = 0;
    char stack_vec[16];
    std::vector<char> heap_vec;
    alignas(16) uint8_t stack_w_tmp[256];
    alignas(16) uint8_t stack_s_tmp[128];
    alignas(16) uint8_t stack_b_tmp[128];
    std::vector<uint8_t> heap_w_tmp, heap_s_tmp, heap_b_tmp;
    uint8_t* w_tmp = stack_w_tmp;
    uint8_t* s_tmp = stack_s_tmp;
    uint8_t* b_tmp = stack_b_tmp;
    if (use_hot) {
      if (wb > sizeof(stack_w_tmp)) {
        heap_w_tmp.resize(wb);
        w_tmp = heap_w_tmp.data();
      }
      if (mb > sizeof(stack_s_tmp)) {
        heap_s_tmp.resize(mb);
        s_tmp = heap_s_tmp.data();
      }
      if (mb > sizeof(stack_b_tmp)) {
        heap_b_tmp.resize(mb);
        b_tmp = heap_b_tmp.data();
      }
    }

    for (size_t u = 0; u < ucount; ++u) {
      const uint64_t rid = plan.unique_ids[u];
      if (use_hot) {
        if (hot_cache_.lookup(rid, w_tmp, s_tmp, b_tmp)) {
          dequant_row(w_tmp, s_tmp, b_tmp, out_dtype, target + u * out_row_bytes);
          ++hot_hits;
          continue;
        }
        ++hot_misses;
      }
      const uint64_t file_off = reg_off + rid * stride;
      if (can_mincore) {
        const uint64_t rel_off = file_off - map_off;
        const uint64_t p_start = rel_off & ~page_mask;
        const uint64_t p_end = (rel_off + rec_bytes + page_mask) & ~page_mask;
        const size_t span_len = static_cast<size_t>(p_end - p_start);
        const size_t n_pages = span_len >> page_shift_;

        char* vec = stack_vec;
        if (n_pages > sizeof(stack_vec)) {
          if (heap_vec.size() < n_pages) heap_vec.resize(n_pages);
          vec = heap_vec.data();
        }
        bool resident = (::mincore(map_base + p_start, span_len, vec) == 0);
        if (resident) {
          for (size_t p = 0; p < n_pages; ++p) {
            if ((static_cast<unsigned char>(vec[p]) & MINCORE_INCORE) == 0) {
              resident = false;
              break;
            }
          }
        }
        if (resident) {
          const uint8_t* rec = map_base + rel_off;
          if (use_hot) {
            hot_cache_.insert(rid, rec, rec + wb, rec + wb + mb);
          }
          dequant_row(rec, rec + wb, rec + wb + mb, out_dtype, target + u * out_row_bytes);
          ++mmap_warm_count;
          continue;
        }
      }
      cold[cold_count++] = RowReadReq{file_off, static_cast<uint32_t>(u)};
    }

    uint64_t pread_calls = 0;
    if (cold_count > 0) {
      if (cold_count > 1) {
        std::sort(
            cold,
            cold + cold_count,
            [](const RowReadReq& a, const RowReadReq& b) { return a.file_off < b.file_off; });
      }
      PreadSpan stack_spans[kSmallMincoreLimit];
      std::vector<PreadSpan> heap_spans;
      PreadSpan* spans = stack_spans;
      if (cold_count > kSmallMincoreLimit) {
        heap_spans.resize(cold_count);
        spans = heap_spans.data();
      }
      const size_t span_count = build_coalesced_spans(
          cold,
          cold_count,
          rec_bytes,
          page_shift_,
          coalesce_gap_bytes_,
          max_coalesce_span_bytes_,
          spans);
      pread_calls = span_count;

      auto run_cold_span = [&](const PreadSpan& sp) noexcept -> std::string {
        const size_t span_len = static_cast<size_t>(sp.end - sp.start);
        uint8_t stack_buf[kSmallBounceBytes];
        std::vector<uint8_t> bounce;
        uint8_t* buf = stack_buf;
        if (span_len > kSmallBounceBytes) {
          try {
            bounce.resize(span_len);
          } catch (const std::exception& e) {
            return std::string("bounce allocation failed: ") + e.what();
          }
          buf = bounce.data();
        }
        std::string err = pread_full(interleaved_region_.fd, buf, span_len, sp.start);
        if (!err.empty()) {
          return err;
        }
        for (uint32_t k = 0; k < sp.count; ++k) {
          const RowReadReq& req = cold[sp.first_idx + k];
          const uint64_t rid = plan.unique_ids[req.uniq_idx];
          const uint8_t* rec = buf + static_cast<size_t>(req.file_off - sp.start);
          if (use_hot) {
            hot_cache_.insert(rid, rec, rec + wb, rec + wb + mb);
          }
          dequant_row(
              rec,
              rec + wb,
              rec + wb + mb,
              out_dtype,
              target + static_cast<size_t>(req.uniq_idx) * out_row_bytes);
        }
        return {};
      };

      if (span_count == 1) {
        std::string err = run_cold_span(spans[0]);
        if (!err.empty()) {
          throw std::runtime_error("PleSsdTable: " + err);
        }
      } else {
        const size_t max_workers = (span_count >= 128) ? kMaxIoWorkersLarge : kMaxIoWorkersSmall;
        struct ColdShared {
          std::atomic<bool> failed{false};
          std::mutex err_mu;
          std::string first_err;
        } shared;
        PleIoPool::instance().parallel_for(span_count, max_workers, [&](size_t idx) noexcept {
          if (shared.failed.load(std::memory_order_relaxed)) {
            return;
          }
          std::string err = run_cold_span(spans[idx]);
          if (!err.empty()) {
            if (!shared.failed.exchange(true, std::memory_order_acq_rel)) {
              std::lock_guard<std::mutex> lock(shared.err_mu);
              shared.first_err = std::move(err);
            }
          }
        });
        if (shared.failed.load(std::memory_order_acquire)) {
          throw std::runtime_error("PleSsdTable: " + shared.first_err);
        }
      }
    }

    if (!all_unique) {
      scatter_rows(target, plan.inverse, count, out_row_bytes, out_buf);
    }

    stat_total_rows_.fetch_add(count, std::memory_order_relaxed);
    stat_unique_rows_.fetch_add(ucount, std::memory_order_relaxed);
    stat_warm_mmap_rows_.fetch_add(mmap_warm_count + hot_hits, std::memory_order_relaxed);
    stat_mmap_warm_rows_.fetch_add(mmap_warm_count, std::memory_order_relaxed);
    stat_hot_cache_hits_.fetch_add(hot_hits, std::memory_order_relaxed);
    stat_hot_cache_misses_.fetch_add(hot_misses, std::memory_order_relaxed);
    stat_cold_pread_rows_.fetch_add(cold_count, std::memory_order_relaxed);
    stat_weight_pread_calls_.fetch_add(pread_calls, std::memory_order_relaxed);
    stat_meta_warm_rows_.fetch_add(hot_hits * 2, std::memory_order_relaxed);
    record_timing_us(now_ns() - t0);
    return;
  }

  // General path (large batch or unpinned metadata): gather unique rows then parallel NEON dequant.
  uint8_t stack_uw[kSmallBounceBytes];
  uint8_t stack_us[8192];
  uint8_t stack_ub[8192];
  std::vector<uint8_t> uniq_w_heap;
  std::vector<uint8_t> uniq_s_heap;
  std::vector<uint8_t> uniq_b_heap;
  const size_t uw_bytes = ucount * weight_row_bytes_;
  uint8_t* uniq_w = stack_uw;
  if (uw_bytes > sizeof(stack_uw)) {
    uniq_w_heap.resize(uw_bytes);
    uniq_w = uniq_w_heap.data();
  }
  uint8_t* uniq_s = nullptr;
  uint8_t* uniq_b = nullptr;
  if (has_metadata_ && !pin_metadata_) {
    const size_t um_bytes = ucount * meta_row_bytes_;
    if (um_bytes <= sizeof(stack_us)) {
      uniq_s = stack_us;
      uniq_b = stack_ub;
    } else {
      uniq_s_heap.resize(um_bytes);
      uniq_b_heap.resize(um_bytes);
      uniq_s = uniq_s_heap.data();
      uniq_b = uniq_b_heap.data();
    }
  }

  GatherCounts counts;
  gather_unique_with_hot_cache(plan.unique_ids, ucount, uniq_w, uniq_s, uniq_b, &counts);

  std::vector<uint8_t> uniq_out_heap;
  uint8_t* target = out_buf;
  if (!all_unique) {
    uniq_out_heap.resize(ucount * out_row_bytes);
    target = uniq_out_heap.data();
  }

  const uint8_t* w_base = uniq_w;
  const uint8_t* s_base = (has_metadata_ && !pin_metadata_) ? uniq_s : pinned_scales_.ptr;
  const uint8_t* b_base = (has_metadata_ && !pin_metadata_) ? uniq_b : pinned_biases_.ptr;
  const bool use_pinned = has_metadata_ && pin_metadata_;
  const uint64_t* uids = plan.unique_ids;
  const size_t wb = weight_row_bytes_;
  const size_t mb = meta_row_bytes_;

  if (ucount < kParallelDequantMinRows) {
    for (size_t u = 0; u < ucount; ++u) {
      const uint8_t* sp = has_metadata_ ? (s_base + (use_pinned ? uids[u] : u) * mb) : nullptr;
      const uint8_t* bp = has_metadata_ ? (b_base + (use_pinned ? uids[u] : u) * mb) : nullptr;
      dequant_row(w_base + u * wb, sp, bp, out_dtype, target + u * out_row_bytes);
    }
  } else {
    const size_t workers = std::min<size_t>(8, (ucount + 127) / 128);
    const size_t chunk = (ucount + workers - 1) / workers;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(workers, q, ^(size_t w) {
      const size_t lo = w * chunk;
      const size_t hi = std::min(ucount, lo + chunk);
      for (size_t u = lo; u < hi; ++u) {
        const uint8_t* sp = has_metadata_ ? (s_base + (use_pinned ? uids[u] : u) * mb) : nullptr;
        const uint8_t* bp = has_metadata_ ? (b_base + (use_pinned ? uids[u] : u) * mb) : nullptr;
        dequant_row(w_base + u * wb, sp, bp, out_dtype, target + u * out_row_bytes);
      }
    });
  }

  if (!all_unique) {
    scatter_rows(target, plan.inverse, count, out_row_bytes, out_buf);
  }

  stat_total_rows_.fetch_add(count, std::memory_order_relaxed);
  stat_unique_rows_.fetch_add(ucount, std::memory_order_relaxed);
  stat_warm_mmap_rows_.fetch_add(counts.w_mmap + counts.w_hot, std::memory_order_relaxed);
  stat_mmap_warm_rows_.fetch_add(counts.w_mmap, std::memory_order_relaxed);
  stat_hot_cache_hits_.fetch_add(counts.w_hot, std::memory_order_relaxed);
  stat_hot_cache_misses_.fetch_add(counts.w_hot_miss, std::memory_order_relaxed);
  stat_cold_pread_rows_.fetch_add(counts.w_cold, std::memory_order_relaxed);
  stat_weight_pread_calls_.fetch_add(counts.w_calls, std::memory_order_relaxed);
  stat_meta_pread_calls_.fetch_add(counts.s_calls + counts.b_calls, std::memory_order_relaxed);
  stat_meta_warm_rows_.fetch_add(counts.s_warm + counts.b_warm, std::memory_order_relaxed);
  stat_meta_cold_rows_.fetch_add(counts.s_cold + counts.b_cold, std::memory_order_relaxed);
  record_timing_us(now_ns() - t0);
}

void PleSsdTable::gather_dequant_into(
    const uint64_t* row_ids, size_t count, PleDtype out_dtype, uint8_t* out_buf) {
  OpGuard guard(this);
  execute_dequant_locked(row_ids, count, out_dtype, out_buf);
}

// ---------------------------------------------------------------------------
// Async GCD overlap API (zero Python threads)
// ---------------------------------------------------------------------------

std::shared_ptr<PleAsyncTask> PleSsdTable::launch_async_task(
    std::vector<uint64_t> row_ids,
    bool dequant,
    PleDtype out_dtype,
    bool use_external_out,
    uint8_t* external_out) {
  if (dequant) {
    if (!ple_dtype_is_float(out_dtype)) {
      throw std::invalid_argument("PleSsdTable: dequant out_dtype must be bf16, f16, or f32");
    }
    if (bits_ == 0 && !ple_dtype_is_float(weight_dtype_)) {
      throw std::invalid_argument("PleSsdTable: cannot dequantize integer raw table");
    }
  }
  if (!try_enter_op()) {
    throw std::invalid_argument("PleSsdTable is closed");
  }

  std::shared_ptr<PleAsyncTask> task;
  try {
    task = std::make_shared<PleAsyncTask>();
    task->table = shared_from_this();
    task->row_ids = std::move(row_ids);
    task->dequant = dequant;
    task->use_external_out = use_external_out;
    task->external_out = external_out;
    task->out_dtype = out_dtype;
    task->result.dequant = dequant;
    task->result.num_rows = task->row_ids.size();
    task->result.out_dtype = out_dtype;
  } catch (...) {
    exit_op();
    throw;
  }

  if (use_external_out && external_out != nullptr && !task->row_ids.empty()) {
    const size_t ext_bytes =
        task->row_ids.size() * static_cast<size_t>(dim_) * ple_dtype_itemsize(out_dtype);
    ple_register_active_stage(external_out, ext_bytes, task);
  }

  stat_async_calls_.fetch_add(1, std::memory_order_relaxed);
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  dispatch_async(q, ^{
    PleSsdTable* tbl = task->table.get();
    try {
      const size_t n = task->row_ids.size();
      if (task->dequant) {
        if (task->use_external_out) {
          tbl->execute_dequant_locked(
              task->row_ids.data(), n, task->out_dtype, task->external_out);
        } else {
          const size_t out_bytes =
              n * static_cast<size_t>(tbl->dim_) * ple_dtype_itemsize(task->out_dtype);
          task->result.dequant_out = PleAlignedBuffer(out_bytes);
          tbl->execute_dequant_locked(
              task->row_ids.data(), n, task->out_dtype, task->result.dequant_out.ptr);
        }
      } else {
        task->result.weights = PleAlignedBuffer(n * tbl->weight_row_bytes_);
        if (tbl->has_metadata_) {
          task->result.scales = PleAlignedBuffer(n * tbl->meta_row_bytes_);
          task->result.biases = PleAlignedBuffer(n * tbl->meta_row_bytes_);
        }
        tbl->execute_raw_locked(
            task->row_ids.data(),
            n,
            task->result.weights.ptr,
            tbl->has_metadata_ ? task->result.scales.ptr : nullptr,
            tbl->has_metadata_ ? task->result.biases.ptr : nullptr);
      }
    } catch (const std::out_of_range& e) {
      task->error_kind = 1;
      task->error_msg = e.what();
    } catch (const std::invalid_argument& e) {
      task->error_kind = 2;
      task->error_msg = e.what();
    } catch (const std::exception& e) {
      task->error_kind = 3;
      task->error_msg = e.what();
    } catch (...) {
      task->error_kind = 3;
      task->error_msg = "PleSsdTable: unknown async failure";
    }
    if (task->use_external_out && task->error_kind == 0) {
      // Unregister only on success so failed unjoined stages stay visible to
      // Engine::commit_run until join_async() or ~PleAsyncTask() retires them.
      ple_unregister_active_stage(task.get());
    }
    task->finished.store(true, std::memory_order_release);
    tbl->exit_op();
    dispatch_semaphore_signal(task->done_sem);
  });
  return task;
}

std::shared_ptr<PleAsyncTask> PleSsdTable::stage_async(
    std::vector<uint64_t> row_ids, bool dequant, PleDtype out_dtype) {
  return launch_async_task(std::move(row_ids), dequant, out_dtype, false, nullptr);
}

std::shared_ptr<PleAsyncTask> PleSsdTable::stage_async_into(
    std::vector<uint64_t> row_ids, PleDtype out_dtype, uint8_t* external_out) {
  return launch_async_task(std::move(row_ids), true, out_dtype, true, external_out);
}

PleAsyncResult PleSsdTable::join_async(const std::shared_ptr<PleAsyncTask>& task) {
  if (!task) {
    throw std::invalid_argument("PleSsdTable: invalid async handle");
  }
  ple_wait_async_task(task, /*spin_us=*/0);
  if (task->use_external_out) {
    ple_unregister_active_stage(task.get());
  }
  if (task->error_kind == 1) {
    throw std::out_of_range(task->error_msg);
  }
  if (task->error_kind == 2) {
    throw std::invalid_argument(task->error_msg);
  }
  if (task->error_kind != 0) {
    throw std::runtime_error(task->error_msg);
  }
  return std::move(task->result);
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

PleSsdStats PleSsdTable::stats() const noexcept {
  PleSsdStats s;
  s.native_calls = stat_native_calls_.load(std::memory_order_relaxed);
  s.total_rows = stat_total_rows_.load(std::memory_order_relaxed);
  s.unique_rows = stat_unique_rows_.load(std::memory_order_relaxed);
  s.warm_mmap_rows = stat_warm_mmap_rows_.load(std::memory_order_relaxed);
  s.mmap_warm_rows = stat_mmap_warm_rows_.load(std::memory_order_relaxed);
  s.hot_cache_hits = stat_hot_cache_hits_.load(std::memory_order_relaxed);
  s.hot_cache_misses = stat_hot_cache_misses_.load(std::memory_order_relaxed);
  s.cold_pread_rows = stat_cold_pread_rows_.load(std::memory_order_relaxed);
  s.weight_pread_calls = stat_weight_pread_calls_.load(std::memory_order_relaxed);
  s.meta_pread_calls = stat_meta_pread_calls_.load(std::memory_order_relaxed);
  s.coalesced_pread_calls = s.weight_pread_calls + s.meta_pread_calls;
  s.meta_warm_mmap_rows = stat_meta_warm_rows_.load(std::memory_order_relaxed);
  s.meta_cold_pread_rows = stat_meta_cold_rows_.load(std::memory_order_relaxed);
  const bool closed_now = is_closed();
  s.pinned_meta_bytes = closed_now ? 0 : pinned_meta_bytes_;
  s.hot_cache_bytes = closed_now ? 0 : hot_cache_bytes_;
  s.hot_cache_slots = closed_now ? 0 : hot_cache_slots_;
  s.async_calls = stat_async_calls_.load(std::memory_order_relaxed);
  s.dequant_calls = stat_dequant_calls_.load(std::memory_order_relaxed);
  s.total_gather_us = static_cast<double>(stat_total_gather_ns_.load(std::memory_order_relaxed)) * 1e-3;
  s.last_gather_us = static_cast<double>(stat_last_gather_ns_.load(std::memory_order_relaxed)) * 1e-3;
  s.small_mincore_limit = small_mincore_limit_;
  s.pin_metadata = pin_metadata_ && has_metadata_;
  s.disable_readahead = disable_readahead_;
  s.nocache = nocache_;
  s.disable_readahead_applied = disable_readahead_applied_;
  s.nocache_applied = nocache_applied_;
  s.closed = closed_now;
  return s;
}

void PleSsdTable::reset_stats() noexcept {
  stat_native_calls_.store(0, std::memory_order_relaxed);
  stat_total_rows_.store(0, std::memory_order_relaxed);
  stat_unique_rows_.store(0, std::memory_order_relaxed);
  stat_warm_mmap_rows_.store(0, std::memory_order_relaxed);
  stat_mmap_warm_rows_.store(0, std::memory_order_relaxed);
  stat_hot_cache_hits_.store(0, std::memory_order_relaxed);
  stat_hot_cache_misses_.store(0, std::memory_order_relaxed);
  stat_cold_pread_rows_.store(0, std::memory_order_relaxed);
  stat_weight_pread_calls_.store(0, std::memory_order_relaxed);
  stat_meta_pread_calls_.store(0, std::memory_order_relaxed);
  stat_meta_warm_rows_.store(0, std::memory_order_relaxed);
  stat_meta_cold_rows_.store(0, std::memory_order_relaxed);
  stat_async_calls_.store(0, std::memory_order_relaxed);
  stat_dequant_calls_.store(0, std::memory_order_relaxed);
  stat_total_gather_ns_.store(0, std::memory_order_relaxed);
  stat_last_gather_ns_.store(0, std::memory_order_relaxed);
}

std::optional<MmapZeroCopyBuffer> mmap_file_region_zero_copy(
    const std::string& path,
    uint64_t byte_offset,
    uint64_t byte_len) {
  if (byte_len == 0) {
    return std::nullopt;
  }
  const long raw_page = ::sysconf(_SC_PAGESIZE);
  if (raw_page <= 0) {
    return std::nullopt;
  }
  const uint64_t page_size = static_cast<uint64_t>(raw_page);
  if ((page_size & (page_size - 1)) != 0 || page_size > static_cast<uint64_t>(INT32_MAX)) {
    return std::nullopt;
  }

  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return std::nullopt;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return std::nullopt;
  }
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);
  if (byte_offset > file_size || byte_len > file_size - byte_offset) {
    ::close(fd);
    return std::nullopt;
  }

  const uint64_t page_off = byte_offset & ~(page_size - 1);
  const uint64_t head_pad = byte_offset - page_off;
  if (head_pad > UINT64_MAX - byte_len) {
    ::close(fd);
    return std::nullopt;
  }
  const uint64_t span = head_pad + byte_len;
  const uint64_t pages = (span + page_size - 1) / page_size;
  if (pages == 0 || pages > static_cast<uint64_t>(INT32_MAX)) {
    ::close(fd);
    return std::nullopt;
  }
  const size_t map_len = static_cast<size_t>(pages * page_size);

  void* base = ::mmap(
      nullptr,
      map_len,
      PROT_READ | PROT_WRITE,
      MAP_PRIVATE,
      fd,
      static_cast<off_t>(page_off));
  if (base == MAP_FAILED) {
    ::close(fd);
    return std::nullopt;
  }
  // Sequentially populate clean file-backed OS page cache for large tables
  // (>= 64 MiB) before marking MADV_RANDOM, preventing synchronous random
  // 16 KiB SSD page faults inside Metal prefill/decode command buffers while
  // adding zero anonymous RAM.
  const char* warm_env = std::getenv("MTPLX_PLE_GPU_MMAP_WARM");
  const bool do_warm = !(warm_env && warm_env[0] == '0' && warm_env[1] == '\0');
  if (do_warm && map_len >= (64ull << 20)) {
    struct radvisory ra { static_cast<off_t>(page_off), static_cast<int>(std::min<uint64_t>(map_len, 1ull << 30)) };
    ::fcntl(fd, F_RDADVISE, &ra);
    constexpr size_t kWarmThreads = 4;
    constexpr size_t kChunk = 2ull << 20;
    const uint64_t slice = (map_len + kWarmThreads - 1) / kWarmThreads;
    std::vector<std::thread> workers;
    workers.reserve(kWarmThreads);
    for (size_t t = 0; t < kWarmThreads; ++t) {
      const uint64_t start = t * slice;
      if (start >= map_len) break;
      const uint64_t end = std::min<uint64_t>(map_len, start + slice);
      workers.emplace_back([fd, page_off, start, end]() {
        std::vector<uint8_t> scratch(kChunk);
        uint64_t pos = start;
        while (pos < end) {
          const size_t want = static_cast<size_t>(std::min<uint64_t>(kChunk, end - pos));
          const ssize_t got = ::pread(fd, scratch.data(), want, static_cast<off_t>(page_off + pos));
          if (got <= 0) break;
          pos += static_cast<uint64_t>(got);
        }
      });
    }
    for (auto& w : workers) {
      w.join();
    }
  }
  ::close(fd);
  ::madvise(base, map_len, MADV_RANDOM);

  struct MmapReleaseState {
    void* base = nullptr;
    size_t len = 0;
    std::atomic<bool> released{false};
  };
  auto state = std::make_shared<MmapReleaseState>();
  state->base = base;
  state->len = map_len;

  mlx::core::Shape shape{
      static_cast<mlx::core::ShapeElem>(pages),
      static_cast<mlx::core::ShapeElem>(page_size)};
  mlx::core::array arr(
      base,
      std::move(shape),
      mlx::core::uint8,
      [state](void*) noexcept {
        if (!state->released.exchange(true, std::memory_order_acq_rel)) {
          ::munmap(state->base, state->len);
        }
      });

  // If MLX invoked the deleter synchronously during construction, it copied
  // the buffer instead of zero-copy wrapping it.  Decline so Python falls back
  // cleanly to mx.load without double-allocating.
  if (state->released.load(std::memory_order_acquire)) {
    return std::nullopt;
  }
  return MmapZeroCopyBuffer{std::move(arr), head_pad};
}

} // namespace mtplx_engine
