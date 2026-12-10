// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Native residency-aware SSD n-gram row gather and NEON affine dequantizer.
//
// Design invariants (Class A, bit-identical to reference safetensors gather):
// - Opens each distinct backing file once (O_RDONLY | O_CLOEXEC) with read-only
//   mmap + configurable madvise (MADV_RANDOM by default).
// - Optionally pins scales and biases in contiguous unified RAM at init, cutting
//   two thirds of SSD syscalls on quantized tables.
// - Zero-GIL flat open-addressing row-ID deduplication with stack storage for
//   decode/verify batches (<= 512 rows, zero heap allocation in dedup).
// - Hybrid residency-aware gather: mincore(2) classifies unique rows into
//   page-cache-resident (direct mmap memcpy, 0 pread syscalls) and cold
//   (sorted by file offset, coalesced across same-page / close gaps, executed
//   in parallel over Apple GCD global concurrent queue).
// - Inline ARM64 NEON affine dequantization (u2/u4/u8, any valid group size
//   including 32/64/128, bf16/fp16/fp32 scales/biases) using exact single-round
//   FMA matching Metal mx.dequantize bit-for-bit.
// - Lock-free lifecycle guard (atomic closed bit + active-op counter) so
//   close() cleanly drains in-flight GCD async tasks before munmap/close.

#pragma once

#include <atomic>
#include <optional>
#include "mlx/array.h"
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <os/lock.h>
#endif

#include <dispatch/dispatch.h>

namespace mtplx_engine {

enum class PleDtype : uint8_t {
  kBF16 = 0,
  kF16 = 1,
  kF32 = 2,
  kU32 = 3,
  kU16 = 4,
  kU8 = 5,
};

size_t ple_dtype_itemsize(PleDtype dt) noexcept;
const char* ple_dtype_name(PleDtype dt) noexcept;
bool ple_dtype_from_name(const std::string& name, PleDtype* out) noexcept;
bool ple_dtype_is_float(PleDtype dt) noexcept;

// 64-byte cache-line-aligned owned buffer transferable zero-copy to NumPy.
struct PleAlignedBuffer {
  uint8_t* ptr = nullptr;
  size_t nbytes = 0;

  PleAlignedBuffer() = default;
  explicit PleAlignedBuffer(size_t bytes) : nbytes(bytes) {
    if (bytes == 0) {
      return;
    }
    void* raw = nullptr;
    if (posix_memalign(&raw, 64, bytes) != 0 || raw == nullptr) {
      throw std::bad_alloc();
    }
    ptr = static_cast<uint8_t*>(raw);
  }
  ~PleAlignedBuffer() { std::free(ptr); }

  PleAlignedBuffer(const PleAlignedBuffer&) = delete;
  PleAlignedBuffer& operator=(const PleAlignedBuffer&) = delete;

  PleAlignedBuffer(PleAlignedBuffer&& other) noexcept : ptr(other.ptr), nbytes(other.nbytes) {
    other.ptr = nullptr;
    other.nbytes = 0;
  }
  PleAlignedBuffer& operator=(PleAlignedBuffer&& other) noexcept {
    if (this != &other) {
      std::free(ptr);
      ptr = other.ptr;
      nbytes = other.nbytes;
      other.ptr = nullptr;
      other.nbytes = 0;
    }
    return *this;
  }

  uint8_t* release() noexcept {
    uint8_t* out = ptr;
    ptr = nullptr;
    nbytes = 0;
    return out;
  }
};

struct PleSsdConfig {
  std::string path;
  std::string scales_path;  // empty => share `path`
  std::string biases_path;  // empty => share `path`

  uint64_t weights_offset = 0;
  uint64_t weights_nbytes = 0;
  uint64_t row_stride_bytes = 0;

  uint64_t num_rows = 0;
  uint32_t dim = 0;
  uint32_t bits = 4;        // 0 (raw), 2, 4, or 8
  uint32_t group_size = 32; // required when bits > 0

  uint64_t scales_offset = 0;
  uint64_t scales_nbytes = 0;
  uint64_t scales_stride_bytes = 0; // 0 => contiguous meta_row_bytes

  uint64_t biases_offset = 0;
  uint64_t biases_nbytes = 0;
  uint64_t biases_stride_bytes = 0; // 0 => contiguous meta_row_bytes

  PleDtype scales_dtype = PleDtype::kBF16;
  bool pin_metadata = true;
  int madvise_mode = 1; // MADV_RANDOM
  bool disable_readahead = true;      // fcntl(fd, F_RDAHEAD, 0)
  bool nocache = false;               // fcntl(fd, F_NOCACHE, 1); auto-ON <= 36 GiB
  uint32_t small_mincore_limit = 512; // covers M=16 (272 rows) w/o heap sort
  uint32_t hot_cache_mb = 64;         // optional C++ direct-mapped row cache (0 disables)

  uint64_t coalesce_gap_bytes = 4096;
  uint64_t max_coalesce_span_bytes = 262144;
};

struct PleSsdStats {
  uint64_t native_calls = 0;
  uint64_t total_rows = 0;
  uint64_t unique_rows = 0;
  // Total warm in-memory weight rows served without pread (mmap_warm_rows + hot_cache_hits).
  uint64_t warm_mmap_rows = 0;
  uint64_t mmap_warm_rows = 0;
  uint64_t hot_cache_hits = 0;
  uint64_t hot_cache_misses = 0;
  uint64_t hot_cache_bytes = 0;
  uint64_t hot_cache_slots = 0;
  uint64_t cold_pread_rows = 0;
  uint64_t coalesced_pread_calls = 0;
  uint64_t weight_pread_calls = 0;
  uint64_t meta_pread_calls = 0;
  uint64_t meta_warm_mmap_rows = 0;
  uint64_t meta_cold_pread_rows = 0;
  uint64_t pinned_meta_bytes = 0;
  uint64_t async_calls = 0;
  uint64_t dequant_calls = 0;
  double total_gather_us = 0.0;
  double last_gather_us = 0.0;
  uint32_t small_mincore_limit = 512;
  bool pin_metadata = false;
  bool disable_readahead = true;
  bool nocache = false;
  bool disable_readahead_applied = false;
  bool nocache_applied = false;
  bool closed = false;
};

struct PleAsyncResult {
  bool dequant = false;
  size_t num_rows = 0;
  PleDtype out_dtype = PleDtype::kBF16;
  PleAlignedBuffer weights;
  PleAlignedBuffer scales;
  PleAlignedBuffer biases;
  PleAlignedBuffer dequant_out;
};

class PleSsdTable;

struct PleAsyncTask {
  std::shared_ptr<PleSsdTable> table;
  std::vector<uint64_t> row_ids;
  bool dequant = false;
  bool use_external_out = false;
  uint8_t* external_out = nullptr;
  PleDtype out_dtype = PleDtype::kBF16;
  PleAsyncResult result;
  int error_kind = 0; // 0=ok, 1=out_of_range, 2=invalid_argument, 3=runtime_error
  std::string error_msg;
  std::atomic<bool> finished{false};
  dispatch_semaphore_t done_sem = nullptr;

  PleAsyncTask();
  ~PleAsyncTask();
};

class PleSsdTable : public std::enable_shared_from_this<PleSsdTable> {
 public:
  static std::shared_ptr<PleSsdTable> open(const PleSsdConfig& cfg);
  ~PleSsdTable();

  PleSsdTable(const PleSsdTable&) = delete;
  PleSsdTable& operator=(const PleSsdTable&) = delete;

  void close() noexcept;
  bool is_closed() const noexcept;

  // Geometry accessors.
  uint64_t num_rows() const noexcept { return num_rows_; }
  uint32_t dim() const noexcept { return dim_; }
  uint32_t bits() const noexcept { return bits_; }
  uint32_t group_size() const noexcept { return group_size_; }
  uint32_t weight_cols() const noexcept { return weight_cols_; }
  uint32_t meta_cols() const noexcept { return meta_cols_; }
  size_t weight_row_bytes() const noexcept { return weight_row_bytes_; }
  size_t meta_row_bytes() const noexcept { return meta_row_bytes_; }
  bool has_metadata() const noexcept { return has_metadata_; }
  bool metadata_pinned() const noexcept { return pin_metadata_ && has_metadata_; }
  bool disable_readahead() const noexcept { return disable_readahead_; }
  bool nocache() const noexcept { return nocache_; }
  uint32_t small_mincore_limit() const noexcept { return small_mincore_limit_; }
  uint32_t hot_cache_mb() const noexcept { return hot_cache_mb_; }
  size_t hot_cache_slots() const noexcept { return is_closed() ? 0 : hot_cache_slots_; }
  uint64_t hot_cache_bytes() const noexcept { return is_closed() ? 0 : hot_cache_bytes_; }
  PleDtype scales_dtype() const noexcept { return scales_dtype_; }
  PleDtype weight_dtype() const noexcept { return weight_dtype_; }
  uint64_t pinned_meta_bytes() const noexcept {
    return is_closed() ? 0 : pinned_meta_bytes_;
  }

  // Synchronous raw gather into caller-provided contiguous buffers.
  // Any of out_weights/out_scales/out_biases may be nullptr to skip that map.
  // Throws std::out_of_range on any invalid row ID, std::invalid_argument if closed,
  // std::runtime_error on short/failed I/O.
  void gather_raw_into(
      const uint64_t* row_ids,
      size_t count,
      uint8_t* out_weights,
      uint8_t* out_scales,
      uint8_t* out_biases);

  // Synchronous raw gather when caller already computed unique rows and inverse map.
  // out_* buffers have `out_count` rows (indexed by inverse[0..out_count-1]).
  void gather_indexed_into(
      const uint64_t* unique_ids,
      size_t unique_count,
      const uint32_t* inverse,
      size_t out_count,
      uint8_t* out_weights,
      uint8_t* out_scales,
      uint8_t* out_biases);

  // Synchronous gather + inline ARM64 NEON affine dequant into caller buffer [count, dim].
  void gather_dequant_into(
      const uint64_t* row_ids,
      size_t count,
      PleDtype out_dtype,
      uint8_t* out_buf);

  // Asynchronous GCD-dispatched gather (+ optional NEON dequant).
  // Takes ownership of validated/copied row_ids.
  std::shared_ptr<PleAsyncTask> stage_async(
      std::vector<uint64_t> row_ids,
      bool dequant,
      PleDtype out_dtype);

  // Asynchronous NEON dequant directly into a caller-owned buffer (e.g. unified
  // Metal shared buffer). Caller must keep `external_out` alive until join_async.
  std::shared_ptr<PleAsyncTask> stage_async_into(
      std::vector<uint64_t> row_ids,
      PleDtype out_dtype,
      uint8_t* external_out);

  // Blocks caller (GIL should be released by binding) until task finishes.
  static PleAsyncResult join_async(const std::shared_ptr<PleAsyncTask>& task);

  PleSsdStats stats() const noexcept;
  void reset_stats() noexcept;

 private:
  struct OpenFile {
    std::string path;
    int fd = -1;
    uint64_t file_size = 0;
  };

  struct MappedRegion {
    int fd = -1;
    uint8_t* map_base = nullptr;
    size_t map_len = 0;
    uint64_t map_aligned_offset = 0;
    uint64_t region_offset = 0;
    uint64_t row_stride = 0;
    size_t row_bytes = 0;
  };

  struct OpGuard;
  friend struct OpGuard;

  PleSsdTable() = default;
  void init(const PleSsdConfig& cfg);
  bool try_enter_op() noexcept;
  void exit_op() noexcept;

  // Fixed-budget striped direct-mapped row cache (skips mincore/pread on hot rows).
  struct HotRowCache {
    static constexpr size_t kStripes = 256;
    size_t num_slots = 0;
    size_t mask = 0;
    size_t weight_bytes = 0;
    size_t meta_bytes = 0;
    size_t payload_bytes = 0;
    uint64_t memory_bytes = 0;
    bool store_meta = false;
    bool direct_index = false;
    PleAlignedBuffer keys_buf;
    PleAlignedBuffer data_buf;
#if defined(__APPLE__)
    mutable os_unfair_lock stripes[kStripes]{};
#else
    mutable std::mutex stripes[kStripes];
#endif

    HotRowCache();
    void init(
        uint64_t num_rows,
        size_t w_bytes,
        size_t m_bytes,
        bool include_meta,
        uint32_t budget_mb);
    void reset() noexcept;
    bool enabled() const noexcept { return num_slots > 0; }
    bool lookup(uint64_t rid, uint8_t* out_w, uint8_t* out_s, uint8_t* out_b) const noexcept;
    void insert(uint64_t rid, const uint8_t* w, const uint8_t* s, const uint8_t* b) noexcept;
  };

  struct GatherCounts {
    uint64_t w_hot = 0;
    uint64_t w_hot_miss = 0;
    uint64_t w_mmap = 0;
    uint64_t w_cold = 0;
    uint64_t w_calls = 0;
    uint64_t s_warm = 0;
    uint64_t s_cold = 0;
    uint64_t s_calls = 0;
    uint64_t b_warm = 0;
    uint64_t b_cold = 0;
    uint64_t b_calls = 0;
  };

  void gather_unique_with_hot_cache(
      const uint64_t* unique_ids,
      size_t unique_count,
      uint8_t* dst_w,
      uint8_t* dst_s,
      uint8_t* dst_b,
      GatherCounts* counts);

  void gather_region_unique(
      const MappedRegion& region,
      const uint64_t* unique_ids,
      size_t unique_count,
      uint8_t* dst_unique,
      uint64_t* out_warm,
      uint64_t* out_cold,
      uint64_t* out_pread_calls) const;

  void gather_interleaved_unique(
      const uint64_t* unique_ids,
      size_t unique_count,
      uint8_t* dst_w,
      uint8_t* dst_s,
      uint8_t* dst_b,
      uint64_t* out_warm,
      uint64_t* out_cold,
      uint64_t* out_pread_calls) const;

  void gather_pinned_meta_unique(
      const uint8_t* pinned_base,
      const uint64_t* unique_ids,
      size_t unique_count,
      uint8_t* dst_unique) const noexcept;

  void dequant_row(
      const uint8_t* w_row,
      const uint8_t* s_row,
      const uint8_t* b_row,
      PleDtype out_dtype,
      uint8_t* out_row) const noexcept;

  std::shared_ptr<PleAsyncTask> launch_async_task(
      std::vector<uint64_t> row_ids,
      bool dequant,
      PleDtype out_dtype,
      bool use_external_out,
      uint8_t* external_out);

  void record_timing_us(uint64_t elapsed_ns) noexcept;

  void execute_raw_locked(
      const uint64_t* row_ids,
      size_t count,
      uint8_t* out_weights,
      uint8_t* out_scales,
      uint8_t* out_biases);

  void execute_dequant_locked(
      const uint64_t* row_ids,
      size_t count,
      PleDtype out_dtype,
      uint8_t* out_buf);

  static constexpr uint64_t kClosedBit = 1ull << 63;

  // Lock-free lifecycle state: bit 63 = closed, bits 0..62 = active op count.
  std::atomic<uint64_t> lifecycle_state_{0};
  std::mutex lifecycle_mu_;
  std::condition_variable lifecycle_cv_;
  bool resources_freed_ = false;

  size_t page_size_ = 16384;
  unsigned page_shift_ = 14;
  uint64_t num_rows_ = 0;
  uint32_t dim_ = 0;
  uint32_t bits_ = 0;
  uint32_t group_size_ = 0;
  uint32_t weight_cols_ = 0;
  uint32_t meta_cols_ = 0;
  size_t weight_row_bytes_ = 0;
  size_t meta_row_bytes_ = 0;
  bool has_metadata_ = false;
  bool pin_metadata_ = false;
  bool disable_readahead_ = true;
  bool nocache_ = false;
  bool disable_readahead_applied_ = false;
  bool nocache_applied_ = false;
  uint32_t small_mincore_limit_ = 512;
  uint32_t hot_cache_mb_ = 64;
  bool interleaved_single_io_ = false;
  size_t interleaved_record_bytes_ = 0;
  PleDtype scales_dtype_ = PleDtype::kBF16;
  PleDtype weight_dtype_ = PleDtype::kU32;
  uint64_t coalesce_gap_bytes_ = 4096;
  uint64_t max_coalesce_span_bytes_ = 262144;
  uint64_t pinned_meta_bytes_ = 0;
  size_t hot_cache_slots_ = 0;
  uint64_t hot_cache_bytes_ = 0;

  std::vector<OpenFile> files_;
  MappedRegion weight_region_{};
  MappedRegion scales_region_{};
  MappedRegion biases_region_{};
  MappedRegion interleaved_region_{};

  PleAlignedBuffer pinned_scales_;
  PleAlignedBuffer pinned_biases_;
  HotRowCache hot_cache_;

  // Thread-safe relaxed counters.
  std::atomic<uint64_t> stat_native_calls_{0};
  std::atomic<uint64_t> stat_total_rows_{0};
  std::atomic<uint64_t> stat_unique_rows_{0};
  std::atomic<uint64_t> stat_warm_mmap_rows_{0};
  std::atomic<uint64_t> stat_mmap_warm_rows_{0};
  std::atomic<uint64_t> stat_hot_cache_hits_{0};
  std::atomic<uint64_t> stat_hot_cache_misses_{0};
  std::atomic<uint64_t> stat_cold_pread_rows_{0};
  std::atomic<uint64_t> stat_weight_pread_calls_{0};
  std::atomic<uint64_t> stat_meta_pread_calls_{0};
  std::atomic<uint64_t> stat_meta_warm_rows_{0};
  std::atomic<uint64_t> stat_meta_cold_rows_{0};
  std::atomic<uint64_t> stat_async_calls_{0};
  std::atomic<uint64_t> stat_dequant_calls_{0};
  std::atomic<uint64_t> stat_total_gather_ns_{0};
  std::atomic<uint64_t> stat_last_gather_ns_{0};
};

// Process-local active external-buffer stage registry enabling Engine replay
// to commit pre-PLE command buffers (embed + Layer 0) before waiting on in-flight
// SSD n-gram row gathers targeting unified Metal staging buffers.
bool ple_has_active_stages() noexcept;
bool ple_collect_overlapping_stages(
    const uint8_t* base,
    size_t nbytes,
    std::vector<std::shared_ptr<PleAsyncTask>>* out);
void ple_wait_async_task(const std::shared_ptr<PleAsyncTask>& task, uint64_t spin_us) noexcept;
void ple_unregister_active_stage(const PleAsyncTask* raw) noexcept;

struct MmapZeroCopyBuffer {
  mlx::core::array array;
  uint64_t head_pad = 0;
};

// Map ``[byte_offset, byte_offset + byte_len)`` of ``path`` page-aligned via
// ``mmap`` and wrap it into a zero-copy 2D ``uint8`` MLX array (``[pages,
// page_size]``).  Returns ``std::nullopt`` if alignment/size checks fail or if
// MLX falls back to copying instead of adopting the mapping zero-copy.
std::optional<MmapZeroCopyBuffer> mmap_file_region_zero_copy(
    const std::string& path,
    uint64_t byte_offset,
    uint64_t byte_len);

} // namespace mtplx_engine
