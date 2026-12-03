// MTPLX v3 Direct Pure-Metal Kernel Registry.
//
// Compiles native/kernels/v3/*.metal (and inline pure-Metal kernels) directly
// through MTLDevice + MTLFunctionConstantValues without MLX metal_kernel
// wrappers, caches compiled libraries and PSOs keyed by
//   (device_name, os_build, source_hash, chip_tier, spec_key),
// enforces bounded LRU retention + model-scoped pin retirement for A->B->A
// reloads (zero PSO/buffer/queue leaks), and counts any pipeline compiled
// while in serving mode so RuntimeReceiptABI can assert == 0.
//
// Objective-C++ with ARC. All Metal allocations execute inside @autoreleasepool
// so Python threads never leak autoreleased Metal objects.

#pragma once

#import "engine.h"
#include "v3_abi.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mlx/array.h"

namespace mtplx_engine {

namespace mx = mlx::core;

struct V3FunctionConstant {
  enum class Type : uint8_t {
    kBool = 0,
    kUInt32 = 1,
    kInt32 = 2,
    kFloat = 3,
    kUInt16 = 4,
  };

  uint32_t index = 0;
  Type type = Type::kUInt32;
  uint32_t raw_bits = 0;

  static V3FunctionConstant make_bool(uint32_t idx, bool v) {
    return V3FunctionConstant{idx, Type::kBool, v ? 1u : 0u};
  }
  static V3FunctionConstant make_u32(uint32_t idx, uint32_t v) {
    return V3FunctionConstant{idx, Type::kUInt32, v};
  }
  static V3FunctionConstant make_i32(uint32_t idx, int32_t v) {
    return V3FunctionConstant{idx, Type::kInt32, static_cast<uint32_t>(v)};
  }
  static V3FunctionConstant make_f32(uint32_t idx, float v) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v));
    std::memcpy(&bits, &v, sizeof(bits));
    return V3FunctionConstant{idx, Type::kFloat, bits};
  }
  static V3FunctionConstant make_u16(uint32_t idx, uint16_t v) {
    return V3FunctionConstant{idx, Type::kUInt16, static_cast<uint32_t>(v)};
  }
};

struct V3DeviceCapabilities {
  std::string device_name;
  std::string gpu_arch;
  std::string os_build;
  mtplx::v3_abi::ChipTier chip_tier = mtplx::v3_abi::ChipTier::kUnknown;
  bool supports_metal4 = false;
  bool supports_bfloat = false;
  uint32_t gpu_cores = 0;
  uint32_t recommended_min_tgs = 16;
  uint64_t max_buffer_length = 0;
  uint32_t max_threadgroup_memory_length = 0;
};

struct V3CompileSpec {
  std::string function_name;
  std::vector<V3FunctionConstant> constants;
  std::unordered_map<std::string, std::string> extra_defines;
  bool fast_math = false;
  std::string model_id;  // Optional owner model tag for A->B->A retirement.
  mtplx::v3_abi::ChipTier chip_tier_override = mtplx::v3_abi::ChipTier::kUnknown;
};

struct V3PipelineHandle {
  std::string cache_key;
  std::string library_key;
  std::string source_hash;
  std::string spec_key;
  std::string function_name;
  mtplx::v3_abi::ChipTier chip_tier = mtplx::v3_abi::ChipTier::kUnknown;
  id<MTLComputePipelineState> pso = nil;
  uint32_t max_total_threads_per_threadgroup = 0;
  uint32_t thread_execution_width = 0;
  uint32_t static_threadgroup_memory_length = 0;
  bool cache_hit = false;
};

struct V3RetireResult {
  size_t evicted_pipelines = 0;
  size_t evicted_libraries = 0;
  size_t retired_buffer_pins = 0;
};

struct V3RegistryStats {
  size_t cached_pipelines = 0;
  size_t cached_libraries = 0;
  size_t pinned_buffers = 0;
  size_t max_pipelines = 0;
  size_t max_libraries = 0;
  uint32_t compile_count = 0;
  uint32_t library_compile_count = 0;
  uint32_t cache_hits = 0;
  uint32_t evictions = 0;
  uint32_t pipelines_created_while_serving = 0;
  bool serving_mode = false;
  V3DeviceCapabilities caps;
};

class V3MetalRegistry {
 public:
  V3MetalRegistry(
      std::string kernel_dir = "",
      size_t max_pipelines = 512,
      size_t max_libraries = 64,
      mtplx::v3_abi::ChipTier force_chip_tier = mtplx::v3_abi::ChipTier::kUnknown);
  ~V3MetalRegistry();

  std::string init(id<MTLDevice> device = nil);
  bool initialized() const {
    return device_ != nil;
  }
  id<MTLDevice> device() const {
    return device_;
  }
  const V3DeviceCapabilities& capabilities() const {
    return caps_;
  }
  const std::string& kernel_dir() const {
    return kernel_dir_;
  }
  void set_kernel_dir(const std::string& dir);

  // Compile & cache a kernel from a .metal file inside kernel_dir_ (or absolute path).
  std::string compile_file(
      const std::string& filename,
      const V3CompileSpec& spec,
      V3PipelineHandle* out);

  // Compile & cache a kernel from inline Metal source text (resolves local #include "..."
  // against include_dir or kernel_dir_).
  std::string compile_source(
      const std::string& source_name,
      const std::string& source_text,
      const V3CompileSpec& spec,
      V3PipelineHandle* out,
      const std::string& include_dir = "");

  // Fetch an already-compiled pipeline by cache_key (never compiles).
  bool get_pipeline(const std::string& cache_key, V3PipelineHandle* out);
  bool has_pipeline(const std::string& cache_key) const;

  // Serving-mode gate: any PSO compiled while serving_mode == true increments
  // pipelines_created_while_serving() so RuntimeReceiptABI can assert == 0.
  void set_serving_mode(bool on) {
    serving_mode_.store(on, std::memory_order_release);
  }
  bool serving_mode() const {
    return serving_mode_.load(std::memory_order_acquire);
  }
  uint32_t pipelines_created_while_serving() const {
    return pipelines_created_while_serving_.load(std::memory_order_acquire);
  }
  void reset_serving_counters() {
    pipelines_created_while_serving_.store(0, std::memory_order_release);
  }

  // Model-scoped wired buffer pins + PSO/library retirement (A -> B -> A zero-leak).
  size_t pin_buffer_for_model(const std::string& model_id, const mx::array& array);
  V3RetireResult retire_model_pins(const std::string& model_id);
  V3RetireResult clear_all();

  V3RegistryStats stats() const;

  // Utility: canonical SHA-256 hex digest.
  static std::string sha256_hex(const std::string& data);
  // Utility: canonical spec key string for function name + constants + math mode.
  static std::string canonical_spec_key(const V3CompileSpec& spec);
  // Utility: resolve #include "..." directives from include_dir into one flat source.
  static std::string resolve_local_includes(
      const std::string& source_text,
      const std::string& include_dir,
      std::string* error);

 private:
  struct LibraryEntry {
    std::string key;
    std::string source_hash;
    mtplx::v3_abi::ChipTier chip_tier = mtplx::v3_abi::ChipTier::kUnknown;
    id<MTLLibrary> library = nil;
    std::unordered_set<std::string> owner_models;
    bool unscoped = false;
    std::list<std::string>::iterator lru_it;
  };

  struct PipelineEntry {
    std::string key;
    std::string library_key;
    std::string source_hash;
    std::string spec_key;
    std::string function_name;
    mtplx::v3_abi::ChipTier chip_tier = mtplx::v3_abi::ChipTier::kUnknown;
    id<MTLComputePipelineState> pso = nil;
    uint32_t max_total_threads_per_threadgroup = 0;
    uint32_t thread_execution_width = 0;
    uint32_t static_threadgroup_memory_length = 0;
    std::unordered_set<std::string> owner_models;
    bool unscoped = false;
    std::list<std::string>::iterator lru_it;
  };

  void detect_capabilities();
  void evict_pipelines_if_needed_locked();
  void evict_libraries_if_needed_locked();
  bool library_in_use_locked(const std::string& lib_key) const;

  id<MTLDevice> device_ = nil;
  std::string kernel_dir_;
  size_t max_pipelines_ = 512;
  size_t max_libraries_ = 64;
  mtplx::v3_abi::ChipTier force_chip_tier_ = mtplx::v3_abi::ChipTier::kUnknown;
  V3DeviceCapabilities caps_;

  mutable std::mutex mutex_;
  std::list<std::string> lib_lru_;
  std::unordered_map<std::string, LibraryEntry> libraries_;
  std::list<std::string> pso_lru_;
  std::unordered_map<std::string, PipelineEntry> pipelines_;
  std::unordered_map<std::string, std::vector<mx::array>> model_buffer_pins_;

  std::atomic<bool> serving_mode_{false};
  std::atomic<uint32_t> pipelines_created_while_serving_{0};
  uint32_t compile_count_ = 0;
  uint32_t library_compile_count_ = 0;
  uint32_t cache_hits_ = 0;
  uint32_t evictions_ = 0;
};

}  // namespace mtplx_engine
