// Sealing a program and replaying it.

#import "executor.h"
#import "ple_ssd.h"

#include "mlx/backend/metal/event.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <ctime>
#include <atomic>
#include <dlfcn.h>
#include <limits>
#include <pthread.h>
#include <map>
#include <thread>
#include <type_traits>

// An encoder that ignores every call.  Encoding into it runs the engine's own
// loop and nothing else, which is how that loop's cost and its allocations are
// measured apart from Metal's.
@interface MTPLXNullEncoder : NSObject
@end

@implementation MTPLXNullEncoder
- (void)setComputePipelineState:(id)state {
}
- (void)setBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers
           offsets:(const NSUInteger[])offsets
         withRange:(NSRange)range {
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
}
- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
}
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer
                         indirectBufferOffset:(NSUInteger)offset
                        threadsPerThreadgroup:(MTLSize)group {
}
- (void)dispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained[])resources
                             count:(NSUInteger)count {
}
- (MTLDispatchType)dispatchType {
  return MTLDispatchTypeConcurrent;
}
@end

namespace mtplx_engine {

// Defined in ple_ssd.mm; snapshots live external-buffer stages under one lock.
void ple_snapshot_active_stages(std::vector<std::shared_ptr<PleAsyncTask>>* out);

namespace {

inline uint64_t now_ns() {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

inline uint64_t thread_cpu_ns() {
  return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
}

// Always inlined: a call that returned the buffer would hand it back
// autoreleased whenever the return handshake fails.
__attribute__((always_inline)) inline id<MTLBuffer> metal_buffer(
    const mx::allocator::Buffer& buffer) {
  return (__bridge id<MTLBuffer>)const_cast<void*>(buffer.ptr());
}

// The CPU address of a buffer's bytes, read through MLX's accessor and never
// with -contents on an id: -contents returns an inner pointer, so ARC retains
// and autoreleases the receiver to keep it alive while the pointer is in use.
// The engine is called from Python threads, which have no autorelease pool,
// so that reference was never given back: the buffer stayed allocated after
// MLX freed it, for the life of the thread, and outside MLX's count.
inline uint8_t* host_bytes(const mx::allocator::Buffer& buffer) {
  return static_cast<uint8_t*>(mx::allocator::Buffer(const_cast<void*>(buffer.ptr())).raw_ptr());
}

inline uint8_t* host_bytes(__unsafe_unretained id<MTLBuffer> buffer) {
  return static_cast<uint8_t*>(mx::allocator::Buffer((__bridge void*)buffer).raw_ptr());
}

inline mx::array::Flags unpack_flags(uint8_t bits) {
  mx::array::Flags flags;
  flags.contiguous = (bits & 1) != 0;
  flags.row_contiguous = (bits & 2) != 0;
  flags.col_contiguous = (bits & 4) != 0;
  return flags;
}

typedef void (*SetPipelineFn)(id, SEL, id<MTLComputePipelineState>);
typedef void (*SetBufferFn)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger);
typedef void (*SetBuffersFn)(
    id, SEL, const id<MTLBuffer> __unsafe_unretained*, const NSUInteger*, NSRange);
typedef void (*SetBufferOffsetFn)(id, SEL, NSUInteger, NSUInteger);
typedef void (*SetBytesFn)(id, SEL, const void*, NSUInteger, NSUInteger);
typedef void (*SetTgMemoryFn)(id, SEL, NSUInteger, NSUInteger);
typedef void (*DispatchFn)(id, SEL, MTLSize, MTLSize);
typedef void (*DispatchIndirectFn)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize);
typedef void (*BarrierScopeFn)(id, SEL, MTLBarrierScope);
typedef void (*BarrierResourcesFn)(
    id, SEL, const id<MTLResource> __unsafe_unretained*, NSUInteger);

struct DtypeName {
  const char* name;
  mx::Dtype dtype;
};

const DtypeName kDtypes[] = {
    {"bool", mx::bool_},       {"uint8", mx::uint8},     {"uint16", mx::uint16},
    {"uint32", mx::uint32},    {"uint64", mx::uint64},   {"int8", mx::int8},
    {"int16", mx::int16},      {"int32", mx::int32},     {"int64", mx::int64},
    {"float16", mx::float16},  {"float32", mx::float32}, {"float64", mx::float64},
    {"bfloat16", mx::bfloat16}, {"complex64", mx::complex64},
};

// The allocation probe.  libmalloc calls a logger, when one is set, for every
// allocation in the process; ours counts those made by the one thread that is
// probing.  The logger runs inside malloc, so it must not touch anything that
// can allocate: no thread-local storage (its first use on a thread allocates),
// only the thread's own id and two plain globals.
typedef void (MallocLogger)(uint32_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t);
std::atomic<uint64_t> g_alloc_count{0};
std::atomic<pthread_t> g_alloc_thread{nullptr};
MallocLogger** g_logger_slot = nullptr;
bool g_alloc_probe = false;

void count_allocation(uint32_t type, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t) {
  // type bit 1: an allocation (bit 2 is a free; a realloc carries both)
  if ((type & 2u) != 0 && g_alloc_thread.load(std::memory_order_relaxed) == pthread_self()) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
  }
}

struct AllocScope {
  uint64_t start = 0;
  pthread_t outer = nullptr;
  AllocScope() {
    if (g_alloc_probe) {
      outer = g_alloc_thread.exchange(pthread_self(), std::memory_order_relaxed);
      start = g_alloc_count.load(std::memory_order_relaxed);
    }
  }
  uint64_t stop() {
    if (!g_alloc_probe) {
      return 0;
    }
    const uint64_t counted = g_alloc_count.load(std::memory_order_relaxed) - start;
    g_alloc_thread.store(outer, std::memory_order_relaxed);
    return counted;
  }
};

}  // namespace

bool alloc_probe_enable(bool on) {
  if (g_logger_slot == nullptr) {
    // Looked up by name at run time: the module must load on a system that
    // does not have it.
    g_logger_slot = (MallocLogger**)dlsym(RTLD_DEFAULT, "malloc_logger");
  }
  if (g_logger_slot == nullptr) {
    return false;
  }
  if (on) {
    if (*g_logger_slot != nullptr && *g_logger_slot != count_allocation) {
      return false;  // someone else is logging (a malloc debugging tool)
    }
    *g_logger_slot = count_allocation;
  } else if (*g_logger_slot == count_allocation) {
    *g_logger_slot = nullptr;
  }
  g_alloc_probe = on;
  return true;
}

const char* dtype_name(mx::Dtype dtype) {
  for (const auto& entry : kDtypes) {
    if (entry.dtype.val() == dtype.val()) {
      return entry.name;
    }
  }
  return "unknown";
}

bool dtype_from_name(const std::string& name, mx::Dtype* out) {
  for (const auto& entry : kDtypes) {
    if (name == entry.name) {
      *out = entry.dtype;
      return true;
    }
  }
  return false;
}

bool supports_persistent_kernel_optimization() {
  static const bool supported = []() {
    @autoreleasepool {
      // MTLComputePipelineDescriptor is a class cluster; probe a concrete
      // instance rather than instancesRespondToSelector: on the abstract base class.
      MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
      if (desc == nil) {
        return false;
      }
      const SEL sel = @selector(setOptimizeForPersistentKernel:);
      return [(id)desc respondsToSelector:sel] == YES;
    }
  }();
  return supported;
}

bool set_optimize_for_persistent_kernel(MTLComputePipelineDescriptor* descriptor, bool enabled) {
  if (descriptor == nil || !supports_persistent_kernel_optimization()) {
    return false;
  }
  static const SEL sel = @selector(setOptimizeForPersistentKernel:);
  if (![descriptor respondsToSelector:sel]) {
    return false;
  }
  // Dispatch via objc_msgSend so builds targeting macOS 14.0 emit zero
  // unguarded-availability warnings against newer SDK headers.
  reinterpret_cast<void (*)(id, SEL, BOOL)>(objc_msgSend)(descriptor, sel, enabled ? YES : NO);
  return true;
}

// ------------------------------------------------------------------ Program

Program::~Program() {
  for (auto& buffer : owned) {
    if (buffer.ptr() != nullptr) {
      mx::allocator::free(buffer);
    }
  }
}

// -------------------------------------------------------- OutputBufferPool

// 2-slot double-buffered output pool keyed by exact Metal buffer byte length.
// Buffers are returned only inside the mx::array Data deleter, so an allocation
// is NEVER reused while any Python/MLX array, view, snapshot, or in-flight GPU
// completion handler still references it.
struct Engine::OutputBufferPool {
  static constexpr size_t kSlotsPerSize = 2;
  static constexpr uint64_t kMaxSlotBytes = 32ull << 20;    // 32 MiB per buffer
  static constexpr uint64_t kMaxTotalBytes = 128ull << 20;  // 128 MiB total cap

  struct Bucket {
    std::array<mx::allocator::Buffer, kSlotsPerSize> slots = {
        mx::allocator::Buffer{nullptr},
        mx::allocator::Buffer{nullptr},
    };
    uint8_t count = 0;
  };

  std::mutex mutex;
  bool accepting = true;
  std::atomic<uint64_t> total_bytes{0};
  std::unordered_map<uint64_t, Bucket> buckets;

  mx::allocator::Buffer pop_bucket_locked(
      uint64_t key, uint64_t* actual_bytes_out, bool* poolable_out) {
    if (key == 0 || key > kMaxSlotBytes) {
      return mx::allocator::Buffer{nullptr};
    }
    auto it = buckets.find(key);
    if (it == buckets.end() || it->second.count == 0) {
      return mx::allocator::Buffer{nullptr};
    }
    Bucket& bucket = it->second;
    mx::allocator::Buffer reused = bucket.slots[--bucket.count];
    bucket.slots[bucket.count] = mx::allocator::Buffer{nullptr};
    total_bytes.fetch_sub(key, std::memory_order_relaxed);
    *actual_bytes_out = key;
    *poolable_out = true;
    return reused;
  }

  mx::allocator::Buffer acquire(
      uint64_t requested_bytes,
      uint64_t cached_alloc_bytes,
      uint64_t* actual_bytes_out,
      bool* poolable_out) {
    const bool check_cached =
        cached_alloc_bytes >= requested_bytes && cached_alloc_bytes > 0 &&
        cached_alloc_bytes <= kMaxSlotBytes;
    const bool check_requested =
        requested_bytes > 0 && requested_bytes <= kMaxSlotBytes &&
        (!check_cached || requested_bytes != cached_alloc_bytes);
    if (check_cached || check_requested) {
      std::lock_guard lock(mutex);
      if (check_cached) {
        mx::allocator::Buffer reused =
            pop_bucket_locked(cached_alloc_bytes, actual_bytes_out, poolable_out);
        if (reused.ptr() != nullptr) {
          return reused;
        }
      }
      if (check_requested) {
        mx::allocator::Buffer reused =
            pop_bucket_locked(requested_bytes, actual_bytes_out, poolable_out);
        if (reused.ptr() != nullptr) {
          return reused;
        }
      }
    }
    mx::allocator::Buffer made{nullptr};
    try {
      made = mx::allocator::malloc(requested_bytes);
    } catch (...) {
      if (total_bytes.load(std::memory_order_relaxed) == 0 ||
          drain(/*stop_accepting=*/false) == 0) {
        throw;
      }
      made = mx::allocator::malloc(requested_bytes);
    }
    if (made.ptr() == nullptr && total_bytes.load(std::memory_order_relaxed) > 0 &&
        drain(/*stop_accepting=*/false) > 0) {
      made = mx::allocator::malloc(requested_bytes);
    }
    if (made.ptr() == nullptr) {
      *actual_bytes_out = 0;
      *poolable_out = false;
      return made;
    }
    const uint64_t actual = (uint64_t)metal_buffer(made).length;
    *actual_bytes_out = actual;
    *poolable_out = (requested_bytes > 0 && actual > 0 && actual <= kMaxSlotBytes);
    return made;
  }

  void recycle(mx::allocator::Buffer buf) noexcept {
    if (buf.ptr() == nullptr) {
      return;
    }
    const uint64_t len = (uint64_t)metal_buffer(buf).length;
    bool kept = false;
    if (len > 0 && len <= kMaxSlotBytes) {
      std::lock_guard lock(mutex);
      const uint64_t cur = total_bytes.load(std::memory_order_relaxed);
      if (accepting && cur <= kMaxTotalBytes && kMaxTotalBytes - cur >= len) {
        try {
          Bucket& bucket = buckets[len];
          if (bucket.count < kSlotsPerSize) {
            bucket.slots[bucket.count++] = buf;
            total_bytes.store(cur + len, std::memory_order_relaxed);
            kept = true;
          }
        } catch (...) {
          kept = false;
        }
      }
    }
    if (!kept) {
      mx::allocator::free(buf);
    }
  }

  uint64_t drain(bool stop_accepting) {
    std::vector<mx::allocator::Buffer> to_free;
    uint64_t freed_bytes = 0;
    {
      std::lock_guard lock(mutex);
      if (stop_accepting) {
        accepting = false;
      }
      freed_bytes = total_bytes.exchange(0, std::memory_order_relaxed);
      for (auto& [len, bucket] : buckets) {
        (void)len;
        for (uint8_t i = 0; i < bucket.count; ++i) {
          if (bucket.slots[i].ptr() != nullptr) {
            to_free.push_back(bucket.slots[i]);
            bucket.slots[i] = mx::allocator::Buffer{nullptr};
          }
        }
        bucket.count = 0;
      }
      buckets.clear();
    }
    for (auto& buf : to_free) {
      mx::allocator::free(buf);
    }
    return freed_bytes;
  }

  struct Deleter {
    std::shared_ptr<OutputBufferPool> pool;
    void operator()(mx::allocator::Buffer buf) const noexcept {
      if (pool) {
        pool->recycle(buf);
      } else if (buf.ptr() != nullptr) {
        mx::allocator::free(buf);
      }
    }
  };
  static_assert(sizeof(Deleter) <= 3 * sizeof(void*));
  static_assert(std::is_nothrow_move_constructible_v<Deleter>);
};

// ------------------------------------------------------------------- Engine

Engine::Engine()
    : deferred_cb_error_(std::make_shared<std::atomic<bool>>(false)),
      output_pool_(std::make_shared<OutputBufferPool>()) {}

Engine::~Engine() {
  // Wait for any active replay before freeing shared temporaries or
  // unregistering our command queue (fixes cross-reload queue leak).
  @autoreleasepool {
    if (flight_.err_state) {
      flight_.err_state->store(Flight::kErrReportedOrAbandoned, std::memory_order_release);
    }
    if (flight_.active && flight_.done != nil) {
      flight_left_gpu(wait_floor_ns_);
    }
    finish_leads_locked();
    if (flight_.retention) {
      flight_.retention->release_all();
    }
    for (auto& slot : pool_) {
      if (slot.buffer.ptr() != nullptr) {
        mx::allocator::free(slot.buffer);
      }
    }
    pool_.clear();
    if (output_pool_) {
      output_pool_->drain(/*stop_accepting=*/true);
    }
    pins_.clear();
    pin_keys_.clear();
    pin_global_.clear();
    pin_models_.clear();
    free_pin_slots_.clear();
    model_pin_slots_.clear();
    pin_by_buffer_.clear();
    live_pin_count_ = 0;
    flight_ = Flight();
    stuck_buffer_ = nil;
    fences_.clear();
    done_event_ = nil;
    null_encoder_ = nil;
    if (queue_ != nil) {
      unregister_own_queue((__bridge void*)queue_);
      queue_ = nil;
    }
  }
}

std::string Engine::init() {
  @autoreleasepool {
    // MLX's device, taken from a buffer of MLX's own allocator: the engine
    // must bind MLX's buffers, so it has to be the same device object.
    try {
      mx::allocator::Buffer probe = mx::allocator::malloc(64);
      if (probe.ptr() == nullptr) {
        return "no_metal_buffer";
      }
      device_ = metal_buffer(probe).device;
      mx::allocator::free(probe);
    } catch (const std::exception& error) {
      return std::string("mlx_allocator_failed: ") + error.what();
    }
    if (device_ == nil) {
      return "no_metal_device";
    }
    std::string problem = install_hooks(device_);
    if (!problem.empty()) {
      return problem;
    }
    queue_ = [device_ newCommandQueue];
    if (queue_ == nil) {
      return "no_command_queue";
    }
    queue_.label = @"mtplx.engine";
    register_own_queue((__bridge void*)queue_);
    done_event_ = [device_ newSharedEvent];
    done_seq_ = 0;
    gpu_name = device_.name.UTF8String ?: "";
    if (@available(macOS 14.0, *)) {
      gpu_arch = device_.architecture.name.UTF8String ?: "";
    }
  }
  return "";
}

int Engine::pin(const mx::array& array) {
  std::lock_guard lock(mutex_);
  const void* key = array.buffer().ptr();
  auto found = pin_by_buffer_.find(key);
  if (found != pin_by_buffer_.end()) {
    pin_global_[(size_t)found->second] = true;
    return found->second;
  }
  int slot = -1;
  if (!free_pin_slots_.empty()) {
    slot = free_pin_slots_.back();
    free_pin_slots_.pop_back();
    pins_[(size_t)slot].emplace(array);
    pin_keys_[(size_t)slot] = key;
    pin_global_[(size_t)slot] = true;
    pin_models_[(size_t)slot].clear();
  } else {
    slot = (int)pins_.size();
    pins_.emplace_back(array);
    pin_keys_.push_back(key);
    pin_global_.push_back(true);
    pin_models_.emplace_back();
  }
  pin_by_buffer_.emplace(key, slot);
  live_pin_count_ += 1;
  return slot;
}

int Engine::pin_for_model(const std::string& model_id, const mx::array& array) {
  if (model_id.empty()) {
    return pin(array);
  }
  std::lock_guard lock(mutex_);
  const void* key = array.buffer().ptr();
  auto found = pin_by_buffer_.find(key);
  int slot = -1;
  if (found != pin_by_buffer_.end()) {
    slot = found->second;
  } else if (!free_pin_slots_.empty()) {
    slot = free_pin_slots_.back();
    free_pin_slots_.pop_back();
    pins_[(size_t)slot].emplace(array);
    pin_keys_[(size_t)slot] = key;
    pin_global_[(size_t)slot] = false;
    pin_models_[(size_t)slot].clear();
    pin_by_buffer_.emplace(key, slot);
    live_pin_count_ += 1;
  } else {
    slot = (int)pins_.size();
    pins_.emplace_back(array);
    pin_keys_.push_back(key);
    pin_global_.push_back(false);
    pin_models_.emplace_back();
    pin_by_buffer_.emplace(key, slot);
    live_pin_count_ += 1;
  }
  if (pin_models_[(size_t)slot].insert(model_id).second) {
    model_pin_slots_[model_id].push_back(slot);
  }
  return slot;
}

size_t Engine::retire_model_pins(const std::string& model_id) {
  std::lock_guard lock(mutex_);
  if (flight_.active && flight_.done != nil) {
    flight_left_gpu(wait_floor_ns_);
  }
  auto mit = model_pin_slots_.find(model_id);
  if (mit == model_pin_slots_.end()) {
    return 0;
  }
  size_t retired = 0;
  @autoreleasepool {
    for (int slot : mit->second) {
      if (slot < 0 || (size_t)slot >= pins_.size() || !pins_[(size_t)slot].has_value()) {
        continue;
      }
      auto& owners = pin_models_[(size_t)slot];
      owners.erase(model_id);
      if (owners.empty() && !pin_global_[(size_t)slot]) {
        const void* key = pin_keys_[(size_t)slot];
        auto bit = pin_by_buffer_.find(key);
        if (bit != pin_by_buffer_.end() && bit->second == slot) {
          pin_by_buffer_.erase(bit);
        }
        pins_[(size_t)slot].reset();
        pin_keys_[(size_t)slot] = nullptr;
        free_pin_slots_.push_back(slot);
        if (live_pin_count_ > 0) {
          live_pin_count_ -= 1;
        }
        retired += 1;
      }
    }
    model_pin_slots_.erase(mit);
  }
  return retired;
}

size_t Engine::retire_all_pins() {
  std::lock_guard lock(mutex_);
  if (flight_.active && flight_.done != nil) {
    flight_left_gpu(wait_floor_ns_);
  }
  const size_t count = live_pin_count_;
  @autoreleasepool {
    pins_.clear();
    pin_keys_.clear();
    pin_global_.clear();
    pin_models_.clear();
    free_pin_slots_.clear();
    model_pin_slots_.clear();
    pin_by_buffer_.clear();
    live_pin_count_ = 0;
  }
  return count;
}

int Engine::pin_slot_for(const void* buffer) const {
  std::lock_guard lock(mutex_);
  auto found = pin_by_buffer_.find(buffer);
  return found == pin_by_buffer_.end() ? -1 : found->second;
}

bool Engine::reserve_temp(size_t index, uint64_t bytes) {
  if (index >= pool_.size()) {
    pool_.resize(index + 1);
    pool_slots_.store(pool_.size(), std::memory_order_relaxed);
  }
  PoolSlot& slot = pool_[index];
  if (bytes == 0 || (slot.buffer.ptr() != nullptr && slot.length >= bytes)) {
    return true;
  }
  // Invalidate every sealed table before replacing its allocation. A
  // failed allocation must never leave a table pointing into a freed slot.
  ++pool_generation_;
  if (slot.buffer.ptr() != nullptr) {
    pool_bytes_.fetch_sub(slot.length, std::memory_order_relaxed);
    mx::allocator::free(slot.buffer);
    slot.buffer = mx::allocator::Buffer{nullptr};
    slot.length = 0;
  }
  bool drained_output_pool = false;
  auto try_drain_output_pool = [&]() -> bool {
    if (drained_output_pool || !output_pool_ ||
        output_pool_->total_bytes.load(std::memory_order_relaxed) == 0) {
      return false;
    }
    drained_output_pool = true;
    return output_pool_->drain(/*stop_accepting=*/false) > 0;
  };
  try {
    slot.buffer = mx::allocator::malloc(bytes);
  } catch (...) {
    if (!try_drain_output_pool()) {
      throw;
    }
    slot.buffer = mx::allocator::malloc(bytes);
  }
  if (slot.buffer.ptr() == nullptr && try_drain_output_pool()) {
    slot.buffer = mx::allocator::malloc(bytes);
  }
  if (slot.buffer.ptr() == nullptr) {
    return false;
  }
  slot.length = metal_buffer(slot.buffer).length;
  pool_bytes_.fetch_add(slot.length, std::memory_order_relaxed);
  return true;
}

uint64_t Engine::pool_bytes() const {
  const uint64_t temp = pool_bytes_.load(std::memory_order_relaxed);
  const uint64_t out =
      output_pool_ ? output_pool_->total_bytes.load(std::memory_order_relaxed) : 0;
  return temp + out;
}

uint64_t Engine::release_idle_temporaries() {
  std::lock_guard lock(mutex_);
  // Even a completed submission owns its buffers until it is collected.
  if (flight_.active || !leads_.empty() || stuck_) {
    return 0;
  }
  uint64_t bytes = 0;
  if (!pool_.empty()) {
    bytes += pool_bytes_.exchange(0, std::memory_order_relaxed);
    ++pool_generation_;
    for (auto& slot : pool_) {
      if (slot.buffer.ptr() != nullptr) {
        mx::allocator::free(slot.buffer);
      }
    }
    pool_.clear();
    pool_slots_.store(0, std::memory_order_relaxed);
  }
  if (output_pool_) {
    bytes += output_pool_->drain(/*stop_accepting=*/false);
  }
  return bytes;
}

void Engine::count_refusal_locked(const std::string& reason) {
  refusals_[reason] += 1;
}

void Engine::count_refusal(const std::string& reason) {
  std::lock_guard lock(mutex_);
  count_refusal_locked(reason);
}

std::shared_ptr<Program> Engine::seal(ProgramSpec&& spec, std::string* error) {
  std::lock_guard lock(mutex_);
  // Sealing can replace working memory, which a replay on the GPU is using.
  if (stuck_ && !recovered()) {
    *error = "engine_stuck";
    return nullptr;
  }
  if (!flight_left_gpu(wait_floor_ns_)) {
    *error = "engine_busy";
    return nullptr;
  }
  auto program = std::make_shared<Program>();
  program->engine = this;
  program->name = std::move(spec.name);
  program->buffers = std::move(spec.buffers);
  program->inputs = std::move(spec.inputs);
  program->outputs = std::move(spec.outputs);

  const size_t n_buffers = program->buffers.size();
  program->table.assign(n_buffers, nil);
  program->delta.assign(n_buffers, 0);
  program->required.assign(n_buffers, 0);
  for (size_t b = 0; b < n_buffers; ++b) {
    program->required[b] = program->buffers[b].nbytes;
  }
  program->owned_of.assign(n_buffers, -1);
  program->temp_slot.assign(n_buffers, -1);
  program->members.assign(n_buffers, {});

  for (size_t i = 0; i < program->inputs.size(); ++i) {
    int b = program->inputs[i].buffer;
    if (b < 0) {
      continue;
    }
    if ((size_t)b >= n_buffers || program->buffers[(size_t)b].role != Role::Input) {
      *error = "input_buffer_role";
      return nullptr;
    }
    program->members[(size_t)b].push_back((int)i);
  }
  for (auto& out : program->outputs) {
    if (out.alias_input >= (int)program->inputs.size()) {
      *error = "output_alias_range";
      return nullptr;
    }
    if (out.alias_input < 0 && out.buffer >= 0) {
      if ((size_t)out.buffer >= n_buffers ||
          program->buffers[(size_t)out.buffer].role != Role::Output) {
        *error = "output_buffer_role";
        return nullptr;
      }
    }
  }

  // Working memory.  Temporaries hold nothing between runs, so every program
  // of the engine shares one pool: the k-th largest temporary of any program
  // uses pool slot k, and a slot is as large as the largest that uses it.
  std::vector<std::pair<uint64_t, int>> temps;
  try {
    for (size_t b = 0; b < n_buffers; ++b) {
      BufferSpec& buffer = program->buffers[b];
      switch (buffer.role) {
        case Role::Input:
          if (program->members[b].empty()) {
            *error = "input_buffer_without_input";
            return nullptr;
          }
          program->input_buffers.push_back((int)b);
          if (buffer.clobbered) {
            for (int member : program->members[b]) {
              program->clobbered_inputs.push_back(member);
            }
          }
          break;
        case Role::Output:
          if (buffer.data.size() > buffer.nbytes) {
            *error = "bytes_longer_than_buffer";
            return nullptr;
          }
          program->output_buffers.push_back((int)b);
          if (!buffer.data.empty()) {
            program->seeded_outputs.push_back((int)b);
          }
          break;
        case Role::Pinned: {
          if (buffer.index < 0 || (size_t)buffer.index >= pins_.size() ||
              !pins_[(size_t)buffer.index].has_value()) {
            *error = "pin_slot_unknown";
            return nullptr;
          }
          const mx::array& pinned = *pins_[(size_t)buffer.index];
          program->pinned.push_back(pinned);
          program->table[b] = metal_buffer(pinned.buffer());
          break;
        }
        case Role::Const:
        case Role::Seed: {
          if (buffer.data.size() > buffer.nbytes) {
            *error = "bytes_longer_than_buffer";
            return nullptr;
          }
          mx::allocator::Buffer made = mx::allocator::malloc(buffer.nbytes);
          if (made.ptr() == nullptr) {
            *error = "allocation_failed";
            return nullptr;
          }
          program->owned_of[b] = (int)program->owned.size();
          program->owned.push_back(made);
          id<MTLBuffer> metal = metal_buffer(made);
          program->table[b] = metal;
          std::memcpy(host_bytes(made), buffer.data.data(), buffer.data.size());
          program->const_bytes += metal.length;
          if (buffer.role == Role::Seed) {
            program->seed_buffers.push_back((int)b);
          } else {
            buffer.data.clear();
            buffer.data.shrink_to_fit();
          }
          break;
        }
        case Role::Temp:
          temps.emplace_back(buffer.nbytes, (int)b);
          break;
      }
    }
    std::sort(temps.begin(), temps.end(), [](const auto& a, const auto& b) {
      return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    for (size_t k = 0; k < temps.size(); ++k) {
      if (!reserve_temp(k, temps[k].first)) {
        *error = "allocation_failed";
        return nullptr;
      }
      program->temp_slot[(size_t)temps[k].second] = (int)k;
      program->temp_bytes += temps[k].first;
    }
  } catch (const std::exception& failure) {
    *error = std::string("allocation_failed: ") + failure.what();
    return nullptr;
  }

  // The length of each fresh output buffer.  A state leaf the program
  // rewrites into a fresh buffer every run comes back as an input the next
  // run, and that input's buffer must be as long as it was in the recording
  // (the program uses all of it: can_run).  MLX's allocator hands out what
  // its cache holds, so a recorded output buffer is often shorter than the
  // recorded buffer of the input it feeds; allocated at its own recorded
  // length, the leaf would arrive too short every second run.
  program->fresh_bytes.reserve(program->output_buffers.size());
  for (int b : program->output_buffers) {
    uint64_t bytes = program->buffers[(size_t)b].nbytes;
    for (const ArraySpec& out : program->outputs) {
      if (out.buffer != b || out.alias_input >= 0) {
        continue;
      }
      for (int member : program->clobbered_inputs) {
        const ArraySpec& in = program->inputs[(size_t)member];
        if (in.dtype.val() == out.dtype.val() && in.shape == out.shape) {
          bytes = std::max(bytes, program->buffers[(size_t)in.buffer].nbytes);
        }
      }
    }
    program->fresh_bytes.push_back(bytes);
  }
  program->fresh_alloc_bytes.assign(program->output_buffers.size(), 0);

  // Flatten the steps.
  // Equal inline bytes are stored once and share an id.
  std::map<std::string, std::pair<uint32_t, uint32_t>> interned;
  program->steps.reserve(spec.steps.size());
  program->first_step_using_buffer.assign(n_buffers, std::numeric_limits<uint32_t>::max());
  for (size_t step_idx = 0; step_idx < spec.steps.size(); ++step_idx) {
    const StepSpec& step = spec.steps[step_idx];
    const uint32_t step_u32 = (uint32_t)step_idx;
    KernelInfo* kernel = kernel_by_id(step.kernel);
    if (kernel == nullptr || kernel->pso == nil) {
      *error = "unknown_kernel";
      return nullptr;
    }
    ExecStep exec;
    exec.pso = kernel->pso;
    exec.kernel = step.kernel;
    exec.threads = step.threads ? 1 : 0;
    exec.indirect_buffer = step.indirect_buffer;
    exec.indirect_offset = step.indirect_offset;
    if (step.indirect_buffer >= 0) {
      const size_t b = (size_t)step.indirect_buffer;
      const uint64_t offset = step.indirect_offset;
      if (step.threads || b >= n_buffers || offset % alignof(uint32_t)) {
        *error = "invalid_indirect_grid";
        return nullptr;
      }
      if (step_u32 < program->first_step_using_buffer[b]) {
        program->first_step_using_buffer[b] = step_u32;
      }
      const auto& buffer = program->buffers[b];
      const uint64_t size = buffer.role == Role::Pinned ? program->table[b].length : buffer.nbytes;
      if (offset > size || size - offset < sizeof(MTLDispatchThreadgroupsIndirectArguments)) {
        *error = "indirect_grid_out_of_bounds";
        return nullptr;
      }
      if (buffer.role == Role::Input) {
        program->indirect_inputs.emplace_back((int)b, offset);
      }
    }
    exec.barrier = step.barrier_before ? 1 : 0;
    exec.barrier_min = 0;
    exec.barrier_kind = 0;
    exec.res_pos = 0;
    exec.res_len = 0;
    exec.chain_run = 0;
    exec.grid = MTLSizeMake(step.grid[0], step.grid[1], step.grid[2]);
    exec.group = MTLSizeMake(step.group[0], step.group[1], step.group[2]);
    exec.bind_pos = (uint32_t)program->binds.size();
    for (const auto& [slot, buffer, offset, can_write] : step.bindings) {
      (void)can_write;
      if (slot < 0 || slot >= kMaxSlots || buffer < 0 || (size_t)buffer >= n_buffers) {
        *error = "binding_out_of_range";
        return nullptr;
      }
      if (step_u32 < program->first_step_using_buffer[(size_t)buffer]) {
        program->first_step_using_buffer[(size_t)buffer] = step_u32;
      }
      program->binds.push_back(ExecBind{(uint8_t)slot, (uint32_t)buffer, offset});
    }
    exec.bind_len = (uint16_t)(program->binds.size() - exec.bind_pos);
    exec.inline_pos = (uint32_t)program->inlines.size();
    for (const auto& [slot, data] : step.inline_bytes) {
      if (slot < 0 || slot >= kMaxSlots) {
        *error = "binding_out_of_range";
        return nullptr;
      }
      std::string key((const char*)data.data(), data.size());
      auto found = interned.find(key);
      ExecInline entry;
      entry.slot = (uint8_t)slot;
      entry.len = (uint32_t)data.size();
      if (found == interned.end()) {
        entry.intern = (uint32_t)interned.size() + 1;
        entry.pos = (uint32_t)program->bytes.size();
        program->bytes.insert(program->bytes.end(), data.begin(), data.end());
        while (program->bytes.size() % kInlineAlign != 0) {
          program->bytes.push_back(0);
        }
        interned.emplace(std::move(key), std::make_pair(entry.intern, entry.pos));
      } else {
        entry.intern = found->second.first;
        entry.pos = found->second.second;
      }
      program->inlines.push_back(entry);
    }
    exec.inline_len = (uint16_t)(program->inlines.size() - exec.inline_pos);
    exec.tg_pos = (uint32_t)program->tg.size();
    for (const auto& [slot, length] : step.tg_memory) {
      if (slot < 0 || slot >= kMaxSlots) {
        *error = "binding_out_of_range";
        return nullptr;
      }
      program->tg.emplace_back((uint8_t)slot, length);
    }
    exec.tg_len = (uint16_t)(program->tg.size() - exec.tg_pos);
    program->steps.push_back(exec);
    const bool ask = kernel->name == kExpertAskKernel;
    if (ask || kernel->name == kExpertTakeKernel) {
      // The mailbox is the ask's output and the take's input.
      ExpertGate gate{step_u32, !ask, 0, (int)step.grid[0], nullptr};
      for (const auto& [slot, buffer, offset, can_write] : step.bindings) {
        if (slot == (ask ? 1 : 0)) {
          gate.bank = ExpertBank::of_mailbox((__bridge const void*)program->table[(size_t)buffer]);
          gate.layer = ask ? ExpertBank::layer_of_ask(offset) : ExpertBank::layer_of_take(offset);
        }
      }
      if (!gate.bank) {
        *error = "expert_bank_unknown";
        return nullptr;
      }
      program->gates.push_back(std::move(gate));
    }
  }
  // The inline constants as one buffer.
  if (!program->bytes.empty()) {
    try {
      mx::allocator::Buffer made = mx::allocator::malloc(program->bytes.size());
      if (made.ptr() == nullptr) {
        *error = "allocation_failed";
        return nullptr;
      }
      program->owned.push_back(made);
      id<MTLBuffer> metal = metal_buffer(made);
      std::memcpy(host_bytes(made), program->bytes.data(), program->bytes.size());
      program->constants = metal;
      program->const_bytes += metal.length;
    } catch (const std::exception& failure) {
      *error = std::string("allocation_failed: ") + failure.what();
      return nullptr;
    }
  }

  // Where barriers are needed, from what each launch reads and writes.
  //
  // A launch must not start before an earlier launch has finished when it
  // touches a buffer that one wrote, or writes a buffer that one read.  Two
  // answers are kept.  `barrier_min`: with whole-pass barriers, which clear
  // every pending hazard at once.  `barrier_kind`: with barriers that name
  // buffers, which the documentation defines for writes becoming visible;
  // a write after a read is given a whole-pass barrier to stay safe.
  {
    std::vector<uint8_t> epoch_w(n_buffers, 0), epoch_r(n_buffers, 0);
    std::vector<uint8_t> pend_w(n_buffers, 0), pend_r(n_buffers, 0);
    std::vector<uint32_t> touched, named;
    for (size_t index = 0; index < spec.steps.size(); ++index) {
      const StepSpec& step = spec.steps[index];
      ExecStep& exec = program->steps[index];
      bool need = false;
      bool write_after_read = false;
      named.clear();
      auto each_access = [&](auto visit) {
        for (const auto& [slot, buffer, offset, writes] : step.bindings) {
          visit((size_t)buffer, writes);
        }
        if (step.indirect_buffer >= 0) {
          visit((size_t)step.indirect_buffer, false);
        }
      };
      each_access([&](size_t b, bool can_write) {
        if (epoch_w[b] || (can_write && epoch_r[b])) {
          need = true;
        }
        if (pend_w[b] && std::find(named.begin(), named.end(), (uint32_t)b) == named.end()) {
          named.push_back((uint32_t)b);
        }
        if (can_write && pend_r[b] && !pend_w[b]) {
          write_after_read = true;
        }
      });
      if (need) {
        exec.barrier_min = 1;
        program->barriers_min += 1;
        for (uint32_t b : touched) {
          epoch_w[b] = 0;
          epoch_r[b] = 0;
        }
        touched.clear();
      }
      if (write_after_read || named.size() > kMaxSlots + 1) {
        exec.barrier_kind = 2;
        program->barriers_whole += 1;
        std::fill(pend_w.begin(), pend_w.end(), 0);
        std::fill(pend_r.begin(), pend_r.end(), 0);
      } else if (!named.empty()) {
        exec.barrier_kind = 1;
        exec.res_pos = (uint32_t)program->barrier_buffers.size();
        exec.res_len = (uint16_t)named.size();
        program->barrier_buffers.insert(program->barrier_buffers.end(), named.begin(), named.end());
        program->barriers_named += 1;
        for (uint32_t b : named) {
          pend_w[b] = 0;
        }
      }
      each_access([&](size_t b, bool can_write) {
        if (can_write) {
          epoch_w[b] = 1;
          pend_w[b] = 1;
        } else {
          epoch_r[b] = 1;
          pend_r[b] = 1;
        }
        touched.push_back((uint32_t)b);
      });
      if (exec.barrier) {
        program->barriers_recorded += 1;
      }
    }
    // Runs of launches that each wait for the one before: a serial pass
    // orders those with no barrier at all.
    const size_t n = program->steps.size();
    for (size_t index = n; index-- > 0;) {
      ExecStep& exec = program->steps[index];
      const bool alone = exec.barrier_min && (index + 1 == n || program->steps[index + 1].barrier_min);
      exec.chain_run = alone ? 1 + (index + 1 < n ? program->steps[index + 1].chain_run : 0) : 0;
    }
  }

  // Resolve the temporaries now; a later pool growth bumps the generation and
  // the next run resolves them again.
  for (size_t b = 0; b < n_buffers; ++b) {
    if (program->temp_slot[b] >= 0) {
      program->table[b] = metal_buffer(pool_[(size_t)program->temp_slot[b]].buffer);
    }
  }
  program->pool_generation = pool_generation_;
  if (held_.capacity() < program->inputs.size()) {
    held_.reserve(program->inputs.size());
  }
  if (fresh_.capacity() < program->output_buffers.size()) {
    fresh_.reserve(program->output_buffers.size());
  }
  if (first_on_scratch_.capacity() < program->buffers.size()) {
    first_on_scratch_.reserve(program->buffers.size());
  }
  if (fresh_of_scratch_.capacity() < program->buffers.size()) {
    fresh_of_scratch_.reserve(program->buffers.size());
  }
  return program;
}

bool Engine::settle(const std::vector<const mx::array*>& arrays, uint64_t timeout_us) {
  const uint64_t deadline = now_ns() + timeout_us * 1000;
  for (;;) {
    bool single = true;
    for (const mx::array* array : arrays) {
      if (array->status() != mx::array::Status::unscheduled &&
          array->data_shared_ptr().use_count() > 1) {
        single = false;
        break;
      }
    }
    if (single) {
      return true;
    }
    if (now_ns() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(20));
  }
}

std::string Engine::can_run(
    Program& program,
    const std::vector<const mx::array*>& inputs,
    bool settle_inputs,
    bool drain,
    bool holders,
    std::vector<int>* grow) {
  std::lock_guard lock(mutex_);
  return can_run_locked(program, inputs, settle_inputs, drain, holders, grow);
}

std::string Engine::can_run_locked(
    Program& program,
    const std::vector<const mx::array*>& inputs,
    bool settle_inputs,
    bool drain,
    bool holders,
    std::vector<int>* grow) {
  if (inputs.size() != program.inputs.size()) {
    return "input_count";
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    const mx::array& array = *inputs[i];
    const ArraySpec& spec = program.inputs[i];
    if (array.status() == mx::array::Status::unscheduled) {
      return "input_not_evaluated";
    }
    // Whatever MLX still has in flight that produces an input must be
    // complete before our launches read it.  An array MLX evaluated without
    // waiting carries the event of its batch; waiting on that event is the
    // cheapest drain that is always enough, and it costs one status check
    // when there is nothing to wait for.
    // (An open lead's output is ordered before this run by its fence.)
    if (drain && !array.is_available() && !from_lead(array)) {
      try {
        const_cast<mx::array&>(array).wait();
      } catch (const std::exception&) {
        return "input_failed";
      }
    }
    if (array.dtype().val() != spec.dtype.val()) {
      return "input_dtype";
    }
    const auto& shape = array.shape();
    const bool same = spec.pages
        ? shape.size() == spec.shape.size() && std::equal(shape.begin() + 1, shape.end(), spec.shape.begin() + 1)
        : shape == spec.shape;
    if (!same) {
      return "input_shape";
    }
    // The stride of a dimension of extent 1 is never used to address an
    // element, and MLX leaves whatever the array's creation route put there,
    // so the same layout can carry different values in it.
    const auto& strides = array.strides();
    if (strides.size() != spec.strides.size()) {
      return "input_strides";
    }
    for (size_t d = 0; d < strides.size(); ++d) {
      if (spec.shape[d] > 1 && strides[d] != spec.strides[d]) {
        return "input_strides";
      }
    }
  }
  for (int b : program.input_buffers) {
    const std::vector<int>& members = program.members[(size_t)b];
    const mx::array& first = *inputs[(size_t)members[0]];
    const void* buffer = first.buffer().ptr();
    if (buffer == nullptr) {
      return "input_empty";
    }
    int64_t shift = first.offset() - program.inputs[(size_t)members[0]].offset;
    for (size_t k = 1; k < members.size(); ++k) {
      const mx::array& other = *inputs[(size_t)members[k]];
      if (other.buffer().ptr() != buffer ||
          other.offset() - program.inputs[(size_t)members[k]].offset != shift) {
        return "input_alias";
      }
    }
    if (program.buffers[(size_t)b].clobbered) {
      // The program writes into this input's buffer, and not only where the
      // array is.  MLX frees an input the moment its last use is evaluated
      // and hands the buffer to a later launch of the same evaluation as
      // working memory; a view of a longer buffer (a request's first round)
      // is then written far past the array's own end.  So every byte of the
      // recorded buffer must exist in the buffer handed in now: a smaller one
      // (a plain copy of the array, say) would be written past its end.
      // What a run needs of it is the recorded length, or less once a run
      // has shown the program leaves the room past the array alone
      // (Program::required, relax_input).
      // A page bank is an output of its own, never working memory, and every
      // page number in it comes from the caller that owns the bank.
      const bool pages = program.inputs[(size_t)members[0]].pages && shift == 0;
      const int64_t recorded = (int64_t)program.required[(size_t)b];
      const int64_t length = (int64_t)metal_buffer(first.buffer()).length;
      if (!pages && (shift < 0 || recorded + shift > length)) {
        // A buffer of the recorded length can be made for it: the run copies
        // the array there and writes into the copy, which nobody else holds
        // (so neither test below applies to it).  A state leaf lands in a
        // shorter buffer whenever MLX's path wrote it last (the allocator
        // hands that path whatever fits), and a round is not given back to
        // MLX for the price of copying a few kilobytes.
        const int64_t pad = shift < 0 ? -shift : 0;
        const int64_t need = std::max(recorded + (shift > 0 ? shift : 0), pad + length);
        if (grow == nullptr || members.size() != 1 || (uint64_t)need > kGrowLimit) {
          const int member = members[0];
          last_short_detail_ = "input " + std::to_string(member) + ": buffer " +
              std::to_string(length) + " bytes, the program needs " +
              std::to_string(recorded) + (shift != 0 ? " at shift " + std::to_string(shift) : "") +
              " (recorded " + std::to_string(program.buffers[(size_t)b].nbytes) +
              ", the array ends at " +
              std::to_string(first.offset() + (int64_t)first.data_size() * (int64_t)first.itemsize()) +
              ")";
          return "input_buffer_small";
        }
        grow->push_back(b);
        continue;
      }
      // That is also only safe when the caller's array is the last holder of
      // its data: the same test MLX applies before it reuses an input's
      // buffer for an output.
      if (members.size() != 1) {
        return "state_shared";
      }
      if (holders) {
        std::string shared = sole_holder(program, first, settle_inputs);
        if (!shared.empty()) {
          return shared;
        }
      }
    }
  }
  for (const auto& [buffer, offset] : program.indirect_inputs) {
    const int member = program.members[(size_t)buffer][0];
    const mx::array& array = *inputs[(size_t)member];
    const int64_t shifted = (int64_t)offset + array.offset() - program.inputs[(size_t)member].offset;
    const uint64_t length = metal_buffer(array.buffer()).length;
    if (shifted < 0 || shifted % alignof(uint32_t) || (uint64_t)shifted > length ||
        length - (uint64_t)shifted < sizeof(MTLDispatchThreadgroupsIndirectArguments)) {
      return "indirect_grid_out_of_bounds";
    }
  }
  // Independently bound read-only inputs may be views of one allocation:
  // each binding retains its own offset and neither changes any bytes.
  // A program with a written input still requires all its buffers to be
  // distinct. Recorded aliases must preserve their relative offsets above.
  const size_t n = program.input_buffers.size();
  if (n > 1 && !program.clobbered_inputs.empty()) {
    // mutex_ is always held by can_run_locked(), so reuse per-engine scratch
    // for zero heap allocations on hot replays.
    seen_scratch_.clear();
    if (seen_scratch_.capacity() < n) {
      seen_scratch_.reserve(n);
    }
    for (int b : program.input_buffers) {
      seen_scratch_.push_back(inputs[(size_t)program.members[(size_t)b][0]]->buffer().ptr());
    }
    std::sort(seen_scratch_.begin(), seen_scratch_.end());
    for (size_t k = 1; k < seen_scratch_.size(); ++k) {
      if (seen_scratch_[k] == seen_scratch_[k - 1]) {
        return "input_alias";
      }
    }
  }
  return "";
}

std::string Engine::sole_holder(Program& program, const mx::array& first, bool settle_inputs) {
  if (first.is_donatable()) {
    return "";
  }
  if (!settle_inputs || program.settle_was_futile) {
    return "state_shared";
  }
  const uint64_t waited_from = now_ns();
  static thread_local std::vector<const mx::array*> one(1);
  one[0] = &first;
  settle(one, 1000);
  settle_waits_ += 1;
  settle_wait_ns_ += now_ns() - waited_from;
  if (!first.is_donatable()) {
    program.settle_was_futile = true;
    return "state_shared";
  }
  return "";
}

std::string Engine::settle_run(Program& program) {
  // The second half of the legality check when the launches were encoded
  // before MLX's queue was empty: every input complete, and every input the
  // program writes into held by the caller alone.
  for (const mx::array& array : held_) {
    if (!array.is_available()) {
      try {
        const_cast<mx::array&>(array).wait();
      } catch (const std::exception&) {
        return "input_failed";
      }
    }
  }
  for (int b : program.input_buffers) {
    if (!program.buffers[(size_t)b].clobbered) {
      continue;
    }
    // held_ adds one holder of the array object, not of its data.
    const mx::array& first = held_[(size_t)program.members[(size_t)b][0]];
    std::string shared = sole_holder(program, first, true);
    if (!shared.empty()) {
      return shared;
    }
  }
  return "";
}

void Engine::encode(
    Program& program,
    id<MTLComputeCommandEncoder> encoder,
    size_t first,
    size_t last,
    const RunOptions& options,
    RunStats* stats) {
  const int barriers = options.barriers;
  static const SEL sel_pipeline = @selector(setComputePipelineState:);
  static const SEL sel_buffer = @selector(setBuffer:offset:atIndex:);
  static const SEL sel_buffers = @selector(setBuffers:offsets:withRange:);
  static const SEL sel_offset = @selector(setBufferOffset:atIndex:);
  static const SEL sel_bytes = @selector(setBytes:length:atIndex:);
  static const SEL sel_tg = @selector(setThreadgroupMemoryLength:atIndex:);
  static const SEL sel_groups = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
  static const SEL sel_threads = @selector(dispatchThreads:threadsPerThreadgroup:);
  static const SEL sel_indirect =
      @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:);
  static const SEL sel_barrier = @selector(memoryBarrierWithScope:);
  static const SEL sel_barrier_named = @selector(memoryBarrierWithResources:count:);

  // The methods themselves, looked up once per encoder.  For the class the
  // recorder wrapped these are the originals, so a replay skips its own hooks.
  const EncoderImps& known = original_encoder_imps();
  Class cls = object_getClass(encoder);
  const bool direct = cls == known.cls;
  auto set_pipeline = (SetPipelineFn)(
      direct ? known.set_pipeline : class_getMethodImplementation(cls, sel_pipeline));
  auto set_buffer =
      (SetBufferFn)(direct ? known.set_buffer : class_getMethodImplementation(cls, sel_buffer));
  auto set_buffers = (SetBuffersFn)(
      direct ? known.set_buffers : class_getMethodImplementation(cls, sel_buffers));
  auto set_offset = (SetBufferOffsetFn)(
      direct ? known.set_buffer_offset : class_getMethodImplementation(cls, sel_offset));
  auto set_bytes =
      (SetBytesFn)(direct ? known.set_bytes : class_getMethodImplementation(cls, sel_bytes));
  auto set_tg =
      (SetTgMemoryFn)(direct ? known.set_tg_memory : class_getMethodImplementation(cls, sel_tg));
  auto dispatch_groups = (DispatchFn)(
      direct ? known.dispatch_groups : class_getMethodImplementation(cls, sel_groups));
  auto dispatch_threads = (DispatchFn)(
      direct ? known.dispatch_threads : class_getMethodImplementation(cls, sel_threads));
  auto dispatch_indirect = (DispatchIndirectFn)(
      direct ? known.dispatch_indirect : class_getMethodImplementation(cls, sel_indirect));
  auto barrier = (BarrierScopeFn)(
      direct ? known.barrier_scope : class_getMethodImplementation(cls, sel_barrier));
  auto barrier_named = (BarrierResourcesFn)(
      direct ? known.barrier_resources : class_getMethodImplementation(cls, sel_barrier_named));

  // What the encoder currently has bound, so a binding already in place is
  // not sent again.
  __unsafe_unretained id<MTLBuffer> bound[kMaxSlots] = {};
  uint64_t bound_offset[kMaxSlots] = {};
  uint32_t bound_inline[kMaxSlots] = {};
  uint64_t bound_tg[kMaxSlots] = {};
  bool tg_set[kMaxSlots] = {};
  __unsafe_unretained id<MTLComputePipelineState> pipeline = nil;

  const ExecBind* binds = program.binds.data();
  const ExecInline* inlines = program.inlines.data();
  const uint8_t* bytes = program.bytes.data();
  __unsafe_unretained id<MTLBuffer>* table = program.table.data();
  const int64_t* delta = program.delta.data();
  const bool concurrent = encoder.dispatchType == MTLDispatchTypeConcurrent;
  __unsafe_unretained id<MTLBuffer> constants = options.copy_inline ? nil : program.constants;
  uint64_t sent = 0;
  uint64_t skipped = 0;
  uint64_t barriers_sent = 0;
  const uint32_t* barrier_buffers = program.barrier_buffers.data();

  for (size_t s = first; s < last; ++s) {
    const ExecStep& step = program.steps[s];
    // A pass starts with nothing pending, and a serial pass orders its
    // launches by itself.
    if (concurrent && s != first) {
      uint8_t kind = 0;  // 0 none, 1 named buffers, 2 whole pass
      switch (barriers) {
        case kRecorded:
          kind = step.barrier ? 2 : 0;
          break;
        case kMinimal:
          kind = step.barrier_min ? 2 : 0;
          break;
        case kNamed:
          kind = step.barrier_kind;
          break;
        default:
          break;
      }
      if (kind == 2) {
        barrier(encoder, sel_barrier, MTLBarrierScopeBuffers);
        ++barriers_sent;
      } else if (kind == 1) {
        // Up to one descriptor in addition to all shader binding slots.
        __unsafe_unretained id<MTLResource> named[kMaxSlots + 1];
        const uint16_t count = step.res_len;
        for (uint16_t k = 0; k < count; ++k) {
          named[k] = table[barrier_buffers[step.res_pos + k]];
        }
        barrier_named(encoder, sel_barrier_named, named, count);
        ++barriers_sent;
      }
    }
    if (step.pso != pipeline) {
      pipeline = step.pso;
      set_pipeline(encoder, sel_pipeline, pipeline);
    }
    // Batch consecutive newly-bound buffer slots into one setBuffers:offsets:withRange: call
    // to cut driver bind entry overhead across long decode/round programs.
    __unsafe_unretained id<MTLBuffer> run_bufs[kMaxSlots];
    NSUInteger run_offs[kMaxSlots];
    uint8_t run_start = 0;
    uint8_t run_len = 0;
    auto flush_run = [&]() {
      if (run_len == 0) {
        return;
      }
      if (run_len == 1 || set_buffers == nullptr) {
        for (uint8_t i = 0; i < run_len; ++i) {
          set_buffer(encoder, sel_buffer, run_bufs[i], run_offs[i], (NSUInteger)(run_start + i));
        }
      } else {
        set_buffers(encoder, sel_buffers, run_bufs, run_offs, NSMakeRange(run_start, run_len));
      }
      run_len = 0;
    };
    const ExecBind* bind = binds + step.bind_pos;
    for (uint16_t k = 0; k < step.bind_len; ++k, ++bind) {
      __unsafe_unretained id<MTLBuffer> buffer = table[bind->buffer];
      const uint64_t offset = (uint64_t)((int64_t)bind->offset + delta[bind->buffer]);
      const uint8_t slot = bind->slot;
      if (bound[slot] == buffer) {
        if (bound_offset[slot] == offset) {
          ++skipped;
          continue;
        }
        flush_run();
        set_offset(encoder, sel_offset, offset, slot);
      } else {
        if (run_len > 0 && slot != (uint8_t)(run_start + run_len)) {
          flush_run();
        }
        if (run_len == 0) {
          run_start = slot;
        }
        run_bufs[run_len] = buffer;
        run_offs[run_len] = (NSUInteger)offset;
        ++run_len;
        bound[slot] = buffer;
        bound_inline[slot] = 0;
      }
      bound_offset[slot] = offset;
      ++sent;
    }
    const ExecInline* inl = inlines + step.inline_pos;
    if (constants != nil) {
      // The constant is already on the GPU side: bind its place in the buffer.
      for (uint16_t k = 0; k < step.inline_len; ++k, ++inl) {
        const uint8_t slot = inl->slot;
        if (bound[slot] == constants) {
          if (bound_offset[slot] == inl->pos) {
            ++skipped;
            continue;
          }
          flush_run();
          set_offset(encoder, sel_offset, inl->pos, slot);
        } else {
          if (run_len > 0 && slot != (uint8_t)(run_start + run_len)) {
            flush_run();
          }
          if (run_len == 0) {
            run_start = slot;
          }
          run_bufs[run_len] = constants;
          run_offs[run_len] = (NSUInteger)inl->pos;
          ++run_len;
          bound[slot] = constants;
          bound_inline[slot] = 0;
        }
        bound_offset[slot] = inl->pos;
        ++sent;
      }
      flush_run();
    } else {
      flush_run();
      for (uint16_t k = 0; k < step.inline_len; ++k, ++inl) {
        const uint8_t slot = inl->slot;
        if (bound_inline[slot] == inl->intern) {
          ++skipped;
          continue;
        }
        set_bytes(encoder, sel_bytes, bytes + inl->pos, inl->len, slot);
        bound_inline[slot] = inl->intern;
        bound[slot] = nil;
        ++sent;
      }
    }
    for (uint16_t k = 0; k < step.tg_len; ++k) {
      const auto& entry = program.tg[step.tg_pos + k];
      if (!tg_set[entry.first] || bound_tg[entry.first] != entry.second) {
        set_tg(encoder, sel_tg, entry.second, entry.first);
        tg_set[entry.first] = true;
        bound_tg[entry.first] = entry.second;
      }
    }
    if (step.indirect_buffer >= 0) {
      const int b = step.indirect_buffer;
      const NSUInteger off = (NSUInteger)((int64_t)step.indirect_offset + delta[b]);
      if (dispatch_indirect != nullptr) {
        dispatch_indirect(encoder, sel_indirect, table[b], off, step.group);
      } else {
        [encoder dispatchThreadgroupsWithIndirectBuffer:table[b]
                                  indirectBufferOffset:off
                                 threadsPerThreadgroup:step.group];
      }
    } else if (step.threads) {
      dispatch_threads(encoder, sel_threads, step.grid, step.group);
    } else {
      dispatch_groups(encoder, sel_groups, step.grid, step.group);
    }
  }
  stats->binds += sent;
  stats->binds_skipped += skipped;
  stats->barriers += barriers_sent;
  stats->launches += last - first;
}

// One fence a pass, reused in a ring: a chain of leads can go on for as long as
// an answer does, and by then the GPU has long left the pass that had it before.
id<MTLFence> Engine::fence(size_t index) {
  constexpr size_t kRing = 4096;
  index %= kRing;
  while (fences_.size() <= index) {
    fences_.push_back([device_ newFence]);
  }
  return fences_[index];
}

void Engine::encode_passes(
    Program& program,
    id<MTLCommandBuffer> buffer,
    size_t first,
    size_t last,
    const RunOptions& options,
    size_t* fence_index,
    RunStats* stats,
    bool force_chain) {
  size_t s = first;
  while (s < last) {
    bool serial = options.dispatch == kSerial;
    size_t end = last;
    const bool cut_at_barriers = options.barriers == kPasses && options.dispatch != kSerial;
    if (options.dispatch == kHybrid) {
      const uint32_t min_run = options.min_run > 1 ? (uint32_t)options.min_run : 2;
      if (program.steps[s].chain_run >= min_run) {
        serial = true;
        end = std::min(last, s + program.steps[s].chain_run);
      } else {
        end = s + 1;
        while (end < last && program.steps[end].chain_run < min_run &&
               !(cut_at_barriers && program.steps[end].barrier_min)) {
          ++end;
        }
      }
    } else if (cut_at_barriers) {
      end = s + 1;
      while (end < last && !program.steps[end].barrier_min) {
        ++end;
      }
    }
    const ExpertGate* ask = nullptr;
    for (const ExpertGate& gate : program.gates) {
      if (gate.take && gate.step == s) {
        gate.bank->encode_wait(buffer, gate.layer);
      } else if (gate.step >= s && gate.step < end) {
        end = gate.take ? gate.step : gate.step + 1;
        ask = gate.take ? nullptr : &gate;
        break;
      }
    }
    id<MTLComputeCommandEncoder> encoder = [buffer
        computeCommandEncoderWithDispatchType:serial ? MTLDispatchTypeSerial
                                                     : MTLDispatchTypeConcurrent];
    // Metal does not order two passes over buffers it does not track, in one
    // command buffer or across two, so every pass after the first of a run
    // waits on the fence of the pass before it.  MLX does the same.
    const bool chained = end < last || *fence_index > 0 || options.split > 0 || force_chain;
    if (chained && *fence_index > 0) {
      [encoder waitForFence:fence(*fence_index - 1)];
    }
    {
      AllocScope encode_allocations;
      encode(program, encoder, s, end, options, stats);
      stats->mallocs_encode += encode_allocations.stop();
    }
    if (chained) {
      [encoder updateFence:fence(*fence_index)];
      *fence_index += 1;
    }
    [encoder endEncoding];
    if (ask != nullptr) {
      ask->bank->encode_ask(buffer, ask->layer, ask->count);
    }
    stats->passes += 1;
    s = end;
  }
}

std::string Engine::bind_run(
    Program& program,
    const std::vector<const mx::array*>& inputs,
    const RunOptions& options) {
  if (flight_.active) {
    // One replay at a time: programs share the working memory.
    count_refusal_locked("engine_busy");
    return "engine_busy";
  }
  if (deferred_cb_error_ && deferred_cb_error_->exchange(false, std::memory_order_acq_rel)) {
    count_refusal_locked("failed");
    return "failed:command_buffer: deferred_error";
  }
  if (stuck_ && !recovered()) {
    count_refusal_locked("engine_stuck");
    return "engine_stuck";
  }
  if (!leads_.empty()) {
    // What this run would touch from the host while a lead still runs: its
    // own seeds, a working buffer that has to grow, a per-launch profile.
    const bool alone = options.profile || options.null_encoder || options.fill >= 0 ||
        program.pool_generation != pool_generation_;
    size_t first = alone ? leads_.size() : 0;
    for (size_t i = first; i < leads_.size(); ++i) {
      if (leads_[i].program.get() == &program) {
        first = i + 1;
      }
    }
    if (first > 0) {
      std::string failure = finish_leads_locked(first);
      if (!failure.empty()) {
        count_refusal_locked("failed");
        return failure;
      }
    }
  }
  // MLX's queue and ours are not ordered against each other, and a buffer an
  // input views can still be written by MLX work that carries another
  // array's event.  So everything MLX has committed must have run before our
  // launches read anything: before they are COMMITTED.  With encode_early
  // they are encoded first, under whatever MLX still has on the GPU, and the
  // drain and the sole-holder test follow (finish_early) before the commit.
  const bool early = options.encode_early && !options.skip_drain;
  if (!early && !options.skip_drain && !wait_for_mlx(wait_floor_ns_)) {
    count_refusal_locked("mlx_busy");
    return "mlx_busy";
  }
  grow_.clear();
  grown_now_ = 0;
  grown_now_bytes_ = 0;
  std::string reason =
      can_run_locked(program, inputs, true, !options.skip_drain && !early, !early, &grow_);
  if (!reason.empty()) {
    count_refusal_locked(reason);
    return reason;
  }
  if (!grow_.empty() && !leads_.empty()) {
    std::string failure = finish_leads_locked();
    if (!failure.empty()) {
      count_refusal_locked("failed");
      return failure;
    }
  }
  if (!grow_.empty() && early && !wait_for_mlx(wait_floor_ns_)) {
    // The copy below reads the input's bytes: MLX must have written them.
    count_refusal_locked("mlx_busy");
    return "mlx_busy";
  }

  // Hold every input for the length of the run.  This is taken after the
  // sole-holder test above, which must see only the caller's references.
  held_.clear();
  for (const mx::array* array : inputs) {
    held_.push_back(*array);
  }
  fresh_.clear();
  try {
    for (int b : grow_) {
      // The input arrived in a buffer shorter than the recorded one: this run
      // works on a copy in a buffer of the recorded length.  The caller's
      // array is not written; the outputs that live in this input's buffer
      // live in the copy.
      const size_t member = (size_t)program.members[(size_t)b][0];
      const mx::array& source = held_[member];
      if (!source.is_available()) {
        const_cast<mx::array&>(source).wait();
      }
      const int64_t shift = source.offset() - program.inputs[member].offset;
      const uint64_t pad = shift < 0 ? (uint64_t)(-shift) : 0;
      const uint64_t need = program.required[(size_t)b] + (shift > 0 ? (uint64_t)shift : 0);
      grown_now_bytes_ += metal_buffer(source.buffer()).length;
      held_[member] = copy_layout(source, need, pad);
      grown_now_ += 1;
    }
    grown_inputs_ += grown_now_;
    grown_bytes_ += grown_now_bytes_;
    for (int b : program.input_buffers) {
      const int member = program.members[(size_t)b][0];
      const mx::array& array = held_[(size_t)member];
      program.table[(size_t)b] = metal_buffer(array.buffer());
      program.delta[(size_t)b] = array.offset() - program.inputs[(size_t)member].offset;
    }
    for (size_t k = 0; k < program.output_buffers.size(); ++k) {
      const int b = program.output_buffers[k];
      uint64_t actual_bytes = 0;
      bool poolable = false;
      mx::allocator::Buffer made = output_pool_
          ? output_pool_->acquire(
                program.fresh_bytes[k], program.fresh_alloc_bytes[k], &actual_bytes, &poolable)
          : mx::allocator::malloc(program.fresh_bytes[k]);
      if (made.ptr() == nullptr) {
        return "failed:prepare: allocation_failed";
      }
      if (output_pool_) {
        program.fresh_alloc_bytes[k] = poolable ? actual_bytes : 0;
      }
      fresh_.push_back(made);
      program.table[(size_t)b] = metal_buffer(made);
    }
    if (program.pool_generation != pool_generation_) {
      for (size_t b = 0; b < program.temp_slot.size(); ++b) {
        const int slot = program.temp_slot[b];
        if (slot >= 0) {
          if (!reserve_temp((size_t)slot, program.buffers[b].nbytes)) {
            return "failed:prepare: allocation_failed";
          }
          program.table[b] = metal_buffer(pool_[(size_t)slot].buffer);
        }
      }
      program.pool_generation = pool_generation_;
    }
    if (options.fill >= 0) {
      for (size_t b = 0; b < program.temp_slot.size(); ++b) {
        if (program.temp_slot[b] >= 0) {
          std::memset(host_bytes(program.table[b]), options.fill, program.table[b].length);
        }
      }
      for (int b : program.output_buffers) {
        std::memset(
            host_bytes(program.table[(size_t)b]), options.fill, program.table[(size_t)b].length);
      }
    }
    for (int b : program.seed_buffers) {
      const BufferSpec& seed = program.buffers[(size_t)b];
      std::memcpy(host_bytes(program.table[(size_t)b]), seed.data.data(), seed.data.size());
    }
    // An output whose buffer still held a recycled constant when the recording
    // first wrote it starts each run with that constant's bytes: MLX's donated
    // in-place updates (slice update, scatter) write only some elements and
    // leave the rest as the constant had them.  After the fill, like a seed.
    for (int b : program.seeded_outputs) {
      const BufferSpec& seed = program.buffers[(size_t)b];
      std::memcpy(host_bytes(program.table[(size_t)b]), seed.data.data(), seed.data.size());
    }
  } catch (const std::exception& error) {
    return std::string("failed:prepare: ") + error.what();
  }
  return "";
}

std::string Engine::commit_run(
    Program& program, const RunOptions& options, Flight* flight, RunStats* stats) {
  const size_t n_steps = program.steps.size();
  const size_t chunk = options.split > 0 ? (size_t)options.split : n_steps;
  const uint64_t encode_start = now_ns();
  size_t fence_index = chain_fences_;
  const bool hold_back = options.encode_early && !options.skip_drain;

  // Detect any in-flight PleSsdTable::stage_async_into tasks writing into this
  // run's unified Metal input buffers. When the earliest step using those
  // buffers is s_wait > 0 (e.g. embed_tokens + Layer 0 precede layers.1.ple),
  // commit [0, s_wait) immediately so the GPU executes Layer 0 concurrently
  // with SSD pread + NEON dequant and post-L0 CB encoding.
  std::vector<std::shared_ptr<PleAsyncTask>> pending_ple;
  size_t ple_wait_step = n_steps;
  if (ple_has_active_stages()) {
    std::vector<std::shared_ptr<PleAsyncTask>> active_stages;
    ple_snapshot_active_stages(&active_stages);
    if (!active_stages.empty()) {
      struct StageSpan {
        uintptr_t start;
        uintptr_t end;
        size_t task_idx;
        bool matched;
      };
      std::vector<StageSpan> spans;
      spans.reserve(active_stages.size());
      for (size_t i = 0; i < active_stages.size(); ++i) {
        const auto& t = active_stages[i];
        if (!t || !t->table || t->external_out == nullptr || t->row_ids.empty()) {
          continue;
        }
        const size_t slen = t->row_ids.size() * static_cast<size_t>(t->table->dim()) *
                            ple_dtype_itemsize(t->out_dtype);
        if (slen == 0) {
          continue;
        }
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(t->external_out);
        const uintptr_t s1 = (slen > std::numeric_limits<uintptr_t>::max() - s0)
                                 ? std::numeric_limits<uintptr_t>::max()
                                 : s0 + slen;
        spans.push_back(StageSpan{s0, s1, i, false});
      }
      if (!spans.empty()) {
        for (int b : program.input_buffers) {
          id<MTLBuffer> mbuf = program.table[(size_t)b];
          if (mbuf == nil) {
            continue;
          }
          const size_t blen = (size_t)mbuf.length;
          const uint8_t* ptr = blen > 0 ? host_bytes(mbuf) : nullptr;
          if (ptr == nullptr) {
            continue;
          }
          const uintptr_t b0 = reinterpret_cast<uintptr_t>(ptr);
          const uintptr_t b1 = (blen > std::numeric_limits<uintptr_t>::max() - b0)
                                   ? std::numeric_limits<uintptr_t>::max()
                                   : b0 + blen;
          bool buf_matched = false;
          for (auto& span : spans) {
            if (b0 < span.end && span.start < b1) {
              span.matched = true;
              buf_matched = true;
            }
          }
          if (buf_matched) {
            const uint32_t first_use = program.first_step_using_buffer[(size_t)b];
            if (first_use < ple_wait_step) {
              ple_wait_step = (size_t)first_use;
            }
          }
        }
        for (const auto& span : spans) {
          if (!span.matched) {
            continue;
          }
          const auto& cand = active_stages[span.task_idx];
          bool dup = false;
          for (const auto& existing : pending_ple) {
            if (existing.get() == cand.get()) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            pending_ple.push_back(cand);
          }
        }
      }
    }
  }
  auto check_ple_error = [&pending_ple](std::string* err_out) -> bool {
    for (const auto& t : pending_ple) {
      if (t->error_kind != 0) {
        if (err_out != nullptr) {
          *err_out = t->error_msg.empty() ? "stage_async_failed" : t->error_msg;
        }
        return true;
      }
    }
    return false;
  };
  auto all_ple_done = [&pending_ple]() -> bool {
    for (const auto& t : pending_ple) {
      if (!t->finished.load(std::memory_order_acquire)) {
        return false;
      }
    }
    return true;
  };

  bool ple_ready = pending_ple.empty();
  if (!ple_ready) {
    if (all_ple_done()) {
      if (check_ple_error(nullptr)) {
        return "ple_stage_error";
      }
      std::atomic_thread_fence(std::memory_order_seq_cst);
      ple_ready = true;
    } else if (ple_wait_step == 0 || ple_wait_step >= n_steps || hold_back) {
      for (const auto& t : pending_ple) {
        ple_wait_async_task(t, /*spin_us=*/200);
      }
      if (check_ple_error(nullptr)) {
        return "ple_stage_error";
      }
      std::atomic_thread_fence(std::memory_order_seq_cst);
      ple_ready = true;
    }
  }
  const bool has_ple_split = (!ple_ready && ple_wait_step > 0 && ple_wait_step < n_steps);
  const bool use_event =
      (spin_lead_ns_.load(std::memory_order_relaxed) > 0 && done_event_ != nil && !options.profile);

  flight->all = (options.split > 0 || hold_back || has_ple_split) ? [NSMutableArray array] : nil;
  flight->done = dispatch_semaphore_create(0);
  flight->handled = std::make_shared<std::atomic<uint64_t>>(0);
  flight->err_state = std::make_shared<std::atomic<uint8_t>>(Flight::kErrPending);
  flight->retention = std::make_shared<FlightRetention>();
  flight->event_seq = 0;
  flight->woke_by_event = false;
  flight->experts = program.gates.empty() ? nullptr : program.gates.front().bank;
  // Defer table/delta snapshots to abandon() so normal hot replays avoid two
  // per-round std::vector heap allocations and frees.
  dispatch_semaphore_t done = flight->done;
  std::shared_ptr<std::atomic<uint64_t>> handled = flight->handled;
  std::shared_ptr<std::atomic<uint8_t>> err_state = flight->err_state;
  std::shared_ptr<FlightRetention> retention = flight->retention;
  std::shared_ptr<std::atomic<bool>> deferred_err = deferred_cb_error_;
  NSMutableArray<id<MTLCommandBuffer>>* held_ple_cbs =
      has_ple_split ? [NSMutableArray array] : nil;
  id<MTLCommandBuffer> last_committed_pre = nil;

  auto flush_held_ple = [&]() -> std::string {
    std::string err_msg;
    if (check_ple_error(&err_msg)) {
      if (last_committed_pre != nil) {
        [last_committed_pre waitUntilCompleted];
      }
      [held_ple_cbs removeAllObjects];
      return std::string("failed:ple_stage: ") + err_msg;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (id<MTLCommandBuffer> pending_cb in held_ple_cbs) {
      [pending_cb commit];
      if (flight->first_committed_at == 0) {
        flight->first_committed_at = now_ns();
      }
    }
    [held_ple_cbs removeAllObjects];
    ple_ready = true;
    return "";
  };

  size_t s = 0;
  while (s < n_steps) {
    size_t end = std::min(n_steps, s + chunk);
    if (has_ple_split && s < ple_wait_step && end > ple_wait_step) {
      end = ple_wait_step;
    }
    id<MTLCommandBuffer> buffer = [queue_ commandBufferWithUnretainedReferences];
    encode_passes(program, buffer, s, end, options, &fence_index, stats, has_ple_split || options.lead);
    if (end == n_steps) {
      if (options.lead) {
        void* raw = lead_event_->cast<mx::metal::EventImpl>().mtl_event();
        [buffer encodeSignalEvent:(__bridge id<MTLSharedEvent>)raw value:lead_seq_];
      }
      if (use_event) {
        const uint64_t seq = ++done_seq_;
        [buffer encodeSignalEvent:done_event_ value:seq];
        flight->event_seq = seq;
      }
      // Snapshot strictly earlier CBs (completed_cb is `buffer` itself), so every
      // CB in the flight is checked without creating a retain cycle if `buffer`
      // is never committed (encode_early decline or post-split PLE failure).
      NSArray<id<MTLCommandBuffer>>* prior_cbs =
          (flight->all != nil && flight->all.count > 0) ? [flight->all copy] : nil;
      [buffer addCompletedHandler:^(id<MTLCommandBuffer> completed_cb) {
        @autoreleasepool {
          bool any_error = (completed_cb.status == MTLCommandBufferStatusError);
          if (!any_error && prior_cbs != nil) {
            for (id<MTLCommandBuffer> cb in prior_cbs) {
              if (cb.status == MTLCommandBufferStatusError) {
                any_error = true;
                break;
              }
            }
          }
          if (any_error && err_state) {
            uint8_t expected = Flight::kErrPending;
            if (!err_state->compare_exchange_strong(
                    expected,
                    Flight::kErrHandlerSawError,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire) &&
                expected == Flight::kErrLeftByEventClean && deferred_err) {
              deferred_err->store(true, std::memory_order_release);
            }
          }
          handled->store(now_ns(), std::memory_order_release);
          // Any arrays/buffers parked into retention on abandon() stay alive
          // until this last GPU consumer completes, then release cleanly.
          retention->release_all();
          dispatch_semaphore_signal(done);
        }
      }];
    }
    if (!hold_back) {
      if (!ple_ready && s >= ple_wait_step) {
        [held_ple_cbs addObject:buffer];
        if (all_ple_done()) {
          std::string ple_fail = flush_held_ple();
          if (!ple_fail.empty()) {
            return ple_fail;
          }
        }
      } else {
        [buffer commit];
        if (has_ple_split && s < ple_wait_step) {
          last_committed_pre = buffer;
        }
        if (flight->first_committed_at == 0) {
          flight->first_committed_at = now_ns();
        }
      }
    }
    stats->command_buffers += 1;
    [flight->all addObject:buffer];
    if (flight->first == nil) {
      flight->first = buffer;
    }
    flight->last = buffer;
    s = end;
  }
  if (!hold_back && !ple_ready) {
    for (const auto& t : pending_ple) {
      ple_wait_async_task(t, /*spin_us=*/250);
    }
    std::string ple_fail = flush_held_ple();
    if (!ple_fail.empty()) {
      return ple_fail;
    }
  }
  flight->committed_at = now_ns();
  stats->encode_ns = flight->committed_at - encode_start;
  if (options.lead) {
    chain_fences_ = fence_index;
  }
  return "";
}

// MLX orders its work against another stream's through an event on the array.
// Its constructor is not exported, so one is taken from an array it evaluated
// on a stream of ours; copies of it share the Metal event at any value.
bool Engine::open_lead_event() {
  if (lead_event_) {
    return true;
  }
  try {
    mx::array probe = mx::zeros({1}, mx::float32, mx::new_stream(mx::Device::gpu));
    mx::async_eval({probe});
    mx::Event event = probe.event();
    if (!event.valid()) {
      return false;
    }
    lead_seq_ = event.value();
    probe.wait();
    lead_event_ = event;
  } catch (const std::exception&) {
    return false;
  }
  return true;
}

bool Engine::from_lead(const mx::array& array) const {
  return !leads_.empty() && array.event().valid() &&
      &array.event().cast<mx::metal::EventImpl>() == &lead_event_->cast<mx::metal::EventImpl>();
}

std::string Engine::lead(
    std::shared_ptr<Program> program,
    const std::vector<const mx::array*>& inputs,
    std::vector<mx::array>* outputs,
    const RunOptions& asked) {
  std::lock_guard lock(mutex_);
  const uint64_t wall_start = now_ns();
  const uint64_t cpu_start = thread_cpu_ns();
  RunOptions options = asked;
  options.lead = true;
  options.encode_early = false;
  if (program->steps.empty() || !open_lead_event()) {
    count_refusal_locked("no_lead");
    return "no_lead";
  }
  std::string failure = bind_run(*program, inputs, options);
  Lead next;
  RunStats& stats = next.flight.stats;
  if (failure.empty()) {
    // Another program can hold the GPU for seconds: a round waits for it, it does not fail.
    next.flight.bound = wait_bound(*program, true);
    stats.prepare_ns = now_ns() - wall_start;
    stats.grown = grown_now_;
    stats.grown_bytes = grown_now_bytes_;
    lead_seq_ += 1;
    @autoreleasepool {
      failure = commit_run(*program, options, &next.flight, &stats);
    }
  }
  if (!failure.empty()) {
    release_run(*program);
    count_refusal_locked(failure.rfind("failed:", 0) == 0 ? "failed" : failure);
    return failure;
  }
  failure = build_outputs(*program, outputs);
  mx::Event event = *lead_event_;
  event.set_value(lead_seq_);
  for (const mx::array& out : *outputs) {
    out.attach_event(event);
    out.set_status(mx::array::Status::evaluated);
  }
  next.held = std::move(held_);
  next.held.insert(next.held.end(), outputs->begin(), outputs->end());
  next.program = std::move(program);
  Program& run = *next.program;
  leads_.push_back(std::move(next));
  if (!failure.empty()) {
    finish_leads_locked();  // an output could not be made: nothing may be freed under the GPU
  }
  release_run(run);
  if (!leads_.empty()) {
    RunStats& kept = leads_.back().flight.stats;
    kept.wall_ns = now_ns() - wall_start;
    kept.cpu_ns = thread_cpu_ns() - cpu_start;
  }
  return failure;
}

std::string Engine::finish_leads(size_t keep) {
  std::lock_guard lock(mutex_);
  return finish_leads_locked(leads_.size() > keep ? leads_.size() - keep : 0);
}

std::string Engine::finish_leads_locked(size_t count) {
  std::string failure;
  count = std::min(count, leads_.size());
  for (size_t i = 0; i < count; ++i) {
    Lead& lead = leads_[i];
    const uint64_t from = now_ns();
    if (!wait_flight(lead.flight, *lead.program, lead.flight.bound)) {
      park_leads();
      stuck_ = true;
      stuck_buffer_ = lead.flight.last;
      count_refusal_locked("timeout");
      failure = "failed:timeout: a lead did not complete";
      count = leads_.size();
      break;
    }
    lead.flight.woke_at = now_ns();
    lead.flight.stats.wait_ns = lead.flight.woke_at - from;
    std::string verdict = flight_verdict(lead.flight, &lead.flight.stats);
    account_run(*lead.program, lead.flight.stats, verdict);
    lead_stats_.push_back(lead.flight.stats);
    if (failure.empty()) {
      failure = std::move(verdict);
    }
  }
  leads_.erase(leads_.begin(), leads_.begin() + (ptrdiff_t)count);
  if (leads_.empty()) {
    chain_fences_ = 0;
  }
  return failure;
}

// The GPU may still be in them: kept with the abandoned run's buffers.
void Engine::park_leads() {
  for (Lead& lead : leads_) {
    for (mx::array& array : lead.held) {
      parked_held_.push_back(std::move(array));
    }
    lead.held.clear();
    parked_programs_.push_back(lead.program);
  }
}

std::vector<RunStats> Engine::take_lead_stats() {
  std::lock_guard lock(mutex_);
  return std::exchange(lead_stats_, {});
}

std::string Engine::finish_early(Program& program, Flight* flight) {
  // The launches are encoded; nothing is on the GPU yet.
  if (!wait_for_mlx(wait_floor_ns_)) {
    return "mlx_busy";
  }
  std::string reason = settle_run(program);
  if (!reason.empty()) {
    return reason;
  }
  for (id<MTLCommandBuffer> buffer in flight->all) {
    [buffer commit];
    if (flight->first_committed_at == 0) {
      flight->first_committed_at = now_ns();
    }
  }
  flight->committed_at = now_ns();
  return "";
}

std::string Engine::flight_verdict(const Flight& flight, RunStats* stats) {
  id<MTLCommandBuffer> bad = nil;
  if (flight.woke_by_event) {
    if (flight.last.status == MTLCommandBufferStatusError) {
      bad = flight.last;
    }
    for (id<MTLCommandBuffer> buffer in flight.all) {
      if (buffer.status == MTLCommandBufferStatusError) {
        bad = buffer;
        break;
      }
    }
  } else {
    if (flight.last.status != MTLCommandBufferStatusCompleted) {
      bad = flight.last;
    }
    for (id<MTLCommandBuffer> buffer in flight.all) {
      if (buffer.status != MTLCommandBufferStatusCompleted) {
        bad = buffer;
        break;
      }
    }
  }
  if (bad == nil && flight.err_state) {
    if (flight.woke_by_event) {
      uint8_t expected = Flight::kErrPending;
      if (!flight.err_state->compare_exchange_strong(
              expected,
              Flight::kErrLeftByEventClean,
              std::memory_order_acq_rel,
              std::memory_order_acquire) &&
          expected == Flight::kErrHandlerSawError) {
        if (flight.last.status == MTLCommandBufferStatusError) {
          bad = flight.last;
        }
        for (id<MTLCommandBuffer> buffer in flight.all) {
          if (buffer.status == MTLCommandBufferStatusError) {
            bad = buffer;
            break;
          }
        }
        if (bad == nil) {
          return "failed:command_buffer: unknown";
        }
      }
    } else {
      const uint8_t prev = flight.err_state->exchange(
          Flight::kErrReportedOrAbandoned, std::memory_order_acq_rel);
      if (prev == Flight::kErrHandlerSawError) {
        return "failed:command_buffer: unknown";
      }
    }
  }
  if (bad != nil) {
    if (flight.err_state) {
      flight.err_state->store(Flight::kErrReportedOrAbandoned, std::memory_order_release);
    }
    // collect() calls this on a Python thread, outside any pool: the error's
    // strings come back autoreleased.
    @autoreleasepool {
      return std::string("failed:command_buffer: ") +
          (bad.error.localizedDescription.UTF8String ?: "unknown");
    }
  }
  if (flight.experts) {
    const std::string why = flight.experts->error();
    if (!why.empty()) {
      return "failed:experts: " + why;
    }
  }
  const double raw_start = flight.first.GPUStartTime;
  const double raw_end = flight.last.GPUEndTime;
  if (raw_start > 0.0 && raw_end >= raw_start) {
    stats->gpu_ns = (uint64_t)((raw_end - raw_start) * 1e9);
    const uint64_t gpu_start = (uint64_t)(raw_start * 1e9);
    const uint64_t gpu_end = (uint64_t)(raw_end * 1e9);
    const uint64_t handled = flight.handled ? flight.handled->load(std::memory_order_acquire) : 0;
    stats->start_ns =
        gpu_start > flight.first_committed_at ? gpu_start - flight.first_committed_at : 0;
    stats->notify_ns = handled > gpu_end ? handled - gpu_end : 0;
    stats->wake_ns = flight.woke_at > handled && handled != 0 ? flight.woke_at - handled : 0;
  } else {
    // Event wakeup arrived ahead of Metal's completion handler populating GPUEndTime.
    const uint64_t origin =
        flight.first_committed_at != 0 ? flight.first_committed_at : flight.committed_at;
    const uint64_t gpu_start = raw_start > 0.0 ? (uint64_t)(raw_start * 1e9) : origin;
    stats->start_ns = gpu_start > origin ? gpu_start - origin : 0;
    stats->gpu_ns = flight.woke_at > gpu_start ? flight.woke_at - gpu_start : 0;
    stats->notify_ns = 0;
    stats->wake_ns = 0;
  }
  return "";
}

std::string Engine::build_outputs(Program& program, std::vector<mx::array>* outputs) {
  try {
    const size_t base = outputs->size();
    size_t next_fresh = 0;
    first_on_scratch_.assign(program.buffers.size(), -1);
    fresh_of_scratch_.assign(program.buffers.size(), -1);
    for (int b : program.output_buffers) {
      fresh_of_scratch_[(size_t)b] = (int)next_fresh++;
    }
    for (size_t j = 0; j < program.outputs.size(); ++j) {
      const ArraySpec& spec = program.outputs[j];
      if (spec.alias_input >= 0 && program.inputs[(size_t)spec.alias_input].pages) {
        // The whole bank, at the length it has now.
        const mx::array& bank = held_[(size_t)spec.alias_input];
        mx::array out(bank.shape(), bank.dtype(), nullptr, {});
        out.copy_shared_buffer(bank);
        out.set_status(mx::array::Status::available);
        outputs->push_back(std::move(out));
        continue;
      }
      mx::array out(spec.shape, spec.dtype, nullptr, {});
      const int64_t itemsize = (int64_t)out.itemsize();
      if (spec.alias_input >= 0) {
        const mx::array& in = held_[(size_t)spec.alias_input];
        const int64_t relative =
            spec.offset - program.inputs[(size_t)spec.alias_input].offset;
        out.copy_shared_buffer(
            in, spec.strides, unpack_flags(spec.flags), spec.data_size, relative / itemsize);
      } else if (spec.buffer < 0) {
        out.set_data(mx::allocator::malloc(0));
      } else if (first_on_scratch_[(size_t)spec.buffer] < 0) {
        const int which = fresh_of_scratch_[(size_t)spec.buffer];
        const bool pooled =
            output_pool_ && (size_t)which < program.fresh_alloc_bytes.size() &&
            program.fresh_alloc_bytes[(size_t)which] > 0;
        if (pooled) {
          out.set_data(
              fresh_[(size_t)which],
              spec.data_size,
              spec.strides,
              unpack_flags(spec.flags),
              spec.offset,
              OutputBufferPool::Deleter{output_pool_});
        } else {
          out.set_data(
              fresh_[(size_t)which],
              spec.data_size,
              spec.strides,
              unpack_flags(spec.flags),
              spec.offset,
              mx::allocator::free);
        }
        fresh_[(size_t)which] = mx::allocator::Buffer{nullptr};
        first_on_scratch_[(size_t)spec.buffer] = (int)j;
      } else {
        const mx::array& owner = (*outputs)[base + (size_t)first_on_scratch_[(size_t)spec.buffer]];
        out.copy_shared_buffer(
            owner,
            spec.strides,
            unpack_flags(spec.flags),
            spec.data_size,
            (spec.offset - owner.offset()) / itemsize);
      }
      out.set_status(mx::array::Status::available);
      outputs->push_back(std::move(out));
    }
  } catch (const std::exception& error) {
    return std::string("failed:outputs: ") + error.what();
  }
  return "";
}

void Engine::release_run(Program& program) {
  // Anything allocated for an output that no array took over goes back.
  for (auto& buffer : fresh_) {
    if (buffer.ptr() != nullptr) {
      mx::allocator::free(buffer);
    }
  }
  fresh_.clear();
  held_.clear();
  for (int b : program.input_buffers) {
    program.table[(size_t)b] = nil;
  }
  for (int b : program.output_buffers) {
    program.table[(size_t)b] = nil;
  }
}

void Engine::account_run(Program& program, const RunStats& stats, const std::string& failure) {
  last_ = stats;
  if (failure == "null_run") {
    return;  // measured, nothing ran: no outputs, no totals
  }
  if (failure.empty()) {
    runs_ += 1;
    program.runs += 1;
    if (stats.gpu_ns > 0 && (program.best_gpu_ns == 0 || stats.gpu_ns < program.best_gpu_ns)) {
      program.best_gpu_ns = stats.gpu_ns;
    }
    program.settle_was_futile = false;
    const uint64_t to_handler = stats.start_ns + stats.gpu_ns + stats.notify_ns;
    if (to_handler > 0) {
      program.wait_ema_ns =
          program.wait_ema_ns == 0 ? to_handler : (program.wait_ema_ns * 7 + to_handler) / 8;
    }
    total_.launches += stats.launches;
    total_.command_buffers += stats.command_buffers;
    total_.encode_ns += stats.encode_ns;
    total_.gpu_ns += stats.gpu_ns;
    total_.wall_ns += stats.wall_ns;
    total_.cpu_ns += stats.cpu_ns;
    total_.wait_ns += stats.wait_ns;
    total_.prepare_ns += stats.prepare_ns;
    total_.outputs_ns += stats.outputs_ns;
    total_.start_ns += stats.start_ns;
    total_.notify_ns += stats.notify_ns;
    total_.wake_ns += stats.wake_ns;
    total_.binds += stats.binds;
    total_.binds_skipped += stats.binds_skipped;
    total_.grown += stats.grown;
    total_.grown_bytes += stats.grown_bytes;
  } else {
    count_refusal_locked("failed");
  }
}

std::string Engine::run(
    Program& program,
    const std::vector<const mx::array*>& inputs,
    std::vector<mx::array>* outputs,
    const RunOptions& options) {
  std::lock_guard lock(mutex_);
  const uint64_t wall_start = now_ns();
  const uint64_t cpu_start = thread_cpu_ns();
  RunStats stats;
  AllocScope all_allocations;

  std::string failure = bind_run(program, inputs, options);
  if (!failure.empty() && failure.rfind("failed:", 0) != 0) {
    return failure;  // nothing was touched
  }
  const uint64_t bound = wait_bound(program, options.patient_default_floor);
  id<MTLCommandBuffer> timed_out = nil;
  std::shared_ptr<FlightRetention> timed_out_retention;
  stats.prepare_ns = now_ns() - wall_start;
  stats.grown = grown_now_;
  stats.grown_bytes = grown_now_bytes_;

  if (failure.empty()) {
    @autoreleasepool {
      const size_t n_steps = program.steps.size();
      size_t fence_index = 0;
      if (options.null_encoder) {
        if (null_encoder_ == nil) {
          null_encoder_ = [[MTPLXNullEncoder alloc] init];
        }
        const uint64_t encode_start = now_ns();
        AllocScope encode_allocations;
        encode(program, (id<MTLComputeCommandEncoder>)null_encoder_, 0, n_steps, options, &stats);
        stats.mallocs_encode += encode_allocations.stop();
        stats.encode_ns = now_ns() - encode_start;
        failure = "null_run";
      } else if (options.profile) {
        // One command buffer per launch: the GPU's own clock per step.
        profile_.clear();
        profile_.reserve(n_steps);
        RunOptions single = options;
        single.dispatch = options.dispatch == kHybrid ? (int)kConcurrent : options.dispatch;
        single.split = 0;
        for (size_t s = 0; s < n_steps && failure.empty(); ++s) {
          const uint64_t step_start = now_ns();
          id<MTLCommandBuffer> buffer = [queue_ commandBufferWithUnretainedReferences];
          fence_index = 0;
          encode_passes(program, buffer, s, s + 1, single, &fence_index, &stats);
          stats.command_buffers += 1;
          if (!commit_and_wait(buffer, bound)) {
            timed_out = buffer;
            failure = "failed:timeout: launch " + std::to_string(s) + " did not complete";
            break;
          }
          if (buffer.status != MTLCommandBufferStatusCompleted) {
            failure = std::string("failed:command_buffer: ") +
                (buffer.error.localizedDescription.UTF8String ?: "unknown");
          }
          StepTime time;
          time.kernel = program.steps[s].kernel;
          time.gpu_ns = (uint64_t)((buffer.GPUEndTime - buffer.GPUStartTime) * 1e9);
          time.wall_ns = now_ns() - step_start;
          stats.gpu_ns += time.gpu_ns;
          profile_.push_back(time);
          if (failure.empty() && options.after_step) {
            options.after_step(s);
          }
        }
      } else if (n_steps > 0) {
        Flight flight;
        std::string commit_err = commit_run(program, options, &flight, &stats);
        if (!commit_err.empty()) {
          if (commit_err.rfind("failed:", 0) != 0) {
            release_run(program);
            count_refusal_locked(commit_err);
            return commit_err;
          }
          failure = std::move(commit_err);
        }
        if (failure.empty() && options.encode_early && !options.skip_drain) {
          const uint64_t drain_start = now_ns();
          std::string declined = finish_early(program, &flight);
          stats.prepare_ns += now_ns() - drain_start;
          if (!declined.empty()) {
            // Encoded and never committed: nothing was touched.
            release_run(program);
            count_refusal_locked(declined);
            return declined;
          }
        }
        if (failure.empty()) {
          // The thread sleeps here until the GPU is done: no polling.  The wait
          // is bounded: a launch that never ends must not hold the caller.
          const bool completed = wait_flight(flight, program, bound);
          flight.woke_at = now_ns();
          stats.wait_ns = flight.woke_at - flight.committed_at;
          if (!completed) {
            if (flight.err_state) {
              flight.err_state->store(
                  Flight::kErrReportedOrAbandoned, std::memory_order_release);
            }
            // Nothing of this run may be read.
            timed_out = flight.last;
            timed_out_retention = flight.retention;
            failure = "failed:timeout: no completion within " +
                std::to_string(bound / 1'000'000ull) + " ms";
          } else {
            const std::string led = finish_leads_locked();
            failure = flight_verdict(flight, &stats);
            if (failure.empty()) {
              failure = led;
            }
          }
        }
      }
    }
  }

  const uint64_t outputs_start = now_ns();
  if (failure.empty()) {
    failure = build_outputs(program, outputs);
  }
  if (timed_out != nil) {
    // The GPU may still be writing this run's buffers: nothing is freed or
    // reused until the command buffer has left it.
    abandon(timed_out, program, timed_out_retention);
  }
  release_run(program);

  const uint64_t end = now_ns();
  stats.outputs_ns = end - outputs_start;
  stats.wall_ns = end - wall_start;
  stats.cpu_ns = thread_cpu_ns() - cpu_start;
  stats.mallocs_total = all_allocations.stop();
  account_run(program, stats, failure);
  if (failure == "null_run") {
    return "";
  }
  return failure;
}

RoundStepResult Engine::step_round(
    Program& program,
    const std::vector<const mx::array*>& inputs,
    const RunOptions& options,
    int packet_output,
    int rows,
    int commit_output) {
  RoundStepResult res;
  res.outputs.reserve(program.outputs.size());
  RunOptions step_options = options;
  step_options.patient_default_floor = true;
  res.reason = run(program, inputs, &res.outputs, step_options);
  if (!res.reason.empty()) {
    return res;
  }
  if (packet_output >= 0 && (size_t)packet_output < res.outputs.size() && rows >= 1) {
    const mx::array& pkt = res.outputs[(size_t)packet_output];
    const size_t need = (size_t)(2 + rows + (rows - 1));
    if (pkt.dtype().val() == mx::int32.val() && pkt.flags().row_contiguous &&
        pkt.buffer().ptr() != nullptr && pkt.data_size() >= need) {
      const uint8_t* raw = host_bytes(pkt.buffer()) + pkt.offset();
      const auto* vals = reinterpret_cast<const int32_t*>(raw);
      const int32_t n = vals[0];
      const int32_t status = vals[1];
      const int32_t tok_count = std::min<int32_t>(std::max<int32_t>(n + 1, 0), rows);
      res.accepted = n;
      res.status = status;
      res.tokens.assign(vals + 2, vals + 2 + tok_count);
      const int32_t k = rows - 1;
      res.probs.resize((size_t)k);
      if (k > 0) {
        std::memcpy(res.probs.data(), vals + 2 + rows, (size_t)k * sizeof(float));
      }
      res.has_packet = true;
    }
  }
  if (commit_output >= 0 && (size_t)commit_output < res.outputs.size()) {
    const mx::array& com = res.outputs[(size_t)commit_output];
    if ((com.dtype().val() == mx::uint32.val() || com.dtype().val() == mx::int32.val()) &&
        com.flags().row_contiguous && com.buffer().ptr() != nullptr && com.data_size() >= 2) {
      const uint8_t* raw = host_bytes(com.buffer()) + com.offset();
      uint32_t pair[2] = {0, 0};
      std::memcpy(pair, raw, sizeof(pair));
      res.kept = pair[0];
      res.emitted = pair[1];
      res.has_commit = true;
    }
  }
  return res;
}

std::string Engine::submit(
    std::shared_ptr<Program> program,
    const std::vector<const mx::array*>& inputs,
    const RunOptions& options) {
  std::lock_guard lock(mutex_);
  const uint64_t wall_start = now_ns();
  const uint64_t cpu_start = thread_cpu_ns();
  AllocScope all_allocations;

  std::string failure = bind_run(*program, inputs, options);
  if (!failure.empty()) {
    if (failure.rfind("failed:", 0) == 0) {
      release_run(*program);
      count_refusal_locked("failed");
    }
    return failure;
  }
  flight_ = Flight();
  flight_.bound = wait_bound(*program);
  flight_.stats.prepare_ns = now_ns() - wall_start;
  flight_.stats.grown = grown_now_;
  flight_.stats.grown_bytes = grown_now_bytes_;
  @autoreleasepool {
    if (!program->steps.empty()) {
      std::string commit_err = commit_run(*program, options, &flight_, &flight_.stats);
      if (!commit_err.empty()) {
        release_run(*program);
        flight_ = Flight();
        count_refusal_locked(commit_err.rfind("failed:", 0) == 0 ? "failed" : commit_err);
        return commit_err;
      }
      if (options.encode_early && !options.skip_drain) {
        const uint64_t drain_start = now_ns();
        std::string declined = finish_early(*program, &flight_);
        flight_.stats.prepare_ns += now_ns() - drain_start;
        if (!declined.empty()) {
          release_run(*program);
          flight_ = Flight();
          count_refusal_locked(declined);
          return declined;
        }
      }
    } else {
      flight_.committed_at = now_ns();
    }
  }
  flight_.program = std::move(program);
  flight_.active = true;
  flight_.stats.wall_ns = now_ns() - wall_start;
  flight_.stats.cpu_ns = thread_cpu_ns() - cpu_start;
  flight_.stats.mallocs_total = all_allocations.stop();
  return "";
}

std::string Engine::collect(std::vector<mx::array>* outputs, uint64_t timeout_ns) {
  std::lock_guard lock(mutex_);
  if (!flight_.active) {
    return "no_flight";
  }
  const uint64_t wall_start = now_ns();
  const uint64_t cpu_start = thread_cpu_ns();
  AllocScope all_allocations;
  const bool completed =
      flight_.done == nil || wait_flight(flight_, *flight_.program, timeout_ns);
  if (!completed) {
    flight_.stats.wall_ns += now_ns() - wall_start;
    flight_.stats.cpu_ns += thread_cpu_ns() - cpu_start;
    flight_.stats.mallocs_total += all_allocations.stop();
    return "pending";
  }
  // What the GPU took is known from the command buffers; what the caller
  // waited is only the time it spent in here.
  flight_.woke_at = now_ns();
  flight_.stats.wait_ns += flight_.woke_at - wall_start;
  Program& program = *flight_.program;
  const std::string led = finish_leads_locked();
  std::string failure = flight_.done == nil ? "" : flight_verdict(flight_, &flight_.stats);
  if (failure.empty()) {
    failure = led;
  }
  const uint64_t outputs_start = now_ns();
  if (failure.empty()) {
    failure = build_outputs(program, outputs);
  }
  release_run(program);
  const uint64_t end = now_ns();
  flight_.stats.outputs_ns = end - outputs_start;
  flight_.stats.wall_ns += end - wall_start;
  flight_.stats.cpu_ns += thread_cpu_ns() - cpu_start;
  flight_.stats.mallocs_total += all_allocations.stop();
  const RunStats stats = flight_.stats;
  std::shared_ptr<Program> keep = std::move(flight_.program);
  flight_ = Flight();
  account_run(*keep, stats, failure);
  return failure;
}

bool Engine::wait_flight(Flight& flight, const Program& program, uint64_t timeout_ns) {
  const bool has_event = (flight.event_seq != 0 && done_event_ != nil);
  if (has_event && done_event_.signaledValue >= flight.event_seq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    flight.woke_by_event = true;
    return true;
  }
  const uint64_t entered = now_ns();
  const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
  const uint64_t deadline =
      timeout_ns > max_u64 - entered ? max_u64 : entered + timeout_ns;
  const uint64_t spin_lead_ns = spin_lead_ns_.load(std::memory_order_relaxed);
  if (spin_lead_ns > 0 && timeout_ns > 0 && program.wait_ema_ns > spin_lead_ns && flight.handled) {
    // Sleep until shortly before the replay is due. Anchor on first_committed_at
    // when available so split command-buffer runs (where wait_ema_ns counts from
    // first_committed_at) do not oversleep past completion.
    const uint64_t origin =
        flight.first_committed_at != 0 ? flight.first_committed_at : flight.committed_at;
    const uint64_t due = origin + program.wait_ema_ns;
    if (due > entered + spin_lead_ns) {
      const uint64_t nap = std::min(timeout_ns, due - spin_lead_ns - entered);
      if (dispatch_semaphore_wait(
              flight.done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)nap)) == 0) {
        return true;
      }
    }
    // ...then watch MTLSharedEvent (updated by GPU firmware ~38 us ahead of
    // Metal's completion handler dispatch thread) and the handler's mark (for
    // error status), strictly bounded to avoid idle CPU burn.
    const uint64_t woke = now_ns();
    const uint64_t target = std::max(woke, due);
    const uint64_t raw_give_up =
        spin_lead_ns > max_u64 - target ? max_u64 : target + spin_lead_ns;
    const uint64_t give_up = std::min(deadline, raw_give_up);
    while (now_ns() < give_up) {
      if (has_event && done_event_.signaledValue >= flight.event_seq) {
        std::atomic_thread_fence(std::memory_order_acquire);
        flight.woke_by_event = true;
        return true;
      }
      if (flight.handled->load(std::memory_order_acquire) != 0) {
        // The handler signals right after its mark; consume the signal so
        // the semaphore stays balanced.
        while (dispatch_semaphore_wait(flight.done, DISPATCH_TIME_NOW) != 0) {
#if defined(__arm64__) || defined(__aarch64__)
          __asm__ volatile("yield");
#endif
        }
        return true;
      }
#if defined(__arm64__) || defined(__aarch64__)
      __asm__ volatile("yield");
#endif
    }
  }
  const uint64_t spent = now_ns() - entered;
  const uint64_t left = timeout_ns > spent ? timeout_ns - spent : 0;
  return dispatch_semaphore_wait(
             flight.done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)left)) == 0;
}

bool Engine::flight_left_gpu(uint64_t timeout_ns) {
  if (!flight_.active || flight_.done == nil) {
    return true;
  }
  if (dispatch_semaphore_wait(
          flight_.done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns)) != 0) {
    return false;
  }
  dispatch_semaphore_signal(flight_.done);  // still to be collected
  return true;
}

void Engine::give_up() {
  std::lock_guard lock(mutex_);
  if (!flight_.active) {
    return;
  }
  if (flight_.err_state) {
    flight_.err_state->store(Flight::kErrReportedOrAbandoned, std::memory_order_release);
  }
  std::shared_ptr<Program> keep = std::move(flight_.program);
  if (flight_.last != nil) {
    // As a run that passed its bound: its buffers stay parked until the
    // command buffer has left the GPU.
    abandon(flight_.last, *keep);
  }
  release_run(*keep);
  flight_ = Flight();
  count_refusal_locked("failed");
}

Engine::Peek Engine::peek(const Program& program, int index) const {
  Peek peek;
  if (index < 0 || (size_t)index >= program.table.size()) {
    return peek;
  }
  id<MTLBuffer> buffer = program.table[(size_t)index];
  if (buffer == nil) {
    return peek;
  }
  peek.bytes = host_bytes(buffer);
  peek.length = (size_t)buffer.length;
  peek.shift = program.delta[(size_t)index];
  return peek;
}

bool Engine::commit_and_wait(id<MTLCommandBuffer> buffer, uint64_t bound_ns) {
  dispatch_semaphore_t done = dispatch_semaphore_create(0);
  [buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
    dispatch_semaphore_signal(done);
  }];
  [buffer commit];
  return dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)bound_ns)) == 0;
}

uint64_t Engine::wait_bound(const Program& program, bool patient) const {
  const bool raised = patient && wait_floor_ns_ == kDefaultWaitFloorNs;
  const uint64_t bound =
      std::max(raised ? kPatientStepWaitFloorNs : wait_floor_ns_, 50 * program.best_gpu_ns);
  return program.gates.empty() ? bound : std::max(bound, kDiskWaitFloorNs);
}

void Engine::abandon(
    id<MTLCommandBuffer> buffer,
    Program& program,
    std::shared_ptr<FlightRetention> retention) {
  stuck_ = true;
  stuck_buffer_ = buffer;
  auto prog_ref = program.shared_from_this();
  parked_programs_.push_back(prog_ref);
  std::shared_ptr<FlightRetention> keep = retention ? std::move(retention) : flight_.retention;
  if (keep) {
    std::lock_guard rlock(keep->mutex);
    if (!keep->released) {
      keep->program = prog_ref;
      keep->table_snapshot = program.table;
      keep->delta_snapshot = program.delta;
      for (const auto& array : held_) {
        keep->held_inputs.push_back(array);
      }
    }
  }
  for (auto& array : held_) {
    parked_held_.push_back(std::move(array));
  }
  held_.clear();
  park_leads();
  leads_.clear();
  chain_fences_ = 0;
  for (auto& made : fresh_) {
    if (made.ptr() != nullptr) {
      parked_fresh_.push_back(made);
      made = mx::allocator::Buffer{nullptr};
    }
  }
  count_refusal_locked("timeout");
}

bool Engine::recovered() {
  if (stuck_buffer_ != nil && stuck_buffer_.status < MTLCommandBufferStatusCompleted) {
    return false;
  }
  for (auto& made : parked_fresh_) {
    mx::allocator::free(made);
  }
  parked_fresh_.clear();
  parked_held_.clear();
  parked_programs_.clear();
  stuck_buffer_ = nil;
  stuck_ = false;
  return true;
}

bool Engine::stuck() {
  std::lock_guard lock(mutex_);
  return stuck_ && !recovered();
}

mx::array Engine::clone_layout(const mx::array& source, uint64_t min_length, uint64_t pad) {
  wait_for_mlx(wait_floor_ns_);
  if (!source.is_available()) {
    const_cast<mx::array&>(source).wait();
  }
  return copy_layout(source, min_length, pad);
}

mx::array Engine::copy_layout(const mx::array& source, uint64_t min_length, uint64_t pad) {
  // The caller has made sure nothing is still writing the source.
  id<MTLBuffer> from = metal_buffer(source.buffer());
  const size_t length = (size_t)from.length;
  mx::allocator::Buffer made =
      mx::allocator::malloc(std::max<size_t>((size_t)min_length, (size_t)pad + length));
  if (made.ptr() == nullptr) {
    throw std::runtime_error("allocation_failed");
  }
  std::memcpy(host_bytes(made) + pad, host_bytes(source.buffer()), length);
  mx::array out(source.shape(), source.dtype(), nullptr, {});
  out.set_data(
      made, source.data_size(), source.strides(), source.flags(),
      source.offset() + (int64_t)pad, mx::allocator::free);
  out.set_status(mx::array::Status::available);
  return out;
}

namespace {

// The pattern of a marked tail: one 64-bit word per 8 bytes, from a counter.
inline uint64_t tail_word(uint64_t seed, uint64_t index) {
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (index + 1);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// [end, length) of the array's buffer, or an empty range when that room is
// not the array's alone to mark.
bool tail_range(const mx::array& array, uint64_t* end, uint64_t* length) {
  if (array.status() != mx::array::Status::available || array.buffer().ptr() == nullptr) {
    return false;
  }
  // Another holder of the data is a view or a parent: the bytes past this
  // array may be its.
  if (array.data_shared_ptr().use_count() > 1 || array.offset() < 0) {
    return false;
  }
  const uint64_t stop =
      (uint64_t)array.offset() + (uint64_t)array.data_size() * (uint64_t)array.itemsize();
  const uint64_t size = (uint64_t)metal_buffer(array.buffer()).length;
  if (stop >= size) {
    return false;
  }
  *end = stop;
  *length = size;
  return true;
}

}  // namespace

uint64_t Engine::mark_tail(const mx::array& array, uint64_t seed) {
  uint64_t end = 0;
  uint64_t length = 0;
  if (!tail_range(array, &end, &length)) {
    return 0;
  }
  // Nothing may be writing the buffer while its tail is written from here:
  // MLX's queue first (the array is complete, but the queue may still hold
  // work that uses the buffer as working memory).
  wait_for_mlx(wait_floor_ns_);
  uint8_t* bytes = host_bytes(array.buffer());
  for (uint64_t at = end, index = 0; at < length; at += 8, ++index) {
    const uint64_t word = tail_word(seed, index);
    std::memcpy(bytes + at, &word, (size_t)std::min<uint64_t>(8, length - at));
  }
  return length - end;
}

bool Engine::tail_intact(const mx::array& array, uint64_t seed, uint64_t marked) {
  if (marked == 0 || array.buffer().ptr() == nullptr) {
    return false;
  }
  const uint64_t end =
      (uint64_t)array.offset() + (uint64_t)array.data_size() * (uint64_t)array.itemsize();
  const uint64_t length = (uint64_t)metal_buffer(array.buffer()).length;
  if (end + marked != length) {
    return false;
  }
  const uint8_t* bytes = host_bytes(array.buffer());
  for (uint64_t at = end, index = 0; at < length; at += 8, ++index) {
    const uint64_t word = tail_word(seed, index);
    if (std::memcmp(bytes + at, &word, (size_t)std::min<uint64_t>(8, length - at)) != 0) {
      return false;
    }
  }
  return true;
}

bool Engine::relax_input(Program& program, int index) {
  std::lock_guard lock(mutex_);
  if (index < 0 || (size_t)index >= program.inputs.size()) {
    return false;
  }
  const ArraySpec& spec = program.inputs[(size_t)index];
  const int b = spec.buffer;
  if (b < 0 || program.members[(size_t)b].size() != 1 || spec.offset < 0) {
    return false;
  }
  const uint64_t itemsize = (uint64_t)spec.dtype.size();
  const uint64_t end = (uint64_t)spec.offset + spec.data_size * itemsize;
  if (end >= program.required[(size_t)b]) {
    return end == program.required[(size_t)b];
  }
  // A launch bound past the array's end works in room that is not the
  // array's: that program keeps the recorded length.
  for (const ExecStep& step : program.steps) {
    for (uint32_t k = 0; k < step.bind_len; ++k) {
      const ExecBind& bind = program.binds[step.bind_pos + k];
      if ((int)bind.buffer == b && bind.offset >= end) {
        return false;
      }
    }
  }
  program.required[(size_t)b] = end;
  return true;
}

void Engine::synchronize() {
  std::lock_guard lock(mutex_);
  @autoreleasepool {
    id<MTLCommandBuffer> buffer = [queue_ commandBuffer];
    commit_and_wait(buffer, wait_floor_ns_);
  }
}

}  // namespace mtplx_engine
