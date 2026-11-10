// Sealing a program and replaying it.

#import "executor.h"

#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <atomic>
#include <dlfcn.h>
#include <pthread.h>
#include <map>
#include <thread>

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
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
}
- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
}
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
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

namespace {

inline uint64_t now_ns() {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

inline uint64_t thread_cpu_ns() {
  return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
}

inline id<MTLBuffer> metal_buffer(const mx::allocator::Buffer& buffer) {
  return (__bridge id<MTLBuffer>)const_cast<void*>(buffer.ptr());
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
typedef void (*SetBufferOffsetFn)(id, SEL, NSUInteger, NSUInteger);
typedef void (*SetBytesFn)(id, SEL, const void*, NSUInteger, NSUInteger);
typedef void (*SetTgMemoryFn)(id, SEL, NSUInteger, NSUInteger);
typedef void (*DispatchFn)(id, SEL, MTLSize, MTLSize);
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

// ------------------------------------------------------------------ Program

Program::~Program() {
  for (auto& buffer : owned) {
    if (buffer.ptr() != nullptr) {
      mx::allocator::free(buffer);
    }
  }
}

// ------------------------------------------------------------------- Engine

Engine::Engine() = default;

Engine::~Engine() {
  for (auto& slot : pool_) {
    if (slot.buffer.ptr() != nullptr) {
      mx::allocator::free(slot.buffer);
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
    return found->second;
  }
  int slot = (int)pins_.size();
  pins_.push_back(array);
  pin_by_buffer_.emplace(key, slot);
  return slot;
}

int Engine::pin_slot_for(const void* buffer) const {
  auto found = pin_by_buffer_.find(buffer);
  return found == pin_by_buffer_.end() ? -1 : found->second;
}

uint64_t Engine::pool_bytes() const {
  uint64_t total = 0;
  for (const auto& slot : pool_) {
    total += slot.length;
  }
  return total;
}

void Engine::count_refusal(const std::string& reason) {
  refusals_[reason] += 1;
}

std::shared_ptr<Program> Engine::seal(ProgramSpec&& spec, std::string* error) {
  std::lock_guard lock(mutex_);
  auto program = std::make_shared<Program>();
  program->engine = this;
  program->name = std::move(spec.name);
  program->buffers = std::move(spec.buffers);
  program->inputs = std::move(spec.inputs);
  program->outputs = std::move(spec.outputs);

  const size_t n_buffers = program->buffers.size();
  program->table.assign(n_buffers, nil);
  program->delta.assign(n_buffers, 0);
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
          program->output_buffers.push_back((int)b);
          break;
        case Role::Pinned: {
          if (buffer.index < 0 || (size_t)buffer.index >= pins_.size()) {
            *error = "pin_slot_unknown";
            return nullptr;
          }
          const mx::array& pinned = pins_[(size_t)buffer.index];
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
          std::memcpy(metal.contents, buffer.data.data(), buffer.data.size());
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
    bool grew = false;
    for (size_t k = 0; k < temps.size(); ++k) {
      if (k >= pool_.size()) {
        pool_.emplace_back();
      }
      PoolSlot& slot = pool_[k];
      if (slot.length < temps[k].first) {
        if (slot.buffer.ptr() != nullptr) {
          mx::allocator::free(slot.buffer);
          slot.buffer = mx::allocator::Buffer{nullptr};
          slot.length = 0;
        }
        slot.buffer = mx::allocator::malloc(temps[k].first);
        if (slot.buffer.ptr() == nullptr) {
          *error = "allocation_failed";
          return nullptr;
        }
        slot.length = metal_buffer(slot.buffer).length;
        grew = true;
      }
      program->temp_slot[(size_t)temps[k].second] = (int)k;
      program->temp_bytes += temps[k].first;
    }
    if (grew) {
      pool_generation_ += 1;
    }
  } catch (const std::exception& failure) {
    *error = std::string("allocation_failed: ") + failure.what();
    return nullptr;
  }

  // Flatten the steps.
  // Equal inline bytes are stored once and share an id.
  std::map<std::string, std::pair<uint32_t, uint32_t>> interned;
  program->steps.reserve(spec.steps.size());
  for (const StepSpec& step : spec.steps) {
    KernelInfo* kernel = kernel_by_id(step.kernel);
    if (kernel == nullptr || kernel->pso == nil) {
      *error = "unknown_kernel";
      return nullptr;
    }
    ExecStep exec;
    exec.pso = kernel->pso;
    exec.kernel = step.kernel;
    exec.threads = step.threads ? 1 : 0;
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
      std::memcpy(metal.contents, program->bytes.data(), program->bytes.size());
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
      for (const auto& [slot, buffer, offset, can_write] : step.bindings) {
        (void)slot;
        (void)offset;
        const size_t b = (size_t)buffer;
        if (epoch_w[b] || (can_write && epoch_r[b])) {
          need = true;
        }
        if (pend_w[b] && std::find(named.begin(), named.end(), (uint32_t)b) == named.end()) {
          named.push_back((uint32_t)b);
        }
        if (can_write && pend_r[b] && !pend_w[b]) {
          write_after_read = true;
        }
      }
      if (need) {
        exec.barrier_min = 1;
        program->barriers_min += 1;
        for (uint32_t b : touched) {
          epoch_w[b] = 0;
          epoch_r[b] = 0;
        }
        touched.clear();
      }
      if (write_after_read) {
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
      for (const auto& [slot, buffer, offset, can_write] : step.bindings) {
        (void)slot;
        (void)offset;
        const size_t b = (size_t)buffer;
        if (can_write) {
          epoch_w[b] = 1;
          pend_w[b] = 1;
        } else {
          epoch_r[b] = 1;
          pend_r[b] = 1;
        }
        touched.push_back((uint32_t)b);
      }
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
    bool drain) {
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
    if (drain && !array.is_available()) {
      try {
        const_cast<mx::array&>(array).wait();
      } catch (const std::exception&) {
        return "input_failed";
      }
    }
    if (array.dtype().val() != spec.dtype.val()) {
      return "input_dtype";
    }
    if (array.shape() != spec.shape) {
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
      const int64_t recorded = (int64_t)program.buffers[(size_t)b].nbytes;
      const int64_t length = (int64_t)metal_buffer(first.buffer()).length;
      if (shift < 0 || recorded + shift > length) {
        return "input_buffer_small";
      }
      // That is also only safe when the caller's array is the last holder of
      // its data: the same test MLX applies before it reuses an input's
      // buffer for an output.
      if (members.size() != 1) {
        return "state_shared";
      }
      if (!first.is_donatable()) {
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
      }
    }
  }
  // Two recorded buffers must not have become one.
  const size_t n = program.input_buffers.size();
  if (n > 1) {
    static thread_local std::vector<const void*> seen;
    seen.clear();
    for (int b : program.input_buffers) {
      seen.push_back(inputs[(size_t)program.members[(size_t)b][0]]->buffer().ptr());
    }
    std::sort(seen.begin(), seen.end());
    for (size_t k = 1; k < seen.size(); ++k) {
      if (seen[k] == seen[k - 1]) {
        return "input_alias";
      }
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
  static const SEL sel_offset = @selector(setBufferOffset:atIndex:);
  static const SEL sel_bytes = @selector(setBytes:length:atIndex:);
  static const SEL sel_tg = @selector(setThreadgroupMemoryLength:atIndex:);
  static const SEL sel_groups = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
  static const SEL sel_threads = @selector(dispatchThreads:threadsPerThreadgroup:);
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
        __unsafe_unretained id<MTLResource> named[kMaxSlots];
        const uint16_t count = step.res_len < kMaxSlots ? step.res_len : (uint16_t)kMaxSlots;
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
        set_offset(encoder, sel_offset, offset, slot);
      } else {
        set_buffer(encoder, sel_buffer, buffer, offset, slot);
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
          set_offset(encoder, sel_offset, inl->pos, slot);
        } else {
          set_buffer(encoder, sel_buffer, constants, inl->pos, slot);
          bound[slot] = constants;
          bound_inline[slot] = 0;
        }
        bound_offset[slot] = inl->pos;
        ++sent;
      }
    } else {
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
    if (step.threads) {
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

void Engine::encode_passes(
    Program& program,
    id<MTLCommandBuffer> buffer,
    size_t first,
    size_t last,
    const RunOptions& options,
    size_t* fence_index,
    RunStats* stats) {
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
    id<MTLComputeCommandEncoder> encoder = [buffer
        computeCommandEncoderWithDispatchType:serial ? MTLDispatchTypeSerial
                                                     : MTLDispatchTypeConcurrent];
    // Metal does not order two passes over buffers it does not track, in one
    // command buffer or across two, so every pass after the first of a run
    // waits on the fence of the pass before it.  MLX does the same.
    const bool chained = end < last || *fence_index > 0 || options.split > 0;
    if (chained) {
      if (*fence_index >= fences_.size()) {
        fences_.push_back([device_ newFence]);
      }
      if (*fence_index > 0) {
        [encoder waitForFence:fences_[*fence_index - 1]];
      }
    }
    {
      AllocScope encode_allocations;
      encode(program, encoder, s, end, options, stats);
      stats->mallocs_encode += encode_allocations.stop();
    }
    if (chained) {
      [encoder updateFence:fences_[*fence_index]];
      *fence_index += 1;
    }
    [encoder endEncoding];
    stats->passes += 1;
    s = end;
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

  if (stuck_ && !recovered()) {
    count_refusal("engine_stuck");
    return "engine_stuck";
  }
  // MLX's queue and ours are not ordered against each other, and a buffer an
  // input views can still be written by MLX work that carries another
  // array's event.  So everything MLX has committed must have run before our
  // launches read anything.
  if (!options.skip_drain && !wait_for_mlx(wait_floor_ns_)) {
    count_refusal("mlx_busy");
    return "mlx_busy";
  }
  std::string reason = can_run(program, inputs, true, !options.skip_drain);
  if (!reason.empty()) {
    count_refusal(reason);
    return reason;
  }
  const uint64_t bound = wait_bound(program);
  id<MTLCommandBuffer> timed_out = nil;

  // Hold every input for the length of the run.  This is taken after the
  // sole-holder test above, which must see only the caller's references.
  held_.clear();
  for (const mx::array* array : inputs) {
    held_.push_back(*array);
  }

  std::string failure;
  fresh_.clear();
  try {
    for (int b : program.input_buffers) {
      const int member = program.members[(size_t)b][0];
      const mx::array& array = held_[(size_t)member];
      program.table[(size_t)b] = metal_buffer(array.buffer());
      program.delta[(size_t)b] = array.offset() - program.inputs[(size_t)member].offset;
    }
    for (int b : program.output_buffers) {
      mx::allocator::Buffer made = mx::allocator::malloc(program.buffers[(size_t)b].nbytes);
      fresh_.push_back(made);
      program.table[(size_t)b] = metal_buffer(made);
    }
    if (program.pool_generation != pool_generation_) {
      for (size_t b = 0; b < program.temp_slot.size(); ++b) {
        if (program.temp_slot[b] >= 0) {
          program.table[b] = metal_buffer(pool_[(size_t)program.temp_slot[b]].buffer);
        }
      }
      program.pool_generation = pool_generation_;
    }
    if (options.fill >= 0) {
      for (size_t b = 0; b < program.temp_slot.size(); ++b) {
        if (program.temp_slot[b] >= 0) {
          std::memset(program.table[b].contents, options.fill, program.table[b].length);
        }
      }
      for (int b : program.output_buffers) {
        std::memset(
            program.table[(size_t)b].contents, options.fill, program.table[(size_t)b].length);
      }
    }
    for (int b : program.seed_buffers) {
      const BufferSpec& seed = program.buffers[(size_t)b];
      std::memcpy(program.table[(size_t)b].contents, seed.data.data(), seed.data.size());
    }
  } catch (const std::exception& error) {
    failure = std::string("failed:prepare: ") + error.what();
  }
  stats.prepare_ns = now_ns() - wall_start;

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
        const size_t chunk = options.split > 0 ? (size_t)options.split : n_steps;
        const uint64_t encode_start = now_ns();
        NSMutableArray<id<MTLCommandBuffer>>* all =
            options.split > 0 ? [NSMutableArray array] : nil;
        id<MTLCommandBuffer> last_buffer = nil;
        id<MTLCommandBuffer> first_buffer = nil;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        for (size_t s = 0; s < n_steps; s += chunk) {
          const size_t end = std::min(n_steps, s + chunk);
          id<MTLCommandBuffer> buffer = [queue_ commandBufferWithUnretainedReferences];
          encode_passes(program, buffer, s, end, options, &fence_index, &stats);
          if (end == n_steps) {
            [buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
              dispatch_semaphore_signal(done);
            }];
          }
          [buffer commit];
          stats.command_buffers += 1;
          [all addObject:buffer];
          if (first_buffer == nil) {
            first_buffer = buffer;
          }
          last_buffer = buffer;
        }
        const uint64_t committed_at = now_ns();
        stats.encode_ns = committed_at - encode_start;
        // The thread sleeps here until the GPU is done: no polling.  The wait
        // is bounded: a launch that never ends must not hold the caller.
        const bool completed =
            dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)bound)) == 0;
        stats.wait_ns = now_ns() - committed_at;
        if (!completed) {
          timed_out = last_buffer;
          failure = "failed:timeout: no completion within " +
              std::to_string(bound / 1'000'000ull) + " ms";
        }
        id<MTLCommandBuffer> bad = nil;
        if (last_buffer.status != MTLCommandBufferStatusCompleted) {
          bad = last_buffer;
        }
        for (id<MTLCommandBuffer> buffer in all) {
          if (buffer.status != MTLCommandBufferStatusCompleted) {
            bad = buffer;
            break;
          }
        }
        if (!completed) {
          // Reported above; nothing of this run may be read.
        } else if (bad != nil) {
          failure = std::string("failed:command_buffer: ") +
              (bad.error.localizedDescription.UTF8String ?: "unknown");
        } else {
          stats.gpu_ns =
              (uint64_t)((last_buffer.GPUEndTime - first_buffer.GPUStartTime) * 1e9);
        }
      }
    }
  }

  const uint64_t outputs_start = now_ns();
  if (failure.empty()) {
    try {
      const size_t base = outputs->size();
      size_t next_fresh = 0;
      static thread_local std::vector<int> first_on;
      static thread_local std::vector<int> fresh_of;
      first_on.assign(program.buffers.size(), -1);
      fresh_of.assign(program.buffers.size(), -1);
      for (int b : program.output_buffers) {
        fresh_of[(size_t)b] = (int)next_fresh++;
      }
      for (size_t j = 0; j < program.outputs.size(); ++j) {
        const ArraySpec& spec = program.outputs[j];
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
        } else if (first_on[(size_t)spec.buffer] < 0) {
          const int which = fresh_of[(size_t)spec.buffer];
          out.set_data(
              fresh_[(size_t)which],
              spec.data_size,
              spec.strides,
              unpack_flags(spec.flags),
              spec.offset,
              mx::allocator::free);
          fresh_[(size_t)which] = mx::allocator::Buffer{nullptr};
          first_on[(size_t)spec.buffer] = (int)j;
        } else {
          const mx::array& owner = (*outputs)[base + (size_t)first_on[(size_t)spec.buffer]];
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
      failure = std::string("failed:outputs: ") + error.what();
    }
  }
  if (timed_out != nil) {
    // The GPU may still be writing this run's buffers: nothing is freed or
    // reused until the command buffer has left it.
    abandon(timed_out);
  }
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

  const uint64_t end = now_ns();
  stats.outputs_ns = end - outputs_start;
  stats.wall_ns = end - wall_start;
  stats.cpu_ns = thread_cpu_ns() - cpu_start;
  stats.mallocs_total = all_allocations.stop();
  last_ = stats;
  if (failure == "null_run") {
    return "";  // measured, nothing ran: no outputs, no totals
  }
  if (failure.empty()) {
    runs_ += 1;
    program.runs += 1;
    if (stats.gpu_ns > 0 && (program.best_gpu_ns == 0 || stats.gpu_ns < program.best_gpu_ns)) {
      program.best_gpu_ns = stats.gpu_ns;
    }
    program.settle_was_futile = false;
    total_.launches += stats.launches;
    total_.command_buffers += stats.command_buffers;
    total_.encode_ns += stats.encode_ns;
    total_.gpu_ns += stats.gpu_ns;
    total_.wall_ns += stats.wall_ns;
    total_.cpu_ns += stats.cpu_ns;
    total_.wait_ns += stats.wait_ns;
    total_.prepare_ns += stats.prepare_ns;
    total_.outputs_ns += stats.outputs_ns;
    total_.binds += stats.binds;
    total_.binds_skipped += stats.binds_skipped;
  } else {
    count_refusal("failed");
  }
  return failure;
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
  peek.bytes = (const uint8_t*)buffer.contents;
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

uint64_t Engine::wait_bound(const Program& program) const {
  return std::max(wait_floor_ns_, 50 * program.best_gpu_ns);
}

void Engine::abandon(id<MTLCommandBuffer> buffer) {
  stuck_ = true;
  stuck_buffer_ = buffer;
  for (auto& array : held_) {
    parked_held_.push_back(std::move(array));
  }
  held_.clear();
  for (auto& made : fresh_) {
    if (made.ptr() != nullptr) {
      parked_fresh_.push_back(made);
      made = mx::allocator::Buffer{nullptr};
    }
  }
  count_refusal("timeout");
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
  stuck_buffer_ = nil;
  stuck_ = false;
  return true;
}

bool Engine::stuck() {
  std::lock_guard lock(mutex_);
  return stuck_ && !recovered();
}

mx::array Engine::clone_layout(const mx::array& source) {
  wait_for_mlx(wait_floor_ns_);
  if (!source.is_available()) {
    const_cast<mx::array&>(source).wait();
  }
  id<MTLBuffer> from = metal_buffer(source.buffer());
  const size_t length = (size_t)from.length;
  mx::allocator::Buffer made = mx::allocator::malloc(length);
  std::memcpy(metal_buffer(made).contents, from.contents, length);
  mx::array out(source.shape(), source.dtype(), nullptr, {});
  out.set_data(
      made, source.data_size(), source.strides(), source.flags(), source.offset(),
      mx::allocator::free);
  out.set_status(mx::array::Status::available);
  return out;
}

void Engine::synchronize() {
  std::lock_guard lock(mutex_);
  @autoreleasepool {
    id<MTLCommandBuffer> buffer = [queue_ commandBuffer];
    commit_and_wait(buffer, wait_floor_ns_);
  }
}

}  // namespace mtplx_engine
