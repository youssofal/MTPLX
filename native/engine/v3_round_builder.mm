// MTPLX v3 Direct Pure-Metal C++/ObjC++ Round Builder & Ordered 2-CB Overlap implementation.

#import "v3_round_builder.h"

#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <cstring>
#include <ctime>

#include "mlx/allocator.h"

namespace mtplx_engine {

namespace {

inline uint64_t now_ns() {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

__attribute__((always_inline)) inline id<MTLBuffer> metal_buffer_of(const mx::array& arr) {
  return (__bridge id<MTLBuffer>)const_cast<void*>(arr.buffer().ptr());
}

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
  return b == 0u ? 0u : (a + b - 1u) / b;
}

// Built-in pure-Metal per-row grammar logit mask shader (zero Python in loop).
static constexpr const char* kGrammarMaskMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct MtplxGrammarMaskDesc {
  uint32_t width;
  uint32_t vocab_size;
  uint32_t vocab_words;
  uint32_t mask_stride_words;
  uint32_t dtype_code;  // 0: BF16 uint16_t, 1: FP16 half, 2: FP32 float
  uint32_t _pad0;
};

kernel void mtplx_v3_apply_grammar_mask(
    device float* logits_f32 [[buffer(0)]],
    device uint16_t* logits_16 [[buffer(1)]],
    const device uint32_t* mask_bits [[buffer(2)]],
    constant MtplxGrammarMaskDesc& desc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint32_t tok = gid.x;
  const uint32_t row = gid.y;
  if (row >= desc.width || tok >= desc.vocab_size) {
    return;
  }
  const uint32_t word_idx = tok >> 5;
  const uint32_t bit = tok & 31u;
  bool allowed = true;
  if (word_idx < desc.vocab_words) {
    const uint32_t w =
        mask_bits[uint64_t(row) * uint64_t(desc.mask_stride_words) + uint64_t(word_idx)];
    allowed = ((w >> bit) & 1u) != 0u;
  }
  if (!allowed) {
    const uint64_t idx = uint64_t(row) * uint64_t(desc.vocab_size) + uint64_t(tok);
    if (desc.dtype_code == 2u) {
      logits_f32[idx] = -INFINITY;
    } else if (desc.dtype_code == 1u) {
      logits_16[idx] = as_type<uint16_t>(half(-INFINITY));
    } else {
      // IEEE-754 BF16 -INFINITY bit pattern.
      logits_16[idx] = 0xFF80u;
    }
  }
}
)METAL";

struct MtplxGrammarMaskDescHost {
  uint32_t width = 0;
  uint32_t vocab_size = 0;
  uint32_t vocab_words = 0;
  uint32_t mask_stride_words = 0;
  uint32_t dtype_code = 2;
  uint32_t _pad0 = 0;
};
static_assert(sizeof(MtplxGrammarMaskDescHost) == 24);

// Built-in pure-Metal explicit tree/chain KV pair commit shader.
// Consumes DecisionCommitABI::path_row_indices[32] (NEVER a bare scalar kept count).
// Supports contiguous KV banks, sliding-window rings, and paged KV via page_map.
static constexpr const char* kKvTreeCommitMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct MtplxKvTreeCommitDesc {
  uint32_t batch_size;
  uint32_t num_kv_heads;
  uint32_t capacity;
  uint32_t width;
  uint32_t head_dim;
  uint32_t page_size_tokens;
  uint32_t max_pages;
  uint32_t elem_bytes;     // 2 (FP16/BF16) or 4 (FP32)
  uint32_t is_ring;
  uint32_t has_page_map;
  uint32_t max_path_rows;  // 32
  uint32_t _pad0;
};

kernel void mtplx_v3_commit_kv_tree_path(
    device uint16_t* keys_16 [[buffer(0)]],
    device uint16_t* values_16 [[buffer(1)]],
    const device uint16_t* new_k_16 [[buffer(2)]],
    const device uint16_t* new_v_16 [[buffer(3)]],
    const device int16_t* path_row_indices [[buffer(4)]],
    const device uint32_t* path_lens [[buffer(5)]],
    const device uint32_t* base_offsets [[buffer(6)]],
    const device int32_t* page_map [[buffer(7)]],
    constant MtplxKvTreeCommitDesc& desc [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint32_t row_u16 = desc.head_dim * (desc.elem_bytes >> 1);
  const uint32_t total_bh = desc.batch_size * desc.num_kv_heads;
  if (gid.x >= row_u16 || gid.y >= desc.max_path_rows || gid.z >= total_bh) {
    return;
  }
  const uint32_t b = gid.z / desc.num_kv_heads;
  const uint32_t h = gid.z - b * desc.num_kv_heads;
  const uint32_t plen = path_lens[b];
  if (gid.y >= plen) {
    return;
  }
  const int16_t src_row_s =
      path_row_indices[uint64_t(b) * uint64_t(desc.max_path_rows) + uint64_t(gid.y)];
  if (src_row_s < 0 || uint32_t(src_row_s) >= desc.width) {
    return;
  }
  const uint32_t src_row = uint32_t(src_row_s);
  uint32_t logical_dst = base_offsets[b] + gid.y;
  if (desc.is_ring != 0u) {
    if (desc.capacity == 0u) {
      return;
    }
    logical_dst = logical_dst % desc.capacity;
  } else if (logical_dst >= desc.capacity) {
    return;
  }
  uint32_t phys_dst = logical_dst;
  if (desc.has_page_map != 0u && desc.page_size_tokens > 0u) {
    const uint32_t logical_page = logical_dst / desc.page_size_tokens;
    const uint32_t page_off = logical_dst - logical_page * desc.page_size_tokens;
    if (logical_page >= desc.max_pages) {
      return;
    }
    const int32_t phys_page =
        page_map[uint64_t(b) * uint64_t(desc.max_pages) + uint64_t(logical_page)];
    if (phys_page < 0) {
      return;
    }
    phys_dst = uint32_t(phys_page) * desc.page_size_tokens + page_off;
    if (phys_dst >= desc.capacity) {
      return;
    }
  }
  const uint64_t bh_idx = uint64_t(b) * uint64_t(desc.num_kv_heads) + uint64_t(h);
  const uint64_t src_off = (bh_idx * uint64_t(desc.width) + uint64_t(src_row)) * uint64_t(row_u16) +
      uint64_t(gid.x);
  const uint64_t dst_off = (bh_idx * uint64_t(desc.capacity) + uint64_t(phys_dst)) *
          uint64_t(row_u16) +
      uint64_t(gid.x);
  keys_16[dst_off] = new_k_16[src_off];
  values_16[dst_off] = new_v_16[src_off];
}
)METAL";

struct MtplxKvTreeCommitDescHost {
  uint32_t batch_size = 1;
  uint32_t num_kv_heads = 0;
  uint32_t capacity = 0;
  uint32_t width = 0;
  uint32_t head_dim = 0;
  uint32_t page_size_tokens = 0;
  uint32_t max_pages = 0;
  uint32_t elem_bytes = 2;
  uint32_t is_ring = 0;
  uint32_t has_page_map = 0;
  uint32_t max_path_rows = mtplx::v3_abi::kMaxPathRows;
  uint32_t _pad0 = 0;
};
static_assert(sizeof(MtplxKvTreeCommitDescHost) == 48);

// Tiny GPU marker & copy kernels used by run_cross_queue_order_probe().
static constexpr const char* kProbeMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void mtplx_v3_probe_write_u32(
    device uint32_t* dst [[buffer(0)]],
    constant uint32_t& value [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid == 0u) {
    dst[0] = value;
  }
}

kernel void mtplx_v3_probe_copy_u32(
    const device uint32_t* src [[buffer(0)]],
    device uint32_t* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid == 0u) {
    dst[0] = src[0];
  }
}
)METAL";

typedef void (*SetPipelineFn)(id, SEL, id<MTLComputePipelineState>);
typedef void (*SetBufferFn)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger);
typedef void (*SetBytesFn)(id, SEL, const void*, NSUInteger, NSUInteger);
typedef void (*SetTgMemoryFn)(id, SEL, NSUInteger, NSUInteger);
typedef void (*DispatchFn)(id, SEL, MTLSize, MTLSize);
typedef void (*DispatchIndirectFn)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize);
typedef void (*BarrierScopeFn)(id, SEL, MTLBarrierScope);

}  // namespace

void V3RoundBuilder::FlightSlot::release_resources_locked() {
  @autoreleasepool {
    owned_arrays.clear();
    owned_buffers.clear();
    owned_inline_blobs.clear();
    cb0 = nil;
    cb1 = nil;
    done = nil;
    active = false;
    quarantined = false;
  }
}

V3RoundBuilder::V3RoundBuilder(
    std::shared_ptr<V3MetalRegistry> registry,
    const mtplx::v3_abi::ExecutionProfileABI& profile)
    : registry_(std::move(registry)), profile_(profile) {
  std::memset(&receipt_, 0, sizeof(receipt_));
  receipt_.abi_version = mtplx::v3_abi::kAbiVersion;
  receipt_.engine_api_version = mtplx::v3_abi::kNativeApiVersion;
  receipt_.engine_version_major = 0;
  receipt_.engine_version_minor = 7;
  receipt_.engine_version_patch = 0;
  receipt_.compute_mode = profile_.compute_mode;
  std::memcpy(receipt_.profile_digest, profile_.profile_digest, mtplx::v3_abi::kProfileDigestBytes);
}

V3RoundBuilder::~V3RoundBuilder() {
  close();
}

std::string V3RoundBuilder::init() {
  std::lock_guard lock(mutex_);
  if (queue_ != nil) {
    return "";
  }
  if (!registry_) {
    return "missing_metal_registry";
  }
  if (!registry_->initialized()) {
    std::string err = registry_->init(nil);
    if (!err.empty()) {
      return err;
    }
  }
  @autoreleasepool {
    device_ = registry_->device();
    if (device_ == nil) {
      return "no_metal_device";
    }
    // Ensure recorder hooks are installed so wait_for_mlx / encode_wait_for_mlx
    // track MLX command buffers accurately.
    std::string hook_err = install_hooks(device_);
    if (!hook_err.empty()) {
      return hook_err;
    }
    queue_ = [device_ newCommandQueue];
    if (queue_ == nil) {
      return "no_command_queue";
    }
    queue_.label = @"mtplx.v3.round_owner";
    register_own_queue((__bridge void*)queue_);
    gpu_order_event_ = [device_ newEvent];
    shared_event_ = [device_ newSharedEvent];
    if (gpu_order_event_ == nil || shared_event_ == nil) {
      unregister_own_queue((__bridge void*)queue_);
      queue_ = nil;
      gpu_order_event_ = nil;
      shared_event_ = nil;
      return "no_metal_event";
    }
    receipt_.engine_active = 1;
    receipt_.chip_tier = static_cast<uint8_t>(registry_->capabilities().chip_tier);
    refresh_receipt_locked();
  }
  return "";
}

void V3RoundBuilder::close() {
  std::lock_guard lock(mutex_);
  @autoreleasepool {
    // Wait for any active flights in the ring before dropping buffers or queue.
    for (size_t i = 0; i < kRingSize; ++i) {
      FlightSlot& slot = ring_[i];
      if (slot.active && slot.done != nil) {
        dispatch_semaphore_wait(slot.done, dispatch_time(DISPATCH_TIME_NOW, 2'000'000'000LL));
      }
      std::lock_guard slock(slot.mutex);
      slot.release_resources_locked();
    }
    if (queue_ != nil) {
      unregister_own_queue((__bridge void*)queue_);
      queue_ = nil;
    }
    gpu_order_event_ = nil;
    shared_event_ = nil;
    device_ = nil;
    receipt_.engine_active = 0;
  }
}

void V3RoundBuilder::set_profile(const mtplx::v3_abi::ExecutionProfileABI& profile) {
  std::lock_guard lock(mutex_);
  profile_ = profile;
  receipt_.compute_mode = profile_.compute_mode;
  std::memcpy(receipt_.profile_digest, profile_.profile_digest, mtplx::v3_abi::kProfileDigestBytes);
}

void V3RoundBuilder::set_grammar_callback(V3GrammarMaskCallback fn, void* user_ctx) {
  std::lock_guard lock(mutex_);
  grammar_cb_ = fn;
  grammar_ctx_ = user_ctx;
}

bool V3RoundBuilder::builtin_grammar_mask_fn(
    const mtplx::v3_abi::RoundSlotInputABI*,
    uint32_t row_index,
    uint32_t* mask_words_out,
    uint32_t vocab_words,
    void* user_ctx) {
  const auto* state = static_cast<const BuiltinGrammarState*>(user_ctx);
  if (state == nullptr || mask_words_out == nullptr || vocab_words == 0u) {
    return false;
  }
  if (row_index >= state->row_masks.size()) {
    std::memset(mask_words_out, 0xFF, (size_t)vocab_words * sizeof(uint32_t));
    return true;
  }
  const auto& words = state->row_masks[row_index];
  const size_t n_copy = std::min<size_t>(words.size(), vocab_words);
  if (n_copy > 0) {
    std::memcpy(mask_words_out, words.data(), n_copy * sizeof(uint32_t));
  }
  if (n_copy < vocab_words) {
    std::memset(mask_words_out + n_copy, 0xFF, (vocab_words - n_copy) * sizeof(uint32_t));
  }
  return true;
}

void V3RoundBuilder::set_grammar_row_masks(std::vector<std::vector<uint32_t>> row_masks) {
  std::lock_guard lock(mutex_);
  builtin_grammar_.row_masks = std::move(row_masks);
  grammar_cb_ = &V3RoundBuilder::builtin_grammar_mask_fn;
  grammar_ctx_ = &builtin_grammar_;
}

void V3RoundBuilder::clear_grammar_callback() {
  std::lock_guard lock(mutex_);
  grammar_cb_ = nullptr;
  grammar_ctx_ = nullptr;
  builtin_grammar_.row_masks.clear();
}

std::string V3RoundBuilder::warm_builtin_kernels(const std::string& model_id) {
  if (!registry_) {
    return "missing_metal_registry";
  }
  if (!registry_->initialized()) {
    std::string err = registry_->init(device_);
    if (!err.empty()) {
      return err;
    }
  }
  V3CompileSpec gspec;
  gspec.function_name = "mtplx_v3_apply_grammar_mask";
  gspec.model_id = model_id;
  V3PipelineHandle ghandle;
  std::string err = registry_->compile_source(
      "builtin_grammar_mask.metal", kGrammarMaskMetalSource, gspec, &ghandle);
  if (!err.empty()) {
    return err;
  }

  V3CompileSpec kvspec;
  kvspec.function_name = "mtplx_v3_commit_kv_tree_path";
  kvspec.model_id = model_id;
  V3PipelineHandle kvhandle;
  err = registry_->compile_source(
      "builtin_kv_tree_commit.metal", kKvTreeCommitMetalSource, kvspec, &kvhandle);
  if (!err.empty()) {
    return err;
  }

  std::lock_guard lock(mutex_);
  grammar_mask_pso_key_ = ghandle.cache_key;
  kv_tree_commit_pso_key_ = kvhandle.cache_key;
  refresh_receipt_locked();
  return "";
}

std::string V3RoundBuilder::encode_steps_into_cb(
    id<MTLCommandBuffer> cb,
    const std::vector<V3DispatchStep>& steps,
    FlightSlot& slot,
    mtplx::v3_abi::DispatchFlightABI* flight_abi,
    uint32_t* dispatches_out) {
  if (steps.empty()) {
    return "";
  }
  static const SEL sel_pipeline = @selector(setComputePipelineState:);
  static const SEL sel_buffer = @selector(setBuffer:offset:atIndex:);
  static const SEL sel_bytes = @selector(setBytes:length:atIndex:);
  static const SEL sel_tg = @selector(setThreadgroupMemoryLength:atIndex:);
  static const SEL sel_groups = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
  static const SEL sel_threads = @selector(dispatchThreads:threadsPerThreadgroup:);
  static const SEL sel_indirect =
      @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:);
  static const SEL sel_barrier = @selector(memoryBarrierWithScope:);

  id<MTLComputeCommandEncoder> encoder =
      [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  if (encoder == nil) {
    return "failed_create_compute_encoder";
  }

  const EncoderImps& known = original_encoder_imps();
  Class cls = object_getClass(encoder);
  const bool direct = (cls == known.cls && known.cls != Nil);
  auto set_pipeline = (SetPipelineFn)(
      direct ? known.set_pipeline : class_getMethodImplementation(cls, sel_pipeline));
  auto set_buffer =
      (SetBufferFn)(direct ? known.set_buffer : class_getMethodImplementation(cls, sel_buffer));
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

  id<MTLComputePipelineState> last_pso = nil;
  for (size_t s = 0; s < steps.size(); ++s) {
    const V3DispatchStep& step = steps[s];
    id<MTLComputePipelineState> pso = step.pso;
    if (pso == nil && !step.pso_key.empty()) {
      V3PipelineHandle h;
      if (!registry_->get_pipeline(step.pso_key, &h) || h.pso == nil) {
        [encoder endEncoding];
        return "unknown_pipeline_key: " + step.pso_key;
      }
      pso = h.pso;
    }
    if (pso == nil) {
      [encoder endEncoding];
      return "null_pipeline_state";
    }
    if (s > 0 && step.barrier_before) {
      barrier(encoder, sel_barrier, MTLBarrierScopeBuffers);
    }
    if (pso != last_pso) {
      set_pipeline(encoder, sel_pipeline, pso);
      last_pso = pso;
    }

    for (const V3BufferBinding& b : step.buffers) {
      if (b.index >= (uint32_t)kMaxSlots) {
        [encoder endEncoding];
        return "buffer_slot_out_of_range";
      }
      id<MTLBuffer> buf = nil;
      uint64_t off = b.offset;
      if (b.has_array) {
        if (b.array.status() == mx::array::Status::unscheduled) {
          [encoder endEncoding];
          return "input_array_not_evaluated";
        }
        if (!b.array.is_available() && external_in_flight_count() == 0) {
          const_cast<mx::array&>(b.array).wait();
        }
        if (b.array.buffer().ptr() == nullptr) {
          [encoder endEncoding];
          return "input_array_empty_buffer";
        }
        buf = metal_buffer_of(b.array);
        off = (uint64_t)((int64_t)b.array.offset() + (int64_t)b.offset);
        slot.owned_arrays.push_back(b.array);
      } else {
        buf = b.raw_buffer;
        if (buf != nil) {
          slot.owned_buffers.push_back(buf);
        }
      }
      if (buf == nil) {
        [encoder endEncoding];
        return "null_metal_buffer_binding";
      }
      set_buffer(encoder, sel_buffer, buf, (NSUInteger)off, (NSUInteger)b.index);
      if (flight_abi != nullptr) {
        flight_abi->extent_count += 1;
        if (b.access == mtplx::v3_abi::AccessKind::kRead) {
          flight_abi->read_extent_count += 1;
        } else if (b.access == mtplx::v3_abi::AccessKind::kWrite ||
                   b.access == mtplx::v3_abi::AccessKind::kReadWrite) {
          flight_abi->write_extent_count += 1;
        } else if (b.access == mtplx::v3_abi::AccessKind::kAlias) {
          flight_abi->alias_extent_count += 1;
        }
      }
    }

    for (const V3InlineBinding& inl : step.inlines) {
      if (inl.index >= (uint32_t)kMaxSlots) {
        [encoder endEncoding];
        return "inline_slot_out_of_range";
      }
      if (!inl.bytes.empty()) {
        set_bytes(encoder, sel_bytes, inl.bytes.data(), (NSUInteger)inl.bytes.size(), (NSUInteger)inl.index);
      }
    }

    for (const V3TgMemoryBinding& tg : step.tg_memory) {
      if (tg.index >= (uint32_t)kMaxSlots) {
        [encoder endEncoding];
        return "tg_slot_out_of_range";
      }
      set_tg(encoder, sel_tg, (NSUInteger)tg.length, (NSUInteger)tg.index);
      if (flight_abi != nullptr) {
        flight_abi->dynamic_tg_bytes += (uint32_t)tg.length;
      }
    }

    const MTLSize grid = MTLSizeMake((NSUInteger)step.grid[0], (NSUInteger)step.grid[1], (NSUInteger)step.grid[2]);
    const MTLSize group = MTLSizeMake((NSUInteger)step.group[0], (NSUInteger)step.group[1], (NSUInteger)step.group[2]);
    if (flight_abi != nullptr) {
      flight_abi->grid_size[0] = step.grid[0];
      flight_abi->grid_size[1] = step.grid[1];
      flight_abi->grid_size[2] = step.grid[2];
      flight_abi->threadgroup_size[0] = step.group[0];
      flight_abi->threadgroup_size[1] = step.group[1];
      flight_abi->threadgroup_size[2] = step.group[2];
    }

    if (step.indirect_buffer != nil) {
      slot.owned_buffers.push_back(step.indirect_buffer);
      if (flight_abi != nullptr) {
        flight_abi->is_indirect = 1;
      }
      if (dispatch_indirect != nullptr) {
        dispatch_indirect(
            encoder, sel_indirect, step.indirect_buffer, (NSUInteger)step.indirect_offset, group);
      } else {
        [encoder dispatchThreadgroupsWithIndirectBuffer:step.indirect_buffer
                                  indirectBufferOffset:(NSUInteger)step.indirect_offset
                                 threadsPerThreadgroup:group];
      }
    } else if (step.dispatch_threads) {
      dispatch_threads(encoder, sel_threads, grid, group);
    } else {
      dispatch_groups(encoder, sel_groups, grid, group);
    }
    if (dispatches_out != nullptr) {
      *dispatches_out += 1;
    }
  }

  [encoder endEncoding];
  return "";
}

std::string V3RoundBuilder::dispatch_single(
    const V3DispatchStep& step,
    uint64_t timeout_ns,
    V3RoundTiming* timing_out) {
  std::lock_guard lock(mutex_);
  if (queue_ == nil) {
    return "round_builder_not_initialized";
  }
  const uint64_t wall_start = now_ns();
  FlightSlot& slot = ring_[ring_cursor_];
  ring_cursor_ = (ring_cursor_ + 1) % kRingSize;

  if (slot.active && slot.done != nil) {
    if (dispatch_semaphore_wait(
            slot.done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns)) != 0) {
      return "previous_flight_timeout";
    }
  }

  @autoreleasepool {
    {
      std::lock_guard slock(slot.mutex);
      slot.release_resources_locked();
      slot.flight_id = ++next_flight_id_;
      slot.done = dispatch_semaphore_create(0);
    }

    id<MTLCommandBuffer> cb = [queue_ commandBufferWithUnretainedReferences];
    if (cb == nil) {
      return "failed_create_command_buffer";
    }
    if (!encode_wait_for_mlx(cb, timeout_ns)) {
      return "mlx_producer_timeout";
    }

    const uint64_t enc_start = now_ns();
    uint32_t dispatches = 0;
    std::vector<V3DispatchStep> one{step};
    std::string enc_err = encode_steps_into_cb(cb, one, slot, nullptr, &dispatches);
    if (!enc_err.empty()) {
      std::lock_guard slock(slot.mutex);
      slot.release_resources_locked();
      return enc_err;
    }

    const uint64_t epoch = ++next_epoch_;
    [cb encodeSignalEvent:gpu_order_event_ value:epoch];
    dispatch_semaphore_t done = slot.done;
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      dispatch_semaphore_signal(done);
    }];
    slot.cb0 = cb;
    slot.cb0_epoch = epoch;
    slot.active = true;
    const uint64_t enc_end = now_ns();
    [cb commit];

    const bool ok =
        dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns)) == 0;
    const uint64_t wall_end = now_ns();
    std::string result_err;
    if (!ok) {
      slot.quarantined = true;
      result_err = "dispatch_timeout";
    } else if (cb.status != MTLCommandBufferStatusCompleted) {
      result_err = std::string("command_buffer_error: ") +
          (cb.error != nil && cb.error.localizedDescription != nil
               ? cb.error.localizedDescription.UTF8String
               : "unknown");
    }

    if (timing_out != nullptr) {
      *timing_out = V3RoundTiming();
      timing_out->cb0_encode_ns = enc_end - enc_start;
      timing_out->wall_ns = wall_end - wall_start;
      timing_out->cb0_epoch = epoch;
      timing_out->dispatches_cb0 = dispatches;
      if (ok && cb.status == MTLCommandBufferStatusCompleted && cb.GPUEndTime >= cb.GPUStartTime) {
        timing_out->cb0_gpu_ns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
      }
    }

    if (ok) {
      receipt_.custom_metal_dispatches += dispatches;
      refresh_receipt_locked();
      std::lock_guard slock(slot.mutex);
      slot.release_resources_locked();
    }
    return result_err;
  }
}

V3RoundExecutionResult V3RoundBuilder::execute_two_cb_round(
    const mtplx::v3_abi::RoundSlotInputABI& slot_in,
    const mtplx::v3_abi::DecisionCommitABI& commit_in,
    const std::vector<V3DispatchStep>& cb0_steps,
    const std::vector<V3DispatchStep>& cb1_steps,
    const V3GrammarMaskSpec& grammar_spec,
    const V3KvTreeCommitSpec& kv_commit,
    const V3GdnTreeCommitSpec& gdn_commit,
    bool cancel_after_cb0,
    uint64_t timeout_ns) {
  V3RoundExecutionResult res;
  res.commit_abi = commit_in;
  res.commit_abi.abi_version = mtplx::v3_abi::kAbiVersion;

  std::lock_guard lock(mutex_);
  const uint64_t wall_start = now_ns();
  if (queue_ == nil) {
    res.error = "round_builder_not_initialized";
    res.status = mtplx::v3_abi::FlightStatus::kError;
    res.receipt_abi = receipt_;
    return res;
  }

  FlightSlot& fslot = ring_[ring_cursor_];
  ring_cursor_ = (ring_cursor_ + 1) % kRingSize;

  if (fslot.active && fslot.done != nil) {
    if (dispatch_semaphore_wait(
            fslot.done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns)) != 0) {
      res.error = "ring_slot_busy_timeout";
      res.status = mtplx::v3_abi::FlightStatus::kTimeout;
      res.receipt_abi = receipt_;
      return res;
    }
  }

  @autoreleasepool {
    {
      std::lock_guard slock(fslot.mutex);
      fslot.release_resources_locked();
      fslot.flight_id = ++next_flight_id_;
      fslot.done = dispatch_semaphore_create(0);
    }

    auto& fabi = res.flight_abi;
    std::memset(&fabi, 0, sizeof(fabi));
    fabi.abi_version = mtplx::v3_abi::kAbiVersion;
    fabi.flight_id = fslot.flight_id;
    fabi.chip_tier = static_cast<uint8_t>(registry_->capabilities().chip_tier);
    fabi.status = static_cast<uint8_t>(mtplx::v3_abi::FlightStatus::kPending);
    fabi.flags = mtplx::v3_abi::kFlightFlagOrderedSharedEvent | mtplx::v3_abi::kFlightFlagOwnsMlxRefs;

    // ------------------------------------------------------------------ CB0 (Draft)
    id<MTLCommandBuffer> cb0 = [queue_ commandBufferWithUnretainedReferences];
    if (cb0 == nil) {
      res.error = "failed_create_cb0";
      res.status = mtplx::v3_abi::FlightStatus::kError;
      res.receipt_abi = receipt_;
      return res;
    }
    if (!encode_wait_for_mlx(cb0, timeout_ns)) {
      res.error = "mlx_producer_timeout";
      res.status = mtplx::v3_abi::FlightStatus::kTimeout;
      res.receipt_abi = receipt_;
      return res;
    }

    const uint64_t cb0_enc_start = now_ns();
    if (!cb0_steps.empty()) {
      std::string err =
          encode_steps_into_cb(cb0, cb0_steps, fslot, &fabi, &res.timing.dispatches_cb0);
      if (!err.empty()) {
        std::lock_guard slock(fslot.mutex);
        fslot.release_resources_locked();
        res.error = "cb0_encode_failed: " + err;
        res.status = mtplx::v3_abi::FlightStatus::kError;
        fabi.status = static_cast<uint8_t>(res.status);
        res.receipt_abi = receipt_;
        return res;
      }
    }

    const uint64_t cb0_epoch = ++next_epoch_;
    [cb0 encodeSignalEvent:gpu_order_event_ value:cb0_epoch];
    fabi.producer_epoch = cb0_epoch;
    fabi.cb_count = 1;
    fslot.cb0 = cb0;
    fslot.cb0_epoch = cb0_epoch;
    fslot.active = true;

    dispatch_semaphore_t cb0_done_sem = cancel_after_cb0 ? dispatch_semaphore_create(0) : nil;
    if (cancel_after_cb0) {
      [cb0 addCompletedHandler:^(id<MTLCommandBuffer>) {
        dispatch_semaphore_signal(cb0_done_sem);
      }];
    }

    const uint64_t cb0_enc_end = now_ns();
    res.timing.cb0_encode_ns = cb0_enc_end - cb0_enc_start;
    res.timing.cb0_epoch = cb0_epoch;

    // Commit CB0 IMMEDIATELY: GPU begins executing draft work NOW while CPU prepares CB1!
    [cb0 commit];

    // --------------------------------------------------- Overlap Window (CPU || GPU CB0)
    const uint64_t overlap_start = now_ns();

    if (cancel_after_cb0) {
      // Cancellation between CB0 and CB1: NEVER commit CB1; wait cleanly for CB0
      // to leave GPU before releasing slot ownership so zero buffers UAF.
      const bool cb0_ok = dispatch_semaphore_wait(
                              cb0_done_sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns)) ==
          0;
      res.timing.overlap_encode_ns = now_ns() - overlap_start;
      res.timing.wall_ns = now_ns() - wall_start;
      res.status = cb0_ok ? mtplx::v3_abi::FlightStatus::kCancelled
                          : mtplx::v3_abi::FlightStatus::kTimeout;
      fabi.status = static_cast<uint8_t>(res.status);
      if (cb0_ok) {
        if (cb0.status == MTLCommandBufferStatusCompleted && cb0.GPUEndTime >= cb0.GPUStartTime) {
          res.timing.cb0_gpu_ns = (uint64_t)((cb0.GPUEndTime - cb0.GPUStartTime) * 1e9);
        }
        std::lock_guard slock(fslot.mutex);
        fslot.release_resources_locked();
      } else {
        fslot.quarantined = true;
        fabi.flags |= mtplx::v3_abi::kFlightFlagQuarantinedOnError;
      }
      refresh_receipt_locked();
      res.receipt_abi = receipt_;
      return res;
    }

    // Build CB1 step list on CPU while GPU executes CB0.
    std::vector<V3DispatchStep> all_cb1_steps = cb1_steps;

    // 1) Zero-Python C++ per-row grammar logit mask callback + GPU mask dispatch.
    if (grammar_spec.enabled && grammar_cb_ != nullptr && grammar_spec.vocab_size > 0u) {
      const uint32_t width = std::max<uint32_t>(1u, slot_in.width);
      const uint32_t vocab_words = slot_in.grammar_vocab_words > 0u
          ? slot_in.grammar_vocab_words
          : ceil_div_u32(grammar_spec.vocab_size, 32u);
      const uint32_t stride_words =
          slot_in.grammar_mask_stride >= vocab_words ? slot_in.grammar_mask_stride : vocab_words;
      const size_t mask_bytes = (size_t)width * (size_t)stride_words * sizeof(uint32_t);

      id<MTLBuffer> mask_buf = [device_ newBufferWithLength:std::max<size_t>(mask_bytes, 64)
                                                    options:MTLResourceStorageModeShared];
      if (mask_buf == nil) {
        res.error = "grammar_mask_buffer_alloc_failed";
      } else {
        auto* mask_ptr = static_cast<uint32_t*>(mask_buf.contents);
        std::memset(mask_ptr, 0xFF, mask_bytes);
        uint32_t rows_masked = 0;
        for (uint32_t r = 0; r < width; ++r) {
          if (grammar_cb_(&slot_in, r, mask_ptr + (size_t)r * stride_words, vocab_words, grammar_ctx_)) {
            ++rows_masked;
          }
        }
        // Also mirror into caller-provided C2 grammar_mask_ptr if non-null.
        if (slot_in.grammar_mask_ptr != 0u) {
          std::memcpy(reinterpret_cast<void*>(slot_in.grammar_mask_ptr), mask_ptr, mask_bytes);
        }
        res.timing.grammar_rows_masked = rows_masked;

        if (grammar_mask_pso_key_.empty()) {
          V3CompileSpec gspec;
          gspec.function_name = "mtplx_v3_apply_grammar_mask";
          V3PipelineHandle gh;
          std::string gerr = registry_->compile_source(
              "builtin_grammar_mask.metal", kGrammarMaskMetalSource, gspec, &gh);
          if (!gerr.empty()) {
            res.error = gerr;
          } else {
            grammar_mask_pso_key_ = gh.cache_key;
          }
        }

        if (res.error.empty()) {
          V3DispatchStep gstep;
          gstep.pso_key = grammar_mask_pso_key_;
          gstep.barrier_before = !all_cb1_steps.empty();
          V3BufferBinding b0;
          b0.index = 0;
          b0.array = grammar_spec.logits;
          b0.has_array = true;
          b0.access = mtplx::v3_abi::AccessKind::kReadWrite;
          V3BufferBinding b1 = b0;
          b1.index = 1;
          V3BufferBinding b2;
          b2.index = 2;
          b2.raw_buffer = mask_buf;
          b2.offset = 0;
          b2.length = mask_bytes;
          b2.access = mtplx::v3_abi::AccessKind::kRead;
          gstep.buffers = {b0, b1, b2};

          MtplxGrammarMaskDescHost gdesc;
          gdesc.width = width;
          gdesc.vocab_size = grammar_spec.vocab_size;
          gdesc.vocab_words = vocab_words;
          gdesc.mask_stride_words = stride_words;
          gdesc.dtype_code = grammar_spec.dtype_code;
          V3InlineBinding desc_bind;
          desc_bind.index = 3;
          desc_bind.bytes.resize(sizeof(gdesc));
          std::memcpy(desc_bind.bytes.data(), &gdesc, sizeof(gdesc));
          gstep.inlines.push_back(std::move(desc_bind));

          gstep.dispatch_threads = true;
          gstep.grid[0] = grammar_spec.vocab_size;
          gstep.grid[1] = width;
          gstep.grid[2] = 1;
          gstep.group[0] = std::min<uint32_t>(256u, grammar_spec.vocab_size);
          gstep.group[1] = 1;
          gstep.group[2] = 1;
          all_cb1_steps.push_back(std::move(gstep));
        }
      }
    }

    // 2) Explicit Tree/Chain Path KV Pair Commit (C4 path_row_indices[32]).
    if (res.error.empty() && kv_commit.enabled) {
      const uint32_t batch_size = std::max<uint32_t>(1u, slot_in.batch_size);
      const uint32_t num_kv_heads = (uint32_t)kv_commit.keys.shape(1);
      const uint32_t capacity =
          slot_in.capacity > 0u ? slot_in.capacity : (uint32_t)kv_commit.keys.shape(2);
      const uint32_t head_dim = (uint32_t)kv_commit.keys.shape(3);
      const uint32_t width =
          slot_in.width > 0u ? slot_in.width : (uint32_t)kv_commit.new_k.shape(2);
      const uint32_t path_len = std::min<uint32_t>(commit_in.path_len, mtplx::v3_abi::kMaxPathRows);

      if (kv_tree_commit_pso_key_.empty()) {
        V3CompileSpec kvspec;
        kvspec.function_name = "mtplx_v3_commit_kv_tree_path";
        V3PipelineHandle kvh;
        std::string kverr = registry_->compile_source(
            "builtin_kv_tree_commit.metal", kKvTreeCommitMetalSource, kvspec, &kvh);
        if (!kverr.empty()) {
          res.error = kverr;
        } else {
          kv_tree_commit_pso_key_ = kvh.cache_key;
        }
      }

      if (res.error.empty()) {
        const size_t path_bytes = (size_t)batch_size * mtplx::v3_abi::kMaxPathRows * sizeof(int16_t);
        const size_t len_bytes = (size_t)batch_size * sizeof(uint32_t);
        id<MTLBuffer> path_buf = [device_ newBufferWithLength:std::max<size_t>(path_bytes, 64)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> len_buf = [device_ newBufferWithLength:std::max<size_t>(len_bytes, 16)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> off_buf = [device_ newBufferWithLength:std::max<size_t>(len_bytes, 16)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> dummy_page_buf =
            kv_commit.has_page_map
                ? nil
                : [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];

        auto* p_dst = static_cast<int16_t*>(path_buf.contents);
        auto* l_dst = static_cast<uint32_t*>(len_buf.contents);
        auto* o_dst = static_cast<uint32_t*>(off_buf.contents);
        for (uint32_t b = 0; b < batch_size; ++b) {
          std::memcpy(
              p_dst + (size_t)b * mtplx::v3_abi::kMaxPathRows,
              commit_in.path_row_indices,
              mtplx::v3_abi::kMaxPathRows * sizeof(int16_t));
          l_dst[b] = path_len;
          o_dst[b] = slot_in.offset;
        }

        V3DispatchStep kvstep;
        kvstep.pso_key = kv_tree_commit_pso_key_;
        kvstep.barrier_before = !all_cb1_steps.empty();
        auto bind_arr = [](uint32_t idx, const mx::array& a, mtplx::v3_abi::AccessKind acc) {
          V3BufferBinding bb;
          bb.index = idx;
          bb.array = a;
          bb.has_array = true;
          bb.access = acc;
          return bb;
        };
        auto bind_raw = [](uint32_t idx, id<MTLBuffer> buf, mtplx::v3_abi::AccessKind acc) {
          V3BufferBinding bb;
          bb.index = idx;
          bb.raw_buffer = buf;
          bb.length = buf != nil ? (uint64_t)buf.length : 0;
          bb.access = acc;
          return bb;
        };
        kvstep.buffers.push_back(bind_arr(0, kv_commit.keys, mtplx::v3_abi::AccessKind::kReadWrite));
        kvstep.buffers.push_back(bind_arr(1, kv_commit.values, mtplx::v3_abi::AccessKind::kReadWrite));
        kvstep.buffers.push_back(bind_arr(2, kv_commit.new_k, mtplx::v3_abi::AccessKind::kRead));
        kvstep.buffers.push_back(bind_arr(3, kv_commit.new_v, mtplx::v3_abi::AccessKind::kRead));
        kvstep.buffers.push_back(bind_raw(4, path_buf, mtplx::v3_abi::AccessKind::kRead));
        kvstep.buffers.push_back(bind_raw(5, len_buf, mtplx::v3_abi::AccessKind::kRead));
        kvstep.buffers.push_back(bind_raw(6, off_buf, mtplx::v3_abi::AccessKind::kRead));
        if (kv_commit.has_page_map) {
          kvstep.buffers.push_back(
              bind_arr(7, kv_commit.page_map, mtplx::v3_abi::AccessKind::kRead));
        } else {
          kvstep.buffers.push_back(bind_raw(7, dummy_page_buf, mtplx::v3_abi::AccessKind::kRead));
        }

        MtplxKvTreeCommitDescHost kvdesc;
        kvdesc.batch_size = batch_size;
        kvdesc.num_kv_heads = num_kv_heads;
        kvdesc.capacity = capacity;
        kvdesc.width = width;
        kvdesc.head_dim = head_dim;
        kvdesc.page_size_tokens =
            kv_commit.page_size_tokens > 0u ? kv_commit.page_size_tokens : slot_in.page_size_tokens;
        kvdesc.max_pages = kv_commit.has_page_map ? (uint32_t)kv_commit.page_map.shape().back() : 0u;
        kvdesc.elem_bytes = kv_commit.elem_bytes;
        kvdesc.is_ring = kv_commit.is_ring ? 1u : 0u;
        kvdesc.has_page_map = kv_commit.has_page_map ? 1u : 0u;
        kvdesc.max_path_rows = mtplx::v3_abi::kMaxPathRows;

        V3InlineBinding desc_bind;
        desc_bind.index = 8;
        desc_bind.bytes.resize(sizeof(kvdesc));
        std::memcpy(desc_bind.bytes.data(), &kvdesc, sizeof(kvdesc));
        kvstep.inlines.push_back(std::move(desc_bind));

        const uint32_t row_u16 = head_dim * (kv_commit.elem_bytes >> 1);
        kvstep.dispatch_threads = true;
        kvstep.grid[0] = row_u16;
        kvstep.grid[1] = std::max<uint32_t>(1u, path_len);
        kvstep.grid[2] = (uint64_t)batch_size * (uint64_t)num_kv_heads;
        kvstep.group[0] = std::min<uint32_t>(64u, row_u16);
        kvstep.group[1] = 1;
        kvstep.group[2] = 1;
        all_cb1_steps.push_back(std::move(kvstep));
      }
    }

    // 3) Explicit Tree/Chain Path GDN State Commit via mtplx_gdn_commit_path.
    if (res.error.empty() && gdn_commit.enabled) {
      const uint32_t batch_size = std::max<uint32_t>(1u, gdn_commit.desc.batch_size);
      const uint32_t max_acc =
          std::max<uint32_t>(gdn_commit.desc.max_accepted, mtplx::v3_abi::kMaxPathRows);
      const uint32_t path_len = std::min<uint32_t>(commit_in.path_len, mtplx::v3_abi::kMaxPathRows);

      id<MTLBuffer> acc_ids_buf =
          [device_ newBufferWithLength:std::max<size_t>((size_t)batch_size * max_acc * sizeof(int32_t), 64)
                               options:MTLResourceStorageModeShared];
      id<MTLBuffer> n_acc_buf =
          [device_ newBufferWithLength:std::max<size_t>((size_t)batch_size * sizeof(uint32_t), 16)
                               options:MTLResourceStorageModeShared];
      auto* ids_ptr = static_cast<int32_t*>(acc_ids_buf.contents);
      auto* n_ptr = static_cast<uint32_t*>(n_acc_buf.contents);
      std::memset(ids_ptr, 0xFF, (size_t)batch_size * max_acc * sizeof(int32_t));
      for (uint32_t b = 0; b < batch_size; ++b) {
        n_ptr[b] = path_len;
        for (uint32_t s = 0; s < path_len; ++s) {
          ids_ptr[(size_t)b * max_acc + s] = (int32_t)commit_in.path_row_indices[s];
        }
      }

      MtplxGdnTreeDescHost gdesc = gdn_commit.desc;
      gdesc.max_accepted = max_acc;

      V3DispatchStep gdnstep;
      gdnstep.pso_key = gdn_commit.commit_pso_key;
      gdnstep.barrier_before = !all_cb1_steps.empty();
      auto bind_arr = [](uint32_t idx, const mx::array& a, mtplx::v3_abi::AccessKind acc) {
        V3BufferBinding bb;
        bb.index = idx;
        bb.array = a;
        bb.has_array = true;
        bb.access = acc;
        return bb;
      };
      gdnstep.buffers.push_back(bind_arr(0, gdn_commit.s_state, mtplx::v3_abi::AccessKind::kReadWrite));
      gdnstep.buffers.push_back(bind_arr(1, gdn_commit.k_buf, mtplx::v3_abi::AccessKind::kRead));
      gdnstep.buffers.push_back(bind_arr(2, gdn_commit.v_buf, mtplx::v3_abi::AccessKind::kRead));
      gdnstep.buffers.push_back(bind_arr(3, gdn_commit.decay_buf, mtplx::v3_abi::AccessKind::kRead));
      gdnstep.buffers.push_back(bind_arr(4, gdn_commit.beta_buf, mtplx::v3_abi::AccessKind::kRead));
      V3BufferBinding b5;
      b5.index = 5;
      b5.raw_buffer = acc_ids_buf;
      b5.length = (uint64_t)acc_ids_buf.length;
      b5.access = mtplx::v3_abi::AccessKind::kRead;
      V3BufferBinding b6;
      b6.index = 6;
      b6.raw_buffer = n_acc_buf;
      b6.length = (uint64_t)n_acc_buf.length;
      b6.access = mtplx::v3_abi::AccessKind::kRead;
      gdnstep.buffers.push_back(b5);
      gdnstep.buffers.push_back(b6);

      V3InlineBinding desc_bind;
      desc_bind.index = 7;
      desc_bind.bytes.resize(sizeof(gdesc));
      std::memcpy(desc_bind.bytes.data(), &gdesc, sizeof(gdesc));
      gdnstep.inlines.push_back(std::move(desc_bind));

      gdnstep.dispatch_threads = false;
      gdnstep.grid[0] = (uint64_t)batch_size * (uint64_t)gdesc.num_heads;
      gdnstep.grid[1] = ceil_div_u32(gdesc.dv, 4u);
      gdnstep.grid[2] = 1;
      gdnstep.group[0] = 128;
      gdnstep.group[1] = 1;
      gdnstep.group[2] = 1;
      all_cb1_steps.push_back(std::move(gdnstep));
    }

    // ------------------------------------------------------------------ CB1 (Verify + Commit)
    if (!res.error.empty()) {
      // CB0 is already committed on GPU: drain CB0 before releasing slot buffers!
      [cb0 waitUntilCompleted];
      std::lock_guard slock(fslot.mutex);
      fslot.release_resources_locked();
      res.status = mtplx::v3_abi::FlightStatus::kError;
      fabi.status = static_cast<uint8_t>(res.status);
      fabi.flags |= mtplx::v3_abi::kFlightFlagQuarantinedOnError;
      refresh_receipt_locked();
      res.receipt_abi = receipt_;
      return res;
    }

    const uint64_t cb1_enc_start = now_ns();
    id<MTLCommandBuffer> cb1 = [queue_ commandBufferWithUnretainedReferences];
    if (cb1 == nil) {
      [cb0 waitUntilCompleted];
      std::lock_guard slock(fslot.mutex);
      fslot.release_resources_locked();
      res.error = "failed_create_cb1";
      res.status = mtplx::v3_abi::FlightStatus::kError;
      fabi.status = static_cast<uint8_t>(res.status);
      refresh_receipt_locked();
      res.receipt_abi = receipt_;
      return res;
    }

    // Strictly order CB1 AFTER CB0 on GPU via device-local MTLEvent (ZERO host sync stall!).
    [cb1 encodeWaitForEvent:gpu_order_event_ value:cb0_epoch];

    if (!all_cb1_steps.empty()) {
      std::string err =
          encode_steps_into_cb(cb1, all_cb1_steps, fslot, &fabi, &res.timing.dispatches_cb1);
      if (!err.empty()) {
        [cb0 waitUntilCompleted];
        std::lock_guard slock(fslot.mutex);
        fslot.release_resources_locked();
        res.error = "cb1_encode_failed: " + err;
        res.status = mtplx::v3_abi::FlightStatus::kError;
        fabi.status = static_cast<uint8_t>(res.status);
        refresh_receipt_locked();
        res.receipt_abi = receipt_;
        return res;
      }
    }

    const uint64_t cb1_epoch = ++next_epoch_;
    [cb1 encodeSignalEvent:gpu_order_event_ value:cb1_epoch];
    fabi.consumer_epoch = cb1_epoch;
    fabi.cb_count = 2;
    fslot.cb1 = cb1;
    fslot.cb1_epoch = cb1_epoch;

    dispatch_semaphore_t done = fslot.done;
    [cb1 addCompletedHandler:^(id<MTLCommandBuffer>) {
      dispatch_semaphore_signal(done);
    }];

    const uint64_t cb1_enc_end = now_ns();
    res.timing.cb1_encode_ns = cb1_enc_end - cb1_enc_start;
    res.timing.overlap_encode_ns = cb1_enc_end - overlap_start;
    res.timing.cb1_epoch = cb1_epoch;
    fabi.status = static_cast<uint8_t>(mtplx::v3_abi::FlightStatus::kSubmitted);

    [cb1 commit];

    const bool ok =
        dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns)) == 0;
    res.timing.wall_ns = now_ns() - wall_start;

    if (!ok) {
      fslot.quarantined = true;
      res.error = "two_cb_round_timeout";
      res.status = mtplx::v3_abi::FlightStatus::kTimeout;
      fabi.status = static_cast<uint8_t>(res.status);
      fabi.flags |= mtplx::v3_abi::kFlightFlagQuarantinedOnError;
      refresh_receipt_locked();
      res.receipt_abi = receipt_;
      return res;
    }

    if (cb0.status != MTLCommandBufferStatusCompleted ||
        cb1.status != MTLCommandBufferStatusCompleted) {
      id<MTLCommandBuffer> bad = (cb0.status != MTLCommandBufferStatusCompleted) ? cb0 : cb1;
      res.error = std::string("command_buffer_error: ") +
          (bad.error != nil && bad.error.localizedDescription != nil
               ? bad.error.localizedDescription.UTF8String
               : "unknown");
      res.status = mtplx::v3_abi::FlightStatus::kError;
      fabi.status = static_cast<uint8_t>(res.status);
      fabi.error_code = bad.error != nil ? (int32_t)bad.error.code : -1;
      fabi.flags |= mtplx::v3_abi::kFlightFlagQuarantinedOnError;
      std::lock_guard slock(fslot.mutex);
      fslot.release_resources_locked();
      refresh_receipt_locked();
      res.receipt_abi = receipt_;
      return res;
    }

    // Hardware GPU timings across CB0 and CB1.
    if (cb0.GPUEndTime >= cb0.GPUStartTime) {
      res.timing.cb0_gpu_ns = (uint64_t)((cb0.GPUEndTime - cb0.GPUStartTime) * 1e9);
    }
    if (cb1.GPUEndTime >= cb1.GPUStartTime) {
      res.timing.cb1_gpu_ns = (uint64_t)((cb1.GPUEndTime - cb1.GPUStartTime) * 1e9);
    }
    if (cb1.GPUStartTime > cb0.GPUEndTime && cb0.GPUEndTime > 0.0) {
      res.timing.cb_gap_ns = (uint64_t)((cb1.GPUStartTime - cb0.GPUEndTime) * 1e9);
    }

    // Stamp atomic synchronized commit epochs into DecisionCommitABI (C4).
    res.commit_abi.kv_pub_epoch = cb1_epoch;
    res.commit_abi.gdn_pub_epoch = cb1_epoch;
    res.commit_abi.qsa_tail_mirror_pub_epoch = cb1_epoch;
    res.commit_abi.mtp_pub_epoch = cb1_epoch;
    res.commit_abi.committed_offset_after = slot_in.offset + res.commit_abi.path_len;
    res.commit_abi.flags |= mtplx::v3_abi::kCommitFlagAtomicAllLeaves;

    res.status = mtplx::v3_abi::FlightStatus::kCompleted;
    fabi.status = static_cast<uint8_t>(res.status);

    receipt_.total_rounds += 1;
    receipt_.native_rounds += 1;
    receipt_.custom_metal_dispatches += (res.timing.dispatches_cb0 + res.timing.dispatches_cb1);
    refresh_receipt_locked();
    res.receipt_abi = receipt_;

    // GPU has finished both CB0 and CB1: release all retained MLX arrays & scratch buffers immediately.
    std::lock_guard slock(fslot.mutex);
    fslot.release_resources_locked();
    return res;
  }
}

// ---------------------------------------------------------------------------
// M1-M5 & M5 Ultra Dual-Die (80-160+ TGs) Runtime Grid Scaling Planners
// ---------------------------------------------------------------------------

uint32_t V3RoundBuilder::target_min_tgs(uint32_t override_cores) const {
  if (override_cores > 0u) {
    if (override_cores >= 64u) {
      return 160u;  // M5 Ultra dual-die
    }
    if (override_cores >= 32u) {
      return 80u;  // Max tier
    }
    if (override_cores >= 16u) {
      return 40u;  // Pro tier
    }
    return 16u;
  }
  return registry_ ? registry_->capabilities().recommended_min_tgs : 16u;
}

V3GridPlan V3RoundBuilder::plan_moe_affine_grid(
    const MtplxMoeAffineDescHost& desc,
    bool is_decode_gemv,
    uint32_t max_m_tiles,
    uint32_t override_cores) const {
  V3GridPlan plan;
  plan.target_min_tgs = target_min_tgs(override_cores);
  const uint32_t group_size = std::max<uint32_t>(desc.group_size, 32u);
  const uint32_t num_groups = std::max<uint32_t>(1u, desc.hidden_dim / group_size);
  const uint32_t total_picks = std::max<uint32_t>(1u, desc.num_rows * std::max<uint32_t>(desc.top_k, 1u));

  uint64_t base_tgs = 1;
  if (is_decode_gemv) {
    const uint32_t n_blocks = std::max<uint32_t>(1u, ceil_div_u32(desc.intermediate_dim, 4u));
    base_tgs = (uint64_t)n_blocks * (uint64_t)total_picks;
  } else {
    const uint32_t n_tiles = std::max<uint32_t>(1u, ceil_div_u32(desc.intermediate_dim, 64u));
    const uint32_t m_tiles = std::max<uint32_t>(1u, max_m_tiles);
    const uint32_t active_experts = std::min<uint32_t>(desc.num_experts, total_picks);
    base_tgs = (uint64_t)n_tiles * (uint64_t)m_tiles * (uint64_t)std::max<uint32_t>(1u, active_experts);
  }

  uint32_t split_k = std::max<uint32_t>(1u, desc.split_k);
  if (desc.split_k == 0u || base_tgs * split_k < plan.target_min_tgs) {
    const uint32_t needed = ceil_div_u32(plan.target_min_tgs, (uint32_t)std::min<uint64_t>(base_tgs, 0xFFFFFFFFull));
    split_k = std::clamp<uint32_t>(needed, 1u, std::min<uint32_t>(num_groups, 16u));
  }
  split_k = std::min<uint32_t>(split_k, num_groups);

  plan.split_factor = split_k;
  if (is_decode_gemv) {
    plan.primary_grid[0] = std::max<uint32_t>(1u, ceil_div_u32(desc.intermediate_dim, 4u));
    plan.primary_grid[1] = total_picks;
    plan.primary_grid[2] = split_k;
    plan.primary_group[0] = 128;
    plan.primary_group[1] = 1;
    plan.primary_group[2] = 1;
  } else {
    plan.primary_grid[0] = std::max<uint32_t>(1u, ceil_div_u32(desc.intermediate_dim, 64u));
    plan.primary_grid[1] = std::max<uint32_t>(1u, max_m_tiles);
    plan.primary_grid[2] = (uint64_t)std::max<uint32_t>(1u, desc.num_experts) * (uint64_t)split_k;
    plan.primary_group[0] = 128;
    plan.primary_group[1] = 1;
    plan.primary_group[2] = 1;
  }
  plan.total_threadgroups = plan.primary_grid[0] * plan.primary_grid[1] * plan.primary_grid[2];
  plan.needs_reduce = (split_k > 1u);
  if (plan.needs_reduce) {
    plan.reduce_grid[0] = desc.intermediate_dim;
    plan.reduce_grid[1] = total_picks;
    plan.reduce_grid[2] = 1;
    plan.reduce_group[0] = std::min<uint32_t>(256u, std::max<uint32_t>(1u, desc.intermediate_dim));
    plan.reduce_group[1] = 1;
    plan.reduce_group[2] = 1;
  }
  return plan;
}

V3GridPlan V3RoundBuilder::plan_gdn_tree_grid(
    const MtplxGdnTreeDescHost& desc,
    uint32_t override_cores) const {
  V3GridPlan plan;
  plan.target_min_tgs = target_min_tgs(override_cores);
  const uint32_t heads = std::max<uint32_t>(1u, desc.batch_size * desc.num_heads);
  const uint32_t node_tiles = std::max<uint32_t>(1u, ceil_div_u32(desc.num_nodes, 16u));
  const uint32_t dv_tiles = std::max<uint32_t>(1u, ceil_div_u32(desc.dv, 32u));
  const uint32_t dk_chunks = std::max<uint32_t>(1u, ceil_div_u32(desc.dk, 32u));
  const uint64_t base_tgs = (uint64_t)heads * (uint64_t)node_tiles * (uint64_t)dv_tiles;

  uint32_t split_k = std::max<uint32_t>(1u, desc.split_k);
  if (desc.split_k == 0u || base_tgs * split_k < plan.target_min_tgs) {
    const uint32_t needed = ceil_div_u32(plan.target_min_tgs, (uint32_t)std::min<uint64_t>(base_tgs, 0xFFFFFFFFull));
    split_k = std::clamp<uint32_t>(needed, 1u, dk_chunks);
  }
  split_k = std::min<uint32_t>(split_k, dk_chunks);

  plan.split_factor = split_k;
  plan.primary_grid[0] = heads;
  plan.primary_grid[1] = node_tiles;
  plan.primary_grid[2] = (uint64_t)dv_tiles * (uint64_t)split_k;
  plan.primary_group[0] = 128;
  plan.primary_group[1] = 1;
  plan.primary_group[2] = 1;
  plan.total_threadgroups = plan.primary_grid[0] * plan.primary_grid[1] * plan.primary_grid[2];
  plan.needs_reduce = (split_k > 1u);
  if (plan.needs_reduce) {
    const uint64_t total_elems = (uint64_t)desc.batch_size * (uint64_t)desc.num_nodes *
        (uint64_t)desc.num_heads * (uint64_t)desc.dv;
    plan.reduce_grid[0] = total_elems;
    plan.reduce_grid[1] = 1;
    plan.reduce_grid[2] = 1;
    plan.reduce_group[0] = 256;
    plan.reduce_group[1] = 1;
    plan.reduce_group[2] = 1;
  }
  return plan;
}

V3GridPlan V3RoundBuilder::plan_hc_pre_mix_grid(
    const MtplxHcDecodeDescHost& desc,
    uint32_t override_cores) const {
  V3GridPlan plan;
  plan.target_min_tgs = target_min_tgs(override_cores);
  const uint32_t rows = std::max<uint32_t>(1u, desc.num_rows);
  const uint32_t max_splits = std::max<uint32_t>(1u, desc.hidden_dim / 32u);

  uint32_t split_h = std::max<uint32_t>(1u, desc.split_h);
  if (desc.split_h == 0u || (uint64_t)rows * split_h < plan.target_min_tgs) {
    const uint32_t needed = ceil_div_u32(plan.target_min_tgs, rows);
    split_h = std::clamp<uint32_t>(needed, 1u, max_splits);
  }
  split_h = std::min<uint32_t>(split_h, max_splits);

  plan.split_factor = split_h;
  if (split_h > 1u) {
    plan.primary_grid[0] = split_h;
    plan.primary_grid[1] = rows;
    plan.primary_grid[2] = 1;
    plan.primary_group[0] = 32;
    plan.primary_group[1] = 1;
    plan.primary_group[2] = 1;
    plan.needs_reduce = true;
    plan.reduce_grid[0] = std::max<uint32_t>(1u, ceil_div_u32(desc.hidden_dim, 32u));
    plan.reduce_grid[1] = rows;
    plan.reduce_grid[2] = 1;
    plan.reduce_group[0] = 32;
    plan.reduce_group[1] = 1;
    plan.reduce_group[2] = 1;
  } else {
    plan.primary_grid[0] = rows;
    plan.primary_grid[1] = 1;
    plan.primary_grid[2] = 1;
    plan.primary_group[0] = 256;
    plan.primary_group[1] = 1;
    plan.primary_group[2] = 1;
    plan.needs_reduce = false;
  }
  plan.total_threadgroups = plan.primary_grid[0] * plan.primary_grid[1] * plan.primary_grid[2];
  return plan;
}

V3GridPlan V3RoundBuilder::plan_smode_kv_rot_grid(
    const MtplxSmodeKvRotDescHost& desc,
    uint32_t override_cores) const {
  V3GridPlan plan;
  plan.target_min_tgs = target_min_tgs(override_cores);
  const uint32_t h_kv = std::max<uint32_t>(1u, desc.num_kv_heads);
  const uint32_t gqa = std::max<uint32_t>(1u, desc.num_q_heads / h_kv);
  const uint32_t row_tiles = std::max<uint32_t>(1u, ceil_div_u32(gqa * std::max<uint32_t>(1u, desc.q_len), 16u));
  const uint32_t max_splits = std::max<uint32_t>(1u, desc.quant_len / 32u);
  const uint64_t base_tgs = (uint64_t)h_kv * (uint64_t)row_tiles;

  uint32_t num_splits = std::max<uint32_t>(1u, desc.num_splits);
  if (desc.num_splits == 0u || base_tgs * num_splits < plan.target_min_tgs) {
    const uint32_t needed = ceil_div_u32(plan.target_min_tgs, (uint32_t)std::min<uint64_t>(base_tgs, 0xFFFFFFFFull));
    num_splits = std::clamp<uint32_t>(needed, 1u, std::min<uint32_t>(max_splits, 32u));
  }
  num_splits = std::min<uint32_t>(num_splits, max_splits);

  plan.split_factor = num_splits;
  plan.primary_grid[0] = h_kv;
  plan.primary_grid[1] = row_tiles;
  plan.primary_grid[2] = num_splits;
  plan.primary_group[0] = 128;
  plan.primary_group[1] = 1;
  plan.primary_group[2] = 1;
  plan.total_threadgroups = plan.primary_grid[0] * plan.primary_grid[1] * plan.primary_grid[2];
  plan.needs_reduce = (num_splits > 1u);
  if (plan.needs_reduce) {
    plan.reduce_grid[0] = desc.head_dim;
    plan.reduce_grid[1] = (uint64_t)desc.num_q_heads * (uint64_t)std::max<uint32_t>(1u, desc.q_len);
    plan.reduce_grid[2] = 1;
    plan.reduce_group[0] = std::min<uint32_t>(128u, std::max<uint32_t>(1u, desc.head_dim));
    plan.reduce_group[1] = 1;
    plan.reduce_group[2] = 1;
  }
  return plan;
}

// ---------------------------------------------------------------------------
// Live Hardware Cross-Queue Stale-Completion Guard Probe (C3 Ordered Handoff)
// ---------------------------------------------------------------------------

V3CrossQueueProbeResult V3RoundBuilder::run_cross_queue_order_probe(uint64_t wait_timeout_ms) {
  V3CrossQueueProbeResult out;
  std::lock_guard lock(mutex_);
  if (queue_ == nil || device_ == nil || !registry_) {
    out.detail = "round_builder_not_initialized";
    return out;
  }

  @autoreleasepool {
    // Compile tiny marker & copy kernels directly on device_ (unhooked) so this
    // diagnostic probe never pollutes V3MetalRegistry cache or serving counters.
    NSError* cerr = nil;
    NSString* probe_src = [NSString stringWithUTF8String:kProbeMetalSource];
    id<MTLLibrary> probe_lib = [device_ newLibraryWithSource:probe_src options:nil error:&cerr];
    if (probe_lib == nil) {
      out.detail = "compile_probe_lib_failed";
      return out;
    }
    id<MTLFunction> wfn = [probe_lib newFunctionWithName:@"mtplx_v3_probe_write_u32"];
    id<MTLFunction> cfn = [probe_lib newFunctionWithName:@"mtplx_v3_probe_copy_u32"];
    id<MTLComputePipelineState> w_pso = create_unhooked_pipeline(device_, wfn, &cerr);
    id<MTLComputePipelineState> c_pso = create_unhooked_pipeline(device_, cfn, &cerr);
    if (w_pso == nil || c_pso == nil) {
      out.detail = "compile_probe_pso_failed";
      return out;
    }

    // Drain any prior unrelated MLX work first.
    if (!wait_for_mlx(2'000'000'000ull)) {
      out.detail = "initial_mlx_drain_timeout";
      return out;
    }

    // Two external (non-own) queues simulating concurrent MLX/secondary producer queues.
    id<MTLCommandQueue> q1_slow = [device_ newCommandQueue];
    id<MTLCommandQueue> q2_fast = [device_ newCommandQueue];
    id<MTLSharedEvent> gate = [device_ newSharedEvent];
    id<MTLBuffer> buf_q1 = [device_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_q2 = [device_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_own = [device_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
    std::memset(buf_q1.contents, 0, 64);
    std::memset(buf_q2.contents, 0, 64);
    std::memset(buf_own.contents, 0, 64);

    // 1) Commit slow producer CB1 on Q1: waits on `gate == 1`, then writes 0xCAFEBABE into buf_q1.
    id<MTLCommandBuffer> cb_q1 = [q1_slow commandBuffer];
    [cb_q1 encodeWaitForEvent:gate value:1];
    {
      id<MTLComputeCommandEncoder> enc = [cb_q1 computeCommandEncoder];
      [enc setComputePipelineState:w_pso];
      [enc setBuffer:buf_q1 offset:0 atIndex:0];
      uint32_t magic1 = 0xCAFEBABEu;
      [enc setBytes:&magic1 length:sizeof(magic1) atIndex:1];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
    }
    [cb_q1 commit];

    // 2) Commit fast CB2 on Q2 (gets higher serial than CB1!): writes 0x12345678 into buf_q2.
    id<MTLCommandBuffer> cb_q2 = [q2_fast commandBuffer];
    {
      id<MTLComputeCommandEncoder> enc = [cb_q2 computeCommandEncoder];
      [enc setComputePipelineState:w_pso];
      [enc setBuffer:buf_q2 offset:0 atIndex:0];
      uint32_t magic2 = 0x12345678u;
      [enc setBytes:&magic2 length:sizeof(magic2) atIndex:1];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
    }
    [cb_q2 commit];
    [cb_q2 waitUntilCompleted];
    out.q2_written_value = *static_cast<const uint32_t*>(buf_q2.contents);
    out.fast_q2_completed_first =
        (cb_q2.status == MTLCommandBufferStatusCompleted && out.q2_written_value == 0x12345678u);

    // 3) CRITICAL B4 CHECK: Q2 (higher serial) is complete, Q1 (lower serial) is STILL IN FLIGHT.
    //    wait_for_mlx(wait_timeout_ms) MUST return FALSE (must NOT be satisfied by Q2!).
    out.external_in_flight_at_timeout = external_in_flight_count();
    out.own_queues_during = own_queue_count();
    const bool early_released = wait_for_mlx(wait_timeout_ms * 1'000'000ull);
    out.wait_timed_out_while_q1_in_flight = !early_released;
    out.q1_still_zero_at_timeout = (*static_cast<const uint32_t*>(buf_q1.contents) == 0u);

    // 4) GPU-SIDE ORDERED SHARED-EVENT HANDOFF: commit consumer CB on our OWN queue
    //    ordered AFTER Q1 via encode_wait_for_mlx (ZERO host stall!) BEFORE releasing `gate`.
    id<MTLCommandBuffer> cb_own = [queue_ commandBuffer];
    const bool handoff_ok = encode_wait_for_mlx(cb_own, 2'000'000'000ull);
    {
      id<MTLComputeCommandEncoder> enc = [cb_own computeCommandEncoder];
      [enc setComputePipelineState:c_pso];
      [enc setBuffer:buf_q1 offset:0 atIndex:0];
      [enc setBuffer:buf_own offset:0 atIndex:1];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
    }
    [cb_own commit];

    // 5) Release Q1's gate on host -> Q1 executes, writes 0xCAFEBABE, signals Q1's shared event ->
    //    our own queue's cb_own wakes on GPU and copies 0xCAFEBABE into buf_own!
    gate.signaledValue = 1;
    out.wait_succeeded_after_q1_released = wait_for_mlx(2'000'000'000ull);
    [cb_own waitUntilCompleted];

    out.q1_written_value = *static_cast<const uint32_t*>(buf_q1.contents);
    out.own_queue_copied_value = *static_cast<const uint32_t*>(buf_own.contents);

    out.passed = handoff_ok && out.fast_q2_completed_first && out.wait_timed_out_while_q1_in_flight &&
        out.q1_still_zero_at_timeout && out.wait_succeeded_after_q1_released &&
        out.q1_written_value == 0xCAFEBABEu && out.own_queue_copied_value == 0xCAFEBABEu;
    if (!out.passed) {
      out.detail = "cross_queue_order_probe_failed";
    }
    return out;
  }
}

void V3RoundBuilder::refresh_receipt_locked() {
  if (registry_) {
    V3RegistryStats rs = registry_->stats();
    receipt_.compile_count = rs.compile_count;
    receipt_.pipelines_created_while_serving = rs.pipelines_created_while_serving;
    receipt_.chip_tier = static_cast<uint8_t>(rs.caps.chip_tier);
  }
  if (receipt_.total_rounds > 0) {
    receipt_.native_round_pct =
        100.0 * static_cast<double>(receipt_.native_rounds) / static_cast<double>(receipt_.total_rounds);
  } else {
    receipt_.native_round_pct = 0.0;
  }
}

mtplx::v3_abi::RuntimeReceiptABI V3RoundBuilder::receipt() const {
  std::lock_guard lock(mutex_);
  mtplx::v3_abi::RuntimeReceiptABI out = receipt_;
  if (registry_) {
    V3RegistryStats rs = registry_->stats();
    out.compile_count = rs.compile_count;
    out.pipelines_created_while_serving = rs.pipelines_created_while_serving;
    out.chip_tier = static_cast<uint8_t>(rs.caps.chip_tier);
  }
  if (out.total_rounds > 0) {
    out.native_round_pct =
        100.0 * static_cast<double>(out.native_rounds) / static_cast<double>(out.total_rounds);
  }
  return out;
}

void V3RoundBuilder::record_decline(uint32_t reason_code, const std::string& reason_label) {
  std::lock_guard lock(mutex_);
  receipt_.total_rounds += 1;
  receipt_.decline_count += 1;
  receipt_.top_decline_reason_code = reason_code;
  receipt_.top_decline_reason_count += 1;
  std::memset(receipt_.top_decline_reason, 0, sizeof(receipt_.top_decline_reason));
  const size_t n = std::min<size_t>(reason_label.size(), sizeof(receipt_.top_decline_reason) - 1);
  std::memcpy(receipt_.top_decline_reason, reason_label.data(), n);
  refresh_receipt_locked();
}

}  // namespace mtplx_engine
