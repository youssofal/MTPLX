// MTPLX v3 Direct Pure-Metal C++/ObjC++ Round Builder & Ordered 2-CB Overlap.
//
// Consumes the frozen C1-C6 binary ABI structs from v3_abi.h directly:
//   - ExecutionProfileABI (C1, immutable per loaded model view)
//   - RoundSlotInputABI   (C2, dynamic width/kept_count/capacity/offset/rope_delta/batch_size)
//   - DispatchFlightABI   (C3, per-flight ownership & ordered shared-event handoff)
//   - DecisionCommitABI   (C4, explicit tree/chain path_row_indices[32], atomic epochs)
//   - RuntimeReceiptABI   (C6, live counts including pipelines_created_while_serving)
//
// Execution model:
//   - Single ordered GPU submit owner queue (registered/unregistered cleanly on teardown).
//   - 2-slot per-flight ownership ring retaining every MLX array owner, Metal buffer,
//     binding snapshot, and scratch allocation through the LAST GPU consumer.
//   - Ordered 2-CB CPU/GPU overlap: CB0 (draft) commits immediately and signals an
//     MTLSharedEvent; while GPU executes CB0, CPU runs the zero-Python C++ grammar
//     logit mask callback and encodes CB1 (verify + tree/chain path commit) waiting
//     on CB0's shared event with ZERO host sync stall between draft and verify.

#pragma once

#import "v3_metal_registry.h"
#include "v3_abi.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "mlx/array.h"

namespace mtplx_engine {

namespace mx = mlx::core;

// ---------------------------------------------------------------------------
// Host-side ABI mirrors of native/kernels/v3/mtplx_v3_common.h descriptors
// ---------------------------------------------------------------------------

struct MtplxMoeAffineDescHost {
  uint32_t num_rows = 0;
  uint32_t num_experts = 0;
  uint32_t top_k = 0;
  uint32_t hidden_dim = 0;
  uint32_t intermediate_dim = 0;
  uint32_t bits = 4;
  uint32_t group_size = 64;
  uint32_t flags = 0;
  uint32_t split_k = 1;
  uint32_t _pad0 = 0;
  uint32_t _pad1 = 0;
  uint32_t _pad2 = 0;
};
static_assert(sizeof(MtplxMoeAffineDescHost) == 48);

struct MtplxGdnTreeDescHost {
  uint32_t batch_size = 1;
  uint32_t num_heads = 0;
  uint32_t num_k_heads = 0;
  uint32_t dv = 0;
  uint32_t dk = 0;
  uint32_t num_nodes = 0;
  uint32_t max_accepted = 32;
  uint32_t flags = 0;
  uint32_t split_k = 1;
  uint32_t _pad0 = 0;
  uint32_t _pad1 = 0;
  uint32_t _pad2 = 0;
};
static_assert(sizeof(MtplxGdnTreeDescHost) == 48);

struct MtplxHcDecodeDescHost {
  uint32_t num_rows = 0;
  uint32_t hc_count = 0;
  uint32_t hidden_dim = 0;
  float rms_eps = 1e-6f;
  uint32_t flags = 0;
  uint32_t io_is_bf16 = 0;
  uint32_t split_h = 1;
  uint32_t _pad0 = 0;
};
static_assert(sizeof(MtplxHcDecodeDescHost) == 32);

struct MtplxSmodeKvRotDescHost {
  uint32_t num_q_heads = 0;
  uint32_t num_kv_heads = 0;
  uint32_t head_dim = 128;
  uint32_t quant_len = 0;
  uint32_t fp16_tail_len = 0;
  uint32_t q_len = 1;
  uint32_t page_size = 0;
  uint32_t group_size = 64;
  float softmax_scale = 0.0883883476f;
  uint32_t tail_is_bf16 = 0;
  uint32_t causal = 1;
  uint32_t num_splits = 1;
};
static_assert(sizeof(MtplxSmodeKvRotDescHost) == 48);

struct MtplxSmodeGdnDvDescHost {
  uint32_t batch_size = 1;
  uint32_t num_heads = 0;
  uint32_t dv = 0;
  uint32_t dk = 0;
  uint32_t bits = 8;
  uint32_t state_dtype = 0;
  uint32_t _pad0 = 0;
  uint32_t _pad1 = 0;
};
static_assert(sizeof(MtplxSmodeGdnDvDescHost) == 32);

struct MtplxSmodeW4A8DescHost {
  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t K = 0;
  uint32_t w_bits = 4;
  uint32_t group_size = 64;
  uint32_t xor_recentered = 1;
  uint32_t io_dtype = 0;
  uint32_t split_k = 1;
};
static_assert(sizeof(MtplxSmodeW4A8DescHost) == 32);

// ---------------------------------------------------------------------------
// Direct pure-Metal dispatch & round descriptors
// ---------------------------------------------------------------------------

struct V3BufferBinding {
  uint32_t index = 0;
  mx::array array{0};  // Retained in FlightSlot::owned_arrays through last GPU consumer.
  bool has_array = false;
  id<MTLBuffer> raw_buffer = nil;
  uint64_t offset = 0;
  uint64_t length = 0;
  mtplx::v3_abi::AccessKind access = mtplx::v3_abi::AccessKind::kRead;
};

struct V3InlineBinding {
  uint32_t index = 0;
  std::vector<uint8_t> bytes;
};

struct V3TgMemoryBinding {
  uint32_t index = 0;
  uint64_t length = 0;
};

struct V3DispatchStep {
  std::string pso_key;
  id<MTLComputePipelineState> pso = nil;
  std::vector<V3BufferBinding> buffers;
  std::vector<V3InlineBinding> inlines;
  std::vector<V3TgMemoryBinding> tg_memory;
  uint64_t grid[3] = {1, 1, 1};
  uint32_t group[3] = {1, 1, 1};
  bool dispatch_threads = false;
  id<MTLBuffer> indirect_buffer = nil;
  uint64_t indirect_offset = 0;
  bool barrier_before = false;
};

// Zero-Python C++ per-row grammar logit mask callback (ready for llguidance FFI).
// Writes bitmask words for row `row_index` (bit v&31 of word v>>5 == 1 => token v allowed).
// Return true if the mask was populated for this row.
using V3GrammarMaskCallback = bool (*)(
    const mtplx::v3_abi::RoundSlotInputABI* slot,
    uint32_t row_index,
    uint32_t* mask_words_out,
    uint32_t vocab_words,
    void* user_ctx);

struct V3KvTreeCommitSpec {
  bool enabled = false;
  mx::array keys{0};
  mx::array values{0};
  mx::array new_k{0};
  mx::array new_v{0};
  bool has_page_map = false;
  mx::array page_map{0};
  bool is_ring = false;
  uint32_t page_size_tokens = 0;
  uint32_t elem_bytes = 2;  // 2 (FP16/BF16) or 4 (FP32)
};

struct V3GdnTreeCommitSpec {
  bool enabled = false;
  std::string commit_pso_key;
  mx::array s_state{0};
  mx::array k_buf{0};
  mx::array v_buf{0};
  mx::array decay_buf{0};
  mx::array beta_buf{0};
  MtplxGdnTreeDescHost desc{};
};

struct V3GrammarMaskSpec {
  bool enabled = false;
  mx::array logits{0};  // [width, vocab_size] FP32, FP16, or BF16
  uint32_t vocab_size = 0;
  uint32_t dtype_code = 2;  // 0: BF16, 1: FP16, 2: FP32
};

struct V3GridPlan {
  uint32_t split_factor = 1;  // split_k / split_h / num_splits
  uint64_t primary_grid[3] = {1, 1, 1};
  uint32_t primary_group[3] = {1, 1, 1};
  bool needs_reduce = false;
  uint64_t reduce_grid[3] = {1, 1, 1};
  uint32_t reduce_group[3] = {1, 1, 1};
  uint64_t total_threadgroups = 0;
  uint32_t target_min_tgs = 0;
};

struct V3RoundTiming {
  uint64_t cb0_encode_ns = 0;
  uint64_t cb1_encode_ns = 0;
  uint64_t overlap_encode_ns = 0;
  uint64_t cb0_gpu_ns = 0;
  uint64_t cb1_gpu_ns = 0;
  uint64_t cb_gap_ns = 0;
  uint64_t wall_ns = 0;
  uint64_t cb0_epoch = 0;
  uint64_t cb1_epoch = 0;
  uint32_t dispatches_cb0 = 0;
  uint32_t dispatches_cb1 = 0;
  uint32_t grammar_rows_masked = 0;
};

struct V3RoundExecutionResult {
  std::string error;
  mtplx::v3_abi::FlightStatus status = mtplx::v3_abi::FlightStatus::kPending;
  mtplx::v3_abi::DispatchFlightABI flight_abi{};
  mtplx::v3_abi::DecisionCommitABI commit_abi{};
  mtplx::v3_abi::RuntimeReceiptABI receipt_abi{};
  V3RoundTiming timing{};
};

struct V3CrossQueueProbeResult {
  bool passed = false;
  std::string detail;
  bool fast_q2_completed_first = false;
  bool wait_timed_out_while_q1_in_flight = false;
  bool q1_still_zero_at_timeout = false;
  bool wait_succeeded_after_q1_released = false;
  uint32_t q1_written_value = 0;
  uint32_t q2_written_value = 0;
  uint32_t own_queue_copied_value = 0;
  size_t own_queues_during = 0;
  size_t external_in_flight_at_timeout = 0;
};

class V3RoundBuilder {
 public:
  V3RoundBuilder(
      std::shared_ptr<V3MetalRegistry> registry,
      const mtplx::v3_abi::ExecutionProfileABI& profile);
  ~V3RoundBuilder();

  std::string init();
  void close();  // Drains active flights and unregisters owned command queue.
  bool is_open() const {
    return queue_ != nil;
  }

  std::shared_ptr<V3MetalRegistry> registry() const {
    return registry_;
  }
  const mtplx::v3_abi::ExecutionProfileABI& profile() const {
    return profile_;
  }
  void set_profile(const mtplx::v3_abi::ExecutionProfileABI& profile);

  // Zero-Python C++ grammar mask callback registration (llguidance C++ FFI ready).
  void set_grammar_callback(V3GrammarMaskCallback fn, void* user_ctx);
  void set_grammar_row_masks(std::vector<std::vector<uint32_t>> row_masks);
  void clear_grammar_callback();

  // Warm built-in pure-Metal helper kernels (grammar mask + tree-path KV commit)
  // before set_serving_mode(true) so pipelines_created_while_serving() stays 0.
  std::string warm_builtin_kernels(const std::string& model_id = "");

  // Direct single-kernel dispatch on the single ordered owner queue.
  std::string dispatch_single(
      const V3DispatchStep& step,
      uint64_t timeout_ns,
      V3RoundTiming* timing_out);

  // Ordered 2-CB overlapped round execution:
  //   CB0: draft dispatches -> signals order_event_ -> commits immediately.
  //   Overlap window (CPU while GPU runs CB0): C++ grammar callback + CB1 encoding.
  //   CB1: waits on order_event_ -> verify dispatches -> optional GPU grammar mask ->
  //        optional explicit tree-path KV & GDN commits via DecisionCommitABI::path_row_indices[32] ->
  //        signals order_event_ -> commits.
  V3RoundExecutionResult execute_two_cb_round(
      const mtplx::v3_abi::RoundSlotInputABI& slot,
      const mtplx::v3_abi::DecisionCommitABI& commit_in,
      const std::vector<V3DispatchStep>& cb0_steps,
      const std::vector<V3DispatchStep>& cb1_steps,
      const V3GrammarMaskSpec& grammar_spec,
      const V3KvTreeCommitSpec& kv_commit,
      const V3GdnTreeCommitSpec& gdn_commit,
      bool cancel_after_cb0,
      uint64_t timeout_ns);

  // Runtime grid scaling planner for M1-M5 and M5 Ultra dual-die (80-160+ TGs).
  V3GridPlan plan_moe_affine_grid(
      const MtplxMoeAffineDescHost& desc,
      bool is_decode_gemv,
      uint32_t max_m_tiles = 1,
      uint32_t override_cores = 0) const;
  V3GridPlan plan_gdn_tree_grid(
      const MtplxGdnTreeDescHost& desc,
      uint32_t override_cores = 0) const;
  V3GridPlan plan_hc_pre_mix_grid(
      const MtplxHcDecodeDescHost& desc,
      uint32_t override_cores = 0) const;
  V3GridPlan plan_smode_kv_rot_grid(
      const MtplxSmodeKvRotDescHost& desc,
      uint32_t override_cores = 0) const;

  // Real Metal GPU cross-queue stale-completion guard + ordered shared-event handoff probe.
  V3CrossQueueProbeResult run_cross_queue_order_probe(uint64_t wait_timeout_ms = 10);

  mtplx::v3_abi::RuntimeReceiptABI receipt() const;
  void record_decline(uint32_t reason_code, const std::string& reason_label);

 private:
  static constexpr size_t kRingSize = 2;

  struct FlightSlot {
    std::mutex mutex;
    uint32_t flight_id = 0;
    bool active = false;
    bool quarantined = false;
    id<MTLCommandBuffer> cb0 = nil;
    id<MTLCommandBuffer> cb1 = nil;
    dispatch_semaphore_t done = nil;
    std::vector<mx::array> owned_arrays;
    std::vector<id<MTLBuffer>> owned_buffers;
    std::vector<std::vector<uint8_t>> owned_inline_blobs;
    uint64_t cb0_epoch = 0;
    uint64_t cb1_epoch = 0;

    void release_resources_locked();
  };

  struct BuiltinGrammarState {
    std::vector<std::vector<uint32_t>> row_masks;
  };
  static bool builtin_grammar_mask_fn(
      const mtplx::v3_abi::RoundSlotInputABI* slot,
      uint32_t row_index,
      uint32_t* mask_words_out,
      uint32_t vocab_words,
      void* user_ctx);

  uint32_t target_min_tgs(uint32_t override_cores) const;
  std::string encode_steps_into_cb(
      id<MTLCommandBuffer> cb,
      const std::vector<V3DispatchStep>& steps,
      FlightSlot& slot,
      mtplx::v3_abi::DispatchFlightABI* flight_abi,
      uint32_t* dispatches_out);
  void refresh_receipt_locked();

  std::shared_ptr<V3MetalRegistry> registry_;
  mtplx::v3_abi::ExecutionProfileABI profile_{};
  mtplx::v3_abi::RuntimeReceiptABI receipt_{};

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLEvent> gpu_order_event_ = nil;        // Fast device-local GPU event for CB0 -> CB1 ordering
  id<MTLSharedEvent> shared_event_ = nil;     // Host-visible shared event for cross-process / epoch probes
  uint64_t next_epoch_ = 0;
  uint32_t next_flight_id_ = 0;

  FlightSlot ring_[kRingSize];
  size_t ring_cursor_ = 0;

  mutable std::mutex mutex_;
  V3GrammarMaskCallback grammar_cb_ = nullptr;
  void* grammar_ctx_ = nullptr;
  BuiltinGrammarState builtin_grammar_;

  std::string grammar_mask_pso_key_;
  std::string kv_tree_commit_pso_key_;
};

}  // namespace mtplx_engine
