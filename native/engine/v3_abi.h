// MTPLX v3 Frozen Six-Contract Binary ABI (C1-C6).
//
// Pure C++20 POD declarations shared between the native Metal execution engine
// and Python ctypes/nanobind wrappers (mtplx/engine/contracts.py).
//
// Invariants:
// - Every struct is standard-layout, trivially copyable, 8-byte aligned, with
//   explicit padding and static_assert(sizeof(...)) + static_assert(offsetof(...))
//   checks verified against Python ctypes layout in CPU tests.
// - No Objective-C++ or Metal framework headers are required here so the header
//   compiles cleanly in pure C++20 and ObjC++20 alike.
// - ComputeMode (C1) is immutable for the lifetime of a loaded model view.
// - DecisionCommitABI (C4) carries ordered per-slot path row indices rather than
//   a bare scalar accepted count, supporting arbitrary tree and chain commits.

#ifndef MTPLX_ENGINE_V3_ABI_H
#define MTPLX_ENGINE_V3_ABI_H

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mtplx::v3_abi {

inline constexpr uint32_t kAbiVersion = 1u;
inline constexpr uint32_t kNativeApiVersion = 2u;
inline constexpr uint32_t kBankSchemaVersion = 3u;
inline constexpr uint32_t kProfileDigestBytes = 32u;
inline constexpr uint32_t kMaxPathRows = 32u;
inline constexpr uint32_t kMaxDeclineReasonBytes = 24u;

// ---------------------------------------------------------------------- enums

enum class ComputeMode : uint8_t {
  kLossless = 0,
  kSmodeStandard = 1,
  kSmodeExtreme = 2,
};

enum class ChipTier : uint8_t {
  kUnknown = 0,
  kM1M2 = 1,
  kM3M4 = 2,
  kM5Nax = 3,
};

enum class KvLayout : uint8_t {
  kTokenMajor = 0,
  kDimMajorV = 1,
  kTieredRot8 = 2,
  kTieredRotK5V4 = 3,
  kTieredRotK4V4 = 4,
  kQsaSymInt8 = 5,
};

enum class WeightCodec : uint8_t {
  kDenseBf16 = 0,
  kDenseFp16 = 1,
  kAffineQ4 = 2,
  kAffineQ5 = 3,
  kAffineQ6 = 4,
  kAffineQ8 = 5,
  kAffineQ2 = 6,
  kAffineQ3 = 7,
  kTernary2b = 8,
  kMxfp8 = 9,
  kMxfp4 = 10,
  kNvfp4 = 11,
};

enum class ActivationDtype : uint8_t {
  kBfloat16 = 0,
  kFloat16 = 1,
  kFloat32 = 2,
};

enum class AccessKind : uint8_t {
  kNone = 0,
  kRead = 1,
  kWrite = 2,
  kReadWrite = 3,
  kAlias = 4,
};

enum class FlightStatus : uint8_t {
  kPending = 0,
  kEncoded = 1,
  kSubmitted = 2,
  kCompleted = 3,
  kCancelled = 4,
  kError = 5,
  kTimeout = 6,
};

enum class ProposalSource : uint8_t {
  kNone = 0,
  kMtpChain = 1,
  kMtpTree = 2,
  kLookupCopy = 3,
  kBlockDraft = 4,
  kMixed = 5,
};

enum class StopReason : uint8_t {
  kNone = 0,
  kEos = 1,
  kMaxTokens = 2,
  kStopString = 3,
  kToolCallEnd = 4,
  kRepetitionStop = 5,
  kGrammarComplete = 6,
  kCancelled = 7,
  kError = 8,
  kMemoryStop = 9,
};

enum class StorageBackend : uint8_t {
  kOrdinaryPaged = 0,
  kPlacementSparse = 1,
};

enum class EnergySource : uint8_t {
  kUnavailable = 0,
  kPowermetrics = 1,
  kIoreport = 2,
};

// Profile flags (C1 ExecutionProfileABI::flags)
inline constexpr uint32_t kProfileFlagTieWordEmbeddings = 1u << 0;
inline constexpr uint32_t kProfileFlagHasVisionTower = 1u << 1;
inline constexpr uint32_t kProfileFlagHasPle = 1u << 2;
inline constexpr uint32_t kProfileFlagGdnGateSilu = 1u << 3;
inline constexpr uint32_t kProfileFlagMropeInterleaved = 1u << 4;
inline constexpr uint32_t kProfileFlagCoarseDraftVocab = 1u << 5;

// Round slot input flags (C2 RoundSlotInputABI::flags)
inline constexpr uint32_t kSlotFlagSampled = 1u << 0;
inline constexpr uint32_t kSlotFlagHasGrammar = 1u << 1;
inline constexpr uint32_t kSlotFlagHasImageHistory = 1u << 2;
inline constexpr uint32_t kSlotFlagHasStopStrings = 1u << 3;
inline constexpr uint32_t kSlotFlagLogprobsEnabled = 1u << 4;
inline constexpr uint32_t kSlotFlagSteeringEnabled = 1u << 5;
inline constexpr uint32_t kSlotFlagLookupCopyActive = 1u << 6;

// Dispatch flight flags (C3 DispatchFlightABI::flags)
inline constexpr uint32_t kFlightFlagOrderedSharedEvent = 1u << 0;
inline constexpr uint32_t kFlightFlagOwnsMlxRefs = 1u << 1;
inline constexpr uint32_t kFlightFlagQuarantinedOnError = 1u << 2;

// Decision law flags (C4 DecisionCommitABI::law_flags)
inline constexpr uint32_t kLawFlagSelectedBeforeDraw = 1u << 0;
inline constexpr uint32_t kLawFlagFullTargetResidual = 1u << 1;
inline constexpr uint32_t kLawFlagPointMassCopy = 1u << 2;
inline constexpr uint32_t kLawFlagFp64Confirmed = 1u << 3;

// Commit publication flags (C4 DecisionCommitABI::flags)
inline constexpr uint32_t kCommitFlagAtomicAllLeaves = 1u << 0;
inline constexpr uint32_t kCommitFlagUndoRequired = 1u << 1;

// ------------------------------------------------ C1: ExecutionProfileABI

struct alignas(8) ExecutionProfileABI {
  uint32_t abi_version;
  uint32_t schema_version;
  uint32_t model_type_id;
  uint8_t compute_mode;
  uint8_t kv_layout;
  uint8_t weight_codec;
  uint8_t activation_dtype;

  uint32_t hidden_size;
  uint32_t num_layers;
  uint32_t num_attention_layers;
  uint32_t num_recurrent_layers;
  uint32_t num_attention_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t vocab_size;

  uint32_t linear_key_heads;
  uint32_t linear_value_heads;
  uint32_t linear_key_dim;
  uint32_t linear_value_dim;
  uint32_t conv_kernel_dim;

  uint32_t hc_count;
  uint32_t hc_lowrank;

  uint32_t num_experts;
  uint32_t experts_per_tok;
  uint32_t moe_intermediate_size;
  uint32_t mlp_intermediate_size;

  uint32_t indexer_n_heads;
  uint32_t indexer_kv_heads;
  uint32_t indexer_head_dim;
  uint32_t indexer_budget;
  uint32_t indexer_compress_ratio;

  uint32_t mtp_layers;
  uint32_t vision_start_id;
  uint32_t vision_end_id;
  uint32_t image_pad_id;
  uint32_t video_pad_id;
  uint32_t flags;
  uint32_t kv_page_size;
  uint32_t reserved0;

  uint8_t profile_digest[kProfileDigestBytes];
};

static_assert(std::is_standard_layout_v<ExecutionProfileABI>);
static_assert(std::is_trivially_copyable_v<ExecutionProfileABI>);
static_assert(alignof(ExecutionProfileABI) == 8);
static_assert(sizeof(ExecutionProfileABI) == 176);
static_assert(offsetof(ExecutionProfileABI, abi_version) == 0);
static_assert(offsetof(ExecutionProfileABI, schema_version) == 4);
static_assert(offsetof(ExecutionProfileABI, model_type_id) == 8);
static_assert(offsetof(ExecutionProfileABI, compute_mode) == 12);
static_assert(offsetof(ExecutionProfileABI, kv_layout) == 13);
static_assert(offsetof(ExecutionProfileABI, weight_codec) == 14);
static_assert(offsetof(ExecutionProfileABI, activation_dtype) == 15);
static_assert(offsetof(ExecutionProfileABI, hidden_size) == 16);
static_assert(offsetof(ExecutionProfileABI, num_layers) == 20);
static_assert(offsetof(ExecutionProfileABI, num_attention_layers) == 24);
static_assert(offsetof(ExecutionProfileABI, num_recurrent_layers) == 28);
static_assert(offsetof(ExecutionProfileABI, num_attention_heads) == 32);
static_assert(offsetof(ExecutionProfileABI, num_kv_heads) == 36);
static_assert(offsetof(ExecutionProfileABI, head_dim) == 40);
static_assert(offsetof(ExecutionProfileABI, vocab_size) == 44);
static_assert(offsetof(ExecutionProfileABI, linear_key_heads) == 48);
static_assert(offsetof(ExecutionProfileABI, linear_value_heads) == 52);
static_assert(offsetof(ExecutionProfileABI, linear_key_dim) == 56);
static_assert(offsetof(ExecutionProfileABI, linear_value_dim) == 60);
static_assert(offsetof(ExecutionProfileABI, conv_kernel_dim) == 64);
static_assert(offsetof(ExecutionProfileABI, hc_count) == 68);
static_assert(offsetof(ExecutionProfileABI, hc_lowrank) == 72);
static_assert(offsetof(ExecutionProfileABI, num_experts) == 76);
static_assert(offsetof(ExecutionProfileABI, experts_per_tok) == 80);
static_assert(offsetof(ExecutionProfileABI, moe_intermediate_size) == 84);
static_assert(offsetof(ExecutionProfileABI, mlp_intermediate_size) == 88);
static_assert(offsetof(ExecutionProfileABI, indexer_n_heads) == 92);
static_assert(offsetof(ExecutionProfileABI, indexer_kv_heads) == 96);
static_assert(offsetof(ExecutionProfileABI, indexer_head_dim) == 100);
static_assert(offsetof(ExecutionProfileABI, indexer_budget) == 104);
static_assert(offsetof(ExecutionProfileABI, indexer_compress_ratio) == 108);
static_assert(offsetof(ExecutionProfileABI, mtp_layers) == 112);
static_assert(offsetof(ExecutionProfileABI, vision_start_id) == 116);
static_assert(offsetof(ExecutionProfileABI, vision_end_id) == 120);
static_assert(offsetof(ExecutionProfileABI, image_pad_id) == 124);
static_assert(offsetof(ExecutionProfileABI, video_pad_id) == 128);
static_assert(offsetof(ExecutionProfileABI, flags) == 132);
static_assert(offsetof(ExecutionProfileABI, kv_page_size) == 136);
static_assert(offsetof(ExecutionProfileABI, reserved0) == 140);
static_assert(offsetof(ExecutionProfileABI, profile_digest) == 144);

// -------------------------------------------------- C2: RoundSlotInputABI

struct alignas(8) RoundSlotInputABI {
  uint32_t abi_version;
  uint32_t slot_id;
  uint64_t generation;

  int32_t row_id;
  int32_t parent_id;
  uint32_t depth;
  uint32_t committed_base_offset;

  uint32_t width;
  uint32_t kept_count;
  uint32_t capacity;
  uint32_t offset;
  int32_t rope_delta;
  uint32_t batch_size;

  uint64_t page_map_ptr;
  uint32_t page_map_len;
  uint32_t page_size_tokens;
  uint64_t kv_token_stride;
  uint64_t kv_head_stride;

  uint64_t grammar_mask_ptr;
  uint32_t grammar_mask_stride;
  uint32_t grammar_vocab_words;

  uint64_t rng_seed;
  uint64_t rng_position;
  uint32_t rng_draw;
  uint32_t max_output_tokens;

  uint32_t emitted_tokens;
  uint32_t stop_token_count;
  uint64_t stop_tokens_ptr;
  uint64_t positions_ptr;
  uint64_t media_spans_ptr;
  uint32_t media_span_count;
  uint32_t flags;
};

static_assert(std::is_standard_layout_v<RoundSlotInputABI>);
static_assert(std::is_trivially_copyable_v<RoundSlotInputABI>);
static_assert(alignof(RoundSlotInputABI) == 8);
static_assert(sizeof(RoundSlotInputABI) == 168);
static_assert(offsetof(RoundSlotInputABI, abi_version) == 0);
static_assert(offsetof(RoundSlotInputABI, slot_id) == 4);
static_assert(offsetof(RoundSlotInputABI, generation) == 8);
static_assert(offsetof(RoundSlotInputABI, row_id) == 16);
static_assert(offsetof(RoundSlotInputABI, parent_id) == 20);
static_assert(offsetof(RoundSlotInputABI, depth) == 24);
static_assert(offsetof(RoundSlotInputABI, committed_base_offset) == 28);
static_assert(offsetof(RoundSlotInputABI, width) == 32);
static_assert(offsetof(RoundSlotInputABI, kept_count) == 36);
static_assert(offsetof(RoundSlotInputABI, capacity) == 40);
static_assert(offsetof(RoundSlotInputABI, offset) == 44);
static_assert(offsetof(RoundSlotInputABI, rope_delta) == 48);
static_assert(offsetof(RoundSlotInputABI, batch_size) == 52);
static_assert(offsetof(RoundSlotInputABI, page_map_ptr) == 56);
static_assert(offsetof(RoundSlotInputABI, page_map_len) == 64);
static_assert(offsetof(RoundSlotInputABI, page_size_tokens) == 68);
static_assert(offsetof(RoundSlotInputABI, kv_token_stride) == 72);
static_assert(offsetof(RoundSlotInputABI, kv_head_stride) == 80);
static_assert(offsetof(RoundSlotInputABI, grammar_mask_ptr) == 88);
static_assert(offsetof(RoundSlotInputABI, grammar_mask_stride) == 96);
static_assert(offsetof(RoundSlotInputABI, grammar_vocab_words) == 100);
static_assert(offsetof(RoundSlotInputABI, rng_seed) == 104);
static_assert(offsetof(RoundSlotInputABI, rng_position) == 112);
static_assert(offsetof(RoundSlotInputABI, rng_draw) == 120);
static_assert(offsetof(RoundSlotInputABI, max_output_tokens) == 124);
static_assert(offsetof(RoundSlotInputABI, emitted_tokens) == 128);
static_assert(offsetof(RoundSlotInputABI, stop_token_count) == 132);
static_assert(offsetof(RoundSlotInputABI, stop_tokens_ptr) == 136);
static_assert(offsetof(RoundSlotInputABI, positions_ptr) == 144);
static_assert(offsetof(RoundSlotInputABI, media_spans_ptr) == 152);
static_assert(offsetof(RoundSlotInputABI, media_span_count) == 160);
static_assert(offsetof(RoundSlotInputABI, flags) == 164);

// -------------------------------------------------- C3: DispatchFlightABI

struct alignas(8) BufferExtentABI {
  uint64_t buffer_handle;
  uint64_t offset_bytes;
  uint64_t length_bytes;
  uint32_t binding_index;
  uint8_t access_kind;
  uint8_t dtype_code;
  uint16_t alias_group;
};

static_assert(std::is_standard_layout_v<BufferExtentABI>);
static_assert(std::is_trivially_copyable_v<BufferExtentABI>);
static_assert(alignof(BufferExtentABI) == 8);
static_assert(sizeof(BufferExtentABI) == 32);
static_assert(offsetof(BufferExtentABI, buffer_handle) == 0);
static_assert(offsetof(BufferExtentABI, offset_bytes) == 8);
static_assert(offsetof(BufferExtentABI, length_bytes) == 16);
static_assert(offsetof(BufferExtentABI, binding_index) == 24);
static_assert(offsetof(BufferExtentABI, access_kind) == 28);
static_assert(offsetof(BufferExtentABI, dtype_code) == 29);
static_assert(offsetof(BufferExtentABI, alias_group) == 30);

struct alignas(8) DispatchFlightABI {
  uint32_t abi_version;
  uint32_t flight_id;
  uint64_t producer_epoch;
  uint64_t consumer_epoch;

  uint64_t extents_ptr;
  uint32_t extent_count;
  uint32_t read_extent_count;
  uint32_t write_extent_count;
  uint32_t alias_extent_count;

  uint64_t grid_size[3];
  uint32_t threadgroup_size[3];
  uint32_t dynamic_tg_bytes;

  uint64_t indirect_args_ptr;
  uint64_t indirect_args_offset;
  uint64_t scratch_bytes;

  uint8_t chip_tier;
  uint8_t status;
  uint8_t is_indirect;
  uint8_t cb_count;
  int32_t error_code;
  uint32_t kernel_id;
  uint32_t flags;
};

static_assert(std::is_standard_layout_v<DispatchFlightABI>);
static_assert(std::is_trivially_copyable_v<DispatchFlightABI>);
static_assert(alignof(DispatchFlightABI) == 8);
static_assert(sizeof(DispatchFlightABI) == 128);
static_assert(offsetof(DispatchFlightABI, abi_version) == 0);
static_assert(offsetof(DispatchFlightABI, flight_id) == 4);
static_assert(offsetof(DispatchFlightABI, producer_epoch) == 8);
static_assert(offsetof(DispatchFlightABI, consumer_epoch) == 16);
static_assert(offsetof(DispatchFlightABI, extents_ptr) == 24);
static_assert(offsetof(DispatchFlightABI, extent_count) == 32);
static_assert(offsetof(DispatchFlightABI, read_extent_count) == 36);
static_assert(offsetof(DispatchFlightABI, write_extent_count) == 40);
static_assert(offsetof(DispatchFlightABI, alias_extent_count) == 44);
static_assert(offsetof(DispatchFlightABI, grid_size) == 48);
static_assert(offsetof(DispatchFlightABI, threadgroup_size) == 72);
static_assert(offsetof(DispatchFlightABI, dynamic_tg_bytes) == 84);
static_assert(offsetof(DispatchFlightABI, indirect_args_ptr) == 88);
static_assert(offsetof(DispatchFlightABI, indirect_args_offset) == 96);
static_assert(offsetof(DispatchFlightABI, scratch_bytes) == 104);
static_assert(offsetof(DispatchFlightABI, chip_tier) == 112);
static_assert(offsetof(DispatchFlightABI, status) == 113);
static_assert(offsetof(DispatchFlightABI, is_indirect) == 114);
static_assert(offsetof(DispatchFlightABI, cb_count) == 115);
static_assert(offsetof(DispatchFlightABI, error_code) == 116);
static_assert(offsetof(DispatchFlightABI, kernel_id) == 120);
static_assert(offsetof(DispatchFlightABI, flags) == 124);

// -------------------------------------------------- C4: DecisionCommitABI

struct alignas(8) DecisionCommitABI {
  uint32_t abi_version;
  uint32_t slot_id;
  uint64_t generation;

  uint32_t path_len;
  uint8_t proposal_source;
  uint8_t stop_reason;
  uint8_t has_bonus_token;
  uint8_t reserved0;

  int16_t path_row_indices[kMaxPathRows];

  uint32_t proposal_support_size;
  uint32_t target_support_size;
  float proposal_temperature;
  float proposal_top_p;
  uint32_t proposal_top_k;
  uint32_t law_flags;

  uint32_t consumed_input_count;
  uint32_t emitted_output_count;
  uint32_t accepted_draft_count;
  int32_t bonus_token_id;
  int32_t pending_input_token_id;
  uint32_t rng_draw_advance;
  uint64_t rng_position_after;

  uint64_t kv_pub_epoch;
  uint64_t gdn_pub_epoch;
  uint64_t qsa_tail_mirror_pub_epoch;
  uint64_t mtp_pub_epoch;
  uint64_t undo_snapshot_epoch;

  uint32_t committed_offset_after;
  uint32_t flags;
};

static_assert(std::is_standard_layout_v<DecisionCommitABI>);
static_assert(std::is_trivially_copyable_v<DecisionCommitABI>);
static_assert(alignof(DecisionCommitABI) == 8);
static_assert(sizeof(DecisionCommitABI) == 192);
static_assert(offsetof(DecisionCommitABI, abi_version) == 0);
static_assert(offsetof(DecisionCommitABI, slot_id) == 4);
static_assert(offsetof(DecisionCommitABI, generation) == 8);
static_assert(offsetof(DecisionCommitABI, path_len) == 16);
static_assert(offsetof(DecisionCommitABI, proposal_source) == 20);
static_assert(offsetof(DecisionCommitABI, stop_reason) == 21);
static_assert(offsetof(DecisionCommitABI, has_bonus_token) == 22);
static_assert(offsetof(DecisionCommitABI, reserved0) == 23);
static_assert(offsetof(DecisionCommitABI, path_row_indices) == 24);
static_assert(offsetof(DecisionCommitABI, proposal_support_size) == 88);
static_assert(offsetof(DecisionCommitABI, target_support_size) == 92);
static_assert(offsetof(DecisionCommitABI, proposal_temperature) == 96);
static_assert(offsetof(DecisionCommitABI, proposal_top_p) == 100);
static_assert(offsetof(DecisionCommitABI, proposal_top_k) == 104);
static_assert(offsetof(DecisionCommitABI, law_flags) == 108);
static_assert(offsetof(DecisionCommitABI, consumed_input_count) == 112);
static_assert(offsetof(DecisionCommitABI, emitted_output_count) == 116);
static_assert(offsetof(DecisionCommitABI, accepted_draft_count) == 120);
static_assert(offsetof(DecisionCommitABI, bonus_token_id) == 124);
static_assert(offsetof(DecisionCommitABI, pending_input_token_id) == 128);
static_assert(offsetof(DecisionCommitABI, rng_draw_advance) == 132);
static_assert(offsetof(DecisionCommitABI, rng_position_after) == 136);
static_assert(offsetof(DecisionCommitABI, kv_pub_epoch) == 144);
static_assert(offsetof(DecisionCommitABI, gdn_pub_epoch) == 152);
static_assert(offsetof(DecisionCommitABI, qsa_tail_mirror_pub_epoch) == 160);
static_assert(offsetof(DecisionCommitABI, mtp_pub_epoch) == 168);
static_assert(offsetof(DecisionCommitABI, undo_snapshot_epoch) == 176);
static_assert(offsetof(DecisionCommitABI, committed_offset_after) == 184);
static_assert(offsetof(DecisionCommitABI, flags) == 188);

// ------------------------------------------------ C5: StorageAdmissionABI

struct alignas(8) StorageAdmissionABI {
  uint32_t abi_version;
  uint32_t bank_schema_version;
  uint8_t profile_digest[kProfileDigestBytes];

  uint8_t storage_backend;
  uint8_t compute_mode;
  uint8_t kv_layout;
  uint8_t admitted;

  uint32_t granted_lanes;
  uint32_t granted_context_tokens;
  uint32_t pre_reserved_pages;
  uint32_t cow_tail_pages;
  uint32_t page_size_tokens;

  uint64_t total_ram_bytes;
  uint64_t usable_engine_bytes;
  uint64_t resident_weights_bytes;
  uint64_t committed_kv_bytes;
  uint64_t committed_aux_bytes;
  uint64_t transient_peak_bytes;
  uint64_t os_headroom_bytes;
  uint64_t bank_budget_bytes;
  uint64_t visibility_epoch;
  uint64_t cow_tail_bytes;
  uint64_t coarse_draft_vocab_bytes;
  uint64_t gdn_undo_snapshot_bytes;
};

static_assert(std::is_standard_layout_v<StorageAdmissionABI>);
static_assert(std::is_trivially_copyable_v<StorageAdmissionABI>);
static_assert(alignof(StorageAdmissionABI) == 8);
static_assert(sizeof(StorageAdmissionABI) == 160);
static_assert(offsetof(StorageAdmissionABI, abi_version) == 0);
static_assert(offsetof(StorageAdmissionABI, bank_schema_version) == 4);
static_assert(offsetof(StorageAdmissionABI, profile_digest) == 8);
static_assert(offsetof(StorageAdmissionABI, storage_backend) == 40);
static_assert(offsetof(StorageAdmissionABI, compute_mode) == 41);
static_assert(offsetof(StorageAdmissionABI, kv_layout) == 42);
static_assert(offsetof(StorageAdmissionABI, admitted) == 43);
static_assert(offsetof(StorageAdmissionABI, granted_lanes) == 44);
static_assert(offsetof(StorageAdmissionABI, granted_context_tokens) == 48);
static_assert(offsetof(StorageAdmissionABI, pre_reserved_pages) == 52);
static_assert(offsetof(StorageAdmissionABI, cow_tail_pages) == 56);
static_assert(offsetof(StorageAdmissionABI, page_size_tokens) == 60);
static_assert(offsetof(StorageAdmissionABI, total_ram_bytes) == 64);
static_assert(offsetof(StorageAdmissionABI, usable_engine_bytes) == 72);
static_assert(offsetof(StorageAdmissionABI, resident_weights_bytes) == 80);
static_assert(offsetof(StorageAdmissionABI, committed_kv_bytes) == 88);
static_assert(offsetof(StorageAdmissionABI, committed_aux_bytes) == 96);
static_assert(offsetof(StorageAdmissionABI, transient_peak_bytes) == 104);
static_assert(offsetof(StorageAdmissionABI, os_headroom_bytes) == 112);
static_assert(offsetof(StorageAdmissionABI, bank_budget_bytes) == 120);
static_assert(offsetof(StorageAdmissionABI, visibility_epoch) == 128);
static_assert(offsetof(StorageAdmissionABI, cow_tail_bytes) == 136);
static_assert(offsetof(StorageAdmissionABI, coarse_draft_vocab_bytes) == 144);
static_assert(offsetof(StorageAdmissionABI, gdn_undo_snapshot_bytes) == 152);

// -------------------------------------------------- C6: RuntimeReceiptABI

struct alignas(8) RuntimeReceiptABI {
  uint32_t abi_version;
  uint32_t engine_api_version;
  uint8_t engine_active;
  uint8_t compute_mode;
  uint8_t chip_tier;
  uint8_t energy_source;
  uint32_t engine_version_major;
  uint32_t engine_version_minor;
  uint32_t engine_version_patch;

  double native_round_pct;
  uint64_t total_rounds;
  uint64_t native_rounds;
  uint64_t decline_count;
  uint32_t top_decline_reason_code;
  uint32_t top_decline_reason_count;

  uint64_t admitted_bytes;
  uint64_t actual_peak_bytes;
  uint64_t prefix_matched_tokens;
  uint64_t prefix_restored_tokens;
  uint64_t prefix_recomputed_tokens;

  uint32_t compile_count;
  uint32_t rerecord_count;
  uint32_t pipelines_created_while_serving;
  uint32_t custom_metal_dispatches;
  uint32_t mlx_recorded_dispatches;
  uint32_t python_crossings;

  double energy_joules;
  uint8_t profile_digest[kProfileDigestBytes];
  char top_decline_reason[kMaxDeclineReasonBytes];
};

static_assert(std::is_standard_layout_v<RuntimeReceiptABI>);
static_assert(std::is_trivially_copyable_v<RuntimeReceiptABI>);
static_assert(alignof(RuntimeReceiptABI) == 8);
static_assert(sizeof(RuntimeReceiptABI) == 192);
static_assert(offsetof(RuntimeReceiptABI, abi_version) == 0);
static_assert(offsetof(RuntimeReceiptABI, engine_api_version) == 4);
static_assert(offsetof(RuntimeReceiptABI, engine_active) == 8);
static_assert(offsetof(RuntimeReceiptABI, compute_mode) == 9);
static_assert(offsetof(RuntimeReceiptABI, chip_tier) == 10);
static_assert(offsetof(RuntimeReceiptABI, energy_source) == 11);
static_assert(offsetof(RuntimeReceiptABI, engine_version_major) == 12);
static_assert(offsetof(RuntimeReceiptABI, engine_version_minor) == 16);
static_assert(offsetof(RuntimeReceiptABI, engine_version_patch) == 20);
static_assert(offsetof(RuntimeReceiptABI, native_round_pct) == 24);
static_assert(offsetof(RuntimeReceiptABI, total_rounds) == 32);
static_assert(offsetof(RuntimeReceiptABI, native_rounds) == 40);
static_assert(offsetof(RuntimeReceiptABI, decline_count) == 48);
static_assert(offsetof(RuntimeReceiptABI, top_decline_reason_code) == 56);
static_assert(offsetof(RuntimeReceiptABI, top_decline_reason_count) == 60);
static_assert(offsetof(RuntimeReceiptABI, admitted_bytes) == 64);
static_assert(offsetof(RuntimeReceiptABI, actual_peak_bytes) == 72);
static_assert(offsetof(RuntimeReceiptABI, prefix_matched_tokens) == 80);
static_assert(offsetof(RuntimeReceiptABI, prefix_restored_tokens) == 88);
static_assert(offsetof(RuntimeReceiptABI, prefix_recomputed_tokens) == 96);
static_assert(offsetof(RuntimeReceiptABI, compile_count) == 104);
static_assert(offsetof(RuntimeReceiptABI, rerecord_count) == 108);
static_assert(offsetof(RuntimeReceiptABI, pipelines_created_while_serving) == 112);
static_assert(offsetof(RuntimeReceiptABI, custom_metal_dispatches) == 116);
static_assert(offsetof(RuntimeReceiptABI, mlx_recorded_dispatches) == 120);
static_assert(offsetof(RuntimeReceiptABI, python_crossings) == 124);
static_assert(offsetof(RuntimeReceiptABI, energy_joules) == 128);
static_assert(offsetof(RuntimeReceiptABI, profile_digest) == 136);
static_assert(offsetof(RuntimeReceiptABI, top_decline_reason) == 168);

}  // namespace mtplx::v3_abi

#endif  // MTPLX_ENGINE_V3_ABI_H
