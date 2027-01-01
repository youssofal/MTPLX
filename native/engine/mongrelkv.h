#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mtplx::mongrelkv {

enum class Status {
    Ok = 0,
    Unsupported,
    SecurityError,
    ValidationError,
    CompatibilityError,
    IoError,
    InternalError,
};

enum class Format {
    Unknown = 0,
    Mkkv,
    Mhsp,
    Chsp,
};

enum class RopeStyle {
    Proportional = 0,
    NeoX = 1,
    Norm = 2,
    None = 3,
};

enum class StagingDType : uint8_t {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
};

struct ParsedBundleState;

struct BundlePolicy {
    std::string allowed_dir;
    std::string page_path;
    std::string manifest_path;  // empty => page_path + ".manifest.json"
    std::string raw_path;       // empty => <stem>.raw or page_path + ".raw"
    bool check_crc32 = false;
    uint32_t expected_crc32 = 0;
    std::string expected_sha256;
    std::vector<uint8_t> hmac_key;
    bool require_manifest = false;
    bool require_checksum = false;
    bool require_system_prompt_sha256 = false;
    std::string expected_system_prompt_sha256;
    bool require_base_fingerprint = false;
    std::string expected_vo_basis_sha256;
    bool check_is_oscar_rv_folded = false;
    bool expected_is_oscar_rv_folded = false;
    std::string expected_model_fingerprint;
    std::string expected_tokenizer_fingerprint;
    std::string expected_adapter_fingerprint;
    std::string expected_prefix_token_sha256;
    bool check_principal_scope = false;
    std::array<int64_t, 2> expected_principal_scope = {0, 0};
    bool check_min_policy_generation = false;
    uint64_t min_policy_generation = 0;
    bool check_min_transaction_generation = false;
    uint64_t min_transaction_generation = 0;
    bool check_valid_ts = false;
    int64_t current_unix_ts = 0;
    std::string tenant_id;
    uint32_t pos_offset = 0;
    size_t max_bytes = 0;  // 0 => canonical format ceiling
};

struct VerifiedBundle {
    Format format = Format::Unknown;
    // Legacy owned copy field (left empty by load_and_verify_confined(), which
    // transfers ownership zero-copy into page_owner / page_len / parsed_cache).
    std::vector<uint8_t> page_bytes;
    std::shared_ptr<const uint8_t> page_owner;
    size_t page_len = 0;
    std::shared_ptr<ParsedBundleState> parsed_cache;
    std::string page_sha256;
    std::string cache_salt;
    bool has_manifest = false;
    bool has_system_prompt_sha256 = false;
    std::string system_prompt_sha256;
    bool has_base_fingerprint = false;
    std::string vo_basis_sha256;
    bool is_oscar_rv_folded = false;
    bool has_captured_token_origin = false;
    uint32_t captured_token_origin = 0;
    bool has_enable_thinking = false;
    bool enable_thinking = false;

    const uint8_t* page_data() const noexcept {
        return page_owner ? page_owner.get() : page_bytes.data();
    }

    size_t page_size() const noexcept {
        return page_owner ? page_len : page_bytes.size();
    }
};

struct RopeRebaseConfig {
    RopeStyle style = RopeStyle::Proportional;
    size_t head_dim = 0;
    size_t rope_dim = 0;
    double rope_base = 10000.0;
    double freq_scale = 1.0;
    double ext_factor = 0.0;
    bool has_k_norm_after_rope = false;
    bool is_local_swa_layer = false;
    std::vector<double> freq_factors;
};

struct StagedMkkvLayer {
    uint16_t layer_id = 0;
    uint16_t head_dim = 0;
    bool is_global = false;
    StagingDType kv_dtype = StagingDType::F32;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<uint16_t> k_u16;
    std::vector<uint16_t> v_u16;
};

struct StagedMkkvPage {
    uint16_t version = 0;
    uint32_t scope = 0;
    uint32_t n_tokens = 0;
    uint16_t n_kv_heads = 0;
    bool has_local_layers = false;
    bool validated_by_stage = false;
    std::vector<StagedMkkvLayer> layers;
};

struct MkkvCacheSlot {
    uint32_t n_tokens = 0;
    uint16_t n_kv_heads = 0;
    uint16_t head_dim = 0;
    StagingDType kv_dtype = StagingDType::F32;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<uint16_t> k_u16;
    std::vector<uint16_t> v_u16;
};

struct StagedMhspLayer {
    uint16_t layer_id = 0;
    uint8_t layer_type = 0;
    uint8_t presence = 0;
    StagingDType kv_dtype = StagingDType::F32;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<uint16_t> k_u16;
    std::vector<uint16_t> v_u16;
    std::vector<float> indexer_ring_f32;
    std::vector<float> indexer_pooled_f32;
    std::vector<float> gdn_conv_f32;
    std::vector<float> gdn_state_f32;
};

struct StagedMhspPage {
    uint16_t version = 0;
    uint32_t n_pos = 0;
    uint32_t n_layers = 0;
    bool validated_by_stage = false;
    std::vector<StagedMhspLayer> layers;
    std::vector<float> ple_conv_f32;
    std::vector<int32_t> tok_hist;
    std::vector<float> last_h_nextn_f32;
};

struct MhspCacheSlot {
    uint8_t layer_type = 0;
    uint8_t presence = 0;
    uint32_t n_pos = 0;
    StagingDType kv_dtype = StagingDType::F32;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<uint16_t> k_u16;
    std::vector<uint16_t> v_u16;
    std::vector<float> indexer_ring_f32;
    std::vector<float> indexer_pooled_f32;
    std::vector<float> gdn_conv_f32;
    std::vector<float> gdn_state_f32;
};

struct StagedChspMambaLayer {
    std::vector<float> conv_state_f32;
    std::vector<float> ssm_state_f32;
};

struct StagedChspAttnLayer {
    StagingDType kv_dtype = StagingDType::F32;
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    std::vector<uint16_t> k_u16;
    std::vector<uint16_t> v_u16;
};

struct StagedChspPage {
    uint16_t version = 0;
    uint32_t n_pos = 0;
    bool validated_by_stage = false;
    std::vector<StagedChspMambaLayer> mamba_layers;
    std::vector<StagedChspAttnLayer> attn_layers;
    std::vector<float> last_hidden_f32;
};

struct ChspCacheTarget {
    uint32_t n_pos = 0;
    std::vector<StagedChspMambaLayer> mamba_layers;
    std::vector<StagedChspAttnLayer> attn_layers;
    std::vector<float> last_hidden_f32;
};

// Prefix-boundary guard for MTPLX's speculative/MTP rollback and sparse SWA
// isolation invariants. Ensures rollback never crosses into MongrelKV-injected
// prefix tokens and detects stale local SWA layer contamination.
class MtpPrefixBoundaryGuard {
public:
    Status arm(
        uint32_t injected_prefix_tokens,
        uint32_t total_prompt_tokens,
        std::vector<uint16_t> global_only_layers,
        std::string& err);

    Status advance_committed(uint32_t delta_tokens, std::string& err);

    Status validate_and_clamp_rollback(
        uint32_t requested_len,
        uint32_t& out_clamped_len,
        std::string& err) const;

    Status verify_swa_layer_clean(
        uint16_t layer_id,
        uint32_t observed_offset,
        bool expired_pre_window,
        std::string& err) const;

    void reset() noexcept;

    bool active() const noexcept { return active_; }
    uint32_t injected_prefix_tokens() const noexcept { return injected_prefix_tokens_; }
    uint32_t committed_tokens() const noexcept { return committed_tokens_; }

private:
    bool active_ = false;
    uint32_t injected_prefix_tokens_ = 0;
    uint32_t committed_tokens_ = 0;
    std::vector<uint16_t> global_only_layers_;
};

bool is_available() noexcept;

// Runtime-dispatched hardware-accelerated SHA-256 (x86_64 SHA-NI / ARM64 SHA2
// with portable fallback) and IEEE-802.3 CRC32 (x86_64 PCLMULQDQ / ARM64 CRC32
// with slicing-by-8 fallback).
void sha256_fast(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept;
uint32_t crc32_fast(const uint8_t* data, size_t len) noexcept;

Status load_and_verify_confined(
    const BundlePolicy& policy,
    VerifiedBundle& out,
    std::string& err);

Status escape_standard_cache_salt(
    std::string_view raw_salt,
    std::string& out,
    std::string& err);

Status rebase_mkkv_layer_keys(
    std::vector<float>& keys_f32,
    size_t n_vecs,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const RopeRebaseConfig& cfg,
    std::string& err);

// Two-phase atomic staging and commit helpers (Phase 1 decodes & validates
// completely into fresh staging buffers; Phase 2 atomically swaps into target).
// Prefer the VerifiedBundle overloads after load_and_verify_confined() to avoid
// re-parsing wire bytes, and pass StagingDType::F16 / Bf16 to avoid FP32
// host staging allocations.
Status stage_mkkv_page(
    const std::vector<uint8_t>& page_bytes,
    bool strict_bolt_geometry,
    size_t max_model_layers,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const std::optional<RopeRebaseConfig>& rope_cfg,
    StagedMkkvPage& out,
    std::string& err,
    StagingDType target_dtype = StagingDType::F32);

Status stage_mkkv_page(
    const VerifiedBundle& bundle,
    bool strict_bolt_geometry,
    size_t max_model_layers,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const std::optional<RopeRebaseConfig>& rope_cfg,
    StagedMkkvPage& out,
    std::string& err,
    StagingDType target_dtype = StagingDType::F32);

Status commit_staged_mkkv(
    StagedMkkvPage&& staged,
    std::unordered_map<uint16_t, MkkvCacheSlot>& target_slots,
    std::string& err,
    bool verify_finite = false);

Status stage_mhsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t max_model_layers,
    StagedMhspPage& out,
    std::string& err,
    StagingDType target_dtype = StagingDType::F32);

Status stage_mhsp_page(
    const VerifiedBundle& bundle,
    size_t max_model_layers,
    StagedMhspPage& out,
    std::string& err,
    StagingDType target_dtype = StagingDType::F32);

Status commit_staged_mhsp(
    StagedMhspPage&& staged,
    std::unordered_map<uint16_t, MhspCacheSlot>& target_slots,
    std::string& err,
    bool verify_finite = false);

Status stage_chsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagedChspPage& out,
    std::string& err,
    StagingDType target_dtype = StagingDType::F32);

Status stage_chsp_page(
    const VerifiedBundle& bundle,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagedChspPage& out,
    std::string& err,
    StagingDType target_dtype = StagingDType::F32);

Status commit_staged_chsp(
    StagedChspPage&& staged,
    ChspCacheTarget& target,
    std::string& err,
    bool verify_finite = false);

}  // namespace mtplx::mongrelkv
