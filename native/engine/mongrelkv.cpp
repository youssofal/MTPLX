#include "mongrelkv.h"

#ifndef MTPLX_HAS_MONGRELKV
#define MTPLX_HAS_MONGRELKV 0
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#if MTPLX_HAS_MONGRELKV
#define MONGRELKV_IMPLEMENTATION
#include <mongrelkv.h>
#endif

namespace mtplx::mongrelkv {

bool is_available() noexcept {
#if MTPLX_HAS_MONGRELKV
    return true;
#else
    return false;
#endif
}

Status MtpPrefixBoundaryGuard::arm(
    uint32_t injected_prefix_tokens,
    uint32_t total_prompt_tokens,
    std::vector<uint16_t> global_only_layers,
    std::string& err) {
    if (injected_prefix_tokens == 0) {
        err = "injected_prefix_tokens must be > 0";
        return Status::ValidationError;
    }
    if (total_prompt_tokens < injected_prefix_tokens) {
        err = "total_prompt_tokens must be >= injected_prefix_tokens";
        return Status::ValidationError;
    }
    active_ = true;
    injected_prefix_tokens_ = injected_prefix_tokens;
    committed_tokens_ = total_prompt_tokens;
    global_only_layers_ = std::move(global_only_layers);
    std::sort(global_only_layers_.begin(), global_only_layers_.end());
    global_only_layers_.erase(
        std::unique(global_only_layers_.begin(), global_only_layers_.end()),
        global_only_layers_.end());
    err.clear();
    return Status::Ok;
}

Status MtpPrefixBoundaryGuard::advance_committed(uint32_t delta_tokens, std::string& err) {
    if (!active_) {
        err = "MtpPrefixBoundaryGuard is not armed";
        return Status::ValidationError;
    }
    if (delta_tokens > std::numeric_limits<uint32_t>::max() - committed_tokens_) {
        err = "committed_tokens overflow";
        return Status::ValidationError;
    }
    committed_tokens_ += delta_tokens;
    err.clear();
    return Status::Ok;
}

Status MtpPrefixBoundaryGuard::validate_and_clamp_rollback(
    uint32_t requested_len,
    uint32_t& out_clamped_len,
    std::string& err) const {
    if (!active_) {
        out_clamped_len = requested_len;
        err.clear();
        return Status::Ok;
    }
    if (requested_len < injected_prefix_tokens_) {
        err = "refused MTP/speculative rollback below MongrelKV injected prefix boundary";
        return Status::ValidationError;
    }
    out_clamped_len = std::min(requested_len, committed_tokens_);
    err.clear();
    return Status::Ok;
}

Status MtpPrefixBoundaryGuard::verify_swa_layer_clean(
    uint16_t layer_id,
    uint32_t observed_offset,
    bool expired_pre_window,
    std::string& err) const {
    if (!active_) {
        err.clear();
        return Status::Ok;
    }
    const bool is_global = std::binary_search(
        global_only_layers_.begin(), global_only_layers_.end(), layer_id);
    if (!is_global && expired_pre_window && observed_offset != 0) {
        err = "local SWA layer retained stale pre-window state after MongrelKV injection";
        return Status::CompatibilityError;
    }
    err.clear();
    return Status::Ok;
}

void MtpPrefixBoundaryGuard::reset() noexcept {
    active_ = false;
    injected_prefix_tokens_ = 0;
    committed_tokens_ = 0;
    global_only_layers_.clear();
}

#if !MTPLX_HAS_MONGRELKV

Status load_and_verify_confined(
    const BundlePolicy& policy,
    VerifiedBundle& out,
    std::string& err) {
    (void)policy;
    (void)out;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status escape_standard_cache_salt(
    std::string_view raw_salt,
    std::string& out,
    std::string& err) {
    (void)raw_salt;
    (void)out;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status rebase_mkkv_layer_keys(
    std::vector<float>& keys_f32,
    size_t n_vecs,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const RopeRebaseConfig& cfg,
    std::string& err) {
    (void)keys_f32;
    (void)n_vecs;
    (void)pos_offset;
    (void)captured_token_origin;
    (void)cfg;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_mkkv_page(
    const std::vector<uint8_t>& page_bytes,
    bool strict_bolt_geometry,
    size_t max_model_layers,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const std::optional<RopeRebaseConfig>& rope_cfg,
    StagedMkkvPage& out,
    std::string& err) {
    (void)page_bytes;
    (void)strict_bolt_geometry;
    (void)max_model_layers;
    (void)pos_offset;
    (void)captured_token_origin;
    (void)rope_cfg;
    (void)out;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status commit_staged_mkkv(
    StagedMkkvPage&& staged,
    std::unordered_map<uint16_t, MkkvCacheSlot>& target_slots,
    std::string& err) {
    (void)staged;
    (void)target_slots;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_mhsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t max_model_layers,
    StagedMhspPage& out,
    std::string& err) {
    (void)page_bytes;
    (void)max_model_layers;
    (void)out;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status commit_staged_mhsp(
    StagedMhspPage&& staged,
    std::unordered_map<uint16_t, MhspCacheSlot>& target_slots,
    std::string& err) {
    (void)staged;
    (void)target_slots;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_chsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagedChspPage& out,
    std::string& err) {
    (void)page_bytes;
    (void)expected_mamba_layers;
    (void)expected_attn_layers;
    (void)out;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status commit_staged_chsp(
    StagedChspPage&& staged,
    ChspCacheTarget& target,
    std::string& err) {
    (void)staged;
    (void)target;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

#else  // MTPLX_HAS_MONGRELKV

namespace {

Status map_mk_status(mk_status_t st) noexcept {
    switch (st) {
        case MK_OK:
            return Status::Ok;
        case MK_ERR_SECURITY:
        case MK_ERR_HMAC_MISMATCH:
        case MK_ERR_DIGEST_MISMATCH:
            return Status::SecurityError;
        case MK_ERR_UNSUPPORTED:
        case MK_ERR_UNSUPPORTED_VERSION:
            return Status::CompatibilityError;
        case MK_ERR_IO:
            return Status::IoError;
        case MK_ERR_ALLOC:
            return Status::InternalError;
        default:
            return Status::ValidationError;
    }
}

mk_rope_style_t map_rope_style(RopeStyle style) noexcept {
    switch (style) {
        case RopeStyle::Proportional:
            return MK_ROPE_PROPORTIONAL;
        case RopeStyle::NeoX:
            return MK_ROPE_NEOX;
        case RopeStyle::Norm:
            return MK_ROPE_NORM;
        case RopeStyle::None:
            return MK_ROPE_NONE;
    }
    return MK_ROPE_PROPORTIONAL;
}

std::string mk_str_to_string(const mk_str_t& s) {
    if (s.ptr == nullptr || s.len == 0) {
        return {};
    }
    return std::string(s.ptr, s.len);
}

bool scope_has_local_layers_c(mk_mkkv_scope_t scope) {
    const uint16_t* layers = nullptr;
    size_t count = 0;
    if (mk_mkkv_scope_layers(scope, &layers, &count) != MK_OK || layers == nullptr) {
        return true;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!mk_mkkv_is_global_layer(layers[i])) {
            return true;
        }
    }
    return false;
}

struct ScopedMkBuf {
    uint8_t* ptr = nullptr;
    size_t len = 0;
    ~ScopedMkBuf() {
        if (ptr != nullptr) {
            mk_free(ptr);
        }
    }
    ScopedMkBuf() = default;
    ScopedMkBuf(const ScopedMkBuf&) = delete;
    ScopedMkBuf& operator=(const ScopedMkBuf&) = delete;
};

struct ScopedMkConfinedBundle {
    mk_confined_bundle_t value{};
    bool active = false;
    ~ScopedMkConfinedBundle() {
        if (active) {
            mk_confined_bundle_free(&value);
        }
    }
    ScopedMkConfinedBundle() = default;
    ScopedMkConfinedBundle(const ScopedMkConfinedBundle&) = delete;
    ScopedMkConfinedBundle& operator=(const ScopedMkConfinedBundle&) = delete;
};

bool contains_nul(std::string_view s) noexcept {
    return s.find('\0') != std::string_view::npos;
}

struct ScopedMkManifest {
    mk_manifest_t value{};
    bool active = false;
    ~ScopedMkManifest() {
        if (active) {
            mk_manifest_free(&value);
        }
    }
    ScopedMkManifest() = default;
    ScopedMkManifest(const ScopedMkManifest&) = delete;
    ScopedMkManifest& operator=(const ScopedMkManifest&) = delete;
};

struct ScopedMkkvPage {
    mk_mkkv_page_t value{};
    bool active = false;
    ~ScopedMkkvPage() {
        if (active) {
            mk_mkkv_page_free(&value);
        }
    }
    ScopedMkkvPage() = default;
    ScopedMkkvPage(const ScopedMkkvPage&) = delete;
    ScopedMkkvPage& operator=(const ScopedMkkvPage&) = delete;
};

struct ScopedMhspPage {
    mk_mhsp_page_t value{};
    bool active = false;
    ~ScopedMhspPage() {
        if (active) {
            mk_mhsp_page_free(&value);
        }
    }
    ScopedMhspPage() = default;
    ScopedMhspPage(const ScopedMhspPage&) = delete;
    ScopedMhspPage& operator=(const ScopedMhspPage&) = delete;
};

struct ScopedChspPage {
    mk_chsp_page_t value{};
    bool active = false;
    ~ScopedChspPage() {
        if (active) {
            mk_chsp_page_free(&value);
        }
    }
    ScopedChspPage() = default;
    ScopedChspPage(const ScopedChspPage&) = delete;
    ScopedChspPage& operator=(const ScopedChspPage&) = delete;
};

bool all_finite(const std::vector<float>& values) noexcept {
    for (float v : values) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

bool checked_mul3(size_t a, size_t b, size_t c, size_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    const size_t ab = a * b;
    if (ab != 0 && c > std::numeric_limits<size_t>::max() / ab) {
        return false;
    }
    out = ab * c;
    return true;
}

}  // namespace

Status load_and_verify_confined(
    const BundlePolicy& policy,
    VerifiedBundle& out,
    std::string& err) {
    out = VerifiedBundle{};
    if (policy.allowed_dir.empty() || policy.page_path.empty()) {
        err = "allowed_dir and page_path are required";
        return Status::SecurityError;
    }
    if (contains_nul(policy.allowed_dir) || contains_nul(policy.page_path) ||
        contains_nul(policy.manifest_path) || contains_nul(policy.raw_path) ||
        contains_nul(policy.expected_system_prompt_sha256) ||
        contains_nul(policy.expected_vo_basis_sha256) ||
        contains_nul(policy.expected_model_fingerprint) ||
        contains_nul(policy.expected_tokenizer_fingerprint) ||
        contains_nul(policy.expected_adapter_fingerprint) ||
        contains_nul(policy.expected_prefix_token_sha256) ||
        contains_nul(policy.tenant_id)) {
        err = "embedded NUL byte rejected in MongrelKV BundlePolicy string field";
        return Status::SecurityError;
    }
    if (policy.max_bytes > MK_MAX_PAGE_BYTES) {
        err = "policy.max_bytes exceeds canonical MK_MAX_PAGE_BYTES ceiling";
        return Status::ValidationError;
    }

    const size_t page_cap = policy.max_bytes > 0 ? policy.max_bytes : MK_MAX_PAGE_BYTES;
    ScopedMkConfinedBundle pinned_bundle;
    ScopedMkBuf page_buf;
    ScopedMkBuf manifest_buf;
    ScopedMkBuf raw_buf;
    const uint8_t* page_ptr = nullptr;
    size_t page_len = 0;
    const uint8_t* manifest_ptr = nullptr;
    size_t manifest_len = 0;
    bool has_manifest_file = false;
    const uint8_t* raw_ptr = nullptr;
    size_t raw_len = 0;
    bool has_raw_file = false;
    mk_status_t st = MK_OK;

    // When using default sidecars, read page + .manifest.json + .raw from the
    // SAME pinned parent dirfd via canonical mk_read_confined_bundle (TOCTOU-free).
    if (policy.manifest_path.empty() && policy.raw_path.empty()) {
        st = mk_read_confined_bundle(
            policy.allowed_dir.c_str(),
            policy.page_path.c_str(),
            page_cap,
            &pinned_bundle.value);
        if (st != MK_OK) {
            err = std::string("confined bundle read failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        pinned_bundle.active = true;
        page_ptr = pinned_bundle.value.page_bytes;
        page_len = pinned_bundle.value.page_len;
        if (pinned_bundle.value.has_manifest != 0) {
            has_manifest_file = true;
            manifest_ptr = pinned_bundle.value.manifest_json;
            manifest_len = pinned_bundle.value.manifest_len;
        }
        if (pinned_bundle.value.has_raw != 0) {
            has_raw_file = true;
            raw_ptr = pinned_bundle.value.raw_bytes;
            raw_len = pinned_bundle.value.raw_len;
        } else {
            // Also accept <page_path>.raw fallback when <stem>.raw is absent.
            const std::string fallback_raw = policy.page_path + ".raw";
            mk_status_t r = mk_read_file_confined(
                policy.allowed_dir.c_str(),
                fallback_raw.c_str(),
                page_cap,
                &raw_buf.ptr,
                &raw_buf.len);
            if (r == MK_OK) {
                has_raw_file = true;
                raw_ptr = raw_buf.ptr;
                raw_len = raw_buf.len;
            } else if (r != MK_ERR_IO) {
                err = std::string("confined .raw sidecar read rejected: ") + mk_status_str(r);
                return map_mk_status(r);
            }
        }
        if (!has_manifest_file &&
            (policy.require_manifest || !policy.hmac_key.empty())) {
            err = "required manifest sidecar unreadable";
            return Status::SecurityError;
        }
    } else {
        st = mk_read_file_confined(
            policy.allowed_dir.c_str(),
            policy.page_path.c_str(),
            page_cap,
            &page_buf.ptr,
            &page_buf.len);
        if (st != MK_OK) {
            err = std::string("confined page read failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        page_ptr = page_buf.ptr;
        page_len = page_buf.len;

        auto strip_page_ext = [](const std::string& p) -> std::string {
            for (const std::string_view ext : {".mkkv", ".mhsp", ".chsp"}) {
                if (p.size() > ext.size() &&
                    p.compare(p.size() - ext.size(), ext.size(), ext.data(), ext.size()) == 0) {
                    return p.substr(0, p.size() - ext.size());
                }
            }
            return {};
        };
        auto read_sidecar = [&](const std::string& explicit_rel,
                                const char* suffix,
                                size_t cap,
                                ScopedMkBuf& buf,
                                bool& found) -> mk_status_t {
            found = false;
            if (!explicit_rel.empty()) {
                mk_status_t r = mk_read_file_confined(
                    policy.allowed_dir.c_str(), explicit_rel.c_str(), cap, &buf.ptr, &buf.len);
                if (r == MK_OK) {
                    found = true;
                }
                return r;
            }
            const std::string stem = strip_page_ext(policy.page_path);
            if (!stem.empty()) {
                const std::string cand = stem + suffix;
                mk_status_t r = mk_read_file_confined(
                    policy.allowed_dir.c_str(), cand.c_str(), cap, &buf.ptr, &buf.len);
                if (r == MK_OK) {
                    found = true;
                    return MK_OK;
                }
                if (r != MK_ERR_IO) {
                    return r;
                }
            }
            const std::string fallback = policy.page_path + suffix;
            mk_status_t r = mk_read_file_confined(
                policy.allowed_dir.c_str(), fallback.c_str(), cap, &buf.ptr, &buf.len);
            if (r == MK_OK) {
                found = true;
            }
            return r;
        };

        st = read_sidecar(
            policy.manifest_path,
            ".manifest.json",
            MK_MAX_MANIFEST_BYTES,
            manifest_buf,
            has_manifest_file);
        if (st != MK_OK && st != MK_ERR_IO) {
            err = std::string("confined manifest read rejected: ") + mk_status_str(st);
            return map_mk_status(st);
        } else if (!has_manifest_file &&
                   (policy.require_manifest || !policy.hmac_key.empty() ||
                    !policy.manifest_path.empty())) {
            err = std::string("required manifest sidecar unreadable: ") + mk_status_str(st);
            return Status::SecurityError;
        }
        if (has_manifest_file) {
            manifest_ptr = manifest_buf.ptr;
            manifest_len = manifest_buf.len;
        }

        st = read_sidecar(policy.raw_path, ".raw", page_cap, raw_buf, has_raw_file);
        if (st != MK_OK && st != MK_ERR_IO) {
            err = std::string("confined .raw sidecar read rejected: ") + mk_status_str(st);
            return map_mk_status(st);
        } else if (!has_raw_file && !policy.raw_path.empty()) {
            err = std::string("explicit .raw sidecar unreadable: ") + mk_status_str(st);
            return Status::SecurityError;
        }
        if (has_raw_file) {
            raw_ptr = raw_buf.ptr;
            raw_len = raw_buf.len;
        }
    }

    const mk_format_t detected = mk_detect_format(page_ptr, page_len);
    if (detected == MK_FORMAT_UNKNOWN) {
        err = "unrecognized MongrelKV page magic";
        return Status::ValidationError;
    }
    if (page_len > MK_MAX_PAGE_BYTES) {
        err = "page exceeds canonical size ceiling";
        return Status::ValidationError;
    }

    const bool is_hybrid = (detected == MK_FORMAT_MHSP || detected == MK_FORMAT_CHSP);
    if (is_hybrid && policy.pos_offset != 0) {
        err = "non-zero pos_offset is unsupported for hybrid MHSP/CHSP pages";
        return Status::CompatibilityError;
    }

    // Verify authenticated manifest bundle through canonical C codec.
    mk_bundle_policy_t c_pol{};
    c_pol.check_crc32 = policy.check_crc32 ? 1 : 0;
    c_pol.expected_crc32 = policy.expected_crc32;
    c_pol.hmac_key = policy.hmac_key.empty() ? nullptr : policy.hmac_key.data();
    c_pol.hmac_key_len = policy.hmac_key.size();
    c_pol.require_manifest = (policy.require_manifest || !policy.hmac_key.empty()) ? 1 : 0;
    c_pol.require_checksum = (policy.require_checksum || !policy.hmac_key.empty()) ? 1 : 0;
    c_pol.require_system_prompt_sha256 = policy.require_system_prompt_sha256 ? 1 : 0;
    c_pol.expected_system_prompt_sha256 =
        policy.expected_system_prompt_sha256.empty()
            ? nullptr
            : policy.expected_system_prompt_sha256.c_str();
    c_pol.require_base_fingerprint = policy.require_base_fingerprint ? 1 : 0;
    c_pol.expected_vo_basis_sha256 =
        policy.expected_vo_basis_sha256.empty()
            ? nullptr
            : policy.expected_vo_basis_sha256.c_str();
    c_pol.check_is_oscar_rv_folded = policy.check_is_oscar_rv_folded ? 1 : 0;
    c_pol.expected_is_oscar_rv_folded = policy.expected_is_oscar_rv_folded ? 1 : 0;
    c_pol.expected_model_fingerprint =
        policy.expected_model_fingerprint.empty()
            ? nullptr
            : policy.expected_model_fingerprint.c_str();
    c_pol.expected_tokenizer_fingerprint =
        policy.expected_tokenizer_fingerprint.empty()
            ? nullptr
            : policy.expected_tokenizer_fingerprint.c_str();
    c_pol.expected_adapter_fingerprint =
        policy.expected_adapter_fingerprint.empty()
            ? nullptr
            : policy.expected_adapter_fingerprint.c_str();
    c_pol.expected_prefix_token_sha256 =
        policy.expected_prefix_token_sha256.empty()
            ? nullptr
            : policy.expected_prefix_token_sha256.c_str();
    c_pol.is_hybrid_page = is_hybrid ? 1 : 0;
    c_pol.check_principal_scope = policy.check_principal_scope ? 1 : 0;
    c_pol.expected_principal_scope[0] = policy.expected_principal_scope[0];
    c_pol.expected_principal_scope[1] = policy.expected_principal_scope[1];
    c_pol.check_min_policy_generation = policy.check_min_policy_generation ? 1 : 0;
    c_pol.min_policy_generation = policy.min_policy_generation;
    c_pol.check_min_transaction_generation = policy.check_min_transaction_generation ? 1 : 0;
    c_pol.min_transaction_generation = policy.min_transaction_generation;
    c_pol.check_valid_ts = policy.check_valid_ts ? 1 : 0;
    c_pol.current_unix_ts = policy.current_unix_ts;

    ScopedMkManifest manifest;
    st = mk_verify_manifest_bundle(
        page_ptr,
        page_len,
        has_manifest_file ? manifest_ptr : nullptr,
        has_manifest_file ? manifest_len : 0,
        has_raw_file ? raw_ptr : nullptr,
        has_raw_file ? raw_len : 0,
        has_raw_file ? 1 : 0,
        &c_pol,
        has_manifest_file ? &manifest.value : nullptr);
    if (st != MK_OK) {
        err = std::string("manifest bundle verification failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    manifest.active = has_manifest_file;

    if (manifest.active && manifest.value.has_enable_thinking &&
        manifest.value.enable_thinking != 0) {
        err = "manifest declares enable_thinking=true; MongrelKV serving requires enable_thinking=false";
        return Status::CompatibilityError;
    }

    if (is_hybrid && manifest.active && manifest.value.has_captured_token_origin &&
        manifest.value.captured_token_origin != 0) {
        err = "non-zero captured_token_origin is unsupported for hybrid MHSP/CHSP pages";
        return Status::CompatibilityError;
    }

    // Format-specific structural & serving-contract verification.
    if (detected == MK_FORMAT_MKKV) {
        ScopedMkkvPage parsed;
        st = mk_mkkv_parse(page_ptr, page_len, 0, &parsed.value);
        if (st != MK_OK) {
            err = std::string("MKKV parse failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        parsed.active = true;
        if (policy.pos_offset > 0 && scope_has_local_layers_c(parsed.value.scope)) {
            err = "non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers";
            return Status::CompatibilityError;
        }
    } else if (detected == MK_FORMAT_MHSP || detected == MK_FORMAT_CHSP) {
        mk_hybrid_envelope_t env{};
        st = mk_hybrid_envelope_decode(page_ptr, page_len, &env);
        if (st != MK_OK) {
            err = std::string("hybrid envelope decode failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        const bool check_serving =
            !policy.expected_model_fingerprint.empty() ||
            !policy.expected_tokenizer_fingerprint.empty() ||
            !policy.expected_adapter_fingerprint.empty() ||
            !policy.expected_prefix_token_sha256.empty();
        if (check_serving) {
            if (policy.expected_model_fingerprint.empty() ||
                policy.expected_tokenizer_fingerprint.empty() ||
                policy.expected_adapter_fingerprint.empty() ||
                policy.expected_prefix_token_sha256.empty()) {
                err = "hybrid serving contract requires all 4 expected SHA-256 digests";
                return Status::SecurityError;
            }
            uint8_t exp_m[MK_FINGERPRINT_BYTES]{};
            uint8_t exp_t[MK_FINGERPRINT_BYTES]{};
            uint8_t exp_a[MK_FINGERPRINT_BYTES]{};
            uint8_t exp_p[MK_FINGERPRINT_BYTES]{};
            if (mk_hex_decode_32(policy.expected_model_fingerprint.c_str(), exp_m) != MK_OK ||
                mk_hex_decode_32(policy.expected_tokenizer_fingerprint.c_str(), exp_t) != MK_OK ||
                mk_hex_decode_32(policy.expected_adapter_fingerprint.c_str(), exp_a) != MK_OK ||
                mk_hex_decode_32(policy.expected_prefix_token_sha256.c_str(), exp_p) != MK_OK) {
                err = "invalid hex digest in hybrid serving contract expectations";
                return Status::ValidationError;
            }
            st = mk_hybrid_envelope_verify_serving_contract(&env, exp_m, exp_t, exp_a, exp_p);
            if (st != MK_OK) {
                err = std::string("hybrid serving contract mismatch: ") + mk_status_str(st);
                return map_mk_status(st);
            }
        }
        if (detected == MK_FORMAT_MHSP) {
            ScopedMhspPage mhsp;
            st = mk_mhsp_decode(page_ptr, page_len, &mhsp.value);
            if (st != MK_OK) {
                err = std::string("MHSP decode failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            mhsp.active = true;
            if (mhsp.value.header.enable_thinking != 0) {
                err = "MHSP header declares enable_thinking=true; serving requires enable_thinking=false";
                return Status::CompatibilityError;
            }
        } else {
            ScopedChspPage chsp;
            st = mk_chsp_decode(page_ptr, page_len, &chsp.value);
            if (st != MK_OK) {
                err = std::string("CHSP decode failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            chsp.active = true;
        }
    }

    uint8_t page_digest[MK_SHA256_BYTES]{};
    mk_sha256(page_ptr, page_len, page_digest);
    char page_hex[MK_SHA256_HEX_LEN + 1]{};
    mk_hex_encode(page_digest, MK_SHA256_BYTES, page_hex);

    std::string sys_hex;
    if (manifest.active && manifest.value.has_system_prompt_sha256) {
        sys_hex = mk_str_to_string(manifest.value.system_prompt_sha256);
    } else if (!policy.expected_system_prompt_sha256.empty()) {
        sys_hex = policy.expected_system_prompt_sha256;
    }

    std::string base_fp_hex;
    if (manifest.active && manifest.value.has_base_fingerprint &&
        manifest.value.base_fingerprint.has_vo_basis_sha256) {
        base_fp_hex = mk_str_to_string(manifest.value.base_fingerprint.vo_basis_sha256);
    } else if (!policy.expected_vo_basis_sha256.empty()) {
        base_fp_hex = policy.expected_vo_basis_sha256;
    }

    const char* page_list[1] = {page_hex};
    char salt_buf[MK_CACHE_SALT_BUF_LEN]{};
    st = mk_derive_cache_salt(
        policy.tenant_id.c_str(),
        policy.pos_offset,
        sys_hex.empty() ? nullptr : sys_hex.c_str(),
        base_fp_hex.empty() ? nullptr : base_fp_hex.c_str(),
        page_list,
        1,
        salt_buf);
    if (st != MK_OK) {
        err = std::string("cache salt derivation failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    out.format = detected == MK_FORMAT_MKKV
                     ? Format::Mkkv
                     : (detected == MK_FORMAT_MHSP ? Format::Mhsp : Format::Chsp);
    out.page_bytes.assign(page_ptr, page_ptr + page_len);
    out.page_sha256 = page_hex;
    out.cache_salt = salt_buf;
    out.has_manifest = manifest.active;
    if (manifest.active) {
        out.has_system_prompt_sha256 = manifest.value.has_system_prompt_sha256 != 0;
        out.system_prompt_sha256 = mk_str_to_string(manifest.value.system_prompt_sha256);
        out.has_base_fingerprint = manifest.value.has_base_fingerprint != 0;
        if (manifest.value.has_base_fingerprint) {
            out.vo_basis_sha256 =
                mk_str_to_string(manifest.value.base_fingerprint.vo_basis_sha256);
            out.is_oscar_rv_folded = manifest.value.base_fingerprint.is_oscar_rv_folded != 0;
        }
        out.has_captured_token_origin = manifest.value.has_captured_token_origin != 0;
        out.captured_token_origin = manifest.value.captured_token_origin;
        out.has_enable_thinking = manifest.value.has_enable_thinking != 0;
        out.enable_thinking = manifest.value.enable_thinking != 0;
    }
    err.clear();
    return Status::Ok;
}

Status escape_standard_cache_salt(
    std::string_view raw_salt,
    std::string& out,
    std::string& err) {
    if (contains_nul(raw_salt)) {
        err = "cache salt must not contain embedded NUL bytes";
        return Status::SecurityError;
    }
    std::string input(raw_salt);
    std::vector<char> buf(input.size() + 32u, '\0');
    size_t out_len = 0;
    mk_status_t st =
        mk_escape_standard_cache_salt(input.c_str(), buf.data(), buf.size(), &out_len);
    if (st != MK_OK) {
        err = std::string("cache salt escape failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    out.assign(buf.data(), out_len);
    err.clear();
    return Status::Ok;
}

Status rebase_mkkv_layer_keys(
    std::vector<float>& keys_f32,
    size_t n_vecs,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const RopeRebaseConfig& cfg,
    std::string& err) {
    if (cfg.is_local_swa_layer && pos_offset > 0) {
        err = "non-zero pos_offset is unsupported for local SWA layers";
        return Status::CompatibilityError;
    }
    const int64_t delta_pos =
        static_cast<int64_t>(pos_offset) - static_cast<int64_t>(captured_token_origin);
    if (cfg.is_local_swa_layer && delta_pos != 0) {
        err = "non-zero RoPE delta is unsupported for local SWA layers";
        return Status::CompatibilityError;
    }
    mk_rope_params_t params{};
    params.style = map_rope_style(cfg.style);
    params.head_dim = cfg.head_dim;
    params.rope_dim = cfg.rope_dim;
    params.rope_base = cfg.rope_base;
    params.freq_scale = cfg.freq_scale;
    params.has_k_norm_after_rope = cfg.has_k_norm_after_rope ? 1 : 0;
    params.ext_factor = cfg.ext_factor;
    params.freq_factors = cfg.freq_factors.empty() ? nullptr : cfg.freq_factors.data();
    params.freq_factors_len = cfg.freq_factors.size();

    mk_status_t st = mk_rope_rebase_keys_f32_checked(
        keys_f32.data(), keys_f32.size(), n_vecs, delta_pos, &params);
    if (st != MK_OK) {
        err = std::string("FP64 RoPE rebase failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    err.clear();
    return Status::Ok;
}

Status stage_mkkv_page(
    const std::vector<uint8_t>& page_bytes,
    bool strict_bolt_geometry,
    size_t max_model_layers,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const std::optional<RopeRebaseConfig>& rope_cfg,
    StagedMkkvPage& out,
    std::string& err) {
    out = StagedMkkvPage{};
    ScopedMkkvPage parsed;
    mk_status_t st = mk_mkkv_parse(
        page_bytes.data(), page_bytes.size(), strict_bolt_geometry ? 1 : 0, &parsed.value);
    if (st != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    parsed.active = true;

    const bool has_local = scope_has_local_layers_c(parsed.value.scope);
    const int64_t delta_pos =
        static_cast<int64_t>(pos_offset) - static_cast<int64_t>(captured_token_origin);
    if ((pos_offset > 0 || delta_pos != 0) && has_local) {
        err = "non-zero pos_offset/RoPE delta is unsupported for MKKV scopes containing local SWA layers";
        return Status::CompatibilityError;
    }

    StagedMkkvPage staging;
    staging.version = parsed.value.version;
    staging.scope = static_cast<uint32_t>(parsed.value.scope);
    staging.n_tokens = parsed.value.n_tokens;
    staging.n_kv_heads = parsed.value.n_kv_heads;
    staging.has_local_layers = has_local;
    staging.layers.reserve(parsed.value.n_layers);

    for (size_t i = 0; i < parsed.value.n_layers; ++i) {
        const mk_mkkv_layer_view_t& lv = parsed.value.layers[i];
        if (max_model_layers > 0 && lv.layer_id >= max_model_layers) {
            err = "MKKV layer_id exceeds target model layer count";
            return Status::CompatibilityError;
        }
        size_t n_elems = 0;
        if (!checked_mul3(parsed.value.n_tokens, parsed.value.n_kv_heads, lv.head_dim, n_elems)) {
            err = "MKKV layer tensor element count overflow";
            return Status::ValidationError;
        }
        StagedMkkvLayer staged_layer;
        staged_layer.layer_id = lv.layer_id;
        staged_layer.head_dim = lv.head_dim;
        staged_layer.is_global = lv.is_global != 0;
        staged_layer.k_f32.resize(n_elems);
        staged_layer.v_f32.resize(n_elems);
        st = mk_mkkv_dequantize_layer(
            &parsed.value, i, staged_layer.k_f32.data(), staged_layer.v_f32.data(), n_elems);
        if (st != MK_OK) {
            err = std::string("MKKV layer dequantize failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        if (!all_finite(staged_layer.k_f32) || !all_finite(staged_layer.v_f32)) {
            err = "MKKV dequantized tensor contains non-finite value";
            return Status::ValidationError;
        }
        if (pos_offset > 0 || delta_pos != 0) {
            if (!rope_cfg.has_value()) {
                err = "RopeRebaseConfig is required when pos_offset != 0 or delta_pos != 0";
                return Status::ValidationError;
            }
            RopeRebaseConfig layer_cfg = *rope_cfg;
            layer_cfg.head_dim = lv.head_dim;
            layer_cfg.is_local_swa_layer = !staged_layer.is_global;
            const size_t n_vecs =
                static_cast<size_t>(parsed.value.n_tokens) * static_cast<size_t>(parsed.value.n_kv_heads);
            Status rst = rebase_mkkv_layer_keys(
                staged_layer.k_f32, n_vecs, pos_offset, captured_token_origin, layer_cfg, err);
            if (rst != Status::Ok) {
                return rst;
            }
        }
        staging.layers.push_back(std::move(staged_layer));
    }

    out = std::move(staging);
    err.clear();
    return Status::Ok;
}

Status commit_staged_mkkv(
    StagedMkkvPage&& staged,
    std::unordered_map<uint16_t, MkkvCacheSlot>& target_slots,
    std::string& err) {
    if (staged.n_tokens == 0 || staged.layers.empty()) {
        err = "cannot commit empty staged MKKV page";
        return Status::ValidationError;
    }
    // Validate all layers before mutating target_slots.
    for (const auto& layer : staged.layers) {
        size_t expected_elems = 0;
        if (!checked_mul3(staged.n_tokens, staged.n_kv_heads, layer.head_dim, expected_elems) ||
            layer.k_f32.size() != expected_elems || layer.v_f32.size() != expected_elems) {
            err = "staged MKKV layer shape mismatch";
            return Status::ValidationError;
        }
        if (!all_finite(layer.k_f32) || !all_finite(layer.v_f32)) {
            err = "staged MKKV layer contains non-finite value";
            return Status::ValidationError;
        }
    }
    // Phase 2: build complete replacement map, then swap atomically.
    std::unordered_map<uint16_t, MkkvCacheSlot> next_slots;
    next_slots.reserve(staged.layers.size());
    for (auto& layer : staged.layers) {
        MkkvCacheSlot slot;
        slot.n_tokens = staged.n_tokens;
        slot.n_kv_heads = staged.n_kv_heads;
        slot.head_dim = layer.head_dim;
        slot.k_f32 = std::move(layer.k_f32);
        slot.v_f32 = std::move(layer.v_f32);
        auto [it, inserted] = next_slots.emplace(layer.layer_id, std::move(slot));
        if (!inserted) {
            err = "duplicate layer_id in staged MKKV page";
            return Status::ValidationError;
        }
    }
    target_slots.swap(next_slots);
    err.clear();
    return Status::Ok;
}

Status stage_mhsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t max_model_layers,
    StagedMhspPage& out,
    std::string& err) {
    out = StagedMhspPage{};
    ScopedMhspPage parsed;
    mk_status_t st = mk_mhsp_decode(page_bytes.data(), page_bytes.size(), &parsed.value);
    if (st != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    parsed.active = true;
    if (parsed.value.header.enable_thinking != 0) {
        err = "MHSP page declares enable_thinking=true";
        return Status::CompatibilityError;
    }

    StagedMhspPage staging;
    staging.version = parsed.value.envelope.version;
    staging.n_pos = parsed.value.envelope.n_pos;
    staging.n_layers = parsed.value.header.n_layers;
    staging.layers.reserve(parsed.value.n_layer_rows);

    for (size_t i = 0; i < parsed.value.n_layer_rows; ++i) {
        const mk_mhsp_layer_t& src = parsed.value.layers[i];
        if (max_model_layers > 0 && src.row.layer_type != MK_MHSP_LAYER_TYPE_MTP &&
            src.row.layer_id >= max_model_layers) {
            err = "MHSP layer_id exceeds target model layer count";
            return Status::CompatibilityError;
        }
        StagedMhspLayer dst;
        dst.layer_id = src.row.layer_id;
        dst.layer_type = src.row.layer_type;
        dst.presence = src.row.presence;

        if ((src.row.presence & MK_MHSP_PRESENCE_KV) != 0) {
            size_t kv_elems = 0;
            if (!checked_mul3(
                    parsed.value.envelope.n_pos,
                    parsed.value.header.n_kv_heads,
                    parsed.value.header.head_dim,
                    kv_elems)) {
                err = "MHSP KV element count overflow";
                return Status::ValidationError;
            }
            dst.k_f32.resize(kv_elems);
            dst.v_f32.resize(kv_elems);
            st = mk_hybrid_kv_dequantize(
                src.k_bytes,
                src.kv_bytes_len,
                parsed.value.header.kv_type,
                parsed.value.envelope.n_pos,
                parsed.value.header.n_kv_heads,
                parsed.value.header.head_dim,
                dst.k_f32.data(),
                dst.k_f32.size());
            if (st != MK_OK) {
                err = std::string("MHSP K dequantize failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            st = mk_hybrid_kv_dequantize(
                src.v_bytes,
                src.kv_bytes_len,
                parsed.value.header.kv_type,
                parsed.value.envelope.n_pos,
                parsed.value.header.n_kv_heads,
                parsed.value.header.head_dim,
                dst.v_f32.data(),
                dst.v_f32.size());
            if (st != MK_OK) {
                err = std::string("MHSP V dequantize failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            if (!all_finite(dst.k_f32) || !all_finite(dst.v_f32)) {
                err = "MHSP dequantized KV contains non-finite value";
                return Status::ValidationError;
            }
        }
        if (src.indexer_ring != nullptr && src.indexer_ring_len > 0) {
            dst.indexer_ring_f32.assign(src.indexer_ring, src.indexer_ring + src.indexer_ring_len);
            if (!all_finite(dst.indexer_ring_f32)) {
                err = "MHSP indexer ring contains non-finite value";
                return Status::ValidationError;
            }
        }
        if (src.indexer_pooled_keys != nullptr && src.indexer_pooled_len > 0) {
            dst.indexer_pooled_f32.assign(
                src.indexer_pooled_keys, src.indexer_pooled_keys + src.indexer_pooled_len);
            if (!all_finite(dst.indexer_pooled_f32)) {
                err = "MHSP indexer pooled keys contain non-finite value";
                return Status::ValidationError;
            }
        }
        if (src.gdn_conv_state != nullptr && src.gdn_conv_len > 0) {
            dst.gdn_conv_f32.assign(src.gdn_conv_state, src.gdn_conv_state + src.gdn_conv_len);
            if (!all_finite(dst.gdn_conv_f32)) {
                err = "MHSP GDN conv state contains non-finite value";
                return Status::ValidationError;
            }
        }
        if (src.gdn_state != nullptr && src.gdn_state_len > 0) {
            dst.gdn_state_f32.assign(src.gdn_state, src.gdn_state + src.gdn_state_len);
            if (!all_finite(dst.gdn_state_f32)) {
                err = "MHSP GDN recurrent state contains non-finite value";
                return Status::ValidationError;
            }
        }
        staging.layers.push_back(std::move(dst));
    }

    if (parsed.value.ple_conv != nullptr && parsed.value.ple_conv_len > 0) {
        staging.ple_conv_f32.assign(
            parsed.value.ple_conv, parsed.value.ple_conv + parsed.value.ple_conv_len);
        if (!all_finite(staging.ple_conv_f32)) {
            err = "MHSP ple_conv contains non-finite value";
            return Status::ValidationError;
        }
    }
    if (parsed.value.tok_hist != nullptr && parsed.value.tok_hist_len > 0) {
        staging.tok_hist.assign(
            parsed.value.tok_hist, parsed.value.tok_hist + parsed.value.tok_hist_len);
    }
    if (parsed.value.last_h_nextn != nullptr && parsed.value.last_h_nextn_len > 0) {
        staging.last_h_nextn_f32.assign(
            parsed.value.last_h_nextn, parsed.value.last_h_nextn + parsed.value.last_h_nextn_len);
        if (!all_finite(staging.last_h_nextn_f32)) {
            err = "MHSP last_h_nextn contains non-finite value";
            return Status::ValidationError;
        }
    }

    out = std::move(staging);
    err.clear();
    return Status::Ok;
}

Status commit_staged_mhsp(
    StagedMhspPage&& staged,
    std::unordered_map<uint16_t, MhspCacheSlot>& target_slots,
    std::string& err) {
    if (staged.n_pos == 0 || staged.layers.empty()) {
        err = "cannot commit empty staged MHSP page";
        return Status::ValidationError;
    }
    std::unordered_map<uint16_t, MhspCacheSlot> next_slots;
    next_slots.reserve(staged.layers.size());
    for (auto& layer : staged.layers) {
        if (!all_finite(layer.k_f32) || !all_finite(layer.v_f32) ||
            !all_finite(layer.indexer_ring_f32) || !all_finite(layer.indexer_pooled_f32) ||
            !all_finite(layer.gdn_conv_f32) || !all_finite(layer.gdn_state_f32)) {
            err = "staged MHSP layer contains non-finite value";
            return Status::ValidationError;
        }
        MhspCacheSlot slot;
        slot.layer_type = layer.layer_type;
        slot.presence = layer.presence;
        slot.n_pos = staged.n_pos;
        slot.k_f32 = std::move(layer.k_f32);
        slot.v_f32 = std::move(layer.v_f32);
        slot.indexer_ring_f32 = std::move(layer.indexer_ring_f32);
        slot.indexer_pooled_f32 = std::move(layer.indexer_pooled_f32);
        slot.gdn_conv_f32 = std::move(layer.gdn_conv_f32);
        slot.gdn_state_f32 = std::move(layer.gdn_state_f32);
        auto [it, inserted] = next_slots.emplace(layer.layer_id, std::move(slot));
        if (!inserted) {
            err = "duplicate layer_id in staged MHSP page";
            return Status::ValidationError;
        }
    }
    target_slots.swap(next_slots);
    err.clear();
    return Status::Ok;
}

Status stage_chsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagedChspPage& out,
    std::string& err) {
    out = StagedChspPage{};
    ScopedChspPage parsed;
    mk_status_t st = mk_chsp_decode(page_bytes.data(), page_bytes.size(), &parsed.value);
    if (st != MK_OK) {
        err = std::string("CHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    parsed.active = true;

    if (expected_mamba_layers > 0 && parsed.value.n_mamba_layers != expected_mamba_layers) {
        err = "CHSP mamba layer count mismatch";
        return Status::CompatibilityError;
    }
    if (expected_attn_layers > 0 && parsed.value.n_attn_layers != expected_attn_layers) {
        err = "CHSP attention layer count mismatch";
        return Status::CompatibilityError;
    }

    StagedChspPage staging;
    staging.version = parsed.value.envelope.version;
    staging.n_pos = parsed.value.envelope.n_pos;
    staging.mamba_layers.reserve(parsed.value.n_mamba_layers);
    staging.attn_layers.reserve(parsed.value.n_attn_layers);

    for (size_t i = 0; i < parsed.value.n_mamba_layers; ++i) {
        const mk_chsp_mamba_layer_t& src = parsed.value.mamba_layers[i];
        StagedChspMambaLayer dst;
        if (src.conv_state != nullptr && src.conv_len > 0) {
            dst.conv_state_f32.assign(src.conv_state, src.conv_state + src.conv_len);
            if (!all_finite(dst.conv_state_f32)) {
                err = "CHSP mamba conv state contains non-finite value";
                return Status::ValidationError;
            }
        }
        if (src.ssm_state != nullptr && src.ssm_len > 0) {
            dst.ssm_state_f32.assign(src.ssm_state, src.ssm_state + src.ssm_len);
            if (!all_finite(dst.ssm_state_f32)) {
                err = "CHSP mamba ssm state contains non-finite value";
                return Status::ValidationError;
            }
        }
        staging.mamba_layers.push_back(std::move(dst));
    }

    size_t kv_elems = 0;
    if (!checked_mul3(
            parsed.value.envelope.n_pos,
            parsed.value.header.n_kv_heads,
            parsed.value.header.head_dim,
            kv_elems)) {
        err = "CHSP KV element count overflow";
        return Status::ValidationError;
    }
    for (size_t i = 0; i < parsed.value.n_attn_layers; ++i) {
        const mk_chsp_attn_layer_t& src = parsed.value.attn_layers[i];
        StagedChspAttnLayer dst;
        dst.k_f32.resize(kv_elems);
        dst.v_f32.resize(kv_elems);
        st = mk_hybrid_kv_dequantize(
            src.k_bytes,
            src.kv_bytes_len,
            parsed.value.header.kv_type,
            parsed.value.envelope.n_pos,
            parsed.value.header.n_kv_heads,
            parsed.value.header.head_dim,
            dst.k_f32.data(),
            dst.k_f32.size());
        if (st != MK_OK) {
            err = std::string("CHSP K dequantize failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        st = mk_hybrid_kv_dequantize(
            src.v_bytes,
            src.kv_bytes_len,
            parsed.value.header.kv_type,
            parsed.value.envelope.n_pos,
            parsed.value.header.n_kv_heads,
            parsed.value.header.head_dim,
            dst.v_f32.data(),
            dst.v_f32.size());
        if (st != MK_OK) {
            err = std::string("CHSP V dequantize failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        if (!all_finite(dst.k_f32) || !all_finite(dst.v_f32)) {
            err = "CHSP dequantized KV contains non-finite value";
            return Status::ValidationError;
        }
        staging.attn_layers.push_back(std::move(dst));
    }

    if (parsed.value.last_hidden != nullptr && parsed.value.last_hidden_len > 0) {
        staging.last_hidden_f32.assign(
            parsed.value.last_hidden, parsed.value.last_hidden + parsed.value.last_hidden_len);
        if (!all_finite(staging.last_hidden_f32)) {
            err = "CHSP last_hidden contains non-finite value";
            return Status::ValidationError;
        }
    }

    out = std::move(staging);
    err.clear();
    return Status::Ok;
}

Status commit_staged_chsp(
    StagedChspPage&& staged,
    ChspCacheTarget& target,
    std::string& err) {
    if (staged.n_pos == 0 || (staged.mamba_layers.empty() && staged.attn_layers.empty())) {
        err = "cannot commit empty staged CHSP page";
        return Status::ValidationError;
    }
    for (const auto& ml : staged.mamba_layers) {
        if (!all_finite(ml.conv_state_f32) || !all_finite(ml.ssm_state_f32)) {
            err = "staged CHSP mamba layer contains non-finite value";
            return Status::ValidationError;
        }
    }
    for (const auto& al : staged.attn_layers) {
        if (!all_finite(al.k_f32) || !all_finite(al.v_f32)) {
            err = "staged CHSP attention layer contains non-finite value";
            return Status::ValidationError;
        }
    }
    if (!all_finite(staged.last_hidden_f32)) {
        err = "staged CHSP last_hidden contains non-finite value";
        return Status::ValidationError;
    }
    ChspCacheTarget next;
    next.n_pos = staged.n_pos;
    next.mamba_layers = std::move(staged.mamba_layers);
    next.attn_layers = std::move(staged.attn_layers);
    next.last_hidden_f32 = std::move(staged.last_hidden_f32);
    target = std::move(next);
    err.clear();
    return Status::Ok;
}

#endif  // MTPLX_HAS_MONGRELKV

}  // namespace mtplx::mongrelkv
