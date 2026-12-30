#include "../native/engine/mongrelkv.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace mtplx::mongrelkv;

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
}

#define CHECK(cond, msg)                                \
    do {                                                \
        if (!(cond)) {                                  \
            fail(std::string(msg) + " (line " +         \
                 std::to_string(__LINE__) + ")");       \
        }                                               \
    } while (0)

#if MTPLX_HAS_MONGRELKV
std::vector<uint8_t> read_raw_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        return {};
    }
    return std::vector<uint8_t>(
        std::istreambuf_iterator<char>(ifs),
        std::istreambuf_iterator<char>());
}

std::vector<float> read_f32_file(const fs::path& p) {
    auto bytes = read_raw_file(p);
    if (bytes.size() % sizeof(float) != 0) {
        return {};
    }
    std::vector<float> out(bytes.size() / sizeof(float));
    if (!bytes.empty()) {
        std::memcpy(out.data(), bytes.data(), bytes.size());
    }
    return out;
}

void write_raw_file(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
}
#endif

void test_mtp_guard() {
    MtpPrefixBoundaryGuard guard;
    std::string err;

    CHECK(!guard.active(), "guard starts inactive");
    CHECK(guard.arm(0, 10, {5, 11, 17, 23}, err) == Status::ValidationError,
          "arm rejects zero injected_prefix_tokens");
    CHECK(guard.arm(64, 32, {5, 11, 17, 23}, err) == Status::ValidationError,
          "arm rejects total_prompt_tokens < injected_prefix_tokens");

    CHECK(guard.arm(64, 80, {23, 5, 17, 11, 5}, err) == Status::Ok,
          "arm succeeds with valid bounds");
    CHECK(guard.active(), "guard active after arm");
    CHECK(guard.injected_prefix_tokens() == 64, "injected_prefix_tokens recorded");
    CHECK(guard.committed_tokens() == 80, "committed_tokens recorded");

    CHECK(guard.advance_committed(12, err) == Status::Ok, "advance_committed succeeds");
    CHECK(guard.committed_tokens() == 92, "committed_tokens updated");

    uint32_t clamped = 0;
    CHECK(guard.validate_and_clamp_rollback(63, clamped, err) == Status::ValidationError,
          "rollback below injected_prefix_tokens rejected");
    CHECK(guard.validate_and_clamp_rollback(64, clamped, err) == Status::Ok && clamped == 64,
          "rollback at exact injected_prefix_tokens accepted");
    CHECK(guard.validate_and_clamp_rollback(120, clamped, err) == Status::Ok && clamped == 92,
          "rollback above committed_tokens clamped to committed_tokens");

    // Global layers (5, 11, 17, 23) may carry non-zero offsets; local SWA layers
    // with expired pre-window must be clean (offset == 0).
    CHECK(guard.verify_swa_layer_clean(5, 80, true, err) == Status::Ok,
          "global layer allowed non-zero offset");
    CHECK(guard.verify_swa_layer_clean(0, 0, true, err) == Status::Ok,
          "clean expired local SWA layer accepted");
    CHECK(guard.verify_swa_layer_clean(0, 16, true, err) == Status::CompatibilityError,
          "dirty expired local SWA layer rejected");
    CHECK(guard.verify_swa_layer_clean(0, 16, false, err) == Status::Ok,
          "active non-expired local SWA layer accepted");

    guard.reset();
    CHECK(!guard.active(), "guard inactive after reset");
    CHECK(guard.injected_prefix_tokens() == 0 && guard.committed_tokens() == 0,
          "guard zeroed after reset");
}

#if !MTPLX_HAS_MONGRELKV

void test_stub_mode() {
    CHECK(!is_available(), "stub mode reports is_available() == false");
    BundlePolicy pol;
    pol.allowed_dir = "/tmp";
    pol.page_path = "a.mkkv";
    VerifiedBundle out;
    std::string err;
    CHECK(load_and_verify_confined(pol, out, err) == Status::Unsupported,
          "stub load_and_verify_confined returns Unsupported");

    std::string escaped;
    CHECK(escape_standard_cache_salt("mongrelkv:foo", escaped, err) == Status::Unsupported,
          "stub escape_standard_cache_salt returns Unsupported");

    std::vector<float> k(64, 1.0f);
    RopeRebaseConfig cfg;
    cfg.head_dim = 64;
    cfg.rope_dim = 32;
    CHECK(rebase_mkkv_layer_keys(k, 1, 16, 0, cfg, err) == Status::Unsupported,
          "stub rebase_mkkv_layer_keys returns Unsupported");

    StagedMkkvPage mkkv;
    CHECK(stage_mkkv_page({1, 2, 3}, false, 24, 0, 0, std::nullopt, mkkv, err) ==
              Status::Unsupported,
          "stub stage_mkkv_page returns Unsupported");

    StagedMhspPage mhsp;
    CHECK(stage_mhsp_page({1, 2, 3}, 24, mhsp, err) == Status::Unsupported,
          "stub stage_mhsp_page returns Unsupported");

    StagedChspPage chsp;
    CHECK(stage_chsp_page({1, 2, 3}, 2, 1, chsp, err) == Status::Unsupported,
          "stub stage_chsp_page returns Unsupported");
}

#else  // MTPLX_HAS_MONGRELKV

void test_rope_golden_and_guards(const fs::path& conf_dir) {
    std::string err;

    struct GoldenRope {
        const char* id;
        RopeStyle style;
        size_t head_dim;
        size_t rope_dim;
        double rope_base;
        uint32_t pos_offset;
        uint32_t captured_origin;
        const char* in_rel;
        const char* out_rel;
        std::vector<std::pair<size_t, size_t>> unrotated;
    };

    const std::vector<GoldenRope> cases = {
        {
            "gemma4_proportional_hd512_rd128_d64",
            RopeStyle::Proportional,
            512,
            128,
            1000000.0,
            64,
            0,
            "rope/gemma4_proportional_hd512_rd128_d64_in.f32",
            "rope/gemma4_proportional_hd512_rd128_d64_out.f32",
            {{64, 256}, {320, 512}},
        },
        {
            "neox_hd64_rd32_d16",
            RopeStyle::NeoX,
            64,
            32,
            10000.0,
            16,
            0,
            "rope/neox_hd64_rd32_d16_in.f32",
            "rope/neox_hd64_rd32_d16_out.f32",
            {{32, 64}},
        },
        {
            "norm_hd64_rd32_dneg8",
            RopeStyle::Norm,
            64,
            32,
            10000.0,
            0,
            8,
            "rope/norm_hd64_rd32_dneg8_in.f32",
            "rope/norm_hd64_rd32_dneg8_out.f32",
            {{32, 64}},
        },
    };

    for (const auto& tc : cases) {
        auto input = read_f32_file(conf_dir / tc.in_rel);
        auto expected = read_f32_file(conf_dir / tc.out_rel);
        CHECK(!input.empty() && input.size() == expected.size(),
              std::string("loaded RoPE golden files for ") + tc.id);
        const size_t n_vecs = input.size() / tc.head_dim;
        auto work = input;

        RopeRebaseConfig cfg;
        cfg.style = tc.style;
        cfg.head_dim = tc.head_dim;
        cfg.rope_dim = tc.rope_dim;
        cfg.rope_base = tc.rope_base;
        cfg.freq_scale = 1.0;

        CHECK(rebase_mkkv_layer_keys(
                  work, n_vecs, tc.pos_offset, tc.captured_origin, cfg, err) == Status::Ok,
              std::string("RoPE rebase succeeded for ") + tc.id + ": " + err);

        double max_abs = 0.0;
        for (size_t i = 0; i < work.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(static_cast<double>(work[i]) - expected[i]));
        }
        CHECK(max_abs <= 1e-6, std::string("RoPE max_abs <= 1e-6 for ") + tc.id);

        // Verify unrotated bands are bit-identical to input.
        for (size_t v = 0; v < n_vecs; ++v) {
            for (const auto& [lo, hi] : tc.unrotated) {
                for (size_t d = lo; d < hi; ++d) {
                    const size_t idx = v * tc.head_dim + d;
                    CHECK(std::memcmp(&work[idx], &input[idx], sizeof(float)) == 0,
                          std::string("unrotated dim bit-identical for ") + tc.id);
                }
            }
        }
    }

    // Negative RoPE guards.
    std::vector<float> k(64, 0.5f);
    RopeRebaseConfig cfg;
    cfg.style = RopeStyle::NeoX;
    cfg.head_dim = 64;
    cfg.rope_dim = 32;
    cfg.rope_base = 10000.0;

    // Local SWA layer with pos_offset > 0 must fail even when pos_offset == P_orig!
    cfg.is_local_swa_layer = true;
    CHECK(rebase_mkkv_layer_keys(k, 1, 16, 16, cfg, err) == Status::CompatibilityError,
          "local SWA rejected on pos_offset > 0 even when delta_pos == 0");

    // Global layer with pos_offset == P_orig is a clean no-op.
    cfg.is_local_swa_layer = false;
    auto k_copy = k;
    CHECK(rebase_mkkv_layer_keys(k_copy, 1, 16, 16, cfg, err) == Status::Ok,
          "global layer with pos_offset == P_orig succeeds");
    CHECK(k_copy == k, "delta_pos == 0 leaves keys identical");

    // has_k_norm_after_rope rejected when delta_pos != 0.
    cfg.has_k_norm_after_rope = true;
    CHECK(rebase_mkkv_layer_keys(k_copy, 1, 16, 0, cfg, err) != Status::Ok,
          "has_k_norm_after_rope rejected on delta_pos != 0");
    cfg.has_k_norm_after_rope = false;

    // ext_factor != 0 rejected when delta_pos != 0.
    cfg.ext_factor = 1.0;
    CHECK(rebase_mkkv_layer_keys(k_copy, 1, 16, 0, cfg, err) != Status::Ok,
          "non-zero ext_factor rejected on delta_pos != 0");
    cfg.ext_factor = 0.0;

    // NaN input rejected.
    k_copy[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(rebase_mkkv_layer_keys(k_copy, 1, 16, 0, cfg, err) != Status::Ok,
          "NaN input rejected by RoPE rebase");
}

void test_conformance_positive_and_negative(const fs::path& conf_dir) {
    std::string err;
    size_t pos_count = 0;
    for (const auto& entry : fs::directory_iterator(conf_dir / "positive")) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto ext = entry.path().extension().string();
        const auto bytes = read_raw_file(entry.path());
        CHECK(!bytes.empty(), "positive fixture non-empty: " + entry.path().filename().string());

        if (ext == ".mkkv") {
            StagedMkkvPage staged;
            Status st = stage_mkkv_page(bytes, true, 24, 0, 0, std::nullopt, staged, err);
            CHECK(st == Status::Ok,
                  "positive MKKV stage ok (" + entry.path().filename().string() + "): " + err);
            std::unordered_map<uint16_t, MkkvCacheSlot> slots;
            CHECK(commit_staged_mkkv(std::move(staged), slots, err) == Status::Ok,
                  "positive MKKV commit ok (" + entry.path().filename().string() + "): " + err);
            CHECK(!slots.empty(), "committed MKKV slots non-empty");
            ++pos_count;
        } else if (ext == ".mhsp") {
            StagedMhspPage staged;
            Status st = stage_mhsp_page(bytes, 64, staged, err);
            CHECK(st == Status::Ok,
                  "positive MHSP stage ok (" + entry.path().filename().string() + "): " + err);
            std::unordered_map<uint16_t, MhspCacheSlot> slots;
            CHECK(commit_staged_mhsp(std::move(staged), slots, err) == Status::Ok,
                  "positive MHSP commit ok (" + entry.path().filename().string() + "): " + err);
            CHECK(!slots.empty(), "committed MHSP slots non-empty");
            ++pos_count;
        } else if (ext == ".chsp") {
            StagedChspPage staged;
            Status st = stage_chsp_page(bytes, 0, 0, staged, err);
            CHECK(st == Status::Ok,
                  "positive CHSP stage ok (" + entry.path().filename().string() + "): " + err);
            ChspCacheTarget target;
            CHECK(commit_staged_chsp(std::move(staged), target, err) == Status::Ok,
                  "positive CHSP commit ok (" + entry.path().filename().string() + "): " + err);
            CHECK(target.n_pos > 0, "committed CHSP n_pos > 0");
            ++pos_count;
        }
    }
    CHECK(pos_count >= 11, "tested all >= 11 official positive fixtures");

    size_t neg_count = 0;
    for (const auto& entry : fs::directory_iterator(conf_dir / "negative")) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto name = entry.path().filename().string();
        const auto ext = entry.path().extension().string();
        const auto bytes = read_raw_file(entry.path());

        if (ext == ".mkkv") {
            if (name == "mkkv_corrupt_crc32.mkkv") {
                // Corrupt-CRC32 fixture is wire-valid MKKV tested against expected CRC32.
                BundlePolicy crc_pol;
                crc_pol.allowed_dir = (conf_dir / "negative").string();
                crc_pol.page_path = name;
                crc_pol.check_crc32 = true;
                crc_pol.expected_crc32 = 1280629799u;
                VerifiedBundle crc_out;
                CHECK(load_and_verify_confined(crc_pol, crc_out, err) != Status::Ok,
                      "negative MKKV corrupt CRC32 rejected: " + name);
            } else {
                StagedMkkvPage staged;
                Status st = stage_mkkv_page(bytes, true, 24, 0, 0, std::nullopt, staged, err);
                CHECK(st != Status::Ok, "negative MKKV rejected: " + name);
            }
            ++neg_count;
        } else if (ext == ".mhsp") {
            StagedMhspPage staged;
            Status st = stage_mhsp_page(bytes, 64, staged, err);
            CHECK(st != Status::Ok, "negative MHSP rejected: " + name);
            ++neg_count;
        } else if (ext == ".chsp") {
            StagedChspPage staged;
            Status st = stage_chsp_page(bytes, 0, 0, staged, err);
            CHECK(st != Status::Ok, "negative CHSP rejected: " + name);
            ++neg_count;
        } else {
            // bad_magic.bin: must fail in all three decoders.
            StagedMkkvPage mkkv;
            StagedMhspPage mhsp;
            StagedChspPage chsp;
            CHECK(stage_mkkv_page(bytes, true, 24, 0, 0, std::nullopt, mkkv, err) != Status::Ok,
                  "bad_magic rejected by MKKV");
            CHECK(stage_mhsp_page(bytes, 64, mhsp, err) != Status::Ok,
                  "bad_magic rejected by MHSP");
            CHECK(stage_chsp_page(bytes, 0, 0, chsp, err) != Status::Ok,
                  "bad_magic rejected by CHSP");
            ++neg_count;
        }
    }
    CHECK(neg_count >= 33, "tested all >= 33 official negative fixtures");
    std::cout << "[INFO] Official conformance: " << pos_count << " positive, " << neg_count
              << " negative fixtures verified.\n";
}

void test_two_phase_atomic_sentinel(const fs::path& conf_dir) {
    std::string err;

    // 1) MKKV sentinel untouched when staging fails on out-of-range layer_id or corrupt page.
    std::unordered_map<uint16_t, MkkvCacheSlot> mkkv_slots;
    MkkvCacheSlot sentinel;
    sentinel.n_tokens = 7;
    sentinel.n_kv_heads = 1;
    sentinel.head_dim = 4;
    sentinel.k_f32 = {42.0f, 43.0f, 44.0f, 45.0f};
    sentinel.v_f32 = {-1.0f, -2.0f, -3.0f, -4.0f};
    mkkv_slots[5] = sentinel;

    auto valid_mkkv = read_raw_file(conf_dir / "positive/mkkv_v1_int4_g32.mkkv");
    StagedMkkvPage bad_staged;
    // max_model_layers=10 makes layer 11/17/23 out of range -> CompatibilityError!
    CHECK(stage_mkkv_page(valid_mkkv, true, 10, 0, 0, std::nullopt, bad_staged, err) ==
              Status::CompatibilityError,
          "MKKV staging rejects layer_id >= max_model_layers");
    CHECK(mkkv_slots.size() == 1 && mkkv_slots[5].k_f32 == sentinel.k_f32,
          "MKKV sentinel untouched on failed staging");

    // NaN injected into staged payload must fail commit without touching sentinel.
    StagedMkkvPage valid_staged;
    CHECK(stage_mkkv_page(valid_mkkv, true, 24, 0, 0, std::nullopt, valid_staged, err) ==
              Status::Ok,
          "valid MKKV staging succeeds");
    valid_staged.layers.back().v_f32[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(commit_staged_mkkv(std::move(valid_staged), mkkv_slots, err) == Status::ValidationError,
          "commit_staged_mkkv rejects NaN in staged layer");
    CHECK(mkkv_slots.size() == 1 && mkkv_slots[5].k_f32 == sentinel.k_f32,
          "MKKV sentinel untouched on failed commit");

    // 2) CHSP sentinel untouched on mismatched layer count.
    ChspCacheTarget chsp_target;
    chsp_target.n_pos = 99;
    chsp_target.last_hidden_f32 = {123.5f};
    auto valid_chsp = read_raw_file(conf_dir / "positive/chsp_v2_int8_g32.chsp");
    StagedChspPage bad_chsp;
    CHECK(stage_chsp_page(valid_chsp, 99, 1, bad_chsp, err) == Status::CompatibilityError,
          "CHSP rejects mismatched mamba layer count");
    CHECK(chsp_target.n_pos == 99 && chsp_target.last_hidden_f32[0] == 123.5f,
          "CHSP sentinel untouched on failed staging");
}

void test_security_confinement_and_bundle(const fs::path& conf_dir) {
    std::string err;

    // 1) Official signed bound_page bundle passes with exact HMAC, system prompt & base fp.
    const std::string hmac_str = "mongrelkv-conformance-bundle-key";
    BundlePolicy pol;
    pol.allowed_dir = (conf_dir / "security").string();
    pol.page_path = "bound_page.mkkv";
    pol.hmac_key.assign(hmac_str.begin(), hmac_str.end());
    pol.require_manifest = true;
    pol.require_checksum = true;
    pol.require_system_prompt_sha256 = true;
    pol.expected_system_prompt_sha256 =
        "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b";
    pol.require_base_fingerprint = true;
    pol.expected_vo_basis_sha256 =
        "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420";
    pol.check_is_oscar_rv_folded = true;
    pol.expected_is_oscar_rv_folded = true;
    pol.tenant_id = "tenant-alpha";

    VerifiedBundle verified;
    CHECK(load_and_verify_confined(pol, verified, err) == Status::Ok,
          "official bound_page signed bundle verified: " + err);
    CHECK(verified.format == Format::Mkkv, "bound_page detected as MKKV");
    CHECK(verified.page_sha256 ==
              "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
          "bound_page sha256 matches official golden vector");
    CHECK(verified.cache_salt.rfind("mongrelkv:", 0) == 0 && verified.cache_salt.size() == 74,
          "cache_salt has canonical mongrelkv:<64-hex> format");

    // Wrong HMAC key must fail closed.
    BundlePolicy bad_hmac = pol;
    bad_hmac.hmac_key = {'w', 'r', 'o', 'n', 'g'};
    CHECK(load_and_verify_confined(bad_hmac, verified, err) == Status::SecurityError,
          "wrong HMAC key rejected");

    // Wrong system_prompt_sha256 must fail closed.
    BundlePolicy bad_sys = pol;
    bad_sys.expected_system_prompt_sha256 = std::string(64, '0');
    CHECK(load_and_verify_confined(bad_sys, verified, err) == Status::SecurityError,
          "mismatched system_prompt_sha256 rejected");

    // Adversarial manifests: duplicate key, unknown field, unbound HMAC.
    for (const char* bad_manifest : {
             "duplicate_key_manifest.json",
             "unknown_field_manifest.json",
             "unbound_hmac_manifest.json",
         }) {
        BundlePolicy mp = pol;
        mp.manifest_path = bad_manifest;
        CHECK(load_and_verify_confined(mp, verified, err) != Status::Ok,
              std::string("adversarial manifest rejected: ") + bad_manifest);
    }

    // Standard cache salt escaping.
    std::string escaped;
    CHECK(escape_standard_cache_salt("mongrelkv:spoof", escaped, err) == Status::Ok,
          "escape_standard_cache_salt succeeds on spoofed prefix");
    CHECK(escaped == "standard:mongrelkv:spoof",
          "spoofed mongrelkv: salt escaped with standard: prefix");
    CHECK(escape_standard_cache_salt("plain-user-salt", escaped, err) == Status::Ok,
          "escape_standard_cache_salt succeeds on plain salt");
    CHECK(escaped == "plain-user-salt", "plain salt preserved");
    CHECK(escape_standard_cache_salt(std::string_view("bad\0salt", 8), escaped, err) ==
              Status::SecurityError,
          "embedded NUL byte in cache salt rejected");

    // Embedded NUL in policy.tenant_id and oversized max_bytes must fail closed.
    BundlePolicy nul_pol = pol;
    nul_pol.tenant_id = std::string("tenant\0evil", 11);
    CHECK(load_and_verify_confined(nul_pol, verified, err) == Status::SecurityError,
          "embedded NUL in policy.tenant_id rejected");
    BundlePolicy cap_pol = pol;
    cap_pol.max_bytes = (256u * 1024u * 1024u) + 1u;
    CHECK(load_and_verify_confined(cap_pol, verified, err) == Status::ValidationError,
          "max_bytes above 256 MiB rejected");

    // 2) Isolated temp dir tests: traversal, symlink, FIFO, missing .raw, local-layer pos_offset.
    const fs::path tmp_root =
        fs::temp_directory_path() / ("mtplx_mk_cpp_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp_root);
    fs::create_directories(tmp_root / "allowed");
    fs::create_directories(tmp_root / "outside");

    const auto page_bytes = read_raw_file(conf_dir / "security/bound_page.mkkv");
    const auto manifest_bytes = read_raw_file(conf_dir / "security/bound_page.manifest.json");
    const auto raw_bytes = read_raw_file(conf_dir / "security/bound_page.raw");
    write_raw_file(tmp_root / "outside/secret.mkkv", page_bytes);
    write_raw_file(tmp_root / "allowed/no_raw.mkkv", page_bytes);
    write_raw_file(tmp_root / "allowed/no_raw.mkkv.manifest.json", manifest_bytes);

    // Missing .raw sidecar under HMAC must fail closed!
    BundlePolicy no_raw = pol;
    no_raw.allowed_dir = (tmp_root / "allowed").string();
    no_raw.page_path = "no_raw.mkkv";
    CHECK(load_and_verify_confined(no_raw, verified, err) == Status::SecurityError,
          "missing .raw sidecar rejected under HMAC");

    // Tampered .raw sidecar must fail closed!
    auto bad_raw_bytes = raw_bytes;
    bad_raw_bytes[0] ^= 0xFFu;
    write_raw_file(tmp_root / "allowed/no_raw.mkkv.raw", bad_raw_bytes);
    CHECK(load_and_verify_confined(no_raw, verified, err) == Status::SecurityError,
          "tampered .raw sidecar rejected");

    // Traversal escape must fail closed!
    BundlePolicy trav;
    trav.allowed_dir = (tmp_root / "allowed").string();
    trav.page_path = "../outside/secret.mkkv";
    CHECK(load_and_verify_confined(trav, verified, err) == Status::SecurityError,
          "path traversal rejected");

    // Local-layer MKKV (fa_plus_22) with pos_offset > 0 must fail closed!
    const auto local_mkkv = read_raw_file(conf_dir / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
    write_raw_file(tmp_root / "allowed/local_scope.mkkv", local_mkkv);
    BundlePolicy local_off;
    local_off.allowed_dir = (tmp_root / "allowed").string();
    local_off.page_path = "local_scope.mkkv";
    local_off.pos_offset = 16;
    CHECK(load_and_verify_confined(local_off, verified, err) == Status::CompatibilityError,
          "local-layer MKKV rejected on pos_offset > 0");

    // Hybrid MHSP with pos_offset > 0 must fail closed!
    const auto mhsp_bytes = read_raw_file(conf_dir / "positive/mhsp_v2_int8_g32.mhsp");
    write_raw_file(tmp_root / "allowed/qwen.mhsp", mhsp_bytes);
    BundlePolicy hybrid_off;
    hybrid_off.allowed_dir = (tmp_root / "allowed").string();
    hybrid_off.page_path = "qwen.mhsp";
    hybrid_off.pos_offset = 8;
    CHECK(load_and_verify_confined(hybrid_off, verified, err) == Status::CompatibilityError,
          "hybrid MHSP rejected on pos_offset > 0");

#if !defined(_WIN32)
    // Symlink escape rejected.
    fs::create_symlink(tmp_root / "outside/secret.mkkv", tmp_root / "allowed/link.mkkv");
    BundlePolicy sym_pol;
    sym_pol.allowed_dir = (tmp_root / "allowed").string();
    sym_pol.page_path = "link.mkkv";
    CHECK(load_and_verify_confined(sym_pol, verified, err) == Status::SecurityError,
          "symlink page rejected");

    // POSIX FIFO rejected immediately without hanging (O_NONBLOCK + S_ISREG).
    const fs::path fifo_path = tmp_root / "allowed/trap.mkkv";
    CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0, "mkfifo created");
    BundlePolicy fifo_pol;
    fifo_pol.allowed_dir = (tmp_root / "allowed").string();
    fifo_pol.page_path = "trap.mkkv";
    CHECK(load_and_verify_confined(fifo_pol, verified, err) == Status::SecurityError,
          "POSIX FIFO rejected without blocking");
#endif

    fs::remove_all(tmp_root);
}

#endif  // MTPLX_HAS_MONGRELKV

}  // namespace

int main(int argc, char** argv) {
    test_mtp_guard();

#if !MTPLX_HAS_MONGRELKV
    (void)argc;
    (void)argv;
    test_stub_mode();
#else
    CHECK(is_available(), "full mode reports is_available() == true");
    std::string conf_str;
    bool explicit_conf = false;
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        conf_str = argv[1];
        explicit_conf = true;
    } else if (const char* env_dir = std::getenv("MONGRELKV_CONFORMANCE_DIR");
               env_dir != nullptr && env_dir[0] != '\0') {
        conf_str = env_dir;
        explicit_conf = true;
    } else {
        const fs::path src_dir = fs::path(__FILE__).parent_path();
        const fs::path repo_root = src_dir.parent_path();
        for (const fs::path& cand : {
                 repo_root / "third_party" / "mongrelkv" / "conformance",
                 repo_root.parent_path() / "mongrelkv" / "conformance",
             }) {
            if (fs::is_directory(cand / "positive") && fs::is_directory(cand / "negative")) {
                conf_str = cand.string();
                break;
            }
        }
    }
    if (conf_str.empty()) {
        std::cout << "[SKIP] Official mongrelkv conformance directory not found; skipping fixture tests.\n";
    } else {
        const fs::path conf_dir(conf_str);
        const bool has_pos = fs::is_directory(conf_dir / "positive");
        const bool has_neg = fs::is_directory(conf_dir / "negative");
        CHECK(has_pos, "conformance/positive exists");
        CHECK(has_neg, "conformance/negative exists");
        if (!has_pos || !has_neg) {
            if (explicit_conf) {
                std::cerr << "[FAIL] Conformance directory missing positive/ or negative/: "
                          << conf_dir << "\n";
            }
            return 1;
        }
        test_rope_golden_and_guards(conf_dir);
        test_conformance_positive_and_negative(conf_dir);
        test_two_phase_atomic_sentinel(conf_dir);
        test_security_confinement_and_bundle(conf_dir);
    }
#endif

    if (g_failures == 0) {
        std::cout << "[PASS] All MTPLX C++20 MongrelKV tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " assertion(s) failed.\n";
    return 1;
}
