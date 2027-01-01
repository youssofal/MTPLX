#include "../native/engine/mongrelkv.h"

#if MTPLX_HAS_MONGRELKV
#include <mongrelkv.h>
#endif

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

    // Corrupted wire bytes (e.g. non-finite scale) fail closed in stage_mkkv_page
    // leaving sentinel untouched.
    auto bad_wire = valid_mkkv;
    bad_wire.back() = 0x7Fu;
    bad_wire[bad_wire.size() - 2u] = 0xFFu;
    StagedMkkvPage corrupt_staged;
    CHECK(stage_mkkv_page(bad_wire, true, 24, 0, 0, std::nullopt, corrupt_staged, err) ==
              Status::ValidationError,
          "stage_mkkv_page rejects corrupted non-finite wire scale");
    CHECK(mkkv_slots.size() == 1 && mkkv_slots[5].k_f32 == sentinel.k_f32,
          "MKKV sentinel untouched on corrupt wire staging");

    // NaN injected into an untrusted/post-mutated staged payload fails commit when
    // verify_finite=true OR when validated_by_stage=false, leaving sentinel untouched.
    StagedMkkvPage valid_staged;
    CHECK(stage_mkkv_page(valid_mkkv, true, 24, 0, 0, std::nullopt, valid_staged, err) ==
              Status::Ok,
          "valid MKKV staging succeeds");
    valid_staged.layers.back().v_f32[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(commit_staged_mkkv(std::move(valid_staged), mkkv_slots, err, /*verify_finite=*/true) ==
              Status::ValidationError,
          "commit_staged_mkkv(verify_finite=true) rejects NaN in staged layer");
    CHECK(mkkv_slots.size() == 1 && mkkv_slots[5].k_f32 == sentinel.k_f32,
          "MKKV sentinel untouched on failed verified commit");

    // Hand-built untrusted StagedMkkvPage (validated_by_stage == false) still rejects NaN.
    StagedMkkvPage untrusted;
    untrusted.n_tokens = 1;
    untrusted.n_kv_heads = 1;
    untrusted.layers.push_back(StagedMkkvLayer{
        5, 4, true, StagingDType::F32, {1.0f, 2.0f, 3.0f, 4.0f},
        {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f}, {}, {}});
    CHECK(commit_staged_mkkv(std::move(untrusted), mkkv_slots, err) == Status::ValidationError,
          "untrusted StagedMkkvPage with NaN rejected by default commit");
    CHECK(mkkv_slots.size() == 1 && mkkv_slots[5].k_f32 == sentinel.k_f32,
          "MKKV sentinel untouched on untrusted NaN commit");

    // Duplicate layer_id fails default fast-path commit without touching sentinel.
    StagedMkkvPage dup_staged;
    CHECK(stage_mkkv_page(valid_mkkv, true, 24, 0, 0, std::nullopt, dup_staged, err) == Status::Ok,
          "valid MKKV staging for dup test succeeds");
    dup_staged.layers.push_back(dup_staged.layers.front());
    CHECK(commit_staged_mkkv(std::move(dup_staged), mkkv_slots, err) == Status::ValidationError,
          "commit_staged_mkkv rejects duplicate layer_id");
    CHECK(mkkv_slots.size() == 1 && mkkv_slots[5].k_f32 == sentinel.k_f32,
          "MKKV sentinel untouched on duplicate layer_id commit");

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

void test_fast_sha256_and_crc32_parity() {
    // 1) Empty / null edge cases.
    uint8_t fast_dig[32]{};
    uint8_t ref_dig[32]{};
    sha256_fast(nullptr, 0u, fast_dig);
    mk_sha256(nullptr, 0u, ref_dig);
    CHECK(std::memcmp(fast_dig, ref_dig, 32u) == 0, "sha256_fast matches mk_sha256 on empty input");
    CHECK(crc32_fast(nullptr, 0u) == mk_crc32(nullptr, 0u),
          "crc32_fast matches mk_crc32 on empty input");

    // 2) Every length 0..512 + unaligned offsets 0..15 + multi-block sizes.
    std::vector<uint8_t> buf(2u * 1024u * 1024u + 32u);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7u));
    }
    for (size_t len = 0; len <= 512u; ++len) {
        const size_t off = len & 15u;
        sha256_fast(buf.data() + off, len, fast_dig);
        mk_sha256(buf.data() + off, len, ref_dig);
        CHECK(std::memcmp(fast_dig, ref_dig, 32u) == 0,
              "sha256_fast bit-exact vs mk_sha256 at len=" + std::to_string(len));
        const uint32_t fc = crc32_fast(buf.data() + off, len);
        const uint32_t rc = mk_crc32(buf.data() + off, len);
        CHECK(fc == rc, "crc32_fast bit-exact vs mk_crc32 at len=" + std::to_string(len));
    }
    for (size_t len : {size_t(1023), size_t(1024), size_t(1025), size_t(4096),
                       size_t(65537), size_t(2u * 1024u * 1024u)}) {
        sha256_fast(buf.data() + 3, len, fast_dig);
        mk_sha256(buf.data() + 3, len, ref_dig);
        CHECK(std::memcmp(fast_dig, ref_dig, 32u) == 0,
              "sha256_fast bit-exact vs mk_sha256 at large len=" + std::to_string(len));
        CHECK(crc32_fast(buf.data() + 3, len) == mk_crc32(buf.data() + 3, len),
              "crc32_fast bit-exact vs mk_crc32 at large len=" + std::to_string(len));
    }
}

void test_direct_dtype_zero_copy_and_parallel_parity(const fs::path& conf_dir) {
    std::string err;

    // 1) All official positive fixtures via zero-copy load_and_verify_confined ->
    //    stage_*_page(bundle, ..., F32/F16/Bf16) compared bit-exact against <mongrelkv.h>!
    for (const auto& entry : fs::directory_iterator(conf_dir / "positive")) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto name = entry.path().filename().string();
        const auto ext = entry.path().extension().string();
        BundlePolicy pol;
        pol.allowed_dir = (conf_dir / "positive").string();
        pol.page_path = name;
        VerifiedBundle bundle;
        CHECK(load_and_verify_confined(pol, bundle, err) == Status::Ok,
              "zero-copy load_and_verify_confined ok: " + name + " (" + err + ")");
        CHECK(bundle.page_bytes.empty(), "VerifiedBundle avoids redundant page_bytes copy: " + name);
        CHECK(bundle.page_data() != nullptr && bundle.page_size() > 0u && bundle.parsed_cache != nullptr,
              "VerifiedBundle exposes zero-copy page_data/parsed_cache: " + name);

        if (ext == ".mkkv") {
            mk_mkkv_page_t ref{};
            CHECK(mk_mkkv_parse(bundle.page_data(), bundle.page_size(), 1, &ref) == MK_OK,
                  "ref mk_mkkv_parse ok: " + name);

            StagedMkkvPage s_f32, s_f16, s_bf16;
            CHECK(stage_mkkv_page(bundle, true, 24, 0, 0, std::nullopt, s_f32, err, StagingDType::F32) == Status::Ok,
                  "bundle stage_mkkv_page F32 ok: " + name);
            CHECK(stage_mkkv_page(bundle, true, 24, 0, 0, std::nullopt, s_f16, err, StagingDType::F16) == Status::Ok,
                  "bundle stage_mkkv_page F16 ok: " + name);
            CHECK(stage_mkkv_page(bundle, true, 24, 0, 0, std::nullopt, s_bf16, err, StagingDType::Bf16) == Status::Ok,
                  "bundle stage_mkkv_page Bf16 ok: " + name);
            CHECK(s_f32.layers.size() == ref.n_layers, "MKKV layer count matches ref");

            for (size_t li = 0; li < ref.n_layers; ++li) {
                const size_t n_el = static_cast<size_t>(ref.n_tokens) * ref.n_kv_heads * ref.layers[li].head_dim;
                std::vector<float> ref_k(n_el), ref_v(n_el);
                CHECK(mk_mkkv_dequantize_layer(&ref, li, ref_k.data(), ref_v.data(), n_el) == MK_OK,
                      "ref mk_mkkv_dequantize_layer ok");
                CHECK(s_f32.layers[li].k_f32.size() == n_el && s_f32.layers[li].v_f32.size() == n_el,
                      "F32 MKKV size matches ref");
                CHECK(s_f16.layers[li].k_f32.empty() && s_f16.layers[li].v_f32.empty(),
                      "F16 MKKV staging allocates zero FP32 buffers");
                CHECK(s_bf16.layers[li].k_f32.empty() && s_bf16.layers[li].v_f32.empty(),
                      "BF16 MKKV staging allocates zero FP32 buffers");
                for (size_t i = 0; i < n_el; ++i) {
                    CHECK(std::memcmp(&s_f32.layers[li].k_f32[i], &ref_k[i], 4u) == 0,
                          "MKKV F32 K bit-exact vs ref");
                    CHECK(std::memcmp(&s_f32.layers[li].v_f32[i], &ref_v[i], 4u) == 0,
                          "MKKV F32 V bit-exact vs ref");
                    uint16_t rk16 = 0, rv16 = 0, rkb16 = 0, rvb16 = 0;
                    CHECK(mk_f32_to_f16_finite(ref_k[i], &rk16) == MK_OK &&
                          mk_f32_to_f16_finite(ref_v[i], &rv16) == MK_OK &&
                          mk_f32_to_bf16_finite(ref_k[i], &rkb16) == MK_OK &&
                          mk_f32_to_bf16_finite(ref_v[i], &rvb16) == MK_OK,
                          "ref narrow finite ok");
                    CHECK(s_f16.layers[li].k_u16[i] == rk16 && s_f16.layers[li].v_u16[i] == rv16,
                          "MKKV direct F16 bit-exact vs ref");
                    CHECK(s_bf16.layers[li].k_u16[i] == rkb16 && s_bf16.layers[li].v_u16[i] == rvb16,
                          "MKKV direct Bf16 bit-exact vs ref");
                }
            }
            mk_mkkv_page_free(&ref);
        } else if (ext == ".mhsp") {
            mk_mhsp_page_t ref{};
            CHECK(mk_mhsp_decode(bundle.page_data(), bundle.page_size(), &ref) == MK_OK,
                  "ref mk_mhsp_decode ok: " + name);
            StagedMhspPage s_f32, s_f16, s_bf16;
            CHECK(stage_mhsp_page(bundle, 64, s_f32, err, StagingDType::F32) == Status::Ok,
                  "bundle stage_mhsp_page F32 ok: " + name);
            CHECK(stage_mhsp_page(bundle, 64, s_f16, err, StagingDType::F16) == Status::Ok,
                  "bundle stage_mhsp_page F16 ok: " + name);
            CHECK(stage_mhsp_page(bundle, 64, s_bf16, err, StagingDType::Bf16) == Status::Ok,
                  "bundle stage_mhsp_page Bf16 ok: " + name);
            const size_t kv_el = static_cast<size_t>(ref.envelope.n_pos) *
                                 ref.header.n_kv_heads * ref.header.head_dim;
            for (size_t li = 0; li < ref.n_layer_rows; ++li) {
                if ((ref.layers[li].row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
                    std::vector<float> ref_k(kv_el), ref_v(kv_el);
                    CHECK(mk_hybrid_kv_dequantize(
                              ref.layers[li].k_bytes, ref.layers[li].kv_bytes_len,
                              ref.header.kv_type, ref.envelope.n_pos,
                              ref.header.n_kv_heads, ref.header.head_dim,
                              ref_k.data(), kv_el) == MK_OK,
                          "ref MHSP K dequant ok");
                    CHECK(mk_hybrid_kv_dequantize(
                              ref.layers[li].v_bytes, ref.layers[li].kv_bytes_len,
                              ref.header.kv_type, ref.envelope.n_pos,
                              ref.header.n_kv_heads, ref.header.head_dim,
                              ref_v.data(), kv_el) == MK_OK,
                          "ref MHSP V dequant ok");
                    CHECK(s_f16.layers[li].k_f32.empty() && s_bf16.layers[li].k_f32.empty(),
                          "MHSP compact F16/Bf16 staging allocates zero FP32 KV");
                    for (size_t i = 0; i < kv_el; ++i) {
                        uint16_t rk16 = 0, rv16 = 0, rkb16 = 0, rvb16 = 0;
                        CHECK(mk_f32_to_f16_finite(ref_k[i], &rk16) == MK_OK &&
                              mk_f32_to_f16_finite(ref_v[i], &rv16) == MK_OK &&
                              mk_f32_to_bf16_finite(ref_k[i], &rkb16) == MK_OK &&
                              mk_f32_to_bf16_finite(ref_v[i], &rvb16) == MK_OK,
                              "ref MHSP narrow ok");
                        CHECK(std::memcmp(&s_f32.layers[li].k_f32[i], &ref_k[i], 4u) == 0 &&
                              std::memcmp(&s_f32.layers[li].v_f32[i], &ref_v[i], 4u) == 0,
                              "MHSP F32 KV bit-exact vs ref");
                        CHECK(s_f16.layers[li].k_u16[i] == rk16 && s_f16.layers[li].v_u16[i] == rv16,
                              "MHSP direct F16 KV bit-exact vs ref");
                        CHECK(s_bf16.layers[li].k_u16[i] == rkb16 && s_bf16.layers[li].v_u16[i] == rvb16,
                              "MHSP direct Bf16 KV bit-exact vs ref");
                    }
                }
                if (ref.layers[li].gdn_state_len > 0u) {
                    CHECK(s_f16.layers[li].gdn_state_f32.size() == ref.layers[li].gdn_state_len,
                          "MHSP GDN recurrent state length matches ref");
                    CHECK(std::memcmp(s_f16.layers[li].gdn_state_f32.data(),
                                      ref.layers[li].gdn_state,
                                      ref.layers[li].gdn_state_len * sizeof(float)) == 0,
                          "MHSP GDN recurrent state bit-exact vs ref");
                }
            }
            mk_mhsp_page_free(&ref);
        } else if (ext == ".chsp") {
            mk_chsp_page_t ref{};
            CHECK(mk_chsp_decode(bundle.page_data(), bundle.page_size(), &ref) == MK_OK,
                  "ref mk_chsp_decode ok: " + name);
            StagedChspPage s_f32, s_f16, s_bf16;
            CHECK(stage_chsp_page(bundle, 0, 0, s_f32, err, StagingDType::F32) == Status::Ok,
                  "bundle stage_chsp_page F32 ok: " + name);
            CHECK(stage_chsp_page(bundle, 0, 0, s_f16, err, StagingDType::F16) == Status::Ok,
                  "bundle stage_chsp_page F16 ok: " + name);
            CHECK(stage_chsp_page(bundle, 0, 0, s_bf16, err, StagingDType::Bf16) == Status::Ok,
                  "bundle stage_chsp_page Bf16 ok: " + name);
            const size_t kv_el = static_cast<size_t>(ref.envelope.n_pos) *
                                 ref.header.n_kv_heads * ref.header.head_dim;
            for (size_t ai = 0; ai < ref.n_attn_layers; ++ai) {
                std::vector<float> ref_k(kv_el), ref_v(kv_el);
                CHECK(mk_hybrid_kv_dequantize(
                          ref.attn_layers[ai].k_bytes, ref.attn_layers[ai].kv_bytes_len,
                          ref.header.kv_type, ref.envelope.n_pos,
                          ref.header.n_kv_heads, ref.header.head_dim,
                          ref_k.data(), kv_el) == MK_OK,
                      "ref CHSP K dequant ok");
                CHECK(mk_hybrid_kv_dequantize(
                          ref.attn_layers[ai].v_bytes, ref.attn_layers[ai].kv_bytes_len,
                          ref.header.kv_type, ref.envelope.n_pos,
                          ref.header.n_kv_heads, ref.header.head_dim,
                          ref_v.data(), kv_el) == MK_OK,
                      "ref CHSP V dequant ok");
                CHECK(s_f16.attn_layers[ai].k_f32.empty() && s_bf16.attn_layers[ai].k_f32.empty(),
                      "CHSP compact F16/Bf16 staging allocates zero FP32 KV");
                for (size_t i = 0; i < kv_el; ++i) {
                    uint16_t rk16 = 0, rv16 = 0, rkb16 = 0, rvb16 = 0;
                    CHECK(mk_f32_to_f16_finite(ref_k[i], &rk16) == MK_OK &&
                          mk_f32_to_f16_finite(ref_v[i], &rv16) == MK_OK &&
                          mk_f32_to_bf16_finite(ref_k[i], &rkb16) == MK_OK &&
                          mk_f32_to_bf16_finite(ref_v[i], &rvb16) == MK_OK,
                          "ref CHSP narrow ok");
                    CHECK(std::memcmp(&s_f32.attn_layers[ai].k_f32[i], &ref_k[i], 4u) == 0 &&
                          std::memcmp(&s_f32.attn_layers[ai].v_f32[i], &ref_v[i], 4u) == 0,
                          "CHSP F32 KV bit-exact vs ref");
                    CHECK(s_f16.attn_layers[ai].k_u16[i] == rk16 && s_f16.attn_layers[ai].v_u16[i] == rv16,
                          "CHSP direct F16 KV bit-exact vs ref");
                    CHECK(s_bf16.attn_layers[ai].k_u16[i] == rkb16 && s_bf16.attn_layers[ai].v_u16[i] == rvb16,
                          "CHSP direct Bf16 KV bit-exact vs ref");
                }
            }
            mk_chsp_page_free(&ref);
        }
    }

    // 2) Large multi-threaded (> 4 MiB) MKKV v2 mixed (BF16 + INT8_G32 + INT4_G32) with
    //    pos_offset=0 AND pos_offset=512 FP64 RoPE rebasing, plus FP16 overflow & -128 fail-closed!
    const uint32_t n_tokens = 1024u;
    const uint16_t n_kv = 2u;
    const uint16_t hd = 512u;
    const size_t n_el = static_cast<size_t>(n_tokens) * n_kv * hd;
    std::vector<float> k_in(n_el), v_in(n_el);
    for (size_t i = 0; i < n_el; ++i) {
        k_in[i] = (static_cast<float>((i * 37u) % 1000u) - 500.0f) * 0.004f;
        v_in[i] = (static_cast<float>((i * 53u) % 1000u) - 500.0f) * 0.004f;
    }
    const mk_mkkv_layer_input_t inputs[4] = {
        {5, hd, 1, MK_MKKV_QUANT_BF16, k_in.data(), v_in.data()},
        {11, hd, 1, MK_MKKV_QUANT_INT4_G32, k_in.data(), v_in.data()},
        {17, hd, 1, MK_MKKV_QUANT_INT4_G32, k_in.data(), v_in.data()},
        {23, hd, 1, MK_MKKV_QUANT_INT8_G32, k_in.data(), v_in.data()},
    };
    uint8_t* raw_wire = nullptr;
    size_t raw_wire_len = 0;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv, inputs, 4u, 1,
                            &raw_wire, &raw_wire_len) == MK_OK,
          "encoded large MKKV v2 mixed page");
    std::vector<uint8_t> large_wire(raw_wire, raw_wire + raw_wire_len);
    mk_free(raw_wire);

    RopeRebaseConfig rope_cfg;
    rope_cfg.style = RopeStyle::Proportional;
    rope_cfg.head_dim = hd;
    rope_cfg.rope_dim = 128;
    rope_cfg.rope_base = 1000000.0;
    rope_cfg.freq_scale = 1.0;

    mk_mkkv_page_t ref_large{};
    CHECK(mk_mkkv_parse(large_wire.data(), large_wire.size(), 1, &ref_large) == MK_OK,
          "ref parse large MKKV v2 ok");

    for (uint32_t pos_off : {0u, 512u}) {
        StagedMkkvPage sf32, sf16, sbf16;
        const std::optional<RopeRebaseConfig> r_opt =
            (pos_off > 0u) ? std::optional<RopeRebaseConfig>(rope_cfg) : std::nullopt;
        CHECK(stage_mkkv_page(large_wire, true, 24, pos_off, 0, r_opt, sf32, err, StagingDType::F32) == Status::Ok,
              "parallel large MKKV F32 ok");
        CHECK(stage_mkkv_page(large_wire, true, 24, pos_off, 0, r_opt, sf16, err, StagingDType::F16) == Status::Ok,
              "parallel large MKKV F16 ok");
        CHECK(stage_mkkv_page(large_wire, true, 24, pos_off, 0, r_opt, sbf16, err, StagingDType::Bf16) == Status::Ok,
              "parallel large MKKV Bf16 ok");
        for (size_t li = 0; li < 4u; ++li) {
            std::vector<float> ref_k(n_el), ref_v(n_el);
            CHECK(mk_mkkv_dequantize_layer(&ref_large, li, ref_k.data(), ref_v.data(), n_el) == MK_OK,
                  "ref large dequant ok");
            if (pos_off > 0u) {
                CHECK(rebase_mkkv_layer_keys(ref_k, static_cast<size_t>(n_tokens) * n_kv,
                                             pos_off, 0, rope_cfg, err) == Status::Ok,
                      "ref large RoPE rebase ok");
            }
            CHECK(sf16.layers[li].k_f32.empty() && sbf16.layers[li].k_f32.empty(),
                  "parallel compact MKKV allocates zero FP32");
            bool f32_match = (std::memcmp(sf32.layers[li].k_f32.data(), ref_k.data(), n_el * 4u) == 0 &&
                              std::memcmp(sf32.layers[li].v_f32.data(), ref_v.data(), n_el * 4u) == 0);
            CHECK(f32_match, "parallel large MKKV F32 bit-exact vs ref");
            bool f16_match = true;
            bool bf16_match = true;
            for (size_t i = 0; i < n_el; ++i) {
                uint16_t rk16 = 0, rv16 = 0, rkb16 = 0, rvb16 = 0;
                mk_f32_to_f16_finite(ref_k[i], &rk16);
                mk_f32_to_f16_finite(ref_v[i], &rv16);
                mk_f32_to_bf16_finite(ref_k[i], &rkb16);
                mk_f32_to_bf16_finite(ref_v[i], &rvb16);
                if (sf16.layers[li].k_u16[i] != rk16 || sf16.layers[li].v_u16[i] != rv16) {
                    f16_match = false;
                    break;
                }
                if (sbf16.layers[li].k_u16[i] != rkb16 || sbf16.layers[li].v_u16[i] != rvb16) {
                    bf16_match = false;
                    break;
                }
            }
            CHECK(f16_match, "parallel large MKKV F16 bit-exact vs ref");
            CHECK(bf16_match, "parallel large MKKV Bf16 bit-exact vs ref");
        }
    }
    mk_mkkv_page_free(&ref_large);

    // 3) Fail-closed FP16 overflow on BF16 value 100000.0f (ok in F32 & Bf16, rejected in F16!).
    const size_t small_el = 4u * n_kv * hd;
    std::vector<float> big_k(small_el, 1.0f), big_v(small_el, 1.0f);
    big_k[7] = 100000.0f;
    const mk_mkkv_layer_input_t big_inputs[4] = {
        {5, hd, 1, MK_MKKV_QUANT_BF16, big_k.data(), big_v.data()},
        {11, hd, 1, MK_MKKV_QUANT_BF16, big_k.data(), big_v.data()},
        {17, hd, 1, MK_MKKV_QUANT_BF16, big_k.data(), big_v.data()},
        {23, hd, 1, MK_MKKV_QUANT_BF16, big_k.data(), big_v.data()},
    };
    uint8_t* big_raw = nullptr;
    size_t big_len = 0;
    CHECK(mk_mkkv_encode_v1(MK_SCOPE_FA_5_11_17_23, MK_MKKV_QUANT_BF16, 4u, n_kv, big_inputs, 4u, 1,
                            &big_raw, &big_len) == MK_OK,
          "encoded BF16 overflow test page");
    std::vector<uint8_t> big_wire(big_raw, big_raw + big_len);
    mk_free(big_raw);
    StagedMkkvPage s_tmp;
    CHECK(stage_mkkv_page(big_wire, true, 24, 0, 0, std::nullopt, s_tmp, err, StagingDType::Bf16) == Status::Ok,
          "100000.0f accepted in direct Bf16 staging");
    CHECK(stage_mkkv_page(big_wire, true, 24, 0, 0, std::nullopt, s_tmp, err, StagingDType::F16) == Status::ValidationError,
          "100000.0f overflows F16 and fails closed in direct F16 staging");

    // 4) Non-canonical INT8_G32 -128 (0x80) rejected in ALL dtypes and in load_and_verify_confined!
    const mk_mkkv_layer_input_t q8_inputs[4] = {
        {5, hd, 1, MK_MKKV_QUANT_INT8_G32, big_v.data(), big_v.data()},
        {11, hd, 1, MK_MKKV_QUANT_INT8_G32, big_v.data(), big_v.data()},
        {17, hd, 1, MK_MKKV_QUANT_INT8_G32, big_v.data(), big_v.data()},
        {23, hd, 1, MK_MKKV_QUANT_INT8_G32, big_v.data(), big_v.data()},
    };
    uint8_t* q8_raw = nullptr;
    size_t q8_len = 0;
    CHECK(mk_mkkv_encode_v1(MK_SCOPE_FA_5_11_17_23, MK_MKKV_QUANT_INT8_G32, 4u, n_kv, q8_inputs, 4u, 1,
                            &q8_raw, &q8_len) == MK_OK,
          "encoded INT8_G32 test page");
    std::vector<uint8_t> bad_q8(q8_raw, q8_raw + q8_len);
    mk_free(q8_raw);
    bad_q8[20u + 22u] = 0x80u;  // -128 in layer 5 k_data[0]
    for (StagingDType dt : {StagingDType::F32, StagingDType::F16, StagingDType::Bf16}) {
        CHECK(stage_mkkv_page(bad_q8, true, 24, 0, 0, std::nullopt, s_tmp, err, dt) == Status::ValidationError,
              "non-canonical INT8 -128 rejected in direct staging");
    }
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("mtplx_mk_neg_num_" + std::to_string(::getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    write_raw_file(tmp_dir / "bad_i8.mkkv", bad_q8);
    BundlePolicy bad_pol;
    bad_pol.allowed_dir = tmp_dir.string();
    bad_pol.page_path = "bad_i8.mkkv";
    VerifiedBundle bad_bun;
    CHECK(load_and_verify_confined(bad_pol, bad_bun, err) == Status::ValidationError,
          "load_and_verify_confined rejects non-canonical INT8 -128");
    fs::remove_all(tmp_dir);
}

void test_scope_8_generic_global_30l_60l_e2b() {
    auto build_scope8 = [](uint16_t ver, uint16_t nkv, uint32_t ntok,
                           const std::vector<uint16_t>& lids, uint16_t hd,
                           uint8_t v1_is_glob = 1u) {
        std::vector<uint8_t> out;
        auto push_u16 = [&](uint16_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>(v >> 8u));
        };
        auto push_u32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
        };
        out.insert(out.end(), {'M', 'K', 'K', 'V'});
        push_u16(ver);
        out.push_back(8u);  // generic_global
        out.push_back(ver == 1u ? 0u : 0xFFu);
        push_u16(0u);
        push_u16(nkv);
        push_u32(ntok);
        push_u16(static_cast<uint16_t>(lids.size()));
        push_u16(0u);
        const uint32_t dlen = ntok * nkv * hd * 2u;
        for (uint16_t lid : lids) {
            push_u16(lid);
            push_u16(hd);
            if (ver == 1u) {
                out.push_back(v1_is_glob);
                out.push_back(0u);
            } else {
                out.push_back(1u);  // BF16 v2
                out.push_back(0u);
                out.push_back(0u);
                out.push_back(0u);
            }
            push_u32(dlen);
            push_u32(dlen);
            push_u32(0u);
            push_u32(0u);
            for (uint32_t b = 0; b < 2u * dlen; b += 2u) {
                out.push_back(0x80u);
                out.push_back(0x3Fu);  // BF16 1.0f
            }
        }
        return out;
    };

    std::string err;
    RopeRebaseConfig rope;
    rope.style = RopeStyle::Proportional;
    rope.head_dim = 512;
    rope.rope_dim = 128;
    rope.rope_base = 1000000.0;

    // 1. Gemma 4 30L (2 global KV heads, [5,11,17,23,29]) v2 + RoPE rebase
    {
        auto wire = build_scope8(2u, 2u, 4u, {5, 11, 17, 23, 29}, 512u);
        StagedMkkvPage staged;
        CHECK(stage_mkkv_page(wire, false, 30u, 16u, 0u, rope, staged, err, StagingDType::F32) == Status::Ok,
              "Gemma 4 30L scope_id=8 v2 stages with RoPE rebase: " + err);
        CHECK(staged.scope == 8u && !staged.has_local_layers && staged.layers.size() == 5u,
              "30L staged metadata matches");
        CHECK(stage_mkkv_page(wire, true, 30u, 0u, 0u, std::nullopt, staged, err) == Status::ValidationError,
              "strict_bolt_geometry=true rejects scope_id=8");
    }
    // 2. Gemma 4 60L (4 global KV heads, [5,11,...,59]) v1
    {
        auto wire = build_scope8(1u, 4u, 2u, {5, 11, 17, 23, 29, 35, 41, 47, 53, 59}, 512u);
        StagedMkkvPage staged;
        CHECK(stage_mkkv_page(wire, false, 60u, 0u, 0u, std::nullopt, staged, err, StagingDType::Bf16) == Status::Ok,
              "Gemma 4 60L scope_id=8 v1 stages: " + err);
        CHECK(staged.layers.size() == 10u, "60L has 10 global layers");
    }
    // 3. Gemma 4 E2B (1 global KV head, [4,9,14]) v2
    {
        auto wire = build_scope8(2u, 1u, 3u, {4, 9, 14}, 512u);
        StagedMkkvPage staged;
        CHECK(stage_mkkv_page(wire, false, 35u, 0u, 0u, std::nullopt, staged, err, StagingDType::F16) == Status::Ok,
              "Gemma 4 E2B scope_id=8 v2 stages: " + err);
        CHECK(staged.layers.size() == 3u, "E2B has 3 global layers");
    }
    // 4. Negative cases: non-ascending, duplicate, v1 is_global=0, n_layers=0, n_layers=65
    {
        StagedMkkvPage staged;
        CHECK(stage_mkkv_page(build_scope8(2u, 2u, 2u, {11, 5}, 64u), false, 30u, 0u, 0u, std::nullopt, staged, err) != Status::Ok,
              "scope_id=8 rejects non-ascending");
        CHECK(stage_mkkv_page(build_scope8(2u, 2u, 2u, {5, 5}, 64u), false, 30u, 0u, 0u, std::nullopt, staged, err) != Status::Ok,
              "scope_id=8 rejects duplicate layer_id");
        CHECK(stage_mkkv_page(build_scope8(1u, 2u, 2u, {5, 11}, 64u, 0u), false, 30u, 0u, 0u, std::nullopt, staged, err) != Status::Ok,
              "scope_id=8 v1 rejects is_global=0");
        CHECK(stage_mkkv_page(build_scope8(2u, 2u, 2u, {}, 64u), false, 30u, 0u, 0u, std::nullopt, staged, err) != Status::Ok,
              "scope_id=8 rejects n_layers=0");
        std::vector<uint16_t> too_many(65u);
        for (uint16_t i = 0; i < 65u; ++i) too_many[i] = i;
        CHECK(stage_mkkv_page(build_scope8(2u, 1u, 1u, too_many, 32u), false, 80u, 0u, 0u, std::nullopt, staged, err) != Status::Ok,
              "scope_id=8 rejects n_layers=65");
    }
}

void test_bundle_policy_expected_sha256_and_crc32_pins() {
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("mtplx_mk_sha256_pin_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // Build a minimal valid MKKV v2 scope_id=8 BF16 page.
    std::vector<uint8_t> wire;
    auto push_u16 = [&](uint16_t v) {
        wire.push_back(static_cast<uint8_t>(v & 0xFFu));
        wire.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    };
    auto push_u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) wire.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    };
    wire.insert(wire.end(), {'M', 'K', 'K', 'V'});
    push_u16(2u);
    wire.push_back(8u);     // scope_id = 8 (generic_global)
    wire.push_back(0xFFu);  // mixed_v2
    push_u16(0u);           // group_size
    push_u16(1u);           // n_kv_heads
    push_u32(2u);           // n_tokens
    push_u16(1u);           // n_layers
    push_u16(0u);           // flags
    const uint32_t dlen = 2u * 1u * 32u * 2u;
    push_u16(5u);
    push_u16(32u);
    wire.push_back(1u);  // BF16
    wire.push_back(0u);
    wire.push_back(0u);
    wire.push_back(0u);
    push_u32(dlen);
    push_u32(dlen);
    push_u32(0u);
    push_u32(0u);
    for (uint32_t i = 0; i < dlen; ++i) wire.push_back((i & 1u) ? 0x3Fu : 0x80u);
    for (uint32_t i = 0; i < dlen; ++i) wire.push_back((i & 1u) ? 0x3Fu : 0x80u);

    const fs::path page_file = tmp_dir / "pinned.mkkv";
    write_raw_file(page_file, wire);

    uint8_t digest[32]{};
    sha256_fast(wire.data(), wire.size(), digest);
    char hex_buf[65]{};
    mk_hex_encode(digest, 32u, hex_buf);
    const std::string good_sha(hex_buf);
    const uint32_t good_crc = crc32_fast(wire.data(), wire.size());

    std::string err;
    VerifiedBundle bundle;
    BundlePolicy pol;
    pol.allowed_dir = tmp_dir.string();
    pol.page_path = "pinned.mkkv";
    pol.check_crc32 = true;
    pol.expected_crc32 = good_crc;
    pol.expected_sha256 = good_sha;
    CHECK(load_and_verify_confined(pol, bundle, err) == Status::Ok,
          "matching expected_sha256 + expected_crc32 succeeds: " + err);
    CHECK(bundle.page_sha256 == good_sha, "bundle.page_sha256 matches computed digest");

    // Wrong SHA-256 fails closed with SecurityError.
    BundlePolicy bad_sha = pol;
    bad_sha.expected_sha256[0] = (bad_sha.expected_sha256[0] == 'a') ? 'b' : 'a';
    CHECK(load_and_verify_confined(bad_sha, bundle, err) == Status::SecurityError,
          "mismatched expected_sha256 rejected fail-closed");

    // Malformed SHA-256 fails closed.
    BundlePolicy malformed_sha = pol;
    malformed_sha.expected_sha256 = "not-a-valid-sha256";
    CHECK(load_and_verify_confined(malformed_sha, bundle, err) == Status::SecurityError,
          "malformed expected_sha256 rejected fail-closed");

    // Embedded NUL in expected_sha256 rejected.
    BundlePolicy nul_sha = pol;
    nul_sha.expected_sha256 = good_sha.substr(0, 10) + std::string(1, '\0') + good_sha.substr(11);
    CHECK(load_and_verify_confined(nul_sha, bundle, err) == Status::SecurityError,
          "embedded NUL in expected_sha256 rejected fail-closed");

    // Wrong CRC32 with valid SHA-256 fails closed.
    BundlePolicy bad_crc = pol;
    bad_crc.expected_crc32 = good_crc ^ 0x1u;
    CHECK(load_and_verify_confined(bad_crc, bundle, err) != Status::Ok,
          "mismatched expected_crc32 rejected even with matching expected_sha256");

    fs::remove_all(tmp_dir, ec);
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
    test_scope_8_generic_global_30l_60l_e2b();
    test_bundle_policy_expected_sha256_and_crc32_pins();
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
        test_fast_sha256_and_crc32_parity();
        test_rope_golden_and_guards(conf_dir);
        test_conformance_positive_and_negative(conf_dir);
        test_two_phase_atomic_sentinel(conf_dir);
        test_security_confinement_and_bundle(conf_dir);
        test_direct_dtype_zero_copy_and_parallel_parity(conf_dir);
    }
#endif

    if (g_failures == 0) {
        std::cout << "[PASS] All MTPLX C++20 MongrelKV tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " assertion(s) failed.\n";
    return 1;
}
