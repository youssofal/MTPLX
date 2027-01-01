#include "mongrelkv.h"

#ifndef MTPLX_HAS_MONGRELKV
#define MTPLX_HAS_MONGRELKV 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <system_error>
#include <thread>
#include <utility>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define MTPLX_MK_X86_SIMD 1
#else
#define MTPLX_MK_X86_SIMD 0
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_acle.h>
#include <arm_neon.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#define MTPLX_MK_ARM64_SIMD 1
#else
#define MTPLX_MK_ARM64_SIMD 0
#endif

#if MTPLX_HAS_MONGRELKV
#define MONGRELKV_IMPLEMENTATION
#include <mongrelkv.h>
#endif

namespace mtplx::mongrelkv {

namespace {

// ----------------------------------------------------------------------------
// Portable + Hardware-Dispatched IEEE-802.3 CRC32 (PCLMULQDQ / ARM64 / Slicing-by-8)
// ----------------------------------------------------------------------------

struct Crc32Tables {
    uint32_t tbl[8][256];

    Crc32Tables() noexcept {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            tbl[0][i] = c;
        }
        for (int s = 1; s < 8; ++s) {
            for (uint32_t i = 0; i < 256u; ++i) {
                const uint32_t prev = tbl[s - 1][i];
                tbl[s][i] = (prev >> 8u) ^ tbl[0][prev & 0xFFu];
            }
        }
    }
};

const Crc32Tables& crc32_tables() noexcept {
    static const Crc32Tables tables{};
    return tables;
}

uint32_t crc32_update_slice8(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    const auto& t = crc32_tables().tbl;
    while (len >= 8u) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        std::memcpy(&lo, data, 4u);
        std::memcpy(&hi, data + 4u, 4u);
        lo ^= crc;
        crc = t[7][lo & 0xFFu] ^
              t[6][(lo >> 8u) & 0xFFu] ^
              t[5][(lo >> 16u) & 0xFFu] ^
              t[4][(lo >> 24u) & 0xFFu] ^
              t[3][hi & 0xFFu] ^
              t[2][(hi >> 8u) & 0xFFu] ^
              t[1][(hi >> 16u) & 0xFFu] ^
              t[0][(hi >> 24u) & 0xFFu];
        data += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        crc = (crc >> 8u) ^ t[0][(crc ^ *data) & 0xFFu];
        ++data;
        --len;
    }
    return crc;
}

#if MTPLX_MK_X86_SIMD

struct X86CpuFeatures {
    bool has_sha_ni = false;
    bool has_pclmul_sse41 = false;

    X86CpuFeatures() noexcept {
        const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
        if (max_leaf >= 1u) {
            unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
            __cpuid(1, eax, ebx, ecx, edx);
            const bool ssse3 = (ecx & (1u << 9u)) != 0u;
            const bool sse41 = (ecx & (1u << 19u)) != 0u;
            const bool pclmul = (ecx & (1u << 1u)) != 0u;
            has_pclmul_sse41 = pclmul && sse41;
            if (max_leaf >= 7u && ssse3 && sse41) {
                unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
                __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
                has_sha_ni = (ebx7 & (1u << 29u)) != 0u;
            }
        }
    }
};

const X86CpuFeatures& x86_features() noexcept {
    static const X86CpuFeatures feat{};
    return feat;
}

__attribute__((target("pclmul,sse4.1")))
uint32_t crc32_update_pclmul(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (len < 64u) {
        return crc32_update_slice8(crc, data, len);
    }

    const __m128i k1k2 = _mm_set_epi64x(
        static_cast<long long>(0x1c6e41596ULL),
        static_cast<long long>(0x154442bd4ULL));
    const __m128i k3k4 = _mm_set_epi64x(
        static_cast<long long>(0x0ccaa009eULL),
        static_cast<long long>(0x1751997d0ULL));
    const __m128i k5 = _mm_set_epi64x(0, static_cast<long long>(0x163cd6124ULL));
    const __m128i mu_poly = _mm_set_epi64x(
        static_cast<long long>(0x1db710641ULL),
        static_cast<long long>(0x1f7011641ULL));
    const __m128i mask32 = _mm_set_epi32(0, 0, 0, static_cast<int>(0xFFFFFFFFu));

    __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48));
    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128(static_cast<int>(crc)));
    data += 64u;
    len -= 64u;

#define MTPLX_PCLMUL_FOLD(v_, k_, next_) \
    _mm_xor_si128( \
        _mm_xor_si128(_mm_clmulepi64_si128((v_), (k_), 0x00), \
                      _mm_clmulepi64_si128((v_), (k_), 0x11)), \
        (next_))

    while (len >= 64u) {
        x0 = MTPLX_PCLMUL_FOLD(x0, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data)));
        x1 = MTPLX_PCLMUL_FOLD(x1, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16)));
        x2 = MTPLX_PCLMUL_FOLD(x2, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32)));
        x3 = MTPLX_PCLMUL_FOLD(x3, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48)));
        data += 64u;
        len -= 64u;
    }

    x1 = MTPLX_PCLMUL_FOLD(x0, k3k4, x1);
    x2 = MTPLX_PCLMUL_FOLD(x1, k3k4, x2);
    __m128i x = MTPLX_PCLMUL_FOLD(x2, k3k4, x3);

    while (len >= 16u) {
        x = MTPLX_PCLMUL_FOLD(x, k3k4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data)));
        data += 16u;
        len -= 16u;
    }
#undef MTPLX_PCLMUL_FOLD

    // Fold 128 -> 64 bits.
    __m128i t = _mm_clmulepi64_si128(x, k3k4, 0x10);
    x = _mm_xor_si128(t, _mm_srli_si128(x, 8));
    t = _mm_clmulepi64_si128(_mm_and_si128(x, mask32), k5, 0x00);
    x = _mm_xor_si128(t, _mm_srli_si128(x, 4));

    // Barrett reduction 64 -> 32 bits.
    __m128i t1 = _mm_clmulepi64_si128(_mm_and_si128(x, mask32), mu_poly, 0x00);
    __m128i t2 = _mm_clmulepi64_si128(_mm_and_si128(t1, mask32), mu_poly, 0x10);
    const __m128i res = _mm_xor_si128(x, t2);
    crc = static_cast<uint32_t>(_mm_extract_epi32(res, 1));

    if (len > 0u) {
        crc = crc32_update_slice8(crc, data, len);
    }
    return crc;
}

#endif  // MTPLX_MK_X86_SIMD

#if MTPLX_MK_ARM64_SIMD

struct Arm64CpuFeatures {
    bool has_sha2 = false;
    bool has_crc32 = false;

    Arm64CpuFeatures() noexcept {
#if defined(__APPLE__)
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_SHA256", &val, &sz, nullptr, 0) == 0 && val != 0) {
            has_sha2 = true;
        }
        val = 0;
        sz = sizeof(val);
        if (sysctlbyname("hw.optional.armv8_crc32", &val, &sz, nullptr, 0) == 0 && val != 0) {
            has_crc32 = true;
        }
#elif defined(__linux__)
        const unsigned long hwcap = getauxval(AT_HWCAP);
        has_sha2 = (hwcap & (1UL << 6u)) != 0UL;   // HWCAP_SHA2
        has_crc32 = (hwcap & (1UL << 7u)) != 0UL;  // HWCAP_CRC32
#endif
    }
};

const Arm64CpuFeatures& arm64_features() noexcept {
    static const Arm64CpuFeatures feat{};
    return feat;
}

__attribute__((target("+crc")))
uint32_t crc32_update_arm64(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, data, 8u);
        crc = __crc32d(crc, v);
        data += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t v = 0;
        std::memcpy(&v, data, 4u);
        crc = __crc32w(crc, v);
        data += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t v = 0;
        std::memcpy(&v, data, 2u);
        crc = __crc32h(crc, v);
        data += 2u;
        len -= 2u;
    }
    if (len > 0u) {
        crc = __crc32b(crc, *data);
    }
    return crc;
}

#endif  // MTPLX_MK_ARM64_SIMD

// ----------------------------------------------------------------------------
// Portable + Hardware-Dispatched SHA-256 (x86_64 SHA-NI / ARM64 SHA2 / Scalar)
// ----------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform_scalar(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = data + b * 64u;
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24u) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b0 = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b0;
            b0 = a;
            a = t1 + t2;
        }
        state[0] += a;
        state[1] += b0;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }
}

#if MTPLX_MK_X86_SIMD

__attribute__((target("sha,sse4.1")))
void sha256_transform_shani(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
    const __m128i shuf_mask = _mm_set_epi64x(
        static_cast<long long>(0x0c0d0e0f08090a0bULL),
        static_cast<long long>(0x0405060700010203ULL));

    // Pack {A,B,C,D} & {E,F,G,H} into state0=[F,E,B,A] and state1=[H,G,D,C].
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = data + b * 64u;
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk)), shuf_mask);
        __m128i msg = _mm_add_epi32(
            msg0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        __m128i msg1 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16)), shuf_mask);
        msg = _mm_add_epi32(
            msg1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 4)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        __m128i msg2 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32)), shuf_mask);
        msg = _mm_add_epi32(
            msg2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 8)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        __m128i msg3 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 48)), shuf_mask);
        msg = _mm_add_epi32(
            msg3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 12)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

#define MTPLX_SHANI_ROUNDS4(k_idx_, m_cur_, m_next_, m_prev1_, do_msg1_, do_msg2_)             \
    do {                                                                                       \
        __m128i mk_ = _mm_add_epi32(                                                           \
            (m_cur_), _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + (k_idx_)))); \
        state1 = _mm_sha256rnds2_epu32(state1, state0, mk_);                                   \
        if (do_msg2_) {                                                                        \
            const __m128i al_ = _mm_alignr_epi8((m_cur_), (m_prev1_), 4);                      \
            (m_next_) = _mm_add_epi32((m_next_), al_);                                         \
            (m_next_) = _mm_sha256msg2_epu32((m_next_), (m_cur_));                             \
        }                                                                                      \
        mk_ = _mm_shuffle_epi32(mk_, 0x0E);                                                    \
        state0 = _mm_sha256rnds2_epu32(state0, state1, mk_);                                   \
        if (do_msg1_) {                                                                        \
            (m_prev1_) = _mm_sha256msg1_epu32((m_prev1_), (m_cur_));                           \
        }                                                                                      \
    } while (0)

        MTPLX_SHANI_ROUNDS4(16, msg0, msg1, msg3, 1, 1);
        MTPLX_SHANI_ROUNDS4(20, msg1, msg2, msg0, 1, 1);
        MTPLX_SHANI_ROUNDS4(24, msg2, msg3, msg1, 1, 1);
        MTPLX_SHANI_ROUNDS4(28, msg3, msg0, msg2, 1, 1);
        MTPLX_SHANI_ROUNDS4(32, msg0, msg1, msg3, 1, 1);
        MTPLX_SHANI_ROUNDS4(36, msg1, msg2, msg0, 1, 1);
        MTPLX_SHANI_ROUNDS4(40, msg2, msg3, msg1, 1, 1);
        MTPLX_SHANI_ROUNDS4(44, msg3, msg0, msg2, 1, 1);
        MTPLX_SHANI_ROUNDS4(48, msg0, msg1, msg3, 1, 1);
        MTPLX_SHANI_ROUNDS4(52, msg1, msg2, msg0, 0, 1);
        MTPLX_SHANI_ROUNDS4(56, msg2, msg3, msg1, 0, 1);
        MTPLX_SHANI_ROUNDS4(60, msg3, msg0, msg2, 0, 0);
#undef MTPLX_SHANI_ROUNDS4

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);
    state1 = _mm_alignr_epi8(state1, tmp, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), state1);
}

#endif  // MTPLX_MK_X86_SIMD

#if MTPLX_MK_ARM64_SIMD

__attribute__((target("+crypto")))
void sha256_transform_arm64(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
    uint32x4_t s0 = vld1q_u32(state);
    uint32x4_t s1 = vld1q_u32(state + 4);

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = data + b * 64u;
        const uint32x4_t s0_save = s0;
        const uint32x4_t s1_save = s1;

        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));

#define MTPLX_ARM64_SHA_STEP(k_idx_, cur_)                               \
    do {                                                                 \
        const uint32x4_t t_ = vaddq_u32((cur_), vld1q_u32(kSha256K + (k_idx_))); \
        const uint32x4_t prev0_ = s0;                                    \
        s0 = vsha256hq_u32(s0, s1, t_);                                  \
        s1 = vsha256h2q_u32(s1, prev0_, t_);                             \
    } while (0)
#define MTPLX_ARM64_SHA_SCHED(a_, b_, c_, d_) \
    vsha256su1q_u32(vsha256su0q_u32((a_), (b_)), (c_), (d_))

        MTPLX_ARM64_SHA_STEP(0, m0);  m0 = MTPLX_ARM64_SHA_SCHED(m0, m1, m2, m3);
        MTPLX_ARM64_SHA_STEP(4, m1);  m1 = MTPLX_ARM64_SHA_SCHED(m1, m2, m3, m0);
        MTPLX_ARM64_SHA_STEP(8, m2);  m2 = MTPLX_ARM64_SHA_SCHED(m2, m3, m0, m1);
        MTPLX_ARM64_SHA_STEP(12, m3); m3 = MTPLX_ARM64_SHA_SCHED(m3, m0, m1, m2);

        MTPLX_ARM64_SHA_STEP(16, m0); m0 = MTPLX_ARM64_SHA_SCHED(m0, m1, m2, m3);
        MTPLX_ARM64_SHA_STEP(20, m1); m1 = MTPLX_ARM64_SHA_SCHED(m1, m2, m3, m0);
        MTPLX_ARM64_SHA_STEP(24, m2); m2 = MTPLX_ARM64_SHA_SCHED(m2, m3, m0, m1);
        MTPLX_ARM64_SHA_STEP(28, m3); m3 = MTPLX_ARM64_SHA_SCHED(m3, m0, m1, m2);

        MTPLX_ARM64_SHA_STEP(32, m0); m0 = MTPLX_ARM64_SHA_SCHED(m0, m1, m2, m3);
        MTPLX_ARM64_SHA_STEP(36, m1); m1 = MTPLX_ARM64_SHA_SCHED(m1, m2, m3, m0);
        MTPLX_ARM64_SHA_STEP(40, m2); m2 = MTPLX_ARM64_SHA_SCHED(m2, m3, m0, m1);
        MTPLX_ARM64_SHA_STEP(44, m3); m3 = MTPLX_ARM64_SHA_SCHED(m3, m0, m1, m2);

        MTPLX_ARM64_SHA_STEP(48, m0);
        MTPLX_ARM64_SHA_STEP(52, m1);
        MTPLX_ARM64_SHA_STEP(56, m2);
        MTPLX_ARM64_SHA_STEP(60, m3);
#undef MTPLX_ARM64_SHA_STEP
#undef MTPLX_ARM64_SHA_SCHED

        s0 = vaddq_u32(s0, s0_save);
        s1 = vaddq_u32(s1, s1_save);
    }

    vst1q_u32(state, s0);
    vst1q_u32(state + 4, s1);
}

#endif  // MTPLX_MK_ARM64_SIMD

void sha256_transform_dispatch(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
    if (n_blocks == 0u) {
        return;
    }
#if MTPLX_MK_X86_SIMD
    if (x86_features().has_sha_ni) {
        sha256_transform_shani(state, data, n_blocks);
        return;
    }
#elif MTPLX_MK_ARM64_SIMD
    if (arm64_features().has_sha2) {
        sha256_transform_arm64(state, data, n_blocks);
        return;
    }
#endif
    sha256_transform_scalar(state, data, n_blocks);
}

struct FastSha256Ctx {
    uint32_t state[8];
    uint64_t total_bytes = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    void init() noexcept {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        total_bytes = 0;
        buf_len = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (len == 0u || data == nullptr) {
            return;
        }
        total_bytes += static_cast<uint64_t>(len);
        if (buf_len > 0u) {
            const size_t need = 64u - buf_len;
            const size_t take = std::min(need, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64u) {
                sha256_transform_dispatch(state, buf, 1u);
                buf_len = 0u;
            }
        }
        if (len >= 64u) {
            const size_t blocks = len / 64u;
            sha256_transform_dispatch(state, data, blocks);
            data += blocks * 64u;
            len -= blocks * 64u;
        }
        if (len > 0u) {
            std::memcpy(buf, data, len);
            buf_len = len;
        }
    }

    void final(uint8_t out_digest[32]) noexcept {
        const uint64_t total_bits = total_bytes * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56u) {
            std::memset(buf + buf_len, 0, 64u - buf_len);
            sha256_transform_dispatch(state, buf, 1u);
            buf_len = 0u;
        }
        std::memset(buf + buf_len, 0, 56u - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xFFu);
        }
        sha256_transform_dispatch(state, buf, 1u);
        for (int i = 0; i < 8; ++i) {
            out_digest[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
            out_digest[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
            out_digest[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
            out_digest[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

}  // namespace

void sha256_fast(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept {
    FastSha256Ctx ctx;
    ctx.init();
    ctx.update(data, len);
    ctx.final(out_digest);
}

uint32_t crc32_fast(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    if (len > 0u && data != nullptr) {
#if MTPLX_MK_X86_SIMD
        if (x86_features().has_pclmul_sse41) {
            crc = crc32_update_pclmul(crc, data, len);
        } else {
            crc = crc32_update_slice8(crc, data, len);
        }
#elif MTPLX_MK_ARM64_SIMD
        if (arm64_features().has_crc32) {
            crc = crc32_update_arm64(crc, data, len);
        } else {
            crc = crc32_update_slice8(crc, data, len);
        }
#else
        crc = crc32_update_slice8(crc, data, len);
#endif
    }
    return crc ^ 0xFFFFFFFFu;
}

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

struct ParsedBundleState {};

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
    std::string& err,
    StagingDType target_dtype) {
    (void)page_bytes;
    (void)strict_bolt_geometry;
    (void)max_model_layers;
    (void)pos_offset;
    (void)captured_token_origin;
    (void)rope_cfg;
    (void)out;
    (void)target_dtype;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_mkkv_page(
    const VerifiedBundle& bundle,
    bool strict_bolt_geometry,
    size_t max_model_layers,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const std::optional<RopeRebaseConfig>& rope_cfg,
    StagedMkkvPage& out,
    std::string& err,
    StagingDType target_dtype) {
    (void)bundle;
    (void)strict_bolt_geometry;
    (void)max_model_layers;
    (void)pos_offset;
    (void)captured_token_origin;
    (void)rope_cfg;
    (void)out;
    (void)target_dtype;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status commit_staged_mkkv(
    StagedMkkvPage&& staged,
    std::unordered_map<uint16_t, MkkvCacheSlot>& target_slots,
    std::string& err,
    bool verify_finite) {
    (void)staged;
    (void)target_slots;
    (void)verify_finite;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_mhsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t max_model_layers,
    StagedMhspPage& out,
    std::string& err,
    StagingDType target_dtype) {
    (void)page_bytes;
    (void)max_model_layers;
    (void)out;
    (void)target_dtype;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_mhsp_page(
    const VerifiedBundle& bundle,
    size_t max_model_layers,
    StagedMhspPage& out,
    std::string& err,
    StagingDType target_dtype) {
    (void)bundle;
    (void)max_model_layers;
    (void)out;
    (void)target_dtype;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status commit_staged_mhsp(
    StagedMhspPage&& staged,
    std::unordered_map<uint16_t, MhspCacheSlot>& target_slots,
    std::string& err,
    bool verify_finite) {
    (void)staged;
    (void)target_slots;
    (void)verify_finite;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_chsp_page(
    const std::vector<uint8_t>& page_bytes,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagedChspPage& out,
    std::string& err,
    StagingDType target_dtype) {
    (void)page_bytes;
    (void)expected_mamba_layers;
    (void)expected_attn_layers;
    (void)out;
    (void)target_dtype;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status stage_chsp_page(
    const VerifiedBundle& bundle,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagedChspPage& out,
    std::string& err,
    StagingDType target_dtype) {
    (void)bundle;
    (void)expected_mamba_layers;
    (void)expected_attn_layers;
    (void)out;
    (void)target_dtype;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

Status commit_staged_chsp(
    StagedChspPage&& staged,
    ChspCacheTarget& target,
    std::string& err,
    bool verify_finite) {
    (void)staged;
    (void)target;
    (void)verify_finite;
    err = "MTPLX native module was built without canonical mongrelkv.h (MTPLX_HAS_MONGRELKV=0)";
    return Status::Unsupported;
}

#else  // MTPLX_HAS_MONGRELKV

// ----------------------------------------------------------------------------
// Zero-Copy Parsed Wire Views (cached inside VerifiedBundle::parsed_cache)
// ----------------------------------------------------------------------------

struct ParsedMkkvLayerWire {
    uint16_t layer_id = 0;
    uint16_t head_dim = 0;
    uint8_t is_global = 0;
    mk_mkkv_quant_t quant = MK_MKKV_QUANT_BF16;
    const uint8_t* k_data = nullptr;
    size_t k_data_len = 0;
    const uint8_t* v_data = nullptr;
    size_t v_data_len = 0;
    const uint8_t* k_scales_f16 = nullptr;
    size_t k_scales_len = 0;
    const uint8_t* v_scales_f16 = nullptr;
    size_t v_scales_len = 0;
};

struct ParsedMkkvWire {
    uint16_t version = 0;
    mk_mkkv_scope_t scope = MK_SCOPE_FULL_0_23;
    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    uint16_t group_size = 0;
    uint16_t n_kv_heads = 0;
    uint32_t n_tokens = 0;
    bool strict_bolt_geometry = false;
    bool numerics_validated = false;
    std::vector<ParsedMkkvLayerWire> layers;
};

struct ParsedMhspLayerWire {
    mk_mhsp_layer_row_t row{};
    const uint8_t* k_bytes = nullptr;
    const uint8_t* v_bytes = nullptr;
    size_t kv_bytes_len = 0;
    const uint8_t* indexer_ring_bytes = nullptr;
    size_t indexer_ring_el = 0;
    const uint8_t* indexer_pooled_bytes = nullptr;
    size_t indexer_pooled_el = 0;
    const uint8_t* gdn_conv_bytes = nullptr;
    size_t gdn_conv_el = 0;
    const uint8_t* gdn_state_bytes = nullptr;
    size_t gdn_state_wire_len = 0;
    size_t gdn_state_el = 0;
};

struct ParsedMhspWire {
    mk_hybrid_envelope_t envelope{};
    mk_mhsp_header_t header{};
    bool numerics_validated = false;
    std::vector<ParsedMhspLayerWire> layers;
    const uint8_t* ple_conv_bytes = nullptr;
    size_t ple_conv_el = 0;
    const uint8_t* tok_hist_bytes = nullptr;
    size_t tok_hist_el = 0;
    const uint8_t* last_h_nextn_bytes = nullptr;
    size_t last_h_nextn_el = 0;
};

struct ParsedChspMambaWire {
    const uint8_t* conv_bytes = nullptr;
    size_t conv_el = 0;
    const uint8_t* ssm_bytes = nullptr;
    size_t ssm_wire_len = 0;
    size_t ssm_el = 0;
};

struct ParsedChspAttnWire {
    const uint8_t* k_bytes = nullptr;
    const uint8_t* v_bytes = nullptr;
    size_t kv_bytes_len = 0;
};

struct ParsedChspWire {
    mk_hybrid_envelope_t envelope{};
    mk_chsp_header_t header{};
    bool numerics_validated = false;
    std::vector<ParsedChspMambaWire> mamba_layers;
    std::vector<ParsedChspAttnWire> attn_layers;
    const uint8_t* last_hidden_bytes = nullptr;
    size_t last_hidden_el = 0;
};

struct ParsedBundleState {
    Format format = Format::Unknown;
    ParsedMkkvWire mkkv;
    ParsedMhspWire mhsp;
    ParsedChspWire chsp;
};

namespace {

// ----------------------------------------------------------------------------
// Exception-Safe RAII Worker Pool & Bit-Exact Float16/BF16 LUTs
// ----------------------------------------------------------------------------

constexpr size_t kParallelMinBytes = 512u * 1024u;

struct JoinAll {
    std::vector<std::thread> workers;

    ~JoinAll() noexcept {
        for (auto& t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    JoinAll() = default;
    JoinAll(const JoinAll&) = delete;
    JoinAll& operator=(const JoinAll&) = delete;
};

template <typename Fn>
Status parallel_for_tasks(size_t n_tasks, size_t work_bytes, Fn&& fn, std::string& err) {
    if (n_tasks == 0u) {
        return Status::Ok;
    }
    const size_t hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
    const size_t n_threads = (n_tasks <= 1u || work_bytes < kParallelMinBytes)
                                 ? 1u
                                 : std::min(n_tasks, hw);
    if (n_threads <= 1u) {
        for (size_t i = 0; i < n_tasks; ++i) {
            std::string task_err;
            const Status st = fn(i, task_err);
            if (st != Status::Ok) {
                err = std::move(task_err);
                return st;
            }
        }
        return Status::Ok;
    }

    std::atomic<size_t> next_idx{0u};
    std::atomic<bool> failed{false};
    std::vector<Status> worker_status(n_threads, Status::Ok);
    std::vector<std::string> worker_err(n_threads);

    auto worker_loop = [&](size_t tid) noexcept {
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_tasks) {
                    break;
                }
                std::string local_err;
                const Status st = fn(idx, local_err);
                if (st != Status::Ok) {
                    worker_status[tid] = st;
                    worker_err[tid] = std::move(local_err);
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        } catch (const std::exception& ex) {
            worker_status[tid] = Status::InternalError;
            worker_err[tid] = ex.what();
            failed.store(true, std::memory_order_relaxed);
        } catch (...) {
            worker_status[tid] = Status::InternalError;
            worker_err[tid] = "unexpected exception in MongrelKV staging worker";
            failed.store(true, std::memory_order_relaxed);
        }
    };

    {
        JoinAll pool;
        pool.workers.reserve(n_threads - 1u);
        for (size_t t = 0; t + 1u < n_threads; ++t) {
            try {
                pool.workers.emplace_back(worker_loop, t);
            } catch (const std::system_error&) {
                // Fall back gracefully to fewer threads + calling thread inline.
                break;
            }
        }
        worker_loop(n_threads - 1u);
        // ~JoinAll() joins every spawned worker cleanly even on exception.
    }

    for (size_t t = 0; t < n_threads; ++t) {
        if (worker_status[t] != Status::Ok) {
            err = std::move(worker_err[t]);
            return worker_status[t];
        }
    }
    return Status::Ok;
}

struct FloatLuts {
    std::array<float, 65536> f16_to_f32;
    std::array<uint16_t, 65536> f16_to_bf16;
    std::array<uint16_t, 65536> bf16_to_f16;

    FloatLuts() noexcept {
        for (uint32_t i = 0; i < 65536u; ++i) {
            const uint16_t u = static_cast<uint16_t>(i);
            const float f16v = mk_f16_to_f32(u);
            f16_to_f32[i] = f16v;
            uint16_t b = 0x7FC0u;
            if ((u & 0x7C00u) != 0x7C00u && mk_f32_to_bf16_finite(f16v, &b) == MK_OK) {
                f16_to_bf16[i] = b;
            } else {
                f16_to_bf16[i] = 0x7FC0u;
            }
            uint16_t h = 0x7E00u;
            if ((u & 0x7F80u) != 0x7F80u && mk_f32_to_f16_finite(mk_bf16_to_f32(u), &h) == MK_OK) {
                bf16_to_f16[i] = h;
            } else {
                bf16_to_f16[i] = 0x7E00u;
            }
        }
    }
};

const FloatLuts& float_luts() noexcept {
    static const FloatLuts luts{};
    return luts;
}

inline bool f16_is_non_finite(uint16_t bits) noexcept {
    return (bits & 0x7C00u) == 0x7C00u;
}

inline bool bf16_is_non_finite(uint16_t bits) noexcept {
    return (bits & 0x7F80u) == 0x7F80u;
}

inline bool f32_to_bf16_fast(float val, uint16_t& out) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &val, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return false;
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    const uint16_t bits = static_cast<uint16_t>((u + rounding_bias) >> 16u);
    if (bf16_is_non_finite(bits)) {
        return false;
    }
    out = bits;
    return true;
}

inline bool f32_to_f16_fast(float val, uint16_t& out) noexcept {
    return mk_f32_to_f16_finite(val, &out) == MK_OK;
}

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
    if (s.ptr == nullptr || s.len == 0u) {
        return {};
    }
    return std::string(s.ptr, s.len);
}

bool scope_has_local_layers_c(mk_mkkv_scope_t scope) {
    if (static_cast<uint8_t>(scope) == 8u) {
        return false;
    }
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

bool all_finite_f32(const std::vector<float>& values) noexcept {
    for (float v : values) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

bool all_finite_u16(const std::vector<uint16_t>& values, StagingDType dtype) noexcept {
    if (dtype == StagingDType::F16) {
        for (uint16_t b : values) {
            if (f16_is_non_finite(b)) {
                return false;
            }
        }
    } else if (dtype == StagingDType::Bf16) {
        for (uint16_t b : values) {
            if (bf16_is_non_finite(b)) {
                return false;
            }
        }
    }
    return true;
}

bool checked_mul3(size_t a, size_t b, size_t c, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    const size_t ab = a * b;
    if (ab != 0u && c > std::numeric_limits<size_t>::max() / ab) {
        return false;
    }
    out = ab * c;
    return true;
}

// ----------------------------------------------------------------------------
// Fast Manifest Bundle Verification (reuses single SHA-NI / PCLMULQDQ pass)
// ----------------------------------------------------------------------------

mk_status_t verify_manifest_bundle_fast(
    const uint8_t* page_bytes,
    size_t page_len,
    const uint8_t* manifest_json,
    size_t manifest_len,
    const uint8_t* raw_bytes,
    size_t raw_len,
    bool has_raw_sidecar,
    const mk_bundle_policy_t* policy,
    const uint8_t precomputed_page_sha[MK_SHA256_BYTES],
    mk_manifest_t* out_manifest) {
    mk_manifest_t m{};
    mk_hybrid_envelope_t hyb_env{};
    bool have_hyb_env = false;
    mk_status_t st = MK_OK;

    if (out_manifest != nullptr) {
        std::memset(out_manifest, 0, sizeof(*out_manifest));
    }
    if (page_bytes == nullptr || policy == nullptr) {
        return MK_ERR_INVALID_ARG;
    }
    if (has_raw_sidecar && raw_bytes == nullptr && raw_len > 0u) {
        return MK_ERR_INVALID_ARG;
    }

    if (policy->check_crc32) {
        if (crc32_fast(page_bytes, page_len) != policy->expected_crc32) {
            return MK_ERR_CRC_MISMATCH;
        }
    }
    if (policy->expected_page_sha256 != nullptr) {
        uint8_t exp_d[MK_SHA256_BYTES]{};
        if (!mk_cstr_decode_hex32_trimmed(policy->expected_page_sha256, exp_d) ||
            !mk_ct_eq(precomputed_page_sha, exp_d, MK_SHA256_BYTES)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
    }

    if (policy->is_hybrid_page) {
        uint8_t exp_d[MK_FINGERPRINT_BYTES]{};
        st = mk_hybrid_envelope_decode(page_bytes, page_len, &hyb_env);
        if (st != MK_OK) {
            return st;
        }
        have_hyb_env = true;
        if (policy->expected_model_fingerprint != nullptr) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_model_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.model_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_tokenizer_fingerprint != nullptr) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_tokenizer_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.tokenizer_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_adapter_fingerprint != nullptr) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_adapter_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.adapter_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_prefix_token_sha256 != nullptr) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_prefix_token_sha256, exp_d) ||
                !mk_ct_eq(hyb_env.prefix_token_sha256, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
    }

    const bool need_manifest =
        (policy->require_manifest != 0) ||
        (policy->hmac_key != nullptr) ||
        (policy->require_checksum != 0) ||
        (policy->require_system_prompt_sha256 != 0) ||
        (policy->expected_system_prompt_sha256 != nullptr) ||
        (policy->require_base_fingerprint != 0) ||
        (policy->expected_vo_basis_sha256 != nullptr) ||
        (policy->check_is_oscar_rv_folded != 0) ||
        (!have_hyb_env && policy->expected_model_fingerprint != nullptr) ||
        (!have_hyb_env && policy->expected_tokenizer_fingerprint != nullptr) ||
        (!have_hyb_env && policy->expected_adapter_fingerprint != nullptr) ||
        (!have_hyb_env && policy->expected_prefix_token_sha256 != nullptr) ||
        (policy->check_principal_scope != 0) ||
        (policy->check_min_policy_generation != 0) ||
        (policy->check_min_transaction_generation != 0) ||
        (policy->check_valid_ts != 0);

    if (manifest_json == nullptr || manifest_len == 0u) {
        return need_manifest ? MK_ERR_SECURITY : MK_OK;
    }

    st = mk_manifest_parse(manifest_json, manifest_len, &m);
    if (st != MK_OK) {
        return st;
    }
    ScopedMkManifest guard;
    guard.value = m;
    guard.active = true;

    if (guard.value.has_enable_thinking && guard.value.enable_thinking != 0u) {
        return MK_ERR_SECURITY;
    }
    if (policy->is_hybrid_page && guard.value.has_captured_token_origin &&
        guard.value.captured_token_origin != 0u) {
        return MK_ERR_SECURITY;
    }

    if (policy->hmac_key != nullptr) {
        uint8_t* canon = nullptr;
        size_t canon_len = 0;
        uint8_t tag_d[MK_SHA256_BYTES]{};
        uint8_t act_mac[MK_SHA256_BYTES]{};
        if (policy->hmac_key_len == 0u) {
            return MK_ERR_INVALID_ARG;
        }
        if (!guard.value.has_manifest_hmac_hex ||
            !mk_str_decode_hex32(&guard.value.manifest_hmac_hex, tag_d)) {
            return MK_ERR_HMAC_MISMATCH;
        }
        st = mk_manifest_canonical_signing_json(&guard.value, &canon, &canon_len);
        if (st != MK_OK) {
            mk_secure_zero(tag_d, sizeof(tag_d));
            return st;
        }
        st = mk_hmac_sha256(policy->hmac_key, policy->hmac_key_len, canon, canon_len, act_mac);
        mk_free(canon);
        if (st != MK_OK || !mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES)) {
            mk_secure_zero(tag_d, sizeof(tag_d));
            mk_secure_zero(act_mac, sizeof(act_mac));
            return (st != MK_OK) ? st : MK_ERR_HMAC_MISMATCH;
        }
        mk_secure_zero(tag_d, sizeof(tag_d));
        mk_secure_zero(act_mac, sizeof(act_mac));
    }

    // Hash raw_bytes at most ONCE across content_hash and combined checksum.
    const bool require_binding = (policy->require_checksum != 0) || (policy->hmac_key != nullptr);
    const bool check_content = require_binding || guard.value.content_hash.len > 0u;
    const bool check_combined = require_binding || guard.value.checksum.len > 0u;
    if (check_content || check_combined) {
        uint8_t exp_ch[MK_SHA256_BYTES]{};
        uint8_t exp_cs[MK_SHA256_BYTES]{};
        if (require_binding) {
            if (!mk_str_decode_hex32(&guard.value.content_hash, exp_ch) ||
                !mk_str_decode_hex32(&guard.value.checksum, exp_cs)) {
                return MK_ERR_SECURITY;
            }
        } else {
            if (check_content && !mk_str_decode_hex32(&guard.value.content_hash, exp_ch)) {
                return MK_ERR_DIGEST_MISMATCH;
            }
            if (check_combined && !mk_str_decode_hex32(&guard.value.checksum, exp_cs)) {
                return MK_ERR_DIGEST_MISMATCH;
            }
        }
        if (!has_raw_sidecar) {
            return MK_ERR_SECURITY;
        }
        FastSha256Ctx raw_ctx;
        raw_ctx.init();
        raw_ctx.update(raw_bytes, raw_len);
        FastSha256Ctx comb_ctx = raw_ctx;
        if (check_content) {
            uint8_t act_raw[MK_SHA256_BYTES]{};
            raw_ctx.final(act_raw);
            if (!mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) {
                return MK_ERR_DIGEST_MISMATCH;
            }
        }
        if (check_combined) {
            uint8_t act_comb[MK_SHA256_BYTES]{};
            const uint8_t sep = 0x01u;
            comb_ctx.update(&sep, 1u);
            comb_ctx.update(page_bytes, page_len);
            comb_ctx.final(act_comb);
            if (!mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) {
                return MK_ERR_DIGEST_MISMATCH;
            }
        }
    }

    if (policy->require_system_prompt_sha256 || policy->expected_system_prompt_sha256 != nullptr) {
        uint8_t tmp_d[MK_SHA256_BYTES]{};
        if (!guard.value.has_system_prompt_sha256 ||
            !mk_str_decode_hex32(&guard.value.system_prompt_sha256, tmp_d)) {
            return MK_ERR_SECURITY;
        }
        if (policy->expected_system_prompt_sha256 != nullptr &&
            !mk_str_ct_eq_cstr_hex32(
                &guard.value.system_prompt_sha256, policy->expected_system_prompt_sha256)) {
            return MK_ERR_SECURITY;
        }
    }

    if (policy->require_base_fingerprint || policy->expected_vo_basis_sha256 != nullptr) {
        uint8_t tmp_d[MK_SHA256_BYTES]{};
        if (!guard.value.has_base_fingerprint ||
            !guard.value.base_fingerprint.has_vo_basis_sha256 ||
            !mk_str_decode_hex32(&guard.value.base_fingerprint.vo_basis_sha256, tmp_d)) {
            return MK_ERR_SECURITY;
        }
        if (policy->expected_vo_basis_sha256 != nullptr &&
            !mk_str_ct_eq_cstr_hex32(
                &guard.value.base_fingerprint.vo_basis_sha256, policy->expected_vo_basis_sha256)) {
            return MK_ERR_SECURITY;
        }
    }
    if (policy->check_is_oscar_rv_folded) {
        if (!guard.value.has_base_fingerprint ||
            !guard.value.base_fingerprint.has_is_oscar_rv_folded ||
            (guard.value.base_fingerprint.is_oscar_rv_folded != 0u) !=
                (policy->expected_is_oscar_rv_folded != 0)) {
            return MK_ERR_SECURITY;
        }
    }

    if (have_hyb_env) {
        uint8_t m_d[MK_FINGERPRINT_BYTES]{};
        if (guard.value.has_n_pos && guard.value.n_pos != hyb_env.n_pos) {
            return MK_ERR_SECURITY;
        }
        if (guard.value.has_tmax && guard.value.tmax != hyb_env.tmax) {
            return MK_ERR_SECURITY;
        }
        if (guard.value.has_family) {
            const char* exp_fam = (std::memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
            if (!mk_str_ct_eq_cstr(&guard.value.family, exp_fam)) {
                return MK_ERR_SECURITY;
            }
        }
        if (guard.value.model_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&guard.value.model_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (guard.value.tokenizer_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&guard.value.tokenizer_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (guard.value.has_adapter_fingerprint && guard.value.adapter_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&guard.value.adapter_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (guard.value.has_prefix_token_sha256) {
            if (!mk_str_decode_hex32(&guard.value.prefix_token_sha256, m_d) ||
                !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
    }

    if (policy->expected_model_fingerprint != nullptr &&
        !mk_str_ct_eq_cstr(&guard.value.model_fingerprint, policy->expected_model_fingerprint)) {
        return MK_ERR_SECURITY;
    }
    if (policy->expected_tokenizer_fingerprint != nullptr &&
        !mk_str_ct_eq_cstr(
            &guard.value.tokenizer_fingerprint, policy->expected_tokenizer_fingerprint)) {
        return MK_ERR_SECURITY;
    }
    if (policy->expected_adapter_fingerprint != nullptr) {
        if (!guard.value.has_adapter_fingerprint ||
            !mk_str_ct_eq_cstr(
                &guard.value.adapter_fingerprint, policy->expected_adapter_fingerprint)) {
            return MK_ERR_SECURITY;
        }
    }
    if (policy->expected_prefix_token_sha256 != nullptr) {
        if (!guard.value.has_prefix_token_sha256 ||
            !mk_str_ct_eq_cstr_hex32(
                &guard.value.prefix_token_sha256, policy->expected_prefix_token_sha256)) {
            return MK_ERR_SECURITY;
        }
    }

    if (policy->check_principal_scope) {
        if (guard.value.principal_scope[0] != policy->expected_principal_scope[0] ||
            guard.value.principal_scope[1] != policy->expected_principal_scope[1]) {
            return MK_ERR_SECURITY;
        }
    }
    if (policy->check_min_policy_generation &&
        guard.value.policy_generation < policy->min_policy_generation) {
        return MK_ERR_SECURITY;
    }
    if (policy->check_min_transaction_generation &&
        guard.value.transaction_generation < policy->min_transaction_generation) {
        return MK_ERR_SECURITY;
    }
    if (policy->check_valid_ts) {
        if (policy->current_unix_ts < guard.value.valid_from_ts ||
            (guard.value.valid_to_ts > 0 && policy->current_unix_ts > guard.value.valid_to_ts)) {
            return MK_ERR_SECURITY;
        }
    }

    if (out_manifest != nullptr) {
        *out_manifest = guard.value;
        guard.active = false;
    }
    return MK_OK;
}

// ----------------------------------------------------------------------------
// Fast Zero-Copy Wire Parsers & Inline Validators
// ----------------------------------------------------------------------------

mk_status_t validate_mkkv_plane_numerics(
    const uint8_t* data,
    size_t data_len,
    const uint8_t* scales_f16,
    size_t scales_len,
    mk_mkkv_quant_t quant) noexcept {
    if (quant == MK_MKKV_QUANT_BF16) {
        for (size_t i = 0; i < data_len; i += 2u) {
            if (bf16_is_non_finite(mk_read_u16_le(data + i))) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        const auto& f16_lut = float_luts().f16_to_f32;
        const size_t n_groups = scales_len / 2u;
        if (scales_len != n_groups * 2u || data_len != n_groups * 32u) {
            return MK_ERR_BAD_HEADER;
        }
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
            if (f16_is_non_finite(s_bits)) {
                return MK_ERR_NON_FINITE;
            }
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            const float scale = f16_lut[s_bits];
            const uint8_t* grp = data + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = mk_u8_to_i8(grp[j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    return MK_ERR_BAD_QUANT;
                }
                if (!std::isfinite(static_cast<float>(q) * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    for (size_t i = 0; i < scales_len; i += 2u) {
        if (f16_is_non_finite(mk_read_u16_le(scales_f16 + i))) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

mk_status_t validate_hybrid_kv_numerics(
    const uint8_t* data,
    size_t data_len,
    uint8_t kv_type) noexcept {
    if (kv_type == MK_HYBRID_KV_F16) {
        for (size_t i = 0; i < data_len; i += 2u) {
            if (f16_is_non_finite(mk_read_u16_le(data + i))) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        const auto& f16_lut = float_luts().f16_to_f32;
        for (size_t i = 0; i < data_len; i += 34u) {
            const uint16_t s_bits = mk_read_u16_le(data + i);
            if (f16_is_non_finite(s_bits)) {
                return MK_ERR_NON_FINITE;
            }
            const float scale = f16_lut[s_bits];
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = mk_u8_to_i8(data[i + 2u + j]);
                if (!std::isfinite(static_cast<float>(q) * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t validate_f32_wire_only(const uint8_t* data, size_t n_el) noexcept {
    for (size_t i = 0; i < n_el; ++i) {
        if (!std::isfinite(mk_read_f32_le(data + i * 4u))) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

mk_status_t validate_recurrent_wire_only(
    const uint8_t* data,
    size_t n_el,
    mk_hybrid_recurrent_quant_t quant) noexcept {
    if (quant == MK_RECURRENT_FP32) {
        return validate_f32_wire_only(data, n_el);
    }
    if (quant == MK_RECURRENT_BF16) {
        for (size_t i = 0; i < n_el; ++i) {
            if (bf16_is_non_finite(mk_read_u16_le(data + i * 2u))) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        const auto& f16_lut = float_luts().f16_to_f32;
        size_t pos = 0;
        size_t rem = n_el;
        while (rem > 0u) {
            const size_t glen = std::min<size_t>(rem, MK_HYBRID_GROUP_SIZE);
            const uint16_t s_bits = mk_read_u16_le(data + pos);
            pos += 2u;
            if (f16_is_non_finite(s_bits)) {
                return MK_ERR_NON_FINITE;
            }
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            const float scale = f16_lut[s_bits];
            for (size_t j = 0; j < glen; ++j) {
                const int8_t q = mk_u8_to_i8(data[pos + j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    return MK_ERR_BAD_QUANT;
                }
                if (!std::isfinite(static_cast<float>(q) * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
            pos += glen;
            rem -= glen;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t parse_mkkv_wire_structural(
    const uint8_t* data,
    size_t len,
    bool strict_bolt_geometry,
    ParsedMkkvWire& out) {
    out = ParsedMkkvWire{};
    if (data == nullptr) {
        return MK_ERR_INVALID_ARG;
    }
    size_t max_blob_bytes = static_cast<size_t>(1024ull * 1024ull * 1024ull);
    uint64_t max_decoded_bytes = 4ull * 1024ull * 1024ull * 1024ull;
#ifdef MK_MAX_DECODED_BYTES
    {
        size_t mb = 0u, md = 0u;
        mk_status_t lst = mk_resolve_max_page_bytes(&mb);
        if (lst != MK_OK) return lst;
        lst = mk_resolve_max_decoded_bytes(&md);
        if (lst != MK_OK) return lst;
        max_blob_bytes = mb;
        max_decoded_bytes = static_cast<uint64_t>(md);
    }
#endif
    if (len > max_blob_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_MKKV_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (std::memcmp(data, "MKKV", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }

    const uint16_t version = mk_read_u16_le(data + 4u);
    const uint8_t scope_byte = data[6u];
    const uint8_t quant_byte = data[7u];
    const uint16_t group_size = mk_read_u16_le(data + 8u);
    const uint16_t n_kv_heads = mk_read_u16_le(data + 10u);
    const uint32_t n_tokens = mk_read_u32_le(data + 12u);
    const uint16_t n_layers = mk_read_u16_le(data + 16u);
    const uint16_t flags = mk_read_u16_le(data + 18u);

    if (flags != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    const bool is_generic_global = (scope_byte == 8u);
    if (!is_generic_global && scope_byte > static_cast<uint8_t>(MK_SCOPE_TOP_11_23)) {
        return MK_ERR_BAD_HEADER;
    }
    if (is_generic_global && strict_bolt_geometry) {
        return MK_ERR_BAD_HEADER;
    }
    const auto scope = static_cast<mk_mkkv_scope_t>(scope_byte);
    const uint16_t* exp_layers = nullptr;
    size_t exp_count = 0;
    mk_status_t st = MK_OK;
    if (is_generic_global) {
        if (n_layers == 0u || n_layers > 64u) {
            return MK_ERR_BAD_HEADER;
        }
        exp_count = static_cast<size_t>(n_layers);
    } else {
        st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
        if (st != MK_OK) {
            return st;
        }
    }
    if (n_tokens == 0u || n_kv_heads == 0u || static_cast<size_t>(n_layers) != exp_count) {
        return MK_ERR_BAD_HEADER;
    }
    if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
        return MK_ERR_BAD_HEADER;
    }

    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    if (version == MK_MKKV_VERSION_V1) {
        st = mk_mkkv_quant_from_v1_u8(quant_byte, &page_quant);
        if (st != MK_OK) {
            return st;
        }
        if (group_size != mk_mkkv_quant_group_size(page_quant)) {
            return MK_ERR_BAD_HEADER;
        }
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) {
            return MK_ERR_BAD_QUANT;
        }
        if (group_size != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    std::vector<ParsedMkkvLayerWire> layers;
    layers.reserve(exp_count);
    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    uint16_t prev_lid = 0u;

    for (size_t i = 0; i < exp_count; ++i) {
        const size_t desc_bytes = (version == MK_MKKV_VERSION_V1)
                                      ? MK_MKKV_V1_LAYER_DESC_BYTES
                                      : MK_MKKV_V2_LAYER_DESC_BYTES;
        size_t desc_end = 0;
        if (!mk_add_size(pos, desc_bytes, &desc_end) || desc_end > len) {
            return MK_ERR_TRUNCATED;
        }
        const uint8_t* d = data + pos;
        pos = desc_end;

        const uint16_t lid = mk_read_u16_le(d);
        const uint16_t head_dim = mk_read_u16_le(d + 2u);
        if (is_generic_global) {
            if ((i > 0u && lid <= prev_lid) || head_dim == 0u) {
                return MK_ERR_BAD_HEADER;
            }
            prev_lid = lid;
        } else if (lid != exp_layers[i]) {
            return MK_ERR_BAD_HEADER;
        }

        uint8_t is_global = 0;
        mk_mkkv_quant_t lq = page_quant;
        uint32_t k_len = 0, v_len = 0, ks_len = 0, vs_len = 0;
        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] > 1u) {
                return MK_ERR_BAD_HEADER;
            }
            if (d[5u] != 0u) {
                return MK_ERR_BAD_FLAGS;
            }
            if (is_generic_global && d[4u] != 1u) {
                return MK_ERR_BAD_HEADER;
            }
            is_global = d[4u];
            k_len = mk_read_u32_le(d + 6u);
            v_len = mk_read_u32_le(d + 10u);
            ks_len = mk_read_u32_le(d + 14u);
            vs_len = mk_read_u32_le(d + 18u);
        } else {
            st = mk_mkkv_quant_from_v2_u8(d[4u], &lq);
            if (st != MK_OK) {
                return st;
            }
            if (static_cast<uint16_t>(d[5u]) != mk_mkkv_quant_group_size(lq)) {
                return MK_ERR_BAD_HEADER;
            }
            if (d[6u] != 0u || d[7u] != 0u) {
                return MK_ERR_BAD_FLAGS;
            }
            is_global = is_generic_global ? 1u : static_cast<uint8_t>(mk_mkkv_is_global_layer(lid));
            k_len = mk_read_u32_le(d + 8u);
            v_len = mk_read_u32_le(d + 12u);
            ks_len = mk_read_u32_le(d + 16u);
            vs_len = mk_read_u32_le(d + 20u);
        }

        if (!is_generic_global && static_cast<int>(is_global) != mk_mkkv_is_global_layer(lid)) {
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry) {
            const uint16_t exp_hd = is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (head_dim != exp_hd) {
                return MK_ERR_BAD_HEADER;
            }
        }

        size_t n_el = 0, exp_dlen = 0, exp_slen = 0;
        st = mk_mkkv_expected_layer_lens(lq, n_tokens, n_kv_heads, head_dim,
                                         &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            return st;
        }
        if (static_cast<size_t>(k_len) != exp_dlen ||
            static_cast<size_t>(v_len) != exp_dlen ||
            static_cast<size_t>(ks_len) != exp_slen ||
            static_cast<size_t>(vs_len) != exp_slen) {
            return MK_ERR_BAD_HEADER;
        }

        uint64_t layer_fp32 = 0;
        if (!mk_mul_u64(static_cast<uint64_t>(n_el), 8u, &layer_fp32) ||
            !mk_add_u64(expanded_fp32_bytes, layer_fp32, &expanded_fp32_bytes) ||
            expanded_fp32_bytes > max_decoded_bytes) {
            return MK_ERR_SIZE_LIMIT;
        }

        ParsedMkkvLayerWire lv{};
        lv.layer_id = lid;
        lv.head_dim = head_dim;
        lv.is_global = is_global;
        lv.quant = lq;

        size_t end_off = 0;
        if (!mk_add_size(pos, exp_dlen, &end_off) || end_off > len) {
            return MK_ERR_TRUNCATED;
        }
        lv.k_data = data + pos;
        lv.k_data_len = exp_dlen;
        pos = end_off;

        if (!mk_add_size(pos, exp_dlen, &end_off) || end_off > len) {
            return MK_ERR_TRUNCATED;
        }
        lv.v_data = data + pos;
        lv.v_data_len = exp_dlen;
        pos = end_off;

        if (!mk_add_size(pos, exp_slen, &end_off) || end_off > len) {
            return MK_ERR_TRUNCATED;
        }
        lv.k_scales_f16 = (exp_slen > 0u) ? (data + pos) : nullptr;
        lv.k_scales_len = exp_slen;
        pos = end_off;

        if (!mk_add_size(pos, exp_slen, &end_off) || end_off > len) {
            return MK_ERR_TRUNCATED;
        }
        lv.v_scales_f16 = (exp_slen > 0u) ? (data + pos) : nullptr;
        lv.v_scales_len = exp_slen;
        pos = end_off;

        layers.push_back(lv);
    }

    if (pos != len) {
        return MK_ERR_TRAILING_BYTES;
    }

    out.version = version;
    out.scope = scope;
    out.page_quant = page_quant;
    out.group_size = group_size;
    out.n_kv_heads = n_kv_heads;
    out.n_tokens = n_tokens;
    out.strict_bolt_geometry = strict_bolt_geometry;
    out.numerics_validated = false;
    out.layers = std::move(layers);
    return MK_OK;
}

mk_status_t parse_mhsp_wire_structural(
    const uint8_t* data,
    size_t len,
    ParsedMhspWire& out) {
    out = ParsedMhspWire{};
    if (data == nullptr) {
        return MK_ERR_INVALID_ARG;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (std::memcmp(data, "MHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }

    mk_hybrid_envelope_t env{};
    mk_status_t st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) {
        return st;
    }
    const size_t fh_len = static_cast<size_t>(env.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    const uint8_t* fh = data + MK_HYBRID_ENVELOPE_BYTES;
    const uint8_t* payload = data + env.header_bytes;
    const size_t payload_len = static_cast<size_t>(env.payload_bytes);

    mk_mhsp_header_t h{};
    h.hidden = mk_read_u32_le(fh + 0u);
    h.n_layers = mk_read_u32_le(fh + 4u);
    h.n_qsa = mk_read_u32_le(fh + 8u);
    h.n_gdn = mk_read_u32_le(fh + 12u);
    h.n_kv_heads = mk_read_u32_le(fh + 16u);
    h.head_dim = mk_read_u32_le(fh + 20u);
    h.idx_hd = mk_read_u32_le(fh + 24u);
    h.idx_kpool = mk_read_u32_le(fh + 28u);
    h.ple_index = mk_read_u32_le(fh + 32u);
    h.hc = mk_read_u32_le(fh + 36u);
    h.gdn_nk = mk_read_u32_le(fh + 40u);
    h.gdn_nv = mk_read_u32_le(fh + 44u);
    h.gdn_dk = mk_read_u32_le(fh + 48u);
    h.gdn_dv = mk_read_u32_le(fh + 52u);
    h.gdn_dconv = mk_read_u32_le(fh + 56u);
    h.ple_conv_k = mk_read_u32_le(fh + 60u);
    h.ple_ngram = mk_read_u32_le(fh + 64u);
    h.vocab = mk_read_u32_le(fh + 68u);
    h.kv_type = fh[72u];
    h.has_mtp = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved = fh[75u];

    size_t kv_bytes = 0, kv_fp32_pair_bytes = 0, ring_el = 0, conv_el = 0;
    size_t state_el = 0, ple_el = 0, nextn_el = 0;
    st = mk_mhsp_geometry(&h, env.n_pos, &kv_bytes, &kv_fp32_pair_bytes,
                          &ring_el, &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        return st;
    }

    uint64_t expected_rows_u64 = 0;
    if (!mk_add_u64(static_cast<uint64_t>(h.n_layers), static_cast<uint64_t>(h.has_mtp),
                    &expected_rows_u64) ||
        expected_rows_u64 > static_cast<uint64_t>(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        return MK_ERR_TRUNCATED;
    }
    const size_t expected_rows = static_cast<size_t>(expected_rows_u64);

    std::vector<mk_mhsp_layer_row_t> rows(expected_rows);
    size_t pos = 0;
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t* rp = payload + pos;
        rows[i].layer_id = mk_read_u16_le(rp);
        rows[i].layer_type = rp[2u];
        rows[i].presence = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool = mk_read_u32_le(rp + 8u);
        rows[i].reserved = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&h, &rows[i], env.n_pos);
        if (st != MK_OK) {
            return st;
        }
    }
    st = mk_mhsp_validate_table(&h, rows.data(), expected_rows);
    if (st != MK_OK) {
        return st;
    }

    uint64_t f3[3]{};
    size_t ple_bytes = 0, tok_hist_bytes = 0, nextn_bytes = 0;
    f3[0] = static_cast<uint64_t>(ple_el); f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ple_bytes);
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(env.n_pos); f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &tok_hist_bytes);
    }
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(nextn_el); f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &nextn_bytes);
    }
    if (st != MK_OK) {
        return st;
    }

    size_t expected_body = 0, expanded_body = 0, expanded_total = 0;
    size_t ring_b = 0, conv_b = 0, wire_sb = 0, fp32_sb = 0;
    f3[0] = static_cast<uint64_t>(ring_el); f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ring_b);
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(conv_el); f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_b);
    }
    if (st == MK_OK) {
        st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
    }
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(state_el); f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
    }
    if (st != MK_OK) {
        return st;
    }

    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            size_t kv_pair = 0;
            f3[0] = 2u; f3[1] = static_cast<uint64_t>(kv_bytes);
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &kv_pair);
            if (st != MK_OK ||
                !mk_add_size(expected_body, kv_pair, &expected_body) ||
                !mk_add_size(expanded_body, kv_fp32_pair_bytes, &expanded_body)) {
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t pooled_b = 0;
            f3[0] = static_cast<uint64_t>(rows[i].n_pool);
            f3[1] = static_cast<uint64_t>(h.idx_hd);
            f3[2] = 4u;
            st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &pooled_b);
            if (st != MK_OK ||
                !mk_add_size(expected_body, ring_b, &expected_body) ||
                !mk_add_size(expected_body, pooled_b, &expected_body) ||
                !mk_add_size(expanded_body, ring_b, &expanded_body) ||
                !mk_add_size(expanded_body, pooled_b, &expanded_body)) {
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            if (!mk_add_size(expected_body, conv_b, &expected_body) ||
                !mk_add_size(expanded_body, conv_b, &expanded_body)) {
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if (!mk_add_size(expected_body, wire_sb, &expected_body) ||
                !mk_add_size(expanded_body, fp32_sb, &expanded_body)) {
                return MK_ERR_OVERFLOW;
            }
        }
    }
    if (!mk_add_size(expected_body, ple_bytes, &expected_body) ||
        !mk_add_size(expected_body, tok_hist_bytes, &expected_body) ||
        !mk_add_size(expected_body, nextn_bytes, &expected_body)) {
        return MK_ERR_OVERFLOW;
    }
    if (expected_body != (payload_len - pos)) {
        return (expected_body > (payload_len - pos)) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (!mk_add_size(static_cast<size_t>(env.header_bytes),
                     expected_rows * MK_MHSP_LAYER_ROW_BYTES, &expanded_total) ||
        !mk_add_size(expanded_total, expanded_body, &expanded_total) ||
        !mk_add_size(expanded_total, ple_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, tok_hist_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, nextn_bytes, &expanded_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (expanded_total > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    std::vector<ParsedMhspLayerWire> layers(expected_rows);
    for (size_t i = 0; i < expected_rows; ++i) {
        layers[i].row = rows[i];
    }

    // Section 1: KV pointers
    for (size_t i = 0; i < expected_rows; ++i) {
        if ((layers[i].row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            layers[i].k_bytes = payload + pos;
            pos += kv_bytes;
            layers[i].v_bytes = payload + pos;
            pos += kv_bytes;
            layers[i].kv_bytes_len = kv_bytes;
        }
    }
    // Section 2: Indexer pointers
    for (size_t i = 0; i < expected_rows; ++i) {
        if ((layers[i].row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            const size_t pooled_el =
                static_cast<size_t>(layers[i].row.n_pool) * static_cast<size_t>(h.idx_hd);
            layers[i].indexer_ring_bytes = payload + pos;
            layers[i].indexer_ring_el = ring_el;
            pos += ring_b;
            layers[i].indexer_pooled_bytes = payload + pos;
            layers[i].indexer_pooled_el = pooled_el;
            pos += pooled_el * 4u;
        }
    }
    // Section 3: GDN pointers
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t p = layers[i].row.presence;
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            layers[i].gdn_conv_bytes = payload + pos;
            layers[i].gdn_conv_el = conv_el;
            pos += conv_b;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            layers[i].gdn_state_bytes = payload + pos;
            layers[i].gdn_state_wire_len = wire_sb;
            layers[i].gdn_state_el = state_el;
            pos += wire_sb;
        }
    }
    // Section 4: PLE conv, tok_hist, last_h_nextn
    const uint8_t* ple_ptr = payload + pos;
    pos += ple_bytes;
    const uint8_t* tok_ptr = payload + pos;
    for (size_t i = 0; i < static_cast<size_t>(env.n_pos); ++i) {
        const int32_t tok = mk_read_i32_le(tok_ptr + i * 4u);
        if (tok < 0 || static_cast<uint64_t>(static_cast<uint32_t>(tok)) >= static_cast<uint64_t>(h.vocab)) {
            return MK_ERR_BAD_HEADER;
        }
    }
    uint8_t tok_sha[MK_SHA256_BYTES]{};
    sha256_fast(tok_ptr, tok_hist_bytes, tok_sha);
    if (!mk_ct_eq(tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    pos += tok_hist_bytes;
    const uint8_t* nextn_ptr = payload + pos;
    pos += nextn_bytes;
    if (pos != payload_len) {
        return MK_ERR_TRAILING_BYTES;
    }

    out.envelope = env;
    out.header = h;
    out.numerics_validated = false;
    out.layers = std::move(layers);
    out.ple_conv_bytes = ple_ptr;
    out.ple_conv_el = ple_el;
    out.tok_hist_bytes = tok_ptr;
    out.tok_hist_el = static_cast<size_t>(env.n_pos);
    out.last_h_nextn_bytes = nextn_ptr;
    out.last_h_nextn_el = nextn_el;
    return MK_OK;
}

mk_status_t parse_chsp_wire_structural(
    const uint8_t* data,
    size_t len,
    ParsedChspWire& out) {
    out = ParsedChspWire{};
    if (data == nullptr) {
        return MK_ERR_INVALID_ARG;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (std::memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }

    mk_hybrid_envelope_t env{};
    mk_status_t st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) {
        return st;
    }
    const size_t fh_len = static_cast<size_t>(env.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    const uint8_t* fh = data + MK_HYBRID_ENVELOPE_BYTES;
    const uint8_t* payload = data + env.header_bytes;
    const size_t payload_len = static_cast<size_t>(env.payload_bytes);

    mk_chsp_header_t h{};
    h.hidden = mk_read_u32_le(fh + 0u);
    h.n_mamba = mk_read_u32_le(fh + 4u);
    h.n_attn = mk_read_u32_le(fh + 8u);
    h.n_heads = mk_read_u32_le(fh + 12u);
    h.n_kv_heads = mk_read_u32_le(fh + 16u);
    h.head_dim = mk_read_u32_le(fh + 20u);
    h.rope_dim = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups = mk_read_u32_le(fh + 36u);
    h.ssm_state_size = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim = mk_read_u32_le(fh + 48u);
    h.kv_type = fh[52u];
    h.last_hidden_valid = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len = mk_read_u16_le(fh + 56u);

    const size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                           static_cast<size_t>(h.position_contract_len) +
                           static_cast<size_t>(h.layer_pattern_len);
    if (need_fh != fh_len) {
        return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    st = mk_chsp_validate_metadata(
        fh + MK_CHSP_FIXED_HEADER_BYTES, h.position_contract_len,
        fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len, h.layer_pattern_len,
        h.n_mamba, h.n_attn);
    if (st != MK_OK) {
        return st;
    }
    size_t conv_el = 0, ssm_el = 0, attn_bytes = 0, attn_fp32_pair_bytes = 0;
    st = mk_chsp_geometry(&h, env.n_pos, &conv_el, &ssm_el, &attn_bytes, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }

    uint64_t f3[3]{};
    size_t conv_bytes = 0, ssm_bytes = 0, mamba_layer_b = 0;
    size_t total_mamba = 0, total_attn = 0, last_hidden_b = 0, exp_payload = 0;
    f3[0] = static_cast<uint64_t>(conv_el); f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_bytes);
    if (st == MK_OK) {
        st = mk_hybrid_recurrent_encoded_len(ssm_el, env.recurrent_quant, &ssm_bytes);
    }
    if (st == MK_OK && !mk_add_size(conv_bytes, ssm_bytes, &mamba_layer_b)) {
        st = MK_ERR_OVERFLOW;
    }
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(h.n_mamba); f3[1] = static_cast<uint64_t>(mamba_layer_b);
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(h.n_attn); f3[1] = 2u; f3[2] = static_cast<uint64_t>(attn_bytes);
        st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &total_attn);
    }
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(h.hidden); f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b);
    }
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_size(total_mamba, total_attn, &exp_payload) ||
        !mk_add_size(exp_payload, last_hidden_b, &exp_payload)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_payload != payload_len) {
        return (exp_payload > payload_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    size_t exp_mamba_el = 0, exp_mamba_layer = 0, exp_total_mamba = 0;
    size_t exp_total_attn = 0, exp_total = 0;
    if (!mk_add_size(conv_el, ssm_el, &exp_mamba_el)) {
        return MK_ERR_OVERFLOW;
    }
    f3[0] = static_cast<uint64_t>(exp_mamba_el); f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(h.n_mamba); f3[1] = static_cast<uint64_t>(exp_mamba_layer);
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = static_cast<uint64_t>(h.n_attn); f3[1] = static_cast<uint64_t>(attn_fp32_pair_bytes);
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_attn);
    }
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_size(static_cast<size_t>(env.header_bytes), exp_total_mamba, &exp_total) ||
        !mk_add_size(exp_total, exp_total_attn, &exp_total) ||
        !mk_add_size(exp_total, last_hidden_b, &exp_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_total > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    size_t pos = 0;
    std::vector<ParsedChspMambaWire> mamba(h.n_mamba);
    for (size_t i = 0; i < mamba.size(); ++i) {
        mamba[i].conv_bytes = payload + pos;
        mamba[i].conv_el = conv_el;
        pos += conv_bytes;
        mamba[i].ssm_bytes = payload + pos;
        mamba[i].ssm_wire_len = ssm_bytes;
        mamba[i].ssm_el = ssm_el;
        pos += ssm_bytes;
    }
    std::vector<ParsedChspAttnWire> attn(h.n_attn);
    for (size_t i = 0; i < attn.size(); ++i) {
        attn[i].k_bytes = payload + pos;
        pos += attn_bytes;
        attn[i].v_bytes = payload + pos;
        pos += attn_bytes;
        attn[i].kv_bytes_len = attn_bytes;
    }
    const uint8_t* last_h = payload + pos;
    pos += last_hidden_b;
    if (pos != payload_len) {
        return MK_ERR_TRAILING_BYTES;
    }

    out.envelope = env;
    out.header = h;
    out.numerics_validated = false;
    out.mamba_layers = std::move(mamba);
    out.attn_layers = std::move(attn);
    out.last_hidden_bytes = last_h;
    out.last_hidden_el = static_cast<size_t>(h.hidden);
    return MK_OK;
}

Status validate_parsed_mkkv_parallel(const ParsedMkkvWire& wire, size_t page_len, std::string& err) {
    const size_t n_tasks = wire.layers.size() * 2u;
    return parallel_for_tasks(
        n_tasks,
        page_len,
        [&](size_t idx, std::string& terr) -> Status {
            const auto& lv = wire.layers[idx / 2u];
            const bool is_k = (idx % 2u) == 0u;
            const mk_status_t st = validate_mkkv_plane_numerics(
                is_k ? lv.k_data : lv.v_data,
                is_k ? lv.k_data_len : lv.v_data_len,
                is_k ? lv.k_scales_f16 : lv.v_scales_f16,
                is_k ? lv.k_scales_len : lv.v_scales_len,
                lv.quant);
            if (st != MK_OK) {
                terr = std::string("MKKV numeric validation failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            return Status::Ok;
        },
        err);
}

Status validate_parsed_mhsp_parallel(const ParsedMhspWire& wire, size_t page_len, std::string& err) {
    const size_t n_rows = wire.layers.size();
    return parallel_for_tasks(
        n_rows + 1u,
        page_len,
        [&](size_t idx, std::string& terr) -> Status {
            if (idx == n_rows) {
                mk_status_t st = validate_f32_wire_only(wire.ple_conv_bytes, wire.ple_conv_el);
                if (st == MK_OK) {
                    st = validate_f32_wire_only(wire.last_h_nextn_bytes, wire.last_h_nextn_el);
                }
                if (st != MK_OK) {
                    terr = std::string("MHSP tail numeric validation failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
                return Status::Ok;
            }
            const auto& lv = wire.layers[idx];
            mk_status_t st = MK_OK;
            if ((lv.row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
                st = validate_hybrid_kv_numerics(lv.k_bytes, lv.kv_bytes_len, wire.header.kv_type);
                if (st == MK_OK) {
                    st = validate_hybrid_kv_numerics(lv.v_bytes, lv.kv_bytes_len, wire.header.kv_type);
                }
            }
            if (st == MK_OK && (lv.row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
                st = validate_f32_wire_only(lv.indexer_ring_bytes, lv.indexer_ring_el);
                if (st == MK_OK) {
                    st = validate_f32_wire_only(lv.indexer_pooled_bytes, lv.indexer_pooled_el);
                }
            }
            if (st == MK_OK && (lv.row.presence & MK_MHSP_PRESENCE_CONV) != 0u) {
                st = validate_f32_wire_only(lv.gdn_conv_bytes, lv.gdn_conv_el);
            }
            if (st == MK_OK && (lv.row.presence & MK_MHSP_PRESENCE_GDN) != 0u) {
                st = validate_recurrent_wire_only(
                    lv.gdn_state_bytes, lv.gdn_state_el, wire.envelope.recurrent_quant);
            }
            if (st != MK_OK) {
                terr = std::string("MHSP layer numeric validation failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            return Status::Ok;
        },
        err);
}

Status validate_parsed_chsp_parallel(const ParsedChspWire& wire, size_t page_len, std::string& err) {
    const size_t n_m = wire.mamba_layers.size();
    const size_t n_a = wire.attn_layers.size();
    return parallel_for_tasks(
        n_m + n_a + 1u,
        page_len,
        [&](size_t idx, std::string& terr) -> Status {
            mk_status_t st = MK_OK;
            if (idx < n_m) {
                const auto& ml = wire.mamba_layers[idx];
                st = validate_f32_wire_only(ml.conv_bytes, ml.conv_el);
                if (st == MK_OK) {
                    st = validate_recurrent_wire_only(
                        ml.ssm_bytes, ml.ssm_el, wire.envelope.recurrent_quant);
                }
            } else if (idx < n_m + n_a) {
                const auto& al = wire.attn_layers[idx - n_m];
                st = validate_hybrid_kv_numerics(al.k_bytes, al.kv_bytes_len, wire.header.kv_type);
                if (st == MK_OK) {
                    st = validate_hybrid_kv_numerics(al.v_bytes, al.kv_bytes_len, wire.header.kv_type);
                }
            } else {
                st = validate_f32_wire_only(wire.last_hidden_bytes, wire.last_hidden_el);
            }
            if (st != MK_OK) {
                terr = std::string("CHSP numeric validation failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            return Status::Ok;
        },
        err);
}

// ----------------------------------------------------------------------------
// Precomputed FP64 RoPE Delta Table (matching mk_rope_rebase_keys_f32_checked)
// ----------------------------------------------------------------------------

struct RopeDeltaTable {
    RopeStyle style = RopeStyle::None;
    size_t head_dim = 0;
    size_t rope_dim = 0;
    int64_t delta_pos = 0;
    std::vector<double> cos_tbl;
    std::vector<double> sin_tbl;

    bool is_noop() const noexcept {
        return style == RopeStyle::None || rope_dim == 0u || delta_pos == 0;
    }
};

Status build_rope_delta_table(
    const RopeRebaseConfig& cfg,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    RopeDeltaTable& out,
    std::string& err) {
    out = RopeDeltaTable{};
    if (cfg.is_local_swa_layer && pos_offset > 0u) {
        err = "non-zero pos_offset is unsupported for local SWA layers";
        return Status::CompatibilityError;
    }
    const int64_t delta_pos =
        static_cast<int64_t>(pos_offset) - static_cast<int64_t>(captured_token_origin);
    if (cfg.is_local_swa_layer && delta_pos != 0) {
        err = "non-zero RoPE delta is unsupported for local SWA layers";
        return Status::CompatibilityError;
    }
    if (cfg.head_dim == 0u || cfg.head_dim > MK_ROPE_MAX_HEAD_DIM || (cfg.head_dim % 2u) != 0u) {
        err = "invalid head_dim for RoPE rebase";
        return Status::ValidationError;
    }
    if (delta_pos < -MK_ROPE_MAX_DELTA_POS || delta_pos > MK_ROPE_MAX_DELTA_POS) {
        err = "RoPE delta_pos exceeds FP64 exact integer range";
        return Status::ValidationError;
    }
    if (!std::isfinite(cfg.rope_base) || cfg.rope_base <= 1.0 ||
        !std::isfinite(cfg.freq_scale) || cfg.freq_scale <= 0.0 ||
        !std::isfinite(cfg.ext_factor)) {
        err = "invalid RoPE scalar parameters";
        return Status::ValidationError;
    }
    if (cfg.style == RopeStyle::None) {
        if (cfg.rope_dim != 0u || !cfg.freq_factors.empty()) {
            err = "RopeStyle::None requires rope_dim == 0 and empty freq_factors";
            return Status::ValidationError;
        }
    } else {
        if ((cfg.rope_dim % 2u) != 0u || cfg.rope_dim > cfg.head_dim) {
            err = "invalid rope_dim for RoPE rebase";
            return Status::ValidationError;
        }
        if (cfg.rope_dim > 0u) {
            if (!cfg.freq_factors.empty()) {
                if (cfg.freq_factors.size() != cfg.rope_dim / 2u) {
                    err = "freq_factors length mismatch";
                    return Status::ValidationError;
                }
                for (double ff : cfg.freq_factors) {
                    if (!std::isfinite(ff) || ff <= 0.0) {
                        err = "invalid freq_factor value";
                        return Status::ValidationError;
                    }
                }
            }
        } else if (!cfg.freq_factors.empty()) {
            err = "freq_factors must be empty when rope_dim == 0";
            return Status::ValidationError;
        }
    }
    if (delta_pos != 0 && (cfg.has_k_norm_after_rope || cfg.ext_factor != 0.0)) {
        err = "has_k_norm_after_rope and non-zero ext_factor are unsupported on delta_pos != 0";
        return Status::CompatibilityError;
    }
    const double dp = static_cast<double>(delta_pos) * cfg.freq_scale;
    if (!std::isfinite(dp)) {
        err = "non-finite RoPE delta_pos * freq_scale";
        return Status::ValidationError;
    }

    out.style = cfg.style;
    out.head_dim = cfg.head_dim;
    out.rope_dim = cfg.rope_dim;
    out.delta_pos = delta_pos;
    if (out.is_noop()) {
        return Status::Ok;
    }

    const size_t pairs = cfg.rope_dim / 2u;
    const double denom = (cfg.style == RopeStyle::Proportional)
                             ? static_cast<double>(cfg.head_dim)
                             : static_cast<double>(cfg.rope_dim);
    out.cos_tbl.resize(pairs);
    out.sin_tbl.resize(pairs);
    for (size_t j = 0; j < pairs; ++j) {
        const double exponent = -(2.0 * static_cast<double>(j)) / denom;
        double theta = dp * std::pow(cfg.rope_base, exponent);
        if (!cfg.freq_factors.empty()) {
            theta /= cfg.freq_factors[j];
        }
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        if (!std::isfinite(theta) || !std::isfinite(c) || !std::isfinite(s)) {
            err = "non-finite RoPE trigonometric factor";
            return Status::ValidationError;
        }
        out.cos_tbl[j] = c;
        out.sin_tbl[j] = s;
    }
    return Status::Ok;
}

inline bool apply_rope_vec_inplace(float* vec, const RopeDeltaTable& tbl) noexcept {
    if (tbl.is_noop()) {
        return true;
    }
    const size_t pairs = tbl.cos_tbl.size();
    const double flt_max = static_cast<double>(FLT_MAX);
    if (tbl.style == RopeStyle::Proportional) {
        const size_t half = tbl.head_dim / 2u;
        for (size_t j = 0; j < pairs; ++j) {
            const double x0 = static_cast<double>(vec[j]);
            const double x1 = static_cast<double>(vec[j + half]);
            const double y0 = x0 * tbl.cos_tbl[j] - x1 * tbl.sin_tbl[j];
            const double y1 = x0 * tbl.sin_tbl[j] + x1 * tbl.cos_tbl[j];
            if (!std::isfinite(y0) || std::fabs(y0) > flt_max ||
                !std::isfinite(y1) || std::fabs(y1) > flt_max) {
                return false;
            }
            vec[j] = static_cast<float>(y0);
            vec[j + half] = static_cast<float>(y1);
        }
    } else if (tbl.style == RopeStyle::NeoX) {
        const size_t half = tbl.rope_dim / 2u;
        for (size_t j = 0; j < pairs; ++j) {
            const double x0 = static_cast<double>(vec[j]);
            const double x1 = static_cast<double>(vec[j + half]);
            const double y0 = x0 * tbl.cos_tbl[j] - x1 * tbl.sin_tbl[j];
            const double y1 = x0 * tbl.sin_tbl[j] + x1 * tbl.cos_tbl[j];
            if (!std::isfinite(y0) || std::fabs(y0) > flt_max ||
                !std::isfinite(y1) || std::fabs(y1) > flt_max) {
                return false;
            }
            vec[j] = static_cast<float>(y0);
            vec[j + half] = static_cast<float>(y1);
        }
    } else {
        for (size_t j = 0; j < pairs; ++j) {
            const size_t i0 = 2u * j;
            const size_t i1 = i0 + 1u;
            const double x0 = static_cast<double>(vec[i0]);
            const double x1 = static_cast<double>(vec[i1]);
            const double y0 = x0 * tbl.cos_tbl[j] - x1 * tbl.sin_tbl[j];
            const double y1 = x0 * tbl.sin_tbl[j] + x1 * tbl.cos_tbl[j];
            if (!std::isfinite(y0) || std::fabs(y0) > flt_max ||
                !std::isfinite(y1) || std::fabs(y1) > flt_max) {
                return false;
            }
            vec[i0] = static_cast<float>(y0);
            vec[i1] = static_cast<float>(y1);
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Direct-to-F32 / F16 / BF16 Fused Dequantizers (Zero Full-Layer FP32 Temp!)
// ----------------------------------------------------------------------------

mk_status_t dequant_mkkv_vec_f32(
    const uint8_t* data,
    const uint8_t* scales_f16,
    mk_mkkv_quant_t quant,
    size_t vec_idx,
    size_t hd,
    float* out_vec) noexcept {
    const auto& f16_lut = float_luts().f16_to_f32;
    if (quant == MK_MKKV_QUANT_BF16) {
        const uint8_t* row = data + vec_idx * hd * 2u;
        for (size_t d = 0; d < hd; ++d) {
            const uint16_t bits = mk_read_u16_le(row + d * 2u);
            if (bf16_is_non_finite(bits)) {
                return MK_ERR_NON_FINITE;
            }
            out_vec[d] = mk_bf16_to_f32(bits);
        }
        return MK_OK;
    }
    const size_t groups_per_vec = hd / 32u;
    const size_t g0 = vec_idx * groups_per_vec;
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        const uint8_t* row = data + vec_idx * hd;
        const uint8_t* srow = scales_f16 + g0 * 2u;
        for (size_t g = 0; g < groups_per_vec; ++g) {
            const uint16_t s_bits = mk_read_u16_le(srow + g * 2u);
            if (f16_is_non_finite(s_bits)) {
                return MK_ERR_NON_FINITE;
            }
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            const float scale = f16_lut[s_bits];
            const uint8_t* grp = row + g * 32u;
            float* dst = out_vec + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = mk_u8_to_i8(grp[j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    return MK_ERR_BAD_QUANT;
                }
                const float v = static_cast<float>(q) * scale;
                if (!std::isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                dst[j] = v;
            }
        }
        return MK_OK;
    }
    // INT4_G32
    const uint8_t* row = data + vec_idx * (hd / 2u);
    const uint8_t* srow = scales_f16 + g0 * 2u;
    for (size_t g = 0; g < groups_per_vec; ++g) {
        const uint16_t s_bits = mk_read_u16_le(srow + g * 2u);
        if (f16_is_non_finite(s_bits)) {
            return MK_ERR_NON_FINITE;
        }
        const float scale = f16_lut[s_bits];
        const uint8_t* grp = row + g * 16u;
        float* dst = out_vec + g * 32u;
        for (size_t j = 0; j < 16u; ++j) {
            const uint8_t packed = grp[j];
            const int lo_u = static_cast<int>(packed & 0x0Fu);
            const int hi_u = static_cast<int>((packed >> 4u) & 0x0Fu);
            const int lo = (lo_u >= 8) ? (lo_u - 16) : lo_u;
            const int hi = (hi_u >= 8) ? (hi_u - 16) : hi_u;
            const float v0 = static_cast<float>(lo) * scale;
            const float v1 = static_cast<float>(hi) * scale;
            if (!std::isfinite(v0) || !std::isfinite(v1)) {
                return MK_ERR_NON_FINITE;
            }
            dst[2u * j] = v0;
            dst[2u * j + 1u] = v1;
        }
    }
    return MK_OK;
}

mk_status_t dequant_mkkv_stripe(
    const uint8_t* data,
    const uint8_t* scales_f16,
    mk_mkkv_quant_t quant,
    size_t vec_start,
    size_t vec_count,
    size_t hd,
    bool already_validated,
    const RopeDeltaTable* rope_tbl,
    StagingDType target_dtype,
    float* out_f32,
    uint16_t* out_u16) {
    const auto& luts = float_luts();
    const bool do_rope = (rope_tbl != nullptr && !rope_tbl->is_noop());

    if (target_dtype == StagingDType::F32) {
        for (size_t dv = 0; dv < vec_count; ++dv) {
            const size_t vi = vec_start + dv;
            float* dst = out_f32 + vi * hd;
            const mk_status_t st = dequant_mkkv_vec_f32(data, scales_f16, quant, vi, hd, dst);
            if (st != MK_OK) {
                return st;
            }
            if (do_rope && !apply_rope_vec_inplace(dst, *rope_tbl)) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }

    // Compact F16 / Bf16 direct staging — zero full-layer FP32 heap allocation!
    const bool to_f16 = (target_dtype == StagingDType::F16);
    if (do_rope) {
        // Stack/L1 scratch for a single head_dim vector (typically 2 KiB for hd=512).
        std::vector<float> scratch(hd);
        for (size_t dv = 0; dv < vec_count; ++dv) {
            const size_t vi = vec_start + dv;
            const mk_status_t st = dequant_mkkv_vec_f32(
                data, scales_f16, quant, vi, hd, scratch.data());
            if (st != MK_OK) {
                return st;
            }
            if (!apply_rope_vec_inplace(scratch.data(), *rope_tbl)) {
                return MK_ERR_NON_FINITE;
            }
            uint16_t* dst = out_u16 + vi * hd;
            if (to_f16) {
                for (size_t d = 0; d < hd; ++d) {
                    if (!f32_to_f16_fast(scratch[d], dst[d])) {
                        return MK_ERR_NON_FINITE;
                    }
                }
            } else {
                for (size_t d = 0; d < hd; ++d) {
                    if (!f32_to_bf16_fast(scratch[d], dst[d])) {
                        return MK_ERR_NON_FINITE;
                    }
                }
            }
        }
        return MK_OK;
    }

    const size_t elem_start = vec_start * hd;
    const size_t elem_count = vec_count * hd;
    if (quant == MK_MKKV_QUANT_BF16) {
        const uint8_t* src = data + elem_start * 2u;
        uint16_t* dst = out_u16 + elem_start;
        if (!to_f16) {
            // BF16 -> BF16 zero-roundtrip path!
            if (already_validated) {
                std::memcpy(dst, src, elem_count * 2u);
                return MK_OK;
            }
            for (size_t i = 0; i < elem_count; ++i) {
                const uint16_t bits = mk_read_u16_le(src + i * 2u);
                if (bf16_is_non_finite(bits)) {
                    return MK_ERR_NON_FINITE;
                }
                dst[i] = bits;
            }
            return MK_OK;
        }
        // BF16 -> F16 via exact 65536-entry LUT (rejects non-finite and FP16 overflow!)
        for (size_t i = 0; i < elem_count; ++i) {
            const uint16_t bits = mk_read_u16_le(src + i * 2u);
            if (bf16_is_non_finite(bits)) {
                return MK_ERR_NON_FINITE;
            }
            const uint16_t h = luts.bf16_to_f16[bits];
            if (f16_is_non_finite(h)) {
                return MK_ERR_NON_FINITE;
            }
            dst[i] = h;
        }
        return MK_OK;
    }

    const size_t g_start = elem_start / 32u;
    const size_t n_groups = elem_count / 32u;
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        for (size_t dg = 0; dg < n_groups; ++dg) {
            const size_t g = g_start + dg;
            const uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
            if (f16_is_non_finite(s_bits)) {
                return MK_ERR_NON_FINITE;
            }
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            const float scale = luts.f16_to_f32[s_bits];
            const uint8_t* grp = data + g * 32u;
            uint16_t* dst = out_u16 + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = mk_u8_to_i8(grp[j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    return MK_ERR_BAD_QUANT;
                }
                const float v = static_cast<float>(q) * scale;
                const bool ok = to_f16 ? f32_to_f16_fast(v, dst[j]) : f32_to_bf16_fast(v, dst[j]);
                if (!ok) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }

    // INT4_G32 -> F16 / BF16
    for (size_t dg = 0; dg < n_groups; ++dg) {
        const size_t g = g_start + dg;
        const uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
        if (f16_is_non_finite(s_bits)) {
            return MK_ERR_NON_FINITE;
        }
        const float scale = luts.f16_to_f32[s_bits];
        const uint8_t* grp = data + g * 16u;
        uint16_t* dst = out_u16 + g * 32u;
        for (size_t j = 0; j < 16u; ++j) {
            const uint8_t packed = grp[j];
            const int lo_u = static_cast<int>(packed & 0x0Fu);
            const int hi_u = static_cast<int>((packed >> 4u) & 0x0Fu);
            const int lo = (lo_u >= 8) ? (lo_u - 16) : lo_u;
            const int hi = (hi_u >= 8) ? (hi_u - 16) : hi_u;
            const float v0 = static_cast<float>(lo) * scale;
            const float v1 = static_cast<float>(hi) * scale;
            if (to_f16) {
                if (!f32_to_f16_fast(v0, dst[2u * j]) ||
                    !f32_to_f16_fast(v1, dst[2u * j + 1u])) {
                    return MK_ERR_NON_FINITE;
                }
            } else {
                if (!f32_to_bf16_fast(v0, dst[2u * j]) ||
                    !f32_to_bf16_fast(v1, dst[2u * j + 1u])) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
    }
    return MK_OK;
}

mk_status_t decode_hybrid_kv_plane(
    const uint8_t* src,
    size_t n_elems,
    uint8_t kv_type,
    bool already_validated,
    StagingDType target_dtype,
    std::vector<float>& out_f32,
    std::vector<uint16_t>& out_u16) {
    const auto& luts = float_luts();
    if (target_dtype == StagingDType::F32) {
        out_f32.resize(n_elems);
        if (kv_type == MK_HYBRID_KV_F16) {
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t bits = mk_read_u16_le(src + i * 2u);
                if (!already_validated && f16_is_non_finite(bits)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[i] = luts.f16_to_f32[bits];
            }
            return MK_OK;
        }
        if (kv_type == MK_HYBRID_KV_Q8_0) {
            const size_t n_blocks = n_elems / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint16_t s_bits = mk_read_u16_le(src + b * 34u);
                if (!already_validated && f16_is_non_finite(s_bits)) {
                    return MK_ERR_NON_FINITE;
                }
                const float scale = luts.f16_to_f32[s_bits];
                const uint8_t* qs = src + b * 34u + 2u;
                float* dst = out_f32.data() + b * 32u;
                for (size_t j = 0; j < 32u; ++j) {
                    const float v = static_cast<float>(mk_u8_to_i8(qs[j])) * scale;
                    if (!already_validated && !std::isfinite(v)) {
                        return MK_ERR_NON_FINITE;
                    }
                    dst[j] = v;
                }
            }
            return MK_OK;
        }
        return MK_ERR_BAD_QUANT;
    }

    // Direct compact F16 / BF16 staging — zero FP32 KV heap allocation!
    out_u16.resize(n_elems);
    const bool to_f16 = (target_dtype == StagingDType::F16);
    if (kv_type == MK_HYBRID_KV_F16) {
        if (to_f16) {
            if (already_validated) {
                if (n_elems > 0u) {
                    std::memcpy(out_u16.data(), src, n_elems * 2u);
                }
                return MK_OK;
            }
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t bits = mk_read_u16_le(src + i * 2u);
                if (f16_is_non_finite(bits)) {
                    return MK_ERR_NON_FINITE;
                }
                out_u16[i] = bits;
            }
            return MK_OK;
        }
        // F16 -> BF16 via 65536-entry LUT (exact, never overflows since BF16 range >> F16 range).
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = mk_read_u16_le(src + i * 2u);
            if (!already_validated && f16_is_non_finite(bits)) {
                return MK_ERR_NON_FINITE;
            }
            out_u16[i] = luts.f16_to_bf16[bits];
        }
        return MK_OK;
    }

    if (kv_type == MK_HYBRID_KV_Q8_0) {
        const size_t n_blocks = n_elems / 32u;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint16_t s_bits = mk_read_u16_le(src + b * 34u);
            if (!already_validated && f16_is_non_finite(s_bits)) {
                return MK_ERR_NON_FINITE;
            }
            const float scale = luts.f16_to_f32[s_bits];
            const uint8_t* qs = src + b * 34u + 2u;
            uint16_t* dst = out_u16.data() + b * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = static_cast<float>(mk_u8_to_i8(qs[j])) * scale;
                const bool ok = to_f16 ? f32_to_f16_fast(v, dst[j]) : f32_to_bf16_fast(v, dst[j]);
                if (!ok) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t decode_f32_wire_checked(
    const uint8_t* src,
    size_t n_el,
    bool already_validated,
    std::vector<float>& out) {
    out.resize(n_el);
    if (n_el == 0u) {
        return MK_OK;
    }
    if (already_validated) {
        std::memcpy(out.data(), src, n_el * 4u);
        return MK_OK;
    }
    for (size_t i = 0; i < n_el; ++i) {
        const float v = mk_read_f32_le(src + i * 4u);
        if (!std::isfinite(v)) {
            return MK_ERR_NON_FINITE;
        }
        out[i] = v;
    }
    return MK_OK;
}

mk_status_t decode_recurrent_wire_checked(
    const uint8_t* src,
    size_t n_el,
    mk_hybrid_recurrent_quant_t quant,
    bool already_validated,
    std::vector<float>& out) {
    if (quant == MK_RECURRENT_FP32) {
        return decode_f32_wire_checked(src, n_el, already_validated, out);
    }
    out.resize(n_el);
    if (quant == MK_RECURRENT_BF16) {
        for (size_t i = 0; i < n_el; ++i) {
            const uint16_t bits = mk_read_u16_le(src + i * 2u);
            if (!already_validated && bf16_is_non_finite(bits)) {
                return MK_ERR_NON_FINITE;
            }
            out[i] = mk_bf16_to_f32(bits);
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        const auto& f16_lut = float_luts().f16_to_f32;
        size_t pos = 0;
        size_t out_idx = 0;
        while (out_idx < n_el) {
            const size_t glen = std::min<size_t>(n_el - out_idx, MK_HYBRID_GROUP_SIZE);
            const uint16_t s_bits = mk_read_u16_le(src + pos);
            pos += 2u;
            if (!already_validated) {
                if (f16_is_non_finite(s_bits)) {
                    return MK_ERR_NON_FINITE;
                }
                if ((s_bits & 0x8000u) != 0u) {
                    return MK_ERR_BAD_QUANT;
                }
            }
            const float scale = f16_lut[s_bits];
            for (size_t j = 0; j < glen; ++j) {
                const int8_t q = mk_u8_to_i8(src[pos + j]);
                if (!already_validated && (q == INT8_MIN || (s_bits == 0u && q != 0))) {
                    return MK_ERR_BAD_QUANT;
                }
                const float v = static_cast<float>(q) * scale;
                if (!already_validated && !std::isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out[out_idx + j] = v;
            }
            pos += glen;
            out_idx += glen;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

Status stage_mkkv_from_parsed(
    const ParsedMkkvWire& parsed,
    bool strict_bolt_geometry,
    size_t max_model_layers,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const std::optional<RopeRebaseConfig>& rope_cfg,
    StagingDType target_dtype,
    StagedMkkvPage& out,
    std::string& err) {
    out = StagedMkkvPage{};
    if (strict_bolt_geometry && !parsed.strict_bolt_geometry) {
        if (static_cast<uint8_t>(parsed.scope) == 8u) {
            err = "MKKV scope_id 8 (generic_global) violates strict Bolt geometry";
            return Status::ValidationError;
        }
        if (parsed.n_kv_heads != MK_BOLT_N_KV_HEADS) {
            err = "MKKV n_kv_heads violates strict Bolt geometry";
            return Status::ValidationError;
        }
        for (const auto& lv : parsed.layers) {
            const uint16_t exp_hd = lv.is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (lv.head_dim != exp_hd) {
                err = "MKKV head_dim violates strict Bolt geometry";
                return Status::ValidationError;
            }
        }
    }

    const bool has_local = scope_has_local_layers_c(parsed.scope);
    const int64_t delta_pos =
        static_cast<int64_t>(pos_offset) - static_cast<int64_t>(captured_token_origin);
    if ((pos_offset > 0u || delta_pos != 0) && has_local) {
        err = "non-zero pos_offset/RoPE delta is unsupported for MKKV scopes containing local SWA layers";
        return Status::CompatibilityError;
    }

    const bool need_rope = (pos_offset > 0u || delta_pos != 0);
    if (need_rope && !rope_cfg.has_value()) {
        err = "RopeRebaseConfig is required when pos_offset != 0 or delta_pos != 0";
        return Status::ValidationError;
    }

    StagedMkkvPage staging;
    staging.version = parsed.version;
    staging.scope = static_cast<uint32_t>(parsed.scope);
    staging.n_tokens = parsed.n_tokens;
    staging.n_kv_heads = parsed.n_kv_heads;
    staging.has_local_layers = has_local;
    staging.layers.resize(parsed.layers.size());

    std::vector<RopeDeltaTable> rope_tables(parsed.layers.size());
    size_t total_work_bytes = 0;

    struct StripeTask {
        size_t layer_idx;
        bool is_k;
        size_t vec_start;
        size_t vec_count;
    };
    std::vector<StripeTask> tasks;
    const size_t n_vecs =
        static_cast<size_t>(parsed.n_tokens) * static_cast<size_t>(parsed.n_kv_heads);

    for (size_t i = 0; i < parsed.layers.size(); ++i) {
        const auto& lv = parsed.layers[i];
        if (max_model_layers > 0u && lv.layer_id >= max_model_layers) {
            err = "MKKV layer_id exceeds target model layer count";
            return Status::CompatibilityError;
        }
        size_t n_elems = 0;
        if (!checked_mul3(parsed.n_tokens, parsed.n_kv_heads, lv.head_dim, n_elems)) {
            err = "MKKV layer tensor element count overflow";
            return Status::ValidationError;
        }
        auto& dst = staging.layers[i];
        dst.layer_id = lv.layer_id;
        dst.head_dim = lv.head_dim;
        dst.is_global = lv.is_global != 0u;
        dst.kv_dtype = target_dtype;
        if (target_dtype == StagingDType::F32) {
            dst.k_f32.resize(n_elems);
            dst.v_f32.resize(n_elems);
            total_work_bytes += n_elems * 8u;
        } else {
            dst.k_u16.resize(n_elems);
            dst.v_u16.resize(n_elems);
            total_work_bytes += n_elems * 4u;
        }

        if (need_rope) {
            RopeRebaseConfig lcfg = *rope_cfg;
            lcfg.head_dim = lv.head_dim;
            lcfg.is_local_swa_layer = !dst.is_global;
            const Status rst = build_rope_delta_table(
                lcfg, pos_offset, captured_token_origin, rope_tables[i], err);
            if (rst != Status::Ok) {
                return rst;
            }
        }

        // Stripe large planes (~512 vectors = ~256 KiB..1 MiB/stripe) so even 4-layer
        // pages saturate all CPU cores cleanly.
        const size_t stripe_vecs = (n_vecs > 1024u) ? 512u : n_vecs;
        for (size_t vs = 0; vs < n_vecs; vs += stripe_vecs) {
            const size_t vc = std::min(stripe_vecs, n_vecs - vs);
            tasks.push_back(StripeTask{i, true, vs, vc});
            tasks.push_back(StripeTask{i, false, vs, vc});
        }
    }

    const Status pst = parallel_for_tasks(
        tasks.size(),
        total_work_bytes,
        [&](size_t tidx, std::string& terr) -> Status {
            const StripeTask& tk = tasks[tidx];
            const auto& lv = parsed.layers[tk.layer_idx];
            auto& dst = staging.layers[tk.layer_idx];
            const RopeDeltaTable* rtbl = (tk.is_k && need_rope) ? &rope_tables[tk.layer_idx] : nullptr;
            const mk_status_t st = dequant_mkkv_stripe(
                tk.is_k ? lv.k_data : lv.v_data,
                tk.is_k ? lv.k_scales_f16 : lv.v_scales_f16,
                lv.quant,
                tk.vec_start,
                tk.vec_count,
                lv.head_dim,
                parsed.numerics_validated,
                rtbl,
                target_dtype,
                tk.is_k ? dst.k_f32.data() : dst.v_f32.data(),
                tk.is_k ? dst.k_u16.data() : dst.v_u16.data());
            if (st != MK_OK) {
                terr = std::string("MKKV layer dequantize failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            return Status::Ok;
        },
        err);
    if (pst != Status::Ok) {
        return pst;
    }

    staging.validated_by_stage = true;
    out = std::move(staging);
    err.clear();
    return Status::Ok;
}

Status stage_mhsp_from_parsed(
    const ParsedMhspWire& parsed,
    size_t max_model_layers,
    StagingDType target_dtype,
    StagedMhspPage& out,
    std::string& err) {
    out = StagedMhspPage{};
    if (parsed.header.enable_thinking != 0u) {
        err = "MHSP page declares enable_thinking=true";
        return Status::CompatibilityError;
    }

    size_t kv_elems = 0;
    if (!checked_mul3(
            parsed.envelope.n_pos,
            parsed.header.n_kv_heads,
            parsed.header.head_dim,
            kv_elems)) {
        err = "MHSP KV element count overflow";
        return Status::ValidationError;
    }

    StagedMhspPage staging;
    staging.version = parsed.envelope.version;
    staging.n_pos = parsed.envelope.n_pos;
    staging.n_layers = parsed.header.n_layers;
    staging.layers.resize(parsed.layers.size());

    struct MhspTask {
        enum class Kind { KvK, KvV, LayerMisc, Tail } kind;
        size_t layer_idx;
    };
    std::vector<MhspTask> tasks;
    tasks.reserve(parsed.layers.size() * 2u + 1u);

    for (size_t i = 0; i < parsed.layers.size(); ++i) {
        const auto& src = parsed.layers[i];
        if (max_model_layers > 0u && src.row.layer_type != MK_MHSP_LAYER_TYPE_MTP &&
            src.row.layer_id >= max_model_layers) {
            err = "MHSP layer_id exceeds target model layer count";
            return Status::CompatibilityError;
        }
        auto& dst = staging.layers[i];
        dst.layer_id = src.row.layer_id;
        dst.layer_type = src.row.layer_type;
        dst.presence = src.row.presence;
        dst.kv_dtype = target_dtype;
        if ((src.row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            tasks.push_back(MhspTask{MhspTask::Kind::KvK, i});
            tasks.push_back(MhspTask{MhspTask::Kind::KvV, i});
        }
        if ((src.row.presence & (MK_MHSP_PRESENCE_INDEXER | MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN)) != 0u) {
            tasks.push_back(MhspTask{MhspTask::Kind::LayerMisc, i});
        }
    }
    tasks.push_back(MhspTask{MhspTask::Kind::Tail, 0u});

    const Status pst = parallel_for_tasks(
        tasks.size(),
        static_cast<size_t>(parsed.envelope.payload_bytes),
        [&](size_t tidx, std::string& terr) -> Status {
            const auto& tk = tasks[tidx];
            mk_status_t st = MK_OK;
            if (tk.kind == MhspTask::Kind::KvK) {
                const auto& src = parsed.layers[tk.layer_idx];
                auto& dst = staging.layers[tk.layer_idx];
                st = decode_hybrid_kv_plane(
                    src.k_bytes, kv_elems, parsed.header.kv_type,
                    parsed.numerics_validated, target_dtype, dst.k_f32, dst.k_u16);
                if (st != MK_OK) {
                    terr = std::string("MHSP K dequantize failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            } else if (tk.kind == MhspTask::Kind::KvV) {
                const auto& src = parsed.layers[tk.layer_idx];
                auto& dst = staging.layers[tk.layer_idx];
                st = decode_hybrid_kv_plane(
                    src.v_bytes, kv_elems, parsed.header.kv_type,
                    parsed.numerics_validated, target_dtype, dst.v_f32, dst.v_u16);
                if (st != MK_OK) {
                    terr = std::string("MHSP V dequantize failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            } else if (tk.kind == MhspTask::Kind::LayerMisc) {
                const auto& src = parsed.layers[tk.layer_idx];
                auto& dst = staging.layers[tk.layer_idx];
                if ((src.row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
                    st = decode_f32_wire_checked(
                        src.indexer_ring_bytes, src.indexer_ring_el,
                        parsed.numerics_validated, dst.indexer_ring_f32);
                    if (st == MK_OK) {
                        st = decode_f32_wire_checked(
                            src.indexer_pooled_bytes, src.indexer_pooled_el,
                            parsed.numerics_validated, dst.indexer_pooled_f32);
                    }
                }
                if (st == MK_OK && (src.row.presence & MK_MHSP_PRESENCE_CONV) != 0u) {
                    st = decode_f32_wire_checked(
                        src.gdn_conv_bytes, src.gdn_conv_el,
                        parsed.numerics_validated, dst.gdn_conv_f32);
                }
                if (st == MK_OK && (src.row.presence & MK_MHSP_PRESENCE_GDN) != 0u) {
                    st = decode_recurrent_wire_checked(
                        src.gdn_state_bytes, src.gdn_state_el,
                        parsed.envelope.recurrent_quant,
                        parsed.numerics_validated, dst.gdn_state_f32);
                }
                if (st != MK_OK) {
                    terr = std::string("MHSP layer state decode failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            } else {
                st = decode_f32_wire_checked(
                    parsed.ple_conv_bytes, parsed.ple_conv_el,
                    parsed.numerics_validated, staging.ple_conv_f32);
                if (st == MK_OK) {
                    staging.tok_hist.resize(parsed.tok_hist_el);
                    for (size_t i = 0; i < parsed.tok_hist_el; ++i) {
                        staging.tok_hist[i] = mk_read_i32_le(parsed.tok_hist_bytes + i * 4u);
                    }
                    st = decode_f32_wire_checked(
                        parsed.last_h_nextn_bytes, parsed.last_h_nextn_el,
                        parsed.numerics_validated, staging.last_h_nextn_f32);
                }
                if (st != MK_OK) {
                    terr = std::string("MHSP tail decode failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            }
            return Status::Ok;
        },
        err);
    if (pst != Status::Ok) {
        return pst;
    }

    staging.validated_by_stage = true;
    out = std::move(staging);
    err.clear();
    return Status::Ok;
}

Status stage_chsp_from_parsed(
    const ParsedChspWire& parsed,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagingDType target_dtype,
    StagedChspPage& out,
    std::string& err) {
    out = StagedChspPage{};
    if (expected_mamba_layers > 0u && parsed.mamba_layers.size() != expected_mamba_layers) {
        err = "CHSP mamba layer count mismatch";
        return Status::CompatibilityError;
    }
    if (expected_attn_layers > 0u && parsed.attn_layers.size() != expected_attn_layers) {
        err = "CHSP attention layer count mismatch";
        return Status::CompatibilityError;
    }

    size_t kv_elems = 0;
    if (!checked_mul3(
            parsed.envelope.n_pos,
            parsed.header.n_kv_heads,
            parsed.header.head_dim,
            kv_elems)) {
        err = "CHSP KV element count overflow";
        return Status::ValidationError;
    }

    StagedChspPage staging;
    staging.version = parsed.envelope.version;
    staging.n_pos = parsed.envelope.n_pos;
    staging.mamba_layers.resize(parsed.mamba_layers.size());
    staging.attn_layers.resize(parsed.attn_layers.size());
    for (auto& al : staging.attn_layers) {
        al.kv_dtype = target_dtype;
    }

    struct ChspTask {
        enum class Kind { Mamba, AttnK, AttnV, Tail } kind;
        size_t idx;
    };
    std::vector<ChspTask> tasks;
    tasks.reserve(parsed.mamba_layers.size() + parsed.attn_layers.size() * 2u + 1u);
    for (size_t i = 0; i < parsed.mamba_layers.size(); ++i) {
        tasks.push_back(ChspTask{ChspTask::Kind::Mamba, i});
    }
    for (size_t i = 0; i < parsed.attn_layers.size(); ++i) {
        tasks.push_back(ChspTask{ChspTask::Kind::AttnK, i});
        tasks.push_back(ChspTask{ChspTask::Kind::AttnV, i});
    }
    tasks.push_back(ChspTask{ChspTask::Kind::Tail, 0u});

    const Status pst = parallel_for_tasks(
        tasks.size(),
        static_cast<size_t>(parsed.envelope.payload_bytes),
        [&](size_t tidx, std::string& terr) -> Status {
            const auto& tk = tasks[tidx];
            mk_status_t st = MK_OK;
            if (tk.kind == ChspTask::Kind::Mamba) {
                const auto& src = parsed.mamba_layers[tk.idx];
                auto& dst = staging.mamba_layers[tk.idx];
                st = decode_f32_wire_checked(
                    src.conv_bytes, src.conv_el, parsed.numerics_validated, dst.conv_state_f32);
                if (st == MK_OK) {
                    st = decode_recurrent_wire_checked(
                        src.ssm_bytes, src.ssm_el, parsed.envelope.recurrent_quant,
                        parsed.numerics_validated, dst.ssm_state_f32);
                }
                if (st != MK_OK) {
                    terr = std::string("CHSP mamba decode failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            } else if (tk.kind == ChspTask::Kind::AttnK) {
                const auto& src = parsed.attn_layers[tk.idx];
                auto& dst = staging.attn_layers[tk.idx];
                st = decode_hybrid_kv_plane(
                    src.k_bytes, kv_elems, parsed.header.kv_type,
                    parsed.numerics_validated, target_dtype, dst.k_f32, dst.k_u16);
                if (st != MK_OK) {
                    terr = std::string("CHSP K dequantize failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            } else if (tk.kind == ChspTask::Kind::AttnV) {
                const auto& src = parsed.attn_layers[tk.idx];
                auto& dst = staging.attn_layers[tk.idx];
                st = decode_hybrid_kv_plane(
                    src.v_bytes, kv_elems, parsed.header.kv_type,
                    parsed.numerics_validated, target_dtype, dst.v_f32, dst.v_u16);
                if (st != MK_OK) {
                    terr = std::string("CHSP V dequantize failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            } else {
                st = decode_f32_wire_checked(
                    parsed.last_hidden_bytes, parsed.last_hidden_el,
                    parsed.numerics_validated, staging.last_hidden_f32);
                if (st != MK_OK) {
                    terr = std::string("CHSP last_hidden decode failed: ") + mk_status_str(st);
                    return map_mk_status(st);
                }
            }
            return Status::Ok;
        },
        err);
    if (pst != Status::Ok) {
        return pst;
    }

    staging.validated_by_stage = true;
    out = std::move(staging);
    err.clear();
    return Status::Ok;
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
        contains_nul(policy.expected_sha256) ||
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
    size_t runtime_max_blob = MK_MAX_PAGE_BYTES;
#ifdef MK_MAX_DECODED_BYTES
    if (mk_resolve_max_page_bytes(&runtime_max_blob) != MK_OK) {
        err = "invalid MONGRELKV_MAX_BLOB_BYTES environment override";
        return Status::ValidationError;
    }
#endif
    if (policy.max_bytes > runtime_max_blob) {
        err = "policy.max_bytes exceeds resolved MKKV max_blob_bytes ceiling";
        return Status::ValidationError;
    }

    const size_t page_cap = policy.max_bytes > 0u ? policy.max_bytes : runtime_max_blob;
    ScopedMkConfinedBundle pinned_bundle;
    ScopedMkBuf page_buf;
    ScopedMkBuf manifest_buf;
    ScopedMkBuf raw_buf;
    std::shared_ptr<const uint8_t> page_owner;
    const uint8_t* page_ptr = nullptr;
    size_t page_len = 0;
    const uint8_t* manifest_ptr = nullptr;
    size_t manifest_len = 0;
    bool has_manifest_file = false;
    const uint8_t* raw_ptr = nullptr;
    size_t raw_len = 0;
    bool has_raw_file = false;
    mk_status_t st = MK_OK;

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
        // Transfer page_bytes ownership zero-copy into shared_ptr with mk_free deleter.
        uint8_t* owned_raw = pinned_bundle.value.page_bytes;
        page_len = pinned_bundle.value.page_len;
        pinned_bundle.value.page_bytes = nullptr;
        pinned_bundle.value.page_len = 0;
        page_owner = std::shared_ptr<const uint8_t>(
            owned_raw, [](const uint8_t* p) noexcept { mk_free(const_cast<uint8_t*>(p)); });
        page_ptr = page_owner.get();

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
            const std::string fallback_raw = policy.page_path + ".raw";
            const mk_status_t r = mk_read_file_confined(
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
        if (!has_manifest_file && (policy.require_manifest || !policy.hmac_key.empty())) {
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
        uint8_t* owned_raw = page_buf.ptr;
        page_len = page_buf.len;
        page_buf.ptr = nullptr;
        page_buf.len = 0;
        page_owner = std::shared_ptr<const uint8_t>(
            owned_raw, [](const uint8_t* p) noexcept { mk_free(const_cast<uint8_t*>(p)); });
        page_ptr = page_owner.get();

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
                const mk_status_t r = mk_read_file_confined(
                    policy.allowed_dir.c_str(), explicit_rel.c_str(), cap, &buf.ptr, &buf.len);
                if (r == MK_OK) {
                    found = true;
                }
                return r;
            }
            const std::string stem = strip_page_ext(policy.page_path);
            if (!stem.empty()) {
                const std::string cand = stem + suffix;
                const mk_status_t r = mk_read_file_confined(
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
            const mk_status_t r = mk_read_file_confined(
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
    if (is_hybrid && policy.pos_offset != 0u) {
        err = "non-zero pos_offset is unsupported for hybrid MHSP/CHSP pages";
        return Status::CompatibilityError;
    }

    // Compute hardware-accelerated page SHA-256 ONCE and reuse for manifest + cache salt.
    uint8_t page_digest[MK_SHA256_BYTES]{};
    sha256_fast(page_ptr, page_len, page_digest);
    char page_hex[MK_SHA256_HEX_LEN + 1]{};
    mk_hex_encode(page_digest, MK_SHA256_BYTES, page_hex);

    mk_bundle_policy_t c_pol{};
    c_pol.check_crc32 = policy.check_crc32 ? 1 : 0;
    c_pol.expected_crc32 = policy.expected_crc32;
    c_pol.expected_page_sha256 =
        policy.expected_sha256.empty() ? nullptr : policy.expected_sha256.c_str();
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
    st = verify_manifest_bundle_fast(
        page_ptr,
        page_len,
        has_manifest_file ? manifest_ptr : nullptr,
        has_manifest_file ? manifest_len : 0u,
        has_raw_file ? raw_ptr : nullptr,
        has_raw_file ? raw_len : 0u,
        has_raw_file,
        &c_pol,
        page_digest,
        has_manifest_file ? &manifest.value : nullptr);
    if (st != MK_OK) {
        err = std::string("manifest bundle verification failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    manifest.active = has_manifest_file;

    if (manifest.active && manifest.value.has_enable_thinking &&
        manifest.value.enable_thinking != 0u) {
        err = "manifest declares enable_thinking=true; MongrelKV serving requires enable_thinking=false";
        return Status::CompatibilityError;
    }
    if (is_hybrid && manifest.active && manifest.value.has_captured_token_origin &&
        manifest.value.captured_token_origin != 0u) {
        err = "non-zero captured_token_origin is unsupported for hybrid MHSP/CHSP pages";
        return Status::CompatibilityError;
    }

    // Zero-copy structural parse + parallel numeric validation, cached in VerifiedBundle
    // so stage_*_page(bundle, ...) never re-parses or copies the wire payload.
    auto parsed_cache = std::make_shared<ParsedBundleState>();
    if (detected == MK_FORMAT_MKKV) {
        parsed_cache->format = Format::Mkkv;
        st = parse_mkkv_wire_structural(page_ptr, page_len, false, parsed_cache->mkkv);
        if (st != MK_OK) {
            err = std::string("MKKV parse failed: ") + mk_status_str(st);
            return map_mk_status(st);
        }
        if (policy.pos_offset > 0u && scope_has_local_layers_c(parsed_cache->mkkv.scope)) {
            err = "non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers";
            return Status::CompatibilityError;
        }
        const Status vst = validate_parsed_mkkv_parallel(parsed_cache->mkkv, page_len, err);
        if (vst != Status::Ok) {
            return vst;
        }
        parsed_cache->mkkv.numerics_validated = true;
    } else {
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
            parsed_cache->format = Format::Mhsp;
            st = parse_mhsp_wire_structural(page_ptr, page_len, parsed_cache->mhsp);
            if (st != MK_OK) {
                err = std::string("MHSP decode failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            if (parsed_cache->mhsp.header.enable_thinking != 0u) {
                err = "MHSP header declares enable_thinking=true; serving requires enable_thinking=false";
                return Status::CompatibilityError;
            }
            const Status vst = validate_parsed_mhsp_parallel(parsed_cache->mhsp, page_len, err);
            if (vst != Status::Ok) {
                return vst;
            }
            parsed_cache->mhsp.numerics_validated = true;
        } else {
            parsed_cache->format = Format::Chsp;
            st = parse_chsp_wire_structural(page_ptr, page_len, parsed_cache->chsp);
            if (st != MK_OK) {
                err = std::string("CHSP decode failed: ") + mk_status_str(st);
                return map_mk_status(st);
            }
            const Status vst = validate_parsed_chsp_parallel(parsed_cache->chsp, page_len, err);
            if (vst != Status::Ok) {
                return vst;
            }
            parsed_cache->chsp.numerics_validated = true;
        }
    }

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
        1u,
        salt_buf);
    if (st != MK_OK) {
        err = std::string("cache salt derivation failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    out.format = parsed_cache->format;
    out.page_owner = std::move(page_owner);
    out.page_len = page_len;
    out.parsed_cache = std::move(parsed_cache);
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
    const mk_status_t st =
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
    if (cfg.is_local_swa_layer && pos_offset > 0u) {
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

    const mk_status_t st = mk_rope_rebase_keys_f32_checked(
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
    std::string& err,
    StagingDType target_dtype) {
    out = StagedMkkvPage{};
    ParsedMkkvWire parsed;
    const mk_status_t st = parse_mkkv_wire_structural(
        page_bytes.data(), page_bytes.size(), strict_bolt_geometry, parsed);
    if (st != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    return stage_mkkv_from_parsed(
        parsed, strict_bolt_geometry, max_model_layers,
        pos_offset, captured_token_origin, rope_cfg, target_dtype, out, err);
}

Status stage_mkkv_page(
    const VerifiedBundle& bundle,
    bool strict_bolt_geometry,
    size_t max_model_layers,
    uint32_t pos_offset,
    uint32_t captured_token_origin,
    const std::optional<RopeRebaseConfig>& rope_cfg,
    StagedMkkvPage& out,
    std::string& err,
    StagingDType target_dtype) {
    out = StagedMkkvPage{};
    if (bundle.parsed_cache && bundle.parsed_cache->format == Format::Mkkv) {
        return stage_mkkv_from_parsed(
            bundle.parsed_cache->mkkv, strict_bolt_geometry, max_model_layers,
            pos_offset, captured_token_origin, rope_cfg, target_dtype, out, err);
    }
    const uint8_t* ptr = bundle.page_data();
    const size_t len = bundle.page_size();
    if (ptr == nullptr || len == 0u) {
        err = "VerifiedBundle does not contain an MKKV page";
        return Status::ValidationError;
    }
    ParsedMkkvWire parsed;
    const mk_status_t st = parse_mkkv_wire_structural(ptr, len, strict_bolt_geometry, parsed);
    if (st != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    return stage_mkkv_from_parsed(
        parsed, strict_bolt_geometry, max_model_layers,
        pos_offset, captured_token_origin, rope_cfg, target_dtype, out, err);
}

Status commit_staged_mkkv(
    StagedMkkvPage&& staged,
    std::unordered_map<uint16_t, MkkvCacheSlot>& target_slots,
    std::string& err,
    bool verify_finite) {
    if (staged.n_tokens == 0u || staged.layers.empty()) {
        err = "cannot commit empty staged MKKV page";
        return Status::ValidationError;
    }
    const bool check_finite = verify_finite || !staged.validated_by_stage;
    for (const auto& layer : staged.layers) {
        size_t expected_elems = 0;
        if (!checked_mul3(staged.n_tokens, staged.n_kv_heads, layer.head_dim, expected_elems)) {
            err = "staged MKKV layer shape overflow";
            return Status::ValidationError;
        }
        if (layer.kv_dtype == StagingDType::F32) {
            if (layer.k_f32.size() != expected_elems || layer.v_f32.size() != expected_elems) {
                err = "staged MKKV layer shape mismatch";
                return Status::ValidationError;
            }
            if (check_finite && (!all_finite_f32(layer.k_f32) || !all_finite_f32(layer.v_f32))) {
                err = "staged MKKV layer contains non-finite value";
                return Status::ValidationError;
            }
        } else {
            if (layer.k_u16.size() != expected_elems || layer.v_u16.size() != expected_elems) {
                err = "staged MKKV compact layer shape mismatch";
                return Status::ValidationError;
            }
            if (check_finite &&
                (!all_finite_u16(layer.k_u16, layer.kv_dtype) ||
                 !all_finite_u16(layer.v_u16, layer.kv_dtype))) {
                err = "staged MKKV compact layer contains non-finite value";
                return Status::ValidationError;
            }
        }
    }
    std::unordered_map<uint16_t, MkkvCacheSlot> next_slots;
    next_slots.reserve(staged.layers.size());
    for (auto& layer : staged.layers) {
        MkkvCacheSlot slot;
        slot.n_tokens = staged.n_tokens;
        slot.n_kv_heads = staged.n_kv_heads;
        slot.head_dim = layer.head_dim;
        slot.kv_dtype = layer.kv_dtype;
        slot.k_f32 = std::move(layer.k_f32);
        slot.v_f32 = std::move(layer.v_f32);
        slot.k_u16 = std::move(layer.k_u16);
        slot.v_u16 = std::move(layer.v_u16);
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
    std::string& err,
    StagingDType target_dtype) {
    out = StagedMhspPage{};
    ParsedMhspWire parsed;
    const mk_status_t st = parse_mhsp_wire_structural(page_bytes.data(), page_bytes.size(), parsed);
    if (st != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    return stage_mhsp_from_parsed(parsed, max_model_layers, target_dtype, out, err);
}

Status stage_mhsp_page(
    const VerifiedBundle& bundle,
    size_t max_model_layers,
    StagedMhspPage& out,
    std::string& err,
    StagingDType target_dtype) {
    out = StagedMhspPage{};
    if (bundle.parsed_cache && bundle.parsed_cache->format == Format::Mhsp) {
        return stage_mhsp_from_parsed(
            bundle.parsed_cache->mhsp, max_model_layers, target_dtype, out, err);
    }
    const uint8_t* ptr = bundle.page_data();
    const size_t len = bundle.page_size();
    if (ptr == nullptr || len == 0u) {
        err = "VerifiedBundle does not contain an MHSP page";
        return Status::ValidationError;
    }
    ParsedMhspWire parsed;
    const mk_status_t st = parse_mhsp_wire_structural(ptr, len, parsed);
    if (st != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    return stage_mhsp_from_parsed(parsed, max_model_layers, target_dtype, out, err);
}

Status commit_staged_mhsp(
    StagedMhspPage&& staged,
    std::unordered_map<uint16_t, MhspCacheSlot>& target_slots,
    std::string& err,
    bool verify_finite) {
    if (staged.n_pos == 0u || staged.layers.empty()) {
        err = "cannot commit empty staged MHSP page";
        return Status::ValidationError;
    }
    const bool check_finite = verify_finite || !staged.validated_by_stage;
    std::unordered_map<uint16_t, MhspCacheSlot> next_slots;
    next_slots.reserve(staged.layers.size());
    for (auto& layer : staged.layers) {
        if (check_finite) {
            const bool kv_ok = (layer.kv_dtype == StagingDType::F32)
                                   ? (all_finite_f32(layer.k_f32) && all_finite_f32(layer.v_f32))
                                   : (all_finite_u16(layer.k_u16, layer.kv_dtype) &&
                                      all_finite_u16(layer.v_u16, layer.kv_dtype));
            if (!kv_ok || !all_finite_f32(layer.indexer_ring_f32) ||
                !all_finite_f32(layer.indexer_pooled_f32) ||
                !all_finite_f32(layer.gdn_conv_f32) || !all_finite_f32(layer.gdn_state_f32)) {
                err = "staged MHSP layer contains non-finite value";
                return Status::ValidationError;
            }
        }
        MhspCacheSlot slot;
        slot.layer_type = layer.layer_type;
        slot.presence = layer.presence;
        slot.n_pos = staged.n_pos;
        slot.kv_dtype = layer.kv_dtype;
        slot.k_f32 = std::move(layer.k_f32);
        slot.v_f32 = std::move(layer.v_f32);
        slot.k_u16 = std::move(layer.k_u16);
        slot.v_u16 = std::move(layer.v_u16);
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
    std::string& err,
    StagingDType target_dtype) {
    out = StagedChspPage{};
    ParsedChspWire parsed;
    const mk_status_t st = parse_chsp_wire_structural(page_bytes.data(), page_bytes.size(), parsed);
    if (st != MK_OK) {
        err = std::string("CHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    return stage_chsp_from_parsed(
        parsed, expected_mamba_layers, expected_attn_layers, target_dtype, out, err);
}

Status stage_chsp_page(
    const VerifiedBundle& bundle,
    size_t expected_mamba_layers,
    size_t expected_attn_layers,
    StagedChspPage& out,
    std::string& err,
    StagingDType target_dtype) {
    out = StagedChspPage{};
    if (bundle.parsed_cache && bundle.parsed_cache->format == Format::Chsp) {
        return stage_chsp_from_parsed(
            bundle.parsed_cache->chsp, expected_mamba_layers, expected_attn_layers,
            target_dtype, out, err);
    }
    const uint8_t* ptr = bundle.page_data();
    const size_t len = bundle.page_size();
    if (ptr == nullptr || len == 0u) {
        err = "VerifiedBundle does not contain a CHSP page";
        return Status::ValidationError;
    }
    ParsedChspWire parsed;
    const mk_status_t st = parse_chsp_wire_structural(ptr, len, parsed);
    if (st != MK_OK) {
        err = std::string("CHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    return stage_chsp_from_parsed(
        parsed, expected_mamba_layers, expected_attn_layers, target_dtype, out, err);
}

Status commit_staged_chsp(
    StagedChspPage&& staged,
    ChspCacheTarget& target,
    std::string& err,
    bool verify_finite) {
    if (staged.n_pos == 0u || (staged.mamba_layers.empty() && staged.attn_layers.empty())) {
        err = "cannot commit empty staged CHSP page";
        return Status::ValidationError;
    }
    const bool check_finite = verify_finite || !staged.validated_by_stage;
    if (check_finite) {
        for (const auto& ml : staged.mamba_layers) {
            if (!all_finite_f32(ml.conv_state_f32) || !all_finite_f32(ml.ssm_state_f32)) {
                err = "staged CHSP mamba layer contains non-finite value";
                return Status::ValidationError;
            }
        }
        for (const auto& al : staged.attn_layers) {
            const bool kv_ok = (al.kv_dtype == StagingDType::F32)
                                   ? (all_finite_f32(al.k_f32) && all_finite_f32(al.v_f32))
                                   : (all_finite_u16(al.k_u16, al.kv_dtype) &&
                                      all_finite_u16(al.v_u16, al.kv_dtype));
            if (!kv_ok) {
                err = "staged CHSP attention layer contains non-finite value";
                return Status::ValidationError;
            }
        }
        if (!all_finite_f32(staged.last_hidden_f32)) {
            err = "staged CHSP last_hidden contains non-finite value";
            return Status::ValidationError;
        }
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
