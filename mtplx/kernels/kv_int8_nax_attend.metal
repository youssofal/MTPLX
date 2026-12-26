// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of kv_int8_nax_attend.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _STRIDED_AND_NT_HDR

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define MTPLX_KV_I8_HAS_NT 1
#endif
#endif

inline uint4 mtplx_load_u4_kv(const device int8_t* base, uint64_t byte_off) {
#if defined(MTPLX_KV_I8_NT) && (MTPLX_KV_I8_NT == 1) && defined(MTPLX_KV_I8_HAS_NT)
  return __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(base + byte_off));
#else
  return *reinterpret_cast<const device uint4*>(base + byte_off);
#endif
}

inline uint4 mtplx_load_u4_kv(const constant int8_t* base, uint64_t byte_off) {
  return *reinterpret_cast<const constant uint4*>(base + byte_off);
}

template <typename T>
inline T mtplx_exact_sigmoid(T v) {
  const T one = static_cast<T>(1.0f);
  const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
  return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}

template <typename T, int N>
inline vec<T, N> mtplx_load_vec_strided(const device T* ptr, size_t base, uint32_t d0, size_t ds) {
  if (ds == 1u && ((base & (uint32_t(N) - 1u)) == 0u) &&
      ((reinterpret_cast<size_t>(ptr) & (sizeof(vec<T, N>) - 1u)) == 0u)) {
    return *reinterpret_cast<const device vec<T, N>*>(ptr + base + size_t(d0));
  }
  vec<T, N> out;
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    out[e] = ptr[base + size_t(d0 + uint32_t(e)) * ds];
  }
  return out;
}

template <typename T, int N>
inline vec<T, N> mtplx_load_vec_strided(const constant T* ptr, size_t base, uint32_t d0, size_t ds) {
  if (ds == 1u && ((base & (uint32_t(N) - 1u)) == 0u) &&
      ((reinterpret_cast<size_t>(ptr) & (sizeof(vec<T, N>) - 1u)) == 0u)) {
    return *reinterpret_cast<const constant vec<T, N>*>(ptr + base + size_t(d0));
  }
  vec<T, N> out;
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    out[e] = ptr[base + size_t(d0 + uint32_t(e)) * ds];
  }
  return out;
}

// END _STRIDED_AND_NT_HDR

// MARK: - _TOK_ATTEND_HELPERS_HDR

template <typename IdxPtr, typename OkPtr>
inline int32_t mtplx_resolve_row_tok(
    uint32_t slot,
    uint32_t eff_end,
    IdxPtr tok_idx_row,
    OkPtr tok_ok_row,
    uint32_t kv_len) {
  if (slot >= eff_end) {
    return -1;
  }
  if (!tok_ok_row[slot]) {
    return -1;
  }
  const int32_t tok = tok_idx_row[slot];
  if (tok < 0 || uint32_t(tok) >= kv_len) {
    return -1;
  }
  return tok;
}

template <typename IdxPtr, typename OkPtr>
inline int32_t mtplx_resolve_row_tok_strided(
    uint32_t slot,
    uint32_t eff_end,
    IdxPtr tok_idx_base,
    size_t idx_s1,
    OkPtr tok_ok_base,
    size_t ok_s1,
    uint32_t kv_len) {
  if (slot >= eff_end) {
    return -1;
  }
  if (!tok_ok_base[size_t(slot) * ok_s1]) {
    return -1;
  }
  const int32_t tok = tok_idx_base[size_t(slot) * idx_s1];
  if (tok < 0 || uint32_t(tok) >= kv_len) {
    return -1;
  }
  return tok;
}

// END _TOK_ATTEND_HELPERS_HDR

// MARK: - _ATTEND_HELPERS_HDR

template <typename IdxPtr>
inline int32_t mtplx_resolve_sparse_tok(
    uint32_t cand,
    uint32_t eff_end,
    IdxPtr block_ids,
    uint32_t num_blocks,
    uint32_t block_size,
    uint32_t kv_len,
    uint32_t t_cap) {
  if (cand >= eff_end) {
    return -1;
  }
  const uint32_t b_idx = cand / block_size;
  if (b_idx >= num_blocks) {
    return -1;
  }
  const int32_t bid = block_ids[b_idx];
  if (bid < 0) {
    return -1;
  }
  const uint32_t in_b = cand - b_idx * block_size;
  const int64_t phys = int64_t(bid) * int64_t(block_size) + int64_t(in_b);
  if (phys < 0 || uint64_t(phys) >= uint64_t(kv_len) || uint64_t(phys) >= uint64_t(t_cap)) {
    return -1;
  }
  return int32_t(phys);
}

// END _ATTEND_HELPERS_HDR

// MARK: - _build_attend_source.sm_xor_max
tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(1)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(2)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(4)));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(4));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(4));
// END _build_attend_source.sm_xor_max

// MARK: - _build_attend_source.sparse_params
const uint32_t num_blocks = params[12];
  const uint32_t block_size = params[13];
  const uint32_t total_cand = num_blocks * block_size;
  uint32_t chunk_tokens = params[8];
  if (chunk_tokens == 0u) {
    const uint32_t total_kv_tiles = (total_cand > 0u) ? (((total_cand - 1u) >> 5u) + 1u) : 0u;
    const uint32_t dyn_tps = (total_kv_tiles > 0u) ? ((total_kv_tiles + num_splits - 1u) / num_splits) : 1u;
    chunk_tokens = dyn_tps << 5u;
  }
  const uint32_t split_start = split_idx * chunk_tokens;
  const uint32_t eff_end = (kv_len == 0u) ? 0u : min(split_start + chunk_tokens, total_cand);
// END _build_attend_source.sparse_params
