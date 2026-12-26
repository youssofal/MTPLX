// The two ends of the expert step for a group of rows: the picks go in grouped by expert, so that every
// expert is read once, and come out as the rows' outputs. The products between them are
// mtplx/kernels/moe_staged_nax.py's. mtplx/kernels/moe_wide.py sets the sizes and types.

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Every kernel here ranks the rows' experts and groups the picks by expert in one threadgroup of `simds`
// SIMD groups. No row picks an expert twice, so one bit per row and expert (four words) places every pick
// without a sort, for up to 128 rows.
constant constexpr uint kMwRowWords = 4;

// Probabilities are ranked after rounding to the stream's type, a tie goes to the higher expert, and a row
// lists its picks from the least likely up: the choices and scores of the stock softmax, partition and
// normalisation.
template <uint EXPERTS, uint TOP_K, bool NORMALIZE, typename T>
inline void mw_rank(
    device const T* logits, device const T* shared_logits, device const T* sigmoid, uint rows,
    threadgroup atomic_uint* rows_of, threadgroup ushort* picked, uint tid, uint sg, uint lane, uint simds,
    device T* scores, device T* factor) {
  constexpr uint each = EXPERTS / 32;
  const uint threads = 32 * simds;
  for (uint i = tid; i < EXPERTS * kMwRowWords; i += threads) atomic_store_explicit(rows_of + i, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = sg; r < rows; r += simds) {
    float value[each], top = -INFINITY, total = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < each; ++i) {
      value[i] = float(logits[r * EXPERTS + 32 * i + lane]);
      top = max(top, value[i]);
    }
    top = simd_max(top);
#pragma clang loop unroll(full)
    for (uint i = 0; i < each; ++i) {
      value[i] = fast::exp(value[i] - top);
      total += value[i];
    }
    const float scale = 1.0f / simd_sum(total);
    uint key[each];
#pragma clang loop unroll(full)
    for (uint i = 0; i < each; ++i) key[i] = (uint(as_type<ushort>(T(value[i] * scale))) << 16) | (32 * i + lane + 1);
    T kept[TOP_K], mass = T(0);
    for (uint rank = 0; rank < TOP_K; ++rank) {
      uint best = 0;
#pragma clang loop unroll(full)
      for (uint i = 0; i < each; ++i) best = max(best, key[i]);
      best = simd_max(best);
      const uint slot = TOP_K - 1 - rank, e = (best & 0xffff) - 1;
      kept[slot] = as_type<T>(ushort(best >> 16));
      if (lane == 0) {
        picked[r * TOP_K + slot] = ushort(e);
        atomic_fetch_or_explicit(rows_of + e * kMwRowWords + r / 32, 1u << (r % 32), memory_order_relaxed);
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < each; ++i) key[i] = key[i] == best ? 0 : key[i];
    }
    if (lane == 0) {
      for (uint k = 0; k < TOP_K; ++k) mass = kept[k] + mass;
      for (uint k = 0; k < TOP_K; ++k) scores[r * TOP_K + k] = NORMALIZE ? T(kept[k] / mass) : kept[k];
      factor[r] = sigmoid[as_type<ushort>(shared_logits[r])];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// How many rows an expert has.
inline uint mw_count(threadgroup atomic_uint* rows_of, uint e) {
  uint count = 0;
#pragma clang loop unroll(full)
  for (uint w = 0; w < kMwRowWords; ++w) count += popcount(atomic_load_explicit(rows_of + e * kMwRowWords + w, memory_order_relaxed));
  return count;
}

// Where row r's pick of expert e goes when the expert's rows begin at `first`.
inline uint mw_place(threadgroup atomic_uint* rows_of, uint first, uint e, uint r) {
#pragma clang loop unroll(full)
  for (uint w = 0; w < kMwRowWords; ++w) {
    const uint below = 32 * w >= r ? 0u : r - 32 * w >= 32 ? ~0u : (1u << (r - 32 * w)) - 1;
    first += popcount(atomic_load_explicit(rows_of + e * kMwRowWords + w, memory_order_relaxed) & below);
  }
  return first;
}

// `mine` summed over the experts before this thread's, and the first of the two over all of them.
inline uint2 mw_before(uint2 mine, threadgroup uint2* running, uint sg, uint lane, uint simds, thread uint& all) {
  uint2 before = simd_prefix_exclusive_sum(mine);
  if (lane == 31) running[sg] = before + mine;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  all = 0;
  for (uint i = 0; i < simds; ++i) {
    if (i < sg) before += running[i];
    all += running[i].x;
  }
  return before;
}

// The picks in the order of their experts, for products that take one expert after the other.
template <uint EXPERTS, uint TOP_K>
inline void mw_group(
    threadgroup atomic_uint* rows_of, threadgroup ushort* picked, threadgroup uint2* running, threadgroup uint* place, uint rows,
    uint tid, uint sg, uint lane, uint simds, uint hidden_tiles, uint down_tiles,
    device uint* unique_experts, device uint* pair_offsets, device uint* pair_indices, device uint* grid) {
  const uint threads = 32 * simds, pairs = rows * TOP_K;
  uint2 mine = 0;  // is the expert live, how many rows it has
  if (tid < EXPERTS) {
    mine.y = mw_count(rows_of, tid);
    mine.x = mine.y > 0;
  }
  uint live;
  const uint2 before = mw_before(mine, running, sg, lane, simds, live);
  if (tid < EXPERTS) place[tid] = before.y;
  if (mine.x) {
    unique_experts[before.x] = tid;
    pair_offsets[before.x] = before.y;
  }
  if (tid == 0) {
    pair_offsets[live] = pairs;
    grid[0] = hidden_tiles;
    grid[1] = live;
    grid[2] = 1;
    grid[3] = down_tiles;
    grid[4] = live;
    grid[5] = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += threads) pair_indices[mw_place(rows_of, place[picked[p]], picked[p], p / TOP_K)] = p;
}

// The same order for products on tiles of up to TILE rows of one expert: the expert and the row of every place, the
// place of every pick, and the tiles as (first place, expert, rows), with their number for an indirect launch.
template <uint EXPERTS, uint TOP_K, uint TILE>
inline void mw_tiles(
    threadgroup atomic_uint* rows_of, threadgroup ushort* picked, threadgroup uint2* running, threadgroup uint* place, uint rows,
    uint tid, uint sg, uint lane, uint simds, uint hidden_tiles, uint down_tiles,
    device uint* expert_of, device uint* row_of, device uint* place_of, device uint4* tiles, device uint* tile_count, device uint* grid) {
  const uint threads = 32 * simds, pairs = rows * TOP_K;
  uint2 mine = 0;  // the expert's tiles and its rows
  if (tid < EXPERTS) {
    mine.y = mw_count(rows_of, tid);
    mine.x = (mine.y + TILE - 1) / TILE;
  }
  uint live;
  const uint2 before = mw_before(mine, running, sg, lane, simds, live);
  if (tid < EXPERTS) place[tid] = before.y;
  for (uint t = 0; t < mine.x; ++t) tiles[before.x + t] = uint4(before.y + t * TILE, tid, min(TILE, mine.y - t * TILE), 0);
  if (tid == 0) {
    tile_count[0] = live;
    grid[0] = hidden_tiles;
    grid[1] = live;
    grid[2] = 1;
    grid[3] = down_tiles;
    grid[4] = live;
    grid[5] = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += threads) {
    const uint e = picked[p], r = p / TOP_K, to = mw_place(rows_of, place[e], e, r);
    expert_of[to] = e;
    row_of[to] = r;
    place_of[p] = to;
  }
}

// A row's experts by their scores, its shared expert by its gate, and the hyper-connection write that
// follows (STREAMS copies of the row, or none). Four columns a thread.
template <uint TOP_K, uint HIDDEN, uint STREAMS, typename T>
inline void mw_combine(uint2 at, device const float* picks, device const T* scores, device const T* shared,
                       device const T* factor, device const T* hyper, device const T* inject, device T* out) {
  const uint r = at.y, c = 4 * at.x;
  float4 sum = 0.0f;
#pragma clang loop unroll(full)
  for (uint k = r * TOP_K; k < (r + 1) * TOP_K; ++k)
    sum = fma(*reinterpret_cast<device const float4*>(picks + ulong(k) * HIDDEN + c), float4(float(scores[k])), sum);
  sum = fma(float4(*reinterpret_cast<device const vec<T, 4>*>(shared + r * HIDDEN + c)), float4(float(factor[r])), sum);
  const vec<T, 4> row = vec<T, 4>(sum);
  if (STREAMS == 0) *reinterpret_cast<device vec<T, 4>*>(out + r * HIDDEN + c) = row;
#pragma clang loop unroll(full)
  for (uint s = 0; s < STREAMS; ++s) {
    const uint to = (r * STREAMS + s) * HIDDEN + c;
    *reinterpret_cast<device vec<T, 4>*>(out + to) =
        vec<T, 4>(fma(float4(row), float4(float(inject[r * STREAMS + s])), float4(*reinterpret_cast<device const vec<T, 4>*>(hyper + to))));
  }
}
