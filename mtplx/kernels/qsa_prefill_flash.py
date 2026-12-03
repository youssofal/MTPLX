"""TensorOps block-sparse attention for Qwen4Exp QSA prefill.

This is the attention consumer for the indexer's per-query ``block_ids`` and
``block_valid`` outputs.  It reads the full K/V cache backing arrays in place,
streams only the selected complete four-token blocks, and then includes the
query row's zero-to-three-token visible causal tail.  It never constructs a
dense ``[S, T]`` mask and never gathers a per-row K/V tensor.

The production geometry has an especially useful reuse axis: all twelve query
heads in one GQA group share both a KV head and the indexer's selection.  One
simdgroup therefore owns ``(query row, KV head)`` and treats those heads as the
live rows of a padded M=16 matrix.  Metal 4 MPP ``matmul2d`` computes QK for
all twelve heads over one N=32 token tile, sixteen head dims a step, and a
second ``matmul2d`` with an untransposed right operand computes PV.  Scores,
online-softmax statistics, and the output accumulator remain fp32.  A final
padded tile handles the row's zero-to-three-token causal tail.

Two sources compute that, bit for bit the same (2026-09-18: every output
element equal over fourteen cases, contexts 2,060 to 131,072, both dtypes,
validity holes, ids past the visible blocks, strided views):

* ``_SOURCE`` (default, "direct"): every lane loads its K and V fragment
  elements straight from the cache at the selected token's address, the way
  MLX's own dense tensor-unit attention loads its tiles.  V is read in its
  natural ``[token, dim]`` layout, the query fragments are read once per
  threadgroup instead of once per tile, and there is no threadgroup memory
  and no barrier.  Kernel alone on an M5 Max, 4,096 rows at 65,536 tokens:
  about 7 microseconds per row against 19.6 for the staged source.
* ``_STAGED_SOURCE`` (``MTPLX_QSA_PREFILL_FLASH_KERNEL=staged``): the source
  that shipped through 2.11.3.  Each selected tile is copied into one 16 KiB
  threadgroup allocation, multiplied, then overwritten with V-transpose for
  PV, with three simdgroup barriers a tile.  Kept as the rollback and as the
  reference the parity test compares against.

A third source, ``_SPLIT_SOURCE``, serves by default since 2026-11-11.  It is
the same attention in another order of arithmetic (class C against the two
above, which stay as its reference and its fallback):

* a threadgroup is still one ``(query row, KV head)``, now of two simdgroups,
  each owning one half of the head dimension: half the live output state a
  thread (64 float accumulators, resident in four destination tensors for the
  whole row and rescaled only when a row maximum moved), the two halves'
  partial scores summed through 4 KiB of threadgroup memory;
* products of 32 head dims (QK) and of 16 tokens in two pieces (PV) instead of
  16 and 16: half the product launches a tile;
* every K, V and Q fragment arrives as 8-byte vector loads at 32-bit element
  offsets from one 64-bit base a lane (the direct source loads element by
  element with 64-bit index arithmetic, and that, not the products, is where
  its time goes);
* a probability enters PV as two half-precision pieces whose sum is the float
  value, where the direct source casts it to the K/V dtype once (8 bits of
  mantissa in bf16), so this source is the closer one to a float64 reference.

Kernel alone on an M5 Max, MLX 0.32.2, interleaved with the direct source in
one process (``split-speed-2.jsonl``, 2026-11-11): 2.8 to 3.5 microseconds a
row against 6.1 to 7.7 when neighbouring rows select mostly the same blocks,
4.1 to 6.0 against 8.6 to 10.6 when every row selects at random, contexts
8,192 to 131,072; 0.26% RMS and 0.4% largest difference from the direct
source.  Its first call per dtype is checked against the direct source over
the call's own first rows; a failed check, a kernel that does not build and a
call from inside a compiled step's trace before any check are served by the
direct source and counted (:func:`stats`, demotion
``qsa_prefill_split_check_failed``).  ``MTPLX_QSA_PREFILL_FLASH_KERNEL`` names
``direct`` or ``staged`` to serve one of the older sources instead.

The vector loads need every row to start a multiple of four elements from the
array's first element and the array's first element on an 8-byte address; the
cache backings and a freshly computed Q are whole allocations, which is what
the Attention call passes.  A non-unit feature stride takes element loads.

The entry point deliberately has no fallback.  It covers only B=1, Hq=24,
Hkv=2, D=256, four-token blocks, K=512, fp16/bfloat16 inputs, a host-static
prefill suffix, and a context that has crossed the dense/sparse boundary.
Callers must ask :func:`qsa_prefill_flash_supported` before routing here; a
direct unsupported call raises instead of silently changing the attention
algorithm or allocating a dense fallback.
"""

from __future__ import annotations

import math
import operator
import os
import sys
from functools import lru_cache

import mlx.core as mx

from mtplx.kernels.qsa_indexer_select import qsa_indexer_select_nax_available

_BATCH = 1
_Q_HEADS = 24
_KV_HEADS = 2
_GQA = 12
_HEAD_DIM = 256
_MAX_CONTEXT = 1_048_576
_COMPRESS_RATIO = 4
_TOP_K_BLOCKS = 512
_M_ROWS = 16
_TILE_BLOCKS = 8
_TOKENS_PER_TILE = _TILE_BLOCKS * _COMPRESS_RATIO
_SIMD_WIDTH = 32
_THREADS = _SIMD_WIDTH
_EXPECTED_SCALE = 0.0625  # 1 / sqrt(256), exactly representable
_SUPPORTED_DTYPES = (mx.float16, mx.bfloat16)

__all__ = ["qsa_prefill_flash", "qsa_prefill_flash_supported"]


_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr short QSA_ELEMS_PER_FRAG = 8;
constant constexpr short QSA_ELEM_COLS = 4;
constant constexpr short QSA_ELEM_ROWS_JUMP = 8;

// NAX fragment lane -> (column, row) mapping used by sdpa_nax_tile.py and the
// proven M5/G17G MetalPerformancePrimitives 16x32x16 descriptor.
inline short2 qsa_nax_coord(ushort lane) {
    short quad = short(lane >> 2);
    short row = ((quad & 4) | ((short(lane) >> 1) & 3));
    short col = ((quad & 2) | (short(lane) & 1)) * 4;
    return short2{col, row};
}
"""


_STAGED_SOURCE = r"""
    constexpr int M_ROWS = 16;
    constexpr int TOKENS_PER_TILE = 32;
    constexpr int TILE_BLOCKS = TOKENS_PER_TILE / BLOCK_TOKENS;
    constexpr int MAX_SELECTED_TILES =
        (TOP_K_BLOCKS + TILE_BLOCKS - 1) / TILE_BLOCKS;
    constexpr int D_FRAGS = HEAD_DIM / 16;
    constexpr int OUT_GROUPS = HEAD_DIM / 32;

    // MLX Steel's wide-load idiom: a byte aggregate aligned only to one T.
    // Unlike vec<T,4>, this remains defined for unit-stride views whose base
    // begins at an odd fp16/bf16 element offset.
    struct alignas(sizeof(T)) QSAReadVector8 {
        uchar bytes[sizeof(T) * 8];
    };

    const ushort lane = ushort(thread_index_in_simdgroup);
    const int work = int(threadgroup_position_in_grid.x);
    const int row = work / KV_HEADS;
    const int kv_head = work - row * KV_HEADS;
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos = pos_start + row;
    const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
    const int tail_start = complete_blocks * BLOCK_TOKENS;
    const int tail_count = query_pos + 1 - tail_start;
    // Find the highest selection slot that can actually contribute.  The
    // production selector emits a chronological valid prefix, but deriving
    // this from the slots themselves preserves the public kernel's existing
    // semantics for arbitrary validity holes as well.  Encoding slot+1 lets
    // zero mean "no selected tile" in the simd-wide max reduction.
    uint local_active_slots = 0u;
    for (uint block_slot = uint(lane);
         block_slot < uint(TOP_K_BLOCKS);
         block_slot += 32u) {
        const size_t id_at = size_t(row) * block_ids_strides[0] +
            size_t(block_slot) * block_ids_strides[1];
        const size_t valid_at = size_t(row) * block_valid_strides[0] +
            size_t(block_slot) * block_valid_strides[1];
        const int block_id = int(block_ids[id_at]);
        if (bool(block_valid[valid_at]) &&
            block_id >= 0 && block_id < complete_blocks) {
            local_active_slots = metal::max(local_active_slots, block_slot + 1u);
        }
    }
    const uint active_blocks = simd_max(local_active_slots);
    const int active_selected_tiles =
        (int(active_blocks) + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int active_tiles = active_selected_tiles + (tail_count > 0 ? 1 : 0);
    const short2 sc = qsa_nax_coord(lane);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
    auto ct_a = mm.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = mm.get_right_input_cooperative_tensor<T, T, float>();
    // macOS 27 MPP SDK gates get_destination_cooperative_tensor on
    // __is_tensor_type_v / __is_cooperative_tensor_type_v, which an
    // address-space-qualified decltype (thread ...) fails (issue #404).
    // Strip the qualifier, matching mlx's own steel/gemm/nax.h pattern.
    auto ct_c = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    // Exactly 32 * 256 * sizeof(T) == 16 KiB. The allocation first holds K
    // row-major and is then overwritten with V-transpose for the PV multiply.
    threadgroup T tg_tile[TOKENS_PER_TILE * HEAD_DIM];

    // Each lane carries two padded M rows. Four lanes share a logical row;
    // xor(1),xor(8) reduce the four score fragments for that row.
    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    float out_frag[OUT_GROUPS][2][QSA_ELEMS_PER_FRAG];
    for (int group = 0; group < OUT_GROUPS; ++group) {
        for (short row_part = 0; row_part < 2; ++row_part) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][row_part][elem] = 0.0f;
            }
        }
    }

    for (int tile_index = 0; tile_index < active_tiles; ++tile_index) {
        const bool tail_tile =
            tail_count > 0 && tile_index == active_selected_tiles;
        const int block_base = tile_index * TILE_BLOCKS;

        // Gather K into tg_tile[token,dim]. Metadata is deliberately recomputed
        // by the one simdgroup so the kernel owns only one 16 KiB TG allocation.
        for (int token_slot = 0; token_slot < TOKENS_PER_TILE; ++token_slot) {
            int token = 0;
            bool token_valid = false;
            if (tail_tile) {
                token = tail_start + token_slot;
                token_valid = token_slot < tail_count && token < total_tokens;
            } else {
                const int local_block = token_slot / BLOCK_TOKENS;
                const int within = token_slot - local_block * BLOCK_TOKENS;
                const int block_slot = block_base + local_block;
                if (block_slot < TOP_K_BLOCKS) {
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    token_valid = bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks;
                    token = token_valid ? block_id * BLOCK_TOKENS + within : 0;
                }
            }
            if (k_strides[3] == 1 && (HEAD_DIM % 256) == 0) {
                // Each lane exposes one compiler-visible 16-byte copy per
                // 256-wide stripe.
                for (int dim0 = int(lane) * 8; dim0 < HEAD_DIM; dim0 += 256) {
                    const int destination = token_slot * HEAD_DIM + dim0;
                    if (token_valid) {
                        const size_t k_at = size_t(kv_head) * k_strides[1] +
                            size_t(token) * k_strides[2] + size_t(dim0);
                        *reinterpret_cast<threadgroup QSAReadVector8*>(
                            &tg_tile[destination]) =
                            *reinterpret_cast<const device QSAReadVector8*>(&k[k_at]);
                    } else {
                        for (short elem = 0; elem < 8; ++elem) {
                            tg_tile[destination + int(elem)] = T(0);
                        }
                    }
                }
            } else {
                // Fail-correct for non-256-multiple head dims or strided views.
                for (int dim = int(lane); dim < HEAD_DIM; dim += 32) {
                    const size_t k_at = size_t(kv_head) * k_strides[1] +
                        size_t(token) * k_strides[2] +
                        size_t(dim) * k_strides[3];
                    tg_tile[token_slot * HEAD_DIM + dim] =
                        token_valid ? k[k_at] : T(0);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // QK: padded [16,256] x gathered [32,256]^T -> [16,32].
        for (short elem = 0; elem < 2 * QSA_ELEMS_PER_FRAG; ++elem) {
            ct_c[elem] = 0.0f;
        }
        for (int frag = 0; frag < D_FRAGS; ++frag) {
            for (short row_part = 0; row_part < 2; ++row_part) {
                const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
                if (m_row < GQA) {
                    const int q_head = kv_head * GQA + m_row;
                    const size_t q_base = size_t(q_head) * q_strides[1] +
                        size_t(row) * q_strides[2] +
                        size_t(frag * 16 + int(sc.x)) * q_strides[3];
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_a[row_part * QSA_ELEM_COLS + col] =
                            q[q_base + size_t(col) * q_strides[3]];
                    }
                } else {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_a[row_part * QSA_ELEM_COLS + col] = T(0);
                    }
                }
            }
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short row_half = 0; row_half < 2; ++row_half) {
                    const int token_slot = int(n_half) * 16 + int(sc.y) +
                        int(row_half) * QSA_ELEM_ROWS_JUMP;
                    const int tile_base = token_slot * HEAD_DIM +
                        frag * 16 + int(sc.x);
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_b[n_half * QSA_ELEMS_PER_FRAG +
                             row_half * QSA_ELEM_COLS + col] =
                            tg_tile[tile_base + int(col)];
                    }
                }
            }
            mm.run(ct_a, ct_b, ct_c);
        }

        // Mask, scale, and exponentiate the score fragment in registers.
        float probabilities[2][QSA_ELEMS_PER_FRAG];
        float correction[2];
        for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            const bool live_row = m_row < GQA;
            float tile_max = -1.0e38f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int token_slot = int(n_half) * 16 + int(sc.x) + int(col);
                    bool token_valid = false;
                    if (tail_tile) {
                        const int token = tail_start + token_slot;
                        token_valid = token_slot < tail_count && token < total_tokens;
                    } else {
                        const int local_block = token_slot / BLOCK_TOKENS;
                        const int block_slot = block_base + local_block;
                        if (block_slot < TOP_K_BLOCKS) {
                            const size_t id_at = size_t(row) * block_ids_strides[0] +
                                size_t(block_slot) * block_ids_strides[1];
                            const size_t valid_at = size_t(row) * block_valid_strides[0] +
                                size_t(block_slot) * block_valid_strides[1];
                            const int block_id = int(block_ids[id_at]);
                            token_valid = bool(block_valid[valid_at]) &&
                                block_id >= 0 && block_id < complete_blocks;
                        }
                    }
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = live_row && token_valid
                        ? ct_c[n_half * QSA_ELEMS_PER_FRAG + at] * scale[0]
                        : -1.0e38f;
                    probabilities[n_half][at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            correction[row_part] = metal::exp(row_max[row_part] - new_max);
            float tile_sum = 0.0f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = probabilities[n_half][at];
                    const float probability = score > -1.0e37f
                        ? metal::exp(score - new_max)
                        : 0.0f;
                    probabilities[n_half][at] = probability;
                    tile_sum += probability;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = row_sum[row_part] * correction[row_part] + tile_sum;
        }

        for (short row_part = 0; row_part < 2; ++row_part) {
            const float factor = correction[row_part];
            for (int group = 0; group < OUT_GROUPS; ++group) {
                for (short dim_half = 0; dim_half < 2; ++dim_half) {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        out_frag[group][dim_half]
                                [row_part * QSA_ELEM_COLS + col] *= factor;
                    }
                }
            }
        }

        // QK is finished: overwrite the same 16 KiB with V^T[dim,token].
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int token_slot = 0; token_slot < TOKENS_PER_TILE; ++token_slot) {
            int token = 0;
            bool token_valid = false;
            if (tail_tile) {
                token = tail_start + token_slot;
                token_valid = token_slot < tail_count && token < total_tokens;
            } else {
                const int local_block = token_slot / BLOCK_TOKENS;
                const int within = token_slot - local_block * BLOCK_TOKENS;
                const int block_slot = block_base + local_block;
                if (block_slot < TOP_K_BLOCKS) {
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    token_valid = bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks;
                    token = token_valid ? block_id * BLOCK_TOKENS + within : 0;
                }
            }
            if (v_strides[3] == 1 && (HEAD_DIM % 256) == 0) {
                for (int dim0 = int(lane) * 8; dim0 < HEAD_DIM; dim0 += 256) {
                    thread T v_lane[8];
                    if (token_valid) {
                        const size_t v_at = size_t(kv_head) * v_strides[1] +
                            size_t(token) * v_strides[2] + size_t(dim0);
                        *reinterpret_cast<thread QSAReadVector8*>(&v_lane[0]) =
                            *reinterpret_cast<const device QSAReadVector8*>(&v[v_at]);
                    } else {
                        for (short elem = 0; elem < 8; ++elem) {
                            v_lane[elem] = T(0);
                        }
                    }
                    for (short elem = 0; elem < 8; ++elem) {
                        tg_tile[(dim0 + int(elem)) * TOKENS_PER_TILE + token_slot] =
                            v_lane[elem];
                    }
                }
            } else {
                for (int dim = int(lane); dim < HEAD_DIM; dim += 32) {
                    const size_t v_at = size_t(kv_head) * v_strides[1] +
                        size_t(token) * v_strides[2] +
                        size_t(dim) * v_strides[3];
                    tg_tile[dim * TOKENS_PER_TILE + token_slot] =
                        token_valid ? v[v_at] : T(0);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // PV: [16,32] x [256,32]^T -> [16,256]. MPP consumes probabilities
        // in T, while accumulation and all persistent online state remain fp32.
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                ct_c[elem] = out_frag[group][0][elem];
                ct_c[QSA_ELEMS_PER_FRAG + elem] = out_frag[group][1][elem];
            }
            for (short token_half = 0; token_half < 2; ++token_half) {
                for (short row_part = 0; row_part < 2; ++row_part) {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_a[row_part * QSA_ELEM_COLS + col] = T(
                            probabilities[token_half][row_part * QSA_ELEM_COLS + col]);
                    }
                }
                for (short dim_half = 0; dim_half < 2; ++dim_half) {
                    for (short row_half = 0; row_half < 2; ++row_half) {
                        const int dim = group * 32 + int(dim_half) * 16 +
                            int(sc.y) + int(row_half) * QSA_ELEM_ROWS_JUMP;
                        const int tile_base = dim * TOKENS_PER_TILE +
                            int(token_half) * 16 + int(sc.x);
                        for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                            ct_b[dim_half * QSA_ELEMS_PER_FRAG +
                                 row_half * QSA_ELEM_COLS + col] =
                                tg_tile[tile_base + int(col)];
                        }
                    }
                }
                mm.run(ct_a, ct_b, ct_c);
            }
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][0][elem] = ct_c[elem];
                out_frag[group][1][elem] = ct_c[QSA_ELEMS_PER_FRAG + elem];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and store the twelve live rows into contiguous [1,24,S,256].
    for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        if (m_row >= GQA) continue;
        const int q_head = kv_head * GQA + m_row;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head) * size_t(params[2]) + size_t(row)) * HEAD_DIM;
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short dim_half = 0; dim_half < 2; ++dim_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int dim = group * 32 + int(dim_half) * 16 +
                        int(sc.x) + int(col);
                    out[out_base + size_t(dim)] = T(
                        out_frag[group][dim_half][row_part * QSA_ELEM_COLS + col] *
                        inv_sum);
                }
            }
        }
    }
"""


_SOURCE = r"""
    constexpr int TOKENS_PER_TILE = 32;
    constexpr int TILE_BLOCKS = TOKENS_PER_TILE / BLOCK_TOKENS;
    constexpr int D_FRAGS = HEAD_DIM / 16;
    constexpr int OUT_GROUPS = HEAD_DIM / 32;

    const ushort lane = ushort(thread_index_in_simdgroup);
    const int work = int(threadgroup_position_in_grid.x);
    const int row = work / KV_HEADS;
    const int kv_head = work - row * KV_HEADS;
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos = pos_start + row;
    const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
    const int tail_start = complete_blocks * BLOCK_TOKENS;
    const int tail_count = query_pos + 1 - tail_start;

    uint local_active_slots = 0u;
    for (uint block_slot = uint(lane);
         block_slot < uint(TOP_K_BLOCKS);
         block_slot += 32u) {
        const size_t id_at = size_t(row) * block_ids_strides[0] +
            size_t(block_slot) * block_ids_strides[1];
        const size_t valid_at = size_t(row) * block_valid_strides[0] +
            size_t(block_slot) * block_valid_strides[1];
        const int block_id = int(block_ids[id_at]);
        if (bool(block_valid[valid_at]) &&
            block_id >= 0 && block_id < complete_blocks) {
            local_active_slots = metal::max(local_active_slots, block_slot + 1u);
        }
    }
    const uint active_blocks = simd_max(local_active_slots);
    const int active_selected_tiles =
        (int(active_blocks) + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int active_tiles = active_selected_tiles + (tail_count > 0 ? 1 : 0);
    const short2 sc = qsa_nax_coord(lane);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<T, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<T, T, float>();
    auto pv_c = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();

    // This lane's query fragments, read once: heads {sc.y, sc.y + 8} of the
    // KV group (rows 12..15 of the padded M=16 matrix are zero), dims
    // frag * 16 + sc.x .. + 3.
    T q_frag[D_FRAGS][QSA_ELEMS_PER_FRAG];
    for (int frag = 0; frag < D_FRAGS; ++frag) {
        for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            if (m_row < GQA) {
                const int q_head = kv_head * GQA + m_row;
                const size_t q_base = size_t(q_head) * q_strides[1] +
                    size_t(row) * q_strides[2] +
                    size_t(frag * 16 + int(sc.x)) * q_strides[3];
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    q_frag[frag][row_part * QSA_ELEM_COLS + col] =
                        q[q_base + size_t(col) * q_strides[3]];
                }
            } else {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    q_frag[frag][row_part * QSA_ELEM_COLS + col] = T(0);
                }
            }
        }
    }

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    float out_frag[OUT_GROUPS][2][QSA_ELEMS_PER_FRAG];
    for (int group = 0; group < OUT_GROUPS; ++group) {
        for (short part = 0; part < 2; ++part) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][part][elem] = 0.0f;
            }
        }
    }

    const bool unit_stride = q_strides[3] == 1 && k_strides[3] == 1 &&
        v_strides[3] == 1;
    const size_t k_head_base = size_t(kv_head) * k_strides[1];
    const size_t v_head_base = size_t(kv_head) * v_strides[1];

    for (int tile_index = 0; tile_index < active_tiles; ++tile_index) {
        const bool tail_tile =
            tail_count > 0 && tile_index == active_selected_tiles;
        const int block_base = tile_index * TILE_BLOCKS;

        // First token of each of the tile's blocks, or -1.
        int block_token[TILE_BLOCKS];
        for (int local_block = 0; local_block < TILE_BLOCKS; ++local_block) {
            if (tail_tile) {
                block_token[local_block] = -1;
            } else {
                const int block_slot = block_base + local_block;
                if (block_slot < TOP_K_BLOCKS) {
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    const bool ok = bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks;
                    block_token[local_block] = ok ? block_id * BLOCK_TOKENS : -1;
                } else {
                    block_token[local_block] = -1;
                }
            }
        }

        // The four token rows this lane feeds to both multiplies:
        // slots n_half * 16 + sc.y + row_half * 8.
        int lane_token[4];
        for (short n_half = 0; n_half < 2; ++n_half) {
            for (short row_half = 0; row_half < 2; ++row_half) {
                const int token_slot = int(n_half) * 16 + int(sc.y) +
                    int(row_half) * QSA_ELEM_ROWS_JUMP;
                int token = -1;
                if (tail_tile) {
                    const int t = tail_start + token_slot;
                    token = (token_slot < tail_count && t < total_tokens) ? t : -1;
                } else {
                    const int first = block_token[token_slot / BLOCK_TOKENS];
                    token = first >= 0 ? first + (token_slot % BLOCK_TOKENS) : -1;
                }
                lane_token[n_half * 2 + row_half] = token;
            }
        }

        // QK: padded [16,256] x selected [32,256]^T -> [16,32], 16 dims a step.
        for (short elem = 0; elem < 2 * QSA_ELEMS_PER_FRAG; ++elem) {
            qk_c[elem] = 0.0f;
        }
        for (int frag = 0; frag < D_FRAGS; ++frag) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                qk_a[elem] = q_frag[frag][elem];
            }
            const size_t dim_at = size_t(frag * 16 + int(sc.x));
            for (short part = 0; part < 4; ++part) {
                const int token = lane_token[part];
                if (token >= 0) {
                    const size_t k_at = k_head_base +
                        size_t(token) * k_strides[2] + dim_at * k_strides[3];
                    if (unit_stride) {
                        for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                            qk_b[part * QSA_ELEM_COLS + col] = k[k_at + size_t(col)];
                        }
                    } else {
                        for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                            qk_b[part * QSA_ELEM_COLS + col] =
                                k[k_at + size_t(col) * k_strides[3]];
                        }
                    }
                } else {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        qk_b[part * QSA_ELEM_COLS + col] = T(0);
                    }
                }
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        // Mask, scale and exponentiate this lane's score fragment.
        // Resolve validity per column so any BLOCK_TOKENS dividing 32
        // (including compress_ratio=2 where 4 adjacent columns span 2 blocks)
        // masks every token slot accurately.
        float probabilities[2][QSA_ELEMS_PER_FRAG];
        float correction[2];
        for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            const bool live_row = m_row < GQA;
            float tile_max = -1.0e38f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int token_slot = int(n_half) * 16 + int(sc.x) + int(col);
                    bool token_valid = false;
                    if (tail_tile) {
                        token_valid = token_slot < tail_count &&
                            tail_start + token_slot < total_tokens;
                    } else {
                        token_valid = block_token[token_slot / BLOCK_TOKENS] >= 0;
                    }
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = live_row && token_valid
                        ? qk_c[n_half * QSA_ELEMS_PER_FRAG + at] * scale[0]
                        : -1.0e38f;
                    probabilities[n_half][at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            correction[row_part] = metal::exp(row_max[row_part] - new_max);
            float tile_sum = 0.0f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = probabilities[n_half][at];
                    const float probability = score > -1.0e37f
                        ? metal::exp(score - new_max)
                        : 0.0f;
                    probabilities[n_half][at] = probability;
                    tile_sum += probability;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = row_sum[row_part] * correction[row_part] + tile_sum;
        }

        // PV: [16 heads,16 tokens] x [16 tokens,32 dims] -> [16 heads,32 dims],
        // V in its natural layout. The rescale of the running output rides
        // in the load of the destination.
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short row_part = 0; row_part < 2; ++row_part) {
                const float factor = correction[row_part];
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = row_part * QSA_ELEM_COLS + col;
                    pv_c[at] = out_frag[group][0][at] * factor;
                    pv_c[QSA_ELEMS_PER_FRAG + at] = out_frag[group][1][at] * factor;
                }
            }
            for (short token_half = 0; token_half < 2; ++token_half) {
                for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                    pv_a[elem] = T(probabilities[token_half][elem]);
                }
                for (short dim_half = 0; dim_half < 2; ++dim_half) {
                    const size_t dim_at = size_t(
                        group * 32 + int(dim_half) * 16 + int(sc.x));
                    for (short row_half = 0; row_half < 2; ++row_half) {
                        const int token = lane_token[token_half * 2 + row_half];
                        const short at = dim_half * QSA_ELEMS_PER_FRAG +
                            row_half * QSA_ELEM_COLS;
                        if (token >= 0) {
                            const size_t v_at = v_head_base +
                                size_t(token) * v_strides[2] + dim_at * v_strides[3];
                            if (unit_stride) {
                                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                                    pv_b[at + col] = v[v_at + size_t(col)];
                                }
                            } else {
                                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                                    pv_b[at + col] = v[v_at + size_t(col) * v_strides[3]];
                                }
                            }
                        } else {
                            for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                                pv_b[at + col] = T(0);
                            }
                        }
                    }
                }
                mm_pv.run(pv_a, pv_b, pv_c);
            }
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][0][elem] = pv_c[elem];
                out_frag[group][1][elem] = pv_c[QSA_ELEMS_PER_FRAG + elem];
            }
        }
    }

    for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        if (m_row >= GQA) continue;
        const int q_head = kv_head * GQA + m_row;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head) * size_t(params[2]) + size_t(row)) * HEAD_DIM;
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short dim_half = 0; dim_half < 2; ++dim_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int dim = group * 32 + int(dim_half) * 16 +
                        int(sc.x) + int(col);
                    out[out_base + size_t(dim)] = T(
                        out_frag[group][dim_half][row_part * QSA_ELEM_COLS + col] *
                        inv_sum);
                }
            }
        }
    }
"""


# Third source: the head-dimension split.  Class C against the two above (see
# the module docstring's last section).
_SPLIT_THREADS = 2 * _SIMD_WIDTH

_SPLIT_HEADER = _HEADER + """
// Full unrolling keeps every small tile array in registers.
#define QSA_UNROLL _Pragma("clang loop unroll(full)")

// Eight contiguous elements of a row as two 8-byte loads when the row is unit
// stride (every address this kernel forms is a multiple of four elements from
// the array's first element), element by element through the stride otherwise.
template <typename E>
struct QSASplitWide8 {
    vec<E, 8> e;
};

template <typename E>
inline QSASplitWide8<E> qsa_split_load8(const device E* lane_base, uint at,
                                        uint stride) {
    QSASplitWide8<E> loaded;
    if (stride == 1u) {
        const vec<E, 4> low =
            *reinterpret_cast<const device vec<E, 4>*>(lane_base + at);
        const vec<E, 4> high =
            *reinterpret_cast<const device vec<E, 4>*>(lane_base + at + 4u);
        QSA_UNROLL for (short elem = 0; elem < 4; ++elem) {
            loaded.e[elem] = low[elem];
            loaded.e[4 + elem] = high[elem];
        }
        return loaded;
    }
    QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
        loaded.e[elem] = lane_base[at + uint(elem) * stride];
    }
    return loaded;
}

// One group of 32 output dims: O[16 heads, 32 dims] += P[16, 32 tokens] V[32, 32],
// one product per 16 tokens.  A probability enters as two half-precision
// pieces whose sum is the float value, so the product sees it to about 22
// bits where a single bf16 cast keeps 8.
#define QSA_SPLIT_PV_GROUP(GROUP, DEST)                                        \\
    {                                                                          \\
        const uint group_at = uint((GROUP) * 32) * v_step;                     \\
        const QSASplitWide8<T> v_0 =                                           \\
            qsa_split_load8(v_lane, v_at[0] + group_at, v_step);               \\
        const QSASplitWide8<T> v_1 =                                           \\
            qsa_split_load8(v_lane, v_at[1] + group_at, v_step);               \\
        const QSASplitWide8<T> v_2 =                                           \\
            qsa_split_load8(v_lane, v_at[2] + group_at, v_step);               \\
        const QSASplitWide8<T> v_3 =                                           \\
            qsa_split_load8(v_lane, v_at[3] + group_at, v_step);               \\
        QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                    \\
            const short at = (elem >> 2) * 8 + (elem & 3);                     \\
            pv_b[at] = v_0.e[elem];                                            \\
            pv_b[at + 4] = v_1.e[elem];                                        \\
            pv_b[16 + at] = v_0.e[elem];                                       \\
            pv_b[16 + at + 4] = v_1.e[elem];                                   \\
            pv_a[elem] = p_high[elem];                                         \\
            pv_a[8 + elem] = p_low[elem];                                      \\
        }                                                                      \\
        mm_pv.run(pv_a, pv_b, DEST);                                           \\
        QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                    \\
            const short at = (elem >> 2) * 8 + (elem & 3);                     \\
            pv_b[at] = v_2.e[elem];                                            \\
            pv_b[at + 4] = v_3.e[elem];                                        \\
            pv_b[16 + at] = v_2.e[elem];                                       \\
            pv_b[16 + at + 4] = v_3.e[elem];                                   \\
            pv_a[elem] = p_high[8 + elem];                                     \\
            pv_a[8 + elem] = p_low[8 + elem];                                  \\
        }                                                                      \\
        mm_pv.run(pv_a, pv_b, DEST);                                           \\
    }

#define QSA_SPLIT_RESCALE(DEST)                                                \\
    QSA_UNROLL for (short col = 0; col < 4; ++col) {                           \\
        DEST[col] *= correction[0];                                            \\
        DEST[4 + col] *= correction[1];                                        \\
        DEST[8 + col] *= correction[0];                                        \\
        DEST[12 + col] *= correction[1];                                       \\
    }

#define QSA_SPLIT_STORE(GROUP, DEST)                                           \\
    QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                        \\
        out[out_base + size_t((GROUP) * 32 + 2 * int(sc.x) + int(elem))] =     \\
            T(DEST[(elem >> 2) * 8 + row_part * 4 + (elem & 3)] * inv_sum);    \\
    }
"""


_SPLIT_SOURCE = r"""
    constexpr int HEAD_DIM = 256;
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int KV_HEADS = 2;
    constexpr int GQA = 12;
    constexpr int BLOCK_TOKENS = 4;
    constexpr int TOP_K_BLOCKS = 512;
    constexpr int TILE_BLOCKS = 8;
    constexpr int QK_STEPS = HALF_DIM / 32;
    constexpr int LANES = 32;
    constexpr int EXCHANGE = LANES * 16;      // one partial score tile, floats

    // A threadgroup is one (query row, KV head) and two simdgroups; each
    // simdgroup owns one half of the head dimension.
    const uint thread_at = thread_position_in_threadgroup.x;
    const int dim_half_owned = int(thread_at >> 5);
    const ushort lane = ushort(thread_at & 31u);
    const int half_base = dim_half_owned * HALF_DIM;
    const int work = int(threadgroup_position_in_grid.x);
    const int row = work / KV_HEADS;
    const int kv_head = work - row * KV_HEADS;
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos = pos_start + row;
    const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
    const int tail_start = complete_blocks * BLOCK_TOKENS;
    const int tail_count = metal::min(query_pos + 1, total_tokens) - tail_start;

    // The highest selection slot that can contribute (slot + 1, so zero means
    // none); validity holes below it are resolved per tile.
    uint local_active_slots = 0u;
    for (uint block_slot = uint(lane);
         block_slot < uint(TOP_K_BLOCKS);
         block_slot += 32u) {
        const size_t id_at = size_t(row) * block_ids_strides[0] +
            size_t(block_slot) * block_ids_strides[1];
        const size_t valid_at = size_t(row) * block_valid_strides[0] +
            size_t(block_slot) * block_valid_strides[1];
        const int block_id = int(block_ids[id_at]);
        if (bool(block_valid[valid_at]) &&
            block_id >= 0 && block_id < complete_blocks) {
            local_active_slots = metal::max(local_active_slots, block_slot + 1u);
        }
    }
    const uint active_blocks = simd_max(local_active_slots);
    const int active_selected_tiles =
        (int(active_blocks) + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int active_tiles = active_selected_tiles + (tail_count > 0 ? 1 : 0);
    const short2 sc = qsa_nax_coord(lane);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<PT, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<PT, T, float>();
    // The output over this half of the head dimension stays in four
    // destination tensors, 32 dims each, for the whole row.
    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_2 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_3 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
        out_0[elem] = 0.0f;
        out_1[elem] = 0.0f;
        out_2[elem] = 0.0f;
        out_3[elem] = 0.0f;
    }

    // Addresses: one 64-bit base per lane, 32-bit element offsets from it
    // (a head of the largest context is 2^28 elements).
    const uint q_step = uint(q_strides[3]);
    const uint k_step = uint(k_strides[3]);
    const uint v_step = uint(v_strides[3]);
    const uint k_row = uint(k_strides[2]);
    const uint v_row = uint(v_strides[2]);
    const int lane_dim = half_base + 2 * int(sc.x);
    const device T* k_lane = k + (size_t(kv_head) * size_t(k_strides[1]) +
        size_t(lane_dim) * size_t(k_strides[3]));
    const device T* v_lane = v + (size_t(kv_head) * size_t(v_strides[1]) +
        size_t(lane_dim) * size_t(v_strides[3]));

    // Head dims are taken in another order inside each group of 32: this lane
    // reads the eight contiguous dims 2 * sc.x .. + 7 of the group and feeds
    // the first four to one 16-dim fragment and the last four to the next.  Q
    // and K share the order, so a score is the same sum in another order; V
    // shares it with the output, which the store undoes.
    T q_frag[QK_STEPS][16];
    QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            QSASplitWide8<T> loaded;
            if (m_row < GQA) {
                const int q_head = kv_head * GQA + m_row;
                const device T* q_lane = q + (size_t(q_head) * size_t(q_strides[1]) +
                    size_t(row) * size_t(q_strides[2]) +
                    size_t(lane_dim) * size_t(q_strides[3]));
                loaded = qsa_split_load8(q_lane, uint(step * 32) * q_step, q_step);
            } else {
                QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    loaded.e[elem] = T(0);
                }
            }
            QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
                q_frag[step][(elem >> 2) * 8 + row_part * 4 + (elem & 3)] =
                    loaded.e[elem];
            }
        }
    }

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    const float score_scale = scale[0];
    // 4 KiB a threadgroup: measured, the kernel slows as this grows.
    threadgroup float exchange[2 * EXCHANGE];

    for (int tile_index = 0; tile_index < active_tiles; ++tile_index) {
        const bool tail_tile =
            tail_count > 0 && tile_index == active_selected_tiles;
        const int block_base = tile_index * TILE_BLOCKS;

        // The four token rows this lane feeds to both products (slots
        // n_half * 16 + sc.y + row_half * 8) and how many tokens of this
        // lane's two score column blocks (block n_half * 4 + sc.x / 4 of the
        // tile) are visible.  A token that is not visible reads token 0: its
        // score is masked and its probability is an exact zero.
        int lane_token[4];
        int visible[2];
        QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
            const int column_block = int(n_half) * 4 + (int(sc.x) >> 2);
            if (tail_tile) {
                visible[n_half] = column_block == 0 ? tail_count : 0;
            } else {
                const int block_slot = block_base + column_block;
                const size_t id_at = size_t(row) * block_ids_strides[0] +
                    size_t(block_slot) * block_ids_strides[1];
                const size_t valid_at = size_t(row) * block_valid_strides[0] +
                    size_t(block_slot) * block_valid_strides[1];
                const int block_id = int(block_ids[id_at]);
                visible[n_half] = (bool(block_valid[valid_at]) &&
                    block_id >= 0 && block_id < complete_blocks) ? 4 : 0;
            }
            QSA_UNROLL for (short row_half = 0; row_half < 2; ++row_half) {
                const int token_slot = int(n_half) * 16 + int(sc.y) +
                    int(row_half) * QSA_ELEM_ROWS_JUMP;
                int token = 0;
                if (tail_tile) {
                    if (token_slot < tail_count) {
                        token = tail_start + token_slot;
                    }
                } else {
                    const int block_slot = block_base + token_slot / BLOCK_TOKENS;
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    if (bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks) {
                        token = block_id * BLOCK_TOKENS + (token_slot % BLOCK_TOKENS);
                    }
                }
                lane_token[n_half * 2 + row_half] = token;
            }
        }
        uint k_at[4];
        uint v_at[4];
        QSA_UNROLL for (short part = 0; part < 4; ++part) {
            k_at[part] = uint(lane_token[part]) * k_row;
            v_at[part] = uint(lane_token[part]) * v_row;
        }

        // QK over this half: padded [16, 128] x selected [32, 128]^T, 32 dims
        // a product.
        QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
            qk_c[elem] = 0.0f;
        }
        QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                qk_a[elem] = q_frag[step][elem];
            }
            QSA_UNROLL for (short part = 0; part < 4; ++part) {
                const QSASplitWide8<T> loaded = qsa_split_load8(
                    k_lane, k_at[part] + uint(step * 32) * k_step, k_step);
                QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    qk_b[(elem >> 2) * 16 + part * 4 + (elem & 3)] = loaded.e[elem];
                }
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        // The other half's partial scores, through one buffer: written,
        // barrier, read, barrier (so the next tile's writes wait for the reads).
        float scores[16];
        {
            threadgroup float* mine = exchange +
                (dim_half_owned * EXCHANGE + int(lane) * 16);
            const threadgroup float* theirs = exchange +
                ((1 - dim_half_owned) * EXCHANGE + int(lane) * 16);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                mine[elem] = qk_c[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem] + theirs[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Mask, scale and exponentiate this lane's score fragment (the same
        // values in both simdgroups).
        float probabilities[16];
        float correction[2];
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            const bool live_row = m_row < GQA;
            float tile_max = -1.0e38f;
            QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_UNROLL for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = n_half * 8 + row_part * QSA_ELEM_COLS + col;
                    const float score = live_row && int(col) < visible[n_half]
                        ? scores[at] * score_scale
                        : -1.0e38f;
                    probabilities[at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            correction[row_part] = metal::exp(row_max[row_part] - new_max);
            float tile_sum = 0.0f;
            QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_UNROLL for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = n_half * 8 + row_part * QSA_ELEM_COLS + col;
                    const float score = probabilities[at];
                    const float probability = score > -1.0e37f
                        ? metal::exp(score - new_max)
                        : 0.0f;
                    probabilities[at] = probability;
                    tile_sum += probability;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = row_sum[row_part] * correction[row_part] + tile_sum;
        }

        // The running output is rescaled only when a row's maximum moved
        // (multiplying by an exact one changes nothing).
        if (simd_any(correction[0] != 1.0f || correction[1] != 1.0f)) {
            QSA_SPLIT_RESCALE(out_0)
            QSA_SPLIT_RESCALE(out_1)
            QSA_SPLIT_RESCALE(out_2)
            QSA_SPLIT_RESCALE(out_3)
        }

        PT p_high[16];
        PT p_low[16];
        QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
            const PT high = PT(probabilities[elem]);
            p_high[elem] = high;
            p_low[elem] = PT(probabilities[elem] - float(high));
        }
        QSA_SPLIT_PV_GROUP(0, out_0)
        QSA_SPLIT_PV_GROUP(1, out_1)
        QSA_SPLIT_PV_GROUP(2, out_2)
        QSA_SPLIT_PV_GROUP(3, out_3)
    }

    QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        if (m_row >= GQA) continue;
        const int q_head = kv_head * GQA + m_row;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head) * size_t(params[2]) + size_t(row)) * HEAD_DIM +
            size_t(half_base);
        QSA_SPLIT_STORE(0, out_0)
        QSA_SPLIT_STORE(1, out_1)
        QSA_SPLIT_STORE(2, out_2)
        QSA_SPLIT_STORE(3, out_3)
    }
"""


def _on_metal_device() -> bool:
    """Metal availability is insufficient when MLX currently targets CPU."""

    try:
        return mx.metal.is_available() and mx.default_device() == mx.gpu
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _unsupported_reason(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = _COMPRESS_RATIO,
) -> str | None:
    if not _on_metal_device():
        return "the active MLX device is not an available Metal GPU"
    if not qsa_indexer_select_nax_available():
        return "Metal 4 TensorOps are unavailable on this macOS/GPU generation"
    arrays = (queries, keys, values, block_ids, block_valid)
    if any(not isinstance(array, mx.array) for array in arrays):
        return "all tensor inputs must be MLX arrays"
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return "Q, K, and V must be rank four"
    if block_ids.ndim != 2 or block_valid.ndim != 2:
        return "block ids and validity must be rank two"

    batch, query_heads, rows, head_dim = (int(x) for x in queries.shape)
    if batch != _BATCH:
        return "Q batch size must be 1"
    if rows <= 1:
        return "the prefill kernel requires at least two query rows"
    if head_dim <= 0 or head_dim % 32 != 0 or (32 * head_dim * 2) > 32768:
        return "head_dim must be a multiple of 32 fitting the 32 KiB TG tile budget"

    key_batch, kv_heads, capacity, key_dim = (int(x) for x in keys.shape)
    if key_batch != _BATCH or key_dim != head_dim or kv_heads <= 0:
        return "K must match Q batch/head_dim with positive kv_heads"
    if query_heads <= 0 or query_heads % kv_heads != 0:
        return "query_heads must be a positive multiple of kv_heads"
    gqa = query_heads // kv_heads
    if not (1 <= gqa <= _M_ROWS):
        return f"GQA ratio must fit the M={_M_ROWS} TensorOp tile, got {gqa}"
    if tuple(int(x) for x in values.shape) != tuple(int(x) for x in keys.shape):
        return "V must have the same full-backing shape as K"

    if queries.dtype not in _SUPPORTED_DTYPES:
        return "Q must be float16 or bfloat16"
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return "Q, K, and V dtypes must match"
    if block_ids.dtype != mx.int32 or block_valid.dtype != mx.bool_:
        return "block ids must be int32 and validity must be bool"
    top_k_blocks = int(block_ids.shape[1])
    if top_k_blocks <= 0 or tuple(int(x) for x in block_ids.shape) != (rows, top_k_blocks):
        return "block ids must have shape [S, top_k_blocks] with positive top_k_blocks"
    if tuple(int(x) for x in block_valid.shape) != (rows, top_k_blocks):
        return "block validity shape must match block ids"

    # Tensor scalars would make the host comparisons below synchronize a
    # traced value.  This isolated lane accepts only the static suffix contract
    # used by the current Attention call; future graph wiring needs an explicit
    # dynamic-scalar contract rather than an accidental .item()/int conversion.
    if isinstance(pos_start, mx.array) or isinstance(total_tokens, mx.array):
        return "pos_start and total_tokens must be host integers"
    if isinstance(scale, mx.array):
        return "scale must be a host float"
    if (
        isinstance(pos_start, bool)
        or isinstance(total_tokens, bool)
        or isinstance(compress_ratio, bool)
    ):
        return "pos_start, total_tokens, and compress_ratio cannot be bool"
    try:
        pos_start_i = operator.index(pos_start)
        total_tokens_i = operator.index(total_tokens)
        ratio_i = operator.index(compress_ratio)
    except TypeError:
        return "pos_start, total_tokens, and compress_ratio must be exact host integers"
    if ratio_i <= 0 or 32 % ratio_i != 0:
        return f"compress_ratio must divide the 32-token tile width, got {ratio_i}"
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        return "scale must be a numeric host scalar"
    scale_f = float(scale)

    if pos_start_i < 0 or total_tokens_i <= 0:
        return "positions must describe a non-empty non-negative suffix"
    if pos_start_i + rows != total_tokens_i:
        return "Q must be the suffix ending exactly at total_tokens"
    if total_tokens_i > capacity:
        return "the logical token count exceeds the full K/V backing capacity"
    if total_tokens_i > _MAX_CONTEXT:
        return "the logical token count exceeds the production context limit"
    if total_tokens_i // ratio_i <= top_k_blocks:
        return "the context has not crossed the dense/sparse boundary"
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        return "scale must be finite and positive"
    return None


def qsa_prefill_flash_supported(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = _COMPRESS_RATIO,
) -> bool:
    """Return whether the parameterized MPP sparse-prefill contract is met."""

    return (
        _unsupported_reason(
            queries,
            keys,
            values,
            block_ids,
            block_valid,
            pos_start=pos_start,
            total_tokens=total_tokens,
            scale=scale,
            compress_ratio=compress_ratio,
        )
        is None
    )


_KERNEL_VARIANTS = ("split", "direct", "staged")
_DEFAULT_VARIANT = "split"

#: First-use bound of the split source against the direct one, on the caller's
#: own first rows: both kernels compute the same attention, the direct one with
#: bf16 probabilities, so they agree to a few parts in a thousand (measured
#: 0.2% RMS and 0.6% largest at 24 heads x 4,096 rows x 65,536 keys).  A wrong
#: tile layout or a miscompiled product is off by the size of the output.
_SPLIT_CHECK_ROWS = 256
_SPLIT_RMS_BOUND = 0.02
_SPLIT_MAX_BOUND = 0.05
_SPLIT_CHECKED: dict[str, bool] = {}
_STATS = {
    "split_calls": 0,
    "direct_calls": 0,
    "staged_calls": 0,
    "split_checks": 0,
    "split_check_failures": 0,
    "split_fallbacks": 0,
    "split_unchecked_calls": 0,
}
_SPLIT_LAST_CHECK: dict[str, float] = {}


def stats() -> dict:
    """Calls per source, the split source's first-use checks and every call it
    handed back to the direct source (``split_fallbacks``)."""

    report: dict = dict(_STATS)
    report["split_last_check"] = dict(_SPLIT_LAST_CHECK)
    return report


def _kernel_variant() -> str:
    """Which source serves: the split one unless the switch names another."""

    raw = (os.environ.get("MTPLX_QSA_PREFILL_FLASH_KERNEL") or "").strip().lower()
    return raw if raw in _KERNEL_VARIANTS else _DEFAULT_VARIANT


@lru_cache(maxsize=4)
def _kernel(variant: str = "direct"):
    staged = variant == "staged"
    split = variant == "split"
    if split:
        name = "mtplx_qsa_prefill_flash_nax_m16_n32_h24_kv2_d256_b4_k512_split"
        header, source = _SPLIT_HEADER, _SPLIT_SOURCE
    else:
        name = "mtplx_qsa_prefill_flash_nax_m16_n32_general" + (
            "" if staged else "_direct"
        )
        header, source = _HEADER, (_STAGED_SOURCE if staged else _SOURCE)
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q",
            "k",
            "v",
            "block_ids",
            "block_valid",
            "params",
            "scale",
        ],
        output_names=["out"],
        header=header,
        source=source,
        # Every tensor is indexed with its injected stride array.  In
        # particular, the transposed Q view and full-capacity K/V backing must
        # not acquire hidden contiguous-copy dispatches.
        ensure_row_contiguous=False,
    )


def _launch(
    variant,
    queries,
    keys,
    values,
    block_ids,
    block_valid,
    *,
    pos_start,
    total_tokens,
    scale,
    compress_ratio=_COMPRESS_RATIO,
):
    batch, query_heads, rows, head_dim = (int(x) for x in queries.shape)
    kv_heads = int(keys.shape[1])
    gqa = query_heads // kv_heads
    top_k_blocks = int(block_ids.shape[1])
    ratio = int(compress_ratio)
    params = mx.array([int(pos_start), int(total_tokens), rows], dtype=mx.int32)
    scale_arg = mx.array([float(scale)], dtype=mx.float32)
    split = variant == "split"
    threads = _SPLIT_THREADS if split else _THREADS
    template = [("T", queries.dtype)]
    if split:
        template += [("PT", mx.float16)]
    else:
        template += [
            ("HEAD_DIM", head_dim),
            ("KV_HEADS", kv_heads),
            ("GQA", gqa),
            ("BLOCK_TOKENS", ratio),
            ("TOP_K_BLOCKS", top_k_blocks),
        ]
    (out,) = _kernel(variant)(
        inputs=[
            queries,
            keys,
            values,
            block_ids,
            block_valid,
            params,
            scale_arg,
        ],
        template=template,
        grid=(rows * kv_heads * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, query_heads, rows, head_dim)],
        output_dtypes=[queries.dtype],
    )
    return out


def _split_fail(key: str, reason: str) -> None:
    _SPLIT_CHECKED[key] = False
    _STATS["split_check_failures"] += 1
    print(
        f"[qsa-prefill-split] off for {key}: {reason}; the direct source serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("qsa_prefill_split_check_failed", reason)


def _split_checked(
    queries,
    keys,
    values,
    block_ids,
    block_valid,
    *,
    pos_start,
    total_tokens,
    scale,
    compress_ratio=_COMPRESS_RATIO,
):
    """The split source's output, or None when the direct source must serve.

    The first call per dtype runs the direct source over the call's own first
    rows too and compares; a compile failure, a non-finite value or a
    difference past the bound switches the split source off for the process.
    A call from inside a compiled step's trace, where nothing can be
    evaluated, is served by the direct source until an eager call has checked.
    """

    if (
        int(queries.shape[1]) != _Q_HEADS
        or int(keys.shape[1]) != _KV_HEADS
        or int(queries.shape[3]) != _HEAD_DIM
        or int(compress_ratio) != _COMPRESS_RATIO
        or int(block_ids.shape[1]) != _TOP_K_BLOCKS
    ):
        return None
    key = str(queries.dtype)
    passed = _SPLIT_CHECKED.get(key)
    if passed is False:
        _STATS["split_fallbacks"] += 1
        return None
    arguments = dict(
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        compress_ratio=compress_ratio,
    )
    if passed is True:
        _STATS["split_calls"] += 1
        return _launch("split", queries, keys, values, block_ids, block_valid, **arguments)
    try:
        from mtplx.compile_state import in_compiled_step_body

        traced = bool(in_compiled_step_body())
    except Exception:
        traced = False
    if traced:
        _STATS["split_unchecked_calls"] += 1
        return None
    _STATS["split_checks"] += 1
    rows = int(queries.shape[2])
    head = min(rows, _SPLIT_CHECK_ROWS)
    try:
        ours = _launch("split", queries, keys, values, block_ids, block_valid, **arguments)
        reference = _launch(
            "direct",
            queries[:, :, :head],
            keys,
            values,
            block_ids[:head],
            block_valid[:head],
            pos_start=pos_start,
            total_tokens=int(pos_start) + head,
            scale=scale,
            compress_ratio=compress_ratio,
        ).astype(mx.float32)
        delta = ours[:, :, :head].astype(mx.float32) - reference
        finite = mx.all(mx.isfinite(ours))
        rms = mx.sqrt(mx.mean(delta * delta))
        reference_rms = mx.sqrt(mx.mean(reference * reference))
        largest = mx.max(mx.abs(delta))
        reference_largest = mx.max(mx.abs(reference))
        mx.eval(ours, finite, rms, reference_rms, largest, reference_largest)
        finite_b = bool(finite.item())
        rms_f, reference_rms_f = float(rms.item()), float(reference_rms.item())
        largest_f, reference_largest_f = float(largest.item()), float(reference_largest.item())
    except Exception as exc:  # a compile or dispatch failure on this GPU
        _split_fail(key, f"{type(exc).__name__}: {exc}")
        _STATS["split_fallbacks"] += 1
        return None
    relative_rms = rms_f / reference_rms_f if reference_rms_f > 0.0 else float("inf")
    relative_max = largest_f / reference_largest_f if reference_largest_f > 0.0 else float("inf")
    _SPLIT_LAST_CHECK.update(relative_rms=relative_rms, relative_max=relative_max, rows=float(head))
    if not finite_b or not (relative_rms <= _SPLIT_RMS_BOUND and relative_max <= _SPLIT_MAX_BOUND):
        _split_fail(
            key,
            f"first call differs from the direct source by {relative_rms:.4f} RMS and "
            f"{relative_max:.4f} of the largest output (bounds {_SPLIT_RMS_BOUND}, "
            f"{_SPLIT_MAX_BOUND}), finite={finite_b}",
        )
        _STATS["split_fallbacks"] += 1
        return None
    _SPLIT_CHECKED[key] = True
    _STATS["split_calls"] += 1
    print(
        f"[qsa-prefill-split] on for {key}: first call within {relative_rms:.4f} RMS and "
        f"{relative_max:.4f} of the largest output of the direct source over {head} rows",
        file=sys.stderr,
        flush=True,
    )
    return ours


def qsa_prefill_flash(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = _COMPRESS_RATIO,
) -> mx.array:
    """Compute sparse-plus-tail QSA prefill attention as one Metal dispatch.

    ``queries`` is ``[1,Hq,S,D]``. ``keys`` and ``values`` are the unsliced
    full cache backings ``[1,Hkv,capacity,D]``.  Selection arrays are
    ``[S,K]`` and belong to each query row.  The output is ``[1,Hq,S,D]``
    in the Q/K/V dtype.

    Unsupported calls raise.  This function does not allocate a gathered K/V
    tensor and does not provide a dense-attention fallback.
    """

    reason = _unsupported_reason(
        queries,
        keys,
        values,
        block_ids,
        block_valid,
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        compress_ratio=compress_ratio,
    )
    if reason is not None:
        raise ValueError(f"unsupported QSA prefill flash call: {reason}")

    variant = _kernel_variant()
    arguments = dict(
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        compress_ratio=compress_ratio,
    )
    if variant == "split":
        out = _split_checked(queries, keys, values, block_ids, block_valid, **arguments)
        if out is not None:
            return out
        variant = "direct"
    _STATS[f"{variant}_calls"] += 1
    return _launch(variant, queries, keys, values, block_ids, block_valid, **arguments)
