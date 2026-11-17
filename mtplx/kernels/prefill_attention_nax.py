"""Tensor-unit causal attention for a prefill chunk of 256-wide heads.

MLX's tensor-unit attention kernels cover heads 64, 96 and 128 wide; a
256-wide head (the Qwen 3.6 35B-A3B's ten attention layers) takes MLX's
ordinary-pipe kernel, which ran at 23 to 32 TFLOP/s in tonight's rows against
a measured 58.7 TFLOP/s bf16 tensor-unit peak, and that attention is about half
of a cold 64K read and of a 2,048-row forward at 30K of history.

This kernel computes the same attention on the tensor units, with the
arithmetic of ``qsa_prefill_flash``'s split source (Metal 4 MPP ``matmul2d``,
fp32 scores and online softmax, the head dimension split in two halves across
two simdgroups that sum their partial scores through threadgroup memory, a
probability entering PV as two half-precision pieces), on dense causal tiles:

* an M block of 16 rows is ``16 // GQA`` consecutive query rows times the
  query heads that share one KV head (two rows of eight for the 35B-A3B, all
  sixteen live; two rows of six for the 27B packs, twelve live), so every K and
  V fragment a block loads serves all of them;
* a threadgroup is ``TG_M`` such blocks over consecutive query rows, each block
  two simdgroups (one per head-dimension half); all of them walk the same
  32-token key tiles, from the first token to the causal limit of the
  threadgroup's last row, and mask what each row may not see;
* causal alignment is MLX's: query row ``i`` of ``S`` sees keys up to
  ``i + (T - S)`` of ``T``.

Class C against MLX's kernel (another order of the same sums, both in fp32).
``prefill_attention`` checks its first call per shape class against
``mx.fast.scaled_dot_product_attention`` and serves MLX's call on a failed
check, a build failure or a layout it does not cover, counted in :func:`stats`.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

import mlx.core as mx

from mtplx.kernels.qsa_prefill_flash import _SPLIT_HEADER

ENV = "MTPLX_PREFILL_ATTENTION_NAX"
HEAD_DIM = 256
#: Query heads per KV head the kernel takes: 8 (Qwen 3.6 35B-A3B), 6 (the
#: Qwen 3.5 to 3.8 27B packs), 12 (24 query heads on 2), 4 and 16. An M block
#: of 16 rows is 16 // GQA query rows times GQA heads (12 of 16 rows live at
#: GQA 6 and 12).
GQAS = (4, 6, 8, 12, 16)
TG_M = 4
CHECK_RMS_BOUND = 1e-2
CHECK_MAX_BOUND = 5e-2

_STATS = {"calls": 0, "checks": 0, "check_failures": 0, "fallbacks": 0}
_CHECKED: dict[tuple, bool] = {}

__all__ = ["ENV", "causal_attention", "prefill_attention", "route_enabled", "stats", "supported"]


_SOURCE = r"""
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int QK_STEPS = HALF_DIM / 32;
    constexpr int LANES = 32;
    constexpr int EXCHANGE = LANES * 16;
    constexpr int ROWS_PER_TG = TG_M * ROWS_PER_BLOCK;

    const uint thread_at = thread_position_in_threadgroup.x;
    const int simdgroup = int(thread_at >> 5);
    const int block = simdgroup >> 1;
    const int dim_half_owned = simdgroup & 1;
    const ushort lane = ushort(thread_at & 31u);
    const int half_base = dim_half_owned * HALF_DIM;
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int rows = int(params[0]);
    const int total_tokens = int(params[1]);
    const int shift = total_tokens - rows;
    const int tg_first_row = int(threadgroup_position_in_grid.x) * ROWS_PER_TG;
    const int block_first_row = tg_first_row + block * ROWS_PER_BLOCK;
    const int tg_last_row = metal::min(tg_first_row + ROWS_PER_TG, rows) - 1;
    const int tg_limit = shift + tg_last_row;
    const int tiles = tg_limit / 32 + 1;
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

    // Fragment row m = sc.y + 8 * row_part is query row block_first_row + m / GQA
    // of query head kv_head * GQA + m % GQA; rows past ROWS_PER_BLOCK * GQA pad.
    int q_head_of[2];
    int q_row_of[2];
    int limit[2];
    bool live[2];
    QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int m = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        const int q_row = block_first_row + m / GQA;
        q_head_of[row_part] = kv_head * GQA + m % GQA;
        q_row_of[row_part] = q_row;
        live[row_part] = m < ROWS_PER_BLOCK * GQA && q_row < rows;
        limit[row_part] = shift + q_row;
    }

    T q_frag[QK_STEPS][16];
    QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            QSASplitWide8<T> loaded;
            if (live[row_part]) {
                const device T* q_lane = q + (size_t(q_head_of[row_part]) * size_t(q_strides[1]) +
                    size_t(q_row_of[row_part]) * size_t(q_strides[2]) +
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
    threadgroup float exchange[TG_M * 2 * EXCHANGE];

    for (int tile_index = 0; tile_index < tiles; ++tile_index) {
        const int tile_base = tile_index * 32;
        uint k_at[4];
        uint v_at[4];
        QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
            QSA_UNROLL for (short row_half = 0; row_half < 2; ++row_half) {
                int token = tile_base + int(n_half) * 16 + int(sc.y) +
                    int(row_half) * QSA_ELEM_ROWS_JUMP;
                if (token >= total_tokens) {
                    token = 0;
                }
                k_at[n_half * 2 + row_half] = uint(token) * k_row;
                v_at[n_half * 2 + row_half] = uint(token) * v_row;
            }
        }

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

        float scores[16];
        {
            threadgroup float* base = exchange + block * (2 * EXCHANGE);
            threadgroup float* mine = base + (dim_half_owned * EXCHANGE + int(lane) * 16);
            const threadgroup float* theirs =
                base + ((1 - dim_half_owned) * EXCHANGE + int(lane) * 16);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                mine[elem] = qk_c[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem] + theirs[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float probabilities[16];
        float correction[2];
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            float tile_max = -1.0e38f;
            QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_UNROLL for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = n_half * 8 + row_part * QSA_ELEM_COLS + col;
                    const int token = tile_base + int(n_half) * 16 + int(sc.x) + int(col);
                    const float score = live[row_part] && token <= limit[row_part]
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
        if (!live[row_part]) continue;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head_of[row_part]) * size_t(rows) + size_t(q_row_of[row_part])) *
                HEAD_DIM + size_t(half_base);
        QSA_SPLIT_STORE(0, out_0)
        QSA_SPLIT_STORE(1, out_1)
        QSA_SPLIT_STORE(2, out_2)
        QSA_SPLIT_STORE(3, out_3)
    }
"""


def enabled() -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    from mtplx.nax_detect import nax_available

    return bool(nax_available())


def route_enabled() -> bool:
    """Whether prefill forwards take this kernel: only with
    ``MTPLX_PREFILL_ATTENTION_NAX=1`` until a window shows it faster on the
    real pack (then on by default wherever :func:`enabled` holds)."""

    raw = (os.environ.get(ENV) or "").strip().lower()
    return raw in {"1", "true", "yes", "on"} and enabled()


def stats() -> dict[str, int]:
    return dict(_STATS)


@lru_cache(maxsize=2)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_prefill_attention_nax_d256",
        input_names=["q", "k", "v", "params", "scale"],
        output_names=["out"],
        header=_SPLIT_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def supported(queries: mx.array, keys: mx.array, values: mx.array) -> bool:
    """The layouts the kernel covers: batch 1, 256-wide heads, 4, 6, 8, 12 or
    16 query heads a KV head, bf16 or fp16, and at least as many keys as query
    rows (any strides: unit stride along the head dimension takes vector
    loads)."""

    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return False
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return False
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return False
    batch, q_heads, rows, dim = (int(x) for x in queries.shape)
    if batch != 1 or dim != HEAD_DIM or int(keys.shape[-1]) != HEAD_DIM:
        return False
    if int(keys.shape[0]) != 1 or tuple(keys.shape) != tuple(values.shape):
        return False
    kv_heads, total = int(keys.shape[1]), int(keys.shape[2])
    if kv_heads <= 0 or q_heads % kv_heads or q_heads // kv_heads not in GQAS:
        return False
    return 0 < rows <= total


def causal_attention(queries: mx.array, keys: mx.array, values: mx.array, *, scale: float) -> mx.array:
    """``softmax(scale * Q K^T + causal) V`` for a ``[1, GQA*Hkv, S, 256]``
    chunk against ``[1, Hkv, T, 256]`` keys and values (T >= S, MLX's
    alignment). No checks: callers use :func:`prefill_attention`."""

    rows = int(queries.shape[2])
    kv_heads = int(keys.shape[1])
    total = int(keys.shape[2])
    gqa = int(queries.shape[1]) // kv_heads
    rows_per_block = 16 // gqa
    threads = TG_M * 2 * 32
    groups = (rows + TG_M * rows_per_block - 1) // (TG_M * rows_per_block)
    (out,) = _kernel()(
        inputs=[
            queries,
            keys,
            values,
            mx.array([rows, total], dtype=mx.int32),
            mx.array([float(scale)], dtype=mx.float32),
        ],
        template=[
            ("T", queries.dtype),
            ("PT", mx.float16),
            ("HEAD_DIM", HEAD_DIM),
            ("GQA", gqa),
            ("ROWS_PER_BLOCK", rows_per_block),
            ("TG_M", TG_M),
        ],
        grid=(groups * threads, kv_heads, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[tuple(queries.shape)],
        output_dtypes=[queries.dtype],
    )
    return out


def _fail(key: tuple, reason: str) -> None:
    _CHECKED[key] = False
    _STATS["check_failures"] += 1
    print(
        f"[prefill-attention-nax] off for {key}: {reason}; MLX's attention serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("prefill_attention_nax_check_failed", reason)


def prefill_attention(queries: mx.array, keys: mx.array, values: mx.array, *, scale: float) -> mx.array | None:
    """The kernel's attention, or None where MLX's call must serve (switched
    off, a layout it does not cover, a failed first-use check). The first call
    per dtype is compared with ``mx.fast.scaled_dot_product_attention`` over
    the whole call: relative RMS within 1% and the largest difference within
    5% of the largest output."""

    if not enabled() or not supported(queries, keys, values):
        return None
    key = (str(queries.dtype),)
    passed = _CHECKED.get(key)
    if passed is False:
        _STATS["fallbacks"] += 1
        return None
    if passed is True:
        _STATS["calls"] += 1
        return causal_attention(queries, keys, values, scale=scale)
    _STATS["checks"] += 1
    try:
        ours = causal_attention(queries, keys, values, scale=scale)
        reference = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask="causal"
        )
        a = ours.astype(mx.float32)
        b = reference.astype(mx.float32)
        delta = a - b
        rms = mx.sqrt(mx.mean(delta * delta)) / mx.maximum(mx.sqrt(mx.mean(b * b)), 1e-30)
        largest = mx.max(mx.abs(delta)) / mx.maximum(mx.max(mx.abs(b)), 1e-30)
        finite = mx.all(mx.isfinite(a))
        mx.eval(ours, rms, largest, finite)
        rms_f, largest_f, finite_b = float(rms.item()), float(largest.item()), bool(finite.item())
    except Exception as exc:  # noqa: BLE001 - a build or dispatch failure
        _fail(key, f"{type(exc).__name__}: {exc}")
        _STATS["fallbacks"] += 1
        return None
    if not finite_b or rms_f > CHECK_RMS_BOUND or largest_f > CHECK_MAX_BOUND:
        _fail(key, f"first call {rms_f:.2e} RMS, {largest_f:.2e} of the largest output, finite={finite_b}")
        _STATS["fallbacks"] += 1
        return reference
    _CHECKED[key] = True
    _STATS["calls"] += 1
    print(
        f"[prefill-attention-nax] on for {key}: first call within {rms_f:.2e} RMS and "
        f"{largest_f:.2e} of the largest output of MLX's attention",
        file=sys.stderr,
        flush=True,
    )
    return ours
