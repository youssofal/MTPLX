"""The prompt read's glue between the expert blocks and attention, as our launches.

A prompt chunk's layer visit reads its input from the closed residual blocks twice (once with the
attention query, once with the MLP query) and norms what it reads, and the chunk ends with one more
read and the final norm. The prompt path writes each read as MLX operations: a stack of the blocks, a
cast, a norm of every block row, the scores of the query against them, a scale, a softmax, the mix,
and then the input norm and a cast: about twelve MLX launches a read. ``input_norm`` runs it as one
high-occupancy ``<= 256``-thread launch (``192`` threads on layer 0's read-free norm at ``D = 2304``,
``256`` threads with exact ``bn8`` order on depth-read norms): coalesced ``vec4``/``float4`` loads and
stores, single-pass register-resident sources, and 1-barrier RMS reductions, matching MLX's bits at
every chunk width (33 to 4,096 rows, zero to four closed blocks, BF16/FP16 streams, BF16/FP16/FP32
partials).

The visit's attention head preparation (``k_sconv``, ``v_sconv``, Q/Rel/K L2 clips, V gain-free RMS
norm, global ``tau`` position scaling, and 3-row float32 conv tail updates) runs as one single
launch ``conv_heads`` (for both static sliding and dynamic global layers), reading strided slices of
joined projections directly without hidden copy launches and keeping ``k_conv`` / ``v_conv`` purely in
registers. Static short convolutions with optional residual addition (slots 2 and 3: ``attn_sconv``
and ``mlp_sconv``) run as one vectorized ``vec4``/``float4`` sliding-window launch ``short_conv`` that
also emits the fresh 3-row float32 tail.

Rollback switches (all default ON when ``MTPLX_INKLING_PROMPT_KERNELS`` is not disabled):
* ``MTPLX_INKLING_PROMPT_CONV_HEADS=0`` falls back to separate ``Convolution.__call__`` + ``heads``.
* ``MTPLX_INKLING_PROMPT_SHORT_CONV=0`` falls back to ``short_conv.convolve``.
* ``MTPLX_INKLING_PROMPT_INPUT_NORM=0`` falls back to ``fast/read.py``'s ``read(..., mode=0)``.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import os
import struct
from threading import Lock

import mlx.core as mx
from .. import launch_limits

PROMPT_MIN_ROWS = 33
CONV_HEADS_ENV = "MTPLX_INKLING_PROMPT_CONV_HEADS"
SHORT_CONV_ENV = "MTPLX_INKLING_PROMPT_SHORT_CONV"
INPUT_NORM_ENV = "MTPLX_INKLING_PROMPT_INPUT_NORM"
FP16_ENV = "MTPLX_INKLING_PROMPT_GLUE_FP16"

_CONV_HEADS_RB = 8
_CONV_HEADS_NSG = 4
_SHORT_CONV_RB = 8
_SHORT_CONV_TX = 64
_SHORT_CONV_TY = 2

_lock = Lock()
_counts: Counter = Counter()


def counts():
    with _lock:
        return dict(_counts)


def _count(key):
    with _lock:
        _counts[key] += 1
    if ".mlx." in key:  # a decline: also in the request's attention receipt and /health
        from .. import attention

        attention._note_route("prompt_glue." + key)


def enabled():
    return os.environ.get("MTPLX_INKLING_PROMPT_KERNELS", "ours").strip().lower() not in ("mlx", "0", "off", "stock")


def conv_heads_enabled() -> bool:
    """Whether the fused single-launch ``k_sconv + v_sconv + heads`` kernel is enabled (default ON)."""
    return os.environ.get(CONV_HEADS_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def short_conv_enabled() -> bool:
    """Whether the vectorized ``vec4``/``float4`` static prompt ``short_conv`` kernel is enabled.
    Default OFF on M5 Max (measured +1.2..2.7 ms/chunk median vs existing ``short_conv.convolve``);
    set ``MTPLX_INKLING_PROMPT_SHORT_CONV=1`` to enable."""
    return os.environ.get(SHORT_CONV_ENV, "0").strip().lower() not in ("0", "off", "false", "no", "")


def input_norm_fast_enabled() -> bool:
    """Whether the dedicated ``<= 256``-thread coalesced ``input_norm`` kernel is enabled (default ON)."""
    return os.environ.get(INPUT_NORM_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def fp16_enabled() -> bool:
    """Whether FP16 streams (M1-M4 FP16 packs) are served by prompt_glue kernels (default ON).

    BF16 streams (e.g. M5 packs) are always served independently of this switch.
    ``MTPLX_INKLING_PROMPT_GLUE_FP16=0`` disables FP16 prompt_glue without affecting BF16.
    """
    return os.environ.get(FP16_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def _stream_dtype_ok(dtype) -> bool:
    """Return True when ``dtype`` is an admitted 16-bit prompt_glue stream dtype."""
    if dtype == mx.bfloat16:
        return True
    if dtype == mx.float16:
        return fp16_enabled()
    return False


def min_rows():
    """Rows a call needs before these launches serve it: every row count under the prompt read's width-independent
    part (each row's result is its own, whatever the rows around it), else prompt chunks of more than 32 rows."""
    from .prompt_route import invariant_sums

    return 1 if invariant_sums() else PROMPT_MIN_ROWS


_STREAM_TYPES = (mx.bfloat16, mx.float16)
_ALL_FLOAT_TYPES = (mx.bfloat16, mx.float16, mx.float32)


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _divisor_bits(size: int, dynamic: bool) -> int:
    """The float32 divisor matching ``model.Convolution.__call__``."""
    return _f32_bits(math.sqrt((2 * size + 1) if dynamic else (size + 1)))


def _noread_threads(width: int) -> int:
    """Threadgroup size for read-free single-row RMS norm: ``<= 256`` threads (``192`` at ``D = 2304``,
    6 simdgroups x 3 chunks) preserving MLX's exact 32-lane x 4-element simdgroup reduction order."""
    ng = max(1, (int(width) + 127) // 128)
    if ng <= 6:
        nsg = ng
    elif ng % 6 == 0:
        nsg = 6
    elif ng % 4 == 0:
        nsg = 8 if ng >= 16 else 4
    else:
        nsg = min(ng, 8)
    return nsg * 32


def _input_norm_threads(width: int, noread: bool) -> int:
    """``<= 256`` threads for ``input_norm``: ``192`` at ``D = 2304`` when read-free, ``256`` (8 simdgroups)
    when performing the 1-query ``bn8`` depth read so every simdgroup maps 1:1 to a ``bn8`` slice."""
    return _noread_threads(width) if noread else 256


# --- shared Metal 3.1 helpers (pure C++14 / MSL 3.1, zero -Wall -Werror warnings) --------------------

_COMMON_HEADER = """
inline float mtplx_sq4(float4 v) {
    float acc = 0.0f;
    acc += v.x * v.x;
    acc += v.y * v.y;
    acc += v.z * v.z;
    acc += v.w * v.w;
    return acc;
}

inline void mtplx_share_four(thread float (&slot)[4]) {
    float top = -FLT_MAX;
    for (uint k = 0u; k < 4u; ++k) {
        top = slot[k] > top ? slot[k] : top;
    }
    top = simd_max(top);
    float mass = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        slot[k] = metal::fast::exp(slot[k] - top);
        mass = mass + slot[k];
    }
    const float inv = 1.0f / simd_sum(mass);
    for (uint k = 0u; k < 4u; ++k) {
        slot[k] = slot[k] * inv;
    }
}

template <typename E>
inline bool mtplx_aligned4(const device E* ptr) {
    return (reinterpret_cast<ulong>(const_cast<device E*>(ptr)) & (ulong(alignof(vec<E, 4>)) - 1ul)) == 0ul;
}

template <typename E>
inline vec<E, 4> mtplx_load4_raw(const device E* row, uint col) {
    return *reinterpret_cast<const device vec<E, 4>*>(row + col);
}

template <typename E>
inline float4 mtplx_load4_f32(const device E* row, uint col) {
    const vec<E, 4> v = *reinterpret_cast<const device vec<E, 4>*>(row + col);
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

template <typename E>
inline float4 mtplx_load4_strided_f32(const device E* base, size_t row_off, uint col, int64_t col_stride) {
    if (col_stride == 1) {
        const device E* ptr = base + row_off + size_t(col);
        if (mtplx_aligned4(ptr)) {
            const vec<E, 4> v = *reinterpret_cast<const device vec<E, 4>*>(ptr);
            return float4(float(v.x), float(v.y), float(v.z), float(v.w));
        }
        return float4(
            static_cast<float>(ptr[0]),
            static_cast<float>(ptr[1]),
            static_cast<float>(ptr[2]),
            static_cast<float>(ptr[3]));
    }
    const size_t cs = size_t(col_stride);
    return float4(
        static_cast<float>(base[row_off + size_t(col) * cs]),
        static_cast<float>(base[row_off + size_t(col + 1u) * cs]),
        static_cast<float>(base[row_off + size_t(col + 2u) * cs]),
        static_cast<float>(base[row_off + size_t(col + 3u) * cs]));
}

template <uint SIZE>
struct MtplxLoadConvW4 {
    static inline void load(const device float* weight, int64_t ws0, int64_t ws1, uint c0,
                            thread float4 (&w)[SIZE]) {
        if (ws1 == 1) {
            for (uint j = 0u; j < SIZE; ++j) {
                const device float* ptr = weight + size_t(j) * size_t(ws0) + size_t(c0);
                if (mtplx_aligned4(ptr)) {
                    w[j] = *reinterpret_cast<const device float4*>(ptr);
                } else {
                    w[j] = float4(ptr[0], ptr[1], ptr[2], ptr[3]);
                }
            }
        } else {
            for (uint j = 0u; j < SIZE; ++j) {
                w[j] = float4(
                    weight[size_t(j) * size_t(ws0) + size_t(c0) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 1u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 2u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 3u) * size_t(ws1)]);
            }
        }
    }
};

template <>
struct MtplxLoadConvW4<4u> {
    static inline void load(const device float* weight, int64_t ws0, int64_t ws1, uint c0,
                            thread float4 (&w)[4u]) {
        if (ws1 == 1) {
            for (uint j = 0u; j < 4u; ++j) {
                const device float* ptr = weight + size_t(j) * size_t(ws0) + size_t(c0);
                if (mtplx_aligned4(ptr)) {
                    w[j] = *reinterpret_cast<const device float4*>(ptr);
                } else {
                    w[j] = float4(ptr[0], ptr[1], ptr[2], ptr[3]);
                }
            }
        } else if (ws0 == 1 && ws1 == 4) {
            const device float* p0 = weight + size_t(c0) * 4ul;
            if (mtplx_aligned4(p0)) {
                const float4 ch0 = *reinterpret_cast<const device float4*>(p0);
                const float4 ch1 = *reinterpret_cast<const device float4*>(p0 + 4ul);
                const float4 ch2 = *reinterpret_cast<const device float4*>(p0 + 8ul);
                const float4 ch3 = *reinterpret_cast<const device float4*>(p0 + 12ul);
                w[0] = float4(ch0.x, ch1.x, ch2.x, ch3.x);
                w[1] = float4(ch0.y, ch1.y, ch2.y, ch3.y);
                w[2] = float4(ch0.z, ch1.z, ch2.z, ch3.z);
                w[3] = float4(ch0.w, ch1.w, ch2.w, ch3.w);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    w[j] = float4(
                        weight[size_t(j) + size_t(c0) * 4ul],
                        weight[size_t(j) + size_t(c0 + 1u) * 4ul],
                        weight[size_t(j) + size_t(c0 + 2u) * 4ul],
                        weight[size_t(j) + size_t(c0 + 3u) * 4ul]);
                }
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                w[j] = float4(
                    weight[size_t(j) * size_t(ws0) + size_t(c0) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 1u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 2u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 3u) * size_t(ws1)]);
            }
        }
    }
};
"""


# --- depth read + input RMS norm (192-thread noread & 256-thread coalesced bn8 read) -----------------

INPUT_NORM_NOREAD = """
    // Layer 0 read-free input RMS norm: 192 threads at D=2304 (6 simdgroups x 3 chunks, <= 256),
    // 1 barrier total, coalesced float4/vec4 loads and vec<T16,4> stores, bit-identical to MLX.
    constexpr uint NG = uint(D) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));

    threadgroup float totals[32];
    const device PT* prow = partial + size_t(r) * uint(D);
    float4 xv[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            xv[k] = mtplx_load4_f32(prow, col);
            const float acc = simd_sum(mtplx_sq4(xv[k]));
            if (lane == 0u) {
                totals[g] = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < NG ? totals[lane] : 0.0f);
    const float iv = metal::precise::rsqrt(total / float(D) + eps);
    device T16* dst = out + size_t(r) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 gv = mtplx_load4_f32(gain, col);
            const vec<T16, 4> y(
                static_cast<T16>(gv.x * (xv[k].x * iv)),
                static_cast<T16>(gv.y * (xv[k].y * iv)),
                static_cast<T16>(gv.z * (xv[k].z * iv)),
                static_cast<T16>(gv.w * (xv[k].w * iv)));
            *reinterpret_cast<device vec<T16, 4>*>(dst + col) = y;
        }
    }
"""

INPUT_NORM = """
    // Depth-read + input RMS norm: 256 threads (8 simdgroups == 8 bn8 slices), single DRAM read
    // kept in compact vec<T16,4>/vec<PT,4> registers across RMS -> exact bn8 gemv -> register
    // share_four softmax -> exact gemv_t mix -> output RMS with gain -> coalesced vec<T16,4> store
    // (3 barriers total, 8 buffers, 800 B threadgroup memory).
    constexpr uint NG = uint(D) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    constexpr uint NC = (uint(S) > 1u) ? (uint(S) - 1u) : 1u;
    constexpr uint LEFT = uint(D) % 1024u;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));
    if (S == 1) {
        (void)c0;
        (void)c1;
        (void)c2;
        (void)c3;
    }

    threadgroup float totals[S][32];
    threadgroup float dots[S][8];

    vec<T16, 4> xc[NC][CHUNKS];
    vec<PT, 4> xp[CHUNKS];
    const device PT* prow = partial + size_t(r) * uint(D);

    // 1. Single coalesced pass over all S sources + MLX rms_single_row partials.
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            if (S > 1) {
                for (uint s = 0u; s < uint(S) - 1u; ++s) {
                    const device T16* crow = (s == 0u ? c0 : (s == 1u ? c1 : (s == 2u ? c2 : c3)))
                                             + size_t(r) * uint(D);
                    const vec<T16, 4> raw = mtplx_load4_raw(crow, col);
                    xc[s][k] = raw;
                    const float4 fv(float(raw.x), float(raw.y), float(raw.z), float(raw.w));
                    const float acc = simd_sum(mtplx_sq4(fv));
                    if (lane == 0u) {
                        totals[s][g] = acc;
                    }
                }
            }
            const vec<PT, 4> praw = mtplx_load4_raw(prow, col);
            xp[k] = praw;
            const float4 pfv(float(praw.x), float(praw.y), float(praw.z), float(praw.w));
            const float pacc = simd_sum(mtplx_sq4(pfv));
            if (lane == 0u) {
                totals[S - 1][g] = pacc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv[S];
    for (uint s = 0u; s < uint(S); ++s) {
        const float total = simd_sum(lane < NG ? totals[s][lane] : 0.0f);
        inv[s] = metal::precise::rsqrt(total / float(D) + eps);
    }

    // 2. Exact MLX 1-query bn8 gemv (NSG == 8 -> sg is slice 0..7, k is 1024-col block).
    float p[S];
    for (uint s = 0u; s < uint(S); ++s) {
        p[s] = 0.0f;
    }
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 qv = mtplx_load4_f32(queries, col);
            if (S > 1) {
                for (uint s = 0u; s < uint(S) - 1u; ++s) {
                    const float is = inv[s];
                    const vec<T16, 4> raw = xc[s][k];
                    const float4 fv(float(raw.x), float(raw.y), float(raw.z), float(raw.w));
                    for (uint co = 0u; co < 4u; ++co) {
                        const float key = 1.0f * (fv[co] * is);
                        p[s] += key * qv[co];
                    }
                }
            }
            {
                const float is = inv[S - 1];
                const vec<PT, 4> praw = xp[k];
                const float4 fv(float(praw.x), float(praw.y), float(praw.z), float(praw.w));
                for (uint co = 0u; co < 4u; ++co) {
                    const float key = 1.0f * (fv[co] * is);
                    p[S - 1] += key * qv[co];
                }
            }
        } else if (LEFT > 0u) {
            for (uint s = 0u; s < uint(S); ++s) {
                for (uint co = 0u; co < 4u; ++co) {
                    p[s] += 0.0f * 0.0f;
                }
            }
        }
    }
    for (uint s = 0u; s < uint(S); ++s) {
        for (ushort hop = 16u; hop != 0u; hop /= 2u) {
            p[s] += simd_shuffle_down(p[s], hop);
        }
        if (lane == 0u) {
            dots[s][sg] = p[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact share_four softmax in every simdgroup (eliminates the post-softmax barrier).
    float slot[4];
    for (uint i = 0u; i < 4u; ++i) {
        const uint s = lane * 4u + i;
        if (s < uint(S)) {
            float score = dots[s][0];
            for (uint v = 1u; v < 8u; ++v) {
                score += dots[s][v];
            }
            slot[i] = score * as_type<float>(uint(SCALE));
        } else {
            slot[i] = -INFINITY;
        }
    }
    mtplx_share_four(slot);
    float prob[S];
    for (uint s = 0u; s < uint(S); ++s) {
        prob[s] = simd_broadcast(slot[s & 3u], ushort(s >> 2u));
    }

    // 4. Exact MLX gemv_t mix + output RMS partials (reusing totals[0] safely after barrier #2).
    float4 mixed[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            float4 mv;
            for (uint i = 0u; i < 4u; ++i) {
                float v0 = 0.0f;
                float v1 = 0.0f;
                if (S > 1) {
                    for (uint s = 0u; s < uint(S) - 1u; ++s) {
                        const float xv = static_cast<float>(xc[s][k][i]);
                        const float key = 1.0f * (xv * inv[s]);
                        v0 += prob[s] * key;
                    }
                }
                {
                    const float xv = static_cast<float>(xp[k][i]);
                    const float key = 1.0f * (xv * inv[S - 1]);
                    if (S <= 4) {
                        v0 += prob[S - 1] * key;
                    } else {
                        v1 += prob[S - 1] * key;
                    }
                }
                const float w0 = v0 + 0.0f;
                const float w1 = v1 + 0.0f;
                const float x0 = w0 + 0.0f;
                const float x1 = w1 + 0.0f;
                mv[i] = x0 + x1;
            }
            mixed[k] = mv;
            const float acc = simd_sum(mtplx_sq4(mv));
            if (lane == 0u) {
                totals[0][g] = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Output RMS norm with gain + coalesced vec<T16,4> store.
    const float out_total = simd_sum(lane < NG ? totals[0][lane] : 0.0f);
    const float out_iv = metal::precise::rsqrt(out_total / float(D) + eps);
    device T16* dst = out + size_t(r) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 gv = mtplx_load4_f32(gain, col);
            const vec<T16, 4> y(
                static_cast<T16>(gv.x * (mixed[k].x * out_iv)),
                static_cast<T16>(gv.y * (mixed[k].y * out_iv)),
                static_cast<T16>(gv.z * (mixed[k].z * out_iv)),
                static_cast<T16>(gv.w * (mixed[k].w * out_iv)));
            *reinterpret_cast<device vec<T16, 4>*>(dst + col) = y;
        }
    }
"""


@lru_cache(maxsize=2)
def _input_norm_kernel(noread: bool):
    if noread:
        return launch_limits.kernel(
            name="mtplx_inkling_prompt_input_norm_noread",
            input_names=["partial", "gain"],
            output_names=["out"],
            header=_COMMON_HEADER,
            source=INPUT_NORM_NOREAD,
        )
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_input_norm",
        input_names=["c0", "c1", "c2", "c3", "partial", "queries", "gain"],
        output_names=["out"],
        header=_COMMON_HEADER,
        source=INPUT_NORM,
    )


def _unserved(partial, closed, gain, where):
    if partial.ndim != 3 or partial.shape[1] < min_rows():
        return "rows"
    if not enabled():
        return "disabled"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return "cpu"
    if len(closed) > 4:
        return "closed_blocks"
    width = partial.shape[-1]
    if width % 128 or width > 4096:
        return "width"
    if not _stream_dtype_ok(gain.dtype) or partial.dtype not in (gain.dtype, mx.float32):
        return "stream_dtype"
    if any(c.dtype != gain.dtype for c in closed):
        return "stream_dtype"
    if not closed and partial.dtype == mx.float32 and not input_norm_fast_enabled():
        return "stream_dtype"
    return None


def input_norm(partial, closed, query, gain, eps, where, stand_in=None):
    """``norm(read_blocks(closed, partial, query, eps, True)[..., 0, :], gain, eps)`` in the stream's
    16-bit type as one launch, or None when this call is not served (counted under ``where``). ``query``
    None: no depth read (the first layer), the partial itself is normed; ``stand_in`` is then any float32
    array."""
    reason = _unserved(partial, closed, gain, where)
    if reason is None and query is None and stand_in is None:
        reason = "stand_in"
    if reason is not None:
        _count(f"{where}.mlx.{reason}")
        return None
    if input_norm_fast_enabled():
        width = partial.shape[-1]
        total_rows = partial.shape[0] * partial.shape[1]
        noread = query is None
        if gain.shape == (width,) and all(c.shape == partial.shape for c in closed) and (
            noread or query.size == width
        ):
            stream = gain.dtype
            tpg = _input_norm_threads(width, noread)
            if noread:
                (out,) = _input_norm_kernel(True)(
                    inputs=[partial.reshape(total_rows, width), gain],
                    template=[
                        ("T16", stream),
                        ("PT", partial.dtype),
                        ("D", width),
                        ("TPG", tpg),
                        ("EPS", _f32_bits(eps)),
                    ],
                    grid=(total_rows * tpg, 1, 1),
                    threadgroup=(tpg, 1, 1),
                    output_shapes=[(total_rows, width)],
                    output_dtypes=[stream],
                )
            else:
                sources = len(closed) + 1
                stand_block = closed[0].reshape(total_rows, width) if closed else gain
                pad = [c.reshape(total_rows, width) for c in closed] + [stand_block] * (4 - len(closed))
                (out,) = _input_norm_kernel(False)(
                    inputs=[*pad, partial.reshape(total_rows, width), query.reshape(width), gain],
                    template=[
                        ("T16", stream),
                        ("PT", partial.dtype),
                        ("D", width),
                        ("S", sources),
                        ("TPG", tpg),
                        ("EPS", _f32_bits(eps)),
                        ("SCALE", _f32_bits(width ** -0.5)),
                    ],
                    grid=(total_rows * tpg, 1, 1),
                    threadgroup=(tpg, 1, 1),
                    output_shapes=[(total_rows, width)],
                    output_dtypes=[stream],
                )
            _count(f"{where}.ours")
            return out.reshape(partial.shape)
    from ..launch_limits import GroupRefused
    from .read import read

    try:
        (out,) = read(partial, closed, query, eps, mode=0, gains=[gain], f32_stand_in=stand_in)
    except GroupRefused:  # issue #706: the read's thread group is above this GPU's limit for its pipeline
        _count(f"{where}.mlx.threadgroup")
        return None
    _count(f"{where}.ours")
    return out.reshape(partial.shape)


# --- fused single-launch k_sconv + v_sconv + heads (static sliding & dynamic global) -----------------

_CONV_HEADS_BODY = """
    // Single-launch k_sconv + v_sconv + Q/Rel/K L2 clips + V RMS norm + global tau + 3-row tails.
    // Grid: x = ceil(rows / (NSG * RB)) * (NSG * 32) threads, y = QH + 2 * KH head slots.
    // Threadgroup: (NSG * 32, 1, 1) = 128 threads (4 simdgroups).
    // Each simdgroup slides across RB consecutive rows of one head slot: loads weights/scales once,
    // reads only 1 new row of k_lin/v_lin per step (4x fewer loads), keeps k_conv/v_conv strictly in
    // registers (zero intermediate DRAM round-trip), reads strided projection slices directly (zero
    // hidden MLX copies), and writes fresh float32 conv tails on the final row.
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r0 = (threadgroup_position_in_grid.x * uint(NSG) + sg) * uint(RB);
    const uint slot = threadgroup_position_in_grid.y;
    const uint rows = uint(qlin_shape[0]);
    if (r0 >= rows) {
        return;
    }
    if (!GLOBAL) {
        (void)offset;
    }
    if (!HAS_KPREV) {
        (void)kprev;
        (void)kprev_strides;
    }
    if (!HAS_VPREV) {
        (void)vprev;
        (void)vprev_strides;
    }

    if (slot < uint(QH)) {
        const uint h = slot;
        const int64_t qs0 = qlin_strides[0];
        const int64_t qs1 = qlin_strides[1];
        const int64_t rs0 = rlin_strides[0];
        const int64_t rs1 = rlin_strides[1];
        const float4 qscale_v = mtplx_load4_f32(qscale, h * uint(HD) + lane * 4u);
        const float qk_lim = as_type<float>(uint(QK_LIMIT));
        const float rel_lim = as_type<float>(uint(REL_LIMIT));
        const float clip_eps = as_type<float>(uint(CLIP_EPS));
        const uint q_col = h * uint(HD) + lane * 4u;
        for (uint step = 0u; step < uint(RB); ++step) {
            const uint r = r0 + step;
            if (r >= rows) {
                break;
            }
            float tau = 1.0f;
            if (GLOBAL) {
                const float place = static_cast<float>(int(offset[0]) + int(r) + 1);
                const float over = place / as_type<float>(uint(LOG_FLOOR));
                const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
                tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
            }
            const float4 ql = mtplx_load4_strided_f32(qlin, size_t(r) * size_t(qs0), q_col, qs1);
            float v4[4];
            float part = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                v4[j] = ql[j] * qscale_v[j];
                const float squared = v4[j] * v4[j];
                part = squared + part;
            }
            const float length = metal::precise::sqrt(simd_sum(part));
            const float ratio = qk_lim / (length + clip_eps);
            const float factor = (1.0f < ratio) ? 1.0f : ratio;
            vec<T, 4> q_out;
            for (uint j = 0u; j < 4u; ++j) {
                T y = static_cast<T>(v4[j] * factor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                q_out[j] = y;
            }
            *reinterpret_cast<device vec<T, 4>*>(q + (size_t(r) * uint(QH) + h) * uint(HD) + lane * 4u) = q_out;
            if (lane == 0u) {
                float rv[RD];
                float total = 0.0f;
                const size_t r_base = size_t(r) * size_t(rs0);
                for (uint j = 0u; j < uint(RD); ++j) {
                    rv[j] = static_cast<float>(rlin[r_base + size_t(h * uint(RD) + j) * size_t(rs1)])
                            * static_cast<float>(rscale[h * uint(RD) + j]);
                    const float squared = rv[j] * rv[j];
                    total = squared + total;
                }
                const float rlength = metal::precise::sqrt(total);
                const float rratio = rel_lim / (rlength + clip_eps);
                const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
                for (uint j = 0u; j < uint(RD); ++j) {
                    T y = static_cast<T>(rv[j] * rfactor);
                    if (GLOBAL) {
                        y = static_cast<T>(static_cast<float>(y) * tau);
                    }
                    rel[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
                }
            }
        }
        return;
    }

    constexpr uint keep = uint(SIZE) - 1u;
    const float div = as_type<float>(uint(DIVISOR));

    if (slot < uint(QH + KH)) {
        const uint h = slot - uint(QH);
        const uint c0 = h * uint(HD) + lane * 4u;
        const int64_t ks0 = klin_strides[0];
        const int64_t ks1 = klin_strides[1];
        float4 w[SIZE];
        MtplxLoadConvW4<uint(SIZE)>::load(kw, kw_strides[0], kw_strides[1], c0, w);

        float4 hist[SIZE];
        for (uint j = 0u; j < keep; ++j) {
            const uint i = r0 + j;
            if (i < keep) {
                if (HAS_KPREV) {
                    hist[j] = mtplx_load4_strided_f32(
                        kprev, size_t(i) * size_t(kprev_strides[0]), c0, kprev_strides[1]);
                } else {
                    hist[j] = float4(0.0f);
                }
            } else {
                hist[j] = mtplx_load4_strided_f32(klin, size_t(i - keep) * size_t(ks0), c0, ks1);
            }
        }

        const float qk_lim = as_type<float>(uint(QK_LIMIT));
        const float clip_eps = as_type<float>(uint(CLIP_EPS));
        for (uint step = 0u; step < uint(RB); ++step) {
            const uint r = r0 + step;
            if (r >= rows) {
                break;
            }
            hist[keep] = mtplx_load4_strided_f32(klin, size_t(r) * size_t(ks0), c0, ks1);
            float4 acc = float4(0.0f);
            /*K_CONV_ACC*/
            float v4[4];
            float part = 0.0f;
            for (uint e = 0u; e < 4u; ++e) {
                const float total = hist[keep][e] + acc[e];
                const float value = total / div;
                const float kc_val = static_cast<float>(static_cast<T>(value));
                v4[e] = kc_val;
                const float squared = kc_val * kc_val;
                part = squared + part;
            }
            const float length = metal::precise::sqrt(simd_sum(part));
            const float ratio = qk_lim / (length + clip_eps);
            const float factor = (1.0f < ratio) ? 1.0f : ratio;
            const vec<T, 4> k_out(
                static_cast<T>(v4[0] * factor),
                static_cast<T>(v4[1] * factor),
                static_cast<T>(v4[2] * factor),
                static_cast<T>(v4[3] * factor));
            *reinterpret_cast<device vec<T, 4>*>(k + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = k_out;
            if (r + 1u == rows) {
                for (uint tr = 0u; tr < keep; ++tr) {
                    *reinterpret_cast<device float4*>(ktail + size_t(tr) * uint(KH * HD) + c0) = hist[tr + 1u];
                }
            }
            for (uint j = 0u; j < keep; ++j) {
                hist[j] = hist[j + 1u];
            }
        }
    } else {
        const uint h = slot - uint(QH + KH);
        const uint c0 = h * uint(HD) + lane * 4u;
        const int64_t vs0 = vlin_strides[0];
        const int64_t vs1 = vlin_strides[1];
        float4 w[SIZE];
        MtplxLoadConvW4<uint(SIZE)>::load(vw, vw_strides[0], vw_strides[1], c0, w);

        float4 hist[SIZE];
        for (uint j = 0u; j < keep; ++j) {
            const uint i = r0 + j;
            if (i < keep) {
                if (HAS_VPREV) {
                    hist[j] = mtplx_load4_strided_f32(
                        vprev, size_t(i) * size_t(vprev_strides[0]), c0, vprev_strides[1]);
                } else {
                    hist[j] = float4(0.0f);
                }
            } else {
                hist[j] = mtplx_load4_strided_f32(vlin, size_t(i - keep) * size_t(vs0), c0, vs1);
            }
        }

        const float norm_eps = as_type<float>(uint(NORM_EPS));
        for (uint step = 0u; step < uint(RB); ++step) {
            const uint r = r0 + step;
            if (r >= rows) {
                break;
            }
            hist[keep] = mtplx_load4_strided_f32(vlin, size_t(r) * size_t(vs0), c0, vs1);
            float4 acc = float4(0.0f);
            /*V_CONV_ACC*/
            float v4[4];
            float sum_sq = 0.0f;
            for (uint e = 0u; e < 4u; ++e) {
                const float total = hist[keep][e] + acc[e];
                const float value = total / div;
                const float vc_val = static_cast<float>(static_cast<T>(value));
                v4[e] = vc_val;
                sum_sq += vc_val * vc_val;
            }
            const float inverse = VNORM
                ? metal::precise::rsqrt(simd_sum(sum_sq) / float(HD) + norm_eps)
                : 1.0f;
            const vec<T, 4> v_out(
                VNORM ? static_cast<T>(v4[0] * inverse) : static_cast<T>(v4[0]),
                VNORM ? static_cast<T>(v4[1] * inverse) : static_cast<T>(v4[1]),
                VNORM ? static_cast<T>(v4[2] * inverse) : static_cast<T>(v4[2]),
                VNORM ? static_cast<T>(v4[3] * inverse) : static_cast<T>(v4[3]));
            *reinterpret_cast<device vec<T, 4>*>(v + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = v_out;
            if (r + 1u == rows) {
                for (uint tr = 0u; tr < keep; ++tr) {
                    *reinterpret_cast<device float4*>(vtail + size_t(tr) * uint(KH * HD) + c0) = hist[tr + 1u];
                }
            }
            for (uint j = 0u; j < keep; ++j) {
                hist[j] = hist[j + 1u];
            }
        }
    }
"""

_STATIC_CONV_ACC = """
            if (FORM == 0) {
                for (uint j = 0u; j < uint(SIZE); ++j) {
                    for (uint e = 0u; e < 4u; ++e) {
                        acc[e] += hist[j][e] * w[j][e];
                    }
                }
            } else {
                for (uint j = 0u; j < uint(SIZE); ++j) {
                    for (uint e = 0u; e < 4u; ++e) {
                        acc[e] = metal::fma(hist[j][e], w[j][e], acc[e]);
                    }
                }
            }
"""


def _dynamic_conv_acc(chg_name: str) -> str:
    return f"""
            // Newest tap first, each op in its own statement matching Convolution.__call__.
            for (uint lag = 0u; lag < uint(SIZE); ++lag) {{
                const float chg = static_cast<float>({chg_name}[(size_t(r) * uint(KH) + h) * uint(SIZE) + lag]);
                for (uint e = 0u; e < 4u; ++e) {{
                    const float coeff = w[lag][e] + chg;
                    const float prod = hist[keep - lag][e] * coeff;
                    acc[e] = acc[e] + prod;
                }}
            }}
"""


def conv_heads_source(dynamic: bool) -> str:
    """Metal kernel body for ``mtplx_inkling_prompt_conv_heads`` (static or dynamic)."""
    k_acc = _dynamic_conv_acc("kchg") if dynamic else _STATIC_CONV_ACC
    v_acc = _dynamic_conv_acc("vchg") if dynamic else _STATIC_CONV_ACC
    return _CONV_HEADS_BODY.replace("/*K_CONV_ACC*/", k_acc).replace("/*V_CONV_ACC*/", v_acc)


@lru_cache(maxsize=2)
def _conv_heads_kernel(dynamic: bool):
    inputs = ["qlin", "rlin", "klin", "vlin", "kprev", "vprev", "kw", "vw"]
    if dynamic:
        inputs += ["kchg", "vchg"]
    inputs += ["qscale", "rscale", "offset"]
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_conv_heads_dynamic" if dynamic else "mtplx_inkling_prompt_conv_heads_static",
        input_names=inputs,
        output_names=["q", "rel", "k", "v", "ktail", "vtail"],
        header=_COMMON_HEADER,
        source=conv_heads_source(dynamic),
        ensure_row_contiguous=False,
    )


def _offset_input(offset):
    # Preserve the bound scalar on a prompt tape. int(offset) would freeze its first position.
    if isinstance(offset, mx.array) and offset.ndim == 0 and offset.dtype == mx.int32:
        return offset.reshape(1)
    return mx.array([int(offset)], dtype=mx.int32)


def conv_heads(layer, q_lin, r_lin, k_lin, v_lin, k_input, v_input, conv, offset):
    """Fused single-launch ``k_sconv + v_sconv + heads`` for single-batch prompt chunks (both static
    sliding and dynamic global layers).

    Returns ``(q, rel, k, v, k_tail, v_tail)`` with ``q`` ``(1, W, QH, HD)``, ``rel`` ``(1, W, QH, RD)``,
    ``k``/``v`` ``(1, W, KH, HD)``, and fresh float32 conv tails ``(1, SIZE - 1, KH * HD)``; or ``None``
    when this call is not served (counted).
    """
    if not conv_heads_enabled() or not enabled():
        _count("conv_heads.mlx.disabled")
        return None
    if (
        q_lin.ndim != 3
        or r_lin.ndim != 3
        or k_lin.ndim != 3
        or v_lin.ndim != 3
        or q_lin.shape[0] != 1
    ):
        _count("conv_heads.mlx.shape")
        return None
    rows = q_lin.shape[1]
    if rows < min_rows():
        _count("conv_heads.mlx.rows")
        return None
    if r_lin.shape[:2] != (1, rows) or k_lin.shape[:2] != (1, rows) or v_lin.shape[:2] != (1, rows):
        _count("conv_heads.mlx.shape")
        return None
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        _count("conv_heads.mlx.cpu")
        return None
    if isinstance(offset, mx.array) and offset.ndim > 0:
        _count("conv_heads.mlx.offset")
        return None
    if (
        not _stream_dtype_ok(q_lin.dtype)
        or r_lin.dtype != q_lin.dtype
        or k_lin.dtype != q_lin.dtype
        or v_lin.dtype != q_lin.dtype
        or layer.q_scale.dtype != q_lin.dtype
        or layer.r_scale.dtype != q_lin.dtype
    ):
        _count("conv_heads.mlx.stream_dtype")
        return None

    cfg = layer.cfg
    q_heads, head_dim = layer.q_scale.shape
    rel_dim = layer.r_scale.shape[1]
    kv_heads = k_lin.shape[-1] // head_dim if head_dim else 0
    kv_width = kv_heads * head_dim
    if (
        head_dim != 128
        or kv_heads <= 0
        or not (0 < rel_dim <= 64)
        or q_lin.shape[-1] != q_heads * head_dim
        or r_lin.shape[-1] != q_heads * rel_dim
        or k_lin.shape[-1] != kv_width
        or v_lin.shape[-1] != kv_width
    ):
        _count("conv_heads.mlx.geometry")
        return None

    conv0, conv1 = layer.convs[0], layer.convs[1]
    size = conv0.size
    if (
        conv1.size != size
        or size < 2
        or (conv0.dynamic is None) != (conv1.dynamic is None)
        or conv0.weight.ndim != 2
        or conv1.weight.ndim != 2
        or conv0.weight.dtype != mx.float32
        or conv1.weight.dtype != mx.float32
        or conv0.weight.shape != (size, kv_width)
        or conv1.weight.shape != (size, kv_width)
    ):
        _count("conv_heads.mlx.conv_geometry")
        return None

    k_prev, v_prev = conv[0], conv[1]
    if k_prev is not None and (
        k_prev.ndim != 3 or k_prev.dtype != mx.float32 or k_prev.shape != (1, size - 1, kv_width)
    ):
        _count("conv_heads.mlx.tail")
        return None
    if v_prev is not None and (
        v_prev.ndim != 3 or v_prev.dtype != mx.float32 or v_prev.shape != (1, size - 1, kv_width)
    ):
        _count("conv_heads.mlx.tail")
        return None

    from .. import short_conv as sc

    if sc._route() != "candidate":
        _count("conv_heads.mlx.conv_route")
        return None

    dynamic = conv0.dynamic is not None
    if dynamic:
        if (
            k_input is None
            or v_input is None
            or k_input.ndim != 3
            or v_input.ndim != 3
            or k_input.shape[:2] != (1, rows)
            or v_input.shape[:2] != (1, rows)
        ):
            _count("conv_heads.mlx.drive")
            return None
        d0_rows = conv0.dynamic.codes.shape[0] if hasattr(conv0.dynamic, "codes") else conv0.dynamic.shape[0]
        d1_rows = conv1.dynamic.codes.shape[0] if hasattr(conv1.dynamic, "codes") else conv1.dynamic.shape[0]
        if d0_rows != kv_heads * size or d1_rows != kv_heads * size:
            _count("conv_heads.mlx.conv_dynamic")
            return None
        from ..model import linear as model_linear

        k_change = model_linear(k_input, conv0.dynamic)
        v_change = model_linear(v_input, conv1.dynamic)
        if (
            k_change.shape != (1, rows, kv_heads * size)
            or v_change.shape != (1, rows, kv_heads * size)
            or k_change.dtype != v_change.dtype
            or k_change.dtype not in _ALL_FLOAT_TYPES
        ):
            _count("conv_heads.mlx.conv_dynamic")
            return None
        form = 0
    else:
        form_name = sc._proven(q_lin.dtype, None, kv_width, 1, size)
        if form_name not in sc.FORMS:
            _count("conv_heads.mlx.unproven")
            return None
        form = sc.FORMS.index(form_name)
        k_change = v_change = None

    glob = not layer.sliding
    template = [
        ("T", q_lin.dtype),
        ("QH", q_heads),
        ("KH", kv_heads),
        ("HD", head_dim),
        ("RD", rel_dim),
        ("SIZE", size),
        ("RB", _CONV_HEADS_RB),
        ("NSG", _CONV_HEADS_NSG),
        ("GLOBAL", glob),
        ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
        ("HAS_KPREV", k_prev is not None),
        ("HAS_VPREV", v_prev is not None),
        ("FORM", form),
        ("DIVISOR", _divisor_bits(size, dynamic)),
        ("QK_LIMIT", _f32_bits(cfg["qk_l2_clip_threshold"])),
        ("REL_LIMIT", _f32_bits(cfg["rel_l2_clip_threshold"])),
        ("CLIP_EPS", _f32_bits(1e-6)),
        ("NORM_EPS", _f32_bits(layer.eps)),
        ("LOG_FLOOR", _f32_bits(cfg["log_scaling_n_floor"])),
        ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
    ]
    # Use zero-copy 2D [0] views so non-contiguous slices of joined projections never trigger MLX copies.
    inputs = [
        q_lin[0],
        r_lin[0],
        k_lin[0],
        v_lin[0],
        conv0.weight if k_prev is None else k_prev[0],
        conv1.weight if v_prev is None else v_prev[0],
        conv0.weight,
        conv1.weight,
    ]
    if dynamic:
        inputs += [k_change[0], v_change[0]]
    inputs += [layer.q_scale, layer.r_scale, _offset_input(offset)]

    slots = q_heads + 2 * kv_heads
    rows_per_tg = _CONV_HEADS_NSG * _CONV_HEADS_RB
    row_tgs = -(-rows // rows_per_tg)
    tpg = _CONV_HEADS_NSG * 32
    q, rel, k, v, ktail, vtail = _conv_heads_kernel(dynamic)(
        inputs=inputs,
        template=template,
        grid=(row_tgs * tpg, slots, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[
            (rows, q_heads, head_dim),
            (rows, q_heads, rel_dim),
            (rows, kv_heads, head_dim),
            (rows, kv_heads, head_dim),
            (size - 1, kv_width),
            (size - 1, kv_width),
        ],
        output_dtypes=[q_lin.dtype, q_lin.dtype, q_lin.dtype, q_lin.dtype, mx.float32, mx.float32],
    )
    _count("conv_heads.ours." + ("global" if glob else "window"))
    return (
        q.reshape(1, rows, q_heads, head_dim),
        rel.reshape(1, rows, q_heads, rel_dim),
        k.reshape(1, rows, kv_heads, head_dim),
        v.reshape(1, rows, kv_heads, head_dim),
        ktail.reshape(1, size - 1, kv_width),
        vtail.reshape(1, size - 1, kv_width),
    )


# --- vectorized static short_conv (+ optional residual) for prompt chunks (slots 2 & 3) --------------

_SHORT_CONV_BODY = """
    // Coalesced vec<T,4>/float4 sliding-window static short convolution (+ optional residual add)
    // and fresh float32 3-row tail in one launch.
    // Each thread owns 4 consecutive channels c0..c0+3 and slides across RB consecutive rows:
    // weights loaded once via aligned float4 (both col-major [1,4] and row-major [W,1]), 1 vec4
    // load of x per row (4x fewer loads than scalar), coalesced vec<U,4> stores, 128 threads/TG.
    const uint col4 = thread_position_in_grid.x;
    const uint width = uint(x_shape[1]);
    const uint w4 = width >> 2u;
    const uint rows = uint(x_shape[0]);
    const uint r0 = thread_position_in_grid.y * uint(RB);
    if (col4 >= w4 || r0 >= rows) {
        return;
    }
    const uint c0 = col4 << 2u;
    constexpr uint keep = uint(SIZE) - 1u;
    const int64_t xs0 = x_strides[0];
    const int64_t xs1 = x_strides[1];

    float4 w[SIZE];
    MtplxLoadConvW4<uint(SIZE)>::load(weight, weight_strides[0], weight_strides[1], c0, w);

    float4 hist[SIZE];
    if (!HAS_PREV) {
        (void)prev;
        (void)prev_strides;
    }
    for (uint j = 0u; j < keep; ++j) {
        const uint i = r0 + j;
        if (i < keep) {
            if (HAS_PREV) {
                hist[j] = mtplx_load4_strided_f32(
                    prev, size_t(i) * size_t(prev_strides[0]), c0, prev_strides[1]);
            } else {
                hist[j] = float4(0.0f);
            }
        } else {
            hist[j] = mtplx_load4_strided_f32(x, size_t(i - keep) * size_t(xs0), c0, xs1);
        }
    }

    const float div = as_type<float>(uint(DIVISOR));
    for (uint step = 0u; step < uint(RB); ++step) {
        const uint r = r0 + step;
        if (r >= rows) {
            break;
        }
        hist[keep] = mtplx_load4_strided_f32(x, size_t(r) * size_t(xs0), c0, xs1);
        float4 acc = float4(0.0f);
        if (FORM == 0) {
            for (uint j = 0u; j < uint(SIZE); ++j) {
                for (uint e = 0u; e < 4u; ++e) {
                    acc[e] += hist[j][e] * w[j][e];
                }
            }
        } else {
            for (uint j = 0u; j < uint(SIZE); ++j) {
                for (uint e = 0u; e < 4u; ++e) {
                    acc[e] = metal::fma(hist[j][e], w[j][e], acc[e]);
                }
            }
        }
        vec<U, 4> out_v;
        /*SHORT_CONV_OUT*/
        *reinterpret_cast<device vec<U, 4>*>(out + size_t(r) * size_t(width) + size_t(c0)) = out_v;
        if (r + 1u == rows) {
            for (uint tr = 0u; tr < keep; ++tr) {
                *reinterpret_cast<device float4*>(tail + size_t(tr) * size_t(width) + size_t(c0)) = hist[tr + 1u];
            }
        }
        for (uint j = 0u; j < keep; ++j) {
            hist[j] = hist[j + 1u];
        }
    }
"""

_SHORT_CONV_PLAIN_OUT = """
        for (uint e = 0u; e < 4u; ++e) {
            const float total = hist[keep][e] + acc[e];
            const float value = total / div;
            out_v[e] = static_cast<U>(static_cast<T>(value));
        }
"""

_SHORT_CONV_RESIDUAL_OUT = """
        float4 add_v = float4(0.0f);
        if (HAS_ADD) {
            add_v = mtplx_load4_strided_f32(add, size_t(r) * size_t(add_strides[0]), c0, add_strides[1]);
        } else {
            (void)add;
            (void)add_strides;
        }
        for (uint e = 0u; e < 4u; ++e) {
            const float total = hist[keep][e] + acc[e];
            const float value = total / div;
            float joined = static_cast<float>(static_cast<T>(value));
            if (HAS_ADD) {
                joined = joined + add_v[e];
            }
            out_v[e] = static_cast<U>(joined);
        }
"""


def short_conv_source(residual: bool) -> str:
    """Metal kernel body for vectorized prompt static short convolution (+ optional residual)."""
    return _SHORT_CONV_BODY.replace(
        "/*SHORT_CONV_OUT*/", _SHORT_CONV_RESIDUAL_OUT if residual else _SHORT_CONV_PLAIN_OUT
    )


@lru_cache(maxsize=2)
def _short_conv_kernel(residual: bool):
    inputs = ["x", "prev", "weight"] + (["add"] if residual else [])
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_short_conv_residual" if residual else "mtplx_inkling_prompt_short_conv",
        input_names=inputs,
        output_names=["out", "tail"],
        header=_COMMON_HEADER,
        source=short_conv_source(residual),
        ensure_row_contiguous=False,
    )


def short_conv(x, prev, weight, add=None, out_dtype=None):
    """Vectorized single-batch static prompt short convolution (+ optional residual step) and fresh
    float32 3-row tail in one launch, or ``None`` when not served (counted).

    Matches ``model.Convolution.__call__`` bit-for-bit on BF16 and FP16 streams.
    """
    if not short_conv_enabled() or not enabled():
        _count("short_conv.mlx.disabled")
        return None
    if x.ndim != 3 or x.shape[0] != 1:
        _count("short_conv.mlx.shape")
        return None
    rows, width = x.shape[1], x.shape[2]
    if rows < min_rows():
        _count("short_conv.mlx.rows")
        return None
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        _count("short_conv.mlx.cpu")
        return None
    if x.dtype not in _STREAM_TYPES:
        _count("short_conv.mlx.stream_dtype")
        return None
    if width <= 0 or width % 4 != 0:
        _count("short_conv.mlx.width")
        return None
    if weight.ndim != 2 or weight.dtype != mx.float32 or weight.shape[0] < 2 or weight.shape[1] != width:
        _count("short_conv.mlx.weight")
        return None
    size = weight.shape[0]
    if prev is not None and (
        prev.ndim != 3 or prev.dtype != mx.float32 or prev.shape != (1, size - 1, width)
    ):
        _count("short_conv.mlx.tail")
        return None
    residual = out_dtype is not None
    if residual:
        if out_dtype not in _ALL_FLOAT_TYPES:
            _count("short_conv.mlx.residual")
            return None
        if add is not None and (add.shape != x.shape or add.dtype not in _ALL_FLOAT_TYPES):
            _count("short_conv.mlx.residual")
            return None

    from .. import short_conv as sc

    if sc._route() != "candidate":
        _count("short_conv.mlx.conv_route")
        return None
    form_name = sc._proven(x.dtype, None, width, 1, size)
    if form_name not in sc.FORMS:
        _count("short_conv.mlx.unproven")
        return None
    form = sc.FORMS.index(form_name)

    target_dtype = out_dtype if residual else x.dtype
    template = [
        ("T", x.dtype),
        ("U", target_dtype),
        ("SIZE", size),
        ("RB", _SHORT_CONV_RB),
        ("HAS_PREV", prev is not None),
        ("FORM", form),
        ("DIVISOR", _divisor_bits(size, False)),
    ]
    inputs = [x[0], weight if prev is None else prev[0], weight]
    if residual:
        template.append(("HAS_ADD", add is not None))
        inputs.append(x[0] if add is None else add[0])

    w4 = width // 4
    col_tgs = -(-w4 // _SHORT_CONV_TX)
    row_tgs = -(-rows // (_SHORT_CONV_TY * _SHORT_CONV_RB))
    out, tail = _short_conv_kernel(residual)(
        inputs=inputs,
        template=template,
        grid=(col_tgs * _SHORT_CONV_TX, row_tgs * _SHORT_CONV_TY, 1),
        threadgroup=(_SHORT_CONV_TX, _SHORT_CONV_TY, 1),
        output_shapes=[(rows, width), (size - 1, width)],
        output_dtypes=[target_dtype, mx.float32],
    )
    _count("short_conv.ours.residual" if residual else "short_conv.ours")
    return out.reshape(1, rows, width), tail.reshape(1, size - 1, width)


# --- the visit's head step: query, relative and key clips, the value norm, the position scale ----------

HEADS = """
    // T: the stream's type; QH query heads, KH key heads, HD head width, RD relative width;
    // GLOBAL: the position scale applies; VNORM: the values are normed. One simdgroup a row
    // and head slot (query heads, then key heads, then value heads); lane l owns columns 4l .. 4l + 3.
    // Reads strided projection slices directly (ensure_row_contiguous=False) with coalesced vec4 I/O.
    const uint lane = thread_index_in_simdgroup;
    const uint per_group = threads_per_threadgroup.x / 32u;
    const uint unit = threadgroup_position_in_grid.x * per_group + simdgroup_index_in_threadgroup;
    const uint slots = uint(QH + 2 * KH);
    const uint rows = uint(qlin_shape[0]);
    if (unit >= rows * slots) {
        return;
    }
    const uint r = unit / slots;
    const uint slot = unit % slots;
    float tau = 1.0f;
    if (GLOBAL) {
        // the prompt path's arange(rows) + offset + 1 in int32, over the floor, at least 1, its log
        const float place = static_cast<float>(int(offset[0]) + int(r) + 1);
        const float over = place / as_type<float>(uint(LOG_FLOOR));
        const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
        tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
    } else {
        (void)offset;
    }
    if (slot < uint(QH + KH)) {
        // A clipped head: (scaled) values, their squares summed four a lane then across the simdgroup (the
        // library's row reduction over 128), precise square root, the limit over it, at most one.
        const bool query = slot < uint(QH);
        const uint h = query ? slot : slot - uint(QH);
        float4 raw;
        if (query) {
            const float4 ql = mtplx_load4_strided_f32(
                qlin, size_t(r) * size_t(qlin_strides[0]), h * uint(HD) + lane * 4u, qlin_strides[1]);
            const float4 qs = mtplx_load4_f32(qscale, h * uint(HD) + lane * 4u);
            raw = ql * qs;
        } else {
            raw = mtplx_load4_strided_f32(
                kc, size_t(r) * size_t(kc_strides[0]), h * uint(HD) + lane * 4u, kc_strides[1]);
        }
        float v4[4];
        float part = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            v4[j] = raw[j];
            const float squared = v4[j] * v4[j];
            part = squared + part;
        }
        const float length = metal::precise::sqrt(simd_sum(part));
        const float ratio = as_type<float>(uint(QK_LIMIT)) / (length + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        vec<T, 4> out_v;
        for (uint j = 0u; j < 4u; ++j) {
            T y = static_cast<T>(v4[j] * factor);
            if (query) {
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
            }
            out_v[j] = y;
        }
        if (query) {
            *reinterpret_cast<device vec<T, 4>*>(q + (size_t(r) * uint(QH) + h) * uint(HD) + lane * 4u) = out_v;
        } else {
            *reinterpret_cast<device vec<T, 4>*>(k + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = out_v;
        }
        if (query && lane == 0u) {
            // The relative head (RD wide): one thread sums its squares in order (the library's small row).
            float rv[RD];
            float total = 0.0f;
            const size_t r_base = size_t(r) * size_t(rlin_strides[0]);
            const size_t r_cs = size_t(rlin_strides[1]);
            for (uint j = 0u; j < uint(RD); ++j) {
                rv[j] = static_cast<float>(rlin[r_base + size_t(h * uint(RD) + j) * r_cs])
                        * static_cast<float>(rscale[h * uint(RD) + j]);
                const float squared = rv[j] * rv[j];
                total = squared + total;
            }
            const float rlength = metal::precise::sqrt(total);
            const float rratio = as_type<float>(uint(REL_LIMIT)) / (rlength + as_type<float>(uint(CLIP_EPS)));
            const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
            for (uint j = 0u; j < uint(RD); ++j) {
                T y = static_cast<T>(rv[j] * rfactor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                rel[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
            }
        }
    } else {
        // A value head: its root mean square over 128 (four a lane fused-added from zero, then the simdgroup),
        // precise reciprocal square root, or the values as they are.
        const uint h = slot - uint(QH + KH);
        const float4 raw = mtplx_load4_strided_f32(
            vc, size_t(r) * size_t(vc_strides[0]), h * uint(HD) + lane * 4u, vc_strides[1]);
        float v4[4];
        float acc = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            v4[j] = raw[j];
            acc += v4[j] * v4[j];
        }
        const float inverse = VNORM
            ? metal::precise::rsqrt(simd_sum(acc) / float(HD) + as_type<float>(uint(NORM_EPS)))
            : 1.0f;
        const vec<T, 4> v_out(
            VNORM ? static_cast<T>(v4[0] * inverse) : static_cast<T>(v4[0]),
            VNORM ? static_cast<T>(v4[1] * inverse) : static_cast<T>(v4[1]),
            VNORM ? static_cast<T>(v4[2] * inverse) : static_cast<T>(v4[2]),
            VNORM ? static_cast<T>(v4[3] * inverse) : static_cast<T>(v4[3]));
        *reinterpret_cast<device vec<T, 4>*>(v + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = v_out;
    }
"""


_heads_kernel_cache = {}


def _heads_kernel():
    kernel = _heads_kernel_cache.get("k")
    if kernel is None:
        kernel = launch_limits.kernel(
            name="mtplx_inkling_prompt_heads",
            input_names=["qlin", "rlin", "kc", "vc", "qscale", "rscale", "offset"],
            output_names=["q", "rel", "k", "v"],
            header=_COMMON_HEADER,
            source=HEADS,
            ensure_row_contiguous=False,
        )
        _heads_kernel_cache["k"] = kernel
    return kernel


def heads(layer, q_lin, r_lin, k_conv, v_conv, offset):
    """The visit's clips, value norm and position scale (``model.Layer.attention`` after its projections
    and convolutions) as one launch, or None when this call is not served (counted). Returns ``q``
    ``(1, W, QH, HD)``, ``rel`` ``(1, W, QH, RD)``, ``k`` and ``v`` ``(1, W, KH, HD)``."""
    cfg = layer.cfg
    rows = q_lin.shape[1]
    q_heads, head_dim = layer.q_scale.shape
    rel_dim = layer.r_scale.shape[1]
    kv_heads = k_conv.shape[-1] // head_dim
    reason = None
    if rows < min_rows():
        reason = "rows"
    elif not enabled():
        reason = "disabled"
    elif not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        reason = "cpu"
    elif (
        not _stream_dtype_ok(q_lin.dtype)
        or k_conv.dtype != q_lin.dtype
        or v_conv.dtype != q_lin.dtype
        or r_lin.dtype != q_lin.dtype
        or layer.q_scale.dtype != q_lin.dtype
        or layer.r_scale.dtype != q_lin.dtype
    ):
        reason = "stream_dtype"
    elif head_dim != 128 or q_lin.shape[-1] != q_heads * head_dim or r_lin.shape[-1] != q_heads * rel_dim:
        reason = "geometry"
    if reason is not None:
        _count(f"heads.mlx.{reason}")
        return None
    glob = not layer.sliding
    template = [
        ("T", q_lin.dtype), ("QH", q_heads), ("KH", kv_heads), ("HD", head_dim), ("RD", rel_dim),
        ("GLOBAL", glob), ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
        ("QK_LIMIT", _f32_bits(cfg["qk_l2_clip_threshold"])), ("REL_LIMIT", _f32_bits(cfg["rel_l2_clip_threshold"])),
        ("CLIP_EPS", _f32_bits(1e-6)), ("NORM_EPS", _f32_bits(layer.eps)),
        ("LOG_FLOOR", _f32_bits(cfg["log_scaling_n_floor"])), ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
    ]
    slots = q_heads + 2 * kv_heads
    per_group = 8
    groups = -(-rows * slots // per_group)
    q, rel, k, v = _heads_kernel()(
        inputs=[q_lin[0], r_lin[0], k_conv[0], v_conv[0],
                layer.q_scale, layer.r_scale, _offset_input(offset)],
        template=template,
        grid=(groups * per_group * 32, 1, 1),
        threadgroup=(per_group * 32, 1, 1),
        output_shapes=[(rows, q_heads, head_dim), (rows, q_heads, rel_dim), (rows, kv_heads, head_dim),
                       (rows, kv_heads, head_dim)],
        output_dtypes=[q_lin.dtype] * 4,
    )
    _count("heads.ours." + ("global" if glob else "window"))
    return (q.reshape(1, rows, q_heads, head_dim), rel.reshape(1, rows, q_heads, rel_dim),
            k.reshape(1, rows, kv_heads, head_dim), v.reshape(1, rows, kv_heads, head_dim))


# --- the output gate ---------------------------------------------------------------------------------

GATE = """
    // x[r, c] = T(float(h[0, head, r, d]) * sigmoid(float(g[0, r, c]))), c = head * HD + d: Layer.attention's
    // `(h.astype(float32) * sigmoid(gate_lin.astype(float32))).astype(h.dtype)` with h read where attend left it
    // (heads first, at its own strides), so neither the transpose's copy nor the casts are written.
    const uint idx = thread_position_in_grid.x;
    const uint rows = uint(g_shape[1]);
    const uint width = uint(QH * HD);
    if (idx >= rows * width)
        return;
    const uint r = idx / width;
    const uint c = idx - r * width;
    const uint head = c / uint(HD);
    const uint d = c - head * uint(HD);
    const float z = float(g[size_t(r) * g_strides[1] + size_t(c) * g_strides[2]]);
    const float y = 1 / (1 + metal::precise::exp(metal::abs(z)));
    const float open = (z < 0) ? y : 1 - y;
    const float value = float(h[size_t(head) * h_strides[1] + size_t(r) * h_strides[2] + size_t(d) * h_strides[3]]);
    x[idx] = static_cast<T>(value * open);
"""

_gate_kernel_cache = {}


def _gate_kernel():
    kernel = _gate_kernel_cache.get("k")
    if kernel is None:
        kernel = launch_limits.kernel(
            name="mtplx_inkling_prompt_output_gate",
            input_names=["h", "g"],
            output_names=["x"],
            source=GATE,
            ensure_row_contiguous=False,
        )
        _gate_kernel_cache["k"] = kernel
    return kernel


def output_gate(h, gate_lin):
    """``(h.transpose(0, 2, 1, 3).reshape(1, rows, -1).astype(float32) * sigmoid(gate_lin.astype(float32)))
    .astype(h.dtype)`` as one launch, ``h`` as attend returns it ``(1, QH, rows, HD)``; or None when this call is
    not served (counted)."""
    reason = None
    if h.ndim != 4 or gate_lin.ndim != 3 or h.shape[0] != 1 or gate_lin.shape[0] != 1:
        reason = "shape"
    elif h.shape[2] < min_rows():
        reason = "rows"
    elif not enabled():
        reason = "disabled"
    elif not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        reason = "cpu"
    elif not _stream_dtype_ok(h.dtype) or gate_lin.dtype != h.dtype:
        reason = "stream_dtype"
    elif gate_lin.shape[1] != h.shape[2] or gate_lin.shape[2] != h.shape[1] * h.shape[3]:
        reason = "geometry"
    if reason is not None:
        _count(f"gate.mlx.{reason}")
        return None
    _, heads_, rows, head_dim = h.shape
    total = rows * heads_ * head_dim
    (x,) = _gate_kernel()(
        inputs=[h, gate_lin],
        template=[("T", h.dtype), ("QH", heads_), ("HD", head_dim)],
        grid=(-(-total // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, heads_ * head_dim)],
        output_dtypes=[h.dtype],
    )
    _count("gate.ours")
    return x


# --- offline Metal 3.1 shader export for CPU-only verification ---------------------------------------


def all_metal_shaders() -> list[tuple[str, str]]:
    """Return standalone Metal 3.1 translation units for every custom kernel in this module.

    Used by offline ``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror`` compilation checks
    without executing any GPU workload.
    """
    preamble = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "using bfloat16_t = bfloat;\n"
        + _COMMON_HEADER
    )
    div_static = _divisor_bits(4, False)
    div_dyn = _divisor_bits(4, True)
    qk_lim = _f32_bits(22.627416997969522)
    rel_lim = _f32_bits(8.0)
    eps_bits = _f32_bits(1e-6)
    floor_bits = _f32_bits(8192.0)
    alpha_bits = _f32_bits(0.1)
    scale_2304 = _f32_bits(2304 ** -0.5)
    scale_128 = _f32_bits(128 ** -0.5)

    shaders: list[tuple[str, str]] = []

    # 1a. mtplx_inkling_prompt_input_norm_noread (192 threads at D=2304, BF16/FP16, PT=T16/float)
    shaders.append((
        "mtplx_inkling_prompt_input_norm_noread",
        preamble + f"""
template <typename T16, typename PT, int D, int TPG, uint EPS>
kernel void mtplx_inkling_prompt_input_norm_noread_impl(
    const device PT* partial [[buffer(0)]],
    const device T16* gain [[buffer(1)]],
    device T16* out [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{INPUT_NORM_NOREAD}
}}
template [[host_name("input_norm_noread_bf16_2304")]] kernel void
mtplx_inkling_prompt_input_norm_noread_impl<bfloat16_t, bfloat16_t, 2304, 192, {eps_bits}u>(
    const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, uint3, uint, uint);
template [[host_name("input_norm_noread_fp16_f32_2304")]] kernel void
mtplx_inkling_prompt_input_norm_noread_impl<half, float, 2304, 192, {eps_bits}u>(
    const device float*, const device half*, device half*, uint3, uint, uint);
""",
    ))

    # 1b. mtplx_inkling_prompt_input_norm (depth-read + norm, S=1/2/5, BF16/FP16, PT=T16/float)
    shaders.append((
        "mtplx_inkling_prompt_input_norm",
        preamble + f"""
template <typename T16, typename PT, int D, int S, int TPG, uint EPS, uint SCALE>
kernel void mtplx_inkling_prompt_input_norm_impl(
    const device T16* c0 [[buffer(0)]],
    const device T16* c1 [[buffer(1)]],
    const device T16* c2 [[buffer(2)]],
    const device T16* c3 [[buffer(3)]],
    const device PT* partial [[buffer(4)]],
    const device float* queries [[buffer(5)]],
    const device T16* gain [[buffer(6)]],
    device T16* out [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{INPUT_NORM}
}}
template [[host_name("input_norm_read_bf16_f32_s5_2304")]] kernel void
mtplx_inkling_prompt_input_norm_impl<bfloat16_t, float, 2304, 5, 256, {eps_bits}u, {scale_2304}u>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device float*, const device float*, const device bfloat16_t*, device bfloat16_t*, uint3, uint, uint);
template [[host_name("input_norm_read_fp16_s2_2304")]] kernel void
mtplx_inkling_prompt_input_norm_impl<half, half, 2304, 2, 256, {eps_bits}u, {scale_2304}u>(
    const device half*, const device half*, const device half*, const device half*,
    const device half*, const device float*, const device half*, device half*, uint3, uint, uint);
template [[host_name("input_norm_read_bf16_s1_128")]] kernel void
mtplx_inkling_prompt_input_norm_impl<bfloat16_t, bfloat16_t, 128, 1, 256, {eps_bits}u, {scale_128}u>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device float*, const device bfloat16_t*, device bfloat16_t*, uint3, uint, uint);
""",
    ))

    # 2a. mtplx_inkling_prompt_conv_heads_static (BF16/FP16, cold/warm, FORM=0/1, VNORM=true/false)
    shaders.append((
        "mtplx_inkling_prompt_conv_heads_static",
        preamble + f"""
template <typename T, int QH, int KH, int HD, int RD, int SIZE, int RB, int NSG,
          bool GLOBAL, bool VNORM, bool HAS_KPREV, bool HAS_VPREV, int FORM,
          uint DIVISOR, uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS,
          uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_prompt_conv_heads_static_impl(
    const device T* qlin [[buffer(0)]],
    const constant int* qlin_shape [[buffer(1)]],
    const constant int64_t* qlin_strides [[buffer(2)]],
    const device T* rlin [[buffer(3)]],
    const constant int64_t* rlin_strides [[buffer(4)]],
    const device T* klin [[buffer(5)]],
    const constant int64_t* klin_strides [[buffer(6)]],
    const device T* vlin [[buffer(7)]],
    const constant int64_t* vlin_strides [[buffer(8)]],
    const device float* kprev [[buffer(9)]],
    const constant int64_t* kprev_strides [[buffer(10)]],
    const device float* vprev [[buffer(11)]],
    const constant int64_t* vprev_strides [[buffer(12)]],
    const device float* kw [[buffer(13)]],
    const constant int64_t* kw_strides [[buffer(14)]],
    const device float* vw [[buffer(15)]],
    const constant int64_t* vw_strides [[buffer(16)]],
    const device T* qscale [[buffer(17)]],
    const device T* rscale [[buffer(18)]],
    const device int* offset [[buffer(19)]],
    device T* q [[buffer(20)]],
    device T* rel [[buffer(21)]],
    device T* k [[buffer(22)]],
    device T* v [[buffer(23)]],
    device float* ktail [[buffer(24)]],
    device float* vtail [[buffer(25)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{conv_heads_source(False)}
}}
template [[host_name("conv_heads_static_bf16_cold")]] kernel void
mtplx_inkling_prompt_conv_heads_static_impl<bfloat16_t, 24, 8, 128, 16, 4, 8, 4, false, true, false, false, 0,
    {div_static}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device float*, device float*, uint3, uint, uint);
template [[host_name("conv_heads_static_fp16_warm_fma")]] kernel void
mtplx_inkling_prompt_conv_heads_static_impl<half, 24, 8, 128, 16, 4, 8, 4, false, false, true, true, 1,
    {div_static}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device half*, const device half*, const device int*,
    device half*, device half*, device half*, device half*,
    device float*, device float*, uint3, uint, uint);
""",
    ))

    # 2b. mtplx_inkling_prompt_conv_heads_dynamic (BF16/FP16, global=true, cold/warm)
    shaders.append((
        "mtplx_inkling_prompt_conv_heads_dynamic",
        preamble + f"""
template <typename T, typename CT, int QH, int KH, int HD, int RD, int SIZE, int RB, int NSG,
          bool GLOBAL, bool VNORM, bool HAS_KPREV, bool HAS_VPREV, int FORM,
          uint DIVISOR, uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS,
          uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_prompt_conv_heads_dynamic_impl(
    const device T* qlin [[buffer(0)]],
    const constant int* qlin_shape [[buffer(1)]],
    const constant int64_t* qlin_strides [[buffer(2)]],
    const device T* rlin [[buffer(3)]],
    const constant int64_t* rlin_strides [[buffer(4)]],
    const device T* klin [[buffer(5)]],
    const constant int64_t* klin_strides [[buffer(6)]],
    const device T* vlin [[buffer(7)]],
    const constant int64_t* vlin_strides [[buffer(8)]],
    const device float* kprev [[buffer(9)]],
    const constant int64_t* kprev_strides [[buffer(10)]],
    const device float* vprev [[buffer(11)]],
    const constant int64_t* vprev_strides [[buffer(12)]],
    const device float* kw [[buffer(13)]],
    const constant int64_t* kw_strides [[buffer(14)]],
    const device float* vw [[buffer(15)]],
    const constant int64_t* vw_strides [[buffer(16)]],
    const device CT* kchg [[buffer(17)]],
    const device CT* vchg [[buffer(18)]],
    const device T* qscale [[buffer(19)]],
    const device T* rscale [[buffer(20)]],
    const device int* offset [[buffer(21)]],
    device T* q [[buffer(22)]],
    device T* rel [[buffer(23)]],
    device T* k [[buffer(24)]],
    device T* v [[buffer(25)]],
    device float* ktail [[buffer(26)]],
    device float* vtail [[buffer(27)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{conv_heads_source(True)}
}}
template [[host_name("conv_heads_dynamic_bf16_warm")]] kernel void
mtplx_inkling_prompt_conv_heads_dynamic_impl<bfloat16_t, bfloat16_t, 24, 8, 128, 16, 4, 8, 4, true, true, true, true, 0,
    {div_dyn}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device float*, device float*, uint3, uint, uint);
template [[host_name("conv_heads_dynamic_fp16_cold")]] kernel void
mtplx_inkling_prompt_conv_heads_dynamic_impl<half, half, 24, 8, 128, 16, 4, 8, 4, true, true, false, false, 0,
    {div_dyn}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device half*, const device half*,
    const device half*, const device half*, const device int*,
    device half*, device half*, device half*, device half*,
    device float*, device float*, uint3, uint, uint);
""",
    ))

    # 3a. mtplx_inkling_prompt_short_conv (plain)
    shaders.append((
        "mtplx_inkling_prompt_short_conv",
        preamble + f"""
template <typename T, typename U, int SIZE, int RB, bool HAS_PREV, int FORM, uint DIVISOR>
kernel void mtplx_inkling_prompt_short_conv_impl(
    const device T* x [[buffer(0)]],
    const constant int* x_shape [[buffer(1)]],
    const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]],
    const constant int64_t* prev_strides [[buffer(4)]],
    const device float* weight [[buffer(5)]],
    const constant int64_t* weight_strides [[buffer(6)]],
    device U* out [[buffer(7)]],
    device float* tail [[buffer(8)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{short_conv_source(False)}
}}
template [[host_name("short_conv_bf16_cold")]] kernel void
mtplx_inkling_prompt_short_conv_impl<bfloat16_t, bfloat16_t, 4, 8, false, 0, {div_static}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device bfloat16_t*, device float*, uint3);
template [[host_name("short_conv_fp16_warm_fma")]] kernel void
mtplx_inkling_prompt_short_conv_impl<half, half, 4, 8, true, 1, {div_static}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device half*, device float*, uint3);
""",
    ))

    # 3b. mtplx_inkling_prompt_short_conv_residual (slots 2 & 3: boundary & non-boundary)
    shaders.append((
        "mtplx_inkling_prompt_short_conv_residual",
        preamble + f"""
template <typename T, typename A, typename U, int SIZE, int RB, bool HAS_PREV, int FORM,
          uint DIVISOR, bool HAS_ADD>
kernel void mtplx_inkling_prompt_short_conv_residual_impl(
    const device T* x [[buffer(0)]],
    const constant int* x_shape [[buffer(1)]],
    const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]],
    const constant int64_t* prev_strides [[buffer(4)]],
    const device float* weight [[buffer(5)]],
    const constant int64_t* weight_strides [[buffer(6)]],
    const device A* add [[buffer(7)]],
    const constant int64_t* add_strides [[buffer(8)]],
    device U* out [[buffer(9)]],
    device float* tail [[buffer(10)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{short_conv_source(True)}
}}
template [[host_name("short_conv_slot2_bf16_add")]] kernel void
mtplx_inkling_prompt_short_conv_residual_impl<bfloat16_t, bfloat16_t, float, 4, 8, true, 0, {div_static}u, true>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    device float*, device float*, uint3);
template [[host_name("short_conv_slot2_bf16_boundary")]] kernel void
mtplx_inkling_prompt_short_conv_residual_impl<bfloat16_t, bfloat16_t, float, 4, 8, false, 0, {div_static}u, false>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    device float*, device float*, uint3);
template [[host_name("short_conv_slot3_fp16_add")]] kernel void
mtplx_inkling_prompt_short_conv_residual_impl<half, float, half, 4, 8, true, 1, {div_static}u, true>(
    const device half*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device half*, device float*, uint3);
""",
    ))

    # 4. mtplx_inkling_prompt_heads (updated strided vec4 fallback)
    shaders.append((
        "mtplx_inkling_prompt_heads",
        preamble + f"""
template <typename T, int QH, int KH, int HD, int RD, bool GLOBAL, bool VNORM,
          uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS, uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_prompt_heads_impl(
    const device T* qlin [[buffer(0)]],
    const constant int* qlin_shape [[buffer(1)]],
    const constant int64_t* qlin_strides [[buffer(2)]],
    const device T* rlin [[buffer(3)]],
    const constant int64_t* rlin_strides [[buffer(4)]],
    const device T* kc [[buffer(5)]],
    const constant int64_t* kc_strides [[buffer(6)]],
    const device T* vc [[buffer(7)]],
    const constant int64_t* vc_strides [[buffer(8)]],
    const device T* qscale [[buffer(9)]],
    const device T* rscale [[buffer(10)]],
    const device int* offset [[buffer(11)]],
    device T* q [[buffer(12)]],
    device T* rel [[buffer(13)]],
    device T* k [[buffer(14)]],
    device T* v [[buffer(15)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{HEADS}
}}
template [[host_name("heads_bf16_global")]] kernel void
mtplx_inkling_prompt_heads_impl<bfloat16_t, 24, 8, 128, 16, true, true,
    {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint3, uint, uint);
template [[host_name("heads_fp16_window")]] kernel void
mtplx_inkling_prompt_heads_impl<half, 24, 8, 128, 16, false, false,
    {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const device half*, const device int*,
    device half*, device half*, device half*, device half*,
    uint3, uint3, uint, uint);
""",
    ))

    # 5. mtplx_inkling_prompt_output_gate
    shaders.append((
        "mtplx_inkling_prompt_output_gate",
        preamble + f"""
template <typename T, int QH, int HD>
kernel void mtplx_inkling_prompt_output_gate_impl(
    const device T* h [[buffer(0)]],
    const constant int64_t* h_strides [[buffer(1)]],
    const device T* g [[buffer(2)]],
    const constant int* g_shape [[buffer(3)]],
    const constant int64_t* g_strides [[buffer(4)]],
    device T* x [[buffer(5)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{GATE}
}}
template [[host_name("output_gate_bf16")]] kernel void
mtplx_inkling_prompt_output_gate_impl<bfloat16_t, 24, 128>(
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    device bfloat16_t*, uint3);
template [[host_name("output_gate_fp16")]] kernel void
mtplx_inkling_prompt_output_gate_impl<half, 24, 128>(
    const device half*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    device half*, uint3);
""",
    ))

    return shaders
