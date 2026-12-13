"""A GDN layer's verify rows between its two projections, in one launch (launch cut ``gdn_rows``, class A).

At 2 to 6 rows a GDN layer runs six launches between its input projection and
its output projection, each waiting on the one before:

1. the conv, silu and q/k l2norm rows kernel (``mtplx_gdn_conv_norm_rows``);
2. the beta sigmoid (a standalone primitive);
3. the decay chain ``exp(-exp(A_log) * softplus(a + dt_bias))`` (a compiled
   elementwise kernel of its own);
4. the delta recurrence (the library's ``gated_delta_step``);
5. the RMS norm of the recurrence's output;
6. the sigmoid output gate (a fused elementwise kernel in a compiled step,
   separate primitives in an eager forward).

Flash-Next has 36 such layers, so a 4-row verify forward spends 216 launches
here.  This module runs the six as one kernel: one threadgroup per value head.
The head's 128 conv channels, its q/k head's 256 channels, its two gates, its
128 x 128 state rows and its 128 outputs all stay inside that threadgroup, so
no reduction ever crosses one.

EXACTNESS.  Every output bit equals the six-launch chain's, because each part
repeats its parent's arithmetic in its parent's order:

* conv, silu and l2norm are the rows kernel's own statements: the same 4-tap
  sum, the same ``simd_sum`` over the same 32 channels a simdgroup, the same
  four partials added in order;
* beta is not evaluated: it is read from a table of the standalone sigmoid at
  every 16-bit input, made by the installed MLX on this GPU;
* the decay is evaluated with the library's own ``Exp`` and ``LogAddExp``
  operators (read from the installed MLX headers when the kernel is built; no
  copy lives in this tree) in the order the compiled chain applies them, and
  ``install`` compares it with the chain at all 65,536 inputs of every head of
  every layer it binds; ``A_log`` is read in float32 or in the layer's
  element type (the Flash-Next packs store it in bfloat16) and widened to
  float32 first, as the chain widens it;
* the recurrence is the library kernel's statements with its lane layout (a
  lane owns four consecutive key columns, a simdgroup one state row), so both
  ``simd_sum`` calls see the values the library's see;
* the RMS norm is MLX's single-row norm at 128 values: a lane sums four
  consecutive squares in order, one ``simd_sum``, IEEE division by the width,
  precise ``rsqrt``, a cast to the element type before the weight multiply;
* the output gate is not evaluated either: ``sigmoid(float32(z))`` is read
  from a table holding the live lowering's result at every 16-bit input (the
  fused one in a compiled step, the standalone one in an eager forward), and
  its product with the normed value is one float32 multiply, rounded once.

Nothing here is trusted from argument alone.  The cut's probe compares the
kernel with the chain on random rows at 2 to 16 rows in both element types;
``install`` repeats the comparison through each GDN layer itself, with the
layer's own weights, in each context the layer is then bound for, with the
capture rows on.  A layer that fails keeps its six launches and is counted.

Scope: 2 to 16 rows at batch 1 (fused conv for 2 to 6, stock conv for 7 to 16),
and 1 to 16 rows at batch 2 to 64 (stock conv matching the base multi-stream
layer bit for bit, up to 65,535 threadgroups ``B * HV``), no mask, no boundary
capture inside the window, inside a compiled step, eager verify forward, or
eager batched decode.  Text and image turns run the same GDN layers.  Batch-1
one-row keeps the pack's own one-launch step; 17 rows and more keep the staged
chain (their conv parent is another lowering).
"""

from __future__ import annotations

from functools import lru_cache
import logging
from typing import Any, Optional

import mlx.core as mx

from mtplx.backends.fences import M1_MAX_THREADS_PER_THREADGROUP
from mtplx.kernels import launch_cuts
from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY

logger = logging.getLogger(__name__)

CUT = "gdn_rows"

#: Rows the kernel serves (2 to 16 at batch 1; 1 to 16 at batch >= 2).
MIN_ROWS = 2
MIN_BATCHED_ROWS = 1
MAX_ROWS = 16
MAX_BATCH = 64
_MAX_METAL_GRID_TGS = 65_535

#: Contexts a layer can be bound for.  The eager one-row forward is not here:
#: one row is not this kernel's.
CONTEXTS = (COMPILED, EAGER_VERIFY)

#: Threads per threadgroup (one threadgroup per value head), in the order they
#: are tried: 16 simdgroups, each owning eight of the head's 128 state rows,
#: then 8 simdgroups owning sixteen.  Every layout gives the same bits (a
#: simdgroup always holds one state row at a time); 512 measured fastest on an
#: M5 Max (ratio 0.57 to the six launches, 256 threads 0.91).
THREAD_LAYOUTS = (512, 256)
THREADS = THREAD_LAYOUTS[0]

_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_HV, _HK, _HD = 48, 16, 128
_C, _QK = 10240, 2048
_PROBE_GEOMETRIES = ((_HV, _HK, _HD), (32, 16, 128))


def geometry_supported(hv: int, hk: int, hd: int) -> bool:
    """Whether ``(hv, hk, hd)`` is served by this kernel (``hd == 128``, ``hv % hk == 0``)."""

    hv_i, hk_i, hd_i = int(hv), int(hk), int(hd)
    return hd_i == _HD and hv_i > 0 and hk_i > 0 and (hv_i % hk_i) == 0


def threadgroup_memory_bytes(rows: int, head_dim: int = _HD) -> int:
    """Exact static threadgroup byte footprint for ``rows`` rows (16-bit qn/kn/vn/outv).

    At ``rows=16, head_dim=128`` this is ``17,024 B`` (``16.625 KiB``, well
    under the ``32 KiB`` Apple Silicon limit).
    """
    s = int(rows)
    hd = int(head_dim)
    return 4 * s * hd * 2 + s * 8 * 4 + 2 * s * 4


def batch_bounds_supported(
    batch_size: int,
    rows: int,
    hv: int,
    hk: int,
    hd: int = _HD,
    *,
    threads: int = THREADS,
) -> bool:
    """Live dispatch bounds shared by ``forward`` and tests (M1 to M5 safe)."""

    b = int(batch_size)
    s = int(rows)
    t = int(threads)
    min_s = MIN_ROWS if b == 1 else MIN_BATCHED_ROWS
    return (
        geometry_supported(hv, hk, hd)
        and 1 <= b <= MAX_BATCH
        and min_s <= s <= MAX_ROWS
        and 1 <= b * int(hv) <= _MAX_METAL_GRID_TGS
        and t in THREAD_LAYOUTS
        and t <= M1_MAX_THREADS_PER_THREADGROUP
        and threadgroup_memory_bytes(s, hd) <= 32 * 1024
    )


def _dims(hv: int, hk: int, hd: int) -> tuple[int, int, int, int, int, int]:
    """Validate and expand ``(hv, hk, hd)`` into ``(hv, hk, hd, qk, v_dim, c)``."""

    hv_i, hk_i, hd_i = int(hv), int(hk), int(hd)
    if not geometry_supported(hv_i, hk_i, hd_i):
        raise ValueError(
            f"unsupported gdn_rows geometry: hv={hv_i}, hk={hk_i}, hd={hd_i} "
            "(requires hd == 128, hv > 0, hk > 0, hv % hk == 0)"
        )
    qk = hk_i * hd_i
    v_dim = hv_i * hd_i
    c = 2 * qk + v_dim
    return hv_i, hk_i, hd_i, qk, v_dim, c


def _infer_dims(qkv_rows: mx.array, a_rows: mx.array, hd: int) -> tuple[int, int, int, int, int, int]:
    c = int(qkv_rows.shape[-1])
    hv = int(a_rows.shape[-1])
    hd_i = int(hd)
    v_dim = hv * hd_i
    rem = c - v_dim
    if hd_i <= 0 or rem <= 0 or rem % (2 * hd_i) != 0:
        raise ValueError(
            f"inconsistent gdn_rows tensor widths: conv_dim={c}, hv={hv}, hd={hd_i}"
        )
    hk = rem // (2 * hd_i)
    return _dims(hv, hk, hd_i)

_STATE: dict[str, Any] = {
    "installed": False,
    "layers": 0,
    "bound": 0,
    "batched_bound": 0,
    "batched_proved": False,
    "batched_reason": None,
    "inline_silu": {},
    "contexts": (),
    "reasons": {},
}
#: True while a probe evaluates the six-launch chain: nothing is served then.
_PROBING = [False]
#: Probed inline-SiLU exactness per (dtype, context), populated outside traces.
_INLINE_SILU_CACHE: dict[tuple[Any, str], bool] = {}

_OPS_HEADERS = {
    "Exp": "mlx/backend/metal/kernels/unary_ops.h",
    "LogAddExp": "mlx/backend/metal/kernels/binary_ops.h",
}


@lru_cache(maxsize=1)
def _library_ops() -> tuple[Optional[str], Optional[str]]:
    """``(source, None)`` with the installed library's real-valued ``Exp`` and
    ``LogAddExp`` operators under this module's names, or ``(None, reason)``."""

    from pathlib import Path

    parts = []
    try:
        root = Path(mx.__file__).resolve().parent / "include"
        for name, header in _OPS_HEADERS.items():
            text = (root / header).read_text()
            start = text.index(f"struct {name} {{")
            # The real-valued operator is the struct's first member; the
            # complex one after it needs headers a custom kernel does not have.
            end = text.index("complex64_t operator()", start)
            body = text[start:end].rstrip()
            if "template <typename T>" not in body or not body.endswith("};"):
                return None, f"the installed {name} operator is not the template this kernel calls"
            parts.append(body.replace(f"struct {name} {{", f"struct GdnRows{name} {{", 1) + "\n};\n")
    except (OSError, ValueError) as exc:
        return None, f"the installed MLX operator headers are not readable here ({type(exc).__name__}: {exc})"
    if "metal::precise::exp" not in parts[0] or "log1p(" not in parts[1]:
        return None, "the installed Exp or LogAddExp operator is not the one this kernel was proven against"
    return "".join(parts), None


@lru_cache(maxsize=1)
def _sigmoid_op() -> tuple[Optional[str], Optional[str]]:
    """``(source, None)`` with the installed library's ``Sigmoid`` operator, or ``(None, reason)``."""

    from pathlib import Path

    try:
        root = Path(mx.__file__).resolve().parent / "include"
        text = (root / _OPS_HEADERS["Exp"]).read_text()
        start = text.index("struct Sigmoid {")
        end = text.index("};", start) + 2
        body = text[start:end]
        if "template <typename T>" not in body or "metal::exp" not in body:
            return None, "the installed Sigmoid operator is not the template this kernel calls"
        return body.replace("struct Sigmoid {", "struct GdnRowsSigmoid {", 1) + "\n", None
    except (OSError, ValueError) as exc:
        return None, f"the installed MLX Sigmoid operator is not readable here ({type(exc).__name__}: {exc})"


_SILU_OP = r"""
template <typename T>
inline T gdn_rows_silu(T x) {
    return x * GdnRowsSigmoid()(x);
}
"""


#: The decay of one (row, head) exactly as the compiled chain computes it:
#: ``Exp``, ``Negative``, ``Add`` in the element type, ``LogAddExp`` with zero
#: in the element type, a cast, ``Multiply``, ``Exp``.  ``a_log`` arrives as
#: float32: the chain widens ``A_log`` first (``A_log.astype(float32)``), and
#: the kernels widen the stored value the same way, whether a pack keeps
#: ``A_log`` in float32 or in its element type (the Flash-Next packs store it
#: in bfloat16).
_DECAY = r"""
template <typename T>
inline float gdn_rows_decay(float a_log, T a, T dt_bias) {
    const float rate = GdnRowsExp()(a_log);
    const float negative = -rate;
    const T shifted = a + dt_bias;
    const T soft = GdnRowsLogAddExp()(shifted, T(0));
    const float scaled = negative * static_cast<float>(soft);
    return GdnRowsExp()(scaled);
}

// Pure Metal 3.1 (C++14) template dispatch: S <= 8 keeps k/q in registers for
// peak reuse; S = 9..16 streams k/q from threadgroup SRAM per step instead of
// pinning 72..128 FP32 registers per thread (exact same arithmetic order).
template <typename T, typename StT, int S, int HD, int NSG, bool CacheKQ>
struct GdnDeltaRecurrence {
    static inline void run(
        uint hv,
        uint sg,
        uint lane,
        size_t DS,
        const device StT* dstate,
        device StT* dstate_out,
        const threadgroup T* qn,
        const threadgroup T* kn,
        const threadgroup T* vn,
        threadgroup T* outv,
        const threadgroup float* decay,
        const threadgroup float* beta) {
        for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
            const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
            float st[4];
            const auto drow = dstate + srow * DS;
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(drow[(size_t)i * DS]);
            }
            for (int t = 0; t < S; ++t) {
                const float g_t = decay[t];
                float k_cur[4];
                float q_cur[4];
                for (int i = 0; i < 4; ++i) {
                    k_cur[i] = (float)kn[t * HD + 4 * (int)lane + i];
                    q_cur[i] = (float)qn[t * HD + 4 * (int)lane + i];
                }
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] * g_t;
                    kv_mem += st[i] * k_cur[i];
                }
                kv_mem = simd_sum(kv_mem);

                const float delta = ((float)vn[t * HD + dv] - kv_mem) * beta[t];

                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] + k_cur[i] * delta;
                    out += st[i] * q_cur[i];
                }
                out = simd_sum(out);
                if (lane == 0u) {
                    outv[t * HD + dv] = static_cast<T>(out);
                }
            }
            for (int i = 0; i < 4; ++i) {
                dstate_out[srow + i] = static_cast<StT>(st[i]);
            }
        }
    }
};

template <typename T, typename StT, int S, int HD, int NSG>
struct GdnDeltaRecurrence<T, StT, S, HD, NSG, true> {
    static inline void run(
        uint hv,
        uint sg,
        uint lane,
        size_t DS,
        const device StT* dstate,
        device StT* dstate_out,
        const threadgroup T* qn,
        const threadgroup T* kn,
        const threadgroup T* vn,
        threadgroup T* outv,
        const threadgroup float* decay,
        const threadgroup float* beta) {
        float kr[S][4];
        float qr[S][4];
        for (int t = 0; t < S; ++t) {
            for (int i = 0; i < 4; ++i) {
                kr[t][i] = (float)kn[t * HD + 4 * (int)lane + i];
                qr[t][i] = (float)qn[t * HD + 4 * (int)lane + i];
            }
        }
        for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
            const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
            float st[4];
            const auto drow = dstate + srow * DS;
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(drow[(size_t)i * DS]);
            }
            for (int t = 0; t < S; ++t) {
                const float g_t = decay[t];
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] * g_t;
                    kv_mem += st[i] * kr[t][i];
                }
                kv_mem = simd_sum(kv_mem);

                const float delta = ((float)vn[t * HD + dv] - kv_mem) * beta[t];

                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] + kr[t][i] * delta;
                    out += st[i] * qr[t][i];
                }
                out = simd_sum(out);
                if (lane == 0u) {
                    outv[t * HD + dv] = static_cast<T>(out);
                }
            }
            for (int i = 0; i < 4; ++i) {
                dstate_out[srow + i] = static_cast<StT>(st[i]);
            }
        }
    }
};
"""

_SOURCE = r"""
    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint bhv = threadgroup_position_in_grid.z;
    const uint b = bhv / (uint)HV;
    const uint hv = bhv % (uint)HV;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per (b, hk) channel
    const size_t row0 = (size_t)b * (size_t)S;
    const size_t st0 = (size_t)b * 3u;
    const size_t XS = (size_t)xnew_strides[0];         // elements between rows
    const size_t ZS = (size_t)zrow_strides[0];
    const size_t AS = (size_t)arow_strides[0];
    const size_t BS = (size_t)brow_strides[0];
    const size_t SS = (size_t)state_strides[0];        // the flat states' steps: 1 for every
    const size_t DS = (size_t)dstate_strides[0];       // state a layer writes (see rows_step)

    // Store already-rounded T (bf16/fp16) entries in threadgroup memory to halve
    // static TG allocation (17,024 B at S=16 vs 33,408 B > 32 KiB limit in fp32)
    // with bit-identical widening to float on read.
    threadgroup T qn[S * HD];
    threadgroup T kn[S * HD];
    threadgroup T vn[S * HD];
    threadgroup T outv[S * HD];
    threadgroup float part[S * 8];
    threadgroup float decay[S];
    threadgroup float beta[S];

    // stream(t): t < 3 is conv state row t of stream b, else this forward's row t - 3
    #define GDN_STREAM(t, g) ((t) < 3 ? (float)state[((st0 + (size_t)(t)) * (size_t)C + (g)) * SS] : (float)xnew[(row0 + (size_t)((t) - 3)) * XS + (g)])

    // ---- conv + silu over this head's q, k and v channels, every row ----
    float own[S];
    for (int s = 0; s < S; ++s) {
        own[s] = 0.0f;
    }
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const float w0 = (float)cw[g * 4 + 0];
        const float w1 = (float)cw[g * 4 + 1];
        const float w2 = (float)cw[g * 4 + 2];
        const float w3 = (float)cw[g * 4 + 3];
        for (int s = 0; s < S; ++s) {
            // Exact sequential FMA + precise SiLU matching gdn_conv_norm._SRC_ROWS
            // bit-for-bit across all 36 Flash-Next / 30 35B GDN layers (prevents
            // fast-math tree reassociation / exp-rcp 1-ULP flips that rejected 2/36 layers).
            float acc = 0.0f;
            acc = metal::fma(w0, GDN_STREAM(s, g), acc);
            acc = metal::fma(w1, GDN_STREAM(s + 1, g), acc);
            acc = metal::fma(w2, GDN_STREAM(s + 2, g), acc);
            acc = metal::fma(w3, GDN_STREAM(s + 3, g), acc);
            const float sv = metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc));
            if (i >= 2u * (uint)HD) {
                const T v_val = (T)sv;
                vn[s * HD + (i - 2u * (uint)HD)] = v_val;
                v_out[(row0 + (size_t)s) * (size_t)(C - 2 * QK) + (g - 2u * (uint)QK)] = v_val;
            } else {
                own[s] = sv;
            }
        }
        if (i >= 2u * (uint)HD || owner) {
            state_out[(st0 + 0u) * (size_t)C + g] = (T)GDN_STREAM(S + 0, g);
            state_out[(st0 + 1u) * (size_t)C + g] = (T)GDN_STREAM(S + 1, g);
            state_out[(st0 + 2u) * (size_t)C + g] = (T)GDN_STREAM(S + 2, g);
        }
    }
    #undef GDN_STREAM
    // q/k: simdgroups 0..3 hold the q head, 4..7 the k head, 32 channels each
    for (int s = 0; s < S; ++s) {
        const float p = simd_sum(own[s] * own[s]);
        if (lane == 0u && sg < 8u) {
            part[s * 8 + sg] = p;
        }
    }
    // the two gates of each row, one thread a row
    if (tid < (uint)S) {
        const T a = arow[(row0 + (size_t)tid) * AS + hv];
        const T bv = brow[(row0 + (size_t)tid) * BS + hv];
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = (float)beta_table[as_type<ushort>(bv)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- per-head l2norm of q and k ----
    if (tid < 2u * (uint)HD) {
        const uint h0 = (sg / 4u) * 4u;
        for (int s = 0; s < S; ++s) {
            float ssum = 0.0f;
            for (uint hsg = 0u; hsg < 4u; ++hsg) {
                ssum = metal::fma(1.0f, part[s * 8 + h0 + hsg], ssum);
            }
            const float inv = metal::precise::rsqrt(ssum + 1e-6f);
            const float normed = own[s] * inv;
            if (tid < (uint)HD) {
                const T value = (T)(normed * inv_scale);
                qn[s * HD + tid] = value;
                if (owner) {
                    q_out[(row0 + (size_t)s) * (size_t)QK + hk * (uint)HD + tid] = value;
                }
            } else {
                const T value = (T)normed;
                kn[s * HD + (tid - (uint)HD)] = value;
                if (owner) {
                    k_out[(row0 + (size_t)s) * (size_t)QK + hk * (uint)HD + (tid - (uint)HD)] = value;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence: a simdgroup owns state rows sg, sg + NSG, ...;
    //      a lane owns four consecutive key columns of each ----
    GdnDeltaRecurrence<T, StT, S, HD, NSG, (S <= 8)>::run(
        bhv, sg, lane, DS, dstate, dstate_out, qn, kn, vn, outv, decay, beta);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- RMS norm of each row's 128 outputs and the sigmoid output gate:
    //      simdgroup sg owns rows sg, sg + NSG, ... ----
    for (uint row = sg; row < (uint)S; row += (uint)NSG) {
        T values[4];
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const T value = outv[row * (uint)HD + 4u * lane + i];
            values[i] = value;
            const float f = float(value);
            total += f * f;
        }
        const float sum = simd_sum(total);
        const float inv = metal::precise::rsqrt(
            metal::precise::divide(sum, float(HD)) + NORM_EPS);
        for (uint i = 0; i < 4u; ++i) {
            const uint e = 4u * lane + i;
            const T unit = static_cast<T>(float(values[i]) * inv);
            const T normed = norm_w[e] * unit;
            const T z = zrow[(row0 + (size_t)row) * ZS + hv * (uint)HD + e];
            const float gate = gate_table[as_type<ushort>(z)];
            y[(row0 + (size_t)row) * (size_t)(HV * HD) + hv * (uint)HD + e] = (T)(gate * float(normed));
        }
    }
"""


# Stock-exact conv1d + nn.silu + MLX row_reduce_simple L2-norm lowering for
# S > _fused_conv_norm_rows_max_s() (default S = 7..16, covering Lossless
# copy-window verify widths 9..16).  Matches GatedDeltaNet.__call__'s eager and
# compiled stock chain bit-for-bit (0 ULP) while keeping _SOURCE untouched for
# S <= 6 (gdn_conv_norm parity).
_SOURCE_STOCK_CONV = r"""
    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint bhv = threadgroup_position_in_grid.z;
    const uint b = bhv / (uint)HV;
    const uint hv = bhv % (uint)HV;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per (b, hk) channel
    const size_t row0 = (size_t)b * (size_t)S;
    const size_t st0 = (size_t)b * 3u;
    const size_t XS = (size_t)xnew_strides[0];         // elements between rows
    const size_t ZS = (size_t)zrow_strides[0];
    const size_t AS = (size_t)arow_strides[0];
    const size_t BS = (size_t)brow_strides[0];
    const size_t SS = (size_t)state_strides[0];
    const size_t DS = (size_t)dstate_strides[0];

    threadgroup T qn[S * HD];
    threadgroup T kn[S * HD];
    threadgroup T vn[S * HD];
    threadgroup T outv[S * HD];
    threadgroup float decay[S];
    threadgroup float beta[S];

    #define GDN_STREAM(t, g) ((t) < 3 ? (float)state[((st0 + (size_t)(t)) * (size_t)C + (g)) * SS] : (float)xnew[(row0 + (size_t)((t) - 3)) * XS + (g)])

    // ---- stock depthwise conv1d (rounded to T) + live nn.silu table ----
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const float w0 = (float)cw[g * 4 + 0];
        const float w1 = (float)cw[g * 4 + 1];
        const float w2 = (float)cw[g * 4 + 2];
        const float w3 = (float)cw[g * 4 + 3];
        for (int s = 0; s < S; ++s) {
            float acc = 0.0f;
            acc = metal::fma(GDN_STREAM(s + 0, g), w0, acc);
            acc = metal::fma(GDN_STREAM(s + 1, g), w1, acc);
            acc = metal::fma(GDN_STREAM(s + 2, g), w2, acc);
            acc = metal::fma(GDN_STREAM(s + 3, g), w3, acc);
            const T conv = (T)acc;
#if USE_INLINE_SILU
            const T sv = gdn_rows_silu(conv);
#else
            const T sv = silu_table[as_type<ushort>(conv)];
#endif
            if (i < (uint)HD) {
                qn[s * HD + i] = sv;
            } else if (i < 2u * (uint)HD) {
                kn[s * HD + (i - (uint)HD)] = sv;
            } else {
                vn[s * HD + (i - 2u * (uint)HD)] = sv;
                v_out[(row0 + (size_t)s) * (size_t)(C - 2 * QK) + (g - 2u * (uint)QK)] = sv;
            }
        }
        if (i >= 2u * (uint)HD || owner) {
            state_out[(st0 + 0u) * (size_t)C + g] = (T)GDN_STREAM(S + 0, g);
            state_out[(st0 + 1u) * (size_t)C + g] = (T)GDN_STREAM(S + 1, g);
            state_out[(st0 + 2u) * (size_t)C + g] = (T)GDN_STREAM(S + 2, g);
        }
    }
    #undef GDN_STREAM

    if (tid < (uint)S) {
        const T a = arow[(row0 + (size_t)tid) * AS + hv];
        const T bv = brow[(row0 + (size_t)tid) * BS + hv];
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = (float)beta_table[as_type<ushort>(bv)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- exact MLX row_reduce_simple L2-norm over HD=128 (1 SG per (row, Q/K)) ----
    const T q_scale = (T)inv_scale;
    for (uint vec = sg; vec < 2u * (uint)S; vec += (uint)NSG) {
        const bool is_q = (vec < (uint)S);
        const uint s = is_q ? vec : (vec - (uint)S);
        threadgroup T* buf = is_q ? (qn + s * (uint)HD) : (kn + s * (uint)HD);
        float vals[4];
        float part = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            const float v = float(buf[4u * lane + j]);
            vals[j] = v;
            const float sq = v * v;
            part = sq + part;
        }
        const float total = simd_sum(part);
        const float inv = metal::precise::rsqrt(total + 1e-6f);
        if (is_q) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = 4u * lane + j;
                const T value = q_scale * (T)(vals[j] * inv);
                buf[e] = value;
                if (owner) {
                    q_out[(row0 + (size_t)s) * (size_t)QK + hk * (uint)HD + e] = value;
                }
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = 4u * lane + j;
                const T value = (T)(vals[j] * inv);
                buf[e] = value;
                if (owner) {
                    k_out[(row0 + (size_t)s) * (size_t)QK + hk * (uint)HD + e] = value;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence (identical arithmetic order to _SOURCE) ----
    GdnDeltaRecurrence<T, StT, S, HD, NSG, (S <= 8)>::run(
        bhv, sg, lane, DS, dstate, dstate_out, qn, kn, vn, outv, decay, beta);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- RMS norm of each row's 128 outputs and the sigmoid output gate ----
    for (uint row = sg; row < (uint)S; row += (uint)NSG) {
        T values[4];
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const T value = outv[row * (uint)HD + 4u * lane + i];
            values[i] = value;
            const float f = float(value);
            total += f * f;
        }
        const float sum = simd_sum(total);
        const float inv = metal::precise::rsqrt(
            metal::precise::divide(sum, float(HD)) + NORM_EPS);
        for (uint i = 0; i < 4u; ++i) {
            const uint e = 4u * lane + i;
            const T unit = static_cast<T>(float(values[i]) * inv);
            const T normed = norm_w[e] * unit;
            const T z = zrow[(row0 + (size_t)row) * ZS + hv * (uint)HD + e];
            const float gate = gate_table[as_type<ushort>(z)];
            y[(row0 + (size_t)row) * (size_t)(HV * HD) + hv * (uint)HD + e] = (T)(gate * float(normed));
        }
    }
"""

# The decay alone, for the check at every input: one thread per (input, head).
_DECAY_SOURCE = r"""
    const uint index = thread_position_in_grid.x;
    const uint head = thread_position_in_grid.y;
    out[(size_t)index * HEADS + head] = gdn_rows_decay(static_cast<float>(A_log[head]), values[index], dt_bias[head]);
"""


def _eps_literal(eps: float) -> str:
    from mtplx.kernels.hc_verify_read import _eps_literal as literal

    return literal(eps)


@lru_cache(maxsize=None)
def _kernel(eps: float, threads: int, hv: int = _HV, hk: int = _HK, hd: int = _HD):
    ops, why = _library_ops()
    if ops is None:
        raise RuntimeError(why)
    hv_i, hk_i, hd_i, qk, _v_dim, c = _dims(hv, hk, hd)
    hv_per_hk = hv_i // hk_i
    suffix = "" if (hv_i, hk_i, hd_i) == (_HV, _HK, _HD) else f"_hv{hv_i}_hk{hk_i}_hd{hd_i}"
    header = (
        ops
        + _DECAY
        + f"constant constexpr float NORM_EPS = {_eps_literal(eps)};\n"
        + f"constant constexpr int THREADS = {int(threads)};\n"
        + f"constant constexpr int C = {c};\n"
        + f"constant constexpr int QK = {qk};\n"
        + f"constant constexpr int HD = {hd_i};\n"
        + f"constant constexpr int HV = {hv_i};\n"
        + f"constant constexpr int HV_PER_HK = {hv_per_hk};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_gdn_rows_fused_t{int(threads)}{suffix}",
        input_names=[
            "xnew",
            "zrow",
            "arow",
            "brow",
            "state",
            "cw",
            "A_log",
            "dt_bias",
            "dstate",
            "norm_w",
            "beta_table",
            "gate_table",
        ],
        output_names=["y", "state_out", "dstate_out", "q_out", "k_out", "v_out"],
        header=header,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


# Standalone inline SiLU check kernel: one thread per 16-bit bit pattern.
_SILU_SOURCE = r"""
    const uint index = thread_position_in_grid.x;
    out[index] = gdn_rows_silu(values[index]);
"""


@lru_cache(maxsize=None)
def _kernel_stock_conv(
    eps: float,
    threads: int,
    hv: int = _HV,
    hk: int = _HK,
    hd: int = _HD,
    *,
    inline_silu: bool = False,
):
    ops, why = _library_ops()
    if ops is None:
        raise RuntimeError(why)
    sig_hdr = ""
    if inline_silu:
        sig, sig_why = _sigmoid_op()
        if sig is None:
            raise RuntimeError(sig_why)
        sig_hdr = sig + _SILU_OP
    hv_i, hk_i, hd_i, qk, _v_dim, c = _dims(hv, hk, hd)
    hv_per_hk = hv_i // hk_i
    suffix = "" if (hv_i, hk_i, hd_i) == (_HV, _HK, _HD) else f"_hv{hv_i}_hk{hk_i}_hd{hd_i}"
    header = (
        ops
        + sig_hdr
        + _DECAY
        + f"#define USE_INLINE_SILU {1 if inline_silu else 0}\n"
        + f"constant constexpr float NORM_EPS = {_eps_literal(eps)};\n"
        + f"constant constexpr int THREADS = {int(threads)};\n"
        + f"constant constexpr int C = {c};\n"
        + f"constant constexpr int QK = {qk};\n"
        + f"constant constexpr int HD = {hd_i};\n"
        + f"constant constexpr int HV = {hv_i};\n"
        + f"constant constexpr int HV_PER_HK = {hv_per_hk};\n"
    )
    input_names = [
        "xnew",
        "zrow",
        "arow",
        "brow",
        "state",
        "cw",
        "A_log",
        "dt_bias",
        "dstate",
        "norm_w",
        "beta_table",
        "gate_table",
    ]
    if not inline_silu:
        input_names.append("silu_table")
    tag = "sc" if inline_silu else "sct"
    return mx.fast.metal_kernel(
        name=f"mtplx_gdn_rows_fused_{tag}_t{int(threads)}{suffix}",
        input_names=input_names,
        output_names=["y", "state_out", "dstate_out", "q_out", "k_out", "v_out"],
        header=header,
        source=_SOURCE_STOCK_CONV,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _silu_kernel():
    sig, why = _sigmoid_op()
    if sig is None:
        raise RuntimeError(why)
    return mx.fast.metal_kernel(
        name="mtplx_gdn_rows_silu",
        input_names=["values"],
        output_names=["out"],
        header=sig + _SILU_OP,
        source=_SILU_SOURCE,
    )


@lru_cache(maxsize=1)
def _decay_kernel():
    ops, why = _library_ops()
    if ops is None:
        raise RuntimeError(why)
    return mx.fast.metal_kernel(
        name="mtplx_gdn_rows_decay",
        input_names=["A_log", "values", "dt_bias"],
        output_names=["out"],
        header=ops + _DECAY,
        source=_DECAY_SOURCE,
    )


@lru_cache(maxsize=4)
def _serving_threads_for(dtype: mx.Dtype) -> int:
    for threads in THREAD_LAYOUTS:
        try:
            for probe_rows in (8, MAX_ROWS):
                outs = rows_step(
                    mx.zeros((probe_rows, _C), dtype=dtype),
                    mx.zeros((probe_rows, _HV * _HD), dtype=dtype),
                    mx.zeros((probe_rows, _HV), dtype=dtype),
                    mx.zeros((probe_rows, _HV), dtype=dtype),
                    mx.zeros((3, _C), dtype=dtype),
                    mx.zeros((_C, 4), dtype=dtype),
                    mx.zeros((_HV,), dtype=mx.float32),
                    mx.zeros((_HV,), dtype=dtype),
                    mx.zeros((_HV, _HD, _HD), dtype=mx.float32),
                    mx.ones((_HD,), dtype=dtype),
                    eps=1e-6,
                    context=EAGER_VERIFY,
                    threads=threads,
                )
                mx.eval(*outs)
            return threads
        except Exception as exc:  # noqa: BLE001 - a GPU that refuses this threadgroup tries the next layout
            launch_cuts.declined(CUT, f"threadgroup_{threads}_refused:{type(exc).__name__}")
            logger.warning(
                "launch cut %s: threadgroup layout %d refused for %s (%s: %s); trying next layout",
                CUT,
                threads,
                dtype,
                type(exc).__name__,
                exc,
            )
            continue
    return 0


def serving_threads(dtype: Optional[mx.Dtype] = None) -> int:
    """The first layout of ``THREAD_LAYOUTS`` this GPU dispatches (0 when none does)."""
    from mtplx.kernels import gdn_conv_norm

    return _serving_threads_for(gdn_conv_norm.default_gdn_probe_dtype(dtype))


serving_threads.cache_clear = _serving_threads_for.cache_clear  # type: ignore[attr-defined]
serving_threads.cache_info = _serving_threads_for.cache_info  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _all_inputs(dtype) -> mx.array:
    return mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)


def _gate_times(gate: mx.array, value: mx.array) -> mx.array:
    # The output gate's float32 half: SigmoidRMSNormGated before its last cast.
    return mx.sigmoid(gate.astype(mx.float32)) * value.astype(mx.float32)


@lru_cache(maxsize=4)
def beta_table(dtype) -> mx.array:
    """The standalone sigmoid at every 16-bit input of ``dtype`` (what beta takes)."""

    table = mx.sigmoid(_all_inputs(dtype))
    mx.eval(table)
    return table


@lru_cache(maxsize=8)
def gate_table(dtype, context: str) -> mx.array:
    """``sigmoid(float32(z))`` at every 16-bit ``z``, as ``context`` lowers it.

    In a compiled step the gate fuses with its casts and its product (the
    table is made by ``mx.compile`` itself, the product by one being exact);
    an eager forward runs the standalone float32 sigmoid.  Built outside any
    trace.
    """

    values = _all_inputs(dtype)
    if context == COMPILED:
        table = mx.compile(_gate_times)(values, mx.ones((1 << 16,), dtype=dtype))
    else:
        table = mx.sigmoid(values.astype(mx.float32))
    mx.eval(table)
    return table


@lru_cache(maxsize=8)
def silu_table(dtype, context: str) -> mx.array:
    """``nn.silu`` at every 16-bit input of ``dtype``, as ``context`` lowers it."""

    import mlx.nn as nn

    values = _all_inputs(dtype)
    if context == COMPILED:
        table = mx.compile(nn.silu)(values)
    else:
        table = nn.silu(values)
    mx.eval(table)
    return table


# ---------------------------------------------------------------------------
# The launch
# ---------------------------------------------------------------------------


def rows_step(
    qkv_rows: mx.array,
    z_rows: mx.array,
    a_rows: mx.array,
    b_rows: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    delta_state: mx.array,
    norm_w: mx.array,
    *,
    eps: float,
    context: str,
    threads: Optional[int] = None,
    stock_conv: bool = False,
    inline_silu: Optional[bool] = None,
):
    """One launch for ``S`` rows (or ``[B, S]`` batched rows) of a GDN layer.

    Accepts either legacy 2D ``[S, C]`` (batch 1) or 3D ``[B, S, C]`` inputs as
    the fused input projection wrote them (contiguous, or column slices of one
    wider array: any row stride).  ``conv_state`` is ``[3, C]`` or ``[B, 3, C]``;
    ``conv_w [C, 4]``; ``delta_state`` is ``[HV, HD, HD]`` or ``[B, HV, HD, HD]``
    float32.  Returns ``(y, conv state, delta state, q, k, v)`` matching the
    input rank (2D/3D for batch 1 legacy calls, 3D/4D for 3D batched calls).
    """

    batched = qkv_rows.ndim == 3
    if batched:
        if z_rows.ndim != 3 or a_rows.ndim != 3 or b_rows.ndim != 3:
            raise ValueError(
                f"inconsistent gdn_rows ranks: qkv={qkv_rows.shape}, z={z_rows.shape}, a={a_rows.shape}, b={b_rows.shape}"
            )
        batch = int(qkv_rows.shape[0])
        rows = int(qkv_rows.shape[1])
        if (
            tuple(z_rows.shape[:2]) != (batch, rows)
            or tuple(a_rows.shape[:2]) != (batch, rows)
            or tuple(b_rows.shape[:2]) != (batch, rows)
        ):
            raise ValueError(
                f"inconsistent gdn_rows batch/row shapes: qkv={qkv_rows.shape}, z={z_rows.shape}, "
                f"a={a_rows.shape}, b={b_rows.shape}"
            )
    elif qkv_rows.ndim == 2:
        batch = 1
        rows = int(qkv_rows.shape[0])
    else:
        raise ValueError(f"gdn_rows expects 2D or 3D qkv_rows, got shape {qkv_rows.shape}")

    dtype = qkv_rows.dtype
    hv, hk, hd, qk, v_dim, c = _infer_dims(qkv_rows, a_rows, int(norm_w.shape[-1]))
    if int(z_rows.shape[-1]) != v_dim or int(b_rows.shape[-1]) != hv:
        raise ValueError(
            f"inconsistent gdn_rows gate/z widths: z={z_rows.shape}, a={a_rows.shape}, b={b_rows.shape}"
        )
    if batch < 1 or batch > MAX_BATCH or batch * hv > _MAX_METAL_GRID_TGS:
        raise ValueError(f"unsupported gdn_rows batch size: B={batch}, hv={hv}")
    if int(conv_state.size) != batch * 3 * c:
        raise ValueError(f"inconsistent gdn_rows conv_state size: {conv_state.shape} for B={batch}, C={c}")
    if int(delta_state.size) != batch * hv * hd * hd:
        raise ValueError(
            f"inconsistent gdn_rows delta_state size: {delta_state.shape} for B={batch}, hv={hv}, hd={hd}"
        )
    if threads is None:
        threads = serving_threads(dtype)
    threads_i = int(threads)
    if threads_i <= 0:
        launch_cuts.declined(CUT, "no_serving_threadgroup_layout")
        raise RuntimeError("launch cut gdn_rows: no dispatchable threadgroup layout on this GPU")
    if threads_i > M1_MAX_THREADS_PER_THREADGROUP:
        from mtplx.kernels.hc_prefill import device_threadgroup_cap

        tg_cap = int(device_threadgroup_cap())
        if threads_i > tg_cap:
            clamped = min(THREADS, tg_cap)
            launch_cuts.declined(CUT, f"threadgroup_clamped_{threads_i}_to_{clamped}")
            logger.warning(
                "launch cut %s: clamping threadgroup %d to %d (device cap %d, M1 ceiling %d)",
                CUT,
                threads_i,
                clamped,
                tg_cap,
                M1_MAX_THREADS_PER_THREADGROUP,
            )
            threads_i = clamped
    use_inline_silu = False
    if stock_conv:
        use_inline_silu = (
            bool(_INLINE_SILU_CACHE.get((dtype, context), False))
            if inline_silu is None
            else bool(inline_silu)
        )
    kernel = (
        _kernel_stock_conv(float(eps), threads_i, hv, hk, hd, inline_silu=use_inline_silu)
        if stock_conv
        else _kernel(float(eps), threads_i, hv, hk, hd)
    )
    if batched:
        # Column slices of a contiguous [B, S, W] projection have strides
        # (S * W, W, 1); reshape(B * S, -1) preserves the zero-copy strided
        # 2D view (W, 1) without allocating or copying a packed intermediate.
        qkv_2d = qkv_rows.reshape(batch * rows, c)
        z_2d = z_rows.reshape(batch * rows, v_dim)
        a_2d = a_rows.reshape(batch * rows, hv)
        b_2d = b_rows.reshape(batch * rows, hv)
        output_shapes = [
            (batch, rows, v_dim),
            (batch, 3, c),
            (batch, hv, hd, hd),
            (batch, rows, qk),
            (batch, rows, qk),
            (batch, rows, v_dim),
        ]
    else:
        qkv_2d, z_2d, a_2d, b_2d = qkv_rows, z_rows, a_rows, b_rows
        output_shapes = [(rows, v_dim), (3, c), (hv, hd, hd), (rows, qk), (rows, qk), (rows, v_dim)]
    # The two states go in as their flat reshape, read at the step MLX hands
    # the kernel: a reshape that cannot view a state flat copies it, and any
    # other layout (a slice of a larger buffer, a strided or broadcast view)
    # is read where it lies. Never through ``mx.contiguous``: on top of that
    # it copies a contiguous state whose buffer is more than 16 KB larger than
    # the state, which happens to a 61,440-byte conv state whenever MLX's
    # buffer cache hands it a recycled 81,920-byte buffer. Which layers that
    # hit changed from round to round, so two recordings of the same verify
    # step differed by those copies (1,032 against 1,038 to 1,043 launches at
    # a 131K bank, 12 Nov 2026) and the native engine refused the step for
    # 64-call stretches. Same values read, same bits.
    inputs = [
        qkv_2d,
        z_2d,
        a_2d,
        b_2d,
        conv_state.reshape(-1),
        mx.contiguous(conv_w.reshape(-1)),
        A_log,
        dt_bias,
        delta_state.reshape(-1),
        norm_w,
        beta_table(dtype),
        gate_table(dtype, context),
    ]
    if stock_conv and not use_inline_silu:
        inputs.append(silu_table(dtype, context))
    return kernel(
        inputs=inputs,
        template=[("T", dtype), ("StT", delta_state.dtype), ("S", rows)],
        grid=(threads_i, 1, batch * hv),
        threadgroup=(threads_i, 1, 1),
        output_shapes=output_shapes,
        output_dtypes=[dtype, dtype, delta_state.dtype, dtype, dtype, dtype],
    )


def stock_batched_rows(
    qkv_rows: mx.array,
    z_rows: mx.array,
    a_rows: mx.array,
    b_rows: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    delta_state: mx.array,
    norm: Any,
):
    """Exact base multi-stream chain on [B, S, ...] inputs (``GatedDeltaNet.__call__`` at ``B >= 2``)."""

    import mlx.nn as nn
    from mlx_lm.models.gated_delta import gated_delta_update

    batch, rows = int(qkv_rows.shape[0]), int(qkv_rows.shape[1])
    hv, hk, hd, qk, v_dim, c = _infer_dims(qkv_rows, a_rows, int(delta_state.shape[-1]))
    conv_input = mx.concatenate([conv_state.reshape(batch, 3, c), qkv_rows], axis=1)
    new_conv = mx.contiguous(conv_input[:, -3:, :])
    conv_out = nn.silu(mx.conv1d(conv_input, conv_w.reshape(c, 4, 1), groups=c))
    q, k, v = [
        t.reshape(batch, rows, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [qk, 2 * qk], -1),
            (hk, hk, hv),
            (hd, hd, hd),
        )
    ]
    inv_scale = hd**-0.5
    qf = q.astype(mx.float32)
    q = inv_scale * (qf * mx.rsqrt((qf * qf).sum(-1, keepdims=True) + 1e-6)).astype(q.dtype)
    kf = k.astype(mx.float32)
    k = (kf * mx.rsqrt((kf * kf).sum(-1, keepdims=True) + 1e-6)).astype(k.dtype)
    out, state = gated_delta_update(
        q,
        k,
        v,
        a_rows,
        b_rows,
        A_log,
        dt_bias,
        delta_state.reshape(batch, hv, hd, hd),
        None,
        use_kernel=True,
    )
    y = norm(out, z_rows.reshape(batch, rows, hv, hd))
    return (
        y.reshape(batch, rows, v_dim),
        new_conv,
        state.reshape(batch, hv, hd, hd),
        q.reshape(batch, rows, qk),
        k.reshape(batch, rows, qk),
        v.reshape(batch, rows, v_dim),
    )


def silu_check(dtype, context: str = COMPILED) -> Optional[str]:
    """Compare inline ``gdn_rows_silu`` with live ``nn.silu`` at every finite 16-bit input."""

    sig, why = _sigmoid_op()
    if sig is None:
        return why
    values = _all_inputs(dtype)
    got = _silu_kernel()(
        inputs=[values],
        template=[("T", dtype)],
        grid=(1 << 16, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1 << 16,)],
        output_dtypes=[dtype],
    )[0]
    want = silu_table(dtype, context)
    finite = mx.abs(values.astype(mx.float32)) < float("inf")
    same = mx.logical_or(
        mx.logical_not(finite),
        mx.view(want, mx.uint16) == mx.view(got, mx.uint16),
    )
    if not bool(mx.all(same).item()):
        return f"inline SiLU differs from live nn.silu at some {dtype} input ({context})"
    return None


def _probe_inline_silu(dtype, context: str) -> bool:
    """Check and cache whether inline SiLU (12-input slot-20 ABI) is bit-exact on this GPU."""

    key = (dtype, context)
    cached = _INLINE_SILU_CACHE.get(key)
    if cached is not None:
        return cached
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    try:
        ok = silu_check(dtype, context) is None
    except Exception:  # noqa: BLE001 - fail closed to silu_table
        ok = False
    _INLINE_SILU_CACHE[key] = ok
    _STATE["inline_silu"] = {f"{dt}:{ctx}": val for (dt, ctx), val in _INLINE_SILU_CACHE.items()}
    return ok


def stock_rows(qkv_rows, z_rows, a_rows, b_rows, conv_state, conv_w, A_log, dt_bias, delta_state, norm, *, in_place=True):
    """The six-launch chain on the same inputs: the calls the layer makes, in its order."""

    from mlx_lm.models.gated_delta import gated_delta_update

    from mtplx.kernels import gdn_conv_norm

    rows = int(qkv_rows.shape[0])
    hv, hk, hd, qk, v_dim, c = _infer_dims(qkv_rows, a_rows, int(delta_state.shape[-1]))
    q, k, v, new_conv = gdn_conv_norm.fused_gdn_conv_norm_rows(
        qkv_rows,
        conv_state.reshape(3, c),
        conv_w,
        in_place=in_place,
        key_dim=qk,
        head_dim=hd,
    )
    out, state = gated_delta_update(
        q.reshape(1, rows, hk, hd),
        k.reshape(1, rows, hk, hd),
        v.reshape(1, rows, hv, hd),
        a_rows.reshape(1, rows, hv),
        b_rows.reshape(1, rows, hv),
        A_log,
        dt_bias,
        delta_state.reshape(1, hv, hd, hd),
        None,
        use_kernel=True,
    )
    y = norm(out, z_rows.reshape(1, rows, hv, hd))
    return y.reshape(rows, v_dim), new_conv, state.reshape(hv, hd, hd), q, k, v


# ---------------------------------------------------------------------------
# Proofs
# ---------------------------------------------------------------------------


def decay_check(A_log: mx.array, dt_bias: mx.array) -> Optional[str]:
    """The kernel's decay against the compiled chain at every 16-bit input of every head."""

    from mlx_lm.models.gated_delta import compute_g

    dtype = dt_bias.dtype
    heads = int(A_log.shape[0])
    values = _all_inputs(dtype)
    got = _decay_kernel()(
        inputs=[A_log, values, dt_bias],
        template=[("T", dtype), ("HEADS", heads)],
        grid=(1 << 16, heads, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1 << 16, heads)],
        output_dtypes=[mx.float32],
    )[0]
    want = compute_g(A_log, mx.broadcast_to(values[:, None], (1 << 16, heads)), dt_bias)
    finite = mx.abs(values.astype(mx.float32)) < float("inf")
    same = mx.logical_or(mx.logical_not(finite)[:, None], mx.view(want, mx.uint32) == mx.view(got, mx.uint32))
    if not bool(mx.all(same).item()):
        return "the decay differs from the compiled chain at some input"
    return None


def _sweep(count: int, dtype, start: int) -> mx.array:
    """``count`` element-type values walking every finite 16-bit pattern from ``start``."""

    # 40503 is odd: 65,536 consecutive positions visit every pattern once.
    bits = ((mx.arange(count, dtype=mx.uint32) + int(start) % (1 << 16)) * 40503) % (1 << 16)
    values = mx.view(bits.astype(mx.uint16), dtype)
    finite = mx.abs(values.astype(mx.float32)) < float("inf")
    return mx.where(finite, values, mx.zeros_like(values))


def _beta_edges(dtype) -> mx.array:
    """Inputs at which the fused and the standalone sigmoid differ (beta must take the standalone one)."""

    from mtplx.kernels.hc_verify_read import sigmoid_table

    table = sigmoid_table(dtype)
    differs = mx.view(table[: 1 << 16], mx.uint16) != mx.view(table[1 << 16 :], mx.uint16)
    index = [i for i, flag in enumerate(differs.tolist()) if flag][:32]
    if not index:
        return mx.zeros((0,), dtype=dtype)
    return mx.view(mx.array(index, dtype=mx.uint32).astype(mx.uint16), dtype)


def _in_context(context: str, fn, *args):
    """``fn(*args)`` evaluated the way ``context`` lowers it."""

    from mtplx.attention_context import attention_phase

    if context == COMPILED:

        def body(*inner):
            with launch_cuts.traced_body():
                return fn(*inner)

        out = mx.compile(body)(*args)
    else:
        with attention_phase("decode_verify"):
            out = fn(*args)
    mx.eval(out)
    return out


def _random_case(
    rows: int,
    dtype,
    seed: int,
    sweep_at: int,
    a_log_dtype=mx.float32,
    *,
    hv: int = _HV,
    hk: int = _HK,
    hd: int = _HD,
):
    """Rows as the fused input projection writes them (one wide array, sliced) and a live state.

    ``a_log_dtype``: float32, or the element type (how the Flash-Next packs store ``A_log``).
    """

    hv_i, _hk_i, hd_i, _qk, v_dim, c = _dims(hv, hk, hd)
    wide_cols = c + v_dim + 2 * hv_i
    keys = mx.random.split(mx.random.key(seed), 8)
    wide = (mx.random.normal((rows, wide_cols), key=keys[0]) * 1.7).astype(dtype)
    z = _sweep(rows * v_dim, dtype, sweep_at).reshape(rows, v_dim)
    b = (mx.random.normal((rows * hv_i,), key=keys[1]) * 3.0).astype(dtype)
    edges = _beta_edges(dtype)
    if int(edges.size):
        b = mx.concatenate([edges, b])[: rows * hv_i]
    a = (mx.random.normal((rows, hv_i), key=keys[2]) * 2.0).astype(dtype)
    wide = mx.concatenate([wide[:, :c], z, b.reshape(rows, hv_i), a], axis=1)
    conv_state = mx.random.normal((3, c), key=keys[3]).astype(dtype)
    conv_w = (mx.random.normal((c, 4), key=keys[4]) * 0.5).astype(dtype)
    A_log = mx.random.normal((hv_i,), key=keys[5]).astype(a_log_dtype)
    dt_bias = mx.random.normal((hv_i,), key=keys[6]).astype(dtype)
    delta = mx.random.normal((hv_i, hd_i, hd_i), key=keys[7]) * 0.3
    mx.eval(wide, conv_state, conv_w, A_log, dt_bias, delta)
    return wide, conv_state, conv_w, A_log, dt_bias, delta


def _split(wide: mx.array, *, hv: int = _HV, hk: int = _HK, hd: int = _HD):
    """``(qkv, z, a, b)`` column slices of a fused projection's rows (laid out qkv | z | b | a)."""

    hv_i, _hk_i, _hd_i, _qk, v_dim, c = _dims(hv, hk, hd)
    z_end = c + v_dim
    return wide[:, :c], wide[:, c:z_end], wide[:, z_end + hv_i :], wide[:, z_end : z_end + hv_i]


def _build_tables(dtype) -> None:
    """Make every table of ``dtype`` now, outside any trace."""

    beta_table(dtype)
    for context in CONTEXTS:
        gate_table(dtype, context)
        silu_table(dtype, context)
        _probe_inline_silu(dtype, context)


_NAMES = ("output", "conv state", "delta state", "q rows", "k rows", "v rows")


def _first_difference(want, got) -> Optional[str]:
    for name, left, right in zip(_NAMES, want, got):
        left_r = left.reshape(right.shape)
        if not launch_cuts.bits_equal(left_r, right):
            if right.ndim >= 2 and int(right.shape[0]) > 1:
                for slot in range(int(right.shape[0])):
                    if not launch_cuts.bits_equal(left_r[slot], right[slot]):
                        return f"{name} (slot={slot})"
            return name
    return None


def _probe(dtype: Optional[mx.Dtype] = None) -> Optional[str]:
    """None when the kernel equals the six-launch chain bit for bit here, in both contexts."""

    from mtplx.kernels import gdn_conv_norm
    from mtplx.models.qwen4_exp import SigmoidRMSNormGated

    _ops, why = _library_ops()
    if why is not None:
        return why
    dtypes = gdn_conv_norm.gdn_probe_dtypes(dtype)
    if not gdn_conv_norm.device_supports_gdn_conv_norm_rows(dtypes[0]):
        return "the rows kernel this cut folds is off on this GPU"
    for dt in dtypes:
        _build_tables(dt)
    if not serving_threads(dtypes[0]):
        return "this GPU dispatches none of the kernel's threadgroup layouts"
    batched_reason: Optional[str] = None
    for hv, hk, hd in _PROBE_GEOMETRIES:
        v_dim = hv * hd
        for dt in dtypes:
            norm = SigmoidRMSNormGated(hd)
            norm.weight = (1.0 + 0.2 * mx.random.normal((hd,), key=mx.random.key(11))).astype(dt)
            sweep_at = 0
            for context in CONTEXTS:
                for rows in range(MIN_ROWS, MAX_ROWS + 1):
                    # ``A_log`` in float32 at the even widths and in the element
                    # type at the odd ones: both ways a pack stores it.
                    a_log_dtype = mx.float32 if rows % 2 == 0 else dt
                    wide, conv_state, conv_w, A_log, dt_bias, delta = _random_case(
                        rows,
                        dt,
                        7919 * rows + 131 * hv + (0 if dt == mx.bfloat16 else 1),
                        sweep_at,
                        a_log_dtype,
                        hv=hv,
                        hk=hk,
                        hd=hd,
                    )
                    sweep_at += rows * v_dim
                    if hv == _HV and rows <= MIN_ROWS + 1 and context == COMPILED:
                        why = decay_check(A_log, dt_bias)
                        if why is not None:
                            return f"{why} ({dt}, A_log in {a_log_dtype})"
                    # The rows are sliced inside the function, as the layer slices
                    # its projection: the kernel reads column slices in place.
                    def chain(wide_in, conv_in, delta_in):
                        return stock_rows(
                            *_split(wide_in, hv=hv, hk=hk, hd=hd),
                            conv_in,
                            conv_w,
                            A_log,
                            dt_bias,
                            delta_in,
                            norm,
                        )

                    def fused(wide_in, conv_in, delta_in):
                        return rows_step(
                            *_split(wide_in, hv=hv, hk=hk, hd=hd),
                            conv_in,
                            conv_w,
                            A_log,
                            dt_bias,
                            delta_in,
                            norm.weight,
                            eps=float(norm.eps),
                            context=context,
                        )

                    _PROBING[0] = True
                    try:
                        want = _in_context(context, chain, wide, conv_state, delta)
                    finally:
                        _PROBING[0] = False
                    got = _in_context(context, fused, wide, conv_state, delta)
                    which = _first_difference(want, got)
                    if which is not None:
                        return f"{which} differs from the six-launch chain at {rows} rows, hv={hv}, {dt}, {context}"
            # Batched Class-A proof: verify multi-stream stock_conv kernel bit-for-bit
            # against the actual base multi-stream chain (stock_batched_rows) across
            # both shipping geometries (Hv=48 Flash-Next, Hv=32 Qwen4-35B) and both
            # A_log dtypes (float32 and element type).
            hv_i, _hk_i, _hd_i, _qk, v_dim_i, c_i = _dims(hv, hk, hd)
            z_end_i = c_i + v_dim_i
            if batched_reason is None:
                for batch, rows, a_log_dt, contexts in (
                    (4, 3, mx.float32, CONTEXTS),
                    (4, 3, dt, (COMPILED,)),
                    (2, 1, dt, (EAGER_VERIFY,)),
                ):
                    slot_cases = [
                        _random_case(
                            rows,
                            dt,
                            104729 + 97 * hv + 13 * batch + 7 * rows + b_idx
                            + (0 if dt == mx.bfloat16 else 500)
                            + (0 if a_log_dt == mx.float32 else 1000),
                            sweep_at + b_idx * rows * v_dim_i,
                            a_log_dt,
                            hv=hv,
                            hk=hk,
                            hd=hd,
                        )
                        for b_idx in range(batch)
                    ]
                    conv_w_b = slot_cases[0][2]
                    A_log_b = slot_cases[0][3]
                    dt_bias_b = slot_cases[0][4]
                    wide_b = mx.stack([sc[0] for sc in slot_cases], axis=0)
                    conv_b = mx.stack([sc[1] for sc in slot_cases], axis=0)
                    delta_b = mx.stack([sc[5] for sc in slot_cases], axis=0)
                    mx.eval(wide_b, conv_b, delta_b)

                    for context in contexts:
                        def chain_batched(w_in, c_in, d_in):
                            return stock_batched_rows(
                                w_in[:, :, :c_i],
                                w_in[:, :, c_i:z_end_i],
                                w_in[:, :, z_end_i + hv_i :],
                                w_in[:, :, z_end_i : z_end_i + hv_i],
                                c_in,
                                conv_w_b,
                                A_log_b,
                                dt_bias_b,
                                d_in,
                                norm,
                            )

                        def fused_batched(w_in, c_in, d_in):
                            return rows_step(
                                w_in[:, :, :c_i],
                                w_in[:, :, c_i:z_end_i],
                                w_in[:, :, z_end_i + hv_i :],
                                w_in[:, :, z_end_i : z_end_i + hv_i],
                                c_in,
                                conv_w_b,
                                A_log_b,
                                dt_bias_b,
                                d_in,
                                norm.weight,
                                eps=float(norm.eps),
                                context=context,
                                stock_conv=True,
                            )

                        _PROBING[0] = True
                        try:
                            want_b = _in_context(context, chain_batched, wide_b, conv_b, delta_b)
                        finally:
                            _PROBING[0] = False
                        got_b = _in_context(context, fused_batched, wide_b, conv_b, delta_b)
                        which = _first_difference(want_b, got_b)
                        if which is not None:
                            batched_reason = (
                                f"{which} differs from stock_batched_rows at B={batch}, "
                                f"S={rows}, hv={hv}, {dt}, A_log={a_log_dt}, {context}"
                            )
                            break
                    if batched_reason is not None:
                        break
    _STATE["batched_proved"] = batched_reason is None
    _STATE["batched_reason"] = batched_reason
    if batched_reason is not None:
        launch_cuts.declined(CUT, f"batched_probe: {batched_reason}")
    return None


launch_cuts.register(
    CUT,
    "A",
    "a GDN layer's verify rows between its projections in one launch (five fewer per GDN layer per forward)",
    _probe,
)


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------


class _Cache:
    """The two states a GDN layer keeps, for a probe."""

    lengths = None

    def __init__(self, conv, delta):
        self._slots = [conv, delta]

    def __getitem__(self, index):
        return self._slots[index]

    def __setitem__(self, index, value):
        self._slots[index] = value

    def advance(self, rows):
        return None


def _static_reason(module: Any) -> Optional[str]:
    """Why this layer's shapes or element types are not the kernel's, or None."""

    from mtplx.models.qwen4_exp import SigmoidRMSNormGated

    if getattr(module, "in_proj_fused", None) is None:
        return "the layer has no fused input projection"
    if not isinstance(module.norm, SigmoidRMSNormGated):
        return "the layer's norm is not the sigmoid-gated RMS norm"
    hv = int(module.num_v_heads)
    hk = int(module.num_k_heads)
    hd_v = int(module.head_v_dim)
    hd_k = int(module.head_k_dim)
    if hd_v != hd_k or not geometry_supported(hv, hk, hd_v):
        return (
            f"the layer's head geometry ({hv} x {hd_v} values on {hk} x {hd_k} keys) "
            "is not supported (requires head dim 128 and value heads a positive multiple of key heads)"
        )
    qk = hk * hd_k
    c = 2 * qk + hv * hd_v
    if int(module.conv_dim) != c or int(module.key_dim) != qk or int(module.conv_kernel_size) != 4:
        return f"the layer's conv geometry is not {c:,} channels ({qk:,} key width) with 4 taps"
    if getattr(module.conv1d, "bias", None) is not None:
        return "the layer's conv has a bias"
    dtype = module.conv1d.weight.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return f"element type {dtype} is not served"
    if module.A_log.dtype not in (mx.float32, dtype) or module.dt_bias.dtype != dtype or module.norm.weight.dtype != dtype:
        return "the layer's gate or norm parameters are not in the proven element types"
    if tuple(module.A_log.shape) != (hv,) or tuple(module.dt_bias.shape) != (hv,):
        return "the layer's gate parameters are not one per value head"
    if tuple(module.norm.weight.shape) != (hd_v,):
        return "the layer's norm weight does not match head dim"
    return None


def _layer_case(
    module: Any,
    rows: int,
    context: str,
    seed: int,
    *,
    batch: int = 1,
) -> Optional[str]:
    """The layer itself with the cut against the layer without it, capture rows on."""

    from mtplx.models.qwen4_exp import verify_capture_scope

    dtype = module.conv1d.weight.dtype
    hv = int(module.num_v_heads)
    hd = int(module.head_v_dim)
    c = int(module.conv_dim)
    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((batch, rows, int(module.hidden_size)), key=keys[0]) * 0.5).astype(dtype)
    conv = mx.random.normal((batch, 3, c), key=keys[1]).astype(dtype)
    delta = mx.random.normal((batch, hv, hd, hd), key=keys[2]) * 0.3
    mx.eval(x, conv, delta)

    def run(x_in, conv_in, delta_in):
        cache = _Cache(conv_in, delta_in)
        with verify_capture_scope():
            out = module(x_in, cache=cache)
        _qkv, q, k, v, _a, _b = cache._mtplx_verify_rows
        return out, cache[0], cache[1], q, k, v

    _PROBING[0] = True
    try:
        want = _in_context(context, run, x, conv, delta)
    finally:
        _PROBING[0] = False
    before = launch_cuts.report()[CUT]["engaged"]
    got = _in_context(context, run, x, conv, delta)
    if launch_cuts.report()[CUT]["engaged"] == before:
        return "the layer did not take the fused launch"
    which = _first_difference(want, got)
    if which is not None:
        return f"{which} differs from the layer's stock chain at B={batch}, S={rows} ({context})"
    return None


def _gdn_modules(model: Any) -> list[Any]:
    from mtplx.models.qwen4_exp import GatedDeltaNet

    return [module for _name, module in model.named_modules() if isinstance(module, GatedDeltaNet)]


def install(model: Any) -> dict:
    """Bind every GDN layer whose own weights give the chain's bits, context by context."""

    from mtplx.kernels import gdn_conv_norm

    report: dict[str, Any] = {
        "installed": False,
        "layers": 0,
        "bound": 0,
        "batched_bound": 0,
        "batched_proved": bool(_STATE.get("batched_proved")),
        "batched_reason": _STATE.get("batched_reason"),
        "inline_silu": dict(_STATE.get("inline_silu") or {}),
        "contexts": (),
        "reasons": {},
    }
    _STATE.update(report)
    modules = _gdn_modules(model)
    pack_dtype = None
    for mod in modules:
        conv = getattr(mod, "conv1d", None)
        w = getattr(conv, "weight", None)
        dt = getattr(w, "dtype", None)
        if dt is not None and dt in _SUPPORTED_DTYPES:
            pack_dtype = dt
            break
    with gdn_conv_norm.probe_dtype_scope(pack_dtype):
        if not launch_cuts.serves(CUT):
            return report
        from mtplx.models import qwen4_exp as _family

        conv_max_s = int(_family._fused_conv_norm_rows_max_s())
        wide_start = max(MIN_ROWS, conv_max_s + 1)
        wide_widths = tuple(range(wide_start, MAX_ROWS + 1))
        # Layer 0 probes every template width S in wide_widths (e.g. 7..16) in
        # each context; layers 1..N-1 prove their own conv1d/norm weights at the
        # copy-window anchor S=9 (or wide_start if > 9) and inherit the proved
        # template set from layer 0, bounding boot probe time to < 1 s across
        # 36 layers while remaining strictly Class-A fail-closed per layer.
        proved_wide_by_ctx: dict[str, list[int]] = {}
        proved_batched_by_ctx: dict[str, int] = {}
        reasons: dict[str, int] = {}
        bound = 0
        batched_bound = 0
        contexts: set[str] = set()
        allow_batched = _STATE.get("batched_reason") is None
        for index, module in enumerate(modules):
            module._mtplx_gdn_rows = None
            module._mtplx_gdn_rows_batched = None
            module._mtplx_gdn_rows_batched_max_s = 0
            why = _static_reason(module)
            if why is None:
                _build_tables(module.conv1d.weight.dtype)
                why = decay_check(module.A_log, module.dt_bias)
            served = []
            served_wide: set[tuple[str, int]] = set()
            served_batched = []
            batched_max_s = 0
            if why is None:
                for context in CONTEXTS:
                    module._mtplx_gdn_rows = frozenset({context})
                    module._mtplx_gdn_rows_wide = frozenset()
                    try:
                        failed = _layer_case(module, 4, context, 6151 + 31 * index)
                    except Exception as exc:  # noqa: BLE001 - a layer that cannot be proven keeps its chain
                        failed = f"probe raised {type(exc).__name__}: {exc}"
                    if failed is None:
                        served.append(context)
                        if context not in proved_wide_by_ctx:
                            ctx_ok: list[int] = []
                            for w_rows in wide_widths:
                                module._mtplx_gdn_rows_wide = frozenset({(context, w_rows)})
                                try:
                                    wf = _layer_case(module, w_rows, context, 6151 + 31 * index + w_rows)
                                except Exception as exc:  # noqa: BLE001
                                    wf = f"probe raised {type(exc).__name__}: {exc}"
                                    logger.warning(
                                        "launch cut %s: layer %d wide probe S=%d (%s) raised %s: %s",
                                        CUT,
                                        index,
                                        w_rows,
                                        context,
                                        type(exc).__name__,
                                        exc,
                                    )
                                if wf is None:
                                    ctx_ok.append(w_rows)
                                    served_wide.add((context, w_rows))
                                else:
                                    launch_cuts.declined(CUT, f"install_wide_s{w_rows}: {wf}")
                            proved_wide_by_ctx[context] = ctx_ok
                        elif proved_wide_by_ctx[context]:
                            anchor = 9 if 9 in proved_wide_by_ctx[context] else proved_wide_by_ctx[context][0]
                            module._mtplx_gdn_rows_wide = frozenset({(context, anchor)})
                            try:
                                wf = _layer_case(module, anchor, context, 6151 + 31 * index + anchor)
                            except Exception as exc:  # noqa: BLE001
                                wf = f"probe raised {type(exc).__name__}: {exc}"
                            if wf is None:
                                for w_rows in proved_wide_by_ctx[context]:
                                    served_wide.add((context, w_rows))
                            else:
                                launch_cuts.declined(CUT, f"install_wide_s{anchor}: {wf}")
                    else:
                        reasons[failed] = reasons.get(failed, 0) + 1

                    if allow_batched:
                        module._mtplx_gdn_rows_batched = frozenset({context})
                        module._mtplx_gdn_rows_batched_max_s = MAX_ROWS
                        module._mtplx_gdn_rows_wide = frozenset(served_wide) if served_wide else frozenset()
                        if context not in proved_batched_by_ctx:
                            probe_shapes = [(4, 4), (4, 3)]
                            if context == EAGER_VERIFY:
                                probe_shapes.append((2, 1))
                            b_failed: Optional[str] = None
                            for b_sz, r_sz in probe_shapes:
                                try:
                                    b_failed = _layer_case(
                                        module, r_sz, context, 19151 + 37 * index + 7 * b_sz + r_sz, batch=b_sz
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    b_failed = f"probe raised {type(exc).__name__}: {exc}"
                                if b_failed is not None:
                                    break
                            if b_failed is None:
                                ctx_max_s = 8
                                if (context, 9) in served_wide:
                                    try:
                                        w_b = _layer_case(
                                            module, 9, context, 29151 + 37 * index, batch=4
                                        )
                                    except Exception as exc:  # noqa: BLE001
                                        w_b = f"probe raised {type(exc).__name__}: {exc}"
                                    if w_b is None:
                                        ctx_max_s = MAX_ROWS
                                    else:
                                        launch_cuts.declined(CUT, f"install_batched_s9: {w_b}")
                                proved_batched_by_ctx[context] = ctx_max_s
                                served_batched.append(context)
                                batched_max_s = max(batched_max_s, ctx_max_s)
                            else:
                                proved_batched_by_ctx[context] = 0
                                launch_cuts.declined(CUT, f"install_batched: {b_failed}")
                        elif proved_batched_by_ctx[context] > 0:
                            try:
                                b_failed = _layer_case(
                                    module, 4, context, 19151 + 37 * index + 32, batch=4
                                )
                            except Exception as exc:  # noqa: BLE001
                                b_failed = f"probe raised {type(exc).__name__}: {exc}"
                            if b_failed is None:
                                served_batched.append(context)
                                batched_max_s = max(batched_max_s, proved_batched_by_ctx[context])
                            else:
                                launch_cuts.declined(CUT, f"install_batched: {b_failed}")
            else:
                reasons[why] = reasons.get(why, 0) + 1
            module._mtplx_gdn_rows = frozenset(served) if served else None
            module._mtplx_gdn_rows_wide = frozenset(served_wide) if served_wide else None
            module._mtplx_gdn_rows_batched = frozenset(served_batched) if served_batched else None
            module._mtplx_gdn_rows_batched_max_s = batched_max_s if served_batched else 0
            if served:
                bound += 1
                contexts.update(served)
            if served_batched:
                batched_bound += 1
    report.update(
        installed=(bound > 0 or batched_bound > 0),
        layers=len(modules),
        bound=bound,
        batched_bound=batched_bound,
        batched_proved=bool(_STATE.get("batched_proved")) or batched_bound > 0,
        batched_reason=_STATE.get("batched_reason"),
        inline_silu={f"{dt}:{ctx}": val for (dt, ctx), val in _INLINE_SILU_CACHE.items()},
        contexts=tuple(sorted(contexts)),
        reasons=reasons,
    )
    _STATE.update(report)
    for why, count in reasons.items():
        launch_cuts.declined(CUT, f"install: {why}")
        print(f"[mtplx] launch cut {CUT}: {count} GDN layer(s) keep six launches: {why}", flush=True)
    if bound or batched_bound:
        max_wide = max(
            (
                int(width)
                for m in modules
                for _ctx, width in (getattr(m, "_mtplx_gdn_rows_wide", None) or ())
            ),
            default=min(int(_family._fused_conv_norm_rows_max_s()), 8),
        )
        silu_mode = (
            "inline_silu(slot20)"
            if any(_INLINE_SILU_CACHE.values())
            else "silu_table(slot21)"
        )
        print(
            f"[mtplx] launch cut {CUT}: {bound} of {len(modules)} GDN layers bound "
            f"({', '.join(sorted(contexts))}), rows {MIN_ROWS} to {max_wide}, "
            f"batched {batched_bound}/{len(modules)} ({silu_mode})",
            flush=True,
        )
    return report


def forward(module: Any, inputs: mx.array, qkv: mx.array, z: mx.array, a: mx.array, b: mx.array, mask, cache):
    """The layer's output through the one launch, or None when the chain must serve.

    Called by ``GatedDeltaNet.__call__`` right after its input projection, for
    a layer ``install`` bound.  Leaves the cache exactly as the chain does.
    """

    if _PROBING[0] or mx.default_device() != mx.gpu:
        return None
    B, S, _ = inputs.shape
    batched = B > 1
    bound = getattr(module, "_mtplx_gdn_rows_batched" if batched else "_mtplx_gdn_rows", None)
    if not bound:
        return None
    min_s = MIN_BATCHED_ROWS if batched else MIN_ROWS
    if B < 1 or B > MAX_BATCH or S < min_s or S > MAX_ROWS:
        return None
    hv = int(module.num_v_heads)
    hk = int(module.num_k_heads)
    hd = int(module.head_v_dim)
    if batched:
        if not batch_bounds_supported(B, S, hv, hk, hd):
            return None
    elif B * hv > _MAX_METAL_GRID_TGS:
        return None
    context = launch_cuts.call_context()
    if context not in bound:
        if batched and S == 1 and EAGER_VERIFY in bound:
            from mtplx.attention_context import current_attention_phase

            if current_attention_phase() in ("decode", "ar_decode"):
                context = EAGER_VERIFY
            else:
                return None
        else:
            return None
    from mtplx.models import qwen4_exp as family

    use_stock_conv = batched or S > int(family._fused_conv_norm_rows_max_s())
    if batched:
        if S > 8:
            if S > int(getattr(module, "_mtplx_gdn_rows_batched_max_s", 8)):
                return None
            wide_bound = getattr(module, "_mtplx_gdn_rows_wide", None) or ()
            if (context, S) not in wide_bound:
                return None
    elif use_stock_conv or S > 8:
        wide_bound = getattr(module, "_mtplx_gdn_rows_wide", None) or ()
        if (context, S) not in wide_bound:
            return None
    if not launch_cuts.serves(CUT):
        return None
    if batched:
        if (
            mask is not None
            or cache is None
            or getattr(module, "training", False)
            or getattr(cache, "lengths", None) is not None
            or getattr(module.conv1d, "bias", None) is not None
            or int(module.head_k_dim) != hd
        ):
            launch_cuts.declined(CUT, "the batched rows kernel does not serve this call")
            return None
    elif not module._fused_conv_norm_rows_applies(B, min(S, 6), mask, cache):
        launch_cuts.declined(CUT, "the rows kernel does not serve this call")
        return None

    if family._boundary_capture_offsets(S, B, cache, mask):
        launch_cuts.declined(CUT, "a boundary capture inside the window")
        return None
    dtype = module.conv1d.weight.dtype
    if any(t.dtype != dtype for t in (qkv, z, a, b)):
        launch_cuts.declined(CUT, "rows in another element type")
        return None
    c = int(module.conv_dim)
    delta = cache[1]
    if delta is None:
        delta = mx.zeros((B, hv, hd, hd), dtype=mx.float32)
    elif delta.dtype != mx.float32:
        launch_cuts.declined(CUT, "the delta state is not float32")
        return None
    elif tuple(delta.shape) != (B, hv, hd, hd):
        launch_cuts.declined(CUT, "the delta state has another shape")
        return None
    conv_state = cache[0]
    if conv_state is None:
        conv_state = mx.zeros((B, 3, c), dtype=dtype)
    elif tuple(conv_state.shape) != (B, 3, c):
        launch_cuts.declined(CUT, "the conv state has another shape")
        return None

    if B == 1:
        qkv_in, z_in, a_in, b_in = qkv.squeeze(0), z.squeeze(0), a.squeeze(0), b.squeeze(0)
    else:
        qkv_in, z_in, a_in, b_in = qkv, z, a, b
    y, new_conv, new_delta, q, k, v = rows_step(
        qkv_in,
        z_in,
        a_in,
        b_in,
        conv_state,
        module.conv1d.weight,
        module.A_log,
        module.dt_bias,
        delta,
        module.norm.weight,
        eps=float(module.norm.eps),
        context=context,
        stock_conv=use_stock_conv,
    )
    launch_cuts.engaged(CUT)
    cache[0] = new_conv if tuple(new_conv.shape) == (B, 3, c) else new_conv.reshape(B, 3, c)
    if family._VERIFY_CAPTURE.get():
        cache._mtplx_verify_rows = (
            qkv,
            q.reshape(B, S, hk, hd),
            k.reshape(B, S, hk, hd),
            v.reshape(B, S, hv, hd),
            a,
            b,
        )
    cache[1] = (
        new_delta
        if tuple(new_delta.shape) == (B, hv, hd, hd)
        else new_delta.reshape(B, hv, hd, hd)
    )
    cache.advance(S)
    return family._linear(module.out_proj, y.reshape(B, S, -1))


def engagement() -> dict:
    return dict(_STATE)


def reset_for_tests() -> None:
    _STATE.update(
        installed=False,
        layers=0,
        bound=0,
        batched_bound=0,
        batched_proved=False,
        batched_reason=None,
        inline_silu={},
        contexts=(),
        reasons={},
    )
    _INLINE_SILU_CACHE.clear()
    beta_table.cache_clear()
    gate_table.cache_clear()
    silu_table.cache_clear()
    serving_threads.cache_clear()
