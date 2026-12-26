"""A recurrent layer's verify rows in one to three launches (launch cut ``recurrent_rows``, class A).

Between its four input projections and its output projection a recurrent
(gated delta) layer of the verify forward runs nine launches, six of them each
waiting on the one before:

1. two copies that lay the new rows after the convolution state and keep each
   row's state for the commit;
2. the depthwise convolution;
3. its activation;
4. the sigmoid of ``b`` and the decay chain of ``a`` (beside the others);
5. the delta recurrence with the key and query norms (a kernel of ours);
6. the RMS norm of the recurrence's rows;
7. the output gate.

The install selects a layout whose bits match the layer and whose GPU time improves on the chain.

* ``rows8``: two launches.  The first is the convolution, its activation, the
  gates, the norms and the recurrence, eight state rows a threadgroup, which
  is the partition of the recurrence kernel the layer runs today (16
  threadgroups a head, 512 on the 35B): a threadgroup works out its key
  head's 256 convolution channels and its own eight value channels, so the
  recurrence keeps every GPU core busy as it does today.  The output norm
  reduces over a whole head, which no threadgroup of that launch holds, so
  the norm and the output gate are a second launch, one simdgroup a head.
* ``head1024``, ``head768``, ``head512``, ``head256``: one launch, one threadgroup a value head of that
  many threads.  The head's convolution channels, its gates, its 128 by 128
  state rows and its 128 outputs all stay inside the threadgroup, so the norm
  needs no second launch; the price is 32 threadgroups where the recurrence
  has 512 today.
* ``prepare`` convolves each channel once. Overlapping convolution states
  are views of a single tape. The second launch runs the parent recurrence.
  The third normalizes and gates its output.
* ``wide512`` streams the current row's query and key from threadgroup memory
  during the recurrence at seven or eight dense verify rows.

Each layout writes what the capture-commit lane keeps of a verify
forward: each row's convolution state, the activated convolution rows, the
decay and the recurrence's tape.

Sizes are arguments (convolution channels, key width, value heads, value heads
a key head, the convolution's taps, rows, element type); the head width is 128,
which is what the statements below are written for (a lane owns four key
columns, a simdgroup one state row, the norm one simdgroup).

EXACTNESS.  Class A: every output bit equals the nine launches', because each
part repeats its parent's arithmetic in its parent's order:

* the convolution sums its taps in float32 in tap order and rounds once to the
  element type, as the library's depthwise kernel does.  The library ships no
  header for that kernel, so its form is found by trial (``_CONV_FORMS``) and
  held to the library's bits on every proof;
* the activation is not evaluated: it is read from a table of the live
  lowering at every 16-bit input (the fused one in a compiled step, the
  standalone sigmoid and multiply in an eager forward), made by the installed
  MLX on this GPU;
* beta is read from a table of the standalone sigmoid;
* the decay is evaluated with the library's own ``Exp`` and ``LogAddExp``
  operators, read from the installed headers, in the order the compiled chain
  applies them (``gdn_rows_fused``'s text), and compared with the chain at all
  65,536 inputs of every head of every layer bound;
* the key and query norms and the recurrence are the statements of the
  recurrence kernel this layer runs today (``gdn_capture``'s tape kernel),
  with its lane layout, so every ``simd_sum`` sees the values that kernel's
  sees;
* the RMS norm is MLX's single-row norm at 128 values (a lane sums four
  consecutive squares in order, one ``simd_sum``, IEEE division by the width,
  precise ``rsqrt``, a cast to the element type before the weight multiply);
* the output gate is the model library's float32 lowering read from a table
  (``silu(float32(z))`` at every 16-bit ``z``, made by the model library's own
  function), times the normed value in float32, rounded once.

Nothing here is trusted from argument alone.  ``install`` proves the kernel on
the first and the last recurrent layer of the model, with the layers' own
weights, at every width from one to eight rows and in both contexts, against the
launches the layer runs today, every output and every capture row bit for bit;
and the decay on every layer.  A width that fails keeps the nine launches and
is counted under the cut's name in ``/health``.

Scope: the verify forward's tape lane (``gdn_capture.gdn_forward_with_capture``),
batch 1, no mask, one to eight rows, a marked compiled step or the eager verify
forward.  Text and image turns run the same layers.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx
from mlx import nn

from mtplx.kernels import launch_cuts
from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY

CUT = "recurrent_rows"
DENSE_CUT = "dense_recurrent_rows"
LAYOUT_ENV = "MTPLX_RECURRENT_ROWS_LAYOUT"
WIDTHS = launch_cuts.DECODE_WIDTHS
CONTEXTS = (EAGER_VERIFY, COMPILED)
#: The head width the statements are written for.
HEAD = 128
#: The partitions of a head's work, in the order they are tried (the module's first lines say what each is).
LAYOUTS = ("rows8", "head512", "head768", "head256", "prepare", "head1024", "wide512")
#: State rows a threadgroup in ``rows8``: the layer's own recurrence kernel's.
ROWS_A_GROUP = 8
#: Ways the convolution's four-tap sum can be written; the first that gives the library's bits serves.
_CONV_FORMS = ("float", "fused", "typed")
#: Switches that pick another lane for part of this chain: with one set, the operator's choice stands.
_OTHER_LANES = (
    "MTPLX_LINEAR_CONV1D_CAPTURE",
    "MTPLX_NATIVE_GDN_TAIL",
    "MTPLX_FUSE_GDN_NORM_GATE",
    "MTPLX_GDN_OUT_QMV8",
    "MTPLX_LINEAR_GDN_TAPE_IMPL",
)
#: Where the model library defines its modules: the cut binds layers of those classes.
_LIBRARY = "mlx_lm."
_ATTR = "_mtplx_recurrent_rows"

_ENGAGED: set[tuple[int, str]] = set()
_REPORT: dict[str, Any] = {}


class Unfit(Exception):
    """A recurrent layer the kernel does not read; the reason is the message."""


@dataclass(frozen=True)
class Sizes:
    conv_dim: int
    key_dim: int
    heads_v: int
    heads_k: int
    keep: int  # convolution taps but the last: the rows of state it keeps
    dtype: mx.Dtype
    a_log: mx.Dtype
    eps: float

    @property
    def value_dim(self) -> int:
        return self.heads_v * HEAD

    def describe(self) -> str:
        return (
            f"{self.conv_dim} convolution channels, {self.heads_v} value heads on {self.heads_k} key heads of "
            f"{HEAD}, {self.keep + 1} taps, {self.dtype}"
        )


def of_module(gdn: Any) -> Sizes:
    """The sizes of a recurrent layer, or ``Unfit``."""

    try:
        heads_v, heads_k = int(gdn.num_v_heads), int(gdn.num_k_heads)
        head_k, head_v = int(gdn.head_k_dim), int(gdn.head_v_dim)
        conv_dim, key_dim = int(gdn.conv_dim), int(gdn.key_dim)
        weight = gdn.conv1d.weight
        norm_weight, eps = gdn.norm.weight, float(gdn.norm.eps)
        a_log, dt_bias = gdn.A_log, gdn.dt_bias
    except AttributeError as exc:
        raise Unfit(f"not a recurrent layer of the shape this kernel reads ({exc})") from None
    if getattr(gdn, "sharding_group", None) is not None:
        raise Unfit("the layer is split across devices")
    if head_k != HEAD or head_v != HEAD:
        raise Unfit(f"heads of {head_k} keys and {head_v} values (the kernel is written for {HEAD})")
    if heads_k <= 0 or heads_v % heads_k != 0 or key_dim != heads_k * HEAD:
        raise Unfit(f"{heads_v} value heads on {heads_k} key heads")
    if conv_dim != 2 * key_dim + heads_v * HEAD:
        raise Unfit(f"{conv_dim} convolution channels for {key_dim} keys and {heads_v * HEAD} values")
    if weight.ndim != 3 or int(weight.shape[0]) != conv_dim or int(weight.shape[2]) != 1 or int(weight.shape[1]) < 2:
        raise Unfit(f"a convolution of shape {tuple(weight.shape)}")
    if "bias" in gdn.conv1d:
        raise Unfit("the convolution has a bias")
    dtype = weight.dtype
    if dtype not in (mx.bfloat16, mx.float16):
        raise Unfit(f"the layer is {dtype}")
    if dt_bias.dtype != dtype or norm_weight.dtype != dtype or tuple(norm_weight.shape) != (HEAD,):
        raise Unfit("the gate bias or the norm weight is of another type or size")
    if a_log.dtype not in (mx.float32, dtype) or tuple(a_log.shape) != (heads_v,) or tuple(dt_bias.shape) != (heads_v,):
        raise Unfit("the decay's parameters are of another type or size")
    if _gate_function(gdn) is None:
        raise Unfit("the output gate is not the model library's float32 gate")
    return Sizes(conv_dim, key_dim, heads_v, heads_k, int(weight.shape[1]) - 1, dtype, a_log.dtype, eps)


def _gate_function(gdn: Any):
    """The model library's compiled output gate, as the layer's norm calls it."""

    return getattr(sys.modules.get(type(gdn.norm).__module__), "_precise_swiglu", None)


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------

_CONV = {
    # float32 partial sum, taps in order, one rounding at the end
    "float": """
            float acc = 0.0f;
            for (int k = 0; k <= KEEP; ++k) {
                acc += static_cast<float>(RR_STREAM(s + k, g)) * cw[g * (uint)(KEEP + 1) + (uint)k];
            }
            const T conv = static_cast<T>(acc);
""",
    # the same with each product folded into the add
    "fused": """
            float acc = 0.0f;
            for (int k = 0; k <= KEEP; ++k) {
                acc = metal::fma(static_cast<float>(RR_STREAM(s + k, g)), static_cast<float>(cw[g * (uint)(KEEP + 1) + (uint)k]), acc);
            }
            const T conv = static_cast<T>(acc);
""",
    # the partial sum kept in the element type
    "typed": """
            T acc = T(0);
            for (int k = 0; k <= KEEP; ++k) {
                acc = static_cast<T>(static_cast<float>(acc) + static_cast<float>(RR_STREAM(s + k, g)) * cw[g * (uint)(KEEP + 1) + (uint)k]);
            }
            const T conv = acc;
""",
}

_SOURCE = r"""
    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per q/k channel

    threadgroup float qn[S * HD];
    threadgroup float kn[S * HD];
    threadgroup float vn[S * HD];
    threadgroup float outv[S * HD];
    threadgroup float decay[S];
    threadgroup float beta[S];

    // stream(t): t < KEEP is convolution state row t, else this forward's row t - KEEP
    #define RR_STREAM(t, g) ((t) < KEEP ? state[(size_t)(t) * C + (g)] : xnew[(size_t)((t) - KEEP) * C + (g)])

    // ---- convolution and activation over this head's q, k and v channels, every row;
    //      each row's convolution state and activated row for the commit ----
    for (uint task = tid; task < 3u * uint(HD) * uint(S); task += uint(THREADS)) {
        const uint i = task % (3u * uint(HD));
        const int s = int(task / (3u * uint(HD)));
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const bool writes = i >= 2u * (uint)HD || owner;
%(conv)s
        const T activated = silu_table[as_type<ushort>(conv)];
        const float value = static_cast<float>(activated);
        if (i < (uint)HD) {
            qn[s * HD + (int)i] = value;
        } else if (i < 2u * (uint)HD) {
            kn[s * HD + (int)(i - (uint)HD)] = value;
        } else {
            vn[s * HD + (int)(i - 2u * (uint)HD)] = value;
        }
        if (writes) {
            conv_out[(size_t)s * C + g] = activated;
            for (int k = 0; k < KEEP; ++k) {
                const T retained = RR_STREAM(s + 1 + k, g);
                conv_states[((size_t)s * KEEP + (size_t)k) * C + g] = retained;
                if (s == S - 1) conv_last[(size_t)k * C + g] = retained;
            }
        }
    }
    #undef RR_STREAM
    // the two gates of each row, one thread a row
    if (tid < (uint)S) {
        const T a = arow[(size_t)tid * HV + hv];
        const T b = brow[(size_t)tid * HV + hv];
        const float rate = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        decay[tid] = rate;
        beta[tid] = static_cast<float>(beta_table[as_type<ushort>(b)]);
        g_out[(size_t)tid * HV + hv] = rate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- key and query norms: simdgroup 0 the query head, simdgroup 1 the key head;
    //      a lane owns four consecutive columns ----
    const float inv_scale = 1.0f / metal::sqrt(float(HD));
    const float q_scale = inv_scale * inv_scale;
    const float k_scale = static_cast<float>(static_cast<T>(inv_scale));
    for (int job = int(sg); job < 2 * S; job += NSG) {
        const int s = job / 2;
        const bool query = job % 2 == 0;
        float raw[4];
        float sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int at = s * HD + 4 * (int)lane + i;
            raw[i] = query ? qn[at] : kn[at];
            sum += raw[i] * raw[i];
        }
        sum = simd_sum(sum);
        const float inv = metal::precise::rsqrt(sum / float(HD) + 1.0e-6f);
        for (int i = 0; i < 4; ++i) {
            const int at = s * HD + 4 * (int)lane + i;
            const T normed = static_cast<T>(raw[i] * inv);
            if (query) {
                qn[at] = static_cast<float>(static_cast<T>(static_cast<float>(normed) * q_scale));
            } else {
                kn[at] = static_cast<float>(static_cast<T>(static_cast<float>(normed) * k_scale));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence: a simdgroup owns state rows sg, sg + NSG, ...;
    //      a lane owns four consecutive key columns of each ----
    // Wide verifies read the current row from shared memory. Keeping all
    // eight queries and keys in each lane's registers reduces occupancy.
    #if RR_WIDE
    #define RR_KEY(t, i) kn[(t) * HD + 4u * lane + (i)]
    #define RR_QUERY(t, i) qn[(t) * HD + 4u * lane + (i)]
    #else
    float kr[S][4];
    float qr[S][4];
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = kn[t * HD + 4 * (int)lane + i];
            qr[t][i] = qn[t * HD + 4 * (int)lane + i];
        }
    }
    #define RR_KEY(t, i) kr[t][i]
    #define RR_QUERY(t, i) qr[t][i]
    #endif
    for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
        const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
        float st[4];
        for (int i = 0; i < 4; ++i) {
            st[i] = static_cast<float>(dstate[srow + (size_t)i]);
        }
        #if RR_WIDE
        #pragma clang loop unroll(disable)
        #endif
        for (int t = 0; t < S; ++t) {
            const float g_t = decay[t];
            float kv_mem = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] * g_t;
                kv_mem += st[i] * RR_KEY(t, i);
            }
            kv_mem = simd_sum(kv_mem);

            const float delta = (vn[t * HD + (int)dv] - kv_mem) * beta[t];

            float out = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] + RR_KEY(t, i) * delta;
                out += st[i] * RR_QUERY(t, i);
            }
            out = simd_sum(out);
            if (lane == 0u) {
                outv[t * HD + (int)dv] = static_cast<float>(static_cast<T>(out));
                tape[((size_t)t * HV + hv) * HD + dv] = delta;
            }
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(static_cast<StT>(st[i]));
            }
        }
        for (int i = 0; i < 4; ++i) {
            final_state[srow + (size_t)i] = static_cast<StT>(st[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #undef RR_KEY
    #undef RR_QUERY
    // ---- RMS norm of each row's 128 outputs and the output gate: simdgroup s owns row s ----
    if (sg < (uint)S) {
        T values[4];
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const T value = static_cast<T>(outv[sg * (uint)HD + 4u * lane + i]);
            values[i] = value;
            const float f = float(value);
            total += f * f;
        }
        const float sum = simd_sum(total);
        const float inv = metal::precise::rsqrt(metal::precise::divide(sum, float(HD)) + NORM_EPS);
        for (uint i = 0; i < 4u; ++i) {
            const uint e = 4u * lane + i;
            const T unit = static_cast<T>(float(values[i]) * inv);
            const T normed = norm_w[e] * unit;
            const T z = zrow[(size_t)sg * (HV * HD) + hv * (uint)HD + e];
            const float gate = gate_table[as_type<ushort>(z)];
            y[(size_t)sg * (HV * HD) + hv * (uint)HD + e] = static_cast<T>(gate * float(normed));
        }
    }
"""

_INPUTS = [
    "xnew", "zrow", "arow", "brow", "state", "cw", "A_log", "dt_bias", "dstate", "norm_w",
    "silu_table", "beta_table", "gate_table",
]
_OUTPUTS = ["y", "conv_out", "conv_states", "g_out", "final_state", "tape", "conv_last"]

#: ``rows8``, first launch.  A threadgroup is eight state rows of one value head: 256 threads, a simdgroup a state
#: row, a lane four key columns, exactly the layer's recurrence kernel's.  Thread ``tid`` also owns one of the key
#: head's 256 convolution channels.
_SPLIT_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint local = thread_position_in_threadgroup.y;
    const uint tid = local * 32u + lane;
    const uint dv = thread_position_in_grid.y;
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool first = threadgroup_position_in_grid.y == 0u;      // one writer per head's gates
    const bool owner = first && (hv % (uint)HV_PER_HK) == 0u;     // one writer per q/k channel

    threadgroup float qn[S * HD];
    threadgroup float kn[S * HD];
    threadgroup float vn[S * TGY];
    threadgroup float decay[S];
    threadgroup float beta[S];

    // stream(t): t < KEEP is convolution state row t, else this forward's row t - KEEP
    #define RR_STREAM(t, g) ((t) < KEEP ? state[(size_t)(t) * C + (g)] : xnew[(size_t)((t) - KEEP) * C + (g)])

    // ---- convolution and activation of the key head's q and k channels, every row ----
    for (uint i = tid; i < 2u * (uint)HD; i += 32u * (uint)TGY) {
        const uint g = i < (uint)HD ? hk * (uint)HD + i : (uint)QK + hk * (uint)HD + (i - (uint)HD);
        for (int s = 0; s < S; ++s) {
%(conv)s
            const T activated = silu_table[as_type<ushort>(conv)];
            if (i < (uint)HD) {
                qn[s * HD + (int)i] = static_cast<float>(activated);
            } else {
                kn[s * HD + (int)(i - (uint)HD)] = static_cast<float>(activated);
            }
            if (owner) {
                conv_out[(size_t)s * C + g] = activated;
                for (int k = 0; k < KEEP; ++k) {
                    const T retained = RR_STREAM(s + 1 + k, g);
                    conv_states[((size_t)s * KEEP + (size_t)k) * C + g] = retained;
                    if (s == S - 1) conv_last[(size_t)k * C + g] = retained;
                }
            }
        }
    }
    // ---- this state row's value channel, every row: the simdgroup's first lane ----
    if (lane == 0u) {
        const uint g = 2u * (uint)QK + hv * (uint)HD + dv;
        for (int s = 0; s < S; ++s) {
%(conv)s
            const T activated = silu_table[as_type<ushort>(conv)];
            vn[s * TGY + (int)local] = static_cast<float>(activated);
            conv_out[(size_t)s * C + g] = activated;
            for (int k = 0; k < KEEP; ++k) {
                const T retained = RR_STREAM(s + 1 + k, g);
                conv_states[((size_t)s * KEEP + (size_t)k) * C + g] = retained;
                if (s == S - 1) conv_last[(size_t)k * C + g] = retained;
            }
        }
    }
    #undef RR_STREAM
    // ---- the two gates of each row, one thread a row ----
    if (tid < (uint)S) {
        const T a = arow[(size_t)tid * HV + hv];
        const T b = brow[(size_t)tid * HV + hv];
        const float rate = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        decay[tid] = rate;
        beta[tid] = static_cast<float>(beta_table[as_type<ushort>(b)]);
        if (first) {
            g_out[(size_t)tid * HV + hv] = rate;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- key and query norms of every row: the first simdgroup, as the layer's recurrence kernel ----
    const float inv_scale = 1.0f / metal::sqrt(float(HD));
    const float q_scale = inv_scale * inv_scale;
    const float k_scale = static_cast<float>(static_cast<T>(inv_scale));
    if (local == 0u) {
        for (int s = 0; s < S; ++s) {
            float q_sum = 0.0f;
            float k_sum = 0.0f;
            float q_raw[4];
            float k_raw[4];
            for (int i = 0; i < 4; ++i) {
                const int at = s * HD + 4 * (int)lane + i;
                q_raw[i] = qn[at];
                k_raw[i] = kn[at];
                q_sum += q_raw[i] * q_raw[i];
                k_sum += k_raw[i] * k_raw[i];
            }
            q_sum = simd_sum(q_sum);
            k_sum = simd_sum(k_sum);
            const float q_inv = metal::precise::rsqrt(q_sum / float(HD) + 1.0e-6f);
            const float k_inv = metal::precise::rsqrt(k_sum / float(HD) + 1.0e-6f);
            for (int i = 0; i < 4; ++i) {
                const int at = s * HD + 4 * (int)lane + i;
                const T q_norm = static_cast<T>(q_raw[i] * q_inv);
                const T k_norm = static_cast<T>(k_raw[i] * k_inv);
                qn[at] = static_cast<float>(static_cast<T>(static_cast<float>(q_norm) * q_scale));
                kn[at] = static_cast<float>(static_cast<T>(static_cast<float>(k_norm) * k_scale));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence over this simdgroup's state row; a lane owns four consecutive key columns ----
    float kr[S][4];
    float qr[S][4];
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = kn[t * HD + 4 * (int)lane + i];
            qr[t][i] = qn[t * HD + 4 * (int)lane + i];
        }
    }
    const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
    float st[4];
    for (int i = 0; i < 4; ++i) {
        st[i] = static_cast<float>(dstate[srow + (size_t)i]);
    }
    for (int t = 0; t < S; ++t) {
        const float g_t = decay[t];
        float kv_mem = 0.0f;
        for (int i = 0; i < 4; ++i) {
            st[i] = st[i] * g_t;
            kv_mem += st[i] * kr[t][i];
        }
        kv_mem = simd_sum(kv_mem);

        const float delta = (vn[t * TGY + (int)local] - kv_mem) * beta[t];

        float out = 0.0f;
        for (int i = 0; i < 4; ++i) {
            st[i] = st[i] + kr[t][i] * delta;
            out += st[i] * qr[t][i];
        }
        out = simd_sum(out);
        if (lane == 0u) {
            out_rows[((size_t)t * HV + hv) * HD + dv] = static_cast<T>(out);
            tape[((size_t)t * HV + hv) * HD + dv] = delta;
        }
        for (int i = 0; i < 4; ++i) {
            st[i] = static_cast<float>(static_cast<StT>(st[i]));
        }
    }
    for (int i = 0; i < 4; ++i) {
        final_state[srow + (size_t)i] = static_cast<StT>(st[i]);
    }
"""

_SPLIT_INPUTS = ["xnew", "arow", "brow", "state", "cw", "A_log", "dt_bias", "dstate", "silu_table", "beta_table"]
_SPLIT_OUTPUTS = ["out_rows", "conv_out", "conv_states", "g_out", "final_state", "tape", "conv_last"]

#: ``rows8``, second launch: the RMS norm of one head's 128 outputs of one row and the output gate, one simdgroup.
_GATE_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = thread_position_in_grid.y;
    const uint hv = thread_position_in_grid.z;
    const size_t base = ((size_t)row * HV + hv) * HD;
    T values[4];
    float total = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const T value = out_rows[base + 4u * lane + i];
        values[i] = value;
        const float f = float(value);
        total += f * f;
    }
    const float sum = simd_sum(total);
    const float inv = metal::precise::rsqrt(metal::precise::divide(sum, float(HD)) + NORM_EPS);
    for (uint i = 0; i < 4u; ++i) {
        const uint e = 4u * lane + i;
        const T unit = static_cast<T>(float(values[i]) * inv);
        const T normed = norm_w[e] * unit;
        const float gate = gate_table[as_type<ushort>(zrow[base + e])];
        y[base + e] = static_cast<T>(gate * float(normed));
    }
"""

_GATE_INPUTS = ["out_rows", "zrow", "norm_w", "gate_table"]
_GATE_OUTPUTS = ["y"]


def _stream_heads(source, head_index, *, split):
    """Offset only request-owned operands. Each stream runs the original head's reduction."""
    banks = """
    const size_t stream = size_t(HEAD_INDEX / uint(HV));
    const uint hv = HEAD_INDEX % uint(HV);
    xnew += stream * S * C;
    arow += stream * S * HV;
    brow += stream * S * HV;
    state += stream * KEEP * C;
    dstate += stream * HV * HD * HD;
    conv_out += stream * S * C;
    conv_states += stream * S * KEEP * C;
    g_out += stream * S * HV;
    final_state += stream * HV * HD * HD;
    tape += stream * S * HV * HD;
    conv_last += stream * KEEP * C;
    """
    banks += ("out_rows += stream * S * HV * HD;" if split else
              "zrow += stream * S * HV * HD; y += stream * S * HV * HD;")
    return source.replace(f"const uint hv = {head_index};", banks.replace("HEAD_INDEX", head_index), 1)


@lru_cache(maxsize=None)
def _kernel(sizes: Sizes, rows: int, threads: int, form: str, cohort: bool = False, *, wide=False):
    import hashlib

    from mtplx.kernels import gdn_rows_fused

    ops, why = gdn_rows_fused._library_ops()
    if ops is None:
        raise RuntimeError(why)
    header = (
        ops
        + gdn_rows_fused._DECAY
        + f"constant constexpr float NORM_EPS = {gdn_rows_fused._eps_literal(sizes.eps)};\n"
        + f"#define RR_WIDE {int(wide)}\n"
        + f"constant constexpr int THREADS = {int(threads)};\n"
        + f"constant constexpr int S = {int(rows)};\n"
        + f"constant constexpr int C = {sizes.conv_dim};\n"
        + f"constant constexpr int QK = {sizes.key_dim};\n"
        + f"constant constexpr int HD = {HEAD};\n"
        + f"constant constexpr int HV = {sizes.heads_v};\n"
        + f"constant constexpr int HV_PER_HK = {sizes.heads_v // sizes.heads_k};\n"
        + f"constant constexpr int KEEP = {sizes.keep};\n"
    )
    source = _SOURCE.replace("%(conv)s", _CONV[form])
    if cohort:
        source = _stream_heads(source, "threadgroup_position_in_grid.z", split=False)
    digest = hashlib.sha1((header + "\0" + source).encode()).hexdigest()[:12]
    return mx.fast.metal_kernel(
        name=f"mtplx_recurrent_rows_{digest}",
        input_names=_INPUTS,
        output_names=_OUTPUTS,
        header=header,
        source=source,
    )


@lru_cache(maxsize=None)
def _split_kernel(sizes: Sizes, rows: int, form: str, cohort: bool = False):
    import hashlib

    from mtplx.kernels import gdn_rows_fused

    ops, why = gdn_rows_fused._library_ops()
    if ops is None:
        raise RuntimeError(why)
    header = (
        ops
        + gdn_rows_fused._DECAY
        + f"constant constexpr int TGY = {ROWS_A_GROUP};\n"
        + f"constant constexpr int S = {int(rows)};\n"
        + f"constant constexpr int C = {sizes.conv_dim};\n"
        + f"constant constexpr int QK = {sizes.key_dim};\n"
        + f"constant constexpr int HD = {HEAD};\n"
        + f"constant constexpr int HV = {sizes.heads_v};\n"
        + f"constant constexpr int HV_PER_HK = {sizes.heads_v // sizes.heads_k};\n"
        + f"constant constexpr int KEEP = {sizes.keep};\n"
    )
    source = _SPLIT_SOURCE.replace("%(conv)s", _CONV[form])
    if cohort:
        source = _stream_heads(source, "thread_position_in_grid.z", split=True)
    digest = hashlib.sha1((header + "\0" + source).encode()).hexdigest()[:12]
    return mx.fast.metal_kernel(
        name=f"mtplx_recurrent_rows8_{digest}",
        input_names=_SPLIT_INPUTS,
        output_names=_SPLIT_OUTPUTS,
        header=header,
        source=source,
    )


@lru_cache(maxsize=None)
def _gate_kernel(sizes: Sizes):
    import hashlib

    from mtplx.kernels import gdn_rows_fused

    header = (
        f"constant constexpr float NORM_EPS = {gdn_rows_fused._eps_literal(sizes.eps)};\n"
        + f"constant constexpr int HD = {HEAD};\n"
        + f"constant constexpr int HV = {sizes.heads_v};\n"
    )
    digest = hashlib.sha1((header + "\0" + _GATE_SOURCE).encode()).hexdigest()[:12]
    return mx.fast.metal_kernel(
        name=f"mtplx_recurrent_gate_{digest}",
        input_names=_GATE_INPUTS,
        output_names=_GATE_OUTPUTS,
        header=header,
        source=_GATE_SOURCE,
    )


@lru_cache(maxsize=None)
def _prepare_kernel(form: str, cohort: bool = False):
    """Convolve each projected channel once and retain the overlapping state windows on one tape."""
    import hashlib

    from mtplx.kernels import gdn_rows_fused

    ops, why = gdn_rows_fused._library_ops()
    if ops is None:
        raise RuntimeError(why)
    source = r"""
        const uint g = thread_position_in_grid.x;
        const int s = thread_position_in_grid.y;
        const size_t at = (size_t)s * C + g;
        #define RR_STREAM(t, g) ((t) < KEEP ? state[(size_t)(t) * C + (g)] : xnew[(size_t)((t) - KEEP) * C + (g)])
        %(conv)s
        conv_out[at] = silu_table[as_type<ushort>(conv)];
        if (s == ROWS - 1) {
            for (int k = 0; k < KEEP; ++k) conv_last[k * C + g] = RR_STREAM(s + 1 + k, g);
        }
        #undef RR_STREAM
        state_tape[at + (KEEP - 1) * C] = xnew[at];
        if (s == 0) {
            for (int i = 1; i < KEEP; ++i) {
                state_tape[(i - 1) * C + g] = state[i * C + g];
            }
        }
        if (g < HV) {
            const size_t gate = (size_t)s * HV + g;
            decay[gate] = gdn_rows_decay(float(A_log[g]), arow[gate], dt_bias[g]);
            beta[gate] = beta_table[as_type<ushort>(brow[gate])];
        }
    """.replace("%(conv)s", _CONV[form])
    if cohort:
        source = """
            const size_t stream = thread_position_in_grid.z;
            xnew += stream * ROWS * C; conv_out += stream * ROWS * C;
            state += stream * KEEP * C; conv_last += stream * KEEP * C;
            state_tape += stream * (ROWS + KEEP - 1) * C;
            arow += stream * ROWS * HV; brow += stream * ROWS * HV;
            decay += stream * ROWS * HV; beta += stream * ROWS * HV;
        """ + source
    header = ops + gdn_rows_fused._DECAY
    digest = hashlib.sha1((header + "\0" + source).encode()).hexdigest()[:12]
    return mx.fast.metal_kernel(
        name=f"mtplx_recurrent_prepare_{digest}",
        input_names=["xnew", "arow", "brow", "state", "cw", "A_log", "dt_bias", "silu_table", "beta_table"],
        output_names=["conv_out", "state_tape", "decay", "beta", "conv_last"], header=header, source=source,
    )


def _prepared_rows(gdn, sizes, context, form, qkv, z, a, b, conv_state, dstate, *, final_conv=False, streams=1):
    """One convolution and gate preparation, the parent recurrence, then its output norm and gate."""
    from mtplx import gdn_capture
    from mtplx.kernels import gdn_rows_fused

    total, c = qkv.shape
    rows = total // streams
    hv, keep, dtype = sizes.heads_v, sizes.keep, sizes.dtype
    conv_out, state_tape, g, beta, last = _prepare_kernel(form, streams > 1)(
        inputs=[qkv, a, b, conv_state, gdn.conv1d.weight, gdn.A_log, gdn.dt_bias,
                silu_table(dtype, context), gdn_rows_fused.beta_table(dtype)],
        template=[("T", dtype), ("C", c), ("HV", hv), ("KEEP", keep), ("ROWS", rows)],
        grid=(c, rows, streams), threadgroup=(min(c, 256), 1, 1),
        output_shapes=[(total, c), (streams * (rows + keep - 1), c), (total, hv), (total, hv), (streams * keep, c)],
        output_dtypes=[dtype, dtype, mx.float32, dtype, dtype],
    )
    windows = mx.as_strided(state_tape, shape=(streams, rows, keep, c),
                            strides=((rows + keep - 1) * c, c, c, 1)).reshape(total, keep, c)
    out, final_state, tape = gdn_capture._linear_gated_delta_from_conv_tape_capture(
        conv_out.reshape(streams, rows, c), g.reshape(streams, rows, hv),
        beta.reshape(streams, rows, hv), dstate.reshape(streams, hv, HEAD, HEAD), gdn
    )
    (y,) = _gate_kernel(sizes)(
        inputs=[out, z, gdn.norm.weight, gate_table(gdn, dtype)], template=[("T", dtype)],
        grid=(32, total, hv), threadgroup=(32, 1, 1), output_shapes=[(total, sizes.value_dim)], output_dtypes=[dtype],
    )
    outputs = (y, conv_out, windows, g, final_state.reshape(streams * hv, HEAD, HEAD), tape.reshape(total, hv, HEAD))
    return (*outputs, last) if final_conv else outputs


def _layout_threadgroup_size(layout: str) -> int:
    if layout == "head1024":
        return 1024
    if layout == "head768":
        return 768
    if layout in ("head512", "wide512"):
        return 512
    return 256


def _filter_layouts_for_device(candidates: tuple[str, ...]) -> tuple[str, ...]:
    from mtplx.kernels.hc_prefill import device_threadgroup_cap

    tg_cap = int(device_threadgroup_cap())
    kept = tuple(layout for layout in candidates if _layout_threadgroup_size(layout) <= tg_cap)
    return kept or candidates


def layouts(rows: int = 4, *, dense: bool = False) -> tuple[str, ...]:
    """Order the bit checks. With a proof cache, the fastest qualifying layout wins."""
    if dense:
        # Only the partitions qualified on dense trunks enter their default race.
        available = ("wide512", "head512") if rows >= 7 else ("head512", "head256", "head1024")
        available = _filter_layouts_for_device(available)
        choice = (os.environ.get(LAYOUT_ENV) or "").strip().lower()
        return tuple(layout for layout in available if layout.startswith(choice)) or available
    # A whole head removes the gate launch at narrow widths. Wide rows amortize
    # a separate convolution across all the state-row groups of a head.
    if rows <= 2:
        raw = ("head512", "head768", "prepare", "rows8", "head256")
    elif rows <= 6:
        raw = ("head768", "head512", "prepare", "rows8", "head256")
    else:
        raw = ("prepare", "head768", "head512", "rows8", "head256")
    return _filter_layouts_for_device(raw)


def launches(layout: str) -> int:
    """Launches a layer runs under ``layout`` in place of nine."""

    if layout == "prepare":
        return 3
    return 2 if layout.startswith("rows") else 1


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _all_inputs(dtype) -> mx.array:
    return mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)


@lru_cache(maxsize=8)
def silu_table(dtype, context: str) -> mx.array:
    """The convolution's activation at every 16-bit input, as ``context`` lowers it.  Built outside any trace."""

    values = _all_inputs(dtype)
    table = (mx.compile(nn.silu) if context == COMPILED else nn.silu)(values)
    mx.eval(table)
    return table


#: (the gate function's identity, element type) -> ``silu(float32(z))`` at every 16-bit ``z``.
_GATE_TABLES: dict[tuple[int, Any], mx.array] = {}


def gate_table(gdn: Any, dtype) -> mx.array:
    """The output gate's float32 half at every 16-bit ``z``, made by the model library's own function."""

    fn = _gate_function(gdn)
    key = (id(fn), dtype)
    table = _GATE_TABLES.get(key)
    if table is None:
        # h only names the result's type; the value is the gate times one, in float32.
        table = fn(mx.zeros((1,), dtype=mx.float32), _all_inputs(dtype), mx.ones((1 << 16,), dtype=mx.float32))
        mx.eval(table)
        _GATE_TABLES[key] = table
    return table


# ---------------------------------------------------------------------------
# The launch, and the launches it replaces
# ---------------------------------------------------------------------------


def launch(gdn: Any, sizes: Sizes, context: str, layout: str, form: str, qkv, z, a, b, conv_state, dstate, *, final_conv=False, streams=1):
    """``(y, conv_out, conv_states, g, final_state, tape)`` for ``S`` rows in ``launches(layout)`` launches.

    ``qkv [S, C]``, ``z [S, Hv * 128]``, ``a`` and ``b [S, Hv]`` as the input
    projections wrote them; ``conv_state [keep, C]``; ``dstate [Hv, 128, 128]``.
    ``y [S, Hv * 128]`` is the gated, normed output the output projection
    takes; the other five are what the tape lane captures. With ``final_conv``
    the last array is the ready-to-install contiguous convolution state.
    """

    from mtplx.kernels import gdn_rows_fused

    total_rows = int(qkv.shape[0])
    rows = total_rows // streams
    c, hv = sizes.conv_dim, sizes.heads_v
    if layout == "prepare":
        return _prepared_rows(gdn, sizes, context, form, qkv, z, a, b, conv_state, dstate,
                              final_conv=final_conv, streams=streams)
    if layout.startswith("rows"):
        out_rows, conv_out, conv_states, g, final_state, tape, last = _split_kernel(sizes, rows, form, streams > 1)(
            inputs=[
                qkv,
                a,
                b,
                conv_state,
                gdn.conv1d.weight.reshape(c, sizes.keep + 1),
                gdn.A_log,
                gdn.dt_bias,
                dstate,
                silu_table(sizes.dtype, context),
                gdn_rows_fused.beta_table(sizes.dtype),
            ],
            template=[("T", sizes.dtype), ("StT", dstate.dtype)],
            grid=(32, HEAD, hv * streams),
            threadgroup=(32, ROWS_A_GROUP, 1),
            output_shapes=[(total_rows, hv, HEAD), (total_rows, c), (total_rows, sizes.keep, c), (total_rows, hv),
                           (streams * hv, HEAD, HEAD), (total_rows, hv, HEAD), (streams * sizes.keep, c)],
            output_dtypes=[sizes.dtype, sizes.dtype, sizes.dtype, mx.float32, dstate.dtype, mx.float32, sizes.dtype],
        )
        (y,) = _gate_kernel(sizes)(
            inputs=[out_rows, z, gdn.norm.weight, gate_table(gdn, sizes.dtype)],
            template=[("T", sizes.dtype)],
            grid=(32, total_rows, hv),
            threadgroup=(32, 1, 1),
            output_shapes=[(total_rows, hv * HEAD)],
            output_dtypes=[sizes.dtype],
        )
        outputs = (y, conv_out, conv_states, g, final_state, tape)
        return (*outputs, last) if final_conv else outputs
    wide = layout == "wide512"
    threads = 512 if wide else int(layout[len("head"):])
    outputs = _kernel(sizes, rows, threads, form, streams > 1, wide=wide)(
        inputs=[
            qkv,
            z,
            a,
            b,
            conv_state,
            gdn.conv1d.weight.reshape(c, sizes.keep + 1),
            gdn.A_log,
            gdn.dt_bias,
            dstate,
            gdn.norm.weight,
            silu_table(sizes.dtype, context),
            gdn_rows_fused.beta_table(sizes.dtype),
            gate_table(gdn, sizes.dtype),
        ],
        template=[("T", sizes.dtype), ("StT", dstate.dtype)],
        grid=(int(threads), 1, hv * streams),
        threadgroup=(int(threads), 1, 1),
        output_shapes=[(total_rows, hv * HEAD), (total_rows, c), (total_rows, sizes.keep, c), (total_rows, hv),
                       (streams * hv, HEAD, HEAD), (total_rows, hv, HEAD), (streams * sizes.keep, c)],
        output_dtypes=[sizes.dtype, sizes.dtype, sizes.dtype, mx.float32, dstate.dtype, mx.float32, sizes.dtype],
    )
    return tuple(outputs) if final_conv else tuple(outputs[:-1])


def other_lane_requested():
    return any((os.environ.get(name) or "").strip().lower() not in ("", "0", "false", "no", "off")
               for name in _OTHER_LANES)


def chain(gdn: Any, sizes: Sizes, qkv, z, a, b, conv_state, dstate, *, final_conv=False):
    """The same six arrays by the launches the layer runs today, in its order."""

    from mtplx import gdn_capture

    rows = int(qkv.shape[0])
    hv = sizes.heads_v
    result = gdn_capture._stock_tape_rows(gdn, qkv[None], z.reshape(1, rows, hv, HEAD),
                                          a[None], b[None], conv_state[None], dstate[None])
    if result is None:
        raise RuntimeError("the layer's recurrence kernel does not serve here")
    y, conv_out, conv_states, g, final_state, tape, last_conv = result
    outputs = (
        y.reshape(rows, hv * HEAD),
        conv_out.reshape(rows, sizes.conv_dim),
        conv_states.reshape(rows, sizes.keep, sizes.conv_dim),
        g.reshape(rows, hv),
        final_state.reshape(hv, HEAD, HEAD),
        tape.reshape(rows, hv, HEAD),
    )
    if final_conv:
        return (*outputs, last_conv.reshape(sizes.keep, sizes.conv_dim))
    return outputs


# ---------------------------------------------------------------------------
# Proofs
# ---------------------------------------------------------------------------


def _same(a: mx.array, b: mx.array) -> bool:
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    unsigned = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return bool(mx.all(a.view(unsigned) == b.view(unsigned)).item())


def _run(context: str, fn, *args):
    out = (mx.compile(fn) if context == COMPILED else fn)(*args)
    mx.eval(*out)
    return out


def _operands(sizes: Sizes, rows: int, seed: int, spread: float):
    """Rows as the projections write them, a convolution state and a recurrence state."""

    keys = mx.random.split(mx.random.key(seed), 6)
    c, hv = sizes.conv_dim, sizes.heads_v

    def normal(key, *shape, scale=1.0, dtype=None):
        return (mx.random.normal(shape, key=key) * scale).astype(dtype or sizes.dtype)

    return (
        normal(keys[0], rows, c, scale=spread),
        normal(keys[1], rows, hv * HEAD, scale=spread),
        normal(keys[2], rows, hv, scale=2.0),
        normal(keys[3], rows, hv, scale=2.0),
        normal(keys[4], sizes.keep, c, scale=spread),
        normal(keys[5], hv, HEAD, HEAD, scale=0.25, dtype=mx.float32),
    )


_NAMES = ("the gated rows", "the activated convolution rows", "the convolution states", "the decay",
          "the state", "the tape", "the final convolution state")


def prove(gdn: Any, sizes: Sizes, rows: int, context: str, seed: int, *, candidates=None) -> tuple[Optional[tuple[str, str]], Optional[str]]:
    """``(layout, convolution form)`` under which the launch gives the chain's bits on ``gdn``, or why not."""

    cases = [_operands(sizes, rows, seed + at, spread) for at, spread in enumerate((1.0, 6.0))]
    try:
        wants = [_run(context, lambda *ops: chain(gdn, sizes, *ops, final_conv=True), *case) for case in cases]
    except Exception as exc:  # noqa: BLE001 - a chain that does not run here leaves the layer as it is
        return None, f"{type(exc).__name__}: {exc}"
    why = "no layout dispatches here"
    for layout in candidates or layouts(rows):
        for form in _CONV_FORMS:
            try:
                wrong: list[str] = []
                for case, want in zip(cases, wants):
                    got = _run(context, lambda *ops: launch(gdn, sizes, context, layout, form, *ops, final_conv=True), *case)
                    wrong = [name for name, left, right in zip(_NAMES, want, got, strict=True) if not _same(left, right)]
                    if wrong:
                        break
            except Exception as exc:  # noqa: BLE001 - a layout this GPU refuses tries the next
                why = f"{type(exc).__name__}: {exc}"
                break
            if not wrong:
                return (layout, form), None
            why = f"{', '.join(wrong)} differ from the layer's own launches ({layout}, convolution written as {form})"
            if _NAMES[1] not in wrong:
                break  # the convolution's rows are right: another way of writing it cannot help
    return None, why


def decay_check(gdn: Any) -> Optional[str]:
    """The kernel's decay against the compiled chain at every 16-bit input of every head of this layer."""

    from mtplx.kernels import gdn_rows_fused

    try:
        return gdn_rows_fused.decay_check(gdn.A_log, gdn.dt_bias)
    except Exception as exc:  # noqa: BLE001 - a check that cannot run leaves the layer as it is
        return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------


def _context() -> Optional[str]:
    where = launch_cuts.call_context()
    return where if where in (COMPILED, EAGER_VERIFY) else None


class _Binding:
    """A recurrent layer bound to the launch."""

    __slots__ = ("gdn", "sizes", "counts", "plans", "refused", "cut")

    def __init__(self, gdn: Any, sizes: Sizes, counts: bool, plans, refused, cut=CUT):
        self.cut = cut
        self.gdn, self.sizes, self.counts = gdn, sizes, counts
        self.plans, self.refused = plans, refused

    def _declined(self, why: str) -> None:
        if self.counts:  # a reason that holds for a whole forward is counted once, not once a layer
            launch_cuts.declined(self.cut, why)

    def __call__(self, qkv, z, a, b, conv_state, state, mask, *, streams=1):
        sizes = self.sizes
        if qkv.ndim != 3 or int(qkv.shape[0]) != streams or int(qkv.shape[1]) not in WIDTHS:
            return None  # a prefill chunk or a batch: not a verify row count, nothing to count
        if not launch_cuts.requested(self.cut):
            return None
        rows = int(qkv.shape[1])
        if mask is not None:
            self._declined(f"{rows} rows: a masked forward")
            return None
        if other_lane_requested():
            self._declined(f"{rows} rows: a switch picks another lane for this chain")
            return None
        if (
            qkv.dtype != sizes.dtype
            or z.dtype != sizes.dtype
            or a.dtype != sizes.dtype or b.dtype != sizes.dtype
            or tuple(qkv.shape) != (streams, rows, sizes.conv_dim)
            or tuple(z.shape) != (streams, rows, sizes.heads_v, HEAD)
            or tuple(a.shape) != (streams, rows, sizes.heads_v) or b.shape != a.shape
            or tuple(conv_state.shape) != (streams, sizes.keep, sizes.conv_dim)
            or conv_state.dtype != sizes.dtype
            or state.dtype != mx.float32
            or tuple(state.shape) != (streams, sizes.heads_v, HEAD, HEAD)
        ):
            self._declined(f"{rows} rows: operands are not the layer's element type and shape")
            return None
        context = _context()
        if context is None:
            self._declined(f"{rows} rows: a forward outside a compiled step and the eager verify")
            return None
        plan = self.plans.get((rows, context))
        if plan is None:
            self._declined(f"{rows} rows, {context}: {self.refused.get((rows, context), 'not proven at model build')}")
            return None
        launch_cuts.engaged(self.cut)
        layout, form = plan
        if (rows, context) not in _ENGAGED:
            _ENGAGED.add((rows, context))
            print(
                f"[mtplx] recurrent rows engaged at {rows} row{'s' if rows != 1 else ''} ({context}): "
                f"{launches(layout)} launch{'es' if launches(layout) != 1 else ''} a layer ({layout})",
                flush=True,
            )
        c, hv = sizes.conv_dim, sizes.heads_v
        y, conv_out, conv_states, g, final_state, tape, last = launch(
            self.gdn,
            sizes,
            context,
            layout,
            form,
            qkv.reshape(streams * rows, c),
            z.reshape(streams * rows, hv * HEAD),
            a.reshape(streams * rows, hv),
            b.reshape(streams * rows, hv),
            conv_state.reshape(streams * sizes.keep, c),
            state.reshape(streams * hv, HEAD, HEAD),
            final_conv=True, streams=streams,
        )
        return (
            y.reshape(streams, rows, hv, HEAD),
            conv_out.reshape(streams, rows, c),
            conv_states.reshape(streams, rows, sizes.keep, c),
            g.reshape(streams, rows, hv),
            final_state.reshape(streams, hv, HEAD, HEAD),
            tape.reshape(streams, rows, hv, HEAD),
            last.reshape(streams, sizes.keep, c),
        )


def rows(gdn: Any, qkv, z, a, b, conv_state, state, mask, *, streams=1):
    """The layer's rows in one to three launches where it is bound and this width is proven, else None.

    Returns ``(gated rows [1, S, Hv, 128], conv_out, conv_states, g, final
    state, tape, final convolution state)`` in the shapes the tape forward uses.
    """

    bound = getattr(gdn, _ATTR, None)
    if bound is None:
        return None
    if streams == 1:
        return bound(qkv, z, a, b, conv_state, state, mask)
    return bound(qkv, z, a, b, conv_state, state, mask, streams=streams)


def _recurrent_modules(model: Any) -> list[tuple[int, Any]]:
    text = getattr(model, "language_model", model)
    layers = getattr(getattr(text, "model", text), "layers", None) or ()
    return [(index, layer.linear_attn) for index, layer in enumerate(layers) if getattr(layer, "linear_attn", None) is not None]


def reset_state() -> None:
    _ENGAGED.clear()
    _REPORT.clear()


def _select_layout(first, last, sizes, width, context, seed, proofs, *, cut=CUT):
    from .first_use import gpu_minima

    shape = [sizes.conv_dim, sizes.key_dim, sizes.heads_v, sizes.heads_k, sizes.keep,
             str(sizes.dtype), str(sizes.a_log), sizes.eps, width, context]
    reasons = []
    winners = {}
    for layout in layouts(width, dense=cut == DENSE_CUT):
        def check(layout=layout):
            plan, why = prove(first, sizes, width, context, seed, candidates=(layout,))
            if plan is not None and last is not first:
                other, why = prove(last, sizes, width, context, seed + 50, candidates=(layout,))
                if other != plan:
                    return None, why or "the first and last recurrent layers select different convolution arithmetic"
            return plan, why

        def race(plan):
            from .gdn_rows_fused import beta_table

            def stock(*args):
                return chain(first, sizes, *args, final_conv=True)
            def candidate(*args):
                return launch(first, sizes, context, *plan, *args, final_conv=True)
            if context == COMPILED:
                stock, candidate = mx.compile(stock), mx.compile(candidate)
            weights = (first.conv1d.weight, first.A_log, first.dt_bias, first.norm.weight,
                       silu_table(sizes.dtype, context), beta_table(sizes.dtype), gate_table(first, sizes.dtype))
            return gpu_minima(stock, candidate, list(_operands(sizes, width, seed + 1, 3.0)),
                              pinned=weights, include_encode=True)

        plan, why = check() if proofs is None else proofs.decide(cut, [1, *shape, layout], check, race=race)
        if plan is None:
            reasons.append(f"{layout}: {why}")
        elif proofs is None:
            return tuple(plan), None
        else:
            timing = proofs.timing_for(cut, [1, *shape, layout])  # each against the same older kernel, in pairs
            winners[tuple(plan)] = timing.get("apart", timing.get("apart_when_quiet"))
    if winners:
        return min(winners, key=winners.get), None
    return None, "; ".join(reasons)


def install(model: Any, *, proofs=None, dense=False) -> dict[str, Any]:
    """Prove the launch on this model's recurrent layers and bind the layers it serves.

    Called once the model is built, outside any trace.  A model without
    recurrent layers of the model library's class is left alone and nothing is
    counted for it.
    """

    cut = DENSE_CUT if dense else CUT
    widths = launch_cuts.dense_widths() if dense else WIDTHS
    started = time.perf_counter()
    report: dict[str, Any] = {"cut": cut, "layers": 0, "sizes": [], "served": {}, "declined": {}, "fenced": {}, "proof_seconds": 0.0}
    by_sizes: dict[Sizes, list[tuple[int, Any]]] = {}
    unfit: dict[str, int] = {}
    fenced: dict[str, int] = {}
    for index, gdn in _recurrent_modules(model):
        if getattr(gdn, _ATTR, None) is not None:
            setattr(gdn, _ATTR, None)
        if not type(gdn).__module__.startswith(_LIBRARY):
            where = f"the layer's class is {type(gdn).__module__}.{type(gdn).__name__}: that family's own lanes serve it"
            fenced[where] = fenced.get(where, 0) + 1
            continue
        try:
            by_sizes.setdefault(of_module(gdn), []).append((index, gdn))
        except Unfit as why:
            unfit[str(why)] = unfit.get(str(why), 0) + 1
    report["fenced"] = {f"{count} layer(s)": where for where, count in fenced.items()}
    if not by_sizes and not unfit:
        return report
    _REPORT.clear()
    _REPORT.update(report)
    if not launch_cuts.requested(cut):
        report["declined"]["all"] = "switch off"
        return report
    for why, count in unfit.items():
        report["declined"][f"{count} layer(s)"] = why
        launch_cuts.declined(cut, f"install: {why}")
    if by_sizes and not launch_cuts.serves(cut):
        report["declined"]["all"] = launch_cuts.report()[cut]["off_reason"] or "not served on this device"
        return report
    seed = 7100
    for sizes, layers in by_sizes.items():
        kept = []
        for index, gdn in layers:
            def check_decay():
                reason = decay_check(gdn)
                return (None, reason) if reason else (True, None)
            _, why = (check_decay() if proofs is None else
                      proofs.decide(cut, [1, "decay", index, str(sizes.dtype), str(sizes.a_log)], check_decay))
            if why is None:
                kept.append((index, gdn))
            else:
                report["declined"][f"layer {index}"] = why
                launch_cuts.declined(cut, f"install, layer {index}: {why}")
        if not kept:
            continue
        first, last = kept[0][1], kept[-1][1]
        plans, refused = {}, {}
        for width in widths:
            for context in CONTEXTS:
                seed += 100
                key, label = (width, context), f"{width} rows, {context}"
                plan, why = _select_layout(first, last, sizes, width, context, seed, proofs, cut=cut)
                if plan is None:
                    refused[key] = why or "not proven"
                    report["declined"][label] = refused[key]
                    launch_cuts.declined(cut, f"install, {label}: {refused[key]}")
                    continue
                plans[key] = plan
                report["served"][label] = f"{plan[0]}, {plan[1]} convolution"
        if plans:
            # A warm proof cache skips the kernels that originally built these tables.
            # Materialize them outside the first compiled verify trace on this boot.
            from .gdn_rows_fused import beta_table
            beta_table(sizes.dtype)
            gate_table(first, sizes.dtype)
            for context in {context for _, context in plans}:
                silu_table(sizes.dtype, context)
            for at, (index, gdn) in enumerate(kept):
                setattr(gdn, _ATTR, _Binding(gdn, sizes, report["layers"] == 0 and at == 0, plans, refused, cut))
            report["layers"] += len(kept)
            report["sizes"].append(sizes.describe())
    report["proof_seconds"] = round(time.perf_counter() - started, 3)
    _REPORT.update(report)
    print(
        f"[mtplx] recurrent rows: {report['layers']} layer(s) bound ({'; '.join(report['sizes']) or 'none'}) "
        f"after {report['proof_seconds']} s of proofs; served by width: {report['served']}; "
        f"the layer's own launches kept: {report['declined'] or 'none'}"
        + (f"; left to their own lanes: {report['fenced']}" if report["fenced"] else ""),
        flush=True,
    )
    return report


def engagement() -> dict[str, Any]:
    """What ``install`` proved and which widths have run."""

    return {
        "layers": _REPORT.get("layers", 0),
        "served": dict(_REPORT.get("served", {})),
        "declined": dict(_REPORT.get("declined", {})),
        "engaged": sorted(f"{rows} rows, {context}" for rows, context in _ENGAGED),
    }


def _probe() -> Optional[str]:
    """None when the installed library's operators the decay calls can be read here."""

    from mtplx.kernels import gdn_rows_fused

    _ops, why = gdn_rows_fused._library_ops()
    return why


def _bind(hybrid):
    dense = getattr(hybrid.runtime, "dense_verify_default", False)
    return install(hybrid.model, proofs=hybrid.proofs, dense=dense)


launch_cuts.register(
    DENSE_CUT, "A", "dense recurrent verify and its rollback tape in the fastest proven partition", _probe,
    bind_hybrid=_bind,
)
launch_cuts.register(
    CUT,
    "A",
    "a recurrent layer's verify rows between its projections (convolution, activation, norms, gates, recurrence, "
    "output norm and gate, capture rows) in one to three launches a layer",
    _probe,
    bind_hybrid=_bind,
    replay_markers=("mtplx_recurrent_rows_", "mtplx_recurrent_rows8_", "mtplx_recurrent_prepare_"),
)

__all__ = [
    "CUT",
    "HEAD",
    "Sizes",
    "Unfit",
    "WIDTHS",
    "chain",
    "decay_check",
    "engagement",
    "install",
    "launch",
    "launches",
    "layouts",
    "of_module",
    "prove",
    "reset_state",
    "rows",
]
