"""The delta recurrence of a GDN layer at prefill width, 32 state columns a thread.

A prefill forward runs the gated delta recurrence once per GDN layer over
every row of the chunk: for each token, decay the state, read it with the key,
write the correction back along the key, read it with the query.  The stock
kernel gives every value row of every head a simdgroup of 32 threads, four
state columns a thread.  What a thread does per token besides its sixteen
multiply-adds (two loads of its key and query slices, three shared scalars,
two reductions over the simdgroup, the loop) costs more than the arithmetic,
and that overhead is paid by 196,608 threads at this family's geometry.

Here a thread owns ``COLUMNS`` (32) state columns of one value row, so a value
row is ``Dk / 32`` lanes and a simdgroup carries ``32 / (Dk / 32)`` value rows
of one head: an eighth of the threads at ``Dk = 128``, each doing eight times
the arithmetic for about the same overhead.  A row's two contractions reduce
over its own lanes with ``simd_shuffle_xor``.  Nothing is staged: keys,
queries and values are read in place.

Kernel alone on an M5 Max, MLX 0.32.2, interleaved with the stock kernel in
one process at 4,096 rows x 48 value heads x 128 x 128
(``gdn-wide-lanes-1.jsonl``, 2026-11-11): 3.07 ms against 6.78.

**Class C against the stock kernel.**  The arithmetic of a column is the stock
kernel's, statement for statement; a row's 128 products are added in another
order (32 a lane, then the lanes, where the stock kernel adds 4 a lane and then
32 lanes).  At real shapes the final state differs by 7e-8 RMS (float32
rounding) and 99.98% of the bf16 outputs are the same bits; the rest differ by
one bf16 step.

The first call per geometry runs the stock kernel too, over the call's own
first rows, and compares; a kernel that does not build, a non-finite value or
a difference past the bound turns this kernel off for the process and the
stock kernel serves, counted (:func:`stats`, demotion
``gdn_wide_recurrence_check_failed``).  It serves a prefill-phase forward of
at least ``MIN_ROWS`` rows with scalar gating, no mask and a float32 state, on
the routed hybrid trunk after a speed race on its GPU. Other callers retain
their existing device policy. The kernel uses plain Metal.
Everything else returns ``None`` and the stock kernel runs.
``MTPLX_GDN_WIDE_RECURRENCE=0`` is the A/B arm.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from weakref import WeakValueDictionary

import mlx.core as mx

ENV = "MTPLX_GDN_WIDE_RECURRENCE"

#: State columns a thread owns.
COLUMNS = 32
_SIMD_WIDTH = 32

#: Forwards shorter than this keep the stock kernel, bit for bit (decode and
#: verify widths have their own paths).  128 and not less: the kernel saves
#: 0.8 microseconds a row a layer (3.04 against 6.48 ms per 4,096 rows), which
#: is under 4 ms for a whole forward this short, and a short prompt that keeps
#: the stock bits gives the same text as before at a fixed seed, so a decode
#: comparison on the same seed stays a comparison of decode.
MIN_ROWS = 128

#: First-use bounds against the stock kernel over the call's first rows,
#: relative to the RMS of the stock result.  Measured: 2e-5 on the outputs (one
#: bf16 step on two elements in ten thousand) and 7e-8 on the state.
_CHECK_ROWS = 128
_OUTPUT_RMS_BOUND = 1e-3
_STATE_RMS_BOUND = 1e-5

_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_STATS: dict[str, int] = {
    "calls": 0,
    "checks": 0,
    "check_failures": 0,
    "fallbacks": 0,
    "unchecked_calls": 0,
}
_CHECKED: dict[tuple, bool] = {}
_FAILURES: dict[tuple, str] = {}
_LAST_CHECK: dict[str, float] = {}
# The library invokes a module-level function with the layer's exact A_log.
# Keep the price decisions on their model, including when two models coexist.
_OWNERS = WeakValueDictionary()
CUT = "gdn_prefill_recurrence"

__all__ = ["COLUMNS", "ENV", "MIN_ROWS", "enabled", "recurrence", "serve_stock_hybrid_experts", "stats"]


def stats() -> dict:
    """Forwards served, first-use checks, and every eligible forward handed
    back to the stock kernel (``fallbacks``)."""

    report: dict = dict(_STATS)
    report["last_check"] = dict(_LAST_CHECK)
    return report


_HEADER = """
#define GDN_WIDE_UNROLL _Pragma("clang loop unroll(full)")
"""

# Template: InT, GateT, BetaT, StT, Dk, Dv, Hk, Hv.  LANES = Dk / 32 lanes a
# value row, ROWS = 32 / LANES value rows a simdgroup.
_SOURCE = r"""
    constexpr int COLUMNS = 32;
    constexpr int LANES = Dk / COLUMNS;
    constexpr int ROWS = 32 / LANES;

    const int lane = int(thread_position_in_threadgroup.x);
    const int row_in_group = lane / LANES;
    const int col0 = (lane % LANES) * COLUMNS;
    const int group = int(thread_position_in_grid.y);
    const int n = int(thread_position_in_grid.z);
    const int b_idx = n / Hv;
    const int hv_idx = n % Hv;
    const int hk_idx = hv_idx / (Hv / Hk);
    const int dv_idx = group * ROWS + row_in_group;
    const int rows = int(T);

    // q, k: [B, T, Hk, Dk]; v, y: [B, T, Hv, Dv]; g, beta: [B, T, Hv];
    // state: [B, Hv, Dv, Dk].  One 64-bit base each, 32-bit steps from it.
    const device InT* k_ = k + ((size_t(b_idx) * rows * Hk + hk_idx) * Dk + col0);
    const device InT* q_ = q + ((size_t(b_idx) * rows * Hk + hk_idx) * Dk + col0);
    const device InT* v_ = v + ((size_t(b_idx) * rows * Hv + hv_idx) * Dv + dv_idx);
    device InT* y_ = y + ((size_t(b_idx) * rows * Hv + hv_idx) * Dv + dv_idx);
    const device GateT* g_ = g + (size_t(b_idx) * rows * Hv + hv_idx);
    const device BetaT* beta_ = beta + (size_t(b_idx) * rows * Hv + hv_idx);
    const size_t state_at = (size_t(n) * Dv + dv_idx) * Dk + col0;

    float state[COLUMNS];
    GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
        state[c] = float(state_in[state_at + c]);
    }

    const uint key_step = uint(Hk * Dk);
    const uint value_step = uint(Hv * Dv);
    const uint gate_step = uint(Hv);
    uint key_at = 0u;
    uint value_at = 0u;
    uint gate_at = 0u;
    for (int t = 0; t < rows; ++t) {
        // The stock kernel's statements, a column at a time.
        float key[COLUMNS];
        GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
            key[c] = float(k_[key_at + c]);
        }
        const float gate = float(g_[gate_at]);
        float kv_mem = 0.0f;
        GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
            state[c] = state[c] * gate;
            kv_mem += state[c] * key[c];
        }
        // The lanes of this value row are neighbours: lane ^ 1, ^ 2, ...
        GDN_WIDE_UNROLL for (int step = 1; step < LANES; step *= 2) {
            kv_mem += simd_shuffle_xor(kv_mem, ushort(step));
        }
        const float delta = (float(v_[value_at]) - kv_mem) * float(beta_[gate_at]);
        float out = 0.0f;
        GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
            state[c] = state[c] + key[c] * delta;
            out += state[c] * float(q_[key_at + c]);
        }
        GDN_WIDE_UNROLL for (int step = 1; step < LANES; step *= 2) {
            out += simd_shuffle_xor(out, ushort(step));
        }
        if (col0 == 0) {
            y_[value_at] = InT(out);
        }
        key_at += key_step;
        value_at += value_step;
        gate_at += gate_step;
    }
    GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
        state_out[state_at + c] = StT(state[c]);
    }
"""


def enabled(*, priced=False) -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if priced:
        from . import launch_cuts
        return launch_cuts.requested(CUT)
    if raw in {"1", "true", "yes", "on"}:
        return True
    from mtplx.nax_detect import nax_available

    return bool(nax_available())


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_recurrence_wide_c32",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        header=_HEADER,
        source=_SOURCE,
    )


def _launch(q, k, v, g, beta, state):
    batch, rows, key_heads, key_dim = (int(x) for x in k.shape)
    value_heads, value_dim = (int(x) for x in v.shape[2:])
    lanes = key_dim // COLUMNS
    return _kernel()(
        inputs=[q, k, v, g, beta, state, rows],
        template=[
            ("InT", q.dtype),
            ("GateT", g.dtype),
            ("BetaT", beta.dtype),
            ("StT", state.dtype),
            ("Dk", key_dim),
            ("Dv", value_dim),
            ("Hk", key_heads),
            ("Hv", value_heads),
        ],
        grid=(_SIMD_WIDTH, value_dim // (_SIMD_WIDTH // lanes), batch * value_heads),
        threadgroup=(_SIMD_WIDTH, 1, 1),
        output_shapes=[(batch, rows, value_heads, value_dim), tuple(state.shape)],
        output_dtypes=[q.dtype, state.dtype],
    )


def _applies(q, k, v, g, beta, state, mask) -> bool:
    """Shape, dtype and device conditions (metadata only)."""

    if mask is not None or state is None:
        return False
    arrays = (q, k, v, g, beta, state)
    if any(not isinstance(a, mx.array) for a in arrays):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3:
        return False
    if state.ndim != 4 or state.dtype != mx.float32:
        return False
    batch, rows, key_heads, key_dim = (int(x) for x in k.shape)
    if tuple(q.shape) != tuple(k.shape) or rows < MIN_ROWS:
        return False
    if int(v.shape[0]) != batch or int(v.shape[1]) != rows:
        return False
    value_heads, value_dim = (int(x) for x in v.shape[2:])
    if key_heads <= 0 or value_heads % key_heads:
        return False
    # A value row is a power-of-two number of lanes inside one simdgroup.
    lanes, ragged = divmod(key_dim, COLUMNS)
    if ragged or lanes not in (1, 2, 4, 8, 16, 32):
        return False
    if value_dim % (_SIMD_WIDTH // lanes):
        return False
    if tuple(g.shape) != (batch, rows, value_heads) or tuple(beta.shape) != tuple(g.shape):
        return False
    if tuple(state.shape) != (batch, value_heads, value_dim, key_dim):
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if g.dtype not in _SUPPORTED_DTYPES or beta.dtype not in _SUPPORTED_DTYPES:
        return False
    try:
        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _prefill_forward() -> bool:
    """A prefill chunk's eager forward: never a decode or verify round."""

    from mtplx.attention_context import current_attention_phase

    return current_attention_phase() == "prefill"


def _fail(key: tuple, reason: str) -> None:
    _CHECKED[key] = False
    _FAILURES[key] = reason
    _STATS["check_failures"] += 1
    print(
        f"[gdn-wide-recurrence] off for {key}: {reason}; the stock kernel serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("gdn_wide_recurrence_check_failed", reason)


def _relative_rms(ours: mx.array, reference: mx.array) -> mx.array:
    ours = ours.astype(mx.float32)
    reference = reference.astype(mx.float32)
    delta = ours - reference
    return mx.sqrt(mx.mean(delta * delta)) / mx.maximum(
        mx.sqrt(mx.mean(reference * reference)), mx.array(1e-30, dtype=mx.float32)
    )


def _check(key: tuple, q, k, v, g, beta, state) -> bool:
    """Both kernels over the call's first rows; latch the verdict for ``key``."""

    from mlx_lm.models.gated_delta import gated_delta_kernel

    _STATS["checks"] += 1
    head = min(int(k.shape[1]), _CHECK_ROWS)
    part = (q[:, :head], k[:, :head], v[:, :head], g[:, :head], beta[:, :head], state)
    try:
        ours_y, ours_state = _launch(*part)
        stock_y, stock_state = gated_delta_kernel(*part)
        output_rms = _relative_rms(ours_y, stock_y)
        state_rms = _relative_rms(ours_state, stock_state)
        finite = mx.logical_and(
            mx.all(mx.isfinite(ours_y.astype(mx.float32))), mx.all(mx.isfinite(ours_state))
        )
        mx.eval(output_rms, state_rms, finite)
        output_f, state_f, finite_b = float(output_rms.item()), float(state_rms.item()), bool(finite.item())
    except Exception as exc:  # a compile or dispatch failure on this GPU
        _fail(key, f"{type(exc).__name__}: {exc}")
        return False
    _LAST_CHECK.update(output_rms=output_f, state_rms=state_f, rows=float(head))
    if not finite_b or not (output_f <= _OUTPUT_RMS_BOUND and state_f <= _STATE_RMS_BOUND):
        _fail(
            key,
            f"first rows differ from the stock kernel by {output_f:.2e} RMS on the outputs "
            f"and {state_f:.2e} on the state (bounds {_OUTPUT_RMS_BOUND:.0e}, "
            f"{_STATE_RMS_BOUND:.0e}), finite={finite_b}",
        )
        return False
    _CHECKED[key] = True
    print(
        f"[gdn-wide-recurrence] on for {key}: first {head} rows within {output_f:.1e} RMS "
        f"(outputs) and {state_f:.1e} (state) of the stock kernel",
        file=sys.stderr,
        flush=True,
    )
    return True


def _priced(policy, key, operands):
    from mlx_lm.models.gated_delta import gated_delta_kernel
    from . import launch_cuts
    from .first_use import gpu_minima

    proofs, decisions = policy
    batch, rows = map(int, operands[0].shape[:2])
    # Both kernels loop over tokens in one dispatch. Measure the lower edge of
    # each doubling in length, so a different tail doesn't need another race.
    floor = 1 << (rows.bit_length() - 1)
    shape = (*key, batch, floor)
    if shape not in decisions:
        from mtplx.compile_state import in_compiled_step_body
        if in_compiled_step_body():
            _STATS["unchecked_calls"] += 1
            return False

        def check():
            return (True, None) if _check(key, *operands) else (None, _FAILURES[key])

        def price(_):
            inputs = [mx.contiguous(x[:, :floor]) for x in operands[:-1]] + [operands[-1]]
            return gpu_minima(gated_delta_kernel, _launch, inputs)

        plan, why = proofs.decide(CUT, shape, check, race=price)
        launch_cuts.model_verdict(CUT, why)
        # Including noise: serve stock for this load and retry at the next one.
        decisions[shape] = (bool(plan), why)
    served, why = decisions[shape]
    if served:
        launch_cuts.engaged(CUT)
    else:
        launch_cuts.declined(CUT, why)
    return served


def recurrence(q, k, v, g, beta, state, mask=None, *, policy=None):
    """``(y, state)`` of the gated delta recurrence, or ``None`` when the stock
    kernel must run (switch off, another phase, shape or device, a mask, a
    failed first-use check, or an unchecked call inside a compiled step).

    Arguments are the stock kernel's: ``q`` and ``k`` ``[B, T, Hk, Dk]``,
    ``v`` ``[B, T, Hv, Dv]``, ``g`` and ``beta`` ``[B, T, Hv]``, ``state``
    ``[B, Hv, Dv, Dk]`` in float32.
    """

    if not _prefill_forward() or not enabled(priced=policy is not None):
        return None
    if not _applies(q, k, v, g, beta, state, mask):
        return None
    key = (
        str(q.dtype),
        str(g.dtype),
        str(beta.dtype),
        int(k.shape[2]),
        int(k.shape[3]),
        int(v.shape[2]),
        int(v.shape[3]),
    )
    operands = (q, k, v, g, beta, state)
    passed = _priced(policy, key, operands) if policy is not None else _CHECKED.get(key)
    if passed is None:
        from mtplx.compile_state import in_compiled_step_body

        if in_compiled_step_body():
            _STATS["unchecked_calls"] += 1
            return None
        passed = _check(key, *operands)
    if not passed:
        _STATS["fallbacks"] += 1
        return None
    _STATS["calls"] += 1
    y, new_state = _launch(q, k, v, g, beta, state)
    return y, new_state


def serve_stock_hybrid_experts(model, *, proofs=None) -> dict:
    """Serve the prefill recurrence of mlx-lm's Qwen 3.5 and 3.6 hybrid layers
    here, for a trunk that routes every MLP through experts (the 35B-A3B).

    Those layers call the name ``gated_delta_update`` bound in mlx-lm's
    ``qwen3_5`` module; binding it to this module's function routes every
    prefill-phase forward of at least ``MIN_ROWS`` rows through the wide kernel
    (with its first-use check), and every other call to mlx-lm's own function
    unchanged.  At the 35B's sizes (32 value heads, 2,048 rows) the stock kernel's
    measured cost scales to about 2.3 ms a layer and this kernel's to about 1.0
    (Flash-Next's 6.78 against 3.07 ms at 48 heads and 4,096 rows); 30 such
    layers a chunk.  The dense 27B shares the layer class and is left on the
    stock kernel until it is measured (its answers would change, class C).
    """

    try:
        from mlx_lm.models import gated_delta as stock
        from mlx_lm.models import qwen3_5 as layers_module
    except ImportError:
        return {"served": False, "reason": "mlx_lm_without_qwen3_5"}
    text = getattr(getattr(model, "language_model", model), "model", None)
    layers = list(getattr(text, "layers", None) or ())
    recurrent = [layer for layer in layers if getattr(layer, "is_linear", False)]
    if not recurrent or len(recurrent) == len(layers):
        return {"served": False, "reason": "not_a_hybrid_trunk"}
    if not all(hasattr(getattr(layer, "mlp", None), "switch_mlp") for layer in layers):
        return {"served": False, "reason": "dense_mlp_left_on_stock"}
    if not all(isinstance(getattr(layer, "linear_attn", None), layers_module.GatedDeltaNet) for layer in recurrent):
        return {"served": False, "reason": "recurrent_layers_not_stock"}
    bound = getattr(layers_module, "gated_delta_update", None)
    if bound not in (gated_delta_update, stock.gated_delta_update):
        # Someone else serves this name (an operator's switch, a test double):
        # theirs stands, and the report says so.
        return {"served": False, "reason": "name_bound_elsewhere"}
    current = getattr(recurrent[0].linear_attn, "_mtplx_gdn_prefill_policy", None)
    if proofs is not None and (current is None or current[0] is not proofs):
        policy = (proofs, {})
        for layer in recurrent:
            owner = layer.linear_attn
            object.__setattr__(owner, "_mtplx_gdn_prefill_policy", policy)
            _OWNERS[id(owner.A_log)] = owner
    layers_module.gated_delta_update = gated_delta_update
    return {"served": True, "already": bound is gated_delta_update, "layers": len(recurrent),
            "enabled": enabled(priced=proofs is not None), "per_gpu_price": proofs is not None}


def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, use_kernel=True):
    """mlx-lm's ``gated_delta_update``, the recurrence served here when it
    applies.  The gates are computed as mlx-lm computes them, and every call
    this kernel does not take goes to mlx-lm's own function unchanged."""

    from mlx_lm.models import gated_delta as stock

    if use_kernel and mask is None and int(q.shape[1]) >= MIN_ROWS and _prefill_forward():
        owner = _OWNERS.get(id(A_log))
        policy = owner._mtplx_gdn_prefill_policy if owner is not None and owner.A_log is A_log else None
        if not enabled(priced=policy is not None):
            return stock.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=use_kernel)
        if state is None:
            batch, _, _, key_dim = (int(x) for x in q.shape)
            value_heads, value_dim = (int(x) for x in v.shape[-2:])
            state = mx.zeros((batch, value_heads, value_dim, key_dim), dtype=mx.float32)
        served = recurrence(q, k, v, stock.compute_g(A_log, a, dt_bias), mx.sigmoid(b), state, None, policy=policy)
        if served is not None:
            return served
    return stock.gated_delta_update(
        q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=use_kernel
    )
