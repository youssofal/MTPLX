"""The loop passes' glue at a prompt chunk, as our launches: the cross-pass controllers and the input norms.

On passes two and three every visit drives each of its sources (three for attention, one for the experts)
through a low-rank controller fed by the visit's cross-pass message (``model.Controller``): two gain-free
norms, their concatenation and cast, a down product, the forget and gain products, and the tanh mix; then
each source is normed with its input gain. The prompt path writes that as about fifteen MLX launches a
controller and two a norm. On M5 NAX GPUs, ``controller_rms_inv`` / ``controller_rms_inv_3`` emits only
the tiny per-row reciprocal RMS scalars (``(rows, 2)`` or ``(rows, 6)`` FP32) and
``prompt_loop_nax.controller_down_nax`` / ``controller_down_nax_3`` fuses the on-the-fly norm + cast +
down-projection directly on tensor units (eliminating the ``(rows, 2D)`` ``mixed`` buffer completely),
followed by ``controller_fg_mix_nax`` / ``controller_fg_mix_nax_3``; non-NAX GPUs fall back cleanly to
``controller_inputs`` + ``shared_linear`` + ``controller_fg_mix``:

``controller_rms_inv`` / ``controller_rms_inv_3``
    MLX's single-row RMS reciprocal ``rsqrt(mean(x^2) + eps)`` for source and message into ``(rows, 2)``
    or ``(rows, 6)`` FP32 (bit-identical to ``rms_single_row``, 1 barrier, coalesced ``float4`` loads).
``controller_inputs``
    MLX's single-row RMS norm of the source and of the message, each four values a thread multiplied and
    added from zero, summed across the simdgroup, then across the simdgroups' totals (zero-padded to 32),
    precise reciprocal square root, ``1 * (x * inv)``; both halves cast to bfloat16 as the concatenation is.
``controller_mix``
    ``(1 - tanh(forget)) * x + tanh(gain) * message``, precise tanh, each operation rounded on its own.
``input_norms``
    the same norm with each source's bfloat16 gain, ``gain * (x * inv)``, cast to the stream's type.

The arithmetic is the decode step's (``fast/read.py``, which serves one row at a time with the same norms
and mix), so every value has the prompt path's bits. The visit's one-query depth read (window visits, and
the expert input) is that file's read kernel; the three-query read of a global visit and the four-query
message read stay MLX's matrix products (their sums are the tensor units'), and their outputs feed these
launches. ``visit_inputs`` and ``expert_input`` are what ``model.Layer`` calls on passes two and three;
``input_norms`` also serves a global visit's three norms on the first pass.

Chunks of more than 32 rows, bfloat16 or float16 streams; anything else keeps the Layer's statements
(counted under its reason).
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import struct
from threading import Lock

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

_METAL = metal_beside(__file__)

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

        attention._note_route("prompt_loop." + key)


def _f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _threads(width):
    """Threadgroup size for single-row RMS norms: <= 256 threads (high occupancy, 1-barrier
    reduction) while preserving MLX's exact 32-lane x 4-element simdgroup reduction order."""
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


# Single-row RMS helpers matching MLX's rms_single_row bit for bit:
# Every 128-element group g (32 lanes x 4 consecutive values) computes the exact sequential
# sum-of-squares from 0.0f and simd_sum(acc) into totals[slot][g]. After ONE threadgroup_barrier
# for all slots at once, every simdgroup independently reduces totals[slot][0..NG-1] (zero-padded
# to 32 lanes) via simd_sum and metal::precise::rsqrt — eliminating the second barrier and keeping
# threadgroup sizes <= 256 (up to 5-8 resident TGs/core) with coalesced float4 loads and vec4 stores.
_RMS = _METAL["_RMS"]

CONTROLLER_INPUTS = _METAL["CONTROLLER_INPUTS"]

CONTROLLER_RMS_INV = _METAL["CONTROLLER_RMS_INV"]

CONTROLLER_MIX = _METAL["CONTROLLER_MIX"]

# Fused 16-bit/32-bit loop-controller forget/gain matmul + tanh mix for prompt chunks:
# reads stored BF16/FP16/FP32 forget_w and gain_w (D, 64) directly into FP32 simdgroup_float8x8
# accumulators over 32x64 output tiles (4 simdgroups = 128 threads, M1-M5 safe), avoiding both
# FP32 weight widening and intermediate (rows, D) forget/gain DRAM buffers.
CONTROLLER_FG_MIX = _METAL["CONTROLLER_FG_MIX"]

INPUT_NORMS = _METAL["INPUT_NORMS"]


# Batched 3-controller input norms for attention sources in one launch.
# - Window visits (NS == 1, grid = rows TGs): reads shared x[r, 0, :] and computes its norm ONCE,
#   writing the normalized x half to m0/m1/m2 simultaneously (3x less x DRAM bandwidth + 3x less
#   norm/cast work, only 2 barriers total across 4 disjoint totals slots with zero WAR races).
# - Global visits (NS == 3, grid = rows * 3 TGs): 1 TG per (row, c), 1 barrier, coalesced float4/vec4.
CONTROLLER_INPUTS_3 = _METAL["CONTROLLER_INPUTS_3"]

# Batched 1-launch reciprocal RMS for all 3 attention controllers into inv (rows, 6) float32:
# layout per row is [inv_x0, inv_m0, inv_x1, inv_m1, inv_x2, inv_m2].
# - Window visits (NS == 1, grid = rows TGs): reads shared x[r, 0, :] and msg[r, 0..2, :] in one
#   pass with 1 barrier total (computing inv_x ONCE and writing it to slots 0, 2, 4).
# - Global visits (NS == 3, grid = rows * 3 TGs): 1 TG per (row, c), 1 barrier total.
CONTROLLER_RMS_INV_3 = _METAL["CONTROLLER_RMS_INV_3"]

# Batched 3-controller forget/gain matmul + tanh mix for attention sources in one launch (grid.z = 3).
CONTROLLER_FG_MIX_3 = _METAL["CONTROLLER_FG_MIX_3"]


@lru_cache(maxsize=None)
def _kernel(which):
    spec = {
        "inputs": (["x", "msg"], ["mixed"], CONTROLLER_INPUTS, _RMS),
        "inputs3": (["x", "msg"], ["m0", "m1", "m2"], CONTROLLER_INPUTS_3, _RMS),
        "rms_inv": (["x", "msg"], ["inv"], CONTROLLER_RMS_INV, _RMS),
        "rms_inv3": (["x", "msg"], ["inv"], CONTROLLER_RMS_INV_3, _RMS),
        "mix": (["forget", "gain", "x", "msg"], ["h"], CONTROLLER_MIX, ""),
        "fg_mix": (["state", "fw", "gw", "x", "msg"], ["h"], CONTROLLER_FG_MIX, "#include <metal_simdgroup_matrix>\n"),
        "fg_mix3": (
            ["s0", "s1", "s2", "fw0", "fw1", "fw2", "gw0", "gw1", "gw2", "x", "msg"],
            ["h0", "h1", "h2"],
            CONTROLLER_FG_MIX_3,
            "#include <metal_simdgroup_matrix>\n",
        ),
        "norms": (["h0", "h1", "h2", "g0", "g1", "g2"], ["out0", "out1", "out2"], INPUT_NORMS, _RMS),
    }[which]
    return launch_limits.kernel(name=f"mtplx_inkling_prompt_loop_{which}", input_names=spec[0], output_names=spec[1],
                                source=spec[2], header=spec[3])


def controller_rms_inv(x, source, message, index, eps):
    """float32 ``(rows, 2)``: exact per-row reciprocal RMS ``(inv_x, inv_m)`` for ``x[:, source]``
    and ``message[:, index]`` (``x`` ``(rows, NS, D)``, ``message`` ``(rows, NM, D)``, float32)."""
    if x.ndim != 3 or message.ndim != 3:
        raise ValueError("controller_rms_inv expects 3D x and message")
    if x.dtype != mx.float32 or message.dtype != mx.float32:
        raise ValueError("controller_rms_inv expects float32 x and message")
    rows, ns, width = x.shape
    nm = message.shape[1]
    if rows <= 0 or message.shape[0] != rows or message.shape[-1] != width:
        raise ValueError("controller_rms_inv shape mismatch between x and message")
    if not 1 <= width <= 4096:
        raise ValueError(f"controller_rms_inv width={width} out of range [1, 4096]")
    src_i = int(source)
    msg_i = int(index)
    if not 0 <= src_i < ns:
        raise ValueError(f"controller_rms_inv source={src_i} out of range for NS={ns}")
    if not 0 <= msg_i < nm:
        raise ValueError(f"controller_rms_inv index={msg_i} out of range for NM={nm}")
    tpg = _threads(width)
    (inv,) = _kernel("rms_inv")(
        inputs=[x, message],
        template=[
            ("D", width),
            ("NS", ns),
            ("SRC", src_i),
            ("NM", nm),
            ("MSG", msg_i),
            ("EPS", _f32_bits(eps)),
            ("TPG", tpg),
        ],
        grid=(rows * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, 2)],
        output_dtypes=[mx.float32],
    )
    return inv


def controller_rms_inv_3(x, message, eps):
    """Batched 1-launch float32 ``(rows, 6)`` reciprocal RMS for all 3 attention controllers:
    ``[inv_x0, inv_m0, inv_x1, inv_m1, inv_x2, inv_m2]`` per row."""
    if x.ndim != 3 or message.ndim != 3:
        raise ValueError("controller_rms_inv_3 expects 3D x and message")
    if x.dtype != mx.float32 or message.dtype != mx.float32:
        raise ValueError("controller_rms_inv_3 expects float32 x and message")
    rows, ns, width = x.shape
    nm = message.shape[1]
    if rows <= 0 or message.shape[0] != rows or message.shape[-1] != width:
        raise ValueError("controller_rms_inv_3 shape mismatch between x and message")
    if ns not in (1, 3):
        raise ValueError(f"controller_rms_inv_3 requires NS in (1, 3), got {ns}")
    if nm < 3:
        raise ValueError(f"controller_rms_inv_3 requires NM >= 3, got {nm}")
    if not 1 <= width <= 4096:
        raise ValueError(f"controller_rms_inv_3 width={width} out of range [1, 4096]")
    tpg = _threads(width)
    tgs = rows if ns == 1 else rows * 3
    (inv,) = _kernel("rms_inv3")(
        inputs=[x, message],
        template=[
            ("D", width),
            ("NS", ns),
            ("NM", nm),
            ("EPS", _f32_bits(eps)),
            ("TPG", tpg),
        ],
        grid=(tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, 6)],
        output_dtypes=[mx.float32],
    )
    return inv


def controller_inputs(x, source, message, index, eps, dtype=mx.bfloat16):
    """``dtype`` ``(rows, 2D)``: the controller's concatenated gain-free norms of ``x[:, source]`` and
    ``message[:, index]`` (``x`` ``(rows, NS, D)``, ``message`` ``(rows, NM, D)``, float32), cast as the
    down product's operand is."""
    rows, ns, width = x.shape
    tpg = _threads(width)
    (mixed,) = _kernel("inputs")(
        inputs=[x, message],
        template=[("M", dtype), ("D", width), ("NS", ns), ("SRC", source), ("NM", message.shape[1]),
                  ("MSG", index), ("EPS", _f32_bits(eps)), ("TPG", tpg)],
        grid=(rows * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, 2 * width)],
        output_dtypes=[dtype],
    )
    return mixed


def controller_mix(forget, gain, x, source, message, index):
    """float32 ``(rows, D)``: ``(1 - tanh(forget)) * x[:, source] + tanh(gain) * message[:, index]``."""
    rows, ns, width = x.shape
    (h,) = _kernel("mix")(
        inputs=[forget, gain, x, message],
        template=[("D", width), ("NS", ns), ("SRC", source), ("NM", message.shape[1]), ("MSG", index)],
        grid=(rows * width, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )
    return h


def input_norms(sources, gains, eps, dtype):
    """Each float32 source normed with its gain (``model.norm(h, gain, eps).astype(dtype)``), one launch for up
    to three: ``sources`` a list of ``(rows, D)`` arrays or one ``(rows, NS, D)`` array. Returns a list."""
    packed = isinstance(sources, mx.array)
    if packed:
        rows, ns, width = sources.shape
        hs = [sources] * 3
    else:
        rows, width = sources[0].shape
        ns = len(sources)
        hs = list(sources) + [sources[0]] * (3 - ns)
    gs = list(gains) + [gains[0]] * (3 - len(gains))
    tpg = _threads(width)
    outs = _kernel("norms")(
        inputs=[*hs, *gs],
        template=[("T", dtype), ("D", width), ("NS", ns), ("PACKED", packed), ("EPS", _f32_bits(eps)), ("TPG", tpg)],
        grid=(rows * ns * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(rows, width)] * ns + [(1,)] * (3 - ns),
        output_dtypes=[dtype] * 3,
    )
    return list(outs[:ns])


_STREAMS = (mx.bfloat16, mx.float16)


def served(rows, width, dtype, *arrays):
    """Why the loop glue cannot serve this call, or None."""
    import os

    from .prompt_glue import min_rows

    if rows < min_rows():
        return "rows"
    if os.environ.get("MTPLX_INKLING_PROMPT_KERNELS", "ours").strip().lower() in ("mlx", "0", "off", "stock"):
        return "disabled"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return "cpu"
    if dtype not in _STREAMS or width % 128 or width > 4096:
        return "stream"
    if any(a.dtype not in (*_STREAMS, mx.float32) for a in arrays):
        return "operand"
    return None


def _operand(weight):
    """The type the controller's concatenation is cast to before its down product (``Controller.__call__``)."""
    dtype = getattr(weight, "dtype", None)
    return dtype if dtype in _STREAMS else None


def _fused_fg_enabled():
    import os

    return os.environ.get("MTPLX_INKLING_PROMPT_LOOP_FUSED", "1").strip().lower() not in ("0", "off", "false", "no")


def controller_fg_mix(state, forget_w, gain_w, x, source, message, index):
    """Fused 16-bit/32-bit forget/gain matmul + tanh mix into float32 ``(rows, D)`` in one launch."""
    rows, ns, width = x.shape
    (h,) = _kernel("fg_mix")(
        inputs=[state, forget_w, gain_w, x, message],
        template=[("D", width), ("NS", ns), ("SRC", source), ("NM", message.shape[1]), ("MSG", index)],
        grid=((width // 64) * 128, -(-rows // 32), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )
    return h


def controller(ctrl, x, source, message, index, eps):
    """``model.Controller.__call__(x[:, source], message[:, index], eps)`` as three launches (float32
    ``(rows, D)``): on M5 NAX, ``controller_rms_inv`` + ``controller_down_nax`` (eliminating the
    ``(rows, 2D)`` ``mixed`` DRAM buffer) + ``controller_fg_mix_nax``; otherwise ``controller_inputs``,
    ``controller_down``, and fused ``controller_fg_mix`` reading stored 16-bit forget/gain weights
    directly into FP32 accumulators (or four launches when ``MTPLX_INKLING_PROMPT_LOOP_FUSED=0``)."""
    from ..model import shared_linear

    fused = _fused_fg_enabled()
    state = None
    if fused:
        from . import prompt_loop_nax

        if prompt_loop_nax.down_eligible(x, message, ctrl.down)[0]:
            inv = controller_rms_inv(x, source, message, index, eps)
            state = prompt_loop_nax.controller_down_nax(x, source, message, index, inv, ctrl.down)
    if state is None:
        mixed = controller_inputs(x, source, message, index, eps, _operand(ctrl.down))
        (state,) = shared_linear(mixed, [ctrl.down], "controller_down")
    width = x.shape[-1]
    if (
        fused
        and state.shape[-1] == 64
        and width % 64 == 0
        and ctrl.forget.dtype == ctrl.gain.dtype
        and ctrl.forget.dtype in (*_STREAMS, mx.float32)
    ):
        from . import prompt_loop_nax

        if prompt_loop_nax.eligible(state, ctrl.forget, ctrl.gain, x, message)[0]:
            return prompt_loop_nax.controller_fg_mix_nax(
                state, ctrl.forget, ctrl.gain, x, source, message, index, ctrl.forget.dtype
            )
        return controller_fg_mix(state, ctrl.forget, ctrl.gain, x, source, message, index)
    forget_w = ctrl.forget if ctrl.forget.dtype == mx.float32 else ctrl.forget.astype(mx.float32)
    gain_w = ctrl.gain if ctrl.gain.dtype == mx.float32 else ctrl.gain.astype(mx.float32)
    forget, gain = shared_linear(state.astype(mx.float32), [forget_w, gain_w], "controller_mix")
    return controller_mix(forget, gain, x, source, message, index)


def _one_query_read(partial, closed, query, gain, eps, where):
    """The one-query depth read ``read_blocks(closed, partial, query, eps, True)`` as ``(rows, 1, D)`` float32:
    the read kernel's launch where it serves (``fast/read.py``), else MLX's chain (counted)."""
    from . import prompt_glue

    rows, width = partial.shape[1], partial.shape[-1]
    reason = prompt_glue._unserved(partial, closed, gain, where)
    if reason is None:
        from ..launch_limits import GroupRefused
        from .read import read

        try:
            (out,) = read(partial, closed, query, eps, mode=1)
        except GroupRefused:  # issue #706: above this GPU's thread-group limit for the read's pipeline
            reason = "threadgroup"
        else:
            _count(f"{where}.read.ours")
            return out
    from ..model import read_blocks

    _count(f"{where}.read.mlx.{reason}")
    return read_blocks(closed, partial, query, eps, True).reshape(rows, 1, width)


def controller_inputs_3(x, message, eps, dtype=mx.bfloat16):
    """Batched 1-launch ``controller_inputs`` for all 3 attention controllers."""
    rows, ns, width = x.shape
    tpg = _threads(width)
    tgs = rows if ns == 1 else rows * 3
    return list(
        _kernel("inputs3")(
            inputs=[x, message],
            template=[
                ("M", dtype),
                ("D", width),
                ("NS", ns),
                ("NM", message.shape[1]),
                ("EPS", _f32_bits(eps)),
                ("TPG", tpg),
            ],
            grid=(tgs * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, 2 * width)] * 3,
            output_dtypes=[dtype] * 3,
        )
    )


def controller_fg_mix_3(states, forgets, gains, x, message):
    """Batched 1-launch ``controller_fg_mix`` for all 3 attention controllers."""
    rows, ns, width = x.shape
    return list(
        _kernel("fg_mix3")(
            inputs=[*states, *forgets, *gains, x, message],
            template=[("D", width), ("NS", ns), ("NM", message.shape[1])],
            grid=((width // 64) * 128, -(-rows // 32), 3),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, width)] * 3,
            output_dtypes=[mx.float32] * 3,
        )
    )


def _controllers_batched(ctrls, x, message, eps):
    """Run 3 attention controllers in 3 launches on M5 NAX (1 rms_inv3 + 1 down_nax3 + 1 fg_mix_nax3),
    eliminating the ``(rows, 2D)`` ``mixed3`` DRAM intermediates, or 5 launches otherwise
    (1 inputs3 + 3 down + 1 fg_mix3/nax3)."""
    from ..model import shared_linear
    from . import prompt_loop_nax

    op = _operand(ctrls[0].down)
    width = x.shape[-1]
    if (
        not _fused_fg_enabled()
        or op is None
        or width % 64 != 0
        or any(_operand(c.down) != op for c in ctrls)
        or any(c.forget.dtype != ctrls[0].forget.dtype or c.gain.dtype != ctrls[0].forget.dtype for c in ctrls)
        or ctrls[0].forget.dtype not in (*_STREAMS, mx.float32)
    ):
        return None
    downs = [c.down for c in ctrls]
    if (
        x.shape[1] in (1, 3)
        and message.shape[1] >= 3
        and all(prompt_loop_nax.down_eligible(x, message, d)[0] for d in downs)
    ):
        inv3 = controller_rms_inv_3(x, message, eps)
        states = prompt_loop_nax.controller_down_nax_3(x, message, inv3, downs)
    else:
        mixed3 = controller_inputs_3(x, message, eps, op)
        states = [shared_linear(mixed3[i], [ctrls[i].down], "controller_down")[0] for i in range(3)]
    if any(s.shape[-1] != 64 or s.dtype != states[0].dtype for s in states):
        return None

    if prompt_loop_nax.eligible(states[0], ctrls[0].forget, ctrls[0].gain, x, message)[0]:
        if x.shape[1] in (1, 3) and message.shape[1] >= 3:
            return prompt_loop_nax.controller_fg_mix_nax_3(
                states, [c.forget for c in ctrls], [c.gain for c in ctrls], x, message, ctrls[0].forget.dtype
            )
        return [
            prompt_loop_nax.controller_fg_mix_nax(
                states[i],
                ctrls[i].forget,
                ctrls[i].gain,
                x,
                0 if x.shape[1] == 1 else i,
                message,
                i,
                ctrls[i].forget.dtype,
            )
            for i in range(3)
        ]
    return controller_fg_mix_3(states, [c.forget for c in ctrls], [c.gain for c in ctrls], x, message)


def visit_inputs(layer, x, closed, message):
    """Passes two and three: the visit's attention inputs ``q, k, v`` (``(1, W, D)`` in x's type), each source
    through its controller and its input norm (``model.Layer.__call__``'s statements, same bits), or None when
    this call is not served (counted). ``message``: the visit's ``(1, W, 4, D)`` float32 cross-pass message."""
    rows, width = x.shape[1], x.shape[-1]
    reason = served(rows, width, x.dtype, x, message, *closed)
    if reason is None and (len(layer.controllers) < 4 or layer.attn_query is None
                           or not layer.cfg["attn_res_normalize_values"]):
        reason = "layer"
    if reason is None and any(_operand(c.down) is None for c in layer.controllers[:3]):
        reason = "controller_operand"
    if reason is not None:
        _count(f"attention_sources.mlx.{reason}")
        return None
    from ..launch_limits import GroupRefused

    ms = message.reshape(rows, message.shape[-2], width)
    try:
        if layer.sliding:
            xs = _one_query_read(x, closed, layer.attn_query, layer.qkv_norm[0], layer.eps, "attention_sources")
            picks, gains = (0, 0, 0), [layer.qkv_norm[0]] * 3
        else:
            # the three-query read stays MLX's products (``read_blocks``); its output feeds the controllers
            from ..model import read_blocks

            xs = read_blocks(closed, x, layer.attn_query, layer.eps, True).reshape(rows, 3, width)
            picks, gains = (0, 1, 2), list(layer.qkv_norm)
        hs = _controllers_batched(layer.controllers[:3], xs, ms, layer.eps)
        if hs is None:
            hs = [controller(layer.controllers[i], xs, picks[i], ms, i, layer.eps) for i in range(3)]
        outs = input_norms(hs, gains, layer.eps, x.dtype)
    except GroupRefused:  # issue #706: a launch above this GPU's thread-group limit for its pipeline
        _count("attention_sources.mlx.threadgroup")
        return None
    _count("attention_sources.ours." + ("window" if layer.sliding else "global"))
    return [o.reshape(1, rows, width) for o in outs]


def expert_input(layer, residual, closed, message, dtype):
    """Passes two and three: the expert block's input (``(1, W, D)`` in ``dtype``): the MLP read, the MLP
    controller and the norm (``model.Layer.__call__``'s statements, same bits), or None (counted)."""
    rows, width = residual.shape[1], residual.shape[-1]
    reason = served(rows, width, dtype, residual, message, *closed)
    if reason is None and (len(layer.controllers) < 4 or not layer.cfg["attn_res_normalize_values"]):
        reason = "layer"
    if reason is None and _operand(layer.controllers[3].down) is None:
        reason = "controller_operand"
    if reason is not None:
        _count(f"expert_source.mlx.{reason}")
        return None
    from ..launch_limits import GroupRefused

    ms = message.reshape(rows, message.shape[-2], width)
    try:
        xs = _one_query_read(residual, closed, layer.mlp_query, layer.ffn_norm, layer.eps, "expert_source")
        h = controller(layer.controllers[3], xs, 0, ms, 3, layer.eps)
        (out,) = input_norms([h], [layer.ffn_norm], layer.eps, dtype)
    except GroupRefused:  # issue #706: a launch above this GPU's thread-group limit for its pipeline
        _count("expert_source.mlx.threadgroup")
        return None
    _count("expert_source.ours")
    return out.reshape(1, rows, width)


def global_norms(layer, read, dtype):
    """A global visit's first-pass input norms (``norm(read[..., i, :], qkv_norm[i]).astype(dtype)``) as one
    launch from its ``(1, W, 3, D)`` float32 three-query read, or None (counted)."""
    rows, width = read.shape[1], read.shape[-1]
    reason = served(rows, width, dtype, read, *layer.qkv_norm)
    if reason is None and (read.ndim != 4 or read.shape[2] != 3 or len(layer.qkv_norm) != 3):
        reason = "layer"
    if reason is not None:
        _count(f"global_norms.mlx.{reason}")
        return None
    from ..launch_limits import GroupRefused

    try:
        outs = input_norms(read.reshape(rows, 3, width), list(layer.qkv_norm), layer.eps, dtype)
    except GroupRefused:  # issue #706: above this GPU's thread-group limit for the norms' pipeline
        _count("global_norms.mlx.threadgroup")
        return None
    _count("global_norms.ours")
    return [o.reshape(1, rows, width) for o in outs]
