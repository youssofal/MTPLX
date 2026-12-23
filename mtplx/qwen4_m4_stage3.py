"""Construction-bound physical-M4 stock-QMM combine route for Flash-Next."""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .kernels.qwen4_m4_stage3 import (
    bind,
    bind_routed_down_reduce as bind_stage3_routed_down_reduce,
    bind_routed_down_residual_tail as bind_stage3_routed_down_residual_tail,
)
from .kernels.qwen4_m4_routed_down import (
    bind as bind_routed_down_reduce,
    bind_residual_tail,
)
from .kernels.qwen4_m4_routed_glu import bind as bind_routed_glu
from .kernels import qwen4_m4_route as _route_kernel
from .kernels import expert_packing as _packing
from .models.qwen4_exp import (
    DecoderLayer,
    SparseMoeBlock,
    _FusedGateUpMLP,
    _FusedGateUpSwitchGLU,
)
from .runtime_options import env_bool


def qwen4_m4_stage3_enabled() -> bool:
    return env_bool("MTPLX_QWEN4_M4_STAGE3", default=False)


#: Replace the ten-dispatch routing head (router q8 GEMV, precise softmax,
#: argpartition top-10, take_along_axis, bf16 renormalise, shared-gate GEMV and
#: its sigmoid) with the two kernels in ``kernels/qwen4_m4_route``.  Off by
#: default.  Bit-exactness is not asserted by argument: every layer's whole
#: ``(expert_ids, route_scores, shared_factor)`` tuple is compared against the
#: stock scaffold bit for bit at install (``_same_bits``), and a mismatch raises.
#: A flipped near-tie changes WHICH experts run, so there is no tolerance to
#: fall back on and no silent fallback path.
QWEN4_ROUTE_KERNEL_ENV = "MTPLX_QWEN4_ROUTE_KERNEL"

#: Threads per output row in the router GEMV: ``1`` reproduces MLX's own
#: ``qmv_wide`` thread layout (4,160 threads), ``4`` gives each verifier vector
#: its own lane octet (16,640 threads).  Both run the identical per-vector
#: accumulation, so this is a scheduling knob only.
QWEN4_ROUTE_KERNEL_VEC_LANES_ENV = "MTPLX_QWEN4_ROUTE_KERNEL_VEC_LANES"

_ROUTE_KERNEL_CACHE: bool | None = None
_ROUTE_KERNEL_VEC_LANES_CACHE: int | None = None


def qwen4_route_kernel_enabled() -> bool:
    """Return the ``MTPLX_QWEN4_ROUTE_KERNEL`` gate; read once, default off."""

    global _ROUTE_KERNEL_CACHE
    if _ROUTE_KERNEL_CACHE is None:
        _ROUTE_KERNEL_CACHE = env_bool(QWEN4_ROUTE_KERNEL_ENV, default=False)
    return _ROUTE_KERNEL_CACHE


def qwen4_route_kernel_vec_lanes() -> int:
    """Return the route GEMV's vector-lane count; read once, default 4.

    Raises on anything the kernel is not built for rather than clamping: a
    typo'd sweep value must not silently measure the default arm.
    """

    global _ROUTE_KERNEL_VEC_LANES_CACHE
    if _ROUTE_KERNEL_VEC_LANES_CACHE is None:
        raw = os.environ.get(QWEN4_ROUTE_KERNEL_VEC_LANES_ENV)
        if raw is None or raw.strip() == "":
            value = _route_kernel.DEFAULT_VEC_LANES
        else:
            try:
                value = int(raw.strip())
            except ValueError as exc:
                raise ValueError(
                    f"{QWEN4_ROUTE_KERNEL_VEC_LANES_ENV}={raw!r} is not an "
                    "integer"
                ) from exc
            if value not in _route_kernel.VEC_LANES_CHOICES:
                raise ValueError(
                    f"{QWEN4_ROUTE_KERNEL_VEC_LANES_ENV}={value} is not one of "
                    f"{_route_kernel.VEC_LANES_CHOICES}"
                )
        _ROUTE_KERNEL_VEC_LANES_CACHE = value
    return _ROUTE_KERNEL_VEC_LANES_CACHE


def reset_qwen4_route_kernel_cache() -> None:
    """Drop the memoized route-kernel gates.  Test-support only."""

    global _ROUTE_KERNEL_CACHE, _ROUTE_KERNEL_VEC_LANES_CACHE
    _ROUTE_KERNEL_CACHE = None
    _ROUTE_KERNEL_VEC_LANES_CACHE = None


def qwen4_m4_routed_down_reduce_enabled() -> bool:
    return env_bool("MTPLX_QWEN4_M4_ROUTED_DOWN_REDUCE", default=False)


def qwen4_m4_routed_down_residual_tail_enabled() -> bool:
    return env_bool("MTPLX_QWEN4_M4_ROUTED_DOWN_RESIDUAL_TAIL", default=False)


def qwen4_m4_routed_glu_enabled() -> bool:
    return env_bool("MTPLX_QWEN4_M4_ROUTED_GLU", default=False)


#: Coalesced multi-row MoE verify lane (``mtplx.kernels.moe_grouped_verify``):
#: reads each unique active expert weight ONCE across ``M in [1, 64]`` rows
#: (1.32x-1.38x MoE speedup on Flash-Next and Qwen4-35B-A3B).
QWEN4_MOE_COALESCED_ENV = "MTPLX_QWEN4_MOE_COALESCED"
QWEN4_MOE_COALESCED_DOWN_ENV = "MTPLX_QWEN4_MOE_COALESCED_DOWN"
_MOE_COALESCED_DOWN_MODES = ("auto", "grouped", "hybrid")

#: Default boot-time verified widths for ``moe_grouped_verify``: keeps initial
#: boot proving fast across ``M=1..16``, with on-demand ``extend()`` up to
#: :data:`MOE_GROUPED_VERIFY_MAX_ROWS` (64).
MOE_GROUPED_VERIFY_ROWS: tuple[int, ...] = tuple(range(1, 17))
MOE_GROUPED_VERIFY_MAX_ROWS: int = 64


def qwen4_moe_coalesced_enabled() -> bool:
    """Return whether ``MTPLX_QWEN4_MOE_COALESCED`` is armed."""

    return env_bool(QWEN4_MOE_COALESCED_ENV, default=False)


def qwen4_moe_coalesced_down_mode() -> str:
    """Return validated ``MTPLX_QWEN4_MOE_COALESCED_DOWN`` mode (default ``'auto'``)."""

    raw = (os.environ.get(QWEN4_MOE_COALESCED_DOWN_ENV) or "auto").strip().lower() or "auto"
    if raw not in _MOE_COALESCED_DOWN_MODES:
        raise ValueError(
            f"{QWEN4_MOE_COALESCED_DOWN_ENV}={raw!r} is not one of {_MOE_COALESCED_DOWN_MODES}"
        )
    return raw


def resolved_moe_grouped_down_mode(
    block_or_inter: Any,
    *,
    hidden: int | None = None,
    routed_bits: int | None = None,
    down_mode: str = "auto",
) -> str:
    """Resolve ``down_mode='auto'`` to the exact kernel mode ('grouped' or 'hybrid').

    Flash-Next (``H=2560, I=640, 4-bit``): ``I % 512 != 0`` so ``auto`` picks
    ``'grouped'`` (coalescing BOTH gate_up AND down across unique active experts,
    1.32x-1.38x speedup). Qwen4-35B-A3B (``H=2048, I=512, 4-bit``): ``I % 512 == 0``
    so ``auto`` picks ``'hybrid'`` (coalesced gate_up + fast qmv_fast down).
    """

    mode = str(down_mode or "auto").strip().lower() or "auto"
    if mode not in _MOE_COALESCED_DOWN_MODES:
        raise ValueError(
            f"moe_grouped_verify down_mode={mode!r} is not one of {_MOE_COALESCED_DOWN_MODES}"
        )
    if mode != "auto":
        return mode
    from .kernels import moe_grouped_verify

    if isinstance(block_or_inter, int):
        inter_i = int(block_or_inter)
        hidden_i = int(hidden if hidden is not None else 2560)
        bits_i = int(routed_bits if routed_bits is not None else 4)
    else:
        block = getattr(block_or_inter, "mlp", block_or_inter)
        packing = moe_grouped_verify.packing_of(block)
        geom = moe_grouped_verify.geometry_of(
            block, layer=block_or_inter if hasattr(block_or_inter, "mlp") else None
        )
        if packing is None or geom is None:
            return "grouped"
        inter_i = int(geom.inter)
        hidden_i = int(geom.hidden)
        bits_i = int(packing.eff_routed_down_bits)
    return "hybrid" if moe_grouped_verify.routed_uses_fast(inter_i, hidden_i, bits_i) else "grouped"


def moe_grouped_verify_compatible(
    block_or_layer: Any,
    *,
    rows: int = 4,
    dtype: Any = None,
) -> tuple[bool, str | None]:
    """Pure metadata/geometry check for ``moe_grouped_verify`` (CPU-safe, no GPU launch)."""

    from .kernels import moe_grouped_verify

    layer = block_or_layer if hasattr(block_or_layer, "mlp") else None
    block = getattr(block_or_layer, "mlp", block_or_layer)
    try:
        packing = moe_grouped_verify.packing_of(block)
        geom = moe_grouped_verify.geometry_of(block, layer=layer)
    except (ValueError, TypeError, AttributeError) as exc:
        return False, str(exc)
    if packing is None:
        return False, "unsupported expert quantization packing"
    if geom is None:
        return False, "unsupported MoE block geometry"
    stream_dtype = dtype
    if stream_dtype is None:
        stream_dtype = getattr(getattr(getattr(block, "gate", None), "scales", None), "dtype", mx.bfloat16)
    ok = moe_grouped_verify.supported(
        geom.hidden,
        geom.inter,
        geom.num_experts,
        geom.top_k,
        rows=int(rows),
        shared_inter=geom.shared_inter if packing.has_shared else None,
        routed_bits=packing.routed_bits,
        routed_group=packing.routed_group,
        routed_down_bits=packing.eff_routed_down_bits,
        routed_down_group=packing.eff_routed_down_group,
        routed_mode=packing.routed_mode,
        routed_down_mode=packing.eff_routed_down_mode,
        routed_h32=packing.routed_h32,
        routed_down_h32=packing.routed_down_h32,
        shared_bits=packing.shared_bits,
        shared_group=packing.shared_group,
        router_bits=packing.router_bits,
        router_group=packing.router_group,
        shared_gate_bits=packing.eff_shared_gate_bits,
        shared_gate_group=packing.eff_shared_gate_group,
        has_shared=packing.has_shared,
        hc_count=geom.hc_count,
        dtype=stream_dtype,
    )
    if not ok:
        return (
            False,
            f"unsupported moe_grouped_verify shape/packing "
            f"(H={geom.hidden}, I={geom.inter}, SI={geom.shared_inter}, "
            f"E={geom.num_experts}, K={geom.top_k}, M={rows}, dtype={stream_dtype})",
        )
    return True, None


def install_moe_grouped_verify(
    layers,
    *,
    rows: tuple[int, ...] = MOE_GROUPED_VERIFY_ROWS,
    down_mode: str | None = None,
) -> dict[str, Any]:
    """Bind ``moe_grouped_verify`` cleanly on ``layers``, idempotently.

    Avoids redundant self-checks when all layers are already bound at the same
    ``down_mode`` covering every requested row width, and records the resolved
    down mode ('grouped' on Flash-Next, 'hybrid' on Qwen4-35B-A3B).
    """

    from .kernels import moe_grouped_verify

    layers_t = tuple(layers)
    mode = qwen4_moe_coalesced_down_mode() if down_mode is None else str(down_mode).strip().lower() or "auto"
    if mode not in _MOE_COALESCED_DOWN_MODES:
        raise ValueError(
            f"moe_grouped_verify down_mode={mode!r} is not one of {_MOE_COALESCED_DOWN_MODES}"
        )
    req_rows = tuple(int(r) for r in rows)
    resolved_mode = (
        resolved_moe_grouped_down_mode(layers_t[0], down_mode=mode) if layers_t else mode
    )
    if layers_t and all(
        set(req_rows).issubset(set(getattr(getattr(layer, "mlp", layer), "_mtplx_moe_grouped_verify", None) or ()))
        and getattr(getattr(layer, "mlp", layer), "_mtplx_moe_grouped_down_mode", None) == mode
        for layer in layers_t
    ):
        common_rows: set[int] | None = None
        common_staged: set[int] | None = None
        staged_decl: dict[str, int] = {}
        for layer in layers_t:
            blk = getattr(layer, "mlp", layer)
            b_rows = set(getattr(blk, "_mtplx_moe_grouped_verify", None) or ())
            common_rows = b_rows if common_rows is None else (common_rows & b_rows)
            s_rows = set(
                moe_grouped_verify._existing_staged_nax_rows(blk, tuple(sorted(b_rows)))
            )
            common_staged = s_rows if common_staged is None else (common_staged & s_rows)
            for why in (
                getattr(blk, moe_grouped_verify._STAGED_NAX_DECLINED_ATTR, None) or {}
            ).values():
                staged_decl[why] = staged_decl.get(why, 0) + 1
        bound_rows = tuple(sorted(common_rows or req_rows))
        out = {
            "cut": moe_grouped_verify.CUT,
            "layers": len(layers_t),
            "bound": len(layers_t),
            "rows": bound_rows,
            "bound_rows": bound_rows,
            "down_mode": mode,
            "resolved_down_mode": resolved_mode,
            "declined": {},
            "staged_nax_rows": tuple(sorted(common_staged or ())),
            "reused_existing_binding": True,
        }
        if staged_decl:
            out["staged_nax_declined"] = staged_decl
        return out
    if layers_t and all(
        getattr(getattr(layer, "mlp", layer), "_mtplx_moe_grouped_verify", None)
        and getattr(getattr(layer, "mlp", layer), "_mtplx_moe_grouped_down_mode", None) == mode
        for layer in layers_t
    ):
        ext_report = moe_grouped_verify.extend(layers_t, rows=req_rows, down_mode=mode)
        common_rows: set[int] | None = None
        staged_decl: dict[str, int] = {}
        for layer in layers_t:
            blk = getattr(layer, "mlp", layer)
            b_rows = set(getattr(blk, "_mtplx_moe_grouped_verify", None) or ())
            common_rows = b_rows if common_rows is None else (common_rows & b_rows)
            for why in (
                getattr(blk, moe_grouped_verify._STAGED_NAX_DECLINED_ATTR, None) or {}
            ).values():
                staged_decl[why] = staged_decl.get(why, 0) + 1
        merged_rows = tuple(sorted(common_rows or ()))
        out = {
            "cut": moe_grouped_verify.CUT,
            "layers": len(layers_t),
            "bound": len(layers_t),
            "rows": merged_rows,
            "bound_rows": merged_rows,
            "down_mode": mode,
            "resolved_down_mode": resolved_mode,
            "declined": dict(ext_report.get("declined") or {}),
            "extended": int(ext_report.get("extended") or 0),
        }
        if staged_decl:
            out["staged_nax_declined"] = staged_decl
        elif ext_report.get("staged_nax_declined"):
            out["staged_nax_declined"] = dict(ext_report["staged_nax_declined"])
        if "staged_nax_rows" in ext_report:
            out["staged_nax_rows"] = tuple(ext_report["staged_nax_rows"])
        return out
    report = moe_grouped_verify.install(layers_t, rows=req_rows, down_mode=mode)
    report["resolved_down_mode"] = resolved_mode
    return report


def qwen4_m4_stage3_flags() -> tuple[bool, bool, bool, bool]:
    """Capture and validate the complete construction-time feature route."""

    stage3_enabled = qwen4_m4_stage3_enabled()
    routed_down_reduce_enabled = qwen4_m4_routed_down_reduce_enabled()
    routed_down_residual_tail_enabled = (
        qwen4_m4_routed_down_residual_tail_enabled()
    )
    routed_glu_enabled = qwen4_m4_routed_glu_enabled()
    route_kernel_enabled = qwen4_route_kernel_enabled()
    if not stage3_enabled and (
        routed_down_reduce_enabled
        or routed_down_residual_tail_enabled
        or routed_glu_enabled
        or route_kernel_enabled
    ):
        raise ValueError("qwen4 M4 child routes require M4 stage3")
    _validate_feature_combination(
        routed_down_reduce_enabled=routed_down_reduce_enabled,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
        routed_glu_enabled=routed_glu_enabled,
        route_kernel_enabled=route_kernel_enabled,
    )
    if route_kernel_enabled:
        # Read now so a typo'd sweep value fails at flag capture, before any
        # weight is touched.
        qwen4_route_kernel_vec_lanes()
    return (
        stage3_enabled,
        routed_down_reduce_enabled,
        routed_down_residual_tail_enabled,
        routed_glu_enabled,
    )


def _validate_feature_combination(
    *,
    routed_down_reduce_enabled: bool,
    routed_down_residual_tail_enabled: bool,
    routed_glu_enabled: bool = False,
    route_kernel_enabled: bool = False,
) -> None:
    if routed_down_residual_tail_enabled and not routed_down_reduce_enabled:
        raise ValueError(
            "qwen4 M4 routed-down residual tail requires routed-down reduction"
        )
    if routed_glu_enabled and not routed_down_residual_tail_enabled:
        raise ValueError("qwen4 M4 routed GLU requires routed residual tail")
    if route_kernel_enabled and not routed_glu_enabled:
        raise ValueError(
            f"{QWEN4_ROUTE_KERNEL_ENV} replaces the routing head of the paired "
            "routed-GLU lane and requires MTPLX_QWEN4_M4_ROUTED_GLU"
        )


def _text_model(runtime: Any):
    return getattr(runtime.model, "language_model", runtime.model)


def _m4_forward(block: SparseMoeBlock, x: mx.array, stage3) -> mx.array:
    hidden = int(x.shape[-1])
    top_k = int(block.top_k)
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
    if block.norm_topk_prob:
        route_scores = route_scores / route_scores.sum(axis=-1, keepdims=True)

    routed = block.switch_mlp
    routed_input = mx.expand_dims(x, (-2, -3))
    routed_gate, routed_up = routed._gu(
        routed_input,
        expert_ids,
        sorted_indices=False,
    )
    routed_h = nn.silu(routed_gate) * routed_up
    routed_down = (
        routed.down_proj(
            routed_h,
            expert_ids,
            sorted_indices=False,
        )
        .squeeze(-2)
        .reshape(4, top_k, hidden)
    )

    shared = block.shared_expert
    shared_gu = mx.quantized_matmul(
        x,
        shared.gu_weight,
        shared.gu_scales,
        shared.gu_biases,
        transpose=True,
        group_size=shared.group_size,
        bits=shared.bits,
        mode=shared.mode,
    )
    shared_gate, shared_up = mx.split(shared_gu, 2, axis=-1)
    shared_h = nn.silu(shared_gate) * shared_up
    shared_down = shared.down_proj(shared_h).reshape(4, hidden)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(4)

    output = stage3(
        routed_down,
        shared_down,
        route_scores.reshape(4, top_k).astype(x.dtype),
        shared_factor.astype(x.dtype),
    )
    return output.reshape(x.shape).astype(x.dtype)


def _m4_routed_down_reduce_forward(
    block: SparseMoeBlock,
    x: mx.array,
    routed_down_reduce,
) -> mx.array:
    hidden = int(x.shape[-1])
    top_k = int(block.top_k)
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
    if block.norm_topk_prob:
        route_scores = route_scores / route_scores.sum(axis=-1, keepdims=True)

    routed = block.switch_mlp
    routed_input = mx.expand_dims(x, (-2, -3))
    routed_gate, routed_up = routed._gu(
        routed_input,
        expert_ids,
        sorted_indices=False,
    )
    inter = int(routed_gate.shape[-1])
    routed_h = (nn.silu(routed_gate) * routed_up).reshape(4, top_k, inter)

    shared = block.shared_expert
    shared_gu = mx.quantized_matmul(
        x,
        shared.gu_weight,
        shared.gu_scales,
        shared.gu_biases,
        transpose=True,
        group_size=shared.group_size,
        bits=shared.bits,
        mode=shared.mode,
    )
    shared_gate, shared_up = mx.split(shared_gu, 2, axis=-1)
    shared_h = nn.silu(shared_gate) * shared_up
    shared_down = shared.down_proj(shared_h).reshape(4, hidden)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(4)

    scores_2d = (
        route_scores.reshape(4, 10).astype(x.dtype)
        if top_k == 10
        else route_scores.reshape(4, top_k).astype(x.dtype)
    )
    output = routed_down_reduce(
        routed_h,
        routed.down_proj.weight,
        routed.down_proj.scales,
        routed.down_proj.biases,
        expert_ids.reshape(4, top_k),
        scores_2d,
        shared_down,
        shared_factor.astype(x.dtype),
    )
    return output.reshape(x.shape).astype(x.dtype)


def _m4_routed_down_residual_tail_forward(
    block: SparseMoeBlock,
    x: mx.array,
    routed_down_residual_tail,
    hyper: mx.array,
    inject: mx.array,
) -> mx.array:
    hidden = int(x.shape[-1])
    top_k = int(block.top_k)
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
    if block.norm_topk_prob:
        route_scores = route_scores / route_scores.sum(axis=-1, keepdims=True)

    routed = block.switch_mlp
    routed_input = mx.expand_dims(x, (-2, -3))
    routed_gate, routed_up = routed._gu(
        routed_input,
        expert_ids,
        sorted_indices=False,
    )
    inter = int(routed_gate.shape[-1])
    routed_h = (nn.silu(routed_gate) * routed_up).reshape(4, top_k, inter)

    shared = block.shared_expert
    shared_gu = mx.quantized_matmul(
        x,
        shared.gu_weight,
        shared.gu_scales,
        shared.gu_biases,
        transpose=True,
        group_size=shared.group_size,
        bits=shared.bits,
        mode=shared.mode,
    )
    shared_gate, shared_up = mx.split(shared_gu, 2, axis=-1)
    shared_h = nn.silu(shared_gate) * shared_up
    shared_down = shared.down_proj(shared_h).reshape(4, hidden)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(4)

    return routed_down_residual_tail(
        routed_h,
        routed.down_proj.weight,
        routed.down_proj.scales,
        routed.down_proj.biases,
        expert_ids.reshape(4, top_k),
        route_scores.reshape(4, top_k).astype(x.dtype),
        shared_down,
        shared_factor.astype(x.dtype),
        hyper,
        inject,
    )


def _m4_paired_routed_glu_residual_tail_forward(
    block: SparseMoeBlock,
    x: mx.array,
    routed_gu_activation,
    routed_down_residual_tail,
    hyper: mx.array,
    inject: mx.array,
    route=None,
    *,
    allow_grouped_verify: bool = True,
) -> mx.array:
    """Paired routed GLU producer plus the fused residual tail."""

    hidden = int(x.shape[-1])
    top_k = int(block.top_k)
    # One metadata-only view, shared by the route head and the routed GLU.
    rows = x.reshape(4, hidden)
    if allow_grouped_verify and getattr(block, "_mtplx_moe_grouped_verify", None):
        from .kernels import moe_grouped_verify

        if moe_grouped_verify.serves(block, 4, rows.dtype):
            return moe_grouped_verify.forward(
                block,
                rows,
                hyper,
                inject,
                down_mode=getattr(block, "_mtplx_moe_grouped_down_mode", "auto"),
            )
    if route is not None:
        from .kernels import moe_shared

        if moe_shared.serves(block):
            # Launch cut moe_shared (class A, checked on this layer's own
            # packs at install): the shared expert's gate+up and activation
            # ride in the router-logits launch and its down product in the
            # routed-down launch.  Four launches instead of the seven below.
            return moe_shared.forward(
                block, rows, routed_gu_activation, hyper, inject
            )
    if route is None:
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        expert_ids = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
        route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
        if block.norm_topk_prob:
            route_scores = route_scores / route_scores.sum(
                axis=-1, keepdims=True
            )
        expert_ids = expert_ids.reshape(4, top_k)
        route_scores = route_scores.reshape(4, top_k)
        shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(4)
    else:
        # MTPLX_QWEN4_ROUTE_KERNEL: the same ten dispatches in two, emitting
        # the tuple below directly. Validated bit-exact per layer at install.
        expert_ids, route_scores, shared_factor = route(
            rows,
            block.gate.weight,
            block.gate.scales,
            block.gate.biases,
            block.shared_expert_gate.weight,
            block.shared_expert_gate.scales,
            block.shared_expert_gate.biases,
        )

    from .kernels import expert_count

    expert_count.collect(expert_ids)  # measuring switch; nothing unless it is set
    routed = block.switch_mlp
    routed_h = routed_gu_activation(
        rows,
        routed.gu_weight,
        routed.gu_scales,
        routed.gu_biases,
        expert_ids,
    )

    shared = block.shared_expert
    shared_gu = mx.quantized_matmul(
        x,
        shared.gu_weight,
        shared.gu_scales,
        shared.gu_biases,
        transpose=True,
        group_size=shared.group_size,
        bits=shared.bits,
        mode=shared.mode,
    )
    shared_gate, shared_up = mx.split(shared_gu, 2, axis=-1)
    shared_h = nn.silu(shared_gate) * shared_up
    shared_down = shared.down_proj(shared_h).reshape(4, hidden)

    return routed_down_residual_tail(
        routed_h,
        routed.down_proj.weight,
        routed.down_proj.scales,
        routed.down_proj.biases,
        expert_ids,
        route_scores.astype(x.dtype),
        shared_down,
        shared_factor.astype(x.dtype),
        hyper,
        inject,
    )


def _flush_pending_before_ple(hidden: mx.array, pending: Any) -> mx.array:
    from .models.qwen4_exp import _hyper_residual_write, _record_deferred_combine_event

    hidden = _hyper_residual_write(hidden, *pending)
    _record_deferred_combine_event("flushes_ple")
    return hidden


def _m4_routed_down_residual_tail_layer_forward(
    layer: DecoderLayer,
    hidden: mx.array,
    *,
    input_ids: mx.array,
    ssm_mask: mx.array,
    cache: Any,
    tap_prev_out: list[Any] | None = None,
    pending: Any = None,
) -> mx.array:
    if "ple" in layer:
        if pending is not None:
            hidden = _flush_pending_before_ple(hidden, pending)
            pending = None
        hidden = hidden + layer.ple(hidden, input_ids, cache)

    mixed, hyper, inject = (
        layer.attn_hyper_connection(hidden)
        if pending is None
        else layer.attn_hyper_connection(hidden, pending=pending)
    )
    if tap_prev_out is not None:
        tap_prev_out[0] = mixed
    if layer.is_linear:
        block_out = layer.linear_attn(mixed, ssm_mask, cache)
    else:
        block_out = layer.self_attn(mixed, cache)
    # The attention write rides into the MLP read (see DecoderLayer).
    mixed, hyper, inject = layer.mlp_hyper_connection(
        hyper, pending=(block_out, inject)
    )
    return _m4_routed_down_residual_tail_forward(
        layer.mlp,
        mixed,
        layer._mtplx_m4_routed_down_residual_tail,
        hyper,
        inject,
    )


def _m4_paired_routed_glu_residual_tail_layer_forward(
    layer: DecoderLayer,
    hidden: mx.array,
    *,
    input_ids: mx.array,
    ssm_mask: mx.array,
    cache: Any,
    tap_prev_out: list[Any] | None = None,
    pending: Any = None,
) -> mx.array:
    if "ple" in layer:
        if pending is not None:
            hidden = _flush_pending_before_ple(hidden, pending)
            pending = None
        hidden = hidden + layer.ple(hidden, input_ids, cache)

    mixed, hyper, inject = (
        layer.attn_hyper_connection(hidden)
        if pending is None
        else layer.attn_hyper_connection(hidden, pending=pending)
    )
    if tap_prev_out is not None:
        tap_prev_out[0] = mixed
    if layer.is_linear:
        block_out = layer.linear_attn(mixed, ssm_mask, cache)
    else:
        block_out = layer.self_attn(mixed, cache)
    # The attention write rides into the MLP read (see DecoderLayer).
    mixed, hyper, inject = layer.mlp_hyper_connection(
        hyper, pending=(block_out, inject)
    )
    return _m4_paired_routed_glu_residual_tail_forward(
        layer.mlp,
        mixed,
        layer._mtplx_m4_routed_glu,
        layer._mtplx_m4_routed_down_residual_tail,
        hyper,
        inject,
        route=getattr(layer, "_mtplx_m4_route", None),
    )


def _moe_grouped_verify_layer_forward(
    layer: DecoderLayer,
    hidden: mx.array,
    *,
    input_ids: mx.array,
    ssm_mask: mx.array,
    cache: Any,
    tap_prev_out: list[Any] | None = None,
    pending: Any = None,
    defer_combine: bool = False,
) -> Any:
    """Full decoder layer forward using coalesced ``moe_grouped_verify`` for ``1 <= M <= 64``."""

    from .kernels import moe_grouped_verify

    if "ple" in layer:
        if pending is not None:
            hidden = _flush_pending_before_ple(hidden, pending)
            pending = None
        hidden = hidden + layer.ple(hidden, input_ids, cache)
    mixed, hyper, inject = (
        layer.attn_hyper_connection(hidden)
        if pending is None
        else layer.attn_hyper_connection(hidden, pending=pending)
    )
    if tap_prev_out is not None:
        tap_prev_out[0] = mixed
    if layer.is_linear:
        block_out = layer.linear_attn(mixed, ssm_mask, cache)
    else:
        block_out = layer.self_attn(mixed, cache)
    mixed, hyper, inject = layer.mlp_hyper_connection(
        hyper, pending=(block_out, inject)
    )
    down_mode = getattr(layer.mlp, "_mtplx_moe_grouped_down_mode", "auto")
    if defer_combine:
        block_out = moe_grouped_verify.forward(
            layer.mlp,
            mixed,
            down_mode=down_mode,
        )
        return hyper, (block_out, inject)
    return moe_grouped_verify.forward(
        layer.mlp,
        mixed,
        hyper,
        inject,
        down_mode=down_mode,
    )


def _try_moe_grouped_verify_block(block: SparseMoeBlock, x: mx.array, rows: int) -> mx.array | None:
    if 1 <= rows <= MOE_GROUPED_VERIFY_MAX_ROWS and getattr(block, "_mtplx_moe_grouped_verify", None):
        from .kernels import moe_grouped_verify

        if moe_grouped_verify.serves(block, rows, x.dtype):
            return moe_grouped_verify.forward(
                block,
                x,
                down_mode=getattr(block, "_mtplx_moe_grouped_down_mode", "auto"),
            )
    return None


class _M4Stage3SparseMoeBlock(SparseMoeBlock):
    def __call__(self, x: mx.array) -> mx.array:
        rows = int(x.size // x.shape[-1])
        grouped = _try_moe_grouped_verify_block(self, x, rows)
        if grouped is not None:
            return grouped
        if rows == 4:
            return _m4_forward(self, x, self._mtplx_m4_stage3)
        return super().__call__(x)


class _M4RoutedDownReduceSparseMoeBlock(SparseMoeBlock):
    def __call__(self, x: mx.array) -> mx.array:
        rows = int(x.size // x.shape[-1])
        grouped = _try_moe_grouped_verify_block(self, x, rows)
        if grouped is not None:
            return grouped
        if rows == 4:
            return _m4_routed_down_reduce_forward(
                self,
                x,
                self._mtplx_m4_routed_down_reduce,
            )
        return super().__call__(x)


class _M4RoutedDownResidualTailDecoderLayer(DecoderLayer):
    _supports_deferred_combine: bool = True

    def __call__(
        self,
        hidden,
        *,
        input_ids,
        ssm_mask,
        cache,
        tap_prev_out=None,
        pending=None,
        defer_combine: bool = False,
    ):
        rows = int(hidden.size // hidden.shape[-1])
        if 1 <= rows <= MOE_GROUPED_VERIFY_MAX_ROWS and getattr(self.mlp, "_mtplx_moe_grouped_verify", None):
            from .kernels import moe_grouped_verify

            if moe_grouped_verify.serves(self.mlp, rows, hidden.dtype):
                return _moe_grouped_verify_layer_forward(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    tap_prev_out=tap_prev_out,
                    pending=pending,
                    defer_combine=defer_combine,
                )
        if rows == 4 and not defer_combine:
            return _m4_routed_down_residual_tail_layer_forward(
                self,
                hidden,
                input_ids=input_ids,
                ssm_mask=ssm_mask,
                cache=cache,
                tap_prev_out=tap_prev_out,
                pending=pending,
            )
        return super().__call__(
            hidden,
            input_ids=input_ids,
            ssm_mask=ssm_mask,
            cache=cache,
            tap_prev_out=tap_prev_out,
            pending=pending,
            defer_combine=defer_combine,
        )


def _rows_layer_forward(
    layer: DecoderLayer,
    hidden: mx.array,
    *,
    input_ids: mx.array,
    ssm_mask: mx.array,
    cache: Any,
    context: str,
    form: str,
    tap_prev_out: list[Any] | None = None,
    pending: Any = None,
) -> mx.array:
    """The layer at a decode width other than four (launch cut decode_widths):
    the stock layer with its expert block and residual write in the fused
    launches ``mtplx.kernels.moe_rows`` proved for this width and context."""

    from .kernels import moe_rows

    if "ple" in layer:
        if pending is not None:
            hidden = _flush_pending_before_ple(hidden, pending)
            pending = None
        hidden = hidden + layer.ple(hidden, input_ids, cache)

    mixed, hyper, inject = (
        layer.attn_hyper_connection(hidden)
        if pending is None
        else layer.attn_hyper_connection(hidden, pending=pending)
    )
    if tap_prev_out is not None:
        tap_prev_out[0] = mixed
    if layer.is_linear:
        block_out = layer.linear_attn(mixed, ssm_mask, cache)
    else:
        block_out = layer.self_attn(mixed, cache)
    mixed, hyper, inject = layer.mlp_hyper_connection(
        hyper, pending=(block_out, inject)
    )
    rows = int(mixed.size // mixed.shape[-1])
    moe_rows.note_engaged(rows, context, form)
    return moe_rows.forward(layer.mlp, mixed, hyper, inject, context, form)


class _DraftRowDecoderLayer(DecoderLayer):
    """The draft head's layer: at one row in a draft step its expert block and
    residual write are the joined form's four launches (launch cut
    ``moe_draft_row``, bound by ``moe_rows.install_draft_layer``); every other
    call is the stock layer."""

    _supports_deferred_combine: bool = True

    def __call__(
        self,
        hidden,
        *,
        input_ids,
        ssm_mask,
        cache,
        tap_prev_out=None,
        pending=None,
        defer_combine: bool = False,
    ):
        from .kernels import launch_cuts, moe_rows

        rows = int(hidden.size // hidden.shape[-1])
        if (
            1 <= rows <= MOE_GROUPED_VERIFY_MAX_ROWS
            and not self.is_linear
            and "ple" not in self
            and getattr(self.mlp, "_mtplx_moe_grouped_verify", None)
        ):
            from .kernels import moe_grouped_verify

            if moe_grouped_verify.serves(self.mlp, rows, hidden.dtype):
                return _moe_grouped_verify_layer_forward(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    tap_prev_out=tap_prev_out,
                    pending=pending,
                    defer_combine=defer_combine,
                )
        form = moe_rows.draft_form(self, rows, hidden.dtype)
        if form is not None and not defer_combine and not self.is_linear and "ple" not in self:
            moe_rows.note_draft_engaged()
            mixed, hyper, inject = (
                self.attn_hyper_connection(hidden)
                if pending is None
                else self.attn_hyper_connection(hidden, pending=pending)
            )
            if tap_prev_out is not None:
                tap_prev_out[0] = mixed
            block_out = self.self_attn(mixed, cache)
            mixed, hyper, inject = self.mlp_hyper_connection(
                hyper, pending=(block_out, inject)
            )
            call_ctx = launch_cuts.call_context() or launch_cuts.EAGER_PLAIN
            return moe_rows.forward(
                self.mlp, mixed, hyper, inject, call_ctx, form
            )
        return super().__call__(
            hidden,
            input_ids=input_ids,
            ssm_mask=ssm_mask,
            cache=cache,
            tap_prev_out=tap_prev_out,
            pending=pending,
            defer_combine=defer_combine,
        )


def install_draft_row_layer(text: Any) -> dict[str, Any]:
    """Bind the draft head's layer to the one-row expert lane, when the head is there and proves it."""

    from .kernels import moe_rows

    mtp = getattr(text, "mtp", None)
    layers = getattr(mtp, "layers", None) if mtp is not None else None
    layer = layers[0] if layers else None
    if layer is not None and type(layer) not in (DecoderLayer, _DraftRowDecoderLayer):
        layer = None
    report = moe_rows.install_draft_layer(layer)
    grouped_bound = bool(
        layer is not None
        and getattr(getattr(layer, "mlp", None), "_mtplx_moe_grouped_verify", None)
    )
    if layer is not None:
        layer.__class__ = (
            _DraftRowDecoderLayer if (report["bound"] or grouped_bound) else DecoderLayer
        )
    if grouped_bound and not report.get("bound"):
        report = dict(report)
        report["moe_grouped_verify_bound"] = True
    return report


class _M4PairedRoutedGluResidualTailDecoderLayer(DecoderLayer):
    _supports_deferred_combine: bool = True

    def __call__(
        self,
        hidden,
        *,
        input_ids,
        ssm_mask,
        cache,
        tap_prev_out=None,
        pending=None,
        defer_combine: bool = False,
    ):
        rows = int(hidden.size // hidden.shape[-1])
        if rows == 4:
            # In opt-in S-Mode, prefer moe_grouped_verify when installed so M=4
            # uses 4-bit shared expert packs + 4 launches/layer instead of the
            # 8-bit 7-launch stage-3 paired kernel; Lossless stays Class-A exact.
            use_smode_grouped = False
            if getattr(self.mlp, "_mtplx_moe_grouped_verify", None):
                from .kernels.nax_verify_qmm import smode_nax_verify_active

                if smode_nax_verify_active():
                    from .kernels import moe_grouped_verify

                    if moe_grouped_verify.serves(self.mlp, rows, hidden.dtype):
                        use_smode_grouped = True
            if use_smode_grouped:
                return _moe_grouped_verify_layer_forward(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    tap_prev_out=tap_prev_out,
                    pending=pending,
                    defer_combine=defer_combine,
                )
            if not defer_combine:
                return _m4_paired_routed_glu_residual_tail_layer_forward(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    tap_prev_out=tap_prev_out,
                    pending=pending,
                )
        if 1 <= rows <= MOE_GROUPED_VERIFY_MAX_ROWS and getattr(self.mlp, "_mtplx_moe_grouped_verify", None):
            from .kernels import moe_grouped_verify

            if moe_grouped_verify.serves(self.mlp, rows, hidden.dtype):
                return _moe_grouped_verify_layer_forward(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    tap_prev_out=tap_prev_out,
                    pending=pending,
                    defer_combine=defer_combine,
                )
        if rows <= 8 and not defer_combine and hidden.dtype in _STREAM_DTYPES:
            from .kernels import moe_rows

            served = moe_rows.form_for(self, rows)
            if served is not None:
                return _rows_layer_forward(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    context=served[0],
                    form=served[1],
                    tap_prev_out=tap_prev_out,
                    pending=pending,
                )
        return super().__call__(
            hidden,
            input_ids=input_ids,
            ssm_mask=ssm_mask,
            cache=cache,
            tap_prev_out=tap_prev_out,
            pending=pending,
            defer_combine=defer_combine,
        )


def _projection_contract(projection: Any) -> tuple[Any, ...]:
    return (
        int(projection.bits),
        int(projection.group_size),
        str(projection.mode),
        projection.weight.dtype,
        projection.scales.dtype,
        projection.biases.dtype,
        tuple(projection.weight.shape),
        tuple(projection.scales.shape),
        tuple(projection.biases.shape),
    )


def _fused_gu_contract(owner: Any) -> tuple[Any, ...]:
    return (
        int(owner.bits),
        int(owner.group_size),
        str(owner.mode),
        owner.gu_weight.dtype,
        owner.gu_scales.dtype,
        owner.gu_biases.dtype,
        tuple(owner.gu_weight.shape),
        tuple(owner.gu_scales.shape),
        tuple(owner.gu_biases.shape),
    )


def _contract(bits: int, group_size: int, weight_shape, groups_shape) -> tuple[Any, ...]:
    return (
        int(bits),
        int(group_size),
        "affine",
        mx.uint32,
        mx.bfloat16,
        mx.bfloat16,
        tuple(weight_shape),
        tuple(groups_shape),
        tuple(groups_shape),
    )


def _contracts(
    packing: _packing.ExpertPacking,
    *,
    hidden: int = 2560,
    num_experts: int = 512,
    inter: int = 640,
    shared_inter: int | None = None,
) -> dict[str, tuple[Any, ...]]:
    """Every pack's contract for a block of this packing and geometry.

    Optimized Speed on Flash-Next (2560, 512, 640) yields the shipped constants,
    field for field.
    """

    rg, sb = int(packing.routed_group), int(packing.shared_bits)
    sg = _packing.SHARED_GROUP
    h, e, ki = int(hidden), int(num_experts), int(inter)
    si = ki if shared_inter is None else int(shared_inter)
    return {
        "router": _contract(8, 64, (e, h * 8 // 32), (e, h // 64)),
        "shared gate": _contract(sb, sg, (1, h * sb // 32), (1, h // sg)),
        "routed fused GU": _contract(4, rg, (e, 2 * ki, h * 4 // 32), (e, 2 * ki, h // rg)),
        "shared fused GU": _contract(sb, sg, (2 * si, h * sb // 32), (2 * si, h // sg)),
        "routed down": _contract(4, rg, (e, h, ki * 4 // 32), (e, h, ki // rg)),
        "shared down": _contract(sb, sg, (h, si * sb // 32), (h, si // sg)),
    }


_OPTIMIZED_SPEED_CONTRACTS = _contracts(_packing.OPTIMIZED_SPEED)
_ROUTER_CONTRACT = _OPTIMIZED_SPEED_CONTRACTS["router"]
_SHARED_GATE_CONTRACT = _OPTIMIZED_SPEED_CONTRACTS["shared gate"]
_ROUTED_GU_CONTRACT = _OPTIMIZED_SPEED_CONTRACTS["routed fused GU"]
_SHARED_GU_CONTRACT = _OPTIMIZED_SPEED_CONTRACTS["shared fused GU"]
_ROUTED_DOWN_CONTRACT = _OPTIMIZED_SPEED_CONTRACTS["routed down"]
_SHARED_DOWN_CONTRACT = _OPTIMIZED_SPEED_CONTRACTS["shared down"]


_STREAM_DTYPES = (mx.bfloat16, mx.float16)
_PACKED_UINT32_BITS = (2, 4, 8)


def _packed_elements_per_word(bits: int) -> int | None:
    """Return quantized weights packed per uint32 word, or None if unsupported."""

    b = int(bits)
    return (32 // b) if b in _PACKED_UINT32_BITS else None


def _contract_for(contract: tuple, dtype) -> tuple:
    """A BF16 contract restated for the pack's 16-bit type (FP16 packs on M1/M2)."""

    return tuple(dtype if item is mx.bfloat16 else item for item in contract)


def _validate_layer_owner(layer: Any, *, index: int) -> None:
    if type(layer) is not DecoderLayer:
        raise ValueError(f"qwen4 M4 stage3 layer {index} has wrong decoder owner")


def _validate_block_contract(block: Any, *, index: int) -> _packing.ExpertPacking:
    """Validate MoE block quantization & geometry dynamically; return its packing."""

    from .kernels.qwen4_m4_routed_down import routed_down_supported
    from .kernels.qwen4_m4_routed_glu import routed_glu_supported

    label = f"qwen4 M4 stage3 layer {index}"
    if type(block) is not SparseMoeBlock:
        raise ValueError(f"{label} has wrong MoE owner")
    num_experts = int(block.num_experts)
    top_k = int(block.top_k)
    if num_experts <= 0:
        raise ValueError(f"{label} requires positive num_experts, got {num_experts}")
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"{label} requires valid top-k in [1, {num_experts}], got {top_k}")
    if not bool(block.norm_topk_prob):
        raise ValueError(f"{label} requires top-k probability normalization")
    if block.sharding_group is not None:
        raise ValueError(f"{label} does not support sharding")
    dtype = getattr(getattr(block.gate, "scales", None), "dtype", mx.bfloat16)
    if dtype not in _STREAM_DTYPES:
        dtype = mx.bfloat16
    routed_mod = block.switch_mlp
    gu_mode = str(getattr(getattr(routed_mod, "gate_proj", routed_mod), "mode", "affine"))
    up_mode = str(getattr(getattr(routed_mod, "up_proj", routed_mod), "mode", "affine"))
    dn_mode = str(getattr(getattr(routed_mod, "down_proj", routed_mod), "mode", "affine"))
    if gu_mode != "affine" or up_mode != "affine" or dn_mode != "affine":
        raise ValueError(f"{label} uses non-affine routed mode (served by moe_grouped_verify)")
    if type(routed_mod) is not _FusedGateUpSwitchGLU:
        raise ValueError(f"{label} lacks exact routed fused GU owner")
    if type(block.shared_expert) is not _FusedGateUpMLP:
        raise ValueError(f"{label} lacks exact shared fused GU owner")
    try:
        packing = _packing.of_block(block)
    except ValueError as exc:
        raise ValueError(f"{label} routed fused GU mismatch: {exc}") from exc

    try:
        routed_bits = int(getattr(routed_mod, "bits", 4))
        routed_down_bits = int(
            getattr(getattr(routed_mod, "down_proj", routed_mod), "bits", routed_bits)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} routed fused GU mismatch: invalid bits ({exc})") from exc
    routed_per_word = _packed_elements_per_word(routed_bits)
    if routed_per_word is None:
        raise ValueError(
            f"{label} routed fused GU uses unsupported {routed_bits}-bit packing "
            "(qwen4_m4_routed_glu requires 4-bit affine)"
        )

    routed_group = int(packing.routed_group)
    shared_group = _packing.SHARED_GROUP
    routed_gu_shape = tuple(block.switch_mlp.gu_weight.shape)
    if len(routed_gu_shape) != 3 or routed_gu_shape[0] != num_experts or routed_gu_shape[1] % 2 != 0:
        raise ValueError(f"{label} routed fused GU mismatch")
    inter = int(routed_gu_shape[1]) // 2
    hidden = int(routed_gu_shape[2]) * routed_per_word
    shared_gu_shape = tuple(block.shared_expert.gu_weight.shape)
    if len(shared_gu_shape) != 2 or shared_gu_shape[0] % 2 != 0:
        raise ValueError(f"{label} shared fused GU mismatch")
    shared_inter = int(shared_gu_shape[0]) // 2

    if not routed_glu_supported(hidden, inter, top_k, group_size=routed_group, bits=routed_bits):
        if routed_bits != 4:
            raise ValueError(
                f"{label} routed fused GU uses {routed_bits}-bit weights "
                f"(qwen4_m4_routed_glu supports 4-bit only; "
                f"hidden={hidden}, inter={inter}, group_size={routed_group})"
            )
        raise ValueError(f"{label} routed fused GU mismatch")
    if not routed_down_supported(hidden, inter, top_k, group_size=routed_group, bits=routed_down_bits):
        if routed_down_bits != 4:
            raise ValueError(
                f"{label} routed down uses {routed_down_bits}-bit weights "
                f"(qwen4_m4_routed_down supports 4-bit only; "
                f"hidden={hidden}, inter={inter}, group_size={routed_group})"
            )
        raise ValueError(f"{label} routed down mismatch")
    if hidden % shared_group != 0 or shared_inter % shared_group != 0:
        raise ValueError(f"{label} shared down mismatch")

    contracts = _contracts(
        packing,
        hidden=hidden,
        num_experts=num_experts,
        inter=inter,
        shared_inter=shared_inter,
    )
    if _projection_contract(block.gate) != _contract_for(contracts["router"], dtype):
        raise ValueError(f"{label} router mismatch")
    if _projection_contract(block.shared_expert_gate) != _contract_for(contracts["shared gate"], dtype):
        raise ValueError(f"{label} shared gate mismatch")
    if _fused_gu_contract(block.switch_mlp) != _contract_for(contracts["routed fused GU"], dtype):
        raise ValueError(f"{label} routed fused GU mismatch")
    if _fused_gu_contract(block.shared_expert) != _contract_for(contracts["shared fused GU"], dtype):
        raise ValueError(f"{label} shared fused GU mismatch")
    if _projection_contract(block.switch_mlp.down_proj) != _contract_for(contracts["routed down"], dtype):
        raise ValueError(f"{label} routed down mismatch")
    if _projection_contract(block.shared_expert.down_proj) != _contract_for(contracts["shared down"], dtype):
        raise ValueError(f"{label} shared down mismatch")
    return packing


def _validate_input_contract(layer: Any, *, index: int) -> None:
    connection = getattr(layer, "mlp_hyper_connection", None)
    norm = getattr(connection, "hc_norm", None)
    weight = getattr(norm, "weight", None)
    hc_count = getattr(connection, "hc_count", None)
    hidden_size = getattr(connection, "hidden_size", None)
    if hc_count is None or hidden_size is None:
        inferred_hidden, _, _, _ = _block_geometry(getattr(layer, "mlp", None))
        if hidden_size is None:
            hidden_size = inferred_hidden
        if hc_count is None:
            hc_count = 4
    expected_shape = (int(hc_count) * int(hidden_size),)
    if (
        weight is None
        or tuple(weight.shape) != expected_shape
        or weight.dtype not in _STREAM_DTYPES
    ):
        raise ValueError(
            f"qwen4 M4 stage3 layer {index} requires BF16 hidden input ownership (FP16 on FP16 packs)"
        )


def _validate_residual_tail_contract(layer: Any, *, index: int) -> tuple[int, int]:
    """Admit any aligned 16-bit hyper geometry consumed by the fused store."""

    label = f"qwen4 M4 residual tail layer {index}"
    connection = getattr(layer, "mlp_hyper_connection", None)
    hc_count = int(getattr(connection, "hc_count", -1)) if connection is not None else -1
    hidden_size = int(getattr(connection, "hidden_size", -1)) if connection is not None else -1
    if connection is None or hc_count < 1 or hidden_size <= 0:
        raise ValueError(f"{label} requires positive hyper streams and hidden_size")
    inject_projection = getattr(connection, "block_inject_weight", None)
    inject_weight = getattr(inject_projection, "weight", None)
    if (
        inject_weight is None
        or tuple(inject_weight.shape) != (hc_count, hc_count * hidden_size)
        or inject_weight.dtype not in _STREAM_DTYPES
    ):
        raise ValueError(f"{label} requires BF16 inject ownership (FP16 on FP16 packs)")
    return hc_count, hidden_size


def _block_geometry(block: Any) -> tuple[int, int, int, int]:
    """Read ``(hidden, num_experts, top_k, inter)`` from a validated MoE block."""

    switch_mlp = getattr(block, "switch_mlp", None)
    gu_weight = getattr(switch_mlp, "gu_weight", None)
    is_lut4 = False
    if gu_weight is None:
        gu_weight = getattr(switch_mlp, "gu_lut4_weight", None)
        is_lut4 = gu_weight is not None
    if (
        gu_weight is None
        or not hasattr(block, "num_experts")
        or not hasattr(block, "top_k")
    ):
        return 2560, 512, 10, 640
    routed_gu_shape = tuple(gu_weight.shape)
    inter = int(routed_gu_shape[1]) // 2
    if is_lut4:
        per_word = 8
    else:
        raw_bits = getattr(switch_mlp, "bits", 4)
        try:
            per_word = _packed_elements_per_word(4 if raw_bits is None else int(raw_bits))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"unsupported packed uint32 routed weight bit width: {raw_bits!r}"
            ) from exc
        if per_word is None:
            raise ValueError(
                f"unsupported packed uint32 routed weight bit width: {raw_bits!r}"
            )
    hidden = int(routed_gu_shape[2]) * per_word
    return hidden, int(block.num_experts), int(block.top_k), inter


def _block_shared_inter(block: Any, default_inter: int) -> int:
    shared_gu = getattr(getattr(block, "shared_expert", None), "gu_weight", None)
    if shared_gu is None or len(tuple(shared_gu.shape)) != 2:
        return int(default_inter)
    return int(shared_gu.shape[0]) // 2


def bind_qwen4_m4_residual_tail(layer: Any, *, index: int):
    """Validate and bind the optional M4 residual tail at construction."""

    _validate_input_contract(layer, index=index)
    hc_count, _ = _validate_residual_tail_contract(layer, index=index)
    packing = _validate_block_contract(layer.mlp, index=index)
    hidden, _num_experts, top_k, inter = _block_geometry(layer.mlp)
    if (hidden, top_k, inter, hc_count) == (2560, 10, 640, 4):
        return bind_residual_tail(packing.routed_group)
    return bind_stage3_routed_down_residual_tail(
        packing.routed_group, hidden=hidden, top_k=top_k, k=inter, hc_count=hc_count
    )


def _build_install_plans(
    layers,
    *,
    stage3,
    routed_down_reduce,
    routed_down_residual_tail_enabled: bool,
):
    plans = []
    packings = set()
    geometries = set()
    for index, layer in enumerate(layers):
        block = layer.mlp
        if routed_down_residual_tail_enabled:
            _validate_layer_owner(layer, index=index)
        _validate_input_contract(layer, index=index)
        packings.add(_validate_block_contract(block, index=index))
        if routed_down_residual_tail_enabled:
            tail_geom = _validate_residual_tail_contract(layer, index=index)
            hc_count = (
                int(tail_geom[0])
                if isinstance(tail_geom, tuple)
                else int(getattr(getattr(layer, "mlp_hyper_connection", None), "hc_count", 4))
            )
        else:
            hc_count = int(getattr(getattr(layer, "mlp_hyper_connection", None), "hc_count", 4))
        hidden, num_experts, top_k, inter = _block_geometry(block)
        shared_inter = _block_shared_inter(block, inter)
        geometries.add((hidden, num_experts, top_k, inter, shared_inter, hc_count))
        plans.append((layer, block, stage3, routed_down_reduce))
    if len(packings) > 1:
        # One set of kernels serves the model; a pack that mixes packings
        # across layers is not one the lane was written for.
        raise ValueError(f"qwen4 M4 stage3 layers carry more than one packing: {sorted(packings)}")
    if len(geometries) > 1:
        raise ValueError(f"qwen4 M4 stage3 layers carry more than one geometry: {sorted(geometries)}")
    return tuple(plans)


def model_packing(layers) -> _packing.ExpertPacking:
    """The one packing every layer's expert block carries (validated)."""

    packings = {_validate_block_contract(layer.mlp, index=index) for index, layer in enumerate(layers)}
    if len(packings) != 1:
        raise ValueError(f"qwen4 M4 stage3 layers carry more than one packing: {sorted(packings)}")
    return packings.pop()


def _installation_report(
    *,
    layer_count: int,
    max_delta: float,
    routed_down_reduce_enabled: bool,
    routed_down_residual_tail_enabled: bool,
    routed_glu_enabled: bool = False,
    route_kernel_enabled: bool = False,
    route_kernel_vec_lanes: int | None = None,
    packing: _packing.ExpertPacking = _packing.OPTIMIZED_SPEED,
) -> dict[str, Any]:
    routed = f"q4g{int(packing.routed_group)}"
    return {
        "installed": True,
        "layers": layer_count,
        "rows": 4,
        "max_abs_diff": max_delta,
        "boundary": (
            f"paired_routed_{routed}_glu_reduce_shared_add_mlp_residual"
            if routed_glu_enabled
            else f"routed_{routed}_reduce_shared_add_mlp_residual"
            if routed_down_residual_tail_enabled
            else "stock_qmm_combine_tail"
        ),
        "reference_boundary": (
            "retained_m4_routed_down_then_stock_residual"
            if routed_down_residual_tail_enabled
            else "stock_sparse_moe_block"
        ),
        "routed": f"stock_q4/g{int(packing.routed_group)}",
        "shared": f"stock_q{int(packing.shared_bits)}/g{_packing.SHARED_GROUP}",
        "packing": {"routed_group": int(packing.routed_group), "shared_bits": int(packing.shared_bits)},
        "routed_down_reduce": routed_down_reduce_enabled,
        "routed_down_residual_tail": routed_down_residual_tail_enabled,
        "paired_routed_glu": routed_glu_enabled,
        "paired_routed_glu_layers": layer_count if routed_glu_enabled else 0,
        "route_kernel": {
            "installed": bool(route_kernel_enabled),
            "layers": layer_count if route_kernel_enabled else 0,
            "vec_lanes": route_kernel_vec_lanes,
            "dispatches_per_layer": (
                _route_kernel.FUSED_DISPATCHES_PER_LAYER
                if route_kernel_enabled
                else _route_kernel.EAGER_DISPATCHES_PER_LAYER
            ),
        },
        "exact_layers": layer_count,
        "combined_residual_tail_layers": (
            layer_count if routed_down_residual_tail_enabled else 0
        ),
    }


def _install_validated_plans(
    plans,
    *,
    routed_down_reduce_enabled: bool,
    routed_down_residual_tail_enabled: bool,
    routed_glu_enabled: bool = False,
    routed_glu=None,
    route=None,
) -> None:
    """Mutate only the complete plan set after validation and exact self-checks."""

    for layer, block, stage3, routed_down_reduce in plans:
        block._mtplx_m4_stage3 = stage3
        if routed_glu_enabled:
            layer._mtplx_m4_routed_glu = routed_glu
            layer._mtplx_m4_routed_down_residual_tail = routed_down_reduce
            # Plain callable or None; Module.__setattr__ keeps it off the
            # parameter dict, and the forward reads it with getattr so an
            # un-armed layer never pays a branch on a missing attribute.
            layer._mtplx_m4_route = route
            layer.__class__ = _M4PairedRoutedGluResidualTailDecoderLayer
        elif routed_down_residual_tail_enabled:
            layer._mtplx_m4_routed_down_residual_tail = routed_down_reduce
            layer.__class__ = _M4RoutedDownResidualTailDecoderLayer
        elif routed_down_reduce_enabled:
            block._mtplx_m4_routed_down_reduce = routed_down_reduce
            block.__class__ = _M4RoutedDownReduceSparseMoeBlock
        else:
            block.__class__ = _M4Stage3SparseMoeBlock


def _same_bits(want: mx.array, got: mx.array) -> mx.array:
    """``array_equal`` on bit patterns: -0 and +0 differ, as they do in a
    later sum, a sign test or a sort. Integer arrays compare as values."""

    if want.dtype != got.dtype or want.shape != got.shape:
        return mx.array(False)
    if mx.issubdtype(want.dtype, mx.floating):
        view = {2: mx.uint16, 4: mx.uint32}[want.dtype.size]
        return mx.array_equal(mx.view(want, view), mx.view(got, view))
    return mx.array_equal(want, got)


def install_qwen4_m4_stage3(
    runtime: Any,
    *,
    routed_down_reduce_enabled: bool,
    routed_down_residual_tail_enabled: bool,
    routed_glu_enabled: bool = False,
    moe_grouped_verify_enabled: bool | None = None,
    moe_grouped_verify_rows: tuple[int, ...] = MOE_GROUPED_VERIFY_ROWS,
    moe_grouped_verify_down_mode: str | None = None,
) -> dict[str, Any]:
    """Validate every owner, self-check the kernel, then install M4 directly."""

    text = _text_model(runtime)
    layers = tuple(text.model.layers)
    if not layers:
        raise ValueError("qwen4 M4 stage3 requires at least 1 layer")

    route_kernel_enabled = qwen4_route_kernel_enabled()
    route_kernel_vec_lanes = (
        qwen4_route_kernel_vec_lanes() if route_kernel_enabled else None
    )
    _validate_feature_combination(
        routed_down_reduce_enabled=routed_down_reduce_enabled,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
        routed_glu_enabled=routed_glu_enabled,
        route_kernel_enabled=route_kernel_enabled,
    )
    validated_plans = _build_install_plans(
        layers,
        stage3=None,
        routed_down_reduce=None,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
    )
    packing = model_packing(layers)
    first_layer, first_block, _, _ = validated_plans[0]
    hidden, num_experts, top_k, inter = _block_geometry(first_block)
    shared_inter = _block_shared_inter(first_block, inter)
    hc_count = int(getattr(getattr(first_layer, "mlp_hyper_connection", None), "hc_count", 4))
    is_default = (hidden, num_experts, top_k, inter, shared_inter, hc_count) == (2560, 512, 10, 640, 640, 4)

    if route_kernel_enabled:
        # Construction-bound: every pack the two kernels hardcode is checked
        # before anything is bound, with the offending field named. Runs after
        # _build_install_plans so an owner-type problem reports as one.
        for index, (_, block, _, _) in enumerate(validated_plans):
            _route_kernel.check_contract(block, index=index)
    if is_default:
        stage3 = bind()
        routed_down_reduce = (
            bind_residual_tail(packing.routed_group)
            if routed_down_residual_tail_enabled
            else bind_routed_down_reduce(packing.routed_group)
            if routed_down_reduce_enabled
            else None
        )
        routed_glu = bind_routed_glu(packing.routed_group) if routed_glu_enabled else None
        route = (
            _route_kernel.bind(
                vec_lanes=route_kernel_vec_lanes,
                shared_gate_bits=packing.shared_bits,
            )
            if route_kernel_enabled
            else None
        )
    else:
        stage3 = bind(hidden=hidden, top_k=top_k)
        routed_down_reduce = (
            bind_stage3_routed_down_residual_tail(
                packing.routed_group,
                hidden=hidden,
                top_k=top_k,
                k=inter,
                hc_count=hc_count,
            )
            if routed_down_residual_tail_enabled
            else bind_stage3_routed_down_reduce(
                packing.routed_group, hidden=hidden, top_k=top_k, k=inter
            )
            if routed_down_reduce_enabled
            else None
        )
        routed_glu = (
            bind_routed_glu(
                packing.routed_group, hidden=hidden, top_k=top_k, intermediate=inter
            )
            if routed_glu_enabled
            else None
        )
        route = (
            _route_kernel.bind(
                vec_lanes=route_kernel_vec_lanes,
                shared_gate_bits=packing.shared_bits,
                hidden=hidden,
                num_experts=num_experts,
                top_k=top_k,
            )
            if route_kernel_enabled
            else None
        )
    plans = tuple(
        (layer, block, stage3, routed_down_reduce)
        for layer, block, _, _ in validated_plans
    )

    stream_dtype = mx.bfloat16
    if plans:
        candidate_dtype = getattr(plans[0][1].gate.scales, "dtype", mx.bfloat16)
        if candidate_dtype in _STREAM_DTYPES:
            stream_dtype = candidate_dtype
        for index, (layer, block, _, _) in enumerate(plans):
            if block.gate.scales.dtype != stream_dtype:
                raise ValueError(
                    f"qwen4 M4 stage3 layer {index} stream dtype "
                    f"{block.gate.scales.dtype} does not match layer 0 ({stream_dtype})"
                )
            hc_dtype = layer.mlp_hyper_connection.hc_norm.weight.dtype
            if hc_dtype != stream_dtype:
                raise ValueError(
                    f"qwen4 M4 stage3 layer {index} hidden input dtype {hc_dtype} "
                    f"does not match pack stream dtype ({stream_dtype})"
                )
            if routed_down_residual_tail_enabled:
                inject_dtype = (
                    layer.mlp_hyper_connection.block_inject_weight.weight.dtype
                )
                if inject_dtype != stream_dtype:
                    raise ValueError(
                        f"qwen4 M4 residual tail layer {index} inject dtype "
                        f"{inject_dtype} does not match pack stream dtype ({stream_dtype})"
                    )
    sample = mx.sin(mx.arange(4 * hidden, dtype=mx.float32) * 0.0009765625)
    sample = sample.reshape(1, 4, hidden).astype(stream_dtype)
    max_delta = 0.0
    route_declined_reason: str | None = None
    for index, (layer, block, stage3, routed_down_reduce) in enumerate(plans):
        if route is not None:
            # The route head decides WHICH experts run. A near-tie that flips
            # is not a rounding-class difference, so this gate compares all
            # three emitted tensors bit for bit, no tolerance.
            _route_kernel.check_input(sample.reshape(4, hidden), hidden=hidden)
            reference_route = _route_kernel.stock_route(block, sample)
            candidate_route = route(
                sample.reshape(4, hidden),
                block.gate.weight,
                block.gate.scales,
                block.gate.biases,
                block.shared_expert_gate.weight,
                block.shared_expert_gate.scales,
                block.shared_expert_gate.biases,
            )
            names = ("expert_ids", "route_scores", "shared_factor")
            checks = tuple(
                _same_bits(want, got)
                for want, got in zip(reference_route, candidate_route)
            )
            mx.eval(checks)
            for name, ok in zip(names, checks):
                if not bool(ok.item()):
                    msg = (
                        f"{QWEN4_ROUTE_KERNEL_ENV} layer {index}: {name} is "
                        "not bit-exact with the stock routing scaffold"
                    )
                    if os.environ.get("MTPLX_STRICT_CLAIMS", "").strip().lower() in {
                        "1",
                        "true",
                        "yes",
                        "on",
                    }:
                        raise ValueError(msg)
                    print(
                        f"[mtplx] WARNING: declined {msg}; keeping bit-exact stock routing",
                        flush=True,
                    )
                    route_declined_reason = f"layer_{index}_{name}_not_bit_exact"
                    route = None
                    route_kernel_enabled = False
                    break
        stock = None if routed_down_residual_tail_enabled else block(sample)
        reference = _m4_forward(block, sample, stage3)
        if routed_down_residual_tail_enabled:
            hyper = mx.sin(
                mx.arange(4 * hc_count * hidden, dtype=mx.float32) * 0.000244140625
            ).reshape(1, 4, hc_count * hidden).astype(stream_dtype)
            inject = mx.cos(
                mx.arange(4 * hc_count, dtype=mx.float32) * 0.0625
            ).reshape(1, 4, hc_count).astype(stream_dtype)
            candidate = (
                _m4_paired_routed_glu_residual_tail_forward(
                    block,
                    sample,
                    routed_glu,
                    routed_down_reduce,
                    hyper,
                    inject,
                    route=route,
                    allow_grouped_verify=False,
                )
                if routed_glu_enabled
                else _m4_routed_down_residual_tail_forward(
                    block,
                    sample,
                    routed_down_reduce,
                    hyper,
                    inject,
                )
            )
            reference = hyper + (
                reference[..., None, :] * inject[..., :, None]
            ).reshape(*hyper.shape)
        elif routed_down_reduce_enabled:
            candidate = _m4_routed_down_reduce_forward(
                block, sample, routed_down_reduce
            )
        else:
            candidate = reference
        if routed_down_reduce_enabled:
            exact = _same_bits(reference, candidate)
            mx.eval(exact)
            if not bool(exact.item()):
                raise ValueError(
                    f"qwen4 M4 stage3 layer {index} routed-down "
                    "reduction self-check failed"
                )
        comparison = reference if routed_down_residual_tail_enabled else stock
        delta = mx.max(
            mx.abs(comparison.astype(mx.float32) - candidate.astype(mx.float32))
        )
        finite = mx.all(mx.isfinite(candidate))
        mx.eval(delta, finite)
        observed = float(delta.item())
        if not bool(finite.item()) or observed > 0.001953125:
            raise ValueError(
                f"qwen4 M4 stage3 layer {index} self-check failed: dmax={observed}"
            )
        max_delta = max(max_delta, observed)

    _install_validated_plans(
        plans,
        routed_down_reduce_enabled=routed_down_reduce_enabled,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
        routed_glu_enabled=routed_glu_enabled,
        routed_glu=routed_glu,
        route=route,
    )
    report = _installation_report(
        layer_count=len(plans),
        max_delta=max_delta,
        routed_down_reduce_enabled=routed_down_reduce_enabled,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
        routed_glu_enabled=routed_glu_enabled,
        route_kernel_enabled=route_kernel_enabled,
        route_kernel_vec_lanes=route_kernel_vec_lanes,
        packing=packing,
    )
    if route_declined_reason is not None:
        report["route_declined_reason"] = route_declined_reason
    if routed_glu_enabled and routed_down_residual_tail_enabled:
        # Launch cut moe_shared: each layer's own packs are checked bit for
        # bit against the form just installed before that layer is bound.
        from .kernels import moe_shared

        report["moe_shared"] = moe_shared.install(
            layers, routed_glu=routed_glu, vec_lanes=route_kernel_vec_lanes
        )
        # Launch cut decode_widths: the same expert lane at 1 to 8 rows, each
        # width proved against the stock block in each context it serves.
        from .kernels import moe_rows

        report["moe_rows"] = moe_rows.install(layers)
        # Launch cut moe_draft_row: the draft head's own layer at one row.
        report["moe_draft_row"] = install_draft_row_layer(text)
    if moe_grouped_verify_enabled is True:
        grouped_report = install_moe_grouped_verify(
            layers,
            rows=moe_grouped_verify_rows,
            down_mode=moe_grouped_verify_down_mode,
        )
        report["moe_grouped_verify"] = grouped_report
        runtime.qwen4_moe_coalesced_report = grouped_report
    runtime.qwen4_m4_stage3_report = report
    return report


__all__ = [
    "MOE_GROUPED_VERIFY_MAX_ROWS",
    "MOE_GROUPED_VERIFY_ROWS",
    "QWEN4_MOE_COALESCED_DOWN_ENV",
    "QWEN4_MOE_COALESCED_ENV",
    "QWEN4_ROUTE_KERNEL_ENV",
    "QWEN4_ROUTE_KERNEL_VEC_LANES_ENV",
    "install_moe_grouped_verify",
    "install_qwen4_m4_stage3",
    "moe_grouped_verify_compatible",
    "qwen4_m4_routed_down_reduce_enabled",
    "qwen4_m4_routed_down_residual_tail_enabled",
    "qwen4_m4_routed_glu_enabled",
    "qwen4_m4_stage3_enabled",
    "qwen4_m4_stage3_flags",
    "qwen4_moe_coalesced_down_mode",
    "qwen4_moe_coalesced_enabled",
    "qwen4_route_kernel_enabled",
    "qwen4_route_kernel_vec_lanes",
    "reset_qwen4_route_kernel_cache",
    "resolved_moe_grouped_down_mode",
]
