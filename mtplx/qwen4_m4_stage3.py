"""Construction-bound fixed-width stock-QMM combine route for Qwen4-family MoE."""

from __future__ import annotations

import os
from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .kernels import qwen4_m4_route as _route_kernel
from .kernels.qwen4_m4_routed_down import (
    bind as bind_routed_down_reduce,
    bind_residual_tail,
)
from .kernels.qwen4_m4_routed_glu import bind as bind_routed_glu
from .kernels.qwen4_m4_stage3 import bind
from .models.qwen4_exp import (
    DecoderLayer,
    SparseMoeBlock,
    _FusedGateUpMLP,
    _FusedGateUpSwitchGLU,
)
from .qwen4_fixed_verify import is_qwen4_fixed_verify_config
from .runtime_options import env_bool


def _exact_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def is_qwen4_m4_stage3_config(config: dict[str, Any] | None) -> bool:
    """Identify supported Qwen4-family Stage-3 MoE kernel geometries."""

    if not isinstance(config, dict) or not is_qwen4_fixed_verify_config(config):
        return False
    text = (
        config["text_config"]
        if isinstance(config.get("text_config"), dict)
        else config
    )
    num_experts = _exact_int(text.get("num_experts"))
    top_k = _exact_int(text.get("num_experts_per_tok"))
    hidden_size = _exact_int(text.get("hidden_size"))
    moe_intermediate_size = _exact_int(text.get("moe_intermediate_size"))
    shared_intermediate_size = _exact_int(
        text.get("shared_expert_intermediate_size")
    )
    hc_count = _exact_int(text.get("hc_count"))
    norm_topk_prob = text.get("norm_topk_prob", True)
    return (
        num_experts is not None
        and num_experts > 0
        and num_experts % 128 == 0
        and top_k in (8, 10)
        and hidden_size is not None
        and hidden_size > 0
        and hidden_size % 512 == 0
        and moe_intermediate_size is not None
        and moe_intermediate_size > 0
        and moe_intermediate_size % 64 == 0
        and shared_intermediate_size == moe_intermediate_size
        and hc_count == 4
        and norm_topk_prob is True
    )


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


def _m4_forward(
    block: SparseMoeBlock,
    x: mx.array,
    stage3,
    *,
    rows: int = 4,
    top_k: int = 10,
    hidden: int = 2560,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argpartition(gates, kth=-block.top_k, axis=-1)[
        ..., -block.top_k :
    ]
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
    routed_down = routed.down_proj(
        routed_h,
        expert_ids,
        sorted_indices=False,
    ).squeeze(-2).reshape(rows, top_k, hidden)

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
    shared_down = shared.down_proj(shared_h).reshape(rows, hidden)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(rows)

    output = stage3(
        routed_down,
        shared_down,
        route_scores.reshape(rows, top_k).astype(act_dtype),
        shared_factor.astype(act_dtype),
    )
    return output.reshape(x.shape).astype(x.dtype)


def _m4_routed_down_reduce_forward(
    block: SparseMoeBlock,
    x: mx.array,
    routed_down_reduce,
    *,
    rows: int = 4,
    top_k: int = 10,
    k_inter: int = 640,
    hidden: int = 2560,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argpartition(gates, kth=-block.top_k, axis=-1)[
        ..., -block.top_k :
    ]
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
    routed_h = (nn.silu(routed_gate) * routed_up).reshape(rows, top_k, k_inter)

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
    shared_down = shared.down_proj(shared_h).reshape(rows, hidden)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(rows)

    if (rows, top_k, act_dtype) == (4, 10, mx.bfloat16):
        route_scores_arg = route_scores.reshape(4, 10).astype(mx.bfloat16)
    else:
        route_scores_arg = route_scores.reshape(rows, top_k).astype(act_dtype)

    output = routed_down_reduce(
        routed_h,
        routed.down_proj.weight,
        routed.down_proj.scales,
        routed.down_proj.biases,
        expert_ids.reshape(rows, top_k),
        route_scores_arg,
        shared_down,
        shared_factor.astype(act_dtype),
    )
    return output.reshape(x.shape).astype(x.dtype)


def _m4_routed_down_residual_tail_forward(
    block: SparseMoeBlock,
    x: mx.array,
    routed_down_residual_tail,
    hyper: mx.array,
    inject: mx.array,
    *,
    rows: int = 4,
    top_k: int = 10,
    k_inter: int = 640,
    hidden: int = 2560,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    expert_ids = mx.argpartition(gates, kth=-block.top_k, axis=-1)[
        ..., -block.top_k :
    ]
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
    routed_h = (nn.silu(routed_gate) * routed_up).reshape(rows, top_k, k_inter)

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
    shared_down = shared.down_proj(shared_h).reshape(rows, hidden)
    shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(rows)

    return routed_down_residual_tail(
        routed_h,
        routed.down_proj.weight,
        routed.down_proj.scales,
        routed.down_proj.biases,
        expert_ids.reshape(rows, top_k),
        route_scores.reshape(rows, top_k).astype(act_dtype),
        shared_down,
        shared_factor.astype(act_dtype),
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
    rows: int = 4,
    top_k: int = 10,
    hidden: int = 2560,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Paired routed GLU producer plus the fused residual tail.

    Both routed gathers on this lane happen inside Metal kernels (the paired
    GLU kernel resolves ``expert = expert_ids[selected]`` and walks the fused
    pack itself; the routed-down kernel does the same over its fixed
    ``SLOT_ORDER`` reduction tree), so the expert ids handed to them must keep
    the order the kernels were validated against.
    """

    # One metadata-only view, shared by the route head and the routed GLU.
    row_view = x.reshape(rows, hidden)
    if route is None:
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        expert_ids = mx.argpartition(gates, kth=-block.top_k, axis=-1)[
            ..., -block.top_k :
        ]
        route_scores = mx.take_along_axis(gates, expert_ids, axis=-1)
        if block.norm_topk_prob:
            route_scores = route_scores / route_scores.sum(
                axis=-1, keepdims=True
            )
        expert_ids = expert_ids.reshape(rows, top_k)
        route_scores = route_scores.reshape(rows, top_k)
        shared_factor = mx.sigmoid(block.shared_expert_gate(x)).reshape(rows)
    else:
        # MTPLX_QWEN4_ROUTE_KERNEL: the same ten dispatches in two, emitting
        # the tuple below directly. Validated bit-exact per layer at install.
        expert_ids, route_scores, shared_factor = route(
            row_view,
            block.gate.weight,
            block.gate.scales,
            block.gate.biases,
            block.shared_expert_gate.weight,
            block.shared_expert_gate.scales,
            block.shared_expert_gate.biases,
        )

    routed = block.switch_mlp
    routed_h = routed_gu_activation(
        row_view,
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
    shared_down = shared.down_proj(shared_h).reshape(rows, hidden)

    return routed_down_residual_tail(
        routed_h,
        routed.down_proj.weight,
        routed.down_proj.scales,
        routed.down_proj.biases,
        expert_ids,
        route_scores.astype(act_dtype),
        shared_down,
        shared_factor.astype(act_dtype),
        hyper,
        inject,
    )


def _m4_routed_down_residual_tail_layer_forward(
    layer: DecoderLayer,
    hidden: mx.array,
    *,
    input_ids: mx.array,
    ssm_mask: mx.array,
    cache: Any,
    routed_down_residual_tail: Any = None,
    rows: int | None = None,
    top_k: int | None = None,
    k_inter: int | None = None,
    hidden_size: int | None = None,
    act_dtype: mx.Dtype | None = None,
) -> mx.array:
    if "ple" in layer:
        hidden = hidden + layer.ple(hidden, input_ids, cache)

    mixed, hyper, inject = layer.attn_hyper_connection(hidden)
    if layer.is_linear:
        block_out = layer.linear_attn(mixed, ssm_mask, cache)
    else:
        block_out = layer.self_attn(mixed, cache)
    # The attention write rides into the MLP read (see DecoderLayer).
    mixed, hyper, inject = layer.mlp_hyper_connection(
        hyper, pending=(block_out, inject)
    )
    tail = (
        layer._mtplx_m4_routed_down_residual_tail
        if routed_down_residual_tail is None
        else routed_down_residual_tail
    )
    if rows is None:
        return _m4_routed_down_residual_tail_forward(
            layer.mlp,
            mixed,
            tail,
            hyper,
            inject,
        )
    return _m4_routed_down_residual_tail_forward(
        layer.mlp,
        mixed,
        tail,
        hyper,
        inject,
        rows=rows,
        top_k=top_k,
        k_inter=k_inter,
        hidden=hidden_size,
        act_dtype=act_dtype,
    )


def _m4_paired_routed_glu_residual_tail_layer_forward(
    layer: DecoderLayer,
    hidden: mx.array,
    *,
    input_ids: mx.array,
    ssm_mask: mx.array,
    cache: Any,
    routed_glu: Any = None,
    routed_down_residual_tail: Any = None,
    route: Any = None,
    use_explicit_route: bool = False,
    rows: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    act_dtype: mx.Dtype | None = None,
) -> mx.array:
    if "ple" in layer:
        hidden = hidden + layer.ple(hidden, input_ids, cache)

    mixed, hyper, inject = layer.attn_hyper_connection(hidden)
    if layer.is_linear:
        block_out = layer.linear_attn(mixed, ssm_mask, cache)
    else:
        block_out = layer.self_attn(mixed, cache)
    # The attention write rides into the MLP read (see DecoderLayer).
    mixed, hyper, inject = layer.mlp_hyper_connection(
        hyper, pending=(block_out, inject)
    )
    glu = layer._mtplx_m4_routed_glu if routed_glu is None else routed_glu
    tail = (
        layer._mtplx_m4_routed_down_residual_tail
        if routed_down_residual_tail is None
        else routed_down_residual_tail
    )
    resolved_route = (
        route if use_explicit_route else getattr(layer, "_mtplx_m4_route", None)
    )
    if rows is None:
        return _m4_paired_routed_glu_residual_tail_forward(
            layer.mlp,
            mixed,
            glu,
            tail,
            hyper,
            inject,
            route=resolved_route,
        )
    return _m4_paired_routed_glu_residual_tail_forward(
        layer.mlp,
        mixed,
        glu,
        tail,
        hyper,
        inject,
        route=resolved_route,
        rows=rows,
        top_k=top_k,
        hidden=hidden_size,
        act_dtype=act_dtype,
    )


class _M4Stage3SparseMoeBlock(SparseMoeBlock):
    def __call__(self, x: mx.array) -> mx.array:
        rows = int(x.size // x.shape[-1])
        by_rows = getattr(self, "_mtplx_stage3_by_rows", None)
        if by_rows is not None:
            fn = by_rows.get(rows)
            if fn is not None:
                return fn(self, x)
            return super().__call__(x)
        if rows == 4:
            return _m4_forward(self, x, self._mtplx_m4_stage3)
        return super().__call__(x)


class _M4RoutedDownReduceSparseMoeBlock(SparseMoeBlock):
    def __call__(self, x: mx.array) -> mx.array:
        rows = int(x.size // x.shape[-1])
        by_rows = getattr(self, "_mtplx_stage3_by_rows", None)
        if by_rows is not None:
            fn = by_rows.get(rows)
            if fn is not None:
                return fn(self, x)
            return super().__call__(x)
        if rows == 4:
            return _m4_routed_down_reduce_forward(
                self,
                x,
                self._mtplx_m4_routed_down_reduce,
            )
        return super().__call__(x)


class _M4RoutedDownResidualTailDecoderLayer(DecoderLayer):
    def __call__(self, hidden, *, input_ids, ssm_mask, cache):
        rows = int(hidden.size // hidden.shape[-1])
        by_rows = getattr(self, "_mtplx_stage3_by_rows", None)
        if by_rows is not None:
            fn = by_rows.get(rows)
            if fn is not None:
                return fn(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                )
            return super().__call__(
                hidden,
                input_ids=input_ids,
                ssm_mask=ssm_mask,
                cache=cache,
            )
        if rows == 4:
            return _m4_routed_down_residual_tail_layer_forward(
                self,
                hidden,
                input_ids=input_ids,
                ssm_mask=ssm_mask,
                cache=cache,
            )
        return super().__call__(
            hidden,
            input_ids=input_ids,
            ssm_mask=ssm_mask,
            cache=cache,
        )


class _M4PairedRoutedGluResidualTailDecoderLayer(DecoderLayer):
    def __call__(self, hidden, *, input_ids, ssm_mask, cache):
        rows = int(hidden.size // hidden.shape[-1])
        by_rows = getattr(self, "_mtplx_stage3_by_rows", None)
        if by_rows is not None:
            fn = by_rows.get(rows)
            if fn is not None:
                return fn(
                    self,
                    hidden,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                )
            return super().__call__(
                hidden,
                input_ids=input_ids,
                ssm_mask=ssm_mask,
                cache=cache,
            )
        if rows == 4:
            return _m4_paired_routed_glu_residual_tail_layer_forward(
                self,
                hidden,
                input_ids=input_ids,
                ssm_mask=ssm_mask,
                cache=cache,
            )
        return super().__call__(
            hidden,
            input_ids=input_ids,
            ssm_mask=ssm_mask,
            cache=cache,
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


def _build_contracts(
    num_experts: int,
    hidden: int,
    intermediate: int,
    act_dtype: mx.Dtype,
) -> tuple[tuple[Any, ...], ...]:
    router_contract = (
        8,
        64,
        "affine",
        mx.uint32,
        act_dtype,
        act_dtype,
        (num_experts, hidden * 8 // 32),
        (num_experts, hidden // 64),
        (num_experts, hidden // 64),
    )
    shared_gate_contract = (
        8,
        64,
        "affine",
        mx.uint32,
        act_dtype,
        act_dtype,
        (1, hidden // 4),
        (1, hidden // 64),
        (1, hidden // 64),
    )
    routed_gu_contract = (
        4,
        32,
        "affine",
        mx.uint32,
        act_dtype,
        act_dtype,
        (num_experts, 2 * intermediate, hidden * 4 // 32),
        (num_experts, 2 * intermediate, hidden // 32),
        (num_experts, 2 * intermediate, hidden // 32),
    )
    shared_gu_contract = (
        8,
        64,
        "affine",
        mx.uint32,
        act_dtype,
        act_dtype,
        (2 * intermediate, hidden // 4),
        (2 * intermediate, hidden // 64),
        (2 * intermediate, hidden // 64),
    )
    routed_down_contract = (
        4,
        32,
        "affine",
        mx.uint32,
        act_dtype,
        act_dtype,
        (num_experts, hidden, intermediate * 4 // 32),
        (num_experts, hidden, intermediate // 32),
        (num_experts, hidden, intermediate // 32),
    )
    shared_down_contract = (
        8,
        64,
        "affine",
        mx.uint32,
        act_dtype,
        act_dtype,
        (hidden, intermediate // 4),
        (hidden, intermediate // 64),
        (hidden, intermediate // 64),
    )
    return (
        router_contract,
        shared_gate_contract,
        routed_gu_contract,
        shared_gu_contract,
        routed_down_contract,
        shared_down_contract,
    )


(
    _ROUTER_CONTRACT,
    _SHARED_GATE_CONTRACT,
    _ROUTED_GU_CONTRACT,
    _SHARED_GU_CONTRACT,
    _ROUTED_DOWN_CONTRACT,
    _SHARED_DOWN_CONTRACT,
) = _build_contracts(512, 2560, 640, mx.bfloat16)


def _validate_layer_owner(layer: Any, *, index: int) -> None:
    if type(layer) is not DecoderLayer:
        raise ValueError(f"qwen4 M4 stage3 layer {index} has wrong decoder owner")


def _validate_block_contract(
    block: Any,
    *,
    index: int,
    num_experts: int = 512,
    hidden: int = 2560,
    top_k: int = 10,
    intermediate: int = 640,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> None:
    label = f"qwen4 M4 stage3 layer {index}"
    if type(block) is not SparseMoeBlock:
        raise ValueError(f"{label} has wrong MoE owner")
    if int(block.num_experts) != num_experts:
        raise ValueError(f"{label} requires {num_experts} experts")
    if int(block.top_k) != top_k:
        raise ValueError(f"{label} requires exact top-k {top_k}")
    if not bool(block.norm_topk_prob):
        raise ValueError(f"{label} requires top-k probability normalization")
    if block.sharding_group is not None:
        raise ValueError(f"{label} does not support sharding")
    if type(block.switch_mlp) is not _FusedGateUpSwitchGLU:
        raise ValueError(f"{label} lacks exact routed fused GU owner")
    if type(block.shared_expert) is not _FusedGateUpMLP:
        raise ValueError(f"{label} lacks exact shared fused GU owner")
    (
        router_contract,
        shared_gate_contract,
        routed_gu_contract,
        shared_gu_contract,
        routed_down_contract,
        shared_down_contract,
    ) = _build_contracts(num_experts, hidden, intermediate, act_dtype)
    if _projection_contract(block.gate) != router_contract:
        raise ValueError(f"{label} router mismatch")
    if _projection_contract(block.shared_expert_gate) != shared_gate_contract:
        raise ValueError(f"{label} shared gate mismatch")
    if _fused_gu_contract(block.switch_mlp) != routed_gu_contract:
        raise ValueError(f"{label} routed fused GU mismatch")
    if _fused_gu_contract(block.shared_expert) != shared_gu_contract:
        raise ValueError(f"{label} shared fused GU mismatch")
    if _projection_contract(block.switch_mlp.down_proj) != routed_down_contract:
        raise ValueError(f"{label} routed down mismatch")
    if _projection_contract(block.shared_expert.down_proj) != shared_down_contract:
        raise ValueError(f"{label} shared down mismatch")


def _validate_input_contract(
    layer: Any,
    *,
    index: int,
    hidden: int = 2560,
    hc_count: int = 4,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> None:
    norm = getattr(getattr(layer, "mlp_hyper_connection", None), "hc_norm", None)
    weight = getattr(norm, "weight", None)
    if (
        weight is None
        or tuple(weight.shape) != (hc_count * hidden,)
        or weight.dtype != act_dtype
    ):
        dtype_name = "BF16" if act_dtype == mx.bfloat16 else str(act_dtype)
        raise ValueError(
            f"qwen4 M4 stage3 layer {index} requires {dtype_name} hidden input ownership"
        )


def _validate_residual_tail_contract(
    layer: Any,
    *,
    index: int,
    hidden: int = 2560,
    hc_count: int = 4,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> None:
    """Admit only the exact hyper geometry consumed by the fused store."""

    label = f"qwen4 M4 residual tail layer {index}"
    connection = getattr(layer, "mlp_hyper_connection", None)
    if (
        connection is None
        or int(getattr(connection, "hc_count", -1)) != hc_count
        or int(getattr(connection, "hidden_size", -1)) != hidden
    ):
        raise ValueError(f"{label} requires exactly four hyper streams")
    inject_projection = getattr(connection, "block_inject_weight", None)
    inject_weight = getattr(inject_projection, "weight", None)
    if (
        inject_weight is None
        or tuple(inject_weight.shape) != (hc_count, hc_count * hidden)
        or inject_weight.dtype != act_dtype
    ):
        dtype_name = "BF16" if act_dtype == mx.bfloat16 else str(act_dtype)
        raise ValueError(f"{label} requires {dtype_name} inject ownership")


def bind_qwen4_m4_residual_tail(layer: Any, *, index: int):
    """Validate and bind the optional M4 residual tail at construction."""

    _validate_input_contract(layer, index=index)
    _validate_residual_tail_contract(layer, index=index)
    _validate_block_contract(layer.mlp, index=index)
    return bind_residual_tail()


def _build_install_plans(
    layers,
    *,
    stage3,
    routed_down_reduce,
    routed_down_residual_tail_enabled: bool,
    num_experts: int = 512,
    hidden: int = 2560,
    top_k: int = 10,
    intermediate: int = 640,
    hc_count: int = 4,
    act_dtype: mx.Dtype = mx.bfloat16,
):
    is_default_geometry = (
        num_experts == 512
        and hidden == 2560
        and top_k == 10
        and intermediate == 640
        and hc_count == 4
        and act_dtype == mx.bfloat16
    )
    plans = []
    for index, layer in enumerate(layers):
        block = layer.mlp
        if routed_down_residual_tail_enabled:
            _validate_layer_owner(layer, index=index)
        if is_default_geometry:
            _validate_input_contract(layer, index=index)
            _validate_block_contract(block, index=index)
            if routed_down_residual_tail_enabled:
                _validate_residual_tail_contract(layer, index=index)
        else:
            _validate_input_contract(
                layer,
                index=index,
                hidden=hidden,
                hc_count=hc_count,
                act_dtype=act_dtype,
            )
            _validate_block_contract(
                block,
                index=index,
                num_experts=num_experts,
                hidden=hidden,
                top_k=top_k,
                intermediate=intermediate,
                act_dtype=act_dtype,
            )
            if routed_down_residual_tail_enabled:
                _validate_residual_tail_contract(
                    layer,
                    index=index,
                    hidden=hidden,
                    hc_count=hc_count,
                    act_dtype=act_dtype,
                )
        plans.append((layer, block, stage3, routed_down_reduce))
    return tuple(plans)


def _normalize_rows_set(rows_set: tuple[int, ...]) -> tuple[int, ...]:
    normalized: list[int] = []
    seen: set[int] = set()
    for raw in rows_set:
        value = _exact_int(raw)
        if value is None or value <= 0:
            raise ValueError(
                f"qwen4 M4 stage3 rows_set entries must be positive ints, got {raw!r}"
            )
        if value in seen:
            raise ValueError(
                f"qwen4 M4 stage3 rows_set contains duplicate width {value}"
            )
        seen.add(value)
        normalized.append(value)
    if not normalized:
        raise ValueError("qwen4 M4 stage3 rows_set must be non-empty")
    return tuple(normalized)


def _infer_stage3_geometry(
    text: Any,
    layers: tuple[Any, ...],
) -> tuple[int, int, int, int, int, int, mx.Dtype]:
    num_layers = len(layers)
    if num_layers <= 0:
        raise ValueError("qwen4 M4 stage3 requires at least one decoder layer")
    first_layer = layers[0]
    first_block = first_layer.mlp
    args = getattr(text, "args", None)
    if args is not None:
        hidden = int(args.hidden_size)
        num_experts = int(args.num_experts)
        top_k = int(args.num_experts_per_tok)
        intermediate = int(args.moe_intermediate_size)
        shared_intermediate = int(
            getattr(args, "shared_expert_intermediate_size", intermediate)
        )
        hc_count = int(args.hc_count)
    else:
        conn = getattr(first_layer, "mlp_hyper_connection", None)
        hc_count = int(getattr(conn, "hc_count", 4))
        hidden = int(getattr(conn, "hidden_size", 2560))
        num_experts = int(getattr(first_block, "num_experts", 512))
        top_k = int(getattr(first_block, "top_k", 10))
        shared_down = getattr(
            getattr(first_block, "shared_expert", None), "down_proj", None
        )
        intermediate = (
            int(shared_down.weight.shape[1]) * 4
            if shared_down is not None and hasattr(shared_down, "weight")
            else 640
        )
        shared_intermediate = intermediate

    if num_experts <= 0 or num_experts % 128 != 0:
        raise ValueError(
            f"qwen4 M4 stage3 unsupported num_experts={num_experts} "
            "(must be a positive multiple of 128)"
        )
    if top_k not in (8, 10):
        raise ValueError(
            f"qwen4 M4 stage3 unsupported top_k={top_k} (want 8 or 10)"
        )
    if hidden <= 0 or hidden % 512 != 0:
        raise ValueError(
            f"qwen4 M4 stage3 unsupported hidden_size={hidden} "
            "(must be a positive multiple of 512)"
        )
    if intermediate <= 0 or intermediate % 64 != 0:
        raise ValueError(
            f"qwen4 M4 stage3 unsupported moe_intermediate_size={intermediate} "
            "(must be a positive multiple of 64)"
        )
    if shared_intermediate != intermediate:
        raise ValueError(
            "qwen4 M4 stage3 requires shared_expert_intermediate_size == "
            f"moe_intermediate_size ({shared_intermediate} != {intermediate})"
        )
    if hc_count != 4:
        raise ValueError(
            f"qwen4 M4 stage3 requires hc_count=4, got {hc_count}"
        )

    norm = getattr(
        getattr(first_layer, "mlp_hyper_connection", None), "hc_norm", None
    )
    weight = getattr(norm, "weight", None)
    if weight is None:
        raise ValueError(
            "qwen4 M4 stage3 layer 0 requires BF16 or FP16 hidden input ownership"
        )
    act_dtype = weight.dtype
    if act_dtype not in (mx.bfloat16, mx.float16):
        raise ValueError(
            f"qwen4 M4 stage3 layer 0 unsupported activation dtype {act_dtype} "
            "(want bfloat16 or float16)"
        )
    return (
        num_layers,
        hidden,
        num_experts,
        top_k,
        intermediate,
        hc_count,
        act_dtype,
    )


def _build_row_dispatchers(
    bound_by_rows: dict[int, tuple[Any, Any, Any, Any]],
    *,
    routed_down_reduce_enabled: bool,
    routed_down_residual_tail_enabled: bool,
    routed_glu_enabled: bool,
    top_k: int,
    intermediate: int,
    hidden: int,
    act_dtype: mx.Dtype,
) -> MappingProxyType[int, Callable[..., mx.array]]:
    dispatch: dict[int, Callable[..., mx.array]] = {}
    for rows, (stage3_r, rd_r, glu_r, route_r) in bound_by_rows.items():
        if routed_glu_enabled:

            def _glu_dispatch(
                layer: DecoderLayer,
                hidden_in: mx.array,
                *,
                input_ids: mx.array,
                ssm_mask: mx.array,
                cache: Any,
                _rows: int = rows,
                _glu: Any = glu_r,
                _rd: Any = rd_r,
                _route: Any = route_r,
            ) -> mx.array:
                return _m4_paired_routed_glu_residual_tail_layer_forward(
                    layer,
                    hidden_in,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    routed_glu=_glu,
                    routed_down_residual_tail=_rd,
                    route=_route,
                    use_explicit_route=True,
                    rows=_rows,
                    top_k=top_k,
                    hidden_size=hidden,
                    act_dtype=act_dtype,
                )

            dispatch[rows] = _glu_dispatch
        elif routed_down_residual_tail_enabled:

            def _res_dispatch(
                layer: DecoderLayer,
                hidden_in: mx.array,
                *,
                input_ids: mx.array,
                ssm_mask: mx.array,
                cache: Any,
                _rows: int = rows,
                _rd: Any = rd_r,
            ) -> mx.array:
                return _m4_routed_down_residual_tail_layer_forward(
                    layer,
                    hidden_in,
                    input_ids=input_ids,
                    ssm_mask=ssm_mask,
                    cache=cache,
                    routed_down_residual_tail=_rd,
                    rows=_rows,
                    top_k=top_k,
                    k_inter=intermediate,
                    hidden_size=hidden,
                    act_dtype=act_dtype,
                )

            dispatch[rows] = _res_dispatch
        elif routed_down_reduce_enabled:

            def _rd_dispatch(
                block: SparseMoeBlock,
                x: mx.array,
                _rows: int = rows,
                _rd: Any = rd_r,
            ) -> mx.array:
                return _m4_routed_down_reduce_forward(
                    block,
                    x,
                    _rd,
                    rows=_rows,
                    top_k=top_k,
                    k_inter=intermediate,
                    hidden=hidden,
                    act_dtype=act_dtype,
                )

            dispatch[rows] = _rd_dispatch
        else:

            def _s3_dispatch(
                block: SparseMoeBlock,
                x: mx.array,
                _rows: int = rows,
                _s3: Any = stage3_r,
            ) -> mx.array:
                return _m4_forward(
                    block,
                    x,
                    _s3,
                    rows=_rows,
                    top_k=top_k,
                    hidden=hidden,
                    act_dtype=act_dtype,
                )

            dispatch[rows] = _s3_dispatch
    return MappingProxyType(dispatch)


def _installation_report(
    *,
    layer_count: int,
    max_delta: float,
    routed_down_reduce_enabled: bool,
    routed_down_residual_tail_enabled: bool,
    routed_glu_enabled: bool = False,
    route_kernel_enabled: bool = False,
    route_kernel_vec_lanes: int | None = None,
    rows_set: tuple[int, ...] = (4,),
    hidden_size: int = 2560,
    num_experts: int = 512,
    top_k: int = 10,
    intermediate_size: int = 640,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> dict[str, Any]:
    primary_rows = 4 if 4 in rows_set else rows_set[-1]
    return {
        "installed": True,
        "layers": layer_count,
        "rows": primary_rows,
        "rows_set": tuple(rows_set),
        "hidden_size": hidden_size,
        "num_experts": num_experts,
        "top_k": top_k,
        "intermediate_size": intermediate_size,
        "dtype": str(act_dtype),
        "max_abs_diff": max_delta,
        "boundary": (
            "paired_routed_q4g32_glu_reduce_shared_add_mlp_residual"
            if routed_glu_enabled
            else "routed_q4g32_reduce_shared_add_mlp_residual"
            if routed_down_residual_tail_enabled
            else "stock_qmm_combine_tail"
        ),
        "reference_boundary": (
            "retained_m4_routed_down_then_stock_residual"
            if routed_down_residual_tail_enabled
            else "stock_sparse_moe_block"
        ),
        "routed": "stock_q4/g32",
        "shared": "stock_q8/g64",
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
    by_rows: MappingProxyType[int, Callable[..., mx.array]] | None = None,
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
            if by_rows is not None:
                layer._mtplx_stage3_by_rows = by_rows
            layer.__class__ = _M4PairedRoutedGluResidualTailDecoderLayer
        elif routed_down_residual_tail_enabled:
            layer._mtplx_m4_routed_down_residual_tail = routed_down_reduce
            if by_rows is not None:
                layer._mtplx_stage3_by_rows = by_rows
            layer.__class__ = _M4RoutedDownResidualTailDecoderLayer
        elif routed_down_reduce_enabled:
            block._mtplx_m4_routed_down_reduce = routed_down_reduce
            if by_rows is not None:
                block._mtplx_stage3_by_rows = by_rows
            block.__class__ = _M4RoutedDownReduceSparseMoeBlock
        else:
            if by_rows is not None:
                block._mtplx_stage3_by_rows = by_rows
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
    rows_set: tuple[int, ...] = (4,),
) -> dict[str, Any]:
    """Validate every owner, self-check the kernel, then install fused MoE paths."""

    normalized_rows = _normalize_rows_set(rows_set)
    text = _text_model(runtime)
    layers = tuple(text.model.layers)
    (
        num_layers,
        hidden,
        num_experts,
        top_k,
        intermediate,
        hc_count,
        act_dtype,
    ) = _infer_stage3_geometry(text, layers)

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
        num_experts=num_experts,
        hidden=hidden,
        top_k=top_k,
        intermediate=intermediate,
        hc_count=hc_count,
        act_dtype=act_dtype,
    )
    if route_kernel_enabled:
        # Construction-bound: every pack the two kernels hardcode is checked
        # before anything is bound, with the offending field named. Runs after
        # _build_install_plans so an owner-type problem reports as one.
        for index, (_, block, _, _) in enumerate(validated_plans):
            _route_kernel.check_contract(
                block,
                index=index,
                hidden=hidden,
                num_experts=num_experts,
                top_k=top_k,
                dtype=act_dtype,
            )

    bound_by_rows: dict[int, tuple[Any, Any, Any, Any]] = {}
    for r in normalized_rows:
        if (r, hidden, top_k, act_dtype) == (4, 2560, 10, mx.bfloat16):
            stage3 = bind()
        else:
            stage3 = bind(
                rows=r,
                hidden=hidden,
                top_k=top_k,
                dtype=act_dtype,
            )
        routed_down_reduce = (
            bind_residual_tail(
                rows=r,
                top_k=top_k,
                k_inter=intermediate,
                hidden=hidden,
                hc=hc_count,
                dtype=act_dtype,
            )
            if routed_down_residual_tail_enabled
            else bind_routed_down_reduce(
                rows=r,
                top_k=top_k,
                k_inter=intermediate,
                hidden=hidden,
                dtype=act_dtype,
            )
            if routed_down_reduce_enabled
            else None
        )
        routed_glu = (
            bind_routed_glu(
                rows=r,
                top_k=top_k,
                hidden=hidden,
                intermediate=intermediate,
                dtype=act_dtype,
            )
            if routed_glu_enabled
            else None
        )
        route = (
            _route_kernel.bind(
                vec_lanes=route_kernel_vec_lanes,
                rows=r,
                hidden=hidden,
                num_experts=num_experts,
                top_k=top_k,
                dtype=act_dtype,
            )
            if route_kernel_enabled
            else None
        )
        bound_by_rows[r] = (stage3, routed_down_reduce, routed_glu, route)

    max_delta = 0.0
    for r in normalized_rows:
        stage3_r, rd_r, glu_r, route_r = bound_by_rows[r]
        sample = mx.sin(mx.arange(r * hidden, dtype=mx.float32) * 0.0009765625)
        sample = sample.reshape(1, r, hidden).astype(act_dtype)
        hyper = (
            mx.sin(
                mx.arange(r * hc_count * hidden, dtype=mx.float32) * 0.000244140625
            )
            .reshape(1, r, hc_count * hidden)
            .astype(act_dtype)
            if routed_down_residual_tail_enabled
            else None
        )
        inject = (
            mx.cos(mx.arange(r * hc_count, dtype=mx.float32) * 0.0625)
            .reshape(1, r, hc_count)
            .astype(act_dtype)
            if routed_down_residual_tail_enabled
            else None
        )
        for index, (_layer, block, _, _) in enumerate(validated_plans):
            if route_r is not None:
                # The route head decides WHICH experts run. A near-tie that flips
                # is not a rounding-class difference, so this gate compares all
                # three emitted tensors bit for bit, no tolerance, no fallback.
                _route_kernel.check_input(
                    sample.reshape(r, hidden),
                    rows=r,
                    hidden=hidden,
                    dtype=act_dtype,
                )
                reference_route = _route_kernel.stock_route(
                    block,
                    sample,
                    rows=r,
                    top_k=top_k,
                    dtype=act_dtype,
                )
                candidate_route = route_r(
                    sample.reshape(r, hidden),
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
                        raise ValueError(
                            f"{QWEN4_ROUTE_KERNEL_ENV} layer {index} (rows={r}): "
                            f"{name} is not bit-exact with the stock routing scaffold"
                        )
            stock = None if routed_down_residual_tail_enabled else block(sample)
            reference = _m4_forward(
                block,
                sample,
                stage3_r,
                rows=r,
                top_k=top_k,
                hidden=hidden,
                act_dtype=act_dtype,
            )
            if routed_down_residual_tail_enabled:
                candidate = (
                    _m4_paired_routed_glu_residual_tail_forward(
                        block,
                        sample,
                        glu_r,
                        rd_r,
                        hyper,
                        inject,
                        route=route_r,
                        rows=r,
                        top_k=top_k,
                        hidden=hidden,
                        act_dtype=act_dtype,
                    )
                    if routed_glu_enabled
                    else _m4_routed_down_residual_tail_forward(
                        block,
                        sample,
                        rd_r,
                        hyper,
                        inject,
                        rows=r,
                        top_k=top_k,
                        k_inter=intermediate,
                        hidden=hidden,
                        act_dtype=act_dtype,
                    )
                )
                reference = hyper + (
                    reference[..., None, :] * inject[..., :, None]
                ).reshape(*hyper.shape)
            elif routed_down_reduce_enabled:
                candidate = _m4_routed_down_reduce_forward(
                    block,
                    sample,
                    rd_r,
                    rows=r,
                    top_k=top_k,
                    k_inter=intermediate,
                    hidden=hidden,
                    act_dtype=act_dtype,
                )
            else:
                candidate = reference
            if routed_down_reduce_enabled:
                exact = _same_bits(reference, candidate)
                mx.eval(exact)
                if not bool(exact.item()):
                    raise ValueError(
                        f"qwen4 M4 stage3 layer {index} (rows={r}) routed-down "
                        "reduction self-check failed"
                    )
            comparison = (
                reference if routed_down_residual_tail_enabled else stock
            )
            delta = mx.max(
                mx.abs(
                    comparison.astype(mx.float32) - candidate.astype(mx.float32)
                )
            )
            finite = mx.all(mx.isfinite(candidate))
            mx.eval(delta, finite)
            observed = float(delta.item())
            if not bool(finite.item()) or observed > 0.001953125:
                raise ValueError(
                    f"qwen4 M4 stage3 layer {index} (rows={r}) self-check failed: "
                    f"dmax={observed}"
                )
            max_delta = max(max_delta, observed)

    primary_rows = 4 if 4 in bound_by_rows else normalized_rows[-1]
    primary_stage3, primary_rd, primary_glu, primary_route = bound_by_rows[
        primary_rows
    ]
    plans = tuple(
        (layer, block, primary_stage3, primary_rd)
        for layer, block, _, _ in validated_plans
    )
    by_rows = _build_row_dispatchers(
        bound_by_rows,
        routed_down_reduce_enabled=routed_down_reduce_enabled,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
        routed_glu_enabled=routed_glu_enabled,
        top_k=top_k,
        intermediate=intermediate,
        hidden=hidden,
        act_dtype=act_dtype,
    )

    _install_validated_plans(
        plans,
        routed_down_reduce_enabled=routed_down_reduce_enabled,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
        routed_glu_enabled=routed_glu_enabled,
        routed_glu=primary_glu,
        route=primary_route,
        by_rows=by_rows,
    )
    report = _installation_report(
        layer_count=num_layers,
        max_delta=max_delta,
        routed_down_reduce_enabled=routed_down_reduce_enabled,
        routed_down_residual_tail_enabled=routed_down_residual_tail_enabled,
        routed_glu_enabled=routed_glu_enabled,
        route_kernel_enabled=route_kernel_enabled,
        route_kernel_vec_lanes=route_kernel_vec_lanes,
        rows_set=normalized_rows,
        hidden_size=hidden,
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=intermediate,
        act_dtype=act_dtype,
    )
    runtime.qwen4_m4_stage3_report = report
    return report


__all__ = [
    "QWEN4_ROUTE_KERNEL_ENV",
    "QWEN4_ROUTE_KERNEL_VEC_LANES_ENV",
    "install_qwen4_m4_stage3",
    "is_qwen4_m4_stage3_config",
    "qwen4_m4_routed_down_reduce_enabled",
    "qwen4_m4_routed_down_residual_tail_enabled",
    "qwen4_m4_routed_glu_enabled",
    "qwen4_m4_stage3_enabled",
    "qwen4_m4_stage3_flags",
    "qwen4_route_kernel_enabled",
    "qwen4_route_kernel_vec_lanes",
    "reset_qwen4_route_kernel_cache",
]
