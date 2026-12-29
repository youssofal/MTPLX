"""Native MLX reference and fast-path model for Mistral 5 Nano (NemoChonk).

Architecture contract (pinned to official 72-sublayer hybrid specification):
- Hybrid pattern ``M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-``
  folding 72 sublayers into 40 logical decoder blocks:
  * 32 Gated DeltaProduct (GDP) linear-attention mixers (24 QK/V heads, qk=128,
    v=64, causal depthwise conv1d k=4 + SiLU, single softplus decay per token,
    3 ordered Householder updates S <- S + beta * (v - S k) k^T, scaled q read
    after update 3, Mamba2-order output gate then grouped RMSNorm, detached
    ``mx.contiguous`` conv state OOM guard, and O(1) rollback snapshots).
  * 8 Dynamic Sparse Attention (DSA) MQA mixers (16:1 heads, d=256, pure NoPE,
    topk=2048, 4-head d=128 Lightning indexer with Q-input and K LayerNorms,
    FP8 E4M3fn UE8M0 KV + indexer cache = 5,280 B/tok across 8 trunk layers).
  * 28 Shortcut Latent MoE blocks (exact order: float32 router over 512 experts
    with top-10 normalized sigmoid + load-balancing bias scaled by 3.16,
    parallel latent down projection 3072->768, MXFP4 routed experts 768->4096->768
    with tanh-clamped squared ReLU at 16.0, weighted sum, learned latent RMSNorm
    AFTER aggregation, up projection 768->3072; shared expert reads post-attn
    normalized state separately).
  * 4 dense clamped-ReLU^2 FFNs (3072->12288->3072).
  * 3-stream wide residual topology (independent sigmoid read, learned bounded
    retention 1 - max_forget * sigmoid(-retention_logit), gated write
    2 * sigmoid(write_logit)).
  * 1-layer sequential MoE+DSA MTP head (depth=3, megatron norm_e / norm_h
    input projection, shared target embeddings and lm_head).
- Clean integration seam for Metal kernels (``NemoChonkKernelHooks`` /
  ``mtplx.kernels.nemochonk_kernels``), online ``H32_in`` Hadamard input rotation
  (via ``mtplx.quant_hadamard`` on matched linear boundaries only), immediate
  per-expert load tensor release, chunked prefill scope cleanup, opt-in S-Mode
  dense-trunk / Q8 output hooks, and Class B lossless draft-only shortlist head.
"""

from __future__ import annotations

import contextlib
import contextvars
import gc
import importlib
import logging
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.base import BaseModelArgs

from mtplx import moe_sorted_gather
from mtplx.attention_context import current_attention_phase
from mtplx.batching.layer_slices import current_slices
from mtplx.compile_state import in_compiled_step_body
from mtplx.kernels import nemochonk_draft_vocab, nemochonk_trunk
from mtplx.quant_hadamard import (
    HadamardRotatedQuantizedLinear,
    fwht32_pair,
    fwht_block,
    has_active_hadamard_modules,
    install_hadamard_wrappers,
    inverse_sign_mode,
)

_LOGGER = logging.getLogger(__name__)

MODEL_TYPE = "nemochonk"
SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    {"nemochonk", "nemochonk_nano", "mistral_large5", "mistral5"}
)

NEMOCHONK_HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

# Native Mistral 5 Nano sampling defaults (top_k=0 disabled; never None).
NEMOCHONK_NATIVE_SAMPLING_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "top_k": 0,
}

_FP8_E4M3_MAX = 448.0
_DEFAULT_INDEXER_AMAX_FLOOR = 1e-10
_SUBLAYER_WEIGHT_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_WEIGHT_RE = re.compile(
    r"^(layers\.(\d+)|mtp_layers\.(\d+))\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$"
)
_CONNECTION_LOGIT_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)

_FP32_GATE_LEAVES = ("A_log", "dt_bias", "read_logit", "write_logit", "retention_logit")
_NON_LINEAR_HADAMARD_SUFFIXES = ("conv1d", "norm", "router_biases", *_FP32_GATE_LEAVES)


# ---------------------------------------------------------------------------
# Native Metal Kernel Adapter (mtplx.kernels.nemochonk_{gdp,dsa,moe,lm_head})
# ---------------------------------------------------------------------------

_N9_KERNEL_MODULES: tuple[str, ...] = (
    "mtplx.kernels.nemochonk_gdp",
    "mtplx.kernels.nemochonk_dsa",
    "mtplx.kernels.nemochonk_moe",
    "mtplx.kernels.nemochonk_lm_head",
)


@dataclass
class NemoChonkKernelHooks:
    """Direct binding table to the four real N9 pure-Metal kernel modules.

    Signatures match ``mtplx.kernels.nemochonk_{gdp,dsa,moe,lm_head}`` 1:1:

    - ``wide_residual_read_norm(x_streams, read_logit, norm_weight, *, eps=..., round_factors=True)``
    - ``wide_residual_read2_norm(x_streams, read_logit_a, read_logit_b, norm_weight_a, norm_weight_b, *, eps=..., round_factors=True)``
    - ``wide_residual_write(x_streams, update, write_logit, retention_logit, *, max_forget=...)``
    - ``gdp_fused_step(packed_proj, conv_state, s_in, conv_weight, a_log, dt_bias, norm_weight, *, n_qk_heads=..., n_v_heads=..., qk_head_dim=..., v_head_dim=..., num_householder=..., eps=..., l2_eps=..., lower_bound=..., capture_rollback=...)``
    - ``gdp_gates(decay_logits, beta_logits, a_log, dt_bias, *, num_householder=..., lower_bound=..., n_v_heads=...)`` -> linear ``(decay, beta)``
    - ``gdp_conv_silu_split(packed_qkv, conv_state, conv_weight, *, n_qk_heads=..., n_v_heads=..., qk_head_dim=..., v_head_dim=..., num_householder=..., capture_history=...)`` -> ``(q, k, v, conv_state_out, conv_history)``
    - ``gdp_householder_h3(s_in, q, k, v, decay, beta, *, l2_norm_qk=True, l2_eps=1e-6, capture_snapshots=...)`` -> ``(y_f32, s_out, state_snapshots)``
    - ``gdp_gated_norm(y_f32, gate, norm_weight, *, eps=...)`` -> ``[B, T, Hv, Dv]``
    - ``gdp_rollback_o1(state_snapshots, n_accepted, *, conv_history=..., conv_state_len=...)``
    - ``dsa_layernorm(x, weight, bias, *, eps=...)``
    - ``dsa_indexer_q_quant(q, weights, *, amax_floor=...)`` -> ``(q_fp8, weights_scaled)``
    - ``dsa_indexer_k_norm_quant(k, ln_weight, ln_bias, *, eps=..., amax_floor=...)`` -> ``[T, 132]`` uint8
    - ``dsa_kv_fp8_quant(k, v, *, amax_floor=...)`` -> ``[T, 528]`` uint8
    - ``dsa_indexer_scores(q_fp8, weights_scaled, k_idx_cache, q_positions, *, kv_len=...)``
    - ``dsa_indexer_select_topk(q_fp8, weights_scaled, k_idx_cache, q_positions, *, kv_len=..., topk=...)``
    - ``dsa_sparse_mqa_attend(q, kv_cache, q_positions, *, topk_indices=..., kv_len=..., kv_is_fp8=..., softmax_scale=...)``
    - ``moe_router_topk(router_logits, router_biases, *, top_k=..., routed_scale=..., bias_space=...)``
    - ``moe_mxfp4_latent_forward(z_latent, w1_packed, w1_scales, w2_packed, w2_scales, topk_ids, topk_weights, latent_norm_weight, *, clamp_scale=..., eps=...)`` (includes post-agg latent RMSNorm!)
    - ``lm_head_f32(x, weight)`` -> FP32 logits (2 positional inputs for dense BF16/FP16 weight)
    """

    wide_residual_read_norm: Optional[Callable[..., mx.array]] = None
    wide_residual_read2_norm: Optional[Callable[..., tuple[mx.array, mx.array]]] = None
    wide_residual_write: Optional[Callable[..., mx.array]] = None
    wide_residual_write_read_norm: Optional[
        Callable[..., tuple[mx.array, mx.array]]
    ] = None
    gdp_fused_step: Optional[Callable[..., dict[str, Optional[mx.array]]]] = None
    gdp_gates: Optional[Callable[..., tuple[mx.array, mx.array]]] = None
    gdp_conv_silu_split: Optional[
        Callable[..., tuple[mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]]
    ] = None
    gdp_householder_h3: Optional[
        Callable[..., tuple[mx.array, mx.array, Optional[mx.array]]]
    ] = None
    gdp_gated_norm: Optional[Callable[..., mx.array]] = None
    gdp_rollback_o1: Optional[Callable[..., tuple[mx.array, Optional[mx.array]]]] = None
    dsa_layernorm: Optional[Callable[..., mx.array]] = None
    dsa_indexer_q_quant: Optional[Callable[..., tuple[mx.array, mx.array]]] = None
    dsa_indexer_k_norm_quant: Optional[Callable[..., mx.array]] = None
    dsa_kv_fp8_quant: Optional[Callable[..., mx.array]] = None
    dsa_prepare_qkv: Optional[Callable[..., tuple[mx.array, mx.array, mx.array, mx.array]]] = None
    dsa_indexer_scores: Optional[Callable[..., mx.array]] = None
    dsa_indexer_select_topk: Optional[Callable[..., mx.array]] = None
    dsa_sparse_mqa_attend: Optional[Callable[..., mx.array]] = None
    moe_router_topk: Optional[Callable[..., tuple[mx.array, mx.array]]] = None
    moe_router_logits_f32: Optional[Callable[..., mx.array]] = None
    moe_mxfp4_latent_forward: Optional[Callable[..., mx.array]] = None
    moe_gpu_layout: Optional[Callable[..., mx.array]] = None
    moe_weighted_sum_rmsnorm: Optional[Callable[..., mx.array]] = None
    mxfp8_dynamic_act_round: Optional[Callable[..., mx.array]] = None
    clamped_relu2: Optional[Callable[..., mx.array]] = None
    clamped_relu2_h32: Optional[Callable[..., mx.array]] = None
    lm_head_f32: Optional[Callable[..., mx.array]] = None
    lm_head_shortlist_q24: Optional[Callable[..., tuple[mx.array, mx.array]]] = None
    lm_head_exact_rerank: Optional[Callable[..., mx.array]] = None
    requires_metal_gpu: bool = False
    missing_modules: tuple[str, ...] = ()

    def missing_core_hooks(self) -> list[str]:
        required = (
            "wide_residual_read_norm",
            "wide_residual_read2_norm",
            "wide_residual_write",
            "gdp_fused_step",
            "gdp_rollback_o1",
            "dsa_layernorm",
            "dsa_indexer_q_quant",
            "dsa_indexer_k_norm_quant",
            "dsa_kv_fp8_quant",
            "dsa_indexer_select_topk",
            "dsa_sparse_mqa_attend",
            "moe_router_topk",
            "moe_mxfp4_latent_forward",
            "lm_head_f32",
        )
        return [name for name in required if getattr(self, name) is None]


_ACTIVE_KERNEL_HOOKS: NemoChonkKernelHooks = NemoChonkKernelHooks()
_KERNEL_AUTODISCOVERY_DONE = False
_NEMOCHONK_DECLINE_COUNTERS: dict[str, int] = {}
_NEMOCHONK_REFERENCE_MODE = False
_DECLINE_WARNED_KEYS: set[str] = set()


def _gpu_metal_active() -> bool:
    return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)


def _hooks_can_run_native(hooks: NemoChonkKernelHooks) -> bool:
    if _NEMOCHONK_REFERENCE_MODE:
        return False
    if hooks.requires_metal_gpu and not _gpu_metal_active():
        return False
    return True


def _record_native_decline(key: str, detail: str) -> None:
    if _NEMOCHONK_REFERENCE_MODE:
        return
    _NEMOCHONK_DECLINE_COUNTERS[key] = _NEMOCHONK_DECLINE_COUNTERS.get(key, 0) + 1
    if key not in _DECLINE_WARNED_KEYS:
        _DECLINE_WARNED_KEYS.add(key)
        _LOGGER.warning("NemoChonk native route declined [%s]: %s", key, detail)


def nemochonk_decline_counters() -> dict[str, int]:
    """Return copy of explicit native-route decline counters."""
    return dict(_NEMOCHONK_DECLINE_COUNTERS)


def reset_nemochonk_decline_counters() -> None:
    """Clear native-route decline counters and warning latches (tests only)."""
    _NEMOCHONK_DECLINE_COUNTERS.clear()
    _DECLINE_WARNED_KEYS.clear()


@contextlib.contextmanager
def nemochonk_reference_mode(enabled: bool = True) -> Iterator[None]:
    """Explicitly run reference MLX math (for CPU/synthetic tests, suppresses fallback alarms)."""
    global _NEMOCHONK_REFERENCE_MODE
    prev = _NEMOCHONK_REFERENCE_MODE
    _NEMOCHONK_REFERENCE_MODE = bool(enabled)
    try:
        yield
    finally:
        _NEMOCHONK_REFERENCE_MODE = prev


def build_nemochonk_kernel_hooks(
    *,
    gdp_mod: Any | None = None,
    dsa_mod: Any | None = None,
    moe_mod: Any | None = None,
    lm_head_mod: Any | None = None,
    requires_metal_gpu: bool = True,
) -> NemoChonkKernelHooks:
    """Discover and bind the four real N9 kernel modules into one typed hook table."""
    missing: list[str] = []

    def _resolve(provided: Any | None, mod_name: str) -> Any | None:
        if provided is not None:
            return provided
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            missing.append(mod_name)
            return None

    m_gdp = _resolve(gdp_mod, "mtplx.kernels.nemochonk_gdp")
    m_dsa = _resolve(dsa_mod, "mtplx.kernels.nemochonk_dsa")
    m_moe = _resolve(moe_mod, "mtplx.kernels.nemochonk_moe")
    m_lm = _resolve(lm_head_mod, "mtplx.kernels.nemochonk_lm_head")

    return NemoChonkKernelHooks(
        wide_residual_read_norm=getattr(m_gdp, "wide_residual_read_norm", None),
        wide_residual_read2_norm=getattr(m_gdp, "wide_residual_read2_norm", None),
        wide_residual_write=getattr(m_gdp, "wide_residual_write", None),
        wide_residual_write_read_norm=getattr(m_gdp, "wide_residual_write_read_norm", None),
        gdp_fused_step=getattr(m_gdp, "gdp_fused_step", None),
        gdp_gates=getattr(m_gdp, "gdp_gates", None),
        gdp_conv_silu_split=getattr(m_gdp, "gdp_conv_silu_split", None),
        gdp_householder_h3=getattr(m_gdp, "gdp_householder_h3", None),
        gdp_gated_norm=getattr(m_gdp, "gdp_gated_norm", None),
        gdp_rollback_o1=getattr(m_gdp, "gdp_rollback_o1", None),
        dsa_layernorm=getattr(m_dsa, "dsa_layernorm", None),
        dsa_indexer_q_quant=getattr(m_dsa, "dsa_indexer_q_quant", None),
        dsa_indexer_k_norm_quant=getattr(m_dsa, "dsa_indexer_k_norm_quant", None),
        dsa_kv_fp8_quant=getattr(m_dsa, "dsa_kv_fp8_quant", None),
        dsa_prepare_qkv=getattr(m_dsa, "dsa_prepare_qkv", None),
        dsa_indexer_scores=getattr(m_dsa, "dsa_indexer_scores", None),
        dsa_indexer_select_topk=getattr(m_dsa, "dsa_indexer_select_topk", None),
        dsa_sparse_mqa_attend=getattr(m_dsa, "dsa_sparse_mqa_attend", None),
        moe_router_topk=getattr(m_moe, "moe_router_topk", None),
        moe_router_logits_f32=getattr(m_lm, "lm_head_f32", None),
        moe_mxfp4_latent_forward=getattr(m_moe, "moe_mxfp4_latent_forward", None),
        moe_gpu_layout=getattr(m_moe, "moe_gpu_layout", None),
        moe_weighted_sum_rmsnorm=getattr(m_moe, "moe_weighted_sum_rmsnorm", None),
        mxfp8_dynamic_act_round=getattr(m_moe, "mxfp8_dynamic_act_round", None),
        clamped_relu2=getattr(m_moe, "clamped_relu2_metal", None),
        clamped_relu2_h32=getattr(m_moe, "clamped_relu2_h32", None),
        lm_head_f32=getattr(m_lm, "lm_head_f32", None),
        lm_head_shortlist_q24=getattr(m_lm, "lm_head_shortlist_q24", None),
        lm_head_exact_rerank=getattr(m_lm, "lm_head_exact_rerank", None),
        requires_metal_gpu=bool(requires_metal_gpu),
        missing_modules=tuple(missing),
    )


def install_nemochonk_kernels(hooks: NemoChonkKernelHooks | None) -> NemoChonkKernelHooks:
    """Install an explicit N9 kernel hook table, or reset to empty reference hooks."""
    global _ACTIVE_KERNEL_HOOKS, _KERNEL_AUTODISCOVERY_DONE
    _ACTIVE_KERNEL_HOOKS = NemoChonkKernelHooks() if hooks is None else hooks
    _KERNEL_AUTODISCOVERY_DONE = True
    return _ACTIVE_KERNEL_HOOKS


def reset_nemochonk_kernel_discovery() -> None:
    """Force the next ``get_nemochonk_kernels()`` call to re-probe N9 modules."""
    global _ACTIVE_KERNEL_HOOKS, _KERNEL_AUTODISCOVERY_DONE
    _ACTIVE_KERNEL_HOOKS = NemoChonkKernelHooks()
    _KERNEL_AUTODISCOVERY_DONE = False


def get_nemochonk_kernels() -> NemoChonkKernelHooks:
    """Return active N9 kernel hooks, auto-discovering the four real N9 modules once."""
    global _ACTIVE_KERNEL_HOOKS, _KERNEL_AUTODISCOVERY_DONE
    if not _KERNEL_AUTODISCOVERY_DONE:
        _KERNEL_AUTODISCOVERY_DONE = True
        loaded = build_nemochonk_kernel_hooks(requires_metal_gpu=True)
        _ACTIVE_KERNEL_HOOKS = loaded
        if loaded.missing_modules:
            _record_native_decline(
                "missing_n9_kernel_modules",
                f"Missing N9 Metal kernel modules: {', '.join(loaded.missing_modules)}",
            )
    return _ACTIVE_KERNEL_HOOKS


def nemochonk_native_route_status(args: Optional["ModelArgs"] = None) -> dict[str, Any]:
    """Inspect native Metal route readiness before admitting a serving request."""
    hooks = get_nemochonk_kernels()
    missing_hooks = hooks.missing_core_hooks()
    gpu_ok = _gpu_metal_active()
    geo_issues: list[str] = []
    if args is not None:
        if args.num_attention_heads != 16 or args.num_key_value_heads != 1 or args.head_dim != 256:
            geo_issues.append(
                f"DSA MQA geometry ({args.num_attention_heads}:{args.num_key_value_heads} d={args.head_dim}) != native 16:1 d=256"
            )
        if args.dsa_index_n_heads != 4 or args.dsa_index_head_dim != 128:
            geo_issues.append(
                f"DSA indexer geometry (H={args.dsa_index_n_heads} d={args.dsa_index_head_dim}) != native H=4 d=128"
            )
        if args.gdp_qk_head_dim > 256:
            geo_issues.append(f"GDP qk_head_dim={args.gdp_qk_head_dim} > native register cap 256")
    ready = (
        not hooks.missing_modules
        and not missing_hooks
        and (gpu_ok or not hooks.requires_metal_gpu)
        and not geo_issues
    )
    return {
        "native_ready": ready,
        "gpu_available": gpu_ok,
        "missing_modules": list(hooks.missing_modules),
        "missing_hooks": missing_hooks,
        "geometry_issues": geo_issues,
        "decline_counters": nemochonk_decline_counters(),
    }


def require_nemochonk_native_route(args: Optional["ModelArgs"] = None) -> NemoChonkKernelHooks:
    """Fail loudly before admission if any required N9 native Metal route is missing."""
    status = nemochonk_native_route_status(args)
    if not status["native_ready"]:
        reasons: list[str] = []
        if status["missing_modules"]:
            reasons.append("missing_modules=" + ",".join(status["missing_modules"]))
        if status["missing_hooks"]:
            reasons.append("missing_hooks=" + ",".join(status["missing_hooks"]))
        if not status["gpu_available"]:
            reasons.append("metal_gpu_inactive")
        if status["geometry_issues"]:
            reasons.extend(status["geometry_issues"])
        detail = "; ".join(reasons)
        _record_native_decline("admission_native_route_missing", detail)
        raise RuntimeError(f"NemoChonk native Metal route unavailable before admission: {detail}")
    return get_nemochonk_kernels()


# ---------------------------------------------------------------------------
# Configuration and Hybrid Layer Pattern
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NemoChonkBlockSpec:
    """Architecture specification of one logical decoder block (40 in Nano)."""

    block_idx: int
    mixer_sublayer_idx: int
    ffn_sublayer_idx: Optional[int]
    mixer_type: Literal["gdp", "dsa"]
    ffn_type: Literal["none", "dense", "moe"]
    has_indexer: bool
    is_shortcut_moe: bool


def parse_hybrid_layer_pattern(
    pattern: str,
    *,
    dsa_sharing: Optional[str | Sequence[str]] = None,
    shortcut_moe_pos1: bool = True,
) -> tuple[list[NemoChonkBlockSpec], list[int]]:
    """Fold a sublayer pattern string into logical decoder blocks and sublayer map.

    Sublayer symbols:
    - ``M``: Gated DeltaProduct (GDP) linear attention mixer
    - ``*``: Dynamic Sparse Attention (DSA) MQA mixer
    - ``-``: Dense clamped-ReLU^2 FFN attached to the preceding mixer
    - ``E``: Latent MoE attached to the preceding mixer
    """
    if not pattern:
        raise ValueError("hybrid_layer_pattern must be non-empty")

    sharing_tokens: Optional[list[str]] = None
    if isinstance(dsa_sharing, str) and dsa_sharing.strip():
        sharing_tokens = [tok.strip().lower() for tok in dsa_sharing.split(",")]
    elif isinstance(dsa_sharing, Sequence) and not isinstance(dsa_sharing, (str, bytes)):
        sharing_tokens = [str(tok).strip().lower() for tok in dsa_sharing]

    blocks: list[dict[str, Any]] = []
    sublayer_to_block: list[int] = []
    for sub_idx, sym in enumerate(pattern):
        if sym in ("M", "*"):
            block_idx = len(blocks)
            blocks.append(
                {
                    "block_idx": block_idx,
                    "mixer_sublayer_idx": sub_idx,
                    "ffn_sublayer_idx": None,
                    "mixer_type": "gdp" if sym == "M" else "dsa",
                    "ffn_type": "none",
                }
            )
            sublayer_to_block.append(block_idx)
        elif sym in ("-", "E"):
            if not blocks or blocks[-1]["ffn_type"] != "none":
                raise ValueError(
                    f"Unexpected FFN symbol {sym!r} at sublayer {sub_idx} of "
                    f"hybrid_layer_pattern={pattern!r}"
                )
            blocks[-1]["ffn_type"] = "dense" if sym == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sub_idx
            sublayer_to_block.append(blocks[-1]["block_idx"])
        else:
            raise ValueError(
                f"Unknown hybrid_layer_pattern symbol {sym!r} at index {sub_idx}"
            )

    specs: list[NemoChonkBlockSpec] = []
    for entry in blocks:
        b_idx = int(entry["block_idx"])
        m_sub = int(entry["mixer_sublayer_idx"])
        mixer = entry["mixer_type"]
        ffn = entry["ffn_type"]
        if mixer != "dsa":
            has_indexer = False
        elif sharing_tokens is None:
            has_indexer = True
        elif len(sharing_tokens) == len(pattern):
            has_indexer = sharing_tokens[m_sub] == "full"
        elif len(sharing_tokens) == len(blocks):
            has_indexer = sharing_tokens[b_idx] == "full"
        else:
            has_indexer = True
        specs.append(
            NemoChonkBlockSpec(
                block_idx=b_idx,
                mixer_sublayer_idx=m_sub,
                ffn_sublayer_idx=entry["ffn_sublayer_idx"],
                mixer_type=mixer,
                ffn_type=ffn,
                has_indexer=has_indexer,
                is_shortcut_moe=(ffn == "moe" and bool(shortcut_moe_pos1)),
            )
        )
    return specs, sublayer_to_block


@dataclass
class NemoChonkSModeConfig:
    """Strictly opt-in S-Mode quantization hooks (all OFF by default for lossless)."""

    dense_trunk_quant: Literal["none", "q4", "nvfp4", "mxfp4", "q8"] = "none"
    dense_trunk_group_size: int = 64
    output_weight_q8: bool = False
    output_weight_group_size: int = 64
    mtp_fp8_kv: bool = False
    verify_affine_head: bool = False


@dataclass
class ModelArgs(BaseModelArgs):
    """Configuration for Mistral 5 Nano (NemoChonk) accepting params.json or config.json."""

    model_type: str = MODEL_TYPE
    hidden_size: int = 3072
    num_sublayers: int = 72
    intermediate_size: int = 12288
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    vocab_size: int = 262144
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    unemb_logits_in_fp32: bool = True
    squared_relu_tanh_clamp_scale: float = 16.0
    hybrid_layer_pattern: str = NEMOCHONK_HYBRID_PATTERN

    # Wide residual topology
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1

    # GDP linear attention
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3
    gdp_decay_lower_bound: Optional[float] = None

    # DSA sparse MQA + Lightning indexer
    dsa_topk: int = 2048
    dsa_index_n_heads: int = 4
    dsa_index_head_dim: int = 128
    dsa_norm_eps: float = 1e-6
    dsa_fp8_indexer: bool = True
    dsa_fp8_kv_cache: bool = True
    dsa_sharing: Optional[str] = None

    # Shortcut Latent MoE
    moe_num_experts: int = 512
    moe_num_experts_per_tok: int = 10
    moe_routed_scale: float = 3.16
    moe_expert_hidden_dim: int = 4096
    moe_num_shared_experts: int = 1
    moe_latent_dim: int = 768
    moe_latent_rms_norm: bool = True
    moe_shortcut_pos1: bool = True
    moe_experts_format: str = "mxfp4"  # "mxfp4" | "dense" | "affine"
    moe_use_load_balancing_bias: bool = True
    moe_router_bias_space: Literal["score", "logit"] = "score"

    # Built-in 1L sequential MTP head (depth=3)
    mtp_num_layers: int = 1
    mtp_depth: int = 3
    mtp_norm_strategy: str = "megatron"
    mtp_is_moe: bool = True
    mtp_shortcut_moe: bool = True
    mtp_dsa_topk: int = 2048
    mtp_dsa_index_n_heads: int = 4
    mtp_dsa_index_head_dim: int = 128
    mtp_dsa_norm_eps: float = 1e-6
    mtp_dsa_fp8_indexer: bool = True
    mtp_dsa_fp8_kv_cache: bool = False

    # Vision metadata (handled out-of-band by mtplx.vision.pixtral)
    vision_config: Optional[dict[str, Any]] = None
    # Online H32_in Hadamard rotation metadata (consumed via mtplx.quant_hadamard)
    hadamard: Optional[dict[str, Any]] = None
    # Optional quantization metadata for converted packs (including OCP MXFP8 params.json block)
    quantization: Optional[dict[str, Any]] = None
    # Per-weight precision map emitted by N10 forge (keyed by raw checkpoint weight name)
    mtplx_nemochonk_precision: Optional[dict[str, dict[str, Any]]] = None
    # Precision sibling ("bf16" | "fp16") emitted by N10 forge
    mtplx_precision_variant: Optional[str] = None
    # Prefill chunking default for memory hygiene
    prefill_chunk_size: int = 1024

    def __post_init__(self) -> None:
        self._block_specs, self._sublayer_to_block = parse_hybrid_layer_pattern(
            self.hybrid_layer_pattern,
            dsa_sharing=self.dsa_sharing,
            shortcut_moe_pos1=self.moe_shortcut_pos1,
        )
        if self.num_residual_streams < 1:
            raise ValueError("num_residual_streams must be >= 1")
        if self.gdp_num_householder < 1:
            raise ValueError("gdp_num_householder must be >= 1")
        if self.gdp_conv_kernel_size < 1:
            raise ValueError("gdp_conv_kernel_size must be >= 1")
        if self.moe_router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"Unsupported moe_router_bias_space={self.moe_router_bias_space!r}"
            )

    @property
    def num_hidden_layers(self) -> int:
        return len(self._block_specs)

    @property
    def block_specs(self) -> list[NemoChonkBlockSpec]:
        return list(self._block_specs)

    @property
    def sublayer_to_block(self) -> list[int]:
        return list(self._sublayer_to_block)

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "ModelArgs":
        """Parse either official Mistral ``params.json`` or MTPLX ``config.json``."""
        raw = dict(params or {})
        text = dict(raw["text_config"]) if isinstance(raw.get("text_config"), Mapping) else raw

        gdp = text.get("gdp") if isinstance(text.get("gdp"), Mapping) else {}
        gdp_decay = gdp.get("decay") if isinstance(gdp.get("decay"), Mapping) else {}
        dsa = text.get("dsa") if isinstance(text.get("dsa"), Mapping) else {}
        moe = text.get("moe") if isinstance(text.get("moe"), Mapping) else {}
        residual = text.get("residual") if isinstance(text.get("residual"), Mapping) else {}
        wide = (
            residual.get("wide_residual")
            if isinstance(residual.get("wide_residual"), Mapping)
            else {}
        )
        wide_ret = wide.get("retention") if isinstance(wide.get("retention"), Mapping) else {}
        mtp = text.get("mtp") if isinstance(text.get("mtp"), Mapping) else {}
        mtp_dsa = mtp.get("dsa") if isinstance(mtp.get("dsa"), Mapping) else {}

        vision = raw.get("vision_config") or raw.get("vision_encoder") or text.get("vision_encoder")
        hadamard = raw.get("hadamard") or text.get("hadamard")
        quantization = raw.get("quantization") or text.get("quantization")
        precision_map = (
            raw.get("mtplx_nemochonk_precision")
            or text.get("mtplx_nemochonk_precision")
        )
        precision_variant = (
            raw.get("mtplx_precision_variant")
            or text.get("mtplx_precision_variant")
        )

        pattern = str(text.get("hybrid_layer_pattern") or NEMOCHONK_HYBRID_PATTERN)
        converted = text.get("converted") if isinstance(text.get("converted"), Mapping) else {}
        experts_fmt = str(
            text.get("moe_experts_format")
            or moe.get("experts_fake_quant")
            or ("mxfp4" if converted.get("PackMxfp4RoutedExperts") else "dense")
        )

        return cls(
            model_type=str(raw.get("model_type") or text.get("model_type") or MODEL_TYPE),
            hidden_size=int(text.get("hidden_size", text.get("dim", 3072))),
            num_sublayers=int(text.get("num_sublayers", text.get("n_layers", len(pattern)))),
            intermediate_size=int(text.get("intermediate_size", text.get("hidden_dim", 12288))),
            num_attention_heads=int(text.get("num_attention_heads", text.get("n_heads", 16))),
            num_key_value_heads=int(text.get("num_key_value_heads", text.get("n_kv_heads", 1))),
            head_dim=int(text.get("head_dim", 256)),
            vocab_size=int(text.get("vocab_size", 262144)),
            rms_norm_eps=float(text.get("rms_norm_eps", text.get("norm_eps", 1e-5))),
            max_position_embeddings=int(text.get("max_position_embeddings", 1048576)),
            tie_word_embeddings=bool(
                text.get("tie_word_embeddings", text.get("tied_embeddings", False))
            ),
            unemb_logits_in_fp32=bool(text.get("unemb_logits_in_fp32", True)),
            squared_relu_tanh_clamp_scale=float(
                text.get(
                    "squared_relu_tanh_clamp_scale",
                    text.get("activation_tanh_clamp_scale", 16.0),
                )
            ),
            hybrid_layer_pattern=pattern,
            num_residual_streams=int(
                text.get("num_residual_streams", wide.get("num_residuals", 3))
            ),
            wide_residual_max_forget=float(
                text.get("wide_residual_max_forget", wide_ret.get("max_forget", 0.1))
            ),
            gdp_n_qk_heads=int(
                text.get("gdp_n_qk_heads", gdp.get("n_qk_heads", 24))
            ),
            gdp_n_v_heads=int(
                text.get("gdp_n_v_heads", gdp.get("n_v_heads", 24))
            ),
            gdp_qk_head_dim=int(
                text.get("gdp_qk_head_dim", gdp.get("qk_head_dim", 128))
            ),
            gdp_v_head_dim=int(
                text.get("gdp_v_head_dim", gdp.get("v_head_dim", 64))
            ),
            gdp_conv_kernel_size=int(
                text.get("gdp_conv_kernel_size", gdp.get("conv_kernel_size", 4))
            ),
            gdp_num_householder=int(
                text.get("gdp_num_householder", gdp.get("num_householder", 3))
            ),
            gdp_decay_lower_bound=(
                None
                if text.get("gdp_decay_lower_bound", gdp_decay.get("lower_bound")) is None
                else float(text.get("gdp_decay_lower_bound", gdp_decay.get("lower_bound")))
            ),
            dsa_topk=int(text.get("dsa_topk", dsa.get("topk", 2048))),
            dsa_index_n_heads=int(text.get("dsa_index_n_heads", dsa.get("n_heads", 4))),
            dsa_index_head_dim=int(text.get("dsa_index_head_dim", dsa.get("head_dim", 128))),
            dsa_norm_eps=float(text.get("dsa_norm_eps", dsa.get("norm_eps", 1e-6))),
            dsa_fp8_indexer=bool(text.get("dsa_fp8_indexer", dsa.get("fp8_indexer", True))),
            dsa_fp8_kv_cache=bool(text.get("dsa_fp8_kv_cache", dsa.get("fp8_kv_cache", True))),
            dsa_sharing=text.get("dsa_sharing", dsa.get("sharing")),
            moe_num_experts=int(text.get("moe_num_experts", moe.get("num_experts", 512))),
            moe_num_experts_per_tok=int(
                text.get("moe_num_experts_per_tok", moe.get("num_experts_per_tok", 10))
            ),
            moe_routed_scale=float(text.get("moe_routed_scale", moe.get("routed_scale", 3.16))),
            moe_expert_hidden_dim=int(
                text.get("moe_expert_hidden_dim", moe.get("expert_hidden_dim", 4096))
            ),
            moe_num_shared_experts=int(
                text.get("moe_num_shared_experts", moe.get("num_shared_experts", 1))
            ),
            moe_latent_dim=int(text.get("moe_latent_dim", moe.get("expert_latent_dim", 768))),
            moe_latent_rms_norm=bool(
                text.get("moe_latent_rms_norm", moe.get("expert_latent_rms_norm", True))
            ),
            moe_shortcut_pos1=bool(
                text.get("moe_shortcut_pos1", moe.get("shortcut_moe_pos1", True))
            ),
            moe_experts_format=experts_fmt,
            moe_use_load_balancing_bias=bool(
                text.get(
                    "moe_use_load_balancing_bias",
                    moe.get("use_load_balancing_bias", True),
                )
            ),
            moe_router_bias_space=str(
                text.get("moe_router_bias_space", moe.get("router_bias_space", "score"))
            ),  # type: ignore[arg-type]
            mtp_num_layers=int(text.get("mtp_num_layers", mtp.get("n_layers", 1 if mtp else 0))),
            mtp_depth=int(text.get("mtp_depth", mtp.get("depth", 3))),
            mtp_norm_strategy=str(
                text.get("mtp_norm_strategy", mtp.get("norm_strategy", "megatron"))
            ),
            mtp_is_moe=bool(text.get("mtp_is_moe", mtp.get("is_moe", True))),
            mtp_shortcut_moe=bool(text.get("mtp_shortcut_moe", mtp.get("shortcut_moe", True))),
            mtp_dsa_topk=int(text.get("mtp_dsa_topk", mtp_dsa.get("topk", 2048))),
            mtp_dsa_index_n_heads=int(
                text.get("mtp_dsa_index_n_heads", mtp_dsa.get("n_heads", 4))
            ),
            mtp_dsa_index_head_dim=int(
                text.get("mtp_dsa_index_head_dim", mtp_dsa.get("head_dim", 128))
            ),
            mtp_dsa_norm_eps=float(text.get("mtp_dsa_norm_eps", mtp_dsa.get("norm_eps", 1e-6))),
            mtp_dsa_fp8_indexer=bool(
                text.get("mtp_dsa_fp8_indexer", mtp_dsa.get("fp8_indexer", True))
            ),
            mtp_dsa_fp8_kv_cache=bool(
                text.get("mtp_dsa_fp8_kv_cache", mtp_dsa.get("fp8_kv_cache", False))
            ),
            vision_config=dict(vision) if isinstance(vision, Mapping) else None,
            hadamard=dict(hadamard) if isinstance(hadamard, Mapping) else None,
            quantization=dict(quantization) if isinstance(quantization, Mapping) else None,
            mtplx_nemochonk_precision=(
                {str(k): dict(v) for k, v in precision_map.items() if isinstance(v, Mapping)}
                if isinstance(precision_map, Mapping)
                else None
            ),
            mtplx_precision_variant=(
                str(precision_variant).strip().lower()
                if precision_variant is not None
                else None
            ),
            prefill_chunk_size=int(text.get("prefill_chunk_size", 1024)),
        )


# ---------------------------------------------------------------------------
# Numerics: Clamped ReLU^2, FP8 E4M3fn UE8M0, OCP MXFP8, Mamba2 Gated RMSNorm
# ---------------------------------------------------------------------------


def _signed_h32(layer: nn.Module) -> bool:
    return (
        isinstance(layer, HadamardRotatedQuantizedLinear)
        and layer.use_metal and layer.block_size == 32
        and layer.sign_mode == "sandwich"
        and layer.hadamard_in_signs.dtype == mx.int8
        and "bias" not in layer
    )


def _project_rotated(layer: HadamardRotatedQuantizedLinear, x: mx.array) -> mx.array:
    """The producer already rotated x. Calling the wrapper would undo it."""
    return mx.quantized_matmul(
        x, layer.weight, scales=layer.scales, biases=layer.get("biases"),
        transpose=True, group_size=layer.group_size, bits=layer.bits, mode=layer.mode,
    )


def _one_read(layer: nn.Module, x: mx.array) -> bool:
    """Whether ``layer`` multiplies ``x`` with one read of its weights, whatever the number of rows."""
    return (
        not _NEMOCHONK_REFERENCE_MODE and type(layer) is HadamardRotatedQuantizedLinear and _signed_h32(layer)
        and nemochonk_trunk.supported(
            x, layer.weight, layer.scales, layer.get("biases"), layer.group_size, layer.bits, layer.mode
        )
    )


def _trunk_linear(layer: nn.Module, x: Any, *, rotated: bool = False) -> mx.array:
    if isinstance(x, nemochonk_trunk.Bytes) or _one_read(layer, x):
        if not rotated:
            x = nemochonk_trunk.rotate(x, layer.hadamard_in_signs, layer.bits)
        return nemochonk_trunk.project(x, layer.weight, layer.scales, layer.biases, layer.bits)[0]
    return _project_rotated(layer, x) if rotated else layer(x)


def clamped_relu2(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Apply tanh-clamped squared ReLU preserving NaN and BF16 rounding point."""
    scale = float(clamp_scale)
    hooks = get_nemochonk_kernels()
    if (
        hooks.clamped_relu2 is not None
        and _hooks_can_run_native(hooks)
        and x.dtype in (mx.bfloat16, mx.float16)
    ):
        return hooks.clamped_relu2(x, clamp_scale=scale, round_clamped_io=True)
    clamped = (scale * mx.tanh(x.astype(mx.float32) * (1.0 / scale))).astype(x.dtype)
    relu = mx.where(mx.isnan(clamped), clamped, mx.maximum(clamped, 0.0))
    return relu * relu


def _u32(val: int) -> mx.array:
    return mx.array(val, dtype=mx.uint32)


def _ue8m0_pow2_scale(amax: mx.array, amax_floor: float = 0.0) -> mx.array:
    """Round ``amax / 448.0`` upward to an exact IEEE-754 power-of-two float32 scale."""
    a = mx.maximum(amax.astype(mx.float32), float(amax_floor))
    raw = a * (1.0 / _FP8_E4M3_MAX)
    bits = (raw.view(mx.uint32) + _u32(0x007FFFFF)) & _u32(0x7F800000)
    return mx.where(a <= 0.0, mx.zeros_like(raw), bits.view(mx.float32))


def quantize_fp8_e4m3_group(
    x: mx.array,
    group_size: int = 128,
    *,
    amax_floor: float = 0.0,
) -> tuple[mx.array, mx.array]:
    """Quantize last dimension into FP8 E4M3fn bytes (uint8) + per-group UE8M0 FP32 scales.

    IEEE-like E4M3fn bit layout (sign:1, exp:4 bias=7, mant:3, no Inf, max=448.0).
    Allows subnormal rounding carry to code ``0x08`` (``2^-6``), matching MLX
    ``to_fp8`` and N9's Metal encoder bit-for-bit.
    Returns ``(codes_u8 [*lead, D], scales_f32 [*lead, D // group_size])``.
    """
    dim = int(x.shape[-1])
    if dim % group_size != 0:
        raise ValueError(f"Last dim {dim} must be divisible by group_size={group_size}")
    lead = x.shape[:-1]
    n_groups = dim // group_size
    xf = x.astype(mx.float32).reshape(*lead, n_groups, group_size)
    amax = mx.max(mx.abs(xf), axis=-1, keepdims=True)
    scales = _ue8m0_pow2_scale(amax, amax_floor=amax_floor)
    inv_scales = mx.where(scales == 0.0, 0.0, 1.0 / scales)
    scaled = mx.clip(xf * inv_scales, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)

    # Encode float32 -> E4M3fn uint8 (round-to-nearest-even in 3-bit mantissa).
    sign = (scaled < 0.0).astype(mx.uint32) << _u32(7)
    abs_val = mx.abs(scaled)
    # Normal range starts at 2^-6 = 0.015625; subnormals step by 2^-9 = 1/512.
    # Rounding carry from 7.5..8.0 produces 8 (0x08 = smallest normal 2^-6).
    sub_code = mx.minimum(mx.round(abs_val * 512.0).astype(mx.uint32), _u32(8))
    f_bits = abs_val.view(mx.uint32)
    f_exp = ((f_bits >> _u32(23)) & _u32(0xFF)).astype(mx.int32) - 127
    f_mant = f_bits & _u32(0x7FFFFF)
    # Round 23-bit mantissa to 3 bits (round-to-nearest-even at bit 20).
    lsb = (f_mant >> _u32(20)) & _u32(1)
    rounded = f_mant + _u32(0x7FFFF) + lsb
    carry = (rounded >> _u32(23)) & _u32(1)
    m3 = (rounded >> _u32(20)) & _u32(0x7)
    e4 = mx.clip(f_exp + 7 + carry.astype(mx.int32), 1, 15).astype(mx.uint32)
    # Clamp E4M3fn max code 0x7E (exp=15, mant=6 => 448.0; 0x7F is NaN).
    norm_code = mx.minimum((e4 << _u32(3)) | m3, _u32(0x7E))
    is_normal = abs_val >= (1.0 / 64.0)
    code = (sign | mx.where(is_normal, norm_code, sub_code)).astype(mx.uint8)
    return code.reshape(*lead, dim), scales.reshape(*lead, n_groups)


def dequantize_fp8_e4m3_group(
    codes_u8: mx.array,
    scales_f32: mx.array,
    *,
    group_size: Optional[int] = None,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Dequantize FP8 E4M3fn uint8 codes + per-group FP32 scales back to ``dtype``."""
    dim = int(codes_u8.shape[-1])
    lead = codes_u8.shape[:-1]
    if group_size is None:
        n_groups = int(scales_f32.shape[-1])
        if n_groups <= 0 or dim % n_groups != 0:
            raise ValueError(
                f"Cannot infer FP8 group_size for dim={dim} and scales shape {scales_f32.shape}"
            )
        gs = dim // n_groups
    else:
        gs = int(group_size)
        n_groups = dim // gs
    u = codes_u8.astype(mx.uint32)
    sign = mx.where((u & _u32(0x80)) != 0, -1.0, 1.0)
    exp = ((u >> _u32(3)) & _u32(0xF)).astype(mx.int32)
    mant = (u & _u32(0x7)).astype(mx.float32)
    # Subnormal: exp == 0 -> (mant / 8) * 2^-6 = mant / 512.
    sub_val = mant * (1.0 / 512.0)
    # Normal: exp >= 1 -> (1 + mant / 8) * 2^(exp - 7).
    exp_f32 = (((mx.maximum(exp, 1) + 120).astype(mx.uint32)) << _u32(23)).view(mx.float32)
    norm_val = (1.0 + mant * 0.125) * exp_f32
    val = sign * mx.where(exp == 0, sub_val, norm_val)
    val = val.reshape(*lead, n_groups, gs) * scales_f32[..., None]
    out = val.reshape(*lead, dim)
    return out if dtype == mx.float32 else out.astype(dtype)


def mxfp8_scale_exponents(scale: mx.array) -> mx.array:
    """Convert power-of-two FP32 ``qscale_weight`` into OCP E8M0 uint8 exponents."""
    if scale.dtype == mx.uint8:
        return mx.contiguous(scale)
    s_f32 = mx.contiguous(scale.astype(mx.float32))
    bits = s_f32.view(mx.uint32)
    exp = ((bits >> _u32(23)) & _u32(0xFF)).astype(mx.uint8)
    return mx.where(s_f32 > 0.0, exp, mx.zeros_like(exp))


def quantize_weight_to_mxfp8(
    weight: mx.array,
    scale: mx.array,
) -> tuple[mx.array, mx.array]:
    """Quantize a BF16/FP16/FP32 weight + per-32 ``qscale_weight`` pair into OCP MXFP8.

    Returns ``(packed_u32 [N, K // 4], e8m0_scales_u8 [N, K // 32])`` compatible
    directly with ``mx.quantized_matmul(..., group_size=32, bits=8, mode="mxfp8")``.
    """
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(
            f"Expected 2D weight and qscale_weight, got {weight.shape} and {scale.shape}"
        )
    out_dim, in_dim = int(weight.shape[0]), int(weight.shape[1])
    s_m, s_n = int(scale.shape[0]), int(scale.shape[1])
    if out_dim % s_m != 0 or in_dim % s_n != 0:
        raise ValueError(
            f"Weight shape {weight.shape} is not divisible by qscale_weight shape {scale.shape}"
        )
    bm = out_dim // s_m
    bn = in_dim // s_n
    if weight.dtype == mx.uint8:
        e8m0 = mxfp8_scale_exponents(scale)
        return mx.contiguous(weight).view(mx.uint32), e8m0

    e8m0 = mxfp8_scale_exponents(scale)
    scale_f32 = (e8m0.astype(mx.uint32) << _u32(23)).view(mx.float32)
    safe_scale = mx.where(scale_f32 > 0.0, scale_f32, mx.array(1.0, dtype=mx.float32))
    blocks = weight.astype(mx.float32).reshape(s_m, bm, s_n, bn)
    scaled = mx.where(
        scale_f32.reshape(s_m, 1, s_n, 1) > 0.0,
        blocks / safe_scale.reshape(s_m, 1, s_n, 1),
        mx.array(0.0, dtype=mx.float32),
    ).reshape(out_dim, in_dim)
    clamped = mx.clip(scaled, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if hasattr(mx, "to_fp8"):
        fp8_u8 = mx.to_fp8(clamped)
    else:
        sign = (clamped < 0.0).astype(mx.uint32) << _u32(7)
        abs_val = mx.abs(clamped)
        sub_code = mx.minimum(mx.round(abs_val * 512.0).astype(mx.uint32), _u32(8))
        f_bits = abs_val.view(mx.uint32)
        f_exp = ((f_bits >> _u32(23)) & _u32(0xFF)).astype(mx.int32) - 127
        f_mant = f_bits & _u32(0x7FFFFF)
        lsb = (f_mant >> _u32(20)) & _u32(1)
        rounded = f_mant + _u32(0x7FFFF) + lsb
        carry = (rounded >> _u32(23)) & _u32(1)
        m3 = (rounded >> _u32(20)) & _u32(0x7)
        e4 = mx.clip(f_exp + 7 + carry.astype(mx.int32), 1, 15).astype(mx.uint32)
        norm_code = mx.minimum((e4 << _u32(3)) | m3, _u32(0x7E))
        fp8_u8 = (sign | mx.where(abs_val >= (1.0 / 64.0), norm_code, sub_code)).astype(mx.uint8)
    packed_u32 = mx.contiguous(fp8_u8).view(mx.uint32)
    return packed_u32, e8m0


def nemochonk_mxfp8_act_round_enabled() -> bool:
    """True when checkpoint-declared MXFP8 dynamic activation rounding is enabled."""
    return os.environ.get("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", "1").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }


def _mxfp8_prepare_act(
    x: mx.array, *, group_size: int, dynamic_act: bool, on_cpu: bool
) -> mx.array:
    if not dynamic_act or not nemochonk_mxfp8_act_round_enabled():
        return x.astype(mx.float32) if (on_cpu and x.dtype != mx.float32) else x
    if not on_cpu and x.dtype in (mx.bfloat16, mx.float16):
        hooks = get_nemochonk_kernels()
        if hooks.mxfp8_dynamic_act_round is not None and _hooks_can_run_native(hooks):
            return hooks.mxfp8_dynamic_act_round(x, group_size=group_size)
    matmul_dtype = mx.float32 if on_cpu else x.dtype
    q_act, s_act = quantize_fp8_e4m3_group(x, group_size=group_size)
    return dequantize_fp8_e4m3_group(
        q_act, s_act, group_size=group_size, dtype=matmul_dtype
    )


class _PackBox:
    """Private slot-only cache holder invisible to ``nn.Module.parameters()``."""

    __slots__ = ("key", "plan", "conv_key", "conv_w")

    def __init__(self) -> None:
        self.key: Any = None
        self.plan: Any = None
        self.conv_key: Any = None
        self.conv_w: Optional[mx.array] = None

    def collect_arrays(self) -> tuple[mx.array, ...]:
        out: list[mx.array] = []
        if self.conv_w is not None:
            out.append(self.conv_w)
        plan = self.plan
        if isinstance(plan, tuple):
            for item in plan:
                if isinstance(item, mx.array):
                    out.append(item)
                elif isinstance(item, tuple):
                    for sub in item:
                        if isinstance(sub, mx.array):
                            out.append(sub)
        return tuple(out)


def _linear_group_key(modules: Sequence[nn.Module]) -> tuple[Any, ...]:
    parts: list[Any] = []
    for m in modules:
        bias = m.get("bias") if isinstance(m, nn.Module) else None
        h_signs = m.get("hadamard_in_signs") if isinstance(m, nn.Module) else None
        parts.append(
            (
                id(m),
                type(m),
                id(getattr(m, "weight", None)),
                id(getattr(m, "scales", None)),
                id(getattr(m, "biases", None)),
                id(bias),
                id(h_signs),
                getattr(m, "dynamic_act", None),
                getattr(m, "group_size", None),
                getattr(m, "bits", None),
                getattr(m, "mode", None),
                getattr(m, "block_size", None),
                getattr(m, "sign_mode", None),
            )
        )
    return tuple(parts)


def _try_pack_linears(
    modules: Sequence[nn.Module],
    *,
    eval_and_alias: bool = False,
) -> Optional[tuple[Any, ...]]:
    """Pack a homogeneous sequence of bias-free linears into a single matmul spec.

    When ``eval_and_alias=True``, evaluates the concatenated tensor once and re-slices
    each constituent module's ``weight``/``scales``/``biases`` as zero-copy views into
    the packed buffer so steady-state extra RAM is 0 bytes.
    """
    if len(modules) < 2:
        return None
    m0 = modules[0]
    t0 = type(m0)

    if t0 is nn.Linear:
        if any(type(m) is not nn.Linear or m.get("bias") is not None for m in modules):
            return None
        w0 = m0.weight
        if any(m.weight.dtype != w0.dtype or m.weight.shape[1] != w0.shape[1] for m in modules):
            return None
        packed_w = mx.concatenate([m.weight for m in modules], axis=0)
        if eval_and_alias:
            mx.eval(packed_w)
            row = 0
            for m in modules:
                n_r = int(m.weight.shape[0])
                m.weight = packed_w[row : row + n_r]
                row += n_r
        return ("linear", packed_w)

    if t0 is NemoChonkMXFP8Linear:
        if any(
            type(m) is not NemoChonkMXFP8Linear
            or m.group_size != m0.group_size
            or m.bits != m0.bits
            or m.mode != m0.mode
            or m.dynamic_act != m0.dynamic_act
            or m.input_dims != m0.input_dims
            for m in modules
        ):
            return None
        packed_w = mx.concatenate([m.weight for m in modules], axis=0)
        packed_s = mx.concatenate([m.scales for m in modules], axis=0)
        if eval_and_alias:
            mx.eval(packed_w, packed_s)
            row = 0
            for m in modules:
                n_r = int(m.weight.shape[0])
                m.weight = packed_w[row : row + n_r]
                m.scales = packed_s[row : row + n_r]
                row += n_r
        return ("mxfp8", packed_w, packed_s, m0.group_size, m0.bits, m0.mode, m0.dynamic_act)

    if t0 is nn.QuantizedLinear:
        has_biases = m0.get("biases") is not None
        if any(
            type(m) is not nn.QuantizedLinear
            or m.get("bias") is not None
            or m.group_size != m0.group_size
            or m.bits != m0.bits
            or m.mode != m0.mode
            or (m.get("biases") is not None) != has_biases
            or m.weight.shape[1] != m0.weight.shape[1]
            for m in modules
        ):
            return None
        packed_w = mx.concatenate([m.weight for m in modules], axis=0)
        packed_s = mx.concatenate([m.scales for m in modules], axis=0)
        packed_b = (
            mx.concatenate([m.biases for m in modules], axis=0) if has_biases else None
        )
        if eval_and_alias:
            if packed_b is not None:
                mx.eval(packed_w, packed_s, packed_b)
            else:
                mx.eval(packed_w, packed_s)
            row = 0
            for m in modules:
                n_r = int(m.weight.shape[0])
                m.weight = packed_w[row : row + n_r]
                m.scales = packed_s[row : row + n_r]
                if packed_b is not None:
                    m.biases = packed_b[row : row + n_r]
                row += n_r
        return ("qlinear", packed_w, packed_s, packed_b, m0.group_size, m0.bits, m0.mode)

    if hasattr(m0, "hadamard_in_signs") and hasattr(m0, "weight") and hasattr(m0, "scales"):
        has_biases = m0.get("biases") is not None
        s0 = m0["hadamard_in_signs"]
        if any(
            type(m) is not t0
            or m.get("bias") is not None
            or not hasattr(m, "hadamard_in_signs")
            or m.group_size != m0.group_size
            or m.bits != m0.bits
            or m.mode != m0.mode
            or getattr(m, "block_size", None) != getattr(m0, "block_size", None)
            or getattr(m, "sign_mode", None) != getattr(m0, "sign_mode", None)
            or bool(getattr(m, "use_metal", True)) != bool(getattr(m0, "use_metal", True))
            or (m.get("biases") is not None) != has_biases
            or m["weight"].shape[1] != m0["weight"].shape[1]
            for m in modules
        ):
            return None
        for m in modules[1:]:
            sm = m["hadamard_in_signs"]
            if sm is not s0:
                if sm.shape != s0.shape or sm.dtype != s0.dtype:
                    return None
                if not bool(mx.all(sm == s0).item()):
                    return None
        packed_w = mx.concatenate([m["weight"] for m in modules], axis=0)
        packed_s = mx.concatenate([m["scales"] for m in modules], axis=0)
        packed_b = (
            mx.concatenate([m["biases"] for m in modules], axis=0) if has_biases else None
        )
        if eval_and_alias:
            if packed_b is not None:
                mx.eval(packed_w, packed_s, packed_b)
            else:
                mx.eval(packed_w, packed_s)
            row = 0
            for m in modules:
                n_r = int(m["weight"].shape[0])
                m["weight"] = packed_w[row : row + n_r]
                m["scales"] = packed_s[row : row + n_r]
                if packed_b is not None:
                    m["biases"] = packed_b[row : row + n_r]
                m["hadamard_in_signs"] = s0
                row += n_r
        return (
            "h32_qlinear",
            packed_w,
            packed_s,
            packed_b,
            s0,
            int(m0.group_size),
            int(m0.bits),
            str(m0.mode),
            int(getattr(m0, "block_size", 32) or 32),
            str(getattr(m0, "sign_mode", "sandwich")),
            bool(getattr(m0, "use_metal", True)),
        )

    return None


def _run_packed_linear(
    x: mx.array, spec: tuple[Any, ...], *, rotated: Optional[mx.array] = None,
) -> mx.array:
    kind = spec[0]
    if kind == "linear":
        return x @ spec[1].T
    if kind == "mxfp8":
        _, packed_w, packed_s, gs, bits, mode, dyn_act = spec
        on_cpu = mx.default_device() == mx.cpu
        x_in = _mxfp8_prepare_act(x, group_size=gs, dynamic_act=dyn_act, on_cpu=on_cpu)
        out = _mxfp8_matmul(x_in, packed_w, packed_s, gs, bits, mode)
        return out.astype(x.dtype) if out.dtype != x.dtype else out
    if kind == "qlinear":
        _, packed_w, packed_s, packed_b, gs, bits, mode = spec
        on_cpu = mx.default_device() == mx.cpu
        x_in = (
            x.astype(mx.float32)
            if (on_cpu and mode in ("mxfp4", "nvfp4", "mxfp8") and x.dtype != mx.float32)
            else x
        )
        out = mx.quantized_matmul(
            x_in,
            packed_w,
            scales=packed_s,
            biases=packed_b,
            transpose=True,
            group_size=gs,
            bits=bits,
            mode=mode,
        )
        return out.astype(x.dtype) if out.dtype != x.dtype else out
    if kind == "h32_qlinear":
        (
            _,
            packed_w,
            packed_s,
            packed_b,
            h_signs,
            gs,
            bits,
            mode,
            block_size,
            sign_mode,
            use_metal,
        ) = spec
        from mtplx.quant_hadamard import fwht_block

        x_rot = rotated if rotated is not None else fwht_block(
            x,
            block_size,
            h_signs,
            sign_mode=sign_mode,
            use_metal=use_metal,
        )
        on_cpu = mx.default_device() == mx.cpu
        x_in = (
            x_rot.astype(mx.float32)
            if (on_cpu and mode in ("mxfp4", "nvfp4", "mxfp8") and x_rot.dtype != mx.float32)
            else x_rot
        )
        out = mx.quantized_matmul(
            x_in,
            packed_w,
            scales=packed_s,
            biases=packed_b,
            transpose=True,
            group_size=gs,
            bits=bits,
            mode=mode,
        )
        return out.astype(x.dtype) if out.dtype != x.dtype else out
    raise ValueError(f"Unsupported packed linear kind: {kind!r}")


def _mxfp8_matmul(x: mx.array, w: mx.array, scales: mx.array, group_size: int, bits: int, mode: str) -> mx.array:
    if not _NEMOCHONK_REFERENCE_MODE and nemochonk_trunk.supported(x, w, scales, None, group_size, bits, mode):
        return nemochonk_trunk.fp8(x, w, scales)
    return mx.quantized_matmul(x, w, scales, None, transpose=True, group_size=group_size, bits=bits, mode=mode)


def _trunk_packed(
    x: mx.array, spec: tuple[Any, ...], gates: Optional[tuple[Any, ...]] = None, *, rotated: Any = None,
) -> tuple[mx.array, Optional[mx.array]]:
    if not _NEMOCHONK_REFERENCE_MODE and spec[0] == "h32_qlinear":
        _, w, s, b, signs, gs, bits, mode, block, sign_mode, use_metal = spec
        if (
            use_metal and block == 32 and sign_mode == "sandwich"
            and nemochonk_trunk.supported(x, w, s, b, gs, bits, mode)
        ):
            if rotated is None:
                rotated = nemochonk_trunk.rotate(x, signs, bits)
            if gates is None or gates[0] == "linear":
                return nemochonk_trunk.project(rotated, w, s, b, bits, gates=gates and (x, gates[1]))
            return nemochonk_trunk.project(rotated, w, s, b, bits)[0], _run_packed_linear(x, gates)
    return _run_packed_linear(x, spec, rotated=rotated), _run_packed_linear(x, gates) if gates is not None else None


class NemoChonkMXFP8Linear(nn.Module):
    """OCP MXFP8 linear consuming Mistral's 112 ``qscale_weight`` pairs (block_size_in=32).

    Stores FP8 E4M3fn weight bytes packed as ``uint32 [out_dims, in_dims // 4]``
    and E8M0 block scales ``uint8 [out_dims, in_dims // 32]``. When
    ``dynamic_act=True`` (matching ``params.json["quantization"]["qdynamic_act"]``),
    dynamically quantizes input activations per block of 32 into OCP FP8 E4M3fn
    with UE8M0 power-of-two scales before ``mx.quantized_matmul(..., mode="mxfp8")``.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        group_size: int = 32,
        dynamic_act: bool = True,
    ):
        super().__init__()
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        self.group_size = int(group_size)
        self.bits = 8
        self.mode = "mxfp8"
        self.dynamic_act = bool(dynamic_act)
        if self.input_dims % self.group_size != 0:
            raise ValueError(
                f"NemoChonkMXFP8Linear input_dims={self.input_dims} not divisible by group_size={self.group_size}"
            )
        self.weight = mx.zeros((self.output_dims, self.input_dims // 4), dtype=mx.uint32)
        self.scales = mx.full(
            (self.output_dims, self.input_dims // self.group_size),
            127,
            dtype=mx.uint8,
        )

    def __call__(self, x: mx.array) -> mx.array:
        on_cpu = mx.default_device() == mx.cpu
        x_in = _mxfp8_prepare_act(
            x, group_size=self.group_size, dynamic_act=self.dynamic_act, on_cpu=on_cpu
        )
        out = _mxfp8_matmul(x_in, self.weight, self.scales, self.group_size, self.bits, self.mode)
        return out.astype(x.dtype) if out.dtype != x.dtype else out


def rms_norm_gated_mamba2(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    *,
    eps: float,
    group_size: int,
) -> mx.array:
    """Mamba2-order gated RMSNorm: apply SiLU gate FIRST, then grouped RMSNorm."""
    hooks = get_nemochonk_kernels()
    if (
        hooks.gdp_gated_norm is not None
        and _hooks_can_run_native(hooks)
        and gate.dtype in (mx.bfloat16, mx.float16)
    ):
        if x.ndim == 4:
            y_4d = x
            out_4d = hooks.gdp_gated_norm(y_4d, gate, weight, eps=float(eps))
            return out_4d
        orig_shape = x.shape
        dim = int(orig_shape[-1])
        n_groups = dim // group_size
        y_4d = x.astype(mx.float32).reshape(*orig_shape[:-1], n_groups, group_size)
        out_4d = hooks.gdp_gated_norm(y_4d, gate, weight, eps=float(eps))
        return out_4d.reshape(orig_shape)
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    n_groups = dim // group_size
    xf = x.astype(mx.float32).reshape(*orig_shape[:-1], n_groups, group_size)
    gf = gate.astype(mx.float32).reshape(*orig_shape[:-1], n_groups, group_size)
    gated = xf * nn.silu(gf)
    inv_rms = mx.rsqrt(mx.mean(gated * gated, axis=-1, keepdims=True) + float(eps))
    wf = weight.astype(mx.float32).reshape(n_groups, group_size)
    out = (gated * inv_rms * wf).reshape(orig_shape)
    return out.astype(gate.dtype if x.dtype == mx.float32 and gate.dtype != mx.float32 else x.dtype)


# ---------------------------------------------------------------------------
# 3-Stream Wide Residual
# ---------------------------------------------------------------------------


class WideResidualReadout(nn.Module):
    """Independent sigmoid readout combining ``S`` wide residual streams into one."""

    def __init__(self, num_streams: int):
        super().__init__()
        self.num_streams = int(num_streams)
        self.read_logit = mx.zeros((self.num_streams,), dtype=mx.float32)

    def read(self, streams: mx.array) -> mx.array:
        """Read ``[B, T, S, D]`` -> ``[B, T, D]`` rounding sigmoid factors to stream dtype."""
        factors = (
            mx.sigmoid(self.read_logit.astype(mx.float32))
            .astype(streams.dtype)
            .astype(mx.float32)
        )
        mixed = mx.sum(
            streams.astype(mx.float32) * factors.reshape(1, 1, self.num_streams, 1),
            axis=-2,
        )
        return mixed.astype(streams.dtype)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        hooks = get_nemochonk_kernels()
        if (
            hooks.wide_residual_read_norm is not None
            and _hooks_can_run_native(hooks)
            and streams.dtype in (mx.bfloat16, mx.float16)
        ):
            return hooks.wide_residual_read_norm(
                streams,
                self.read_logit,
                norm.weight,
                eps=float(norm.eps),
                round_factors=True,
            )
        return norm(self.read(streams))


class WideResidualConnection(WideResidualReadout):
    """Wide-residual reader + learned retention and gated write back to streams."""

    def __init__(self, num_streams: int, max_forget: float = 0.1):
        super().__init__(num_streams)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((self.num_streams,), dtype=mx.float32)
        self.retention_logit = mx.zeros((self.num_streams,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        """Update ``[B, T, S, D]`` in-place semantics:
        ``r = 1 - max_forget * sigmoid(-retention_logit)``
        ``w = 2 * sigmoid(write_logit)``
        ``streams_new = streams * r + update[..., None, :] * w``
        """
        hooks = get_nemochonk_kernels()
        if (
            hooks.wide_residual_write is not None
            and _hooks_can_run_native(hooks)
            and streams.dtype in (mx.bfloat16, mx.float16)
        ):
            return hooks.wide_residual_write(
                streams,
                update,
                self.write_logit,
                self.retention_logit,
                max_forget=self.max_forget,
            )
        w = (2.0 * mx.sigmoid(self.write_logit.astype(mx.float32))).reshape(
            1, 1, self.num_streams, 1
        )
        r = (
            1.0
            - self.max_forget * mx.sigmoid(-self.retention_logit.astype(mx.float32))
        ).reshape(1, 1, self.num_streams, 1)
        updated = (
            streams.astype(mx.float32) * r
            + update.astype(mx.float32)[:, :, None, :] * w
        )
        return updated.astype(streams.dtype)

    def write_read_norm(
        self,
        streams: mx.array,
        update: mx.array,
        next_readout: "WideResidualReadout",
        next_norm: nn.RMSNorm,
    ) -> tuple[mx.array, mx.array]:
        """Fused 1-pass write back to streams + next sublayer read + RMSNorm."""
        hooks = get_nemochonk_kernels()
        if (
            hooks.wide_residual_write_read_norm is not None
            and _hooks_can_run_native(hooks)
            and streams.dtype in (mx.bfloat16, mx.float16)
        ):
            return hooks.wide_residual_write_read_norm(
                streams,
                update,
                self.write_logit,
                self.retention_logit,
                next_readout.read_logit,
                next_norm.weight,
                max_forget=self.max_forget,
                eps=float(next_norm.eps),
                round_read_factors=True,
            )
        updated = self.write(streams, update)
        return updated, next_readout.read_normed(updated, next_norm)


# ---------------------------------------------------------------------------
# Caches: GDP (with O(1) Householder rollback & contiguous conv guard) & DSA
# ---------------------------------------------------------------------------


# A saved chat resumes at a position whose recurrent states were kept. Ending a prompt step there
# costs a whole pass over the model for a few rows, so the wide step hands the states out instead:
# rows of the current step at which every recurrent layer keeps its state on its cache.
_BOUNDARY_ROWS: contextvars.ContextVar[tuple[int, ...]] = contextvars.ContextVar(
    "nemochonk_boundary_rows", default=()
)


@contextlib.contextmanager
def _capture_boundaries(rows: Sequence[int]) -> Iterator[None]:
    token = _BOUNDARY_ROWS.set(tuple(sorted({int(row) for row in rows if int(row) > 0})))
    try:
        yield
    finally:
        _BOUNDARY_ROWS.reset(token)


class NemoChonkGDPCache:
    """Recurrent + causal conv state for one GDP layer with O(1) rollback.

    - ``ssm_state``: FP32 ``[B, H_v, D_v, D_k]`` (24 MiB/seq across 32 Nano layers).
    - ``conv_state``: detached contiguous ``[B, K_conv - 1, C_qkv]`` (OOM guard).
    - ``ssm_snapshots`` / ``conv_history``: populated during speculative verify
      (``capture_rollback=True``) so ``rollback_to(accepted)`` or ``trim(n)``
      restores exact pre-rejection state in O(1) slice time without recompute.
    """

    requires_restore_meta = True
    _META_VERSION = "nemochonk_gdp_v1"

    def __init__(
        self,
        *,
        num_v_heads: int,
        v_head_dim: int,
        qk_head_dim: int,
        conv_dim: int,
        conv_kernel_size: int,
    ):
        self.num_v_heads = int(num_v_heads)
        self.v_head_dim = int(v_head_dim)
        self.qk_head_dim = int(qk_head_dim)
        self.conv_dim = int(conv_dim)
        self.conv_kernel_size = int(conv_kernel_size)
        self.offset: int = 0
        self.ssm_state: Optional[mx.array] = None
        self.conv_state: Optional[mx.array] = None
        # Speculative rollback buffers (detached on commit/rollback).
        self.ssm_snapshots: Optional[mx.array] = None
        # ``(snapshots, kept, state, conv_state)``: a rewind the round's own
        # replay already made (``NemoChonkDraftProgram.accept``).
        self.rewound: Optional[tuple[mx.array, int, mx.array, mx.array]] = None
        self.conv_history: Optional[mx.array] = None
        self.last_step_tokens: int = 0
        # ``{row: (state, conv_state)}`` inside the last prompt step (``boundary_capture_scope``).
        self.boundaries: dict[int, tuple[mx.array, mx.array]] = {}

    def is_trimmable(self) -> bool:
        return self.ssm_snapshots is not None and self.conv_history is not None

    @property
    def max_rollback(self) -> int:
        return self.last_step_tokens if self.is_trimmable() else 0

    def can_restore_boundary(self, state: Any, meta: Any, tokens: int) -> bool:
        """A session checkpoint must replace both recurrent leaves and their cursor."""
        return (
            isinstance(state, (tuple, list)) and len(state) == 2
            and all(leaf is not None for leaf in state)
            and isinstance(meta, (tuple, list)) and tuple(meta) == self.meta_state_at(tokens)
        )

    def meta_state_at(self, tokens: int) -> tuple[str, ...]:
        """``meta_state`` of this layer after ``tokens`` tokens."""
        return (self._META_VERSION, str(int(tokens)))

    @property
    def state_leaves(self) -> list[mx.array]:
        leaves: list[mx.array] = []
        if self.ssm_state is not None:
            leaves.append(self.ssm_state)
        if self.conv_state is not None:
            leaves.append(self.conv_state)
        return leaves

    def set_state_leaves(self, leaves: Sequence[mx.array]) -> None:
        """Bind explicit ``(ssm_state, conv_state)`` leaves for compiled/native verify."""
        if len(leaves) != 2:
            raise ValueError(f"NemoChonkGDPCache expects 2 state leaves, got {len(leaves)}")
        self.ssm_state = leaves[0]
        self.conv_state = leaves[1]

    def clear_shadow_leaves(self) -> None:
        """Release transient tensor references on a compiled-verify shadow twin."""
        self.ssm_state = None
        self.conv_state = None
        self.ssm_snapshots = None
        self.conv_history = None
        self.last_step_tokens = 0

    @property
    def state(self) -> list[mx.array]:
        return self.state_leaves

    @state.setter
    def state(self, value: Sequence[mx.array | None] | None) -> None:
        self.replace_state(value)

    def replace_state(
        self,
        states: Sequence[mx.array | None] | None,
        meta_state: Any = None,
    ) -> None:
        """Rebind recurrent leaves, clear speculative scratch, and restore metadata."""
        self.commit_rollback_window()
        if states is None or len(states) == 0:
            self.ssm_state = None
            self.conv_state = None
            self.offset = 0
        elif len(states) == 2:
            self.ssm_state = states[0]
            self.conv_state = states[1]
            if self.ssm_state is None and self.conv_state is None:
                self.offset = 0
        else:
            raise ValueError(
                f"NemoChonkGDPCache.replace_state expects 0 or 2 leaves, got {len(states)}"
            )
        if meta_state is not None:
            self.meta_state = meta_state

    @property
    def meta_state(self) -> tuple[str, ...]:
        return self.meta_state_at(self.offset)

    @meta_state.setter
    def meta_state(self, value: Any) -> None:
        if not value:
            return
        if (
            isinstance(value, (tuple, list))
            and len(value) >= 2
            and str(value[0]) == self._META_VERSION
        ):
            self.offset = max(0, int(value[1]))
            return
        raise ValueError(f"unsupported NemoChonkGDPCache meta_state: {value!r}")

    def commit_rollback_window(self) -> None:
        """Drop transient verify snapshots once tokens are accepted/rolled back."""
        self.ssm_snapshots = None
        self.conv_history = None
        self.rewound = None
        self.last_step_tokens = 0

    @property
    def rewinds_natively(self) -> bool:
        """The captured check can be rewound by ``gdp_rollback_o1``."""
        hooks = get_nemochonk_kernels()
        return (
            self.ssm_snapshots is not None
            and self.conv_history is not None
            and hooks.gdp_rollback_o1 is not None
            and _hooks_can_run_native(hooks)
            and self.ssm_snapshots.dtype == mx.float32
            and self.conv_history.dtype in (mx.bfloat16, mx.float16)
            and self.conv_kernel_size > 1
        )

    def rollback_to(
        self,
        accepted_tokens: int,
        *,
        detach_slice: Callable[[mx.array], mx.array] = mx.contiguous,
    ) -> None:
        """Restore a verified prefix. Only reference slices can alias the capture."""
        if self.ssm_snapshots is None or self.conv_history is None:
            raise RuntimeError(
                "GDP cache rollback requested without captured verify snapshots"
            )
        k = int(accepted_tokens)
        if k < 0 or k > self.last_step_tokens:
            raise ValueError(
                f"accepted_tokens={k} out of range [0, {self.last_step_tokens}]"
            )
        rejected = self.last_step_tokens - k
        state_len = self.conv_kernel_size - 1
        made, self.rewound = self.rewound, None
        if made is not None and made[0] is self.ssm_snapshots and made[1] == k:
            self.ssm_state, self.conv_state = made[2:]
        elif self.rewinds_natively:
            s_out, conv_out = get_nemochonk_kernels().gdp_rollback_o1(
                self.ssm_snapshots,
                k,
                conv_history=self.conv_history,
                conv_state_len=state_len,
            )
            self.ssm_state = s_out
            self.conv_state = conv_out if conv_out is not None else None
        else:
            self.ssm_state = detach_slice(self.ssm_snapshots[:, k])
            if state_len > 0:
                self.conv_state = detach_slice(self.conv_history[:, k : k + state_len, :])
        self.offset -= rejected
        self.commit_rollback_window()

    def trim(self, n: int) -> int:
        """Standard MTPLX cache trim interface: rewind ``n`` rejected trailing tokens."""
        drop = int(n)
        if drop <= 0:
            return 0
        if drop > self.last_step_tokens:
            raise ValueError(
                f"Cannot trim {drop} GDP tokens; rollback window holds {self.last_step_tokens}"
            )
        self.rollback_to(self.last_step_tokens - drop)
        return drop

    def state_nbytes(self) -> int:
        total = 0
        if self.ssm_state is not None:
            total += int(self.ssm_state.nbytes)
        if self.conv_state is not None:
            total += int(self.conv_state.nbytes)
        return total


def _grow_prealloc_cache(
    buf: Optional[mx.array],
    *,
    batch: int,
    valid_len: int,
    needed: int,
    row_width: int,
    dtype: mx.Dtype,
    step: int,
) -> mx.array:
    """``buf``, or its ``valid_len`` rows in a new ``[B, rows, W]`` buffer when ``needed`` rows ask for another size.

    The size follows from ``needed`` alone, never from ``buf``: a saved chat comes back with exactly
    its rows, and a chat that shares only its start with a longer one with all the rows of that one.
    """
    rows = int(step)
    while rows < needed:
        rows = rows * 2 if rows < 4096 else rows + 4096
    if (
        buf is not None
        and int(buf.shape[0]) == batch
        and needed <= int(buf.shape[1]) <= rows
        and int(buf.shape[2]) == row_width
        and buf.dtype == dtype
    ):
        return buf
    fresh = mx.zeros((batch, rows, row_width), dtype=dtype)
    if buf is not None and valid_len > 0:
        fresh[:, :valid_len, :] = buf[:, :valid_len, :]
    return fresh


def _pack_fp8_kv_rows_ref(k: mx.array, v: mx.array, kv_group_size: int) -> mx.array:
    """Pack ``[B, T, D]`` K, V into N9's exact ``[B, T, 528]`` uint8 FP8 row layout."""
    k_q, k_s = quantize_fp8_e4m3_group(
        k, kv_group_size, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
    )
    v_q, v_s = quantize_fp8_e4m3_group(
        v, kv_group_size, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
    )
    return mx.concatenate(
        [
            k_q,
            v_q,
            mx.contiguous(k_s.astype(mx.float32)).view(mx.uint8),
            mx.contiguous(v_s.astype(mx.float32)).view(mx.uint8),
        ],
        axis=-1,
    )


def _unpack_fp8_kv_rows(
    kv_rows_u8: mx.array,
    head_dim: int,
    kv_group_size: int,
) -> tuple[mx.array, mx.array]:
    """Unpack ``[B, L, 2*D + 8*(D//gs)]`` uint8 rows into FP32 ``(k, v)``."""
    d = int(head_dim)
    n_groups = d // int(kv_group_size)
    k_q = kv_rows_u8[:, :, :d]
    v_q = kv_rows_u8[:, :, d : 2 * d]
    scales_f32 = mx.contiguous(kv_rows_u8[:, :, 2 * d :]).view(mx.float32)
    k_s = scales_f32[:, :, :n_groups]
    v_s = scales_f32[:, :, n_groups : 2 * n_groups]
    k_f = dequantize_fp8_e4m3_group(k_q, k_s, group_size=kv_group_size, dtype=mx.float32)
    v_f = dequantize_fp8_e4m3_group(v_q, v_s, group_size=kv_group_size, dtype=mx.float32)
    return k_f, v_f


def _pack_fp8_idx_rows_ref(k_normed: mx.array, index_head_dim: int) -> mx.array:
    """Pack ``[B, T, D_idx]`` indexer K into N9's exact ``[B, T, 132]`` uint8 FP8 row layout."""
    k_q, k_s = quantize_fp8_e4m3_group(
        k_normed, index_head_dim, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
    )
    return mx.concatenate(
        [k_q, mx.contiguous(k_s.astype(mx.float32)).view(mx.uint8)],
        axis=-1,
    )


def _unpack_fp8_idx_rows(idx_rows_u8: mx.array, index_head_dim: int) -> mx.array:
    """Unpack ``[B, L, D_idx + 4]`` uint8 indexer rows into FP32 ``[B, L, D_idx]``."""
    d = int(index_head_dim)
    k_q = idx_rows_u8[:, :, :d]
    k_s = mx.contiguous(idx_rows_u8[:, :, d : d + 4]).view(mx.float32)
    return dequantize_fp8_e4m3_group(k_q, k_s, group_size=d, dtype=mx.float32)


class NemoChonkDSACache:
    """Pre-allocated rewindable KV + Lightning indexer K cache matching N9's native row layouts.

    - Trunk FP8 KV (``fp8_kv_cache=True``): ``kv_cache`` uint8 ``[B, cap, 528]``
      (``[K e4m3 (256) | V e4m3 (256) | 4x FP32 scales (16)]`` = 528 B/tok).
    - MTP dense KV (``fp8_kv_cache=False``): ``kv_cache`` BF16/FP16 ``[B, cap, 512]``
      (``[K (256) | V (256)]`` = 1,024 B/tok).
    - Indexer FP8 K (``fp8_indexer=True``): ``idx_k_cache`` uint8 ``[B, cap, 132]``
      (``[K_idx e4m3 (128) | 1x FP32 scale (4)]`` = 132 B/tok).
    Total per trunk DSA layer = 660 B/tok (x 8 layers = 5,280 B/tok).
    Grows in amortized power-of-two/4K chunks (zero per-step full-history concat)
    and rewinds trailing rejected tokens in O(1).
    """

    requires_restore_meta = True
    _META_VERSION = "nemochonk_dsa_v1"

    def __init__(
        self,
        *,
        head_dim: int,
        index_head_dim: int,
        fp8_kv_cache: bool = True,
        fp8_indexer: bool = True,
        kv_group_size: int = 128,
        step: int = 256,
        dense_limit: int = 0,
    ):
        self.head_dim = int(head_dim)
        self.index_head_dim = int(index_head_dim)
        self.fp8_kv_cache = bool(fp8_kv_cache)
        self.fp8_indexer = bool(fp8_indexer)
        self.kv_group_size = int(kv_group_size)
        self.step = max(16, int(step))
        self.dense_limit = int(dense_limit)
        self._offset: int = 0
        self.idx_offset: int = 0
        self._offset_arr: Optional[mx.array] = None
        self._has_idx_leaf: bool = False
        self._tensor_offset_mode: bool = False

        self.kv_row_width: int = (
            2 * self.head_dim + 2 * (self.head_dim // self.kv_group_size) * 4
            if self.fp8_kv_cache
            else 2 * self.head_dim
        )
        self.idx_row_width: int = (
            self.index_head_dim + 4 if self.fp8_indexer else self.index_head_dim
        )

        self.kv_cache: Optional[mx.array] = None
        self.idx_k_cache: Optional[mx.array] = None

    @property
    def offset(self) -> int:
        return self._offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._offset = int(value)
        if self._offset_arr is not None:
            self._offset_arr = mx.array(self._offset, dtype=mx.int32)

    @property
    def tensor_offset_active(self) -> bool:
        return self._offset_arr is not None

    def is_trimmable(self) -> bool:
        return True

    @property
    def capacity(self) -> int:
        return int(self.kv_cache.shape[1]) if self.kv_cache is not None else 0

    def ensure_capacity(self, needed: int) -> bool:
        """Grow pre-allocated KV and indexer banks together to at least ``needed`` rows."""
        req = max(0, int(needed))
        cur_kv = int(self.kv_cache.shape[1]) if self.kv_cache is not None else 0
        cur_idx = int(self.idx_k_cache.shape[1]) if self.idx_k_cache is not None else 0
        need_kv = self.kv_cache is not None and req > cur_kv
        need_idx = self.idx_k_cache is not None and req > cur_idx
        if not need_kv and not need_idx:
            if (
                self.kv_cache is not None
                and self.idx_k_cache is not None
                and cur_kv != cur_idx
            ):
                req = max(req, cur_kv, cur_idx)
            else:
                return False
        target = max(req, cur_kv, cur_idx)
        grew = False
        if self.kv_cache is not None and int(self.kv_cache.shape[1]) < target:
            B, _cap, W = (int(v) for v in self.kv_cache.shape)
            valid = min(self._offset, int(self.kv_cache.shape[1]))
            fresh = mx.zeros((B, target, W), dtype=self.kv_cache.dtype)
            if valid > 0:
                fresh[:, :valid, :] = self.kv_cache[:, :valid, :]
            self.kv_cache = fresh
            grew = True
        if self.idx_k_cache is not None and int(self.idx_k_cache.shape[1]) < target:
            B, _cap, W = (int(v) for v in self.idx_k_cache.shape)
            valid = min(self.idx_offset, int(self.idx_k_cache.shape[1]))
            fresh = mx.zeros((B, target, W), dtype=self.idx_k_cache.dtype)
            if valid > 0:
                fresh[:, :valid, :] = self.idx_k_cache[:, :valid, :]
            self.idx_k_cache = fresh
            grew = True
        return grew

    def promote_tensor_offset(self, needed: int) -> None:
        """Promote cache to compile/ReplaySite-visible tensor-offset mode."""
        self.ensure_capacity(needed)
        self._has_idx_leaf = self.idx_k_cache is not None
        self._tensor_offset_mode = True
        self._offset_arr = mx.array(self._offset, dtype=mx.int32)

    def demote_tensor_offset(self, *, compact: bool = False) -> None:
        """Restore standard Python-integer offset mode for session-bank / eager handback.

        ``compact`` copies the live rows out of the larger buffer. A saved chat holds a view
        of them, a view holds every spare row too, and the session bank counts neither.
        """
        if self._offset_arr is not None:
            try:
                val = int(self._offset_arr.item())
                self._offset = val
                if self.idx_k_cache is not None:
                    self.idx_offset = val
            except Exception:
                pass
        self._offset_arr = None
        self._tensor_offset_mode = False
        if compact and 0 < self._offset < self.capacity:
            self.state = [mx.asarray(leaf, copy=True) for leaf in self.state]
            mx.eval(*self.state)

    @property
    def state_leaves(self) -> list[mx.array]:
        leaves: list[mx.array] = []
        if self.kv_cache is not None:
            leaves.append(self.kv_cache)
        if self.idx_k_cache is not None:
            leaves.append(self.idx_k_cache)
        if self._offset_arr is not None:
            leaves.append(self._offset_arr)
        return leaves

    def set_state_leaves(self, leaves: Sequence[mx.array]) -> None:
        """Bind explicit KV/indexer/offset leaves for compiled/native verify."""
        if self._tensor_offset_mode or self._offset_arr is not None:
            expected = 3 if self._has_idx_leaf else 2
            if len(leaves) != expected:
                raise ValueError(
                    f"NemoChonkDSACache (tensor-offset) expects {expected} leaves, got {len(leaves)}"
                )
            self.kv_cache = leaves[0]
            if self._has_idx_leaf:
                self.idx_k_cache = leaves[1]
                self._offset_arr = leaves[2]
            else:
                self._offset_arr = leaves[1]
        else:
            if len(leaves) == 2:
                self.kv_cache, self.idx_k_cache = leaves[0], leaves[1]
            elif len(leaves) == 1:
                self.kv_cache = leaves[0]
            else:
                raise ValueError(f"NemoChonkDSACache expects 1 or 2 leaves, got {len(leaves)}")

    def clear_shadow_leaves(self) -> None:
        """Release transient tensor references on a compiled-verify shadow twin."""
        self.kv_cache = None
        self.idx_k_cache = None
        self._offset_arr = None

    @property
    def state(self) -> list[mx.array]:
        if self._offset_arr is not None:
            return self.state_leaves
        leaves: list[mx.array] = []
        if self.kv_cache is not None:
            kv = self.kv_cache
            if self._offset < int(kv.shape[1]):
                kv = kv[:, : self._offset, :]
            leaves.append(kv)
        if self.idx_k_cache is not None:
            ik = self.idx_k_cache
            if self.idx_offset < int(ik.shape[1]):
                ik = ik[:, : self.idx_offset, :]
            leaves.append(ik)
        return leaves

    @state.setter
    def state(self, value: Sequence[mx.array | None] | None) -> None:
        self.replace_state(value)

    def replace_state(
        self,
        states: Sequence[mx.array | None] | None,
        meta_state: Any = None,
    ) -> None:
        """Rebind KV/indexer leaves, clear tensor-offset scratch, and restore offsets."""
        self._offset_arr = None
        self._tensor_offset_mode = False
        self._has_idx_leaf = False
        if states is None or len(states) == 0:
            self.kv_cache = None
            self.idx_k_cache = None
            self._offset = 0
            self.idx_offset = 0
        elif len(states) == 1:
            self.kv_cache = states[0]
            self.idx_k_cache = None
            self._offset = int(self.kv_cache.shape[1]) if self.kv_cache is not None else 0
            self.idx_offset = 0
        elif len(states) == 2:
            if isinstance(states[1], mx.array) and states[1].ndim == 0:
                self.kv_cache = states[0]
                self.idx_k_cache = None
                self._offset = max(0, int(states[1].item()))
                self.idx_offset = 0
            else:
                self.kv_cache = states[0]
                self.idx_k_cache = states[1]
                self._offset = int(self.kv_cache.shape[1]) if self.kv_cache is not None else 0
                self.idx_offset = (
                    int(self.idx_k_cache.shape[1]) if self.idx_k_cache is not None else 0
                )
        elif len(states) == 3:
            self.kv_cache = states[0]
            self.idx_k_cache = states[1]
            off = (
                max(0, int(states[2].item()))
                if isinstance(states[2], mx.array)
                else (int(self.kv_cache.shape[1]) if self.kv_cache is not None else 0)
            )
            self._offset = off
            self.idx_offset = off if self.idx_k_cache is not None else 0
        else:
            raise ValueError(
                f"NemoChonkDSACache.replace_state expects 0..3 leaves, got {len(states)}"
            )
        if meta_state is not None:
            self.meta_state = meta_state

    @property
    def meta_state(self) -> tuple[str, ...]:
        off = (
            int(self._offset_arr.item())
            if self._offset_arr is not None
            else int(self._offset)
        )
        idx_off = (
            off
            if (self._offset_arr is not None and self.idx_k_cache is not None)
            else int(self.idx_offset)
        )
        return (self._META_VERSION, str(off), str(idx_off))

    @meta_state.setter
    def meta_state(self, value: Any) -> None:
        if not value:
            return
        if (
            isinstance(value, (tuple, list))
            and len(value) >= 3
            and str(value[0]) == self._META_VERSION
        ):
            off = max(0, int(value[1]))
            idx_off = max(0, int(value[2]))
            if self.kv_cache is not None:
                off = min(off, int(self.kv_cache.shape[1]))
            if self.idx_k_cache is not None:
                idx_off = min(idx_off, int(self.idx_k_cache.shape[1]))
            else:
                idx_off = 0
            self._offset = off
            self.idx_offset = idx_off
            if self._offset_arr is not None:
                self._offset_arr = mx.array(off, dtype=mx.int32)
            return
        raise ValueError(f"unsupported NemoChonkDSACache meta_state: {value!r}")

    def size(self) -> int:
        return int(self._offset)

    def _append_tensor_kv_rows(
        self, new_rows: mx.array, next_offset: mx.array
    ) -> tuple[mx.array, int]:
        if self.kv_cache is None:
            raise RuntimeError(
                "NemoChonkDSACache tensor-offset append requires preallocated kv_cache"
            )
        self.kv_cache = mx.slice_update(self.kv_cache, new_rows, self._offset_arr, axes=(1,))
        self._offset_arr = next_offset
        self._offset += int(new_rows.shape[1])
        if self.idx_k_cache is not None:
            self.idx_offset += int(new_rows.shape[1])
        return self.kv_cache, int(self.kv_cache.shape[1])

    def append_kv_rows(self, new_rows: mx.array) -> tuple[mx.array, int]:
        """Write pre-encoded ``[B, T, kv_row_width]`` rows at ``[offset : offset + T]``."""
        B, T, W = (int(v) for v in new_rows.shape)
        if W != self.kv_row_width:
            raise ValueError(f"Expected KV row width {self.kv_row_width}, got {W}")
        if self._offset_arr is not None:
            return self._append_tensor_kv_rows(new_rows, self._offset_arr + int(T))
        needed = self._offset + T
        self.kv_cache = _grow_prealloc_cache(
            self.kv_cache,
            batch=B,
            valid_len=self._offset,
            needed=needed,
            row_width=W,
            dtype=new_rows.dtype,
            step=self.step,
        )
        self.kv_cache[:, self._offset : needed, :] = new_rows
        self._offset = needed
        return self.kv_cache, self._offset

    def append_kv(self, k: mx.array, v: mx.array) -> tuple[mx.array, int]:
        """Quantize/pack ``k, v [B, T, D]`` into native rows and write into pre-allocated KV cache."""
        if self.fp8_kv_cache:
            hooks = get_nemochonk_kernels()
            if (
                hooks.dsa_kv_fp8_quant is not None
                and _hooks_can_run_native(hooks)
                and self.head_dim == 256
                and self.kv_group_size == 128
                and k.dtype in (mx.bfloat16, mx.float16)
            ):
                B = int(k.shape[0])
                if B == 1:
                    rows = hooks.dsa_kv_fp8_quant(
                        k[0], v[0], amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
                    )[None, :, :]
                else:
                    rows = mx.stack(
                        [
                            hooks.dsa_kv_fp8_quant(
                                k[b], v[b], amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
                            )
                            for b in range(B)
                        ],
                        axis=0,
                    )
            else:
                rows = _pack_fp8_kv_rows_ref(k, v, self.kv_group_size)
        else:
            rows = mx.concatenate([k, v], axis=-1)
        return self.append_kv_rows(rows)

    def append_indexer_rows(self, new_rows: mx.array) -> tuple[mx.array, int]:
        """Write pre-encoded ``[B, T, idx_row_width]`` indexer K rows at ``[idx_offset : idx_offset + T]``."""
        B, T, W = (int(v) for v in new_rows.shape)
        if W != self.idx_row_width:
            raise ValueError(f"Expected indexer row width {self.idx_row_width}, got {W}")
        if self._offset_arr is not None:
            if self.idx_k_cache is None:
                raise RuntimeError(
                    "NemoChonkDSACache tensor-offset append requires preallocated idx_k_cache"
                )
            self.idx_k_cache = mx.slice_update(
                self.idx_k_cache, new_rows, self._offset_arr, axes=(1,)
            )
            return self.idx_k_cache, int(self.idx_k_cache.shape[1])
        needed = self.idx_offset + T
        self.idx_k_cache = _grow_prealloc_cache(
            self.idx_k_cache,
            batch=B,
            valid_len=self.idx_offset,
            needed=needed,
            row_width=W,
            dtype=new_rows.dtype,
            step=self.step,
        )
        self.idx_k_cache[:, self.idx_offset : needed, :] = new_rows
        self.idx_offset = needed
        return self.idx_k_cache, self.idx_offset

    def append_indexer_k(self, k_normed: mx.array) -> tuple[mx.array, int]:
        """Quantize/pack normalized indexer keys ``[B, T, D_idx]`` into pre-allocated indexer cache."""
        if self.fp8_indexer:
            rows = _pack_fp8_idx_rows_ref(k_normed, self.index_head_dim)
        else:
            rows = k_normed
        return self.append_indexer_rows(rows)

    def trim(self, n: int) -> int:
        """Exact O(1) rewind of ``n`` trailing tokens without copying or reallocating."""
        drop = min(max(0, int(n)), self._offset)
        if drop <= 0:
            return 0
        keep = self._offset - drop
        self._offset = keep
        self.idx_offset = min(self.idx_offset, keep)
        if self._offset_arr is not None:
            updated_inplace = False
            try:
                from ..engine import runtime as _eng_rt

                native_mod = getattr(_eng_rt, "_NATIVE", None)
                writer = (
                    getattr(native_mod, "write_scalar_inplace", None)
                    if native_mod is not None
                    else None
                )
                if writer is not None and writer(self._offset_arr, (int(keep),)):
                    updated_inplace = True
            except Exception:
                pass
            if not updated_inplace:
                self._offset_arr = mx.array(keep, dtype=mx.int32)
        return drop

    def bytes_per_token(self) -> int:
        kv_bytes = (
            2 * self.head_dim + 2 * (self.head_dim // self.kv_group_size) * 4
            if self.fp8_kv_cache
            else 4 * self.head_dim
        )
        idx_bytes = (
            self.index_head_dim + 4
            if self.fp8_indexer
            else 2 * self.index_head_dim
        )
        return kv_bytes + idx_bytes

    def active_nbytes(self) -> int:
        """Logical active bytes stored across KV + indexer caches for ``offset`` tokens."""
        total = 0
        if self.kv_cache is not None:
            total += int(self.kv_cache.shape[0]) * self.offset * int(self.kv_cache.shape[2]) * self.kv_cache.dtype.size
        if self.idx_k_cache is not None:
            total += int(self.idx_k_cache.shape[0]) * self.idx_offset * int(self.idx_k_cache.shape[2]) * self.idx_k_cache.dtype.size
        return total


# ---------------------------------------------------------------------------
# GDP Linear Attention (3 Ordered Householder Updates)
# ---------------------------------------------------------------------------


class NemoChonkGDPAttention(nn.Module):
    """Gated DeltaProduct linear attention (24h qk=128 v=64 conv=4 H=3)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.n_qk_heads = args.gdp_n_qk_heads
        self.n_v_heads = args.gdp_n_v_heads
        self.qk_head_dim = args.gdp_qk_head_dim
        self.v_head_dim = args.gdp_v_head_dim
        self.conv_kernel_size = args.gdp_conv_kernel_size
        self.num_householder = args.gdp_num_householder
        self.decay_lower_bound = args.gdp_decay_lower_bound
        self.rms_norm_eps = args.rms_norm_eps

        self.q_dim = self.n_qk_heads * self.qk_head_dim
        self.k_dim = self.n_qk_heads * self.num_householder * self.qk_head_dim
        self.v_dim = self.n_v_heads * self.num_householder * self.v_head_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = self.n_v_heads * self.v_head_dim

        # Separate linears preserve exact dotted paths for online H32_in wrappers.
        self.wq = nn.Linear(self.hidden_size, self.q_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.k_dim, bias=False)
        self.wv = nn.Linear(self.hidden_size, self.v_dim, bias=False)
        self.wo_gate = nn.Linear(self.hidden_size, self.output_dim, bias=False)
        self.w_decay = nn.Linear(self.hidden_size, self.n_v_heads, bias=False)
        self.w_beta = nn.Linear(
            self.hidden_size, self.n_v_heads * self.num_householder, bias=False
        )
        self.wo = nn.Linear(self.output_dim, self.hidden_size, bias=False)

        self.q_conv1d = mx.zeros((self.q_dim, self.conv_kernel_size), dtype=mx.float32)
        self.k_conv1d = mx.zeros((self.k_dim, self.conv_kernel_size), dtype=mx.float32)
        self.v_conv1d = mx.zeros((self.v_dim, self.conv_kernel_size), dtype=mx.float32)
        self.A_log = mx.zeros((self.n_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.n_v_heads,), dtype=mx.float32)
        self.o_norm = mx.ones((self.output_dim,), dtype=mx.float32)
        self._pack_box = _PackBox()

    def _get_conv_w(self, *, eval_and_alias: bool = False) -> mx.array:
        ckey = (id(self.q_conv1d), id(self.k_conv1d), id(self.v_conv1d))
        if self._pack_box.conv_key == ckey and self._pack_box.conv_w is not None:
            return self._pack_box.conv_w
        conv_w = mx.concatenate([self.q_conv1d, self.k_conv1d, self.v_conv1d], axis=0)
        if eval_and_alias:
            mx.eval(conv_w)
            self.q_conv1d = conv_w[: self.q_dim]
            self.k_conv1d = conv_w[self.q_dim : self.q_dim + self.k_dim]
            self.v_conv1d = conv_w[self.q_dim + self.k_dim :]
            ckey = (id(self.q_conv1d), id(self.k_conv1d), id(self.v_conv1d))
        self._pack_box.conv_key = ckey
        self._pack_box.conv_w = conv_w
        return conv_w

    def _get_packed_plan(self, *, eval_and_alias: bool = False) -> tuple[Any, ...]:
        projs = (self.wq, self.wk, self.wv, self.wo_gate, self.w_decay, self.w_beta)
        key = _linear_group_key(projs)
        if self._pack_box.key == key and self._pack_box.plan is not None:
            return self._pack_box.plan
        spec6 = _try_pack_linears(projs, eval_and_alias=eval_and_alias)
        if spec6 is not None:
            plan: tuple[Any, ...] = ("6in1", spec6)
        else:
            spec4 = _try_pack_linears(projs[:4], eval_and_alias=eval_and_alias)
            spec2 = _try_pack_linears(projs[4:], eval_and_alias=eval_and_alias)
            if spec4 is not None and spec2 is not None:
                plan = ("4plus2", spec4, spec2)
            else:
                plan = ("unpacked",)
        if eval_and_alias:
            key = _linear_group_key(projs)
        self._pack_box.key = key
        self._pack_box.plan = plan
        return plan

    def pack_fused_projections(self, *, eval_and_alias: bool = True) -> str:
        """Pack matched GDP projections + conv weights with zero steady-state RAM overhead."""
        self._get_conv_w(eval_and_alias=eval_and_alias)
        plan = self._get_packed_plan(eval_and_alias=eval_and_alias)
        return str(plan[0])

    @property
    def _mtplx_packed_arrays(self) -> tuple[mx.array, ...]:
        return self._pack_box.collect_arrays()

    def _causal_conv1d_silu_split(
        self,
        mixed_qkv: mx.array,
        conv_w: mx.array,
        prev_state: mx.array,
        cache: Optional[NemoChonkGDPCache],
        *,
        capture_rollback: bool,
    ) -> tuple[mx.array, mx.array, mx.array]:
        B, T, C = mixed_qkv.shape
        K = self.conv_kernel_size
        state_len = K - 1

        hooks = get_nemochonk_kernels()
        if (
            hooks.gdp_conv_silu_split is not None
            and _hooks_can_run_native(hooks)
            and mixed_qkv.dtype in (mx.bfloat16, mx.float16)
        ):
            q, k, v, new_state, history = hooks.gdp_conv_silu_split(
                mixed_qkv,
                prev_state,
                conv_w,
                n_qk_heads=self.n_qk_heads,
                n_v_heads=self.n_v_heads,
                qk_head_dim=self.qk_head_dim,
                v_head_dim=self.v_head_dim,
                num_householder=self.num_householder,
                capture_history=capture_rollback,
            )
            if cache is not None:
                cache.conv_state = new_state
                cache.conv_history = (
                    history if (capture_rollback and history is not None) else None
                )
            return q, k, v

        conv_in = (
            mx.concatenate([prev_state, mixed_qkv], axis=1)
            if state_len > 0
            else mixed_qkv
        )
        if cache is not None:
            # Mandatory mx.contiguous detach prevents view-retention OOM across chunks.
            cache.conv_state = (
                mx.contiguous(conv_in[:, -state_len:, :])
                if state_len > 0
                else mx.zeros((B, 0, C), dtype=mixed_qkv.dtype)
            )
            cache.conv_history = mx.contiguous(conv_in) if capture_rollback else None

        w = conv_w.astype(mx.float32)
        acc = mx.zeros((B, T, C), dtype=mx.float32)
        for j in range(K):
            acc = acc + conv_in[:, j : j + T, :].astype(mx.float32) * w[:, j]
        conv_qkv = nn.silu(acc).astype(mixed_qkv.dtype)
        q = conv_qkv[:, :, : self.q_dim].reshape(B, T, self.n_qk_heads, self.qk_head_dim)
        k = conv_qkv[:, :, self.q_dim : self.q_dim + self.k_dim].reshape(
            B, T, self.n_qk_heads, self.num_householder, self.qk_head_dim
        )
        v = conv_qkv[:, :, self.q_dim + self.k_dim :].reshape(
            B, T, self.n_v_heads, self.num_householder, self.v_head_dim
        )
        return q, k, v

    def _compute_gates(
        self, decay_raw: mx.array, beta_raw: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Compute FP32 linear ``decay = exp(log_decay)`` and ``beta = sigmoid(beta_raw)``."""
        hooks = get_nemochonk_kernels()
        if (
            hooks.gdp_gates is not None
            and _hooks_can_run_native(hooks)
            and decay_raw.dtype in (mx.bfloat16, mx.float16)
        ):
            return hooks.gdp_gates(
                decay_raw,
                beta_raw,
                self.A_log,
                self.dt_bias,
                num_householder=self.num_householder,
                lower_bound=self.decay_lower_bound,
                n_v_heads=self.n_v_heads,
            )
        log_decay = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            decay_raw.astype(mx.float32) + self.dt_bias.astype(mx.float32)
        )
        if self.decay_lower_bound is not None:
            log_decay = mx.maximum(log_decay, float(self.decay_lower_bound))
        decay = mx.exp(log_decay)
        beta = mx.sigmoid(beta_raw.astype(mx.float32))
        return decay, beta

    def __call__(
        self,
        x: mx.array,
        cache: Optional[NemoChonkGDPCache] = None,
        *,
        capture_rollback: bool = False,
        rotated_qkv: Any = None,
    ) -> mx.array:
        B, T, _ = x.shape
        plan = self._get_packed_plan(eval_and_alias=False)
        plan_kind = plan[0]
        conv_w = self._get_conv_w(eval_and_alias=False)
        state_len = self.conv_kernel_size - 1

        if plan_kind == "6in1":
            packed_proj, _ = _trunk_packed(x, plan[1], rotated=rotated_qkv)
            packed_gates: Optional[mx.array] = None
            proj_dtype = packed_proj.dtype
        elif plan_kind == "4plus2":
            packed_proj, packed_gates = _trunk_packed(x, plan[1], plan[2], rotated=rotated_qkv)
            proj_dtype = packed_proj.dtype
        else:
            q_raw = self.wq(x)
            k_raw = self.wk(x)
            v_raw = self.wv(x)
            gate = self.wo_gate(x)
            decay_raw = self.w_decay(x)
            beta_flat = self.w_beta(x)
            packed_proj = None
            packed_gates = None
            proj_dtype = q_raw.dtype

        if cache is not None and cache.conv_state is not None:
            prev_conv_state = cache.conv_state
        else:
            prev_conv_state = mx.zeros((B, state_len, self.conv_dim), dtype=proj_dtype)

        if cache is not None and cache.ssm_state is not None:
            state = (
                cache.ssm_state
                if cache.ssm_state.dtype == mx.float32
                else cache.ssm_state.astype(mx.float32)
            )
        else:
            state = mx.zeros(
                (B, self.n_v_heads, self.v_head_dim, self.qk_head_dim),
                dtype=mx.float32,
            )

        hooks = get_nemochonk_kernels()
        # Preferred fast path: N9's 6-in-1 (or 4+2) gdp_fused_step with zero concat copies.
        if (
            hooks.gdp_fused_step is not None
            and _hooks_can_run_native(hooks)
            and proj_dtype in (mx.bfloat16, mx.float16)
            and self.qk_head_dim <= 256
        ):
            if packed_proj is None:
                packed_proj = mx.concatenate(
                    [q_raw, k_raw, v_raw, gate, decay_raw, beta_flat],
                    axis=-1,
                )
            fused_kwargs: dict[str, Any] = {
                "n_qk_heads": self.n_qk_heads,
                "n_v_heads": self.n_v_heads,
                "qk_head_dim": self.qk_head_dim,
                "v_head_dim": self.v_head_dim,
                "num_householder": self.num_householder,
                "eps": self.rms_norm_eps,
                "lower_bound": self.decay_lower_bound,
                "capture_rollback": capture_rollback,
            }
            if packed_gates is not None:
                fused_kwargs["packed_gates"] = packed_gates
            if _signed_h32(self.wo):
                fused_kwargs["output_signs"] = self.wo.hadamard_in_signs
            rows = tuple(r for r in _BOUNDARY_ROWS.get() if r < T) if cache is not None and B == 1 else ()
            if rows:
                fused_kwargs["boundary_rows"] = rows
            fused = hooks.gdp_fused_step(
                packed_proj,
                prev_conv_state,
                state,
                conv_w,
                self.A_log,
                self.dt_bias,
                self.o_norm,
                **fused_kwargs,
            )
            if cache is not None:
                # Native Metal outputs are freshly allocated contiguous buffers.
                cache.ssm_state = fused["s_out"]
                cache.conv_state = fused["conv_state_out"]
                cache.offset += T
                cache.boundaries = fused["boundaries"] if rows else {}
                if capture_rollback:
                    cache.ssm_snapshots = fused["state_snapshots"]
                    cache.conv_history = fused["conv_history"]
                    cache.last_step_tokens = T
                else:
                    cache.commit_rollback_window()
            if "rotated_out" in fused:
                return _trunk_linear(self.wo, fused["rotated_out"], rotated=True)
            return self.wo(fused["out"])

        if plan_kind == "6in1":
            assert packed_proj is not None
            c_qkv = self.conv_dim
            c_gate = c_qkv + self.output_dim
            c_dec = c_gate + self.n_v_heads
            mixed_qkv = packed_proj[:, :, :c_qkv]
            gate = packed_proj[:, :, c_qkv:c_gate]
            decay_raw = packed_proj[:, :, c_gate:c_dec]
            beta_flat = packed_proj[:, :, c_dec:]
        elif plan_kind == "4plus2":
            assert packed_proj is not None and packed_gates is not None
            c_qkv = self.conv_dim
            mixed_qkv = packed_proj[:, :, :c_qkv]
            gate = packed_proj[:, :, c_qkv : c_qkv + self.output_dim]
            decay_raw = packed_gates[:, :, : self.n_v_heads]
            beta_flat = packed_gates[:, :, self.n_v_heads :]
        else:
            mixed_qkv = mx.concatenate([q_raw, k_raw, v_raw], axis=-1)
        q, k, v = self._causal_conv1d_silu_split(
            mixed_qkv,
            conv_w,
            prev_conv_state,
            cache,
            capture_rollback=capture_rollback,
        )
        beta_raw = beta_flat.reshape(B, T, self.n_v_heads, self.num_householder)
        decay, beta = self._compute_gates(decay_raw, beta_raw)

        if (
            hooks.gdp_householder_h3 is not None
            and _hooks_can_run_native(hooks)
            and q.dtype in (mx.bfloat16, mx.float16)
            and self.qk_head_dim <= 256
        ):
            core_out, final_state, snapshots = hooks.gdp_householder_h3(
                state,
                q,
                k,
                v,
                decay,
                beta,
                l2_norm_qk=True,
                capture_snapshots=capture_rollback,
            )
        else:
            if hooks.gdp_householder_h3 is None and not _NEMOCHONK_REFERENCE_MODE:
                _record_native_decline("gdp_householder_reference", "Using reference GDP loop")
            core_out, final_state, snapshots = self._householder_recurrence_ref(
                q, k, v, decay, beta, state, capture_snapshots=capture_rollback
            )

        if cache is not None:
            cache.ssm_state = mx.contiguous(final_state)
            cache.offset += T
            if capture_rollback:
                cache.ssm_snapshots = snapshots
                cache.last_step_tokens = T
            else:
                cache.commit_rollback_window()

        if (
            hooks.gdp_gated_norm is not None
            and _hooks_can_run_native(hooks)
            and gate.dtype in (mx.bfloat16, mx.float16)
        ):
            normed = hooks.gdp_gated_norm(
                core_out, gate, self.o_norm, eps=self.rms_norm_eps
            ).reshape(B, T, self.output_dim)
        else:
            core_flat = core_out.reshape(B, T, self.output_dim).astype(x.dtype)
            normed = rms_norm_gated_mamba2(
                core_flat,
                gate,
                self.o_norm,
                eps=self.rms_norm_eps,
                group_size=self.v_head_dim,
            )
        return self.wo(normed)

    def _householder_recurrence_ref(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        decay: mx.array,
        beta: mx.array,
        state: mx.array,
        *,
        capture_snapshots: bool,
    ) -> tuple[mx.array, mx.array, Optional[mx.array]]:
        """Reference GDP recurrence taking linear FP32 ``decay = exp(log_decay)``."""
        B, T = q.shape[0], q.shape[1]
        H_v = self.n_v_heads
        H_k = self.n_qk_heads
        D_k = self.qk_head_dim
        scale = D_k ** -0.5

        qf = q.astype(mx.float32)
        qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6) * scale
        kf = k.astype(mx.float32)
        kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)
        vf = v.astype(mx.float32)

        if H_v != H_k:
            repeat = H_v // H_k
            qf = mx.repeat(qf, repeat, axis=2)
            kf = mx.repeat(kf, repeat, axis=2)

        decay_factor = decay.astype(mx.float32)  # [B, T, H_v] linear decay
        S = state
        outputs: list[mx.array] = []
        snaps: Optional[list[mx.array]] = [S] if capture_snapshots else None

        for t in range(T):
            # 1. Single per-token linear decay applied once before the Householder chain.
            S = S * decay_factor[:, t, :, None, None]
            # 2. H ordered Householder updates: S <- S + beta_h * (v_h - S k_h) k_h^T.
            for h in range(self.num_householder):
                kh = kf[:, t, :, h, :]  # [B, H_v, D_k]
                vh = vf[:, t, :, h, :]  # [B, H_v, D_v]
                bh = beta[:, t, :, h]  # [B, H_v]
                sk = mx.sum(S * kh[:, :, None, :], axis=-1)  # [B, H_v, D_v]
                delta = (vh - sk) * bh[:, :, None]
                S = S + delta[:, :, :, None] * kh[:, :, None, :]
            # 3. Scaled q read AFTER the final Householder update.
            qt = qf[:, t, :, :]  # [B, H_v, D_k]
            out_t = mx.sum(S * qt[:, :, None, :], axis=-1)  # [B, H_v, D_v]
            outputs.append(out_t)
            if snaps is not None:
                snaps.append(S)

        out = mx.stack(outputs, axis=1)  # [B, T, H_v, D_v]
        snapshots = mx.stack(snaps, axis=1) if snaps is not None else None
        return out, S, snapshots


# ---------------------------------------------------------------------------
# DSA Sparse MQA + FP8 Lightning Indexer
# ---------------------------------------------------------------------------


class NemoChonkDSAIndexer(nn.Module):
    """4-head d=128 FP8 Lightning indexer with Q-input and key LayerNorms."""

    def __init__(
        self,
        *,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        topk: int,
        norm_eps: float,
        fp8_indexer: bool,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.topk = int(topk)
        self.norm_eps = float(norm_eps)
        self.fp8_indexer = bool(fp8_indexer)
        self.weights_scale = (self.head_dim ** -0.5) * (self.n_heads ** -0.5)

        self.q_input_norm = nn.LayerNorm(self.hidden_size, eps=norm_eps)
        self.wq_b = nn.Linear(
            self.hidden_size, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=norm_eps)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[NemoChonkDSACache],
        *,
        offset: int | mx.array,
        q_positions: Optional[mx.array] = None,
    ) -> tuple[Optional[mx.array], mx.array]:
        """Compute top-k indices ``[B, T, K]`` (-1 padded) using tiled N9 selection when active."""
        B, T, _ = x.shape
        hooks = get_nemochonk_kernels()
        if q_positions is None:
            q_positions = (
                offset.astype(mx.int32) + mx.arange(T, dtype=mx.int32)
                if isinstance(offset, mx.array)
                else mx.arange(int(offset), int(offset) + T, dtype=mx.int32)
            )
        use_native_idx = (
            self.fp8_indexer
            and self.n_heads == 4
            and self.head_dim == 128
            and x.dtype in (mx.bfloat16, mx.float16)
            and _hooks_can_run_native(hooks)
            and hooks.dsa_indexer_q_quant is not None
            and hooks.dsa_indexer_k_norm_quant is not None
            and hooks.dsa_indexer_select_topk is not None
        )

        if use_native_idx:
            assert (
                hooks.dsa_indexer_q_quant is not None
                and hooks.dsa_indexer_k_norm_quant is not None
                and hooks.dsa_indexer_select_topk is not None
            )
            if hooks.dsa_layernorm is not None:
                q_in = hooks.dsa_layernorm(
                    x,
                    self.q_input_norm.weight,
                    self.q_input_norm.bias,
                    eps=float(self.q_input_norm.eps),
                )
            else:
                q_in = self.q_input_norm(x)
            q = self.wq_b(q_in).reshape(B, T, self.n_heads, self.head_dim)
            k_proj = self.wk(x)  # [B, T, 128]
            w_raw = self.weights_proj(x)  # [B, T, 4] (N9 folds q_scale & weights_scale)

            # Index contiguous inputs with [b, ...] for a batch view. A bare [b]
            # emits a gather, copying even the full indexer and KV caches.
            if B == 1:
                k_rows = hooks.dsa_indexer_k_norm_quant(
                    k_proj[0, ...],
                    self.k_norm.weight,
                    self.k_norm.bias,
                    eps=float(self.k_norm.eps),
                    amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR,
                )[None, :, :]
            else:
                k_rows = mx.stack(
                    [
                        hooks.dsa_indexer_k_norm_quant(
                            k_proj[b, ...],
                            self.k_norm.weight,
                            self.k_norm.bias,
                            eps=float(self.k_norm.eps),
                            amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR,
                        )
                        for b in range(B)
                    ],
                    axis=0,
                )

            if cache is not None:
                idx_buf, L = cache.append_indexer_rows(k_rows)
            else:
                idx_buf, L = k_rows, T

            topk_parts: list[mx.array] = []
            for b in range(B):
                q_fp8_b, w_scaled_b = hooks.dsa_indexer_q_quant(
                    q[b, ...],
                    w_raw[b, ...],
                    amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR,
                )
                topk_b = hooks.dsa_indexer_select_topk(
                    q_fp8_b,
                    w_scaled_b,
                    idx_buf[b, ...],
                    q_positions,
                    kv_len=L,
                    topk=self.topk,
                )
                topk_parts.append(topk_b)
            topk_indices = topk_parts[0][None, :, :] if B == 1 else mx.stack(topk_parts, axis=0)
            return None, topk_indices

        if not _NEMOCHONK_REFERENCE_MODE and hooks.dsa_indexer_select_topk is None:
            _record_native_decline("dsa_indexer_reference", "Using reference DSA indexer")

        q_in = self.q_input_norm(x)
        q = self.wq_b(q_in).reshape(B, T, self.n_heads, self.head_dim)
        k_new = self.k_norm(self.wk(x))
        weights = self.weights_proj(x).astype(mx.float32) * self.weights_scale

        if cache is not None:
            idx_buf, L = cache.append_indexer_k(k_new)
            active_idx = idx_buf if isinstance(offset, mx.array) else idx_buf[:, :L, :]
        elif self.fp8_indexer:
            active_idx = _pack_fp8_idx_rows_ref(k_new, self.head_dim)
            L = T
        else:
            active_idx = k_new
            L = T

        q_pos = q_positions[:, None]
        k_pos = mx.arange(L, dtype=mx.int32)[None, :]
        causal = k_pos <= q_pos  # [T, L]

        k_sel = min(self.topk, L)
        if k_sel >= L:
            all_idx = mx.broadcast_to(k_pos[None, :, :], (B, T, L))
            topk_indices = mx.where(causal[None, :, :], all_idx, mx.array(-1, dtype=mx.int32))
            return None, topk_indices

        if self.fp8_indexer:
            q_fp8, q_scales = quantize_fp8_e4m3_group(
                q, self.head_dim, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
            )
            qf = dequantize_fp8_e4m3_group(
                q_fp8, q_scales, group_size=self.head_dim, dtype=mx.float32
            )
            kf = _unpack_fp8_idx_rows(active_idx, self.head_dim)
        else:
            qf = q.astype(mx.float32)
            kf = active_idx.astype(mx.float32)

        # ReLU-weighted Lightning indexer score: sum_h w[b, t, h] * relu(q[b,t,h] . k[b,l])
        dots = mx.einsum("bthd,bld->bthl", qf, kf)
        scores = mx.sum(mx.maximum(dots, 0.0) * weights[:, :, :, None], axis=2)
        masked_scores = mx.where(
            causal[None, :, :], scores, mx.array(-float("inf"), dtype=mx.float32)
        )

        part = mx.argpartition(-masked_scores, kth=k_sel - 1, axis=-1)[:, :, :k_sel]
        part = part.astype(mx.int32)
        valid = part <= q_pos[None, :, :]
        topk_indices = mx.where(valid, part, mx.array(-1, dtype=mx.int32))
        return masked_scores, topk_indices


class NemoChonkDSAAttention(nn.Module):
    """Sparse MQA attention (16:1 heads, d=256, pure NoPE, FP8 KV + Lightning indexer)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        topk: int,
        index_n_heads: int,
        index_head_dim: int,
        index_norm_eps: float,
        fp8_indexer: bool,
        fp8_kv_cache: bool,
        has_indexer: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.topk = int(topk)
        self.fp8_indexer = bool(fp8_indexer)
        self.fp8_kv_cache = bool(fp8_kv_cache)
        self.kv_group_size = min(128, self.head_dim)
        self.scale = self.head_dim ** -0.5

        self.wq = nn.Linear(self.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(self.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, self.hidden_size, bias=False)

        self.indexer: Optional[NemoChonkDSAIndexer] = (
            NemoChonkDSAIndexer(
                hidden_size=self.hidden_size,
                n_heads=index_n_heads,
                head_dim=index_head_dim,
                topk=topk,
                norm_eps=index_norm_eps,
                fp8_indexer=fp8_indexer,
            )
            if has_indexer
            else None
        )
        self._pack_box = _PackBox()

    def _get_packed_qkv(self, *, eval_and_alias: bool = False) -> Optional[tuple[Any, ...]]:
        projs = (self.wq, self.wk, self.wv)
        key = _linear_group_key(projs)
        if self._pack_box.key == key:
            return self._pack_box.plan
        spec3 = _try_pack_linears(projs, eval_and_alias=eval_and_alias)
        if eval_and_alias:
            key = _linear_group_key(projs)
        self._pack_box.key = key
        self._pack_box.plan = spec3
        return spec3

    def pack_fused_projections(self, *, eval_and_alias: bool = True) -> bool:
        """Pack matched DSA Q/K/V projections with zero steady-state RAM overhead."""
        return self._get_packed_qkv(eval_and_alias=eval_and_alias) is not None

    @property
    def _mtplx_packed_arrays(self) -> tuple[mx.array, ...]:
        return self._pack_box.collect_arrays()

    def __call__(
        self,
        x: mx.array,
        cache: Optional[NemoChonkDSACache] = None,
        *,
        shared_topk_indices: Optional[mx.array] = None,
        rotated_qkv: Any = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        B, T, _ = x.shape
        offset: int | mx.array = (
            cache._offset_arr
            if (cache is not None and cache._offset_arr is not None)
            else (cache.offset if cache is not None else 0)
        )

        qkv_spec = self._get_packed_qkv(eval_and_alias=False)
        if qkv_spec is not None:
            qkv, _ = _trunk_packed(x, qkv_spec, rotated=rotated_qkv)
            q_dim = self.n_heads * self.head_dim
            kv_dim = self.n_kv_heads * self.head_dim
            q = qkv[:, :, :q_dim].reshape(B, T, self.n_heads, self.head_dim)
            k_new = qkv[:, :, q_dim : q_dim + kv_dim]
            v_new = qkv[:, :, q_dim + kv_dim :]
        else:
            q = self.wq(x).reshape(B, T, self.n_heads, self.head_dim)
            k_new = self.wk(x).reshape(B, T, self.n_kv_heads * self.head_dim)
            v_new = self.wv(x).reshape(B, T, self.n_kv_heads * self.head_dim)

        hooks = get_nemochonk_kernels()
        use_native_mqa = (
            hooks.dsa_sparse_mqa_attend is not None
            and _hooks_can_run_native(hooks)
            and self.n_heads == 16
            and self.n_kv_heads == 1
            and self.head_dim == 256
            and q.dtype in (mx.bfloat16, mx.float16)
        )
        prepared_q = None
        if (
            use_native_mqa and hooks.dsa_prepare_qkv is not None
            and qkv_spec is not None and B == 1 and 0 < T <= 16
            and cache is not None and cache.fp8_kv_cache and self.fp8_kv_cache
            and cache.kv_group_size == 128 and cache.head_dim == 256
            and isinstance(offset, mx.array) and offset.shape == () and offset.dtype == mx.int32
        ):
            prepared_q, rows, q_positions, next_offset = hooks.dsa_prepare_qkv(
                qkv, offset, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
            )
        else:
            q_positions = (
                offset.astype(mx.int32) + mx.arange(T, dtype=mx.int32)
                if isinstance(offset, mx.array)
                else mx.arange(int(offset), int(offset) + T, dtype=mx.int32)
            )

        # The index and KV rows must both be written at the old device offset.
        topk_indices = shared_topk_indices
        if self.indexer is not None:
            _, topk_indices = self.indexer(x, cache, offset=offset, q_positions=q_positions)
        if prepared_q is not None:
            assert cache is not None
            kv_buf, L = cache._append_tensor_kv_rows(rows, next_offset)
        elif cache is not None:
            kv_buf, L = cache.append_kv(k_new, v_new)
        elif self.fp8_kv_cache:
            if (
                hooks.dsa_kv_fp8_quant is not None
                and _hooks_can_run_native(hooks)
                and self.head_dim == 256
                and self.kv_group_size == 128
                and k_new.dtype in (mx.bfloat16, mx.float16)
            ):
                kv_buf = (
                    hooks.dsa_kv_fp8_quant(
                        k_new[0], v_new[0], amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
                    )[None, :, :]
                    if B == 1
                    else mx.stack(
                        [
                            hooks.dsa_kv_fp8_quant(
                                k_new[b], v_new[b], amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
                            )
                            for b in range(B)
                        ],
                        axis=0,
                    )
                )
            else:
                kv_buf = _pack_fp8_kv_rows_ref(k_new, v_new, self.kv_group_size)
            L = T
        else:
            kv_buf = mx.concatenate([k_new, v_new], axis=-1)
            L = T

        if use_native_mqa:
            assert hooks.dsa_sparse_mqa_attend is not None
            out_parts: list[mx.array] = []
            for b in range(B):
                tk_b = (
                    topk_indices[b, ...]
                    if (topk_indices is not None and L > self.topk)
                    else None
                )
                out_b = hooks.dsa_sparse_mqa_attend(
                    prepared_q if prepared_q is not None else q[b],
                    kv_buf[b, ...],
                    q_positions,
                    topk_indices=tk_b,
                    kv_len=L,
                    kv_is_fp8=self.fp8_kv_cache,
                    softmax_scale=self.scale,
                )
                out_parts.append(out_b)
            attn_out = out_parts[0][None, :, :, :] if B == 1 else mx.stack(out_parts, axis=0)
        else:
            if not _NEMOCHONK_REFERENCE_MODE and hooks.dsa_sparse_mqa_attend is None:
                _record_native_decline("dsa_mqa_reference", "Using reference DSA MQA")
            active_kv = kv_buf if isinstance(offset, mx.array) else kv_buf[:, :L, :]
            if self.fp8_kv_cache:
                k_f, v_f = _unpack_fp8_kv_rows(active_kv, self.head_dim, self.kv_group_size)
            else:
                d_tot = self.n_kv_heads * self.head_dim
                k_f = active_kv[:, :, :d_tot].astype(mx.float32)
                v_f = active_kv[:, :, d_tot:].astype(mx.float32)

            qf = q.astype(mx.float32)  # [B, T, H_q, D]
            if topk_indices is None or L <= self.topk:
                # Dense causal NoPE MQA (exact match when all causal rows fit in topk).
                kf_4d = k_f.reshape(B, L, self.n_kv_heads, self.head_dim)
                vf_4d = v_f.reshape(B, L, self.n_kv_heads, self.head_dim)
                q_pos = q_positions[:, None]
                k_pos = mx.arange(L, dtype=mx.int32)[None, :]
                if self.n_kv_heads == 1:
                    scores = mx.einsum("bthd,bld->bhtl", qf, k_f) * self.scale
                    mask = k_pos <= q_pos
                    scores = mx.where(mask[None, None, :, :], scores, mx.array(-1e30, dtype=mx.float32))
                    probs = mx.softmax(scores, axis=-1)
                    attn_out = mx.einsum("bhtl,bld->bthd", probs, v_f).astype(x.dtype)
                else:
                    repeat = self.n_heads // self.n_kv_heads
                    kf_r = mx.repeat(kf_4d, repeat, axis=2)
                    vf_r = mx.repeat(vf_4d, repeat, axis=2)
                    scores = mx.einsum("bthd,blhd->bhtl", qf, kf_r) * self.scale
                    scores = mx.where(
                        (k_pos <= q_pos)[None, None, :, :],
                        scores,
                        mx.array(-1e30, dtype=mx.float32),
                    )
                    probs = mx.softmax(scores, axis=-1)
                    attn_out = mx.einsum("bhtl,blhd->bthd", probs, vf_r).astype(x.dtype)
            else:
                # Sparse top-k gather MQA (handles arbitrary context lengths > topk).
                safe_idx = mx.maximum(topk_indices, 0)  # [B, T, K]
                valid_mask = topk_indices >= 0  # [B, T, K]
                batch_ids = mx.arange(B, dtype=mx.int32)[:, None, None]
                k_sel = k_f[batch_ids, safe_idx]  # [B, T, K, D]
                v_sel = v_f[batch_ids, safe_idx]  # [B, T, K, D]
                scores = mx.einsum("bthd,btkd->bthk", qf, k_sel) * self.scale
                scores = mx.where(
                    valid_mask[:, :, None, :],
                    scores,
                    mx.array(-1e30, dtype=mx.float32),
                )
                probs = mx.softmax(scores, axis=-1)
                attn_out = mx.einsum("bthk,btkd->bthd", probs, v_sel).astype(x.dtype)

        return _trunk_linear(self.wo, attn_out.reshape(B, T, self.n_heads * self.head_dim)), topk_indices


# ---------------------------------------------------------------------------
# Dense FFN and Shortcut Latent MoE (MXFP4 + Affine/Hadamard + Dense)
# ---------------------------------------------------------------------------


class NemoChonkDenseFFN(nn.Module):
    """Non-gated clamped squared-ReLU feed-forward block (3072 -> 12288 -> 3072)."""

    def __init__(self, hidden_size: int, intermediate_size: int, clamp_scale: float = 16.0):
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = _trunk_linear(self.w1, x)
        down = self.w2
        if self.clamp_scale == 16.0 and _signed_h32(down):
            if _one_read(down, h) and nemochonk_trunk.in_bytes(h.dtype, down.bits):
                squared, = nemochonk_trunk.turn((h, down.hadamard_in_signs, down.bits), square=True)
                return _trunk_linear(down, squared, rotated=True)
            hooks = get_nemochonk_kernels()
            if (
                hooks.clamped_relu2_h32 is not None
                and _hooks_can_run_native(hooks)
                and h.dtype in (mx.bfloat16, mx.float16)
            ):
                rotated = hooks.clamped_relu2_h32(h, down.hadamard_in_signs)
                return _trunk_linear(down, rotated, rotated=True)
        return down(clamped_relu2(h, self.clamp_scale))


class NemoChonkSwitchLinear(nn.Module):
    """Stacked expert linear supporting dense BF16/FP16, native MXFP4, and affine quants.

    Exposes ``weight``, ``scales``, ``group_size``, ``bits``, ``mode`` when quantized so
    ``mtplx.quant_hadamard.install_hadamard_wrappers`` recognizes and wraps it cleanly
    for online ``H32_in`` rotated packs.
    """

    def __init__(
        self,
        num_experts: int,
        input_dims: int,
        output_dims: int,
        *,
        experts_format: str = "mxfp4",
        bits: int = 4,
        group_size: int = 32,
        dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        self.experts_format = str(experts_format)

        if self.experts_format == "mxfp4":
            self.mode = "mxfp4"
            self.bits = 4
            self.group_size = 32
            self.weight = mx.zeros(
                (self.num_experts, self.output_dims, self.input_dims // 8),
                dtype=mx.uint32,
            )
            self.scales = mx.full(
                (self.num_experts, self.output_dims, self.input_dims // 32),
                127,
                dtype=mx.uint8,
            )
        elif self.experts_format == "affine":
            self.mode = "affine"
            self.bits = int(bits)
            self.group_size = int(group_size)
            packed_cols = (self.input_dims * self.bits) // 32
            self.weight = mx.zeros(
                (self.num_experts, self.output_dims, packed_cols),
                dtype=mx.uint32,
            )
            self.scales = mx.ones(
                (self.num_experts, self.output_dims, self.input_dims // self.group_size),
                dtype=dtype,
            )
            self.biases = mx.zeros(
                (self.num_experts, self.output_dims, self.input_dims // self.group_size),
                dtype=dtype,
            )
        else:
            self.mode = "dense"
            self.bits = 16
            self.group_size = 0
            self.weight = mx.zeros(
                (self.num_experts, self.output_dims, self.input_dims),
                dtype=dtype,
            )

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        sorted_indices: bool = False,
        *,
        lhs_indices: Optional[mx.array] = None,
    ) -> mx.array:
        if self.mode == "dense":
            # mx.gather_mm expects rhs shape [E, K, N].
            return mx.gather_mm(
                x,
                self.weight.swapaxes(-1, -2),
                lhs_indices=lhs_indices,
                rhs_indices=indices,
                sorted_indices=sorted_indices,
            )
        if self.weight.ndim == 4:
            # Stored for the native kernels, so they do the plain multiply too.
            from mtplx.kernels import nemochonk_moe as kernels

            rows = x.reshape(-1, self.input_dims)
            if lhs_indices is not None:
                rows = rows[lhs_indices.reshape(-1)]
            ids = indices.reshape(rows.shape[0], -1).astype(mx.int32)
            out = (
                kernels.moe_mxfp4_up_act(rows, self.weight, self.scales, ids, apply_act=False)
                if self.weight.shape[-1] == 4
                else kernels.moe_mxfp4_down(rows, self.weight, self.scales, ids)
            )
            return out.reshape(*indices.shape, 1, self.output_dims)
        biases = self.get("biases") if self.mode == "affine" else None
        return moe_sorted_gather.gather_qmm(
            x,
            self.weight,
            self.scales,
            biases,
            lhs_indices=lhs_indices,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )


class NemoChonkLatentMoE(nn.Module):
    """Shortcut Latent MoE with exact post-aggregation learned latent RMSNorm.

    Verified execution order:
    1. Router logits in FP32 -> sigmoid scores -> top-k selection using
       ``scores + router_biases`` (``score`` space) or ``logits + router_biases``
       (``logit`` space) -> unbiased sigmoid weights normalized to sum=1, scaled
       by ``routed_scale`` (3.16).
    2. Parallel latent down-projection ``z = W_down(down_proj_input)`` (3072->768).
    3. Routed experts ``768 -> 4096 (clamped_relu2) -> 768``, weighted sum over top-10.
    4. Learned latent RMSNorm ``routed_expert_norm`` [768] AFTER aggregation.
    5. Up-projection ``W_up`` (768->3072).
    6. Shared expert reads post-attention ``ffn_input`` (``u``) separately; outputs sum.
    """

    def __init__(
        self,
        args: ModelArgs,
        *,
        uses_wide_residual: bool = True,
        has_shortcut: bool = True,
    ):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.latent_dim = args.moe_latent_dim
        self.num_experts = args.moe_num_experts
        self.top_k = args.moe_num_experts_per_tok
        self.routed_scale = float(args.moe_routed_scale)
        self.clamp_scale = float(args.squared_relu_tanh_clamp_scale)
        self.router_bias_space = args.moe_router_bias_space
        self.has_shortcut = bool(has_shortcut)

        self.shortcut_wide_residual: Optional[WideResidualReadout] = (
            WideResidualReadout(args.num_residual_streams)
            if (uses_wide_residual and has_shortcut)
            else None
        )
        self.shortcut_norm: Optional[nn.RMSNorm] = (
            nn.RMSNorm(self.hidden_size, eps=args.rms_norm_eps)
            if has_shortcut
            else None
        )

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.router_biases: Optional[mx.array] = (
            mx.zeros((self.num_experts,), dtype=mx.float32)
            if args.moe_use_load_balancing_bias
            else None
        )
        self.routed_expert_down_proj = nn.Linear(
            self.hidden_size, self.latent_dim, bias=False
        )
        self.routed_expert_norm: Optional[nn.RMSNorm] = (
            nn.RMSNorm(self.latent_dim, eps=args.rms_norm_eps)
            if args.moe_latent_rms_norm
            else None
        )
        self.routed_expert_up_proj = nn.Linear(
            self.latent_dim, self.hidden_size, bias=False
        )

        self.w1 = NemoChonkSwitchLinear(
            self.num_experts,
            self.latent_dim,
            args.moe_expert_hidden_dim,
            experts_format=args.moe_experts_format,
        )
        self.w2 = NemoChonkSwitchLinear(
            self.num_experts,
            args.moe_expert_hidden_dim,
            self.latent_dim,
            experts_format=args.moe_experts_format,
        )
        self.shared_experts = NemoChonkDenseFFN(
            self.hidden_size,
            args.moe_expert_hidden_dim * args.moe_num_shared_experts,
            clamp_scale=self.clamp_scale,
        )
        # Set when the pack does not fit in memory: mtplx.expert_stream.LayerExperts.
        self.stream: Any = None

    def _route(
        self, router_input: mx.array, *, paired: bool = False
    ) -> tuple[mx.array, mx.array] | tuple[mx.array, mx.array, tuple[mx.array, ...]]:
        # Force FP32 router logits and bias arithmetic to match training numerics.
        hooks = get_nemochonk_kernels()
        if isinstance(self.gate, nn.Linear):
            n_rows = int(router_input.size) // max(1, int(router_input.shape[-1]))
            if (
                hooks.moe_router_logits_f32 is not None
                and _hooks_can_run_native(hooks)
                and self.gate.weight.dtype in (mx.bfloat16, mx.float16)
                and n_rows <= 32
            ):
                logits = hooks.moe_router_logits_f32(router_input, self.gate.weight)
            else:
                logits = router_input.astype(mx.float32) @ self.gate.weight.astype(mx.float32).T
        else:
            logits = self.gate(router_input).astype(mx.float32)
        k = min(self.top_k, self.num_experts)
        if hooks.moe_router_topk is not None and _hooks_can_run_native(hooks):
            # The native expert worklist consumes the router's int32 IDs directly.
            return hooks.moe_router_topk(
                logits,
                self.router_biases,
                top_k=k,
                routed_scale=self.routed_scale,
                bias_space=self.router_bias_space,
                **({"paired": True} if paired else {}),
            )
        if not _NEMOCHONK_REFERENCE_MODE and hooks.moe_router_topk is None:
            _record_native_decline("moe_router_reference", "Using reference MoE router top-k")
        scores = mx.sigmoid(logits)
        if self.router_biases is not None:
            bias = self.router_biases.astype(mx.float32)
            keys = (logits + bias) if self.router_bias_space == "logit" else (scores + bias)
        else:
            keys = scores
        topk_ids = mx.argpartition(-keys, kth=k - 1, axis=-1)[..., :k].astype(mx.uint32)
        topk_scores = mx.take_along_axis(scores, topk_ids, axis=-1)
        denom = mx.maximum(mx.sum(topk_scores, axis=-1, keepdims=True), 1e-20)
        topk_weights = (topk_scores / denom) * self.routed_scale
        return topk_ids, topk_weights

    def route_from(self, streams: mx.array) -> tuple:
        """The experts this layer would pick if ``streams`` were the state it reads."""
        read = self.shortcut_wide_residual.read_normed(streams, self.shortcut_norm)
        return self._route(read.reshape(-1, read.shape[-1]), paired=True)

    def __call__(
        self,
        ffn_input: mx.array,
        router_input: mx.array,
        down_proj_input: Optional[mx.array] = None,
    ) -> mx.array:
        routed, shared = self.project_branches(ffn_input, router_input, down_proj_input)
        return routed + shared

    def project_branches(
        self, ffn_input: mx.array, router_input: mx.array, down_proj_input: Optional[mx.array] = None,
        *, rotated_down: Any = None, ahead: Any = None,
    ) -> tuple[mx.array, mx.array]:
        B, T, D = ffn_input.shape
        N = B * T
        dp_in = router_input if down_proj_input is None else down_proj_input

        r_flat = router_input.reshape(N, D)
        down = self.routed_expert_down_proj
        z = _trunk_linear(
            down, dp_in if rotated_down is None else rotated_down, rotated=rotated_down is not None
        ).reshape(N, -1)

        hooks = get_nemochonk_kernels()
        used_fused_norm = False
        up = self.routed_expert_up_proj
        rotate = False
        if self.stream is not None:
            if ahead is None:
                ahead = self.stream.begin(self._route(r_flat, paired=True))
            shared_out = self.shared_experts(ffn_input)
            rotate = ahead.fused and self.latent_dim == 768 and _signed_h32(up)
            routed_sum = self.stream.finish(
                z, ahead, self.routed_expert_norm.weight, eps=float(self.routed_expert_norm.eps),
                clamp_scale=self.clamp_scale, output_signs=up.hadamard_in_signs if rotate else None,
                after=(shared_out,),
            )
            return _trunk_linear(up, routed_sum.reshape(B, T, -1), rotated=rotate), shared_out
        if (
            hooks.moe_mxfp4_latent_forward is not None
            and _hooks_can_run_native(hooks)
            and isinstance(self.w1, NemoChonkSwitchLinear)
            and isinstance(self.w2, NemoChonkSwitchLinear)
            and self.w1.mode == "mxfp4"
            and self.w2.mode == "mxfp4"
            and self.routed_expert_norm is not None
            and z.dtype in (mx.bfloat16, mx.float16)
        ):
            # N9 moe_mxfp4_latent_forward ALREADY runs moe_weighted_sum_rmsnorm!
            route = self._route(r_flat, paired=True)
            rotate = len(route) == 3 and self.latent_dim == 768 and _signed_h32(up)
            routed_sum = hooks.moe_mxfp4_latent_forward(
                z,
                self.w1.weight,
                self.w1.scales,
                self.w2.weight,
                self.w2.scales,
                route[0],
                route[1],
                self.routed_expert_norm.weight,
                clamp_scale=self.clamp_scale,
                round_clamped_io=True,
                eps=float(self.routed_expert_norm.eps),
                **({"worklist": route[2]} if len(route) == 3 else {}),
                **({"output_signs": up.hadamard_in_signs} if rotate else {}),
            )
            used_fused_norm = True
        else:
            if (
                not _NEMOCHONK_REFERENCE_MODE
                and isinstance(self.w1, NemoChonkSwitchLinear)
                and self.w1.mode == "mxfp4"
                and hooks.moe_mxfp4_latent_forward is None
            ):
                _record_native_decline("moe_mxfp4_reference", "Using reference MXFP4 MoE path")
            topk_ids, topk_weights = self._route(r_flat)
            topk_ids = topk_ids.astype(mx.uint32)
            # Route wide batches (N * top_k >= 64) through expert-sorted gather_qmm/gather_mm
            # so Hadamard/affine/MXFP4/dense MoE packs all unlock NAX tiled throughput!
            k_active = int(topk_ids.shape[-1])
            can_sorted = (
                (N * k_active) >= 64
                and isinstance(self.w1, NemoChonkSwitchLinear)
                and isinstance(self.w2, NemoChonkSwitchLinear)
            )
            if can_sorted:
                flat_ids = topk_ids.reshape(-1)
                order = mx.argsort(flat_ids)
                inv_order = mx.argsort(order)
                sorted_ids = flat_ids[order]
                row_map = (order // k_active).astype(mx.uint32)
                h1 = self.w1(
                    z[:, None, None, :],
                    sorted_ids,
                    sorted_indices=True,
                    lhs_indices=row_map,
                )
                act = clamped_relu2(h1, self.clamp_scale)
                h2_sorted = self.w2(act, sorted_ids, sorted_indices=True)
                h2 = h2_sorted[inv_order].reshape(N, k_active, int(z.shape[-1]))
            else:
                # [N, 1, 1, D_lat] -> [N, K, 1, I] -> [N, K, 1, D_lat]
                h1 = self.w1(z[:, None, None, :], topk_ids)
                act = clamped_relu2(h1, self.clamp_scale)
                h2 = self.w2(act, topk_ids)[:, :, 0, :]  # [N, K, D_lat]
            if (
                self.routed_expert_norm is not None
                and hooks.moe_weighted_sum_rmsnorm is not None
                and _hooks_can_run_native(hooks)
                and h2.dtype in (mx.bfloat16, mx.float16)
            ):
                routed_sum = hooks.moe_weighted_sum_rmsnorm(
                    h2,
                    topk_weights,
                    self.routed_expert_norm.weight,
                    eps=float(self.routed_expert_norm.eps),
                )
                used_fused_norm = True
            else:
                routed_sum = mx.sum(
                    h2.astype(mx.float32) * topk_weights[:, :, None], axis=1
                ).astype(z.dtype)

        # EXACT VERIFIED ORDER: learned latent RMSNorm AFTER weighted aggregation
        # (skipped when N9 moe_mxfp4_latent_forward already applied it).
        if self.routed_expert_norm is not None and not used_fused_norm:
            routed_sum = self.routed_expert_norm(routed_sum)
        routed_out = _trunk_linear(up, routed_sum.reshape(B, T, -1), rotated=rotate)

        # Shared expert reads post-attention normalized ffn_input separately.
        shared_out = self.shared_experts(ffn_input)
        return routed_out, shared_out


# ---------------------------------------------------------------------------
# Logical Decoder Block (Wide Residual + Mixer + Optional Shortcut MoE / Dense)
# ---------------------------------------------------------------------------


class NemoChonkBlock(nn.Module):
    """One logical NemoChonk block: wide-residual mixer (GDP or DSA) + optional FFN."""

    def __init__(self, args: ModelArgs, spec: NemoChonkBlockSpec):
        super().__init__()
        self.spec = spec
        self.block_idx = spec.block_idx
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(
            args.num_residual_streams, max_forget=args.wide_residual_max_forget
        )

        if spec.mixer_type == "gdp":
            self.self_attn: NemoChonkGDPAttention | NemoChonkDSAAttention = (
                NemoChonkGDPAttention(args)
            )
        else:
            self.self_attn = NemoChonkDSAAttention(
                hidden_size=args.hidden_size,
                n_heads=args.num_attention_heads,
                n_kv_heads=args.num_key_value_heads,
                head_dim=args.head_dim,
                topk=args.dsa_topk,
                index_n_heads=args.dsa_index_n_heads,
                index_head_dim=args.dsa_index_head_dim,
                index_norm_eps=args.dsa_norm_eps,
                fp8_indexer=args.dsa_fp8_indexer,
                fp8_kv_cache=args.dsa_fp8_kv_cache,
                has_indexer=spec.has_indexer,
            )

        self.post_attention_layernorm: Optional[nn.RMSNorm] = None
        self.ffn_wide_residual: Optional[WideResidualConnection] = None
        self.mlp: Optional[NemoChonkDenseFFN | NemoChonkLatentMoE] = None
        if spec.ffn_type != "none":
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(
                args.num_residual_streams, max_forget=args.wide_residual_max_forget
            )
            if spec.ffn_type == "moe":
                self.mlp = NemoChonkLatentMoE(
                    args,
                    uses_wide_residual=True,
                    has_shortcut=spec.is_shortcut_moe,
                )
            else:
                self.mlp = NemoChonkDenseFFN(
                    args.hidden_size,
                    args.intermediate_size,
                    clamp_scale=args.squared_relu_tanh_clamp_scale,
                )

    def _forward_core(
        self,
        streams: mx.array,
        cache: Optional[NemoChonkGDPCache | NemoChonkDSACache] = None,
        *,
        capture_rollback: bool = False,
        shared_topk_indices: Optional[mx.array] = None,
        precomputed_attn_in: Optional[mx.array] = None,
        next_readout: Optional[WideResidualReadout] = None,
        next_norm: Optional[nn.RMSNorm] = None,
        precomputed_shortcut_in: Optional[mx.array] = None,
        next_shortcut: Optional[NemoChonkLatentMoE] = None,
    ) -> tuple[mx.array, Optional[mx.array], tuple[Optional[mx.array], Optional[mx.array]]]:
        # Both inputs must come from the streams before this block's attention write.
        shortcut_in = precomputed_shortcut_in
        if precomputed_attn_in is not None:
            attn_in = precomputed_attn_in
            if (
                shortcut_in is None
                and isinstance(self.mlp, NemoChonkLatentMoE)
                and self.mlp.has_shortcut
            ):
                assert self.mlp.shortcut_wide_residual is not None
                assert self.mlp.shortcut_norm is not None
                shortcut_in = self.mlp.shortcut_wide_residual.read_normed(
                    streams, self.mlp.shortcut_norm
                )
        elif isinstance(self.mlp, NemoChonkLatentMoE) and self.mlp.has_shortcut:
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            hooks = get_nemochonk_kernels()
            if (
                hooks.wide_residual_read2_norm is not None
                and _hooks_can_run_native(hooks)
                and streams.dtype in (mx.bfloat16, mx.float16)
                and float(self.input_layernorm.eps) == float(self.mlp.shortcut_norm.eps)
            ):
                attn_in, shortcut_in = hooks.wide_residual_read2_norm(
                    streams,
                    self.attention_wide_residual.read_logit,
                    self.mlp.shortcut_wide_residual.read_logit,
                    self.input_layernorm.weight,
                    self.mlp.shortcut_norm.weight,
                    eps=float(self.input_layernorm.eps),
                    round_factors=True,
                )
            else:
                attn_in = self.attention_wide_residual.read_normed(
                    streams, self.input_layernorm
                )
                shortcut_in = self.mlp.shortcut_wide_residual.read_normed(
                    streams, self.mlp.shortcut_norm
                )
        else:
            attn_in = self.attention_wide_residual.read_normed(
                streams, self.input_layernorm
            )

        # Streamed experts: route now, so the SSD reads run behind the attention.
        ahead = None
        if shortcut_in is not None and isinstance(self.mlp, NemoChonkLatentMoE) and self.mlp.stream is not None:
            router_in = shortcut_in.reshape(-1, shortcut_in.shape[-1])
            ahead = self.mlp.stream.begin(self.mlp._route(router_in, paired=True), streams)
            if ahead.asked is not None:
                attn_in = mx.depends(attn_in, ahead.asked)

        # Only the packed mixer and latent projection use the rotated copies.
        # Gates, sparse indexing, routing and taps still see the original bits.
        rotated_qkv = rotated_down = None
        if (
            shortcut_in is not None and isinstance(self.mlp, NemoChonkLatentMoE)
            and attn_in.shape == shortcut_in.shape and attn_in.dtype == shortcut_in.dtype
            and attn_in.shape[-1] == 3072 and 0 < attn_in.size <= nemochonk_trunk.BYTE_ROWS * 3072
            and attn_in.dtype in (mx.bfloat16, mx.float16)
            and self.self_attn._pack_box.plan is not None
            and self.self_attn._pack_box.plan[0] != "unpacked"
            and _signed_h32(self.self_attn.wq) and _signed_h32(self.mlp.routed_expert_down_proj)
            and not _NEMOCHONK_REFERENCE_MODE and _gpu_metal_active()
        ):
            first, second = self.self_attn.wq, self.mlp.routed_expert_down_proj
            pair = (attn_in, first.hadamard_in_signs, first.bits), (shortcut_in, second.hadamard_in_signs, second.bits)
            one_read = _one_read(first, attn_in) and _one_read(second, shortcut_in)
            rotated_qkv, rotated_down = nemochonk_trunk.rotate_pair(*pair) if one_read else fwht32_pair(*pair[0][:2], *pair[1][:2])

        out_topk: Optional[mx.array] = shared_topk_indices
        if isinstance(self.self_attn, NemoChonkGDPAttention):
            gdp_cache = cache if isinstance(cache, NemoChonkGDPCache) else None
            attn_out = self.self_attn(
                attn_in, cache=gdp_cache, capture_rollback=capture_rollback, rotated_qkv=rotated_qkv
            )
        else:
            dsa_cache = cache if isinstance(cache, NemoChonkDSACache) else None
            attn_out, out_topk = self.self_attn(
                attn_in, cache=dsa_cache, shared_topk_indices=shared_topk_indices, rotated_qkv=rotated_qkv
            )

        shared_update = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            # Single-pass fused attention writeback + FFN pre-norm read.
            streams, ffn_in = self.attention_wide_residual.write_read_norm(
                streams, attn_out, self.ffn_wide_residual, self.post_attention_layernorm
            )
            if isinstance(self.mlp, NemoChonkLatentMoE):
                routed_in = shortcut_in if shortcut_in is not None else ffn_in
                if next_shortcut is not None or rotated_down is not None or ahead is not None:
                    ffn_out, shared_update = self.mlp.project_branches(
                        ffn_in, routed_in, rotated_down=rotated_down, ahead=ahead
                    )
                else:
                    ffn_out = self.mlp(ffn_in, routed_in)
            else:
                ffn_out = self.mlp(ffn_in)
            writer, update = self.ffn_wide_residual, ffn_out
        else:
            writer, update = self.attention_wide_residual, attn_out

        if next_readout is None or next_norm is None:
            if shared_update is not None:
                update = update + shared_update
            return writer.write(streams, update), out_topk, (None, None)
        if next_shortcut is not None or shared_update is not None:
            shortcut = None
            if next_shortcut is not None:
                read = next_shortcut.shortcut_wide_residual
                norm = next_shortcut.shortcut_norm
                assert read is not None and norm is not None
                if norm.eps == next_norm.eps:
                    shortcut = (read.read_logit, norm.weight)
            hooks = get_nemochonk_kernels()
            if (
                hooks.wide_residual_write_read_norm is not None
                and _hooks_can_run_native(hooks)
                and streams.dtype in (mx.bfloat16, mx.float16)
                and (next_shortcut is None or shortcut is not None)
            ):
                outputs = hooks.wide_residual_write_read_norm(
                    streams, update, writer.write_logit, writer.retention_logit,
                    next_readout.read_logit, next_norm.weight,
                    max_forget=writer.max_forget, eps=next_norm.eps,
                    shortcut=shortcut, shared_update=shared_update,
                )
                return outputs[0], out_topk, (outputs[1], outputs[2] if shortcut is not None else None)
        if shared_update is not None:
            update = update + shared_update
        streams, attn = writer.write_read_norm(streams, update, next_readout, next_norm)
        return streams, out_topk, (attn, None)

    def __call__(
        self,
        streams: mx.array,
        cache: Optional[NemoChonkGDPCache | NemoChonkDSACache] = None,
        *,
        capture_rollback: bool = False,
        shared_topk_indices: Optional[mx.array] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        streams, out_topk, _ = self._forward_core(
            streams,
            cache=cache,
            capture_rollback=capture_rollback,
            shared_topk_indices=shared_topk_indices,
        )
        return streams, out_topk


# ---------------------------------------------------------------------------
# 1-Layer Sequential MoE+DSA MTP Head (depth=3)
# ---------------------------------------------------------------------------


class NemoChonkMTPDecoderLayer(nn.Module):
    """Single-residual-stream DSA MQA + Shortcut Latent MoE block for MTP."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.has_shortcut = bool(args.mtp_shortcut_moe)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.self_attn = NemoChonkDSAAttention(
            hidden_size=args.hidden_size,
            n_heads=args.num_attention_heads,
            n_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            topk=args.mtp_dsa_topk,
            index_n_heads=args.mtp_dsa_index_n_heads,
            index_head_dim=args.mtp_dsa_index_head_dim,
            index_norm_eps=args.mtp_dsa_norm_eps,
            fp8_indexer=args.mtp_dsa_fp8_indexer,
            fp8_kv_cache=args.mtp_dsa_fp8_kv_cache,
            has_indexer=True,
        )
        if args.mtp_is_moe:
            self.mlp: NemoChonkLatentMoE | NemoChonkDenseFFN = NemoChonkLatentMoE(
                args,
                uses_wide_residual=False,
                has_shortcut=self.has_shortcut,
            )
        else:
            self.mlp = NemoChonkDenseFFN(
                args.hidden_size,
                args.intermediate_size,
                clamp_scale=args.squared_relu_tanh_clamp_scale,
            )

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[NemoChonkDSACache] = None,
    ) -> mx.array:
        residual = hidden_states
        normed_attn = self.input_layernorm(residual)
        shortcut_in = residual if self.has_shortcut else None
        attn_out, _ = self.self_attn(normed_attn, cache=cache)
        residual = residual + attn_out
        normed_ffn = self.post_attention_layernorm(residual)
        if isinstance(self.mlp, NemoChonkLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            ffn_out = self.mlp(normed_ffn, routed_in, routed_in)
        else:
            ffn_out = self.mlp(normed_ffn)
        return residual + ffn_out


class NemoChonkMTP(nn.Module):
    """Built-in 1L sequential MoE+DSA MTP head (``d=3``) sharing target embed & head."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.depth = int(args.mtp_depth)
        self.norm_strategy = str(args.mtp_norm_strategy)
        self.mtp_norm_e: Optional[nn.RMSNorm] = (
            nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            if self.norm_strategy == "megatron"
            else None
        )
        self.mtp_norm_h: Optional[nn.RMSNorm] = (
            nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            if self.norm_strategy == "megatron"
            else None
        )
        self.mtp_linear = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
        self.layers = [
            NemoChonkMTPDecoderLayer(args) for _ in range(max(1, int(args.mtp_num_layers)))
        ]
        self.mtp_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def forward_hidden(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        embed_tokens: nn.Embedding,
        *,
        cache: Optional[Sequence[NemoChonkDSACache] | NemoChonkDSACache] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        embeds = (
            input_embeddings
            if input_embeddings is not None
            else embed_tokens(input_ids)
        )
        h = hidden_states
        if self.mtp_norm_e is not None and self.mtp_norm_h is not None:
            embeds = self.mtp_norm_e(embeds)
            h = self.mtp_norm_h(h)
        x = self.mtp_linear(mx.concatenate([embeds, h], axis=-1))
        caches: list[Optional[NemoChonkDSACache]]
        if cache is None:
            caches = [None] * len(self.layers)
        elif isinstance(cache, NemoChonkDSACache):
            caches = [cache] + [None] * (len(self.layers) - 1)
        else:
            caches = list(cache)
        for layer, layer_cache in zip(self.layers, caches):
            x = layer(x, cache=layer_cache)
        return self.mtp_norm(x)


# ---------------------------------------------------------------------------
# Class B Lossless Draft-Only 2-bit / 4-bit Shortlist LM Head Hook
# ---------------------------------------------------------------------------


_SHORTLIST_QUANT_CHUNK_ROWS = 16384


def _module_tensor(mod: nn.Module, key: str) -> Optional[mx.array]:
    val = getattr(mod, key, None)
    if isinstance(val, mx.array):
        return val
    if hasattr(mod, "get"):
        try:
            got = mod.get(key)
            if isinstance(got, mx.array):
                return got
        except Exception:
            pass
    return None


def _quantize_shortlist_chunked(
    lm_head: nn.Module,
    *,
    bits: int,
    group_size: int,
    keep_rotated: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    """Build 2b/4b affine shortlist in 16K-row chunks (<=96 MB peak temp RAM).

    When ``keep_rotated=True`` on an ``HadamardRotatedQuantizedLinear`` head,
    quantizes directly in the head's existing rotated H32 basis so draft inputs
    rotate once via ``fwht_block`` and preserve full H32 incoherence without
    materializing an unrotated 1.61 GB dense copy.
    """
    is_rot = hasattr(lm_head, "hadamard_in_signs")
    is_mxfp8 = isinstance(lm_head, NemoChonkMXFP8Linear)
    has_scales = _module_tensor(lm_head, "scales") is not None
    w_src = _module_tensor(lm_head, "weight")
    if w_src is None:
        raise ValueError(f"Unsupported lm_head for DraftShortlistLMHead: {type(lm_head).__name__}")
    s_src = _module_tensor(lm_head, "scales")
    b_src = _module_tensor(lm_head, "biases")
    src_gs = int(getattr(lm_head, "group_size", group_size) or group_size)
    src_bits = int(getattr(lm_head, "bits", 16) or 16)
    src_mode = str(getattr(lm_head, "mode", "affine") or "affine")
    total_rows = int(w_src.shape[0])

    qw_parts: list[mx.array] = []
    qs_parts: list[mx.array] = []
    qb_parts: list[mx.array] = []
    for row_start in range(0, total_rows, _SHORTLIST_QUANT_CHUNK_ROWS):
        row_end = min(total_rows, row_start + _SHORTLIST_QUANT_CHUNK_ROWS)
        if is_mxfp8 and s_src is not None:
            chunk_w = mx.dequantize(
                w_src[row_start:row_end],
                s_src[row_start:row_end],
                None,
                group_size=src_gs,
                bits=src_bits,
                mode="mxfp8",
            )
        elif has_scales and s_src is not None:
            chunk_w = mx.dequantize(
                w_src[row_start:row_end],
                s_src[row_start:row_end],
                None if b_src is None else b_src[row_start:row_end],
                group_size=src_gs,
                bits=src_bits,
                mode=src_mode,
            )
            if is_rot and not keep_rotated:
                chunk_w = fwht_block(
                    chunk_w,
                    lm_head.block_size,
                    lm_head["hadamard_in_signs"],
                    sign_mode=inverse_sign_mode(lm_head.sign_mode),
                    use_metal=bool(getattr(lm_head, "use_metal", True)),
                )
        else:
            chunk_w = w_src[row_start:row_end]
        cw, cs, cb = mx.quantize(
            chunk_w, group_size=group_size, bits=bits, mode="affine"
        )
        mx.eval(cw, cs, cb)
        del chunk_w
        qw_parts.append(cw)
        qs_parts.append(cs)
        qb_parts.append(cb)
    if len(qw_parts) == 1:
        return qw_parts[0], qs_parts[0], qb_parts[0]
    return (
        mx.concatenate(qw_parts, axis=0),
        mx.concatenate(qs_parts, axis=0),
        mx.concatenate(qb_parts, axis=0),
    )


class DraftShortlistLMHead(nn.Module):
    """Class B lossless draft-only shortlist head with exact full-precision rerank.

    Supports dense BF16/FP16 heads (Opt-Quality), H32-rotated 8-bit heads
    (Opt-Speed: chunked rotated 4-bit shortlist + exact rotated top-R rerank),
    and H32-rotated 4-bit heads (Bare-Speed: zero-copy alias to ``output.weight``
    with 0 extra RAM). Target verification always uses the full ``lm_head``,
    preserving 100% lossless output distribution.
    """

    def __init__(
        self,
        target_lm_head: nn.Module,
        *,
        bits: int = 4,
        group_size: int = 64,
        shortlist_k: int = 32,
    ):
        super().__init__()
        if bits not in (2, 4):
            raise ValueError(f"DraftShortlistLMHead requires bits in (2, 4), got {bits}")
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.shortlist_k = int(shortlist_k)
        self._target_lm_head = target_lm_head

        is_rotated = hasattr(target_lm_head, "hadamard_in_signs")
        self._rotated = bool(is_rotated)
        if is_rotated:
            self.hadamard_in_signs = target_lm_head["hadamard_in_signs"]
            self._block_size = int(getattr(target_lm_head, "block_size", 32) or 32)
            self._sign_mode = str(getattr(target_lm_head, "sign_mode", "sandwich"))
            self._use_metal = bool(getattr(target_lm_head, "use_metal", True))
        else:
            self._block_size = 32
            self._sign_mode = "sandwich"
            self._use_metal = True

        w_src = _module_tensor(target_lm_head, "weight")
        s_src = _module_tensor(target_lm_head, "scales")
        b_src = _module_tensor(target_lm_head, "biases")
        out_bias = _module_tensor(target_lm_head, "bias")
        src_mode = str(getattr(target_lm_head, "mode", "affine") or "affine").lower()
        src_bits = int(getattr(target_lm_head, "bits", 0) or 0)
        src_gs = int(getattr(target_lm_head, "group_size", 0) or 0)

        # Zero-copy reuse when target_lm_head is already a matching 2b/4b affine head
        # (e.g., Bare-Speed 4-bit H32 output.weight -> 0 extra RAM!).
        can_alias_zero_copy = bool(
            w_src is not None
            and s_src is not None
            and b_src is not None
            and src_mode == "affine"
            and src_bits == self.bits
            and src_gs == self.group_size
        )
        if can_alias_zero_copy:
            assert w_src is not None and s_src is not None and b_src is not None
            self.shortlist_weight = w_src
            self.shortlist_scales = s_src
            self.shortlist_biases = b_src
            self._owns_shortlist_weights = False
            self._exact_aliases_shortlist = out_bias is None
            self.vocab_size = int(w_src.shape[0])
        else:
            wq, ws, wb = _quantize_shortlist_chunked(
                target_lm_head,
                bits=self.bits,
                group_size=self.group_size,
                keep_rotated=self._rotated,
            )
            self.shortlist_weight = wq
            self.shortlist_scales = ws
            self.shortlist_biases = wb
            self._owns_shortlist_weights = True
            self._exact_aliases_shortlist = False
            self.vocab_size = int(wq.shape[0])

        # One sign bit per weight picks the few rows of the table above that a
        # draft step reads (kernels/nemochonk_draft_vocab.py).
        self.sign_rows: Optional[mx.array] = None
        self.sign_gains: Optional[mx.array] = None
        if mx.default_device() == mx.gpu and nemochonk_draft_vocab.supported(
            self.shortlist_weight, self.shortlist_scales, self.shortlist_biases, self.group_size, self.bits
        ):
            self.sign_rows, self.sign_gains = nemochonk_draft_vocab.build(
                self.shortlist_weight, self.shortlist_scales, self.shortlist_biases
            )

    def _rotate_input(self, hidden: mx.array) -> mx.array:
        if not self._rotated:
            return hidden
        return fwht_block(
            hidden,
            self._block_size,
            self.hadamard_in_signs,
            sign_mode=self._sign_mode,
            use_metal=self._use_metal,
        )

    def draft_top_candidates(
        self, hidden: mx.array, *, top_k: Optional[int] = None
    ) -> tuple[mx.array, mx.array]:
        """Return ``(candidate_ids [..., K], exact_fp32_logits [..., K])``."""
        k = min(int(top_k or self.shortlist_k), self.vocab_size)
        x_proj = self._rotate_input(hidden)
        scale_dt = self.shortlist_scales.dtype
        x_q = (
            x_proj
            if (scale_dt not in (mx.bfloat16, mx.float16) or x_proj.dtype == scale_dt)
            else x_proj.astype(scale_dt)
        )
        hooks = get_nemochonk_kernels()
        if (
            hooks.lm_head_shortlist_q24 is not None
            and _hooks_can_run_native(hooks)
            and scale_dt in (mx.bfloat16, mx.float16)
            and 1 <= k <= 64
        ):
            if self.sign_rows is not None and k == 64 and x_q.size == x_q.shape[-1]:
                cand_ids, coarse_logits = (
                    a.reshape(*x_q.shape[:-1], k)
                    for a in nemochonk_draft_vocab.top64(
                        x_q,
                        nemochonk_draft_vocab.SignTable(self.sign_rows, self.sign_gains),
                        self.shortlist_weight,
                        self.shortlist_scales,
                        self.shortlist_biases,
                    )
                )
            else:
                cand_ids, coarse_logits = hooks.lm_head_shortlist_q24(
                    x_q,
                    self.shortlist_weight,
                    self.shortlist_scales,
                    self.shortlist_biases,
                    bits=self.bits,
                    group_size=self.group_size,
                    top_r=k,
                )
            if self._exact_aliases_shortlist:
                # Zero-copy 4-bit target head: shortlist stage already computed
                # exact FP32 dot products against the exact target weights.
                return cand_ids.astype(mx.int32), coarse_logits
            if (
                not self._rotated
                and hooks.lm_head_exact_rerank is not None
                and isinstance(self._target_lm_head, nn.Linear)
                and self._target_lm_head.weight.dtype in (mx.bfloat16, mx.float16)
            ):
                exact_logits = hooks.lm_head_exact_rerank(
                    x_proj, self._target_lm_head.weight, cand_ids
                )
                return cand_ids.astype(mx.int32), exact_logits
            exact_rows = _gather_exact_lm_head_rows(
                self._target_lm_head, cand_ids, keep_rotated=self._rotated
            )
            exact_logits = mx.sum(
                x_proj.astype(mx.float32)[..., None, :] * exact_rows, axis=-1
            )
            out_bias = _module_tensor(self._target_lm_head, "bias")
            if out_bias is not None:
                exact_logits = exact_logits + out_bias[cand_ids].astype(mx.float32)
            return cand_ids.astype(mx.int32), exact_logits

        approx_logits = mx.quantized_matmul(
            x_q,
            self.shortlist_weight,
            self.shortlist_scales,
            self.shortlist_biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        ).astype(mx.float32)
        cand_ids = mx.argpartition(-approx_logits, kth=k - 1, axis=-1)[..., :k]
        exact_rows = _gather_exact_lm_head_rows(
            self._target_lm_head, cand_ids, keep_rotated=self._rotated
        )
        exact_logits = mx.sum(
            x_proj.astype(mx.float32)[..., None, :] * exact_rows, axis=-1
        )
        out_bias = _module_tensor(self._target_lm_head, "bias")
        if out_bias is not None:
            exact_logits = exact_logits + out_bias[cand_ids].astype(mx.float32)
        return cand_ids.astype(mx.int32), exact_logits

    def __call__(self, hidden: mx.array, *, top_k: Optional[int] = None) -> mx.array:
        """Return sparse FP32 draft logits populated at exact-reranked shortlist rows."""
        cand_ids, exact_logits = self.draft_top_candidates(hidden, top_k=top_k)
        lead = hidden.shape[:-1]
        flat_n = int(hidden.size) // int(hidden.shape[-1])
        out = mx.full((flat_n, self.vocab_size), float("-inf"), dtype=mx.float32)
        out = mx.put_along_axis(
            out,
            cand_ids.reshape(flat_n, -1),
            exact_logits.reshape(flat_n, -1),
            axis=-1,
        )
        return out.reshape(*lead, self.vocab_size)


def _gather_exact_lm_head_rows(
    lm_head: nn.Module,
    token_ids: mx.array,
    *,
    keep_rotated: bool = False,
) -> mx.array:
    if hasattr(lm_head, "hadamard_in_signs"):
        w = lm_head["weight"][token_ids]
        s = lm_head["scales"][token_ids]
        b_raw = lm_head.get("biases")
        b = None if b_raw is None else b_raw[token_ids]
        w_rot = mx.dequantize(
            w,
            s,
            b,
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode=getattr(lm_head, "mode", "affine"),
        )
        if keep_rotated:
            return w_rot.astype(mx.float32)
        return fwht_block(
            w_rot,
            lm_head.block_size,
            lm_head["hadamard_in_signs"],
            sign_mode=inverse_sign_mode(lm_head.sign_mode),
            use_metal=bool(getattr(lm_head, "use_metal", True)),
        ).astype(mx.float32)
    if isinstance(lm_head, NemoChonkMXFP8Linear):
        return mx.dequantize(
            lm_head.weight[token_ids],
            lm_head.scales[token_ids],
            None,
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode="mxfp8",
        ).astype(mx.float32)
    if isinstance(lm_head, nn.QuantizedLinear):
        w = lm_head.weight[token_ids]
        s = lm_head.scales[token_ids]
        b = None if getattr(lm_head, "biases", None) is None else lm_head.biases[token_ids]
        return mx.dequantize(
            w,
            s,
            b,
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode=getattr(lm_head, "mode", "affine"),
        ).astype(mx.float32)
    return lm_head.weight[token_ids].astype(mx.float32)


def _compute_lm_head_logits(
    lm_head: nn.Module,
    h: mx.array,
    *,
    unemb_logits_in_fp32: bool,
) -> mx.array:
    """Compute logits accumulating directly in FP32 with 0 B full FP32 weight copy."""
    hooks = get_nemochonk_kernels()
    if unemb_logits_in_fp32 and isinstance(lm_head, nn.Linear):
        w = lm_head.weight
        if (
            hooks.lm_head_f32 is not None
            and _hooks_can_run_native(hooks)
            and w.dtype in (mx.bfloat16, mx.float16)
        ):
            return hooks.lm_head_f32(h, w)
        if not _NEMOCHONK_REFERENCE_MODE and hooks.lm_head_f32 is None:
            _record_native_decline("lm_head_f32_reference", "Using vocab-chunked FP32 lm_head")
        # Direct FP32 accumulation without materializing a full 3.22 GB FP32 weight table.
        h_f32 = h.astype(mx.float32)
        if w.dtype == mx.float32:
            return h_f32 @ w.T
        v_total = int(w.shape[0])
        chunk_v = 16384
        if v_total <= chunk_v:
            return h_f32 @ w.astype(mx.float32).T
        chunks = [
            h_f32 @ w[start : start + chunk_v].astype(mx.float32).T
            for start in range(0, v_total, chunk_v)
        ]
        return mx.concatenate(chunks, axis=-1)

    if unemb_logits_in_fp32:
        # Quantized / rotated affine heads accumulate internally in FP32 inside MLX's
        # native BF16/FP16 NAX & wide QMV kernels on Metal GPU; keep activations in
        # scales.dtype there so we never drop to the slow FP32 scalar QMV path, then
        # widen output to FP32. On CPU (or explicit reference mode), MLX's BF16
        # quantized_matmul accumulates in BF16, so preserve the exact FP32 input path.
        if not _NEMOCHONK_REFERENCE_MODE and mx.default_device() != mx.cpu:
            scales = _module_tensor(lm_head, "scales")
            if isinstance(scales, mx.array) and scales.dtype in (mx.bfloat16, mx.float16):
                h_in = h if h.dtype == scales.dtype else h.astype(scales.dtype)
                return _trunk_linear(lm_head, h_in).astype(mx.float32)
            if isinstance(lm_head, NemoChonkMXFP8Linear) and h.dtype in (mx.bfloat16, mx.float16):
                return lm_head(h).astype(mx.float32)
        return lm_head(h.astype(mx.float32)).astype(mx.float32)

    return lm_head(h)


# ---------------------------------------------------------------------------
# Trunk and Top-Level Model
# ---------------------------------------------------------------------------


NEMOCHONK_DFLASH_TAP_MODES: frozenset[str] = frozenset(
    {
        "block_readout",
        "readout_norm",
        "next_attn_hc",
        "final_readout",
        "raw_block_readout",
        "raw_final_readout",
        "stream_mean",
    }
)


def resolve_nemochonk_dflash_tap_mode(explicit: str | None = None) -> str:
    """Resolve active Nano DFlash2 tap mode (default ``block_readout``).

    Honors diagnostic env ``MTPLX_NEMOCHONK_DFLASH_TAP_MODE`` first when
    explicitly set to one of ``NEMOCHONK_DFLASH_TAP_MODES`` (so in-process
    probes override a drafter spec's declared ``tap_mode``), then ``explicit``,
    and defaults to ``"block_readout"`` when unset.
    """
    env_raw = (os.environ.get("MTPLX_NEMOCHONK_DFLASH_TAP_MODE") or "").strip().lower()
    if env_raw:
        if env_raw in NEMOCHONK_DFLASH_TAP_MODES:
            return env_raw
        raise ValueError(
            f"Unsupported MTPLX_NEMOCHONK_DFLASH_TAP_MODE={env_raw!r}; "
            f"expected one of {sorted(NEMOCHONK_DFLASH_TAP_MODES)}"
        )
    if explicit is not None:
        norm = str(explicit).strip().lower()
        if norm in NEMOCHONK_DFLASH_TAP_MODES:
            return norm
        raise ValueError(
            f"Unsupported NemoChonk DFlash2 tap_mode={explicit!r}; "
            f"expected one of {sorted(NEMOCHONK_DFLASH_TAP_MODES)}"
        )
    return "block_readout"


#: A prompt step hands its first layer to the GPU alone and then every so many, while Python builds the next ones.
#: It used to start there when Python had built all forty. Same graph, same bits. 0 waits for the last layer.
_HAND_OVER_LAYERS = 2


class NemoChonkModel(nn.Module):
    _mtplx_supports_decensor = True
    """40-block wide-residual hybrid GDP/DSA/Latent-MoE decoder trunk."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.num_residual_streams = args.num_residual_streams
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [NemoChonkBlock(args, spec) for spec in args.block_specs]
        self.wide_residual_readout = WideResidualReadout(args.num_residual_streams)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        # Set when the pack does not fit in memory: mtplx.expert_stream.ExpertStream.
        self.expert_stream: Any = None

    @property
    def prompt_layers(self) -> tuple[float, ...]:
        """What each layer of a prompt chunk probably costs beside the others."""

        return tuple(
            (1.5 if layer.spec.mixer_type == "dsa" else 1.0) + (1.0 if layer.spec.ffn_type == "moe" else 0.0)
            for layer in self.layers
        )

    def _read_steps_together(
        self, streams: mx.array, caches: list[Any], steps: list[slice],
        taps: Optional[MutableMapping[int, Any]], tap_mode: str,
    ) -> mx.array:
        """Several steps of a long prompt side by side, for a model that reads experts from the SSD.

        Every layer does its attention one step after another, exactly as when the steps
        run on their own, and then takes all of them through its experts at once: each
        expert is read once, not once a step.
        """

        states: list[tuple] = [(streams[:, step], None, None) for step in steps]
        boundaries = _BOUNDARY_ROWS.get()
        decensor_plan = getattr(self, "_mtplx_decensor_plan", None)
        for idx, (layer, cache) in enumerate(zip(self.layers, caches)):
            decensor_here = (
                decensor_plan is not None and decensor_plan.needs_layer(idx)
            )
            following = self.layers[idx + 1] if idx + 1 < len(self.layers) else None
            readout = (
                None
                if decensor_here
                else (following.attention_wide_residual if following else self.wide_residual_readout)
            )
            norm = None if decensor_here else (following.input_layernorm if following else self.norm)
            experts = getattr(layer.mlp, "stream", None)
            kept: dict[int, tuple] = {}
            with experts.shared_by_steps() if experts is not None else contextlib.nullcontext():
                for n, (step, (streams, topk, attn_in)) in enumerate(zip(steps, states)):
                    inside = [row - step.start for row in boundaries if step.start < row < step.stop]
                    with _capture_boundaries(inside):
                        streams, topk, (attn_in, _) = layer._forward_core(
                            streams, cache=cache, precomputed_attn_in=attn_in,
                            shared_topk_indices=topk if layer.spec.mixer_type == "dsa" else None,
                            next_readout=readout, next_norm=norm,
                        )
                    if decensor_here:
                        streams = decensor_plan.apply_or_capture(streams, idx)
                    states[n] = (streams, topk, attn_in)
                    if boundaries and isinstance(cache, NemoChonkGDPCache):
                        kept.update((step.start + row, state) for row, state in cache.boundaries.items())
                        if step.stop in boundaries:
                            kept[step.stop] = tuple(cache.state)
            if kept:
                cache.boundaries = kept
            if taps is not None and idx in taps:
                if (
                    tap_mode in ("block_readout", "readout_norm", "next_attn_hc")
                    and all(state[2] is not None for state in states)
                ):
                    taps[idx] = mx.concatenate([state[2] for state in states], axis=1)
                else:
                    whole = mx.concatenate([state[0] for state in states], axis=1)
                    taps[idx] = self._block_tap_readout(idx, whole, tap_mode)
        if any(state[2] is None for state in states):
            whole = mx.concatenate([state[0] for state in states], axis=1)
            return self.wide_residual_readout.read_normed(whole, self.norm)
        return mx.concatenate([state[2] for state in states], axis=1)

    def _block_tap_readout(
        self,
        block_idx: int,
        streams: mx.array,
        tap_mode: str,
    ) -> mx.array:
        if tap_mode == "stream_mean":
            return mx.mean(streams.astype(mx.float32), axis=-2).astype(streams.dtype)
        if tap_mode == "raw_final_readout":
            return self.wide_residual_readout.read(streams)
        if tap_mode == "raw_block_readout":
            if block_idx == len(self.layers) - 1:
                return self.wide_residual_readout.read(streams)
            return self.layers[block_idx + 1].attention_wide_residual.read(streams)
        if tap_mode == "final_readout" or block_idx == len(self.layers) - 1:
            return self.wide_residual_readout.read_normed(streams, self.norm)
        # Exact post-block normed readout ("block_readout" / "readout_norm" / "next_attn_hc"):
        # matches the RMS-normalized mixer input of block (idx + 1) and h_final at last block.
        nxt = self.layers[block_idx + 1]
        return nxt.attention_wide_residual.read_normed(streams, nxt.input_layernorm)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Sequence[Any]] = None,
        *,
        input_embeddings: Optional[mx.array] = None,
        capture_rollback: bool = False,
        taps: Optional[MutableMapping[int, Any]] = None,
        tap_mode: str = "block_readout",
    ) -> mx.array:
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )
        # Initialize S wide residual streams from token/multimodal embeddings.
        streams = mx.repeat(h[:, :, None, :], self.num_residual_streams, axis=2)

        layer_caches: list[Any] = (
            list(cache) if cache is not None else [None] * len(self.layers)
        )
        if self.expert_stream is not None and cache is not None:
            steps = self.expert_stream.steps(streams.shape[1])
            if len(steps) > 1:
                return self._read_steps_together(streams, layer_caches, steps, taps, tap_mode)
        last_dsa_topk: Optional[mx.array] = None
        tap_set = (
            {int(k) for k in taps.keys() if isinstance(k, int)}
            if taps is not None
            else set()
        )
        use_fused_tap = tap_mode in ("block_readout", "readout_norm", "next_attn_hc")
        use_dual_read = streams.shape[-2:] == (3, 3072) and streams.shape[1] <= 32
        num_layers = len(self.layers)
        next_attn_in: Optional[mx.array] = None
        next_shortcut_in: Optional[mx.array] = None
        h_final: Optional[mx.array] = None
        reading = current_attention_phase() == "prefill" and not in_compiled_step_body()
        slices = current_slices() if reading else None
        if slices is not None:
            slices.begin(streams.shape[1], self.prompt_layers)
        early = _HAND_OVER_LAYERS if reading and self.expert_stream is None else 0
        start = handed = 0  # the first layer of this stretch, and the first one the GPU has not been given

        decensor_plan = getattr(self, "_mtplx_decensor_plan", None)
        for idx, (layer, layer_cache) in enumerate(zip(self.layers, layer_caches)):
            decensor_here = (
                decensor_plan is not None and decensor_plan.needs_layer(idx)
            )
            nxt_shortcut = None
            if decensor_here:
                # Skip fused write_read_norm into the next block so the projection
                # runs on the completed wide residual before any subsequent read.
                nxt_readout = None
                nxt_norm = None
            elif idx + 1 < num_layers:
                nxt_layer = self.layers[idx + 1]
                nxt_readout: WideResidualReadout = nxt_layer.attention_wide_residual
                nxt_norm: nn.RMSNorm = nxt_layer.input_layernorm
                if use_dual_read and nxt_layer.spec.is_shortcut_moe:
                    nxt_shortcut = nxt_layer.mlp
            else:
                nxt_readout = self.wide_residual_readout
                nxt_norm = self.norm
            streams, last_dsa_topk, (fused_next, next_shortcut_in) = layer._forward_core(
                streams,
                cache=layer_cache,
                capture_rollback=capture_rollback,
                shared_topk_indices=last_dsa_topk if layer.spec.mixer_type == "dsa" else None,
                precomputed_attn_in=next_attn_in,
                precomputed_shortcut_in=next_shortcut_in,
                next_readout=nxt_readout,
                next_norm=nxt_norm,
                next_shortcut=nxt_shortcut,
            )
            if decensor_here:
                streams = decensor_plan.apply_or_capture(streams, idx)
            if idx + 1 < num_layers:
                next_attn_in = fused_next
            else:
                h_final = fused_next
            if idx in tap_set and taps is not None:
                if use_fused_tap and fused_next is not None:
                    taps[idx] = fused_next
                else:
                    taps[idx] = self._block_tap_readout(idx, streams, tap_mode)
            pause = slices is not None and slices.ends_at(idx)
            if pause or (early and idx + 1 < num_layers and (idx - start) % early == 0):
                carried = (streams, next_attn_in, next_shortcut_in, last_dsa_topk)
                due = [array for array in carried if array is not None]
                for c in layer_caches[handed : idx + 1]:
                    if c is not None:
                        due += c.state_leaves
                        due += (leaf for state in getattr(c, "boundaries", {}).values() for leaf in state)
                handed = idx + 1
                if not pause:
                    mx.async_eval(*due)
                    continue
                # Others write here, in the middle of this prompt (mtplx.batching.layer_slices).
                mx.eval(*due)
                for _ in slices.pause():
                    slices.give_turn()
                start = idx + 1

        if h_final is not None:
            return h_final
        return self.wide_residual_readout.read_normed(streams, self.norm)


class Model(nn.Module):
    """Top-level Mistral 5 Nano (NemoChonk) model with MTP, DFlash2 taps, vision splice,
    Hadamard H32_in rotation, S-Mode hooks, and memory-bounded chunked prefill.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = NemoChonkModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.mtp: Optional[NemoChonkMTP] = (
            NemoChonkMTP(args) if int(args.mtp_num_layers) > 0 else None
        )
        self._draft_shortlist_head: Optional[DraftShortlistLMHead] = None
        self._smode_config: NemoChonkSModeConfig = NemoChonkSModeConfig()
        self._mxfp8_module_paths: set[str] = set()

    @property
    def layers(self) -> list[NemoChonkBlock]:
        return self.model.layers

    @property
    def has_mtp(self) -> bool:
        return self.mtp is not None

    @property
    def boundary_capture_scope(self) -> Optional[Callable[..., Any]]:
        """Records the recurrent states at row offsets of the next prompt step (native kernels only)."""
        hooks = get_nemochonk_kernels()
        native = hooks.gdp_fused_step is not None and _hooks_can_run_native(hooks)
        return _capture_boundaries if native else None

    def take_boundary_captures(self, cache: Sequence[Any]) -> dict[int, list[Any]]:
        """``{row: [state leaves, or None for a layer that rewinds by trimming]}`` of the last step."""
        recurrent = [entry for entry in cache if isinstance(entry, NemoChonkGDPCache)]
        taken = [entry.boundaries for entry in recurrent]
        for entry in recurrent:
            entry.boundaries = {}
        rows = sorted(set.intersection(*map(set, taken))) if taken else []
        found = {}
        for row in rows:
            states = iter(taken)
            found[row] = [
                list(next(states)[row]) if isinstance(entry, NemoChonkGDPCache) else None for entry in cache
            ]
        return found

    def make_cache(self) -> list[NemoChonkGDPCache | NemoChonkDSACache]:
        caches: list[NemoChonkGDPCache | NemoChonkDSACache] = []
        for layer in self.model.layers:
            if isinstance(layer.self_attn, NemoChonkGDPAttention):
                a = layer.self_attn
                caches.append(
                    NemoChonkGDPCache(
                        num_v_heads=a.n_v_heads,
                        v_head_dim=a.v_head_dim,
                        qk_head_dim=a.qk_head_dim,
                        conv_dim=a.conv_dim,
                        conv_kernel_size=a.conv_kernel_size,
                    )
                )
            else:
                a_dsa = layer.self_attn
                caches.append(
                    NemoChonkDSACache(
                        head_dim=a_dsa.head_dim,
                        index_head_dim=self.args.dsa_index_head_dim,
                        fp8_kv_cache=a_dsa.fp8_kv_cache,
                        fp8_indexer=a_dsa.fp8_indexer,
                        kv_group_size=a_dsa.kv_group_size,
                        dense_limit=a_dsa.topk,
                    )
                )
        return caches

    def make_mtp_cache(self) -> list[NemoChonkDSACache]:
        if self.mtp is None:
            return []
        fp8_kv = bool(
            self.args.mtp_dsa_fp8_kv_cache or self._smode_config.mtp_fp8_kv
        )
        return [
            NemoChonkDSACache(
                head_dim=self.args.head_dim,
                index_head_dim=self.args.mtp_dsa_index_head_dim,
                fp8_kv_cache=fp8_kv,
                fp8_indexer=self.args.mtp_dsa_fp8_indexer,
                kv_group_size=mtp_layer.self_attn.kv_group_size,
            )
            for mtp_layer in self.mtp.layers
        ]

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Sequence[Any]] = None,
        *,
        return_hidden: bool = False,
        input_embeddings: Optional[mx.array] = None,
        emit_logits: bool = True,
        logits_keep: Optional[int] = None,
        capture_rollback: bool = False,
        taps: Optional[MutableMapping[int, Any]] = None,
        tap_mode: str = "block_readout",
        **_kwargs: Any,
    ):
        h = self.model(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            capture_rollback=capture_rollback,
            taps=taps,
            tap_mode=tap_mode,
        )
        logits: Optional[mx.array] = None
        if emit_logits:
            source = h if logits_keep is None else h[:, -max(1, int(logits_keep)) :]
            logits = _compute_lm_head_logits(
                self.lm_head,
                source,
                unemb_logits_in_fp32=self.args.unemb_logits_in_fp32,
            )
        if not return_hidden:
            return logits
        return logits, h

    def splice_vision_embeddings(
        self,
        input_ids: mx.array,
        image_embeddings: mx.array,
        *,
        image_token_id: int = 10,
    ) -> mx.array:
        """Replace ``[IMG]`` placeholder positions with Pixtral vision embeddings."""
        base_embeds = self.model.embed_tokens(input_ids)
        if image_embeddings.size == 0:
            return base_embeds
        B, T = input_ids.shape
        if B != 1:
            raise ValueError("Vision embedding splice expects batch size 1")
        flat_ids = input_ids[0].tolist()
        img_positions = [i for i, tok in enumerate(flat_ids) if int(tok) == int(image_token_id)]
        if len(img_positions) != int(image_embeddings.shape[0]):
            raise ValueError(
                f"Image token count mismatch: prompt has {len(img_positions)} "
                f"token_id={image_token_id}, vision tower returned {int(image_embeddings.shape[0])}"
            )
        if not img_positions:
            return base_embeds
        pos_arr = mx.array(img_positions, dtype=mx.int32)
        cast_img = (
            image_embeddings
            if image_embeddings.dtype == base_embeds.dtype
            else image_embeddings.astype(base_embeds.dtype)
        )
        out = mx.array(base_embeds)
        out[0, pos_arr] = cast_img
        return out

    def prefill_chunked(
        self,
        input_ids: mx.array,
        cache: Sequence[Any],
        *,
        chunk_size: Optional[int] = None,
        input_embeddings: Optional[mx.array] = None,
        return_hidden: bool = False,
        clear_mlx_cache: bool = False,
        taps: Optional[Sequence[int]] = None,
        tap_mode: str = "block_readout",
    ):
        """Chunked prefill with explicit block-eval scope cleanup.

        Evaluates cache states and releases per-chunk intermediate tensors at every
        chunk boundary so long prompts do not accumulate lazy activation graphs.
        """
        c_size = max(1, int(chunk_size or self.args.prefill_chunk_size))
        total_len = (
            int(input_embeddings.shape[1])
            if input_embeddings is not None
            else int(input_ids.shape[1])
        )
        if total_len == 0:
            raise ValueError("prefill_chunked requires at least 1 token")

        tap_ids = tuple(int(i) for i in taps) if taps else ()
        collected_taps: dict[int, list[mx.array]] = {idx: [] for idx in tap_ids}

        last_logits: Optional[mx.array] = None
        last_hidden: Optional[mx.array] = None

        for start in range(0, total_len, c_size):
            end = min(start + c_size, total_len)
            is_last = end == total_len
            chunk_ids = input_ids[:, start:end]
            chunk_emb = (
                input_embeddings[:, start:end, :]
                if input_embeddings is not None
                else None
            )
            chunk_taps: Optional[dict[int, Any]] = (
                {idx: None for idx in tap_ids} if tap_ids else None
            )

            out = self(
                chunk_ids,
                cache=cache,
                input_embeddings=chunk_emb,
                emit_logits=is_last,
                logits_keep=1 if is_last else None,
                return_hidden=is_last and return_hidden,
                capture_rollback=False,
                taps=chunk_taps,
                tap_mode=tap_mode,
            )

            # Collect states to evaluate so prior chunk graphs release immediately.
            eval_targets: list[mx.array] = []
            for entry in cache:
                if isinstance(entry, (NemoChonkGDPCache, NemoChonkDSACache)):
                    eval_targets.extend(entry.state_leaves)

            if chunk_taps is not None:
                for idx in tap_ids:
                    arr = chunk_taps[idx]
                    if arr is not None:
                        eval_targets.append(arr)
                        collected_taps[idx].append(arr)

            if is_last:
                if return_hidden:
                    last_logits, last_hidden = out
                    if last_logits is not None:
                        eval_targets.append(last_logits)
                    if last_hidden is not None:
                        eval_targets.append(last_hidden)
                else:
                    last_logits = out
                    if last_logits is not None:
                        eval_targets.append(last_logits)

            if eval_targets:
                mx.eval(*eval_targets)
            # Break references to chunk intermediates before next chunk.
            del out, chunk_ids, chunk_emb, chunk_taps, eval_targets
            if clear_mlx_cache and not is_last:
                mx.clear_cache()

        if tap_ids:
            merged_taps = {
                idx: mx.concatenate(collected_taps[idx], axis=1)
                for idx in tap_ids
            }
            if return_hidden:
                return last_logits, last_hidden, merged_taps
            return last_logits, merged_taps
        if return_hidden:
            return last_logits, last_hidden
        return last_logits

    # -- Built-in 1L Sequential MTP (depth=3) -------------------------------

    def mtp_forward(
        self,
        h: mx.array,
        input_ids: mx.array,
        index: int = 0,
        cache: Optional[NemoChonkDSACache | Sequence[NemoChonkDSACache]] = None,
        *,
        mtp_cache: Optional[Sequence[NemoChonkDSACache]] = None,
        return_hidden: bool = False,
        use_draft_shortlist: bool = True,
        **_kwargs: Any,
    ):
        """Run one sequential MTP step returning draft logits (and optional hidden)."""
        if self.mtp is None:
            raise RuntimeError("This NemoChonk model has no MTP head loaded")
        if mtp_cache is not None and cache is not None:
            raise TypeError("Pass either cache= or mtp_cache=, not both")
        active_cache = mtp_cache if mtp_cache is not None else cache
        draft_h = self.mtp.forward_hidden(
            h,
            input_ids,
            self.model.embed_tokens,
            cache=active_cache,
        )
        if use_draft_shortlist and self._draft_shortlist_head is not None:
            logits = self._draft_shortlist_head(draft_h)
        else:
            logits = _compute_lm_head_logits(
                self.lm_head,
                draft_h,
                unemb_logits_in_fp32=self.args.unemb_logits_in_fp32,
            )
        if return_hidden:
            return logits, draft_h
        return logits

    def mtp_update_cache(
        self,
        h: mx.array,
        input_ids: mx.array,
        index: int = 0,
        *,
        mtp_cache: Optional[Sequence[NemoChonkDSACache]] = None,
        input_embeddings: Optional[mx.array] = None,
        **_kwargs: Any,
    ) -> mx.array:
        if self.mtp is None:
            raise RuntimeError("This NemoChonk model has no MTP head loaded")
        return self.mtp.forward_hidden(
            h,
            input_ids,
            self.model.embed_tokens,
            cache=mtp_cache,
            input_embeddings=input_embeddings,
        )

    def mtp_draft_rollout(
        self,
        last_hidden: mx.array,
        last_token_id: mx.array,
        mtp_cache: Sequence[NemoChonkDSACache],
        *,
        depth: Optional[int] = None,
        use_draft_shortlist: bool = True,
    ) -> tuple[mx.array, list[mx.array]]:
        """Greedy sequential rollout of ``d`` draft tokens (default ``d=3``)."""
        if self.mtp is None:
            raise RuntimeError("This NemoChonk model has no MTP head loaded")
        steps = int(depth if depth is not None else self.mtp.depth)
        cur_h = last_hidden[:, -1:, :]
        cur_tok = last_token_id.reshape(last_hidden.shape[0], 1)
        drafted_ids: list[mx.array] = []
        drafted_logits: list[mx.array] = []
        for _ in range(steps):
            logits, cur_h = self.mtp_forward(
                cur_h,
                cur_tok,
                mtp_cache=mtp_cache,
                return_hidden=True,
                use_draft_shortlist=use_draft_shortlist,
            )
            next_tok = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
            drafted_ids.append(next_tok)
            drafted_logits.append(logits[:, -1, :])
            cur_tok = next_tok[:, None]
        return mx.stack(drafted_ids, axis=1), drafted_logits

    # -- S-Mode Opt-In Hooks & Class B Draft Shortlist Hook -----------------

    def install_draft_shortlist_head(
        self,
        *,
        bits: int = 4,
        group_size: int = 64,
        shortlist_k: int = 32,
    ) -> DraftShortlistLMHead:
        """Install Class B lossless draft-only 2b/4b shortlist head with exact rerank."""
        head = DraftShortlistLMHead(
            self.lm_head,
            bits=bits,
            group_size=group_size,
            shortlist_k=shortlist_k,
        )
        self._draft_shortlist_head = head
        return head

    def install_smode_hooks(self, cfg: NemoChonkSModeConfig) -> dict[str, int]:
        """Apply opt-in S-Mode quantization hooks (strictly off by default).

        - ``dense_trunk_quant`` in ``("q4", "nvfp4", "mxfp4", "q8")``: quantizes dense
          trunk projections (GDP, DSA, shared experts, dense FFNs, latent up/down).
          ``"nvfp4"`` uses real NVFP4 group-16 (``mode="nvfp4", group_size=16, bits=4``);
          ``"mxfp4"`` uses OCP MXFP4 group-32 (``mode="mxfp4", group_size=32, bits=4``).
        - ``output_weight_q8``: quantizes ``lm_head`` (``output.weight``) to Q8 affine.
        - ``mtp_fp8_kv``: switches MTP's DSA layer KV cache to FP8.
        """
        self._smode_config = cfg
        stats = {"dense_trunk_quantized": 0, "output_weight_q8": 0, "mtp_fp8_kv": 0}

        if cfg.dense_trunk_quant != "none":
            if cfg.dense_trunk_quant == "q4":
                bits, mode, gs = 4, "affine", int(cfg.dense_trunk_group_size)
            elif cfg.dense_trunk_quant == "nvfp4":
                bits, mode, gs = 4, "nvfp4", 16
            elif cfg.dense_trunk_quant == "mxfp4":
                bits, mode, gs = 4, "mxfp4", 32
            elif cfg.dense_trunk_quant == "q8":
                bits, mode, gs = 8, "affine", int(cfg.dense_trunk_group_size)
            else:
                raise ValueError(f"Unsupported dense_trunk_quant={cfg.dense_trunk_quant!r}")

            def _dense_predicate(path: str, module: nn.Module) -> bool:
                if not isinstance(module, nn.Linear):
                    return False
                if path in ("lm_head", "model.embed_tokens"):
                    return False
                # Keep small router/decay/beta/indexer-weight linears unquantized.
                leaf = path.rsplit(".", 1)[-1]
                if leaf in ("gate", "w_decay", "w_beta", "weights_proj"):
                    return False
                if int(module.weight.shape[-1]) % gs != 0:
                    return False
                stats["dense_trunk_quantized"] += 1
                return True

            # Convert any MXFP8 trunk linears down to 4-bit S-Mode when bits < 8.
            if bits < 8:
                for path, mod in list(self.model.named_modules()):
                    if not isinstance(mod, NemoChonkMXFP8Linear):
                        continue
                    leaf = path.rsplit(".", 1)[-1]
                    if leaf in ("gate", "w_decay", "w_beta", "weights_proj"):
                        continue
                    if mod.input_dims % gs != 0:
                        continue
                    slot = _resolve_model_slot(self.model, path)
                    if slot is None:
                        continue
                    parent, leaf_key, _ = slot
                    dense_w = mx.dequantize(
                        mod.weight,
                        mod.scales,
                        None,
                        group_size=mod.group_size,
                        bits=mod.bits,
                        mode="mxfp8",
                    )
                    tmp_lin = nn.Linear(mod.input_dims, mod.output_dims, bias=False)
                    tmp_lin.weight = dense_w
                    ql = nn.QuantizedLinear.from_linear(
                        tmp_lin, group_size=gs, bits=bits, mode=mode
                    )
                    _set_model_slot(parent, leaf_key, ql)
                    stats["dense_trunk_quantized"] += 1

            nn.quantize(self.model, group_size=gs, bits=bits, mode=mode, class_predicate=_dense_predicate)

        if cfg.output_weight_q8 and isinstance(self.lm_head, nn.Linear):
            gs = int(cfg.output_weight_group_size)
            if int(self.lm_head.weight.shape[-1]) % gs == 0:
                self.lm_head = nn.QuantizedLinear.from_linear(
                    self.lm_head, group_size=gs, bits=8, mode="affine"
                )
                if self._draft_shortlist_head is not None:
                    self._draft_shortlist_head._target_lm_head = self.lm_head
                stats["output_weight_q8"] = 1

        if cfg.mtp_fp8_kv and self.mtp is not None:
            for mtp_layer in self.mtp.layers:
                mtp_layer.self_attn.fp8_kv_cache = True
            stats["mtp_fp8_kv"] = len(self.mtp.layers)

        stats["output_weight_bits"] = int(getattr(self.lm_head, "bits", 16))
        stats["verify_affine_head_enabled"] = int(cfg.verify_affine_head)
        self.pack_fused_projections(eval_and_alias=True)
        # Materialize all newly quantized weights/scales/biases immediately on the
        # caller's stream so zero lazy cross-thread stream nodes can leak into worker evals.
        mx.eval(self.parameters())
        if self._draft_shortlist_head is not None:
            mx.eval(self._draft_shortlist_head.parameters())
        return stats

    def pack_fused_projections(self, *, eval_and_alias: bool = True) -> dict[str, int]:
        """Pack matched GDP (6-in-1 / 4+2) and DSA (3-in-1 QKV) projections zero-overhead."""
        gdp_6in1 = 0
        gdp_4plus2 = 0
        dsa_3in1 = 0
        for layer in self.model.layers:
            attn = layer.self_attn
            if isinstance(attn, NemoChonkGDPAttention):
                mode = attn.pack_fused_projections(eval_and_alias=eval_and_alias)
                if mode == "6in1":
                    gdp_6in1 += 1
                elif mode == "4plus2":
                    gdp_4plus2 += 1
            elif isinstance(attn, NemoChonkDSAAttention):
                if attn.pack_fused_projections(eval_and_alias=eval_and_alias):
                    dsa_3in1 += 1
        if self.mtp is not None:
            for mtp_layer in self.mtp.layers:
                if isinstance(mtp_layer.self_attn, NemoChonkDSAAttention):
                    if mtp_layer.self_attn.pack_fused_projections(eval_and_alias=eval_and_alias):
                        dsa_3in1 += 1
        self._prove_trunk_kernels()
        return {"gdp_6in1": gdp_6in1, "gdp_4plus2": gdp_4plus2, "dsa_3in1": dsa_3in1}

    def _prove_trunk_kernels(self) -> None:
        if _NEMOCHONK_REFERENCE_MODE or not _gpu_metal_active():
            return
        layers = [layer for _, layer in self.named_modules()]
        formats = {
            (layer.scales.dtype, layer.bits) for layer in layers
            if type(layer) is HadamardRotatedQuantizedLinear and _signed_h32(layer)
            and layer.mode == "affine" and layer.group_size == 64
        }
        if any(type(layer) is NemoChonkMXFP8Linear for layer in layers):
            formats |= {(v.dtype, "fp8") for _, v in tree_flatten(self.parameters()) if v.dtype in (mx.bfloat16, mx.float16)}
        for dtype, bits in sorted(formats, key=str):
            if nemochonk_trunk.prove(dtype, bits):
                _record_native_decline("nemochonk_trunk", "One-pass verify multiplies failed their load check")

    # -- Online H32_in Rotation & Quantized Pack Preparation ----------------

    def install_hadamard_h32_in(
        self,
        hadamard_cfg: Optional[Mapping[str, Any]] = None,
        *,
        strict: bool = True,
        use_metal: bool = True,
    ) -> dict[str, int]:
        """Install online ``H32_in`` wrappers on matched linear boundaries ONLY."""
        cfg = hadamard_cfg if hadamard_cfg is not None else self.args.hadamard
        if not has_active_hadamard_modules(cfg):
            return {"installed": 0, "linear": 0, "switch": 0, "skipped_split_vocab": 0}
        assert cfg is not None
        modules_cfg = cfg.get("modules", {})
        translated_modules: dict[str, Any] = {}
        sublayer_blocks = self.args.sublayer_to_block
        for raw_path, entry in modules_cfg.items():
            canonical = _translate_module_path(str(raw_path), sublayer_blocks)
            if canonical is None:
                continue
            if canonical.startswith("mtp.") and self.mtp is None:
                continue
            leaf = canonical.rsplit(".", 1)[-1]
            if any(leaf.endswith(bad) or bad in leaf for bad in _NON_LINEAR_HADAMARD_SUFFIXES):
                raise ValueError(
                    f"Refusing online Hadamard rotation on non-linear boundary {canonical!r}"
                )
            translated_modules[canonical] = entry
        if not translated_modules:
            return {"installed": 0, "linear": 0, "switch": 0, "skipped_split_vocab": 0}
        eff_cfg = dict(cfg)
        eff_cfg["modules"] = translated_modules
        return install_hadamard_wrappers(self, eff_cfg, strict=strict, use_metal=use_metal)

    def prepare_quantized_modules(
        self,
        weights: Any = None,
        *,
        strict: bool = True,
        use_metal: bool = True,
    ) -> dict[str, int]:
        """Instantiate quantized modules and ALL online ``H32_in`` wrappers before strict load.

        Translates N10's ``mtplx_nemochonk_precision`` map once through
        ``map_nemochonk_weight_name``, creates matching ``QuantizedLinear``,
        unrotated ``QuantizedEmbedding`` (Bare-Speed), and ``NemoChonkMXFP8Linear``
        modules, and wraps all rotated linears via ``quant_hadamard``.
        """
        stats = {
            "quantized_linear": 0,
            "quantized_embedding": 0,
            "mxfp8_linear": 0,
            "hadamard_installed": 0,
        }
        sublayer_blocks = self.args.sublayer_to_block
        default_scale_dtype = (
            mx.float16
            if str(self.args.mtplx_precision_variant or "").lower() == "fp16"
            else mx.bfloat16
        )
        # Only enable dynamic MXFP8 activation rounding on layers with MXFP8 scales
        # when checkpoint quantization config explicitly requests qdynamic_act=True.
        q_cfg = self.args.quantization if isinstance(self.args.quantization, Mapping) else {}
        dynamic_act = bool(q_cfg.get("qdynamic_act", False))

        weight_map: dict[str, mx.array] = {}
        if isinstance(weights, Mapping):
            weight_map = {str(k): v for k, v in weights.items() if isinstance(v, mx.array)}
        elif isinstance(weights, (list, tuple)):
            for item in weights:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) == 2
                    and isinstance(item[0], str)
                    and isinstance(item[1], mx.array)
                ):
                    weight_map[item[0]] = item[1]

        # Experts keep the layout they were given: the pack's, or the kernels' own.
        for path, mod in self.named_modules():
            if isinstance(mod, NemoChonkSwitchLinear):
                for leaf in ("weight", "scales"):
                    given = weight_map.get(f"{path}.{leaf}")
                    if given is not None and given.ndim == 4:
                        setattr(mod, leaf, mx.zeros(given.shape, dtype=given.dtype))

        def _scale_dtype_for(mod_path: str) -> mx.Dtype:
            sc = weight_map.get(f"{mod_path}.scales")
            if sc is not None and sc.dtype in (mx.float16, mx.bfloat16, mx.float32):
                return sc.dtype
            return default_scale_dtype

        # 1. Translate N10 precision map once through map_nemochonk_weight_name.
        translated_precision = translate_nemochonk_precision_map(
            self.args.mtplx_nemochonk_precision,
            sublayer_blocks,
        )
        hadamard_modules: dict[str, dict[str, Any]] = {}
        if isinstance(self.args.hadamard, Mapping):
            raw_hmods = self.args.hadamard.get("modules")
            if isinstance(raw_hmods, Mapping):
                for raw_k, entry in raw_hmods.items():
                    canon = _translate_module_path(str(raw_k), sublayer_blocks)
                    if canon is None or (canon.startswith("mtp.") and self.mtp is None):
                        continue
                    hadamard_modules[canon] = dict(entry) if isinstance(entry, Mapping) else {}

        for mod_path, spec in translated_precision.items():
            if mod_path.startswith("mtp.") and self.mtp is None:
                continue
            slot = _resolve_model_slot(self, mod_path)
            if slot is None:
                if strict:
                    raise KeyError(f"Precision map module {mod_path!r} not found in model")
                continue
            parent, leaf_key, mod = slot
            mode = str(spec.get("mode", "affine"))
            bits = int(spec.get("bits", 8))
            gs = int(spec.get("group_size", 32 if mode in ("mxfp8", "mxfp4") else 64))
            h_block_raw = spec.get("hadamard_block")
            h_block = int(h_block_raw) if h_block_raw is not None else 0

            if isinstance(mod, nn.Embedding):
                if h_block > 0:
                    raise ValueError(
                        f"Refusing online Hadamard rotation on embedding module {mod_path!r}"
                    )
                num_emb, dims = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                qe = nn.QuantizedEmbedding(
                    num_emb, dims, group_size=gs, bits=bits, mode=mode
                )
                sd = _scale_dtype_for(mod_path)
                qe.scales = qe.scales.astype(sd)
                if "biases" in qe and qe.biases is not None:
                    qe.biases = qe.biases.astype(sd)
                _set_model_slot(parent, leaf_key, qe)
                stats["quantized_embedding"] += 1
                continue

            if isinstance(mod, nn.QuantizedEmbedding):
                if h_block > 0:
                    raise ValueError(
                        f"Refusing online Hadamard rotation on embedding module {mod_path!r}"
                    )
                if (mod.bits, mod.group_size, mod.mode) != (bits, gs, mode):
                    raise ValueError(
                        f"QuantizedEmbedding {mod_path!r} mismatch: "
                        f"({mod.bits}, {mod.group_size}, {mod.mode}) != ({bits}, {gs}, {mode})"
                    )
                continue

            if mode == "mxfp8":
                if isinstance(mod, nn.Linear):
                    out_dims, in_dims = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                    mxfp8_mod = NemoChonkMXFP8Linear(
                        in_dims, out_dims, group_size=gs, dynamic_act=dynamic_act
                    )
                    _set_model_slot(parent, leaf_key, mxfp8_mod)
                    stats["mxfp8_linear"] += 1
                elif not isinstance(mod, NemoChonkMXFP8Linear) and strict:
                    raise TypeError(
                        f"Expected nn.Linear or NemoChonkMXFP8Linear for {mod_path!r}, "
                        f"got {type(mod).__name__}"
                    )
                continue

            if isinstance(mod, nn.Linear):
                out_dims, in_dims = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                ql = nn.QuantizedLinear(
                    in_dims,
                    out_dims,
                    bias=("bias" in mod),
                    group_size=gs,
                    bits=bits,
                    mode=mode,
                )
                sd = _scale_dtype_for(mod_path)
                ql.scales = ql.scales.astype(sd)
                if "biases" in ql and ql.biases is not None:
                    ql.biases = ql.biases.astype(sd)
                _set_model_slot(parent, leaf_key, ql)
                stats["quantized_linear"] += 1
            elif isinstance(mod, (nn.QuantizedLinear, HadamardRotatedQuantizedLinear)):
                cur_mode = getattr(mod, "mode", "affine")
                if (int(mod.bits), int(mod.group_size), str(cur_mode)) != (bits, gs, mode):
                    raise ValueError(
                        f"Quantized linear {mod_path!r} mismatch: "
                        f"({mod.bits}, {mod.group_size}, {cur_mode}) != ({bits}, {gs}, {mode})"
                    )
            elif strict:
                raise TypeError(
                    f"Unsupported module type {type(mod).__name__} for precision entry {mod_path!r}"
                )

            if h_block > 0:
                hadamard_modules[mod_path] = {
                    "axis": "in",
                    "block_size": h_block,
                    "sign_mode": str(spec.get("sign_mode", "sandwich")),
                    "signs_dtype": "int8",
                }

        # 2. Instantiate NemoChonkMXFP8Linear for qscale_weight / weight_scale pairs.
        mxfp8_candidates: set[str] = set(self._mxfp8_module_paths)
        for k, v in weight_map.items():
            if not k.endswith(".scales"):
                continue
            stem = k[: -len(".scales")]
            w_arr = weight_map.get(f"{stem}.weight")
            if (
                w_arr is not None
                and w_arr.ndim == 2
                and w_arr.dtype == mx.uint32
                and v.dtype == mx.uint8
                and f"{stem}.biases" not in weight_map
            ):
                mxfp8_candidates.add(stem)

        for mod_path in sorted(mxfp8_candidates):
            if mod_path.startswith("mtp.") and self.mtp is None:
                continue
            slot = _resolve_model_slot(self, mod_path)
            if slot is None:
                continue
            parent, leaf_key, mod = slot
            if isinstance(mod, nn.Linear):
                out_dims, in_dims = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                if in_dims % 32 == 0:
                    mxfp8_mod = NemoChonkMXFP8Linear(
                        in_dims, out_dims, group_size=32, dynamic_act=dynamic_act
                    )
                    _set_model_slot(parent, leaf_key, mxfp8_mod)
                    stats["mxfp8_linear"] += 1

        # 3. Wrap all online-H32_in linear boundaries BEFORE super().load_weights().
        if hadamard_modules:
            base_had = dict(self.args.hadamard) if isinstance(self.args.hadamard, Mapping) else {}
            base_had["enabled"] = True
            base_had.setdefault("sign_mode", "sandwich")
            base_had.setdefault("signs_dtype", "int8")
            base_had.setdefault("signs_suffix", "hadamard_in_signs")
            base_had["modules"] = hadamard_modules
            h_res = self.install_hadamard_h32_in(base_had, strict=strict, use_metal=use_metal)
            stats["hadamard_installed"] = int(h_res["installed"])

        return stats

    # -- Consolidated Weight Sanitization with Immediate Per-Expert Release --

    def sanitize(
        self,
        weights: MutableMapping[str, mx.array],
        *,
        skip_mtp: bool = False,
        drop_vision: bool = True,
        drop_qscale_weight: bool = False,
    ) -> dict[str, mx.array]:
        """Map official consolidated Mistral 5 weights to this module tree.

        - Stacks per-expert MXFP4 weights while popping source tensors immediately
          to avoid doubling RAM.
        - By default (``drop_qscale_weight=False``), preserves and consumes ALL
          112 FP32 ``qscale_weight`` pairs (104 trunk + 8 MTP) into OCP MXFP8
          (packed ``uint32`` + E8M0 ``uint8`` scales) matching Mistral's exact
          reference numerics. Also supports N10 pre-quantized MXFP8 (``F8_E4M3``
          + ``.weight_scale``) and online-``H32_in`` speed packs.
        """
        sublayer_blocks = self.args.sublayer_to_block
        self._mxfp8_module_paths = set()
        out: dict[str, mx.array] = {}

        # Group per-expert keys by (owner_prefix, proj_name, leaf_kind) first.
        expert_groups: dict[tuple[str, str, str], dict[int, str]] = {}
        qscale_keys: dict[str, str] = {}
        non_expert_wscale_keys: dict[str, str] = {}
        other_keys: list[str] = []
        for raw_key in list(weights.keys()):
            if drop_vision and _is_vision_weight_key(raw_key):
                weights.pop(raw_key, None)
                continue
            if skip_mtp and raw_key.startswith("mtp_"):
                weights.pop(raw_key, None)
                continue
            m = _EXPERT_WEIGHT_RE.match(raw_key)
            if m is not None:
                owner = m.group(1)  # "layers.5" or "mtp_layers.0"
                exp_idx = int(m.group(4))
                proj = m.group(5)  # "w1" | "w2"
                leaf = m.group(6)  # "weight" | "weight_scale"
                expert_groups.setdefault((owner, proj, leaf), {})[exp_idx] = raw_key
            elif raw_key.endswith(".qscale_weight"):
                qscale_keys[raw_key[: -len(".qscale_weight")]] = raw_key
            elif raw_key.endswith(".weight_scale"):
                non_expert_wscale_keys[raw_key[: -len(".weight_scale")]] = raw_key
            else:
                other_keys.append(raw_key)

        # Stack each expert group and immediately pop source tensors to cap RAM.
        # On the GPU each group is stored the way the expert kernels read it.
        hooks = get_nemochonk_kernels()
        gpu_layout = hooks.moe_gpu_layout if _hooks_can_run_native(hooks) else None
        for (owner, proj, leaf), idx_map in sorted(expert_groups.items()):
            num_e = len(idx_map)
            tensors = [weights.pop(idx_map[e]) for e in range(num_e)]
            stacked = mx.stack(tensors, axis=0)
            del tensors
            mxfp4 = stacked.dtype == mx.uint8
            if mxfp4 and leaf == "weight":
                # OCP MXFP4 packed uint8 [E, N, K//2] -> MLX uint32 [E, N, K//8].
                stacked = stacked.view(mx.uint32)
            if mxfp4 and gpu_layout is not None:
                stacked = gpu_layout(stacked, down=proj == "w2")
            mx.eval(stacked)

            target_leaf = "scales" if leaf == "weight_scale" else "weight"
            if owner.startswith("mtp_layers."):
                mtp_idx = int(owner.split(".")[1])
                dst_key = f"mtp.layers.{mtp_idx}.mlp.{proj}.{target_leaf}"
            else:
                sub_idx = int(owner.split(".")[1])
                block_idx = sublayer_blocks[sub_idx]
                dst_key = f"model.layers.{block_idx}.mlp.{proj}.{target_leaf}"
            out[dst_key] = stacked
        gc.collect()

        # Consume ALL qscale_weight pairs into OCP MXFP8 unless explicitly dropped.
        for raw_stem, qs_key in sorted(qscale_keys.items()):
            qs_tensor = weights.pop(qs_key)
            if drop_qscale_weight:
                del qs_tensor
                continue
            w_key = f"{raw_stem}.weight"
            w_tensor = weights.pop(w_key, None)
            if w_tensor is None:
                del qs_tensor
                continue
            mapped_w = map_nemochonk_weight_name(w_key, sublayer_blocks)
            if mapped_w is not None and mapped_w.endswith(".weight"):
                mapped_stem = mapped_w[: -len(".weight")]
                packed_u32, e8m0 = quantize_weight_to_mxfp8(w_tensor, qs_tensor)
                mx.eval(packed_u32, e8m0)
                out[f"{mapped_stem}.weight"] = packed_u32
                out[f"{mapped_stem}.scales"] = e8m0
                self._mxfp8_module_paths.add(mapped_stem)
            del w_tensor, qs_tensor

        # Handle N10 pre-quantized MXFP8 non-expert pairs (*.weight + *.weight_scale).
        for raw_stem, ws_key in sorted(non_expert_wscale_keys.items()):
            ws_tensor = weights.pop(ws_key)
            w_key = f"{raw_stem}.weight"
            w_tensor = weights.pop(w_key, None)
            mapped_w = map_nemochonk_weight_name(w_key, sublayer_blocks)
            if mapped_w is not None and mapped_w.endswith(".weight"):
                mapped_stem = mapped_w[: -len(".weight")]
                out[f"{mapped_stem}.scales"] = mxfp8_scale_exponents(ws_tensor)
                if w_tensor is not None:
                    if w_tensor.dtype == mx.uint8 and w_tensor.ndim == 2:
                        w_tensor = mx.contiguous(w_tensor).view(mx.uint32)
                    out[f"{mapped_stem}.weight"] = w_tensor
                self._mxfp8_module_paths.add(mapped_stem)
            del ws_tensor, w_tensor

        # Map all remaining non-expert weights.
        for raw_key in other_keys:
            if raw_key not in weights:
                continue
            tensor = weights.pop(raw_key)
            mapped = map_nemochonk_weight_name(raw_key, sublayer_blocks)
            if mapped is None:
                continue
            # Native and reference paths both read these vectors in FP32.
            # Widen once before capture to keep the casts out of every replay.
            if mapped.rsplit(".", 1)[-1] in _FP32_GATE_LEAVES:
                tensor = tensor.astype(mx.float32)
            out[mapped] = tensor

        if skip_mtp or not any(k.startswith("mtp.") for k in out):
            self.mtp = None
            self._mxfp8_module_paths = {
                p for p in self._mxfp8_module_paths if not p.startswith("mtp.")
            }
        return out

    def attach_expert_stream(self, stream: Any) -> dict[str, mx.array]:
        """Give every routed layer its slots; returns the arrays under their weight names."""
        named: dict[str, mx.array] = {}
        for sublayer in stream.table.sublayers:
            block = self.args.sublayer_to_block[sublayer]
            mlp = self.model.layers[block].mlp
            mlp.stream = stream.layer(sublayer)
            w1, w1_scales, w2, w2_scales = mlp.stream.own
            for proj, weight, scales in (("w1", w1, w1_scales), ("w2", w2, w2_scales)):
                linear = getattr(mlp, proj)
                linear.num_experts, linear.weight, linear.scales = mlp.stream.slots, weight, scales
                named[f"model.layers.{block}.mlp.{proj}.weight"] = weight
                named[f"model.layers.{block}.mlp.{proj}.scales"] = scales
        blocks = [self.model.layers[self.args.sublayer_to_block[s]].mlp for s in stream.table.sublayers]
        for moe, after in zip(blocks, blocks[1:]):
            if after.has_shortcut:
                moe.stream.next, moe.stream.guess_next = after.stream, after.route_from
        self.expert_stream = self.model.expert_stream = stream
        # Pinned with the weights: recorded rounds bind it.
        self.expert_mailbox = named["expert_mailbox"] = stream.bank.mailbox
        self.expert_nobody = named["expert_nobody"] = stream.nobody
        return named

    def load_weights(self, file_or_weights, strict: bool = True):
        self.prepare_quantized_modules(file_or_weights, strict=strict)
        res = super().load_weights(file_or_weights, strict=strict)
        self.pack_fused_projections(eval_and_alias=True)
        return res


def _resolve_model_slot(root: Any, dotted_path: str) -> tuple[Any, str | int, Any] | None:
    if not dotted_path:
        return None
    parts = dotted_path.split(".")
    parent: Any = root
    for seg in parts[:-1]:
        if seg.isdigit():
            idx = int(seg)
            if isinstance(parent, (list, tuple)) and 0 <= idx < len(parent):
                parent = parent[idx]
            elif isinstance(parent, Mapping) and seg in parent:
                parent = parent[seg]
            else:
                return None
        elif isinstance(parent, Mapping) and seg in parent:
            parent = parent[seg]
        elif hasattr(parent, seg):
            parent = getattr(parent, seg)
        else:
            return None
    leaf = parts[-1]
    if leaf.isdigit():
        idx = int(leaf)
        if isinstance(parent, list) and 0 <= idx < len(parent):
            return parent, idx, parent[idx]
        if isinstance(parent, Mapping) and leaf in parent:
            return parent, leaf, parent[leaf]
        return None
    if isinstance(parent, Mapping) and leaf in parent:
        return parent, leaf, parent[leaf]
    if hasattr(parent, leaf):
        return parent, leaf, getattr(parent, leaf)
    return None


def _set_model_slot(parent: Any, leaf_key: str | int, value: nn.Module) -> None:
    if isinstance(leaf_key, int):
        parent[leaf_key] = value
    elif isinstance(parent, nn.Module):
        setattr(parent, leaf_key, value)
    elif isinstance(parent, dict):
        parent[leaf_key] = value
    else:
        setattr(parent, leaf_key, value)


def _translate_module_path(
    raw_key: str, sublayer_to_block: Sequence[int]
) -> Optional[str]:
    """Translate a raw or canonical module/weight key to canonical dotted module path."""
    key = str(raw_key).strip()
    if not key:
        return None
    probe = key if key.endswith(".weight") else f"{key}.weight"
    mapped = map_nemochonk_weight_name(probe, sublayer_to_block)
    if mapped is None:
        return None
    return mapped[: -len(".weight")] if mapped.endswith(".weight") else mapped


def translate_nemochonk_precision_map(
    precision_map: Optional[Mapping[str, Mapping[str, Any]]],
    sublayer_to_block: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Translate N10's ``mtplx_nemochonk_precision`` keys once via ``map_nemochonk_weight_name``."""
    if not precision_map:
        return {}
    translated: dict[str, dict[str, Any]] = {}
    for raw_key, spec in precision_map.items():
        if not isinstance(spec, Mapping):
            continue
        mod_path = _translate_module_path(str(raw_key), sublayer_to_block)
        if mod_path is None:
            continue
        translated[mod_path] = dict(spec)
    return translated


def _is_vision_weight_key(key: str) -> bool:
    return key.startswith(
        (
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
            "mm_embeddings.vision_encoder.",
            "mm_embeddings.patch_merger.",
            "mm_embeddings.pre_mm_projector_norm.",
            "mm_embeddings.vision_language_projection.",
        )
    ) or ".image_tokens_fake_quantizer" in key


def _map_layer_subname(rest: str) -> str:
    """Translate a per-sublayer consolidated Mistral 5 suffix to MTPLX module path."""
    m = _CONNECTION_LOGIT_RE.match(rest)
    if m is not None:
        branch, kind = m.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest[len("attention_norm.") :]
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest[len("ffn_norm.") :]
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest[len("shortcut_moe_pre_norm.") :]
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest == "attention.o_norm.weight":
        return "self_attn.o_norm"
    if rest in (
        "attention.q_conv1d.weight",
        "attention.k_conv1d.weight",
        "attention.v_conv1d.weight",
    ):
        return "self_attn." + rest[len("attention.") : -len(".weight")]
    if rest.startswith("attention."):
        return "self_attn." + rest[len("attention.") :]
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest[len("ffn.ffn.") :]
    if rest.startswith("feed_forward."):
        return "mlp." + rest[len("feed_forward.") :]
    if rest.startswith(
        ("gate.", "router_biases", "routed_expert_", "shared_experts.")
    ):
        return f"mlp.{rest}"
    return rest


def map_nemochonk_weight_name(
    raw_name: str, sublayer_to_block: Sequence[int]
) -> Optional[str]:
    """Map one non-expert consolidated Mistral 5 key (including sidecars) to ``Model`` path."""
    if _is_vision_weight_key(raw_name):
        return None
    if raw_name.startswith("tok_embeddings."):
        return "model.embed_tokens." + raw_name[len("tok_embeddings.") :]
    if raw_name.startswith("mm_embeddings.tok_embeddings."):
        return "model.embed_tokens." + raw_name[len("mm_embeddings.tok_embeddings.") :]
    if raw_name.startswith("norm."):
        return "model.norm." + raw_name[len("norm.") :]
    if raw_name.startswith("output."):
        return "lm_head." + raw_name[len("output.") :]
    if raw_name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    # MTP keys
    if raw_name.startswith("mtp_linear."):
        return "mtp.mtp_linear." + raw_name[len("mtp_linear.") :]
    if raw_name.startswith("mtp_norm."):
        return "mtp.mtp_norm." + raw_name[len("mtp_norm.") :]
    if raw_name.startswith("mtp_norm_e."):
        return "mtp.mtp_norm_e." + raw_name[len("mtp_norm_e.") :]
    if raw_name.startswith("mtp_norm_h."):
        return "mtp.mtp_norm_h." + raw_name[len("mtp_norm_h.") :]
    if raw_name.startswith("mtp_layers."):
        parts = raw_name.split(".", 2)
        if len(parts) == 3:
            return f"mtp.layers.{int(parts[1])}.{_map_layer_subname(parts[2])}"

    # Trunk sublayer keys -> logical block index
    m = _SUBLAYER_WEIGHT_RE.match(raw_name)
    if m is not None:
        sub_idx = int(m.group(1))
        if sub_idx >= len(sublayer_to_block):
            raise ValueError(
                f"Sublayer index {sub_idx} in {raw_name!r} exceeds pattern len {len(sublayer_to_block)}"
            )
        block_idx = sublayer_to_block[sub_idx]
        return f"model.layers.{block_idx}.{_map_layer_subname(m.group(2))}"

    return raw_name


__all__ = [
    "DraftShortlistLMHead",
    "MODEL_TYPE",
    "Model",
    "ModelArgs",
    "NEMOCHONK_HYBRID_PATTERN",
    "NEMOCHONK_NATIVE_SAMPLING_DEFAULTS",
    "NemoChonkBlock",
    "NemoChonkBlockSpec",
    "NemoChonkDSAAttention",
    "NemoChonkDSACache",
    "NemoChonkDSAIndexer",
    "NemoChonkDenseFFN",
    "NemoChonkGDPAttention",
    "NemoChonkGDPCache",
    "NemoChonkKernelHooks",
    "NemoChonkLatentMoE",
    "NemoChonkMTP",
    "NemoChonkMTPDecoderLayer",
    "NemoChonkMXFP8Linear",
    "NemoChonkModel",
    "NemoChonkSModeConfig",
    "NemoChonkSwitchLinear",
    "SUPPORTED_MODEL_TYPES",
    "WideResidualConnection",
    "WideResidualReadout",
    "build_nemochonk_kernel_hooks",
    "clamped_relu2",
    "dequantize_fp8_e4m3_group",
    "get_nemochonk_kernels",
    "install_nemochonk_kernels",
    "map_nemochonk_weight_name",
    "mxfp8_scale_exponents",
    "nemochonk_decline_counters",
    "nemochonk_native_route_status",
    "nemochonk_reference_mode",
    "parse_hybrid_layer_pattern",
    "quantize_fp8_e4m3_group",
    "quantize_weight_to_mxfp8",
    "require_nemochonk_native_route",
    "reset_nemochonk_decline_counters",
    "reset_nemochonk_kernel_discovery",
    "rms_norm_gated_mamba2",
    "translate_nemochonk_precision_map",
]
