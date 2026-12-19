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

import gc
import math
import re
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs

from mtplx.quant_hadamard import (
    fwht_block,
    has_active_hadamard_modules,
    install_hadamard_wrappers,
    inverse_sign_mode,
)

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

_NON_LINEAR_HADAMARD_SUFFIXES = (
    "conv1d",
    "norm",
    "router_biases",
    "A_log",
    "dt_bias",
    "read_logit",
    "write_logit",
    "retention_logit",
)


# ---------------------------------------------------------------------------
# Kernel ABI seam for N9 Metal kernels (mtplx.kernels.nemochonk_kernels)
# ---------------------------------------------------------------------------


@dataclass
class NemoChonkKernelHooks:
    """Typed optional Metal kernel hooks populated by N9.

    Any slot left ``None`` executes the exact MLX reference math. Every hook
    must match the documented tensor shapes, dtypes, and numerical contracts:

    - ``wide_read_rms_norm(streams, read_logit, weight, eps) -> normed``
      ``streams`` [B, T, S, D], ``read_logit`` [S], ``weight`` [D] -> [B, T, D].
    - ``wide_read2_rms_norm(streams, rl1, w1, eps1, rl2, w2, eps2) -> (y1, y2)``
      Dual read+RMSNorm sharing one pass over ``streams`` [B, T, S, D].
    - ``wide_write(streams, update, write_logit, retention_logit, max_forget) -> streams``
      ``streams`` [B, T, S, D], ``update`` [B, T, D] -> [B, T, S, D].
    - ``gdp_gates(decay_raw, beta_raw, a_log, dt_bias, lower_bound) -> (log_decay, beta)``
      ``decay_raw`` [B, T, H], ``beta_raw`` [B, T, H, K_h] -> FP32 ([B, T, H], [B, T, H, K_h]).
    - ``gdp_conv1d_silu(mixed_qkv, conv_weight, conv_state) -> (y, new_state, history)``
      ``mixed_qkv`` [B, T, C], ``conv_weight`` [C, K], ``conv_state`` [B, K-1, C]
      -> ``y`` [B, T, C], contiguous ``new_state`` [B, K-1, C], ``history`` [B, K-1+T, C].
    - ``gdp_householder_step(q, k, v, log_decay, beta, ssm_state, capture_snapshots)``
      ``q`` [B, T, H_k, D_k], ``k`` [B, T, H_k, K_h, D_k], ``v`` [B, T, H_v, K_h, D_v],
      ``log_decay`` [B, T, H_v] FP32, ``beta`` [B, T, H_v, K_h] FP32,
      ``ssm_state`` [B, H_v, D_v, D_k] FP32
      -> ``(out [B, T, H_v, D_v], final_state [B, H_v, D_v, D_k] FP32,
           snapshots [B, T+1, H_v, D_v, D_k] FP32 | None)``.
    - ``rms_norm_gated_mamba2(x, gate, weight, eps, group_size) -> out``
      ``x`` [B, T, H_v*D_v], ``gate`` [B, T, H_v*D_v], ``weight`` [H_v*D_v]
      -> grouped RMSNorm(x * silu(gate)) * weight.
    - ``dsa_indexer_scores(q_fp8, q_scales, weights, k_fp8, k_scales, offset) -> scores``
      FP8 UE8M0 Lightning indexer score matrix [B, T, L] in FP32.
    - ``dsa_sparse_mqa_attend(q, kv_fp8_or_dense, kv_scales, topk_indices, scale) -> out``
      Sparse MQA output [B, T, H_q, D].
    - ``latent_moe_mxfp4(z, topk_ids, topk_weights, w1_w, w1_s, w2_w, w2_s, clamp_scale) -> latent``
      Routed expert sum [N, D_lat] BEFORE ``routed_expert_norm`` and ``routed_expert_up_proj``.
    - ``clamped_relu2(x, clamp_scale) -> out``
    - ``lm_head_f32(h, weight, scales, biases, group_size, bits, mode) -> logits_f32``
    """

    wide_read_rms_norm: Optional[Callable[..., mx.array]] = None
    wide_read2_rms_norm: Optional[Callable[..., tuple[mx.array, mx.array]]] = None
    wide_write: Optional[Callable[..., mx.array]] = None
    gdp_gates: Optional[Callable[..., tuple[mx.array, mx.array]]] = None
    gdp_conv1d_silu: Optional[
        Callable[..., tuple[mx.array, mx.array, mx.array]]
    ] = None
    gdp_householder_step: Optional[
        Callable[..., tuple[mx.array, mx.array, Optional[mx.array]]]
    ] = None
    rms_norm_gated_mamba2: Optional[Callable[..., mx.array]] = None
    dsa_indexer_scores: Optional[Callable[..., mx.array]] = None
    dsa_sparse_mqa_attend: Optional[Callable[..., mx.array]] = None
    latent_moe_mxfp4: Optional[Callable[..., mx.array]] = None
    clamped_relu2: Optional[Callable[..., mx.array]] = None
    lm_head_f32: Optional[Callable[..., mx.array]] = None


_ACTIVE_KERNEL_HOOKS: NemoChonkKernelHooks = NemoChonkKernelHooks()
_KERNEL_AUTODISCOVERY_DONE = False


def install_nemochonk_kernels(hooks: NemoChonkKernelHooks | None) -> NemoChonkKernelHooks:
    """Install or reset the process-wide N9 Metal kernel hook table."""
    global _ACTIVE_KERNEL_HOOKS, _KERNEL_AUTODISCOVERY_DONE
    _ACTIVE_KERNEL_HOOKS = NemoChonkKernelHooks() if hooks is None else hooks
    _KERNEL_AUTODISCOVERY_DONE = True
    return _ACTIVE_KERNEL_HOOKS


def get_nemochonk_kernels() -> NemoChonkKernelHooks:
    """Return active kernel hooks, auto-probing ``mtplx.kernels.nemochonk_kernels`` once."""
    global _ACTIVE_KERNEL_HOOKS, _KERNEL_AUTODISCOVERY_DONE
    if not _KERNEL_AUTODISCOVERY_DONE:
        _KERNEL_AUTODISCOVERY_DONE = True
        try:
            from mtplx.kernels import nemochonk_kernels as _nk  # type: ignore[import-not-found]
        except ImportError:
            return _ACTIVE_KERNEL_HOOKS
        builder = getattr(_nk, "build_kernel_hooks", None)
        if callable(builder):
            loaded = builder()
            if isinstance(loaded, NemoChonkKernelHooks):
                _ACTIVE_KERNEL_HOOKS = loaded
    return _ACTIVE_KERNEL_HOOKS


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

    dense_trunk_quant: Literal["none", "q4", "nvfp4", "q8"] = "none"
    dense_trunk_group_size: int = 64
    output_weight_q8: bool = False
    output_weight_group_size: int = 64
    mtp_fp8_kv: bool = False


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
    # Optional quantization metadata for converted packs
    quantization: Optional[dict[str, Any]] = None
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
            prefill_chunk_size=int(text.get("prefill_chunk_size", 1024)),
        )


# ---------------------------------------------------------------------------
# Numerics: Clamped ReLU^2, FP8 E4M3fn UE8M0, Mamba2 Gated RMSNorm
# ---------------------------------------------------------------------------


def clamped_relu2(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Apply tanh-clamped squared ReLU preserving NaN and BF16 rounding point."""
    hook = get_nemochonk_kernels().clamped_relu2
    if hook is not None:
        return hook(x, clamp_scale)
    scale = float(clamp_scale)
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
    sub_code = mx.minimum(mx.round(abs_val * 512.0).astype(mx.uint32), _u32(7))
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


def rms_norm_gated_mamba2(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    *,
    eps: float,
    group_size: int,
) -> mx.array:
    """Mamba2-order gated RMSNorm: apply SiLU gate FIRST, then grouped RMSNorm."""
    hook = get_nemochonk_kernels().rms_norm_gated_mamba2
    if hook is not None:
        return hook(x, gate, weight, eps, group_size)
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    n_groups = dim // group_size
    xf = x.astype(mx.float32).reshape(*orig_shape[:-1], n_groups, group_size)
    gf = gate.astype(mx.float32).reshape(*orig_shape[:-1], n_groups, group_size)
    gated = xf * nn.silu(gf)
    inv_rms = mx.rsqrt(mx.mean(gated * gated, axis=-1, keepdims=True) + float(eps))
    wf = weight.astype(mx.float32).reshape(n_groups, group_size)
    out = (gated * inv_rms * wf).reshape(orig_shape)
    return out.astype(x.dtype)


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
        """Read ``[B, T, S, D]`` -> ``[B, T, D]`` using ``sigmoid(read_logit)``."""
        factors = mx.sigmoid(self.read_logit.astype(mx.float32))
        mixed = mx.sum(
            streams.astype(mx.float32) * factors.reshape(1, 1, self.num_streams, 1),
            axis=-2,
        )
        return mixed.astype(streams.dtype)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        hook = get_nemochonk_kernels().wide_read_rms_norm
        if hook is not None:
            return hook(streams, self.read_logit, norm.weight, float(norm.eps))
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
        hook = get_nemochonk_kernels().wide_write
        if hook is not None:
            return hook(
                streams,
                update,
                self.write_logit,
                self.retention_logit,
                self.max_forget,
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


# ---------------------------------------------------------------------------
# Caches: GDP (with O(1) Householder rollback & contiguous conv guard) & DSA
# ---------------------------------------------------------------------------


class NemoChonkGDPCache:
    """Recurrent + causal conv state for one GDP layer with O(1) rollback.

    - ``ssm_state``: FP32 ``[B, H_v, D_v, D_k]`` (24 MiB/seq across 32 Nano layers).
    - ``conv_state``: detached contiguous ``[B, K_conv - 1, C_qkv]`` (OOM guard).
    - ``ssm_snapshots`` / ``conv_history``: populated during speculative verify
      (``capture_rollback=True``) so ``rollback_to(accepted)`` or ``trim(n)``
      restores exact pre-rejection state in O(1) slice time without recompute.
    """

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
        self.conv_history: Optional[mx.array] = None
        self.last_step_tokens: int = 0

    def is_trimmable(self) -> bool:
        return self.ssm_snapshots is not None and self.conv_history is not None

    def commit_rollback_window(self) -> None:
        """Drop transient verify snapshots once tokens are accepted/rolled back."""
        self.ssm_snapshots = None
        self.conv_history = None
        self.last_step_tokens = 0

    def rollback_to(self, accepted_tokens: int) -> None:
        """O(1) rollback to state after ``accepted_tokens`` (``0 <= k <= last_step_tokens``)."""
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
        # Always detach with mx.contiguous so history buffer can be freed immediately.
        self.ssm_state = mx.contiguous(self.ssm_snapshots[:, k])
        if state_len > 0:
            self.conv_state = mx.contiguous(self.conv_history[:, k : k + state_len, :])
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


class NemoChonkDSACache:
    """Rewindable KV + Lightning indexer K cache for one DSA MQA layer.

    When ``fp8_kv_cache=True`` (trunk DSA layers):
    - ``k_fp8``, ``v_fp8``: uint8 ``[B, L, head_dim]`` (256 B + 256 B = 512 B/tok)
    - ``k_scales``, ``v_scales``: float32 ``[B, L, head_dim // 128]`` (8 B + 8 B = 16 B/tok)
      => 528 B/tok for KV.
    When ``fp8_indexer=True``:
    - ``idx_k_fp8``: uint8 ``[B, L, index_head_dim]`` (128 B/tok)
    - ``idx_k_scales``: float32 ``[B, L, index_head_dim // 128]`` (4 B/tok)
      => 132 B/tok for indexer.
    Total per trunk DSA layer = 660 B/tok (x 8 layers = 5,280 B/tok).
    """

    def __init__(
        self,
        *,
        head_dim: int,
        index_head_dim: int,
        fp8_kv_cache: bool = True,
        fp8_indexer: bool = True,
        kv_group_size: int = 128,
    ):
        self.head_dim = int(head_dim)
        self.index_head_dim = int(index_head_dim)
        self.fp8_kv_cache = bool(fp8_kv_cache)
        self.fp8_indexer = bool(fp8_indexer)
        self.kv_group_size = int(kv_group_size)
        self.offset: int = 0

        # Attention KV buffers
        self.k_cache: Optional[mx.array] = None
        self.v_cache: Optional[mx.array] = None
        self.k_scales: Optional[mx.array] = None
        self.v_scales: Optional[mx.array] = None

        # Indexer K buffers
        self.idx_k_cache: Optional[mx.array] = None
        self.idx_k_scales: Optional[mx.array] = None

    def is_trimmable(self) -> bool:
        return True

    def append_kv(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array, Optional[mx.array], Optional[mx.array]]:
        """Append ``k, v`` of shape ``[B, T, D]`` and return full cached arrays."""
        if self.fp8_kv_cache:
            k_q, k_s = quantize_fp8_e4m3_group(k, self.kv_group_size)
            v_q, v_s = quantize_fp8_e4m3_group(v, self.kv_group_size)
            if self.k_cache is None:
                self.k_cache = k_q
                self.v_cache = v_q
                self.k_scales = k_s
                self.v_scales = v_s
            else:
                assert self.v_cache is not None and self.k_scales is not None and self.v_scales is not None
                self.k_cache = mx.concatenate([self.k_cache, k_q], axis=1)
                self.v_cache = mx.concatenate([self.v_cache, v_q], axis=1)
                self.k_scales = mx.concatenate([self.k_scales, k_s], axis=1)
                self.v_scales = mx.concatenate([self.v_scales, v_s], axis=1)
        else:
            if self.k_cache is None:
                self.k_cache = k
                self.v_cache = v
            else:
                assert self.v_cache is not None
                self.k_cache = mx.concatenate([self.k_cache, k], axis=1)
                self.v_cache = mx.concatenate([self.v_cache, v], axis=1)
        self.offset = int(self.k_cache.shape[1])
        assert self.v_cache is not None
        return self.k_cache, self.v_cache, self.k_scales, self.v_scales

    def append_indexer_k(self, k_idx: mx.array) -> tuple[mx.array, Optional[mx.array]]:
        """Append normalized indexer keys ``[B, T, D_idx]`` and return full cached keys."""
        if self.fp8_indexer:
            k_q, k_s = quantize_fp8_e4m3_group(
                k_idx,
                self.index_head_dim,
                amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR,
            )
            if self.idx_k_cache is None:
                self.idx_k_cache = k_q
                self.idx_k_scales = k_s
            else:
                assert self.idx_k_scales is not None
                self.idx_k_cache = mx.concatenate([self.idx_k_cache, k_q], axis=1)
                self.idx_k_scales = mx.concatenate([self.idx_k_scales, k_s], axis=1)
        else:
            if self.idx_k_cache is None:
                self.idx_k_cache = k_idx
            else:
                self.idx_k_cache = mx.concatenate([self.idx_k_cache, k_idx], axis=1)
        return self.idx_k_cache, self.idx_k_scales

    def trim(self, n: int) -> int:
        """Exact O(1) rewind of ``n`` trailing tokens across KV and indexer caches."""
        drop = min(max(0, int(n)), self.offset)
        if drop <= 0:
            return 0
        keep = self.offset - drop
        if keep == 0:
            self.k_cache = None
            self.v_cache = None
            self.k_scales = None
            self.v_scales = None
            self.idx_k_cache = None
            self.idx_k_scales = None
        else:
            if self.k_cache is not None:
                self.k_cache = mx.contiguous(self.k_cache[:, :keep])
            if self.v_cache is not None:
                self.v_cache = mx.contiguous(self.v_cache[:, :keep])
            if self.k_scales is not None:
                self.k_scales = mx.contiguous(self.k_scales[:, :keep])
            if self.v_scales is not None:
                self.v_scales = mx.contiguous(self.v_scales[:, :keep])
            if self.idx_k_cache is not None:
                self.idx_k_cache = mx.contiguous(self.idx_k_cache[:, :keep])
            if self.idx_k_scales is not None:
                self.idx_k_scales = mx.contiguous(self.idx_k_scales[:, :keep])
        self.offset = keep
        return drop

    def bytes_per_token(self) -> int:
        kv_bytes = (
            2 * self.head_dim + 2 * (self.head_dim // self.kv_group_size) * 4
            if self.fp8_kv_cache
            else 4 * self.head_dim
        )
        idx_bytes = (
            self.index_head_dim + (self.index_head_dim // self.index_head_dim) * 4
            if self.fp8_indexer
            else 2 * self.index_head_dim
        )
        return kv_bytes + idx_bytes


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

    def _causal_conv1d_silu(
        self,
        mixed_qkv: mx.array,
        cache: Optional[NemoChonkGDPCache],
        *,
        capture_rollback: bool,
    ) -> mx.array:
        B, T, C = mixed_qkv.shape
        K = self.conv_kernel_size
        state_len = K - 1
        conv_w = mx.concatenate([self.q_conv1d, self.k_conv1d, self.v_conv1d], axis=0)

        if cache is not None and cache.conv_state is not None:
            prev_state = cache.conv_state
        else:
            prev_state = mx.zeros((B, state_len, C), dtype=mixed_qkv.dtype)

        hook = get_nemochonk_kernels().gdp_conv1d_silu
        if hook is not None:
            y, new_state, history = hook(mixed_qkv, conv_w, prev_state)
            if cache is not None:
                cache.conv_state = mx.contiguous(new_state)
                cache.conv_history = mx.contiguous(history) if capture_rollback else None
            return y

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
        return nn.silu(acc).astype(mixed_qkv.dtype)

    def _compute_gates(
        self, decay_raw: mx.array, beta_raw: mx.array
    ) -> tuple[mx.array, mx.array]:
        hook = get_nemochonk_kernels().gdp_gates
        if hook is not None:
            return hook(
                decay_raw, beta_raw, self.A_log, self.dt_bias, self.decay_lower_bound
            )
        log_decay = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            decay_raw.astype(mx.float32) + self.dt_bias.astype(mx.float32)
        )
        if self.decay_lower_bound is not None:
            log_decay = mx.maximum(log_decay, float(self.decay_lower_bound))
        beta = mx.sigmoid(beta_raw.astype(mx.float32))
        return log_decay, beta

    def __call__(
        self,
        x: mx.array,
        cache: Optional[NemoChonkGDPCache] = None,
        *,
        capture_rollback: bool = False,
    ) -> mx.array:
        B, T, _ = x.shape
        q_raw = self.wq(x)
        k_raw = self.wk(x)
        v_raw = self.wv(x)
        gate = self.wo_gate(x)
        decay_raw = self.w_decay(x)
        beta_raw = self.w_beta(x).reshape(B, T, self.n_v_heads, self.num_householder)

        mixed_qkv = mx.concatenate([q_raw, k_raw, v_raw], axis=-1)
        conv_qkv = self._causal_conv1d_silu(
            mixed_qkv, cache, capture_rollback=capture_rollback
        )

        q = conv_qkv[:, :, : self.q_dim].reshape(B, T, self.n_qk_heads, self.qk_head_dim)
        k = conv_qkv[:, :, self.q_dim : self.q_dim + self.k_dim].reshape(
            B, T, self.n_qk_heads, self.num_householder, self.qk_head_dim
        )
        v = conv_qkv[:, :, self.q_dim + self.k_dim :].reshape(
            B, T, self.n_v_heads, self.num_householder, self.v_head_dim
        )

        log_decay, beta = self._compute_gates(decay_raw, beta_raw)

        if cache is not None and cache.ssm_state is not None:
            state = cache.ssm_state.astype(mx.float32)
        else:
            state = mx.zeros(
                (B, self.n_v_heads, self.v_head_dim, self.qk_head_dim),
                dtype=mx.float32,
            )

        hook = get_nemochonk_kernels().gdp_householder_step
        if hook is not None:
            core_out, final_state, snapshots = hook(
                q, k, v, log_decay, beta, state, capture_rollback
            )
        else:
            core_out, final_state, snapshots = self._householder_recurrence_ref(
                q, k, v, log_decay, beta, state, capture_snapshots=capture_rollback
            )

        if cache is not None:
            cache.ssm_state = mx.contiguous(final_state)
            cache.offset += T
            if capture_rollback:
                cache.ssm_snapshots = snapshots
                cache.last_step_tokens = T
            else:
                cache.commit_rollback_window()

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
        log_decay: mx.array,
        beta: mx.array,
        state: mx.array,
        *,
        capture_snapshots: bool,
    ) -> tuple[mx.array, mx.array, Optional[mx.array]]:
        """Reference GDP recurrence: single decay, H ordered Householder updates, then scaled q read."""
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

        decay_factor = mx.exp(log_decay)  # [B, T, H_v]
        S = state
        outputs: list[mx.array] = []
        snaps: Optional[list[mx.array]] = [S] if capture_snapshots else None

        for t in range(T):
            # 1. Single per-token decay applied once before the Householder chain.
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
        offset: int,
    ) -> tuple[mx.array, mx.array]:
        """Compute causal indexer scores and top-k indices ``[B, T, K]`` (-1 padded)."""
        B, T, _ = x.shape
        q_in = self.q_input_norm(x)
        q = self.wq_b(q_in).reshape(B, T, self.n_heads, self.head_dim)
        k_new = self.k_norm(self.wk(x))
        weights = self.weights_proj(x).astype(mx.float32) * self.weights_scale

        if cache is not None:
            k_cached, k_scales = cache.append_indexer_k(k_new)
        elif self.fp8_indexer:
            k_cached, k_scales = quantize_fp8_e4m3_group(
                k_new, self.head_dim, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
            )
        else:
            k_cached, k_scales = k_new, None

        L = int(k_cached.shape[1])
        hook = get_nemochonk_kernels().dsa_indexer_scores
        if hook is not None and self.fp8_indexer:
            q_fp8, q_scales = quantize_fp8_e4m3_group(
                q, self.head_dim, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
            )
            scores = hook(
                q_fp8,
                q_scales.squeeze(-1),
                weights,
                k_cached,
                k_scales.squeeze(-1) if k_scales is not None else None,
                offset,
            )
        else:
            if self.fp8_indexer:
                q_fp8, q_scales = quantize_fp8_e4m3_group(
                    q, self.head_dim, amax_floor=_DEFAULT_INDEXER_AMAX_FLOOR
                )
                qf = dequantize_fp8_e4m3_group(
                    q_fp8, q_scales, group_size=self.head_dim, dtype=mx.float32
                )
                assert k_scales is not None
                kf = dequantize_fp8_e4m3_group(
                    k_cached, k_scales, group_size=self.head_dim, dtype=mx.float32
                )
            else:
                qf = q.astype(mx.float32)
                kf = k_cached.astype(mx.float32)
            # ReLU-weighted Lightning indexer score: sum_h w[b, t, h] * relu(q[b,t,h] . k[b,l])
            dots = mx.einsum("bthd,bld->bthl", qf, kf)
            scores = mx.sum(mx.maximum(dots, 0.0) * weights[:, :, :, None], axis=2)

        q_pos = mx.arange(offset, offset + T, dtype=mx.int32)[:, None]
        k_pos = mx.arange(L, dtype=mx.int32)[None, :]
        causal = k_pos <= q_pos  # [T, L]
        masked_scores = mx.where(causal[None, :, :], scores, mx.array(-1e30, dtype=mx.float32))

        k_sel = min(self.topk, L)
        if k_sel >= L:
            all_idx = mx.broadcast_to(k_pos[None, :, :], (B, T, L))
            topk_indices = mx.where(causal[None, :, :], all_idx, mx.array(-1, dtype=mx.int32))
            return masked_scores, topk_indices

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

    def __call__(
        self,
        x: mx.array,
        cache: Optional[NemoChonkDSACache] = None,
        *,
        shared_topk_indices: Optional[mx.array] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        B, T, _ = x.shape
        offset = cache.offset if cache is not None else 0

        q = self.wq(x).reshape(B, T, self.n_heads, self.head_dim)
        k_new = self.wk(x).reshape(B, T, self.n_kv_heads * self.head_dim)
        v_new = self.wv(x).reshape(B, T, self.n_kv_heads * self.head_dim)

        topk_indices = shared_topk_indices
        if self.indexer is not None:
            _, topk_indices = self.indexer(x, cache, offset=offset)

        if cache is not None:
            k_raw, v_raw, k_scales, v_scales = cache.append_kv(k_new, v_new)
        elif self.fp8_kv_cache:
            k_raw, k_scales = quantize_fp8_e4m3_group(k_new, self.kv_group_size)
            v_raw, v_scales = quantize_fp8_e4m3_group(v_new, self.kv_group_size)
        else:
            k_raw, v_raw, k_scales, v_scales = k_new, v_new, None, None

        L = int(k_raw.shape[1])
        hook = get_nemochonk_kernels().dsa_sparse_mqa_attend
        if hook is not None and topk_indices is not None:
            kv_packed = mx.stack([k_raw, v_raw], axis=2)
            kv_s = (
                mx.stack([k_scales, v_scales], axis=2)
                if k_scales is not None and v_scales is not None
                else None
            )
            attn_out = hook(q, kv_packed, kv_s, topk_indices, self.scale)
        else:
            if self.fp8_kv_cache:
                assert k_scales is not None and v_scales is not None
                k_f = dequantize_fp8_e4m3_group(
                    k_raw, k_scales, group_size=self.kv_group_size, dtype=mx.float32
                )
                v_f = dequantize_fp8_e4m3_group(
                    v_raw, v_scales, group_size=self.kv_group_size, dtype=mx.float32
                )
            else:
                k_f = k_raw.astype(mx.float32)
                v_f = v_raw.astype(mx.float32)

            qf = q.astype(mx.float32)  # [B, T, H_q, D]
            if topk_indices is None or L <= self.topk:
                # Dense causal NoPE MQA (exact match when all causal rows fit in topk).
                kf_4d = k_f.reshape(B, L, self.n_kv_heads, self.head_dim)
                vf_4d = v_f.reshape(B, L, self.n_kv_heads, self.head_dim)
                if self.n_kv_heads == 1:
                    scores = mx.einsum("bthd,bld->bhtl", qf, k_f) * self.scale
                    q_pos = mx.arange(offset, offset + T, dtype=mx.int32)[:, None]
                    k_pos = mx.arange(L, dtype=mx.int32)[None, :]
                    mask = k_pos <= q_pos
                    scores = mx.where(mask[None, None, :, :], scores, mx.array(-1e30, dtype=mx.float32))
                    probs = mx.softmax(scores, axis=-1)
                    attn_out = mx.einsum("bhtl,bld->bthd", probs, v_f).astype(x.dtype)
                else:
                    repeat = self.n_heads // self.n_kv_heads
                    kf_r = mx.repeat(kf_4d, repeat, axis=2)
                    vf_r = mx.repeat(vf_4d, repeat, axis=2)
                    scores = mx.einsum("bthd,blhd->bhtl", qf, kf_r) * self.scale
                    q_pos = mx.arange(offset, offset + T, dtype=mx.int32)[:, None]
                    k_pos = mx.arange(L, dtype=mx.int32)[None, :]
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

        return self.wo(attn_out.reshape(B, T, self.n_heads * self.head_dim)), topk_indices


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
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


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
    ) -> mx.array:
        if self.mode == "dense":
            # mx.gather_mm expects rhs shape [E, K, N].
            return mx.gather_mm(
                x,
                self.weight.swapaxes(-1, -2),
                rhs_indices=indices,
                sorted_indices=sorted_indices,
            )
        biases = self.get("biases") if self.mode == "affine" else None
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            biases,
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

    def _route(self, router_input: mx.array) -> tuple[mx.array, mx.array]:
        # Force FP32 router logits and bias arithmetic to match training numerics.
        if isinstance(self.gate, nn.Linear):
            logits = router_input.astype(mx.float32) @ self.gate.weight.astype(mx.float32).T
        else:
            logits = self.gate(router_input).astype(mx.float32)
        scores = mx.sigmoid(logits)
        if self.router_biases is not None:
            bias = self.router_biases.astype(mx.float32)
            keys = (logits + bias) if self.router_bias_space == "logit" else (scores + bias)
        else:
            keys = scores
        k = min(self.top_k, self.num_experts)
        topk_ids = mx.argpartition(-keys, kth=k - 1, axis=-1)[..., :k].astype(mx.uint32)
        topk_scores = mx.take_along_axis(scores, topk_ids, axis=-1)
        denom = mx.maximum(mx.sum(topk_scores, axis=-1, keepdims=True), 1e-20)
        topk_weights = (topk_scores / denom) * self.routed_scale
        return topk_ids, topk_weights

    def __call__(
        self,
        ffn_input: mx.array,
        router_input: mx.array,
        down_proj_input: Optional[mx.array] = None,
    ) -> mx.array:
        B, T, D = ffn_input.shape
        N = B * T
        dp_in = router_input if down_proj_input is None else down_proj_input

        r_flat = router_input.reshape(N, D)
        dp_flat = dp_in.reshape(N, D)
        topk_ids, topk_weights = self._route(r_flat)  # [N, K], [N, K] FP32
        z = self.routed_expert_down_proj(dp_flat)  # [N, D_lat]

        hook = get_nemochonk_kernels().latent_moe_mxfp4
        if (
            hook is not None
            and isinstance(self.w1, NemoChonkSwitchLinear)
            and isinstance(self.w2, NemoChonkSwitchLinear)
            and self.w1.mode == "mxfp4"
            and self.w2.mode == "mxfp4"
        ):
            routed_sum = hook(
                z,
                topk_ids,
                topk_weights,
                self.w1.weight,
                self.w1.scales,
                self.w2.weight,
                self.w2.scales,
                self.clamp_scale,
            )
        else:
            # [N, 1, 1, D_lat] -> [N, K, 1, I] -> [N, K, 1, D_lat]
            h1 = self.w1(z[:, None, None, :], topk_ids)
            act = clamped_relu2(h1, self.clamp_scale)
            h2 = self.w2(act, topk_ids)[:, :, 0, :]  # [N, K, D_lat]
            routed_sum = mx.sum(
                h2.astype(mx.float32) * topk_weights[:, :, None], axis=1
            ).astype(z.dtype)

        # EXACT VERIFIED ORDER: learned latent RMSNorm AFTER weighted aggregation.
        if self.routed_expert_norm is not None:
            routed_sum = self.routed_expert_norm(routed_sum)
        routed_out = self.routed_expert_up_proj(routed_sum).reshape(B, T, D)

        # Shared expert reads post-attention normalized ffn_input separately.
        shared_out = self.shared_experts(ffn_input)
        return routed_out + shared_out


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

    def __call__(
        self,
        streams: mx.array,
        cache: Optional[NemoChonkGDPCache | NemoChonkDSACache] = None,
        *,
        capture_rollback: bool = False,
        shared_topk_indices: Optional[mx.array] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        # Pre-attention reads (optionally fused via wide_read2_rms_norm for shortcut MoE).
        shortcut_in: Optional[mx.array] = None
        if isinstance(self.mlp, NemoChonkLatentMoE) and self.mlp.has_shortcut:
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            dual_hook = get_nemochonk_kernels().wide_read2_rms_norm
            if dual_hook is not None:
                attn_in, shortcut_in = dual_hook(
                    streams,
                    self.attention_wide_residual.read_logit,
                    self.input_layernorm.weight,
                    float(self.input_layernorm.eps),
                    self.mlp.shortcut_wide_residual.read_logit,
                    self.mlp.shortcut_norm.weight,
                    float(self.mlp.shortcut_norm.eps),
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

        out_topk: Optional[mx.array] = shared_topk_indices
        if isinstance(self.self_attn, NemoChonkGDPAttention):
            gdp_cache = cache if isinstance(cache, NemoChonkGDPCache) else None
            attn_out = self.self_attn(
                attn_in, cache=gdp_cache, capture_rollback=capture_rollback
            )
        else:
            dsa_cache = cache if isinstance(cache, NemoChonkDSACache) else None
            attn_out, out_topk = self.self_attn(
                attn_in, cache=dsa_cache, shared_topk_indices=shared_topk_indices
            )

        streams = self.attention_wide_residual.write(streams, attn_out)

        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            ffn_in = self.ffn_wide_residual.read_normed(
                streams, self.post_attention_layernorm
            )
            if isinstance(self.mlp, NemoChonkLatentMoE):
                routed_in = shortcut_in if shortcut_in is not None else ffn_in
                ffn_out = self.mlp(ffn_in, routed_in, routed_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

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


class DraftShortlistLMHead(nn.Module):
    """Class B lossless draft-only shortlist head with exact full-precision rerank.

    Projects draft hidden states through a compact 2-bit or 4-bit quantized shadow
    head to select top-``shortlist_k`` candidates, then exact-reranks those exact
    candidate rows against the full target ``lm_head`` in FP32. Target verification
    always uses the full ``lm_head``, preserving 100% lossless output distribution.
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

        base_w = _materialize_dense_lm_head_weight(target_lm_head)
        wq, ws, wb = mx.quantize(
            base_w, group_size=self.group_size, bits=self.bits, mode="affine"
        )
        self.shortlist_weight = wq
        self.shortlist_scales = ws
        self.shortlist_biases = wb
        self.vocab_size = int(base_w.shape[0])

    def draft_top_candidates(
        self, hidden: mx.array, *, top_k: Optional[int] = None
    ) -> tuple[mx.array, mx.array]:
        """Return ``(candidate_ids [..., K], exact_fp32_logits [..., K])``."""
        k = min(int(top_k or self.shortlist_k), self.vocab_size)
        approx_logits = mx.quantized_matmul(
            hidden,
            self.shortlist_weight,
            self.shortlist_scales,
            self.shortlist_biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        ).astype(mx.float32)
        cand_ids = mx.argpartition(-approx_logits, kth=k - 1, axis=-1)[..., :k]
        exact_rows = _gather_exact_lm_head_rows(self._target_lm_head, cand_ids)
        exact_logits = mx.sum(
            hidden.astype(mx.float32)[..., None, :] * exact_rows, axis=-1
        )
        return cand_ids.astype(mx.int32), exact_logits

    def __call__(self, hidden: mx.array, *, top_k: Optional[int] = None) -> mx.array:
        """Return sparse FP32 draft logits populated at exact-reranked shortlist rows."""
        cand_ids, exact_logits = self.draft_top_candidates(hidden, top_k=top_k)
        lead = hidden.shape[:-1]
        flat_n = int(hidden.size) // int(hidden.shape[-1])
        out = mx.full((flat_n, self.vocab_size), -1e30, dtype=mx.float32)
        out = mx.put_along_axis(
            out,
            cand_ids.reshape(flat_n, -1),
            exact_logits.reshape(flat_n, -1),
            axis=-1,
        )
        return out.reshape(*lead, self.vocab_size)


def _materialize_dense_lm_head_weight(lm_head: nn.Module) -> mx.array:
    if hasattr(lm_head, "hadamard_in_signs"):
        w_rot = mx.dequantize(
            lm_head["weight"],
            lm_head["scales"],
            lm_head.get("biases"),
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode=getattr(lm_head, "mode", "affine"),
        )
        return fwht_block(
            w_rot,
            lm_head.block_size,
            lm_head["hadamard_in_signs"],
            sign_mode=inverse_sign_mode(lm_head.sign_mode),
            use_metal=bool(getattr(lm_head, "use_metal", True)),
        )
    if isinstance(lm_head, nn.QuantizedLinear):
        return mx.dequantize(
            lm_head.weight,
            lm_head.scales,
            getattr(lm_head, "biases", None),
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode=getattr(lm_head, "mode", "affine"),
        )
    return lm_head.weight


def _gather_exact_lm_head_rows(lm_head: nn.Module, token_ids: mx.array) -> mx.array:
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
        return fwht_block(
            w_rot,
            lm_head.block_size,
            lm_head["hadamard_in_signs"],
            sign_mode=inverse_sign_mode(lm_head.sign_mode),
            use_metal=bool(getattr(lm_head, "use_metal", True)),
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
    """Compute logits honoring ``unemb_logits_in_fp32`` with 0 B FP32 weight copy."""
    hook = get_nemochonk_kernels().lm_head_f32
    if hook is not None and unemb_logits_in_fp32:
        if isinstance(lm_head, nn.QuantizedLinear):
            return hook(
                h,
                lm_head.weight,
                lm_head.scales,
                getattr(lm_head, "biases", None),
                lm_head.group_size,
                lm_head.bits,
                getattr(lm_head, "mode", "affine"),
            )
        if isinstance(lm_head, nn.Linear):
            return hook(h, lm_head.weight, None, None, None, None, None)

    if unemb_logits_in_fp32 and isinstance(lm_head, nn.Linear):
        # Compute in native weight dtype without copying the 3.22 GB weight table to FP32.
        w_dt = lm_head.weight.dtype
        h_in = h if h.dtype == w_dt else h.astype(w_dt)
        return (h_in @ lm_head.weight.T).astype(mx.float32)

    out = lm_head(h)
    return out.astype(mx.float32) if unemb_logits_in_fp32 else out


# ---------------------------------------------------------------------------
# Trunk and Top-Level Model
# ---------------------------------------------------------------------------


class NemoChonkModel(nn.Module):
    """40-block wide-residual hybrid GDP/DSA/Latent-MoE decoder trunk."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.num_residual_streams = args.num_residual_streams
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [NemoChonkBlock(args, spec) for spec in args.block_specs]
        self.wide_residual_readout = WideResidualReadout(args.num_residual_streams)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def _block_tap_readout(
        self,
        block_idx: int,
        streams: mx.array,
        tap_mode: str,
    ) -> mx.array:
        if tap_mode == "stream_mean":
            return mx.mean(streams.astype(mx.float32), axis=-2).astype(streams.dtype)
        if tap_mode == "final_readout" or block_idx == len(self.layers) - 1:
            return self.wide_residual_readout.read(streams)
        # Default "block_readout" / "next_attn_hc": post-block wide-residual readout.
        return self.layers[block_idx + 1].attention_wide_residual.read(streams)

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
        last_dsa_topk: Optional[mx.array] = None
        tap_set = (
            {int(k) for k in taps.keys() if isinstance(k, int)}
            if taps is not None
            else set()
        )

        for idx, (layer, layer_cache) in enumerate(zip(self.layers, layer_caches)):
            streams, last_dsa_topk = layer(
                streams,
                cache=layer_cache,
                capture_rollback=capture_rollback,
                shared_topk_indices=last_dsa_topk if layer.spec.mixer_type == "dsa" else None,
            )
            if idx in tap_set and taps is not None:
                taps[idx] = self._block_tap_readout(idx, streams, tap_mode)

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

    @property
    def layers(self) -> list[NemoChonkBlock]:
        return self.model.layers

    @property
    def has_mtp(self) -> bool:
        return self.mtp is not None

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
                if isinstance(entry, NemoChonkGDPCache):
                    if entry.ssm_state is not None:
                        eval_targets.append(entry.ssm_state)
                    if entry.conv_state is not None:
                        eval_targets.append(entry.conv_state)
                elif isinstance(entry, NemoChonkDSACache):
                    for arr in (
                        entry.k_cache,
                        entry.v_cache,
                        entry.k_scales,
                        entry.v_scales,
                        entry.idx_k_cache,
                        entry.idx_k_scales,
                    ):
                        if arr is not None:
                            eval_targets.append(arr)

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

        - ``dense_trunk_quant`` in ``("q4", "nvfp4", "q8")``: quantizes dense trunk
          projections (GDP, DSA, shared experts, dense FFNs, latent up/down).
        - ``output_weight_q8``: quantizes ``lm_head`` (``output.weight``) to Q8 affine.
        - ``mtp_fp8_kv``: switches MTP's DSA layer KV cache to FP8.
        """
        self._smode_config = cfg
        stats = {"dense_trunk_quantized": 0, "output_weight_q8": 0, "mtp_fp8_kv": 0}

        if cfg.dense_trunk_quant != "none":
            if cfg.dense_trunk_quant == "q4":
                bits, mode, gs = 4, "affine", int(cfg.dense_trunk_group_size)
            elif cfg.dense_trunk_quant == "nvfp4":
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

            nn.quantize(self.model, group_size=gs, bits=bits, mode=mode, class_predicate=_dense_predicate)

        if cfg.output_weight_q8 and isinstance(self.lm_head, nn.Linear):
            gs = int(cfg.output_weight_group_size)
            if int(self.lm_head.weight.shape[-1]) % gs == 0:
                self.lm_head = nn.QuantizedLinear.from_linear(
                    self.lm_head, group_size=gs, bits=8, mode="affine"
                )
                stats["output_weight_q8"] = 1

        if cfg.mtp_fp8_kv and self.mtp is not None:
            for mtp_layer in self.mtp.layers:
                mtp_layer.self_attn.fp8_kv_cache = True
            stats["mtp_fp8_kv"] = len(self.mtp.layers)

        return stats

    # -- Online H32_in Rotation Guarded Installation ------------------------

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
        for raw_path in modules_cfg:
            path_str = str(raw_path)
            leaf = path_str.rsplit(".", 1)[-1]
            if any(leaf.endswith(bad) or bad in leaf for bad in _NON_LINEAR_HADAMARD_SUFFIXES):
                raise ValueError(
                    f"Refusing online Hadamard rotation on non-linear boundary {path_str!r}"
                )
        return install_hadamard_wrappers(self, cfg, strict=strict, use_metal=use_metal)

    # -- Consolidated Weight Sanitization with Immediate Per-Expert Release --

    def sanitize(
        self,
        weights: MutableMapping[str, mx.array],
        *,
        skip_mtp: bool = False,
        drop_vision: bool = True,
        drop_qscale_weight: bool = True,
    ) -> dict[str, mx.array]:
        """Map official consolidated Mistral 5 weights to this module tree.

        Memory-spike guard: pops per-expert MXFP4 tensors from ``weights``
        immediately as each layer's 512 experts are stacked (converting packed
        ``uint8 [N, K//2]`` -> zero-copy ``uint32 [N, K//8]``) and evaluates
        each stacked tensor before proceeding so load RAM never doubles.
        """
        sublayer_blocks = self.args.sublayer_to_block
        out: dict[str, mx.array] = {}

        # Group per-expert keys by (owner_prefix, proj_name, leaf_kind) first.
        expert_groups: dict[tuple[str, str, str], dict[int, str]] = {}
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
            else:
                other_keys.append(raw_key)

        # Stack each expert group and immediately pop source tensors to cap RAM.
        for (owner, proj, leaf), idx_map in sorted(expert_groups.items()):
            num_e = len(idx_map)
            tensors = [weights.pop(idx_map[e]) for e in range(num_e)]
            stacked = mx.stack(tensors, axis=0)
            del tensors
            if leaf == "weight" and stacked.dtype == mx.uint8:
                # OCP MXFP4 packed uint8 [E, N, K//2] -> MLX uint32 [E, N, K//8].
                stacked = stacked.view(mx.uint32)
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

        # Map all remaining non-expert weights.
        for raw_key in other_keys:
            tensor = weights.pop(raw_key)
            if drop_qscale_weight and raw_key.endswith(".qscale_weight"):
                continue
            mapped = map_nemochonk_weight_name(raw_key, sublayer_blocks)
            if mapped is None:
                continue
            out[mapped] = tensor

        if skip_mtp or not any(k.startswith("mtp.") for k in out):
            self.mtp = None
        return out

    def load_weights(self, file_or_weights, strict: bool = True):
        if has_active_hadamard_modules(self.args.hadamard):
            self.install_hadamard_h32_in(self.args.hadamard, strict=strict)
        return super().load_weights(file_or_weights, strict=strict)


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
    """Map one non-expert consolidated Mistral 5 key to ``Model`` parameter path."""
    if _is_vision_weight_key(raw_name):
        return None
    if raw_name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if raw_name == "norm.weight":
        return "model.norm.weight"
    if raw_name == "output.weight":
        return "lm_head.weight"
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
    "NemoChonkModel",
    "NemoChonkSModeConfig",
    "NemoChonkSwitchLinear",
    "SUPPORTED_MODEL_TYPES",
    "WideResidualConnection",
    "WideResidualReadout",
    "clamped_relu2",
    "dequantize_fp8_e4m3_group",
    "get_nemochonk_kernels",
    "install_nemochonk_kernels",
    "map_nemochonk_weight_name",
    "parse_hybrid_layer_pattern",
    "quantize_fp8_e4m3_group",
    "rms_norm_gated_mamba2",
]
