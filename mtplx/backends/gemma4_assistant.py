"""Gemma 4 31B assistant-backed MTP scaffold.

This module is intentionally local to MTPLX and keeps MLX imports lazy. The
implementation follows the official Google Gemma 4 assistant configuration and
uses target-sampled prefix verification rather than Qwen-style p/q residual
correction.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mtplx.backends import DraftTokens, ModelState, MTPBackend, VerifyOutput
from mtplx.backends.descriptors import GEMMA4_ASSISTANT_DESCRIPTOR
from mtplx.kernels import sampler_law
from mtplx.profiles import DEFAULT_PROFILE_NAME
from mtplx.sampling import SamplerConfig, client_controls


ARCH_ID = GEMMA4_ASSISTANT_DESCRIPTOR.architecture_id
BACKEND_NAME = GEMMA4_ASSISTANT_DESCRIPTOR.backend_id

OFFICIAL_TARGET_REPO = "google/gemma-4-31B-it"
OFFICIAL_ASSISTANT_REPO = "google/gemma-4-31B-it-assistant"
OFFICIAL_TARGET_REVISION = "145dc2508c480a64b47242f160d286cff94a2343"
OFFICIAL_ASSISTANT_REVISION = "cffbbd2cea41ea56a0fa5b0487e0d445121fd204"

CONSUMER_TARGET_QUANTIZATION = {
    "bits": 4,
    "group_size": 64,
    "mode": "affine",
    "format": "mlx-flat4-g64",
}
PRIMARY_ASSISTANT_DTYPE = "bfloat16"

GEMMA4_31B_BACKBONE_HIDDEN_SIZE = 5376
GEMMA4_31B_ASSISTANT_HIDDEN_SIZE = 1024
GEMMA4_31B_ASSISTANT_LAYERS = 4
GEMMA4_31B_TARGET_LAYERS = 60
GEMMA4_31B_VOCAB_SIZE = 262144
DEFAULT_DRAFT_BLOCK_SIZE = GEMMA4_ASSISTANT_DESCRIPTOR.draft_semantics.default
DEFAULT_TARGET_DISTRIBUTION_MODE = (
    GEMMA4_ASSISTANT_DESCRIPTOR.default_target_distribution_mode
)
DEFAULT_TARGET_DISTRIBUTION_WINDOW_SIZE = int(
    GEMMA4_ASSISTANT_DESCRIPTOR.target_distribution_policy.default_window_size or 1
)
GEMMA4_TARGET_DISTRIBUTION_MODES = set(
    GEMMA4_ASSISTANT_DESCRIPTOR.target_distribution_modes
)
GEMMA4_SESSION_STATE_POLICY = "assistant_shared_kv"
MIN_ARTIFACT_FREE_GIB = 220.0
_THREAD_LOCAL = threading.local()

GEMMA4_LAYER_TYPES_31B_ASSISTANT = (
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
)
GEMMA4_ATTENTION_PHASES = (
    "prefill",
    "decode_verify",
    "ar_decode",
    "postcommit",
    "unknown",
)
GEMMA4_PAGED_BAILOUT_REASONS = (
    "empty_cache",
    "batch_not_1",
    "q_len_invalid",
    "q_len_gt_max",
    "unsupported_mask",
    "offset_invalid",
    "block_size_mismatch",
    "head_dim_unsupported",
    "dtype_unsupported",
    "blocks_invalid",
    "kernel_unavailable",
    "partitioned_unavailable",
    "partitioned_invalid_output",
    "turboquant_unsupported",
    "unknown",
)
GEMMA4_CACHE_COUNTERS = (
    "dense_fallback_calls",
    "paged_active_array_calls",
    "partitioned_paged_calls",
    "large_q_split_sdpa_fallback_calls",
)


class Gemma4AssistantUnsupported(RuntimeError):
    """Raised when a Gemma 4 pair is outside this 31B-only scaffold."""


def _normalize_attention_phase(phase: str | None) -> str:
    value = str(phase or "unknown")
    return value if value in GEMMA4_ATTENTION_PHASES else "unknown"


def _normalize_bailout_reason(reason: str | None) -> str:
    value = str(reason or "unknown")
    return value if value in GEMMA4_PAGED_BAILOUT_REASONS else "unknown"


def _env_truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _gemma4_draft_position(kv_offset: Any) -> Any:
    """Return the target position that produced the primary token.

    Gemma's assistant receives the sampled primary token plus the previous
    target hidden state. If target KV length is N, that hidden state belongs to
    position N - 1, while N remains the valid KV length for masks.
    """

    if isinstance(kv_offset, int):
        return max(int(kv_offset) - 1, 0)
    if isinstance(kv_offset, np.integer):
        return max(int(kv_offset) - 1, 0)
    mx = _require_mlx_core()
    return mx.maximum(kv_offset.astype(mx.int32) - 1, 0)


def _sample_token_ids_from_logits_mlx(logits: Any, sampler: SamplerConfig):
    """Sample token ids on-device from target/drafter logits.

    Gemma's MTP path uses a target-prefix verifier: both drafter and target
    verifier rows are sampled directly, and proposal tokens are accepted only
    while they match the target samples. No p/q or residual distribution is
    needed for this backend.
    """

    mx = _require_mlx_core()
    if sampler.temperature <= 0:
        return mx.argmax(logits, axis=-1)
    if int(sampler.top_k) > 0:
        return _sample_token_ids_topk_nucleus_from_logits_mlx(logits, sampler)

    logits = logits.astype(mx.float32)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mlx_sampler = _mlx_sampler_for_config(
        temp=float(sampler.temperature),
        top_p=float(sampler.top_p),
        top_k=int(sampler.top_k),
    )
    return mlx_sampler(logprobs)


def _sample_token_ids_topk_nucleus_from_logits_mlx(logits: Any, sampler: SamplerConfig):
    """Sample with MTPLX/MLX-LM top-p then top-k semantics without full sorting.

    MLX-LM applies top-p to full-vocab log-probs, then top-k, then samples with
    temperature. For the final top-k support, a token survives top-p iff the
    probability mass of strictly higher-probability tokens is below `top_p`.
    That condition only needs the top-k logits plus the full-vocab normalizer,
    avoiding an argsort over Gemma's 262k-token vocabulary for every verifier row.
    """

    mx = _require_mlx_core()
    logits = logits.astype(mx.float32)
    vocab_size = int(logits.shape[-1])
    top_k = max(1, min(int(sampler.top_k), vocab_size))
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    top_indices = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., :top_k]
    top_logprobs = mx.take_along_axis(logprobs, top_indices, axis=-1)
    order = mx.argsort(-top_logprobs, axis=-1)
    top_indices = mx.take_along_axis(top_indices, order, axis=-1)
    top_logprobs = mx.take_along_axis(top_logprobs, order, axis=-1)

    top_p = float(sampler.top_p)
    if 0.0 < top_p < 1.0:
        top_probs = mx.exp(top_logprobs)
        higher_mass = mx.cumsum(top_probs, axis=-1) - top_probs
        keep = higher_mass < top_p
        first = mx.arange(top_k) == 0
        keep = keep | first
        top_logprobs = mx.where(keep, top_logprobs, -float("inf"))

    sampled_offsets = mx.random.categorical(
        top_logprobs * (1.0 / float(sampler.temperature))
    )
    return mx.take_along_axis(top_indices, sampled_offsets[..., None], axis=-1)[..., 0]


@lru_cache(maxsize=32)
def _mlx_sampler_for_config(*, temp: float, top_p: float, top_k: int):
    from mlx_lm.sample_utils import make_sampler

    return make_sampler(temp=float(temp), top_p=float(top_p), top_k=int(top_k))


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def _top_model_type(config: dict[str, Any]) -> str:
    return str(config.get("model_type") or "")


def _architecture_text(config: dict[str, Any]) -> str:
    return " ".join(str(item) for item in config.get("architectures", ()) or ())


def is_gemma4_assistant_config(config: dict[str, Any]) -> bool:
    arch = _architecture_text(config)
    return _top_model_type(config) == "gemma4_assistant" or "Gemma4Assistant" in arch


def is_gemma4_31b_target_config(config: dict[str, Any]) -> bool:
    text = _text_config(config)
    arch = _architecture_text(config)
    model_type = str(text.get("model_type") or config.get("model_type") or "")
    return (
        ("Gemma4" in arch or model_type.startswith("gemma4"))
        and int(text.get("hidden_size") or 0) == GEMMA4_31B_BACKBONE_HIDDEN_SIZE
        and int(text.get("num_hidden_layers") or 0) == GEMMA4_31B_TARGET_LAYERS
        and int(text.get("hidden_size_per_layer_input") or 0) == 0
        and not bool(text.get("enable_moe_block"))
    )


def is_gemma4_31b_assistant_config(config: dict[str, Any]) -> bool:
    text = _text_config(config)
    layer_types = tuple(str(item) for item in text.get("layer_types", ()) or ())
    return (
        is_gemma4_assistant_config(config)
        and int(config.get("backbone_hidden_size") or 0)
        == GEMMA4_31B_BACKBONE_HIDDEN_SIZE
        and not bool(config.get("use_ordered_embeddings"))
        and int(text.get("hidden_size") or 0) == GEMMA4_31B_ASSISTANT_HIDDEN_SIZE
        and int(text.get("num_hidden_layers") or 0) == GEMMA4_31B_ASSISTANT_LAYERS
        and int(text.get("num_kv_shared_layers") or 0) == GEMMA4_31B_ASSISTANT_LAYERS
        and layer_types == GEMMA4_LAYER_TYPES_31B_ASSISTANT
    )


def validate_gemma4_31b_pair_configs(
    target_config: dict[str, Any],
    assistant_config: dict[str, Any],
) -> None:
    if not is_gemma4_31b_target_config(target_config):
        raise Gemma4AssistantUnsupported(
            "Gemma MTP target must be dense Gemma 4 31B text config "
            "(hidden_size=5376, num_hidden_layers=60, no MoE, no ordered/per-layer inputs)."
        )
    if not is_gemma4_assistant_config(assistant_config):
        raise Gemma4AssistantUnsupported(
            "Gemma MTP assistant must have model_type='gemma4_assistant'."
        )
    if bool(assistant_config.get("use_ordered_embeddings")):
        raise Gemma4AssistantUnsupported(
            "Gemma ordered/centroid assistant heads are out of scope for this phase "
            "(E2B/E4B support is deferred)."
        )
    if not is_gemma4_31b_assistant_config(assistant_config):
        raise Gemma4AssistantUnsupported(
            "Only the official dense Gemma 4 31B assistant is supported in this scaffold "
            "(backbone_hidden_size=5376, hidden_size=1024, four shared-KV layers)."
        )


@dataclass(frozen=True)
class Gemma4CacheCounters:
    dense_fallback_calls: int = 0
    paged_active_array_calls: int = 0
    partitioned_paged_calls: int = 0
    large_q_split_sdpa_fallback_calls: int = 0

    def delta_from(self, before: "Gemma4CacheCounters") -> dict[str, int]:
        return {
            name: int(getattr(self, name)) - int(getattr(before, name))
            for name in GEMMA4_CACHE_COUNTERS
        }

    def to_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in GEMMA4_CACHE_COUNTERS}


@dataclass(frozen=True)
class Gemma4LongContextPolicy:
    """Sustained-mode guardrails for the future Gemma 31B QA pass."""

    partition_threshold: int = 2048
    allow_dense_fallback_after_threshold: bool = False
    assert_no_paged_active_arrays: bool = False
    trace_paged_attention: bool = False

    @classmethod
    def from_env(cls) -> "Gemma4LongContextPolicy":
        import os

        return cls(
            partition_threshold=int(
                os.environ.get("MTPLX_VLLM_METAL_PAGED_PARTITION_THRESHOLD", "2048")
            ),
            allow_dense_fallback_after_threshold=_env_truthy(
                os.environ.get("MTPLX_ALLOW_LONG_CONTEXT_DENSE_FALLBACK")
            ),
            assert_no_paged_active_arrays=_env_truthy(
                os.environ.get("MTPLX_ASSERT_NO_PAGED_ACTIVE_ARRAYS")
            ),
            trace_paged_attention=_env_truthy(os.environ.get("MTPLX_PAGED_ATTENTION_TRACE")),
        )

    def validate(self) -> None:
        if int(self.partition_threshold) < 0:
            raise ValueError("Gemma 4 partition_threshold must be >= 0")

    def guard_cache_delta(
        self,
        *,
        phase: str,
        before: Gemma4CacheCounters,
        after: Gemma4CacheCounters,
        offset: int,
        q_len: int,
    ) -> None:
        self.validate()
        if int(offset) < int(self.partition_threshold):
            return
        delta = after.delta_from(before)
        dense_delta = int(delta["dense_fallback_calls"])
        if dense_delta > 0 and not self.allow_dense_fallback_after_threshold:
            raise Gemma4AssistantUnsupported(
                "Gemma 4 long-context dense K/V materialization is blocked "
                f"(phase={_normalize_attention_phase(phase)}, offset={offset}, "
                f"q_len={q_len}, dense_fallback_delta={dense_delta}). "
                "Route large-query attention through partitioned paged attention "
                "or a bounded split-SDPA fallback before Gemma runtime QA."
            )
        active_delta = int(delta["paged_active_array_calls"])
        if active_delta > 0 and self.assert_no_paged_active_arrays:
            raise Gemma4AssistantUnsupported(
                "Gemma 4 paged active-array materialization is blocked by "
                f"MTPLX_ASSERT_NO_PAGED_ACTIVE_ARRAYS (phase={phase}, "
                f"offset={offset}, q_len={q_len}, delta={active_delta})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "partition_threshold": int(self.partition_threshold),
            "allow_dense_fallback_after_threshold": bool(
                self.allow_dense_fallback_after_threshold
            ),
            "assert_no_paged_active_arrays": bool(self.assert_no_paged_active_arrays),
            "trace_paged_attention": bool(self.trace_paged_attention),
        }


@dataclass
class Gemma4RuntimeTelemetry:
    trace_events: bool = False
    dense_fallback_calls_by_phase: dict[str, int] = field(
        default_factory=lambda: {phase: 0 for phase in GEMMA4_ATTENTION_PHASES}
    )
    paged_active_array_calls_by_phase: dict[str, int] = field(
        default_factory=lambda: {phase: 0 for phase in GEMMA4_ATTENTION_PHASES}
    )
    paged_attention_bailouts_by_phase_reason: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            phase: {reason: 0 for reason in GEMMA4_PAGED_BAILOUT_REASONS}
            for phase in GEMMA4_ATTENTION_PHASES
        }
    )
    paged_attention_large_q_path: dict[str, int] = field(
        default_factory=lambda: {
            "tail_paged": 0,
            "partitioned_paged": 0,
            "large_q_split_sdpa_fallback": 0,
            "dense_forbidden": 0,
            "unknown": 0,
        }
    )
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_cache_delta(
        self,
        *,
        phase: str,
        before: Gemma4CacheCounters,
        after: Gemma4CacheCounters,
        offset: int,
        q_len: int,
        path: str = "unknown",
    ) -> dict[str, Any]:
        normalized_phase = _normalize_attention_phase(phase)
        delta = after.delta_from(before)
        dense_delta = max(0, int(delta["dense_fallback_calls"]))
        active_delta = max(0, int(delta["paged_active_array_calls"]))
        split_delta = max(0, int(delta["large_q_split_sdpa_fallback_calls"]))
        partitioned_delta = max(0, int(delta["partitioned_paged_calls"]))

        self.dense_fallback_calls_by_phase[normalized_phase] += dense_delta
        self.paged_active_array_calls_by_phase[normalized_phase] += active_delta
        if split_delta:
            self.paged_attention_large_q_path["large_q_split_sdpa_fallback"] += split_delta
        if partitioned_delta:
            self.paged_attention_large_q_path["partitioned_paged"] += partitioned_delta
        if dense_delta:
            self.paged_attention_large_q_path["dense_forbidden"] += dense_delta

        event = {
            "phase": normalized_phase,
            "path": str(path),
            "offset": int(offset),
            "q_len": int(q_len),
            "delta": dict(delta),
        }
        if self.trace_events or any(int(value) > 0 for value in delta.values()):
            self.events.append(event)
        return event

    def record_bailout(self, *, phase: str, reason: str, **details: Any) -> None:
        normalized_phase = _normalize_attention_phase(phase)
        normalized_reason = _normalize_bailout_reason(reason)
        self.paged_attention_bailouts_by_phase_reason[normalized_phase][normalized_reason] += 1
        event = {
            "phase": normalized_phase,
            "reason": normalized_reason,
            "kind": "paged_attention_bailout",
        }
        event.update(details)
        self.events.append(event)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_events": bool(self.trace_events),
            "prefill_dense_fallback_calls": int(
                self.dense_fallback_calls_by_phase["prefill"]
            ),
            "decode_dense_fallback_calls": int(
                self.dense_fallback_calls_by_phase["decode_verify"]
            ),
            "ar_dense_fallback_calls": int(
                self.dense_fallback_calls_by_phase["ar_decode"]
            ),
            "postcommit_dense_fallback_calls": int(
                self.dense_fallback_calls_by_phase["postcommit"]
            ),
            "dense_fallback_calls_by_phase": dict(self.dense_fallback_calls_by_phase),
            "paged_active_array_calls_by_phase": dict(
                self.paged_active_array_calls_by_phase
            ),
            "paged_attention_bailouts_by_phase_reason": {
                phase: dict(reasons)
                for phase, reasons in self.paged_attention_bailouts_by_phase_reason.items()
            },
            "paged_attention_large_q_path": dict(self.paged_attention_large_q_path),
            "events": list(self.events),
        }


@dataclass
class Gemma4PromptState:
    cache: Any
    logits: Any
    hidden: Any
    shared_kv_states: dict[str, Any]
    kv_offset: int
    prompt_eval_time_s: float
    cached_tokens: int = 0
    suffix_tokens: int = 0
    cache_hit: bool = False
    cache_miss_reason: str | None = None
    restore_mode: str = "cold"


@dataclass(frozen=True)
class Gemma4AssistantRuntimeConfig:
    target_model_path: Path
    assistant_model_path: Path
    draft_block_size: int = DEFAULT_DRAFT_BLOCK_SIZE
    target_distribution_mode: str = DEFAULT_TARGET_DISTRIBUTION_MODE
    backend: str = BACKEND_NAME
    long_context_policy: Gemma4LongContextPolicy = field(
        default_factory=Gemma4LongContextPolicy
    )

    @classmethod
    def from_paths(
        cls,
        *,
        target_model_path: Path | str,
        assistant_model_path: Path | str,
        draft_block_size: int = DEFAULT_DRAFT_BLOCK_SIZE,
        target_distribution_mode: str | None = None,
    ) -> "Gemma4AssistantRuntimeConfig":
        return cls(
            target_model_path=Path(target_model_path),
            assistant_model_path=Path(assistant_model_path),
            draft_block_size=int(draft_block_size),
            target_distribution_mode=_target_distribution_mode(
                target_distribution_mode or DEFAULT_TARGET_DISTRIBUTION_MODE
            ),
        )

    def validate_static(self) -> None:
        if self.backend != BACKEND_NAME:
            raise ValueError(f"Gemma 4 assistant backend must be {BACKEND_NAME!r}")
        if self.draft_block_size < 2:
            raise ValueError("Gemma 4 assistant draft_block_size must be >= 2")
        target_distribution_mode = _target_distribution_mode(self.target_distribution_mode)
        if target_distribution_mode not in GEMMA4_TARGET_DISTRIBUTION_MODES:
            raise ValueError(
                "Gemma 4 target_distribution_mode must be one of "
                f"{sorted(GEMMA4_TARGET_DISTRIBUTION_MODES)}"
            )
        self.long_context_policy.validate()
        if not self.target_model_path.exists():
            raise FileNotFoundError(
                f"Gemma 4 target path must be local for this scaffold: {self.target_model_path}"
            )
        if not self.assistant_model_path.exists():
            raise FileNotFoundError(
                "Gemma 4 assistant path must be local for this scaffold: "
                f"{self.assistant_model_path}"
            )
        validate_gemma4_31b_pair_configs(
            _load_json(self.target_model_path / "config.json"),
            _load_json(self.assistant_model_path / "config.json"),
        )


@dataclass
class Gemma4AssistantArgs:
    model_type: str = "gemma4_assistant"
    backbone_hidden_size: int = GEMMA4_31B_BACKBONE_HIDDEN_SIZE
    use_ordered_embeddings: bool = False
    num_centroids: int = 2048
    centroid_intermediate_top_k: int = 32
    tie_word_embeddings: bool = True
    block_size: int = DEFAULT_DRAFT_BLOCK_SIZE
    target_layer_ids: list[int] = field(default_factory=list)
    target_layer_types: list[str] = field(default_factory=list)
    text_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "Gemma4AssistantArgs":
        fields = cls.__dataclass_fields__
        return cls(**{key: value for key, value in dict(params).items() if key in fields})

    from_hf_dict = from_dict

    def validate_31b_dense(self) -> None:
        validate_gemma4_31b_pair_configs(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": GEMMA4_31B_BACKBONE_HIDDEN_SIZE,
                    "num_hidden_layers": GEMMA4_31B_TARGET_LAYERS,
                    "hidden_size_per_layer_input": 0,
                    "enable_moe_block": False,
                },
            },
            {
                "model_type": self.model_type,
                "architectures": ["Gemma4AssistantForCausalLM"],
                "backbone_hidden_size": self.backbone_hidden_size,
                "use_ordered_embeddings": self.use_ordered_embeddings,
                "text_config": self.text_config,
            },
        )


@dataclass(frozen=True)
class Gemma4TargetOutput:
    logits: Any
    hidden: Any
    shared_kv_states: dict[str, Any]
    cache_offset: int
    attention_phase: str = "unknown"
    cache_counters: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Gemma4DraftStep:
    token_id: int
    logits: Any
    q_distribution: Any
    hidden: Any


@dataclass(frozen=True)
class Gemma4DraftBlock:
    steps: tuple[Gemma4DraftStep, ...]

    @property
    def token_ids(self) -> tuple[int, ...]:
        return tuple(step.token_id for step in self.steps)


@dataclass(frozen=True)
class Gemma4VerifyBlock:
    input_token_ids: tuple[int, ...]
    output: Gemma4TargetOutput
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Gemma4ExactRoundResult:
    accepted_token_ids: tuple[int, ...]
    corrected_token_id: int | None
    bonus_token_id: int | None
    next_primary_token_id: int | None
    accepted_count: int
    metadata: dict[str, Any]
    next_hidden: Any | None = field(default=None, repr=False)
    next_shared_kv_states: dict[str, Any] = field(default_factory=dict, repr=False)
    next_kv_offset: int | None = None


def make_drafter_masks(
    shared_kv_states: dict[str, Any],
    *,
    query_len: int,
    query_offset: Any,
    sliding_window: int,
    dtype: Any,
    kv_valid_len: Any = None,
) -> dict[str, Any]:
    if kv_valid_len is None:
        kv_valid_len = query_offset
    masks: dict[str, Any] = {}
    for layer_type, kv in shared_kv_states.items():
        kv_len = _kv_len(kv)
        if layer_type == "sliding_attention":
            local_query_offset = _local_window_offset(query_offset, kv_len)
            local_valid_len = _local_window_offset(kv_valid_len, kv_len)
            masks[layer_type] = _bidirectional_swa_mask(
                query_len=query_len,
                query_offset=local_query_offset,
                kv_len=kv_len,
                window=sliding_window,
                kv_valid_len=local_valid_len,
                key_offset=0,
                dtype=dtype,
            )
        else:
            mx = _require_mlx_core()
            key_offset = (
                max(int(kv_valid_len) - kv_len, 0)
                if isinstance(kv_valid_len, int)
                else mx.maximum(kv_valid_len - kv_len, 0)
            )
            masks[layer_type] = _bidirectional_full_mask(
                query_len=query_len,
                kv_len=kv_len,
                kv_valid_len=kv_valid_len,
                key_offset=key_offset,
                dtype=dtype,
            )
    return masks


def _local_window_offset(query_offset: Any, kv_len: int) -> Any:
    """Map absolute decode positions onto the local rotating/shared-KV window."""

    if isinstance(query_offset, int):
        return min(int(query_offset), int(kv_len))
    mx = _require_mlx_core()
    limit = mx.array(int(kv_len))
    dtype = getattr(query_offset, "dtype", None)
    if dtype is not None:
        limit = limit.astype(dtype)
    return mx.minimum(query_offset, limit)


def normalize_batched_shared_kv_states(
    shared_kv_states: dict[str, Any],
    *,
    kv_valid_len: Any,
    left_padding: Any = None,
) -> dict[str, Any]:
    if left_padding is None:
        return shared_kv_states
    out: dict[str, Any] = {}
    for layer_type, (keys, values) in shared_kv_states.items():
        out[layer_type] = (
            _normalize_shared_kv_tensor(keys, kv_valid_len, left_padding),
            _normalize_shared_kv_tensor(values, kv_valid_len, left_padding),
        )
    return out


def _normalize_shared_kv_tensor(tensor: Any, kv_valid_len: Any, left_padding: Any) -> Any:
    if getattr(tensor, "ndim", 0) != 4:
        return tensor
    mx = _require_mlx_core()
    from mlx_lm.models.cache import dynamic_roll

    batch = int(tensor.shape[0])
    seq_len = int(tensor.shape[-2])
    valid = _broadcast_batch_vector(kv_valid_len, batch, seq_len)
    left = _broadcast_batch_vector(left_padding, batch, seq_len)
    if batch == 1 and int(left[0].item()) == 0 and int(valid[0].item()) >= seq_len:
        return tensor
    rolled = dynamic_roll(tensor, -left[:, None], axis=2)
    keep = mx.arange(seq_len)[None, :] < valid[:, None]
    keep = keep.astype(tensor.dtype)[:, None, :, None]
    return rolled * keep


def _broadcast_batch_vector(value: Any, batch: int, limit: int) -> Any:
    mx = _require_mlx_core()
    if isinstance(value, int):
        vector = mx.array([value], dtype=mx.int32)
    elif hasattr(value, "astype"):
        vector = value.astype(mx.int32)
    else:
        vector = mx.array(value, dtype=mx.int32)
    if vector.ndim == 0:
        vector = vector[None]
    elif vector.ndim > 1:
        vector = vector.reshape(-1)
    if vector.shape[0] == 1 and batch != 1:
        vector = mx.repeat(vector, batch, axis=0)
    if vector.shape[0] != batch:
        raise ValueError(
            f"Expected batch metadata of length {batch}, got {vector.shape[0]}"
        )
    return mx.clip(vector, 0, limit)


def _config_int(config: Any, name: str) -> int:
    try:
        return int(getattr(config, name, 0) or 0)
    except (TypeError, ValueError):
        return 0


def _gemma4_cache_layers(config: Any) -> tuple[int, int]:
    """(full-attention layers, sliding layers) that own a KV cache: the
    layers before the KV-shared tail (``Gemma4TargetAdapter.make_cache``)."""

    layer_types = list(getattr(config, "layer_types", None) or ())
    shared = _config_int(config, "num_kv_shared_layers")
    owners = layer_types[: max(0, len(layer_types) - shared)]
    full = sum(1 for kind in owners if str(kind) == "full_attention")
    return full, len(owners) - full


def gemma4_resident_kv_bytes_per_token(config: Any) -> int:
    """KV bytes a token keeps once decode has trimmed the sliding caches to
    their window: the full-attention layers' keys and values (bf16). With
    ``attention_k_eq_v`` the values are the keys, but ``KVCache`` stores
    both. On the 31B: 10 layers x 2 x 4 heads x 512 x 2 B = 81,920."""

    full, _sliding = _gemma4_cache_layers(config)
    head_dim = _config_int(config, "global_head_dim") or _config_int(config, "head_dim")
    kv_heads = _config_int(config, "num_key_value_heads")
    if bool(getattr(config, "attention_k_eq_v", False)):
        kv_heads = _config_int(config, "num_global_key_value_heads") or kv_heads
    return full * 2 * kv_heads * head_dim * 2


def gemma4_window_cache_bytes(config: Any, rows: int | None = None) -> int:
    """The sliding caches at ``rows`` rows each (their window by default),
    whatever the prompt's length: on the 31B, 50 layers x 2 x 16 heads x
    256 x 2 B x 1,024 = 0.84 GB."""

    _full, sliding = _gemma4_cache_layers(config)
    held = _config_int(config, "sliding_window") if rows is None else max(0, int(rows))
    return sliding * _gemma4_window_row_bytes(config) * held


def _gemma4_window_row_bytes(config: Any) -> int:
    """One sliding layer's keys and values for one token (bf16)."""

    return 2 * _config_int(config, "num_key_value_heads") * _config_int(config, "head_dim") * 2


def gemma4_drafter_window_kv_bytes_per_token(config: Any) -> int:
    """What the drafter's sliding-layer KV costs a token when a chunked
    prefill hands it the whole prompt's rows (``_gemma4_prefill_prompt``):
    one sliding layer's keys and values. On the 31B: 2 x 16 x 256 x 2 B =
    16,384. The full-attention KV it reads is a view of the cache."""

    return _gemma4_window_row_bytes(config)


# Cold prefill peaks measured on the 31B (4-bit, M5 Max 128 GB,
# 2026-09-27; the MLX allocator peak above the 16.5 GiB warm baseline):
# 6,026 tokens +8.7 GiB, 12,026 +26.5 GiB, 24,026 +75.6 GiB, with the time
# to first token growing the same way. Both grow with the square of the
# prompt: the sliding layers attend with an array mask, and one layer's
# scores for every head are materialized beside it (32 heads x bf16 = 64 B
# per query-key pair). With the rows at full width (983,040 B a token) and
# the layers' activations from the geometry, 80 B per pair bounds all three
# points (+53, +13 and +5 percent); a 32K cold prompt comes to 129 GiB.
# A chunked prefill's widest block (the last chunk's full-attention layers,
# rows x prompt) is charged the same bytes a pair until its own peak is
# measured.
GEMMA4_PREFILL_PAIR_BYTES = 80
GEMMA4_PREFILL_CALIBRATION = (
    "gemma4-31b-4bit cold prefill peaks at 6,026 / 12,026 / 24,026 tokens, 2026-09-27"
)


def gemma4_prefill_attention_pairs(config: Any, rows: int, cached_tokens: int) -> int:
    """Query-key pairs in the widest score block one prefill forward of
    ``rows`` tokens materializes over ``cached_tokens`` already cached.

    MLX runs Gemma 4's prefill attention unfused
    (``ScaledDotProductAttention::use_fallback``). Its fused query-block
    kernel stops at 256-wide heads, and MLX 0.32 takes 256 through it only
    under a plain causal mask over 1,024 or more queries on a GPU with NAX
    (MLX 0.31 never). So each full-attention layer (512-wide heads) computes
    its scores for every head as an array, rows x (cached + rows), since it
    attends to every cached key, and each sliding layer (256) computes rows x
    (cached window + rows) under its window mask, an array once the prompt
    passes the window, the window being ``sliding_window - 1`` kept rows. The
    layers run one after another; the full-attention block is the widest,
    and a chunked prefill's last chunk makes it rows x the prompt."""

    rows = max(0, int(rows))
    if rows <= 1:
        return 0
    cached = max(0, int(cached_tokens))
    kinds = {str(kind) for kind in (getattr(config, "layer_types", None) or ())}
    keys = 0
    if "full_attention" in kinds:
        keys = cached + rows
    window = _config_int(config, "sliding_window")
    if "sliding_attention" in kinds and window > 0:
        keys = max(keys, min(window - 1, cached) + rows)
    return rows * keys


def gemma4_prefill_attention_bytes(config: Any, rows: int, cached_tokens: int) -> int:
    """The part of one prefill forward that grows with the square of its
    rows: the mask and a layer's scores, measured (GEMMA4_PREFILL_PAIR_BYTES)."""

    return GEMMA4_PREFILL_PAIR_BYTES * gemma4_prefill_attention_pairs(
        config, rows, cached_tokens
    )


# Rows per Gemma 4 prefill forward. Unset or "auto": the house prefill chunk
# (generation._prefill_chunk_size: the request's own width, which is how the
# admission narrows one, then MTPLX_PREFILL_CHUNK_SIZE, 2,048 by default). A
# number: Gemma's own default width (a request's width still applies). "whole"
# (or 0): one forward over every uncached token, the 2.12.0 path, whose
# score blocks grow with the square of the prompt.
GEMMA4_PREFILL_CHUNK_ENV = "MTPLX_GEMMA4_PREFILL_CHUNK_TOKENS"
_GEMMA4_WHOLE_PREFILL = frozenset({"0", "whole", "off", "none", "false", "no"})
# The narrowest chunk: every forward carries at least two rows (a one-row
# forward takes the sliding caches' decode path) and at most the width the
# admission prices, and a width of two cannot split an odd span that way.
GEMMA4_MIN_PREFILL_CHUNK = 3


def gemma4_prefill_chunk_tokens(context_tokens: int) -> int | None:
    """The rows one prefill forward runs for a prompt of ``context_tokens``,
    or ``None`` for the whole uncached span in one forward. Never under
    ``GEMMA4_MIN_PREFILL_CHUNK``."""

    import os

    from mtplx.generation import _prefill_chunk_size, current_prefill_chunk_override

    raw = str(os.environ.get(GEMMA4_PREFILL_CHUNK_ENV) or "auto").strip().lower()
    if raw in _GEMMA4_WHOLE_PREFILL:
        return None
    width = None
    if current_prefill_chunk_override() is None and raw != "auto":
        try:
            width = int(raw)
        except ValueError:
            width = None
    if width is None or width <= 0:
        width = _prefill_chunk_size(int(context_tokens))
    return max(GEMMA4_MIN_PREFILL_CHUNK, int(width))


def gemma4_prefill_spans(rows: int, width: int | None) -> list[tuple[int, int]]:
    """The [start, end) row spans one Gemma 4 prefill forwards in order.

    ``rows`` within one width (or no width) is one forward, as before. A
    longer span runs full-width chunks that end at the last row, with the
    remainder first: the sliding caches keep their window plus the last
    chunk's rows once the prefill ends, and a full last chunk is what lets
    the session bank trim a banked prompt boundary up to width - 1 rows back
    (``Gemma4RollbackRotatingKVCache.trim``). Every forward carries at least
    two rows (the sliding caches' concat path) and at most ``width``, the
    width the admission prices: a one-row remainder becomes two rows ahead
    of a chunk one row short (4,097 rows at 2,048: 2, 2,047, 2,048)."""

    rows = max(0, int(rows))
    if rows == 0:
        return []
    if width is None:
        return [(0, rows)]
    width = max(GEMMA4_MIN_PREFILL_CHUNK, int(width))
    if rows <= width:
        return [(0, rows)]
    head = rows % width
    if head == 1:
        sizes = [2, width - 1]
    else:
        sizes = [head] if head else []
    sizes += [width] * ((rows - sum(sizes)) // width)
    edges = [0]
    for size in sizes:
        edges.append(edges[-1] + size)
    return list(pairwise(edges))


def _gemma4_image_token_runs(
    token_ids: Sequence[int], image_token_id: int
) -> list[tuple[int, int]]:
    """Return contiguous ``[start, end)`` spans of ``image_token_id`` in ``token_ids``."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    target = int(image_token_id)
    for idx, tok in enumerate(token_ids):
        if int(tok) == target:
            if start is None:
                start = idx
        elif start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(token_ids)))
    return runs


def _inside_any_run(
    position: int, runs: Sequence[tuple[int, int]]
) -> tuple[int, int] | None:
    for run_start, run_end in runs:
        if run_start < position < run_end:
            return (run_start, run_end)
    return None


def gemma4_vision_prefill_spans(
    prompt_ids: Sequence[int],
    width: int | None,
    *,
    image_token_id: int | None,
) -> list[tuple[int, int]]:
    """Chunk spans for Gemma 4 prefill that never split a contiguous image block.

    Splitting an image block across prefill chunks would break intra-image
    bidirectional visibility under ``use_bidirectional_attention == "vision"``.
    Every span also keeps at least two rows (when ``len(prompt_ids) >= 2``) so
    sliding-window caches stay on their temporal-order concat path.
    """
    n = len(prompt_ids)
    base = gemma4_prefill_spans(n, width)
    if len(base) <= 1 or image_token_id is None:
        return base
    runs = _gemma4_image_token_runs(prompt_ids, int(image_token_id))
    if not runs:
        return base

    adjusted: list[tuple[int, int]] = []
    cursor = 0
    step = max(GEMMA4_MIN_PREFILL_CHUNK, int(width or n))
    while cursor < n:
        end = min(n, cursor + step)
        if end < n:
            hit = _inside_any_run(end, runs)
            if hit is not None:
                run_start, run_end = hit
                # Prefer keeping the entire image block in the next chunk when
                # the current chunk still has >= 2 rows; otherwise extend to
                # finish the image block whole inside this chunk.
                end = run_start if (run_start - cursor) >= 2 else run_end
            if (end - cursor) < 2 and end < n:
                end = min(n, cursor + 2)
                hit = _inside_any_run(end, runs)
                if hit is not None:
                    end = hit[1]
            if n - end == 1:
                # Never leave a 1-token trailing chunk (rotating caches take
                # their circular in-place path on 1-row forwards).
                if (end - 1) - cursor >= 2 and _inside_any_run(end - 1, runs) is None:
                    end -= 1
                else:
                    prev_hit = _inside_any_run(end - 1, runs)
                    if prev_hit is not None and (prev_hit[0] - cursor) >= 2:
                        end = prev_hit[0]
                    else:
                        end = n
        if end <= cursor:
            end = min(n, cursor + step)
        adjusted.append((cursor, end))
        cursor = end
    return adjusted


def build_gemma4_bidirectional_vision_mask(
    token_ids: Sequence[int] | Any,
    *,
    cache: Any = None,
    cache_offset: int = 0,
    image_token_id: int,
    window_size: int | None = None,
    base_mask: Any = None,
) -> Any:
    """Build a boolean attention mask with bidirectional intra-image visibility.

    Every token attends causally to all preceding tokens (bounded by
    ``window_size`` on sliding-window layers), AND tokens belonging to the same
    contiguous ``image_token_id`` span attend bidirectionally to each other.
    """
    mx = _require_mlx_core()
    if hasattr(token_ids, "tolist"):
        raw = token_ids.tolist()
        if raw and isinstance(raw[0], list):
            ids = [int(t) for t in raw[0]]
        else:
            ids = [int(t) for t in raw]
    else:
        ids = [int(t) for t in token_ids]
    n = len(ids)
    if n <= 0:
        return None

    # Build base causal / sliding-window boolean mask.
    resolved_base = None
    if isinstance(base_mask, mx.array):
        resolved_base = base_mask if base_mask.dtype == mx.bool_ else (base_mask >= 0)
    elif cache is not None and hasattr(cache, "make_mask"):
        try:
            candidate = cache.make_mask(n, return_array=True, window_size=window_size)
            if isinstance(candidate, mx.array):
                resolved_base = (
                    candidate if candidate.dtype == mx.bool_ else (candidate >= 0)
                )
        except Exception:
            resolved_base = None

    if resolved_base is None:
        offset = max(0, int(cache_offset))
        kv_len = offset + n
        q_pos = mx.arange(offset, offset + n, dtype=mx.int32)[:, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, :]
        resolved_base = k_pos <= q_pos
        if window_size is not None and int(window_size) > 0:
            resolved_base = resolved_base & (q_pos < (k_pos + int(window_size)))

    runs = _gemma4_image_token_runs(ids, int(image_token_id))
    if not runs:
        return resolved_base

    block_ids = np.zeros(n, dtype=np.int32)
    for block_num, (start, end) in enumerate(runs, start=1):
        block_ids[start:end] = block_num
    same_block_np = (block_ids[:, None] > 0) & (block_ids[:, None] == block_ids[None, :])
    if window_size is not None and int(window_size) > 0:
        local_idx = np.arange(n, dtype=np.int32)
        same_block_np = same_block_np & (
            np.abs(local_idx[:, None] - local_idx[None, :]) < int(window_size)
        )
    same_block = mx.array(same_block_np, dtype=mx.bool_)
    while same_block.ndim < resolved_base.ndim:
        same_block = mx.expand_dims(same_block, axis=0)

    kv_len = int(resolved_base.shape[-1])
    if kv_len == n:
        return resolved_base | same_block
    if kv_len > n:
        is_fixed_capacity = (
            isinstance(cache, Gemma4TensorOffsetRotatingKVCache)
            or type(cache).__name__ == "TensorOffsetKVCache"
        )
        if is_fixed_capacity:
            k_start = max(0, int(cache_offset))
            if k_start + n <= kv_len:
                parts = []
                if k_start > 0:
                    parts.append(resolved_base[..., :, :k_start])
                parts.append(
                    resolved_base[..., :, k_start : k_start + n] | same_block
                )
                if k_start + n < kv_len:
                    parts.append(resolved_base[..., :, k_start + n :])
                return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
        prefix = resolved_base[..., :, : kv_len - n]
        tail = resolved_base[..., :, kv_len - n :] | same_block
        return mx.concatenate([prefix, tail], axis=-1)
    # Sliding cache truncated to shorter than n: align with the last kv_len keys.
    return resolved_base | same_block[..., :, n - kv_len :]


def _splice_gemma4_vision_embeddings(
    scaled_hidden: Any,
    inputs: Any,
    vision_splice: Any,
) -> Any:
    """Splice projected Gemma 4 vision embeddings AFTER text ``embed_scale``.

    Projected vision embeddings are already in language-model scale; applying
    ``embed_scale`` again would inflate them by ``sqrt(hidden_size)``.
    """
    from mtplx.vision.splice import _splice_rows_into_embedded

    pad_id = int(vision_splice.image_pad_token_id)
    mask = inputs == pad_id
    pad_count = int(mask.sum().item())
    if pad_count == 0:
        return scaled_hidden
    if vision_splice.remaining() < pad_count:
        raise ValueError(
            "Gemma 4 vision splice underflow: prompt has more image tokens "
            f"({vision_splice.cursor + pad_count}) than vision rows ({vision_splice.total_rows})"
        )
    rows = vision_splice.embeddings[vision_splice.cursor : vision_splice.cursor + pad_count]
    vision_splice.cursor += pad_count
    return _splice_rows_into_embedded(scaled_hidden, mask, rows)


_UNSET = object()


def _gemma4_layer_type(layer: Any) -> str:
    layer_type = getattr(layer, "layer_type", None)
    if layer_type is not None:
        return str(layer_type)
    attn = getattr(layer, "self_attn", None)
    if attn is not None:
        attn_type = getattr(attn, "layer_type", None)
        if attn_type is not None:
            return str(attn_type)
        if getattr(attn, "is_sliding", False):
            return "sliding_attention"
    return "full_attention"


def _resolve_target_vision_config(
    target_model: Any,
    text_model: Any,
    target_config: Mapping[str, Any] | None = None,
) -> tuple[Any, int | None]:
    """Resolve ``(use_bidirectional_attention, image_token_id)`` for Gemma 4.

    ``mlx_lm.models.gemma4_text.ModelArgs`` drops ``use_bidirectional_attention``
    and ``image_token_id`` when constructed via ``from_dict()``, whereas the raw
    ``target/config.json`` and ``mlx_lm.models.gemma4.Model.args.text_config``
    retain them.
    """
    bidir: Any = _UNSET
    image_token_id: int | None = None

    if isinstance(target_config, Mapping):
        tcfg = target_config.get("text_config")
        if isinstance(tcfg, Mapping) and "use_bidirectional_attention" in tcfg:
            bidir = tcfg["use_bidirectional_attention"]
        elif "use_bidirectional_attention" in target_config:
            bidir = target_config["use_bidirectional_attention"]
        raw_img = target_config.get("image_token_id")
        if raw_img is None and isinstance(tcfg, Mapping):
            raw_img = tcfg.get("image_token_id")
        if raw_img is not None:
            image_token_id = int(raw_img)

    target_args = getattr(target_model, "args", None)
    if target_args is not None:
        args_tcfg = getattr(target_args, "text_config", None)
        if bidir is _UNSET:
            if isinstance(args_tcfg, Mapping) and "use_bidirectional_attention" in args_tcfg:
                bidir = args_tcfg["use_bidirectional_attention"]
            else:
                candidate = getattr(target_args, "use_bidirectional_attention", _UNSET)
                if candidate is not _UNSET:
                    bidir = candidate
        if image_token_id is None:
            raw_img = getattr(target_args, "image_token_id", None)
            if raw_img is None and isinstance(args_tcfg, Mapping):
                raw_img = args_tcfg.get("image_token_id")
            if raw_img is not None:
                image_token_id = int(raw_img)

    text_cfg = getattr(text_model, "config", None)
    if text_cfg is not None:
        if bidir is _UNSET:
            candidate = getattr(text_cfg, "use_bidirectional_attention", _UNSET)
            if candidate is not _UNSET:
                bidir = candidate
        if image_token_id is None:
            raw_img = getattr(text_cfg, "image_token_id", None)
            if raw_img is not None:
                image_token_id = int(raw_img)

    return (None if bidir is _UNSET else bidir), image_token_id


class Gemma4TargetAdapter:
    """Wrap the loaded MLX-LM Gemma 4 target and expose shared-KV hooks."""

    def __init__(
        self,
        target_model: Any,
        *,
        target_config: Mapping[str, Any] | None = None,
    ):
        self.target_model = target_model
        self.language_model = getattr(target_model, "language_model", target_model)
        self.text_model = getattr(self.language_model, "model", self.language_model)
        self._target_use_bidirectional_attention, self._target_image_token_id = (
            _resolve_target_vision_config(
                target_model,
                self.text_model,
                target_config=target_config,
            )
        )
        self._validate_31b_dense()

    def _use_vision_bidirectional_attention(self) -> bool:
        config = getattr(self.text_model, "config", None)
        bidir_mode = getattr(config, "use_bidirectional_attention", _UNSET)
        if bidir_mode is _UNSET:
            bidir_mode = self._target_use_bidirectional_attention
        return bidir_mode == "vision" or bidir_mode is True

    def _validate_31b_dense(self) -> None:
        config = getattr(self.text_model, "config", None)
        if config is None:
            raise Gemma4AssistantUnsupported("Gemma 4 target has no text config")
        if int(getattr(config, "hidden_size", 0) or 0) != GEMMA4_31B_BACKBONE_HIDDEN_SIZE:
            raise Gemma4AssistantUnsupported("only dense Gemma 4 31B target is scaffolded")
        if int(getattr(config, "hidden_size_per_layer_input", 0) or 0):
            raise Gemma4AssistantUnsupported("Gemma E2B/E4B per-layer inputs are out of scope")
        if bool(getattr(config, "enable_moe_block", False)):
            raise Gemma4AssistantUnsupported("Gemma 26B-A4B MoE target is out of scope")

    def make_cache(self):
        config = getattr(self.text_model, "config", None)
        layers = list(getattr(self.text_model, "layers"))
        first_kv_shared = len(layers) - int(getattr(config, "num_kv_shared_layers", 0) or 0)
        caches = []
        try:
            from mlx_lm.models.cache import KVCache
        except Exception:
            return self.language_model.make_cache()

        for layer in layers[:first_kv_shared]:
            if _gemma4_layer_type(layer) == "full_attention":
                caches.append(KVCache())
            else:
                caches.append(
                    Gemma4RollbackRotatingKVCache(
                        max_size=int(getattr(config, "sliding_window", 512) or 512),
                        keep=0,
                    )
                )
        return caches

    def cache_offset(self, cache: Any) -> int:
        best = 0
        for item in cache or ():
            if item is None:
                continue
            if hasattr(item, "offset"):
                best = max(best, _offset_to_int(item.offset))
            elif hasattr(item, "_idx"):
                best = max(best, _offset_to_int(item._idx))
        return best

    def cache_position(self, cache: Any) -> Any:
        best_val: Any = 0
        best_int = -1
        for item in cache or ():
            if item is None:
                continue
            if hasattr(item, "offset"):
                val = item.offset
            elif hasattr(item, "_idx"):
                val = item._idx
            else:
                continue
            iv = _offset_to_int(val)
            if iv > best_int:
                best_int = iv
                best_val = val
        return best_val

    def windowed_shared_kv_types(self, cache: Any) -> set[str]:
        """The layer types whose ``shared_kv_states`` entry comes from a cache
        that keeps a window (the sliding layers' rotating caches), found the
        way ``forward_with_state`` finds them: the last layer of each type,
        or the layer whose KV it shares. A forward over such a cache returns
        its kept window plus the new rows, not every row."""

        layers = list(self.text_model.layers)
        previous = list(self.text_model.previous_kvs)
        caches = list(cache or ())
        producers: dict[str, Any] = {}
        for idx, layer in enumerate(layers):
            source = int(previous[idx])
            producers[str(layer.layer_type)] = caches[source] if source < len(caches) else None
        return {
            kind
            for kind, item in producers.items()
            if item is not None and getattr(item, "max_size", None) is not None
        }

    def _make_vision_aware_masks(
        self,
        inputs: Any,
        h: Any,
        cache: list[Any],
        *,
        vision_splice: Any | None = None,
    ) -> list[Any]:
        q_len = _shape_dim(inputs, 1, fallback=1)
        if (
            vision_splice is None
            or not self._use_vision_bidirectional_attention()
            or q_len <= 1
        ):
            return self.text_model._make_masks(h, cache)

        config = getattr(self.text_model, "config", None)
        image_token_id = int(
            getattr(
                vision_splice,
                "image_pad_token_id",
                self._target_image_token_id
                if self._target_image_token_id is not None
                else getattr(config, "image_token_id", 258880) or 258880,
            )
        )
        has_image_tokens = int((inputs == image_token_id).sum().item()) > 0
        if not has_image_tokens:
            return self.text_model._make_masks(h, cache)

        # Gemma 4 enables bidirectional intra-image attention ONLY on
        # sliding_attention layers; full_attention (global) layers remain
        # strictly causal and keep the target model's native masks/cache offsets.
        base_masks = list(self.text_model._make_masks(h, cache))
        layers = list(getattr(self.text_model, "layers"))
        sliding_window = getattr(
            self.text_model,
            "window_size",
            getattr(config, "sliding_window", None),
        )
        sliding_mask = None
        sliding_built = False
        masks: list[Any] = []
        for layer, layer_cache, base_mask in zip(layers, cache, base_masks):
            layer_type = _gemma4_layer_type(layer)
            if layer_type == "sliding_attention":
                if not sliding_built:
                    win = int(sliding_window) if sliding_window is not None else None
                    offset = (
                        _offset_to_int(getattr(layer_cache, "offset", 0))
                        if layer_cache is not None
                        else 0
                    )
                    sliding_mask = build_gemma4_bidirectional_vision_mask(
                        inputs,
                        cache=layer_cache,
                        cache_offset=offset,
                        image_token_id=image_token_id,
                        window_size=win,
                        base_mask=base_mask,
                    )
                    sliding_built = True
                masks.append(sliding_mask)
            else:
                masks.append(base_mask)
        return masks

    def forward_with_state(
        self,
        inputs: Any,
        *,
        cache: Any = None,
        phase: str = "unknown",
        telemetry: Gemma4RuntimeTelemetry | None = None,
        long_context_policy: Gemma4LongContextPolicy | None = None,
        compute_logits: bool = True,
        include_cache_offset: bool = True,
        vision_splice: Any | None = None,
    ) -> Gemma4TargetOutput:
        phase = _normalize_attention_phase(phase)
        q_len = _shape_dim(inputs, 1, fallback=1)
        before_counters = _cache_counters(cache)
        before_offset = (
            self.cache_offset(cache)
            if telemetry is not None or long_context_policy is not None
            else 0
        )

        input_embeddings = self.text_model.embed_tokens(inputs)
        h = input_embeddings * float(getattr(self.text_model, "embed_scale", 1.0))
        if vision_splice is not None:
            # Post-embed_scale splice: projected vision rows must not be scaled
            # a second time by sqrt(hidden_size).
            h = _splice_gemma4_vision_embeddings(h, inputs, vision_splice)
        if getattr(self.text_model, "hidden_size_per_layer_input", 0):
            raise Gemma4AssistantUnsupported("per-layer Gemma inputs are not scaffolded")

        layers = list(getattr(self.text_model, "layers"))
        previous_kvs = list(getattr(self.text_model, "previous_kvs"))
        if cache is None:
            cache = [None] * len(layers)
        else:
            cache = list(cache) + [None] * (len(layers) - len(cache))

        masks = self._make_vision_aware_masks(
            inputs, h, cache, vision_splice=vision_splice
        )
        shared_kv_states: dict[str, Any] = {}
        intermediates = [(None, None)] * len(layers)
        for idx, (layer, layer_cache, mask, previous_idx) in enumerate(
            zip(layers, cache, masks, previous_kvs)
        ):
            kvs, offset = intermediates[previous_idx]
            h, kvs, offset = layer(
                h,
                mask,
                layer_cache,
                per_layer_input=None,
                shared_kv=kvs,
                offset=offset,
            )
            intermediates[idx] = (kvs, offset)
            if kvs is not None:
                shared_kv_states[_gemma4_layer_type(layer)] = kvs

        pre_norm_hidden = h
        logits = self.logits_from_hidden(pre_norm_hidden) if compute_logits else None

        after_counters = _cache_counters(cache)
        if telemetry is not None:
            telemetry.record_cache_delta(
                phase=phase,
                before=before_counters,
                after=after_counters,
                offset=before_offset,
                q_len=q_len,
                path="gemma4_target_forward",
            )
        if long_context_policy is not None:
            long_context_policy.guard_cache_delta(
                phase=phase,
                before=before_counters,
                after=after_counters,
                offset=before_offset,
                q_len=q_len,
            )

        return Gemma4TargetOutput(
            logits=logits,
            hidden=pre_norm_hidden,
            shared_kv_states=shared_kv_states,
            cache_offset=self.cache_offset(cache) if include_cache_offset else 0,
            attention_phase=phase,
            cache_counters=after_counters.to_dict(),
        )

    def logits_from_hidden(self, hidden: Any) -> Any:
        from mlx_lm.models.gemma4_text import logit_softcap

        normed = self.text_model.norm(hidden)
        if getattr(self.language_model, "tie_word_embeddings", True):
            logits = self.text_model.embed_tokens.as_linear(normed)
        else:
            logits = self.language_model.lm_head(normed)
        softcap = getattr(self.language_model, "final_logit_softcapping", None)
        if softcap is not None:
            logits = logit_softcap(softcap, logits)
        return logits

    def draft_hidden_from_target_hidden(self, hidden: Any) -> Any:
        return self.text_model.norm(hidden)

    def rollback_speculative_cache(
        self,
        cache: Any,
        *,
        verified_tokens: int,
        committed_tokens: int,
    ) -> int:
        trim = int(verified_tokens) - int(committed_tokens)
        if trim <= 0:
            return 0
        for item in cache or ():
            if item is None:
                continue
            if hasattr(item, "is_trimmable") and not item.is_trimmable():
                continue
            if not hasattr(item, "trim"):
                raise Gemma4AssistantUnsupported(
                    f"Gemma 4 cache item {type(item).__name__} cannot be rolled back"
                )
            item.trim(trim)
        return trim


class Gemma4TensorOffsetRotatingKVCache:
    """Short-context tensor-offset wrapper for Gemma sliding-window caches."""

    def __init__(
        self,
        keys: Any,
        values: Any,
        offset: Any,
        *,
        max_size: int,
        step: int = 256,
    ) -> None:
        mx = _require_mlx_core()
        offset_array = offset if hasattr(offset, "shape") else mx.array(offset, dtype=mx.int32)
        self.cache = [keys, values, offset_array]
        self.max_size = int(max_size)
        self.step = int(step)

    @classmethod
    def from_rotating_cache(
        cls,
        entry: Any,
        *,
        reserve_tokens: int,
    ) -> "Gemma4TensorOffsetRotatingKVCache":
        cache = cls(
            entry.keys,
            entry.values,
            entry.offset,
            max_size=int(entry.max_size),
            step=int(getattr(entry, "step", 256)),
        )
        cache.ensure_capacity(_offset_to_int(entry.offset) + int(reserve_tokens))
        return cache

    @property
    def keys(self):
        return self.cache[0]

    @keys.setter
    def keys(self, value):
        self.cache[0] = value

    @property
    def values(self):
        return self.cache[1]

    @values.setter
    def values(self, value):
        self.cache[1] = value

    @property
    def offset(self):
        return self.cache[2]

    @offset.setter
    def offset(self, value):
        mx = _require_mlx_core()
        self.cache[2] = value if hasattr(value, "shape") else mx.array(value, dtype=mx.int32)

    @property
    def state(self):
        return self.cache

    @state.setter
    def state(self, value):
        self.cache = value

    @property
    def compile_state(self):
        return self.cache

    def ensure_capacity(self, needed: int) -> None:
        if self.keys is None or self.values is None:
            return
        needed = min(int(needed), self.max_size)
        capacity = int(self.keys.shape[2])
        if needed <= capacity:
            return
        mx = _require_mlx_core()
        new_capacity = min(
            self.max_size,
            ((needed + self.step - 1) // self.step) * self.step,
        )
        extra = new_capacity - capacity
        k_shape = (*self.keys.shape[:2], extra, self.keys.shape[3])
        v_shape = (*self.values.shape[:2], extra, self.values.shape[3])
        self.keys = mx.concatenate(
            [self.keys, mx.zeros(k_shape, dtype=self.keys.dtype)],
            axis=2,
        )
        self.values = mx.concatenate(
            [self.values, mx.zeros(v_shape, dtype=self.values.dtype)],
            axis=2,
        )

    def update_and_fetch(self, keys, values):
        mx = _require_mlx_core()
        steps = int(keys.shape[2])
        self.cache[0] = mx.slice_update(self.cache[0], keys, self.cache[2], axes=(2,))
        self.cache[1] = mx.slice_update(self.cache[1], values, self.cache[2], axes=(2,))
        self.cache[2] = self.cache[2] + steps
        return self.cache[0], self.cache[1]

    def make_mask(self, N: int, window_size=None, return_array: bool = False):
        del return_array
        mx = _require_mlx_core()
        capacity = int(self.keys.shape[2])
        rinds = mx.arange(capacity)
        linds = self.cache[2] + mx.arange(int(N))
        mask = linds[:, None] >= rinds[None, :]
        if window_size is not None:
            mask = mask & (linds[:, None] < rinds[None, :] + int(window_size))
        return mask

    def size(self):
        return _offset_to_int(self.cache[2])

    def is_trimmable(self):
        return True

    def trim(self, n):
        mx = _require_mlx_core()
        n = int(n)
        self.cache[2] = mx.maximum(
            self.cache[2] - n,
            mx.array(0, dtype=self.cache[2].dtype),
        )
        return n

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes + self.cache[2].nbytes


class Gemma4RollbackRotatingKVCache:
    """Gemma sliding-window cache with exact speculative prefix rollback.

    Stock MLX ``RotatingKVCache`` deliberately reports non-trimmable once the
    sliding window is full.  That is fine for autoregressive decode, but exact
    speculative decoding must verify a block, keep only the accepted prefix,
    and discard the rejected suffix.  This local cache mirrors MLX-LM's
    temporal-order semantics while retaining enough last-update state to undo
    or partially commit the most recent verify block.
    """

    step = 256

    def __init__(self, max_size: int, keep: int = 0) -> None:
        self.keep = int(keep)
        self.keys = None
        self.values = None
        self.offset = 0
        self.max_size = int(max_size)
        self._idx = 0
        self._last_update: dict[str, Any] | None = None
        self._replaying_prefix = False
        # Off while a chunked prefill runs (``_gemma4_committed_updates``):
        # nothing rolls a prefill chunk back, and the record would hold the
        # previous buffer and the chunk's rows beside the new buffer.
        self._record_updates = True

    def _clear_last_update(self) -> None:
        if not self._replaying_prefix:
            self._last_update = None

    def _save_concat_update(self, keys: Any, values: Any) -> None:
        if self._replaying_prefix or not self._record_updates:
            return
        self._last_update = {
            "kind": "concat",
            "keys": self.keys,
            "values": self.values,
            "offset": int(self.offset),
            "idx": int(self._idx),
            "update_keys": keys,
            "update_values": values,
            "length": int(keys.shape[2]),
        }

    def _save_in_place_update(self, keys: Any, values: Any, *, start: int) -> None:
        if self._replaying_prefix or not self._record_updates:
            return
        mx = _require_mlx_core()
        length = int(keys.shape[2])
        start_index = mx.array(int(start), dtype=mx.int32)
        old_keys = mx.slice(self.keys, start_index, axes=(2,), slice_size=keys.shape)
        old_values = mx.slice(
            self.values,
            start_index,
            axes=(2,),
            slice_size=values.shape,
        )
        self._last_update = {
            "kind": "in_place",
            "offset": int(self.offset),
            "idx": int(self._idx),
            "start": int(start),
            "old_keys": old_keys,
            "old_values": old_values,
            "update_keys": keys,
            "update_values": values,
            "length": length,
        }

    def _trim(self, trim_size: int, value: Any, append: Any = None):
        mx = _require_mlx_core()
        to_cat = []
        if int(trim_size) > 0:
            to_cat = [
                value[..., : self.keep, :],
                value[..., int(trim_size) + self.keep :, :],
            ]
        else:
            to_cat = [value]
        if append is not None:
            to_cat.append(append)
        return mx.concatenate(to_cat, axis=2)

    def _temporal_order(self, value: Any):
        mx = _require_mlx_core()
        if self._idx == value.shape[2]:
            return value
        if self._idx < self.offset:
            return mx.concatenate(
                [
                    value[..., : self.keep, :],
                    value[..., self._idx :, :],
                    value[..., self.keep : self._idx, :],
                ],
                axis=2,
            )
        return value[..., : self._idx, :]

    def _update_concat(self, keys: Any, values: Any):
        self._save_concat_update(keys, values)
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = self._temporal_order(self.keys)
            self.values = self._temporal_order(self.values)
            self._idx = self.keys.shape[2]
            trim_size = self._idx - self.max_size + 1
            self.keys = self._trim(trim_size, self.keys, keys)
            self.values = self._trim(trim_size, self.values, values)
        self.offset += int(keys.shape[2])
        self._idx = int(self.keys.shape[2])
        return self.keys, self.values

    def _update_in_place(self, keys: Any, values: Any):
        mx = _require_mlx_core()
        batch, n_kv_heads, steps, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        prev = int(self.offset)
        if self.keys is None or (
            prev >= self.keys.shape[2] and self.keys.shape[2] < self.max_size
        ):
            new_size = min(self.step, self.max_size - prev)
            k_shape = (batch, n_kv_heads, new_size, k_head_dim)
            v_shape = (batch, n_kv_heads, new_size, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            self._idx = prev

        trim_size = int(self.keys.shape[2]) - self.max_size
        if trim_size > 0:
            self.keys = self._trim(trim_size, self.keys)
            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size

        if self._idx == self.max_size:
            self._idx = self.keep

        write_start = int(self._idx)
        self._save_in_place_update(keys, values, start=write_start)
        self.keys[..., write_start : write_start + steps, :] = keys
        self.values[..., write_start : write_start + steps, :] = values
        self.offset += int(steps)
        self._idx += int(steps)

        if self.offset < self.max_size:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self.keys, self.values

    def update_and_fetch(self, keys: Any, values: Any):
        self._clear_last_update()
        if int(keys.shape[2]) == 1:
            return self._update_in_place(keys, values)
        return self._update_concat(keys, values)

    def _replay_committed_prefix(self, keys: Any, values: Any, committed: int) -> None:
        if int(committed) <= 0:
            return
        self._replaying_prefix = True
        try:
            self.update_and_fetch(
                keys[..., : int(committed), :],
                values[..., : int(committed), :],
            )
        finally:
            self._replaying_prefix = False
            self._last_update = None

    def make_mask(self, n_tokens: int, window_size=None, return_array: bool = False):
        mx = _require_mlx_core()
        n_tokens = int(n_tokens)
        if n_tokens > 1:
            from mlx_lm.models.base import create_causal_mask

            window_size = window_size or self.max_size
            offset = min(self.max_size - 1, int(self.offset))
            if offset + n_tokens > window_size or bool(return_array):
                return create_causal_mask(
                    n_tokens,
                    offset,
                    window_size=window_size,
                )
            return "causal"
        if window_size is None:
            return None
        if self.offset >= window_size and self.max_size > window_size:
            idx = int(self._idx)
            if idx >= self.max_size:
                idx = 0
            mask_size = self.offset + 1 if self.offset < self.max_size else self.max_size
            mask = mx.arange(mask_size) >= (mask_size - int(window_size))
            return mx.roll(mask, shift=idx + 1)
        return None

    def size(self):
        return min(int(self.offset), int(self.max_size))

    @property
    def state(self):
        if self.keys is None:
            return None
        if self.offset < self.keys.shape[2]:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self.keys, self.values

    @state.setter
    def state(self, value) -> None:
        if value is None:
            self.keys = None
            self.values = None
            self.offset = 0
            self._idx = 0
            self._last_update = None
            return
        self.keys, self.values = value

    @property
    def meta_state(self):
        return tuple(map(str, (self.keep, self.max_size, self.offset, self._idx)))

    @meta_state.setter
    def meta_state(self, value) -> None:
        self.keep, self.max_size, self.offset, self._idx = map(int, value)
        self._last_update = None

    def is_trimmable(self):
        return True

    def restore_floor_tokens(self) -> int:
        """The shortest offset ``trim`` can take this buffer back to exactly,
        which is how short a prefix a session-bank restore of it can land
        on. A buffer holding every row trims to any depth; one holding its
        window plus the last forward's rows (a chunked prefill, a warm turn)
        trims back until one full window would remain; a wrapped circular
        buffer or a kept prefix does not trim past its rollback record."""

        offset = int(self.offset)
        if self.keys is None or offset <= 0:
            return 0
        rows = int(self.keys.shape[2])
        floor = offset
        if self.keep == 0 and int(self._idx) == rows:
            if rows >= offset:
                floor = 0
            else:
                floor = offset - max(0, rows - int(self.max_size))
        last = self._last_update
        if last is not None:
            floor = min(floor, offset - int(last.get("length") or 0))
        return max(0, floor)

    def trim(self, n_tokens: int):
        n_tokens = int(n_tokens)
        if n_tokens <= 0:
            return 0
        last = self._last_update
        if last is not None:
            length = int(last.get("length") or 0)
            if n_tokens <= length:
                committed = length - n_tokens
                update_keys = last["update_keys"]
                update_values = last["update_values"]
                if last.get("kind") == "concat":
                    self.keys = last["keys"]
                    self.values = last["values"]
                    self.offset = int(last["offset"])
                    self._idx = int(last["idx"])
                    self._last_update = None
                    self._replay_committed_prefix(update_keys, update_values, committed)
                    return n_tokens
                if last.get("kind") == "in_place":
                    mx = _require_mlx_core()
                    # slice_update takes its start as an array (as the
                    # matching mx.slice in _save_in_place_update already
                    # passes it); a Python int raises TypeError.
                    start_index = mx.array(int(last["start"]), dtype=mx.int32)
                    self.keys = mx.slice_update(
                        self.keys,
                        last["old_keys"],
                        start_index,
                        axes=(2,),
                    )
                    self.values = mx.slice_update(
                        self.values,
                        last["old_values"],
                        start_index,
                        axes=(2,),
                    )
                    self.offset = int(last["offset"])
                    self._idx = int(last["idx"])
                    self._last_update = None
                    self._replay_committed_prefix(update_keys, update_values, committed)
                    return n_tokens

        # No exact last-update rollback covers this trim: it is the session
        # bank restoring a prompt-boundary buffer to an earlier prefix (or a
        # rollback deeper than the last block). The sliding buffer is a
        # window, not a history, so the trim is exact only when every row the
        # next forward attends to is still physically present, in temporal
        # order. Otherwise refuse (return 0): the bank's trim helpers fail
        # closed to a cold prefill. The old fall-through moved offset/_idx
        # back and left the trimmed rows in place, where the next in-place
        # step's front trim and the next concat's temporal rotation both
        # counted them as history -- silently wrong sliding-window KV on a
        # one-token suffix, and on any restore deeper than the last warm
        # turn's suffix.
        n_tokens = min(int(self.offset), n_tokens)
        if n_tokens <= 0 or self.keys is None:
            return 0
        rows = int(self.keys.shape[2])
        if self.keep != 0 or int(self._idx) != rows:
            # A circular buffer (in-place decode has wrapped) or a kept
            # prefix: the newest rows are not the physical tail.
            return 0
        remaining = min(int(self.offset), rows) - n_tokens
        new_offset = int(self.offset) - n_tokens
        if remaining != new_offset and remaining < self.max_size:
            # Partial history (a warm turn's buffer holds max_size-1 window
            # rows plus that turn's suffix) that would leave less than a
            # full window before the restore point.
            return 0
        if remaining <= 0:
            self.keys = None
            self.values = None
            self.offset = 0
            self._idx = 0
            self._last_update = None
            return n_tokens
        self.keys = self.keys[..., :remaining, :]
        self.values = self.values[..., :remaining, :]
        self.offset = new_offset
        self._idx = remaining
        self._last_update = None
        return n_tokens

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def promote_gemma4_cache_for_compiled_verify(
    cache: Any,
    *,
    reserve_tokens: int,
) -> dict[str, int]:
    """Promote Gemma target cache offsets to tensor state for compiled verify."""

    from mtplx.graphbank import TensorOffsetKVCache

    try:
        from mlx_lm.models.cache import KVCache, RotatingKVCache
    except Exception as exc:  # pragma: no cover - import guard for minimal envs
        raise Gemma4AssistantUnsupported(
            f"cannot import MLX cache classes for Gemma compile path: {exc}"
        ) from exc

    stats = {"full": 0, "sliding": 0, "already_promoted": 0, "skipped": 0}
    for idx, entry in enumerate(cache or ()):
        if entry is None:
            stats["skipped"] += 1
            continue
        if isinstance(entry, (TensorOffsetKVCache, Gemma4TensorOffsetRotatingKVCache)):
            if hasattr(entry, "ensure_capacity"):
                entry.ensure_capacity(entry.size() + int(reserve_tokens))
            stats["already_promoted"] += 1
            continue
        if isinstance(entry, KVCache):
            if entry.keys is None or entry.values is None:
                stats["skipped"] += 1
                continue
            cache[idx] = TensorOffsetKVCache.from_kv_cache(
                entry,
                reserve_tokens=int(reserve_tokens),
            )
            stats["full"] += 1
            continue
        if isinstance(entry, RotatingKVCache):
            if entry.keys is None or entry.values is None:
                stats["skipped"] += 1
                continue
            if int(entry.keep) != 0:
                raise Gemma4AssistantUnsupported(
                    "Gemma compiled verify only supports RotatingKVCache keep=0"
                )
            if _offset_to_int(entry.offset) + int(reserve_tokens) > int(entry.max_size):
                raise Gemma4AssistantUnsupported(
                    "Gemma compiled verify is limited to prompts that fit inside "
                    "the sliding-window cache for this phase"
                )
            cache[idx] = Gemma4TensorOffsetRotatingKVCache.from_rotating_cache(
                entry,
                reserve_tokens=int(reserve_tokens),
            )
            stats["sliding"] += 1
            continue
        stats["skipped"] += 1
    return stats


class Gemma4AssistantRuntime:
    def __init__(
        self,
        *,
        target_model: Any,
        tokenizer: Any,
        assistant_model: Any,
        config: Gemma4AssistantRuntimeConfig,
        target_config: Mapping[str, Any] | None = None,
    ):
        resolved_target_config = target_config
        if resolved_target_config is None:
            cfg_path = Path(config.target_model_path) / "config.json"
            if cfg_path.is_file():
                try:
                    resolved_target_config = _load_json(cfg_path)
                except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                    resolved_target_config = None
        self.target_model = target_model
        self.tokenizer = tokenizer
        self.target = Gemma4TargetAdapter(
            target_model,
            target_config=resolved_target_config,
        )
        self.assistant = assistant_model.bind(self.target)
        self.config = config
        self.model_path = config.target_model_path
        self.path = config.target_model_path
        self.mtp_enabled = True
        self.backend_id = BACKEND_NAME
        self.gemma4_external_assistant = True
        self.telemetry = Gemma4RuntimeTelemetry(
            trace_events=bool(config.long_context_policy.trace_paged_attention)
        )
        self._compiled_verify: dict[tuple[int, bool], Any] = {}
        self._compiled_distribution_windows: dict[tuple[int, float, int], Any] = {}
        self.compile_stats: dict[str, Any] = {
            "enabled": False,
            "compiled_calls": 0,
            "fallback_calls": 0,
            "compile_errors": {},
            "promotions": {},
        }
        self.distribution_compile_stats: dict[str, Any] = {
            "enabled": False,
            "compiled_calls": 0,
            "fallback_calls": 0,
            "compile_errors": {},
        }

    def make_cache(self):
        return self.target.make_cache()

    # What the server's memory admission asks every runtime before a
    # prefill (mtplx/server/openai.py, _run_prefill_admission). This backend
    # builds its own caches and runs its own prefill, so it answers for
    # itself instead of the generation loop's settings.

    # Whenever a session bank is present, the prompt cache is cloned before
    # decode (_clone_gemma4_prompt_cache), whatever store-on-prefill says.
    keeps_prompt_snapshot_with_bank = True

    # The reserve the other families are held to (3 GiB a 2,048-row chunk,
    # measured on the 27B, whose fused attention builds no score block) does
    # not describe this backend's forward. Its scratch is its geometry's
    # activations, a fixed part and its widest score block at the measured
    # bytes a pair (GEMMA4_PREFILL_PAIR_BYTES); receipts carry the
    # calibration they were priced with.
    prefill_scratch_calibration = GEMMA4_PREFILL_CALIBRATION

    def text_args(self) -> Any:
        """The target's text config, for the admission's geometry."""

        return getattr(self.target.text_model, "config", None)

    def prefill_forward_widths(
        self, prompt_tokens: int, requested: int | None
    ) -> list[int | None]:
        """The rows one ``_gemma4_prefill_prompt`` forward runs, widest first,
        answered the way the generation loop answers for its own chunked
        prefill: the request's width, then this backend's default when that
        is narrower (the lever the admission pulls before it evicts anyone's
        state or refuses). ``[None]``: every uncached token in one forward
        (``MTPLX_GEMMA4_PREFILL_CHUNK_TOKENS=whole``)."""

        default = gemma4_prefill_chunk_tokens(int(prompt_tokens))
        if default is None:
            return [None]
        first = max(GEMMA4_MIN_PREFILL_CHUNK, int(requested)) if requested else default
        return [first, default] if default < first else [first]

    def prefill_cache_layout(self, context_tokens: int) -> str:
        """Full-attention KV caches and sliding windows, kept as they are
        through decode: nothing repages them."""

        del context_tokens
        return "contiguous_dense_decode"

    def prefill_attention_bytes(self, rows: int, cached_tokens: int) -> int:
        return gemma4_prefill_attention_bytes(self.text_args(), rows, cached_tokens)

    def prefill_kv_bytes_per_token(self) -> int | None:
        """What each prompt row a chunked prefill writes keeps through the
        prefill: the full-attention KV and the drafter's row of the sliding
        KV (``resident_kv_bytes_per_token``); the sliding caches hold a fixed
        window (``window_cache_bytes``). ``None`` for the whole-prompt
        forward, whose sliding layers hold every row until decode trims
        them: the planner's width for every layer."""

        if gemma4_prefill_chunk_tokens(0) is None:
            return None
        return self.resident_kv_bytes_per_token()

    def resident_kv_bytes_per_token(self) -> int:
        """The full-attention KV a token keeps, plus, after a chunked
        prefill, the drafter's row of the sliding KV that the pre-decode
        state holds (``gemma4_drafter_window_kv_bytes_per_token``)."""

        args = self.text_args()
        resident = gemma4_resident_kv_bytes_per_token(args)
        if gemma4_prefill_chunk_tokens(0) is None:
            return resident
        return resident + gemma4_drafter_window_kv_bytes_per_token(args)

    def window_cache_bytes(self, width: int | None = None) -> int:
        """The most the sliding caches hold after a chunked prefill at
        ``width`` rows a forward (the default width when None): the window
        before the last chunk plus its rows (sliding_window - 1 + width
        each). The window alone for the whole-prompt forward, as it was
        priced."""

        args = self.text_args()
        default = gemma4_prefill_chunk_tokens(0)
        if default is None:
            return gemma4_window_cache_bytes(args)
        width = default if width is None else max(GEMMA4_MIN_PREFILL_CHUNK, int(width))
        window = _config_int(args, "sliding_window")
        return gemma4_window_cache_bytes(args, max(0, window - 1) + int(width))

    def prefill_window_bytes(
        self, prompt_tokens: int, new_tokens: int, width: int | None = None
    ) -> int | None:
        """The sliding caches as a prefill of ``new_tokens`` rows at ``width``
        rows a forward leaves them, for a prompt of ``prompt_tokens``: its
        last forward's rows after the window the caches keep, never more than
        the prompt. ``None`` for the whole-prompt forward, whose rows the
        planner's every-layer width already counts."""

        default = gemma4_prefill_chunk_tokens(int(prompt_tokens))
        if default is None:
            return None
        new_tokens = max(0, int(new_tokens))
        if new_tokens <= 0:
            return 0
        width = default if width is None else max(GEMMA4_MIN_PREFILL_CHUNK, int(width))
        args = self.text_args()
        window = _config_int(args, "sliding_window")
        rows = min(int(prompt_tokens), max(0, window - 1) + min(new_tokens, width))
        return gemma4_window_cache_bytes(args, rows)

    def forward_target(
        self,
        input_ids: Any,
        *,
        cache: Any = None,
        phase: str = "unknown",
        compute_logits: bool = True,
        vision_splice: Any | None = None,
    ) -> Gemma4TargetOutput:
        return self.target.forward_with_state(
            input_ids,
            cache=cache,
            phase=phase,
            telemetry=self.telemetry,
            long_context_policy=self.config.long_context_policy,
            compute_logits=compute_logits,
            vision_splice=vision_splice,
        )

    def propose_block(
        self,
        *,
        last_token_id: int,
        hidden: Any,
        shared_kv_states: dict[str, Any],
        kv_offset: int,
        sampler: SamplerConfig,
        rng: np.random.Generator,
        draft_block_size: int | None = None,
    ) -> Gemma4DraftBlock:
        mx = _require_mlx_core()

        del rng

        self.assistant.set_shared_kv(
            shared_kv_states,
            kv_offset,
            position=_gemma4_draft_position(kv_offset),
            kv_valid_len=kv_offset,
        )
        token = mx.array([[int(last_token_id)]], dtype=mx.int32)
        hidden_step = self.target.draft_hidden_from_target_hidden(hidden)
        steps: list[Gemma4DraftStep] = []
        block_size = int(draft_block_size or self.config.draft_block_size)
        for _ in range(max(0, block_size - 1)):
            hidden_step, logits = self.assistant.draft_step(token, hidden_step)
            draft_token_arr = _sample_token_ids_from_logits_mlx(
                logits[:, -1, :][0],
                sampler,
            )
            mx.eval(draft_token_arr)
            draft_token = int(draft_token_arr.item())
            token = mx.array([[int(draft_token)]], dtype=mx.int32)
            steps.append(
                Gemma4DraftStep(
                    token_id=int(draft_token),
                    logits=logits,
                    q_distribution=None,
                    hidden=hidden_step,
                )
            )
        return Gemma4DraftBlock(tuple(steps))

    def verify_block(
        self,
        *,
        primary_token_id: int,
        draft_token_ids: tuple[int, ...],
        cache: Any,
        phase: str = "decode_verify",
        compute_logits: bool = True,
    ) -> Gemma4VerifyBlock:
        if compute_logits and _gemma4_compile_verify_enabled():
            try:
                return self._verify_block_compiled(
                    primary_token_id=primary_token_id,
                    draft_token_ids=draft_token_ids,
                    cache=cache,
                    phase=phase,
                    compute_logits=compute_logits,
                )
            except Exception as exc:
                key = type(exc).__name__
                errors = self.compile_stats.setdefault("compile_errors", {})
                errors[key] = int(errors.get(key, 0)) + 1
                self.compile_stats["fallback_calls"] = (
                    int(self.compile_stats.get("fallback_calls", 0)) + 1
                )
        mx = _require_mlx_core()
        verify_input = (int(primary_token_id), *tuple(int(token) for token in draft_token_ids))
        output = self.target.forward_with_state(
            mx.array([list(verify_input)], dtype=mx.int32),
            cache=cache,
            phase=phase,
            telemetry=self.telemetry,
            long_context_policy=self.config.long_context_policy,
            compute_logits=compute_logits,
        )
        return Gemma4VerifyBlock(
            input_token_ids=verify_input,
            output=output,
            telemetry=self.telemetry.to_dict(),
        )

    def prepare_compiled_verify(self, cache: Any, *, reserve_tokens: int) -> dict[str, int]:
        promotions = promote_gemma4_cache_for_compiled_verify(
            cache,
            reserve_tokens=int(reserve_tokens),
        )
        self.compile_stats["enabled"] = True
        self.compile_stats["promotions"] = dict(promotions)
        return promotions

    def _verify_block_compiled(
        self,
        *,
        primary_token_id: int,
        draft_token_ids: tuple[int, ...],
        cache: Any,
        phase: str,
        compute_logits: bool,
    ) -> Gemma4VerifyBlock:
        mx = _require_mlx_core()
        from mtplx.graphbank import cache_array_tree

        verify_input = (int(primary_token_id), *tuple(int(token) for token in draft_token_ids))
        input_ids = mx.array([list(verify_input)], dtype=mx.int32)
        length = len(verify_input)
        key = (length, bool(compute_logits))
        fn = self._compiled_verify.get(key)
        if fn is None:
            if compute_logits:

                def verify_fn(compiled_input_ids):
                    output = self.target.forward_with_state(
                        compiled_input_ids,
                        cache=cache,
                        phase=phase,
                        telemetry=None,
                        long_context_policy=None,
                        compute_logits=True,
                        include_cache_offset=False,
                    )
                    sliding = output.shared_kv_states.get("sliding_attention")
                    full = output.shared_kv_states.get("full_attention")
                    if sliding is None or full is None:
                        raise Gemma4AssistantUnsupported(
                            "Gemma compiled verify expected full and sliding shared KV"
                        )
                    return (
                        output.logits,
                        output.hidden,
                        sliding[0],
                        sliding[1],
                        full[0],
                        full[1],
                    )
            else:

                def verify_fn(compiled_input_ids):
                    output = self.target.forward_with_state(
                        compiled_input_ids,
                        cache=cache,
                        phase=phase,
                        telemetry=None,
                        long_context_policy=None,
                        compute_logits=False,
                        include_cache_offset=False,
                    )
                    sliding = output.shared_kv_states.get("sliding_attention")
                    full = output.shared_kv_states.get("full_attention")
                    if sliding is None or full is None:
                        raise Gemma4AssistantUnsupported(
                            "Gemma compiled verify expected full and sliding shared KV"
                        )
                    return (
                        output.hidden,
                        sliding[0],
                        sliding[1],
                        full[0],
                        full[1],
                    )

            fn = mx.compile(
                verify_fn,
                inputs=cache_array_tree(cache),
                outputs=cache_array_tree(cache),
            )
            self._compiled_verify[key] = fn
        if compute_logits:
            logits, hidden, sliding_k, sliding_v, full_k, full_v = fn(input_ids)
        else:
            hidden, sliding_k, sliding_v, full_k, full_v = fn(input_ids)
            logits = None
        eval_targets = [hidden, sliding_k, sliding_v, full_k, full_v]
        if logits is not None:
            eval_targets.append(logits)
        mx.eval(*eval_targets)
        self.compile_stats["compiled_calls"] = (
            int(self.compile_stats.get("compiled_calls", 0)) + 1
        )
        output = Gemma4TargetOutput(
            logits=logits,
            hidden=hidden,
            shared_kv_states={
                "sliding_attention": (sliding_k, sliding_v),
                "full_attention": (full_k, full_v),
            },
            cache_offset=self.target.cache_offset(cache),
            attention_phase=_normalize_attention_phase(phase),
            cache_counters=_cache_counters(cache).to_dict(),
        )
        return Gemma4VerifyBlock(
            input_token_ids=verify_input,
            output=output,
            telemetry=self.telemetry.to_dict(),
        )

class Gemma4AssistantBackend(MTPBackend):
    arch_id = ARCH_ID

    def load(self, model_path: Path) -> ModelState:
        raise NotImplementedError(
            "Gemma4AssistantBackend.load requires target+assistant paths; "
            "use load_pair(Gemma4AssistantRuntimeConfig(...))."
        )

    def load_pair(self, config: Gemma4AssistantRuntimeConfig) -> ModelState:
        runtime = load_gemma4_assistant_pair(config)
        return ModelState(
            model_path=config.target_model_path,
            runtime=runtime,
            metadata={
                "arch_id": self.arch_id,
                "backend": BACKEND_NAME,
                "assistant_model_path": str(config.assistant_model_path),
                "draft_block_size": int(config.draft_block_size),
                "qa_pending": True,
                "long_context_policy": config.long_context_policy.to_dict(),
            },
        )

    def verify(self, state: ModelState, draft_tokens: DraftTokens, hidden: Any) -> VerifyOutput:
        raise NotImplementedError("Gemma 4 assistant verify is scaffolded but QA-pending")

    def propose(self, state: ModelState, hidden: Any) -> DraftTokens:
        raise NotImplementedError("Gemma 4 assistant propose is scaffolded but QA-pending")

    def recommended_profile(self) -> str:
        return DEFAULT_PROFILE_NAME

    def health(self) -> dict[str, Any]:
        return {
            "arch_id": self.arch_id,
            "backend": BACKEND_NAME,
            "support_level": "runtime-runnable-qa-pending",
            "can_run_public": True,
            "target_model": OFFICIAL_TARGET_REPO,
            "target_revision": OFFICIAL_TARGET_REVISION,
            "target_quantization": dict(CONSUMER_TARGET_QUANTIZATION),
            "assistant_model": OFFICIAL_ASSISTANT_REPO,
            "assistant_revision": OFFICIAL_ASSISTANT_REVISION,
            "assistant_dtype": PRIMARY_ASSISTANT_DTYPE,
            "draft_block_size": DEFAULT_DRAFT_BLOCK_SIZE,
            "upstream_draft_block_size_hints": {
                "single_request": 6,
                "batched_generation": 3,
                "mtplx_scaffold_default": DEFAULT_DRAFT_BLOCK_SIZE,
            },
            "exact_sampling_required": True,
            "batch_scope": "B=1 only until 160-token QA passes",
            "unsupported": ["ordered_embeddings", "E2B/E4B", "26B-A4B MoE", "audio/video generation"],
        }


def load_gemma4_assistant_pair(config: Gemma4AssistantRuntimeConfig) -> Gemma4AssistantRuntime:
    config.validate_static()
    from mlx_lm.utils import load as mlx_lm_load

    target_config = _load_json(config.target_model_path / "config.json")
    # Now and then the model writes a call in its own form. mlx-lm knows that form
    # from the chat template, and these packs bring none.
    target_model, tokenizer = mlx_lm_load(
        str(config.target_model_path), {"tool_parser_type": "gemma4"}, lazy=True
    )
    assistant_model = load_gemma4_assistant_model(config.assistant_model_path)
    return Gemma4AssistantRuntime(
        target_model=target_model,
        tokenizer=tokenizer,
        assistant_model=assistant_model,
        config=config,
        target_config=target_config,
    )


def load_gemma4_assistant_model(assistant_path: Path | str):
    from mlx_lm.utils import load_model

    model, _config = load_model(
        Path(assistant_path),
        lazy=True,
        get_model_classes=_assistant_model_classes,
    )
    return model


def _whole_law(sampler: SamplerConfig, prompt_ids: Sequence[int], tokens: Sequence[int], rng: np.random.Generator):
    """How a request with a penalty, a bias or min-p takes its words. None where temperature, top-p and top-k say it all.

    ``draw(rows, drafts)`` gives how many drafts stand and the word behind them (``kernels/sampler_law.py``). A draft
    stands as often as the target would have drawn that very word, the rule of every round here. The words in
    ``tokens`` and those of the round are counted.
    """

    if not (sampler_law.law_row(sampler)[7] or client_controls(sampler)):
        return None
    from mtplx.generation import _nemochonk_mtp_on_device_accept

    table = None

    def draw(rows: Any, drafts: Sequence[int] = ()) -> tuple[int, int]:
        nonlocal table
        table = table or sampler_law.Shape(sampler, prompt_ids, int(rows.shape[-1]))
        told = table.told(tokens)
        if not drafts:
            return 0, sampler_law.draw_word(rows, sampler_law.laws([sampler]), told, float(rng.random()))
        kept, instead, bonus, _ = _nemochonk_mtp_on_device_accept(
            rows, drafts, (), sampler, rng.random(len(drafts)).tolist(), float(rng.random()), need_bonus=True, shape=told)
        return kept, bonus if instead is None else instead

    return draw


def gemma4_exact_speculative_round(
    runtime: Gemma4AssistantRuntime,
    *,
    primary_token_id: int,
    hidden: Any,
    shared_kv_states: dict[str, Any],
    kv_offset: int,
    cache: Any,
    sampler: SamplerConfig,
    rng: np.random.Generator,
    allow_unverified: bool = False,
    draft_block_size: int | None = None,
    draft_sampler: SamplerConfig | None = None,
    copied: Sequence[int] = (),
    draw: Any | None = None,
) -> Gemma4ExactRoundResult:
    """Run one B=1 exact Gemma assistant-backed speculative round.

    ``copied`` words (mtplx/copied_rounds.py) are checked in place of the assistant's. ``draw`` (``_whole_law``)
    takes the target's words in place of ``sampler``.

    Gemma uses target-sampled prefix verification: the target samples one token
    from every verifier row, assistant drafts are accepted while they match that
    target-sampled prefix, and the first mismatch falls back to the target
    sample. This is exact for Gemma without p/q residual correction.
    """
    del allow_unverified

    mx = _require_mlx_core()

    distribution_mode = _target_distribution_mode(runtime.config.target_distribution_mode)
    proposal_sampler = draft_sampler or sampler
    draft_started = time.perf_counter()
    drafts = tuple(int(token) for token in copied) or runtime.propose_block(
        last_token_id=primary_token_id,
        hidden=hidden,
        shared_kv_states=shared_kv_states,
        kv_offset=kv_offset,
        sampler=proposal_sampler,
        rng=rng,
        draft_block_size=draft_block_size,
    ).token_ids
    draft_time_s = time.perf_counter() - draft_started
    verify_started = time.perf_counter()
    # A round of drafts often ends early, so its rows are read one by one. Most of a copy stands: one read for all.
    lazy_target_sampling = draw is None and not copied and float(getattr(sampler, "temperature", 0.0) or 0.0) > 0.0
    verify = runtime.verify_block(
        primary_token_id=primary_token_id,
        draft_token_ids=drafts,
        cache=cache,
        compute_logits=not lazy_target_sampling,
    )
    verify_time_s = time.perf_counter() - verify_started

    accepted: list[int] = []
    correction: int | None = None
    bonus: int | None = None
    target_distribution_time_s = 0.0
    target_hidden_time_s = 0.0
    row_distribution_evals = 0
    target_distribution_metadata: dict[str, Any] = {
        "oracle": "gemma4_target_prefix_exact",
        "exact": True,
        "p_q_residual": False,
        "materialized_windows": 0,
        "materialized_rows": 0,
        "sampling_strategy": (
            "row_lazy_logits" if lazy_target_sampling else "all_rows_logits"
        ),
        "target_sample_rows": len(drafts) + 1,
        "top_k": int(getattr(sampler, "top_k", 0) or 0),
        "batch_size": 1,
        "oracle_window_size": _gemma4_target_distribution_window_size(),
    }

    target_sample_started = time.perf_counter()
    if draw is not None:
        kept, word = draw(verify.output.logits[0, : len(drafts) + 1], drafts)
        accepted = list(drafts[:kept])
        correction, bonus = (word, None) if kept < len(drafts) else (None, word)
        row_distribution_evals = len(drafts) + 1
    elif lazy_target_sampling:
        for depth in range(len(drafts) + 1):
            row_logits = runtime.target.logits_from_hidden(
                verify.output.hidden[:, depth : depth + 1, :]
            )
            target_token_arr = _sample_token_ids_from_logits_mlx(row_logits, sampler)
            mx.eval(target_token_arr)
            row_distribution_evals += 1
            target_token = int(target_token_arr.reshape(-1).tolist()[0])
            if depth < len(drafts):
                if drafts[depth] == target_token:
                    accepted.append(target_token)
                    continue
                correction = target_token
                break
            bonus = target_token
    else:
        target_token_arr = _sample_token_ids_from_logits_mlx(
            verify.output.logits[:, : len(drafts) + 1, :],
            sampler,
        )
        mx.eval(target_token_arr)
        target_tokens = [int(token) for token in target_token_arr.reshape(-1).tolist()]
        row_distribution_evals = len(target_tokens)
        for draft, target_token in zip(drafts, target_tokens):
            if draft == target_token:
                accepted.append(target_token)
                continue
            correction = target_token
            break
        if correction is None:
            bonus = target_tokens[len(drafts)]
    target_distribution_time_s = time.perf_counter() - target_sample_started
    target_distribution_metadata["materialized_rows"] = int(row_distribution_evals)
    target_distribution_metadata["materialized_windows"] = 1 if row_distribution_evals else 0
    accept_started = time.perf_counter()
    accept_time_s = time.perf_counter() - accept_started

    rejected = len(verify.input_token_ids) - (1 + len(accepted))
    next_hidden = verify.output.hidden[:, len(accepted) : len(accepted) + 1, :]
    next_shared_kv_states = _slice_shared_kv_states(
        verify.output.shared_kv_states,
        rejected_tokens=rejected,
    )
    rollback_started = time.perf_counter()
    runtime.target.rollback_speculative_cache(
        cache,
        verified_tokens=len(verify.input_token_ids),
        committed_tokens=1 + len(accepted),
    )
    rollback_time_s = time.perf_counter() - rollback_started
    next_primary = bonus if correction is None else correction
    return Gemma4ExactRoundResult(
        accepted_token_ids=tuple(accepted),
        corrected_token_id=None if correction is None else int(correction),
        bonus_token_id=None if bonus is None else int(bonus),
        next_primary_token_id=None if next_primary is None else int(next_primary),
        accepted_count=len(accepted),
        metadata={
            "arch_id": ARCH_ID,
            "backend": BACKEND_NAME,
            "qa_status": "runtime_integrated_app_qa_pending",
            "draft_block_size": int(runtime.config.draft_block_size),
            "all_drafts_accepted": correction is None,
            "rejected_verified_tokens": int(rejected),
            "timing_s": {
                "draft": float(draft_time_s),
                "verify": float(verify_time_s),
                "target_hidden": float(target_hidden_time_s),
                "target_distribution": float(target_distribution_time_s),
                "accept": float(accept_time_s),
                "rollback": float(rollback_time_s),
            },
            "target_distribution_mode": distribution_mode,
            "row_distribution_evals": int(row_distribution_evals),
            "target_distribution_metadata": dict(target_distribution_metadata),
            "cache_counters": dict(verify.output.cache_counters),
            "cache_offset": int(verify.output.cache_offset),
            "telemetry": runtime.telemetry.to_dict(),
            "compiled_verify": dict(runtime.compile_stats),
            "compiled_distribution": dict(runtime.distribution_compile_stats),
            "long_context_policy": runtime.config.long_context_policy.to_dict(),
        },
        next_hidden=next_hidden,
        next_shared_kv_states=next_shared_kv_states,
        next_kv_offset=runtime.target.cache_offset(cache),
    )


def _assistant_model_classes(config: dict[str, Any]):
    from mlx_lm.models import gemma4_text

    import mlx.core as mx
    import mlx.nn as nn

    def _shared_kv_decoder_layer(text_config: Any, index: int):
        try:
            layer = gemma4_text.DecoderLayer(
                text_config,
                layer_idx=index,
                kv_shared_only=True,
            )
        except TypeError:
            layer = gemma4_text.DecoderLayer(text_config, layer_idx=index)
        attention = getattr(layer, "self_attn", None)
        if getattr(attention, "is_kv_shared_layer", True) is False:
            raise Gemma4AssistantUnsupported(
                "Gemma assistant decoder layer is not shared-KV-only"
            )
        return layer

    class _DraftInner(nn.Module):
        def __init__(self, text_config: Any):
            super().__init__()
            self.config = text_config
            self.embed_tokens = nn.Embedding(text_config.vocab_size, text_config.hidden_size)
            self.layers = [
                _shared_kv_decoder_layer(text_config, index)
                for index in range(text_config.num_hidden_layers)
            ]
            self.norm = nn.RMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)

    class Gemma4AssistantDraftModel(nn.Module):
        def __init__(self, args: Gemma4AssistantArgs):
            super().__init__()
            args.validate_31b_dense()
            text_config = gemma4_text.ModelArgs.from_dict(dict(args.text_config or {}))
            text_config.num_kv_shared_layers = text_config.num_hidden_layers
            self.args = args
            self.config = args
            self.text_config = text_config
            self.model = _DraftInner(text_config)
            self.pre_projection = nn.Linear(
                2 * args.backbone_hidden_size,
                text_config.hidden_size,
                bias=False,
            )
            self.post_projection = nn.Linear(
                text_config.hidden_size,
                args.backbone_hidden_size,
                bias=False,
            )
            if not args.tie_word_embeddings:
                self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)
            self._lm_head_fn = None
            self._input_embed = None
            self._input_embed_scale = 1.0
            self._shared_kv = None
            self._position = 0
            self._kv_valid_len = 0

        def bind(self, target: Any):
            if self.config.use_ordered_embeddings:
                raise Gemma4AssistantUnsupported("centroid-routed assistant heads are out of scope")
            if self.config.tie_word_embeddings:
                self._lm_head_fn = self.model.embed_tokens.as_linear
            else:
                self._lm_head_fn = self.lm_head
            text_model = getattr(target, "text_model", None)
            if text_model is None:
                language_model = getattr(target, "language_model", target)
                text_model = getattr(language_model, "model", language_model)
            self._input_embed = text_model.embed_tokens
            self._input_embed_scale = float(getattr(text_model, "embed_scale", 1.0))
            target_config = getattr(text_model, "config", None)
            if target_config is not None:
                self.config.target_layer_types[:] = list(
                    getattr(target_config, "layer_types", []) or []
                )
            return self

        def make_cache(self):
            return []

        def reset(self, target: Any):
            self.bind(target)
            self._shared_kv = None
            self._position = 0
            self._kv_valid_len = 0
            return self.make_cache()

        def set_shared_kv(
            self,
            shared_kv_states: dict[str, Any],
            kv_offset: Any,
            position: Any = None,
            kv_valid_len: Any = None,
            left_padding: Any = None,
        ) -> None:
            if kv_valid_len is None:
                kv_valid_len = kv_offset
            if left_padding is not None:
                shared_kv_states = normalize_batched_shared_kv_states(
                    shared_kv_states,
                    kv_valid_len=kv_valid_len,
                    left_padding=left_padding,
                )
            self._shared_kv = shared_kv_states
            self._position = kv_offset if position is None else position
            self._kv_valid_len = kv_valid_len

        def draft_step(self, token: Any, previous_hidden: Any) -> tuple[Any, Any]:
            if self._shared_kv is None:
                raise RuntimeError("set_shared_kv() must be called before draft_step()")
            if self._input_embed is None:
                raise RuntimeError("bind(target) must be called before draft_step()")
            token_embed = self._input_embed(token) * self._input_embed_scale
            inputs_embeds = mx.concatenate([token_embed, previous_hidden], axis=-1)
            return self(inputs_embeds)

        def __call__(self, inputs_embeds: Any) -> tuple[Any, Any]:
            position_ids = _position_ids(self._position)
            h = self.pre_projection(inputs_embeds)
            query_len = h.shape[1]
            query_offset = (
                int(position_ids[0, 0].item())
                if position_ids.shape[0] == 1
                else position_ids[:, 0]
            )
            masks = make_drafter_masks(
                self._shared_kv,
                query_len=query_len,
                query_offset=query_offset,
                sliding_window=self.text_config.sliding_window,
                dtype=h.dtype,
                kv_valid_len=self._kv_valid_len,
            )
            offset = mx.array(query_offset) if isinstance(query_offset, int) else query_offset
            for layer in self.model.layers:
                kv = self._shared_kv[layer.layer_type]
                h, _, _ = layer(
                    h,
                    masks.get(layer.layer_type),
                    None,
                    per_layer_input=None,
                    shared_kv=kv,
                    offset=offset,
                )
            h = self.model.norm(h)
            next_hidden = self.post_projection(h)
            logits = self._lm_head_fn(h)
            return next_hidden, logits

        def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]:
            sanitized = {}
            for key, value in weights.items():
                if key == "masked_embedding.token_ordering":
                    continue
                if key == "lm_head.weight" and self.config.tie_word_embeddings:
                    continue
                sanitized[key] = value
            return sanitized

    return Gemma4AssistantDraftModel, Gemma4AssistantArgs


def _position_ids(position: Any):
    mx = _require_mlx_core()
    if isinstance(position, int):
        return mx.array([[position]])
    if hasattr(position, "shape"):
        if getattr(position, "ndim", 0) == 0:
            return position.reshape((1, 1))
        if getattr(position, "ndim", 0) == 1:
            return position[:, None]
        return position
    return mx.array(position)


def _slice_shared_kv_states(
    shared_kv_states: dict[str, Any],
    *,
    rejected_tokens: int,
) -> dict[str, Any]:
    if int(rejected_tokens) <= 0:
        return dict(shared_kv_states)
    out: dict[str, Any] = {}
    for layer_type, kv in shared_kv_states.items():
        keys, values = kv
        valid = max(1, int(keys.shape[-2]) - int(rejected_tokens))
        out[layer_type] = (keys[..., :valid, :], values[..., :valid, :])
    return out


def _bidirectional_swa_mask(
    *,
    query_len: int,
    query_offset: Any,
    kv_len: int,
    window: int,
    kv_valid_len: Any = None,
    key_offset: Any = 0,
    dtype: Any,
):
    mx = _require_mlx_core()
    if (
        isinstance(query_offset, int)
        and (kv_valid_len is None or isinstance(kv_valid_len, int))
        and isinstance(key_offset, int)
        and kv_len <= window
        and query_offset - key_offset < window
        and key_offset + kv_len - (query_offset + query_len) < window
    ):
        return None
    if isinstance(query_offset, int):
        if hasattr(key_offset, "size") and getattr(key_offset, "size", 0) == 1:
            key_offset = int(key_offset.item())
        if hasattr(kv_valid_len, "size") and getattr(kv_valid_len, "size", 0) == 1:
            kv_valid_len = int(kv_valid_len.item())
        q_idx = mx.arange(query_offset, query_offset + query_len)[:, None]
        k_idx_2d = mx.arange(key_offset, key_offset + kv_len)[None, :]
        dist = q_idx - k_idx_2d
        inside = (dist > -window) & (dist < window)
        if kv_valid_len is not None:
            inside = inside & (k_idx_2d < int(kv_valid_len))
        bias = mx.where(
            inside,
            mx.array(0.0, dtype=dtype),
            mx.array(-mx.inf, dtype=dtype),
        )
        return bias[None, None, :, :]

    offsets = query_offset
    q_idx = offsets[:, None] + mx.arange(query_len)[None, :]
    if hasattr(key_offset, "shape"):
        k_idx_3d = key_offset[:, None, None] + mx.arange(kv_len)[None, None, :]
    else:
        k_idx_3d = mx.arange(key_offset, key_offset + kv_len)[None, None, :]
    dist = q_idx[:, :, None] - k_idx_3d
    inside = (dist > -window) & (dist < window)
    if kv_valid_len is not None:
        valid = kv_valid_len if not isinstance(kv_valid_len, int) else mx.array(kv_valid_len)
        inside = inside & (k_idx_3d < valid[:, None, None])
    bias = mx.where(
        inside,
        mx.array(0.0, dtype=dtype),
        mx.array(-mx.inf, dtype=dtype),
    )
    return bias[:, None, :, :]


def _bidirectional_full_mask(
    *,
    query_len: int,
    kv_len: int,
    kv_valid_len: Any = None,
    key_offset: Any = 0,
    dtype: Any,
):
    del query_len
    mx = _require_mlx_core()
    if kv_valid_len is None:
        return None
    if isinstance(kv_valid_len, int):
        if isinstance(key_offset, int) and key_offset + kv_len <= kv_valid_len:
            return None
        k_idx = mx.arange(key_offset, key_offset + kv_len)
        inside = k_idx < int(kv_valid_len)
        bias = mx.where(
            inside, mx.array(0.0, dtype=dtype), mx.array(-mx.inf, dtype=dtype)
        )
        return bias[None, None, None, :]
    if hasattr(key_offset, "shape"):
        k_idx = key_offset[:, None] + mx.arange(kv_len)[None, :]
    else:
        k_idx = mx.arange(key_offset, key_offset + kv_len)[None, :]
    inside = k_idx < kv_valid_len[:, None]
    bias = mx.where(inside, mx.array(0.0, dtype=dtype), mx.array(-mx.inf, dtype=dtype))
    return bias[:, None, None, :]


def _kv_len(kv: Any) -> int:
    keys, _values = kv
    return int(keys.shape[-2])


def _shape_dim(value: Any, axis: int, *, fallback: int) -> int:
    shape = getattr(value, "shape", None)
    if shape is None:
        return int(fallback)
    try:
        return int(shape[axis])
    except Exception:
        return int(fallback)


def _offset_to_int(value: Any) -> int:
    if isinstance(value, int):
        return int(value)
    if hasattr(value, "item"):
        mx = _require_mlx_core()
        mx.eval(value)
        try:
            return int(value.item())
        except ValueError:
            return int(value.max().item())
    return int(value)


def _cache_counters(cache: Any) -> Gemma4CacheCounters:
    totals = {name: 0 for name in GEMMA4_CACHE_COUNTERS}
    for item in _walk_cache_items(cache):
        stats = item if isinstance(item, dict) else None
        if stats is None:
            raw_stats = getattr(item, "stats", None)
            stats = raw_stats if isinstance(raw_stats, dict) else {}
        for name in GEMMA4_CACHE_COUNTERS:
            raw_value = stats.get(name) if isinstance(stats, dict) else None
            if raw_value is None:
                raw_value = getattr(item, name, 0)
            try:
                totals[name] += int(raw_value)
            except Exception:
                continue
    return Gemma4CacheCounters(**totals)


def _walk_cache_items(cache: Any):
    if cache is None:
        return
    if isinstance(cache, dict):
        yield cache
        for value in cache.values():
            yield from _walk_cache_items(value)
        return
    if isinstance(cache, (list, tuple)):
        for value in cache:
            yield from _walk_cache_items(value)
        return
    yield cache


def _target_distribution_mode(configured: str | None = None) -> str:
    import os

    value = os.environ.get(
        "MTPLX_GEMMA4_TARGET_DISTRIBUTIONS",
        str(configured or DEFAULT_TARGET_DISTRIBUTION_MODE),
    )
    normalized = value.strip().lower().replace("-", "_")
    if normalized in {
        "gemma4_target_prefix_exact",
        "target_prefix",
        "target_prefix_exact",
        "prefix_walk",
        "prefix_walk_debug",
        "sampled_prefix",
        "mlx_vlm_prefix_walk",
        # Backward-compatible names from the abandoned Gemma p/q oracle lane.
        "gemma4_sparse_head",
        "sparse_head",
        "sparse",
        "progressive",
        "progressive_hidden",
        "windowed",
        "windowed_hidden",
        "adaptive_hidden",
        "row_lazy_hidden",
        "hidden",
        "batched",
        "batch",
        "batched_logits",
        "batched_logits_debug",
        "all_rows",
        "bonus_lazy",
        "bonus_lazy_logits",
        "lazy_bonus",
        "draft_batched_bonus_lazy",
        "dense_logits_topk_debug",
        "fused",
        "fused_logits",
        "fused_logits_topk",
        "metal_logits_topk",
        "logits_topk",
        "certified",
        "certified_topk",
        "certified_top_k",
        "topk_certified",
        "row_logits",
        "lazy_logits",
        "row_lazy_logits",
        "row_lazy_logits_debug",
        "logits",
    }:
        return "gemma4_target_prefix_exact"
    raise ValueError("MTPLX_GEMMA4_TARGET_DISTRIBUTIONS must be 'gemma4_target_prefix_exact'")


def _gemma4_target_distribution_window_size() -> int:
    import os

    try:
        return max(
            1,
            int(
                os.environ.get(
                    "MTPLX_GEMMA4_TARGET_DISTRIBUTION_WINDOW",
                    str(DEFAULT_TARGET_DISTRIBUTION_WINDOW_SIZE),
                )
            ),
        )
    except (TypeError, ValueError):
        return DEFAULT_TARGET_DISTRIBUTION_WINDOW_SIZE


def _gemma4_compile_verify_enabled() -> bool:
    import os

    return _env_truthy(os.environ.get("MTPLX_GEMMA4_COMPILE_VERIFY"))


def _gemma4_compile_distributions_enabled() -> bool:
    import os

    return _env_truthy(os.environ.get("MTPLX_GEMMA4_COMPILE_DISTRIBUTIONS", "1"))


def _gemma4_force_hidden_eval_before_distribution() -> bool:
    import os

    return _env_truthy(
        os.environ.get("MTPLX_GEMMA4_EVAL_TARGET_HIDDEN_BEFORE_DISTRIBUTION")
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _require_mlx_core():
    import mlx.core as mx

    return mx


def _ensure_thread_streams() -> None:
    if getattr(_THREAD_LOCAL, "gemma4_streams_ready", False):
        return
    mx = _require_mlx_core()
    try:
        # The Gemma target/assistant are loaded on the server thread, then
        # generation runs in MTPLX's serialized worker.  MLX stream ids are
        # thread-local, so create the first non-default GPU stream in the worker
        # before evaluating lazy arrays that were queued on Stream(gpu, 1).
        mx.new_stream(mx.gpu)
    except Exception:
        pass
    _THREAD_LOCAL.gemma4_streams_ready = True


def _decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    try:
        return tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode(token_ids)


def _stop_token_ids(tokenizer: Any) -> set[int]:
    values: set[int] = set()
    for name in ("eos_token_ids", "eos_token_id", "pad_token_id"):
        raw = getattr(tokenizer, name, None)
        if isinstance(raw, (list, tuple, set)):
            values.update(int(item) for item in raw if item is not None)
        elif raw is not None:
            try:
                values.add(int(raw))
            except (TypeError, ValueError):
                pass
    return values


def _strip_terminal_stop(tokens: list[int], stop_ids: set[int]) -> list[int]:
    while tokens and int(tokens[-1]) in stop_ids:
        tokens = tokens[:-1]
    return tokens


def _emit_gemma_token(
    token_id: int,
    *,
    stop_ids: set[int],
    token_callback: Any | None,
) -> None:
    if token_callback is not None and int(token_id) not in stop_ids:
        token_callback([int(token_id)])


class _Gemma4RepetitionAwareWire:
    """Armed-stream holdback for the repetition stop (F35), gemma4 loops.

    Same contract as the serial-lane fix in :mod:`mtplx.generation`, whose
    ``_repetition_stream_holdback_tokens`` / ``_repetition_stream_emit_limit``
    are imported (not duplicated): while the uncapped repetition stop is
    armed, the wire must never outrun a future trim — both gemma4 loops used
    to emit every token BEFORE ``_trim_repeated_suffix`` ran, so a fired trim
    left already-streamed garbage on the wire (stream != non-stream, wire >
    usage). A detector-window tail is held back and reconciled by ``flush``
    once the trim decision is known. Disarmed requests keep the historical
    per-token ``_emit_gemma_token`` pattern byte for byte.
    """

    def __init__(
        self,
        tokens: list[int],
        *,
        config: Any,
        stop_ids: set[int],
        token_callback: Any | None,
    ) -> None:
        from mtplx.generation import (
            _repetition_stream_emit_limit,
            _repetition_stream_holdback_tokens,
        )

        self._tokens = tokens
        self._config = config
        self._stop_ids = stop_ids
        self._callback = token_callback
        self._emit_limit = _repetition_stream_emit_limit
        self._holdback = (
            _repetition_stream_holdback_tokens(config)
            if token_callback is not None
            else 0
        )
        self._streamed = 0

    def emit(self) -> None:
        """Release whatever is wire-safe after a token was appended."""

        if self._callback is None:
            return
        if self._holdback <= 0:
            _emit_gemma_token(
                self._tokens[-1],
                stop_ids=self._stop_ids,
                token_callback=self._callback,
            )
            return
        limit = self._emit_limit(len(self._tokens), self._config, self._holdback)
        if limit > self._streamed:
            released = [
                int(token)
                for token in self._tokens[self._streamed : limit]
                if int(token) not in self._stop_ids
            ]
            self._streamed = limit
            if released:
                self._callback(released)

    def flush(self) -> None:
        """Post-loop reconcile: the trim decision is known here — release
        the held tail in full (no trim) or the post-trim remainder."""

        if self._callback is None or self._holdback <= 0:
            return
        self._streamed = min(self._streamed, len(self._tokens))
        held = [
            int(token)
            for token in self._tokens[self._streamed :]
            if int(token) not in self._stop_ids
        ]
        self._streamed = len(self._tokens)
        if held:
            self._callback(held)


def _gemma4_session_extra_state(
    *,
    shared_kv_states: dict[str, Any],
    kv_offset: int,
) -> dict[str, Any]:
    return {
        "gemma4_shared_kv_states": dict(shared_kv_states),
        "gemma4_kv_offset": int(kv_offset),
        "gemma4_session_state_policy": GEMMA4_SESSION_STATE_POLICY,
    }


def _gemma4_prefill_prompt(
    runtime: Gemma4AssistantRuntime,
    prompt_ids: list[int],
    *,
    cache: Any,
    phase: str,
    abort_check: Any | None = None,
    vision_splice: Any | None = None,
) -> tuple[Gemma4TargetOutput, float]:
    """Forward the uncached rows of a prompt; return the last row's logits
    and hidden, the drafter's shared KV and the cache offset.

    Rows within one prefill width (``gemma4_prefill_chunk_tokens``) are one
    forward. A longer span runs in chunks (``gemma4_prefill_spans``): the
    full-attention layers materialize their scores
    (``gemma4_prefill_attention_pairs``), and one forward over N rows builds
    N x N of them, 92 GiB at 24,026 tokens on the 31B. A chunk's block is
    chunk x (cached + chunk) instead. The
    caches carry across chunks the way they carry across turns; every
    chunk is evaluated, the request's abort check runs between chunks, and
    MLX's buffer pool is emptied after each (a chunk's score buffers are
    larger than the last chunk's, so the pool could never reuse them).
    """

    mx = _require_mlx_core()
    started = time.perf_counter()
    width = gemma4_prefill_chunk_tokens(runtime.target.cache_offset(cache) + len(prompt_ids))
    spans = (
        gemma4_vision_prefill_spans(
            prompt_ids,
            width,
            image_token_id=int(vision_splice.image_pad_token_id),
        )
        if vision_splice is not None
        else gemma4_prefill_spans(len(prompt_ids), width)
    )
    if len(spans) > 1:
        output = _gemma4_prefill_chunks(
            runtime,
            prompt_ids,
            spans,
            cache=cache,
            phase=phase,
            abort_check=abort_check,
            vision_splice=vision_splice,
        )
        return output, time.perf_counter() - started
    output = runtime.forward_target(
        mx.array([prompt_ids], dtype=mx.int32),
        cache=cache,
        phase=phase,
        compute_logits=False,
        vision_splice=vision_splice,
    )
    last_hidden = output.hidden[:, -1:, :]
    last_logits = runtime.target.logits_from_hidden(last_hidden)
    mx.eval(last_logits, last_hidden)
    return (
        Gemma4TargetOutput(
            logits=last_logits,
            hidden=last_hidden,
            shared_kv_states=output.shared_kv_states,
            cache_offset=output.cache_offset,
            attention_phase=output.attention_phase,
            cache_counters=dict(output.cache_counters),
        ),
        time.perf_counter() - started,
    )


@contextmanager
def _gemma4_committed_updates(cache: Any):
    """Hold the sliding caches' rollback records off while a chunked prefill
    runs: nothing rolls a prefill chunk back (a speculative round records
    its own update), and a record keeps the previous buffer and the chunk's
    rows alive beside the new buffer, for every sliding layer."""

    windows = [item for item in cache or () if isinstance(item, Gemma4RollbackRotatingKVCache)]
    for item in windows:
        item._record_updates = False
    try:
        yield
    finally:
        for item in windows:
            item._record_updates = True


def _gemma4_cache_arrays(cache: Any) -> list[Any]:
    arrays: list[Any] = []
    for item in cache or ():
        for name in ("keys", "values"):
            value = getattr(item, name, None) if item is not None else None
            if value is not None:
                arrays.append(value)
    return arrays


def _gemma4_prefill_chunks(
    runtime: Gemma4AssistantRuntime,
    prompt_ids: list[int],
    spans: list[tuple[int, int]],
    *,
    cache: Any,
    phase: str,
    abort_check: Any | None,
    vision_splice: Any | None = None,
) -> Gemma4TargetOutput:
    """``_gemma4_prefill_prompt`` over more than one span.

    The drafter reads the shared KV one forward over the whole span would
    return (``propose_block``; its sliding mask is placed by the length of
    that KV). A full-attention cache returns every row, so the last chunk's
    return is already that. A sliding cache returns its kept window plus the
    chunk's rows, so the drafter's copy is built as the chunks run: the first
    chunk's return, then each later chunk's own rows, written into one array
    sized for the span. That is one sliding layer's rows, beside the
    full-attention KV the cache holds anyway.
    """

    from mtplx.generation import _check_postcommit_abort

    mx = _require_mlx_core()
    total = len(prompt_ids)
    windowed = runtime.target.windowed_shared_kv_types(cache)
    drafter_kv: dict[str, tuple[Any, Any]] = {}
    filled: dict[str, int] = {}
    with _gemma4_committed_updates(cache):
        for index, (start, end) in enumerate(spans):
            if index:
                _check_postcommit_abort(abort_check)
            output = runtime.forward_target(
                mx.array([prompt_ids[start:end]], dtype=mx.int32),
                cache=cache,
                phase=phase,
                compute_logits=False,
                vision_splice=vision_splice,
            )
            for kind in windowed:
                keys, values = output.shared_kv_states[kind]
                if index == 0:
                    rest = (*keys.shape[:-2], total - end, keys.shape[-1])
                    drafter_kv[kind] = (
                        mx.concatenate([keys, mx.zeros(rest, dtype=keys.dtype)], axis=2),
                        mx.concatenate([values, mx.zeros(rest, dtype=values.dtype)], axis=2),
                    )
                    filled[kind] = int(keys.shape[-2])
                    continue
                rows = end - start
                row = filled[kind]
                kept_keys, kept_values = drafter_kv[kind]
                kept_keys[..., row : row + rows, :] = keys[..., -rows:, :]
                kept_values[..., row : row + rows, :] = values[..., -rows:, :]
                filled[kind] = row + rows
            drafter_arrays = [array for pair in drafter_kv.values() for array in pair]
            if end == total:
                final = output
                break
            mx.eval(_gemma4_cache_arrays(cache) + drafter_arrays)
            output = None
            mx.clear_cache()
    last_hidden = final.hidden[:, -1:, :]
    last_logits = runtime.target.logits_from_hidden(last_hidden)
    mx.eval(last_logits, last_hidden, *drafter_arrays)
    result = Gemma4TargetOutput(
        logits=last_logits,
        hidden=last_hidden,
        shared_kv_states={**final.shared_kv_states, **drafter_kv},
        cache_offset=final.cache_offset,
        attention_phase=final.attention_phase,
        cache_counters=dict(final.cache_counters),
    )
    final = output = None
    mx.clear_cache()
    return result


def gemma4_prompt_scoring_logit_chunks(
    runtime: Gemma4AssistantRuntime,
    prompt_ids: list[int],
    *,
    chunk_size: int,
    abort_check: Any | None = None,
):
    """Yield ``(start, end, logits)`` per prompt chunk for prompt scoring.

    Use generation's prefill spans on one fresh cache. Attention scratch
    follows the prefill width, and the head runs on at most ``chunk_size``
    hidden rows at a time. Scoring never needs the assistant's shared KV.
    """

    from mtplx.generation import _check_postcommit_abort

    _ensure_thread_streams()
    mx = _require_mlx_core()
    cache = runtime.make_cache()
    spans = gemma4_prefill_spans(
        len(prompt_ids), gemma4_prefill_chunk_tokens(len(prompt_ids))
    )
    with _gemma4_committed_updates(cache):
        for span_start, span_end in spans:
            _check_postcommit_abort(abort_check)
            output = runtime.forward_target(
                mx.array([prompt_ids[span_start:span_end]], dtype=mx.int32),
                cache=cache,
                phase="prefill",
                compute_logits=False,
            )
            hidden = output.hidden
            del output
            mx.eval(hidden, *_gemma4_cache_arrays(cache))
            for start in range(span_start, span_end, chunk_size):
                _check_postcommit_abort(abort_check)
                end = min(span_end, start + chunk_size)
                logits = runtime.target.logits_from_hidden(
                    hidden[:, start - span_start : end - span_start, :]
                )
                yield start, end, logits
                del logits
            del hidden
            mx.clear_cache()


def _clone_gemma4_prompt_cache(
    runtime: Gemma4AssistantRuntime,
    cache: list[Any],
) -> list[Any]:
    """Retain the pre-decode cache before sliding layers evict its history."""

    from mtplx.cache_state import restore_cache, snapshot_cache_lazy_hybrid

    clone = runtime.make_cache()
    restore_cache(
        clone,
        snapshot_cache_lazy_hybrid(cache),
        clone_states=False,
    )
    return clone


def _restore_or_prefill_gemma4_prompt(
    runtime: Gemma4AssistantRuntime,
    prompt_ids: list[int],
    *,
    session_bank: Any | None = None,
    session_restore_mode: str = "clone",
    session_template_hash: str | None = None,
    session_draft_head_identity: str | None = None,
    session_policy_fingerprint: str | None = None,
    require_shared_kv: bool,
    abort_check: Any | None = None,
    vision_splice: Any | None = None,
) -> Gemma4PromptState:
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty for Gemma 4 generation")
    from mtplx.generation import _check_postcommit_abort

    bank_match_ids: list[int] = list(prompt_ids)
    if vision_splice is not None:
        from mtplx.vision.splice import (
            image_safe_restore_len,
            vision_bank_key_ids,
        )

        keyed = vision_bank_key_ids(prompt_ids, vision_splice)
        if keyed is None:
            session_bank = None
        else:
            bank_match_ids = keyed

    def _advance_vision_cursor(prefix_len: int) -> None:
        if vision_splice is None:
            return
        pad_id = int(vision_splice.image_pad_token_id)
        vision_splice.cursor = sum(
            1 for tok in prompt_ids[: max(0, int(prefix_len))] if int(tok) == pad_id
        )

    def forward(tokens: list[int], cache: Any, *, prefix_len: int = 0) -> tuple[Gemma4TargetOutput, float]:
        # The request's abort site (the per-chunk memory check, the
        # sustained-pressure abort, a client disconnect): asked before the
        # prefill allocates, between its chunks, and before decode starts.
        _check_postcommit_abort(abort_check)
        _advance_vision_cursor(prefix_len)
        result = _gemma4_prefill_prompt(
            runtime,
            tokens,
            cache=cache,
            phase="prefill",
            abort_check=abort_check,
            vision_splice=vision_splice,
        )
        _check_postcommit_abort(abort_check)
        return result

    _check_postcommit_abort(abort_check)

    def cold_prefill(reason: str | None = None) -> Gemma4PromptState:
        cache = runtime.make_cache()
        output, elapsed = forward(list(prompt_ids), cache, prefix_len=0)
        return Gemma4PromptState(
            cache=cache,
            logits=output.logits[:, -1, :],
            hidden=output.hidden[:, -1:, :],
            shared_kv_states=output.shared_kv_states,
            kv_offset=int(output.cache_offset),
            prompt_eval_time_s=float(elapsed),
            cached_tokens=0,
            suffix_tokens=len(prompt_ids),
            cache_hit=False,
            cache_miss_reason=reason
            or getattr(session_bank, "last_miss_reason", None),
            restore_mode="cold",
        )

    if session_bank is None:
        return cold_prefill("vision_no_bank_key" if vision_splice is not None else None)

    started = time.perf_counter()
    restored = session_bank.restore(
        runtime,
        bank_match_ids,
        mode=session_restore_mode,
        hidden_variant="gemma4_pre_norm",
        template_hash=session_template_hash,
        mtp_history_policy=GEMMA4_SESSION_STATE_POLICY,
        draft_head_identity=session_draft_head_identity,
        policy_fingerprint=session_policy_fingerprint,
    )
    if restored is None:
        # The prompt diverges from every banked prefix (a rewritten volatile
        # suffix, a re-rendered turn). Restore the longest compatible common
        # prefix and prefill only the divergent tail, the way the Qwen path
        # does in generation._restore_near_prefix: the bank lands the KV one
        # slot short of the restore point (the seed-forward slot), that seed
        # token leads the tail forward, so the forward always carries at
        # least two tokens and takes the sliding-window cache's concat path.
        candidates = getattr(session_bank, "near_prefix_candidates", None)
        restore_prefix = getattr(session_bank, "restore_entry_prefix_cache", None)
        if callable(candidates) and callable(restore_prefix):
            from mtplx.session_bank import _restore_identity_compatible

            # Taken off the list as each one is tried, so a refused candidate
            # (the SSD tier decodes its row before this lane sees it) is not
            # held through a later candidate's tail forward or the cold
            # prefill below; the untried rest go before that forward too.
            pending = list(
                candidates(
                    bank_match_ids,
                    model_path=str(runtime.model_path),
                    mtp_enabled=bool(runtime.mtp_enabled),
                    hidden_variant="gemma4_pre_norm",
                    template_hash=session_template_hash,
                    mtp_history_policy=GEMMA4_SESSION_STATE_POLICY,
                    draft_head_identity=session_draft_head_identity,
                    policy_fingerprint=session_policy_fingerprint,
                )
            )
            while pending:
                entry, matched = pending.pop(0)
                matched = int(matched)
                if vision_splice is not None:
                    matched = image_safe_restore_len(
                        bank_match_ids, matched, reforwards_last_token=True
                    )
                if (
                    matched < 2
                    or matched >= int(getattr(entry, "prefix_len", 0) or 0)
                    or matched >= len(prompt_ids)
                    or not _restore_identity_compatible(
                        entry,
                        model_path=str(runtime.model_path),
                        mtp_enabled=bool(runtime.mtp_enabled),
                        hidden_variant="gemma4_pre_norm",
                        template_hash=session_template_hash,
                        mtp_history_policy=GEMMA4_SESSION_STATE_POLICY,
                        draft_head_identity=session_draft_head_identity,
                        policy_fingerprint=session_policy_fingerprint,
                    )
                ):
                    continue
                prefix_restore = restore_prefix(
                    runtime,
                    entry,
                    matched,
                    mode=session_restore_mode,
                )
                if prefix_restore is None:
                    continue
                boundary_hidden = None
                if len(prefix_restore) == 5:
                    cache, _history, storage_mode, restore_point, boundary_hidden = (
                        prefix_restore
                    )
                elif len(prefix_restore) == 4:
                    cache, _history, storage_mode, restore_point = prefix_restore
                else:
                    cache, _history, storage_mode = prefix_restore
                    restore_point = matched
                restore_point = int(restore_point)
                if boundary_hidden is not None or restore_point != matched:
                    # Boundary-true restores exist for recurrent entries.
                    # Gemma 4 caches are all trimmable attention KV; a bank
                    # that lands anywhere but the requested prefix is not
                    # speaking this contract. Fail closed to the next one,
                    # without this one's cache: these locals would otherwise
                    # hold it through the cold prefill below.
                    prefix_restore = cache = _history = boundary_hidden = None
                    continue
                seed = restore_point - 1
                pending.clear()
                # A candidate the SSD tier decoded is this request's own copy,
                # already cloned into ``cache``; a RAM entry stays with the
                # bank, which keeps its hits.
                banked = (
                    None
                    if getattr(entry, "cache_source", "ram") == "ssd"
                    else entry
                )
                entry = None
                output, _suffix_elapsed = forward(list(prompt_ids[seed:]), cache, prefix_len=seed)
                if banked is not None:
                    banked.hits += 1
                    banked.last_access_s = time.time()
                return Gemma4PromptState(
                    cache=cache,
                    logits=output.logits[:, -1, :],
                    hidden=output.hidden[:, -1:, :],
                    shared_kv_states=output.shared_kv_states,
                    kv_offset=int(output.cache_offset),
                    prompt_eval_time_s=time.perf_counter() - started,
                    cached_tokens=seed,
                    suffix_tokens=len(prompt_ids) - seed,
                    cache_hit=True,
                    cache_miss_reason=None,
                    restore_mode=f"block_prefix_{storage_mode}",
                )
            entry = None
        return cold_prefill(getattr(session_bank, "last_miss_reason", None))

    suffix = list(prompt_ids[restored.entry.prefix_len :])
    if suffix:
        output, suffix_elapsed = forward(
            suffix,
            restored.cache,
            prefix_len=int(restored.entry.prefix_len),
        )
        return Gemma4PromptState(
            cache=restored.cache,
            logits=output.logits[:, -1, :],
            hidden=output.hidden[:, -1:, :],
            shared_kv_states=output.shared_kv_states,
            kv_offset=int(output.cache_offset),
            prompt_eval_time_s=time.perf_counter() - started,
            cached_tokens=int(restored.entry.prefix_len),
            suffix_tokens=len(suffix),
            cache_hit=True,
            cache_miss_reason=None,
            restore_mode=str(restored.restore_mode or session_restore_mode),
        )

    extra_state = restored.extra_state if isinstance(restored.extra_state, dict) else {}
    shared_kv_states = extra_state.get("gemma4_shared_kv_states")
    if require_shared_kv and (not isinstance(shared_kv_states, dict) or not shared_kv_states):
        return cold_prefill("gemma4_shared_kv_missing")
    if not isinstance(shared_kv_states, dict):
        shared_kv_states = {}
    kv_offset = extra_state.get("gemma4_kv_offset")
    if kv_offset is None:
        kv_offset = runtime.target.cache_offset(restored.cache)
    return Gemma4PromptState(
        cache=restored.cache,
        logits=restored.logits,
        hidden=restored.hidden,
        shared_kv_states=dict(shared_kv_states),
        kv_offset=int(kv_offset),
        prompt_eval_time_s=time.perf_counter() - started,
        cached_tokens=int(restored.entry.prefix_len),
        suffix_tokens=0,
        cache_hit=True,
        cache_miss_reason=None,
        restore_mode=str(restored.restore_mode or session_restore_mode),
    )


def generate_gemma4_ar(
    runtime: Gemma4AssistantRuntime,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    sampler: SamplerConfig,
    seed: int = 0,
    stop_token_ids: set[int] | None = None,
    token_callback: Any | None = None,
    trace_label: str | None = None,
    trace_metadata: dict[str, Any] | None = None,
    prefill_callback: Any | None = None,
    repetition_stop: bool = False,
    session_bank: Any | None = None,
    session_restore_mode: str = "clone",
    session_template_hash: str | None = None,
    session_draft_head_identity: str | None = None,
    session_policy_fingerprint: str | None = None,
    capture_final_state: bool = False,
    first_token_logprobs_top_k: int | None = None,
    abort_check: Any | None = None,
    vision_splice: Any | None = None,
    mongrel_kv: Any | None = None,
):
    """Generate with the Gemma target only, using the local target adapter."""

    _ensure_thread_streams()
    mx = _require_mlx_core()
    from mtplx.generation import (
        GenerationFinalState,
        GenerationOutput,
        GenerationStats,
        _generation_rate_fields,
        _long_cycle_stop,
        _repetition_stop_config,
        _sample_from_logits,
        _trim_repeated_suffix,
        first_token_logprobs,
    )

    del trace_label, trace_metadata
    rng = np.random.default_rng(int(seed))
    try:
        mx.random.seed(int(seed))
    except Exception:
        pass
    stop_ids = set(stop_token_ids) if stop_token_ids is not None else _stop_token_ids(runtime.tokenizer)
    started_all = time.perf_counter()
    prefill_started_s = time.perf_counter()
    if prefill_callback is not None:
        try:
            prefill_callback(
                {
                    "phase": "started",
                    "tokens_done": 0,
                    "tokens_total": int(len(prompt_ids)),
                    "cached_tokens": 0,
                    "new_prefill_tokens": int(len(prompt_ids)),
                    "elapsed_s": 0.0,
                    "started_s": prefill_started_s,
                }
            )
        except Exception:
            pass
    if mongrel_kv is not None:
        from mtplx.mongrelkv import hydrate_mtplx_prompt_cache

        session_bank = None
        capture_final_state = False
        mk_started = time.perf_counter()
        mk_cache = runtime.make_cache()

        def _gemma4_prefix_prefill(prefix: list[int], cache_list: list[Any]) -> None:
            _gemma4_prefill_prompt(
                runtime,
                prefix,
                cache=cache_list,
                phase="prefill",
                abort_check=abort_check,
            )

        target_model = getattr(
            getattr(runtime, "target", None), "language_model", None
        ) or getattr(runtime, "model", None)
        mk_cache, continuation, _hydration = hydrate_mtplx_prompt_cache(
            target_model,
            prompt_ids,
            mongrel_kv,
            prebuilt_cache=mk_cache,
            prefix_prefill_fn=_gemma4_prefix_prefill,
        )
        output, _suffix_elapsed = _gemma4_prefill_prompt(
            runtime,
            continuation,
            cache=mk_cache,
            phase="prefill",
            abort_check=abort_check,
        )
        prompt_state = Gemma4PromptState(
            cache=mk_cache,
            logits=output.logits[:, -1, :],
            hidden=output.hidden[:, -1:, :],
            shared_kv_states=output.shared_kv_states,
            kv_offset=int(output.cache_offset),
            prompt_eval_time_s=float(time.perf_counter() - mk_started),
            cached_tokens=0,
            suffix_tokens=len(prompt_ids),
            cache_hit=False,
            cache_miss_reason=None,
            restore_mode="mongrel_kv",
        )
    else:
        prompt_state = _restore_or_prefill_gemma4_prompt(
            runtime,
            prompt_ids,
            session_bank=session_bank,
            session_restore_mode=session_restore_mode,
            session_template_hash=session_template_hash,
            session_draft_head_identity=session_draft_head_identity,
            session_policy_fingerprint=session_policy_fingerprint,
            require_shared_kv=False,
            abort_check=abort_check,
            vision_splice=vision_splice,
        )
    if prefill_callback is not None:
        try:
            elapsed = max(0.0, time.perf_counter() - prefill_started_s)
            new_tokens = int(prompt_state.suffix_tokens)
            tok_s = (new_tokens / elapsed) if elapsed > 0.0 and new_tokens else None
            prefill_callback(
                {
                    "phase": "completed",
                    "tokens_total": int(len(prompt_ids)),
                    "tokens_done": int(len(prompt_ids)),
                    "cached_tokens": int(prompt_state.cached_tokens),
                    "new_prefill_tokens": new_tokens,
                    "elapsed_s": elapsed,
                    "prompt_eval_time_s": float(prompt_state.prompt_eval_time_s),
                    "prefill_tok_s": tok_s,
                    "prefill_compute_tok_s": tok_s,
                    "prefill_wall_tok_s": tok_s,
                    "cache_hit": bool(prompt_state.cache_hit),
                    "cache_miss_reason": prompt_state.cache_miss_reason,
                }
            )
        except Exception:
            pass
    cache = prompt_state.cache
    prompt_boundary_cache = (
        _clone_gemma4_prompt_cache(runtime, cache) if capture_final_state else None
    )
    prompt_boundary_extra_state = _gemma4_session_extra_state(
        shared_kv_states=prompt_state.shared_kv_states,
        kv_offset=int(prompt_state.kv_offset),
    )
    logits = prompt_state.logits
    hidden = prompt_state.hidden
    shared_kv_states = prompt_state.shared_kv_states
    kv_offset = int(prompt_state.kv_offset)
    tokens: list[int] = []
    target_decode_time = 0.0
    verify_calls = 0
    events: list[dict[str, Any]] = []
    pending_token_needs_commit = False
    repetition_config = _repetition_stop_config(bool(repetition_stop))
    repetition_long_cycle = _long_cycle_stop(repetition_config)
    repetition_result = None
    wire = _Gemma4RepetitionAwareWire(
        tokens,
        config=repetition_config,
        stop_ids=stop_ids,
        token_callback=token_callback,
    )

    first_logprobs = None
    draw = _whole_law(sampler, prompt_ids, tokens, rng)
    for step in range(int(max_tokens)):
        token = int(draw(logits)[1] if draw is not None else _sample_from_logits(logits[0], sampler, rng)[0])
        if first_token_logprobs_top_k is not None and not tokens:
            first_logprobs = first_token_logprobs(
                logits[0], token_id=token, top_k=first_token_logprobs_top_k
            )
        tokens.append(token)
        pending_token_needs_commit = True
        events.append({"step": int(step), "token": token})
        wire.emit()
        repetition_result = _trim_repeated_suffix(
            tokens, repetition_config, repetition_long_cycle
        )
        if repetition_result is not None:
            events.append(
                {
                    "step": int(step),
                    "repetition_stop": {
                        "reason": repetition_result.reason,
                        "block_tokens": repetition_result.block_tokens,
                        "repeats": repetition_result.repeats,
                        "trimmed_tokens": repetition_result.repeated_tokens,
                    },
                }
            )
            break
        if step + 1 >= int(max_tokens) or token in stop_ids:
            break

        target_started = time.perf_counter()
        output = runtime.forward_target(
            mx.array([[token]], dtype=mx.int32),
            cache=cache,
            phase="ar_decode",
        )
        mx.eval(output.logits, output.hidden)
        target_decode_time += time.perf_counter() - target_started
        verify_calls += 1
        logits = output.logits[:, -1, :]
        hidden = output.hidden[:, -1:, :]
        shared_kv_states = output.shared_kv_states
        kv_offset = int(output.cache_offset)
        pending_token_needs_commit = False

    wire.flush()
    final_state = None
    finish_reason = "stop" if any(token in stop_ids for token in tokens) else "length"
    if capture_final_state and pending_token_needs_commit and tokens:
        commit_started = time.perf_counter()
        output = runtime.forward_target(
            mx.array([[int(tokens[-1])]], dtype=mx.int32),
            cache=cache,
            phase="postcommit",
        )
        mx.eval(output.logits, output.hidden)
        target_decode_time += time.perf_counter() - commit_started
        verify_calls += 1
        logits = output.logits[:, -1, :]
        hidden = output.hidden[:, -1:, :]
        shared_kv_states = output.shared_kv_states
        kv_offset = int(output.cache_offset)
        pending_token_needs_commit = False

    elapsed = time.perf_counter() - started_all
    extra_state = _gemma4_session_extra_state(
        shared_kv_states=shared_kv_states,
        kv_offset=kv_offset,
    )
    if capture_final_state:
        final_state = GenerationFinalState(
            final_trunk_cache=cache,
            final_logits=logits,
            final_hidden=hidden,
            final_committed_mtp_cache=None,
            generated_token_ids=tuple(int(token) for token in tokens),
            safe_to_commit=not pending_token_needs_commit,
            finish_reason=finish_reason,
            extra_state=extra_state,
            prompt_boundary_cache=prompt_boundary_cache,
            prompt_boundary_logits=prompt_state.logits,
            prompt_boundary_hidden=prompt_state.hidden,
            prompt_boundary_extra_state=prompt_boundary_extra_state,
        )
    stats = GenerationStats(
        mode="ar",
        generated_tokens=len(tokens),
        elapsed_s=elapsed,
        **_generation_rate_fields(
            generated_tokens=len(tokens),
            elapsed_s=elapsed,
            prompt_eval_time_s=prompt_state.prompt_eval_time_s,
        ),
        runtime_mtp_enabled=False,
        prompt_eval_time_s=prompt_state.prompt_eval_time_s,
        cached_tokens=int(prompt_state.cached_tokens),
        new_prefill_tokens=int(prompt_state.suffix_tokens),
        session_cache_hit=bool(prompt_state.cache_hit),
        cache_miss_reason=prompt_state.cache_miss_reason,
        session_restore_mode=prompt_state.restore_mode,
        target_forward_time_s=prompt_state.prompt_eval_time_s + target_decode_time,
        verify_time_s=target_decode_time,
        verify_forward_time_s=target_decode_time,
        verify_eval_time_s=target_decode_time,
        verify_joint_eval_time_s=target_decode_time,
        verify_calls=verify_calls,
        peak_memory_bytes=int(mx.get_peak_memory()),
        repetition_stop_triggered=repetition_result is not None,
        repetition_stop_reason=(
            repetition_result.reason if repetition_result is not None else None
        ),
        repetition_stop_block_tokens=(
            0 if repetition_result is None else repetition_result.block_tokens
        ),
        repetition_stop_repeats=(
            0 if repetition_result is None else repetition_result.repeats
        ),
        repetition_stop_trimmed_tokens=(
            0 if repetition_result is None else repetition_result.repeated_tokens
        ),
        repetition_stop_raw_tokens=(
            0 if repetition_result is None else len(tokens) + repetition_result.repeated_tokens
        ),
        events=events,
        owned_attn_kv=runtime.telemetry.to_dict(),
    )
    return GenerationOutput(
        tokens=tokens,
        text=_decode_tokens(runtime.tokenizer, _strip_terminal_stop(tokens, stop_ids)),
        stats=stats,
        final_state=final_state,
        first_token_logprobs=first_logprobs,
    )


def generate_gemma4_assistant(
    runtime: Gemma4AssistantRuntime,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    sampler: SamplerConfig,
    draft_sampler: SamplerConfig | None = None,
    speculative_depth: int = DEFAULT_DRAFT_BLOCK_SIZE,
    adaptive_draft: bool = False,
    seed: int = 0,
    stop_token_ids: set[int] | None = None,
    token_callback: Any | None = None,
    session_bank: Any | None = None,
    session_restore_mode: str = "clone",
    session_template_hash: str | None = None,
    session_draft_head_identity: str | None = None,
    session_policy_fingerprint: str | None = None,
    capture_final_state: bool = False,
    trace_label: str | None = None,
    trace_metadata: dict[str, Any] | None = None,
    prefill_callback: Any | None = None,
    repetition_stop: bool = False,
    requested_speculative_depth: int | None = None,
    first_token_logprobs_top_k: int | None = None,
    abort_check: Any | None = None,
    vision_splice: Any | None = None,
    seed_explicit: bool = True,
):
    """Generate with the external Gemma assistant using target-prefix exactness."""

    _ensure_thread_streams()
    mx = _require_mlx_core()
    from mtplx import copied_rounds, copied_text, nax_detect
    from mtplx.generation import (
        GenerationFinalState,
        GenerationOutput,
        GenerationStats,
        _generation_rate_fields,
        _long_cycle_stop,
        _repetition_stop_config,
        _sample_from_logits,
        _trim_repeated_suffix,
        first_token_logprobs,
    )

    del trace_label, trace_metadata
    rng = np.random.default_rng(int(seed))
    try:
        mx.random.seed(int(seed))
    except Exception:
        pass
    stop_ids = set(stop_token_ids) if stop_token_ids is not None else _stop_token_ids(runtime.tokenizer)
    initial_block_size = max(2, int(speculative_depth or runtime.config.draft_block_size))
    min_block_size = int(GEMMA4_ASSISTANT_DESCRIPTOR.draft_semantics.minimum)
    max_block_size = int(GEMMA4_ASSISTANT_DESCRIPTOR.draft_semantics.maximum)
    block_size = max(min_block_size, min(max_block_size, initial_block_size))
    current_block_size = int(block_size)
    proposal_sampler = draft_sampler or sampler
    started_all = time.perf_counter()
    prefill_started_s = time.perf_counter()
    if prefill_callback is not None:
        try:
            prefill_callback(
                {
                    "phase": "started",
                    "tokens_done": 0,
                    "tokens_total": int(len(prompt_ids)),
                    "cached_tokens": 0,
                    "new_prefill_tokens": int(len(prompt_ids)),
                    "elapsed_s": 0.0,
                    "started_s": prefill_started_s,
                }
            )
        except Exception:
            pass
    prompt_state = _restore_or_prefill_gemma4_prompt(
        runtime,
        prompt_ids,
        session_bank=session_bank,
        session_restore_mode=session_restore_mode,
        session_template_hash=session_template_hash,
        session_draft_head_identity=session_draft_head_identity,
        session_policy_fingerprint=session_policy_fingerprint,
        require_shared_kv=True,
        abort_check=abort_check,
        vision_splice=vision_splice,
    )
    if prefill_callback is not None:
        try:
            elapsed = max(0.0, time.perf_counter() - prefill_started_s)
            new_tokens = int(prompt_state.suffix_tokens)
            tok_s = (new_tokens / elapsed) if elapsed > 0.0 and new_tokens else None
            prefill_callback(
                {
                    "phase": "completed",
                    "tokens_total": int(len(prompt_ids)),
                    "tokens_done": int(len(prompt_ids)),
                    "cached_tokens": int(prompt_state.cached_tokens),
                    "new_prefill_tokens": new_tokens,
                    "elapsed_s": elapsed,
                    "prompt_eval_time_s": float(prompt_state.prompt_eval_time_s),
                    "prefill_tok_s": tok_s,
                    "prefill_compute_tok_s": tok_s,
                    "prefill_wall_tok_s": tok_s,
                    "cache_hit": bool(prompt_state.cache_hit),
                    "cache_miss_reason": prompt_state.cache_miss_reason,
                }
            )
        except Exception:
            pass
    cache = prompt_state.cache
    prompt_boundary_cache = (
        _clone_gemma4_prompt_cache(runtime, cache) if capture_final_state else None
    )
    prompt_boundary_extra_state = _gemma4_session_extra_state(
        shared_kv_states=prompt_state.shared_kv_states,
        kv_offset=int(prompt_state.kv_offset),
    )

    tokens: list[int] = []
    stats_depth = max_block_size if adaptive_draft else block_size
    accepted_by_depth = [0 for _ in range(stats_depth - 1)]
    drafted_by_depth = [0 for _ in range(stats_depth - 1)]
    timing_totals = {
        "draft": 0.0,
        "verify": 0.0,
        "target_hidden": 0.0,
        "target_distribution": 0.0,
        "accept": 0.0,
        "rollback": 0.0,
        "next_hidden_eval": 0.0,
    }
    events: list[dict[str, Any]] = []
    accepted_drafts = 0
    drafted_tokens = 0
    correction_tokens = 0
    bonus_tokens = 0
    verify_calls = 0
    row_distribution_evals = 0
    target_distribution_certified_rows = 0
    target_distribution_fallback_rows = 0
    target_distribution_materialized_rows = 0
    target_distribution_materialized_windows = 0
    target_distribution_top_k = 0
    target_distribution_batch_size = 1
    target_distribution_modes: set[str] = set()
    target_distribution_window_sizes: set[int] = set()
    draft_block_sizes_used: list[int] = []
    interval_100: dict[int, dict[str, Any]] = {}

    draw = _whole_law(sampler, prompt_ids, tokens, rng)
    primary = draw(prompt_state.logits)[1] if draw is not None else _sample_from_logits(prompt_state.logits[0], sampler, rng)[0]
    first_logprobs = (
        first_token_logprobs(
            prompt_state.logits[0],
            token_id=int(primary),
            top_k=first_token_logprobs_top_k,
        )
        if first_token_logprobs_top_k is not None and int(max_tokens) > 0
        else None
    )
    hidden = prompt_state.hidden
    shared_kv_states = prompt_state.shared_kv_states
    kv_offset = int(prompt_state.kv_offset)
    pending_primary_needs_commit = False
    safe_to_commit = True
    repetition_config = _repetition_stop_config(bool(repetition_stop))
    repetition_long_cycle = _long_cycle_stop(repetition_config)
    repetition_result = None
    wire = _Gemma4RepetitionAwareWire(
        tokens,
        config=repetition_config,
        stop_ids=stop_ids,
        token_callback=token_callback,
    )

    # Text the answer repeats, from its chat or from itself, is checked in place of the assistant's drafts.
    copies = None
    if copied_text.enabled():
        greedy = float(getattr(sampler, "temperature", 0.0) or 0.0) <= 0.0
        copies = copied_rounds.rounds(
            runtime,
            prompt_ids,
            copied_rounds.ladder(
                "gemma", block_size, hidden=int(hidden.shape[-1]), tensor_units=nax_detect.nax_available(), greedy=greedy
            ),
            mode="greedy" if greedy else "",
            clock=None if seed_explicit or greedy else time.perf_counter,
        )

    decode_started = time.perf_counter()
    while len(tokens) < int(max_tokens):
        primary = int(primary)
        tokens.append(primary)
        pending_primary_needs_commit = True
        events.append({"step": len(tokens) - 1, "token": primary, "source": "target"})
        wire.emit()
        repetition_result = _trim_repeated_suffix(
            tokens, repetition_config, repetition_long_cycle
        )
        if repetition_result is not None:
            events.append(
                {
                    "step": len(tokens) - 1,
                    "repetition_stop": {
                        "reason": repetition_result.reason,
                        "block_tokens": repetition_result.block_tokens,
                        "repeats": repetition_result.repeats,
                        "trimmed_tokens": repetition_result.repeated_tokens,
                    },
                }
            )
            safe_to_commit = False
            break
        if len(tokens) >= int(max_tokens) or primary in stop_ids:
            break

        remaining = int(max_tokens) - len(tokens) + 1
        copied = copies.next(tokens, int(max_tokens) - len(tokens), verify_calls) if copies is not None else ()
        round_block_size = max(min_block_size, min(current_block_size, remaining)) if not copied else 1
        if not copied:
            draft_block_sizes_used.append(int(round_block_size))
        round_bucket = (max(0, len(tokens) - 1) // 100) * 100
        round_started = time.perf_counter()
        result = gemma4_exact_speculative_round(
            runtime,
            primary_token_id=primary,
            hidden=hidden,
            shared_kv_states=shared_kv_states,
            kv_offset=kv_offset,
            cache=cache,
            sampler=sampler,
            draft_sampler=proposal_sampler,
            rng=rng,
            draft_block_size=round_block_size,
            copied=copied,
            draw=draw,
        )
        verify_calls += 1
        drafted_tokens += round_block_size - 1
        for depth in range(round_block_size - 1):
            if depth < len(drafted_by_depth):
                drafted_by_depth[depth] += 1
        for key, value in (result.metadata.get("timing_s") or {}).items():
            if key in timing_totals:
                timing_totals[key] += float(value)
        target_mode = result.metadata.get("target_distribution_mode")
        if target_mode:
            target_distribution_modes.add(str(target_mode))
        row_distribution_evals += int(result.metadata.get("row_distribution_evals") or 0)
        distribution_metadata = result.metadata.get("target_distribution_metadata")
        if isinstance(distribution_metadata, dict):
            target_distribution_certified_rows += int(
                distribution_metadata.get("certified_rows") or 0
            )
            target_distribution_fallback_rows += int(
                distribution_metadata.get("fallback_rows") or 0
            )
            target_distribution_materialized_rows += int(
                distribution_metadata.get("materialized_rows") or 0
            )
            target_distribution_materialized_windows += int(
                distribution_metadata.get("materialized_windows") or 0
            )
            target_distribution_top_k = max(
                target_distribution_top_k,
                int(distribution_metadata.get("top_k") or 0),
            )
            target_distribution_batch_size = max(
                target_distribution_batch_size,
                int(distribution_metadata.get("batch_size") or 1),
            )
            try:
                target_distribution_window_sizes.add(
                    int(distribution_metadata.get("oracle_window_size"))
                )
            except (TypeError, ValueError):
                pass

        emitted_accepted = 0
        for depth, token in enumerate(result.accepted_token_ids):
            if len(tokens) >= int(max_tokens):
                break
            token = int(token)
            tokens.append(token)
            emitted_accepted += 1
            if not copied:
                accepted_drafts += 1
                if depth < len(accepted_by_depth):
                    accepted_by_depth[depth] += 1
            events.append({"step": len(tokens) - 1, "token": token, "source": "copied" if copied else "assistant"})
            wire.emit()
            repetition_result = _trim_repeated_suffix(
                tokens, repetition_config, repetition_long_cycle
            )
            if repetition_result is not None:
                events.append(
                    {
                        "step": len(tokens) - 1,
                        "repetition_stop": {
                            "reason": repetition_result.reason,
                            "block_tokens": repetition_result.block_tokens,
                            "repeats": repetition_result.repeats,
                            "trimmed_tokens": repetition_result.repeated_tokens,
                        },
                    }
                )
                safe_to_commit = False
                break
            if token in stop_ids:
                break
        if repetition_result is not None:
            break
        if emitted_accepted < len(result.accepted_token_ids):
            safe_to_commit = False
        if tokens and int(tokens[-1]) in stop_ids:
            break

        if result.corrected_token_id is not None:
            correction_tokens += 1
        if result.bonus_token_id is not None:
            bonus_tokens += 1
        bucket = interval_100.setdefault(
            int(round_bucket),
            {
                "start_token": int(round_bucket),
                "end_token": int(round_bucket + 99),
                "verify_calls": 0,
                "drafted": 0,
                "accepted": 0,
                "target_distribution_time_s": 0.0,
                "verify_time_s": 0.0,
                "round_time_s": 0.0,
                "cache_events": {},
            },
        )
        bucket["verify_calls"] = int(bucket["verify_calls"]) + 1
        bucket["drafted"] = int(bucket["drafted"]) + max(0, int(round_block_size) - 1)
        bucket["accepted"] = int(bucket["accepted"]) + (0 if copied else int(result.accepted_count))
        bucket["target_distribution_time_s"] = float(
            bucket["target_distribution_time_s"]
        ) + float((result.metadata.get("timing_s") or {}).get("target_distribution") or 0.0)
        bucket["verify_time_s"] = float(bucket["verify_time_s"]) + float(
            (result.metadata.get("timing_s") or {}).get("verify") or 0.0
        )
        bucket["round_time_s"] = float(bucket["round_time_s"]) + (
            time.perf_counter() - round_started
        )
        cache_events = bucket["cache_events"]
        if isinstance(cache_events, dict):
            for key, value in (result.metadata.get("cache_counters") or {}).items():
                try:
                    cache_events[str(key)] = int(cache_events.get(str(key), 0)) + int(value)
                except (TypeError, ValueError):
                    continue
        if result.next_primary_token_id is None:
            break
        if adaptive_draft and not copied:
            if result.corrected_token_id is None:
                current_block_size = min(max_block_size, int(current_block_size) + 2)
            else:
                current_block_size = max(min_block_size, int(current_block_size) - 1)
        primary = int(result.next_primary_token_id)
        hidden = result.next_hidden
        shared_kv_states = result.next_shared_kv_states
        kv_offset = int(result.next_kv_offset or 0)
        hidden_eval_started = time.perf_counter()
        mx.eval(hidden)
        timing_totals["next_hidden_eval"] += time.perf_counter() - hidden_eval_started
        pending_primary_needs_commit = False

    wire.flush()
    if copies is not None:
        copies.finish(tokens, verify_calls)
    final_state = None
    finish_reason = "stop" if any(token in stop_ids for token in tokens) else "length"
    if capture_final_state and pending_primary_needs_commit and tokens:
        commit_started = time.perf_counter()
        output = runtime.forward_target(
            mx.array([[int(tokens[-1])]], dtype=mx.int32),
            cache=cache,
            phase="postcommit",
        )
        mx.eval(output.logits, output.hidden)
        elapsed_commit = time.perf_counter() - commit_started
        timing_totals["verify"] += elapsed_commit
        verify_calls += 1
        hidden = output.hidden[:, -1:, :]
        shared_kv_states = output.shared_kv_states
        kv_offset = int(output.cache_offset)
        pending_primary_needs_commit = False

    decode_s = time.perf_counter() - decode_started
    elapsed = time.perf_counter() - started_all
    interval_rows = []
    for key in sorted(interval_100):
        row = dict(interval_100[key])
        drafted = int(row.get("drafted") or 0)
        row["acceptance"] = (
            float(int(row.get("accepted") or 0) / drafted) if drafted else 0.0
        )
        row["target_distribution_share"] = (
            float(row.get("target_distribution_time_s") or 0.0)
            / float(row.get("round_time_s") or 1.0)
        )
        interval_rows.append(row)
    mean_accept_probability_by_depth = [
        (accepted / drafted if drafted else None)
        for accepted, drafted in zip(accepted_by_depth, drafted_by_depth)
    ]
    stats = GenerationStats(
        mode="mtpk",
        generated_tokens=len(tokens),
        elapsed_s=elapsed,
        **_generation_rate_fields(
            generated_tokens=len(tokens),
            elapsed_s=elapsed,
            prompt_eval_time_s=prompt_state.prompt_eval_time_s,
        ),
        runtime_mtp_enabled=True,
        prompt_eval_time_s=prompt_state.prompt_eval_time_s,
        cached_tokens=int(prompt_state.cached_tokens),
        new_prefill_tokens=int(prompt_state.suffix_tokens),
        session_cache_hit=bool(prompt_state.cache_hit),
        cache_miss_reason=prompt_state.cache_miss_reason,
        session_restore_mode=prompt_state.restore_mode,
        target_forward_time_s=prompt_state.prompt_eval_time_s + float(timing_totals["verify"]),
        verify_time_s=float(timing_totals["verify"]),
        verify_forward_time_s=float(timing_totals["verify"]),
        verify_target_distribution_time_s=float(timing_totals["target_distribution"]),
        verify_hidden_eval_time_s=float(timing_totals["target_hidden"]),
        draft_time_s=float(timing_totals["draft"]),
        accept_time_s=float(timing_totals["accept"]),
        rollback_time_s=float(timing_totals["rollback"]),
        accepted_drafts=int(accepted_drafts),
        rejected_drafts=max(0, int(drafted_tokens) - int(accepted_drafts)),
        drafted_tokens=int(drafted_tokens),
        verify_calls=int(verify_calls),
        correction_tokens=int(correction_tokens),
        bonus_tokens=int(bonus_tokens),
        context_copy_active=copies is not None,
        **(copies.figures() if copies is not None else {}),
        speculative_depth=int(block_size - 1),
        requested_speculative_depth=int(
            requested_speculative_depth
            if requested_speculative_depth is not None
            else block_size
        ),
        accepted_by_depth=accepted_by_depth,
        drafted_by_depth=drafted_by_depth,
        mean_accept_probability_by_depth=mean_accept_probability_by_depth,
        peak_memory_bytes=int(mx.get_peak_memory()),
        repetition_stop_triggered=repetition_result is not None,
        repetition_stop_reason=(
            repetition_result.reason if repetition_result is not None else None
        ),
        repetition_stop_block_tokens=(
            0 if repetition_result is None else repetition_result.block_tokens
        ),
        repetition_stop_repeats=(
            0 if repetition_result is None else repetition_result.repeats
        ),
        repetition_stop_trimmed_tokens=(
            0 if repetition_result is None else repetition_result.repeated_tokens
        ),
        repetition_stop_raw_tokens=(
            0 if repetition_result is None else len(tokens) + repetition_result.repeated_tokens
        ),
        events=events,
        draft_core={
            "backend": BACKEND_NAME,
            "draft_block_size": int(block_size),
            "draft_schedule": "heuristic" if adaptive_draft else "constant",
            "draft_block_sizes_used": draft_block_sizes_used,
            "draft_block_size_final": int(current_block_size),
            "assistant_model_path": str(runtime.config.assistant_model_path),
            "decode_s": float(decode_s),
            "target_distribution_mode": (
                sorted(target_distribution_modes)[0]
                if len(target_distribution_modes) == 1
                else runtime.config.target_distribution_mode
            ),
            "target_distribution_window_size": (
                sorted(target_distribution_window_sizes)[0]
                if len(target_distribution_window_sizes) == 1
                else _gemma4_target_distribution_window_size()
            ),
            "row_distribution_evals": int(row_distribution_evals),
            "target_distribution_certified_rows": int(target_distribution_certified_rows),
            "target_distribution_fallback_rows": int(target_distribution_fallback_rows),
            "target_distribution_materialized_rows": int(
                target_distribution_materialized_rows
            ),
            "target_distribution_materialized_windows": int(
                target_distribution_materialized_windows
            ),
            "target_distribution_top_k": int(target_distribution_top_k),
            "target_distribution_batch_size": int(target_distribution_batch_size),
            "target_distribution_share": (
                float(timing_totals["target_distribution"]) / float(decode_s)
                if decode_s > 0
                else 0.0
            ),
            "interval_100": interval_rows,
            "compiled_distribution": dict(runtime.distribution_compile_stats),
            "next_hidden_eval_time_s": float(timing_totals["next_hidden_eval"]),
            "acceptance": (
                float(accepted_drafts / drafted_tokens) if drafted_tokens else 0.0
            ),
            "telemetry": runtime.telemetry.to_dict(),
            "qa_source": "gemma4_pair_runtime",
        },
        owned_attn_kv=runtime.telemetry.to_dict(),
    )
    if capture_final_state:
        final_logits = runtime.target.logits_from_hidden(hidden)[:, -1, :]
        mx.eval(final_logits)
        final_state = GenerationFinalState(
            final_trunk_cache=cache,
            final_logits=final_logits,
            final_hidden=hidden,
            final_committed_mtp_cache=None,
            generated_token_ids=tuple(int(token) for token in tokens),
            safe_to_commit=bool(safe_to_commit and not pending_primary_needs_commit),
            finish_reason=finish_reason,
            extra_state=_gemma4_session_extra_state(
                shared_kv_states=shared_kv_states,
                kv_offset=int(kv_offset),
            ),
            prompt_boundary_cache=prompt_boundary_cache,
            prompt_boundary_logits=prompt_state.logits,
            prompt_boundary_hidden=prompt_state.hidden,
            prompt_boundary_extra_state=prompt_boundary_extra_state,
            copied_index=copies.index() if copies is not None else None,
        )
    return GenerationOutput(
        tokens=tokens,
        text=_decode_tokens(runtime.tokenizer, _strip_terminal_stop(tokens, stop_ids)),
        stats=stats,
        final_state=final_state,
        first_token_logprobs=first_logprobs,
    )
