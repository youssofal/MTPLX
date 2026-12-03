"""Compatibility keys for AR batches, MTP verify cohorts, and V3 unified cohorts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..engine.contracts import (
    BANK_SCHEMA_VERSION,
    ComputeMode,
    ExecutionProfile,
    KvLayout,
    parse_compute_mode,
    parse_kv_layout,
)


@dataclass(frozen=True)
class ARBatchKey:
    model_id: str
    tokenizer_template_hash: str | None
    quant_policy: str | None
    cache_layout: str
    sampler_fingerprint: str
    stop_fingerprint: str

    @classmethod
    def from_request(
        cls,
        request: Any,
        *,
        model_id: str,
        tokenizer_template_hash: str | None,
        quant_policy: str | None = None,
        cache_layout: str = "dynamic_paged_kv",
    ) -> "ARBatchKey":
        return cls(
            model_id=str(model_id),
            tokenizer_template_hash=tokenizer_template_hash,
            quant_policy=quant_policy,
            cache_layout=cache_layout,
            sampler_fingerprint=_fingerprint(getattr(request, "sampler", None)),
            stop_fingerprint=_fingerprint(sorted(getattr(request, "stop_token_ids", []) or [])),
        )

    def as_batch_key(self) -> str:
        return "|".join(
            (
                "ar",
                self.model_id,
                str(self.tokenizer_template_hash or ""),
                str(self.quant_policy or ""),
                self.cache_layout,
                self.sampler_fingerprint,
                self.stop_fingerprint,
            )
        )


@dataclass(frozen=True)
class MTPBatchKey:
    model_id: str
    quant_policy: str | None
    speculative_depth: int
    verify_width: int
    mtp_hidden_variant: str
    mtp_history_policy: str
    cache_kind: str
    verify_core: str

    def as_batch_key(self) -> str:
        return "|".join(
            (
                "mtp",
                self.model_id,
                str(self.quant_policy or ""),
                str(self.speculative_depth),
                str(self.verify_width),
                self.mtp_hidden_variant,
                self.mtp_history_policy,
                self.cache_kind,
                self.verify_core,
            )
        )


@dataclass(frozen=True)
class V3CohortKey:
    """Strict compatibility key for V3 runtime-width continuous batching cohorts.

    Groups ONLY slots that share identical model weights/profile digest, bank
    schema, immutable compute mode (Lossless vs S-Mode Standard/Extreme), KV
    storage layout, and verification core. Runtime batch size ``B`` and per-slot
    verify width ``W_i`` are deliberately EXCLUDED so ragged runtime cohorts
    ``B = 1..16`` never fragment into fixed padding buckets.
    """

    model_id: str
    execution_profile_digest: str
    bank_schema_version: int = BANK_SCHEMA_VERSION
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    verify_core: str = "native_v3"
    draft_topology: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", str(self.model_id))
        object.__setattr__(
            self,
            "execution_profile_digest",
            str(self.execution_profile_digest),
        )
        object.__setattr__(self, "bank_schema_version", int(self.bank_schema_version))
        object.__setattr__(self, "compute_mode", parse_compute_mode(self.compute_mode))
        object.__setattr__(self, "kv_layout", parse_kv_layout(self.kv_layout))
        object.__setattr__(self, "verify_core", str(self.verify_core))
        object.__setattr__(self, "draft_topology", str(self.draft_topology))

    @classmethod
    def from_execution_profile(
        cls,
        profile: ExecutionProfile,
        *,
        model_id: str | None = None,
        verify_core: str = "native_v3",
    ) -> "V3CohortKey":
        return cls(
            model_id=str(model_id or profile.model_type),
            execution_profile_digest=profile.profile_digest,
            bank_schema_version=profile.schema_version,
            compute_mode=profile.compute_mode,
            kv_layout=profile.kv_layout,
            verify_core=verify_core,
            draft_topology=profile.draft_topology,
        )

    def as_batch_key(self) -> str:
        return "|".join(
            (
                "v3",
                self.model_id,
                self.execution_profile_digest,
                str(self.bank_schema_version),
                self.compute_mode.wire_name,
                self.kv_layout.wire_name,
                self.verify_core,
                self.draft_topology,
            )
        )


def _fingerprint(value: Any) -> str:
    if value is None:
        return "none"
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if hasattr(value, "__dict__") and not isinstance(value, dict):
        value = vars(value)
    return repr(value)
