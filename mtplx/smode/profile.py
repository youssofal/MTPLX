# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-In S-Mode Immutable Profile, Family-Aware Lever Matrix, and Zero-Leak Telemetry.

Design invariants:
  1. Strictly opt-in (default ``ComputeMode.LOSSLESS``). Importing this module
     never imports MLX, never compiles any Metal pipeline, and never allocates
     any GPU buffer.
  2. Immutable load-time ``SModeProfile`` (frozen dataclass) — compute mode is
     bound at model load and cannot mutate per-request on shared weights or KV.
  3. Family-aware asymmetric speed upside:
       - Dense & Full-KV models (4B, 9B, 27B, 35B-A3B, Inkling, Gemma 4):
         tiered rotated INT8 KV (Standard) or K5V4 KV (Extreme), prefill-only
         dynamic INT8 activation linear (W4A8/W8A8), and block-32 Dv-axis GDN
         recurrent state compression (when GDN layers exist).
       - QSA sparse-attention models (Flash-Next, Qwen4 Dense & MoE):
         INT8 rotated QSA pooled-key mirror & scorer (Standard/Extreme),
         tiered rotated INT8 KV (Standard, ~1.94x smaller KV storage) or K5V4
         KV (Extreme, ~2.90x smaller KV storage), prefill-only W4A8/W8A8,
         block-32 Dv-axis GDN state compression, plus opt-in relaxed
         speculative acceptance in Extreme (with mandatory measured KL receipt).
  4. Law 1 Vision Exemption: vision towers ALWAYS remain untouched BF16/FP16
     even in ``SMODE_EXTREME``.
  5. Zero-Leak Telemetry (P1-15): ``smode_pipelines_built()`` and
     ``smode_bytes_allocated()`` remain strictly 0 during any lossless run.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any, Mapping, Sequence

from mtplx.engine.contracts import (
    BANK_SCHEMA_VERSION,
    ChipTier,
    ComputeMode,
    ExecutionProfile,
    KvLayout,
    parse_compute_mode,
)

# ----------------------------------------------------------------- constants

SMODE_SCHEMA_VERSION: int = 1

MODEL_FAMILY_DENSE_FULL_KV: str = "dense_full_kv"
MODEL_FAMILY_QSA_SPARSE: str = "qsa_sparse"

VISION_PRECISION_BF16_UNTOUCHED: str = "bf16_untouched"
VISION_PRECISION_FP16_UNTOUCHED: str = "fp16_untouched"
ALLOWED_VISION_PRECISIONS: frozenset[str] = frozenset(
    {VISION_PRECISION_BF16_UNTOUCHED, VISION_PRECISION_FP16_UNTOUCHED}
)

KV_MODE_LOSSLESS: str = "lossless"
KV_MODE_ROT_INT8: str = "rot_int8"
KV_MODE_ROT_K5V4: str = "rot_k5v4"

QSA_INDEX_MODE_OFF: str = "off"
QSA_INDEX_MODE_ROT_INT8: str = "rot_int8"

_QSA_MODEL_TYPE_PREFIXES: tuple[str, ...] = (
    "qwen4",
    "qwen4_exp",
    "qwen4_moe",
    "qwen4_text",
    "qwen4_exp_text",
    "qwen4_moe_text",
    "flash_next",
    "qwen_flash_next",
    "qwen3_8_flash_next",
)

_GDN_MODEL_TYPE_PREFIXES: tuple[str, ...] = (
    "qwen3_5",
    "qwen3_6",
    "qwen3_8",
    "qwen4",
    "flash_next",
    "mimo",
    "bonsai",
)

# Chip-tier tiered KV crossover thresholds (tokens):
# Below this context length, quant_len == 0 and all KV stays lossless BF16/FP16
# so short turns never incur rotation/quantization overhead (P1-8).
KV_CROSSOVER_TOKENS_BY_CHIP: dict[ChipTier, int] = {
    ChipTier.UNKNOWN: 1024,
    ChipTier.M1_M2: 1024,
    ChipTier.M3_M4: 1024,
    ChipTier.M5_NAX: 2048,
}

DEFAULT_KV_TAIL_TOKENS: int = 256
DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN: int = 128
DEFAULT_RELAXED_SPEC_EXTREME_TAU: float = 0.05
DEFAULT_RELAXED_SPEC_KL_BUDGET: float = 0.02

_PKG_V3_KERNEL_DIR: Path = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
V3_KERNEL_DIR: Path = (
    _PKG_V3_KERNEL_DIR
    if (_PKG_V3_KERNEL_DIR / "mtplx_v3_common.h").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)


# ---------------------------------------------------------------- exceptions


class SModeDisabledError(RuntimeError):
    """Raised when an S-Mode operator or allocator is called under LOSSLESS mode."""


class PrefillW4A8RefusedError(RuntimeError):
    """Raised when prefill-only W4A8 is invoked during decode/verify or below width threshold."""


# ------------------------------------------------------- zero-leak telemetry


class _SModeTelemetryStore:
    """Thread-safe counter store proving zero S-Mode pipelines/allocs when OFF."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipelines_built: int = 0
        self._bytes_allocated: int = 0
        self._dispatches: int = 0
        self._refused_decode_w4a8: int = 0
        self._short_turn_bypass: int = 0
        self._pipelines_by_name: dict[str, int] = {}
        self._bytes_by_subsystem: dict[str, int] = {}

    def reset(self) -> None:
        with self._lock:
            self._pipelines_built = 0
            self._bytes_allocated = 0
            self._dispatches = 0
            self._refused_decode_w4a8 = 0
            self._short_turn_bypass = 0
            self._pipelines_by_name.clear()
            self._bytes_by_subsystem.clear()

    def record_pipeline(self, name: str) -> None:
        with self._lock:
            self._pipelines_built += 1
            self._pipelines_by_name[name] = self._pipelines_by_name.get(name, 0) + 1

    def record_allocation(self, subsystem: str, nbytes: int) -> None:
        amount = max(0, int(nbytes))
        if amount == 0:
            return
        with self._lock:
            self._bytes_allocated += amount
            self._bytes_by_subsystem[subsystem] = (
                self._bytes_by_subsystem.get(subsystem, 0) + amount
            )

    def record_dispatch(self, count: int = 1) -> None:
        with self._lock:
            self._dispatches += max(0, int(count))

    def record_refused_decode_w4a8(self) -> None:
        with self._lock:
            self._refused_decode_w4a8 += 1

    def record_short_turn_bypass(self) -> None:
        with self._lock:
            self._short_turn_bypass += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "smode_pipelines_built": self._pipelines_built,
                "smode_bytes_allocated": self._bytes_allocated,
                "smode_dispatches": self._dispatches,
                "smode_refused_decode_w4a8": self._refused_decode_w4a8,
                "smode_short_turn_bypass": self._short_turn_bypass,
                "smode_pipelines_by_name": dict(self._pipelines_by_name),
                "smode_bytes_by_subsystem": dict(self._bytes_by_subsystem),
            }

    @property
    def pipelines_built(self) -> int:
        with self._lock:
            return self._pipelines_built

    @property
    def bytes_allocated(self) -> int:
        with self._lock:
            return self._bytes_allocated


_TELEMETRY = _SModeTelemetryStore()


def smode_pipelines_built() -> int:
    """Return total S-Mode Metal compute pipelines built since last reset."""
    return _TELEMETRY.pipelines_built


def smode_bytes_allocated() -> int:
    """Return total S-Mode compressed/scratch GPU bytes allocated since last reset."""
    return _TELEMETRY.bytes_allocated


def smode_telemetry_snapshot() -> dict[str, Any]:
    """Return an immutable snapshot of all S-Mode telemetry counters."""
    return _TELEMETRY.snapshot()


def reset_smode_telemetry() -> None:
    """Reset S-Mode telemetry counters (primarily for isolation tests & compare arms)."""
    _TELEMETRY.reset()


def record_smode_pipeline(name: str) -> None:
    """Record one compiled S-Mode Metal pipeline."""
    _TELEMETRY.record_pipeline(name)


def record_smode_allocation(subsystem: str, nbytes: int) -> None:
    """Record S-Mode buffer bytes allocated by ``subsystem``."""
    _TELEMETRY.record_allocation(subsystem, nbytes)


def record_smode_dispatch(count: int = 1) -> None:
    """Record S-Mode GPU kernel dispatches."""
    _TELEMETRY.record_dispatch(count)


def record_smode_refused_decode_w4a8() -> None:
    """Record a decode/verify or short-prompt refusal of prefill-only W4A8."""
    _TELEMETRY.record_refused_decode_w4a8()


def record_smode_short_turn_bypass() -> None:
    """Record a short-turn bypass that kept KV lossless BF16/FP16."""
    _TELEMETRY.record_short_turn_bypass()


def assert_smode_zero_leak() -> None:
    """Assert P1-15 lossless isolation: 0 S-Mode pipelines and 0 S-Mode bytes."""
    snap = _TELEMETRY.snapshot()
    if snap["smode_pipelines_built"] != 0 or snap["smode_bytes_allocated"] != 0:
        raise AssertionError(
            "Lossless zero-leak invariant violated (P1-15): "
            f"smode_pipelines_built={snap['smode_pipelines_built']}, "
            f"smode_bytes_allocated={snap['smode_bytes_allocated']}, "
            f"details={snap}"
        )


# --------------------------------------------------------- chip detection


def detect_chip_tier_and_dual_die(
    architecture: str | None = None,
    macos_version: str | None = None,
) -> tuple[ChipTier, bool]:
    """Classify Apple Silicon chip tier and dual-die (Ultra) status.

    Pure parser when ``architecture`` is provided; lazily queries ``mtplx.nax_detect``
    only when ``architecture`` is None.
    """
    if architecture is None:
        try:
            from mtplx.nax_detect import (
                dual_die_gpu,
                gpu_architecture,
                nax_available,
            )

            arch = gpu_architecture()
            is_dual = dual_die_gpu()
            if nax_available():
                return ChipTier.M5_NAX, is_dual
            if arch:
                return _classify_architecture(arch), is_dual
            return ChipTier.UNKNOWN, is_dual
        except Exception:
            return ChipTier.UNKNOWN, False

    arch_low = str(architecture).strip().lower()
    is_dual = re.search(r"\d{2}d$", arch_low) is not None
    if macos_version is not None:
        try:
            from mtplx.nax_detect import nax_available_for_platform

            if nax_available_for_platform(macos_version, arch_low):
                return ChipTier.M5_NAX, is_dual
        except Exception:
            pass
    return _classify_architecture(arch_low), is_dual


def _classify_architecture(arch_low: str) -> ChipTier:
    m = re.search(r"(\d{2})([pgsd])$", arch_low)
    if not m:
        return ChipTier.UNKNOWN
    gen = int(m.group(1))
    suffix = m.group(2)
    if gen >= (18 if suffix == "p" else 17):
        return ChipTier.M5_NAX
    if gen >= 15:
        return ChipTier.M3_M4
    if gen >= 13:
        return ChipTier.M1_M2
    return ChipTier.UNKNOWN


def select_kv_num_splits(
    total_kv_len: int,
    num_kv_heads: int,
    total_q_rows: int,
    *,
    chip_tier: ChipTier = ChipTier.M5_NAX,
    is_dual_die: bool = False,
    tile_m: int = 16,
    min_tokens_per_split: int = 256,
    max_splits: int = 128,
) -> int:
    """Select lock-free Split-KV partition count for M1-M5 & M5 Ultra dual-die.

    Scales threadgroups to saturate 40-core Max (>= 160-256 TGs) and 80-core
    dual-die Ultra (>= 320-512 TGs, 1.2 TB/s UltraFusion) without cross-die atomics.
    """
    kv_len = max(0, int(total_kv_len))
    hkv = max(1, int(num_kv_heads))
    q_rows = max(1, int(total_q_rows))
    row_tiles = (q_rows + max(1, int(tile_m)) - 1) // max(1, int(tile_m))
    base_tgs = hkv * row_tiles

    if kv_len < min_tokens_per_split * 2:
        return 1

    if is_dual_die:
        target_tgs = 512 if kv_len >= 16384 else 256
    elif chip_tier == ChipTier.M5_NAX:
        target_tgs = 128
    elif chip_tier == ChipTier.M3_M4:
        target_tgs = 96
    else:
        target_tgs = 48

    if base_tgs >= target_tgs:
        return 1

    desired = (target_tgs + base_tgs - 1) // base_tgs
    max_by_len = max(1, kv_len // max(64, int(min_tokens_per_split)))
    splits = min(desired, max_by_len, max(1, int(max_splits)))
    return max(1, int(splits))


# -------------------------------------------------------- SModeProfile (C1)


def _infer_model_family(
    model_type: str,
    *,
    has_qsa: bool | None = None,
    indexer_n_heads: int = 0,
) -> str:
    if has_qsa is True or int(indexer_n_heads) > 0:
        return MODEL_FAMILY_QSA_SPARSE
    if has_qsa is False:
        return MODEL_FAMILY_DENSE_FULL_KV
    mt = str(model_type).strip().lower().replace("-", "_")
    if "flash_next" in mt:
        return MODEL_FAMILY_QSA_SPARSE
    for prefix in _QSA_MODEL_TYPE_PREFIXES:
        if mt == prefix or mt.startswith(prefix + "_"):
            return MODEL_FAMILY_QSA_SPARSE
    return MODEL_FAMILY_DENSE_FULL_KV


def _infer_has_gdn(
    model_type: str,
    *,
    num_recurrent_layers: int | None = None,
) -> bool:
    if num_recurrent_layers is not None:
        return int(num_recurrent_layers) > 0
    mt = str(model_type).strip().lower().replace("-", "_")
    if "flash_next" in mt:
        return True
    return any(mt == p or mt.startswith(p + "_") for p in _GDN_MODEL_TYPE_PREFIXES)


@dataclass(frozen=True)
class SModeProfile:
    """Immutable load-time S-Mode execution profile bound to a loaded model view.

    All fields are frozen at construction time; changing mode requires loading
    a new engine/profile instance (never per-request mutation on shared state).
    """

    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    model_family: str = MODEL_FAMILY_DENSE_FULL_KV
    model_type: str = "generic"
    chip_tier: ChipTier = ChipTier.UNKNOWN
    is_dual_die: bool = False
    kv_mode: str = KV_MODE_LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    kv_tail_tokens: int = DEFAULT_KV_TAIL_TOKENS
    kv_crossover_tokens: int = 2048
    kv_group_size: int = 32
    kv_log2_vscale_folding: bool = False
    qsa_index_mode: str = QSA_INDEX_MODE_OFF
    qsa_index_group_size: int = 32
    prefill_w4a8_enabled: bool = False
    prefill_w4a8_min_prompt_len: int = DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN
    moe_w4a8_enabled: bool = False
    small_batch_dense_w4a8_enabled: bool = False
    gdn_state_bits: int = 0
    gdn_state_axis: str = "dv"
    gdn_state_block_size: int = 32
    relaxed_spec_accept_enabled: bool = False
    relaxed_spec_accept_tau: float = 0.0
    relaxed_spec_kl_budget: float = 0.0
    relaxed_spec_kl_receipt_required: bool = False
    vision_precision: str = VISION_PRECISION_BF16_UNTOUCHED
    schema_version: int = SMODE_SCHEMA_VERSION
    bank_schema_version: int = BANK_SCHEMA_VERSION
    profile_digest: str = ""

    def __post_init__(self) -> None:
        mode = parse_compute_mode(self.compute_mode)
        object.__setattr__(self, "compute_mode", mode)

        # Law 1 HARD INVARIANT: Vision tower NEVER quantized or disabled even in S-Mode Extreme.
        if self.vision_precision not in ALLOWED_VISION_PRECISIONS:
            raise ValueError(
                f"Law 1 violation: vision_precision must stay untouched in "
                f"{sorted(ALLOWED_VISION_PRECISIONS)}, got {self.vision_precision!r}"
            )

        # GDN recurrent state quantization axis is strictly Dv (NEVER contiguous Dk).
        if self.gdn_state_axis != "dv":
            raise ValueError(
                f"GDN state quantization axis must be 'dv' (P1-9), got {self.gdn_state_axis!r}"
            )
        if self.gdn_state_bits not in (0, 4, 8):
            raise ValueError(
                f"gdn_state_bits must be 0, 4, or 8, got {self.gdn_state_bits}"
            )
        if self.gdn_state_block_size != 32:
            raise ValueError(
                f"gdn_state_block_size must be 32, got {self.gdn_state_block_size}"
            )
        if self.kv_mode not in (KV_MODE_LOSSLESS, KV_MODE_ROT_INT8, KV_MODE_ROT_K5V4):
            raise ValueError(f"Unsupported kv_mode: {self.kv_mode!r}")
        if self.qsa_index_mode not in (QSA_INDEX_MODE_OFF, QSA_INDEX_MODE_ROT_INT8):
            raise ValueError(f"Unsupported qsa_index_mode: {self.qsa_index_mode!r}")

        # Lossless invariant: zero lossy levers permitted when compute_mode == LOSSLESS.
        if mode == ComputeMode.LOSSLESS:
            if (
                self.kv_mode != KV_MODE_LOSSLESS
                or self.kv_log2_vscale_folding
                or self.qsa_index_mode != QSA_INDEX_MODE_OFF
                or self.prefill_w4a8_enabled
                or self.moe_w4a8_enabled
                or self.small_batch_dense_w4a8_enabled
                or self.gdn_state_bits != 0
                or self.relaxed_spec_accept_enabled
            ):
                raise ValueError(
                    "ComputeMode.LOSSLESS forbids enabling any S-Mode lossy lever"
                )

        if self.relaxed_spec_accept_enabled:
            if mode != ComputeMode.SMODE_EXTREME:
                raise ValueError(
                    "Relaxed speculative acceptance (T4) is permitted only in SMODE_EXTREME"
                )
            if not self.relaxed_spec_kl_receipt_required:
                raise ValueError(
                    "Relaxed speculative acceptance (T4) requires a measured KL receipt"
                )

        if not self.profile_digest:
            object.__setattr__(self, "profile_digest", self.compute_digest())

    @property
    def is_lossless(self) -> bool:
        return self.compute_mode == ComputeMode.LOSSLESS

    @property
    def is_smode(self) -> bool:
        return self.compute_mode != ComputeMode.LOSSLESS

    @property
    def is_extreme(self) -> bool:
        return self.compute_mode == ComputeMode.SMODE_EXTREME

    @property
    def active_levers(self) -> tuple[str, ...]:
        levers: list[str] = []
        if self.kv_mode != KV_MODE_LOSSLESS:
            levers.append(f"kv:{self.kv_mode}")
        if self.kv_log2_vscale_folding:
            levers.append("kv_log2_vscale_fold")
        if self.qsa_index_mode != QSA_INDEX_MODE_OFF:
            levers.append(f"qsa_index:{self.qsa_index_mode}")
        if self.prefill_w4a8_enabled:
            levers.append(f"prefill_w4a8:min_prompt={self.prefill_w4a8_min_prompt_len}")
        if self.moe_w4a8_enabled:
            levers.append("moe_w4a8")
        if self.small_batch_dense_w4a8_enabled:
            levers.append("small_batch_dense_w4a8")
        if self.gdn_state_bits > 0:
            levers.append(f"gdn_dv_int{self.gdn_state_bits}")
        if self.relaxed_spec_accept_enabled:
            levers.append(f"relaxed_spec:tau={self.relaxed_spec_accept_tau:.3f}")
        return tuple(levers)

    def require_enabled(self, operator_name: str) -> None:
        """Fail closed without building pipelines or allocating if mode is LOSSLESS."""
        if self.is_lossless:
            raise SModeDisabledError(
                f"Refusing to run S-Mode operator {operator_name!r} under ComputeMode.LOSSLESS"
            )

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "bank_schema_version": int(self.bank_schema_version),
            "compute_mode": self.compute_mode.wire_name,
            "model_family": self.model_family,
            "model_type": self.model_type,
            "chip_tier": self.chip_tier.wire_name,
            "is_dual_die": bool(self.is_dual_die),
            "kv_mode": self.kv_mode,
            "kv_layout": self.kv_layout.wire_name,
            "kv_tail_tokens": int(self.kv_tail_tokens),
            "kv_crossover_tokens": int(self.kv_crossover_tokens),
            "kv_group_size": int(self.kv_group_size),
            "kv_log2_vscale_folding": bool(self.kv_log2_vscale_folding),
            "qsa_index_mode": self.qsa_index_mode,
            "qsa_index_group_size": int(self.qsa_index_group_size),
            "prefill_w4a8_enabled": bool(self.prefill_w4a8_enabled),
            "prefill_w4a8_min_prompt_len": int(self.prefill_w4a8_min_prompt_len),
            "moe_w4a8_enabled": bool(self.moe_w4a8_enabled),
            "small_batch_dense_w4a8_enabled": bool(self.small_batch_dense_w4a8_enabled),
            "gdn_state_bits": int(self.gdn_state_bits),
            "gdn_state_axis": self.gdn_state_axis,
            "gdn_state_block_size": int(self.gdn_state_block_size),
            "relaxed_spec_accept_enabled": bool(self.relaxed_spec_accept_enabled),
            "relaxed_spec_accept_tau": float(self.relaxed_spec_accept_tau),
            "relaxed_spec_kl_budget": float(self.relaxed_spec_kl_budget),
            "relaxed_spec_kl_receipt_required": bool(self.relaxed_spec_kl_receipt_required),
            "vision_precision": self.vision_precision,
        }

    def compute_digest(self) -> str:
        raw = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def session_bank_key_suffix(self) -> str:
        """Deterministic bank/cache isolation suffix incorporating mode & digest."""
        return f"b{self.bank_schema_version}_{self.compute_mode.wire_name}_{self.profile_digest[:16]}"

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["active_levers"] = list(self.active_levers)
        out["profile_digest"] = self.profile_digest
        out["session_bank_key_suffix"] = self.session_bank_key_suffix()
        return out


def build_smode_profile(
    compute_mode: ComputeMode | str | int | None = ComputeMode.LOSSLESS,
    *,
    model_type: str = "qwen3_5",
    has_qsa: bool | None = None,
    indexer_n_heads: int = 0,
    num_recurrent_layers: int | None = None,
    chip_tier: ChipTier | None = None,
    is_dual_die: bool | None = None,
    vision_is_fp16_sibling: bool = False,
    kv_tail_tokens: int = DEFAULT_KV_TAIL_TOKENS,
    kv_crossover_tokens: int | None = None,
    prefill_w4a8_min_prompt_len: int = DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN,
    relaxed_spec_accept_tau: float | None = None,
) -> SModeProfile:
    """Build an immutable load-time ``SModeProfile`` via the family-aware lever matrix."""
    mode = parse_compute_mode(compute_mode)
    family = _infer_model_family(
        model_type, has_qsa=has_qsa, indexer_n_heads=indexer_n_heads
    )
    has_gdn = _infer_has_gdn(model_type, num_recurrent_layers=num_recurrent_layers)

    if chip_tier is None or is_dual_die is None:
        if mode == ComputeMode.LOSSLESS and "mlx.core" not in sys.modules:
            det_tier, det_dual = ChipTier.UNKNOWN, False
        else:
            det_tier, det_dual = detect_chip_tier_and_dual_die()
        resolved_tier = det_tier if chip_tier is None else chip_tier
        resolved_dual = det_dual if is_dual_die is None else bool(is_dual_die)
    else:
        resolved_tier = chip_tier
        resolved_dual = bool(is_dual_die)

    vision_prec = (
        VISION_PRECISION_FP16_UNTOUCHED
        if vision_is_fp16_sibling
        else VISION_PRECISION_BF16_UNTOUCHED
    )
    crossover = (
        int(kv_crossover_tokens)
        if kv_crossover_tokens is not None
        else KV_CROSSOVER_TOKENS_BY_CHIP.get(resolved_tier, 1024)
    )

    if mode == ComputeMode.LOSSLESS:
        return SModeProfile(
            compute_mode=ComputeMode.LOSSLESS,
            model_family=family,
            model_type=str(model_type),
            chip_tier=resolved_tier,
            is_dual_die=resolved_dual,
            kv_mode=KV_MODE_LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            kv_tail_tokens=int(kv_tail_tokens),
            kv_crossover_tokens=crossover,
            kv_group_size=32,
            kv_log2_vscale_folding=False,
            qsa_index_mode=QSA_INDEX_MODE_OFF,
            qsa_index_group_size=32,
            prefill_w4a8_enabled=False,
            prefill_w4a8_min_prompt_len=int(prefill_w4a8_min_prompt_len),
            moe_w4a8_enabled=False,
            small_batch_dense_w4a8_enabled=False,
            gdn_state_bits=0,
            gdn_state_axis="dv",
            gdn_state_block_size=32,
            relaxed_spec_accept_enabled=False,
            relaxed_spec_accept_tau=0.0,
            relaxed_spec_kl_budget=0.0,
            relaxed_spec_kl_receipt_required=False,
            vision_precision=vision_prec,
        )

    is_extreme = mode == ComputeMode.SMODE_EXTREME
    gdn_bits = (4 if is_extreme else 8) if has_gdn else 0
    tau = (
        float(relaxed_spec_accept_tau)
        if relaxed_spec_accept_tau is not None
        else (DEFAULT_RELAXED_SPEC_EXTREME_TAU if is_extreme else 0.0)
    )

    kv_mode = KV_MODE_ROT_K5V4 if is_extreme else KV_MODE_ROT_INT8
    kv_layout = KvLayout.TIERED_ROT_K5V4 if is_extreme else KvLayout.TIERED_ROT8

    if family == MODEL_FAMILY_QSA_SPARSE:
        # QSA models (Flash-Next, Qwen4 Dense & MoE): sparse attention cuts KV
        # reads to indexer_budget (2048) during decode, NOT KV storage across
        # long contexts (e.g. 262K-1M on Qwen4-27B). Under S-Mode, enable BOTH
        # INT8 rotated QSA pooled-key mirror & scorer AND compressed tiered
        # rotated KV storage (rot_int8 ~1.94x in Standard, rot_k5v4 ~2.90x in
        # Extreme) alongside prefill W4A8, Dv-axis GDN state compression, and
        # Extreme T4 relaxed speculative acceptance.
        return SModeProfile(
            compute_mode=mode,
            model_family=family,
            model_type=str(model_type),
            chip_tier=resolved_tier,
            is_dual_die=resolved_dual,
            kv_mode=kv_mode,
            kv_layout=kv_layout,
            kv_tail_tokens=int(kv_tail_tokens),
            kv_crossover_tokens=crossover,
            kv_group_size=32,
            kv_log2_vscale_folding=True,
            qsa_index_mode=QSA_INDEX_MODE_ROT_INT8,
            qsa_index_group_size=32,
            prefill_w4a8_enabled=True,
            prefill_w4a8_min_prompt_len=int(prefill_w4a8_min_prompt_len),
            moe_w4a8_enabled=True,
            small_batch_dense_w4a8_enabled=True,
            gdn_state_bits=gdn_bits,
            gdn_state_axis="dv",
            gdn_state_block_size=32,
            relaxed_spec_accept_enabled=is_extreme,
            relaxed_spec_accept_tau=tau if is_extreme else 0.0,
            relaxed_spec_kl_budget=DEFAULT_RELAXED_SPEC_KL_BUDGET if is_extreme else 0.0,
            relaxed_spec_kl_receipt_required=is_extreme,
            vision_precision=vision_prec,
        )

    # Dense & Full-KV models (4B, 9B, 27B, 35B-A3B, Inkling, Gemma 4):
    # Tiered rotated INT8 KV (Standard) or K5V4 KV (Extreme) + prefill W4A8 +
    # Dv-axis GDN state compression (+ Extreme T4 relaxed speculative acceptance).
    return SModeProfile(
        compute_mode=mode,
        model_family=family,
        model_type=str(model_type),
        chip_tier=resolved_tier,
        is_dual_die=resolved_dual,
        kv_mode=kv_mode,
        kv_layout=kv_layout,
        kv_tail_tokens=int(kv_tail_tokens),
        kv_crossover_tokens=crossover,
        kv_group_size=32,
        kv_log2_vscale_folding=True,
        qsa_index_mode=QSA_INDEX_MODE_OFF,
        qsa_index_group_size=32,
        prefill_w4a8_enabled=True,
        prefill_w4a8_min_prompt_len=int(prefill_w4a8_min_prompt_len),
        moe_w4a8_enabled=True,
        small_batch_dense_w4a8_enabled=True,
        gdn_state_bits=gdn_bits,
        gdn_state_axis="dv",
        gdn_state_block_size=32,
        relaxed_spec_accept_enabled=is_extreme,
        relaxed_spec_accept_tau=tau if is_extreme else 0.0,
        relaxed_spec_kl_budget=DEFAULT_RELAXED_SPEC_KL_BUDGET if is_extreme else 0.0,
        relaxed_spec_kl_receipt_required=is_extreme,
        vision_precision=vision_prec,
    )


def build_smode_profile_from_execution_profile(
    exec_profile: ExecutionProfile,
    *,
    chip_tier: ChipTier | None = None,
    is_dual_die: bool | None = None,
    vision_is_fp16_sibling: bool = False,
) -> SModeProfile:
    """Derive the matching ``SModeProfile`` from a frozen C1 ``ExecutionProfile``."""
    return build_smode_profile(
        exec_profile.compute_mode,
        model_type=exec_profile.model_type,
        has_qsa=exec_profile.indexer_n_heads > 0,
        indexer_n_heads=exec_profile.indexer_n_heads,
        num_recurrent_layers=exec_profile.num_recurrent_layers,
        chip_tier=chip_tier,
        is_dual_die=is_dual_die,
        vision_is_fp16_sibling=vision_is_fp16_sibling,
    )


# ------------------------------------ T4 Extreme relaxed speculative hook


@dataclass(frozen=True)
class RelaxedAcceptanceReceipt:
    """Measured quality & acceptance receipt for Extreme T4 relaxed acceptance."""

    enabled: bool
    tau: float
    exact_accept_prob: float
    relaxed_accept_prob: float
    expected_kl_divergence: float
    within_kl_budget: bool
    profile_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "tau": self.tau,
            "exact_accept_prob": self.exact_accept_prob,
            "relaxed_accept_prob": self.relaxed_accept_prob,
            "expected_kl_divergence": self.expected_kl_divergence,
            "within_kl_budget": self.within_kl_budget,
            "profile_digest": self.profile_digest,
        }


def evaluate_relaxed_speculative_acceptance(
    target_probs: Sequence[float],
    draft_probs: Sequence[float],
    profile: SModeProfile,
) -> tuple[list[float], RelaxedAcceptanceReceipt]:
    """Compute per-token speculative acceptance probabilities with measured KL receipt.

    Under LOSSLESS or SMODE_STANDARD (``relaxed_spec_accept_enabled == False``),
    returns exact lossless rejection probabilities ``min(1, p_i / q_i)`` with
    ``expected_kl_divergence == 0.0`` and zero S-Mode allocations.

    Under SMODE_EXTREME (T4 opt-in hook), relaxes acceptance to
    ``min(1, (p_i / q_i) + tau)`` when ``p_i > 0`` (never accepting zero-support
    tokens!) and computes the exact KL divergence ``KL(p || p_eff)`` between the
    target distribution ``p`` and the resulting induced distribution ``p_eff``.
    """
    p = [max(0.0, float(x)) for x in target_probs]
    q = [max(0.0, float(x)) for x in draft_probs]
    if len(p) != len(q) or len(p) == 0:
        raise ValueError("target_probs and draft_probs must be non-empty of equal length")
    p_sum = sum(p)
    q_sum = sum(q)
    if p_sum <= 0.0 or q_sum <= 0.0:
        raise ValueError("target_probs and draft_probs must have positive total mass")
    p = [x / p_sum for x in p]
    q = [x / q_sum for x in q]

    exact_a = [
        1.0 if qi == 0.0 else min(1.0, pi / qi)
        for pi, qi in zip(p, q)
    ]
    exact_expected = sum(qi * ai for qi, ai in zip(q, exact_a))

    if not profile.relaxed_spec_accept_enabled or profile.relaxed_spec_accept_tau <= 0.0:
        receipt = RelaxedAcceptanceReceipt(
            enabled=False,
            tau=0.0,
            exact_accept_prob=exact_expected,
            relaxed_accept_prob=exact_expected,
            expected_kl_divergence=0.0,
            within_kl_budget=True,
            profile_digest=profile.profile_digest,
        )
        return exact_a, receipt

    tau = float(profile.relaxed_spec_accept_tau)
    relaxed_a = [
        0.0 if pi == 0.0 else (1.0 if qi == 0.0 else min(1.0, (pi / qi) + tau))
        for pi, qi in zip(p, q)
    ]
    relaxed_expected = sum(qi * ai for qi, ai in zip(q, relaxed_a))

    # Effective induced output distribution:
    #   p_eff(x) = q(x) * a(x) + (1 - E_q[a]) * r(x)
    # where r(x) is the normalized residual max(p(x) - q(x) * a(x), 0) (fallback p(x)).
    resid = [max(0.0, pi - qi * ai) for pi, qi, ai in zip(p, q, relaxed_a)]
    resid_sum = sum(resid)
    reject_mass = max(0.0, 1.0 - relaxed_expected)
    if resid_sum > 1e-15:
        r_dist = [rv / resid_sum for rv in resid]
    else:
        r_dist = list(p)
    p_eff_raw = [qi * ai + reject_mass * ri for qi, ai, ri in zip(q, relaxed_a, r_dist)]
    eff_sum = sum(p_eff_raw)
    p_eff = [x / eff_sum for x in p_eff_raw]

    eps = 1e-15
    kl = sum(
        pi * math.log((pi + eps) / (pe + eps))
        for pi, pe in zip(p, p_eff)
        if pi > 0.0
    )
    kl = max(0.0, kl)

    receipt = RelaxedAcceptanceReceipt(
        enabled=True,
        tau=tau,
        exact_accept_prob=exact_expected,
        relaxed_accept_prob=relaxed_expected,
        expected_kl_divergence=kl,
        within_kl_budget=(
            profile.relaxed_spec_kl_budget <= 0.0 or kl <= profile.relaxed_spec_kl_budget
        ),
        profile_digest=profile.profile_digest,
    )
    return relaxed_a, receipt


# ----------------------------------------- verbatim v3 Metal shader loader


def _strip_cpp_comments(source: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def load_v3_common_header(*, force_simd: bool = False) -> str:
    """Read ``native/kernels/v3/mtplx_v3_common.h`` verbatim (optional SIMD override)."""
    common_path = V3_KERNEL_DIR / "mtplx_v3_common.h"
    text = common_path.read_text(encoding="utf-8")
    if force_simd:
        text = text.replace(
            "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)",
            "#if 0",
        )
    return text


def extract_v3_metal_kernel(
    shader_name: str,
    kernel_name: str,
    *,
    force_simd: bool = False,
) -> tuple[str, str]:
    """Extract ``(combined_header, kernel_body)`` verbatim from ``native/kernels/v3/``.

    Reads the exact `.metal` shader and `mtplx_v3_common.h` from disk without
    modifying them, returning a header suitable for ``mx.fast.metal_kernel``
    plus the exact balanced-brace body of ``kernel_name``.
    """
    shader_path = V3_KERNEL_DIR / shader_name
    if not shader_path.is_file():
        raise FileNotFoundError(f"Missing MTPLX v3 shader: {shader_path}")

    raw_src = shader_path.read_text(encoding="utf-8")
    clean_src = _strip_cpp_comments(raw_src)
    clean_src = clean_src.replace('#include "mtplx_v3_common.h"', "")

    first_kernel = re.search(r"\bkernel\s+void\s+", clean_src)
    if first_kernel is None:
        raise ValueError(f"No `kernel void` entry points found in {shader_name}")
    shader_header = clean_src[: first_kernel.start()]

    match = re.search(rf"\bkernel\s+void\s+{re.escape(kernel_name)}\s*\(", clean_src)
    if match is None:
        raise ValueError(f"Kernel {kernel_name!r} not found in {shader_name}")

    # Match balanced parentheses of the kernel parameter list.
    pdepth = 1
    pos = match.end()
    n = len(clean_src)
    while pos < n and pdepth > 0:
        ch = clean_src[pos]
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
        pos += 1
    if pdepth != 0:
        raise ValueError(f"Unbalanced parameter list in {shader_name}:{kernel_name}")

    brace_start = clean_src.find("{", pos)
    if brace_start < 0:
        raise ValueError(f"Missing body brace for {shader_name}:{kernel_name}")

    depth = 0
    for i in range(brace_start, n):
        ch = clean_src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                body = clean_src[brace_start + 1 : i]
                common_h = load_v3_common_header(force_simd=force_simd)
                return common_h + "\n" + shader_header, body

    raise ValueError(f"Unbalanced braces in {shader_name}:{kernel_name}")


def kl_divergence_from_logits(
    logits_ref: Sequence[float] | Any,
    logits_cand: Sequence[float] | Any,
) -> float:
    """Compute FP64 KL(P_ref || P_cand) in nats from unnormalized logits."""
    import numpy as np

    r = np.asarray(logits_ref, dtype=np.float64).reshape(-1)
    c = np.asarray(logits_cand, dtype=np.float64).reshape(-1)
    if r.shape != c.shape or r.size == 0:
        raise ValueError(f"Logit shape mismatch: {r.shape} vs {c.shape}")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(c))):
        return float("nan")
    r_shift = r - np.max(r)
    c_shift = c - np.max(c)
    log_p = r_shift - np.log(np.sum(np.exp(r_shift)))
    log_q = c_shift - np.log(np.sum(np.exp(c_shift)))
    p = np.exp(log_p)
    kl = float(np.sum(p * (log_p - log_q)))
    return max(0.0, kl)


__all__ = [
    "ALLOWED_VISION_PRECISIONS",
    "DEFAULT_KV_TAIL_TOKENS",
    "DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN",
    "DEFAULT_RELAXED_SPEC_EXTREME_TAU",
    "DEFAULT_RELAXED_SPEC_KL_BUDGET",
    "KV_CROSSOVER_TOKENS_BY_CHIP",
    "KV_MODE_LOSSLESS",
    "KV_MODE_ROT_INT8",
    "KV_MODE_ROT_K5V4",
    "MODEL_FAMILY_DENSE_FULL_KV",
    "MODEL_FAMILY_QSA_SPARSE",
    "PrefillW4A8RefusedError",
    "QSA_INDEX_MODE_OFF",
    "QSA_INDEX_MODE_ROT_INT8",
    "RelaxedAcceptanceReceipt",
    "SMODE_SCHEMA_VERSION",
    "SModeDisabledError",
    "SModeProfile",
    "V3_KERNEL_DIR",
    "VISION_PRECISION_BF16_UNTOUCHED",
    "VISION_PRECISION_FP16_UNTOUCHED",
    "assert_smode_zero_leak",
    "build_smode_profile",
    "build_smode_profile_from_execution_profile",
    "detect_chip_tier_and_dual_die",
    "evaluate_relaxed_speculative_acceptance",
    "extract_v3_metal_kernel",
    "kl_divergence_from_logits",
    "load_v3_common_header",
    "record_smode_allocation",
    "record_smode_dispatch",
    "record_smode_pipeline",
    "record_smode_refused_decode_w4a8",
    "record_smode_short_turn_bypass",
    "reset_smode_telemetry",
    "select_kv_num_splits",
    "smode_bytes_allocated",
    "smode_pipelines_built",
    "smode_telemetry_snapshot",
]
