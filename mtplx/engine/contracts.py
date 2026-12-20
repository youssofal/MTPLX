"""MTPLX v3 Frozen Six-Contract Schema & Binary ABI (C1-C6).

Defines the six compact, immutable contracts frozen in Wave 1 before Wave 2
kernel and native-engine fan-out:

* C1 ``ExecutionProfile`` / ``ExecutionProfileABI``
* C2 ``RoundSlotInput`` / ``RoundSlotInputABI``
* C3 ``DispatchFlight`` / ``DispatchFlightABI`` (+ ``BufferExtent`` / ``BufferExtentABI``)
* C4 ``DecisionCommit`` / ``DecisionCommitABI``
* C5 ``StorageAdmission`` / ``StorageAdmissionABI``
* C6 ``RuntimeReceipt`` / ``RuntimeReceiptABI``

Pure standard-library Python (no MLX import) so the memory planner, session
bank, server admission, CLI, and CPU tests can all import and validate these
contracts without touching the GPU. Every ``ctypes.Structure`` matches the
C++20 POD layout in ``native/engine/v3_abi.h`` byte for byte.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

# --------------------------------------------------------------- ABI constants

ABI_VERSION: int = 1
NATIVE_API_VERSION: int = 2
BANK_SCHEMA_VERSION: int = 3
PROFILE_DIGEST_BYTES: int = 32
MAX_PATH_ROWS: int = 32
MAX_DECLINE_REASON_BYTES: int = 24

# Profile flags (C1)
PROFILE_FLAG_TIE_WORD_EMBEDDINGS: int = 1 << 0
PROFILE_FLAG_HAS_VISION_TOWER: int = 1 << 1
PROFILE_FLAG_HAS_PLE: int = 1 << 2
PROFILE_FLAG_GDN_GATE_SILU: int = 1 << 3
PROFILE_FLAG_MROPE_INTERLEAVED: int = 1 << 4
PROFILE_FLAG_COARSE_DRAFT_VOCAB: int = 1 << 5

# Round slot input flags (C2)
SLOT_FLAG_SAMPLED: int = 1 << 0
SLOT_FLAG_HAS_GRAMMAR: int = 1 << 1
SLOT_FLAG_HAS_IMAGE_HISTORY: int = 1 << 2
SLOT_FLAG_HAS_STOP_STRINGS: int = 1 << 3
SLOT_FLAG_LOGPROBS_ENABLED: int = 1 << 4
SLOT_FLAG_STEERING_ENABLED: int = 1 << 5
SLOT_FLAG_LOOKUP_COPY_ACTIVE: int = 1 << 6

# Dispatch flight flags (C3)
FLIGHT_FLAG_ORDERED_SHARED_EVENT: int = 1 << 0
FLIGHT_FLAG_OWNS_MLX_REFS: int = 1 << 1
FLIGHT_FLAG_QUARANTINED_ON_ERROR: int = 1 << 2

# Decision law flags (C4)
LAW_FLAG_SELECTED_BEFORE_DRAW: int = 1 << 0
LAW_FLAG_FULL_TARGET_RESIDUAL: int = 1 << 1
LAW_FLAG_POINT_MASS_COPY: int = 1 << 2
LAW_FLAG_FP64_CONFIRMED: int = 1 << 3

# Commit publication flags (C4)
COMMIT_FLAG_ATOMIC_ALL_LEAVES: int = 1 << 0
COMMIT_FLAG_UNDO_REQUIRED: int = 1 << 1


# ---------------------------------------------------------------------- enums


class ComputeMode(IntEnum):
    """Immutable load-time execution precision mode."""

    LOSSLESS = 0
    SMODE_STANDARD = 1
    SMODE_EXTREME = 2

    @property
    def wire_name(self) -> str:
        return _COMPUTE_MODE_TO_NAME[self]


_COMPUTE_MODE_TO_NAME: dict[ComputeMode, str] = {
    ComputeMode.LOSSLESS: "lossless",
    ComputeMode.SMODE_STANDARD: "smode_std",
    ComputeMode.SMODE_EXTREME: "smode_extreme",
}

_NAME_TO_COMPUTE_MODE: dict[str, ComputeMode] = {
    "lossless": ComputeMode.LOSSLESS,
    "off": ComputeMode.LOSSLESS,
    "exact": ComputeMode.LOSSLESS,
    "smode_std": ComputeMode.SMODE_STANDARD,
    "smode_standard": ComputeMode.SMODE_STANDARD,
    "standard": ComputeMode.SMODE_STANDARD,
    "std": ComputeMode.SMODE_STANDARD,
    "s_mode": ComputeMode.SMODE_STANDARD,
    "smode": ComputeMode.SMODE_STANDARD,
    "shit_mode": ComputeMode.SMODE_STANDARD,
    "shitmode": ComputeMode.SMODE_STANDARD,
    "smode_extreme": ComputeMode.SMODE_EXTREME,
    "extreme": ComputeMode.SMODE_EXTREME,
}


def parse_compute_mode(value: ComputeMode | str | int | None) -> ComputeMode:
    if value is None:
        return ComputeMode.LOSSLESS
    if isinstance(value, ComputeMode):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return ComputeMode(value)
    key = str(value).strip().lower().replace("-", "_")
    if key in _NAME_TO_COMPUTE_MODE:
        return _NAME_TO_COMPUTE_MODE[key]
    raise ValueError(f"unknown ComputeMode: {value!r}")


class ChipTier(IntEnum):
    UNKNOWN = 0
    M1_M2 = 1
    M3_M4 = 2
    M5_NAX = 3

    @property
    def wire_name(self) -> str:
        return {
            ChipTier.UNKNOWN: "unknown",
            ChipTier.M1_M2: "M1_M2",
            ChipTier.M3_M4: "M3_M4",
            ChipTier.M5_NAX: "M5_NAX",
        }[self]


class KvLayout(IntEnum):
    TOKEN_MAJOR = 0
    DIM_MAJOR_V = 1
    TIERED_ROT8 = 2
    TIERED_ROT_K5V4 = 3
    TIERED_ROT_K4V4 = 4
    QSA_SYM_INT8 = 5

    @property
    def wire_name(self) -> str:
        return {
            KvLayout.TOKEN_MAJOR: "token_major",
            KvLayout.DIM_MAJOR_V: "dim_major_v",
            KvLayout.TIERED_ROT8: "tiered_rot8",
            KvLayout.TIERED_ROT_K5V4: "tiered_rot_k5v4",
            KvLayout.TIERED_ROT_K4V4: "tiered_rot_k4v4",
            KvLayout.QSA_SYM_INT8: "qsa_sym_int8",
        }[self]


_NAME_TO_KV_LAYOUT: dict[str, KvLayout] = {
    layout.wire_name: layout for layout in KvLayout
}


def parse_kv_layout(value: KvLayout | str | int | None) -> KvLayout:
    if value is None:
        return KvLayout.TOKEN_MAJOR
    if isinstance(value, KvLayout):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return KvLayout(value)
    key = str(value).strip().lower().replace("-", "_")
    if key in _NAME_TO_KV_LAYOUT:
        return _NAME_TO_KV_LAYOUT[key]
    raise ValueError(f"unknown KvLayout: {value!r}")


class WeightCodec(IntEnum):
    DENSE_BF16 = 0
    DENSE_FP16 = 1
    AFFINE_Q4 = 2
    AFFINE_Q5 = 3
    AFFINE_Q6 = 4
    AFFINE_Q8 = 5
    AFFINE_Q2 = 6
    AFFINE_Q3 = 7
    TERNARY_2B = 8
    MXFP8 = 9
    MXFP4 = 10
    NVFP4 = 11


class ActivationDtype(IntEnum):
    BFLOAT16 = 0
    FLOAT16 = 1
    FLOAT32 = 2


class AccessKind(IntEnum):
    NONE = 0
    READ = 1
    WRITE = 2
    READ_WRITE = 3
    ALIAS = 4


class FlightStatus(IntEnum):
    PENDING = 0
    ENCODED = 1
    SUBMITTED = 2
    COMPLETED = 3
    CANCELLED = 4
    ERROR = 5
    TIMEOUT = 6


class ProposalSource(IntEnum):
    NONE = 0
    MTP_CHAIN = 1
    MTP_TREE = 2
    LOOKUP_COPY = 3
    BLOCK_DRAFT = 4
    MIXED = 5


class StopReason(IntEnum):
    NONE = 0
    EOS = 1
    MAX_TOKENS = 2
    STOP_STRING = 3
    TOOL_CALL_END = 4
    REPETITION_STOP = 5
    GRAMMAR_COMPLETE = 6
    CANCELLED = 7
    ERROR = 8
    MEMORY_STOP = 9


class StorageBackend(IntEnum):
    ORDINARY_PAGED = 0
    PLACEMENT_SPARSE = 1


class EnergySource(IntEnum):
    UNAVAILABLE = 0
    POWERMETRICS = 1
    IOREPORT = 2

    @property
    def wire_name(self) -> str:
        return {
            EnergySource.UNAVAILABLE: "unavailable",
            EnergySource.POWERMETRICS: "powermetrics",
            EnergySource.IOREPORT: "ioreport",
        }[self]


def stable_model_type_id(model_type: str) -> int:
    """Deterministic 32-bit identifier for a model_type string."""
    digest = hashlib.sha256(str(model_type).strip().lower().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _digest_hex_to_array(digest_hex: str) -> ctypes.Array[ctypes.c_uint8]:
    if not digest_hex:
        return (ctypes.c_uint8 * PROFILE_DIGEST_BYTES)()
    try:
        raw = bytes.fromhex(digest_hex)
    except ValueError:
        raw = b""
    if len(raw) != PROFILE_DIGEST_BYTES:
        raw = hashlib.sha256(digest_hex.encode("utf-8")).digest()
    return (ctypes.c_uint8 * PROFILE_DIGEST_BYTES)(*raw)


def _digest_array_to_hex(arr: Sequence[int]) -> str:
    raw = bytes(int(b) & 0xFF for b in arr)
    if not any(raw):
        return ""
    return raw.hex()


# --------------------------------------------------------- ctypes POD structs


class ExecutionProfileABI(ctypes.Structure):
    """C1 binary ABI struct matching ``mtplx::v3_abi::ExecutionProfileABI``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("schema_version", ctypes.c_uint32),
        ("model_type_id", ctypes.c_uint32),
        ("compute_mode", ctypes.c_uint8),
        ("kv_layout", ctypes.c_uint8),
        ("weight_codec", ctypes.c_uint8),
        ("activation_dtype", ctypes.c_uint8),
        ("hidden_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("num_attention_layers", ctypes.c_uint32),
        ("num_recurrent_layers", ctypes.c_uint32),
        ("num_attention_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("linear_key_heads", ctypes.c_uint32),
        ("linear_value_heads", ctypes.c_uint32),
        ("linear_key_dim", ctypes.c_uint32),
        ("linear_value_dim", ctypes.c_uint32),
        ("conv_kernel_dim", ctypes.c_uint32),
        ("hc_count", ctypes.c_uint32),
        ("hc_lowrank", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("experts_per_tok", ctypes.c_uint32),
        ("moe_intermediate_size", ctypes.c_uint32),
        ("mlp_intermediate_size", ctypes.c_uint32),
        ("indexer_n_heads", ctypes.c_uint32),
        ("indexer_kv_heads", ctypes.c_uint32),
        ("indexer_head_dim", ctypes.c_uint32),
        ("indexer_budget", ctypes.c_uint32),
        ("indexer_compress_ratio", ctypes.c_uint32),
        ("mtp_layers", ctypes.c_uint32),
        ("vision_start_id", ctypes.c_uint32),
        ("vision_end_id", ctypes.c_uint32),
        ("image_pad_id", ctypes.c_uint32),
        ("video_pad_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("kv_page_size", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("profile_digest", ctypes.c_uint8 * PROFILE_DIGEST_BYTES),
    ]


class RoundSlotInputABI(ctypes.Structure):
    """C2 binary ABI struct matching ``mtplx::v3_abi::RoundSlotInputABI``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("slot_id", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("row_id", ctypes.c_int32),
        ("parent_id", ctypes.c_int32),
        ("depth", ctypes.c_uint32),
        ("committed_base_offset", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("kept_count", ctypes.c_uint32),
        ("capacity", ctypes.c_uint32),
        ("offset", ctypes.c_uint32),
        ("rope_delta", ctypes.c_int32),
        ("batch_size", ctypes.c_uint32),
        ("page_map_ptr", ctypes.c_uint64),
        ("page_map_len", ctypes.c_uint32),
        ("page_size_tokens", ctypes.c_uint32),
        ("kv_token_stride", ctypes.c_uint64),
        ("kv_head_stride", ctypes.c_uint64),
        ("grammar_mask_ptr", ctypes.c_uint64),
        ("grammar_mask_stride", ctypes.c_uint32),
        ("grammar_vocab_words", ctypes.c_uint32),
        ("rng_seed", ctypes.c_uint64),
        ("rng_position", ctypes.c_uint64),
        ("rng_draw", ctypes.c_uint32),
        ("max_output_tokens", ctypes.c_uint32),
        ("emitted_tokens", ctypes.c_uint32),
        ("stop_token_count", ctypes.c_uint32),
        ("stop_tokens_ptr", ctypes.c_uint64),
        ("positions_ptr", ctypes.c_uint64),
        ("media_spans_ptr", ctypes.c_uint64),
        ("media_span_count", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class BufferExtentABI(ctypes.Structure):
    """C3 resource extent descriptor matching ``mtplx::v3_abi::BufferExtentABI``."""

    _fields_ = [
        ("buffer_handle", ctypes.c_uint64),
        ("offset_bytes", ctypes.c_uint64),
        ("length_bytes", ctypes.c_uint64),
        ("binding_index", ctypes.c_uint32),
        ("access_kind", ctypes.c_uint8),
        ("dtype_code", ctypes.c_uint8),
        ("alias_group", ctypes.c_uint16),
    ]


class DispatchFlightABI(ctypes.Structure):
    """C3 binary ABI struct matching ``mtplx::v3_abi::DispatchFlightABI``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("flight_id", ctypes.c_uint32),
        ("producer_epoch", ctypes.c_uint64),
        ("consumer_epoch", ctypes.c_uint64),
        ("extents_ptr", ctypes.c_uint64),
        ("extent_count", ctypes.c_uint32),
        ("read_extent_count", ctypes.c_uint32),
        ("write_extent_count", ctypes.c_uint32),
        ("alias_extent_count", ctypes.c_uint32),
        ("grid_size", ctypes.c_uint64 * 3),
        ("threadgroup_size", ctypes.c_uint32 * 3),
        ("dynamic_tg_bytes", ctypes.c_uint32),
        ("indirect_args_ptr", ctypes.c_uint64),
        ("indirect_args_offset", ctypes.c_uint64),
        ("scratch_bytes", ctypes.c_uint64),
        ("chip_tier", ctypes.c_uint8),
        ("status", ctypes.c_uint8),
        ("is_indirect", ctypes.c_uint8),
        ("cb_count", ctypes.c_uint8),
        ("error_code", ctypes.c_int32),
        ("kernel_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class DecisionCommitABI(ctypes.Structure):
    """C4 binary ABI struct matching ``mtplx::v3_abi::DecisionCommitABI``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("slot_id", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("path_len", ctypes.c_uint32),
        ("proposal_source", ctypes.c_uint8),
        ("stop_reason", ctypes.c_uint8),
        ("has_bonus_token", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("path_row_indices", ctypes.c_int16 * MAX_PATH_ROWS),
        ("proposal_support_size", ctypes.c_uint32),
        ("target_support_size", ctypes.c_uint32),
        ("proposal_temperature", ctypes.c_float),
        ("proposal_top_p", ctypes.c_float),
        ("proposal_top_k", ctypes.c_uint32),
        ("law_flags", ctypes.c_uint32),
        ("consumed_input_count", ctypes.c_uint32),
        ("emitted_output_count", ctypes.c_uint32),
        ("accepted_draft_count", ctypes.c_uint32),
        ("bonus_token_id", ctypes.c_int32),
        ("pending_input_token_id", ctypes.c_int32),
        ("rng_draw_advance", ctypes.c_uint32),
        ("rng_position_after", ctypes.c_uint64),
        ("kv_pub_epoch", ctypes.c_uint64),
        ("gdn_pub_epoch", ctypes.c_uint64),
        ("qsa_tail_mirror_pub_epoch", ctypes.c_uint64),
        ("mtp_pub_epoch", ctypes.c_uint64),
        ("undo_snapshot_epoch", ctypes.c_uint64),
        ("committed_offset_after", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class StorageAdmissionABI(ctypes.Structure):
    """C5 binary ABI struct matching ``mtplx::v3_abi::StorageAdmissionABI``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("bank_schema_version", ctypes.c_uint32),
        ("profile_digest", ctypes.c_uint8 * PROFILE_DIGEST_BYTES),
        ("storage_backend", ctypes.c_uint8),
        ("compute_mode", ctypes.c_uint8),
        ("kv_layout", ctypes.c_uint8),
        ("admitted", ctypes.c_uint8),
        ("granted_lanes", ctypes.c_uint32),
        ("granted_context_tokens", ctypes.c_uint32),
        ("pre_reserved_pages", ctypes.c_uint32),
        ("cow_tail_pages", ctypes.c_uint32),
        ("page_size_tokens", ctypes.c_uint32),
        ("total_ram_bytes", ctypes.c_uint64),
        ("usable_engine_bytes", ctypes.c_uint64),
        ("resident_weights_bytes", ctypes.c_uint64),
        ("committed_kv_bytes", ctypes.c_uint64),
        ("committed_aux_bytes", ctypes.c_uint64),
        ("transient_peak_bytes", ctypes.c_uint64),
        ("os_headroom_bytes", ctypes.c_uint64),
        ("bank_budget_bytes", ctypes.c_uint64),
        ("visibility_epoch", ctypes.c_uint64),
        ("cow_tail_bytes", ctypes.c_uint64),
        ("coarse_draft_vocab_bytes", ctypes.c_uint64),
        ("gdn_undo_snapshot_bytes", ctypes.c_uint64),
    ]


class RuntimeReceiptABI(ctypes.Structure):
    """C6 binary ABI struct matching ``mtplx::v3_abi::RuntimeReceiptABI``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("engine_api_version", ctypes.c_uint32),
        ("engine_active", ctypes.c_uint8),
        ("compute_mode", ctypes.c_uint8),
        ("chip_tier", ctypes.c_uint8),
        ("energy_source", ctypes.c_uint8),
        ("engine_version_major", ctypes.c_uint32),
        ("engine_version_minor", ctypes.c_uint32),
        ("engine_version_patch", ctypes.c_uint32),
        ("native_round_pct", ctypes.c_double),
        ("total_rounds", ctypes.c_uint64),
        ("native_rounds", ctypes.c_uint64),
        ("decline_count", ctypes.c_uint64),
        ("top_decline_reason_code", ctypes.c_uint32),
        ("top_decline_reason_count", ctypes.c_uint32),
        ("admitted_bytes", ctypes.c_uint64),
        ("actual_peak_bytes", ctypes.c_uint64),
        ("prefix_matched_tokens", ctypes.c_uint64),
        ("prefix_restored_tokens", ctypes.c_uint64),
        ("prefix_recomputed_tokens", ctypes.c_uint64),
        ("compile_count", ctypes.c_uint32),
        ("rerecord_count", ctypes.c_uint32),
        ("pipelines_created_while_serving", ctypes.c_uint32),
        ("custom_metal_dispatches", ctypes.c_uint32),
        ("mlx_recorded_dispatches", ctypes.c_uint32),
        ("python_crossings", ctypes.c_uint32),
        ("energy_joules", ctypes.c_double),
        ("profile_digest", ctypes.c_uint8 * PROFILE_DIGEST_BYTES),
        ("top_decline_reason", ctypes.c_char * MAX_DECLINE_REASON_BYTES),
    ]


ABI_STRUCT_EXPECTED_SIZES: dict[str, tuple[type[ctypes.Structure], int]] = {
    "ExecutionProfileABI": (ExecutionProfileABI, 176),
    "RoundSlotInputABI": (RoundSlotInputABI, 168),
    "BufferExtentABI": (BufferExtentABI, 32),
    "DispatchFlightABI": (DispatchFlightABI, 128),
    "DecisionCommitABI": (DecisionCommitABI, 192),
    "StorageAdmissionABI": (StorageAdmissionABI, 160),
    "RuntimeReceiptABI": (RuntimeReceiptABI, 192),
}


def abi_layout_manifest() -> dict[str, dict[str, Any]]:
    """Return exact sizeof and field offsets for every binary ABI struct."""
    manifest: dict[str, dict[str, Any]] = {}
    for name, (cls, expected_size) in ABI_STRUCT_EXPECTED_SIZES.items():
        fields = {
            fname: int(getattr(cls, fname).offset)
            for fname, _ftype in cls._fields_
        }
        manifest[name] = {
            "sizeof": int(ctypes.sizeof(cls)),
            "expected_sizeof": expected_size,
            "fields": fields,
        }
    return manifest


def _verify_abi_layouts() -> None:
    for name, (cls, expected_size) in ABI_STRUCT_EXPECTED_SIZES.items():
        actual = ctypes.sizeof(cls)
        if actual != expected_size:
            raise AssertionError(
                f"{name} ctypes.sizeof={actual} != C++ v3_abi.h sizeof={expected_size}"
            )


_verify_abi_layouts()


# -------------------------------------------- Rich frozen Python contracts


@dataclass(frozen=True)
class ExecutionProfile:
    """C1: Immutable model geometry, codec, vision, and compute-mode profile.

    Constructed once at model load. ``compute_mode`` is immutable for the
    loaded weight view (no per-request mutation on shared weights/KV).
    """

    model_type: str
    hidden_size: int
    num_layers: int
    num_attention_layers: int
    num_recurrent_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    linear_key_heads: int = 0
    linear_value_heads: int = 0
    linear_key_dim: int = 0
    linear_value_dim: int = 0
    conv_kernel_dim: int = 0
    hc_count: int = 1
    hc_lowrank: int = 0
    num_experts: int = 0
    experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    mlp_intermediate_size: int = 0
    indexer_n_heads: int = 0
    indexer_kv_heads: int = 0
    indexer_head_dim: int = 0
    indexer_budget: int = 0
    indexer_compress_ratio: int = 0
    mtp_layers: int = 0
    vision_start_id: int = 0
    vision_end_id: int = 0
    image_pad_id: int = 0
    video_pad_id: int = 0
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    weight_codec: WeightCodec = WeightCodec.AFFINE_Q4
    activation_dtype: ActivationDtype = ActivationDtype.BFLOAT16
    tensor_codecs: Mapping[str, str] = field(default_factory=dict)
    pack_codec: str = "affine_q4_g64"
    transforms: tuple[str, ...] = ()
    draft_topology: str = "none"
    tie_word_embeddings: bool = False
    has_vision_tower: bool = False
    has_ple: bool = False
    gdn_gate_silu: bool = False
    mrope_interleaved: bool = False
    coarse_draft_vocab: bool = False
    kv_page_size: int = 256
    schema_version: int = BANK_SCHEMA_VERSION
    weight_revision: str = ""
    tokenizer_revision: str = ""
    profile_digest: str = ""

    def __post_init__(self) -> None:
        mode = parse_compute_mode(self.compute_mode)
        layout = parse_kv_layout(self.kv_layout)
        object.__setattr__(self, "compute_mode", mode)
        object.__setattr__(self, "kv_layout", layout)
        if not self.profile_digest:
            object.__setattr__(self, "profile_digest", self.compute_digest())

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "abi_version": ABI_VERSION,
            "schema_version": int(self.schema_version),
            "model_type": str(self.model_type),
            "hidden_size": int(self.hidden_size),
            "num_layers": int(self.num_layers),
            "num_attention_layers": int(self.num_attention_layers),
            "num_recurrent_layers": int(self.num_recurrent_layers),
            "num_attention_heads": int(self.num_attention_heads),
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim": int(self.head_dim),
            "vocab_size": int(self.vocab_size),
            "linear_key_heads": int(self.linear_key_heads),
            "linear_value_heads": int(self.linear_value_heads),
            "linear_key_dim": int(self.linear_key_dim),
            "linear_value_dim": int(self.linear_value_dim),
            "conv_kernel_dim": int(self.conv_kernel_dim),
            "hc_count": int(self.hc_count),
            "hc_lowrank": int(self.hc_lowrank),
            "num_experts": int(self.num_experts),
            "experts_per_tok": int(self.experts_per_tok),
            "moe_intermediate_size": int(self.moe_intermediate_size),
            "mlp_intermediate_size": int(self.mlp_intermediate_size),
            "indexer_n_heads": int(self.indexer_n_heads),
            "indexer_kv_heads": int(self.indexer_kv_heads),
            "indexer_head_dim": int(self.indexer_head_dim),
            "indexer_budget": int(self.indexer_budget),
            "indexer_compress_ratio": int(self.indexer_compress_ratio),
            "mtp_layers": int(self.mtp_layers),
            "vision_start_id": int(self.vision_start_id),
            "vision_end_id": int(self.vision_end_id),
            "image_pad_id": int(self.image_pad_id),
            "video_pad_id": int(self.video_pad_id),
            "compute_mode": self.compute_mode.wire_name,
            "kv_layout": self.kv_layout.wire_name,
            "weight_codec": int(self.weight_codec),
            "activation_dtype": int(self.activation_dtype),
            "pack_codec": str(self.pack_codec),
            "tensor_codecs": dict(sorted((str(k), str(v)) for k, v in self.tensor_codecs.items())),
            "transforms": list(self.transforms),
            "draft_topology": str(self.draft_topology),
            "tie_word_embeddings": bool(self.tie_word_embeddings),
            "has_vision_tower": bool(self.has_vision_tower),
            "has_ple": bool(self.has_ple),
            "gdn_gate_silu": bool(self.gdn_gate_silu),
            "mrope_interleaved": bool(self.mrope_interleaved),
            "coarse_draft_vocab": bool(self.coarse_draft_vocab),
            "kv_page_size": int(self.kv_page_size),
            "weight_revision": str(self.weight_revision),
            "tokenizer_revision": str(self.tokenizer_revision),
        }

    def compute_digest(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @property
    def flags(self) -> int:
        value = 0
        if self.tie_word_embeddings:
            value |= PROFILE_FLAG_TIE_WORD_EMBEDDINGS
        if self.has_vision_tower:
            value |= PROFILE_FLAG_HAS_VISION_TOWER
        if self.has_ple:
            value |= PROFILE_FLAG_HAS_PLE
        if self.gdn_gate_silu:
            value |= PROFILE_FLAG_GDN_GATE_SILU
        if self.mrope_interleaved:
            value |= PROFILE_FLAG_MROPE_INTERLEAVED
        if self.coarse_draft_vocab:
            value |= PROFILE_FLAG_COARSE_DRAFT_VOCAB
        return value

    def to_abi(self) -> ExecutionProfileABI:
        return ExecutionProfileABI(
            abi_version=ABI_VERSION,
            schema_version=int(self.schema_version),
            model_type_id=stable_model_type_id(self.model_type),
            compute_mode=int(self.compute_mode),
            kv_layout=int(self.kv_layout),
            weight_codec=int(self.weight_codec),
            activation_dtype=int(self.activation_dtype),
            hidden_size=int(self.hidden_size),
            num_layers=int(self.num_layers),
            num_attention_layers=int(self.num_attention_layers),
            num_recurrent_layers=int(self.num_recurrent_layers),
            num_attention_heads=int(self.num_attention_heads),
            num_kv_heads=int(self.num_kv_heads),
            head_dim=int(self.head_dim),
            vocab_size=int(self.vocab_size),
            linear_key_heads=int(self.linear_key_heads),
            linear_value_heads=int(self.linear_value_heads),
            linear_key_dim=int(self.linear_key_dim),
            linear_value_dim=int(self.linear_value_dim),
            conv_kernel_dim=int(self.conv_kernel_dim),
            hc_count=int(self.hc_count),
            hc_lowrank=int(self.hc_lowrank),
            num_experts=int(self.num_experts),
            experts_per_tok=int(self.experts_per_tok),
            moe_intermediate_size=int(self.moe_intermediate_size),
            mlp_intermediate_size=int(self.mlp_intermediate_size),
            indexer_n_heads=int(self.indexer_n_heads),
            indexer_kv_heads=int(self.indexer_kv_heads),
            indexer_head_dim=int(self.indexer_head_dim),
            indexer_budget=int(self.indexer_budget),
            indexer_compress_ratio=int(self.indexer_compress_ratio),
            mtp_layers=int(self.mtp_layers),
            vision_start_id=int(self.vision_start_id),
            vision_end_id=int(self.vision_end_id),
            image_pad_id=int(self.image_pad_id),
            video_pad_id=int(self.video_pad_id),
            flags=self.flags,
            kv_page_size=int(self.kv_page_size),
            reserved0=0,
            profile_digest=_digest_hex_to_array(self.profile_digest),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = self.canonical_payload()
        payload["profile_digest"] = self.profile_digest
        return payload

    @classmethod
    def from_abi(
        cls,
        raw: ExecutionProfileABI,
        *,
        model_type: str = "",
    ) -> "ExecutionProfile":
        flags = int(raw.flags)
        return cls(
            model_type=str(model_type or f"model_type_0x{int(raw.model_type_id):08x}"),
            hidden_size=int(raw.hidden_size),
            num_layers=int(raw.num_layers),
            num_attention_layers=int(raw.num_attention_layers),
            num_recurrent_layers=int(raw.num_recurrent_layers),
            num_attention_heads=int(raw.num_attention_heads),
            num_kv_heads=int(raw.num_kv_heads),
            head_dim=int(raw.head_dim),
            vocab_size=int(raw.vocab_size),
            linear_key_heads=int(raw.linear_key_heads),
            linear_value_heads=int(raw.linear_value_heads),
            linear_key_dim=int(raw.linear_key_dim),
            linear_value_dim=int(raw.linear_value_dim),
            conv_kernel_dim=int(raw.conv_kernel_dim),
            hc_count=int(raw.hc_count),
            hc_lowrank=int(raw.hc_lowrank),
            num_experts=int(raw.num_experts),
            experts_per_tok=int(raw.experts_per_tok),
            moe_intermediate_size=int(raw.moe_intermediate_size),
            mlp_intermediate_size=int(raw.mlp_intermediate_size),
            indexer_n_heads=int(raw.indexer_n_heads),
            indexer_kv_heads=int(raw.indexer_kv_heads),
            indexer_head_dim=int(raw.indexer_head_dim),
            indexer_budget=int(raw.indexer_budget),
            indexer_compress_ratio=int(raw.indexer_compress_ratio),
            mtp_layers=int(raw.mtp_layers),
            vision_start_id=int(raw.vision_start_id),
            vision_end_id=int(raw.vision_end_id),
            image_pad_id=int(raw.image_pad_id),
            video_pad_id=int(raw.video_pad_id),
            compute_mode=ComputeMode(int(raw.compute_mode)),
            kv_layout=KvLayout(int(raw.kv_layout)),
            weight_codec=WeightCodec(int(raw.weight_codec)),
            activation_dtype=ActivationDtype(int(raw.activation_dtype)),
            tie_word_embeddings=bool(flags & PROFILE_FLAG_TIE_WORD_EMBEDDINGS),
            has_vision_tower=bool(flags & PROFILE_FLAG_HAS_VISION_TOWER),
            has_ple=bool(flags & PROFILE_FLAG_HAS_PLE),
            gdn_gate_silu=bool(flags & PROFILE_FLAG_GDN_GATE_SILU),
            mrope_interleaved=bool(flags & PROFILE_FLAG_MROPE_INTERLEAVED),
            coarse_draft_vocab=bool(flags & PROFILE_FLAG_COARSE_DRAFT_VOCAB),
            kv_page_size=int(raw.kv_page_size),
            schema_version=int(raw.schema_version),
            profile_digest=_digest_array_to_hex(raw.profile_digest),
        )


@dataclass(frozen=True)
class RngCounter:
    """Counter-based RNG state so sampling never depends on batch or round shape."""

    seed: int = 0
    position: int = 0
    draw: int = 0


@dataclass(frozen=True)
class RoundSlotInput:
    """C2: Per-slot runtime round descriptor passed into native round execution."""

    slot_id: int
    generation: int
    row_id: int = 0
    parent_id: int = -1
    depth: int = 0
    committed_base_offset: int = 0
    width: int = 1
    kept_count: int = 0
    capacity: int = 0
    offset: int = 0
    rope_delta: int = 0
    batch_size: int = 1
    page_map_ptr: int = 0
    page_map_len: int = 0
    page_size_tokens: int = 256
    kv_token_stride: int = 0
    kv_head_stride: int = 0
    grammar_mask_ptr: int = 0
    grammar_mask_stride: int = 0
    grammar_vocab_words: int = 0
    rng: RngCounter = field(default_factory=RngCounter)
    max_output_tokens: int = 0
    emitted_tokens: int = 0
    stop_token_count: int = 0
    stop_tokens_ptr: int = 0
    positions_ptr: int = 0
    media_spans_ptr: int = 0
    media_span_count: int = 0
    sampled: bool = False
    has_grammar: bool = False
    has_image_history: bool = False
    has_stop_strings: bool = False
    logprobs_enabled: bool = False
    steering_enabled: bool = False
    lookup_copy_active: bool = False

    @property
    def flags(self) -> int:
        value = 0
        if self.sampled:
            value |= SLOT_FLAG_SAMPLED
        if self.has_grammar:
            value |= SLOT_FLAG_HAS_GRAMMAR
        if self.has_image_history:
            value |= SLOT_FLAG_HAS_IMAGE_HISTORY
        if self.has_stop_strings:
            value |= SLOT_FLAG_HAS_STOP_STRINGS
        if self.logprobs_enabled:
            value |= SLOT_FLAG_LOGPROBS_ENABLED
        if self.steering_enabled:
            value |= SLOT_FLAG_STEERING_ENABLED
        if self.lookup_copy_active:
            value |= SLOT_FLAG_LOOKUP_COPY_ACTIVE
        return value

    def to_abi(self) -> RoundSlotInputABI:
        return RoundSlotInputABI(
            abi_version=ABI_VERSION,
            slot_id=int(self.slot_id),
            generation=int(self.generation),
            row_id=int(self.row_id),
            parent_id=int(self.parent_id),
            depth=int(self.depth),
            committed_base_offset=int(self.committed_base_offset),
            width=int(self.width),
            kept_count=int(self.kept_count),
            capacity=int(self.capacity),
            offset=int(self.offset),
            rope_delta=int(self.rope_delta),
            batch_size=int(self.batch_size),
            page_map_ptr=int(self.page_map_ptr),
            page_map_len=int(self.page_map_len),
            page_size_tokens=int(self.page_size_tokens),
            kv_token_stride=int(self.kv_token_stride),
            kv_head_stride=int(self.kv_head_stride),
            grammar_mask_ptr=int(self.grammar_mask_ptr),
            grammar_mask_stride=int(self.grammar_mask_stride),
            grammar_vocab_words=int(self.grammar_vocab_words),
            rng_seed=int(self.rng.seed),
            rng_position=int(self.rng.position),
            rng_draw=int(self.rng.draw),
            max_output_tokens=int(self.max_output_tokens),
            emitted_tokens=int(self.emitted_tokens),
            stop_token_count=int(self.stop_token_count),
            stop_tokens_ptr=int(self.stop_tokens_ptr),
            positions_ptr=int(self.positions_ptr),
            media_spans_ptr=int(self.media_spans_ptr),
            media_span_count=int(self.media_span_count),
            flags=self.flags,
        )

    @classmethod
    def from_abi(cls, raw: RoundSlotInputABI) -> "RoundSlotInput":
        flags = int(raw.flags)
        return cls(
            slot_id=int(raw.slot_id),
            generation=int(raw.generation),
            row_id=int(raw.row_id),
            parent_id=int(raw.parent_id),
            depth=int(raw.depth),
            committed_base_offset=int(raw.committed_base_offset),
            width=int(raw.width),
            kept_count=int(raw.kept_count),
            capacity=int(raw.capacity),
            offset=int(raw.offset),
            rope_delta=int(raw.rope_delta),
            batch_size=int(raw.batch_size),
            page_map_ptr=int(raw.page_map_ptr),
            page_map_len=int(raw.page_map_len),
            page_size_tokens=int(raw.page_size_tokens),
            kv_token_stride=int(raw.kv_token_stride),
            kv_head_stride=int(raw.kv_head_stride),
            grammar_mask_ptr=int(raw.grammar_mask_ptr),
            grammar_mask_stride=int(raw.grammar_mask_stride),
            grammar_vocab_words=int(raw.grammar_vocab_words),
            rng=RngCounter(
                seed=int(raw.rng_seed),
                position=int(raw.rng_position),
                draw=int(raw.rng_draw),
            ),
            max_output_tokens=int(raw.max_output_tokens),
            emitted_tokens=int(raw.emitted_tokens),
            stop_token_count=int(raw.stop_token_count),
            stop_tokens_ptr=int(raw.stop_tokens_ptr),
            positions_ptr=int(raw.positions_ptr),
            media_spans_ptr=int(raw.media_spans_ptr),
            media_span_count=int(raw.media_span_count),
            sampled=bool(flags & SLOT_FLAG_SAMPLED),
            has_grammar=bool(flags & SLOT_FLAG_HAS_GRAMMAR),
            has_image_history=bool(flags & SLOT_FLAG_HAS_IMAGE_HISTORY),
            has_stop_strings=bool(flags & SLOT_FLAG_HAS_STOP_STRINGS),
            logprobs_enabled=bool(flags & SLOT_FLAG_LOGPROBS_ENABLED),
            steering_enabled=bool(flags & SLOT_FLAG_STEERING_ENABLED),
            lookup_copy_active=bool(flags & SLOT_FLAG_LOOKUP_COPY_ACTIVE),
        )


@dataclass(frozen=True)
class BufferExtent:
    """Typed buffer read/write/alias range for C3 DispatchFlight."""

    buffer_handle: int
    offset_bytes: int
    length_bytes: int
    binding_index: int
    access_kind: AccessKind = AccessKind.READ
    dtype_code: int = 0
    alias_group: int = 0

    def to_abi(self) -> BufferExtentABI:
        return BufferExtentABI(
            buffer_handle=int(self.buffer_handle),
            offset_bytes=int(self.offset_bytes),
            length_bytes=int(self.length_bytes),
            binding_index=int(self.binding_index),
            access_kind=int(self.access_kind),
            dtype_code=int(self.dtype_code),
            alias_group=int(self.alias_group),
        )

    @classmethod
    def from_abi(cls, raw: BufferExtentABI) -> "BufferExtent":
        return cls(
            buffer_handle=int(raw.buffer_handle),
            offset_bytes=int(raw.offset_bytes),
            length_bytes=int(raw.length_bytes),
            binding_index=int(raw.binding_index),
            access_kind=AccessKind(int(raw.access_kind)),
            dtype_code=int(raw.dtype_code),
            alias_group=int(raw.alias_group),
        )


@dataclass(frozen=True)
class DispatchFlight:
    """C3: Ordered GPU dispatch flight with explicit ownership & scratch bounds."""

    flight_id: int
    producer_epoch: int
    consumer_epoch: int = 0
    extents: tuple[BufferExtent, ...] = ()
    grid_size: tuple[int, int, int] = (1, 1, 1)
    threadgroup_size: tuple[int, int, int] = (32, 1, 1)
    dynamic_tg_bytes: int = 0
    indirect_args_ptr: int = 0
    indirect_args_offset: int = 0
    scratch_bytes: int = 0
    chip_tier: ChipTier = ChipTier.UNKNOWN
    status: FlightStatus = FlightStatus.PENDING
    is_indirect: bool = False
    cb_count: int = 1
    error_code: int = 0
    kernel_id: int = 0
    ordered_shared_event: bool = True
    owns_mlx_refs: bool = True
    quarantined_on_error: bool = False

    def __post_init__(self) -> None:
        if self.cb_count not in (1, 2):
            raise ValueError(f"cb_count must be 1 or 2, got {self.cb_count}")

    @property
    def read_extent_count(self) -> int:
        return sum(
            1
            for e in self.extents
            if e.access_kind in (AccessKind.READ, AccessKind.READ_WRITE)
        )

    @property
    def write_extent_count(self) -> int:
        return sum(
            1
            for e in self.extents
            if e.access_kind in (AccessKind.WRITE, AccessKind.READ_WRITE)
        )

    @property
    def alias_extent_count(self) -> int:
        return sum(
            1
            for e in self.extents
            if e.access_kind == AccessKind.ALIAS or e.alias_group != 0
        )

    @property
    def flags(self) -> int:
        value = 0
        if self.ordered_shared_event:
            value |= FLIGHT_FLAG_ORDERED_SHARED_EVENT
        if self.owns_mlx_refs:
            value |= FLIGHT_FLAG_OWNS_MLX_REFS
        if self.quarantined_on_error:
            value |= FLIGHT_FLAG_QUARANTINED_ON_ERROR
        return value

    def to_abi(self, *, extents_ptr: int = 0) -> DispatchFlightABI:
        return DispatchFlightABI(
            abi_version=ABI_VERSION,
            flight_id=int(self.flight_id),
            producer_epoch=int(self.producer_epoch),
            consumer_epoch=int(self.consumer_epoch),
            extents_ptr=int(extents_ptr),
            extent_count=len(self.extents),
            read_extent_count=self.read_extent_count,
            write_extent_count=self.write_extent_count,
            alias_extent_count=self.alias_extent_count,
            grid_size=(ctypes.c_uint64 * 3)(*(int(x) for x in self.grid_size)),
            threadgroup_size=(ctypes.c_uint32 * 3)(*(int(x) for x in self.threadgroup_size)),
            dynamic_tg_bytes=int(self.dynamic_tg_bytes),
            indirect_args_ptr=int(self.indirect_args_ptr),
            indirect_args_offset=int(self.indirect_args_offset),
            scratch_bytes=int(self.scratch_bytes),
            chip_tier=int(self.chip_tier),
            status=int(self.status),
            is_indirect=1 if self.is_indirect else 0,
            cb_count=int(self.cb_count),
            error_code=int(self.error_code),
            kernel_id=int(self.kernel_id),
            flags=self.flags,
        )

    @classmethod
    def from_abi(
        cls,
        raw: DispatchFlightABI,
        *,
        extents: tuple[BufferExtent, ...] = (),
    ) -> "DispatchFlight":
        flags = int(raw.flags)
        return cls(
            flight_id=int(raw.flight_id),
            producer_epoch=int(raw.producer_epoch),
            consumer_epoch=int(raw.consumer_epoch),
            extents=extents,
            grid_size=(
                int(raw.grid_size[0]),
                int(raw.grid_size[1]),
                int(raw.grid_size[2]),
            ),
            threadgroup_size=(
                int(raw.threadgroup_size[0]),
                int(raw.threadgroup_size[1]),
                int(raw.threadgroup_size[2]),
            ),
            dynamic_tg_bytes=int(raw.dynamic_tg_bytes),
            indirect_args_ptr=int(raw.indirect_args_ptr),
            indirect_args_offset=int(raw.indirect_args_offset),
            scratch_bytes=int(raw.scratch_bytes),
            chip_tier=ChipTier(int(raw.chip_tier)),
            status=FlightStatus(int(raw.status)),
            is_indirect=bool(raw.is_indirect),
            cb_count=int(raw.cb_count),
            error_code=int(raw.error_code),
            kernel_id=int(raw.kernel_id),
            ordered_shared_event=bool(flags & FLIGHT_FLAG_ORDERED_SHARED_EVENT),
            owns_mlx_refs=bool(flags & FLIGHT_FLAG_OWNS_MLX_REFS),
            quarantined_on_error=bool(flags & FLIGHT_FLAG_QUARANTINED_ON_ERROR),
        )


@dataclass(frozen=True)
class ProposalLaw:
    """Conditional proposal law & support metadata for exact verification (B5)."""

    source: ProposalSource = ProposalSource.MTP_CHAIN
    proposal_support_size: int = 0
    target_support_size: int = 0
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    selected_before_draw: bool = True
    full_target_residual: bool = True
    point_mass_copy: bool = False
    fp64_confirmed: bool = False

    @property
    def flags(self) -> int:
        value = 0
        if self.selected_before_draw:
            value |= LAW_FLAG_SELECTED_BEFORE_DRAW
        if self.full_target_residual:
            value |= LAW_FLAG_FULL_TARGET_RESIDUAL
        if self.point_mass_copy:
            value |= LAW_FLAG_POINT_MASS_COPY
        if self.fp64_confirmed:
            value |= LAW_FLAG_FP64_CONFIRMED
        return value


@dataclass(frozen=True)
class AtomicPublicationEpochs:
    """Atomic state publication epochs across all committed leaves."""

    kv: int = 0
    gdn: int = 0
    qsa_tail_mirror: int = 0
    mtp: int = 0
    undo_snapshot: int = 0

    @property
    def all_synced(self) -> bool:
        active = [
            e
            for e in (self.kv, self.gdn, self.qsa_tail_mirror, self.mtp)
            if e > 0
        ]
        return len(set(active)) <= 1


@dataclass(frozen=True)
class DecisionCommit:
    """C4: Per-slot ordered path commit & exact verification decision.

    Commits by explicit ordered ``path_row_indices`` (never a bare scalar count)
    so arbitrary tree branches and chain paths publish KV, GDN, QSA tail/mirror,
    MTP, and undo snapshot leaves atomically.
    """

    slot_id: int
    generation: int
    path_row_indices: tuple[int, ...]
    proposal_law: ProposalLaw = field(default_factory=ProposalLaw)
    consumed_input_count: int = 0
    emitted_output_count: int = 0
    accepted_draft_count: int = 0
    bonus_token_id: int | None = None
    pending_input_token_id: int | None = None
    rng_draw_advance: int = 0
    rng_position_after: int = 0
    stop_reason: StopReason = StopReason.NONE
    epochs: AtomicPublicationEpochs = field(default_factory=AtomicPublicationEpochs)
    committed_offset_after: int = 0
    undo_required: bool = False

    def __post_init__(self) -> None:
        if len(self.path_row_indices) > MAX_PATH_ROWS:
            raise ValueError(
                f"path_row_indices length {len(self.path_row_indices)} exceeds MAX_PATH_ROWS={MAX_PATH_ROWS}"
            )
        if any(int(r) < 0 for r in self.path_row_indices):
            raise ValueError(f"path_row_indices must be non-negative: {self.path_row_indices}")

    def to_abi(self) -> DecisionCommitABI:
        rows = (ctypes.c_int16 * MAX_PATH_ROWS)(*([-1] * MAX_PATH_ROWS))
        for idx, row_id in enumerate(self.path_row_indices):
            rows[idx] = int(row_id)
        commit_flags = 0
        if self.epochs.all_synced:
            commit_flags |= COMMIT_FLAG_ATOMIC_ALL_LEAVES
        if self.undo_required:
            commit_flags |= COMMIT_FLAG_UNDO_REQUIRED
        return DecisionCommitABI(
            abi_version=ABI_VERSION,
            slot_id=int(self.slot_id),
            generation=int(self.generation),
            path_len=len(self.path_row_indices),
            proposal_source=int(self.proposal_law.source),
            stop_reason=int(self.stop_reason),
            has_bonus_token=1 if self.bonus_token_id is not None else 0,
            reserved0=0,
            path_row_indices=rows,
            proposal_support_size=int(self.proposal_law.proposal_support_size),
            target_support_size=int(self.proposal_law.target_support_size),
            proposal_temperature=float(self.proposal_law.temperature),
            proposal_top_p=float(self.proposal_law.top_p),
            proposal_top_k=int(self.proposal_law.top_k),
            law_flags=self.proposal_law.flags,
            consumed_input_count=int(self.consumed_input_count),
            emitted_output_count=int(self.emitted_output_count),
            accepted_draft_count=int(self.accepted_draft_count),
            bonus_token_id=-1 if self.bonus_token_id is None else int(self.bonus_token_id),
            pending_input_token_id=(
                -1 if self.pending_input_token_id is None else int(self.pending_input_token_id)
            ),
            rng_draw_advance=int(self.rng_draw_advance),
            rng_position_after=int(self.rng_position_after),
            kv_pub_epoch=int(self.epochs.kv),
            gdn_pub_epoch=int(self.epochs.gdn),
            qsa_tail_mirror_pub_epoch=int(self.epochs.qsa_tail_mirror),
            mtp_pub_epoch=int(self.epochs.mtp),
            undo_snapshot_epoch=int(self.epochs.undo_snapshot),
            committed_offset_after=int(self.committed_offset_after),
            flags=commit_flags,
        )

    @classmethod
    def from_abi(cls, raw: DecisionCommitABI) -> "DecisionCommit":
        path_len = min(int(raw.path_len), MAX_PATH_ROWS)
        path_rows = tuple(int(raw.path_row_indices[i]) for i in range(path_len))
        law_flags = int(raw.law_flags)
        return cls(
            slot_id=int(raw.slot_id),
            generation=int(raw.generation),
            path_row_indices=path_rows,
            proposal_law=ProposalLaw(
                source=ProposalSource(int(raw.proposal_source)),
                proposal_support_size=int(raw.proposal_support_size),
                target_support_size=int(raw.target_support_size),
                temperature=float(raw.proposal_temperature),
                top_p=float(raw.proposal_top_p),
                top_k=int(raw.proposal_top_k),
                selected_before_draw=bool(law_flags & LAW_FLAG_SELECTED_BEFORE_DRAW),
                full_target_residual=bool(law_flags & LAW_FLAG_FULL_TARGET_RESIDUAL),
                point_mass_copy=bool(law_flags & LAW_FLAG_POINT_MASS_COPY),
                fp64_confirmed=bool(law_flags & LAW_FLAG_FP64_CONFIRMED),
            ),
            consumed_input_count=int(raw.consumed_input_count),
            emitted_output_count=int(raw.emitted_output_count),
            accepted_draft_count=int(raw.accepted_draft_count),
            bonus_token_id=int(raw.bonus_token_id) if raw.has_bonus_token else None,
            pending_input_token_id=(
                int(raw.pending_input_token_id) if int(raw.pending_input_token_id) >= 0 else None
            ),
            rng_draw_advance=int(raw.rng_draw_advance),
            rng_position_after=int(raw.rng_position_after),
            stop_reason=StopReason(int(raw.stop_reason)),
            epochs=AtomicPublicationEpochs(
                kv=int(raw.kv_pub_epoch),
                gdn=int(raw.gdn_pub_epoch),
                qsa_tail_mirror=int(raw.qsa_tail_mirror_pub_epoch),
                mtp=int(raw.mtp_pub_epoch),
                undo_snapshot=int(raw.undo_snapshot_epoch),
            ),
            committed_offset_after=int(raw.committed_offset_after),
            undo_required=bool(int(raw.flags) & COMMIT_FLAG_UNDO_REQUIRED),
        )


@dataclass(frozen=True)
class StorageAdmission:
    """C5: Versioned bank identity & physical paged-buffer admission grant."""

    profile_digest: str
    bank_schema_version: int = BANK_SCHEMA_VERSION
    storage_backend: StorageBackend = StorageBackend.ORDINARY_PAGED
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    admitted: bool = True
    granted_lanes: int = 1
    granted_context_tokens: int = 0
    pre_reserved_pages: int = 0
    cow_tail_pages: int = 0
    page_size_tokens: int = 256
    total_ram_bytes: int = 0
    usable_engine_bytes: int = 0
    resident_weights_bytes: int = 0
    committed_kv_bytes: int = 0
    committed_aux_bytes: int = 0
    transient_peak_bytes: int = 0
    os_headroom_bytes: int = 0
    bank_budget_bytes: int = 0
    visibility_epoch: int = 0
    cow_tail_bytes: int = 0
    coarse_draft_vocab_bytes: int = 0
    gdn_undo_snapshot_bytes: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_mode", parse_compute_mode(self.compute_mode))
        object.__setattr__(self, "kv_layout", parse_kv_layout(self.kv_layout))

    @property
    def total_committed_bytes(self) -> int:
        return (
            int(self.resident_weights_bytes)
            + int(self.committed_kv_bytes)
            + int(self.committed_aux_bytes)
            + int(self.coarse_draft_vocab_bytes)
            + int(self.gdn_undo_snapshot_bytes)
            + int(self.cow_tail_bytes)
        )

    @property
    def total_projected_peak_bytes(self) -> int:
        return self.total_committed_bytes + int(self.transient_peak_bytes)

    def to_abi(self) -> StorageAdmissionABI:
        return StorageAdmissionABI(
            abi_version=ABI_VERSION,
            bank_schema_version=int(self.bank_schema_version),
            profile_digest=_digest_hex_to_array(self.profile_digest),
            storage_backend=int(self.storage_backend),
            compute_mode=int(self.compute_mode),
            kv_layout=int(self.kv_layout),
            admitted=1 if self.admitted else 0,
            granted_lanes=int(self.granted_lanes),
            granted_context_tokens=int(self.granted_context_tokens),
            pre_reserved_pages=int(self.pre_reserved_pages),
            cow_tail_pages=int(self.cow_tail_pages),
            page_size_tokens=int(self.page_size_tokens),
            total_ram_bytes=int(self.total_ram_bytes),
            usable_engine_bytes=int(self.usable_engine_bytes),
            resident_weights_bytes=int(self.resident_weights_bytes),
            committed_kv_bytes=int(self.committed_kv_bytes),
            committed_aux_bytes=int(self.committed_aux_bytes),
            transient_peak_bytes=int(self.transient_peak_bytes),
            os_headroom_bytes=int(self.os_headroom_bytes),
            bank_budget_bytes=int(self.bank_budget_bytes),
            visibility_epoch=int(self.visibility_epoch),
            cow_tail_bytes=int(self.cow_tail_bytes),
            coarse_draft_vocab_bytes=int(self.coarse_draft_vocab_bytes),
            gdn_undo_snapshot_bytes=int(self.gdn_undo_snapshot_bytes),
        )

    @classmethod
    def from_abi(cls, raw: StorageAdmissionABI) -> "StorageAdmission":
        return cls(
            profile_digest=_digest_array_to_hex(raw.profile_digest),
            bank_schema_version=int(raw.bank_schema_version),
            storage_backend=StorageBackend(int(raw.storage_backend)),
            compute_mode=ComputeMode(int(raw.compute_mode)),
            kv_layout=KvLayout(int(raw.kv_layout)),
            admitted=bool(raw.admitted),
            granted_lanes=int(raw.granted_lanes),
            granted_context_tokens=int(raw.granted_context_tokens),
            pre_reserved_pages=int(raw.pre_reserved_pages),
            cow_tail_pages=int(raw.cow_tail_pages),
            page_size_tokens=int(raw.page_size_tokens),
            total_ram_bytes=int(raw.total_ram_bytes),
            usable_engine_bytes=int(raw.usable_engine_bytes),
            resident_weights_bytes=int(raw.resident_weights_bytes),
            committed_kv_bytes=int(raw.committed_kv_bytes),
            committed_aux_bytes=int(raw.committed_aux_bytes),
            transient_peak_bytes=int(raw.transient_peak_bytes),
            os_headroom_bytes=int(raw.os_headroom_bytes),
            bank_budget_bytes=int(raw.bank_budget_bytes),
            visibility_epoch=int(raw.visibility_epoch),
            cow_tail_bytes=int(raw.cow_tail_bytes),
            coarse_draft_vocab_bytes=int(raw.coarse_draft_vocab_bytes),
            gdn_undo_snapshot_bytes=int(raw.gdn_undo_snapshot_bytes),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "abi_version": ABI_VERSION,
            "bank_schema_version": int(self.bank_schema_version),
            "profile_digest": self.profile_digest,
            "storage_backend": self.storage_backend.name.lower(),
            "compute_mode": self.compute_mode.wire_name,
            "kv_layout": self.kv_layout.wire_name,
            "admitted": bool(self.admitted),
            "granted_lanes": int(self.granted_lanes),
            "granted_context_tokens": int(self.granted_context_tokens),
            "pre_reserved_pages": int(self.pre_reserved_pages),
            "cow_tail_pages": int(self.cow_tail_pages),
            "page_size_tokens": int(self.page_size_tokens),
            "total_ram_bytes": int(self.total_ram_bytes),
            "usable_engine_bytes": int(self.usable_engine_bytes),
            "resident_weights_bytes": int(self.resident_weights_bytes),
            "committed_kv_bytes": int(self.committed_kv_bytes),
            "committed_aux_bytes": int(self.committed_aux_bytes),
            "transient_peak_bytes": int(self.transient_peak_bytes),
            "os_headroom_bytes": int(self.os_headroom_bytes),
            "bank_budget_bytes": int(self.bank_budget_bytes),
            "visibility_epoch": int(self.visibility_epoch),
            "cow_tail_bytes": int(self.cow_tail_bytes),
            "coarse_draft_vocab_bytes": int(self.coarse_draft_vocab_bytes),
            "gdn_undo_snapshot_bytes": int(self.gdn_undo_snapshot_bytes),
            "total_committed_bytes": self.total_committed_bytes,
            "total_projected_peak_bytes": self.total_projected_peak_bytes,
        }


@dataclass(frozen=True)
class PhaseOperatorRecord:
    """Backend/codec/operator selection for one execution phase in C6."""

    phase: str
    backend: str
    codec: str
    operator: str

    def to_dict(self) -> dict[str, str]:
        return {
            "phase": self.phase,
            "backend": self.backend,
            "codec": self.codec,
            "operator": self.operator,
        }


def _parse_semver(version: str) -> tuple[int, int, int]:
    parts = [p for p in str(version or "0.0.0").strip().split(".")[:3]]
    nums: list[int] = []
    for part in parts:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 3:
        nums.append(0)
    return nums[0], nums[1], nums[2]


def compute_stage_native_pct(native: int, total: int) -> float | None:
    """Native share in ``[0.0, 100.0]`` for one stage, or ``None`` when ``total <= 0``."""
    denom = int(total)
    if denom <= 0:
        return None
    numer = max(0, min(int(native), denom))
    return (100.0 * float(numer)) / float(denom)


_NON_SPECULATIVE_MODES = frozenset({"", "off", "none", "ar", "false", "0"})


def _is_speculative_runtime(smode_runtime: Mapping[str, Any] | None) -> bool:
    """True when ``smode_runtime`` explicitly declares an active speculative mode."""
    if not isinstance(smode_runtime, Mapping) or "speculation_active" not in smode_runtime:
        return False
    raw = smode_runtime.get("speculation_active")
    if raw is None or raw is False:
        return False
    return str(raw).strip().lower() not in _NON_SPECULATIVE_MODES


def compute_native_round_pct(
    *,
    draft_native_rounds: int = 0,
    draft_total_rounds: int = 0,
    verify_native_rounds: int = 0,
    verify_total_rounds: int = 0,
    require_draft: bool = False,
) -> float | None:
    """Honest overall native round percentage (matches INTERFACE.md section 2).

    - When both draft and verify ran: ``min(draft_native_pct, verify_native_pct)``.
    - When ``require_draft=True`` (MTP / speculative mode) and draft has zero
      observations: ``None`` (never verify-only ``100.0``).
    - When ``require_draft=False`` and only verify ran (pure AR / non-speculative):
      ``verify_native_pct``.
    - Otherwise (zero verify denominator): ``None`` (JSON ``null``, never ``100.0``).
    """
    draft_pct = compute_stage_native_pct(draft_native_rounds, draft_total_rounds)
    verify_pct = compute_stage_native_pct(verify_native_rounds, verify_total_rounds)
    if draft_pct is not None and verify_pct is not None:
        return min(draft_pct, verify_pct)
    if verify_pct is not None and not require_draft:
        return verify_pct
    return None


def default_smode_runtime(
    compute_mode: ComputeMode | str | int | None = None,
    *,
    speculation_active: str | None = None,
    attention_quant_active: str | None = None,
    kv_quant_active: str = "off",
    ngram_table_active: str = "auto",
) -> dict[str, str]:
    """Canonical ``smode_runtime`` telemetry block for ``RuntimeReceipt``."""
    mode = parse_compute_mode(compute_mode)
    is_lossless = mode == ComputeMode.LOSSLESS
    return {
        "mode": mode.wire_name,
        "speculation_active": str(
            speculation_active if speculation_active is not None else ("mtp" if is_lossless else "auto")
        ),
        "attention_quant_active": str(
            attention_quant_active if attention_quant_active is not None else ("exact" if is_lossless else "auto")
        ),
        "kv_quant_active": str(kv_quant_active or "off"),
        "ngram_table_active": str(ngram_table_active or "auto"),
    }


@dataclass(frozen=True)
class RuntimeReceipt:
    """C6: Authoritative serving receipt for /health, logs, CLI, and App HUD."""

    engine_active: bool
    engine_version: str = "0.7.0"
    engine_api_version: int = NATIVE_API_VERSION
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    chip_tier: ChipTier = ChipTier.UNKNOWN
    profile_digest: str = ""
    phase_operators: tuple[PhaseOperatorRecord, ...] = ()
    total_rounds: int = 0
    native_rounds: int = 0
    prefill_native_steps: int | None = None
    prefill_total_steps: int = 0
    draft_native_rounds: int = 0
    draft_total_rounds: int = 0
    verify_native_rounds: int = 0
    verify_total_rounds: int = 0
    decline_counters: Mapping[str, int] = field(default_factory=dict)
    smode_runtime: Mapping[str, Any] = field(default_factory=dict)
    served_backends: tuple[str, ...] = ()
    admitted_bytes: int = 0
    actual_peak_bytes: int = 0
    prefix_matched_tokens: int = 0
    prefix_restored_tokens: int = 0
    prefix_recomputed_tokens: int = 0
    compile_count: int = 0
    rerecord_count: int = 0
    pipelines_created_while_serving: int = 0
    custom_metal_dispatches: int = 0
    mlx_recorded_dispatches: int = 0
    python_crossings: int = 0
    energy_source: EnergySource = EnergySource.UNAVAILABLE
    energy_joules: float | None = None
    # Serialized aggregate percentage recovered from 192B RuntimeReceiptABI
    # (which omits per-stage draft/verify counters). Ignored whenever stage
    # counters are populated.
    abi_native_round_pct: float | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_mode", parse_compute_mode(self.compute_mode))

    @property
    def prefill_native_pct(self) -> float | None:
        if self.prefill_native_steps is None:
            return None
        return compute_stage_native_pct(self.prefill_native_steps, self.prefill_total_steps)

    @property
    def draft_native_pct(self) -> float | None:
        return compute_stage_native_pct(self.draft_native_rounds, self.draft_total_rounds)

    @property
    def verify_native_pct(self) -> float | None:
        return compute_stage_native_pct(self.verify_native_rounds, self.verify_total_rounds)

    def _effective_smode_runtime(self) -> dict[str, Any]:
        smode_rt = default_smode_runtime(self.compute_mode)
        if self.smode_runtime:
            smode_rt.update({str(k): v for k, v in self.smode_runtime.items()})
        return smode_rt

    @property
    def native_round_pct(self) -> float | None:
        computed = compute_native_round_pct(
            draft_native_rounds=self.draft_native_rounds,
            draft_total_rounds=self.draft_total_rounds,
            verify_native_rounds=self.verify_native_rounds,
            verify_total_rounds=self.verify_total_rounds,
            require_draft=_is_speculative_runtime(self._effective_smode_runtime()),
        )
        if computed is not None:
            return computed
        if (
            self.draft_total_rounds == 0
            and self.verify_total_rounds == 0
            and self.abi_native_round_pct is not None
        ):
            val = float(self.abi_native_round_pct)
            if math.isfinite(val) and 0.0 <= val <= 100.0:
                return val
        return None

    @property
    def decline_count(self) -> int:
        return sum(max(0, int(v)) for v in self.decline_counters.values())

    @property
    def top_decline_reason(self) -> tuple[str, int]:
        if not self.decline_counters:
            return ("", 0)
        reason, count = max(
            ((str(k), max(0, int(v))) for k, v in self.decline_counters.items()),
            key=lambda kv: (kv[1], kv[0]),
        )
        return (reason, count) if count > 0 else ("", 0)

    def to_abi(self) -> RuntimeReceiptABI:
        major, minor, patch = _parse_semver(self.engine_version)
        top_reason, top_count = self.top_decline_reason
        reason_bytes = top_reason.encode("ascii", errors="replace")[: MAX_DECLINE_REASON_BYTES - 1]
        reason_code = stable_model_type_id(top_reason) if top_reason else 0
        energy_val = (
            float("nan")
            if self.energy_source == EnergySource.UNAVAILABLE or self.energy_joules is None
            else float(self.energy_joules)
        )
        round_pct_abi = (
            float("nan") if self.native_round_pct is None else float(self.native_round_pct)
        )
        return RuntimeReceiptABI(
            abi_version=ABI_VERSION,
            engine_api_version=int(self.engine_api_version),
            engine_active=1 if self.engine_active else 0,
            compute_mode=int(self.compute_mode),
            chip_tier=int(self.chip_tier),
            energy_source=int(self.energy_source),
            engine_version_major=major,
            engine_version_minor=minor,
            engine_version_patch=patch,
            native_round_pct=round_pct_abi,
            total_rounds=int(self.total_rounds),
            native_rounds=int(self.native_rounds),
            decline_count=self.decline_count,
            top_decline_reason_code=reason_code,
            top_decline_reason_count=top_count,
            admitted_bytes=int(self.admitted_bytes),
            actual_peak_bytes=int(self.actual_peak_bytes),
            prefix_matched_tokens=int(self.prefix_matched_tokens),
            prefix_restored_tokens=int(self.prefix_restored_tokens),
            prefix_recomputed_tokens=int(self.prefix_recomputed_tokens),
            compile_count=int(self.compile_count),
            rerecord_count=int(self.rerecord_count),
            pipelines_created_while_serving=int(self.pipelines_created_while_serving),
            custom_metal_dispatches=int(self.custom_metal_dispatches),
            mlx_recorded_dispatches=int(self.mlx_recorded_dispatches),
            python_crossings=int(self.python_crossings),
            energy_joules=energy_val,
            profile_digest=_digest_hex_to_array(self.profile_digest),
            top_decline_reason=reason_bytes,
        )

    @classmethod
    def from_abi(cls, raw: RuntimeReceiptABI) -> "RuntimeReceipt":
        reason_str = bytes(raw.top_decline_reason).split(b"\x00", 1)[0].decode("ascii", errors="replace")
        declines = {reason_str: int(raw.top_decline_reason_count)} if reason_str and raw.top_decline_reason_count > 0 else {}
        src = EnergySource(int(raw.energy_source))
        joules = None if (src == EnergySource.UNAVAILABLE or not math.isfinite(float(raw.energy_joules))) else float(raw.energy_joules)
        raw_pct = float(raw.native_round_pct)
        abi_pct = raw_pct if (math.isfinite(raw_pct) and 0.0 <= raw_pct <= 100.0) else None
        return cls(
            engine_active=bool(raw.engine_active),
            engine_version=f"{int(raw.engine_version_major)}.{int(raw.engine_version_minor)}.{int(raw.engine_version_patch)}",
            engine_api_version=int(raw.engine_api_version),
            compute_mode=ComputeMode(int(raw.compute_mode)),
            chip_tier=ChipTier(int(raw.chip_tier)),
            profile_digest=_digest_array_to_hex(raw.profile_digest),
            total_rounds=int(raw.total_rounds),
            native_rounds=int(raw.native_rounds),
            decline_counters=declines,
            admitted_bytes=int(raw.admitted_bytes),
            actual_peak_bytes=int(raw.actual_peak_bytes),
            prefix_matched_tokens=int(raw.prefix_matched_tokens),
            prefix_restored_tokens=int(raw.prefix_restored_tokens),
            prefix_recomputed_tokens=int(raw.prefix_recomputed_tokens),
            compile_count=int(raw.compile_count),
            rerecord_count=int(raw.rerecord_count),
            pipelines_created_while_serving=int(raw.pipelines_created_while_serving),
            custom_metal_dispatches=int(raw.custom_metal_dispatches),
            mlx_recorded_dispatches=int(raw.mlx_recorded_dispatches),
            python_crossings=int(raw.python_crossings),
            energy_source=src,
            energy_joules=joules,
            abi_native_round_pct=abi_pct,
        )

    def to_dict(self) -> dict[str, Any]:
        top_reason, top_count = self.top_decline_reason
        prefill_pct = self.prefill_native_pct
        draft_pct = self.draft_native_pct
        verify_pct = self.verify_native_pct
        round_pct = self.native_round_pct
        smode_rt = self._effective_smode_runtime()
        return {
            "abi_version": ABI_VERSION,
            "engine_active": bool(self.engine_active),
            "engine_version": self.engine_version,
            "engine_api_version": int(self.engine_api_version),
            "compute_mode": self.compute_mode.wire_name,
            "chip_tier": self.chip_tier.wire_name,
            "profile_digest": self.profile_digest,
            "phase_operators": [rec.to_dict() for rec in self.phase_operators],
            "prefill_native_steps": (
                None if self.prefill_native_steps is None else int(self.prefill_native_steps)
            ),
            "prefill_total_steps": int(self.prefill_total_steps),
            "prefill_native_pct": round(prefill_pct, 4) if prefill_pct is not None else None,
            "draft_native_rounds": int(self.draft_native_rounds),
            "draft_total_rounds": int(self.draft_total_rounds),
            "draft_native_pct": round(draft_pct, 4) if draft_pct is not None else None,
            "verify_native_rounds": int(self.verify_native_rounds),
            "verify_total_rounds": int(self.verify_total_rounds),
            "verify_native_pct": round(verify_pct, 4) if verify_pct is not None else None,
            "native_round_pct": round(round_pct, 4) if round_pct is not None else None,
            "total_rounds": int(self.total_rounds),
            "native_rounds": int(self.native_rounds),
            "decline_count": self.decline_count,
            "decline_counters": {str(k): int(v) for k, v in sorted(self.decline_counters.items())},
            "smode_runtime": smode_rt,
            "served_backends": [str(b) for b in self.served_backends],
            "top_decline_reason": top_reason or None,
            "top_decline_reason_count": top_count,
            "admitted_bytes": int(self.admitted_bytes),
            "actual_peak_bytes": int(self.actual_peak_bytes),
            "prefix_matched_tokens": int(self.prefix_matched_tokens),
            "prefix_restored_tokens": int(self.prefix_restored_tokens),
            "prefix_recomputed_tokens": int(self.prefix_recomputed_tokens),
            "compile_count": int(self.compile_count),
            "rerecord_count": int(self.rerecord_count),
            "pipelines_created_while_serving": int(self.pipelines_created_while_serving),
            "custom_metal_dispatches": int(self.custom_metal_dispatches),
            "mlx_recorded_dispatches": int(self.mlx_recorded_dispatches),
            "python_crossings": int(self.python_crossings),
            "energy_source": self.energy_source.wire_name,
            "energy_joules": self.energy_joules,
        }


__all__ = [
    "ABI_STRUCT_EXPECTED_SIZES",
    "ABI_VERSION",
    "AccessKind",
    "ActivationDtype",
    "AtomicPublicationEpochs",
    "BANK_SCHEMA_VERSION",
    "BufferExtent",
    "BufferExtentABI",
    "COMMIT_FLAG_ATOMIC_ALL_LEAVES",
    "COMMIT_FLAG_UNDO_REQUIRED",
    "ChipTier",
    "ComputeMode",
    "DecisionCommit",
    "DecisionCommitABI",
    "DispatchFlight",
    "DispatchFlightABI",
    "EnergySource",
    "ExecutionProfile",
    "ExecutionProfileABI",
    "FLIGHT_FLAG_ORDERED_SHARED_EVENT",
    "FLIGHT_FLAG_OWNS_MLX_REFS",
    "FLIGHT_FLAG_QUARANTINED_ON_ERROR",
    "FlightStatus",
    "KvLayout",
    "LAW_FLAG_FP64_CONFIRMED",
    "LAW_FLAG_FULL_TARGET_RESIDUAL",
    "LAW_FLAG_POINT_MASS_COPY",
    "LAW_FLAG_SELECTED_BEFORE_DRAW",
    "MAX_DECLINE_REASON_BYTES",
    "MAX_PATH_ROWS",
    "NATIVE_API_VERSION",
    "PROFILE_DIGEST_BYTES",
    "PROFILE_FLAG_COARSE_DRAFT_VOCAB",
    "PROFILE_FLAG_GDN_GATE_SILU",
    "PROFILE_FLAG_HAS_PLE",
    "PROFILE_FLAG_HAS_VISION_TOWER",
    "PROFILE_FLAG_MROPE_INTERLEAVED",
    "PROFILE_FLAG_TIE_WORD_EMBEDDINGS",
    "PhaseOperatorRecord",
    "ProposalLaw",
    "ProposalSource",
    "RngCounter",
    "RoundSlotInput",
    "RoundSlotInputABI",
    "RuntimeReceipt",
    "RuntimeReceiptABI",
    "SLOT_FLAG_HAS_GRAMMAR",
    "SLOT_FLAG_HAS_IMAGE_HISTORY",
    "SLOT_FLAG_HAS_STOP_STRINGS",
    "SLOT_FLAG_LOGPROBS_ENABLED",
    "SLOT_FLAG_LOOKUP_COPY_ACTIVE",
    "SLOT_FLAG_SAMPLED",
    "SLOT_FLAG_STEERING_ENABLED",
    "StopReason",
    "StorageAdmission",
    "StorageAdmissionABI",
    "StorageBackend",
    "WeightCodec",
    "abi_layout_manifest",
    "compute_native_round_pct",
    "compute_stage_native_pct",
    "default_smode_runtime",
    "parse_compute_mode",
    "parse_kv_layout",
    "stable_model_type_id",
]
