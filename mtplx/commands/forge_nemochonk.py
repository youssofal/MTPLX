"""Row-tiled streaming online-H32_in 3-tier forge for Mistral 5 Nano (NemoChonk).

Builds genuinely distinct, monotone 3-tier x 2-dtype packs from the pinned
``mistralai/NemoChonk-Nano-95B-A7B-Preview`` checkpoint while holding peak
forge RAM strictly below 4 GB and enforcing Law 1 (276-tensor Pixtral vision)
and disk-space safety (>= 60 GiB free floor):

- ``optimized-quality`` (63.29 GB BF16, plus FP16 M1-M2 sibling):
  Copy-on-write clone of unchanged publisher shards on APFS (47.92 GB base MXFP4
  experts + 1.88 GB built-in d=3 MTP + 3.34 GB 276-tensor BF16 Pixtral vision
  + 10.15 GB BF16/FP32 text trunk), plus optional DFlash2 sidecar linkage.
- ``optimized-speed`` (~59.3 GB BF16 / FP16 sibling):
  Keeps ALL 49.63 GB MXFP4 experts (base + MTP), ALL 276 Pixtral vision
  tensors, and BF16/FP16 ``tok_embeddings.weight`` intact; applies row-tiled
  online input-side ``H32_in`` (``W' = W R^T`` offline + ``R x`` online) at
  matched linear boundaries in 8-bit g64 (and supports exact Mistral MXFP8
  packing for the 112 ``qscale_weight``-paired trunk tensors: 2.61 GB -> 1.35 GB).
- ``bare-speed`` (~56.5 GB BF16 / FP16 sibling):
  Keeps ALL 49.63 GB MXFP4 experts and ALL 276 Pixtral vision tensors intact;
  applies row-tiled online ``H32_in`` 4-bit g64 on heavy dense trunk linears
  (GDP, DSA, dense FFN, shared experts, ``output.weight``), ``H32_in`` 8-bit g64
  on sensitive 768-dim latent bridges (``W_down``, ``W_up``), and plain unrotated
  row-tiled 8-bit g64 on ``tok_embeddings.weight``.

Online ``H32_in`` rotation boundaries:
- ALLOWED ONLY at matched linear inputs where ``R x`` is computed immediately
  before the linear projection (``GDP``/``DSA`` projections, dense FFN, shared
  experts, ``routed_expert_down_proj`` input, ``routed_expert_up_proj``
  post-latent-norm input, ``output.weight`` post-final-norm input).
- FORBIDDEN across ``ReLU^2``, ``conv4``, ``wide_residual``, ``LayerNorm`` /
  ``RMSNorm``, ``tok_embeddings.weight``, or into latent ``z`` / MXFP4 experts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Literal

import numpy as np

from mtplx.vision_graft import (
    NEMOCHONK_VISION_TENSOR_COUNT,
    VisionGraftError,
    _read_safetensors_header,
    expected_nemochonk_vision_keys,
    validate_nemochonk_vision_artifact,
)

SOURCE_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
SOURCE_REVISION = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"

HADAMARD_BLOCK_SIZE = 32
HADAMARD_SIGN_MODE = "sandwich"
DEFAULT_ROW_TILE = 4096
MAX_PEAK_WORKING_RAM_BYTES = 4 * 1024**3  # 4 GiB hard ceiling
MIN_FREE_DISK_GIB = 60.0
MIN_FREE_DISK_BYTES = int(MIN_FREE_DISK_GIB * (1024**3))
SHARD_TARGET_BYTES = 5 * 1000**3
_COPY_CHUNK_BYTES = 16 * 1024**2
_FP16_MAX_FINITE = 65504.0
_METADATA_SAFETY_MARGIN_BYTES = 64 * 1024 * 1024
_PER_TENSOR_HEADER_OVERHEAD_BYTES = 256
_NON_WEIGHT_SIDECAR_NAMES: tuple[str, ...] = (
    "params.json",
    "tekken.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "LICENSE.md",
)

RECIPES: tuple[str, ...] = ("bare-speed", "optimized-speed", "optimized-quality")
PRECISION_VARIANTS: tuple[str, ...] = ("bf16", "fp16")

RECIPE_DISPLAY_NAMES: dict[str, str] = {
    "bare-speed": "Bare Speed",
    "optimized-speed": "Optimized Speed",
    "optimized-quality": "Optimized Quality",
}

RECIPE_ALIASES: dict[str, str] = {
    "bare": "bare-speed",
    "bare-speed": "bare-speed",
    "bare_speed": "bare-speed",
    "speed": "optimized-speed",
    "opt-speed": "optimized-speed",
    "optimized-speed": "optimized-speed",
    "optimized_speed": "optimized-speed",
    "quality": "optimized-quality",
    "opt-quality": "optimized-quality",
    "optimized-quality": "optimized-quality",
    "optimized_quality": "optimized-quality",
}

_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

# Exact tensor name matchers for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
_EXPERT_RE = re.compile(r"^(?:layers|mtp_layers)\.\d+\.experts\.\d+\.")
_MTP_RE = re.compile(r"^(?:mtp_layers\.\d+\.|mtp_linear\.|mtp_norm(?:_e|_h)?\.)")
_VISION_PREFIXES = (
    "vision_encoder.",
    "vision_tower.",
    "model.vision_tower.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)

# Matched linear projections eligible for online input-side H32_in (W' = W R^T
# offline + R x online immediately before the linear matmul).
_ATTN_IN_LINEAR_RE = re.compile(
    r"^layers\.(\d+)\.attention\.(wq|wk|wv|wo_gate)\.weight$"
)
_ATTN_OUT_LINEAR_RE = re.compile(r"^layers\.(\d+)\.attention\.wo\.weight$")
_DSA_INDEXER_Q_RE = re.compile(r"^layers\.(\d+)\.attention\.indexer\.wq_b\.weight$")
_DENSE_FFN_W1_RE = re.compile(r"^layers\.(\d+)\.ffn\.ffn\.w1\.weight$")
_DENSE_FFN_W2_RE = re.compile(r"^layers\.(\d+)\.ffn\.ffn\.w2\.weight$")
_SHARED_W1_RE = re.compile(r"^layers\.(\d+)\.shared_experts\.w1\.weight$")
_SHARED_W2_RE = re.compile(r"^layers\.(\d+)\.shared_experts\.w2\.weight$")
_LATENT_DOWN_RE = re.compile(r"^layers\.(\d+)\.routed_expert_down_proj\.weight$")
_LATENT_UP_RE = re.compile(r"^layers\.(\d+)\.routed_expert_up_proj\.weight$")

# Explicit non-linear / structural / lookup tensors that MUST NEVER be rotated.
_FORBIDDEN_SUBSTRINGS = (
    "conv1d",
    "wide_residual",
    "_connection.",
    "shortcut_moe_reader",
    "_norm.",
    "norm.weight",
    "ln_pre.",
    "router_biases",
    ".gate.weight",
    ".decay.",
    ".w_beta.",
    ".w_decay.",
    "indexer.weights_proj",
    "indexer.wk.",
    "indexer.k_norm",
    "indexer.q_input_norm",
)

TensorCategory = Literal[
    "expert_mxfp4",
    "vision_pixtral",
    "mtp",
    "qscale_weight",
    "h32_linear_heavy",
    "h32_linear_latent",
    "h32_linear_output",
    "tok_embeddings",
    "structural_untouched",
]


@dataclass(frozen=True)
class TensorAction:
    """Planned per-tensor forge action for one source tensor."""

    key: str
    category: TensorCategory
    action: Literal[
        "copy_exact",
        "cast_fp16",
        "h32_affine",
        "plain_affine",
        "mxfp8_from_qscale",
        "drop_consumed_qscale",
    ]
    bits: int | None = None
    group_size: int | None = None
    hadamard_block: int | None = None
    sign_seed: str | None = None
    source_bytes: int = 0
    estimated_output_bytes: int = 0
    row_tiles: int = 1


@dataclass(frozen=True)
class ForgePlan:
    """Pure header-only forge plan (zero weight buffers allocated)."""

    source_dir: str
    output_dir: str
    recipe: str
    precision: str
    use_mxfp8_qscaled: bool
    row_tile: int
    dflash2_dir: str | None
    free_disk_bytes: int
    disk_floor_bytes: int
    staged_physical_output_bytes: int
    peak_spool_bytes: int
    metadata_bytes: int
    required_disk_bytes: int
    disk_ok: bool
    vision_tensors: int
    vision_verified: bool
    total_source_tensors: int
    total_source_bytes: int
    estimated_output_bytes: int
    estimated_peak_ram_bytes: int
    h32_rotated_count: int
    mxfp8_converted_count: int
    intact_expert_count: int
    intact_vision_count: int
    actions: tuple[TensorAction, ...] = field(default_factory=tuple)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "output_dir": self.output_dir,
            "recipe": self.recipe,
            "precision": self.precision,
            "use_mxfp8_qscaled": self.use_mxfp8_qscaled,
            "row_tile": self.row_tile,
            "dflash2_dir": self.dflash2_dir,
            "free_disk_gib": round(self.free_disk_bytes / (1024**3), 2),
            "disk_floor_gib": round(self.disk_floor_bytes / (1024**3), 2),
            "staged_physical_output_bytes": self.staged_physical_output_bytes,
            "peak_spool_bytes": self.peak_spool_bytes,
            "metadata_bytes": self.metadata_bytes,
            "required_disk_bytes": self.required_disk_bytes,
            "required_disk_gib": round(self.required_disk_bytes / (1024**3), 2),
            "disk_ok": self.disk_ok,
            "vision_tensors": self.vision_tensors,
            "vision_verified": self.vision_verified,
            "total_source_tensors": self.total_source_tensors,
            "total_source_bytes": self.total_source_bytes,
            "estimated_output_bytes": self.estimated_output_bytes,
            "estimated_peak_ram_bytes": self.estimated_peak_ram_bytes,
            "estimated_peak_ram_mib": round(self.estimated_peak_ram_bytes / (1024**2), 2),
            "h32_rotated_count": self.h32_rotated_count,
            "mxfp8_converted_count": self.mxfp8_converted_count,
            "intact_expert_count": self.intact_expert_count,
            "intact_vision_count": self.intact_vision_count,
        }


def normalize_recipe(recipe: str) -> str:
    key = str(recipe or "").strip().lower()
    resolved = RECIPE_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"Unknown Mistral 5 Nano recipe {recipe!r}; expected one of {RECIPES}"
        )
    return resolved


def normalize_precision(precision: str) -> str:
    key = str(precision or "bf16").strip().lower()
    if key not in PRECISION_VARIANTS:
        raise ValueError(
            f"Unknown precision {precision!r}; expected one of {PRECISION_VARIANTS}"
        )
    return key


def check_disk_space_floor(
    destination: Path | str,
    *,
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
) -> int:
    """Return free bytes on the destination volume; raise if below ``min_free_bytes``."""
    target = Path(destination).expanduser().resolve()
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    if usage.free < int(min_free_bytes):
        free_gib = usage.free / (1024**3)
        need_gib = int(min_free_bytes) / (1024**3)
        raise RuntimeError(
            f"Insufficient free disk space on {probe}: {free_gib:.1f} GiB free, "
            f"requires >= {need_gib:.1f} GiB before forging Mistral 5 Nano."
        )
    return int(usage.free)


def classify_nemochonk_tensor(key: str) -> tuple[TensorCategory, str | None]:
    """Classify a Mistral 5 Nano tensor and return ``(category, shared_sign_seed)``.

    Only matched linear inputs return ``h32_linear_*`` with a deterministic sign
    seed. Non-linear boundaries (``conv4``, ``wide_residual``, norms,
    ``tok_embeddings``), all MXFP4 experts (``*.experts.*``), all 276 Pixtral
    vision tensors, and MTP tensors NEVER receive ``H32_in`` rotation.
    """
    if _EXPERT_RE.match(key):
        return "expert_mxfp4", None
    if key.startswith(_VISION_PREFIXES):
        return "vision_pixtral", None
    if key.endswith(".qscale_weight"):
        return "qscale_weight", None
    if _MTP_RE.match(key):
        return "mtp", None
    if key == "tok_embeddings.weight":
        return "tok_embeddings", None
    if key == "output.weight":
        return "h32_linear_output", "nemochonk:h32:output"
    if any(marker in key for marker in _FORBIDDEN_SUBSTRINGS):
        return "structural_untouched", None

    m = _ATTN_IN_LINEAR_RE.match(key)
    if m:
        # wq/wk/wv/wo_gate share the post-attention_norm input vector x, so one
        # online R x transform feeds all four projections in the layer.
        return "h32_linear_heavy", f"nemochonk:h32:layers.{m.group(1)}.attention.in"
    m = _ATTN_OUT_LINEAR_RE.match(key)
    if m:
        return "h32_linear_heavy", f"nemochonk:h32:layers.{m.group(1)}.attention.wo"
    m = _DSA_INDEXER_Q_RE.match(key)
    if m:
        return "h32_linear_heavy", f"nemochonk:h32:layers.{m.group(1)}.attention.indexer.wq_b"
    m = _DENSE_FFN_W1_RE.match(key)
    if m:
        return "h32_linear_heavy", f"nemochonk:h32:layers.{m.group(1)}.ffn.w1"
    m = _DENSE_FFN_W2_RE.match(key)
    if m:
        # Online R x sits directly at w2's linear input AFTER ReLU^2, never across it.
        return "h32_linear_heavy", f"nemochonk:h32:layers.{m.group(1)}.ffn.w2"
    m = _SHARED_W1_RE.match(key)
    if m:
        return "h32_linear_heavy", f"nemochonk:h32:layers.{m.group(1)}.shared_experts.w1"
    m = _SHARED_W2_RE.match(key)
    if m:
        # Online R x sits directly at w2's linear input AFTER ReLU^2, never across it.
        return "h32_linear_heavy", f"nemochonk:h32:layers.{m.group(1)}.shared_experts.w2"
    m = _LATENT_DOWN_RE.match(key)
    if m:
        # Input-side H32_in on dim 3072 ONLY; latent z (768) stays unrotated.
        return "h32_linear_latent", f"nemochonk:h32:layers.{m.group(1)}.latent_down"
    m = _LATENT_UP_RE.match(key)
    if m:
        # Input-side H32_in on dim 768 AFTER routed_expert_norm ONLY.
        return "h32_linear_latent", f"nemochonk:h32:layers.{m.group(1)}.latent_up"
    return "structural_untouched", None


# ---------------------------------------------------------------------------
# Pure-CPU number format helpers (BF16 / FP16 / exact Mistral MXFP8 E4M3FN)
# ---------------------------------------------------------------------------


def bf16_bytes_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (np.asarray(raw_u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (round-to-nearest-even, uint16 bit pattern)."""
    words = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((words + np.uint32(0x7FFF) + ((words >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(
        np.uint16
    )


def f32_to_fp16_u16(values: np.ndarray) -> np.ndarray:
    clamped = np.clip(np.asarray(values, dtype=np.float32), -_FP16_MAX_FINITE, _FP16_MAX_FINITE)
    return clamped.astype(np.float16).view(np.uint16)


def _build_fp8_e4m3fn_table() -> np.ndarray:
    """Exact 127 positive FP8 E4M3FN magnitudes (codes 0..126; 127 is NaN)."""
    codes = np.arange(127, dtype=np.int32)
    exp = codes >> 3
    mant = codes & 7
    vals = np.where(
        exp == 0,
        (mant / 8.0) * (2.0**-6),
        (1.0 + mant / 8.0) * (2.0 ** (exp - 7)),
    )
    return vals.astype(np.float32)


_FP8_E4M3FN_POS = _build_fp8_e4m3fn_table()
_FP8_E4M3FN_MIDS = (0.5 * (_FP8_E4M3FN_POS[:-1] + _FP8_E4M3FN_POS[1:])).astype(np.float32)


def encode_ue8m0_from_f32(scales_f32: np.ndarray) -> np.ndarray:
    """Encode positive power-of-two (or arbitrary positive) scales to UE8M0 uint8."""
    s = np.asarray(scales_f32, dtype=np.float32)
    out = np.zeros(s.shape, dtype=np.uint8)
    pos = s > 0.0
    if np.any(pos):
        exp = np.rint(np.log2(s[pos])).astype(np.int32) + 127
        out[pos] = np.clip(exp, 0, 254).astype(np.uint8)
    return out


def decode_ue8m0_to_f32(scale_u8: np.ndarray) -> np.ndarray:
    u = np.asarray(scale_u8, dtype=np.uint8)
    out = np.zeros(u.shape, dtype=np.float32)
    nz = u > 0
    if np.any(nz):
        out[nz] = np.ldexp(np.ones(int(np.sum(nz)), dtype=np.float32), u[nz].astype(np.int32) - 127)
    return out


def quantize_mxfp8_from_qscale(
    w_f32: np.ndarray,
    qscale_f32: np.ndarray,
    *,
    block_size_in: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a ``qscale_weight``-paired BF16/F32 weight into exact Mistral MXFP8.

    ``w_f32`` has shape ``[N, K]`` and ``qscale_f32`` has shape
    ``[N, K // block_size_in]`` (``block_size_in = 32`` in ``params.json``).
    Returns ``(fp8_codes_u8 [N, K], weight_scale_ue8m0_u8 [N, K // 32])``.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    qs = np.asarray(qscale_f32, dtype=np.float32)
    if w.ndim != 2 or qs.ndim != 2:
        raise ValueError(f"Expected 2D weight and qscale, got {w.shape} and {qs.shape}")
    rows, cols = w.shape
    if cols % block_size_in != 0 or qs.shape != (rows, cols // block_size_in):
        raise ValueError(
            f"qscale shape {qs.shape} mismatches weight shape {w.shape} for block_size_in={block_size_in}"
        )
    scale_u8 = encode_ue8m0_from_f32(qs)
    eff_scale = decode_ue8m0_to_f32(scale_u8)
    blocks = w.reshape(rows, cols // block_size_in, block_size_in)
    safe_scale = np.where(eff_scale > 0.0, eff_scale, 1.0)[..., None]
    scaled = np.where(eff_scale[..., None] > 0.0, blocks / safe_scale, 0.0)
    sign_bit = (scaled < 0.0).astype(np.uint8) << np.uint8(7)
    mag = np.clip(np.abs(scaled), 0.0, float(_FP8_E4M3FN_POS[-1]))
    mag_idx = np.searchsorted(_FP8_E4M3FN_MIDS, mag).astype(np.uint8)
    # Zero never carries negative zero sign.
    fp8 = np.where(mag_idx == 0, np.uint8(0), sign_bit | mag_idx).reshape(rows, cols)
    return fp8, scale_u8


def dequantize_mxfp8(
    fp8_u8: np.ndarray,
    scale_u8: np.ndarray,
    *,
    block_size_in: int = 32,
) -> np.ndarray:
    """Inverse of :func:`quantize_mxfp8_from_qscale` in float32."""
    codes = np.asarray(fp8_u8, dtype=np.uint8)
    rows, cols = codes.shape
    sign = np.where((codes & np.uint8(0x80)) != 0, -1.0, 1.0).astype(np.float32)
    mag = _FP8_E4M3FN_POS[np.minimum(codes & np.uint8(0x7F), np.uint8(126))]
    vals = (sign * mag).reshape(rows, cols // block_size_in, block_size_in)
    eff_scale = decode_ue8m0_to_f32(scale_u8)[..., None]
    return (vals * eff_scale).reshape(rows, cols).astype(np.float32)


# ---------------------------------------------------------------------------
# Online-H32_in transform & row-tiled streaming quantizers (quant_hadamard.py)
# ---------------------------------------------------------------------------


def apply_online_h32_in_weight(
    w: Any,
    signs: Any,
    *,
    sign_mode: str = HADAMARD_SIGN_MODE,
    use_metal: bool = False,
) -> Any:
    """Compute offline rotated weight ``W' = W R^T`` along axis ``-1`` (block 32)."""
    import mlx.core as mx
    from mtplx.quant_hadamard import fwht_block

    stream_ctx = mx.default_device() if use_metal else mx.cpu
    with mx.stream(stream_ctx):
        arr = w if isinstance(w, mx.array) else mx.array(w)
        s_arr = signs if isinstance(signs, mx.array) else mx.array(signs)
        out = fwht_block(
            arr.astype(mx.float32),
            block_size=HADAMARD_BLOCK_SIZE,
            signs=s_arr,
            sign_mode=sign_mode,
            use_metal=use_metal,
        )
        mx.eval(out)
        return out


def apply_online_h32_in_activation(
    x: Any,
    signs: Any,
    *,
    sign_mode: str = HADAMARD_SIGN_MODE,
    use_metal: bool = False,
) -> Any:
    """Compute online rotated activation ``x' = R x`` along axis ``-1`` (block 32)."""
    import mlx.core as mx
    from mtplx.quant_hadamard import fwht_block

    stream_ctx = mx.default_device() if use_metal else mx.cpu
    with mx.stream(stream_ctx):
        arr = x if isinstance(x, mx.array) else mx.array(x)
        s_arr = signs if isinstance(signs, mx.array) else mx.array(signs)
        out = fwht_block(
            arr.astype(mx.float32),
            block_size=HADAMARD_BLOCK_SIZE,
            signs=s_arr,
            sign_mode=sign_mode,
            use_metal=use_metal,
        )
        mx.eval(out)
        return out


def _decode_source_tile_to_f32(tile: np.ndarray, src_dtype: str) -> np.ndarray:
    if src_dtype == "BF16":
        return bf16_bytes_to_f32(tile)
    if src_dtype == "F16":
        return tile.view(np.float16).astype(np.float32)
    return np.asarray(tile, dtype=np.float32)


def _encode_scale_u16(arr_mx: Any, scale_dtype: str) -> np.ndarray:
    import mlx.core as mx

    with mx.stream(mx.cpu):
        f32 = np.asarray(arr_mx.astype(mx.float32), dtype=np.float32)
    return f32_to_fp16_u16(f32) if scale_dtype == "fp16" else f32_to_bf16_u16(f32)


def row_tiled_hadamard_quantize_affine(
    src_array: np.ndarray,
    *,
    src_dtype: str = "F32",
    bits: int,
    group_size: int = 64,
    seed: int | str = 0,
    signs: Any | None = None,
    sign_mode: str = HADAMARD_SIGN_MODE,
    scale_dtype: str = "bf16",
    row_tile: int = DEFAULT_ROW_TILE,
    als_iters: int = 2,
    use_metal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Row-tiled online-``H32_in`` affine WLS quantizer keeping peak RAM < 4 GB.

    Processes ``src_array [rows, cols]`` in chunks of ``row_tile`` rows (e.g.
    4,096 rows on ``[262144, 3072]``), applying ``fwht_block(..., block_size=32)``
    and ``affine_wls_quantize`` tile by tile via ``mtplx.quant_hadamard``.
    Returns ``(q_weight_u32, scales_u16, biases_u16, signs_i8, stats)``.
    """
    import mlx.core as mx
    from mtplx.quant_hadamard import (
        affine_wls_quantize,
        fwht_block,
        make_incoherence_signs,
    )

    if src_array.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {src_array.shape}")
    rows, cols = int(src_array.shape[0]), int(src_array.shape[1])
    if cols % HADAMARD_BLOCK_SIZE != 0 or cols % int(group_size) != 0:
        raise ValueError(
            f"Input dim {cols} must be divisible by block_size={HADAMARD_BLOCK_SIZE} "
            f"and group_size={group_size}"
        )
    tile = max(1, int(row_tile))
    mx_scale_dtype = mx.float16 if scale_dtype == "fp16" else mx.bfloat16

    with mx.stream(mx.cpu if not use_metal else mx.default_device()):
        s_mx = (
            signs
            if isinstance(signs, mx.array)
            else (
                mx.array(signs, dtype=mx.int8)
                if signs is not None
                else make_incoherence_signs(cols, seed=seed, dtype=mx.int8)
            )
        )
        mx.eval(s_mx)
    signs_np = np.asarray(s_mx, dtype=np.int8).copy()

    packed_cols = (cols * int(bits)) // 32
    group_cols = cols // int(group_size)
    out_q = np.empty((rows, packed_cols), dtype=np.uint32)
    out_s = np.empty((rows, group_cols), dtype=np.uint16)
    out_b = np.empty((rows, group_cols), dtype=np.uint16)

    sq_err = 0.0
    sq_ref = 0.0
    n_tiles = 0
    stream_ctx = mx.default_device() if use_metal else mx.cpu
    for start in range(0, rows, tile):
        end = min(rows, start + tile)
        n_tiles += 1
        chunk_f32 = _decode_source_tile_to_f32(src_array[start:end], src_dtype)
        with mx.stream(stream_ctx):
            w_mx = mx.array(chunk_f32, dtype=mx.float32)
            w_rot = fwht_block(
                w_mx,
                block_size=HADAMARD_BLOCK_SIZE,
                signs=s_mx,
                sign_mode=sign_mode,
                use_metal=use_metal,
            )
            q_mx, s_tile_mx, b_tile_mx = affine_wls_quantize(
                w_rot,
                bits=int(bits),
                group_size=int(group_size),
                als_iters=int(als_iters),
                scale_dtype=mx_scale_dtype,
            )
            w_rec = mx.dequantize(
                q_mx,
                s_tile_mx,
                b_tile_mx,
                group_size=int(group_size),
                bits=int(bits),
                mode="affine",
            ).astype(mx.float32)
            diff = w_rec - w_rot
            err_sum = mx.sum(diff * diff)
            ref_sum = mx.sum(w_rot * w_rot)
            mx.eval(q_mx, s_tile_mx, b_tile_mx, err_sum, ref_sum)
            out_q[start:end] = np.asarray(q_mx, dtype=np.uint32)
            out_s[start:end] = _encode_scale_u16(s_tile_mx, scale_dtype)
            out_b[start:end] = _encode_scale_u16(b_tile_mx, scale_dtype)
            sq_err += float(err_sum)
            sq_ref += float(ref_sum)
            del w_mx, w_rot, q_mx, s_tile_mx, b_tile_mx, w_rec, diff
            if mx.metal.is_available():
                mx.clear_cache()

    rel_rms = math.sqrt(sq_err / sq_ref) if sq_ref > 0.0 else 0.0
    stats = {
        "rows": rows,
        "cols": cols,
        "row_tile": tile,
        "tiles_processed": n_tiles,
        "bits": int(bits),
        "group_size": int(group_size),
        "block_size": HADAMARD_BLOCK_SIZE,
        "sign_mode": sign_mode,
        "relative_rms_error": rel_rms,
    }
    return out_q, out_s, out_b, signs_np, stats


def row_tiled_plain_affine_quantize(
    src_array: np.ndarray,
    *,
    src_dtype: str = "F32",
    bits: int = 8,
    group_size: int = 64,
    scale_dtype: str = "bf16",
    row_tile: int = DEFAULT_ROW_TILE,
    als_iters: int = 1,
    use_metal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Unrotated row-tiled affine WLS quantizer (for ``tok_embeddings.weight``)."""
    import mlx.core as mx
    from mtplx.quant_hadamard import affine_wls_quantize

    if src_array.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {src_array.shape}")
    rows, cols = int(src_array.shape[0]), int(src_array.shape[1])
    if cols % int(group_size) != 0:
        raise ValueError(f"Input dim {cols} must be divisible by group_size={group_size}")
    tile = max(1, int(row_tile))
    mx_scale_dtype = mx.float16 if scale_dtype == "fp16" else mx.bfloat16

    packed_cols = (cols * int(bits)) // 32
    group_cols = cols // int(group_size)
    out_q = np.empty((rows, packed_cols), dtype=np.uint32)
    out_s = np.empty((rows, group_cols), dtype=np.uint16)
    out_b = np.empty((rows, group_cols), dtype=np.uint16)

    sq_err = 0.0
    sq_ref = 0.0
    n_tiles = 0
    stream_ctx = mx.default_device() if use_metal else mx.cpu
    for start in range(0, rows, tile):
        end = min(rows, start + tile)
        n_tiles += 1
        chunk_f32 = _decode_source_tile_to_f32(src_array[start:end], src_dtype)
        with mx.stream(stream_ctx):
            w_mx = mx.array(chunk_f32, dtype=mx.float32)
            q_mx, s_tile_mx, b_tile_mx = affine_wls_quantize(
                w_mx,
                bits=int(bits),
                group_size=int(group_size),
                als_iters=int(als_iters),
                scale_dtype=mx_scale_dtype,
            )
            w_rec = mx.dequantize(
                q_mx,
                s_tile_mx,
                b_tile_mx,
                group_size=int(group_size),
                bits=int(bits),
                mode="affine",
            ).astype(mx.float32)
            diff = w_rec - w_mx
            err_sum = mx.sum(diff * diff)
            ref_sum = mx.sum(w_mx * w_mx)
            mx.eval(q_mx, s_tile_mx, b_tile_mx, err_sum, ref_sum)
            out_q[start:end] = np.asarray(q_mx, dtype=np.uint32)
            out_s[start:end] = _encode_scale_u16(s_tile_mx, scale_dtype)
            out_b[start:end] = _encode_scale_u16(b_tile_mx, scale_dtype)
            sq_err += float(err_sum)
            sq_ref += float(ref_sum)
            del w_mx, q_mx, s_tile_mx, b_tile_mx, w_rec, diff
            if mx.metal.is_available():
                mx.clear_cache()

    rel_rms = math.sqrt(sq_err / sq_ref) if sq_ref > 0.0 else 0.0
    return out_q, out_s, out_b, {
        "rows": rows,
        "cols": cols,
        "row_tile": tile,
        "tiles_processed": n_tiles,
        "bits": int(bits),
        "group_size": int(group_size),
        "relative_rms_error": rel_rms,
    }


# ---------------------------------------------------------------------------
# Header-only planning & streaming safetensors emission
# ---------------------------------------------------------------------------


def _load_source_headers(source_dir: Path) -> tuple[dict[str, str], dict[str, tuple[int, dict[str, Any]]]]:
    """Read only index + safetensors JSON headers from ``source_dir``."""
    index_path = None
    for candidate in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        p = source_dir / candidate
        if p.is_file():
            index_path = p
            break
    if index_path is not None:
        raw_index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = {str(k): str(v) for k, v in (raw_index.get("weight_map") or {}).items()}
        shards = sorted(set(weight_map.values()))
        headers = {shard: _read_safetensors_header(source_dir / shard) for shard in shards}
        return weight_map, headers
    for single in ("model.safetensors", "consolidated.safetensors"):
        p = source_dir / single
        if p.is_file():
            hsize, header = _read_safetensors_header(p)
            weight_map = {str(k): single for k in header if k != "__metadata__"}
            return weight_map, {single: (hsize, header)}
    raise FileNotFoundError(
        f"{source_dir} has no safetensors index or consolidated safetensors file"
    )


def _tensor_nbytes(info: dict[str, Any]) -> int:
    offsets = info.get("data_offsets")
    if isinstance(offsets, list) and len(offsets) == 2:
        return int(offsets[1]) - int(offsets[0])
    dtype_bytes = _DTYPE_BYTES.get(str(info.get("dtype") or ""), 2)
    count = 1
    for dim in info.get("shape") or []:
        count *= int(dim)
    return count * dtype_bytes


def _estimate_affine_output_bytes(shape: list[int], bits: int, group_size: int, *, include_signs: bool) -> int:
    rows, cols = int(shape[0]), int(shape[1])
    q_bytes = rows * ((cols * bits) // 32) * 4
    sb_bytes = rows * (cols // group_size) * 2 * 2  # scales + biases in BF16/F16
    sign_bytes = cols if include_signs else 0
    return q_bytes + sb_bytes + sign_bytes


def _estimate_working_ram_bytes(shape: list[int], row_tile: int, action: str, bits: int | None, group_size: int | None) -> int:
    if len(shape) != 2:
        return 0
    rows, cols = int(shape[0]), int(shape[1])
    tile_r = min(rows, max(1, int(row_tile)))
    if action in ("h32_affine", "plain_affine") and bits and group_size:
        # One float32 working tile (src + rotated + recon + scratch ~ 4x) + output packed buffers.
        tile_work = tile_r * cols * 4 * 4
        out_buf = _estimate_affine_output_bytes(shape, bits, group_size, include_signs=(action == "h32_affine"))
        return tile_work + out_buf
    if action == "mxfp8_from_qscale":
        return tile_r * cols * 4 * 2 + rows * cols + (rows * cols) // 32
    if action == "cast_fp16":
        return tile_r * cols * 4 * 2 + tile_r * cols * 2
    return _COPY_CHUNK_BYTES


def _estimate_disk_requirements(
    source_dir: Path,
    actions: list[TensorAction],
    *,
    recipe: str,
    precision: str,
    min_free_disk_bytes: int,
) -> tuple[int, int, int, int]:
    """Compute ``(staged_physical_output, peak_spool, metadata, required_total)`` bytes.

    APFS-cloned ``optimized-quality`` BF16 excludes shared weight blocks from
    physical output and spool. A regular copy gets a separate space check.
    Physical writes simulate the exact
    per-shard spool flush boundary (``SHARD_TARGET_BYTES``) so peak temp space
    matches runtime execution.
    """
    clone_shards = recipe == "optimized-quality" and precision == "bf16"
    sidecar_bytes = 0
    for name in _NON_WEIGHT_SIDECAR_NAMES:
        candidate = source_dir / name
        if candidate.is_file():
            try:
                sidecar_bytes += int(candidate.stat().st_size)
            except OSError:
                pass
    index_bytes = 0
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_path = source_dir / idx_name
        if idx_path.is_file():
            try:
                index_bytes = int(idx_path.stat().st_size)
            except OSError:
                index_bytes = 0
            break
    emitted_tensors = sum(1 for act in actions if act.action != "drop_consumed_qscale")
    header_overhead = (
        0 if clone_shards else emitted_tensors * _PER_TENSOR_HEADER_OVERHEAD_BYTES
    )
    metadata_bytes = sidecar_bytes + max(index_bytes, header_overhead) + _METADATA_SAFETY_MARGIN_BYTES

    staged_physical_output_bytes = 0
    peak_spool_bytes = 0
    if not clone_shards:
        cur_shard_bytes = 0
        cur_shard_spool = 0
        for act in actions:
            if act.action == "drop_consumed_qscale":
                continue
            out_b = int(act.estimated_output_bytes)
            staged_physical_output_bytes += out_b
            if cur_shard_bytes > 0 and cur_shard_bytes + out_b > SHARD_TARGET_BYTES:
                if cur_shard_spool > peak_spool_bytes:
                    peak_spool_bytes = cur_shard_spool
                cur_shard_bytes = 0
                cur_shard_spool = 0
            cur_shard_bytes += out_b
            if act.action != "copy_exact":
                cur_shard_spool += out_b
        if cur_shard_spool > peak_spool_bytes:
            peak_spool_bytes = cur_shard_spool

    required_disk_bytes = (
        int(min_free_disk_bytes)
        + staged_physical_output_bytes
        + peak_spool_bytes
        + metadata_bytes
    )
    return (
        staged_physical_output_bytes,
        peak_spool_bytes,
        metadata_bytes,
        required_disk_bytes,
    )


def plan_nemochonk_forge(
    source_dir: Path | str,
    output_dir: Path | str,
    *,
    recipe: str = "optimized-quality",
    precision: str = "bf16",
    use_mxfp8_qscaled: bool = False,
    dflash2_dir: Path | str | None = None,
    row_tile: int = DEFAULT_ROW_TILE,
    min_free_disk_bytes: int = MIN_FREE_DISK_BYTES,
) -> ForgePlan:
    """Build a pure header-only forge plan without allocating any model weights."""
    src = Path(source_dir).expanduser().resolve()
    dst = Path(output_dir).expanduser()
    norm_recipe = normalize_recipe(recipe)
    norm_prec = normalize_precision(precision)
    tile = max(1, int(row_tile))

    # Law 1 fail-closed vision verification against the source checkpoint FIRST.
    vision_report = validate_nemochonk_vision_artifact(src)

    # Check free space on destination volume (does not write anything).
    probe = dst.resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_bytes = int(shutil.disk_usage(probe).free)

    weight_map, headers = _load_source_headers(src)
    qscale_parents: set[str] = set()
    for key in weight_map:
        if key.endswith(".qscale_weight"):
            qscale_parents.add(key[: -len(".qscale_weight")] + ".weight")

    actions: list[TensorAction] = []
    total_src_bytes = 0
    total_out_bytes = 0
    peak_ram = _COPY_CHUNK_BYTES
    h32_count = 0
    mxfp8_count = 0
    expert_count = 0
    vision_count = 0

    for key in sorted(weight_map):
        shard = weight_map[key]
        info = headers[shard][1].get(key)
        if not isinstance(info, dict):
            raise KeyError(f"Tensor {key} missing from shard header {shard}")
        src_dtype = str(info["dtype"])
        shape = [int(d) for d in info["shape"]]
        src_bytes = _tensor_nbytes(info)
        total_src_bytes += src_bytes
        category, sign_seed = classify_nemochonk_tensor(key)

        if category == "expert_mxfp4":
            expert_count += 1
            act = TensorAction(
                key=key,
                category=category,
                action="copy_exact",
                source_bytes=src_bytes,
                estimated_output_bytes=src_bytes,
            )
        elif category == "vision_pixtral":
            vision_count += 1
            act_kind: Literal["copy_exact", "cast_fp16"] = (
                "cast_fp16" if (norm_prec == "fp16" and src_dtype == "BF16") else "copy_exact"
            )
            act = TensorAction(
                key=key,
                category=category,
                action=act_kind,
                source_bytes=src_bytes,
                estimated_output_bytes=src_bytes,
            )
        elif norm_recipe == "optimized-quality":
            act_kind = (
                "cast_fp16" if (norm_prec == "fp16" and src_dtype == "BF16") else "copy_exact"
            )
            n_tiles = max(1, math.ceil(shape[0] / tile)) if (act_kind == "cast_fp16" and len(shape) == 2) else 1
            act = TensorAction(
                key=key,
                category=category,
                action=act_kind,
                source_bytes=src_bytes,
                estimated_output_bytes=src_bytes,
                row_tiles=n_tiles,
            )
        elif category == "qscale_weight":
            parent_weight = key[: -len(".qscale_weight")] + ".weight"
            parent_cat, _ = classify_nemochonk_tensor(parent_weight)
            # Consumed either by MXFP8 packing or by H32_in affine quantization of parent weight.
            consumed = (
                use_mxfp8_qscaled
                or parent_cat in ("h32_linear_heavy", "h32_linear_latent", "h32_linear_output")
            )
            act = TensorAction(
                key=key,
                category=category,
                action="drop_consumed_qscale" if consumed else "copy_exact",
                source_bytes=src_bytes,
                estimated_output_bytes=0 if consumed else src_bytes,
            )
        elif category == "mtp":
            if use_mxfp8_qscaled and key in qscale_parents and len(shape) == 2 and shape[1] % 32 == 0:
                mxfp8_count += 1
                out_b = shape[0] * shape[1] + (shape[0] * shape[1]) // 32
                act = TensorAction(
                    key=key,
                    category=category,
                    action="mxfp8_from_qscale",
                    bits=8,
                    group_size=32,
                    source_bytes=src_bytes,
                    estimated_output_bytes=out_b,
                    row_tiles=max(1, math.ceil(shape[0] / tile)),
                )
            else:
                act_kind = (
                    "cast_fp16" if (norm_prec == "fp16" and src_dtype == "BF16") else "copy_exact"
                )
                act = TensorAction(
                    key=key,
                    category=category,
                    action=act_kind,
                    source_bytes=src_bytes,
                    estimated_output_bytes=src_bytes,
                )
        elif category == "tok_embeddings":
            if norm_recipe == "bare-speed" and len(shape) == 2 and shape[1] % 64 == 0:
                out_b = _estimate_affine_output_bytes(shape, 8, 64, include_signs=False)
                act = TensorAction(
                    key=key,
                    category=category,
                    action="plain_affine",
                    bits=8,
                    group_size=64,
                    source_bytes=src_bytes,
                    estimated_output_bytes=out_b,
                    row_tiles=max(1, math.ceil(shape[0] / tile)),
                )
            else:
                act_kind = (
                    "cast_fp16" if (norm_prec == "fp16" and src_dtype == "BF16") else "copy_exact"
                )
                act = TensorAction(
                    key=key,
                    category=category,
                    action=act_kind,
                    source_bytes=src_bytes,
                    estimated_output_bytes=src_bytes,
                    row_tiles=max(1, math.ceil(shape[0] / tile)) if len(shape) == 2 else 1,
                )
        elif category in ("h32_linear_heavy", "h32_linear_latent", "h32_linear_output"):
            if (
                use_mxfp8_qscaled
                and norm_recipe == "optimized-speed"
                and key in qscale_parents
                and len(shape) == 2
                and shape[1] % 32 == 0
            ):
                mxfp8_count += 1
                out_b = shape[0] * shape[1] + (shape[0] * shape[1]) // 32
                act = TensorAction(
                    key=key,
                    category=category,
                    action="mxfp8_from_qscale",
                    bits=8,
                    group_size=32,
                    source_bytes=src_bytes,
                    estimated_output_bytes=out_b,
                    row_tiles=max(1, math.ceil(shape[0] / tile)),
                )
            elif len(shape) == 2 and shape[1] % HADAMARD_BLOCK_SIZE == 0 and shape[1] % 64 == 0:
                if norm_recipe == "bare-speed":
                    bits = 8 if category == "h32_linear_latent" else 4
                else:
                    bits = 8
                h32_count += 1
                out_b = _estimate_affine_output_bytes(shape, bits, 64, include_signs=True)
                act = TensorAction(
                    key=key,
                    category=category,
                    action="h32_affine",
                    bits=bits,
                    group_size=64,
                    hadamard_block=HADAMARD_BLOCK_SIZE,
                    sign_seed=sign_seed,
                    source_bytes=src_bytes,
                    estimated_output_bytes=out_b,
                    row_tiles=max(1, math.ceil(shape[0] / tile)),
                )
            else:
                act_kind = (
                    "cast_fp16" if (norm_prec == "fp16" and src_dtype == "BF16") else "copy_exact"
                )
                act = TensorAction(
                    key=key,
                    category=category,
                    action=act_kind,
                    source_bytes=src_bytes,
                    estimated_output_bytes=src_bytes,
                )
        else:
            act_kind = (
                "cast_fp16" if (norm_prec == "fp16" and src_dtype == "BF16") else "copy_exact"
            )
            act = TensorAction(
                key=key,
                category=category,
                action=act_kind,
                source_bytes=src_bytes,
                estimated_output_bytes=src_bytes,
            )

        total_out_bytes += act.estimated_output_bytes
        work_ram = _estimate_working_ram_bytes(shape, tile, act.action, act.bits, act.group_size)
        if work_ram > peak_ram:
            peak_ram = work_ram
        actions.append(act)

    if peak_ram >= MAX_PEAK_WORKING_RAM_BYTES:
        raise RuntimeError(
            f"Estimated peak forge working RAM {peak_ram / (1024**3):.2f} GiB "
            f"exceeds 4.0 GiB safety ceiling; reduce row_tile={tile}."
        )

    (
        staged_physical_output_bytes,
        peak_spool_bytes,
        metadata_bytes,
        required_disk_bytes,
    ) = _estimate_disk_requirements(
        src,
        actions,
        recipe=norm_recipe,
        precision=norm_prec,
        min_free_disk_bytes=int(min_free_disk_bytes),
    )
    disk_ok = free_bytes >= required_disk_bytes

    return ForgePlan(
        source_dir=str(src),
        output_dir=str(dst),
        recipe=norm_recipe,
        precision=norm_prec,
        use_mxfp8_qscaled=bool(use_mxfp8_qscaled),
        row_tile=tile,
        dflash2_dir=str(Path(dflash2_dir).expanduser().resolve()) if dflash2_dir else None,
        free_disk_bytes=free_bytes,
        disk_floor_bytes=int(min_free_disk_bytes),
        staged_physical_output_bytes=staged_physical_output_bytes,
        peak_spool_bytes=peak_spool_bytes,
        metadata_bytes=metadata_bytes,
        required_disk_bytes=required_disk_bytes,
        disk_ok=disk_ok,
        vision_tensors=int(vision_report["total_tensors"]),
        vision_verified=bool(vision_report["ok"]),
        total_source_tensors=len(actions),
        total_source_bytes=total_src_bytes,
        estimated_output_bytes=total_out_bytes,
        estimated_peak_ram_bytes=peak_ram,
        h32_rotated_count=h32_count,
        mxfp8_converted_count=mxfp8_count,
        intact_expert_count=expert_count,
        intact_vision_count=vision_count,
        actions=tuple(actions),
    )


def _write_safetensors_shard(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes | tuple[Path, int, int]]],
) -> None:
    """Write a safetensors shard streaming byte-range copies directly from disk."""
    header: dict[str, Any] = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for key, dtype, shape, payload in entries:
        length = payload[2] if isinstance(payload, tuple) else len(payload)
        header[key] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + length],
        }
        offset += length
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    open_handles: dict[Path, Any] = {}
    try:
        with tmp.open("wb") as out:
            out.write(struct.pack("<Q", len(encoded)))
            out.write(encoded)
            for _key, _dtype, _shape, payload in entries:
                if isinstance(payload, tuple):
                    src_file, src_off, src_len = payload
                    handle = open_handles.get(src_file)
                    if handle is None:
                        handle = src_file.open("rb")
                        open_handles[src_file] = handle
                    handle.seek(src_off)
                    remaining = src_len
                    while remaining > 0:
                        chunk = handle.read(min(_COPY_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise IOError(f"Unexpected EOF while copying from {src_file}")
                        out.write(chunk)
                        remaining -= len(chunk)
                else:
                    out.write(payload)
        os.replace(tmp, path)
    finally:
        for handle in open_handles.values():
            handle.close()
        if tmp.exists():
            tmp.unlink()


def _stage_reference_shard(src: Path, dst: Path, *, min_free_bytes: int) -> None:
    """Keep indexed files inside the pack, even when the source is an HF blob link."""
    src = src.resolve(strict=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        import ctypes

        # clonefile never silently falls back to a full copy on another volume.
        if ctypes.CDLL(None).clonefile(os.fsencode(src), os.fsencode(dst), 0) == 0:
            return
    check_disk_space_floor(dst.parent, min_free_bytes=min_free_bytes + src.stat().st_size)
    shutil.copy2(src, dst)


def _build_normalized_config(
    source_dir: Path,
    plan: ForgePlan,
    precision_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    raw_params: dict[str, Any] = {}
    params_path = source_dir / "params.json"
    if params_path.is_file():
        loaded = json.loads(params_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_params.update(loaded)
    config_path = source_dir / "config.json"
    if config_path.is_file():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_params.update(loaded)

    config = dict(raw_params)
    config.setdefault("model_type", "nemochonk")
    config.setdefault("architectures", ["NemoChonkForConditionalGeneration"])
    if "vision_encoder" in config and "vision_config" not in config:
        vcfg = dict(config["vision_encoder"])
        vcfg.setdefault("model_type", "pixtral")
        config["vision_config"] = vcfg
    if "dim" in config and "hidden_size" not in config:
        config["hidden_size"] = int(config["dim"])
    if "n_layers" in config and "num_hidden_layers" not in config:
        config["num_hidden_layers"] = int(config["n_layers"])
    if "n_heads" in config and "num_attention_heads" not in config:
        config["num_attention_heads"] = int(config["n_heads"])
    if "n_kv_heads" in config and "num_key_value_heads" not in config:
        config["num_key_value_heads"] = int(config["n_kv_heads"])

    if plan.h32_rotated_count > 0:
        config["hadamard"] = {
            "enabled": True,
            "block_size": HADAMARD_BLOCK_SIZE,
            "sign_mode": HADAMARD_SIGN_MODE,
            "signs_dtype": "int8",
            "signs_suffix": "hadamard_in_signs",
            "online_input_rotation": True,
        }
    if precision_map:
        config["mtplx_nemochonk_precision"] = precision_map
    config["mtplx_precision_variant"] = plan.precision
    return config


def _stage_dflash2_sidecar(
    dflash2_dir: Path,
    staged: Path,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    if not dflash2_dir.is_dir():
        raise FileNotFoundError(f"DFlash2 drafter directory not found: {dflash2_dir}")
    if not (dflash2_dir / "config.json").is_file():
        raise ValueError(f"DFlash2 drafter directory missing config.json: {dflash2_dir}")
    weight_files = sorted(dflash2_dir.glob("*.safetensors"))
    if not weight_files:
        raise ValueError(f"DFlash2 drafter directory has no .safetensors weights: {dflash2_dir}")
    resolved_repo = (repo_id or "").strip() or None
    resolved_rev = (revision or "").strip() or None
    if resolved_repo is None or resolved_rev is None:
        for meta_name in (".mtplx-source.json", "mtplx-pack.json"):
            meta_path = dflash2_dir / meta_name
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict):
                continue
            if resolved_repo is None:
                cand_repo = str(meta.get("repo_id") or meta.get("source") or "").strip()
                if cand_repo:
                    resolved_repo = cand_repo
            if resolved_rev is None:
                cand_rev = str(
                    meta.get("resolved_sha")
                    or meta.get("revision")
                    or meta.get("source_revision")
                    or ""
                ).strip()
                if cand_rev:
                    resolved_rev = cand_rev
    target_link = staged / "block_drafter"
    os.symlink(dflash2_dir.resolve(), target_link)
    out: dict[str, Any] = {
        "enabled": True,
        "source_dir": str(dflash2_dir.resolve()),
        "weight_bytes": sum(f.stat().st_size for f in weight_files),
    }
    if resolved_repo is not None:
        out["repo_id"] = resolved_repo
    if resolved_rev is not None:
        out["revision"] = resolved_rev
    return out


def _copy_non_weight_sidecars(source_dir: Path, staged: Path) -> None:
    for name in _NON_WEIGHT_SIDECAR_NAMES:
        src = source_dir / name
        if src.is_file():
            shutil.copy2(src, staged / name)


def forge_nemochonk_pack(
    source_dir: Path | str,
    output_dir: Path | str,
    *,
    recipe: str = "optimized-quality",
    precision: str = "bf16",
    use_mxfp8_qscaled: bool = False,
    dflash2_dir: Path | str | None = None,
    dflash2_repo: str | None = None,
    dflash2_revision: str | None = None,
    row_tile: int = DEFAULT_ROW_TILE,
    dry_run: bool = False,
    min_free_disk_bytes: int = MIN_FREE_DISK_BYTES,
    use_metal: bool = False,
) -> dict[str, Any]:
    """Forge a Mistral 5 Nano pack (``optimized-quality``, ``optimized-speed``, or ``bare-speed``).

    Runs disk floor preflight (``min_free_disk_bytes + staged physical output +
    peak per-shard spool + metadata`` unless ``dry_run=True``), fails
    closed on missing/corrupt Pixtral vision tensors (Law 1: 276 tensors),
    streams row-tiled online-``H32_in`` quantization with peak RAM < 4 GB and
    per-shard spool cleanup, and re-audits the forged pack fail-closed before
    atomic move into ``output_dir``.
    """
    plan = plan_nemochonk_forge(
        source_dir,
        output_dir,
        recipe=recipe,
        precision=precision,
        use_mxfp8_qscaled=use_mxfp8_qscaled,
        dflash2_dir=dflash2_dir,
        row_tile=row_tile,
        min_free_disk_bytes=min_free_disk_bytes,
    )
    if dry_run:
        return {
            "status": "dry-run",
            "plan": plan.to_summary_dict(),
        }

    check_disk_space_floor(output_dir, min_free_bytes=plan.required_disk_bytes)

    src = Path(plan.source_dir)
    dst = Path(output_dir).expanduser().absolute()
    if os.path.lexists(dst):
        raise FileExistsError(f"Destination already exists: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    weight_map, headers = _load_source_headers(src)
    scale_dtype_str = "F16" if plan.precision == "fp16" else "BF16"
    precision_map: dict[str, dict[str, Any]] = {}
    tensor_stats: dict[str, dict[str, Any]] = {}

    with TemporaryDirectory(dir=dst.parent, prefix=".nemochonk-stage-") as scratch:
        staged = Path(scratch) / "pack"
        staged.mkdir()
        _copy_non_weight_sidecars(src, staged)

        dflash2_meta = (
            _stage_dflash2_sidecar(
                Path(plan.dflash2_dir),
                staged,
                repo_id=dflash2_repo,
                revision=dflash2_revision,
            )
            if plan.dflash2_dir
            else None
        )

        # Optimized-Quality BF16 keeps the exact publisher bytes.
        if plan.recipe == "optimized-quality" and plan.precision == "bf16":
            shards = sorted(set(weight_map.values()))
            for shard in shards:
                _stage_reference_shard(src / shard, staged / shard, min_free_bytes=min_free_disk_bytes)
            out_weight_map = dict(weight_map)
            for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
                if (src / idx_name).is_file():
                    shutil.copy2(src / idx_name, staged / "model.safetensors.index.json")
                    break
            else:
                (staged / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {
                            "metadata": {"total_size": plan.total_source_bytes},
                            "weight_map": out_weight_map,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        else:
            # Streaming shard writer backed by a per-shard scratch spool file:
            # quantized and cast payloads spill directly to disk and each
            # shard's spool is deleted immediately after the shard finishes,
            # bounding both peak RAM (< 4 GB) and peak temp disk space.
            out_weight_map = {}
            shard_entries: list[tuple[str, str, list[int], bytes | tuple[Path, int, int]]] = []
            shard_bytes = 0
            shard_files: list[str] = []
            spool_path: Path | None = None
            spool_offset = 0
            spool_fh: Any | None = None

            def ensure_spool_open() -> tuple[Path, Any]:
                nonlocal spool_path, spool_fh, spool_offset
                if spool_fh is None:
                    spool_path = Path(scratch) / f"shard-{len(shard_files) + 1:05d}.spool"
                    spool_offset = 0
                    spool_fh = spool_path.open("wb")
                assert spool_path is not None
                return spool_path, spool_fh

            def spool_array(arr: np.ndarray) -> tuple[Path, int, int]:
                nonlocal spool_offset
                path_cur, fh = ensure_spool_open()
                start = spool_offset
                buf = memoryview(np.ascontiguousarray(arr)).cast("B")
                fh.write(buf)
                fh.flush()
                n = len(buf)
                spool_offset += n
                return (path_cur, start, n)

            def flush_shard() -> None:
                nonlocal shard_entries, shard_bytes, spool_fh, spool_path, spool_offset
                if not shard_entries:
                    return
                if spool_fh is not None:
                    spool_fh.flush()
                    spool_fh.close()
                    spool_fh = None
                idx = len(shard_files) + 1
                shard_name = f"model-{idx:05d}.safetensors"
                _write_safetensors_shard(staged / shard_name, shard_entries)
                for key_name, _dt, _sh, _pl in shard_entries:
                    out_weight_map[key_name] = shard_name
                shard_files.append(shard_name)
                shard_entries = []
                shard_bytes = 0
                spool_offset = 0
                if spool_path is not None:
                    try:
                        spool_path.unlink(missing_ok=True)
                    finally:
                        spool_path = None

            def ensure_shard_capacity(incoming_bytes: int) -> None:
                if shard_entries and shard_bytes + incoming_bytes > SHARD_TARGET_BYTES:
                    flush_shard()

            def add_entry(
                key_name: str,
                dtype_name: str,
                shape_list: list[int],
                payload: bytes | tuple[Path, int, int],
            ) -> None:
                nonlocal shard_bytes
                nbytes = payload[2] if isinstance(payload, tuple) else len(payload)
                shard_entries.append((key_name, dtype_name, shape_list, payload))
                shard_bytes += nbytes

            def memmap_tensor(key_name: str) -> tuple[np.ndarray, str]:
                shard_name = weight_map[key_name]
                hsize, hdr = headers[shard_name]
                info = hdr[key_name]
                dt = str(info["dtype"])
                sh = tuple(int(d) for d in info["shape"])
                off = 8 + hsize + int(info["data_offsets"][0])
                np_dt = {
                    "BF16": "<u2",
                    "F16": "<u2",
                    "F32": "<f4",
                    "U8": "u1",
                    "I8": "i1",
                    "U32": "<u4",
                }[dt]
                arr = np.memmap(src / shard_name, mode="r", dtype=np_dt, shape=sh, offset=off)
                return arr, dt

            try:
                for act in plan.actions:
                    if act.action == "drop_consumed_qscale":
                        continue
                    shard_name = weight_map[act.key]
                    hsize, hdr = headers[shard_name]
                    info = hdr[act.key]
                    src_dtype = str(info["dtype"])
                    shape = [int(d) for d in info["shape"]]
                    start_off = 8 + hsize + int(info["data_offsets"][0])
                    nbytes = int(info["data_offsets"][1]) - int(info["data_offsets"][0])

                    ensure_shard_capacity(int(act.estimated_output_bytes))

                    if act.action == "copy_exact":
                        add_entry(act.key, src_dtype, shape, (src / shard_name, start_off, nbytes))
                    elif act.action == "cast_fp16":
                        mm, _ = memmap_tensor(act.key)
                        if mm.ndim == 2 and mm.shape[0] > plan.row_tile:
                            path_cur, fh = ensure_spool_open()
                            sp_start = spool_offset
                            total_written_bytes = 0
                            for s_row in range(0, mm.shape[0], plan.row_tile):
                                e_row = min(mm.shape[0], s_row + plan.row_tile)
                                tile_u16 = f32_to_fp16_u16(bf16_bytes_to_f32(mm[s_row:e_row]))
                                buf = memoryview(np.ascontiguousarray(tile_u16)).cast("B")
                                fh.write(buf)
                                total_written_bytes += len(buf)
                            fh.flush()
                            spool_offset += total_written_bytes
                            add_entry(act.key, "F16", shape, (path_cur, sp_start, total_written_bytes))
                        else:
                            cast_u16 = f32_to_fp16_u16(bf16_bytes_to_f32(mm))
                            add_entry(act.key, "F16", shape, spool_array(cast_u16))
                            del cast_u16
                        del mm
                    elif act.action == "mxfp8_from_qscale":
                        qscale_key = act.key[: -len(".weight")] + ".qscale_weight"
                        mm_w, dt_w = memmap_tensor(act.key)
                        mm_qs, _ = memmap_tensor(qscale_key)
                        fp8_u8 = np.empty(mm_w.shape, dtype=np.uint8)
                        sc_u8 = np.empty((mm_w.shape[0], mm_w.shape[1] // 32), dtype=np.uint8)
                        for s_row in range(0, mm_w.shape[0], plan.row_tile):
                            e_row = min(mm_w.shape[0], s_row + plan.row_tile)
                            w_f32 = _decode_source_tile_to_f32(mm_w[s_row:e_row], dt_w)
                            fp8_t, sc_t = quantize_mxfp8_from_qscale(w_f32, mm_qs[s_row:e_row])
                            fp8_u8[s_row:e_row] = fp8_t
                            sc_u8[s_row:e_row] = sc_t
                        add_entry(act.key, "F8_E4M3", shape, spool_array(fp8_u8))
                        add_entry(
                            act.key[: -len(".weight")] + ".weight_scale",
                            "U8",
                            list(sc_u8.shape),
                            spool_array(sc_u8),
                        )
                        precision_map[act.key] = {
                            "mode": "mxfp8",
                            "bits": 8,
                            "group_size": 32,
                        }
                        del mm_w, mm_qs, fp8_u8, sc_u8
                    elif act.action == "h32_affine":
                        assert act.bits is not None and act.group_size is not None
                        mm_w, dt_w = memmap_tensor(act.key)
                        q_u32, sc_u16, bi_u16, signs_i8, stats = row_tiled_hadamard_quantize_affine(
                            mm_w,
                            src_dtype=dt_w,
                            bits=act.bits,
                            group_size=act.group_size,
                            seed=act.sign_seed or act.key,
                            sign_mode=HADAMARD_SIGN_MODE,
                            scale_dtype=plan.precision,
                            row_tile=plan.row_tile,
                            use_metal=use_metal,
                        )
                        stem = act.key[: -len(".weight")]
                        add_entry(act.key, "U32", list(q_u32.shape), spool_array(q_u32))
                        add_entry(
                            f"{stem}.scales",
                            scale_dtype_str,
                            list(sc_u16.shape),
                            spool_array(sc_u16),
                        )
                        add_entry(
                            f"{stem}.biases",
                            scale_dtype_str,
                            list(bi_u16.shape),
                            spool_array(bi_u16),
                        )
                        add_entry(
                            f"{stem}.hadamard_in_signs",
                            "I8",
                            list(signs_i8.shape),
                            spool_array(signs_i8),
                        )
                        precision_map[act.key] = {
                            "mode": "affine",
                            "bits": act.bits,
                            "group_size": act.group_size,
                            "hadamard_block": HADAMARD_BLOCK_SIZE,
                            "sign_mode": HADAMARD_SIGN_MODE,
                            "sign_seed": act.sign_seed or act.key,
                        }
                        tensor_stats[act.key] = stats
                        del mm_w, q_u32, sc_u16, bi_u16, signs_i8
                    elif act.action == "plain_affine":
                        assert act.bits is not None and act.group_size is not None
                        mm_w, dt_w = memmap_tensor(act.key)
                        q_u32, sc_u16, bi_u16, stats = row_tiled_plain_affine_quantize(
                            mm_w,
                            src_dtype=dt_w,
                            bits=act.bits,
                            group_size=act.group_size,
                            scale_dtype=plan.precision,
                            row_tile=plan.row_tile,
                            use_metal=use_metal,
                        )
                        stem = act.key[: -len(".weight")]
                        add_entry(act.key, "U32", list(q_u32.shape), spool_array(q_u32))
                        add_entry(
                            f"{stem}.scales",
                            scale_dtype_str,
                            list(sc_u16.shape),
                            spool_array(sc_u16),
                        )
                        add_entry(
                            f"{stem}.biases",
                            scale_dtype_str,
                            list(bi_u16.shape),
                            spool_array(bi_u16),
                        )
                        precision_map[act.key] = {
                            "mode": "affine",
                            "bits": act.bits,
                            "group_size": act.group_size,
                            "hadamard_block": None,
                        }
                        tensor_stats[act.key] = stats
                        del mm_w, q_u32, sc_u16, bi_u16

                flush_shard()
            finally:
                if spool_fh is not None:
                    spool_fh.close()
                if spool_path is not None:
                    spool_path.unlink(missing_ok=True)
            total_written = sum((staged / name).stat().st_size for name in shard_files)
            (staged / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": total_written},
                        "weight_map": out_weight_map,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

        config_payload = _build_normalized_config(src, plan, precision_map)
        (staged / "config.json").write_text(
            json.dumps(config_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Law 1 fail-closed post-forge vision audit BEFORE atomic move into dst.
        expected_vision_dtype = "F16" if plan.precision == "fp16" else "BF16"
        post_vision = validate_nemochonk_vision_artifact(
            staged,
            expected_dtype=expected_vision_dtype,
        )

        tier_label = RECIPE_DISPLAY_NAMES[plan.recipe]
        display_name = f"Mistral 5 Nano {tier_label}" + (
            " FP16" if plan.precision == "fp16" else ""
        )
        manifest = {
            "display_name": display_name,
            "family": "nemochonk",
            "recipe": plan.recipe,
            "precision_variant": plan.precision if plan.precision == "fp16" else None,
            "source": SOURCE_REPO,
            "source_revision": SOURCE_REVISION,
            "vision_tensors": post_vision["total_tensors"],
            "vision_dtypes": post_vision["dtypes"],
            "h32_rotated_tensors": plan.h32_rotated_count,
            "mxfp8_converted_tensors": plan.mxfp8_converted_count,
            "intact_expert_tensors": plan.intact_expert_count,
            "dflash2": dflash2_meta,
            "mtp": {"depth": 3, "n_layers": 1},
            "sampler": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005},
            "row_tile": plan.row_tile,
        }
        (staged / "mtplx-pack.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        del post_vision["target_dir"]  # the pack is published; this names a folder of the Mac that built it
        (staged / "vision-audit.json").write_text(
            json.dumps(post_vision, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.rename(staged, dst)

    return {
        "status": "forged",
        "output_dir": str(dst),
        "plan": plan.to_summary_dict(),
        "manifest": manifest,
        "vision_audit": post_vision,
        "quantized_tensors": len(tensor_stats),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mtplx-forge-nemochonk",
        description=(
            "Row-tiled streaming online-H32_in 3-tier forge for Mistral 5 Nano "
            "(NemoChonk-Nano-95B-A7B-Preview)."
        ),
    )
    parser.add_argument("--source", required=True, help="Path to local Mistral 5 Nano snapshot")
    parser.add_argument("--output", required=True, help="Destination directory for forged pack")
    parser.add_argument(
        "--recipe",
        default="optimized-quality",
        choices=RECIPES,
        help="Target tier (default: optimized-quality)",
    )
    parser.add_argument(
        "--precision",
        default="bf16",
        choices=PRECISION_VARIANTS,
        help="Float precision sibling: bf16 (M3-M5) or fp16 (M1-M2)",
    )
    parser.add_argument(
        "--use-mxfp8-qscaled",
        action="store_true",
        help="Pack the 112 qscale_weight-paired trunk tensors into exact Mistral MXFP8",
    )
    parser.add_argument(
        "--dflash2-source",
        default=None,
        help="Optional local DFlash2 drafter directory to link as block_drafter/",
    )
    parser.add_argument(
        "--dflash2-repo",
        default=None,
        help="Optional upstream DFlash2 repository ID recorded in mtplx-pack.json",
    )
    parser.add_argument(
        "--dflash2-revision",
        default=None,
        help="Optional upstream DFlash2 revision recorded in mtplx-pack.json",
    )
    parser.add_argument(
        "--row-tile",
        type=int,
        default=DEFAULT_ROW_TILE,
        help=f"Row tile size for streaming quantization (default: {DEFAULT_ROW_TILE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and verify headers/vision/disk floor without writing output files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    args = parser.parse_args(argv)
    result = forge_nemochonk_pack(
        args.source,
        args.output,
        recipe=args.recipe,
        precision=args.precision,
        use_mxfp8_qscaled=bool(args.use_mxfp8_qscaled),
        dflash2_dir=args.dflash2_source,
        dflash2_repo=args.dflash2_repo,
        dflash2_revision=args.dflash2_revision,
        row_tile=int(args.row_tile),
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        summary = result["plan"]
        print(
            f"[{result['status']}] Mistral 5 Nano {summary['recipe']} ({summary['precision']}): "
            f"{summary['total_source_tensors']} tensors, "
            f"vision={summary['vision_tensors']} (verified={summary['vision_verified']}), "
            f"H32_in={summary['h32_rotated_count']}, "
            f"peak_ram={summary['estimated_peak_ram_mib']:.1f} MiB, "
            f"need_disk={summary['required_disk_gib']:.1f} GiB, "
            f"free_disk={summary['free_disk_gib']:.1f} GiB"
        )
    return 0


__all__ = [
    "DEFAULT_ROW_TILE",
    "ForgePlan",
    "HADAMARD_BLOCK_SIZE",
    "HADAMARD_SIGN_MODE",
    "MAX_PEAK_WORKING_RAM_BYTES",
    "MIN_FREE_DISK_BYTES",
    "MIN_FREE_DISK_GIB",
    "PRECISION_VARIANTS",
    "RECIPES",
    "SOURCE_REPO",
    "SOURCE_REVISION",
    "TensorAction",
    "apply_online_h32_in_activation",
    "apply_online_h32_in_weight",
    "check_disk_space_floor",
    "classify_nemochonk_tensor",
    "dequantize_mxfp8",
    "forge_nemochonk_pack",
    "main",
    "normalize_precision",
    "normalize_recipe",
    "plan_nemochonk_forge",
    "quantize_mxfp8_from_qscale",
    "row_tiled_hadamard_quantize_affine",
    "row_tiled_plain_affine_quantize",
]


if __name__ == "__main__":
    raise SystemExit(main())
