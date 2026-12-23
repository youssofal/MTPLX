"""Shared official-model catalog with RAM-aware recommendation tiers.

SYNC PAIR: this module is the Python port of the macOS app's catalog and
feasibility policy. When editing either side, update the other in the same
change:

- apps/MTPLXApp/Sources/MTPLXAppCore/Models/MTPLXModelOption.swift
  (``officialCatalog``, ``recommendedCatalogIDs``/``recommendationIDs``)
- apps/MTPLXApp/Sources/MTPLXAppCore/Onboarding/ModelFeasibility.swift
  (``memorySafetyFactor``, ``downloadHeadroomGiB``, verdict rules)

The CLI previously picked default models from chip generation alone, which
offered a 27B download to 8 GB Macs. This catalog gives every surface the
same answer: which models exist, how much memory they peak at, and which
ones this machine should be offered.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from mtplx.hf_loader import _read_json_dict, cached_model_is_complete, model_library_roots

MEMORY_SAFETY_FACTOR = 1.5
# 4K-context peak on M5 Max, rounded up to the next 0.01 GiB.
_FOUR_B_V2_PEAK_GIB = 5.46
# `mtplx pull` needs the bytes still to download plus this headroom. Files land
# as `.incomplete` beside their final names and are renamed in place.
DOWNLOAD_HEADROOM_GIB = 5.0
# Bonsai 2 leads from this much RAM; its measured 8K-context peak is 11.80 GiB.
BONSAI_RECOMMENDATION_MIN_GIB = 16.0
# Inkling 2 Mini Bare Speed on 24 to 31 GiB Macs, directly after the tier's first
# pick. On (21 November, the lead's RC-B order). In a simulated 24 GiB envelope the
# memory plan serves a 24,576-token window, one in which every conversation can take
# its next turn (22 November: 32,768 refused a follow-up after its stream opened, and
# 28,672 a 4K tool result): a 20K prompt, turns of 532 and 3,729 new tokens, an
# image, a cold 24,369-token prompt and its turn, inside the 18 GiB engine budget
# (peak 17.92 GiB), no swap. A read there keeps one restore point instead of two.
# True is the whole switch (mirrors MTPLXModelOption.inklingTightMacOffer).
INKLING_TIGHT_MAC_OFFER = True
# The Inkling 2 Mini FP16 siblings on M1 and M2 Macs (32 GiB and up), in the places the
# modern tier gives the trio. On by the founder's order of 21 November (M1 and M2 are offered
# the FP16 packs); their FP16 numbers are checked on an M5 and the M1-M4 rehearsal switch,
# not yet on an M1 or M2 itself. True is the whole switch (mirrors
# MTPLXModelOption.inklingLegacyOffer).
INKLING_LEGACY_OFFER = True

MODERN_TIER = "modern"
LEGACY_TIER = "legacy"
INTEL_TIER = "intel"
UNKNOWN_TIER = "unknown"

_LEGACY_GENERATIONS = frozenset({"m1", "m2"})
_MODERN_GENERATIONS = frozenset({"m3", "m4", "m5", "m6"})

_QWEN35_4B_VISION_TENSORS = 297
_QWEN3_VL_VISION_TENSORS = 333
_GEMMA4_VISION_TENSORS = 356
_INKLING2_VISION_TENSORS = 422
_NEMOCHONK_VISION_TENSORS = 276
_VISION_BF16 = frozenset({"BF16"})
_VISION_F16 = frozenset({"F16"})

_NEMOCHONK_SOURCE = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


@dataclass(frozen=True)
class CatalogModel:
    """One official artifact, mirroring ``MTPLXModelOption`` in the app."""

    id: str
    display_name: str
    detail: str
    hf_model_id: str
    size_bytes: int
    peak_memory_gib: float
    recommended_tiers: frozenset[str]
    aliases: tuple[str, ...] = ()
    # Target-only AR model (no native MTP head); serve must use --no-mtp.
    ar_only: bool = False
    # Law 1 vision contract: whether this official pack must ship an intact
    # vision tower, plus its expected tensor count and allowed safetensors dtypes.
    vision_required: bool = False
    expected_vision_tensors: int | None = None
    expected_vision_dtypes: frozenset[str] = frozenset()
    # Optional separated resident memory budgets for packs with a streamable
    # n-gram sidecar (e.g. Qwen4-35B-A3B ~11.9 GiB table, Flash-Next ~32 GiB).
    # Keeps `peak_memory_gib` synced with Swift while letting 36 GB Macs safely
    # stream from SSD (~24 GiB resident) and 64+ GB Macs pin on GPU (~36 GiB).
    ssd_resident_memory_gib: float | None = None
    # A pack that can keep part of its experts on the SSD: (Mac memory in GB, about what
    # percent of its full speed it reaches there), from the smallest Mac that runs it to the
    # first that holds all of it. The engine decides the same way
    # (``memory_plan.nano_placement``; a test compares them).
    streamed_speed: tuple[tuple[int, int], ...] | None = None
    gpu_pinned_memory_gib: float | None = None
    # Speculative drafter metadata (e.g. Mistral 5 Nano built-in d=3 MTP + optional DFlash2).
    mtp_depth: int | None = None
    drafter_modes: tuple[str, ...] = ()
    default_drafter: str | None = None
    dflash2_repo_id: str | None = None
    dflash2_revision: str | None = None

    @property
    def supports_vision(self) -> bool:
        """Law 1 vision capability flag for this catalog pack."""
        return bool(self.vision_required)

    @property
    def download_gib(self) -> float:
        return self.size_bytes / 1_073_741_824.0

    @property
    def effective_resident_memory_gib(self) -> float:
        """The least memory the pack loads in (SSD-streamed where it can be)."""
        if self.streamed_speed is not None:
            return float(self.streamed_speed[0][0])
        if self.ssd_resident_memory_gib is not None:
            return float(self.ssd_resident_memory_gib)
        return float(self.peak_memory_gib)

    def resident_memory_gib(
        self,
        *,
        ngram_table: str = "auto",
        ram_gib: float | None = None,
    ) -> float:
        """Expected resident memory footprint for a given ``--ngram-table`` mode."""
        mode = str(ngram_table or "auto").strip().lower()
        if mode == "gpu" and self.gpu_pinned_memory_gib is not None:
            return float(self.gpu_pinned_memory_gib)
        if mode == "ssd" and self.ssd_resident_memory_gib is not None:
            return float(self.ssd_resident_memory_gib)
        if self.ssd_resident_memory_gib is not None and self.gpu_pinned_memory_gib is not None:
            chosen = recommended_ngram_table_mode(self, ram_gib=ram_gib)
            return float(
                self.gpu_pinned_memory_gib
                if chosen == "gpu"
                else self.ssd_resident_memory_gib
            )
        return float(self.peak_memory_gib)


OFFICIAL_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        id="qwen35-4b-optimized-speed-v2",
        display_name="Qwen 3.5 4B Optimized Speed V2",
        detail="Full BF16 vision and calibrated multi-token prediction.",
        hf_model_id="Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        size_bytes=4_521_313_534,
        peak_memory_gib=_FOUR_B_V2_PEAK_GIB,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            "qwen3.5-4b-mtplx-optimized-speed-v2",
            "mtplx-qwen35-4b-optimized-speed-v2",
            "mtplx-qwen35-4b-speed-v2",
            "Qwen3.5 4B Optimized Speed V2",
            "Qwen 3.5 4B Speed V2",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN35_4B_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen35-4b-optimized-speed-v2-fp16",
        display_name="Qwen 3.5 4B Optimized Speed V2 FP16",
        detail=(
            "Full FP16 vision and calibrated multi-token prediction. "
            "FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
        size_bytes=4_521_321_027,
        peak_memory_gib=_FOUR_B_V2_PEAK_GIB,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
            "qwen3.5-4b-mtplx-optimized-speed-v2-fp16",
            "mtplx-qwen35-4b-optimized-speed-v2-fp16",
            "mtplx-qwen35-4b-speed-v2-fp16",
            "Qwen3.5 4B Optimized Speed V2 FP16",
            "Qwen 3.5 4B Speed V2 FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN35_4B_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen35-4b-optimized-speed",
        display_name="Qwen 3.5 4B Optimized Speed",
        detail="4-bit quantization. Fastest fit for smaller Macs.",
        hf_model_id="Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed",
        size_bytes=3_234_536_770,
        peak_memory_gib=2.86,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen35-4b-optimized-speed",
            "mtplx-qwen35-4b-speed",
            "qwen3.5-4b-mtplx-optimized-speed",
            "Qwen3.5 4B Optimized Speed",
            "Qwen 3.5 4B",
            "Small Qwen",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN35_4B_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen35-4b-optimized-quality",
        display_name="Qwen 3.5 4B Optimized Quality",
        detail="8-bit quantization. Highest-fidelity 4B; 2x MTP multiplier.",
        hf_model_id="Youssofal/Qwen3.5-4B-MTPLX-Optimized-Quality",
        size_bytes=5_243_508_469,
        peak_memory_gib=4.75,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen35-4b-optimized-quality",
            "qwen3.5-4b-mtplx-optimized-quality",
            "Qwen3.5 4B Optimized Quality",
            "Qwen 3.5 4B Quality",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN35_4B_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    # MiMo V2.6 Qwen 9B (2026-09-23): Xiaomi's supervised fine-tune of Qwen3.5-9B
    # for agentic coding (XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B, MIT), packed like
    # the 6-bit 9B: 6-bit group-64 body, the Qwen3.5-9B MTP head and the vision
    # tower in BF16. The architecture is plain Qwen 3.5, so it takes the Qwen 3.5
    # contract, never the MiMo one. No FP16 sibling exists, so M1 and M2 are not
    # offered it. Mirrors MTPLXModelOption.officialCatalog.
    CatalogModel(
        id="mimo-v26-qwen-9b-optimized-speed",
        display_name="MiMo V2.6 Qwen 9B Optimized Speed",
        detail="6-bit quantization. Xiaomi's agentic coding distill of Qwen 3.5 9B.",
        hf_model_id="Youssofal/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed",
        # Published Hub bytes (2026-09-23). Same geometry and bytes as the 6-bit
        # 9B, so its peak carries over; measured 8.70 GiB at 15K tokens.
        size_bytes=8_695_113_783,
        peak_memory_gib=10.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-mimo-v26-qwen-9b-optimized-speed",
            "MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen35-9b-optimized-speed",
        display_name="Qwen 3.5 9B Optimized Speed",
        detail="6-bit quantization. Strong small-Mac speed pick.",
        hf_model_id="Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed",
        size_bytes=8_695_118_965,
        peak_memory_gib=10.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen35-9b-optimized-speed",
            "mtplx-qwen35-9b-speed-6bit",
            "Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI",
            "Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI",
            "Qwen 3.5 9B Speed 6-bit",
            "Qwen 3.5 9B Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen35-9b-optimized-speed-fp16",
        display_name="Qwen 3.5 9B Optimized Speed FP16",
        detail="FP16-friendly 9B speed artifact for M1 and M2 Macs.",
        hf_model_id="Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed-FP16",
        size_bytes=8_695_467_609,
        peak_memory_gib=10.5,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen35-9b-optimized-speed-fp16",
            "Qwen3.5 9B Optimized Speed FP16",
            "Qwen 3.5 9B Speed FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen38-27b-bare-speed",
        display_name="Qwen 3.8 27B Bare Speed",
        detail=(
            "Quickest burst chat speeds. Lower quality and slower on long "
            "coding tasks."
        ),
        hf_model_id="Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed",
        # Exact byte sum of the published HF repo files (2026-08-15 tree API;
        # three trunk shards + bf16 MTP sidecar + restored bf16 vision tower
        # (#263) + tokenizer + card).
        size_bytes=16_313_700_871,
        # Measured 2026-08-14: request-log MLX high-water 19.6 GiB during
        # quiet-window 2.4k-context serving (boot + Flappy arms + rung).
        peak_memory_gib=20.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen38-27b-bare-speed",
            "Qwen3.8 27B Bare Speed",
            "Qwen 3.8 Bare Speed",
            "Bare Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen38-27b-optimized-speed",
        display_name="Qwen 3.8 27B Optimized Speed",
        detail=(
            "4-bit dynamic quant. Great coding speeds and good quality."
        ),
        hf_model_id="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        # Exact byte sum of the published HF repo files (2026-08-15 tree API;
        # module_overrides recipe, 5.807 bits/weight, bf16 MTP sidecar,
        # restored bf16 vision tower (#263)).
        size_bytes=20_703_486_926,
        # Measured 2026-08-14: request-log MLX high-water 24.6 GiB during
        # quiet-window 2.4k-context serving (boot + Flappy arms + rung).
        peak_memory_gib=25.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen38-27b-optimized-speed",
            "Qwen3.8 27B Optimized Speed",
            "Qwen 3.8 Optimized Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen38-27b-optimized-quality",
        display_name="Qwen 3.8 27B Optimized Quality",
        detail=(
            "8-bit dynamic quant. Good coding speeds, closest to the original weights."
        ),
        hf_model_id="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
        # Exact byte sum of the published HF repo files (2026-08-15 tree API;
        # includes the restored bf16 vision tower, #263).
        size_bytes=29_972_714_046,
        # Measured 2026-08-14: request-log MLX high-water 32.9 GiB during
        # quiet-window 2.4k-context serving (boot + Flappy arms + rung).
        peak_memory_gib=33.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen38-27b-optimized-quality",
            "Qwen3.8 27B Optimized Quality",
            "Qwen 3.8 Optimized Quality",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    # Qwen 3.8 FP16 precision siblings (built 2026-08-15): the same quantized
    # packs byte for byte, every 16-bit tensor cast bf16 -> fp16, so M1 and M2
    # Macs (no native bf16) run the identical model at full speed. They are the
    # legacy (M1/M2) tier's face of the trio; the modern tier never sees them.
    CatalogModel(
        id="qwen38-27b-bare-speed-fp16",
        display_name="Qwen 3.8 27B Bare Speed FP16",
        detail=(
            "Quickest burst chat speeds. Lower quality and slower on long "
            "coding tasks. FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-FP16",
        # Exact byte sum of the published HF repo files (2026-08-15 tree API;
        # includes the restored bf16 vision tower, #263).
        size_bytes=16_314_267_110,
        # Same packs and tensor bytes as the parent; peak carried over.
        peak_memory_gib=20.0,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen38-27b-bare-speed-fp16",
            "Qwen3.8 27B Bare Speed FP16",
            "Qwen 3.8 Bare Speed FP16",
            "Bare Speed FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen38-27b-optimized-speed-fp16",
        display_name="Qwen 3.8 27B Optimized Speed FP16",
        detail=(
            "4-bit dynamic quant. Great coding speeds and good quality. "
            "FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
        # Exact byte sum of the published HF repo files (2026-08-15 tree API;
        # includes the restored bf16 vision tower, #263).
        size_bytes=20_704_053_825,
        # Same packs and tensor bytes as the parent; peak carried over.
        peak_memory_gib=25.0,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen38-27b-optimized-speed-fp16",
            "Qwen3.8 27B Optimized Speed FP16",
            "Qwen 3.8 Optimized Speed FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen38-27b-optimized-quality-fp16",
        display_name="Qwen 3.8 27B Optimized Quality FP16",
        detail=(
            "8-bit dynamic quant. Good coding speeds, closest to the original weights. "
            "FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16",
        # Exact byte sum of the published HF repo files (2026-08-15 tree API;
        # includes the restored bf16 vision tower, #263).
        size_bytes=29_973_282_261,
        # Same packs and tensor bytes as the parent; peak carried over.
        peak_memory_gib=33.0,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen38-27b-optimized-quality-fp16",
            "Qwen3.8 27B Optimized Quality FP16",
            "Qwen 3.8 Optimized Quality FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    # Qwen 4 35B-A3B (MTPLX 3): the released Qwen 4 mixture-of-experts trunk
    # (256 routed experts, 8 active), a qwen4_moe checkpoint with its MTP head,
    # the full BF16 vision tower and an n-gram table that streams from SSD.
    # Mirrors MTPLXModelOption.swift byte-for-byte.
    CatalogModel(
        id="qwen4-35b-a3b-bare-speed",
        display_name="Qwen 4 35B-A3B Bare Speed",
        detail=(
            "Quickest burst chat speeds. Lower quality and slower on long "
            "coding tasks."
        ),
        hf_model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
        # Promoted v6 Bare-Speed (+3dn8) exact staged HF repo bytes (2026-12-10).
        size_bytes=35_721_227_803,
        peak_memory_gib=36.0,
        ssd_resident_memory_gib=24.0,
        gpu_pinned_memory_gib=36.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen4-35b-a3b-bare-speed",
            "Qwen4 35B-A3B Bare Speed",
            "Qwen 4 Bare Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen4-35b-a3b-optimized-speed",
        display_name="Qwen 4 35B-A3B Optimized Speed",
        detail=(
            "4-bit dynamic quant. Great coding speeds and good quality."
        ),
        hf_model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
        # Promoted v6 Optimized-Speed exact staged HF repo bytes (2026-12-10).
        size_bytes=38_316_662_762,
        peak_memory_gib=48.0,
        ssd_resident_memory_gib=26.0,
        gpu_pinned_memory_gib=38.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen4-35b-a3b-optimized-speed",
            "Qwen4 35B-A3B Optimized Speed",
            "Qwen 4 Optimized Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen4-35b-a3b-optimized-quality",
        display_name="Qwen 4 35B-A3B Optimized Quality",
        detail=(
            "8-bit dynamic quant. Good coding speeds, closest to the original weights."
        ),
        hf_model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality",
        size_bytes=52_224_670_870,
        peak_memory_gib=64.0,
        # Measured M5 Max serving peak with SSD n-gram streaming + Lossless DFlash2: 43.0 GiB.
        ssd_resident_memory_gib=43.0,
        gpu_pinned_memory_gib=55.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen4-35b-a3b-optimized-quality",
            "Qwen4 35B-A3B Optimized Quality",
            "Qwen 4 Optimized Quality",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    # Qwen 4 35B-A3B FP16 precision siblings: the same quantized packs, every
    # 16-bit tensor cast bf16 -> fp16, so M1 and M2 Macs (no native bf16) run
    # the identical model. The legacy tier's face of the trio.
    CatalogModel(
        id="qwen4-35b-a3b-bare-speed-fp16",
        display_name="Qwen 4 35B-A3B Bare Speed FP16",
        detail=(
            "Quickest burst chat speeds. Lower quality and slower on long "
            "coding tasks. FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
        # Promoted v6 Bare-Speed (+3dn8) FP16 exact staged HF repo bytes (2026-12-10).
        size_bytes=35_721_228_165,
        peak_memory_gib=36.0,
        ssd_resident_memory_gib=24.0,
        gpu_pinned_memory_gib=36.0,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen4-35b-a3b-bare-speed-fp16",
            "Qwen4 35B-A3B Bare Speed FP16",
            "Qwen 4 Bare Speed FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen4-35b-a3b-optimized-speed-fp16",
        display_name="Qwen 4 35B-A3B Optimized Speed FP16",
        detail=(
            "4-bit dynamic quant. Great coding speeds and good quality. "
            "FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16",
        # Promoted v6 Optimized-Speed FP16 exact staged HF repo bytes (2026-12-10).
        size_bytes=38_316_662_310,
        peak_memory_gib=48.0,
        ssd_resident_memory_gib=26.0,
        gpu_pinned_memory_gib=38.0,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen4-35b-a3b-optimized-speed-fp16",
            "Qwen4 35B-A3B Optimized Speed FP16",
            "Qwen 4 Optimized Speed FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen4-35b-a3b-optimized-quality-fp16",
        display_name="Qwen 4 35B-A3B Optimized Quality FP16",
        detail=(
            "8-bit dynamic quant. Good coding speeds, closest to the original weights. "
            "FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16",
        size_bytes=52_224_677_192,
        peak_memory_gib=64.0,
        ssd_resident_memory_gib=43.0,
        gpu_pinned_memory_gib=55.0,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen4-35b-a3b-optimized-quality-fp16",
            "Qwen4 35B-A3B Optimized Quality FP16",
            "Qwen 4 Optimized Quality FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    # Qwen 3.8 Flash-Next (day-0 native, 2026-08-26): the 125B-A6B
    # Qwen4-generation preview (GDN hybrid MoE + Qwen Sparse Attention +
    # n-gram memory sidecar). The 32 GB n-gram table streams from SSD by
    # default, so resident peak is weights + MTP + working set, not the full
    # download size. Big-Mac exclusive: the peak-memory filter hides both
    # entries below ~96 GB unified memory. Mirrors MTPLXModelOption.
    CatalogModel(
        id="flash-next-bare-speed",
        display_name="Qwen 3.8 Flash-Next Bare Speed",
        detail="Flat 4-bit quantization. Quickest Flash-Next speeds for chat and coding.",
        hf_model_id="Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
        # Exact byte sum of the published HF repo (2026-08-28 audit); includes
        # the 32 GB SSD-streamed n-gram table and the vision tower.
        size_bytes=106_336_815_505,
        # Weights 72.6 GB + MTP 1.7 GB resident (n-gram on SSD) plus
        # KV/working headroom at the default profile.
        peak_memory_gib=78.0,
        ssd_resident_memory_gib=78.0,
        gpu_pinned_memory_gib=110.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-flash-next-bare-speed",
            "Qwen3.8 Flash-Next Bare Speed",
            "Flash-Next Bare Speed",
            "Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="flash-next-optimized-speed",
        display_name="Qwen 3.8 Flash-Next Optimized Speed",
        detail=(
            "Dynamic 4-bit quant with 8-bit attention. Higher quality and "
            "slightly slower."
        ),
        hf_model_id="Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
        # Exact byte sum of the published HF repo (2026-08-28 audit); includes
        # the 32 GB SSD-streamed n-gram table and the vision tower.
        size_bytes=115_061_256_248,
        # Weights 81.4 GB + MTP 1.7 GB resident (n-gram on SSD) plus
        # KV/working headroom at the default profile.
        peak_memory_gib=87.0,
        ssd_resident_memory_gib=87.0,
        gpu_pinned_memory_gib=119.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-flash-next-optimized-speed",
            "Qwen3.8 Flash-Next Optimized Speed",
            "Flash-Next Optimized Speed",
            "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="flash-next-optimized-quality",
        display_name="Qwen 3.8 Flash-Next Optimized Quality",
        detail="8-bit body and MTP head, BF16 structural tensors, and a 4-bit n-gram table. Higher-fidelity Flash-Next build.",
        hf_model_id="Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
        # Recipe: body/MTP 8-bit group 64, BF16 structural tensors, n-gram 4-bit group 32.
        # Planner need at 128K with the n-gram table streamed from SSD (calculated,
        # not yet measured on a 256 GB Mac).
        size_bytes=169_958_536_896,
        peak_memory_gib=136.4,
        ssd_resident_memory_gib=136.4,
        gpu_pinned_memory_gib=168.4,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-flash-next-optimized-quality",
            "Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
            "Flash-Next Optimized Quality",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="bonsai-2-27b-optimized-speed",
        display_name="Bonsai 2 27B Optimized Speed",
        detail="Prism ML ternary 27B model with vision and MTP. Compact weights for smaller Macs.",
        hf_model_id="Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
        # Published Hub bytes (2026-09-22) and the measured 8K context peak.
        size_bytes=8_847_918_956, peak_memory_gib=11.80,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-bonsai-2-27b-optimized-speed",
            "Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
            "Bonsai-3.8-27B-MTPLX-Optimized-Speed",
            "mtplx-bonsai-38-27b-optimized-speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="optimized-speed-v2",
        display_name="Qwen 3.6 27B Optimized Speed V2",
        detail=(
            "Much higher quality for coding. Dynamic 4-bit hybrid quantization "
            "keeps hand-tuned sensitive parts at up to 16-bit. Faster on long "
            "agent tasks, slightly larger, and a little slower for short chats."
        ),
        hf_model_id="Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
        size_bytes=20_808_943_860,
        peak_memory_gib=21.5,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen36-27b-optimized-speed-v2",
            "Qwen3.6 27B Optimized Speed V2",
            "Optimized Speed V2",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="optimized-speed",
        display_name="Qwen 3.6 27B Optimized Speed",
        detail="Smaller 4-bit model. A little faster for short chats.",
        hf_model_id="Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed",
        size_bytes=16_419_081_848,
        peak_memory_gib=17.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen36-27b-optimized-speed",
            "Qwen3.6 27B Optimized Speed",
            "Optimized Speed",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="optimized-speed-fp16",
        display_name="Qwen 3.6 27B Optimized Speed FP16",
        detail="FP16 speed artifact for M1 and M2 Macs.",
        hf_model_id="Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-FP16",
        # Exact sum of the published HF repo files (2026-07-03 audit); the
        # previous 16-GiB figure was a pre-publish estimate ~0.7 GiB high.
        size_bytes=16_419_644_386,
        peak_memory_gib=17.5,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen36-27b-optimized-speed-fp16",
            "Qwen3.6 27B Optimized Speed FP16",
            "Optimized Speed FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen36-35b-a3b-optimized-speed",
        display_name="Qwen 3.6 35B-A3B Optimized Speed",
        detail="4-bit quantization. Blazingly fast and quite smart.",
        hf_model_id="Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        size_bytes=21_014_908_552,
        peak_memory_gib=28.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen36-35b-a3b-optimized-speed",
            "Qwen3.6 35B-A3B Optimized Speed",
            "Qwen3.6 35B Speed",
            "Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            "Qwen3.6-35B-A3B-MTPLX-Official4-CyanKiwiMTP-CleanRecipe",
            "Qwen3.6-35B-A3B-MTPLX-Flat4-CyanKiwiMTP-ForgeRepairClean",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen36-35b-a3b-optimized-speed-fp16",
        display_name="Qwen 3.6 35B-A3B Optimized Speed FP16",
        detail="FP16-friendly 35B speed artifact for M1 and M2 Macs.",
        hf_model_id="Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16",
        size_bytes=21_016_116_514,
        peak_memory_gib=28.5,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen36-35b-a3b-optimized-speed-fp16",
            "Qwen3.6 35B-A3B Optimized Speed FP16",
            "Qwen3.6 35B Speed FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="qwen36-35b-a3b-optimized-balance",
        display_name="Qwen 3.6 35B-A3B Optimized Balance",
        detail="6-bit quantization. Stronger balance of speed and quality.",
        hf_model_id="Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
        size_bytes=29_671_037_163,
        peak_memory_gib=32.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen36-35b-a3b-optimized-balance",
            "Qwen3.6 35B-A3B Optimized Balance",
            "Qwen3.6 35B Balance",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="qwen36-35b-a3b-optimized-balance-fp16",
        display_name="Qwen 3.6 35B-A3B Optimized Balance FP16",
        detail="FP16-friendly 35B balance artifact for M1 and M2 Macs.",
        hf_model_id="Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance-FP16",
        size_bytes=29_672_249_554,
        peak_memory_gib=32.5,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen36-35b-a3b-optimized-balance-fp16",
            "Qwen3.6 35B-A3B Optimized Balance FP16",
            "Qwen3.6 35B Balance FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="gemma4-optimized-speed",
        display_name="Gemma 4 31B Optimized Speed",
        detail="High quality. Moderate speeds.",
        hf_model_id="Youssofal/Gemma4-MTPLX-Optimized-Speed",
        size_bytes=18_867_137_813,
        peak_memory_gib=18.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "Gemma4-MTPLX-Optimized-Speed",
            "Gemma4 Optimized Speed",
            "Gemma4 Speed",
            "gemma4-mtplx-optimized-speed",
            "mtplx/gemma4-mtplx-optimized-speed",
            "mtplx-gemma4-optimized-speed",
            "mtplx-gemma4-31b-assistant-mtp",
        ),
        # Law 1: Gemma 4 is a vision model; require target vision_config and
        # verified BF16 vision tower tensors before passing mtplx inspect.
        vision_required=True,
        expected_vision_tensors=_GEMMA4_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="optimized-quality",
        display_name="Qwen 3.6 27B Optimized Quality",
        detail="Maximum quality. Moderate speeds.",
        hf_model_id="Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality",
        size_bytes=30_016_961_495,
        peak_memory_gib=27.62,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-qwen36-27b-optimized-quality",
            "Qwen3.6 27B Optimized Quality",
            "Optimized Quality",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="optimized-quality-fp16",
        display_name="Qwen 3.6 27B Optimized Quality FP16",
        detail="FP16 quality artifact for M1 and M2 Macs.",
        hf_model_id="Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality-FP16",
        # Exact byte sum of the published HF repo files (2026-07-07 upload,
        # verified via the tree API).
        size_bytes=30_017_528_942,
        peak_memory_gib=28.12,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-qwen36-27b-optimized-quality-fp16",
            "Qwen3.6 27B Optimized Quality FP16",
            "Optimized Quality FP16",
        ),
        vision_required=True,
        expected_vision_tensors=_QWEN3_VL_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="laguna-s21-oq4e",
        display_name="Laguna S-2.1 (community oQ4e)",
        detail="Poolside coding model, mixed-precision 4-bit. AR-only (no MTP head yet).",
        hf_model_id="mlx-community/Laguna-S-2.1-oQ4e",
        size_bytes=64_129_781_104,
        peak_memory_gib=74.0,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-laguna-s21",
            "mtplx-laguna-s-2-1-4bit",
            "Laguna S-2.1",
            "Laguna-S-2.1-oQ4e",
        ),
        ar_only=True,
    ),
    CatalogModel(
        id="inkling2-mini-bare-speed",
        display_name="Inkling 2 Mini Bare Speed",
        detail="Fastest Inkling 2 Mini: 4-bit attention and output, with vision and speculative decoding.",
        hf_model_id="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        size_bytes=16_023_218_577,
        peak_memory_gib=18.21,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=("mtplx-inkling-2-mini-bare-speed", "Inkling 2 Mini Bare Speed", "MTPLX-Inkling-2-Mini-Bare-Speed", "Inkling-2-Mini-MTPLX-Bare-Speed"),
        vision_required=True,
        expected_vision_tensors=_INKLING2_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="inkling2-mini-optimized-speed",
        display_name="Inkling 2 Mini Optimized Speed",
        detail="Closer to the original weights: 8-bit attention, with vision and speculative decoding.",
        hf_model_id="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
        size_bytes=17_237_102_492,
        peak_memory_gib=19.92,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=("mtplx-inkling-2-mini-optimized-speed", "Inkling 2 Mini Optimized Speed", "MTPLX-Inkling-2-Mini-Optimized-Speed", "Inkling-2-Mini-MTPLX-Optimized-Speed"),
        vision_required=True,
        expected_vision_tensors=_INKLING2_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    CatalogModel(
        id="inkling2-mini-optimized-quality",
        display_name="Inkling 2 Mini Optimized Quality",
        detail="Original expert and attention weights, with vision and speculative decoding.",
        hf_model_id="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
        size_bytes=20_191_604_720,
        peak_memory_gib=23.52,
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=("mtplx-inkling-2-mini-optimized-quality", "Inkling 2 Mini", "MTPLX-Inkling-2-Mini-Optimized-Quality", "Inkling-2-Mini-MTPLX-Optimized-Quality"),
        vision_required=True,
        expected_vision_tensors=_INKLING2_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
    ),
    # FP16 siblings for M1 and M2 Macs, which have no native bfloat16: the same packs with every
    # BF16 tensor cast to FP16 (vision tower and drafter included) and every NVFP4 and 4-bit code
    # byte for byte; peak carried over from the parent (same tensor bytes). Recommended on the
    # legacy tier (INKLING_LEGACY_OFFER, on).
    CatalogModel(
        id="inkling2-mini-bare-speed-fp16",
        display_name="Inkling 2 Mini Bare Speed FP16",
        detail="Fastest Inkling 2 Mini: 4-bit attention and output, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
        hf_model_id="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-FP16",
        size_bytes=16_023_221_900,
        peak_memory_gib=18.21,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=("mtplx-inkling-2-mini-bare-speed-fp16", "Inkling 2 Mini Bare Speed FP16", "MTPLX-Inkling-2-Mini-Bare-Speed-FP16", "Inkling-2-Mini-MTPLX-Bare-Speed-FP16"),
        vision_required=True,
        expected_vision_tensors=_INKLING2_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="inkling2-mini-optimized-speed-fp16",
        display_name="Inkling 2 Mini Optimized Speed FP16",
        detail="Closer to the original weights: 8-bit attention, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
        hf_model_id="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-FP16",
        size_bytes=17_237_106_207,
        peak_memory_gib=19.92,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=("mtplx-inkling-2-mini-optimized-speed-fp16", "Inkling 2 Mini Optimized Speed FP16", "MTPLX-Inkling-2-Mini-Optimized-Speed-FP16", "Inkling-2-Mini-MTPLX-Optimized-Speed-FP16"),
        vision_required=True,
        expected_vision_tensors=_INKLING2_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
    CatalogModel(
        id="inkling2-mini-optimized-quality-fp16",
        display_name="Inkling 2 Mini Optimized Quality FP16",
        detail="Original expert and attention weights, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
        hf_model_id="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
        size_bytes=20_191_606_379,
        peak_memory_gib=23.52,
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=("mtplx-inkling-2-mini-optimized-quality-fp16", "Inkling 2 Mini Optimized Quality FP16", "MTPLX-Inkling-2-Mini-Optimized-Quality-FP16", "Inkling-2-Mini-MTPLX-Optimized-Quality-FP16"),
        vision_required=True,
        expected_vision_tensors=_INKLING2_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
    ),
)

# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, v3.3.0 parallel track):
# 3-tier x 2-dtype portfolio (Bare-Speed / Optimized-Speed / Optimized-Quality x BF16 / FP16)
# carrying all 276 Pixtral vision tensors (Law 1), intact 49.63 GB MXFP4 routed+MTP experts,
# online-H32_in dense trunk packs (Bare-Speed / Opt-Speed), built-in d=3 MTP, and optional
# DFlash2 drafter metadata. Kept beside OFFICIAL_CATALOG until v3.3.0 packs publish to HF.
# Mirrors MTPLXModelOption.nemochonkCatalog byte-for-byte.
NEMOCHONK_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        id="mistral5-nano-bare-speed",
        display_name="Mistral 5 Nano Bare Speed",
        detail=(
            "Fastest Mistral 5 Nano: online Hadamard 4-bit trunk, intact MXFP4 experts, "
            "276-tensor Pixtral vision, and d=3 MTP / DFlash2 drafting."
        ),
        hf_model_id="Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed",
        size_bytes=56_500_000_000,
        peak_memory_gib=56.0,
        streamed_speed=((36, 50), (48, 70), (64, 90), (96, 100)),
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-mistral5-nano-bare-speed",
            "Mistral 5 Nano Bare Speed",
            "Mistral-5-Nano-MTPLX-Bare-Speed",
            "nemochonk-nano-bare-speed",
        ),
        vision_required=True,
        expected_vision_tensors=_NEMOCHONK_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
        mtp_depth=3,
        drafter_modes=("mtp", "dflash2"),
        default_drafter="dflash2",
        dflash2_repo_id=None,
        dflash2_revision=None,
    ),
    CatalogModel(
        id="mistral5-nano-optimized-speed",
        display_name="Mistral 5 Nano Optimized Speed",
        detail=(
            "Balanced Mistral 5 Nano: online Hadamard 8-bit trunk, intact MXFP4 experts, "
            "276-tensor Pixtral vision, and d=3 MTP / DFlash2 drafting."
        ),
        hf_model_id="Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed",
        size_bytes=59_300_000_000,
        peak_memory_gib=60.0,
        streamed_speed=((36, 45), (48, 65), (64, 85), (96, 100)),
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-mistral5-nano-optimized-speed",
            "Mistral 5 Nano Optimized Speed",
            "Mistral-5-Nano-MTPLX-Optimized-Speed",
            "nemochonk-nano-optimized-speed",
        ),
        vision_required=True,
        expected_vision_tensors=_NEMOCHONK_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
        mtp_depth=3,
        drafter_modes=("mtp", "dflash2"),
        default_drafter="dflash2",
        dflash2_repo_id=None,
        dflash2_revision=None,
    ),
    CatalogModel(
        id="mistral5-nano-optimized-quality",
        display_name="Mistral 5 Nano Optimized Quality",
        detail=(
            "Reference Mistral 5 Nano: unchanged MXFP4 experts and BF16 trunk, "
            "276-tensor Pixtral vision, and d=3 MTP / DFlash2 drafting."
        ),
        hf_model_id="Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality",
        size_bytes=63_329_304_222,
        peak_memory_gib=66.0,
        streamed_speed=((48, 55), (64, 80), (96, 100)),
        recommended_tiers=frozenset({MODERN_TIER}),
        aliases=(
            "mtplx-mistral5-nano-optimized-quality",
            "Mistral 5 Nano Optimized Quality",
            "Mistral 5 Nano",
            "Mistral-5-Nano-MTPLX-Optimized-Quality",
            "nemochonk-nano-optimized-quality",
            "NemoChonk-Nano-95B-A7B-Preview",
        ),
        vision_required=True,
        expected_vision_tensors=_NEMOCHONK_VISION_TENSORS,
        expected_vision_dtypes=_VISION_BF16,
        mtp_depth=3,
        drafter_modes=("mtp", "dflash2"),
        default_drafter="dflash2",
        dflash2_repo_id=None,
        dflash2_revision=None,
    ),
    CatalogModel(
        id="mistral5-nano-bare-speed-fp16",
        display_name="Mistral 5 Nano Bare Speed FP16",
        detail=(
            "Fastest Mistral 5 Nano: online Hadamard 4-bit trunk, intact MXFP4 experts, "
            "276-tensor Pixtral vision, and d=3 MTP / DFlash2 drafting. FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed-FP16",
        size_bytes=56_500_000_000,
        peak_memory_gib=56.0,
        streamed_speed=((36, 50), (48, 70), (64, 90), (96, 100)),
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-mistral5-nano-bare-speed-fp16",
            "Mistral 5 Nano Bare Speed FP16",
            "Mistral-5-Nano-MTPLX-Bare-Speed-FP16",
            "nemochonk-nano-bare-speed-fp16",
        ),
        vision_required=True,
        expected_vision_tensors=_NEMOCHONK_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
        mtp_depth=3,
        drafter_modes=("mtp", "dflash2"),
        default_drafter="mtp",
        dflash2_repo_id=None,
        dflash2_revision=None,
    ),
    CatalogModel(
        id="mistral5-nano-optimized-speed-fp16",
        display_name="Mistral 5 Nano Optimized Speed FP16",
        detail=(
            "Balanced Mistral 5 Nano: online Hadamard 8-bit trunk, intact MXFP4 experts, "
            "276-tensor Pixtral vision, and d=3 MTP / DFlash2 drafting. FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed-FP16",
        size_bytes=59_300_000_000,
        peak_memory_gib=60.0,
        streamed_speed=((36, 45), (48, 65), (64, 85), (96, 100)),
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-mistral5-nano-optimized-speed-fp16",
            "Mistral 5 Nano Optimized Speed FP16",
            "Mistral-5-Nano-MTPLX-Optimized-Speed-FP16",
            "nemochonk-nano-optimized-speed-fp16",
        ),
        vision_required=True,
        expected_vision_tensors=_NEMOCHONK_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
        mtp_depth=3,
        drafter_modes=("mtp", "dflash2"),
        default_drafter="mtp",
        dflash2_repo_id=None,
        dflash2_revision=None,
    ),
    CatalogModel(
        id="mistral5-nano-optimized-quality-fp16",
        display_name="Mistral 5 Nano Optimized Quality FP16",
        detail=(
            "Reference Mistral 5 Nano: unchanged MXFP4 experts and FP16 trunk, "
            "276-tensor Pixtral vision, and d=3 MTP / DFlash2 drafting. FP16 build for M1 and M2 Macs."
        ),
        hf_model_id="Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality-FP16",
        size_bytes=63_329_304_222,
        peak_memory_gib=66.0,
        streamed_speed=((48, 55), (64, 80), (96, 100)),
        recommended_tiers=frozenset({LEGACY_TIER}),
        aliases=(
            "mtplx-mistral5-nano-optimized-quality-fp16",
            "Mistral 5 Nano Optimized Quality FP16",
            "Mistral-5-Nano-MTPLX-Optimized-Quality-FP16",
            "nemochonk-nano-optimized-quality-fp16",
        ),
        vision_required=True,
        expected_vision_tensors=_NEMOCHONK_VISION_TENSORS,
        expected_vision_dtypes=_VISION_F16,
        mtp_depth=3,
        drafter_modes=("mtp", "dflash2"),
        default_drafter="mtp",
        dflash2_repo_id=None,
        dflash2_revision=None,
    ),
)

ALL_CATALOG_MODELS: tuple[CatalogModel, ...] = OFFICIAL_CATALOG + NEMOCHONK_CATALOG

# Mirrors `modernTopRecommendationIDs` in MTPLXModelOption.swift: the
# fallback matrix when hardware is unknown.
_MODERN_TOP_RECOMMENDATION_IDS = (
    "qwen4-35b-a3b-optimized-quality",
    "qwen4-35b-a3b-optimized-speed",
    "qwen4-35b-a3b-bare-speed",
    "flash-next-optimized-speed",
    "flash-next-optimized-quality",
    "flash-next-bare-speed",
    "inkling2-mini-bare-speed",
    "inkling2-mini-optimized-speed",
    "inkling2-mini-optimized-quality",
    "qwen38-27b-optimized-speed",
    "qwen38-27b-bare-speed",
    "qwen38-27b-optimized-quality",
    "optimized-speed-v2",
    "optimized-speed",
    "optimized-quality",
    "qwen36-35b-a3b-optimized-speed",
    "qwen36-35b-a3b-optimized-balance",
    "gemma4-optimized-speed",
    "mimo-v26-qwen-9b-optimized-speed",
    "qwen35-9b-optimized-speed",
    "bonsai-2-27b-optimized-speed",
    "qwen35-4b-optimized-speed-v2",
    "qwen35-4b-optimized-speed",
    "qwen35-4b-optimized-quality",
)

# The 9B-class speed picks on modern chips. MiMo V2.6 Qwen 9B rides
# immediately ahead of the Qwen 3.5 9B wherever the 9B is offered, so it is a
# top onboarding suggestion (founder, 2026-09-23) without replacing any tier's
# first pick. Mirrors MTPLXModelOption.modernSmallIDs.
_MODERN_SMALL_IDS = (
    "mimo-v26-qwen-9b-optimized-speed",
    "qwen35-9b-optimized-speed",
)

# Inkling 2 Mini trio on modern chips (2.13): Bare Speed is the recommended
# pack. On 32 to 47 GiB Macs the trio rides directly after the tier's first
# pick (founder, 2026-11-21: recommend Bare Speed to 36 GB Macs), Bare Speed,
# then Optimized Speed, then Optimized Quality; the peak-memory filter drops a
# pack where it does not fit. From 48 GiB it keeps the family's slot near the
# end. From 24 to 31 GiB only Bare Speed, behind INKLING_TIGHT_MAC_OFFER (on).
# Mirrors MTPLXModelOption.inklingIDs.
_INKLING_IDS = (
    "inkling2-mini-bare-speed",
    "inkling2-mini-optimized-speed",
    "inkling2-mini-optimized-quality",
)

@dataclass(frozen=True)
class PackIdentity:
    """What a pack says about itself in its own ``mtplx-pack.json``."""

    source: str
    recipe: str
    precision_variant: str | None = None


_INKLING_SOURCE = "thinkingmachines/Inkling-2-Mini"

# A folder that carries an Inkling pack's name is taken for that pack only when
# its mtplx-pack.json says it is that build: the source, the recipe, and the
# FP16 siblings' precision variant. The Mac the packs were built on kept two
# research builds under the published repository names (20 November), and a
# name alone served them as the catalog pack. The upstream revision is not
# pinned: a pack rebuilt from new weights moves it, and an older app would then
# refuse the new download. Mirrors MTPLXModelOption.packIdentities.
PACK_IDENTITIES: dict[str, PackIdentity] = {
    "inkling2-mini-bare-speed": PackIdentity(_INKLING_SOURCE, "bare-speed"),
    "inkling2-mini-optimized-speed": PackIdentity(_INKLING_SOURCE, "speed"),
    "inkling2-mini-optimized-quality": PackIdentity(_INKLING_SOURCE, "quality"),
    "inkling2-mini-bare-speed-fp16": PackIdentity(_INKLING_SOURCE, "bare-speed", "fp16"),
    "inkling2-mini-optimized-speed-fp16": PackIdentity(_INKLING_SOURCE, "speed", "fp16"),
    "inkling2-mini-optimized-quality-fp16": PackIdentity(_INKLING_SOURCE, "quality", "fp16"),
}

NEMOCHONK_PACK_IDENTITIES: dict[str, PackIdentity] = {
    "mistral5-nano-bare-speed": PackIdentity(_NEMOCHONK_SOURCE, "bare-speed"),
    "mistral5-nano-optimized-speed": PackIdentity(_NEMOCHONK_SOURCE, "optimized-speed"),
    "mistral5-nano-optimized-quality": PackIdentity(_NEMOCHONK_SOURCE, "optimized-quality"),
    "mistral5-nano-bare-speed-fp16": PackIdentity(_NEMOCHONK_SOURCE, "bare-speed", "fp16"),
    "mistral5-nano-optimized-speed-fp16": PackIdentity(_NEMOCHONK_SOURCE, "optimized-speed", "fp16"),
    "mistral5-nano-optimized-quality-fp16": PackIdentity(_NEMOCHONK_SOURCE, "optimized-quality", "fp16"),
}


def _qwen35_4b_speed_v2_identity_problem(path: Path, pack: CatalogModel) -> str | None:
    """Exclude non-6-bit local builds (e.g. the 5-bit experiment at the same basename)."""

    runtime_path = path / "mtplx_runtime.json"
    config_path = path / "config.json"
    if not runtime_path.is_file() and not config_path.is_file():
        return None

    def field(data: object, *keys: str) -> object:
        for key in keys:
            if not isinstance(data, dict):
                return None
            data = data.get(key)
        return data

    config = _read_json_dict(config_path)
    runtime = _read_json_dict(runtime_path)
    widths = [
        field(runtime, "forge_provenance", "forge_recipe", "body_bits"),
        field(config, "mtplx_policy", "recipe", "body_bits"),
        *(field(section, key, "bits")
          for section in (config, field(config, "text_config"))
          for key in ("quantization", "quantization_config")),
    ]
    observed_bits = [value for value in widths if type(value) is int]
    wrong_bits = [bits for bits in observed_bits if bits != 6]
    if wrong_bits:
        return (
            f"its config/runtime recipe declares {wrong_bits[0]}-bit body weights, "
            f"not {pack.display_name}"
        )
    if not observed_bits:
        return (
            f"its config/runtime metadata does not declare the published recipe "
            f"for {pack.display_name}"
        )
    return None


_QWEN35_4B_SPEED_V2_IDS = frozenset(
    {
        "qwen35-4b-optimized-speed-v2",
        "qwen35-4b-optimized-speed-v2-fp16",
    }
)


def pack_identity_problem(path: str | Path, pack: CatalogModel) -> str | None:
    """Why the folder at ``path`` is not ``pack`` although it carries its name;
    None when it is, or when the catalog pins no identity for ``pack``."""

    if pack.id in _QWEN35_4B_SPEED_V2_IDS:
        return _qwen35_4b_speed_v2_identity_problem(Path(path), pack)
    expected = PACK_IDENTITIES.get(pack.id) or NEMOCHONK_PACK_IDENTITIES.get(pack.id)
    if expected is None:
        return None
    try:
        stamp = json.loads((Path(path) / "mtplx-pack.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"it has no readable mtplx-pack.json, so it cannot be shown to be {pack.display_name}"
    if not isinstance(stamp, dict):
        return f"its mtplx-pack.json is not a pack description, so it cannot be shown to be {pack.display_name}"
    found = PackIdentity(
        source=str(stamp.get("source") or ""),
        recipe=str(stamp.get("recipe") or ""),
        precision_variant=str(stamp.get("precision_variant") or "") or None,
    )
    if found == expected:
        return None
    built = str(stamp.get("display_name") or "").strip() or "another build"
    precision = f", {found.precision_variant}" if found.precision_variant else ""
    return f"its mtplx-pack.json says it is {built} (recipe {found.recipe or 'missing'}{precision}), not {pack.display_name}"


def catalog_model_for_repo(repo_id: str) -> CatalogModel | None:
    wanted = repo_id.strip().casefold()
    for model in ALL_CATALOG_MODELS:
        if model.hf_model_id.casefold() == wanted:
            return model
    return None


def resolve_pack_dflash2_spec(
    pack_dir: str | Path,
    catalog_model: CatalogModel | None = None,
) -> dict[str, str | None] | None:
    """Resolve optional DFlash2 drafter metadata from ``mtplx-pack.json`` or catalog."""
    stamp = _read_json_dict(Path(pack_dir) / "mtplx-pack.json")
    if isinstance(stamp, dict):
        dflash2 = stamp.get("dflash2")
        if isinstance(dflash2, dict):
            repo_id = str(dflash2.get("repo_id") or "").strip() or None
            revision = str(dflash2.get("revision") or "").strip() or None
            source_dir = str(dflash2.get("source_dir") or "").strip() or None
            if repo_id or source_dir:
                return {
                    "repo_id": repo_id,
                    "revision": revision,
                    "source_dir": source_dir,
                }
    if catalog_model is not None and catalog_model.dflash2_repo_id:
        return {
            "repo_id": catalog_model.dflash2_repo_id,
            "revision": catalog_model.dflash2_revision,
            "source_dir": None,
        }
    return None


def repo_folder_identity_problem(path: str | Path, repo_id: str) -> str | None:
    """:func:`pack_identity_problem` for the catalog pack published as ``repo_id``."""

    pack = catalog_model_for_repo(repo_id)
    return pack_identity_problem(path, pack) if pack is not None else None


# Qwen 4 35B-A3B trio (BF16 on M3-M6, FP16 siblings on M1-M2).
# With the ~11.9 GiB n-gram table streamed from SSD, Bare-Speed holds ~24 GiB
# resident so 36 GB Macs (27 GiB GPU working set) run comfortably without OOM/507
# and 32 GB Macs fit in tight SSD mode; 64+ GB Macs auto-pin the table on GPU.
_QWEN4_35B_IDS = (
    "qwen4-35b-a3b-optimized-speed",
    "qwen4-35b-a3b-bare-speed",
    "qwen4-35b-a3b-optimized-quality",
)

# Flash-Next options on modern chips; Optimized Speed and Quality lead from
# 256 GiB. Mirrors MTPLXModelOption.flashNextIDs.
_FLASH_NEXT_IDS = (
    "flash-next-bare-speed",
    "flash-next-optimized-speed",
    "flash-next-optimized-quality",
)


def recommended_ngram_table_mode(
    model: CatalogModel,
    *,
    ram_gib: float | None,
) -> str:
    """Resolve ``auto`` n-gram placement (``'gpu'`` or ``'ssd'``) for ``model``.

    Mirrors ``ple_gpu_resident.gpu_ple_admission_decision`` (75% Metal working
    set and 8-16 GiB scaled headroom, accounting for the ~3 GiB working/KV
    allowance already included in ``gpu_pinned_memory_gib``).
    """
    if model.gpu_pinned_memory_gib is None or model.ssd_resident_memory_gib is None:
        return "auto"
    if ram_gib is None or float(ram_gib) <= 0.0:
        return "ssd"
    total_gib = float(ram_gib)
    working_set_gib = total_gib * 0.75
    headroom_gib = min(16.0, max(8.0, total_gib / 8.0))
    weights_and_table_gib = max(0.0, float(model.gpu_pinned_memory_gib) - 3.0)
    if (weights_and_table_gib + headroom_gib) <= working_set_gib:
        return "gpu"
    return "ssd"


def catalog_model_with_id(model_id: str) -> CatalogModel | None:
    for model in ALL_CATALOG_MODELS:
        if model.id == model_id:
            return model
    return None


def _normalized(value: str) -> str:
    # Mirrors MTPLXModelOption.normalized: HF cache directory names use
    # `owner--repo`, which must compare equal to the `owner/repo` id.
    return value.strip().lower().replace("\\", "/").replace("--", "/")


def _canonical_hf_url_repo(text: str) -> str | None:
    import urllib.parse

    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.netloc.lower() not in {"huggingface.co", "www.huggingface.co"}:
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return None
    repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
    if not parts[0] or not repo:
        return None
    return f"{parts[0]}/{repo}"


_LOCAL_PATH_PREFIXES = frozenset({"models", "outputs", "RESEARCH:PLANS", "REFERENCES:TOOLS"})


def _is_qualified_repo_ref(text: str, folder: Path) -> bool:
    if folder.exists():
        return False
    if text.startswith(("/", "./", "../", "~")) or "\\" in text:
        return False
    if len(text) >= 2 and text[1] == ":" and text[0].isalpha():
        return False
    parts = [part for part in text.split("/") if part]
    if len(parts) != 2:
        return False
    owner, repo = parts
    if owner in {".", ".."} or repo in {".", ".."} or owner in _LOCAL_PATH_PREFIXES:
        return False
    return True


def _hf_cache_repo_id(text: str) -> str | None:
    """Extract ``owner/repo`` from an enclosing HF Hub ``models--<owner>--<repo>`` dir."""

    for part in Path(text).expanduser().parts:
        if part.startswith("models--"):
            rest = part[len("models--") :]
            if "--" in rest:
                owner, repo = rest.split("--", 1)
                if owner and repo:
                    return f"{owner}/{repo}"
    return None


def catalog_model_matching(ref: str | Path | None) -> CatalogModel | None:
    """Match a model reference (id, HF repo, HF URL, path, alias) to the catalog."""

    if ref is None:
        return None
    text = str(ref).strip()
    if not text:
        return None
    folder = Path(text).expanduser()
    url_repo = _canonical_hf_url_repo(text)
    if url_repo is not None:
        text = url_repo
        qualified_repo = True
    else:
        if "://" in text:
            return None
        qualified_repo = _is_qualified_repo_ref(text, folder)
    if not qualified_repo:
        cache_repo_id = _hf_cache_repo_id(text)
        if cache_repo_id is not None:
            norm_cache_repo = _normalized(cache_repo_id)
            for model in ALL_CATALOG_MODELS:
                if norm_cache_repo == _normalized(model.hf_model_id):
                    if folder.is_dir() and pack_identity_problem(folder, model):
                        continue
                    return model
            return None
    normalized = _normalized(text)
    basename = _normalized(Path(text).name)
    for model in ALL_CATALOG_MODELS:
        candidates = {
            _normalized(model.id),
            _normalized(model.display_name),
            _normalized(model.hf_model_id),
            *(_normalized(alias) for alias in model.aliases),
        }
        if qualified_repo:
            matched = normalized in candidates
        else:
            repo_basename = _normalized(model.hf_model_id.rsplit("/", 1)[-1])
            basename_candidates = candidates | {repo_basename}
            matched = normalized in candidates or basename in basename_candidates
        if matched:
            # A folder under a pack's name is that pack only if its metadata agrees.
            if folder.is_dir() and pack_identity_problem(folder, model):
                continue
            return model
    return None


def chip_tier_for_generation(generation: str | None) -> str:
    normalized = str(generation or "").strip().lower()
    if normalized in _LEGACY_GENERATIONS:
        return LEGACY_TIER
    if normalized in _MODERN_GENERATIONS:
        return MODERN_TIER
    if normalized == "intel":
        return INTEL_TIER
    return UNKNOWN_TIER


def recommended_catalog_ids(
    *,
    memory_gib: float | None,
    chip_tier: str,
) -> list[str]:
    """RAM-tiered recommendation order with V3 flagships first across all 13x2 tiers."""

    if chip_tier == INTEL_TIER:
        return []
    if chip_tier == LEGACY_TIER:
        small = ["qwen35-9b-optimized-speed-fp16"]
        speed27 = "optimized-speed-fp16"
        speed27_v2 = None
        speed35 = "qwen36-35b-a3b-optimized-speed-fp16"
        balance35 = "qwen36-35b-a3b-optimized-balance-fp16"
        quality27 = "optimized-quality-fp16"
        inkling_trio = (
            [f"{model_id}-fp16" for model_id in _INKLING_IDS]
            if INKLING_LEGACY_OFFER
            else []
        )
    else:
        small = list(_MODERN_SMALL_IDS)
        speed27 = "optimized-speed"
        speed27_v2 = "optimized-speed-v2"
        speed35 = "qwen36-35b-a3b-optimized-speed"
        balance35 = "qwen36-35b-a3b-optimized-balance"
        quality27 = "optimized-quality"
        inkling_trio = list(_INKLING_IDS)

    trio38 = [
        "qwen38-27b-optimized-speed",
        "qwen38-27b-bare-speed",
        "qwen38-27b-optimized-quality",
    ]
    trio4_35b = list(_QWEN4_35B_IDS)  # [opt-speed, bare-speed, opt-quality]
    if chip_tier == LEGACY_TIER:
        trio38 = [f"{model_id}-fp16" for model_id in trio38]
        trio4_35b = [f"{model_id}-fp16" for model_id in trio4_35b]
    qwen4_opt_s, qwen4_bare, qwen4_opt_q = trio4_35b

    # Keep the smaller pack first on tight Macs (< 8.19 GiB comfortable floor).
    tiny_v2 = (
        "qwen35-4b-optimized-speed-v2-fp16"
        if chip_tier == LEGACY_TIER
        else "qwen35-4b-optimized-speed-v2"
    )
    tiny_ids = ["qwen35-4b-optimized-speed", "qwen35-4b-optimized-quality"]
    tight = memory_gib is not None and 0 < memory_gib < _FOUR_B_V2_PEAK_GIB * MEMORY_SAFETY_FACTOR
    tiny_ids.insert(1 if tight else 0, tiny_v2)

    if memory_gib is None or memory_gib <= 0:
        if chip_tier == LEGACY_TIER:
            return [
                qwen4_opt_q,
                qwen4_opt_s,
                qwen4_bare,
                *inkling_trio,
                *trio38,
                speed27,
                quality27,
                speed35,
                balance35,
                "gemma4-optimized-speed",
                *small,
                *tiny_ids,
            ]
        return list(_MODERN_TOP_RECOMMENDATION_IDS)

    if memory_gib < 16:
        return list(tiny_ids)

    if memory_gib < 24:
        if chip_tier == LEGACY_TIER:
            return [*small, *tiny_ids]
        return [*small, "bonsai-2-27b-optimized-speed", *tiny_ids]

    if memory_gib < 32:
        inkling_24 = (
            [inkling_trio[0]]
            if (INKLING_TIGHT_MAC_OFFER and inkling_trio)
            else []
        )
        if chip_tier == LEGACY_TIER:
            return [*inkling_24, *small, *tiny_ids]
        return [*inkling_24, *small, "bonsai-2-27b-optimized-speed", *tiny_ids]

    if memory_gib < 48:
        # 32 GB: Inkling 2 Mini Bare-Speed #1, then Qwen 3.8 27B Opt-Speed, with
        #        Qwen4-35B Bare-Speed right below Inkling/27B as an honest tight fit
        #        (24 GiB SSD resident <= 32 GiB < 36 GiB comfortable floor).
        # 36 GB: Qwen4-35B Bare-Speed #1 (fits 36 GB w/ 77K ctx via SSD n-gram),
        #        then Inkling 2 Mini Bare-Speed, then Qwen 3.8 27B Opt-Speed.
        lead_qwen4 = [qwen4_bare] if memory_gib >= 36 else []
        tight_qwen4 = [qwen4_bare] if memory_gib < 36 else []
        lead_inkling = [inkling_trio[0]] if inkling_trio else []
        rest_inkling = inkling_trio[1:] if inkling_trio else []
        if speed27_v2 is None:
            return [
                *lead_qwen4,
                *lead_inkling,
                trio38[0],
                *rest_inkling,
                *trio38[1:],
                *tight_qwen4,
                *small,
                speed27,
                "gemma4-optimized-speed",
                speed35,
                quality27,
                *tiny_ids,
            ]
        return [
            *lead_qwen4,
            *lead_inkling,
            trio38[0],
            *rest_inkling,
            *trio38[1:],
            *tight_qwen4,
            speed27_v2,
            speed27,
            *small,
            "gemma4-optimized-speed",
            speed35,
            quality27,
            "bonsai-2-27b-optimized-speed",
            *tiny_ids,
        ]

    # 48+ GiB: Qwen4-35B leads every tier (Opt-Speed at 48-64 GB, where 64 GB
    # keeps 48 GiB usable GPU RAM so 43 GiB Opt-Quality is a tight fit;
    # Opt-Quality leads from 96+ GB), with Flash-Next joining on modern M3-M5
    # Macs from 96 GiB and pairing right beside Qwen4-35B Opt-Quality from 192 GiB.
    tail_common = [
        *inkling_trio,
        *trio38,
        *([speed27_v2] if speed27_v2 else []),
        speed27,
        quality27,
        speed35,
        balance35,
        "gemma4-optimized-speed",
        *small,
        *(["bonsai-2-27b-optimized-speed"] if chip_tier != LEGACY_TIER else []),
        *tiny_ids,
    ]

    if memory_gib < 64:
        return [qwen4_opt_s, qwen4_bare, *tail_common]

    if memory_gib < 96:
        return [qwen4_opt_s, qwen4_bare, qwen4_opt_q, *tail_common]

    if memory_gib < 192:
        if chip_tier == LEGACY_TIER:
            return [qwen4_opt_q, qwen4_opt_s, qwen4_bare, *tail_common]
        fn_mid = (
            ["flash-next-bare-speed", "flash-next-optimized-speed"]
            if memory_gib >= 128
            else ["flash-next-bare-speed"]
        )
        return [qwen4_opt_q, qwen4_opt_s, *fn_mid, qwen4_bare, *tail_common]

    # 192-512 GiB
    if chip_tier == LEGACY_TIER:
        return [qwen4_opt_q, qwen4_opt_s, qwen4_bare, *tail_common]
    return [
        qwen4_opt_q,
        "flash-next-optimized-speed",
        "flash-next-optimized-quality",
        qwen4_opt_s,
        qwen4_bare,
        "flash-next-bare-speed",
        *tail_common,
    ]


def recommended_models(
    *,
    memory_gib: float | None,
    chip_tier: str,
) -> list[CatalogModel]:
    models = [
        model
        for model_id in recommended_catalog_ids(
            memory_gib=memory_gib, chip_tier=chip_tier
        )
        if (model := catalog_model_with_id(model_id)) is not None
    ]
    if memory_gib is not None and memory_gib > 0:
        # Mirrors shouldShowOfficialOption: never offer a model whose minimum
        # resident memory (SSD-streamed when sidecar-capable) exceeds the Mac.
        models = [
            model
            for model in models
            if memory_gib >= model.effective_resident_memory_gib
        ]
    return models


def default_catalog_model(
    *,
    memory_gib: float | None,
    chip_tier: str,
) -> CatalogModel | None:
    models = recommended_models(memory_gib=memory_gib, chip_tier=chip_tier)
    return models[0] if models else None


@dataclass(frozen=True)
class FeasibilityVerdict:
    """Single exhaustive verdict, mirroring ModelFeasibilityVerdict."""

    verdict: str  # recommended | tight_fit | streams_from_ssd | insufficient_memory | insufficient_disk
    needs_gib: float | None = None
    speed_percent: int | None = None  # of full speed, for streams_from_ssd

    @property
    def ok(self) -> bool:
        return self.verdict in {"recommended", "tight_fit", "streams_from_ssd"}


def evaluate_feasibility(
    model: CatalogModel,
    *,
    chip_tier: str,
    ram_gib: float,
    disk_free_gib: float | None = None,
    downloaded_bytes: int = 0,
    ngram_table: str = "auto",
) -> FeasibilityVerdict:
    resident_gib = model.resident_memory_gib(ngram_table=ngram_table, ram_gib=ram_gib)
    safe_memory_floor = resident_gib * MEMORY_SAFETY_FACTOR
    if disk_free_gib is not None and model.size_bytes > 0:
        remaining_gib = max(0, model.size_bytes - downloaded_bytes) / 1_073_741_824.0
        disk_required = remaining_gib + DOWNLOAD_HEADROOM_GIB
        if disk_free_gib < disk_required:
            return FeasibilityVerdict("insufficient_disk", needs_gib=disk_required)
    if chip_tier == INTEL_TIER:
        return FeasibilityVerdict("insufficient_memory", needs_gib=safe_memory_floor)
    if model.streamed_speed is not None:
        reached = [percent for gib, percent in model.streamed_speed if ram_gib >= gib]
        if not reached:
            return FeasibilityVerdict("insufficient_memory", needs_gib=model.streamed_speed[0][0])
        if reached[-1] < 100:
            return FeasibilityVerdict("streams_from_ssd", speed_percent=reached[-1])
    if ram_gib < resident_gib:
        return FeasibilityVerdict("insufficient_memory", needs_gib=safe_memory_floor)
    if ram_gib < safe_memory_floor:
        return FeasibilityVerdict("tight_fit")
    return FeasibilityVerdict("recommended")


@dataclass(frozen=True)
class InstalledModel:
    """A complete model directory found in the local cache."""

    path: Path
    name: str
    size_bytes: int
    catalog: CatalogModel | None
    root: Path | None = None
    root_index: int = 0
    is_primary: bool = True

    @property
    def display_name(self) -> str:
        if self.catalog is not None:
            return self.catalog.display_name
        return self.name.replace("--", "/")


def _directory_size_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def _is_complete_install(path: Path) -> bool:
    if path.parent.name == "snapshots" or (path / "mtplx_pair.json").is_file():
        from mtplx.hf_loader import _has_tokenizer_files

        if not _has_tokenizer_files(path):
            return False
    return cached_model_is_complete(path)


def scan_installed_models(
    cache_dir: str | Path | None = None,
    *,
    search_dirs: Iterable[str | Path] | None = None,
    include_hf_cache: bool | None = None,
) -> list[InstalledModel]:
    """Complete installs under the model cache, official catalog first.

    Official models are ordered by their catalog position; custom installs
    follow alphabetically. Partial downloads are excluded outright so the
    picker never offers a model that cannot load.
    """
    from mtplx.hf_loader import (
        _hf_home_reuse_disabled,
        _resolve_hf_dir_snapshot,
        hf_hub_cache_dir,
        hf_repo_id_from_cache_dir,
        iter_hf_cache_models,
    )

    def _catalog_for_install(target: Path, repo_ref: str | None = None) -> CatalogModel | None:
        if repo_ref:
            match = catalog_model_matching(repo_ref)
            if match is not None and not pack_identity_problem(target, match):
                return match
        return catalog_model_matching(target)

    installed: list[InstalledModel] = []
    seen: set[str] = set()
    roots = model_library_roots(cache_dir, search_dirs=search_dirs)
    for root_index, root in enumerate(roots):
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            repo_ref: str | None = None
            target = child
            display_name = child.name
            if child.name.startswith("models--"):
                inferred_repo = hf_repo_id_from_cache_dir(child)
                snap = _resolve_hf_dir_snapshot(
                    child,
                    inferred_repo,
                    require_complete=True,
                    complete_fn=_is_complete_install,
                )
                if snap is None:
                    continue
                target = snap
                repo_ref = hf_repo_id_from_cache_dir(child, snap)
                display_name = repo_ref or child.name
            identity = os.path.normcase(str(target.resolve(strict=False)))
            if identity in seen:
                continue
            seen.add(identity)
            if not _is_complete_install(target):
                continue
            installed.append(
                InstalledModel(
                    path=target,
                    name=display_name,
                    size_bytes=_directory_size_bytes(target),
                    catalog=_catalog_for_install(target, repo_ref),
                    root=root,
                    root_index=root_index,
                    is_primary=root_index == 0,
                )
            )
    scan_hf = (
        (cache_dir is None and not _hf_home_reuse_disabled())
        if include_hf_cache is None
        else (include_hf_cache and not _hf_home_reuse_disabled())
    )
    if scan_hf:
        hf_hub = hf_hub_cache_dir()
        hf_index = len(roots)
        for repo_id, snap in iter_hf_cache_models(hf_hub, require_complete=True):
            identity = os.path.normcase(str(snap.resolve(strict=False)))
            if identity in seen:
                continue
            seen.add(identity)
            if not _is_complete_install(snap):
                continue
            installed.append(
                InstalledModel(
                    path=snap,
                    name=repo_id,
                    size_bytes=_directory_size_bytes(snap),
                    catalog=_catalog_for_install(snap, repo_id),
                    root=hf_hub,
                    root_index=hf_index,
                    is_primary=False,
                )
            )

    def sort_key(model: InstalledModel) -> tuple[int, int, int, str]:
        if model.catalog is not None:
            catalog_index = next(
                index
                for index, entry in enumerate(ALL_CATALOG_MODELS)
                if entry.id == model.catalog.id
            )
            return (0, catalog_index, model.root_index, model.name.lower())
        return (1, 0, model.root_index, model.name.lower())

    return sorted(installed, key=sort_key)


def installed_catalog_ids(
    installed: Iterable[InstalledModel],
) -> set[str]:
    return {
        model.catalog.id for model in installed if model.catalog is not None
    }
