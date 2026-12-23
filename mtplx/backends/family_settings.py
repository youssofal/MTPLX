"""Every model family owns its model-tuned settings (PX.0, 2026-09-18).

The shared profile keeps what is true for every model (memory plan, paging,
safety). A number that was tuned ON a model lives here, in that model's
block, with where it came from. Flash-Next (released 2026-08-26) was serving
on constants tuned on the dense 27B months earlier: the block records the
owner and the receipt of every such value, so a measured number has exactly
one place to go. The first two went in on 2026-09-18 (the wide prefill chunk
and the sparse attention crossover for wide forwards), both measured on an M5
Max and therefore stamped on tensor-unit GPUs only (``requires``).

HOW TO CHANGE A FLASH-NEXT VALUE (the main session's one-number edit):
edit the ``value=`` of the entry in ``QWEN4_EXP_SETTINGS`` below, set
``source=MEASURED`` and put the receipt id (cell folder or MEASUREMENTS.md
line) in ``receipt=``. Nothing else: the server stamps the matching env key
for that family at startup (``family_env_stamp``), an operator export still
wins, the user's ``--prefill-chunk-tokens`` still wins over everything, and
``tests/test_family_settings.py`` fails if a family serves a model-tuned key
without a receipt or an explicit "inherited, unmeasured" tag.

Two keys are never typed: KV bytes per token and the prewarm head geometry
are DERIVED from the served model's ``config.json`` (``derived_geometry``).

Pure data and arithmetic: no MLX import, no server import.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

MEASURED = "measured"
INHERITED = "inherited-27B-era, unmeasured"
FAMILY_OWN = "family-own, measured at one chunk width"
DERIVED = "derived from config.json"
SHARED_DEFAULT = "shared default, conservative"

# A capability the Mac must have before a value is stamped. A value measured
# on one GPU class is that class's value: everything else keeps the engine
# default (plan section 4A, rule 2).
TENSOR_UNIT_GPU = "tensor_unit_gpu"
# Dual-die high-RAM Apple Silicon (>= 65 GPU cores and >= 192 GiB effective
# RAM, clamped by MTPLX_MEMORY_BUDGET). Keeps single-die / <= 128 GiB Macs at
# the 4,096-row wide prefill chunk.
DUAL_DIE_HIGH_RAM_GPU = "dual_die_high_ram_gpu"
DUAL_DIE_ULTRA_512G_GPU = "dual_die_ultra_512g_gpu"
DUAL_DIE_PREFILL_MIN_GPU_CORES = 65
DUAL_DIE_PREFILL_MIN_RAM_BYTES = 192 * 1024**3
DUAL_DIE_ULTRA_512G_MIN_RAM_BYTES = 384 * 1024**3
DUAL_DIE_PREFILL_WIDE_CHUNK = 8192
DUAL_DIE_ULTRA_512G_PREFILL_WIDE_CHUNK = 16384


def is_dual_die_high_ram_host(
    *, gpu_cores: int | None, total_ram_bytes: int | None
) -> bool:
    """True when host has >= 65 GPU cores and >= 192 GiB effective RAM."""

    if gpu_cores is None or total_ram_bytes is None:
        return False
    return (
        int(gpu_cores) >= DUAL_DIE_PREFILL_MIN_GPU_CORES
        and int(total_ram_bytes) >= DUAL_DIE_PREFILL_MIN_RAM_BYTES
    )


def is_dual_die_ultra_512g_host(
    *, gpu_cores: int | None, total_ram_bytes: int | None
) -> bool:
    """True when host has >= 65 GPU cores and >= 384 GiB effective RAM."""

    if gpu_cores is None or total_ram_bytes is None:
        return False
    return (
        int(gpu_cores) >= DUAL_DIE_PREFILL_MIN_GPU_CORES
        and int(total_ram_bytes) >= DUAL_DIE_ULTRA_512G_MIN_RAM_BYTES
    )

# Sources that satisfy "this family has its own receipt or says it has none".
ACCOUNTED_SOURCES = frozenset({MEASURED, INHERITED, FAMILY_OWN, DERIVED})

# The model-tuned keys. A value that depends on which model is served belongs
# in this list; a family block must carry every one of them.
MODEL_TUNED_KEYS: tuple[str, ...] = (
    "prefill_chunk_tokens",
    "prefill_wide_chunk_tokens",
    "qsa_prefill_compile_rows",
    "qsa_prefill_wide_min_context",
    "qsa_prefill_score_mb",
    "prefill_cleanup_every",
    "decode_clear_every",
    "decode_clear_context_threshold",
    "kv_bytes_per_token",
    "prewarm_geometry",
    "depth_policy_priors",
    "copy_lane",
    "first_verify_reserve_tokens",
    "compiled_verify_depths",
)


@dataclass(frozen=True)
class ModelTunedSetting:
    key: str
    value: Any
    source: str
    receipt: str
    # Env keys the engine reads this value from (the stamp target). Empty for
    # values that are derived, or consumed through the launch resolver.
    env: tuple[str, ...] = ()
    # For a dict value: (field, env key) pairs, stamped field by field.
    env_by_field: tuple[tuple[str, str], ...] = ()
    # What the engine does when nothing is stamped. The stamp only carries a
    # key whose family value differs from this, so a block that matches the
    # engine default changes nothing at all.
    engine_default: Any = None
    # Capability this Mac must report before the value is stamped ("" = any
    # Mac). Without it the engine default serves, which is what shipped before
    # the value was measured.
    requires: str = ""

    def to_dict(self) -> dict[str, Any]:
        value = self.value
        if isinstance(value, (frozenset, set, tuple)):
            value = sorted(value) if isinstance(value, (frozenset, set)) else list(value)
        row = {
            "key": self.key,
            "value": value,
            "source": self.source,
            "receipt": self.receipt,
            "env": list(self.env),
        }
        if self.requires:
            row["requires"] = self.requires
        return row


def _block(*settings: ModelTunedSetting) -> dict[str, ModelTunedSetting]:
    return {setting.key: setting for setting in settings}


_FOLLOWS_CHUNK = "follows prefill_chunk_tokens"

_EV_PRIORS_27B = {
    # Server parser values (openai.py --adaptive-ev-*), recalibrated
    # 2026-08-07 on the 27B Speed-V2 at 13 to 18K. The CLI start parser
    # still carried the older 4.8 / 6.0 ms pair the server calls unreachable.
    "accept_priors": (0.92, 0.64, 0.32),
    "baseline_tok_s": 40.0,
    "draft_cost_ms": 2.0,
    "verify_extra_cost_ms": 1.5,
    "margin": 0.10,
    "min_extra_accept": 0.18,
    "warmup_cycles": 4,
    "explore_every": 32,
    "base_depth": 2,
    "min_depth": 1,
}

_COPY_LANE_ENV = (
    ("block_k", "MTPLX_CONTEXT_COPY_K"),
    ("probation_k", "MTPLX_CONTEXT_COPY_PROBATION_K"),
    ("ngram_min", "MTPLX_CONTEXT_COPY_NGMIN"),
    ("ngram_max", "MTPLX_CONTEXT_COPY_NGMAX"),
)
_COPY_LANE_27B = {
    # context_copy.py defaults: block K 24 (probation 8), n-gram key 6 to 10.
    # The EMA engage / suspend pair 0.5 / 0.35 is a literal in generation.py
    # (three sites near lines 10420, 10766, 11040), not an env: recorded here
    # so its owner is visible, changed there.
    "block_k": 24,
    "probation_k": 8,
    "ngram_min": 6,
    "ngram_max": 10,
    "ema_engage": 0.5,
    "ema_suspend": 0.35,
}

# Flash-Next's OWN copies: edit these two for Flash-Next. The 27B block and
# the engine defaults keep reading the 27B dictionaries above.
_EV_PRIORS_FLASH_NEXT = dict(_EV_PRIORS_27B)
_COPY_LANE_FLASH_NEXT = dict(_COPY_LANE_27B)
_EV_PRIORS_QWEN4 = dict(_EV_PRIORS_27B)
_COPY_LANE_QWEN4 = dict(_COPY_LANE_27B)

# Qwen4 MoE (Qwen4-35B-A3B & Qwen4 MoE trunks): tuned for fast ~3B-active MoE
# verify economics and keeping every copy-lane verify window (M = 1 + block_k:
# 9 and 13 rows) strictly inside hc_verify_read_q8 (M <= 15), moe_grouped_verify
# (2 <= M <= 16, pre-installed row set includes 9 and 13), and v3_gqa_paged_attend
# (1 <= M <= 16).
FAST_LANE_COPY_BLOCK_K = 12
FAST_COPY_LANE_QWEN4_MOE: dict[str, Any] = {
    **_COPY_LANE_27B,
    "block_k": FAST_LANE_COPY_BLOCK_K,
}
_EV_PRIORS_QWEN4_MOE: dict[str, Any] = {
    "accept_priors": (0.90, 0.65, 0.38),
    "baseline_tok_s": 120.0,
    "draft_cost_ms": 1.1,
    "verify_extra_cost_ms": 0.7,
    "margin": 0.08,
    "min_extra_accept": 0.15,
    "warmup_cycles": 4,
    "explore_every": 32,
    # Kept at 3 for explicit EV-policy prior contract (pinned by
    # tests/test_flash_next_fast_lanes.py). Default fixed draft depth for
    # qwen4_moe is 2 (QWEN4_MOE_DRAFT_SEMANTICS.default), and the server
    # clamps effective_base_depth to effective_max_depth at runtime.
    "base_depth": 3,
    "min_depth": 1,
}
_COPY_LANE_QWEN4_MOE = dict(FAST_COPY_LANE_QWEN4_MOE)

#: Ultra-long context threshold (128K tokens) where QSA models auto-window
#: committed MTP head prefill history to ``QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS``.
QSA_MTP_HISTORY_AUTO_WINDOW_MIN_CONTEXT: int = 131_072
#: Window size (tokens) for auto-windowed QSA MTP head prefill history.
QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS: int = 8_192

#: Unified V3 fast-lane policy table for Flash-Next (``qwen4_exp``) and
#: Qwen4 MoE (``qwen4_moe``, incl. Qwen4-35B-A3B). Consumed by
#: :func:`fast_lane_env_stamp` so both families share every proven fast lane
#: (4,096 wide prefill + 4,096 QSA sparse crossover on tensor-unit GPUs,
#: block_k=12 copy windows staying inside M<=15/16 kernels, coalesced
#: ``moe_grouped_verify``, and compiled fixed-M4 copy windows).
QWEN4_FAST_LANE_POLICIES: dict[str, dict[str, Any]] = {
    "qwen4_exp": {
        "prefill_wide_chunk_tokens": 4096,
        "qsa_prefill_wide_min_context": 4096,
        "copy_block_k": FAST_LANE_COPY_BLOCK_K,
        "copy_max_verify_rows": 1 + FAST_LANE_COPY_BLOCK_K,
        "moe_coalesced": True,
        "moe_coalesced_down": "auto",
        "fixed_m4_copy_windows": True,
        "mtp_history_policy": "committed",
        "mtp_history_auto_window_min_context": QSA_MTP_HISTORY_AUTO_WINDOW_MIN_CONTEXT,
        "mtp_history_auto_window_tokens": QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS,
        "verify_strategy": "batched",
        "adaptive_depth_policy": "none",
    },
    "qwen4_moe": {
        "prefill_wide_chunk_tokens": 4096,
        "qsa_prefill_wide_min_context": 4096,
        "copy_block_k": FAST_LANE_COPY_BLOCK_K,
        "copy_max_verify_rows": 1 + FAST_LANE_COPY_BLOCK_K,
        "moe_coalesced": True,
        "moe_coalesced_down": "auto",
        "fixed_m4_copy_windows": True,
        "mtp_history_policy": "committed",
        "mtp_history_auto_window_min_context": QSA_MTP_HISTORY_AUTO_WINDOW_MIN_CONTEXT,
        "mtp_history_auto_window_tokens": QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS,
        "verify_strategy": "batched",
        "adaptive_depth_policy": "none",
    },
    "qwen4": {
        "prefill_wide_chunk_tokens": 4096,
        "qsa_prefill_wide_min_context": 4096,
        "copy_block_k": FAST_LANE_COPY_BLOCK_K,
        "copy_max_verify_rows": 1 + FAST_LANE_COPY_BLOCK_K,
        "moe_coalesced": False,
        "moe_coalesced_down": "auto",
        "fixed_m4_copy_windows": True,
        "mtp_history_policy": "committed",
        "mtp_history_auto_window_min_context": QSA_MTP_HISTORY_AUTO_WINDOW_MIN_CONTEXT,
        "mtp_history_auto_window_tokens": QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS,
        "verify_strategy": "batched",
        "adaptive_depth_policy": "none",
    },
}


# --- Qwen3.8-Flash-Next (qwen4_exp) -----------------------------------------
#
# Every entry marked INHERITED was tuned on the dense 27B before this model
# existed. Each has its own cell in the 2026-09-18 plan (section 3.6 table);
# write the measured value here when the cell closes.
QWEN4_EXP_SETTINGS: dict[str, ModelTunedSetting] = _block(
    ModelTunedSetting(
        key="prefill_chunk_tokens",
        value=2048,
        source=INHERITED,
        receipt=(
            "set 2026-05-07/09 for the dense models (4956b5ae8, 7ac0740a1). "
            "Cell P2.2 closed on 2026-09-18 for tensor-unit GPUs only (see "
            "prefill_wide_chunk_tokens); this stays the plan every other Mac "
            "runs and the one a refused wide grant falls back to"
        ),
        env=("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "MTPLX_PREFILL_CHUNK_SIZE_REPAGE"),
        engine_default=2048,
    ),
    ModelTunedSetting(
        key="prefill_wide_chunk_tokens",
        value=4096,
        source=MEASURED,
        receipt=(
            "2026-09-18, M5 Max 128 GB, cold prompts, one session "
            "(overnight-20260918 cells pfx-default4 against pfx-dense-2k): 4K "
            "810 to 1,250 tok/s, 16K 1,208 to 1,340, 64K 1,002 to 1,126 with "
            "the tail ladder; 8,192 ties on speed with 3.4 GB more peak. "
            "Granted per request by the prefill admission after its "
            "reclamation, a rung at a time (4,096, then 3,072 where "
            "MTPLX_QWEN4_PREFILL_MID_RUNG offers it: "
            "prefill_safety.settle_wide_prefill_chunk), else the 2,048 plan"
        ),
        env=("MTPLX_QWEN4_PREFILL_WIDE_CHUNK",),
        engine_default=0,
        requires=TENSOR_UNIT_GPU,
    ),
    ModelTunedSetting(
        key="qsa_prefill_compile_rows",
        value=_FOLLOWS_CHUNK,
        source=INHERITED,
        receipt=(
            "tied to the chunk width (qwen4_exp._qsa_prefill_compile_rows); "
            "an armed wide chunk earns a captured width per rung "
            "(_qsa_prefill_compile_row_set: 4,096, and 3,072 where offered). "
            "Moves with P2.2"
        ),
        env=("MTPLX_QSA_PREFILL_COMPILE_ROWS",),
        engine_default=2048,
    ),
    ModelTunedSetting(
        key="qsa_prefill_wide_min_context",
        value=4096,
        source=MEASURED,
        receipt=(
            "2026-11-11, M5 Max 128 GB, cold prompts, one window (rows "
            "n3p1-1111-1951): sparse from the first 4,096-row forward with "
            "the head-dimension-split kernel runs 2,410.7 tok/s at 16K and "
            "1,797.9 at 64K, lifetime peak 91.29 and 96.68 GB, against "
            "1,856.8 and 1,507.2 tok/s, 96.35 and 100.28 GB for the same "
            "window's baseline arm at the 16,384 crossover (that arm also "
            "lacks the 32-column GDN recurrence). Exactness: class C against "
            "the dense lane, gate tables at 4K, 12K and 16K in receipts/"
            "n3-gate-prefill.md. 16,384 was the 2026-09-18 value, when the "
            "older kernel armed from 8K lost (1,317 against 1,433). Forwards "
            "under 2,048 rows keep the 32,768 crossover their own A/B chose"
        ),
        env=("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT",),
        engine_default=0,
        requires=TENSOR_UNIT_GPU,
    ),
    ModelTunedSetting(
        key="qsa_prefill_score_mb",
        value=128,
        source=INHERITED,
        receipt="128 MB conservative score-tile cap (tracked under P2.2)",
        env=("MTPLX_QSA_PREFILL_SCORE_MB",),
        engine_default=128,
    ),
    ModelTunedSetting(
        key="prefill_cleanup_every",
        value="auto",
        source=INHERITED,
        receipt=(
            "auto = every 4 chunks dense, 2 repage: A/B 2026-07-05 on the 27B "
            "(generation._prefill_chunk_cache_cleanup_every). Cell P2.3"
        ),
        env=("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP_EVERY",),
        engine_default="auto",
    ),
    ModelTunedSetting(
        key="decode_clear_every",
        value=1024,
        source=INHERITED,
        receipt=(
            "synchronize + clear every 1,024 tokens: 2026-07-16 at 33K on the "
            "27B; Flash-Next rounds are faster, so one sync is a larger share. "
            "Cell P5.3"
        ),
        env=("MTPLX_CLEAR_CACHE_EVERY_LONG_CONTEXT",),
        engine_default=1024,
    ),
    ModelTunedSetting(
        key="decode_clear_context_threshold",
        value=16384,
        source=INHERITED,
        receipt="engages from 16,384 live tokens: same 27B receipt as decode_clear_every. Cell P5.3",
        env=("MTPLX_CLEAR_CACHE_EVERY_CONTEXT_THRESHOLD",),
        engine_default=16384,
    ),
    ModelTunedSetting(
        key="kv_bytes_per_token",
        value=DERIVED,
        source=DERIVED,
        receipt="12 full-attention layers x K+V x 2 KV heads x 256 x bf16 = 24,576 (memory_plan)",
    ),
    ModelTunedSetting(
        key="prewarm_geometry",
        value=DERIVED,
        source=DERIVED,
        receipt="2 KV heads, 24 query heads, head dim 256 from config.json (the hard-coded prewarm is the 27B's 4 / 24 / 256)",
    ),
    ModelTunedSetting(
        key="depth_policy_priors",
        value=_EV_PRIORS_FLASH_NEXT,
        source=INHERITED,
        receipt=(
            "accept 0.92 / 0.64 / 0.32, 40 tok/s baseline, 2.0 / 1.5 ms costs: "
            "27B Speed-V2 at 13 to 18K (2026-08-07). Unused while "
            "compiled_verify_depths is {3}. Cell P3.A"
        ),
    ),
    ModelTunedSetting(
        key="copy_lane",
        value=_COPY_LANE_FLASH_NEXT,
        source=INHERITED,
        receipt="6-gram key, block 8 to 24, EMA 0.5 / 0.35: tuned on the 27B on 2026-08-25 and 08-28. Cell P3.7(b)",
        env_by_field=_COPY_LANE_ENV,
        engine_default=_COPY_LANE_27B,
    ),
    ModelTunedSetting(
        key="first_verify_reserve_tokens",
        value=1024,
        source=FAMILY_OWN,
        receipt=(
            "fixed-M4 initial reserve 1,024 then doubling to 16,384 per step "
            "(graphbank._fixed_m4_initial_growth_reserve), measured at "
            "2,048-row chunks only. Cell 5.3"
        ),
        env=("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",),
        engine_default=1024,
    ),
    ModelTunedSetting(
        key="compiled_verify_depths",
        value=frozenset({3}),
        source=FAMILY_OWN,
        receipt=(
            "only verify width 4 (draft depth 3) has a compiled route "
            "(graphbank.install_fixed_m4); every other depth runs the eager "
            "verifier. Widen this set when more widths are compiled and the "
            "adaptive depth policy lifts by itself"
        ),
    ),
)


# --- Qwen3.8-27B (qwen3_8) ---------------------------------------------------
#
# Today's values with their dates and receipts. Nothing here moves tonight.
QWEN3_8_SETTINGS: dict[str, ModelTunedSetting] = _block(
    ModelTunedSetting(
        key="prefill_chunk_tokens",
        value=2048,
        source=MEASURED,
        receipt="2026-05-07/09 (4956b5ae8, 7ac0740a1), profiles.SUSTAINED_PREFILL_ENV",
        env=("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "MTPLX_PREFILL_CHUNK_SIZE_REPAGE"),
        engine_default=2048,
    ),
    ModelTunedSetting(
        key="prefill_wide_chunk_tokens",
        value=None,
        source=INHERITED,
        receipt=(
            "no wide-chunk receipt on this family; the 2026-09-18 pair moved "
            "+5% at 4K and +1% at 16K from the tail ladder alone. Its own "
            "width ladder is queue item 5a2"
        ),
    ),
    ModelTunedSetting(
        key="qsa_prefill_compile_rows",
        value=None,
        source=DERIVED,
        receipt="not applicable: no QSA layers in this family (config.json)",
    ),
    ModelTunedSetting(
        key="qsa_prefill_wide_min_context",
        value=None,
        source=DERIVED,
        receipt="not applicable: no QSA layers in this family (config.json)",
    ),
    ModelTunedSetting(
        key="qsa_prefill_score_mb",
        value=None,
        source=DERIVED,
        receipt="not applicable: no QSA layers in this family (config.json)",
    ),
    ModelTunedSetting(
        key="prefill_cleanup_every",
        value="auto",
        source=MEASURED,
        receipt=(
            "auto = every 4 chunks dense, 2 repage: A/B 2026-07-05, fresh "
            "daemon per arm, max fans (16k 565 to 682, 128k 294 to 315 tok/s)"
        ),
        env=("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP_EVERY",),
        engine_default="auto",
    ),
    ModelTunedSetting(
        key="decode_clear_every",
        value=1024,
        source=MEASURED,
        receipt="2026-07-16 at 33K: 256 to 1,024 removed a 3.8 percent decode tax",
        env=("MTPLX_CLEAR_CACHE_EVERY_LONG_CONTEXT",),
        engine_default=1024,
    ),
    ModelTunedSetting(
        key="decode_clear_context_threshold",
        value=16384,
        source=MEASURED,
        receipt="lowered 98,304 to 16,384 for the 16 to 40K agent regime (generation._clear_cache_every)",
        env=("MTPLX_CLEAR_CACHE_EVERY_CONTEXT_THRESHOLD",),
        engine_default=16384,
    ),
    ModelTunedSetting(
        key="kv_bytes_per_token",
        value=DERIVED,
        source=DERIVED,
        receipt="16 full-attention layers x K+V x 4 KV heads x 256 x bf16 = 65,536 (memory_plan)",
    ),
    ModelTunedSetting(
        key="prewarm_geometry",
        value=DERIVED,
        source=DERIVED,
        receipt="4 KV heads, 24 query heads, head dim 256 from config.json",
    ),
    ModelTunedSetting(
        key="depth_policy_priors",
        value=_EV_PRIORS_27B,
        source=MEASURED,
        receipt="M5 Max, 27B Speed-V2, 13 to 18K, recalibrated 2026-08-07 (openai.py --adaptive-ev-*)",
    ),
    ModelTunedSetting(
        key="copy_lane",
        value=_COPY_LANE_27B,
        source=MEASURED,
        receipt="2026-08-25 and 2026-08-28 copy-lane receipts (context_copy.py)",
        env_by_field=_COPY_LANE_ENV,
        engine_default=_COPY_LANE_27B,
    ),
    ModelTunedSetting(
        key="first_verify_reserve_tokens",
        value=512,
        source=MEASURED,
        receipt="2.4.0 regression fix 2026-07-31: sized for a 40 to 500 token agent tool round",
        env=("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",),
        engine_default=512,
    ),
    ModelTunedSetting(
        key="compiled_verify_depths",
        value=None,
        source=MEASURED,
        receipt="the generic compiled bank serves every verify length up to 6 rows, so every depth this family allows is compiled",
    ),
)


def _qwen4_released_block(
    *,
    label: str,
    ev_priors: dict[str, Any],
    copy_lane: dict[str, Any],
    kv_receipt: str,
    prewarm_receipt: str,
) -> dict[str, ModelTunedSetting]:
    return _block(
        ModelTunedSetting(
            key="prefill_chunk_tokens",
            value=2048,
            source=INHERITED,
            receipt=(
                f"{label}: starts from the shared 2,048 chunk width until "
                "dedicated day-zero chunk sweeps are measured"
            ),
            env=("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "MTPLX_PREFILL_CHUNK_SIZE_REPAGE"),
            engine_default=2048,
        ),
        ModelTunedSetting(
            key="prefill_wide_chunk_tokens",
            value=None,
            source=INHERITED,
            receipt=(
                f"{label}: no wide-chunk measurement yet; keeps the 2,048 "
                "base chunk plan until measured on release weights"
            ),
        ),
        ModelTunedSetting(
            key="qsa_prefill_compile_rows",
            value=_FOLLOWS_CHUNK,
            source=INHERITED,
            receipt=(
                f"{label}: QSA prefill compile width follows prefill_chunk_tokens "
                "until release-weight width calibration completes"
            ),
            env=("MTPLX_QSA_PREFILL_COMPILE_ROWS",),
            engine_default=2048,
        ),
        ModelTunedSetting(
            key="qsa_prefill_wide_min_context",
            value=None,
            source=INHERITED,
            receipt=(
                f"{label}: keeps the default QSA sparse crossover until "
                "wide-context crossover sweeps run on release weights"
            ),
        ),
        ModelTunedSetting(
            key="qsa_prefill_score_mb",
            value=128,
            source=INHERITED,
            receipt=f"{label}: 128 MB conservative QSA score-tile cap pending calibration",
            env=("MTPLX_QSA_PREFILL_SCORE_MB",),
            engine_default=128,
        ),
        ModelTunedSetting(
            key="prefill_cleanup_every",
            value="auto",
            source=INHERITED,
            receipt=(
                f"{label}: inherits auto chunk-cache cleanup cadence "
                "(every 4 chunks dense, 2 repage) pending release sweep"
            ),
            env=("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP_EVERY",),
            engine_default="auto",
        ),
        ModelTunedSetting(
            key="decode_clear_every",
            value=1024,
            source=INHERITED,
            receipt=f"{label}: inherits 1,024-token long-context cache clear cadence",
            env=("MTPLX_CLEAR_CACHE_EVERY_LONG_CONTEXT",),
            engine_default=1024,
        ),
        ModelTunedSetting(
            key="decode_clear_context_threshold",
            value=16384,
            source=INHERITED,
            receipt=f"{label}: engages long-context decode clear from 16,384 live tokens",
            env=("MTPLX_CLEAR_CACHE_EVERY_CONTEXT_THRESHOLD",),
            engine_default=16384,
        ),
        ModelTunedSetting(
            key="kv_bytes_per_token",
            value=DERIVED,
            source=DERIVED,
            receipt=kv_receipt,
        ),
        ModelTunedSetting(
            key="prewarm_geometry",
            value=DERIVED,
            source=DERIVED,
            receipt=prewarm_receipt,
        ),
        ModelTunedSetting(
            key="depth_policy_priors",
            value=ev_priors,
            source=INHERITED,
            receipt=f"{label}: starts from conservative EV priors until release MTP acceptance is measured",
        ),
        ModelTunedSetting(
            key="copy_lane",
            value=copy_lane,
            source=INHERITED,
            receipt=f"{label}: inherits conservative 6-gram context-copy lane parameters pending calibration",
            env_by_field=_COPY_LANE_ENV,
            engine_default=_COPY_LANE_27B,
        ),
        ModelTunedSetting(
            key="first_verify_reserve_tokens",
            value=1024,
            source=INHERITED,
            receipt=f"{label}: inherits 1,024-token initial verify reserve from the Qwen4 trunk family",
            env=("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",),
            engine_default=1024,
        ),
        ModelTunedSetting(
            key="compiled_verify_depths",
            value=None,
            source=INHERITED,
            receipt=(
                f"{label}: no single-depth compiled lock; verify depths follow "
                "the runtime capability path until release-weight calibration"
            ),
        ),
    )


QWEN4_SETTINGS: dict[str, ModelTunedSetting] = _qwen4_released_block(
    label="Qwen4 Dense (qwen4)",
    ev_priors=_EV_PRIORS_QWEN4,
    copy_lane=_COPY_LANE_QWEN4,
    kv_receipt="derived from qwen4 config.json (defaults: 10 indexed-attention layers x K+V x 2 KV heads x 256 x bf16)",
    prewarm_receipt="derived from qwen4 config.json (defaults: 2 KV heads, 16 query heads, head dim 256)",
)

QWEN4_MOE_SETTINGS: dict[str, ModelTunedSetting] = _block(
    *_qwen4_released_block(
        label="Qwen4 MoE (qwen4_moe)",
        ev_priors=_EV_PRIORS_QWEN4_MOE,
        copy_lane=_COPY_LANE_QWEN4_MOE,
        kv_receipt="derived from qwen4_moe config.json (defaults: 10 indexed-attention layers x K+V x 2 KV heads x 256 x bf16)",
        prewarm_receipt="derived from qwen4_moe config.json (defaults: 2 KV heads, 16 query heads, head dim 256)",
    ).values(),
    ModelTunedSetting(
        key="prefill_wide_chunk_tokens",
        value=4096,
        source=MEASURED,
        receipt=(
            "Qwen4 MoE (qwen4_moe / Qwen4-35B-A3B): 4,096-row wide prefill chunk "
            "on tensor-unit GPUs (shared QSA/MoE kernel receipts 2026-09-18 and "
            "2026-11-11 on M5 Max); falls back cleanly to 2,048 when memory-tight"
        ),
        env=("MTPLX_QWEN4_PREFILL_WIDE_CHUNK",),
        engine_default=0,
        requires=TENSOR_UNIT_GPU,
    ),
    ModelTunedSetting(
        key="qsa_prefill_wide_min_context",
        value=4096,
        source=MEASURED,
        receipt=(
            "Qwen4 MoE (qwen4_moe / Qwen4-35B-A3B): sparse QSA prefill crossover "
            "at 4,096 tokens for wide chunks on tensor-unit GPUs (2026-11-11 "
            "head-split kernel receipt: eliminates dense score blowup from 4K up)"
        ),
        env=("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT",),
        engine_default=0,
        requires=TENSOR_UNIT_GPU,
    ),
    ModelTunedSetting(
        key="depth_policy_priors",
        value=_EV_PRIORS_QWEN4_MOE,
        source=FAMILY_OWN,
        receipt=(
            "Qwen4 MoE (qwen4_moe / Qwen4-35B-A3B): ~3B-active MoE verify economics "
            "(120 tok/s baseline, 1.1 ms draft, 0.7 ms extra verify, base depth 3)"
        ),
    ),
    ModelTunedSetting(
        key="copy_lane",
        value=_COPY_LANE_QWEN4_MOE,
        source=MEASURED,
        receipt=(
            "Qwen4 MoE (qwen4_moe / Qwen4-35B-A3B, 2026-12-03): block_k=12 caps "
            "copy verify windows to M in {9, 13} so every copy round stays strictly "
            "inside hc_verify_read_q8 (M<=15), moe_grouped_verify (M<=16, "
            "pre-compiled widths include 9 and 13), and v3_gqa_paged_attend (M<=16)"
        ),
        env_by_field=_COPY_LANE_ENV,
        engine_default=_COPY_LANE_27B,
    ),
)


_EV_PRIORS_NEMOCHONK: dict[str, Any] = {
    "accept_priors": (0.85, 0.65, 0.45),
    "baseline_tok_s": 85.0,
    "draft_cost_ms": 2.2,
    "verify_extra_cost_ms": 1.2,
    "margin": 0.08,
    "min_extra_accept": 0.15,
    "warmup_cycles": 4,
    "explore_every": 32,
    "base_depth": 3,
    "min_depth": 1,
}
_COPY_LANE_NEMOCHONK = dict(_COPY_LANE_27B)

# --- Mistral 5 Nano (nemochonk) ---------------------------------------------
#
# 32 GDP H=3 linear-attention layers + 8 DSA FP8 sparse MQA layers (16:1 d=256
# NoPE, FP8 KV + FP8 H=4 d=128 indexer = 5,280 B/tok trunk) + 28 Shortcut
# Latent MoE layers (512 MXFP4 experts) + 4 dense FFNs + 1L d=3 MTP.
NEMOCHONK_SETTINGS: dict[str, ModelTunedSetting] = _block(
    ModelTunedSetting(
        key="prefill_chunk_tokens",
        value=4096,
        source=MEASURED,
        receipt=(
            "2026-12-23, Mistral 5 Nano Bare-Speed BF16, M5 Max 40-core, hot, 8,192 tokens cold: "
            "6.4 s in steps of 2,048, 6.0 s of 4,096, 6.5 s of 8,192. More rows for each expert that "
            "is read; past 4,096 choosing the attended rows costs more than that saves. A step ends "
            "sooner while another chat writes, and where memory or the GPU's time limit ask for it"
        ),
        env=("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "MTPLX_PREFILL_CHUNK_SIZE_REPAGE"),
        engine_default=2048,
        requires=TENSOR_UNIT_GPU,
    ),
    ModelTunedSetting(
        key="prefill_wide_chunk_tokens",
        value=None,
        source=DERIVED,
        receipt=_FOLLOWS_CHUNK,
    ),
    ModelTunedSetting(
        key="qsa_prefill_compile_rows",
        value=None,
        source=DERIVED,
        receipt="not applicable: Mistral 5 Nano uses 8 DSA FP8 sparse MQA layers, not QSA",
    ),
    ModelTunedSetting(
        key="qsa_prefill_wide_min_context",
        value=None,
        source=DERIVED,
        receipt="not applicable: Mistral 5 Nano uses 8 DSA FP8 sparse MQA layers, not QSA",
    ),
    ModelTunedSetting(
        key="qsa_prefill_score_mb",
        value=None,
        source=DERIVED,
        receipt="not applicable: Mistral 5 Nano uses 8 DSA FP8 sparse MQA layers, not QSA",
    ),
    ModelTunedSetting(
        key="prefill_cleanup_every",
        value="auto",
        source=INHERITED,
        receipt=(
            "Mistral 5 Nano (nemochonk): inherits auto chunk-cache cleanup "
            "cadence (every 4 chunks dense, 2 repage) pending release sweep"
        ),
        env=("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP_EVERY",),
        engine_default="auto",
    ),
    ModelTunedSetting(
        key="decode_clear_every",
        value=1024,
        source=INHERITED,
        receipt="Mistral 5 Nano (nemochonk): inherits 1,024-token long-context cache clear cadence",
        env=("MTPLX_CLEAR_CACHE_EVERY_LONG_CONTEXT",),
        engine_default=1024,
    ),
    ModelTunedSetting(
        key="decode_clear_context_threshold",
        value=16384,
        source=INHERITED,
        receipt="Mistral 5 Nano (nemochonk): engages long-context decode clear from 16,384 live tokens",
        env=("MTPLX_CLEAR_CACHE_EVERY_CONTEXT_THRESHOLD",),
        engine_default=16384,
    ),
    ModelTunedSetting(
        key="kv_bytes_per_token",
        value=DERIVED,
        source=DERIVED,
        receipt=(
            "8 DSA layers x (1 KV head x 256 x K+V x FP8 + 4x128 FP8 indexer + "
            "block scales) = 5,280 B/tok trunk (derived from params.json/config.json)"
        ),
    ),
    ModelTunedSetting(
        key="prewarm_geometry",
        value=DERIVED,
        source=DERIVED,
        receipt="1 KV head, 16 query heads, head dim 256 on 8 DSA layers from params.json/config.json",
    ),
    ModelTunedSetting(
        key="depth_policy_priors",
        value=_EV_PRIORS_NEMOCHONK,
        source=FAMILY_OWN,
        receipt=(
            "Mistral 5 Nano (nemochonk): built-in d=3 MTP economics (~6.7B active "
            "params, 2.2 ms sequential draft step, base depth 3)"
        ),
    ),
    ModelTunedSetting(
        key="copy_lane",
        value=_COPY_LANE_NEMOCHONK,
        source=INHERITED,
        receipt="Mistral 5 Nano (nemochonk): inherits conservative 6-gram context-copy lane parameters pending calibration",
        env_by_field=_COPY_LANE_ENV,
        engine_default=_COPY_LANE_27B,
    ),
    ModelTunedSetting(
        key="first_verify_reserve_tokens",
        value=1024,
        source=INHERITED,
        receipt="Mistral 5 Nano (nemochonk): inherits 1,024-token initial verify reserve pending calibration",
        env=("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",),
        engine_default=1024,
    ),
    ModelTunedSetting(
        key="compiled_verify_depths",
        value=frozenset({1, 2, 3}),
        source=FAMILY_OWN,
        receipt=(
            "Mistral 5 Nano (nemochonk): native d=1..3 MTP verify depths "
            "(DFlash2 block drafting overrides when active)"
        ),
    ),
)

FAMILY_SETTINGS: dict[str, dict[str, ModelTunedSetting]] = {
    "qwen4": QWEN4_SETTINGS,
    "qwen4_moe": QWEN4_MOE_SETTINGS,
    "qwen4_exp": QWEN4_EXP_SETTINGS,
    "qwen3_8": QWEN3_8_SETTINGS,
    "nemochonk": NEMOCHONK_SETTINGS,
}


def family_settings(family: str | None) -> dict[str, ModelTunedSetting] | None:
    """The family's own block, or None for a family that has none yet."""

    return FAMILY_SETTINGS.get(str(family or ""))


def resolved_value(family: str | None, key: str) -> Any:
    """The value a family serves for ``key`` (placeholders resolved)."""

    block = family_settings(family)
    if block is None or key not in block:
        return None
    value = block[key].value
    if value == _FOLLOWS_CHUNK:
        return block["prefill_chunk_tokens"].value
    return value


def compiled_verify_depths(family: str | None) -> frozenset[int] | None:
    """Draft depths whose verify has a compiled route; None means all."""

    value = resolved_value(family, "compiled_verify_depths")
    return frozenset(int(item) for item in value) if value else None


def family_env_stamp(
    family: str | None, *, capabilities: Iterable[str] = ()
) -> dict[str, str]:
    """Env keys the server stamps for this family at startup.

    Only a value that differs from the engine's built-in default is carried,
    so a block that matches today's defaults stamps nothing and cannot change
    behavior. A value that names a capability (``requires``) is carried only
    when the caller reports it in ``capabilities``, so a Mac without it keeps
    the engine default. The caller keeps the usual rule: an operator export
    wins.
    """

    block = family_settings(family)
    if block is None:
        return {}
    have = frozenset(str(item) for item in capabilities)
    stamp: dict[str, str] = {}
    for setting in block.values():
        if setting.requires and setting.requires not in have:
            continue
        if setting.env_by_field and isinstance(setting.value, dict):
            defaults = setting.engine_default if isinstance(setting.engine_default, dict) else {}
            for field_name, env_key in setting.env_by_field:
                field_value = setting.value.get(field_name)
                if field_value is not None and field_value != defaults.get(field_name):
                    stamp[env_key] = str(field_value)
            continue
        if not setting.env:
            continue
        value = resolved_value(family, setting.key)
        if value is None or value == setting.engine_default:
            continue
        for env_key in setting.env:
            stamp[env_key] = str(value)
    return stamp


def fast_lane_policy(family: str | None) -> dict[str, Any] | None:
    """Return a copy of the V3 fast-lane policy for ``family`` (Flash-Next / Qwen4 MoE)."""

    policy = QWEN4_FAST_LANE_POLICIES.get(str(family or ""))
    return dict(policy) if policy is not None else None


def _normalize_attention_quant(value: str | None) -> str:
    raw = value if value is not None else os.environ.get("MTPLX_ATTENTION_QUANT", "")
    norm = str(raw or "").strip().lower().replace("_", "-")
    return norm or "auto"


def fast_lane_env_stamp(
    family: str | None,
    *,
    capabilities: Iterable[str] = (),
    enable_coalesced_moe: bool = True,
    cap_copy_window: bool = True,
    enable_compiled_copy_windows: bool = True,
    attention_quant: str | None = None,
) -> dict[str, str]:
    """Full V3 lossless fast-lane env stamp for Qwen4 / Flash-Next families.

    Extends :func:`family_env_stamp` with every proven lossless (Class A/B)
    V3 fast lane across ``qwen4_exp`` (Flash-Next), ``qwen4_moe``
    (Qwen4-35B-A3B), and ``qwen4``:
    - ``MTPLX_QWEN4_PREFILL_WIDE_CHUNK=4096`` and ``MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=4096``
      plus ``MTPLX_HC_PREFILL_NAX=1`` and ``MTPLX_QSA_NAX_HALF2=1`` on tensor-unit GPUs;
    - ``MTPLX_CONTEXT_COPY_K=12`` so copy verify windows ``M = 1 + k`` stay in
      ``{9, 13} <= 15`` (inside ``moe_grouped_verify`` and ``v3_gqa_paged_attend``);
    - ``MTPLX_QWEN4_MOE_COALESCED=1`` (``moe_grouped_verify`` on MoE trunks);
    - ``MTPLX_FIXED_M4_COPY_WINDOWS=1`` (compiled copy windows on the fixed-M4 bank);
    - ``MTPLX_QWEN4_QPRODUCT=1`` and ``MTPLX_ROW_STABLE_QPRODUCT=1`` (Class-A
      row-stable multi-row affine QMV for sampled and greedy verify);
    - ``MTPLX_QWEN4_DEFERRED_GDN_COMMIT=1``, ``MTPLX_QWEN4_DRAFT_PROGRAM=1``,
      ``MTPLX_QWEN4_MTP_ADVANCE=1``,
      ``MTPLX_METAL_TOPK_SAMPLER=1``, ``MTPLX_PLE_GPU=auto``,
      ``MTPLX_PLE_FAST_DECODE=1``, ``MTPLX_QSA_DENSE_VERIFY_FUSED=1``,
      and ``MTPLX_FRSPEC_PACK_BITS=4`` (Class-B lossless 4-bit compact draft head).
      Note: ``MTPLX_QWEN4_ROUND_PROGRAM`` stays opt-in (``0`` by default) because
      interleaved M5 Max serve measurements show steady-state parity with 2-CB
      (10.97 ms/round, 185.6 vs 185.7 tok/s) while 4x ``adv_rows`` program keys
      add ~430 ms recording/sealing cost per capacity bucket on 256-token prompts.

    Opt-in / S-Mode lanes (``MTPLX_QWEN4_HC_VERIFY_Q8``, opt-in via
    ``--attention-quant hc-q8`` / ``MTPLX_ATTENTION_QUANT=hc-q8`` pending
    measured decode-path KL delta <= 0.002 nats Class C,
    ``MTPLX_QWEN4_HC_VERIFY_Q4``, ``MTPLX_ADAPTIVE_EV_DEPTH``,
    ``MTPLX_NATIVE_ENGINE_ENCODE_EARLY``, ``MTPLX_COMPUTE_MODE``) are NEVER
    stamped on default lossless ``auto``/``exact`` mode. Operator exports
    always win over any stamped key.
    """

    stamp = family_env_stamp(family, capabilities=capabilities)
    policy = QWEN4_FAST_LANE_POLICIES.get(str(family or ""))
    if policy is None:
        return stamp
    have = frozenset(str(item) for item in capabilities)
    if cap_copy_window:
        stamp["MTPLX_CONTEXT_COPY_K"] = str(int(policy["copy_block_k"]))
    if enable_coalesced_moe and policy.get("moe_coalesced"):
        stamp["MTPLX_QWEN4_MOE_COALESCED"] = "1"
        down_mode = str(policy.get("moe_coalesced_down") or "auto")
        if down_mode != "auto":
            stamp["MTPLX_QWEN4_MOE_COALESCED_DOWN"] = down_mode
    if enable_compiled_copy_windows and policy.get("fixed_m4_copy_windows"):
        stamp["MTPLX_FIXED_M4_COPY_WINDOWS"] = "1"
    stamp.update(
        {
            "MTPLX_QWEN4_QPRODUCT": "1",
            "MTPLX_ROW_STABLE_QPRODUCT": "1",
            "MTPLX_QWEN4_DEFERRED_GDN_COMMIT": "1",
            "MTPLX_QWEN4_DRAFT_PROGRAM": "1",
            "MTPLX_QWEN4_ROUND_PROGRAM": "0",
            "MTPLX_QWEN4_MTP_ADVANCE": "1",
            "MTPLX_METAL_TOPK_SAMPLER": "1",
            "MTPLX_PLE_GPU": "auto",
            "MTPLX_PLE_FAST_DECODE": "1",
            "MTPLX_QSA_DENSE_VERIFY_FUSED": "1",
            "MTPLX_QSA_GATHER_MIN_CONTEXT": "4096",
            "MTPLX_FRSPEC_PACK_BITS": "4",
        }
    )
    if _normalize_attention_quant(attention_quant) == "hc-q8":
        stamp["MTPLX_QWEN4_HC_VERIFY_Q8"] = "1"
    if TENSOR_UNIT_GPU in have:
        stamp["MTPLX_HC_PREFILL_NAX"] = "1"
        stamp["MTPLX_QSA_NAX_HALF2"] = "1"
        # On tensor-unit GPUs (M5+), qsa_nax_half2_tokens beats dense-masked
        # head-chunked SDPA right past the 2048 dense QSA budget (794 vs 1014
        # launches, -1.34 ms at 4K) with identical sparse semantics.
        stamp["MTPLX_QSA_GATHER_MIN_CONTEXT"] = "2048"
        if (
            DUAL_DIE_ULTRA_512G_GPU in have
            and "MTPLX_QWEN4_PREFILL_WIDE_CHUNK" in stamp
        ):
            # Dual-die 512 GB M5 Ultra (>= 65 cores, >= 384 GiB): promotes wide
            # prefill top rung to 16384; step-down rungs retain [16384, 8192, 4096, 2048].
            stamp["MTPLX_QWEN4_PREFILL_WIDE_CHUNK"] = str(DUAL_DIE_ULTRA_512G_PREFILL_WIDE_CHUNK)
        elif (
            DUAL_DIE_HIGH_RAM_GPU in have
            and "MTPLX_QWEN4_PREFILL_WIDE_CHUNK" in stamp
        ):
            # Dual-die high-RAM M5 (>= 65 cores, >= 192 GiB): promotes wide
            # prefill top rung from 4096 to 8192 (+4.6% 35B, +10.3% Flash-Next);
            # step-down rungs still retain [8192, 4096, 2048] under pressure.
            stamp["MTPLX_QWEN4_PREFILL_WIDE_CHUNK"] = str(DUAL_DIE_PREFILL_WIDE_CHUNK)
    return stamp


def derived_geometry(config: dict | None) -> dict[str, Any]:
    """KV bytes per token and the prewarm head geometry, from config.json."""

    from mtplx.backends import qwen4_defaults as q4d
    from mtplx.memory_plan import dense_kv_bytes_per_token_from_config

    resolved_config = config
    text: dict[str, Any] = {}
    if isinstance(config, dict):
        if q4d.is_qwen4_config(config):
            text = q4d.resolve_qwen4_text_config(config)
            resolved_config = dict(config)
            resolved_config["text_config"] = text
        else:
            nested = config.get("text_config")
            text = nested if isinstance(nested, dict) else config
    kv_heads = text.get("num_key_value_heads")
    query_heads = text.get("num_attention_heads")
    head_dim = text.get("head_dim")
    if (
        head_dim is None
        and isinstance(text.get("hidden_size"), int)
        and isinstance(query_heads, int)
        and query_heads > 0
    ):
        head_dim = text["hidden_size"] // query_heads
    kv_bytes = dense_kv_bytes_per_token_from_config(resolved_config)
    if not kv_bytes and isinstance(config, dict) and q4d.is_qwen4_config(config):
        layer_types = text.get("layer_types") or ()
        attn_layers = sum(1 for kind in layer_types if kind != "linear_attention")
        if attn_layers and isinstance(kv_heads, int) and isinstance(head_dim, int):
            kv_bytes = attn_layers * 2 * kv_heads * head_dim * 2
    return {
        "kv_bytes_per_token": kv_bytes,
        "kv_heads": kv_heads if isinstance(kv_heads, int) else None,
        "query_heads": query_heads if isinstance(query_heads, int) else None,
        "head_dim": head_dim if isinstance(head_dim, int) else None,
    }


def explain_rows(family: str | None, config: dict | None = None) -> list[dict[str, Any]]:
    """Rows for ``mtplx doctor --explain``: key, value, source, receipt."""

    block = family_settings(family)
    if block is None:
        return [
            {
                "key": key,
                "value": "shared profile value",
                "source": SHARED_DEFAULT,
                "receipt": "this family has no block of its own yet",
            }
            for key in MODEL_TUNED_KEYS
        ]
    geometry = derived_geometry(config) if config is not None else {}
    rows = []
    for key in MODEL_TUNED_KEYS:
        row = block[key].to_dict()
        row["value"] = resolved_value(family, key)
        if isinstance(row["value"], frozenset):
            row["value"] = sorted(row["value"])
        if key == "kv_bytes_per_token" and geometry.get("kv_bytes_per_token"):
            row["value"] = geometry["kv_bytes_per_token"]
        if key == "prewarm_geometry" and geometry.get("kv_heads"):
            row["value"] = {
                name: geometry[name] for name in ("kv_heads", "query_heads", "head_dim")
            }
        rows.append(row)
    return rows


#: Law 2 compiled-verify fence: below 64K tokens dense S-Mode requests keep
#: native full-width KVCache so compiled verify graphbanks never regress,
#: unless explicitly overridden via ``MTPLX_SMODE_KV_CROSSOVER`` or
#: ``MTPLX_SMODE_TIERED_KV_MIN_CONTEXT``.
DEFAULT_SMODE_COMPILED_VERIFY_KV_MIN_CONTEXT: int = 65_536


def smode_tiered_rot_kv_eligible(
    *,
    prompt_len: int,
    max_tokens: int = 0,
    profile: Any | None = None,
    compute_mode: Any | None = None,
    kv_quant_runtime_enabled: bool | None = None,
    kv_compiled_verify_min_context: int | None = None,
    kv_crossover_tokens: int | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Single source of truth for S-Mode runtime tiered rotated KV eligibility.

    Consults ``profile.kv_quant_runtime_enabled``, ``kv_crossover_tokens``,
    ``kv_compiled_verify_min_context`` (64K default), and explicit env overrides
    (``MTPLX_SMODE_KV_CROSSOVER``, ``MTPLX_SMODE_TIERED_KV_MIN_CONTEXT``).
    Shared by both admission/budgeting (``V3SchedulerConfig.from_memory_plan``)
    and runtime conversion (``_SModeRequestSession.maybe_convert_cache_to_tiered_rot_kv``)
    so admission never under-prices full-width KV kept below the 64K fence.
    """
    source = os.environ if env is None else env
    eff_profile = (
        profile
        if profile is not None
        else (compute_mode if hasattr(compute_mode, "kv_quant_runtime_enabled") else None)
    )
    raw_mode = (
        getattr(eff_profile, "compute_mode", None)
        if compute_mode is None
        else getattr(compute_mode, "compute_mode", compute_mode)
    )
    mode_str = str(getattr(raw_mode, "wire_name", raw_mode) or "").strip().lower()
    if mode_str in ("", "lossless", "none", "0", "off", "false"):
        return False

    crossover_env = str(source.get("MTPLX_SMODE_KV_CROSSOVER") or "").strip()
    has_explicit_crossover = bool(crossover_env)

    if kv_quant_runtime_enabled is None:
        runtime_enabled = bool(getattr(eff_profile, "kv_quant_runtime_enabled", True))
    else:
        runtime_enabled = bool(kv_quant_runtime_enabled)
    if not runtime_enabled and not has_explicit_crossover:
        return False

    if kv_crossover_tokens is not None:
        crossover = int(kv_crossover_tokens)
    elif has_explicit_crossover:
        try:
            crossover = int(crossover_env)
        except ValueError:
            crossover = int(getattr(eff_profile, "kv_crossover_tokens", 0) or 0)
    else:
        crossover = int(getattr(eff_profile, "kv_crossover_tokens", 0) or 0)
    total_ctx = int(prompt_len) + max(0, int(max_tokens))
    if crossover > 0 and total_ctx <= crossover:
        return False

    if not has_explicit_crossover:
        if kv_compiled_verify_min_context is not None:
            default_min_ctx = int(kv_compiled_verify_min_context)
        else:
            raw_prof_min = getattr(eff_profile, "kv_compiled_verify_min_context", None)
            default_min_ctx = (
                DEFAULT_SMODE_COMPILED_VERIFY_KV_MIN_CONTEXT
                if raw_prof_min is None
                else int(raw_prof_min)
            )
        raw_min = str(source.get("MTPLX_SMODE_TIERED_KV_MIN_CONTEXT") or "").strip()
        if raw_min:
            try:
                min_ctx = int(raw_min)
            except ValueError:
                min_ctx = default_min_ctx
        else:
            min_ctx = default_min_ctx
        if int(prompt_len) < min_ctx:
            return False

    return True


# ---------------------------------------------------------------------------
# S-Mode Unified Env Stamp & Ablation Switches (strictly opt-in; NEVER lossless)
# ---------------------------------------------------------------------------

ENV_SMODE_DENSE_W4A8: str = "MTPLX_SMODE_DENSE_W4A8"
ENV_SMODE_MOE_A8_PREFILL: str = "MTPLX_SMODE_MOE_A8_PREFILL"
ENV_SMODE_QSA_ROT8: str = "MTPLX_SMODE_QSA_ROT8"
ENV_SMODE_KV_QUANT: str = "MTPLX_SMODE_KV_QUANT"
ENV_SMODE_HC_VERIFY_Q4: str = "MTPLX_SMODE_HC_VERIFY_Q4"
ENV_NEMOCHONK_SMODE_DENSE_PACKS: str = "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS"
ENV_NEMOCHONK_SMODE_Q8_OUTPUT: str = "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT"

_SMODE_FALSY = frozenset({"0", "false", "no", "off", "disabled", "none"})
_SMODE_LOSSLESS_MODES = frozenset({"", "lossless", "none", "0", "off", "false"})
_FLASH_NEXT_FAMILIES = frozenset({"qwen4_exp", "qwen4_exp_text"})
_QWEN4_FAMILIES = frozenset(
    {"qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"}
)
_NEMOCHONK_FAMILIES = frozenset({"nemochonk", "nemochonk_text", "mistral_large5", "mistral_large5_text"})
_NEMOCHONK_DENSE_PACK_MODES = frozenset({"q4", "nvfp4"})
_MOE_A8_FAMILIES = frozenset(
    {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen3_5_moe"}
)
_ROT8_KV_VALUES = frozenset({"q8", "rot8", "rot-int8", "rot_int8", "int8"})
_QSA_INT8_KV_VALUES = frozenset({"qsa-int8", "qsa_int8", "sym-int8", "sym_int8", "qsa_sym_int8"})
_DENSE_BATCHED_QSA_ROUTES = frozenset(
    {"batch", "batched", "batched_qsa", "dense_batch", "concurrent", "multi_lane"}
)
_FIXED_M4_SOLO_ROUTES = frozenset({"fixed_m4_solo", "fixed_m4"})


def nemochonk_smode_levers(
    *,
    compute_mode: Any | None = "smode_std",
    capabilities: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve Mistral 5 Nano's own opt-in S-Mode levers (strictly OFF in Lossless).

    Unlike Qwen4, Nano's 8 DSA trunk layers ALREADY store KV and indexer keys
    in native FP8 (5,280 B/tok trunk), so ``qsa_kv_int8`` is always skipped
    (0 B savings, negative Net Value). Instead, Nano's S-Mode unlocks:
    - dense-trunk Q4 / NVFP4 verify packs (GDP + DSA + shared + dense + latent),
    - Q8 ``output.weight`` overlay (262K vocab head),
    - full-vocabulary Q4 verify on the rotated Bare-Speed head, without repacking,
    - M5 NAX dense W4A8 prefill (when ``TENSOR_UNIT_GPU`` is present).
    GDP Householder recurrent state remains FP32 (never compressed to BF16).
    """
    if not _is_smode(compute_mode):
        return {
            "enabled": False,
            "qsa_kv_int8": False,
            "dense_trunk_verify_packs": None,
            "q8_output_weight": False,
            "verify_affine_head": False,
            "nax_dense_w4a8_prefill": False,
            "gdp_state_dtype": "float32",
        }
    source = os.environ if env is None else env
    have = frozenset(str(item) for item in capabilities)

    raw_dense = str(source.get(ENV_NEMOCHONK_SMODE_DENSE_PACKS) or "").strip().lower()
    if raw_dense in _SMODE_FALSY:
        dense_packs: str | None = None
    elif raw_dense in _NEMOCHONK_DENSE_PACK_MODES:
        dense_packs = raw_dense
    elif raw_dense in {"1", "true", "yes", "on", ""}:
        dense_packs = "nvfp4"
    else:
        dense_packs = "nvfp4"

    q8_output = not _env_explicit_off(source, ENV_NEMOCHONK_SMODE_Q8_OUTPUT)
    nax_w4a8 = (
        TENSOR_UNIT_GPU in have
        and smode_dense_w4a8_enabled(compute_mode=compute_mode, env=source)
    )
    return {
        "enabled": True,
        "qsa_kv_int8": False,
        "dense_trunk_verify_packs": dense_packs,
        "q8_output_weight": q8_output,
        "verify_affine_head": (
            TENSOR_UNIT_GPU in have and q8_output
            and not _env_explicit_off(source, "MTPLX_NAX_VERIFY_QMM")
        ),
        "nax_dense_w4a8_prefill": nax_w4a8,
        "gdp_state_dtype": "float32",
    }


def smode_kv_quant_explicit_off(
    *,
    kv_quant: str | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """True when ``kv_quant`` or ``MTPLX_SMODE_KV_QUANT`` explicitly disables S-Mode KV quant."""
    source = os.environ if env is None else env
    raw = kv_quant if kv_quant is not None else source.get(ENV_SMODE_KV_QUANT, "")
    return str(raw or "").strip().lower() in _SMODE_FALSY


def smode_qsa_kv_int8_enabled(
    family: str | None,
    *,
    compute_mode: Any | None = "smode_std",
    kv_quant: str | None = None,
    capabilities: Iterable[str] = (),
    route: str | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """True when symmetric INT8 QSA KV (Class C) is active in opt-in S-Mode.

    Strictly opt-in via S-Mode (default Lossless ALWAYS returns ``False`` even
    when ``MTPLX_QSA_KV_INT8=1`` is set in the environment). Dense batched /
    concurrent multi-lane QSA routes remain full-width BF16/FP16 until a native
    batched INT8 kernel exists. Fixed-M4 solo compiled verification opt-in is
    restricted to Flash-Next (``qwen4_exp``), preserving Qwen4-35B's separate
    block-drafter policy. For Flash-Next, symmetric INT8 QSA KV unlocks in
    S-Mode across both M5 NAX and M1-M4 portable SIMD lanes while honoring
    explicit ``--kv-quant off`` / ``MTPLX_QSA_KV_INT8=0`` kill switches.
    """
    if not _is_smode(compute_mode):
        return False
    fam = str(family or "").strip().lower()
    if fam not in _QWEN4_FAMILIES:
        return False
    if route is not None:
        norm_route = str(route).strip().lower().replace("-", "_")
        if norm_route in _DENSE_BATCHED_QSA_ROUTES:
            return False
        if norm_route in _FIXED_M4_SOLO_ROUTES and fam not in _FLASH_NEXT_FAMILIES:
            return False
    source = os.environ if env is None else env
    if smode_kv_quant_explicit_off(kv_quant=kv_quant, env=source):
        return False
    if _env_explicit_off(source, "MTPLX_QSA_KV_INT8"):
        return False
    raw_qsa = str(source.get("MTPLX_QSA_KV_INT8") or "").strip().lower()
    if raw_qsa in {"1", "true", "yes", "on"}:
        return True
    raw_kv = str(
        kv_quant if kv_quant is not None else source.get(ENV_SMODE_KV_QUANT, "")
    ).strip().lower()
    if raw_kv in _QSA_INT8_KV_VALUES:
        return True
    if fam in _FLASH_NEXT_FAMILIES:
        return True
    have = frozenset(capabilities)
    return TENSOR_UNIT_GPU in have


def _normalize_compute_mode(compute_mode: Any | None) -> str:
    raw = getattr(compute_mode, "compute_mode", compute_mode)
    wire = getattr(raw, "wire_name", raw)
    return str(wire or "").strip().lower().replace("-", "_")


def _is_smode(compute_mode: Any | None) -> bool:
    return _normalize_compute_mode(compute_mode) not in _SMODE_LOSSLESS_MODES


def _env_explicit_off(source: Mapping[str, str], *names: str) -> bool:
    for name in names:
        raw = str(source.get(name) or "").strip().lower()
        if raw in _SMODE_FALSY:
            return True
    return False


def smode_hc_verify_q4_enabled(
    family: str | None,
    *,
    compute_mode: Any | None = "smode_std",
    attention_quant: str | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """True when 4-bit g64 HC verify should ship ON inside opt-in S-Mode.

    Covers ALL Qwen4 families including ``qwen4_moe`` (Qwen4-35B-A3B, BF16 +
    FP16) and ``qwen4_exp`` (Flash-Next, BF16 + FP16) inside ``smode_std`` and
    ``smode_extreme``. NEVER enables in default lossless mode.
    """
    if not _is_smode(compute_mode):
        return False
    if str(family or "") not in _QWEN4_FAMILIES:
        return False
    source = os.environ if env is None else env
    attn_q = _normalize_attention_quant(
        attention_quant if attention_quant is not None else source.get("MTPLX_ATTENTION_QUANT")
    )
    if attn_q in {"exact", "hc-q8"}:
        return False
    if attn_q == "hc-q4":
        return not _env_explicit_off(source, "MTPLX_QWEN4_HC_VERIFY_Q4", ENV_SMODE_HC_VERIFY_Q4)
    # Forced-draft decode KLD ablation (rust_systems 2K f32 pos, 50,625 verify reads):
    # HC_Q4 added 0.0956 nats KL vs exact (87.65% top-1), 4.1x worse than HC_Q8 (0.0233 nats,
    # 93.95% top-1). Keep HC_Q4 strictly opt-in via --attention-quant hc-q4 or explicit =1.
    for key in ("MTPLX_QWEN4_HC_VERIFY_Q4", ENV_SMODE_HC_VERIFY_Q4):
        if str(source.get(key) or "").strip().lower() in {"1", "true", "yes", "on"}:
            return True
    return False


def smode_dense_w4a8_enabled(
    *,
    compute_mode: Any | None = "smode_std",
    env: Mapping[str, str] | None = None,
) -> bool:
    """True when dense W4A8 prefill is un-fenced on M5 NAX strictly inside S-Mode.

    Default ON in S-Mode (``MTPLX_SMODE_DENSE_W4A8=0`` disables for KL/speed
    ablation); ALWAYS False in default lossless mode.
    """
    if not _is_smode(compute_mode):
        return False
    source = os.environ if env is None else env
    return not _env_explicit_off(source, ENV_SMODE_DENSE_W4A8, "MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX")


def smode_env_stamp(
    family: str | None,
    *,
    compute_mode: Any | None = "smode_std",
    capabilities: Iterable[str] = (),
    attention_quant: str | None = None,
    kv_quant: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Opt-in S-Mode env overrides layered atop :func:`fast_lane_env_stamp`.

    Returns ``{}`` for lossless mode so default lossless stays 100% Class A/B
    untouched. Every individual lever honors explicit operator ``=0``/value
    overrides in ``env`` (default ``os.environ``) for clean A/B ablation.
    """
    if not _is_smode(compute_mode):
        return {}
    source = os.environ if env is None else env
    have = frozenset(str(item) for item in capabilities)
    fam = str(family or "")
    stamp: dict[str, str] = {}

    # Mistral 5 Nano (nemochonk) owns its own opt-in S-Mode levers:
    # - Skip qsa_kv_int8 / qsa_rot8 (8 DSA trunk layers are already native FP8).
    # - Enable dense-trunk Q4/NVFP4 verify packs + Q8 output.weight + M5 NAX W4A8 prefill.
    # - Keep Lossless 100% default (early-return {} above when not S-Mode).
    if fam.strip().lower() in _NEMOCHONK_FAMILIES:
        levers = nemochonk_smode_levers(
            compute_mode=compute_mode,
            capabilities=have,
            env=source,
        )
        if levers["dense_trunk_verify_packs"] is not None:
            stamp[ENV_NEMOCHONK_SMODE_DENSE_PACKS] = str(levers["dense_trunk_verify_packs"])
        else:
            stamp[ENV_NEMOCHONK_SMODE_DENSE_PACKS] = "0"
        stamp[ENV_NEMOCHONK_SMODE_Q8_OUTPUT] = "1" if levers["q8_output_weight"] else "0"
        if levers["nax_dense_w4a8_prefill"]:
            stamp[ENV_SMODE_DENSE_W4A8] = "1"
            stamp["MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX"] = "1"
            if not str(source.get("MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN") or "").strip():
                stamp["MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN"] = "2048"
        if TENSOR_UNIT_GPU in have:
            if not str(source.get("MTPLX_NAX_VERIFY_MIN_ROWS") or "").strip():
                stamp["MTPLX_NAX_VERIFY_MIN_ROWS"] = "2"
            if not str(source.get("MTPLX_NAX_VERIFY_MAX_ROWS") or "").strip():
                stamp["MTPLX_NAX_VERIFY_MAX_ROWS"] = "16"
        return stamp

    attn_q = _normalize_attention_quant(
        attention_quant if attention_quant is not None else source.get("MTPLX_ATTENTION_QUANT")
    )
    if smode_hc_verify_q4_enabled(
        fam,
        compute_mode=compute_mode,
        attention_quant=attention_quant,
        env=source,
    ):
        stamp["MTPLX_QWEN4_HC_VERIFY_Q4"] = "1"
        if not str(source.get("MTPLX_QWEN4_HC_VERIFY_Q4_GROUP_SIZE") or "").strip():
            stamp["MTPLX_QWEN4_HC_VERIFY_Q4_GROUP_SIZE"] = "64"
    elif (
        fam in _QWEN4_FAMILIES
        and attn_q != "exact"
        and not _env_explicit_off(source, "MTPLX_QWEN4_HC_VERIFY_Q8")
    ):
        # Default S-Mode HC verify to Q8 (0.0233 nats vs 0.0956 for Q4; also unlocks
        # +27.4% decode on 8-bit GatedResidual packs with dense block_inject_weight).
        stamp["MTPLX_QWEN4_HC_VERIFY_Q8"] = "1"

    # Re-quantizing 8-bit lm_head/out_proj/o_proj/qkv_fused/shared_expert to flat 4-bit g64
    # doubled S-Mode decode KL (0.0647 -> 0.1325 nats on 12K pos; 0.1351 vs exact on 2K pos).
    # Keep opt-in via explicit MTPLX_SMODE_Q4_VERIFY_PACKS=1 so S-Mode preserves pack quality.
    if str(source.get("MTPLX_SMODE_Q4_VERIFY_PACKS") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        stamp["MTPLX_SMODE_Q4_VERIFY_PACKS"] = "1"
    else:
        stamp["MTPLX_SMODE_Q4_VERIFY_PACKS"] = "0"

    if fam in _QWEN4_FAMILIES and not _env_explicit_off(source, ENV_SMODE_QSA_ROT8):
        stamp[ENV_SMODE_QSA_ROT8] = "1"

    raw_kv = (
        kv_quant if kv_quant is not None else source.get(ENV_SMODE_KV_QUANT, "")
    )
    kv_norm = str(raw_kv or "").strip().lower()
    kv_explicit_off = kv_norm in _SMODE_FALSY

    if TENSOR_UNIT_GPU in have:
        if not str(source.get("MTPLX_NAX_VERIFY_MIN_ROWS") or "").strip():
            stamp["MTPLX_NAX_VERIFY_MIN_ROWS"] = "2"
        if not str(source.get("MTPLX_NAX_VERIFY_MAX_ROWS") or "").strip():
            stamp["MTPLX_NAX_VERIFY_MAX_ROWS"] = "16"
        # Stage 3A Wave D/E: NAX_VERIFY_INT8 added +0.24..0.61 ms/rd on M=4/M=8; keep opt-in.
        if str(source.get("MTPLX_NAX_VERIFY_INT8") or "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            stamp["MTPLX_NAX_VERIFY_INT8"] = "1"
        if fam in _QWEN4_FAMILIES and not _env_explicit_off(source, "MTPLX_QSA_NAX_SPLIT_VERIFY"):
            stamp["MTPLX_QSA_NAX_SPLIT_VERIFY"] = "1"
        if fam in _QWEN4_FAMILIES and fam not in _FLASH_NEXT_FAMILIES:
            raw_qsa_kv = str(source.get("MTPLX_QSA_KV_INT8") or "").strip()
            if kv_explicit_off:
                if not raw_qsa_kv:
                    stamp["MTPLX_QSA_KV_INT8"] = "0"
            elif not _env_explicit_off(source, "MTPLX_QSA_KV_INT8") and not raw_qsa_kv:
                stamp["MTPLX_QSA_KV_INT8"] = (
                    "1" if kv_norm in _QSA_INT8_KV_VALUES else "auto"
                )
        if smode_dense_w4a8_enabled(compute_mode=compute_mode, env=source) and fam in _QWEN4_FAMILIES:
            stamp[ENV_SMODE_DENSE_W4A8] = "1"
            stamp["MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX"] = "1"
            if not str(source.get("MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN") or "").strip():
                stamp["MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN"] = "2048"
        # MoE A8 prefill regressed cold 11.4K prefill by -24.6% on both Qwen4-35B-A3B
        # and Flash-Next in Stage 3A; explicitly stamp "0" unless opted in via =1.
        if fam in _MOE_A8_FAMILIES:
            raw_moe_a8 = str(source.get(ENV_SMODE_MOE_A8_PREFILL) or "").strip().lower()
            if raw_moe_a8 in {"1", "true", "yes", "on"}:
                stamp[ENV_SMODE_MOE_A8_PREFILL] = "1"
            elif not _env_explicit_off(source, ENV_SMODE_MOE_A8_PREFILL):
                stamp[ENV_SMODE_MOE_A8_PREFILL] = "0"

    if not _env_explicit_off(source, "MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH"):
        stamp["MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH"] = "1"
    if not _env_explicit_off(source, "MTPLX_BLOCK_DRAFTER_COMPACT_HEAD"):
        stamp["MTPLX_BLOCK_DRAFTER_COMPACT_HEAD"] = "1"
    if str(source.get("MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        stamp["MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP"] = "1"
    else:
        # Skipping prefill capture starved the block-drafter context ring (-17.8% decode at 11.4K).
        stamp["MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP"] = "0"
    if not _env_explicit_off(source, "MTPLX_BLOCK_DRAFTER_BATCHED_ACCEPT"):
        stamp["MTPLX_BLOCK_DRAFTER_BATCHED_ACCEPT"] = "1"
    if (
        fam in {"qwen4_moe", "qwen4_moe_text", "qwen3_8"}
        and not str(source.get("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES") or "").strip()
    ):
        # qwen4_moe on tensor-unit Macs uses Adaptive (4, 8) once gated on M5 Max;
        # non-NAX Macs and dense qwen3_8 (27B) stay pinned at static M=4.
        stamp["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] = (
            "4,8"
            if (fam in {"qwen4_moe", "qwen4_moe_text"} and TENSOR_UNIT_GPU in have)
            else "4"
        )

    # Flash-Next S-Mode unlocks symmetric INT8 QSA KV on M1-M5 (Metal 4.0 MPP
    # on M5 and portable SIMD on M1-M4); default Lossless never hits this path.
    if fam in _FLASH_NEXT_FAMILIES:
        raw_qsa_kv = str(source.get("MTPLX_QSA_KV_INT8") or "").strip()
        if kv_explicit_off:
            if not raw_qsa_kv:
                stamp["MTPLX_QSA_KV_INT8"] = "0"
        elif not _env_explicit_off(source, "MTPLX_QSA_KV_INT8") and not raw_qsa_kv:
            stamp["MTPLX_QSA_KV_INT8"] = "1"

    # Qwen4 QSA uses symmetric INT8 KV via MTPLX_QSA_KV_INT8 (Class C, default "auto" on
    # tensor-unit GPUs with kill switch MTPLX_SMODE_KV_QUANT=off). Never stamp dead "q8"
    # onto Qwen4 QSA when kv_quant is unset; honor explicit q8/qsa-int8 opt-ins only.
    if kv_norm in _ROT8_KV_VALUES:
        stamp[ENV_SMODE_KV_QUANT] = "q8"
    elif (
        kv_norm in _QSA_INT8_KV_VALUES
        and fam in _QWEN4_FAMILIES
        and not _env_explicit_off(source, "MTPLX_QSA_KV_INT8")
        and not str(source.get("MTPLX_QSA_KV_INT8") or "").strip()
    ):
        stamp["MTPLX_QSA_KV_INT8"] = "1"

    return stamp


def smode_long_context_rot8_kv_config(
    *,
    prompt_len: int,
    max_tokens: int = 0,
    kv_quant: str | None = None,
    compute_mode: Any | None = "smode_std",
    profile: Any | None = None,
    tail_tokens: int = 128,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve rotated INT8 KV cache configuration for long-context S-Mode.

    Explicit ``kv_quant='q8'`` (or ``MTPLX_SMODE_KV_QUANT=q8``) enables the
    rotated INT8 KV hook strictly inside S-Mode; otherwise defers to
    :func:`smode_tiered_rot_kv_eligible`.
    """
    source = os.environ if env is None else env
    if not _is_smode(compute_mode):
        return {
            "enabled": False,
            "mode": "dense",
            "bits": 16,
            "group_size": 0,
            "tail_tokens": 0,
            "reason": "lossless_mode",
        }
    raw_kv = str(
        kv_quant if kv_quant is not None else source.get(ENV_SMODE_KV_QUANT, "")
    ).strip().lower()
    explicit_q8 = raw_kv in _ROT8_KV_VALUES
    explicit_off = raw_kv in _SMODE_FALSY - {""}
    if explicit_off:
        return {
            "enabled": False,
            "mode": "dense",
            "bits": 16,
            "group_size": 0,
            "tail_tokens": 0,
            "reason": "explicit_off",
        }
    eligible = explicit_q8 or smode_tiered_rot_kv_eligible(
        prompt_len=prompt_len,
        max_tokens=max_tokens,
        profile=profile,
        compute_mode=compute_mode,
        env=source,
    )
    if not eligible:
        return {
            "enabled": False,
            "mode": "dense",
            "bits": 16,
            "group_size": 0,
            "tail_tokens": 0,
            "reason": "below_long_context_threshold",
        }
    raw_tail = str(source.get("MTPLX_SMODE_KV_TAIL_TOKENS") or "").strip()
    eff_tail = max(0, int(raw_tail)) if raw_tail.isdigit() else max(0, int(tail_tokens))
    return {
        "enabled": True,
        "mode": "rot_int8",
        "bits": 8,
        "group_size": 32,
        "tail_tokens": eff_tail,
        "explicit_kv_quant": explicit_q8,
        "reason": "explicit_q8" if explicit_q8 else "tiered_rot_kv_eligible",
    }
