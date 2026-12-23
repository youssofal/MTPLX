"""CPU-only regression tests for v3.2 N1 deliverables:
1. G5 safety + Option B replay-gated raised-wired uplift.
2. Dual-check explicit --memory-limit / headless_max / memory_budget binding
   across admission_envelope_bytes, _effective_admission_os_floor_bytes,
   plan_unified_admission, recommended_max_lanes, and plan_memory.
3. ple_pinned_metadata_bytes one-time shared commitment pricing.
4. Aligned coding-agent session-bank defaults (no 6/32 launcher hard caps)
   and 3-surface --memory-limit propagation.
5. Opt-in `mtplx optimize-ngram` CLI (lazy delegation, >=60 GiB disk floor,
   dry-run, JSON, explicit bad-path failure, segmented-source preservation).
"""

from __future__ import annotations

import fcntl
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mtplx import launch_lane as ll
from mtplx import memory_plan as mp
from mtplx.cli import build_parser, main
from mtplx.commands import public

GIB = mp.GIB
MIB = 1024**2


def _flash_next_cfg() -> dict:
    return {
        "model_type": "qwen4_exp",
        "num_hidden_layers": 48,
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(48)
        ],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mtp_num_hidden_layers": 1,
    }


def _dense_4b_cfg() -> dict:
    return {
        "model_type": "qwen3_5",
        "num_hidden_layers": 32,
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(32)
        ],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }


def _write_synthetic_ngram_table(path: Path, *, rows: int = 32) -> Path:
    """Create a tiny valid planar ngram-table.safetensors for CLI tests."""
    weights = np.arange(rows * 8, dtype="<u4").reshape(rows, 8)
    scales = np.arange(rows * 2, dtype="<u2").reshape(rows, 2)
    biases = (np.arange(rows * 2, dtype="<u2") + 100).reshape(rows, 2)
    w_bytes = weights.tobytes()
    s_bytes = scales.tobytes()
    b_bytes = biases.tobytes()
    header = {
        "ngram.weight": {
            "dtype": "U32",
            "shape": [rows, 8],
            "data_offsets": [0, len(w_bytes)],
        },
        "ngram.scales": {
            "dtype": "BF16",
            "shape": [rows, 2],
            "data_offsets": [len(w_bytes), len(w_bytes) + len(s_bytes)],
        },
        "ngram.biases": {
            "dtype": "BF16",
            "shape": [rows, 2],
            "data_offsets": [
                len(w_bytes) + len(s_bytes),
                len(w_bytes) + len(s_bytes) + len(b_bytes),
            ],
        },
    }
    encoded = json.dumps(header).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)))
        fh.write(encoded)
        fh.write(w_bytes)
        fh.write(s_bytes)
        fh.write(b_bytes)
    return path


# ---------------------------------------------------------------------------
# 1. Option B Replay-Gated Wired Limit & Untouched G5 Defaults
# ---------------------------------------------------------------------------


class TestOptionBWiredLimitPolicy:
    def test_option_b_default_uplifts_raised_wired_and_preserves_untouched_g5_defaults(
        self, monkeypatch
    ):
        monkeypatch.delenv("MTPLX_ALLOW_RAISED_WIRED_UPLIFT", raising=False)
        assert mp.DEFAULT_ALLOW_RAISED_WIRED_UPLIFT is True
        assert mp.raised_wired_uplift_enabled() is True

        # Untouched macOS defaults (wired_limit_bytes=0 or <=75% RAM) stay at 90/144/192 GiB.
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=0) == 90 * GIB
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=96 * GIB) == 90 * GIB
        assert mp.usable_engine_bytes(192 * GIB, wired_limit_bytes=0) == 144 * GIB
        assert mp.usable_engine_bytes(192 * GIB, wired_limit_bytes=144 * GIB) == 144 * GIB
        assert mp.usable_engine_bytes(512 * GIB, wired_limit_bytes=0) == 192 * GIB
        assert mp.usable_engine_bytes(512 * GIB, wired_limit_bytes=400 * GIB) == 192 * GIB

        # Raised iogpu.wired_limit_mb (>75% RAM) uplifts automatically by default under Option B.
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=120 * GIB) == 112 * GIB
        assert mp.usable_engine_bytes(192 * GIB, wired_limit_bytes=180 * GIB) == 176 * GIB

        # Explicit opt-out preserves 90/144 GiB desktop headroom even when wired_limit_bytes is high.
        assert (
            mp.usable_engine_bytes(
                128 * GIB, wired_limit_bytes=120 * GIB, allow_raised_wired_uplift=False
            )
            == 90 * GIB
        )
        assert (
            mp.usable_engine_bytes(
                192 * GIB, wired_limit_bytes=180 * GIB, allow_raised_wired_uplift=False
            )
            == 144 * GIB
        )

        # <128 GiB keeps wired_limit_os_margin_bytes behavior untouched.
        assert mp.usable_engine_bytes(32 * GIB, wired_limit_bytes=28 * GIB) == 28 * GIB
        assert mp.usable_engine_bytes(32 * GIB, wired_limit_bytes=31 * GIB) == 28 * GIB
        assert mp.usable_engine_bytes(24 * GIB, wired_limit_bytes=20 * GIB) == 20 * GIB

    @pytest.mark.parametrize(
        "ram_gib, wired_gib, expected_gib",
        [
            (128, 92, 90),  # <= 75% (96 GiB): stays at G5 90 GiB
            (128, 96, 90),  # == 75% (96 GiB): stays at G5 90 GiB
            (128, 105, 105),  # > 75%: lifts to 105 GiB
            (128, 120, 112),  # > 75%: clamped to RAM - system_reserve (112 GiB)
            (192, 144, 144),  # == 75%: unchanged
            (192, 160, 160),  # > 75%: lifts to 160 GiB
            (192, 180, 176),  # > 75%: clamped to 192 - 16 = 176 GiB
            (512, 400, 192),  # capped by AUTO_ENGINE_MAX_BYTES (192 GiB)
        ],
    )
    def test_option_b_uplift_formula_across_tiers(
        self, ram_gib: int, wired_gib: int, expected_gib: int
    ):
        got = mp.usable_engine_bytes(
            ram_gib * GIB,
            wired_limit_bytes=wired_gib * GIB,
            allow_raised_wired_uplift=True,
        )
        assert got == expected_gib * GIB
        assert (
            mp.admission_envelope_bytes(
                ram_gib * GIB,
                wired_limit_bytes=wired_gib * GIB,
                allow_raised_wired_uplift=True,
            )
            == expected_gib * GIB
        )

    def test_option_b_env_opt_in_and_explicit_bool_precedence(self, monkeypatch):
        monkeypatch.setenv("MTPLX_ALLOW_RAISED_WIRED_UPLIFT", "1")
        assert mp.raised_wired_uplift_enabled() is True
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=120 * GIB) == 112 * GIB
        # Explicit False always overrides env.
        assert (
            mp.usable_engine_bytes(
                128 * GIB,
                wired_limit_bytes=120 * GIB,
                allow_raised_wired_uplift=False,
            )
            == 90 * GIB
        )
        monkeypatch.setenv("MTPLX_ALLOW_RAISED_WIRED_UPLIFT", "0")
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=120 * GIB) == 90 * GIB
        assert (
            mp.usable_engine_bytes(
                128 * GIB,
                wired_limit_bytes=120 * GIB,
                allow_raised_wired_uplift=True,
            )
            == 112 * GIB
        )


# ---------------------------------------------------------------------------
# 2. Dual-Check Explicit Limit, Headless Max & Memory Budget Binding
# ---------------------------------------------------------------------------


class TestDualCheckExplicitLimitBinding:
    def test_explicit_higher_and_lower_limits_bind_identically_in_both_checks(self):
        cfg = _flash_next_cfg()
        profile = mp.ModelMemoryProfile(
            model_weights_bytes=77 * GIB,
            config=cfg,
            has_mtp=True,
            sparse_crossover_tokens=4096,
        )

        # Higher explicit cap (104 GiB on 128 GiB): BOTH envelope (1104) and OS floor (2684) agree.
        assert mp.admission_envelope_bytes(128 * GIB, explicit_limit_bytes=104 * GIB) == 104 * GIB
        b_104 = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=131072,
            lanes=1,
            chunk_size=4096,
            explicit_limit_bytes=104 * GIB,
        )
        assert b_104.admitted is True
        assert b_104.usable_engine_bytes == 104 * GIB
        assert b_104.os_headroom_bytes == 24 * GIB

        # Higher explicit cap past hard 16 GiB reserve (120 GiB -> clamped to 112 GiB).
        assert mp.admission_envelope_bytes(128 * GIB, explicit_limit_bytes=120 * GIB) == 112 * GIB
        b_120 = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=262144,
            lanes=1,
            chunk_size=4096,
            explicit_limit_bytes=120 * GIB,
        )
        assert b_120.admitted is True
        assert b_120.usable_engine_bytes == 112 * GIB
        assert b_120.os_headroom_bytes == 16 * GIB

        # Lower explicit cap (64 GiB on 128 GiB): honors downward cap even with resident floor.
        assert (
            mp.admission_envelope_bytes(
                128 * GIB,
                explicit_limit_bytes=64 * GIB,
                resident_floor_bytes=83 * GIB,
            )
            == 64 * GIB
        )
        b_64 = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=8192,
            lanes=1,
            chunk_size=4096,
            explicit_limit_bytes=64 * GIB,
            resident_floor_bytes=83 * GIB,
        )
        assert b_64.usable_engine_bytes == 64 * GIB
        assert b_64.admitted is False
        assert (
            mp.recommended_max_lanes(
                128, profile, 32768, explicit_limit_bytes=64 * GIB
            )
            == 0
        )

        # recommended_max_lanes grows when explicit limit lifts above untouched 90 GiB default.
        lanes_90 = mp.recommended_max_lanes(128, profile, 32768, wired_limit_bytes=0)
        lanes_112 = mp.recommended_max_lanes(
            128, profile, 32768, explicit_limit_bytes=112 * GIB, wired_limit_bytes=0
        )
        assert lanes_112 > lanes_90 >= 1

    def test_option_b_and_headless_max_agree_across_envelope_admission_and_lanes(self):
        cfg = _flash_next_cfg()
        profile = mp.ModelMemoryProfile(
            model_weights_bytes=77 * GIB,
            config=cfg,
            has_mtp=True,
            sparse_crossover_tokens=4096,
        )
        # Option B active by default at 120 GiB wire -> 112 GiB admitted at 256K!
        b_opt_b = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=262144,
            lanes=1,
            chunk_size=4096,
            wired_limit_bytes=120 * GIB,
        )
        assert b_opt_b.admitted is True
        assert b_opt_b.usable_engine_bytes == 112 * GIB
        assert b_opt_b.os_headroom_bytes == 16 * GIB

        # Option B opt-out -> 90 GiB envelope.
        b_opt_out = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=32768,
            lanes=1,
            chunk_size=4096,
            wired_limit_bytes=120 * GIB,
            allow_raised_wired_uplift=False,
        )
        assert b_opt_out.usable_engine_bytes == 90 * GIB
        assert b_opt_out.os_headroom_bytes == 38 * GIB

        # headless_max=True agrees on 128 GiB and 512 GiB.
        b_max = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=262144,
            lanes=1,
            chunk_size=4096,
            headless_max=True,
        )
        assert b_max.admitted is True
        assert b_max.usable_engine_bytes == 112 * GIB
        assert mp.admission_envelope_bytes(512 * GIB, headless_max=True) == 496 * GIB

    def test_small_mac_physical_floors_and_tighter_memory_budget_preserved(self):
        # Small Macs NEVER lose physical OS floors under headless_max or explicit caps.
        assert mp.admission_envelope_bytes(8 * GIB, headless_max=True) == 6 * GIB
        assert mp.admission_envelope_bytes(8 * GIB, explicit_limit_bytes=8 * GIB) == 6 * GIB
        assert mp.admission_envelope_bytes(8 * GIB, explicit_limit_bytes=4 * GIB) == 4 * GIB
        assert mp.admission_envelope_bytes(16 * GIB, headless_max=True) == 12 * GIB
        assert mp.admission_envelope_bytes(16 * GIB, explicit_limit_bytes=15 * GIB) == 12 * GIB
        assert mp.admission_envelope_bytes(32 * GIB, explicit_limit_bytes=30 * GIB) == 28 * GIB

        # Tighter --memory-budget (48 GiB on 128 GiB Mac) never leaks 112 GiB explicit cap.
        assert (
            mp.admission_envelope_bytes(
                128 * GIB,
                memory_budget_bytes=48 * GIB,
                explicit_limit_bytes=112 * GIB,
            )
            == 36 * GIB
        )
        # Even tighter explicit cap inside --memory-budget still binds downward.
        assert (
            mp.admission_envelope_bytes(
                128 * GIB,
                memory_budget_bytes=48 * GIB,
                explicit_limit_bytes=28 * GIB,
            )
            == 28 * GIB
        )
        profile_4b = mp.ModelMemoryProfile(
            model_weights_bytes=3 * GIB,
            config=_dense_4b_cfg(),
        )
        b_budget = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile_4b,
            context_len=8192,
            lanes=1,
            memory_budget_bytes=48 * GIB,
            explicit_limit_bytes=112 * GIB,
        )
        assert b_budget.admitted is True
        assert b_budget.usable_engine_bytes == 36 * GIB
        assert b_budget.os_headroom_bytes == 12 * GIB

    def test_plan_memory_enforce_os_floor_honors_explicit_and_headless_max(self):
        # Server startup argument shape (usable_bytes_override + usable_bytes_explicit=True)
        # MUST enforce the physical floor automatically without requiring an extra flag!
        p_32g_server = mp.plan_memory(
            total_ram_bytes=32 * GIB,
            model_weights_bytes=16 * GIB,
            kv_bytes_per_token=65536,
            model_max_context=262144,
            usable_bytes_override=30 * GIB,
            usable_bytes_explicit=True,
        )
        assert p_32g_server.usable_bytes == 28 * GIB
        assert p_32g_server.usable_source == "metal_limit"
        assert p_32g_server.context_window_fit == 131072
        assert (
            p_32g_server.usable_bytes
            == mp.admission_envelope_bytes(32 * GIB, explicit_limit_bytes=30 * GIB)
        )

        p_128g_server = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=70 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            usable_bytes_override=120 * GIB,
            usable_bytes_explicit=True,
        )
        assert p_128g_server.usable_bytes == 112 * GIB
        assert p_128g_server.usable_source == "metal_limit"
        assert (
            p_128g_server.usable_bytes
            == mp.admission_envelope_bytes(128 * GIB, explicit_limit_bytes=120 * GIB)
        )

        # Over-RAM explicit override stays tagged "metal_limit" (not "resident_floor").
        p_128g_over = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=70 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            usable_bytes_override=150 * GIB,
            usable_bytes_explicit=True,
        )
        assert p_128g_over.usable_bytes == 112 * GIB
        assert p_128g_over.usable_source == "metal_limit"

        # explicit_limit_bytes and headless_max enforce the same floor by default.
        p_explicit = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=70 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            explicit_limit_bytes=104 * GIB,
        )
        assert p_explicit.usable_bytes == 104 * GIB
        assert p_explicit.usable_source == "metal_limit"

        p_clamped = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=70 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            explicit_limit_bytes=120 * GIB,
        )
        assert p_clamped.usable_bytes == 112 * GIB
        assert p_clamped.usable_source == "metal_limit"

        p_8g_max = mp.plan_memory(
            total_ram_bytes=8 * GIB,
            model_weights_bytes=3 * GIB,
            kv_bytes_per_token=16384,
            model_max_context=32768,
            headless_max=True,
        )
        assert p_8g_max.usable_bytes == 6 * GIB
        assert p_8g_max.usable_source == "metal_limit"

        # Legacy raw allocator semantics remain intact when no explicit floor applies.
        p_8g_default = mp.plan_memory(
            total_ram_bytes=8 * GIB,
            model_weights_bytes=3 * GIB,
            kv_bytes_per_token=16384,
            model_max_context=32768,
        )
        assert p_8g_default.usable_bytes == 8 * GIB
        assert mp.usable_engine_bytes(8 * GIB) == 8 * GIB
        assert mp.max_engine_bytes(8 * GIB) == 8 * GIB

        # Matrix parity: plan_memory agrees identically with admission_envelope_bytes
        # across RAM tiers for explicit limits, headless_max, and tighter budgets.
        for ram_gib in (8, 16, 24, 32, 48, 64, 96, 128, 192, 512):
            ram = ram_gib * GIB
            for limit_gib in (4, 8, 15, 22, 30, 40, 80, 104, 120, 200, 500):
                limit = limit_gib * GIB
                pm = mp.plan_memory(
                    total_ram_bytes=ram,
                    model_weights_bytes=2 * GIB,
                    kv_bytes_per_token=16384,
                    model_max_context=32768,
                    usable_bytes_override=limit,
                    usable_bytes_explicit=True,
                    wired_limit_bytes=0,
                )
                adm = mp.admission_envelope_bytes(
                    ram,
                    explicit_limit_bytes=limit,
                    wired_limit_bytes=0,
                )
                assert pm.usable_bytes == adm, (ram_gib, limit_gib, pm.usable_bytes, adm)
            pm_max = mp.plan_memory(
                total_ram_bytes=ram,
                model_weights_bytes=2 * GIB,
                kv_bytes_per_token=16384,
                model_max_context=32768,
                headless_max=True,
                wired_limit_bytes=0,
            )
            adm_max = mp.admission_envelope_bytes(
                ram,
                headless_max=True,
                wired_limit_bytes=0,
            )
            assert pm_max.usable_bytes == adm_max, (ram_gib, pm_max.usable_bytes, adm_max)

    def test_resolve_explicit_memory_limit_helper(self):
        assert mp.resolve_explicit_memory_limit(None, total_ram_bytes=128 * GIB) == (None, False)
        assert mp.resolve_explicit_memory_limit("", total_ram_bytes=128 * GIB) == (None, False)
        assert mp.resolve_explicit_memory_limit("max", total_ram_bytes=128 * GIB) == (
            112 * GIB,
            True,
        )
        assert mp.resolve_explicit_memory_limit("ALL", total_ram_bytes=128 * GIB) == (
            112 * GIB,
            True,
        )
        assert mp.resolve_explicit_memory_limit("104G", total_ram_bytes=128 * GIB) == (
            104 * GIB,
            False,
        )
        assert mp.resolve_explicit_memory_limit(64 * GIB, total_ram_bytes=128 * GIB) == (
            64 * GIB,
            False,
        )
        assert mp.resolve_explicit_memory_limit("bogus", total_ram_bytes=128 * GIB) == (
            None,
            False,
        )


# ---------------------------------------------------------------------------
# 3. ple_pinned_metadata_bytes One-Time Fixed Commitment Pricing
# ---------------------------------------------------------------------------


class TestPlePinnedMetadataPricing:
    def test_ple_pinned_metadata_charged_once_across_lanes_and_in_plan_memory(self):
        cfg = _flash_next_cfg()
        pin_bytes = int(5.960 * GIB)
        bd_bytes = 473 * 1000 * 1000
        profile_pinned = mp.ModelMemoryProfile(
            model_weights_bytes=69 * GIB,
            config=cfg,
            has_mtp=True,
            sparse_crossover_tokens=4096,
            block_drafter_bytes=bd_bytes,
            ple_pinned_metadata_bytes=pin_bytes,
        )
        profile_unpinned = mp.ModelMemoryProfile(
            model_weights_bytes=69 * GIB,
            config=cfg,
            has_mtp=True,
            sparse_crossover_tokens=4096,
            block_drafter_bytes=bd_bytes,
            ple_pinned_metadata_bytes=0,
        )
        b1_pin = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile_pinned,
            context_len=32768,
            lanes=1,
            chunk_size=4096,
        )
        b4_pin = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile_pinned,
            context_len=32768,
            lanes=4,
            chunk_size=4096,
        )
        b1_unpin = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile_unpinned,
            context_len=32768,
            lanes=1,
            chunk_size=4096,
        )

        # Charged ONCE regardless of lane count.
        assert b1_pin.ple_pinned_metadata_bytes == pin_bytes
        assert b4_pin.ple_pinned_metadata_bytes == pin_bytes
        assert b1_pin.fixed_commitments_bytes == 69 * GIB + bd_bytes + pin_bytes
        assert b4_pin.fixed_commitments_bytes == b1_pin.fixed_commitments_bytes
        assert (
            b1_pin.total_projected_peak_bytes - b1_unpin.total_projected_peak_bytes
            == pin_bytes
        )
        assert b1_pin.to_dict()["ple_pinned_metadata_bytes"] == pin_bytes
        assert "ple_pinned_metadata_bytes" not in b1_unpin.to_dict()

        # Dict profile + kwarg override also work.
        b_override = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile_pinned,
            context_len=32768,
            lanes=1,
            chunk_size=4096,
            ple_pinned_metadata_bytes=0,
        )
        assert b_override.ple_pinned_metadata_bytes == 0
        assert b_override.total_projected_peak_bytes == b1_unpin.total_projected_peak_bytes

        # plan_memory & bank_dynamic_ceiling deduct ple_pinned_metadata_bytes once.
        p_pin = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=69 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            ple_pinned_metadata_bytes=pin_bytes,
        )
        p_unpin = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=69 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            ple_pinned_metadata_bytes=0,
        )
        assert p_pin.ple_pinned_metadata_bytes == pin_bytes
        assert p_pin.to_dict()["ple_pinned_metadata_bytes"] == pin_bytes
        assert "ple_pinned_metadata_bytes" not in p_unpin.to_dict()
        assert (
            mp.bank_dynamic_ceiling(p_unpin, working_set_bytes=2 * GIB)
            - mp.bank_dynamic_ceiling(p_pin, working_set_bytes=2 * GIB)
            == pin_bytes
        )


# ---------------------------------------------------------------------------
# 4. Pi / Agent Session Bank Alignment & 3-Surface Parity
# ---------------------------------------------------------------------------


class TestAgentSessionBankAndMemoryLimitParity:
    @pytest.mark.parametrize(
        "client",
        ["pi", "opencode", "hermes", "claude-code", "codex", "deepseek-harness"],
    )
    @pytest.mark.parametrize("seat_gib", [16, 32, 64, 96, 128])
    def test_agent_presets_do_not_hard_cap_session_bank_entries(
        self, client: str, seat_gib: int
    ):
        env = ll.agent_env_block(client, seat_gib * GIB)
        assert "MTPLX_SESSION_BANK_MAX_ENTRIES" not in env
        assert env["MTPLX_SESSION_BANK_MAX_BYTES"] == "auto"
        assert env["MTPLX_SESSION_BANK_PER_SESSION_BYTES"] == "auto"

    def test_recommended_session_bank_max_entries_scales_with_lanes(self):
        assert mp.recommended_session_bank_max_entries(128 * GIB, max_lanes=1) == 64
        assert mp.recommended_session_bank_max_entries(128 * GIB, max_lanes=16) == 64
        assert mp.recommended_session_bank_max_entries(128 * GIB, max_lanes=24) == 72
        assert mp.recommended_session_bank_max_entries(32 * GIB, max_lanes=4) == 24
        assert mp.recommended_session_bank_max_entries(32 * GIB, max_lanes=12) == 36

    def test_bounded_minimal_and_user_overrides_preserved_after_agent_defaults(self):
        # Explicit bounded choice wins.
        bounded_env: dict[str, str] = {}
        public._apply_ram_session_cache_env(
            bounded_env,
            SimpleNamespace(
                ram_session_cache_policy="bounded",
                ram_session_block_prefix_restore=True,
                ram_session_cache_max_entries=12,
                ram_session_cache_max_size="8G",
                ram_session_cache_per_session_max_size="4G",
            ),
        )
        public._apply_pi_history_budget_env_defaults(bounded_env)
        assert bounded_env["MTPLX_SESSION_BANK_MAX_ENTRIES"] == "12"
        assert bounded_env["MTPLX_SESSION_BANK_MAX_BYTES"] == "8G"
        assert bounded_env["MTPLX_SESSION_BANK_PER_SESSION_BYTES"] == "4G"

        # Explicit minimal choice wins.
        minimal_env: dict[str, str] = {}
        public._apply_ram_session_cache_env(
            minimal_env,
            SimpleNamespace(ram_session_cache_policy="minimal"),
        )
        public._apply_pi_history_budget_env_defaults(minimal_env)
        assert minimal_env["MTPLX_SESSION_BANK_MAX_ENTRIES"] == "1"
        assert minimal_env["MTPLX_SESSION_BANK_MAX_BYTES"] == "1G"

        # Explicit shell env override is preserved untouched.
        user_env = {"MTPLX_SESSION_BANK_MAX_ENTRIES": "96"}
        public._apply_pi_history_budget_env_defaults(user_env)
        assert user_env["MTPLX_SESSION_BANK_MAX_ENTRIES"] == "96"

    def test_start_dry_run_forwards_memory_limit_for_pi_opencode_and_hermes(
        self, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("MTPLX_OPENCODE_CONFIG", str(tmp_path / "opencode.json"))
        monkeypatch.setenv("MTPLX_OPENCODE_DESKTOP_SETTINGS_STORE", str(tmp_path / "d.dat"))
        for client in ("opencode", "hermes"):
            code = main(
                [
                    "start",
                    client,
                    "--dry-run",
                    "--json",
                    "--model",
                    "models/example",
                    "--memory-limit",
                    "max",
                    "--yes",
                ]
            )
            payload = json.loads(capsys.readouterr().out)
            assert code == 0
            assert "--memory-limit max" in payload[client]["server_command"]

    @pytest.mark.parametrize(
        "toml_body, expected_env",
        [
            (
                (
                    'ram_session_cache_policy = "bounded"\n'
                    "ram_session_cache_max_entries = 3\n"
                    'ram_session_cache_max_size = "2G"\n'
                    'ram_session_cache_per_session_max_size = "1G"\n'
                    "ram_session_block_prefix_restore = false\n"
                ),
                {
                    "MTPLX_SESSION_BANK_MAX_ENTRIES": "3",
                    "MTPLX_SESSION_BANK_MAX_BYTES": "2G",
                    "MTPLX_SESSION_BANK_PER_SESSION_BYTES": "1G",
                    "MTPLX_SESSION_BLOCK_PREFIX_RESTORE": "0",
                },
            ),
            (
                'ram_session_cache_policy = "minimal"\n',
                {
                    "MTPLX_SESSION_BANK_MAX_ENTRIES": "1",
                    "MTPLX_SESSION_BANK_MAX_BYTES": "1G",
                    "MTPLX_SESSION_BANK_PER_SESSION_BYTES": "1G",
                    "MTPLX_SESSION_BLOCK_PREFIX_RESTORE": "0",
                },
            ),
        ],
    )
    def test_saved_ram_cache_policy_survives_toml_parser_config_pi_handoff_to_serve_env(
        self, monkeypatch, tmp_path: Path, capsys, toml_body: str, expected_env: dict[str, str]
    ):
        from mtplx.config import apply_user_config

        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(toml_body, encoding="utf-8")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("MTPLX_CONFIG", str(cfg_path))
        for env_key in (
            "MTPLX_SESSION_BANK_MAX_ENTRIES",
            "MTPLX_SESSION_BANK_MAX_BYTES",
            "MTPLX_SESSION_BANK_PER_SESSION_BYTES",
            "MTPLX_SESSION_BLOCK_PREFIX_RESTORE",
        ):
            monkeypatch.delenv(env_key, raising=False)

        fake_inspection = {
            "compatibility": {"tier": "verified", "can_run": True, "exit_code": 0},
            "recommended_backend": "qwen4_moe",
            "mtp_arch": "qwen4_moe",
        }
        monkeypatch.setattr(
            public,
            "_resolve_runtime_model_path",
            lambda model, cache_dir=None, **_kw: (str(model), None),
        )
        monkeypatch.setattr(
            public,
            "_model_gate",
            lambda model, unsafe_force_unverified=False, yes=False: (fake_inspection, None),
        )
        monkeypatch.setattr(public, "_port_is_busy", lambda host, port: False)
        monkeypatch.setattr(
            public,
            "_preflight_occupied_port_compatibility",
            lambda args, *, target, runtime_model: None,
        )
        monkeypatch.setattr(
            public,
            "_quickstart_pi_payload",
            lambda args, *, write_config=False, inspection=None: {
                "installed": True,
                "config_written": False,
                "command": "pi",
            },
        )
        monkeypatch.setattr(
            public,
            "_quickstart_print_pi_handoff",
            lambda args, *, runtime_model, pi: None,
        )

        # Direct serve route: temporary TOML -> real parser -> real config loader -> serve dry-run env.
        parser = build_parser()
        serve_parsed = parser.parse_args(
            [
                "serve",
                "--model",
                "models/example",
                "--memory-limit",
                "104G",
                "--dry-run",
                "--json",
                "--yes",
            ]
        )
        apply_user_config(serve_parsed)
        assert public.cmd_serve_public(serve_parsed) == 0
        direct_payload = json.loads(capsys.readouterr().out)

        # Shared start pi handoff route: temporary TOML -> real parser -> real config loader
        # -> _quickstart_run_pi -> _with_server_policy_args -> real cmd_serve_public dry-run env.
        pi_parsed = parser.parse_args(
            [
                "start",
                "pi",
                "--model",
                "models/example",
                "--memory-limit",
                "104G",
                "--json",
                "--yes",
            ]
        )
        apply_user_config(pi_parsed)
        real_cmd_serve = public.cmd_serve_public

        def _dry_run_serve(ns):
            ns.dry_run = True
            return real_cmd_serve(ns)

        monkeypatch.setattr(public, "cmd_serve_public", _dry_run_serve)
        assert (
            public._quickstart_run_pi(
                pi_parsed,
                runtime_model="models/example",
                inspection=fake_inspection,
            )
            == 0
        )
        pi_payload = json.loads(capsys.readouterr().out)

        for key, expected_val in expected_env.items():
            assert direct_payload["env"][key] == expected_val
            assert pi_payload["env"][key] == expected_val
        assert "--memory-limit 104G" in direct_payload["server_command"]
        assert "--memory-limit 104G" in pi_payload["server_command"]

        # target-default keeps Pi free of a launcher entry cap while preserving auto byte budgets.
        cfg_path.write_text('ram_session_cache_policy = "target-default"\n', encoding="utf-8")
        pi_default = parser.parse_args(
            [
                "start",
                "pi",
                "--model",
                "models/example",
                "--json",
                "--yes",
            ]
        )
        apply_user_config(pi_default)
        assert (
            public._quickstart_run_pi(
                pi_default,
                runtime_model="models/example",
                inspection=fake_inspection,
            )
            == 0
        )
        pi_default_payload = json.loads(capsys.readouterr().out)
        assert "MTPLX_SESSION_BANK_MAX_ENTRIES" not in pi_default_payload["env"]
        assert pi_default_payload["env"]["MTPLX_SESSION_BANK_MAX_BYTES"] == "auto"
        assert pi_default_payload["env"]["MTPLX_SESSION_BANK_PER_SESSION_BYTES"] == "auto"
        assert pi_default_payload["env"]["MTPLX_SESSION_BLOCK_PREFIX_RESTORE"] == "1"


# ---------------------------------------------------------------------------
# 5. `mtplx optimize-ngram` CLI Registration, Preflight & Delegation
# ---------------------------------------------------------------------------


class TestOptimizeNgramCLI:
    def test_optimize_ngram_registered_and_parses_flags(self):
        parser = build_parser()
        parsed = parser.parse_args(
            [
                "optimize-ngram",
                "/models/flash-next",
                "--out",
                "/cache/ngram-dir",
                "--chunk-rows",
                "1024",
                "--min-free-gib",
                "80",
                "--dry-run",
                "--json",
            ]
        )
        assert parsed.command == "optimize-ngram"
        assert parsed.source == "/models/flash-next"
        assert parsed.out == "/cache/ngram-dir"
        assert parsed.chunk_rows == 1024
        assert parsed.min_free_gib == 80.0
        assert parsed.dry_run is True
        assert parsed.json is True

        # CLI help documents N2's cache-directory convention, not a separate legacy path.
        subparser = parser._subparsers._group_actions[0].choices["optimize-ngram"]
        help_text = subparser.format_help()
        assert "~/.mtplx/ngram-cache" in help_text
        assert "MTPLX_NGRAM_CACHE_DIR" in help_text
        assert "cache/ngram-rows" not in help_text

    def test_bad_paths_and_segmented_sources_fail_explicitly(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("MTPLX_NGRAM_CACHE_DIR", raising=False)
        monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)

        # Missing source path.
        rc = main(["optimize-ngram", str(tmp_path / "does-not-exist"), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["ok"] is False
        assert out["error"] == "source_not_found"

        # Directory without n-gram table.
        empty_dir = tmp_path / "empty-model"
        empty_dir.mkdir()
        rc = main(["optimize-ngram", str(empty_dir), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["error"] == "ngram_table_not_found"

        # Segmented source directory AND direct shard file are preserved untouched and rejected on dry-run & build.
        seg_dir = tmp_path / "segmented-model"
        seg_dir.mkdir()
        shard = seg_dir / "ngram-table-shard-00001.safetensors"
        shard.write_bytes(b"segmented-payload")
        for extra_flags in ([], ["--dry-run"]):
            rc = main(["optimize-ngram", str(seg_dir), *extra_flags, "--json"])
            out = json.loads(capsys.readouterr().out)
            assert rc == 2
            assert out["ok"] is False
            assert out["status"] == "skipped_segmented"
            assert out["error"] == "segmented_ngram_source"
            assert shard.read_bytes() == b"segmented-payload"

            rc = main(["optimize-ngram", str(shard), *extra_flags, "--json"])
            out = json.loads(capsys.readouterr().out)
            assert rc == 2
            assert out["ok"] is False
            assert out["status"] == "skipped_segmented"
            assert out["error"] == "segmented_ngram_source"
            assert shard.read_bytes() == b"segmented-payload"

        # Corrupted source file (placed in its own directory outside HOME).
        bad_dir = tmp_path / "bad-pack"
        bad_dir.mkdir()
        corrupt = bad_dir / "bad.safetensors"
        corrupt.write_bytes(b"not-a-valid-safetensors-file")
        rc = main(["optimize-ngram", str(corrupt), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["error"] == "invalid_ngram_source"

        # Output inside the model pack is refused on BOTH dry-run and build (dir AND file).
        pack_dir = tmp_path / "pack"
        src = _write_synthetic_ngram_table(pack_dir / "ngram-table.safetensors")
        for bad_out in (pack_dir / "nested-cache", pack_dir / "nested.safetensors"):
            for extra_flags in (["--dry-run"], []):
                rc = main(
                    [
                        "optimize-ngram",
                        str(pack_dir),
                        "--out",
                        str(bad_out),
                        *extra_flags,
                        "--json",
                    ]
                )
                out = json.loads(capsys.readouterr().out)
                assert rc == 2
                assert out["ok"] is False
                assert out["error"] == "output_inside_model_dir"

        # Existing unrelated file passed to --out refuses to overwrite.
        unrelated = tmp_path / "existing.safetensors"
        unrelated.write_bytes(b"do-not-overwrite")
        rc = main(
            [
                "optimize-ngram",
                str(src),
                "--out",
                str(unrelated),
                "--dry-run",
                "--json",
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["error"] == "output_exists"
        assert unrelated.read_bytes() == b"do-not-overwrite"

        # Min free GiB below 60 GiB safety floor is rejected even on dry-run.
        rc = main(
            [
                "optimize-ngram",
                str(src),
                "--out",
                str(tmp_path / "cache-dir"),
                "--min-free-gib",
                "10",
                "--dry-run",
                "--json",
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["error"] == "invalid_min_free_gib"

    def test_disk_floor_and_lock_enforced_before_writing(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("MTPLX_NGRAM_CACHE_DIR", raising=False)
        src = _write_synthetic_ngram_table(tmp_path / "pack" / "ngram-table.safetensors")
        cache_dir = tmp_path / "cache"
        monkeypatch.setattr(
            public.shutil,
            "disk_usage",
            lambda _p: SimpleNamespace(total=500 * GIB, used=450 * GIB, free=50 * GIB),
        )
        # Dry run reports blocked status explicitly.
        rc = main(["optimize-ngram", str(src), "--out", str(cache_dir), "--dry-run", "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 1
        assert out["ok"] is False
        assert out["status"] == "dry_run_blocked"
        assert out["error"] == "insufficient_disk_space"
        assert out["disk_ok"] is False

        # Build refuses with insufficient_disk_space and creates no cache file.
        rc = main(["optimize-ngram", str(src), "--out", str(cache_dir), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 1
        assert out["ok"] is False
        assert out["error"] == "insufficient_disk_space"
        assert out["disk_ok"] is False
        assert not cache_dir.exists()

    def test_dry_run_build_reuse_env_dir_and_lock_refusal(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("MTPLX_NGRAM_CACHE_DIR", raising=False)
        monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
        pack_dir = tmp_path / "Qwen3.8-Flash-Next-Pack"
        src = _write_synthetic_ngram_table(pack_dir / "ngram-table.safetensors", rows=16)
        original_bytes = src.read_bytes()
        monkeypatch.setattr(
            public.shutil,
            "disk_usage",
            lambda _p: SimpleNamespace(total=1000 * GIB, used=200 * GIB, free=800 * GIB),
        )

        # Dry run resolves N2's default external cache under ~/.mtplx/ngram-cache/.
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run", "--json"])
        dry = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert dry["ok"] is True
        assert dry["status"] == "dry_run"
        assert dry["dry_run"] is True
        assert dry["disk_ok"] is True
        assert dry["auto_discovered"] is True
        assert dry["rows"] == 16
        assert ".mtplx/ngram-cache/ngram-rows-" in dry["output"]
        assert not Path(dry["output"]).exists()

        # Holding the destination lock refuses concurrent build without writing the cache file.
        planned_out = Path(dry["output"])
        planned_out.parent.mkdir(parents=True, exist_ok=True)
        lock_path = planned_out.parent / f".{planned_out.name}.lock"
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rc = main(["optimize-ngram", str(pack_dir), "--chunk-rows", "8", "--json"])
            locked = json.loads(capsys.readouterr().out)
            assert rc == 1
            assert locked["ok"] is False
            assert locked["status"] == "locked"
            assert locked["locked"] is True
            assert locked["error"] == "optimization_locked"
            assert not planned_out.exists()
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

        # Real conversion writes bit-exact interleaved cache + manifest and preserves source untouched.
        rc = main(["optimize-ngram", str(pack_dir), "--chunk-rows", "8", "--json"])
        built = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert built["ok"] is True
        assert built["status"] == "optimized"
        assert built["optimized"] is True
        assert built["reused"] is False
        assert built["dry_run"] is False
        assert built["all_rows_bit_exact"] is True
        assert built["rows"] == 16
        out_path = Path(built["output"])
        assert out_path == planned_out
        assert out_path.is_file()
        assert (out_path.parent / "ngram-cache-manifest.json").is_file()
        assert src.read_bytes() == original_bytes

        # Re-running reuses the verified cache cleanly instead of failing.
        rc = main(["optimize-ngram", str(pack_dir), "--json"])
        reused = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert reused["ok"] is True
        assert reused["status"] == "already_optimized"
        assert reused["optimized"] is True
        assert reused["reused"] is True
        assert reused["output"] == str(out_path)

        # MTPLX_NGRAM_CACHE_DIR overrides the default cache directory on dry-run & build.
        custom_env_dir = tmp_path / "env-ngram-cache"
        monkeypatch.setenv("MTPLX_NGRAM_CACHE_DIR", str(custom_env_dir))
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run", "--json"])
        env_dry = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert env_dry["status"] == "dry_run"
        assert env_dry["auto_discovered"] is True
        assert Path(env_dry["cache_dir"]) == custom_env_dir.resolve()
        assert Path(env_dry["output"]).parent == custom_env_dir.resolve()

    def test_delegates_directly_to_n2_optimizer_for_all_receipts_json_and_text(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        from mtplx import ngram_row_layout

        pack_dir = tmp_path / "model-pack"
        pack_dir.mkdir()
        cache_dir = tmp_path / "ext-cache"
        cache_file = cache_dir / "ngram-rows-abc123-def456.safetensors"

        class _FakeLockError(RuntimeError):
            pass

        class _FakeDiskError(OSError):
            pass

        calls: list[dict] = []
        behavior: dict[str, object] = {}

        def _fake_optimizer(
            model_dir,
            *,
            output_dir=None,
            output_path=None,
            dry_run=False,
            min_free_gib=60.0,
            chunk_rows=262144,
        ):
            calls.append(
                {
                    "model_dir": Path(model_dir),
                    "output_dir": output_dir,
                    "output_path": output_path,
                    "dry_run": dry_run,
                    "min_free_gib": min_free_gib,
                    "chunk_rows": chunk_rows,
                }
            )
            outcome = behavior["outcome"]
            if isinstance(outcome, BaseException):
                raise outcome
            return dict(outcome)

        def _forbid_convert(*_args, **_kwargs):
            raise AssertionError("CLI must delegate to optimize_ngram_for_model, not convert")

        monkeypatch.setattr(ngram_row_layout, "optimize_ngram_for_model", _fake_optimizer, raising=False)
        monkeypatch.setattr(ngram_row_layout, "NgramOptimizationLockError", _FakeLockError, raising=False)
        monkeypatch.setattr(ngram_row_layout, "NgramDiskSpaceError", _FakeDiskError, raising=False)
        monkeypatch.setattr(
            ngram_row_layout,
            "default_cache_dir",
            lambda output_dir=None: (
                Path(output_dir).expanduser().resolve()
                if output_dir is not None
                else cache_dir.resolve()
            ),
            raising=False,
        )
        monkeypatch.setattr(ngram_row_layout, "convert", _forbid_convert)

        # 1. Built receipt (JSON + text)
        behavior["outcome"] = {
            "status": "optimized",
            "optimized": True,
            "reused": False,
            "dry_run": False,
            "source": str(pack_dir / "ngram-table.safetensors"),
            "output": str(cache_file),
            "cache_dir": str(cache_dir),
            "rows": 32,
            "row_bytes": 40,
            "bytes": 1280,
            "estimated_output_bytes": 2048,
            "elapsed_s": 0.4,
            "all_rows_bit_exact": True,
            "replacing_stale": True,
            "min_free_gib": 75.0,
        }
        rc = main(["optimize-ngram", str(pack_dir), "--chunk-rows", "16", "--min-free-gib", "75", "--json"])
        built_json = json.loads(capsys.readouterr().out)
        assert rc == 0 and built_json["ok"] is True and built_json["status"] == "optimized"
        assert calls[-1]["chunk_rows"] == 16 and calls[-1]["min_free_gib"] == 75.0
        assert calls[-1]["output_dir"] is None and calls[-1]["dry_run"] is False

        rc = main(["optimize-ngram", str(pack_dir)])
        built_text = capsys.readouterr().out
        assert rc == 0 and "Built bit-exact interleaved n-gram cache (replaced stale cache)" in built_text
        assert "Auto-discovery" in built_text

        # 2. Reused receipt (JSON + text)
        behavior["outcome"] = {
            "status": "already_optimized",
            "optimized": True,
            "reused": True,
            "dry_run": False,
            "source": str(pack_dir / "ngram-table.safetensors"),
            "output": str(cache_file),
            "cache_dir": str(cache_dir),
            "rows": 32,
            "row_bytes": 40,
            "bytes": 1280,
            "estimated_output_bytes": 2048,
            "all_rows_bit_exact": True,
            "min_free_gib": 60.0,
        }
        rc = main(["optimize-ngram", str(pack_dir), "--json"])
        reused_json = json.loads(capsys.readouterr().out)
        assert rc == 0 and reused_json["ok"] is True and reused_json["reused"] is True
        rc = main(["optimize-ngram", str(pack_dir)])
        reused_text = capsys.readouterr().out
        assert rc == 0 and "Reused verified bit-exact interleaved n-gram cache" in reused_text

        # 3. Segmented receipt (JSON + text)
        behavior["outcome"] = {
            "status": "skipped_segmented",
            "optimized": False,
            "reused": False,
            "dry_run": True,
            "reason": "segmented_source_preserved",
            "source": None,
            "sources": [str(pack_dir / "ngram-table-shard-00001.safetensors")],
            "output": None,
            "estimated_output_bytes": 0,
            "min_free_gib": 60.0,
        }
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run", "--json"])
        seg_json = json.loads(capsys.readouterr().out)
        assert rc == 2 and seg_json["ok"] is False and seg_json["status"] == "skipped_segmented"
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run"])
        seg_err = capsys.readouterr().err
        assert rc == 2 and "Skipped (segmented)" in seg_err

        # 4. Dry-run blocked (disk + read-only) & build blocked (JSON + text)
        behavior["outcome"] = {
            "status": "dry_run_blocked",
            "optimized": False,
            "reused": False,
            "dry_run": True,
            "source": str(pack_dir / "ngram-table.safetensors"),
            "output": str(cache_file),
            "cache_dir": str(cache_dir),
            "free_bytes": 40 * GIB,
            "free_after_bytes": 39 * GIB,
            "estimated_output_bytes": 1 * GIB,
            "sufficient_disk_space": False,
            "writable": True,
        }
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run", "--json"])
        blk_json = json.loads(capsys.readouterr().out)
        assert rc == 1 and blk_json["ok"] is False and blk_json["error"] == "insufficient_disk_space"
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run"])
        blk_err = capsys.readouterr().err
        assert rc == 1 and "Dry run blocked" in blk_err

        behavior["outcome"] = {**behavior["outcome"], "sufficient_disk_space": True, "writable": False}
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run", "--json"])
        ro_json = json.loads(capsys.readouterr().out)
        assert rc == 1 and ro_json["error"] == "output_not_writable"

        behavior["outcome"] = _FakeDiskError("Insufficient free disk space")
        rc = main(["optimize-ngram", str(pack_dir), "--json"])
        disk_json = json.loads(capsys.readouterr().out)
        assert rc == 1 and disk_json["status"] == "blocked" and disk_json["error"] == "insufficient_disk_space"
        rc = main(["optimize-ngram", str(pack_dir)])
        assert rc == 1 and "Blocked:" in capsys.readouterr().err

        # 5. Locked receipt (JSON + text)
        behavior["outcome"] = _FakeLockError("Another interleaved n-gram conversion is already running")
        rc = main(["optimize-ngram", str(pack_dir), "--json"])
        lock_json = json.loads(capsys.readouterr().out)
        assert rc == 1 and lock_json["ok"] is False and lock_json["status"] == "locked"
        assert lock_json["locked"] is True and lock_json["error"] == "optimization_locked"
        rc = main(["optimize-ngram", str(pack_dir)])
        assert rc == 1 and "Locked:" in capsys.readouterr().err
