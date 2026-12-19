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

import json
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
    def test_untouched_g5_defaults_remain_locked_until_replay_flips_on(self, monkeypatch):
        monkeypatch.delenv("MTPLX_ALLOW_RAISED_WIRED_UPLIFT", raising=False)
        assert mp.DEFAULT_ALLOW_RAISED_WIRED_UPLIFT is False
        assert mp.raised_wired_uplift_enabled() is False

        # Untouched G5 defaults preserved even with high wired_limit_bytes.
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=0) == 90 * GIB
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=96 * GIB) == 90 * GIB
        assert mp.usable_engine_bytes(128 * GIB, wired_limit_bytes=120 * GIB) == 90 * GIB
        assert mp.usable_engine_bytes(192 * GIB, wired_limit_bytes=180 * GIB) == 144 * GIB
        assert mp.usable_engine_bytes(512 * GIB, wired_limit_bytes=400 * GIB) == 192 * GIB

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

        # recommended_max_lanes grows when explicit limit lifts above 90 GiB.
        lanes_90 = mp.recommended_max_lanes(128, profile, 32768)
        lanes_112 = mp.recommended_max_lanes(
            128, profile, 32768, explicit_limit_bytes=112 * GIB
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
        # Option B active at 120 GiB wire -> 112 GiB admitted at 256K!
        b_opt_b = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=262144,
            lanes=1,
            chunk_size=4096,
            wired_limit_bytes=120 * GIB,
            allow_raised_wired_uplift=True,
        )
        assert b_opt_b.admitted is True
        assert b_opt_b.usable_engine_bytes == 112 * GIB
        assert b_opt_b.os_headroom_bytes == 16 * GIB

        # Option B inactive (default) -> 90 GiB envelope.
        b_default = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=profile,
            context_len=32768,
            lanes=1,
            chunk_size=4096,
            wired_limit_bytes=120 * GIB,
            allow_raised_wired_uplift=False,
        )
        assert b_default.usable_engine_bytes == 90 * GIB
        assert b_default.os_headroom_bytes == 38 * GIB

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
        p_explicit = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=70 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            explicit_limit_bytes=104 * GIB,
            enforce_os_headroom_floor=True,
        )
        assert p_explicit.usable_bytes == 104 * GIB
        assert p_explicit.usable_source == "metal_limit"

        p_clamped = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=70 * GIB,
            kv_bytes_per_token=24576,
            model_max_context=262144,
            explicit_limit_bytes=120 * GIB,
            enforce_os_headroom_floor=True,
        )
        assert p_clamped.usable_bytes == 112 * GIB

        p_8g_max = mp.plan_memory(
            total_ram_bytes=8 * GIB,
            model_weights_bytes=3 * GIB,
            kv_bytes_per_token=16384,
            model_max_context=32768,
            headless_max=True,
            enforce_os_headroom_floor=True,
        )
        assert p_8g_max.usable_bytes == 6 * GIB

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
                "/cache/out.safetensors",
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
        assert parsed.out == "/cache/out.safetensors"
        assert parsed.chunk_rows == 1024
        assert parsed.min_free_gib == 80.0
        assert parsed.dry_run is True
        assert parsed.json is True

    def test_bad_paths_and_segmented_sources_fail_explicitly(
        self, tmp_path: Path, capsys
    ):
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

        # Segmented source directory is preserved untouched and fails explicitly.
        seg_dir = tmp_path / "segmented-model"
        seg_dir.mkdir()
        shard = seg_dir / "ngram-table-shard-00001.safetensors"
        shard.write_bytes(b"segmented-payload")
        rc = main(["optimize-ngram", str(seg_dir), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["error"] == "segmented_ngram_source"
        assert shard.read_bytes() == b"segmented-payload"

        # Corrupted source file.
        corrupt = tmp_path / "bad.safetensors"
        corrupt.write_bytes(b"not-a-valid-safetensors-file")
        rc = main(["optimize-ngram", str(corrupt), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["error"] == "invalid_ngram_source"

        # Min free GiB below 60 GiB safety floor is rejected.
        src = _write_synthetic_ngram_table(tmp_path / "pack" / "ngram-table.safetensors")
        rc = main(
            [
                "optimize-ngram",
                str(src),
                "--out",
                str(tmp_path / "out.safetensors"),
                "--min-free-gib",
                "10",
                "--dry-run",
                "--json",
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert out["error"] == "invalid_min_free_gib"

    def test_disk_floor_enforced_before_writing(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        src = _write_synthetic_ngram_table(tmp_path / "pack" / "ngram-table.safetensors")
        dest = tmp_path / "cache" / "out.safetensors"
        monkeypatch.setattr(
            public.shutil,
            "disk_usage",
            lambda _p: SimpleNamespace(total=500 * GIB, used=450 * GIB, free=50 * GIB),
        )
        rc = main(["optimize-ngram", str(src), "--out", str(dest), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 1
        assert out["ok"] is False
        assert out["error"] == "insufficient_disk_space"
        assert out["disk_ok"] is False
        assert not dest.exists()

    def test_dry_run_and_real_conversion_delegate_lazily_and_preserve_source(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        pack_dir = tmp_path / "Qwen3.8-Flash-Next-Pack"
        src = _write_synthetic_ngram_table(pack_dir / "ngram-table.safetensors", rows=16)
        original_bytes = src.read_bytes()
        monkeypatch.setattr(
            public.shutil,
            "disk_usage",
            lambda _p: SimpleNamespace(total=1000 * GIB, used=200 * GIB, free=800 * GIB),
        )

        # Dry run from model directory resolves default external cache under ~/.mtplx/cache/ngram-rows/.
        rc = main(["optimize-ngram", str(pack_dir), "--dry-run", "--json"])
        dry = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert dry["ok"] is True
        assert dry["dry_run"] is True
        assert dry["disk_ok"] is True
        assert dry["rows"] == 16
        assert ".mtplx/cache/ngram-rows/" in dry["output"]
        assert not Path(dry["output"]).exists()

        # Real conversion writes bit-exact interleaved cache and preserves source untouched.
        rc = main(["optimize-ngram", str(pack_dir), "--chunk-rows", "8", "--json"])
        built = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert built["ok"] is True
        assert built["dry_run"] is False
        assert built["all_rows_bit_exact"] is True
        assert built["rows"] == 16
        out_path = Path(built["output"])
        assert out_path.is_file()
        assert src.read_bytes() == original_bytes

        # Re-running against an existing output refuses to overwrite.
        rc = main(["optimize-ngram", str(src), "--out", str(out_path), "--json"])
        dup = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert dup["error"] == "output_exists"
