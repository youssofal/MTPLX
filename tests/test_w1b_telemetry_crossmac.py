"""CPU-only unit tests for Wave 1B telemetry, CLI parity, and cross-Mac fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
import tomllib
import weakref

import pytest

from mtplx import cli, launch_lane as ll, model_catalog as mc, profiles, version as mtplx_version
from mtplx.backends import fences
from mtplx.commands import public
from mtplx.engine import contracts, coverage, runtime as engine_runtime, sites
from mtplx.engine.site import MONOTONIC_COUNTER_KEYS, RESTING, WARMING, ReplaySite, _TIMING_SAMPLES
from mtplx.kernels import ple_gpu_resident as ple

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Red V3 badge coverage (mtplx/engine/coverage.py)
# ---------------------------------------------------------------------------


def test_served_backends_includes_qwen4_moe_and_qwen4(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = [
        "inkling2_loop",
        "qwen4_exp",
        "qwen4_moe",
        "qwen4",
        "qwen3_5_moe",
        "qwen3_5",
        "nemochonk",
    ]
    assert list(coverage.SERVED_BACKENDS) == expected
    assert "qwen4_moe" in coverage.SERVED_BACKENDS
    assert "qwen4" in coverage.SERVED_BACKENDS

    monkeypatch.delenv(engine_runtime.SWITCH_ENV, raising=False)
    monkeypatch.setattr(engine_runtime, "available", lambda: True)
    monkeypatch.setattr(engine_runtime, "module_version", lambda: "3.0.0")
    monkeypatch.setattr(engine_runtime, "module_api", lambda: 2)
    st = coverage.status()
    assert st["active"] is True
    assert st["serves"] == expected

    monkeypatch.setattr(engine_runtime, "available", lambda: False)
    monkeypatch.setattr(engine_runtime, "unavailable", lambda: "module_missing")
    assert coverage.status()["serves"] == []

    monkeypatch.setenv(engine_runtime.SWITCH_ENV, "0")
    assert coverage.status()["serves"] == []


# ---------------------------------------------------------------------------
# 2. Honest RuntimeReceipt & monotonic ReplaySite counters
# ---------------------------------------------------------------------------


def test_runtime_receipt_zero_denominators_are_none_never_100() -> None:
    receipt = contracts.RuntimeReceipt(engine_active=True)
    assert receipt.prefill_native_pct is None
    assert receipt.draft_native_pct is None
    assert receipt.verify_native_pct is None
    assert receipt.native_round_pct is None

    payload = receipt.to_dict()
    assert payload["prefill_native_steps"] is None
    assert payload["prefill_total_steps"] == 0
    assert payload["prefill_native_pct"] is None
    assert payload["draft_native_rounds"] == 0
    assert payload["draft_total_rounds"] == 0
    assert payload["draft_native_pct"] is None
    assert payload["verify_native_rounds"] == 0
    assert payload["verify_total_rounds"] == 0
    assert payload["verify_native_pct"] is None
    assert payload["native_round_pct"] is None
    assert payload["decline_counters"] == {}
    assert payload["smode_runtime"] == {
        "mode": "lossless",
        "speculation_active": "mtp",
        "attention_quant_active": "exact",
        "kv_quant_active": "off",
        "ngram_table_active": "auto",
    }
    raw_json = json.dumps(payload)
    assert '"native_round_pct": null' in raw_json

    abi = receipt.to_abi()
    assert math.isnan(float(abi.native_round_pct))
    _, expected_size = contracts.ABI_STRUCT_EXPECTED_SIZES["RuntimeReceiptABI"]
    assert expected_size == 192

    # "No prefill capture" (None) is not "captured, zero native" (0 of 4 is 0.0%).
    measured = contracts.RuntimeReceipt(
        engine_active=True, prefill_native_steps=0, prefill_total_steps=4
    )
    assert measured.to_dict()["prefill_native_steps"] == 0
    assert measured.prefill_native_pct == 0.0


def test_runtime_receipt_native_round_pct_exact_formula() -> None:
    # Draft 0%, verify 100% -> min is 0.0 (never verify-only 100.0).
    r_zero_draft = contracts.RuntimeReceipt(
        engine_active=True,
        prefill_native_steps=3,
        prefill_total_steps=4,
        draft_native_rounds=0,
        draft_total_rounds=20,
        verify_native_rounds=20,
        verify_total_rounds=20,
        decline_counters={"expected_value_eager": 20},
        smode_runtime={"ngram_table_active": "gpu"},
        served_backends=tuple(coverage.SERVED_BACKENDS),
    )
    assert r_zero_draft.prefill_native_pct == pytest.approx(75.0)
    assert r_zero_draft.draft_native_pct == pytest.approx(0.0)
    assert r_zero_draft.verify_native_pct == pytest.approx(100.0)
    assert r_zero_draft.native_round_pct == pytest.approx(0.0)
    d = r_zero_draft.to_dict()
    assert d["smode_runtime"]["ngram_table_active"] == "gpu"
    assert d["smode_runtime"]["mode"] == "lossless"
    assert d["served_backends"] == list(coverage.SERVED_BACKENDS)

    # Draft 95%, verify 60% -> min is 60.0.
    r_verify_lower = contracts.RuntimeReceipt(
        engine_active=True,
        draft_native_rounds=19,
        draft_total_rounds=20,
        verify_native_rounds=12,
        verify_total_rounds=20,
    )
    assert r_verify_lower.native_round_pct == pytest.approx(60.0)

    # Pure AR (draft_total == 0, verify_total > 0) -> verify_native_pct.
    r_ar = contracts.RuntimeReceipt(
        engine_active=True,
        verify_native_rounds=9,
        verify_total_rounds=10,
        smode_runtime={"speculation_active": "off"},
    )
    assert r_ar.draft_native_pct is None
    assert r_ar.native_round_pct == pytest.approx(90.0)

    # Draft only (verify_total == 0) -> None.
    r_draft_only = contracts.RuntimeReceipt(
        engine_active=True,
        draft_native_rounds=10,
        draft_total_rounds=10,
        verify_total_rounds=0,
    )
    assert r_draft_only.native_round_pct is None


def test_cli_inspect_human_formats_none_round_pct_as_na(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sites, "SITES", weakref.WeakSet())  # a step of an earlier test may still be alive in this process
    model_dir = tmp_path / "plain-llama"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "llama"}\n', encoding="utf-8")
    rc = cli.main(["inspect", str(model_dir)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "round_pct=n/a" in out


def test_replay_site_monotonic_counters_survive_timing_ring_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(engine_runtime.SWITCH_ENV, "0")
    site = ReplaySite("qwen4.verify")
    assert site._samples.maxlen == _TIMING_SAMPLES == 8192

    # Push more timing samples than the bounded ring capacity.
    total_native = _TIMING_SAMPLES + 1234
    for i in range(total_native):
        site._samples.append((i, i, i, 0, 0, 0, 0, 0, i))
        site.counters["calls"] += 1
        site.counters["native"] += 1
        site.counters["native_calls"] += 1
        site.counters["timed"] += 1

    # Record compiled, resting, eager fallbacks + rerecords + builds + evictions.
    site._count(WARMING)
    site._count(WARMING)
    site._count(RESTING)
    site._count("strided_inputs")
    site.counters["rerecord_count"] += 3
    site.counters["programs_built"] += 5
    site.counters["programs_evicted"] += 2

    assert len(site._samples) == 8192
    mono = site.monotonic_counters()
    assert tuple(mono.keys()) == MONOTONIC_COUNTER_KEYS
    assert mono == {
        "native_calls": total_native,
        "compiled_calls": 2,
        "eager_calls": 1,
        "resting_calls": 1,
        "rerecord_count": 3,
        "programs_built": 5,
        "programs_evicted": 2,
    }

    snap = site.snapshot()
    site.counters["calls"] += 4
    site.counters["native"] += 4
    site.counters["native_calls"] += 4
    site._count(RESTING)
    delta_rep = site.report(since=snap)
    assert delta_rep["native_calls"] == 4
    assert delta_rep["resting_calls"] == 1
    assert delta_rep["compiled_calls"] == 0
    assert delta_rep["eager_calls"] == 0

    full_rep = site.report(since={})
    assert full_rep["native_calls"] == total_native + 4
    assert full_rep["timing_ms"]["samples"] == 8192


def test_sites_aggregate_stage_counts_uses_honest_formula() -> None:
    agg_empty = sites.aggregate_stage_counts({})
    assert agg_empty["prefill_native_pct"] is None
    assert agg_empty["draft_native_pct"] is None
    assert agg_empty["verify_native_pct"] is None
    assert agg_empty["native_round_pct"] is None

    agg = sites.aggregate_stage_counts(
        {
            "qwen4.prefill": {"calls": 10, "native": 10, "native_calls": 10, "fallback": {}},
            "qwen4.draft": {
                "calls": 10,
                "native": 7,
                "native_calls": 7,
                "eager_calls": 3,
                "fallback": {"draft_decline": 3},
            },
            "qwen4.verify": {
                "calls": 10,
                "native": 10,
                "native_calls": 10,
                "programs_built": 2,
                "programs_evicted": 1,
                "fallback": {},
            },
        }
    )
    assert agg["prefill_native_pct"] == pytest.approx(100.0)
    assert agg["draft_native_pct"] == pytest.approx(70.0)
    assert agg["verify_native_pct"] == pytest.approx(100.0)
    assert agg["native_round_pct"] == pytest.approx(70.0)
    assert agg["decline_counters"] == {"draft_decline": 3}
    assert agg["monotonic_counters"]["native_calls"] == 27
    assert agg["monotonic_counters"]["programs_built"] == 2
    assert agg["monotonic_counters"]["programs_evicted"] == 1


# ---------------------------------------------------------------------------
# 3. New CLI flags, env mapping, orthogonality, & launch_lane parity
# ---------------------------------------------------------------------------


def test_profile_runtime_knob_helpers_and_registry() -> None:
    assert "MTPLX_SPECULATION_MODE" in profiles.MODEL_RUNTIME_ENV_OVERRIDE_KEYS
    assert "MTPLX_ATTENTION_QUANT" in profiles.MODEL_RUNTIME_ENV_OVERRIDE_KEYS
    assert "MTPLX_PLE_GPU" in profiles.MODEL_RUNTIME_ENV_OVERRIDE_KEYS
    assert "MTPLX_SPECULATION_MODE" in profiles.PROFILE_ENV_USER_OVERRIDE_KEYS
    assert "MTPLX_ATTENTION_QUANT" in profiles.PROFILE_ENV_USER_OVERRIDE_KEYS
    assert "MTPLX_PLE_GPU" in profiles.PROFILE_ENV_USER_OVERRIDE_KEYS

    assert profiles.ngram_table_to_ple_gpu_env("auto") == "auto"
    assert profiles.ngram_table_to_ple_gpu_env("gpu") == "1"
    assert profiles.ngram_table_to_ple_gpu_env("ssd") == "0"
    assert profiles.runtime_knob_env(
        speculation="block-drafter", attention_quant="hc-q8", ngram_table="ssd"
    ) == {
        "MTPLX_SPECULATION_MODE": "block-drafter",
        "MTPLX_ATTENTION_QUANT": "hc-q8",
        "MTPLX_PLE_GPU": "0",
    }
    with pytest.raises(ValueError):
        profiles.normalize_speculation_mode("invalid")
    with pytest.raises(ValueError):
        profiles.normalize_attention_quant("fp4")
    with pytest.raises(ValueError):
        profiles.normalize_ngram_table_mode("nvme")


def _make_dummy_model_dir(tmp_path: Path, name: str = "dummy-model") -> Path:
    model_dir = tmp_path / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"]}),
        encoding="utf-8",
    )
    (model_dir / "model.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")
    return model_dir


@pytest.mark.parametrize("subcmd", ["serve", "start"])
def test_new_flags_registered_with_defaults_and_help(subcmd: str) -> None:
    parser = cli.build_parser()
    args = parser.parse_args([subcmd, "--dry-run"])
    assert args.speculation == "auto"
    assert args.attention_quant == "auto"
    assert args.ngram_table == "ssd"

    parsed = parser.parse_args(
        [
            subcmd,
            "--speculation",
            "block-drafter",
            "--attention-quant",
            "hc-q4",
            "--ngram-table",
            "gpu",
            "--kv-quant",
            "q8",
            "--overdrive",
            "balanced",
            "--s-mode",
            "--dry-run",
        ]
    )
    assert parsed.speculation == "block-drafter"
    assert parsed.attention_quant == "hc-q4"
    assert parsed.ngram_table == "gpu"
    assert parsed.paged_kv_quantization == "q8"
    assert parsed.overdrive == "balanced"
    assert parsed.s_mode == "smode_std"

    with pytest.raises(SystemExit):
        parser.parse_args([subcmd, "--speculation", "bogus"])
    with pytest.raises(SystemExit):
        parser.parse_args([subcmd, "--attention-quant", "bogus"])
    with pytest.raises(SystemExit):
        parser.parse_args([subcmd, "--ngram-table", "bogus"])


@pytest.mark.parametrize(
    ("ngram_val", "expected_ple_env"),
    [("auto", "auto"), ("gpu", "1"), ("ssd", "0")],
)
def test_serve_dry_run_maps_new_flags_to_env_and_warns_non_lossless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ngram_val: str,
    expected_ple_env: str,
) -> None:
    for key in ("MTPLX_SPECULATION_MODE", "MTPLX_ATTENTION_QUANT", "MTPLX_PLE_GPU"):
        monkeypatch.delenv(key, raising=False)
    model_dir = _make_dummy_model_dir(tmp_path)

    rc = cli.main(
        [
            "serve",
            "--model",
            str(model_dir),
            "--speculation",
            "mtp",
            "--attention-quant",
            "hc-q8",
            "--ngram-table",
            ngram_val,
            "--kv-quant",
            "q4",
            "--overdrive",
            "max",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["compute_mode"] == "lossless"
    assert payload["overdrive_mode"] == "max"
    assert payload["speculation"] == "mtp"
    assert payload["attention_quant"] == "hc-q8"
    assert payload["ngram_table"] == ngram_val
    assert payload["env"]["MTPLX_SPECULATION_MODE"] == "mtp"
    assert payload["env"]["MTPLX_ATTENTION_QUANT"] == "hc-q8"
    assert payload["env"]["MTPLX_PLE_GPU"] == expected_ple_env
    assert payload["env"]["MTPLX_PAGED_KV_QUANT"] == "q4"
    assert payload["smode_runtime"] == {
        "mode": "lossless",
        "speculation_active": "mtp",
        "attention_quant_active": "hc-q8",
        "kv_quant_active": "q4",
        "ngram_table_active": ngram_val,
    }
    # Exactly one loud non-lossless notice on stderr.
    assert captured.err.count("non-lossless") == 1


def test_serve_and_start_kv_quant_and_overdrive_orthogonal_to_s_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for key in ("MTPLX_SPECULATION_MODE", "MTPLX_ATTENTION_QUANT", "MTPLX_PLE_GPU"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    model_dir = _make_dummy_model_dir(tmp_path)

    # Lossless + exact attention quant must NOT emit non-lossless notice.
    rc = cli.main(
        [
            "serve",
            "--model",
            str(model_dir),
            "--attention-quant",
            "exact",
            "--kv-quant",
            "q8",
            "--overdrive",
            "balanced",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "non-lossless" not in cap.err
    p_lossless = json.loads(cap.out)
    assert p_lossless["compute_mode"] == "lossless"
    assert p_lossless["overdrive_mode"] == "balanced"
    assert "--paged-kv-quantization" in p_lossless["argv"]
    assert "q8" in p_lossless["argv"]

    # S-Mode + overdrive off + kv-quant off works orthogonally.
    rc2 = cli.main(
        [
            "serve",
            "--model",
            str(model_dir),
            "--s-mode",
            "--kv-quant",
            "off",
            "--overdrive",
            "off",
            "--dry-run",
            "--json",
        ]
    )
    assert rc2 == 0
    p_smode = json.loads(capsys.readouterr().out)
    assert p_smode["compute_mode"] == "smode_std"
    assert p_smode["overdrive_mode"] == "off"
    assert p_smode["env"]["MTPLX_PAGED_KV_QUANT"] == "off"
    assert p_smode["env"]["MTPLX_SMODE_KV_QUANT"] == "off"
    assert p_smode["env"]["MTPLX_QSA_KV_INT8"] == "0"

    # Explicit --ngram-table auto overrides inherited MTPLX_PLE_GPU=0.
    monkeypatch.setenv("MTPLX_PLE_GPU", "0")
    rc3 = cli.main(
        [
            "serve",
            "--model",
            str(model_dir),
            "--ngram-table",
            "auto",
            "--dry-run",
            "--json",
        ]
    )
    assert rc3 == 0
    p_override = json.loads(capsys.readouterr().out)
    assert p_override["env"]["MTPLX_PLE_GPU"] == "auto"

    # start pi --dry-run --json forwards non-default flags into generated server_command.
    rc4 = cli.main(
        [
            "start",
            "pi",
            "--model",
            str(model_dir),
            "--speculation",
            "block-drafter",
            "--attention-quant",
            "hc-q4",
            "--ngram-table",
            "auto",
            "--overdrive",
            "balanced",
            "--kv-quant",
            "q8",
            "--s-mode",
            "--yes",
            "--dry-run",
            "--json",
        ]
    )
    assert rc4 == 0
    cap4 = capsys.readouterr()
    assert cap4.err.count("non-lossless") == 1
    p_start = json.loads(cap4.out)
    assert p_start["speculation"] == "block-drafter"
    assert p_start["attention_quant"] == "hc-q4"
    assert p_start["ngram_table"] == "auto"
    assert p_start["overdrive_mode"] == "balanced"
    pi_cmd = p_start["pi"]["server_command"]
    assert "--speculation block-drafter" in pi_cmd
    assert "--attention-quant hc-q4" in pi_cmd
    assert "--ngram-table auto" in pi_cmd
    assert "--overdrive balanced" in pi_cmd
    assert "--s-mode" in pi_cmd


def test_launch_lane_includes_qwen4_families_with_default_none_policy() -> None:
    assert "qwen4_moe" in ll.LANE_FAMILIES
    assert "qwen4" in ll.LANE_FAMILIES
    assert "qwen4_exp" in ll.LANE_FAMILIES

    for family in ("qwen4_moe", "qwen4", "qwen4_exp"):
        for client in ll.CLIENTS:
            lanes = [
                ll.resolve_launch_lane(
                    client=client,
                    family=family,
                    memory_bytes=64 * ll.GIB,
                    entry_point=entry,
                )
                for entry in ll.ENTRY_POINTS
            ]
            for lane in lanes:
                assert lane["choices"]["adaptive_policy"]["value"] == "none", (family, client)
            assert ll.comparable_lane(lanes[0]) == ll.comparable_lane(lanes[1])
            assert ll.comparable_lane(lanes[1]) == ll.comparable_lane(lanes[2])

    # Explicit adaptive_depth_switch=True is honored on qwen4_moe and qwen4,
    # while qwen4_exp stays demoted by its single compiled verify depth.
    for family in ("qwen4_moe", "qwen4"):
        explicit = ll.resolve_launch_lane(
            client="pi",
            family=family,
            memory_bytes=64 * ll.GIB,
            entry_point="app",
            adaptive_depth_switch=True,
        )
        assert explicit["choices"]["adaptive_policy"]["value"] == "expected_value"
    exp_explicit = ll.resolve_launch_lane(
        client="pi",
        family="qwen4_exp",
        memory_bytes=128 * ll.GIB,
        entry_point="app",
        adaptive_depth_switch=True,
    )
    assert exp_explicit["choices"]["adaptive_policy"]["value"] == "none"


# ---------------------------------------------------------------------------
# 4. Cross-Mac Metal 4 chip-tier fix (v3_metal_registry.mm + fences.py)
# ---------------------------------------------------------------------------


def test_v3_metal_registry_never_gates_bfloat_or_nax_on_metal4() -> None:
    src = (REPO_ROOT / "native" / "engine" / "v3_metal_registry.mm").read_text(encoding="utf-8")
    assert "supportsFamily:MTLGPUFamilyApple9] || has_m4" not in src
    assert re.search(r"caps_\.supports_bfloat\s*=\s*has_apple9;", src) is not None
    assert "(MTLGPUFamily)1010" in src
    assert "(MTLGPUFamily)1011" in src
    assert "force_chip_tier_" in src

    fn_match = re.search(
        r"classify_chip_tier\((.*?)\)\s*\{(.*?)\n\}",
        src,
        flags=re.DOTALL,
    )
    assert fn_match is not None
    sig, body = fn_match.group(1), fn_match.group(2)
    assert "supports_metal4" not in sig
    assert "supports_metal4" not in body
    assert "has_apple10_or_newer" in body
    assert "has_apple9" in body
    assert "g17" in body and "g18" in body
    assert '"M5"' in body and '"M6"' in body
    assert "kM1M2" in body and "kM3M4" in body and "kM5Nax" in body


@pytest.mark.parametrize(
    ("gen", "arch", "device", "family_id", "tier", "bf16", "nax"),
    [
        ("m1", "applegpu_g13s", "Apple M1 Max", 1007, "M1_M2", False, False),
        ("m2", "applegpu_g14d", "Apple M2 Ultra", 1008, "M1_M2", False, False),
        ("m3", "applegpu_g15s", "Apple M3 Max", 1009, "M3_M4", True, False),
        ("m4", "applegpu_g16s", "Apple M4 Max", 1009, "M3_M4", True, False),
        ("m5", "applegpu_g17s", "Apple M5 Max", 1010, "M5_NAX", True, True),
        ("m6", "applegpu_g18s", "Apple M6 Max", 1011, "M5_NAX", True, True),
    ],
)
def test_fences_classify_apple_chip_tier_m1_through_m6(
    gen: str,
    arch: str,
    device: str,
    family_id: int,
    tier: str,
    bf16: bool,
    nax: bool,
) -> None:
    for kwargs in (
        {"generation": gen, "supports_metal4": True},
        {"gpu_arch": arch, "supports_metal4": True},
        {"device_name": device, "supports_metal4": True},
        {"gpu_family": family_id, "supports_metal4": True},
    ):
        spec = fences.classify_apple_chip_tier(**kwargs)
        assert spec is not None, kwargs
        assert spec.chip_tier == tier
        assert spec.supports_bfloat is bf16
        assert spec.is_nax is nax

    # Raw MTLGPUFamilyMetal4 (5002) alone must never classify as BF16 or NAX.
    assert fences.classify_apple_chip_tier(gpu_family=5002, supports_metal4=True) is None
    assert fences.classify_apple_chip_tier(gpu_family="Apple11").chip_tier == "M5_NAX"


# ---------------------------------------------------------------------------
# 5. Qwen4-35B-A3B catalog recommendations & 36 GB auto n-gram budget
# ---------------------------------------------------------------------------


def test_qwen4_35b_catalog_recommendations_and_separated_memory_budgets() -> None:
    assert mc.chip_tier_for_generation("m6") == mc.MODERN_TIER

    bare = mc.catalog_model_with_id("qwen4-35b-a3b-bare-speed")
    opt_speed = mc.catalog_model_with_id("qwen4-35b-a3b-optimized-speed")
    opt_qual = mc.catalog_model_with_id("qwen4-35b-a3b-optimized-quality")
    assert bare is not None and opt_speed is not None and opt_qual is not None

    # Separated SSD vs GPU-pinned budgets while keeping peak_memory_gib synced.
    assert (bare.ssd_resident_memory_gib, bare.gpu_pinned_memory_gib) == (24.0, 36.0)
    assert (opt_speed.ssd_resident_memory_gib, opt_speed.gpu_pinned_memory_gib) == (26.0, 38.0)
    assert (opt_qual.ssd_resident_memory_gib, opt_qual.gpu_pinned_memory_gib) == (43.0, 55.0)
    assert bare.peak_memory_gib == 36.0
    assert opt_speed.peak_memory_gib == 48.0

    # Auto n-gram table selection across Mac RAM tiers.
    assert mc.recommended_ngram_table_mode(bare, ram_gib=32) == "ssd"
    assert mc.recommended_ngram_table_mode(bare, ram_gib=36) == "ssd"
    assert mc.recommended_ngram_table_mode(bare, ram_gib=48) == "ssd"
    assert mc.recommended_ngram_table_mode(bare, ram_gib=64) == "gpu"
    assert mc.recommended_ngram_table_mode(bare, ram_gib=96) == "gpu"
    assert mc.recommended_ngram_table_mode(bare, ram_gib=128) == "gpu"
    assert mc.recommended_ngram_table_mode(opt_qual, ram_gib=64) == "ssd"
    assert mc.recommended_ngram_table_mode(opt_qual, ram_gib=96) == "gpu"

    # Feasibility uses SSD resident (~24 GiB) on 36 GB in auto mode -> recommended;
    # Optimized Quality (43.0 GiB measured SSD peak -> 64.5 GiB comfortable) is tight_fit on 64 GB
    # and recommended from 96 GB+.
    assert mc.evaluate_feasibility(bare, chip_tier=mc.MODERN_TIER, ram_gib=36).verdict == "recommended"
    assert (
        mc.evaluate_feasibility(bare, chip_tier=mc.MODERN_TIER, ram_gib=36, ngram_table="gpu").verdict
        == "tight_fit"
    )
    assert mc.evaluate_feasibility(bare, chip_tier=mc.MODERN_TIER, ram_gib=32).verdict == "tight_fit"
    assert (
        mc.evaluate_feasibility(bare, chip_tier=mc.MODERN_TIER, ram_gib=32, ngram_table="gpu").verdict
        == "insufficient_memory"
    )
    assert mc.evaluate_feasibility(opt_speed, chip_tier=mc.MODERN_TIER, ram_gib=64).verdict == "recommended"
    assert mc.evaluate_feasibility(opt_qual, chip_tier=mc.MODERN_TIER, ram_gib=64).verdict == "tight_fit"
    assert mc.evaluate_feasibility(opt_qual, chip_tier=mc.MODERN_TIER, ram_gib=96).verdict == "recommended"

    # Sub-32 GB Macs never get Qwen4-35B-A3B.
    for small_ram in (8, 16, 24):
        assert not any(
            mid.startswith("qwen4-35b-a3b-")
            for mid in mc.recommended_catalog_ids(memory_gib=small_ram, chip_tier=mc.MODERN_TIER)
        )

    # 32 GB leads with Inkling 2 Mini Bare Speed and offers Qwen4-35B Bare Speed
    # below Inkling/27B as an honest tight fit (24 GiB <= 32 GiB < 36 GiB);
    # Optimized Speed still starts at 48 GB.
    ids_32_mod = mc.recommended_catalog_ids(memory_gib=32, chip_tier=mc.MODERN_TIER)
    assert ids_32_mod[0] == "inkling2-mini-bare-speed"
    assert "qwen4-35b-a3b-bare-speed" in ids_32_mod
    assert "qwen4-35b-a3b-optimized-speed" not in ids_32_mod
    ids_32_leg = mc.recommended_catalog_ids(memory_gib=32, chip_tier=mc.LEGACY_TIER)
    assert ids_32_leg[0] == "inkling2-mini-bare-speed-fp16"
    assert "qwen4-35b-a3b-bare-speed-fp16" in ids_32_leg
    assert "qwen4-35b-a3b-bare-speed" not in ids_32_leg

    # 36 GB Mac offers Bare Speed (77K ctx); Optimized Speed starts at 48 GB.
    ids_36_mod = mc.recommended_catalog_ids(memory_gib=36, chip_tier=mc.MODERN_TIER)
    assert "qwen4-35b-a3b-bare-speed" in ids_36_mod
    assert "qwen4-35b-a3b-optimized-speed" not in ids_36_mod
    assert "qwen4-35b-a3b-optimized-speed" in mc.recommended_catalog_ids(
        memory_gib=48, chip_tier=mc.MODERN_TIER
    )
    assert "qwen4-35b-a3b-bare-speed" in {
        m.id for m in mc.recommended_models(memory_gib=36, chip_tier=mc.MODERN_TIER)
    }
    ids_36_leg = mc.recommended_catalog_ids(memory_gib=36, chip_tier=mc.LEGACY_TIER)
    assert "qwen4-35b-a3b-bare-speed-fp16" in ids_36_leg
    assert "qwen4-35b-a3b-bare-speed" not in ids_36_leg

    # 64+ GB Macs include the full trio for both tiers: Optimized Speed leads
    # at 64 GB (Optimized Quality is tight fit), and Optimized Quality leads from 96 GB+.
    for ram in (64, 96, 128):
        mod_ids = mc.recommended_catalog_ids(memory_gib=ram, chip_tier=mc.MODERN_TIER)
        assert {
            "qwen4-35b-a3b-bare-speed",
            "qwen4-35b-a3b-optimized-speed",
            "qwen4-35b-a3b-optimized-quality",
        }.issubset(mod_ids)
        expected_mod_lead = (
            "qwen4-35b-a3b-optimized-speed" if ram == 64 else "qwen4-35b-a3b-optimized-quality"
        )
        assert mod_ids[0] == expected_mod_lead
        leg_ids = mc.recommended_catalog_ids(memory_gib=ram, chip_tier=mc.LEGACY_TIER)
        assert {
            "qwen4-35b-a3b-bare-speed-fp16",
            "qwen4-35b-a3b-optimized-speed-fp16",
            "qwen4-35b-a3b-optimized-quality-fp16",
        }.issubset(leg_ids)
        assert leg_ids[0] == f"{expected_mod_lead}-fp16"


def test_ple_gpu_admission_honors_memory_limit_bytes_and_simulated_tiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar = SimpleNamespace(table_bytes=int(11.9 * ple.GIB), bits=4)
    bare_weights = int(21.0 * ple.GIB)

    monkeypatch.delenv("MTPLX_PLE_GPU", raising=False)
    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)

    # Real 36 GB Mac -> 27 GiB working set -> SSD streaming.
    d36 = ple.gpu_ple_admission_decision(
        sidecar, bare_weights, total_ram_bytes=36 * ple.GIB, max_buffer_length=24 * ple.GIB
    )
    assert d36.admitted is False
    assert d36.reason == "exceeds_working_set"
    assert d36.working_set_bytes == 27 * ple.GIB

    # Simulated 36 GB Mac on a 128 GB host via MTPLX_MEMORY_LIMIT_BYTES=27G.
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", "27G")
    d_sim36 = ple.gpu_ple_admission_decision(
        sidecar, bare_weights, total_ram_bytes=128 * ple.GIB, max_buffer_length=96 * ple.GIB
    )
    assert d_sim36.admitted is False
    assert d_sim36.reason == "exceeds_working_set"
    assert d_sim36.working_set_bytes == 27 * ple.GIB
    assert d_sim36.headroom_bytes == 8 * ple.GIB

    # Simulated 64 GB Mac on a 128 GB host via MTPLX_MEMORY_LIMIT_BYTES=48G
    # must scale headroom down from 16 GiB to 8 GiB so Bare-Speed auto-admits.
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", "48G")
    d_sim64 = ple.gpu_ple_admission_decision(
        sidecar, bare_weights, total_ram_bytes=128 * ple.GIB, max_buffer_length=96 * ple.GIB
    )
    assert d_sim64.admitted is True
    assert d_sim64.reason == "admitted_auto"
    assert d_sim64.headroom_bytes == 8 * ple.GIB

    # Unknown host RAM with explicit MTPLX_MEMORY_LIMIT_BYTES=27G still evaluates cleanly.
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", "27G")
    d_unknown = ple.gpu_ple_admission_decision(
        sidecar, bare_weights, total_ram_bytes=0, max_buffer_length=96 * ple.GIB
    )
    assert d_unknown.admitted is False
    assert d_unknown.reason == "exceeds_working_set"

    # Explicit env overrides (MTPLX_PLE_GPU=0 / 1) still force SSD / GPU.
    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)
    assert (
        ple.gpu_ple_admission_decision(
            sidecar, bare_weights, total_ram_bytes=128 * ple.GIB, env_override="0", max_buffer_length=96 * ple.GIB
        ).admitted
        is False
    )
    assert (
        ple.gpu_ple_admission_decision(
            sidecar, bare_weights, total_ram_bytes=36 * ple.GIB, env_override="1", max_buffer_length=24 * ple.GIB
        ).admitted
        is True
    )


# ---------------------------------------------------------------------------
# 6. Fail-closed mtplx inspect on 0-vision packs (Law 1)
# ---------------------------------------------------------------------------


def test_inspect_fails_closed_on_zero_vision_pack_unless_forced(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stripped_payload = {
        "model_dir": "/models/Qwen4-35B-A3B-MTPLX-Bare-Speed",
        "source": "local",
        "architecture": "Qwen4MoeForConditionalGeneration",
        "model_type": "qwen4_moe",
        "vision": {
            "declared": True,
            "tower_tensors": 0,
            "expected_tower_tensors": 333,
            "missing_expected_count": 333,
            "dtypes": [],
            "header_verified": True,
            "header_error": None,
            "capable": False,
        },
        "compatibility": {
            "tier": "native-MTP",
            "recognized": True,
            "can_run": True,
            "exit_code": 0,
            "message": "ok",
        },
    }
    monkeypatch.setattr(
        public,
        "inspect_model",
        lambda _ref: SimpleNamespace(to_dict=lambda: json.loads(json.dumps(stripped_payload))),
    )

    rc_fail = cli.main(["inspect", stripped_payload["model_dir"], "--json"])
    assert rc_fail != 0
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["vision_gate"]["required"] is True
    assert out_fail["vision_gate"]["ok"] is False
    assert out_fail["vision_gate"]["forced"] is False
    assert out_fail["compatibility"]["can_run"] is False

    # Even with --no-strict-exit-code, a 0-vision pack still fails closed.
    rc_nonstrict = cli.main(["inspect", stripped_payload["model_dir"], "--no-strict-exit-code", "--json"])
    assert rc_nonstrict != 0
    capsys.readouterr()

    # Human mode prints vision_gate FAILED + override hint.
    rc_human = cli.main(["inspect", stripped_payload["model_dir"]])
    assert rc_human != 0
    human_out = capsys.readouterr().out
    assert "vision_gate: FAILED" in human_out
    assert "--unsafe-force-unverified" in human_out

    # Explicit --unsafe-force-unverified overrides exit code with stderr warning.
    rc_forced = cli.main(
        ["inspect", stripped_payload["model_dir"], "--unsafe-force-unverified", "--json"]
    )
    assert rc_forced == 0
    cap_forced = capsys.readouterr()
    assert "--unsafe-force-unverified" in cap_forced.err
    out_forced = json.loads(cap_forced.out)
    assert out_forced["vision_gate"]["ok"] is False
    assert out_forced["vision_gate"]["forced"] is True

    # Complete vision pack passes cleanly without --unsafe-force-unverified.
    complete_payload = json.loads(json.dumps(stripped_payload))
    complete_payload["vision"].update(
        {
            "tower_tensors": 333,
            "missing_expected_count": 0,
            "dtypes": ["BF16"],
            "capable": True,
        }
    )
    monkeypatch.setattr(
        public,
        "inspect_model",
        lambda _ref: SimpleNamespace(to_dict=lambda: json.loads(json.dumps(complete_payload))),
    )
    rc_ok = cli.main(["inspect", complete_payload["model_dir"], "--json"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["vision_gate"]["ok"] is True
    assert out_ok["vision_gate"]["forced"] is False


# ---------------------------------------------------------------------------
# 7. Version single-source consistency (mtplx.version vs pyproject.toml)
# ---------------------------------------------------------------------------


def test_version_matches_pyproject_and_display_version() -> None:
    expected = mtplx_version.__version__
    assert expected and expected.count(".") >= 2
    assert mtplx_version.DISPLAY_VERSION == expected
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == expected
