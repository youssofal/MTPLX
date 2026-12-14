"""Regression tests for GitHub issue #521: 8 GB M1 Macs recommend Qwen 3.5 4B cleanly."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from mtplx import default_models, hardware, model_catalog
from mtplx.ui import onboarding


def _clean_default_env(monkeypatch) -> None:
    monkeypatch.setenv(default_models.QWEN38_OPTIMIZED_SPEED_MODEL_ENV, "off")
    monkeypatch.setenv(default_models.SPEED_MODEL_ENV, "off")
    monkeypatch.delenv(default_models.DEFAULT_MODEL_VARIANT_ENV, raising=False)
    monkeypatch.setattr(
        default_models, "_QWEN38_OPTIMIZED_SPEED_FP16_LOCAL_CANDIDATES", ()
    )


def test_issue_521_8gb_m1_recommends_qwen35_4b_across_catalog_cli_and_onboarding(
    monkeypatch,
):
    """Pin 8 GB M1 (gen 1 / 'm1', LEGACY_TIER, 8 GiB): non-empty recommended
    list leading with qwen35-4b-optimized-speed, zero DefaultModelUnavailable."""
    _clean_default_env(monkeypatch)

    assert hardware.chip_generation_number("Apple M1") == 1
    gen = hardware.classify_apple_silicon_generation(
        "Apple M1", system="Darwin", machine="arm64"
    )
    assert gen == "m1"
    tier = model_catalog.chip_tier_for_generation(gen)
    assert tier == model_catalog.LEGACY_TIER

    raw_ids = model_catalog.recommended_catalog_ids(memory_gib=8, chip_tier=tier)
    assert raw_ids == [
        "qwen35-4b-optimized-speed",
        "qwen35-4b-optimized-speed-v2-fp16",
        "qwen35-4b-optimized-quality",
    ]

    visible = model_catalog.recommended_models(memory_gib=8, chip_tier=tier)
    assert [m.id for m in visible] == [
        "qwen35-4b-optimized-speed",
        "qwen35-4b-optimized-speed-v2-fp16",
        "qwen35-4b-optimized-quality",
    ]
    default_entry = model_catalog.default_catalog_model(memory_gib=8, chip_tier=tier)
    assert default_entry is not None
    assert default_entry.id == "qwen35-4b-optimized-speed"
    assert default_entry.peak_memory_gib <= 8.0

    verdict = model_catalog.evaluate_feasibility(
        default_entry, chip_tier=tier, ram_gib=8.0, disk_free_gib=50.0
    )
    assert verdict.ok is True
    assert verdict.verdict == "recommended"

    hw_m1_8 = {
        "system": "Darwin",
        "machine": "arm64",
        "is_apple_silicon": True,
        "chip": "Apple M1",
        "apple_silicon_generation": gen,
        "memory_gib": 8.0,
    }
    selection = default_models.select_default_model(hardware=hw_m1_8)
    assert selection.chip_generation == "m1"
    assert selection.memory_gib == 8.0
    assert selection.hf_model == "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"
    matched = model_catalog.catalog_model_matching(selection.hf_model)
    assert matched is not None and matched.id == "qwen35-4b-optimized-speed"

    # CLI default resolver and interactive onboarding both succeed without error.
    with patch("mtplx.default_models.detect_apple_silicon", return_value=hw_m1_8):
        from mtplx.commands.public import _select_default_model_or_exit

        cli_sel = _select_default_model_or_exit()
        assert cli_sel.hf_model == "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"

    monkeypatch.setattr(onboarding, "_verified_default_selection", lambda: selection)
    panels = []
    monkeypatch.setattr(
        onboarding, "_step_panel", lambda **kw: panels.extend(kw["options"])
    )
    monkeypatch.setattr(onboarding, "_prompt_choice", lambda *args, **kw: kw["default"])
    chosen = onboarding.screen_model(installed=[])
    assert chosen == selection.model
    offered = [title.split("  ·")[0].replace("Qwen3.5", "Qwen 3.5") for _, title, _ in panels[:-2]]
    assert offered == [
        "Qwen 3.5 4B Optimized Speed",
        "Qwen 3.5 4B Optimized Speed V2 FP16",
        "Qwen 3.5 4B Optimized Quality",
    ]


def test_issue_521_8gb_m1_fixture_and_app_catalog_contract():
    """Verify the shared app/CLI fixture and Swift catalog both offer 4B on 8 GB M1."""
    root = Path(__file__).resolve().parents[1]
    matrix = json.loads(
        (root / "tests/fixtures/release_2114_recommendations.json").read_text(
            encoding="utf-8"
        )
    )
    row = next(
        r for r in matrix if r["ram_gib"] == 8 and r["tier"] == "legacy"
    )
    assert row["raw"] == [
        "qwen35-4b-optimized-speed",
        "qwen35-4b-optimized-speed-v2-fp16",
        "qwen35-4b-optimized-quality",
    ]
    assert row["visible"] == [
        "qwen35-4b-optimized-speed",
        "qwen35-4b-optimized-speed-v2-fp16",
        "qwen35-4b-optimized-quality",
    ]
    assert row["default"] == "qwen35-4b-optimized-speed"

    swift_path = (
        root / "apps/MTPLXApp/Sources/MTPLXAppCore/Models/MTPLXModelOption.swift"
    )
    if swift_path.is_file():
        swift = swift_path.read_text(encoding="utf-8")
        assert "if hardware.unifiedMemoryGiB < bonsaiRecommendationMinGiB {" in swift
        assert "return tinyIDs" in swift
        assert '"qwen35-4b-optimized-speed"' in swift
