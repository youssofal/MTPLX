"""CPU-only unit tests for M1 Ultra and M2 Ultra v3_scheduler and Metal fallback profiles."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from mtplx.batching import v3_scheduler
from mtplx.batching.v3_scheduler import (
    _KNOWN_CHIP_PROFILES,
    detect_device_work_profile,
    device_work_profile_for_chip,
)
from mtplx.engine.contracts import ChipTier

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "chip_name",
    [
        "Apple M1 Ultra",
        "M1 Ultra",
        "m1_ultra",
        "m1-ultra",
        "  apple m1 ultra  ",
        "Mac Studio Apple M1 Ultra",
    ],
)
def test_m1_ultra_resolves_to_calibrated_dual_die_profile(chip_name: str) -> None:
    prof = device_work_profile_for_chip(chip_name)
    m1_max = device_work_profile_for_chip("Apple M1 Max")
    m1_base = device_work_profile_for_chip("Apple M1")

    assert prof is _KNOWN_CHIP_PROFILES["m1_ultra"]
    assert prof.chip_name == "Apple M1 Ultra"
    assert prof.chip_tier == ChipTier.M1_M2
    assert prof.gpu_cores == 64
    assert prof.memory_bandwidth_gbps == 800.0
    assert prof.die_count == 2
    assert prof.max_prefill_chunk_tokens == 2048
    assert prof.min_prefill_chunk_tokens == 128
    assert prof.max_decode_rows_per_cb == 64
    assert prof.min_target_threadgroups == 128
    assert prof.max_work_units_per_cb == 2 * m1_max.max_work_units_per_cb
    assert prof.memory_bandwidth_gbps > m1_base.memory_bandwidth_gbps
    assert prof.max_prefill_chunk_tokens > m1_base.max_prefill_chunk_tokens
    assert prof.prefill_chunk_tokens_for_context(8192, kv_len=0) == 2048
    assert prof.prefill_chunk_tokens_for_context(8192, kv_len=65_536) > (
        m1_base.prefill_chunk_tokens_for_context(8192, kv_len=65_536)
    )
    assert prof.effective_decode_row_cap(max_context_tokens=65_536) == 64


@pytest.mark.parametrize(
    "chip_name",
    [
        "Apple M2 Ultra",
        "M2 Ultra",
        "m2_ultra",
        "m2-ultra",
        "  apple m2 ultra  ",
        "Mac Studio Apple M2 Ultra",
    ],
)
def test_m2_ultra_resolves_to_calibrated_dual_die_profile(chip_name: str) -> None:
    prof = device_work_profile_for_chip(chip_name)
    m2_max = device_work_profile_for_chip("Apple M2 Max")
    m2_base = device_work_profile_for_chip("Apple M2")

    assert prof is _KNOWN_CHIP_PROFILES["m2_ultra"]
    assert prof.chip_name == "Apple M2 Ultra"
    assert prof.chip_tier == ChipTier.M1_M2
    assert prof.gpu_cores == 76
    assert prof.memory_bandwidth_gbps == 800.0
    assert prof.die_count == 2
    assert prof.max_prefill_chunk_tokens == 2048
    assert prof.min_prefill_chunk_tokens == 128
    assert prof.max_decode_rows_per_cb == 64
    assert prof.min_target_threadgroups == 152
    assert prof.max_work_units_per_cb == 2 * m2_max.max_work_units_per_cb
    assert prof.memory_bandwidth_gbps > m2_base.memory_bandwidth_gbps
    assert prof.max_prefill_chunk_tokens > m2_base.max_prefill_chunk_tokens
    assert prof.prefill_chunk_tokens_for_context(8192, kv_len=0) == 2048
    assert prof.prefill_chunk_tokens_for_context(8192, kv_len=65_536) > (
        m2_base.prefill_chunk_tokens_for_context(8192, kv_len=65_536)
    )
    assert prof.effective_decode_row_cap(max_context_tokens=65_536) == 64


@pytest.mark.parametrize(
    ("brand", "expected_key"),
    [
        ("Apple M1 Ultra", "m1_ultra"),
        ("Apple M2 Ultra", "m2_ultra"),
    ],
)
def test_detect_device_work_profile_uses_sysctl_brand_for_m1_m2_ultra(
    monkeypatch: pytest.MonkeyPatch,
    brand: str,
    expected_key: str,
) -> None:
    monkeypatch.setattr(v3_scheduler, "_sysctl_string", lambda _name: brand)
    prof = detect_device_work_profile()
    assert prof is _KNOWN_CHIP_PROFILES[expected_key]

    scaled = detect_device_work_profile(target_cb_ms=4.0)
    assert scaled.chip_name == prof.chip_name
    assert scaled.gpu_cores == prof.gpu_cores
    assert scaled.die_count == 2
    assert scaled.memory_bandwidth_gbps == 800.0
    assert scaled.max_prefill_chunk_tokens == 2048
    assert scaled.max_work_units_per_cb == prof.max_work_units_per_cb // 2


@pytest.mark.parametrize(
    ("chip_name", "expected_key"),
    [
        ("Apple M1", "m1"),
        ("Apple M1 Pro", "m1_pro"),
        ("Apple M1 Max", "m1_max"),
        ("Apple M2", "m2"),
        ("Apple M2 Pro", "m2"),
        ("Apple M2 Max", "m2_max"),
        ("Apple M3", "m1"),
        ("Apple M3 Pro", "m1"),
        ("Apple M3 Max", "m3_max"),
        ("Apple M3 Ultra", "m1"),
        ("Apple M4", "m4"),
        ("Apple M4 Pro", "m4_pro"),
        ("Apple M4 Max", "m4_max"),
        ("Apple M5", "m5"),
        ("Apple M5 Max", "m5_max"),
        ("Apple M5 Ultra", "m5_ultra"),
        ("Unknown Chip", "m1"),
        ("", "m1"),
    ],
)
def test_existing_chip_profiles_have_zero_regressions(
    chip_name: str,
    expected_key: str,
) -> None:
    prof = device_work_profile_for_chip(chip_name)
    assert prof is _KNOWN_CHIP_PROFILES[expected_key]


def test_metal_registry_fallback_gpu_cores_handles_m1_and_m2_ultra() -> None:
    src = (REPO_ROOT / "native" / "engine" / "v3_metal_registry.mm").read_text(encoding="utf-8")
    fn_match = re.search(
        r"uint32_t\s+fallback_gpu_cores\s*\((.*?)\)\s*\{(.*?)\n\}",
        src,
        flags=re.DOTALL,
    )
    assert fn_match is not None
    body = fn_match.group(2)
    m1_idx = body.find('"M1 Ultra"')
    m2_idx = body.find('"M2 Ultra"')
    default_ultra_idx = body.find("return 80u;")
    assert m1_idx != -1
    assert m2_idx != -1
    assert default_ultra_idx != -1
    assert m1_idx < default_ultra_idx
    assert m2_idx < default_ultra_idx
    assert "return 64u;" in body
    assert "return 76u;" in body
