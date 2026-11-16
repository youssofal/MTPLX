"""The dial's contract: what each position resolves to per model and Mac."""

from __future__ import annotations

import subprocess
import sys

import pytest

from mtplx import precision
from mtplx.precision import (
    Capability,
    Position,
    Precision,
    capability_for_model,
    parse_position,
    positions,
    resolve,
)

DENSE_27B = "Qwen3.8-27B-MTPLX-Optimized-Speed"
FLASH_NEXT = "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"


def _effective(capability: Capability) -> list[str]:
    return [resolved.effective.value for resolved in positions(capability)]


def test_quality_is_the_default_and_changes_nothing():
    assert parse_position(None) is Position.QUALITY
    assert parse_position("") is Position.QUALITY
    for tensor_units in (False, True):
        capability = capability_for_model(DENSE_27B, tensor_units=tensor_units)
        resolved = resolve(Position.QUALITY, capability)
        assert resolved.precision == Precision()
        assert resolved.precision.lossless
        assert resolved.precision.kv_quantization == "off"


def test_lossless_precision_adds_nothing_to_a_cache_identity():
    # A conversation banked before the dial existed must stay restorable.
    assert Precision().identity == ""
    assert Precision(history_bits=8).identity == "h8o16"
    assert Precision(history_bits=8, operand_bits=8).identity == "h8o8"


def test_a_servers_history_mode_reads_back_as_its_precision():
    assert Precision.served("off") == Precision()
    assert Precision.served("q8") == Precision(history_bits=8)
    assert Precision.served("q4").identity == "h4o16"
    for position in Position:
        preset = precision.PRESETS[position]
        assert Precision.served(preset.kv_quantization, preset.operand_bits) == preset


def test_balanced_stores_the_dense_27b_history_in_eight_bits_on_every_mac():
    for tensor_units in (False, True):
        capability = capability_for_model(DENSE_27B, tensor_units=tensor_units)
        resolved = resolve(Position.BALANCED, capability)
        assert resolved.does_something
        assert resolved.precision == Precision(history_bits=8)
        assert resolved.precision.kv_quantization == "q8"


def test_speed_equals_balanced_until_a_family_has_an_eight_bit_operand_kernel():
    capability = capability_for_model(DENSE_27B, tensor_units=True)
    assert _effective(capability) == ["quality", "balanced", "balanced"]
    assert not resolve(Position.SPEED, capability).does_something


def test_speed_moves_the_operands_only_on_tensor_units(monkeypatch):
    monkeypatch.setattr(precision, "OPERAND_INT8_FAMILIES", frozenset({"qwen3_8"}))

    with_units = capability_for_model(DENSE_27B, tensor_units=True)
    assert _effective(with_units) == ["quality", "balanced", "speed"]
    assert resolve(Position.SPEED, with_units).precision == Precision(8, 8)

    without_units = capability_for_model(DENSE_27B, tensor_units=False)
    assert _effective(without_units) == ["quality", "balanced", "balanced"]


def test_a_model_without_a_quantized_history_route_stays_on_quality():
    capability = capability_for_model(FLASH_NEXT, tensor_units=True)
    assert capability.family == "qwen4_exp"
    assert _effective(capability) == ["quality", "quality", "quality"]
    assert all(resolved.precision.lossless for resolved in positions(capability))


def test_a_part_never_resolves_narrower_than_asked():
    # Advanced mode may offer a 4-bit history; a preset asking for 8 keeps 8,
    # and a model with only 16 and 4 answers 16, never 4.
    assert Capability("x", history_bits=(16, 8, 4)).clamp(Precision(8)) == Precision(8)
    assert Capability("x", history_bits=(16, 4)).clamp(Precision(8)) == Precision(16)


def test_the_request_log_fields():
    capability = capability_for_model(DENSE_27B, tensor_units=False)
    assert resolve(Position.SPEED, capability).to_dict() == {
        "precision": "speed",
        "precision_effective": "balanced",
        "history_bits": 8,
        "operand_bits": 16,
        "lossless": False,
    }


def test_an_unknown_position_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="quality, balanced, speed"):
        parse_position("turbo")
    assert parse_position(" Balanced ") is Position.BALANCED


def test_the_contract_imports_without_mlx():
    probe = "import sys, mtplx.precision; sys.exit('mlx' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", probe], check=False).returncode == 0
