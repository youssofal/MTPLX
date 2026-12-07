"""Qwen4-35B-A3B (qwen4_moe) local preview packs and memory-plan numbers."""

import json
from pathlib import Path

import pytest

from mtplx.backends.family_settings import derived_geometry
from mtplx.default_models import public_model_id_for_ref
from mtplx.hf_loader import repo_id_from_model_ref
from mtplx.memory_plan import (
    dense_kv_bytes_per_token_from_config,
    qsa_aux_bytes_per_token_from_config,
)
from mtplx.model_catalog import (
    LEGACY_TIER,
    MODERN_TIER,
    OFFICIAL_CATALOG,
    QWEN4_35B_A3B_OFFER_MIN_GIB,
    available_models,
    catalog_model_matching,
    catalog_model_with_id,
    default_catalog_model,
    recommended_catalog_ids,
)

PARENT = "qwen4-35b-a3b-optimized-speed"
FP16 = "qwen4-35b-a3b-optimized-speed-fp16"


def _qsa_config(n_layers: int, interval: int, heads: int) -> dict:
    layer_types = [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(n_layers)
    ]
    return {
        "model_type": "qwen4_exp",
        "text_config": {
            "layer_types": layer_types,
            "num_key_value_heads": 2,
            "num_attention_heads": heads,
            "head_dim": 256,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
        },
    }


FLASH_NEXT = _qsa_config(48, 4, 24)
QWEN4_35B = _qsa_config(40, 4, 16)


def test_entries_and_ids():
    parent, fp16 = catalog_model_with_id(PARENT), catalog_model_with_id(FP16)
    assert parent.hf_model_id == "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    assert fp16.hf_model_id == "gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
    assert parent.size_bytes == 37_443_000_000
    assert fp16.size_bytes == 37_443_000_000
    assert parent.peak_memory_gib == 23.5
    assert fp16.peak_memory_gib == 23.5
    assert QWEN4_35B_A3B_OFFER_MIN_GIB == 36
    assert parent.aliases[0] == "mtplx-qwen4-35b-a3b-optimized-speed"
    assert fp16.aliases[0] == "mtplx-qwen4-35b-a3b-optimized-speed-fp16"
    assert parent.recommended_tiers == frozenset({MODERN_TIER})
    assert fp16.recommended_tiers == frozenset({LEGACY_TIER})
    assert fp16.peak_memory_gib == parent.peak_memory_gib
    # Local preview: not in the Swift-mirrored published catalog.
    assert {PARENT, FP16}.isdisjoint(m.id for m in OFFICIAL_CATALOG)
    assert (
        catalog_model_matching(
            "gastonmorixe--Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
        ).id
        == FP16
    )
    assert catalog_model_matching("mtplx-qwen4-35b-a3b-optimized-speed").id == PARENT
    assert catalog_model_matching("mtplx-qwen4-35b-a3b-optimized-speed-fp16").id == FP16


def test_public_ids_do_not_collapse():
    assert public_model_id_for_ref("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed") == (
        "mtplx-qwen4-35b-a3b-optimized-speed"
    )
    assert (
        public_model_id_for_ref("gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16")
        == "mtplx-qwen4-35b-a3b-optimized-speed-fp16"
    )
    assert public_model_id_for_ref("/x/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16") == (
        "mtplx-qwen4-35b-a3b-optimized-speed-fp16"
    )
    assert (
        repo_id_from_model_ref("mtplx-qwen4-35b-a3b-optimized-speed")
        == "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    )
    assert (
        repo_id_from_model_ref("Qwen4-35B-A3B-MTPLX-Optimized-Speed")
        == "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    )
    assert (
        repo_id_from_model_ref("mtplx-qwen4-35b-a3b-optimized-speed-fp16")
        == "gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
    )
    assert (
        repo_id_from_model_ref("Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16")
        == "gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
    )


@pytest.mark.parametrize("tier,expected", [(MODERN_TIER, PARENT), (LEGACY_TIER, FP16)])
@pytest.mark.parametrize("ram", [36, 48, 64, 128, 256])
def test_offered_per_chip_when_memory_fits(tier, expected, ram):
    ids = [m.id for m in available_models(memory_gib=ram, chip_tier=tier)]
    assert expected in ids
    assert ({PARENT, FP16} - {expected}).isdisjoint(ids)
    assert ids[0] == default_catalog_model(memory_gib=ram, chip_tier=tier).id


@pytest.mark.parametrize("tier", [MODERN_TIER, LEGACY_TIER])
@pytest.mark.parametrize(
    "ram", [None, 8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512]
)
def test_never_a_recommendation(tier, ram):
    assert {PARENT, FP16}.isdisjoint(
        recommended_catalog_ids(memory_gib=ram, chip_tier=tier)
    )
    if ram is None or ram < 36:
        ids = [m.id for m in available_models(memory_gib=ram, chip_tier=tier)]
        assert {PARENT, FP16}.isdisjoint(ids)


def test_flash_next_memory_numbers_unchanged():
    assert dense_kv_bytes_per_token_from_config(FLASH_NEXT) == 24_576
    assert (
        qsa_aux_bytes_per_token_from_config(FLASH_NEXT) == 13 * (256 + 64 + 128) + 2048
    )
    geo = derived_geometry(FLASH_NEXT)
    assert (geo["kv_heads"], geo["query_heads"], geo["head_dim"]) == (2, 24, 256)


def test_qwen4_35b_memory_numbers_use_ten_full_attention_layers():
    assert (
        dense_kv_bytes_per_token_from_config(QWEN4_35B)
        == 10 * 2 * 2 * 256 * 2
        == 20_480
    )
    assert (
        qsa_aux_bytes_per_token_from_config(QWEN4_35B) == 11 * (256 + 64 + 128) + 2048
    )
    geo = derived_geometry(QWEN4_35B)
    assert (geo["kv_heads"], geo["query_heads"], geo["head_dim"]) == (2, 16, 256)


def test_real_qwen4_moe_config_if_present():
    path = Path("/tmp/qwen4/config.json")
    if not path.is_file():
        pytest.skip("no local qwen4_moe config")
    config = json.loads(path.read_text())
    assert dense_kv_bytes_per_token_from_config(config) == 20_480
