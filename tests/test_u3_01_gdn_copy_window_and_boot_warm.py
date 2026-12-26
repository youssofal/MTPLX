"""Unit tests for u3_01: Lossless GDN copy-window 9..16 & boot prefill warmup."""

from __future__ import annotations

from types import SimpleNamespace

from mtplx import qwen4_m4_stage3
from mtplx.kernels import gdn_rows_fused, prefill_moe_tiles, qsa_indexer_prefill_proof
from mtplx.server import openai as server


def test_gdn_rows_stock_conv_msl_contract_and_tg_footprint():
    src = gdn_rows_fused._SOURCE_STOCK_CONV
    assert "silu_table[as_type<ushort>(conv)]" in src
    assert "metal::fma(" in src
    assert "metal::precise::rsqrt(total + 1e-6f)" in src
    assert "q_scale * (T)(vals[j] * inv)" in src
    # From 7 rows on keys and queries are read at every row: held in registers the launch took up to 2.6 times as long.
    for source in (src, gdn_rows_fused._SOURCE):
        assert "GdnDeltaRecurrence<T, StT, S, HD, NSG, (S <= 6)>::run(" in source
    # Original S <= 6 fused conv source must remain completely intact.
    assert "metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc))" in gdn_rows_fused._SOURCE
    assert gdn_rows_fused.threadgroup_memory_bytes(16, 128) < 32 * 1024


def test_moe_grouped_verify_rows_cover_full_1_to_16_copy_window():
    assert qwen4_m4_stage3.MOE_GROUPED_VERIFY_ROWS == tuple(range(1, 17))


def test_warmup_ladder_extends_to_4096_only_for_qwen4_exp(monkeypatch):
    monkeypatch.delenv("MTPLX_WARMUP_LADDER", raising=False)
    generic = SimpleNamespace(
        context_window=32768,
        runtime=SimpleNamespace(model=SimpleNamespace(model_type="qwen4_moe")),
    )
    assert server._warmup_ladder_contexts(generic) == [512, 2560]

    flash_next = SimpleNamespace(
        context_window=262144,
        runtime=SimpleNamespace(model=SimpleNamespace(model_type="qwen4_exp")),
    )
    assert server._warmup_ladder_contexts(flash_next) == [512, 2560, 4096]

    short_ctx = SimpleNamespace(
        context_window=4096,
        runtime=SimpleNamespace(model=SimpleNamespace(model_type="qwen4_exp")),
    )
    assert server._warmup_ladder_contexts(short_ctx) == [512, 2560]

    monkeypatch.setenv("MTPLX_WARMUP_LADDER", "512,2560")
    assert server._warmup_ladder_contexts(flash_next) == [512, 2560]


def test_affine_and_qsa_warmup_helpers_exposed():
    assert callable(prefill_moe_tiles.warmup_affine_canary)
    assert callable(qsa_indexer_prefill_proof.warmup_proofs)
