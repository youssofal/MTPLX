"""The image model's 72-wide heads run MLX's 72-wide attention, proven equal.

Every Qwen 3.5 to 3.8 tower has 16 heads of 72. The tower used to pad them to
80 for MLX's fused attention; the pinned MLX serves 72 as it is, with the
same tiles, so the outputs are the same bits and the call skips three pad
copies and a ninth of the work. The equality is proven per process on the
first call (a few rows, so an MLX without that kernel never builds a large
score matrix), with a counted demotion back to the padded call.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx import demotions
from mtplx.vision import qwen3_vl_tower as vt


@pytest.fixture(autouse=True)
def fresh_proof(monkeypatch):
    monkeypatch.delenv(vt._SDPA_HEADS_ENV, raising=False)
    monkeypatch.setitem(vt._NATIVE_SDPA_STATE, "passed", None)
    monkeypatch.setitem(vt._NATIVE_SDPA_STATE, "detail", "")
    demotions.reset()
    yield
    demotions.reset()


def _heads(rows: int, d: int = 72, heads: int = 4, seed: int = 0):
    mx.random.seed(seed)
    q, k, v = (mx.random.normal((1, heads, rows, d)).astype(mx.bfloat16) for _ in range(3))
    mx.eval(q, k, v)
    return q, k, v


def test_the_72_wide_call_equals_the_padded_one_bit_for_bit():
    q, k, v = _heads(300)
    scale = 72**-0.5
    native = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    padded = vt._padded_sdpa(q, k, v, scale)
    assert native.shape == padded.shape == (1, 4, 300, 72)
    assert mx.array_equal(native, padded).item()


def test_the_first_call_proves_it_and_later_calls_take_it(capsys):
    q, k, v = _heads(96)
    out = vt._fused_sdpa(q, k, v, 72**-0.5)
    assert vt._NATIVE_SDPA_STATE["passed"] is True
    assert "on:" in capsys.readouterr().err
    assert mx.array_equal(out, vt._padded_sdpa(q, k, v, 72**-0.5)).item()
    assert demotions.counts()["vision_attention_native_check_failed"] == 0


def test_a_failed_proof_keeps_the_padded_call_and_is_counted(monkeypatch, capsys):
    real = mx.fast.scaled_dot_product_attention

    def off_by_one_ulp(q, k, v, *, scale, **kwargs):
        out = real(q, k, v, scale=scale, **kwargs)
        return out + 1e-2 if q.shape[-1] == 72 else out  # what a different kernel would do

    monkeypatch.setattr(vt.mx.fast, "scaled_dot_product_attention", off_by_one_ulp)
    q, k, v = _heads(64)
    out = vt._fused_sdpa(q, k, v, 72**-0.5)
    assert vt._NATIVE_SDPA_STATE["passed"] is False
    assert "off:" in capsys.readouterr().err
    assert demotions.counts()["vision_attention_native_check_failed"] == 1
    assert mx.array_equal(out, vt._padded_sdpa(q, k, v, 72**-0.5)).item()
    # and it stays padded for the process
    vt._fused_sdpa(q, k, v, 72**-0.5)
    assert demotions.counts()["vision_attention_native_check_failed"] == 1


def test_the_switch_restores_the_padded_call(monkeypatch):
    monkeypatch.setenv(vt._SDPA_HEADS_ENV, "pad")
    calls = []
    real = mx.fast.scaled_dot_product_attention

    def spy(q, k, v, *, scale, **kwargs):
        calls.append(int(q.shape[-1]))
        return real(q, k, v, scale=scale, **kwargs)

    monkeypatch.setattr(vt.mx.fast, "scaled_dot_product_attention", spy)
    q, k, v = _heads(32)
    vt._fused_sdpa(q, k, v, 72**-0.5)
    assert calls == [80]
    assert vt._NATIVE_SDPA_STATE["passed"] is None  # nothing proven, nothing run
    monkeypatch.setenv(vt._SDPA_HEADS_ENV, "96")
    vt._fused_sdpa(q, k, v, 72**-0.5)
    assert calls == [80, 96]


def test_other_widths_keep_their_padding():
    q, k, v = _heads(32, d=16, heads=2)
    out = vt._fused_sdpa(q, k, v, 16**-0.5)
    assert out.shape == (1, 2, 32, 16)
    assert vt._NATIVE_SDPA_STATE["passed"] is None
    assert mx.array_equal(out, vt._padded_sdpa(q, k, v, 16**-0.5)).item()


def test_a_tower_with_72_wide_heads_gives_the_same_bits(monkeypatch):
    """A two-layer tower of two 72-wide heads, the same weights and pixels:
    the padded call and the 72-wide call give the same embeddings."""

    config = vt.Qwen3VLVisionConfig(
        depth=2, hidden_size=144, intermediate_size=96, out_hidden_size=64, num_heads=2,
        patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
        num_position_embeddings=16,
    )
    mx.random.seed(3)
    tower = vt.Qwen3VLVisionTower(config)
    tower.set_dtype(mx.bfloat16)
    grid = [(1, 8, 10)]
    pixels = mx.random.uniform(shape=(80, 3 * 2 * 16 * 16)).astype(mx.bfloat16)
    monkeypatch.setenv(vt._SDPA_HEADS_ENV, "pad")
    padded, _ = tower(pixels, grid)
    mx.eval(padded)
    monkeypatch.setenv(vt._SDPA_HEADS_ENV, "auto")
    native, _ = tower(pixels, grid)
    mx.eval(native)
    assert vt._NATIVE_SDPA_STATE["passed"] is True
    assert mx.array_equal(native, padded).item()


def test_health_names_the_proven_prefill_lanes(monkeypatch):
    """/health's degradation block carries each per-process proven prefill
    lane's state and, for the block selectors, its call counts."""

    from types import SimpleNamespace

    import mtplx.server.openai as srv
    from mtplx.kernels import qsa_indexer_prefill as selectors

    lanes = srv._health_degradation_payload(SimpleNamespace())["prefill_lanes"]
    assert lanes["kept_selector"]["proven"] is selectors.kept_topk_proven()
    assert lanes["kept_selector"]["kept_calls"] == selectors.kept_topk_stats()["kept_calls"]
    assert lanes["simd_selector"]["proven"] is selectors.simd_topk_proven()
    assert "simd_calls" in lanes["simd_selector"]
    assert lanes["vision_attention_own_width"] == {"proven": None, "mode": "auto"}
    q, k, v = _heads(32)
    vt._fused_sdpa(q, k, v, 72**-0.5)
    lanes = srv._health_degradation_payload(SimpleNamespace())["prefill_lanes"]
    assert lanes["vision_attention_own_width"]["proven"] is True
