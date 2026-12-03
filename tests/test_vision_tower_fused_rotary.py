"""The image model's rotary embedding and head transpose in one kernel, proven equal to MLX's ops.

Every layer of the tower splits its packed qkv projection, rotates q and k by
the 2D rotary table (float32 products and sum, then the input dtype) and hands
SDPA transposed views: about ten kernels and two copies a layer. One kernel
reads each packed row once and writes q, k and v in SDPA's layout, with the two
products rounded apart before the sum (no fused multiply-add), so q and k are
the same bits. Proven per process on the first call, counted demotion
otherwise, ``MTPLX_VISION_FUSED_ROTARY=0`` for the ops.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx import demotions
from mtplx.vision import qwen3_vl_tower as vt


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv(vt._ROTARY_ENV, raising=False)
    monkeypatch.delenv(vt._SDPA_HEADS_ENV, raising=False)
    monkeypatch.setitem(vt._ROTARY_STATE, "passed", None)
    monkeypatch.setitem(vt._NATIVE_SDPA_STATE, "passed", None)
    demotions.reset()
    yield
    demotions.reset()


def _tower_freqs(h: int, w: int, width: int):
    tower = vt.Qwen3VLVisionTower.__new__(vt.Qwen3VLVisionTower)
    tower.spatial_merge_size = 2
    tower.rotary_pos_emb = vt.VisionRotaryEmbedding(width // 2)
    return vt.Qwen3VLVisionTower.rot_pos_emb(tower, [(1, h, w)])


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("heads,width,h,w", [(16, 72, 8, 12), (16, 64, 6, 10), (2, 72, 4, 4)])
def test_the_kernel_equals_the_ops_bit_for_bit(dtype, heads, width, h, w):
    freqs = _tower_freqs(h, w, width)
    n = h * w
    mx.random.seed(heads + width + h)
    packed = (mx.random.normal((n, 3 * heads * width)) * 3.0).astype(dtype)
    fused = vt._rotary_kernel_call(packed, freqs, heads)
    ops = vt._rotary_qkv_ops(packed, freqs, heads)
    for a, b in zip(fused, ops):
        assert a.shape == (1, heads, n, width)
        assert a.dtype == dtype
        assert mx.array_equal(a, b).item()


def test_the_first_call_proves_it(capsys):
    freqs = _tower_freqs(8, 12, 72)
    packed = mx.random.normal((96, 3 * 16 * 72)).astype(mx.bfloat16)
    out = vt._rotary_qkv(packed, freqs, 16)
    assert out is not None and vt._ROTARY_STATE["passed"] is True
    assert "one kernel on" in capsys.readouterr().err
    assert demotions.counts()["vision_rotary_check_failed"] == 0


def test_a_failed_proof_uses_the_ops_and_is_counted(monkeypatch):
    real = vt._rotary_kernel_call

    def off(packed, freqs, heads):
        q, k, v = real(packed, freqs, heads)
        return q + 1, k, v  # what a kernel that fused the products could do

    monkeypatch.setattr(vt, "_rotary_kernel_call", off)
    freqs = _tower_freqs(4, 4, 72)
    packed = mx.random.normal((16, 3 * 16 * 72)).astype(mx.bfloat16)
    out = vt._rotary_qkv(packed, freqs, 16)
    ops = vt._rotary_qkv_ops(packed, freqs, 16)
    assert vt._ROTARY_STATE["passed"] is False
    assert demotions.counts()["vision_rotary_check_failed"] == 1
    assert all(mx.array_equal(a, b).item() for a, b in zip(out, ops))
    assert vt._rotary_qkv(packed, freqs, 16) is None  # the ops for the rest of the process


def test_the_switch_and_shapes_it_does_not_take(monkeypatch):
    freqs = _tower_freqs(4, 4, 72)
    packed = mx.random.normal((16, 3 * 16 * 72)).astype(mx.bfloat16)
    monkeypatch.setenv(vt._ROTARY_ENV, "0")
    assert vt._rotary_qkv(packed, freqs, 16) is None
    monkeypatch.delenv(vt._ROTARY_ENV)
    assert vt._rotary_qkv(packed.astype(mx.float32), freqs, 16) is None
    assert vt._rotary_qkv(packed, freqs[:8], 16) is None
    assert vt._ROTARY_STATE["passed"] is None


def test_a_tower_gives_the_same_bits_with_the_kernel(monkeypatch):
    config = vt.Qwen3VLVisionConfig(
        depth=2, hidden_size=144, intermediate_size=96, out_hidden_size=64, num_heads=2,
        patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
        num_position_embeddings=16,
    )
    mx.random.seed(5)
    tower = vt.Qwen3VLVisionTower(config)
    tower.set_dtype(mx.bfloat16)
    pixels = mx.random.uniform(shape=(80, 3 * 2 * 16 * 16)).astype(mx.bfloat16)
    grid = [(1, 8, 10)]
    monkeypatch.setenv(vt._ROTARY_ENV, "0")
    ops, _ = tower(pixels, grid)
    mx.eval(ops)
    monkeypatch.delenv(vt._ROTARY_ENV)
    fused, _ = tower(pixels, grid)
    mx.eval(fused)
    assert vt._ROTARY_STATE["passed"] is True
    assert mx.array_equal(fused, ops).item()
