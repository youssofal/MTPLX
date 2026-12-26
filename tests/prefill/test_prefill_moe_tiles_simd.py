"""The routed experts' per-expert tiles on the simdgroup-matrix path (M1 to M4).

Runs only in a process whose GPU has no tensor units: on an M1 to M4 Mac, or on
a tensor-unit Mac started with the rehearsal switch, which puts MLX itself on
that path:

    MLX_METAL_GPU_ARCH=applegpu_g16s MTPLX_FORCE_GPU_FAMILY_FALLBACK=1 \
        python -m pytest tests/prefill/test_prefill_moe_tiles_simd.py

Class A against MLX's own sorted gather (16-row tiles) for both products and the
stock gate/up chain, and for 16-level codes against MLX's dense product of the
same weights.  Packings, dtypes, hand-made spreads with every count of live rows,
the public calls behind their switches, the model's own block, a failed first-use
check.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import moe_sorted_gather as msg
from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import prefill_moe_tiles as tiles

pytestmark = pytest.mark.skipif(
    nax_detect.nax_available() or tiles._simd_kernel() is None,
    reason="the simdgroup-matrix tiles serve only GPUs without tensor units (start the process with the rehearsal switch)",
)

# The helpers of the tensor-unit tests (weights, routing, hand-made spreads, the stock chains).
_spec = importlib.util.spec_from_file_location("_tile_helpers", Path(__file__).with_name("test_prefill_moe_tiles.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name in (tiles.ENV_DOWN, tiles.ENV_GATE_UP, tiles.ENV_PLAN):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tiles, "_CHECKED", {})
    # These cases drive the levers by their switches; what ships on with the
    # switches unset has its own test.
    monkeypatch.setattr(tiles, "_DEFAULT_ON", frozenset())
    monkeypatch.setattr(tiles, "_STATS", {key: 0 for key in tiles._STATS})


def _simd(x, row_map, wq, s, b, idx, group_size=32, bits=4, **kw):
    return tiles._launch_simd(x, row_map, wq, s, b, idx, group_size=group_size, bits=bits, **kw)


def test_both_products_equal_mlx():
    experts, hidden, inter = 64, 256, 128
    tok, row_map, idx, _ = base._routed(700, experts, 10, hidden, seed=3)
    gu = base._weights(experts, 2 * inter, hidden, 32, 4, seed=4)
    dn = base._weights(experts, hidden, inter, 32, 4, seed=5)
    fused = msg.gather_qmm(
        tok[row_map], *gu, rhs_indices=idx, transpose=True, group_size=32, bits=4, sorted_indices=True
    )
    assert np.array_equal(base._bits(_simd(tok, row_map, *gu, idx)), base._bits(fused))
    gate, up = mx.split(fused, 2, axis=-1)
    h = nn.silu(gate) * up
    mx.eval(h)
    assert np.array_equal(base._bits(_simd(tok, row_map, *gu, idx, paired=True)), base._bits(h))
    assert np.array_equal(base._bits(_simd(h, None, *dn, idx)), base._bits(base._stock_down(h, *dn, idx, 32, 4)))


def _in_one_go(rows, weights):
    """MLX's dense product as one sum over the inputs.  It adds a lone small product in slices of them, and one row in
    another kernel, but neither for a pair of products with two rows or more."""

    count = rows.shape[0]
    pair = mx.stack([mx.concatenate([rows, rows])] * 2)
    return mx.matmul(pair, mx.stack([weights.T, weights.T]))[0, :count]


@pytest.mark.parametrize("counts", [[*range(1, 66), 0, 130], [3, 0, 2, 1]], ids=["every_live_count", "six_rows"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("group", [32, 64])
def test_sixteen_level_codes_equal_the_dense_product_of_their_weights(group, dtype, counts):
    """The library has no kernel for these codes.  Its dense product of the weights they stand for adds the same
    terms in the same order, so the bits must be the same for every count of live rows."""

    k, n = 256, 128
    x, row_map, idx = base._from_counts(counts, 512, k)
    x = x.astype(dtype)
    codes = mx.random.randint(0, 16, (len(counts), n, k), key=mx.random.key(21)).astype(mx.uint32)
    packed = (codes.reshape(len(counts), n, k // 8, 8) << (4 * mx.arange(8, dtype=mx.uint32))).sum(axis=-1).astype(mx.uint32)
    scales = mx.abs(mx.random.normal((len(counts), n, k // group), key=mx.random.key(22)) * 0.05).astype(mx.float16)
    levels = mx.array([*tiles.LM4_MAG_EXACT, *(-m for m in tiles.LM4_MAG_EXACT)], dtype=mx.float32)
    dense = (levels[codes] * mx.repeat(scales.astype(mx.float32), group, axis=-1)).astype(dtype)
    want = mx.concatenate([
        _in_one_go(x[mx.array(np.array(row_map)[np.array(idx) == e])].reshape(-1, k), dense[e])
        for e, count in enumerate(counts) if count
    ])
    got = _simd(x, row_map, packed, scales, None, idx, group_size=group, lut4=True)
    assert np.array_equal(base._bits(got.reshape(-1, n)), base._bits(want))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("bits,group", [(4, 32), (4, 64), (4, 128), (8, 32), (8, 64)])
def test_packings_and_dtypes(bits, group, dtype):
    experts, n, k = 24, 128, 256
    tok, row_map, idx, _ = base._routed(600, experts, 8, k, dtype=dtype, seed=6)
    wq = base._weights(experts, n, k, group, bits, dtype=dtype, seed=7)
    stock = msg.gather_qmm(
        tok[row_map], *wq, rhs_indices=idx, transpose=True, group_size=group, bits=bits, sorted_indices=True
    )
    gate, up = mx.split(stock, 2, axis=-1)
    h = nn.silu(gate) * up
    assert np.array_equal(base._bits(_simd(tok, row_map, *wq, idx, group_size=group, bits=bits)), base._bits(stock))
    assert np.array_equal(base._bits(_simd(tok, row_map, *wq, idx, group_size=group, bits=bits, paired=True)), base._bits(h))


@pytest.mark.parametrize(
    "counts",
    [
        [0, 0, 5000, 0],
        [1] * 40 + [4960],
        [96, 192, 288, 64, 128, 32],
        [95, 97, 63, 65, 31, 33, 127, 129, 1, 191, 193],
        [16] * 300,
        [0, 700, 0, 0, 3, 0, 4400, 0],
        [*range(1, 66)],
    ],
    ids=["one_expert", "one_row_experts", "exact_tiles", "every_boundary", "one_fragment_experts", "empty_experts", "every_live_count"],
)
def test_hand_made_spreads(counts):
    k, n = 256, 128
    x, row_map, idx = base._from_counts(counts, 512, k)
    wq = base._weights(len(counts), n, k, 32, 4, seed=8)
    stock = msg.gather_qmm(
        x[row_map], *wq, rhs_indices=idx, transpose=True, group_size=32, bits=4, sorted_indices=True
    )
    gate, up = mx.split(stock, 2, axis=-1)
    h = nn.silu(gate) * up
    assert np.array_equal(base._bits(_simd(x, row_map, *wq, idx)), base._bits(stock))
    assert np.array_equal(base._bits(_simd(x, row_map, *wq, idx, paired=True)), base._bits(h))


def test_the_public_calls_serve_behind_their_switches_and_only_in_prefill(monkeypatch):
    sw = base._small_switch()
    tok, row_map, idx, _ = base._routed(700, 64, 10, 256, seed=9)
    h_ref = msg.swiglu_rows(tok, row_map, sw.gu_weight, sw.gu_scales, sw.gu_biases, idx, group_size=32, bits=4)
    y_ref = msg.switch_linear(sw.down_proj, h_ref, idx, sorted_indices=True)
    mx.eval(h_ref, y_ref)
    with attention_phase("prefill"):
        assert tiles.switch_gate_up(sw, tok, row_map, idx) is None
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    with attention_phase("decode"):
        assert tiles.switch_gate_up(sw, tok, row_map, idx) is None
    with attention_phase("prefill"):
        for _ in range(2):
            assert np.array_equal(base._bits(tiles.switch_gate_up(sw, tok, row_map, idx)), base._bits(h_ref))
            assert np.array_equal(base._bits(tiles.switch_down(sw.down_proj, h_ref, idx)), base._bits(y_ref))
    stats = tiles.stats()
    assert stats == {
        "down_calls": 2,
        "gate_up_calls": 2,
        "gate_up_a8_calls": 0,
        "fused_out_h32_calls": 0,
        "one_expert_views_bound": 0,
        "direct_schedule_reuses": 0,
        "direct_tile_indirect_launches": 0,
        "direct_tile_launches": 0,
        "direct_tile_scans": 0,
        "fallbacks": 0,
        "checks": 2,
        "check_failures": 0,
    }


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("bits", [4, 8])
def test_a_library_switch_layer_reads_a_prompt_on_the_tiles(monkeypatch, bits, dtype):
    """Qwen 3.6 35B and every other family on mlx-lm's ``SwitchGLU``: gate and up are two matrices there."""

    from mlx_lm.models.switch_layers import SwitchGLU

    monkeypatch.setattr(tiles, "_DEFAULT_ON", frozenset({tiles.ENV_DOWN, tiles.ENV_GATE_UP}))
    original = getattr(SwitchGLU.__call__, "__wrapped__", SwitchGLU.__call__)
    mx.random.seed(61)
    glu = SwitchGLU(256, 128, 64)
    for layer in (glu.gate_proj, glu.up_proj, glu.down_proj):
        layer.weight = (mx.random.normal(layer.weight.shape) * 0.05).astype(dtype)
    nn.quantize(glu, group_size=64, bits=bits)
    glu.eval()
    x = (mx.random.normal((1, 700, 256)) * 0.5).astype(dtype)
    chosen = mx.argsort(mx.random.uniform(shape=(1, 700, 64)), axis=-1)[..., :8].astype(mx.uint32)
    want = original(glu, x, chosen)
    assert np.array_equal(base._bits(msg.switch_glu_rows(glu, x, chosen, original)), base._bits(want))
    assert tiles.stats()["checks"] == 0  # outside of a prompt the library serves
    with attention_phase("prefill"):
        for served in (1, 2):  # the first use is checked, the second only served
            assert np.array_equal(base._bits(msg.switch_glu_rows(glu, x, chosen, original)), base._bits(want))
            said = tiles.stats()
            assert (said["gate_up_calls"], said["down_calls"], said["checks"], said["fallbacks"]) == (served, served, 2, 0)


def test_the_real_reduction_widths(monkeypatch):
    """Flash-Next's own K and N (2,560 into 1,280, 640 into 2,560), a few
    experts: the instantiations a real chunk compiles."""

    experts = 12
    tok, row_map, idx, _ = base._routed(820, experts, 5, 2560, seed=10)
    gu = base._weights(experts, 1280, 2560, 32, 4, seed=11, chunk=4)
    dn = base._weights(experts, 2560, 640, 32, 4, seed=12, chunk=4)
    h_ref = msg.swiglu_rows(tok, row_map, *gu, idx, group_size=32, bits=4)
    y_ref = base._stock_down(h_ref, *dn, idx, 32, 4)
    mx.eval(h_ref, y_ref)
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    h = tiles.gate_up(tok, row_map, *gu, idx, group_size=32, bits=4)
    y = tiles.down(h_ref, *dn, idx, group_size=32, bits=4)
    assert np.array_equal(base._bits(h), base._bits(h_ref)) and np.array_equal(base._bits(y), base._bits(y_ref))
    assert tiles.stats()["check_failures"] == 0


@pytest.mark.parametrize("shape", [(1, 700, 256), (2, 350, 256), (1, 413, 256)], ids=["one", "batch_of_two", "odd_tail"])
def test_the_models_block_is_bit_identical_with_the_switches_set(monkeypatch, shape):
    block = base._model_block()
    mx.random.seed(13)
    x = (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    with attention_phase("prefill"):
        off = base._bits(block(x))
    assert all(value == 0 for value in tiles.stats().values())
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    with attention_phase("prefill"):
        on = base._bits(block(x))
        again = base._bits(block(x))
    assert np.array_equal(on, off) and np.array_equal(again, off)
    stats = tiles.stats()
    assert stats["gate_up_calls"] == 2 and stats["down_calls"] == 2 and stats["fallbacks"] == 0


def test_a_failed_first_use_check_falls_back_and_is_counted(monkeypatch, capsys):
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    sw = base._small_switch()
    _tok, _row_map, idx, _ = base._routed(700, 64, 10, 256, seed=14)
    mx.random.seed(15)
    h = (mx.random.normal((int(idx.shape[0]), 1, 128)) * 0.5).astype(mx.bfloat16)
    real = tiles._launch_simd

    def one_bit_off(*args, **kwargs):
        y = real(*args, **kwargs)
        flat = y.reshape(-1).view(mx.uint16)
        return mx.concatenate([flat[:1] ^ 1, flat[1:]]).view(y.dtype).reshape(y.shape)

    monkeypatch.setattr(tiles, "_launch_simd", one_bit_off)
    with attention_phase("prefill"):
        assert tiles.switch_down(sw.down_proj, h, idx) is None
        assert tiles.switch_down(sw.down_proj, h, idx) is None
    assert "off for" in capsys.readouterr().err
    stats = tiles.stats()
    assert stats["checks"] == 1 and stats["check_failures"] == 1 and stats["fallbacks"] == 2 and stats["down_calls"] == 0

