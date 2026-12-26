"""The experts of a very short prompt piece: every bit of MLX's row-by-row product, and its list of stretches."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx.attention_context import attention_phase
from mtplx.kernels import prefill_moe_tiles as tiles
from mtplx.kernels import prompt_expert_rows as few
from mtplx.models.qwen4_exp import _FusedGateUpSwitchGLU

pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device() == mx.gpu and tiles._path() == "tensor_units"), reason="needs an M5"
)
EXPERTS = 64


def _bits(a):
    return a.view(mx.uint16)


def _bank(rows_of_weights, k, bits, group, dtype, seed, experts=EXPERTS):
    keys = mx.random.split(mx.random.key(seed), 3)
    w = mx.random.randint(0, 1 << 31, (experts, rows_of_weights, k * bits // 32), key=keys[0]).astype(mx.uint32) * 2 + 1
    scales = (0.001 + 0.02 * mx.random.uniform(shape=(experts, rows_of_weights, k // group), key=keys[1])).astype(dtype)
    return w, scales, (-0.05 * mx.random.uniform(shape=scales.shape, key=keys[2])).astype(dtype)


def _tokens(count, k, dtype, seed=1):
    # columns of very different size: only then do the sums round, and only then does their order show
    keys = mx.random.split(mx.random.key(seed), 3)
    size = mx.random.randint(-3, 3, (count, 1), key=keys[1]) + mx.random.randint(-6, 4, (1, k), key=keys[2])
    return (mx.random.normal((count, k), key=keys[0]) * 2.0 ** size.astype(mx.float32)).astype(dtype)


def _sorted_experts(rows, seed, experts=EXPERTS):
    """A few experts with many rows, most with one or two, some with none."""
    return mx.sort((mx.random.uniform(shape=(rows,), key=mx.random.key(seed)) ** 3 * experts).astype(mx.uint32))


#: A turn of 33 to 127 words routes 264 to 1,016 rows over the 35B's 256 experts: more than one row a thread of the list.
@pytest.mark.parametrize("rows, count_of_experts", [(64, 64), (65, 64), (100, 64), (255, 64), (257, 256), (600, 256), (1016, 256), (1023, 256), (2047, 512)])
def test_the_stretches_cover_every_row_once(rows, count_of_experts):
    experts = _sorted_experts(rows, seed=rows, experts=count_of_experts)
    with attention_phase("prefill"):
        got = few.stretches_of(experts, count_of_experts)
    listed, ids, at = got.listed[: int(got.count.item())].tolist(), experts.tolist(), 0
    for first, what in listed:
        expert, count = what & 0xFFFF, what >> 16
        assert first == at and 1 <= count <= few.ROWS and ids[first : first + count] == [expert] * count
        at += count
        assert count == few.ROWS or at == rows or ids[at] != expert  # only the last stretch of an expert may be short
    assert at == rows and len(listed) <= got.listed.shape[0]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits, group", [(8, 64), (8, 32), (4, 64), (4, 32)])
def test_both_products_keep_every_bit(bits, group, dtype):
    how = dict(group_size=group, bits=bits)
    for rows, k, experts in ((64, 512, 64), (100, 1024, 64), (255, 2048, 64), (257, 2048, 256), (600, 512, 256), (1016, 1024, 256)):
        x, idx = _tokens(rows // 8 + 1, k, dtype), _sorted_experts(rows, seed=rows + 1, experts=experts)
        row_map = mx.random.randint(0, x.shape[0], (rows,), key=mx.random.key(3)).astype(mx.uint32)
        bank, factor = _bank(256, k, bits, group, dtype, 5, experts), mx.random.uniform(shape=(rows,), key=mx.random.key(8)).astype(dtype)
        with attention_phase("prefill"):
            cut = few.stretches_of(idx, experts)
        want = mx.gather_qmm(x[row_map][:, None], *bank, rhs_indices=idx, transpose=True, sorted_indices=True, **how)
        gate, up = mx.split(want, 2, axis=-1)
        glu = nn.silu(gate) * up
        for name, got, right in (
            ("down", few.launch(x[row_map][:, None], None, *bank, cut, paired=False, **how), want),
            ("gate and up", few.launch(x, row_map, *bank, cut, paired=True, **how), glu),
            ("weighted", few.launch(x, row_map, *bank, cut, paired=True, row_weights=factor, **how), glu * factor[:, None, None]),
        ):
            assert got.shape == right.shape and int((_bits(got) != _bits(right)).sum()) == 0, (name, rows, k)


def _block(bits, group):
    hidden, inter = 1024, 512
    down = QuantizedSwitchLinear(inter, hidden, EXPERTS, bias=False, group_size=group, bits=bits)
    down.weight, down.scales, down.biases = _bank(hidden, inter, bits, group, mx.bfloat16, seed=31)
    return _FusedGateUpSwitchGLU(down, *_bank(2 * inter, hidden, bits, group, mx.bfloat16, seed=32), group, bits, "affine")


@pytest.mark.parametrize("bits", [8, 4])
def test_the_block_takes_it_below_four_rows_an_expert_only(bits, monkeypatch):
    block, launched = _block(bits, 64), []
    real = few.launch
    monkeypatch.setattr(few, "launch", lambda *a, **k: launched.append(k["paired"]) or real(*a, **k))
    for tokens, expected in ((7, []), (20, [True, False]), (31, [True, False]), (32, [])):  # eight experts a token of 64
        x = _tokens(tokens, 1024, mx.bfloat16)
        picked = mx.argpartition(mx.random.normal((tokens, EXPERTS), key=mx.random.key(tokens)), kth=-8, axis=-1)[:, -8:].astype(mx.uint32)
        block(x, picked)  # outside a prompt nothing changes
        assert not launched
        with attention_phase("prefill"):
            first, again = block(x, picked), block(x, picked)
        assert launched[-2:] == expected and all(tiles._CHECKED[key] for key in tiles._CHECKED if str(key[0]).startswith("rows"))
        launched.clear()
        with attention_phase("prefill"), monkeypatch.context() as off:
            off.setattr(few, "stretches_of", lambda *a: None)
            want = block(x, picked)
        assert not launched and mx.array_equal(_bits(first), _bits(want)) and mx.array_equal(_bits(again), _bits(want))


def test_a_wrong_kernel_goes_back_to_mlx(monkeypatch, capsys):
    monkeypatch.setattr(tiles, "_CHECKED", {})
    block, x = _block(8, 64), _tokens(20, 1024, mx.bfloat16)
    picked = mx.argpartition(mx.random.normal((20, EXPERTS), key=mx.random.key(4)), kth=-8, axis=-1)[:, -8:].astype(mx.uint32)
    real = few.launch
    monkeypatch.setattr(few, "launch", lambda *a, **k: real(*a, **k) + 1)
    with attention_phase("prefill"):
        got = block(x, picked)
        monkeypatch.setattr(few, "stretches_of", lambda *a: None)
        want = block(x, picked)
    assert mx.array_equal(_bits(got), _bits(want)) and "off for ('rows" in capsys.readouterr().err


def test_a_load_proves_it_and_the_first_piece_does_not(monkeypatch):
    monkeypatch.setattr(tiles, "_CHECKED", {})
    how = dict(dtype=mx.bfloat16, group_size=64, bits=8, experts=EXPERTS)
    assert few.warm(**how, columns=1024, outs=1024, paired=True) == 2 and few.warm(**how, columns=512, outs=1024, paired=False) == 1
    block, before = _block(8, 64), dict(tiles._CHECKED)
    picked = mx.argpartition(mx.random.normal((20, EXPERTS), key=mx.random.key(4)), kth=-8, axis=-1)[:, -8:].astype(mx.uint32)
    with attention_phase("prefill"):
        mx.eval(block(_tokens(20, 1024, mx.bfloat16), picked))
    assert tiles._CHECKED == before and all(before.values())
