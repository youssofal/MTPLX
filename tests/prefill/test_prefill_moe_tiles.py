"""The routed experts' two prefill products on per-expert tiles
(mtplx/kernels/prefill_moe_tiles.py) and the rows-per-expert diagnostic
(mtplx/kernels/prefill_moe_route_stats.py).

Class A: for every tiling the kernel can be asked for, the down product must
be bit-identical to ``mx.gather_qmm(..., sorted_indices=True)`` and the
gate/up product to the shipped chain (the gather over ``tokens[row_map]``, the
split and ``nn.silu(gate) * up``), at the family's real geometry and at chunk
widths the product uses, for any spread of rows over experts (empty experts,
one-row experts, one expert holding everything, a row count past MLX 0.32.2's
16-bit bound).  A row's result must not depend on the rows around it.

Off by default: with the switches unset the model's call site gets None after
one environment lookup.  It declines outside the prefill phase, below the row
floor, and where there are no tensor units (the M1 to M4 rehearsal); a failed
first-use check falls back to the shipped path and is counted.
"""

from __future__ import annotations

import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx import moe_sorted_gather as msg
from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import moe_sorted_gather_nax as nax_gather
from mtplx.kernels import prefill_moe_route_stats as route_stats
from mtplx.kernels import prefill_moe_tiles as tiles

needs_tensor_units = pytest.mark.skipif(
    not nax_detect.nax_available() or nax_gather._mlx_headers() is None,
    reason="the kernel runs only on tensor-unit GPUs with MLX's kernel headers installed",
)

# tm, tn, rg, db, tx: every output-tile shape, tile heights from 32 to 192 rows,
# both buffer modes, both grid layouts, and every count of loading threads.
PLANS = [
    tiles.Plan(2, 2, 1, True, 0),
    tiles.Plan(2, 2, 2, True, 0),
    tiles.Plan(2, 2, 2, False, 0),
    tiles.Plan(2, 2, 3, True, 0),
    tiles.Plan(2, 2, 3, True, 32),
    tiles.Plan(2, 2, 3, False, 7),
    tiles.Plan(2, 2, 4, True, 32),
    tiles.Plan(2, 2, 6, True, 0),
    tiles.Plan(2, 4, 2, True, 0),
    tiles.Plan(2, 4, 3, False, 0),
    tiles.Plan(2, 4, 4, True, 32),
    tiles.Plan(4, 2, 1, True, 0),
    tiles.Plan(4, 2, 2, True, 5),
    tiles.Plan(4, 4, 1, True, 0),
]


def _plan_id(p: tiles.Plan) -> str:
    return f"tm{p.tm}_tn{p.tn}_rg{p.rg}_db{int(p.db)}_tx{p.tx}"


def _bits(a: mx.array) -> np.ndarray:
    mx.eval(a)
    return np.array(a.view(mx.uint16))


def _weights(experts, n, k, group_size, bits, dtype=mx.bfloat16, seed=0, chunk=64):
    mx.random.seed(seed)
    parts = []
    for start in range(0, experts, chunk):
        w = (mx.random.normal((min(chunk, experts - start), n, k)) * 0.05).astype(dtype)
        part = mx.quantize(w, group_size=group_size, bits=bits)
        mx.eval(*part)
        parts.append(part)
    out = tuple(mx.concatenate([p[i] for p in parts], axis=0) for i in range(3))
    mx.eval(*out)
    return out


def _routed(tokens, experts, top_k, k, dtype=mx.bfloat16, seed=1, skew=0.0):
    """Tokens and their expert-sorted routing, the way the model sorts them."""

    mx.random.seed(seed)
    x = (mx.random.normal((tokens, k)) * 0.5).astype(dtype)
    logits = mx.random.normal((tokens, experts))
    if skew:
        logits = logits + skew * mx.random.normal((1, experts))
    inds = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.uint32)
    tok, row_map, idx, inv = msg.sort_rows(x, inds)
    mx.eval(tok, row_map, idx, inv)
    return tok, row_map, idx, inv


def _from_counts(counts, tokens, k, dtype=mx.bfloat16, seed=2):
    """A hand-made spread: ``counts[e]`` sorted rows for expert ``e``, each
    reading some token row."""

    mx.random.seed(seed)
    x = (mx.random.normal((tokens, 1, k)) * 0.5).astype(dtype)
    idx = np.repeat(np.arange(len(counts), dtype=np.uint32), counts)
    row_map = (np.arange(idx.size, dtype=np.uint32) * 7 + 3) % tokens
    idx, row_map = mx.array(idx), mx.array(row_map.astype(np.uint32))
    mx.eval(x, idx, row_map)
    return x, row_map, idx


def _stock_down(h, wq, s, b, idx, group_size, bits):
    return msg.gather_qmm(
        h, wq, s, b, rhs_indices=idx, transpose=True, group_size=group_size, bits=bits, sorted_indices=True
    )


def _stock_gate_up(tok, row_map, wq, s, b, idx, group_size, bits):
    """The chain Flash-Next's expert module ran before any kernel of ours."""

    gu = msg.gather_qmm(
        tok[row_map], wq, s, b, rhs_indices=idx, transpose=True,
        group_size=group_size, bits=bits, sorted_indices=True,
    )
    gate, up = mx.split(gu, 2, axis=-1)
    return nn.silu(gate) * up


def _launch_down(h, wq, s, b, idx, plan, group_size=32, bits=4):
    return tiles._launch(h, None, wq, s, b, idx, group_size=group_size, bits=bits, paired=False, tiling=plan)


def _launch_gate_up(tok, row_map, wq, s, b, idx, plan, group_size=32, bits=4):
    return tiles._launch(tok, row_map, wq, s, b, idx, group_size=group_size, bits=bits, paired=True, tiling=plan)


#: What ships on with the switches unset (the fixture below empties it).
_SHIPPED_DEFAULTS = tiles._DEFAULT_ON


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name in (tiles.ENV_DOWN, tiles.ENV_GATE_UP, tiles.ENV_PLAN, tiles.ENV_ROUTE_STATS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tiles, "_CHECKED", {})
    # These cases drive the levers by their switches; what ships on with the
    # switches unset has its own test.
    monkeypatch.setattr(tiles, "_DEFAULT_ON", frozenset())
    monkeypatch.setattr(tiles, "_STATS", {key: 0 for key in tiles._STATS})
    monkeypatch.setattr(nax_gather, "_CANARY", {})


# --- the plan -----------------------------------------------------------------------------------------


def test_every_tested_plan_is_valid_and_stages_whole_bytes():
    for plan in PLANS:
        assert plan.valid(), plan
        assert plan.loading_threads <= plan.threads
        # 64 weight rows of a 64-deep K block: 2,048 packed bytes at 4 bits, 4,096 at 8
        for packed in (2048, 4096):
            assert packed % plan.loading_threads == 0


def test_plan_follows_rows_per_expert_and_stays_valid():
    for paired in (True, False):
        heights = [tiles.plan(rows, 512, paired=paired).tile_rows for rows in (5120, 20480, 40960, 81920)]
        assert heights == sorted(heights), "more rows per expert never picks a shorter tile"
    for rows in (4096, 5120, 20480, 32770, 40960, 81920, 163840):
        for paired in (True, False):
            assert tiles.plan(rows, 512, paired=paired).valid()


def test_forced_plan_is_parsed_and_a_bad_one_is_ignored(monkeypatch):
    default = tiles.plan(40960, 512, paired=True)
    monkeypatch.setenv(tiles.ENV_PLAN, "tm=2,tn=4,rg=3,db=0,tx=16")
    forced = tiles.Plan(2, 4, 3, False, 16)
    assert forced != default
    assert tiles.plan(40960, 512, paired=True) == forced and tiles.plan(40960, 512, paired=False) == forced
    for bad in ("rg=0", "tm=3,rg=2", "rg=2,tn=8", "rows=64", "rg=two", "tm=2,tn=2", "rg=40", "rg=2,tx=-1"):
        monkeypatch.setenv(tiles.ENV_PLAN, bad)
        assert tiles.plan(40960, 512, paired=True) == default, bad


# --- bits, every plan ---------------------------------------------------------------------------------


@needs_tensor_units
@pytest.mark.parametrize("plan", PLANS, ids=_plan_id)
def test_down_is_bit_identical_to_mlx_sorted_gather(plan):
    tok, _row_map, idx, _ = _routed(700, 64, 10, 128, seed=3)
    wq, s, b = _weights(64, 256, 128, 32, 4)
    mx.random.seed(9)
    h = (mx.random.normal((int(idx.shape[0]), 1, 128)) * 0.5).astype(mx.bfloat16)
    ours = _launch_down(h, wq, s, b, idx, plan)
    assert np.array_equal(_bits(ours), _bits(_stock_down(h, wq, s, b, idx, 32, 4)))


@needs_tensor_units
@pytest.mark.parametrize("plan", PLANS, ids=_plan_id)
def test_gate_up_is_bit_identical_to_the_stock_chain(plan):
    tok, row_map, idx, _ = _routed(700, 64, 10, 256, seed=4)
    wq, s, b = _weights(64, 256, 256, 32, 4, seed=5)
    ours = _launch_gate_up(tok, row_map, wq, s, b, idx, plan)
    assert tuple(ours.shape) == (int(idx.shape[0]), 1, 128)
    assert np.array_equal(_bits(ours), _bits(_stock_gate_up(tok, row_map, wq, s, b, idx, 32, 4)))


@needs_tensor_units
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size,bits", [(32, 4), (64, 4), (128, 4), (32, 8), (64, 8)])
@pytest.mark.parametrize("plan", [tiles.Plan(2, 2, 3, True, 0), tiles.Plan(2, 4, 4, True, 32), tiles.Plan(2, 2, 1, False, 0)], ids=_plan_id)
def test_every_packing_and_dtype_both_products(dtype, group_size, bits, plan):
    """The Speed packs are 4-bit group 32, the Quality pack 8-bit group 64."""

    tok, row_map, idx, _ = _routed(520, 32, 10, 256, dtype=dtype, seed=6)
    wq, s, b = _weights(32, 256, 256, group_size, bits, dtype=dtype, seed=7)
    ours = _launch_gate_up(tok, row_map, wq, s, b, idx, plan, group_size, bits)
    assert np.array_equal(_bits(ours), _bits(_stock_gate_up(tok, row_map, wq, s, b, idx, group_size, bits)))
    mx.random.seed(8)
    h = (mx.random.normal((int(idx.shape[0]), 1, 256)) * 0.5).astype(dtype)
    ours = _launch_down(h, wq, s, b, idx, plan, group_size, bits)
    assert np.array_equal(_bits(ours), _bits(_stock_down(h, wq, s, b, idx, group_size, bits)))


@needs_tensor_units
@pytest.mark.parametrize(
    "counts",
    [
        [0, 5120, 0, 0],  # one expert holds every row
        [1, 0, 1, 4500, 1, 1],  # one-row experts beside a large one
        [96, 96, 96, 0, 96, 4096, 192],  # exact multiples of every tile height
        [97, 65, 33, 17, 4200, 15, 31, 63, 95, 127, 129],  # one past and one short of each boundary
        [16] * 300,  # 300 experts of one fragment each
        [0] * 20 + [4200] + [0] * 11,  # empty experts on both sides
    ],
    ids=["one_expert", "one_row_experts", "exact_tiles", "boundaries", "many_small", "empty_around"],
)
@pytest.mark.parametrize("plan", [tiles.Plan(2, 2, 3, True, 0), tiles.Plan(2, 2, 2, False, 9), tiles.Plan(2, 4, 4, True, 32)], ids=_plan_id)
def test_any_spread_of_rows_over_experts(counts, plan):
    experts = len(counts)
    x, row_map, idx = _from_counts(counts, tokens=613, k=128)
    wq, s, b = _weights(experts, 128, 128, 32, 4, seed=11)
    ours = _launch_gate_up(x, row_map, wq, s, b, idx, plan)
    assert np.array_equal(_bits(ours), _bits(_stock_gate_up(x, row_map, wq, s, b, idx, 32, 4)))
    mx.random.seed(12)
    h = (mx.random.normal((int(idx.shape[0]), 1, 128)) * 0.5).astype(mx.bfloat16)
    ours = _launch_down(h, wq, s, b, idx, plan)
    assert np.array_equal(_bits(ours), _bits(_stock_down(h, wq, s, b, idx, 32, 4)))


@needs_tensor_units
def test_a_rows_result_does_not_depend_on_the_rows_around_it():
    """The same sorted rows with other rows of other experts around them, in
    another tile and another slot: identical bits per row."""

    plan = tiles.Plan(2, 2, 3, True, 0)
    wq, s, b = _weights(8, 128, 128, 32, 4, seed=13)
    mx.random.seed(14)
    k = 128
    x = (mx.random.normal((400, 1, k)) * 0.5).astype(mx.bfloat16)
    counts_a = [700, 50, 0, 1300, 77, 900, 1100, 5]
    counts_b = [3, 50, 800, 1300, 77, 2000, 0, 5]
    outs = []
    for counts in (counts_a, counts_b):
        idx = mx.array(np.repeat(np.arange(8, dtype=np.uint32), counts))
        # sorted row j of expert e reads token (j * 5 + e) % 400 in both calls
        within = np.concatenate([np.arange(c) for c in counts])
        row_map = mx.array(((within * 5 + np.repeat(np.arange(8), counts)) % 400).astype(np.uint32))
        outs.append((np.array(_bits(_launch_gate_up(x, row_map, wq, s, b, idx, plan))), np.cumsum([0] + counts)))
    (ya, sa), (yb, sb) = outs
    for expert in (1, 3, 4, 7):  # experts with the same rows in both calls
        assert np.array_equal(ya[sa[expert] : sa[expert + 1]], yb[sb[expert] : sb[expert + 1]])
    assert np.array_equal(ya[sa[0] : sa[0] + 3], yb[sb[0] : sb[0] + 3])


# --- the real geometry --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_experts():
    """512 experts of 2,560 -> 640 -> 2,560 as the Optimized Speed recipe packs
    them (4-bit group 32, gate and up fused along the rows): about 1.2 GB."""

    return _weights(512, 1280, 2560, 32, 4, seed=21), _weights(512, 2560, 640, 32, 4, seed=22)


@needs_tensor_units
@pytest.mark.parametrize(
    "tokens,skew",
    [(4096, 0.0), (4096, 2.0), (2048, 0.0), (3277, 0.0), (411, 1.0)],
    ids=["chunk_4096", "chunk_4096_skewed", "chunk_2048", "ragged_past_16_bit_rows", "short_tail"],
)
def test_real_geometry_through_the_public_calls(real_experts, monkeypatch, tokens, skew):
    """Both products as the model calls them, with the plan the module picks,
    first-use check included: 4,096 and 2,048-row chunks, a 3,277-token chunk
    (32,770 routed rows: unaligned and past MLX 0.32.2's 16-bit row bound) and
    a 411-token last chunk."""

    (gw, gs, gb), (dw, ds, db) = real_experts
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    tok, row_map, idx, _ = _routed(tokens, 512, 10, 2560, seed=tokens, skew=skew)
    h = tiles.gate_up(tok, row_map, gw, gs, gb, idx, group_size=32, bits=4)
    assert h is not None, tiles.stats()
    assert np.array_equal(_bits(h), _bits(_stock_gate_up(tok, row_map, gw, gs, gb, idx, 32, 4)))
    y = tiles.down(h, dw, ds, db, idx, group_size=32, bits=4)
    assert y is not None, tiles.stats()
    assert np.array_equal(_bits(y), _bits(_stock_down(h, dw, ds, db, idx, 32, 4)))
    # the second call of each instantiation skips the check and still matches
    again = tiles.down(h, dw, ds, db, idx, group_size=32, bits=4)
    assert np.array_equal(_bits(again), _bits(y))
    stats = tiles.stats()
    assert stats["gate_up_calls"] == 1 and stats["down_calls"] == 2
    assert stats["checks"] == 2 and stats["check_failures"] == 0 and stats["fallbacks"] == 0


# --- off by default, and where it declines ------------------------------------------------------------


class _Switch(nn.Module):
    """The attributes the model's fused gate/up switch block exposes."""

    def __init__(self, gu, down):
        super().__init__()
        self.gu_weight, self.gu_scales, self.gu_biases = gu
        self.group_size, self.bits, self.mode = 32, 4, "affine"
        self.down_proj = down


def _small_switch(experts=64, hidden=256, inter=128):
    down = QuantizedSwitchLinear(inter, hidden, experts, bias=False, group_size=32, bits=4)
    down.weight, down.scales, down.biases = _weights(experts, hidden, inter, 32, 4, seed=31)
    return _Switch(_weights(experts, 2 * inter, hidden, 32, 4, seed=32), down)


def test_unset_switches_return_none_and_count_nothing():
    sw = _small_switch()
    tok, row_map, idx, _ = _routed(700, 64, 10, 256, seed=33)
    with attention_phase("prefill"):
        assert tiles.switch_gate_up(sw, tok, row_map, idx) is None
        h = msg.swiglu_rows(tok, row_map, sw.gu_weight, sw.gu_scales, sw.gu_biases, idx, group_size=32, bits=4)
        assert tiles.switch_down(sw.down_proj, h, idx) is None
    assert tiles.gate_up(tok, row_map, sw.gu_weight, sw.gu_scales, sw.gu_biases, idx, group_size=32, bits=4) is None
    assert all(value == 0 for value in tiles.stats().values())


@needs_tensor_units
def test_set_switches_serve_the_prefill_phase_only(monkeypatch):
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    sw = _small_switch()
    tok, row_map, idx, _ = _routed(700, 64, 10, 256, seed=34)
    for phase in ("decode", "decode_verify"):
        with attention_phase(phase):
            assert tiles.switch_gate_up(sw, tok, row_map, idx) is None
    assert tiles.stats()["checks"] == 0
    with attention_phase("prefill"):
        h = tiles.switch_gate_up(sw, tok, row_map, idx)
        assert h is not None
        y = tiles.switch_down(sw.down_proj, h, idx)
        assert y is not None
    assert np.array_equal(_bits(h), _bits(_stock_gate_up(tok, row_map, sw.gu_weight, sw.gu_scales, sw.gu_biases, idx, 32, 4)))
    assert np.array_equal(_bits(y), _bits(sw.down_proj(h, idx, sorted_indices=True)))


@needs_tensor_units
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits, group", [(8, 64), (4, 64), (4, 32)])
def test_from_four_rows_an_expert_both_products_are_the_librarys(bits, group, dtype):
    """The floor of the affine tiles: from here on MLX multiplies sorted rows on the matrix units itself, in our steps."""

    experts, k, n = 32, 512, 256
    assert tiles.min_rows(experts) == 4 * experts and tiles.min_rows(1024) == tiles.min_rows() == 4096
    keys = mx.random.split(mx.random.key(bits + group), 5)
    w = mx.random.randint(0, 1 << 31, (experts, n, k * bits // 32), key=keys[0]).astype(mx.uint32) * 2 + 1
    scales = (0.001 + 0.02 * mx.random.uniform(shape=(experts, n, k // group), key=keys[1])).astype(dtype)
    biases = (-0.05 * mx.random.uniform(shape=scales.shape, key=keys[2])).astype(dtype)
    for rows in (4 * experts, 4 * experts + 1, 200, 333, 1000):
        idx = mx.sort((mx.random.uniform(shape=(rows,), key=mx.random.key(rows)) ** 2 * experts).astype(mx.uint32))
        x = (mx.random.normal((rows, 1, k), key=keys[3]) * 2.0 ** mx.random.randint(-6, 4, (rows, 1, 1), key=keys[4])).astype(dtype)
        want = mx.gather_qmm(x, w, scales, biases, rhs_indices=idx, transpose=True, group_size=group, bits=bits, sorted_indices=True)
        gate, up = mx.split(want, 2, axis=-1)
        how = dict(group_size=group, bits=bits, tiling=tiles.plan(rows, experts, paired=False, bits=bits))
        assert np.array_equal(_bits(tiles._launch(x, None, w, scales, biases, idx, paired=False, **how)), _bits(want)), rows
        assert np.array_equal(_bits(tiles._launch(x, None, w, scales, biases, idx, paired=True, **how)), _bits(nn.silu(gate) * up)), rows


def test_below_the_row_floor_and_other_shapes_decline(monkeypatch):
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    sw = _small_switch()
    tokens = max(1, (tiles.min_rows(64) - 1) // 10)
    tok, row_map, idx, _ = _routed(tokens, 64, 10, 256, seed=35)
    args = (sw.gu_weight, sw.gu_scales, sw.gu_biases, idx)
    assert tiles.gate_up(tok, row_map, *args, group_size=32, bits=4) is None
    tok, row_map, idx, _ = _routed(700, 64, 10, 256, seed=36)
    args = (sw.gu_weight, sw.gu_scales, sw.gu_biases, idx)
    assert tiles.gate_up(tok.astype(mx.float32), row_map, *args, group_size=32, bits=4) is None
    assert tiles.gate_up(tok, row_map, *args, group_size=32, bits=4, mode="mxfp4") is None
    assert tiles.gate_up(tok, row_map.astype(mx.int32), *args, group_size=32, bits=4) is None
    assert tiles.gate_up(tok, row_map[:-1], *args, group_size=32, bits=4) is None
    with attention_phase("prefill"):
        biased = QuantizedSwitchLinear(128, 256, 64, bias=True, group_size=32, bits=4)
        h = (mx.zeros((7000, 1, 128))).astype(mx.bfloat16)
        assert tiles.switch_down(biased, h, idx) is None
    assert tiles.stats()["checks"] == 0


def test_a_process_that_only_pretends_to_have_no_tensor_units_gets_the_shipped_bits(monkeypatch):
    """The M1 to M4 switch set inside a running process: the detector then says
    no tensor units, but MLX read its GPU family when it started and keeps its
    tensor-unit kernels.  The simdgroup-matrix tiles are then compared with
    another arithmetic, so the first-use check decides: whatever comes back is
    the shipped path's bits, or None.  (The real path, a process started with
    the switch, is tests/prefill/test_prefill_moe_tiles_simd.py.)"""

    sw = _small_switch()
    tok, row_map, idx, _ = _routed(700, 64, 10, 256, seed=37)
    h = msg.swiglu_rows(tok, row_map, sw.gu_weight, sw.gu_scales, sw.gu_biases, idx, group_size=32, bits=4)
    y = msg.switch_linear(sw.down_proj, h, idx, sorted_indices=True)
    mx.eval(h, y)
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setenv("MLX_METAL_GPU_ARCH", "applegpu_g16s")
    assert not nax_detect.nax_available()
    with attention_phase("prefill"):
        for _ in range(2):
            got_h = tiles.switch_gate_up(sw, tok, row_map, idx)
            got_y = tiles.switch_down(sw.down_proj, h, idx)
            assert got_h is None or np.array_equal(_bits(got_h), _bits(h))
            assert got_y is None or np.array_equal(_bits(got_y), _bits(y))
    stats = tiles.stats()
    assert stats["checks"] == 2 and stats["check_failures"] <= 2
    assert stats["fallbacks"] == 2 * stats["check_failures"]


@needs_tensor_units
def test_a_failed_first_use_check_falls_back_and_is_counted(monkeypatch, capsys):
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    sw = _small_switch()
    _tok, _row_map, idx, _ = _routed(700, 64, 10, 256, seed=38)
    mx.random.seed(39)
    h = (mx.random.normal((int(idx.shape[0]), 1, 128)) * 0.5).astype(mx.bfloat16)
    real = tiles._launch

    def one_bit_off(*args, **kwargs):
        out = real(*args, **kwargs)
        flat = out.reshape(-1).view(mx.uint16)
        return mx.concatenate([flat[:1] ^ 1, flat[1:]]).view(out.dtype).reshape(out.shape)

    monkeypatch.setattr(tiles, "_launch", one_bit_off)
    dn = sw.down_proj
    assert tiles.down(h, dn.weight, dn.scales, dn.biases, idx, group_size=32, bits=4) is None
    assert "off for" in capsys.readouterr().err
    # stays off for the process, without checking again, and the kernel is not launched
    monkeypatch.setattr(tiles, "_launch", lambda *a, **k: pytest.fail("launched after a failed check"))
    assert tiles.down(h, dn.weight, dn.scales, dn.biases, idx, group_size=32, bits=4) is None
    stats = tiles.stats()
    assert stats["checks"] == 1 and stats["check_failures"] == 1 and stats["fallbacks"] == 2 and stats["down_calls"] == 0


@needs_tensor_units
def test_a_kernel_that_cannot_be_built_falls_back_and_is_counted(monkeypatch):
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    sw = _small_switch()
    tok, row_map, idx, _ = _routed(700, 64, 10, 256, seed=40)

    def broken(*args, **kwargs):
        raise RuntimeError("[metal::Device] Unable to build metal library from source")

    monkeypatch.setattr(tiles, "_launch", broken)
    assert tiles.gate_up(tok, row_map, sw.gu_weight, sw.gu_scales, sw.gu_biases, idx, group_size=32, bits=4) is None
    assert tiles.stats()["check_failures"] == 1 and tiles.stats()["fallbacks"] == 1


# --- through the model's own block --------------------------------------------------------------------


def _model_block(experts=64, hidden=256, inter=128, top_k=10):
    from mtplx.models import qwen4_exp as fam

    class Args:
        hidden_size = hidden
        moe_intermediate_size = inter
        shared_expert_intermediate_size = inter
        norm_topk_prob = True
        num_experts = experts
        num_experts_per_tok = top_k

    block = fam.SparseMoeBlock(Args())
    sw = _small_switch(experts, hidden, inter)
    block.switch_mlp = fam._FusedGateUpSwitchGLU(
        sw.down_proj, sw.gu_weight, sw.gu_scales, sw.gu_biases, 32, 4, "affine"
    )
    block.set_dtype(mx.bfloat16)
    mx.eval(block.parameters())
    return block


@needs_tensor_units
@pytest.mark.parametrize("shape", [(1, 700, 256), (2, 350, 256), (1, 413, 256)], ids=["one_sequence", "batch_of_two", "odd_tail"])
def test_the_models_block_is_bit_identical_with_the_switches_set(monkeypatch, shape):
    """The whole experts block as a prefill forward calls it.  Rows are rows:
    a batch of two (the image-turn shape of some callers) flattens the same way."""

    block = _model_block()
    mx.random.seed(41)
    x = (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    with attention_phase("prefill"):
        off = _bits(block(x))
    assert all(value == 0 for value in tiles.stats().values())
    monkeypatch.setenv(tiles.ENV_DOWN, "1")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    with attention_phase("prefill"):
        on = _bits(block(x))
        again = _bits(block(x))
    assert np.array_equal(on, off) and np.array_equal(again, off)
    stats = tiles.stats()
    assert stats["gate_up_calls"] == 2 and stats["down_calls"] == 2 and stats["fallbacks"] == 0
    # a decode-phase call of the same block never reaches the kernel
    with attention_phase("decode"):
        assert np.array_equal(_bits(block(x)), off)
    assert tiles.stats()["gate_up_calls"] == 2


# --- the rows-per-expert diagnostic -------------------------------------------------------------------


def test_spread_counts_tiles_and_live_fragments():
    counts = np.array([0, 80, 16, 1, 200, 0, 96])
    row = route_stats.spread(counts)
    assert row["routed_rows"] == 393 and row["experts"] == 7 and row["experts_used"] == 5
    assert row["rows_per_used_expert_max"] == 200 and row["experts_under_16_rows"] == 1
    assert row["tiles"]["64"]["tiles"] == 2 + 1 + 1 + 4 + 2
    assert row["tiles"]["96"]["tiles"] == 1 + 1 + 1 + 3 + 1
    assert row["tiles"]["128"]["tiles"] == 1 + 1 + 1 + 2 + 1
    live = (5 + 1 + 1 + 13 + 6) * 16
    assert row["rows_in_live_16_row_fragments_over_rows"] == round(live / 393, 4)
    assert route_stats.spread(np.zeros(4, dtype=np.int64))["experts_used"] == 0


def test_the_diagnostic_writes_one_line_per_prefill_call_and_stops(monkeypatch, tmp_path):
    target = tmp_path / "route.jsonl"
    sw = _small_switch()
    tok, row_map, idx, _ = _routed(700, 64, 10, 256, seed=42)
    monkeypatch.setattr(route_stats, "_STATE", {"calls": 0})
    with attention_phase("prefill"):
        tiles.switch_gate_up(sw, tok, row_map, idx)
    assert not target.exists(), "unset: nothing is written"
    monkeypatch.setenv(tiles.ENV_ROUTE_STATS, str(target))
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS_CALLS", "2")
    with attention_phase("decode"):
        tiles.switch_gate_up(sw, tok, row_map, idx)
    assert not target.exists(), "only prefill forwards are recorded"
    with attention_phase("prefill"):
        for _ in range(3):
            assert tiles.switch_gate_up(sw, tok, row_map, idx) is None  # the lever itself is still off
    lines = [json.loads(line) for line in target.read_text().splitlines()]
    assert [line["call"] for line in lines] == [1, 2]
    assert lines[0]["tokens"] == 700 and lines[0]["routed_rows"] == 7000
    assert len(lines[0]["counts"]) == 64 and sum(lines[0]["counts"]) == 7000


def test_a_lever_in_the_default_set_is_on_until_its_switch_says_no(monkeypatch):
    """How a measured lever ships: named in the set, on with the switch unset, off with the switch at 0."""

    assert not tiles.down_enabled() and not tiles.gate_up_enabled()
    monkeypatch.setattr(tiles, "_DEFAULT_ON", frozenset({tiles.ENV_DOWN}))
    assert tiles.down_enabled() and not tiles.gate_up_enabled()
    monkeypatch.setenv(tiles.ENV_DOWN, "0")
    assert not tiles.down_enabled()
    monkeypatch.setenv(tiles.ENV_GATE_UP, "1")
    assert tiles.gate_up_enabled()


def test_what_ships_on_with_the_switches_unset(monkeypatch):
    """Both products run on per-expert tiles with no switch set, and a switch at 0 turns its product back to the
    shipped kernel."""

    assert _SHIPPED_DEFAULTS == frozenset({tiles.ENV_DOWN, tiles.ENV_GATE_UP})
    monkeypatch.setattr(tiles, "_DEFAULT_ON", _SHIPPED_DEFAULTS)
    assert tiles.down_enabled() and tiles.gate_up_enabled()
    block = _model_block()
    mx.random.seed(43)
    x = (mx.random.normal((1, 700, 256)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    monkeypatch.setenv(tiles.ENV_DOWN, "0")
    monkeypatch.setenv(tiles.ENV_GATE_UP, "0")
    with attention_phase("prefill"):
        off = _bits(block(x))
    assert all(value == 0 for value in tiles.stats().values())
    monkeypatch.delenv(tiles.ENV_DOWN)
    monkeypatch.delenv(tiles.ENV_GATE_UP)
    with attention_phase("prefill"):
        ours = _bits(block(x))
    assert np.array_equal(ours, off)
    stats = tiles.stats()
    assert stats["fallbacks"] == 0 and stats["check_failures"] == 0
    assert (stats["gate_up_calls"], stats["down_calls"]) == (1, 1)
