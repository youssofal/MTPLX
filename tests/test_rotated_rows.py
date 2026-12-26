"""A group on an M5 rotates each row of the 16-level experts once, and keeps every bit."""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx import nax_detect
from mtplx.kernels import moe_grouped_verify as moe
from mtplx.kernels import rotated_rows

HIDDEN, INTER, TOP_K, EXPERTS = 2048, 512, 8, 128
FORM = dict(routed_mode="lut4_lm", routed_h32=True, use_one_expert_view=False)
BUILDERS = (moe._grouped_routed_glu_kernel, moe._grouped_routed_down_kernel, moe._fused_routed_down_shared_kernel)


@pytest.fixture(autouse=True)
def fresh_kernels():
    for builder in BUILDERS:
        builder.cache_clear()
    yield
    for builder in BUILDERS:
        builder.cache_clear()


@pytest.mark.parametrize("m5", [True, False])
def test_only_an_m5_reads_every_group_rotated(monkeypatch, m5):
    monkeypatch.setattr(rotated_rows, "_FASTER", {})
    monkeypatch.setattr(nax_detect, "nax_available", lambda: m5)
    dtype, signed = mx.bfloat16, dict(routed_mode="lut4_lm", routed_h32=True, has_signs=True, scale_dtype=mx.float16)
    glu, _ = moe._grouped_routed_glu_kernel(15, HIDDEN, INTER, TOP_K, 4, 32, False, 0, 8, 64, dtype, **signed)
    down = moe._grouped_routed_down_kernel(HIDDEN, INTER, 4, 32, dtype, **signed)
    fused, _ = moe._fused_routed_down_shared_kernel(
        8, HIDDEN, INTER, TOP_K, 4, 32, False, 0, 8, 64, 0, False, False, dtype, **signed)
    assert [isinstance(kernel, rotated_rows._Rotated) for kernel in (glu, down, fused)] == [m5] * 3
    assert [rotated_rows.serves(rows) for rows in (1, 3, 4, 15, 64)] == [False, False, m5, m5, m5]


def _group(rows: int, dtype):
    """The routed launches of one layer for ``rows`` rows: gate and up, then down (one launch with the rest up to 10 rows)."""

    keys = iter(mx.random.split(mx.random.key(rows), 16))
    codes = lambda *shape: mx.random.randint(0, 2**32 - 1, shape, dtype=mx.uint32, key=next(keys))
    size = lambda *shape: (0.02 * mx.random.uniform(0.5, 1.5, shape, key=next(keys))).astype(mx.float16)
    signs = lambda n: (2 * mx.random.randint(0, 2, (n,), key=next(keys)) - 1).astype(mx.int8)
    gate_up = (codes(EXPERTS, 2 * INTER, HIDDEN // 8), size(EXPERTS, 2 * INTER, HIDDEN // 32), None)
    outputs = (codes(EXPERTS, HIDDEN, INTER // 8), size(EXPERTS, HIDDEN, INTER // 32), None)
    in_signs, out_signs = signs(HIDDEN), signs(INTER)
    x = (3 * mx.random.normal((rows, HIDDEN), key=next(keys))).astype(dtype)
    logits = (2 * mx.random.normal((rows, EXPERTS), key=next(keys))).astype(dtype)
    ids, scores, _, groups = moe.route_tail_grouped(logits, None, None, top_k=TOP_K, norm_topk_prob=True)

    def run():
        h = moe.grouped_routed_glu(x, *gate_up, groups, top_k=TOP_K, bits=4, group_size=32, signs=in_signs, silu_tbl=moe.silu_table(dtype), **FORM)
        if rows > 10:
            done = moe.grouped_routed_down(h, *outputs, groups, bits=4, group_size=32, signs=out_signs, **FORM)
        else:
            done = moe.fused_routed_down_shared(h, outputs, ids, scores, None, None, None, None, None, routed_bits=4, routed_group=32, routed_signs=out_signs, **FORM)
        mx.eval(h, done)
        return h, done

    return run


@pytest.mark.skipif(not mx.metal.is_available() or not nax_detect.nax_available(), reason="needs an M5 GPU")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [4, 6, 10, 11, 12, 15, 16])
def test_a_rotated_group_keeps_every_bit(monkeypatch, rows, dtype):
    run = _group(rows, dtype)
    new = run()
    for builder in BUILDERS:
        builder.cache_clear()
    monkeypatch.setattr(rotated_rows, "serves", lambda rows: False)
    old = run()
    for a, b in zip(new, old):
        assert bool(mx.any(b != 0).item()) and bool(mx.all(mx.isfinite(b)).item())
        assert int((a.view(mx.uint16) != b.view(mx.uint16)).sum().item()) == 0
