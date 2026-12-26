"""A check of a fixed number of rows in which only some count (``live_rows``).

The rows that count keep every bit they have when all rows count, whatever the others hold. The others read no
experts and stay finite, because one bad score in any row sends a whole round to the slow path.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mgv
from test_moe_grouped_verify import _run_compiled, _sharp_matrix, _synthetic_layer

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels require GPU")


def _inputs(rows: int, dtype, seed: int = 41):
    keys = mx.random.split(mx.random.key(seed + rows), 3)
    x = _sharp_matrix(keys[0], rows, 2048, dtype=dtype).reshape(1, rows, 2048)
    hyper = mx.random.normal((1, rows, 4 * 2048), key=keys[1]).astype(dtype)
    inject = mx.random.normal((1, rows, 4), key=keys[2]).astype(dtype)
    mx.eval(x, hyper, inject)
    return x, hyper, inject


@gpu
@pytest.mark.parametrize("pack", ["BARE_SPEED", "OPTIMIZED_SPEED", "OPTIMIZED_QUALITY"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_rows_that_count_keep_their_bits(pack, dtype):
    layer = _synthetic_layer(getattr(mgv, pack), seed=90, dtype=dtype)
    step = mx.compile(lambda a, b, c, live: mgv.forward(layer.mlp, a, b, c, context=launch_cuts.COMPILED, live_rows=live))
    for rows in (4, 6, 8):
        x, hyper, inject = _inputs(rows, dtype)
        whole = _run_compiled(lambda a, b, c: mgv.forward(layer.mlp, a, b, c, context=launch_cuts.COMPILED), x, hyper, inject)
        for flags in ([1] * rows, *([1] * n + [0] * (rows - n) for n in range(1, rows)), [r % 2 for r in range(rows)]):
            got = step(x, hyper, inject, mx.array(flags, dtype=mx.int32))
            mx.eval(got)
            on = mx.array([r for r in range(rows) if flags[r]])
            assert launch_cuts.bits_equal(whole[:, on], got[:, on]), (pack, rows, flags)
            assert bool(mx.all(mx.isfinite(got.astype(mx.float32)))), (pack, rows, flags)


@gpu
def test_a_row_that_does_not_count_changes_nothing_and_reads_no_experts():
    layer = _synthetic_layer(mgv.OPTIMIZED_QUALITY, seed=91)
    rows, live = 8, 3
    logits = mx.random.normal((rows, 256), key=mx.random.key(5)).astype(mx.bfloat16)
    flags = mx.array([1] * live + [0] * (rows - live), dtype=mx.int32)
    ids, _, _, groups = mgv.route_tail_grouped(logits, None, None, top_k=8, live_rows=flags)
    mx.eval(ids, *groups[:4])
    wanted = sorted({int(e) for row in ids.tolist()[:live] for e in row})
    count = int(groups.num_unique.item())
    starts = groups.pair_offsets.tolist()
    assert groups.unique_experts.tolist()[:count] == wanted
    assert starts[count] == live * 8  # the last expert's pairs end with the rows that count
    assert sorted(groups.pair_indices.tolist()[: live * 8]) == list(range(live * 8))
    # The same live rows beside other dead ones give the same bits.
    x, hyper, inject = _inputs(rows, mx.bfloat16)
    other = mx.concatenate([x[:, :live], 3 * x[:, live:] + 1], axis=1)
    run = lambda a: _run_compiled(lambda p, q, r, s: mgv.forward(layer.mlp, p, q, r, context=launch_cuts.COMPILED, live_rows=s), a, hyper, inject, flags)
    assert launch_cuts.bits_equal(run(x)[:, :live], run(other)[:, :live])


def test_which_checks_can_be_told():
    assert [r for r in range(1, 17) if mgv.serves_live_rows(r, 256, 8)] == [4, 5, 6, 7, 8]
    assert not mgv.serves_live_rows(8, 512, 10)  # Flash-Next: its routing has another form


def test_the_plain_kernels_keep_their_text():
    plain = mgv._route_tail_grouped_sources(8, 256, 8, True, True, mx.bfloat16, 1024)
    live = mgv._route_tail_grouped_sources(8, 256, 8, True, True, mx.bfloat16, 1024, live=True)
    assert "live_rows" not in plain[1] and "live_rows" not in plain[3] and live[3][-1] == "live_rows"
    assert live[5] != plain[5]
