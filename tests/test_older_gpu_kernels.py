"""M1 and M2: a check of several rows reads the weights once and keeps the library's bits.

MLX reads ``MLX_METAL_GPU_ARCH`` once, when it creates its Metal device, so the
older GPUs are rehearsed in a child process that is told it runs on an M1 Max:
the library then picks its own generation-13 kernels, one product per row.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from mtplx.kernels import one_read_rows, rotated_rows

ROOT = Path(__file__).resolve().parents[1]
metal = pytest.mark.skipif(not mx.metal.is_available(), reason="runs Metal kernels")

CHILD = r"""
import json
import mlx.core as mx
import mlx.nn as nn
from mtplx.kernels import one_read_rows as one
from mtplx.kernels import parallel_projections
from mtplx.kernels.expert_block import products
from mtplx.kernels.expert_block.geometry import dense_product

library = mx.quantized_matmul
out = {"repeats": one.library_repeats_reads(), "installed": one.install() and one.install(), "bits": {}}
same = lambda a, b: bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())

def layer(k, n, bits, group, dtype, seed):
    mx.random.seed(seed)
    linear = nn.QuantizedLinear.from_linear(nn.Linear(k, n, bias=False), group_size=group, bits=bits)
    linear.scales, linear.biases = linear.scales.astype(dtype), linear.biases.astype(dtype)
    mx.eval(linear.parameters())  # a compiled call would work unevaluated weights out again, fused and rounded otherwise
    return linear

for dtype in (mx.float16, mx.bfloat16):
    for bits, group, k, n in ((8, 64, 2048, 768), (4, 64, 2048, 1024), (4, 32, 1024, 512), (8, 64, 1024, 33), (4, 64, 512, 20)):
        linear = layer(k, n, bits, group, dtype, bits * n)
        pack = dict(scales=linear.scales, biases=linear.biases, transpose=True, group_size=group, bits=bits)
        for rows in (2, 3, 4, 5):
            x = (mx.random.normal((1, rows, k)) * 3).astype(dtype)
            before = one.report()["products"]
            got, traced = linear(x), mx.compile(linear)(x)
            served = one.report()["products"] - before
            want = mx.concatenate([library(x[:, r : r + 1], linear.weight, **pack) for r in range(rows)], axis=1)
            stock = library(x, linear.weight, **pack)
            out["bits"][f"{dtype} b{bits}g{group} {k}x{n} rows {rows}"] = [
                same(got, want), same(traced, want), same(stock, want), served == 2]

out["one_row_untouched"] = (lambda b: (layer(1024, 64, 4, 64, mx.float16, 1)(mx.ones((1, 1, 1024), mx.float16)), one.report()["products"] == b)[1])(one.report()["products"])

# A fused launch settles on the library's one-row form and streams its rows over one read.
pair = (layer(2048, 1024, 4, 64, mx.float16, 5), layer(2048, 512, 4, 64, mx.float16, 6))
shapes = tuple(dense_product(l, name) for l, name in zip(pair, "ab"))
forms, why = parallel_projections.prove(pair, shapes, 4, "compiled", names=("a", "b"), kind="t")
text = products.every_row(forms[0], shapes[0], "A", ("w", "s", "b"), "x", "y", "block", 4) if forms else why
out["fused"] = [forms is not None and all(f != products.WIDE for f in forms), "mtplx_one_read::product" in str(text)]
out["report"] = one.report()

# The hyper-connection read with 16-bit mixers (off before M3 until now): three launches, within half a 16-bit step of the
# library's chain, and no farther than that chain from the same read in 32-bit.
from types import SimpleNamespace
from mtplx.kernels import hc_verify_read as hc
from mtplx.models.qwen4_exp import GatedResidual

def residual(seed, dtype, combine=True, cast=None):
    module = GatedResidual(SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6), use_combine=combine)
    keys = mx.random.split(mx.random.key(seed), 4)
    make = lambda shape, size, key: (size * mx.random.normal(shape, key=key)).astype(dtype).astype(cast or dtype)
    module.hc_norm.weight = (1 + make((8192,), 0.1, keys[0]).astype(mx.float32)).astype(dtype).astype(cast or dtype)
    module.input_mix_weight_down.weight = make((256, 8192), 0.01, keys[1])
    module.input_mix_weight_up.weight = make((8192, 256), 0.06, keys[2])
    if combine:
        module.block_inject_weight.weight = make((4, 8192), 0.01, keys[3])
    mx.eval(module.parameters())
    return module

out["read"] = {}
for dtype in (mx.float16, mx.bfloat16):
    hc.reset_for_tests()
    model = SimpleNamespace(layers=[SimpleNamespace(attn_hyper_connection=residual(1, dtype))], hyper_connection_mixer=residual(2, dtype, False))
    report = hc.install(model, rows=(2, 3, 4, 5, 6, 7, 8))
    row = {"installed": report["installed"], "reason": report["disabled_reason"]}
    module, exact = residual(1, dtype), residual(1, dtype, cast=mx.float32)
    for rows in (2, 4, 7):
        x = (mx.random.normal((1, rows, 8192)) * 3).astype(dtype)
        hc._PROBING[0] = True  # the library's chain
        stock, truth = mx.compile(module)(x)[0], exact(x.astype(mx.float32))[0]
        mx.eval(stock, truth)
        hc._PROBING[0] = False
        mine = hc.read_rows(x[0], module.hc_norm.weight, module.input_mix_weight_down.weight, module.input_mix_weight_up.weight,
                            module.block_inject_weight.weight, None, None, hc=4, eps=1e-6, sigmoid=hc.sigmoid_table(dtype))[0]
        far = lambda got: mx.sqrt(mx.mean(mx.square(got.astype(mx.float32).reshape(-1) - truth.reshape(-1)))).item()
        row[str(rows)] = [far(mine), far(stock)]
    out["read"][str(dtype)] = row
out["ultra"] = hc.device_route("applegpu_g13d")[0]

# Experts stored as 16-level codes: rotating each row once gives the bits of rotating it inside every read.
from mtplx.kernels import rotated_rows as lut
from mtplx.kernels import moe_grouped_verify as moe

def expert_layer(dtype, rows, experts=128):
    keys = iter(mx.random.split(mx.random.key(rows), 24))
    codes = lambda *shape: mx.random.randint(0, 2**32 - 1, shape, dtype=mx.uint32, key=next(keys))
    size = lambda scale, *shape: (scale * mx.random.uniform(0.5, 1.5, shape, key=next(keys))).astype(dtype)
    rows_of = lambda scale, *shape: (scale * mx.random.normal(shape, key=next(keys))).astype(dtype)
    signs = lambda n: (2 * mx.random.randint(0, 2, (n,), key=next(keys)) - 1).astype(mx.int8)
    inputs = (codes(experts, 1024, 256), size(0.02, experts, 1024, 64), None)
    outputs = (codes(experts, 2048, 64), size(0.02, experts, 2048, 16), None)
    shared = (codes(1024, 512), size(1e-4, 1024, 32), size(-0.01, 1024, 32))
    shared_out = (codes(2048, 128), size(1e-4, 2048, 8), size(-0.01, 2048, 8))
    x, logits, shared_logits = rows_of(3, rows, 2048), rows_of(2, rows, experts), rows_of(1, rows)
    hyper, inject, in_signs, out_signs = rows_of(1, rows, 8192), rows_of(1, rows, 4), signs(2048), signs(512)
    silu, gate = moe.silu_table(dtype), moe.gate_table(dtype)
    form = dict(routed_mode="lut4_lm", routed_h32=True, use_one_expert_view=False)

    def run():
        if rows <= 3:
            h, ids, scores, shared_h, factor = moe.folded_route_glu_shared(
                x, logits, inputs, shared_logits, shared, silu, gate, top_k=8, routed_signs=in_signs, **form)
        else:
            ids, scores, factor, groups = moe.route_tail_grouped(logits, shared_logits, gate, top_k=8, norm_topk_prob=True)
            h, shared_h = moe.grouped_routed_glu_shared(x, inputs, groups, shared, top_k=8, routed_signs=in_signs, silu_tbl=silu, **form)
        done = moe.fused_routed_down_shared(h, outputs, ids, scores, shared_h, shared_out, factor, hyper, inject, routed_signs=out_signs, **form)
        mx.eval(h, done)
        return h, done
    return run

out["experts"], builders = {}, (moe._grouped_routed_glu_kernel, moe._folded_route_glu_shared_kernel, moe._fused_routed_down_shared_kernel)
for dtype in (mx.float16, mx.bfloat16):
    for rows in (1, 3, 4, 5):
        run, got = expert_layer(dtype, rows), []
        for on in (True, False):
            lut.serves = (lambda rows: True) if on else (lambda rows: False)
            [b.cache_clear() for b in builders]
            got.append(run())
        out["experts"][f"{dtype} rows {rows}"] = [same(a, b) and bool(mx.all(mx.isfinite(b)).item()) and bool(mx.any(b != 0).item()) for a, b in zip(*got)]

# Packs with plain experts: from 3.0 to 3.2.1 the load check refused every check of 2 or more rows here, because the library
# sums rows one at a time before M3 and the kernel does not. Optimized-Quality and Flash-Next then ran the slow chain.
import sys
sys.path.insert(0, "tests")
from test_moe_grouped_verify import _synthetic_layer

lut.serves, out["plain_experts"] = (lambda rows: False), {}
[b.cache_clear() for b in builders]
flash = dict(hidden=2560, num_experts=128, top_k=10, inter=640, shared_inter=640)
for name, packing, shape in (("quality", moe.OPTIMIZED_QUALITY, {"num_experts": 128}), ("speed", moe.OPTIMIZED_SPEED, {"num_experts": 128}),
                             ("flash next speed", moe.OPTIMIZED_SPEED, flash), ("flash next bare", moe.BARE_SPEED, flash)):
    layer, widths = _synthetic_layer(packing, 3, dtype=mx.float16, **shape), (1, 2, 3, 4, 5, 8)
    report = moe.install([layer], rows=widths)
    out["plain_experts"][name] = [[rows for rows in widths if not moe.serves(layer.mlp, rows, mx.float16)], str(report.get("partial_rows_declined") or report["declined"])[:300]]
print("RESULT" + json.dumps(out))
"""


@metal
def test_m1_checks_read_the_weights_once_with_the_library_bits():
    env = {k: v for k, v in os.environ.items() if not k.startswith("MTPLX_")}
    env.update(MLX_METAL_GPU_ARCH="applegpu_g13s", MTPLX_FORCE_GPU_FAMILY_FALLBACK="1", PYTHONPATH=str(ROOT))
    run = subprocess.run([sys.executable, "-c", CHILD], env=env, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads(run.stdout.split("RESULT", 1)[1])
    assert out["repeats"] and out["installed"] and out["one_row_untouched"]
    wrong = {name: checks for name, checks in out["bits"].items() if not all(checks)}
    assert len(out["bits"]) == 40 and not wrong
    assert all(out["fused"]) and not out["report"]["refused"]
    for dtype, row in out["read"].items():
        assert row.pop("installed"), (dtype, row)
        row.pop("reason")
        assert all(mine <= 1.02 * stock for mine, stock in row.values()), (dtype, row)
    assert len(out["read"]) == 2 and out["ultra"] is False
    assert len(out["plain_experts"]) == 4 and not any(refused for refused, _why in out["plain_experts"].values()), out["plain_experts"]
    assert len(out["experts"]) == 8 and all(all(v) for v in out["experts"].values()), out["experts"]


@pytest.mark.parametrize("arch, repeats", [("applegpu_g13g", True), ("applegpu_g14d", True), ("applegpu_g15s", False),
                                           ("applegpu_g16s", False), ("applegpu_g17s", False), (None, False)])
def test_only_m1_and_m2_are_touched(monkeypatch, arch, repeats):
    monkeypatch.setattr(one_read_rows.nax_detect, "gpu_architecture", lambda: arch)
    one_read_rows.library_repeats_reads.cache_clear()
    try:
        library = mx.quantized_matmul
        assert one_read_rows.library_repeats_reads() is repeats
        if not repeats:
            assert one_read_rows.install() is False and mx.quantized_matmul is library
    finally:
        one_read_rows.library_repeats_reads.cache_clear()


class Clock:
    """A proof cache that has timed every form: only grouped experts are faster rotated."""

    def decide(self, name, shape, prove, *, race=None):
        return (True, None) if shape[1] == 4 else (None, "slower")


def test_an_m1_or_m2_keeps_the_faster_expert_read(monkeypatch):
    from types import SimpleNamespace

    from mtplx.kernels import moe_grouped_verify as moe

    monkeypatch.setattr(rotated_rows, "_FASTER", {1: True})
    monkeypatch.setattr(moe, "packing_of", lambda block: SimpleNamespace(routed_h32=True))
    monkeypatch.setattr(moe, "geometry_of", lambda block: SimpleNamespace(hidden=64))
    monkeypatch.setattr(moe, "_stream_dtype_of", lambda block: mx.float16)
    monkeypatch.setattr(one_read_rows, "library_repeats_reads", lambda: False)
    with mx.stream(mx.cpu):
        rotated_rows.race([object()], (1, 2, 4), Clock())
        assert not any(rotated_rows.serves(rows) for rows in (1, 2, 4, 8))  # an M3 or newer never asks
        monkeypatch.setattr(one_read_rows, "library_repeats_reads", lambda: True)
        rotated_rows.race([object()], (1, 2, 3, 4, 8), Clock())
    assert [rotated_rows.serves(rows) for rows in (1, 2, 3, 4, 8)] == [False, False, False, True, True]


def test_every_launch_fits_a_real_m1():
    """64 threads a group; Apple's offline compiler allows 448 or more for every form on M1 and M2 (19 receipts)."""

    assert one_read_rows._THREADS == 64
    assert one_read_rows.lanes(4, 2048, 8192) == 16 and one_read_rows.lanes(8, 4096, 2048) == 8
    assert one_read_rows.lanes(4, 2048, 1) == 8 and one_read_rows.lanes(4, 128, 64) == 0 and one_read_rows.lanes(6, 2048, 8) == 0
