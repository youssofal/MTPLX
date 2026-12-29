"""M1 and M2: a check of several rows reads the weights once and keeps the library's bits.

MLX reads ``MLX_METAL_GPU_ARCH`` once, when it creates its Metal device, so the
older GPUs are rehearsed in a child process that is told it runs on an M1 Max:
the library then picks its own generation-13 kernels, one product per row.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from mtplx.kernels import hc_read_older_gpus, one_read_rows, prefill_moe_tiles, prompt_rows, rotated_rows

ROOT = Path(__file__).resolve().parents[1]
metal = pytest.mark.skipif(not mx.metal.is_available(), reason="runs Metal kernels")

CHILD = r"""
import json
import mlx.core as mx
import mlx.nn as nn
from mtplx.kernels import one_read_rows as one
from mtplx.kernels import parallel_projections
from mtplx.kernels.expert_block import products
from mtplx.kernels.expert_block.geometry import Packing, Product, dense_product

library = mx.quantized_matmul
out = {"repeats": one.library_repeats_reads(), "installed": one.install() and one.install(), "bits": {}}
same = lambda a, b: bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())

def layer(k, n, bits, group, dtype, seed):
    mx.random.seed(seed)
    linear = nn.QuantizedLinear.from_linear(nn.Linear(k, n, bias=False), group_size=group, bits=bits)
    linear.scales, linear.biases = linear.scales.astype(dtype), linear.biases.astype(dtype)
    mx.eval(linear.parameters())  # a compiled call would work unevaluated weights out again, fused and rounded otherwise
    return linear

# Random rows, and sharp rows, which show another order of sums where random ones do not. The last shape is a Flash-Next
# router, whose one-row product took a form of its own on newer GPUs.
for dtype in (mx.float16, mx.bfloat16):
    for bits, group, k, n in ((8, 64, 2048, 768), (4, 64, 2048, 1024), (4, 32, 1024, 512), (8, 64, 1024, 33), (4, 64, 512, 20),
                              (8, 64, 768, 3072), (4, 64, 2816, 2048), (8, 32, 1280, 1024),
                              (6, 64, 4096, 1024), (6, 64, 12288, 64), (6, 32, 1024, 256)):  # the 9B: six bits
        linear = layer(k, n, bits, group, dtype, bits * n)
        pack = dict(scales=linear.scales, biases=linear.biases, transpose=True, group_size=group, bits=bits)
        for rows in (2, 3, 4, 5, 9, 13):
            if rows >= one._library_rows(k, n):
                continue  # one matrix product in the library itself
            sharp = products.sharp_rows((linear.weight, linear.scales, linear.biases), Product(k, n, Packing(group, bits)), dtype, rows, n)
            for kind, x in (("random", (mx.random.normal((rows, k)) * 3).astype(dtype)), ("sharp", sharp)):
                x = x[None]
                before = one.report()["products"]
                got, traced = linear(x), mx.compile(linear)(x)
                served = one.report()["products"] - before
                want = mx.concatenate([library(x[:, r : r + 1], linear.weight, **pack) for r in range(rows)], axis=1)
                stock = library(x, linear.weight, **pack)
                out["bits"][f"{dtype} b{bits}g{group} {k}x{n} rows {rows} {kind}"] = [
                    same(got, want), same(traced, want), same(stock, want), served == 2]

out["classes"] = sum(one.proven(bits, group, fast, dtype) for bits in (4, 8) for group in (32, 64, 128) for fast in (True, False)
                     for dtype in (mx.float16, mx.bfloat16)) + sum(one.proven(6, group, True, dtype) for group in (32, 64, 128) for dtype in (mx.float16, mx.bfloat16))

out["one_row_untouched"] = (lambda b: (layer(1024, 64, 4, 64, mx.float16, 1)(mx.ones((1, 1, 1024), mx.float16)), one.report()["products"] == b)[1])(one.report()["products"])

# A fused launch settles on the library's one-row form and streams its rows over one read.
out["fused"] = []
for bits, k in ((4, 2048), (6, 4096)):
    pair = (layer(k, 1024, bits, 64, mx.float16, 5), layer(k, 512, bits, 64, mx.float16, 6))
    shapes = tuple(dense_product(l, name) for l, name in zip(pair, "ab"))
    forms, why = parallel_projections.prove(pair, shapes, 4, "compiled", names=("a", "b"), kind="t")
    text = products.every_row(forms[0], shapes[0], "A", ("w", "s", "b"), "x", "y", "block", 4) if forms else why
    out["fused"] += [forms is not None and all(f != products.WIDE for f in forms), "mtplx_one_read::product_rows" in str(text)]
out["report"] = one.report()

# Rows of a walk: what an M1's registers hold. Its compiler moved 55 values of every step of a 4-bit BF16 walk of four rows through memory.
together = mx.fast.metal_kernel(name="rows_of_a_walk", input_names=["x"], output_names=["y"], header=one.HEADER, source="\n".join(
    f"y[{i}] = x[0] * mtplx_one_read::together<{t}, {bits}>();" for i, (t, bits) in enumerate((t, b) for t in ("bfloat", "half") for b in (4, 6, 8))))
out["together"] = together(inputs=[mx.ones((1,), mx.int32)], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(6,)], output_dtypes=[mx.int32])[0].tolist()

# The hyper-connection read with 16-bit mixers (off before M3 until now): three launches, every bit of the library's chain.
# ``install`` proves its widths itself; the calls below are inputs it has not seen.
from types import SimpleNamespace
from mtplx.kernels import hc_read_older_gpus as older, hc_verify_read as hc
from mtplx.models.qwen4_exp import GatedResidual

def residual(seed, dtype, width, rank, combine=True):
    module = GatedResidual(SimpleNamespace(hc_count=4, hidden_size=width, hc_lowrank=rank, rms_norm_eps=1e-6), use_combine=combine)
    keys = mx.random.split(mx.random.key(seed), 4)
    make = lambda shape, size, key: (size * mx.random.normal(shape, key=key)).astype(dtype)
    module.hc_norm.weight = (1 + make((4 * width,), 0.1, keys[0]).astype(mx.float32)).astype(dtype)
    module.input_mix_weight_down.weight = make((rank, 4 * width), 0.01, keys[1])
    module.input_mix_weight_up.weight = make((4 * width, rank), 0.06, keys[2])
    if combine:
        module.block_inject_weight.weight = make((4, 4 * width), 0.01, keys[3])
    mx.eval(module.parameters())
    return module

out["read"] = {}
reads = [(*shape, dtype) for shape in (("35B", 2048, 256), ("Flash-Next", 2560, 320)) for dtype in (mx.float16, mx.bfloat16)]
for name, width, rank, dtype in reads:
    hc.reset_for_tests()
    module = residual(1, dtype, width, rank)
    model = SimpleNamespace(layers=[SimpleNamespace(attn_hyper_connection=module)], hyper_connection_mixer=residual(2, dtype, width, rank, False))
    report = hc.install(model, rows=(2, 3, 4, 5, 6, 7, 8, 9, 13, 15))
    row = {"served": older.serves(4, width, rank) and report["installed"], "reason": report["disabled_reason"]}
    for rows in (2, 4, 7, 13):
        x = (mx.random.normal((1, rows, 4 * width)) * 3).astype(dtype)
        hc._PROBING[0] = True  # the library's chain
        stock = mx.compile(module)(x)[0]
        mx.eval(stock)
        hc._PROBING[0] = False
        mine = hc.read_rows(x[0], module.hc_norm.weight, module.input_mix_weight_down.weight, module.input_mix_weight_up.weight,
                            module.block_inject_weight.weight, None, None, hc=4, eps=1e-6, sigmoid=hc.sigmoid_table(dtype))[0]
        row[str(rows)] = same(mine.reshape(-1), stock.reshape(-1))
    out["read"][f"{name} {dtype}"] = row

# The same read where another order of adding shows in most values, not in two of 10,000: rows both products of the streams nearly
# cancel on (each stream by itself, so its norm does not matter), then up weights that nearly cancel on the mix.
import numpy as np

def cancel(rows, weights):
    x, w = (np.array(a.astype(mx.float32), dtype=np.float64) for a in (rows, weights))
    return mx.array(x - np.linalg.solve(w @ w.T, w @ x.T).T @ w, dtype=mx.float32)

def order_shows(x, w):  # the library's own product with the inner side turned round
    return int(mx.sum(mx.matmul(x, w.T).view(mx.uint16) != mx.matmul(x[:, ::-1], w[:, ::-1].T).view(mx.uint16)).item())

out["sharp_read"], rows = {}, 13
for name, width, rank, dtype in reads:
    module, draw = residual(3, dtype, width, rank), lambda size, *shape: size * mx.random.normal(shape)
    down, up, inject, norm = module.input_mix_weight_down, module.input_mix_weight_up, module.block_inject_weight, module.hc_norm
    norm.weight = mx.ones((4 * width,), dtype)
    down.weight, inject.weight = draw(0.64, rank, 4 * width).astype(dtype), draw(640 if dtype == mx.float16 else 40, 4, 4 * width).astype(dtype)
    one_each = mx.eye(rank)[(mx.arange(4 * width) + mx.arange(4 * width) // width) % rank]
    up.weight = ((1024 if dtype == mx.float16 else 64) * one_each).astype(dtype)
    both = mx.concatenate([down.weight, inject.weight])
    x = mx.concatenate([cancel(draw(3, rows, width), both[:, s * width : (s + 1) * width]) for s in range(4)], axis=1).astype(dtype)
    row = {"shows": [order_shows(norm(x), down.weight)]}
    for part in ("down", "up"):
        if part == "up":
            x, down.weight = draw(3, rows, 4 * width).astype(dtype), draw(0.05, rank, 4 * width).astype(dtype)
            mix = nn.silu(mx.matmul(norm(x), down.weight.T) / 4)
            up.weight = cancel(draw(125 if dtype == mx.float16 else 8, 4 * width, rank), mix).astype(dtype)
            row["shows"].append(order_shows(mix, up.weight))
        mx.eval(x, module.parameters())
        hc._PROBING[0] = True
        want = mx.compile(module)(x[None])
        mx.eval(want)
        hc._PROBING[0] = False
        got = hc.read_rows(x, norm.weight, down.weight, up.weight, inject.weight, None, None, hc=4, eps=1e-6, sigmoid=hc.sigmoid_table(dtype))
        row[part] = [same(got[0].reshape(-1), want[0].reshape(-1)), same(got[2].reshape(-1), want[2].reshape(-1))]
    out["sharp_read"][f"{name} {dtype}"] = row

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

# Packs with plain experts: from 3.0 to 3.2.1 the load check refused every check of 2 or more rows here, because the fused
# kernels add a router's and a shared expert's rows in the order of an M3, and an M1 runs those rows one by one. Optimized-Quality
# and Flash-Next then ran the slow chain. The load check still asks for every bit.
import sys
sys.path.insert(0, "tests")
from test_moe_grouped_verify import _synthetic_layer

lut.serves, out["plain_experts"] = (lambda rows: False), {}
[b.cache_clear() for b in builders]
flash = dict(hidden=2560, num_experts=128, top_k=10, inter=640, shared_inter=640)
half, bf16 = mx.float16, mx.bfloat16  # Flash-Next ships in BF16 only
for name, packing, shape, dtype in (("quality", moe.OPTIMIZED_QUALITY, {"num_experts": 128}, half), ("speed", moe.OPTIMIZED_SPEED, {"num_experts": 128}, half),
                                    ("flash next speed", moe.OPTIMIZED_SPEED, flash, half), ("flash next bare", moe.BARE_SPEED, flash, half),
                                    ("flash next speed, bf16", moe.OPTIMIZED_SPEED, flash, bf16), ("flash next bare, bf16", moe.BARE_SPEED, flash, bf16)):
    layer, widths = _synthetic_layer(packing, 3, dtype=dtype, **shape), (1, 2, 3, 4, 5, 8, 12, 16)
    moe._grouped_routed_glu_kernel.cache_clear()
    report = moe.install([layer], rows=widths)
    out["plain_experts"][name] = [[rows for rows in widths if not moe.serves(layer.mlp, rows, dtype)], str(report.get("partial_rows_declined") or report["declined"])[:300]]
    # Four rows of an expert at once do not fit an M1's registers in BF16: there every pair of a row and an expert runs alone.
    out.setdefault("grouped", {})[name] = moe._grouped_routed_glu_kernel.cache_info().currsize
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
    assert len(out["bits"]) == 244 and not wrong, wrong
    assert out["fused"] == [True] * 4 and not out["report"]["refused"] and out["classes"] == 30
    for name, row in out["read"].items():
        assert row.pop("served"), (name, row)
        row.pop("reason")
        assert len(row) == 4 and all(row.values()), (name, row)
    assert len(out["read"]) == 4
    for name, row in out["sharp_read"].items():
        assert min(row["shows"]) >= 5 and all(row["down"] + row["up"]), (name, row)
    assert len(out["sharp_read"]) == 4
    assert len(out["plain_experts"]) == 6 and not any(refused for refused, _why in out["plain_experts"].values()), out["plain_experts"]
    assert all((launches == 0) is name.endswith("bf16") for name, launches in out["grouped"].items()), out["grouped"]
    assert out["together"] == [2, 4, 4, 4, 4, 4]
    assert len(out["experts"]) == 8 and all(all(v) for v in out["experts"].values()), out["experts"]


def test_the_walks_of_a_check_run_in_a_loop():
    """An M1 or M2 keeps 12 KB of instructions: two copies of a walk of four rows took a real M2 Pro three times as long as one."""

    rows = one_read_rows.HEADER.split("inline void product_rows", 1)[1]
    assert "unroll(disable)\n    for (int r = 0;" in rows and "product_rows<" not in rows


def test_the_read_between_two_layers_can_load_ahead():
    """A question inside this loop makes a real M1 wait for memory 16 times in 8 steps, not 3, and it runs 160 times a check."""

    loop = hc_read_older_gpus._BLOCK.split("for (uint k = from;", 1)[1]
    assert "?" not in loop and "if" not in loop


M3_CHILD = r"""
import json, sys
import mlx.core as mx
sys.path.insert(0, "tests")
from test_moe_grouped_verify import _synthetic_layer
from mtplx.kernels import launch_cuts, moe_grouped_verify as moe

out, widths = {}, (4, 12, 13, 14, 15, 16)
for name, packing in (("quality", moe.OPTIMIZED_QUALITY), ("speed", moe.OPTIMIZED_SPEED)):
    layer = _synthetic_layer(packing, 3, dtype=mx.bfloat16, num_experts=128)
    block, report = layer.mlp, moe.install([layer], rows=widths)
    x = (mx.random.normal((1, 16, 2048), key=mx.random.key(8)) * 2).astype(mx.bfloat16)
    stock = lambda a: moe._run_in_context(launch_cuts.COMPILED, lambda a: moe._stock_block_forward(block, a), a)
    few = lambda at: mx.concatenate([stock(x[:, :at]), stock(x[:, at:])], axis=1)
    step = moe._run_in_context(launch_cuts.COMPILED, lambda a: moe.forward(block, a, context=launch_cuts.COMPILED), x)
    out[name] = {"refused": [rows for rows in widths if not moe.serves(block, rows, mx.bfloat16)], "why": str(report.get("partial_rows_declined"))[:200],
                 "the step keeps a row's bits": all(launch_cuts.bits_equal(step, few(at)) for at in (12, 8, 4)),
                 "the library keeps them": launch_cuts.bits_equal(stock(x), few(12))}
print("RESULT" + json.dumps(out))
"""


@metal
@pytest.mark.parametrize("arch", ["applegpu_g15s", "applegpu_g16s"])
def test_an_m3_or_m4_runs_the_expert_step_at_13_to_16_rows(arch):
    """From 13 rows on the library takes a product that rounds otherwise, so the load check refused our step for giving
    a row the bits it has with fewer rows beside it."""

    env = {k: v for k, v in os.environ.items() if not k.startswith("MTPLX_")}
    env.update(MLX_METAL_GPU_ARCH=arch, PYTHONPATH=str(ROOT))
    run = subprocess.run([sys.executable, "-c", M3_CHILD], env=env, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads(run.stdout.split("RESULT", 1)[1])
    for name, row in out.items():
        assert row["refused"] == [] and row["the step keeps a row's bits"], (name, row)
    assert not out["quality"]["the library keeps them"]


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

    def decide(self, name, shape, prove, *, race=None, idle=True):
        return (True, None) if shape[1] == 4 else (None, "slower")


def test_an_m1_or_m2_keeps_the_faster_expert_read(monkeypatch):
    from types import SimpleNamespace

    from mtplx.kernels import moe_grouped_verify as moe

    monkeypatch.setattr(rotated_rows, "_FASTER", {1: True})
    monkeypatch.setattr(rotated_rows.nax_detect, "nax_available", lambda: False)  # an M5 serves its groups without a race
    monkeypatch.setattr(moe, "packing_of", lambda block: SimpleNamespace(routed_h32=True))
    monkeypatch.setattr(moe, "geometry_of", lambda block: SimpleNamespace(hidden=64))
    monkeypatch.setattr(moe, "_stream_dtype_of", lambda block: mx.float16)
    monkeypatch.setattr(one_read_rows, "library_repeats_reads", lambda: False)
    with mx.stream(mx.cpu):
        rotated_rows.race([object()], (1, 2, 4), Clock())
        assert not any(rotated_rows.serves(rows) for rows in (1, 2, 4, 8))  # an M3 or M4 never asks
        monkeypatch.setattr(one_read_rows, "library_repeats_reads", lambda: True)
        rotated_rows.race([object()], (1, 2, 3, 4, 8), Clock())
    assert [rotated_rows.serves(rows) for rows in (1, 2, 3, 4, 8)] == [False, False, False, True, True]


@pytest.mark.parametrize("products", [one_read_rows, prompt_rows], ids=["a check", "a prompt"])
def test_a_refused_product_shows_in_health_and_in_every_request_row(monkeypatch, tmp_path, products):
    from mtplx.kernels import launch_cuts
    from mtplx.server import openai
    from tests.test_request_log_privacy import _logged_record, _state_with_log

    state, name = _state_with_log(tmp_path), products.CUT
    if name not in launch_cuts.CUTS:  # an M3 or newer lists nothing
        assert products.report() == {} and name not in openai._health_launch_cuts_payload()
        monkeypatch.setitem(launch_cuts.CUTS, name, ("A", "one read"))
    monkeypatch.setattr(launch_cuts, "_VERDICT", {})
    monkeypatch.setattr(launch_cuts, "_DECLINED", {})
    monkeypatch.setattr(products, "_PROVEN", {})
    monkeypatch.setattr(products, "_differs", lambda bits, *_: "sharp rows give other bits than the library" if bits == 8 else None)
    monkeypatch.setattr(prompt_rows, "_TIMED", {(4, 64, mx.float16): (2.0, 1.0)})
    asked = {
        one_read_rows: lambda bits: one_read_rows.serves(bits, 64, 2048, 768, mx.float16),
        prompt_rows: lambda bits: prompt_rows.serves(2048, 2048, 768, bits, 64, mx.float16),
    }[products]
    assert not asked(8) and asked(4)

    why = "8-bit g64 float16: sharp rows give other bits than the library"
    assert openai._health_launch_cuts_payload()[name]["declined"] == {why: 1}
    openai._record_request_metrics(state, {"request_id": name, "decline_counters": {"other": 2}})
    row = _logged_record(state)
    assert row[name]["refused"] == [why] and row[name]["proven"] == 1
    assert row["decline_counters"] == {"other": 2, f"{name}_refused": 1}


def test_the_owners_check_stops_where_both_ways_are_the_same_run(monkeypatch):
    monkeypatch.delenv("MLX_METAL_GPU_ARCH", raising=False)
    spec = importlib.util.spec_from_file_location("older_mac_check", ROOT / "scripts/older_mac_check.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    assert "M1 and M2" in check.not_here({"chip": "Apple M4 Max", "mtplx": "MTPLX 3.2.0"})
    assert "3.2 or newer" in check.not_here({"chip": "Apple M2", "mtplx": "MTPLX 3.1.0"})
    assert check.not_here({"chip": "Apple M1 Ultra", "mtplx": "MTPLX 3.2.0"}) is None
    monkeypatch.setenv("MLX_METAL_GPU_ARCH", "applegpu_g13s")
    assert check.not_here({"chip": "Apple M5 Max", "mtplx": "MTPLX 3.2.0"}) is None

    said = f"""[mtplx] launch cut one_read_rows off, stock path serves: 8-bit g64 float16: no library at {Path.home()}/x
[one-read-rows] refused, so a check reads these weights once per row: 8-bit g64 float16: other bits
[mtplx] hyper-connection verify read off: MTPLX_OLDER_GPU_KERNELS=0; the stock chain serves
"""
    lines = check.kernels(said)
    assert len(lines) == 3 and str(Path.home()) not in "".join(lines)
    assert any("KERNELS=0" in line for line in lines) and any("other bits" in line for line in lines)


def test_every_launch_fits_a_real_m1():
    """64 threads a group; Apple's offline compiler allows 448 or more for every form on M1 and M2 (19 receipts)."""

    assert one_read_rows._THREADS == 64
    assert one_read_rows.lanes(4, 2048, 8192) == 16 and one_read_rows.lanes(8, 4096, 2048) == 8
    assert one_read_rows.lanes(4, 2048, 1) == 8 and one_read_rows.lanes(4, 128, 64) == 0 and one_read_rows.lanes(5, 2048, 8) == 0
    assert one_read_rows.lanes(6, 4096, 12288) == 8 and one_read_rows.lanes(6, 4096, 1) == 0


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs Apple's Metal compiler")
@pytest.mark.parametrize("std", ["metal3.1", "metal3.2"], ids=["macos14", "macos15"])
def test_an_older_macos_can_build_the_check_that_reads_once(std):
    k, n, pack = 4096, 12288, ("w", "s", "b")
    source = prefill_moe_tiles._mlx_preamble_text() + one_read_rows.HEADER
    for i, (real, bits) in enumerate((real, bits) for real in ("half", "bfloat") for bits in one_read_rows._BITS):
        source += f"""
[[kernel]] void form{i}(
    const device {real}* x [[buffer(0)]], const device uint* w [[buffer(1)]], const device {real}* s [[buffer(2)]],
    const device {real}* b [[buffer(3)]], device {real}* y [[buffer(4)]], uint3 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
    using T = {real};
    {one_read_rows.walk(bits, 64, k, n, one_read_rows.lanes(bits, k, n), pack, "x", "y", "at.x", 6)}
}}"""
    build = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-w", "-x", "metal", "-c", "-", "-o", "/dev/null"],
        input=source.encode(), capture_output=True, check=False,
    )
    assert build.returncode == 0, build.stderr.decode()[:2000]
