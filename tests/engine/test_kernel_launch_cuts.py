"""Launch cuts: each cut's bits, its row behaviour, its switch, and the M1 to M4 path.

Every cut registered with ``mtplx.kernels.launch_cuts`` is class A unless it
says otherwise: the graph with the cut must produce the bits of the graph
without it.  The cuts' own probes compare against the stock chain at every
row count a verify window or a copy window uses; the tests here run those
probes, add the properties a probe does not state (prefix and slot
consistency, the switch, image positions) and repeat the probes on the GPU
path an M1 to M4 takes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import mlx.core as mx
import pytest

from mtplx.kernels import (
    gdn_conv_norm,
    launch_cuts,
    moe_shared,
    qsa_epilogue,
    qsa_indexer_prepare,
    qsa_pooled_row,
    qwen4_m4_rope,
    topk_select,
)
from mtplx.kernels import qwen4_m4_route as route_kernel

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

ROWS = (1, 2, 3, 4, 5, 6, 7, 8)
WINDOW_ROWS = (9, 13, 17, 25)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()


def _bits(a, b) -> bool:
    return launch_cuts.bits_equal(a, b)


# ------------------------------------------------------------------ the switch


def test_switch_default_is_every_class_a_cut_and_zero_is_none(monkeypatch):
    names = [name for name, (klass, _what) in launch_cuts.CUTS.items() if klass == "A"]
    assert {
        "gdn_qkv_view",
        "qsa_epilogue",
        "qsa_q_heads",
        "qsa_idx_f32",
        "moe_shared",
        "qsa_pooled_inplace",
    } <= set(names)
    for name in names:
        assert launch_cuts.requested(name)
    monkeypatch.setenv(launch_cuts.ENV, "0")
    for name in launch_cuts.CUTS:
        assert not launch_cuts.requested(name)
        assert not launch_cuts.serves(name)
    monkeypatch.setenv(launch_cuts.ENV, "a,-qsa_epilogue")
    assert launch_cuts.requested("gdn_qkv_view")
    assert not launch_cuts.requested("qsa_epilogue")


def test_class_c_cuts_are_off_unless_named(monkeypatch):
    for name, (klass, _what) in launch_cuts.CUTS.items():
        if klass == "C":
            assert not launch_cuts.requested(name)
            monkeypatch.setenv(launch_cuts.ENV, f"a,{name}")
            assert launch_cuts.requested(name)
            monkeypatch.delenv(launch_cuts.ENV)


def test_every_requested_cut_is_proven_on_this_gpu():
    report = launch_cuts.prove_all()
    for name, entry in report.items():
        if entry["requested"]:
            assert entry["proven"] is True, (name, entry["off_reason"])


def test_a_failed_probe_leaves_the_stock_path(monkeypatch):
    launch_cuts.register("test_only_cut", "A", "never proven", lambda: "made to fail")
    try:
        assert launch_cuts.requested("test_only_cut")
        assert not launch_cuts.serves("test_only_cut")
        assert launch_cuts.report()["test_only_cut"]["off_reason"] == "made to fail"
    finally:
        launch_cuts.CUTS.pop("test_only_cut", None)


# ------------------------------------------------- GDN conv-norm reads in place


def _gdn_inputs(rows: int, dtype, seed: int = 3):
    keys = mx.random.split(mx.random.key(seed), 3)
    wide = (mx.random.normal((rows, 16480), key=keys[0]) * 1.7).astype(dtype)
    state = mx.random.normal((3, 10240), key=keys[1]).astype(dtype)
    cw = (mx.random.normal((10240, 4), key=keys[2]) * 0.5).astype(dtype)
    return wide, state, cw


@pytest.mark.parametrize("rows", (2, 3, 4, 5, 6))
@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
def test_gdn_rows_view_equals_the_stock_rows_kernel(rows, dtype):
    if not gdn_conv_norm.device_supports_gdn_conv_norm_rows():
        pytest.skip("the rows kernel is off on this GPU")
    wide, state, cw = _gdn_inputs(rows, dtype)
    stock = gdn_conv_norm.fused_gdn_conv_norm_rows(wide[:, :10240], state, cw)
    view = gdn_conv_norm.fused_gdn_conv_norm_rows_view(wide[:, :10240], state, cw)
    mx.eval(*stock, *view)
    for a, b in zip(stock, view):
        assert _bits(a, b)


def test_gdn_rows_view_prefix_rows_do_not_depend_on_later_rows():
    if not gdn_conv_norm.device_supports_gdn_conv_norm_rows():
        pytest.skip("the rows kernel is off on this GPU")
    wide, state, cw = _gdn_inputs(6, mx.bfloat16, seed=9)
    full = gdn_conv_norm.fused_gdn_conv_norm_rows_view(wide[:, :10240], state, cw)
    for rows in (2, 3, 4, 5):
        part = gdn_conv_norm.fused_gdn_conv_norm_rows_view(wide[:rows, :10240], state, cw)
        mx.eval(*full, *part)
        for a, b in zip(full[:3], part[:3]):  # q, k, v rows
            assert _bits(mx.contiguous(a[:rows]), b)


# -------------------------------------------------------- head-major rope query


@pytest.mark.parametrize("rows", ROWS + WINDOW_ROWS)
@pytest.mark.parametrize("start", (0, 4096, 131_071))
def test_head_major_query_is_the_row_major_one_transposed(rows, start):
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    keys = mx.random.split(mx.random.key(rows * 17 + start % 5), 2)
    q = mx.random.normal((1, rows, 24, 256), key=keys[0]).astype(mx.bfloat16)
    k = mx.random.normal((1, rows, 2, 256), key=keys[1]).astype(mx.bfloat16)
    position = mx.array([start], dtype=mx.int32)
    want_q, want_k = qwen4_m4_rope.rope_qk(q, k, inv_freq, pos_start=position)
    got_q, got_k = qwen4_m4_rope.rope_qk(q, k, inv_freq, pos_start=position, head_major=True)
    mx.eval(want_q, want_k, got_q, got_k)
    assert tuple(got_q.shape) == (1, 24, rows, 256)
    assert _bits(mx.contiguous(want_q.transpose(0, 2, 1, 3)), got_q)
    assert _bits(want_k, got_k)


def test_head_major_query_rows_do_not_depend_on_the_row_count():
    # A row's rotation depends on its position only: row r of an 8-row call at
    # origin p equals the single row of a 1-row call at origin p + r.  That is
    # the image-turn property too: an image delta is a shifted origin.
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    keys = mx.random.split(mx.random.key(5), 2)
    q = mx.random.normal((1, 8, 24, 256), key=keys[0]).astype(mx.bfloat16)
    k = mx.random.normal((1, 8, 2, 256), key=keys[1]).astype(mx.bfloat16)
    origin = 70_000
    full_q, _ = qwen4_m4_rope.rope_qk(
        q, k, inv_freq, pos_start=mx.array([origin], dtype=mx.int32), head_major=True
    )
    for row in (0, 3, 7):
        one_q, _ = qwen4_m4_rope.rope_qk(
            q[:, row : row + 1],
            k[:, row : row + 1],
            inv_freq,
            pos_start=mx.array([origin + row], dtype=mx.int32),
            head_major=True,
        )
        mx.eval(full_q, one_q)
        assert _bits(mx.contiguous(full_q[:, :, row : row + 1]), one_q)


# ------------------------------------------------------------ attention epilogue


def _epilogue_case(rows: int, plan: tuple[int, ...], dtype, seed: int = 1):
    keys = mx.random.split(mx.random.key(seed + 1009 * rows + len(plan)), len(plan) + 1)
    chunks = [
        (mx.random.normal((1, heads, rows, 256), key=keys[i]) * 2.0).astype(dtype)
        for i, heads in enumerate(plan)
    ]
    wide = (mx.random.normal((1, rows, 24, 512), key=keys[-1]) * 4.0).astype(dtype)
    return chunks, wide[..., 256:]


@pytest.mark.parametrize("rows", ROWS + WINDOW_ROWS)
@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
def test_epilogue_equals_the_compiled_stock_chain_for_every_chunk_plan(rows, dtype):
    for plan in qsa_epilogue._plans(rows, 24, 2):
        chunks, gate = _epilogue_case(rows, plan, dtype)
        assert qsa_epilogue.serves(chunks, gate) is None
        want = mx.compile(qsa_epilogue.stock_chain)(chunks, gate)
        got = qsa_epilogue.gated_output(chunks, gate)
        mx.eval(want, got)
        assert _bits(want, got), (rows, plan, dtype)


def test_epilogue_gate_table_matches_the_live_lowering_at_every_input():
    for dtype in (mx.bfloat16, mx.float16):
        n = 1 << 16
        values = mx.view(mx.arange(n, dtype=mx.uint32).astype(mx.uint16), dtype)
        ones = mx.ones((n,), dtype=dtype)
        want = mx.compile(qsa_epilogue._stock_gate)(ones, values)
        table = qsa_epilogue.gate_table(dtype)
        finite = mx.abs(values.astype(mx.float32)) < float("inf")
        same = mx.view(want, mx.uint16) == mx.view(table, mx.uint16)
        assert bool(mx.all(mx.logical_or(mx.logical_not(finite), same)).item())


def test_epilogue_rows_do_not_depend_on_the_row_count_or_the_slot():
    plan8 = qsa_epilogue._plans(8, 24, 2)[-1]
    chunks, gate = _epilogue_case(8, (24,), mx.bfloat16, seed=7)
    full = qsa_epilogue.gated_output(chunks, gate)
    for row in (0, 5, 7):
        one = qsa_epilogue.gated_output(
            [mx.contiguous(chunks[0][:, :, row : row + 1])], gate[:, row : row + 1]
        )
        mx.eval(full, one)
        assert _bits(mx.contiguous(full[:, row : row + 1]), one)
    # The same heads split into chunks give the same output.
    split = []
    start = 0
    for heads in plan8:
        split.append(mx.contiguous(chunks[0][:, start : start + heads]))
        start += heads
    again = qsa_epilogue.gated_output(split, gate)
    mx.eval(again)
    assert _bits(full, again)


def test_epilogue_declines_what_it_was_not_proven_for():
    chunks, gate = _epilogue_case(4, (24,), mx.bfloat16)
    assert qsa_epilogue.serves(chunks, gate.astype(mx.float32)) == "dtype"
    assert qsa_epilogue.serves([chunks[0][:, :12]], gate) == "heads"


# ------------------------------------------------- indexer queries as float32


@pytest.mark.parametrize("rows", ROWS + WINDOW_ROWS)
@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
@pytest.mark.parametrize("start", (0, 70_001))
def test_float32_indexer_queries_are_the_cast_of_the_stored_ones(rows, dtype, start):
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    keys = mx.random.split(mx.random.key(31 * rows + start % 3), 2)
    weight = (1.0 + 0.1 * mx.random.normal((128,), key=keys[0])).astype(dtype)
    wide = (mx.random.normal((1, rows, 4 * 128 + 128), key=keys[1]) * 3.0).astype(dtype)
    raw = wide[..., : 4 * 128].reshape(1, rows, 4, 128)
    common = dict(pos_start=mx.array([start], dtype=mx.int32), eps=1e-6, attention_scaling=1.0)
    want = qsa_indexer_prepare.qsa_indexer_prepare_queries_metal(raw, weight, inv_freq, **common)
    got = qsa_indexer_prepare.qsa_indexer_prepare_queries_metal(
        raw, weight, inv_freq, float32_out=True, **common
    )
    mx.eval(want, got)
    assert got.dtype == mx.float32
    assert _bits(want.astype(mx.float32), got)


# ------------------------------------------- pooled-key row written in place


def _buffer_address(array) -> int:
    import numpy as np

    return int(np.asarray(array.view(mx.uint16), copy=False).__array_interface__["data"][0])


def _pooled_update(always: bool, block: int = 37):
    """One bank update the way the model spells it; (in place?, the new bank)."""

    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    keys = mx.random.split(mx.random.key(53), 3)
    raw = mx.random.normal((1, 8192, 128), key=keys[0]).astype(mx.bfloat16)
    bank = mx.random.normal((1, 2048, 128), key=keys[1]).astype(mx.bfloat16)
    gamma = (1.0 + 0.1 * mx.random.normal((128,), key=keys[2])).astype(mx.bfloat16)
    mx.eval(raw, bank, gamma, inv_freq)
    mx.synchronize()
    before = _buffer_address(bank)
    row = qsa_pooled_row.pooled_row(
        raw, bank, block, block + 1, None, gamma, inv_freq, ratio=4, eps=1e-6, spelling=(0, 0), always=always
    )
    out = mx.slice_update(bank, row, mx.array(block, dtype=mx.int32), axes=(1,))
    del bank
    mx.eval(out)
    return before == _buffer_address(out), out


def test_a_completing_pooled_row_is_written_into_the_bank_in_place():
    in_place, new_bank = _pooled_update(always=True)
    copied_in_place, old_form = _pooled_update(always=False)
    assert in_place, "the bank was copied although the row did not read it"
    # The selecting form reads the bank's own row, so MLX copies the bank: this
    # is the copy the cut removes.  If MLX ever writes it in place too, the cut
    # has nothing left to do and this line says so.
    assert not copied_in_place
    assert _bits(new_bank, old_form)


@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
@pytest.mark.parametrize("block,delta", ((0, 0), (5, -12), (2047, 0), (2050, 3)))
def test_completing_pooled_row_equals_the_selecting_one(dtype, block, delta):
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    keys = mx.random.split(mx.random.key(59 + block), 3)
    raw = mx.random.normal((1, 8192, 128), key=keys[0]).astype(dtype)
    bank = mx.random.normal((1, 2048, 128), key=keys[1]).astype(dtype)
    gamma = (1.0 + 0.1 * mx.random.normal((128,), key=keys[2])).astype(dtype)
    for spelling in ((0, 0), (0, 1), (0, 2), (1, 0)):
        common = dict(ratio=4, eps=1e-6, spelling=spelling)
        want = qsa_pooled_row.pooled_row(raw, bank, block, block + 1, delta, gamma, inv_freq, **common)
        got = qsa_pooled_row.pooled_row(raw, bank, block, block + 1, delta, gamma, inv_freq, always=True, **common)
        mx.eval(want, got)
        assert _bits(want, got), spelling


def test_a_window_of_ratio_rows_always_completes_its_first_blocks():
    # The arithmetic the call site relies on: (offset + rows) // ratio is at
    # least offset // ratio + rows // ratio, for every offset.
    for ratio in (2, 4, 8):
        for rows in range(1, 26):
            for offset in range(0, 4 * ratio):
                for rel in range(rows // ratio):
                    assert (offset + rows) // ratio > offset // ratio + rel


# ------------------------------------------------ shared expert in two launches


def _moe_case(seed: int, scale: float = 1.0, experts: int = 4):
    keys = mx.random.split(mx.random.key(seed), 11)
    pack = moe_shared._pack
    return dict(
        x=(mx.random.normal((4, 2560), key=keys[0]) * scale).astype(mx.bfloat16),
        router=pack(keys[1], 512, 2560, bits=8, group=64, spread=0.05),
        gate=pack(keys[2], 1, 2560, bits=8, group=64, spread=0.05),
        gu=pack(keys[3], 1280, 2560, bits=8, group=64, spread=0.03),
        shared_down=pack(keys[4], 2560, 640, bits=8, group=64, spread=0.05),
        down=pack(keys[5], experts * 2560, 640, bits=4, group=32, spread=0.05),
        expert_ids=mx.random.randint(0, experts, (4, 10), key=keys[6]).astype(mx.uint32),
        route_scores=mx.softmax(mx.random.normal((4, 10), key=keys[7]), axis=-1).astype(mx.bfloat16),
        hyper=(mx.random.normal((1, 4, 4 * 2560), key=keys[8]) * scale).astype(mx.bfloat16),
        inject=mx.random.normal((1, 4, 4), key=keys[9]).astype(mx.bfloat16),
        routed_h=(mx.random.normal((4, 10, 640), key=keys[10]) * scale).astype(mx.bfloat16),
    )


@pytest.mark.parametrize("vec_lanes", route_kernel.VEC_LANES_CHOICES)
@pytest.mark.parametrize("seed,scale", ((11, 0.1), (12, 1.0), (13, 8.0)))
def test_shared_expert_kernels_equal_the_seven_launch_form(vec_lanes, seed, scale):
    case = _moe_case(seed, scale)
    why = moe_shared._check_packs(
        case["x"], case["router"], case["gate"], case["gu"], case["down"], case["shared_down"],
        case["expert_ids"], case["route_scores"], case["hyper"], case["inject"],
        vec_lanes=vec_lanes, routed_h=case["routed_h"],
    )
    assert why is None, why


def test_shared_activation_table_is_the_lowering_at_every_input():
    import mlx.nn as nn

    values = moe_shared._all_values()
    ones = mx.ones((1 << 16,), dtype=mx.bfloat16)
    for compiled in (True, False):
        fn = (lambda g, u: nn.silu(g) * u)
        want = (mx.compile(fn) if compiled else fn)(values, ones)
        table = moe_shared.silu_table(compiled)
        nan = mx.isnan(want.astype(mx.float32))
        same = mx.view(want, mx.uint16) == mx.view(table, mx.uint16)
        assert bool(mx.all(mx.logical_or(same, nan)).item())


def test_shared_activation_rows_do_not_depend_on_the_other_rows():
    case = _moe_case(21)
    table = moe_shared.silu_table(True)
    args = (case["router"], case["gate"], case["gu"], table)
    _, _, factor, shared_h = moe_shared.route_shared(case["x"], *args, vec_lanes=4)
    order = mx.array([2, 0, 3, 1])
    _, _, factor_p, shared_h_p = moe_shared.route_shared(mx.take(case["x"], order, axis=0), *args, vec_lanes=4)
    mx.eval(shared_h, shared_h_p, factor, factor_p)
    assert _bits(mx.take(shared_h, order, axis=0), shared_h_p)
    assert _bits(mx.take(factor, order, axis=0), factor_p)


def test_routed_down_source_edits_each_apply_once():
    source = moe_shared.routed_down_shared_source()
    assert source.count("shared_dots[d_out] = d_result;") == 1
    assert "shared_down[index]" not in source
    assert source.count("threadgroup_barrier(mem_flags::mem_threadgroup);") == 1


def test_a_block_without_the_router_kernels_keeps_the_stock_form():
    class Block:
        pass

    assert not moe_shared.serves(Block())
    report = moe_shared.install((), routed_glu=None, vec_lanes=None)
    assert report["bound"] == 0


# ------------------------------------------------ top-k by selection, not a sort


@pytest.mark.parametrize(
    "vocab,rows,dtype",
    (
        (248_320, 4, mx.bfloat16),
        (248_320, 8, mx.bfloat16),
        (65_536, 1, mx.bfloat16),
        (65_536, 3, mx.float16),
        (5_000, 2, mx.float32),
        (300, 2, mx.bfloat16),
        (33, 1, mx.float32),
    ),
)
def test_top_k_selection_equals_the_stock_read(vocab, rows, dtype):
    for name, logits in topk_select._cases(vocab, rows, dtype, 11 + vocab % 89).items():
        for k, temperature in ((20, 1.0), (20, 0.6), (32, 1.3), (1, 1.0), (7, 2.0)):
            if topk_select.serves(logits, k) is not None:
                continue
            assert topk_select.check(logits, k, temperature) is None, (name, k, temperature)


def test_top_k_rows_do_not_depend_on_the_other_rows():
    logits = topk_select._cases(248_320, 8, mx.bfloat16, 5)["coarse"]
    _, idx, vals = topk_select.top_k(logits, 20, 1.0)
    for row in (0, 3, 7):
        _, one_idx, one_vals = topk_select.top_k(logits[row : row + 1], 20, 1.0)
        mx.eval(idx, vals, one_idx, one_vals)
        assert _bits(mx.contiguous(idx[row : row + 1]), one_idx)
        assert _bits(mx.contiguous(vals[row : row + 1]), one_vals)


def test_top_k_order_is_value_then_index_and_minus_zero_ties_plus_zero():
    # Twenty-two equal best values, two of them -0.0 against +0.0 further on:
    # the read keeps the lowest indices, as the stable sort does.
    import numpy as np

    values = np.full((1, 70_000), -5.0, dtype=np.float32)
    spots = [3, 4, 255, 256, 257, 4095, 4096, 9000, 16_383, 16_384, 20_000, 30_000, 40_000, 50_000,
             60_000, 60_001, 65_535, 65_536, 65_537, 69_000, 69_998, 69_999]
    values[0, spots] = 0.0
    values[0, [4, 9000]] = -0.0
    logits = mx.array(values)
    assert topk_select.check(logits, 20, 1.0) is None
    _, idx, _ = topk_select.top_k(logits, 20, 1.0)
    assert idx.tolist()[0] == spots[:20]


def test_top_k_geometry_keeps_every_rank_loop_short():
    for vocab in (20, 300, 5_000, 65_536, 151_936, 248_320, 1_000_000):
        length, per_group, groups = topk_select.geometry(vocab)
        assert length * per_group * groups >= vocab
        assert groups <= max(4096, vocab // 256 + 1)
        assert 32 * max(length, per_group) <= 1024


# ------------------------------------------------------------ the M1 to M4 path


def test_cuts_are_proven_on_the_gpu_path_an_m1_to_m4_takes():
    """The probes again with the tensor-unit paths switched off (the rehearsal switch)."""

    env = dict(os.environ)
    env["MLX_METAL_GPU_ARCH"] = "applegpu_g16s"
    env["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = "1"
    env.pop(launch_cuts.ENV, None)
    code = (
        "import json\n"
        "import mtplx.models.qwen4_exp\n"
        "from mtplx.kernels import launch_cuts\n"
        "print('REPORT ' + json.dumps(launch_cuts.prove_all()))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr[-2000:]
    line = next(l for l in out.stdout.splitlines() if l.startswith("REPORT "))
    report = json.loads(line[len("REPORT "):])
    for name, entry in report.items():
        if entry["requested"] and entry["off_reason"] != "the rows kernel itself is off on this GPU":
            assert entry["proven"] is True, (name, entry["off_reason"])
