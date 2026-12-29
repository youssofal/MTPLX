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
    hc_verify_read,
    launch_cuts,
    moe_shared,
    one_read_group,
    packed_products,
    qsa_block_topk,
    qsa_epilogue,
    qsa_indexer_prepare,
    qsa_pooled_row,
    qsa_rows_attend,
    qwen4_m4_rope,
    topk_select,
)
from mtplx.kernels import qwen4_m4_route as route_kernel

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

ROWS = (1, 2, 3, 4, 5, 6, 7, 8)
WINDOW_ROWS = (9, 13, 17, 25)


DEFAULT_SET = {
    "draft_expert_block",
    "recurrent_projections",
    "decode_widths",
    "dense_causal_attention",
    "dense_down_residual",
    "dense_gate_up",
    "dense_kv_trim",
    "dense_recurrent_rows",
    "ranked_draft_read",
    "dense_residual_norm",
    "dense_tape_commit",
    "exact_draft_step",
    "exact_proposal_chain",
    "expert_block",
    "gdn_commit",
    "gdn_qkv_view",
    "gdn_rows",
    "hc_down_split",
    "hc_mixer_row",
    "hc_read_widths",
    "hc_v3_pending",
    "moe_draft_row",
    "moe_prefill_combine",
    "moe_one_row",
    "moe_shared",
    "one_read_group",
    "packed_products",
    "plain_mixers",
    "qsa_block_topk",
    "qsa_epilogue",
    "qsa_epilogue_row",
    "qsa_idx_f32",
    "qsa_pooled_inplace",
    "qsa_q_heads",
    "qsa_rows_attend",
    "qsa_select_widths",
    "recurrent_projections",
    "wide_experts",
    "wide_products",
}

#: Class A cuts that are built and proven here but have no real-pack row yet: named only.
NAMED_ONLY = ("topk_select", "qsa_draft_rows")


#: The layers of a loaded model supply the proof: at install, or in the idle minutes after the start.
PROVEN_ON_A_MODEL = {"draft_expert_block", "moe_prefill_combine", "wide_experts", "wide_products"}
#: Checked when a model loads, in the model's own number type, not on import.
CHECKED_AT_LOAD = {kernel.CUT: kernel for kernel in (one_read_group, packed_products)}
#: They run on the matrix units, which begin with M5. An older Mac does not ask for them.
MATRIX_UNITS = {"plain_mixers"}


APPROVED_ATTENTION = {"packed_verify_attention"}
#: For some Macs only, so they register when a model loads on one and not on import.
AT_LOAD = {"one_read_rows", "prompt_attention", "prompt_rows", "prompt_seen"}
APPROVED_DRAFT = {"compact_draft_vocabulary", "compact_draft_weights", "sampled_draft_chain"}


def _class_a() -> list[str]:
    launch_cuts.load_all()
    return sorted(name for name, (klass, _what) in launch_cuts.CUTS.items() if klass == "A")


def _prove_every_cut() -> dict:
    """What a Qwen4 start proves, and the cuts a dense pack proves itself."""
    launch_cuts.prove_all()
    for name in sorted(launch_cuts.DENSE_TRUNK):
        launch_cuts.serves(name)
    return launch_cuts.report()


def _every_class_a_cut() -> str:
    """The switch value that names every class A cut, the new ones too."""

    return "a," + ",".join("+" + name for name in _class_a() if name not in launch_cuts.DEFAULT_ON)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    # A cut outside the default set is served only when named, so the tests of
    # this file name every class A cut; the tests of the switch itself unset it.
    monkeypatch.setenv(launch_cuts.ENV, _every_class_a_cut())
    launch_cuts.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()


def _bits(a, b) -> bool:
    return launch_cuts.bits_equal(a, b)


# ------------------------------------------------------------------ the switch


def test_switch_default_is_the_default_set_and_zero_is_none(monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    names = _class_a()
    assert DEFAULT_SET | set(NAMED_ONLY) <= set(names)
    defaults = DEFAULT_SET | APPROVED_ATTENTION | APPROVED_DRAFT | AT_LOAD
    assert set(launch_cuts.DEFAULT_ON) == defaults
    for value in (None, "a"):
        if value is not None:
            monkeypatch.setenv(launch_cuts.ENV, value)
        for name in launch_cuts.CUTS:
            assert launch_cuts.requested(name) is (name in defaults), (value, name)
    monkeypatch.setenv(launch_cuts.ENV, "0")
    for name in launch_cuts.CUTS:
        assert not launch_cuts.requested(name)
        assert not launch_cuts.serves(name)
    monkeypatch.setenv(launch_cuts.ENV, "a,-qsa_epilogue")
    assert launch_cuts.requested("gdn_qkv_view")
    assert not launch_cuts.requested("qsa_epilogue")


@pytest.mark.parametrize("raw", [None, "", "a", "0", "off", "a,-gdn_rows", "gdn_rows", "+gdn_rows,-gdn_rows",
                                 "-gdn_rows,gdn_rows", "a, +residual_norm ,-expert_block", "A,+Residual_Norm",
                                 "a,none", "-a", "+a", "a,-+gdn_rows", ",,a,,"])
def test_each_switch_value_parsed_once_answers_as_the_per_call_parse(monkeypatch, raw):
    def reference(value, name):
        value = (value or "a").strip().lower()
        tokens = [token.strip() for token in value.split(",") if token.strip()]
        if any(token in launch_cuts._OFF for token in tokens):
            return False
        on = launch_cuts._default(name) and ("a" in tokens or not tokens)
        for token in tokens:
            if token in (name, "+" + name):
                on = True
            elif token == "-" + name:
                on = False
        return on

    names = sorted(launch_cuts.CUTS) + ["a", "not_a_cut"]  # cut names are identifiers, never signed
    for value in (raw, "0", raw, "a,-gdn_rows", raw):  # flips between reads must not leak through the memo
        if value is None:
            monkeypatch.delenv(launch_cuts.ENV, raising=False)
        else:
            monkeypatch.setenv(launch_cuts.ENV, value)
        assert {name: launch_cuts.requested(name) for name in names} == {name: reference(value, name) for name in names}


def test_every_module_that_registers_a_cut_is_a_home():
    """``load_all`` finds every cut by itself, on either GPU path.

    A cut whose module was imported only by the model code of one GPU path was
    in the default set and missing from the registry (and from ``report``) on
    the other path, and here only when an earlier test had imported it.
    """

    import pathlib

    kernels = pathlib.Path(launch_cuts.__file__).parent
    registering = set()
    for source in kernels.rglob("*.py"):
        if source.stem == "launch_cuts" or "launch_cuts.register(" not in source.read_text():
            continue
        module = source.relative_to(kernels).with_suffix("")
        if source.name == "__init__.py":
            module = module.parent
        registering.add(".".join(("mtplx", "kernels", *module.parts)))
    assert registering == {*launch_cuts.HOMES, *(f"mtplx.kernels.{name}" for name in AT_LOAD)}
    assert len(launch_cuts.HOMES) == len(set(launch_cuts.HOMES))
    launch_cuts.load_all()
    assert set(launch_cuts.DEFAULT_ON) <= set(launch_cuts.CUTS) | AT_LOAD


def test_a_new_class_a_cut_is_off_until_the_switch_names_it(monkeypatch):
    """Registering a cut never turns it on: the default set is a list in launch_cuts."""

    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.register("test_new_cut", "A", "registered a moment ago", lambda: None)
    try:
        assert not launch_cuts.requested("test_new_cut")
        assert not launch_cuts.serves("test_new_cut")
        assert launch_cuts.report()["test_new_cut"]["default"] is False
        assert launch_cuts.report()["test_new_cut"]["proven"] is None
        for value in ("a,test_new_cut", "a,+test_new_cut"):
            monkeypatch.setenv(launch_cuts.ENV, value)
            assert launch_cuts.requested("test_new_cut")
            assert launch_cuts.requested("qsa_epilogue")
        monkeypatch.setenv(launch_cuts.ENV, "a,+test_new_cut,-test_new_cut")
        assert not launch_cuts.requested("test_new_cut")
    finally:
        launch_cuts.CUTS.pop("test_new_cut", None)
    for name in NAMED_ONLY:
        monkeypatch.delenv(launch_cuts.ENV, raising=False)
        assert not launch_cuts.requested(name), name
        assert launch_cuts.report()[name]["default"] is False
        monkeypatch.setenv(launch_cuts.ENV, f"a,+{name}")
        assert launch_cuts.requested(name), name


@pytest.mark.parametrize("klass", ["B", "C"])
def test_default_set_cannot_grant_a_new_sampling_or_rounding_class(monkeypatch, klass):
    name = "test_unapproved_cut"
    monkeypatch.setitem(launch_cuts.CUTS, name, (klass, "test"))
    monkeypatch.setattr(launch_cuts, "DEFAULT_ON", launch_cuts.DEFAULT_ON | {name})
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    assert not launch_cuts.requested(name) and not launch_cuts.report()[name]["default"]
    monkeypatch.setenv(launch_cuts.ENV, "a,+" + name)
    assert launch_cuts.requested(name)


def test_unadmitted_class_c_cuts_are_off_unless_named(monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    for name, (klass, _what) in launch_cuts.CUTS.items():
        if klass == "C" and name not in APPROVED_ATTENTION:
            assert not launch_cuts.requested(name)
            monkeypatch.setenv(launch_cuts.ENV, f"a,{name}")
            assert launch_cuts.requested(name)
            monkeypatch.delenv(launch_cuts.ENV)


def test_every_requested_cut_is_proven_on_this_gpu(monkeypatch):
    # Every class A cut is named here: the ones outside the default set must be just as bit-identical.
    from mtplx.engine import runtime as engine_runtime

    native_only_cuts = {
        "verify_expert_grids": "native engine cannot replay the GPU grid",
        "verify_history_rows": "the loaded native module has no history-row writer",
    }
    native_ready = engine_runtime.available()
    report = _prove_every_cut()
    for name in _class_a():
        assert report[name]["requested"], name
        if name in PROVEN_ON_A_MODEL:
            assert report[name]["proven"] is None
        elif name in CHECKED_AT_LOAD:
            kernel = CHECKED_AT_LOAD[name]
            for dtype in (mx.bfloat16, mx.float16):
                assert not kernel.available() or kernel.check(dtype) == (0, None), (name, dtype)
        elif not native_ready and name in native_only_cuts:
            assert report[name]["proven"] is False
            assert report[name]["off_reason"] == native_only_cuts[name]
        else:
            assert report[name]["proven"] is True, (name, report[name]["off_reason"])


def test_no_cut_is_served_probed_or_remembered_off_the_gpu():
    """A process that makes arrays on the CPU runs another lowering (its sigmoid
    differs from the GPU's fused one), so a cut must not serve there, and a table
    made there must never reach a later GPU forward."""

    previous = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        qsa_epilogue.gate_table.cache_clear()
        for name in launch_cuts.CUTS:
            assert not launch_cuts.serves(name), name
        assert launch_cuts.report()["qsa_epilogue"]["proven"] is None
        assert qsa_epilogue.gate_table.cache_info().currsize == 0
    finally:
        mx.set_default_device(previous)
    assert launch_cuts.serves("qsa_epilogue")
    table = mx.view(qsa_epilogue.gate_table(mx.bfloat16), mx.uint16)
    qsa_epilogue.gate_table.cache_clear()
    fresh = mx.view(qsa_epilogue.gate_table(mx.bfloat16), mx.uint16)
    assert bool(mx.all(table == fresh).item())


def test_a_failed_probe_leaves_the_stock_path(monkeypatch):
    launch_cuts.register("test_only_cut", "A", "never proven", lambda: "made to fail")
    monkeypatch.setenv(launch_cuts.ENV, "a,+test_only_cut")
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


# ------------------------------------------ rows-gather attention from the bank


@pytest.mark.parametrize("rows", (2, 3, 4, 5, 8, 13, 25))
@pytest.mark.parametrize("position", (37, 1202, 4060))
@pytest.mark.parametrize("compiled", (False, True))
def test_rows_attention_from_the_bank_equals_the_stock_chain(rows, position, compiled):
    # 37: most selected blocks are not visible yet (invalid slots); 1202: a partly
    # visible tail on some rows; 4060: every block visible.
    assert qsa_rows_attend.check(rows=rows, position=position, seed=rows, compiled=compiled) is None


@pytest.mark.parametrize("spread", (0.01, 30.0))
def test_rows_attention_from_the_bank_at_other_magnitudes(spread):
    assert qsa_rows_attend.check(rows=4, position=3001, seed=41, spread=spread, compiled=True) is None


def test_rows_attention_from_the_bank_serves_float16():
    assert qsa_rows_attend.check(rows=4, position=3001, seed=5, dtype=mx.float16, compiled=True) is None


def _rows_attention_case(rows: int = 4, capacity: int = 4096, seed: int = 77):
    keys = mx.random.split(mx.random.key(seed), 5)
    q = mx.random.normal((1, 24, rows, 256), key=keys[0]).astype(mx.bfloat16)
    bank_k = mx.random.normal((1, 2, capacity, 256), key=keys[1]).astype(mx.bfloat16)
    bank_v = mx.random.normal((1, 2, capacity, 256), key=keys[2]).astype(mx.bfloat16)
    idx, ok = qsa_rows_attend.token_lists(2222, rows, 512, capacity, keys[3])
    probs = mx.softmax(mx.random.normal((1, 2, 12, rows, 2052), key=keys[4]) * 3.0, axis=-1)
    return q, bank_k, bank_v, idx, ok, probs


def test_rows_attention_rows_do_not_depend_on_the_other_rows():
    q, bank_k, bank_v, idx, ok, _probs = _rows_attention_case(rows=4)
    whole = qsa_rows_attend.attention(q, bank_k, bank_v, idx, ok, 0.0625)
    part = qsa_rows_attend.attention(q[:, :, :2], bank_k, bank_v, idx[:2], ok[:2], 0.0625)
    mx.eval(whole, part)
    assert _bits(mx.contiguous(whole[:, :, :2]), part)


def test_rows_attention_thread_layouts_keep_the_bits():
    q, bank_k, bank_v, idx, _ok, probs = _rows_attention_case()
    want = qsa_rows_attend.scores(q, bank_k, idx, heads_per_thread=1)
    for heads in (2, 3, 4, 6, 12):
        assert _bits(want, qsa_rows_attend.scores(q, bank_k, idx, heads_per_thread=heads)), heads
    want = qsa_rows_attend.values(probs, bank_v, idx, heads=24, dtype=mx.bfloat16, columns=4, simdgroups=2)
    for columns, simdgroups in ((1, 8), (8, 1), (16, 1), (16, 2), (32, 1)):
        got = qsa_rows_attend.values(
            probs, bank_v, idx, heads=24, dtype=mx.bfloat16, columns=columns, simdgroups=simdgroups
        )
        assert _bits(want, got), (columns, simdgroups)


def test_rows_attention_reads_a_bank_larger_than_its_token_lists_reach():
    # The same rows inside a larger bank (another capacity: other strides between the K/V heads).
    q, bank_k, bank_v, idx, ok, _probs = _rows_attention_case(capacity=4096)
    pad = mx.zeros((1, 2, 4096, 256), dtype=mx.bfloat16)
    want = qsa_rows_attend.attention(q, bank_k, bank_v, idx, ok, 0.0625)
    got = qsa_rows_attend.attention(
        q, mx.concatenate([bank_k, pad], axis=2), mx.concatenate([bank_v, pad], axis=2), idx, ok, 0.0625
    )
    mx.eval(want, got)
    assert _bits(want, got)


def test_rows_attention_declines_what_it_was_not_written_for():
    q, bank_k, _bank_v, idx, _ok, _probs = _rows_attention_case()
    assert qsa_rows_attend.serves(q, bank_k, idx, 4)
    assert not qsa_rows_attend.serves(q, bank_k, idx, 8)  # another block size
    assert not qsa_rows_attend.serves(q[:, :, :1], bank_k, idx[:1], 4)  # one row has its own lane
    assert not qsa_rows_attend.serves(q[:, :2], bank_k, idx, 4)  # no head groups
    assert not qsa_rows_attend.serves(q, bank_k, idx[:, :2050], 4)  # not whole blocks
    assert not qsa_rows_attend.serves(q.astype(mx.float32), bank_k, idx, 4)


def test_rows_attention_without_the_library_templates_keeps_the_stock_chain(monkeypatch):
    monkeypatch.setattr(qsa_rows_attend, "_GEMV_HEADER", "mlx/backend/metal/kernels/not_there.h")
    qsa_rows_attend._library_templates.cache_clear()
    try:
        why = qsa_rows_attend._probe()
        assert why is not None and "not usable" in why
    finally:
        qsa_rows_attend._library_templates.cache_clear()


def _active() -> int:
    mx.synchronize()
    return int(mx.get_active_memory())


@pytest.mark.parametrize("compiled", (False, True))
def test_rows_attention_keeps_no_bank_and_no_copy_alive(compiled):
    """Two hundred calls on one bank, then the bank is dropped: MLX's active
    memory does not grow with the calls and falls by the bank's size.  A
    kernel, a cache or a module that kept a bank (or a gathered copy of its
    rows) alive after a round fails this."""

    q, bank_k, bank_v, idx, ok, _probs = _rows_attention_case(capacity=32768)
    del _probs
    mx.eval(q, bank_k, bank_v, idx, ok)
    run = lambda k, v: qsa_rows_attend.attention(q, k, v, idx, ok, 0.0625)  # noqa: E731
    if compiled:
        run = mx.compile(run)
    out = run(bank_k, bank_v)
    mx.eval(out)  # kernels built, graph traced
    del out
    before = _active()
    for _ in range(200):
        out = run(bank_k, bank_v)
        mx.eval(out)
    del out
    after = _active()
    banks = int(bank_k.nbytes + bank_v.nbytes)
    assert banks == 2 * 2 * 32768 * 256 * 2
    assert after - before < (1 << 20), (before, after)
    del bank_k, bank_v
    assert _active() <= after - banks + (1 << 20)


# -------------------------------------------- block selection of a long bank


@pytest.mark.parametrize(
    "rows,blocks,top",
    ((4, 16, 512), (4, 3, 512), (2, 32, 512), (5, 2, 64), (1, 5, 512), (8, 4, 2048), (3, 64, 512), (4, 4, 1)),
)
@pytest.mark.parametrize("compiled", (False, True))
def test_block_selection_equals_the_last_columns_of_the_stock_sort(rows, blocks, top, compiled):
    # Random scores, exact ties (also at the cut), masked rows, signed zeros, NaN,
    # and every selected value in one block.
    width = blocks * qsa_block_topk.BLOCK
    assert qsa_block_topk.check(rows=rows, width=width, top=top, seed=blocks, compiled=compiled) is None


def test_block_selection_rows_do_not_depend_on_the_other_rows():
    width = 16 * qsa_block_topk.BLOCK
    scores = mx.round(mx.random.normal((4, width), key=mx.random.key(61)) * 8.0) / 8.0
    whole = qsa_block_topk.last_k(scores, 512)
    for row in range(4):
        alone = qsa_block_topk.last_k(mx.concatenate([scores[row : row + 1]] * 2, axis=0), 512)
        mx.eval(whole, alone)
        assert _bits(mx.contiguous(whole[row : row + 1]), mx.contiguous(alone[:1])), row


def test_block_selection_declines_what_it_was_not_written_for():
    block = qsa_block_topk.BLOCK
    assert qsa_block_topk.serves(mx.zeros((4, 16 * block), dtype=mx.float32), 512)
    assert not qsa_block_topk.serves(mx.zeros((4, block), dtype=mx.float32), 512)  # one block: the stock sort is one launch
    assert not qsa_block_topk.serves(mx.zeros((4, 3 * block + 4), dtype=mx.float32), 512)
    assert not qsa_block_topk.serves(mx.zeros((4, 16 * block), dtype=mx.float32), block + 1)
    assert not qsa_block_topk.serves(mx.zeros((4, 16 * block), dtype=mx.bfloat16), 512)


@pytest.mark.parametrize("compiled", (False, True))
def test_block_selection_keeps_nothing_alive(compiled):
    """The same question for the selection: its block sort and its key table
    are per call, and nothing of a call outlives it."""

    width = 64 * qsa_block_topk.BLOCK
    scores = mx.random.normal((8, width), key=mx.random.key(62))
    mx.eval(scores)
    run = lambda values: qsa_block_topk.last_k(values, 512)  # noqa: E731
    if compiled:
        run = mx.compile(run)
    out = run(scores)
    mx.eval(out)
    del out
    before = _active()
    for _ in range(200):
        out = run(scores)
        mx.eval(out)
    del out
    after = _active()
    assert after - before < (1 << 20), (before, after)
    held = int(scores.nbytes)
    del scores
    assert _active() <= after - held + (1 << 20)


# ------------------------------- hyper-connection down projection, split form


@pytest.mark.parametrize("rows", (2, 3, 4, 5))
@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
@pytest.mark.parametrize("inject", (True, False))
def test_split_down_projection_equals_the_shipped_one(rows, dtype, inject):
    hc, width, lowrank = 4, 2560, 320
    keys = mx.random.split(mx.random.key(300 + rows), 3)
    normed = (mx.random.normal((rows, hc * width), key=keys[0]) * 2.0).astype(dtype)
    w_down = (mx.random.normal((lowrank, hc * width), key=keys[1]) * 0.03).astype(dtype)
    w_inject = (mx.random.normal((hc, hc * width), key=keys[2]) * 0.03).astype(dtype) if inject else None
    sigmoid = hc_verify_read.sigmoid_table(dtype)
    assert hc_verify_read.down_split_parts(hc, width, lowrank, rows) == 5
    want = hc_verify_read.down_projection(normed, w_down, w_inject, sigmoid, hc=hc, eps=1e-6, split=False)
    got = hc_verify_read.down_projection(normed, w_down, w_inject, sigmoid, hc=hc, eps=1e-6, split=True)
    assert _bits(want[0], got[0])
    if inject:
        assert _bits(want[1], got[1])


def test_split_down_projection_keeps_the_shipped_kernel_where_it_was_not_written_for():
    assert hc_verify_read.down_split_parts(4, 2560, 320, 1) == 0  # single-row uses GEMVKernel
    assert hc_verify_read.down_split_parts(4, 2560, 320, 16) == 0  # width 16 uses _tiled_m16_products
    assert hc_verify_read.down_split_parts(4, 2560, 320, 6) == 5  # multi-pass copy windows supported
    assert hc_verify_read.down_split_parts(4, 2560, 320, 8) == 5
    assert hc_verify_read.down_split_parts(4, 2560, 320, 9) == 5
    assert hc_verify_read.down_split_parts(4, 100, 320, 4) == 0  # a leftover chunk
    assert hc_verify_read.down_split_parts(2, 128, 64, 4) == 0  # one step: nothing to share out
    source, reason = hc_verify_read._gemv_split_template()
    assert source is not None, reason
    assert "struct GemvWideSplit {" in source and "struct GemvWide {" in source


def test_split_down_projection_rows_do_not_depend_on_the_other_rows():
    hc, width, lowrank, dtype = 4, 2560, 320, mx.bfloat16
    keys = mx.random.split(mx.random.key(911), 3)
    normed = mx.random.normal((4, hc * width), key=keys[0]).astype(dtype)
    w_down = (mx.random.normal((lowrank, hc * width), key=keys[1]) * 0.03).astype(dtype)
    sigmoid = hc_verify_read.sigmoid_table(dtype)
    whole, _ = hc_verify_read.down_projection(normed, w_down, None, sigmoid, hc=hc, eps=1e-6, split=True)
    part, _ = hc_verify_read.down_projection(normed[:2], w_down, None, sigmoid, hc=hc, eps=1e-6, split=True)
    mx.eval(whole, part)
    assert _bits(mx.contiguous(whole[:2]), part)


# ------------------------------------- the two row lanes at the copy lane's widths


def _hc_model(seed: int = 7):
    from types import SimpleNamespace

    from mtplx.models.qwen4_exp import GatedResidual

    family = SimpleNamespace(hc_count=4, hidden_size=2560, hc_lowrank=320, rms_norm_eps=1e-6)

    def residual(combine: bool, key_seed: int):
        module = GatedResidual(family, use_combine=combine)
        hcd = family.hc_count * family.hidden_size
        keys = mx.random.split(mx.random.key(key_seed), 4)
        module.hc_norm.weight = (1.0 + 0.1 * mx.random.normal((hcd,), key=keys[0])).astype(mx.bfloat16)
        module.input_mix_weight_down.weight = (
            0.01 * mx.random.normal((family.hc_lowrank, hcd), key=keys[1])
        ).astype(mx.bfloat16)
        module.input_mix_weight_up.weight = (
            0.06 * mx.random.normal((hcd, family.hc_lowrank), key=keys[2])
        ).astype(mx.bfloat16)
        if combine:
            module.block_inject_weight.weight = (
                0.01 * mx.random.normal((family.hc_count, hcd), key=keys[3])
            ).astype(mx.bfloat16)
        mx.eval(module.parameters())
        return module

    return SimpleNamespace(
        layers=[SimpleNamespace(attn_hyper_connection=residual(True, seed))],
        hyper_connection_mixer=residual(False, seed + 1),
    )


def test_the_hyper_connection_read_adds_the_copy_widths_its_parent_covers():
    from mtplx.nax_detect import gpu_architecture

    if not hc_verify_read.device_route(gpu_architecture())[0]:
        pytest.skip("this GPU's route keeps the stock chain")
    hc_verify_read.reset_for_tests()
    try:
        model = _hc_model()
        assert hc_verify_read.install(model, rows=(4,))["installed"]
        report = hc_verify_read.extend(model, (9, 13, 17, 25))
        # The library's wide product is the parent up to 15 rows, its tiled GEMM from 16.
        assert report["added"] == [9, 13, 17, 25] and not report["declined"], report
        reader = model.layers[0].attn_hyper_connection
        assert [r for r in (4, 5, 9, 13, 17, 25) if hc_verify_read.serves(reader, mx.bfloat16, r)] == [4, 9, 13, 17, 25]
    finally:
        hc_verify_read.reset_for_tests()


def test_a_copy_width_that_fails_its_probe_leaves_the_installed_width_on(monkeypatch):
    from mtplx.nax_detect import gpu_architecture

    if not hc_verify_read.device_route(gpu_architecture())[0]:
        pytest.skip("this GPU's route keeps the stock chain")
    hc_verify_read.reset_for_tests()
    try:
        model = _hc_model(seed=17)
        assert hc_verify_read.install(model, rows=(4,))["installed"]
        monkeypatch.setattr(hc_verify_read, "_probe_case", lambda *a, **k: "made to differ")
        report = hc_verify_read.extend(model, (9,))
        assert report["added"] == [] and report["declined"] == {9: "made to differ"}
        reader = model.layers[0].attn_hyper_connection
        assert hc_verify_read.serves(reader, mx.bfloat16, 4)
        assert not hc_verify_read.serves(reader, mx.bfloat16, 9)
    finally:
        hc_verify_read.reset_for_tests()


def test_the_qsa_selection_adds_every_copy_width():
    from types import SimpleNamespace

    from mtplx.kernels import qsa_verify_select
    from mtplx.models.qwen4_exp import QSAIndexer, TextArgs

    args = TextArgs.from_dict(
        {
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
            "layer_types": ["full_attention"] * 2,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        }
    )
    indexer = QSAIndexer(args)
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))])
    qsa_verify_select.reset_for_tests()
    try:
        assert qsa_verify_select.install(model, rows=(4,))["installed"]
        report = qsa_verify_select.extend(model, (9, 13, 17, 25))
        assert report["added"] == [9, 13, 17, 25], report
        assert qsa_verify_select.engagement()["installed"]
        for rows in (4, 9, 13, 17, 25):
            assert qsa_verify_select.serves(indexer, rows, 2048, dense=False)
        assert not qsa_verify_select.serves(indexer, 5, 2048, dense=False)
    finally:
        qsa_verify_select.reset_for_tests()


# ------------------------------------------------------------ the M1 to M4 path


def test_cuts_are_proven_on_the_gpu_path_an_m1_to_m4_takes():
    """The probes again with the tensor-unit paths switched off (the rehearsal switch)."""

    env = dict(os.environ)
    env["MLX_METAL_GPU_ARCH"] = "applegpu_g16s"
    env["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = "1"
    env.pop(launch_cuts.ENV, None)
    code = (
        "import json\n"
        "import mlx.core as mx\n"
        "import mtplx.models.qwen4_exp\n"
        "from mtplx.kernels import launch_cuts, one_read_group, packed_products\n"
        "launch_cuts.prove_all()\n"
        "assert all([launch_cuts.serves(name) for name in sorted(launch_cuts.DENSE_TRUNK)])\n"
        "report = launch_cuts.report()\n"
        "for kernel in (one_read_group, packed_products):\n"
        "    checks = [kernel.check(t) for t in (mx.bfloat16, mx.float16)] if kernel.available() else None\n"
        "    report[kernel.CUT]['at_load'] = checks\n"
        "print('REPORT ' + json.dumps(report))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr[-2000:]
    line = next(l for l in out.stdout.splitlines() if l.startswith("REPORT "))
    report = json.loads(line[len("REPORT "):])
    # The same bits on an M4; the matrix units of the other one begin with M5.
    assert report["one_read_group"]["at_load"] == [[0, None], [0, None]]
    assert report["packed_products"]["at_load"] is None
    for name, entry in report.items():
        if name in APPROVED_ATTENTION | APPROVED_DRAFT | PROVEN_ON_A_MODEL | set(CHECKED_AT_LOAD) | MATRIX_UNITS:
            assert entry["proven"] is None  # no model or request in this process, or not for this Mac
            continue
        if entry["requested"] and entry["off_reason"] != "the rows kernel itself is off on this GPU":
            assert entry["proven"] is True, (name, entry["off_reason"])


# -- decode_widths: the expert block's kernels at 1 to 8 rows ------------------


def test_expert_block_width_kernels_are_the_shipped_sources_with_single_edits():
    from mtplx.kernels import moe_rows, moe_shared, qwen4_m4_routed_down, qwen4_m4_routed_glu

    # Every edit applies exactly once to the shipped source (an edit that stops
    # applying raises, and the stock block serves).
    glu = moe_rows._edited(qwen4_m4_routed_glu._SOURCE, moe_rows._GLU_EDITS, "routed gate and up")
    assert "silu_table[as_type<ushort>(gate_value)]" in glu and "metal::exp" not in glu
    for rows in (2, 3, 5, 6, 7, 8):
        assert rows % moe_rows._vec_lanes(rows) == 0
        moe_rows._logits_kernel(rows)
    for merged in (True, False):
        moe_rows._down_kernel(merged)
    assert moe_shared.routed_down_shared_source().count("shared_factor[row]") == 1
    assert qwen4_m4_routed_down._PARALLEL_RESIDUAL_SOURCE.count("shared_factor[row]") == 1


def test_expert_block_gate_tables_are_the_stock_lowerings_at_every_input():
    from mtplx.kernels import moe_rows

    assert moe_rows._tables_check() is None
    fused, plain = moe_rows.gate_table(True), moe_rows.gate_table(False)
    assert fused.shape == plain.shape == (1 << 16,)


def test_a_traced_body_is_the_compiled_context():
    from mtplx.attention_context import attention_phase

    assert launch_cuts.call_context() is None
    with attention_phase("ar_decode"):
        assert launch_cuts.call_context() == launch_cuts.EAGER_PLAIN
        with launch_cuts.traced_body():
            assert launch_cuts.call_context() == launch_cuts.COMPILED
    with attention_phase("decode_verify"):
        assert launch_cuts.call_context() == launch_cuts.EAGER_VERIFY
    with attention_phase("prefill"):
        assert launch_cuts.call_context() is None
