# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for W1-MTP native replay stability, bucket clamping, split CBs,
persistent top-k operand pinning, and prefill_native_pct telemetry."""

from __future__ import annotations

import hashlib
import struct
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation as gen
from mtplx import graphbank as gb
from mtplx import qwen4_round_program as qrp
from mtplx.engine import runtime as engine_runtime
from mtplx.engine import site as site_mod
from mtplx.engine import sites as sites_mod
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR
from mtplx.kernels import metal_topk_logprobs as mtk

_G1_COPY_F16 = "g1_copyfloat16float16"
_GG2_DYN_COPY_F16 = "gg2_dynamic_copyfloat16float16"
_QSA_EPILOGUE = (
    "custom_kernel_mtplx_qsa_epilogue_r3_h16_d256_c16_f16"
    "__float16_t_float16_t_float16_t_float16_t_float16_t"
)
_GRID_STD = ("threads", (16, 1, 1), (16, 1, 1))
_GRID_ALT = ("threads", (32, 1, 1), (16, 1, 1))


def _step(
    name: str,
    bindings: list[tuple[int, int, int, str]],
    *,
    inline: list[tuple[int, bytes]] = (),
    dispatch: tuple = _GRID_STD,
    barrier_before: bool = False,
) -> StepIR:
    return StepIR(
        kernel=1,
        kernel_name=name,
        bindings=list(bindings),
        inline=list(inline),
        dispatch=dispatch,
        barrier_before=barrier_before,
    )


def _mk_ir(
    buffers: list[BufferIR],
    steps: list[StepIR],
    inputs: list[ArrayIR],
    outputs: list[ArrayIR],
) -> ProgramIR:
    return ProgramIR(name="w1_mtp", buffers=buffers, steps=steps, inputs=inputs, outputs=outputs)


def _std_bufs(*, dead_clobbered: bool = False) -> list[BufferIR]:
    return [
        BufferIR(id=0, role="input", nbytes=4096, index=0),
        BufferIR(id=1, role="input", nbytes=4096, index=1),
        BufferIR(id=2, role="input", nbytes=4096, index=2, clobbered=dead_clobbered),
        BufferIR(id=3, role="temp", nbytes=4096),
        BufferIR(id=4, role="temp", nbytes=4096),
        BufferIR(id=5, role="temp", nbytes=4096),
        BufferIR(id=6, role="output", nbytes=4096, index=0),
        BufferIR(id=7, role="temp", nbytes=4096),
    ]


def _std_inputs(*, in2_off: int = 0) -> list[ArrayIR]:
    return [
        ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16"),
        ArrayIR(buffer=2, offset=in2_off, shape=(1, 16), strides=(16, 1), dtype="float16"),
    ]


# ---------------------------------------------------------------------------
# 1. site.py: resting == 0 for transient MLX copy patterns
# ---------------------------------------------------------------------------


def test_equal_length_moved_copies_settle_immediately_without_resting() -> None:
    """Reproduces 753-vs-753 moved g1_copyfloat16float16 next to qsa_epilogue."""
    bufs = _std_bufs()
    ins = _std_inputs()
    outs = [ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16")]
    ir_a = _mk_ir(
        bufs,
        [
            _step(_G1_COPY_F16, [(0, 0, 0, "r"), (1, 3, 0, "w")]),
            _step(_QSA_EPILOGUE, [(0, 3, 0, "r"), (1, 4, 0, "w")]),
            _step("k_mid", [(0, 4, 0, "r"), (1, 5, 0, "w")]),
            _step(_QSA_EPILOGUE, [(0, 1, 0, "r"), (1, 6, 0, "w")]),
        ],
        ins,
        outs,
    )
    ir_b = _mk_ir(
        bufs,
        [
            _step(_QSA_EPILOGUE, [(0, 0, 0, "r"), (1, 4, 0, "w")]),
            _step("k_mid", [(0, 4, 0, "r"), (1, 5, 0, "w")]),
            _step(_G1_COPY_F16, [(0, 1, 0, "r"), (1, 7, 0, "w")]),
            _step(_QSA_EPILOGUE, [(0, 7, 0, "r"), (1, 6, 0, "w")]),
        ],
        ins,
        outs,
    )
    assert len(ir_a.steps) == len(ir_b.steps) == 4
    assert site_mod.copy_moved(ir_a, ir_b) is not None
    assert site_mod.copies_only(ir_a, ir_b) is True

    rs = site_mod.ReplaySite("qwen4.verify.moved", settle_copies=True)
    entry = site_mod._Entry("03d3cf7ef9bc")
    entry.ir = ir_a
    verdict = rs._one_program(entry, ir_b)
    assert verdict == "same"
    assert entry.checks_left == 2
    assert rs.counters["copies_settled"] == 1
    assert rs.counters.get("rechecks", 0) == 0
    assert rs.counters.get("rests", 0) == 0

    # Non-settling sites keep the recheck/rest policy unchanged.
    rs_plain = site_mod.ReplaySite("plain.moved", settle_copies=False)
    entry_plain = site_mod._Entry("plain")
    entry_plain.ir = ir_a
    assert rs_plain._one_program(entry_plain, ir_b) == "longer"
    assert rs_plain.counters["rechecks"] == 1
    assert rs_plain.counters.get("copies_settled", 0) == 0


def test_equal_length_same_segment_differing_grid_temp_copies_settle() -> None:
    """Two recordings with 1 temp copy each in the same gap but different grids settle."""
    bufs = _std_bufs()
    ins = _std_inputs()
    outs = [ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16")]
    ir_a = _mk_ir(
        bufs,
        [
            _step(_G1_COPY_F16, [(0, 0, 0, "r"), (1, 3, 0, "w")], dispatch=_GRID_STD),
            _step("k_pair", [(0, 3, 0, "r"), (1, 1, 0, "r"), (2, 6, 0, "w")]),
        ],
        ins,
        outs,
    )
    ir_b = _mk_ir(
        bufs,
        [
            _step(_G1_COPY_F16, [(0, 1, 0, "r"), (1, 4, 0, "w")], dispatch=_GRID_ALT),
            _step("k_pair", [(0, 0, 0, "r"), (1, 4, 0, "r"), (2, 6, 0, "w")]),
        ],
        ins,
        outs,
    )
    assert site_mod.copies_only(ir_a, ir_b) is True


def test_copies_only_allows_recycled_dead_clobbered_input_and_barrier_shifts() -> None:
    """Reproduces 752-vs-755 with 32-vs-33 in-place inputs and barrier_before shifts."""
    bufs_a = _std_bufs(dead_clobbered=False)
    bufs_b = _std_bufs(dead_clobbered=True)
    ins = _std_inputs()
    outs = [ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16")]

    # Recording A: 1 transient copy, writes reused temp 4 at step k_prod.
    ir_a = _mk_ir(
        bufs_a,
        [
            _step("k_init", [(0, 2, 0, "r"), (1, 4, 0, "w")]),
            _step(_G1_COPY_F16, [(0, 0, 0, "r"), (1, 3, 0, "w")], barrier_before=True),
            _step(_QSA_EPILOGUE, [(0, 3, 0, "r"), (1, 5, 0, "w")], barrier_before=False),
            _step("k_prod", [(0, 5, 0, "r"), (1, 4, 0, "w")], barrier_before=True),
            _step("k_out", [(0, 4, 0, "r"), (1, 6, 0, "w")], barrier_before=False),
        ],
        ins,
        outs,
    )
    # Recording B: 2 transient copies (different places), allocator recycles dead
    # clobbered input 2 for k_prod, and barrier_before shifted across encoder split.
    ir_b = _mk_ir(
        bufs_b,
        [
            _step("k_init", [(0, 2, 0, "r"), (1, 4, 0, "w")]),
            _step(_QSA_EPILOGUE, [(0, 0, 0, "r"), (1, 5, 0, "w")], barrier_before=True),
            _step(_G1_COPY_F16, [(0, 5, 0, "r"), (1, 7, 0, "w")], barrier_before=True),
            _step("k_prod", [(0, 7, 0, "r"), (1, 2, 0, "w")], barrier_before=False),
            _step(_G1_COPY_F16, [(0, 2, 0, "r"), (1, 3, 0, "w")], barrier_before=False),
            _step("k_out", [(0, 3, 0, "r"), (1, 6, 0, "w")], barrier_before=True),
        ],
        ins,
        outs,
    )
    assert site_mod.copies_only(ir_a, ir_b) is True

    rs = site_mod.ReplaySite("qwen4.verify.recycled", settle_copies=True)
    entry = site_mod._Entry("recycled")
    entry.ir = ir_b
    assert rs._one_program(entry, ir_a) == "shorter_settled"
    assert rs.counters["copies_settled"] == 1
    assert rs.counters.get("rests", 0) == 0

    # Direct compare_structure still rejects barrier_before diffs by default.
    ir_b1 = _mk_ir(bufs_a, [_step("k0", [(0, 0, 0, "r"), (1, 6, 0, "w")], barrier_before=False)], ins, outs)
    ir_b2 = _mk_ir(bufs_a, [_step("k0", [(0, 0, 0, "r"), (1, 6, 0, "w")], barrier_before=True)], ins, outs)
    assert site_mod.compare_structure(ir_b1, ir_b2) is not None


def test_copies_only_rejects_unsafe_input_writes() -> None:
    """Observable, live, passthrough, non-clobbered, and copy-kernel input writes stay rejected."""
    ins = _std_inputs()
    outs_6 = [ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16")]
    copy_step = _step(_G1_COPY_F16, [(0, 0, 0, "r"), (1, 3, 0, "w")])

    # 1) Non-clobbered input write in peer -> rejected.
    a_nc = _mk_ir(_std_bufs(dead_clobbered=False), [_step("k_w", [(0, 0, 0, "r"), (1, 4, 0, "w")]), _step("k_o", [(0, 4, 0, "r"), (1, 6, 0, "w")])], ins, outs_6)
    b_nc = _mk_ir(_std_bufs(dead_clobbered=False), [copy_step, _step("k_w", [(0, 3, 0, "r"), (1, 2, 0, "w")]), _step("k_o", [(0, 2, 0, "r"), (1, 6, 0, "w")])], ins, outs_6)
    assert site_mod.copies_only(a_nc, b_nc) is False

    # 2) Input still read later in peer -> rejected.
    a_live = _mk_ir(
        _std_bufs(dead_clobbered=False),
        [_step("k_w", [(0, 0, 0, "r"), (1, 4, 0, "w")]), _step("k_o", [(0, 4, 0, "r"), (1, 2, 0, "r"), (2, 6, 0, "w")])],
        ins,
        outs_6,
    )
    b_live = _mk_ir(
        _std_bufs(dead_clobbered=True),
        [copy_step, _step("k_w", [(0, 3, 0, "r"), (1, 2, 0, "w")]), _step("k_o", [(0, 2, 0, "r"), (1, 2, 0, "r"), (2, 6, 0, "w")])],
        ins,
        outs_6,
    )
    assert site_mod.copies_only(a_live, b_live) is False

    # 3) Copy-kernel write into clobbered input without copy alias -> rejected.
    a_cp = _mk_ir(_std_bufs(dead_clobbered=False), [_step(_GG2_DYN_COPY_F16, [(0, 0, 0, "r"), (1, 4, 0, "w"), (7, 1, 0, "r")])], ins, [])
    b_cp = _mk_ir(_std_bufs(dead_clobbered=True), [copy_step, _step(_GG2_DYN_COPY_F16, [(0, 3, 0, "r"), (1, 2, 0, "w"), (7, 1, 0, "r")])], ins, [])
    assert site_mod.copies_only(a_cp, b_cp) is False

    # 4) Input passed through unmodified as an output in A -> rejected.
    outs_pass = [
        ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16"),
        ArrayIR(buffer=2, offset=0, shape=(1, 16), strides=(16, 1), dtype="float16"),
    ]
    a_pass = _mk_ir(_std_bufs(dead_clobbered=False), [_step("k_w", [(0, 0, 0, "r"), (1, 4, 0, "w")]), _step("k_o", [(0, 4, 0, "r"), (1, 6, 0, "w")])], ins, outs_pass)
    b_pass = _mk_ir(_std_bufs(dead_clobbered=True), [copy_step, _step("k_w", [(0, 3, 0, "r"), (1, 2, 0, "w")]), _step("k_o", [(0, 2, 0, "r"), (1, 6, 0, "w")])], ins, outs_pass)
    assert site_mod.copies_only(a_pass, b_pass) is False

    # 5) Shifted-base clobbered input paired with non-fresh temp -> rejected.
    ins_shift = _std_inputs(in2_off=8)
    a_sh = _mk_ir(
        _std_bufs(dead_clobbered=False),
        [_step("k_pre", [(0, 0, 0, "r"), (1, 4, 0, "w")]), _step("k_w", [(0, 0, 0, "r"), (1, 4, 0, "w")]), _step("k_o", [(0, 4, 8, "r"), (1, 6, 0, "w")])],
        ins,
        outs_6,
    )
    b_sh = _mk_ir(
        _std_bufs(dead_clobbered=True),
        [copy_step, _step("k_pre", [(0, 3, 0, "r"), (1, 5, 0, "w")]), _step("k_w", [(0, 3, 0, "r"), (1, 2, 0, "w")]), _step("k_o", [(0, 2, 8, "r"), (1, 6, 0, "w")])],
        ins_shift,
        outs_6,
    )
    assert site_mod.copies_only(a_sh, b_sh) is False


def test_real_mlx_moved_slice_update_copies_seal_without_resting() -> None:
    """Real MLX GPU ReplaySite settles alternating held-bank copies with zero rests."""
    assert mx.metal.is_available()
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        site_mod.load_early()
        assert engine_runtime.available()

        @mx.compile
        def step_fn(k0, v0, nk, nv, pos):
            k0 = mx.slice_update(k0, nk, pos, axes=(1,))
            v0 = mx.slice_update(v0, nv, pos, axes=(1,))
            return (k0[:, :4, :] + v0[:, :4, :]).sum(), k0, v0

        nk = mx.ones((1, 3, 16), dtype=mx.float16)
        nv = mx.full((1, 3, 16), 2.0, dtype=mx.float16)
        pos = mx.array([1], dtype=mx.int32)
        mx.eval(nk, nv, pos)

        site = site_mod.ReplaySite("w1_mtp.real_moved_copy", settle_copies=True)
        # Warm (2 calls), record #1 holds k0, record #2 holds v0 (moved equal-len copy),
        # then 2 double-checks + 2 native replays.
        hold_schedule = [
            (False, False),
            (False, False),
            (True, False),
            (False, True),
            (False, False),
            (False, False),
            (False, False),
            (False, False),
        ]
        native_hits = 0
        for step_idx, (hold_k, hold_v) in enumerate(hold_schedule):
            # Larger than HELD_BYTES, as every real bank is: the recording holds smaller inputs itself.
            k0 = mx.zeros((1, 64, 16), dtype=mx.float16)
            v0 = mx.zeros((1, 64, 16), dtype=mx.float16)
            mx.eval(k0, v0)
            held = ([k0] if hold_k else []) + ([v0] if hold_v else [])
            ins = [k0, v0, nk, nv, pos]
            del k0, v0
            tk = site.begin(("moved_slice",), ins)
            if tk.native:
                outs = list(tk.outputs)
                ins.clear()
                native_hits += 1
                ref_sum = float(mx.array(3 * 16 * 3.0, dtype=mx.float16).item())
                assert float(outs[0].item()) == ref_sum, f"step {step_idx}"
            else:
                outs = list(step_fn(*ins))
                ins.clear()
                mx.eval(*outs)
                tk.finish(outs)
            del held

        rep = site.report()
        assert native_hits >= 2, rep
        assert rep.get("resting_calls", 0) == 0, rep
        assert rep.get("rests", 0) == 0, rep
        assert rep.get("copies_settled", 0) == 1, rep
        assert rep.get("programs_refused", {}) == {}, rep
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 2. graphbank.py: stop premature bucket jumps while required_end <= capacity
# ---------------------------------------------------------------------------


class _FakeQsaEntry:
    def __init__(self, *, capacity: int, dense_capacity: int, bucket: int, fixed_rows_gather: bool = True):
        self.capacity = capacity
        self.dense_capacity = dense_capacity
        self.capacity_bucket = bucket
        self.fixed_rows_gather = fixed_rows_gather
        self.rows_gather_enabled = fixed_rows_gather
        self.rows_gather_min_context = 0
        self.indexer_budget = 2048
        self.kv = SimpleNamespace(step=256)
        self.ratio = 64
        self.rows_gather_kv_m4 = object()

    def size(self) -> int:
        return 0

    def growth_rows(self, needed: int, *, bucket: int | None = None) -> int:
        if needed <= self.capacity:
            return self.capacity
        b = self.capacity_bucket if bucket is None else int(bucket)
        if b > 0:
            return ((needed + b - 1) // b) * b
        return ((needed + 255) // 256) * 256

    def growth_bytes(self, rows: int) -> tuple[int, int]:
        return (rows * 1024, self.capacity * 1024)

    def ensure_capacity(self, needed: int) -> bool:
        if needed > self.dense_capacity:
            self.dense_capacity = ((needed + 255) // 256) * 256
        if needed <= self.capacity:
            return False
        self.capacity = self.growth_rows(needed)
        return True


def _make_stub_bank(entry: _FakeQsaEntry, *, base_offset: int, growth_tokens: int) -> gb.CompiledVerifyBank:
    bank = gb.CompiledVerifyBank.__new__(gb.CompiledVerifyBank)
    bank.capacity_plan = None
    bank.fixed_m4_capacity_bucket = entry.capacity_bucket
    bank.stats = {"fixed_m4_capacity_transitions": 0, "fixed_m4_route_transitions": 0}
    bank._program_hosts = {}
    bank._clear_shadow_leaf_refs = lambda: None
    bank._held_state_refs = []
    bank._ensure_shadow = lambda _cache: None
    bank._verify_key = lambda *a, **kw: ("k",)
    bank._verify_program = lambda *a, **kw: (lambda *xs: xs)
    bank.flush_deferred_gdn = lambda _cache: None
    bank._fixed_m4_dispatch = {
        "base_offset": base_offset,
        "capacity": entry.capacity,
        "dense_capacity": entry.dense_capacity,
        "capacity_bucket": entry.capacity_bucket,
        "planned_capacity_bucket": entry.capacity_bucket,
        "growth_tokens": growth_tokens,
        "capacity_limit": base_offset + 32768 + 4,
        "hidden_variant": "post_norm",
        "read_plan": None,
        "qsa_entries": [entry],
        "route_transition_at": None,
        "deferred_gdn": True,
    }
    return bank


def test_reserve_fixed_m4_window_stays_in_32k_bucket_for_26k_plus_4913() -> None:
    """Reproduces exact Stage 1 26K turn (pt=26149, ct=4913 -> 31062 <= 32768)."""
    entry = _FakeQsaEntry(capacity=32768, dense_capacity=27392, bucket=8192, fixed_rows_gather=True)
    bank = _make_stub_bank(entry, base_offset=26149, growth_tokens=2048)

    for committed in range(0, 4914, 128):
        bank.reserve_fixed_m4_window([], committed_count=committed, window_tokens=9, for_deferred_m4=True)

    assert entry.capacity == 32768
    assert entry.dense_capacity == 32768
    assert bank.stats["fixed_m4_capacity_transitions"] == 0
    # Once decode truly crosses 32,768, it grows cleanly to 40,960 (1 bucket).
    bank.reserve_fixed_m4_window([], committed_count=32768 - 26149, window_tokens=4, for_deferred_m4=True)
    assert entry.capacity == 40960
    assert bank.stats["fixed_m4_capacity_transitions"] == 1


def test_reserve_fixed_m4_window_does_not_clamp_dense_lane() -> None:
    """Non-rows-gather (dense) lane retains its original growth formula."""
    entry = _FakeQsaEntry(capacity=2048, dense_capacity=1536, bucket=0, fixed_rows_gather=False)
    bank = _make_stub_bank(entry, base_offset=1024, growth_tokens=1024)
    bank.reserve_fixed_m4_window([], committed_count=512, window_tokens=4, for_deferred_m4=True)
    assert entry.capacity == 2560
    assert bank.stats["fixed_m4_capacity_transitions"] == 1


def _make_real_4092_qsa_entry(*, dense_capacity: int = 3572, rows_gather: bool = False) -> gb.TensorOffsetQSACache:
    keys = mx.zeros((1, 1, 4092, 4), dtype=mx.float16)
    values = mx.zeros((1, 1, 4092, 4), dtype=mx.float16)
    raw_keys = mx.zeros((1, 4092, 4), dtype=mx.float16)
    pooled = mx.zeros((1, 4092 // 4, 4), dtype=mx.float16)
    offset = mx.array([500], dtype=mx.int32)
    mx.eval(keys, values, raw_keys, pooled, offset)
    kv = SimpleNamespace(
        keys=keys,
        values=values,
        step=256,
        offset=offset,
        _granted=True,
        growth_after_grant=False,
    )
    return gb.TensorOffsetQSACache(
        kv=kv,
        raw_keys=raw_keys,
        pooled=pooled,
        compress_ratio=4,
        rows_gather=rows_gather,
        rows_gather_kv_m4=object(),
        rows_gather_enabled=True,
        rows_gather_min_context=2048,
        capacity_bucket=8192,
        dense_bucket=1024,
        dense_capacity=dense_capacity,
        indexer_budget=2048,
    )


def test_reserve_fixed_m4_window_4092_dense_ceiling_clamps_and_grows() -> None:
    """P1-1 regression: non-256-aligned 4092-row bank promoted to fixed_rows_gather
    must clamp dense_capacity <= capacity (4092, not 4096) and grow on rows 4093..4096."""
    # Direct ensure_capacity checks on non-256-aligned physical capacity (4092 % 256 == 252).
    direct = _make_real_4092_qsa_entry(dense_capacity=3572, rows_gather=True)
    assert direct.ensure_capacity(3844) is False
    assert direct.capacity == 4092
    assert direct.dense_capacity == 4092
    assert direct.ensure_capacity(4092) is False
    assert direct.capacity == 4092
    assert direct.dense_capacity == 4092

    # Full default M5 Max repro: offset=500, dense ceiling 4092, activate_rows_gather at 2048.
    entry = _make_real_4092_qsa_entry(dense_capacity=3572, rows_gather=False)
    bank = _make_stub_bank(entry, base_offset=500, growth_tokens=4096)
    bank._fixed_m4_dispatch["route_transition_at"] = 2048

    bank.reserve_fixed_m4_window([], committed_count=1548, window_tokens=4, for_deferred_m4=True)
    assert entry.fixed_rows_gather is True
    assert entry.capacity == 4092
    assert entry.dense_capacity == 3572
    assert bank.stats["fixed_m4_route_transitions"] == 1
    assert bank.stats["fixed_m4_capacity_transitions"] == 0

    # pos=3569 (required_end=3573): clamped to physical_capacity=4092 without overflowing to 4096.
    bank.reserve_fixed_m4_window([], committed_count=3069, window_tokens=4, for_deferred_m4=True)
    assert entry.capacity == 4092
    assert entry.dense_capacity == 4092
    assert bank._fixed_m4_dispatch["dense_capacity"] == 4092
    assert int(entry.raw_keys.shape[1]) == 4092
    assert int(entry.kv.keys.shape[2]) == 4092
    assert int(entry.pooled.shape[1]) == 1023
    assert entry.attention_capacity(1) == 4092
    k_view, v_view = entry.attention_kv(entry.kv.keys, entry.kv.values, 1)
    assert int(k_view.shape[2]) == 4092 and int(v_view.shape[2]) == 4092
    assert int(entry.selector_pooled(entry.pooled, 1).shape[1]) == 1023
    assert bank.stats["fixed_m4_capacity_transitions"] == 0

    # Exact physical ceiling required_end=4092 (offset=1016 / pos=4088): stays at 4092.
    bank.reserve_fixed_m4_window([], committed_count=3588, window_tokens=4, for_deferred_m4=True)
    assert entry.capacity == 4092
    assert entry.dense_capacity == 4092
    assert bank.stats["fixed_m4_capacity_transitions"] == 0

    # Every boundary row 4093..4096 MUST trigger real growth to 8192 (dense_capacity <= capacity).
    for req_end in (4093, 4094, 4095, 4096):
        e = _make_real_4092_qsa_entry(dense_capacity=4092, rows_gather=True)
        b = _make_stub_bank(e, base_offset=500, growth_tokens=4096)
        b.reserve_fixed_m4_window(
            [], committed_count=req_end - 4 - 500, window_tokens=4, for_deferred_m4=True
        )
        assert e.capacity == 8192, f"req_end={req_end}"
        assert e.dense_capacity == 8192, f"req_end={req_end}"
        assert e.dense_capacity <= e.capacity, f"req_end={req_end}"
        assert b._fixed_m4_dispatch["dense_capacity"] == 8192, f"req_end={req_end}"
        assert int(e.raw_keys.shape[1]) == 8192
        assert int(e.kv.keys.shape[2]) == 8192
        assert int(e.pooled.shape[1]) == 2048
        assert b.stats["fixed_m4_capacity_transitions"] == 1


# ---------------------------------------------------------------------------
# 3. qwen4_round_program.py: split=128 CB streaming + SSD fail-closed guard
# ---------------------------------------------------------------------------


def test_qwen4_round_split_defaults_128_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(qrp.ROUND_SPLIT_ENV, raising=False)
    assert qrp._resolve_round_split() == 128
    rt_default = SimpleNamespace()
    assert qrp.round_site(rt_default)._split == 128

    monkeypatch.setenv(qrp.ROUND_SPLIT_ENV, "0")
    assert qrp._resolve_round_split() == 0
    rt_zero = SimpleNamespace()
    assert qrp.round_site(rt_zero)._split == 0

    monkeypatch.setenv(qrp.ROUND_SPLIT_ENV, "256")
    assert qrp._resolve_round_split() == 256

    for bad in ("-1", "abc", str(0x80000000)):
        monkeypatch.setenv(qrp.ROUND_SPLIT_ENV, bad)
        assert qrp._resolve_round_split() == 128


def test_prepare_fixed_m4_round_verify_keeps_host_aux_required_for_ssd_sidecar() -> None:
    bank = gb.CompiledVerifyBank.__new__(gb.CompiledVerifyBank)
    bank.parity = False
    bank.parity2 = False
    bank._prepare_compiled_aux = lambda *_a, **_kw: None
    bank._fixed_m4_dispatch = {
        "parity2": False,
        "aux_route": "staged_sidecar",
        "aux_inputs": "host_ledger",
    }
    plan, reason = bank.prepare_fixed_m4_round_verify([], width=4, committed_count=0, exact=False)
    assert plan is None
    assert reason == "host_aux_required"


# ---------------------------------------------------------------------------
# 4. metal_topk_logprobs.py: persistent operand pinning stops slot-2 refusal
# ---------------------------------------------------------------------------


def test_metal_topk_buffers_pinned_in_persistent_operands_and_cross_site_stable() -> None:
    """Reproduces slot 2 ('bytes', b'\\xf89\\xcc\\xb4\\x9aR\\x8e\\x15', 0) vs ('pinned', ...)."""
    assert mx.metal.is_available()
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        site_mod.load_early()
        assert engine_runtime.available()

        params = mtk._params_array(1.0)
        meta = mtk._meta_array(512, 4, 20)
        expected_digest = hashlib.blake2b(struct.pack("<4f", 1.0, 1.0, 0.0, 0.0), digest_size=8).digest()
        assert expected_digest == b"\xf89\xcc\xb4\x9aR\x8e\x15"

        persisted_ids = {id(a) for a in sites_mod.persistent_operands()}
        assert id(params) in persisted_ids
        assert id(meta) in persisted_ids

        @mx.compile
        def verify_fn(logits):
            return mtk.fused_topk_logprobs_with_logits(logits, 20, temperature=1.0)

        v_site = site_mod.ReplaySite("w1_mtp.verify_topk", settle_copies=True)
        v_site.pin_before_each_recording(sites_mod.persistent_operands)

        rng = np.random.default_rng(42)
        ref_logits = mx.array(rng.standard_normal((3, 512)).astype(np.float16))
        mx.eval(ref_logits)

        # 2 warm calls, recording #1, simulate another site pinning params directly,
        # recording #2, verify check, native replay.
        native_outs = None
        for i in range(6):
            x = mx.array(rng.standard_normal((3, 512)).astype(np.float16)) if i < 5 else ref_logits
            mx.eval(x)
            if i == 3:
                engine_runtime.engine().pin([params, meta])
            tk = v_site.begin(("topk",), [x])
            if tk.native:
                native_outs = list(tk.outputs)
            else:
                outs = list(verify_fn(x))
                mx.eval(*outs)
                tk.finish(outs)

        rep = v_site.report()
        assert rep.get("programs_refused", {}) == {}, rep
        assert rep.get("programs_live", 0) == 1, rep
        assert native_outs is not None

        eager_ids, eager_lp, eager_vals = mtk.fused_topk_logprobs_with_logits(ref_logits, 20, temperature=1.0)
        mx.eval(eager_ids, eager_lp, eager_vals)
        np.testing.assert_array_equal(np.asarray(native_outs[0]), np.asarray(eager_ids))
        np.testing.assert_array_equal(np.asarray(native_outs[1]), np.asarray(eager_lp))
        np.testing.assert_array_equal(np.asarray(native_outs[2]), np.asarray(eager_vals))
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 5. generation.py: prefill_native_pct & _prefill_forwards schema parity
# ---------------------------------------------------------------------------


def test_prefill_native_steps_resolution_and_health_accumulator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sites_mod.reset_prefill_steps()
    # Zero total -> 0 steps, pct is None.
    assert gen._resolve_prefill_native_steps(0) == 0
    pf_pct, _, _, _ = gen._compute_stage_native_pcts(
        prefill_native_steps=0,
        prefill_total_steps=0,
        draft_native_rounds=0,
        draft_total_rounds=0,
        verify_native_rounds=0,
        verify_total_rounds=0,
    )
    assert pf_pct is None

    # Exact per-chunk recorded count (5 of 7 chunks engaged custom Metal kernels).
    assert gen._resolve_prefill_native_steps(7, recorded_native=5) == 5
    pf_pct_partial, _, _, _ = gen._compute_stage_native_pcts(
        prefill_native_steps=5,
        prefill_total_steps=7,
        draft_native_rounds=10,
        draft_total_rounds=10,
        verify_native_rounds=10,
        verify_total_rounds=10,
    )
    assert pf_pct_partial == pytest.approx(71.43)

    # Zero custom kernels fired on non-empty prefill -> honest 0 / 0.0% (never null or 100%).
    assert gen._resolve_prefill_native_steps(3, recorded_native=0) == 0
    assert gen._resolve_prefill_native_steps(3, prefill_routes={"gdn_wide_recurrence": {"calls": 0, "fallbacks": 10}}) == 0

    # Aggregate fallback ratio via fake kernel module.
    fake_mod = SimpleNamespace(stats=lambda: {"calls": 210, "fallbacks": 30})
    monkeypatch.setitem(sys.modules, "mtplx.kernels.gdn_recurrence_wide", fake_mod)
    before = gen._snapshot_prefill_custom_kernels()
    fake_mod.stats = lambda: {"calls": 420, "fallbacks": 60}  # delta: 210 calls, 30 fallbacks
    assert gen._resolve_prefill_native_steps(8, custom_before=before) == 7

    # Pure custom kernel calls (0 fallbacks) -> full chunk coverage.
    before2 = gen._snapshot_prefill_custom_kernels()
    fake_mod.stats = lambda: {"calls": 480, "fallbacks": 60}
    assert gen._resolve_prefill_native_steps(2, custom_before=before2) == 2

    # The split kernel handed a chunk back to its direct Metal implementation.
    flash = {"direct_calls": 0, "split_fallbacks": 0}
    monkeypatch.setitem(sys.modules, "mtplx.kernels.qsa_prefill_flash", SimpleNamespace(stats=lambda: flash))
    start, misses = gen._snapshot_prefill_custom_kernels()
    flash.update(direct_calls=1, split_fallbacks=1)
    assert gen._snapshot_prefill_custom_kernels() == (start + 1, misses)

    # Explicit override wins and clamps.
    assert gen._resolve_prefill_native_steps(4, explicit_native=99) == 4

    # Process accumulator populates engine.sites /health summary.
    gen._record_process_prefill_steps(5, 7)
    assert sites_mod.prefill_step_totals() == (5, 7)
    agg = sites_mod.aggregate_stage_counts()
    assert agg["prefill_native_steps"] == 5
    assert agg["prefill_total_steps"] == 7
    assert agg["prefill_native_pct"] == pytest.approx(71.4286, abs=1e-3)
    sites_mod.reset_prefill_steps()


def test_prefill_forwards_keeps_exact_three_key_schema() -> None:
    saved = list(gen._PREFILL_CHUNK_RECORDS)
    try:
        gen._PREFILL_CHUNK_RECORDS.clear()
        gen._record_prefill_chunk(
            start=0.0, end=512.0, wall_s=0.1234, ple_gather_s=0.01, native_kernel=1.0
        )
        assert gen._prefill_forwards() == {
            "rows": [512],
            "wall_s": [0.1234],
            "ngram_wait_s": [0.01],
        }
    finally:
        gen._PREFILL_CHUNK_RECORDS[:] = saved


def test_block_draft_prefill_native_pct_wired_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import mtplx.block_draft as bd_pkg
    from mtplx.sampling import SamplerConfig

    sites_mod.reset_prefill_steps()
    bd_dir = tmp_path / "bd"
    bd_dir.mkdir()
    (bd_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: bd_dir)
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace())

    calls_counter = {"calls": 10, "fallbacks": 0}
    fake_mod = SimpleNamespace(stats=lambda: dict(calls_counter))
    monkeypatch.setitem(sys.modules, "mtplx.kernels.gdn_recurrence_wide", fake_mod)

    def _fake_bd(*_a, **_kw):
        calls_counter["calls"] += 60  # simulate 2 prefill chunks hitting custom GDN kernel
        return SimpleNamespace(
            tokens=[1, 2],
            text="ok",
            finish_reason="stop",
            generated_tokens=2,
            prompt_tokens=64,
            prefill_s=0.01,
            decode_s=0.02,
            total_s=0.03,
            ttft_s=0.01,
            propose_s=0.0,
            verify_s=0.02,
            commit_s=0.0,
            rounds=4,
            accepted_drafts=6,
            accepted_histogram=[0, 2, 2, 0],
            block_size=4,
            head="full",
            quant_bits=4,
            tokens_per_round=2.5,
            accepted_per_round=1.5,
            propose_ms_per_round=0.0,
            verify_ms_per_round=5.0,
            commit_ms_per_round=0.0,
            native_propose_rounds=4,
            compiled_propose_rounds=0,
            eager_propose_rounds=0,
            native_verify_rounds=4,
            compiled_verify_rounds=0,
            eager_verify_rounds=0,
            exactness_class="smode_std",
            vision_active=False,
            rope_delta=None,
            smode_receipt={},
            extra={
                "prefill_native_steps": None,
                "prefill_total_steps": 2,
                "qsa_kv_int8_active": True,
            },
        )

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_bd)
    rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    out = gen._maybe_generate_block_draft(
        rt,
        list(range(64)),
        mode="mtp",
        max_tokens=8,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        speculation_mode="block-drafter",
    )
    assert out is not None
    assert out.stats.prefill_native_steps == 2
    assert out.stats.prefill_total_steps == 2
    assert out.stats.prefill_native_pct == pytest.approx(100.0)
    assert out.stats.v3_runtime_receipt["prefill_native_pct"] == pytest.approx(100.0)
    assert out.stats.compiled_verify_admission["block_drafter"]["qsa_kv_int8_active"] is True
    assert sites_mod.prefill_step_totals() == (2, 2)
    sites_mod.reset_prefill_steps()


def test_e2e_tiny_mtpk_t0_and_t1_parity_prefill_pct_and_draft_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny synthetic Qwen4 E2E: T=0 bit-exact, T=1.0 exact sampled parity,
    non-null prefill_native_pct on cold prefill, draft_site_lifecycle populated,
    and qwen4.round split=128 streamed CBs bit-identical to split=0 and 2-CB."""
    from tests.engine import e2e_tiny

    assert mx.metal.is_available()
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    sites_mod.reset_prefill_steps()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        site_mod.load_early()
        assert e2e_tiny.real_engine_available()
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_VERIFY", "1")
        monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM", "1")
        monkeypatch.setenv("MTPLX_QWEN4_MTP_ADVANCE", "1")
        monkeypatch.setenv("MTPLX_QWEN4_DEFERRED_GDN_COMMIT", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")

        # 1) 2-CB greedy (T=0) on a chunked cold prompt + receipt checks.
        monkeypatch.setenv("MTPLX_QWEN4_ROUND_PROGRAM", "0")
        monkeypatch.setattr(gen, "_sustained_prefill_enabled", lambda: True)
        monkeypatch.setattr(gen, "_prefill_chunk_size", lambda: 8)
        chunked_ids = (list(e2e_tiny.TEXT_IDS) * 2)[:24]
        ref_t0 = e2e_tiny.generate(
            pack, rt, monkeypatch, ids=chunked_ids,
            sampler=e2e_tiny.GREEDY, max_tokens=20, seed=e2e_tiny.SEED,
            speculative_depth=2,
        )
        assert ref_t0.stats.prefill_total_steps >= 2
        assert ref_t0.stats.prefill_native_steps is not None
        assert 0 <= ref_t0.stats.prefill_native_steps <= ref_t0.stats.prefill_total_steps
        assert ref_t0.stats.prefill_native_pct is not None
        assert ref_t0.stats.v3_runtime_receipt["prefill_native_pct"] == ref_t0.stats.prefill_native_pct
        assert sites_mod.prefill_step_totals()[1] >= ref_t0.stats.prefill_total_steps
        cv = ref_t0.stats.graphbank["compiled_verify"]
        assert "qwen4_draft_program" in cv
        assert "native_engine" in cv["qwen4_draft_program"]
        if ref_t0.stats.decline_counters.get("qwen4_draft_non_native", 0) > 0:
            assert ref_t0.stats.v3_runtime_receipt.get("draft_site_lifecycle")

        # 2) 2-CB sampled (T=1.0) vs qwen4.round split=128 (exact parity).
        ref_t1 = e2e_tiny.generate(
            pack, rt, monkeypatch, ids=chunked_ids,
            sampler=e2e_tiny.NATIVE, max_tokens=20, seed=e2e_tiny.SEED,
            speculative_depth=2,
        )
        monkeypatch.setenv("MTPLX_QWEN4_ROUND_PROGRAM", "1")
        monkeypatch.delenv(qrp.ROUND_SPLIT_ENV, raising=False)
        got_t0 = e2e_tiny.generate(
            pack, rt, monkeypatch, ids=chunked_ids,
            sampler=e2e_tiny.GREEDY, max_tokens=20, seed=e2e_tiny.SEED,
            speculative_depth=2,
        )
        got_t1 = e2e_tiny.generate(
            pack, rt, monkeypatch, ids=chunked_ids,
            sampler=e2e_tiny.NATIVE, max_tokens=20, seed=e2e_tiny.SEED,
            speculative_depth=2,
        )
        assert got_t0.tokens == ref_t0.tokens
        assert got_t1.tokens == ref_t1.tokens
        rep_128 = qrp.round_site(rt).report()
        assert rep_128["native_calls"] > 0
        assert rep_128["command_buffers_per_run"] > 1.0
        assert rep_128.get("resting_calls", 0) == 0

        # 3) Fresh runtime with MTPLX_QWEN4_ROUND_SPLIT=0 stays single-CB (1.0).
        rt0, _ = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_VERIFY", "1")
        monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM", "1")
        monkeypatch.setenv("MTPLX_QWEN4_MTP_ADVANCE", "1")
        monkeypatch.setenv("MTPLX_QWEN4_DEFERRED_GDN_COMMIT", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
        monkeypatch.setenv("MTPLX_QWEN4_ROUND_PROGRAM", "1")
        monkeypatch.setenv(qrp.ROUND_SPLIT_ENV, "0")
        got_s0 = e2e_tiny.generate(
            pack, rt0, monkeypatch, ids=chunked_ids,
            sampler=e2e_tiny.GREEDY, max_tokens=20, seed=e2e_tiny.SEED,
            speculative_depth=2,
        )
        assert got_s0.tokens == ref_t0.tokens
        assert qrp.round_site(rt0).report()["command_buffers_per_run"] == 1.0
    finally:
        sites_mod.reset_prefill_steps()
        pack[3]()
        mx.set_default_device(prev_dev)
