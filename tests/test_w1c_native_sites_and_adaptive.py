"""Targeted pure-CPU unit tests for W1-C native site stability, adaptive draft,
block-drafter telemetry truthfulness, stage-3 deferred HC, and thermal pacing.

Zero real model weights, zero GPU loads, zero live thermalforge calls.
"""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from mtplx import generation as gen
from mtplx import graphbank as gb
from mtplx import qwen4_m4_stage3 as stage3
from mtplx.adaptive import ExpectedValueDepthPolicy
from mtplx.engine import site as site_mod
from mtplx.engine import sites as sites_mod
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR
from mtplx.qwen4_draft_program import Qwen4DraftChainResult
from mtplx.round_depth import RoundDepth
from mtplx.sampling import SamplerConfig


@pytest.fixture(autouse=True)
def _cpu_default_device(monkeypatch: pytest.MonkeyPatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Helpers for synthetic ProgramIR construction
# ---------------------------------------------------------------------------

_G1_COPY = "g1_copybfloat16bfloat16"


def _step(
    name: str,
    bindings: list[tuple[int, int, int, str]],
    *,
    inline: list[tuple[int, bytes]] | None = None,
    dispatch: tuple[str, tuple[int, int, int], tuple[int, int, int]] = (
        "threads",
        (4, 1, 1),
        (4, 1, 1),
    ),
    barrier_before: bool = False,
) -> StepIR:
    return StepIR(
        kernel=1,
        kernel_name=name,
        bindings=list(bindings),
        inline=list(inline or ()),
        dispatch=dispatch,
        barrier_before=barrier_before,
    )


def _make_ir(
    steps: list[StepIR],
    *,
    inputs: list[ArrayIR] | None = None,
    outputs: list[ArrayIR] | None = None,
    extra_buffers: list[BufferIR] | None = None,
) -> ProgramIR:
    buffers = [
        BufferIR(id=0, role="input", nbytes=256, index=0),
        BufferIR(id=1, role="input", nbytes=256, index=1),
        BufferIR(id=2, role="temp", nbytes=256),
        BufferIR(id=3, role="temp", nbytes=256),
        BufferIR(id=4, role="temp", nbytes=256),
        BufferIR(id=5, role="temp", nbytes=256),
        BufferIR(id=6, role="temp", nbytes=256),
        BufferIR(id=7, role="temp", nbytes=256),
        *(extra_buffers or ()),
    ]
    in_arrs = (
        inputs
        if inputs is not None
        else [
            ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
            ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
        ]
    )
    out_arrs = outputs if outputs is not None else []
    return ProgramIR(name="verify", buffers=buffers, steps=steps, inputs=in_arrs, outputs=out_arrs)


# ---------------------------------------------------------------------------
# 1. sites.py: cross-site pin race fix (hc_verify_read sigmoid & mixer row)
# ---------------------------------------------------------------------------


def test_persistent_operands_and_module_weights_pin_hc_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels import hc_verify_read

    sig_arr = mx.zeros((8,), dtype=mx.float16)
    mixer_arr = mx.ones((8,), dtype=mx.float16)
    state_copy = dict(hc_verify_read._STATE)
    state_copy["sigmoid"] = sig_arr
    state_copy["_mtplx_hc_mixer_row"] = mixer_arr
    monkeypatch.setattr(hc_verify_read, "_STATE", state_copy)

    ops = sites_mod.persistent_operands()
    ids = [id(x) for x in ops]
    assert id(sig_arr) in ids
    assert id(mixer_arr) in ids
    assert len(ids) == len(set(ids))

    # When uninitialized (None), persistent_operands omits them cleanly.
    monkeypatch.setattr(hc_verify_read, "_STATE", {"sigmoid": None})
    ops_empty = sites_mod.persistent_operands()
    assert all(x is not None for x in ops_empty)
    assert id(sig_arr) not in {id(x) for x in ops_empty}

    # module_weights picks up submodule _mtplx_hc_mixer_row.
    class _MixerSub(nn.Module):
        def __init__(self, table: mx.array):
            super().__init__()
            self.w = mx.zeros((4,), dtype=mx.float16)
            object.__setattr__(self, "_mtplx_hc_mixer_row", table)

    class _Root(nn.Module):
        def __init__(self, table: mx.array):
            super().__init__()
            self.hyper_connection_mixer = _MixerSub(table)

    root = _Root(mixer_arr)
    weights = sites_mod.module_weights(root)
    weight_ids = [id(x) for x in weights]
    assert id(mixer_arr) in weight_ids
    assert len(weight_ids) == len(set(weight_ids))


def test_verify_site_pins_sigmoid_before_first_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduces the cross-site pin race: verify_site must pin sigmoid BEFORE
    recording #1 so another site pinning it later cannot flip slot 3 from
    ('bytes', ...) to ('pinned', slot, 0)."""
    from mtplx.kernels import hc_verify_read

    sig_arr = mx.arange(8, dtype=mx.float16)
    monkeypatch.setattr(hc_verify_read, "_STATE", {**hc_verify_read._STATE, "sigmoid": sig_arr})

    pinned_order: list[int] = []

    class _FakeEngine:
        def pin(self, arr: Any) -> int:
            pinned_order.append(id(arr))
            return len(pinned_order)

    class _Owner:
        model = None

    owner = _Owner()
    site = sites_mod.site_for(
        owner,
        "_test_verify_site",
        "qwen4.verify.test",
        weights=lambda _o: [],
        pin_operands=True,
    )
    # Invoke the registered before-each-recording hook directly (no Metal recording).
    eng = _FakeEngine()
    for cb in site._pin_live:
        for arr in cb():
            eng.pin(arr)
    assert id(sig_arr) in pinned_order


# ---------------------------------------------------------------------------
# 2. site.py: two-sided copies_only, recycled temp buffers, same_layout guard
# ---------------------------------------------------------------------------


def test_copies_only_786_vs_789_two_sided_transient_copies() -> None:
    """786 launches (785 non-copy + 1 transient copy at layer 5) vs 789 launches
    (785 non-copy + 4 transient copies at layers 2, 10, 20, 30) settle as one program."""
    n_base = 785
    steps_a: list[StepIR] = []
    steps_b: list[StepIR] = []
    for i in range(n_base):
        name = f"k_layer_{i}"
        if i == 5:
            steps_a.append(_step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]))
            steps_a.append(_step(name, [(0, 2, 0, "r"), (1, 3, 0, "w")]))
        else:
            steps_a.append(_step(name, [(0, 0, 0, "r"), (1, 3, 0, "w")]))

        if i in (2, 10, 20, 30):
            dst = 2 + (i % 4)
            steps_b.append(_step(_G1_COPY, [(0, 0, 0, "r"), (1, dst, 0, "w")]))
            steps_b.append(_step(name, [(0, dst, 0, "r"), (1, 6, 0, "w")]))
        else:
            steps_b.append(_step(name, [(0, 0, 0, "r"), (1, 6, 0, "w")]))

    assert len(steps_a) == 786
    assert len(steps_b) == 789
    ir_a = _make_ir(steps_a, outputs=[ArrayIR(buffer=3, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16")])
    ir_b = _make_ir(steps_b, outputs=[ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16")])
    assert site_mod.copies_only(ir_a, ir_b) is True
    assert site_mod.copies_only(ir_b, ir_a) is True

    pair = site_mod.without_copies_pair(ir_a, ir_b)
    assert pair is not None
    assert len(pair[0].steps) == n_base
    assert len(pair[1].steps) == n_base

    # ReplaySite._one_program settles 789 -> 786 immediately with zero rechecks/rests.
    rs = site_mod.ReplaySite("qwen4.verify.settle_test", settle_copies=True)
    entry = site_mod._Entry("test789")
    entry.ir = ir_b
    verdict = rs._one_program(entry, ir_a)
    assert verdict == "shorter_settled"
    assert entry.checks_left == 2
    assert rs.counters["copies_settled"] == 1
    assert rs.counters["rechecks"] == 0
    assert rs.counters["rests"] == 0


def test_copies_only_invalidates_recycled_temp_buffer_alias() -> None:
    """When MLX recycles a copy's destination temp buffer for an unrelated later
    write, moved[dst] must be cleared so it is not rewritten as a write to input 0."""
    shorter = _make_ir(
        [
            _step("k_read", [(0, 0, 0, "r"), (1, 4, 0, "w")]),
            _step("k_unrelated", [(0, 4, 0, "r"), (1, 5, 0, "w")]),
            _step("k_consume", [(0, 5, 0, "r"), (1, 6, 0, "w")]),
        ],
        outputs=[ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16")],
    )
    # Longer copies input 0 -> temp 2, reads temp 2, then allocator recycles temp 2
    # as the destination of k_unrelated and feeds temp 2 to k_consume.
    longer = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_read", [(0, 2, 0, "r"), (1, 4, 0, "w")]),
            _step("k_unrelated", [(0, 4, 0, "r"), (1, 2, 0, "w")]),
            _step("k_consume", [(0, 2, 0, "r"), (1, 6, 0, "w")]),
        ],
        outputs=[ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16")],
    )
    assert site_mod.copies_only(shorter, longer) is True

    # Genuine divergence after recycle: longer reads overwritten temp 2 while
    # shorter reads original input 0 -> must reject!
    divergent_shorter = _make_ir(
        [
            _step("k_read", [(0, 0, 0, "r"), (1, 4, 0, "w")]),
            _step("k_unrelated", [(0, 4, 0, "r"), (1, 5, 0, "w")]),
            _step("k_consume", [(0, 0, 0, "r"), (1, 6, 0, "w")]),
        ],
        outputs=[ArrayIR(buffer=6, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16")],
    )
    assert site_mod.copies_only(divergent_shorter, longer) is False

    # Mutating source buffer input 0 directly invalidates earlier copy alias temp 2.
    src_mut_shorter = _make_ir(
        [
            _step("k_mut", [(0, 0, 0, "w")]),
            _step("k_use", [(0, 0, 0, "r"), (1, 6, 0, "w")]),
        ],
    )
    src_mut_longer = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_mut", [(0, 0, 0, "w")]),
            _step("k_use", [(0, 2, 0, "r"), (1, 6, 0, "w")]),
        ],
    )
    assert site_mod.copies_only(src_mut_shorter, src_mut_longer) is False


def test_copies_only_rejects_genuine_divergence_and_handles_same_slot_copies() -> None:
    # Two-sided transient copies at the exact same slot (different sources) settle.
    ir_a = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_pair", [(0, 2, 0, "r"), (1, 1, 0, "r"), (2, 4, 0, "w")]),
        ]
    )
    ir_b = _make_ir(
        [
            _step(_G1_COPY, [(0, 1, 0, "r"), (1, 3, 0, "w")]),
            _step("k_pair", [(0, 0, 0, "r"), (1, 3, 0, "r"), (2, 4, 0, "w")]),
        ]
    )
    assert site_mod.copies_only(ir_a, ir_b) is True

    # Extra non-copy kernel must reject.
    ir_extra = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_surprise", [(0, 2, 0, "r"), (1, 3, 0, "w")]),
            _step("k_pair", [(0, 3, 0, "r"), (1, 1, 0, "r"), (2, 4, 0, "w")]),
        ]
    )
    assert site_mod.copies_only(ir_a, ir_extra) is False

    # Same-length matched copy kernels with differing inline bytes must reject.
    c_a = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")], inline=[(2, b"\x01\x00\x00\x00")]),
            _step("k_end", [(0, 2, 0, "r")]),
        ]
    )
    c_b = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")], inline=[(2, b"\x02\x00\x00\x00")]),
            _step("k_end", [(0, 2, 0, "r")]),
        ]
    )
    assert site_mod.copies_only(c_a, c_b) is False

    # In-place input write offset mismatch must still reject.
    upd_short = _make_ir([_step("k_upd", [(0, 0, 4, "w")])])
    upd_good = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_upd", [(0, 2, 4, "w")]),
        ]
    )
    upd_bad = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_upd", [(0, 2, 8, "w")]),
        ]
    )
    assert site_mod.copies_only(upd_short, upd_good) is True
    assert site_mod.copies_only(upd_short, upd_bad) is False


def test_copies_only_same_layout_guard_extent1_strides() -> None:
    in_a = [
        ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(32, 1), dtype="bfloat16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
    ]
    in_b = [
        ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(64, 1), dtype="bfloat16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
    ]
    # 4-byte inline stride word cannot be filtered by 8-byte _free_strides check.
    ir_a = _make_ir(
        [_step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")], inline=[(2, b"\x20\x00\x00\x00")])],
        inputs=in_a,
    )
    ir_b = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_op", [(0, 2, 0, "r"), (1, 4, 0, "w")], inline=[(2, b"\x40\x00\x00\x00")]),
        ],
        inputs=in_b,
    )
    # Same layout forced True -> rejected on inline bytes.
    assert site_mod.copies_only(ir_a, ir_b, same_layout=True) is False
    # Auto-detected extent-1 stride diff -> allowed (matching _one_program line 2377).
    assert site_mod.copies_only(ir_a, ir_b) is True

    # Real non-unit stride mismatch must still reject even when input_layout differs.
    in_bad = [
        ArrayIR(buffer=0, offset=0, shape=(2, 16), strides=(32, 2), dtype="bfloat16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
    ]
    ir_bad = _make_ir(ir_b.steps, inputs=in_bad)
    assert site_mod.copies_only(ir_a, ir_bad) is False

    rs = site_mod.ReplaySite("qwen4.verify.layout_test", settle_copies=True)
    entry = site_mod._Entry("testlayout")
    entry.ir = ir_a
    assert rs._one_program(entry, ir_b) == "same"
    assert rs.counters["copies_settled"] == 1
    assert rs.counters["stability_not_comparable"] == 1


# ---------------------------------------------------------------------------
# 3. graphbank.py: dense_bucketed_ok admits width == 9
# ---------------------------------------------------------------------------


def test_dense_bucketed_copy_window_admits_width_9(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(gb._FIXED_M4_LANE, "retired", None)
    monkeypatch.setitem(gb._FIXED_M4_LANE, "proven", True)
    monkeypatch.setitem(gb._FIXED_M4_COPY_WINDOWS, "retired", None)

    entry = SimpleNamespace(fixed_rows_gather=False, capacity_bucket=8192, dense_bucket=1024)
    bank = object.__new__(gb.CompiledVerifyBank)
    bank._fixed_m4_dispatch = {
        "qsa_entries": [entry],
        "capacity_bucket": 8192,
    }
    for w in (2, 4, 8, 9):
        assert bank.fixed_m4_copy_window_refusal(w) is None
    assert bank.fixed_m4_copy_window_refusal(10) == "capacity_not_bucketed"

    entry.dense_bucket = 0
    assert bank.fixed_m4_copy_window_refusal(9) == "capacity_not_bucketed"
    assert bank.fixed_m4_copy_window_refusal(4) == "capacity_not_bucketed"


# ---------------------------------------------------------------------------
# 4. qwen4_m4_stage3.py: deferred HC forwarding & M=1 gate
# ---------------------------------------------------------------------------


def test_stage3_decoder_layer_deferred_combine_and_m1_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx.kernels import moe_grouped_verify
    from mtplx.models import qwen4_exp

    assert stage3._M4PairedRoutedGluResidualTailDecoderLayer._supports_deferred_combine is True
    assert stage3._M4RoutedDownResidualTailDecoderLayer._supports_deferred_combine is True
    assert stage3._DraftRowDecoderLayer._supports_deferred_combine is True

    # Build a minimal instance bypassing full weight allocation.
    cls = stage3._M4PairedRoutedGluResidualTailDecoderLayer
    layer = cls.__new__(cls)
    nn.Module.__init__(layer)
    layer.is_linear = False
    layer.mlp = SimpleNamespace(_mtplx_moe_grouped_verify=(1, 2, 3, 4), _mtplx_moe_grouped_down_mode="auto")

    seen_pending: list[Any] = []
    seen_super: list[tuple[Any, bool]] = []
    seen_grouped: list[tuple[int, bool]] = []

    def _attn_hc(h, pending=None):
        seen_pending.append(pending)
        return h, h, h

    def _mlp_hc(h, pending=None):
        return h, h, h

    layer.attn_hyper_connection = _attn_hc
    layer.mlp_hyper_connection = _mlp_hc
    layer.self_attn = lambda x, _c: x

    monkeypatch.setattr(moe_grouped_verify, "serves", lambda _m, rows, _dt: rows in (1, 4))

    def _fake_grouped_forward(_mlp, mixed, hyper=None, inject=None, *, down_mode="auto"):
        rows = int(mixed.size // mixed.shape[-1])
        has_res = hyper is not None and inject is not None
        seen_grouped.append((rows, has_res))
        return mixed

    monkeypatch.setattr(moe_grouped_verify, "forward", _fake_grouped_forward)
    monkeypatch.setattr(
        qwen4_exp.DecoderLayer,
        "__call__",
        lambda self, h, *, input_ids, ssm_mask, cache, tap_prev_out=None, pending=None, defer_combine=False: (
            seen_super.append((pending, defer_combine)),
            (h, (h, h)) if defer_combine else h,
        )[1],
    )

    sentinel_pending = (mx.ones((1, 32, 8), dtype=mx.float16), mx.ones((1, 32, 8), dtype=mx.float16))
    # Prefill (rows=32 > 16): forwards pending & defer_combine to super().__call__.
    out_pf = layer(
        mx.zeros((1, 32, 8), dtype=mx.float16),
        input_ids=None,
        ssm_mask=None,
        cache=None,
        pending=sentinel_pending,
        defer_combine=True,
    )
    assert isinstance(out_pf, tuple) and len(out_pf) == 2
    assert seen_super == [(sentinel_pending, True)]

    # M=1 decode (rows=1): hits moe_grouped_verify both without and with defer_combine.
    p1 = (mx.ones((1, 1, 8), dtype=mx.float16), mx.ones((1, 1, 8), dtype=mx.float16))
    out_m1 = layer(
        mx.zeros((1, 1, 8), dtype=mx.float16),
        input_ids=None,
        ssm_mask=None,
        cache=None,
        pending=p1,
        defer_combine=False,
    )
    assert isinstance(out_m1, mx.array)
    out_m1_def = layer(
        mx.zeros((1, 1, 8), dtype=mx.float16),
        input_ids=None,
        ssm_mask=None,
        cache=None,
        pending=p1,
        defer_combine=True,
    )
    assert isinstance(out_m1_def, tuple) and len(out_m1_def) == 2 and out_m1_def[1] is not None
    assert seen_grouped[:2] == [(1, True), (1, False)]
    assert seen_pending[:2] == [p1, p1]

    # M=4 with defer_combine=True MUST return a valid (hyper, (block_out, inject)) tuple.
    out_m4_def = layer(
        mx.zeros((1, 4, 8), dtype=mx.float16),
        input_ids=None,
        ssm_mask=None,
        cache=None,
        pending=None,
        defer_combine=True,
    )
    assert isinstance(out_m4_def, tuple) and len(out_m4_def) == 2 and out_m4_def[1] is not None
    assert seen_grouped[-1] == (4, False)


# ---------------------------------------------------------------------------
# 5. generation.py: adaptive_depth native draft & warmup context_copy snap
# ---------------------------------------------------------------------------


class _DummyCache:
    def __init__(self) -> None:
        self.offset = 0
        self.tokens: list[int] = []

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        k = max(0, min(int(n), self.offset))
        self.offset -= k
        if k:
            del self.tokens[-k:]
        return k


class _StubRuntime:
    def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
        self.vocab = vocab
        self.hidden = hidden
        self.mtp_enabled = True
        self.backend_id = "qwen4_moe"
        self.routed_moe_lane = False
        self.model = SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe"))
        self.config = SimpleNamespace(model_type="qwen4_moe", vocab_size=vocab, hidden_size=hidden)
        self.raw_config = {"model_type": "qwen4_moe", "vocab_size": vocab, "hidden_size": hidden}
        self.contract = SimpleNamespace(concat_order="hidden_then_embed", mtp_hidden_variant="post_norm")
        self.tokenizer = SimpleNamespace(
            eos_token_id=None,
            eos_token_ids=set(),
            decode=lambda ids, **_kw: " ".join(str(int(t)) for t in ids),
        )
        self.a3b_compiled_target_prefix_factory = None
        self.a3b_whole_moe_installed = False
        self.qwen4_relaxed_draft_ties = False
        self.mtp_adapter_path = None
        self.serial_draft_calls = 0

    def make_cache(self):
        return [_DummyCache()]

    def make_mtp_cache(self):
        return [_DummyCache()]

    def _logits_for(self, tok: int) -> mx.array:
        arr = np.full((self.vocab,), -8.0, dtype=np.float32)
        arr[tok % self.vocab] = 8.0
        arr[(tok + 1) % self.vocab] = 2.0
        return mx.array(arr)

    def forward_ar(self, input_ids: mx.array, *, cache=None, return_hidden: bool = False, **_kw):
        ids = [int(x) for x in np.asarray(input_ids).reshape(-1).tolist()]
        entry = cache[0]
        rows = []
        for t in ids:
            entry.tokens.append(t)
            entry.offset += 1
            rows.append(self._logits_for((t + 1) % self.vocab))
        logits = mx.stack(rows, axis=0)[None, :, :]
        if return_hidden:
            return logits, mx.zeros((1, len(ids), self.hidden), dtype=mx.float32)
        return logits

    def forward_ar_capture(self, input_ids: mx.array, *, cache=None, return_hidden: bool = True, **kw):
        out = self.forward_ar(input_ids, cache=cache, return_hidden=return_hidden, **kw)
        if return_hidden:
            return out[0], out[1], None
        return out, None

    def update_mtp_cache(self, hidden: mx.array, token_ids: mx.array, *, mtp_cache=None, **_kw):
        ids = [int(x) for x in np.asarray(token_ids).reshape(-1).tolist()]
        if mtp_cache is not None:
            mtp_cache[0].tokens.extend(ids)
            mtp_cache[0].offset += len(ids)

    def draft_mtp(self, hidden: mx.array, token_ids: mx.array, *, mtp_cache=None, **_kw):
        self.serial_draft_calls += 1
        tok = int(np.asarray(token_ids).reshape(-1)[-1])
        if mtp_cache is not None:
            mtp_cache[0].tokens.append(tok)
            mtp_cache[0].offset += 1
        return self._logits_for((tok + 1) % self.vocab)[None, None, :], hidden


def _install_fake_draft_program(
    monkeypatch: pytest.MonkeyPatch,
    *,
    vocab: int = 16,
    hidden: int = 8,
    sampled: bool,
    greedy_raw_support: bool = False,
) -> list[int]:
    from mtplx import qwen4_draft_device_chain as dc
    from mtplx import qwen4_draft_program as dp
    from mtplx.sampling import SparseDistribution

    called_depths: list[int] = []
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM", "1")
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "off")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")

    if sampled:
        monkeypatch.setattr(dc, "claim", lambda _rt, _ds: (SimpleNamespace(tag="plan", head=None), "ok"))

    class _FakeProg:
        def __init__(self, depth: int) -> None:
            self.depth = depth

        def run_chain(self, widened, token_id, mtp_cache, **_kw):
            called_depths.append(self.depth)
            tok = int(token_id)
            toks = []
            dists = []
            hids = []
            vals = []
            probs = []
            for _ in range(self.depth):
                nxt = (tok + 1) % vocab
                toks.append(nxt)
                if mtp_cache is not None:
                    mtp_cache[0].tokens.append(tok)
                    mtp_cache[0].offset += 1
                if sampled:
                    dists.append(
                        SparseDistribution(
                            token_ids=np.array([nxt, (nxt + 1) % vocab], dtype=np.int64),
                            probs=np.array([0.85, 0.15], dtype=np.float64),
                            vocab_size=vocab,
                        )
                    )
                else:
                    dists.append(None)
                vals.append([8.0, 2.0])
                probs.append([0.85, 0.15])
                hids.append(mx.zeros((1, 1, hidden), dtype=mx.float32))
                tok = nxt
            raw_support = (
                (
                    np.zeros((self.depth, 2), dtype=np.int64),
                    np.asarray(vals, dtype=np.float32),
                    np.asarray(probs, dtype=np.float64),
                )
                if (sampled or greedy_raw_support)
                else None
            )
            return Qwen4DraftChainResult(
                tokens=toks,
                distributions=dists,
                hiddens=hids,
                predicted_ids=list(toks),
                raw_support=raw_support,
                cut_at=None,
                native_used=True,
                advanced_rows=0,
            )

    monkeypatch.setattr(dp, "for_request", lambda _rt, *, depth, **_kw: _FakeProg(int(depth)))
    return called_depths


def test_adaptive_ev_base_eq_depth_skips_chain_metric_overhead(monkeypatch: pytest.MonkeyPatch) -> None:
    called_depths = _install_fake_draft_program(monkeypatch, sampled=True)
    metric_calls = 0
    orig_fn = gen._chain_draft_metrics_from_support

    def _counted(*a, **kw):
        nonlocal metric_calls
        metric_calls += 1
        return orig_fn(*a, **kw)

    monkeypatch.setattr(gen, "_chain_draft_metrics_from_support", _counted)
    rt = _StubRuntime()
    policy = ExpectedValueDepthPolicy(max_depth=2, base_depth=2)
    assert gen._adaptive_policy_can_extend(policy, 2) is False

    out = gen.generate_mtpk(
        rt,
        [1, 2, 3],
        max_tokens=8,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        speculative_depth=2,
        verify_strategy="batched",
        mtp_history_policy="committed",
        adaptive_policy=policy,
        stop_token_ids=set(),
    )
    assert metric_calls == 0
    assert rt.serial_draft_calls == 0
    assert called_depths
    assert out.stats.draft_native_pct == 100.0
    assert out.stats.sampled_draft_chain_status == "installed"


def test_adaptive_round_depth_sampled_uses_native_draft_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    called_depths = _install_fake_draft_program(monkeypatch, sampled=True)
    rt = _StubRuntime()
    # Both `rounds` and `cost` CLI policies instantiate RoundDepth.
    policy = RoundDepth(max_depth=3, min_depth=1)
    # Shorten probe sequence to exercise probe(3), probe(1), and steady-state 2-stage extension.
    policy._probes = [3, 1]

    out = gen.generate_mtpk(
        rt,
        [1, 2, 3],
        max_tokens=12,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        speculative_depth=3,
        verify_strategy="batched",
        mtp_history_policy="committed",
        adaptive_policy=policy,
        stop_token_ids=set(),
    )
    assert rt.serial_draft_calls == 0
    assert out.stats.sampled_draft_chain_status == "installed"
    assert out.stats.draft_native_pct == 100.0
    # First probe ran full depth 3 in ONE native CB, second ran depth 1 in ONE CB.
    assert called_depths[0] == 3
    assert called_depths[1] == 1


def test_adaptive_greedy_uses_native_draft_chain_ev_and_round_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) ExpectedValueDepthPolicy at T=0.0 with base_depth < max_depth (stops at 2 when EV fails).
    called_ev = _install_fake_draft_program(monkeypatch, sampled=False, greedy_raw_support=True)
    rt_ev = _StubRuntime()
    ev_policy = ExpectedValueDepthPolicy(
        max_depth=3,
        base_depth=2,
        warmup_full_depth_cycles=0,
        exploration_interval=0,
        accept_priors=(0.90, 0.80, 0.05),
        draft_cost_s=0.005,
        extra_verify_cost_s=0.006,
        baseline_tok_s=100.0,
        min_extra_accept_probability=0.5,
    )
    ev_policy._attempt_counts = [10, 10, 10]
    ev_policy._cycles_observed = 10

    out_ev = gen.generate_mtpk(
        rt_ev,
        [1, 2, 3],
        max_tokens=10,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=3,
        verify_strategy="batched",
        mtp_history_policy="committed",
        adaptive_policy=ev_policy,
        stop_token_ids=set(),
    )
    assert rt_ev.serial_draft_calls == 0
    assert out_ev.stats.draft_native_pct == 100.0
    assert all(d == 2 for d in called_ev)

    # 2) RoundDepth (`cost`/`rounds`) at T=0.0 without raw_support (stock greedy argmax output).
    called_rd = _install_fake_draft_program(monkeypatch, sampled=False, greedy_raw_support=False)
    rt_rd = _StubRuntime()
    rd_policy = RoundDepth(max_depth=3, min_depth=1)
    rd_policy._probes = [2]
    out_rd = gen.generate_mtpk(
        rt_rd,
        [1, 2, 3],
        max_tokens=10,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=3,
        verify_strategy="batched",
        mtp_history_policy="committed",
        adaptive_policy=rd_policy,
        stop_token_ids=set(),
    )
    assert rt_rd.serial_draft_calls == 0
    assert out_rd.stats.draft_native_pct == 100.0
    assert called_rd[0] == 2


def test_snap_context_copy_block_to_ladder() -> None:
    ladder = frozenset({9, 13, 17, 25})
    # Exact ladder widths preserved.
    assert len(gen._snap_context_copy_block_to_ladder(list(range(8)), ladder)) == 8
    assert len(gen._snap_context_copy_block_to_ladder(list(range(12)), ladder)) == 12
    # Truncated intermediate width snaps down to largest fitting ladder width.
    assert gen._snap_context_copy_block_to_ladder(list(range(10)), ladder) == list(range(8))
    assert gen._snap_context_copy_block_to_ladder(list(range(20)), ladder) == list(range(16))
    # Short warmup / tail below minimum ladder width (9 -> 8 draft tokens) skipped cleanly.
    assert gen._snap_context_copy_block_to_ladder(list(range(7)), ladder) == []
    assert gen._snap_context_copy_block_to_ladder(list(range(5)), ladder) == []
    assert gen._snap_context_copy_block_to_ladder(list(range(3)), ladder) == []
    # Empty compiled_widths leaves block unchanged.
    assert gen._snap_context_copy_block_to_ladder([1, 2, 3], frozenset()) == [1, 2, 3]


# ---------------------------------------------------------------------------
# 6. block_draft GenerationStats, prefill_native_pct, delta gdn_wide
# ---------------------------------------------------------------------------


def test_block_draft_generation_stats_and_extra_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    import mtplx.block_draft as bd_pkg
    from mtplx.block_draft import BlockDraftGenerationResult
    from mtplx.kernels import gdn_recurrence_wide

    fake_wide = {"calls": 360, "checks": 1, "check_failures": 0, "fallbacks": 0, "unchecked_calls": 359}
    monkeypatch.setattr(gdn_recurrence_wide, "stats", lambda: dict(fake_wide))

    def _fake_generate_block_draft(*_a, **_kw):
        fake_wide["calls"] += 30
        fake_wide["unchecked_calls"] += 30
        return BlockDraftGenerationResult(
            tokens=[10, 11, 12, 13, 14, 15],
            text="ok",
            finish_reason="stop",
            prompt_tokens=64,
            generated_tokens=6,
            ttft_s=0.05,
            prefill_s=0.04,
            decode_s=0.10,
            total_s=0.14,
            tokens_per_second=60.0,
            rounds=10,
            accepted_drafts=18,
            accepted_per_round=1.8,
            tokens_per_round=2.8,
            accepted_histogram=[1, 3, 3, 3, 0, 0, 0, 0],
            propose_ms_per_round=0.0,
            verify_ms_per_round=9.5,
            commit_ms_per_round=0.1,
            propose_s=0.0,
            verify_s=0.095,
            commit_s=0.001,
            native_propose_rounds=9,
            compiled_propose_rounds=1,
            eager_propose_rounds=0,
            native_verify_rounds=9,
            compiled_verify_rounds=1,
            eager_verify_rounds=0,
            exactness_class="smode_std",
            block_size=8,
            head="pairwise",
            quant_bits=4,
            vision_active=False,
            rope_delta=None,
            smode_receipt={"compute_mode": "smode_std"},
            extra={
                "prefill_capture_skip": {"chunks_total": 2},
                "verify_width_counts": {"4": 10},
                "fused_round_rounds": 10,
                "fused_round_native_rounds": 9,
                "round_timing_fused": True,
                "draft_group_size": 64,
                "draft_hadamard_h32": True,
                "fused_sampled_accept_rounds": 9,
                "tap_unpad_enabled": True,
                "depth_controller": {"candidates": [4, 8], "selected": 4},
                "ema_width_selector": {"ema_accept": 1.8},
            },
        )

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_generate_block_draft)
    monkeypatch.setattr(
        bd_pkg,
        "load_or_cached_block_drafter",
        lambda _rt, _path=None: SimpleNamespace(spec=SimpleNamespace(block_size=8)),
    )
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _rt: "/fake/drafter")

    rt = _StubRuntime()
    rt._mtplx_block_drafter_rt = SimpleNamespace(spec=SimpleNamespace(block_size=8))
    out = gen._maybe_generate_block_draft(
        rt,
        list(range(64)),
        mode="mtp",
        max_tokens=16,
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
    st = out.stats
    assert st.mode == "block-drafter"
    assert st.executed_speculation_mode == "block-drafter"
    assert st.drafted_tokens == 30  # 10 * (4 - 1)
    assert st.rejected_drafts == 12  # 30 - 18
    assert st.bonus_tokens == 3  # hist[3] == 3
    assert st.correction_tokens == 7  # 10 - 3
    assert st.drafted_by_depth == [10, 10, 10]
    assert st.accepted_by_depth == [9, 6, 3]
    assert sum(st.accepted_by_depth) == st.accepted_drafts
    assert st.verify_time_s == pytest.approx(0.095)
    assert st.fused_round_time_s == pytest.approx(0.095)
    assert st.prefill_total_steps == 2
    assert st.prefill_native_steps == 2
    assert st.prefill_native_pct == pytest.approx(100.0)
    assert st.v3_runtime_receipt["prefill_native_steps"] == 2
    assert st.v3_runtime_receipt["prefill_native_pct"] == pytest.approx(100.0)
    assert st.prefill_routes["gdn_wide_recurrence"]["calls"] == 30
    assert st.prefill_routes["gdn_wide_recurrence"]["checks"] == 0
    assert st.v3_runtime_receipt["prefill_routes"]["gdn_wide_recurrence"]["calls"] == 30

    bd_adm = st.compiled_verify_admission["block_drafter"]
    assert bd_adm["block_size"] == 8
    assert bd_adm["depth_candidates"] == [4, 8]
    assert bd_adm["active_block_width"] == 4
    assert bd_adm["draft_group_size"] == 64
    assert bd_adm["draft_hadamard_h32"] is True
    assert bd_adm["fused_sampled_accept_rounds"] == 9
    assert bd_adm["tap_unpad_enabled"] is True
    assert bd_adm["qsa_kv_int8_active"] is False
    assert bd_adm["depth_controller"] == {"candidates": [4, 8], "selected": 4}
    assert bd_adm["ema_width_selector"] == {"ema_accept": 1.8}

    # Mixed widths and zero-round helper invariants.
    mixed = gen._block_draft_speculative_counts(
        SimpleNamespace(rounds=10, accepted_drafts=20, block_size=8, accepted_histogram=[0, 2, 4, 2, 1, 0, 0, 1]),
        {"verify_width_counts": {"4": 6, "8": 4}},
    )
    assert mixed["drafted_tokens"] == 6 * 3 + 4 * 7
    assert mixed["rejected_drafts"] == mixed["drafted_tokens"] - 20
    assert mixed["drafted_by_depth"] == [10, 10, 10, 4, 4, 4, 4]
    assert sum(mixed["drafted_by_depth"]) == mixed["drafted_tokens"]
    assert mixed["active_block_width"] == 4
    assert mixed["depth_candidates"] == [4, 8]
    assert mixed["bonus_tokens"] + mixed["correction_tokens"] == 10

    zero = gen._block_draft_speculative_counts(
        SimpleNamespace(rounds=0, accepted_drafts=0, block_size=8, accepted_histogram=[0] * 8),
        {"verify_width_counts": {}},
    )
    assert zero["drafted_tokens"] == 0
    assert zero["rejected_drafts"] == 0
    assert zero["bonus_tokens"] == 0
    assert zero["correction_tokens"] == 0
    assert zero["drafted_by_depth"] == []
    assert zero["accepted_by_depth"] == []
    assert zero["active_block_width"] is None


def test_prefill_native_pct_none_and_gdn_wide_delta_for_ar_and_mtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx.kernels import gdn_recurrence_wide

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "off")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")

    # Pre-existing cumulative count 360 must yield per-request delta 0 when untouched.
    counter = {"calls": 360, "checks": 2, "check_failures": 0, "fallbacks": 0, "unchecked_calls": 358}
    monkeypatch.setattr(gdn_recurrence_wide, "stats", lambda: dict(counter))

    rt = _StubRuntime()
    out_ar = gen.generate_ar(rt, [1, 2, 3], max_tokens=2, sampler=SamplerConfig(temperature=0.0))
    assert out_ar.stats.prefill_total_steps == 0
    assert out_ar.stats.prefill_native_steps == 0
    assert out_ar.stats.prefill_native_pct is None
    assert out_ar.stats.v3_runtime_receipt["prefill_native_steps"] == 0
    assert out_ar.stats.v3_runtime_receipt["prefill_native_pct"] is None
    assert out_ar.stats.prefill_routes["gdn_wide_recurrence"]["calls"] == 0

    out_mtp = gen.generate_mtpk(
        rt,
        [1, 2, 3],
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=1,
        verify_strategy="batched",
        stop_token_ids=set(),
    )
    assert out_mtp.stats.prefill_total_steps == 0
    assert out_mtp.stats.prefill_native_steps == 0
    assert out_mtp.stats.prefill_native_pct is None
    assert out_mtp.stats.v3_runtime_receipt["prefill_native_steps"] == 0
    assert out_mtp.stats.v3_runtime_receipt["prefill_native_pct"] is None
    assert out_mtp.stats.prefill_routes["gdn_wide_recurrence"]["calls"] == 0

    # Explicit numeric prefill_native_steps still computes percentage truthfully.
    pf_pct, _, _, _ = gen._compute_stage_native_pcts(
        prefill_native_steps=2,
        prefill_total_steps=4,
        draft_native_rounds=0,
        draft_total_rounds=0,
        verify_native_rounds=0,
        verify_total_rounds=0,
    )
    assert pf_pct == 50.0


# ---------------------------------------------------------------------------
# 7. Thermal pacing hook (INTERFACE.md Seam 1)
# ---------------------------------------------------------------------------


def test_thermal_pacing_hook_noop_clamp_and_interruptible(monkeypatch: pytest.MonkeyPatch) -> None:
    from mtplx import overdrive

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(float(s)))

    # Default / invalid values never sleep.
    assert gen._apply_thermal_pacing_delay(None) == 0.0
    assert gen._apply_thermal_pacing_delay(lambda: 0.0) == 0.0
    assert gen._apply_thermal_pacing_delay(lambda: -10.0) == 0.0
    assert gen._apply_thermal_pacing_delay(lambda: math.nan) == 0.0
    assert gen._apply_thermal_pacing_delay(lambda: math.inf) == 0.0
    assert gen._apply_thermal_pacing_delay(lambda: (_ for _ in ()).throw(RuntimeError("boom"))) == 0.0
    assert sleeps == []

    # Values > 250 ms clamp to 250.0 ms.
    assert gen._apply_thermal_pacing_delay(lambda: 999.0) == pytest.approx(250.0)
    assert sleeps == [pytest.approx(0.25)]

    # Interruptible via abort_event.wait.
    ev = threading.Event()
    ev.set()
    waited: list[float] = []
    orig_wait = ev.wait
    monkeypatch.setattr(ev, "wait", lambda timeout=None: (waited.append(float(timeout)), orig_wait(timeout))[1])
    assert gen._apply_thermal_pacing_delay(lambda: 40.0, abort_event=ev) == pytest.approx(40.0)
    assert waited == [pytest.approx(0.04)]

    # Interruptible via abort_check returning True immediately (zero extra sleeps).
    sleeps.clear()
    assert gen._apply_thermal_pacing_delay(lambda: 120.0, abort_check=lambda: True) == pytest.approx(120.0)
    assert sleeps == []

    # Wired into generate_mtpk round tail via overdrive.active_pacing_delay_ms.
    calls = 0

    def _fake_delay() -> float:
        nonlocal calls
        calls += 1
        return 12.5

    monkeypatch.setattr(overdrive, "active_pacing_delay_ms", _fake_delay, raising=False)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "off")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "0")
    sleeps.clear()
    rt = _StubRuntime()
    gen.generate_mtpk(
        rt,
        [1, 2, 3],
        max_tokens=5,
        sampler=SamplerConfig(temperature=0.0),
        speculative_depth=1,
        verify_strategy="batched",
        stop_token_ids=set(),
    )
    assert calls >= 1
    assert all(s == pytest.approx(0.0125) for s in sleeps)
    assert len(sleeps) == calls
