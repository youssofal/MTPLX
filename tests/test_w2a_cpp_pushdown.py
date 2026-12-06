# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for W2-A runtime pushdown and coordinator handoffs."""

from __future__ import annotations

import os
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

from mtplx import generation, qwen4_round_program
from mtplx.engine import commit_qwen4, runtime as engine_runtime, sites_qwen4
from mtplx.fast_sampling import BatchedSparseDistributions
from mtplx.sampling import SparseDistribution, sample_from_distribution
from mtplx.server import openai as oa


class _FakeInklingTokenizer:
    eos_token_id = 999
    eos_token_ids = {999}

    _TOKENS = {
        "<|end_message|>": [101],
        "<|message_model|>": [102],
        "<|content_text|>": [103],
        "<|content_thinking|>": [104],
        "\n</think>\n\n": [201, 202],
        "\n\n": [203],
    }

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        if text in self._TOKENS:
            return list(self._TOKENS[text])
        return [300 + (ord(ch) % 50) for ch in text]

    def decode(self, ids: list[int]) -> str:
        rev = {v[0]: k for k, v in self._TOKENS.items() if len(v) == 1}
        return "".join(rev.get(int(t), f"tok{t}") for t in ids)


def test_inkling_mid_thinking_repair_suffix_without_tools():
    tok = _FakeInklingTokenizer()
    # Stopped mid-thinking with terminal EOS 999 (no <|end_message|> yet).
    prompt = [1, 2, 102, 104]
    generated = [11, 12, 999]
    repaired = oa._reasoning_completion_repair_prompt_ids(
        tok,
        prompt,
        generated,
        backend_family="inkling2_loop",
        tools_active=False,
    )
    assert repaired == [1, 2, 102, 104, 11, 12, 101, 102, 103]
    # Never emits Qwen's </think> tokens.
    assert 201 not in repaired and 202 not in repaired


def test_inkling_mid_thinking_repair_suffix_with_tools():
    tok = _FakeInklingTokenizer()
    prompt = [1, 2, 102, 104]
    generated = [11, 12, 999]
    repaired = oa._reasoning_completion_repair_prompt_ids(
        tok,
        prompt,
        generated,
        is_inkling=True,
        tools_active=True,
    )
    # With tools active, emit <|end_message|><|message_model|> so the model can
    # choose either <|content_text|> or a tool-call segment.
    assert repaired == [1, 2, 102, 104, 11, 12, 101, 102]
    assert 103 not in repaired[len(prompt) :]


def test_inkling_repair_avoids_duplicate_end_message_or_model_marker():
    tok = _FakeInklingTokenizer()
    prompt = [1, 2]
    # Already closed with <|end_message|> before terminal stop token.
    repaired_closed = oa._reasoning_completion_repair_prompt_ids(
        tok,
        prompt,
        [11, 101, 999],
        is_inkling=True,
        tools_active=False,
    )
    assert repaired_closed == [1, 2, 11, 101, 102, 103]

    # Already opened <|message_model|> right before terminal stop token.
    repaired_model_no_tools = oa._reasoning_completion_repair_prompt_ids(
        tok,
        prompt,
        [11, 101, 102, 999],
        is_inkling=True,
        tools_active=False,
    )
    assert repaired_model_no_tools == [1, 2, 11, 101, 102, 103]

    repaired_model_with_tools = oa._reasoning_completion_repair_prompt_ids(
        tok,
        prompt,
        [11, 101, 102, 999],
        is_inkling=True,
        tools_active=True,
    )
    assert repaired_model_with_tools == [1, 2, 11, 101, 102]


def test_qwen_reasoning_repair_keeps_think_close_default():
    tok = _FakeInklingTokenizer()
    repaired = oa._reasoning_completion_repair_prompt_ids(
        tok,
        [1, 2],
        [11, 12, 999],
        backend_family="qwen4_moe",
        tools_active=False,
    )
    assert repaired == [1, 2, 11, 12, 201, 202]


def test_served_family_env_stamp_forwards_attention_quant(monkeypatch):
    seen: list[str | None] = []

    def _fake_stamp(family, *, capabilities=(), attention_quant=None, **kwargs):
        del family, capabilities, kwargs
        seen.append(attention_quant)
        return {"MTPLX_QWEN4_HC_VERIFY_Q8": "1"} if attention_quant == "hc-q8" else {}

    monkeypatch.setattr("mtplx.backends.family_settings.fast_lane_env_stamp", _fake_stamp)
    monkeypatch.setattr(oa, "_served_model_family", lambda _args: "qwen4_moe")
    monkeypatch.setattr(oa, "_qwen4_tensor_unit_gpu", lambda: False)

    args = SimpleNamespace(
        load_mtp=True,
        attention_quant="hc-q8",
        compute_mode="lossless",
        s_mode=False,
    )
    stamp = oa._served_family_env_stamp(args)
    assert seen == ["hc-q8"]
    assert stamp.get("MTPLX_QWEN4_HC_VERIFY_Q8") == "1"


def test_batched_uniform_stream_exact_sequence_parity_across_blocks():
    for seed in (0, 7, 42, 20261206):
        ref = np.random.default_rng(seed)
        cand_rng = np.random.default_rng(seed)
        stream = generation._BatchedUniformStream(cand_rng, block_size=16)

        # Mix single draws, multi-draws crossing block boundaries, and zero draws.
        assert stream.draw_many(0) == []
        for pattern in (1, 3, 2, 5, 1, 17, 4, 3, 2, 1, 8, 25):
            if pattern == 1:
                assert stream.draw() == float(ref.random())
            else:
                got = stream.draw_many(pattern)
                want = [float(ref.random()) for _ in range(pattern)]
                assert got == want

        # Checkpoint / restore both within same block and across refill boundary.
        ckpt_same = stream.checkpoint()
        peek_same = stream.draw_many(3)
        stream.restore(ckpt_same)
        assert stream.draw_many(3) == peek_same
        assert peek_same == [float(ref.random()) for _ in range(3)]

        ckpt_cross = stream.checkpoint()
        peek_cross = stream.draw_many(40)
        stream.restore(ckpt_cross)
        assert stream.draw_many(40) == peek_cross
        assert peek_cross == [float(ref.random()) for _ in range(40)]

        # sync() aligns underlying bit_generator identically for raw rng callers.
        stream.sync()
        assert cand_rng.bit_generator.state == ref.bit_generator.state
        assert int(cand_rng.integers(0, 2**31 - 1)) == int(ref.integers(0, 2**31 - 1))

        # Checkpoint right after sync (empty buffer) followed by refill + restore.
        ckpt_empty = stream.checkpoint()
        peek_empty = stream.draw_many(4)
        stream.restore(ckpt_empty)
        assert stream.draw_many(4) == peek_empty
        assert peek_empty == [float(ref.random()) for _ in range(4)]


def test_batched_uniform_stream_sample_distribution_and_batch_parity():
    r_cfg = np.random.default_rng(99)
    ref = np.random.default_rng(1234)
    cand_rng = np.random.default_rng(1234)
    stream = generation._BatchedUniformStream(cand_rng, block_size=32)

    for step in range(250):
        k = 1 if step % 25 == 0 else int(r_cfg.integers(2, 33))
        raw = r_cfg.random(k) ** (4 if step % 5 == 0 else 1)
        probs = raw / raw.sum()
        toks = np.arange(500, 500 + k, dtype=np.int64)
        sparse = SparseDistribution(toks, probs, vocab_size=4096)

        assert stream.sample_distribution(sparse) == sample_from_distribution(sparse, ref)
        if step % 3 == 0:
            dense = np.zeros(k, dtype=np.float64)
            dense[:] = probs
            assert stream.sample_distribution(dense) == sample_from_distribution(dense, ref)
        if step % 4 == 0:
            batch = BatchedSparseDistributions(
                toks[None, :], probs[None, :], vocab_size=4096
            )
            assert stream.sample_batch_row(batch, 0) == batch.sample(0, ref)

    stream.sync()
    assert cand_rng.bit_generator.state == ref.bit_generator.state


def test_sites_qwen4_verify_site_and_commit_site_settle_copies_true(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")

    class _WeakOwner:
        def __init__(self, model=None):
            self.model = model

    rt = _WeakOwner(model=_WeakOwner())
    site = sites_qwen4.verify_site(rt)
    assert site.name == sites_qwen4.VERIFY
    assert getattr(site, "_settle_copies", False) is True

    csite = commit_qwen4.commit_site(_WeakOwner())
    assert csite.name == commit_qwen4.COMMIT
    assert getattr(csite, "_settle_copies", False) is True


def test_spin_lead_env_precedence_cap_and_ensure(monkeypatch):
    monkeypatch.delenv("MTPLX_SPIN_LEAD_US", raising=False)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_SPIN_US", raising=False)
    assert sites_qwen4.default_spin_lead_us() == engine_runtime.DEFAULT_QWEN4_SPIN_LEAD_US == 150

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_SPIN_US", "220")
    assert sites_qwen4.default_spin_lead_us() == 220

    monkeypatch.setenv("MTPLX_SPIN_LEAD_US", "310")
    assert sites_qwen4.default_spin_lead_us() == 310

    # Safe upper cap so idle CPU power is never burned.
    monkeypatch.setenv("MTPLX_SPIN_LEAD_US", "999999")
    assert sites_qwen4.default_spin_lead_us() == engine_runtime.MAX_SPIN_LEAD_US

    class _StubEngine:
        def __init__(self, explicit: bool = False):
            self.spin_us = 0
            self._spin_explicit = explicit
            self.calls: list[int] = []

        def spin_lead_us(self) -> int:
            return self.spin_us

        def set_spin_lead_us(self, us: int) -> int:
            clamped = max(0, min(engine_runtime.MAX_SPIN_LEAD_US, int(us)))
            self.spin_us = clamped
            self.calls.append(clamped)
            return clamped

    # Default env -> applies 150 us once (memoized).
    monkeypatch.delenv("MTPLX_SPIN_LEAD_US", raising=False)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_SPIN_US", raising=False)
    eng = _StubEngine()
    assert sites_qwen4.ensure_spin_lead(eng) == 150
    assert sites_qwen4.ensure_spin_lead(eng) == 150
    assert eng.calls == [150]

    # Explicit 0 -> stays disabled.
    monkeypatch.setenv("MTPLX_SPIN_LEAD_US", "0")
    eng_off = _StubEngine(explicit=True)
    assert sites_qwen4.ensure_spin_lead(eng_off) == 0
    assert eng_off.spin_us == 0


def test_qwen4_round_try_fast_step_uses_single_crossing_and_updates_counters(monkeypatch):
    monkeypatch.delenv("MTPLX_SPIN_LEAD_US", raising=False)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_SPIN_US", raising=False)
    monkeypatch.setattr(engine_runtime, "mode", lambda: "auto")
    step_calls: list[dict] = []

    class _FakeEngine:
        def __init__(self):
            self.spin_us = 0
            self._spin_explicit = False

        def spin_lead_us(self) -> int:
            return self.spin_us

        def set_spin_lead_us(self, us: int) -> int:
            self.spin_us = us
            return us

        def layout_key(self, inputs):
            return len(inputs) * 17

        def step_round(self, program, inputs, **kwargs):
            step_calls.append({"program": program, "inputs": list(inputs), **kwargs})
            return (["out0", "out1"], "", None, None)

        def last_run(self):
            return {
                "launches": 120,
                "command_buffers": 1,
                "encode_ns": 50_000,
                "gpu_ns": 8_000_000,
                "cpu_ns": 80_000,
                "grown": 0,
                "grown_bytes": 0,
            }

    eng = _FakeEngine()
    geom = ("qwen4_round", "sampled", 3)
    inputs = ["a", "b"]
    key = (geom, (2, 34))
    entry = SimpleNamespace(
        state="live",
        program="prog-native",
        calls=0,
        native_runs=0,
        cut_dispatches={"qsa": 4},
    )
    entries = OrderedDict([(key, entry)])
    site = SimpleNamespace(
        _open=None,
        _declined=False,
        _engine=eng,
        _entries=entries,
        _shadow_every=0,
        counters={
            "calls": 0,
            "native": 0,
            "native_calls": 0,
            "launches": 0,
            "command_buffers": 0,
            "encode_ns": 0,
            "gpu_ns": 0,
            "cpu_ns": 0,
            "inputs_grown": 0,
            "inputs_grown_bytes": 0,
            "native_wall_s": 0.0,
            "cut_dispatches": {},
        },
    )

    out = qwen4_round_program._try_fast_step(
        site, geom, inputs, extra_refs=1, should_stop=None, started=0.0
    )
    assert out == ["out0", "out1"]
    assert eng.spin_us == 150
    assert len(step_calls) == 1
    assert step_calls[0]["packet_output"] == -1
    assert step_calls[0]["commit_output"] == -1
    assert site.counters["native"] == 1
    assert site.counters["native_calls"] == 1
    assert site.counters["command_buffers"] == 1
    assert site.counters["cut_dispatches"] == {"qsa": 4}
    assert entry.native_runs == 1

    # Respects cancellation before submitting.
    cancelled = qwen4_round_program._try_fast_step(
        site, geom, inputs, extra_refs=1, should_stop=lambda: True, started=0.0
    )
    assert cancelled is None
    assert len(step_calls) == 1


def test_trace_disabled_fast_path_helpers():
    assert not generation._round_event_dicts_enabled(
        record_events=False, trace_enabled=False, route_tape_enabled=False
    )
    assert generation._round_event_dicts_enabled(
        record_events=True, trace_enabled=False, route_tape_enabled=False
    )
    assert generation._round_event_dicts_enabled(
        record_events=False, trace_enabled=True, route_tape_enabled=False
    )
    assert generation._round_event_dicts_enabled(
        record_events=False, trace_enabled=False, route_tape_enabled=True
    )

    minimal = generation._init_round_event(
        event_dicts_enabled=False,
        step=5,
        primary=42,
        primary_already_emitted=True,
        planned_depth=3,
        requested_speculative_depth=3,
        mtp_history_policy="committed",
        verify_strategy="fixed_m4",
        verify_core_backend="qwen4_exp",
        draft_core="stock",
    )
    assert minimal == {"drafts": []}

    full = generation._init_round_event(
        event_dicts_enabled=True,
        step=5,
        primary=42,
        primary_already_emitted=True,
        planned_depth=3,
        requested_speculative_depth=3,
        mtp_history_policy="committed",
        verify_strategy="fixed_m4",
        verify_core_backend="qwen4_exp",
        draft_core="stock",
    )
    assert full["step"] == 5
    assert full["primary"] == 42
    assert full["verify_core"] == "qwen4-exp"
    assert full["drafts"] == []

    # _add_timing safely ignores None.
    generation._add_timing(None, "verify_eval", 0.01)


def test_dead_generate_mtpa_removed():
    assert not hasattr(generation, "generate_mtpa")
