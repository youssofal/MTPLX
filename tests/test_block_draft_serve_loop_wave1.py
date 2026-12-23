# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Synthetic unit tests for Wave 1 block-draft serve loop, depth, sites, and S-Mode KV.

Runs without loading full model packs (``MTPLX_THERMALFORGE_FORBID_LIVE=1``).
"""

from __future__ import annotations

import inspect
import json
import logging
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx.backends import family_settings as fs
from mtplx.block_draft import depth as bd_depth
from mtplx.block_draft import serve_loop as sl
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.spec import BlockDrafterSpec, LayerAttention, ProposalHead
from mtplx.engine import runtime as engine_runtime
from mtplx.engine import sites as engine_sites


def _make_spec(
    *,
    block_size: int = 8,
    vocab_size: int = 32,
    hidden_size: int = 8,
    window: int | None = 2048,
    causal: bool = True,
) -> BlockDrafterSpec:
    return BlockDrafterSpec(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=hidden_size // 2,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=block_size,
        mask_token_id=0,
        tap_layers=(0,),
        target_layers=1,
        layers=(LayerAttention(causal=causal, window=window),),
        head=ProposalHead.INDEPENDENT,
    )


class _StubRing:
    def __init__(self, *, window: int | None, capacity: int, dtype: mx.Dtype = mx.float32) -> None:
        self.window = window
        self.bounded = window is not None
        self.capacity = capacity
        self.dtype = dtype
        self.num_layers = 1
        self.start = 0
        self.end = 0
        self.held = 0
        self.keys = [mx.zeros((1, 1, capacity, 4), dtype=dtype)]
        self.values = [mx.zeros((1, 1, capacity, 4), dtype=dtype)]

    def clone(self) -> "_StubRing":
        out = _StubRing(window=self.window, capacity=self.capacity, dtype=self.dtype)
        out.start = self.start
        out.end = self.end
        out.held = self.held
        return out

    def ensure_dtype(self, dtype: mx.Dtype) -> None:
        self.dtype = dtype


class _StubDrafterRuntime:
    def __init__(self, spec: BlockDrafterSpec) -> None:
        self.spec = spec
        self.quantization_info = {"bits": 4, "group_size": 64, "hadamard_h32": False}
        self._compiled_enabled = True
        self._native_enabled = True
        self._fused_kernels_enabled = True
        self._compact_head = None
        self._site = None
        self.propose_native = 0
        self.propose_compiled = 0
        self.propose_eager = 0
        self.observed_calls: list[tuple[int, int]] = []

    def _resolve_width(self, candidates: int | None) -> int:
        return int(candidates or 8)

    def _default_ring_dtype(self) -> mx.Dtype:
        return mx.float32

    def new_ring(
        self,
        *,
        initial_capacity: int | None = None,
        dtype: mx.Dtype | None = None,
        headroom: int = 0,
    ) -> _StubRing:
        win = self.spec.context_window
        cap = (int(win) + int(headroom)) if win is not None else int(initial_capacity or 64)
        return _StubRing(window=win, capacity=cap, dtype=dtype or mx.float32)

    def observe(self, ring: _StubRing, taps: mx.array, *, position: int, sync: bool = False) -> None:
        n = int(taps.shape[0])
        self.observed_calls.append((int(position), n))
        ring.end = int(position) + n
        if ring.bounded and ring.window is not None and (ring.end - ring.start) > ring.window:
            ring.start = ring.end - ring.window
        ring.held = ring.end - ring.start

    def propose(self, ring: _StubRing, anchor: int, **kwargs: Any) -> Any:
        bw = int(kwargs.get("block_size_override") or self.spec.block_size)
        n_d = max(1, bw - 1)
        cands = np.zeros((n_d, 2), dtype=np.int64)
        trans = np.zeros((n_d, 2, 2), dtype=np.float32)
        for i in range(n_d):
            cands[i, 0] = (anchor + i + 1) % (self.spec.vocab_size - 2) + 2
            cands[i, 1] = (anchor + i + 2) % (self.spec.vocab_size - 2) + 2
            trans[i, :, 0] = 10.0
            trans[i, :, 1] = -10.0
        return SimpleNamespace(
            candidates=cands,
            transitions=trans,
            nucleus=False,
            vocab_size=self.spec.vocab_size,
        )

    def propose_with_observe(
        self,
        ring: _StubRing,
        prev_taps: mx.array,
        prev_pos: int,
        anchor: int,
        **kwargs: Any,
    ) -> Any:
        return self.propose(ring, anchor, **kwargs)


# ---------------------------------------------------------------------------
# 1. submit / collect overlap + exception safety + bit-exact token parity
# ---------------------------------------------------------------------------


def test_begin_site_with_overlap_runs_callback_between_submit_and_collect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    out_arr = [mx.array([7], dtype=mx.int32)]

    class _FakeEngine:
        def run_patient(
            self,
            program: Any,
            inputs: list[mx.array],
            *,
            extra_refs: int = 1,
            slice_ms: int = 250,
            limit_ms: int | None = 30_000,
            should_stop: Any = None,
            then_prepare: Any = None,
        ) -> tuple[list[mx.array] | None, str]:
            events.append("submit")
            if then_prepare is not None:
                then_prepare()
            events.append("collect")
            return out_arr, ""

        def last_run(self) -> dict[str, int]:
            return {
                "launches": 12,
                "command_buffers": 2,
                "encode_ns": 100_000,
                "gpu_ns": 1_000_000,
                "cpu_ns": 200_000,
                "wall_ns": 1_200_000,
                "grown": 0,
                "grown_bytes": 0,
            }

    geom = ("g", 4)
    layout = (1, "L")
    entry = SimpleNamespace(
        state="live",
        program=object(),
        calls=0,
        native_runs=0,
        digest="abc123",
        refused="",
        cut_dispatches={"kv_int8_nax_attend": 10},
    )
    known = SimpleNamespace(entries={(geom, layout): entry}, fenced_run=1)
    counters: dict[str, Any] = {
        "calls": 0,
        "native": 0,
        "native_calls": 0,
        "cut_dispatches": {},
        "launches": 0,
        "command_buffers": 0,
        "encode_ns": 0,
        "gpu_ns": 0,
        "cpu_ns": 0,
        "inputs_grown": 0,
        "inputs_grown_bytes": 0,
        "native_wall_s": 0.0,
        "timed": 0,
    }
    fake_engine = _FakeEngine()
    site = SimpleNamespace(
        _open=None,
        _entries=OrderedDict({(geom, layout): entry}),
        _geometries={geom: known},
        counters=counters,
        _samples=[],
        _resolve_engine=lambda: fake_engine,
        _layout_key=lambda _e, _inp: layout,
        _mixed_declines=lambda: False,
        _count=lambda r: events.append(f"count:{r}"),
        _refuse=lambda _e, code, _msg: events.append(f"refuse:{code}"),
        _say=lambda *_a, **_k: None,
        _close_native=lambda _t: None,
    )
    monkeypatch.setattr(engine_runtime, "mode", lambda: "1")

    ticket = sl._begin_site_with_overlap(
        site,  # type: ignore[arg-type]
        geom,
        [mx.array([1], dtype=mx.int32)],
        extra_refs=2,
        quiet=False,
        planned=True,
        windows=None,
        kin=geom,
        on_submitted=lambda: events.append("sse_callback"),
    )
    assert ticket.native is True
    assert events == ["submit", "sse_callback", "collect"]
    assert counters["calls"] == 1
    assert counters["native"] == 1
    assert counters["native_calls"] == 1
    assert counters["launches"] == 12
    assert counters["cut_dispatches"] == {"kv_int8_nax_attend": 10}
    assert known.fenced_run == 0

    # When submit declines (e.g. state_shared), callback is not invoked mid-flight.
    events.clear()
    fake_engine.run_patient = lambda *a, **k: (None, "state_shared")  # type: ignore[method-assign]
    t_fb = sl._begin_site_with_overlap(
        site,  # type: ignore[arg-type]
        geom,
        [mx.array([1], dtype=mx.int32)],
        extra_refs=2,
        quiet=False,
        planned=True,
        windows=None,
        kin=geom,
        on_submitted=lambda: events.append("should_not_run_in_flight"),
    )
    assert t_fb.kind == "fallback"
    assert events == ["count:state_shared"]


@pytest.mark.parametrize("greedy", [True, False])
def test_fused_submit_overlap_preserves_bit_exact_tokens_and_rng(
    monkeypatch: pytest.MonkeyPatch, greedy: bool
) -> None:
    spec = _make_spec(block_size=4, vocab_size=32, hidden_size=8, window=64)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_WIDTH", "4")
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda _m: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)

    def _run(overlap: str) -> tuple[list[int], list[int], list[str], list[float]]:
        monkeypatch.setenv("MTPLX_BLOCK_DRAFT_SUBMIT_OVERLAP", overlap)
        order: list[str] = []
        streamed: list[int] = []
        rng_seen: list[float] = []

        class _OverlapAdapter:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.length = 4
                self.hidden_size = spec.hidden_size
                self.is_widened = True
                self._can_compile_verify = True
                self._deferred_gdn_enabled = True
                self._has_ssd_ple = False
                self.qsa_kv_int8_active = True
                self.qsa_kv_int8_layers = 10
                self.text_model = SimpleNamespace()
                self.cache: list[Any] = []
                self.rope_delta = None
                self.tap_capture_mode = "next_attn_hc"
                self.prefill_tokens_completed = 4
                self.prefill_chunks_total = 1
                self.prefill_chunks_tap_skipped = 0
                self.prefill_chunks_logits_dropped = 0
                self.prefill_tap_rows_captured = 4
                self.prefill_tap_rows_skipped = 0
                self.deferred_gdn_rounds = 0
                self.fused_round_rounds = 0
                self.fused_round_native_rounds = 0
                self.native_verify_rounds = 0
                self.compiled_verify_rounds = 0
                self.eager_verify_rounds = 0

            def prefill(self, prompt_ids: Any, **kwargs: Any) -> tuple[mx.array, mx.array]:
                self.length = len(prompt_ids)
                logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
                logits[3] = 20.0
                return mx.array(logits), mx.zeros((len(prompt_ids), spec.hidden_size), dtype=mx.float32)

            def _resolve_read_plan(self, sampler: Any) -> tuple[int, float, bool]:
                return (20, 0.95, True)

            def should_seal_full_width_first(self, **kwargs: Any) -> bool:
                return False

            def fused_round_greedy(
                self, *, drafter_rt: Any, anchor: int, verify_width: int, on_submitted: Any = None, **kwargs: Any
            ) -> tuple[mx.array, mx.array, mx.array, mx.array, str]:
                r = self.fused_round_rounds
                order.append(f"submit:{r}")
                if on_submitted is not None:
                    on_submitted()
                order.append(f"collect:{r}")
                self.fused_round_rounds += 1
                self.fused_round_native_rounds += 1
                self.native_verify_rounds += 1
                drafter_rt.propose_native += 1
                base = (anchor + 1) % 29 + 1
                b_ids = [anchor, base, base + 1, base + 2][:verify_width]
                g_ids = [base, base + 1, (base + 7) % 29 + 1, 1][:verify_width]
                return (
                    mx.array([b_ids], dtype=mx.int32),
                    mx.array([g_ids], dtype=mx.int32),
                    mx.array([False]),
                    mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32),
                    "native",
                )

            def fused_round_sampled(
                self,
                *,
                drafter_rt: Any,
                anchor: int,
                verify_width: int,
                uniforms: mx.array,
                u_accept: mx.array,
                u_sample: mx.array,
                on_submitted: Any = None,
                **kwargs: Any,
            ) -> tuple[Any, ...]:
                r = self.fused_round_rounds
                rng_seen.extend(float(x) for x in uniforms.tolist())
                rng_seen.extend(float(x) for x in u_accept.tolist())
                rng_seen.extend(float(x) for x in u_sample.tolist())
                order.append(f"submit:{r}")
                if on_submitted is not None:
                    on_submitted()
                order.append(f"collect:{r}")
                self.fused_round_rounds += 1
                self.fused_round_native_rounds += 1
                self.native_verify_rounds += 1
                drafter_rt.propose_native += 1
                u0 = float(uniforms[0].item())
                acc = 2 if u0 >= 0.4 else 1
                nxt = int((u0 * 100.0 + r) % 28) + 2
                b_ids = [anchor, (anchor + 1) % 28 + 2, (anchor + 2) % 28 + 2, (anchor + 3) % 28 + 2][:verify_width]
                return (
                    mx.array([b_ids], dtype=mx.int32),
                    mx.zeros((verify_width - 1, 2), dtype=mx.int32),
                    mx.full((verify_width - 1, 2), 0.5, dtype=mx.float32),
                    mx.zeros((1, verify_width, spec.vocab_size), dtype=mx.float32),
                    (),
                    mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32),
                    "native",
                    (mx.array([acc, nxt], dtype=mx.int32), mx.array(True)),
                )

            def commit(self, keep: int, *, committed_tokens: int) -> None:
                self.length += int(keep)

            def flush_deferred_gdn(self) -> bool:
                return False

        def _cb(chunk: list[int]) -> None:
            order.append(f"emit:{chunk}")
            streamed.extend(chunk)

        monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _OverlapAdapter)
        rt = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
        dr = _StubDrafterRuntime(spec)
        sampler = (
            Sampler(temperature=0.0, top_p=1.0, top_k=0)
            if greedy
            else Sampler(temperature=1.0, top_p=0.95, top_k=20)
        )
        res = sl.generate_block_draft(
            rt,
            [1, 2, 3, 4],
            drafter_rt=dr,
            sampler=sampler,
            max_tokens=12,
            seed=42,
            stop_token_ids=frozenset(),
            token_callback=_cb,
        )
        assert res.extra["kv_quant_active"] == "qsa-int8"
        assert res.extra["qsa_kv_int8_active"] is True
        assert res.extra["qsa_kv_int8_layers"] == 10
        return res.tokens, streamed, order, rng_seen

    toks_off, emit_off, order_off, rng_off = _run("0")
    toks_on, emit_on, order_on, rng_on = _run("1")
    assert toks_on == toks_off
    assert emit_on == emit_off == toks_on
    assert rng_on == rng_off
    # With overlap enabled, round 0's emit runs strictly between submit:1 and collect:1.
    s1 = order_on.index("submit:1")
    c1 = order_on.index("collect:1")
    emits_in_r1 = [e for e in order_on[s1 + 1 : c1] if e.startswith("emit:")]
    assert len(emits_in_r1) == 1
    # Without overlap, submit:1 is immediately followed by collect:1.
    assert order_off[order_off.index("submit:1") + 1] == "collect:1"
    # With a waiting peer, the emit must precede submit without changing draws.
    from mtplx.batching.v3_scheduler import RoundContext, round_context_scope

    ctx = RoundContext(0, 0, "solo", "prefill", 4, 0, 4, owner_work_pending=lambda: True)
    with round_context_scope(ctx):
        tokens, streamed, order, draws = _run("1")
    assert tokens == streamed == toks_off and draws == rng_off
    assert order == order_off


def test_overlap_callback_exception_collects_gpu_before_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _make_spec(block_size=4, vocab_size=32, hidden_size=8, window=64)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_WIDTH", "4")
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_SUBMIT_OVERLAP", "1")
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda _m: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)

    collected: list[int] = []

    class _BoomAdapter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.length = 4
            self.hidden_size = spec.hidden_size
            self.is_widened = True
            self._can_compile_verify = True
            self._deferred_gdn_enabled = True
            self._has_ssd_ple = False
            self.text_model = SimpleNamespace()
            self.cache: list[Any] = []
            self.rope_delta = None
            self.tap_capture_mode = "next_attn_hc"
            self.prefill_tokens_completed = 4
            self.prefill_chunks_total = 1
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = 4
            self.prefill_tap_rows_skipped = 0
            self.deferred_gdn_rounds = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.native_verify_rounds = 0
            self.compiled_verify_rounds = 0
            self.eager_verify_rounds = 0

        def prefill(self, prompt_ids: Any, **kwargs: Any) -> tuple[mx.array, mx.array]:
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[3] = 20.0
            return mx.array(logits), mx.zeros((len(prompt_ids), spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler: Any) -> tuple[int, float, bool]:
            return (20, 0.95, True)

        def should_seal_full_width_first(self, **kwargs: Any) -> bool:
            return False

        def fused_round_greedy(
            self, *, drafter_rt: Any, verify_width: int, on_submitted: Any = None, **kwargs: Any
        ) -> tuple[mx.array, mx.array, mx.array, mx.array, str]:
            r = self.fused_round_rounds
            if on_submitted is not None:
                on_submitted()
            collected.append(r)
            self.fused_round_rounds += 1
            return (
                mx.array([[3, 4, 5, 6]], dtype=mx.int32),
                mx.array([[4, 9, 9, 9]], dtype=mx.int32),
                mx.array([False]),
                mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32),
                "native",
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def flush_deferred_gdn(self) -> bool:
            return False

    calls = 0

    def _boom_cb(_chunk: list[int]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("client stream closed")

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _BoomAdapter)
    with pytest.raises(RuntimeError, match="client stream closed"):
        sl.generate_block_draft(
            SimpleNamespace(model=SimpleNamespace(), tokenizer=None),
            [1, 2, 3, 4],
            drafter_rt=_StubDrafterRuntime(spec),
            sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
            max_tokens=12,
            token_callback=_boom_cb,
        )
    # Round 1 completed collect cleanly even though round 0's callback raised inside round 1.
    assert collected == [0, 1]


def test_state_shared_ref_drops_precede_site_begin() -> None:
    for fn in (
        sl.BlockDraftTargetAdapter.fused_round_sampled,
        sl.BlockDraftTargetAdapter.fused_round_greedy,
        sl.BlockDraftTargetAdapter._verify_compiled,
    ):
        src = inspect.getsource(fn)
        del_idx = src.index("state_in, deferred_prev_flat")
        begin_idx = src.index("_begin_site_with_overlap(")
        assert del_idx < begin_idx


# ---------------------------------------------------------------------------
# 2. SSD n-gram verify site parity + sidecar guard
# ---------------------------------------------------------------------------


def test_verify_site_uses_round_split_and_sidecar_guard_honors_gpu_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.delenv(sl.ROUND_SPLIT_ENV, raising=False)
    rt = SimpleNamespace(model=SimpleNamespace())
    vsite = sl._verify_site(rt, is_widened=True)
    assert vsite.name == sl.VERIFY_SITE
    assert getattr(vsite, "_split", None) == sl.DEFAULT_ROUND_SPLIT

    emb_ssd = SimpleNamespace(_gpu_ple_table=None, ngram_embedding=SimpleNamespace(_sidecar=object()))
    model_ssd = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(ple=SimpleNamespace(ple_embedding=emb_ssd))])
    )
    assert sl._needs_qwen4_sidecar_aux(model_ssd) is True

    emb_gpu = SimpleNamespace(_gpu_ple_table=object(), ngram_embedding=SimpleNamespace(_sidecar=object()))
    model_gpu = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(ple=SimpleNamespace(ple_embedding=emb_gpu))])
    )
    assert sl._needs_qwen4_sidecar_aux(model_gpu) is False


@pytest.mark.parametrize("waiting", [False, True])
def test_unfused_ssd_verify_overlaps_token_callback_in_order(
    monkeypatch: pytest.MonkeyPatch, waiting: bool,
) -> None:
    from mtplx.batching import v3_scheduler

    ctx = v3_scheduler.RoundContext(0, 0, "solo", "prefill", 4, 0, 4, owner_work_pending=lambda: waiting)
    monkeypatch.setattr(v3_scheduler, "current_round_context", lambda: ctx)
    spec = _make_spec(block_size=4, vocab_size=32, hidden_size=8, window=64)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_WIDTH", "4")
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_SUBMIT_OVERLAP", "1")
    # Force unfused SSD path via _needs_qwen4_sidecar_aux -> True.
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda _m: True)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)

    events: list[str] = []
    streamed: list[int] = []

    class _SsdVerifyAdapter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.length = 4
            self.hidden_size = spec.hidden_size
            self.is_widened = True
            self._can_compile_verify = True
            self._deferred_gdn_enabled = True
            self._has_ssd_ple = False
            self.text_model = SimpleNamespace()
            self.cache: list[Any] = []
            self.rope_delta = None
            self.tap_capture_mode = "next_attn_hc"
            self.prefill_tokens_completed = 4
            self.prefill_chunks_total = 1
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = 4
            self.prefill_tap_rows_skipped = 0
            self.deferred_gdn_rounds = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.native_verify_rounds = 0
            self.compiled_verify_rounds = 0
            self.eager_verify_rounds = 0

        def prefill(self, prompt_ids: Any, **kwargs: Any) -> tuple[mx.array, mx.array]:
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[2] = 20.0
            return mx.array(logits), mx.zeros((len(prompt_ids), spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler: Any) -> tuple[int, float, bool]:
            return (20, 0.95, True)

        def verify(
            self, block: list[int], *, sampler: Any, committed_tokens: int, on_submitted: Any = None, **kwargs: Any
        ) -> sl.VerifyStepResult:
            r = self.native_verify_rounds
            events.append(f"v_submit:{r}")
            if on_submitted is not None:
                on_submitted()
            events.append(f"v_collect:{r}")
            self.native_verify_rounds += 1
            w = len(block)
            logits = np.full((w, spec.vocab_size), -20.0, dtype=np.float32)
            logits[0, block[1]] = 20.0
            for i in range(1, w):
                logits[i, (block[0] + 5) % 28 + 2] = 20.0
            return sl.VerifyStepResult(
                logits=mx.array(logits),
                taps=mx.zeros((w, spec.hidden_size), dtype=mx.float32),
                route="native",
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)
            events.append("commit")

        def flush_deferred_gdn(self) -> bool:
            return False

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _SsdVerifyAdapter)
    res = sl.generate_block_draft(
        SimpleNamespace(model=SimpleNamespace(), tokenizer=None),
        [1, 2, 3, 4],
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=8,
        stop_token_ids=frozenset(),
        token_callback=lambda ch: (events.append(f"emit:{ch}"), streamed.extend(ch)),
    )
    assert res.extra["fused_round_rounds"] == 0
    assert streamed == res.tokens
    s1 = events.index("v_submit:1")
    c1 = events.index("v_collect:1")
    if waiting:
        assert events[s1 - 2] == "commit" and events[s1 - 1].startswith("emit:")
        assert c1 == s1 + 1
    else:
        assert any(e.startswith("emit:") for e in events[s1 + 1 : c1])


# ---------------------------------------------------------------------------
# 3. Tail-2048 prefill tap capture (even when PREFILL_CAPTURE_SKIP=0)
# ---------------------------------------------------------------------------


def test_tail_2048_prefill_tap_capture_even_with_capture_skip_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_chunks: list[tuple[int, int, bool, bool]] = []

    class _FakeTextModel:
        def __init__(self) -> None:
            self.args = SimpleNamespace(hidden_size=4, hc_count=1)
            self.model = SimpleNamespace(
                embed_tokens=SimpleNamespace(weight=mx.zeros((32, 4), dtype=mx.float32)),
                layers=[SimpleNamespace()],
            )

        def make_cache(self) -> list[Any]:
            return []

        def __call__(
            self,
            chunk_ids: mx.array,
            *,
            cache: Any = None,
            taps: dict[Any, Any] | None = None,
            emit_logits: bool = True,
            logits_keep: int = 1,
        ) -> mx.array | None:
            n = int(chunk_ids.shape[1])
            first_id = int(chunk_ids[0, 0].item())
            seen_chunks.append((first_id, n, taps is not None, bool(emit_logits)))
            if taps is not None:
                vals = chunk_ids.astype(mx.float32)[..., None]
                taps[0] = mx.broadcast_to(vals, (1, n, 4))
            return mx.zeros((1, 1, 32), dtype=mx.float32) if emit_logits else None

    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP", "0")
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_CAPTURE_WINDOW", raising=False)
    monkeypatch.setattr(sl, "_resolve_prefill_chunk_size", lambda _n: 512)
    spec = _make_spec(block_size=4, vocab_size=32, hidden_size=4, window=2048)
    dr = _StubDrafterRuntime(spec)
    rt = SimpleNamespace(model=_FakeTextModel(), tokenizer=None)
    prompt = list(range(6144))

    res = sl.generate_block_draft(
        rt,
        prompt,
        drafter_rt=dr,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=1,
        capture_final_state=False,
        on_prompt_ring_ready=lambda _r: None,
        compiled_verify=False,
        native_verify=False,
    )
    pf_info = res.extra["prefill_capture_skip"]
    assert pf_info["tap_tail"] == 2048
    assert pf_info["bounded_ring_tail"] == 2048
    assert pf_info["chunks_total"] == 12
    assert pf_info["chunks_tap_skipped"] == 8
    assert pf_info["tap_rows_skipped"] == 4096
    assert pf_info["tap_rows_captured"] == 2048
    # Only final 4 chunks (4096..6144) enabled taps.
    assert [c[2] for c in seen_chunks] == [False] * 8 + [True] * 4
    # The drafter reads the tail chunk by chunk: each row once, in order.
    assert dr.observed_calls == [(4096 + 512 * i, 512) for i in range(4)]

    # Verify exact row values match tail [4096..6144).
    adapter = sl.BlockDraftTargetAdapter(
        rt, tap_layers=(0,), block_size=4, compiled_verify=False, native_verify=False
    )
    _logits, tail_taps = adapter.prefill(prompt, tail=2048, reserve_tokens=4)
    assert tail_taps.shape == (2048, 4)
    assert int(tail_taps[0, 0].item()) == 4096
    assert int(tail_taps[-1, 0].item()) == 6143

    # Warm turn with suffix < 2048 captures full uncovered suffix (no ring gap).
    _logits_w, warm_taps = adapter.prefill(
        prompt + [6144, 6145, 6146],
        tail=2048,
        reserve_tokens=4,
        restored_cache=[],
        restored_length=6144,
    )
    assert warm_taps.shape == (3, 4)
    assert [int(warm_taps[i, 0].item()) for i in range(3)] == [6144, 6145, 6146]


# ---------------------------------------------------------------------------
# 4. P0-3: _is_complete_drafter_dir index.json shard validation
# ---------------------------------------------------------------------------


def _tiny_weights(*names: str) -> bytes:
    head = json.dumps(
        {n: {"dtype": "U8", "shape": [1], "data_offsets": [i, i + 1]} for i, n in enumerate(names)}
    ).encode()
    return len(head).to_bytes(8, "little") + head + bytes(len(names))


def test_is_complete_drafter_dir_validates_index_json_and_symlinks(tmp_path: Path) -> None:
    d_ok = tmp_path / "ok_sharded"
    d_ok.mkdir()
    (d_ok / "config.json").write_text("{}", encoding="utf-8")
    (d_ok / "model-00001-of-00002.safetensors").write_bytes(_tiny_weights("w1"))
    (d_ok / "model-00002-of-00002.safetensors").write_bytes(_tiny_weights("w2"))
    idx_payload = {
        "weight_map": {
            "w1": "model-00001-of-00002.safetensors",
            "w2": "model-00002-of-00002.safetensors",
        }
    }
    (d_ok / "model.safetensors.index.json").write_text(json.dumps(idx_payload), encoding="utf-8")
    assert sl._is_complete_drafter_dir(d_ok) is True

    # Missing indexed shard fails closed.
    (d_ok / "model-00002-of-00002.safetensors").unlink()
    assert sl._is_complete_drafter_dir(d_ok) is False

    # Valid external blob symlink (HF snapshot layout) passes.
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob = blobs / "sha_blob"
    blob.write_bytes(_tiny_weights("w2"))
    (d_ok / "model-00002-of-00002.safetensors").symlink_to(blob)
    assert sl._is_complete_drafter_dir(d_ok) is True

    # Dangling symlink fails closed.
    blob.unlink()
    assert sl._is_complete_drafter_dir(d_ok) is False

    # Path traversal in weight_map rejected even if target file exists.
    d_trav = tmp_path / "trav"
    d_trav.mkdir()
    (d_trav / "config.json").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(_tiny_weights("w"))
    (d_trav / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../outside.safetensors"}}), encoding="utf-8"
    )
    assert sl._is_complete_drafter_dir(d_trav) is False

    # Corrupt index JSON or empty weight_map fails closed.
    (d_trav / "model.safetensors").write_bytes(_tiny_weights("w"))
    (d_trav / "model.safetensors.index.json").write_text("{bad json", encoding="utf-8")
    assert sl._is_complete_drafter_dir(d_trav) is False
    (d_trav / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    assert sl._is_complete_drafter_dir(d_trav) is False

    # Single-shard directory without index.json passes, unless its file was cut short.
    (d_trav / "model.safetensors.index.json").unlink()
    assert sl._is_complete_drafter_dir(d_trav) is True
    (d_trav / "model.safetensors").write_bytes(_tiny_weights("w")[:-1])
    assert sl._is_complete_drafter_dir(d_trav) is False


# ---------------------------------------------------------------------------
# 5. Loud clamp warnings + clamped_to_block_size telemetry
# ---------------------------------------------------------------------------


def test_loud_warning_on_width_and_candidates_clamp(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(bd_depth.ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(bd_depth.ENV_DEPTH_CANDIDATES, raising=False)
    monkeypatch.setenv(bd_depth.ENV_DRAFT_WIDTH, "12")
    with caplog.at_level(logging.WARNING, logger=bd_depth.__name__):
        assert bd_depth.resolve_explicit_draft_width(8) == 8
    assert any("MTPLX_BLOCK_DRAFT_WIDTH=12" in r.message and "block_size=8" in r.message for r in caplog.records)

    spec = _make_spec(block_size=8, vocab_size=32, hidden_size=8)
    caplog.clear()
    monkeypatch.setenv(bd_depth.ENV_DRAFT_WIDTH, "16")
    with caplog.at_level(logging.WARNING, logger=sl.__name__):
        res_clamped = sl.generate_block_draft(
            SimpleNamespace(model=SimpleNamespace(), tokenizer=None),
            [1, 2, 3],
            drafter_rt=_StubDrafterRuntime(spec),
            sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
            max_tokens=0,
        )
    assert res_clamped.extra["clamped_to_block_size"] is True
    assert res_clamped.extra["depth_candidates"] == [8]
    assert any("MTPLX_BLOCK_DRAFT_WIDTH=16" in r.message for r in caplog.records)

    caplog.clear()
    monkeypatch.delenv(bd_depth.ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.setenv(bd_depth.ENV_DEPTH_CANDIDATES, "4,8,12,16")
    with caplog.at_level(logging.WARNING, logger=sl.__name__):
        res_cand = sl.generate_block_draft(
            SimpleNamespace(model=SimpleNamespace(), tokenizer=None),
            [1, 2, 3],
            drafter_rt=_StubDrafterRuntime(spec),
            sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
            max_tokens=0,
        )
    assert res_cand.extra["clamped_to_block_size"] is True
    assert res_cand.extra["depth_candidates"] == [4, 8]
    assert any("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES" in r.message for r in caplog.records)

    caplog.clear()
    monkeypatch.setenv(bd_depth.ENV_DEPTH_CANDIDATES, "4,8")
    with caplog.at_level(logging.WARNING, logger=sl.__name__):
        res_ok = sl.generate_block_draft(
            SimpleNamespace(model=SimpleNamespace(), tokenizer=None),
            [1, 2, 3],
            drafter_rt=_StubDrafterRuntime(spec),
            sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
            max_tokens=0,
        )
    assert res_ok.extra["clamped_to_block_size"] is False
    assert not caplog.records


# ---------------------------------------------------------------------------
# 6. _site_has_live_program fix + re-seeded priors + w=4,8 sealing
# ---------------------------------------------------------------------------


def test_site_has_live_program_reads_geometries_map() -> None:
    geom = ("family", 8)
    layout_key = (geom, (42, "sig"))
    live_entry = SimpleNamespace(state="live", program=object())
    site = SimpleNamespace(
        _entries={layout_key: live_entry},
        _geometries={geom: SimpleNamespace(entries={layout_key: live_entry})},
    )
    assert sl._site_has_live_program(site, geom) is True  # type: ignore[arg-type]
    site_warming = SimpleNamespace(
        _entries={layout_key: SimpleNamespace(state="warming", program=None)},
        _geometries={geom: SimpleNamespace(entries={layout_key: SimpleNamespace(state="warming", program=None)})},
    )
    assert sl._site_has_live_program(site_warming, geom) is False  # type: ignore[arg-type]


def test_reseeded_depth_priors_pick_w8_and_revert_when_slow() -> None:
    assert bd_depth.DEFAULT_BASE_M4_MS == pytest.approx(14.5)
    assert bd_depth.DEFAULT_PER_ROW_MS == pytest.approx(0.85)
    assert bd_depth.SETTLE_CYCLES == 6
    assert bd_depth.MIN_DWELL_ROUNDS == 8
    assert bd_depth.MIN_PROBE_SAMPLES == 2
    assert bd_depth.SWITCH_MIN_GAIN >= 0.05

    shared = bd_depth.SharedDepthStats(greedy=False)
    ctrl = bd_depth.CausalDepthController(shared, block_size=8, candidates=(4, 8))
    w0, _ = ctrl.choose_width(context_tokens=4096, remaining_tokens=512, now_ms=0.0)
    assert w0 == 8

    # If real M=8 proves much slower (23.5 ms vs 14.5 ms at M=4), drops back to w=4.
    t = 100.0
    for _ in range(4):
        shared.costs.record(1, 4, 14.5, after_reject=False, now_ms=t)
        shared.costs.record(1, 8, 23.5, after_reject=False, now_ms=t)
        t += 20.0
    for _ in range(20):
        ctrl.observe(
            verify_width=8,
            accepted=1,
            round_ms=23.5,
            context_tokens=4096,
            record_cost=True,
            now_ms=t,
        )
        t += 25.0
    w_slow, _ = ctrl.choose_width(context_tokens=4096, remaining_tokens=512, now_ms=t)
    assert w_slow == 4


def test_long_context_seals_both_w8_and_w4_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _make_spec(block_size=8, vocab_size=32, hidden_size=8, window=64)
    monkeypatch.delenv(bd_depth.ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(bd_depth.ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.setenv(bd_depth.ENV_DEPTH_CANDIDATES, "4,8")
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda _m: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)

    sealed: set[int] = set()
    seen_widths: list[int] = []

    class _SealAdapter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.length = 2500
            self.hidden_size = spec.hidden_size
            self.is_widened = True
            self._can_compile_verify = True
            self._deferred_gdn_enabled = True
            self._has_ssd_ple = False
            self.text_model = SimpleNamespace()
            self.cache: list[Any] = []
            self.rope_delta = None
            self.tap_capture_mode = "next_attn_hc"
            self.prefill_tokens_completed = 2500
            self.prefill_chunks_total = 2
            self.prefill_chunks_tap_skipped = 1
            self.prefill_chunks_logits_dropped = 1
            self.prefill_tap_rows_captured = 64
            self.prefill_tap_rows_skipped = 2436
            self.deferred_gdn_rounds = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.native_verify_rounds = 0
            self.compiled_verify_rounds = 0
            self.eager_verify_rounds = 0

        def prefill(self, prompt_ids: Any, **kwargs: Any) -> tuple[mx.array, mx.array]:
            self.length = len(prompt_ids)
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[3] = 20.0
            return mx.array(logits), mx.zeros((64, spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler: Any) -> tuple[int, float, bool]:
            return (20, 0.95, True)

        def should_seal_full_width_first(self, *, target_width: int | None = None, **kwargs: Any) -> bool:
            w = 8 if target_width is None else int(target_width)
            return w not in sealed

        def fused_round_sampled(
            self, *, drafter_rt: Any, verify_width: int, on_submitted: Any = None, **kwargs: Any
        ) -> tuple[Any, ...]:
            seen_widths.append(int(verify_width))
            sealed.add(int(verify_width))
            if on_submitted is not None:
                on_submitted()
            self.fused_round_rounds += 1
            self.fused_round_native_rounds += 1
            self.native_verify_rounds += 1
            drafter_rt.propose_native += 1
            return (
                mx.array([list(range(1, verify_width + 1))], dtype=mx.int32),
                mx.zeros((verify_width - 1, 2), dtype=mx.int32),
                mx.full((verify_width - 1, 2), 0.5, dtype=mx.float32),
                mx.zeros((1, verify_width, spec.vocab_size), dtype=mx.float32),
                (),
                mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32),
                "native",
                (mx.array([1, 5], dtype=mx.int32), mx.array(True)),
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def flush_deferred_gdn(self) -> bool:
            return False

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _SealAdapter)
    sl.generate_block_draft(
        SimpleNamespace(model=SimpleNamespace(), tokenizer=None),
        [1] * 2500,
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
        max_tokens=40,
        stop_token_ids=frozenset(),
    )
    assert 4 in sealed and 8 in sealed
    assert seen_widths[0] in (4, 8) and seen_widths[1] in (4, 8) and seen_widths[0] != seen_widths[1]


# ---------------------------------------------------------------------------
# 7. sites.py stage classification & prefill_native_pct seam
# ---------------------------------------------------------------------------


def test_sites_classify_stage_and_round_double_stage_aggregation() -> None:
    assert engine_sites._classify_site_stage("block_draft.round") == "round"
    assert engine_sites._classify_site_stage("qwen4.round") == "round"
    assert engine_sites._classify_site_stage("block_draft.verify") == "verify"
    assert engine_sites._classify_site_stage("qwen4.verify") == "verify"
    assert engine_sites._classify_site_stage("block_draft.propose") == "draft"
    assert engine_sites._classify_site_stage("qwen4.draft") == "draft"
    assert engine_sites._classify_site_stage("qwen4.prefill") == "prefill"
    assert engine_sites._classify_site_stage("qwen4.commit") is None

    # Fused .round site populates BOTH draft and verify pct without double-counting monotonic_counters.
    agg_round = engine_sites.aggregate_stage_counts(
        {
            "block_draft.round": {
                "calls": 100,
                "native": 98,
                "native_calls": 98,
                "fallback": {"state_shared": 2},
            }
        }
    )
    assert agg_round["draft_native_rounds"] == 98
    assert agg_round["draft_total_rounds"] == 100
    assert agg_round["draft_native_pct"] == pytest.approx(98.0)
    assert agg_round["verify_native_rounds"] == 98
    assert agg_round["verify_total_rounds"] == 100
    assert agg_round["verify_native_pct"] == pytest.approx(98.0)
    assert agg_round["native_round_pct"] == pytest.approx(98.0)
    assert agg_round["monotonic_counters"]["native_calls"] == 98

    # Unfused block_draft.propose + block_draft.verify separates draft vs verify cleanly.
    agg_sep = engine_sites.aggregate_stage_counts(
        {
            "block_draft.propose": {"calls": 100, "native": 99, "native_calls": 99, "fallback": {}},
            "block_draft.verify": {"calls": 100, "native": 96, "native_calls": 96, "fallback": {}},
        }
    )
    assert agg_sep["draft_native_pct"] == pytest.approx(99.0)
    assert agg_sep["verify_native_pct"] == pytest.approx(96.0)
    assert agg_sep["native_round_pct"] == pytest.approx(96.0)

    # Explicit prefill seam (honest null when total == 0 or native unknown).
    engine_sites.reset_prefill_steps()
    try:
        agg_pf_none = engine_sites.aggregate_stage_counts(
            {}, prefill_native_steps=None, prefill_total_steps=4
        )
        assert agg_pf_none["prefill_native_steps"] is None
        assert agg_pf_none["prefill_total_steps"] == 4
        assert agg_pf_none["prefill_native_pct"] is None

        agg_pf_real = engine_sites.aggregate_stage_counts(
            {}, prefill_native_steps=3, prefill_total_steps=4
        )
        assert agg_pf_real["prefill_native_steps"] == 3
        assert agg_pf_real["prefill_total_steps"] == 4
        assert agg_pf_real["prefill_native_pct"] == pytest.approx(75.0)

        engine_sites.record_prefill_steps(9, 10)
        assert engine_sites.prefill_step_totals() == (9, 10)
        rep = engine_sites.process_report()
        assert rep["prefill_native_steps"] == 9
        assert rep["prefill_total_steps"] == 10
        assert rep["prefill_native_pct"] == pytest.approx(90.0)
    finally:
        engine_sites.reset_prefill_steps()


# ---------------------------------------------------------------------------
# 8. Live symmetric INT8 QSA KV stamp + kill switch + pinned GATE-UNPIN / P1
# ---------------------------------------------------------------------------


def test_family_settings_qsa_kv_int8_and_kill_switch_and_guards() -> None:
    st_default = fs.smode_env_stamp(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={},
    )
    assert st_default["MTPLX_QSA_KV_INT8"] == "auto"
    assert "MTPLX_SMODE_KV_QUANT" not in st_default
    # Gate #2 default: tensor-unit qwen4_moe S-Mode uses adaptive (4, 8) depth candidates;
    # dense qwen3_8 and non-tensor-unit qwen4_moe stay pinned at "4".
    assert st_default["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4,8"
    st_non_nax = fs.smode_env_stamp(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(),
        env={},
    )
    assert st_non_nax["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4"
    st_dense = fs.smode_env_stamp(
        "qwen3_8",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={},
    )
    assert st_dense["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4"
    assert fs.smode_qsa_kv_int8_enabled(
        "qwen4_moe", compute_mode="smode_std", capabilities=(fs.TENSOR_UNIT_GPU,), env={}
    ) is True

    # Kill switch MTPLX_SMODE_KV_QUANT=off cleanly disables symmetric INT8 QSA KV.
    st_off = fs.smode_env_stamp(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={"MTPLX_SMODE_KV_QUANT": "off"},
    )
    assert st_off["MTPLX_QSA_KV_INT8"] == "0"
    assert fs.smode_qsa_kv_int8_enabled(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={"MTPLX_SMODE_KV_QUANT": "off"},
    ) is False
    assert fs.smode_kv_quant_explicit_off(env={"MTPLX_SMODE_KV_QUANT": "off"}) is True

    # Explicit kv_quant="qsa-int8" opts into "1" on Qwen4 without stamping dead "q8".
    st_explicit = fs.smode_env_stamp(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        kv_quant="qsa-int8",
        env={},
    )
    assert st_explicit["MTPLX_QSA_KV_INT8"] == "1"
    assert "MTPLX_SMODE_KV_QUANT" not in st_explicit

    # Lossless mode never activates symmetric INT8 QSA KV.
    assert fs.smode_qsa_kv_int8_enabled(
        "qwen4_moe", compute_mode="lossless", capabilities=(fs.TENSOR_UNIT_GPU,), env={}
    ) is False

    # Sampled-round invariant: T > 0 fused round keeps exact_verify(False) & row_stable_verify(False).
    sampled_src = inspect.getsource(
        sl.BlockDraftTargetAdapter._get_compiled_fused_round_sampled_program
    )
    assert "exact_verify(False)," in sampled_src
    assert "row_stable_verify(False)," in sampled_src
