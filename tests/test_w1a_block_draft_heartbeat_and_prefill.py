# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Targeted CPU unit tests for W1-A block-draft heartbeat, MoE A8 gating, telemetry, and pacing."""

from __future__ import annotations

import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import overdrive as overdrive_mod
from mtplx import progress_heartbeat
from mtplx.block_draft import serve_loop as sl
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.spec import BlockDrafterSpec, LayerAttention, ProposalHead
from mtplx.engine.contracts import ChipTier, ComputeMode
from mtplx.kernels import prefill_moe_tiles as pmt
from mtplx.smode import SMODE_FAMILY_RECIPES, build_smode_profile


REQUIRED_EXTRA_KEYS = frozenset(
    {
        "prefill_native_steps",
        "fused_round_time_s",
        "drafted_tokens",
        "rejected_drafts",
        "bonus_tokens",
        "correction_tokens",
        "accepted_by_depth",
        "drafted_by_depth",
        "block_size",
        "depth_candidates",
        "active_block_width",
        "draft_group_size",
        "draft_hadamard_h32",
        "fused_sampled_accept_rounds",
        "tap_unpad_enabled",
    }
)


@pytest.fixture(autouse=True)
def _cpu_mlx_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_spec(*, block_size: int = 8, vocab_size: int = 32, hidden_size: int = 8) -> BlockDrafterSpec:
    return BlockDrafterSpec(
        hidden_size=hidden_size,
        intermediate_size=16,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=block_size,
        mask_token_id=0,
        tap_layers=(0,),
        target_layers=1,
        layers=(LayerAttention(window=64, causal=True),),
        head=ProposalHead.INDEPENDENT,
    )


class _DummyRing:
    def __init__(self, *, dtype=mx.float32, window: int = 64, capacity: int = 72) -> None:
        self.dtype = dtype
        self.window = window
        self.capacity = capacity
        self.bounded = True
        self.start = 0
        self.end = 0
        self.held = 0


class _StubDrafterRuntime:
    def __init__(
        self,
        spec: BlockDrafterSpec,
        *,
        bits: int = 4,
        group_size: int = 32,
        hadamard_h32: bool = True,
        proposal_tokens: list[int] | None = None,
    ) -> None:
        self.spec = spec
        self.quantization_info = {
            "bits": bits,
            "group_size": group_size,
            "hadamard_h32": hadamard_h32,
        }
        self._compiled_enabled = True
        self._fused_kernels_enabled = True
        self.propose_native = 0
        self.propose_compiled = 0
        self.propose_eager = 0
        self._proposal_tokens = list(proposal_tokens or [2, 3, 4, 5, 6, 7, 8])
        self.observe_calls: list[tuple[int, int, bool]] = []

    def _resolve_width(self, candidates: int) -> int:
        return min(int(candidates), self.spec.vocab_size)

    def new_ring(self, initial_capacity=None, dtype=None, headroom: int = 0) -> _DummyRing:
        return _DummyRing(
            dtype=mx.float32,
            window=int(self.spec.context_window or 64),
            capacity=int(self.spec.context_window or 64) + int(headroom),
        )

    def observe(self, ring: _DummyRing, taps: mx.array, *, position: int, sync: bool = False) -> None:
        n_rows = int(taps.shape[0])
        ring.end = int(position) + n_rows
        ring.held = ring.end - ring.start
        self.observe_calls.append((int(position), n_rows, bool(sync)))

    def propose(self, ring, anchor: int, *, candidates=None, quiet: bool = False, block_size_override=None, output_drafts=None):
        width = int(block_size_override or self.spec.block_size)
        n_drafts = max(1, width - 1)
        self.propose_compiled += 1
        cand = np.zeros((n_drafts, 2), dtype=np.int64)
        trans = np.full((n_drafts, 2, 2), -20.0, dtype=np.float32)
        for i in range(n_drafts):
            tok = self._proposal_tokens[i % len(self._proposal_tokens)] % self.spec.vocab_size
            alt = (tok + 1) % self.spec.vocab_size
            cand[i, 0] = tok
            cand[i, 1] = alt
            trans[i, :, 0] = 20.0
        return SimpleNamespace(
            candidates=cand,
            transitions=trans,
            nucleus=True,
            vocab_size=self.spec.vocab_size,
        )

    def propose_with_observe(self, ring, taps, pos, anchor, *, candidates=None, quiet=False, block_size_override=None):
        return self.propose(
            ring,
            anchor,
            candidates=candidates,
            quiet=quiet,
            block_size_override=block_size_override,
        )


def _make_bare_adapter(*, smode_session: Any = None, hidden_size: int = 8, tap_layers=(0,)) -> sl.BlockDraftTargetAdapter:
    adapter = object.__new__(sl.BlockDraftTargetAdapter)
    adapter.rt = SimpleNamespace(model=SimpleNamespace())
    adapter.text_model = SimpleNamespace()
    adapter.inner = SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((32, hidden_size), dtype=mx.float32)))
    adapter.tap_layers = tuple(tap_layers)
    adapter.block_size = 4
    adapter.hidden_size = hidden_size
    adapter.vision_splice = None
    adapter.smode_session = smode_session
    adapter._has_ssd_ple = False
    adapter._vision_scope_factory = contextlib.nullcontext
    adapter.tap_capture_mode = "next_attn_hc"
    adapter._target_stream_dtype = mx.float32
    adapter._deferred_gdn_enabled = False
    adapter._deferred_pending_keep = 0
    adapter._ple_context_len = 0
    adapter._ple_host_hist = None
    adapter.cache = [SimpleNamespace(state=[mx.zeros((1,), dtype=mx.float32)])]
    adapter.length = 0
    adapter.rope_delta = None
    adapter._tap_rows = lambda arr, layer_idx: arr
    adapter._init_ple_host_hist = lambda prompt_ids: None
    adapter._advance_ple_host_hist = lambda toks: None
    adapter._setup_compiled_verify = lambda *, reserve_tokens, prompt_ids=(): None
    return adapter


# ---------------------------------------------------------------------------
# 1. Heartbeat ticks across prefill chunks, demote_final_cache, and decode
# ---------------------------------------------------------------------------


def test_prefill_ticks_progress_heartbeat_per_chunk_and_on_restored_hit(monkeypatch) -> None:
    adapter = _make_bare_adapter()
    chunk_heartbeats: list[int] = []

    def _fake_forward(text_model, chunk_ids, cache, *, input_embeddings=None, emit_logits=True, logits_keep=1, taps=None):
        chunk_heartbeats.append(progress_heartbeat.value())
        seq = int(chunk_ids.shape[1])
        if taps is not None:
            for layer_idx in adapter.tap_layers:
                taps[layer_idx] = mx.zeros((1, seq, adapter.hidden_size), dtype=mx.float32)
        if emit_logits:
            return mx.zeros((1, 1, 32), dtype=mx.float32)
        return None

    monkeypatch.setattr(sl, "_resolve_prefill_chunk_size", lambda total: 2)
    monkeypatch.setattr(sl, "_forward_prefill_chunk", _fake_forward)
    monkeypatch.setattr(
        sl,
        "_make_prefill_cache",
        lambda rt, text_model, total: [SimpleNamespace(state=[mx.zeros((1,), dtype=mx.float32)])],
    )

    start_hb = progress_heartbeat.value()
    adapter.prefill([1, 2, 3, 4, 5, 6], tail=4, reserve_tokens=8)
    end_hb = progress_heartbeat.value()

    assert len(chunk_heartbeats) == 3
    # Each settled chunk advances progress_heartbeat before the next chunk starts.
    assert chunk_heartbeats[0] == start_hb
    assert chunk_heartbeats[1] > chunk_heartbeats[0]
    assert chunk_heartbeats[2] > chunk_heartbeats[1]
    assert end_hb > chunk_heartbeats[2]

    # Full prefix hit (restored_logits) also ticks progress_heartbeat.
    before_hit = progress_heartbeat.value()
    adapter.prefill(
        [1, 2, 3, 4],
        tail=0,
        reserve_tokens=8,
        restored_cache=[SimpleNamespace(state=[mx.zeros((1,), dtype=mx.float32)])],
        restored_length=4,
        restored_logits=mx.zeros((32,), dtype=mx.float32),
    )
    assert progress_heartbeat.value() > before_hit


def test_demote_final_cache_ticks_before_and_after_flush_and_forward(monkeypatch) -> None:
    adapter = _make_bare_adapter()
    events: list[tuple[str, int]] = []

    def _fake_flush() -> bool:
        events.append(("flush", progress_heartbeat.value()))
        return False

    def _fake_forward(text_model, chunk_ids, cache, *, input_embeddings=None, emit_logits=True, logits_keep=1, taps=None):
        events.append(("forward", progress_heartbeat.value()))
        if taps is not None:
            for layer_idx in adapter.tap_layers:
                taps[layer_idx] = mx.zeros((1, 1, adapter.hidden_size), dtype=mx.float32)
        return mx.zeros((1, 1, 32), dtype=mx.float32)

    adapter.flush_deferred_gdn = _fake_flush
    monkeypatch.setattr(sl, "_forward_prefill_chunk", _fake_forward)

    # Without last_token: tick before flush and tick after demote loop.
    hb0 = progress_heartbeat.value()
    adapter.demote_final_cache(last_token=None)
    hb1 = progress_heartbeat.value()
    assert events[0][0] == "flush"
    assert events[0][1] > hb0
    assert hb1 > events[0][1]

    # With last_token: tick before flush, before 1-token forward, and after eval.
    events.clear()
    hb2 = progress_heartbeat.value()
    demoted, final_logits, last_tap = adapter.demote_final_cache(last_token=7)
    hb3 = progress_heartbeat.value()
    assert len(demoted) == 1
    assert final_logits is not None and last_tap is not None
    assert [name for name, _ in events] == ["flush", "forward"]
    assert events[0][1] > hb2
    assert events[1][1] > events[0][1]
    assert hb3 > events[1][1]


def test_decode_rounds_tick_heartbeat_for_fused_and_fallback_greedy_and_sampled(monkeypatch) -> None:
    spec = _make_spec(block_size=4, vocab_size=32, hidden_size=8)
    rt = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
    prompt = [1, 2, 3, 4]

    class _FakeFusedAdapter:
        def __init__(self, *args, routes=("native", "compiled", "native"), **kwargs) -> None:
            self.length = len(prompt)
            self.hidden_size = spec.hidden_size
            self.is_widened = True
            self._can_compile_verify = True
            self._deferred_gdn_enabled = True
            self._has_ssd_ple = False
            self.text_model = SimpleNamespace()
            self.cache = []
            self.rope_delta = None
            self.tap_capture_mode = "next_attn_hc"
            self.prefill_tokens_completed = len(prompt)
            self.prefill_chunks_total = 1
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = len(prompt)
            self.prefill_tap_rows_skipped = 0
            self.deferred_gdn_rounds = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.native_verify_rounds = 0
            self.compiled_verify_rounds = 0
            self.eager_verify_rounds = 0
            self._routes = list(routes)
            self.round_hb_seen: list[int] = []

        def prefill(self, prompt_ids, **kwargs):
            self.length = len(prompt_ids)
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[5] = 20.0
            return mx.array(logits), mx.zeros((len(prompt_ids), spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler):
            return (20, 0.95, True)

        def should_seal_full_width_first(self, **kwargs):
            return False

        def fused_round_greedy(self, *, drafter_rt, verify_width, **kwargs):
            self.round_hb_seen.append(progress_heartbeat.value())
            route = self._routes[self.fused_round_rounds % len(self._routes)]
            self.fused_round_rounds += 1
            if route == "native":
                self.fused_round_native_rounds += 1
                self.native_verify_rounds += 1
                drafter_rt.propose_native += 1
            else:
                self.compiled_verify_rounds += 1
                drafter_rt.propose_compiled += 1
            block_ids = mx.array([[5, 6, 7, 8][:verify_width]], dtype=mx.int32)
            greedy_ids = mx.array([[6, 9, 9, 9][:verify_width]], dtype=mx.int32)
            greedy_bad = mx.array([False])
            taps = mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32)
            return block_ids, greedy_ids, greedy_bad, taps, route

        def fused_round_sampled(self, *, drafter_rt, verify_width, **kwargs):
            self.round_hb_seen.append(progress_heartbeat.value())
            route = self._routes[self.fused_round_rounds % len(self._routes)]
            self.fused_round_rounds += 1
            if route == "native":
                self.fused_round_native_rounds += 1
                self.native_verify_rounds += 1
                drafter_rt.propose_native += 1
            else:
                self.compiled_verify_rounds += 1
                drafter_rt.propose_compiled += 1
            block_ids = mx.array([[5, 6, 7, 8][:verify_width]], dtype=mx.int32)
            cand_ids = mx.zeros((verify_width - 1, 2), dtype=mx.int32)
            q_probs = mx.full((verify_width - 1, 2), 0.5, dtype=mx.float32)
            logits = mx.zeros((1, verify_width, spec.vocab_size), dtype=mx.float32)
            taps = mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32)
            fused_accept = (mx.array([1, 9], dtype=mx.int32), mx.array(True))
            return block_ids, cand_ids, q_probs, logits, (), taps, route, fused_accept

        def verify(self, block, *, sampler, committed_tokens, **kwargs):
            self.round_hb_seen.append(progress_heartbeat.value())
            self.compiled_verify_rounds += 1
            w = len(block)
            logits = np.full((w, spec.vocab_size), -20.0, dtype=np.float32)
            logits[0, 2] = 20.0
            for r in range(1, w):
                logits[r, 10] = 20.0
            return sl.VerifyStepResult(
                logits=mx.array(logits),
                taps=mx.zeros((w, spec.hidden_size), dtype=mx.float32),
                route="compiled",
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def flush_deferred_gdn(self) -> bool:
            return False

    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda m: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)

    # Fused greedy & fused sampled (native sampler T=1.0, top_p=0.95, top_k=20)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)
    for sampler in (
        Sampler(temperature=0.0, top_p=1.0, top_k=0),
        Sampler(temperature=1.0, top_p=0.95, top_k=20),
    ):
        holder: list[_FakeFusedAdapter] = []

        def _ctor(*args, **kwargs):
            inst = _FakeFusedAdapter(*args, **kwargs)
            holder.append(inst)
            return inst

        monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _ctor)
        drafter_rt = _StubDrafterRuntime(spec)
        res = sl.generate_block_draft(
            rt,
            prompt,
            drafter_rt=drafter_rt,
            sampler=sampler,
            max_tokens=7,
            stop_token_ids=frozenset(),
        )
        assert res.rounds == 3
        seen = holder[0].round_hb_seen
        assert len(seen) == 3
        assert seen[0] < seen[1] < seen[2]
        assert progress_heartbeat.value() > seen[-1]

    # Non-fused compiled fallback (greedy & sampled)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.cpu)
    for sampler in (
        Sampler(temperature=0.0, top_p=1.0, top_k=0),
        Sampler(temperature=1.0, top_p=0.95, top_k=20),
    ):
        holder = []

        def _ctor_nf(*args, **kwargs):
            inst = _FakeFusedAdapter(*args, **kwargs)
            inst._can_compile_verify = False
            holder.append(inst)
            return inst

        monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _ctor_nf)
        drafter_rt = _StubDrafterRuntime(spec)
        res = sl.generate_block_draft(
            rt,
            prompt,
            drafter_rt=drafter_rt,
            sampler=sampler,
            max_tokens=7,
            stop_token_ids=frozenset(),
        )
        assert res.rounds == 3
        seen = holder[0].round_hb_seen
        assert len(seen) == 3
        assert seen[0] < seen[1] < seen[2]
        assert progress_heartbeat.value() > seen[-1]


def test_adapter_methods_contain_direct_heartbeat_tick_calls() -> None:
    """Confirm every low-level verify/round method ticks progress_heartbeat directly."""
    src = Path(sl.__file__).read_text("utf-8")
    tree = ast.parse(src)
    targets = {
        "prefill",
        "demote_final_cache",
        "fused_round_sampled",
        "fused_round_greedy",
        "_verify_compiled",
        "_verify_eager",
    }
    found_ticks: dict[str, int] = {name: 0 for name in targets}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in targets:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "tick"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "progress_heartbeat"
                ):
                    found_ticks[node.name] += 1
    assert found_ticks["prefill"] >= 2
    assert found_ticks["demote_final_cache"] >= 3
    for name in ("fused_round_sampled", "fused_round_greedy", "_verify_compiled", "_verify_eager"):
        assert found_ticks[name] >= 1, f"missing progress_heartbeat.tick() in {name}"


# ---------------------------------------------------------------------------
# 2. abort_check() before demote_final_cache()
# ---------------------------------------------------------------------------


def test_abort_check_skips_demote_final_cache_after_eos(monkeypatch) -> None:
    spec = _make_spec(block_size=4, vocab_size=32, hidden_size=8)
    rt = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
    eos_id = 31
    demote_calls = 0

    class _AdapterWithDemote:
        is_nemochonk = False

        def __init__(self, *args, **kwargs) -> None:
            self.length = 4
            self.hidden_size = spec.hidden_size
            self.is_widened = False
            self._can_compile_verify = False
            self._deferred_gdn_enabled = False
            self._has_ssd_ple = False
            self.text_model = SimpleNamespace()
            self.cache = []
            self.rope_delta = None
            self.tap_capture_mode = "layer_hidden"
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

        def prefill(self, prompt_ids, **kwargs):
            self.length = len(prompt_ids)
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[5] = 20.0
            return mx.array(logits), mx.zeros((len(prompt_ids), spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler):
            return None

        def verify(self, block, *, sampler, committed_tokens, **kwargs):
            self.eager_verify_rounds += 1
            logits = np.full((len(block), spec.vocab_size), -20.0, dtype=np.float32)
            logits[0, eos_id] = 20.0
            return sl.VerifyStepResult(
                logits=mx.array(logits),
                taps=mx.zeros((len(block), spec.hidden_size), dtype=mx.float32),
                route="eager",
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def flush_deferred_gdn(self) -> bool:
            return False

        def demote_final_cache(self, *, last_token=None):
            nonlocal demote_calls
            demote_calls += 1
            return (["demoted"], mx.zeros((1, spec.vocab_size)), mx.zeros((1, spec.hidden_size)))

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _AdapterWithDemote)

    # Scenario A: abort fires after EOS round (before demote_final_cache).
    checks = {"n": 0}

    def _abort_before_demote() -> bool:
        checks["n"] += 1
        # Call 1 is at start of round 1 (returns False); round 1 hits EOS and exits loop;
        # Call 2 is immediately before demote_final_cache (returns True).
        return checks["n"] >= 2

    final_state_aborted: dict[str, Any] = {}
    res_aborted = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=16,
        stop_token_ids=frozenset({eos_id}),
        abort_check=_abort_before_demote,
        capture_final_state=True,
        final_state_out=final_state_aborted,
    )
    assert res_aborted.finish_reason == "stop"
    assert res_aborted.tokens == [5, eos_id]
    assert demote_calls == 0
    assert final_state_aborted == {}

    # Scenario B: abort_check stays False -> demote_final_cache runs normally.
    final_state_ok: dict[str, Any] = {}
    res_ok = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=16,
        stop_token_ids=frozenset({eos_id}),
        abort_check=lambda: False,
        capture_final_state=True,
        final_state_out=final_state_ok,
    )
    assert res_ok.finish_reason == "stop"
    assert demote_calls == 1
    assert final_state_ok["trunk_cache"] == ["demoted"]
    assert final_state_ok["length"] == 6


# ---------------------------------------------------------------------------
# 3. Silent -24.6% MoE W4A8 prefill leak plugged
# ---------------------------------------------------------------------------


def test_smode_prefill_gates_moe_a8_scope_on_explicit_opt_in(monkeypatch) -> None:
    observed: list[tuple[bool, bool]] = []

    def _fake_forward(text_model, chunk_ids, cache, *, input_embeddings=None, emit_logits=True, logits_keep=1, taps=None):
        observed.append((pmt.smode_moe_a8_prefill_active(), pmt.smode_moe_a8_enabled()))
        if taps is not None:
            taps[0] = mx.zeros((1, int(chunk_ids.shape[1]), 8), dtype=mx.float32)
        return mx.zeros((1, 1, 32), dtype=mx.float32) if emit_logits else None

    monkeypatch.setattr(sl, "_forward_prefill_chunk", _fake_forward)
    monkeypatch.setattr(
        sl,
        "_make_prefill_cache",
        lambda rt, text_model, total: [SimpleNamespace(state=[mx.zeros((1,), dtype=mx.float32)])],
    )

    prof = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen4_moe",
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    session = SimpleNamespace(profile=prof)
    adapter = _make_bare_adapter(smode_session=session)

    # Default env (unset): MUST remain OFF inside S-Mode prefill.
    monkeypatch.delenv(pmt.ENV_SMODE_MOE_A8, raising=False)
    monkeypatch.delenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", raising=False)
    observed.clear()
    adapter.prefill([1, 2, 3, 4], tail=4, reserve_tokens=8)
    assert observed == [(False, False)]
    assert pmt.smode_moe_a8_prefill_active() is False
    assert pmt.smode_moe_a8_enabled() is False

    # Explicit "0": OFF.
    monkeypatch.setenv(pmt.ENV_SMODE_MOE_A8, "0")
    observed.clear()
    adapter.prefill([1, 2, 3, 4], tail=4, reserve_tokens=8)
    assert observed == [(False, False)]

    # Explicit "1" (ablation opt-in): ON inside scope, cleanly reset afterward.
    monkeypatch.setenv(pmt.ENV_SMODE_MOE_A8, "1")
    observed.clear()
    adapter.prefill([1, 2, 3, 4], tail=4, reserve_tokens=8)
    assert observed == [(True, True)]
    assert pmt.smode_moe_a8_prefill_active() is False


def test_qwen4_moe_and_qwen4_exp_recipes_disable_moe_prefill_w4a8_by_default() -> None:
    assert SMODE_FAMILY_RECIPES["qwen4_moe"].moe_prefill_w4a8_enabled is False
    assert SMODE_FAMILY_RECIPES["qwen4_exp"].moe_prefill_w4a8_enabled is False

    for mt in ("qwen4_moe", "qwen4_exp"):
        for mode in (ComputeMode.SMODE_STANDARD, ComputeMode.SMODE_EXTREME):
            prof = build_smode_profile(
                mode,
                model_type=mt,
                chip_tier=ChipTier.M5_NAX,
                is_dual_die=False,
            )
            assert prof.moe_w4a8_enabled is False
        prof_lossless = build_smode_profile(
            ComputeMode.LOSSLESS,
            model_type=mt,
            chip_tier=ChipTier.M5_NAX,
            is_dual_die=False,
        )
        assert prof_lossless.moe_w4a8_enabled is False

    # Unrelated Full-KV MoE recipes remain untouched.
    assert SMODE_FAMILY_RECIPES["qwen3_6_moe"].moe_prefill_w4a8_enabled is True
    assert SMODE_FAMILY_RECIPES["qwen3_5_moe"].moe_prefill_w4a8_enabled is True


# ---------------------------------------------------------------------------
# 4. Seam 2 telemetry fields in bd.extra + zero inner-loop dict allocations
# ---------------------------------------------------------------------------


def test_bd_extra_telemetry_mixed_widths_and_early_returns(monkeypatch) -> None:
    spec = _make_spec(block_size=8, vocab_size=32, hidden_size=8)
    rt = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES", "4,8")
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_WIDTH", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH", raising=False)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_TAP_UNPAD", "1")

    drafter_rt = _StubDrafterRuntime(spec, bits=4, group_size=32, hadamard_h32=True)

    # Early return: max_tokens == 0
    res_zero = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
        max_tokens=0,
    )
    assert REQUIRED_EXTRA_KEYS.issubset(res_zero.extra.keys())
    assert res_zero.extra["prefill_native_steps"] is None
    assert res_zero.extra["active_block_width"] is None
    assert res_zero.extra["fused_round_time_s"] == 0.0
    assert res_zero.extra["drafted_tokens"] == 0
    assert res_zero.extra["rejected_drafts"] == 0
    assert res_zero.extra["bonus_tokens"] == 0
    assert res_zero.extra["correction_tokens"] == 0
    assert res_zero.extra["accepted_by_depth"] == []
    assert res_zero.extra["drafted_by_depth"] == []
    assert res_zero.extra["block_size"] == 8
    assert res_zero.extra["depth_candidates"] == [4, 8]
    assert res_zero.extra["draft_group_size"] == 32
    assert res_zero.extra["draft_hadamard_h32"] is True
    assert res_zero.extra["fused_sampled_accept_rounds"] == 0
    assert res_zero.extra["tap_unpad_enabled"] is True

    # Mixed-width fused sampled run:
    #   Round 1: M=4 (3 drafts), accepted=3 -> bonus
    #   Round 2: M=4 (3 drafts), accepted=1 -> correction
    #   Round 3: M=8 (7 drafts), accepted=5 -> correction
    scripted = [(4, 3), (4, 1), (8, 5)]

    class _ScriptedDepthCtrl:
        candidates = (4, 8)

        def __init__(self, *args, **kwargs) -> None:
            self._idx = 0

        def choose_width(self, *, context_tokens: int, remaining_tokens: int):
            w = scripted[self._idx][0]
            self._idx += 1
            return w, False

        def propose_width_for(self, verify_width: int) -> int:
            return verify_width

        def observe(self, **kwargs) -> None:
            pass

        def summary(self, *, context_tokens: int) -> dict[str, Any]:
            return {"candidates": [4, 8]}

    class _MixedFusedAdapter:
        def __init__(self, *args, **kwargs) -> None:
            self.length = 4
            self.hidden_size = spec.hidden_size
            self.is_widened = True
            self._can_compile_verify = True
            self._deferred_gdn_enabled = True
            self._has_ssd_ple = False
            self.text_model = SimpleNamespace()
            self.cache = []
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

        def prefill(self, prompt_ids, *, abort_check=None, **kwargs):
            if abort_check is not None and abort_check():
                raise sl._BlockDraftAborted()
            self.length = len(prompt_ids)
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[5] = 20.0
            return mx.array(logits), mx.zeros((len(prompt_ids), spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler):
            return (20, 0.95, True)

        def should_seal_full_width_first(self, **kwargs):
            return False

        def fused_round_sampled(self, *, drafter_rt, verify_width, **kwargs):
            idx = self.fused_round_rounds
            expected_w, acc = scripted[idx]
            assert verify_width == expected_w
            self.fused_round_rounds += 1
            self.fused_round_native_rounds += 1
            self.native_verify_rounds += 1
            drafter_rt.propose_native += 1
            block_ids = mx.array([list(range(1, verify_width + 1))], dtype=mx.int32)
            cand_ids = mx.zeros((verify_width - 1, 2), dtype=mx.int32)
            q_probs = mx.full((verify_width - 1, 2), 0.5, dtype=mx.float32)
            logits = mx.zeros((1, verify_width, spec.vocab_size), dtype=mx.float32)
            taps = mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32)
            fused_accept = (mx.array([acc, 11], dtype=mx.int32), mx.array(True))
            return block_ids, cand_ids, q_probs, logits, (), taps, "native", fused_accept

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def flush_deferred_gdn(self) -> bool:
            return False

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _MixedFusedAdapter)
    monkeypatch.setattr(sl, "CausalDepthController", _ScriptedDepthCtrl)
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda m: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)

    # Early return: prefill abort
    res_cancel = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
        max_tokens=16,
        abort_check=lambda: True,
    )
    assert res_cancel.finish_reason == "cancelled"
    assert REQUIRED_EXTRA_KEYS.issubset(res_cancel.extra.keys())
    assert res_cancel.extra["prefill_native_steps"] is None
    assert res_cancel.extra["active_block_width"] is None
    assert res_cancel.extra["drafted_tokens"] == 0
    assert res_cancel.extra["accepted_by_depth"] == []

    # 1 (first_token) + (3+1) + (1+1) + (5+1) = 13 tokens -> exactly 3 rounds.
    res = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
        max_tokens=13,
        stop_token_ids=frozenset(),
    )
    ex = res.extra
    assert REQUIRED_EXTRA_KEYS.issubset(ex.keys())
    assert res.rounds == 3
    assert res.accepted_drafts == 9
    assert ex["prefill_native_steps"] is None
    assert ex["fused_round_time_s"] >= 0.0
    assert ex["fused_round_time_s"] == pytest.approx(res.verify_s, abs=1e-6)
    assert ex["drafted_tokens"] == 13
    assert ex["rejected_drafts"] == 4
    assert ex["bonus_tokens"] == 1
    assert ex["correction_tokens"] == 2
    assert ex["bonus_tokens"] + ex["correction_tokens"] == res.rounds
    assert ex["drafted_by_depth"] == [3, 3, 3, 1, 1, 1, 1]
    assert ex["accepted_by_depth"] == [3, 2, 2, 1, 1, 0, 0]
    assert sum(ex["drafted_by_depth"]) == ex["drafted_tokens"]
    assert sum(ex["accepted_by_depth"]) == res.accepted_drafts
    assert ex["block_size"] == 8
    assert ex["depth_candidates"] == [4, 8]
    assert ex["active_block_width"] == 4
    assert ex["draft_group_size"] == 32
    assert ex["draft_hadamard_h32"] is True
    assert ex["fused_sampled_accept_rounds"] == 3
    assert ex["tap_unpad_enabled"] is True


def test_fused_inner_decode_loop_has_zero_dict_allocations() -> None:
    """Enforce zero Python dict allocations inside the hot fused 1-CB decode loop."""
    src = Path(sl.__file__).read_text("utf-8")
    tree = ast.parse(src)
    gen_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate_block_draft"
    )
    fused_while = None
    for node in ast.walk(gen_fn):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "can_fused_round"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.While):
                    fused_while = stmt
                    break
    assert fused_while is not None
    dict_literals = [n for n in ast.walk(fused_while) if isinstance(n, (ast.Dict, ast.DictComp))]
    dict_calls = [
        n
        for n in ast.walk(fused_while)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "dict"
    ]
    assert dict_literals == []
    assert dict_calls == []


# ---------------------------------------------------------------------------
# 5. Thermal pacing hook (Seam 1)
# ---------------------------------------------------------------------------


def test_thermal_pacing_resolution_clamp_and_interruptibility(monkeypatch) -> None:
    # Safe when active_pacing_delay_ms does not exist yet (pre-W1-E merge).
    monkeypatch.delattr(overdrive_mod, "active_pacing_delay_ms", raising=False)
    assert sl._resolve_pacing_delay_fn() is None

    # Safe when present and callable.
    monkeypatch.setattr(overdrive_mod, "active_pacing_delay_ms", lambda: 12.5, raising=False)
    fn = sl._resolve_pacing_delay_fn()
    assert fn is not None and fn() == 12.5

    # Default / non-positive / NaN delays never call time.sleep.
    sleeps: list[float] = []
    monkeypatch.setattr(sl.time, "sleep", lambda s: sleeps.append(float(s)))
    for val in (0.0, -5.0, float("nan")):
        assert sl._sleep_pacing_delay(val, None) is False
    assert sleeps == []

    # Clamped at 250.0 ms (0.25 s), including +inf.
    assert sl._sleep_pacing_delay(999.0, None) is False
    assert sleeps == [pytest.approx(0.25)]
    sleeps.clear()
    assert sl._sleep_pacing_delay(float("inf"), None) is False
    assert sleeps == [pytest.approx(0.25)]

    # Interruptible with abort_check: stops after first 25 ms slice instead of sleeping 200 ms.
    sleeps.clear()
    calls = {"n": 0}

    def _abort_on_second_check() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    aborted = sl._sleep_pacing_delay(200.0, _abort_on_second_check)
    assert aborted is True
    assert sleeps == [pytest.approx(0.025)]


def test_thermal_pacing_runs_at_round_tail_after_token_emission_and_aborts(monkeypatch) -> None:
    spec = _make_spec(block_size=4, vocab_size=32, hidden_size=8)
    rt = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
    events: list[tuple[str, Any]] = []

    class _SimpleAdapter:
        is_nemochonk = False

        def __init__(self, *args, **kwargs) -> None:
            self.length = 4
            self.hidden_size = spec.hidden_size
            self.is_widened = False
            self._can_compile_verify = False
            self._deferred_gdn_enabled = False
            self._has_ssd_ple = False
            self.text_model = SimpleNamespace()
            self.cache = []
            self.rope_delta = None
            self.tap_capture_mode = "layer_hidden"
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

        def prefill(self, prompt_ids, **kwargs):
            self.length = len(prompt_ids)
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[5] = 20.0
            return mx.array(logits), mx.zeros((len(prompt_ids), spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler):
            return None

        def verify(self, block, *, sampler, committed_tokens, **kwargs):
            self.eager_verify_rounds += 1
            logits = np.full((len(block), spec.vocab_size), -20.0, dtype=np.float32)
            logits[0, 9] = 20.0  # reject draft 0 -> 1 token per round
            return sl.VerifyStepResult(
                logits=mx.array(logits),
                taps=mx.zeros((len(block), spec.hidden_size), dtype=mx.float32),
                route="eager",
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def flush_deferred_gdn(self) -> bool:
            return False

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _SimpleAdapter)
    monkeypatch.setattr(sl.time, "sleep", lambda s: events.append(("sleep", round(float(s), 4))))

    # Default 0.0 ms -> zero sleep calls.
    monkeypatch.setattr(overdrive_mod, "active_pacing_delay_ms", lambda: 0.0, raising=False)
    res0 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=4,
        stop_token_ids=frozenset(),
        token_callback=lambda toks: events.append(("emit", list(toks))),
    )
    assert res0.rounds == 3
    assert [e for e in events if e[0] == "sleep"] == []

    # 15.0 ms delay -> sleeps at round tail AFTER emission on non-terminal rounds (2 sleeps for 3 rounds).
    events.clear()
    monkeypatch.setattr(overdrive_mod, "active_pacing_delay_ms", lambda: 15.0, raising=False)
    res1 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=4,
        stop_token_ids=frozenset(),
        token_callback=lambda toks: events.append(("emit", list(toks))),
    )
    assert res1.rounds == 3
    assert events == [
        ("emit", [5]),
        ("emit", [9]),
        ("sleep", 0.015),
        ("emit", [9]),
        ("sleep", 0.015),
        ("emit", [9]),
    ]

    # Over-limit 500 ms delay with abort firing during sleep -> clamped slice + early cancel.
    events.clear()
    monkeypatch.setattr(overdrive_mod, "active_pacing_delay_ms", lambda: 500.0, raising=False)
    abort_state = {"calls": 0}

    def _abort_mid_sleep() -> bool:
        abort_state["calls"] += 1
        # Call 1: loop start round 1 (False); Call 2: before slice 1 (False); Call 3: before slice 2 (True).
        return abort_state["calls"] >= 3

    res2 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=10,
        stop_token_ids=frozenset(),
        abort_check=_abort_mid_sleep,
    )
    assert res2.finish_reason == "cancelled"
    assert res2.rounds == 1
    assert res2.extra["fused_round_time_s"] == 0.0
    assert res2.extra["drafted_tokens"] == 3
    assert res2.extra["rejected_drafts"] == 3
    assert res2.extra["bonus_tokens"] == 0
    assert res2.extra["correction_tokens"] == 1
    assert res2.extra["drafted_by_depth"] == [1, 1, 1]
    assert res2.extra["accepted_by_depth"] == [0, 0, 0]
    assert res2.extra["active_block_width"] == 4
    assert events == [("sleep", 0.025)]

    # Also verify fused 1-CB loop tail pacing after token emission.
    fused_events: list[tuple[str, Any]] = []
    monkeypatch.setattr(sl.time, "sleep", lambda s: fused_events.append(("sleep", round(float(s), 4))))
    monkeypatch.setattr(overdrive_mod, "active_pacing_delay_ms", lambda: 20.0, raising=False)
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda m: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)

    class _SimpleFusedAdapter(_SimpleAdapter):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.is_widened = True
            self._can_compile_verify = True
            self._deferred_gdn_enabled = True

        def fused_round_greedy(self, *, drafter_rt, verify_width, **kwargs):
            self.fused_round_rounds += 1
            self.fused_round_native_rounds += 1
            self.native_verify_rounds += 1
            drafter_rt.propose_native += 1
            block_ids = mx.array([[5, 6, 7, 8][:verify_width]], dtype=mx.int32)
            greedy_ids = mx.array([[9, 9, 9, 9][:verify_width]], dtype=mx.int32)
            return (
                block_ids,
                greedy_ids,
                mx.array([False]),
                mx.zeros((1, verify_width, spec.hidden_size), dtype=mx.float32),
                "native",
            )

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _SimpleFusedAdapter)
    res_fused = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=_StubDrafterRuntime(spec),
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=3,
        stop_token_ids=frozenset(),
        token_callback=lambda toks: fused_events.append(("emit", list(toks))),
    )
    assert res_fused.rounds == 2
    assert fused_events == [
        ("emit", [5]),
        ("emit", [9]),
        ("sleep", 0.02),
        ("emit", [9]),
    ]
