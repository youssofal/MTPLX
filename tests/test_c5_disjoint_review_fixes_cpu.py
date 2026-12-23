"""CPU-only unit tests for the 7 disjoint review fixes on v3/nax-m16."""

from __future__ import annotations

import http.client
import json
import logging
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import mlx.core as mx
import pytest

from mtplx import agent_clients as ac
from mtplx import deepseek_harness as dh
from mtplx import hf_loader
from mtplx.attention_context import attention_phase, current_attention_phase
from mtplx.commands import public as public_cmd
from mtplx.models.inkling import batch_generation as inkling_batch
from mtplx.models.inkling import generation as inkling_gen
from mtplx.models.inkling import streams as inkling_streams
from mtplx.models.inkling.dflash2.config import DFlash2Config
from mtplx.models.inkling.dflash2.model import ContextKv, DFlash2Drafter
from mtplx.models.inkling.dflash2.tree import DraftTree
from mtplx.sampling import SamplerConfig
from mtplx.server import codex_models, jit_router


# ---------------------------------------------------------------------------
# #3 (P0): Inkling multi-slot batch drafting decline counter + one-time warning
# ---------------------------------------------------------------------------


def _tiny_dflash2_drafter() -> DFlash2Drafter:
    h, qh, kh, hd, inter, vocab = 16, 2, 1, 8, 32, 32
    cfg = DFlash2Config(
        hidden_size=h,
        num_hidden_layers=1,
        num_attention_heads=qh,
        num_key_value_heads=kh,
        head_dim=hd,
        intermediate_size=inter,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        sliding_window=8,
        layer_types=("sliding_attention",),
        vocab_size=vocab,
        unpadded_vocab_size=vocab,
        is_causal=False,
        block_size=4,
        mask_token_id=0,
        target_layer_ids=(0,),
        num_target_layers=1,
        dtype="float32",
    )
    weights = {
        "fc.weight": mx.zeros((h, h), dtype=mx.float32),
        "hidden_norm.weight": mx.ones((h,), dtype=mx.float32),
        "norm.weight": mx.ones((h,), dtype=mx.float32),
        "layers.0.input_layernorm.weight": mx.ones((h,), dtype=mx.float32),
        "layers.0.post_attention_layernorm.weight": mx.ones((h,), dtype=mx.float32),
        "layers.0.self_attn.q_proj.weight": mx.zeros((qh * hd, h), dtype=mx.float32),
        "layers.0.self_attn.k_proj.weight": mx.zeros((kh * hd, h), dtype=mx.float32),
        "layers.0.self_attn.v_proj.weight": mx.zeros((kh * hd, h), dtype=mx.float32),
        "layers.0.self_attn.o_proj.weight": mx.zeros((h, qh * hd), dtype=mx.float32),
        "layers.0.self_attn.q_norm.weight": mx.ones((hd,), dtype=mx.float32),
        "layers.0.self_attn.k_norm.weight": mx.ones((hd,), dtype=mx.float32),
        "layers.0.mlp.gate_proj.weight": mx.zeros((inter, h), dtype=mx.float32),
        "layers.0.mlp.up_proj.weight": mx.zeros((inter, h), dtype=mx.float32),
        "layers.0.mlp.down_proj.weight": mx.zeros((h, inter), dtype=mx.float32),
    }
    return DFlash2Drafter(cfg, weights, quant_bits=None, draft_head_bits=None)


def test_inkling_draft_lattice_batch_multi_slot_records_decline_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with mx.stream(mx.cpu):
        drafter = _tiny_dflash2_drafter()
        embed_w = mx.zeros((32, 16), dtype=mx.float32)
        unembed_w = mx.zeros((32, 16), dtype=mx.float32)
        embed_fn = lambda ids: embed_w[ids]
        ctxs = [
            ContextKv(num_layers=1, num_kv_heads=1, head_dim=8, window=8, dtype=mx.float32),
            ContextKv(num_layers=1, num_kv_heads=1, head_dim=8, window=8, dtype=mx.float32),
        ]

        with caplog.at_level(logging.WARNING, logger="mtplx.models.inkling.dflash2.model"):
            out1 = drafter.draft_lattice_batch(
                embed_fn, unembed_w, [1, 2], ctxs, use_metal=False
            )
            out2 = drafter.draft_lattice_batch(
                embed_fn, unembed_w, [3, 4], ctxs, use_metal=False
            )
            mx.eval(out1["candidates"], out2["candidates"])

    assert out1["candidates"].shape[0] == 2
    assert out2["candidates"].shape[0] == 2
    stats = drafter.draft_replay_stats()
    assert stats["eager_rounds"] == 2
    assert stats["last_route"] == "draft_batch_eager_b2"
    assert stats["last_decline"] == "batch_multi_slot_eager"
    assert stats["decline_counts"]["dflash2_draft_batch_multi_slot_eager"] == 2

    batch_warnings = [
        rec for rec in caplog.records if "dflash2_draft_batch_multi_slot_eager" in rec.getMessage()
    ]
    assert len(batch_warnings) == 1


def test_inkling_batch_slot_finalize_exports_batch_decline_counters() -> None:
    req = inkling_batch.InklingBatchRequest(
        request_id="r1",
        prompt_ids=[1, 2, 3],
        max_tokens=8,
        sampler=SamplerConfig(temperature=0.0),
    )
    slot = inkling_batch._BatchSlot(
        req, stop_tokens=frozenset(), verify_rows=4, prompt_indexes=None
    )
    slot.tokens = [4, 5, 6]
    slot.rounds = 2
    slot.dflash2_rounds_run = 2
    slot.dflash2_draft_total = 2
    slot.dflash2_draft_native = 0
    slot.dflash2_verify_total = 2
    slot.dflash2_verify_native = 2
    slot.dflash2_decline_counters = {"dflash2_draft_batch_multi_slot_eager": 2}
    rt = SimpleNamespace(
        drafter=None,
        dflash2=SimpleNamespace(max_tree_width=4),
        tokenizer=None,
    )
    result = slot.finalize(rt, effective_depth=0)
    assert result.stats.draft_native_rounds == 0
    assert result.stats.draft_total_rounds == 2
    assert result.stats.draft_native_pct == pytest.approx(0.0)
    assert result.stats.verify_native_pct == pytest.approx(100.0)
    assert result.stats.native_round_pct == pytest.approx(0.0)
    assert result.stats.decline_counters == {"dflash2_draft_batch_multi_slot_eager": 2}
    assert result.stats.round_decline_counters == {"dflash2_draft_batch_multi_slot_eager": 2}
    assert result.stats.top_decline_reason == "dflash2_draft_batch_multi_slot_eager"
    assert result.stats.v3_runtime_receipt["decline_counters"] == {
        "dflash2_draft_batch_multi_slot_eager": 2
    }


# ---------------------------------------------------------------------------
# #8 (P1): Concurrent Inkling streams per-step delta accounting
# ---------------------------------------------------------------------------


def test_concurrent_inkling_dflash2_streams_do_not_cross_count_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two interleaved DFlash2 streams on one shared runtime keep isolated counters."""

    class _SharedDrafter:
        def __init__(self) -> None:
            self.native_rounds = 0
            self.mlx_rounds = 0
            self.eager_rounds = 0
            self.last_route = ""
            self.last_decline: str | None = None
            self.decline_counts: dict[str, int] = {}

        def draft_replay_stats(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "native_rounds": self.native_rounds,
                "mlx_rounds": self.mlx_rounds,
                "eager_rounds": self.eager_rounds,
                "last_route": self.last_route,
                "last_decline": self.last_decline,
                "decline_counts": dict(self.decline_counts),
            }

    class _SharedVerifier:
        def __init__(self) -> None:
            self.native_rounds = 0
            self.mlx_replay_rounds = 0
            self.last_route = ""
            self.last_decline: str | None = None
            self.decline_counts: dict[str, int] = {}

        def stats(self) -> dict[str, Any]:
            return {
                "native_rounds": self.native_rounds,
                "w1_native_rounds": 0,
                "mlx_replay_rounds": self.mlx_replay_rounds,
                "fast_rounds": 0,
                "reference_rounds": 0,
                "last_route": self.last_route,
                "last_decline": self.last_decline,
                "decline_counts": dict(self.decline_counts),
            }

        def verify(self, *_a: Any, **_kw: Any) -> Any:
            return None

    class _FakeCtx:
        def __init__(self) -> None:
            self.window = 8
            self.stored = 3
            self.logical_len = 3
            self.missing_window_rows = 0

    class _SharedDFlash2:
        def __init__(self, drafter: _SharedDrafter, verifier: _SharedVerifier) -> None:
            self.drafter = drafter
            self.verifier = verifier
            self.capture_ids = (0,)
            self.max_tree_width = 4
            self.fallback_on_ctx: dict[int, set[int]] = {}
            self.calls_by_ctx: dict[int, int] = {}
            self.seen_phases: list[str] = []

        def make_context(self) -> _FakeCtx:
            return _FakeCtx()

        def step(self, *, ctx: Any, anchor_id: int, **_kw: Any) -> Any:
            self.seen_phases.append(current_attention_phase())
            cid = id(ctx)
            step_idx = self.calls_by_ctx.get(cid, 0)
            self.calls_by_ctx[cid] = step_idx + 1
            if step_idx in self.fallback_on_ctx.get(cid, set()):
                self.drafter.mlx_rounds += 1
                self.drafter.last_route = "draft_replay_fallback"
                self.drafter.last_decline = "stream_b_draft_fallback"
                self.drafter.decline_counts["dflash2_draft_stream_b_fallback"] = (
                    self.drafter.decline_counts.get("dflash2_draft_stream_b_fallback", 0) + 1
                )
                self.verifier.mlx_replay_rounds += 1
                self.verifier.last_route = "fast_mlx_fallback"
                self.verifier.last_decline = "stream_b_verify_fallback"
                self.verifier.decline_counts["dflash2_verify_stream_b_fallback"] = (
                    self.verifier.decline_counts.get("dflash2_verify_stream_b_fallback", 0) + 1
                )
            else:
                self.drafter.native_rounds += 1
                self.drafter.last_route = "draft_native_b4"
                self.drafter.last_decline = None
                self.verifier.native_rounds += 1
                self.verifier.last_route = "fast_native_w4"
                self.verifier.last_decline = None
            return SimpleNamespace(
                emitted_tokens=[int(anchor_id) + 1],
                kept_captures=None,
                proposed_nodes=3,
                accepted_drafts=0,
                tree_width=4,
                copy_spliced=False,
                draft_s=0.001,
                verify_forward_s=0.001,
                verify_s=0.002,
                last_logits=None,
                kept_rows=1,
            )

    drafter = _SharedDrafter()
    verifier = _SharedVerifier()
    dflash2 = _SharedDFlash2(drafter, verifier)
    created_ctxs: list[_FakeCtx] = []
    orig_make = dflash2.make_context

    def _tracked_make() -> _FakeCtx:
        c = orig_make()
        created_ctxs.append(c)
        return c

    dflash2.make_context = _tracked_make  # type: ignore[method-assign]

    fake_prompt = SimpleNamespace(
        trunk_cache=[],
        logits=mx.array([[[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=mx.float32),
        hidden=None,
        prompt_eval_time_s=0.001,
        suffix_tokens=3,
        cached_tokens=0,
        cache_hit=False,
        cache_source="none",
        ssd_cache_hit=False,
        ssd_cached_tokens=0,
        ssd_restore_s=0.0,
        cache_restore_time_s=0.0,
        cache_miss_reason=None,
        restore_mode="cold",
        prefill_store_snapshot={},
        restore_served={},
        gdn_boundaries=(),
    )
    monkeypatch.setattr(inkling_gen, "restore_or_prefill_prompt_state", lambda *_a, **_kw: fake_prompt)
    monkeypatch.setattr(inkling_gen, "observe_dflash2_prefill", lambda *_a, **_kw: inkling_gen.nullcontext())
    monkeypatch.setattr(inkling_gen._buffer_limits, "decode_enter", lambda: None)

    rt = SimpleNamespace(
        model=SimpleNamespace(
            config={"hidden_size": 16},
            embed_tokens=lambda x: x,
            unembed=mx.zeros((8, 16), dtype=mx.float32),
        ),
        drafter=None,
        dflash2=dflash2,
        dflash2_verifier=verifier,
        trunk_entries=0,
        tokenizer=SimpleNamespace(
            eos_token_id=99,
            decode=lambda ids, **_kw: str(ids),
            convert_tokens_to_ids=lambda _t: 98,
        ),
    )

    common_kwargs = dict(
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0),
        depth=None,
        seed=42,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        session_bank=None,
        session_id=None,
        session_restore_mode="cold",
        session_template_hash=None,
        session_draft_head_identity=None,
        session_policy_fingerprint=None,
        capture_final_state=False,
        commit_prompt_state_to_bank=False,
        vision_splice=None,
        constraint=None,
        abort_check=None,
        first_token_logprobs_top_k=None,
        store_prefix_snapshot=False,
        repetition_stop=False,
    )
    gen_a = inkling_gen.stream_body(rt, [1, 2, 3], **common_kwargs)
    gen_b = inkling_gen.stream_body(rt, [1, 2, 3], **common_kwargs)

    assert current_attention_phase() == "unknown"
    with mx.stream(mx.cpu):
        # Advance both to their first decode yield boundary.
        next(gen_a)
        assert current_attention_phase() == "unknown"
        next(gen_b)
        assert current_attention_phase() == "unknown"
        assert len(created_ctxs) == 2
        # Stream B will fall back on its second round (index 1); Stream A stays 100% native.
        dflash2.fallback_on_ctx[id(created_ctxs[1])] = {1}

        out_a = None
        out_b = None
        while out_a is None or out_b is None:
            if out_a is None:
                try:
                    next(gen_a)
                except StopIteration as stop_a:
                    out_a = stop_a.value
                assert current_attention_phase() == "unknown"
            if out_b is None:
                try:
                    next(gen_b)
                except StopIteration as stop_b:
                    out_b = stop_b.value
                assert current_attention_phase() == "unknown"

    assert current_attention_phase() == "unknown"
    assert dflash2.seen_phases == ["decode_verify"] * 4

    assert out_a.stats.draft_native_rounds == 2
    assert out_a.stats.draft_total_rounds == 2
    assert out_a.stats.draft_native_pct == pytest.approx(100.0)
    assert out_a.stats.verify_native_rounds == 2
    assert out_a.stats.verify_total_rounds == 2
    assert out_a.stats.verify_native_pct == pytest.approx(100.0)
    assert out_a.stats.native_round_pct == pytest.approx(100.0)
    assert out_a.stats.decline_counters == {}
    assert out_a.stats.inkling_draft_sampling["draft_replay"]["last_decline"] is None

    assert out_b.stats.draft_native_rounds == 1
    assert out_b.stats.draft_total_rounds == 2
    assert out_b.stats.draft_native_pct == pytest.approx(50.0)
    assert out_b.stats.verify_native_rounds == 1
    assert out_b.stats.verify_total_rounds == 2
    assert out_b.stats.verify_native_pct == pytest.approx(50.0)
    assert out_b.stats.native_round_pct == pytest.approx(50.0)
    assert out_b.stats.decline_counters == {
        "dflash2_draft_stream_b_fallback": 1,
        "dflash2_verify_stream_b_fallback": 1,
    }


def _make_fake_dflash2_stream_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    step_hook: Any = None,
) -> tuple[Any, dict[str, Any]]:
    class _FakeCtx:
        window = 8
        stored = 3
        logical_len = 3
        missing_window_rows = 0

    class _FakeDFlash2:
        capture_ids = (0,)
        max_tree_width = 4
        drafter = None

        def __init__(self) -> None:
            self.calls = 0

        def make_context(self) -> _FakeCtx:
            return _FakeCtx()

        def step(self, *, ctx: Any, anchor_id: int, **_kw: Any) -> Any:
            self.calls += 1
            if step_hook is not None:
                step_hook(ctx, anchor_id, self.calls)
            return SimpleNamespace(
                emitted_tokens=[int(anchor_id) + 1],
                kept_captures=None,
                proposed_nodes=3,
                accepted_drafts=0,
                tree_width=4,
                copy_spliced=False,
                draft_s=0.001,
                verify_forward_s=0.001,
                verify_s=0.002,
                last_logits=None,
                kept_rows=1,
            )

    fake_prompt = SimpleNamespace(
        trunk_cache=[],
        logits=mx.array([[[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=mx.float32),
        hidden=None,
        prompt_eval_time_s=0.001,
        suffix_tokens=3,
        cached_tokens=0,
        cache_hit=False,
        cache_source="none",
        ssd_cache_hit=False,
        ssd_cached_tokens=0,
        ssd_restore_s=0.0,
        cache_restore_time_s=0.0,
        cache_miss_reason=None,
        restore_mode="cold",
        prefill_store_snapshot={},
        restore_served={},
        gdn_boundaries=(),
    )
    monkeypatch.setattr(inkling_gen, "restore_or_prefill_prompt_state", lambda *_a, **_kw: fake_prompt)
    monkeypatch.setattr(inkling_gen, "observe_dflash2_prefill", lambda *_a, **_kw: inkling_gen.nullcontext())
    monkeypatch.setattr(inkling_gen._buffer_limits, "decode_enter", lambda: None)
    verifier = SimpleNamespace(stats=lambda: {}, last_route="fast_native_w4")
    rt = SimpleNamespace(
        model=SimpleNamespace(
            config={"hidden_size": 16},
            embed_tokens=lambda x: x,
            unembed=mx.zeros((8, 16), dtype=mx.float32),
        ),
        drafter=None,
        dflash2=_FakeDFlash2(),
        dflash2_verifier=verifier,
        trunk_entries=0,
        tokenizer=SimpleNamespace(
            eos_token_id=99,
            decode=lambda ids, **_kw: str(ids),
            convert_tokens_to_ids=lambda _t: 98,
        ),
    )
    kwargs = dict(
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0),
        depth=None,
        seed=42,
        stop_token_ids={99},
        token_callback=None,
        prefill_callback=None,
        session_bank=None,
        session_id=None,
        session_restore_mode="cold",
        session_template_hash=None,
        session_draft_head_identity=None,
        session_policy_fingerprint=None,
        capture_final_state=False,
        commit_prompt_state_to_bank=False,
        vision_splice=None,
        constraint=None,
        abort_check=None,
        first_token_logprobs_top_k=None,
        store_prefix_snapshot=False,
        repetition_stop=False,
    )
    return rt, kwargs


def test_interleaved_inkling_streams_restore_phase_and_v3_toggles_on_yield_close_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interleaved streams never leak attention_phase or v3_toggles across yields, FIFO exit, close, or errors."""
    monkeypatch.delenv("MTPLX_INKLING_EXP_BFLOAT_MMA", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_BFLOAT_MMA", raising=False)
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_SHORT_CONV", "1")
    monkeypatch.setattr(
        inkling_gen,
        "short_conv_8row_guard",
        lambda *_a, **_kw: (False, "w8_m5_8row_short_conv_regression_guarded"),
    )

    observed: list[tuple[int, str, str | None, str | None]] = []
    fail_on_call: set[int] = set()

    def _on_step(ctx: Any, _anchor: int, call_idx: int) -> None:
        observed.append(
            (
                id(ctx),
                current_attention_phase(),
                os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA"),
                os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV"),
            )
        )
        if call_idx in fail_on_call:
            raise RuntimeError("boom inside decode step")

    rt, kwargs = _make_fake_dflash2_stream_env(monkeypatch, step_hook=_on_step)

    # 1) Interleaved FIFO exit under an explicit outer phase ("postcommit") with distinct v3_toggles.
    with mx.stream(mx.cpu), attention_phase("postcommit"):
        gen_a = inkling_gen.stream_body(rt, [1, 2, 3], bfloat_mma=True, **kwargs)
        gen_b = inkling_gen.stream_body(rt, [1, 2, 3], bfloat_mma=False, **kwargs)
        next(gen_a)
        assert current_attention_phase() == "postcommit"
        assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
        assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"
        next(gen_b)
        assert current_attention_phase() == "postcommit"
        assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
        assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"

        out_a = out_b = None
        while out_a is None or out_b is None:
            if out_a is None:
                try:
                    next(gen_a)
                except StopIteration as done:
                    out_a = done.value
                assert current_attention_phase() == "postcommit"
                assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
                assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"
            if out_b is None:
                try:
                    next(gen_b)
                except StopIteration as done:
                    out_b = done.value
                assert current_attention_phase() == "postcommit"
                assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
                assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"

    assert current_attention_phase() == "unknown"
    assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
    assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"
    assert len(observed) == 4
    ctx_a, ctx_b = observed[0][0], observed[1][0]
    assert ctx_a != ctx_b
    assert [row[1:] for row in observed if row[0] == ctx_a] == [("decode_verify", "1", "0")] * 2
    assert [row[1:] for row in observed if row[0] == ctx_b] == [("decode_verify", "0", "0")] * 2
    assert out_a.stats.inkling_draft_sampling["v3_toggles"]["bfloat_mma"] is True
    assert out_b.stats.inkling_draft_sampling["v3_toggles"]["bfloat_mma"] is False

    # 2) Early .close() while suspended leaves phase and env clean; sibling finishes cleanly.
    observed.clear()
    with mx.stream(mx.cpu):
        gen_c = inkling_gen.stream_body(rt, [1, 2, 3], bfloat_mma=True, **kwargs)
        gen_d = inkling_gen.stream_body(rt, [1, 2, 3], bfloat_mma=False, **kwargs)
        next(gen_c)
        next(gen_d)
        gen_c.close()
        assert current_attention_phase() == "unknown"
        assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
        assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"
        out_d = inkling_gen.run_alone(gen_d)
        assert len(out_d.tokens) == 3
    assert current_attention_phase() == "unknown"
    assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
    assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"

    # 3) Exception inside decode step and external .throw() on suspended generator restore cleanly.
    with mx.stream(mx.cpu):
        fail_on_call.add(rt.dflash2.calls + 1)
        gen_err = inkling_gen.stream_body(rt, [1, 2, 3], bfloat_mma=True, **kwargs)
        next(gen_err)
        with pytest.raises(RuntimeError, match="boom inside decode step"):
            next(gen_err)
        assert current_attention_phase() == "unknown"
        assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
        assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"

        gen_throw = inkling_gen.stream_body(rt, [1, 2, 3], bfloat_mma=True, **kwargs)
        next(gen_throw)
        with pytest.raises(ValueError, match="cancelled externally"):
            gen_throw.throw(ValueError("cancelled externally"))
        assert current_attention_phase() == "unknown"
        assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
        assert os.environ.get("MTPLX_INKLING_PROMPT_SHORT_CONV") == "1"


def test_inkling_program_requests_shared_streams_and_batch_decode_preserve_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSpark program requests, multi-stream shared rounds/commits, and batch decode keep decode_verify without leaking."""
    from mtplx.models.inkling.fast import round_program, shared_commit, shared_round
    from mtplx.models.inkling.fast.decoder import FastPending

    monkeypatch.delenv("MTPLX_INKLING_EXP_BFLOAT_MMA", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_BFLOAT_MMA", raising=False)
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "0")

    # 1) RoundRequest / VerifyRequest / CommitRequest preserve decode_verify + per-stream env and restore on return/error.
    seen_req: list[tuple[str, str, str | None]] = []

    def _fake_rp_serve(*_a: Any, **_kw: Any) -> str:
        seen_req.append(("round", current_attention_phase(), os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA")))
        return "served_round"

    monkeypatch.setattr(round_program, "serve", _fake_rp_serve)
    stub_rt = SimpleNamespace(
        verify=lambda _b, _c: (
            seen_req.append(("verify", current_attention_phase(), os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA")))
            or ("rows", "feats", None)
        ),
        commit=lambda *_a: seen_req.append(
            ("commit", current_attention_phase(), os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA"))
        ),
        fast=SimpleNamespace(
            finish_commit=lambda *_a: seen_req.append(
                ("finish", current_attention_phase(), os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA"))
            )
        ),
    )
    env_on = {"MTPLX_INKLING_EXP_BFLOAT_MMA": "1"}
    rreq = inkling_gen.RoundRequest(
        stub_rt, 1, [], 2, position=4, seed=1, temperature=0.0, draft_temperature=0.0,
        commit=False, stops=(), remaining=4, env_overrides=env_on,
    )
    vreq = inkling_gen.VerifyRequest(stub_rt, [1, 2, 3], [], env_overrides=env_on)
    creq = inkling_gen.CommitRequest(stub_rt, [], None, None, 2, 3, env_overrides=env_on)
    assert rreq.serve() == "served_round"
    assert vreq.serve() == ("rows", "feats", None)
    creq.serve()
    creq.finish()
    assert seen_req == [
        ("round", "decode_verify", "1"),
        ("verify", "decode_verify", "1"),
        ("commit", "decode_verify", "1"),
        ("finish", "decode_verify", "1"),
    ]
    assert current_attention_phase() == "unknown"
    assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None

    # 2) streams.run_round shared verify + shared commit run under decode_verify even inside outer prefill
    #    (as during between_chunks()), and conflicting per-stream env overrides decline sharing safely.
    shared_seen: list[tuple[str, str, str | None]] = []

    def _fake_shared_serve(_rt: Any, requests: list[Any], **_kw: Any) -> list[Any]:
        shared_seen.append(("shared_round", current_attention_phase(), os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA")))
        return [("shared", r.proposals) for r in requests]

    def _fake_write_together(requests: list[Any]) -> tuple[list[Any], list[Any]]:
        shared_seen.append(("shared_commit", current_attention_phase(), os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA")))
        return list(requests), []

    monkeypatch.setattr(shared_round, "serve", _fake_shared_serve)
    monkeypatch.setattr(shared_commit, "write_together", _fake_write_together)

    def _make_shared_body(env_ov: dict[str, str] | None):
        def _body():
            tokens: list[int] = []
            cache: list[list[int]] = [[], []]
            yield inkling_gen.Boundary(tokens, cache, 4)
            _ = yield inkling_gen.RoundRequest(
                stub_rt, 0, cache, 2, position=4, seed=1, temperature=0.0, draft_temperature=0.0,
                commit=False, stops=(), remaining=4, env_overrides=env_ov,
            )
            pending = FastPending(SimpleNamespace(), [object()], 3)
            yield inkling_gen.CommitRequest(stub_rt, cache, None, pending, 2, 3, env_overrides=env_ov)
            tokens.append(1)
            return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())

        return _body()

    rt_stream = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None)
    monkeypatch.setattr(
        inkling_streams,
        "_scoped_body",
        lambda _rt, _prompt, kw: _make_shared_body(kw.get("env_ov")),
    )
    with attention_phase("prefill"):
        s1 = inkling_streams.open_stream(rt_stream, [1, 2], env_ov=env_on, max_tokens=4)
        s2 = inkling_streams.open_stream(rt_stream, [1, 2], env_ov=env_on, max_tokens=4)
        rec = inkling_streams.run_round(rt_stream, [s1, s2])
        assert current_attention_phase() == "prefill"
        assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None
        assert rec.route == "shared"
    assert current_attention_phase() == "unknown"
    assert shared_seen == [
        ("shared_round", "decode_verify", "1"),
        ("shared_commit", "decode_verify", None),
    ]

    # Conflicting dynamic overrides decline shared batching so each stream runs alone with its own env.
    shared_seen.clear()
    seen_req.clear()
    s3 = inkling_streams.open_stream(rt_stream, [1, 2], env_ov={"MTPLX_INKLING_EXP_BFLOAT_MMA": "1"}, max_tokens=4)
    s4 = inkling_streams.open_stream(rt_stream, [1, 2], env_ov={"MTPLX_INKLING_EXP_BFLOAT_MMA": "0"}, max_tokens=4)
    rec_conflict = inkling_streams.run_round(rt_stream, [s3, s4])
    assert rec_conflict.route == "sequential"
    assert shared_seen == []
    assert [e for e in seen_req if e[0] == "round"] == [
        ("round", "decode_verify", "1"),
        ("round", "decode_verify", "0"),
    ]
    assert current_attention_phase() == "unknown"
    assert os.environ.get("MTPLX_INKLING_EXP_BFLOAT_MMA") is None

    # 3) batch_generation._step_batch_round runs under decode_verify and restores on both return and error.
    batch_phases: list[str] = []

    class _BatchStubRt:
        drafter = None
        dflash2 = None
        trunk_entries = 0
        tokenizer = None

        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail

        def verify_batch(self, blocks: Any, _cache: Any) -> tuple[Any, list[Any], list[Any]]:
            batch_phases.append(current_attention_phase())
            if self.fail:
                raise RuntimeError("batch verify boom")
            b = int(blocks.shape[0])
            logits = mx.zeros((b, 1, 8), dtype=mx.float32)
            logits[:, :, 3] = 5.0
            return logits, [], []

        def commit_batch(self, *_a: Any, **_kw: Any) -> None:
            batch_phases.append(current_attention_phase())

    def _slot(req_id: str) -> Any:
        req = inkling_batch.InklingBatchRequest(
            request_id=req_id,
            prompt_ids=[1, 2],
            max_tokens=4,
            sampler=SamplerConfig(temperature=0.0),
        )
        sl = inkling_batch._BatchSlot(req, stop_tokens=frozenset(), verify_rows=1, prompt_indexes=None)
        sl.tokens = [2]
        return sl

    with mx.stream(mx.cpu):
        still, done = inkling_batch._step_batch_round(_BatchStubRt(), [_slot("a"), _slot("b")], [], effective_depth=0)
        assert len(still) == 2 and done == []
        assert current_attention_phase() == "unknown"
        assert batch_phases == ["decode_verify", "decode_verify"]

        batch_phases.clear()
        with pytest.raises(RuntimeError, match="batch verify boom"):
            inkling_batch._step_batch_round(_BatchStubRt(fail=True), [_slot("c")], [], effective_depth=0)
        assert current_attention_phase() == "unknown"
        assert batch_phases == ["decode_verify"]

    # 4) Interleaved DSpark stream_body generators (non-DFlash2 loop) keep decode_verify during propose/verify/commit
    #    and never leak across Boundary / CommitRequest yields or FIFO exit.
    from mtplx.generation import PromptState

    dspark_phases: list[tuple[str, str]] = []

    class _DSparkRt:
        trunk_entries = 1
        dflash2 = None
        model = None
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _s: 7, decode=lambda ids: str(ids))

        def __init__(self) -> None:
            self.drafter = SimpleNamespace(
                width=4,
                propose=lambda *_a, **_kw: (
                    dspark_phases.append(("propose", current_attention_phase())) or mx.array([2, 3], dtype=mx.int32)
                ),
            )

        def _scores(self, tok: int) -> mx.array:
            row = [-8.0] * 8
            row[(int(tok) + 1) % 8] = 6.0
            return mx.array(row, dtype=mx.float32)

        def verify(self, block: Any, _cache: Any) -> tuple[mx.array, list[mx.array], Any]:
            dspark_phases.append(("verify", current_attention_phase()))
            ids = block.tolist() if hasattr(block, "tolist") else list(block)
            rows = mx.stack([self._scores(t) for t in ids])
            tapes = SimpleNamespace(panel=(object(), 0))
            return rows, [mx.zeros((1, len(ids), 1))], tapes

        def commit(self, *_a: Any) -> None:
            dspark_phases.append(("commit", current_attention_phase()))

    dspark_rt = _DSparkRt()
    monkeypatch.setattr(
        inkling_gen,
        "restore_or_prefill_prompt_state",
        lambda *_a, **_kw: PromptState(
            [[1, 2], [1, 2]], dspark_rt._scores(2)[None, None], mx.zeros((1, 1, 1)), None, (1, 2), 0.0, suffix_tokens=2
        ),
    )
    monkeypatch.setattr(inkling_gen._buffer_limits, "decode_enter", lambda: None)
    dspark_kwargs = dict(
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0, presence_penalty=0.1),
        depth=2,
        seed=7,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        session_bank=None,
        session_id=None,
        session_restore_mode="cold",
        session_template_hash=None,
        session_draft_head_identity=None,
        session_policy_fingerprint=None,
        capture_final_state=False,
        commit_prompt_state_to_bank=False,
        vision_splice=None,
        constraint=None,
        abort_check=None,
        first_token_logprobs_top_k=None,
        store_prefix_snapshot=False,
        repetition_stop=False,
    )
    with mx.stream(mx.cpu):
        ga = inkling_gen.stream_body(dspark_rt, [1, 2], **dspark_kwargs)
        gb = inkling_gen.stream_body(dspark_rt, [1, 2], **dspark_kwargs)
        yielded_kinds: list[str] = []
        done_a = done_b = None
        reply_a = reply_b = None
        while done_a is None or done_b is None:
            if done_a is None:
                try:
                    msg = ga.send(reply_a)
                    yielded_kinds.append(type(msg).__name__)
                    assert current_attention_phase() == "unknown"
                    reply_a = msg.serve() if isinstance(msg, inkling_gen.PROGRAM_REQUESTS) else None
                    assert current_attention_phase() == "unknown"
                except StopIteration as stop_a:
                    done_a = stop_a.value
                    assert current_attention_phase() == "unknown"
            if done_b is None:
                try:
                    msg = gb.send(reply_b)
                    yielded_kinds.append(type(msg).__name__)
                    assert current_attention_phase() == "unknown"
                    reply_b = msg.serve() if isinstance(msg, inkling_gen.PROGRAM_REQUESTS) else None
                    assert current_attention_phase() == "unknown"
                except StopIteration as stop_b:
                    done_b = stop_b.value
                    assert current_attention_phase() == "unknown"
    assert "Boundary" in yielded_kinds and "CommitRequest" in yielded_kinds
    assert dspark_phases and all(phase == "decode_verify" for _stage, phase in dspark_phases)
    assert {"propose", "verify", "commit"} <= {stage for stage, _phase in dspark_phases}
    assert current_attention_phase() == "unknown"


# ---------------------------------------------------------------------------
# #7 (P1): Optional drafter Hub pre-check timeout
# ---------------------------------------------------------------------------


def test_optional_drafter_hub_precheck_passes_bounded_timeout_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_timeouts: list[float | None] = []

    class _FakeApi:
        def model_info(self, *, repo_id: str, revision: str | None = None, files_metadata: bool = False, token: Any = None, timeout: float | None = None):
            seen_timeouts.append(timeout)
            raise httpx.ReadTimeout("simulated hung proxy")

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeApi)
    monkeypatch.setattr(hf_loader, "hf_token_for_download", lambda: False)
    sha, files = hf_loader._query_repo_snapshot(
        "Youssofal/Qwen4-35B-A3B-DFlash2-Drafter", revision="main", timeout=5.0
    )
    assert sha is None and files is None
    assert seen_timeouts == [5.0]

    # Verify _maybe_auto_fetch_optional_drafter passes timeout <= 5.0 and falls back cleanly.
    pack = tmp_path / "pack"
    pack.mkdir()
    captured: dict[str, Any] = {}

    def _fake_query(repo_id: str, *, revision: str | None = None, timeout: float | None = None):
        captured["repo_id"] = repo_id
        captured["revision"] = revision
        captured["timeout"] = timeout
        return None, None

    from mtplx import model_updates

    monkeypatch.setattr(
        model_updates,
        "optional_drafter_status",
        lambda *_a, **_kw: {
            "available": True,
            "installed": False,
            "default_in_lossless": True,
            "family": "qwen4_moe",
            "repo_id": "Youssofal/Qwen4-35B-A3B-DFlash2-Drafter",
            "revision": "main",
        },
    )
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 128 << 30)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)  # a Mac told to stay offline does not ask at all
    monkeypatch.setattr(hf_loader, "use_system_trust_store", lambda: None)
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", _fake_query)

    res = public_cmd._maybe_auto_fetch_optional_drafter(
        pack, emit_stderr_note=False
    )
    assert res["attempted"] is False
    assert res["skipped_reason"] == "hub_unreachable"
    assert captured["timeout"] is not None
    assert 0.0 < float(captured["timeout"]) <= 5.0


# ---------------------------------------------------------------------------
# #9 (P1) & #18 (P2): Cold custom vision in jit_router + catalog identity in codex_models
# ---------------------------------------------------------------------------


def _make_custom_model_dir(root: Path, *, with_vision: bool) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {"model_type": "qwen3_5", "text_config": {"hidden_size": 1024}}
    weight_map: dict[str, str] = {"model.language_model.embed_tokens.weight": "model.safetensors"}
    if with_vision:
        cfg["vision_config"] = {
            "spatial_merge_size": 2,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "out_hidden_size": 1024,
        }
        weight_map["model.visual.patch_embed.proj.weight"] = "model.safetensors"
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    (root / "model.safetensors").write_bytes(b"weights")
    return root


def test_jit_router_cold_custom_local_folder_probes_vision_capability(tmp_path: Path) -> None:
    vision_dir = _make_custom_model_dir(tmp_path / "custom-vl-checkpoint", with_vision=True)
    text_dir = _make_custom_model_dir(tmp_path / "custom-text-checkpoint", with_vision=False)

    discovered = jit_router.discover_models(
        cache_dir=str(tmp_path / "empty-cache"),
        search_dirs=[],
        allow=[str(vision_dir), str(text_dir)],
    )
    assert len(discovered) == 2

    class _ColdSupervisor:
        def snapshot(self):
            return None, None

        def models(self, *, refresh: bool = False):
            return discovered

        def retrieval_models(self, capability: str):
            return []

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(_ColdSupervisor(), api_key=None)
    )
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn.request("GET", "/v1/models?client_version=0.175.0")
            resp = conn.getresponse()
            assert resp.status == 200
            payload = json.loads(resp.read())
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()

    by_slug = {m["slug"]: m for m in payload["models"]}
    assert by_slug["custom-vl-checkpoint"]["input_modalities"] == ["text", "image"]
    assert by_slug["custom-vl-checkpoint"]["supports_image_detail_original"] is True
    assert by_slug["custom-vl-checkpoint"]["web_search_tool_type"] == "text_and_image"
    assert by_slug["custom-text-checkpoint"]["input_modalities"] == ["text"]
    assert by_slug["custom-text-checkpoint"]["supports_image_detail_original"] is False

    by_data = {m["id"]: m for m in payload["data"]}
    assert by_data["custom-vl-checkpoint"]["supports_vision"] is True
    assert by_data["custom-text-checkpoint"]["supports_vision"] is False


def test_codex_models_applies_catalog_identity_check_before_fallbacks(tmp_path: Path) -> None:
    research = tmp_path / "Inkling-2-Mini-MTPLX-Optimized-Quality"
    research.mkdir()
    (research / "config.json").write_text("{}", encoding="utf-8")
    (research / "model.safetensors").write_bytes(b"weights")
    (research / "mtplx-pack.json").write_text(
        json.dumps(
            {
                "display_name": "Inkling 2 Mini Research Q8 Experts",
                "recipe": "research-all-q8",
                "source": "thinkingmachines/Inkling-2-Mini",
            }
        ),
        encoding="utf-8",
    )

    for kwargs in (
        {"model_id": "inkling-2-mini-mtplx-optimized-quality", "model_path": research},
        {"model_id": "Inkling-2-Mini-MTPLX-Optimized-Quality", "model_ref": str(research)},
        {
            "model_id": "custom-local-id",
            "model_path": research,
            "model_ref": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
        },
    ):
        name, _desc, vis = codex_models.resolve_model_catalog_and_display(**kwargs)
        assert name == "Inkling 2 Mini Research Q8 Experts", kwargs
        assert vis is None

    # Bare folder with no mtplx-pack.json under an official Inkling name is also rejected.
    bare = tmp_path / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality"
    bare.mkdir()
    (bare / "config.json").write_text("{}", encoding="utf-8")
    (bare / "model.safetensors").write_bytes(b"weights")
    bare_name, _desc, bare_vis = codex_models.resolve_model_catalog_and_display(
        model_id="inkling-2-mini-mtplx-optimized-quality",
        model_path=bare,
        model_ref=str(bare),
    )
    assert bare_name == "inkling-2-mini-mtplx-optimized-quality"
    assert bare_vis is None

    # A genuine stamped official pack still resolves to the official catalog entry.
    official = tmp_path / "MTPLX-Inkling-2-Mini-Optimized-Quality"
    official.mkdir()
    (official / "config.json").write_text("{}", encoding="utf-8")
    (official / "model.safetensors").write_bytes(b"weights")
    (official / "mtplx-pack.json").write_text(
        json.dumps(
            {
                "display_name": "Inkling 2 Mini Optimized Quality",
                "recipe": "quality",
                "source": "thinkingmachines/Inkling-2-Mini",
            }
        ),
        encoding="utf-8",
    )
    off_name, _desc, off_vis = codex_models.resolve_model_catalog_and_display(
        model_id="mtplx-inkling-2-mini-optimized-quality",
        model_path=official,
    )
    assert off_name == "Inkling 2 Mini Optimized Quality"
    assert off_vis is True


# ---------------------------------------------------------------------------
# #12 (P1): DeepSeek saved-pick reconciliation in shared Python launcher
# ---------------------------------------------------------------------------


def test_deepseek_python_launcher_reconciles_stale_pick_in_plan_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_home = tmp_path / "custom-dsh-home"
    custom_home.mkdir(parents=True)
    settings = custom_home / "settings.yaml"
    remembered = (
        "ui-onboarding:\n"
        "  welcomeNoticeVersion: 2026-08-13.1\n"
        "agent-default-model:\n"
        "  provider: mtplx\n"
        "  model: mtplx-qwen4-35b-a3b-optimized-quality\n"
        "theme:\n"
        "  name: dark\n"
    )
    settings.write_text(remembered, encoding="utf-8")

    # Matching model leaves settings.yaml untouched.
    same_plan = dh.build_web_plan(
        base_url="http://127.0.0.1:8000",
        model_id="mtplx-qwen4-35b-a3b-optimized-quality",
        port=4321,
        home=custom_home,
        overlay=tmp_path / "mtplx.patch.yml",
    )
    dh.write_files(same_plan)
    assert settings.read_text(encoding="utf-8") == remembered

    # Switching packs drops the stale agent-default-model block in the plan's actual home.
    switched_plan = dh.build_web_plan(
        base_url="http://127.0.0.1:8000",
        model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32",
        port=4321,
        home=custom_home,
        overlay=tmp_path / "mtplx.patch.yml",
    )
    dh.write_files(switched_plan)
    expected_after = (
        "ui-onboarding:\n"
        "  welcomeNoticeVersion: 2026-08-13.1\n"
        "theme:\n"
        "  name: dark\n"
    )
    assert settings.read_text(encoding="utf-8") == expected_after

    # Terminal launcher path also reconciles stale picks in plan["env"]["DSH_HOME"].
    settings.write_text(remembered, encoding="utf-8")
    term_plan = dh.build_terminal_plan(
        base_url="http://127.0.0.1:8000",
        model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32",
        port=4322,
        home=custom_home,
        overlay=tmp_path / "mtplx.patch.yml",
    )
    monkeypatch.setattr(ac, "resolve_executable", lambda _c: "/usr/local/bin/dsh")
    from mtplx import client_opening

    monkeypatch.setattr(
        client_opening,
        "terminal_for",
        lambda *_a, **_kw: SimpleNamespace(terminal="Terminal", terminal_name="Terminal", note=None),
    )
    monkeypatch.setattr(client_opening, "open_script", lambda *_a, **_kw: {"ok": True})
    result = ac.open_in_terminal(
        term_plan, workspace=str(tmp_path), handoff_dir_override=tmp_path / "handoffs"
    )
    assert result["ok"] is True
    assert settings.read_text(encoding="utf-8") == expected_after

    # Shared open_deepseek_harness_web path (used by `mtplx start` and `mtplx connect --open`)
    # also reconciles the stale pick inside the plan's actual home before starting dsh web.
    settings.write_text(remembered, encoding="utf-8")
    monkeypatch.setattr(dh, "root_dir", lambda: tmp_path)
    monkeypatch.setattr(dh, "home_dir", lambda: custom_home)
    monkeypatch.setattr(dh, "overlay_path", lambda: tmp_path / "mtplx.patch.yml")
    monkeypatch.setattr(
        dh,
        "dump_config",
        lambda *_a, **_kw: {"ok": True, "text": "- id: timer\n  name: '@deepseek-ai/cordis-plugin-timer'\n"},
    )
    monkeypatch.setattr(dh, "start_web", lambda *_a, **_kw: {"ok": True, "pid": 1234, "url": "http://127.0.0.1:4321/"})
    web_res = ac.open_deepseek_harness_web(
        base_url="http://127.0.0.1:8000",
        model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32",
        context_window=65536,
        api_key=None,
        vision=True,
        workspace=str(tmp_path),
    )
    assert web_res["ok"] is True
    assert settings.read_text(encoding="utf-8") == expected_after
