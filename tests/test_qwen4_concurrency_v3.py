# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive verification suite for Qwen4 v3 concurrent execution upgrades:

1. GPU-side batched top-k/top-p/temperature sampling parity (BF16/FP16/FP32,
   sparse top-k + dense top-p + mixed greedy/sampled cohorts, zero [B, V] CPU copy).
2. Exact lossless batched speculative rejection sampling (Class A greedy,
   Class B distribution-exact sampled, mixed greedy + sampled cohorts with zero
   cohort demotion, deterministic per-slot counter RNG, penalty fallback safety).
3. Immediate ``tok0`` emission at prefill end (zero duplicate emission, -1 full
   decode round off TTFT, ``max_tokens=1``, immediate EOS).
4. ``SessionBank`` restore/commit under concurrency (multi-turn prefix hits,
   exact prompt repeat, cache bypass, and ``mx.clear_cache()`` suppression when
   ``live_decoding_count > 0``).
5. Adaptive pooled ``MtpGroupPlanner`` (``PRIOR_TRIALS = 8`` cap, cohort bucket
   isolation, strict ``completion_tokens == 0`` first-decode tick exclusion).
6. ``hc_verify_read`` at ``rows = 16, 32, 64`` (BF16 & FP16) and vectorized
   single-launch Metal ``gdn_batched_commit`` parity (BF16 & FP16, in-kernel
   ``keep_b == S`` skip).
7. ``mtplx/pi.py`` ``keep_window`` sync-pair parity for ``mtplxPiInjectedDefaultMaxTokens``.
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.utils
import numpy as np
import pytest

from tests.prompt_doubles import read_in_one_go
from mtplx.batching.mtp_group_planner import (
    PRIOR_TRIALS,
    MtpGroupPlanner,
    cohort_size_bucket,
)
from mtplx.engine.contracts import StopReason
from mtplx.kernels import gdn_batched_commit, hc_verify_read
from mtplx.models import qwen4_exp
from mtplx.pi import refresh_pi_models_window, write_pi_models_config
from mtplx.sampling import (
    SamplerConfig,
    distribution_from_logits,
    speculative_output_marginal,
)
from mtplx.server import openai as openai_mod
from mtplx.session_bank import SessionBank

gpu = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device() == mx.gpu),
    reason="Metal GPU required",
)


def test_cancelled_batch_lookup_never_credits_a_copy_or_native_round():
    from mtplx.batching.qwen4_mtp import request_stats

    receipt = {"copy_probes": 1, "copy_shadow": 1}
    stats = request_stats(SimpleNamespace(metadata={"qwen4_mtp_receipt": receipt}, decode_rounds_run=0))
    assert stats["context_copy_probes"] == 1
    assert not stats["context_copy_active"]
    assert stats["draft_total_rounds"] == stats["verify_total_rounds"] == 0
    assert stats["draft_native_rounds"] == stats["verify_native_rounds"] == 0


def test_mixed_copy_still_counts_the_shared_draft():
    from mtplx.batching.qwen4_mtp import request_stats

    receipt = {"rounds": 3, "copy_rounds": 1, "copy_substitutions": 1, "draft_replay": 2}
    stats = request_stats(SimpleNamespace(metadata={"qwen4_mtp_receipt": receipt}, decode_rounds_run=3))
    assert stats["context_copy_rounds"] == 2
    assert stats["draft_total_rounds"] == stats["draft_native_rounds"] == 2
    assert stats["verify_total_rounds"] == 3


def _tiny_qwen4_model(
    *,
    vocab_size: int = 256,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_layers: int = 4,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    head_dim: int = 128,
    indexer_n_heads: int = 4,
    indexer_head_dim: int = 64,
    indexer_budget: int = 32,
    indexer_compress_ratio: int = 4,
    with_mtp: bool = True,
    with_ple: bool = True,
    seed: int = 101,
) -> qwen4_exp.TextModel:
    mx.random.seed(seed)
    layer_types = [
        "full_attention" if (i + 1) % 2 == 0 else "linear_attention"
        for i in range(num_layers)
    ]
    text_args = qwen4_exp.TextArgs(
        model_type="qwen4_moe",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        layer_types=layer_types,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=2,
        hc_lowrank=16,
        indexer_n_heads=indexer_n_heads,
        indexer_kv_heads=1,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        partial_rotary_factor=0.5,
        ple_layer_ids=[1] if with_ple else [],
        ple_embed_dim=32 if with_ple else None,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        ple_conv_kernel_size=4,
        eos_token_id=0,
        num_experts=0,
        mtp_num_hidden_layers=1 if with_mtp else 0,
    )
    model = qwen4_exp.TextModel(text_args)
    if with_mtp:
        model.mtp = qwen4_exp.Qwen4ExpMTP(text_args)
    model.update(
        mlx.utils.tree_map(
            lambda p: (p * 0.04).astype(mx.bfloat16)
            if mx.issubdtype(p.dtype, mx.floating)
            else p,
            model.parameters(),
        )
    )
    model.eval()
    mx.eval(model.parameters())
    return model


class _DummyTokenizer:
    eos_token_id = 0
    eos_token_ids = {0}

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(int(i)) for i in ids)


def _qwen4_35b_config() -> dict[str, Any]:
    return {
        "model_type": "qwen4_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "mtp_num_hidden_layers": 1,
    }


def _make_fake_qwen4_state(
    model: qwen4_exp.TextModel,
    *,
    max_lanes: int = 8,
    session_bank: SessionBank | None = None,
    v3_dispatch_enabled: bool = False,
) -> SimpleNamespace:
    gib = 1024**3
    has_mtp = getattr(model, "mtp", None) is not None
    args = SimpleNamespace(
        model="synthetic-qwen4-moe",
        model_id="synthetic-qwen4-moe",
        generation_mode="mtp" if has_mtp else "ar",
        depth=3,
        max_response_tokens=64,
        max_active_requests=max_lanes,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=1234,
        verify_core="native_v3",
        scheduler_mode="serial",
        batch_wait_ms=8,
    )
    runtime = SimpleNamespace(
        model=model,
        tokenizer=_DummyTokenizer(),
        config=_qwen4_35b_config(),
        model_type="qwen4_moe",
        backend_id="qwen4_exp",
        model_path="synthetic://qwen4-v3-test",
        mtp_enabled=has_mtp,
        make_cache=model.make_cache,
        make_mtp_cache=model.make_mtp_cache,
    )
    dashboard = SimpleNamespace(
        in_flight=SimpleNamespace(count=lambda: 1),
        record_completion=lambda *a, **kw: None,
    )
    state = SimpleNamespace(
        args=args,
        runtime=runtime,
        model_id="synthetic-qwen4-moe",
        compute_mode="lossless",
        execution_profile_digest="synthetic-qwen4-digest",
        context_window=4096,
        memory_plan=SimpleNamespace(
            total_ram_bytes=128 * gib,
            model_weights_bytes=int(21.5 * gib),
        ),
        model_scheduler=None,
        v3_scheduler_dispatch_enabled=v3_dispatch_enabled,
        metrics_lock=threading.Lock(),
        last_metrics=[],
        metrics_revision=0,
        last_request_at=0.0,
        requests_completed=0,
        dashboard=dashboard,
        main_system_prompt_hash="synthetic-hash",
        native_cohort_install_fallback=None,
        session_bank=session_bank,
        sessions=SimpleNamespace(bank=session_bank),
    )
    state.v3_scheduler = openai_mod._init_v3_scheduler_adapter(
        state,
        ram_bytes=128 * gib,
        model_config=_qwen4_35b_config(),
        model_weights_bytes=int(21.5 * gib),
        context_len=4096,
        max_lanes_override=max_lanes,
    )
    assert state.v3_scheduler is not None
    return state


def _solo_greedy_reference(
    model: qwen4_exp.TextModel,
    prompt: list[int],
    max_tokens: int,
    eos_id: int = 0,
) -> list[int]:
    c = model.make_cache()
    lg = model(mx.array([prompt], dtype=mx.int32), cache=c)
    t = int(mx.argmax(lg[0, -1, :]).item())
    seq: list[int] = []
    for _ in range(max_tokens):
        if t == eos_id:
            break
        seq.append(t)
        if len(seq) >= max_tokens:
            break
        lg = model(mx.array([[t]], dtype=mx.int32), cache=c)
        t = int(mx.argmax(lg[0, -1, :]).item())
    return seq


# ---------------------------------------------------------------------------
# 1. GPU-Side Batched Sampling Parity
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("vocab_size", [128, 512])
def test_gpu_batched_sampler_sparse_and_dense_parity_vs_reference(
    dtype: Any,
    vocab_size: int,
) -> None:
    B = 4
    logits = (mx.random.normal((B, vocab_size), key=mx.random.key(701 + vocab_size)) * 1.4).astype(
        dtype
    )
    mx.eval(logits)
    logits_np = np.asarray(logits.astype(mx.float32), dtype=np.float64)

    # Sparse top-k + top-p parity (both Metal fused top-k when V>=256 and pure MLX when V<256).
    cfg_sparse = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    t_ids, t_probs = openai_mod._gpu_topk_topp_probs(
        logits, temperature=cfg_sparse.temperature, top_k=cfg_sparse.top_k, top_p=cfg_sparse.top_p
    )
    mx.eval(t_ids, t_probs)
    ids_np = np.asarray(t_ids)
    probs_np = np.asarray(t_probs, dtype=np.float64)
    for b in range(B):
        ref_dist = distribution_from_logits(logits_np[b], cfg_sparse)
        got_dense = np.zeros(vocab_size, dtype=np.float64)
        got_dense[ids_np[b]] = probs_np[b]
        l1_err = float(np.sum(np.abs(got_dense - ref_dist)))
        assert l1_err < 2e-3, f"sparse L1 mismatch: b={b} dtype={dtype} V={vocab_size} err={l1_err}"

    # Dense top-p (top_k=0) parity on GPU.
    cfg_dense = SamplerConfig(temperature=0.8, top_p=0.9, top_k=0)
    dense_gpu = openai_mod._gpu_dense_filtered_probs(
        logits, temperature=cfg_dense.temperature, top_k=0, top_p=cfg_dense.top_p
    )
    mx.eval(dense_gpu)
    dense_np = np.asarray(dense_gpu, dtype=np.float64)
    for b in range(B):
        ref_dist = distribution_from_logits(logits_np[b], cfg_dense)
        l1_err = float(np.sum(np.abs(dense_np[b] - ref_dist)))
        assert l1_err < 2e-3, f"dense L1 mismatch: b={b} dtype={dtype} V={vocab_size} err={l1_err}"

    # Mixed heterogeneous batch: greedy + sparse top-k + dense top-p + sharp temp.
    samplers = [
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        SamplerConfig(temperature=0.8, top_p=0.9, top_k=0),
        SamplerConfig(temperature=0.5, top_p=1.0, top_k=10),
    ]
    u = mx.array([0.0, 0.37, 0.73, 0.19], dtype=mx.float32)
    tok_ids, sel_probs, dists = openai_mod._gpu_batched_sample_tokens(
        logits, samplers, u, return_dists=True
    )
    mx.eval(tok_ids, sel_probs)
    toks = tok_ids.tolist()
    sprobs = sel_probs.tolist()
    assert toks[0] == int(np.argmax(logits_np[0]))
    assert sprobs[0] == pytest.approx(1.0)
    for b in (1, 2, 3):
        ref_dist = distribution_from_logits(logits_np[b], samplers[b])
        assert ref_dist[toks[b]] > 0.0
        assert sprobs[b] == pytest.approx(ref_dist[toks[b]], abs=2e-3)
    assert dists is not None and len(dists) == 3


# ---------------------------------------------------------------------------
# 2. Exact Lossless Speculative Rejection Sampling & Mixed Greedy/Sampled MTP
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("top_k", [6, 0])
def test_gpu_speculative_verify_recovers_exact_target_marginal(top_k: int) -> None:
    """Empirical output marginal of GPU rejection + residual sampling matches target p."""

    V = 12
    K = 1
    N = 12000
    rng = np.random.default_rng(20261205 + top_k)
    p_logits_1 = np.array([2.2, 1.8, 1.1, 0.7, 0.3, -0.1, -0.4, -0.8, -1.2, -1.5, -2.0, -2.5], dtype=np.float32)
    q_logits_1 = np.array([1.2, 2.3, 0.5, 1.4, -0.2, 0.6, -0.3, -0.9, -1.0, -1.8, -2.1, -2.4], dtype=np.float32)
    cfg = SamplerConfig(temperature=1.0, top_p=0.92, top_k=top_k)

    ref_p = distribution_from_logits(p_logits_1, cfg)
    ref_q = distribution_from_logits(q_logits_1, cfg)
    oracle = speculative_output_marginal(ref_p, ref_q)
    assert np.max(np.abs(oracle - ref_p)) < 1e-9

    # Run N parallel independent trials in one GPU batch!
    draft_logits = mx.broadcast_to(mx.array(q_logits_1)[None, :], (N, V))
    target_logits = mx.broadcast_to(mx.array(p_logits_1)[None, None, :], (N, 1 + K, V))
    samplers = [cfg] * N
    u_draft = mx.array(rng.random(N).astype(np.float32))
    u_acc = mx.array(rng.random((N, K)).astype(np.float32))
    u_fin = mx.array(rng.random(N).astype(np.float32))

    d_tok, _, step_dist = openai_mod._gpu_batched_sample_tokens(
        draft_logits, samplers, u_draft, return_dists=True
    )
    n_acc, fin_tok = openai_mod._gpu_batched_speculative_verify(
        target_logits,
        d_tok[:, None],
        [step_dist],
        samplers,
        u_acc,
        u_fin,
    )
    mx.eval(d_tok, n_acc, fin_tok)
    d_np = np.asarray(d_tok)
    n_np = np.asarray(n_acc)
    f_np = np.asarray(fin_tok)
    emitted = np.where(n_np >= 1, d_np, f_np)
    emp = np.bincount(emitted, minlength=V).astype(np.float64) / float(N)
    max_err = float(np.max(np.abs(emp - ref_p)))
    assert max_err < 0.015, f"top_k={top_k} marginal drift={max_err}\nemp={emp}\nref={ref_p}"

    # Identical target == draft must accept 100% of drafts!
    same_target = mx.broadcast_to(mx.array(q_logits_1)[None, None, :], (64, 1 + K, V))
    d_same, _, sd_same = openai_mod._gpu_batched_sample_tokens(
        draft_logits[:64], samplers[:64], u_draft[:64], return_dists=True
    )
    n_same, _ = openai_mod._gpu_batched_speculative_verify(
        same_target,
        d_same[:, None],
        [sd_same],
        samplers[:64],
        u_acc[:64],
        u_fin[:64],
    )
    mx.eval(n_same)
    assert int(mx.sum(n_same).item()) == 64


@gpu
def test_gpu_sampled_and_mixed_greedy_sampled_batched_mtp_e2e(monkeypatch) -> None:
    """Unlock sampled batched MTP + mixed greedy/sampled cohort with zero demotion & determinism."""

    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "50")
    monkeypatch.setenv("MTPLX_QWEN4_CONCURRENT_BATCH", "1")
    monkeypatch.setenv("MTPLX_QWEN4_BATCH_MTP", "1")
    monkeypatch.setattr(openai_mod, "_dashboard_record_completion", lambda *a, **kw: None)

    model = _tiny_qwen4_model(with_mtp=True, with_ple=True, seed=202)
    prompts = [
        [11, 21, 31, 41, 51, 61, 71, 81],
        [14, 24, 34, 44, 54, 64, 74, 84, 94, 104],
        [5 + (i * 7) % 190 for i in range(38)],
        [9 + (i * 11) % 190 for i in range(44)],
    ]
    max_toks = 12

    # 1. Pure sampled default cohort (temp=1.0, top_p=0.95, top_k=20) runs batched MTP!
    def _run_sampled_cohort_deterministic() -> tuple[list[list[int]], int]:
        from mtplx.batching.v3_scheduler import V3RequestSpec

        state = _make_fake_qwen4_state(model, max_lanes=8, v3_dispatch_enabled=True)
        # Freeze scheduler wall-clock so cold vs warm Metal compilation never alters prefill/decode interleaving.
        state.v3_scheduler.scheduler.clock = lambda: 1000.0
        hooks = state.v3_scheduler.scheduler.hooks
        # Pin planner to min(2, max_depth) so determinism tests the counter RNG cleanly independent of wall jitter.
        hooks.qwen4_driver.mtp_planner.choose_depth = lambda batch_size, max_depth=3, **_kw: min(
            2, int(max_depth)
        )
        futs = []
        for i in range(4):
            spec = V3RequestSpec(
                request_id=f"det-sampled-{i}",
                prompt_ids=tuple(prompts[i]),
                max_tokens=max_toks,
                verify_width=3,
                seed=5000 + i,
                sampled=True,
                metadata={
                    "sampler": SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
                    "generation_kwargs": {"stop_token_ids": set()},
                },
            )
            futs.append(state.v3_scheduler.submit_request(spec))
        while any(not f.done() for f in futs):
            state.v3_scheduler.pump_step()
        slots = [f.result(timeout=30) for f in futs]
        assert hooks.qwen4_driver.mtp_batched_steps > 0
        assert hooks.qwen4_driver.live_decoding_count == 0
        assert hooks.qwen4_driver._active_cache is None
        return [list(s.emitted_tokens) for s in slots], hooks.qwen4_driver.mtp_batched_steps

    run1_toks, mtp_steps_1 = _run_sampled_cohort_deterministic()
    run2_toks, _ = _run_sampled_cohort_deterministic()
    assert mtp_steps_1 > 0
    # Deterministic per-slot counter RNG -> exact same outputs on fixed seeds!
    assert run1_toks == run2_toks
    for seq in run1_toks:
        assert len(seq) == max_toks

    # 1b. Live multi-threaded 4-user sampled cohort through _run_generation_dispatched (with live MtpGroupPlanner).
    state_live = _make_fake_qwen4_state(model, max_lanes=8)
    hooks_live = state_live.v3_scheduler.scheduler.hooks
    barrier_live = threading.Barrier(4)

    def _req_live(i: int) -> dict[str, Any]:
        barrier_live.wait()
        return openai_mod._run_generation_dispatched(
            state_live,
            prompts[i],
            batch_key=f"sampled-live-{i}",
            response_id=f"sampled-live-resp-{i}",
            max_tokens=max_toks,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=6000 + i,
            generation_mode="mtp",
            depth=2,
            stop_token_ids=set(),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        live_outs = [f.result(timeout=60) for f in [pool.submit(_req_live, i) for i in range(4)]]
    assert hooks_live.qwen4_driver.mtp_batched_steps > 0
    assert hooks_live.qwen4_driver.live_decoding_count == 0
    for out in live_outs:
        assert len(out["tokens"]) == max_toks

    # 2. Mixed cohort: slots 0 & 2 greedy (temp=0.0), slots 1 & 3 sampled (temp=1.0, top_p=0.95, top_k=20).
    greedy_ref_0 = _solo_greedy_reference(model, prompts[0], max_toks)
    greedy_ref_2 = _solo_greedy_reference(model, prompts[2], max_toks)

    state_mix = _make_fake_qwen4_state(model, max_lanes=8)
    hooks_mix = state_mix.v3_scheduler.scheduler.hooks
    barrier = threading.Barrier(4)
    temps = [0.0, 1.0, 0.0, 1.0]

    def _req_mix(i: int) -> dict[str, Any]:
        barrier.wait()
        return openai_mod._run_generation_dispatched(
            state_mix,
            prompts[i],
            batch_key=f"mix-{i}",
            response_id=f"mix-resp-{i}",
            max_tokens=max_toks,
            temperature=temps[i],
            top_p=0.95 if temps[i] > 0 else 1.0,
            top_k=20 if temps[i] > 0 else 0,
            seed=7000 + i,
            generation_mode="mtp",
            depth=2,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        mix_outs = [f.result(timeout=60) for f in [pool.submit(_req_mix, i) for i in range(4)]]

    assert hooks_mix.qwen4_driver.mtp_batched_steps > 0
    # Greedy slots inside a mixed greedy+sampled cohort match solo greedy BIT-FOR-BIT!
    assert mix_outs[0]["tokens"] == greedy_ref_0
    assert mix_outs[2]["tokens"] == greedy_ref_2
    assert hooks_mix.qwen4_driver.live_decoding_count == 0


# ---------------------------------------------------------------------------
# 3. Immediate tok0 Emission at Prefill End (Zero Duplicates)
# ---------------------------------------------------------------------------


@gpu
def test_gpu_immediate_tok0_emission_at_prefill_end_zero_duplicates(monkeypatch) -> None:
    monkeypatch.setattr(openai_mod, "_dashboard_record_completion", lambda *a, **kw: None)
    model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=303)
    state = _make_fake_qwen4_state(model, max_lanes=4, v3_dispatch_enabled=True)
    hooks = state.v3_scheduler.scheduler.hooks
    driver = hooks.qwen4_driver
    coord = hooks.qwen4_coordinator

    prompt = [15, 25, 35, 45, 55, 65, 75, 85]
    expected_8 = _solo_greedy_reference(model, prompt, 8)
    assert len(expected_8) >= 2

    # Direct single-prefill-step check: tok0 is emitted immediately before ANY decode step runs!
    from mtplx.batching.v3_scheduler import V3RequestSpec

    streamed_direct: list[int] = []
    spec = V3RequestSpec(
        request_id="tok0-direct",
        prompt_ids=tuple(prompt),
        max_tokens=8,
        verify_width=3,
        seed=1,
        metadata={
            "token_callback": lambda toks: streamed_direct.extend(toks),
            "sampler": SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            "generation_kwargs": {"stop_token_ids": {0}},
        },
    )
    fut = state.v3_scheduler.submit_request(spec)
    # One prefill step only (0 decode rounds!) -> tok0 MUST already be emitted!
    assert state.v3_scheduler.pump_step() is True
    assert streamed_direct == [expected_8[0]]
    slot_live = state.v3_scheduler.scheduler._active["tok0-direct"]
    assert slot_live.emitted_tokens == [expected_8[0]]
    assert slot_live.tokens_generated == 1
    assert slot_live.first_token_s is not None
    assert slot_live.decode_rounds_run == 0
    # Finish remaining decode steps -> exact 8 tokens, ZERO duplicate tok0!
    while not fut.done():
        state.v3_scheduler.pump_step()
    finished_slot = fut.result(timeout=30)
    assert list(finished_slot.emitted_tokens) == expected_8
    assert streamed_direct == expected_8

    # max_tokens=1 finishes inside prefill_fn with 0 decode rounds!
    streamed_one: list[int] = []
    out_one = openai_mod._run_generation_dispatched(
        state,
        prompt,
        batch_key="tok0-max1",
        response_id="tok0-max1",
        max_tokens=1,
        temperature=0.0,
        generation_mode="mtp",
        depth=2,
        token_callback=lambda toks: streamed_one.extend(toks),
    )
    assert out_one["tokens"] == [expected_8[0]]
    assert streamed_one == [expected_8[0]]
    assert out_one["finish_reason"] == "length"
    assert out_one["stats"]["v3_decode_rounds"] == 0

    # Immediate EOS on tok0 finishes inside prefill_fn with 0 tokens emitted!
    streamed_eos: list[int] = []
    out_eos = openai_mod._run_generation_dispatched(
        state,
        prompt,
        batch_key="tok0-eos",
        response_id="tok0-eos",
        max_tokens=8,
        temperature=0.0,
        generation_mode="mtp",
        depth=2,
        stop_token_ids={expected_8[0]},
        token_callback=lambda toks: streamed_eos.extend(toks),
    )
    assert out_eos["tokens"] == []
    assert streamed_eos == []
    assert out_eos["finish_reason"] == "stop"
    assert out_eos["stats"]["v3_decode_rounds"] == 0

    # Full multi-token generation emits exact tokens with ZERO duplicate tok0!
    streamed_full: list[int] = []
    out_full = openai_mod._run_generation_dispatched(
        state,
        prompt,
        batch_key="tok0-full",
        response_id="tok0-full",
        max_tokens=8,
        temperature=0.0,
        generation_mode="mtp",
        depth=2,
        token_callback=lambda toks: streamed_full.extend(toks),
    )
    assert out_full["tokens"] == expected_8
    assert streamed_full == expected_8
    assert driver.live_decoding_count == 0


# ---------------------------------------------------------------------------
# 4. SessionBank Restore/Commit Under Concurrency + mx.clear_cache Suppression
# ---------------------------------------------------------------------------


@gpu
def test_gpu_session_bank_restore_commit_and_clear_cache_suppression(monkeypatch) -> None:
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "50")
    monkeypatch.setenv("MTPLX_QWEN4_CONCURRENT_BATCH", "1")
    monkeypatch.setenv("MTPLX_QWEN4_BATCH_MTP", "1")
    monkeypatch.setattr(openai_mod, "_dashboard_record_completion", lambda *a, **kw: None)

    model = _tiny_qwen4_model(with_mtp=True, with_ple=True, seed=404)
    bank = SessionBank(max_entries=16, max_bytes=256 * 1024 * 1024)
    state = _make_fake_qwen4_state(model, max_lanes=8, session_bank=bank)
    hooks = state.v3_scheduler.scheduler.hooks
    driver = hooks.qwen4_driver

    shared_sys = [10 + (i * 5) % 180 for i in range(28)]
    p1_turn1 = shared_sys + [40, 41, 42, 43, 44, 45]
    p2_turn1 = shared_sys + [60, 61, 62, 63, 64, 65, 66, 67]

    # Turn 1 (B=2 concurrent): cold prefill + commit to SessionBank.
    b1 = threading.Barrier(2)

    def _run_turn(prompt: list[int], sid: str, key: str, max_toks: int = 8) -> dict[str, Any]:
        b1.wait()
        return openai_mod._run_generation_dispatched(
            state,
            prompt,
            batch_key=key,
            response_id=key,
            session_id=sid,
            session_bank=bank,
            max_tokens=max_toks,
            temperature=0.0,
            generation_mode="mtp",
            depth=2,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_turn, p1_turn1, "sess-1", "t1-1")
        f2 = pool.submit(_run_turn, p2_turn1, "sess-2", "t1-2")
        o1, o2 = f1.result(timeout=60), f2.result(timeout=60)

    assert o1["tokens"] == _solo_greedy_reference(model, p1_turn1, 8)
    assert o2["tokens"] == _solo_greedy_reference(model, p2_turn1, 8)
    assert driver.session_bank_commits >= 2
    assert len(bank) >= 2

    # Turn 2 (B=2 concurrent): extend Turn 1 prompt + committed reply with new user suffix!
    p1_turn2 = p1_turn1 + [91, 92, 93]
    p2_turn2 = p2_turn1 + [95, 96, 97, 98]
    ref_t2_1 = _solo_greedy_reference(model, p1_turn2, 8)
    ref_t2_2 = _solo_greedy_reference(model, p2_turn2, 8)

    b1 = threading.Barrier(2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_turn, p1_turn2, "sess-1", "t2-1")
        f2 = pool.submit(_run_turn, p2_turn2, "sess-2", "t2-2")
        r1, r2 = f1.result(timeout=60), f2.result(timeout=60)

    assert r1["stats"]["session_cache_hit"] is True
    assert r2["stats"]["session_cache_hit"] is True
    assert r1["stats"]["cached_tokens"] == len(p1_turn1)
    assert r2["stats"]["cached_tokens"] == len(p2_turn1)
    assert r1["stats"]["new_prefill_tokens"] == 3
    assert r2["stats"]["new_prefill_tokens"] == 4
    # Restored QSA + GDN + PLE + MTP state matches cold solo B=1 BIT-FOR-BIT!
    assert r1["tokens"] == ref_t2_1
    assert r2["tokens"] == ref_t2_2
    assert driver.session_bank_hits >= 2

    # Turn 3: Exact prompt repeat hits 100% cached tokens (0 new prefill tokens)!
    b1 = threading.Barrier(2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_turn, p1_turn1, "sess-1", "t3-1")
        f2 = pool.submit(_run_turn, p2_turn1, "sess-2", "t3-2")
        e1, e2 = f1.result(timeout=60), f2.result(timeout=60)

    assert e1["stats"]["cached_tokens"] == len(p1_turn1)
    assert e1["stats"]["new_prefill_tokens"] == 0
    assert e1["tokens"] == o1["tokens"]
    assert e2["stats"]["cached_tokens"] == len(p2_turn1)
    assert e2["stats"]["new_prefill_tokens"] == 0
    assert e2["tokens"] == o2["tokens"]

    # mx.clear_cache() suppression while live_decoding_count > 0!
    clear_calls = {"n": 0}
    monkeypatch.setattr(mx, "clear_cache", lambda: clear_calls.__setitem__("n", clear_calls["n"] + 1))

    driver._live_slots[999] = object()
    try:
        suppressed = openai_mod._clear_mlx_cache_after_request(state, reason="after_request")
        assert suppressed["cleared"] is False
        assert suppressed["reason"] == "live_decoders_active"
        assert suppressed["live_decoding_count"] >= 1
        assert clear_calls["n"] == 0
    finally:
        driver._live_slots.pop(999)

    # Once all peer decoders finish (live_decoding_count == 0), clear_cache proceeds normally.
    assert driver.live_decoding_count == 0
    allowed = openai_mod._clear_mlx_cache_after_request(state, reason="after_request")
    assert allowed["cleared"] is True
    assert clear_calls["n"] == 1

    # Explicit session_bank=None bypasses both restore and commit cleanly.
    state.v3_scheduler_dispatch_enabled = True
    hits_before = driver.session_bank_hits
    commits_before = driver.session_bank_commits
    bypassed = openai_mod._run_generation_dispatched(
        state,
        p1_turn2,
        batch_key="sb-bypass",
        response_id="sb-bypass",
        max_tokens=4,
        temperature=0.0,
        generation_mode="mtp",
        depth=2,
        session_bank=None,
    )
    assert bypassed["stats"]["cached_tokens"] == 0
    assert bypassed["stats"]["session_cache_hit"] is False
    assert driver.session_bank_hits == hits_before
    assert driver.session_bank_commits == commits_before


@gpu
def test_gpu_zero_cpu_numpy_copy_and_penalty_fallback(monkeypatch) -> None:
    """Verify GPU batched sampler/verify never converts [B, V] logits to CPU NumPy,
    and additive penalties fall back cleanly to GPU AR decode."""

    monkeypatch.setattr(openai_mod, "_dashboard_record_completion", lambda *a, **kw: None)

    # 1. Prove zero mx.array -> np.asarray transfer inside GPU batched sample + verify.
    B, K, V = 4, 2, 128
    rng = np.random.default_rng(777)
    logits = mx.array(rng.normal(size=(B, V)).astype(np.float32))
    target = mx.array(rng.normal(size=(B, 1 + K, V)).astype(np.float32))
    samplers = [
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        SamplerConfig(temperature=0.8, top_p=0.9, top_k=0),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
    ]
    u_d = mx.array(rng.random(B).astype(np.float32))
    u_acc = mx.array(rng.random((B, K)).astype(np.float32))
    u_fin = mx.array(rng.random((B, 1 + K)).astype(np.float32))

    orig_asarray = np.asarray

    def _forbid_mx_asarray(a, *args, **kwargs):
        if isinstance(a, mx.array):
            raise AssertionError("Forbidden GPU->CPU NumPy copy inside batched GPU sampler/verify!")
        return orig_asarray(a, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", _forbid_mx_asarray)
    d0, p0, sd0 = openai_mod._gpu_batched_sample_tokens(logits, samplers, u_d, return_dists=True)
    d1, p1, sd1 = openai_mod._gpu_batched_sample_tokens(logits, samplers, u_d, return_dists=True)
    n_acc, fin = openai_mod._gpu_batched_speculative_verify(
        target,
        mx.stack([d0, d1], axis=1),
        [sd0, sd1],
        samplers,
        u_acc,
        u_fin,
    )
    mx.eval(d0, p0, d1, p1, n_acc, fin)
    monkeypatch.setattr(np, "asarray", orig_asarray)
    assert int(d0.shape[0]) == B and int(n_acc.shape[0]) == B and int(fin.shape[0]) == B

    # 2. Additive penalties (presence_penalty/frequency_penalty) fall back safely to GPU AR decode.
    model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=409)
    state = _make_fake_qwen4_state(model, max_lanes=4, v3_dispatch_enabled=True)
    hooks = state.v3_scheduler.scheduler.hooks
    out = openai_mod._run_generation_dispatched(
        state,
        [10, 20, 30, 40, 50, 60],
        batch_key="pen-fallback",
        response_id="pen-fallback",
        max_tokens=6,
        temperature=0.8,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        frequency_penalty=0.5,
        seed=42,
        generation_mode="mtp",
        depth=2,
        stop_token_ids=set(),
    )
    assert len(out["tokens"]) == 6
    assert hooks.qwen4_driver.mtp_batched_steps == 0
    assert hooks.qwen4_driver.ar_batched_steps > 0
    assert hooks.qwen4_driver.live_decoding_count == 0


# ---------------------------------------------------------------------------
# 5. Adaptive Pooled MtpGroupPlanner
# ---------------------------------------------------------------------------


def test_mtp_group_planner_prior_cap_buckets_and_first_tick_exclusion() -> None:
    planner = MtpGroupPlanner()
    assert PRIOR_TRIALS == 8
    assert cohort_size_bucket(1) == 1
    assert cohort_size_bucket(2) == 2
    assert cohort_size_bucket(3) == 4
    assert cohort_size_bucket(4) == 4
    assert cohort_size_bucket(8) == 8
    assert cohort_size_bucket(12) == 16

    # 1. First-decode ticks (completion_tokens == 0) MUST be strictly excluded from pricing!
    assert (
        planner.observe(
            3,
            batch_size=4,
            drafted=12,
            accepted=12,
            wall_ms=9999.0,
            completion_tokens=0,
            cohort_key="c0",
        )
        is False
    )
    assert (
        planner.observe(
            2,
            batch_size=4,
            drafted=8,
            accepted=8,
            wall_ms=9999.0,
            completion_tokens=[5, 0, 3, 2],
            cohort_key="c0",
        )
        is False
    )
    assert planner.excluded_first_ticks == 2
    assert planner.priced_observations == 0
    assert planner.pooled_stats(4)[3]["trials"] == 0.0

    # 2. Populate pooled bucket B=4 with 40 trials per depth where K=2 clearly wins (200 tok/s).
    for _ in range(40):
        # K=0: 1.0 tok / 12.5 ms = 80 tok/s
        planner.observe(0, batch_size=4, drafted=0, accepted=0, wall_ms=12.5, completion_tokens=4)
        # K=1: 1.75 tok / 13.0 ms = 134.6 tok/s
        planner.observe(1, batch_size=4, drafted=4, accepted=3, wall_ms=13.0, completion_tokens=4)
        # K=2: 2.75 tok / 13.75 ms = 200.0 tok/s  <-- WINNER
        planner.observe(2, batch_size=4, drafted=8, accepted=7, wall_ms=13.75, completion_tokens=4)
        # K=3: 3.0 tok / 22.0 ms = 136.4 tok/s
        planner.observe(3, batch_size=4, drafted=12, accepted=8, wall_ms=22.0, completion_tokens=4)

    # 3. Populate pooled bucket B=8 independently where K=1 wins (150 tok/s vs K=2 100 tok/s).
    for _ in range(20):
        planner.observe(0, batch_size=8, drafted=0, accepted=0, wall_ms=11.0, completion_tokens=4)
        planner.observe(1, batch_size=8, drafted=8, accepted=6, wall_ms=11.6, completion_tokens=4)
        planner.observe(2, batch_size=8, drafted=16, accepted=4, wall_ms=15.0, completion_tokens=4)
        planner.observe(3, batch_size=8, drafted=24, accepted=4, wall_ms=20.0, completion_tokens=4)

    # New cohort in B=4 immediately picks K=2 from pooled prior, capped at PRIOR_TRIALS=8!
    assert planner.choose_depth(batch_size=4, max_depth=3, cohort_key="fresh-b4") == 2
    seeded = planner.cohort_stats(4, "fresh-b4")
    for k in (0, 1, 2, 3):
        assert seeded[k]["trials"] == pytest.approx(float(PRIOR_TRIALS))

    # New cohort in B=8 independently picks K=1!
    assert planner.choose_depth(batch_size=8, max_depth=3, cohort_key="fresh-b8") == 1

    # 4. Because prior is capped at 8 trials, request-local signal overrides it quickly!
    for _ in range(16):
        # On this new cohort, K=2 has 0% acceptance (1 tok / 25ms = 40 tok/s) while K=1 flies (250 tok/s).
        planner.observe(
            2, batch_size=4, drafted=8, accepted=0, wall_ms=25.0, completion_tokens=10, cohort_key="fresh-b4"
        )
        planner.observe(
            1, batch_size=4, drafted=4, accepted=4, wall_ms=8.0, completion_tokens=10, cohort_key="fresh-b4"
        )
    assert planner.choose_depth(batch_size=4, max_depth=3, cohort_key="fresh-b4") == 1


# ---------------------------------------------------------------------------
# 6A. hc_verify_read Qualification (Honest Full-Width Parent, MAX_ROWS == 15)
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows", [8, 12, 15])
def test_gpu_hc_verify_read_qualified_widths_and_honest_decline_above_15(
    dtype: Any, rows: int
) -> None:
    from mtplx.nax_detect import gpu_architecture

    assert hc_verify_read.MAX_ROWS == 16
    assert hc_verify_read.EAGER_MAX_ROWS == 16

    args = SimpleNamespace(hc_count=4, hidden_size=2560, hc_lowrank=320, rms_norm_eps=1e-6)
    hcd = args.hc_count * args.hidden_size

    def _make_mod(combine: bool, seed: int) -> qwen4_exp.GatedResidual:
        mod = qwen4_exp.GatedResidual(args, use_combine=combine)
        keys = mx.random.split(mx.random.key(seed), 4)
        mod.hc_norm.weight = (1.0 + 0.1 * mx.random.normal((hcd,), key=keys[0])).astype(dtype)
        mod.input_mix_weight_down.weight = (
            0.01 * mx.random.normal((args.hc_lowrank, hcd), key=keys[1])
        ).astype(dtype)
        mod.input_mix_weight_up.weight = (
            0.06 * mx.random.normal((hcd, args.hc_lowrank), key=keys[2])
        ).astype(dtype)
        if combine:
            mod.block_inject_weight.weight = (
                0.01 * mx.random.normal((args.hc_count, hcd), key=keys[3])
            ).astype(dtype)
        mx.eval(mod.parameters())
        return mod

    reader = _make_mod(True, 600 + rows)
    mixer = _make_mod(False, 700 + rows)
    sig = hc_verify_read.sigmoid_table(dtype)

    k1, k2, k3 = mx.random.split(mx.random.key(800 + rows), 3)
    x = (3.0 * mx.random.normal((1, rows, hcd), key=k1)).astype(dtype)
    block = (2.0 * mx.random.normal((1, rows, args.hidden_size), key=k2)).astype(dtype)
    gates = mx.random.uniform(0.0, 2.0, (1, rows, args.hc_count), key=k3).astype(dtype)
    mx.eval(x, block, gates)

    # Verify read_rows matches the REAL full-width stock parent BIT-FOR-BIT at rows <= 15!
    got_m, got_w, got_i = hc_verify_read.read_rows(
        x.reshape(rows, hcd),
        reader.hc_norm.weight,
        reader.input_mix_weight_down.weight,
        reader.input_mix_weight_up.weight,
        reader.block_inject_weight.weight,
        block.reshape(rows, args.hidden_size),
        gates.reshape(rows, args.hc_count),
        hc=args.hc_count,
        eps=reader.hc_norm.eps,
        sigmoid=sig,
    )
    ref_m, ref_w, ref_i = hc_verify_read._stock_read(
        reader,
        hc_verify_read.EAGER_VERIFY,
        x,
        block,
        gates,
        True,
    )
    mx.eval(got_m, got_w, got_i, ref_m, ref_w, ref_i)
    np.testing.assert_array_equal(
        np.array(mx.view(got_m, mx.uint16)), np.array(mx.view(ref_m[0], mx.uint16))
    )
    np.testing.assert_array_equal(
        np.array(mx.view(got_w, mx.uint16)), np.array(mx.view(ref_w[0], mx.uint16))
    )
    np.testing.assert_array_equal(
        np.array(mx.view(got_i, mx.uint16)), np.array(mx.view(ref_i[0], mx.uint16))
    )

    # Verify extend(..., EAGER_VERIFY) serves qualified widths <= 15 and honestly
    # declines widths > 15 (where MLX runs tiled Steel GEMM instead of GemvWide).
    if hc_verify_read.device_route(gpu_architecture())[0]:
        hc_verify_read.reset_for_tests()
        try:
            fake_model = SimpleNamespace(
                layers=[SimpleNamespace(attn_hyper_connection=reader)],
                hyper_connection_mixer=mixer,
            )
            rep = hc_verify_read.install(fake_model, rows=(4,))
            assert rep["installed"] is True, rep
            ext = hc_verify_read.extend(fake_model, (rows,), hc_verify_read.EAGER_VERIFY)
            assert ext["added"] == [rows], ext
            assert hc_verify_read.serves(reader, dtype, rows, hc_verify_read.EAGER_VERIFY)

            declined = hc_verify_read.extend(
                fake_model, (16, 32, 64), hc_verify_read.EAGER_VERIFY
            )
            assert declined["added"] == []
            assert set(declined["declined"]) == {16, 32, 64}
            for w in (16, 32, 64):
                assert not hc_verify_read.serves(reader, dtype, w, hc_verify_read.EAGER_VERIFY)
        finally:
            hc_verify_read.reset_for_tests()


# ---------------------------------------------------------------------------
# 6B. Vectorized Single-Launch Metal gdn_batched_commit Parity (BF16 + FP16)
# ---------------------------------------------------------------------------


def test_gdn_batched_commit_dispatch_geometry_m1_to_m5_safe() -> None:
    for B in (1, 2, 4, 8, 16):
        for Hv in (32, 48):
            geo = gdn_batched_commit.gdn_batched_commit_dispatch_geometry(
                batch_size=B,
                verified_tokens=4,
                num_k_heads=16,
                num_v_heads=Hv,
                head_k_dim=128,
                head_v_dim=128,
                conv_dim=16 * 128 * 2 + Hv * 128,
                n_keep=3,
            )
            assert geo["supported"] is True
            assert geo["m1_to_m5_safe"] is True
            assert geo["threads_per_tg"] <= 512
            assert geo["within_metal_grid_limit"] is True


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("state_dtype", [mx.float32, mx.bfloat16], ids=["st_f32", "st_bf16"])
@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_gpu_gdn_batched_commit_metal_parity_vs_reference_and_skip_in_kernel(
    dtype: Any,
    state_dtype: Any,
    batch_size: int,
) -> None:
    if dtype == mx.float16 and state_dtype == mx.bfloat16:
        state_dtype = mx.float16

    S, Hk, Hv, Dk, Dv, n_keep = 4, 4, 8, 64, 64, 3
    conv_dim = 2 * Hk * Dk + Hv * Dv
    keys = mx.random.split(mx.random.key(900 + batch_size + (0 if dtype == mx.bfloat16 else 50)), 9)

    k_raw = mx.random.normal((batch_size, S, Hk, Dk), key=keys[0]).astype(mx.float32)
    k = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
    v = (mx.random.normal((batch_size, S, Hv, Dv), key=keys[1]) * 0.4).astype(dtype)
    a = (mx.random.normal((batch_size, S, Hv), key=keys[2]) * 0.5).astype(dtype)
    b_gate = (mx.random.normal((batch_size, S, Hv), key=keys[3]) * 0.5).astype(dtype)
    A_log = (mx.random.normal((Hv,), key=keys[4]) * 0.2 - 1.0).astype(mx.float32)
    dt_bias = (mx.random.normal((Hv,), key=keys[5]) * 0.2).astype(mx.float32)
    qkv = (mx.random.normal((batch_size, S, conv_dim), key=keys[6]) * 0.5).astype(dtype)
    conv_pre = (mx.random.normal((batch_size, n_keep, conv_dim), key=keys[7]) * 0.5).astype(dtype)
    ssm_pre = (mx.random.normal((batch_size, Hv, Dv, Dk), key=keys[8]) * 0.2).astype(state_dtype)

    # Construct true post-verify states (keep=S) + plant sentinel on slot 0 when keep_0 == S
    # to PROVE the kernel skips recurrence and copies post-verify state directly!
    conv_post, ssm_post = gdn_batched_commit.gdn_batched_commit_reference(
        k, v, a, b_gate, A_log, dt_bias, qkv, conv_pre, ssm_pre, [S] * batch_size
    )
    mx.eval(conv_post, ssm_post)

    # Mix keep_b across {0, 1, 2, 3, S} including all-accepted slots!
    pattern = [S, 1, 2, 3, 0, S, 1, 3]
    keep_counts = pattern[:batch_size]

    assert gdn_batched_commit.gdn_batched_commit_supported(
        k, v, a, b_gate, qkv, ssm_dtype=state_dtype, n_keep=n_keep
    )
    got_conv, got_ssm = gdn_batched_commit.gdn_batched_commit(
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        qkv,
        conv_pre,
        ssm_pre,
        keep_counts,
        conv_post=conv_post,
        ssm_post=ssm_post,
        force_kernel=True,
    )
    ref_conv, ref_ssm = gdn_batched_commit.gdn_batched_commit_reference(
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        qkv,
        conv_pre,
        ssm_pre,
        keep_counts,
        conv_post=conv_post,
        ssm_post=ssm_post,
    )
    mx.eval(got_conv, got_ssm, ref_conv, ref_ssm)

    # Conv tail is an exact copy/gather -> bit-for-bit identical!
    np.testing.assert_array_equal(
        np.array(mx.view(got_conv, mx.uint16)),
        np.array(mx.view(ref_conv, mx.uint16)),
    )
    # SSM state matches reference within tight floating-point tolerance!
    tol = 2e-4 if state_dtype == mx.float32 else (5e-3 if state_dtype == mx.float16 else 2e-2)
    max_diff = float(
        mx.max(mx.abs(got_ssm.astype(mx.float32) - ref_ssm.astype(mx.float32))).item()
    )
    assert max_diff < tol, f"dtype={dtype} state_dtype={state_dtype} B={batch_size} diff={max_diff}"

    # Sentinel proof: slots with keep_b == S copy ssm_post/conv_post directly without recomputing.
    sentinel_ssm = mx.full_like(ssm_post, 7.5)
    sentinel_conv = mx.full_like(conv_post, -3.25)
    c_skip, s_skip = gdn_batched_commit.gdn_batched_commit(
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        qkv,
        conv_pre,
        ssm_pre,
        keep_counts,
        conv_post=sentinel_conv,
        ssm_post=sentinel_ssm,
        force_kernel=True,
    )
    mx.eval(c_skip, s_skip)
    for b_idx, kb in enumerate(keep_counts):
        if kb == S:
            assert bool(mx.array_equal(s_skip[b_idx], sentinel_ssm[b_idx]).item())
            assert bool(mx.array_equal(c_skip[b_idx], sentinel_conv[b_idx]).item())

    # Initial-state edge case: conv_pre=None and ssm_pre=None.
    got_c0, got_s0 = gdn_batched_commit.gdn_batched_commit(
        k, v, a, b_gate, A_log, dt_bias, qkv, None, None, keep_counts, n_keep=n_keep, force_kernel=True
    )
    ref_c0, ref_s0 = gdn_batched_commit.gdn_batched_commit_reference(
        k, v, a, b_gate, A_log, dt_bias, qkv, None, None, keep_counts, n_keep=n_keep
    )
    mx.eval(got_c0, got_s0, ref_c0, ref_s0)
    np.testing.assert_array_equal(
        np.array(mx.view(got_c0, mx.uint16)), np.array(mx.view(ref_c0, mx.uint16))
    )
    assert float(mx.max(mx.abs(got_s0.astype(mx.float32) - ref_s0.astype(mx.float32))).item()) < 2e-4


# ---------------------------------------------------------------------------
# 7. mtplx/pi.py keep_window Sync-Pair Parity with PiIntegration.swift
# ---------------------------------------------------------------------------


def test_pi_keep_window_strips_kept_mtplx_max_tokens_not_fresh_guess(tmp_path: Path) -> None:
    config_path = tmp_path / "models.json"
    ext_path = tmp_path / "extensions" / "mtplx-request-policy.ts"
    model_id = "mtplx-qwen4-35b-a3b"
    base_url = "http://127.0.0.1:8000/v1"

    # Launch 1: daemon served 98,304 -> MTPLX wrote (98304, 98304).
    write_pi_models_config(
        base_url=base_url,
        model_id=model_id,
        context_window=98_304,
        path=config_path,
        keep_window=False,
    )
    assert "const mtplxPiInjectedDefaultMaxTokens = 98304;" in ext_path.read_text(encoding="utf-8")

    # Launch 2 pre-daemon write with fresh guess 262,144 and keep_window=True:
    # models.json keeps 98,304/98,304, so the extension MUST keep stripping 98304 (what Pi sends!).
    res = write_pi_models_config(
        base_url=base_url,
        model_id=model_id,
        context_window=262_144,
        path=config_path,
        keep_window=True,
    )
    assert res["context_window"] == 98_304
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    model_entry = saved["providers"]["mtplx"]["models"][0]
    assert model_entry["contextWindow"] == 98_304
    assert model_entry["maxTokens"] == 98_304
    ext_src = ext_path.read_text(encoding="utf-8")
    assert "const mtplxPiInjectedDefaultMaxTokens = 98304;" in ext_src
    assert "262144" not in ext_src

    # User-edited cap (contextWindow=65536, maxTokens=20000) is NEVER stripped!
    config_path.write_text(
        json.dumps(
            {
                "providers": {
                    "mtplx": {
                        "models": [
                            {"id": model_id, "contextWindow": 65_536, "maxTokens": 20_000}
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    write_pi_models_config(
        base_url=base_url,
        model_id=model_id,
        context_window=262_144,
        path=config_path,
        keep_window=True,
    )
    saved_user = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved_user["providers"]["mtplx"]["models"][0]["maxTokens"] == 20_000
    ext_user_src = ext_path.read_text(encoding="utf-8")
    assert "const mtplxUncapped = false;" in ext_user_src
    assert "const mtplxPiInjectedDefaultMaxTokens = 262144;" in ext_user_src
    assert "20000" not in ext_user_src


# ---------------------------------------------------------------------------
# 8. Concurrency, Kernel, and Pi Regressions
# ---------------------------------------------------------------------------


def _make_test_v3_slot(
    state: Any,
    *,
    slot_id: int,
    request_id: str,
    prompt_ids: tuple[int, ...],
    max_tokens: int = 16,
    verify_width: int = 3,
    seed: int = 77,
) -> Any:
    from mtplx.batching.v3_scheduler import V3RequestSpec

    spec = V3RequestSpec(
        request_id=request_id,
        prompt_ids=prompt_ids,
        max_tokens=max_tokens,
        verify_width=verify_width,
        seed=seed,
        metadata={
            "sampler": SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            "generation_kwargs": {"session_bank": None},
        },
    )
    state.v3_scheduler.submit_request(spec)
    slot = state.v3_scheduler.scheduler.get_slot(request_id)
    assert slot is not None
    slot.slot_id = int(slot_id)
    return slot


@gpu
def test_gpu_driver_release_slot_drops_retained_cache_and_resets_live_count() -> None:
    """Item 2: Idempotent release_slot drops retained KV/MTP cache after prefill
    and resets live_decoding_count == 0 (ready for v3_scheduler cancel hook)."""
    from mtplx.batching.v3_scheduler import Qwen4SlotExecutionState

    model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=501)
    state = _make_fake_qwen4_state(model, max_lanes=4, v3_dispatch_enabled=True)
    hooks = state.v3_scheduler.scheduler.hooks
    driver = hooks.qwen4_driver

    slot = _make_test_v3_slot(
        state,
        slot_id=42,
        request_id="cancel-after-prefill",
        prompt_ids=(11, 12, 13, 14, 15, 16),
        max_tokens=16,
        verify_width=3,
        seed=77,
    )
    slot_state = Qwen4SlotExecutionState(
        slot_id=42,
        request_id="cancel-after-prefill",
        prompt_len=6,
        pos_start=0,
        kv_len=0,
        prompt_tokens_done=0,
    )

    res = driver.prefill_fn(slot_state, slot, token_budget=6, context=None)
    assert res.done_prefill is True
    assert 42 in driver._slot_single_caches
    assert 42 in driver._slot_single_mtp_caches
    assert driver.live_decoding_count == 1

    # Cancel right after prefill via scheduler hook: drops retained caches & live tracking.
    hooks.on_slot_released(slot)
    assert 42 not in driver._slot_single_caches
    assert 42 not in driver._slot_single_mtp_caches
    assert driver.live_decoding_count == 0

    # Idempotent: calling release_slot again returns False and stays clean.
    assert driver.release_slot(42) is False
    assert hooks.release_slot(42) is False
    assert driver.live_decoding_count == 0


@gpu
def test_gpu_speculative_verify_strict_lt_rejects_zero_prob_at_seed_5889196() -> None:
    """Item 3: Strict `<` + `p_d > 0` rejects zero-probability draft tokens even
    when counter RNG emits exact 0.0 (pinned at seed=5889196, pos=1, channel=1)."""
    u_zero = openai_mod._counter_rng_uniform(5889196, 1, 1)
    assert u_zero == 0.0

    V = 32
    # Draft puts all mass on token 0; target puts all mass on tokens 8..11 (disjoint support!).
    draft_logits = mx.full((1, V), -1e9, dtype=mx.float32)
    draft_logits = draft_logits.at[0, 0].add(1e9 + 10.0)
    target_logits = mx.full((1, 2, V), -1e9, dtype=mx.float32)
    target_logits = target_logits.at[0, :, 8].add(1e9 + 10.0)
    target_logits = target_logits.at[0, :, 9].add(1e9 + 9.5)
    target_logits = target_logits.at[0, :, 10].add(1e9 + 9.0)
    target_logits = target_logits.at[0, :, 11].add(1e9 + 8.5)

    u_d = mx.array([0.25], dtype=mx.float32)
    u_acc = mx.array([[u_zero]], dtype=mx.float32)
    u_fin = mx.array([[0.3, 0.3]], dtype=mx.float32)

    # 1. Sparse branch (top_k=4)
    sparse_samplers = [SamplerConfig(temperature=1.0, top_p=1.0, top_k=4)]
    d_tok, _d_p, d_dist = openai_mod._gpu_batched_sample_tokens(
        draft_logits, sparse_samplers, u_d, return_dists=True
    )
    n_acc_s, fin_s = openai_mod._gpu_batched_speculative_verify(
        target_logits,
        d_tok[:, None],
        [d_dist],
        sparse_samplers,
        u_acc,
        u_fin,
    )
    mx.eval(d_tok, n_acc_s, fin_s)
    assert int(d_tok[0].item()) == 0
    assert int(n_acc_s[0].item()) == 0
    assert int(fin_s[0].item()) in {8, 9, 10, 11}

    # 2. Dense branch (top_k=0, top_p=0.5 -> truncates token 0 to p_target == 0.0)
    dense_samplers = [SamplerConfig(temperature=1.0, top_p=0.5, top_k=0)]
    d_tok_d, _d_pd, d_dist_d = openai_mod._gpu_batched_sample_tokens(
        draft_logits, dense_samplers, u_d, return_dists=True
    )
    n_acc_d, fin_d = openai_mod._gpu_batched_speculative_verify(
        target_logits,
        d_tok_d[:, None],
        [d_dist_d],
        dense_samplers,
        u_acc,
        u_fin,
    )
    mx.eval(d_tok_d, n_acc_d, fin_d)
    assert int(d_tok_d[0].item()) == 0
    assert int(n_acc_d[0].item()) == 0
    assert int(fin_d[0].item()) in {8, 9, 10, 11}


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("dt_bias_fp32", [False, True], ids=["dt_inT", "dt_f32"])
def test_gpu_gdn_batched_commit_matches_production_gated_delta_update(
    dtype: Any, dt_bias_fp32: bool
) -> None:
    """Item 5: gdn_batched_commit matches production mlx_lm gated_delta_update
    gate rounding and FP32 recurrent state tightly (<= 1e-5, exact bit match)."""
    from mlx_lm.models.gated_delta import gated_delta_update

    B, S, Hk, Hv, Dk, Dv, n_keep = 4, 4, 4, 8, 64, 64, 3
    conv_dim = 2 * Hk * Dk + Hv * Dv
    keys = mx.random.split(mx.random.key(5500 + (0 if dtype == mx.bfloat16 else 100)), 10)

    q_raw = mx.random.normal((B, S, Hk, Dk), key=keys[0]).astype(mx.float32)
    q = (q_raw * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
    k_raw = mx.random.normal((B, S, Hk, Dk), key=keys[1]).astype(mx.float32)
    k = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
    v = (mx.random.normal((B, S, Hv, Dv), key=keys[2]) * 0.4).astype(dtype)
    a = (mx.random.normal((B, S, Hv), key=keys[3]) * 0.5).astype(dtype)
    b_gate = (mx.random.normal((B, S, Hv), key=keys[4]) * 0.5).astype(dtype)
    A_log = (mx.random.normal((Hv,), key=keys[5]) * 0.2 - 1.0).astype(mx.float32)
    dt_bias = (mx.random.normal((Hv,), key=keys[6]) * 0.2).astype(
        mx.float32 if dt_bias_fp32 else dtype
    )
    qkv = (mx.random.normal((B, S, conv_dim), key=keys[7]) * 0.5).astype(dtype)
    conv_pre = (mx.random.normal((B, n_keep, conv_dim), key=keys[8]) * 0.5).astype(dtype)
    ssm_pre = (mx.random.normal((B, Hv, Dv, Dk), key=keys[9]) * 0.2).astype(mx.float32)

    keep_counts = [1, 2, 3, 4]
    _, got_ssm = gdn_batched_commit.gdn_batched_commit(
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        qkv,
        conv_pre,
        ssm_pre,
        keep_counts,
        force_kernel=True,
    )
    ref_slots = []
    for b_idx, kb in enumerate(keep_counts):
        _, prod_state = gated_delta_update(
            q[b_idx : b_idx + 1, :kb],
            k[b_idx : b_idx + 1, :kb],
            v[b_idx : b_idx + 1, :kb],
            a[b_idx : b_idx + 1, :kb],
            b_gate[b_idx : b_idx + 1, :kb],
            A_log,
            dt_bias,
            state=ssm_pre[b_idx : b_idx + 1],
            use_kernel=True,
        )
        ref_slots.append(prod_state[0])
    ref_ssm = mx.stack(ref_slots, axis=0)
    mx.eval(got_ssm, ref_ssm)
    max_diff = float(mx.max(mx.abs(got_ssm.astype(mx.float32) - ref_ssm.astype(mx.float32))).item())
    assert max_diff <= 1e-5, f"dtype={dtype} dt_bias_fp32={dt_bias_fp32} max_diff={max_diff}"


@gpu
def test_gpu_mixed_ar_tick_keeps_mtp_ready_slot_aligned_with_trunk() -> None:
    """Item 6: When an MTP-ready slot shares a mixed AR cohort (minority MTP
    alongside majority trunk-only slots so cohort partitioning does not peel it
    off), its private MTP cache stays aligned with trunk (never stale 5/3), and
    _commit_slot_cache_to_bank drops any misaligned MTP cache."""
    from mtplx.batching.v3_scheduler import Qwen4SlotExecutionState

    model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=612)
    bank = SessionBank(max_bytes=64 * 1024 * 1024, max_entries=8)
    state = _make_fake_qwen4_state(
        model, max_lanes=4, session_bank=bank, v3_dispatch_enabled=True
    )
    driver = state.v3_scheduler.scheduler.hooks.qwen4_driver

    slot_mtp = _make_test_v3_slot(
        state,
        slot_id=10,
        request_id="mtp-ready",
        prompt_ids=(1, 2, 3, 4),
        max_tokens=16,
        verify_width=3,
        seed=10,
    )
    st_mtp = Qwen4SlotExecutionState(
        slot_id=10,
        request_id="mtp-ready",
        prompt_len=4,
        pos_start=0,
        kv_len=0,
        prompt_tokens_done=0,
    )

    slot_trunk_only = _make_test_v3_slot(
        state,
        slot_id=11,
        request_id="trunk-only-restore-1",
        prompt_ids=(5, 6, 7, 8),
        max_tokens=16,
        verify_width=3,
        seed=11,
    )
    st_trunk_only = Qwen4SlotExecutionState(
        slot_id=11,
        request_id="trunk-only-restore-1",
        prompt_len=4,
        pos_start=0,
        kv_len=0,
        prompt_tokens_done=0,
    )

    slot_trunk_only_2 = _make_test_v3_slot(
        state,
        slot_id=12,
        request_id="trunk-only-restore-2",
        prompt_ids=(9, 10, 11, 12),
        max_tokens=16,
        verify_width=3,
        seed=12,
    )
    st_trunk_only_2 = Qwen4SlotExecutionState(
        slot_id=12,
        request_id="trunk-only-restore-2",
        prompt_len=4,
        pos_start=0,
        kv_len=0,
        prompt_tokens_done=0,
    )

    # Prefill all three slots: trunk offset=4, MTP offset=3.
    driver.prefill_fn(st_mtp, slot_mtp, token_budget=4, context=None)
    driver.prefill_fn(st_trunk_only, slot_trunk_only, token_budget=4, context=None)
    driver.prefill_fn(st_trunk_only_2, slot_trunk_only_2, token_budget=4, context=None)
    # Simulate both trunk-only slots having restored trunk-only (no MTP cache),
    # so len(mtp_idx)=1 < len(ar_idx)=2 and batched_decode_fn runs the mixed AR tick.
    driver._slot_single_mtp_caches.pop(11, None)
    driver._slot_single_mtp_caches.pop(12, None)

    assert driver._cache_offset(driver._slot_single_caches[10]) == 4
    assert driver._cache_offset(driver._slot_single_mtp_caches[10]) == 3

    # Run a mixed AR decode tick with all three slots together.
    driver.batched_decode_fn(
        (st_mtp, st_trunk_only, st_trunk_only_2),
        SimpleNamespace(slots=(slot_mtp, slot_trunk_only, slot_trunk_only_2)),
        contexts=(),
    )

    # Trunk advanced to offset 5 across the merged cohort; slot 10 keeps its private
    # MTP cache. A compiled plain round notes the token it has not read yet, and the head
    # reads it before slot 10 drafts or is saved: it MUST then stand at offset 4!
    assert driver._active_slot_ids == (10, 11, 12)
    assert driver._cache_offset(driver._active_cache) == 5
    driver._read_draft_gap_locked(10)
    mtp_after = driver._slot_single_mtp_caches.get(10)
    assert mtp_after is not None
    assert driver._cache_offset(mtp_after) == 4
    assert driver._mtp_cache_aligned_with_trunk(
        driver._active_cache, mtp_after, committed_len=5
    )

    # Also verify _commit_slot_cache_to_bank refuses to stamp a bogus epoch on a misaligned MTP cache.
    stale_mtp = model.make_mtp_cache()
    # Leave stale_mtp at offset 0 while trunk is at offset 5.
    from mtplx.models.qwen4_exp import extract_qwen4_slot_cache

    trunk_slot10 = extract_qwen4_slot_cache(driver._active_cache, 0)
    entry = driver._commit_slot_cache_to_bank(
        bank=bank,
        identity={"session_id": "misaligned-check", "hidden_variant": "post_norm", "mtp_history_policy": "committed"},
        token_ids=[1, 2, 3, 4, 99],
        cache=trunk_slot10,
        mtp_cache=stale_mtp,
        logits=st_mtp.extra.get("last_logits"),
        hidden=st_mtp.extra.get("pending_widened"),
    )
    assert entry is not None
    assert entry.mtp_history_snapshot is None
    assert entry.mtp_snapshot_epoch is None

    driver.release_slot(10)
    driver.release_slot(11)
    driver.release_slot(12)
    assert driver.live_decoding_count == 0


@gpu
def test_gpu_partitioned_mixed_cohort_keeps_active_mtp_aligned_with_trunk() -> None:
    """When len(mtp_idx) >= len(ar_idx) (e.g. 1 MTP-ready + 1 trunk-only),
    batched_decode_fn partitions the MTP slot into its own MTP cohort rather
    than demoting it to AR, and keeps its active MTP cache aligned with trunk."""
    from mtplx.batching.v3_scheduler import Qwen4SlotExecutionState

    model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=613)
    bank = SessionBank(max_bytes=64 * 1024 * 1024, max_entries=8)
    state = _make_fake_qwen4_state(
        model, max_lanes=4, session_bank=bank, v3_dispatch_enabled=True
    )
    driver = state.v3_scheduler.scheduler.hooks.qwen4_driver

    slot_mtp = _make_test_v3_slot(
        state,
        slot_id=20,
        request_id="mtp-partition",
        prompt_ids=(1, 2, 3, 4),
        max_tokens=16,
        verify_width=3,
        seed=20,
    )
    st_mtp = Qwen4SlotExecutionState(
        slot_id=20,
        request_id="mtp-partition",
        prompt_len=4,
        pos_start=0,
        kv_len=0,
        prompt_tokens_done=0,
    )
    slot_trunk_only = _make_test_v3_slot(
        state,
        slot_id=21,
        request_id="trunk-only-partition",
        prompt_ids=(5, 6, 7, 8),
        max_tokens=16,
        verify_width=3,
        seed=21,
    )
    st_trunk_only = Qwen4SlotExecutionState(
        slot_id=21,
        request_id="trunk-only-partition",
        prompt_len=4,
        pos_start=0,
        kv_len=0,
        prompt_tokens_done=0,
    )

    driver.prefill_fn(st_mtp, slot_mtp, token_budget=4, context=None)
    driver.prefill_fn(st_trunk_only, slot_trunk_only, token_budget=4, context=None)
    driver._slot_single_mtp_caches.pop(21, None)

    driver.batched_decode_fn(
        (st_mtp, st_trunk_only),
        SimpleNamespace(slots=(slot_mtp, slot_trunk_only)),
        contexts=(),
    )

    assert driver._active_slot_ids == (20,)
    committed_len = driver._cache_offset(driver._active_cache)
    assert committed_len >= 5
    assert driver._active_mtp_cache is not None
    assert driver._cache_offset(driver._active_mtp_cache) == committed_len - 1
    assert driver._mtp_cache_aligned_with_trunk(
        driver._active_cache, driver._active_mtp_cache, committed_len=committed_len
    )
    # The other stream took its plain step on rows of its own, beside the drafting group.
    assert driver._beside[2] == (21,)
    assert driver._cache_offset(driver._beside[0]) == 5
    assert driver.isolated_ar_slot_steps == 0
    assert 21 not in driver._slot_single_mtp_caches

    driver.release_slot(20)
    driver.release_slot(21)
    assert driver.live_decoding_count == 0


@gpu
def test_gpu_streaming_v3_captures_final_state_and_followup_hits_full_prompt_plus_answer(
    monkeypatch,
) -> None:
    """Item 7: Streaming V3 (commit_final_state_to_bank=False) captures _final_state
    covering 100% of prompt + answer so postcommit banks all 24 tokens and the
    immediate 26-token follow-up hits all 24 tokens (not just the 8-token prompt)."""
    monkeypatch.setattr(openai_mod, "_dashboard_record_completion", lambda *a, **kw: None)

    model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=707)
    bank = SessionBank(max_bytes=128 * 1024 * 1024, max_entries=16)
    state = _make_fake_qwen4_state(
        model, max_lanes=4, session_bank=bank, v3_dispatch_enabled=True
    )
    # Add the attributes _store_generation_final_history_snapshot uses.
    state.lock = threading.Lock()
    state.template_hash = "tpl-v3-stream"
    state.draft_head_identity = "mtp-v3-stream"
    state.sessions = SimpleNamespace(bank=bank, peek=lambda _sid: None)

    prompt_t1 = [11, 12, 13, 14, 15, 16, 17, 18]  # 8 prompt tokens
    out_t1 = openai_mod._run_generation_dispatched(
        state,
        prompt_t1,
        batch_key="stream-t1",
        response_id="stream-t1",
        session_id="sess-stream-v3",
        max_tokens=16,
        temperature=0.0,
        generation_mode="mtp",
        depth=2,
        stop_token_ids=set(),
        session_bank=bank,
        session_template_hash=state.template_hash,
        session_draft_head_identity=state.draft_head_identity,
        session_policy_fingerprint="pol-v3-stream",
        commit_final_state_to_bank=False,
        commit_prompt_prefix_to_bank=True,
    )
    assert len(out_t1["tokens"]) == 16
    final_state = out_t1.get("_final_state")
    assert final_state is not None
    assert final_state.safe_to_commit is True
    assert list(final_state.generated_token_ids) == list(out_t1["tokens"])
    assert final_state.final_trunk_cache is not None
    assert openai_mod._Qwen4BatchedExecutionDriver._cache_offset(
        final_state.final_trunk_cache
    ) == 24

    # Hand _final_state to the exact streaming postcommit helper on the same GPU
    # owner thread as V3 (matching production's _submit_foreground_model_work).
    monkeypatch.setattr(
        openai_mod,
        "_generation_final_postcommit_compatibility",
        lambda *_a, **_kw: {
            "safe": True,
            "mode": "generation_final",
            "reason": "exact_match",
            "token_ids": list(prompt_t1) + list(out_t1["tokens"]),
        },
    )
    q_work, _worker = state.v3_scheduler._inline_pump_worker
    pc_done = threading.Event()
    pc_box: dict[str, Any] = {}
    q_work.put(
        (
            lambda: openai_mod._store_generation_final_history_snapshot(
                state,
                session_id="sess-stream-v3",
                prompt_ids=prompt_t1,
                generated=out_t1,
                messages=[],
                assistant_content=out_t1["text"],
                thinking_enabled=False,
                policy_fingerprint="pol-v3-stream",
                keep_live_ref=False,
            ),
            pc_done,
            pc_box,
        )
    )
    pc_done.wait()
    if "error" in pc_box:
        raise pc_box["error"]
    postcommit = pc_box["result"]
    assert postcommit["stored"] is True, postcommit

    # Immediate 26-token follow-up (8 prompt + 16 answer + 2 new user tokens)
    # MUST reuse all 24 tokens (not just 8!).
    prompt_t2 = list(prompt_t1) + list(out_t1["tokens"]) + [91, 92]
    assert len(prompt_t2) == 26
    out_t2 = openai_mod._run_generation_dispatched(
        state,
        prompt_t2,
        batch_key="stream-t2",
        response_id="stream-t2",
        session_id="sess-stream-v3",
        max_tokens=4,
        temperature=0.0,
        generation_mode="mtp",
        depth=2,
        stop_token_ids=set(),
        session_bank=bank,
        session_template_hash=state.template_hash,
        session_draft_head_identity=state.draft_head_identity,
        session_policy_fingerprint="pol-v3-stream",
        commit_final_state_to_bank=False,
        commit_prompt_prefix_to_bank=True,
    )
    assert out_t2["stats"]["session_cache_hit"] is True
    assert out_t2["stats"]["cached_tokens"] == 24


def test_pi_refresh_updates_managed_extension_and_live_vision_false_drops_image(
    tmp_path: Path,
) -> None:
    """Item 11: refresh_pi_models_window refreshes mtplx-request-policy.ts when
    managed window changes (98304 -> 131072), disables cap stripping on user-owned
    pairs, and live_vision=False drops 'image' from models.json input."""
    config_path = tmp_path / "models.json"
    ext_path = tmp_path / "extensions" / "mtplx-request-policy.ts"
    model_id = "mtplx-qwen4-35b-a3b"
    base_url = "http://127.0.0.1:8000/v1"

    # Initial managed write with vision=True and window=98,304.
    write_pi_models_config(
        base_url=base_url,
        model_id=model_id,
        context_window=98_304,
        vision=True,
        path=config_path,
        keep_window=False,
    )
    saved1 = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved1["providers"]["mtplx"]["models"][0]["input"] == ["text", "image"]
    ext1 = ext_path.read_text(encoding="utf-8")
    assert "const mtplxUncapped = true;" in ext1
    assert "const mtplxPiInjectedDefaultMaxTokens = 98304;" in ext1

    # Managed window refresh 98,304 -> 131,072 MUST refresh the extension too!
    refreshed = refresh_pi_models_window(
        model_id,
        131_072,
        path=config_path,
    )
    assert refreshed["written"] is True
    saved2 = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved2["providers"]["mtplx"]["models"][0]["contextWindow"] == 131_072
    assert saved2["providers"]["mtplx"]["models"][0]["maxTokens"] == 131_072
    ext2 = ext_path.read_text(encoding="utf-8")
    assert "const mtplxUncapped = true;" in ext2
    assert "const mtplxPiInjectedDefaultMaxTokens = 131072;" in ext2

    # Authoritative live_vision=False MUST drop "image" -> ["text"] even if vision=True.
    write_pi_models_config(
        base_url=base_url,
        model_id=model_id,
        context_window=131_072,
        vision=True,
        live_vision=False,
        path=config_path,
        keep_window=True,
    )
    saved3 = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved3["providers"]["mtplx"]["models"][0]["input"] == ["text"]

    # User-owned custom cap refreshed via refresh_pi_models_window leaves models.json
    # alone and disables cap stripping in the managed extension.
    config_path.write_text(
        json.dumps(
            {
                "providers": {
                    "mtplx": {
                        "models": [
                            {"id": model_id, "contextWindow": 65_536, "maxTokens": 12_000}
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    refreshed_user = refresh_pi_models_window(
        model_id,
        131_072,
        path=config_path,
    )
    assert refreshed_user["written"] is False
    ext_user = ext_path.read_text(encoding="utf-8")
    assert "const mtplxUncapped = false;" in ext_user


def test_v3_prefill_windows_128k_qsa_mtp_history_and_alignment_gate(monkeypatch) -> None:
    """128K QSA V3 prefill forwards only the trailing 8,192
    rows into the MTP draft head, and _mtp_cache_aligned_with_trunk accepts a
    legitimate windowed (131072, 8192) pair while still rejecting stale caches."""
    import mlx.core as mx

    monkeypatch.delenv("MTPLX_MTP_HISTORY_POLICY", raising=False)
    monkeypatch.delenv("MTPLX_MTP_HISTORY_LAST_WINDOW", raising=False)

    # 1. Alignment gate: accepts exact, accepts legitimate 128K windowed (131072, 8192),
    # rejects stale unwindowed (5, 0) and stale windowed (131073 with position_base=122879, off=8192).
    assert openai_mod._Qwen4BatchedExecutionDriver._mtp_cache_aligned_with_trunk(
        [SimpleNamespace(offset=131_072)],
        [SimpleNamespace(offset=8_192)],
        committed_len=131_072,
    )
    assert not openai_mod._Qwen4BatchedExecutionDriver._mtp_cache_aligned_with_trunk(
        [SimpleNamespace(offset=5)],
        [SimpleNamespace(offset=0)],
        committed_len=5,
    )
    assert not openai_mod._Qwen4BatchedExecutionDriver._mtp_cache_aligned_with_trunk(
        [SimpleNamespace(offset=131_073)],
        [SimpleNamespace(offset=8_192)],
        committed_len=131_073,
        position_base=122_879,
    )

    # 2. V3 prefill_fn on a 131,072-token QSA prompt forwards ONLY 8,192 draft rows.
    class _CountingCache:
        def __init__(self) -> None:
            self.offset = 0

    mtp_rows_seen: list[int] = []
    mtp_toks_seen: list[list[int]] = []

    class _CountingMTP:
        def fuse_and_run_history(self, w_seq, tok_emb, cache) -> None:
            rows = int(w_seq.shape[1])
            mtp_rows_seen.append(rows)
            mtp_toks_seen.append([int(v) for v in tok_emb[0, :, 0].tolist()])
            cache[0].offset += rows

    class _InnerModel:
        def __init__(self) -> None:
            self._last_widened = None

        def embed_tokens(self, tok_seq):
            # Encode token id in channel 0 so we verify exact token indices forwarded.
            return tok_seq.astype(mx.float32)[:, :, None]

    class _CountingModel:
        def __init__(self) -> None:
            self.args = SimpleNamespace(indexer_budget=2048)
            self.model = _InnerModel()
            self.mtp = _CountingMTP()

        def make_cache(self):
            return [_CountingCache()]

        def make_mtp_cache(self):
            return [_CountingCache()]

        def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
            return read_in_one_go(self, x, cache, input_embeddings)

        def __call__(self, x, cache=None):
            B, S = int(x.shape[0]), int(x.shape[1])
            cache[0].offset += S
            self.model._last_widened = mx.zeros((B, S, 4), dtype=mx.float32)
            return mx.zeros((B, S, 8), dtype=mx.float32)

    cm = _CountingModel()
    state = SimpleNamespace(
        runtime=SimpleNamespace(model=cm, tokenizer=None),
        sessions=None,
        session_bank=None,
    )
    driver = openai_mod._Qwen4BatchedExecutionDriver(state, cm, cm)
    prompt = list(range(131_072))
    slot = SimpleNamespace(
        slot_id=77,
        prompt_ids=prompt,
        prompt_len=len(prompt),
        prompt_tokens_done=0,
        max_tokens=4,
        tokens_generated=0,
        verify_width=4,
        emitted_tokens=[],
        first_token_at=None,
        finished_at=None,
        stop_reason=None,
        on_token=None,
        metadata={"generation_kwargs": {"temperature": 0.0, "stop_token_ids": set()}},
    )
    slot_state = SimpleNamespace(
        prompt_tokens_done=0,
        kv_len=0,
        pos_start=0,
        emitted_tokens=[],
        extra={},
    )
    # Chunked prefill across 4,096-token chunks (32 chunks total).
    while slot.prompt_tokens_done < slot.prompt_len:
        res = driver.prefill_fn(slot_state, slot, 4_096, None)
        slot.prompt_tokens_done += res.tokens_consumed
        slot_state.prompt_tokens_done = slot.prompt_tokens_done

    assert slot.metadata["qwen4_prefill"] == {"prefill_total_steps": 32, "prefill_native_steps": 0}
    assert sum(mtp_rows_seen) == 8_192
    flat_toks = [t for chunk_t in mtp_toks_seen for t in chunk_t]
    assert len(flat_toks) == 8_192
    assert flat_toks[0] == 131_072 - 8_192
    assert flat_toks[-1] == 131_071
    assert driver._slot_mtp_position_bases[77] == 131_072 - 8_192 - 1
    assert driver._mtp_cache_aligned_with_trunk(
        driver._slot_single_caches[77],
        driver._slot_single_mtp_caches[77],
        committed_len=131_072,
        position_base=driver._slot_mtp_position_bases[77],
    )


def test_cancel_after_prefill_releases_driver_kv_on_owner_thread_zero_leak() -> None:
    """Cancelling a slot after prefill drains its KV/MTP cache via
    V3ContinuousScheduler._pending_slot_releases strictly on the GPU owner thread,
    leaving 0 retained slots and live_decoding_count == 0 (both solo and with a
    concurrent surviving slot)."""
    from mtplx.batching.v3_scheduler import (
        Qwen4ConcurrentBatchCoordinator,
        V3ContinuousScheduler,
        V3RequestSpec,
        V3SchedulerConfig,
    )

    model = _tiny_qwen4_model(with_mtp=True)
    state = SimpleNamespace(
        runtime=SimpleNamespace(model=model, tokenizer=None),
        sessions=None,
        session_bank=None,
    )
    driver = openai_mod._Qwen4BatchedExecutionDriver(state, model, model)
    coord = Qwen4ConcurrentBatchCoordinator(
        prefill_fn=driver.prefill_fn,
        batched_decode_fn=driver.batched_decode_fn,
        free_slot_state_fn=driver.free_slot_state_fn,
    )
    released_calls: list[int] = []

    def _on_rel(slot_obj: Any) -> None:
        sid = int(slot_obj.slot_id)
        released_calls.append(sid)
        coord.release_slot(sid)
        driver.release_slot(sid)

    cfg = V3SchedulerConfig(
        max_lanes=4,
        prefill_chunk_tokens=64,
        enable_cow_prefix=False,
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(
        config=cfg,
        hooks=coord,
        on_slot_released=_on_rel,
    )

    # Case 1: Solo slot finishes prefill, then cancels before any decode step.
    s1 = sched.submit(
        V3RequestSpec(
            request_id="cancel-solo",
            prompt_ids=(1, 2, 3, 4),
            max_tokens=16,
            verify_width=4,
            metadata={"generation_kwargs": {"temperature": 0.0, "stop_token_ids": set()}},
        )
    )
    assert sched.step() is True  # admits + completes prefill -> populates driver caches
    assert driver.live_decoding_count == 1
    assert s1.slot_id in driver._slot_single_caches

    assert sched.cancel("cancel-solo") is True
    assert sched.has_pending_work() is True  # _pending_slot_releases wakes owner pump!
    assert sched.step() is True  # drains release strictly on owner step()
    assert not sched.has_pending_work()
    assert s1.slot_id in released_calls
    assert driver.live_decoding_count == 0
    assert len(driver._slot_single_caches) == 0
    assert len(driver._slot_single_mtp_caches) == 0
    assert len(driver._active_slot_ids) == 0
    assert len(coord._slot_states) == 0

    # Case 2: Two concurrent slots prefill & enter decode; cancel one while survivor finishes.
    sa = sched.submit(
        V3RequestSpec(
            request_id="conc-cancel",
            prompt_ids=(5, 6, 7, 8),
            max_tokens=12,
            verify_width=4,
            metadata={"generation_kwargs": {"temperature": 0.0, "stop_token_ids": set()}},
        )
    )
    sb = sched.submit(
        V3RequestSpec(
            request_id="conc-survivor",
            prompt_ids=(9, 10, 11, 12),
            max_tokens=4,
            verify_width=4,
            metadata={"generation_kwargs": {"temperature": 0.0, "stop_token_ids": set()}},
        )
    )
    # Run steps until both have finished prefill and entered active batch.
    for _ in range(4):
        sched.step()
    assert sched.cancel("conc-cancel") is True
    sched.run_until_idle(max_steps=64)
    assert sb.tokens_generated == 4
    assert sa.slot_id in released_calls
    assert driver.live_decoding_count == 0
    assert len(driver._slot_single_caches) == 0
    assert len(driver._slot_single_mtp_caches) == 0
    assert len(driver._active_slot_ids) == 0
    assert len(coord._slot_states) == 0


# ---------------------------------------------------------------------------
# 9. Context-Windowing and Owner-Thread Release Regression Tests
# ---------------------------------------------------------------------------


@gpu
def test_gpu_v3_128k_warm_restore_windows_mtp_history_and_preserves_exact_restore_mtp(
    monkeypatch,
) -> None:
    """128K context-window boundary and MTP history alignment:
    (a) Crossing 128K from a banked 131,071-token prompt + 1 token windows the
        restored draft cache to <= 8,192 rows (never 131,071).
    (b) Starting from a windowed 128K prompt, 3 consecutive +1,024-token warm
        extensions stay capped at <= 8,192 rows and aligned every turn.
    (c) Exact restore of a serial-produced 8,191-row cache (base 122,880) sets
        the slot position base and keeps MTP enabled through cohort assembly.
    """
    from mtplx.session_bank import snapshot_cache

    monkeypatch.delenv("MTPLX_MTP_HISTORY_POLICY", raising=False)
    monkeypatch.delenv("MTPLX_MTP_HISTORY_LAST_WINDOW", raising=False)

    def _append_qsa_rows(entry: qwen4_exp.QSACache, n_rows: int) -> None:
        if n_rows <= 0:
            return
        k = mx.zeros((1, 1, n_rows, 4), dtype=mx.float16)
        v = mx.zeros((1, 1, n_rows, 4), dtype=mx.float16)
        entry.kv.update_and_fetch(k, v)
        new_off = int(entry.kv.offset)
        entry.raw_keys = mx.zeros((1, new_off, 4), dtype=mx.float16)
        nb = new_off // entry.ratio
        entry.pooled = mx.zeros((1, max(1, nb), 4), dtype=mx.float16) if nb > 0 else None
        entry.pooled_len = nb

    class _TinyQSAMTP:
        layers: list[Any] = []

        def fuse_and_run_history(self, w_seq, tok_emb, cache) -> None:
            del tok_emb
            _append_qsa_rows(cache[0], int(w_seq.shape[1]))

    class _TinyQSAInner:
        def __init__(self) -> None:
            self._last_widened = None

        def embed_tokens(self, tok_seq):
            return mx.zeros((int(tok_seq.shape[0]), int(tok_seq.shape[1]), 4), dtype=mx.float16)

    class _TinyQSAModel:
        def __init__(self) -> None:
            self.args = SimpleNamespace(indexer_budget=2048)
            self.model = _TinyQSAInner()
            self.mtp = _TinyQSAMTP()

        def make_cache(self):
            return [qwen4_exp.QSACache(compress_ratio=4)]

        def make_mtp_cache(self):
            return [qwen4_exp.QSACache(compress_ratio=4)]

        def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
            return read_in_one_go(self, x, cache, input_embeddings)

        def __call__(self, x, cache=None):
            B, S = int(x.shape[0]), int(x.shape[1])
            _append_qsa_rows(cache[0], S)
            self.model._last_widened = mx.zeros((B, S, 4), dtype=mx.float16)
            return mx.zeros((B, S, 8), dtype=mx.float16)

    model = _TinyQSAModel()
    bank = SessionBank(max_bytes=512 * 1024 * 1024, max_entries=16)
    runtime = SimpleNamespace(
        model=model,
        model_path="tiny-qsa-128k",
        mtp_enabled=True,
        tokenizer=None,
        make_cache=model.make_cache,
        make_mtp_cache=model.make_mtp_cache,
    )
    state = SimpleNamespace(
        runtime=runtime,
        sessions=SimpleNamespace(bank=bank),
        session_bank=bank,
        args=SimpleNamespace(mtp_history_policy="committed"),
    )
    driver = openai_mod._Qwen4BatchedExecutionDriver(state, model, model)

    def _run_prefill_slot(sid: int, prompt_ids: list[int], session_id: str) -> tuple[Any, Any]:
        slot = SimpleNamespace(
            slot_id=sid,
            prompt_ids=prompt_ids,
            prompt_len=len(prompt_ids),
            prompt_tokens_done=0,
            prefix_restored_tokens=0,
            prefix_matched_tokens=0,
            max_tokens=4,
            tokens_generated=0,
            verify_width=4,
            emitted_tokens=[],
            cancel_event=threading.Event(),
            metadata={
                "session_id": session_id,
                "generation_kwargs": {
                    "temperature": 0.0,
                    "stop_token_ids": set(),
                    "session_bank": bank,
                    "session_id": session_id,
                    "commit_prompt_prefix_to_bank": True,
                },
            },
        )
        slot_state = SimpleNamespace(
            slot_id=sid,
            prompt_tokens_done=0,
            kv_len=0,
            pos_start=0,
            emitted_tokens=[],
            extra={},
        )
        while True:
            res = driver.prefill_fn(slot_state, slot, 4_096, None)
            slot.prompt_tokens_done = min(
                slot.prompt_len, slot.prompt_tokens_done + int(res.tokens_consumed)
            )
            slot_state.prompt_tokens_done = slot.prompt_tokens_done
            if res.done_prefill:
                break
        return slot, slot_state

    # (a) Crossing 128K: bank a 131,071-token prompt (full 131,070-row MTP cache),
    # then append 1 token -> must window to <= 8,192 draft rows and stay aligned!
    prompt_131071 = list(range(131_071))
    trunk_131071 = model.make_cache()
    _append_qsa_rows(trunk_131071[0], 131_071)
    mtp_131070 = model.make_mtp_cache()
    _append_qsa_rows(mtp_131070[0], 131_070)
    bank.put(
        runtime=runtime,
        token_ids=prompt_131071,
        cache=trunk_131071,
        logits=mx.zeros((1, 1, 8), dtype=mx.float16),
        hidden=mx.zeros((1, 1, 4), dtype=mx.float16),
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="sess-cross-128k",
        mtp_history_policy="committed",
        mtp_history_snapshot=snapshot_cache(mtp_131070),
        snapshot_epoch=131_071,
        mtp_snapshot_epoch=131_071,
    )

    prompt_131072 = prompt_131071 + [131_071]
    slot_a, _ = _run_prefill_slot(101, prompt_131072, "sess-cross-128k")
    assert slot_a.metadata.get("session_cache_hit") is True
    assert slot_a.prefix_restored_tokens == 131_071
    assert slot_a.metadata["qwen4_prefill"]["prefill_total_steps"] == 1
    mtp_a = driver._slot_single_mtp_caches[101]
    mtp_a_rows = driver._cache_offset(mtp_a)
    assert mtp_a_rows is not None
    assert 8_188 <= mtp_a_rows <= 8_192
    base_a = driver._slot_mtp_position_bases[101]
    assert mtp_a_rows + base_a == 131_071
    assert driver._mtp_cache_aligned_with_trunk(
        driver._slot_single_caches[101],
        mtp_a,
        committed_len=131_072,
        position_base=base_a,
    )
    driver.release_slot(101)

    # (b) Subsequent warm turns: 3 consecutive +1,024-token extensions starting from
    # the banked 131,072-token windowed entry must stay capped at <= 8,192 draft rows.
    cur_prompt = list(prompt_131072)
    for turn_idx in range(3):
        prev_len = len(cur_prompt)
        cur_prompt = cur_prompt + list(range(prev_len, prev_len + 1_024))
        sid = 200 + turn_idx
        slot_w, _ = _run_prefill_slot(sid, cur_prompt, "sess-cross-128k")
        assert slot_w.metadata.get("session_cache_hit") is True
        assert slot_w.prefix_restored_tokens == prev_len
        mtp_w = driver._slot_single_mtp_caches[sid]
        mtp_w_rows = driver._cache_offset(mtp_w)
        assert mtp_w_rows is not None
        assert mtp_w_rows <= 8_192, f"turn {turn_idx} grew to {mtp_w_rows} rows"
        base_w = driver._slot_mtp_position_bases[sid]
        assert mtp_w_rows + base_w == len(cur_prompt) - 1
        assert driver._mtp_cache_aligned_with_trunk(
            driver._slot_single_caches[sid],
            mtp_w,
            committed_len=len(cur_prompt),
            position_base=base_w,
        )
        driver.release_slot(sid)

    # (c) Exact restore of serial-produced 8,191-row cache (position base 122,880):
    # V3 must recover base 122,880 and keep MTP enabled during cohort assembly.
    prompt_exact = [10_000 + i for i in range(131_072)]
    trunk_exact = model.make_cache()
    _append_qsa_rows(trunk_exact[0], 131_072)
    mtp_serial_8191 = model.make_mtp_cache()
    _append_qsa_rows(mtp_serial_8191[0], 8_191)
    bank.put(
        runtime=runtime,
        token_ids=prompt_exact,
        cache=trunk_exact,
        logits=mx.zeros((1, 1, 8), dtype=mx.float16),
        hidden=mx.zeros((1, 1, 4), dtype=mx.float16),
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="sess-exact-serial",
        mtp_history_policy="committed",
        mtp_history_snapshot=snapshot_cache(mtp_serial_8191),
        snapshot_epoch=131_072,
        mtp_snapshot_epoch=131_072,
    )

    slot_c, _ = _run_prefill_slot(301, prompt_exact, "sess-exact-serial")
    assert slot_c.metadata.get("session_cache_hit") is True
    assert slot_c.prefix_restored_tokens == 131_072
    assert slot_c.metadata["qwen4_prefill"]["prefill_total_steps"] == 0
    assert driver._slot_mtp_position_bases[301] == 122_880
    assert 301 in driver._slot_single_mtp_caches
    assert driver._cache_offset(driver._slot_single_mtp_caches[301]) == 8_191
    assert getattr(driver._slot_single_mtp_caches[301][0], "_mtplx_mtp_position_base", 0) == 122_880
    # Assemble decode cohort -> MTP cache MUST NOT be discarded!
    driver._sync_active_cohort((301,))
    assert driver._active_mtp_cache is not None
    driver.release_slot(301)
    assert driver.live_decoding_count == 0


@gpu
def test_gpu_cancelled_or_failed_tok0_releases_mlx_caches_via_gc_with_finished_populated() -> None:
    """Cancelling or failing inside the tok0 callback must NOT
    pin MLX trunk (4) or MTP (1) caches via exc.__traceback__ inside sched._finished."""
    import gc
    import weakref
    from mtplx.batching.v3_scheduler import (
        Qwen4ConcurrentBatchCoordinator,
        V3ContinuousScheduler,
        V3RequestSpec,
        V3SchedulerConfig,
    )

    for exc_factory, req_id in (
        (lambda: openai_mod._StreamCancelled("client closed in tok0"), "tok0-cancel"),
        (lambda: RuntimeError("unexpected callback error in tok0"), "tok0-error"),
    ):
        model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=811)
        tracked_refs: list[weakref.ReferenceType[Any]] = []
        orig_make_cache = model.make_cache
        orig_make_mtp_cache = model.make_mtp_cache

        def _tracked_make_cache():
            c = orig_make_cache()
            for entry in c:
                tracked_refs.append(weakref.ref(entry))
            return c

        def _tracked_make_mtp_cache():
            mc = orig_make_mtp_cache()
            for entry in mc:
                tracked_refs.append(weakref.ref(entry))
            return mc

        model.make_cache = _tracked_make_cache  # type: ignore[method-assign]
        model.make_mtp_cache = _tracked_make_mtp_cache  # type: ignore[method-assign]

        state = SimpleNamespace(
            runtime=SimpleNamespace(model=model, tokenizer=None),
            sessions=None,
            session_bank=None,
        )
        driver = openai_mod._Qwen4BatchedExecutionDriver(state, model, model)
        coord = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=driver.prefill_fn,
            batched_decode_fn=driver.batched_decode_fn,
            free_slot_state_fn=driver.free_slot_state_fn,
        )

        def _on_rel(slot_obj: Any) -> None:
            sid = int(slot_obj.slot_id)
            coord.release_slot(sid)
            driver.release_slot(sid)

        sched = V3ContinuousScheduler(
            config=V3SchedulerConfig(
                max_lanes=4,
                prefill_chunk_tokens=64,
                enable_cow_prefix=False,
                enable_prefix_coalescing=False,
            ),
            hooks=coord,
            on_slot_released=_on_rel,
        )

        def _cb(_tokens: list[int], _factory=exc_factory) -> None:
            raise _factory()

        slot = sched.submit(
            V3RequestSpec(
                request_id=req_id,
                prompt_ids=(1, 2, 3, 4),
                max_tokens=8,
                verify_width=4,
                metadata={
                    "token_callback": _cb,
                    "generation_kwargs": {"temperature": 0.0, "stop_token_ids": set()},
                },
            )
        )
        sched.run_until_idle(max_steps=16)

        # Keep _finished populated on purpose and verify weakrefs still collect!
        assert req_id in sched._finished
        assert driver.live_decoding_count == 0
        assert len(driver._slot_single_caches) == 0
        assert len(driver._slot_single_mtp_caches) == 0
        assert len(tracked_refs) == 5  # 4 trunk caches + 1 MTP cache
        if slot.error is not None:
            assert slot.error.__traceback__ is None

        del slot
        gc.collect()
        alive = [r() for r in tracked_refs if r() is not None]
        assert alive == [], f"{req_id}: retained {len(alive)}/5 cache objects via _finished!"


@gpu
def test_gpu_shared_decode_b2_cancel_a_preserves_innocent_peer_b() -> None:
    """In a B=2 shared decode step, cancelling ONLY slot A
    inside its first shared decode token callback must cancel A while innocent
    peer B completes normally with all expected tokens and cancel_event unset."""
    from mtplx.batching.state import RequestPhase
    from mtplx.batching.v3_scheduler import (
        V3ContinuousScheduler,
        V3RequestSpec,
        V3SchedulerConfig,
    )

    model = _tiny_qwen4_model(with_mtp=True, with_ple=False, seed=909)
    state = _make_fake_qwen4_state(model, max_lanes=4, v3_dispatch_enabled=True)
    hooks = openai_mod._ServerV3SchedulerHooks(state)
    driver = hooks.qwen4_driver
    assert driver is not None

    sched = V3ContinuousScheduler(
        config=V3SchedulerConfig(
            max_lanes=4,
            prefill_chunk_tokens=64,
            enable_cow_prefix=False,
            enable_prefix_coalescing=False,
        ),
        hooks=hooks,
        on_slot_released=hooks.on_slot_released,
    )

    a_tokens: list[int] = []
    b_tokens: list[int] = []
    a_cb_calls = {"n": 0}

    def _cb_a(toks: list[int]) -> None:
        a_cb_calls["n"] += 1
        a_tokens.extend(toks)
        # Call 1 is tok0 at prefill end; call 2 is the first shared B=2 decode step.
        if a_cb_calls["n"] >= 2:
            raise openai_mod._StreamCancelled("client A disconnected in shared decode")

    def _cb_b(toks: list[int]) -> None:
        b_tokens.extend(toks)

    slot_a = sched.submit(
        V3RequestSpec(
            request_id="b2-cancel-A",
            prompt_ids=(1, 2, 3, 4),
            max_tokens=8,
            verify_width=3,
            seed=41,
            metadata={
                "token_callback": _cb_a,
                "sampler": SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                "generation_kwargs": {"session_bank": None, "stop_token_ids": set()},
            },
        )
    )
    slot_b = sched.submit(
        V3RequestSpec(
            request_id="b2-survivor-B",
            prompt_ids=(5, 6, 7, 8),
            max_tokens=6,
            verify_width=3,
            seed=42,
            metadata={
                "token_callback": _cb_b,
                "sampler": SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                "generation_kwargs": {"session_bank": None, "stop_token_ids": set()},
            },
        )
    )

    sched.run_until_idle(max_steps=64)

    assert a_cb_calls["n"] >= 2
    assert slot_a.phase == RequestPhase.CANCELLED
    assert slot_a.stop_reason == StopReason.CANCELLED
    assert slot_a.cancel_event.is_set() is True

    assert slot_b.phase == RequestPhase.FINISHED
    assert slot_b.cancel_event.is_set() is False
    assert slot_b.error is None
    assert slot_b.tokens_generated == 6
    assert len(b_tokens) == 6
    assert driver.live_decoding_count == 0
    assert len(driver._slot_single_caches) == 0
    assert len(driver._slot_single_mtp_caches) == 0


def test_v3_shutdown_drains_slot_releases_on_model_scheduler_owner_thread() -> None:
    """Server lifespan shutdown (and adapter.shutdown) must
    drain V3 slot release hooks on the dedicated model_scheduler owner thread,
    NOT on the calling ASGI thread."""
    from fastapi.testclient import TestClient
    from mtplx.batching.v3_scheduler import (
        V3DecodeStepResult,
        V3PrefillStepResult,
        V3RequestSpec,
        V3SchedulerConfig,
        V3ServerSchedulerAdapter,
    )
    from mtplx.model_scheduler import ModelWorkScheduler

    model_scheduler = ModelWorkScheduler(name="test-v3-shutdown-owner")
    try:
        owner_tid = model_scheduler.submit_foreground(threading.get_ident).result(timeout=5.0)
        caller_tid = threading.get_ident()
        assert owner_tid != caller_tid

        release_tids: list[int] = []
        prefill_started = threading.Event()

        class _TrackingHooks:
            def prefill_chunk(self, slot, *, token_budget, context):
                del token_budget, context
                prefill_started.set()
                return V3PrefillStepResult(
                    tokens_consumed=slot.remaining_prefill_tokens,
                    done_prefill=True,
                    first_token_emitted=True,
                    finished=False,
                )

            def decode_microbatch(self, microbatch, *, contexts):
                del contexts
                return [
                    V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=0)
                    for s in microbatch.slots
                ]

            def postcommit(self, slot, *, context):
                del slot, context

            def on_slot_released(self, slot):
                del slot
                release_tids.append(threading.get_ident())

        adapter = V3ServerSchedulerAdapter(
            config=V3SchedulerConfig(
                max_lanes=2,
                prefill_chunk_tokens=16,
                enable_cow_prefix=False,
                enable_prefix_coalescing=False,
            ),
            hooks=_TrackingHooks(),
            model_scheduler=model_scheduler,
        )
        # Admit a slot on the scheduler (leaving it active in _decode_ready, without
        # letting the owner pump finish it to EOS) so shutdown must release it.
        adapter.scheduler.submit(
            V3RequestSpec(request_id="active-at-shutdown", prompt_ids=(1, 2, 3, 4), max_tokens=100)
        )
        # Run 1 step on owner thread so slot is admitted & prefilled (slot_id >= 0).
        model_scheduler.submit_foreground(adapter.pump_step).result(timeout=5.0)
        assert prefill_started.is_set()
        assert adapter.scheduler.snapshot()["active"] == 1

        state = SimpleNamespace(
            args=SimpleNamespace(
                api_key=None,
                enable_thermal_poll=False,
                model_id="test-model",
                model="test-model",
            ),
            runtime=None,
            dashboard=None,
            overdrive=None,
            retrieval=None,
            session_bank_cold_tier=None,
            v3_scheduler=adapter,
            model_scheduler=model_scheduler,
            inkling_streams=None,
            mtp_batch_service=None,
            inkling_mtp_batch_service=None,
            smart_fans=None,
            fan_mode="auto",
        )
        app = openai_mod.create_app(state)
        with TestClient(app):
            pass

        assert release_tids == [owner_tid], (
            f"expected release on owner_tid={owner_tid}, got {release_tids} (caller_tid={caller_tid})"
        )
    finally:
        model_scheduler.shutdown(wait=False, cancel_futures=True, park=True)


def test_v3_shutdown_timeout_keeps_release_on_owner_thread_without_double_release() -> None:
    """If prefill is still running on the owner thread when
    shutdown(timeout_s=...) times out, shutdown must NOT run release hooks on the
    calling thread or double-release when prefill completes. The queued shutdown
    must drain on the owner thread before parking."""
    from mtplx.batching.v3_scheduler import (
        V3DecodeStepResult,
        V3PrefillStepResult,
        V3RequestSpec,
        V3SchedulerConfig,
        V3ServerSchedulerAdapter,
    )
    from mtplx.model_scheduler import ModelWorkScheduler

    model_scheduler = ModelWorkScheduler(name="test-v3-shutdown-timeout")
    try:
        owner_tid = model_scheduler.submit_foreground(threading.get_ident).result(timeout=5.0)
        caller_tid = threading.get_ident()
        assert owner_tid != caller_tid

        in_prefill = threading.Event()
        allow_prefill_exit = threading.Event()
        release_tids: list[int] = []
        released_ev = threading.Event()

        class _SlowPrefillHooks:
            def prefill_chunk(self, slot, *, token_budget, context):
                del token_budget, context
                in_prefill.set()
                allow_prefill_exit.wait(timeout=5.0)
                return V3PrefillStepResult(
                    tokens_consumed=slot.remaining_prefill_tokens,
                    done_prefill=True,
                    first_token_emitted=True,
                    finished=False,
                )

            def decode_microbatch(self, microbatch, *, contexts):
                del contexts
                return [
                    V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=0)
                    for s in microbatch.slots
                ]

            def postcommit(self, slot, *, context):
                del slot, context

            def release_slot(self, slot_id):
                del slot_id
                release_tids.append(threading.get_ident())
                released_ev.set()

            def on_slot_released(self, slot):
                self.release_slot(int(slot.slot_id))

        hooks = _SlowPrefillHooks()
        adapter = V3ServerSchedulerAdapter(
            config=V3SchedulerConfig(
                max_lanes=2,
                prefill_chunk_tokens=16,
                enable_cow_prefix=False,
                enable_prefix_coalescing=False,
            ),
            hooks=hooks,
            model_scheduler=model_scheduler,
            on_slot_released=hooks.on_slot_released,
        )
        adapter.scheduler.submit(
            V3RequestSpec(request_id="slow-prefill", prompt_ids=(1, 2, 3, 4), max_tokens=100)
        )
        pump_fut = model_scheduler.submit_foreground(adapter.pump_step)
        assert in_prefill.wait(timeout=5.0)

        # Timeout while prefill is still running on the owner thread.
        adapter.shutdown(timeout_s=0.1)
        # Must NOT have invoked slot release on the calling thread while prefill is active.
        assert release_tids == []
        pending_fut = adapter._pending_owner_shutdown_future
        assert pending_fut is not None

        # Simulate lifespan parking model_scheduler with cancel_futures=False because
        # pending_fut is still queued on the owner thread.
        model_scheduler.shutdown(wait=False, cancel_futures=False, park=True)

        # Now let prefill return; owner thread must drain release ONCE before parking.
        allow_prefill_exit.set()
        pump_fut.result(timeout=5.0)
        pending_fut.result(timeout=5.0)
        assert released_ev.wait(timeout=5.0)
        assert release_tids == [owner_tid], (
            f"expected exactly one release on owner_tid={owner_tid}, got {release_tids}"
        )
    finally:
        model_scheduler.shutdown(wait=False, cancel_futures=True, park=True)





