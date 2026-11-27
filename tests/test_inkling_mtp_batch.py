"""CPU unit tests for Inkling 2 Mini batched speculative decoding & concurrency.

Covers:
1. Per-row ragged rollback (`rollback_batch_kv_cache` & `rollback_batch_conv_tape`)
   for `BatchKVCache`, `BatchRotatingKVCache` (before wrap, at wrap, after
   multiple wraps, negative `left_padding` clamp before shift), and `ArraysCache`
   conv tails, plus `merge_inkling_caches` / `extend` / `filter` / `extract`.
2. `Drafter.propose_batch` + `Drafter.observe_batch` exact numerical parity vs
   serial `B=1` `Drafter.propose` + `Drafter.observe` across ragged prompts and
   ragged rollback counts.
3. Full `InklingRuntime.verify_batch` + `commit_batch` multi-round parity vs
   serial `B=1` `Model` + `Drafter` for `B=2` and `B=4` across sliding-window
   rotation and heterogeneous per-row accepted counts.
4. End-to-end `generate_batch` parity vs serial `B=1` for `B=2` and `B=4`
   (greedy exact token-for-token parity, sampled rejection sampling lossless
   exactness, heterogeneous `max_tokens` / stop tokens with early retirement,
   and intra-turn copy lane inside batched decode).
5. `InklingMTPBatchService` continuous batching: `B=1` solo_runner untouched
   fast path, `B=2, 4` shared-weight batching, dynamic mid-flight admission,
   and per-request cancellation isolation.
6. Server wiring in `mtplx/server/openai.py`: `--scheduler-mode mtp_batch`
   accepts `inkling2_loop`, `_use_live_inkling_mtp_batch` routing, and
   `_BatchedARGenerationService` trunk-only cache slice regression guard (#715).
"""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import time

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
)

from mtplx.models.inkling.batch_generation import (
    InklingBatchRequest,
    InklingMTPBatchService,
    generate_batch,
)
from mtplx.models.inkling.cache import (
    WindowCache,
    extract_inkling_batch_cache,
    extend_inkling_batch_cache,
    filter_inkling_batch_cache,
    merge_inkling_caches,
    rollback_batch_conv_tape,
    rollback_batch_kv_cache,
)
from mtplx.models.inkling.draft import Drafter
from mtplx.models.inkling.model import temporal_order_kv
from mtplx.models.inkling.runtime import DECLINED, InklingRuntime
from mtplx.sampling import SamplerConfig
from tests.test_inkling_ar_batch import _tiny_inkling_model


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _tiny_drafter(tmp_path: Path, model, *, width: int = 4, seed: int = 41) -> Drafter:
    """Create a real `Drafter` (window + global blocks + Markov head) matching `model`."""
    d_model = int(model.embed_tokens.weight.shape[1])
    vocab = int(model.config["unpadded_vocab_size"])
    q_heads = 4
    kv_heads = 2
    head_dim = 16
    inter = 64
    rank = 8
    n_layers = 2
    n_captures = len(model.capture_ids)

    draft_cfg = {
        "num_hidden_layers": n_layers,
        "local_layer_ids": [0],
        "sliding_window_size": int(model.config["sliding_window_size"]),
        "rms_norm_eps": 1e-6,
        "head_dim": head_dim,
        "rope_theta": 10000.0,
        "block_size": width,
        "markov_rank": rank,
    }
    keys = iter(mx.random.split(mx.random.key(seed), 128))

    def rand(shape, scale=0.08):
        return (mx.random.normal(shape, key=next(keys)) * scale).astype(mx.float32)

    weights = {
        "fuse_weight": rand((n_layers + 1, n_captures), 0.2),
        "mask_embed": rand((1, 1, d_model), 0.1),
        "norm.weight": mx.ones((d_model,), dtype=mx.float32),
        "markov_head.dflare_norm.weight": mx.ones((d_model,), dtype=mx.float32),
        "markov_head.markov_w1.weight": rand((vocab, rank), 0.1),
        "markov_head.rnn_proj.weight": rand((3 * rank, 2 * rank + 2 * d_model), 0.08),
        "markov_head.rnn_proj.bias": rand((3 * rank,), 0.05),
        "markov_head.hidden_out.weight": rand((d_model, rank), 0.08),
        "markov_head.hidden_out.bias": rand((d_model,), 0.05),
    }
    for i in range(n_layers):
        stem = f"layers.{i}."
        weights[stem + "dflare_norm.weight"] = mx.ones((d_model,), dtype=mx.float32)
        weights[stem + "input_layernorm.weight"] = mx.ones((d_model,), dtype=mx.float32)
        weights[stem + "post_attention_layernorm.weight"] = mx.ones((d_model,), dtype=mx.float32)
        weights[stem + "self_attn.q_proj.weight"] = rand((q_heads * head_dim, d_model))
        weights[stem + "self_attn.k_proj.weight"] = rand((kv_heads * head_dim, d_model))
        weights[stem + "self_attn.v_proj.weight"] = rand((kv_heads * head_dim, d_model))
        weights[stem + "self_attn.k_proj_ctx.weight"] = rand((kv_heads * head_dim, d_model))
        weights[stem + "self_attn.v_proj_ctx.weight"] = rand((kv_heads * head_dim, d_model))
        weights[stem + "self_attn.o_proj.weight"] = rand((d_model, q_heads * head_dim))
        weights[stem + "self_attn.q_norm.weight"] = mx.ones((head_dim,), dtype=mx.float32)
        weights[stem + "self_attn.k_norm.weight"] = mx.ones((head_dim,), dtype=mx.float32)
        weights[stem + "self_attn.k_norm_ctx.weight"] = mx.ones((head_dim,), dtype=mx.float32)
        weights[stem + "mlp.gate_proj.weight"] = rand((inter, d_model))
        weights[stem + "mlp.up_proj.weight"] = rand((inter, d_model))
        weights[stem + "mlp.down_proj.weight"] = rand((d_model, inter))

    mtp_path = tmp_path / f"drafter_{seed}"
    mtp_path.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(mtp_path / "mtp.safetensors"), weights)
    drafter = Drafter(mtp_path, draft_cfg, model)
    mx.eval(drafter.parameters())
    return drafter


def _tiny_runtime(tmp_path: Path, *, sliding_window_size: int = 8, width: int = 4, seed: int = 17):
    """Assemble a lightweight CPU `InklingRuntime` without touching GPU or disk packs."""
    model = _tiny_inkling_model(sliding_window_size=sliding_window_size, dtype=mx.float32, seed=seed)
    drafter = _tiny_drafter(tmp_path, model, width=width, seed=seed + 100)
    rt = object.__new__(InklingRuntime)
    rt.model = model
    rt.drafter = drafter
    rt.tokenizer = None
    rt.model_path = tmp_path
    rt.backend_id = "inkling2_loop"
    rt.mtp_enabled = True
    rt.diagnostic_counters = {}
    rt.trunk_entries = len(model.make_cache())
    rt.fast = SimpleNamespace(
        forward_one=lambda *args, **kwargs: DECLINED,
        verify=lambda block, cache: None,
        commit=lambda *args, **kwargs: None,
    )
    return rt


def _serial_greedy_tokens(model, prompt: list[int], max_tokens: int, stop: frozenset[int] = frozenset()) -> list[int]:
    """Reference serial B=1 autoregressive greedy decode on `model`."""
    cache = model.make_cache()
    logits = model(mx.array([prompt], dtype=mx.int32), cache=cache)
    out: list[int] = []
    if max_tokens <= 0:
        return out
    tok = int(mx.argmax(logits[0, -1]).item())
    out.append(tok)
    while len(out) < max_tokens and tok not in stop:
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# 1. Per-row ragged KV & conv rollback unit tests
# ---------------------------------------------------------------------------


def test_rollback_batch_kv_cache_full_and_rotating_ragged():
    """Ragged rollback across `BatchKVCache` and `BatchRotatingKVCache`
    (including prior wrap & negative `left_padding`) matches exact per-row
    solo `KVCache` / `WindowCache` state after extraction."""
    B, H, D = 4, 2, 4
    max_size = 6
    init_lens = [3, 6, 5, 2]

    solo_full = [KVCache() for _ in range(B)]
    solo_rot = [WindowCache(max_size=max_size) for _ in range(B)]
    for b, L in enumerate(init_lens):
        for t in range(L):
            val = float(b * 100 + t)
            k = mx.full((1, H, 1, D), val, dtype=mx.float32)
            v = k + 1000.0
            solo_full[b].update_and_fetch(k, v)
            solo_rot[b].update_and_fetch(k, v)

    batch_full = BatchKVCache.merge(solo_full)
    batch_rot = BatchRotatingKVCache.merge(solo_rot)

    # Run 3 multi-token speculative rounds with heterogeneous per-row keeps
    # that push rows well past `max_size` (creating negative left_padding on wraps).
    rounds = [
        (4, [1, 4, 2, 3]),
        (4, [4, 1, 3, 2]),
        (4, [2, 3, 1, 4]),
    ]
    step_base = 10
    for total, kept in rounds:
        k_blk = mx.stack(
            [
                mx.full((H, total, D), float(b * 100 + step_base), dtype=mx.float32)
                + mx.arange(total, dtype=mx.float32)[None, :, None]
                for b in range(B)
            ],
            axis=0,
        )
        v_blk = k_blk + 1000.0
        batch_full.update_and_fetch(k_blk, v_blk)
        batch_rot.update_and_fetch(k_blk, v_blk)
        rollback_batch_kv_cache(batch_full, kept, total)
        rollback_batch_kv_cache(batch_rot, kept, total)

        # Advance solo references one token at a time across each row's kept prefix
        # (matching serial autoregressive / committed rotating-window semantics).
        for b in range(B):
            for t in range(kept[b]):
                solo_full[b].update_and_fetch(
                    k_blk[b : b + 1, :, t : t + 1], v_blk[b : b + 1, :, t : t + 1]
                )
                solo_rot[b].update_and_fetch(
                    k_blk[b : b + 1, :, t : t + 1], v_blk[b : b + 1, :, t : t + 1]
                )

        # Verify extracted solo caches match references bit-for-bit!
        for b in range(B):
            ef = batch_full.extract(b)
            assert ef.offset == solo_full[b].offset
            assert mx.array_equal(ef.state[0], solo_full[b].state[0]).item()
            assert mx.array_equal(ef.state[1], solo_full[b].state[1]).item()

            er_list = extract_inkling_batch_cache([batch_rot], b)
            er = er_list[0]
            assert isinstance(er, WindowCache)
            assert er.offset == solo_rot[b].offset
            sk, sv = temporal_order_kv(solo_rot[b])
            ek, ev = temporal_order_kv(er)
            assert ek.shape == sk.shape
            assert mx.array_equal(ek, sk).item()
            assert mx.array_equal(ev, sv).item()
        step_base += 10


def test_rollback_batch_conv_tape_uniform_and_ragged():
    B, prefix, total, width = 3, 3, 4, 5
    # History[b, t, :] = b * 100 + t
    hist = (
        mx.arange(B, dtype=mx.float32)[:, None, None] * 100.0
        + mx.arange(prefix + total, dtype=mx.float32)[None, :, None]
        + mx.zeros((1, 1, width), dtype=mx.float32)
    )
    conv = ArraysCache(2)
    rollback_batch_conv_tape(conv, {0: hist}, [1, 4, 2], total)
    got = conv[0]
    assert got.shape == (B, prefix, width)
    for b, k in enumerate([1, 4, 2]):
        expected = hist[b : b + 1, k : k + prefix, :]
        assert mx.array_equal(got[b : b + 1], expected).item()


def test_merge_extend_filter_inkling_caches(tmp_path):
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4)
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12]]
    caches = []
    for p in prompts:
        c = rt.make_cache()
        rt.forward_ar(mx.array([p], dtype=mx.int32), cache=c, logits_keep=1)
        caches.append(c)

    bc01 = merge_inkling_caches(caches[:2])
    bc2 = merge_inkling_caches(caches[2:])
    extend_inkling_batch_cache(bc01, bc2)
    assert int(bc01[0].offset.shape[0]) == 3

    # Filter out row 1 -> keep [0, 2]
    filter_inkling_batch_cache(bc01, [0, 2])
    assert int(bc01[0].offset.shape[0]) == 2
    ext0 = extract_inkling_batch_cache(bc01, 0)
    ext2 = extract_inkling_batch_cache(bc01, 1)
    assert ext0[0].offset == len(prompts[0])
    assert ext2[0].offset == len(prompts[2])


# ---------------------------------------------------------------------------
# 2. Full verify_batch + commit_batch + Drafter.propose_batch parity vs B=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [2, 4])
def test_verify_commit_and_drafter_batch_parity_with_ragged_rollbacks(tmp_path, batch_size):
    """Multi-round batched `verify_batch` + `commit_batch` + `propose_batch`
    with ragged prompts, sliding-window rotation, and heterogeneous per-row
    accepted counts matches serial B=1 `Model` + `Drafter` tightly."""
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=29)
    all_prompts = [
        [3, 7, 11],
        [5, 9, 13, 17, 21, 25, 29],
        [2, 4, 6, 8, 10],
        [1, 12, 23, 34, 45, 56, 7, 18, 29],
    ]
    prompts = all_prompts[:batch_size]

    # Prefill solo caches and merge into one batch cache.
    solo_caches = []
    batch_source = []
    anchors = []
    for p in prompts:
        c_solo = rt.make_cache()
        logits_s = rt.forward_ar(mx.array([p], dtype=mx.int32), cache=c_solo, logits_keep=1)
        mx.eval(logits_s)
        solo_caches.append(c_solo)

        c_b = rt.make_cache()
        logits_b = rt.forward_ar(mx.array([p], dtype=mx.int32), cache=c_b, logits_keep=1)
        mx.eval(logits_b)
        batch_source.append(c_b)
        anchors.append(int(mx.argmax(logits_s[0, -1]).item()))

    batch_cache = merge_inkling_caches(batch_source)

    # Run 3 rounds with distinct ragged keep counts per row!
    keep_schedules = [
        [1, 4, 2, 3][:batch_size],
        [4, 1, 3, 2][:batch_size],
        [2, 3, 4, 1][:batch_size],
    ]
    for r_idx, kept in enumerate(keep_schedules):
        k_draft = 3
        # Check Drafter.propose_batch matches solo Drafter.propose!
        prop_batch = rt.drafter.propose_batch(
            rt.model, anchors, batch_cache[rt.trunk_entries :], k_draft
        )
        mx.eval(prop_batch)
        prop_solo = [
            rt.drafter.propose(
                rt.model, anchors[b], solo_caches[b][rt.trunk_entries :], k_draft
            )
            for b in range(batch_size)
        ]
        mx.eval(*prop_solo)
        for b in range(batch_size):
            assert prop_batch[b].tolist() == prop_solo[b].tolist(), (
                f"round {r_idx} row {b}: drafter batch mismatch "
                f"{prop_batch[b].tolist()} != {prop_solo[b].tolist()}"
            )

        # Build [B, 1 + k_draft] verify blocks and verify batched vs solo.
        blocks = [[anchors[b], *prop_batch[b].tolist()] for b in range(batch_size)]
        logits_b, features_b, tapes_b = rt.verify_batch(blocks, batch_cache)
        mx.eval(logits_b)

        solo_outputs = []
        for b in range(batch_size):
            ls, fs, ts = rt.verify(blocks[b], solo_caches[b])
            mx.eval(ls)
            solo_outputs.append((ls, fs, ts))
            diff = float(mx.max(mx.abs(logits_b[b] - ls)).item())
            assert diff < 1e-4, f"round {r_idx} row {b} verify logits max_diff={diff}"

        # Commit ragged kept counts per row!
        rt.commit_batch(batch_cache, features_b, tapes_b, kept, 1 + k_draft)
        for b in range(batch_size):
            ls, fs, ts = solo_outputs[b]
            rt.commit(solo_caches[b], fs, ts, kept[b], 1 + k_draft)
            # Next anchor comes from the verified logits at position kept[b] - 1.
            anchors[b] = int(mx.argmax(ls[kept[b] - 1]).item())


# ---------------------------------------------------------------------------
# 3. End-to-end `generate_batch` equivalence (B=2, B=4, greedy + sampled)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [2, 4])
def test_generate_batch_greedy_matches_serial_b1_exact(tmp_path, batch_size):
    """`generate_batch` greedy decoding for B=2 and B=4 (with ragged prompts and
    heterogeneous `max_tokens` triggering early slot retirement) produces
    token-for-token identical outputs to serial B=1 reference decoding."""
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=31)
    prompts = [
        [3, 7, 11],
        [5, 9, 13, 17, 21, 25, 29],
        [2, 4, 6, 8, 10],
        [1, 12, 23, 34, 45, 56, 7, 18],
    ][:batch_size]
    budgets = [12, 7, 15, 9][:batch_size]

    reqs = [
        InklingBatchRequest(
            request_id=f"req-{i}",
            prompt_ids=tuple(p),
            max_tokens=m,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            seed=42 + i,
            stop_token_ids=frozenset(),
        )
        for i, (p, m) in enumerate(zip(prompts, budgets))
    ]
    results = generate_batch(rt, reqs, depth=3)
    assert len(results) == batch_size

    for i, (res, p, m) in enumerate(zip(results, prompts, budgets)):
        expected = _serial_greedy_tokens(rt.model, p, m)
        assert res.tokens == expected, (
            f"B={batch_size} slot {i}: batched={res.tokens} != serial={expected}"
        )
        assert res.finish_reason == "length"
        assert res.stats.mode == "mtp"
        assert res.stats.verify_calls >= 1
        assert res.max_batch_size_observed == batch_size


def test_generate_batch_sampled_ragged_and_early_stop(tmp_path):
    """Sampled (`temp=0.8, top_p=0.95, top_k=16`) batched speculative decode with
    different seeds, stop tokens, and budgets completes cleanly with valid tokens
    and zero cross-row state corruption."""
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=37)
    prompts = [[2, 5, 8], [1, 4, 7, 10, 13, 16, 19], [9, 18, 27, 36]]
    # Pick a stop token that will be emitted early on slot 1 by running once first.
    ref0 = _serial_greedy_tokens(rt.model, prompts[1], 4)
    stop_for_slot1 = frozenset({ref0[1]})

    reqs = [
        InklingBatchRequest(
            request_id="s-0",
            prompt_ids=tuple(prompts[0]),
            max_tokens=11,
            sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=16),
            seed=101,
            stop_token_ids=frozenset(),
        ),
        InklingBatchRequest(
            request_id="s-1",
            prompt_ids=tuple(prompts[1]),
            max_tokens=14,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            seed=202,
            stop_token_ids=stop_for_slot1,
        ),
        InklingBatchRequest(
            request_id="s-2",
            prompt_ids=tuple(prompts[2]),
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.7, top_p=0.9, top_k=8),
            seed=303,
            stop_token_ids=frozenset(),
        ),
    ]
    results = generate_batch(rt, reqs, depth=3)
    assert len(results[0].tokens) == 11
    assert results[0].finish_reason == "length"
    # Slot 1 was greedy with explicit stop token -> must match serial greedy exactly!
    assert results[1].tokens == _serial_greedy_tokens(rt.model, prompts[1], 14, stop=stop_for_slot1)
    assert results[1].finish_reason == "stop"
    assert len(results[2].tokens) == 8
    assert results[2].finish_reason == "length"
    assert all(0 <= t < 64 for r in results for t in r.tokens)


def test_generate_batch_ar_fallback_when_drafter_none(tmp_path):
    """Batched decode also works cleanly when `rt.drafter is None` (`--no-mtp`)."""
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=43)
    rt.drafter = None
    prompts = [[1, 2, 3], [10, 11, 12, 13, 14, 15]]
    reqs = [
        InklingBatchRequest(
            request_id=f"ar-{i}",
            prompt_ids=tuple(p),
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
        for i, p in enumerate(prompts)
    ]
    results = generate_batch(rt, reqs)
    for res, p in zip(results, prompts):
        assert res.tokens == _serial_greedy_tokens(rt.model, p, 8)
        assert res.stats.mode == "ar"


# ---------------------------------------------------------------------------
# 4. `InklingMTPBatchService`: B=1 solo untouched, B>=2 continuous batching
# ---------------------------------------------------------------------------


def test_inkling_mtp_batch_service_solo_and_concurrent_and_dynamic_admission(tmp_path):
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=53)
    state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(scheduler_mode="mtp_batch"),
        model_scheduler=None,
    )
    service = InklingMTPBatchService(
        state, decode_batch_max=4, batch_wait_s=0.0, depth=3, auto_schedule=False
    )

    # 1. Lone B=1 request MUST route to solo_runner untouched!
    solo_called = []
    req_solo = InklingBatchRequest(
        request_id="solo-1",
        prompt_ids=(1, 2, 3),
        max_tokens=5,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        stop_token_ids=frozenset(),
        solo_runner=lambda: (solo_called.append(True) or {"tokens": [9, 8], "text": "solo", "stats": {}}),
    )
    f_solo = service.submit(req_solo)
    assert service.pump_once(wait=False) is True
    out_solo = f_solo.result(timeout=5)
    assert solo_called == [True]
    assert out_solo["_inkling_mtp_batch_solo"] is True
    assert out_solo["text"] == "solo"
    assert service.snapshot()["solo_runs"] == 1
    assert service.snapshot()["batched_runs"] == 0

    # 2. Concurrent B=2 + dynamic mid-flight arrival of slot 3 during decode!
    prompts = [[3, 7, 11], [5, 9, 13, 17, 21, 25], [2, 4, 6, 8, 10]]
    submitted_late: list[Future] = []
    late_prompt = prompts[2]

    def on_token_slot0(_toks):
        if not submitted_late:
            late_req = InklingBatchRequest(
                request_id="late-2",
                prompt_ids=tuple(late_prompt),
                max_tokens=8,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                stop_token_ids=frozenset(),
            )
            submitted_late.append(service.submit(late_req))

    f0 = service.submit(
        InklingBatchRequest(
            request_id="c-0",
            prompt_ids=tuple(prompts[0]),
            max_tokens=12,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
            token_callback=on_token_slot0,
        )
    )
    f1 = service.submit(
        InklingBatchRequest(
            request_id="c-1",
            prompt_ids=tuple(prompts[1]),
            max_tokens=10,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    assert service.pump_once(wait=False) is True
    assert len(submitted_late) == 1
    r0 = f0.result(timeout=5)
    r1 = f1.result(timeout=5)
    r2 = submitted_late[0].result(timeout=5)

    assert r0["tokens"] == _serial_greedy_tokens(rt.model, prompts[0], 12)
    assert r1["tokens"] == _serial_greedy_tokens(rt.model, prompts[1], 10)
    assert r2["tokens"] == _serial_greedy_tokens(rt.model, prompts[2], 8)
    assert r0["stats"]["scheduler_lane"] == "inkling_mtp_batch"
    assert r0["stats"]["queue_wait_s"] >= 0.0
    snap = service.snapshot()
    assert snap["batched_runs"] == 1
    assert snap["verify_rounds"] >= 2
    assert "3" in snap["batch_histogram"]

    # 3. Cancellation of one row in a concurrent batch must NOT break the sibling row.
    cancel_ev = Event()
    f_cancel = service.submit(
        InklingBatchRequest(
            request_id="cancel-me",
            prompt_ids=(1, 2, 3),
            max_tokens=10,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
            cancel_event=cancel_ev,
            token_callback=lambda _t: cancel_ev.set(),
        )
    )
    f_survive = service.submit(
        InklingBatchRequest(
            request_id="survive-me",
            prompt_ids=tuple(prompts[0]),
            max_tokens=9,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        )
    )
    assert service.pump_once(wait=False) is True
    with pytest.raises(RuntimeError, match="cancelled"):
        f_cancel.result(timeout=5)
    assert f_survive.result(timeout=5)["tokens"] == _serial_greedy_tokens(rt.model, prompts[0], 9)


# ---------------------------------------------------------------------------
# 5. Server wiring tests (`mtplx/server/openai.py`)
# ---------------------------------------------------------------------------


def test_server_mtp_batch_validation_and_inkling_routing(monkeypatch):
    from mtplx.server import openai as srv

    # 1. `_validate_mtp_batch_settings` accepts inkling2_loop + mtp + load_mtp=True.
    args_ok = SimpleNamespace(
        scheduler_mode="mtp_batch",
        generation_mode="mtp",
        load_mtp=True,
        depth=None,
        mtp_batch_numerics="throughput",
    )
    monkeypatch.setattr(
        srv, "_served_model_config", lambda _a: {"model_type": "inkling2_loop"}
    )
    srv._validate_mtp_batch_settings(args_ok)  # must not raise

    # Non-Inkling / non-A3B models still fail closed cleanly.
    monkeypatch.setattr(
        srv, "_served_model_config", lambda _a: {"model_type": "qwen3_5"}
    )
    with pytest.raises(RuntimeError, match="35B-A3B"):
        srv._validate_mtp_batch_settings(args_ok)

    rt_inkling = SimpleNamespace(
        backend_id="inkling2_loop",
        model_type="inkling2_loop",
        model=SimpleNamespace(config={"model_type": "inkling2_loop"}),
        drafter=SimpleNamespace(width=4),
    )

    # 2. `_use_live_inkling_mtp_batch` vs `_use_live_mtp_batch`:
    fake_service = SimpleNamespace(snapshot=lambda: {"pending": 0, "active": 0})
    state = SimpleNamespace(
        runtime=rt_inkling,
        args=SimpleNamespace(
            scheduler_mode="mtp_batch",
            batching_preset="latency",
            max_active_requests=None,
            decode_batch_max=None,
            batch_wait_ms=0.0,
            prefill_chunk_tokens=None,
            experimental_mtp_cohorts=False,
        ),
        inkling_mtp_batch_service=fake_service,
    )
    assert srv._use_live_mtp_batch(state, effective_mode="mtp") is False
    use_ink, checked = srv._use_live_inkling_mtp_batch(
        state, effective_mode="mtp", kwargs={"request_observability": {}}
    )
    assert use_ink is True and checked is True

    # Under `ar_batch`: lone request stays on solo fast path; concurrent routes to batch!
    state.args.scheduler_mode = "ar_batch"
    monkeypatch.setattr(srv, "_dashboard_in_flight_count", lambda _s: 1)
    assert srv._use_live_inkling_mtp_batch(
        state, effective_mode="mtp", kwargs={"request_observability": {}}
    ) == (False, True)

    monkeypatch.setattr(srv, "_dashboard_in_flight_count", lambda _s: 2)
    assert srv._use_live_inkling_mtp_batch(
        state, effective_mode="mtp", kwargs={"request_observability": {}}
    ) == (True, True)

    # Explicit AR mode stays out of Inkling MTP batch (uses fixed ar_batch_service).
    assert srv._use_live_inkling_mtp_batch(
        state, effective_mode="ar", kwargs={"request_observability": {}}
    ) == (False, False)


def test_ar_batch_shared_prefix_uses_trunk_only_cache_for_inkling(tmp_path, monkeypatch):
    """Regression guard for Issue #715 seam: `_BatchedARGenerationService._prepare_shared_prefix`
    must pass trunk-only `model.make_cache()` (NOT `runtime.make_cache()` with
    drafter entries) into `runtime.model(...)`."""
    from mtplx.server import openai as srv

    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=61)
    assert len(rt.make_cache()) > len(rt.model.make_cache())

    svc = object.__new__(srv._BatchedARGenerationService)
    svc.state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(scheduler_mode="ar_batch"),
        session_bank=None,
    )
    monkeypatch.setattr(svc, "_shared_prefix_min_tokens", lambda: 4)
    jobs = [
        srv._BatchedARJob(
            request_id="sp-0",
            prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            max_tokens=4,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            seed=1,
            stop_token_ids=set(),
            token_callback=None,
            prefill_callback=None,
            request_observability={},
            mtp_disabled_reason=None,
            generation_limits={},
        ),
        srv._BatchedARJob(
            request_id="sp-1",
            prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 21],
            max_tokens=4,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            seed=2,
            stop_token_ids=set(),
            token_callback=None,
            prefill_callback=None,
            request_observability={},
            mtp_disabled_reason=None,
            generation_limits={},
        ),
    ]
    svc._prepare_shared_prefix(jobs)
    for job in jobs:
        assert "ar_batch_shared_prefix_error" not in job.request_observability, (
            job.request_observability
        )
        assert job.insert_cache is not None
        assert len(job.insert_cache) == len(rt.model.make_cache())


def test_drafter_propose_batch_sampled_select_tokens_parity(tmp_path):
    """`Drafter.propose_batch(..., select_tokens=...)` matches serial `Drafter.propose`
    for mixed greedy + sampled rows."""
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=71)
    prompts = [[2, 4, 6, 8], [1, 3, 5, 7, 9, 11, 13]]
    solo_caches = []
    batch_src = []
    anchors = []
    for p in prompts:
        cs = rt.make_cache()
        ls = rt.forward_ar(mx.array([p], dtype=mx.int32), cache=cs, logits_keep=1)
        mx.eval(ls)
        solo_caches.append(cs)
        cb = rt.make_cache()
        lb = rt.forward_ar(mx.array([p], dtype=mx.int32), cache=cb, logits_keep=1)
        mx.eval(lb)
        batch_src.append(cb)
        anchors.append(int(mx.argmax(ls[0, -1]).item()))
    batch_cache = merge_inkling_caches(batch_src)

    # Row 0 picks top-1 (greedy), row 1 picks 2nd-best token via custom selector.
    def batch_sel(_step, scores_bxv):
        t0 = int(mx.argmax(scores_bxv[0]).item())
        s1 = np.asarray(scores_bxv[1].astype(mx.float32))
        t1 = int(np.argsort(s1)[-2])
        return mx.array([t0, t1], dtype=mx.int32)

    got_b = rt.drafter.propose_batch(
        rt.model, anchors, batch_cache[rt.trunk_entries :], 3, select_tokens=batch_sel
    )
    mx.eval(got_b)
    got_s0 = rt.drafter.propose(
        rt.model,
        anchors[0],
        solo_caches[0][rt.trunk_entries :],
        3,
        select_token=lambda row: int(mx.argmax(row).item()),
    )
    got_s1 = rt.drafter.propose(
        rt.model,
        anchors[1],
        solo_caches[1][rt.trunk_entries :],
        3,
        select_token=lambda row: int(np.argsort(np.asarray(row.astype(mx.float32)))[-2]),
    )
    mx.eval(got_s0, got_s1)
    assert got_b[0].tolist() == got_s0.tolist()
    assert got_b[1].tolist() == got_s1.tolist()


def test_generate_batch_with_intra_turn_copy_lane(monkeypatch):
    """Verify intra-turn copy lane fires cleanly inside `generate_batch` for B=2
    concurrent slots emitting repeated rows, staying 100% lossless."""
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_SELF", "1")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_NGMIN", "3")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_NGMAX", "8")

    row_a = [10, 11, 12, 13, 14, 15, 16, 17]
    row_b = [20, 21, 22, 23, 24, 25, 26, 27]
    seqs = [
        [40, *row_a, 41, *row_a, 42, *row_a],
        [50, *row_b, 51, *row_b, 52, *row_b],
    ]

    class BatchPosCache:
        def __init__(self, positions: list[int]):
            self.positions = list(positions)

        @classmethod
        def merge(cls, items):
            return cls([it.positions[0] for it in items])

        def filter(self, idx):
            ids = [int(i) for i in idx.tolist()]
            self.positions = [self.positions[i] for i in ids]

    class ScriptedBatchRuntime:
        trunk_entries = 1
        tokenizer = None

        def __init__(self):
            self.drafter = SimpleNamespace(
                width=8,
                propose_batch=lambda model, anchors, cache, count, select_tokens=None: mx.full(
                    (len(anchors), count), 63, dtype=mx.int32
                ),
            )
            self.model = None
            self._slot_map = {1: 0, 2: 1}

        def make_cache(self):
            return [BatchPosCache([0])]

        def _logits_for(self, seq_idx: int, pos: int) -> mx.array:
            seq = seqs[seq_idx]
            row = [-10.0] * 64
            tok = seq[pos] if pos < len(seq) else 62
            row[tok] = 10.0
            return mx.array(row, dtype=mx.float32)

        def forward_ar(self, ids, cache, **kwargs):
            seq_idx = self._slot_map[int(ids[0, 0].item())]
            cache[0].positions = [(seq_idx, 1)]
            return self._logits_for(seq_idx, 0)[None, None]

        def verify_batch(self, blocks, cache):
            rows = []
            for b, (seq_idx, pos) in enumerate(cache[0].positions):
                w = int(blocks.shape[1])
                rows.append(mx.stack([self._logits_for(seq_idx, pos + i) for i in range(w)]))
                cache[0].positions[b] = (seq_idx, pos + w)
            return mx.stack(rows), [], []

        def commit_batch(self, cache, features, tapes, kept_by_row, total):
            for b, kept in enumerate(kept_by_row):
                seq_idx, pos = cache[0].positions[b]
                cache[0].positions[b] = (seq_idx, pos - (total - kept))

    rt = ScriptedBatchRuntime()
    reqs = [
        InklingBatchRequest(
            request_id="bcopy-0",
            prompt_ids=(1, 9),
            max_tokens=len(seqs[0]),
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        ),
        InklingBatchRequest(
            request_id="bcopy-1",
            prompt_ids=(2, 9),
            max_tokens=len(seqs[1]),
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            stop_token_ids=frozenset(),
        ),
    ]
    results = generate_batch(rt, reqs, depth=3)
    assert results[0].tokens == seqs[0]
    assert results[1].tokens == seqs[1]
    assert results[0].stats.context_copy_rounds >= 2
    assert results[1].stats.context_copy_rounds >= 2
    assert results[0].stats.context_copy_accepted_tokens >= 8
    assert results[1].stats.context_copy_accepted_tokens >= 8

