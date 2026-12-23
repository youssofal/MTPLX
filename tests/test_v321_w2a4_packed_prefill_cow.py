"""CPU-only verification for W2-A4 packed multi-request prefill, O(1) free-list
PagedBatchedQSACache, PLE file-cache headroom guards, and async off-owner SSD prefetch.

Runs strictly on ``mx.cpu`` without touching GPU locks, model weights on disk,
or fan daemons.
"""

from __future__ import annotations

import gc
import threading
import time
import types
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.batching.admission import qwen4_paged_pool_cap
from mtplx.batching.v3_scheduler import (
    MicrobatchPlan,
    PackedPrefillBatch,
    Qwen4ConcurrentBatchCoordinator,
    Qwen4SlotExecutionState,
    RequestPriority,
    RoundContext,
    V3CohortKey,
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    V3Slot,
)
from mtplx.engine.contracts import (
    ComputeMode,
    KvLayout,
    RngCounter,
    StopReason,
)
from mtplx.models.qwen4_exp import (
    BatchedQSACache,
    PackedPrefillSpan,
    PagedBatchedQSACache,
    PagedQSAPage,
    QSACache,
    TextArgs,
    TextModel,
)
from mtplx.server import openai as openai_mod
from mtplx.session_bank import (
    BANK_SCHEMA_VERSION,
    SessionBank,
    compute_ple_aware_bank_ceiling_bytes,
    compute_ple_file_cache_headroom_bytes,
)

GIB = 1024**3
MIB = 1024**2


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Helpers: tiny Qwen4 TextModel (GDN + PLE + QSA + SparseMoeBlock + HC)
# ---------------------------------------------------------------------------


def _build_mini_qwen4_text_model(
    *,
    dtype: mx.Dtype = mx.float32,
    quant_bits: int | None = None,
    seed: int = 17,
) -> TextModel:
    mx.random.seed(seed)
    args = TextArgs(
        model_type="qwen4_exp_text",
        hidden_size=128,
        num_hidden_layers=3,
        intermediate_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[1, 3],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        ngram_vocab_size_base=128,
        heads_per_ngram=2,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=4,
        tie_word_embeddings=False,
    )
    model = TextModel(args)
    if dtype != mx.float32:
        model.set_dtype(dtype)
    if quant_bits is not None:
        nn.quantize(
            model,
            group_size=64,
            bits=int(quant_bits),
            class_predicate=lambda _p, m: hasattr(m, "to_quantized")
            and not isinstance(m, nn.Embedding)
            and hasattr(m, "weight")
            and int(m.weight.shape[-1]) % 64 == 0,
        )
    mx.eval(model.parameters())
    return model


def _max_cache_diff(caches_a: list[Any], caches_b: list[Any]) -> float:
    assert len(caches_a) == len(caches_b)
    worst = 0.0
    for ca, cb in zip(caches_a, caches_b):
        assert type(ca) is type(cb)
        if hasattr(ca, "offset"):
            assert int(ca.offset) == int(cb.offset)
        if hasattr(ca, "pooled_len"):
            assert int(ca.pooled_len) == int(cb.pooled_len)
        sa = ca.state
        sb = cb.state
        assert len(sa) == len(sb)
        for xa, xb in zip(sa, sb):
            if xa is None or xb is None:
                assert xa is None and xb is None
                continue
            diff = float(mx.max(mx.abs(xa.astype(mx.float32) - xb.astype(mx.float32))).item())
            worst = max(worst, diff)
    return worst


def _make_dummy_slot(
    slot_id: int,
    prompt_ids: list[int],
    *,
    metadata: dict[str, Any] | None = None,
    max_tokens: int = 8,
) -> V3Slot:
    key = V3CohortKey(
        model_id="qwen4-test",
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
        verify_core="native_v3",
        execution_profile_digest="prof-test",
    )
    return V3Slot(
        slot_id=slot_id,
        generation=1,
        request_id=f"req-{slot_id}",
        prompt_ids=tuple(prompt_ids),
        max_tokens=max_tokens,
        verify_width=1,
        priority=RequestPriority.NORMAL,
        cohort_key=key,
        execution_profile_digest="prof-test",
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
        bank_schema_version=BANK_SCHEMA_VERSION,
        rng=RngCounter(seed=slot_id + 1),
        cancel_event=threading.Event(),
        submitted_s=0.0,
        metadata=dict(metadata or {}),
    )


def _make_dummy_ctx(slot: V3Slot) -> RoundContext:
    return RoundContext(
        slot_id=slot.slot_id,
        generation=slot.generation,
        request_id=slot.request_id,
        phase="prefill",
        prefill_len=slot.prompt_len,
        prefill_done=slot.prompt_tokens_done,
        request_width=max(1, slot.remaining_prefill_tokens),
    )


# ---------------------------------------------------------------------------
# 1. Packed Multi-Request Prefill Exactness (BF16, FP16, FP32; K=2, 4, 8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "quant_bits", "logit_tol", "cache_tol", "k_reqs"),
    [
        (mx.bfloat16, 8, 1e-5, 1e-5, 4),
        (mx.float16, 4, 2e-3, 2e-3, 4),
        (mx.float32, None, 1e-5, 1e-5, 2),
        (mx.bfloat16, 8, 1e-5, 1e-5, 8),
    ],
)
def test_packed_prefill_matches_serial_b1_exact_mixed_warm_and_cold(
    dtype: mx.Dtype,
    quant_bits: int | None,
    logit_tol: float,
    cache_tol: float,
    k_reqs: int,
) -> None:
    """Packed multi-request prefill matches serial B=1 logits & KV/GDN/PLE caches."""
    model = _build_mini_qwen4_text_model(dtype=dtype, quant_bits=quant_bits, seed=42)

    # Count MoE mlp invocations (via module wrapper so Python dunder __call__ is intercepted)
    # and track LM head sequence width.
    moe_calls = 0

    class _CountingWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def __call__(self, *a, **kw):
            nonlocal moe_calls
            moe_calls += 1
            return self.inner(*a, **kw)

    for layer in model.model.layers:
        layer.mlp = _CountingWrapper(layer.mlp)

    lm_head_shapes: list[tuple[int, ...]] = []
    orig_head = model._head_logits

    def _tracked_head(x):
        lm_head_shapes.append(tuple(int(d) for d in x.shape))
        return orig_head(x)

    model._head_logits = _tracked_head

    # Build K requests with varied lengths: half warm-restored prefixes + suffixes,
    # half cold prompts; alternate is_final_chunk=True/False to verify selective LM head.
    prefix_toks = [11, 22, 33, 44, 55, 66, 77, 88, 99, 101, 112, 123]
    suffixes: list[list[int]] = []
    is_final_flags: list[bool] = []
    packed_caches: list[list[Any]] = []
    serial_caches: list[list[Any]] = []

    for r in range(k_reqs):
        warm = (r % 2 == 0)
        suf_len = 5 + (r * 3) % 11
        suf = [int((17 + r * 29 + j * 7) % 240 + 1) for j in range(suf_len)]
        suffixes.append(suf)
        is_final_flags.append(r % 3 != 1)

        c_pack = model.make_cache()
        c_ser = model.make_cache()
        if warm:
            pref_len = 6 + (r % 3) * 2
            pref_arr = mx.array([prefix_toks[:pref_len]], dtype=mx.int32)
            _ = model(pref_arr, cache=c_pack)
            _ = model(pref_arr, cache=c_ser)
            mx.eval(*[leaf for c in c_pack + c_ser for leaf in c.state if leaf is not None])
        packed_caches.append(c_pack)
        serial_caches.append(c_ser)

    # Reset counters after warm-prefix setup.
    moe_calls = 0
    lm_head_shapes.clear()

    # Run serial B=1 reference.
    serial_logits: list[mx.array | None] = []
    for r in range(k_reqs):
        x_r = mx.array([suffixes[r]], dtype=mx.int32)
        out_r = model(x_r, cache=serial_caches[r])
        mx.eval(out_r, *[leaf for c in serial_caches[r] for leaf in c.state if leaf is not None])
        serial_logits.append(out_r[:, -1:, :] if is_final_flags[r] else None)
    serial_moe_calls = moe_calls
    assert serial_moe_calls == k_reqs * len(model.model.layers)

    # Run packed multi-request forward ONCE across all K requests.
    moe_calls = 0
    lm_head_shapes.clear()
    flat: list[int] = []
    spans: list[PackedPrefillSpan] = []
    cur = 0
    for r in range(k_reqs):
        flat.extend(suffixes[r])
        spans.append(
            PackedPrefillSpan(
                start=cur,
                end=cur + len(suffixes[r]),
                is_final_chunk=is_final_flags[r],
            )
        )
        cur += len(suffixes[r])

    packed_logits, packed_hidden = model.forward_packed_prefill(
        mx.array(flat, dtype=mx.int32),
        spans,
        packed_caches,
        return_hidden=True,
    )
    leaves: list[mx.array] = []
    for lg, hd, clist in zip(packed_logits, packed_hidden, packed_caches):
        if lg is not None:
            leaves.append(lg)
        leaves.append(hd)
        for c in clist:
            for leaf in c.state:
                if leaf is not None:
                    leaves.append(leaf)
    mx.eval(*leaves)

    # MoE layers ran STRICTLY ONCE per layer across all K requests (Kx weight-read reduction!).
    assert moe_calls == len(model.model.layers), (
        f"Expected {len(model.model.layers)} MoE calls (1x per layer), got {moe_calls}"
    )

    # LM head ran ONCE on ONLY the final-chunk spans (not intermediate chunks, not T_total!).
    n_final = sum(1 for f in is_final_flags if f)
    assert lm_head_shapes == [(1, n_final, model.args.hidden_size)]

    # Verify per-span logits & updated caches match serial B=1.
    worst_logit_diff = 0.0
    worst_cache_diff = 0.0
    for r in range(k_reqs):
        if not is_final_flags[r]:
            assert packed_logits[r] is None
        else:
            assert packed_logits[r] is not None
            assert serial_logits[r] is not None
            diff_lg = float(
                mx.max(
                    mx.abs(
                        packed_logits[r].astype(mx.float32)
                        - serial_logits[r].astype(mx.float32)
                    )
                ).item()
            )
            worst_logit_diff = max(worst_logit_diff, diff_lg)
            assert int(mx.argmax(packed_logits[r][0, -1]).item()) == int(
                mx.argmax(serial_logits[r][0, -1]).item()
            )
        diff_c = _max_cache_diff(packed_caches[r], serial_caches[r])
        worst_cache_diff = max(worst_cache_diff, diff_c)

    assert worst_logit_diff <= logit_tol, (
        f"Packed logit diff {worst_logit_diff:.3e} > {logit_tol:.3e} (dtype={dtype}, K={k_reqs})"
    )
    assert worst_cache_diff <= cache_tol, (
        f"Packed cache diff {worst_cache_diff:.3e} > {cache_tol:.3e} (dtype={dtype}, K={k_reqs})"
    )


def test_packed_prefill_multichunk_continuation_matches_full_serial() -> None:
    """Two-chunk packed prefill (non-final -> final) matches single-shot serial B=1."""
    model = _build_mini_qwen4_text_model(dtype=mx.bfloat16, quant_bits=8, seed=99)
    prompts = [
        [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46, 26, 43, 38],
        [27, 18, 28, 18, 28, 45, 90, 45, 23, 53, 60, 28],
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160],
    ]
    c_pack = [model.make_cache() for _ in prompts]
    c_ser = [model.make_cache() for _ in prompts]

    # Chunk 1: first half of each prompt, all non-final (LM head skipped completely!).
    flat1: list[int] = []
    spans1: list[PackedPrefillSpan] = []
    splits = [len(p) // 2 for p in prompts]
    cur = 0
    for p, sp in zip(prompts, splits):
        flat1.extend(p[:sp])
        spans1.append(PackedPrefillSpan(cur, cur + sp, is_final_chunk=False))
        cur += sp
    lg1 = model.forward_packed_prefill(mx.array(flat1, dtype=mx.int32), spans1, c_pack)
    assert all(x is None for x in lg1)
    mx.eval(*[leaf for cl in c_pack for c in cl for leaf in c.state if leaf is not None])

    # Chunk 2: second half of each prompt, all final.
    flat2: list[int] = []
    spans2: list[PackedPrefillSpan] = []
    cur = 0
    for p, sp in zip(prompts, splits):
        tail = p[sp:]
        flat2.extend(tail)
        spans2.append(PackedPrefillSpan(cur, cur + len(tail), is_final_chunk=True))
        cur += len(tail)
    lg2 = model.forward_packed_prefill(mx.array(flat2, dtype=mx.int32), spans2, c_pack)
    mx.eval(
        *[x for x in lg2 if x is not None],
        *[leaf for cl in c_pack for c in cl for leaf in c.state if leaf is not None],
    )

    for idx, p in enumerate(prompts):
        ref = model(mx.array([p], dtype=mx.int32), cache=c_ser[idx])[:, -1:, :]
        mx.eval(ref, *[leaf for c in c_ser[idx] for leaf in c.state if leaf is not None])
        diff_lg = float(mx.max(mx.abs(lg2[idx].astype(mx.float32) - ref.astype(mx.float32))).item())
        diff_c = _max_cache_diff(c_pack[idx], c_ser[idx])
        assert diff_lg <= 1e-5
        assert diff_c <= 1e-5


# ---------------------------------------------------------------------------
# 2. Scheduler Packed Prefill Batching, Chunk Budget & Multimodal Isolation
# ---------------------------------------------------------------------------


class _PackedSpyHooks:
    """Minimal V3SchedulerHooks recording packed vs single-slot prefill calls."""

    supports_packed_prefill = True

    def __init__(self) -> None:
        self.packed_calls: list[PackedPrefillBatch] = []
        self.single_calls: list[tuple[int, int]] = []
        self.decode_calls: int = 0

    def admit_slot(self, slot: V3Slot) -> None:
        pass

    def prefill_chunk(
        self, slot: V3Slot, *, token_budget: int, context: RoundContext
    ) -> V3PrefillStepResult:
        self.single_calls.append((int(slot.slot_id), int(token_budget)))
        rem = slot.remaining_prefill_tokens
        take = min(rem, int(token_budget))
        done = take >= rem
        return V3PrefillStepResult(
            tokens_consumed=take,
            done_prefill=done,
            first_token_emitted=done,
            finished=done,
            stop_reason=StopReason.EOS if done else None,
        )

    def prefill_packed_batch(
        self, batch: PackedPrefillBatch
    ) -> dict[int, V3PrefillStepResult]:
        self.packed_calls.append(batch)
        out: dict[int, V3PrefillStepResult] = {}
        rem_budget = int(batch.total_token_budget)
        for slot in batch.slots:
            take = min(slot.remaining_prefill_tokens, rem_budget)
            rem_budget -= take
            done = take >= slot.remaining_prefill_tokens
            out[int(slot.slot_id)] = V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=done,
                first_token_emitted=done,
                finished=done,
                stop_reason=StopReason.EOS if done else None,
            )
            if rem_budget <= 0:
                break
        return out

    def decode_microbatch(
        self, microbatch: MicrobatchPlan, *, contexts: tuple[RoundContext, ...]
    ) -> list[V3DecodeStepResult]:
        self.decode_calls += 1
        return [
            V3DecodeStepResult(
                tokens_emitted=1, finished=True, stop_reason=StopReason.EOS
            )
            for _ in microbatch.slots
        ]

    def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
        pass

    def release_slot(self, slot: V3Slot) -> None:
        pass


def test_scheduler_packs_text_prefills_and_isolates_multimodal_and_solo() -> None:
    """V3ContinuousScheduler packs K>=2 text slots with 512..2048 budget, keeps B=1 & images single-slot."""
    # Case 1: Solo B=1 text request NEVER enters packed prefill (zero B=1 impact).
    hooks_solo = _PackedSpyHooks()
    sched_solo = V3ContinuousScheduler(
        config=V3SchedulerConfig(
            max_lanes=16,
            prefill_chunk_tokens=128,
            enable_prefix_coalescing=False,
        ),
        hooks=hooks_solo,
    )
    sched_solo.submit(V3RequestSpec(request_id="solo-0", prompt_ids=list(range(1, 301)), max_tokens=8))
    for _ in range(16):
        if not sched_solo.step():
            break
    assert len(hooks_solo.packed_calls) == 0
    assert len(hooks_solo.single_calls) >= 1
    assert sched_solo.stats.packed_prefill_batches == 0

    # Case 2: K=4 text requests + 1 multimodal image request under realistic default
    # prefill_chunk_tokens=2048 and active_decode_prefill_chunk_tokens=128 -> text
    # requests pack with sane 512..2048 budget; multimodal stays strictly single-slot!
    hooks = _PackedSpyHooks()
    sched = V3ContinuousScheduler(
        config=V3SchedulerConfig(
            max_lanes=16,
            prefill_chunk_tokens=2048,
            active_decode_prefill_chunk_tokens=128,
            enable_prefix_coalescing=False,
        ),
        hooks=hooks,
    )
    for i in range(4):
        sched.submit(
            V3RequestSpec(
                request_id=f"text-{i}",
                prompt_ids=[1000 + i * 300 + j for j in range(256)],
                max_tokens=8,
            )
        )
    img_slot = sched.submit(
        V3RequestSpec(
            request_id="img-99",
            prompt_ids=[9000 + j for j in range(180)],
            max_tokens=8,
            has_image_history=True,
            metadata={"generation_kwargs": {"images": ["fake-image-payload"]}},
        )
    )

    for _ in range(32):
        if not sched.step():
            break

    img_sid = int(img_slot.slot_id)
    assert img_sid >= 0
    # Verify packed batch ran with >= 512..2048 budget and ZERO multimodal slots inside!
    assert len(hooks.packed_calls) >= 1
    first_batch = hooks.packed_calls[0]
    assert 512 <= first_batch.total_token_budget <= 2048
    for batch in hooks.packed_calls:
        batch_sids = {int(s.slot_id) for s in batch.slots}
        assert img_sid not in batch_sids, "Multimodal slot leaked into PackedPrefillBatch!"
        assert all(s.request_id != "img-99" for s in batch.slots)
    assert any(sid == img_sid for sid, _ in hooks.single_calls), (
        "Multimodal slot did not execute on single-slot prefill_chunk!"
    )
    assert sched.stats.packed_prefill_batches >= 1
    assert sched.stats.packed_prefill_slots >= 4
    assert sched.stats.packed_prefill_tokens >= 1024

    # Case 3: Active decoders running with active_decode_prefill_chunk_tokens=128 ->
    # K>=2 waiting text requests STILL pack into 512..2048 budget (not shattered to 128!).
    class _ActiveDecodeSpyHooks(_PackedSpyHooks):
        def decode_microbatch(
            self, microbatch: MicrobatchPlan, *, contexts: tuple[RoundContext, ...]
        ) -> list[V3DecodeStepResult]:
            self.decode_calls += 1
            return [
                V3DecodeStepResult(tokens_emitted=1, finished=False, stop_reason=None)
                for _ in microbatch.slots
            ]

    hooks_cont = _ActiveDecodeSpyHooks()
    sched_cont = V3ContinuousScheduler(
        config=V3SchedulerConfig(
            max_lanes=16,
            prefill_chunk_tokens=2048,
            active_decode_prefill_chunk_tokens=128,
            enable_prefix_coalescing=False,
        ),
        hooks=hooks_cont,
    )
    # Seed one active decoder slot already in DECODE_READY.
    dec_slot = sched_cont.submit(
        V3RequestSpec(request_id="dec-0", prompt_ids=[1, 2, 3, 4], max_tokens=16)
    )
    # Run its solo prefill chunk so it enters DECODE_READY (not finished).
    hooks_cont.prefill_chunk = lambda slot, *, token_budget, context: V3PrefillStepResult(
        tokens_consumed=slot.remaining_prefill_tokens,
        done_prefill=True,
        first_token_emitted=True,
        finished=False,
    )
    sched_cont.step()
    assert dec_slot.phase.name == "DECODE_READY"

    # Now submit 4 concurrent waiting text prompts (256 tokens each) while decoder is live.
    for i in range(4):
        sched_cont.submit(
            V3RequestSpec(
                request_id=f"turn2-{i}",
                prompt_ids=[2000 + i * 300 + j for j in range(256)],
                max_tokens=8,
            )
        )
    for _ in range(16):
        sched_cont.step()
        if hooks_cont.packed_calls:
            break
    assert len(hooks_cont.packed_calls) >= 1
    cont_batch = hooks_cont.packed_calls[0]
    assert cont_batch.has_live_decoders is True
    assert cont_batch.step_budget_s > 0.0
    assert cont_batch.min_chunk_tokens <= cont_batch.total_token_budget <= 2048
    assert callable(cont_batch.estimate_compute_s)
    assert cont_batch.estimate_compute_s(cont_batch.total_token_budget, 0) <= cont_batch.step_budget_s + 1e-6


def test_coordinator_routes_packed_prefill_and_preserves_contexts() -> None:
    """Qwen4ConcurrentBatchCoordinator forwards PackedPrefillBatch with slot states & contexts."""
    seen: list[tuple[tuple[int, ...], int]] = []

    def _packed_fn(entries, batch):
        seen.append((tuple(int(sl.slot_id) for _st, sl, _ctx in entries), batch.total_token_budget))
        return {
            int(sl.slot_id): V3PrefillStepResult(
                tokens_consumed=min(sl.remaining_prefill_tokens, 64),
                done_prefill=True,
                first_token_emitted=True,
                finished=True,
                stop_reason=StopReason.EOS,
            )
            for _st, sl, _ctx in entries
        }

    coord = Qwen4ConcurrentBatchCoordinator(
        alloc_slot_state_fn=lambda s: Qwen4SlotExecutionState(
            slot_id=s.slot_id, request_id=s.request_id, prompt_len=s.prompt_len
        ),
        free_slot_state_fn=lambda _st, _s: None,
        prefill_fn=lambda _st, _s, _b, _c: pytest.fail("Should have used prefill_packed_fn"),
        batched_decode_fn=lambda _entries, _mb, _ctxs: [],
        prefill_packed_fn=_packed_fn,
    )
    assert coord.supports_packed_prefill is True
    s0 = _make_dummy_slot(10, list(range(1, 65)))
    s1 = _make_dummy_slot(11, list(range(1, 65)))
    batch = PackedPrefillBatch(
        slots=(s0, s1),
        contexts=(_make_dummy_ctx(s0), _make_dummy_ctx(s1)),
        total_token_budget=1024,
        has_live_decoders=False,
    )
    res = coord.prefill_packed_batch(batch)
    assert set(res.keys()) == {10, 11}
    assert seen == [((10, 11), 1024)]


# ---------------------------------------------------------------------------
# 3. O(1) Free-List PagedBatchedQSACache with Stable Bucketed pool_cap & COW
# ---------------------------------------------------------------------------


def _make_shared_cow_pages(
    n_pages: int,
    *,
    checkpoint_id: int = 7,
    page_size: int = 256,
    ratio: int = 4,
    h_kv: int = 2,
    head_dim: int = 8,
    d_idx: int = 4,
) -> tuple[PagedQSAPage, ...]:
    bpp = page_size // ratio
    pages: list[PagedQSAPage] = []
    for p in range(n_pages):
        base = float(checkpoint_id * 100 + p + 1)
        pages.append(
            PagedQSAPage(
                key=(checkpoint_id, p),
                page_size=page_size,
                valid_tokens=page_size,
                keys=mx.full((h_kv, page_size, head_dim), base, dtype=mx.float32),
                values=mx.full((h_kv, page_size, head_dim), base + 0.25, dtype=mx.float32),
                raw_keys=mx.full((page_size, d_idx), base + 0.5, dtype=mx.float32),
                pooled=mx.full((bpp, d_idx), base + 0.75, dtype=mx.float32),
            )
        )
    return tuple(pages)


def _make_qsa_cache_with_cow_prefix(
    shared_pages: tuple[PagedQSAPage, ...],
    tail_tokens: int,
    *,
    fill_val: float,
    ratio: int = 4,
) -> QSACache:
    pg = shared_pages[0].page_size
    bpp = pg // ratio
    h_kv, _, head_dim = shared_pages[0].keys.shape
    d_idx = shared_pages[0].raw_keys.shape[1]
    k_parts = [p.keys for p in shared_pages]
    v_parts = [p.values for p in shared_pages]
    r_parts = [p.raw_keys for p in shared_pages]
    p_parts = [p.pooled for p in shared_pages]
    if tail_tokens > 0:
        k_parts.append(mx.full((h_kv, tail_tokens, head_dim), fill_val, dtype=mx.float32))
        v_parts.append(mx.full((h_kv, tail_tokens, head_dim), fill_val + 0.1, dtype=mx.float32))
        r_parts.append(mx.full((tail_tokens, d_idx), fill_val + 0.2, dtype=mx.float32))
        tail_blks = tail_tokens // ratio
        if tail_blks > 0:
            p_parts.append(mx.full((tail_blks, d_idx), fill_val + 0.3, dtype=mx.float32))
    c = QSACache(compress_ratio=ratio)
    c.state = (
        mx.concatenate(k_parts, axis=1)[None],
        mx.concatenate(v_parts, axis=1)[None],
        mx.concatenate(r_parts, axis=0)[None],
        mx.concatenate(p_parts, axis=0)[None],
    )
    c.pooled_len = len(shared_pages) * bpp + (tail_tokens // ratio)
    c._cow_prefix_pages = shared_pages
    return c


def test_paged_qsa_o1_free_list_drop_rejoin_cow_stability_and_zero_weakref_leak() -> None:
    """O(1) drop_slots & rejoin keep backing buffers & pool_cap stable, reuse private pages, zero COW clobber."""
    shared_pages = _make_shared_cow_pages(2, checkpoint_id=101, page_size=256, ratio=4)
    # Snapshot immutable shared tensors to verify zero COW clobbering across lifecycle.
    orig_k0 = mx.array(shared_pages[0].keys)
    orig_k1 = mx.array(shared_pages[1].keys)
    mx.eval(orig_k0, orig_k1)
    shared_weakrefs = [weakref.ref(p) for p in shared_pages]

    # Build 20 slots sharing 2 COW prefix pages + 2 private tail pages each (42 total pages > 32
    # -> directly lands in 64-page native bucket with ZERO exact->bucket double-copy!).
    initial_singles = [
        _make_qsa_cache_with_cow_prefix(shared_pages, tail_tokens=300, fill_val=float(10 + b))
        for b in range(20)
    ]
    paged = PagedBatchedQSACache.from_single_caches(initial_singles, page_size=256)
    contig = BatchedQSACache.from_single_caches(initial_singles)

    # Compatibility attributes required by qwen4_mtp_graph.py.
    assert paged.pool_cap == 64
    assert paged._pool_cap == 64
    assert paged.slot_offsets == [812] * 20
    assert paged.slot_num_pages == [4] * 20
    assert tuple(paged.page_table.shape)[0] == 20

    # Calling ensure_tail_pages_writable(bucket_pool=True) causes ZERO reallocation!
    k_buf_before = paged.k_pages
    v_buf_before = paged.v_pages
    raw_buf_before = paged.raw_pages
    pool_buf_before = paged.pooled_pages
    _ = paged.ensure_tail_pages_writable(1, bucket_pool=True, pad_batch=24)
    assert paged.pool_cap == 64
    assert paged.k_pages is k_buf_before
    assert paged.v_pages is v_buf_before
    assert paged.raw_pages is raw_buf_before
    assert paged.pooled_pages is pool_buf_before

    # Decode 1 token into both paged and contiguous caches.
    new_k = mx.arange(20 * 2 * 1 * 8, dtype=mx.float32).reshape(20, 2, 1, 8) * 0.01
    new_v = new_k + 1.0
    new_raw = mx.arange(20 * 1 * 4, dtype=mx.float32).reshape(20, 1, 4) * 0.02
    paged.write_raw_batched(new_raw)
    contig.write_raw_batched(new_raw)
    paged.update_kv_batched(new_k, new_v)
    contig.update_kv_batched(new_k, new_v)
    mx.eval(paged.k_pages, paged.v_pages, paged.raw_pages)

    # Drop 8 slots in O(1): ZERO buffer copy, stable pool_cap=64, 16 private pages returned to _free_pages!
    k_id_pre_drop = id(paged.k_pages)
    v_id_pre_drop = id(paged.v_pages)
    raw_id_pre_drop = id(paged.raw_pages)
    pool_id_pre_drop = id(paged.pooled_pages)
    keep = list(range(12))
    dropped = paged.drop_slots(keep)
    contig_dropped = contig.drop_slots(keep)

    assert id(dropped.k_pages) == k_id_pre_drop
    assert id(dropped.v_pages) == v_id_pre_drop
    assert id(dropped.raw_pages) == raw_id_pre_drop
    assert id(dropped.pooled_pages) == pool_id_pre_drop
    assert dropped.pool_cap == 64
    assert len(dropped._free_pages) == 16  # 8 dropped slots * 2 private pages each
    assert dropped.shared_page_count == 2  # shared COW pages kept alive with refcount=12
    assert dropped.total_live_pages == 2 + 12 * 2

    # Rejoin 6 new slots (needing 12 private pages <= 16 free pages): reuses _free_pages with ZERO growth!
    rejoin_singles = [
        _make_qsa_cache_with_cow_prefix(shared_pages, tail_tokens=300, fill_val=float(50 + b))
        for b in range(6)
    ]
    pool_used_before_rejoin = dropped._pool_used
    rejoined = dropped.append_single_caches(rejoin_singles)
    contig_rejoined = contig_dropped.append_single_caches(rejoin_singles)

    assert rejoined.pool_cap == 64
    assert rejoined._pool_used == pool_used_before_rejoin  # 100% satisfied from _free_pages!
    assert len(rejoined._free_pages) == 4  # 16 - 12 = 4 remaining free pages!
    assert rejoined.batch_size == 18

    # Decode another token on rejoined cohort and verify bit-exact parity vs contiguous BatchedQSACache!
    k2 = mx.arange(18 * 2 * 1 * 8, dtype=mx.float32).reshape(18, 2, 1, 8) * 0.03
    v2 = k2 + 2.0
    r2 = mx.arange(18 * 1 * 4, dtype=mx.float32).reshape(18, 1, 4) * 0.04
    rejoined.write_raw_batched(r2)
    contig_rejoined.write_raw_batched(r2)
    rejoined.update_kv_batched(k2, v2)
    contig_rejoined.update_kv_batched(k2, v2)
    mx.eval(rejoined.k_pages, rejoined.v_pages, rejoined.raw_pages)

    for b in range(18):
        ps = rejoined.extract_slot(b)
        cs = contig_rejoined.extract_slot(b)
        assert int(ps.offset) == int(cs.offset)
        dk = float(mx.max(mx.abs(ps.kv.keys - cs.kv.keys)).item())
        dv = float(mx.max(mx.abs(ps.kv.values - cs.kv.values)).item())
        dr = float(mx.max(mx.abs(ps.raw_keys - cs.raw_keys)).item())
        assert dk == 0.0 and dv == 0.0 and dr == 0.0

    # Verify shared COW prefix pages were NEVER mutated / clobbered!
    assert float(mx.max(mx.abs(shared_pages[0].keys - orig_k0)).item()) == 0.0
    assert float(mx.max(mx.abs(shared_pages[1].keys - orig_k1)).item()) == 0.0

    # Explicit pressure compaction shrinks cleanly to bounded 64-page bucket.
    compacted = rejoined.compact()
    assert compacted.pool_cap == qwen4_paged_pool_cap(compacted.total_live_pages) == 64
    assert len(compacted._free_pages) == 0

    # Drop all references to shared pages and verify ZERO leaked weakrefs!
    del ps, cs, initial_singles, rejoin_singles, paged, dropped, rejoined, compacted
    del contig, contig_dropped, contig_rejoined, shared_pages
    gc.collect()
    assert all(w() is None for w in shared_weakrefs), "Leaked weakref to PagedQSAPage!"


# ---------------------------------------------------------------------------
# 4. PLE File-Cache Headroom Cap, COW Materialization Guard & Async SSD Prefetch
# ---------------------------------------------------------------------------


def test_ple_file_cache_headroom_caps_session_bank_under_low_available_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """>= 14 GiB OS file-cache reserve for 11.9 GiB streamed PLE caps SessionBank dynamically."""
    reserve_128g = compute_ple_file_cache_headroom_bytes(
        int(11.9 * GIB), total_ram_bytes=128 * GIB
    )
    assert reserve_128g >= 14 * GIB

    # Small Mac safety clamp: never exceed RAM / 4 on a 32 GiB Mac.
    reserve_32g = compute_ple_file_cache_headroom_bytes(
        int(11.9 * GIB), total_ram_bytes=32 * GIB
    )
    assert reserve_32g <= 8 * GIB

    # Zero streamed PLE -> zero reserve.
    assert compute_ple_file_cache_headroom_bytes(0, total_ram_bytes=128 * GIB) == 0

    # Direct ceiling calculation: when available_bytes drops to 16 GiB while bank holds 10 GiB
    # and PLE reserve is 14 GiB, ceiling trims down by the shortfall (2 GiB slack -> 16 - 16 = 0 delta).
    cap_plenty = compute_ple_aware_bank_ceiling_bytes(
        20 * GIB,
        bank_total_bytes=8 * GIB,
        ple_headroom_bytes=14 * GIB,
        available_bytes=40 * GIB,
        total_ram_bytes=128 * GIB,
        model_weights_bytes=35 * GIB,
    )
    assert cap_plenty == 20 * GIB

    cap_tight = compute_ple_aware_bank_ceiling_bytes(
        20 * GIB,
        bank_total_bytes=10 * GIB,
        ple_headroom_bytes=14 * GIB,
        available_bytes=12 * GIB,  # 4 GiB below (14 + 2) GiB floor!
        total_ram_bytes=128 * GIB,
        model_weights_bytes=35 * GIB,
    )
    assert cap_tight == 6 * GIB  # 10 GiB - 4 GiB shortfall = 6 GiB!

    # Wire through _apply_ple_file_cache_headroom_to_bank onto a real SessionBank.
    bank = SessionBank(max_bytes=20 * GIB, max_entries=64)
    active_slots: dict[str, object] = {}
    state = types.SimpleNamespace(
        v3_scheduler=types.SimpleNamespace(
            scheduler=types.SimpleNamespace(_active=active_slots, hooks=None)
        )
    )
    fake_avail = {"bytes": 12 * GIB}
    monkeypatch.setattr(
        openai_mod,
        "_read_system_memory",
        lambda: types.SimpleNamespace(available_bytes=fake_avail["bytes"]),
    )
    applied = openai_mod._apply_ple_file_cache_headroom_to_bank(
        state,
        bank,
        streamed_ple_bytes=int(11.9 * GIB),
        total_ram_bytes=128 * GIB,
        model_weights_bytes=35 * GIB,
    )
    assert applied >= 14 * GIB
    assert state.ple_file_cache_headroom_bytes == applied
    assert bank.file_cache_headroom_bytes == applied
    assert bank.to_dict()["file_cache_headroom_bytes"] == applied

    # Solo / low concurrency (< 8 active slots) preserves base ceiling with zero solo eviction.
    monkeypatch.setattr(SessionBank, "total_nbytes", property(lambda _self: 10 * GIB))
    assert bank.effective_max_bytes() == 20 * GIB

    # Under high concurrency (>= 8 active slots), bank holding 10 GiB trims ceiling to <= 6 GiB!
    for idx in range(8):
        active_slots[f"req-{idx}"] = object()
    assert bank.effective_max_bytes() <= 6 * GIB

    # When OS available RAM recovers to 45 GiB, effective_max_bytes restores cleanly.
    fake_avail["bytes"] = 45 * GIB
    assert bank.effective_max_bytes() == 20 * GIB

    # Verify Flash-Next solo / 2-session workload (29.8 GiB streamed table) keeps base 9.9 GiB ceiling.
    from tests.test_v32_n6_bank_leak_pins_ssd import _ToyRuntime, _make_hybrid_cache

    monkeypatch.undo()
    for avail_gib in (24, 32, 36, 48):
        fn_bank = SessionBank(max_bytes=int(17.8 * GIB), per_session_max_bytes=int(8.9 * GIB))
        fn_bank.dynamic_ceiling_fn = lambda: int(9.9 * GIB)
        fn_rt = _ToyRuntime(mtp_enabled=False)
        monkeypatch.setattr(
            openai_mod,
            "_read_system_memory",
            lambda _a=avail_gib: types.SimpleNamespace(available_bytes=int(_a * GIB)),
        )
        openai_mod._apply_ple_file_cache_headroom_to_bank(
            types.SimpleNamespace(),
            fn_bank,
            streamed_ple_bytes=int(29.8 * GIB),
            total_ram_bytes=128 * GIB,
            model_weights_bytes=int(69.2 * GIB),
        )
        for idx in (1, 2):
            assert (
                fn_bank.put(
                    runtime=fn_rt,
                    token_ids=[idx] * 512,
                    cache=_make_hybrid_cache(512, rec_tag=1),
                    logits=mx.ones((1, 12)),
                    hidden=None,
                    session_id=f"s{idx}",
                    nbytes_override=2 * GIB,
                )
                is not None
            )
        hit = fn_bank.restore(
            fn_rt, [1] * 513, mode="clone", session_id="s1", require_mtp_history=False
        )
        assert len(fn_bank._entries) == 2 and hit is not None
        assert fn_bank.effective_max_bytes() == int(9.9 * GIB)


def test_cow_materialization_guard_sheds_idle_and_skips_under_ple_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_should_materialize_parked_cow_for_bank prevents ~300 MiB COW expansion from starving PLE."""
    shared_pages = _make_shared_cow_pages(4, checkpoint_id=55, page_size=256, ratio=4)

    class _FakeParkedEntry:
        _cow_parked_tail_only = True
        nbytes = 4 * MIB

        def __init__(self, est: int) -> None:
            self._est = est

        def estimated_materialized_nbytes(self) -> int:
            return self._est

    # Verify real QSACache.estimated_materialized_nbytes() accounts for shared COW prefix pages.
    qsa = _make_qsa_cache_with_cow_prefix(shared_pages, tail_tokens=64, fill_val=1.0)
    full_bytes = qsa.nbytes
    qsa._cow_parked_tail_only = True
    qsa.kv.keys = qsa.kv.keys[:, :, -64:, :]
    qsa.kv.values = qsa.kv.values[:, :, -64:, :]
    qsa.raw_keys = qsa.raw_keys[:, -64:, :]
    qsa.pooled = qsa.pooled[:, -16:, :]
    assert qsa.nbytes < full_bytes
    assert qsa.estimated_materialized_nbytes() >= full_bytes

    # Build a lightweight driver instance without touching a real GPU model.
    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv.state = types.SimpleNamespace(ple_file_cache_headroom_bytes=14 * GIB)
    drv._live_slots = {i: None for i in range(16)}  # B=16 high concurrency!
    drv._active_slot_ids = tuple(range(16))

    shrink_calls: list[tuple[int, str]] = []

    class _FakeBank:
        max_bytes = 20 * GIB
        file_cache_headroom_bytes = 14 * GIB

        def __init__(self, total: int, eff_cap: int, shrink_reclaims: int) -> None:
            self.total_nbytes = total
            self._eff_cap = eff_cap
            self._shrink_reclaims = shrink_reclaims

        def effective_max_bytes(self) -> int:
            return self._eff_cap

        def shrink_to_bytes(self, target: int, *, reason: str = "", **_kw: Any) -> None:
            shrink_calls.append((int(target), str(reason)))
            self.total_nbytes = max(0, self.total_nbytes - self._shrink_reclaims)

    slot_cache = [_FakeParkedEntry(300 * MIB)]

    # Case A: Available OS memory is critically tight (15 GiB < 14 GiB PLE + 300 MiB + 2 GiB)
    # and bank has nothing reclaimable -> guard MUST return False (skip materialization!).
    monkeypatch.setattr(
        openai_mod,
        "_read_system_memory",
        lambda: types.SimpleNamespace(available_bytes=15 * GIB),
    )
    bank_tight = _FakeBank(total=8 * GIB, eff_cap=10 * GIB, shrink_reclaims=0)
    assert drv._should_materialize_parked_cow_for_bank(slot_cache, bank_tight) is False
    assert any(reason == "high_b_cow_headroom" for _, reason in shrink_calls)

    # Case B: Bank exceeds effective cap, idle entries reclaim 1 GiB, OS available RAM is healthy -> True!
    shrink_calls.clear()
    monkeypatch.setattr(
        openai_mod,
        "_read_system_memory",
        lambda: types.SimpleNamespace(available_bytes=40 * GIB),
    )
    bank_reclaimable = _FakeBank(total=10 * GIB, eff_cap=10 * GIB, shrink_reclaims=1 * GIB)
    assert drv._should_materialize_parked_cow_for_bank(slot_cache, bank_reclaimable) is True
    assert shrink_calls == [(10 * GIB - 300 * MIB, "high_b_cow_headroom")]

    # Case C: Non-parked entry always passes cleanly without triggering headroom skip.
    assert drv._should_materialize_parked_cow_for_bank([types.SimpleNamespace(nbytes=1024)], bank_tight) is True


def test_async_off_owner_ssd_prefetch_nonblocking_hit_backpressure_and_cancel_zero_leak() -> None:
    """Off-owner SSD prefetch decodes on worker thread without blocking owner, hits cleanly, cancels with 0 leaks."""
    owner_tid = threading.get_ident()
    worker_tids: list[int] = []
    decode_gate = threading.Event()
    decode_started = threading.Event()

    class _PayloadSentinel:
        """Weakref-trackable dummy cache payload."""

        def __init__(self, label: str) -> None:
            self.label = label

    created_payloads: list[weakref.ref] = []

    class _FakeColdTier:
        restorable = True

        def __init__(self, *, wait_on_gate: bool) -> None:
            self.wait_on_gate = wait_on_gate
            self.lookup_calls = 0

        def lookup_exact(self, key: Any, **_kw: Any) -> Any:
            self.lookup_calls += 1
            worker_tids.append(threading.get_ident())
            decode_started.set()
            if self.wait_on_gate:
                decode_gate.wait(timeout=2.0)
            payload = _PayloadSentinel(f"cold-{self.lookup_calls}")
            created_payloads.append(weakref.ref(payload))
            return types.SimpleNamespace(
                entry_id="cold-entry-1",
                cache=[payload],
                mtp_cache=None,
                last_logits=mx.zeros((1, 1, 8), dtype=mx.float32),
                last_hidden=None,
                prompt_len=1024,
                token_ids=tuple(range(1, 1025)),
                nbytes=4096,
                kv_layout="token_major",
            )

    class _FakeBank:
        prefix_block_size = 256
        kv_layout = "token_major"

        def __init__(self, cold_tier: _FakeColdTier) -> None:
            self.cold_tier = cold_tier
            self.installed_prefetched: list[Any] = []

        def plan_restore(self, keys: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "ram_reuse_tokens": 0,
                "ssd_full": {"restore_point": len(keys), "entry_id": "cold-entry-1"},
                "ssd_partial": None,
            }

        def prepare_cold_exact_prefetch(self, _runtime: Any, keys: Any, **_kw: Any):
            ct = self.cold_tier
            return lambda: ct.lookup_exact(keys)

        def restore_cold_exact(
            self, _runtime: Any, keys: Any, *, prefetched_record: Any = None, **_kw: Any
        ) -> Any:
            assert prefetched_record is not None, "Expected prefetched_record from async worker!"
            self.installed_prefetched.append(prefetched_record)
            return prefetched_record

    cold = _FakeColdTier(wait_on_gate=True)
    bank = _FakeBank(cold)

    # Construct minimal _Qwen4BatchedExecutionDriver without a real GPU model.
    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv.state = types.SimpleNamespace(
        runtime=types.SimpleNamespace(model_path="/fake/model", mtp_enabled=False),
        session_bank=bank,
    )
    drv.model = types.SimpleNamespace(
        make_cache=lambda: [],
        make_mtp_cache=lambda: None,
    )
    drv.lm = types.SimpleNamespace()
    drv._lock = threading.RLock()
    drv._prefetch_lock = threading.Lock()
    drv._ssd_prefetch_inflight = {}
    drv._ssd_prefetch_executor = None
    drv._ssd_prefetch_max_inflight = 2
    drv.ssd_prefetch_started = 0
    drv.ssd_prefetch_hits = 0
    drv.ssd_prefetch_cancelled = 0
    drv.ssd_prefetch_yields = 0
    drv._resolve_session_bank = lambda _slot: bank
    drv._v3_slot_prompt_bank_keys = lambda slot: tuple(int(t) for t in slot.prompt_ids)
    drv._session_bank_identity = lambda _slot: {}
    drv._v3_near_prefix_restore_allowed = lambda: False

    try:
        # 1. Start off-owner prefetch for slot 1 -> returns immediately (< 50 ms) on owner thread.
        s1 = _make_dummy_slot(1, list(range(1, 1025)))
        t0 = time.perf_counter()
        started = drv.maybe_prefetch_ssd(s1)
        dt_start = time.perf_counter() - t0
        assert started is True
        assert dt_start < 0.05
        assert s1.metadata.get("_ssd_prefetch_pending") is True
        assert drv.ssd_prefetch_started == 1
        assert decode_started.wait(timeout=1.0), "Worker thread did not start!"
        assert worker_tids[0] != owner_tid, "SSD decode ran on owner thread instead of worker!"

        # 2. Backpressure test: fill inflight=2 with slot 2, verify slot 3 is NOT poisoned
        # with _ssd_prefetch_checked when rejected by max_inflight!
        s2 = _make_dummy_slot(2, list(range(1, 1025)))
        s3 = _make_dummy_slot(3, list(range(1, 1025)))
        assert drv.maybe_prefetch_ssd(s2) is True
        assert drv.maybe_prefetch_ssd(s3) is False
        assert not s3.metadata.get("_ssd_prefetch_checked"), (
            "Slot gated by max_inflight must NOT be permanently marked _ssd_prefetch_checked!"
        )

        # 3. Release gate, wait for s1 ticket completion, verify instant consumption.
        decode_gate.set()
        ticket1 = drv._ssd_prefetch_inflight[1]
        assert ticket1.done.wait(timeout=1.0)
        assert s1.metadata.get("_ssd_prefetch_pending") is None
        assert ticket1.result is not None

        # Pop & consume like _restore_v3_best_prefix does.
        with drv._prefetch_lock:
            consumed_t1 = drv._ssd_prefetch_inflight.pop(1)
        rec = bank.restore_cold_exact(
            drv.state.runtime,
            tuple(s1.prompt_ids),
            prefetched_record=consumed_t1.result,
        )
        assert rec is consumed_t1.result
        consumed_t1.clear()
        del rec, consumed_t1, ticket1
        bank.installed_prefetched.clear()

        # 4. Now slot 3 retries maybe_prefetch_ssd and succeeds since slot 1 freed inflight capacity!
        assert drv.maybe_prefetch_ssd(s3) is True
        ticket3 = drv._ssd_prefetch_inflight[3]
        assert ticket3.done.wait(timeout=1.0)

        # 5. Cancel slots 2 and 3 (which hold prefetched payloads) and verify ZERO leaked weakrefs!
        assert drv._cancel_ssd_prefetch(2) is True
        assert drv._cancel_ssd_prefetch(3) is True
        assert drv.ssd_prefetch_cancelled == 2
        assert len(drv._ssd_prefetch_inflight) == 0
        del ticket3
    finally:
        drv.close_ssd_prefetch()

    gc.collect()
    alive = [w() for w in created_payloads if w() is not None]
    assert alive == [], f"Leaked weakrefs after SSD prefetch cancel/consume: {alive}"


def test_real_session_bank_restore_v3_best_prefix_async_ssd_yields_then_hits() -> None:
    """Real SessionBank.prepare_cold_exact_prefetch + _restore_v3_best_prefix(allow_async_ssd=True) yields while reading then hits."""
    owner_tid = threading.get_ident()
    worker_tids: list[int] = []
    decode_started = threading.Event()
    decode_gate = threading.Event()
    prompt_toks = tuple(range(1, 1025))

    class _MockColdRecord:
        def __init__(self) -> None:
            self.entry_id = "cold-real-1"
            self.token_ids = prompt_toks
            self.prompt_len = len(prompt_toks)
            self.prefix_len = len(prompt_toks)
            self.cache = [types.SimpleNamespace(offset=len(prompt_toks), state=(mx.zeros((1, 1)),))]
            self.mtp_cache = None
            self.last_logits = mx.zeros((1, 1, 8), dtype=mx.float32)
            self.last_hidden = None
            self.nbytes = 4096
            self.kv_layout = "token_major"
            self.hidden_variant = None
            self.template_hash = None
            self.mtp_history_policy = None
            self.draft_head_identity = None
            self.policy_fingerprint = None
            self.vision = None
            self.gdn_boundaries = ()
            self.cache_meta = {}
            self.entry = self

    class _RealColdTierStub:
        restorable = True
        enabled = True
        prefix_block_size = 256

        def __init__(self) -> None:
            self.lookup_calls = 0

        def plan_restore(self, keys: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "ssd_full": {"restore_point": len(keys), "entry_id": "cold-real-1"},
                "ssd_partial": None,
            }

        def lookup(self, keys: Any, **_kw: Any) -> Any:
            self.lookup_calls += 1
            worker_tids.append(threading.get_ident())
            decode_started.set()
            decode_gate.wait(timeout=2.0)
            return _MockColdRecord()

        def lookup_exact(self, keys: Any, **_kw: Any) -> Any:
            return self.lookup(keys, **_kw)

        def lookup_prefix(self, keys: Any, **_kw: Any) -> Any:
            return self.lookup_exact(keys)

        def peek_exact(self, keys: Any, **_kw: Any) -> dict[str, Any]:
            return {"restore_point": len(keys), "entry_id": "cold-real-1"}

    cold_stub = _RealColdTierStub()
    bank = SessionBank(max_bytes=64 * MIB, max_entries=8, cold_tier=cold_stub)
    bank.plan_restore = lambda keys, **_kw: {
        "ram_reuse_tokens": 0,
        "ram_mode": "none",
        "ssd_full": {"restore_point": len(keys), "entry_id": "cold-real-1"},
        "ssd_partial": None,
    }
    bank._restore_cold = lambda runtime, keys, **_kw: (
        types.SimpleNamespace(
            entry=_kw["prefetched_record"],
            cache=_kw["prefetched_record"].cache,
            mtp_cache=None,
            last_logits=_kw["prefetched_record"].last_logits,
            logits=_kw["prefetched_record"].last_logits,
            last_hidden=None,
            matched_tokens=len(keys),
            prefix_len=len(keys),
            ssd_cache_hit=True,
            ssd_cached_tokens=len(keys),
            exact=True,
        )
        if _kw.get("prefetched_record") is not None
        else None
    )

    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv.state = types.SimpleNamespace(
        runtime=types.SimpleNamespace(model_path="/fake/model", mtp_enabled=False),
        session_bank=bank,
    )
    drv.model = types.SimpleNamespace(
        make_cache=lambda: [],
        make_mtp_cache=lambda: None,
    )
    drv.lm = types.SimpleNamespace()
    drv._lock = threading.RLock()
    drv._prefetch_lock = threading.Lock()
    drv._ssd_prefetch_inflight = {}
    drv._ssd_prefetch_executor = None
    drv._ssd_prefetch_max_inflight = 4
    drv.ssd_prefetch_started = 0
    drv.ssd_prefetch_hits = 0
    drv.ssd_prefetch_cancelled = 0
    drv.ssd_prefetch_yields = 0
    drv._v3_near_prefix_restore_allowed = lambda: False
    drv._v3_boundary_inside_image = lambda _k, _i: False
    drv._cache_offset = lambda cache: int(cache[0].offset) if cache else 0

    slot = _make_dummy_slot(77, list(prompt_toks))
    slot_state = Qwen4SlotExecutionState(
        slot_id=77, request_id=slot.request_id, prompt_len=slot.prompt_len
    )
    try:
        # 1. First owner-thread call starts async prefetch via real SessionBank.prepare_cold_exact_prefetch
        #    and returns _SSD_PREFETCH_PENDING immediately without blocking!
        t0 = time.perf_counter()
        res1, installed1 = drv._restore_v3_best_prefix(
            slot=slot,
            slot_state=slot_state,
            runtime=drv.state.runtime,
            keys=prompt_toks,
            bank=bank,
            slot_has_mtp=False,
            identity={},
            allow_async_ssd=True,
        )
        dt1 = time.perf_counter() - t0
        assert res1 is drv._SSD_PREFETCH_PENDING
        assert installed1 == 0
        assert dt1 < 0.05
        assert drv.ssd_prefetch_started == 1
        assert drv.ssd_prefetch_yields == 1
        assert decode_started.wait(timeout=1.0)
        assert worker_tids == [worker_tids[0]] and worker_tids[0] != owner_tid

        # 2. Release gate, wait for worker to complete, then call _restore_v3_best_prefix again -> instant hit!
        decode_gate.set()
        ticket = drv._ssd_prefetch_inflight[77]
        assert ticket.done.wait(timeout=1.0)
        t1 = time.perf_counter()
        res2, installed2 = drv._restore_v3_best_prefix(
            slot=slot,
            slot_state=slot_state,
            runtime=drv.state.runtime,
            keys=prompt_toks,
            bank=bank,
            slot_has_mtp=False,
            identity={},
            allow_async_ssd=True,
        )
        dt2 = time.perf_counter() - t1
        assert res2 is not None and res2 is not drv._SSD_PREFETCH_PENDING
        assert installed2 == len(prompt_toks)
        assert dt2 < 0.05
        assert drv.ssd_prefetch_hits == 1
        assert cold_stub.lookup_calls == 1  # ZERO duplicate disk reads!
    finally:
        drv.close_ssd_prefetch()


def test_driver_prefill_packed_fn_runs_1x_moe_and_exact_logits() -> None:
    """_Qwen4BatchedExecutionDriver.prefill_packed_fn runs 1x MoE & emits bit-exact logits for K=4 slots."""
    model = _build_mini_qwen4_text_model(dtype=mx.bfloat16, quant_bits=8, seed=123)
    moe_calls = 0

    class _CountMoE(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def __call__(self, *a, **kw):
            nonlocal moe_calls
            moe_calls += 1
            return self.inner(*a, **kw)

    for layer in model.model.layers:
        layer.mlp = _CountMoE(layer.mlp)

    prompts = [
        [5, 15, 25, 35, 45, 55, 65, 75],         # final (8 toks)
        [8, 18, 28, 38, 48, 58, 68, 78, 88, 98],  # final (10 toks)
        [12, 22, 32, 42, 52, 62, 72, 82, 92, 102, 112, 122],  # non-final under budget 24 (6 toks)
        [20, 30, 40, 50, 60, 70],                 # unreached under budget 24
    ]

    # Reference serial logits for first 2 final prompts.
    ref_logits: list[mx.array] = []
    for p in prompts[:2]:
        c_ref = model.make_cache()
        out = model(mx.array([p], dtype=mx.int32), cache=c_ref)[:, -1:, :]
        mx.eval(out)
        ref_logits.append(out)
    moe_calls = 0

    # Minimal _Qwen4BatchedExecutionDriver setup for prefill_packed_fn.
    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv.state = types.SimpleNamespace(runtime=None, session_bank=None)
    drv.model = model
    drv.lm = model
    drv._lock = threading.RLock()
    drv._live_slots = {}
    drv._slot_single_caches = {}
    drv._slot_single_mtp_caches = {}
    drv._slot_mtp_position_bases = {}
    drv._active_slot_ids = ()
    drv.packed_prefill_batches = 0
    drv.packed_prefill_slots = 0
    drv._has_mtp = lambda _slot: False
    drv._resolve_session_bank = lambda _slot: None
    drv._resolve_mtp_window_tokens = lambda _plen: 0
    drv._session_bank_identity = lambda _slot: {"session_id": None}
    drv._validate_qwen4_cow_candidate = lambda **_kw: (0, False)
    drv._make_single_cache = lambda: model.make_cache()
    drv._materialize_cache_leaves = lambda cache, mtp_cache, extra: mx.eval(
        *[leaf for c in cache for leaf in c.state if leaf is not None], *extra
    )

    emitted_logits: dict[int, mx.array] = {}

    def _fake_emit_first_token(**kw: Any) -> V3PrefillStepResult:
        sid = int(kw["slot"].slot_id)
        emitted_logits[sid] = kw["logits_last"]
        return V3PrefillStepResult(
            tokens_consumed=int(kw["tokens_consumed"]),
            done_prefill=True,
            first_token_emitted=True,
            finished=False,
        )

    drv._emit_prefill_first_token = _fake_emit_first_token

    slots = [_make_dummy_slot(i, prompts[i]) for i in range(4)]
    states = [
        Qwen4SlotExecutionState(
            slot_id=i, request_id=slots[i].request_id, prompt_len=slots[i].prompt_len
        )
        for i in range(4)
    ]
    ctxs = tuple(_make_dummy_ctx(slots[i]) for i in range(4))
    entries = tuple((states[i], slots[i], ctxs[i]) for i in range(4))
    batch = PackedPrefillBatch(
        slots=tuple(slots),
        contexts=ctxs,
        total_token_budget=24,  # 8 (final) + 10 (final) + 6 (non-final of 12) = 24!
        has_live_decoders=False,
    )

    res = drv.prefill_packed_fn(entries, batch)

    assert moe_calls == len(model.model.layers), (
        f"Expected {len(model.model.layers)} MoE calls (1x), got {moe_calls}"
    )
    assert drv.packed_prefill_batches == 1
    assert drv.packed_prefill_slots == 3
    assert set(res.keys()) == {0, 1, 2}
    assert res[0].done_prefill is True and res[0].tokens_consumed == 8
    assert res[1].done_prefill is True and res[1].tokens_consumed == 10
    assert res[2].done_prefill is False and res[2].tokens_consumed == 6
    assert set(emitted_logits.keys()) == {0, 1}
    for idx in (0, 1):
        diff = float(
            mx.max(
                mx.abs(emitted_logits[idx].astype(mx.float32) - ref_logits[idx].astype(mx.float32))
            ).item()
        )
        assert diff <= 1e-5, f"Slot {idx} driver packed logit diff {diff:.3e}"


# ---------------------------------------------------------------------------
# 5. R1 Regression Suite: P0 #1-#3 & P1 #4-#9
# ---------------------------------------------------------------------------


def _build_r1_cow_scheduler_fixture(*, packed: bool = True, max_lanes: int = 32):
    """Build a reduced CPU Qwen4 BF16 Q8 Lossless scheduler + real driver + COW store."""
    import inspect

    from tests import test_v321_w2a3_native_ar_64lane as ar

    fn = ar.test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge
    src = (
        inspect.getsource(fn).split("    # Turn 1:")[0]
        + "    return sched, driver, bank, cow_store, shared_prefix, _spec\n"
    )
    src = (
        src.replace(
            "_MiniQwen4CowModel(_tiny_qsa_args(budget=256), dtype=mx.bfloat16)",
            "_build_mini_qwen4_text_model(dtype=mx.bfloat16, quant_bits=8)",
        )
        .replace("% 300", "% 240")
        .replace("max_lanes=16", f"max_lanes={max_lanes}")
    )
    ns = dict(vars(ar), _build_mini_qwen4_text_model=_build_mini_qwen4_text_model)
    exec(src, ns)
    sched, driver, bank, cow_store, shared_prefix, spec = ns[fn.__name__]()
    if packed:
        sched.hooks._prefill_packed_fn = driver.prefill_packed_fn
    return sched, driver, bank, cow_store, shared_prefix, spec


def test_r1_p0_1_restored_prefix_leader_publishes_and_wakes_followers_under_packed_prefill() -> None:
    """P0 #1: A warm-restored prefix leader that yields stays on single-slot path through publication."""
    from unittest.mock import patch

    from tests.test_v32_n4_scheduler_stutter_and_recovery import _FakeClock

    for packed in (False, True):
        sched, drv, bank, _cow, shared, spec = _build_r1_cow_scheduler_fixture(packed=packed)
        ids = shared + (14,) * 80
        ca = drv.model.make_cache()
        logits = drv.model(mx.array([ids]), cache=ca)
        mx.eval(logits)
        assert (
            bank.put(
                runtime=drv.state.runtime,
                token_ids=ids,
                cache=ca,
                logits=logits[:, -1:, :],
                hidden=None,
                session_id="lead",
                hidden_variant="post_norm",
                mtp_history_policy="cycle",
            )
            is not None
        )
        clock = _FakeClock(start=sched.clock())
        sched.clock = clock
        orig_restore = drv._restore_v3_best_prefix

        def _timed_restore(**kw: Any):
            res = orig_restore(**kw)
            if kw["slot"].request_id == "lead":
                clock.advance(0.230)
            return res

        drv._restore_v3_best_prefix = _timed_restore
        orig_dec = sched.hooks.decode_microbatch

        def _timed_dec(*a: Any, **kw: Any):
            res = orig_dec(*a, **kw)
            clock.advance(0.040)
            return res

        sched.hooks.decode_microbatch = _timed_dec
        with patch.object(
            openai_mod,
            "time",
            types.SimpleNamespace(perf_counter=clock, monotonic=clock, time=time.time),
        ):
            active = sched.submit(
                V3RequestSpec(request_id="active", prompt_ids=[91] * 10, max_tokens=12, verify_width=1)
            )
            sched.step()
            lead = sched.submit(spec("lead", "lead", ids + (42,) * 32, out=3))
            follower = sched.submit(spec("follower", "follow", shared + (98,) * 12, out=2))
            for _ in range(8):
                sched.step()
                if lead.warm_restore_yielded:
                    break
            assert lead.warm_restore_yielded and lead.prompt_tokens_done == 600 and lead.is_prefix_leader
            peer = sched.submit(
                V3RequestSpec(request_id="peer", prompt_ids=[70] * 32, max_tokens=3, verify_width=1)
            )
            for _ in range(80):
                if not sched.step():
                    break
            assert lead.prefix_published is True
            assert not sched._prefix_waiting
            assert not sched.has_pending_work()
            for sl in (active, lead, follower, peer):
                assert sl.phase.name == "FINISHED" and sl.error is None


def test_r1_p0_2_ssd_supersession_late_worker_and_bounded_timeout(tmp_path: Any) -> None:
    """P0 #2: Plan supersession retires stale ticket cleanly; late worker preserves new metadata; timeouts fall back."""
    import inspect

    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from tests import test_v321_w2a3_native_ar_64lane as ar
    from tests.test_v32_n6_bank_leak_pins_ssd import CacheSnapshot, _sql_total_hits

    fn = ar.test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge
    src = inspect.getsource(fn).split("    # Turn 2:")[0] + "    return sched, driver, bank, cow_store, t1_prompts, _spec\n"
    setup_src = src.replace(
        "bank = SessionBank(",
        'bank = SessionBank(cold_tier=cold, execution_profile_digest="cpu", kv_layout="token_major", compute_mode="lossless", ',
    )
    cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", max_bytes=128 << 20, min_prefix_tokens=256)
    drv = None
    gate = threading.Event()
    try:
        ns = dict(vars(ar), cold=cold)
        exec(setup_src, ns)
        mx.random.seed(410)
        sched, drv, bank, _cow, prompts, spec = ns[fn.__name__]()
        assert cold.flush(timeout_s=5)
        bank.clear()
        owner_tid = threading.get_ident()
        owner_calls: list[Any] = []
        orig_lookup = cold.lookup

        def _tracked_lookup(*a: Any, **kw: Any):
            if threading.get_ident() == owner_tid:
                owner_calls.append(len(a[0]))
            else:
                assert gate.wait(timeout=5)
            return orig_lookup(*a, **kw)

        cold.lookup = _tracked_lookup
        gate.set()

        sl = sched.submit(spec("sw0", "agent-0", prompts[0] + tuple(range(1, 169)) + (91,) * 200, out=8))
        sl.slot_id = 30
        st = Qwen4SlotExecutionState(slot_id=sl.slot_id, request_id=sl.request_id, prompt_len=sl.prompt_len)
        ident = drv._session_bank_identity(sl)

        # Prefetch completes a 600-token exact match first.
        assert drv.maybe_prefetch_ssd(sl)
        old_ticket = drv._ssd_prefetch_inflight[sl.slot_id]
        assert old_ticket.done.wait(5) and old_ticket.result is not None
        old_res_ref = weakref.ref(old_ticket.result)

        # Flush a newer 768-token recurrent checkpoint so plan switches full -> partial.
        c2 = drv.model.make_cache()
        shared_768 = sl.prompt_ids[:768]
        _ = drv.model(mx.array([shared_768]), cache=c2)
        boundary = CacheSnapshot(states=(None, tuple(c2[1].state)), meta_states=(None, None))
        new_ids = shared_768 + (42,) * 256
        logits = drv.model(mx.array([new_ids[768:]]), cache=c2)
        bank.checkpoint_budget_bytes = 16 << 20
        entry = bank.put(
            runtime=drv.state.runtime,
            token_ids=new_ids,
            cache=c2,
            logits=logits[:, -1:, :],
            hidden=None,
            gdn_boundaries=[(768, boundary, None)],
            **ident,
        )
        assert entry is not None and cold.flush(timeout_s=5)
        bank.clear()

        res1, n1 = drv._restore_v3_best_prefix(
            slot=sl,
            slot_state=st,
            runtime=drv.state.runtime,
            keys=sl.prompt_ids,
            bank=bank,
            slot_has_mtp=False,
            identity=ident,
            allow_async_ssd=True,
        )
        assert res1 is drv._SSD_PREFETCH_PENDING and n1 == 0
        new_ticket = drv._ssd_prefetch_inflight[sl.slot_id]
        assert new_ticket is not old_ticket and new_ticket.kind == "partial"
        assert old_ticket.cancelled.is_set()
        del old_ticket
        gc.collect()
        assert old_res_ref() is None, "Superseded SSD ticket payload leaked!"

        assert new_ticket.done.wait(5)
        res2, n2 = drv._restore_v3_best_prefix(
            slot=sl,
            slot_state=st,
            runtime=drv.state.runtime,
            keys=sl.prompt_ids,
            bank=bank,
            slot_has_mtp=False,
            identity=ident,
            allow_async_ssd=True,
        )
        assert res2 is not None and n2 == 768
        assert (bank.ssd_hits, cold.stats()["restore_hits"], _sql_total_hits(cold)) == (1, 1, 1)
        assert drv.ssd_prefetch_hits == 1
        assert owner_calls == []

        # Verify late superseded worker never clears metadata of its replacement ticket.
        late_gate = threading.Event()
        new_gate = threading.Event()
        late_started = threading.Event()
        sl_meta = _make_dummy_slot(45, list(range(1, 200)))
        t1, _ = drv._start_ssd_prefetch_ticket_with_status(
            sl_meta,
            kind="exact",
            fetch_fn=lambda: (late_started.set(), late_gate.wait(2.0), "old")[2],
            entry_id="e1",
        )
        assert t1 is not None and late_started.wait(2.0)
        t2, _ = drv._start_ssd_prefetch_ticket_with_status(
            sl_meta,
            kind="partial",
            fetch_fn=lambda: (new_gate.wait(2.0), "new")[1],
            entry_id="e2",
        )
        assert t2 is not None and t1.cancelled.is_set()
        late_gate.set()
        assert t1.done.wait(2.0)
        assert sl_meta.metadata.get("_ssd_prefetch_pending") is True, (
            "Late superseded worker wiped replacement ticket's _ssd_prefetch_pending!"
        )
        new_gate.set()
        assert t2.done.wait(2.0)
        assert sl_meta.metadata.get("_ssd_prefetch_pending") is None
        drv._cancel_ssd_prefetch(45)

        # Verify BOTH async and blocking bounded timeouts expire cleanly to RAM fallback!
        stall_gate = threading.Event()
        drv._ssd_prefetch_timeout_s = 0.05
        sl_t = sched.submit(spec("to0", "agent-0", prompts[0] + (19, 23), out=4))
        sl_t.slot_id = 51
        ram_donor = prompts[0][:520]
        ca_ram = drv.model.make_cache()
        l_ram = drv.model(mx.array([ram_donor]), cache=ca_ram)
        assert (
            bank.put(
                runtime=drv.state.runtime,
                token_ids=ram_donor,
                cache=ca_ram,
                logits=l_ram[:, -1:, :],
                hidden=None,
                **dict(drv._session_bank_identity(sl_t), session_id="ram-fb"),
            )
            is not None
        )
        gate.clear()
        st_block = Qwen4SlotExecutionState(
            slot_id=sl_t.slot_id, request_id=sl_t.request_id, prompt_len=sl_t.prompt_len
        )
        # Seed a stalled exact ticket matching plan and test blocking (allow_async_ssd=False) expiry.
        st_ident = drv._session_bank_identity(sl_t)
        sp_to = bank.plan_restore(sl_t.prompt_ids, runtime=drv.state.runtime, require_mtp_history=False, **{k: v for k, v in st_ident.items() if k != "session_id"})
        eid_to = (sp_to.get("ssd_full") or {}).get("entry_id")
        tk_stall, _ = drv._start_ssd_prefetch_ticket_with_status(
            sl_t,
            kind="exact",
            fetch_fn=lambda: (stall_gate.wait(5.0), None)[1],
            entry_id=eid_to,
            min_restore=520,
        )
        assert tk_stall is not None
        t_start = time.monotonic()
        fb_res, fb_n = drv._restore_v3_best_prefix(
            slot=sl_t,
            slot_state=st_block,
            runtime=drv.state.runtime,
            keys=sl_t.prompt_ids,
            bank=bank,
            slot_has_mtp=False,
            identity=st_ident,
            allow_async_ssd=False,
        )
        elapsed_block = time.monotonic() - t_start
        assert elapsed_block < 1.0, f"Blocking SSD wait did not bound timeout ({elapsed_block:.2f}s)"
        assert fb_res is not None and fb_n == 520 and drv.ssd_prefetch_timeouts >= 1
        stall_gate.set()
    finally:
        gate.set()
        if drv is not None:
            ex = drv._ssd_prefetch_executor
            drv.close_ssd_prefetch()
            if ex is not None:
                ex.shutdown(wait=True)
        cold.close(flush=True)


def test_r1_p0_3_mixed_length_packed_prefill_per_span_targets_and_dense_cow_handoff_cap() -> None:
    """P0 #3: Mixed-length packed batches size each span individually and cap extra dense COW handoffs."""
    from dataclasses import replace

    sched, drv, bank, cow_store, shared, spec = _build_r1_cow_scheduler_fixture(packed=True)
    seed = sched.submit(spec("seed", "seed", shared + (87, 92), out=1))
    sched.run_until_idle(max_steps=50)
    assert seed.error is None and cow_store.stats()["checkpoints"]
    bank.clear()

    sched.qwen4_capacity = replace(
        sched.qwen4_capacity,
        bytes_per_row=384,
        fixed_bytes=128 << 10,
        budget_bytes=64 << 20,
        growth_guard=lambda _p, _s: True,
    )
    orig_fwd = drv.model.forward_packed_prefill
    captured: list[tuple[list[int], int, int]] = []

    def _tracked(ids: Any, spans: Any, caches: Any, **kw: Any):
        out = orig_fwd(ids, spans, caches, **kw)
        qs = [ca[1] for ca in caches]
        bufs = [b for q in qs for b in (q.kv.keys, q.kv.values, q.raw_keys, q.pooled)]
        mx.eval(*bufs)
        captured.append(([int(q.kv.keys.shape[2]) for q in qs], sum(b.nbytes for b in bufs), int(sched._reserved_bytes)))
        return out

    drv.model.forward_packed_prefill = _tracked
    seq = [
        sched.submit(spec(f"m{i}", f"ag{i}", shared + (10 + i,) * n, out=16))
        for i, n in enumerate([8] * 15 + [32768 - len(shared)])
    ]
    sched.step()
    assert drv.packed_prefill_batches == 1 and len(captured) == 1
    row_shapes, total_bytes, reserved_bytes = captured[0]
    assert row_shapes[:15] == [768] * 15 and row_shapes[15] == 32768
    assert total_bytes <= reserved_bytes, (
        f"Mixed packed batch allocated {total_bytes} B > reserved {reserved_bytes} B"
    )
    for sl in seq:
        sched.cancel(sl.request_id)
    sched.step()
    assert len(drv._slot_single_caches) == 0 and cow_store.stats()["active_leases"] == 0

    # Also verify simultaneous dense COW handoffs are capped when extra copies exceed budget.
    tight_budget = int(sched._reserved_bytes) + 1  # zero spare room above reserved
    sched2, drv2, bank2, cow2, shared2, spec2 = _build_r1_cow_scheduler_fixture(packed=True)
    seed2 = sched2.submit(spec2("seed2", "seed2", shared2 + (87, 92), out=1))
    sched2.run_until_idle(max_steps=50)
    assert seed2.error is None and cow2.stats()["checkpoints"]
    bank2.clear()
    sched2.qwen4_capacity = replace(
        sched2.qwen4_capacity,
        bytes_per_row=384,
        fixed_bytes=128 << 10,
        budget_bytes=64 << 20,
        growth_guard=lambda _p, _s: True,
    )
    tight_slots = [sched2.submit(spec2(f"t{i}", f"ta{i}", shared2 + (20 + i,) * 8, out=2)) for i in range(4)]
    sched2._admit_waiting()
    # Tighten budget to allow at most 1 extra dense 512-row COW handoff above reservation.
    one_handoff = 512 * 384
    sched2.qwen4_capacity = replace(
        sched2.qwen4_capacity,
        budget_bytes=int(sched2._reserved_bytes) + one_handoff,
    )
    max_sim_dense: list[int] = []
    orig_fwd2 = drv2.model.forward_packed_prefill

    def _track_dense(ids: Any, spans: Any, caches: Any, **kw: Any):
        max_sim_dense.append(len(caches))
        return orig_fwd2(ids, spans, caches, **kw)

    drv2.model.forward_packed_prefill = _track_dense
    sched2.run_until_idle(max_steps=80)
    assert all(sl.phase.name == "FINISHED" and sl.error is None for sl in tight_slots)
    assert max_sim_dense and max(max_sim_dense) <= 2, (
        f"Expected dense COW handoff cap <= 2 slots/batch, got {max_sim_dense}"
    )
    _ = tight_budget


def test_r1_p1_4_packed_24_client_warm_restore_keeps_decode_gaps_under_250ms() -> None:
    """P1 #4: Real packed prefill bridge shares one pause budget across restores/hits/compute (< 250 ms)."""
    import inspect
    from collections import Counter
    from dataclasses import replace
    from unittest.mock import patch

    from mlx_lm.models.cache import ArraysCache, KVCache
    from mtplx.batching.admission import Qwen4PagedCapacity
    from tests import test_v32_n4_scheduler_stutter_and_recovery as n

    test_fn = n.test_wide_16_and_24_client_warm_restore_keeps_decode_gaps_under_235ms
    src = (
        inspect.getsource(test_fn).split("    # Strict < 250 ms")[0]
        + "    return cfg_moe, _WideWarmHooks, _moe35b_prefill_s\n"
    )
    env = dict(vars(n))
    exec(src, env)
    cfg, hooks_cls, cost = env[test_fn.__name__]()

    def _run_case(width: int, *, shared: int, suffix: int, restore_s: float) -> tuple[float, int]:
        restore_toks = 13674
        clock = n._FakeClock()
        h = hooks_cls(clock, 24, verify_width=width)
        sched = n.V3ContinuousScheduler(
            config=replace(cfg, enable_cow_prefix=(shared == 13470)),
            hooks=h,
            clock=clock,
        )
        if shared == 13470:
            sched.qwen4_capacity = Qwen4PagedCapacity(
                bytes_per_row=27588,
                fixed_bytes=199458816,
                budget_bytes=69424119808,
                context_rows=1052672,
                growth_guard=lambda _p, _s: True,
                has_mtp=True,
                ar_cutoff_batch=6,
            )
        sched.submit(
            V3RequestSpec(request_id="seed", prompt_ids=tuple(range(restore_toks)), max_tokens=2)
        )
        sched.run_until_idle()
        counts: Counter[str] = Counter()

        class _Synthetic:
            model = types.SimpleNamespace(
                embed_tokens=lambda ids: mx.zeros((*ids.shape, 8)), _last_widened=None
            )

            def make_cache(self):
                return [KVCache(), ArraysCache(size=2)]

            def __call__(self, x: Any, cache: Any, **_kw: Any):
                start = int(cache[0].offset)
                cache[0].offset += int(x.shape[1])
                clock.advance(cost(int(x.shape[1]), start))
                return mx.zeros((1, int(x.shape[1]), 16))

            def forward_packed_prefill(self, ids: Any, parts: Any, caches: Any, return_hidden: bool):
                starts = []
                for c, p in zip(caches, parts):
                    starts.append(int(c[0].offset))
                    c[0].offset += int(p.end - p.start)
                clock.advance(cost(len(ids), max(starts)))
                logits = [mx.zeros((1, 1, 16)) if p.is_final_chunk else None for p in parts]
                if return_hidden:
                    return logits, [mx.zeros((1, p.end - p.start, 8)) for p in parts]
                return logits

        model = _Synthetic()
        state = types.SimpleNamespace(
            runtime=types.SimpleNamespace(
                model=model,
                model_path="qwen4",
                mtp_enabled=False,
                qwen4_fixed_m4_compiled_verify=False,
            ),
            args=types.SimpleNamespace(
                generation_mode="ar",
                preserve_thinking="on",
                strip_assistant_reasoning_history=False,
            ),
            lock=threading.Lock(),
            sessions=None,
            session_bank=SessionBank(),
            v3_scheduler=types.SimpleNamespace(scheduler=sched),
        )
        drv = openai_mod._Qwen4BatchedExecutionDriver(state, model, model)

        def _fake_restore(*, slot: Any, **_kw: Any):
            counts[slot.request_id] += 1
            c = model.make_cache()
            c[0].offset = restore_toks
            clock.advance(restore_s)
            return (
                types.SimpleNamespace(
                    cache=c,
                    logits=mx.zeros((1, 1, 16)) if suffix == 0 else None,
                    hidden=None,
                    mtp_history_cache=None,
                    entry=types.SimpleNamespace(gdn_boundaries=(), has_recurrent=False),
                    cache_source="ram",
                    restore_mode="clone",
                ),
                restore_toks,
            )

        drv._restore_v3_best_prefix = _fake_restore
        coord = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=drv.prefill_fn,
            prefill_packed_fn=drv.prefill_packed_fn,
            batched_decode_fn=drv.batched_decode_fn,
            free_slot_state_fn=drv.free_slot_state_fn,
        )
        bridge = object.__new__(openai_mod._ServerV3SchedulerHooks)
        bridge.state = state
        bridge.qwen4_coordinator = coord
        bridge.qwen4_driver = drv

        def _note(slot: Any, res: Any):
            if res.first_token_emitted:
                h.decode_times.setdefault(slot.request_id, []).append(clock.t)
            return res

        def _packed_batch(b: Any):
            r = bridge.prefill_packed_batch(b)
            for sl in b.slots:
                if sl.slot_id in r:
                    _note(sl, r[sl.slot_id])
            return r

        h.prefill_chunk = lambda slot, **kw: _note(slot, bridge.prefill_chunk(slot, **kw))
        h.supports_packed_prefill = bridge.supports_packed_prefill
        h.prefill_packed_batch = _packed_batch
        slots = [
            sched.submit(
                V3RequestSpec(
                    request_id=f"w_{i}",
                    shared_prefix_tokens=shared or None,
                    prompt_ids=[42] * shared + [100 + i] * (restore_toks + suffix - shared),
                    max_tokens=128,
                    verify_width=width,
                    metadata={
                        "generation_kwargs": {
                            "commit_prompt_prefix_to_bank": False,
                            "commit_final_state_to_bank": False,
                            "capture_final_state": False,
                        }
                    },
                )
            )
            for i in range(24)
        ]
        with patch.object(
            openai_mod, "time", types.SimpleNamespace(perf_counter=clock, monotonic=clock)
        ):
            sched.run_until_idle()
        for a in slots:
            assert a.is_terminal and a.error is None and a.tokens_generated == 128
            assert counts[a.request_id] == 1
        gaps = [
            (b - a) * 1000.0
            for sl in slots
            for ts in [h.decode_times[sl.request_id]]
            for a, b in zip(ts, ts[1:])
        ]
        assert gaps and sum(g >= 250.0 for g in gaps) == 0, f"max gap {max(gaps):.2f} ms"
        return max(gaps), drv.packed_prefill_batches

    for w in (4, 1):
        max_g, n_packed = _run_case(w, shared=512, suffix=553, restore_s=0.050)
        assert max_g < 250.0 and n_packed > 0
        max_g0, _ = _run_case(w, shared=512, suffix=0, restore_s=0.050)
        assert max_g0 < 250.0
        max_g13, n_packed13 = _run_case(w, shared=13470, suffix=553, restore_s=0.050)
        assert max_g13 < 250.0 and n_packed13 > 0
        max_g5, n_packed5 = _run_case(w, shared=13470, suffix=553, restore_s=0.005)
        assert max_g5 < 250.0 and n_packed5 > 0


def test_r1_p1_5_retained_free_list_pool_priced_honestly_and_compacts_on_deficit() -> None:
    """P1 #5: Retained free pages in PagedBatchedQSACache never zero newcomer cost and compact on deficit."""
    import inspect
    from dataclasses import replace
    from unittest.mock import patch

    from mtplx.models.qwen4_exp import drop_qwen4_batch_slots
    from mtplx.system_memory import SystemMemory
    from tests import test_v321_w2a3_native_ar_64lane as ar

    fn = ar.test_r1_p1_4_honest_admission_pricing_36_to_35_paged_pool_and_padded_ar
    src = inspect.getsource(fn).split("    p35 =")[0] + "    return slots_36, cap, p36, adapter\n"
    src = src.replace("adapter.config, cfg_35b, 32_768,", "adapter.config, cfg_35b, 1_048_576,")
    ns = dict(vars(ar))
    exec(src, ns)
    slots, cap, p36, ad = ns[fn.__name__]()

    try:
        pool8 = drop_qwen4_batch_slots([p36], list(range(8)), paged=None)[0]
        assert pool8.pool_cap == 2240 and pool8.reclaimable_free_pages == 2240 - 512
        held = pool8.pool_cap * 256 * 2368 * 10
        new_slot = replace(
            slots[8],
            slot_id=99,
            prompt_ids=(5,) * 16300,
            cow_view=None,
            metadata={},
            reserved_tokens=cap.reserve_rows(16302),
        )
        ad.scheduler.qwen4_capacity = cap
        ad.scheduler.hooks = types.SimpleNamespace(active_paged_pool_cap=lambda: pool8.pool_cap)
        real_trans_peak = ad.scheduler._qwen4_transition_peak_locked(
            slots[:8], slots[:8] + [new_slot]
        )
        assert real_trans_peak > held + 370 * MIB
        detach_p = ad.scheduler._qwen4_detach_peak_locked(slots[:8], slots[:8])
        assert detach_p > cap.detach_peak(slots[:8], slots[:8])

        state = types.SimpleNamespace(
            metal_memory_caps={"memory_limit_bytes": 90 * GIB},
            runtime=None,
            sessions=None,
            session_bank=None,
            v3_scheduler=ad,
        )
        drv = openai_mod._Qwen4BatchedExecutionDriver(state, types.SimpleNamespace(), types.SimpleNamespace())
        drv._active_cache = [types.SimpleNamespace(nbytes=held)]
        line = int(90 * GIB * 0.97)
        live = line - 128 * MIB
        mem = SystemMemory(
            available_bytes=35 * GIB, total_bytes=128 * GIB, level_percent=30, free_bytes=8 * GIB
        )
        charged: list[int] = []
        orig_bill = openai_mod._system_admission_shortfall_bytes

        def _bill(_mem: Any, *, growth_bytes: int, floor: str) -> int:
            charged.append(int(growth_bytes))
            return orig_bill(_mem, growth_bytes=growth_bytes, floor=floor)

        with (
            patch.object(
                openai_mod,
                "_mlx_memory_stats_live",
                return_value={"ok": True, "active_memory_bytes": live, "cache_memory_bytes": 0},
            ),
            patch.object(openai_mod, "_read_system_memory", return_value=mem),
            patch.object(openai_mod, "_system_admission_shortfall_bytes", side_effect=_bill),
            patch.object(openai_mod, "_release_allocator_pool", return_value=None),
        ):
            assert drv.growth_fits(real_trans_peak, new_slot) is False
            assert charged and charged[0] >= 370 * MIB
            raw_under = cap.transition_peak(slots[:8], slots[:8] + [new_slot])
            charged.clear()
            assert drv.growth_fits(raw_under, new_slot) is False
            assert charged and charged[0] >= 370 * MIB

        # Deficit compaction shrinks real PagedBatchedQSACache 2240 -> 512 when 1 compacted layer fits.
        drv_real = openai_mod._Qwen4BatchedExecutionDriver(
            state, types.SimpleNamespace(), types.SimpleNamespace()
        )
        drv_real._active_cache = [pool8]
        start_pool_bytes = pool8.nbytes

        def _live_stats():
            delta = start_pool_bytes - drv_real._active_cache[0].nbytes
            return {
                "ok": True,
                "active_memory_bytes": line - 200 * MIB - delta,
                "cache_memory_bytes": 0,
            }

        with (
            patch.object(openai_mod, "_mlx_memory_stats_live", side_effect=_live_stats),
            patch.object(openai_mod, "_read_system_memory", return_value=mem),
            patch.object(openai_mod, "_release_allocator_pool", return_value=None),
        ):
            drv_real.growth_fits(cap.slot_reserved_bytes(new_slot) + pool8.nbytes, new_slot)
            assert drv_real._active_cache[0].pool_cap == 512
    finally:
        for sl in slots:
            if sl.cow_view is not None:
                sl.cow_view.close()


def test_r1_p1_6_ssd_saturation_parks_off_owner_and_rejected_candidate_requeues_off_owner(
    tmp_path: Any,
) -> None:
    """P1 #6: Saturated prefetch queue parks pending (0 owner reads); rejected records requeue off-owner."""
    import inspect
    from dataclasses import replace

    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from tests import test_v321_w2a3_native_ar_64lane as ar
    from tests.test_v32_n6_bank_leak_pins_ssd import _sql_total_hits

    fn = ar.test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge
    src = inspect.getsource(fn).split("    # Turn 2:")[0] + "    return sched, driver, bank, cow_store, t1_prompts, _spec\n"
    setup_src = src.replace(
        "bank = SessionBank(",
        'bank = SessionBank(cold_tier=cold, execution_profile_digest="cpu", kv_layout="token_major", compute_mode="lossless", ',
    )
    cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", max_bytes=128 << 20, min_prefix_tokens=256)
    drv = None
    gate = threading.Event()
    try:
        ns = dict(vars(ar), cold=cold)
        exec(setup_src, ns)
        mx.random.seed(410)
        sched, drv, bank, _cow, prompts, spec = ns[fn.__name__]()
        assert cold.flush(timeout_s=5)
        bank.clear()
        owner_tid = threading.get_ident()
        calls: list[tuple[str, int]] = []
        orig_lookup = cold.lookup

        def _tracked(*a: Any, **kw: Any):
            is_worker = threading.get_ident() != owner_tid
            calls.append(("worker" if is_worker else "OWNER", len(a[0])))
            if is_worker:
                assert gate.wait(timeout=5)
            return orig_lookup(*a, **kw)

        cold.lookup = _tracked

        def _mk(i: int):
            j = i % 4
            sl = sched.submit(spec(f"io{i}", f"agent-{j}", prompts[j] + (15, 21, i + 76), out=8))
            sl.slot_id = i + 30
            return sl

        def _issue(sl: Any, st: Any | None = None):
            if st is None:
                st = Qwen4SlotExecutionState(
                    slot_id=sl.slot_id, request_id=sl.request_id, prompt_len=sl.prompt_len
                )
            return drv._restore_v3_best_prefix(
                slot=sl,
                slot_state=st,
                runtime=drv.state.runtime,
                keys=sl.prompt_ids,
                bank=bank,
                slot_has_mtp=False,
                identity=drv._session_bank_identity(sl),
                allow_async_ssd=True,
            )

        # 1. Queue saturation: occupy 4 tickets, 5th parks pending with 0 OWNER reads.
        sls = [_mk(i) for i in range(5)]
        sls[4].prompt_ids = prompts[0][:520] + (44,) * 90
        for sl in sls[:4]:
            assert drv.maybe_prefetch_ssd(sl)
        assert not drv.maybe_prefetch_ssd(sls[4])
        r5, n5 = _issue(sls[4])
        assert r5 is drv._SSD_PREFETCH_PENDING and n5 == 0
        assert not any(who == "OWNER" for who, _ in calls)
        drv.release_slot(sls[0].slot_id)
        drv.release_slot(sls[3].slot_id)
        gate.set()
        for sid in (sls[1].slot_id, sls[2].slot_id):
            assert drv._ssd_prefetch_inflight[sid].done.wait(5)
        assert drv.maybe_prefetch_ssd(sls[4])
        assert drv._ssd_prefetch_inflight[sls[4].slot_id].done.wait(5)
        assert [_issue(sl)[1] for sl in (sls[1], sls[2], sls[4])] == [600, 600, 520]
        assert not any(who == "OWNER" for who, _ in calls)
        assert (bank.ssd_hits, cold.stats()["restore_hits"], _sql_total_hits(cold)) == (3, 3, 3)

        # 2. Mutated prefetched record (digest or token mismatch): 0 owner reads, 0 premature hits, requeues off-owner!
        hits_before = (bank.ssd_hits, cold.stats()["restore_hits"], _sql_total_hits(cold))
        ph_before = drv.ssd_prefetch_hits
        for kind_i in (0, 1):
            sl_b = _mk(10 + kind_i)
            st_b = Qwen4SlotExecutionState(
                slot_id=sl_b.slot_id, request_id=sl_b.request_id, prompt_len=sl_b.prompt_len
            )
            assert drv.maybe_prefetch_ssd(sl_b)
            tk = drv._ssd_prefetch_inflight[sl_b.slot_id]
            assert tk.done.wait(5) and tk.result is not None
            if kind_i == 0:
                tk.result = replace(
                    tk.result, metadata={**tk.result.metadata, "execution_profile_digest": "wrong"}
                )
            else:
                tk.result = replace(tk.result, token_ids=(77,) + tk.result.token_ids[1:])
            res_b, n_b = _issue(sl_b, st_b)
            assert res_b is drv._SSD_PREFETCH_PENDING and n_b == 0
            assert (bank.ssd_hits, cold.stats()["restore_hits"], _sql_total_hits(cold)) == hits_before
            assert drv.ssd_prefetch_hits == ph_before
            assert not any(who == "OWNER" for who, _ in calls)
            retry_tk = drv._ssd_prefetch_inflight[sl_b.slot_id]
            assert retry_tk.done.wait(5)
            drv.release_slot(sl_b.slot_id)
    finally:
        gate.set()
        if drv is not None:
            ex = drv._ssd_prefetch_executor
            drv.close_ssd_prefetch()
            if ex is not None:
                ex.shutdown(wait=True)
        cold.close(flush=True)


def test_r1_p1_7_donor_held_across_async_ssd_and_protected_from_headroom_eviction(
    tmp_path: Any,
) -> None:
    """P1 #7: Waiting slot's validated RAM donor stays held across pending async SSD and headroom shrink."""
    import inspect

    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from tests import test_v321_w2a3_native_ar_64lane as ar

    fn = ar.test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge
    src = inspect.getsource(fn).split("    # Turn 2:")[0] + "    return sched, driver, bank, cow_store, t1_prompts, _spec\n"
    setup_src = src.replace(
        "bank = SessionBank(",
        'bank = SessionBank(cold_tier=cold, execution_profile_digest="cpu", kv_layout="token_major", compute_mode="lossless", ',
    )
    cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", max_bytes=128 << 20, min_prefix_tokens=256)
    drv = None
    gate = threading.Event()
    try:
        ns = dict(vars(ar), cold=cold)
        exec(setup_src, ns)
        mx.random.seed(410)
        sched, drv, bank, _cow, prompts, spec = ns[fn.__name__]()
        assert cold.flush(timeout_s=5)
        bank.clear()
        owner_tid = threading.get_ident()
        orig_lookup = cold.lookup

        def _failing_ssd(*a: Any, **kw: Any):
            if threading.get_ident() != owner_tid:
                assert gate.wait(timeout=5)
                raise OSError("simulated SSD failure")
            return orig_lookup(*a, **kw)

        cold.lookup = _failing_ssd
        sl = sched.submit(spec("don0", "agent-0", prompts[0] + (15, 21, 76), out=8))
        sl.slot_id = 30
        ident = drv._session_bank_identity(sl)
        donor = prompts[0][:520]
        ca = drv.model.make_cache()
        logits = drv.model(mx.array([donor]), cache=ca)
        entry = bank.put(
            runtime=drv.state.runtime,
            token_ids=donor,
            cache=ca,
            logits=logits[:, -1:, :],
            hidden=None,
            **dict(ident, session_id="sibling"),
        )
        assert entry is not None and bank.total_nbytes > 0
        bank.max_bytes = bank.total_nbytes + 1024
        drv.state.dashboard = types.SimpleNamespace(
            in_flight=types.SimpleNamespace(session_ids=lambda: {"agent-0", "finishing"})
        )
        st = Qwen4SlotExecutionState(slot_id=sl.slot_id, request_id=sl.request_id, prompt_len=sl.prompt_len)
        prep = drv._prepare_slot_for_prefill(st, sl, allow_async_ssd=True)
        assert prep["early_result"].yield_to_decode is True
        assert donor in bank.protected_donor_keys()
        assert sl.slot_id in drv._active_donor_holds

        q = _make_qsa_cache_with_cow_prefix(_make_shared_cow_pages(1), tail_tokens=12, fill_val=2)
        assert q.compact_to_parked_tail()
        assert drv._should_materialize_parked_cow_for_bank([q], bank) is False
        assert donor in bank._entries

        gate.set()
        assert drv._ssd_prefetch_inflight[sl.slot_id].done.wait(5)
        drv._prepare_slot_for_prefill(st, sl, allow_async_ssd=True)
        assert sl.prefix_restored_tokens == 520
        assert len(bank.protected_donor_keys()) == 0
        assert len(drv._active_donor_holds) == 0
    finally:
        gate.set()
        if drv is not None:
            ex = drv._ssd_prefetch_executor
            drv.close_ssd_prefetch()
            if ex is not None:
                ex.shutdown(wait=True)
        cold.close(flush=True)


def test_r1_p1_8_mid_forward_cancellation_never_emits_or_banks_cancelled_row() -> None:
    """P1 #8: Cancelling a row during forward_packed_prefill suppresses emit and bank writes with 0 leaks."""
    from concurrent.futures import ThreadPoolExecutor

    def _run_arm(arm: str) -> list[list[int]]:
        sched, drv, bank, cow_store, shared, spec = _build_r1_cow_scheduler_fixture(packed=True)
        seed = sched.submit(spec("seed", "seed", shared + (87, 92), out=1))
        sched.run_until_idle(max_steps=50)
        assert seed.error is None and cow_store.stats()["checkpoints"]
        bank.clear()

        ids = [shared + (10 + i,) * 8 for i in range(4)]
        slots = [sched.submit(spec(f"c{i}", f"ag{i}", p, out=3)) for i, p in enumerate(ids)]
        victim = slots[1]
        refs: list[weakref.ref] = []
        cb_calls: list[list[int]] = []
        orig_fwd = drv.model.forward_packed_prefill

        def _tracked(*a: Any, **kw: Any):
            res = orig_fwd(*a, **kw)
            refs.append(weakref.ref(victim.cow_view.lease.checkpoint))
            if arm == "thread":
                with ThreadPoolExecutor(1) as ex:
                    assert ex.submit(sched.cancel, victim.request_id).result(2)
            elif arm == "event":
                victim.cancel_event.set()
            return res

        drv.model.forward_packed_prefill = _tracked

        def _tok_cb(toks: list[int]) -> None:
            cb_calls.append(toks)
            if arm == "callback":
                raise openai_mod._StreamCancelled()

        victim.metadata["token_callback"] = _tok_cb
        sched.run_until_idle(max_steps=100)
        cow_store.evict_unreferenced(target_bytes=0)
        gc.collect()
        assert drv.packed_prefill_batches >= 1 and all(sl.error is None for sl in slots)
        assert len(drv._live_slots) == 0 and len(drv._slot_single_caches) == 0
        assert cow_store.stats()["active_leases"] == 0 and sum(r() is not None for r in refs) == 0
        if arm in ("thread", "event"):
            assert victim.emitted_tokens == [] and cb_calls == [] and ids[1] not in bank._entries
        elif arm == "callback":
            assert ids[1] not in bank._entries
        return [sl.emitted_tokens for sl in slots if sl is not victim]

    base = _run_arm("control")
    for arm in ("thread", "event", "callback"):
        assert _run_arm(arm) == base


def test_r1_p1_9_serial_continuation_preserves_packed_prefill_fallback_receipt() -> None:
    """P1 #9: Merging packed batch coverage into each slot's persistent _PrefillCoverage preserves declines."""
    from unittest.mock import patch

    import mtplx.generation as gen

    sched, drv, bank, cow_store, shared, spec = _build_r1_cow_scheduler_fixture(packed=True)
    seed = sched.submit(spec("seed", "seed", shared + (87, 92), out=1))
    sched.run_until_idle(max_steps=50)
    assert seed.error is None and cow_store.stats()["checkpoints"]
    bank.clear()

    one = sched.submit(spec("one", "one", shared + (72,) * 16, out=3))
    two = sched.submit(spec("two", "two", shared + (66,) * 384, out=3))

    def _counts(calls: int, miss: int):
        return ({"gdn_wide": calls}, {"gdn_wide": miss}, {})

    with patch.object(
        gen,
        "_prefill_kernel_counts",
        side_effect=[_counts(0, 0), _counts(1, 1), _counts(1, 1), _counts(2, 1)],
    ):
        sched.step()
        f1: dict[str, Any] = {}
        openai_mod._add_qwen4_prefill_fields(f1, two.metadata)
        assert f1["prefill_total_steps"] == 1
        assert f1["prefill_native_steps"] == 0
        assert f1["decline_counters"] == {"qwen4_prefill_incomplete": 1}
        assert f1["prefill_routes"]["custom_kernel_fallbacks"] == {"gdn_wide": 1}

        for _ in range(10):
            if two.prefill_chunks_run == 2:
                break
            sched.step()
        f2: dict[str, Any] = {}
        openai_mod._add_qwen4_prefill_fields(f2, two.metadata)
        assert two.prefill_chunks_run == 2
        assert f2["prefill_total_steps"] == 2
        assert f2["prefill_native_steps"] == 1
        assert f2["decline_counters"] == {"qwen4_prefill_incomplete": 1}
        assert f2["prefill_routes"]["custom_kernel_fallbacks"] == {"gdn_wide": 1}
        assert f2["prefill_routes"]["custom_kernel_chunks"] == {"gdn_wide": 2}

    assert one.error is None and two.error is None
    for sl in (one, two):
        sched.cancel(sl.request_id)
    sched.step()


def test_r2_p0_completed_ssd_replacement_never_parks_slot_after_worker_wakeup(
    tmp_path: Any,
) -> None:
    """R2 P0: Fast worker completion during replacement submission never leaves slot parked."""
    import inspect
    import sys
    from concurrent.futures import Future

    from mtplx.batching.v3_scheduler import V3RequestSpec, V3ServerSchedulerAdapter
    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from mtplx.cache_state import snapshot_untrimmable_cache_lazy as snapshot_recurrent
    from tests import test_v321_w2a3_native_ar_64lane as ar
    from tests.test_v32_n6_bank_leak_pins_ssd import _sql_total_hits

    fn = ar.test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge
    src = (
        inspect.getsource(fn).split("    # Turn 2:")[0]
        + "    return sched, driver, bank, cow_store, t1_prompts, _spec\n"
    )
    setup_src = src.replace(
        "bank = SessionBank(",
        'bank = SessionBank(cold_tier=cold, execution_profile_digest="cpu", kv_layout="token_major", compute_mode="lossless", ',
    )

    for order in ("fast", "existing_fast", "control"):
        cold = SessionBankColdTier(
            base_dir=tmp_path / f"bank-{order}",
            mode="on",
            max_bytes=128 << 20,
            min_prefix_tokens=256,
        )
        drv = None
        try:
            ns = dict(vars(ar), cold=cold)
            exec(setup_src, ns)
            mx.random.seed(410)
            sched, drv, bank, _cow, prompts, spec = ns[fn.__name__]()
            assert cold.flush(timeout_s=5)
            bank.clear()

            bridge = object.__new__(openai_mod._ServerV3SchedulerHooks)
            bridge.state = drv.state
            bridge.qwen4_coordinator = sched.hooks
            bridge.qwen4_driver = drv
            sched.hooks = bridge

            work: list[Any] = []
            adapter = V3ServerSchedulerAdapter(
                config=sched.config,
                hooks=sched.hooks,
                model_scheduler=types.SimpleNamespace(
                    submit_foreground=lambda fn_cb, **_kw: work.append(fn_cb)
                ),
            )
            adapter.scheduler = sched
            adapter.cow_store = sched.cow_store
            adapter.prefix_waiter = sched.prefix_waiter
            drv.state.v3_scheduler = adapter

            future: Future[Any] = Future()
            active = sched.submit(
                V3RequestSpec(
                    request_id=f"decoder-{order}",
                    prompt_ids=[91] * 10,
                    max_tokens=8,
                    verify_width=1,
                )
            )
            assert sched.step() and active.phase.name == "DECODE_READY"

            sl = sched.submit(
                spec(
                    f"switch-{order}",
                    "agent-0",
                    prompts[0] + tuple(range(1, 169)) + (91,) * 200,
                    out=3,
                ),
                future=future,
            )
            assert sched._admit_waiting() and sl.phase.name == "PREFILLING"
            ident = drv._session_bank_identity(sl)

            # Start and complete the initial 600-token exact prefetch, then publish a
            # newer 768-token checkpoint so preparation replaces it with a partial ticket
            # (or in existing_fast, block the existing exact ticket until yield returns).
            gate = threading.Event()
            if order == "existing_fast":
                orig_lookup = cold.lookup

                def _gated_lookup(*a: Any, **kw: Any) -> Any:
                    assert gate.wait(timeout=5)
                    return orig_lookup(*a, **kw)

                cold.lookup = _gated_lookup
            else:
                gate.set()
            assert drv.maybe_prefetch_ssd(sl)
            old_ticket = drv._ssd_prefetch_inflight[sl.slot_id]
            expected_restored = 600 if order == "existing_fast" else 768
            if order != "existing_fast":
                assert old_ticket.done.wait(5) and old_ticket.result is not None

                c2 = drv.model.make_cache()
                shared = sl.prompt_ids[:768]
                _ = drv.model(mx.array([shared]), cache=c2)
                boundary = snapshot_recurrent(c2)
                new_ids = shared + (42,) * 256
                logits = drv.model(mx.array([new_ids[768:]]), cache=c2)
                bank.checkpoint_budget_bytes = 16 << 20
                entry = bank.put(
                    runtime=drv.state.runtime,
                    token_ids=new_ids,
                    cache=c2,
                    logits=logits[:, -1:, :],
                    hidden=None,
                    gdn_boundaries=[(768, boundary, None)],
                    **ident,
                )
                assert entry is not None and cold.flush(timeout_s=5)
                bank.clear()

            # Force the worker to finish and clear metadata BEFORE
            # _prepare_slot_for_prefill handles the returned _SSD_PREFETCH_PENDING.
            line_no = next(
                n
                for n, line in enumerate(
                    Path(openai_mod.__file__).read_text().splitlines(), 1
                )
                if "if restored is self._SSD_PREFETCH_PENDING:" in line
            )
            observed: list[tuple[str, bool, Any, bool]] = []

            def _local_trace(frame: Any, event: str, _arg: Any) -> Any:
                if event == "line" and frame.f_lineno == line_no:
                    tk = drv._ssd_prefetch_inflight.get(sl.slot_id)
                    if order == "existing_fast" and tk is old_ticket:
                        gate.set()
                        assert tk.done.wait(timeout=5)
                        observed.append(
                            (
                                tk.kind,
                                tk.done.is_set(),
                                sl.metadata.get("_ssd_prefetch_pending"),
                                sl.metadata.get("_ssd_prefetch_deadline_s") is not None,
                            )
                        )
                    elif order == "fast" and tk is not None and tk is not old_ticket and tk.kind == "partial":
                        assert tk.done.wait(timeout=5)
                        observed.append(
                            (
                                tk.kind,
                                tk.done.is_set(),
                                sl.metadata.get("_ssd_prefetch_pending"),
                                sl.metadata.get("_ssd_prefetch_deadline_s") is not None,
                            )
                        )
                return _local_trace

            def _trace(frame: Any, _event: str, _arg: Any) -> Any:
                if frame.f_code is drv._prepare_slot_for_prefill.__code__:
                    return _local_trace
                return None

            if order in ("fast", "existing_fast"):
                sys.settrace(_trace)
            try:
                if order == "existing_fast":
                    # Clear pending flag momentarily so the scheduler enters _prepare_slot_for_prefill
                    # while old_ticket is still in flight, exercising _consume_or_yield_ssd_prefetch.
                    with drv._prefetch_lock:
                        sl.metadata.pop("_ssd_prefetch_pending", None)
                for _ in range(10):
                    moved = sched.step()
                    if (
                        (order == "existing_fast" and observed)
                        or (order != "existing_fast" and drv.ssd_prefetch_started >= 2)
                        or not moved
                    ):
                        break
            finally:
                gate.set()
                sys.settrace(None)

            if order == "fast":
                assert observed == [("partial", True, None, False)]
            elif order == "existing_fast":
                assert observed == [("exact", True, None, False)]
            tk = drv._ssd_prefetch_inflight.get(sl.slot_id)
            if tk is not None:
                assert tk.done.wait(timeout=5)
            drv._ssd_prefetch_executor.shutdown(wait=True)
            assert work, f"expected owner pump wakeup in {order} order"
            while work:
                work.pop(0)()

            assert future.done() and future.result().error is None
            assert active.phase.name == "FINISHED" and sl.phase.name == "FINISHED"
            assert sl.prefix_restored_tokens == expected_restored
            assert (
                bank.ssd_hits,
                cold.stats()["restore_hits"],
                _sql_total_hits(cold),
                drv.ssd_prefetch_hits,
            ) == (1, 1, 1, 1)
            assert len(drv._ssd_prefetch_inflight) == 0
            assert len(bank.protected_donor_keys()) == 0
            assert len(drv._active_donor_holds) == 0
        finally:
            if drv is not None:
                ex = drv._ssd_prefetch_executor
                drv.close_ssd_prefetch()
                if ex is not None:
                    ex.shutdown(wait=True)
            cold.close(flush=True)


def test_r2_p1_multilayer_paged_compaction_releases_each_old_layer_immediately() -> None:
    """R2 P1: Layer-by-layer compaction drops each old layer before compacting the next."""
    import copy
    import inspect
    from dataclasses import replace
    from unittest.mock import patch

    from mtplx.system_memory import SystemMemory
    from tests import test_v321_w2a3_native_ar_64lane as ar

    fn = ar.test_r1_p1_4_honest_admission_pricing_36_to_35_paged_pool_and_padded_ar
    src = inspect.getsource(fn).split("    p35 =")[0] + "    return slots_36, cap, p36, adapter\n"
    src = src.replace("adapter.config, cfg_35b, 32_768,", "adapter.config, cfg_35b, 1_048_576,")
    ns = dict(vars(ar))
    exec(src, ns)
    slots, cap, p36, ad = ns[fn.__name__]()

    try:
        pool = p36.drop_slots(list(range(8)))
        ad.scheduler.qwen4_capacity = cap
        state = types.SimpleNamespace(
            metal_memory_caps={"memory_limit_bytes": 90 * GIB},
            runtime=None,
            sessions=None,
            session_bank=None,
            v3_scheduler=ad,
        )
        drv = openai_mod._Qwen4BatchedExecutionDriver(
            state, types.SimpleNamespace(), types.SimpleNamespace()
        )
        bridge = object.__new__(openai_mod._ServerV3SchedulerHooks)
        bridge.state = state
        bridge.qwen4_driver = drv
        ad.scheduler.hooks = bridge

        new_slot = replace(
            slots[8],
            slot_id=99,
            prompt_ids=(5,) * 16300,
            cow_view=None,
            metadata={},
            reserved_tokens=cap.reserve_rows(16302),
        )
        line = int(90 * GIB * openai_mod._PREFILL_ADMISSION_PRESSURE_FRACTION)
        mem = SystemMemory(
            available_bytes=35 * GIB, total_bytes=128 * GIB, level_percent=30, free_bytes=8 * GIB
        )
        drv._active_cache = [pool]
        proj = ad.scheduler._qwen4_transition_peak_locked(slots[:8], slots[:8] + [new_slot])

        def _clone_layer(idx: int) -> Any:
            q = copy.copy(pool)
            for attr in ("k_pages", "v_pages", "raw_pages", "pooled_pages"):
                setattr(q, attr, getattr(q, attr) + idx + 1)
            mx.eval(q.k_pages, q.v_pages, q.raw_pages, q.pooled_pages)
            return q

        drv._active_cache = [_clone_layer(i) for i in range(10)]
        old_refs = [weakref.ref(e) for e in drv._active_cache]
        assert len({id(r().k_pages) for r in old_refs}) == 10

        reclaim_total, transient_one = drv._reclaimable_paged_pool_bytes()
        compacted_one = pool.nbytes - pool.reclaimable_compact_nbytes
        assert reclaim_total == 10 * pool.reclaimable_compact_nbytes
        assert compacted_one < transient_one < 2 * compacted_one

        # Guard refuses compaction when live room cannot cover gather + pad transient scratch.
        with (
            patch.object(
                openai_mod,
                "_mlx_memory_stats_live",
                return_value={
                    "ok": True,
                    "active_memory_bytes": line - compacted_one,
                    "cache_memory_bytes": 0,
                },
            ),
            patch.object(openai_mod, "_read_system_memory", return_value=mem),
            patch.object(openai_mod, "_release_allocator_pool", return_value=None),
        ):
            assert drv.growth_fits(proj, new_slot) is False
            assert all(e.pool_cap == 2240 for e in drv._active_cache)

        # With transient room for 1 layer, each trim drops the compacted layer's old backing
        # immediately so peak overlap never exceeds 1 layer (old_alive steps 9..0).
        used0 = sum(r().nbytes for r in old_refs)
        trims: list[tuple[int, int, int]] = []

        def _overlap_bytes() -> int:
            live = {
                id(e): e
                for e in [*drv._active_cache, *(r() for r in old_refs)]
                if e is not None
            }
            return sum(e.nbytes for e in live.values()) - used0

        def _live_stats() -> dict[str, Any]:
            return {
                "ok": True,
                "active_memory_bytes": line - transient_one + _overlap_bytes(),
                "cache_memory_bytes": 0,
            }

        def _record_trim() -> None:
            done = sum(e.pool_cap == 512 for e in drv._active_cache)
            alive = sum(r() is not None for r in old_refs)
            trims.append((done, alive, _overlap_bytes()))

        with (
            patch.object(openai_mod, "_mlx_memory_stats_live", side_effect=_live_stats),
            patch.object(openai_mod, "_read_system_memory", return_value=mem),
            patch.object(openai_mod, "_release_allocator_pool", side_effect=_record_trim),
        ):
            drv.growth_fits(proj, new_slot)

        assert len(trims) == 11
        assert trims[0] == (0, 10, 0)
        for step_i in range(1, 11):
            done, alive, extra = trims[step_i]
            assert done == step_i
            assert alive == 10 - step_i
            assert extra == -step_i * pool.reclaimable_compact_nbytes
        assert sum(r() is not None for r in old_refs) == 0
        assert [e.pool_cap for e in drv._active_cache] == [512] * 10
    finally:
        for sl in slots:
            if sl.cow_view is not None:
                sl.cow_view.close()


def test_r2_p1_proactive_ssd_prefetch_protects_ram_donor_and_cleans_up_holds(
    tmp_path: Any,
) -> None:
    """R2 P1: Scheduler-initiated SSD prefetch holds its RAM fallback donor and releases cleanly."""
    import inspect
    from dataclasses import replace

    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from tests import test_v321_w2a3_native_ar_64lane as ar

    fn = ar.test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge
    src = (
        inspect.getsource(fn).split("    # Turn 2:")[0]
        + "    return sched, driver, bank, cow_store, t1_prompts, _spec\n"
    )
    setup_src = src.replace(
        "bank = SessionBank(",
        'bank = SessionBank(cold_tier=cold, execution_profile_digest="cpu", kv_layout="token_major", compute_mode="lossless", ',
    )

    def _run_proactive(mode: str) -> None:
        cold = SessionBankColdTier(
            base_dir=tmp_path / f"bank-{mode}",
            mode="on",
            max_bytes=128 << 20,
            min_prefix_tokens=256,
        )
        owner_tid = threading.get_ident()
        gate = threading.Event()
        drv = None
        try:
            ns = dict(vars(ar), cold=cold)
            exec(setup_src, ns)
            mx.random.seed(410)
            sched, drv, bank, _cow, prompts, spec = ns[fn.__name__]()
            assert cold.flush(timeout_s=5)
            bank.clear()

            calls: list[tuple[str, int, Any]] = []
            orig_lookup = cold.lookup

            def _tracked(*a: Any, **kw: Any) -> Any:
                is_worker = threading.get_ident() != owner_tid
                calls.append(
                    ("worker" if is_worker else "OWNER", len(a[0]), kw.get("preferred_entry_id"))
                )
                if is_worker:
                    assert gate.wait(timeout=5)
                if mode == "fail":
                    raise OSError("simulated SSD failure")
                return orig_lookup(*a, **kw)

            cold.lookup = _tracked
            active_spec = replace(
                spec(f"active-{mode}", "finishing", (73,) * 284, out=3),
                shared_prefix_tokens=None,
            )
            active_spec.metadata["generation_kwargs"].update(
                commit_prompt_prefix_to_bank=False,
                commit_final_state_to_bank=True,
            )
            active = sched.submit(active_spec)
            assert sched.step() and active.phase.name == "DECODE_READY"

            target = sched.submit(
                replace(
                    spec(f"target-{mode}", "agent-0", prompts[0] + (15, 21, 76), out=3),
                    shared_prefix_tokens=None,
                )
            )
            donor = prompts[0][:520]
            ca = drv.model.make_cache()
            logits = drv.model(mx.array([donor]), cache=ca)
            entry = bank.put(
                runtime=drv.state.runtime,
                token_ids=donor,
                cache=ca,
                logits=logits[:, -1:, :],
                hidden=None,
                **dict(drv._session_bank_identity(target), session_id="sibling"),
            )
            assert entry is not None and bank.total_nbytes > 0
            bank.max_bytes = bank.total_nbytes + 1024

            if mode == "submit_error":
                drv._ssd_prefetch_executor = types.SimpleNamespace(
                    submit=lambda _fn: (_ for _ in ()).throw(RuntimeError("submit failed")),
                    shutdown=lambda **_kw: None,
                )
                assert sched.step()
                assert len(bank.protected_donor_keys()) == 0
                assert len(drv._active_donor_holds) == 0
                assert len(drv._ssd_prefetch_inflight) == 0
                return

            # Proactive scheduler prefetch starts ticket AND holds the validated RAM donor.
            assert sched.step()
            tk = drv._ssd_prefetch_inflight[target.slot_id]
            assert tk.kind == "exact" and tk.min_restore == 520
            assert donor in bank.protected_donor_keys()
            assert target.slot_id in drv._active_donor_holds

            # Finishing peer commits 287 tokens into the nearly full bank; donor survives.
            for _ in range(6):
                if active.is_terminal:
                    break
                sched.step()
            assert active.phase.name == "FINISHED" and active.error is None
            assert active.metadata.get("session_final_state_banked_tokens") == 287
            assert donor in bank._entries

            if mode == "cancel":
                assert sched.cancel(target.request_id)
                sched.run_until_idle(max_steps=15)
                assert target.phase.name == "CANCELLED"
                assert len(drv._ssd_prefetch_inflight) == 0
                assert len(bank.protected_donor_keys()) == 0
                assert len(drv._active_donor_holds) == 0
                assert bank.total_nbytes <= bank.max_bytes
                return

            if mode == "expire":
                # Expire the parked ticket deterministically while gate remains closed.
                with drv._prefetch_lock:
                    tk.started_s = time.monotonic() - float(drv._ssd_prefetch_timeout_s) - 1.0
                    target.metadata["_ssd_prefetch_deadline_s"] = time.monotonic() - 1.0
                sched.run_until_idle(max_steps=35)
                assert target.phase.name == "FINISHED" and target.error is None
                assert target.prefix_restored_tokens == 520
                assert target.metadata.get("session_cache_source") == "ram"
                assert drv.ssd_prefetch_timeouts >= 1
                assert len(bank.protected_donor_keys()) == 0
                assert len(drv._active_donor_holds) == 0
                assert bank.total_nbytes <= bank.max_bytes
                return

            gate.set()
            assert tk.done.wait(5)
            sched.run_until_idle(max_steps=35)
            assert target.phase.name == "FINISHED" and target.error is None
            assert len(calls) == 1 and calls[0][0] == "worker"
            assert len(bank.protected_donor_keys()) == 0
            assert len(drv._active_donor_holds) == 0
            assert bank.total_nbytes <= bank.max_bytes
            if mode == "fail":
                assert target.prefix_restored_tokens == 520
                assert target.metadata.get("session_cache_source") == "ram"
                assert bank.ssd_hits == 0
            else:
                assert target.prefix_restored_tokens == 600
                assert target.metadata.get("session_cache_source") == "ssd"
                assert bank.ssd_hits == 1
        finally:
            gate.set()
            if drv is not None:
                ex = drv._ssd_prefetch_executor
                drv.close_ssd_prefetch()
                if ex is not None:
                    ex.shutdown(wait=True)
            cold.close(flush=True)

    for mode in ("fail", "success", "cancel", "expire", "submit_error"):
        _run_proactive(mode)


def test_r2_post_cancel_prefill_progress_callback_suppressed_in_bridge() -> None:
    """R2 cleanup: Server bridge suppresses prefill_callback for cancelled packed prefill rows."""
    from concurrent.futures import ThreadPoolExecutor

    def _run_arm(arm: str) -> list[list[int]]:
        sched, drv, bank, cow_store, shared, spec = _build_r1_cow_scheduler_fixture(packed=True)
        seed = sched.submit(spec("seed", "seed", shared + (87, 92), out=1))
        sched.run_until_idle(max_steps=50)
        assert seed.error is None and cow_store.stats()["checkpoints"]
        bank.clear()

        bridge = object.__new__(openai_mod._ServerV3SchedulerHooks)
        bridge.state = drv.state
        bridge.qwen4_coordinator = sched.hooks
        bridge.qwen4_driver = drv
        sched.hooks = bridge

        ids = [shared + (10 + i,) * 8 for i in range(4)]
        slots = [sched.submit(spec(f"p{i}", f"ag{i}", p, out=3)) for i, p in enumerate(ids)]
        victim = slots[1]
        orig_fwd = drv.model.forward_packed_prefill

        def _tracked(*a: Any, **kw: Any) -> Any:
            res = orig_fwd(*a, **kw)
            if arm == "thread":
                with ThreadPoolExecutor(1) as ex:
                    assert ex.submit(sched.cancel, victim.request_id).result(2)
            elif arm == "event":
                victim.cancel_event.set()
            return res

        drv.model.forward_packed_prefill = _tracked
        progress: list[tuple[str, int, bool]] = []
        victim.metadata["prefill_callback"] = lambda row: progress.append(
            (str(row["phase"]), int(row["chunk_size"]), victim.cancel_event.is_set())
        )
        if arm == "callback":
            victim.metadata["token_callback"] = lambda _toks: (_ for _ in ()).throw(
                openai_mod._StreamCancelled()
            )

        sched.run_until_idle(max_steps=100)
        assert drv.packed_prefill_batches >= 1 and all(sl.error is None for sl in slots)
        if arm == "control":
            assert progress == [("completed", 8, False)]
        else:
            assert progress == [], f"arm {arm} leaked progress callback: {progress}"
        return [sl.emitted_tokens for sl in slots if sl is not victim]

    base = _run_arm("control")
    for arm in ("thread", "event", "callback"):
        assert _run_arm(arm) == base


def test_w2a4_ssd_prefetch_worker_pins_codec_ops_to_cpu_stream(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 fix: SSD prefetch workers pin every codec op and sync to mx.cpu without mutating global device."""
    import collections
    import inspect

    from mtplx.cache_bank import codec as codec_mod
    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from tests import test_v321_w2a3_native_ar_64lane as ar
    from tests.test_v32_n6_bank_leak_pins_ssd import CacheSnapshot

    fn = ar.test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge
    src = (
        inspect.getsource(fn).split("    # Turn 2:")[0]
        + "    return sched, driver, bank, cow_store, t1_prompts, _spec\n"
    )
    setup_src = src.replace(
        "bank = SessionBank(",
        'bank = SessionBank(cold_tier=cold, execution_profile_digest="cpu", kv_layout="token_major", compute_mode="lossless", ',
    )
    cold = SessionBankColdTier(
        base_dir=tmp_path / "bank",
        mode="on",
        max_bytes=128 << 20,
        min_prefix_tokens=256,
    )
    drv = None
    initial_device = mx.default_device()
    phase = "setup"
    record_owner = False
    op_records: dict[str, list[tuple[str, Any, str]]] = collections.defaultdict(list)
    forbidden_calls: list[tuple[str, str]] = []
    implicit_slice_hits: list[tuple[str, int, str]] = []
    codec_src_lines = inspect.getsourcelines(codec_mod)[0]
    codec_slice_linenos = {
        idx
        for idx, line in enumerate(codec_src_lines, 1)
        if "arr[tuple(slices)]" in line or "flat[offset : offset + count]" in line
    }
    assert len(codec_slice_linenos) == 2

    def _should_record() -> bool:
        return record_owner or threading.current_thread().name.startswith("mtplx-ssd-prefetch")

    def _wrap_stream_kw_op(name: str, orig: Any) -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if _should_record():
                assert mx.default_device() == initial_device
                op_records[phase].append(
                    (name, kwargs.get("stream"), threading.current_thread().name)
                )
            return orig(*args, **kwargs)

        return _wrapped

    orig_sync = mx.synchronize

    def _wrapped_sync(*args: Any, **kwargs: Any) -> Any:
        if _should_record():
            assert mx.default_device() == initial_device
            stream_arg = args[0] if args else kwargs.get("stream")
            op_records[phase].append(
                ("synchronize", stream_arg, threading.current_thread().name)
            )
        return orig_sync(*args, **kwargs)

    def _forbid(name: str) -> Any:
        def _fail(*_args: Any, **_kwargs: Any) -> Any:
            forbidden_calls.append((name, threading.current_thread().name))
            raise AssertionError(f"forbidden global stream/device call {name}")

        return _fail

    with monkeypatch.context() as mp:
        for op_name in ("concatenate", "reshape", "view", "split", "zeros"):
            mp.setattr(mx, op_name, _wrap_stream_kw_op(op_name, getattr(mx, op_name)))
        mp.setattr(mx, "synchronize", _wrapped_sync)
        for bad_name in ("stream", "set_default_device", "set_default_stream"):
            mp.setattr(mx, bad_name, _forbid(bad_name))

        def _worker_trace(frame: Any, event: str, _arg: Any) -> Any:
            if not threading.current_thread().name.startswith("mtplx-ssd-prefetch"):
                return None
            if (
                event == "line"
                and frame.f_code.co_filename == codec_mod.__file__
                and frame.f_lineno in codec_slice_linenos
            ):
                implicit_slice_hits.append((phase, frame.f_lineno, threading.current_thread().name))
            return _worker_trace

        threading.settrace(_worker_trace)
        try:
            ns = dict(vars(ar), cold=cold)
            exec(setup_src, ns)
            mx.random.seed(410)
            sched, drv, bank, _cow, prompts, spec = ns[fn.__name__]()
            assert cold.flush(timeout_s=5)
            bank.clear()

            sl = sched.submit(
                spec("cpu-s0", "agent-0", prompts[0] + tuple(range(1, 169)) + (91,) * 200, out=8)
            )
            sl.slot_id = 31
            st = Qwen4SlotExecutionState(
                slot_id=sl.slot_id, request_id=sl.request_id, prompt_len=sl.prompt_len
            )
            ident = drv._session_bank_identity(sl)

            # 1. Exact 600-token worker restore.
            phase = "exact_600"
            assert drv.maybe_prefetch_ssd(sl)
            exact_ticket = drv._ssd_prefetch_inflight[sl.slot_id]
            assert exact_ticket.done.wait(5)
            assert exact_ticket.error is None and exact_ticket.result is not None
            assert len(exact_ticket.result.token_ids) == 600

            # 2. Flush a 768-token recurrent boundary and verify partial worker restore.
            phase = "flush_768"
            c2 = drv.model.make_cache()
            shared_768 = sl.prompt_ids[:768]
            _ = drv.model(mx.array([shared_768]), cache=c2)
            boundary = CacheSnapshot(states=(None, tuple(c2[1].state)), meta_states=(None, None))
            new_ids = shared_768 + (42,) * 256
            logits = drv.model(mx.array([new_ids[768:]]), cache=c2)
            bank.checkpoint_budget_bytes = 16 << 20
            entry = bank.put(
                runtime=drv.state.runtime,
                token_ids=new_ids,
                cache=c2,
                logits=logits[:, -1:, :],
                hidden=None,
                gdn_boundaries=[(768, boundary, None)],
                **ident,
            )
            assert entry is not None and cold.flush(timeout_s=5)
            bank.clear()

            phase = "partial_768"
            res1, n1 = drv._restore_v3_best_prefix(
                slot=sl,
                slot_state=st,
                runtime=drv.state.runtime,
                keys=sl.prompt_ids,
                bank=bank,
                slot_has_mtp=False,
                identity=ident,
                allow_async_ssd=True,
            )
            assert res1 is drv._SSD_PREFETCH_PENDING and n1 == 0
            partial_ticket = drv._ssd_prefetch_inflight[sl.slot_id]
            assert partial_ticket.kind == "partial" and partial_ticket.done.wait(5)
            assert partial_ticket.error is None and partial_ticket.result is not None
            res2, n2 = drv._restore_v3_best_prefix(
                slot=sl,
                slot_state=st,
                runtime=drv.state.runtime,
                keys=sl.prompt_ids,
                bank=bank,
                slot_has_mtp=False,
                identity=ident,
                allow_async_ssd=True,
            )
            assert res2 is not None and n2 == 768

            for restore_phase in ("exact_600", "partial_768"):
                recs = op_records[restore_phase]
                counts = collections.Counter(name for name, _, _ in recs)
                for required_op in ("concatenate", "synchronize", "reshape", "view", "split"):
                    assert counts[required_op] > 0, (restore_phase, counts)
                unpinned = [r for r in recs if r[1] != mx.cpu]
                assert unpinned == [], f"{restore_phase} emitted unpinned ops: {unpinned}"

            # 3. Direct codec prefix trim + seq_axis tensor slice + empty zeros on mx.cpu vs default.
            bf16_blocks = mx.random.normal((1, 2, 768, 8)).astype(mx.bfloat16)
            seq_tensor = mx.random.normal((1, 16, 4)).astype(mx.bfloat16)
            mx.eval(bf16_blocks, seq_tensor)
            enc = codec_mod.encode_payload(
                cache_snapshot=CacheSnapshot(states=((bf16_blocks,),), meta_states=(None,)),
                logits=mx.zeros((1, 4), dtype=mx.float32),
                hidden=None,
                mtp_history_snapshot=None,
                block_size=256,
            )
            seq_raw = bytes(memoryview(seq_tensor))
            enc.tensors["seq_leaf"] = seq_raw
            enc.spec["cache_snapshot"]["states"]["items"].append(
                {
                    "kind": "tensor",
                    "name": "seq_leaf",
                    "dtype": "bfloat16",
                    "shape": [1, 16, 4],
                    "nbytes": len(seq_raw),
                    "seq_axis": 1,
                }
            )
            enc.spec["cache_snapshot"]["meta_states"]["items"].append({"kind": "none"})

            phase = "codec_cpu_edge"
            record_owner = True
            dec_trim_cpu = codec_mod.decode_payload_prefix(
                enc.spec, enc.tensors.__getitem__, cache_prefix_len=600, stream=mx.cpu
            )
            dec_short_cpu = codec_mod.decode_payload_prefix(
                enc.spec, enc.tensors.__getitem__, cache_prefix_len=7, stream=mx.cpu
            )
            dec_zero_cpu = codec_mod.decode_payload_prefix(
                enc.spec, enc.tensors.__getitem__, cache_prefix_len=0, stream=mx.cpu
            )
            record_owner = False

            edge_recs = op_records["codec_cpu_edge"]
            edge_counts = collections.Counter(name for name, _, _ in edge_recs)
            for required_op in ("concatenate", "synchronize", "reshape", "view", "split", "zeros"):
                assert edge_counts[required_op] > 0, edge_counts
            assert [r for r in edge_recs if r[1] != mx.cpu] == []

            # Default (owner-thread, stream=None) decode stays unpinned and matches bit-for-bit.
            phase = "codec_owner_default"
            record_owner = True
            dec_trim_owner = codec_mod.decode_payload_prefix(
                enc.spec, enc.tensors.__getitem__, cache_prefix_len=600
            )
            dec_short_owner = codec_mod.decode_payload_prefix(
                enc.spec, enc.tensors.__getitem__, cache_prefix_len=7
            )
            dec_zero_owner = codec_mod.decode_payload_prefix(
                enc.spec, enc.tensors.__getitem__, cache_prefix_len=0
            )
            record_owner = False

            owner_recs = op_records["codec_owner_default"]
            assert any(r[0] == "concatenate" and r[1] is None for r in owner_recs)
            assert any(r[0] == "synchronize" and r[1] is None for r in owner_recs)
            assert dec_trim_cpu.cache_snapshot.states[0][0].shape == (1, 2, 600, 8)
            assert dec_short_cpu.cache_snapshot.states[0][0].shape == (1, 2, 7, 8)
            assert dec_short_cpu.cache_snapshot.states[1].shape == (1, 7, 4)
            assert dec_zero_cpu.cache_snapshot.states[0][0].shape == (1, 2, 0, 8)
            assert dec_zero_cpu.cache_snapshot.states[1].shape == (1, 0, 4)
            for lhs, rhs in (
                (dec_trim_cpu.cache_snapshot.states[0][0], dec_trim_owner.cache_snapshot.states[0][0]),
                (dec_short_cpu.cache_snapshot.states[0][0], dec_short_owner.cache_snapshot.states[0][0]),
                (dec_short_cpu.cache_snapshot.states[1], dec_short_owner.cache_snapshot.states[1]),
            ):
                assert mx.array_equal(
                    mx.view(lhs, mx.uint16, stream=mx.cpu),
                    mx.view(rhs, mx.uint16, stream=mx.cpu),
                ).item()

            assert forbidden_calls == []
            assert implicit_slice_hits == []
            assert mx.default_device() == initial_device
        finally:
            threading.settrace(None)
            if drv is not None:
                ex = drv._ssd_prefetch_executor
                drv.close_ssd_prefetch()
                if ex is not None:
                    ex.shutdown(wait=True)
            cold.close(flush=True)
