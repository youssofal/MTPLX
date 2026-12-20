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
    assert 512 <= cont_batch.total_token_budget <= 2048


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
    state = types.SimpleNamespace()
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

    # Simulate bank currently holding 10 GiB -> effective_max_bytes trims to 6 GiB!
    monkeypatch.setattr(SessionBank, "total_nbytes", property(lambda _self: 10 * GIB))
    assert bank.effective_max_bytes() <= 6 * GIB

    # When OS available RAM recovers to 45 GiB, effective_max_bytes restores cleanly.
    fake_avail["bytes"] = 45 * GIB
    assert bank.effective_max_bytes() == 20 * GIB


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
