"""CPU-only unit tests for block-drafter memory lease, prefill sizing, head reuse, and weight slicing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

import mtplx.block_draft as bd_pkg
import mtplx.block_draft.serve_loop as serve_loop
import mtplx.generation as gen
from mtplx.block_draft.model import BlockDrafter, TargetHead, save_block_drafter
from mtplx.block_draft.quantize import quantize_block_drafter
from mtplx.block_draft.runtime import FastBlockDrafterRuntime, _slice_linear_projection
from mtplx.block_draft.spec import BlockDrafterSpec, LayerAttention, ProposalHead
from mtplx.graphbank import TensorOffsetQSACache
from mtplx.models.qwen4_exp import QSACache, qsa_rows_target_value
from mtplx.sampling import SamplerConfig
from mtplx.session_bank import SessionBank


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _TinyRecurrentCache:
    """Minimal untrimmable recurrent cache entry compatible with SessionBank."""

    def __init__(self, marker: float = 0.0, size: int = 8) -> None:
        self._state = [
            mx.full((1, size), marker, dtype=mx.float32),
            mx.full((1, 2, size), marker + 1.0, dtype=mx.float32),
        ]
        mx.eval(*self._state)

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, value) -> None:
        self._state = list(value)


def _make_qsa_hybrid_cache(offset: int, *, capacity: int = 16, ratio: int = 4) -> list[Any]:
    qsa = QSACache(ratio)
    qsa.kv.step = 4
    qsa.kv.keys = mx.zeros((1, 1, capacity, 8), dtype=mx.bfloat16)
    qsa.kv.values = mx.zeros((1, 1, capacity, 8), dtype=mx.bfloat16)
    qsa.kv.offset = int(offset)
    qsa.raw_keys = mx.zeros((1, capacity, 8), dtype=mx.bfloat16)
    qsa.pooled = mx.zeros((1, capacity // ratio, 8), dtype=mx.bfloat16)
    qsa.pooled_len = int(offset) // ratio
    mx.eval(qsa.kv.keys, qsa.kv.values, qsa.raw_keys, qsa.pooled)
    rec = _TinyRecurrentCache(marker=float(offset))
    return [qsa, rec]


def _make_room(qsa: QSACache, rows: int) -> None:
    """Room for ``rows``, as the writes of a real turn make it: a restored chat brings its own rows and no spare ones."""

    def longer(leaf: mx.array, axis: int, size: int) -> mx.array:
        shape = list(leaf.shape)
        shape[axis] = max(0, size - shape[axis])
        return mx.concatenate([leaf, mx.zeros(shape, leaf.dtype)], axis=axis)

    qsa.kv.keys, qsa.kv.values = longer(qsa.kv.keys, 2, rows), longer(qsa.kv.values, 2, rows)
    qsa.raw_keys, qsa.pooled = longer(qsa.raw_keys, 1, rows), longer(qsa.pooled, 1, rows // qsa.ratio)


def _make_fake_bd_result(
    prompt_len: int,
    *,
    tokens: list[int] | None = None,
    finish_reason: str = "length",
    extra: dict[str, Any] | None = None,
) -> SimpleNamespace:
    toks = [99] if tokens is None else list(tokens)
    return SimpleNamespace(
        tokens=toks,
        text="ok",
        prompt_tokens=int(prompt_len),
        generated_tokens=len(toks),
        prefill_s=0.001,
        decode_s=0.001,
        total_s=0.002,
        rounds=1 if toks else 0,
        accepted_drafts=0,
        propose_s=0.0,
        verify_s=0.0,
        commit_s=0.0,
        block_size=4,
        head="independent",
        quant_bits=4,
        tokens_per_round=1.0 if toks else 0.0,
        accepted_per_round=0.0,
        propose_ms_per_round=0.0,
        verify_ms_per_round=0.0,
        commit_ms_per_round=0.0,
        native_propose_rounds=0,
        compiled_propose_rounds=0,
        eager_propose_rounds=0,
        native_verify_rounds=0,
        compiled_verify_rounds=0,
        eager_verify_rounds=1 if toks else 0,
        extra=dict(extra or {}),
        exactness_class="lossless",
        vision_active=False,
        rope_delta=0,
        ttft_s=0.001,
        smode_receipt=None,
        finish_reason=finish_reason,
    )


def _make_stub_runtime(*, one_copy: bool, mtp_enabled: bool = True):
    return SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=mtp_enabled,
        model_path="/fake/qwen4",
        backend_id="qwen4",
        diagnostic_counters={},
        qwen4_fixed_m4_compiled_verify=one_copy,
        one_copy_store=one_copy,
        make_cache=lambda: _make_qsa_hybrid_cache(0),
    )


def _make_tiny_drafter(
    *,
    quantize_bits: int | None = 4,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    num_layers: int = 2,
    vocab_size: int = 64,
    seed: int = 17,
) -> BlockDrafter:
    mx.random.seed(seed)
    spec = BlockDrafterSpec(
        head=ProposalHead.INDEPENDENT,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        target_layers=4,
        tap_layers=(0, 2),
        block_size=4,
        mask_token_id=0,
        vocab_size=vocab_size,
        layers=tuple(LayerAttention(window=16, causal=True) for _ in range(num_layers)),
        candidates=4,
    )
    drafter = BlockDrafter(spec)
    mx.eval(drafter.parameters())
    if quantize_bits is not None:
        quantize_block_drafter(
            drafter,
            bits=quantize_bits,
            group_size=64,
            quantize_selector=False,
        )
        mx.eval(drafter.parameters())
    return drafter


def test_fix1_one_copy_prompt_lease_and_non_one_copy_fallback(monkeypatch: pytest.MonkeyPatch):
    """Cold turn uses keep_live_ref=True via prompt_lease_fields when one_copy_store(rt) is True,
    reuses the single prompt-end recurrent snapshot, and preserves keep_live_ref=False otherwise."""

    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL", "1")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _p: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _r, p: SimpleNamespace(path=p))

    for one_copy in (True, False):
        put_calls: list[dict[str, Any]] = []
        prompt_cache = _make_qsa_hybrid_cache(8, capacity=16)

        class _FakeBank:
            checkpoint_budget_bytes = None

            def restore(self, *a, **kw):
                return None

            def put(self, **kw):
                put_calls.append(kw)
                return SimpleNamespace(prefix_len=len(kw["token_ids"]))

        def _fake_gbd(rt, prompt_ids, *, on_prompt_prefilled=None, final_state_out=None, **kw):
            assert on_prompt_prefilled is not None
            logits = mx.zeros((1, 16), dtype=mx.bfloat16)
            on_prompt_prefilled(prompt_cache, logits)
            if final_state_out is not None:
                final_state_out["trunk_cache"] = prompt_cache
                final_state_out["logits"] = logits
            return _make_fake_bd_result(len(prompt_ids), tokens=[42])

        monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_gbd)
        rt = _make_stub_runtime(one_copy=one_copy)
        out = gen._maybe_generate_block_draft(
            rt,
            list(range(1, 9)),
            mode="mtp",
            sampler=SamplerConfig(temperature=0.0),
            max_tokens=4,
            seed=0,
            stop_token_ids=set(),
            token_callback=None,
            prefill_callback=None,
            vision_splice=None,
            smode_session=None,
            constraint=None,
            first_token_logprobs_top_k=None,
            session_bank=_FakeBank(),
            session_id="sess-one-copy",
            session_template_hash="tmpl",
            session_policy_fingerprint="fp",
            commit_prompt_state_to_bank=True,
            capture_final_state=True,
            speculation_mode="block-drafter",
        )
        assert out is not None
        assert len(put_calls) == 1
        assert put_calls[0]["keep_live_ref"] is one_copy
        assert put_calls[0]["cache"] is prompt_cache
        bounds = put_calls[0]["gdn_boundaries"]
        assert any(int(r[0]) == 8 for r in bounds)
        assert out.final_state is not None
        final_bounds = out.final_state.prompt_gdn_boundaries
        assert any(int(r[0]) == 8 for r in final_bounds)
        if one_copy:
            assert put_calls[0]["resumed_at"] == 0
            # Verify prompt-end snapshot object was reused rather than cloned twice.
            put_end = next(r for r in bounds if int(r[0]) == 8)
            final_end = next(r for r in final_bounds if int(r[0]) == 8)
            assert put_end[1] is final_end[1]


@pytest.mark.parametrize("digests", [(7,), None], ids=["known picture", "picture without a key"])
def test_a_prompt_with_a_picture_keeps_a_place_for_its_rules_and_tools(monkeypatch: pytest.MonkeyPatch, digests):
    """The places to keep are planned with the end of the system prompt, as for text. The read itself is cut nowhere. A
    picture that cannot be told from others keeps none and is answered like any other."""
    from mtplx.vision.splice import VisionSplice

    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _p: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _r, p: SimpleNamespace(path=p))
    monkeypatch.setattr(gen, "_chatml_system_markers", lambda _rt: (1, (2,)))
    sinks = []

    def read(rt, prompt_ids, *, gdn_boundary_sink=None, gdn_boundary_edges=(), **_kw):
        sinks.append((gdn_boundary_sink, tuple(gdn_boundary_edges)))
        return _make_fake_bd_result(len(prompt_ids), tokens=[42])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", read)
    prompt = [1, 2, *[3] * 2_998, 1, 4, 5, *[99] * 6, 7, 8]
    gen._maybe_generate_block_draft(
        _make_stub_runtime(one_copy=True), prompt, mode="mtp", sampler=SamplerConfig(temperature=0.0), max_tokens=4, seed=0,
        stop_token_ids=set(), token_callback=None, prefill_callback=None, smode_session=None, constraint=None,
        vision_splice=VisionSplice(image_pad_token_id=99, embeddings=mx.ones((6, 8)), image_digests=digests, pad_counts=(6,)),
        first_token_logprobs_top_k=None, session_bank=SessionBank(max_entries=2), session_id="one",
        commit_prompt_state_to_bank=True, capture_final_state=True, speculation_mode="block-drafter",
    )
    [(sink, edges)] = sinks
    assert edges == ()
    if digests is None:
        assert sink is None
    else:
        assert sink.plan.system_end == 3_000 and sink.plan.image_spans == ((3_003, 3_009),)
        assert not sink.cuts_forwards


def test_fix1_warm_short_suffix_re_banks_one_copy_lease_and_supersedes(
    monkeypatch: pytest.MonkeyPatch,
):
    """Real SessionBank multi-turn flow (incl. B3 regression coverage):
    - Turn 1 cold stores a live_ref_only one-copy prompt lease (no snapshot views),
      then postcommit final lease supersedes it and inherits boundary_logits.
    - Turn 2 warm short-suffix (< min_suffix=1024) re-banks a one-copy prompt lease
      once (live_ref_only, zero extra KV copy, carrying lease_point), supersedes the
      consumed shell leaving 1 resident entry, and postcommit supersedes cleanly.
    - Turn 3 warm cancelled turn mid-prefill returns its consumed lease via lease_back.
    - Turn 4 warm long-suffix (>= min_suffix) stores a one-copy prompt lease with lease_point.
    - Turn 5 zero-suffix identical retry re-banks its consumed lease without duplicating
      the prompt-end anchor or re-cloning the cached ring.
    - Non-lease warm clone turn (< min_suffix) still skips prompt-only snapshot put.
    """

    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL", "1")
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "1024")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _p: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _r, p: SimpleNamespace(path=p))

    bank = SessionBank(max_entries=8, max_bytes=128 * 1024 * 1024, per_session_max_bytes=64 * 1024 * 1024)
    rt = _make_stub_runtime(one_copy=True)
    ring_clones: list[int] = []

    class _FakeRing:
        def clone(self):
            ring_clones.append(1)
            return SimpleNamespace(end=0, clone=self.clone)

    common = dict(
        mode="mtp",
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=4,
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=bank,
        session_id="sess-pi",
        session_restore_mode="reference_lease",
        session_template_hash="tmpl",
        session_policy_fingerprint=None,
        commit_prompt_state_to_bank=True,
        capture_final_state=True,
        speculation_mode="block-drafter",
    )

    # Turn 1: cold 8-token prompt -> prompt lease stored (live_ref_only, cache_snapshot is None).
    t1_prompt = list(range(10, 18))
    live_cache = _make_qsa_hybrid_cache(8, capacity=64)
    orig_keys_buf = live_cache[0].kv.keys
    t1_prompt_logits = mx.ones((1, 16), dtype=mx.bfloat16)
    t1_final_logits = mx.full((1, 16), 2.0, dtype=mx.bfloat16)

    def _gbd_t1(rt_, prompt_ids, *, on_prompt_prefilled=None, on_prompt_ring_ready=None, final_state_out=None, **kw):
        assert on_prompt_prefilled is not None
        assert on_prompt_ring_ready is not None
        on_prompt_prefilled(live_cache, t1_prompt_logits)
        on_prompt_ring_ready(_FakeRing())
        # Verify the bank holds a one-copy lease with zero lazy snapshot views.
        assert len(bank._entries) == 1
        prompt_entry = next(iter(bank._entries.values()))
        assert prompt_entry.live_ref_only is True
        assert all(s is None for s in prompt_entry.cache_snapshot.states)
        assert prompt_entry.cache_ref is live_cache
        # Simulate decoding 2 tokens into the same cache buffers in place.
        live_cache[0].kv.offset = 10
        live_cache[0].pooled_len = 2
        final_state_out["trunk_cache"] = live_cache
        final_state_out["logits"] = t1_final_logits
        return _make_fake_bd_result(len(prompt_ids), tokens=[101, 102])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _gbd_t1)
    out1 = gen._maybe_generate_block_draft(rt, t1_prompt, **common)
    assert out1 is not None and out1.final_state is not None
    assert len(ring_clones) == 1

    # Simulate postcommit storing generation_final_live using the same live_cache object.
    t1_full = t1_prompt + [101, 102]
    final1 = bank.put(
        runtime=rt,
        token_ids=t1_full,
        cache=out1.final_state.final_trunk_cache,
        logits=out1.final_state.final_logits,
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="sess-pi",
        template_hash="tmpl",
        mtp_history_policy=out1.final_state.mtp_history_policy,
        policy_fingerprint=None,
        snapshot_epoch=len(t1_full),
        gdn_boundaries=list(out1.final_state.prompt_gdn_boundaries),
    )
    assert final1 is not None
    assert len(bank._entries) == 1
    assert bank.lease_handoffs >= 1
    assert final1.boundary_logits is not None
    assert final1.boundary_logits[0] == len(t1_prompt)

    # Turn 2: warm short-suffix (+4 tokens < 1024) re-banks the consumed one-copy
    # lease once (zero KV copy, supersedes consumed shell -> 1 entry) so the
    # conversation stays restorable even if postcommit is skipped.
    t2_prompt = t1_full + [201, 202, 203, 204]
    put_spy_count = 0
    orig_put = bank.put

    def _spy_put(**kw):
        nonlocal put_spy_count
        put_spy_count += 1
        return orig_put(**kw)

    monkeypatch.setattr(bank, "put", _spy_put)

    def _gbd_t2(
        rt_,
        prompt_ids,
        *,
        restored_cache=None,
        restored_length=0,
        on_prompt_prefilled=None,
        on_prompt_ring_ready=None,
        final_state_out=None,
        **kw,
    ):
        assert restored_cache is live_cache
        assert restored_length == len(t1_full)
        assert on_prompt_ring_ready is not None
        assert on_prompt_prefilled is not None
        restored_cache[0].kv.offset = len(prompt_ids)
        on_prompt_prefilled(restored_cache, mx.ones((1, 16), dtype=mx.bfloat16))
        on_prompt_ring_ready(_FakeRing())
        assert put_spy_count == 1
        assert len(bank._entries) == 1
        e2 = next(iter(bank._entries.values()))
        assert e2.prefix_len == len(prompt_ids)
        assert e2.live_ref_only is True
        assert e2.cache_ref is live_cache
        assert e2.cache_ref[0].kv.keys is orig_keys_buf
        assert all(s is None for s in e2.cache_snapshot.states)
        pos2 = {int(r[0]) for r in e2.gdn_boundaries}
        assert len(t1_full) in pos2
        assert len(prompt_ids) in pos2
        restored_cache[0].kv.offset = len(prompt_ids) + 1
        final_state_out["trunk_cache"] = restored_cache
        final_state_out["logits"] = mx.ones((1, 16), dtype=mx.bfloat16)
        return _make_fake_bd_result(len(prompt_ids), tokens=[205])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _gbd_t2)
    out2 = gen._maybe_generate_block_draft(rt, t2_prompt, **common)
    assert out2 is not None and out2.final_state is not None
    assert put_spy_count == 1
    assert len(ring_clones) == 2
    assert any(int(r[0]) == len(t2_prompt) for r in out2.final_state.prompt_gdn_boundaries)

    monkeypatch.setattr(bank, "put", orig_put)
    handoffs_before_t2_final = bank.lease_handoffs
    t2_full = t2_prompt + [205]
    final2 = bank.put(
        runtime=rt,
        token_ids=t2_full,
        cache=out2.final_state.final_trunk_cache,
        logits=out2.final_state.final_logits,
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="sess-pi",
        template_hash="tmpl",
        mtp_history_policy=out2.final_state.mtp_history_policy,
        policy_fingerprint=None,
        snapshot_epoch=len(t2_full),
        gdn_boundaries=list(out2.final_state.prompt_gdn_boundaries),
    )
    assert final2 is not None
    assert len(bank._entries) == 1
    assert bank.lease_handoffs > handoffs_before_t2_final
    assert final2.cache_ref is live_cache
    assert final2.cache_ref[0].kv.keys is orig_keys_buf
    assert final2.boundary_logits is not None
    assert final2.boundary_logits[0] == len(t2_prompt)

    # Turn 3: warm short-suffix cancelled mid-prefill -> lease_back returns lease at t2_full.
    t3_prompt = t2_full + [301, 302, 303]

    def _gbd_t3_cancel(rt_, prompt_ids, *, restored_cache=None, restored_length=0, **kw):
        assert restored_cache is live_cache
        assert restored_length == len(t2_full)
        restored_cache[0].kv.offset = len(t2_full) + 1
        return _make_fake_bd_result(
            len(prompt_ids),
            tokens=[],
            finish_reason="cancelled",
            extra={"prefill_cancelled": True, "prefill_tokens_completed": len(t2_full) + 1},
        )

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _gbd_t3_cancel)
    out3 = gen._maybe_generate_block_draft(rt, t3_prompt, **common)
    assert out3 is not None
    assert len(bank._entries) == 1
    returned_entry = next(iter(bank._entries.values()))
    assert returned_entry.prefix_len == len(t2_full)
    assert returned_entry.live_ref_only is True
    assert returned_entry.cache_ref is live_cache

    # Turn 3b: non-cancelled normal return when prompt snapshot was NOT stored
    # (e.g. max_tokens=0 skipping prefill hook) STILL returns the consumed lease.
    def _gbd_t3b_no_prompt_put(rt_, prompt_ids, *, restored_cache=None, restored_length=0, **kw):
        assert restored_cache is live_cache
        assert restored_length == len(t2_full)
        return _make_fake_bd_result(len(prompt_ids), tokens=[], finish_reason="length")

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _gbd_t3b_no_prompt_put)
    out3b = gen._maybe_generate_block_draft(rt, t3_prompt, **{**common, "max_tokens": 0})
    assert out3b is not None
    assert len(bank._entries) == 1
    returned_3b = next(iter(bank._entries.values()))
    assert returned_3b.prefix_len == len(t2_full)
    assert returned_3b.cache_ref is live_cache

    # Turn 4: warm long-suffix (>= min_suffix=4) stores a one-copy prompt lease carrying lease_point.
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "4")
    t4_prompt = t2_full + [401, 402, 403, 404, 405]

    def _gbd_t4(
        rt_,
        prompt_ids,
        *,
        restored_cache=None,
        restored_length=0,
        on_prompt_prefilled=None,
        on_prompt_ring_ready=None,
        final_state_out=None,
        **kw,
    ):
        assert restored_length == len(t2_full)
        restored_cache[0].kv.offset = len(prompt_ids)
        on_prompt_prefilled(restored_cache, mx.ones((1, 16), dtype=mx.bfloat16))
        if on_prompt_ring_ready is not None:
            on_prompt_ring_ready(_FakeRing())
        assert len(bank._entries) == 1
        e = next(iter(bank._entries.values()))
        assert e.prefix_len == len(prompt_ids)
        assert e.live_ref_only is True
        assert all(s is None for s in e.cache_snapshot.states)
        positions = {int(r[0]) for r in e.gdn_boundaries}
        assert len(t2_full) in positions
        assert len(prompt_ids) in positions
        final_state_out["trunk_cache"] = restored_cache
        final_state_out["logits"] = mx.ones((1, 16), dtype=mx.bfloat16)
        return _make_fake_bd_result(len(prompt_ids), tokens=[406])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _gbd_t4)
    out4 = gen._maybe_generate_block_draft(rt, t4_prompt, **common)
    assert out4 is not None

    # Turn 5: zero-suffix identical retry on the Turn-4 prompt lease re-banks
    # the lease without duplicating the prompt-end anchor or re-cloning the ring.
    clones_before_t5 = len(ring_clones)

    def _gbd_t5_zero_suffix(
        rt_,
        prompt_ids,
        *,
        restored_cache=None,
        restored_length=0,
        on_prompt_prefilled=None,
        on_prompt_ring_ready=None,
        final_state_out=None,
        **kw,
    ):
        assert restored_cache is live_cache
        assert restored_length == len(t4_prompt)
        assert on_prompt_prefilled is not None
        assert on_prompt_ring_ready is None
        on_prompt_prefilled(restored_cache, mx.ones((1, 16), dtype=mx.bfloat16))
        assert len(bank._entries) == 1
        e5 = next(iter(bank._entries.values()))
        assert e5.prefix_len == len(t4_prompt)
        assert e5.live_ref_only is True
        end_anchors = [r for r in e5.gdn_boundaries if int(r[0]) == len(t4_prompt)]
        assert len(end_anchors) == 1
        return _make_fake_bd_result(len(prompt_ids), tokens=[407])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _gbd_t5_zero_suffix)
    out5 = gen._maybe_generate_block_draft(rt, t4_prompt, **common)
    assert out5 is not None
    assert len(ring_clones) == clones_before_t5

    # Non-lease warm clone restore with suffix < min_suffix still skips prompt-only put.
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "1024")
    rt_copy = _make_stub_runtime(one_copy=False)
    copy_puts: list[dict[str, Any]] = []
    clone_cache = _make_qsa_hybrid_cache(8, capacity=32)

    class _CloneBank:
        checkpoint_budget_bytes = None

        def restore(self, *a, **kw):
            return SimpleNamespace(
                cache=clone_cache,
                entry=SimpleNamespace(prefix_len=8, token_ids=tuple(range(8))),
                logits=mx.ones((1, 16), dtype=mx.bfloat16),
                restore_mode="clone",
            )

        def put(self, **kw):
            copy_puts.append(kw)
            return SimpleNamespace(prefix_len=len(kw["token_ids"]))

    def _gbd_clone(rt_, prompt_ids, *, on_prompt_prefilled=None, on_prompt_ring_ready=None, **kw):
        assert on_prompt_ring_ready is None
        if on_prompt_prefilled is not None:
            on_prompt_prefilled(clone_cache, mx.ones((1, 16), dtype=mx.bfloat16))
        return _make_fake_bd_result(len(prompt_ids), tokens=[501])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _gbd_clone)
    out_clone = gen._maybe_generate_block_draft(
        rt_copy,
        list(range(12)),
        **{**common, "session_bank": _CloneBank(), "session_restore_mode": "clone"},
    )
    assert out_clone is not None
    assert copy_puts == []


def test_fix1_boundary_sink_retention_keeps_prompt_end(monkeypatch: pytest.MonkeyPatch):
    """Appending the prompt-end recurrent anchor calls retention so checkpoints stay bounded."""

    monkeypatch.setenv("MTPLX_GDN_BOUNDARY_MAX", "3")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _p: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _r, p: SimpleNamespace(path=p))

    prompt_len = 20
    prompt_cache = _make_qsa_hybrid_cache(prompt_len, capacity=32)

    class _FakeBank:
        checkpoint_budget_bytes = None

        def restore(self, *a, **kw):
            return None

        def put(self, **kw):
            return SimpleNamespace(prefix_len=len(kw["token_ids"]))

    def _fake_gbd(rt_, prompt_ids, *, on_prompt_prefilled=None, gdn_boundary_sink=None, final_state_out=None, **kw):
        # Populate 4 earlier checkpoints inside the sink directly, simulating chunked prefill.
        if gdn_boundary_sink is not None:
            for pos in (2, 6, 10, 14):
                gdn_boundary_sink.append((pos, gen.snapshot_untrimmable_cache(prompt_cache), None))
        on_prompt_prefilled(prompt_cache, mx.zeros((1, 16), dtype=mx.bfloat16))
        final_state_out["trunk_cache"] = prompt_cache
        final_state_out["logits"] = mx.zeros((1, 16), dtype=mx.bfloat16)
        return _make_fake_bd_result(len(prompt_ids), tokens=[7])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_gbd)
    monkeypatch.setattr(gen, "_prefill_boundary_plan", lambda rem, **kw: ((), (4, 8)))
    rt = _make_stub_runtime(one_copy=True)
    out = gen._maybe_generate_block_draft(
        rt,
        list(range(prompt_len)),
        mode="mtp",
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=2,
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=_FakeBank(),
        session_id="sess-retain",
        commit_prompt_state_to_bank=True,
        capture_final_state=True,
        speculation_mode="block-drafter",
    )
    assert out is not None and out.final_state is not None
    kept_positions = [int(r[0]) for r in out.final_state.prompt_gdn_boundaries]
    assert prompt_len in kept_positions
    assert len(kept_positions) <= 3


def test_fix2_q4_draft_lm_head_reuse_only_and_chunked_bit_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Default draft head reuses target lm_head without duplicating Q4 copy,
    reuses _mtplx_smode_q4_pack zero-copy when present, and matches whole-tensor
    quantization bit-exact when explicitly opted into chunked Q4 quantization."""

    mx.random.seed(23)
    dense_w = mx.random.normal((256, 128), dtype=mx.bfloat16)
    w8, s8, b8 = mx.quantize(dense_w, group_size=64, bits=8, mode="affine")
    mx.eval(w8, s8, b8)
    lm8 = nn.QuantizedLinear(128, 256, bias=False, group_size=64, bits=8, mode="affine")
    lm8.weight, lm8.scales, lm8.biases = w8, s8, b8
    lm8.freeze()
    text = SimpleNamespace(
        args=SimpleNamespace(tie_word_embeddings=False, hidden_size=128, vocab_size=256),
        lm_head=lm8,
        model=SimpleNamespace(layers=[None] * 4, embed_tokens=SimpleNamespace(weight=mx.zeros((256, 128), dtype=mx.bfloat16))),
    )
    rt = SimpleNamespace(model=text)

    # 1) reuse_only=True skips allocating a new Q4 copy.
    assert serve_loop._get_or_build_q4_draft_lm_head(rt, text, reuse_only=True) is None

    # 2) Existing _mtplx_smode_q4_pack is wrapped zero-copy even with reuse_only=True.
    pw, ps, pb = mx.quantize(
        mx.dequantize(w8, s8, b8, group_size=64, bits=8, mode="affine"),
        group_size=64,
        bits=4,
        mode="affine",
    )
    mx.eval(pw, ps, pb)
    lm8._mtplx_smode_q4_pack = (pw, ps, pb, 64)
    reused = serve_loop._get_or_build_q4_draft_lm_head(rt, text, reuse_only=True)
    assert reused is not None
    assert reused.weight is pw and reused.scales is ps and reused.biases is pb

    # 3) Explicit chunked quantization matches whole-tensor quantization bit-exact.
    delattr(lm8, "_mtplx_smode_q4_pack")
    delattr(rt, serve_loop._DRAFT_LM_HEAD_Q4_ATTR)
    mx.random.seed(29)
    big_w8, big_s8, big_b8 = mx.quantize(
        mx.random.normal((65536, 64), dtype=mx.bfloat16),
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(big_w8, big_s8, big_b8)
    big_lm8 = nn.QuantizedLinear(64, 65536, bias=False, group_size=64, bits=8, mode="affine")
    big_lm8.weight, big_lm8.scales, big_lm8.biases = big_w8, big_s8, big_b8
    big_lm8.freeze()
    big_text = SimpleNamespace(args=SimpleNamespace(tie_word_embeddings=False), lm_head=big_lm8)
    big_rt = SimpleNamespace(model=big_text)
    monkeypatch.setattr(serve_loop, "_Q4_LM_HEAD_QUANT_CHUNK_ROWS", 16384)
    chunked = serve_loop._get_or_build_q4_draft_lm_head(big_rt, big_text, reuse_only=False)
    assert chunked is not None
    ref_dense = mx.dequantize(big_w8, big_s8, big_b8, group_size=64, bits=8, mode="affine")
    ref_w, ref_s, ref_b = mx.quantize(ref_dense, group_size=64, bits=4, mode="affine")
    mx.eval(ref_w, ref_s, ref_b)
    assert bool(mx.array_equal(chunked.weight, ref_w).item())
    assert bool(mx.array_equal(chunked.scales, ref_s).item())
    assert bool(mx.array_equal(chunked.biases, ref_b).item())

    # 4) load_or_cached_block_drafter defaults to TargetHead (no duplicate Q4 head).
    drafter_dir = tmp_path / "drafter"
    save_block_drafter(_make_tiny_drafter(quantize_bits=4, vocab_size=256), drafter_dir)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_COMPACT_HEAD", raising=False)
    rt_plain = SimpleNamespace(model=text)
    loaded = serve_loop.load_or_cached_block_drafter(rt_plain, drafter_dir, quant_bits=4)
    assert type(loaded.target) is TargetHead
    assert not hasattr(rt_plain, serve_loop._DRAFT_LM_HEAD_Q4_ATTR)


def test_fix3_prefill_wraps_in_qsa_rows_target_scope(monkeypatch: pytest.MonkeyPatch):
    """BlockDraftTargetAdapter.prefill activates qsa_rows_target matching FixedM4CapacityPlan
    so QSAKVCache, raw_keys, and pooled pre-size directly without geometric doubling."""

    import weakref

    from mlx_lm.models.cache import ArraysCache

    observed_targets: list[int] = []
    views = []

    class TrackedQSA(QSACache):
        @property
        def state(self):
            state = super().state
            if state[-2] is not None:
                views.append(weakref.ref(state[-2]))
            return state

    recurrent = ArraysCache(size=1)
    recurrent[0] = mx.zeros((1, 8, 16, 16), dtype=mx.float32)
    qsa = TrackedQSA(4)
    qsa.kv.step = 4

    inner = SimpleNamespace(
        layers=[],
        embed_tokens=SimpleNamespace(weight=mx.zeros((32, 8), dtype=mx.bfloat16)),
    )
    text_model = SimpleNamespace(
        model=inner,
        args=SimpleNamespace(
            hidden_size=8,
            vocab_size=32,
            indexer_compress_ratio=4,
            indexer_budget=16,
            max_position_embeddings=4096,
        ),
    )
    rt = SimpleNamespace(
        model=text_model,
        qwen4_fixed_m4_compiled_verify=True,
        make_cache=lambda: [qsa, recurrent],
    )

    monkeypatch.setattr(serve_loop, "_needs_qwen4_sidecar_aux", lambda _m: False)
    monkeypatch.setattr(serve_loop, "_resolve_prefill_chunk_size", lambda _t: 4)
    monkeypatch.setattr("mtplx.one_copy.prefill_rows_target", lambda _rt, _tot, _plan: 32)

    def _fake_fwd(tm, chunk_ids, cache, *, emit_logits=False, **kw):
        assert all(view() is None for view in views)
        observed_targets.append(qsa_rows_target_value())
        c = int(chunk_ids.shape[1])
        k = mx.zeros((1, 1, c, 8), dtype=mx.bfloat16)
        v = mx.zeros((1, 1, c, 8), dtype=mx.bfloat16)
        cache[0].kv.update_and_fetch(k, v)
        cache[0].write_raw(mx.zeros((1, c, 8), dtype=mx.bfloat16))
        nb_start = int(cache[0].pooled_len)
        cache[0].write_pooled(mx.zeros((1, 1, 8), dtype=mx.bfloat16), nb_start, nb_start + 1)
        if emit_logits:
            return mx.zeros((1, 1, 32), dtype=mx.bfloat16)
        return None

    monkeypatch.setattr(serve_loop, "_forward_prefill_chunk", _fake_fwd)

    adapter = serve_loop.BlockDraftTargetAdapter(
        rt, tap_layers=(), block_size=4, compiled_verify=False, native_verify=False
    )
    assert qsa_rows_target_value() == 0
    adapter.prefill(list(range(12)), tail=0, reserve_tokens=16)
    assert views
    assert rt.one_copy_anchor_nbytes == recurrent[0].nbytes
    assert qsa_rows_target_value() == 0
    assert observed_targets == [32, 32, 32]
    assert int(qsa.kv.keys.shape[2]) == 32
    assert int(qsa.kv.values.shape[2]) == 32
    assert int(qsa.raw_keys.shape[1]) == 32
    assert int(qsa.pooled.shape[1]) == 8


def test_fix4a_demote_final_cache_keep_capacity_and_list_identity(
    monkeypatch: pytest.MonkeyPatch,
):
    """demote_final_cache uses keep_capacity=True/compact=False on one_copy_runtime(rt)
    (zero-copy buffer retention) and preserves self.cache list identity for lease handoff."""

    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    inner = SimpleNamespace(
        layers=[],
        embed_tokens=SimpleNamespace(weight=mx.zeros((32, 8), dtype=mx.bfloat16)),
    )
    text_model = SimpleNamespace(model=inner, args=SimpleNamespace(hidden_size=8, vocab_size=32))
    monkeypatch.setattr(serve_loop, "_needs_qwen4_sidecar_aux", lambda _m: False)
    monkeypatch.setattr("mtplx.models.qwen4_exp._qsa_gather_enabled", lambda: True)
    monkeypatch.setattr("mtplx.models.qwen4_exp._qsa_gather_min_context", lambda: 4)

    for one_copy in (True, False):
        rt = SimpleNamespace(model=text_model, qwen4_fixed_m4_compiled_verify=one_copy)
        adapter = serve_loop.BlockDraftTargetAdapter(
            rt, tap_layers=(), block_size=4, compiled_verify=False, native_verify=False
        )
        stock = _make_qsa_hybrid_cache(8, capacity=8)[0]
        stock.indexer_budget = 4
        promoted = TensorOffsetQSACache.from_qsa_cache(
            stock, reserve_tokens=4, capacity_bucket=32
        )
        assert promoted.capacity > promoted.dense_capacity
        orig_keys = promoted.kv.keys
        orig_raw = promoted.raw_keys
        orig_list = [promoted]
        adapter.cache = orig_list

        demoted = adapter.demote_final_cache()
        assert demoted is orig_list
        assert isinstance(demoted[0], QSACache)
        if one_copy:
            assert demoted[0].kv.keys is orig_keys
            assert demoted[0].raw_keys is orig_raw
            assert int(demoted[0].kv.keys.shape[2]) == int(promoted.capacity)
        else:
            assert demoted[0].kv.keys is not orig_keys
            assert demoted[0].raw_keys is not orig_raw
            assert int(demoted[0].kv.keys.shape[2]) < int(promoted.capacity)
            assert int(demoted[0].raw_keys.shape[1]) <= int(promoted.dense_capacity)
            assert int(demoted[0].raw_keys.shape[1]) < int(promoted.capacity)


@pytest.mark.parametrize("quantize_bits", [4, None])
def test_fix5_drafter_fusion_drops_unfused_weights_and_slices_kv_bit_exact(
    quantize_bits: int | None,
):
    """FastBlockDrafterRuntime replaces unfused q/k/v/gate/up with zero-copy row slices of
    _fused_qkv/_fused_gu, views _fused_kv from _fused_qkv, preserves bit-exact math, and
    keeps active memory at single-copy fused size."""

    drafter = _make_tiny_drafter(
        quantize_bits=quantize_bits,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_layers=2,
        vocab_size=64,
        seed=71 if quantize_bits else 73,
    )
    mx.random.seed(99)
    x = mx.random.normal((1, 4, 256), dtype=mx.bfloat16)
    mx.eval(x)

    ref_outs = []
    orig_ids = []
    for layer in drafter.layers:
        a = layer.self_attn
        m = layer.mlp
        q0, k0, v0 = a.q_proj(x), a.k_proj(x), a.v_proj(x)
        g0, u0 = m.gate_proj(x), m.up_proj(x)
        mx.eval(q0, k0, v0, g0, u0)
        ref_outs.append((q0, k0, v0, g0, u0))
        orig_ids.append((id(a.q_proj), id(a.k_proj), id(a.v_proj), id(m.gate_proj), id(m.up_proj)))

    mx.clear_cache()
    active_before = mx.get_active_memory()

    dummy_target = SimpleNamespace(
        embed=lambda ids: mx.zeros((*ids.shape, 256), dtype=mx.bfloat16),
        logits=lambda rows: mx.zeros((*rows.shape[:-1], 64), dtype=mx.bfloat16),
    )
    rt = FastBlockDrafterRuntime(
        drafter, dummy_target, native_enabled=False, compiled_enabled=False
    )
    mx.clear_cache()
    active_after = mx.get_active_memory()

    # Zero duplicate weight copies: active memory must not grow materially beyond original weights.
    assert active_after <= active_before + 4096

    for idx, layer in enumerate(drafter.layers):
        a = layer.self_attn
        m = layer.mlp
        oq, ok, ov, og, ou = orig_ids[idx]
        assert id(a.q_proj) != oq
        assert id(a.k_proj) != ok
        assert id(a.v_proj) != ov
        assert id(m.gate_proj) != og
        assert id(m.up_proj) != ou

        fqkv = rt._fused_qkv[idx]
        fkv = rt._fused_kv[idx]
        fgu = rt._fused_gu[idx]
        assert fqkv is not None and fkv is not None and fgu is not None

        q0, k0, v0, g0, u0 = ref_outs[idx]
        kv_out = fkv(x)
        k_rows = int(a.k_proj.weight.shape[0])
        assert bool(mx.array_equal(a.q_proj(x), q0).item())
        assert bool(mx.array_equal(a.k_proj(x), k0).item())
        assert bool(mx.array_equal(a.v_proj(x), v0).item())
        assert bool(mx.array_equal(kv_out[..., :k_rows], k0).item())
        assert bool(mx.array_equal(kv_out[..., k_rows:], v0).item())
        assert bool(mx.array_equal(m.gate_proj(x), g0).item())
        assert bool(mx.array_equal(m.up_proj(x), u0).item())

    # Out-of-bounds / invalid slice bounds return None safely.
    assert _slice_linear_projection(rt._fused_qkv[0], -1, 4) is None
    assert _slice_linear_projection(rt._fused_qkv[0], 4, 4) is None
    assert _slice_linear_projection(rt._fused_qkv[0], 0, 999999) is None


@pytest.mark.parametrize(
    "scenario",
    ["first_token_raise", "decode_direct_raise", "decode_deferred_raise", "internal_round_error"],
)
def test_fix1_b1_callback_raise_demotes_adapters_and_keeps_lease_restorable(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
):
    """B1 regression: raising out of token_callback (stream cancel or stop-string hit)
    hands back stock QSACache containers before re-raising so the banked one-copy
    lease stays readable and restores warm; an internal mid-round error leaves adapters
    in place so the bank fails closed."""

    from mtplx.one_copy import prompt_lease_fields
    from mtplx.session_bank import _lease_advance

    class _StreamCancelled(Exception):
        pass

    class _InternalRoundBoom(Exception):
        pass

    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    monkeypatch.setenv(
        serve_loop._OVERLAP_SUBMIT_ENV,
        "1" if scenario == "decode_deferred_raise" else "0",
    )
    monkeypatch.setattr(serve_loop, "_needs_qwen4_sidecar_aux", lambda _m: False)
    monkeypatch.setattr("mtplx.models.qwen4_exp._qsa_gather_enabled", lambda: True)
    monkeypatch.setattr("mtplx.models.qwen4_exp._qsa_gather_min_context", lambda: 4)

    vocab_size = 16
    prompt_ids = list(range(1, 9))
    live_cache = _make_qsa_hybrid_cache(len(prompt_ids), capacity=32)
    live_cache[0].indexer_budget = 4
    orig_keys_buf = live_cache[0].kv.keys

    bank = SessionBank(
        max_entries=8,
        max_bytes=128 * 1024 * 1024,
        per_session_max_bytes=64 * 1024 * 1024,
    )
    inner = SimpleNamespace(
        layers=[],
        embed_tokens=SimpleNamespace(weight=mx.zeros((vocab_size, 8), dtype=mx.bfloat16)),
    )
    text_model = SimpleNamespace(
        model=inner,
        args=SimpleNamespace(hidden_size=8, vocab_size=vocab_size),
    )
    rt = SimpleNamespace(
        model=text_model,
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        model_path="/fake/qwen4",
        mtp_enabled=True,
        qwen4_fixed_m4_compiled_verify=True,
        one_copy_store=True,
    )

    spec = BlockDrafterSpec(
        head=ProposalHead.INDEPENDENT,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        target_layers=2,
        tap_layers=(),
        block_size=4,
        mask_token_id=0,
        vocab_size=vocab_size,
        layers=(LayerAttention(window=16, causal=True),),
        candidates=4,
    )

    class _FakeRing:
        def __init__(self) -> None:
            self.start = 0
            self.end = len(prompt_ids)
            self.held = 0
            self.capacity = 16
            self.window = 16
            self.bounded = True
            self.dtype = mx.bfloat16

    drafter_rt = SimpleNamespace(
        spec=spec,
        drafter=SimpleNamespace(spec=spec),
        quantization_info=None,
        _compiled_enabled=False,
        _fused_kernels_enabled=False,
        _native_enabled=False,
        _site=None,
        propose_native=0,
        propose_compiled=0,
        propose_eager=0,
        _default_ring_dtype=lambda: mx.bfloat16,
        new_ring=lambda **kw: _FakeRing(),
        observe=lambda ring, taps, position=0, sync=False: None,
        propose=lambda ring, anchor, **kw: SimpleNamespace(
            candidate_ids=mx.array([[[2, 3, 4, 5]] * 3], dtype=mx.int32),
            candidate_probs=mx.full((1, 3, 4), 0.25, dtype=mx.float32),
            transitions=None,
        ),
        _resolve_width=lambda w: w,
    )

    verify_log: list[bool] = []

    class _AdapterWithRealDemote(serve_loop.BlockDraftTargetAdapter):
        def prefill(self, pids, *, on_prompt_prefilled=None, **kw):
            self.cache = live_cache
            logits = mx.zeros((vocab_size,), dtype=mx.bfloat16)
            if on_prompt_prefilled is not None:
                on_prompt_prefilled(self.cache, logits)
            promoted = TensorOffsetQSACache.from_qsa_cache(
                self.cache[0], reserve_tokens=8, capacity_bucket=32
            )
            self.cache[0] = promoted
            self.length = len(pids)
            return logits, mx.zeros((0, 0), dtype=mx.bfloat16)

        def verify(self, block, *, on_submitted=None, **kw):
            verify_log.append(on_submitted is not None)
            if on_submitted is not None:
                on_submitted()
            if scenario == "internal_round_error":
                raise _InternalRoundBoom("boom inside round")
            qsa_adapter = self.cache[0]
            assert isinstance(qsa_adapter, TensorOffsetQSACache)
            new_off = int(qsa_adapter.kv.size()) + len(block)
            qsa_adapter.kv.cache[2] = mx.array(new_off, dtype=mx.int32)
            mx.eval(qsa_adapter.kv.cache[2])
            self.cache[1].state = [
                mx.full((1, 8), float(new_off), dtype=mx.float32),
                mx.full((1, 2, 8), float(new_off) + 1.0, dtype=mx.float32),
            ]
            logits = mx.zeros((len(block), vocab_size), dtype=mx.bfloat16)
            return serve_loop.VerifyStepResult(
                logits=logits,
                taps=mx.zeros((len(block), 0), dtype=mx.bfloat16),
                route="eager",
                greedy_ids=mx.array([2] * len(block), dtype=mx.int32),
                greedy_bad=mx.zeros((len(block),), dtype=mx.bool_),
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)
            qsa_adapter = self.cache[0]
            qsa_adapter.kv.cache[2] = mx.array(self.length, dtype=mx.int32)
            mx.eval(qsa_adapter.kv.cache[2])

    monkeypatch.setattr(serve_loop, "BlockDraftTargetAdapter", _AdapterWithRealDemote)
    monkeypatch.setattr(serve_loop, "draft_chain", lambda prop, smp, rng: ([2, 3, 4], []))

    def _on_prompt_prefilled(cache_list, last_logits):
        fields = prompt_lease_fields(
            cache_list,
            committed_mtp_cache=None,
            hidden=None,
            prompt_len=len(prompt_ids),
            boundaries=[],
            runtime=rt,
            resumed_at=0,
            lease_point=None,
        )
        entry = bank.put(
            runtime=rt,
            token_ids=list(prompt_ids),
            cache=cache_list,
            logits=last_logits.reshape(1, -1),
            hidden=None,
            hidden_variant="post_norm",
            session_id="sess-b1",
            template_hash="tmpl",
            mtp_history_policy="cycle",
            snapshot_epoch=len(prompt_ids),
            **fields,
        )
        assert entry is not None

    seen_calls = 0

    def _token_cb(chunk: list[int]) -> None:
        nonlocal seen_calls
        seen_calls += 1
        if scenario == "first_token_raise" and seen_calls == 1:
            raise _StreamCancelled("cancel on first token")
        if scenario in ("decode_direct_raise", "decode_deferred_raise") and seen_calls == 2:
            raise _StreamCancelled("cancel mid-decode")

    expected_exc = _InternalRoundBoom if scenario == "internal_round_error" else _StreamCancelled
    with pytest.raises(expected_exc):
        serve_loop.generate_block_draft(
            rt,
            prompt_ids,
            drafter_rt=drafter_rt,
            sampler=SamplerConfig(temperature=0.0),
            max_tokens=16,
            seed=0,
            stop_token_ids=set(),
            token_callback=_token_cb,
            on_prompt_prefilled=_on_prompt_prefilled,
            capture_final_state=True,
            final_state_out={},
            compiled_verify=False,
            native_verify=False,
        )

    assert len(bank._entries) == 1
    lease = next(iter(bank._entries.values()))
    assert lease.cache_ref is live_cache

    if scenario == "internal_round_error":
        assert isinstance(live_cache[0], TensorOffsetQSACache)
        assert _lease_advance(lease) is None
        assert (
            bank.restore(
                rt,
                tuple(prompt_ids + [9]),
                mode="reference_lease",
                session_id="sess-b1",
                hidden_variant="post_norm",
                template_hash="tmpl",
                mtp_history_policy="cycle",
            )
            is None
        )
    else:
        assert isinstance(live_cache[0], QSACache)
        assert live_cache[0].kv.keys is orig_keys_buf
        adv = _lease_advance(lease)
        assert adv is not None
        if scenario == "first_token_raise":
            assert verify_log == []
            assert adv == 0
        elif scenario == "decode_direct_raise":
            assert verify_log == [False]
            assert adv > 0
        else:
            assert verify_log == [False, True]
            assert adv > 0
        restored = bank.restore(
            rt,
            tuple(prompt_ids + [9]),
            mode="reference_lease",
            session_id="sess-b1",
            hidden_variant="post_norm",
            template_hash="tmpl",
            mtp_history_policy="cycle",
        )
        assert restored is not None
        assert restored.cache is live_cache
        assert int(restored.cache[0].kv.offset) == len(prompt_ids)
        assert float(restored.cache[1].state[0][0, 0].item()) == float(len(prompt_ids))


def test_fix2_b2_drafter_cache_key_stable_across_late_q4_head_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """B2 regression: load_or_cached_block_drafter loads the drafter only once when
    lm_head._mtplx_smode_q4_pack attaches after request 1 (default env) AND when
    MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS=4 sets rt._mtplx_block_draft_lm_head_q4."""

    drafter_dir = tmp_path / "drafter_b2"
    save_block_drafter(_make_tiny_drafter(quantize_bits=4, vocab_size=256), drafter_dir)

    load_calls = 0
    orig_load = serve_loop.load_block_drafter

    def _counting_load(*a, **kw):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*a, **kw)

    monkeypatch.setattr(serve_loop, "load_block_drafter", _counting_load)

    mx.random.seed(41)
    w8, s8, b8 = mx.quantize(
        mx.random.normal((256, 128), dtype=mx.bfloat16),
        group_size=64,
        bits=8,
        mode="affine",
    )
    pw, ps, pb = mx.quantize(
        mx.dequantize(w8, s8, b8, group_size=64, bits=8, mode="affine"),
        group_size=64,
        bits=4,
        mode="affine",
    )
    mx.eval(w8, s8, b8, pw, ps, pb)

    # Case 1: S-Mode _mtplx_smode_q4_pack installed after request 1 (both compact off & on).
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS", raising=False)
    for compact_flag in (False, True):
        load_calls = 0
        lm8 = nn.QuantizedLinear(128, 256, bias=False, group_size=64, bits=8, mode="affine")
        lm8.weight, lm8.scales, lm8.biases = w8, s8, b8
        lm8.freeze()
        text = SimpleNamespace(
            args=SimpleNamespace(tie_word_embeddings=False, hidden_size=128, vocab_size=256),
            lm_head=lm8,
            model=SimpleNamespace(
                layers=[None] * 4,
                embed_tokens=SimpleNamespace(weight=mx.zeros((256, 128), dtype=mx.bfloat16)),
            ),
        )
        if compact_flag:
            short_head = nn.Linear(128, 16, bias=False)
            mx.eval(short_head.weight)
            text._mtplx_frspec_draft_head = SimpleNamespace(head=short_head)
            text._mtplx_frspec_ids = mx.arange(16, dtype=mx.int32)
        rt = SimpleNamespace(model=text)
        first = serve_loop.load_or_cached_block_drafter(
            rt, drafter_dir, quant_bits=4, use_compact_head=compact_flag
        )
        # Simulate BlockDraftTargetAdapter.__init__ attaching _mtplx_smode_q4_pack during req 1.
        lm8._mtplx_smode_q4_pack = (pw, ps, pb, 64)
        second = serve_loop.load_or_cached_block_drafter(
            rt, drafter_dir, quant_bits=4, use_compact_head=compact_flag
        )
        assert second is first
        assert load_calls == 1
        assert len(getattr(rt, serve_loop._CACHE_ATTR)) == 1

    # Case 2: Explicit MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS=4 populates rt._mtplx_block_draft_lm_head_q4
    # during request 1; request 2 must still hit the single cached drafter runtime.
    load_calls = 0
    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS", "4")
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_COMPACT_HEAD", raising=False)
    lm_exp = nn.QuantizedLinear(128, 256, bias=False, group_size=64, bits=8, mode="affine")
    lm_exp.weight, lm_exp.scales, lm_exp.biases = w8, s8, b8
    lm_exp.freeze()
    text_exp = SimpleNamespace(
        args=SimpleNamespace(tie_word_embeddings=False, hidden_size=128, vocab_size=256),
        lm_head=lm_exp,
        model=SimpleNamespace(
            layers=[None] * 4,
            embed_tokens=SimpleNamespace(weight=mx.zeros((256, 128), dtype=mx.bfloat16)),
        ),
    )
    rt_exp = SimpleNamespace(model=text_exp)
    stub_q4 = serve_loop._wrap_q4_lm_head(pw, ps, pb, group_size=64)

    def _fake_build_q4(rt_arg, _tm, *, reuse_only=False):
        assert reuse_only is False
        setattr(rt_arg, serve_loop._DRAFT_LM_HEAD_Q4_ATTR, stub_q4)
        return stub_q4

    monkeypatch.setattr(serve_loop, "_get_or_build_q4_draft_lm_head", _fake_build_q4)
    first_exp = serve_loop.load_or_cached_block_drafter(rt_exp, drafter_dir, quant_bits=4)
    assert getattr(rt_exp, serve_loop._DRAFT_LM_HEAD_Q4_ATTR) is stub_q4
    second_exp = serve_loop.load_or_cached_block_drafter(rt_exp, drafter_dir, quant_bits=4)
    assert second_exp is first_exp
    assert load_calls == 1
    assert len(getattr(rt_exp, serve_loop._CACHE_ATTR)) == 1


def _retry_drafter(window=256):
    from mtplx.block_draft.runtime import StaticContextRing

    return SimpleNamespace(
        producer_identity="test", spec=SimpleNamespace(context_window=window, num_layers=1, num_kv_heads=1, head_dim=2),
        new_ring=lambda **kw: StaticContextRing(
            num_layers=1, num_kv_heads=1, head_dim=2, capacity=window, bounded=True, dtype=kw["dtype"],
        ),
    )


@pytest.mark.parametrize("one_copy", [True, False])
def test_short_block_draft_retry_uses_committed_prompt_not_reply(monkeypatch, one_copy):
    from mtplx.server.openai import _generation_final_bank_values
    from mtplx.vision.splice import VisionSplice, vision_bank_key_ids

    monkeypatch.setenv("MTPLX_ONE_COPY", "1" if one_copy else "0")
    drafter = _retry_drafter()
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _: "test")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda *_: drafter)
    bank = SessionBank(max_entries=8, max_bytes=128 << 20, per_session_max_bytes=64 << 20)
    rt = _make_stub_runtime(one_copy=one_copy)
    rt.config = {"model_type": "qwen4_moe"}
    server = SimpleNamespace(runtime=rt)

    def fake_turn(rt, ids, *, restored_cache, restored_length, restored_logits, restored_ring,
                  on_prompt_prefilled, final_state_out, gdn_boundary_sink=None, **kwargs):
        assert restored_length == expected
        seed = mx.full((1, 16), marker, dtype=mx.float32)
        if expected == len(ids):
            assert restored_cache[0].kv.offset == len(ids)
            assert mx.array_equal(restored_logits, seed).item()
            ring = serve_loop.restore_block_draft_ring_snapshot(restored_ring, drafter, expected_end=len(ids))
            assert ring.start == 0 and ring.end == len(ids)
            assert ring.keys[0][0, 0, len(ids) - 1, 0].item() == marker
            assert ring.keys[0][0, 0, len(ids), 0].item() == 0
        else:
            assert restored_logits is None
        cache = restored_cache or _make_qsa_hybrid_cache(len(ids), capacity=128)
        _make_room(cache[0], 128)
        cache[0].kv.offset = len(ids)
        cache[0].pooled_len = len(ids) // 4
        if image and not expected:
            for pos in (17, 81):  # Before and after the image.
                gen._capture_gdn_boundary(gdn_boundary_sink, pos, _make_qsa_hybrid_cache(pos, capacity=128))
        if on_prompt_prefilled:
            on_prompt_prefilled(cache, seed)
        if not expected:
            assert not any(e.prefix_len == len(ids) for e in bank._entries.values())
        end = len(ids) + 1  # the last token of an answer stays unread
        cache[0].kv.offset = end
        cache[0].pooled_len = end // 4
        tail = mx.full((1, 1, end, 2), marker, dtype=mx.float16)
        ring = SimpleNamespace(keys=[tail], values=[tail], start=0, end=end, window=256, _producer_identity="test")
        final_state_out.update(trunk_cache=cache, logits=None, ring=ring)
        return _make_fake_bd_result(len(ids), tokens=[11, 12])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", fake_turn)
    # Red, same pads with blue, text, extended text, edited history, then a different drafter.
    for marker, expected in [
        (1, 0), (1, 106), (1, 106), (2, 0), (2, 106), (3, 0), (3, 106),
        (4, 106), (4, 107), (5, 0), (6, 0),
    ]:
        image = marker <= 2
        ids = list(range(17)) + [999] * 64 + list(range(25)) if image else list(range(106))
        if marker == 4:
            ids.append(55)
        if marker >= 5:
            ids[45] = 110
        if marker == 6:
            drafter.producer_identity = "changed"
        splice = VisionSplice(999, mx.zeros((64, 2)), image_digests=(marker,), pad_counts=(64,)) if image else None
        key = vision_bank_key_ids(ids, splice) if image else ids
        out = gen._maybe_generate_block_draft(
            rt, ids, mode="mtp", max_tokens=4, sampler=SamplerConfig(temperature=0.0), seed=0,
            stop_token_ids=set(), token_callback=None, prefill_callback=None, vision_splice=splice,
            smode_session=None, constraint=None, first_token_logprobs_top_k=None,
            session_bank=bank, session_id="colors", session_restore_mode="reference" if one_copy else "clone",
            capture_final_state=True, speculation_mode="block-drafter",
        )
        assert out.stats.cached_tokens == expected
        assert (out.stats.session_restore_mode != "cold") == bool(expected)
        assert out.final_state.unread_tail_tokens == 1
        values = _generation_final_bank_values(server, out.final_state, prompt_ids=key, final_token_ids=key + [11, 12])
        assert values["token_ids"] == key + [11]
        entry = bank.put(runtime=rt, **values, session_id="colors", keep_live_ref=one_copy,
                         mtp_history_policy="cycle", hidden_variant="post_norm", snapshot_epoch=len(key) + 1)
        assert entry is not None
        if image:
            assert [p for p, *_ in entry.gdn_boundaries if p <= len(ids)] == [17, 81, 106]


def test_proposal_replay_counts_only_this_turns_misses():
    site = SimpleNamespace(counters={"fallback": {"recording": 1}})
    before = serve_loop._snapshot_site_fallback(site)
    site.counters["fallback"].update(recording=2, state_shared=1)
    declines, lifecycle = {}, {}
    serve_loop._merge_propose_site_fallback_delta(site, before, declines, lifecycle)
    assert lifecycle == {"recording": 1}
    assert declines == {"block_draft_propose_compiled": 1, "block_draft_propose_state_shared": 1}


@pytest.mark.parametrize("producer", ["test", "other"])
def test_block_draft_retry_reads_ssd_only_when_ram_cannot_resume(tmp_path, monkeypatch, producer):
    from mtplx.cache_bank import SessionBankColdTier

    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    rt = _make_stub_runtime(one_copy=True)
    prompt = list(range(544))
    stored = prompt + [77] * 9
    end = len(stored)
    cache = _make_qsa_hybrid_cache(end, capacity=560)
    seed = mx.ones((1, 16))
    drafter = _retry_drafter(window=1024)
    taps = mx.zeros((1, 1, end, 2), dtype=mx.float16)
    packed = serve_loop.pack_block_draft_ring_snapshot(SimpleNamespace(
        keys=[taps], values=[taps], start=0, end=end, window=1024,
        _producer_identity=producer,
    ))
    cold = SessionBankColdTier(base_dir=tmp_path / "retry", mode="on")
    try:
        bank = SessionBank(max_bytes=128 << 20, per_session_max_bytes=64 << 20, cold_tier=cold)
        entry = bank.put(
            runtime=rt, token_ids=stored, cache=cache, logits=-seed, hidden=None,
            hidden_variant="post_norm", keep_live_ref=True, session_id="retry",
            mtp_history_policy="cycle", snapshot_epoch=end,
            gdn_boundaries=[
                (p, gen.snapshot_untrimmable_cache(_make_qsa_hybrid_cache(p, capacity=560)), None)
                for p in (256, 512, len(prompt))
            ],
            boundary_logits=(len(prompt), seed),
            boundary_aux_state={end: {serve_loop.BLOCK_DRAFT_RING_AUX_KEY: packed}},
        )
        assert bank.run_live_ref_spill(entry.token_ids, end)
        # Without a usable ring, SSD can resume at 512 but RAM only at 256.
        entry.gdn_boundaries = [r for r in entry.gdn_boundaries if r[0] != 512]
        restored = {}
        hit = gen._restore_block_draft_near_prefix(
            rt, prompt, prompt, session_bank=bank, session_id="retry", base_hidden_variant="post_norm",
            template_hash=None, policies_to_try=["cycle"], draft_head_identity=None, policy_fingerprint=None,
            min_restore_tokens=0, vision_splice=None, inside_image=None, cache_factory=None,
            entry_out=restored, retry_drafter=drafter,
        )
        assert hit is not None
        if producer == drafter.producer_identity:
            assert hit[0] is cache and hit[1] == len(prompt)
            assert mx.array_equal(restored["logits"], seed).item()
            assert cold.stats()["restore_hits"] == 0
        else:
            assert hit[1] == 512 and hit[3]
            assert entry.cache_ref is cache and "logits" not in restored
            assert cold.stats()["restore_hits"] == 1
    finally:
        cold.close()


@pytest.mark.parametrize("one_copy", [True, False])
def test_a_changed_last_answer_keeps_the_chats_earlier_checkpoints(monkeypatch, one_copy):
    """The client sent its last answer back in another shape, so the prompt leaves the chat inside it. The turn goes on
    from the checkpoint before that answer, and the older ones, the end of the system prompt among them, stay in the
    chat: a compaction starts there (26 December 2026: Hermes read 13,259 tokens again, Claude Code 9,639)."""

    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _p: "/fake/drafter")
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _r, p: SimpleNamespace(path=p))
    bank, rt = SessionBank(max_bytes=128 << 20, per_session_max_bytes=64 << 20), _make_stub_runtime(one_copy=one_copy)
    chat = list(range(3000))
    stored = bank.put(
        runtime=rt, token_ids=chat, cache=_make_qsa_hybrid_cache(len(chat), capacity=4096), logits=mx.ones((1, 16)),
        hidden=None, hidden_variant="post_norm", keep_live_ref=one_copy, session_id="chat", mtp_history_policy="cycle",
        snapshot_epoch=len(chat),
        gdn_boundaries=[(p, gen.snapshot_untrimmable_cache(_make_qsa_hybrid_cache(p, capacity=4096)), None) for p in (700, 1900, 2900)],
    )
    assert stored is not None

    def answers(_rt, prompt_ids, *, restored_cache=None, restored_length=0, on_prompt_prefilled=None, final_state_out=None, **_kw):
        assert restored_length == 2900
        restored_cache[0].kv.offset = len(prompt_ids)
        on_prompt_prefilled(restored_cache, mx.ones((1, 16)))
        final_state_out.update(trunk_cache=restored_cache, logits=mx.ones((1, 16)))
        return _make_fake_bd_result(len(prompt_ids), tokens=[7])

    monkeypatch.setattr(bd_pkg, "generate_block_draft", answers)
    prompt = chat[:2950] + list(range(5000, 6200))
    out = gen._maybe_generate_block_draft(
        rt, prompt, mode="mtp", sampler=SamplerConfig(temperature=0.0), max_tokens=4, seed=0, stop_token_ids=set(),
        token_callback=None, prefill_callback=None, vision_splice=None, smode_session=None, constraint=None,
        first_token_logprobs_top_k=None, session_bank=bank, session_id="chat", session_restore_mode="reference_lease",
        session_template_hash=None, session_policy_fingerprint=None, commit_prompt_state_to_bank=True,
        capture_final_state=True, speculation_mode="block-drafter",
    )
    held = next(entry for entry in bank._entries.values() if entry.prefix_len == len(prompt))
    for records in (held.gdn_boundaries, out.final_state.prompt_gdn_boundaries):
        assert [int(record[0]) for record in records] == [700, 1900, 2900, len(prompt)]
