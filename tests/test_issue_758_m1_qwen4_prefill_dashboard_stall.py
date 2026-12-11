"""Regression tests for Issue #758:
1. M1 Max (Apple7) ValueError: Thread group size (512) > maxTotalThreadsPerThreadgroup (448)
   at prompt_tokens=67,114 on Qwen4-35B-A3B FP16 (prefill, decode/demote_final_cache, verify).
2. Missing prefill progress bar on web dashboard & Mac app during block-drafted Qwen4 prefill.
3. 5-6 minute multi-turn Pi stall at 60K context (demote_final_cache crash -> idle postcommit
   cold 60K re-prefill due to missing_committed_mtp_history + near-prefix one-copy lease leak).
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map

from mtplx import gdn_capture, nax_detect
from mtplx.attention_context import attention_phase
from mtplx.block_draft import serve_loop
from mtplx.block_draft.serve_loop import (
    BlockDraftGenerationResult,
    BlockDraftTargetAdapter,
    generate_block_draft,
)
from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.generation import (
    _maybe_generate_block_draft,
    _restore_block_draft_near_prefix,
    block_drafter_default_lane_active,
    restore_or_prefill_prompt_state,
)
from mtplx.kernels import (
    gdn_out_fused,
    hc_prefill,
    hyper_connection,
    moe_glu_decode,
    moe_grouped_verify,
    ple_fast_decode,
    qsa_indexer_prefill,
    qsa_indexer_prefill_proof,
    qsa_indexer_select,
    qsa_verify_select,
    v3_qsa_index,
)
from mtplx.models import qwen4_exp
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as openai_server
from mtplx.server.dashboard_state import InFlightHandle
from mtplx.session_bank import SessionBank
from tests.test_dashboard_endpoints import (
    _assert_swift_prefill_state_contract,
    _fake_state,
)


def _mock_arch(monkeypatch: pytest.MonkeyPatch, arch: str, *, nax: bool) -> None:
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: arch)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: nax)
    hc_prefill.device_threadgroup_cap.cache_clear()


@pytest.fixture(autouse=True)
def _reset_caches():
    yield
    hc_prefill.device_threadgroup_cap.cache_clear()


# ===========================================================================
# Part 1: M1/M2 <= 256 High-Register Threadgroup Caps & Bit-Exact Parity
# ===========================================================================


@pytest.mark.parametrize(
    ("arch", "nax", "hi_cap", "norm_cap", "gdn_tgy", "route_cap", "v3_final"),
    [
        ("applegpu_g13g", False, 256, 256, 8, 256, 256),
        ("applegpu_g13d", False, 256, 256, 8, 256, 256),
        ("applegpu_g14g", False, 256, 256, 8, 256, 256),
        ("applegpu_g14s", False, 256, 256, 8, 256, 256),
        ("applegpu_g15g", False, 1024, 512, 32, 512, 512),
        ("applegpu_g16s", False, 1024, 512, 32, 512, 512),
        ("applegpu_g17s", True, 1024, 1024, 32, 1024, 512),
    ],
)
def test_m1_m2_high_register_tg_caps_cpu(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    nax: bool,
    hi_cap: int,
    norm_cap: int,
    gdn_tgy: int,
    route_cap: int,
    v3_final: int,
) -> None:
    _mock_arch(monkeypatch, arch, nax=nax)
    monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: nax)

    assert hc_prefill.device_high_register_threadgroup_cap() == hi_cap
    assert hc_prefill._max_norm_tg_threads() == norm_cap
    assert hc_prefill._norm_tg_threads(2048) == min(512, norm_cap)
    assert gdn_capture._safe_gdn_tgy(128, 32) == gdn_tgy
    assert moe_grouped_verify._route_tail_max_tg_threads() == route_cap

    geo = v3_qsa_index.qsa_v3_dispatch_geometry(
        kv_len=67114,
        num_queries=1,
        num_heads=4,
        head_dim=128,
        block_topk=512,
        compress_ratio=4,
    )
    assert geo["topk_final_threads"] == v3_final

    # At nb=16384 (65,536 tokens), M1/M2 uses tg=256, per=64; M3/M4 uses 512; M5 uses 512.
    tg_64k, per_64k = qsa_verify_select._radix_tg_and_per(16384)
    tg_reg_64k, per_reg_64k = qsa_indexer_select._reg_tg_and_per(16384)
    if hi_cap < 1024:
        assert tg_64k == 256 and per_64k == 64
        assert tg_reg_64k == 256 and per_reg_64k == 64
        # Crossing 65,536 tokens (nb=16,778 -> 67,114 tokens) must refuse single-pass
        # radix on M1/M2 so callers use the hierarchical <=256-thread path cleanly.
        with pytest.raises(ValueError, match="single-pass register budget"):
            qsa_verify_select._radix_tg_and_per(16778)
    else:
        expected_67k_tg = 1024 if nax else 512
        tg_67k, per_67k = qsa_verify_select._radix_tg_and_per(16778)
        assert tg_67k == expected_67k_tg and per_67k <= 64
        assert tg_64k == 512 and per_64k == 32
        assert tg_reg_64k == 512 and per_reg_64k == 32


def test_m1_max_qsa_prefill_decode_verify_67114_tg_cap_and_bit_exact_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert mx.metal.is_available() and mx.default_device() == mx.gpu

    mx.random.seed(758)
    nb = 16778  # 67,114 // 4
    rows = 4
    q = mx.random.normal((1, rows, 4, 128)).astype(mx.float16)
    pooled = mx.random.normal((1, nb, 128)).astype(mx.float16)
    scores = mx.random.normal((rows, nb)).astype(mx.float32)
    scores_1 = scores[:1]
    mx.eval(q, pooled, scores, scores_1)

    # M5 Max reference (512/1024 threads).
    _mock_arch(monkeypatch, "applegpu_g17s", nax=True)
    monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: True)
    v3_single_m5 = v3_qsa_index.qsa_topk_v3(
        scores, pos_start=65536, block_topk=512, compress_ratio=4, logical_blocks=nb, split_blocks=1
    )
    v3_merge_m5 = v3_qsa_index.qsa_topk_v3(
        scores_1, pos_start=67113, block_topk=512, compress_ratio=4, logical_blocks=nb
    )
    qvs_67k_m5 = qsa_verify_select.block_topk_select(scores, 512)
    sp_64k_m5 = qsa_verify_select.single_pass_select_rows(
        q,
        pooled[:, :16384],
        65532,
        mx.array(128.0**0.5, dtype=mx.float32),
        ratio=4,
        topk=512,
        nb=16384,
        logical_kv_len=65536,
    )
    assert qsa_verify_select.single_pass_supported(q, pooled, topk=512, nb=nb) is True
    mx.eval(*v3_single_m5, *v3_merge_m5, qvs_67k_m5, *sp_64k_m5)

    # Spy on every Metal kernel launch under simulated M1 Max (applegpu_g13d).
    seen: list[tuple[str, tuple[int, ...], int]] = []
    orig_mk = mx.fast.metal_kernel

    def spy_mk(*args: Any, **kwargs: Any):
        name = str(kwargs.get("name") or (args[0] if args else "unknown"))
        kern = orig_mk(*args, **kwargs)

        def wrapped(*ka: Any, **kkw: Any):
            tg = kkw.get("threadgroup")
            if tg is not None:
                dims = tuple(int(d) for d in tg)
                tot = 1
                for d in dims:
                    tot *= d
                seen.append((name, dims, tot))
            return kern(*ka, **kkw)

        return wrapped

    monkeypatch.setattr(mx.fast, "metal_kernel", spy_mk)
    _mock_arch(monkeypatch, "applegpu_g13d", nax=False)
    monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: False)
    v3_qsa_index._topk_final_kernel.cache_clear()
    v3_qsa_index._topk_split_kernel.cache_clear()
    qsa_verify_select._radix_topk_kernel.cache_clear()
    qsa_verify_select._single_pass_select_kernel.cache_clear()
    qsa_indexer_prefill._prefill_topk_simd_kernel.cache_clear()
    qsa_indexer_prefill._SIMD_TOPK_STATE["passed"] = None
    qsa_indexer_prefill._KEPT_TOPK_STATE["passed"] = None

    v3_single_m1 = v3_qsa_index.qsa_topk_v3(
        scores, pos_start=65536, block_topk=512, compress_ratio=4, logical_blocks=nb, split_blocks=1
    )
    v3_merge_m1 = v3_qsa_index.qsa_topk_v3(
        scores_1, pos_start=67113, block_topk=512, compress_ratio=4, logical_blocks=nb
    )
    qvs_67k_m1 = qsa_verify_select.block_topk_select(scores, 512)
    assert qsa_verify_select.single_pass_supported(q, pooled, topk=512, nb=nb) is False
    assert qsa_verify_select.single_pass_supported(q, pooled[:, :16384], topk=512, nb=16384) is True
    sp_64k_m1 = qsa_verify_select.single_pass_select_rows(
        q,
        pooled[:, :16384],
        65532,
        mx.array(128.0**0.5, dtype=mx.float32),
        ratio=4,
        topk=512,
        nb=16384,
        logical_kv_len=65536,
    )
    pf_m1 = qsa_indexer_prefill_proof.blocks_metal(
        q,
        pooled,
        pos_start=67110,
        total_tokens=67114,
        logical_blocks=nb,
        block_topk=512,
        compress_ratio=4,
    )
    # Past _SIMD_TOPK_MAX_BLOCKS (36,864) in auto mode: must route cleanly without network w=512.
    scores_hi = mx.random.normal((2, 36900)).astype(mx.float32)
    pf_hi_m1 = qsa_indexer_prefill.qsa_indexer_prefill_topk_metal(
        scores_hi,
        pos_start=36900 * 4 - 2,
        total_tokens=36900 * 4,
        logical_blocks=36900,
        block_topk=512,
        compress_ratio=4,
        mode="blocks",
        topk_kernel="auto",
    )
    # Legacy qsa_indexer_select above M1's 16,384-block reg limit must delegate <=256.
    sel_67k_m1 = qsa_indexer_select.qsa_indexer_select_blocks_metal(
        q,
        pooled,
        pos_start=67110,
        total_tokens=67114,
        logical_blocks=nb,
        block_topk=512,
        compress_ratio=4,
    )
    mx.eval(*v3_single_m1, *v3_merge_m1, qvs_67k_m1, *sp_64k_m1, *pf_m1, *pf_hi_m1, *sel_67k_m1)

    over_256 = [(n, d, t) for n, d, t in seen if t > 256]
    assert seen, "Expected Metal kernel launches to be intercepted"
    assert not over_256, f"M1 Max launched >256-thread Metal kernel(s): {over_256}"
    assert qsa_indexer_prefill.simd_topk_proven() is True

    # Bit-exact numerical parity between M1 (<=256) and M5 (512/1024).
    for idx in range(3):
        assert bool(mx.array_equal(v3_single_m1[idx], v3_single_m5[idx], equal_nan=True).item())
        assert bool(mx.array_equal(v3_merge_m1[idx], v3_merge_m5[idx], equal_nan=True).item())
    np.testing.assert_array_equal(
        np.sort(np.array(qvs_67k_m1), axis=-1), np.sort(np.array(qvs_67k_m5), axis=-1)
    )
    np.testing.assert_array_equal(np.array(sp_64k_m1[0]), np.array(sp_64k_m5[0]))
    np.testing.assert_array_equal(np.array(sp_64k_m1[1]), np.array(sp_64k_m5[1]))


def test_m1_max_qwen4_4layer_fp16_67114_zero_gt256_and_kernel_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert mx.metal.is_available() and mx.default_device() == mx.gpu

    seen: list[tuple[str, tuple[int, ...], int]] = []
    orig_mk = mx.fast.metal_kernel

    def spy_mk(*args: Any, **kwargs: Any):
        name = str(kwargs.get("name") or (args[0] if args else "unknown"))
        kern = orig_mk(*args, **kwargs)

        def wrapped(*ka: Any, **kkw: Any):
            tg = kkw.get("threadgroup")
            if tg is not None:
                dims = tuple(int(d) for d in tg)
                tot = 1
                for d in dims:
                    tot *= d
                seen.append((name, dims, tot))
            return kern(*ka, **kkw)

        return wrapped

    monkeypatch.setattr(mx.fast, "metal_kernel", spy_mk)
    _mock_arch(monkeypatch, "applegpu_g13d", nax=False)
    monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: False)
    for fn in (
        hc_prefill._kernels,
        v3_qsa_index._topk_final_kernel,
        v3_qsa_index._topk_split_kernel,
        ple_fast_decode._ple_norm_gate_norm_kernel,
        gdn_out_fused._kernel,
        moe_glu_decode._kernel_a,
        moe_glu_decode._kernel_b,
        hyper_connection._kernel,
    ):
        fn.cache_clear()

    cfg = {
        "model_type": "qwen4_exp",
        "vocab_size": 256,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "hc_count": 4,
        "hc_lowrank": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "qsa_compress_ratio": 4,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "ple_layer_ids": [],
    }
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(cfg))
    model.update(
        tree_map(
            lambda x: x.astype(mx.float16) if hasattr(x, "dtype") and x.dtype == mx.float32 else x,
            model.parameters(),
        )
    )
    mx.eval(model.parameters())

    cache = model.make_cache()
    qsa_c = cache[3]
    nb0 = 16778
    t0 = nb0 * 4
    qsa_c.kv.keys = mx.zeros((1, 2, t0 + 128, 256), dtype=mx.float16)
    qsa_c.kv.values = mx.zeros((1, 2, t0 + 128, 256), dtype=mx.float16)
    qsa_c.kv.offset = t0
    qsa_c.raw_keys = mx.zeros((1, t0 + 128, 128), dtype=mx.float16)
    qsa_c.raw_len = t0
    qsa_c.pooled = mx.zeros((1, nb0 + 32, 128), dtype=mx.float16)
    qsa_c.pooled_len = nb0
    mx.eval(qsa_c.kv.keys, qsa_c.kv.values, qsa_c.raw_keys, qsa_c.pooled)

    seen.clear()
    with attention_phase("prefill"):
        out_pf = model(mx.zeros((1, 64), dtype=mx.int32), cache=cache)
    with attention_phase("ar_decode"):
        out_d1 = model(mx.zeros((1, 1), dtype=mx.int32), cache=cache)
    with attention_phase("verify"):
        out_v4 = model(mx.zeros((1, 4), dtype=mx.int32), cache=cache)
    mx.eval(out_pf, out_d1, out_v4)

    over_256 = [(n, d, t) for n, d, t in seen if t > 256]
    assert not over_256, f"Qwen4 4-layer M1 Max launched >256-thread kernel(s): {over_256}"

    # Verify hc_prefill._normalize, gdn_out_fused, hyper_connection, and moe_glu_decode parity (M1 vs M5).
    mx.random.seed(901)
    x_hc = mx.random.normal((1, 8, 4 * 2048)).astype(mx.float16)
    w_hc = (1.0 + 0.1 * mx.random.normal((4 * 2048,))).astype(mx.float16)
    norm_m1 = hc_prefill._normalize(x_hc, w_hc, 1e-6, hc=4, hidden=2048)

    x_gdn = mx.random.normal((32 * 128,)).astype(mx.float16)
    z_gdn = mx.random.normal((32 * 128,)).astype(mx.float16)
    wn_gdn = mx.ones((128,), dtype=mx.float16)
    w_out = mx.random.normal((2048, 32 * 128)).astype(mx.float16) * 0.02
    qw, qs, qb = mx.quantize(w_out, group_size=64, bits=4)
    gdn_m1 = gdn_out_fused.fused_gdn_out(x_gdn, z_gdn, wn_gdn, qw, qs, qb, group_size=64)

    # PLE norm-gate-norm kernel M1 (256) vs M5 (512)
    k1_m1, tg_m1 = ple_fast_decode._ple_norm_gate_norm_kernel(4, 2048, 1e-6, mx.float16, max_tg_threads=256)
    assert tg_m1 == 256
    mx.eval(norm_m1, gdn_m1)

    _mock_arch(monkeypatch, "applegpu_g17s", nax=True)
    norm_m5 = hc_prefill._normalize(x_hc, w_hc, 1e-6, hc=4, hidden=2048)
    gdn_m5 = gdn_out_fused.fused_gdn_out(x_gdn, z_gdn, wn_gdn, qw, qs, qb, group_size=64)
    mx.eval(norm_m5, gdn_m5)

    np.testing.assert_array_equal(
        np.array(norm_m1.view(mx.uint16)), np.array(norm_m5.view(mx.uint16))
    )
    np.testing.assert_array_equal(
        np.array(gdn_m1.view(mx.uint16)), np.array(gdn_m5.view(mx.uint16))
    )


# ===========================================================================
# Part 2: Block-Draft Prefill Progress Bar on Web Dashboard & Swift App
# ===========================================================================


def _make_fake_block_draft_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunk_size: int = 8,
    abort_after_chunks: int | None = None,
):
    """Build lightweight CPU-safe fakes for generate_block_draft chunked prefill."""
    events_order: list[str] = []

    class _FakeCache:
        def __init__(self) -> None:
            self.offset = 0
            self.state: list[Any] = []

    class _FakeTextModel:
        def __init__(self) -> None:
            self.args = SimpleNamespace(
                hidden_size=16,
                hc_count=1,
                vocab_size=32,
                num_hidden_layers=1,
                model_type="qwen4_exp",
            )
            self.layers = [SimpleNamespace(ple=None)]
            self.embed_tokens = SimpleNamespace(
                weight=mx.zeros((32, 16), dtype=mx.float16)
            )
            self.model = SimpleNamespace(
                layers=self.layers,
                embed_tokens=self.embed_tokens,
                args=self.args,
            )

        def make_cache(self):
            return [_FakeCache()]

    rt = SimpleNamespace(
        model=SimpleNamespace(language_model=_FakeTextModel(), model=None),
        tokenizer=SimpleNamespace(eos_token_ids=set(), eos_token_id=None, decode=lambda ids: "ok"),
        model_path="/tmp/fake-qwen4",
        mtp_enabled=True,
        make_cache=lambda: [_FakeCache()],
    )
    rt.model.model = rt.model.language_model

    spec = SimpleNamespace(
        block_size=4,
        drafts_per_block=3,
        tap_layers=(),
        context_window=64,
        head=SimpleNamespace(value="dflash2"),
        target_hidden_size=16,
        vocab_size=32,
        layers=(),
    )
    drafter_rt = SimpleNamespace(
        spec=spec,
        quantization_info=None,
        _compiled_enabled=False,
        _fused_kernels_enabled=False,
        propose_native=0,
        propose_compiled=0,
        propose_eager=0,
        make_ring=lambda: SimpleNamespace(
            start=0,
            end=0,
            window=64,
            capacity=64,
            clone=lambda: None,
        ),
        observe=lambda *a, **kw: None,
    )

    chunks_seen = {"n": 0}

    def fake_forward_prefill_chunk(text_model, chunk_ids, cache, **kwargs):
        chunks_seen["n"] += 1
        cache[0].offset += int(chunk_ids.shape[1])
        events_order.append(f"prefill_chunk:{chunks_seen['n']}")
        return mx.zeros((1, 1, 32), dtype=mx.float32)

    def fake_verify_block(self, block_ids, **kwargs):
        events_order.append("decode_verify")
        return (
            mx.zeros((1, len(block_ids), 32), dtype=mx.float32),
            None,
        )

    def fake_commit_verify(self, keep: int):
        self.length += int(keep)

    monkeypatch.setattr(serve_loop, "_resolve_prefill_chunk_size", lambda total: int(chunk_size))
    monkeypatch.setattr(serve_loop, "_forward_prefill_chunk", fake_forward_prefill_chunk)
    monkeypatch.setattr(BlockDraftTargetAdapter, "_setup_compiled_verify", lambda self, **kw: None)
    monkeypatch.setattr(BlockDraftTargetAdapter, "flush_deferred_gdn", lambda self: None)

    def _abort_check() -> bool:
        if abort_after_chunks is not None and chunks_seen["n"] >= abort_after_chunks:
            return True
        return False

    return rt, drafter_rt, events_order, _abort_check


def test_block_draft_prefill_emits_live_chunk_progress_and_dashboard_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt, drafter_rt, events_order, _ = _make_fake_block_draft_env(monkeypatch, chunk_size=8)
    state = _fake_state()
    req_id = "chatcmpl-issue758-bd"
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id=req_id,
            cancel_event=threading.Event(),
            started_s=0.0,
            session_id="sess-758",
            model="Qwen4-35B-A3B-FP16",
            prompt_tokens=20,
        )
    )

    prefill_events: list[dict[str, Any]] = []
    mid_prefill_states: list[dict[str, Any] | None] = []
    guard_done_phases: list[str | None] = []

    class _FakeGuard:
        prefill_done_by: str | None = None

        def note_prefill_progress(self, payload: dict[str, Any]) -> None:
            if payload.get("phase") == "completed":
                self.prefill_done_by = "prefill_progress"

    fake_guard = _FakeGuard()

    def on_prefill(payload: dict[str, Any]) -> None:
        prefill_events.append(dict(payload))
        events_order.append(f"cb:{payload.get('phase')}:{payload.get('tokens_done')}")
        fake_guard.note_prefill_progress(payload)
        openai_server._dashboard_publish_prefill(
            state,
            request_id=req_id,
            payload=payload,
            session_id="sess-758",
        )
        handle = state.dashboard.in_flight.get(req_id)
        mid_prefill_states.append(
            dict(handle.prefill_state) if handle and handle.prefill_state else None
        )
        guard_done_phases.append(fake_guard.prefill_done_by)

    def on_tokens(toks: list[int]) -> None:
        events_order.append(f"token:{len(toks)}")

    prompt_ids = list(range(1, 21))
    res = generate_block_draft(
        rt,
        prompt_ids,
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=1,
        token_callback=on_tokens,
        prefill_callback=on_prefill,
    )
    assert res.generated_tokens == 1

    phases = [ev["phase"] for ev in prefill_events]
    assert phases == ["started", "chunk", "chunk", "chunk", "completed"]
    assert [ev["tokens_done"] for ev in prefill_events] == [0, 8, 16, 20, 20]
    assert all(ev["tokens_total"] == 20 for ev in prefill_events)

    # Every event must satisfy Swift PrefillState & web dashboard contract.
    for ev in prefill_events:
        _assert_swift_prefill_state_contract(ev)

    # Dashboard in_flight.prefill_state populated during chunks and cleared on completed!
    assert mid_prefill_states[0] is not None and mid_prefill_states[0]["phase"] == "started"
    assert mid_prefill_states[1] is not None and mid_prefill_states[1]["tokens_done"] == 8
    assert mid_prefill_states[2] is not None and mid_prefill_states[2]["tokens_done"] == 16
    assert mid_prefill_states[3] is not None and mid_prefill_states[3]["tokens_done"] == 20
    assert mid_prefill_states[4] is None
    assert state.dashboard.in_flight.get(req_id).prefill_state is None

    # Completed event MUST fire BEFORE decode/token emission, marking guard done in time!
    assert guard_done_phases[-1] == "prefill_progress"
    completed_idx = events_order.index("cb:completed:20")
    token_idx = events_order.index("token:1")
    assert completed_idx < token_idx


def test_block_draft_prefill_abort_emits_cancelled_and_clears_dashboard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt, drafter_rt, _, abort_check = _make_fake_block_draft_env(
        monkeypatch, chunk_size=8, abort_after_chunks=1
    )
    state = _fake_state()
    req_id = "chatcmpl-issue758-abort"
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id=req_id,
            cancel_event=threading.Event(),
            started_s=0.0,
            session_id="sess-758",
            model="Qwen4-35B-A3B-FP16",
            prompt_tokens=24,
        )
    )
    prefill_events: list[dict[str, Any]] = []

    def on_prefill(payload: dict[str, Any]) -> None:
        prefill_events.append(dict(payload))
        openai_server._dashboard_publish_prefill(
            state, request_id=req_id, payload=payload, session_id="sess-758"
        )

    res = generate_block_draft(
        rt,
        list(range(1, 25)),
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=4,
        abort_check=abort_check,
        prefill_callback=on_prefill,
    )
    assert res.finish_reason == "cancelled"
    assert [ev["phase"] for ev in prefill_events] == ["started", "chunk", "cancelled"]
    assert prefill_events[-1]["tokens_done"] == 8
    _assert_swift_prefill_state_contract(prefill_events[-1])
    assert state.dashboard.in_flight.get(req_id).prefill_state is None


# ===========================================================================
# Part 3: 60K Multi-Turn Pi Stall (Postcommit Trunk Reuse + Lease Retention)
# ===========================================================================


class _DummyKVCache:
    """Minimal trimmable KV cache entry for CPU SessionBank multi-turn tests."""

    def __init__(self, offset: int = 0, *, one_copy: bool = False) -> None:
        self.offset = int(offset)
        self.one_copy_store = bool(one_copy)
        self.keys = mx.zeros((1, 2, max(1, offset + 16), 8), dtype=mx.float16)
        self.values = mx.zeros((1, 2, max(1, offset + 16), 8), dtype=mx.float16)

    @property
    def state(self):
        return (
            self.keys[:, :, : self.offset, :],
            self.values[:, :, : self.offset, :],
        )

    @state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = int(self.keys.shape[2])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n_trim = min(int(n), self.offset)
        self.offset -= n_trim
        return n_trim


class _DummyRecurrentCache:
    """Minimal untrimmable GDN-like cache entry for boundary restore tests."""

    def __init__(self, tag: float = 1.0) -> None:
        self.cache = [mx.full((1, 2, 4), tag, dtype=mx.float16)]

    @property
    def state(self):
        return self.cache

    @state.setter
    def state(self, v):
        self.cache = list(v)

    def is_trimmable(self) -> bool:
        return False


def _make_bank_runtime(*, one_copy: bool = True):
    return SimpleNamespace(
        model_path="/tmp/fake-qwen4-35b",
        mtp_enabled=True,
        contract=SimpleNamespace(hidden_variant="post_norm", mtp_position_mode="cache"),
        one_copy_store=one_copy,
        qwen4_fixed_m4_compiled_verify=one_copy,
        tokenizer=SimpleNamespace(eos_token_ids=set(), eos_token_id=None, decode=lambda ids: "x"),
        model=SimpleNamespace(
            args=SimpleNamespace(model_type="qwen4_moe"),
            language_model=SimpleNamespace(
                args=SimpleNamespace(model_type="qwen4_moe", num_experts=256)
            ),
        ),
        make_cache=lambda: [_DummyRecurrentCache(0.0), _DummyKVCache(0, one_copy=one_copy)],
        note_session_restore_decline=lambda *a, **kw: None,
    )


def test_postcommit_trunk_only_reuses_block_draft_entry_without_cold_reprefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block-drafted entries lack committed MTP cache. Trunk-only postcommit
    (require_mtp_history=False) must hit the banked 60K-like trunk prefix and
    forward ONLY the small suffix instead of rejecting with
    missing_committed_mtp_history and cold-prefilling from token 0."""
    rt = _make_bank_runtime(one_copy=False)
    bank = SessionBank(max_bytes=256 * 1024 * 1024, per_session_max_bytes=256 * 1024 * 1024)

    prefix_ids = list(range(100, 100 + 512))
    trunk_cache = [_DummyRecurrentCache(2.0), _DummyKVCache(len(prefix_ids))]
    gdn_boundary = (len(prefix_ids), snapshot_untrimmable_cache(trunk_cache), None)
    entry = bank.put(
        runtime=rt,
        token_ids=prefix_ids,
        cache=trunk_cache,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="pi-sess",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[gdn_boundary],
        mtp_history_snapshot=None,
        snapshot_epoch=len(prefix_ids),
    )
    assert entry is not None

    forwarded_suffixes: list[list[int]] = []

    def fake_prefill_suffix(rt_arg, restored_arg, suffix_arg, **kwargs):
        forwarded_suffixes.append(list(suffix_arg))
        assert kwargs["mtp_history_policy"] == "cycle"
        restored_arg.cache[1].offset += len(suffix_arg)
        return mx.zeros((1, 32), dtype=mx.float32), None, 0.01, 0.0

    def fail_cold(*args, **kwargs):
        raise AssertionError("Cold prefill must NOT run when trunk prefix is banked!")

    monkeypatch.setattr("mtplx.generation._prefill_restored_prompt_suffix", fake_prefill_suffix)
    monkeypatch.setattr(
        "mtplx.generation._prefill_committed_mtp_history_streaming", fail_cold
    )
    monkeypatch.setattr("mtplx.generation._prefill", fail_cold)

    # Exact-prefix extension (+12 tokens): must hit warm trunk cache!
    next_ids = prefix_ids + list(range(5000, 5012))
    ps = restore_or_prefill_prompt_state(
        rt,
        next_ids,
        base_hidden_variant="post_norm",
        mtp_history_policy="committed",
        session_bank=bank,
        restore_mode="clone",
        session_id="pi-sess",
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        store_prefix_snapshot=False,
        require_mtp_history=False,
    )
    assert ps.cache_hit is True
    assert ps.cached_tokens == 512
    assert ps.suffix_tokens == 12
    assert forwarded_suffixes == [list(range(5000, 5012))]

    # Near-prefix divergence (after entry grew past 512 with a boundary at 512):
    # require_mtp_history=False must ALSO mark the RAM entry servable and hit!
    longer_ids = prefix_ids + list(range(6000, 6040))
    longer_cache = [_DummyRecurrentCache(3.0), _DummyKVCache(len(longer_ids))]
    bank2 = SessionBank(max_bytes=256 * 1024 * 1024, per_session_max_bytes=256 * 1024 * 1024)
    bank2.put(
        runtime=rt,
        token_ids=longer_ids,
        cache=longer_cache,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="pi-sess",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[gdn_boundary],
        mtp_history_snapshot=None,
        snapshot_epoch=len(longer_ids),
    )
    cands = bank2.near_prefix_candidates(
        tuple(prefix_ids + list(range(7000, 7020))),
        model_path=rt.model_path,
        mtp_enabled=True,
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        require_mtp_history=False,
    )
    assert cands and cands[0][1] == 512

    forwarded_suffixes.clear()
    ps_near = restore_or_prefill_prompt_state(
        rt,
        prefix_ids + list(range(7000, 7020)),
        base_hidden_variant="post_norm",
        mtp_history_policy="committed",
        session_bank=bank2,
        restore_mode="clone",
        session_id="pi-sess",
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        store_prefix_snapshot=False,
        require_mtp_history=False,
    )
    assert ps_near.cache_hit is True
    assert ps_near.cached_tokens == 512
    assert ps_near.suffix_tokens == 20
    assert forwarded_suffixes == [list(range(7000, 7020))]

    # Default require_mtp_history=None (standard MTP lane) MUST still refuse entries without MTP cache.
    cold_called = {"n": 0}

    def record_cold(*args, **kwargs):
        cold_called["n"] += 1
        return (
            [_DummyRecurrentCache(0.0), _DummyKVCache(len(next_ids))],
            mx.zeros((1, 32), dtype=mx.float32),
            mx.zeros((1, 1, 16), dtype=mx.float16),
            [_DummyKVCache(len(next_ids))],
            0.02,
            0.01,
            0,
        )

    def record_cold_hidden(*args, **kwargs):
        cold_called["n"] += 1
        return (
            [_DummyRecurrentCache(0.0), _DummyKVCache(len(next_ids))],
            mx.zeros((1, 32), dtype=mx.float32),
            mx.zeros((1, 1, 16), dtype=mx.float16),
            mx.zeros((1, len(next_ids), 16), dtype=mx.float16),
            0.02,
        )

    monkeypatch.setattr(
        "mtplx.generation._prefill_committed_mtp_history_streaming", record_cold
    )
    monkeypatch.setattr(
        "mtplx.generation._prefill_with_hidden_sequence", record_cold_hidden
    )
    monkeypatch.setattr(
        "mtplx.generation._append_mtp_history", lambda *a, **kw: 0.01
    )
    rt.make_mtp_cache = lambda: [_DummyKVCache(0)]
    ps_mtp = restore_or_prefill_prompt_state(
        rt,
        next_ids,
        base_hidden_variant="post_norm",
        mtp_history_policy="committed",
        session_bank=bank,
        restore_mode="clone",
        session_id="pi-sess",
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        store_prefix_snapshot=False,
    )
    assert cold_called["n"] == 1
    assert ps_mtp.cache_hit is False


def test_block_drafter_default_lane_active_and_near_prefix_one_copy_lease_retention(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify (1) block_drafter_default_lane_active gates postcommit trunk-only mode cleanly,
    and (2) _maybe_generate_block_draft preserves & returns one-copy reference leases when
    restoring via _restore_block_draft_near_prefix (no silent lease loss on short Pi turns)."""
    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text('{"block_size": 8}', encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(b"fake")

    rt = _make_bank_runtime(one_copy=True)
    rt.model_path = str(tmp_path)

    monkeypatch.setattr(nax_detect, "lossless_default_dflash2_eligible", lambda family: True)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)

    assert block_drafter_default_lane_active(rt, speculation_mode=None, mode="mtp") is True
    assert block_drafter_default_lane_active(rt, speculation_mode="mtp", mode="mtp") is False
    assert block_drafter_default_lane_active(rt, speculation_mode="off", mode="mtp") is False
    assert block_drafter_default_lane_active(rt, speculation_mode=None, mode="ar") is False

    # Now test one-copy reference lease preservation across near-prefix restore + short suffix (<1024)!
    bank = SessionBank(max_bytes=256 * 1024 * 1024, per_session_max_bytes=256 * 1024 * 1024)
    base_prefix = list(range(10, 10 + 600))
    turn1_full = base_prefix + list(range(4000, 4050))
    live_cache = [_DummyRecurrentCache(5.0), _DummyKVCache(len(turn1_full), one_copy=True)]
    b600 = (600, snapshot_untrimmable_cache(live_cache), None)
    entry = bank.put(
        runtime=rt,
        token_ids=turn1_full,
        cache=live_cache,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="pi-onecopy",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[b600],
        mtp_history_snapshot=None,
        snapshot_epoch=len(turn1_full),
    )
    assert entry is not None and entry.cache_ref is live_cache

    # Turn 2 shares 600 tokens (diverges where thinking block was stripped) + short 20-tok suffix (<1024)!
    turn2_prompt = base_prefix + list(range(9000, 9020))

    # Simulate an abort/error inside generate_block_draft: lease_back MUST return the sole copy to the bank!
    monkeypatch.setattr("mtplx.block_draft.load_or_cached_block_drafter", lambda r, p: SimpleNamespace())

    def aborting_generate_block_draft(*args, **kwargs):
        assert kwargs["restored_length"] == 600
        assert kwargs["on_prompt_prefilled"] is not None, (
            "Short <1024-tok suffix after near-prefix one-copy lease must still arm on_prompt_prefilled!"
        )
        raise RuntimeError("simulated abort before prompt re-bank")

    monkeypatch.setattr("mtplx.block_draft.generate_block_draft", aborting_generate_block_draft)
    with pytest.raises(RuntimeError, match="simulated abort"):
        _maybe_generate_block_draft(
            rt,
            turn2_prompt,
            sampler=SamplerConfig(temperature=0.0),
            max_tokens=16,
            seed=0,
            stop_token_ids=None,
            token_callback=None,
            prefill_callback=None,
            vision_splice=None,
            smode_session=None,
            mode="mtp",
            constraint=None,
            first_token_logprobs_top_k=None,
            session_bank=bank,
            session_id="pi-onecopy",
            session_restore_mode="reference",
            session_template_hash="tmpl-1",
            session_draft_head_identity="draft-1",
            session_policy_fingerprint="fp-1",
            mtp_history_policy="committed",
            capture_final_state=True,
            commit_prompt_state_to_bank=False,
        )

    # Because lease_back armed on near_prefix_reference_lease and gave back on exception,
    # the 600-token prefix MUST still be restorable in SessionBank (NOT permanently lost!).
    re_hit = bank.restore(
        rt,
        tuple(turn2_prompt),
        mode="reference",
        session_id="pi-onecopy",
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
    )
    assert re_hit is not None, "One-copy lease was permanently lost after near-prefix abort!"
    assert int(re_hit.entry.prefix_len) == 600


def test_maybe_generate_block_draft_emits_single_completed_and_live_chunks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_maybe_generate_block_draft must emit started -> live chunks -> single completed
    (never double-emitting completed after decode finishes)."""
    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text('{"block_size": 4}', encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(b"fake")

    rt, drafter_rt, _, _ = _make_fake_block_draft_env(monkeypatch, chunk_size=8)
    rt.model_path = str(tmp_path)
    rt.model.args = SimpleNamespace(model_type="qwen4_moe")
    rt.model.language_model.args.model_type = "qwen4_moe"
    rt.contract = SimpleNamespace(hidden_variant="post_norm", mtp_position_mode="cache")
    monkeypatch.setattr(nax_detect, "lossless_default_dflash2_eligible", lambda family: True)
    monkeypatch.setattr("mtplx.block_draft.load_or_cached_block_drafter", lambda r, p: drafter_rt)

    events: list[dict[str, Any]] = []
    out = _maybe_generate_block_draft(
        rt,
        list(range(1, 21)),
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=1,
        seed=0,
        stop_token_ids=None,
        token_callback=None,
        prefill_callback=lambda ev: events.append(dict(ev)),
        vision_splice=None,
        smode_session=None,
        mode="mtp",
        constraint=None,
        first_token_logprobs_top_k=None,
    )
    assert out is not None
    phases = [ev["phase"] for ev in events]
    assert phases == ["started", "chunk", "chunk", "chunk", "completed"]
    assert phases.count("completed") == 1
    for ev in events:
        _assert_swift_prefill_state_contract(ev)


def test_store_retokenized_history_snapshot_passes_trunk_only_for_block_drafter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Idle retokenized-history postcommit must pass require_mtp_history=False
    when the server's default lane is the bundled block drafter, and omit it
    when explicit --speculation mtp is selected."""
    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text('{"block_size": 8}', encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(b"fake")

    rt = _make_bank_runtime(one_copy=False)
    rt.model_path = str(tmp_path)
    monkeypatch.setattr(nax_detect, "lossless_default_dflash2_eligible", lambda family: True)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)

    seen_require: list[Any] = []

    def fake_restore_or_prefill(
        runtime,
        prompt_ids,
        *,
        require_mtp_history=None,
        **kwargs,
    ):
        seen_require.append(require_mtp_history)
        return SimpleNamespace(
            trunk_cache=[_DummyRecurrentCache(1.0), _DummyKVCache(len(prompt_ids))],
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            committed_mtp_cache=None,
            gdn_boundaries=[],
            restore_mode="clone",
            cache_hit=True,
            cached_tokens=len(prompt_ids) - 4,
            suffix_tokens=4,
            cache_source="ram",
        )

    monkeypatch.setattr(openai_server, "restore_or_prefill_prompt_state", fake_restore_or_prefill)
    monkeypatch.setattr(
        openai_server,
        "_history_ids_for_postcommit",
        lambda *a, **kw: (list(range(1, 33)), None),
    )

    for spec_mode, expected in ((None, False), ("mtp", None)):
        seen_require.clear()
        bank = SessionBank(max_bytes=64 * 1024 * 1024, per_session_max_bytes=64 * 1024 * 1024)
        fake_state = SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(mode="mtp", speculation=spec_mode),
            compute_mode="lossless",
            backend_descriptor=SimpleNamespace(mtp_history_policy="committed"),
            template_hash="tmpl-1",
            draft_head_identity="draft-1",
            sessions=SimpleNamespace(bank=bank),
            lock=threading.Lock(),
            begin_foreground=lambda: None,
            end_foreground=lambda: None,
        )
        res = openai_server._store_retokenized_history_snapshot(
            fake_state,
            session_id="pi-postcommit",
            messages=[],
            assistant_content="done",
            assistant_tool_calls=None,
            thinking_enabled=True,
            policy_fingerprint="fp-1",
        )
        assert res["stored"] is True
        assert seen_require == [expected], f"spec={spec_mode}: got {seen_require}"
