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

#: The smallest file that reads as weights: a header without tensors.
NO_TENSORS = (2).to_bytes(8, "little") + b"{}"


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
        _resolve_width=lambda width: width,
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


def _append_rows(cache: _DummyKVCache, rows: int) -> None:
    cache.keys = cache.values = mx.zeros((1, 2, cache.offset + rows, 8), dtype=mx.float16)
    cache.offset += rows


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
    (drafter_dir / "model.safetensors").write_bytes(NO_TENSORS)

    rt = _make_bank_runtime(one_copy=True)
    rt.model_path = str(tmp_path)

    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 64 << 30)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")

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

    # Strict committed-MTP exact restore must refuse a trunk-only lease without
    # consuming it, while trunk-only block-draft restore (require_mtp_history=False)
    # recovers the 600-token prefix cleanly.
    strict_miss = bank.restore(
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
    assert strict_miss is None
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
        require_mtp_history=False,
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
    (drafter_dir / "model.safetensors").write_bytes(NO_TENSORS)

    rt, drafter_rt, _, _ = _make_fake_block_draft_env(monkeypatch, chunk_size=8)
    rt.model_path = str(tmp_path)
    rt.model.args = SimpleNamespace(model_type="qwen4_moe")
    rt.model.language_model.args.model_type = "qwen4_moe"
    rt.contract = SimpleNamespace(hidden_variant="post_norm", mtp_position_mode="cache")
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 64 << 30)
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
    (drafter_dir / "model.safetensors").write_bytes(NO_TENSORS)

    rt = _make_bank_runtime(one_copy=False)
    rt.model_path = str(tmp_path)
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 64 << 30)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")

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


# ===========================================================================
# Part 4: Review Round 1 Fixes (P1 #1-#6 + P2a/P2b)
# ===========================================================================


def test_p1_1_trunk_only_suffix_advance_clears_stale_committed_mtp_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1 #1: Extending an entry that already holds committed MTP history with
    require_mtp_history=False (cycle forward policy) MUST clear committed_mtp_cache
    instead of publishing a stale 31-row cache stamped with a 36-token epoch."""
    from mtplx.cache_state import snapshot_cache

    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text('{"block_size": 8}', encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(NO_TENSORS)

    rt = _make_bank_runtime(one_copy=False)
    rt.model_path = str(tmp_path)
    rt.make_mtp_cache = lambda: [_DummyKVCache(0)]
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 64 << 30)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")

    # Exact-prefix path: 32-token entry with real 31-row committed MTP history -> +4 = 36 tokens.
    bank = SessionBank(max_bytes=128 * 1024 * 1024, per_session_max_bytes=128 * 1024 * 1024)
    prefix32 = list(range(10, 42))
    trunk32 = [_DummyRecurrentCache(2.0), _DummyKVCache(32)]
    mtp31 = [_DummyKVCache(31)]
    entry32 = bank.put(
        runtime=rt,
        token_ids=prefix32,
        cache=trunk32,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 16), dtype=mx.float16),
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="sess-p1-1",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[(32, snapshot_untrimmable_cache(trunk32), None)],
        mtp_history_snapshot=snapshot_cache(mtp31),
        snapshot_epoch=32,
        mtp_snapshot_epoch=32,
    )
    assert entry32 is not None and entry32.mtp_history_snapshot is not None

    def fake_prefill_suffix(rt_arg, restored_arg, suffix_arg, **kwargs):
        if kwargs["mtp_history_policy"] == "committed":
            # An ordinary request may extend an entry through its own history only.
            assert int(restored_arg.mtp_history_cache[0].offset) == 31
            _append_rows(restored_arg.mtp_history_cache[0], len(suffix_arg))
        else:
            assert kwargs["mtp_history_policy"] == "cycle"
            assert restored_arg.mtp_history_cache is None
        restored_arg.cache[1].offset += len(suffix_arg)
        return mx.zeros((1, 32), dtype=mx.float32), mx.zeros((1, 1, 16), dtype=mx.float16), 0.01, 0.0

    monkeypatch.setattr("mtplx.generation._prefill_restored_prompt_suffix", fake_prefill_suffix)

    prompt36 = prefix32 + [901, 902, 903, 904]
    ps_exact = restore_or_prefill_prompt_state(
        rt,
        prompt36,
        base_hidden_variant="post_norm",
        mtp_history_policy="committed",
        session_bank=bank,
        restore_mode="clone",
        session_id="sess-p1-1",
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        store_prefix_snapshot=False,
        require_mtp_history=False,
    )
    assert ps_exact.cache_hit is True
    assert ps_exact.cached_tokens == 32
    assert ps_exact.suffix_tokens == 4
    assert ps_exact.committed_mtp_cache is None

    # The idle save extends the chat's newest state, and this one carries the draft history: both grow
    # together, 35 rows for 36 tokens, never the 31 old rows under the new length.
    monkeypatch.setattr(
        openai_server,
        "_history_ids_for_postcommit",
        lambda *a, **kw: (list(prompt36), None),
    )
    fake_state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
        compute_mode="lossless",
        backend_descriptor=SimpleNamespace(mtp_history_policy="committed"),
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        sessions=SimpleNamespace(bank=bank),
        lock=threading.Lock(),
        begin_foreground=lambda: None,
        end_foreground=lambda: None,
    )
    post_res = openai_server._store_retokenized_history_snapshot(
        fake_state,
        session_id="sess-p1-1",
        messages=[],
        assistant_content="done",
        assistant_tool_calls=None,
        thinking_enabled=True,
        policy_fingerprint="fp-1",
    )
    assert post_res["stored"] is True
    stored36 = bank._entries.get(tuple(prompt36))
    assert stored36 is not None
    assert [int(rows.shape[2]) for rows in stored36.mtp_history_snapshot.states[0]] == [35, 35]
    assert stored36.mtp_snapshot_epoch == 36

    # Subsequent ordinary committed-MTP request for prompt36 must NOT receive a stale 31-row cache.
    cold_ran: list[int] = []

    def fake_cold_mtp(rt_arg, pids, **kwargs):
        cold_ran.append(len(pids))
        return (
            [_DummyRecurrentCache(2.0), _DummyKVCache(len(pids))],
            mx.zeros((1, 32), dtype=mx.float32),
            mx.zeros((1, 1, 16), dtype=mx.float16),
            [_DummyKVCache(len(pids) - 1)],
            0.01,
            0.01,
            0,
        )

    monkeypatch.setattr(
        "mtplx.generation._prefill_committed_mtp_history_streaming", fake_cold_mtp
    )
    ps_ord = restore_or_prefill_prompt_state(
        rt,
        prompt36,
        base_hidden_variant="post_norm",
        mtp_history_policy="committed",
        session_bank=bank,
        restore_mode="clone",
        session_id="sess-p1-1",
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        store_prefix_snapshot=False,
    )
    # It starts from the save. Nothing is read again from the start.
    assert ps_ord.committed_mtp_cache is not None
    assert int(ps_ord.committed_mtp_cache[0].offset) == 35
    assert cold_ran == []

    # Near-prefix path: 600-token entry with 599-row committed MTP history + boundary at 512 -> 512+4 = 516.
    bank_near = SessionBank(max_bytes=128 * 1024 * 1024, per_session_max_bytes=128 * 1024 * 1024)
    shared512 = list(range(100, 100 + 512))
    full600 = shared512 + list(range(3000, 3088))
    trunk600 = [_DummyRecurrentCache(3.0), _DummyKVCache(600)]
    b512 = (512, snapshot_untrimmable_cache(trunk600), mx.zeros((1, 1, 16), dtype=mx.float16))
    entry600 = bank_near.put(
        runtime=rt,
        token_ids=full600,
        cache=trunk600,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 16), dtype=mx.float16),
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="sess-p1-1-near",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[b512],
        mtp_history_snapshot=snapshot_cache([_DummyKVCache(599)]),
        snapshot_epoch=600,
        mtp_snapshot_epoch=600,
    )
    assert entry600 is not None
    ps_near = restore_or_prefill_prompt_state(
        rt,
        shared512 + [8001, 8002, 8003, 8004],
        base_hidden_variant="post_norm",
        mtp_history_policy="committed",
        session_bank=bank_near,
        restore_mode="clone",
        session_id="sess-p1-1-near",
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        store_prefix_snapshot=False,
        require_mtp_history=False,
    )
    assert ps_near.cache_hit is True
    assert ps_near.cached_tokens == 512
    assert ps_near.suffix_tokens == 4
    assert ps_near.committed_mtp_cache is None


def test_p1_2_block_draft_admission_credits_60k_trunk_lease_and_admits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1 #2: On a 64 GiB Mac (45.5 GiB baseline / 48 GiB limit), a block-draft
    request with a 60,050-token trunk-only lease (checkpoint at 60,000) must
    credit 60,000 cached tokens and ADMIT a 60,020-token request instead of
    releasing the lease and raising HTTP 507, while bypass-block-drafter MTP
    requests still require committed MTP history."""
    from mtplx.generation import block_drafter_request_lane_active

    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text('{"block_size": 8}', encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(NO_TENSORS)

    rt = _make_bank_runtime(one_copy=True)
    rt.model_path = str(tmp_path)
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 64 << 30)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")

    # Verify per-request lane eligibility mirrors _maybe_generate_block_draft bypasses.
    assert block_drafter_request_lane_active(
        rt, speculation_mode="auto", mode="mtp", sampler=SamplerConfig(temperature=0.0)
    ) is True
    assert block_drafter_request_lane_active(
        rt, speculation_mode="auto", mode="mtp", constraint=object()
    ) is False
    assert block_drafter_request_lane_active(
        rt, speculation_mode="auto", mode="mtp", first_token_logprobs_top_k=5
    ) is False
    assert block_drafter_request_lane_active(
        rt, speculation_mode="mtp", mode="mtp"
    ) is False
    assert block_drafter_request_lane_active(
        rt, speculation_mode="auto", mode="mtp", repetition_stop=True
    ) is False
    assert block_drafter_request_lane_active(
        rt, speculation_mode="auto", mode="mtp", stream_mode=True
    ) is False

    gib = 1024**3
    bank = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
    shared_60k = list(range(1, 60_001))
    lease_tokens = shared_60k + list(range(200_000, 200_050))
    req_tokens = shared_60k + list(range(300_000, 300_020))

    live_cache = [_DummyRecurrentCache(4.0), _DummyKVCache(60_050, one_copy=True)]
    b60k = (60_000, snapshot_untrimmable_cache(live_cache), None)
    entry = bank.put(
        runtime=rt,
        token_ids=lease_tokens,
        cache=live_cache,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="pi-64gb",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[b60k],
        mtp_history_snapshot=None,
        snapshot_epoch=len(lease_tokens),
        nbytes_override=int(2.2 * gib),
    )
    assert entry is not None

    base_identity = {
        "model_path": str(rt.model_path),
        "mtp_enabled": True,
        "template_hash": "tmpl-1",
        "mtp_history_policy": "committed",
        "draft_head_identity": "draft-1",
        "policy_fingerprint": "fp-1",
    }
    # Ordinary committed MTP still sees 0 reuse (must not credit trunk-only lease).
    plan_mtp = bank.restore_plan(req_tokens, near_prefix=True, **base_identity)
    assert plan_mtp["reuse_tokens"] == 0
    assert plan_mtp["keys"] == set()

    # Block-draft trunk-only lane credits all 60,000 tokens and protects the lease.
    bd_identity = {**base_identity, "require_mtp_history": False}
    plan_bd = bank.restore_plan(req_tokens, near_prefix=True, **bd_identity)
    assert plan_bd["reuse_tokens"] == 60_000
    assert plan_bd["mode"] == "near_prefix"
    assert entry.token_ids in plan_bd["keys"]

    # Production _prefill_admission_shed with synthetic 45.5 GiB baseline / 48 GiB limit.
    # Qwen4-35B-A3B geometry (~48 KiB KV + aux per token -> 60K cold > 2.8 GiB, > 2.5 GiB room).
    monkeypatch.setattr(
        openai_server,
        "_mlx_memory_stats_live",
        lambda: {
            "ok": True,
            "active_memory_bytes": int(45.5 * gib),
            "cache_memory_bytes": 0,
        },
    )
    monkeypatch.setattr(openai_server, "_read_system_memory", lambda: None)

    state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
        compute_mode="lossless",
        metal_memory_caps={"memory_limit_bytes": int(48 * gib)},
        memory_plan=SimpleNamespace(
            kv_bytes_per_token_effective=40 * 1024,
            aux_bytes_per_token=12 * 1024,
            prefill_transient_bytes_per_token=0,
        ),
        sessions=SimpleNamespace(bank=bank),
        dashboard=SimpleNamespace(),
    )

    pricing_bd: dict[str, Any] = {}
    receipt_bd = openai_server._prefill_admission_shed(
        state,
        prompt_ids=req_tokens,
        session_bank=bank,
        session_id="pi-64gb",
        max_new_tokens=256,
        mtp_depth=3,
        restore_mode="reference",
        commit_prompt_prefix=False,
        restore_identity=bd_identity,
        pricing=pricing_bd,
    )
    assert receipt_bd is None or not receipt_bd.get("refused"), f"unexpected 507: {receipt_bd}"
    assert entry.token_ids in bank._entries, "usable 60K trunk lease must NOT be released!"

    # Control: bypass-block-drafter MTP request without require_mtp_history=False refuses on 0 reuse.
    pricing_mtp: dict[str, Any] = {}
    receipt_mtp = openai_server._prefill_admission_shed(
        state,
        prompt_ids=req_tokens,
        session_bank=bank,
        session_id="pi-64gb",
        max_new_tokens=256,
        mtp_depth=3,
        restore_mode="reference",
        commit_prompt_prefix=False,
        restore_identity=base_identity,
        pricing=pricing_mtp,
    )
    assert receipt_mtp is not None and receipt_mtp.get("refused") is True
    assert receipt_mtp.get("reusable_prefix_tokens") == 0


def test_p1_3_exact_ssd_trunk_only_prefix_restores_without_cold_prefill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1 #3: An SSD-only 512-token exact trunk prefix + 4-token suffix must
    restore 512 tokens from SSD and prefill ONLY 4 tokens when require_mtp_history=False
    (both hidden-free and hidden-present-no-MTP), while ordinary MTP still rejects
    them with ssd_missing_mtp_generation_state / ssd_missing_mtp_history."""
    from mtplx.cache_bank.cold_tier import SessionBankColdTier

    rt = _make_bank_runtime(one_copy=False)
    rt.model_path = str(tmp_path / "model")

    prefix512 = list(range(500, 500 + 512))
    prompt516 = prefix512 + [9901, 9902, 9903, 9904]

    for case_name, stored_hidden, expected_mtp_miss in (
        ("hidden_free", None, "ssd_missing_mtp_generation_state"),
        (
            "hidden_present_no_mtp",
            mx.zeros((1, 1, 16), dtype=mx.float16),
            "ssd_missing_mtp_history",
        ),
    ):
        cold_dir = tmp_path / f"ssd_{case_name}"
        cold_tier = SessionBankColdTier(
            base_dir=cold_dir,
            mode="on",
            max_bytes=256 * 1024 * 1024,
            min_prefix_tokens=64,
        )
        bank = SessionBank(
            max_bytes=128 * 1024 * 1024,
            per_session_max_bytes=128 * 1024 * 1024,
            cold_tier=cold_tier,
        )
        trunk512 = [_DummyRecurrentCache(2.5), _DummyKVCache(512)]
        entry = bank.put(
            runtime=rt,
            token_ids=prefix512,
            cache=trunk512,
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=stored_hidden,
            hidden_variant="post_norm",
            keep_live_ref=False,
            session_id=f"ssd-{case_name}",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            gdn_boundaries=[(512, snapshot_untrimmable_cache(trunk512), None)],
            mtp_history_snapshot=None,
            snapshot_epoch=512,
        )
        assert entry is not None
        assert cold_tier.flush(timeout_s=10.0) is True
        # Clear RAM so the 512-token prefix exists ONLY on SSD.
        bank._entries.clear()

        # cold_exact_prefix_len honors require_mtp_history=False for suffix extension.
        assert (
            bank.cold_exact_prefix_len(
                prompt516,
                model_path=str(rt.model_path),
                mtp_enabled=True,
                hidden_variant="post_norm",
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                require_mtp_history=False,
            )
            == 512
        )

        # Strict ordinary MTP (require_mtp_history=True / default) still rejects cleanly.
        strict_hit = bank.restore(
            rt,
            prompt516,
            mode="clone",
            session_id=f"ssd-{case_name}",
            hidden_variant="post_norm",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
        )
        assert strict_hit is None
        assert bank.last_miss_reason == expected_mtp_miss

        # Trunk-only restore_or_prefill_prompt_state must restore all 512 tokens from SSD
        # and forward ONLY the 4-token suffix!
        forwarded: list[list[int]] = []

        def fake_suffix(rt_arg, restored_arg, suffix_arg, **kwargs):
            forwarded.append(list(suffix_arg))
            assert kwargs["mtp_history_policy"] == "cycle"
            restored_arg.cache[1].offset += len(suffix_arg)
            return mx.zeros((1, 32), dtype=mx.float32), None, 0.01, 0.0

        def fail_cold(*args, **kwargs):
            raise AssertionError(f"{case_name}: cold prefill must NOT run for exact SSD prefix!")

        monkeypatch.setattr("mtplx.generation._prefill_restored_prompt_suffix", fake_suffix)
        monkeypatch.setattr("mtplx.generation._prefill_committed_mtp_history_streaming", fail_cold)
        monkeypatch.setattr("mtplx.generation._prefill", fail_cold)

        ps = restore_or_prefill_prompt_state(
            rt,
            prompt516,
            base_hidden_variant="post_norm",
            mtp_history_policy="committed",
            session_bank=bank,
            restore_mode="clone",
            session_id=f"ssd-{case_name}",
            template_hash="tmpl-1",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            store_prefix_snapshot=False,
            require_mtp_history=False,
        )
        assert ps.cache_hit is True, case_name
        assert ps.ssd_cache_hit is True, case_name
        assert ps.cached_tokens == 512, case_name
        assert ps.suffix_tokens == 4, case_name
        assert forwarded == [[9901, 9902, 9903, 9904]], case_name
        cold_tier.close()

    # Preserve exact-length seed check: if logits is None and lookup_len <= record_len,
    # even require_mtp_history=False must reject with ssd_missing_mtp_generation_state.
    cold_seed_dir = tmp_path / "ssd_no_logits"
    cold_seed = SessionBankColdTier(
        base_dir=cold_seed_dir,
        mode="on",
        max_bytes=256 * 1024 * 1024,
        min_prefix_tokens=64,
    )
    bank_seed = SessionBank(
        max_bytes=128 * 1024 * 1024,
        per_session_max_bytes=128 * 1024 * 1024,
        cold_tier=cold_seed,
    )
    trunk512 = [_DummyRecurrentCache(2.5), _DummyKVCache(512)]
    bank_seed.put(
        runtime=rt,
        token_ids=prefix512,
        cache=trunk512,
        logits=None,
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="ssd-no-logits",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[(512, snapshot_untrimmable_cache(trunk512), None)],
        mtp_history_snapshot=None,
        snapshot_epoch=512,
    )
    assert cold_seed.flush(timeout_s=10.0) is True
    bank_seed._entries.clear()
    exact_no_logits = bank_seed.restore(
        rt,
        prefix512,
        mode="clone",
        session_id="ssd-no-logits",
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        require_mtp_history=False,
    )
    assert exact_no_logits is None
    assert bank_seed.last_miss_reason == "ssd_missing_mtp_generation_state"
    cold_seed.close()


def test_p1_4_ple_256_thread_bit_exact_fp16_witness_gpu() -> None:
    """P1 #4: 256-thread PLE norm/gate/conv kernel must preserve the logical
    512-lane reduction tree and emit BIT-IDENTICAL FP16 words (0xcb97 == 0xcb97,
    0 ULP diff) on the exact adversarial witness as well as random BF16/FP16."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.fail("Metal GPU required for PLE 256-thread bit-exact witness test")

    hc, h, eps = 4, 2048, 1e-6
    val_np = np.zeros((1, 1, h), dtype=np.float16)
    val_np[0, 0, 0:4] = np.array(
        [0.55224609375, -0.418212890625, -0.912109375, 0.33984375],
        dtype=np.float16,
    )
    val_np[0, 0, 1024:1028] = np.array(
        [1.8466796875, -1.35546875, 0.83984375, -0.046356201171875],
        dtype=np.float16,
    )
    key = mx.zeros((1, 1, hc * h), dtype=mx.float16)
    hidden = mx.zeros((1, 1, hc * h), dtype=mx.float16)
    value = mx.array(val_np)
    ones = mx.ones((hc * h,), dtype=mx.float16)

    k512, tg512 = ple_fast_decode._ple_norm_gate_norm_kernel(
        hc, h, eps, mx.float16, max_tg_threads=512
    )
    k256, tg256 = ple_fast_decode._ple_norm_gate_norm_kernel(
        hc, h, eps, mx.float16, max_tg_threads=256
    )
    assert tg512 == 512
    assert tg256 == 256

    inputs = [key, value, hidden, ones, ones, ones]
    sig512, out512 = k512(
        inputs=inputs,
        template=[("T", mx.float16)],
        grid=(1 * hc * tg512, 1, 1),
        threadgroup=(tg512, 1, 1),
        output_shapes=[(1, 1, hc), (1, 1, hc * h)],
        output_dtypes=[mx.float16, mx.float16],
    )
    sig256, out256 = k256(
        inputs=inputs,
        template=[("T", mx.float16)],
        grid=(1 * hc * tg256, 1, 1),
        threadgroup=(tg256, 1, 1),
        output_shapes=[(1, 1, hc), (1, 1, hc * h)],
        output_dtypes=[mx.float16, mx.float16],
    )
    mx.eval(sig512, out512, sig256, out256)

    bits512 = np.array(out512.view(mx.uint16))
    bits256 = np.array(out256.view(mx.uint16))
    assert int(bits512[0, 0, 2]) == 0xCB97
    assert int(bits256[0, 0, 2]) == 0xCB97
    np.testing.assert_array_equal(bits256, bits512)
    np.testing.assert_array_equal(
        np.array(sig256.view(mx.uint16)), np.array(sig512.view(mx.uint16))
    )

    # Also verify full fused_ple_post_gather (norm/gate/conv + recurrent conv_state)
    # on random FP16 and BF16 inputs across H=2048 and H=2560.
    for dtype in (mx.float16, mx.bfloat16):
        for width in (2048, 2560):
            mx.random.seed(7580 + width + (1 if dtype == mx.float16 else 0))
            c = hc * width
            k_r = (mx.random.normal((1, 2, c)) * 0.7).astype(dtype)
            v_r = (mx.random.normal((1, 2, width)) * 0.7).astype(dtype)
            h_r = (mx.random.normal((1, 2, c)) * 0.7).astype(dtype)
            w_k = (1.0 + 0.1 * mx.random.normal((c,))).astype(dtype)
            w_q = (1.0 + 0.1 * mx.random.normal((c,))).astype(dtype)
            w_c = (1.0 + 0.1 * mx.random.normal((c,))).astype(dtype)
            conv_w = (mx.random.normal((c, 4)) * 0.2).astype(dtype)
            conv_st = (mx.random.normal((1, 9, c)) * 0.3).astype(dtype)

            # Run 512-thread M5 vs 256-thread M1 path via device cap override.
            orig_cap = hc_prefill.device_high_register_threadgroup_cap
            try:
                hc_prefill.device_high_register_threadgroup_cap = lambda: 1024  # type: ignore[assignment]
                o512, s512 = ple_fast_decode.fused_ple_post_gather(
                    k_r, v_r, h_r,
                    norm_key_weight=w_k, norm_query_weight=w_q, norm_conv_weight=w_c,
                    conv_weight=conv_w, conv_state=conv_st,
                    hc_count=hc, hidden_size=width, eps=eps,
                )
                hc_prefill.device_high_register_threadgroup_cap = lambda: 256  # type: ignore[assignment]
                o256, s256 = ple_fast_decode.fused_ple_post_gather(
                    k_r, v_r, h_r,
                    norm_key_weight=w_k, norm_query_weight=w_q, norm_conv_weight=w_c,
                    conv_weight=conv_w, conv_state=conv_st,
                    hc_count=hc, hidden_size=width, eps=eps,
                )
            finally:
                hc_prefill.device_high_register_threadgroup_cap = orig_cap  # type: ignore[assignment]
            mx.eval(o512, s512, o256, s256)
            np.testing.assert_array_equal(
                np.array(o256.view(mx.uint16)), np.array(o512.view(mx.uint16))
            )
            np.testing.assert_array_equal(
                np.array(s256.view(mx.uint16)), np.array(s512.view(mx.uint16))
            )


def test_p1_5_qsa_compiled_dense_mask_and_row_tokens_m1_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #5 + P2 row_tokens: Delegating qsa_indexer_select to v3_qsa_index on
    M1/M2 (>16,384 blocks) must forward output_total_tokens for tensor
    total_tokens (67,114 / capacity 67,120) without ValueError, preserve
    frontier masking past total_tokens, and match legacy row_tokens slot order."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.fail("Metal GPU required for QSA selector delegation parity test")

    from mtplx.kernels.qsa_indexer_compile import QSACompiledIndexerCore

    # 1. Exact compiled-selector call at 67,114 tokens, 16,778 blocks, 4 query rows,
    #    topk=512, static capacity=67,120 on simulated M1 (high-reg cap = 256).
    _mock_arch(monkeypatch, "applegpu_g13g", nax=False)
    monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: False)
    core = QSACompiledIndexerCore(
        n_heads=4,
        kv_heads=1,
        head_dim=32,
        block_topk=512,
        compress_ratio=4,
        q_norm_weight=mx.ones((32,), dtype=mx.float16),
        k_norm_weight=mx.ones((32,), dtype=mx.float16),
        inv_freq=mx.ones((8,), dtype=mx.float32),
        rms_norm_eps=1e-6,
    )
    selector = core._selector(
        mode="dense_mask",
        dense_output_tokens=67120,
        rows=4,
        chunk_rows=4,
    )
    mx.random.seed(7585)
    q = mx.random.normal((1, 4, 4, 32)).astype(mx.float16)
    pooled = mx.random.normal((1, 16778, 32)).astype(mx.float16)
    (mask,) = selector(
        q,
        pooled,
        mx.array([67110], dtype=mx.int32),
        mx.array([67114], dtype=mx.int32),
        mx.array([16778], dtype=mx.int32),
    )
    mx.eval(mask)
    assert tuple(int(d) for d in mask.shape) == (1, 1, 4, 67120)
    assert mask.dtype == mx.bool_
    mask_np = np.array(mask)[0, 0]
    # Frontier masking: positions >= 67,114 MUST all be False!
    assert not bool(mask_np[:, 67114:].any())
    # Each query row sees its full incomplete tail (if any), exactly 512 complete
    # blocks (2048 tokens) + tail tokens total, and nothing past qpos.
    for row_i in range(4):
        qpos = 67110 + row_i
        complete_blocks = min(16778, (qpos + 1) // 4)
        tail_start = complete_blocks * 4
        tail_len = (qpos + 1) - tail_start
        if tail_len > 0:
            assert bool(mask_np[row_i, tail_start : qpos + 1].all()) is True
        assert int(mask_np[row_i].sum()) == 512 * 4 + tail_len
        assert not bool(mask_np[row_i, qpos + 1 :].any())

    # Also test frontier masking when a padded query row has qpos >= total_tokens!
    mask_padded = qsa_indexer_select.qsa_indexer_select_dense_mask_metal(
        q,
        pooled,
        pos_start=mx.array([67112], dtype=mx.int32),
        total_tokens=mx.array([67114], dtype=mx.int32),
        block_topk=512,
        compress_ratio=4,
        logical_blocks=mx.array([16778], dtype=mx.int32),
        output_total_tokens=67120,
    )
    mx.eval(mask_padded)
    assert not bool(np.array(mask_padded)[0, 0, :, 67114:].any())

    # 2. P2 row_tokens slot-order parity: compare legacy 512-thread kernel (M5)
    #    against M1 delegated v3 path for BOTH logical < K and logical > K.
    for n_blocks, pos_start_val, total_val, topk_val in (
        (120, 40, 480, 512),   # logical < K AND k_eff < logical (masked fillers + trailing pad!)
        (600, 120, 2400, 512), # logical > K AND k_eff < K (masked fillers before winners!)
        (600, 2390, 2400, 512), # logical > K AND k_eff == K (full topk winners!)
    ):
        mx.random.seed(7590 + n_blocks + pos_start_val)
        q_r = mx.random.normal((1, 4, 4, 32)).astype(mx.float16)
        p_r = mx.random.normal((1, n_blocks, 32)).astype(mx.float16)
        monkeypatch.setattr(qsa_indexer_select, "_single_pass_reg_enabled", lambda: False)

        # Legacy 512-thread kernel (M5 cap = 1024 -> does NOT delegate).
        _mock_arch(monkeypatch, "applegpu_g17s", nax=True)
        monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: True)
        ref_ids, ref_valid = qsa_indexer_select.qsa_indexer_select_row_tokens_metal(
            q_r,
            p_r,
            pos_start=pos_start_val,
            total_tokens=total_val,
            block_topk=topk_val,
            compress_ratio=4,
            logical_blocks=n_blocks,
        )

        # M1 delegated path (high-reg cap = 256 < width=512 -> delegates to v3 + legacy ordering).
        _mock_arch(monkeypatch, "applegpu_g13g", nax=False)
        monkeypatch.setattr(qsa_indexer_select, "_nax_route_available", lambda: False)
        got_ids, got_valid = qsa_indexer_select.qsa_indexer_select_row_tokens_metal(
            q_r,
            p_r,
            pos_start=pos_start_val,
            total_tokens=total_val,
            block_topk=topk_val,
            compress_ratio=4,
            logical_blocks=n_blocks,
        )
        mx.eval(ref_ids, ref_valid, got_ids, got_valid)
        np.testing.assert_array_equal(np.array(got_valid), np.array(ref_valid))
        np.testing.assert_array_equal(np.array(got_ids), np.array(ref_ids))


def test_p1_6_postcommit_smode_enum_and_generation_mode_32gb_bare_speed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1 #6: ComputeMode.SMODE_STANDARD (1) and ComputeMode.SMODE_EXTREME (2)
    on a simulated 32 GiB Bare-Speed Mac (below 36 GiB Lossless floor) must set
    _postcommit_trunk_only=True and reuse a 512-token RAM prefix, while
    args.generation_mode='ar' disables trunk-only postcommit even if args.mode='mtp'."""
    from mtplx.engine.contracts import ComputeMode

    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text('{"block_size": 8}', encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(NO_TENSORS)

    rt = _make_bank_runtime(one_copy=False)
    rt.model_path = str(tmp_path)
    # On a 32 GiB Mac this model drafts with its own heads (the block drafter needs 36).
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 32 << 30)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)

    prefix512 = list(range(100, 100 + 512))
    history516 = prefix512 + [7001, 7002, 7003, 7004]
    monkeypatch.setattr(
        openai_server,
        "_history_ids_for_postcommit",
        lambda *a, **kw: (list(history516), None),
    )

    for cmode in (ComputeMode.SMODE_STANDARD, ComputeMode.SMODE_EXTREME):
        bank = SessionBank(max_bytes=128 * 1024 * 1024, per_session_max_bytes=128 * 1024 * 1024)
        trunk512 = [_DummyRecurrentCache(1.5), _DummyKVCache(512)]
        bank.put(
            runtime=rt,
            token_ids=prefix512,
            cache=trunk512,
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            hidden_variant="post_norm",
            keep_live_ref=False,
            session_id="sess-32gb-smode",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            gdn_boundaries=[(512, snapshot_untrimmable_cache(trunk512), None)],
            mtp_history_snapshot=None,
            snapshot_epoch=512,
        )
        forwarded: list[list[int]] = []

        def fake_suffix(rt_arg, restored_arg, suffix_arg, **kwargs):
            forwarded.append(list(suffix_arg))
            assert kwargs["mtp_history_policy"] == "cycle"
            restored_arg.cache[1].offset += len(suffix_arg)
            return mx.zeros((1, 32), dtype=mx.float32), None, 0.01, 0.0

        def fail_cold(*args, **kwargs):
            raise AssertionError(f"{cmode.name}: S-Mode postcommit must reuse 512-token prefix!")

        monkeypatch.setattr("mtplx.generation._prefill_restored_prompt_suffix", fake_suffix)
        monkeypatch.setattr("mtplx.generation._prefill_committed_mtp_history_streaming", fail_cold)
        monkeypatch.setattr("mtplx.generation._prefill", fail_cold)

        # Real server args expose generation_mode (not mode), and ComputeMode IntEnum!
        fake_state = SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
            compute_mode=cmode,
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
            session_id="sess-32gb-smode",
            messages=[],
            assistant_content="done",
            assistant_tool_calls=None,
            thinking_enabled=True,
            policy_fingerprint="fp-1",
        )
        assert res["stored"] is True, cmode.name
        assert forwarded == [[7001, 7002, 7003, 7004]], cmode.name

    # Verify generation_mode='ar' takes precedence over a stale args.mode='mtp'.
    seen_req: list[Any] = []

    def spy_restore(runtime, pids, *, require_mtp_history=None, **kwargs):
        seen_req.append(require_mtp_history)
        return SimpleNamespace(
            trunk_cache=[_DummyRecurrentCache(1.0), _DummyKVCache(len(pids))],
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            committed_mtp_cache=None,
            gdn_boundaries=[],
            restore_mode="clone",
            cache_hit=False,
            cached_tokens=0,
            suffix_tokens=len(pids),
            cache_source="none",
        )

    monkeypatch.setattr(openai_server, "restore_or_prefill_prompt_state", spy_restore)
    ar_state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(generation_mode="ar", mode="mtp", speculation="auto"),
        compute_mode=ComputeMode.SMODE_STANDARD,
        backend_descriptor=SimpleNamespace(mtp_history_policy="committed"),
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        sessions=SimpleNamespace(
            bank=SessionBank(max_bytes=64 * 1024 * 1024, per_session_max_bytes=64 * 1024 * 1024)
        ),
        lock=threading.Lock(),
        begin_foreground=lambda: None,
        end_foreground=lambda: None,
    )
    openai_server._store_retokenized_history_snapshot(
        ar_state,
        session_id="sess-ar-mode",
        messages=[],
        assistant_content="done",
        assistant_tool_calls=None,
        thinking_enabled=True,
        policy_fingerprint="fp-1",
    )
    assert seen_req == [None]


@pytest.mark.parametrize("last_turn", ["block drafter", "the model's own heads"])
def test_the_idle_save_keeps_the_draft_history_a_chat_still_uses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, last_turn: str
) -> None:
    """A chat past the block drafter's memory limit (or with a structured answer, or in shared
    rounds) is drafted by the model's own heads on a block-drafter server. Its idle save dropped
    their history, so the save was no use to the next turn, which read the chat again."""
    from mtplx.cache_state import snapshot_cache

    own_heads = last_turn != "block drafter"
    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text('{"block_size": 8}', encoding="utf-8")
    mx.save_safetensors(str(drafter_dir / "model.safetensors"), {"w": mx.zeros((1,))})
    rt = _make_bank_runtime(one_copy=False)
    rt.model_path = str(tmp_path)
    rt.make_mtp_cache = lambda: [_DummyKVCache(0)]
    monkeypatch.setattr("mtplx.generation._block_drafter_requested", lambda *a, **k: True)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)

    saved, history = list(range(100, 612)), [*range(100, 612), 7001, 7002, 7003, 7004]
    monkeypatch.setattr(openai_server, "_history_ids_for_postcommit", lambda *a, **k: (list(history), None))
    identity = dict(
        session_id="chat", template_hash="tmpl-1", mtp_history_policy="committed",
        draft_head_identity="draft-1", policy_fingerprint="fp-1",
    )
    bank = SessionBank(max_bytes=1 << 28, per_session_max_bytes=1 << 28)
    trunk = [_DummyRecurrentCache(1.5), _DummyKVCache(512)]
    bank.put(
        runtime=rt, token_ids=saved, cache=trunk, logits=mx.zeros((1, 32)), hidden=mx.zeros((1, 1, 16)),
        hidden_variant="post_norm", keep_live_ref=False, snapshot_epoch=512, mtp_snapshot_epoch=512,
        gdn_boundaries=[(512, snapshot_untrimmable_cache(trunk), None)],
        mtp_history_snapshot=snapshot_cache([_DummyKVCache(511)]) if own_heads else None, **identity,
    )
    read: list[tuple[int, str]] = []

    def suffix(_rt, restored, ids, **kwargs):
        read.append((len(ids), kwargs["mtp_history_policy"]))
        _append_rows(restored.cache[1], len(ids))
        if kwargs["mtp_history_policy"] == "committed":
            _append_rows(restored.mtp_history_cache[0], len(ids))
        return mx.zeros((1, 32)), mx.zeros((1, 1, 16)), 0.01, 0.0

    def whole_chat(*args, **kwargs):
        raise AssertionError("the whole chat was read again")

    monkeypatch.setattr("mtplx.generation._prefill_restored_prompt_suffix", suffix)
    monkeypatch.setattr("mtplx.generation._prefill_committed_mtp_history_streaming", whole_chat)
    monkeypatch.setattr("mtplx.generation._prefill_with_hidden_sequence", whole_chat)
    monkeypatch.setattr("mtplx.generation._prefill", whole_chat)
    state = SimpleNamespace(
        runtime=rt, args=SimpleNamespace(generation_mode="mtp", speculation="auto"), compute_mode="lossless",
        backend_descriptor=SimpleNamespace(mtp_history_policy="committed"), template_hash="tmpl-1",
        draft_head_identity="draft-1", sessions=SimpleNamespace(bank=bank), lock=threading.Lock(),
        begin_foreground=lambda: None, end_foreground=lambda: None,
    )
    assert openai_server._postcommit_publishes_trunk_only(state, bank.longest_prefix(history)) is not own_heads
    result = openai_server._store_retokenized_history_snapshot(
        state, session_id="chat", messages=[], assistant_content="done", thinking_enabled=True,
        policy_fingerprint="fp-1",
    )
    assert result["stored"] is True
    assert read == [(4, "committed" if own_heads else "cycle")]
    assert (bank.longest_prefix(history).mtp_history_snapshot is not None) is own_heads

    if own_heads:  # The next turn starts from the save: one new token to read, not 517.
        read.clear()
        turn = restore_or_prefill_prompt_state(
            rt, [*history, 9], base_hidden_variant="post_norm", session_bank=bank, restore_mode="clone",
            store_prefix_snapshot=False, **identity,
        )
        assert (turn.cached_tokens, read) == (516, [(1, "committed")])


def test_p2a_fallback_and_unknown_arch_use_safe_256_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2a: MTPLX_FORCE_GPU_FAMILY_FALLBACK=1 and unknown GPU architecture must
    consistently enforce the safe 256-thread M1/M2 ceiling across hc_prefill,
    gdn_capture, and moe_grouped_verify."""
    for arch in ("applegpu_g13g", "applegpu_g14s", "applegpu_g17s"):
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda a=arch: a)
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
        monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
        hc_prefill.device_threadgroup_cap.cache_clear()
        assert hc_prefill.device_high_register_threadgroup_cap() == 256
        assert hc_prefill._max_norm_tg_threads() == 256
        assert hc_prefill._norm_tg_threads(2048) == 256
        assert gdn_capture._safe_gdn_tgy(128, 32) == 8
        assert moe_grouped_verify._route_tail_max_tg_threads() == 256

    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    for unknown_arch in ("", None, "unknown_gpu"):
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda a=unknown_arch: a)
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
        hc_prefill.device_threadgroup_cap.cache_clear()
        assert hc_prefill.device_high_register_threadgroup_cap() == 256
        assert hc_prefill._max_norm_tg_threads() == 256
        assert hc_prefill._norm_tg_threads(2048) == 256
        assert gdn_capture._safe_gdn_tgy(128, 32) == 8
        assert moe_grouped_verify._route_tail_max_tg_threads() == 256


def test_p2b_prefill_exception_emits_terminal_cancelled_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2b: An unexpected exception inside adapter.prefill after emitting
    'started' must emit a terminal 'cancelled' event so neither Swift nor the
    web dashboard hangs with a stuck active prefill bar."""
    rt, drafter_rt, _, _ = _make_fake_block_draft_env(monkeypatch, chunk_size=8)

    def exploding_prefill(self, *args, **kwargs):
        self.prefill_tokens_completed = 8
        raise RuntimeError("simulated forward boom")

    monkeypatch.setattr(BlockDraftTargetAdapter, "prefill", exploding_prefill)

    state = _fake_state()
    req_id = "req-issue758-boom"
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id=req_id,
            cancel_event=threading.Event(),
            started_s=0.0,
            session_id="sess-boom",
            model="qwen4-35b",
        )
    )
    events: list[dict[str, Any]] = []

    def on_prefill(payload: dict[str, Any]) -> None:
        events.append(dict(payload))
        openai_server._publish_dashboard_prefill(state, req_id, "sess-boom", payload)

    with pytest.raises(RuntimeError, match="simulated forward boom"):
        generate_block_draft(
            rt,
            list(range(1, 21)),
            drafter_rt=drafter_rt,
            sampler=SamplerConfig(temperature=0.0),
            max_tokens=4,
            prefill_callback=on_prefill,
        )

    assert [ev["phase"] for ev in events] == ["started", "cancelled"]
    assert events[-1]["tokens_done"] == 8
    _assert_swift_prefill_state_contract(events[-1])
    assert state.dashboard.in_flight.get(req_id).prefill_state is None


# ===========================================================================
# Part 5: Review Round 2 Fixes (Exact Trunk-Only MTP Rejection, Live-Session
#         Credit Parity, Block-Draft Retry Checkpoint Reuse, Packaged Bundle)
# ===========================================================================


def _make_64gb_qwen4_admission_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    active_gib: float = 45.5,
    limit_gib: float = 48.0,
):
    """Build a synthetic 64 GiB Qwen4-35B-A3B FP16 Lossless admission environment."""
    drafter_dir = tmp_path / "block_drafter"
    drafter_dir.mkdir(exist_ok=True)
    (drafter_dir / "config.json").write_text('{"block_size": 8}', encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(NO_TENSORS)

    rt = _make_bank_runtime(one_copy=True)
    rt.model_path = str(tmp_path)
    rt.make_mtp_cache = lambda: [_DummyKVCache(0)]
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 64 << 30)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")

    gib = 1024**3
    monkeypatch.setattr(
        openai_server,
        "_mlx_memory_stats_live",
        lambda: {
            "ok": True,
            "active_memory_bytes": int(active_gib * gib),
            "cache_memory_bytes": 0,
        },
    )
    monkeypatch.setattr(openai_server, "_read_system_memory", lambda: None)

    bank = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
    base_identity = {
        "model_path": str(rt.model_path),
        "mtp_enabled": True,
        "template_hash": "tmpl-1",
        "mtp_history_policy": "committed",
        "draft_head_identity": "draft-1",
        "policy_fingerprint": "fp-1",
    }
    return rt, bank, base_identity, gib, int(limit_gib * gib)


def _fake_bd_result(prompt_tokens: int) -> BlockDraftGenerationResult:
    return BlockDraftGenerationResult(
        tokens=[42],
        text="ok",
        finish_reason="stop",
        prompt_tokens=prompt_tokens,
        generated_tokens=1,
        ttft_s=0.01,
        prefill_s=0.01,
        decode_s=0.01,
        total_s=0.02,
        tokens_per_second=100.0,
        rounds=1,
        accepted_drafts=0,
        accepted_per_round=0.0,
        tokens_per_round=1.0,
        accepted_histogram=[1],
        propose_ms_per_round=2.0,
        verify_ms_per_round=8.0,
        commit_ms_per_round=0.1,
        propose_s=0.002,
        verify_s=0.008,
        commit_s=0.0001,
        native_propose_rounds=1,
        compiled_propose_rounds=0,
        eager_propose_rounds=0,
        native_verify_rounds=1,
        compiled_verify_rounds=0,
        eager_verify_rounds=0,
        exactness_class="B",
        block_size=4,
        head="dflash2",
    )


def test_r2_p1_1_exact_trunk_lease_rejected_for_committed_mtp_bypasses_and_preserved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R2 P1 #1a: On a 64 GiB Mac (45.5 GiB active / 48 GiB limit), an exact
    60,000-token trunk-only lease (no committed MTP history) must credit 0 tokens
    for structured-output and first-token-logprob bypasses, refuse admission
    honestly, NEVER consume or destroy the owner's live cache in SessionBank.restore,
    and fall back cleanly to any shorter compatible committed-MTP entry."""
    from mtplx.cache_state import snapshot_cache
    from mtplx.generation import block_drafter_request_lane_active

    rt, bank, base_identity, gib, limit_bytes = _make_64gb_qwen4_admission_env(
        monkeypatch, tmp_path, active_gib=45.5, limit_gib=48.0
    )
    prefix_60k = list(range(1, 60_001))
    req_60020 = prefix_60k + list(range(300_000, 300_020))

    live_cache = [_DummyRecurrentCache(4.0), _DummyKVCache(60_000, one_copy=True)]
    b60k = (60_000, snapshot_untrimmable_cache(live_cache), None)
    entry_60k = bank.put(
        runtime=rt,
        token_ids=prefix_60k,
        cache=live_cache,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="pi-64gb-exact",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[b60k],
        mtp_history_snapshot=None,
        snapshot_epoch=60_000,
        nbytes_override=int(2.2 * gib),
    )
    assert entry_60k is not None and entry_60k.cache_ref is live_cache
    assert entry_60k.mtp_snapshot_epoch is None

    state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
        compute_mode="lossless",
        metal_memory_caps={"memory_limit_bytes": limit_bytes},
        memory_plan=SimpleNamespace(
            kv_bytes_per_token_effective=40 * 1024,
            aux_bytes_per_token=12 * 1024,
            prefill_transient_bytes_per_token=0,
        ),
        sessions=SimpleNamespace(bank=bank),
        dashboard=SimpleNamespace(),
    )

    # 1. Production restore_or_prefill_prompt_state for committed MTP must NOT
    #    consume or destroy entry_60k's live cache when entering cold prefill.
    cold_calls: list[int] = []

    def fake_cold_mtp(rt_arg, pids, **kwargs):
        cold_calls.append(len(pids))
        return (
            [_DummyRecurrentCache(1.0), _DummyKVCache(len(pids))],
            mx.zeros((1, 32), dtype=mx.float32),
            mx.zeros((1, 1, 16), dtype=mx.float16),
            [_DummyKVCache(len(pids) - 1)],
            0.01,
            0.01,
            0,
        )

    monkeypatch.setattr(
        "mtplx.generation._prefill_committed_mtp_history_streaming", fake_cold_mtp
    )
    ps_cold = restore_or_prefill_prompt_state(
        rt,
        req_60020,
        base_hidden_variant="post_norm",
        mtp_history_policy="committed",
        session_bank=bank,
        restore_mode="reference",
        session_id="pi-64gb-exact",
        template_hash="tmpl-1",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        store_prefix_snapshot=False,
    )
    assert ps_cold.cache_hit is False
    assert cold_calls == [60_020]
    assert entry_60k.cache_ref is live_cache, "Owner live cache was consumed and lost!"

    # 2. Both structured-output and first-token-logprob requests bypass block
    #    drafting, credit 0 tokens against the 60,000 trunk-only lease, and refuse
    #    honestly on a 64 GiB Mac (45.5 GiB active / 48 GiB limit).
    for bypass_name, bypass_kwargs in (
        ("structured_output", {"constraint": object()}),
        ("first_token_logprobs", {"first_token_logprobs_top_k": 5}),
    ):
        assert (
            block_drafter_request_lane_active(
                rt, speculation_mode="auto", mode="mtp", **bypass_kwargs
            )
            is False
        ), bypass_name
        case_bank = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
        case_cache = [_DummyRecurrentCache(4.0), _DummyKVCache(60_000, one_copy=True)]
        case_bank.put(
            runtime=rt,
            token_ids=prefix_60k,
            cache=case_cache,
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            hidden_variant="post_norm",
            keep_live_ref=True,
            session_id="pi-64gb-exact",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            gdn_boundaries=[(60_000, snapshot_untrimmable_cache(case_cache), None)],
            mtp_history_snapshot=None,
            snapshot_epoch=60_000,
            nbytes_override=int(2.2 * gib),
        )
        plan = case_bank.restore_plan(req_60020, near_prefix=True, **base_identity)
        assert plan["reuse_tokens"] == 0, bypass_name
        assert plan["keys"] == set(), bypass_name

        case_state = SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
            compute_mode="lossless",
            metal_memory_caps={"memory_limit_bytes": limit_bytes},
            memory_plan=SimpleNamespace(
                kv_bytes_per_token_effective=40 * 1024,
                aux_bytes_per_token=12 * 1024,
                prefill_transient_bytes_per_token=0,
            ),
            sessions=SimpleNamespace(bank=case_bank),
            dashboard=SimpleNamespace(),
        )
        receipt = openai_server._prefill_admission_shed(
            case_state,
            prompt_ids=req_60020,
            session_bank=case_bank,
            session_id="pi-64gb-exact",
            max_new_tokens=256,
            mtp_depth=3,
            restore_mode="reference",
            commit_prompt_prefix=False,
            restore_identity=dict(base_identity),
        )
        assert receipt is not None and receipt.get("refused") is True, bypass_name
        assert receipt.get("reusable_prefix_tokens") == 0, bypass_name

    # 3. When a shorter compatible committed-MTP entry exists (30,000 tokens), exact
    #    planning and exact RAM restore skip the 60,000 trunk-only lease (preserving
    #    its live cache!) and select the 30,000 committed entry instead.
    prefix_30k = prefix_60k[:30_000]
    trunk_30k = [_DummyRecurrentCache(2.0), _DummyKVCache(30_000, one_copy=False)]
    entry_30k = bank.put(
        runtime=rt,
        token_ids=prefix_30k,
        cache=trunk_30k,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 16), dtype=mx.float16),
        hidden_variant="post_norm",
        keep_live_ref=False,
        session_id="pi-64gb-committed-30k",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[(30_000, snapshot_untrimmable_cache(trunk_30k), None)],
        mtp_history_snapshot=snapshot_cache([_DummyKVCache(29_999)]),
        snapshot_epoch=30_000,
        mtp_snapshot_epoch=30_000,
    )
    assert entry_30k is not None
    plan_fallback = bank.restore_plan(req_60020, near_prefix=True, **base_identity)
    assert plan_fallback["reuse_tokens"] == 30_000
    assert plan_fallback["source"] is entry_30k

    restored_30k = bank.restore(
        rt,
        req_60020,
        mode="reference",
        session_id="pi-64gb-exact",
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
    )
    assert restored_30k is not None
    assert restored_30k.entry is entry_30k
    assert restored_30k.mtp_history_cache is not None
    assert entry_60k.cache_ref is live_cache

    # Normal block-draft request (require_mtp_history=False) still credits 60,000
    # and admits cleanly on the exact 60,000 trunk-only lease.
    bd_identity = {
        **base_identity,
        "require_mtp_history": False,
        "require_block_draft_ring": True,
    }
    plan_bd = bank.restore_plan(req_60020, near_prefix=True, **bd_identity)
    assert plan_bd["reuse_tokens"] == 60_000
    assert plan_bd["source"] is entry_60k
    receipt_bd = openai_server._prefill_admission_shed(
        state,
        prompt_ids=req_60020,
        session_bank=bank,
        session_id="pi-64gb-exact",
        max_new_tokens=256,
        mtp_depth=3,
        restore_mode="reference",
        commit_prompt_prefix=False,
        restore_identity=bd_identity,
    )
    assert receipt_bd is None or not receipt_bd.get("refused")


def test_r2_p1_1_live_session_trunk_only_does_not_override_committed_mtp_admission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R2 P1 #1b: With a divergent 60,050-token trunk-only lease (checkpoint at
    60,000), 43 GiB active / 48 GiB limit, and the previous turn registered in
    the production EngineSessionManager, live-session credit must honor the
    request's committed-MTP history requirement and return 0 (never 59,904),
    keeping the committed-MTP refusal intact (both settled and with a pending
    trunk-only postcommit)."""
    from mtplx.engine_session import EngineSessionManager
    from mtplx.token_ids import as_token_tuple

    rt, bank, base_identity, gib, limit_bytes = _make_64gb_qwen4_admission_env(
        monkeypatch, tmp_path, active_gib=43.0, limit_gib=48.0
    )
    shared_60k = list(range(1, 60_001))
    lease_tokens = shared_60k + list(range(200_000, 200_050))
    req_60020 = shared_60k + list(range(300_000, 300_020))

    def _make_live_case(*, pending_postcommit: bool = False):
        case_bank = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
        live_cache = [_DummyRecurrentCache(4.0), _DummyKVCache(60_050, one_copy=True)]
        b60k = (60_000, snapshot_untrimmable_cache(live_cache), None)
        entry = case_bank.put(
            runtime=rt,
            token_ids=lease_tokens,
            cache=live_cache,
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            hidden_variant="post_norm",
            keep_live_ref=True,
            session_id="pi-live-sess",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            gdn_boundaries=[b60k],
            mtp_history_snapshot=None,
            snapshot_epoch=60_050,
            nbytes_override=int(2.2 * gib),
        )
        assert entry is not None
        case_sessions = EngineSessionManager(bank=case_bank)
        case_sess = case_sessions.get_or_create("pi-live-sess")
        case_sess.committed_token_ids = as_token_tuple(lease_tokens)
        if pending_postcommit:
            monkeypatch.setattr(case_sess, "has_pending_postcommit", lambda: True)
        case_state = SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
            compute_mode="lossless",
            metal_memory_caps={"memory_limit_bytes": limit_bytes},
            memory_plan=SimpleNamespace(
                kv_bytes_per_token_effective=75 * 1024,
                aux_bytes_per_token=15 * 1024,
                prefill_transient_bytes_per_token=0,
            ),
            sessions=case_sessions,
            dashboard=SimpleNamespace(),
        )
        return case_bank, case_state

    # 1. Settled previous turn (has_pending_postcommit() == False):
    bank_settled, state_settled = _make_live_case(pending_postcommit=False)
    assert bank_settled.restore_plan(req_60020, near_prefix=True, **base_identity)["reuse_tokens"] == 0
    assert (
        bank_settled.session_coverage_tokens(
            "pi-live-sess", req_60020, mtp_history_policy="committed"
        )
        == 0
    )
    assert (
        openai_server._live_session_prefix_tokens(
            state_settled, req_60020, bank_settled, restore_identity=base_identity
        )
        == 0
    )
    receipt_mtp = openai_server._prefill_admission_shed(
        state_settled,
        prompt_ids=req_60020,
        session_bank=bank_settled,
        session_id="pi-live-sess",
        max_new_tokens=256,
        mtp_depth=3,
        restore_mode="reference",
        commit_prompt_prefix=False,
        restore_identity=dict(base_identity),
    )
    assert receipt_mtp is not None and receipt_mtp.get("refused") is True
    assert receipt_mtp.get("reusable_prefix_tokens") == 0

    # 2. Even while a trunk-only postcommit is still pending on a block-draft server,
    #    a committed-MTP bypass request must NOT get live-session credit for it.
    bank_pending, state_pending = _make_live_case(pending_postcommit=True)
    assert (
        openai_server._live_session_prefix_tokens(
            state_pending, req_60020, bank_pending, restore_identity=base_identity
        )
        == 0
    )
    receipt_pending = openai_server._prefill_admission_shed(
        state_pending,
        prompt_ids=req_60020,
        session_bank=bank_pending,
        session_id="pi-live-sess",
        max_new_tokens=256,
        mtp_depth=3,
        restore_mode="reference",
        commit_prompt_prefix=False,
        restore_identity=dict(base_identity),
    )
    assert receipt_pending is not None and receipt_pending.get("refused") is True
    assert receipt_pending.get("reusable_prefix_tokens") == 0

    # 3. Control: normal block-draft turn (require_mtp_history=False) still gets
    #    60,000 tokens of credit and admits cleanly.
    bank_bd, state_bd = _make_live_case(pending_postcommit=False)
    bd_identity = {
        **base_identity,
        "require_mtp_history": False,
        "require_block_draft_ring": True,
    }
    assert (
        bank_bd.session_coverage_tokens(
            "pi-live-sess",
            req_60020,
            mtp_history_policy="committed",
            require_mtp_history=False,
            require_block_draft_ring=True,
        )
        == 60_000
    )
    receipt_bd = openai_server._prefill_admission_shed(
        state_bd,
        prompt_ids=req_60020,
        session_bank=bank_bd,
        session_id="pi-live-sess",
        max_new_tokens=256,
        mtp_depth=3,
        restore_mode="reference",
        commit_prompt_prefix=False,
        restore_identity=bd_identity,
    )
    assert receipt_bd is None or not receipt_bd.get("refused")


def test_r2_p1_2_block_draft_strict_prefix_retry_restores_60k_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R2 P1 #2 Sub-case A: Retrying the exact first 60,020 tokens of a 60,050-token
    lease (with a checkpoint at 60,000, and even when an extra checkpoint exists at
    60,020) must credit 60,000 in admission AND restore 60,000 in
    _maybe_generate_block_draft, prefilling only the 20-token suffix."""
    rt, bank, base_identity, gib, limit_bytes = _make_64gb_qwen4_admission_env(
        monkeypatch, tmp_path, active_gib=45.5, limit_gib=48.0
    )
    lease_tokens = list(range(1, 60_051))
    retry_prompt = lease_tokens[:60_020]
    bd_identity = {
        **base_identity,
        "require_mtp_history": False,
        "require_block_draft_ring": True,
    }

    for case_name, include_prompt_end_ckpt in (
        ("single_60k_ckpt", False),
        ("60k_and_60020_ckpts", True),
    ):
        case_bank = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
        live_cache = [_DummyRecurrentCache(6.0), _DummyKVCache(60_050, one_copy=True)]
        boundaries = [(60_000, snapshot_untrimmable_cache(live_cache), None)]
        if include_prompt_end_ckpt:
            boundaries.append((60_020, snapshot_untrimmable_cache(live_cache), None))
        entry = case_bank.put(
            runtime=rt,
            token_ids=lease_tokens,
            cache=live_cache,
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            hidden_variant="post_norm",
            keep_live_ref=True,
            session_id=f"pi-retry-{case_name}",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            gdn_boundaries=boundaries,
            mtp_history_snapshot=None,
            snapshot_epoch=60_050,
            nbytes_override=int(2.2 * gib),
        )
        assert entry is not None and entry.cache_ref is live_cache

        plan = case_bank.restore_plan(retry_prompt, near_prefix=True, **bd_identity)
        assert plan["reuse_tokens"] == 60_000, case_name
        assert plan["mode"] == "near_prefix", case_name
        assert entry.token_ids in plan["keys"], case_name

        state = SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
            compute_mode="lossless",
            metal_memory_caps={"memory_limit_bytes": limit_bytes},
            memory_plan=SimpleNamespace(
                kv_bytes_per_token_effective=40 * 1024,
                aux_bytes_per_token=12 * 1024,
                prefill_transient_bytes_per_token=0,
            ),
            sessions=SimpleNamespace(bank=case_bank),
            dashboard=SimpleNamespace(),
        )
        receipt = openai_server._prefill_admission_shed(
            state,
            prompt_ids=retry_prompt,
            session_bank=case_bank,
            session_id=f"pi-retry-{case_name}",
            max_new_tokens=256,
            mtp_depth=3,
            restore_mode="reference",
            commit_prompt_prefix=False,
            restore_identity=dict(bd_identity),
        )
        assert receipt is None or not receipt.get("refused"), f"{case_name}: {receipt}"

        seen_call: dict[str, Any] = {}
        monkeypatch.setattr(
            "mtplx.block_draft.load_or_cached_block_drafter",
            lambda r, p: SimpleNamespace(),
        )

        def fake_generate_block_draft(rt_arg, pids, **kwargs):
            seen_call["prompt_len"] = len(pids)
            seen_call["restored_length"] = kwargs["restored_length"]
            seen_call["restored_cache"] = kwargs["restored_cache"]
            seen_call["cache_offset"] = kwargs["restored_cache"][1].offset
            return _fake_bd_result(len(pids))

        monkeypatch.setattr("mtplx.block_draft.generate_block_draft", fake_generate_block_draft)
        out = _maybe_generate_block_draft(
            rt,
            retry_prompt,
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
            session_bank=case_bank,
            session_id=f"pi-retry-{case_name}",
            session_restore_mode="reference",
            session_template_hash="tmpl-1",
            session_draft_head_identity="draft-1",
            session_policy_fingerprint="fp-1",
            mtp_history_policy="committed",
            capture_final_state=False,
            commit_prompt_state_to_bank=False,
        )
        assert out is not None, case_name
        assert seen_call["restored_length"] == 60_000, case_name
        assert seen_call["restored_cache"] is live_cache, case_name
        assert seen_call["cache_offset"] == 60_000, case_name
        assert seen_call["prompt_len"] - seen_call["restored_length"] == 20, case_name


def test_r2_p1_2_block_draft_equal_length_retry_without_ring_reuses_60k_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R2 P1 #2 Sub-case B: Equal-length 60,020-token retry with seed logits and
    a 60,000-token checkpoint, but NO saved block-drafter context ring, must NOT
    consume and destroy the lease: admission credits 60,000 (not 60,020), and
    _maybe_generate_block_draft restores the 60,000-token checkpoint (20 suffix
    tokens). With a saved ring, all 60,020 tokens resume at zero suffix; without
    a ring or earlier checkpoint, admission credits 0 and the lease stays intact."""
    from mtplx.engine_session import EngineSessionManager
    from mtplx.generation import _put_block_draft_ring_cache
    from mtplx.token_ids import as_token_tuple

    rt, bank, base_identity, gib, limit_bytes = _make_64gb_qwen4_admission_env(
        monkeypatch, tmp_path, active_gib=45.5, limit_gib=48.0
    )
    prompt_60020 = list(range(1, 60_021))
    live_cache = [_DummyRecurrentCache(7.0), _DummyKVCache(60_020, one_copy=True)]
    b60k = (60_000, snapshot_untrimmable_cache(live_cache), None)
    entry = bank.put(
        runtime=rt,
        token_ids=prompt_60020,
        cache=live_cache,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="pi-eq-noring",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[b60k],
        mtp_history_snapshot=None,
        snapshot_epoch=60_020,
        nbytes_override=int(2.2 * gib),
    )
    assert entry is not None and entry.cache_ref is live_cache

    sessions = EngineSessionManager(bank=bank)
    sess = sessions.get_or_create("pi-eq-noring")
    sess.committed_token_ids = as_token_tuple(prompt_60020)

    bd_identity = {
        **base_identity,
        "require_mtp_history": False,
        "require_block_draft_ring": True,
    }
    state = SimpleNamespace(
        runtime=rt,
        args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
        compute_mode="lossless",
        metal_memory_caps={"memory_limit_bytes": limit_bytes},
        memory_plan=SimpleNamespace(
            kv_bytes_per_token_effective=40 * 1024,
            aux_bytes_per_token=12 * 1024,
            prefill_transient_bytes_per_token=0,
        ),
        sessions=sessions,
        dashboard=SimpleNamespace(),
    )

    # 1. Admission and live-session coverage BOTH credit 60,000 (not 60,020!),
    #    protect the lease, and admit cleanly.
    plan = bank.restore_plan(prompt_60020, near_prefix=True, runtime=rt, **bd_identity)
    assert plan["reuse_tokens"] == 60_000
    assert plan["mode"] == "near_prefix"
    assert entry.token_ids in plan["keys"]
    assert (
        bank.session_coverage_tokens(
            "pi-eq-noring",
            prompt_60020,
            mtp_history_policy="committed",
            require_mtp_history=False,
            require_block_draft_ring=True,
            runtime=rt,
        )
        == 60_000
    )
    pricing: dict[str, Any] = {}
    receipt = openai_server._prefill_admission_shed(
        state,
        prompt_ids=prompt_60020,
        session_bank=bank,
        session_id="pi-eq-noring",
        max_new_tokens=256,
        mtp_depth=3,
        restore_mode="reference",
        commit_prompt_prefix=False,
        restore_identity=dict(bd_identity),
        pricing=pricing,
    )
    assert receipt is None or not receipt.get("refused"), f"unexpected refusal: {receipt}"
    assert entry.cache_ref is live_cache

    # 2. Exact restore with require_block_draft_ring=True refuses WITHOUT consuming
    #    entry.cache_ref!
    eq_miss = bank.restore(
        rt,
        prompt_60020,
        mode="reference",
        session_id="pi-eq-noring",
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        require_mtp_history=False,
        require_block_draft_ring=True,
    )
    assert eq_miss is None
    assert entry.cache_ref is live_cache

    # 3. _maybe_generate_block_draft restores the 60,000 checkpoint (20 suffix tokens)
    #    using the intact live cache instead of losing the lease and prefilling 60,020.
    seen_call: dict[str, Any] = {}
    monkeypatch.setattr(
        "mtplx.block_draft.load_or_cached_block_drafter",
        lambda r, p: SimpleNamespace(),
    )

    def fake_generate_block_draft(rt_arg, pids, **kwargs):
        seen_call["prompt_len"] = len(pids)
        seen_call["restored_length"] = kwargs["restored_length"]
        seen_call["restored_cache"] = kwargs["restored_cache"]
        seen_call["restored_logits"] = kwargs["restored_logits"]
        seen_call["restored_ring"] = kwargs["restored_ring"]
        seen_call["cache_offset"] = (
            kwargs["restored_cache"][1].offset if kwargs["restored_cache"] is not None else None
        )
        return _fake_bd_result(len(pids))

    monkeypatch.setattr("mtplx.block_draft.generate_block_draft", fake_generate_block_draft)
    out = _maybe_generate_block_draft(
        rt,
        prompt_60020,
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
        session_id="pi-eq-noring",
        session_restore_mode="reference",
        session_template_hash="tmpl-1",
        session_draft_head_identity="draft-1",
        session_policy_fingerprint="fp-1",
        mtp_history_policy="committed",
        capture_final_state=False,
        commit_prompt_state_to_bank=False,
    )
    assert out is not None
    assert seen_call["restored_length"] == 60_000
    assert seen_call["restored_cache"] is live_cache
    assert seen_call["cache_offset"] == 60_000
    assert seen_call["prompt_len"] - seen_call["restored_length"] == 20

    # 4. Control A: when a saved drafter ring IS present, admission credits all
    #    60,020 tokens and _maybe_generate_block_draft resumes at 60,020 (0 suffix).
    bank_with_ring = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
    live_cache_ring = [_DummyRecurrentCache(8.0), _DummyKVCache(60_020, one_copy=True)]
    bank_with_ring.put(
        runtime=rt,
        token_ids=prompt_60020,
        cache=live_cache_ring,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="pi-eq-ring",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[(60_000, snapshot_untrimmable_cache(live_cache_ring), None)],
        mtp_history_snapshot=None,
        snapshot_epoch=60_020,
        nbytes_override=int(2.2 * gib),
    )
    fake_ring = SimpleNamespace(end=60_020)
    _put_block_draft_ring_cache(rt, (60_020, hash(tuple(prompt_60020))), fake_ring)
    plan_ring = bank_with_ring.restore_plan(
        prompt_60020, near_prefix=True, runtime=rt, **bd_identity
    )
    assert plan_ring["reuse_tokens"] == 60_020
    assert plan_ring["mode"] == "exact"

    seen_call.clear()
    out_ring = _maybe_generate_block_draft(
        rt,
        prompt_60020,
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
        session_bank=bank_with_ring,
        session_id="pi-eq-ring",
        session_restore_mode="reference",
        session_template_hash="tmpl-1",
        session_draft_head_identity="draft-1",
        session_policy_fingerprint="fp-1",
        mtp_history_policy="committed",
        capture_final_state=False,
        commit_prompt_state_to_bank=False,
    )
    assert out_ring is not None
    assert seen_call["restored_length"] == 60_020
    assert seen_call["restored_ring"] is fake_ring
    assert seen_call["restored_logits"] is not None

    # 5. Control B: NO ring AND NO earlier checkpoint < 60,020 -> admission credits
    #    0, and _maybe_generate_block_draft preserves the untouched live cache.
    rt._mtplx_block_draft_ring_cache.clear()
    bank_no_ckpt = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
    live_cache_no_ckpt = [_DummyRecurrentCache(9.0), _DummyKVCache(60_020, one_copy=True)]
    entry_no_ckpt = bank_no_ckpt.put(
        runtime=rt,
        token_ids=prompt_60020,
        cache=live_cache_no_ckpt,
        logits=mx.zeros((1, 32), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        keep_live_ref=True,
        session_id="pi-eq-nockpt",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="draft-1",
        policy_fingerprint="fp-1",
        gdn_boundaries=[(60_020, snapshot_untrimmable_cache(live_cache_no_ckpt), None)],
        mtp_history_snapshot=None,
        snapshot_epoch=60_020,
        nbytes_override=int(2.2 * gib),
    )
    assert entry_no_ckpt is not None
    plan_none = bank_no_ckpt.restore_plan(
        prompt_60020, near_prefix=True, runtime=rt, **bd_identity
    )
    assert plan_none["reuse_tokens"] == 0
    assert (
        bank_no_ckpt.session_coverage_tokens(
            "pi-eq-nockpt",
            prompt_60020,
            mtp_history_policy="committed",
            require_mtp_history=False,
            require_block_draft_ring=True,
            runtime=rt,
        )
        == 0
    )
    seen_call.clear()
    out_cold = _maybe_generate_block_draft(
        rt,
        prompt_60020,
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
        session_bank=bank_no_ckpt,
        session_id="pi-eq-nockpt",
        session_restore_mode="reference",
        session_template_hash="tmpl-1",
        session_draft_head_identity="draft-1",
        session_policy_fingerprint="fp-1",
        mtp_history_policy="committed",
        capture_final_state=False,
        commit_prompt_state_to_bank=False,
    )
    assert out_cold is not None
    assert seen_call["restored_length"] == 0
    assert entry_no_ckpt.cache_ref is live_cache_no_ckpt


def test_r2_p2_packaged_dashboard_bundle_has_cancelled_and_cached_rate_fix() -> None:
    """R2 P2: The packaged mtplx/dashboard/_static Vite bundle must match the
    TypeScript source: it must delete activePrefillByRequest on phase==='cancelled'
    and subtract cached_tokens from tokens_done in live prefill throughput."""
    import re

    static_dir = Path(__file__).resolve().parents[1] / "mtplx" / "dashboard" / "_static"
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    match = re.search(r'src="\./(assets/index-[^"]+\.js)"', index_html)
    assert match is not None, f"Could not locate bundled JS in {static_dir / 'index.html'}"
    bundle_path = static_dir / match.group(1)
    assert bundle_path.is_file(), f"Missing packaged dashboard bundle: {bundle_path}"
    js = bundle_path.read_text(encoding="utf-8")
    assert 'phase==="cancelled"' in js and "delete " in js and "activePrefillByRequest" in js
    assert re.search(r"tokens_done-\([^)]*cached_tokens\?\?0\)", js) is not None


# ===========================================================================
# Part 6: Review Round 3 Fixes (P1 #1 - #4)
# ===========================================================================


def test_r3_p1_1_older_ssd_exact_prefix_does_not_evict_longer_ram_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R3 P1 #1: On default SSD-enabled servers, retrying a 60,020-token prompt
    against a 60,050-token lease or an equal-length 60,020-token no-ring lease
    (each with a 60,000 checkpoint) PLUS an older 1,024-token exact prefix on
    SSD must restore 60,000 from RAM and forward ONLY 20 tokens instead of
    letting the 1,024-token SSD restore retire the live lease. When SSD holds
    a genuinely longer exact prefix than RAM, SSD wins and retires the stale
    RAM lease normally."""
    from mtplx.cache_bank.cold_tier import SessionBankColdTier

    rt, _unused_bank, base_identity, gib, limit_bytes = _make_64gb_qwen4_admission_env(
        monkeypatch, tmp_path, active_gib=45.5, limit_gib=48.0
    )
    prompt_60020 = list(range(1, 60_021))
    ssd_prefix_1024 = prompt_60020[:1_024]
    bd_identity = {
        **base_identity,
        "require_mtp_history": False,
        "require_block_draft_ring": True,
    }
    monkeypatch.setattr(
        "mtplx.block_draft.load_or_cached_block_drafter",
        lambda r, p: SimpleNamespace(),
    )

    seen_call: dict[str, Any] = {}

    def fake_generate_block_draft(rt_arg, pids, **kwargs):
        seen_call["prompt_len"] = len(pids)
        seen_call["restored_length"] = kwargs["restored_length"]
        seen_call["restored_cache"] = kwargs["restored_cache"]
        seen_call["cache_offset"] = (
            kwargs["restored_cache"][1].offset if kwargs["restored_cache"] is not None else None
        )
        return _fake_bd_result(len(pids))

    monkeypatch.setattr("mtplx.block_draft.generate_block_draft", fake_generate_block_draft)

    for case_name, lease_tokens in (
        ("strict_prefix_60050_lease", prompt_60020 + list(range(200_000, 200_030))),
        ("equal_len_60020_noring_lease", list(prompt_60020)),
    ):
        cold_tier = SessionBankColdTier(
            base_dir=tmp_path / f"r3_p1_1_{case_name}",
            mode="on",
            max_bytes=256 * 1024 * 1024,
            min_prefix_tokens=64,
        )
        try:
            bank = SessionBank(
                max_bytes=4 * gib,
                per_session_max_bytes=4 * gib,
                cold_tier=cold_tier,
            )
            sess_id = f"pi-r3-1-{case_name}"
            # Seed older 1,024-token exact prefix onto SSD for the same session.
            old_trunk = [_DummyRecurrentCache(1.0), _DummyKVCache(1_024)]
            old_entry = bank.put(
                runtime=rt,
                token_ids=ssd_prefix_1024,
                cache=old_trunk,
                logits=mx.zeros((1, 32), dtype=mx.float32),
                hidden=None,
                hidden_variant="post_norm",
                keep_live_ref=False,
                session_id=sess_id,
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                gdn_boundaries=[(1_024, snapshot_untrimmable_cache(old_trunk), None)],
                mtp_history_snapshot=None,
                snapshot_epoch=1_024,
            )
            assert old_entry is not None
            assert cold_tier.flush(timeout_s=10.0) is True
            bank._entries.clear()

            # Now install the live 60K one-copy RAM lease with checkpoint at 60,000.
            live_cache = [
                _DummyRecurrentCache(6.0),
                _DummyKVCache(len(lease_tokens), one_copy=True),
            ]
            entry = bank.put(
                runtime=rt,
                token_ids=lease_tokens,
                cache=live_cache,
                logits=mx.zeros((1, 32), dtype=mx.float32),
                hidden=None,
                hidden_variant="post_norm",
                keep_live_ref=True,
                session_id=sess_id,
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                gdn_boundaries=[(60_000, snapshot_untrimmable_cache(live_cache), None)],
                mtp_history_snapshot=None,
                snapshot_epoch=len(lease_tokens),
                nbytes_override=int(2.2 * gib),
            )
            assert entry is not None and entry.cache_ref is live_cache
            assert (
                bank.cold_exact_prefix_len(
                    prompt_60020,
                    model_path=str(rt.model_path),
                    mtp_enabled=True,
                    hidden_variant="post_norm",
                    template_hash="tmpl-1",
                    mtp_history_policy="committed",
                    draft_head_identity="draft-1",
                    policy_fingerprint="fp-1",
                    require_mtp_history=False,
                )
                == 1_024
            )

            # Admission credits 60,000 and admits cleanly.
            plan = bank.restore_plan(prompt_60020, near_prefix=True, runtime=rt, **bd_identity)
            assert plan["reuse_tokens"] == 60_000, case_name

            seen_call.clear()
            out = _maybe_generate_block_draft(
                rt,
                prompt_60020,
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
                session_id=sess_id,
                session_restore_mode="reference",
                session_template_hash="tmpl-1",
                session_draft_head_identity="draft-1",
                session_policy_fingerprint="fp-1",
                mtp_history_policy="committed",
                capture_final_state=False,
                commit_prompt_state_to_bank=False,
            )
            assert out is not None, case_name
            assert seen_call["restored_length"] == 60_000, case_name
            assert seen_call["restored_cache"] is live_cache, case_name
            assert seen_call["cache_offset"] == 60_000, case_name
            assert seen_call["prompt_len"] - seen_call["restored_length"] == 20, case_name
            assert out.stats.ssd_cache_hit is False, case_name
            assert not any(
                ev.get("reason") == "superseded_session_lease" for ev in bank.eviction_log
            ), case_name
        finally:
            cold_tier.close()

    # Control: when SSD holds a LONGER exact prefix (2,048) than RAM's stale
    # checkpoint (1,000), SSD wins and retires the stale RAM lease normally.
    cold_longer = SessionBankColdTier(
        base_dir=tmp_path / "r3_p1_1_longer_ssd_wins",
        mode="on",
        max_bytes=256 * 1024 * 1024,
        min_prefix_tokens=64,
    )
    try:
        bank_ctrl = SessionBank(
            max_bytes=4 * gib,
            per_session_max_bytes=4 * gib,
            cold_tier=cold_longer,
        )
        ctrl_prompt = list(range(1, 2_069))
        ssd_2048 = ctrl_prompt[:2_048]
        ssd_trunk = [_DummyRecurrentCache(2.0), _DummyKVCache(2_048)]
        assert (
            bank_ctrl.put(
                runtime=rt,
                token_ids=ssd_2048,
                cache=ssd_trunk,
                logits=mx.zeros((1, 32), dtype=mx.float32),
                hidden=None,
                hidden_variant="post_norm",
                keep_live_ref=False,
                session_id="pi-ctrl-ssd",
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                gdn_boundaries=[(2_048, snapshot_untrimmable_cache(ssd_trunk), None)],
                mtp_history_snapshot=None,
                snapshot_epoch=2_048,
            )
            is not None
        )
        assert cold_longer.flush(timeout_s=10.0) is True
        bank_ctrl._entries.clear()

        stale_tokens = ctrl_prompt[:1_024] + list(range(900_000, 900_026))
        stale_cache = [_DummyRecurrentCache(1.0), _DummyKVCache(len(stale_tokens), one_copy=True)]
        stale_entry = bank_ctrl.put(
            runtime=rt,
            token_ids=stale_tokens,
            cache=stale_cache,
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            hidden_variant="post_norm",
            keep_live_ref=True,
            session_id="pi-ctrl-ssd",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            gdn_boundaries=[(1_000, snapshot_untrimmable_cache(stale_cache), None)],
            mtp_history_snapshot=None,
            snapshot_epoch=len(stale_tokens),
            nbytes_override=int(512 * 1024 * 1024),
        )
        assert stale_entry is not None
        seen_call.clear()
        out_ctrl = _maybe_generate_block_draft(
            rt,
            ctrl_prompt,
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
            session_bank=bank_ctrl,
            session_id="pi-ctrl-ssd",
            session_restore_mode="reference",
            session_template_hash="tmpl-1",
            session_draft_head_identity="draft-1",
            session_policy_fingerprint="fp-1",
            mtp_history_policy="committed",
            capture_final_state=False,
            commit_prompt_state_to_bank=False,
        )
        assert out_ctrl is not None
        assert seen_call["restored_length"] == 2_048
        assert seen_call["prompt_len"] - seen_call["restored_length"] == 20
        assert out_ctrl.stats.ssd_cache_hit is True
        assert any(
            ev.get("reason") == "superseded_session_lease" for ev in bank_ctrl.eviction_log
        )
        assert stale_entry.cache_ref is None
    finally:
        cold_longer.close()


def test_r3_p1_2_committed_mtp_rejects_checkpoint_outside_mtp_window_and_without_hidden(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R3 P1 #2: On a 131,100-token prompt whose automatic last_window policy
    retained only the last 8,192 MTP history rows, a recurrent checkpoint at
    60,000 (no boundary hidden state AND/OR outside the 8,192 MTP window) must
    credit 0 for committed-MTP restore_plan, session_coverage_tokens, and
    _live_session_prefix_tokens, while block drafting (require_mtp_history=False)
    still credits 60,000. A checkpoint inside the 8,192 window WITH boundary
    hidden state still credits normally."""
    from mtplx.cache_state import snapshot_cache
    from mtplx.engine_session import EngineSessionManager
    from mtplx.token_ids import as_token_tuple

    rt, _unused_bank, base_identity, gib, limit_bytes = _make_64gb_qwen4_admission_env(
        monkeypatch, tmp_path, active_gib=45.5, limit_gib=48.0
    )
    prompt_131k = list(range(1, 131_101))
    retry_60020 = prompt_131k[:60_020]
    retry_125020 = prompt_131k[:125_020]
    hidden_vec = mx.zeros((1, 1, 16), dtype=mx.float16)

    for storage_mode in ("live_lease", "clone_snapshot"):
        for case_name, retry_prompt, ckpt_pos, ckpt_hidden, expected_mtp, expected_bd in (
            ("60k_no_hidden_outside_window", retry_60020, 60_000, None, 0, 60_000),
            ("60k_with_hidden_outside_window", retry_60020, 60_000, hidden_vec, 0, 60_000),
            ("125k_no_hidden_inside_window", retry_125020, 125_000, None, 0, 125_000),
            ("125k_with_hidden_inside_window", retry_125020, 125_000, hidden_vec, 125_000, 125_000),
        ):
            bank = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib)
            trunk_cache = [
                _DummyRecurrentCache(5.0),
                _DummyKVCache(131_100, one_copy=(storage_mode == "live_lease")),
            ]
            mtp_cache_8k = _DummyKVCache(8_192, one_copy=(storage_mode == "live_lease"))
            boundary_rec = (ckpt_pos, snapshot_untrimmable_cache(trunk_cache), ckpt_hidden)
            sess_id = f"pi-131k-{storage_mode}-{case_name}"
            put_kwargs: dict[str, Any] = {
                "runtime": rt,
                "token_ids": prompt_131k,
                "cache": trunk_cache,
                "logits": mx.zeros((1, 32), dtype=mx.float32),
                "hidden": hidden_vec,
                "hidden_variant": "post_norm",
                "keep_live_ref": (storage_mode == "live_lease"),
                "session_id": sess_id,
                "template_hash": "tmpl-1",
                "mtp_history_policy": "last_window",
                "draft_head_identity": "draft-1",
                "policy_fingerprint": "fp-1",
                "gdn_boundaries": [boundary_rec],
                "snapshot_epoch": 131_100,
                "mtp_snapshot_epoch": 131_100,
                "nbytes_override": int(2.2 * gib),
            }
            if storage_mode == "live_lease":
                put_kwargs["mtp_history_cache_ref"] = [mtp_cache_8k]
            else:
                put_kwargs["mtp_history_snapshot"] = snapshot_cache([mtp_cache_8k])
            entry = bank.put(**put_kwargs)
            assert entry is not None, (storage_mode, case_name)

            sessions = EngineSessionManager(bank=bank)
            sess = sessions.get_or_create(sess_id)
            sess.committed_token_ids = as_token_tuple(prompt_131k)
            state = SimpleNamespace(
                runtime=rt,
                args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
                compute_mode="lossless",
                metal_memory_caps={"memory_limit_bytes": limit_bytes},
                memory_plan=SimpleNamespace(
                    kv_bytes_per_token_effective=40 * 1024,
                    aux_bytes_per_token=12 * 1024,
                    prefill_transient_bytes_per_token=0,
                ),
                sessions=sessions,
                dashboard=SimpleNamespace(),
            )

            # Committed-MTP planning & coverage checks.
            mtp_plan = bank.restore_plan(retry_prompt, near_prefix=True, **base_identity)
            assert mtp_plan["reuse_tokens"] == expected_mtp, (storage_mode, case_name, mtp_plan)
            mtp_cov = bank.session_coverage_tokens(
                sess_id,
                retry_prompt,
                mtp_history_policy="committed",
            )
            assert mtp_cov == expected_mtp, (storage_mode, case_name, mtp_cov)
            live_cov = openai_server._live_session_prefix_tokens(
                state,
                retry_prompt,
                bank,
                restore_identity=base_identity,
            )
            if expected_mtp == 0:
                assert live_cov == 0, (storage_mode, case_name, live_cov)
            else:
                assert live_cov > 0, (storage_mode, case_name, live_cov)

            # Block-drafter (require_mtp_history=False) still credits the trunk checkpoint.
            bd_id = {**base_identity, "require_mtp_history": False, "require_block_draft_ring": True}
            bd_plan = bank.restore_plan(retry_prompt, near_prefix=True, **bd_id)
            assert bd_plan["reuse_tokens"] == expected_bd, (storage_mode, case_name, bd_plan)
            bd_cov = bank.session_coverage_tokens(
                sess_id,
                retry_prompt,
                mtp_history_policy="committed",
                require_mtp_history=False,
                require_block_draft_ring=True,
            )
            assert bd_cov == expected_bd, (storage_mode, case_name, bd_cov)

            # On the primary 60K live-lease case, admission refuses cleanly at 0 credit.
            if storage_mode == "live_lease" and case_name == "60k_no_hidden_outside_window":
                receipt = openai_server._prefill_admission_shed(
                    state,
                    prompt_ids=retry_prompt,
                    session_bank=bank,
                    session_id=sess_id,
                    max_new_tokens=256,
                    mtp_depth=3,
                    restore_mode="reference",
                    commit_prompt_prefix=False,
                    restore_identity=dict(base_identity),
                )
                assert receipt is not None and receipt.get("refused") is True
                assert receipt.get("reusable_prefix_tokens") == 0


def test_r3_p1_3_refused_bypass_preserves_only_warm_lease_for_next_block_draft_turn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R3 P1 #3: On a 64 GiB Mac (45.5 GiB active, 48 GiB cap, SSD off) with a
    2.36 GB warm 60K trunk-only lease, a structured-output / logprob bypass that
    still exceeds the 48 GiB hard cap even if the lease were freed MUST refuse
    WITHOUT discarding the owner's only warm lease, so the next block-draft turn
    still succeeds. When freeing the lease WOULD let the bypass fit, Step 9
    still releases it and admits the request."""
    rt, _unused_bank, base_identity, gib, limit_bytes = _make_64gb_qwen4_admission_env(
        monkeypatch, tmp_path, active_gib=45.5, limit_gib=48.0
    )
    shared_60k = list(range(1, 60_001))
    lease_tokens = shared_60k + list(range(200_000, 200_050))
    req_tokens = shared_60k + list(range(300_000, 300_020))
    lease_bytes = 2_362_232_172
    bd_identity = {
        **base_identity,
        "require_mtp_history": False,
        "require_block_draft_ring": True,
    }

    def _run_sequence(*, base_without_bank_bytes: int, expect_bypass_refused: bool):
        bank = SessionBank(max_bytes=4 * gib, per_session_max_bytes=4 * gib, cold_tier=None)
        live_cache = [_DummyRecurrentCache(4.0), _DummyKVCache(len(lease_tokens), one_copy=True)]
        entry = bank.put(
            runtime=rt,
            token_ids=lease_tokens,
            cache=live_cache,
            logits=mx.zeros((1, 32), dtype=mx.float32),
            hidden=None,
            hidden_variant="post_norm",
            keep_live_ref=True,
            session_id="pi-64gb-r3",
            template_hash="tmpl-1",
            mtp_history_policy="committed",
            draft_head_identity="draft-1",
            policy_fingerprint="fp-1",
            gdn_boundaries=[(60_000, snapshot_untrimmable_cache(live_cache), None)],
            mtp_history_snapshot=None,
            snapshot_epoch=len(lease_tokens),
            nbytes_override=lease_bytes,
        )
        assert entry is not None
        # Model a 2.36 GB live lease without allocating 2.36 GB of dummy tensors.
        entry.lease_pinned_nbytes = lease_bytes
        entry.oversized_nbytes = lease_bytes
        assert entry.held_nbytes >= lease_bytes

        # Dynamic allocator mock: credits every released bank byte immediately.
        monkeypatch.setattr(
            openai_server,
            "_mlx_memory_stats_live",
            lambda: {
                "ok": True,
                "active_memory_bytes": int(base_without_bank_bytes + bank.total_nbytes),
                "cache_memory_bytes": 0,
            },
        )
        monkeypatch.setattr(openai_server, "_read_system_memory", lambda: None)

        state = SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
            compute_mode="lossless",
            metal_memory_caps={"memory_limit_bytes": limit_bytes},
            memory_plan=SimpleNamespace(
                kv_bytes_per_token_effective=40 * 1024,
                aux_bytes_per_token=12 * 1024,
                prefill_transient_bytes_per_token=0,
            ),
            sessions=SimpleNamespace(bank=bank),
            dashboard=SimpleNamespace(),
        )

        # 1. Initial block-draft turn fits with 60,000-token credit.
        rec_bd1 = openai_server._prefill_admission_shed(
            state,
            prompt_ids=req_tokens,
            session_bank=bank,
            session_id="pi-64gb-r3",
            max_new_tokens=256,
            mtp_depth=3,
            restore_mode="reference",
            commit_prompt_prefix=False,
            restore_identity=dict(bd_identity),
        )
        assert rec_bd1 is None or not rec_bd1.get("refused")

        # 2. Structured-output / logprob bypass (committed-MTP identity, 0 credit).
        rec_bypass = openai_server._prefill_admission_shed(
            state,
            prompt_ids=req_tokens,
            session_bank=bank,
            session_id="pi-64gb-r3",
            max_new_tokens=256,
            mtp_depth=3,
            restore_mode="reference",
            commit_prompt_prefix=False,
            restore_identity=dict(base_identity),
        )
        assert rec_bypass is not None
        if expect_bypass_refused:
            assert rec_bypass.get("refused") is True
            assert rec_bypass.get("reusable_prefix_tokens") == 0
            assert "same_conversation_released_no_ssd" not in (
                rec_bypass.get("reclamation_steps") or []
            )
            assert entry.token_ids in bank._entries
            assert entry.cache_ref is live_cache

            # 3. Subsequent compatible block-draft retry STILL gets 60,000 credit and succeeds!
            rec_bd2 = openai_server._prefill_admission_shed(
                state,
                prompt_ids=req_tokens,
                session_bank=bank,
                session_id="pi-64gb-r3",
                max_new_tokens=256,
                mtp_depth=3,
                restore_mode="reference",
                commit_prompt_prefix=False,
                restore_identity=dict(bd_identity),
            )
            assert rec_bd2 is None or not rec_bd2.get("refused"), f"retry failed: {rec_bd2}"
            assert entry.token_ids in bank._entries
        else:
            assert not rec_bypass.get("refused"), f"should have fit after releasing lease: {rec_bypass}"
            assert "same_conversation_released_no_ssd" in (
                rec_bypass.get("reclamation_steps") or []
            )
            assert entry.token_ids not in bank._entries

    # Case A (45.5 GiB active -> ~43.3 GiB base + 2.36 GB lease):
    # Even freeing the 2.36 GB lease leaves projected usage > 48.0 GiB cap -> preserve lease!
    _run_sequence(
        base_without_bank_bytes=int(45.5 * gib) - lease_bytes,
        expect_bypass_refused=True,
    )
    # Case B (Control: 41.0 GiB base + 2.36 GB lease = ~43.2 GiB active):
    # Over 48.0 GiB with the lease held, but freeing 2.36 GB drops under 48.0 GiB -> release and admit!
    _run_sequence(
        base_without_bank_bytes=int(41.0 * gib),
        expect_bypass_refused=False,
    )


def test_r3_p1_4_committed_mtp_ssd_lookup_continues_past_longer_trunk_only_row(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R3 P1 #4: When SSD stores both a 59,904-token committed-MTP row and a
    longer 60,000-token trunk-only row (with hidden absent, with seed hidden
    present, or with stale manifest mtp_snapshot_epoch and missing decoded MTP
    payload), committed-MTP exact_prefix_len and lookup MUST continue
    longest-first past the ineligible 60,000 row, restore 59,904, and forward
    only 116 suffix tokens, while require_mtp_history=False still uses 60,000."""
    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from mtplx.cache_state import snapshot_cache

    rt = _make_bank_runtime(one_copy=False)
    rt.model_path = str(tmp_path / "model-r3-4")
    rt.make_mtp_cache = lambda: [_DummyKVCache(0)]

    prompt_60020 = list(range(1, 60_021))
    prefix_59904 = prompt_60020[:59_904]
    prefix_60000 = prompt_60020[:60_000]
    hidden_vec = mx.zeros((1, 1, 16), dtype=mx.float16)

    for case_name, trunk_hidden, force_manifest_epoch in (
        ("60k_trunk_hidden_absent", None, False),
        ("60k_trunk_seed_hidden_present", hidden_vec, False),
        ("60k_trunk_decoded_missing_mtp_payload", hidden_vec, True),
    ):
        cold_tier = SessionBankColdTier(
            base_dir=tmp_path / f"r3_p1_4_{case_name}",
            mode="on",
            max_bytes=512 * 1024 * 1024,
            min_prefix_tokens=64,
        )
        try:
            bank = SessionBank(
                max_bytes=512 * 1024 * 1024,
                per_session_max_bytes=512 * 1024 * 1024,
                cold_tier=cold_tier,
            )
            # Store compatible 59,904-token committed-MTP row first.
            trunk_59k = [_DummyRecurrentCache(1.5), _DummyKVCache(59_904)]
            mtp_59k = [_DummyKVCache(59_903)]
            e59 = bank.put(
                runtime=rt,
                token_ids=prefix_59904,
                cache=trunk_59k,
                logits=mx.zeros((1, 32), dtype=mx.float32),
                hidden=hidden_vec,
                hidden_variant="post_norm",
                keep_live_ref=False,
                session_id="sess-r3-4",
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                gdn_boundaries=[(59_904, snapshot_untrimmable_cache(trunk_59k), hidden_vec)],
                mtp_history_snapshot=snapshot_cache(mtp_59k),
                snapshot_epoch=59_904,
                mtp_snapshot_epoch=59_904,
            )
            assert e59 is not None
            assert cold_tier.flush(timeout_s=10.0) is True

            # Store longer 60,000-token trunk-only row with matching identities.
            trunk_60k = [_DummyRecurrentCache(2.5), _DummyKVCache(60_000)]
            e60 = bank.put(
                runtime=rt,
                token_ids=prefix_60000,
                cache=trunk_60k,
                logits=mx.zeros((1, 32), dtype=mx.float32),
                hidden=trunk_hidden,
                hidden_variant="post_norm",
                keep_live_ref=False,
                session_id="sess-r3-4",
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                gdn_boundaries=[(60_000, snapshot_untrimmable_cache(trunk_60k), None)],
                mtp_history_snapshot=None,
                snapshot_epoch=60_000,
            )
            assert e60 is not None
            assert cold_tier.flush(timeout_s=10.0) is True
            bank._entries.clear()

            if force_manifest_epoch:
                # Simulate a row whose manifest claims mtp_snapshot_epoch=60000
                # even though its decoded payload carries no mtp_history_snapshot.
                with cold_tier._connect() as conn:
                    conn.execute(
                        "UPDATE entries SET mtp_snapshot_epoch = snapshot_epoch WHERE prefix_len = 60000"
                    )
                    conn.commit()
            else:
                # Manifest probe must report 59,904 for committed MTP.
                assert (
                    bank.cold_exact_prefix_len(
                        prompt_60020,
                        model_path=str(rt.model_path),
                        mtp_enabled=True,
                        hidden_variant="post_norm",
                        template_hash="tmpl-1",
                        mtp_history_policy="committed",
                        draft_head_identity="draft-1",
                        policy_fingerprint="fp-1",
                    )
                    == 59_904
                ), case_name

            # Committed-MTP direct restore must skip 60,000 and restore 59,904.
            restored = bank.restore(
                rt,
                prompt_60020,
                mode="clone",
                session_id="sess-r3-4",
                hidden_variant="post_norm",
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
            )
            assert restored is not None, case_name
            assert restored.ssd_cache_hit is True, case_name
            assert restored.entry.prefix_len == 59_904, case_name
            assert restored.mtp_history_cache is not None, case_name
            bank._entries.clear()

            # Production restore_or_prefill_prompt_state must restore 59,904 and
            # forward ONLY the 116-token suffix (never cold prefill 60,020).
            forwarded: list[list[int]] = []

            def fake_suffix(rt_arg, restored_arg, suffix_arg, **kwargs):
                forwarded.append(list(suffix_arg))
                restored_arg.cache[1].offset += len(suffix_arg)
                return mx.zeros((1, 32), dtype=mx.float32), hidden_vec, 0.01, 0.0

            def fail_cold(*args, **kwargs):
                raise AssertionError(f"{case_name}: cold prefill must NOT run!")

            monkeypatch.setattr("mtplx.generation._prefill_restored_prompt_suffix", fake_suffix)
            monkeypatch.setattr("mtplx.generation._prefill_committed_mtp_history_streaming", fail_cold)
            monkeypatch.setattr("mtplx.generation._prefill", fail_cold)

            ps = restore_or_prefill_prompt_state(
                rt,
                prompt_60020,
                base_hidden_variant="post_norm",
                mtp_history_policy="committed",
                session_bank=bank,
                restore_mode="clone",
                session_id="sess-r3-4",
                template_hash="tmpl-1",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                store_prefix_snapshot=False,
            )
            assert ps.cache_hit is True, case_name
            assert ps.ssd_cache_hit is True, case_name
            assert ps.cached_tokens == 59_904, case_name
            assert ps.suffix_tokens == 116, case_name
            assert len(forwarded) == 1 and len(forwarded[0]) == 116, case_name

            # Control: block-drafter (require_mtp_history=False) still gets 60,000!
            bank._entries.clear()
            assert (
                bank.cold_exact_prefix_len(
                    prompt_60020,
                    model_path=str(rt.model_path),
                    mtp_enabled=True,
                    hidden_variant="post_norm",
                    template_hash="tmpl-1",
                    mtp_history_policy="committed",
                    draft_head_identity="draft-1",
                    policy_fingerprint="fp-1",
                    require_mtp_history=False,
                )
                == 60_000
            ), case_name
            bd_restored = bank.restore(
                rt,
                prompt_60020,
                mode="clone",
                session_id="sess-r3-4",
                hidden_variant="post_norm",
                template_hash="tmpl-1",
                mtp_history_policy="committed",
                draft_head_identity="draft-1",
                policy_fingerprint="fp-1",
                require_mtp_history=False,
            )
            assert bd_restored is not None and bd_restored.entry.prefix_len == 60_000, case_name
        finally:
            cold_tier.close()
