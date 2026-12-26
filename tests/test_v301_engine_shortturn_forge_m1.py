from __future__ import annotations

import logging
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation as gen
from mtplx.block_draft import (
    BlockDrafter,
    BlockDrafterSpec,
    FastBlockDrafterRuntime,
    ProposalHead,
    TargetHead,
    load_block_drafter,
    save_block_drafter,
)
from mtplx.block_draft import serve_loop as serve_loop_mod
from mtplx.block_draft.kernels import gated_conv_causal
from mtplx.block_draft.spec import CodeBridgeSpec, LayerAttention
from mtplx.engine.site import PROGRAM_BYTES_ENV, PROGRAMS_ENV, ReplaySite
from mtplx.graphbank import (
    FixedM4CapacityPlan,
    TensorOffsetQSACache,
)
from mtplx.models.qwen4_exp import QSACache
from mtplx.generation import SamplerConfig


# ---------------------------------------------------------------------------
# Task 2(a): Short-turn / 66K multi-turn geometry stabilization
# ---------------------------------------------------------------------------


def test_qsa_adoptable_capacity_rejects_unbucketed_256_row_buffer() -> None:
    """Bucketed rows-gather adoption must reject arbitrary 256-row multiples."""
    # Unbucketed 74,240 (73,728 + 512) must normalize to 73,728 instead of
    # spawning a fresh ReplaySite geometry per turn.
    assert (
        TensorOffsetQSACache.adoptable_capacity(
            74240, 73728, ratio=4, kv_step=256, rows_gather=True, bucket=8192
        )
        is None
    )
    # Exact bucket and one-bucket-larger aligned buffers remain zero-copy adopted.
    assert (
        TensorOffsetQSACache.adoptable_capacity(
            73728, 73728, ratio=4, kv_step=256, rows_gather=True, bucket=8192
        )
        == 73728
    )
    assert (
        TensorOffsetQSACache.adoptable_capacity(
            81920, 73728, ratio=4, kv_step=256, rows_gather=True, bucket=8192
        )
        == 81920
    )


def test_qsa_dense_window_widths_stabilize_m8_capacity_and_preserve_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block-draft dense widths (4, 6, 8) share bucketed capacity on <16K prompts."""
    import mtplx.models.qwen4_exp as qwen4_exp

    monkeypatch.setattr(qwen4_exp, "_qsa_gather_enabled", lambda: True)
    monkeypatch.setattr(qwen4_exp, "_qsa_gather_min_context", lambda: 16384)
    monkeypatch.setattr(qwen4_exp, "_qsa_score_tile_rows", lambda: 0)

    def _make_qsa(offset: int) -> QSACache:
        c = QSACache(compress_ratio=4)
        c.kv.keys = mx.zeros((1, 2, offset, 16), dtype=mx.bfloat16)
        c.kv.values = mx.zeros((1, 2, offset, 16), dtype=mx.bfloat16)
        c.kv.offset = offset
        c.raw_keys = mx.zeros((1, offset, 16), dtype=mx.bfloat16)
        c.pooled = mx.zeros((1, offset // 4, 16), dtype=mx.bfloat16)
        c.pooled_len = offset // 4
        return c

    plan_bd = FixedM4CapacityPlan(
        reserve_tokens=256,
        bucket=8192,
        indexer_budget=2048,
        dense_bucket=1024,
        dense_window_widths=(4, 6, 8),
    )
    bank_a = TensorOffsetQSACache.from_qsa_cache(_make_qsa(2200), reserve_tokens=256, capacity_plan=plan_bd)
    bank_b = TensorOffsetQSACache.from_qsa_cache(_make_qsa(2400), reserve_tokens=256, capacity_plan=plan_bd)
    assert not bank_a.fixed_rows_gather
    assert bank_a.capacity == bank_b.capacity == 3072
    assert bank_a.attention_capacity(4) == bank_a.capacity
    assert bank_a.attention_capacity(6) == bank_a.capacity
    assert bank_a.attention_capacity(8) == bank_a.capacity
    assert bank_b.attention_capacity(8) == bank_a.attention_capacity(8)
    # Non-window forwards (S=1 and wide copy blocks) stay on exact dense_capacity.
    assert bank_a.attention_capacity(1) == bank_a.dense_capacity
    assert bank_a.attention_capacity(12) == bank_a.dense_capacity

    # Shadow twin preserves dense_window_widths.
    shadow = serve_loop_mod._make_shadow_cache([bank_a], [(0, "qsa", 5)])
    assert shadow[0].dense_window_widths == (4, 6, 8)
    assert shadow[0].attention_capacity(8) == bank_a.capacity

    # Legacy plan defaults to (4,) only so existing fixed-M4 semantics hold.
    plan_legacy = FixedM4CapacityPlan(
        reserve_tokens=256,
        bucket=8192,
        indexer_budget=2048,
        dense_bucket=1024,
    )
    bank_legacy = TensorOffsetQSACache.from_qsa_cache(
        _make_qsa(2200), reserve_tokens=256, capacity_plan=plan_legacy
    )
    assert bank_legacy.attention_capacity(4) == bank_legacy.capacity
    assert bank_legacy.attention_capacity(8) == bank_legacy.dense_capacity


def test_block_draft_qsa_and_dense_bucketing_coarsen_above_32k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify >32K QSA bucket coarsening, env override, and dense KV step ladder."""
    monkeypatch.delenv("MTPLX_QWEN4_FIXED_M4_CAPACITY_BUCKET", raising=False)

    fake_args = SimpleNamespace(indexer_compress_ratio=4, indexer_budget=2048, head_dim=256)
    fake_rt = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(args=fake_args)))
    adapter = SimpleNamespace(block_size=8, is_widened=True, smode_session=None, rt=fake_rt)

    _, plan_66k = serve_loop_mod.BlockDraftTargetAdapter._build_qsa_capacity_plan(adapter, 66000, 2048)
    assert plan_66k is not None
    assert plan_66k.bucket == 16384
    assert plan_66k.dense_window_widths == (4, 6, 8)

    _, plan_20k = serve_loop_mod.BlockDraftTargetAdapter._build_qsa_capacity_plan(adapter, 20000, 2048)
    assert plan_20k is not None
    assert plan_20k.bucket == 8192
    assert plan_20k.dense_window_widths == (4, 6, 8)

    # Explicit env override still wins even above 32K.
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_CAPACITY_BUCKET", "4096")
    _, plan_override = serve_loop_mod.BlockDraftTargetAdapter._build_qsa_capacity_plan(adapter, 66000, 2048)
    assert plan_override is not None
    assert plan_override.bucket == 4096

    assert serve_loop_mod._resolve_dense_capacity_step(2048) == 2048
    assert serve_loop_mod._resolve_dense_capacity_step(4096) == 2048
    assert serve_loop_mod._resolve_dense_capacity_step(12000) == 4096
    assert serve_loop_mod._resolve_dense_capacity_step(24000) == 8192
    assert serve_loop_mod._resolve_dense_capacity_step(66000) == 16384


def test_replay_site_custom_program_budget_and_ram_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ReplaySite honors caller budgets while preserving stock defaults and env overrides."""
    monkeypatch.delenv(PROGRAMS_ENV, raising=False)
    monkeypatch.delenv(PROGRAM_BYTES_ENV, raising=False)

    stock = ReplaySite("test.stock")
    assert stock._program_limit() == 192
    assert stock._program_budget() == 256 << 20

    large = ReplaySite("test.large", program_limit=144, program_bytes=384 << 20)
    assert large._program_limit() == 144
    assert large._program_budget() == 384 << 20

    monkeypatch.setenv(PROGRAMS_ENV, "32")
    monkeypatch.setenv(PROGRAM_BYTES_ENV, "128")
    assert large._program_limit() == 32
    assert large._program_budget() == 128 << 20

    import mtplx.system_memory as sys_mem

    monkeypatch.setattr(sys_mem, "read_system_memory", lambda: SimpleNamespace(total_bytes=16 << 30))
    assert serve_loop_mod._resolve_block_draft_site_budget() == (96, 256 << 20)
    monkeypatch.setattr(sys_mem, "read_system_memory", lambda: SimpleNamespace(total_bytes=36 << 30))
    assert serve_loop_mod._resolve_block_draft_site_budget() == (144, 384 << 20)
    monkeypatch.setattr(sys_mem, "read_system_memory", lambda: SimpleNamespace(total_bytes=64 << 30))
    assert serve_loop_mod._resolve_block_draft_site_budget() == (192, 512 << 20)


def test_normalize_fused_prev_taps_eliminates_transition_geometries() -> None:
    """4->8 pads trailing rows; 8->4 slices only when committed rows fit."""
    taps4 = mx.arange(4 * 8, dtype=mx.bfloat16).reshape(1, 4, 8)
    mx.eval(taps4)
    up = serve_loop_mod._normalize_fused_prev_taps(
        taps4, 8, last_committed_keep=3, tap_unpad_on=True
    )
    assert tuple(up.shape) == (1, 8, 8)
    assert mx.array_equal(up[:, :4, :], taps4).item()
    assert mx.all(up[:, 4:, :] == 0).item()

    taps8 = mx.arange(8 * 8, dtype=mx.bfloat16).reshape(1, 8, 8)
    mx.eval(taps8)
    # 8->4 step-down when keep <= 4 produces an exact 4-row copy.
    down = serve_loop_mod._normalize_fused_prev_taps(
        taps8, 4, last_committed_keep=3, tap_unpad_on=True
    )
    assert tuple(down.shape) == (1, 4, 8)
    assert mx.array_equal(down, taps8[:, :4, :]).item()

    # 8->4 tail step when keep > 4 preserves all committed rows (never truncates).
    kept = serve_loop_mod._normalize_fused_prev_taps(
        taps8, 4, last_committed_keep=6, tap_unpad_on=True
    )
    assert kept is taps8

    # tap_unpad_on=False is a no-op.
    unchanged = serve_loop_mod._normalize_fused_prev_taps(
        taps4, 8, last_committed_keep=3, tap_unpad_on=False
    )
    assert unchanged is taps4


# ---------------------------------------------------------------------------
# Task 2(b): Benign cold-start lifecycle warning suppression (Law 2 strict)
# ---------------------------------------------------------------------------


def test_block_draft_cold_start_lifecycle_warning_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """Suppress noisy WARNING only when 100% of declines are proven benign cold-start lifecycle."""
    import mtplx.block_draft as bd_pkg

    bd_dir = tmp_path / "bd"
    bd_dir.mkdir()
    (bd_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: bd_dir)
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace())

    def _make_bd(
        *,
        native_propose: int,
        compiled_propose: int,
        eager_propose: int = 0,
        native_verify: int,
        compiled_verify: int,
        eager_verify: int = 0,
        extra: dict,
    ) -> bd_pkg.BlockDraftGenerationResult:
        return bd_pkg.BlockDraftGenerationResult(
            tokens=[1, 2, 3, 4],
            text="ok",
            prompt_tokens=64,
            generated_tokens=4,
            rounds=native_verify + compiled_verify + eager_verify,
            accepted_drafts=2,
            total_s=0.1,
            prefill_s=0.02,
            decode_s=0.08,
            propose_s=0.02,
            verify_s=0.05,
            commit_s=0.01,
            ttft_s=0.02,
            tokens_per_second=50.0,
            accepted_per_round=1.0,
            tokens_per_round=2.0,
            accepted_histogram={1: 2},
            propose_ms_per_round=2.0,
            verify_ms_per_round=5.0,
            commit_ms_per_round=0.5,
            finish_reason="length",
            block_size=8,
            head="pairwise",
            quant_bits=4,
            exactness_class="lossless",
            native_propose_rounds=native_propose,
            compiled_propose_rounds=compiled_propose,
            eager_propose_rounds=eager_propose,
            native_verify_rounds=native_verify,
            compiled_verify_rounds=compiled_verify,
            eager_verify_rounds=eager_verify,
            extra=extra,
        )

    rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    call_kwargs = dict(
        mode="mtp",
        max_tokens=16,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        speculation_mode="block-drafter",
        constraint=None,
        first_token_logprobs_top_k=None,
    )

    # 1) Cold-start warmup transitioning into steady-state native -> NO WARNING, counters preserved.
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd(
            native_propose=12,
            compiled_propose=4,
            native_verify=12,
            compiled_verify=4,
            extra={
                "propose_decline_reasons": {
                    "block_draft_propose_compiled": 3,
                    "block_draft_propose_request_start": 1,
                },
                "verify_decline_reasons": {
                    "block_draft_verify_compiled": 3,
                    "block_draft_verify_request_start": 1,
                },
                "propose_site_lifecycle": {"warming": 1, "recording": 1, "verifying": 1},
                "verify_site_lifecycle": {"warming": 1, "recording": 1, "verifying": 1},
            },
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out_warm = gen._maybe_generate_block_draft(rt, list(range(64)), **call_kwargs)
    assert out_warm is not None
    assert len(caplog.records) == 0
    assert out_warm.stats.decline_counters["block_draft_propose_compiled"] == 3
    assert out_warm.stats.decline_counters["block_draft_verify_compiled"] == 3
    assert out_warm.stats.decline_counters["block_draft_verify_request_start"] == 1

    # 2) Short cold-start reply (<=8 rounds, 100% lifecycle) -> NO WARNING.
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd(
            native_propose=0,
            compiled_propose=4,
            native_verify=0,
            compiled_verify=4,
            extra={
                "propose_decline_reasons": {"block_draft_propose_compiled": 4},
                "verify_decline_reasons": {"block_draft_verify_compiled": 4},
                "propose_site_lifecycle": {"key_new": 1, "warming": 1, "recording": 1, "verifying": 1},
                "verify_site_lifecycle": {"key_new": 1, "warming": 1, "recording": 1, "verifying": 1},
            },
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out_short = gen._maybe_generate_block_draft(rt, list(range(64)), **call_kwargs)
    assert out_short is not None
    assert len(caplog.records) == 0

    # 3) Long request (>8 rounds) stuck at 0 native -> MUST WARN even if lifecycle reasons.
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd(
            native_propose=0,
            compiled_propose=12,
            native_verify=0,
            compiled_verify=12,
            extra={
                "propose_decline_reasons": {"block_draft_propose_compiled": 12},
                "verify_decline_reasons": {"block_draft_verify_compiled": 12},
                "propose_site_lifecycle": {"warming": 12},
                "verify_site_lifecycle": {"warming": 12},
            },
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        gen._maybe_generate_block_draft(rt, list(range(64)), **call_kwargs)
    assert len(caplog.records) == 1

    # 4) Genuine fallback (state_shared) mixed with lifecycle -> MUST WARN!
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd(
            native_propose=10,
            compiled_propose=3,
            native_verify=10,
            compiled_verify=3,
            extra={
                "propose_decline_reasons": {
                    "block_draft_propose_compiled": 2,
                    "block_draft_propose_state_shared": 1,
                },
                "verify_decline_reasons": {
                    "block_draft_verify_compiled": 2,
                    "block_draft_verify_state_shared": 1,
                },
                "propose_site_lifecycle": {"warming": 1, "recording": 1},
                "verify_site_lifecycle": {"warming": 1, "recording": 1},
            },
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        gen._maybe_generate_block_draft(rt, list(range(64)), **call_kwargs)
    assert len(caplog.records) == 1
    assert "state_shared" in caplog.records[0].getMessage()

    # 5) 1 native round + 99 recording rounds MUST NOT silence the Law 2 WARNING!
    assert (
        gen._is_benign_block_draft_cold_start_only(
            {"block_draft_verify_compiled": 99},
            propose_lifecycle={},
            verify_lifecycle={"recording": 99},
            native_rounds=1,
            total_rounds=100,
        )
        is False
    )
    # Split across keys in one stage exceeding the warmup cap (>8) MUST also return False.
    assert (
        gen._is_benign_block_draft_cold_start_only(
            {
                "block_draft_verify_compiled": 6,
                "block_draft_verify_request_start": 4,
            },
            propose_lifecycle={},
            verify_lifecycle={"recording": 6},
            native_rounds=10,
            total_rounds=20,
        )
        is False
    )
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd(
            native_propose=99,
            compiled_propose=1,
            native_verify=1,
            compiled_verify=99,
            extra={
                "propose_decline_reasons": {"block_draft_propose_compiled": 1},
                "verify_decline_reasons": {"block_draft_verify_compiled": 99},
                "propose_site_lifecycle": {"recording": 1},
                "verify_site_lifecycle": {"recording": 99},
            },
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        gen._maybe_generate_block_draft(rt, list(range(64)), **call_kwargs)
    assert len(caplog.records) == 1
    assert "block_draft_verify_compiled=99" in caplog.records[0].getMessage()


# ---------------------------------------------------------------------------
# Task 3: M1/M2 non-BF16 FP16 DFlash2 with overflow-free FP32 residual stream
# ---------------------------------------------------------------------------


def test_resolve_block_drafter_target_dtype_by_chip_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1/M2 (Apple7/Apple8) FP16 packs auto-use native FP16 drafter; M3-M5 stay BF16."""
    import mtplx.nax_detect as nax_detect

    monkeypatch.delenv(serve_loop_mod._DRAFTER_FP16_ENV, raising=False)

    # M1 Max (g13c/g13s) and M2 Max (g14s): no hardware BF16 -> float16 on FP16 packs.
    for arch in ("applegpu_g13s", "applegpu_g13c", "applegpu_g14s"):
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda a=arch: a)
        assert serve_loop_mod._resolve_block_drafter_target_dtype(mx.float16) == mx.float16
        assert serve_loop_mod._resolve_block_drafter_target_dtype(mx.bfloat16) is None
        assert serve_loop_mod._resolve_block_drafter_target_dtype(None) is None

    # M3-M5 (g15/g16/g17): hardware BF16 present -> keep checkpoint BF16 by default.
    for arch in ("applegpu_g15s", "applegpu_g16s", "applegpu_g17s"):
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda a=arch: a)
        assert serve_loop_mod._resolve_block_drafter_target_dtype(mx.float16) is None

    # Explicit env overrides always take precedence.
    monkeypatch.setenv(serve_loop_mod._DRAFTER_FP16_ENV, "1")
    assert serve_loop_mod._resolve_block_drafter_target_dtype(mx.float16) == mx.float16
    assert serve_loop_mod._resolve_block_drafter_target_dtype(mx.bfloat16) == mx.float16

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g13s")
    monkeypatch.setenv(serve_loop_mod._DRAFTER_FP16_ENV, "0")
    assert serve_loop_mod._resolve_block_drafter_target_dtype(mx.float16) is None


@pytest.mark.parametrize("head_kind", [ProposalHead.PAIRWISE, ProposalHead.CODE_BRIDGE])
def test_fp16_drafter_large_residual_and_gated_conv_no_overflow(
    head_kind: ProposalHead, tmp_path
) -> None:
    """Real Qwen4 DFlash2 post-conv residuals reach ~172,000 (>65,504 FP16 max).

    Verify that keeping the residual stream and post-sublayer gated_conv(side=1)
    in float32 while running all linear/attention ops in native float16 yields
    zero NaN/Inf and matches BF16 reference on both eager and FastBlockDrafterRuntime.
    """
    mx.random.seed(42)
    vocab = 64
    hidden = 64
    spec = BlockDrafterSpec(
        hidden_size=hidden,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=4,
        mask_token_id=0,
        tap_layers=(0, 2),
        target_layers=4,
        layers=(
            LayerAttention(causal=False, window=16),
            LayerAttention(causal=True, window=16),
        ),
        head=head_kind,
        candidates=4,
        selector_rank=8 if head_kind is ProposalHead.PAIRWISE else 0,
        conv_kernel=2 if head_kind is ProposalHead.PAIRWISE else 0,
        conv_group=16 if head_kind is ProposalHead.PAIRWISE else 0,
        bridge=(
            CodeBridgeSpec(code_size=8, rank=4, eps=1e-6)
            if head_kind is ProposalHead.CODE_BRIDGE
            else None
        ),
    )

    drafter = BlockDrafter(spec)
    # Cast all params to BF16 and inject a realistic >100,000 residual / conv scale
    # (real Qwen4 DFlash2 reaches ~128,000 at conv(side=1) and ~172,000 in residual).
    drafter.apply(lambda p: p.astype(mx.bfloat16) if mx.issubdtype(p.dtype, mx.floating) else p)
    for layer in drafter.layers:
        if hasattr(layer, "attention_conv"):
            base_a = mx.zeros_like(layer.attention_conv.base)
            base_a = base_a.at[0, 0].add(mx.array(1.0, dtype=mx.bfloat16))
            base_a = base_a.at[1, 0].add(mx.array(25000.0, dtype=mx.bfloat16))
            layer.attention_conv.base = base_a
            base_m = mx.zeros_like(layer.mlp_conv.base)
            base_m = base_m.at[0, 0].add(mx.array(1.0, dtype=mx.bfloat16))
            base_m = base_m.at[1, 0].add(mx.array(25000.0, dtype=mx.bfloat16))
            layer.mlp_conv.base = base_m
        else:
            # Force >100,000 residual growth through o_proj / down_proj output scale.
            layer.mlp.down_proj.weight = (
                layer.mlp.down_proj.weight.astype(mx.float32) * 4000.0
            ).astype(mx.bfloat16)
    mx.eval(drafter.parameters())

    ckpt = tmp_path / f"stress_{head_kind.value}"
    save_block_drafter(drafter, ckpt)

    dr_bf16 = load_block_drafter(ckpt, quant_bits=0, target_dtype=mx.bfloat16)
    dr_fp16 = load_block_drafter(ckpt, quant_bits=0, target_dtype=mx.float16)

    import mlx.nn as nn

    embed = nn.Embedding(vocab, hidden)
    embed.weight = (mx.random.normal((vocab, hidden)) * 0.5).astype(mx.float16)
    lm_head = nn.Linear(hidden, vocab, bias=False)
    lm_head.weight = (mx.random.normal((vocab, hidden)) * 0.25).astype(mx.float16)
    mx.eval(embed.weight, lm_head.weight)
    fake_text_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embed),
        lm_head=lm_head,
        args=SimpleNamespace(tie_word_embeddings=False),
    )
    target = TargetHead(fake_text_model)

    taps = mx.random.normal((6, len(spec.tap_layers) * hidden)).astype(mx.float16) * 0.5
    mx.eval(taps)

    # 1) Eager BlockDrafter.propose parity & zero overflow.
    ring_bf = dr_bf16.new_ring()
    dr_bf16.observe(ring_bf, taps, position=0)
    prop_bf = dr_bf16.propose(ring_bf, anchor=5, target=target)

    ring_fp = dr_fp16.new_ring()
    dr_fp16.observe(ring_fp, taps, position=0)
    prop_fp = dr_fp16.propose(ring_fp, anchor=5, target=target)

    assert np.all(np.isfinite(prop_fp.transitions))
    assert np.all(np.isfinite(prop_bf.transitions))
    # Compare full proposal logits / transitions close to BF16 reference.
    max_diff = float(np.max(np.abs(prop_fp.transitions - prop_bf.transitions)))
    assert max_diff < 1.0, f"FP16 eager transition drift too large: {max_diff}"

    # 2) FastBlockDrafterRuntime (native Metal kernels when on GPU, compiled path always).
    rt_bf = FastBlockDrafterRuntime(dr_bf16, target)
    rt_fp = FastBlockDrafterRuntime(dr_fp16, target)
    sring_bf = rt_bf.new_ring()
    sring_fp = rt_fp.new_ring()
    assert sring_fp.dtype == mx.float16
    rt_bf.observe(sring_bf, taps, position=0)
    rt_fp.observe(sring_fp, taps, position=0)
    fprop_bf = rt_bf.propose(sring_bf, anchor=5)
    fprop_fp = rt_fp.propose(sring_fp, anchor=5)
    assert np.all(np.isfinite(fprop_fp.transitions))
    assert np.all(np.isfinite(fprop_bf.transitions))
    f_diff = float(np.max(np.abs(fprop_fp.transitions - fprop_bf.transitions)))
    assert f_diff < 1.0, f"FP16 FastBlockDrafterRuntime drift too large: {f_diff}"


def test_gated_conv_causal_f32_out_no_fp16_overflow() -> None:
    """Metal gated_conv_causal(out_dtype=mx.float32) preserves >65,504 outputs."""
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        pytest.skip("Metal GPU required for gated_conv_causal kernel test")
    x = mx.full((1, 4, 64), 20.0, dtype=mx.float16)
    base = mx.zeros((2, 2, 64), dtype=mx.float16)
    base = base.at[1, 0].add(mx.array(4000.0, dtype=mx.float16))
    kernels = mx.zeros((4, 2, 2, 4), dtype=mx.float16)
    residual = mx.full((1, 4, 64), 90000.0, dtype=mx.float32)
    out = gated_conv_causal(
        x,
        base,
        kernels,
        side=1,
        kernel_size=2,
        group_size=16,
        residual=residual,
        out_dtype=mx.float32,
    )
    mx.eval(out)
    assert out.dtype == mx.float32
    vals = np.asarray(out)
    assert np.all(np.isfinite(vals))
    np.testing.assert_allclose(vals, 170000.0, rtol=1e-4)


def test_portable_gated_conv_f32_out_widens_fp16_before_multiply_on_cpu() -> None:
    """Reference _GatedConv.convolve(..., out_dtype=float32) must not overflow FP16 before add."""
    from mtplx.block_draft.model import _GatedConv

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        conv = _GatedConv(width=16, kernel=2, group=4)
        base = mx.zeros((2, 2, 16), dtype=mx.float16)
        base = base.at[1, 0].add(mx.array(32.0, dtype=mx.float16))
        conv.base = base
        x = mx.full((1, 4, 16), 4096.0, dtype=mx.float16)
        kernels = mx.zeros((4, 2, 2, 4), dtype=mx.float16)

        out = conv.convolve(x, kernels, side=1, out_dtype=mx.float32)
        mx.eval(out)
        assert out.dtype == mx.float32
        vals = np.asarray(out)
        assert np.all(np.isfinite(vals))
        np.testing.assert_allclose(vals, 131072.0, rtol=0.0, atol=0.0)
    finally:
        mx.set_default_device(prev_device)
