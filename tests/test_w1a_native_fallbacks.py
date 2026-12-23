"""CPU-only unit tests for Wave 1A P0 native fallback, gating, bucketing, and telemetry fixes.

Strictly CPU-only: zero full model loads, zero GPU Metal kernel dispatches,
zero live thermalforge invocations.
"""

from __future__ import annotations

from collections import OrderedDict
import inspect
import logging
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation as gen
from mtplx import graphbank as gb
from mtplx import qwen4_draft_program as q4_draft
from mtplx import qwen4_mtp_advance as q4_adv
from mtplx.adaptive import AdaptiveDepthPolicy, ExpectedValueDepthPolicy
from mtplx.backends import family_settings as fs
from mtplx.block_draft import serve_loop as bd_serve
from mtplx.engine.site import ReplaySite
from mtplx.sampling import SamplerConfig


# ---------------------------------------------------------------------------
# 1. Native qwen4.draft unblocking under expected_value & streak
# ---------------------------------------------------------------------------


def test_adaptive_policy_wants_draft_metrics_defaults_false_for_streak() -> None:
    streak = AdaptiveDepthPolicy(max_depth=3, min_depth=1, start_depth=2)
    assert streak.wants_draft_metrics is False
    ev = ExpectedValueDepthPolicy(max_depth=3, base_depth=2)
    assert ev.wants_draft_metrics is True

    # Confirm generation.py no longer defaults getattr(..., "wants_draft_metrics", True).
    src = inspect.getsource(gen.generate_mtpk)
    assert 'getattr(adaptive_policy, "wants_draft_metrics", True)' not in src
    assert 'getattr(adaptive_policy, "wants_draft_metrics", False)' in src

    # Default policy for qwen4_moe / qwen4 stays "none".
    assert fs.QWEN4_FAST_LANE_POLICIES["qwen4_moe"]["adaptive_depth_policy"] == "none"
    assert fs.QWEN4_FAST_LANE_POLICIES["qwen4"]["adaptive_depth_policy"] == "none"


def test_chain_draft_metrics_from_support_handles_sorted_unsorted_and_edges() -> None:
    # Sorted descending top-K readback
    vals_sorted = np.array([10.0, 7.5, 4.0, 1.0], dtype=np.float32)
    probs_sorted = np.array([0.85, 0.10, 0.04, 0.01], dtype=np.float64)
    m_sorted = gen._chain_draft_metrics_from_support(vals_sorted, probs_sorted)
    assert m_sorted["top2_margin"] == pytest.approx(2.5, abs=1e-6)
    assert m_sorted["top1_prob_topk"] == pytest.approx(0.85, abs=1e-6)

    # Unsorted (argpartition-style) permutation yields identical metrics
    perm = np.array([2, 0, 3, 1])
    m_unsorted = gen._chain_draft_metrics_from_support(vals_sorted[perm], probs_sorted[perm])
    assert m_unsorted["top2_margin"] == pytest.approx(2.5, abs=1e-6)
    assert m_unsorted["top1_prob_topk"] == pytest.approx(0.85, abs=1e-6)

    # Edge cases: empty & single element & unnormalized probs
    assert gen._chain_draft_metrics_from_support(np.array([]), np.array([])) == {
        "top2_margin": 0.0,
        "top1_prob_topk": 1.0,
    }
    single = gen._chain_draft_metrics_from_support(np.array([3.0]), np.array([0.7]))
    assert single["top2_margin"] == 0.0
    assert single["top1_prob_topk"] == pytest.approx(0.7, abs=1e-6)
    unnorm = gen._chain_draft_metrics_from_support(
        np.array([5.0, 3.0]), np.array([1.5, 0.5])
    )
    assert unnorm["top2_margin"] == pytest.approx(2.0, abs=1e-6)
    assert unnorm["top1_prob_topk"] == pytest.approx(0.75, abs=1e-6)


def test_expected_value_policy_reacts_to_chained_support_metrics() -> None:
    policy = ExpectedValueDepthPolicy(
        max_depth=3,
        base_depth=2,
        warmup_full_depth_cycles=0,
        exploration_interval=0,
        accept_priors=(0.90, 0.80, 0.35),
        draft_cost_s=0.002,
        extra_verify_cost_s=0.003,
        baseline_tok_s=50.0,
        safety_margin=0.0,
        min_extra_accept_probability=0.0,
        confidence_weight=0.5,
    )
    policy._attempt_counts = [10, 10, 10]
    policy._cycles_observed = 10

    low_metrics = gen._chain_draft_metrics_from_support(
        np.array([2.0, 1.95, 1.90, 1.85], dtype=np.float32),
        np.array([0.27, 0.25, 0.24, 0.24], dtype=np.float64),
    )
    dec_low = policy.should_continue_after_draft(
        drafted_depth=2, max_depth=3, draft_metrics=low_metrics
    )
    assert dec_low["continue"] is False
    assert dec_low["reason"] == "ev_fail"

    high_metrics = gen._chain_draft_metrics_from_support(
        np.array([12.0, 2.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.99, 0.005, 0.003, 0.002], dtype=np.float64),
    )
    dec_high = policy.should_continue_after_draft(
        drafted_depth=2, max_depth=3, draft_metrics=high_metrics
    )
    assert dec_high["continue"] is True
    assert dec_high["reason"] == "ev_pass"


def test_expected_value_policy_admitted_in_sampled_chain_source_contract() -> None:
    src = inspect.getsource(gen.generate_mtpk)
    assert "_policy_metrics_from_chain = (" in src
    assert 'isinstance(adaptive_policy, ExpectedValueDepthPolicy)' in src
    assert '("policy_metrics", bool(wants_policy_metrics) and not _policy_metrics_from_chain)' in src
    assert "and not _policy_metrics_from_chain," in src


# ---------------------------------------------------------------------------
# 2. Strict block-drafter gating (--s-mode OR explicit --speculation block-drafter)
# ---------------------------------------------------------------------------


def test_resolve_speculation_mode_precedence_and_validation(monkeypatch) -> None:
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    rt = SimpleNamespace()
    assert gen._resolve_speculation_mode(rt) == "auto"

    monkeypatch.setenv("MTPLX_SPECULATION_MODE", "block_drafter")
    assert gen._resolve_speculation_mode(rt) == "block-drafter"

    rt.speculation_mode = "mtp"
    assert gen._resolve_speculation_mode(rt) == "mtp"
    assert gen._resolve_speculation_mode(rt, "off") == "off"
    assert gen._resolve_speculation_mode(rt, "none") == "off"
    assert gen._resolve_speculation_mode(rt, "block") == "block-drafter"

    with pytest.raises(ValueError, match="speculation_mode"):
        gen._resolve_speculation_mode(rt, "bogus")


def _fake_bd_result(*, native_propose: int = 4, eager_propose: int = 0, native_verify: int = 4, eager_verify: int = 0):
    return SimpleNamespace(
        tokens=[11, 12],
        text="ok",
        finish_reason="stop",
        prompt_tokens=16,
        generated_tokens=2,
        prefill_s=0.01,
        decode_s=0.02,
        total_s=0.03,
        rounds=native_verify + eager_verify,
        accepted_drafts=1,
        propose_s=0.005,
        verify_s=0.01,
        commit_s=0.001,
        block_size=8,
        head="pairwise",
        quant_bits=4,
        tokens_per_round=2.0,
        accepted_per_round=1.0,
        propose_ms_per_round=1.0,
        verify_ms_per_round=2.0,
        commit_ms_per_round=0.1,
        native_propose_rounds=native_propose,
        compiled_propose_rounds=0,
        eager_propose_rounds=eager_propose,
        native_verify_rounds=native_verify,
        compiled_verify_rounds=0,
        eager_verify_rounds=eager_verify,
        extra={"fused_round_native_rounds": native_verify, "verify_width_counts": {"8": native_verify}},
        exactness_class="smode_std",
        vision_active=False,
        rope_delta=None,
        ttft_s=0.01,
        smode_receipt={"mode": "smode_std"},
    )


def test_maybe_generate_block_draft_strictly_gated_on_smode_or_explicit_opt_in(
    monkeypatch, tmp_path: Path
) -> None:
    import mtplx.block_draft as bd_pkg

    # Place a real <model>/block_drafter/config.json AND stray MTPLX_BLOCK_DRAFTER env.
    model_dir = tmp_path / "model"
    bd_dir = model_dir / "block_drafter"
    bd_dir.mkdir(parents=True)
    (bd_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER", str(bd_dir))
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)

    calls: list[str] = []
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: (calls.append("resolve"), bd_dir)[1])
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace())
    monkeypatch.setattr(bd_pkg, "generate_block_draft", lambda *_a, **_kw: _fake_bd_result())

    rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(model_dir),
        diagnostic_counters={},
    )
    common = dict(
        mode="mtp",
        max_tokens=4,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        constraint=None,
        first_token_logprobs_top_k=None,
    )

    # Default lossless (auto + smode_session=None): MUST NOT hijack!
    assert gen._maybe_generate_block_draft(rt, [1, 2, 3, 4], smode_session=None, **common) is None
    assert calls == []

    # Explicit --speculation mtp even under S-Mode: MUST skip block drafter!
    assert (
        gen._maybe_generate_block_draft(
            rt, [1, 2, 3, 4], smode_session=object(), speculation_mode="mtp", **common
        )
        is None
    )
    assert calls == []

    # Explicit --speculation off even under S-Mode: MUST skip block drafter!
    assert (
        gen._maybe_generate_block_draft(
            rt, [1, 2, 3, 4], smode_session=object(), speculation_mode="off", **common
        )
        is None
    )
    assert calls == []

    # S-Mode with auto: engages cleanly!
    out_smode = gen._maybe_generate_block_draft(
        rt, [1, 2, 3, 4], smode_session=object(), **common
    )
    assert out_smode is not None
    assert calls

    # Lossless with explicit --speculation block-drafter (env var): engages cleanly!
    calls.clear()
    monkeypatch.setenv("MTPLX_SPECULATION_MODE", "block-drafter")
    out_env = gen._maybe_generate_block_draft(
        rt, [1, 2, 3, 4], smode_session=None, **common
    )
    assert out_env is not None
    assert calls

    # Lossless with explicit runtime attribute: engages cleanly!
    calls.clear()
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    rt.speculation_mode = "block-drafter"
    out_attr = gen._maybe_generate_block_draft(
        rt, [1, 2, 3, 4], smode_session=None, **common
    )
    assert out_attr is not None
    assert calls


def test_generate_mtpk_delegates_to_generate_ar_when_speculation_off(monkeypatch) -> None:
    sentinel = object()
    captured: list[dict] = []

    def _fake_ar(rt, prompt_ids, **kwargs):
        captured.append({"prompt_ids": list(prompt_ids), **kwargs})
        return sentinel

    monkeypatch.setattr(gen, "generate_ar", _fake_ar)
    monkeypatch.setenv("MTPLX_SPECULATION_MODE", "off")
    rt = SimpleNamespace(mtp_enabled=True, backend_id="qwen4_moe")
    res = gen.generate_mtpk(
        rt,
        [1, 2, 3],
        max_tokens=8,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        speculative_depth=3,
    )
    assert res is sentinel
    assert len(captured) == 1
    assert captured[0]["speculation_mode"] == "off"
    assert captured[0]["max_tokens"] == 8


# ---------------------------------------------------------------------------
# 3. HC-Q8 removed from default lossless stamp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ("qwen4_exp", "qwen4_moe", "qwen4"))
def test_hc_verify_q8_not_stamped_by_default_only_when_explicit(
    monkeypatch, family: str
) -> None:
    monkeypatch.delenv("MTPLX_ATTENTION_QUANT", raising=False)
    for caps in ((), (fs.TENSOR_UNIT_GPU,)):
        assert "MTPLX_QWEN4_HC_VERIFY_Q8" not in fs.fast_lane_env_stamp(family, capabilities=caps)
        assert "MTPLX_QWEN4_HC_VERIFY_Q8" not in fs.fast_lane_env_stamp(
            family, capabilities=caps, attention_quant="exact"
        )
        assert (
            fs.fast_lane_env_stamp(family, capabilities=caps, attention_quant="hc-q8")[
                "MTPLX_QWEN4_HC_VERIFY_Q8"
            ]
            == "1"
        )
    monkeypatch.setenv("MTPLX_ATTENTION_QUANT", "hc_q8")
    assert fs.fast_lane_env_stamp(family)["MTPLX_QWEN4_HC_VERIFY_Q8"] == "1"
    # Docstring must not repeat unverified 0.0488 claim.
    assert "0.0488" not in (fs.fast_lane_env_stamp.__doc__ or "")


# ---------------------------------------------------------------------------
# 4. capacity_not_bucketed permanent latch fix + dense <= 8 + kv_gather refresh
# ---------------------------------------------------------------------------


class _FakeQsaEntry:
    def __init__(
        self,
        *,
        offset: int = 41,
        capacity: int = 4096,
        dense_capacity: int = 4096,
        capacity_bucket: int = 8192,
        dense_bucket: int = 1024,
        indexer_budget: int = 2048,
        rows_gather_min_context: int = 2048,
        fixed_rows_gather: bool = False,
        rows_gather_enabled: bool = True,
    ) -> None:
        from mtplx.models.qwen4_exp import _qsa_stock_rows_gather_kv

        self._offset = offset
        self.capacity = capacity
        self.dense_capacity = dense_capacity
        self.capacity_bucket = capacity_bucket
        self.dense_bucket = dense_bucket
        self.indexer_budget = indexer_budget
        self.rows_gather_min_context = rows_gather_min_context
        self.fixed_rows_gather = fixed_rows_gather
        self.rows_gather_enabled = rows_gather_enabled
        self.rows_gather_kv_m4 = _qsa_stock_rows_gather_kv
        self.fused_sentinel = object()

    def size(self) -> int:
        return self._offset

    def growth_rows(self, needed: int, *, bucket: int | None = None) -> int:
        eff_bucket = self.capacity_bucket if bucket is None else int(bucket)
        if eff_bucket > 0:
            return ((needed + eff_bucket - 1) // eff_bucket) * eff_bucket
        return needed

    def growth_bytes(self, _rows: int) -> tuple[int, int]:
        return (0, 0)

    def ensure_capacity(self, needed: int) -> bool:
        if needed <= self.capacity:
            self.dense_capacity = max(self.dense_capacity, needed)
            return False
        self.capacity = self.growth_rows(needed)
        self.dense_capacity = max(self.dense_capacity, needed)
        if self.fixed_rows_gather and self.capacity >= 16_384:
            self.rows_gather_kv_m4 = self.fused_sentinel
        return True

    def activate_rows_gather(self, logical_end: int) -> bool:
        if (
            self.fixed_rows_gather
            or not self.rows_gather_enabled
            or int(logical_end) < self.rows_gather_min_context
        ):
            return False
        self.fixed_rows_gather = True
        return True


def _stub_bank_for_reserve(entry: _FakeQsaEntry, *, planned_bucket: int = 8192) -> gb.CompiledVerifyBank:
    bank = gb.CompiledVerifyBank.__new__(gb.CompiledVerifyBank)
    bank.capacity_plan = SimpleNamespace(bucket=entry.capacity_bucket, admit_growth=None)
    bank.fixed_m4_capacity_bucket = entry.capacity_bucket
    bank._held_state_refs = []
    bank._shadow = None
    bank._shadow_signature = None
    bank._program_hosts = {}
    bank.stats = {
        "fixed_m4_capacity_transitions": 0,
        "fixed_m4_route_transitions": 0,
    }
    bank.flush_deferred_gdn = lambda _cache: None
    bank._clear_shadow_leaf_refs = lambda: None
    bank._ensure_shadow = lambda _cache: None
    bank._verify_key = lambda *a, **kw: ("k",)
    bank._verify_program = lambda *a, **kw: (lambda *x: x)
    bank._fixed_m4_dispatch = {
        "base_offset": 0,
        "dense_capacity": entry.dense_capacity,
        "capacity": entry.capacity,
        "capacity_bucket": entry.capacity_bucket,
        "planned_capacity_bucket": planned_bucket,
        "growth_tokens": 512,
        "capacity_limit": None,
        "hidden_variant": "post_norm",
        "read_plan": None,
        "deferred_gdn": False,
        "qsa_entries": (entry,),
        "route_transition_at": (
            entry.rows_gather_min_context
            if (entry.rows_gather_enabled and not entry.fixed_rows_gather)
            else None
        ),
        "kv_gather": "stock",
        "fn": None,
        "host": None,
    }
    return bank


def test_reserve_fixed_m4_window_crossing_2048_never_latches_bucket_zero() -> None:
    entry = _FakeQsaEntry(
        offset=2044,
        capacity=4096,
        dense_capacity=4096,
        capacity_bucket=8192,
        indexer_budget=2048,
        rows_gather_min_context=2048,
    )
    bank = _stub_bank_for_reserve(entry, planned_bucket=8192)

    # At logical_start=2045..2047, required_end >= 2048 MUST NOT trigger early gather or zero bucket!
    for pos in (2044, 2045, 2046, 2047):
        bank.reserve_fixed_m4_window([], committed_count=pos, window_tokens=4)
        assert entry.fixed_rows_gather is False
        assert entry.capacity_bucket == 8192
        assert bank._fixed_m4_dispatch["capacity_bucket"] == 8192

    # At logical_start=2048, route transitions cleanly AND bucket stays 8192!
    bank.reserve_fixed_m4_window([], committed_count=2048, window_tokens=4)
    assert entry.fixed_rows_gather is True
    assert entry.capacity_bucket == 8192
    assert bank._fixed_m4_dispatch["capacity_bucket"] == 8192
    assert bank._fixed_m4_dispatch["route_transition_at"] is None
    assert bank.stats["fixed_m4_route_transitions"] == 1


def test_early_gather_restores_planned_bucket_past_indexer_budget_unless_mem_refused() -> None:
    # Early gather (1024 < 2048): temporarily zeros bucket, then restores 8192 at 2048.
    entry = _FakeQsaEntry(
        offset=1024,
        capacity=4096,
        dense_capacity=4096,
        capacity_bucket=8192,
        indexer_budget=2048,
        rows_gather_min_context=1024,
    )
    bank = _stub_bank_for_reserve(entry, planned_bucket=8192)
    bank.reserve_fixed_m4_window([], committed_count=1024, window_tokens=4)
    assert entry.fixed_rows_gather is True
    assert entry.capacity_bucket == 0
    assert bank._fixed_m4_dispatch["capacity_bucket"] == 0

    bank.reserve_fixed_m4_window([], committed_count=2048, window_tokens=4)
    assert entry.capacity_bucket == 8192
    assert bank._fixed_m4_dispatch["capacity_bucket"] == 8192
    assert bank.capacity_plan.bucket == 8192

    # Memory refusal cleared planned_capacity_bucket -> stays 0 forever.
    entry2 = _FakeQsaEntry(
        offset=2048,
        capacity=4096,
        dense_capacity=4096,
        capacity_bucket=0,
        fixed_rows_gather=True,
    )
    bank2 = _stub_bank_for_reserve(entry2, planned_bucket=0)
    bank2.reserve_fixed_m4_window([], committed_count=3000, window_tokens=4)
    assert entry2.capacity_bucket == 0
    assert bank2._fixed_m4_dispatch["capacity_bucket"] == 0


def test_kv_gather_receipt_refreshes_on_capacity_growth_past_16k() -> None:
    entry = _FakeQsaEntry(
        offset=16380,
        capacity=16384 - 8192,
        dense_capacity=16384 - 8192,
        capacity_bucket=8192,
        fixed_rows_gather=True,
    )
    bank = _stub_bank_for_reserve(entry, planned_bucket=8192)
    assert bank._fixed_m4_dispatch["kv_gather"] == "stock"
    bank.reserve_fixed_m4_window([], committed_count=16380, window_tokens=8)
    assert entry.capacity >= 16384
    assert bank._fixed_m4_dispatch["kv_gather"] == "fused_m4"
    assert bank.stats["fixed_m4_capacity_transitions"] == 1
    assert bank.stats["fixed_m4_route_transitions"] == 0


def test_dense_lane_copy_window_admits_width_le_8_and_refuses_width_9(monkeypatch) -> None:
    monkeypatch.setitem(gb._FIXED_M4_LANE, "retired", None)
    monkeypatch.setitem(gb._FIXED_M4_LANE, "proven", True)
    monkeypatch.setitem(gb._FIXED_M4_COPY_WINDOWS, "retired", None)

    entry = _FakeQsaEntry(fixed_rows_gather=False, capacity_bucket=8192, dense_bucket=1024)
    bank = _stub_bank_for_reserve(entry, planned_bucket=8192)
    for w in (2, 4, 8, 9):
        assert bank.fixed_m4_copy_window_refusal(w) is None
    assert bank.fixed_m4_copy_window_refusal(10) == "capacity_not_bucketed"

    entry.dense_bucket = 0
    assert bank.fixed_m4_copy_window_refusal(4) == "capacity_not_bucketed"


# ---------------------------------------------------------------------------
# 5. qwen4.mtp_advance & qwen4_draft_program coarse bucketing & bounded LRU
# ---------------------------------------------------------------------------


def test_choose_capacity_coarse_buckets_shared_and_bounded_lru(monkeypatch) -> None:
    assert q4_draft._choose_capacity is q4_adv._choose_capacity

    # Sweep modulo-4 and modulo-256 capacities across 1..49152 tokens.
    seen: set[int] = set()
    for needed in range(1, 49153, 197):
        for cur in (0, needed + (4 - needed % 4) % 4, ((needed + 255) // 256) * 256):
            cap = q4_adv._choose_capacity(
                needed, cur, ratio=4, kv_step=256, history_step=4096
            )
            assert cap >= needed
            assert cap % 256 == 0 and cap % 4 == 0
            seen.add(cap)
    # Must collapse to the 9 coarse buckets across 49K tokens (never 174+!).
    assert seen == {1024, 2048, 4096, 8192, 16384, 24576, 32768, 40960, 49152}

    # Existing valid coarse bucket >= needed is retained without shrinking.
    assert q4_adv._choose_capacity(5000, 8192, ratio=4, kv_step=256, history_step=4096) == 8192
    # Arbitrary modulo-4 capacity is promoted to its coarse bucket.
    assert q4_adv._choose_capacity(1200, 1280, ratio=4, kv_step=256, history_step=4096) == 2048

    # Bounded LRU eviction honors MTPLX_NATIVE_ENGINE_PROGRAMS.
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_PROGRAMS", "16")
    cache: OrderedDict[int, str] = OrderedDict()
    for i in range(25):
        q4_adv._lru_cache_put(cache, i, f"fn_{i}")
    assert len(cache) == 16
    assert list(cache.keys()) == list(range(9, 25))
    cache.move_to_end(9)
    q4_adv._lru_cache_put(cache, 99, "fn_99")
    assert 9 in cache and 10 not in cache


# ---------------------------------------------------------------------------
# 6. settle_copies=True on qwen4.verify
# ---------------------------------------------------------------------------


def test_qwen4_verify_site_enables_settle_copies() -> None:
    site = ReplaySite("qwen4.verify", settle_copies=False)
    assert site._settle_copies is False
    src = inspect.getsource(gb.CompiledVerifyBank.install_fixed_m4)
    assert 'self._native_site._settle_copies = True' in src


# ---------------------------------------------------------------------------
# 7. C1 near-prefix / GDN-boundary restore in _maybe_generate_block_draft
# ---------------------------------------------------------------------------


def test_maybe_generate_block_draft_uses_near_prefix_gdn_boundary(
    monkeypatch, tmp_path: Path
) -> None:
    import mtplx.block_draft as bd_pkg

    bd_dir = tmp_path / "bd"
    bd_dir.mkdir()
    (bd_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: bd_dir)
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace())

    seen_restore: dict[str, object] = {}

    def _fake_generate(_rt, _prompt_ids, **kwargs):
        seen_restore["restored_cache"] = kwargs["restored_cache"]
        seen_restore["restored_length"] = kwargs["restored_length"]
        seen_restore["restored_logits"] = kwargs["restored_logits"]
        return _fake_bd_result()

    monkeypatch.setattr(bd_pkg, "generate_block_draft", _fake_generate)
    monkeypatch.setattr(gen, "_entry_matches_restore_lookup", lambda *_a, **_kw: True)
    monkeypatch.setattr(gen, "_session_restore_cache_factory", lambda _rt: None)

    sentinel_cache = ["restored_gdn_cache"]

    class _FakeEntry:
        prefix_len = 2500
        has_recurrent = True
        live_ref_only = False
        cache_ref = None
        cache_source = "ram"
        ssd_cache_hit = False

        @staticmethod
        def recurrent_boundary_at_or_below(matched: int):
            return (2048, "snap") if matched >= 2048 else None

    class _FakeBank:
        def restore(self, *_a, **_kw):
            # Strict exact-prefix miss (e.g. compaction edited suffix after 2100).
            return None

        def near_prefix_candidates(self, *_a, **_kw):
            return [(_FakeEntry(), 2100)]

        def restore_entry_prefix_cache(self, _rt, _entry, _matched, *, mode: str, **_kw):
            return (sentinel_cache, None, mode, 2048, None)

    rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    prompt = list(range(2200))
    out = gen._maybe_generate_block_draft(
        rt,
        prompt,
        mode="mtp",
        max_tokens=4,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=object(),
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=_FakeBank(),
    )
    assert out is not None
    assert seen_restore["restored_cache"] is sentinel_cache
    assert seen_restore["restored_length"] == 2048
    assert seen_restore["restored_logits"] is None
    assert out.stats.cached_tokens == 2048
    assert out.stats.session_cache_hit is True
    assert out.stats.cache_source.startswith("near_prefix_")


def test_near_prefix_block_draft_never_downgrades_longer_exact_hit(monkeypatch) -> None:
    monkeypatch.setattr(gen, "_entry_matches_restore_lookup", lambda *_a, **_kw: True)

    class _ShortEntry:
        prefix_len = 1500
        has_recurrent = True

        @staticmethod
        def recurrent_boundary_at_or_below(_matched: int):
            return (512, "snap")

    class _Bank:
        def near_prefix_candidates(self, *_a, **_kw):
            return [(_ShortEntry(), 1200)]

        def restore_entry_prefix_cache(self, *_a, **_kw):
            raise AssertionError("must not restore shorter GDN boundary than exact hit")

    rt = SimpleNamespace(model_path="/fake", mtp_enabled=True)
    hit = gen._restore_block_draft_near_prefix(
        rt,
        list(range(2000)),
        list(range(2000)),
        session_bank=_Bank(),
        session_id=None,
        base_hidden_variant="post_norm",
        template_hash=None,
        policies_to_try=["cycle"],
        draft_head_identity=None,
        policy_fingerprint=None,
        min_restore_tokens=1024,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
    )
    assert hit is None


# ---------------------------------------------------------------------------
# 8. FP16 block_draft.round boundary tap/ring dtype stability
# ---------------------------------------------------------------------------


def test_block_draft_serve_loop_keeps_ring_and_inter_round_taps_in_ring_dtype() -> None:
    src_gen = inspect.getsource(bd_serve.generate_block_draft)
    assert "prepared.ensure_dtype(drafter_rt._default_ring_dtype())" in src_gen
    assert "dtype=None," in src_gen
    assert "tap_dtype = ring.dtype" in src_gen

    src_sampled = inspect.getsource(
        bd_serve.BlockDraftTargetAdapter._get_compiled_fused_round_sampled_program
    )
    src_greedy = inspect.getsource(
        bd_serve.BlockDraftTargetAdapter._get_compiled_fused_round_program
    )
    for fn_src in (src_sampled, src_greedy):
        assert "concatenated_taps.dtype != ring_dtype" in fn_src
        assert "concatenated_taps = concatenated_taps.astype(ring_dtype)" in fn_src
        # Cast must happen BEFORE padding so width=4 casts 4 rows instead of 8.
        assert fn_src.index("concatenated_taps.astype(ring_dtype)") < fn_src.index("if need_tap_pad:")

    for entry_src in (
        inspect.getsource(bd_serve.BlockDraftTargetAdapter.fused_round_sampled),
        inspect.getsource(bd_serve.BlockDraftTargetAdapter.fused_round_greedy),
    ):
        assert "prev_taps_3d = prev_taps_3d.astype(ring.dtype)" in entry_src


# ---------------------------------------------------------------------------
# 9. Flash-Next vision decline image_request_not_dense (Law 1)
# ---------------------------------------------------------------------------


def test_flash_next_vision_not_declined_as_image_request_not_dense() -> None:
    # Admitted Flash-Next / Qwen4 fixed-M4 image request: admitted (not blocked).
    assert (
        gen._is_flash_next_image_admitted(
            vision_splice=object(),
            dense_mrope_request=None,
            dense_admitted=False,
            qwen4_fixed_m4_compiled_verify=True,
        )
        is True
    )
    # Admitted dense M-RoPE image request: admitted (not blocked).
    assert (
        gen._is_flash_next_image_admitted(
            vision_splice=object(),
            dense_mrope_request=object(),
            dense_admitted=True,
            qwen4_fixed_m4_compiled_verify=False,
        )
        is True
    )
    # Dense M-RoPE request object present but dense_admitted=False without Qwen4 M4: rejected.
    assert (
        gen._is_flash_next_image_admitted(
            vision_splice=object(),
            dense_mrope_request=object(),
            dense_admitted=False,
            qwen4_fixed_m4_compiled_verify=False,
        )
        is False
    )
    # Unadmitted non-dense image request: rejected.
    assert (
        gen._is_flash_next_image_admitted(
            vision_splice=object(),
            dense_mrope_request=None,
            dense_admitted=False,
            qwen4_fixed_m4_compiled_verify=False,
        )
        is False
    )
    # Text-only request (no vision_splice): always admitted.
    assert (
        gen._is_flash_next_image_admitted(
            vision_splice=None,
            dense_mrope_request=None,
            dense_admitted=False,
            qwen4_fixed_m4_compiled_verify=False,
        )
        is True
    )


# ---------------------------------------------------------------------------
# 10. Honest per-stage counters & loud single-line fallback WARNING
# ---------------------------------------------------------------------------


def test_compute_stage_native_pcts_never_fabricates_100_and_uses_min() -> None:
    # Zero denominators -> None, NEVER 100.0
    assert gen._compute_stage_native_pcts(
        prefill_native_steps=0,
        prefill_total_steps=0,
        draft_native_rounds=0,
        draft_total_rounds=0,
        verify_native_rounds=0,
        verify_total_rounds=0,
    ) == (None, None, None, None)

    # Draft 0% + verify 98.11% -> overall 0.0% (never verify-only 98.11%!)
    pf, dr, vf, overall = gen._compute_stage_native_pcts(
        prefill_native_steps=0,
        prefill_total_steps=2,
        draft_native_rounds=0,
        draft_total_rounds=15011,
        verify_native_rounds=14981,
        verify_total_rounds=15270,
    )
    assert pf == 0.0
    assert dr == 0.0
    assert vf == pytest.approx(98.11, abs=0.01)
    assert overall == 0.0

    # Pure AR (draft_total == 0, verify_total > 0) -> overall == verify_pct
    assert gen._compute_stage_native_pcts(
        prefill_native_steps=0,
        prefill_total_steps=0,
        draft_native_rounds=0,
        draft_total_rounds=0,
        verify_native_rounds=9,
        verify_total_rounds=10,
    ) == (None, None, 90.0, 90.0)


def test_emit_request_fallback_warning_once_per_request(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        gen._emit_request_fallback_warning(
            {},
            draft_native_pct=100.0,
            verify_native_pct=100.0,
            native_round_pct=100.0,
            lane="mtpk",
        )
        gen._emit_request_fallback_warning(
            {"ignored_zero": 0},
            draft_native_pct=100.0,
            verify_native_pct=100.0,
            native_round_pct=100.0,
            lane="mtpk",
        )
    assert len(caplog.records) == 0

    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        gen._emit_request_fallback_warning(
            {"capacity_not_bucketed": 5, "qwen4_draft_non_native": 2},
            draft_native_pct=80.0,
            verify_native_pct=95.0,
            native_round_pct=80.0,
            lane="mtpk",
        )
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "capacity_not_bucketed=5" in msg
    assert "qwen4_draft_non_native=2" in msg
    assert "draft_native_pct=80.00%" in msg
    assert "native_round_pct=80.00%" in msg


def test_block_draft_stats_expose_honest_stage_counters_and_warn(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    import mtplx.block_draft as bd_pkg

    bd_dir = tmp_path / "bd"
    bd_dir.mkdir()
    (bd_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: bd_dir)
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace())
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _fake_bd_result(
            native_propose=2, eager_propose=2, native_verify=4, eager_verify=0
        ),
    )

    rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out = gen._maybe_generate_block_draft(
            rt,
            [1, 2, 3, 4],
            mode="mtp",
            max_tokens=4,
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
            seed=0,
            stop_token_ids=set(),
            token_callback=None,
            prefill_callback=None,
            vision_splice=None,
            smode_session=object(),
            constraint=None,
            first_token_logprobs_top_k=None,
        )
    assert out is not None
    st = out.stats
    # The prefill produced the first of the two tokens before the 20 ms decode.
    assert st.generated_tokens == 2
    assert st.tok_s == st.decode_tok_s == 50.0
    assert st.end_to_end_tok_s == pytest.approx(2 / 0.03)
    assert st.draft_native_rounds == 2
    assert st.draft_total_rounds == 4
    assert st.draft_native_pct == 50.0
    assert st.verify_native_rounds == 4
    assert st.verify_total_rounds == 4
    assert st.verify_native_pct == 100.0
    assert st.native_round_pct == 50.0
    assert st.prefill_native_pct is None
    assert st.decline_counters == {"block_draft_propose_eager": 2}
    assert st.v3_runtime_receipt["native_round_pct"] == 50.0
    assert len(caplog.records) == 1
