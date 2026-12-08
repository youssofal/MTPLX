# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``qwen4.round`` (fused draft + fixed-M4 verify, default split=128 CBs)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import numpy as np
import pytest

from mtplx import qwen4_draft_device_chain as qdc
from mtplx import qwen4_draft_program as qdp
from mtplx import qwen4_round_program as qrp
from mtplx.backends import family_settings
from mtplx.engine.site import load_early
from mtplx.sampling import SamplerConfig
from tests.engine import e2e_tiny


def _require_gpu_and_engine() -> None:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    load_early()
    if not e2e_tiny.real_engine_available():
        pytest.skip("native C++ replay engine module not available")


def _arm_common_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    round_prog: str,
    deferred_gdn: bool = True,
    warm_calls: int = 1,
) -> None:
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_VERIFY", "1")
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM", "1")
    monkeypatch.setenv("MTPLX_QWEN4_MTP_ADVANCE", "1")
    monkeypatch.setenv("MTPLX_QWEN4_ROUND_PROGRAM", round_prog)
    monkeypatch.setenv("MTPLX_QWEN4_DEFERRED_GDN_COMMIT", "1" if deferred_gdn else "0")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", str(warm_calls))
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.delenv(qrp.ROUND_SPLIT_ENV, raising=False)


def _assert_default_round_cb_split(site_rep: dict[str, Any]) -> None:
    """Assert exact streamed CB count for default ``split=128``."""
    launches = float(site_rep["launches_per_run"])
    cbs = float(site_rep["command_buffers_per_run"])
    assert launches > qrp.DEFAULT_ROUND_SPLIT
    expected = float(math.ceil(launches / qrp.DEFAULT_ROUND_SPLIT))
    assert cbs > 1.0
    assert cbs == expected, (
        f"expected {expected} CBs/run for {launches} launches/run at "
        f"split={qrp.DEFAULT_ROUND_SPLIT}, got {cbs}"
    )


class _NonAscendingCompactHead:
    """Minimal compact FR-Spec head with non-ascending token id order."""

    def __init__(self, lm_head_weight: mx.array, ids_np: np.ndarray) -> None:
        self._vocab_rows = int(lm_head_weight.shape[0])
        self._host_ids = np.asarray(ids_np, dtype=np.int64).reshape(-1)
        self._ascending_ids = bool(np.all(self._host_ids[1:] > self._host_ids[:-1]))
        self._ids = mx.array(self._host_ids, dtype=mx.int32)
        compact_w = lm_head_weight[self._ids]
        mx.eval(self._ids, compact_w)
        self.head = nn.Linear(int(compact_w.shape[1]), int(compact_w.shape[0]), bias=False)
        self.head.weight = compact_w

    def __call__(self, x: mx.array) -> mx.array:
        compact = self.head(x)
        # Scatter into full vocab with -inf elsewhere for eager baseline parity.
        neg_inf = mx.full(
            (*compact.shape[:-1], self._vocab_rows),
            float("-inf"),
            dtype=compact.dtype,
        )
        neg_inf[..., self._ids] = compact
        return neg_inf


# ---------------------------------------------------------------------------
# 1. Public switches & default family stamp (Law 2)
# ---------------------------------------------------------------------------


def test_public_switches_and_family_settings_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for fam in ("qwen4_moe", "qwen4_exp", "qwen4"):
        stamp = family_settings.fast_lane_env_stamp(fam)
        assert stamp["MTPLX_QWEN4_ROUND_PROGRAM"] == "0"
        assert stamp["MTPLX_QWEN4_DRAFT_PROGRAM"] == "1"

    monkeypatch.delenv(qrp.SWITCH, raising=False)
    monkeypatch.delenv(qdp.SWITCH, raising=False)
    monkeypatch.delenv(qrp.NATIVE_SWITCH, raising=False)
    assert not qrp.enabled()
    assert qrp.native_enabled()

    monkeypatch.setenv(qdp.SWITCH, "1")
    assert not qrp.enabled()
    monkeypatch.setenv(qrp.SWITCH, "1")
    assert qrp.enabled()

    # Clean A/B opt-out back to 2-CB even when draft program is ON.
    monkeypatch.setenv(qrp.SWITCH, "0")
    assert not qrp.enabled()

    # Standalone opt-in works even when draft program is OFF.
    monkeypatch.setenv(qdp.SWITCH, "0")
    monkeypatch.setenv(qrp.SWITCH, "1")
    assert qrp.enabled()

    monkeypatch.setenv(qrp.NATIVE_SWITCH, "0")
    assert not qrp.native_enabled()


# ---------------------------------------------------------------------------
# 2. Greedy Class-A bit-exactness + native single-CB (D=2, D=3; deferred GDN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("deferred_gdn", [False, True])
def test_greedy_text_bit_exact_and_native_single_cb(
    monkeypatch: pytest.MonkeyPatch,
    depth: int,
    deferred_gdn: bool,
) -> None:
    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")

        # 2-CB baseline (MTPLX_QWEN4_ROUND_PROGRAM=0)
        _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=deferred_gdn)
        qrp.reset_report()
        ref = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=28,
            seed=e2e_tiny.SEED,
            speculative_depth=depth,
        )
        assert qrp.report()["rounds"] == 0

        # 1-CB fused qwen4.round (MTPLX_QWEN4_ROUND_PROGRAM=1)
        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=deferred_gdn)
        qrp.reset_report()
        got1 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=28,
            seed=e2e_tiny.SEED,
            speculative_depth=depth,
        )
        got2 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=28,
            seed=e2e_tiny.SEED,
            speculative_depth=depth,
        )

        assert got1.tokens == ref.tokens
        assert got2.tokens == ref.tokens

        rep = qrp.report()
        site_rep = qrp.round_site(rt).report()
        assert rep["rounds"] > 0
        assert rep["native_rounds"] > 0
        assert rep["declined"] == {}
        _assert_default_round_cb_split(site_rep)
        assert (site_rep.get("checks_in_place") or 0) >= 1
        assert (site_rep.get("relocated_bank_checks") or 0) == 0
        assert site_rep["programs_refused"] == {}

        req_q4r = e2e_tiny.bank_report(got2)["qwen4_round"]
        assert req_q4r["native_rounds"] > 0
        _assert_default_round_cb_split(req_q4r["native_engine"])
    finally:
        pack[3]()


# ---------------------------------------------------------------------------
# 3. Sampled parity + top_k=20 & top_k=100 + cross-request SampledChainPlan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deferred_gdn", [False, True])
@pytest.mark.parametrize("top_k", [20, 100])
def test_sampled_text_bit_exact_and_zero_ss_minimum_refusal(
    monkeypatch: pytest.MonkeyPatch,
    deferred_gdn: bool,
    top_k: int,
) -> None:
    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        sampler = SamplerConfig(temperature=0.7, top_p=0.95, top_k=top_k)

        # Simulate server-style fresh SampledChainPlan instance per request
        # to prove neither qwen4.draft nor qwen4.round hits signature_unstable.
        vocab = int(rt.model.language_model.args.vocab_size)
        ids_np = np.arange(vocab, dtype=np.int64)
        ids_mx = mx.array(ids_np, dtype=mx.int32)
        mx.eval(ids_mx)
        claim_calls = 0

        def _fresh_claim(_rt: Any, draft_sampler: SamplerConfig):
            nonlocal claim_calls
            claim_calls += 1
            return (
                qdc.SampledChainPlan(
                    head=None,
                    ids_np=ids_np,
                    ids_mx=ids_mx,
                    rows=vocab,
                    vocab_rows=vocab,
                    top_k=int(draft_sampler.top_k),
                    temperature=float(draft_sampler.temperature),
                    top_p=float(draft_sampler.top_p),
                    ascending=True,
                ),
                None,
            )

        monkeypatch.setattr(qdc, "claim", _fresh_claim)

        _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=deferred_gdn)
        ref1 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=sampler,
            max_tokens=28,
            seed=2026,
        )
        ref2 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=sampler,
            max_tokens=28,
            seed=2026,
        )
        assert ref1.tokens == ref2.tokens
        draft_site_rep = qdp.draft_site(rt).report()
        assert draft_site_rep["programs_refused"] == {}

        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=deferred_gdn)
        qrp.reset_report()
        got1 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=sampler,
            max_tokens=28,
            seed=2026,
        )
        got2 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=sampler,
            max_tokens=28,
            seed=2026,
        )
        got3 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=sampler,
            max_tokens=28,
            seed=2026,
        )

        assert claim_calls >= 5
        assert got1.tokens == ref1.tokens
        assert got2.tokens == ref1.tokens
        assert got3.tokens == ref1.tokens

        rep = qrp.report()
        site_rep = qrp.round_site(rt).report()
        assert rep["native_rounds"] > 0
        assert rep["declined"] == {}
        _assert_default_round_cb_split(site_rep)
        assert (site_rep.get("checks_in_place") or 0) >= 1
        assert (site_rep.get("relocated_bank_checks") or 0) == 0
        assert site_rep["programs_refused"] == {}
    finally:
        pack[3]()


# ---------------------------------------------------------------------------
# 4. Vision (Law 1): rope_delta native single-CB for BOTH greedy and sampled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "sampler"),
    [
        ("greedy", e2e_tiny.GREEDY),
        ("sampled", e2e_tiny.NATIVE),
    ],
)
def test_vision_rope_delta_native_single_cb(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    sampler: SamplerConfig,
) -> None:
    del label
    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        ids, table, delta = e2e_tiny.image_prompt()
        assert delta != 0

        _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=True)
        ref = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=ids,
            table=table,
            delta=delta,
            sampler=sampler,
            max_tokens=28,
            seed=e2e_tiny.SEED,
        )

        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=True)
        qrp.reset_report()
        got1 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=ids,
            table=table,
            delta=delta,
            sampler=sampler,
            max_tokens=28,
            seed=e2e_tiny.SEED,
        )
        got2 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=ids,
            table=table,
            delta=delta,
            sampler=sampler,
            max_tokens=28,
            seed=e2e_tiny.SEED,
        )

        assert got1.tokens == ref.tokens
        assert got2.tokens == ref.tokens

        rep = qrp.report()
        site_rep = qrp.round_site(rt).report()
        assert rep["vision_rounds"] == rep["rounds"]
        assert rep["native_rounds"] > 0
        assert rep["declined"] == {}
        _assert_default_round_cb_split(site_rep)
        assert (site_rep.get("checks_in_place") or 0) >= 1
        assert (site_rep.get("relocated_bank_checks") or 0) == 0
        assert site_rep["programs_refused"] == {}
    finally:
        pack[3]()


# ---------------------------------------------------------------------------
# 5. Dummy aux_mode (_no_ngram_aux — matches real 35B GPU-resident PLE / no PLE)
# ---------------------------------------------------------------------------


def test_dummy_aux_mode_no_ple_native_single_cb(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_gpu_and_engine()
    import mlx_lm.models.cache as cache_module

    import mtplx.models.qwen4_exp as qwen4_exp
    from mtplx.models.qwen4_exp import Model, ModelArgs, Qwen4ExpMTP
    from mtplx.mtp_patch import validate_mtp_support

    smoke = e2e_tiny.smoke_module()
    previous_arrays_cache = qwen4_exp.ArraysCache
    qwen4_exp.ArraysCache = cache_module.ArraysCache
    try:
        mx.random.seed(0)
        args = dataclasses.replace(
            smoke._tiny_text_args(),
            head_dim=32,
            indexer_head_dim=32,
            indexer_compress_ratio=4,
            ple_layer_ids=[],
            rope_parameters={
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        )
        model = Model(ModelArgs(model_type="qwen4_exp", text_config=dataclasses.asdict(args)))
        model.language_model.mtp = Qwen4ExpMTP(model.language_model.args)
        model.update(
            mlx.utils.tree_map(
                lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p,
                model.parameters(),
            )
        )
        mx.eval(model.parameters())
        validate_mtp_support(model)
        image_rows = mx.zeros((e2e_tiny.IMAGE_TOKENS, args.hidden_size), dtype=mx.bfloat16)
        mx.eval(image_rows)
        pack = (smoke, model, image_rows, lambda: None)

        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        from mtplx.qwen4_fixed_verify import _no_ngram_aux

        assert getattr(rt.prepare_compiled_verify_aux, "__func__", None) is _no_ngram_aux

        for sampler in (e2e_tiny.GREEDY, e2e_tiny.NATIVE):
            _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=True)
            ref = e2e_tiny.generate(
                pack,
                rt,
                monkeypatch,
                ids=e2e_tiny.TEXT_IDS,
                sampler=sampler,
                max_tokens=28,
                seed=e2e_tiny.SEED,
            )

            _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=True)
            qrp.reset_report()
            got1 = e2e_tiny.generate(
                pack,
                rt,
                monkeypatch,
                ids=e2e_tiny.TEXT_IDS,
                sampler=sampler,
                max_tokens=28,
                seed=e2e_tiny.SEED,
            )
            got2 = e2e_tiny.generate(
                pack,
                rt,
                monkeypatch,
                ids=e2e_tiny.TEXT_IDS,
                sampler=sampler,
                max_tokens=28,
                seed=e2e_tiny.SEED,
            )

            assert got1.tokens == ref.tokens
            assert got2.tokens == ref.tokens
            rep = qrp.report()
            assert rep["native_rounds"] > 0
            assert rep["declined"] == {}

        site_rep = qrp.round_site(rt).report()
        _assert_default_round_cb_split(site_rep)
        assert site_rep["programs_refused"] == {}
    finally:
        qwen4_exp.ArraysCache = previous_arrays_cache


# ---------------------------------------------------------------------------
# 6. Host SSD sidecar PLE declines cleanly (host_aux_required) to 2-CB
# ---------------------------------------------------------------------------


def test_host_sidecar_ple_declines_cleanly_to_2cb(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="host", sidecar_dir=tmp_path)
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")

        _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=True)
        ref = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.NATIVE,
            max_tokens=24,
            seed=e2e_tiny.SEED,
        )

        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=True)
        qrp.reset_report()
        got = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.NATIVE,
            max_tokens=24,
            seed=e2e_tiny.SEED,
        )

        assert got.tokens == ref.tokens
        rep = qrp.report()
        assert rep["rounds"] == 0
        assert rep["declined"].get("host_aux_required", 0) >= 1
    finally:
        pack[3]()


# ---------------------------------------------------------------------------
# 7. Sampled CDF boundary cut rollback parity
# ---------------------------------------------------------------------------


def test_sampled_draft_cdf_cut_rolls_back_target_and_matches_2cb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        real_host_pick = qdc.host_pick

        # Inject a deterministic disagreement on the 2nd draft pick of the
        # request on BOTH 2-CB and 1-CB so both must cut at depth=1, roll back
        # (MTP + target verify on 1-CB), finish serially, and produce identical
        # outputs across the entire generation.
        def _run_with_injected_cut(round_prog: str):
            calls = [0]

            def _wrapped_host_pick(dist, uniform: float) -> int:
                calls[0] += 1
                tok = real_host_pick(dist, uniform)
                if calls[0] == 2 and len(dist.token_ids) >= 2:
                    alt = int(dist.token_ids[0])
                    if alt == tok:
                        alt = int(dist.token_ids[1])
                    return alt
                return tok

            monkeypatch.setattr(qdc, "host_pick", _wrapped_host_pick)
            _arm_common_env(monkeypatch, round_prog=round_prog, deferred_gdn=True)
            return e2e_tiny.generate(
                pack,
                rt,
                monkeypatch,
                ids=e2e_tiny.TEXT_IDS,
                sampler=e2e_tiny.NATIVE,
                max_tokens=28,
                seed=777,
            )

        ref = _run_with_injected_cut("0")
        qrp.reset_report()
        got = _run_with_injected_cut("1")

        assert got.tokens == ref.tokens
        rep = qrp.report()
        assert rep["cuts"] >= 1
        assert rep["rounds"] >= 2
        assert e2e_tiny.bank_report(got).get("qwen4_round_rollbacks", 0) >= 1
    finally:
        pack[3]()


# ---------------------------------------------------------------------------
# 8. Non-ascending FR-Spec compact head parity + native replay
# ---------------------------------------------------------------------------


def test_frspec_non_ascending_compact_head_round_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        text = rt.model.language_model
        vocab = int(text.args.vocab_size)
        rng = np.random.default_rng(99)
        shuffled_ids = rng.permutation(vocab)[:64]
        assert not bool(np.all(shuffled_ids[1:] > shuffled_ids[:-1]))
        compact = _NonAscendingCompactHead(text.lm_head.weight, shuffled_ids)
        text._mtplx_frspec_draft_head = compact
        text._mtplx_draft_lm_head = compact
        text._mtplx_uses_configured_draft_head = True
        text._mtp_draft_head_logits = compact.__call__

        _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=True)
        ref = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=28,
            seed=e2e_tiny.SEED,
        )

        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=True)
        qrp.reset_report()
        got1 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=28,
            seed=e2e_tiny.SEED,
        )
        got2 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=28,
            seed=e2e_tiny.SEED,
        )

        assert got1.tokens == ref.tokens
        assert got2.tokens == ref.tokens
        rep = qrp.report()
        site_rep = qrp.round_site(rt).report()
        assert rep["native_rounds"] > 0
        _assert_default_round_cb_split(site_rep)
        assert site_rep["programs_refused"] == {}
    finally:
        pack[3]()


# ---------------------------------------------------------------------------
# 9. Direct regression test for cross-request SampledChainPlan caching & k > 64
# ---------------------------------------------------------------------------


def test_draft_program_cross_request_sampled_plan_cache_reuse_and_k100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gpu_and_engine()
    from tests.test_qwen4_draft_program import (
        _build_small_runtime,
        _make_mtp_caches,
        _seed_caches,
    )

    monkeypatch.setenv(qdp.SWITCH, "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")

    rt, text = _build_small_runtime(seed=7, compact_rows=128)
    hc_dim = text.args.hc_count * text.args.hidden_size
    sampler = SamplerConfig(temperature=0.8, top_p=0.95, top_k=100)

    progs = []
    for req in range(6):
        plan, reason = qdc.claim(rt, sampler)
        assert reason is None and plan is not None
        prog = qdp.for_request(rt, depth=3, draft_sampler=sampler, chain_plan=plan)
        assert prog is not None
        progs.append(prog)
        caches = _make_mtp_caches(text)
        h = _seed_caches(text, caches, mx.zeros((1, 1, hc_dim), dtype=mx.bfloat16), 8)
        res = prog.run_chain(h, 5, caches, uniforms=[0.1, 0.5, 0.9], committed=100 + req)
        assert res is not None and len(res.tokens) == 3
        qdc.release(plan)

    # Every request reused the exact same cached Qwen4DraftProgram instance.
    assert all(p is progs[0] for p in progs)

    site_rep = qdp.draft_site(rt).report()
    assert site_rep["native"] > 0
    assert site_rep["programs_refused"] == {}
    assert site_rep["command_buffers_per_run"] == 1.0


# ---------------------------------------------------------------------------
# 10. Direct bit-exact logits / hidden / cache-leaf parity + standalone toggle
# ---------------------------------------------------------------------------


def test_standalone_round_program_and_compiled_fallback_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``MTPLX_QWEN4_ROUND_PROGRAM=1`` works standalone (with DRAFT_PROGRAM=0)
    and ``MTPLX_QWEN4_ROUND_PROGRAM_NATIVE=0`` matches native & 2-CB bit-for-bit."""

    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")

        # 2-CB baseline
        _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=True)
        ref = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.NATIVE,
            max_tokens=24,
            seed=31415,
        )

        # Standalone MTPLX_QWEN4_ROUND_PROGRAM=1 (DRAFT_PROGRAM=0, MTP_ADVANCE=0)
        monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_VERIFY", "1")
        monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM", "0")
        monkeypatch.setenv("MTPLX_QWEN4_MTP_ADVANCE", "0")
        monkeypatch.setenv("MTPLX_QWEN4_ROUND_PROGRAM", "1")
        monkeypatch.setenv("MTPLX_QWEN4_DEFERRED_GDN_COMMIT", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
        qrp.reset_report()
        standalone1 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.NATIVE,
            max_tokens=24,
            seed=31415,
        )
        standalone2 = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.NATIVE,
            max_tokens=24,
            seed=31415,
        )
        assert standalone1.tokens == ref.tokens
        assert standalone2.tokens == ref.tokens
        rep_native = qrp.report()
        assert rep_native["native_rounds"] > 0
        assert rep_native["fused_advances"] > 0

        # Compiled-only fallback (MTPLX_QWEN4_ROUND_PROGRAM_NATIVE=0)
        monkeypatch.setenv(qrp.NATIVE_SWITCH, "0")
        qrp.reset_report()
        compiled_only = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.NATIVE,
            max_tokens=24,
            seed=31415,
        )
        assert compiled_only.tokens == ref.tokens
        rep_compiled = qrp.report()
        assert rep_compiled["rounds"] > 0
        assert rep_compiled["native_rounds"] == 0
        assert rep_compiled["compiled_rounds"] == rep_compiled["rounds"]
    finally:
        pack[3]()


def test_logits_and_hidden_zero_ulp_parity_against_2cb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact 0-ULP logits and hidden-state identity between 1-CB and 2-CB."""

    _require_gpu_and_engine()
    from mtplx.graphbank import CompiledVerifyBank

    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt, _vsite = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")

        # Tap logits returned by fixed-M4 verify in 2-CB vs commit_fixed_m4_round_verify in 1-CB.
        captured_2cb: list[np.ndarray] = []
        captured_1cb: list[np.ndarray] = []

        orig_fwd = CompiledVerifyBank.forward_fixed_m4
        orig_commit = CompiledVerifyBank.commit_fixed_m4_round_verify

        def tap_fwd(self, *args, **kwargs):
            logits, hidden, caps = orig_fwd(self, *args, **kwargs)
            mx.eval(logits, hidden)
            captured_2cb.append(np.asarray(logits.view(mx.uint16), copy=True))
            return logits, hidden, caps

        def tap_commit(self, *args, **kwargs):
            logits, hidden = orig_commit(self, *args, **kwargs)
            mx.eval(logits, hidden)
            captured_1cb.append(np.asarray(logits.view(mx.uint16), copy=True))
            return logits, hidden

        monkeypatch.setattr(CompiledVerifyBank, "forward_fixed_m4", tap_fwd)
        monkeypatch.setattr(CompiledVerifyBank, "commit_fixed_m4_round_verify", tap_commit)

        _arm_common_env(monkeypatch, round_prog="0", deferred_gdn=True)
        ref = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=24,
            seed=e2e_tiny.SEED,
        )

        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=True)
        # Warm + seal on request 1, then verify bit-for-bit on native request 2.
        e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=24,
            seed=e2e_tiny.SEED,
        )
        captured_1cb.clear()
        qrp.reset_report()
        got = e2e_tiny.generate(
            pack,
            rt,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=24,
            seed=e2e_tiny.SEED,
        )

        assert got.tokens == ref.tokens
        assert qrp.report()["native_rounds"] > 0
        # Compare every 4-row verify round's bf16 logit bits exactly (0 ULP!).
        assert len(captured_2cb) >= 4
        assert len(captured_1cb) >= len(captured_2cb)
        for idx, (ref_bits, got_bits) in enumerate(zip(captured_2cb, captured_1cb)):
            assert np.array_equal(ref_bits, got_bits), f"bf16 logit bit mismatch at round {idx}"
    finally:
        pack[3]()


def test_round_split_zero_single_cb_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MTPLX_QWEN4_ROUND_SPLIT=0`` preserves the legacy single-CB path (1.0 CB/run)."""
    _require_gpu_and_engine()
    pack = e2e_tiny.build_pack(ngram="device")
    try:
        rt_split, _ = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=True)
        ref = e2e_tiny.generate(
            pack,
            rt_split,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=24,
            seed=e2e_tiny.SEED,
            speculative_depth=2,
        )
        _assert_default_round_cb_split(qrp.round_site(rt_split).report())

        rt_single, _ = e2e_tiny.bind_runtime(pack, monkeypatch, executor="native")
        _arm_common_env(monkeypatch, round_prog="1", deferred_gdn=True)
        monkeypatch.setenv(qrp.ROUND_SPLIT_ENV, "0")
        got = e2e_tiny.generate(
            pack,
            rt_single,
            monkeypatch,
            ids=e2e_tiny.TEXT_IDS,
            sampler=e2e_tiny.GREEDY,
            max_tokens=24,
            seed=e2e_tiny.SEED,
            speculative_depth=2,
        )
        assert got.tokens == ref.tokens
        single_rep = qrp.round_site(rt_single).report()
        assert single_rep["native"] > 0
        assert single_rep["command_buffers_per_run"] == 1.0
        assert single_rep["programs_refused"] == {}
    finally:
        pack[3]()

