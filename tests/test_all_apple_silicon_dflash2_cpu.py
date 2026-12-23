"""Pure-CPU tests for all-Apple-Silicon Lossless DFlash2 eligibility and width policy.

Strictly CPU-only: pins ``mx.set_default_device(mx.cpu)`` in an autouse fixture so
zero Metal/GPU kernels run.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.backends import family_settings as fs
from mtplx.block_draft import serve_loop as serve_loop_mod
from mtplx.block_draft.depth import (
    ENV_ADAPTIVE_WIDTH,
    ENV_CAUSAL_DEPTH,
    ENV_DEPTH_CANDIDATES,
    ENV_DRAFT_WIDTH,
)
from mtplx.block_draft.model import BlockProposal
from mtplx.block_draft.serve_loop import VerifyStepResult, generate_block_draft
from mtplx.engine.contracts import ComputeMode
from mtplx.generation import SamplerConfig
from mtplx.models.inkling.dflash2.tree import AdaptiveTreeBudget, max_tree_width_for_context
from mtplx.models.inkling.runtime import _maybe_attach_inkling_dflash2
from mtplx.server import openai as openai_mod

GIB = 1024**3


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    assert mx.default_device() == mx.cpu
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _clear_width_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        ENV_DRAFT_WIDTH,
        ENV_ADAPTIVE_WIDTH,
        ENV_DEPTH_CANDIDATES,
        ENV_CAUSAL_DEPTH,
        "MTPLX_BLOCK_DRAFTER_DYNAMIC_WIDTH",
    ):
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. All-Apple-Silicon Lossless DFlash2 eligibility & per-family RAM floors
# ---------------------------------------------------------------------------


def test_lossless_default_dflash2_min_ram_floors_and_non_nax_eligibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert nax_detect.LOSSLESS_DFLASH2_MIN_RAM_BYTES == 36 * GIB
    assert nax_detect.lossless_default_dflash2_min_ram_bytes() == 36 * GIB
    assert nax_detect.lossless_default_dflash2_min_ram_bytes("qwen4_moe") == 36 * GIB
    assert nax_detect.lossless_default_dflash2_min_ram_bytes("qwen4_moe_text") == 36 * GIB
    assert nax_detect.lossless_default_dflash2_min_ram_bytes("inkling2_loop") == 32 * GIB
    assert nax_detect.lossless_default_dflash2_min_ram_bytes("inkling2") == 32 * GIB
    assert nax_detect.lossless_default_dflash2_min_ram_bytes("inkling") == 32 * GIB
    assert nax_detect.lossless_default_dflash2_min_ram_bytes("unknown") == 36 * GIB

    # Rehearse M1-M4 (non-NAX) via the real fallback switch.
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    monkeypatch.delenv("MTPLX_MEMORY_BUDGET", raising=False)
    assert nax_detect.nax_available() is False

    # Qwen 4 35B-A3B: eligible >= 36 GiB on M1-M4, ineligible at 32 GiB.
    for fam in ("qwen4_moe", "qwen4_moe_text"):
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=36 * GIB) is True
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=48 * GIB) is True
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=32 * GIB) is False
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=24 * GIB) is False

    # Inkling 2 Mini: eligible >= 32 GiB on M1-M4, ineligible at 24 GiB (stays on DSpark).
    for fam in ("inkling2_loop", "inkling2", "inkling"):
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=32 * GIB) is True
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=36 * GIB) is True
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=24 * GIB) is False
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=16 * GIB) is False

    # Fallback when family is None uses 36 GiB floor.
    assert nax_detect.lossless_default_dflash2_eligible(None, total_ram_bytes=36 * GIB) is True
    assert nax_detect.lossless_default_dflash2_eligible(None, total_ram_bytes=32 * GIB) is False

    # Non-allowlisted families stay off in Lossless auto regardless of RAM.
    for fam in ("qwen4_exp", "qwen3_8", "gemma4"):
        assert nax_detect.lossless_default_dflash2_eligible(fam, total_ram_bytes=128 * GIB) is False

    # MTPLX_MEMORY_BUDGET clamps host RAM identically on M1-M4 and M5+.
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
    assert nax_detect.lossless_default_dflash2_eligible("qwen4_moe", total_ram_bytes=128 * GIB) is False
    assert nax_detect.lossless_default_dflash2_eligible("inkling2_loop", total_ram_bytes=128 * GIB) is True


# ---------------------------------------------------------------------------
# 2. Chip-aware verify width policy in serve_loop & family_settings
# ---------------------------------------------------------------------------


def _make_fake_widened_causal_harness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    vocab: int = 32,
    block_size: int = 8,
):
    class _FakeWidenedAdapter:
        is_nemochonk = False
        is_widened = True
        _can_compile_verify = False
        _deferred_gdn_enabled = False
        _has_ssd_ple = False
        _qsa_kv_int8_active = False
        _verify_site = None
        _pending_verify_finalize = None
        native_verify_rounds = 0
        compiled_verify_rounds = 0
        eager_verify_rounds = 0
        deferred_gdn_rounds = 0
        verify_decline_reasons: dict[str, int] = {}
        verify_site_lifecycle: dict[str, int] = {}
        propose_site_lifecycle: dict[str, int] = {}

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.length = 0
            self.cache = [SimpleNamespace(offset=0)]
            self.text_model = SimpleNamespace()
            self.verified_widths: list[int] = []
            self.taps_dim = 8
            self.tap_capture_mode = "widened"
            self.prefill_chunks = 1
            self.prefill_chunks_total = 1
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = 4
            self.prefill_tap_rows_skipped = 0
            self.prefill_tokens_completed = 4
            self.vision_active = False
            self.rope_delta = None
            self.qsa_kv_int8_layers = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.fused_round_compiled_rounds = 0
            self.commit_s = 0.0

        def _resolve_read_plan(self, _sampler: Any) -> None:
            return None

        def prefill(self, prompt_ids: list[int], **_kw: Any) -> tuple[mx.array, mx.array]:
            self.length = len(prompt_ids)
            logits = mx.zeros((vocab,), dtype=mx.float32)
            logits = logits.at[5].add(12.0)
            taps = mx.zeros((len(prompt_ids), self.taps_dim), dtype=mx.float32)
            mx.eval(logits, taps)
            return logits, taps

        def verify(self, block_tokens: list[int], **_kw: Any) -> VerifyStepResult:
            w = len(block_tokens)
            self.verified_widths.append(w)
            logits = mx.zeros((w, vocab), dtype=mx.float32)
            logits = logits.at[:, 5].add(12.0)
            taps = mx.zeros((w, self.taps_dim), dtype=mx.float32)
            mx.eval(logits, taps)
            return VerifyStepResult(logits=logits, taps=taps, route="eager")

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def finalize_pending_verify(self) -> None:
            pass

        def flush_deferred_gdn(self) -> None:
            pass

    class _FakeCausalDrafterRt:
        _compiled_enabled = False
        _native_enabled = False
        _fused_kernels_enabled = False
        propose_native = 0
        propose_compiled = 0
        propose_eager = 0
        propose_decline_reasons: dict[str, int] = {}

        def __init__(self) -> None:
            self.spec = SimpleNamespace(
                block_size=block_size,
                drafts_per_block=block_size - 1,
                vocab_size=vocab,
                context_window=None,
                layers=[SimpleNamespace(causal=True, window=None)],
                tap_layers=(1,),
                target_layer_ids=(1,),
                hidden_size=8,
                head=SimpleNamespace(value="dense"),
                quant_bits=None,
                draft_group_size=None,
                draft_hadamard_h32=False,
            )
            self.quantization_info = None
            self.head = SimpleNamespace(kind="dense")
            self.proposed_widths: list[int] = []

        def new_ring(self, *, initial_capacity: int | None = None, **_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(
                start=0,
                end=0,
                bounded=False,
                window=None,
                capacity=int(initial_capacity or 64),
                dtype=mx.float32,
                num_layers=1,
                keys=[],
                values=[],
            )

        def observe(self, ring: Any, taps: mx.array, *, position: int, sync: bool = False) -> None:
            ring.end = int(position) + int(taps.shape[0])

        def propose(
            self,
            ring: Any,
            anchor: int,
            *,
            block_size_override: int | None = None,
            **_kw: Any,
        ) -> BlockProposal:
            pw = int(block_size_override or block_size)
            self.proposed_widths.append(pw)
            rows = pw - 1
            cands = np.full((rows, 1), 5, dtype=np.int32)
            trans = np.zeros((rows, 1, 1), dtype=np.float32)
            return BlockProposal(
                candidates=cands,
                transitions=trans,
                nucleus=False,
                vocab_size=vocab,
            )

        def propose_site_lifecycle(self) -> dict[str, Any]:
            return {}

        def _resolve_width(self, _candidates: Any) -> int | None:
            return None

    fake_smode = SimpleNamespace(
        receipt=lambda: {"compute_mode": "smode_std", "active": True},
        small_batch_dense_verify_scope=lambda: None,
    )

    def _run(
        *,
        sampler: SamplerConfig,
        smode: bool = False,
        max_tokens: int = 20,
    ) -> tuple[Any, _FakeWidenedAdapter, _FakeCausalDrafterRt]:
        ad = _FakeWidenedAdapter()
        dr = _FakeCausalDrafterRt()
        fake_rt = SimpleNamespace(
            tokenizer=SimpleNamespace(
                eos_token_ids=set(),
                eos_token_id=None,
                decode=lambda ids: " ".join(str(x) for x in ids),
            ),
            model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
        )
        monkeypatch.setattr(serve_loop_mod, "BlockDraftTargetAdapter", lambda *_a, **_k: ad)
        res = generate_block_draft(
            fake_rt,
            [1, 2, 3, 4],
            max_tokens=max_tokens,
            drafter_rt=dr,
            sampler=sampler,
            smode_session=(fake_smode if smode else None),
            seed=7,
        )
        return res, ad, dr

    return _run


def test_serve_loop_non_nax_pins_m4_across_lossless_smode_greedy_sampled_and_honors_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_width_env(monkeypatch)
    run = _make_fake_widened_causal_harness(monkeypatch)

    # --- M1-M4 (non-NAX via FORCE_FALLBACK_ENV=1) ---
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert nax_detect.nax_available() is False

    # 1. Lossless greedy (T=0.0): must pin M=4 (NOT fall through to block_size=8!).
    res_ll_g, ad_ll_g, dr_ll_g = run(sampler=SamplerConfig(temperature=0.0), smode=False)
    assert ad_ll_g.verified_widths and all(w == 4 for w in ad_ll_g.verified_widths)
    assert all(pw == 4 for pw in dr_ll_g.proposed_widths)
    assert res_ll_g.extra["depth_candidates"] == [4]
    assert set(res_ll_g.extra["verify_width_counts"].keys()) == {4}

    # 2. Lossless sampled (T=1.0): pins M=4.
    res_ll_s, ad_ll_s, dr_ll_s = run(
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20), smode=False
    )
    assert ad_ll_s.verified_widths and all(w == 4 for w in ad_ll_s.verified_widths)
    assert all(pw == 4 for pw in dr_ll_s.proposed_widths)
    assert res_ll_s.extra["depth_candidates"] == [4]
    assert set(res_ll_s.extra["verify_width_counts"].keys()) == {4}

    # 3. S-Mode greedy (T=0.0) & sampled (T=1.0) with env unset: pins M=4.
    for samp in (
        SamplerConfig(temperature=0.0),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
    ):
        res_sm, ad_sm, _ = run(sampler=samp, smode=True)
        assert ad_sm.verified_widths and all(w == 4 for w in ad_sm.verified_widths)
        assert res_sm.extra["depth_candidates"] == [4]
        assert set(res_sm.extra["verify_width_counts"].keys()) == {4}

    # 4. Even with MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH=0, non-NAX stays pinned at M=4 via ema_width_sel.
    monkeypatch.setenv(ENV_CAUSAL_DEPTH, "0")
    res_no_cd, ad_no_cd, _ = run(sampler=SamplerConfig(temperature=0.0), smode=False)
    assert ad_no_cd.verified_widths and all(w == 4 for w in ad_no_cd.verified_widths)
    assert res_no_cd.extra["depth_candidates"] == [4]
    monkeypatch.delenv(ENV_CAUSAL_DEPTH, raising=False)

    # 5. max_tokens=0 early return reports depth_candidates=[4] and draft_width=4 on M1-M4.
    res_zero, _, _ = run(sampler=SamplerConfig(temperature=1.0), smode=False, max_tokens=0)
    assert res_zero.extra["depth_candidates"] == [4]
    assert res_zero.extra["draft_width"] == 4

    # 6. Explicit overrides are always honored on M1-M4.
    monkeypatch.setenv(ENV_DRAFT_WIDTH, "8")
    res_w8, ad_w8, _ = run(sampler=SamplerConfig(temperature=0.0), smode=False)
    assert ad_w8.verified_widths and all(w == 8 for w in ad_w8.verified_widths)
    assert res_w8.extra["depth_candidates"] == [8]
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)

    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4,8")
    res_c48, _, _ = run(sampler=SamplerConfig(temperature=0.0), smode=False)
    assert res_c48.extra["depth_candidates"] == [4, 8]
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)

    monkeypatch.setenv(ENV_ADAPTIVE_WIDTH, "1")
    res_adapt, _, _ = run(sampler=SamplerConfig(temperature=0.0), smode=False)
    assert res_adapt.extra["depth_candidates"] == [4, 6, 8]
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)

    # --- M5+ (NAX available) behavior remains 100% unchanged ---
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)

    res_m5_ll_s, _, _ = run(
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20), smode=False
    )
    assert res_m5_ll_s.extra["depth_candidates"] == [4, 8]

    res_m5_ll_g, ad_m5_ll_g, _ = run(sampler=SamplerConfig(temperature=0.0), smode=False)
    assert ad_m5_ll_g.verified_widths and all(w == 8 for w in ad_m5_ll_g.verified_widths)
    assert res_m5_ll_g.extra["depth_candidates"] == [8]

    res_m5_sm_g, _, _ = run(sampler=SamplerConfig(temperature=0.0), smode=True)
    assert res_m5_sm_g.extra["depth_candidates"] == [4, 8]


def test_health_smode_runtime_reports_m4_on_non_nax_before_first_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_width_env(monkeypatch)
    fake_state = SimpleNamespace(
        args=SimpleNamespace(
            speculation="auto",
            generation_mode="mtp",
            load_mtp=True,
            model="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
            ngram_table="ssd",
        ),
        runtime=SimpleNamespace(
            mtp_enabled=True,
            backend_id="qwen4_exp",
            model_path="/tmp/fake-qwen4",
            model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
            block_drafter=SimpleNamespace(spec=SimpleNamespace(block_size=8)),
        ),
        model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
        compute_mode=ComputeMode.LOSSLESS,
        memory_budget_bytes=36 * GIB,
        block_drafter_active=True,
    )

    # M1-M4 before first request: depth_candidates=[4], active_block_width=4 -> HUD shows M=4.
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    payload_non_nax = openai_mod._build_smode_runtime_payload(
        fake_state, resolved_mode=ComputeMode.LOSSLESS, include_last_request_cache=False
    )
    assert payload_non_nax["speculation_active"] == "block-drafter"
    assert payload_non_nax["block_size"] == 8
    assert payload_non_nax["depth_candidates"] == [4]
    assert payload_non_nax["active_block_width"] == 4

    # Explicit env override on M1-M4 is reflected honestly in /health.
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4,8")
    payload_ov = openai_mod._build_smode_runtime_payload(
        fake_state, resolved_mode=ComputeMode.LOSSLESS, include_last_request_cache=False
    )
    assert payload_ov["depth_candidates"] == [4, 8]
    assert payload_ov["active_block_width"] is None
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)

    # M5+ before first request: unchanged Adaptive [4, 8].
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    payload_nax = openai_mod._build_smode_runtime_payload(
        fake_state, resolved_mode=ComputeMode.LOSSLESS, include_last_request_cache=False
    )
    assert payload_nax["depth_candidates"] == [4, 8]
    assert payload_nax["active_block_width"] is None


def test_inkling_adaptive_tree_budget_hw_cap_and_nax_plumbing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Inkling AdaptiveTreeBudget caps non-NAX at hw_cap=8 vs hw_cap=16 on NAX.
    assert max_tree_width_for_context(context_len=1024, max_width=16, nax=False) == 8
    assert max_tree_width_for_context(context_len=1024, max_width=16, nax=True) == 16
    b_non = AdaptiveTreeBudget(max_width=16, nax=False)
    b_nax = AdaptiveTreeBudget(max_width=16, nax=True)
    assert b_non.nax is False and b_nax.nax is True

    # _maybe_attach_inkling_dflash2 forwards nax flag to attach_fn / DFlash2Bridge.attach_from_dir.
    pack = tmp_path / "Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed"
    drafter_dir = pack / "drafter"
    drafter_dir.mkdir(parents=True)
    (drafter_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2304,
                "num_hidden_layers": 5,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 144,
                "intermediate_size": 6144,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "sliding_window": 2048,
                "vocab_size": 201024,
                "is_causal": False,
                "dflash_config": {
                    "block_size": 8,
                    "conv_group_size": 16,
                    "conv_kernel_size": 2,
                    "final_logit_softcapping": 30.0,
                    "mask_token_id": 200056,
                    "selector_rank": 256,
                    "selector_softcap_mode": "after_correction",
                    "selector_top_k": 16,
                    "target_layer_ids": [5, 23, 41, 48],
                },
            }
        ),
        encoding="utf-8",
    )
    (drafter_dir / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")

    seen_nax: list[bool] = []

    def fake_attach(_tcfg, _path, *, nax: bool = False, **_kw):
        seen_nax.append(bool(nax))
        return SimpleNamespace(drafter=SimpleNamespace(quant_bits=None, draft_unembed=None))

    bridge, status = _maybe_attach_inkling_dflash2(
        pack,
        {"hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024},
        target_unembed=None,
        nax=nax_detect.nax_available(),
        allow_hf_cache=False,
        attach_fn=fake_attach,
    )
    assert bridge is not None
    assert status["enabled"] is True
    assert status["reason"] == "lossless_default_dflash2"
    assert seen_nax == [False]

    # family_settings.smode_env_stamp covers qwen4_moe_text identically to qwen4_moe.
    st_non = fs.smode_env_stamp("qwen4_moe_text", compute_mode="smode_std", capabilities=(), env={})
    st_nax = fs.smode_env_stamp(
        "qwen4_moe_text",
        compute_mode="smode_std",
        capabilities=(fs.TENSOR_UNIT_GPU,),
        env={},
    )
    assert st_non["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4"
    assert st_nax["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4,8"
