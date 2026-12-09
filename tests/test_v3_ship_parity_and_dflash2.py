# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for V3 M1-M5 parity fixes, Lossless DFlash2 default, and RAM tiers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import cli, default_models, generation as gen, memory_plan, model_updates, nax_detect
from mtplx.backends import descriptors, family_settings
from mtplx.block_draft import serve_loop
from mtplx.commands import public as public_cmd
from mtplx.engine import cohort_qwen35, sites, sites_qwen35
from mtplx.engine.contracts import ComputeMode
from mtplx.kernels import moe_persistent_m27 as m27
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as openai_mod
from mtplx.smode import profile as smode_profile


# ---------------------------------------------------------------------------
# Block 1: M1-M5 Parity Fixes (A, C, D, E, F) + 27B S-Mode W4A8 Fence
# ---------------------------------------------------------------------------


def test_qwen35_verify_and_cohort_sites_pass_settle_copies_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_site_for(rt, attr, name, **kwargs):
        calls.append({"attr": attr, "name": name, **kwargs})
        return SimpleNamespace(name=name, settle_copies=kwargs.get("settle_copies"))

    monkeypatch.setattr(sites, "site_for", fake_site_for)
    import mlx.core as mx

    fake_rt = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                args=SimpleNamespace(hidden_size=5120, intermediate_size=17408),
                model=SimpleNamespace(norm=SimpleNamespace(weight=SimpleNamespace(dtype=mx.bfloat16))),
            )
        )
    )

    s_moe = sites_qwen35.verify_site(fake_rt, dense=False)
    s_dense = sites_qwen35.verify_site(fake_rt, dense=True)
    s_cohort = cohort_qwen35._site(fake_rt, "verify")

    assert s_moe.settle_copies is True
    assert s_dense.settle_copies is True
    assert s_cohort.settle_copies is True
    assert [c["settle_copies"] for c in calls] == [True, True, True]


def test_release_workflow_downloads_both_macos14_and_macos15_wheels() -> None:
    yml = (Path(__file__).resolve().parents[1] / ".github/workflows/release.yml").read_text(
        encoding="utf-8"
    )
    assert 'mtplx-${TAG#v}-cp3*-cp3*-macosx_14_0_arm64.whl' in yml
    assert 'mtplx-${TAG#v}-cp3*-cp3*-macosx_15_0_arm64.whl' in yml
    assert 'mtplx-${TAG#v}.tar.gz' in yml


def test_smode_profile_forces_simd_header_on_non_nax_macs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensor_guard = (
        "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)"
    )

    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    hdr_non_nax = smode_profile.load_v3_common_header(force_simd=False)
    assert tensor_guard not in hdr_non_nax
    assert "#if 0" in hdr_non_nax

    k_hdr_non_nax, _body = smode_profile.extract_v3_metal_kernel(
        "mtplx_smode_w4a8_prefill.metal",
        "mtplx_smode_w4a8_prefill",
        force_simd=False,
    )
    assert tensor_guard not in k_hdr_non_nax

    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    hdr_nax = smode_profile.load_v3_common_header(force_simd=False)
    assert tensor_guard in hdr_nax

    hdr_forced = smode_profile.load_v3_common_header(force_simd=True)
    assert tensor_guard not in hdr_forced


def test_moe_stream_weight_hint_gated_on_nax_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(m27.STREAM_HINT_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert m27.stream_weight_hint_enabled() is False
    assert "__builtin_nontemporal_load" not in m27.stream_load_metal_header()

    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    assert m27.stream_weight_hint_enabled() is True
    assert "__builtin_nontemporal_load" in m27.stream_load_metal_header()

    monkeypatch.setenv(m27.STREAM_HINT_ENV, "0")
    assert m27.stream_weight_hint_enabled() is False


def test_memory_plan_prices_block_drafter_weights_and_ring_kv(tmp_path: Path) -> None:
    gib = memory_plan.GIB
    qwen4_cfg = {"model_type": "qwen4_moe"}
    inkling_cfg = {"model_type": "inkling2_loop"}

    assert memory_plan.block_drafter_memory_bytes(qwen4_cfg, active=False) == 0
    assert memory_plan.block_drafter_memory_bytes(qwen4_cfg, active=True) == int(0.85 * gib)
    assert memory_plan.block_drafter_memory_bytes(inkling_cfg, active=True) == int(1.0 * gib)

    # Measured directory size + ring KV takes precedence over static fallback.
    bd_dir = tmp_path / "block_drafter"
    bd_dir.mkdir()
    (bd_dir / "model.safetensors").write_bytes(b"x" * 1024)
    measured = memory_plan.block_drafter_memory_bytes(qwen4_cfg, drafter_path=bd_dir, active=True)
    assert measured == 1024 + memory_plan.BLOCK_DRAFTER_RING_KV_BYTES

    # 36 GiB Mac with Qwen4-35B Bare weights (21 GiB): active drafter shrinks safe fit & bank.
    plan_no_bd = memory_plan.plan_memory(
        total_ram_bytes=36 * gib,
        model_weights_bytes=21 * gib,
        kv_bytes_per_token=32768,
        block_drafter_bytes=0,
    )
    plan_with_bd = memory_plan.plan_memory(
        total_ram_bytes=36 * gib,
        model_weights_bytes=21 * gib,
        kv_bytes_per_token=32768,
        block_drafter_bytes=int(0.85 * gib),
    )
    assert plan_with_bd.block_drafter_bytes == int(0.85 * gib)
    assert plan_with_bd.context_window_fit < plan_no_bd.context_window_fit
    assert plan_with_bd.bank_idle_max_bytes < plan_no_bd.bank_idle_max_bytes
    assert memory_plan.bank_dynamic_ceiling(plan_with_bd, 0) == plan_with_bd.bank_idle_max_bytes
    assert "block_drafter_bytes" not in plan_no_bd.to_dict()
    assert plan_with_bd.to_dict()["block_drafter_bytes"] == int(0.85 * gib)

    # Unified admission also prices block_drafter_bytes in projected peak.
    adm_no = memory_plan.plan_unified_admission(
        total_ram_bytes=36 * gib,
        model_profile={"model_type": "qwen4_moe", "model_weights_bytes": 21 * gib},
        context_len=8192,
        block_drafter_bytes=0,
    )
    adm_yes = memory_plan.plan_unified_admission(
        total_ram_bytes=36 * gib,
        model_profile={"model_type": "qwen4_moe", "model_weights_bytes": 21 * gib},
        context_len=8192,
        block_drafter_bytes=int(0.85 * gib),
    )
    assert adm_yes.total_projected_peak_bytes - adm_no.total_projected_peak_bytes == int(0.85 * gib)


def test_qwen38_27b_smode_w4a8_force_nax_is_fenced_off() -> None:
    st_27b = family_settings.smode_env_stamp(
        "qwen3_8",
        compute_mode="smode_std",
        capabilities=(family_settings.TENSOR_UNIT_GPU,),
        env={},
    )
    assert "MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX" not in st_27b
    assert family_settings.ENV_SMODE_DENSE_W4A8 not in st_27b

    st_35b = family_settings.smode_env_stamp(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(family_settings.TENSOR_UNIT_GPU,),
        env={},
    )
    assert st_35b["MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX"] == "1"


# ---------------------------------------------------------------------------
# Block 2: Lossless DFlash2 Default-ON, Zero S-Mode Leak, CLI Parity & Auto-Fetch
# ---------------------------------------------------------------------------


def _make_fake_bd_result() -> Any:
    return SimpleNamespace(
        tokens=[11, 12],
        text="ok",
        finish_reason="stop",
        prompt_tokens=4,
        generated_tokens=2,
        prefill_s=0.01,
        decode_s=0.02,
        total_s=0.03,
        rounds=4,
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
        native_propose_rounds=4,
        compiled_propose_rounds=0,
        eager_propose_rounds=0,
        native_verify_rounds=4,
        compiled_verify_rounds=0,
        eager_verify_rounds=0,
        extra={"fused_round_native_rounds": 4, "verify_width_counts": {"4": 4}},
        exactness_class="class_b_exact",
        vision_active=False,
        rope_delta=None,
        ttft_s=0.01,
        smode_receipt=None,
    )


def test_lossless_dflash2_default_on_m5_48gb_zero_smode_import_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import mtplx.block_draft as bd_pkg

    # Isolate smode import check by clearing mtplx.smode modules temporarily.
    saved_smode = {k: v for k, v in sys.modules.items() if k == "mtplx.smode" or k.startswith("mtplx.smode.")}
    for k in saved_smode:
        sys.modules.pop(k, None)

    try:
        model_dir = tmp_path / "Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        bd_dir = model_dir / "block_drafter"
        bd_dir.mkdir(parents=True)
        (bd_dir / "config.json").write_text("{}", encoding="utf-8")
        (bd_dir / "model.safetensors").write_bytes(b"fake-weights")
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8"
        )

        monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
        monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
        monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
        monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")

        calls: list[str] = []
        monkeypatch.setattr(
            bd_pkg,
            "resolve_block_drafter_path",
            lambda _mp: (calls.append("resolve"), bd_dir)[1],
        )
        monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace())
        monkeypatch.setattr(bd_pkg, "generate_block_draft", lambda *_a, **_kw: _make_fake_bd_result())

        rt_qwen4 = SimpleNamespace(
            model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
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

        # 1. M5 >=48 GB qwen4_moe in Lossless auto -> engages DFlash2 with ZERO mtplx.smode import!
        out = gen._maybe_generate_block_draft(rt_qwen4, [1, 2, 3, 4], smode_session=None, **common)
        assert out is not None
        assert calls == ["resolve"]
        assert not any(k == "mtplx.smode" or k.startswith("mtplx.smode.") for k in sys.modules)

        # 2. Explicit --speculation mtp overrides back to native MTP.
        calls.clear()
        assert (
            gen._maybe_generate_block_draft(
                rt_qwen4, [1, 2, 3, 4], smode_session=None, speculation_mode="mtp", **common
            )
            is None
        )
        assert calls == []

        # 3. 36 GB Mac falls back seamlessly to native MTP in Lossless auto.
        monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "36G")
        assert gen._maybe_generate_block_draft(rt_qwen4, [1, 2, 3, 4], smode_session=None, **common) is None
        assert calls == []

        # 4. Explicit --speculation block-drafter still works on 36 GB / non-NAX Macs.
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
        out_explicit = gen._maybe_generate_block_draft(
            rt_qwen4, [1, 2, 3, 4], smode_session=None, speculation_mode="block-drafter", **common
        )
        assert out_explicit is not None
        assert calls == ["resolve"]

        # 5. Non-allowlisted family (qwen4_exp Flash-Next) stays on native MTP in Lossless auto.
        calls.clear()
        monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
        monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "128G")
        rt_fn = SimpleNamespace(
            model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_exp")),
            tokenizer=rt_qwen4.tokenizer,
            contract=rt_qwen4.contract,
            mtp_enabled=True,
            model_path=str(model_dir),
            diagnostic_counters={},
        )
        assert gen._maybe_generate_block_draft(rt_fn, [1, 2, 3, 4], smode_session=None, **common) is None
        assert calls == []
    finally:
        sys.modules.update(saved_smode)


def test_cli_speculation_flag_parity_across_run_ask_chat_bench() -> None:
    parser = cli.build_parser()
    for argv in (
        ["ask", "hello", "--speculation", "mtp"],
        ["run", "hello", "--speculation", "mtp"],
        ["chat", "--prompt", "hello", "--speculation", "mtp"],
        ["bench", "run", "--speculation", "mtp"],
        ["serve", "--speculation", "mtp"],
        ["start", "--speculation", "mtp"],
    ):
        parsed = parser.parse_args(argv)
        assert parsed.speculation == "mtp", argv


def test_drafter_registry_and_weights_checked_hf_cache_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(serve_loop.BLOCK_DRAFTER_ENV, raising=False)
    reg = model_updates._OPTIONAL_DRAFTER_REGISTRY
    assert reg["qwen4_moe"].repo_id == "RadixArk/Qwen4-35B-A3B-Dflash2"
    assert reg["qwen4_moe"].default_in_lossless is True
    assert reg["qwen3_8"].repo_id == "incoai/Qwen3.8-27B-DFlash2"
    assert reg["qwen3_8"].default_in_lossless is False

    hub = tmp_path / "hub"
    # Config-only snapshot (no safetensors) MUST be rejected.
    bad_snap = hub / "models--RadixArk--Qwen4-35B-A3B-Dflash2" / "snapshots" / "cfg_only"
    bad_snap.mkdir(parents=True)
    (bad_snap / "config.json").write_text("{}", encoding="utf-8")

    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    assert serve_loop.resolve_block_drafter_path(pack, cache_roots=[hub]) is None

    # Complete snapshot with non-zero weights resolves cleanly.
    good_snap = hub / "models--RadixArk--Qwen4-35B-A3B-Dflash2" / "snapshots" / "complete"
    good_snap.mkdir(parents=True)
    (good_snap / "config.json").write_text("{}", encoding="utf-8")
    (good_snap / "model.safetensors").write_bytes(b"real-weights")
    assert serve_loop.resolve_block_drafter_path(pack, cache_roots=[hub]) == good_snap.resolve()


def test_offline_safe_auto_fetch_falls_back_to_mtp_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_OFFLINE", raising=False)
    monkeypatch.setattr(
        model_updates,
        "optional_drafter_status",
        lambda *_a, **_kw: {
            "available": True,
            "installed": False,
            "default_in_lossless": True,
            "repo_id": "RadixArk/Qwen4-35B-A3B-Dflash2",
        },
    )

    def fail_network(*_a, **_kw):
        raise OSError("offline")

    monkeypatch.setattr(model_updates, "install_optional_drafter", fail_network)
    res = public_cmd._maybe_auto_fetch_optional_drafter(pack, emit_stderr_note=False)
    assert res is not None
    assert res["attempted"] is True
    assert res["installed"] is False
    assert res["fallback"] == "mtp"


# ---------------------------------------------------------------------------
# Block 3: Display Name, 8 GB M1/M2 Fallback & Calibration
# ---------------------------------------------------------------------------


def test_default_model_selection_labels_qwen4_and_inkling_truthfully() -> None:
    for hf_id, want in (
        ("Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed", "Qwen 4 35B-A3B Bare Speed"),
        ("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", "Qwen 4 35B-A3B Optimized Speed"),
        ("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality", "Qwen 4 35B-A3B Optimized Quality"),
        ("Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16", "Qwen 4 35B-A3B Bare Speed FP16"),
        ("Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed", "Inkling 2 Mini Bare Speed"),
    ):
        sel = default_models.DefaultModelSelection(
            model=hf_id,
            hf_model=hf_id,
            variant="fp16" if hf_id.endswith("-FP16") else "speed",
            precision="test",
            chip_generation="m5",
            chip="Apple M5 Max",
            reason="test",
            auto_selected=True,
        )
        assert sel.display_name == want


def test_calibration_disables_static_tune_on_qwen4_moe_and_inkling_and_pins_mtp() -> None:
    qwen4_pol = descriptors.tune_policy_for_model(
        inspection={"model_type": "qwen4_moe_text"}
    )
    assert qwen4_pol.supported is False

    inkling_pol = descriptors.tune_policy_for_model(
        inspection={"model_type": "inkling2_loop"}
    )
    assert inkling_pol.supported is False

    qwen38_pol = descriptors.tune_policy_for_model(
        model_ref="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    )
    assert qwen38_pol.supported is True

    sweep_src = (
        Path(__file__).resolve().parents[1] / "mtplx/benchmarks/runners/mtp_depth_sweep.py"
    ).read_text(encoding="utf-8")
    assert '"speculation_mode": "mtp"' in sweep_src
