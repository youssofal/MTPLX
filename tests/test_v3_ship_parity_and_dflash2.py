# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for V3 M1-M5 parity fixes, Lossless DFlash2 default, and RAM tiers."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import cli, default_models, generation as gen, memory_plan, model_updates, nax_detect
from mtplx.backends import descriptors, family_settings
from mtplx.block_draft import serve_loop
from mtplx.commands import public as public_cmd
from mtplx.drafter_choice import choose_drafter
from mtplx.engine import cohort_qwen35, sites, sites_qwen35
from mtplx.engine.contracts import ComputeMode
from mtplx.kernels import moe_persistent_m27 as m27
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as openai_mod
from mtplx.server.served_drafter import ServedDrafter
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
    assert "macosx_14_0_arm64.whl" in yml
    assert "find dist -name '*macosx_15_0_arm64.whl'" in yml
    assert "macOS 14 and 15 arm64 wheels" in yml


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


def test_qwen38_27b_smode_w4a8_force_nax_is_fenced_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for non_qwen4 in ("qwen3_8", "qwen3_5", "qwen3_5_moe", "inkling2_loop"):
        st_non = family_settings.smode_env_stamp(
            non_qwen4,
            compute_mode="smode_std",
            capabilities=(family_settings.TENSOR_UNIT_GPU,),
            env={},
        )
        assert "MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX" not in st_non
        assert family_settings.ENV_SMODE_DENSE_W4A8 not in st_non
        assert st_non["MTPLX_NAX_VERIFY_MIN_ROWS"] == "2"
        assert st_non["MTPLX_NAX_VERIFY_MAX_ROWS"] == "16"
        assert st_non["MTPLX_BLOCK_DRAFTER_COMPACT_HEAD"] == "1"
        assert st_non["MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP"] == "0"
        assert st_non["MTPLX_SMODE_Q4_VERIFY_PACKS"] == "0"

    st_35b = family_settings.smode_env_stamp(
        "qwen4_moe",
        compute_mode="smode_std",
        capabilities=(family_settings.TENSOR_UNIT_GPU,),
        env={},
    )
    assert st_35b["MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX"] == "1"

    # P0-6: _served_family_env_stamp runs smode_env_stamp for non-Qwen4 S-Mode (e.g. qwen3_8)
    # while keeping W4A8 fenced off and leaving Lossless untouched.
    monkeypatch.setattr(openai_mod, "_served_model_family", lambda _a: "qwen3_8")
    monkeypatch.setattr(openai_mod, "_qwen4_tensor_unit_gpu", lambda: True)
    monkeypatch.setattr(openai_mod, "_qwen4_dual_die_high_ram_gpu", lambda: False)
    args_smode = SimpleNamespace(
        model="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        s_mode="standard",
        attention_quant="auto",
        load_mtp=True,
    )
    monkeypatch.setattr(
        openai_mod, "_resolve_server_compute_mode", lambda _a: ComputeMode.SMODE_STANDARD
    )
    stamped_27b = openai_mod._served_family_env_stamp(args_smode)
    assert stamped_27b["MTPLX_NAX_VERIFY_MIN_ROWS"] == "2"
    assert stamped_27b["MTPLX_NAX_VERIFY_MAX_ROWS"] == "16"
    assert stamped_27b["MTPLX_SMODE_Q4_VERIFY_PACKS"] == "0"
    assert stamped_27b["MTPLX_BLOCK_DRAFTER_COMPACT_HEAD"] == "1"
    assert stamped_27b["MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP"] == "0"
    assert "MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX" not in stamped_27b
    assert family_settings.ENV_SMODE_DENSE_W4A8 not in stamped_27b

    monkeypatch.setattr(
        openai_mod, "_resolve_server_compute_mode", lambda _a: ComputeMode.LOSSLESS
    )
    stamped_27b_lossless = openai_mod._served_family_env_stamp(args_smode)
    assert "MTPLX_SMODE_Q4_VERIFY_PACKS" not in stamped_27b_lossless
    assert "MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP" not in stamped_27b_lossless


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

        # 1. Eligible Apple Silicon (>=36 GB) qwen4_moe in Lossless auto -> engages DFlash2 with ZERO mtplx.smode import!
        out = gen._maybe_generate_block_draft(rt_qwen4, [1, 2, 3, 4], smode_session=None, **common)
        assert out is not None
        assert calls == ["resolve"]
        assert not any(k == "mtplx.smode" or k.startswith("mtplx.smode.") for k in sys.modules)

        # 1b. M1-M4 (nax_available=False) at 36 GB also engages DFlash2 in Lossless auto.
        calls.clear()
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
        monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "36G")
        out_m4_36 = gen._maybe_generate_block_draft(rt_qwen4, [1, 2, 3, 4], smode_session=None, **common)
        assert out_m4_36 is not None
        assert calls == ["resolve"]

        # 2. Explicit --speculation mtp overrides back to native MTP.
        calls.clear()
        assert (
            gen._maybe_generate_block_draft(
                rt_qwen4, [1, 2, 3, 4], smode_session=None, speculation_mode="mtp", **common
            )
            is None
        )
        assert calls == []

        # 3. 32 GB Mac (below 36 GB qwen4_moe floor) falls back seamlessly to native MTP in Lossless auto.
        monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
        assert gen._maybe_generate_block_draft(rt_qwen4, [1, 2, 3, 4], smode_session=None, **common) is None
        assert calls == []

        # 4. Explicit --speculation block-drafter still works on 32 GB / non-NAX Macs.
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
    assert reg["qwen3_8"].repo_id == "incoai/Qwen3.8-27B-DFlash2"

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
    (good_snap / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    assert serve_loop.resolve_block_drafter_path(pack, cache_roots=[hub]) == good_snap.resolve()
    # A file that cannot be read as weights is not picked.
    (good_snap / "model.safetensors").write_bytes(b"cut short")
    assert serve_loop.resolve_block_drafter_path(pack, cache_roots=[hub]) is None


def test_offline_safe_auto_fetch_falls_back_to_mtp_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_OFFLINE", raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")
    monkeypatch.setattr(
        model_updates,
        "optional_drafter_status",
        lambda *_a, **_kw: {
            "available": True,
            "installed": False,
            "default_in_lossless": True,
            "family": "qwen4_moe",
            "repo_id": "RadixArk/Qwen4-35B-A3B-Dflash2",
        },
    )

    def fail_network(*_a, **_kw):
        raise OSError("offline")

    import mtplx.hf_loader as hf_loader

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_kw: ("sha", {}))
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


# ---------------------------------------------------------------------------
# Block 4: B1-B4 Blockers & P2 Cleanups
# ---------------------------------------------------------------------------


def test_b1_generate_ar_carries_decorator_stack_and_runs_on_counted_runtimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    from mtplx.kernels.launch_cuts import _REQUEST_CUTS

    # 1. Verify decorator stack sits on generate_ar and helpers stay bare.
    gen_path = Path(__file__).resolve().parents[1] / "mtplx/generation.py"
    tree = ast.parse(gen_path.read_text(encoding="utf-8"))
    by_name = {n.name: [ast.unparse(d) for d in n.decorator_list] for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert by_name["_default_lossless_block_drafter_family"] == []
    assert by_name["_maybe_generate_block_draft"] == []
    assert by_name["generate_ar"] == [
        "_with_prefill_context_tokens",
        "_with_inkling_attention_receipt",
        "_with_inkling_convolution_receipt",
        "counted_request",
    ]

    # 2. Helper works outside any counted scope on BOTH counted runtime kinds.
    assert _REQUEST_CUTS.get() is None
    rt_moe = SimpleNamespace(
        routed_moe_lane=True,
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
        tokenizer=SimpleNamespace(decode=lambda toks: "", eos_token_id=None, pad_token_id=None),
        mtp_enabled=True,
        backend_id="qwen4_moe",
        model_path=None,
        diagnostic_counters={},
    )
    rt_dense = SimpleNamespace(
        dense_verify_default=True,
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5")),
        tokenizer=SimpleNamespace(decode=lambda toks: "", eos_token_id=None, pad_token_id=None),
        mtp_enabled=True,
        backend_id="qwen3_next",
        model_path=None,
        diagnostic_counters={},
    )
    assert gen._default_lossless_block_drafter_family(rt_moe) is True
    assert gen._default_lossless_block_drafter_family(rt_dense) is False

    # 3. Full generate_ar call on pure CPU (max_tokens=0, mocked prefill) succeeds
    #    on both routed_moe_lane=True and dense_verify_default=True and attaches launch_cuts.
    fake_prompt_state = SimpleNamespace(
        trunk_cache=[],
        logits=None,
        prompt_eval_time_s=0.001,
        cached_tokens=0,
        cache_hit=False,
        suffix_tokens=4,
        cache_source="none",
        restore_mode="cold",
        cache_restore_time_s=0.0,
        ssd_cache_hit=False,
        ssd_cached_tokens=0,
        ssd_restore_s=0.0,
        ssd_suffix_tokens=0,
        cache_miss_reason=None,
        prefill_chunk_count=1,
        prefill_chunk_tokens=4,
    )
    monkeypatch.setattr(gen, "restore_or_prefill_prompt_state", lambda *_a, **_kw: fake_prompt_state)
    monkeypatch.setattr(gen, "_runtime_counter_snapshot", lambda _rt: {})
    monkeypatch.setattr(gen, "_snapshot_gdn_wide_recurrence", lambda: {})
    monkeypatch.setattr(gen, "_snapshot_site_dispatch_totals", lambda: {})

    for rt in (rt_moe, rt_dense):
        out = gen.generate_ar(
            rt,
            [1, 2, 3, 4],
            max_tokens=0,
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
            seed=0,
            stop_token_ids=set(),
        )
        assert out.tokens == []
        assert hasattr(out.stats, "launch_cuts")
        assert isinstance(out.stats.launch_cuts, dict)


def test_b3_drafter_memory_exclusion_resident_pricing_planner_replay_and_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import struct
    from mtplx.engine_session import model_weights_bytes

    gib = memory_plan.GIB

    # 1. model_weights_bytes excludes block_drafter/ and drafter/ (and hidden staging)
    #    while preserving mtp/weights.safetensors.
    pack = tmp_path / "Qwen4-35B-A3B-MTPLX-Bare-Speed"
    (pack / "mtp").mkdir(parents=True)
    (pack / "block_drafter").mkdir()
    (pack / "drafter").mkdir()
    (pack / ".block_drafter.staging").mkdir()
    (pack / "model.safetensors").write_bytes(b"a" * 2048)
    (pack / "mtp" / "weights.safetensors").write_bytes(b"b" * 512)
    (pack / "block_drafter" / "model.safetensors").write_bytes(b"c" * 99999)
    (pack / "drafter" / "model.safetensors").write_bytes(b"d" * 88888)
    (pack / ".block_drafter.staging" / "model.safetensors").write_bytes(b"e" * 77777)
    assert model_weights_bytes(pack) == 2560

    # 2. qwen3_5 64L + MTP maps to qwen3_8 default (1.25 GiB) and BF16 safetensors
    #    header estimates 4-bit resident bytes (NOT raw 3.58 GiB BF16 disk size).
    q27_cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 64,
            "mtp_num_hidden_layers": 1,
        },
    }
    assert memory_plan.block_drafter_memory_bytes(q27_cfg, active=True) == int(1.25 * gib)

    # Synthetic BF16 safetensors header using real DFlash2DraftModel config fields
    # (all three drafters declare architectures=["DFlash2DraftModel"]; Qwen families
    # must stay 4-bit while Inkling stays 8-bit).
    bf16_dir = tmp_path / "q27_bf16_drafter"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "model_type": "qwen3",
                "hidden_size": 5120,
                "num_hidden_layers": 5,
                "block_size": 8,
                "torch_dtype": "bfloat16",
                "dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    # 5 layers x [5120, 17408] x 3 proj + fc [5120, 25600] ~ 1.47B params = 2.94 GiB BF16
    hdr = {
        "fc.weight": {"dtype": "BF16", "shape": [5120, 25600], "data_offsets": [0, 5120 * 25600 * 2]},
        "layers.0.mlp.up_proj.weight": {
            "dtype": "BF16",
            "shape": [17408, 5120],
            "data_offsets": [0, 17408 * 5120 * 2],
        },
    }
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    (bf16_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_BITS", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_DFLASH2_BITS", raising=False)
    est_27b = memory_plan.block_drafter_memory_bytes(q27_cfg, drafter_path=bf16_dir, active=True)
    raw_27b = (5120 * 25600 + 17408 * 5120) * 2
    assert est_27b < raw_27b // 2, f"Expected 4-bit estimate << BF16 raw bytes, got {est_27b} vs {raw_27b}"
    est_q4 = memory_plan.block_drafter_memory_bytes(
        {"model_type": "qwen4_moe"}, drafter_path=bf16_dir, active=True
    )
    assert est_q4 == est_27b
    est_inkling = memory_plan.block_drafter_memory_bytes(
        {"model_type": "inkling2_loop"}, drafter_path=bf16_dir, active=True
    )
    assert est_inkling > est_27b and est_inkling > raw_27b // 2
    # Loaded resident bytes override folder estimate directly.
    assert memory_plan.block_drafter_memory_bytes(
        q27_cfg, drafter_path=bf16_dir, loaded_weights_bytes=500_000_000, active=True
    ) == 500_000_000 + memory_plan.BLOCK_DRAFTER_RING_KV_BYTES

    # 3. Planner replay matching exact target context windows across 36/48/64 GB Macs (local packs if present).
    home_models = Path.home() / ".mtplx" / "models"
    q_bare = home_models / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    q_opts = home_models / "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    q_optq = home_models / "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    q27 = home_models / "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed"
    ring = memory_plan.BLOCK_DRAFTER_RING_KV_BYTES
    d_q4 = 790_326_352
    if all(d.is_dir() for d in (q_bare, q_opts, q_optq, q27)):
        def _replay(pack_dir: Path, ram_gib: int, bd: int) -> memory_plan.MemoryPlan:
            cfg = json.loads((pack_dir / "config.json").read_text(encoding="utf-8"))
            w = model_weights_bytes(pack_dir)
            assert w is not None and w > 0
            return memory_plan.plan_memory(
                total_ram_bytes=ram_gib * gib,
                model_weights_bytes=w,
                kv_bytes_per_token=memory_plan.dense_kv_bytes_per_token_from_config(cfg) or 65536,
                aux_bytes_per_token=memory_plan.qsa_aux_bytes_per_token_from_config(cfg),
                mtp_history_bytes_per_token=memory_plan.mtp_history_bytes_per_token_from_config(cfg),
                prefill_transient_bytes_per_token=0,
                model_max_context=int((cfg.get("text_config") or cfg).get("max_position_embeddings") or 262144),
                block_drafter_bytes=bd,
            )

        p_bare_36 = _replay(q_bare, 36, 0)
        assert p_bare_36.model_fits is True
        assert p_bare_36.context_window_fit >= 61_440
        p_bare_36_bd = _replay(q_bare, 36, d_q4 + ring)
        assert p_bare_36_bd.model_fits is True
        assert p_bare_36_bd.context_window_fit >= 32_768
        p_opts_48 = _replay(q_opts, 48, d_q4 + ring)
        assert p_opts_48.model_fits is True
        assert p_opts_48.context_window_fit >= 262_144
        assert _replay(q_optq, 64, d_q4 + ring).context_window_fit == 253_952
        p27_36 = _replay(q27, 36, int(1.25 * gib))
        assert p27_36.model_fits is True
        assert p27_36.context_window_fit == 36_864

    # 4. Auto-fetch is gated by family RAM floors (all Apple Silicon M1-M5+ >=36 GB for qwen4_moe).
    q4_pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    q4_pack.mkdir()
    (q4_pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    install_calls: list[str] = []
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_OFFLINE", raising=False)
    monkeypatch.setattr(
        model_updates,
        "optional_drafter_status",
        lambda *_a, **_kw: {
            "available": True,
            "installed": False,
            "default_in_lossless": True,
            "family": "qwen4_moe",
            "repo_id": "RadixArk/Qwen4-35B-A3B-Dflash2",
        },
    )
    import mtplx.hf_loader as hf_loader

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_kw: ("sha", {}))
    monkeypatch.setattr(
        model_updates,
        "install_optional_drafter",
        lambda target, **_kw: (install_calls.append(target), {"drafter_repo_id": "RadixArk/Qwen4-35B-A3B-Dflash2"})[1],
    )
    # 32 GB Mac (below 36 GB qwen4_moe floor) -> skipped
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
    res_32 = public_cmd._maybe_auto_fetch_optional_drafter(q4_pack, emit_stderr_note=False)
    assert res_32 is not None and res_32["attempted"] is False and "36 GB" in res_32["skipped_reason"]
    assert install_calls == []
    # M1-M4 (nax_available=False) at 36 GB -> fetches
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "36G")
    res_m4 = public_cmd._maybe_auto_fetch_optional_drafter(q4_pack, emit_stderr_note=False)
    assert res_m4 is not None and res_m4.get("installed") is True
    assert len(install_calls) == 1
    # M5 >= 36 GB -> fetches
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")
    res_m5 = public_cmd._maybe_auto_fetch_optional_drafter(q4_pack, emit_stderr_note=False)
    assert res_m5 is not None and res_m5.get("installed") is True
    assert len(install_calls) == 2

    # 5. CLI start --no-drafter & --speculation parse and forward through _quickstart_resolve_model.
    parser = cli.build_parser()
    start_parsed = parser.parse_args(["start", "--no-drafter", "--speculation", "mtp"])
    assert start_parsed.no_drafter is True
    assert start_parsed.speculation == "mtp"
    serve_parsed = parser.parse_args(["serve", "--no-drafter", "--speculation", "mtp"])
    assert serve_parsed.no_drafter is True

    captured_fetch: dict[str, Any] = {}
    resolve_calls = {"n": 0}

    def fake_resolve(_ref, **_kw):
        resolve_calls["n"] += 1
        if resolve_calls["n"] == 1:
            return None, {"error": "model is not available locally"}
        return str(q4_pack), None

    monkeypatch.setattr(public_cmd, "_resolve_runtime_model_path", fake_resolve)
    monkeypatch.setattr(
        public_cmd,
        "inspect_model",
        lambda _ref: SimpleNamespace(to_dict=lambda: {"compatibility": {"can_run": True}}),
    )
    import mtplx.hf_loader as hf_loader_mod

    monkeypatch.setattr(hf_loader_mod, "pull_model", lambda *_a, **_kw: {"path": str(q4_pack)})
    monkeypatch.setattr(
        public_cmd,
        "_maybe_auto_fetch_optional_drafter",
        lambda path, **kw: captured_fetch.update({"path": path, **kw}) or None,
    )
    public_cmd._quickstart_resolve_model(
        "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
        cache_dir=None,
        download=True,
        speculation="mtp",
        no_drafter=True,
    )
    assert captured_fetch["speculation"] == "mtp"
    assert captured_fetch["no_drafter"] is True

    # 6. Scheduler ModelMemoryProfile receives plan.block_drafter_bytes.
    captured_profile: list[Any] = []
    import mtplx.batching.v3_scheduler as v3_sched_mod

    monkeypatch.setattr(
        v3_sched_mod.V3ServerSchedulerAdapter,
        "from_memory_plan",
        classmethod(lambda cls, **kw: (captured_profile.append(kw["model_profile"]), SimpleNamespace())[1]),
    )
    fake_state = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        runtime=SimpleNamespace(mtp_enabled=True, model=None),
        memory_plan=SimpleNamespace(model_weights_bytes=22 * gib, block_drafter_bytes=int(0.85 * gib)),
        context_window=32768,
        args=SimpleNamespace(max_active_requests=None, verify_core="native_v3"),
        model_id="qwen4",
        model_scheduler=None,
    )
    openai_mod._init_v3_scheduler_adapter(fake_state, ram_bytes=64 * gib)
    assert len(captured_profile) == 1
    assert captured_profile[0].block_drafter_bytes == int(0.85 * gib)


def test_b4_all_three_drafters_pinned_to_apache_revisions_and_plumbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mtplx.hf_loader as hf_loader_mod

    expected = {
        "qwen4_moe": ("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"),
        "inkling2_loop": ("incoai/Inkling-2-Mini-DFlash2", "4f9088ea66c21f2b99ed657d1941c306b03e84d2"),
        "qwen3_8": ("incoai/Qwen3.8-27B-DFlash2", "015e795645c74b1a0eeef3b570031fb62e769bc5"),
    }
    for fam, (repo_id, sha) in expected.items():
        spec = model_updates._OPTIONAL_DRAFTER_REGISTRY[fam]
        assert spec.repo_id == repo_id
        assert spec.revision == sha
        assert hf_loader_mod._is_commit_sha(spec.revision)

    # Verify install_optional_drafter forwards spec.revision -> pull_optional_component
    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    dry = model_updates.install_optional_drafter(str(pack), manifest=None, dry_run=True)
    assert dry["revision"] == expected["qwen4_moe"][1]

    seen_pull: dict[str, Any] = {}

    def fake_pull_component(repo_id, *, destination, revision=None, **_kw):
        seen_pull.update({"repo_id": repo_id, "destination": destination, "revision": revision})
        return {"repo_id": repo_id, "path": str(destination), "resolved_sha": revision, "size_bytes": 123}

    monkeypatch.setattr(model_updates, "pull_optional_component", fake_pull_component)
    res = model_updates.install_optional_drafter(str(pack), manifest=None, dry_run=False)
    assert seen_pull["repo_id"] == expected["qwen4_moe"][0]
    assert seen_pull["revision"] == expected["qwen4_moe"][1]
    assert res["revision"] == expected["qwen4_moe"][1]

    # Verify pull_optional_component itself forwards revision into snapshot query and downloader.
    seen_hf: dict[str, Any] = {}
    dest = pack / "block_drafter"

    _fake_hdr = json.dumps(
        {"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    _fake_wt = struct.pack("<Q", len(_fake_hdr)) + _fake_hdr + b"1234"

    def fake_query(repo_id, *, revision=None):
        seen_hf["query_revision"] = revision
        return revision, {
            "config.json": {"size": 2, "blob_id": "b1"},
            "model.safetensors": {"size": len(_fake_wt), "blob_id": "b2"},
        }

    def fake_dl_snapshot(*, repo_id, revision, destination, **_kw):
        seen_hf["dl_revision"] = revision
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text("{}", encoding="utf-8")
        (destination / "model.safetensors").write_bytes(_fake_wt)
        return destination, 2 + len(_fake_wt)

    monkeypatch.setattr(hf_loader_mod, "_query_repo_snapshot", fake_query)
    monkeypatch.setattr(hf_loader_mod, "_download_snapshot_with_structured_progress", fake_dl_snapshot)
    monkeypatch.setattr(hf_loader_mod, "_verify_staged_manifest_files", lambda *_a, **_kw: None)
    hf_loader_mod.pull_optional_component(
        expected["qwen4_moe"][0],
        destination=dest,
        revision=expected["qwen4_moe"][1],
        headroom_bytes=0,
    )
    assert seen_hf["query_revision"] == expected["qwen4_moe"][1]
    assert seen_hf["dl_revision"] == expected["qwen4_moe"][1]


def test_p2_qwen38_heuristic_health_hint_simd_tag_and_verify_declines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Tightened qwen3_8 heuristic rejects Qwen 3.6 27B and Bonsai 27B, accepts Qwen 3.8 27B.
    q36 = tmp_path / "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed-V2"
    q36.mkdir()
    (q36 / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "mtp_num_hidden_layers": 1}}),
        encoding="utf-8",
    )
    bonsai = tmp_path / "Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed"
    bonsai.mkdir()
    (bonsai / "config.json").write_text(
        json.dumps({"model_type": "prism_hadamard_qwen35", "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "mtp_num_hidden_layers": 1}}),
        encoding="utf-8",
    )
    (bonsai / "mtplx_runtime.json").write_text(json.dumps({"model_family": "qwen3_8"}), encoding="utf-8")
    q38 = tmp_path / "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed"
    q38.mkdir()
    (q38 / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "mtp_num_hidden_layers": 1}}),
        encoding="utf-8",
    )
    q38_9b = tmp_path / "Youssofal--Qwen3.8-9B-MTPLX-Optimized-Speed"
    q38_9b.mkdir()
    (q38_9b / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 32, "mtp_num_hidden_layers": 1}}),
        encoding="utf-8",
    )
    (q38_9b / "mtplx_runtime.json").write_text(json.dumps({"model_family": "qwen3_8"}), encoding="utf-8")
    flash_labeled = tmp_path / "Youssofal--Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
    flash_labeled.mkdir()
    (flash_labeled / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text", "num_hidden_layers": 48}}),
        encoding="utf-8",
    )
    (flash_labeled / "mtplx_runtime.json").write_text(json.dumps({"model_family": "qwen3_8"}), encoding="utf-8")
    assert model_updates._detect_optional_drafter_family(q36) is None
    assert serve_loop._block_drafter_family_for_model_dir(q36) is None
    assert model_updates._detect_optional_drafter_family(bonsai) is None
    assert serve_loop._block_drafter_family_for_model_dir(bonsai) is None
    assert model_updates._detect_optional_drafter_family(q38_9b) is None
    assert serve_loop._block_drafter_family_for_model_dir(q38_9b) is None
    assert model_updates._detect_optional_drafter_family(flash_labeled) is None
    assert serve_loop._block_drafter_family_for_model_dir(flash_labeled) is None
    assert model_updates._detect_optional_drafter_family(q38) == "qwen3_8"
    assert serve_loop._block_drafter_family_for_model_dir(q38) == "qwen3_8"

    # 2. Deduplicated repo IDs come from model_updates.
    assert serve_loop._registered_block_drafter_repos("qwen4_moe") == ("RadixArk/Qwen4-35B-A3B-Dflash2",)
    assert serve_loop._registered_block_drafter_repos("qwen3_8") == ("incoai/Qwen3.8-27B-DFlash2",)

    # 3. /health names the drafter that should run, the one that does, and how to get it.
    q4_pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    q4_pack.mkdir()
    (q4_pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")
    monkeypatch.setattr(serve_loop, "resolve_block_drafter_path", lambda _mp: None)
    state_missing = SimpleNamespace(
        args=SimpleNamespace(speculation="auto", generation_mode="mtp", load_mtp=True, model="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed", ngram_table="ssd"),
        runtime=SimpleNamespace(mtp_enabled=True, backend_id="qwen4_exp", model_path=str(q4_pack), model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe"))),
        model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
        compute_mode=ComputeMode.LOSSLESS,
        memory_budget_bytes=64 * memory_plan.GIB,
        block_drafter_active=False,
    )
    smode_rt = openai_mod._build_smode_runtime_payload(state_missing, resolved_mode=ComputeMode.LOSSLESS)
    assert smode_rt["speculation_active"] == "mtp"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    served = ServedDrafter(choose_drafter("qwen4_moe"), q4_pack)
    served.look()
    report = served.report(smode_rt["speculation_active"])
    assert (report["wanted"], report["using"]) == ("block-drafter", "mtp")
    assert "mtplx models --install-drafter" in report["note"]

    # 4. S-Mode M1-M4 pipeline names end in _simd (mocking mx.fast.metal_kernel, ZERO Metal compilation).
    import mlx.core as mx
    from mtplx.smode import prefill_w4a8

    recorded_names: list[str] = []
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda *, name, **_kw: (recorded_names.append(name), name)[1])
    prefill_w4a8.reset_prefill_w4a8_caches()
    try:
        prefill_w4a8._quant_act_int8_kernel(force_simd=False)
        prefill_w4a8._w4a8_prefill_kernel(force_simd=False)
        prefill_w4a8._w4a8_splitk_reduce_kernel(force_simd=False)
        prefill_w4a8._moe_w4a8_prefill_kernel(64, 4, 8, force_simd=False)
        assert len(recorded_names) == 4
        assert all(name.endswith("_simd") for name in recorded_names), recorded_names
    finally:
        prefill_w4a8.reset_prefill_w4a8_caches()

    # 5. All 4 compiled-verify skip branches in serve_loop record explicit decline counters.
    adapter = object.__new__(serve_loop.BlockDraftTargetAdapter)
    adapter._compiled_enabled = True
    adapter.verify_decline_reasons = {}
    adapter.verify_site_lifecycle = {}
    adapter.text_model = SimpleNamespace()
    adapter.vision_splice = None

    # Skip 1: tiered_rot_kv_adapters
    adapter.smode_session = SimpleNamespace(tiered_kv_adapters=[object()])
    adapter.is_widened = False
    adapter.rope_delta = None
    adapter.block_size = 8
    adapter._setup_compiled_verify(reserve_tokens=64)
    assert adapter.verify_decline_reasons["block_draft_verify_tiered_rot_kv_eager"] == 1

    # Skip 2: dense vision unsplit attention
    adapter.smode_session = None
    adapter.is_widened = False
    adapter.rope_delta = 3
    monkeypatch.setattr(serve_loop, "_split_full_attention_installed", lambda _m: False)
    adapter._setup_compiled_verify(reserve_tokens=64)
    assert adapter.verify_decline_reasons["block_draft_verify_dense_vision_unsplit_attention_eager"] == 1

    # Skip 3: Qwen4 vision not compiled-admitted
    adapter.is_widened = True
    adapter.rope_delta = 3
    monkeypatch.setattr(serve_loop, "_qwen4_vision_compiled_admitted", lambda *_a: False)
    adapter._setup_compiled_verify(reserve_tokens=64)
    assert adapter.verify_decline_reasons["block_draft_verify_qwen4_vision_compiled_not_admitted"] == 1

    # Skip 4: Qwen4 wide block exceeds verify_route_max_rows
    adapter.rope_delta = None
    adapter.block_size = 999
    adapter._setup_compiled_verify(reserve_tokens=64)
    assert adapter.verify_decline_reasons["block_draft_verify_qwen4_verify_width_exceeds_route_max"] == 1


def test_n3_nested_inkling_projection_receipt_reuses_outer_scope() -> None:
    """N3: Nested Inkling receipt wrappers (generate_mtpk -> generate_ar) preserve inkling_projections."""
    from mtplx.models.inkling.head import note_route

    @gen._with_inkling_attention_receipt
    def inner_ar(rt, prompt_ids):
        note_route("projection", "selected")
        note_route("projection", "probe_no_fit")
        return SimpleNamespace(stats=SimpleNamespace())

    @gen._with_inkling_attention_receipt
    def outer_mtpk(rt, prompt_ids):
        return inner_ar(rt, prompt_ids)

    fake_rt = SimpleNamespace(
        backend_id="inkling2_loop",
        model_path=Path("/nonexistent"),
        model=SimpleNamespace(layers=[]),
    )
    out = outer_mtpk(fake_rt, [1, 2, 3])
    assert out.stats.inkling_projections == {"panel": 1, "probe_no_fit": 1}


def test_n4_mtp_prewarm_skips_using_default_lossless_block_drafter_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N4: _prewarm_qwen4_draft_for_state skips via _is_default_lossless_block_drafter_state even when family label is 'qwen4'."""
    from mtplx.server import openai as srv

    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    drafter = pack / "block_drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"]}), encoding="utf-8")
    (drafter / "model.safetensors").write_bytes(b"placeholder")

    runtime = SimpleNamespace(
        mtp_enabled=True,
        model_path=pack,
        config={"model_type": "qwen4_moe"},
        block_drafter=None,
        dflash2=None,
        dflash2_status=None,
        _mtplx_block_drafter_cache=None,
    )
    state = SimpleNamespace(
        runtime=runtime,
        args=SimpleNamespace(generation_mode="mtp", speculation="auto"),
        model_id="Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
        block_drafter_active=False,
        memory_budget_bytes=64 * memory_plan.GIB,
    )
    monkeypatch.setattr(srv, "_model_family_for_state", lambda _s: "qwen4")
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(serve_loop, "is_block_drafter_disabled_by_env", lambda: False)
    monkeypatch.setattr(serve_loop, "resolve_block_drafter_path", lambda _p: drafter)
    result = srv._prewarm_qwen4_draft_for_state(state)
    assert result == {"ran": False, "reason": "block_drafter_active"}


# ---------------------------------------------------------------------------
# Block 6: Headliner Defaults Surgical Fixes (P0-2/3/4/6 + P1-3/6/7 + CLI tidy)
# ---------------------------------------------------------------------------


def test_p1_3_flash_next_optimized_quality_in_turbo_defaults() -> None:
    from mtplx.profiles import FLASH_NEXT_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID

    assert FLASH_NEXT_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID in public_cmd._TURBO_DEFAULT_PUBLIC_MODEL_IDS


def test_p1_6_inkling_replay_sites_pass_settle_copies_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx.models.inkling.dflash2 import fast_verify as ink_fv, model as ink_d2_model
    from mtplx.models.inkling.fast import engine_site as ink_eng_site

    calls: list[dict[str, Any]] = []

    def fake_site_for(rt, attr, name, **kwargs):
        calls.append({"attr": attr, "name": name, "settle_copies": kwargs.get("settle_copies")})
        return SimpleNamespace(
            name=name,
            settle_copies=kwargs.get("settle_copies"),
            pin_before_each_recording=lambda _fn: None,
        )

    monkeypatch.setattr(sites, "site_for", fake_site_for)

    class _FakeDrafter:
        pass

    rt_fv = SimpleNamespace(model=SimpleNamespace(capture_ids=(5, 23, 41, 48)))
    s_fv = ink_fv.site(rt_fv)
    drafter = _FakeDrafter()
    s_d2 = ink_d2_model.draft_site(drafter)
    rt_step = SimpleNamespace()
    s_step = ink_eng_site.site(rt_step)

    assert s_fv.settle_copies is True
    assert s_d2.settle_copies is True
    assert s_step.settle_copies is True
    assert [c["settle_copies"] for c in calls] == [True, True, True]


def test_p1_7_gemma4_default_draft_depth_is_two() -> None:
    assert public_cmd._gemma4_pair_draft_block_size({}) == 2
    desc = descriptors.descriptor_for_backend_id("gemma4_assistant")
    assert desc.draft_semantics.default == 2


def test_p0_4_adaptive_4_8_drops_to_m4_on_low_accept_prose_and_keeps_m8_on_coding() -> None:
    import inspect
    from mtplx.block_draft import depth as bd_depth

    assert bd_depth.DEFAULT_PER_ROW_MS == pytest.approx(0.85)
    assert bd_depth.SETTLE_CYCLES == 6
    assert bd_depth.MIN_DWELL_ROUNDS == 8
    assert bd_depth.MIN_PROBE_SAMPLES == 2
    assert "0.90" in inspect.getsource(serve_loop.generate_block_draft)

    # Low-accept prose: with measured M=4 (13.3ms) vs M=8 (16.7ms) and ~1.5 accepted/rd,
    # controller drops to M=4 right after MIN_DWELL_ROUNDS=8 rounds.
    shared_prose = bd_depth.SharedDepthStats(base_m4_ms=16.0, per_row_ms=0.90, greedy=False)
    ctrl_prose = bd_depth.CausalDepthController(shared_prose, block_size=8, candidates=(4, 8))
    w0, _ = ctrl_prose.choose_width(context_tokens=4096, remaining_tokens=512, now_ms=0.0)
    assert w0 == 8
    t = 100.0
    for _ in range(10):
        ctrl_prose.observe(
            verify_width=8,
            accepted=1,
            round_ms=16.7,
            context_tokens=4096,
            record_cost=True,
            now_ms=t,
        )
        t += 20.0
    w_prose, _ = ctrl_prose.choose_width(context_tokens=4096, remaining_tokens=512, now_ms=t)
    assert w_prose == 4

    # High-accept coding: probes M=4 after SETTLE_CYCLES=6 / MIN_DWELL_ROUNDS=8,
    # then stays on M=8 (is_probe=False) once M=4's real cost (15.2ms vs 18.9ms) is known.
    shared_code = bd_depth.SharedDepthStats(base_m4_ms=16.0, per_row_ms=0.90, greedy=False)
    for idx in range(bd_depth.MIN_PROBE_SAMPLES):
        shared_code.costs.record(2, 4, 15.2, after_reject=False, now_ms=50.0 + idx * 10.0)
        shared_code.costs.record(2, 8, 18.9, after_reject=False, now_ms=55.0 + idx * 10.0)
    ctrl_code = bd_depth.CausalDepthController(shared_code, block_size=8, candidates=(4, 8))
    t = 100.0
    for _ in range(10):
        ctrl_code.observe(
            verify_width=8,
            accepted=4,
            round_ms=18.9,
            context_tokens=26000,
            record_cost=True,
            now_ms=t,
        )
        t += 20.0
    w_code, is_probe_code = ctrl_code.choose_width(
        context_tokens=26000, remaining_tokens=512, now_ms=t
    )
    assert (w_code, is_probe_code) == (8, False)


def test_cli_help_alignment_and_zero_em_dashes_in_start_and_serve_help() -> None:
    pub_help = cli._format_public_help()
    if "mtplx start claude-code" in pub_help:
        start_line = next(ln for ln in pub_help.splitlines() if "mtplx start --fresh" in ln)
        claude_line = next(ln for ln in pub_help.splitlines() if "mtplx start claude-code" in ln)
        codex_line = next(ln for ln in pub_help.splitlines() if "mtplx start codex" in ln)
        serve_line = next(ln for ln in pub_help.splitlines() if "mtplx serve --port 8000" in ln)
        col = start_line.index("Re-run")
        assert claude_line.index("Serve") == col
        assert codex_line.index("Serve") == col
        assert serve_line.index("API") == col

    assert "\u2014" not in cli._format_start_help()
    parser = cli.build_parser()
    for sub_name in ("start", "serve"):
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        sub_p = sub_actions[0].choices[sub_name]
        assert "\u2014" not in sub_p.format_help()


def test_server_runtime_env_overrides_all_speculation_modes_normalize_cleanly() -> None:
    from mtplx.profiles import normalize_runtime_env_overrides

    for spec in ("auto", "mtp", "block-drafter", "off"):
        args = SimpleNamespace(
            model="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
            speculation=spec,
            attention_quant="auto",
            ngram_table="ssd",
            _cli_flags=(),
        )
        overrides = openai_mod._server_runtime_env_overrides(args, {})
        normalized = normalize_runtime_env_overrides(overrides)
        assert set(normalized) == set(overrides)
        if spec == "mtp":
            assert normalized.get("MTPLX_INKLING_DFLASH2") == "off"
            assert normalized.get("MTPLX_BLOCK_DRAFTER") == "0"
