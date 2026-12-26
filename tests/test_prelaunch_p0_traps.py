"""Focused CPU unit tests for pre-launch P0/P1 trap fixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import launch_lane as ll
from mtplx.backends import descriptors
from mtplx.commands import public
from mtplx.engine.contracts import parse_compute_mode
from mtplx.model_catalog import catalog_model_with_id
from mtplx.server import openai as srv


def test_inkling_public_depth_ceiling_allows_4_through_7(tmp_path: Path) -> None:
    for ref in (
        "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        "inkling2-mini-optimized-speed",
    ):
        args = argparse.Namespace(model=ref, model_id=None, depth=5, cache_dir=None)
        assert public._public_depth_ceiling(args) == 7
        assert public._validate_public_depth(args) is None
        assert args.depth == 5

        args_max = argparse.Namespace(model=ref, model_id=None, depth=7, cache_dir=None)
        assert public._validate_public_depth(args_max) is None

        args_over = argparse.Namespace(model=ref, model_id=None, depth=8, cache_dir=None)
        assert public._validate_public_depth(args_over, printer=lambda _m: None) == 2

    renamed = tmp_path / "renamed_local_pack"
    renamed.mkdir()
    (renamed / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8"
    )
    args_renamed = argparse.Namespace(
        model=str(renamed), model_id=None, depth=5, cache_dir=None
    )
    assert public._public_depth_ceiling(args_renamed) == 7
    assert public._validate_public_depth(args_renamed) is None


def test_sampler_defaults_for_model_without_descriptor_and_renamed_folders(
    tmp_path: Path,
) -> None:
    inkling_expected = descriptors.INKLING_DESCRIPTOR.sampler_defaults.to_dict()
    gemma_expected = descriptors.GEMMA4_ASSISTANT_DESCRIPTOR.sampler_defaults.to_dict()
    laguna_expected = descriptors.LAGUNA_AR_DESCRIPTOR.sampler_defaults.to_dict()

    assert inkling_expected == {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
    assert gemma_expected == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert laguna_expected == {"temperature": 1.0, "top_p": 1.0, "top_k": 20}

    for desc in (None, descriptors.QWEN3_NEXT_DESCRIPTOR):
        assert (
            descriptors.sampler_defaults_for_model(
                "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed", descriptor=desc
            ).to_dict()
            == inkling_expected
        )
        assert (
            descriptors.sampler_defaults_for_model(
                "Youssofal/Gemma-4-31B-MTPLX-Optimized-Speed", descriptor=desc
            ).to_dict()
            == gemma_expected
        )
        assert (
            descriptors.sampler_defaults_for_model(
                "mlx-community/Laguna-S-2.1-oQ4e", descriptor=desc
            ).to_dict()
            == laguna_expected
        )

    assert (
        descriptors.model_family_from_inspection(
            None, model_ref="mlx-community/Laguna-S-2.1-oQ4e"
        )
        == "laguna"
    )

    inkling_dir = tmp_path / "opaque_inkling_dir"
    inkling_dir.mkdir()
    (inkling_dir / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8"
    )
    assert (
        descriptors.model_family_from_inspection(None, model_ref=str(inkling_dir))
        == "inkling2"
    )
    assert (
        srv._model_declared_sampler_defaults(
            str(inkling_dir), descriptors.QWEN3_NEXT_DESCRIPTOR
        )
        == inkling_expected
    )

    gemma_dir = tmp_path / "opaque_gemma_dir"
    gemma_dir.mkdir()
    (gemma_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma4"}), encoding="utf-8"
    )
    assert (
        descriptors.model_family_from_inspection(None, model_ref=str(gemma_dir))
        == "gemma4"
    )
    assert (
        descriptors.sampler_defaults_for_model(
            str(gemma_dir), descriptor=descriptors.QWEN3_NEXT_DESCRIPTOR
        ).to_dict()
        == gemma_expected
    )


def test_explicit_qsa_kv_int8_honored_on_non_nax_macs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx import nax_detect
    from mtplx.block_draft import serve_loop
    from mtplx.kernels import qsa_kv_int8_cache as kvc

    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setenv("MTPLX_QSA_KV_INT8", "1")
    monkeypatch.delenv("MTPLX_SMODE_KV_QUANT", raising=False)

    assert kvc.kv_int8_smode_enabled(smode=True) is True

    smode = parse_compute_mode("smode_std")
    digest_on = srv._compute_server_profile_digest(
        backend_id="qwen4_exp",
        model_path="/models/Qwen4-35B-A3B",
        compute_mode=smode,
    )
    monkeypatch.setenv("MTPLX_QSA_KV_INT8", "0")
    digest_off = srv._compute_server_profile_digest(
        backend_id="qwen4_exp",
        model_path="/models/Qwen4-35B-A3B",
        compute_mode=smode,
    )
    assert digest_on != digest_off

    # Session cache key aligns with profile digest on non-NAX when explicitly enabled.
    state = SimpleNamespace(
        model_path="/models/Qwen4-35B-A3B",
        template_hash="t0",
        backend_descriptor=descriptors.QWEN3_NEXT_DESCRIPTOR,
        args=SimpleNamespace(model="/models/Qwen4-35B-A3B", tool_prompt_mode="native"),
        compute_mode=smode,
        mtp_batch_lane=None,
        exact_prefix_mode=False,
        runtime=None,
    )
    monkeypatch.setattr(srv, "_model_family_for_state", lambda _s: "qwen4_moe")
    monkeypatch.setattr(srv, "_reasoning_history_fingerprint_component", lambda _s: "rh=0")
    monkeypatch.setenv("MTPLX_QSA_KV_INT8", "1")
    key_on = srv._trunk_kv_policy_fingerprint(state, thinking_enabled=True)
    assert "qsa_kv_quant=sym-int8" in key_on

    monkeypatch.setenv("MTPLX_QSA_KV_INT8", "auto")
    key_auto = srv._trunk_kv_policy_fingerprint(state, thinking_enabled=True)
    assert "qsa_kv_quant=sym-int8" not in key_auto

    # Confirm serve_loop no longer gates use_qsa_kv_int8 on nax_detect.nax_available().
    src = Path(serve_loop.__file__).read_text(encoding="utf-8")
    idx = src.index("use_qsa_kv_int8 = bool(")
    snippet = src[idx : idx + 260]
    assert "nax_available()" not in snippet


def test_hermes_sampler_clearing_uses_model_ref_for_qwen38() -> None:
    from mtplx.cli import build_parser

    args = build_parser().parse_args(
        ["serve", "--model", "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"]
    )
    # A table value unlike the family's own, so that the clearing shows.
    public._apply_client_lane_table(args, {**public.HERMES_LATENCY_DEFAULTS, "top_p": 1.0})
    assert args.top_p == 1.0
    # Inspection omits repo/path hints so model_ref must supply the family.
    inspection = {"recommended_backend": "qwen3_next", "mtp_arch": "qwen3-next-mtp"}
    public._apply_backend_serve_defaults(args, inspection)
    assert (args.temperature, args.top_p, args.top_k) == (1.0, 0.95, 20)


def test_inkling_launch_lane_defaults_to_no_adaptive_policy() -> None:
    for client in ("pi", "hermes"):
        lane = ll.resolve_launch_lane(
            client=client,
            family="inkling2",
            memory_bytes=128 * ll.GIB,
            entry_point="app",
        )
        assert lane["choices"]["adaptive_policy"]["value"] == "none"


def test_qwen4_35b_catalog_size_bytes_and_ssd_residency_match_swift() -> None:
    swift_src = (
        Path(__file__).resolve().parents[1]
        / "apps"
        / "MTPLXApp"
        / "Sources"
        / "MTPLXAppCore"
        / "Models"
        / "MTPLXModelOption.swift"
    ).read_text(encoding="utf-8")
    expected = {
        "qwen4-35b-a3b-bare-speed": (35_721_227_803, 24.0),
        "qwen4-35b-a3b-bare-speed-fp16": (35_721_228_165, 24.0),
        "qwen4-35b-a3b-optimized-speed": (38_316_662_762, 26.0),
        "qwen4-35b-a3b-optimized-speed-fp16": (38_316_662_310, 26.0),
        "qwen4-35b-a3b-optimized-quality": (52_224_670_870, 43.0),
        "qwen4-35b-a3b-optimized-quality-fp16": (52_224_677_192, 43.0),
    }
    for model_id, (size_bytes, ssd_gib) in expected.items():
        entry = catalog_model_with_id(model_id)
        assert entry is not None, model_id
        assert entry.size_bytes == size_bytes, model_id
        assert entry.ssd_resident_memory_gib == ssd_gib, model_id
        needle = f'id: "{model_id}"'
        pos = swift_src.index(needle)
        block = swift_src[pos : pos + 1100]
        assert f"sizeBytes: {size_bytes:_}" in block, model_id
        assert f"ssdResidentMemoryGiB: {ssd_gib:.1f}" in block, model_id
