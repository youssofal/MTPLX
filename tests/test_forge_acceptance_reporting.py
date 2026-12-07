"""Tests for forge acceptance derivation, context-copy sweep export, and qwen4_moe stamp parity."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mtplx.benchmarks.runners import mtp_depth_sweep
from mtplx.commands import forge
from mtplx.commands.forge_qwen4_exp import (
    QUALITY_RECIPE,
    QWEN4_35B_SPEED_RECIPE,
    SPEED_RECIPE,
    named_recipe,
)
from mtplx.generation import GenerationStats

_QWEN4_MOE_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "mtp_num_hidden_layers": 1,
        "hc_count": 4,
    },
}

_FLASH_NEXT_CONFIG = {
    "architectures": ["Qwen4ExpForConditionalGeneration"],
    "model_type": "qwen4_exp",
    "text_config": {
        "model_type": "qwen4_exp_text",
        "mtp_num_hidden_layers": 1,
        "hc_count": 4,
    },
}

_D3_WINS = [
    {"depth": 0, "tok_s": 35.0, "acceptance_by_position": []},
    {"depth": 3, "tok_s": 42.0, "acceptance_by_position": [0.78, 0.44, 0.19]},
]


def _make_pack(root: Path, name: str, config: dict) -> Path:
    pack = root / name
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return pack


def _stamp_pack(
    path: Path,
    *,
    recipe: dict,
    mtp_contract: dict | None = None,
    existing: dict | None = None,
    branded_name: str | None = None,
) -> dict:
    return forge._stamp_runtime_metadata(
        path,
        branded_name=branded_name or path.name,
        source_repo="Qwen/Qwen4-35B-A3B",
        source_sha="849378c8db0d4537b7c6731738147378729d8920",
        source_format=forge.SOURCE_BF16_NATIVE,
        recipe=recipe,
        forge_inputs={"lane": "qwen4_exp"},
        rows=forge._annotate_verify_rows([dict(row) for row in _D3_WINS]),
        mtp_contract=dict(mtp_contract or {}),
        existing=existing,
    )


def test_acceptance_by_position_derives_from_accepted_and_drafted_by_depth() -> None:
    stats = {
        "accepted_by_depth": [80, 45, 20],
        "drafted_by_depth": [100, 100, 100],
    }
    assert forge._acceptance_by_position_from_stats(stats) == [0.8, 0.45, 0.2]

    rounded = forge._acceptance_by_position_from_stats(
        {"accepted_by_depth": [1, 2], "drafted_by_depth": [3, 3]}
    )
    assert rounded == [0.333333, 0.666667]


def test_acceptance_by_position_zero_drafted_and_empty_edge_cases() -> None:
    stats = {
        "acceptance_by_position": [],
        "accepted_by_depth": [10, 0, 0],
        "drafted_by_depth": [20, 0, 0],
    }
    assert forge._acceptance_by_position_from_stats(stats) == [0.5, 0.0, 0.0]
    assert (
        forge._acceptance_by_position_from_stats(
            {"accepted_by_depth": [], "drafted_by_depth": []}
        )
        == []
    )
    assert forge._acceptance_by_position_from_stats(None) == []


def test_acceptance_by_position_preserves_existing_values_and_tune_rows() -> None:
    stats = {
        "acceptance_by_position": [0.91, 0.62],
        "accepted_by_depth": [10, 5],
        "drafted_by_depth": [100, 100],
    }
    assert forge._acceptance_by_position_from_stats(stats) == [0.91, 0.62]

    from_depth_rates = forge._acceptance_by_position_from_stats(
        {
            "acceptance_by_position": [],
            "acceptance_by_depth": [0.75, 0.35],
            "accepted_by_depth": [1, 1],
            "drafted_by_depth": [10, 10],
        }
    )
    assert from_depth_rates == [0.75, 0.35]

    rows = forge._verify_rows_from_tune_payload(
        {
            "rows": [
                {
                    "depth": 0,
                    "tok_s": 35.0,
                    "accepted_by_depth": [],
                    "drafted_by_depth": [],
                },
                {
                    "depth": 3,
                    "tok_s": 42.0,
                    "accepted_by_depth": [75, 40, 15],
                    "drafted_by_depth": [100, 100, 100],
                },
            ]
        }
    )
    by_depth = {row["depth"]: row for row in rows}
    assert by_depth[0]["acceptance_by_position"] == []
    assert by_depth[3]["acceptance_by_position"] == [0.75, 0.4, 0.15]


def test_mtp_depth_sweep_exports_context_copy_telemetry(
    monkeypatch, tmp_path: Path
) -> None:
    fake_runtime = SimpleNamespace(
        model=object(),
        tokenizer=object(),
        contract=SimpleNamespace(
            base_hidden_variant="post_norm",
            hidden_variant="post_norm",
            concat_order="embedding_hidden",
            mtp_quant_bits=4,
            mtp_quant_group_size=32,
            mtp_quant_mode="affine",
            mtp_quant_policy=None,
        ),
        mtp_adapter_metadata=None,
        mtp_adapter_merge_report=None,
    )
    cases = [
        SimpleNamespace(
            id="case-1", category="code", prompt_sha256="aaa", max_tokens=64
        ),
        SimpleNamespace(
            id="case-2", category="code", prompt_sha256="bbb", max_tokens=64
        ),
    ]
    per_case_stats = [
        GenerationStats(
            mode="mtpk",
            generated_tokens=32,
            elapsed_s=1.0,
            tok_s=32.0,
            decode_tok_s=34.0,
            decode_elapsed_s=0.9,
            end_to_end_tok_s=30.0,
            prompt_eval_time_s=0.1,
            accepted_drafts=18,
            rejected_drafts=6,
            drafted_tokens=24,
            accepted_by_depth=[10, 6, 2],
            drafted_by_depth=[12, 8, 4],
            accept_probability_sum_by_depth=[9.0, 5.0, 2.0],
            mean_accept_probability_by_depth=[0.75, 0.625, 0.5],
            verify_calls=15,
            context_copy_rounds=3,
            context_copy_accepted_tokens=12,
        ),
        GenerationStats(
            mode="mtpk",
            generated_tokens=48,
            elapsed_s=1.2,
            tok_s=40.0,
            decode_tok_s=42.0,
            decode_elapsed_s=1.1,
            end_to_end_tok_s=38.0,
            prompt_eval_time_s=0.1,
            accepted_drafts=24,
            rejected_drafts=9,
            drafted_tokens=33,
            accepted_by_depth=[14, 7, 3],
            drafted_by_depth=[15, 11, 7],
            accept_probability_sum_by_depth=[12.0, 6.0, 2.5],
            mean_accept_probability_by_depth=[0.8, 0.545, 0.357],
            verify_calls=20,
            context_copy_rounds=5,
            context_copy_accepted_tokens=20,
        ),
    ]
    call_index = {"value": 0}

    def fake_generate_mtpk(*_args, **_kwargs) -> SimpleNamespace:
        idx = call_index["value"]
        call_index["value"] += 1
        return SimpleNamespace(
            text=f"output-{idx}",
            tokens=[1, 2, 3],
            finish_reason="stop",
            stats=per_case_stats[idx],
        )

    monkeypatch.setenv("MTPLX_TUNE_WARM_TOKENS", "0")
    monkeypatch.setattr(mtp_depth_sweep, "load", lambda *_a, **_kw: fake_runtime)
    monkeypatch.setattr(mtp_depth_sweep, "load_prompt_suite", lambda *_a, **_kw: cases)
    monkeypatch.setattr(
        mtp_depth_sweep, "encode_prompt_case", lambda *_a, **_kw: [10, 11, 12]
    )
    monkeypatch.setattr(mtp_depth_sweep, "generate_mtpk", fake_generate_mtpk)
    monkeypatch.setattr(
        mtp_depth_sweep, "validate_benchmark_output", lambda *_a, **_kw: []
    )

    result = mtp_depth_sweep.run_mtp_depth_sweep(
        tmp_path / "model",
        tmp_path / "suite.jsonl",
        depths=[3],
    )
    depth_entry = result["depths"][0]
    rows = depth_entry["rows"]
    assert [row["context_copy_rounds"] for row in rows] == [3, 5]
    assert [row["context_copy_accepted_tokens"] for row in rows] == [12, 20]
    assert depth_entry["summary"]["context_copy_rounds"] == 8
    assert depth_entry["summary"]["context_copy_accepted_tokens"] == 32


def test_qwen4_moe_stamp_parity_for_speed_and_quality(tmp_path: Path) -> None:
    speed_pack = _make_pack(
        tmp_path,
        "Qwen4-35B-A3B-Custom-Optimized-Speed",
        _QWEN4_MOE_CONFIG,
    )
    speed_meta = _stamp_pack(
        speed_pack,
        recipe=named_recipe(QWEN4_35B_SPEED_RECIPE),
        mtp_contract={"mtp_quant_group_size": 64},
    )
    assert speed_meta["model_family"] == "qwen4_moe"
    assert speed_meta["recommended_profile"] == "turbo"
    assert speed_meta["mtp_contract"]["mtp_quant_group_size"] == 32
    assert speed_meta["forge_provenance"]["mtp_contract"]["mtp_quant_group_size"] == 32
    assert speed_meta["public_model_id"] == "qwen4-35b-a3b-custom-optimized-speed"
    assert speed_meta["served_model_id"] == speed_meta["public_model_id"]

    # Re-stamping from config.json mtplx_recipe (empty recipe dict) keeps 32 and turbo.
    restamp_cfg = {
        **_QWEN4_MOE_CONFIG,
        "mtplx_recipe": {
            "name": QWEN4_35B_SPEED_RECIPE,
            "mtp": {"bits": 4, "group_size": 32},
        },
    }
    restamp_pack = _make_pack(
        tmp_path,
        "Qwen4-35B-A3B-MTPLX-Optimized-Speed",
        restamp_cfg,
    )
    restamp_meta = _stamp_pack(
        restamp_pack,
        recipe={},
        mtp_contract={"mtp_quant_group_size": 64},
        existing={"public_model_id": "mtplx-qwen4-35b-a3b-optimized-speed"},
    )
    assert restamp_meta["model_family"] == "qwen4_moe"
    assert restamp_meta["recommended_profile"] == "turbo"
    assert restamp_meta["mtp_contract"]["mtp_quant_group_size"] == 32
    assert restamp_meta["served_model_id"] == "mtplx-qwen4-35b-a3b-optimized-speed"

    # Quality recipe keeps group size 64 while still stamping qwen4_moe.
    quality_pack = _make_pack(
        tmp_path,
        "Qwen4-35B-A3B-MTPLX-Optimized-Quality",
        _QWEN4_MOE_CONFIG,
    )
    quality_meta = _stamp_pack(
        quality_pack,
        recipe=named_recipe(QUALITY_RECIPE),
    )
    assert quality_meta["model_family"] == "qwen4_moe"
    assert quality_meta["mtp_contract"]["mtp_quant_group_size"] == 64


def test_flash_next_stamp_keeps_qwen4_exp_model_family(tmp_path: Path) -> None:
    flash_pack = _make_pack(
        tmp_path,
        "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
        _FLASH_NEXT_CONFIG,
    )
    meta = _stamp_pack(
        flash_pack,
        recipe=named_recipe(SPEED_RECIPE),
        mtp_contract={"mtp_quant_group_size": 64},
    )
    assert meta["model_family"] == "qwen4_exp"
    assert meta["recommended_profile"] == "turbo"
    assert meta["mtp_contract"]["mtp_quant_group_size"] == 32
    assert meta["sampler"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }


def test_qwen4_restamp_keeps_profile_and_fills_six_key_sampler(
    tmp_path: Path,
) -> None:
    fp16_pack = _make_pack(
        tmp_path,
        "Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16",
        _QWEN4_MOE_CONFIG,
    )
    restamped = _stamp_pack(
        fp16_pack,
        recipe={},
        existing={
            "recommended_profile": "sustained",
            "sampler": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        },
    )
    # A profile already stamped is kept: it can be the measured choice.
    assert restamped["recommended_profile"] == "sustained"
    assert restamped["sampler"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }

    # Existing custom sampler values stay intact while missing keys are filled.
    custom = _stamp_pack(
        fp16_pack,
        recipe={},
        existing={
            "recommended_profile": "sustained",
            "sampler": {"temperature": 0.7, "presence_penalty": 1.5},
        },
    )
    assert custom["recommended_profile"] == "sustained"
    assert custom["sampler"] == {
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    }

    # A pack with no stamped profile gets the recipe's profile (turbo for the
    # Optimized-Speed packs).
    flash_fp16 = _make_pack(
        tmp_path,
        "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed-FP16",
        _FLASH_NEXT_CONFIG,
    )
    flash_restamped = _stamp_pack(
        flash_fp16,
        recipe={},
        existing={},
    )
    assert flash_restamped["recommended_profile"] == "turbo"
    assert set(flash_restamped["sampler"]) == {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
    }


def test_publish_uploads_published_role_and_repo_and_keeps_local_clean_on_failure(
    tmp_path: Path, monkeypatch
) -> None:
    local = tmp_path / "Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
    local.mkdir()
    runtime_doc = {
        "artifact_role": "forge-local",
        "base_trunk": "Qwen/Qwen4-35B-A3B",
        "forge_provenance": {
            "forged_locally": True,
            "published_to_hf": None,
            "forge_inputs": {"trunk_path": "/Users/alice/.mtplx/models/Qwen--Qwen4"},
        },
    }
    (local / "mtplx_runtime.json").write_text(json.dumps(runtime_doc), encoding="utf-8")
    (local / "config.json").write_text("{}", encoding="utf-8")

    uploads: dict[str, object] = {}

    class FakeApi:
        def create_repo(self, **kwargs):
            uploads["created"] = kwargs["repo_id"]

        def upload_folder(self, **kwargs):
            uploads["ignore_patterns"] = list(kwargs.get("ignore_patterns") or [])
            return SimpleNamespace(oid="rev-folder")

        def upload_file(self, **kwargs):
            uploads[str(kwargs["path_in_repo"])] = kwargs["path_or_fileobj"]
            return SimpleNamespace(oid="rev-runtime")

        def model_info(self, repo_id, *, token=None):
            return SimpleNamespace(sha="rev-final")

    import io
    import sys

    monkeypatch.setattr(forge, "_make_hf_api", lambda: FakeApi())
    monkeypatch.setattr(sys, "stdin", io.StringIO("hf_tok\n"))
    repo_id = "org/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
    args = SimpleNamespace(
        path=str(local),
        repo=repo_id,
        visibility="public",
        license="apache-2.0",
        out=str(tmp_path / "out"),
        run_id="pub-1",
        token="stdin",
        readme_path=None,
    )
    assert forge._cmd_publish(args) == 0

    assert "mtplx_runtime.json" in uploads["ignore_patterns"]
    uploaded_runtime = json.loads(uploads["mtplx_runtime.json"].decode("utf-8"))
    assert uploaded_runtime["artifact_role"] == "published"
    assert uploaded_runtime["published_to_hf"] == repo_id
    assert uploaded_runtime["forge_provenance"]["published_to_hf"]["repo"] == repo_id
    assert "/Users/" not in json.dumps(uploaded_runtime)

    local_runtime = json.loads(
        (local / "mtplx_runtime.json").read_text(encoding="utf-8")
    )
    assert local_runtime["artifact_role"] == "published"
    assert local_runtime["published_to_hf"] == repo_id
    assert local_runtime["forge_provenance"]["published_to_hf"]["repo"] == repo_id

    # Failure during upload must leave the local mtplx_runtime.json as forge-local.
    failing_local = tmp_path / "failing-pack"
    failing_local.mkdir()
    clean_doc = {
        "artifact_role": "forge-local",
        "base_trunk": "Qwen/Qwen4-35B-A3B",
        "forge_provenance": {"forged_locally": True, "published_to_hf": None},
    }
    (failing_local / "mtplx_runtime.json").write_text(
        json.dumps(clean_doc), encoding="utf-8"
    )
    (failing_local / "config.json").write_text("{}", encoding="utf-8")

    class FailingApi:
        def create_repo(self, **kwargs):
            return None

        def upload_folder(self, **kwargs):
            raise RuntimeError("network down")

    monkeypatch.setattr(forge, "_make_hf_api", lambda: FailingApi())
    monkeypatch.setattr(sys, "stdin", io.StringIO("hf_tok\n"))
    fail_args = SimpleNamespace(
        **{**vars(args), "path": str(failing_local), "run_id": "pub-2"}
    )
    try:
        forge._cmd_publish(fail_args)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError on upload failure")

    untouched = json.loads(
        (failing_local / "mtplx_runtime.json").read_text(encoding="utf-8")
    )
    assert untouched["artifact_role"] == "forge-local"
    assert untouched.get("published_to_hf") is None
    assert untouched["forge_provenance"]["published_to_hf"] is None
