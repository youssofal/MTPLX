"""Focused CPU-only tests for opt-in BF16 Inkling 2 Mini V2 catalog and identity guards."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import NamedTuple

import pytest

import mtplx.artifacts as artifacts
import mtplx.hf_loader as hf_loader
from mtplx.artifacts import _hf_repo_id_from_ref, inspect_model
from mtplx.commands.public import _model_ref_from_public_model_id
from mtplx.default_models import catalog_model_ref, public_model_id_for_ref
from mtplx.model_catalog import (
    LEGACY_TIER,
    MODERN_TIER,
    PACK_IDENTITIES,
    catalog_model_matching,
    catalog_model_with_id,
    default_catalog_model,
    pack_identity_problem,
    recommended_catalog_ids,
    recommended_models,
    scan_installed_models,
)
from mtplx.model_updates import _cached_pack_repo_id, optional_drafter_status
from mtplx.models.inkling import hadamard
from mtplx.models.inkling.layout import draft_keys
from mtplx.server.codex_models import _catalog_from_folder_basename
from tests.test_official_catalog_preflight import (
    ALL_CATALOG_FIXTURES,
    _write_minimal_safetensors,
)


class _V2Spec(NamedTuple):
    pack_id: str
    display_name: str
    repo: str
    served_id: str
    recipe: str
    size_bytes: int
    peak_gib: float
    detail: str
    v1_id: str

    @property
    def tail(self) -> str:
        return self.repo.split("/", 1)[1]


V2_SPECS = (
    _V2Spec(
        pack_id="inkling2-mini-bare-speed-v2",
        display_name="Inkling 2 Mini Bare Speed V2",
        repo="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-V2",
        served_id="mtplx-inkling-2-mini-bare-speed-v2",
        recipe="bare-speed-v2",
        size_bytes=16_023_207_373,
        peak_gib=18.21,
        detail="Calibrated V2: 4-bit attention and output, with vision and speculative decoding.",
        v1_id="inkling2-mini-bare-speed",
    ),
    _V2Spec(
        pack_id="inkling2-mini-optimized-speed-v2",
        display_name="Inkling 2 Mini Optimized Speed V2",
        repo="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-V2",
        served_id="mtplx-inkling-2-mini-optimized-speed-v2",
        recipe="speed-v2",
        size_bytes=17_237_091_714,
        peak_gib=19.92,
        detail="Calibrated V2: 8-bit attention, with vision and speculative decoding.",
        v1_id="inkling2-mini-optimized-speed",
    ),
)

_KEEP_CONFIG_CAL = object()


def _write_inkling_v2_pack(
    folder: Path,
    pack_id: str,
    *,
    calibrated: bool = True,
    extra_stamp: dict | None = None,
    config_calibration: object = _KEEP_CONFIG_CAL,
    full_tensors: bool = False,
) -> Path:
    fixture = ALL_CATALOG_FIXTURES[pack_id]
    cfg = copy.deepcopy(fixture.json_blobs["config.json"])
    cfg["mtp_config"] = {"num_hidden_layers": 3}
    stamp = copy.deepcopy(fixture.json_blobs["mtplx-pack.json"])
    if not calibrated:
        stamp.pop("mtplx_inkling_calibration", None)
        stamp["display_name"] = stamp["display_name"].removesuffix(" Calibrated")
    if extra_stamp:
        stamp.update(extra_stamp)

    effective_cal = (
        stamp.get("mtplx_inkling_calibration")
        if config_calibration is _KEEP_CONFIG_CAL
        else config_calibration
    )
    if effective_cal is None:
        cfg.pop("mtplx_inkling_calibration", None)
    else:
        cfg["mtplx_inkling_calibration"] = dict(effective_cal)

    folder.mkdir(parents=True, exist_ok=True)
    text_files = {
        "config.json": json.dumps(cfg),
        "mtplx-pack.json": json.dumps(stamp),
        "hf_quant_config.json": json.dumps(fixture.json_blobs["hf_quant_config.json"]),
        "processor_config.json": "{}",
        "tokenizer.json": "{}",
        "tokenizer_config.json": "{}",
        "chat_template.jinja": "{{ messages }}",
    }
    for name, content in text_files.items():
        (folder / name).write_text(content, encoding="utf-8")

    if full_tensors:
        (shard_name, vision_tensors), = fixture.vision_tensors_by_file.items()
        assert len(vision_tensors) == 422
        _write_minimal_safetensors(
            folder / shard_name,
            (
                artifacts.TensorInfo("model.layers.0.input_layernorm.weight", "BF16", (1,)),
                *vision_tensors,
            ),
        )
        (folder / "model.safetensors.index.json").write_text(
            json.dumps(fixture.json_blobs["model.safetensors.index.json"]),
            encoding="utf-8",
        )
        _write_minimal_safetensors(
            folder / "mtp.safetensors",
            tuple(artifacts.TensorInfo(name, "BF16", (1,)) for name in sorted(draft_keys(3))),
        )
    else:
        (folder / "model.safetensors").write_bytes(b"weights")
        (folder / "mtp.safetensors").write_bytes(b"draft")
    return folder


@pytest.fixture
def isolated_library(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(root))
    monkeypatch.delenv("MTPLX_MODEL_DIRS", raising=False)
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda _repo_id: None)
    return root


@pytest.mark.parametrize("spec", V2_SPECS, ids=lambda s: s.pack_id)
def test_inkling_v2_catalog_entry_metadata(spec: _V2Spec):
    pack = catalog_model_with_id(spec.pack_id)
    v1 = catalog_model_with_id(spec.v1_id)
    assert pack is not None and v1 is not None
    assert pack.display_name == spec.display_name
    assert pack.hf_model_id == spec.repo
    assert pack.aliases[0] == spec.served_id
    assert pack.size_bytes == spec.size_bytes
    assert pack.peak_memory_gib == pytest.approx(spec.peak_gib)
    assert pack.detail == spec.detail
    assert pack.recommended_tiers == frozenset({MODERN_TIER})
    assert pack.ar_only is False
    assert pack.vision_required is True
    assert pack.expected_vision_tensors == 422
    assert pack.expected_vision_dtypes == frozenset({"BF16"})
    identity = PACK_IDENTITIES[spec.pack_id]
    assert identity.recipe == spec.recipe
    assert identity.calibrated is True
    assert identity.precision_variant is None
    for text in (pack.display_name, pack.detail, pack.hf_model_id, *pack.aliases):
        assert "\u2014" not in text
        for banned in ("-cov", "-pure", "-candidate"):
            assert banned not in text.lower(), text
    assert "recommended" not in pack.detail.lower()
    assert pack.hf_model_id != v1.hf_model_id


def test_inkling_v2_opt_in_preserves_recommendations_and_old_defaults():
    # Opt-in only: never inserted into any RAM or chip tier recommendations, so old
    # defaults and V1/FP16 remain completely unchanged.
    v2_ids = {spec.pack_id for spec in V2_SPECS}
    for tier in (MODERN_TIER, LEGACY_TIER):
        for ram in (None, 8, 12, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512):
            ids = recommended_catalog_ids(memory_gib=ram, chip_tier=tier)
            assert not (v2_ids & set(ids)), (tier, ram, ids)
            models = recommended_models(memory_gib=ram, chip_tier=tier)
            assert not (v2_ids & {m.id for m in models}), (tier, ram)
    assert default_catalog_model(memory_gib=24, chip_tier=MODERN_TIER).id == "inkling2-mini-bare-speed"
    assert default_catalog_model(memory_gib=32, chip_tier=MODERN_TIER).id == "inkling2-mini-bare-speed"
    assert default_catalog_model(memory_gib=32, chip_tier=LEGACY_TIER).id == "inkling2-mini-bare-speed-fp16"
    assert default_catalog_model(memory_gib=36, chip_tier=MODERN_TIER).id == "qwen4-35b-a3b-bare-speed"


@pytest.mark.parametrize("spec", V2_SPECS, ids=lambda s: s.pack_id)
def test_inkling_v2_references_resolve_unambiguously_without_fp16_or_third_party_hijack(
    spec: _V2Spec,
):
    pack = catalog_model_with_id(spec.pack_id)
    built = "MTPLX-Inkling-2-Mini-" + spec.tail.removeprefix("Inkling-2-Mini-MTPLX-")

    for ref in (spec.pack_id, spec.repo, spec.served_id, spec.tail, built, spec.display_name):
        assert catalog_model_matching(ref) is pack, ref
        if " " not in ref:
            assert public_model_id_for_ref(ref) == spec.served_id, ref
            assert _hf_repo_id_from_ref(ref) == spec.repo, ref
            assert _model_ref_from_public_model_id(ref) == spec.repo, ref

    # V1 and FP16 stay distinct; no FP16 V2 or third-party owner matches.
    assert catalog_model_matching(spec.v1_id).id == spec.v1_id
    assert catalog_model_matching(f"{spec.v1_id}-fp16").id == f"{spec.v1_id}-fp16"
    for non_official in (
        f"alice/{spec.tail}",
        f"https://huggingface.co/alice/{spec.tail}",
        f"{spec.repo}-FP16",
        f"{spec.pack_id}-fp16",
        f"{spec.tail}-Cov",
        f"{spec.tail}-Pure",
        f"{spec.tail}-Response",
        f"{spec.tail}-Candidate",
    ):
        assert catalog_model_matching(non_official) is None, non_official


@pytest.mark.parametrize("spec", V2_SPECS, ids=lambda s: s.pack_id)
def test_inkling_v2_rejects_plain_superseded_and_rejected_builds_and_accepts_calibrated(
    spec: _V2Spec, isolated_library, tmp_path
):
    pack = catalog_model_with_id(spec.pack_id)
    v1 = catalog_model_with_id(spec.v1_id)
    v1_fp16 = catalog_model_with_id(f"{spec.v1_id}-fp16")
    bare_dir = isolated_library / spec.tail

    # 1. Plain uncalibrated V2 build under the official basename -> rejected.
    _write_inkling_v2_pack(bare_dir, spec.pack_id, calibrated=False)
    problem = pack_identity_problem(bare_dir, pack)
    assert problem is not None and "calibration" in problem
    assert catalog_model_matching(bare_dir) is None
    assert catalog_model_ref(pack) == spec.repo
    assert _catalog_from_folder_basename(bare_dir) is None
    assert _cached_pack_repo_id(bare_dir) is None
    assert hf_loader._cached_model_ready_for_repo(bare_dir, spec.repo) is False
    assert public_model_id_for_ref(bare_dir) == spec.tail.lower()
    assert [m.catalog for m in scan_installed_models() if m.path == bare_dir] == [None]
    _r, removable = hf_loader.resolve_cached_model_target(spec.repo, cache_dir=isolated_library)
    assert removable != bare_dir
    with pytest.raises(FileNotFoundError, match="calibration"):
        hf_loader.resolve_model_path(spec.repo)

    # 2. Superseded / rejected same-recipe builds (Cov, Response, Speed-Cov, config drift, FP16) -> all rejected.
    other_recipe = "speed-v2" if spec.recipe == "bare-speed-v2" else "bare-speed-v2"
    rejected_cases = (
        ("cov-uncalibrated", {"calibrated": False, "extra_stamp": {"calibrated_affine_sha256": "a" * 64}}),
        (
            "response-rejected",
            {
                "calibrated": False,
                "extra_stamp": {"calibrated_affine_sha256": "a" * 64, "calibrated_experts_sha256": "b" * 64},
            },
        ),
        ("speed-cov-leaked-affine", {"extra_stamp": {"calibrated_affine_sha256": "c" * 64}}),
        ("config-missing-cal", {"config_calibration": None}),
        ("config-wrong-cal", {"config_calibration": {"version": 1, "moments_sha256": "f" * 64}}),
        ("fp16-stamp-on-bf16", {"extra_stamp": {"precision_variant": "fp16"}}),
        ("wrong-rotation-bits", {"extra_stamp": {"mtplx_inkling_rotation": hadamard.descriptor(other_recipe)}}),
    )
    for label, kwargs in rejected_cases:
        folder = tmp_path / f"bad-{label}" / spec.tail
        _write_inkling_v2_pack(folder, spec.pack_id, **kwargs)
        assert pack_identity_problem(folder, pack) is not None, label
        assert catalog_model_matching(folder) is None, label
        assert hf_loader._cached_model_ready_for_repo(folder, spec.repo) is False, label

    # 3. Genuine calibrated V2 build under canonical pull dir resolves cleanly beside uncalibrated bare dir.
    official = _write_inkling_v2_pack(
        isolated_library / f"Youssofal--{spec.tail}",
        spec.pack_id,
        calibrated=True,
        full_tensors=True,
    )
    assert pack_identity_problem(official, pack) is None
    # V1 and FP16 still refuse calibrated V2.
    assert pack_identity_problem(official, v1) is not None
    assert pack_identity_problem(official, v1_fp16) is not None
    assert catalog_model_matching(official) is pack
    assert catalog_model_ref(pack) == str(official)
    assert _catalog_from_folder_basename(official) is pack
    assert _cached_pack_repo_id(official) == spec.repo
    assert hf_loader.resolve_model_path(spec.repo) == official
    assert public_model_id_for_ref(official) == spec.served_id
    drafter = optional_drafter_status(official, repo_id=spec.repo)
    assert drafter is not None and drafter["repo_id"] == "incoai/Inkling-2-Mini-DFlash2"

    # 4. Honest inspection: no fake mtplx_runtime.json / no fake verified tier.
    insp = inspect_model(official).to_dict()
    assert insp["compatibility"]["tier"] == "family-compatible-unverified"
    assert insp["compatibility"]["can_run"] is True
    assert insp["compatibility"]["unsafe_force_required"] is False
    assert insp["compatibility"]["unverified_model"] is True
    assert insp["mtp"]["passes_tensor_gate"] is True
    assert insp["mtp"]["tensor_count"] == 54
    assert insp["vision"]["capable"] is True
    assert insp["vision"]["tower_tensors"] == 422
    assert insp["vision"]["dtypes"] == ["BF16"]


@pytest.mark.parametrize("spec", V2_SPECS, ids=lambda s: s.pack_id)
@pytest.mark.parametrize("calibrated", [False, True], ids=["uncalibrated", "calibrated"])
def test_pull_model_gates_inkling_v2_on_calibrated_identity(
    spec: _V2Spec, calibrated: bool, isolated_library, monkeypatch
):
    dest = isolated_library / f"Youssofal--{spec.tail}"

    def fake_download_snapshot(**kwargs):
        _write_inkling_v2_pack(Path(kwargs["destination"]), spec.pack_id, calibrated=calibrated)
        return Path(kwargs["destination"]), 123

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *a, **kw: ("a" * 40, {}))
    monkeypatch.setattr(hf_loader, "_query_repo_total_bytes", lambda *a, **kw: 123)
    monkeypatch.setattr(hf_loader, "_download_snapshot_with_structured_progress", fake_download_snapshot)

    def run_pull():
        return hf_loader.pull_model(
            spec.repo,
            cache_dir=isolated_library,
            progress_callback=lambda _event: None,
        )

    if calibrated:
        result = run_pull()
        assert Path(result["path"]) == dest
        assert (dest / hf_loader.SOURCE_MARKER_FILE).exists()
        assert hf_loader.cached_model_path(spec.repo, cache_dir=isolated_library) == dest
    else:
        with pytest.raises(RuntimeError, match="calibration"):
            run_pull()
        assert not (dest / hf_loader.SOURCE_MARKER_FILE).exists()
