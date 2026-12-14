"""Focused CPU-only tests for opt-in BF16 Inkling 2 Mini V2 catalog and identity guards."""

from __future__ import annotations

import json
import struct
from pathlib import Path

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

SOURCE = "thinkingmachines/Inkling-2-Mini"
MOMENTS_SHA = "39adef2e3c5e80be84b201328b8c8dfe5f056be855d601b324e198b10966abef"
V2_SPECS = (
    (
        "inkling2-mini-bare-speed-v2",
        "Inkling 2 Mini Bare Speed V2",
        "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-V2",
        "mtplx-inkling-2-mini-bare-speed-v2",
        "bare-speed-v2",
        16_023_207_373,
        18.21,
        "Calibrated V2: 4-bit attention and output, with vision and speculative decoding.",
        "inkling2-mini-bare-speed",
    ),
    (
        "inkling2-mini-optimized-speed-v2",
        "Inkling 2 Mini Optimized Speed V2",
        "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-V2",
        "mtplx-inkling-2-mini-optimized-speed-v2",
        "speed-v2",
        17_237_091_714,
        19.92,
        "Calibrated V2: 8-bit attention, with vision and speculative decoding.",
        "inkling2-mini-optimized-speed",
    ),
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


def _inkling_v2_config(recipe: str, *, calibration: dict | None) -> dict:
    rot = hadamard.descriptor(recipe)
    precision_entry = {"bits": rot["bits"], "group_size": rot["group_size"]}
    names = {
        f"model.llm.layers.{i}.attn.{name}.weight"
        for i in range(24)
        for name in hadamard.PROJECTIONS
    }
    names.update(("model.llm.embed.weight", "model.llm.unembed.weight"))
    cfg: dict = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "vision_config": {"hidden_size": 1024, "num_hidden_layers": 23},
        "mtp_config": {"num_hidden_layers": 3},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
        },
        "mtplx_inkling_rotation": rot,
        "mtplx_inkling_precision": dict.fromkeys(sorted(names), precision_entry),
    }
    if calibration is not None:
        cfg["mtplx_inkling_calibration"] = dict(calibration)
    return cfg


def _inkling_v2_quant_config(recipe: str) -> dict:
    native_layer = 20 if recipe == "speed-v2" else None
    nvfp4 = [
        f"model.llm.layers.{layer}.mlp.experts.{name}"
        for layer in range(24)
        if layer != native_layer
        for name in ("w13_weight", "w2_weight")
    ]
    groups = [{"compute_dtype": "nvfp4", "tensors": nvfp4}]
    if native_layer is not None:
        groups.append(
            {
                "compute_dtype": "mxfp8",
                "tensors": [
                    f"model.llm.layers.{native_layer}.mlp.experts.{name}"
                    for name in ("w13_weight", "w2_weight")
                ],
            }
        )
    return {"model": {"parameter_groups": groups}}


def _write_inkling_v2_pack(
    folder: Path,
    recipe: str,
    *,
    calibrated: bool = True,
    extra_stamp: dict | None = None,
    config_calibration: dict | None = None,
    override_config_cal: bool = False,
    full_tensors: bool = False,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cal = {"version": 1, "moments_sha256": MOMENTS_SHA} if calibrated else None
    rot = hadamard.descriptor(recipe)
    label = "Bare Speed V2" if recipe == "bare-speed-v2" else "Optimized Speed V2"
    stamp: dict = {
        "display_name": f"Inkling 2 Mini {label} Calibrated" if calibrated else f"Inkling 2 Mini {label}",
        "recipe": recipe,
        "source": SOURCE,
        "mtplx_inkling_rotation": rot,
    }
    if cal is not None:
        stamp["mtplx_inkling_calibration"] = dict(cal)
    if extra_stamp:
        stamp.update(extra_stamp)

    cfg_cal = config_calibration if override_config_cal else cal
    cfg = _inkling_v2_config(recipe, calibration=cfg_cal)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "mtplx-pack.json").write_text(json.dumps(stamp), encoding="utf-8")
    (folder / "hf_quant_config.json").write_text(
        json.dumps(_inkling_v2_quant_config(recipe)), encoding="utf-8"
    )
    (folder / "processor_config.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (folder / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    if full_tensors:
        expected_vkeys, _ = artifacts._expected_vision_tower_keys(cfg)
        assert len(expected_vkeys) == 422
        shard_tensors = {
            "model.llm.embed.weight": ("U32", [1], b"\x01\x00\x00\x00"),
            **{name: ("BF16", [1], b"\x80\x3f") for name in sorted(expected_vkeys)},
        }
        _write_safetensors(folder / "model-00001-of-00001.safetensors", shard_tensors)
        (folder / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "weight_map": dict.fromkeys(shard_tensors, "model-00001-of-00001.safetensors"),
                }
            ),
            encoding="utf-8",
        )
        mtp_tensors = {name: ("BF16", [1], b"\x80\x3f") for name in sorted(draft_keys(3))}
        _write_safetensors(folder / "mtp.safetensors", mtp_tensors)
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
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda repo_id: None)
    return root


def test_inkling_v2_catalog_entries_opt_in_and_old_defaults_preserved():
    for pack_id, display, repo, served, recipe, size_bytes, peak_gib, detail, v1_id in V2_SPECS:
        pack = catalog_model_with_id(pack_id)
        v1 = catalog_model_with_id(v1_id)
        assert pack is not None and v1 is not None
        assert pack.display_name == display
        assert pack.hf_model_id == repo
        assert pack.aliases[0] == served
        assert pack.size_bytes == size_bytes
        assert pack.peak_memory_gib == pytest.approx(peak_gib)
        assert pack.detail == detail
        assert pack.recommended_tiers == frozenset({MODERN_TIER})
        assert pack.ar_only is False
        assert pack.vision_required is True
        assert pack.expected_vision_tensors == 422
        assert pack.expected_vision_dtypes == frozenset({"BF16"})
        assert PACK_IDENTITIES[pack_id].recipe == recipe
        assert PACK_IDENTITIES[pack_id].calibrated is True
        assert PACK_IDENTITIES[pack_id].precision_variant is None
        for text in (pack.display_name, pack.detail, pack.hf_model_id, *pack.aliases):
            assert "\u2014" not in text
            for banned in ("-cov", "-pure", "-candidate"):
                assert banned not in text.lower(), text
        assert "recommended" not in pack.detail.lower()
        assert pack.hf_model_id != v1.hf_model_id

    # Opt-in only: never inserted into any RAM or chip tier recommendations, so old
    # defaults and V1/FP16 remain completely unchanged.
    v2_ids = {spec[0] for spec in V2_SPECS}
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


@pytest.mark.parametrize("spec", V2_SPECS, ids=[s[0] for s in V2_SPECS])
def test_inkling_v2_references_resolve_unambiguously_without_fp16_or_third_party_hijack(spec):
    pack_id, display, repo, served, _recipe, _bytes, _peak, _detail, v1_id = spec
    pack = catalog_model_with_id(pack_id)
    tail = repo.split("/", 1)[1]
    built = "MTPLX-Inkling-2-Mini-" + tail.removeprefix("Inkling-2-Mini-MTPLX-")

    for ref in (pack_id, repo, served, tail, built, display):
        assert catalog_model_matching(ref) is pack, ref
        if " " not in ref:
            assert public_model_id_for_ref(ref) == served, ref
            assert _hf_repo_id_from_ref(ref) == repo, ref
            assert _model_ref_from_public_model_id(ref) == repo, ref

    # V1 and FP16 stay distinct; no FP16 V2 or third-party owner matches.
    assert catalog_model_matching(v1_id).id == v1_id
    assert catalog_model_matching(f"{v1_id}-fp16").id == f"{v1_id}-fp16"
    for non_official in (
        f"alice/{tail}",
        f"https://huggingface.co/alice/{tail}",
        f"{repo}-FP16",
        f"{pack_id}-fp16",
        f"{tail}-Cov",
        f"{tail}-Pure",
        f"{tail}-Response",
        f"{tail}-Candidate",
    ):
        assert catalog_model_matching(non_official) is None, non_official


@pytest.mark.parametrize("spec", V2_SPECS, ids=[s[0] for s in V2_SPECS])
def test_inkling_v2_rejects_plain_superseded_and_rejected_builds_and_accepts_calibrated(
    spec, isolated_library, tmp_path
):
    pack_id, _display, repo, served, recipe, _bytes, _peak, _detail, v1_id = spec
    pack = catalog_model_with_id(pack_id)
    v1 = catalog_model_with_id(v1_id)
    v1_fp16 = catalog_model_with_id(f"{v1_id}-fp16")
    tail = repo.split("/", 1)[1]
    bare_dir = isolated_library / tail

    # 1. Plain uncalibrated V2 build under the official basename -> rejected.
    _write_inkling_v2_pack(bare_dir, recipe, calibrated=False)
    problem = pack_identity_problem(bare_dir, pack)
    assert problem is not None and "calibration" in problem
    assert catalog_model_matching(bare_dir) is None
    assert catalog_model_ref(pack) == repo
    assert _catalog_from_folder_basename(bare_dir) is None
    assert _cached_pack_repo_id(bare_dir) is None
    assert hf_loader._cached_model_ready_for_repo(bare_dir, repo) is False
    assert public_model_id_for_ref(bare_dir) == tail.lower()
    assert [m.catalog for m in scan_installed_models() if m.path == bare_dir] == [None]
    _r, removable = hf_loader.resolve_cached_model_target(repo, cache_dir=isolated_library)
    assert removable != bare_dir
    with pytest.raises(FileNotFoundError, match="calibration"):
        hf_loader.resolve_model_path(repo)

    # 2. Superseded / rejected same-recipe builds (Cov, Response, Speed-Cov, config drift, FP16) -> all rejected.
    rejected_cases = [
        ("cov-uncalibrated", dict(calibrated=False, extra_stamp={"calibrated_affine_sha256": "a" * 64})),
        (
            "response-rejected",
            dict(
                calibrated=False,
                extra_stamp={"calibrated_affine_sha256": "a" * 64, "calibrated_experts_sha256": "b" * 64},
            ),
        ),
        ("speed-cov-leaked-affine", dict(calibrated=True, extra_stamp={"calibrated_affine_sha256": "c" * 64})),
        ("config-missing-cal", dict(calibrated=True, override_config_cal=True, config_calibration=None)),
        (
            "config-wrong-cal",
            dict(
                calibrated=True,
                override_config_cal=True,
                config_calibration={"version": 1, "moments_sha256": "f" * 64},
            ),
        ),
        ("fp16-stamp-on-bf16", dict(calibrated=True, extra_stamp={"precision_variant": "fp16"})),
        (
            "wrong-rotation-bits",
            dict(
                calibrated=True,
                extra_stamp={"mtplx_inkling_rotation": hadamard.descriptor("speed-v2" if recipe == "bare-speed-v2" else "bare-speed-v2")},
            ),
        ),
    ]
    for label, kwargs in rejected_cases:
        folder = tmp_path / f"bad-{label}" / tail
        _write_inkling_v2_pack(folder, recipe, **kwargs)
        assert pack_identity_problem(folder, pack) is not None, label
        assert catalog_model_matching(folder) is None, label
        assert hf_loader._cached_model_ready_for_repo(folder, repo) is False, label

    # 3. Genuine calibrated V2 build under canonical pull dir resolves cleanly beside uncalibrated bare dir.
    official = _write_inkling_v2_pack(
        isolated_library / f"Youssofal--{tail}",
        recipe,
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
    assert _cached_pack_repo_id(official) == repo
    assert hf_loader.resolve_model_path(repo) == official
    assert public_model_id_for_ref(official) == served
    drafter = optional_drafter_status(official, repo_id=repo)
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


def test_pull_model_fails_closed_if_downloaded_inkling_v2_fails_calibrated_identity(
    isolated_library, monkeypatch
):
    repo = "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-V2"
    dest = isolated_library / "Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed-V2"

    def fake_download_snapshot(**kwargs):
        _write_inkling_v2_pack(Path(kwargs["destination"]), "bare-speed-v2", calibrated=False)
        return Path(kwargs["destination"]), 123

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *a, **kw: ("a" * 40, {}))
    monkeypatch.setattr(hf_loader, "_query_repo_total_bytes", lambda *a, **kw: 123)
    monkeypatch.setattr(hf_loader, "_download_snapshot_with_structured_progress", fake_download_snapshot)

    with pytest.raises(RuntimeError, match="calibration"):
        hf_loader.pull_model(
            repo,
            cache_dir=isolated_library,
            progress_callback=lambda _event: None,
        )
    assert not (dest / hf_loader.SOURCE_MARKER_FILE).exists()


def test_pull_model_accepts_calibrated_inkling_v2_and_writes_marker(
    isolated_library, monkeypatch
):
    repo = "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-V2"
    dest = isolated_library / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed-V2"

    def fake_download_snapshot(**kwargs):
        _write_inkling_v2_pack(Path(kwargs["destination"]), "speed-v2", calibrated=True)
        return Path(kwargs["destination"]), 456

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *a, **kw: ("b" * 40, {}))
    monkeypatch.setattr(hf_loader, "_query_repo_total_bytes", lambda *a, **kw: 456)
    monkeypatch.setattr(hf_loader, "_download_snapshot_with_structured_progress", fake_download_snapshot)

    result = hf_loader.pull_model(
        repo,
        cache_dir=isolated_library,
        progress_callback=lambda _event: None,
    )
    assert Path(result["path"]) == dest
    assert (dest / hf_loader.SOURCE_MARKER_FILE).exists()
    assert hf_loader.cached_model_path(repo, cache_dir=isolated_library) == dest
