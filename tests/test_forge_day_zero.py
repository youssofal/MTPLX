"""The release-day command: its steps, its receipts, where it stops and where it waits.

The source is a synthetic checkpoint written as headers only and the build is
replaced by one that writes a header-only pack, so no weight is evaluated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mtplx.backends import candidate_shapes, signature
from mtplx.commands import forge_day_zero as day_zero
from mtplx.engine.tools import synth_source

SHARD = "model-00001-of-00001.safetensors"
SPEED = day_zero.Pack(day_zero.OPTIMIZED_SPEED, day_zero.HYPER_TRUNK_RECIPES[day_zero.OPTIMIZED_SPEED])


def _source(tmp_path: Path, **options) -> Path:
    return synth_source.describe(tmp_path / "source", candidate_shapes.DENSE_NGRAM.config(tiny=True), **options)


def _day(tmp_path: Path, source: Path, packs=(SPEED,)) -> day_zero.Day:
    return day_zero.Day(source=str(source), out=tmp_path / "day", model="Qwen 4 27B", packs=tuple(packs), base_model="Qwen/Qwen4-27B")


def _header(folder: Path) -> dict:
    raw = (folder / SHARD).read_bytes()
    return json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])


def _fake_build(day: day_zero.Day, pack: day_zero.Pack, *, drop: str | None = None) -> dict:
    """A pack as the forge leaves it, as far as headers go: the trunk under
    runtime names (irrelevant here) and the tower renamed, never repacked."""

    folder = day.out / "packs" / day.pack_name(pack)
    folder.mkdir(parents=True)
    tower = {
        # An FP16 sibling carries its tower in float16 (Law 1), as forge_fp16 writes it.
        "vision_tower." + name[len("model.visual.") :]: {**info, "dtype": "F16"} if pack.half_floats else info
        for name, info in _header(day.local_source).items()
        if name.startswith("model.visual.") and name != drop
    }
    encoded = json.dumps({"language_model.model.norm.weight": {"dtype": "BF16", "shape": [64], "data_offsets": [0, 128]}, **tower}).encode()
    (folder / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"language_model.model.norm.weight": "model.safetensors", **{name: "model.safetensors" for name in tower}}})
    )
    (folder / "config.json").write_text((day.local_source / "config.json").read_text())
    return {"path": str(folder), "draft_head": True, "mtp_depth_max": 3}


def _run(day: day_zero.Day, **options) -> tuple[int, str]:
    said: list[str] = []
    return day_zero.execute(day, say=said.append, **options), "\n".join(said)


def test_the_plan_lists_every_step_in_order(tmp_path):
    quality = day_zero.Pack(day_zero.OPTIMIZED_QUALITY, {})
    day = _day(tmp_path, _source(tmp_path), packs=(SPEED, quality))

    names = [step.name for step in day_zero.steps(day)]
    code, text = _run(day, plan_only=True)

    assert names == [
        "census", "download",
        "build/optimized-speed", "vision/optimized-speed", "heads/optimized-speed", "gate/optimized-speed",
        "rows/optimized-speed",
        "build/optimized-quality", "vision/optimized-quality", "heads/optimized-quality", "gate/optimized-quality",
        "rows/optimized-quality",
        "texts", "publish",
    ]  # fmt: skip
    assert code == 0 and not (day.out / "receipts").exists()
    assert all(name in text for name in names)


def test_a_census_stop_ends_the_day_before_anything_is_fetched(tmp_path):
    source = _source(tmp_path)
    config = json.loads((source / "config.json").read_text())
    config["text_config"]["router_temperature"] = 0.5
    (source / "config.json").write_text(json.dumps(config))

    code, text = _run(_day(tmp_path, source))

    assert code == 1
    assert "STOP     census" in text and "router_temperature" in text
    assert not (tmp_path / "day" / "receipts").exists()


def test_the_day_runs_to_the_first_handoff_and_resumes_from_its_receipts(tmp_path, monkeypatch):
    built: list[str] = []

    def build(day, pack):
        built.append(pack.kind)
        return _fake_build(day, pack)

    monkeypatch.setattr(day_zero, "_build", build)
    day = _day(tmp_path, _source(tmp_path))

    code, text = _run(day)

    assert code == 3  # waiting for a line a person runs
    assert "done     vision/optimized-speed" in text
    assert "WAITING  gate/optimized-speed" in text and "MTPLX_NATIVE_ENGINE=0" in text
    # Both arms answer to the id the pack will have in the catalog, not to another model's.
    assert "--arm-model-id cand=mtplx-qwen4-27b-optimized-speed --arm-model-id candoff=mtplx-qwen4-27b-optimized-speed" in text
    census = json.loads(day.receipt("census").read_text())
    assert census["result"]["candidate"] == "dense-ngram" and census["seconds"] >= 0
    assert json.loads(day.receipt("vision/optimized-speed").read_text())["result"]["tower"] is True

    code, text = _run(_day(tmp_path, tmp_path / "source"))  # a new process, the same folder

    assert code == 3 and built == [day_zero.OPTIMIZED_SPEED]  # built once
    assert "done     build/optimized-speed" in text and "earlier" in text


SPEED_FP16 = day_zero.Pack("Optimized Speed FP16", {**SPEED.recipe, "body_dtype": "fp16"})


def test_an_fp16_sibling_without_its_parent_stops_instead_of_being_mislabelled(tmp_path, monkeypatch):
    """The family's lane writes the checkpoint's own float type whatever the recipe says; the sibling is
    derived from its parent's pack, so without the parent among the day's packs nothing is built."""

    from mtplx.commands import forge_qwen4_exp

    monkeypatch.setattr(forge_qwen4_exp, "run_lane", lambda *args, **kwargs: pytest.fail("built a mislabelled pack"))
    day = _day(tmp_path, _source(tmp_path), packs=(SPEED_FP16,))

    code, text = _run(day)

    assert SPEED_FP16.half_floats and SPEED_FP16.detail.endswith("For M1 and M2 Macs.")
    assert code == 1 and "STOP     build/optimized-speed-fp16" in text
    assert "is derived from its parent's pack; name 'Optimized Speed' among the day's packs too" in text
    assert not (day.out / "packs").exists()


def _write_safetensors(path: Path, tensors: dict) -> None:
    header, offset, blobs = {}, 0, []
    for name, (dtype, array) in tensors.items():
        blob = np.ascontiguousarray(array).tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    encoded = json.dumps(header).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + b"".join(blobs))


def _fake_build_with_bytes(day: day_zero.Day, pack: day_zero.Pack) -> dict:
    """A parent pack with real bytes (an FP16 sibling reads them): a packed weight, a norm, the tower."""

    folder = day.out / "packs" / day.pack_name(pack)
    folder.mkdir(parents=True)
    tensors = {
        "language_model.model.layers.0.mlp.down_proj.weight": ("U32", (np.arange(8, dtype=np.uint64) * 2654435761 % 2**32).astype(np.uint32)),
        "language_model.model.norm.weight": ("BF16", np.full(64, 0x3F80, dtype=np.uint16)),  # 1.0
    }
    for name, info in _header(day.local_source).items():
        if name.startswith("model.visual."):
            tensors["vision_tower." + name[len("model.visual.") :]] = ("BF16", np.full(info["shape"], 0x3C00, dtype=np.uint16))
    _write_safetensors(folder / "model.safetensors", tensors)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: "model.safetensors" for name in tensors}}))
    (folder / "config.json").write_text((day.local_source / "config.json").read_text())
    (folder / "mtplx_runtime.json").write_text(
        json.dumps({"recommended_profile": "turbo", "forge_provenance": {"forge_recipe": dict(pack.recipe)}})
    )
    return {"path": str(folder), "draft_head": True, "mtp_depth_max": 3, "recommended_profile": "turbo"}


def test_an_fp16_sibling_is_derived_from_its_parent_and_described_only_after_it_matches_it(tmp_path, monkeypatch):
    """M1 and M2 owners get the parent's model, its packed weights byte for byte: the sibling is derived
    after its parent is built, carries an F16 tower (Law 1), states its parent's rows, and nothing is
    written about it until it has been compared with its parent."""

    real_build = day_zero._build
    monkeypatch.setattr(day_zero, "_build", lambda day, pack: real_build(day, pack) if pack.half_floats else _fake_build_with_bytes(day, pack))
    day = _day(tmp_path, _source(tmp_path), packs=(SPEED, SPEED_FP16))
    assert [step.name for step in day_zero.steps(day)][2:12] == [
        "build/optimized-speed", "vision/optimized-speed", "heads/optimized-speed", "gate/optimized-speed",
        "rows/optimized-speed",
        "build/optimized-speed-fp16", "vision/optimized-speed-fp16", "heads/optimized-speed-fp16",
        "gate/optimized-speed-fp16", "rows/optimized-speed-fp16",
    ]  # fmt: skip
    rows = {"peak_memory_gib": 24.5, "measured_on": "16 November 2026", "rows": [{"run": "Coding task", "value": "70.1 tok/s", "source": "rows/x#flappy-cold"}]}
    for kind, payload in (("gate", {"same": True}), ("rows", rows)):
        (day.out / kind).mkdir(parents=True)
        (day.out / kind / "optimized-speed.json").write_text(json.dumps(payload))

    code, text = _run(day)

    assert code == 3 and "done     build/optimized-speed-fp16" in text and "done     vision/optimized-speed-fp16" in text
    assert "WAITING  gate/optimized-speed-fp16" in text
    assert "quality_fp16_parent_logitdiff_20260707.py --parent" in text and "optimized-speed-fp16-against-parent.json" in text
    assert "--arm-model-id cand=mtplx-qwen4-27b-optimized-speed-fp16" in text
    parent, sibling = (day.out / "packs" / name for name in ("Qwen4-27B-MTPLX-Optimized-Speed", "Qwen4-27B-MTPLX-Optimized-Speed-FP16"))
    assert json.loads(day.receipt("vision/optimized-speed-fp16").read_text())["result"]["dtypes"] == ["F16"]
    raw = {folder: (folder / "model.safetensors").read_bytes() for folder in (parent, sibling)}
    assert len(raw[parent]) == len(raw[sibling])
    stamp = json.loads((sibling / "mtplx_runtime.json").read_text())
    assert stamp["precision_variant"] == "fp16" and stamp["public_model_id"] == "mtplx-qwen4-27b-optimized-speed-fp16"
    built = json.loads(day.receipt("build/optimized-speed-fp16").read_text())["result"]
    assert built["derived_from"] == str(parent) and built["recommended_profile"] == "turbo" and built["fp16"]["values"]["overflow"] == 0

    (day.out / "gate" / "optimized-speed-fp16.json").write_text(json.dumps({"same": True}))
    code, text = _run(day)
    assert code == 1 and "not compared with its parent yet" in text and not (day.out / "texts").exists()
    assert json.loads((day.out / "rows" / "optimized-speed-fp16.json").read_text())["inherited_from"] == "Optimized Speed"

    (day.out / "gate" / "optimized-speed-fp16-against-parent.json").write_text(json.dumps({"passed": True, "argmax_agreement": 1.0}))
    code, text = _run(day)

    assert code == 3 and "WAITING  publish" in text and "hf upload Youssofal/Qwen4-27B-MTPLX-Optimized-Speed-FP16" in text
    entries = (day.out / "texts" / "catalog-entries.py.txt").read_text()
    assert 'id="qwen4-27b-optimized-speed-fp16"' in entries and "recommended_tiers=frozenset({LEGACY_TIER})" in entries


def test_a_disk_that_cannot_hold_the_packs_and_the_reserve_stops_the_day_before_any_build(tmp_path, monkeypatch):
    """A source already on disk skipped the disk check: its packs were then
    written into the space a serving Mac needs for its session cache."""

    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: usage(4000 * 2**30, 3990 * 2**30, 10 * 2**30))
    monkeypatch.setattr(day_zero, "_build", lambda day, pack: pytest.fail("built on a full disk"))
    day = _day(tmp_path, _source(tmp_path))

    code, text = _run(day)

    assert code == 1 and "STOP     download" in text
    assert "the disk has 10 GiB free" in text and "a 24 GiB reserve" in text
    assert SPEED.share_of_source == pytest.approx(0.35) and day_zero.Pack("Optimized Quality", {"body_bits": 8}).share_of_source == pytest.approx(0.6)


def test_through_stops_after_the_named_step(tmp_path):
    day = _day(tmp_path, _source(tmp_path))

    code, text = _run(day, through="download")

    assert code == 0 and "build/" not in text
    assert json.loads(day.receipt("download").read_text())["result"]["fetched"] is False


def test_a_draft_head_norm_that_missed_its_plus_one_stops_the_day(tmp_path, monkeypatch):
    """The 35B-A3B's kind of defect on a Qwen 4 day: one zero-centred head gain stored without its +1 beside
    the others done right. The day stops at its own step, before the gate, with the tensor's name
    (forge_head_norms reads the real files; its own tests cover the values and conventions; here the wiring)."""

    from mtplx.commands import forge_head_norms

    upstream = {key: (np.full(8, mean, dtype=np.float32), "BF16") for key, mean in (
        ("mtp.layers.0.input_layernorm.weight", 0.905), ("mtp.layers.0.post_attention_layernorm.weight", 0.87),
        ("mtp.layers.0.self_attn.q_norm.weight", 0.767), ("mtp.layers.0.self_attn.k_norm.weight", 0.742),
        ("mtp.norm.weight", 2.925), ("mtp.pre_fc_norm_hidden.weight", -0.506), ("mtp.pre_fc_norm_embedding.weight", -0.727))}
    by_the_converter = forge_head_norms.qwen4_zero_centred()
    shipped = {
        key: (values + (1.0 if key.endswith(by_the_converter) and not key.endswith(forge_head_norms.QWEN4_LOAD_SHIFTED)
                        and "k_norm" not in key else 0.0), dtype)
        for key, (values, dtype) in upstream.items()
    }
    monkeypatch.setattr(day_zero, "_build", lambda day, pack: _fake_build(day, pack))
    monkeypatch.setattr(forge_head_norms, "headers_only", lambda folder: False)
    monkeypatch.setattr(forge_head_norms, "head_norms", lambda folder: upstream if Path(folder).name == "source" else shipped)

    code, text = _run(_day(tmp_path, _source(tmp_path)))

    assert code == 1
    assert "done     vision/optimized-speed" in text and "STOP     heads/optimized-speed" in text
    assert "mtp.layers.0.self_attn.k_norm.weight" in text and "the +1 is missing" in text
    assert "input_layernorm" not in text.split("STOP     heads/optimized-speed", 1)[1]
    assert "done     gate/optimized-speed" not in text


def test_a_synthetic_source_has_no_head_values_and_its_receipt_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(day_zero, "_build", lambda day, pack: _fake_build(day, pack))
    day = _day(tmp_path, _source(tmp_path))

    _run(day)

    assert json.loads(day.receipt("heads/optimized-speed").read_text())["result"] == {
        "draft_head": True, "checked": False, "why": "the source is a synthetic headers-only checkpoint"}


def test_a_pack_that_lost_a_tower_tensor_stops_the_day(tmp_path, monkeypatch):
    """Law 1, proven on the pack that would be uploaded."""

    monkeypatch.setattr(day_zero, "_build", lambda day, pack: _fake_build(day, pack, drop="model.visual.merger.norm.weight"))

    code, text = _run(_day(tmp_path, _source(tmp_path)))

    assert code == 1
    assert "STOP     vision/optimized-speed" in text
    assert "1 tower tensor(s) missing from the pack, first merger.norm.weight" in text


def test_the_texts_are_written_once_the_gate_and_the_rows_are_in(tmp_path, monkeypatch):
    monkeypatch.setattr(day_zero, "_build", _fake_build)
    day = _day(tmp_path, _source(tmp_path))
    assert _run(day)[0] == 3

    (day.out / "gate").mkdir()
    (day.out / "gate" / "optimized-speed.json").write_text(json.dumps({"same": True, "cells": ["flappy-cold", "image-0"]}))
    code, text = _run(day)
    assert code == 3 and "WAITING  rows/optimized-speed" in text

    (day.out / "rows").mkdir()
    (day.out / "rows" / "optimized-speed.json").write_text(
        json.dumps(
            {
                "peak_memory_gib": 24.5,
                "measured_on": "16 November 2026",
                "rows": [{"run": "Coding task", "value": "70.1 tok/s", "source": "rows/x/01-cand/boot.json#flappy-cold"}],
            }
        )
    )
    code, text = _run(day)

    assert code == 3 and "WAITING  publish" in text and "the founder's word" in text
    assert "hf upload Youssofal/Qwen4-27B-MTPLX-Optimized-Speed" in text
    texts = day.out / "texts"
    assert 'id="qwen4-27b-optimized-speed"' in (texts / "catalog-entries.py.txt").read_text()
    assert 'id: "qwen4-27b-optimized-speed"' in (texts / "catalog-entries.swift.txt").read_text()
    card = (day.out / "packs" / "Qwen4-27B-MTPLX-Optimized-Speed" / "README.md").read_text()
    assert "pipeline_tag: image-text-to-text" in card and "| Coding task | 70.1 tok/s |" in card
    assert "base_model: Qwen/Qwen4-27B" in card


def test_no_text_is_written_about_a_pack_whose_answers_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(day_zero, "_build", _fake_build)
    day = _day(tmp_path, _source(tmp_path))
    _run(day)
    for kind, payload in (("gate", {"same": False}), ("rows", {"peak_memory_gib": 1.0, "rows": []})):
        (day.out / kind).mkdir()
        (day.out / kind / "optimized-speed.json").write_text(json.dumps(payload))

    code, text = _run(day)

    assert code == 1 and "the engine changed an answer" in text
    assert not (day.out / "texts").exists()


def test_a_size_without_heads_is_not_sent_to_the_drafted_build(tmp_path, monkeypatch):
    lanes: list[str] = []
    monkeypatch.setattr(day_zero, "_build_without_head", lambda day, pack, family: lanes.append(family) or _fake_build(day, pack))
    day = _day(tmp_path, _source(tmp_path, draft_head=False))

    code, _text = _run(day, through="build/optimized-speed")

    assert code == 0 and lanes == [signature.QWEN4]


@pytest.mark.parametrize("shape", [candidate_shapes.DENSE_NGRAM, candidate_shapes.MIDSIZE_EXPERTS], ids=lambda shape: shape.name)
def test_the_forge_sends_an_unseen_hyper_connection_checkpoint_to_its_own_lane(tmp_path, shape):
    """``forge build`` picks its convert lane from the probe: a checkpoint
    under a name nobody has seen must still reach the lane that can build it."""

    from mtplx.commands import forge

    source = synth_source.describe(tmp_path / "source", shape.config(tiny=True))
    probe = forge.probe_source(str(source))

    assert probe["forgeable"] is True, probe
    assert probe["has_mtp_weights"] is True
    assert probe["source_format"] == forge.SOURCE_BF16_NATIVE
    assert probe["recommended_backend"] == "qwen4_exp"


def test_a_float16_sibling_is_described_for_the_macs_it_is_for(tmp_path, monkeypatch):
    """M1 and M2 have no native bfloat16; their sibling pack is a legacy-tier entry."""

    sibling = day_zero.Pack("Optimized Speed FP16", {**SPEED.recipe, "body_dtype": "fp16"})
    assert sibling.half_floats and not SPEED.half_floats
    assert sibling.slug == "optimized-speed-fp16"
    assert sibling.detail == "4-bit dynamic quant. Great coding speeds and good quality. For M1 and M2 Macs."

    monkeypatch.setattr(day_zero, "_build", _fake_build)
    day = _day(tmp_path, _source(tmp_path), packs=(sibling,))
    _run(day)
    for kind, payload in (
        ("gate", {"same": True}),
        ("rows", {"peak_memory_gib": 25.5, "rows": [{"run": "Coding task", "value": "40.0 tok/s", "source": "rows/x#flappy-cold"}]}),
    ):
        (day.out / kind).mkdir()
        (day.out / kind / f"{sibling.slug}.json").write_text(json.dumps(payload))
    _run(day)

    assert "recommended_tiers=frozenset({LEGACY_TIER})" in (day.out / "texts" / "catalog-entries.py.txt").read_text()
    assert "recommendedFor: [.legacyApple]" in (day.out / "texts" / "catalog-entries.swift.txt").read_text()


def test_a_hyper_connection_trunk_gets_its_three_packs_and_their_fp16_siblings():
    packs = day_zero.packs_for(signature.QWEN4, None)
    three = [day_zero.OPTIMIZED_SPEED, day_zero.BARE_SPEED, day_zero.OPTIMIZED_QUALITY]

    assert [pack.kind for pack in packs] == three + [kind + " FP16" for kind in three]  # parents first
    assert [pack.half_floats for pack in packs] == [False] * 3 + [True] * 3
    assert all(pack.recipe["ngram"] == {"bits": 4, "group_size": 32} for pack in packs)
    assert [pack.recipe["recommended_profile"] for pack in packs] == ["turbo", "turbo", "sustained"] * 2
    assert packs[3].share_of_source == pytest.approx(0.35 * day_zero.FP16_SIBLING_SHARE_OF_PARENT)


def _packing(decision, base):
    """A packing rule's answer as ``(bits, group)``, or None for a module kept in its float type."""

    if decision is False:
        return None
    return base if decision is True else (int(decision["bits"]), int(decision["group_size"]))


@pytest.mark.parametrize(
    "kind, published",
    [(day_zero.OPTIMIZED_SPEED, "optimized-speed"), (day_zero.BARE_SPEED, "bare-speed")],
)
def test_a_speed_recipe_packs_every_module_as_the_published_flash_next_pack_of_that_name(kind, published):
    """Both Flash-Next speed packs were converted outside the forge and record
    no recipe. Their packing is written down module by module where the
    synthetic real-geometry model mirrors them (from the packs' own configs
    and sidecar headers); a new model's pack of the same name is packed the
    same way, in the trunk and in the draft head."""

    from mlx.utils import tree_flatten

    from mtplx.commands import forge_qwen4_exp as lane
    from mtplx.engine.tools import synth_flash_next as synth
    from mtplx.models.qwen4_exp import Model, ModelArgs, Qwen4ExpMTP

    recipe = dict(day_zero.HYPER_TRUNK_RECIPES[kind])
    sizes = lane.recipe_params(recipe)
    base = (sizes["body_bits"], sizes["body_group"])
    assert base == (4, synth.base_group_size(published))

    model = Model(ModelArgs.from_dict(synth.pack_config(synth.text_config(), {})))  # release sizes; nothing is evaluated
    ours, theirs = lane.body_rule(model, recipe), synth.trunk_rule(published, model)
    modules = list(model.named_modules())
    assert len(modules) > 1000
    for path, module in modules:
        assert _packing(ours(path, module), base) == _packing(theirs(path, module), base), path

    head_keys = [key for key, _ in tree_flatten(Qwen4ExpMTP(model.language_model.args).parameters()) if key.endswith(".weight")]
    assert any("switch_mlp." in key for key in head_keys)
    for key in head_keys:
        packed = lane.mtp_module_rule(
            key,
            mtp_bits=sizes["mtp_bits"],
            mtp_group=sizes["mtp_group"],
            qsa_8bit=bool(recipe.get("qwen4_qsa_8bit")),
            overrides=lane.head_overrides(recipe),
        )
        assert packed == synth.draft_head_rule(published, key), key


def test_a_plain_trunk_reuses_the_recipe_recorded_in_a_published_pack(tmp_path):
    published = tmp_path / "Qwen3.8-27B-MTPLX-Optimized-Speed"
    published.mkdir()
    recipe = {"body_bits": 4, "body_group_size": 32, "module_overrides": [{"suffix": "lm_head", "bits": 8, "group_size": 64}]}
    (published / "mtplx_runtime.json").write_text(json.dumps({"forge_provenance": {"forge_recipe": recipe}}))

    with pytest.raises(day_zero.Stop, match="name the packs"):
        day_zero.packs_for(signature.QWEN3_5, None)
    (pack,) = day_zero.packs_for(signature.QWEN3_5, [f"Optimized Speed={published}"])

    assert pack.kind == "Optimized Speed" and pack.slug == "optimized-speed"
    # The recorded recipe, and the profile the pack it follows is served under.
    assert pack.recipe == {**recipe, "recommended_profile": "turbo"}


def test_a_pack_that_records_no_recipe_is_not_followed(tmp_path):
    """A pack converted outside the forge records an empty recipe. Following
    it would build the lane's defaults under that pack's name."""

    published = tmp_path / "Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
    published.mkdir()
    (published / "mtplx_runtime.json").write_text(json.dumps({"forge_provenance": {"forge_recipe": {}}}))

    with pytest.raises(day_zero.Stop, match="records no recipe"):
        day_zero.packs_for(signature.QWEN4, [f"Bare Speed={published}"])


def test_a_speed_pack_of_a_model_with_a_new_name_is_stamped_turbo_by_its_recipe(tmp_path):
    """The launcher promotes a list of known ids to turbo. A new model's pack
    is on no list: without its recipe's word it would be stamped, and served,
    on the slower default in silence."""

    from mtplx.commands import forge

    pack = tmp_path / "Qwen4-27B-MTPLX-Optimized-Speed"
    pack.mkdir()
    speed = day_zero.HYPER_TRUNK_RECIPES[day_zero.OPTIMIZED_SPEED]
    quality = day_zero.HYPER_TRUNK_RECIPES[day_zero.OPTIMIZED_QUALITY]

    assert forge._recommended_profile_stamp(pack, best_depth=3, recipe={}) == "sustained"  # what a new name got before
    assert forge._recommended_profile_stamp(pack, best_depth=3, recipe=dict(speed)) == "turbo"
    assert forge._recommended_profile_stamp(pack, best_depth=2, recipe=dict(quality)) == "sustained"
    assert forge._recommended_profile_stamp(pack, best_depth=0, recipe=dict(speed)) == "stable"  # no depth won
    assert forge._recommended_profile_stamp(pack, best_depth=3, recipe={"recommended_profile": "fastest"}) == "sustained"


def test_the_scored_window_checks_the_stamped_profile_against_the_other(tmp_path, monkeypatch):
    def build(day, pack):
        return {**_fake_build(day, pack), "recommended_profile": "turbo"}

    monkeypatch.setattr(day_zero, "_build", build)
    day = _day(tmp_path, _source(tmp_path))
    _run(day)
    (day.out / "gate").mkdir()
    (day.out / "gate" / "optimized-speed.json").write_text(json.dumps({"same": True}))

    _code, text = _run(day)

    assert "served turbo, as stamped" in text and "candp=--profile sustained" in text
    assert "--arm-model-id candp=mtplx-qwen4-27b-optimized-speed" in text
