"""The census: what a checkpoint is, from its small files, and every reason to stop.

Each test starts from a synthetic upstream checkpoint written as headers only
(names, dtypes and shapes; no tensor data exists), so nothing here evaluates
a weight, at suite size or at release size.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mtplx.backends import candidate_shapes, signature
from mtplx.commands import forge_census
from mtplx.engine.tools import synth_source

HYPER_SHAPES = [shape for shape in candidate_shapes.SHAPES if shape.geometry().streams > 1]
SHARD = "model-00001-of-00001.safetensors"


def _checkpoint(folder: Path, shape=candidate_shapes.FLASH_NEXT, *, tiny: bool = True, name: str = "source", **options) -> Path:
    return synth_source.describe(folder / name, shape.config(tiny=tiny), **options)


def _edit_header(source: Path, edit) -> None:
    """Rewrite the shard's header after ``edit(header)`` changed it in place."""

    path = source / SHARD
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + size])
    edit(header)
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded)
    index = {name: SHARD for name in header if name != "__metadata__"}
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def _edit_json(source: Path, name: str, edit) -> None:
    path = source / name
    loaded = json.loads(path.read_text())
    edit(loaded)
    path.write_text(json.dumps(loaded))


def _stops(source: Path) -> str:
    return "\n".join(forge_census.take(source).stops)


# ------------------------------------------------------------------ passes


@pytest.mark.parametrize("shape", HYPER_SHAPES, ids=lambda shape: shape.name)
def test_every_candidate_shape_passes_at_suite_size(tmp_path, shape):
    census = forge_census.take(_checkpoint(tmp_path, shape))

    assert census.stops == []
    assert census.family == signature.QWEN4
    assert census.named is (shape is candidate_shapes.FLASH_NEXT)  # the one shape published under its own name
    # At suite size every size differs from every candidate's; the blocks still pick one.
    assert candidate_shapes.BY_NAME[census.candidate].without == shape.without
    assert census.draft_head["layers"] == shape.draft_layers
    assert census.vision["tensors"] == census.vision["tower_class_parameters"]
    assert census.lines()[-1] == "  GO: nothing is dropped or guessed"


@pytest.mark.parametrize("shape", HYPER_SHAPES, ids=lambda shape: shape.name)
def test_every_candidate_shape_passes_at_release_size(tmp_path, shape):
    """The model class, the loader's mapping and the tower agree with the
    shape's release config, tensor for tensor, with no weight in memory."""

    census = forge_census.take(_checkpoint(tmp_path, shape, tiny=False))

    assert census.stops == []
    assert census.candidate == shape.name and census.differences == ()
    assert census.geometry == shape.geometry()
    assert census.vision["tensors"] == 333  # the 27-block tower, whole (Law 1)


def test_the_publishers_layout_is_what_the_census_reads(tmp_path):
    """Hand-checked shapes of the suite-sized Flash-Next twin: the writer is
    not allowed to agree with the loader by construction alone."""

    tensors = forge_census.Source(_checkpoint(tmp_path)).tensors()
    layer = "model.language_model.layers.0"

    assert tensors["lm_head.weight"].shape == (128, 64)
    # 4 experts, gate rows then up rows (2 x 96), each reading the 64-wide trunk.
    assert tensors[f"{layer}.mlp.experts.gate_up_proj"].shape == (4, 192, 64)
    assert tensors[f"{layer}.mlp.experts.down_proj"].shape == (4, 64, 96)
    # A depthwise convolution, channels first: [channels, 1, kernel].
    assert tensors[f"{layer}.linear_attn.conv1d.weight"].shape[1:] == (1, 4)
    assert tensors["model.visual.patch_embed.proj.weight"].shape == (8, 3, 1, 2, 2)
    assert {t.dtype for name, t in tensors.items() if name.endswith("A_log")} == {"F32"}


def test_the_report_names_the_fast_paths_a_shape_does_not_get(tmp_path):
    census = forge_census.take(_checkpoint(tmp_path, candidate_shapes.DENSE_NGRAM, tiny=False))
    text = "\n".join(census.lines())

    assert (
        f"family: qwen4_exp, recognised by its contents (model_type '{candidate_shapes.UNSEEN_MODEL_TYPE}' is new)"
        in text
    )
    assert "candidate shape: dense-ngram (same sizes)" in text
    assert "stream_kernels: width is 5120, built for 2048 or 2560" in text
    assert "expert_lane" not in text  # no experts, so nothing to lose
    assert census.to_dict()["lane_plan"]["declined"]


def test_a_converted_pack_skips_the_dry_load(tmp_path):
    source = _checkpoint(tmp_path)
    _edit_json(source, "config.json", lambda config: config.update(quantization={"bits": 4, "group_size": 32}))

    census = forge_census.take(source)

    assert any("converted pack" in note for note in census.notes)
    assert not any(stop.startswith("trunk:") for stop in census.stops)


# ------------------------------------------------------------------- stops


def test_a_tensor_the_model_class_has_no_parameter_for_stops(tmp_path):
    source = _checkpoint(tmp_path)
    new = "model.language_model.layers.0.cross_gate.weight"
    _edit_header(source, lambda header: header.update({new: {"dtype": "BF16", "shape": [64], "data_offsets": [0, 128]}}))

    assert "trunk: 1 tensor(s) have no parameter in the model class, first language_model.model.layers.0.cross_gate.weight" in _stops(source)


def test_a_parameter_with_no_tensor_stops(tmp_path):
    source = _checkpoint(tmp_path)
    _edit_header(source, lambda header: header.pop("model.language_model.layers.0.linear_attn.out_proj.weight"))

    assert "trunk: 1 parameter(s) the model class builds have no tensor" in _stops(source)


def test_a_tensor_of_another_shape_stops(tmp_path):
    source = _checkpoint(tmp_path)

    def widen(header):
        header["lm_head.weight"]["shape"] = [128, 96]

    _edit_header(source, widen)

    assert "trunk: language_model.lm_head.weight is [128, 96], the model class builds [128, 64]" in _stops(source)


def test_tensors_of_a_block_we_do_not_map_stop(tmp_path):
    source = _checkpoint(tmp_path)
    extra = {f"audio_tower.layers.{index}.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]} for index in range(3)}
    _edit_header(source, lambda header: header.update(extra))

    assert "3 tensor(s) under audio_tower.layers.* belong to no block we map" in _stops(source)


def test_a_config_key_nothing_reads_stops(tmp_path):
    source = _checkpoint(tmp_path)

    def add(config):
        config["audio_config"] = {"depth": 2}
        config["text_config"]["router_temperature"] = 0.5

    _edit_json(source, "config.json", add)
    stops = _stops(source)

    assert "config key 'audio_config' is not read by anything" in stops
    assert "router_temperature" in stops


def test_a_declared_tower_with_no_tensors_stops(tmp_path):
    """Law 1: a pack built from this source would be blind."""

    source = synth_source.describe(tmp_path / "source", candidate_shapes.FLASH_NEXT.config(tiny=True), vision=False)

    assert "vision_config is declared and no vision tensor ships" in _stops(source)


def test_a_tower_tensor_missing_or_unknown_stops(tmp_path):
    source = _checkpoint(tmp_path)

    def swap(header):
        header["model.visual.blocks.0.adapter.weight"] = header.pop("model.visual.blocks.0.norm1.weight")

    _edit_header(source, swap)
    stops = _stops(source)

    assert "vision tower: 1 parameter(s) the model class builds have no tensor, first blocks.0.norm1.weight" in stops
    assert "vision tower: 1 tensor(s) have no parameter in the model class, first blocks.0.adapter.weight" in stops


def test_tower_rows_tapped_from_inner_blocks_stop(tmp_path):
    source = _checkpoint(tmp_path)
    _edit_json(source, "config.json", lambda config: config["vision_config"].update(deepstack_visual_indexes=[0]))

    assert "vision config: deepstack_visual_indexes is [0]" in _stops(source)


def test_a_tower_of_another_width_than_the_trunk_stops(tmp_path):
    source = _checkpoint(tmp_path)
    _edit_json(source, "config.json", lambda config: config["vision_config"].update(out_hidden_size=96))

    assert "the tower emits rows 96 wide, the trunk is 64" in _stops(source)


def test_an_ngram_shard_out_of_sequence_stops(tmp_path):
    source = _checkpoint(tmp_path)
    shard = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_{}.weight"
    _edit_header(source, lambda header: header.update({shard.format(5): header.pop(shard.format(1))}))

    assert "n-gram table of layer 0: shard numbers are not 0 to 1" in _stops(source)


def test_a_new_generation_with_another_sampler_than_we_would_apply_stops(tmp_path):
    source = _checkpoint(tmp_path, candidate_shapes.DENSE_NGRAM, name="Qwen4-27B")
    _edit_json(source, "generation_config.json", lambda sampler: sampler.update(temperature=0.7))

    census = forge_census.take(source)

    assert census.sampler["law"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert any("samples at" in stop and "the founder's call" in stop for stop in census.stops)


def test_a_model_type_nobody_has_seen_is_a_new_generation_whatever_its_folder_is_called(tmp_path):
    """A download folder carries no model's name; the config still says the
    checkpoint is new, and a new generation is never stamped with a guess."""

    source = _checkpoint(tmp_path, candidate_shapes.DENSE_NGRAM, name="download")
    _edit_json(source, "generation_config.json", lambda sampler: sampler.update(temperature=0.7))

    assert "the founder's call" in _stops(source)


def test_a_plain_trunk_without_its_draft_head_is_read_like_any_other(tmp_path):
    """The dense precedent under a new name, as a size that ships without MTP
    heads: nothing stops, and the missing head is said."""

    source = _checkpoint(tmp_path, candidate_shapes.DENSE_PLAIN, name="Qwen4-27B", draft_head=False)

    census = forge_census.take(source)

    assert census.stops == []
    assert (census.family, census.candidate, census.draft_head["present"]) == ("qwen3_5", "dense-plain", False)
    assert census.sampler["law"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}  # the newest dense law, by its name


def test_a_generation_whose_sampler_is_decided_keeps_it_and_says_so(tmp_path):
    """Upstream's generation config and the law we decided for a generation
    have differed before; that is a line in the report, not a reason to stop."""

    source = _checkpoint(tmp_path, name="Qwen3.8-Flash-Next")
    _edit_json(source, "generation_config.json", lambda sampler: sampler.update(temperature=0.7))

    census = forge_census.take(source)

    assert census.stops == []
    assert any("the law already decided for this generation" in note for note in census.notes)


def test_no_generation_config_is_the_family_law(tmp_path):
    source = _checkpoint(tmp_path)
    (source / "generation_config.json").unlink()

    census = forge_census.take(source)

    assert census.stops == [] and "family law applies" in census.sampler["summary"]


def test_a_template_the_parsers_were_not_written_for_stops(tmp_path):
    source = _checkpoint(tmp_path)
    (source / "chat_template.jinja").write_text("{{ messages }}<|im_start|><|im_end|><think></think>")

    stops = _stops(source)

    assert "chat template has no <tool_call>" in stops
    assert "chat template has no <think>" not in stops


def test_a_template_that_differs_from_the_reference_is_a_note_with_its_diff(tmp_path):
    source = _checkpoint(tmp_path)
    reference = synth_source.CHAT_TEMPLATE + "\n{#- an older line -#}"

    census = forge_census.take(source, reference_template=reference)

    assert census.stops == []
    assert census.template["diff"] and "differs from the reference" in census.template["summary"]


# -------------------------------------------------------------- draft head


def test_a_size_without_mtp_heads_is_served_plain_and_says_so(tmp_path):
    source = synth_source.describe(tmp_path / "source", candidate_shapes.DENSE_NGRAM.config(tiny=True), draft_head=False)

    census = forge_census.take(source)

    assert census.stops == []
    assert census.draft_head == {"present": False, "summary": "none in the repository"}
    assert any("no MTP head ships" in note for note in census.notes)


def test_the_heads_tensors_decide_its_depth_not_the_config(tmp_path):
    shape = candidate_shapes.TWO_LAYER_HEAD
    source = _checkpoint(tmp_path, shape)

    def one_layer(config):
        config["text_config"]["mtp_num_hidden_layers"] = 1
        config["text_config"]["mtp"]["num_hidden_layers"] = 1
        config["text_config"]["mtp"]["layer_types"] = ["full_attention"]

    _edit_json(source, "config.json", one_layer)
    census = forge_census.take(source)

    assert census.draft_head["layers"] == 2 and census.draft_head["declared_layers"] == 1
    assert any("the tensors decide" in note for note in census.notes)
    assert not any(stop.startswith("draft head:") for stop in census.stops)


def test_a_head_tensor_of_another_shape_stops(tmp_path):
    source = _checkpoint(tmp_path)

    def widen(header):
        header["mtp.fc_embedding.weight"]["shape"] = [64, 256]

    _edit_header(source, widen)

    assert "draft head: fc_embedding.weight is [64, 256], the model class builds [64, 64]" in _stops(source)


def test_no_config_is_one_stop(tmp_path):
    (tmp_path / "empty").mkdir()

    assert forge_census.take(tmp_path / "empty").stops == ["config.json is missing or is not an object"]
