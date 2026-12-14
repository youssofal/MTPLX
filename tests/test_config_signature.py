"""A checkpoint is recognised by what its config contains, not by its name.

Every candidate shape of a Qwen 4 27B is written under a ``model_type`` no
code knows; each must resolve to the family that builds it, and a config with
a key nothing reads must be refused instead of built with the key dropped.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mtplx.backends import candidate_shapes, signature
from mtplx.backends.geometry import FLASH_NEXT, Geometry

TREE = Path(__file__).resolve().parents[1]
HYPER = [shape for shape in candidate_shapes.SHAPES if shape is not candidate_shapes.DENSE_PLAIN]


@pytest.mark.parametrize("shape", candidate_shapes.SHAPES, ids=lambda shape: shape.name)
@pytest.mark.parametrize("tiny", [False, True], ids=["release", "tiny"])
def test_every_candidate_signs_as_the_family_that_builds_it(shape, tiny):
    found = signature.read(shape.config(tiny=tiny))
    expected = signature.QWEN3_5 if shape is candidate_shapes.DENSE_PLAIN else signature.QWEN4
    assert found is not None and found.family == expected
    assert found.unread == ()
    assert found.named is (shape is candidate_shapes.FLASH_NEXT)
    assert signature.family(shape.config(tiny=tiny)) == expected


def test_blocks_follow_the_keys_a_config_carries():
    blocks = {shape.name: signature.read(shape.config()).blocks for shape in candidate_shapes.SHAPES}
    assert signature.ROUTED_EXPERTS in blocks["flash-next"]
    assert signature.ROUTED_EXPERTS not in blocks["dense-ngram"]
    assert signature.NGRAM_ROWS in blocks["dense-ngram"]
    assert signature.NGRAM_ROWS not in blocks["dense-no-ngram"]
    assert signature.SELECTED_ROW_ATTENTION in blocks["dense-no-ngram"]
    assert signature.SELECTED_ROW_ATTENTION not in blocks["dense-ordinary-attention"]
    assert signature.HYPER_CONNECTIONS not in blocks["dense-plain"]


def test_flash_next_reads_as_the_reference_geometry():
    assert Geometry.from_config(candidate_shapes.FLASH_NEXT.config()) == FLASH_NEXT
    assert FLASH_NEXT.recurrent.conv_width == 10_240
    assert FLASH_NEXT.stream_width == 10_240
    assert FLASH_NEXT.attention_state_bytes_per_token == 24_576
    assert FLASH_NEXT.selected_rows.blocks == 512


def test_geometry_reads_every_block_a_candidate_has():
    dense = candidate_shapes.DENSE_NGRAM.geometry()
    assert dense.experts is None and dense.mlp_width == 14_336 and dense.ngram is not None
    assert candidate_shapes.DENSE_NO_NGRAM.geometry().ngram is None
    assert candidate_shapes.DENSE_ORDINARY_ATTENTION.geometry().selected_rows is None
    assert candidate_shapes.TWO_LAYER_HEAD.geometry().draft_head.layers == 2
    midsize = candidate_shapes.MIDSIZE_EXPERTS.geometry()
    assert (midsize.experts.count, midsize.experts.per_token, midsize.width) == (192, 8, 2048)
    plain = candidate_shapes.DENSE_PLAIN.geometry()
    assert plain.streams == 1 and plain.mlp_width == 17_408


@pytest.mark.parametrize("shape", HYPER, ids=lambda shape: shape.name)
def test_an_unknown_key_refuses_an_unnamed_config(shape):
    config = shape.config()
    config["text_config"]["hc_gate_schedule"] = "cosine"
    found = signature.read(config)
    assert found.unread == ("key 'hc_gate_schedule' is not read by any model class",)
    if found.named:
        # Flash-Next's own names are the family's: the key is reported, the pack still loads.
        assert signature.family(config) == signature.QWEN4
    else:
        assert signature.family(config) is None and not signature.is_qwen4(config)


@pytest.mark.parametrize(
    "key, value",
    [("hidden_act", "gelu"), ("mamba_ssm_dtype", "bfloat16"), ("mtp_use_dedicated_embeddings", True)],
)
def test_a_value_no_code_implements_refuses_an_unnamed_config(key, value):
    config = candidate_shapes.DENSE_NGRAM.config()
    config["text_config"][key] = value
    assert signature.family(config) is None
    assert key in signature.read(config).unread[0]


def test_a_draft_head_of_another_kind_is_not_read_as_ours():
    config = candidate_shapes.DENSE_NGRAM.config()
    config["text_config"]["mtp"]["layer_types"] = ["linear_attention"]
    assert signature.family(config) is None
    config = candidate_shapes.DENSE_NGRAM.config()
    config["text_config"]["mtp"]["mtp_use_hidden_state_from_layer"] = 12
    assert signature.family(config) is None


def test_half_a_hyper_connection_declaration_is_no_family():
    config = candidate_shapes.DENSE_NGRAM.config()
    del config["text_config"]["hc_lowrank"]
    assert signature.read(config) is None


def test_a_trunk_without_recurrent_layers_is_not_claimed():
    assert signature.read({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32}) is None
    assert signature.read({"model_type": "qwen3", "text_config": {"hidden_size": 4096}}) is None
    assert signature.read(None) is None and not signature.is_qwen4({})


def test_a_plain_trunk_whose_layers_break_the_interval_is_refused():
    config = candidate_shapes.DENSE_PLAIN.config()
    kinds = config["text_config"]["layer_types"]
    kinds[0], kinds[3] = kinds[3], kinds[0]
    assert signature.family(config) is None


def test_the_read_keys_are_the_model_classes_own():
    """A key listed as read that the class drops would be the silent failure."""

    from mlx_lm.models import qwen3_5

    from mtplx.models.qwen4_exp import TextArgs

    ours = {item.name for item in dataclasses.fields(TextArgs)}
    assert signature.read_keys(signature.QWEN4) <= ours
    assert ours - signature.read_keys(signature.QWEN4) <= signature._INERT_KEYS | {"expert_layout"}
    theirs = {item.name for item in dataclasses.fields(qwen3_5.TextModelArgs)}
    # layer_types is checked against the interval; the MTP patch reads the layer count.
    assert signature.read_keys(signature.QWEN3_5) - {"layer_types", "mtp_num_hidden_layers"} <= theirs


def test_the_published_flash_next_config_has_nothing_unread():
    found = signature.read({"model_type": "qwen4_exp", "text_config": dict(candidate_shapes.FLASH_NEXT_TEXT)})
    assert found.named and found.unread == ()


@pytest.mark.parametrize("layout", ["with_vision", "text_only"])
def test_qwen4_pack_metadata_hadamard_and_split_vocab_are_read_and_servable(tmp_path, layout):
    from mtplx import runtime
    from mtplx.artifacts import inspect_model
    from mtplx.models import qwen4_exp

    config = candidate_shapes.DENSE_NGRAM.config()
    config["text_config"]["hadamard"] = {"enabled": True, "mode": "lut4_lm", "block_size": 32}
    config["text_config"]["split_vocab"] = {"enabled": True, "modules": {}}
    if layout == "text_only":
        config = _text_only(config)

    found = signature.read(config)
    assert found is not None
    assert found.family == signature.QWEN4
    assert found.unread == ()
    assert signature.family(config) == signature.QWEN4
    assert runtime._model_classes_for_config(config) == (qwen4_exp.Model, qwen4_exp.ModelArgs)

    result = inspect_model(_pack_stub(tmp_path, config))
    assert result.family_signature == signature.QWEN4
    assert result.compatibility["arch_id"] == "qwen4-next"
    assert result.compatibility["can_run"] is True


@pytest.mark.parametrize("key", ["hadamard", "split_vocab"])
def test_plain_qwen35_unnamed_config_still_refuses_qwen4_pack_metadata(key):
    config = candidate_shapes.DENSE_PLAIN.config()
    config["text_config"][key] = {"enabled": True}
    found = signature.read(config)
    assert found is not None and found.family == signature.QWEN3_5
    assert any(key in msg for msg in found.unread)
    assert signature.family(config) is None


def test_nearest_names_the_candidate_or_the_missing_blocks():
    for shape in candidate_shapes.SHAPES:
        match, differences = candidate_shapes.nearest(shape.config())
        assert match is shape and differences == ()
    wider = copy.deepcopy(candidate_shapes.DENSE_NGRAM.config())
    wider["text_config"]["hidden_size"] = 4096
    match, differences = candidate_shapes.nearest(wider)
    assert match is candidate_shapes.DENSE_NGRAM
    assert differences[0] == "width: 4096 (candidate 5120)"
    three = copy.deepcopy(candidate_shapes.TWO_LAYER_HEAD.config())
    three["text_config"]["mtp"]["num_hidden_layers"] = 3
    match, differences = candidate_shapes.nearest(three)
    assert match is None and "draft head of 3" in differences[0]


def test_reading_a_signature_imports_no_model_code():
    """The server asks before it has set anything up; MLX must stay unloaded."""

    program = (
        "import sys, json\n"
        "from mtplx.backends import signature, geometry, candidate_shapes\n"
        "signature.read(candidate_shapes.DENSE_NGRAM.config())\n"
        "geometry.Geometry.from_config(candidate_shapes.MIDSIZE_EXPERTS.config())\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in ('mlx', 'mlx_lm', 'numpy') "
        "or m.startswith('mtplx.models'))))\n"
    )
    out = subprocess.run(
        [sys.executable, "-P", "-c", program],
        env={**os.environ, "PYTHONPATH": str(TREE)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []


# ---------------------------------------------------------------- through inspection


def _pack_stub(folder: Path, config: dict) -> Path:
    """The two files an inspection reads: the config and a trunk tensor."""

    import numpy as np
    from safetensors.numpy import save_file

    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(
        {"model.language_model.layers.0.mlp.down_proj.weight": np.ones((1,), dtype=np.float32)},
        folder / "model.safetensors",
    )
    return folder


@pytest.mark.parametrize("shape", candidate_shapes.SHAPES, ids=lambda shape: shape.name)
def test_inspection_serves_every_candidate_under_a_name_it_never_saw(tmp_path, shape):
    from mtplx.artifacts import inspect_model

    result = inspect_model(_pack_stub(tmp_path, shape.config()))

    plain = shape is candidate_shapes.DENSE_PLAIN
    assert result.family_signature == (signature.QWEN3_5 if plain else signature.QWEN4)
    assert result.compatibility["arch_id"] == ("qwen3-next-mtp" if plain else "qwen4-next")
    assert result.compatibility["recognized"] is True
    assert result.compatibility["can_run"] is True
    assert result.to_dict()["family_signature"] == result.family_signature


def _shipped_module(monkeypatch, name: str) -> None:
    """mlx-lm as an upgrade could ship it: a module of that name importable."""

    import importlib.machinery
    import types

    module = types.ModuleType(f"mlx_lm.models.{name}")
    module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, loader=None)
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _text_only(config: dict) -> dict:
    """A text-only release of the same trunk: the text config at the top."""

    flat = dict(config["text_config"])
    flat.update(model_type=config["model_type"], architectures=["QwenNextUnseenForCausalLM"])
    return flat


@pytest.mark.parametrize("layout", ["with_vision", "text_only"])
def test_a_qwen4_module_in_an_upgraded_mlx_lm_leaves_the_family_ours(tmp_path, monkeypatch, layout):
    """mlx-lm added ``qwen4_exp`` on 16 November 2026; an unseen future module may
    follow. Our loader builds a hyper-connection trunk with our class whatever
    mlx-lm ships, so the catalog must name our family for it too: before this,
    a text-only config under such a name was planned as ``generic-mtp`` around
    our model, off the family's lanes and engine."""

    from mtplx import runtime
    from mtplx.artifacts import inspect_model
    from mtplx.backends import registry
    from mtplx.models import qwen4_exp

    config = candidate_shapes.DENSE_NGRAM.config()
    unseen = candidate_shapes.UNSEEN_MODEL_TYPE
    assert config["model_type"] == unseen == "qwen_next_unseen"
    if layout == "text_only":
        config = _text_only(config)
    _shipped_module(monkeypatch, unseen)
    assert registry._mlx_lm_module_exists(unseen)

    result = inspect_model(_pack_stub(tmp_path, config))

    assert result.family_signature == signature.QWEN4
    assert result.compatibility["arch_id"] == "qwen4-next"
    assert result.compatibility["can_run"] is True
    assert runtime._model_classes_for_config(config) == (qwen4_exp.Model, qwen4_exp.ModelArgs)


def test_inspection_refuses_a_candidate_with_a_key_nothing_reads(tmp_path):
    from mtplx.artifacts import inspect_model

    config = candidate_shapes.DENSE_NGRAM.config()
    config["text_config"]["hc_gate_schedule"] = "cosine"
    result = inspect_model(_pack_stub(tmp_path, config))

    assert result.family_signature is None
    assert result.compatibility["can_run"] is False
    assert result.compatibility["runtime_compatibility"] == "unread-config-keys"
    assert "hc_gate_schedule" in result.compatibility["message"]


def test_the_loader_picks_the_class_from_the_contents():
    from mtplx import runtime
    from mtplx.models import qwen4_exp

    assert runtime._model_classes_for_config(candidate_shapes.DENSE_NGRAM.config()) == (
        qwen4_exp.Model,
        qwen4_exp.ModelArgs,
    )
    assert runtime._model_classes_for_config(candidate_shapes.DENSE_PLAIN.config()) is None
    unread = candidate_shapes.DENSE_NGRAM.config()
    unread["text_config"]["hc_gate_schedule"] = "cosine"
    assert runtime._model_classes_for_config(unread) is None


def test_a_plain_trunk_under_a_new_name_loads_through_the_module_that_reads_it():
    from mtplx import runtime

    config = candidate_shapes.DENSE_PLAIN.config(tiny=True)
    alias = f"mlx_lm.models.{config['model_type']}"
    sys.modules.pop(alias, None)
    try:
        assert runtime._install_architectures_declared_module_alias(config) is True
        assert sys.modules[alias].__name__ == "mlx_lm.models.qwen3_5"
    finally:
        sys.modules.pop(alias, None)


def test_a_plain_trunk_named_qwen4_takes_the_dense_contract_not_flash_nexts():
    """The family key is a behaviour contract of the trunk that runs: a name
    of the released Qwen 4 generation must not bring Flash-Next's preview
    ``qwen4_exp`` contract with it."""

    from mtplx.backends import descriptors

    name = "Qwen4-27B-MTPLX-Optimized-Speed"
    plain = {"recommended_backend": descriptors.QWEN3_NEXT_DESCRIPTOR.backend_id}
    hyper = {"recommended_backend": "qwen4_exp"}

    assert descriptors.model_family_from_inspection(plain, model_ref=name) == "qwen4"
    assert descriptors.model_family_from_inspection(hyper, model_ref=name) == "qwen4_exp"
    # A silent inspection states nothing: the name decides, as before.
    assert descriptors.model_family_from_inspection({}, model_ref=name) == "qwen4"
    assert descriptors.model_family_from_inspection(None, model_ref="Qwen3.8-Flash-Next-MTPLX-Bare-Speed") == "qwen4_exp"
    # Either way the sampler is the generation's law, never 0.6.
    assert descriptors.sampler_defaults_for_model(name, plain).temperature == 1.0
    assert descriptors.sampler_defaults_for_model(name, hyper).temperature == 1.0


def test_the_forge_treats_a_renamed_plain_trunks_head_as_the_plain_trunks():
    """The head of a plain hybrid trunk is stored with its norm gains as
    distances from one; the forge restores them only for trunks it recognises.
    Recognised by name alone, a renamed checkpoint would keep an unshifted
    head and draft at a few percent acceptance, with no error."""

    from mtplx.commands import forge

    assert forge._should_sanitize_extracted_mtp_weights(candidate_shapes.DENSE_PLAIN.config()) is True
    assert forge._should_sanitize_extracted_mtp_weights({"model_type": "qwen3_5"}) is True
    # A hyper-connection trunk has its own lane, which shifts its own norms.
    assert forge._should_sanitize_extracted_mtp_weights(candidate_shapes.DENSE_NGRAM.config()) is False
    assert forge._should_sanitize_extracted_mtp_weights({"model_type": "gemma4"}) is False


def test_a_renamed_plain_trunk_is_packed_under_the_familys_own_name():
    """Every name check in the product, and every released build, serves a
    ``qwen3_5`` pack. A plain trunk published under a new name loses nothing
    by the rename, because every key of its config is one that module reads."""

    upstream = candidate_shapes.DENSE_PLAIN.config()
    packed = signature.under_own_name(upstream)

    assert signature.renamed_plain_trunk(upstream) == signature.QWEN3_5
    assert (packed["model_type"], packed["text_config"]["model_type"]) == ("qwen3_5", "qwen3_5_text")
    assert packed[signature.UPSTREAM_NAMES_KEY] == sorted(
        [candidate_shapes.UNSEEN_MODEL_TYPE, candidate_shapes.UNSEEN_TEXT_MODEL_TYPE]
    )
    assert {k: v for k, v in packed["text_config"].items() if k != "model_type"} == {
        k: v for k, v in upstream["text_config"].items() if k != "model_type"
    }
    assert signature.read(packed).named is True and signature.renamed_plain_trunk(packed) is None
    assert upstream["model_type"] == candidate_shapes.UNSEEN_MODEL_TYPE  # the caller's config is not edited


def test_only_a_fully_read_plain_trunk_is_renamed():
    hyper = candidate_shapes.DENSE_NGRAM.config()
    assert signature.renamed_plain_trunk(hyper) is None
    assert signature.under_own_name(hyper) == hyper  # absent blocks stay absent under its own name

    unread = candidate_shapes.DENSE_PLAIN.config()
    unread["text_config"]["router_temperature"] = 0.5
    assert signature.renamed_plain_trunk(unread) is None
    assert signature.under_own_name(unread)["model_type"] == candidate_shapes.UNSEEN_MODEL_TYPE

    assert signature.renamed_plain_trunk({"model_type": "qwen3_5"}) is None
    assert signature.renamed_plain_trunk({"model_type": "gemma4"}) is None


def test_the_forge_converts_a_renamed_plain_trunk_with_the_driver_that_can_name_its_module(tmp_path):
    from mtplx.commands import forge

    renamed, known = tmp_path / "renamed", tmp_path / "known"
    for folder, config in ((renamed, candidate_shapes.DENSE_PLAIN.config()), (known, {"model_type": "qwen3_5"})):
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))

    assert forge._renamed_plain_trunk(renamed) == signature.QWEN3_5
    assert forge._renamed_plain_trunk(known) is None
    assert forge._renamed_plain_trunk(tmp_path / "missing") is None
