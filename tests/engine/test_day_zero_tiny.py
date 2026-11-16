"""Every candidate shape, from a publisher's checkpoint to a pack that loads and runs.

The release-day pipeline at suite size, with real (random) tensors on disk:
the census reads the checkpoint, the forge's lane converts and packs it, the
vision tower is grafted, and the pack is loaded by the class the product's
loader picks for a ``model_type`` it has never seen.  Whatever a shape needs
that the pipeline lacks fails here, on a checkpoint of a few megabytes.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import pytest
from mlx_lm.utils import load_model

from mtplx import runtime
from mtplx.backends import candidate_shapes, signature
from mtplx.commands import forge, forge_census
from mtplx.commands import forge_day_zero as day_zero
from mtplx.commands import forge_qwen4_exp as lane
from mtplx.engine.tools import synth_source
from mtplx.vision.qwen3_vl_tower import Qwen3VLVisionTower

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="bfloat16 expert gathers need the GPU; the CPU has no exact full-model lane",
)

SHAPES = [shape for shape in candidate_shapes.SHAPES if shape.geometry().streams > 1]
#: A folder with tokenizer files, for the one test that runs mlx-lm's converter.
TOKENIZER = Path(os.environ.get("TINY_FLASH_NEXT_PACKS") or "/nonexistent") / "tiny-flash-next-long"
SPEED = day_zero.Pack(day_zero.OPTIMIZED_SPEED, day_zero.HYPER_TRUNK_RECIPES[day_zero.OPTIMIZED_SPEED])


def _load(pack):
    """The pack as the product loads it: its class by the config's contents, strictly."""

    config = json.loads((pack / "config.json").read_text())
    model, _config = load_model(pack, get_model_classes=lambda _config: runtime._model_classes_for_config(config))
    model.post_weight_load(pack)
    return model


def _day(tmp_path, source, pack=None) -> day_zero.Day:
    day = day_zero.Day(source=str(source), out=tmp_path / "day", model="Qwen 4 27B", packs=(SPEED,))
    day.results["download"] = {"path": str(source)}
    if pack is not None:
        day.results[f"build/{SPEED.slug}"] = {"path": str(pack)}
    return day


@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: shape.name)
def test_a_checkpoint_of_this_shape_becomes_a_pack_that_runs(tmp_path, shape):
    geometry = shape.geometry(tiny=True)
    source = synth_source.write(tmp_path / "source", shape.config(tiny=True), seed=5)
    assert forge_census.take(source).stops == []

    pack = tmp_path / "pack"
    report = lane.run_lane(source, pack, recipe=dict(SPEED.recipe))
    forge._ensure_vision_tower(source, pack)
    forge._validate_vision_payload(source, pack)

    # What the pack carries follows the shape, not Flash-Next.
    assert (report["ngram"] is not None) == (geometry.ngram is not None)
    assert (pack / lane.NGRAM_FILE).exists() == (geometry.ngram is not None)
    assert report["mtp"]["written"] is True
    assert day_zero._vision(_day(tmp_path, source, pack), SPEED)["tower"] is True  # Law 1, on the pack

    model = _load(pack)
    args = model.language_model.args
    assert signature.is_qwen4(json.loads((pack / "config.json").read_text()))
    assert (args.hidden_size, len(model.layers)) == (geometry.width, geometry.layers)
    assert model.attach_mtp(pack) is True
    assert len(model.language_model.mtp.layers) == shape.draft_layers

    logits = model(mx.array([[1, 2, 3, 4, 5, 6]]))
    mx.eval(logits)
    assert logits.shape == (1, 6, geometry.vocab)
    assert bool(mx.all(mx.isfinite(logits.astype(mx.float32))).item())
    Qwen3VLVisionTower.from_model_dir(str(pack))  # the grafted tower loads strictly


def test_a_size_without_mtp_heads_becomes_a_pack_that_decodes_plainly(tmp_path):
    """The written fallback, run: no head upstream, so no head and no depth in the pack."""

    shape = candidate_shapes.DENSE_NGRAM
    source = synth_source.write(tmp_path / "source", shape.config(tiny=True), seed=5, draft_head=False)
    census = forge_census.take(source)
    assert census.stops == [] and census.draft_head["present"] is False

    built = day_zero._build_without_head(_day(tmp_path, source), SPEED, family=signature.QWEN4)

    pack = tmp_path / "day" / "packs" / "Qwen4-27B-MTPLX-Optimized-Speed"
    assert built == {"path": str(pack), "draft_head": False, "mtp_depth_max": None, "lane": built["lane"]}
    assert not (pack / lane.MTP_FILE).exists()
    assert "mtp_file" not in json.loads((pack / "config.json").read_text())["mlx_lm_extra_tensors"]
    model = _load(pack)
    assert model.attach_mtp(pack) is False
    logits = model(mx.array([[1, 2, 3]]))
    mx.eval(logits)
    assert logits.shape == (1, 3, shape.geometry(tiny=True).vocab)
    Qwen3VLVisionTower.from_model_dir(str(pack))


@pytest.mark.skipif(not (TOKENIZER / "tokenizer.json").is_file(), reason="the converter loads a tokenizer: set TINY_FLASH_NEXT_PACKS")
def test_a_plain_trunk_under_a_new_name_is_converted_and_packed_under_the_familys_own(tmp_path):
    """The dense precedent published under a ``model_type`` nobody has seen:
    the forge's driver names its module from the config's contents, and the
    pack that comes out is a ``qwen3_5`` pack, which mlx-lm's own loader and
    every name check in the product already serve."""

    import mlx_lm.models.qwen3_5 as plain
    from mlx.utils import tree_flatten

    from mtplx.commands import forge_mixed_convert

    config = candidate_shapes.DENSE_PLAIN.config(tiny=True)
    del config["vision_config"]  # the text converter is under test; the forge grafts the tower afterwards
    source, pack = tmp_path / "source", tmp_path / "pack"
    source.mkdir()
    mx.random.seed(3)
    weights = dict(tree_flatten(plain.Model(plain.ModelArgs.from_dict(config)).parameters()))
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    (source / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"):
        shutil.copy2(TOKENIZER / name, source / name)
    alias = f"mlx_lm.models.{config['model_type']}"

    assert forge._renamed_plain_trunk(source) == signature.QWEN3_5
    sys.modules.pop(alias, None)
    try:
        recipe = {"body_bits": 4, "body_group_size": 32, "body_mode": "affine"}
        assert forge_mixed_convert.main(["--source", str(source), "--destination", str(pack), "--recipe-json", json.dumps(recipe)]) == 0
    finally:
        sys.modules.pop(alias, None)

    packed = json.loads((pack / "config.json").read_text())
    assert (packed["model_type"], packed["text_config"]["model_type"]) == ("qwen3_5", "qwen3_5_text")
    assert packed[signature.UPSTREAM_NAMES_KEY] == ["qwen4", "qwen4_text"]
    assert packed["quantization"]["bits"] == 4
    model, _config = load_model(pack)  # mlx-lm's own loader: no alias, no signature
    logits = model(mx.array([[1, 2, 3]]))
    mx.eval(logits)
    assert logits.shape == (1, 3, 128)
