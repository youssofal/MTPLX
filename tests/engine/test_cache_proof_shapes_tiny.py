"""Cache hit, miss and restore through the whole server, on a tiny pack of every Qwen 4 shape.

Each candidate shape with hyper-connections (``mtplx/backends/candidate_shapes.py``,
Flash-Next's own included) is built the release day's way at suite size: a
publisher-layout checkpoint with the real vocabulary, the forge's lane, the
grafted vision tower, and a runtime stamp naming the profile and depth the
day's verify step would. Its pack is then served by the tree's own server in
three processes of their own, one after another, each with its own HOME and
request log and all three on one SSD folder: the engine off, on, then off.
Each process runs the cache proof cell (``mtplx/engine/tools/cache_proof.py``):
a cold read, a memory hit, an SSD restore, short restored turns, a long prompt
and its follow-up, two conversations with title requests between turns and
then at the same moment, a tool turn, an image turn, a reasoning turn, and the
restart case, in which each new process restores every conversation the ones
before it saved and must give their answers (saved with the engine off and
restored with it on, and the reverse).

Needs the GPU and ``TINY_FLASH_NEXT_PACKS`` (for the real tokenizer); a big job.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import pytest

from mtplx.backends import candidate_shapes, fences
from mtplx.commands import forge
from mtplx.commands import forge_day_zero as day_zero
from mtplx.commands import forge_qwen4_exp as lane
from mtplx.engine.tools import cache_proof, synth_source

TOKENIZER = Path(os.environ.get("TINY_FLASH_NEXT_PACKS") or "/nonexistent") / "tiny-flash-next-long"

pytestmark = [
    pytest.mark.skipif(not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU"),
    pytest.mark.skipif(not (TOKENIZER / "tokenizer.json").is_file(), reason="set TINY_FLASH_NEXT_PACKS (the real tokenizer)"),
]

SHAPES = [shape for shape in candidate_shapes.SHAPES if shape.geometry().streams > 1]
SPEED = day_zero.Pack(day_zero.OPTIMIZED_SPEED, day_zero.HYPER_TRUNK_RECIPES[day_zero.OPTIMIZED_SPEED])
BOOTS = (("01-engine-off", "0"), ("02-engine-on", "auto"), ("03-engine-off", "0"))
#: What the day's verify step stamps on a hyper-connection Speed pack whose
#: drafts pay (forge._stamp_runtime_metadata): the turbo profile at depth 3,
#: the family's sampler, the head's contract. Random weights pay nothing, so
#: the stamp is written here rather than measured; it is a fixture.
STAMP = {
    "recommended_profile": "turbo",
    "mtp_depth_max": 3,
    "sampler": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "mtp_contract": {
        "base_hidden_variant": "post_norm",
        "concat_order": "embedding_hidden",
        "hidden_variant": "post_norm",
        "mtp_position_mode": "cache",
        "mtp_quant_group_size": 64,
        "mtp_quant_mode": "affine",
    },
    "artifact_role": "forge-local",
    "fixture": "tests/engine/test_cache_proof_shapes_tiny.py",
}
#: The one fault a shape outside the compiled verify step may show: its rounds
#: run on MLX's own forward, counted (mtplx/backends/fences.py says why).
OFF_LANE_FAULT = "rounds off the compiled lane: {'no_compiled_lane'"


def build_pack(shape, folder: Path) -> Path:
    """A servable suite-sized pack of ``shape``, built as on release day."""

    config = shape.config(tiny=True)
    text = config["text_config"]
    if "heads_per_ngram" in text:
        text["heads_per_ngram"] = 1  # the table packs in groups of 32 (test_day_zero_tiny)
    text.update(vocab_size=248_320, eos_token_id=248_044, bos_token_id=248_044)
    source = synth_source.write(folder / "source", config, seed=5, tokenizer_from=TOKENIZER)
    pack = folder / "pack"
    lane.run_lane(source, pack, recipe=dict(SPEED.recipe))
    forge._ensure_vision_tower(source, pack)
    forge._validate_vision_payload(source, pack)
    (pack / "mtplx_runtime.json").write_text(json.dumps(STAMP, indent=2))
    return pack


@pytest.fixture(scope="module", params=SHAPES, ids=lambda shape: shape.name)
def window(request, tmp_path_factory):
    from cache_proof_server import run_isolated

    shape = request.param
    root = tmp_path_factory.mktemp(f"cache-{shape.name}")
    pack = build_pack(shape, root / "build")
    on_lane = fences.plan(json.loads((pack / "config.json").read_text())).serves(fences.FIXED_VERIFY)
    results = {}
    for boot, engine in BOOTS:
        results[boot] = run_isolated(pack=pack, window=root / "window", boot=boot, engine=engine)
    (root / "window" / "VERDICT.md").write_text(cache_proof.render_window(root / "window"))
    return shape, on_lane, results


def _faults(case: dict, on_lane: bool) -> list[str]:
    return [f for f in case["faults"] if on_lane or OFF_LANE_FAULT not in f]


def test_every_case_holds_in_every_process(window):
    shape, on_lane, results = window
    for boot, result in results.items():
        failing = {name: _faults(case, on_lane) for name, case in result["cases"].items()}
        failing = {name: faults for name, faults in failing.items() if faults}
        assert failing == {}, (shape.name, boot)
        # Every case ran and judged something, but the restart of the first boot.
        assert all(case["ok"] is not None for name, case in result["cases"].items() if name not in ("restart", "image")), boot
        # Law 1 on the pack: the image turn is served, not refused.
        assert result["cases"]["image"]["ok"] is not None, (boot, result["cases"]["image"])


def test_a_new_process_restores_every_earlier_conversation_with_its_answer(window):
    shape, _on_lane, results = window
    for later, earlier in (("02-engine-on", ["01-engine-off"]), ("03-engine-off", ["01-engine-off", "02-engine-on"])):
        restored = results[later]["cases"]["restart"]["restored"]
        assert [fact["saved_by"] for fact in restored] == earlier, (shape.name, later)
        for fact in restored:
            assert fact["source"] == "ssd" and fact["shared_ssd"] and fact["cached_tokens"] > 0, (later, fact)
            assert fact["same_answer"], (shape.name, later, fact)


def test_the_engine_replays_the_rounds_of_a_shape_on_the_lane(window):
    shape, on_lane, results = window
    steps = [s for s in results["02-engine-on"]["steps"] if s["rounds"].get("reported") and s["rounds"]["rounds"]]
    assert steps, shape.name
    if not on_lane:
        # Outside the verify step every round is MLX's, and each is counted as such.
        assert all(set(s["rounds"]["off_lane"]) == {"no_compiled_lane"} for s in steps), shape.name
        return
    replayable = sum(s["rounds"]["rounds"] - s["rounds"]["owed"] for s in steps)
    replayed = sum(s["rounds"]["engine"] for s in steps)
    assert replayable > 0 and replayed / replayable >= 0.9, (shape.name, replayed, replayable)
    assert all(not s["rounds"]["other"] for s in steps), [(s["label"], s["rounds"]["other"]) for s in steps if s["rounds"]["other"]]
    # With the engine off, nothing is replayed and nothing else changes.
    off = [s for s in results["01-engine-off"]["steps"] if s["rounds"].get("reported")]
    assert all(s["rounds"]["engine"] == 0 for s in off)
