"""Every size fence stands where Flash-Next is, and says so to anything else."""

from __future__ import annotations

import dataclasses

import pytest

from mtplx.backends import candidate_shapes, fences
from mtplx.backends.geometry import FLASH_NEXT, Geometry


@pytest.fixture(autouse=True)
def _fresh_counts():
    fences.reset_declines()
    yield
    fences.reset_declines()


def test_flash_next_is_inside_every_fence():
    plan = fences.survey(FLASH_NEXT)
    assert plan.declined == ()
    assert all(verdict.serves for verdict in plan.verdicts)
    assert plan.lines() == []
    assert plan.report()["serves"] == [fence.name for fence in fences.FENCES]


@pytest.mark.parametrize("width,mlp,layers,eligible", [
    (2560, 9216, 32, True), (4096, 12288, 32, True), (5120, 17408, 64, False),
])
def test_dense_verify_admits_only_measured_hybrid_geometries(width, mlp, layers, eligible):
    from dataclasses import replace
    from mtplx.backends.geometry import Geometry

    geometry = Geometry.from_config(dict(
        model_type="qwen3_5_text", hidden_size=width, intermediate_size=mlp,
        num_hidden_layers=layers, full_attention_interval=4, num_attention_heads=16,
        num_key_value_heads=4, head_dim=256, vocab_size=248320, linear_num_key_heads=16,
        linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
    ))
    assert (not fences.DENSE_VERIFY.why_not(geometry)) is eligible
    shifted = replace(geometry, layer_kinds=geometry.layer_kinds[1:] + geometry.layer_kinds[:1])
    assert fences.DENSE_VERIFY.why_not(shifted)


def test_fp16_sibling_is_inside_every_fence_and_non_16bit_is_declined():
    """M1 and M2 run FP16 siblings. All seven 16-bit kernels accept both bfloat16 and float16, so an FP16
    sibling emits no false startup alarm; only non-16-bit packs (e.g. float32) are declined."""

    assert fences.BF16_KERNELS is fences.HALF_FLOAT_KERNELS

    config = candidate_shapes.FLASH_NEXT.config()
    config["text_config"]["dtype"] = "float16"  # what forge_fp16 writes into a sibling's config
    plan = fences.plan(config)

    assert plan.geometry.float_type == "float16" and plan.geometry.describe().endswith(", in float16")
    assert plan.declined == ()
    assert plan.lines() == []
    assert plan.serves(fences.FIXED_VERIFY) and plan.serves(fences.SELECTED_ROW_GATHER)
    assert plan.serves(fences.HALF_FLOAT_KERNELS) and plan.serves(fences.BF16_KERNELS)
    assert "half_float_kernels" in plan.report()["serves"]
    assert plan.report()["declined"] == {}

    # A published pack names bfloat16 (or nothing): inside every fence, as before.
    assert fences.plan(candidate_shapes.FLASH_NEXT.config()).declined == ()
    assert fences.survey(FLASH_NEXT).geometry.float_type == "bfloat16"

    # A float32 pack is outside both 16-bit float fences and reported truthfully at startup.
    fp32_config = candidate_shapes.FLASH_NEXT.config()
    fp32_config["text_config"]["dtype"] = "float32"
    fp32_plan = fences.plan(fp32_config)
    assert fp32_plan.verdict(fences.HALF_FLOAT_KERNELS).why_not == (
        "float type is float32, built for bfloat16 or float16"
    )
    assert not fp32_plan.serves(fences.HALF_FLOAT_KERNELS)
    assert any(
        line.startswith(
            "[mtplx] half_float_kernels off for this pack: float type is float32, built for bfloat16 or float16"
        )
        for line in fp32_plan.lines()
    )


def test_a_fence_names_the_first_size_that_differs():
    midsize = candidate_shapes.MIDSIZE_EXPERTS.geometry()
    assert "experts is 192" in fences.EXPERT_LANE.why_not(midsize)
    assert fences.STREAM_KERNELS.why_not(midsize) == ""
    assert fences.RECURRENT_KERNELS.why_not(midsize) == ""
    dense = candidate_shapes.DENSE_NGRAM.geometry()
    assert fences.STREAM_KERNELS.why_not(dense) == "width is 5120, built for 2048 or 2560"
    assert fences.ROUNDED_BANK.why_not(midsize) == ""
    assert fences.DRAFT_VOCABULARY.why_not(midsize) == ""


def test_a_fence_around_a_block_has_nothing_to_say_to_a_pack_without_it():
    plan = fences.survey(candidate_shapes.DENSE_NGRAM.geometry())
    verdict = plan.verdict(fences.EXPERT_LANE)
    assert verdict.absent and not verdict.serves and verdict.why_not == ""
    assert "expert_lane" in plan.report()["not_applicable"]
    assert "expert_lane" not in plan.report()["declined"]


def test_a_dense_27b_keeps_the_recurrent_kernels():
    """They live in the recurrent layer's own head space, which the 27B shares with Flash-Next."""

    plan = fences.survey(candidate_shapes.DENSE_NGRAM.geometry())
    assert plan.serves(fences.RECURRENT_KERNELS)
    assert not plan.serves(fences.RECURRENT_OUTPUT_KERNEL)  # that one writes the trunk's width
    assert not plan.serves(fences.STREAM_KERNELS)


def test_the_startup_lines_name_each_fence_and_what_the_pack_runs_instead():
    lines = fences.survey(candidate_shapes.MIDSIZE_EXPERTS.geometry()).lines()
    assert lines[0].startswith("[mtplx] pack geometry: 2048 wide, 40 layers")
    assert any(line.startswith("[mtplx] expert_lane off for this pack: experts is 192") for line in lines)
    assert all("Without it, " in line for line in lines[1:])
    besides = fences.survey(candidate_shapes.MIDSIZE_EXPERTS.geometry()).lines(besides=(fences.EXPERT_LANE,))
    assert not any("expert_lane" in line for line in besides)


@pytest.mark.parametrize(
    "edit, reason",
    [
        ({"layer_kinds": ("linear_attention",) * 4}, "layers of both kinds"),
        ({"layer_kinds": ("full_attention",) * 4}, "layers of both kinds"),
    ],
)
def test_the_fixed_verify_step_states_its_shape_limits(edit, reason):
    geometry = dataclasses.replace(FLASH_NEXT, **edit, ngram=None)
    assert reason in fences.FIXED_VERIFY.why_not(geometry)


def test_a_trunk_of_ordinary_attention_is_outside_the_fixed_verify_step():
    """The step's attention bank is built from an indexer's key rows. A trunk
    without an indexer is told so before it boots, with what it runs instead,
    rather than failing to build that bank on every round."""

    plan = fences.plan(candidate_shapes.DENSE_ORDINARY_ATTENTION.config())

    assert not plan.serves(fences.FIXED_VERIFY)
    assert "attention without an indexer" in plan.verdict(fences.FIXED_VERIFY).why_not
    assert any("fixed_verify off for this pack" in line and "native engine has nothing to replay" in line for line in plan.lines())
    served = [shape.name for shape in candidate_shapes.SHAPES if (found := fences.plan(shape.config())) and found.serves(fences.FIXED_VERIFY)]
    assert served == ["flash-next", "dense-ngram", "dense-narrow-ngram", "midsize-experts", "dense-no-ngram", "two-layer-head"]


def test_the_one_launch_row_gather_serves_every_bank_a_four_wide_copy_can_read():
    """Found by the first run at release sizes: a dense 27B with four key and
    value heads was stamped the switch and its first request ended at the
    attention bank's own check, which knew two heads of 256. The gather now
    reads its sizes from the bank and checks itself there, so the fence
    keeps only the lane's ratio and what a four-wide copy of 16-bit values
    can read."""

    assert fences.survey(FLASH_NEXT).serves(fences.SELECTED_ROW_GATHER)
    for shape in (candidate_shapes.DENSE_NGRAM, candidate_shapes.DENSE_NARROW_NGRAM, candidate_shapes.MIDSIZE_EXPERTS):
        plan = fences.plan(shape.config())
        assert plan.serves(fences.FIXED_VERIFY) and plan.serves(fences.SELECTED_ROW_GATHER), shape.name
    assert fences.SELECTED_ROW_GATHER.why_not(dataclasses.replace(FLASH_NEXT, head_dim=130)) == (
        "head dim is 130: the gather copies four values a thread"
    )
    odd_ratio = dataclasses.replace(FLASH_NEXT, selected_rows=dataclasses.replace(FLASH_NEXT.selected_rows, ratio=8))
    assert fences.SELECTED_ROW_GATHER.why_not(odd_ratio) == "selected ratio is 8, built for 4 (the rows-gather lane's)"
    assert fences.SELECTED_ROW_GATHER.why_not(dataclasses.replace(FLASH_NEXT, float_type="float32")) == (
        "float type is float32: the gather copies 16-bit values"
    )
    # A trunk without an indexer selects no rows: nothing to gather, nothing to say.
    assert fences.plan(candidate_shapes.DENSE_ORDINARY_ATTENTION.config()).verdict(fences.SELECTED_ROW_GATHER).absent


def test_the_fixed_verify_step_serves_with_and_without_ngram_rows():
    assert fences.FIXED_VERIFY.why_not(FLASH_NEXT) == ""
    assert fences.FIXED_VERIFY.why_not(dataclasses.replace(FLASH_NEXT, ngram=None)) == ""
    two = dataclasses.replace(FLASH_NEXT, ngram=dataclasses.replace(FLASH_NEXT.ngram, layers=(1, 5)))
    assert "n-gram rows at 2 layers" in fences.FIXED_VERIFY.why_not(two)
    on_attention = dataclasses.replace(FLASH_NEXT, ngram=dataclasses.replace(FLASH_NEXT.ngram, layers=(3,)))
    assert "attention layer" in fences.FIXED_VERIFY.why_not(on_attention)
    four = dataclasses.replace(FLASH_NEXT, ngram=dataclasses.replace(FLASH_NEXT.ngram, size=4))
    assert "n-grams of 4 tokens" in fences.FIXED_VERIFY.why_not(four)
    # Rows narrower (or wider) than the trunk are served: the step takes them at
    # their own width and the layer projects them (tests/engine/test_shape_matrix_tiny.py
    # runs dense-narrow-ngram against the eager forward, bit for bit).
    narrow = dataclasses.replace(FLASH_NEXT, ngram=dataclasses.replace(FLASH_NEXT.ngram, dim=1280))
    assert fences.FIXED_VERIFY.why_not(narrow) == ""
    assert fences.plan(candidate_shapes.DENSE_NARROW_NGRAM.config()).serves(fences.FIXED_VERIFY)
    # A width that does not split into the hash heads has no row layout at all.
    uneven = dataclasses.replace(FLASH_NEXT, ngram=dataclasses.replace(FLASH_NEXT.ngram, dim=1284))
    assert f"do not split into {2 * FLASH_NEXT.ngram.heads} hash heads" in fences.FIXED_VERIFY.why_not(uneven)


def test_a_refused_call_is_counted_under_the_fence_and_its_reason():
    assert fences.STREAM_KERNELS.admits(width=2560, streams=4, stream_rank=320)
    assert fences.declines() == {}
    assert not fences.STREAM_KERNELS.admits(width=5120, streams=4, stream_rank=640)
    assert not fences.STREAM_KERNELS.admits(width=5120, streams=4, stream_rank=640)
    assert not fences.ROUNDED_BANK.admits(head_dim=128)
    assert fences.declines() == {
        "stream_kernels": {"width is 5120, built for 2048 or 2560": 2},
        "rounded_attention_bank": {"head dim is 128, built for 256": 1},
    }
    assert fences.survey(FLASH_NEXT).report()["calls_declined"] == fences.declines()


def test_a_module_asks_only_about_the_sizes_its_kernel_depends_on():
    # The convolution kernel of a recurrent layer does not care about value heads.
    assert fences.RECURRENT_KERNELS.admits(conv_width=10_240, key_width=2048, conv_kernel=4, key_head_dim=128)
    assert fences.RECURRENT_KERNELS.admits(value_heads=32, value_head_dim=128, key_heads=16)
    assert not fences.RECURRENT_KERNELS.admits(value_heads=24, value_head_dim=128, key_heads=16)
    with pytest.raises(KeyError):
        fences.RECURRENT_KERNELS.admits(width=2560)  # not a size that fence is built for


def test_only_a_hyper_connection_trunk_has_a_plan():
    assert fences.plan(candidate_shapes.DENSE_PLAIN.config()) is None
    assert fences.plan({"model_type": "llama"}) is None
    assert fences.plan(None) is None
    named_only = fences.plan({"model_type": "qwen4_exp"})
    assert named_only is not None and named_only.declined == ()  # the loader's defaults are Flash-Next's


def test_a_config_that_omits_a_size_gets_the_loaders_default():
    from mtplx.backends.geometry import _HYPER_TRUNK_DEFAULTS
    from mtplx.models.qwen4_exp import TextArgs

    defaults = dataclasses.asdict(TextArgs())
    assert {key: defaults[key] for key in _HYPER_TRUNK_DEFAULTS} == _HYPER_TRUNK_DEFAULTS
    assert Geometry.from_config({"model_type": "qwen4_exp", "text_config": {"hidden_size": 3072}}).width == 3072
    # A named config that lists no n-gram layers has none, as the loader builds it.
    assert Geometry.from_config({"model_type": "qwen4_exp"}).ngram is None


def test_the_memory_plan_counts_every_layer_of_the_draft_head():
    """Context that fits is planned from the config; a second head layer
    keeps its own keys, values and indexer rows for every token."""

    from mtplx.memory_plan import qsa_aux_bytes_per_token_from_config as per_token

    assert per_token(candidate_shapes.FLASH_NEXT.config()) == 7872  # unchanged: one head layer
    one = per_token(candidate_shapes.DENSE_NGRAM.config())
    two = per_token(candidate_shapes.TWO_LAYER_HEAD.config())
    keys_and_values = 2 * 4 * 256 * 2  # K and V, 4 KV heads of 256, bfloat16
    indexer_rows = 128 * 2 + 128 * 2 // 4 + 128 * 4 // 4
    assert two - one == keys_and_values + indexer_rows
