"""CPU contract for the folded Inkling packs. No model or Metal device required."""

import json

import numpy as np
import pytest

from mtplx.commands.forge_inkling_quant import (
    _E2M1, _E4M3, NVFP4_DENOMINATOR, bf16_to_f32, f32_to_bf16, matrix_layout,
    nvfp4_quantize,
)
from mtplx.commands.forge_inkling_v2 import AffineFit, fit_groups, recode_expert
from mtplx.models.inkling.hadamard import CALIBRATION_KEY, KEY, PROJECTIONS, descriptor, fold, validate


@pytest.mark.parametrize("layer", [0, 3, 6, 14])
def test_relative_fold_preserves_clipped_profiles_before_rounding(layer):
    rng = np.random.default_rng(13)
    w = rng.normal(size=(384, 2304))
    gain = rng.normal(size=(24, 16))
    basis = rng.normal(size=(16, 1024))
    x = rng.normal(size=(2, 2304))
    x[0] /= 500

    def profiles(weight, scale, table):
        r = (x @ weight.T).reshape(2, 24, 16) * scale
        factor = np.minimum(1, 8 / (np.linalg.norm(r, axis=-1, keepdims=True) + 1e-6))
        assert np.all(factor[0] == 1) and np.all(factor[1] < 1)
        return (r * factor) @ table

    expected = profiles(w, gain, basis)
    rotated = fold("bare-speed-v2", layer, w, gain, basis)
    assert not np.allclose(rotated[0], w)
    np.testing.assert_allclose(profiles(*rotated), expected, atol=1e-11)


@pytest.mark.parametrize("recipe,layout", [("bare-speed-v2", (4, 64)), ("speed-v2", (8, 128))])
def test_v2_layout_and_identity(tmp_path, recipe, layout):
    names = ["model.llm.embed.weight", "model.llm.unembed.weight"]
    modes = []
    for i in range(24):
        layer = f"model.llm.layers.{i}."
        names.extend(layer + f"attn.{proj}.weight" for proj in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"))
        for key in ("w13_weight", "w2_weight"):
            changed = matrix_layout(layer + "mlp.experts." + key, recipe)
            assert changed == ("nvfp4" if i >= 20 and (i != 20 or recipe == "bare-speed-v2") else None)
        modes.append("mxfp8" if i == 20 and recipe == "speed-v2" else "nvfp4")
    assert all(matrix_layout(name, recipe) == layout for name in names)
    assert matrix_layout("model.visual.proj_in.weight", recipe) is None
    spec = descriptor(recipe)
    (tmp_path / "mtplx-pack.json").write_text(json.dumps({"recipe": recipe, KEY: spec}))
    config = {KEY: spec, "mtplx_inkling_precision": {n: {"bits": layout[0], "group_size": layout[1]} for n in names}}
    validate(tmp_path, config, modes)
    with pytest.raises(ValueError, match="layout"):
        validate(tmp_path, {**config, "mtplx_inkling_precision": {}}, modes)
    with pytest.raises(ValueError, match="expert modes"):
        validate(tmp_path, config, ["mxfp8"] * 24)
    config[KEY]["seed"] += 1
    with pytest.raises(ValueError, match="rotation"):
        validate(tmp_path, config, modes)


def _folded_precision(bits, group):
    names = ["model.llm.embed.weight", "model.llm.unembed.weight"]
    for i in range(24):
        names.extend(f"model.llm.layers.{i}.attn.{proj}.weight" for proj in PROJECTIONS)
    return {n: {"bits": bits, "group_size": group} for n in names}


def _write_quant_config(path, modes):
    groups = {"nvfp4": [], "mxfp8": []}
    for i, mode in enumerate(modes):
        for key in ("w13_weight", "w2_weight"):
            groups[mode].append(f"model.llm.layers.{i}.mlp.experts.{key}")
    payload = {
        "model": {
            "parameter_groups": [
                {"compute_dtype": mode, "tensors": tensors}
                for mode, tensors in groups.items()
                if tensors
            ]
        }
    }
    (path / "hf_quant_config.json").write_text(json.dumps(payload))


@pytest.mark.parametrize(
    "recipe,v2_recipe,layout",
    [("bare-speed", "bare-speed-v2", (4, 64)), ("speed", "speed-v2", (8, 128))],
)
def test_calibrated_stable_format_validates_strictly(tmp_path, recipe, v2_recipe, layout):
    spec = descriptor(v2_recipe)
    other = descriptor("speed-v2" if v2_recipe == "bare-speed-v2" else "bare-speed-v2")
    modes = ["mxfp8" if i == 20 and v2_recipe == "speed-v2" else "nvfp4" for i in range(24)]
    _write_quant_config(tmp_path, modes)
    cal = {"version": 1, "moments_sha256": "a" * 64, "rotation": spec}
    stamp = tmp_path / "mtplx-pack.json"
    stamp.write_text(json.dumps({"recipe": recipe, CALIBRATION_KEY: cal}))
    config = {
        "text_config": {"num_hidden_layers": 24},
        CALIBRATION_KEY: cal,
        "mtplx_inkling_precision": _folded_precision(*layout),
    }
    validate(tmp_path, config)

    # Layout and expert mode checks still fail closed.
    bad_precision = dict(config["mtplx_inkling_precision"])
    bad_precision.pop("model.llm.embed.weight")
    with pytest.raises(ValueError, match="layout"):
        validate(tmp_path, {**config, "mtplx_inkling_precision": bad_precision}, modes)
    wrong_modes = ["nvfp4" if i == 20 and v2_recipe == "speed-v2" else "mxfp8" if i == 20 else "nvfp4" for i in range(24)]
    with pytest.raises(ValueError, match="expert modes"):
        validate(tmp_path, config, wrong_modes)
    with pytest.raises(ValueError, match="expert modes"):
        validate(tmp_path, {**config, "mtplx_inkling_expert_storage": {"20": "nvfp4"}}, modes)

    # Nested rotation and calibration schema must match exactly.
    for bad_rot in ({**spec, "seed": spec["seed"] + 1}, {**spec, "version": True}, other):
        bad_cal = {**cal, "rotation": bad_rot}
        stamp.write_text(json.dumps({"recipe": recipe, CALIBRATION_KEY: bad_cal}))
        with pytest.raises(ValueError, match="rotation"):
            validate(tmp_path, {**config, CALIBRATION_KEY: bad_cal}, modes)
    no_rot = {"version": 1, "moments_sha256": "a" * 64}
    stamp.write_text(json.dumps({"recipe": recipe, CALIBRATION_KEY: no_rot}))
    with pytest.raises(ValueError, match="rotation"):
        validate(tmp_path, {**config, CALIBRATION_KEY: no_rot}, modes)
    for bad_cal in (
        {**cal, "version": 2},
        {**cal, "version": True},
        {**cal, "moments_sha256": "A" * 64},
        {**cal, "extra": 1},
        None,
    ):
        stamp.write_text(json.dumps({"recipe": recipe, CALIBRATION_KEY: bad_cal}))
        with pytest.raises(ValueError, match="calibration"):
            validate(tmp_path, {**config, CALIBRATION_KEY: bad_cal}, modes)

    # Manifest/config mismatch, mixed top-level rotation, and unsupported recipes are rejected.
    stamp.write_text(json.dumps({"recipe": recipe, CALIBRATION_KEY: {**cal, "moments_sha256": "b" * 64}}))
    with pytest.raises(ValueError, match="calibration"):
        validate(tmp_path, config, modes)
    stamp.write_text(json.dumps({"recipe": recipe}))
    with pytest.raises(ValueError, match="calibration"):
        validate(tmp_path, config, modes)
    stamp.write_text(json.dumps({"recipe": recipe, CALIBRATION_KEY: cal}))
    with pytest.raises(ValueError, match="calibration"):
        validate(tmp_path, {k: v for k, v in config.items() if k != CALIBRATION_KEY}, modes)
    with pytest.raises(ValueError, match="rotation"):
        validate(tmp_path, {**config, KEY: spec}, modes)
    stamp.write_text(json.dumps({"recipe": recipe, KEY: spec, CALIBRATION_KEY: cal}))
    with pytest.raises(ValueError, match="rotation"):
        validate(tmp_path, config, modes)
    stamp.write_text(json.dumps({"recipe": "quality", CALIBRATION_KEY: cal}))
    with pytest.raises(ValueError, match="calibration"):
        validate(tmp_path, config, modes)
    stamp.unlink()
    with pytest.raises(ValueError, match="calibration"):
        validate(tmp_path, config, modes)


def test_v2_mixed_metadata_rejected_and_legacy_fp16_unchanged(tmp_path):
    stamp = tmp_path / "mtplx-pack.json"
    for recipe, layout in (("bare-speed-v2", (4, 64)), ("speed-v2", (8, 128))):
        spec = descriptor(recipe)
        modes = ["mxfp8" if i == 20 and recipe == "speed-v2" else "nvfp4" for i in range(24)]
        cal = {"version": 1, "moments_sha256": "a" * 64}
        config = {KEY: spec, CALIBRATION_KEY: cal, "mtplx_inkling_precision": _folded_precision(*layout)}
        stamp.write_text(json.dumps({"recipe": recipe, KEY: spec, CALIBRATION_KEY: cal}))
        validate(tmp_path, config, modes)

        mixed = {**cal, "rotation": spec}
        stamp.write_text(json.dumps({"recipe": recipe, KEY: spec, CALIBRATION_KEY: mixed}))
        with pytest.raises(ValueError, match="calibration"):
            validate(tmp_path, {**config, CALIBRATION_KEY: mixed}, modes)
        stamp.write_text(json.dumps({"recipe": recipe, CALIBRATION_KEY: mixed}))
        with pytest.raises(ValueError, match="rotation"):
            validate(tmp_path, {k: v for k, v in config.items() if k != KEY} | {CALIBRATION_KEY: mixed}, modes)
        stamp.write_text(json.dumps({"recipe": recipe, KEY: spec}))
        with pytest.raises(ValueError, match="calibration"):
            validate(tmp_path, config, modes)

    # Legacy and FP16 packs without rotation/calibration metadata stay untouched.
    for manifest in (
        None,
        {"recipe": "bare-speed"},
        {"recipe": "speed"},
        {"recipe": "quality"},
        {"recipe": "bare-speed", "precision_variant": "fp16"},
        {"recipe": "speed", "precision_variant": "fp16"},
        {"recipe": "quality", "precision_variant": "fp16"},
    ):
        if manifest is None:
            stamp.unlink(missing_ok=True)
        else:
            stamp.write_text(json.dumps(manifest))
        validate(tmp_path, {"mtplx_inkling_precision": {"model.llm.unembed.weight": {"bits": 8, "group_size": 64}}})


def test_mxfp8_recode_matches_independent_decode_and_improves_scale_search():
    rng = np.random.default_rng(123)
    codes = rng.integers(0, 127, size=(128, 128), dtype=np.uint8)
    codes[::2] |= 128
    exp = rng.integers(112, 117, size=(128, 4), dtype=np.uint8)
    x = np.ldexp(_E4M3[codes & 127], np.repeat(exp.astype(np.int32) - 127, 32, axis=1))
    x[::2] *= -1
    packed, scales, top, err, power = recode_expert(codes, exp)
    unpack = np.stack((packed & 15, packed >> 4), axis=-1).reshape(x.shape)
    sign = np.where(unpack >= 8, -1., 1.)
    actual = _E2M1[unpack & 7] * sign * _E4M3[scales].repeat(16, axis=1) * top / NVFP4_DENOMINATOR
    np.testing.assert_allclose(np.sum((actual - x) ** 2), err, rtol=1e-6)
    assert np.sqrt(err / power) <= nvfp4_quantize(x[None], workers=1)[3]["relative_rms_error"]


@pytest.mark.parametrize("bits,group", [(4, 64), (8, 128)])
def test_affine_grid_is_finite_and_uses_stored_endpoints(bits, group):
    x = np.random.default_rng(7).normal(size=(64, group)).astype(np.float32)
    x[0] = 0
    q, s, b = fit_groups(x, bits, np.ones_like(x))
    for p in (s, b):
        assert np.array_equal(p, bf16_to_f32(f32_to_bf16(p)))
    assert np.isfinite(q * s + b).all() and np.all(s != 0)
    np.testing.assert_array_equal(q, np.clip(np.rint((x - b) / s), 0, (1 << bits) - 1))


@pytest.mark.parametrize("bits,group", [(4, 64), (8, 128)])
def test_activation_fit_reduces_error_on_unseen_correlated_inputs(bits, group):
    rng = np.random.default_rng(4901)
    basis = rng.standard_normal((16, 256), dtype=np.float32)

    def inputs():
        return rng.standard_normal((512, 16), dtype=np.float32) @ basis + rng.standard_normal(
            (512, 256), dtype=np.float32
        ) * 0.3

    train, held_out = inputs(), inputs()
    weight = rng.standard_normal((32, 256), dtype=np.float32)
    weight[0] = 0
    fit = AffineFit(train.T @ train, bits, group)
    codes, scales, biases = fit.fit(weight, lambda: None)
    assert codes.dtype == np.uint8 and codes.max() < 1 << bits
    for a in (scales, biases):
        np.testing.assert_array_equal(a, bf16_to_f32(f32_to_bf16(a)))
    actual = (codes.reshape(-1, group) * scales.reshape(-1, 1) + biases.reshape(-1, 1)).reshape(weight.shape)
    q, s, b = fit_groups(weight.reshape(-1, group), bits, np.ones((1, group), np.float32))
    baseline = (q * s + b).reshape(weight.shape)
    assert np.linalg.norm(held_out @ (actual - weight).T) < np.linalg.norm(held_out @ (baseline - weight).T)


def test_activation_fit_refuses_missing_calibration_signal():
    with pytest.raises(ValueError, match="moment"):
        AffineFit(np.zeros((128, 128), np.float32), 4, 64)
    with pytest.raises(ValueError, match="layout"):
        AffineFit(np.eye(128), 4, 128)
    with pytest.raises(ValueError, match="square"):
        AffineFit(np.ones((128, 1)), 4, 64)
    with pytest.raises(ValueError, match="moment"):
        AffineFit(np.diag([-1] + [1] * 63), 4, 64)
