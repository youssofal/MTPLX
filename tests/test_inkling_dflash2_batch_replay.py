"""Exercise the production draft dispatch and all dynamic operands without Metal."""

import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import batch_generation as batch, hadamard
from mtplx.models.inkling.dflash2 import DFlash2Bridge
from mtplx.models.inkling.dflash2.model import DRAFT_REPLAY_ENV
from mtplx.models.inkling.precision import AffineWeight, packed_logical_shape
from mtplx.models.inkling.runtime import _calibrated_v2_layout
from tests.test_inkling_w8_batch_dflash2_cpu import (
    _TinyInklingRuntime, _make_tiny_dflash2_drafter, _make_tiny_inkling_model,
)
from mtplx.sampling import SamplerConfig


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _tiny():
    model, cfg = _make_tiny_inkling_model()
    drafter = _make_tiny_dflash2_drafter(cfg["text_config"], block_size=8, sliding_window=10)
    return _TinyInklingRuntime(model, DFlash2Bridge(drafter, max_tree_width=8, nax=False))


def _qualified_launch():
    bf16 = mx.zeros((2, 2), dtype=mx.bfloat16)
    identity = dict(device="Apple M5 Max", architecture="applegpu_g17s", mlx="0.32.2")
    return SimpleNamespace(
        kernel_proofs=SimpleNamespace(identity=identity),
        dflash2_status=dict(reason="lossless_default_dflash2", quant_bits=8, head_bits=8),
        dflash2=SimpleNamespace(budget=SimpleNamespace(nax=True), drafter=SimpleNamespace(hidden_norm=bf16)),
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=bf16), unembed=bf16),
    )


def test_shared_default_uses_the_loaded_pack_proof(monkeypatch):
    rt = _qualified_launch()
    identity = rt.kernel_proofs.identity
    eligible = batch.qualified_batch_default
    assert all(eligible(rt, n, use_metal=True) for n in range(1, 9))
    assert not eligible(rt, 9, use_metal=True)
    assert not eligible(rt, 3, use_metal=False)
    for changed in (None, {"device": "Apple M4 Max"}, {"device": "Apple M5 Pro"},
                    {"architecture_override": "applegpu_g17s"}, {"rehearsal": True}, {"mlx": "other"}):
        rt.kernel_proofs.identity = identity | changed if changed else None
        assert not eligible(rt, 3, use_metal=True)
    rt.kernel_proofs.identity = identity
    for obj, key, value in (
        (rt.model.embed_tokens, "weight", SimpleNamespace(dtype=mx.float16)),
        (rt.dflash2.drafter, "hidden_norm", SimpleNamespace(dtype=mx.float16)),
        (rt.model, "unembed", SimpleNamespace(bits=8, group_size=128)),
        (rt.dflash2.budget, "nax", False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not eligible(rt, 3, use_metal=True)
    for name, value in (("MTPLX_NATIVE_ENGINE", "shadow"), ("MTPLX_NATIVE_ENGINE_REPLAY", "off")):
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            assert not eligible(rt, 3, use_metal=True)


@pytest.mark.parametrize(
    "recipe,bits,group,top_level_rot",
    [
        ("bare-speed-v2", 4, 64, True),
        ("speed-v2", 8, 128, True),
        ("bare-speed", 4, 64, False),
        ("speed", 8, 128, False),
    ],
)
def test_shared_v2_requires_calibrated_layout_and_borrowed_bf16_head(
    tmp_path, monkeypatch, recipe, bits, group, top_level_rot
):
    rt = _qualified_launch()
    scales = mx.zeros((2, 1), dtype=mx.bfloat16)
    head = AffineWeight(mx.zeros((2, group * bits // 32), dtype=mx.uint32), scales, scales, bits, group)
    rt.model.unembed = head
    rt.model.embed_tokens.weight = packed_logical_shape(head)
    rt.dflash2.drafter.draft_unembed = None
    rt.dflash2_status["head_bits"] = bits
    eligible = batch.qualified_batch_default
    assert not eligible(rt, 2, use_metal=True)
    v2_recipe = recipe if top_level_rot else hadamard.CALIBRATED_RECIPES[recipe]
    spec = hadamard.descriptor(v2_recipe)
    if top_level_rot:
        config = {
            hadamard.KEY: spec,
            hadamard.CALIBRATION_KEY: {"version": 1, "moments_sha256": "a" * 64},
        }
    else:
        config = {
            hadamard.CALIBRATION_KEY: {"version": 1, "moments_sha256": "a" * 64, "rotation": spec},
        }
    stamp = tmp_path / "mtplx-pack.json"
    stamp.write_text(json.dumps(dict(config, recipe=recipe)))
    rt.calibrated_v2_layout = _calibrated_v2_layout(tmp_path, config)
    assert rt.calibrated_v2_layout == (bits, group)
    assert all(eligible(rt, n, use_metal=True) for n in range(1, 5))
    assert not eligible(rt, 5, use_metal=True)
    for obj, key, value in (
        (head, "group_size", 32), (head, "scales", scales.astype(mx.float16)),
        (rt.dflash2.drafter, "draft_unembed", head), (rt.dflash2.drafter, "hidden_norm", scales.astype(mx.float16)),
    ):
        # By hand: an MLX module keeps its arrays outside __dict__, where monkeypatch
        # looks, so its undo would delete the attribute.
        kept = getattr(obj, key)
        setattr(obj, key, value)
        assert not eligible(rt, 2, use_metal=True)
        setattr(obj, key, kept)
    for key, value in (("head_bits", 6), ("quant_bits", 4), ("reason", "s_mode")):
        with monkeypatch.context() as patch:
            patch.setitem(rt.dflash2_status, key, value)
            assert not eligible(rt, 2, use_metal=True)
    assert _calibrated_v2_layout(tmp_path, {}) is None
    assert _calibrated_v2_layout(tmp_path, {hadamard.KEY: spec}) is None
    if top_level_rot:
        mixed = {**config, hadamard.CALIBRATION_KEY: {**config[hadamard.CALIBRATION_KEY], "rotation": spec}}
        stamp.write_text(json.dumps(dict(mixed, recipe=recipe)))
        assert _calibrated_v2_layout(tmp_path, mixed) is None
    else:
        mixed = {**config, hadamard.KEY: spec}
        stamp.write_text(json.dumps(dict(mixed, recipe=recipe)))
        assert _calibrated_v2_layout(tmp_path, mixed) is None
        no_rot = {hadamard.CALIBRATION_KEY: {"version": 1, "moments_sha256": "a" * 64}}
        stamp.write_text(json.dumps(dict(no_rot, recipe=recipe)))
        assert _calibrated_v2_layout(tmp_path, no_rot) is None
        other_spec = hadamard.descriptor("speed-v2" if v2_recipe == "bare-speed-v2" else "bare-speed-v2")
        wrong_rot = {hadamard.CALIBRATION_KEY: {"version": 1, "moments_sha256": "a" * 64, "rotation": other_spec}}
        stamp.write_text(json.dumps(dict(wrong_rot, recipe=recipe)))
        assert _calibrated_v2_layout(tmp_path, wrong_rot) is None
    stamp.write_text(json.dumps(dict(config, recipe=recipe, **{
        hadamard.CALIBRATION_KEY: {**config[hadamard.CALIBRATION_KEY], "moments_sha256": "b" * 64},
    })))
    assert _calibrated_v2_layout(tmp_path, config) is None
    for extra in (
        {"calibrated_affine_sha256": "b" * 64},
        {"calibrated_experts_sha256": "c" * 64},
        {"precision_variant": "fp16"},
    ):
        stamp.write_text(json.dumps(dict(config, recipe=recipe, **extra)))
        assert _calibrated_v2_layout(tmp_path, config) is None
    stamp.unlink()
    assert _calibrated_v2_layout(tmp_path, config) is None


def test_live_batch_draft_preserves_lattices_on_wrap_join_and_reorder(monkeypatch):
    rt = _tiny()
    model, bridge = rt.model, rt.dflash2
    ctxs = []
    for length in (0, 4, 10, 17, 9, 6, 13, 19):
        ctx = bridge.make_context()
        for size in (min(length, 10), max(0, length - 10)):
            if size:
                features = [mx.random.normal((1, size, 64), key=mx.random.key(length + i))
                            for i in bridge.capture_ids]
                bridge.observe_committed(features, ctx, record_undo=False)
        ctxs.append(ctx)
    for width in (2, 3, 4, 8, 4, 2):
        ctxs.reverse()
        active = ctxs[:width]
        before = [(c.stored, c.logical_len, c.write_idx) for c in active]
        anchors = [c.logical_len + i + 1 for i, c in enumerate(active)]
        args = bridge, model.embed_tokens, model.unembed, anchors, active
        monkeypatch.setenv(DRAFT_REPLAY_ENV, "off")
        oracle = batch._draft_lattices_batch(*args, use_metal=False)
        monkeypatch.delenv(DRAFT_REPLAY_ENV)
        actual = batch._draft_lattices_batch(*args, use_metal=False)
        for got, want in zip(actual, oracle, strict=True):
            for name in ("candidates", "unary", "scores0", "scores_edges"):
                np.testing.assert_array_equal(getattr(got, name), getattr(want, name))
        assert before == [(c.stored, c.logical_len, c.write_idx) for c in active]
    stats = bridge.drafter.draft_replay_stats()
    assert stats["native_rounds"] == 0
    assert stats["eager_rounds"] == stats["mlx_rounds"] == 6


@pytest.mark.parametrize("temperature", [0., 1.])
def test_live_shared_draft_keeps_ids_and_honest_cpu_counters(monkeypatch, temperature):
    rt = _tiny()
    reqs = [
        batch.InklingBatchRequest(
            str(i), tuple(range(i + 1, 4 + 2*i)), 5+i, SamplerConfig(temperature=temperature, top_p=.95, top_k=20),
            seed=91+i, stop_token_ids=frozenset(),
        )
        for i in range(3)
    ]
    monkeypatch.setenv(DRAFT_REPLAY_ENV, "off")
    ref = batch.generate_batch(rt, reqs)
    monkeypatch.delenv(DRAFT_REPLAY_ENV)  # as every Mac runs every pack
    got = batch.generate_batch(rt, reqs)
    for out, want in zip(got, ref, strict=True):
        assert out.tokens == want.tokens
        stages = out.stats.inkling_draft_sampling
        assert stages["widths"][3] > 0
        assert stages["native_draft_widths"] == {}
        assert out.stats.draft_native_rounds == 0
        assert out.stats.decline_counters["dflash2_draft_cpu_or_metal_off"] > 0


@pytest.mark.parametrize("width", [1, 2, 4])
def test_tree_cursor_operands_preserve_logits_and_commit_tapes(width):
    from mtplx.models.inkling.cache import merge_inkling_caches
    from mtplx.models.inkling.fast import batch_kernels as bk
    from tests.test_inkling_w8_batch_dflash2_cpu import _make_tree

    model = _tiny().model
    caches = []
    for b in range(width):
        cache = model.make_cache()
        ids = mx.arange(2 + 5*b, dtype=mx.int32)[None]
        model.forward(ids, cache, None, ())
        caches.append(cache)
    merged = merge_inkling_caches(caches)
    trees = [_make_tree([10, 11, 12, 13], [-1, 0, 1, 0]) for _ in range(width)]
    args = (model, trees, merged)
    plain = bk.prepare_batch_tree_verify_inputs(*args, capture_ids=model.capture_ids)
    packed = bk.prepare_batch_tree_verify_inputs(*args, capture_ids=model.capture_ids, pack_nax=True)
    for i, layer_id in enumerate(model.visit_order):
        hist_start, count = (plain.flat_inputs[j][i] for j in (5, 6))
        win = model.config["sliding_window_size"] if model.layers[layer_id].sliding else 0
        cap = max(1, plain.kv_caps[i])
        newest = mx.where(count > 0, (hist_start + count - 1) % cap, 0) if win else mx.zeros_like(count)
        expected = mx.stack([count, count, newest, mx.full(count.shape, win, dtype=mx.int32)], axis=1)
        np.testing.assert_array_equal(packed.flat_inputs[6][i], expected)

    def run(panel):
        return bk._batch_tree_verify_flat_forward(
            model, panel.flat_inputs, B=width, W=4, capture_tuple=panel.capture_tuple,
            nsplits_per_visit=panel.nsplits_per_visit, gpu=False,
        )
    for a, b in zip(run(plain), run(packed), strict=True):
        np.testing.assert_array_equal(a, b)
