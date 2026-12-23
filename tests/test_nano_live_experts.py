# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano's second expert multiply reads only the channels its input uses.

About 85% of the 4,096 inputs are exactly zero after the clipped activation. Storing the
weights by input channel lets the kernel skip them. The result must keep the bits of the
row-layout kernel, whose adding order is written out here in NumPy.
"""

from __future__ import annotations

import numpy as np
import pytest

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import nemochonk_moe as nc_moe
from test_v33_n8_nemochonk_model import _init_random_model, _tiny_args
from test_v33_n9_nemochonk_kernels import _gpu_model_lock

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a GPU")

E, N, K = 6, 768, 4096
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


@pytest.fixture(scope="module", autouse=True)
def _one_gpu_owner():
    with _gpu_model_lock():
        previous = mx.default_device()
        mx.set_default_device(mx.gpu)
        yield
        mx.set_default_device(previous)


@pytest.fixture(params=[False, True], ids=["no_tensor_units", "tensor_units"])
def tensor_units(request, monkeypatch) -> bool:
    if request.param and not nax_detect.nax_hardware_available():
        pytest.skip("this Mac has no tensor units")
    monkeypatch.setattr(nax_detect, "nax_available", lambda: request.param)
    return request.param


@pytest.fixture(scope="module")
def experts() -> tuple[mx.array, mx.array]:
    mx.random.seed(11)
    weight, scales = mx.quantize(
        (mx.random.normal((E, N, K)) * 0.05).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4"
    )
    mx.eval(weight, scales)
    return weight, scales


def _activations(rng: np.random.Generator, picks: int, dtype: mx.Dtype) -> mx.array:
    """Squares over a wide range with 85% zeros, plus an empty, a full and a one-channel input."""
    h = np.square(rng.standard_normal((picks, K)) * np.exp2(rng.integers(-9, 4, (picks, K))))
    h[rng.random((picks, K)) < 0.85] = 0.0
    h[0] = 0.0
    h[1] = np.square(rng.standard_normal(K))
    h[2] = 0.0
    h[2, 2049] = 3.0
    return mx.array(h.astype(np.float32)).astype(dtype)


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16))


def _codes(words: mx.array) -> np.ndarray:
    """The eight 4-bit codes of each re-coded word, in the pack's bit order."""
    w = np.array(words)
    mag = [(w >> a & 7) | (w >> (a + 16) & 7) << 16 for a in (9, 6, 3, 0)]
    sign = [(w >> a & 1) | (w >> (a + 16) & 1) << 16 for a in (15, 12, 14, 13)]
    half = [m | s << 3 for m, s in zip(mag, sign)]
    return np.stack([h & 15 for h in half] + [h >> 16 & 15 for h in half], axis=-1)


def test_gpu_layout_holds_every_weight_and_exponent(experts) -> None:
    weight, scales = experts
    cols, exponents = nc_moe.moe_gpu_layout(weight, down=True), nc_moe.moe_gpu_layout(scales, down=True)
    assert cols.shape == (E, 3, K, 32) and cols.dtype == mx.uint32
    assert exponents.shape == (E, 3, K // 32, 256) and exponents.dtype == mx.uint8
    assert cols.nbytes == weight.nbytes and exponents.nbytes == scales.nbytes
    rows = np.array(weight)[..., None] >> (4 * np.arange(8, dtype=np.uint32)) & 15
    by_channel = _codes(cols).reshape(E, 3, K, 256).transpose(0, 1, 3, 2).reshape(E, N, K)
    assert np.array_equal(rows.reshape(E, N, K), by_channel)
    assert np.array_equal(np.array(scales), np.array(exponents).transpose(0, 1, 3, 2).reshape(E, N, K // 32))

    up = weight.reshape(E, K, N // 8)  # the same words as a 768 -> 4,096 matrix
    coded = nc_moe.moe_gpu_layout(up, down=False)
    assert coded.shape == (E, K, N // 32, 4)
    raw = np.array(up)[..., None] >> (4 * np.arange(8, dtype=np.uint32)) & 15
    assert np.array_equal(raw.reshape(-1), _codes(coded).reshape(-1))


def test_sizes_the_layout_cannot_hold_stay_in_rows() -> None:
    small = mx.zeros((2, 64, 16), dtype=mx.uint32)
    assert nc_moe.moe_gpu_layout(small, down=True) is small
    assert nc_moe.moe_gpu_layout(small, down=False) is small


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 3, 6, 32])
def test_live_channels_give_the_row_kernels_bits(experts, dtype: mx.Dtype, rows: int) -> None:
    weight, scales = experts
    rng = np.random.default_rng(rows)
    h = _activations(rng, rows * 10, dtype)
    ids = mx.array(rng.integers(0, E, (rows, 10)).astype(np.int32))
    nc_moe.reset_route_counters()
    by_row = nc_moe.moe_mxfp4_down(h, weight, scales, ids)
    live = nc_moe.moe_mxfp4_down(h, nc_moe.moe_gpu_layout(weight, down=True), nc_moe.moe_gpu_layout(scales, down=True), ids)
    assert np.array_equal(_bits(by_row), _bits(live))
    counters = nc_moe.route_counters()
    assert counters["moe_down_paired"] == counters["moe_down_live"] == 1

    # The adding order, spelled out: four channels, two quads, four words, every eighth
    # scale group, then a tree over the eight partials. Every step rounds to FP32.
    w32, e8 = np.array(weight), np.array(scales)
    for pick in (0, 1, 2, rows * 10 - 1):
        expert = int(np.array(ids).reshape(-1)[pick])
        codes = (w32[expert][..., None] >> (4 * np.arange(8, dtype=np.uint32)) & 15).reshape(N, K)
        values = np.where(codes & 8, -1, 1).astype(np.float32) * E2M1[codes & 7]
        x = np.array(h[pick].astype(mx.float32))
        terms = (values * x).reshape(N, K // 4, 4)
        quad = terms[..., 0]
        for i in range(1, 4):
            quad = quad + terms[..., i]
        word = (quad[:, 0::2] + quad[:, 1::2]).reshape(N, K // 32, 4)
        group = np.zeros((N, K // 32), np.float32)
        for i in range(4):
            group = group + word[..., i]
        scaled = group * np.ldexp(np.float32(1), e8[expert].astype(np.int32) - 127)
        part = np.zeros((N, 8), np.float32)
        for g in range(K // 32):
            part[:, g % 8] = part[:, g % 8] + scaled[:, g]
        a = part[:, :4] + part[:, 4:]
        a = a[:, :2] + a[:, 2:]
        want = mx.array(a[:, 0] + a[:, 1]).astype(dtype)
        assert np.array_equal(np.array(want.astype(mx.float32)), np.array(live.reshape(-1, N)[pick].astype(mx.float32)))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_prompts_read_both_layouts_alike(experts, dtype: mx.Dtype, tensor_units: bool) -> None:
    weight, scales = experts
    rng = np.random.default_rng(40)
    h = _activations(rng, 400, dtype)
    ids = mx.array(rng.integers(0, E, (40, 10)).astype(np.int32))
    by_row = nc_moe.moe_mxfp4_down(h, weight, scales, ids)
    cols = nc_moe.moe_mxfp4_down(
        h, nc_moe.moe_gpu_layout(weight, down=True), nc_moe.moe_gpu_layout(scales, down=True), ids
    )
    assert np.array_equal(_bits(by_row), _bits(cols))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 32, 40])
def test_first_multiply_reads_both_encodings_alike(dtype: mx.Dtype, rows: int, tensor_units: bool) -> None:
    mx.random.seed(rows)
    weight, scales = mx.quantize(
        (mx.random.normal((4, K, N)) * 0.08).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4"
    )
    x = (mx.random.normal((rows, N)) * 0.8).astype(dtype)
    ids = mx.random.randint(0, 4, (rows, 10)).astype(mx.int32)
    pack = nc_moe.moe_mxfp4_up_act(x, weight, scales, ids)
    gpu = nc_moe.moe_mxfp4_up_act(x, nc_moe.moe_gpu_layout(weight, down=False), scales, ids)
    assert np.array_equal(_bits(pack), _bits(gpu))
    assert 0.3 < float((pack == 0).astype(mx.float32).mean()) < 0.7


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_without_tensor_units_a_prompt_has_the_bits_of_its_rows_one_by_one(experts, dtype: mx.Dtype, monkeypatch) -> None:
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    down, down_scales = (nc_moe.moe_gpu_layout(a, down=True) for a in experts)
    mx.random.seed(70)
    up, up_scales = mx.quantize(
        (mx.random.normal((E, K, N)) * 0.08).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4"
    )
    up = nc_moe.moe_gpu_layout(up, down=False)
    z = (mx.random.normal((70, N)) * 0.8).astype(dtype)
    ids = mx.random.randint(0, E, (70, 10)).astype(mx.int32)
    picks = mx.softmax(mx.random.normal((70, 10)), axis=-1)
    norm = mx.ones((N,), dtype=dtype)
    signs = mx.where(mx.arange(N) % 5 == 0, -1, 1).astype(mx.int8)

    def run(rows: slice) -> mx.array:
        return nc_moe.moe_mxfp4_latent_forward(
            z[rows], up, up_scales, down, down_scales, ids[rows], picks[rows], norm, output_signs=signs
        )

    nc_moe.reset_route_counters()
    prompt = run(slice(0, 70))
    counters = nc_moe.route_counters()
    assert counters["moe_down_live"] == 3 and counters["moe_panel_mpp"] == 0
    assert np.array_equal(_bits(prompt), _bits(mx.concatenate([run(slice(r, r + 1)) for r in range(70)])))


def test_without_tensor_units_a_streamed_prompt_takes_the_same_kernels(experts, monkeypatch) -> None:
    """The cache for smaller Macs hands over one pick a row, in rows, and asks for the panel."""
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    weight, scales = experts
    rng = np.random.default_rng(12)
    h = _activations(rng, 700, mx.bfloat16)
    slots = mx.array(rng.integers(0, E, (700, 1)).astype(np.int32))
    wide = nc_moe.moe_mxfp4_down(h, weight, scales, slots, force_panel=True)
    narrow = mx.concatenate([nc_moe.moe_mxfp4_down(h[a:a + 28], weight, scales, slots[a:a + 28]) for a in range(0, 700, 28)])
    assert wide.shape == (700, 1, N) and np.array_equal(_bits(wide), _bits(narrow))

    mx.random.seed(12)
    up, up_scales = mx.quantize(
        (mx.random.normal((E, K, N)) * 0.08).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4"
    )
    z = (mx.random.normal((700, N)) * 0.8).astype(mx.bfloat16)
    wide = nc_moe.moe_mxfp4_up_act(z, up, up_scales, slots, force_panel=True)
    narrow = mx.concatenate([nc_moe.moe_mxfp4_up_act(z[a:a + 28], up, up_scales, slots[a:a + 28]) for a in range(0, 700, 28)])
    assert np.array_equal(_bits(wide), _bits(narrow))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_loaded_experts_are_stored_for_the_kernels_and_answer_the_same(dtype: mx.Dtype, tensor_units: bool) -> None:
    args = _tiny_args(
        hybrid_layer_pattern="M-*E", moe_num_experts=4, moe_num_experts_per_tok=2,
        moe_latent_dim=256, moe_expert_hidden_dim=1024,
    )
    model = _init_random_model(args, seed=5)
    model.set_dtype(dtype)
    moe = model.model.layers[1].mlp
    x = {rows: (mx.random.normal((1, rows, args.hidden_size)) * 0.4).astype(dtype) for rows in (1, 3, 48)}
    before = {rows: moe(v, v) for rows, v in x.items()}
    mx.eval(before)
    assert moe.w2.weight.ndim == 3

    raw = {}
    for proj in ("w1", "w2"):
        linear = getattr(moe, proj)
        for e in range(args.moe_num_experts):
            raw[f"layers.2.experts.{e}.{proj}.weight"] = linear.weight[e].view(mx.uint8)
            raw[f"layers.2.experts.{e}.{proj}.weight_scale"] = linear.scales[e]
    sanitized = model.sanitize(raw)
    model.load_weights(list(sanitized.items()), strict=False)
    assert moe.w1.weight.shape == (4, 1024, 8, 4) and moe.w2.weight.shape == (4, 1, 1024, 32)
    nc_moe.reset_route_counters()
    for rows, v in x.items():
        assert np.array_equal(_bits(moe(v, v)), _bits(before[rows])), rows
    counters = nc_moe.route_counters()
    # 48 rows: both panels with tensor units, else two steps of the row kernels.
    assert (counters["moe_down_live"], counters["moe_panel_mpp"]) == ((2, 2) if tensor_units else (4, 0))
