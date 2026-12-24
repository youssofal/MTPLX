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
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 32, 40])
def test_first_multiply_reads_both_encodings_alike(dtype: mx.Dtype, rows: int) -> None:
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


@pytest.fixture(scope="module")
def first_experts() -> tuple[mx.array, mx.array]:
    mx.random.seed(70)
    weight, scales = mx.quantize(
        (mx.random.normal((E, K, N)) * 0.08).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4"
    )
    mx.eval(weight, scales)
    return weight, scales


def _uneven(rows: int, picks: int) -> mx.array:
    """Expert 0 takes most rows, expert 4 has one, expert 5 none: full, short and missing tiles."""
    rng = np.random.default_rng(rows)
    ids = rng.choice([0, 0, 0, 0, 1, 2, 3], (rows, picks)).astype(np.int32)
    ids[rows // 2, 0] = 4
    return mx.array(ids)


def _both_layouts(first_experts, experts):
    rows = (*first_experts, *experts)
    up, up_scales, down, down_scales = rows
    return rows, (
        nc_moe.moe_gpu_layout(up, down=False), up_scales,
        nc_moe.moe_gpu_layout(down, down=True), nc_moe.moe_gpu_layout(down_scales, down=True),
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [40, 700])
def test_a_wide_pass_is_as_exact_as_decode(first_experts, experts, dtype: mx.Dtype, rows: int, tensor_units: bool) -> None:
    """Against 64-bit arithmetic, every tile height and both ways of storing the experts."""
    z = (mx.random.normal((rows, N), key=mx.random.key(rows)) * 0.8).astype(dtype)
    ids = _uneven(rows, 2)
    plan = nc_moe.moe_prompt_plan(ids, E)
    raw, stored = _both_layouts(first_experts, experts)
    wide, same = nc_moe.moe_prompt_experts(z, *raw, plan), nc_moe.moe_prompt_experts(z, *stored, plan)
    assert np.array_equal(_bits(wide), _bits(same))
    alone = mx.concatenate([
        nc_moe.moe_mxfp4_down(nc_moe.moe_mxfp4_up_act(z[a:a + 32], *raw[:2], ids[a:a + 32]), *raw[2:], ids[a:a + 32])
        for a in range(0, rows, 32)
    ]).reshape(-1, N)

    def exact(weight, scales):
        codes = (np.array(weight)[..., None] >> (4 * np.arange(8, dtype=np.uint32)) & 15).reshape(*weight.shape[:2], -1)
        return np.where(codes & 8, -1.0, 1.0) * E2M1[codes & 7] * np.repeat(np.exp2(np.array(scales) - 127.0), 32, axis=-1)

    first, second = exact(*raw[:2]), exact(*raw[2:])
    flat, x = np.array(ids).reshape(-1), np.repeat(np.array(z.astype(mx.float32), dtype=np.float64), 2, axis=0)
    truth = np.zeros((rows * 2, N))
    for e in range(E):
        at = flat == e
        hidden = np.maximum(16 * np.tanh(x[at] @ first[e].T / 16), 0)
        hidden = np.array(mx.array(hidden.astype(np.float32)).astype(dtype).astype(mx.float32), dtype=np.float64) ** 2
        truth[at] = np.array(mx.array(hidden.astype(np.float32)).astype(dtype).astype(mx.float32), dtype=np.float64) @ second[e].T

    def off(got):
        return np.sqrt(((np.array(got.astype(mx.float32), dtype=np.float64) - truth) ** 2).mean() / (truth**2).mean())

    assert off(wide) < 1.05 * off(alone) < 0.004


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_loaded_experts_are_stored_for_the_kernels_and_answer_the_same(dtype: mx.Dtype, tensor_units: bool) -> None:
    args = _tiny_args(
        hybrid_layer_pattern="M-*E", moe_num_experts=4, moe_num_experts_per_tok=2,
        moe_latent_dim=256, moe_expert_hidden_dim=1024,
    )
    model = _init_random_model(args, seed=5)
    model.set_dtype(dtype)
    moe = model.model.layers[1].mlp
    x = {rows: (mx.random.normal((1, rows, args.hidden_size)) * 0.4).astype(dtype) for rows in (1, 3, 48, 500)}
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
    # 500 rows are sorted, and both multiplies read an expert once for many of them. So are 48 on
    # tensor units. Elsewhere they take the decode kernels twice, for 32 and 16 rows.
    wanted = (2, 4, 0) if tensor_units else (4, 0, 2)
    assert tuple(counters[k] for k in ("moe_down_live", "moe_prompt_panel", "moe_prompt_blocks")) == wanted


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_short_prompt_without_tensor_units_has_the_bits_of_its_rows_alone(first_experts, experts, dtype: mx.Dtype, monkeypatch) -> None:
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    _, stored = _both_layouts(first_experts, experts)
    most = nc_moe._ROWS_BEFORE_SORTING
    assert most < 256  # the prompt a start rehearses has to build the sorted kernels
    z = (mx.random.normal((most + 1, N)) * 0.8).astype(dtype)
    ids, share, norm = _uneven(most + 1, 10), mx.full((most + 1, 10), 0.316), mx.ones((N,), dtype=dtype)
    read = lambda a, b: nc_moe.moe_mxfp4_latent_forward(z[a:b], *stored, ids[a:b], share[a:b], norm)
    nc_moe.reset_route_counters()
    for rows in (33, most):
        assert np.array_equal(_bits(read(0, rows)), _bits(mx.concatenate([read(at, at + 1) for at in range(rows)]))), rows
    assert nc_moe.route_counters()["moe_prompt_blocks"] == 0
    mx.eval(read(0, most + 1))
    assert nc_moe.route_counters()["moe_prompt_blocks"] == 2
