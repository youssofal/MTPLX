"""Parameterized hyper_connection_v3 tests for Qwen4-35B-A3B and Flash-Next.

Covers:
- Both geometries: Flash-Next (hc=4, hidden=2560, lowrank=320) and
  Qwen4-35B-A3B (hc=4, hidden=2048, lowrank=256).
- Both dtypes: bfloat16 and float16.
- Single-row (1D decode) and multi-row (2D/3D verify) widths.
- Device probe and threadgroup selection (TG=256 on M1/M2/M3 and on
  fallback when TG=1024 is refused; TG=1024 preferred on M4/M5).
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

import mtplx.kernels.hyper_connection_v3 as hyper_v3
from mtplx.kernels.hyper_connection_v3 import (
    device_supports_hyper_v3,
    fused_hyper_read_v3,
    prepare_v3_pack,
    select_tg_size,
    supports_geometry,
)
from mtplx.models.qwen4_exp import GatedResidual
from mtplx.nax_detect import gpu_architecture

pytestmark = pytest.mark.skipif(
    mx.default_device().type != mx.DeviceType.gpu,
    reason="Metal kernels need the GPU",
)

GEOMETRIES = [
    pytest.param((4, 2560, 320), id="flash_next_2560_320"),
    pytest.param((4, 2048, 256), id="qwen4_moe_2048_256"),
]
DTYPES = [
    pytest.param(mx.bfloat16, id="bf16"),
    pytest.param(mx.float16, id="fp16"),
]


def _make_module(
    hc_count: int, hidden_size: int, lowrank: int, dtype: mx.Dtype, seed: int = 7
) -> GatedResidual:
    mx.random.seed(seed)
    args = SimpleNamespace(
        hc_count=hc_count,
        hidden_size=hidden_size,
        hc_lowrank=lowrank,
        rms_norm_eps=1e-6,
    )
    k = hc_count * hidden_size
    module = GatedResidual(args)
    module.input_mix_weight_down.weight = (
        mx.random.normal((lowrank, k)) * 0.02
    ).astype(dtype)
    module.input_mix_weight_up.weight = (mx.random.normal((k, lowrank)) * 0.02).astype(
        dtype
    )
    module.block_inject_weight.weight = (mx.random.normal((hc_count, k)) * 0.02).astype(
        dtype
    )
    module.hc_norm.weight = (1.0 + mx.random.normal((k,)) * 0.05).astype(dtype)
    mx.eval(module.parameters())
    return module


def _dequant_reference(
    pack, wn: mx.array, x: mx.array, hc_count: int, hidden_size: int, lowrank: int
) -> tuple[mx.array, mx.array]:
    """Plain MLX reference on the same dequantized 8-bit g64 weights."""
    w1 = mx.dequantize(pack[0], pack[1], pack[2], group_size=64, bits=8).astype(
        mx.float32
    )
    w2 = mx.dequantize(pack[3], pack[4], pack[5], group_size=64, bits=8).astype(
        mx.float32
    )
    lead = x.shape[:-1]
    k = hc_count * hidden_size
    grouped = x.reshape(*lead, hc_count, hidden_size).astype(mx.float32)
    rms = mx.rsqrt((grouped * grouped).mean(axis=-1, keepdims=True) + 1e-6)
    normed = (grouped * rms).reshape(*lead, k) * wn.astype(mx.float32)
    z1 = (normed @ w1.T) / float(hc_count)
    down = z1[..., :lowrank]
    mix_hidden = (down * mx.sigmoid(down)).astype(x.dtype).astype(mx.float32)
    mix = mx.sigmoid(mix_hidden @ w2.T)
    inject = 2.0 * mx.sigmoid(z1[..., lowrank:])
    mixed = (
        mix.reshape(*lead, hc_count, hidden_size)
        * normed.reshape(*lead, hc_count, hidden_size)
    ).mean(axis=-2)
    return mixed, inject


def test_device_supports_hyper_v3_and_selects_valid_tg():
    assert device_supports_hyper_v3() is True
    arch = gpu_architecture()
    is_m1_to_m3 = isinstance(arch, str) and any(
        tag in arch.lower() for tag in ("g13", "g14", "g15")
    )
    for hc, hidden, lowrank in ((4, 2560, 320), (4, 2048, 256)):
        for dtype in (mx.bfloat16, mx.float16):
            assert device_supports_hyper_v3(hc, hidden, lowrank, dtype) is True
            tg = select_tg_size(hc, hidden, lowrank, dtype)
            assert tg in (256, 1024)
            if is_m1_to_m3:
                assert tg == 256


@pytest.mark.parametrize(
    ("arch", "want"),
    [
        ("applegpu_g13d", (256,)),
        ("applegpu_g14s", (256,)),
        ("applegpu_g15s", (256,)),
        ("applegpu_g16s", (1024, 256)),
        ("applegpu_g17d", (1024, 256)),
        ("applegpu_g18p", (256,)),
        (None, (256,)),
    ],
)
def test_preferred_tg_candidates_by_architecture(arch, want):
    assert hyper_v3._preferred_tg_candidates(arch) == want


def test_tg_fallback_from_1024_to_256_when_pipeline_refuses_1024(monkeypatch):
    real_dispatch = hyper_v3._dispatch_v3
    seen_tgs: list[int] = []

    def refuse_1024(x_row, wn, pack, hc, hidden, lowrank, tg_size):
        seen_tgs.append(tg_size)
        if tg_size == 1024:
            raise ValueError(
                "Thread group size (1024) is greater than  "
                "the maximum allowed threads per threadgroup (384)."
            )
        return real_dispatch(x_row, wn, pack, hc, hidden, lowrank, tg_size)

    monkeypatch.setattr(hyper_v3, "gpu_architecture", lambda: "applegpu_g16s")
    monkeypatch.setattr(hyper_v3, "_dispatch_v3", refuse_1024)
    select_tg_size.cache_clear()
    try:
        assert select_tg_size(4, 2048, 256, mx.float16) == 256
        assert device_supports_hyper_v3(4, 2048, 256, mx.float16) is True
        assert seen_tgs == [1024, 256]
    finally:
        select_tg_size.cache_clear()


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "lead_shape",
    [
        pytest.param((), id="decode_1d"),
        pytest.param((2,), id="verify_2r"),
        pytest.param((4,), id="verify_4r"),
        pytest.param((1, 8), id="verify_1x8r"),
    ],
)
def test_numeric_parity_vs_dequant_reference(geometry, dtype, lead_shape):
    hc, hidden, lowrank = geometry
    k = hc * hidden
    module = _make_module(hc, hidden, lowrank, dtype, seed=11)
    pack = prepare_v3_pack(module)

    mx.random.seed(19)
    x = (mx.random.normal((*lead_shape, k)) * 0.5).astype(dtype)
    mixed_k, inject_k = fused_hyper_read_v3(x, module.hc_norm.weight, pack)
    mixed_r, inject_r = _dequant_reference(
        pack, module.hc_norm.weight, x, hc, hidden, lowrank
    )
    mx.eval(mixed_k, inject_k, mixed_r, inject_r)

    assert mixed_k.shape == (*lead_shape, hidden)
    assert inject_k.shape == (*lead_shape, hc)
    assert mixed_k.dtype == dtype
    assert inject_k.dtype == dtype

    tol = 1e-2 if dtype == mx.bfloat16 else 2e-3
    m_err = mx.abs(mixed_k.astype(mx.float32) - mixed_r).max().item()
    i_err = mx.abs(inject_k.astype(mx.float32) - inject_r).max().item()
    assert m_err < tol, f"{geometry} {dtype} {lead_shape}: mixed max abs {m_err}"
    assert i_err < tol, f"{geometry} {dtype} {lead_shape}: inject max abs {i_err}"


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_explicit_args_and_eager_module_closeness(geometry, dtype, monkeypatch):
    hc, hidden, lowrank = geometry
    k = hc * hidden
    module = _make_module(hc, hidden, lowrank, dtype, seed=23)
    pack = prepare_v3_pack(module)

    mx.random.seed(29)
    x = (mx.random.normal((k,)) * 0.5).astype(dtype)
    selected_tg = select_tg_size(hc, hidden, lowrank, dtype)
    mixed_auto, inject_auto = fused_hyper_read_v3(x, module.hc_norm.weight, pack)
    mixed_exp, inject_exp = fused_hyper_read_v3(
        x,
        module.hc_norm.weight,
        pack,
        hc_count=hc,
        hidden_size=hidden,
        lowrank=lowrank,
        tg_size=selected_tg,
    )

    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC", "0")
    mixed_eager, _, inject_eager = module(x.reshape(1, 1, k))
    mx.eval(mixed_auto, inject_auto, mixed_exp, inject_exp, mixed_eager, inject_eager)

    assert mx.array_equal(mixed_auto, mixed_exp).item()
    assert mx.array_equal(inject_auto, inject_exp).item()

    eager_m = mixed_eager.reshape(hidden).astype(mx.float32)
    eager_i = inject_eager.reshape(hc).astype(mx.float32)
    scale = mx.abs(eager_m).max().item() + 1e-6
    rel_m = (mx.abs(mixed_auto.astype(mx.float32) - eager_m) / scale).max().item()
    abs_i = mx.abs(inject_auto.astype(mx.float32) - eager_i).max().item()
    assert rel_m < 5e-2, f"{geometry} {dtype}: mixed vs eager rel err {rel_m}"
    assert abs_i < 5e-2, f"{geometry} {dtype}: inject vs eager abs err {abs_i}"


def test_geometry_validation_and_empty_batch():
    assert supports_geometry(4, 2560, 320) is True
    assert supports_geometry(4, 2048, 256) is True
    assert supports_geometry(4, 2048, 300) is False
    assert supports_geometry(0, 2048, 256) is False

    module = _make_module(4, 2048, 256, mx.float16, seed=31)
    pack = prepare_v3_pack(module)

    empty = mx.zeros((0, 8192), dtype=mx.float16)
    mixed, inject = fused_hyper_read_v3(empty, module.hc_norm.weight, pack)
    assert mixed.shape == (0, 2048) and mixed.dtype == mx.float16
    assert inject.shape == (0, 4) and inject.dtype == mx.float16

    with pytest.raises(ValueError, match="disagrees with pack geometry"):
        fused_hyper_read_v3(
            mx.zeros((8192,), dtype=mx.float16),
            module.hc_norm.weight,
            pack,
            hidden_size=2560,
        )
    with pytest.raises(ValueError, match="expected x_row last dim 8192"):
        fused_hyper_read_v3(
            mx.zeros((10240,), dtype=mx.float16), module.hc_norm.weight, pack
        )
