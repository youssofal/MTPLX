"""CPU-only unit tests for M1/M2 HC decode (R05/R09/R10) integration."""

from __future__ import annotations

import types

import pytest

from mtplx import profiles
from mtplx.kernels import hyper_connection_v3 as v3
from mtplx.kernels import r09_hc, r10_hc_rows
from mtplx.models import qwen4_exp


def test_profiles_allowlist_contains_r05_r09_r10():
    for key in (
        "MTPLX_R05_ATTN_SPLIT",
        "MTPLX_R09_HC",
        "MTPLX_R10_VERIFY",
        "MTPLX_R10_MODE",
    ):
        assert key in profiles.MODEL_RUNTIME_ENV_OVERRIDE_KEYS


@pytest.mark.parametrize(
    ("chip", "expected"),
    [
        ("Apple M1 Ultra", True),
        ("Apple M2 Max", True),
        ("Apple M5 Max", False),
    ],
)
def test_m1_m2_default_flags_and_explicit_override(monkeypatch, chip, expected):
    for key in ("MTPLX_R05_ATTN_SPLIT", "MTPLX_R09_HC", "MTPLX_R10_VERIFY"):
        monkeypatch.delenv(key, raising=False)
    qwen4_exp._is_apple_m1_or_m2.cache_clear()
    monkeypatch.setattr(
        "mtplx.hardware.detect_apple_silicon",
        lambda: {"chip": chip},
    )
    assert qwen4_exp._r05_attn_split_enabled() is expected
    assert qwen4_exp._r09_hc_enabled() is expected
    assert qwen4_exp._r10_verify_enabled() is False

    monkeypatch.setenv("MTPLX_R05_ATTN_SPLIT", "0")
    monkeypatch.setenv("MTPLX_R09_HC", "0")
    monkeypatch.setenv("MTPLX_R10_VERIFY", "0")
    assert qwen4_exp._r05_attn_split_enabled() is False
    assert qwen4_exp._r09_hc_enabled() is False
    assert qwen4_exp._r10_verify_enabled() is False
    qwen4_exp._is_apple_m1_or_m2.cache_clear()


def test_r09_r10_imports_and_v3_compat():
    assert callable(r09_hc.r09_read2)
    assert callable(r10_hc_rows.r10_read)
    assert v3.hyper_v3_supported(4, 2560, 320, group_size=64) is True
    assert r09_hc._capped_tg(256) <= 256
    assert r10_hc_rows._capped_tg(256) <= 256


def test_r05_build_segments():
    def _layer(is_linear: bool, has_ple: bool = False):
        return types.SimpleNamespace(
            is_linear=is_linear, ple=object() if has_ple else None
        )

    dummy = types.SimpleNamespace(
        layers=[
            _layer(True, False),
            _layer(True, True),
            _layer(True, False),
            _layer(False, False),
            _layer(True, False),
        ]
    )
    segs = qwen4_exp.Qwen4ExpTextModel._r05_build_segments(dummy)
    assert segs == [
        ("run", (None, (0,), None)),
        ("eager", 1),
        ("run", (None, (2,), 3)),
        ("attn", 3),
        ("run", (3, (4,), None)),
    ]


@pytest.fixture
def _mock_chip(monkeypatch):
    """Set a mocked chip name and clear the chip cache before and after."""

    def _set(chip: str) -> None:
        qwen4_exp._is_apple_m1_or_m2.cache_clear()
        monkeypatch.setattr(
            "mtplx.hardware.detect_apple_silicon",
            lambda: {"chip": chip},
        )

    for key in ("MTPLX_R05_ATTN_SPLIT", "MTPLX_R09_HC", "MTPLX_R10_VERIFY"):
        monkeypatch.delenv(key, raising=False)
    yield _set
    qwen4_exp._is_apple_m1_or_m2.cache_clear()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, False), ("1", True), ("0", False)],
)
def test_r10_verify_is_opt_in_on_m1(monkeypatch, _mock_chip, raw, expected):
    _mock_chip("Apple M1 Ultra")
    if raw is None:
        monkeypatch.delenv("MTPLX_R10_VERIFY", raising=False)
    else:
        monkeypatch.setenv("MTPLX_R10_VERIFY", raw)
    assert qwen4_exp._r10_verify_enabled() is expected


@pytest.mark.parametrize(
    ("chip", "raw", "expected"),
    [
        ("Apple M1 Ultra", None, True),
        ("Apple M1 Ultra", "0", False),
        ("Apple M5 Max", None, False),
    ],
)
@pytest.mark.parametrize(
    ("flag", "fn_name"),
    [
        ("MTPLX_R09_HC", "_r09_hc_enabled"),
        ("MTPLX_R05_ATTN_SPLIT", "_r05_attn_split_enabled"),
    ],
)
def test_r09_r05_default_on_m1_only(
    monkeypatch, _mock_chip, chip, raw, expected, flag, fn_name
):
    _mock_chip(chip)
    if raw is None:
        monkeypatch.delenv(flag, raising=False)
    else:
        monkeypatch.setenv(flag, raw)
    assert getattr(qwen4_exp, fn_name)() is expected


@pytest.mark.parametrize("module", [r09_hc, r10_hc_rows])
@pytest.mark.parametrize(
    ("tg", "expected"),
    [(512, 256), (256, 256), (48, 32), (16, 32)],
)
def test_capped_tg_uses_high_register_cap(monkeypatch, module, tg, expected):
    monkeypatch.setattr(
        "mtplx.kernels.hc_prefill.device_high_register_threadgroup_cap",
        lambda: 256,
    )
    assert module._capped_tg(tg) == expected


def test_r10_unknown_mode_raises_value_error(monkeypatch):
    def _no_kernel(*args, **kwargs):
        raise AssertionError("no Metal kernel must run")

    monkeypatch.setattr(r10_hc_rows, "r10_read_rows", _no_kernel)
    monkeypatch.setattr(r10_hc_rows, "r10_read_vec", _no_kernel)
    monkeypatch.setattr(r10_hc_rows, "CALLS", {})
    monkeypatch.setenv("MTPLX_R10_MODE", "bogus")
    x = types.SimpleNamespace(shape=(2, 4, 2560))
    with pytest.raises(ValueError, match="MTPLX_R10_MODE"):
        r10_hc_rows.r10_read(x, None, None, 4, 2560, 320)


def test_r05_build_segments_ple_attention_goes_eager():
    layers = [
        types.SimpleNamespace(is_linear=True, ple=None),
        types.SimpleNamespace(is_linear=False, ple=object()),
        types.SimpleNamespace(is_linear=True, ple=None),
        types.SimpleNamespace(is_linear=False, ple=None),
        types.SimpleNamespace(is_linear=True, ple=object()),
        types.SimpleNamespace(is_linear=True),
    ]
    dummy = types.SimpleNamespace(layers=layers)
    segs = qwen4_exp.Qwen4ExpTextModel._r05_build_segments(dummy)
    assert ("eager", 1) in segs
    assert ("eager", 4) in segs
    assert ("attn", 1) not in segs
    seen = []
    for kind, payload in segs:
        if kind in ("eager", "attn"):
            seen.append(payload)
        else:
            _head, idxs, _tail = payload
            seen.extend(idxs)
    assert sorted(seen) == list(range(len(layers)))
    assert len(seen) == len(set(seen))


def test_r05_dispatch_guard_needs_batch_one():
    import inspect

    src = inspect.getsource(qwen4_exp.Qwen4ExpTextModel._decode_layers_compiled)
    assert "h.shape[0] == 1" in src


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("module", [r09_hc, r10_hc_rows])
def test_r09_r10_reduction_order_is_v3(module, write):
    # Source check only, no kernel runs: 32 virtual simdgroups at stride 1024 and
    # a full 32-lane simd_sum, the hyper_connection_v3 R1 order.
    part = module._src_part(4, 2560, write)
    assert "constexpr int NORM_PASSES = 1024 / TG;" in part
    assert "d < GROUP; d += 1024" in part
    assert "sg + pass * NSG] = v;" in part
    norm2 = module._src_norm2(4, 2560)
    assert "* 32 + lane]);" in norm2 and "NSG" not in norm2
    assert "NORM_PASSES = 1024 / TG;" in v3._SRC_R1 and "d += 1024" in v3._SRC_R1


def test_r10_vec_norm_uses_32_partials():
    src = r10_hc_rows._src_norm2_vec(4, 2560, 3)
    assert "simd_sum(ps[(r * HC + g) * 32 + lane])" in src and "NSG" not in src
