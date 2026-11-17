"""The prefill profiler measures a forward without changing it.

``mtplx.prefill_profile`` wraps a model's modules and the heavy MLX operations
for the length of one prefill forward. These tests pin what the lane's chunk
table relies on: nothing happens without the switch or outside the prefill
phase; the profiled forward returns the same bits; every patch is undone, also
when the forward raises; each size class is profiled once; products carry
their arithmetic and modules their paths.
"""

from __future__ import annotations

import json

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx import prefill_profile
from mtplx.attention_context import attention_phase


class _Block(nn.Module):
    def __init__(self, dims: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dims)
        self.up = nn.QuantizedLinear(dims, hidden, bias=False, group_size=64, bits=4)
        self.down = nn.QuantizedLinear(hidden, dims, bias=False, group_size=64, bits=4)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.up(self.norm(x))
        return x + self.down(nn.silu(h))


class _Toy(nn.Module):
    def __init__(self, dims: int = 128, hidden: int = 256, layers: int = 2) -> None:
        super().__init__()
        self.layers = [_Block(dims, hidden) for _ in range(layers)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        q = x.reshape(1, x.shape[1], 2, -1).transpose(0, 2, 1, 3)
        attended = mx.fast.scaled_dot_product_attention(q, q, q, scale=0.125, mask="causal")
        return attended.transpose(0, 2, 1, 3).reshape(x.shape)


class _Runtime:
    def __init__(self, model) -> None:
        self.model = model


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(prefill_profile, "_DONE", set())
    monkeypatch.setattr(prefill_profile, "_PEAKS_DONE", True)  # peaks: their own test
    monkeypatch.setenv(prefill_profile.ENV, str(tmp_path))
    yield


def _inputs(rows: int, dims: int = 128) -> mx.array:
    x = mx.random.normal((1, rows, dims), key=mx.random.key(rows))
    mx.eval(x)
    return x


def _profiled(rt, x):
    with attention_phase("prefill"):
        with prefill_profile.forward_scope(rt, x.shape[1]):
            out = rt.model(x)
        mx.eval(out)
    return out


def test_nothing_happens_without_the_switch_or_outside_prefill(monkeypatch, tmp_path):
    rt = _Runtime(_Toy())
    x = _inputs(1024)
    original = mx.quantized_matmul
    with prefill_profile.forward_scope(rt, 1024):  # no prefill phase
        assert mx.quantized_matmul is original
        mx.eval(rt.model(x))
    monkeypatch.delenv(prefill_profile.ENV)
    with attention_phase("prefill"):
        with prefill_profile.forward_scope(rt, 1024):
            assert mx.quantized_matmul is original
    assert list(tmp_path.iterdir()) == []


def test_the_profiled_forward_is_bit_identical_and_everything_is_restored(tmp_path):
    model = _Toy()
    mx.eval(model.parameters())
    rt = _Runtime(model)
    x = _inputs(1024)
    reference = model(x)
    mx.eval(reference)
    originals = (mx.quantized_matmul, mx.fast.scaled_dot_product_attention, _Block.__dict__["__call__"])
    out = _profiled(rt, x)
    assert mx.array_equal(out, reference).item()
    assert mx.quantized_matmul is originals[0]
    assert mx.fast.scaled_dot_product_attention is originals[1]
    assert _Block.__dict__["__call__"] is originals[2]
    assert "__call__" not in nn.QuantizedLinear.__dict__ or nn.QuantizedLinear.__dict__["__call__"].__name__ == "__call__"

    files = sorted(tmp_path.glob("forward-wide-1024rows-*.json"))
    assert len(files) == 1
    report = json.loads(files[0].read_text())
    assert report["broken"] is None and report["failed"] is None
    frames = {frame["key"]: frame for frame in report["frames"]}
    product = frames["layers.0.up:quantized_matmul"]
    assert product["calls"] == 1
    assert product["flops"] == 2 * 1024 * 256 * 128
    assert frames["layers.1.down:quantized_matmul"]["flops"] == 2 * 1024 * 128 * 256
    sdpa = next(frame for key, frame in frames.items() if key.endswith(":scaled_dot_product_attention"))
    # Causal: each of 1,024 rows reads keys up to itself, 2 heads, 64 + 64 dims.
    assert sdpa["flops"] == 2 * 1 * 2 * (1024 * 1025 // 2) * (64 + 64)
    assert frames["layers.0"]["incl_s"] >= frames["layers.0.up"]["incl_s"]
    assert report["marks"] > 0


def test_each_size_class_is_profiled_once_and_tiny_forwards_never(tmp_path):
    rt = _Runtime(_Toy())
    _profiled(rt, _inputs(1024))
    _profiled(rt, _inputs(2048))  # wide again: not profiled
    _profiled(rt, _inputs(117))  # narrow: profiled
    _profiled(rt, _inputs(8))  # decode-sized: never
    names = sorted(path.name.split("-")[1] for path in tmp_path.glob("forward-*.json"))
    assert names == ["narrow", "wide"]


def test_a_forward_that_raises_restores_every_patch(tmp_path):
    class _Boom(_Toy):
        def __call__(self, x):
            super().__call__(x)
            raise RuntimeError("boom")

    rt = _Runtime(_Boom())
    original = mx.quantized_matmul
    with pytest.raises(RuntimeError):
        with attention_phase("prefill"):
            with prefill_profile.forward_scope(rt, 1024):
                rt.model(_inputs(1024))
    assert mx.quantized_matmul is original
    assert "__call__" not in _Boom.__dict__ or _Boom.__dict__["__call__"].__qualname__.endswith("_Boom.__call__")
    report = json.loads(next(tmp_path.glob("forward-*.json")).read_text())
    assert report["failed"].startswith("RuntimeError")


def test_the_peaks_are_written_once(monkeypatch, tmp_path):
    monkeypatch.setattr(prefill_profile, "_PEAKS_DONE", False)
    model = _Toy()
    mx.eval(model.parameters())
    prefill_profile._measure_peaks_once(_Runtime(model), tmp_path, [])
    prefill_profile._measure_peaks_once(_Runtime(model), tmp_path, [])
    files = list(tmp_path.glob("peaks-*.json"))
    assert len(files) == 1
    report = json.loads(files[0].read_text())
    assert "error" not in report, report.get("error")
    assert report["matmul_bfloat16_4096x4096x4096"]["tflops"] > 0
    assert report["model_linear_2048_rows"]["out"] == 256


class _Cache:
    def __init__(self, offset: int) -> None:
        self.offset = offset


def test_a_row_window_after_long_history_profiles_one_coarse_forward(monkeypatch, tmp_path):
    """MTPLX_PREFILL_PROFILE_ROWS and _MIN_CONTEXT pick the agent-turn suffix
    (a few dozen rows after a long history); the coarse detail times only the
    blocks, without ops, functions or the peaks run."""

    monkeypatch.setenv(prefill_profile.ROWS_ENV, "16-64")
    monkeypatch.setenv(prefill_profile.MIN_CONTEXT_ENV, "1000")
    monkeypatch.setenv(prefill_profile.DETAIL_ENV, "coarse")
    monkeypatch.setattr(prefill_profile, "_COARSE_PARTS", frozenset({"norm", "up", "down"}))
    rt = _Runtime(_Toy())
    original = mx.quantized_matmul
    for rows, history in ((48, 10), (128, 5000), (48, 5000), (40, 6000)):
        x = _inputs(rows)
        with attention_phase("prefill"):
            with prefill_profile.forward_scope(rt, rows, [_Cache(history)]):
                assert mx.quantized_matmul is original  # coarse: no op patches
                out = rt.model(x)
            mx.eval(out)
    written = sorted(path.name for path in tmp_path.glob("forward-*.json"))
    assert written == [next(iter(written))] and written[0].startswith("forward-window-48rows-")
    report = json.loads((tmp_path / written[0]).read_text())
    assert report["detail"] == "coarse" and report["context_before"] == 5000
    keys = {frame["key"] for frame in report["frames"]}
    assert "layers.0.up" in keys and "layers.1.down" in keys
    assert not list(tmp_path.glob("peaks-*.json"))
