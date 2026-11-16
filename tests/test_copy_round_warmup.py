"""The warm-up builds a copy round's pipelines for the served model, and only when a wide lane is on."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.kernels import copy_round_warmup as warmup

LANE_SWITCHES = (
    "MTPLX_NAX_FLASH_WIDE",
    "MTPLX_NAX_M16_PIPELINED",
    "MTPLX_NAX_M32_TILE",
    "MTPLX_MULTIROW_QMM",
    "MTPLX_CONTEXT_COPY_K",
    "MTPLX_CONTEXT_COPY_PROBATION_K",
)


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_attention_heads = 6
        self.num_key_value_heads = 2
        self.scale = 16**-0.5
        self.q_proj = nn.QuantizedLinear.from_linear(nn.Linear(64, 96, bias=False), group_size=32, bits=4)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = _Attention()
        self.up = nn.QuantizedLinear.from_linear(nn.Linear(64, 128, bias=False), group_size=32, bits=4)
        self.down = nn.QuantizedLinear.from_linear(nn.Linear(128, 64, bias=False), group_size=64, bits=4)
        self.head = nn.QuantizedLinear.from_linear(nn.Linear(64, 32, bias=False), group_size=64, bits=8)


@pytest.fixture
def served(monkeypatch):
    for switch in LANE_SWITCHES:
        monkeypatch.delenv(switch, raising=False)
    model = _Model()
    model.set_dtype(mx.bfloat16)
    monkeypatch.setattr(warmup, "_SERVED", None)
    warmup.note_served_model(model)
    return warmup._SERVED


def test_the_served_models_four_bit_widths_and_attention_are_read(served):
    assert served.dtype == mx.bfloat16
    # The 8-bit head is not a wide-lane product: only the 4-bit projections count.
    assert served.products == frozenset({(64, 32), (128, 64)})
    assert served.attention == (6, 2, 16)


def test_the_widths_run_from_the_shortest_full_block_to_the_longest(served, monkeypatch):
    # A cut block forwards any width under its own, so none in between is left to a request.
    assert warmup.copy_round_widths() == tuple(range(9, 26))
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_K", "16")
    assert warmup.copy_round_widths() == tuple(range(9, 18))


def test_nothing_is_launched_with_no_wide_lane_on(served, monkeypatch):
    def launched(*args, **kwargs):
        raise AssertionError("a pipeline was built with every wide lane off")

    monkeypatch.setattr(warmup, "_warm_products", launched)
    monkeypatch.setattr(warmup, "_warm_attention", launched)
    assert warmup.warm_copy_round_pipelines() == {}


def test_each_width_is_launched_once_per_product_shape_and_attention_only_with_its_lane(served, monkeypatch):
    seen = []

    def wide_attention(*, queries, keys, values, offset, scale):
        seen.append((tuple(queries.shape), tuple(keys.shape), int(offset)))
        return mx.zeros(queries.shape, dtype=queries.dtype)

    monkeypatch.setattr(warmup, "sdpa_nax_flash_dsplit_wide", wide_attention)

    monkeypatch.setenv("MTPLX_NAX_M16_PIPELINED", "1")
    assert warmup.warm_copy_round_pipelines() == {"products": 34, "attention": 0}
    assert seen == []

    monkeypatch.setenv("MTPLX_NAX_FLASH_WIDE", "1")
    assert warmup.warm_copy_round_pipelines() == {"products": 34, "attention": 17}
    assert [queries for queries, _, _ in seen] == [(1, 6, width, 16) for width in range(9, 26)]
    assert {keys for _, keys, _ in seen} == {(1, 2, 8192, 16)}


def test_a_launch_that_fails_does_not_stop_the_warm_up(served, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no such pipeline on this toolchain")

    monkeypatch.setenv("MTPLX_NAX_M32_TILE", "1")
    monkeypatch.setattr(warmup, "_warm_products", broken)
    assert warmup.warm_copy_round_pipelines() == {"products": 0, "attention": 0}


def test_no_model_noted_means_nothing_to_warm(monkeypatch):
    monkeypatch.setattr(warmup, "_SERVED", None)
    monkeypatch.setenv("MTPLX_NAX_FLASH_WIDE", "1")
    assert warmup.warm_copy_round_pipelines() == {}
