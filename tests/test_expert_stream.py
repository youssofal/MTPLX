# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano with part of its experts on the SSD: what fits, and the same bits."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mtplx import expert_stream, memory_plan
from mtplx.engine import runtime as engine_runtime
from mtplx.engine.site import ReplaySite, load_early
from mtplx.errors import ModelTooLargeError
from mtplx.kernels import nemochonk_moe as moe
from mtplx.memory_plan import GIB, nano_placement
from mtplx.model_catalog import NEMOCHONK_CATALOG, evaluate_feasibility

load_early()  # a recording needs the hooks in place before the first kernel is built

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
CONFIG = {
    "model_type": "nemochonk", "hidden_size": 3072, "num_hidden_layers": 72, "vocab_size": 262144,
    "hybrid_layer_pattern": PATTERN, "head_dim": 256, "n_kv_heads": 1,
    "moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_hidden_dim": 4096, "expert_latent_dim": 768},
}
# Bytes of the three published tiers' weight files.
PACKS = {"bare-speed": 56_510_000_000, "optimized-speed": 59_260_000_000, "optimized-quality": 63_290_000_000}
MACS = (16, 24, 32, 36, 48, 64, 96, 128, 192)


@pytest.fixture(autouse=True)
def _plain_mac(monkeypatch):
    for name in ("MTPLX_MEMORY_BUDGET", "MTPLX_MEMORY_LIMIT_BYTES"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("tier", PACKS)
def test_the_catalog_and_the_engine_agree_on_every_mac(tier):
    rows = [m for m in NEMOCHONK_CATALOG if m.id.startswith(f"mistral5-nano-{tier}")]
    assert len(rows) == 2
    for gib in MACS:
        placement = nano_placement(CONFIG, PACKS[tier], total_ram_bytes=gib * GIB)
        for row in rows:
            verdict = evaluate_feasibility(row, chip_tier="modern", ram_gib=gib)
            said = {"insufficient_memory": "refuse", "streams_from_ssd": "stream"}.get(verdict.verdict, "memory")
            assert said == placement.mode, (row.id, gib, verdict)
            if said == "stream":
                assert verdict.speed_percent == placement.speed_percent, (row.id, gib)
                assert f"about {verdict.speed_percent}% of full speed" in placement.describe()


def test_the_app_states_the_same_sizes_and_speeds():
    swift = (Path(__file__).parents[1] / "apps/MTPLXApp/Sources/MTPLXAppCore/Models/MTPLXModelOption.swift").read_text()
    for row in NEMOCHONK_CATALOG:
        block = swift[swift.index(f'id: "{row.id}",') :]
        stated = re.search(r"streamedSpeed: \[([^\]]+)\]", block)[1]
        assert tuple(tuple(map(int, pair.split(":"))) for pair in stated.split(",")) == row.streamed_speed, row.id


def test_a_mac_that_holds_the_pack_is_left_alone():
    placement = nano_placement(CONFIG, PACKS["bare-speed"], total_ram_bytes=96 * GIB)
    assert placement.mode == "memory" and placement.streamed_bytes == 0
    assert nano_placement({"model_type": "qwen4_moe"}, PACKS["bare-speed"], total_ram_bytes=16 * GIB) is None


def test_streaming_leaves_room_for_a_long_chat():
    placement = nano_placement(CONFIG, PACKS["bare-speed"], total_ram_bytes=64 * GIB)
    assert placement.mode == "stream" and 128 <= placement.slots < 512
    plan = memory_plan.plan_memory(
        total_ram_bytes=64 * GIB, model_weights_bytes=placement.resident_bytes,
        kv_bytes_per_token=memory_plan.dense_kv_bytes_per_token_from_config(CONFIG), model_max_context=1 << 20,
    )
    assert plan.model_fits and plan.context_window_fit >= 128_000


@pytest.mark.parametrize("average", [128, 264, 399, 500])
def test_layers_share_the_slots_by_how_widely_they_pick(average):
    use = np.load(expert_stream._USE_FILE).astype(np.float32)
    slots = expert_stream.share_slots(average)
    assert len(slots) == 28 and sum(slots) == 28 * average and min(slots) >= 96 and max(slots) <= 512
    found = lambda counts: sum(np.sort(row)[-n:].sum() for row, n in zip(use, counts))
    assert found(slots) > found([average] * 28)


def _pack(folder: Path, *, layers=(3, 6), experts=64, latent=32, hidden=64, seed=0) -> list[Path]:
    """A pack that holds only experts, each in one piece, behind a header of odd length."""

    rng = np.random.default_rng(seed)
    header, blob = {"__metadata__": {"pad": "x" * 7}}, bytearray()
    for layer in layers:
        for expert in range(experts):
            for proj, rows, cols in (("w1", hidden, latent), ("w2", latent, hidden)):
                for leaf, width, low, high in (("weight", cols // 2, 0, 256), ("weight_scale", cols // 32, 120, 130)):
                    data = rng.integers(low, high, (rows, width), dtype=np.uint8).tobytes()
                    header[f"layers.{layer}.experts.{expert}.{proj}.{leaf}"] = {
                        "dtype": "U8", "shape": [rows, width], "data_offsets": [len(blob), len(blob) + len(data)]}
                    blob += data
    text = json.dumps(header).encode()
    path = folder / "model-00001.safetensors"
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(blob))
    return [path]


def _resident(shards: list[Path], layer: int, experts: int) -> list[mx.array]:
    """A layer's experts as a model that holds them all stores them."""

    raw = mx.load(str(shards[0]))
    out = []
    for proj, leaf in expert_stream.PARTS:
        stacked = mx.stack([raw[f"layers.{layer}.experts.{e}.{proj}.{leaf}"] for e in range(experts)])
        stacked = stacked.view(mx.uint32) if leaf == "weight" else stacked
        out.append(moe.moe_gpu_layout(stacked, down=proj == "w2"))
    mx.eval(out)
    return out


def _codes(words: np.ndarray) -> np.ndarray:
    """``nc_e2m1_code`` of native/kernels/v3/nemochonk_moe.metal."""

    moves = ((0x00070007, 9), (0x00080008, 12), (0x00700070, 2), (0x00800080, 5),
             (0x07000700, -5), (0x08000800, 3), (0x70007000, -12), (0x80008000, -2))
    out = np.zeros_like(words)
    for mask, by in moves:
        kept = words & np.uint32(mask)
        out |= kept << np.uint32(by) if by > 0 else kept >> np.uint32(-by)
    return out


def _stored(shards: list[Path], layer: int, experts: int) -> list[np.ndarray]:
    """The same worked out on the CPU, value by value, for experts that have a kernel layout."""

    raw = mx.load(str(shards[0]))
    out = []
    for proj, leaf in expert_stream.PARTS:
        rows = np.stack([np.array(raw[f"layers.{layer}.experts.{e}.{proj}.{leaf}"]) for e in range(experts)])
        E, N, last = rows.shape
        if proj == "w1":
            out.append(_codes(rows.view(np.uint32)).reshape(E, N, last // 16, 4) if leaf == "weight" else rows)
        elif leaf == "weight":
            values = np.stack([rows & 15, rows >> 4], axis=-1).reshape(E, N // 256, 256, 2 * last).swapaxes(2, 3)
            lines = values[..., 0::2] | values[..., 1::2] << 4
            out.append(_codes(np.ascontiguousarray(lines).view(np.uint32)))
        else:
            out.append(rows.reshape(E, N // 256, 256, last).swapaxes(2, 3))
    return out


KERNEL_SIZE = {"latent": 256, "hidden": 1024}  # the smallest expert the kernels have a layout for


needs_engine = pytest.mark.skipif(not engine_runtime.available(), reason="the native engine is not built")


@needs_engine
@pytest.mark.parametrize("size", [{}, KERNEL_SIZE], ids=["pack order", "kernel layout"])
def test_loaded_slots_hold_the_packs_experts_and_busy_ones_stay(tmp_path, size):
    shards = _pack(tmp_path, **size)
    stream = expert_stream.ExpertStream(expert_stream.read_table(shards), [20, 24], uncached=False)
    whole = _stored(shards, 6, 64) if size else _resident(shards, 6, 64)
    rng = np.random.default_rng(1)
    for _ in range(30):
        wanted, busy = np.split(rng.permutation(64)[:20], [12])
        busy = [int(e) for e in busy if stream.bank.resident(1)[e] >= 0]
        slots = stream.bank.load(1, wanted.tolist(), [1.0] * len(wanted), busy)
        held = stream.bank.resident(1)
        assert all(held[e] >= 0 for e in busy) and [held[e] for e in wanted] == slots
        for part in range(4):
            got = np.array(stream.arrays[4 + part])[slots]
            np.testing.assert_array_equal(got, np.array(whole[part])[wanted])
    assert stream.bank.error() == ""


@needs_engine
@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("size", [{}, KERNEL_SIZE], ids=["pack order", "kernel layout"])
@pytest.mark.parametrize("rows", [1, 2, 3, 6, 9, 32, 33, 200])
def test_streamed_experts_give_the_resident_bits(tmp_path, rows, size, dtype):
    """Decode turns, a short pass that overflows the slots, and wide passes in groups."""

    shards, top_k, slots, latent = _pack(tmp_path, **size), 4, 24, size.get("latent", 32)
    stream = expert_stream.ExpertStream(expert_stream.read_table(shards), [slots, 40], uncached=True)
    whole = _resident(shards, 3, 64)
    layer = stream.layer(3)
    mx.random.seed(rows)
    norm = mx.ones((latent,), dtype=dtype)
    for _ in range(4):
        z = mx.random.normal((rows, latent)).astype(dtype)
        ids, weights = moe.moe_router_topk(mx.random.normal((rows, 64)), top_k=top_k)
        want = moe.moe_mxfp4_latent_forward(z, *whole, ids, weights, norm)
        got = layer.finish(z, layer.begin((ids, weights)), norm, eps=1e-5, clamp_scale=16.0, output_signs=None, after=())
        mx.eval(want, got)
        assert mx.array_equal(want.view(mx.uint16), got.view(mx.uint16)), rows
    assert stream.bank.error() == ""


@needs_engine
@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")
def test_a_pass_never_overwrites_the_experts_of_one_still_to_run(tmp_path):
    """Passes built one after another and evaluated last to first."""

    shards, dtype = _pack(tmp_path), mx.bfloat16
    stream = expert_stream.ExpertStream(expert_stream.read_table(shards), [16, 21], uncached=False)
    whole, layer, norm = _resident(shards, 3, 64), stream.layer(3), mx.ones((32,), dtype=dtype)
    want, got = [], []
    for rows in (3, 3, 1, 200, 3, 2, 33, 3, 3):
        z = mx.random.normal((rows, 32)).astype(dtype)
        ids, weights = moe.moe_router_topk(mx.random.normal((rows, 64)), top_k=4)
        want.append(moe.moe_mxfp4_latent_forward(z, *whole, ids, weights, norm))
        got.append(layer.finish(z, layer.begin((ids, weights)), norm, eps=1e-5, clamp_scale=16.0, output_signs=None, after=()))
    for a, b in reversed(list(zip(want, got))):
        assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)), a.shape


def leave_used_buffers(seed):
    """MLX's pool as a busy server leaves it: small buffers, each a little too long, full of old bytes."""

    mx.synchronize()
    mx.clear_cache()
    rng = np.random.default_rng(seed)
    used = [mx.array(rng.integers(1, 256, size, dtype=np.uint8)) for size in range(14, 64, 4) for _ in range(8)]
    mx.eval(used)


@needs_engine
@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")
@pytest.mark.parametrize("rows", [1, 3])
def test_a_recorded_round_replays_with_its_reads(tmp_path, rows):
    """Two layers, each asking while other work runs, recorded once and replayed on new picks."""

    shards, dtype = _pack(tmp_path, **KERNEL_SIZE), mx.bfloat16
    stream = expert_stream.ExpertStream(expert_stream.read_table(shards), [16, 21], uncached=False)
    whole = [_resident(shards, layer, 64) for layer in (3, 6)]
    mx.random.seed(5)
    gates = [mx.random.normal((256, 64)) for _ in range(2)]
    norm = mx.ones((256,), dtype=dtype)
    mx.eval(gates, norm)

    def round_(z, streamed):
        for index, sublayer in enumerate((3, 6)):
            route = moe.moe_router_topk(z.astype(mx.float32) @ gates[index], top_k=4)
            if streamed:
                layer = stream.layer(sublayer)
                ahead = layer.begin(route)
                front = mx.depends(z, ahead.asked) + 1
                routed = layer.finish(z, ahead, norm, eps=1e-5, clamp_scale=16.0, output_signs=None, after=(front,))
            else:
                front = z + 1
                routed = moe.moe_mxfp4_latent_forward(z, *whole[index], *route, norm)
            z = (routed + front) * 0.5
        return z

    site = ReplaySite("test.experts")
    site.pin_from(lambda: [*stream.arrays, stream.bank.mailbox, *gates, norm])
    native = 0
    for call in range(16):
        z = mx.random.normal((rows, 256)).astype(dtype)
        mx.eval(z)
        leave_used_buffers(call)
        ticket = site.begin("round", [z])
        if ticket.native:
            got, native = ticket.outputs[0], native + 1
        else:
            got = round_(z, True)
            ticket.finish([got])
        mx.eval(got)
        want = round_(z, False)
        assert mx.array_equal(want.view(mx.uint16), got.view(mx.uint16)), (call, ticket.native)
    assert native >= 8, site.report()
    stats = stream.bank.stats()
    assert stats["misses"] > 0 and stream.bank.error() == ""


@needs_engine
def test_a_pack_that_vanishes_is_an_error_not_a_wrong_answer(tmp_path):
    shards = _pack(tmp_path)
    table = expert_stream.read_table(shards)
    stream = expert_stream.ExpertStream(table, [24, 24], uncached=False)
    with open(shards[0], "r+b") as handle:
        handle.truncate(int(table.offset_of[1, 5, 0]))
    stream.bank.load(1, [40], [1.0], [])
    assert "could not be read" in stream.bank.error()
    with pytest.raises(RuntimeError, match="could not be read"):
        stream.layer(3).begin((mx.zeros((1, 4), mx.int32), mx.zeros((1, 4))))


def test_a_mac_too_small_is_refused_before_any_weight_is_read(tmp_path, monkeypatch):
    shard = tmp_path / "model-00001.safetensors"
    with open(shard, "wb") as handle:
        handle.truncate(PACKS["bare-speed"])  # sparse: no header, so reading it would fail
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "24G")
    with pytest.raises(ModelTooLargeError, match="36 GB of memory or more"):
        expert_stream.slots_for_this_mac(CONFIG, [shard])
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "48G")
    assert 128 <= expert_stream.slots_for_this_mac(CONFIG, [shard]) < 512


def test_start_and_serve_refuse_before_the_download(monkeypatch):
    from mtplx.commands.public import _require_memory_to_run

    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "36G")
    _require_memory_to_run("Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed")
    with pytest.raises(ModelTooLargeError, match="48 GB of memory or more, so it was not downloaded"):
        _require_memory_to_run("Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality")
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "8G")
    _require_memory_to_run("Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed")  # not this rule's to refuse


def test_a_refusal_is_one_line_in_the_terminal_not_a_traceback(monkeypatch, capsys):
    from mtplx import cli, config

    def refuse(_args):
        raise ModelTooLargeError("This model needs a Mac with 36 GB of memory or more.")

    monkeypatch.setattr(config, "apply_user_config", refuse)
    assert cli.main(["models"]) == 6
    assert capsys.readouterr().err.strip().endswith("error: This model needs a Mac with 36 GB of memory or more.")
