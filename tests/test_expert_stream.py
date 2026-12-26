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

from mtplx import expert_stream, memory_plan, nax_detect
from mtplx.engine import runtime as engine_runtime
from mtplx.engine.site import ReplaySite, load_early
from mtplx.errors import ModelTooLargeError
from mtplx.kernels import nemochonk_moe as moe
from mtplx.memory_plan import GIB, expert_placement
from mtplx.model_catalog import OFFICIAL_CATALOG, evaluate_feasibility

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
NANO = [m for m in OFFICIAL_CATALOG if m.id.startswith("mistral5-nano-")]


@pytest.fixture(autouse=True)
def _plain_mac(monkeypatch):
    for name in ("MTPLX_MEMORY_BUDGET", "MTPLX_MEMORY_LIMIT_BYTES"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("tier", PACKS)
def test_the_catalog_and_the_engine_agree_on_every_mac(tier):
    rows = [m for m in NANO if m.id.startswith(f"mistral5-nano-{tier}")]
    assert len(rows) == 2
    for gib in MACS:
        placement = expert_placement(CONFIG, PACKS[tier], total_ram_bytes=gib * GIB)
        for row in rows:
            verdict = evaluate_feasibility(row, chip_tier="modern", ram_gib=gib)
            said = {"insufficient_memory": "refuse", "streams_from_ssd": "stream"}.get(verdict.verdict, "memory")
            assert said == placement.mode, (row.id, gib, verdict)
            if said == "stream":
                assert verdict.speed_percent == placement.speed_percent, (row.id, gib)
                assert f"about {verdict.speed_percent}% of full speed" in placement.describe()


def test_the_app_states_the_same_sizes_and_speeds():
    swift = (Path(__file__).parents[1] / "apps/MTPLXApp/Sources/MTPLXAppCore/Models/MTPLXModelOption.swift").read_text()
    streamed = [m for m in OFFICIAL_CATALOG if m.streamed_speed is not None]
    assert {*NANO} < {*streamed}
    for row in streamed:
        block = swift[swift.index(f'id: "{row.id}",') :]
        block = block[: block.index("recommendedFor:")]
        stated = re.search(r"streamedSpeed: \[([^\]]+)\]", block)[1]
        assert tuple(tuple(map(int, pair.split(":"))) for pair in stated.split(",")) == row.streamed_speed, row.id


def test_a_limit_runs_the_pack_as_the_smaller_mac_does(monkeypatch):
    """The app offers three quarters of each Mac size as the memory limit and states that Mac's speed for it."""

    for row in NANO:
        tier = row.id.removeprefix("mistral5-nano-").removesuffix("-fp16")
        for gib, percent in row.streamed_speed:
            smaller = expert_placement(CONFIG, PACKS[tier], total_ram_bytes=gib * GIB)
            monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(gib * GIB * 3 // 4))
            limited = expert_placement(CONFIG, PACKS[tier], total_ram_bytes=128 * GIB)
            monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES")
            assert (limited.mode, limited.slots, limited.speed_percent) == (smaller.mode, smaller.slots, percent), (row.id, gib)


@pytest.mark.parametrize("mac", [48, 64, 96, 128, 192, 512])
def test_the_server_starts_with_every_limit_the_app_offers(mac, monkeypatch):
    """The menu states a speed for each amount. A 128 GB Mac refused 27, 36 and 48 GB when it came to loading."""

    from types import SimpleNamespace

    from mtplx.server import openai as server

    monkeypatch.setattr(server, "_detect_total_ram_bytes_for_metal_caps", lambda: (mac * GIB, "test"))
    same = lambda size: size
    calls = dict(device_info=dict, set_memory_limit=same, set_wired_limit=same, set_cache_limit=same)
    metal = SimpleNamespace(metal=SimpleNamespace(**calls), **calls)
    for row in NANO:
        tier = row.id.removeprefix("mistral5-nano-").removesuffix("-fp16")
        for gib, percent in row.streamed_speed:
            if gib > mac:
                continue
            monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", f"{gib * 3 // 4}G")
            placement = expert_placement(CONFIG, PACKS[tier], total_ram_bytes=mac * GIB)
            assert placement.speed_percent == percent, (row.id, gib)
            caps = server._apply_metal_memory_caps(
                mx_module=metal, total_ram_bytes=mac * GIB, minimum_resident_bytes=server._streamed_floor_bytes(placement)
            )
            assert caps.get("reason") not in {"insufficient_ram", "configured_cap_below_model_minimum"}, (row.id, gib, caps)


def test_a_mac_that_holds_the_pack_is_left_alone():
    placement = expert_placement(CONFIG, PACKS["bare-speed"], total_ram_bytes=96 * GIB)
    assert placement.mode == "memory" and placement.streamed_bytes == 0
    assert expert_placement({"model_type": "qwen4_moe"}, PACKS["bare-speed"], total_ram_bytes=16 * GIB) is None


def test_streaming_leaves_room_for_a_long_chat():
    placement = expert_placement(CONFIG, PACKS["bare-speed"], total_ram_bytes=64 * GIB)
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
@pytest.mark.parametrize("slots", [12, 24, 60])
def test_every_pick_of_a_prompt_meets_its_own_expert(tmp_path, monkeypatch, slots):
    """Reads, reused places and the order of the output, with the multiplies replaced by a look at the expert."""

    monkeypatch.setattr(expert_stream, "GROUP", 5)
    monkeypatch.setattr(expert_stream, "STAGE", 2)
    monkeypatch.setattr(expert_stream, "_PICKS_AT_ONCE", 300)
    shards = _pack(tmp_path)
    stream = expert_stream.ExpertStream(expert_stream.read_table(shards), [slots, 40], uncached=False)
    layer, mark, rng = stream.layer(3), np.array(_resident(shards, 3, 64)[0])[:, 0, 0], np.random.default_rng(slots)

    def look(z, picks, top_k, offsets, arrays, settings):
        rows = picks // top_k
        assert offsets[-1] == len(rows) and len(offsets) == arrays[0].shape[0] + 1
        places = mx.array(np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)))
        slow = (mx.random.uniform(shape=(300, 300)) @ mx.random.uniform(shape=(300, 300))).sum() * 0
        return mx.stack([arrays[0][places, 0, 0] + slow.astype(mx.uint32), z[mx.array(rows), 0].astype(mx.uint32)], axis=1)

    monkeypatch.setattr(layer, "_group", look)
    with mx.stream(mx.cpu):
        for rows in (33, 400, 700, 40, 1500, 64):
            ids = np.argsort(-(rng.gumbel(size=(rows, 64)) + 3 * rng.normal(size=64)), axis=1)[:, :4]
            order = np.argsort(ids.reshape(-1), kind="stable").astype(np.uint32)
            z = mx.broadcast_to(mx.arange(rows)[:, None], (rows, 8)).astype(mx.float32)
            halves = [(z[: rows // 2],), (z[rows // 2 :], z * 1)] if rows > 100 else [(z,)]
            got = np.array(layer._in_rows(halves, mx.array(ids.astype(np.int32)), mx.array(order), {}))
            np.testing.assert_array_equal(got[..., 0], mark[ids])
            np.testing.assert_array_equal(got[..., 1], np.arange(rows)[:, None].repeat(4, 1))
            # What stays in memory is what the text used most.
            held = np.array(stream.bank.resident(0)) >= 0
            counts = np.bincount(ids.reshape(-1), minlength=64)
            assert held.sum() == min(slots, held.sum() + (~held & (counts > 0)).sum())
            if rows >= 700:
                assert counts[held].min() + 0.1 * rows >= counts[~held].max()
    assert stream.bank.error() == ""


@needs_engine
@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("size", [{}, KERNEL_SIZE], ids=["pack order", "kernel layout"])
@pytest.mark.parametrize("rows", [1, 2, 3, 6, 9, 32, 33, 200, 225])
@pytest.mark.parametrize("tensor_units", sorted({False, nax_detect.nax_available()}))
def test_streamed_experts_give_the_resident_bits(tmp_path, monkeypatch, rows, size, dtype, tensor_units):
    """Decode turns, a short pass that overflows the slots, and wide passes in groups. Without tensor units the
    kernels that write answers read up to 224 rows, from memory and from the SSD alike."""

    monkeypatch.setattr(nax_detect, "nax_available", lambda: tensor_units)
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
    stream = expert_stream.ExpertStream(expert_stream.read_table(shards), [16, 21], uncached=False, row_picks=4)
    whole = [_resident(shards, layer, 64) for layer in (3, 6)]
    mx.random.seed(5)
    gates = [mx.random.normal((256, 64)) for _ in range(2)]
    norm = mx.ones((256,), dtype=dtype)
    mx.eval(gates, norm)
    layers = [stream.layer(3), stream.layer(6)]
    layers[0].next = layers[1]
    layers[0].guess_next = lambda x: moe.moe_router_topk(x.astype(mx.float32) @ gates[1], top_k=4)

    def round_(z, streamed):
        for index in range(2):
            route = moe.moe_router_topk(z.astype(mx.float32) @ gates[index], top_k=4)
            if streamed:
                layer = layers[index]
                ahead = layer.begin(route, z)
                front = mx.depends(z, ahead.asked) + 1
                routed = layer.finish(z, ahead, norm, eps=1e-5, clamp_scale=16.0, output_signs=None, after=(front,))
            else:
                front = z + 1
                routed = moe.moe_mxfp4_latent_forward(z, *whole[index], *route, norm)
            z = (routed + front) * 0.5
        return z

    site = ReplaySite("test.experts")
    site.pin_from(lambda: [*stream.arrays, stream.bank.mailbox, stream.nobody, *gates, norm])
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
    assert native >= 8, json.dumps(site.report(), default=str)
    stats = stream.bank.stats()
    assert stats["misses"] > 0 and stream.bank.error() == ""
    assert stats["ordered_early"] >= stats["ordered_early_right"] > 0  # the second layer's, named by its router early


def _whole_and_streamed(folder: Path, dtype, *, mtp_layers: int = 0) -> tuple:
    """A tiny Nano with all of its experts in memory, the same one streamed, and the stream."""

    from mlx.utils import tree_flatten, tree_unflatten

    from mtplx.models.nemochonk import Model, ModelArgs

    pattern = "M-M*EMEM*EM-"
    routed = [at for at, kind in enumerate(pattern) if kind == "E"]
    args = ModelArgs(
        vocab_size=192, hidden_size=64, intermediate_size=128, hybrid_layer_pattern=pattern,
        gdp_n_qk_heads=2, gdp_n_v_heads=4, gdp_qk_head_dim=16, gdp_v_head_dim=16, gdp_num_householder=3,
        num_attention_heads=4, num_key_value_heads=1, head_dim=32, dsa_index_n_heads=2, dsa_index_head_dim=32, dsa_topk=4,
        moe_num_experts=64, moe_num_experts_per_tok=4, moe_latent_dim=32, moe_expert_hidden_dim=64,
        moe_experts_format="mxfp4", mtp_num_layers=mtp_layers, mtp_depth=3, mtp_dsa_topk=4,
        mtp_dsa_index_n_heads=2, mtp_dsa_index_head_dim=32,
    )
    shards, models = _pack(folder, layers=routed), []
    for streamed in (False, True):
        mx.random.seed(7)
        model = Model(args)
        in_fp32 = ("_logit", "A_log", "dt_bias", "router_biases")
        model.update(tree_unflatten([
            (name, (value + mx.random.normal(value.shape) * 0.08).astype(mx.float32 if name.endswith(in_fp32) else dtype))
            for name, value in tree_flatten(model.parameters()) if mx.issubdtype(value.dtype, mx.floating)
        ]))
        if streamed:
            stream = expert_stream.ExpertStream(expert_stream.read_table(shards), [24, 28, 34], uncached=False, row_picks=4)
            model.attach_expert_stream(stream)
        else:
            for sublayer in routed:
                mlp = model.model.layers[args.sublayer_to_block[sublayer]].mlp
                mlp.w1.weight, mlp.w1.scales, mlp.w2.weight, mlp.w2.scales = _resident(shards, sublayer, 64)
        mx.eval(model.parameters())
        models.append(model)
    return *models, stream


@needs_engine
@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")
@pytest.mark.parametrize("dtype, temperature", [(mx.bfloat16, 1.0), (mx.float16, 0.0)])
def test_a_chat_through_the_real_loop_gives_the_whole_models_tokens(tmp_path, monkeypatch, dtype, temperature):
    """Long and short prompts, drafts, checks MLX compiles and checks the engine replays, one request after another.
    A rehearsal between them reads nothing and leaves every expert where it was."""

    from types import SimpleNamespace

    from mtplx import generation, rehearsal
    from mtplx.runtime import MTPContract, MTPLXRuntime
    from mtplx.sampling import SamplerConfig

    monkeypatch.setattr(expert_stream, "STEP", 48)
    whole, split, stream = _whole_and_streamed(tmp_path, dtype, mtp_layers=1)
    tokenizer = SimpleNamespace(eos_token_id=0, eos_token_ids={0}, encode=lambda t: [3, 9, 1, 5], decode=lambda ids, **kw: "")
    sampler, rng = SamplerConfig(temperature, 0.95, 20), np.random.default_rng(3)
    prompts = [rng.integers(1, 192, count).tolist() for count in (200, 5, 40, 120)]

    def answers(model, prompts=prompts):
        rt = MTPLXRuntime(model, tokenizer, tmp_path, True, MTPContract(), backend_id="nemochonk", config={})
        return [
            generation.generate_mtpk(
                rt, prompt, max_tokens=60, sampler=sampler, draft_sampler=sampler, speculative_depth=2, seed=seed,
                stop_token_ids=set(), verify_strategy="capture_commit", mtp_cache_policy="persistent",
                mtp_history_policy="committed", mtp_hidden_variant="post_norm",
            )
            for seed, prompt in enumerate(prompts)
        ]

    want, got = answers(whole), answers(split)
    assert [a.tokens for a in got] == [a.tokens for a in want]
    counts = ("turns", "picks", "misses", "ordered_early", "prefill_misses", "bytes_read")
    here = lambda: ([stream.bank.resident(layer) for layer in range(3)], [stream.bank.stats()[name] for name in counts])
    before = here()
    with rehearsal.rehearsing(0, seconds=2.0), monkeypatch.context() as patch:
        patch.delattr(rehearsal, "invented_tokens")  # beyond these 192 words it reads whatever lies behind their table
        answers(split, [rng.integers(1, 192, 280).tolist()])
    assert here() == before and min(before[1]) > 0
    again = answers(split)
    assert [a.tokens for a in again] == [a.tokens for a in want]
    declined = {key for a in (*got, *again) for key in a.stats.v3_runtime_receipt["decline_counters"]}
    assert not [key for key in declined if "exception" in key or "eager" in key], declined
    assert stream.bank.error() == ""
    assert sum(a.stats.verify_native_rounds for a in got) > 0, [a.stats.v3_runtime_receipt for a in got]


@needs_engine
@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_long_prompt_read_side_by_side_leaves_the_resident_models_bits(tmp_path, monkeypatch, dtype):
    """Steps that share one trip through the experts against the whole model reading them one by one."""

    from types import SimpleNamespace

    from mtplx import generation

    monkeypatch.setattr(expert_stream, "STEP", 48)
    whole, split, stream = _whole_and_streamed(tmp_path, dtype)
    one, other = whole.make_cache(), split.make_cache()
    tokens = mx.random.randint(0, 192, (1, 200))
    want = mx.concatenate([whole.model(tokens[:, step], cache=one) for step in expert_stream.ExpertStream.steps(200)], axis=1)
    got = split.model(tokens, cache=other)
    assert mx.array_equal(want.view(mx.uint16), got.view(mx.uint16))
    # Checkpoints inside a pass are what the whole model's steps record: within a step and at its end.
    more, left = mx.random.randint(0, 192, (1, 180)), {}
    hooks = generation._resolve_inforward_boundary_hooks(SimpleNamespace(model=split))
    with generation._inforward_capture_scope(hooks, (270, 296, 376), 200, 380) as rows:
        got = split.model(more, cache=other)
    captured = hooks[1](other)
    assert rows == (70, 96, 176) and sorted(captured) == list(rows)
    for step in stream.steps(180):
        inside = [row - step.start for row in rows if step.start < row < step.stop]
        with whole.boundary_capture_scope(inside):
            want = whole.model(more[:, step], cache=one)
        left |= {step.start + row: states for row, states in whole.take_boundary_captures(one).items()}
        if step.stop in rows:
            left[step.stop] = generation.snapshot_untrimmable_cache(one).states
    assert mx.array_equal(want.view(mx.uint16), got[:, -want.shape[1] :].view(mx.uint16))
    for row in rows:
        kept = generation._boundary_snapshot_from_capture(other, captured[row], 200 + row)
        for entry, mine, theirs, meta in zip(other, kept.states, left[row], kept.meta_states):
            assert (mine is None) == (theirs is None)
            assert mine is None or all(mx.array_equal(a, b) for a, b in zip(mine, theirs))
            assert mine is None or entry.can_restore_boundary(mine, meta, 200 + row)
    for _ in range(3):  # the conversation goes on from the same state
        more = mx.random.randint(0, 192, (1, 3))
        want, got = whole.model(more, cache=one), split.model(more, cache=other)
        assert mx.array_equal(want.view(mx.uint16), got.view(mx.uint16))
    assert stream.bank.error() == ""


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


def test_a_long_prompt_reads_each_expert_once_for_several_steps(monkeypatch):
    from types import SimpleNamespace

    from mtplx import generation

    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "4096")  # the family's own width on tensor units
    stream = expert_stream.ExpertStream.__new__(expert_stream.ExpertStream)
    streamed = SimpleNamespace(model=SimpleNamespace(expert_stream=stream))
    for tensor_units, slots, widths in ((True, 263, []), (False, 163, []), (True, 163, [8192, 4096])):
        stream.slots = [slots] * 28
        monkeypatch.setattr(nax_detect, "nax_available", lambda: tensor_units)
        assert generation.qwen4_wide_prefill_rungs(streamed, prompt_tokens=30_000) == widths
    assert generation.qwen4_wide_prefill_rungs(streamed, prompt_tokens=2048) == []
    assert generation.qwen4_wide_prefill_rungs(streamed, prompt_tokens=3000) == [4096]
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "1024")  # an operator's word
    assert generation.qwen4_wide_prefill_rungs(streamed, prompt_tokens=30_000) == []
    # A short rest joins the last pass although the width was granted to this request.
    with generation.prefill_chunk_size_override(8192):
        spans = generation._build_prefill_chunk_spans(8378, 8192)
        assert generation._whole_steps(spans, 8192) == [(0, 8192), (8192, 8378)]
        assert generation._whole_steps(spans, 8192, streamed=True) == [(0, 8378)]
    for rows in (1, 2048, 2560, 2561, 8192, 8193, 8705):
        steps = stream.steps(rows)
        assert [step.start for step in steps[1:]] == [step.stop for step in steps[:-1]]
        assert steps[0].start == 0 and steps[-1].stop == rows and max(s.stop - s.start for s in steps) <= 2560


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
    # Flash-Next is 106 GB to fetch, and the engine refuses it on a Mac this small too.
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", str(64 * GIB))
    if next(m for m in OFFICIAL_CATALOG if m.id == "flash-next-bare-speed").streamed_speed is None:
        with pytest.raises(ModelTooLargeError, match="96 GB of memory or more, so it was not downloaded"):
            _require_memory_to_run("Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed")
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", str(96 * GIB))
    _require_memory_to_run("Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed")


def test_the_terminal_says_what_this_mac_gets_before_the_download(monkeypatch, capsys):
    """A person who types the name of a pack that runs partly from the SSD read that only after 57 GB."""

    from types import SimpleNamespace

    from mtplx.commands import public
    from mtplx.model_catalog import catalog_model_with_id, fit_note

    nano, sentence = "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed", "Runs partly from the SSD on this Mac, at about 45% of full speed."
    asked = []

    def ask(ref, *_args, **_kwargs):
        asked.append(capsys.readouterr())
        raise OSError("no network in a test")

    monkeypatch.setattr(public, "inspect_model", ask)
    monkeypatch.setattr("mtplx.hf_loader.pull_model", ask)
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda *_a, **_k: (None, {"error": "not here"}))
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "36G")
    public._quickstart_resolve_model(nano, cache_dir=None, download=True)
    public.cmd_pull_public(SimpleNamespace(model=nano, cache_dir=None))
    assert [sentence in said.out + said.err for said in asked] == [True, True]
    # One sentence for every list: the app's words, for the same Macs.
    bare, flash = catalog_model_with_id("mistral5-nano-bare-speed"), catalog_model_with_id("flash-next-bare-speed")
    assert {gib: fit_note(bare, ram_gib=gib) for gib in (32, 36, 48, 64, 96)} == {
        32: "Needs a Mac with 36 GB of memory or more.",
        36: sentence,
        48: sentence.replace("45", "65"),
        64: sentence.replace("45", "75"),
        96: None,
    }
    assert fit_note(flash, ram_gib=64) == sentence.replace("45", "40")
    swift = (Path(__file__).parents[1] / "apps/MTPLXApp/Sources/MTPLXAppCore/Onboarding/ModelFeasibility.swift").read_text()
    for words in ("Runs partly from the SSD on this Mac, at about %lld%% of full speed.", "Needs a Mac with %lld GB of memory or more."):
        assert f'tr("{words}"' in swift


def test_a_refusal_is_one_line_in_the_terminal_not_a_traceback(monkeypatch, capsys):
    from mtplx import cli, config

    def refuse(_args):
        raise ModelTooLargeError("This model needs a Mac with 36 GB of memory or more.")

    monkeypatch.setattr(config, "apply_user_config", refuse)
    assert cli.main(["models"]) == 6
    assert capsys.readouterr().err.strip().endswith("error: This model needs a Mac with 36 GB of memory or more.")
