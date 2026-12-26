# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next with part of its experts on the SSD gives the whole model's bits."""

from __future__ import annotations

import dataclasses
import json
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map

from mtplx import expert_stream
from mtplx.attention_context import attention_phase
from mtplx.engine import runtime as engine_runtime
from mtplx.engine.site import load_early
from mtplx.expert_stream_qwen4 import RoutedStream
from mtplx.memory_plan import (
    GIB, dense_kv_bytes_per_token_from_config, expert_placement, plan_memory, qsa_aux_bytes_per_token_from_config,
)

load_early()  # a recording needs the hooks in place before the first kernel is built

gpu = pytest.mark.skipif(
    not (engine_runtime.available() and mx.metal.is_available()), reason="needs the GPU and the native engine"
)
EXPERTS, TOP_K, LAYERS = 256, 10, ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
HIDDEN, INNER = 256, 256  # at an inner width of 64 or 128 MLX has products of its own, and the round kernels stay off
SLOTS = [256, 176, 184, 200]  # the first layer has all of its experts and never asks; the others hold 17 rows' picks


def _config(tier_bits: int = 4, group: int = 64) -> dict:
    """The sizes of a published pack's config that say what fits where."""

    text = {
        "model_type": "qwen4_exp_text", "hidden_size": 2560, "moe_intermediate_size": 640, "num_experts": 512,
        "num_experts_per_tok": 10, "num_hidden_layers": 48, "num_key_value_heads": 2, "head_dim": 256,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12, "linear_num_value_heads": 48,
        "linear_num_key_heads": 16, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
        "indexer_compress_ratio": 4, "indexer_budget": 2048, "vocab_size": 248320,
    }
    return {"model_type": "qwen4_exp", "text_config": text,
            "quantization": {"bits": tier_bits, "group_size": group, "mode": "affine"}}


def _small_pack(folder: Path, dtype: mx.Dtype) -> Path:
    """A small Flash-Next as a pack on the disk, in Bare Speed's recipe: 4-bit experts, stacked, and 8-bit
    routers; one file for the experts and one for the rest."""

    from mtplx.models.qwen4_exp import Model, ModelArgs, TextArgs

    args = TextArgs(
        hidden_size=HIDDEN, num_hidden_layers=len(LAYERS), layer_types=LAYERS, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, vocab_size=192, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_conv_kernel_dim=4, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
        moe_intermediate_size=INNER, shared_expert_intermediate_size=INNER, hc_count=4, hc_lowrank=16, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=64, indexer_compress_ratio=4, ple_layer_ids=[],
        ngram_vocab_size_base=128, heads_per_ngram=2, partial_rotary_factor=0.25, rope_theta=10_000.0, eos_token_id=0,
    )
    mx.random.seed(7)
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=dataclasses.asdict(args)))
    model.update(tree_map(
        lambda p: (p + 0.05 * mx.random.normal(p.shape)).astype(dtype) if mx.issubdtype(p.dtype, mx.floating) else p,
        model.parameters(),
    ))
    router = {"group_size": 64, "bits": 8, "mode": "affine"}

    def packed(path, module):
        if path.endswith(".mlp.gate"):
            return router
        return hasattr(module, "to_quantized") and (".mlp." in path or path.endswith("lm_head"))

    nn.quantize(model, group_size=64, bits=4, class_predicate=packed)
    weights = dict(tree_flatten(model.parameters()))
    experts = {name: value for name, value in weights.items() if ".switch_mlp." in name}
    assert len(experts) == 9 * len(LAYERS)
    mx.save_safetensors(str(folder / "model-00001-of-00002.safetensors"), experts)
    mx.save_safetensors(str(folder / "model-00002-of-00002.safetensors"), {k: v for k, v in weights.items() if k not in experts})
    config = {"model_type": "qwen4_exp", "text_config": dataclasses.asdict(args),
              "quantization": {"bits": 4, "group_size": 64, "mode": "affine", **{
                  f"language_model.model.layers.{layer}.mlp.gate": router for layer in range(len(LAYERS))}}}
    (folder / "config.json").write_text(json.dumps(config))
    np.save(folder / "use.npy", np.random.default_rng(1).random((len(LAYERS), EXPERTS)).astype(np.float16))
    return folder


def _load(folder: Path, slots: list[int] | None):
    """As ``runtime._load_model_and_tokenizer`` does it, with the slots a Mac would get."""

    from mlx_lm.utils import load_model

    from mtplx.models.qwen4_exp import Model, ModelArgs

    stream = None
    if slots:
        table = expert_stream.read_table(sorted(folder.glob("*.safetensors")))
        stream = RoutedStream(table, slots, uncached=False, row_picks=TOP_K)
    model, _config = load_model(folder, get_model_classes=lambda config: (partial(Model, expert_stream=stream), ModelArgs))
    if stream:
        stream.fill()
    return model, stream


@pytest.fixture(scope="module", params=[mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def pair(request, tmp_path_factory):
    """The whole model, the streamed one and its stream."""

    patch = pytest.MonkeyPatch()
    patch.setenv("MTPLX_FUSED_GATE_UP", "1")
    folder = _small_pack(tmp_path_factory.mktemp("pack"), request.param)
    patch.setattr(expert_stream, "_USE_FILE_STACKED", folder / "use.npy")
    patch.setattr(expert_stream, "GROUP", 8)  # so that a layer's reads take turns on the stage, as 512 experts do
    patch.setattr(expert_stream, "_NEARLY_ALL_ROWS", 256)
    yield (_load(folder, None)[0], *_load(folder, SLOTS))
    patch.undo()


def _same(want: mx.array, got: mx.array) -> bool:
    return want.shape == got.shape and mx.array_equal(want.view(mx.uint16), got.view(mx.uint16)).item()


@gpu
def test_a_slot_holds_the_packs_expert(pair):
    whole, split, stream = pair
    for layer, slots in enumerate(SLOTS):
        wanted = np.arange(EXPERTS) if slots == EXPERTS else np.random.default_rng(layer).permutation(EXPERTS)[: slots - 2]
        held = stream.bank.load(layer, wanted.tolist(), [1.0] * len(wanted), [])
        assert slots < EXPERTS or held == wanted.tolist()
        mine, theirs = (m.language_model.model.layers[layer].mlp.switch_mlp for m in (split, whole))
        for name in ("gu_weight", "gu_scales", "gu_biases"):
            assert mx.array_equal(getattr(mine, name)[mx.array(held)], getattr(theirs, name)[mx.array(wanted)]), name
        for name in ("weight", "scales", "biases"):
            assert mx.array_equal(mine.down_proj[name][mx.array(held)], theirs.down_proj[name][mx.array(wanted)]), name
    assert stream.bank.error() == ""


def _compare(pair, phase: str) -> None:
    """Prompts in groups of experts, short passes through the native service, one after another in one chat."""

    whole, split, stream = pair
    one, other = whole.make_cache(), split.make_cache()
    rng = np.random.default_rng(3)
    for rows in (300, 1, 4, 40, 8, 90, 2, 33, 700, 1, 256, 4):
        tokens = mx.array(rng.integers(1, 192, (1, rows)))
        with attention_phase(phase):
            want, got = whole(tokens, cache=one), split(tokens, cache=other)
            mx.eval(want, got)
        assert _same(want, got), rows
    stats = stream.bank.stats()
    assert stats["misses"] > 0 and stats["prefill_misses"] > 0 and stream.bank.error() == ""


@gpu
@pytest.mark.parametrize("phase", ["prefill", "decode_verify", "ar_decode"])
def test_every_width_has_the_whole_models_bits(pair, phase):
    _compare(pair, phase)


@gpu
def test_the_round_kernels_serve_from_slots(pair):
    """The kernels of the compiled rounds, proved at load as the real pack's are, on every width a round has."""

    from mtplx.kernels import moe_grouped_verify

    whole, split, stream = pair
    stream.rehearse(True)
    resident, streamed = (
        moe_grouped_verify.install(model.language_model.model.layers, rows=(1, 2, 3, 4, 8, 16, 17)) for model in (whole, split)
    )
    stream.rehearse(False)
    # An M3 or M4 refuses 17 rows, of the whole model too.
    assert streamed["bound"] == len(LAYERS) and streamed["bound_rows"] == resident["bound_rows"], (resident, streamed)
    assert {1, 2, 3, 4, 8, 16} <= {*streamed["bound_rows"]}, streamed
    before = stream.bank.stats()
    _compare(pair, "decode_verify")
    after = stream.bank.stats()
    assert all(after[name] > before[name] for name in ("turns", "misses", "ordered_early"))


@gpu
def test_the_products_own_load_takes_a_streamed_pack(pair, monkeypatch):
    """``runtime.load`` with the switches the app sets for Bare Speed: nothing it installs may want all experts."""

    from mtplx import runtime
    from mtplx.engine.tools.synth_flash_next import _Tokenizer

    whole, _split, stream = pair
    for name in ("M4_STAGE3", "M4_ROUTED_DOWN_REDUCE", "M4_ROUTED_DOWN_RESIDUAL_TAIL", "M4_ROUTED_GLU", "ROUTE_KERNEL"):
        monkeypatch.setenv(f"MTPLX_QWEN4_{name}", "1")
    monkeypatch.setattr(expert_stream, "slots_for_this_mac", lambda config, shards: 204)
    monkeypatch.setattr(RoutedStream, "share", staticmethod(lambda average, use_file: SLOTS))
    monkeypatch.setattr(runtime, "_tokenizer_beside_the_weights", lambda path, config: _Tokenizer)
    rt = runtime.load(Path(stream.table.files[0]).parent, mtp=False)
    loaded = rt.model.expert_stream
    assert loaded.slots == SLOTS and not loaded.rehearsing
    report = rt.qwen4_moe_coalesced_report
    assert report["bound"] == len(LAYERS) and {*range(1, 9)} <= {*report["bound_rows"]}, report
    one, other = whole.make_cache(), rt.model.make_cache()
    for rows, phase in ((300, "prefill"), (4, "decode_verify"), (1, "ar_decode"), (3, "decode_verify")):
        tokens = mx.array(np.random.default_rng(rows).integers(1, 192, (1, rows)))
        with attention_phase(phase):
            assert _same(whole(tokens, cache=one), rt.model(tokens, cache=other)), rows
    assert loaded.bank.stats()["misses"] > 0 and loaded.bank.error() == ""


@gpu
@pytest.mark.parametrize("greedy", [False, True], ids=["sampled", "greedy"])
def test_a_chat_through_the_real_loop_gives_the_whole_models_tokens(pair, monkeypatch, greedy):
    """Long and short prompts, drafts, checks MLX runs and checks the engine replays, one request after another.
    A rehearsal between them reads nothing and leaves every expert where it was."""

    from mtplx import rehearsal
    from mtplx.models.qwen4_exp import Qwen4ExpMTP
    from mtplx.qwen4_fixed_verify import install_qwen4_fixed_verify_route
    from mtplx.runtime import _install_qwen4_moe_grouped_verify
    from tests.engine import e2e_tiny

    whole, split, stream = pair
    smoke, rng = e2e_tiny.smoke_module(), np.random.default_rng(3)
    prompts = [rng.integers(1, 192, rows).tolist() for rows in (300, 5, 40, 120)]
    sampler = e2e_tiny.GREEDY if greedy else e2e_tiny.NATIVE
    dtype = split.language_model.model.layers[0].mlp.gate.scales.dtype
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_VERIFY", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "1")

    def answers(model, prompts=prompts):
        rt = runtimes.get(id(model))
        if rt is None:
            mx.random.seed(11)
            head = Qwen4ExpMTP(model.language_model.args)
            head.update(tree_map(lambda p: p.astype(dtype) if mx.issubdtype(p.dtype, mx.floating) else p, head.parameters()))
            model.language_model.mtp = head
            mx.eval(head.parameters())
            rt = runtimes[id(model)] = smoke._tiny_runtime(model)
            stream.rehearse(True)  # as a load does
            install_qwen4_fixed_verify_route(rt)
            _install_qwen4_moe_grouped_verify(rt)
            stream.rehearse(False)
        return [
            e2e_tiny.generate((smoke, model, None, None), rt, monkeypatch, ids=ids, sampler=sampler, max_tokens=60, seed=seed)
            for seed, ids in enumerate(prompts)
        ]

    runtimes: dict = {}
    want, got = answers(whole), answers(split)
    assert [a.tokens for a in got] == [a.tokens for a in want]
    counts = ("turns", "picks", "misses", "prefill_misses", "bytes_read")
    here = lambda: ([stream.bank.resident(layer) for layer in range(len(LAYERS))], [stream.bank.stats()[name] for name in counts])
    before = here()
    with rehearsal.rehearsing(0, seconds=2.0):
        answers(split, [rng.integers(1, 192, 280).tolist()])
    assert here() == before and min(before[1]) > 0
    assert [a.tokens for a in answers(split)] == [a.tokens for a in want]
    assert stream.bank.error() == ""
    assert sum(e2e_tiny.native_report(a).get("native", 0) for a in got) > 0, [e2e_tiny.bank_report(a) for a in got]


def test_slots_go_where_they_save_waiting(tmp_path):
    rank = np.arange(512)
    use = np.stack([np.where(rank < 90, 0.4, 0.0), 0.5 * 0.99**rank, 0.5 * 0.97**rank, 0.4 * 0.99**rank])
    np.save(tmp_path / "use.npy", np.random.default_rng(0).permuted(use, axis=1).astype(np.float16))
    for average in (96, 200, 330, 470):
        slots = RoutedStream.share(average, tmp_path / "use.npy")
        assert sum(slots) <= 4 * average and max(slots) <= 512
        assert min(slots) >= min(average, 10 * (1 + RoutedStream.copied_words))  # a copied passage fits in every layer
        assert slots[0] == min(average, 176) or average > 400  # ninety experts serve all of its text
        assert (512 in slots) == (average >= 330), slots  # a complete layer never asks


@pytest.mark.parametrize("bits, group, pack_gb, on_64", [(4, 64, 74.3, "stream"), (4, 32, 83.1, "refuse")])
def test_what_each_mac_gets(monkeypatch, bits, group, pack_gb, on_64):
    """Only a Mac that cannot hold the pack reads from the SSD: 96 GB have always run it whole."""

    for name in ("MTPLX_MEMORY_BUDGET", "MTPLX_MEMORY_LIMIT_BYTES"):
        monkeypatch.delenv(name, raising=False)
    config, pack = _config(bits, group), int(pack_gb * 1e9)
    placed = {gib: expert_placement(config, pack, total_ram_bytes=gib * GIB) for gib in (32, 48, 64, 96, 128)}
    assert {gib: p.mode for gib, p in placed.items()} == {
        32: "refuse", 48: "refuse", 64: on_64, 96: "memory", 128: "memory"}
    assert placed[48].smallest_mac_gib == (64 if on_64 == "stream" else 96)
    assert placed[96].resident_bytes == pack


def test_a_table_in_parts_does_not_count_as_weights(tmp_path, monkeypatch):
    """In one file or in several, the n-gram table is read from the SSD and never decides whether a model fits."""

    from mtplx import runtime

    for name in ("model-00001-of-00001", "ngram-table", "ngram-table-shard-00001-of-00002", "ngram-table-layer-03"):
        (tmp_path / f"{name}.safetensors").touch()
    counted = []
    monkeypatch.setattr(expert_stream, "slots_for_this_mac", lambda config, shards: counted.extend(shards))
    assert runtime._expert_stream_for(tmp_path, _config()) is None
    assert [shard.name for shard in counted] == ["model-00001-of-00001.safetensors"]


@pytest.mark.parametrize("gib", [32, 48, 64, 96, 128, 256])
def test_the_catalog_says_what_the_engine_does(monkeypatch, gib):
    from mtplx.model_catalog import catalog_model_with_id, evaluate_feasibility, recommended_catalog_ids

    for name in ("MTPLX_MEMORY_BUDGET", "MTPLX_MEMORY_LIMIT_BYTES"):
        monkeypatch.delenv(name, raising=False)
    placement = expert_placement(_config(), int(74.3e9), total_ram_bytes=gib * GIB)
    verdict = evaluate_feasibility(catalog_model_with_id("flash-next-bare-speed"), chip_tier="modern", ram_gib=gib)
    said = {"insufficient_memory": "refuse", "streams_from_ssd": "stream"}.get(verdict.verdict, "memory")
    assert said == placement.mode, verdict
    if said == "stream":
        assert verdict.speed_percent == placement.speed_percent
    offered = {tier: "flash-next-bare-speed" in recommended_catalog_ids(memory_gib=gib, chip_tier=tier) for tier in ("modern", "legacy")}
    assert offered == {"modern": said != "refuse", "legacy": False}  # no FP16 build for M1 and M2


@pytest.mark.parametrize("mac", [64, 96, 128, 192, 512])
def test_the_server_starts_on_every_mac_and_with_every_limit_that_runs_the_pack(mac, monkeypatch):
    """Its own check before the load must not refuse what the placement allows."""

    from types import SimpleNamespace

    from mtplx.server import openai as server

    monkeypatch.delenv("MTPLX_MEMORY_BUDGET", raising=False)
    monkeypatch.setattr(server, "_detect_total_ram_bytes_for_metal_caps", lambda: (mac * GIB, "test"))
    same = lambda size: size
    calls = dict(device_info=dict, set_memory_limit=same, set_wired_limit=same, set_cache_limit=same)
    metal = SimpleNamespace(metal=SimpleNamespace(**calls), **calls)
    for limit, mode in ((None, "memory" if mac > 64 else "stream"), (48, "stream"), (72, "stream"), (80, "memory")):
        if limit and limit > mac * 3 // 4:
            continue
        monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", f"{limit}G" if limit else "")
        placement = expert_placement(_config(), int(74.3e9), total_ram_bytes=mac * GIB)
        assert placement.mode == mode, limit
        caps = server._apply_metal_memory_caps(
            mx_module=metal, total_ram_bytes=mac * GIB, minimum_resident_bytes=server._streamed_floor_bytes(placement)
        )
        assert caps.get("reason") not in {"insufficient_ram", "configured_cap_below_model_minimum"}, (limit, caps)


def test_a_limit_on_a_large_mac_streams_like_the_small_one(monkeypatch):
    config, pack = _config(), int(74.3e9)
    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)
    small = expert_placement(config, pack, total_ram_bytes=64 * GIB)
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(48 * GIB))
    limited = expert_placement(config, pack, total_ram_bytes=128 * GIB)
    assert (limited.mode, limited.slots) == ("stream", small.slots) and small.slots >= 230
    window = plan_memory(
        total_ram_bytes=64 * GIB, model_weights_bytes=small.resident_bytes, model_max_context=262144,
        kv_bytes_per_token=dense_kv_bytes_per_token_from_config(config),
        aux_bytes_per_token=qsa_aux_bytes_per_token_from_config(config), wired_limit_bytes=0,
    ).context_window_resolved
    assert window == 131072
