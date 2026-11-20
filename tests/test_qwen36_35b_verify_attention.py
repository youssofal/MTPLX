"""The 35B-A3B lane's long-context verify attention: the route the 27B packs ship.

From a dense KV capacity of 8,192 the verify window's attention reads each KV
head once for all of its rows (the tensor-unit head-dimension split and its
wider form, the scalar packed kernel where they decline) instead of one walk of
the whole history per query head and row. The server sets it for the 35B lane
on tensor-unit Macs, where it was measured (every body: the attention reads the
same keys and values whatever the expert bits); an operator's export wins, and
the keys pass the boot-time validator of model runtime overrides, without
which the lane's server would refuse to start.
"""

from __future__ import annotations

import argparse
import json

import pytest

from mtplx.profiles import apply_profile_env, normalize_runtime_env_overrides
from mtplx.server import openai as server

ROUTE = {
    "MTPLX_GQA_PACKED_SDPA": "1",
    "MTPLX_GQA_PACKED_SDPA_THRESHOLD": "8192",
    "MTPLX_NAX_FLASH_ROUTE": "1",
}


def _pack(tmp_path, model_type: str = "qwen3_5_moe", bits: int | None = 4) -> str:
    model = tmp_path / f"{model_type}-{bits}"
    model.mkdir()
    config: dict = {"model_type": model_type, "text_config": {"model_type": f"{model_type}_text"}}
    if bits is not None:
        config["quantization"] = {"bits": bits, "group_size": 64, "mode": "affine"}
    (model / "config.json").write_text(json.dumps(config))
    return str(model)


def _args(model: str, scheduler_mode: str = "serial") -> argparse.Namespace:
    return argparse.Namespace(
        model=model, verify_strategy="capture_commit", generation_mode="mtp", scheduler_mode=scheduler_mode
    )


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    for name in ("MTPLX_COMPILED_VERIFY", "MTPLX_BATCH_TARGET_ARRAYS", "MTPLX_LAZY_TARGET_DISTRIBUTIONS", *ROUTE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server, "_qwen4_tensor_unit_gpu", lambda: True)


@pytest.mark.parametrize("bits", [4, 6, 8, None])
def test_every_35b_body_verifies_on_the_long_context_route(tmp_path, bits):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path, bits=bits)), {})
    assert {key: overrides.get(key) for key in ROUTE} == ROUTE


def test_the_keys_pass_the_boot_time_validator(tmp_path, monkeypatch):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path)), {})
    assert normalize_runtime_env_overrides(overrides) == overrides
    # And the server's own applier writes them (it validates the same way).
    environ: dict[str, str] = {}
    apply_profile_env("sustained", environ=environ, runtime_env_overrides=overrides)
    assert {key: environ.get(key) for key in ROUTE} == ROUTE


def test_an_export_wins_including_off(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "0")
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path)), {})
    assert "MTPLX_GQA_PACKED_SDPA" not in overrides
    assert overrides["MTPLX_NAX_FLASH_ROUTE"] == "1"


def test_portable_packed_attention_prices_its_shapes_on_each_body(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_qwen4_tensor_unit_gpu", lambda: False)
    for bits in (4, 6):
        overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path, bits=bits)), {})
        assert overrides["MTPLX_GQA_PACKED_SDPA"] == "1"
        assert overrides["MTPLX_GQA_PACKED_SDPA_THRESHOLD"] == "2048"
        assert "MTPLX_NAX_FLASH_ROUTE" not in overrides
        assert overrides["MTPLX_COMPILED_VERIFY"] == "1"


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("rows", [4, 5])
def test_portable_verify_matches_the_stock_reduction_at_the_16k_boundary(dtype_name, rows):
    import mlx.core as mx
    from mtplx.kernels.sdpa_gqa_packed import verify_kernel

    # Four rows use the stock vector reduction. Five exceed 32 SIMD groups
    # and use the score/probability rounding of its matrix implementation.
    cap, used, dtype = 16_640, 16_401, getattr(mx, dtype_name)
    qkey, kkey, vkey = mx.random.split(mx.random.key(37), 3)
    q = mx.random.normal((1, rows, 16, 256), key=qkey, dtype=dtype).transpose(0, 2, 1, 3)
    k = mx.random.normal((1, 2, cap, 256), key=kkey, dtype=dtype)
    v = mx.random.normal((1, 2, cap, 256), key=vkey, dtype=dtype)
    mask = mx.arange(cap) <= used - rows + mx.arange(rows)[:, None]
    stock = mx.fast.scaled_dot_product_attention(q, k, v, scale=1/16, mask=mask)
    packed = verify_kernel(rows, False, portable=True)
    def serve(q, k, v, off, mask):
        return packed(queries=q, keys=k, values=v, offset=off, scale=1/16, mask=mask)
    def reference(q, k, v, off, mask):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=1/16, mask=mask)
    args = q, k, v, mx.array(used), mask
    assert mx.array_equal(stock, serve(*args)).item()
    assert mx.array_equal(mx.compile(reference)(*args), mx.compile(serve)(*args)).item()


def test_the_batch_service_keeps_its_own_contract(tmp_path):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path), scheduler_mode="mtp_batch"), {})
    assert not set(ROUTE) & set(overrides)


def test_direct_loader_binds_attention_to_its_model_without_exporting_a_switch(monkeypatch):
    from mtplx.attention_split import configure_split_full_attention, _full_attention_layers
    from mtplx.kernel_selfcheck import selfcheck_enabled
    from tests.a3b_tiny_synth import tiny_model

    for key in (*ROUTE, "MTPLX_KERNEL_SELFCHECK"):
        monkeypatch.delenv(key, raising=False)
    routed, ordinary = tiny_model(), tiny_model()
    configure_split_full_attention(routed, packed_verify=True, count_verify=True)
    configure_split_full_attention(ordinary)
    assert next(_full_attention_layers(routed))._mtplx_default_nax_flash
    assert next(_full_attention_layers(routed))._mtplx_gqa_packed_sdpa_enabled
    assert not next(_full_attention_layers(ordinary))._mtplx_gqa_packed_sdpa_enabled
    assert selfcheck_enabled(packed_verify=True)
    configure_split_full_attention(routed, packed_verify=True, portable_thresholds={4: 2048}, count_verify=True)
    assert not next(_full_attention_layers(routed))._mtplx_default_nax_flash


def test_other_families_are_left_to_their_profiles(tmp_path):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path, model_type="qwen3_5")), {})
    assert not set(ROUTE) & set(overrides)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("wide", [False, True])
def test_prewarm_reads_the_35b_group_and_dtype_without_a_proposal_head(monkeypatch, dtype_name, wide):
    import mlx.core as mx
    from mtplx.kernels import copy_round_warmup as warmup, sdpa_gqa_packed

    dtype = getattr(mx, dtype_name)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_WIDE", "1" if wide else "0")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")
    monkeypatch.setattr(warmup, "_SERVED", warmup.ServedShapes(dtype, frozenset(), (16, 2, 256)))
    widths = []
    grouped = []
    def capture(**window):
        q, k = window["queries"], window["keys"]
        assert q.dtype == k.dtype == dtype
        assert q.shape[1] == 16 and k.shape == (1, 2, 8192, 256)
        widths.append(q.shape[2])
        return q
    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail", capture)
    def capture_group(**window):
        grouped.append(window["queries"].shape[2])
        return capture(**window)

    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail_grouped", capture_group)
    assert server._prewarm_gqa_packed_pipelines()
    assert widths == list(range(2, 17 if wide else 9))
    assert grouped == (list(range(7, 17)) if wide else [])


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_loaded_verify_group_matches_stock_precision_at_each_production_grid(dtype_name):
    import mlx.core as mx
    from mtplx.kernels import sdpa_gqa_packed as packed
    from mtplx.kernels.first_use import ProofCache

    proofs = ProofCache(None, None)
    rows, why = packed.prove_attention(proofs, "gqa_packed_sdpa", packed.sdpa_gqa_packed_tail,
                                       (16, 2, 256), getattr(mx, dtype_name), 4, 65536)
    assert why is None, why
    assert [row["capacity"] for row in rows] == [8192, 16384, 65536]
    assert all(row["packed_max_abs"] <= 2 * row["stock_max_abs"] + row["ulp"] for row in rows)
    print("ATTENTION_BOUND", dtype_name, rows)


def test_price_stops_at_independent_width_floors_and_two_growing_losses(monkeypatch):
    from types import SimpleNamespace
    import mlx.core as mx
    from mtplx.kernels import sdpa_gqa_packed as packed
    from mtplx.kernels.first_use import ProofCache

    seen = []
    def race(kernel, heads, dtype, rows, capacity):
        seen.append((rows, capacity))
        if rows == 2:
            return 100, 106 if capacity == 2048 else 120
        if rows == 4:
            raise RuntimeError("no timestamp")
        return 100, 93 if capacity == 4096 else 97

    monkeypatch.setattr(packed, "prove_attention", lambda *args: (True, None))
    def exact_at_capacity(proofs, lane, kernel, heads, dtype, rows, capacity):
        if (rows, capacity) == (5, 2048):
            return None, "portable verify differs from stock at 5 rows and capacity 2048"
        return True, None

    monkeypatch.setattr(packed, "_prove_capacity", exact_at_capacity)
    monkeypatch.setattr(packed, "verify_widths", lambda wide: (2, 3, 4, 5))
    monkeypatch.setattr(packed, "_price_capacity", race)
    layout = SimpleNamespace(heads=16, kv_heads=2, head_dim=256)
    floors = packed.portable_thresholds(layout, ProofCache(None, None), 2048, 16384, dtype=mx.float16)
    assert floors == {3: 4096, 5: 4096}
    assert seen == [(2, 2048), (2, 4096), (3, 2048), (3, 4096), (4, 2048), (5, 4096)]


def test_prewarm_compiles_only_admitted_widths_at_their_own_floors(monkeypatch):
    import mlx.core as mx
    from mtplx.kernels import copy_round_warmup, sdpa_gqa_packed as packed

    floors = {2: 2048, 4: 4096}
    shapes = copy_round_warmup.ServedShapes(mx.float16, frozenset(), (16, 2, 256), floors)
    monkeypatch.setattr(copy_round_warmup, "_SERVED", shapes)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "misspelled")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")
    seen = []
    def fake(**kw):
        seen.append((kw["queries"].shape[2], kw["keys"].shape[2]))
        return kw["queries"]
    monkeypatch.setattr(packed, "sdpa_gqa_packed_tail", fake)
    assert server._prewarm_gqa_packed_pipelines()
    assert seen == [(2, 2048), (4, 4096)]
    assert packed.threshold_from_env() == 8192


def test_declined_price_reaches_the_attention_hook_and_both_route_counters(monkeypatch):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from mtplx import attention_split
    from mtplx.kernels import launch_cuts
    from tests.a3b_tiny_synth import tiny_model

    model = tiny_model()
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "2048")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")
    monkeypatch.setattr(launch_cuts, "_DECLINED", {})
    monkeypatch.setattr(attention_split, "gqa_packed_route_bail_counts", {})
    attention_split.configure_split_full_attention(model, portable_thresholds={}, count_verify=True)
    attn = next(attention_split._full_attention_layers(model))
    cache = KVCache()
    keys = mx.zeros((1, 1, 2048, 64), mx.bfloat16)
    cache.update_and_fetch(keys, keys)
    mx.eval(attn(mx.ones((1, 4, 128), mx.bfloat16), cache=cache, mask="causal"))
    assert launch_cuts.report()["packed_verify_attention"]["declined"]["width or capacity not admitted by its race"] == 1
    assert attention_split.gqa_packed_route_bail_counts["portable_shape_below_winning_capacity"] == 1


def test_pricing_never_spends_the_machine_shed_reserve(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mtplx import engine_session, memory_plan, system_memory
    from mtplx.kernels import sdpa_gqa_packed as packed

    layout = SimpleNamespace(attention_state_bytes_per_token=20480, kv_heads=2, head_dim=256)
    config = {"max_position_embeddings": 262144}
    monkeypatch.setattr(engine_session, "model_weights_bytes", lambda path: 24 << 30)
    monkeypatch.setattr(memory_plan, "plan_memory", lambda **kw: SimpleNamespace(
        available=True, model_fits=True, context_window_fit=32768))
    monkeypatch.setattr(system_memory, "reading_floors", lambda reading: (2 << 30, 1 << 30))
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: SimpleNamespace(available_bytes=3 << 30))
    assert packed.proof_context_budget(tmp_path, config, layout) == 32768
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: SimpleNamespace(available_bytes=2 << 30))
    assert packed.proof_context_budget(tmp_path, config, layout) == 0


def test_unreadable_memory_envelope_refuses_attention_for_only_this_install(tmp_path, monkeypatch):
    from mtplx.kernels import launch_cuts, sdpa_gqa_packed as packed

    def unavailable(*args):
        raise OSError("memory reading unavailable")

    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setattr(launch_cuts, "_DECLINED", {})
    monkeypatch.setattr(packed, "proof_context_budget", unavailable)
    assert packed.model_thresholds(None, tmp_path, {}, None, None) == ({}, None)
    reason, = launch_cuts.report()["packed_verify_attention"]["declined"]
    assert "memory reading unavailable" in reason
