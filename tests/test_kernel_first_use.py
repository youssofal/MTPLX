import csv
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from mtplx.kernels.first_use import Mismatch, ProofCache


def test_only_a_matching_gpu_pack_and_shape_reuses_a_proof(tmp_path):
    calls = []
    def prove():
        calls.append(1)
        return ["packed"], None

    for gpu, shape in (("a", 4), ("a", 4), ("b", 4), ("a", 3)):
        assert ProofCache(gpu, tmp_path).decide("projection", shape, prove) == (["packed"], None)
    assert len(calls) == 3
    for path in tmp_path.glob("*/projection-*.json"):
        data = json.loads(path.read_bytes())
        data["result"][0] = ["different arithmetic"]
        path.write_text(json.dumps(data))
    assert ProofCache("a", tmp_path).decide("projection", 4, prove) == (["packed"], None)
    assert len(calls) == 4


def test_a_speed_race_requires_a_measured_margin_and_a_bit_proof(tmp_path):
    cache = ProofCache("a", tmp_path)
    def failed(_):
        raise AssertionError("race reached a failed bit check")

    assert cache.decide("tile", 1, lambda: (None, "bits differ"), race=failed) == (None, "bits differ")
    for shape, candidate, decision in ((2, 96, "tie"), (3, 95, "win"), (5, 105, "loss"), (6, 104, "tie")):
        plan, why = cache.decide("tile", shape, lambda: (True, None), race=lambda _: (100, candidate))
        assert (plan is True) == (decision == "win")
        assert (why is None) == (decision == "win")
        receipt = cache.race_report("tile")[-1]
        assert receipt["decision"] == decision and receipt["confirmed"]
        assert receipt["stock_gpu_ns"] == 100 and receipt["candidate_gpu_ns"] == candidate
        assert receipt["measured_s"] >= 0 and not receipt["from_cache"]
        next_load = ProofCache("a", tmp_path)
        assert next_load.decide("tile", shape, lambda: pytest.fail("cached proof repeated"), race=failed) == (plan, why)
        assert next_load.race_report("tile") == [{**receipt, "from_cache": True}]
    assert cache.decide("tile", 4, lambda: (True, None), race=lambda _: (100, 0))[0] is None
    assert ProofCache("a", tmp_path).decide("tile", 4, lambda: (True, None), race=lambda _: (100, 80)) == (True, None)

def test_editing_metal_source_invalidates_a_cached_pass_in_the_same_package_version(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "config.json").write_text("{}")
    (pack / "weights.safetensors").touch()
    code = tmp_path / "code"
    code.mkdir()
    kernel = code / "verify.metal"
    kernel.write_text("original")
    digest = first_use._source_digest
    monkeypatch.setattr(first_use, "_source_digest", lambda *roots: digest(code))
    monkeypatch.setattr(first_use.Path, "home", lambda: tmp_path)
    calls = []
    def prove():
        calls.append(1)
        return True, None
    for contents in ("original", "original", "edited"):
        kernel.write_text(contents)
        assert ProofCache.for_pack(pack).decide("verify", [4], prove) == (True, None)
    assert len(calls) == 2


@pytest.mark.parametrize("directory", [True, False])
def test_transient_gpu_failures_retry_on_next_load_only(tmp_path, directory):
    root = tmp_path if directory else None
    calls = []
    def once():
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("[metal::malloc] resource limit")
        return True, None

    first = ProofCache("gpu", root)
    why = first.decide("projection", [4], once)[1]
    assert "metal::malloc" in why
    assert first.decide("projection", [4], once) == (None, why)
    assert not list(tmp_path.glob("*/projection-*.json"))
    assert ProofCache("gpu", root).decide("projection", [4], once) == (True, None)
    assert len(calls) == 2


def test_only_completed_comparisons_persist_a_decline(tmp_path):
    for shape, reason in enumerate(("a timer refused", Mismatch("stock bits differ"))):
        first = ProofCache("gpu", tmp_path)
        assert first.decide("input", shape, lambda: (None, reason)) == (None, reason)
        second = ProofCache("gpu", tmp_path)
        assert second.decide("input", shape, lambda: (True, None)) == (
            (None, reason) if isinstance(reason, Mismatch) else (True, None)
        )


def test_unreadable_build_metadata_keeps_live_checks_and_reports_the_reason(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "weights.safetensors").touch()
    def missing(*_):
        raise OSError("source disappeared")
    monkeypatch.setattr(first_use, "_source_digest", missing)
    proofs = ProofCache.for_pack(tmp_path)
    assert proofs.directory is None and "source disappeared" in proofs.identity_error
    assert proofs.decide("input", 4, lambda: (True, None)) == (True, None)
    assert proofs.decide("input", 4, lambda: pytest.fail("memory memo missed")) == (True, None)


def test_identity_tracks_content_versions_and_gpu_overrides(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "config.json").write_text("{}")
    blobs = tmp_path / "hub" / "blobs"
    blobs.mkdir(parents=True)
    blob = blobs / ("a" * 64)
    blob.write_bytes(b"shard")
    (pack / "model.safetensors").symlink_to(blob)
    monkeypatch.setattr(first_use, "_source_digest", lambda *roots: "build")
    monkeypatch.setattr(first_use, "version", lambda _: "first")
    prior = ProofCache.for_pack(pack).identity
    assert prior["files"][0] == ("model.safetensors", "a" * 64)
    os.utime(blob)
    assert ProofCache.for_pack(pack).identity == prior
    import mlx.core as mx
    with monkeypatch.context() as patch:
        patch.setattr(mx, "__version__", mx.__version__ + ".changed")
        assert ProofCache.for_pack(pack).identity != prior
    monkeypatch.setattr(first_use, "version", lambda _: "second")
    assert ProofCache.for_pack(pack).identity != prior
    monkeypatch.setattr(first_use, "version", lambda _: "first")
    monkeypatch.setenv("MLX_METAL_GPU_ARCH", "test-architecture")
    assert ProofCache.for_pack(pack).identity != prior
    monkeypatch.delenv("MLX_METAL_GPU_ARCH")
    monkeypatch.setenv("MTPLX_OLDER_GPU_KERNELS", "0")  # a race against kernels that are now off
    assert ProofCache.for_pack(pack).identity != prior
    monkeypatch.delenv("MTPLX_OLDER_GPU_KERNELS")
    with monkeypatch.context() as patch:
        patch.setenv("MTPLX_MOE_GROUPED_FUSED_MAX_M", "2")  # a kernel told to work in another way
        assert ProofCache.for_pack(pack).identity != prior
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "0" if prior["rehearsal"] else "1")
    assert ProofCache.for_pack(pack).identity != prior
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1" if prior["rehearsal"] else "0")
    sidecar = tmp_path / "linked-sidecar"
    sidecar.mkdir()
    (pack / "mtp").symlink_to(sidecar, target_is_directory=True)
    (sidecar / "weights.safetensors").write_bytes(b"new sidecar")
    assert ProofCache.for_pack(pack).identity != prior
    prior = ProofCache.for_pack(pack).identity
    (sidecar / "weights.safetensors").write_bytes(b"replaced sidecar")
    assert ProofCache.for_pack(pack).identity != prior
    prior = ProofCache.for_pack(pack).identity
    (pack / "config.json").write_text('{"updated":true}')
    assert ProofCache.for_pack(pack).identity != prior


def test_expired_owned_identities_are_pruned_while_unknown_files_survive(tmp_path):
    from mtplx.kernels.first_use import _digest

    old = ProofCache("old GPU", tmp_path)
    old.decide("input", [1], lambda: (True, None))
    record, = old.directory.glob("input-*.json")
    data = json.loads(record.read_bytes())
    assert (data["cut"], data["shape"]) == ("input", [1])
    os.utime(old.directory / "identity.json", (0, 0))
    legacy = tmp_path / ("f" * 64 + ".json")
    legacy.write_text("old format")
    os.utime(legacy, (0, 0))
    valid = [tmp_path / (digit * 64 + ".json") for digit in ("a", "b", "c")]
    for index, path in enumerate(valid):
        payload = {"result": [True, None]}
        if index:
            payload["race"] = None
        payload["checksum"] = _digest([path.stem, *payload.values()])
        path.write_text(json.dumps(payload))
        if index < 2:
            os.utime(path, (0, 0))
    ProofCache("current GPU", tmp_path).decide("input", 1, lambda: (True, None))
    assert not old.directory.exists()
    assert [p.exists() for p in valid] == [False, False, True]
    assert legacy.read_text() == "old format"


def test_measured_recurrent_row_ranges_admit_every_separated_win(tmp_path):
    from mtplx.kernels.first_use import GpuRace

    # Nine interleaved buffers per arm on a busy Mac. Its original health record
    # kept both GPU endpoints and the encode-plus-GPU minima for all 80 shapes.
    fixture = Path(__file__).parent / "fixtures/recurrent_rows_gpu_ranges.csv"
    decisions = Counter()
    cold = ProofCache("busy GPU", tmp_path)
    results = []
    with fixture.open() as data:
        for shape, row in enumerate(csv.DictReader(data)):
            stock = int(row["stock_gpu_ns"]), int(row["stock_gpu_max_ns"])
            candidate = int(row["candidate_gpu_ns"]), int(row["candidate_gpu_max_ns"])
            sample = GpuRace(stock, candidate, 1)
            result = cold.decide("recurrent_rows", shape, lambda: (True, None), race=lambda _: sample)
            results.append(result)
            decision = cold.timing_for("recurrent_rows", shape)["decision"]
            decisions[decision] += 1
            if decision == "win":
                assert result == (True, None)
                assert max(candidate) < min(stock)
                assert 100 * int(row["candidate_encode_gpu_ns"]) <= 95 * int(row["stock_encode_gpu_ns"])
    assert decisions == {"win": 52, "loss": 10, "inconclusive": 18}

    def unexpected(*_):
        pytest.fail("a warm load repeated a recorded decision")

    warm = ProofCache("busy GPU", tmp_path)
    for shape, result in enumerate(results):
        assert warm.decide("recurrent_rows", shape, unexpected, race=unexpected) == result
    assert (cold.checks, warm.hits, warm.checks) == (80, 80, 0)


def test_overlapping_prices_remain_cached_until_the_next_daily_retry(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    # The GPU arms separate, but including submission makes their ranges touch.
    overlap = first_use.GpuRace((100, 120), (50, 60), 20, (0, 0), (0, 40))
    now = 1000
    monkeypatch.setattr(first_use.time, "time", lambda: now)
    first = ProofCache("device", tmp_path)
    plan, why = first.decide("tile", 1, lambda: (True, None), race=lambda _: overlap)
    receipt, = first.race_report("tile")
    assert plan is None and "inconclusive" in why and not receipt["confirmed"]
    assert receipt["stock_encode_gpu_max_ns"] == 120 and receipt["candidate_encode_gpu_max_ns"] == 100
    assert receipt["retry_after"] == now + 86400
    now += 86399
    warm = ProofCache("device", tmp_path)
    assert warm.decide("tile", 1, lambda: pytest.fail("early retry"), race=lambda _: overlap) == (plan, why)
    assert warm.race_report("tile") == [{**receipt, "from_cache": True}]
    now += 1
    def interrupted(_):
        raise RuntimeError("timestamp unavailable")
    failed = ProofCache("device", tmp_path)
    assert "timestamp unavailable" in failed.decide("tile", 1, lambda: (True, None), race=interrupted)[1]
    assert failed.race_report("tile")[0]["retry_after"] == now + 86400
    warm = ProofCache("device", tmp_path)
    assert "timestamp unavailable" in warm.decide("tile", 1, lambda: pytest.fail("repeated failed refresh"), race=interrupted)[1]
    now += 86400
    retry = ProofCache("device", tmp_path)
    assert retry.decide("tile", 1, lambda: (True, None), race=lambda _: (100, 80)) == (True, None)
    now += 7 * 86400
    settled = ProofCache("device", tmp_path)
    assert settled.decide("tile", 1, lambda: pytest.fail("settled win retried"), race=lambda _: overlap) == (True, None)


def test_overlapping_races_stop_after_three_daily_visits_in_a_row(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    overlap = first_use.GpuRace((100, 120), (50, 60), 20, (0, 0), (0, 40))
    now = 1000
    monkeypatch.setattr(first_use.time, "time", lambda: now)
    raced = []

    def race(_):
        raced.append(now)
        return overlap

    def interrupted(_):
        raise RuntimeError("timestamp unavailable")

    for visit in (1, 2, 3):
        cache = ProofCache("device", tmp_path)
        plan, why = cache.decide("tile", 1, lambda: (True, None), race=race)
        receipt, = cache.race_report("tile")
        assert plan is None and receipt["overlaps"] == visit and receipt["decision"] == "inconclusive"
        now += 86400
        if visit == 1:
            # A refresh that fails without a measurement neither counts nor resets.
            failed = ProofCache("device", tmp_path)
            assert "timestamp unavailable" in failed.decide("tile", 1, lambda: (True, None), race=interrupted)[1]
            assert failed.race_report("tile")[0]["overlaps"] == 1
            now += 86400
    assert "retry_after" not in receipt
    assert "overlapped on 3 visits in a row, not retried on this install" in why
    for _ in range(3):
        cache = ProofCache("device", tmp_path)
        assert cache.decide("tile", 1, lambda: pytest.fail("a stopped race ran again"), race=race) == (plan, why)
        assert cache.race_report("tile") == [{**receipt, "from_cache": True}]
        now += 7 * 86400
    assert len(raced) == 3
    # A new install has a new identity and races again.
    assert ProofCache("next install", tmp_path).decide("tile", 1, lambda: (True, None), race=lambda _: (100, 80)) == (True, None)


def _types(value):
    if isinstance(value, dict):
        return "dict", [(type(k).__name__, k, _types(v)) for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return type(value).__name__, [_types(v) for v in value]
    return type(value).__name__


def test_a_cached_result_comes_back_exactly_as_it_was_served_when_proved(tmp_path):
    """A cut's consumer sees the same plan, in type and key order as well as value,
    whether its proof ran on this load or came from a saved result."""
    results = {
        "forms": (("tiled", "rows"), None),
        "plan": ({"rows": 64, "kernels": ("front", "tail"), "tail": True}, None),
        "widths": ({16: ["a", 1.5], 8: ("b", None)}, None),
        "mixed keys": ({"rows": 64, 8: "eight", 16: {"b": 1, "a": 2}}, None),
        "refuted": (None, Mismatch("products differ")),
    }
    for shape, result in results.items():
        cold = ProofCache("device", tmp_path).decide("cut", shape, lambda: result)
        warm = ProofCache("device", tmp_path).decide("cut", shape, lambda: pytest.fail("a saved result was proved again"))
        memory = ProofCache(None, None).decide("cut", shape, lambda: result)
        assert cold == warm == memory
        assert _types(cold) == _types(warm) == _types(memory)
    # A result JSON cannot hold serves this load only and is proved again on the next.
    calls = []

    def unsaved():
        calls.append(1)
        return {"rows": {64}}, None

    for _ in range(2):
        assert ProofCache("device", tmp_path).decide("cut", "unsaved", unsaved) == ({"rows": {64}}, None)
    assert len(calls) == 2


def test_native_race_repeats_private_arithmetic_in_one_command_buffer():
    import mlx.core as mx
    from mtplx.engine.runtime import available
    from mtplx.kernels.first_use import gpu_minima, _RACE_ROUNDS

    if not available():
        pytest.skip("native Metal timing module unavailable")
    x = mx.ones(4096)
    weight = mx.arange(4096, dtype=mx.float32)
    timing = gpu_minima(lambda v: v + weight, lambda v: v * weight, [x], pinned=[weight])
    assert len(timing.stock) == len(timing.candidate) == _RACE_ROUNDS
    assert timing.repeats > 1 and all(t > 0 for t in timing)
    assert float(mx.sum(x).item()) == 4096
    different = gpu_minima(lambda v: v * weight, lambda v: (v * weight, mx.sum(v)), [x], pinned=[weight])
    receipt = different.receipt()
    assert receipt["stock_launches"] < receipt["candidate_launches"]
    assert receipt["price_metric"] == "encode_plus_gpu" and len(different.stock_encode) == _RACE_ROUNDS


@pytest.mark.parametrize("settings", [None, {"num_experts": 0}, {"hc_count": 4}])
def test_incomplete_routed_model_geometry_counts_each_affected_cut(monkeypatch, settings):
    from mtplx.kernels import first_use, launch_cuts
    from tests.a3b_tiny_synth import TEXT_CONFIG

    monkeypatch.setattr(launch_cuts, "_DECLINED", {})
    text = {"hidden_size": 32} if settings is None else {**TEXT_CONFIG, **settings}
    assert first_use.moe_geometry({"model_type": "qwen3_5_moe", "text_config": text}) is None
    for cut in ("recurrent_projections", "draft_expert_block", "compact_draft_weights",
                "compact_draft_vocabulary", "sampled_draft_chain", "packed_verify_attention"):
        reason, = launch_cuts._DECLINED[cut]
        assert "geometry" in reason and launch_cuts._DECLINED[cut][reason] == 1


def test_routed_install_uses_config_geometry_on_an_unrecognized_pack_and_gpu(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import mlx.core as mx
    from mtplx import mtp_patch, runtime
    from mtplx.kernels import expert_block, recurrent_projections
    from mtplx.qwen4_draft_device_chain import claim, release
    from mtplx.sampling import SamplerConfig
    from tests.a3b_tiny_synth import tiny_model, tiny_model_with_draft_head

    path = tmp_path / "independent-pack-name"
    path.mkdir()
    tiny_model_with_draft_head(path, vocab_size=248_320)
    monkeypatch.setattr(runtime, "_load_base_model", lambda p, config: (
        tiny_model(vocab_size=248_320), SimpleNamespace(eos_token_id=0)))
    actual = mx.device_info
    monkeypatch.setattr(mx, "device_info", lambda *args: {**actual(*args), "device_name": "unrecognized GPU"})
    monkeypatch.delenv("MTPLX_QWEN4_LAUNCH_CUTS", raising=False)
    config = json.loads((path / "config.json").read_text())
    config["public_model_id"] = "unrecognized-serving-id"
    (path / "config.json").write_text(json.dumps(config))
    seen, stores = {}, []
    def projected(model, layout, store):
        seen["projections"] = layout.width
        stores.append(store)
        return {}
    def compacted(model, layout, store):
        seen["weights"] = layout.width
        stores.append(store)
        return ()
    def experts(model, *, include_draft, proofs):
        seen["experts"] = include_draft
        stores.append(proofs)
        return {"layers": 0, "declined": {}, "fenced": {}}
    monkeypatch.setattr(recurrent_projections, "install", projected)
    monkeypatch.setattr(mtp_patch, "compact_dense_draft_weights", compacted)
    monkeypatch.setattr(expert_block, "install", experts)
    loaded = runtime.load(path, mtp=True)
    assert loaded.routed_moe_lane and loaded.sampled_draft_chain_default
    assert loaded.draft_vocabulary == "builtin:qwen38-code-64k"
    text = getattr(loaded.model, "language_model", loaded.model)
    assert text._mtplx_draft_lm_head is text._mtplx_frspec_draft_head
    plan, why = claim(loaded, SamplerConfig(temperature=0.6, top_p=0.95, top_k=20))
    assert why is None and plan.rows == 65_536
    release(plan)
    assert seen == {"projections": 128, "weights": 128, "experts": True}
    assert loaded.kernel_proofs is not None and all(store is loaded.kernel_proofs for store in stores)


def test_dense_hybrid_keeps_held_routed_cuts_out_of_its_defaults(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mtplx.kernels import launch_cuts, verify_cut
    from mtplx.kernels.first_use import ProofCache

    launch_cuts.load_all()
    model = SimpleNamespace(model=SimpleNamespace(layers=[]))
    runtime = SimpleNamespace(model=model, dense_verify_default=True)
    called = []
    installers = {name: (lambda target, n=name: called.append(n)) for name in (
        "dense_recurrent_rows", "recurrent_projections", "residual_norm", "verify_head_offsets",
    )}
    monkeypatch.setattr(launch_cuts, "hybrid_installers", lambda: installers.copy())
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    for switch, expected in (("a", ["dense_recurrent_rows", "recurrent_projections"]),
                             ("a,+residual_norm", ["dense_recurrent_rows", "recurrent_projections", "residual_norm"])):
        called.clear()
        monkeypatch.setenv(launch_cuts.ENV, switch)
        verify_cut.install_hybrid(runtime, {"model_type": "qwen3_5"}, tmp_path, proofs=ProofCache(None, None))
        assert called == expected
    runtime.dense_verify_default = False
    called.clear()
    verify_cut.install_hybrid(runtime, {"model_type": "qwen3_5"}, tmp_path, proofs=ProofCache(None, None))
    assert called == []


def test_a_launch_sensitive_price_uses_each_buffers_encode_and_gpu_time(tmp_path):
    from mtplx.kernels.first_use import GpuRace

    times = GpuRace((100,) * 9, (103,) * 9, 8, (30,) * 9, (4,) * 9)
    cache = ProofCache("gpu", tmp_path)
    assert cache.decide("tiled", [4], lambda: (True, None), race=lambda _: times) == (True, None)
    receipt = cache.race_report("tiled")[0]
    assert (receipt["stock_gpu_ns"], receipt["candidate_gpu_ns"]) == (100, 103)
    assert (receipt["stock_encode_gpu_ns"], receipt["candidate_encode_gpu_ns"]) == (130, 107)
    assert receipt["price_metric"] == "encode_plus_gpu"
