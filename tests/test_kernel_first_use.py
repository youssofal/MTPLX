import json

from mtplx.kernels.first_use import ProofCache


def test_only_a_matching_gpu_pack_and_shape_reuses_a_proof(tmp_path):
    calls = []
    def prove():
        calls.append(1)
        return ["packed"], None

    for gpu, shape in (("a", 4), ("a", 4), ("b", 4), ("a", 3)):
        assert ProofCache(gpu, tmp_path).decide("projection", shape, prove) == (["packed"], None)
    assert len(calls) == 3
    for path in tmp_path.iterdir():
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
    for shape, candidate, decision in ((2, 96, "inconclusive"), (3, 95, "win"), (5, 102, "loss"), (6, 101, "inconclusive")):
        plan, why = cache.decide("tile", shape, lambda: (True, None), race=lambda _: (100, candidate))
        assert (plan is True) == (decision == "win")
        assert (why is None) == (decision == "win")
        receipt = cache.race_report("tile")[-1]
        assert receipt == {"shape": shape, "stock_gpu_ns": 100, "candidate_gpu_ns": candidate,
                           "decision": decision, "from_cache": False}
        next_load = ProofCache("a", tmp_path)
        if decision == "inconclusive":
            assert next_load.decide("tile", shape, lambda: (True, None), race=lambda _: (100, 90)) == (True, None)
        else:
            assert next_load.decide("tile", shape, lambda: (None, "again"), race=failed) == (plan, why)
            assert next_load.race_report("tile") == [{**receipt, "from_cache": True}]
    assert cache.decide("tile", 4, lambda: (True, None), race=lambda _: (100, 0))[0] is None
    assert cache.decide("tile", 4, lambda: (True, None), race=lambda _: (100, 80)) == (True, None)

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
