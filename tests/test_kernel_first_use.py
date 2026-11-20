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
    for shape, candidate, wins in ((2, 96, False), (3, 95, True)):
        plan, why = cache.decide("tile", shape, lambda: (True, None), race=lambda _: (100, candidate))
        assert (plan is True) == wins
        assert (why is None) == wins
        assert cache.decide("tile", shape, lambda: (None, "again"), race=failed) == (plan, why)
    assert cache.decide("tile", 4, lambda: (True, None), race=lambda _: (100, 0))[0] is None
    assert cache.decide("tile", 4, lambda: (True, None), race=lambda _: (100, 80)) == (True, None)
