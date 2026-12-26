import csv
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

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
    assert cache.decide("tile", 4, lambda: (True, None), race=lambda _: (100, 0))[0] is None  # no timestamps: left open
    later = ProofCache("a", tmp_path)
    assert later.decide("tile", 4, lambda: (True, None), race=lambda _: (100, 80))[0] is None and later.race_again() == 0
    assert ProofCache("a", tmp_path).decide("tile", 4, pytest.fail, race=pytest.fail) == (True, None)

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


def test_a_busy_macs_record_is_read_back_and_keeps_every_clear_win(tmp_path):
    from mtplx.kernels.first_use import GpuRace

    # The cheapest and the dearest of nine runs of each kernel, 80 shapes, on a busy Mac. Both ends count as a pair here.
    fixture = Path(__file__).parent / "fixtures/recurrent_rows_gpu_ranges.csv"
    decisions = Counter()
    cold = ProofCache("busy GPU", tmp_path)
    results = []
    with fixture.open() as data:
        for shape, row in enumerate(csv.DictReader(data)):
            stock = int(row["stock_gpu_ns"]), int(row["stock_gpu_max_ns"])
            candidate = int(row["candidate_gpu_ns"]), int(row["candidate_gpu_max_ns"])
            result = cold.decide("recurrent_rows", shape, lambda: (True, None), race=lambda _: GpuRace(stock, candidate, 1))
            results.append(result)
            decision = cold.timing_for("recurrent_rows", shape)["decision"]
            decisions[decision] += 1
            assert (result == (True, None)) == (decision == "win")
            if max(candidate) < min(stock):
                assert decision == "win"
            if max(stock) < min(candidate):
                assert decision in ("loss", "tie")
    assert decisions["win"] >= 52 and decisions["inconclusive"] <= 4  # 18 were left open when the ranges had to be apart

    def unexpected(*_):
        pytest.fail("a warm load repeated a recorded decision")

    warm = ProofCache("busy GPU", tmp_path)
    for shape, result in enumerate(results):
        assert warm.decide("recurrent_rows", shape, unexpected, race=unexpected) == result
    assert (cold.checks, warm.hits, warm.checks) == (80, 80, 0)


def _loaded_mac(price, seed):
    """Races on a Mac that builds something: whatever runs makes both runs of a pair 1 to 6 times dearer, and one run in ten
    meets something of its own. ``price``: what the new kernel costs, as a share of the old one."""
    from mtplx.kernels.first_use import GpuRace

    chance = random.Random(seed)

    def run(cost, load):
        return round(cost * load * chance.uniform(0.97, 1.03) * (chance.uniform(2, 5) if chance.random() < 0.1 else 1))

    def race(_plan):
        loads = [chance.choice((1, 1, 1.5, 2, 3, 6)) for _ in range(9)]
        return GpuRace(*zip(*((run(45_700, load), run(45_700 * price, load)) for load in loads)), 1)

    return race


def test_a_busy_mac_keeps_the_faster_kernel_and_no_slower_one(tmp_path):
    """Three starts of a 4B under load gave 10, 11 and 13 of 16 places to the older kernel, one of them 45.7 us a layer for 14.5."""
    served = {}
    for price in (0.32, 0.8, 0.9, 1.1, 1.5):
        cache = ProofCache(f"busy {price}", tmp_path)
        for place in range(100):
            cache.decide("rows", place, lambda: (True, None), race=_loaded_mac(price, place))
        served[price] = cache.places()["raced"] - cache.places()["older_kernel"]
    assert served[0.32] == 100 and served[0.8] >= 98 and served[0.9] >= 98
    assert served[1.1] == served[1.5] == 0


DISAGREE = (100, 100, 100, 100, 100, 100, 100, 100, 100), (50, 150, 60, 140, 70, 130, 80, 120, 90)


def _race(stock, candidate, seen=None):
    from mtplx.kernels.first_use import GpuRace

    def race(_plan):
        if seen is not None:
            seen.append(1)
        return GpuRace(tuple(stock), tuple(candidate), 1)
    return race


def test_an_open_race_keeps_the_kernel_that_was_faster_on_a_quiet_mac(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    quiet = {"faster": -0.4, "slower": 0.3}
    monkeypatch.setattr(first_use, "apart_when_quiet", lambda name, shape: quiet.get(shape))
    seen = []
    cache = ProofCache("device", tmp_path)
    assert cache.decide("tile", "faster", lambda: ("new", None), race=_race(*DISAGREE, seen)) == ("new", None)
    assert len(seen) == first_use._RACE_TRIES  # run longer first
    for shape in ("slower", "never measured"):
        plan, why = cache.decide("tile", shape, lambda: ("new", None), race=_race(*DISAGREE))
        assert plan is None and "raced again when it is quiet" in why
    assert cache.unsettled == 3  # the table was measured on another Mac: this one has its say in an idle minute
    assert cache.places() == {"raced": 3, "older_kernel": 2, "new_from_next_start": 0,
                              "because": {"not settled on a busy Mac, raced again when it is quiet": 2}}
    # The bits come first: no table lets a kernel serve that differs.
    assert cache.decide("tile", "faster too", lambda: (None, Mismatch("bits")), race=_race(*DISAGREE)) == (None, "bits")


@pytest.mark.parametrize("idle", [True, False])
def test_what_the_table_decided_is_settled_on_this_mac_too(idle, tmp_path, monkeypatch):
    """The table lets a kernel serve that costs 30% more here. It does until the next idle minute, inside an answer for a day."""
    from mtplx.kernels import first_use

    now, plans = [1000.0], []
    monkeypatch.setattr(first_use.time, "time", lambda: now[0])
    monkeypatch.setattr(first_use, "apart_when_quiet", lambda name, shape: -0.1)
    for race in (_race(*DISAGREE), _race([100] * 9, [130] * 9), pytest.fail):
        cache = ProofCache("device", tmp_path)
        plans.append(cache.decide("tile", 1, lambda: ("new", None), race=race, idle=idle)[0])
        if len(plans) > 1:
            cache.race_again()
        now[0] += first_use._NOT_IDLE_HOLDS_S
    assert plans == ["new", "new" if idle else None, None]


def test_two_pairs_settle_a_race_on_a_quiet_mac_only():
    """Inkling's races have two pairs. On a busy Mac they agree by chance half the time: a kernel 10% slower won one race in ten."""
    from mtplx.kernels.first_use import _RACE_TRIES, _race_decision

    assert (_race_decision((100, 101), (90, 91)), _race_decision((100, 101), (112, 110))) == ("win", "loss")
    chance, wins = random.Random(7), 0
    for _ in range(2000):
        stock, new = [], []
        for _try in range(_RACE_TRIES):
            stock += [1000 * (1 + abs(chance.gauss(0, 0.35))) for _ in range(2)]
            new += [1100 * (1 + abs(chance.gauss(0, 0.35))) for _ in range(2)]
            if (said := _race_decision(stock, new)) != "inconclusive":
                break
        wins += said == "win"
    assert wins < 100


def test_an_open_race_is_run_again_in_an_idle_minute_and_counts_from_the_next_start(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    monkeypatch.setattr(first_use, "apart_when_quiet", lambda name, shape: None)
    busy, races = [True], {1: 50, 2: 130}

    def race_of(shape):
        return lambda plan: _race(*(DISAGREE if busy[0] else ([100] * 9, [races[shape]] * 9)))(plan)

    first = ProofCache("device", tmp_path)
    before = {shape: first.decide("tile", shape, lambda: ("new", None), race=race_of(shape)) for shape in races}
    assert [plan for plan, _ in before.values()] == [None, None] and first.unsettled == 2
    assert first.race_again() == 2  # still busy
    busy[0] = False
    assert first.race_again(stop=lambda: True) == 2  # somebody waits
    assert first.race_again() == 0
    assert {shape: first.decide("tile", shape, pytest.fail, race=pytest.fail) for shape in races} == before
    assert first.places()["new_from_next_start"] == 1 and first.places()["older_kernel"] == 2
    second = ProofCache("device", tmp_path)
    assert second.decide("tile", 1, pytest.fail, race=pytest.fail) == ("new", None)
    assert "loss: +30%" in second.decide("tile", 2, pytest.fail, race=pytest.fail)[1]
    assert second.unsettled == 0 and second.places()["because"] == {"slower on this Mac": 1}


def test_a_kernel_that_won_everywhere_so_far_serves_until_this_mac_times_a_clear_loss(tmp_path):
    """No start waits for its race, nobody's round changes under a chat, and a busy Mac takes nothing away."""
    from mtplx.kernels.first_use import GpuRace

    unclear = GpuRace((100, 200), (150, 90), 1)
    for time, serves, again in ((80, True, 0), (102, True, 0), (130, False, 0), (unclear, True, 1)):
        starts = [ProofCache(f"a Mac {time}", tmp_path) for _ in range(2)]
        race = lambda _, time=time: time if time is unclear else (100, time)
        assert starts[0].unless_slower("tile", 4, race) and starts[0].unsettled == 1 and not starts[0].race_report("tile")
        assert starts[0].race_again(lambda: True) == 1 and not starts[0].race_report("tile")  # somebody waits
        assert starts[0].race_again() == 0
        (timed,) = starts[0].race_report("tile")
        assert timed["serves"] and timed["from_next_start"] is not serves
        assert starts[1].unless_slower("tile", 4, race) is serves and starts[1].unsettled == again
        assert starts[1].race_report("tile")[0]["serves"] is serves
    assert starts[1].places()["older_kernel"] == 0


def test_one_form_that_serves_is_enough_for_its_place_and_the_doctor_reads_the_last_start(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    monkeypatch.setattr(first_use, "apart_when_quiet", lambda name, shape: None)
    monkeypatch.setenv("MTPLX_KERNEL_PROOF_DIR", str(tmp_path))
    faster, slower = _race([100] * 9, [60] * 9), _race([100] * 9, [130] * 9)
    here = {"mtplx": first_use.__version__, "architecture_override": None}
    for when, (identity, pack) in enumerate([(here | {"build": 1}, "/m/a"), (here | {"build": 2}, "/m/a"), (here | {"mtplx": "2.0"}, "/m/b"),
                                             (here | {"architecture_override": "applegpu_g13s"}, "/m/c")]):
        cache = ProofCache(identity, tmp_path, pack_path=pack)
        for rows in (2, 3):
            cache.decide("dense_recurrent_rows", [1, rows, "rows32"], lambda: ("new", None), race=slower)
            cache.decide("dense_recurrent_rows", [1, rows, "head256"], lambda: ("new", None), race=faster if rows == 3 and when else slower)
        cache.decide("input", [1], lambda: (True, None))  # bits only, no race
        os.utime(cache.directory / "identity.json", (time.time() - 100 + when,) * 2)
        if when == 1:
            assert cache.places() == {"raced": 2, "older_kernel": 1, "because": {"slower on this Mac": 1}, "new_from_next_start": 0}
            last = cache.places()
    assert first_use.saved_places() == {"a": last}


def test_timing_never_refuses_a_kernel_for_good(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    now = [1000.0]
    monkeypatch.setattr(first_use.time, "time", lambda: now[0])
    monkeypatch.setattr(first_use, "apart_when_quiet", lambda name, shape: None)
    slower, faster = _race([100] * 9, [120] * 9), _race([100] * 9, [70] * 9)
    _, why = ProofCache("device", tmp_path).decide("tile", 1, lambda: ("new", None), race=slower)
    now[0] += first_use._NOT_FASTER_HOLDS_S - 1
    held = ProofCache("device", tmp_path)
    assert held.decide("tile", 1, pytest.fail, race=pytest.fail) == (None, why) and held.unsettled == 0
    now[0] += 1
    due = ProofCache("device", tmp_path)  # the start itself does not wait for the race
    assert due.decide("tile", 1, lambda: ("new", None), race=faster) == (None, why) and due.unsettled == 1
    assert due.race_again() == 0
    assert ProofCache("device", tmp_path).decide("tile", 1, pytest.fail, race=pytest.fail) == ("new", None)
    # A new version has a new identity: whatever an older one refused is raced afresh at its first start.
    assert ProofCache("next version", tmp_path).decide("tile", 1, lambda: ("new", None), race=faster) == ("new", None)


def test_a_race_inside_an_answer_keeps_nothing_of_it_and_runs_again_a_day_later(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    now, seen = [1000.0], []
    monkeypatch.setattr(first_use.time, "time", lambda: now[0])
    monkeypatch.setattr(first_use, "apart_when_quiet", lambda name, shape: None)

    def ask():
        cache = ProofCache("device", tmp_path)
        plan, _ = cache.decide("tile", 1, lambda: ("new", None), race=_race(*DISAGREE, seen), idle=False)
        assert plan is None and cache.unsettled == 0
        return len(seen)

    assert ask() == ask() == first_use._RACE_TRIES
    now[0] += first_use._NOT_IDLE_HOLDS_S
    assert ask() == 2 * first_use._RACE_TRIES


def test_a_timer_that_fails_leaves_the_race_open(tmp_path, monkeypatch):
    from mtplx.kernels import first_use

    def broken(_plan):
        raise RuntimeError("timestamp unavailable")

    monkeypatch.setattr(first_use, "apart_when_quiet", lambda name, shape: {"known": -0.2}.get(shape))
    cache = ProofCache("device", tmp_path)
    assert cache.decide("tile", "known", lambda: ("new", None), race=broken) == ("new", None)
    plan, why = cache.decide("tile", 1, lambda: ("new", None), race=broken)
    assert plan is None and "timestamp unavailable" in why and cache.unsettled == 2
    assert "timestamp unavailable" in cache.timing_for("tile", 1)["race_error"]


def test_the_quiet_table_is_read_for_this_macs_gpu_generation(monkeypatch):
    from mtplx.kernels import first_use

    monkeypatch.setattr(first_use, "_quiet_races", lambda: {"tile": {'[[4096,12288],"mlx.core.float16",3]': {"13": -0.31, "17": 0.02}}})
    shape = [(4096, 12288), "mlx.core.float16", 3]
    for arch, apart in (("applegpu_g13s", -0.31), ("applegpu_g14g", -0.31), ("applegpu_g16s", 0.02), ("applegpu_g17s", 0.02)):
        monkeypatch.setenv("MLX_METAL_GPU_ARCH", arch)
        assert first_use.apart_when_quiet("tile", shape) == apart  # the nearest generation that was measured
    assert first_use.apart_when_quiet("tile", [*shape[:2], 4]) is None and first_use.apart_when_quiet("other", shape) is None


def test_the_table_that_ships_knows_the_dense_packs_recurrent_kernels(monkeypatch):
    """The places that a busy start of the 4B gave to a kernel that costs twice as much."""
    from mtplx.kernels import first_use

    for arch, dtype in (("applegpu_g13s", "float16"), ("applegpu_g16s", "bfloat16"), ("applegpu_g17s", "bfloat16")):
        monkeypatch.setenv("MLX_METAL_GPU_ARCH", arch)
        for rows in (2, 3, 4):
            best = [first_use.apart_when_quiet("dense_recurrent_rows", [1, 8192, 2048, 32, 16, 3, f"mlx.core.{dtype}", "mlx.core.float32",
                                                                        1e-06, rows, "compiled", layout]) for layout in ("rows32", "head256")]
            assert min(apart for apart in best if apart is not None) < -0.2, (arch, rows, best)


def test_the_table_knows_inklings_races_on_any_mac(monkeypatch):
    """Their shapes begin with the fingerprint of one pack on one Mac. They run inside an answer, so no idle minute settles them."""
    from mtplx.kernels.first_use import apart_when_quiet

    monkeypatch.setenv("MLX_METAL_GPU_ARCH", "applegpu_g17s")
    for name, size, apart in (("projection", [7, 4608, 768, "mlx.core.float32", "mlx.core.float32"], -0.1),
                              ("head.panel", ["mlx.core.bfloat16", 1, 8, 2304, 200058], -0.6)):
        seen = {apart_when_quiet(name, [mac * 64, "Device(gpu, 0)", *size]) for mac in "0a"}
        assert len(seen) == 1 and seen.pop() < apart


def test_a_race_that_waits_times_its_own_size(monkeypatch):
    """The callers build their races in loops. One that is run later must not time the loop's last size."""
    import mlx.core as mx

    from mtplx.kernels import sdpa_gqa_packed

    kept, timed = [], []

    class Proofs:
        def decide(self, name, shape, prove, *, race=None, idle=True):
            if race is not None:
                kept.append((shape, race))
                return None, "tie: +0% against the older kernel"
            return True, None

        def timing_for(self, name, shape):
            return {"decision": "tie", "apart": 0.0}

    monkeypatch.setattr(sdpa_gqa_packed, "_price_capacity", lambda kernel, heads, dtype, rows, capacity: timed.append((rows, capacity)))
    monkeypatch.setattr(sdpa_gqa_packed, "check_attention", lambda *a: (True, None))
    geometry = SimpleNamespace(heads=16, kv_heads=4, head_dim=256)
    sdpa_gqa_packed.portable_thresholds(geometry, Proofs(), 8192, 32768, dtype=mx.float16)
    for _shape, race in kept:
        race(True)
    assert len(timed) > 3 and timed == [(shape[3], shape[6]) for shape, _race in kept]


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


def test_a_mac_gives_the_library_back_exactly_what_it_timed_as_slower(monkeypatch):
    import mlx.core as mx
    from mtplx.kernels import gdn_rows_fused, launch_cuts, one_read_group, one_read_rows, packed_products, qwen4_qproduct

    class Timed:
        def __init__(self, *slower):
            self.slower, self.asked = slower, []

        def unless_slower(self, name, shape, race):
            self.asked.append((name, *shape))
            return not any(self.asked[-1][: len(s)] == s for s in self.slower)

        def verdict(self, name, shape, prove):
            return 0, None

    # The recurrent layers: up to six rows are one form of the kernel, more are another.
    for slower, left in (((), (True, True)), ((("gdn_rows", 32, "mlx.core.bfloat16", 8),), (True, False)), ((("gdn_rows",),), (False, False))):
        layers = [SimpleNamespace(num_v_heads=32, conv1d=SimpleNamespace(weight=mx.zeros((4,), mx.bfloat16)), _mtplx_gdn_rows=frozenset("c"),
                                  _mtplx_gdn_rows_wide=frozenset("c")) for _ in range(3)]
        monkeypatch.setattr(gdn_rows_fused, "_gdn_modules", lambda model, layers=layers: [*layers, SimpleNamespace(_mtplx_gdn_rows=None)])
        gdn_rows_fused.settle(None, Timed(*slower))
        assert {(bool(m._mtplx_gdn_rows), bool(m._mtplx_gdn_rows_wide)) for m in layers} == {left}
        gdn_rows_fused.settle(None, None)  # a pack without a store keeps what its load bound

    # M1 and M2: one class of product goes back to the library, the others stay.
    monkeypatch.setitem(launch_cuts.CUTS, one_read_rows.CUT, ("A", ""))
    monkeypatch.setattr(one_read_rows, "_PROVEN", {})
    product = lambda bits, **more: SimpleNamespace(bits=bits, group_size=64, mode="affine", scales=mx.zeros((1,), mx.float16), **more)
    model = SimpleNamespace(named_modules=lambda: [("", SimpleNamespace()), ("a", product(4)), ("b", product(8)), ("c", product(4)), ("d", product(2))])
    timed = Timed((one_read_rows.CUT, 4))
    one_read_rows.settle(model, timed)
    assert [a[1] for a in timed.asked] == [4, 8] and list(one_read_rows._PROVEN) == [(4, 64, True, mx.float16)]
    monkeypatch.setattr(one_read_rows, "_differs", lambda *key: None)
    assert [one_read_rows.serves(bits, 64, 2048, 4096, mx.float16) for bits in (4, 8)] == [False, True]

    # A round of several chats, M3 and later.
    for kernel in (packed_products, one_read_group):
        monkeypatch.setattr(kernel, "available", lambda: True)
        monkeypatch.setattr(kernel, "PROVEN", set())
    monkeypatch.setattr(launch_cuts, "requested", lambda name: True)
    timed = Timed((one_read_group.CUT,))
    report = qwen4_qproduct.install_exact_kernels(mx.bfloat16, timed, scored=False)
    assert report[one_read_group.CUT] == {"refused": "slower than the library on this Mac"} and report[packed_products.CUT] == {"error": 0}
    assert packed_products.PROVEN == {mx.bfloat16} and not one_read_group.PROVEN and [a[0] for a in timed.asked] == [one_read_group.CUT]


@pytest.mark.parametrize("rows", [4, 8])
def test_the_races_a_start_leaves_to_the_idle_server_run_on_this_gpu(rows):
    import mlx.core as mx
    from functools import partial
    from mtplx.engine.site import load_early

    if mx.default_device() != mx.gpu:
        pytest.skip("times the GPU")
    load_early()
    from mtplx.kernels import gdn_rows_fused, one_read_rows
    from mtplx.models.qwen4_exp import SigmoidRMSNormGated

    dtype = mx.float16 if one_read_rows.library_repeats_reads() else mx.bfloat16
    _, _, conv, a_log, bias, _ = gdn_rows_fused._random_case(1, dtype, 0, 0, hv=32)
    norm = SigmoidRMSNormGated(128)
    norm.weight = mx.ones((128,), dtype)
    gdn_rows_fused._build_tables(dtype)
    layer = SimpleNamespace(num_v_heads=32, conv1d=SimpleNamespace(weight=conv), A_log=a_log, dt_bias=bias, norm=norm)
    ours = partial(one_read_rows.product, bits=8, group=64)
    for race in (gdn_rows_fused.race(layer, rows), one_read_rows.race(ours, 8, 64, dtype, rows)):
        assert len(race.stock) == len(race.candidate) == 9 and min(race.stock + race.candidate) > 0


def test_the_race_of_a_shared_rounds_products_runs_as_it_is_installed(monkeypatch):
    import mlx.core as mx
    from mtplx.engine.site import load_early
    from mtplx.kernels import one_read_group, packed_products, qwen4_qproduct

    if mx.default_device() != mx.gpu or not one_read_group.available():
        pytest.skip("times the GPU of an M3 or later")
    load_early()
    for kernel in (packed_products, one_read_group):
        monkeypatch.setattr(kernel, "PROVEN", set())
    timed = []
    store = SimpleNamespace(verdict=lambda name, shape, prove: (0, None), unless_slower=lambda name, shape, race: timed.append(race(None)) or True)
    qwen4_qproduct.install_exact_kernels(mx.bfloat16, store, scored=False)
    assert len(timed) == 1 and len(timed[0].stock) == len(timed[0].candidate) == 9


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
