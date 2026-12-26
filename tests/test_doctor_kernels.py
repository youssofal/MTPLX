"""``mtplx doctor kernels``: one file per Mac that a release can trust and ship."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import mlx.core as mx
import pytest

from mtplx import kernel_selfcheck
from mtplx.commands import public
from mtplx.engine import runtime, selftest
from mtplx.kernels import first_use

metal = pytest.mark.skipif(not mx.metal.is_available(), reason="runs Metal kernels")
#: Asked before the first kernel is built: the engine learns a kernel's arguments while MLX compiles it.
ENGINE = runtime.available()

#: Three parts for the child process: one that works, one whose second kernel takes the process down, one behind it.
STAND_IN = """
import os
from mtplx.engine import selftest
kernel = lambda name, result: lambda: [dict(kernel=name, form="", served=True, result=result, apart=0.0)]
selftest.PARTS = {
    "first": lambda mac: iter([
        ("engine", lambda: [dict(engine=dict(available=True, passed=True, cases=[dict(problem="")]))]),
        ("a check", lambda: [dict(check="cut", form="", on=True, fault=False, reason=None, apart=0.0)]),
        ("one", kernel("one", "same bits")),
    ]),
    "second": lambda mac: iter([("two", kernel("two", "same bits")), ("three", os.abort), ("four", kernel("four", "same bits"))]),
    "third": lambda mac: iter([("five", kernel("five", "same bits"))]),
}
"""


@pytest.fixture
def stand_in(monkeypatch):
    """Runs the check with other parts, each child as the real one: a process of its own that talks over stdout."""

    child = selftest.CHILD

    def use(parts: str = STAND_IN) -> None:
        monkeypatch.setattr(selftest, "CHILD", f"{parts}\n{child}")

    return use


def test_a_kernel_that_takes_its_process_down_costs_one_row(stand_in, monkeypatch):
    stand_in()
    monkeypatch.setattr(selftest, "PARTS", dict.fromkeys(("first", "second", "third")))
    report = selftest.check_mac()
    assert [(row["kernel"], row["result"]) for row in report["kernels"]] == [
        ("one", "same bits"), ("two", "same bits"), ("three", "crashed"), ("four", "same bits"), ("five", "same bits")
    ]  # fmt: skip
    assert len(report["checks"]) == 1 and report["not_run"] == [] and report["engine"]["passed"]
    assert not report["passed"] and any("three" in line for line in report["summary"])


@pytest.mark.parametrize(
    "where",
    [
        "selftest.PARTS['first'] = lambda mac: iter([('the compiled engine', os.abort), ('one', kernel('one', 'same bits'))])",
        # It does not even load: the kernels are looked at without it.
        "from mtplx.engine import runtime\nruntime.available = os.abort\n"
        "selftest.PARTS['first'] = lambda mac: iter([('one', kernel(f'one, engine {runtime.enabled()}', 'same bits'))])",
    ],
)
def test_an_engine_that_takes_its_process_down_is_a_result_too(stand_in, monkeypatch, where):
    stand_in(f"{STAND_IN}selftest.PARTS = {{}}\n{where}\n")
    monkeypatch.setattr(selftest, "PARTS", {"first": None})
    report = selftest.check_mac()
    assert not report["engine"]["available"] and not report["passed"] and report["not_run"] == []
    crashed, one = report["kernels"]
    assert (crashed["kernel"], crashed["result"]) == ("the compiled engine", "crashed")
    assert one["kernel"] in ("one", "one, engine False") and one["result"] == "same bits"
    assert any("everything takes the slow way" in line for line in report["summary"])


def test_a_check_that_cannot_start_ends_at_once(stand_in, monkeypatch):
    stand_in("raise SystemExit('no such module')")
    report = selftest.check_mac()
    assert [(row["kernel"], row["result"], row["reason"]) for row in report["kernels"]] == [
        ("the check itself", "crashed", "no such module")
    ]  # fmt: skip
    assert report["not_run"] == list(selftest.PARTS) and report["seconds"] < 20 and not report["passed"]


def test_a_part_that_cannot_even_start_is_left_out_and_said(stand_in, monkeypatch):
    stand_in(STAND_IN + "selftest.PARTS['second'] = lambda mac: os.abort()\n")
    monkeypatch.setattr(selftest, "PARTS", dict.fromkeys(("first", "second", "third")))
    report = selftest.check_mac()
    assert [(row["kernel"], row["result"]) for row in report["kernels"]] == [
        ("one", "same bits"), ("second", "crashed"), ("five", "same bits")
    ]  # fmt: skip
    assert not report["passed"]


def test_a_check_that_runs_out_of_time_says_what_is_missing(stand_in, monkeypatch):
    stand_in(STAND_IN + "import time\nselftest.PARTS['second'] = lambda mac: iter([('slow', lambda: time.sleep(60))])\n")
    monkeypatch.setattr(selftest, "PARTS", dict.fromkeys(("first", "second", "third")))
    monkeypatch.setattr(selftest, "SECONDS", 6)
    monkeypatch.setattr(selftest, "GRACE", 1)
    report = selftest.check_mac()
    assert report["not_run"] == ["slow (stopped)", "second", "third"] and report["seconds"] < 30
    assert any("no time left for: slow (stopped), second, third" in line for line in report["summary"])


def _report(**changes) -> dict:
    kernel = dict(form="35B, 4 rows", served=True, result="same bits", apart=0.0, replay="same bits", library_us=100.0, ours_us=70.0)
    report = {
        "machine": {
            "chip": "Apple M1 Max", "cpu_cores": 10, "gpu_cores": 32, "memory_gb": 64, "macos": "15.1", "build": "24B83",
            "gpu": "applegpu_g13s", "gpu_name": "Apple M1 Max", "virtual_gpu": False, "acting_as": [],
        },
        "versions": {"mtplx": "3.2.0"}, "thermal_pressure": ["nominal", "nominal"], "not_run": [], "seconds": 90.0,
        "engine": {"available": True, "passed": True, "cases": [{"problem": ""}]},
        "checks": [dict(check="gdn_rows", form="", on=True, fault=False, reason=None, apart=0.0)],
        "kernels": [dict(kernel, kernel="one_read_rows"), dict(kernel, kernel="prefill_moe_tiles", served=False, ours_us=50.0)],
    }  # fmt: skip
    report.update(changes)
    report["passed"] = selftest._passed(report)
    return report


def test_the_summary_is_nine_plain_lines_at_most():
    everything = _report(not_run=["prompts"])
    everything["machine"]["virtual_gpu"] = True
    everything["checks"][0].update(on=False, reason="other bits")
    everything["kernels"][0].update(result="differs", replay="output 0 differs")
    everything["passed"] = selftest._passed(everything)
    for report in (_report(), everything):
        lines = selftest.summary(report)
        assert len(lines) <= 9 and all("\n" not in line for line in lines)
    said = " ".join(selftest.summary(_report()))
    assert "read the weights once -30%" in said and "a prompt's experts (off here) -50%" in said and "Nothing wrong" in said
    said = " ".join(selftest.summary(everything))
    assert "1 ARE WRONG: products that read" in said and "slower way serves: gdn_rows" in said and "times do not" in said
    assert "SOMETHING IS WRONG" in said and "no time left for: prompts" in said


@pytest.mark.parametrize(
    "row, passes",
    [
        ({}, True),
        ({"result": "close"}, True),
        ({"result": "differs"}, False),
        ({"result": "refused"}, False),
        ({"replay": "seed 7: output 0 differs"}, False),
        ({"result": "differs", "served": False}, True),  # off on this Mac: news, not a fault
    ],
)
def test_only_what_this_mac_serves_can_fail_it(row, passes):
    report = _report()
    report["kernels"][0].update(row)
    assert selftest._passed(report) is passes


def test_a_proof_that_fails_is_a_fault_but_a_kernel_kept_off_here_is_not():
    report = _report()
    report["checks"][0].update(on=False, reason="only the M5 Ultra has measured this read")
    assert selftest._passed(report)
    report["checks"][0].update(fault=True)
    assert not selftest._passed(report)


def test_random_weights_are_random_in_every_code():
    """The first version drew them as floats: two codes of eight were always 0, and values grew until they overflowed."""

    with mx.stream(mx.cpu):
        words = selftest._words(3, 64, 64)
        means = [((words >> (4 * at)) & 15).astype(mx.float32).mean().item() for at in range(8)]
        x = selftest._draw(1, 4, 512, dtype=mx.float16)
        for at in range(8):
            w, s, b = selftest._packed(at, 512, 512, bits=4, group=64, dtype=mx.float16)
            x = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4)
        size = mx.sqrt(mx.mean(x.astype(mx.float32) ** 2)).item()
    assert words.shape == (64, 64) and all(7.1 < mean < 7.9 for mean in means), means
    assert 0.5 < size < 2


def test_rounding_does_not_add_up_along_a_chain_of_products(monkeypatch):
    """24 products as an M1: each within 0.03 of the library, the last one 0.14 away, and called wrong for it."""

    from mtplx import nax_verify

    monkeypatch.setattr(selftest, "PRODUCTS", {"9B": (4, 64, 512, 1024)})
    monkeypatch.setattr(selftest, "WALK", 12 * 512 * 1024)
    monkeypatch.setattr(runtime, "enabled", lambda: False)
    mac = SimpleNamespace(
        older=False, tensor_units=False, memory_gb=16, dtypes=(mx.bfloat16, mx.float16), formats=lambda *_: ((mx.bfloat16, (4,)),)
    )
    seen = []

    def judged(off: Callable[[int], float]) -> dict:
        def product(x, w, s, b, *, group_size):
            seen.append(x.shape)
            return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=group_size, bits=4) * off(len(seen))

        seen.clear()
        monkeypatch.setattr(nax_verify, "nax_qmm_m4", product)
        with mx.stream(mx.cpu):
            return selftest._measure(next(selftest._products(mac)))

    rounded = judged(lambda at: 1 + 2**-6)
    assert len(seen) == 24 and rounded["result"] == "close" and rounded["apart"] < 0.1, rounded
    assert judged(lambda at: 1.5 if at == 4 else 1)["result"] == "differs"  # and every one of them is looked at


def test_nothing_personal_leaves_the_mac():
    home = Path.home()
    said = selftest._plain(RuntimeError(f"no library at {home}/x\n  for {home.name}"))
    assert str(home) not in said and home.name not in said and "\n" not in said
    assert selftest._plain(f"x{home.name}x") == f"x{home.name}x"  # a short name inside a word is no name
    facts = selftest.machine()
    assert set(facts) == set(_report()["machine"]) and home.name not in json.dumps(facts)


@pytest.mark.parametrize("as_json", [False, True])
def test_the_command_saves_one_file_or_prints_it(monkeypatch, tmp_path, capsys, as_json):
    report = _report()
    report["summary"] = selftest.summary(report)
    monkeypatch.setattr(selftest, "check_mac", lambda progress: progress("under way") or report)
    slower = {"raced": 32, "older_kernel": 2, "because": {"slower on this Mac": 2}, "new_from_next_start": 0}
    monkeypatch.setattr(first_use, "saved_places", lambda: {"Youssofal--Qwen3.5-4B": slower, "annas-letters": {**slower, "older_kernel": 0, "because": {}}})
    code = public.cmd_doctor(argparse.Namespace(topic="kernels", json=as_json, output_dir=str(tmp_path)))
    out = capsys.readouterr()
    assert code == 0 and "under way" in out.err and "under way" not in out.out
    assert "Youssofal--Qwen3.5-4B: in 30 of 32 places the new kernel serves (2 slower on this Mac)" in report["summary"]
    assert "another model 2: in 32 of 32 places the new kernel serves" in report["summary"] and "annas" not in json.dumps(report)
    saved = list(tmp_path.iterdir())
    if as_json:
        assert json.loads(out.out) == report and not saved
    else:
        assert [path.name for path in saved] == ["mtplx-check-m1-max-64gb.json"]
        assert json.loads(saved[0].read_text()) == report and len(out.out.splitlines()) <= 10


# ------------------------------------------------------------------------------- on the GPU


def _case(ours, allowed: float = 0.0) -> selftest.Case:
    weight = mx.random.normal((64, 64), key=mx.random.key(1))
    return selftest.Case(
        "a kernel", "", lambda x: [x @ weight], lambda x: [ours(x, weight)],
        lambda seed: [mx.random.normal((4, 64), key=mx.random.key(seed))], [weight], allowed,
    )  # fmt: skip


@metal
def test_a_kernel_is_judged_by_its_bits():
    exact = selftest._measure(_case(lambda x, w: x @ w))
    assert exact["result"] == "same bits" and exact["apart"] == 0.0
    wrong = selftest._measure(_case(lambda x, w: (x @ w) * 1.001))
    assert wrong["result"] == "differs" and 0 < wrong["apart"] < 0.1
    assert selftest._measure(_case(lambda x, w: (x @ w) * 1.001, allowed=0.1))["result"] == "close"
    assert selftest._measure(_case(lambda x, w: x @ w[:, :1], allowed=0.1))["result"] == "differs"  # another shape
    assert selftest._measure(_case(lambda x, w: (x @ w) / 0, allowed=0.1))["result"] == "differs"

    def broken(x, w):
        return mx.fast.metal_kernel(name="broken", input_names=["x"], output_names=["y"], source="y[0] = nonsense;")(
            inputs=[x], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype]
        )[0]

    slower = _case(lambda x, w: mx.stack([x @ w for _ in range(64)]).max(axis=0))
    slower.served = None  # the engine times both at load, so the slower one is never served
    if ENGINE:
        assert selftest._measure(slower)["served"] is False
    refused = selftest._measure(_case(broken))
    assert refused["served"]
    assert refused["result"] == "refused" and "nonsense" in refused["reason"]
    if ENGINE:
        assert exact["replay"] == "same bits" and exact["library_us"] > 0 and exact["ours_us"] > 0


@metal
def test_a_start_finds_the_verdicts_the_file_brings(stand_in, monkeypatch, tmp_path):
    """The two result files come back as the engine wrote them, so the lookup of a real start hits."""

    stand_in("""
from mtplx.engine import selftest
whole = selftest.PARTS["the checks of a start"]
selftest.PARTS = {"some": lambda mac: ((label, run) for label, run in whole(mac) if label.startswith("dense packs, 4-bit g64 bfloat16"))}
""")  # fmt: skip
    monkeypatch.setattr(selftest, "PARTS", {"some": None})
    monkeypatch.delenv("MLX_METAL_GPU_ARCH", raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    facts = selftest.machine() | {"virtual_gpu": False}
    monkeypatch.setattr(selftest, "machine", lambda: facts)
    report = selftest.check_mac()
    assert report["checks"] and all(row["on"] for row in report["checks"]), report["checks"]
    assert report["verdict_table"]["entries"] and report["selfcheck_cache"]["entries"]

    shipped = tmp_path / "kernel_verdicts.json"
    shipped.write_text(json.dumps(report["verdict_table"]))
    monkeypatch.setenv("MTPLX_VERDICT_TABLE_PATH", str(shipped))
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_CACHE_PATH", str(tmp_path / "none.json"))
    for name in ("MTPLX_NAX_VERIFY", "MTPLX_GQA_PACKED_SDPA"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("MTPLX_NAX_M4_IMPL", "vk_k")
    try:
        found = kernel_selfcheck.run_kernel_selfcheck(mx.bfloat16, 4, 64)
    finally:
        kernel_selfcheck._reset_for_tests()
    assert {"qmm_m4", "qmm_m6", "gqa_packed_sdpa"} <= set(found["verdict_table_hits"])

    # Another GPU than this Mac's own must never look like the real one.
    for other in ({"virtual_gpu": True}, {"acting_as": ["MLX_METAL_GPU_ARCH=applegpu_g13s"]}):
        monkeypatch.setattr(selftest, "machine", lambda other=other: facts | other)
        report = selftest.check_mac()
        assert report["checks"] and report["verdict_table"] == {} == report["selfcheck_cache"]
