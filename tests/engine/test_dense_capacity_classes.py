"""The dense lane's bank rounds up inside its attention class, and no bit moves.

Under the rows-gather context (16,384 tokens) the fixed-M4 verify bank was
sized prompt + reserve to the token, because the dense lane's outputs depend
on the bank's rows: MLX serves a query of at most 8 rows with a kernel that
reduces the keys in parallel blocks and takes its kernel and its block count
from the key length (``tests/test_qwen4_fixed_m4_capacity_bucket.py`` holds
the 2026-09-27 receipt: capacities 3,524 and 8,192 differ in half the
outputs under one GPU class, 9,024 and 16,384 under another).

Those pairs each straddle a threshold. Between two thresholds the kernel and
the count are fixed, a masked key adds an exact zero to its block, and the
output does not depend on the key length. So the bank may round up to 1,024
rows as long as it never crosses a threshold of any GPU class
(``graphbank._dense_lane_rows``), and then the compiled verify step and the
native executor's programs recur across requests and turns.

This file proves the three things that rests on:

- the rule never leaves a class (arithmetic);
- at the Flash-Next head geometry, for every verify width (1 to 8 rows), the
  capacities of one bucket give the same bits, on this Mac's GPU class and
  under the dispatch class of every other chip (``MLX_METAL_GPU_ARCH``), and
  the survey does tell two classes apart;
- a forward wider than 8 rows (a context-copy block) and a single row keep
  reading the parent's exact width, as a slice of the larger bank, with the
  bits of a bank of exactly that width;

and, on the compiled verifier itself with the tiny pack, that the same
sampled request at the exact and at the rounded capacity gives the same
logits, hidden rows, captures and state leaves in every round.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import dense_classes_probe as probe
import mlx.core as mx
import pytest

import mtplx.graphbank as graphbank

_TESTS = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _TESTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bucket_tests = _load("test_qwen4_fixed_m4_capacity_bucket")
pack = bucket_tests.pack  # the tiny pack in bf16 on the GPU, shaped for the fixed-M4 lane
lane = bucket_tests.lane
cpu_layer = bucket_tests.cpu_layer

# Both sides of every threshold a bank under 16,384 tokens can meet.
LADDER = [
    1016, 1020, 1024, 1028, 2048, 3072, 4092, 4096, 4100, 5120, 8188, 8192, 8196, 9216,
    16380, 16384, 16388, 17408,
]
VERIFY_WIDTHS = [1, 2, 3, 4, 5, 8]
WIDE_WIDTHS = [9, 13, 25]  # context-copy blocks


@pytest.fixture(autouse=True)
def _dense_bucket(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "1024")


# -- the rule ------------------------------------------------------------------


def test_the_rule_rounds_up_and_never_leaves_an_attention_class():
    previous = 0
    for rows in range(4, 70_000, 4):
        top = graphbank._dense_lane_rows(rows, 4)
        assert rows <= top < rows + 1024 and top % 4 == 0, rows
        assert graphbank._dense_lane_rows(top, 4) == top, rows
        assert top >= previous, rows
        previous = top
        # No "key length >= start" and no "key length > end" between the two.
        assert not any(rows < start <= top for start in graphbank._DENSE_CLASS_FROM), rows
        assert not any(rows <= end < top for end in graphbank._DENSE_CLASS_UP_TO), rows
    examples = {
        4: 1020, 128: 1020, 1020: 1020, 1024: 1024, 1028: 2048, 3028: 3072, 4068: 4092,
        4096: 4096, 4100: 5120, 8128: 8192, 8192: 8192, 8196: 9216, 12028: 12288,
        16028: 16380, 16384: 16384, 16388: 17408, 65000: 65532, 65536: 65536, 65540: 66560,
    }
    for rows, top in examples.items():
        assert graphbank._dense_lane_rows(rows, 4) == top, rows
    # Another ratio: the last rows of a class are the last multiple below its start.
    assert graphbank._dense_lane_rows(46, 2) == 1022
    assert graphbank._dense_lane_rows(1024, 2) == 1024


def test_the_setting_follows_the_executor(monkeypatch):
    from mtplx.engine import runtime as engine_runtime

    monkeypatch.delenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET")
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE", raising=False)
    monkeypatch.setattr(engine_runtime, "available", lambda: True)
    assert graphbank._fixed_m4_dense_bucket() == 1024
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "shadow")
    assert graphbank._fixed_m4_dense_bucket() == 1024
    # The executor off: the bank 2.12.3 allocated.
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    assert graphbank._fixed_m4_dense_bucket() == 0
    assert graphbank.TensorOffsetQSACache._bank_capacity(
        3025, 4, 256, rows_gather=False, bucket=8192
    ) == 3028
    # A Mac where the module cannot load: the same.
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    monkeypatch.setattr(engine_runtime, "available", lambda: False)
    assert graphbank._fixed_m4_dense_bucket() == 0
    # The switch decides either way.
    for raw, rows in (("0", 0), ("2048", 2048), ("-3", 0), ("1024", 1024)):
        monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", raw)
        assert graphbank._fixed_m4_dense_bucket() == rows, raw
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "junk")
    assert graphbank._fixed_m4_dense_bucket() == 0  # falls back to the executor's state


def test_only_a_bank_that_may_be_bucketed_rounds_up():
    rule = graphbank.TensorOffsetQSACache._bank_capacity
    assert rule(3025, 4, 256, rows_gather=False) == 3028  # the parent's grant
    assert rule(3025, 4, 256, rows_gather=False, bucket=0) == 3028  # admission took the bucket away
    assert rule(3025, 4, 256, rows_gather=False, bucket=8192) == 3072
    assert rule(4065, 4, 256, rows_gather=False, bucket=8192) == 4092
    # The rows-gather lane keeps its own rule.
    assert rule(20_000, 4, 256, rows_gather=True, bucket=8192) == 24_576
    assert rule(20_000, 4, 256, rows_gather=True) == 20_224


# -- the bank ------------------------------------------------------------------


def test_a_dense_bank_is_built_on_its_bucket_and_keeps_the_parents_width(cpu_layer, monkeypatch):
    monkeypatch.delenv("MTPLX_QSA_GATHER", raising=False)
    Bank = graphbank.TensorOffsetQSACache
    bank = Bank.from_qsa_cache(
        bucket_tests._prefilled_entry(cpu_layer), reserve_tokens=32, capacity_bucket=8192
    )
    assert not bank.fixed_rows_gather
    assert bank.dense_capacity == 46  # 13 tokens + 32, on the ratio of 2
    assert bank.capacity == 1022 and int(bank.kv.keys.shape[2]) == 1022
    assert int(bank.raw_keys.shape[1]) == 1022 and int(bank.pooled.shape[1]) == 511
    # A verify window reads the whole bank; a single row and a wide forward the parent's width.
    assert [bank.attention_capacity(rows) for rows in (2, 4, 8)] == [1022] * 3
    assert [bank.attention_capacity(rows) for rows in (1, 9, 13, 25)] == [46] * 4
    keys, values = bank.attention_kv(bank.kv.keys, bank.kv.values, 13)
    assert int(keys.shape[2]) == int(values.shape[2]) == 46
    assert int(bank.selector_pooled(bank.pooled, 13).shape[1]) == 23
    assert int(bank.selector_pooled(bank.pooled, 4).shape[1]) == 511
    # The parent's grant grows when the parent's would; the bank only when it must.
    assert bank.ensure_capacity(100) is False
    assert bank.dense_capacity == 100 and bank.capacity == 1022
    assert bank.ensure_capacity(1030) is True
    assert bank.dense_capacity == 1030 and bank.capacity == 2048

    # Without a bucket (a generic bank, or an admission that removed it): exact.
    plain = Bank.from_qsa_cache(bucket_tests._prefilled_entry(cpu_layer), reserve_tokens=32)
    assert plain.capacity == plain.dense_capacity == 46
    plain.ensure_capacity(100)
    plain.ensure_capacity(1030)
    assert plain.capacity == plain.dense_capacity == 1030

    # A demotion hands back nothing of the bucket (it compacts to the live
    # rows, as every bucketed bank does); the one-copy store keeps the bank's
    # own buffers whole, and the next turn in the same bucket adopts them.
    ours = bank.demote()
    assert int(ours.kv.keys.shape[2]) == int(ours.raw_keys.shape[1]) == 13
    kept = bank.demote(keep_capacity=True)
    assert int(kept.kv.keys.shape[2]) == int(kept.raw_keys.shape[1]) == 2048
    assert Bank.adoptable_rows(kept, 2048, kv_step=256, rows_gather=False, bucket=8192) == 2048


def test_with_the_setting_off_the_dense_bank_is_the_parents(cpu_layer, monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")
    monkeypatch.delenv("MTPLX_QSA_GATHER", raising=False)
    bank = graphbank.TensorOffsetQSACache.from_qsa_cache(
        bucket_tests._prefilled_entry(cpu_layer), reserve_tokens=32, capacity_bucket=8192
    )
    assert bank.capacity == bank.dense_capacity == 46
    assert [bank.attention_capacity(rows) for rows in (1, 4, 25)] == [46] * 3


# -- the attention call at the real head geometry ---------------------------------


def _check(report: dict) -> None:
    told_apart = 0
    for name, groups in report["classes"].items():
        live, rows = (int(part) for part in name.split("/"))
        if rows > graphbank._SMALL_QUERY_MAX_ROWS:
            continue
        where = {capacity: index for index, members in enumerate(groups) for capacity in members}
        for capacity, index in where.items():
            top = graphbank._dense_lane_rows(capacity, 4)
            assert top in where, (name, capacity, top)
            assert where[top] == index, (report["architecture"], name, capacity, top, groups)
        told_apart = max(told_apart, len(groups))
    # The survey must be able to see a difference, or equality proves nothing.
    assert told_apart >= 2, report["classes"]
    assert all(report["slice_equals_exact"].values()), report["slice_equals_exact"]


def test_verify_widths_keep_their_bits_inside_a_bucket_on_this_gpu():
    if not mx.metal.is_available():
        pytest.skip("the attention kernels in question are the GPU's")
    _check(probe.survey([600, 5000], VERIFY_WIDTHS + WIDE_WIDTHS, LADDER))


@pytest.mark.parametrize(
    "architecture", ["applegpu_g16s", "applegpu_g16d", "applegpu_g16p", "applegpu_g16g"]
)
def test_verify_widths_keep_their_bits_inside_a_bucket_under_every_gpu_class(architecture):
    """Max, Ultra, Pro and base: MLX chooses its kernel and block count by this letter."""

    if not mx.metal.is_available():
        pytest.skip("the attention kernels in question are the GPU's")
    env = dict(os.environ)
    env["MLX_METAL_GPU_ARCH"] = architecture
    env["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_TESTS.parent), *[p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]]
    )
    spec = json.dumps({"lives": [600, 5000], "widths": VERIFY_WIDTHS + WIDE_WIDTHS, "ladder": LADDER})
    done = subprocess.run(
        [sys.executable, str(Path(probe.__file__).resolve()), spec],
        env=env, capture_output=True, text=True, timeout=300, cwd=str(_TESTS.parent),
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads([line for line in done.stdout.splitlines() if line.startswith("{")][-1])
    assert report["architecture"] == architecture
    _check(report)


# -- the compiled verifier, whole ---------------------------------------------------


def test_a_bucketed_dense_bank_changes_no_bit_of_a_request(pack, lane):
    """The same sampled request, the bank exact and rounded up: every round bit for bit."""

    lane.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")
    exact, exact_rounds = bucket_tests._run(pack, lane, extra_rows=0)
    lane.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "1024")
    wide, wide_rounds = bucket_tests._run(pack, lane, extra_rows=0)

    assert not any(r["qsa1.rows_gather"] for r in exact_rounds + wide_rounds)
    assert wide_rounds[0]["capacity"] == 1020 > exact_rounds[0]["capacity"]
    bucket_tests._assert_same_rounds(
        exact_rounds, wide_rounds, bucket=1020 - exact_rounds[0]["capacity"]
    )
    assert list(wide.tokens) == list(exact.tokens)
    report = (wide.stats.graphbank or {}).get("compiled_verify") or {}
    assert report["compiled_calls"] == len(wide_rounds) and report["fallback_calls"] == 0
