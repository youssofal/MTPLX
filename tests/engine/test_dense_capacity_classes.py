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
- every forward of several rows reads the whole bank, for its recording
  serves every chat in a bank of that size: up to 8 rows it has the bits of
  a bank of exactly the rows in use, and at any width (a context-copy block
  has 9 to 25 rows) no bit depends on how many of the rows are in use. A
  single row keeps reading the parent's exact width, as a slice;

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


def _rule(rows: int, quantum: int = 4) -> int:
    return graphbank._dense_lane_rows(rows, quantum, 1024)


# -- the rule ------------------------------------------------------------------


def test_the_rule_rounds_up_and_never_leaves_an_attention_class():
    previous = 0
    for rows in range(4, 70_000, 4):
        top = _rule(rows)
        assert rows <= top < rows + 1024 and top % 4 == 0, rows
        assert _rule(top) == top, rows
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
        assert _rule(rows) == top, rows
    # Another ratio: the last rows of a class are the last multiple below its start.
    assert _rule(46, 2) == 1022 and _rule(1024, 2) == 1024
    # No bucket, no rounding.
    assert graphbank._dense_lane_rows(3028, 4, 0) == 3028


def test_the_setting_is_on_only_where_it_is_proven(monkeypatch):
    from types import SimpleNamespace

    from mtplx.engine import runtime as engine_runtime

    setting = graphbank._fixed_m4_dense_bucket
    flash, tiny = SimpleNamespace(head_dim=256), SimpleNamespace(head_dim=32)
    monkeypatch.delenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", raising=False)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE", raising=False)
    monkeypatch.setattr(engine_runtime, "available", lambda: True)
    if mx.default_device() == mx.gpu:
        assert setting(flash) == 1024
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "shadow")
        assert setting(flash) == 1024
        monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
        # The CPU serves attention another way: not there.
        mx.set_default_device(mx.cpu)
        try:
            assert setting(flash) == 0
        finally:
            mx.set_default_device(mx.gpu)
    # Another head geometry is unproven; a caller without one gets nothing.
    assert setting(tiny) == 0 and setting(None) == 0 and setting() == 0
    # The executor off: the bank 2.12.3 allocated. A Mac where the module cannot load: the same.
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    assert setting(flash) == 0
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    monkeypatch.setattr(engine_runtime, "available", lambda: False)
    assert setting(flash) == 0
    # The switch decides either way, whatever the geometry (measurement, and these tests).
    for raw, rows in (("0", 0), ("2048", 2048), ("-3", 0), ("1024", 1024)):
        monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", raw)
        assert setting(flash) == setting(tiny) == rows, raw


def test_the_request_plan_carries_it_and_loses_it_with_the_bucket(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "1024")
    monkeypatch.delenv("MTPLX_QSA_GATHER", raising=False)
    args = SimpleNamespace(head_dim=256, indexer_compress_ratio=4, indexer_budget=2048)
    runtime = SimpleNamespace(model=SimpleNamespace(args=args))
    plan = graphbank.FixedM4CapacityPlan.for_request(None, runtime=runtime)
    assert plan.dense_bucket == 1024 and plan.bucket == 8192 and plan.reserve_tokens == 1024
    # What the admission bills and the prefill sizes its buffers to.
    assert plan.rows(3000, 4, 256) == 4092
    assert plan.rows(100, 4, 256) == 2048
    # A bucket the memory cannot afford is removed on both lanes at once.
    plan.bucket = 0
    assert plan.rows(3000, 4, 256) == 4024
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")
    assert graphbank.FixedM4CapacityPlan.for_request(None, runtime=runtime).rows(3000, 4, 256) == 4024


def test_only_a_bank_that_may_be_bucketed_rounds_up():
    rule = graphbank.TensorOffsetQSACache._bank_capacity
    assert rule(3025, 4, 256, rows_gather=False) == 3028  # the parent's grant
    assert rule(3025, 4, 256, rows_gather=False, bucket=8192) == 3028  # no dense bucket
    assert rule(3025, 4, 256, rows_gather=False, dense_bucket=1024) == 3028  # admission took the bucket away
    assert rule(3025, 4, 256, rows_gather=False, bucket=8192, dense_bucket=1024) == 3072
    assert rule(4065, 4, 256, rows_gather=False, bucket=8192, dense_bucket=1024) == 4092
    # The rows-gather lane keeps its own rule.
    assert rule(20_000, 4, 256, rows_gather=True, bucket=8192, dense_bucket=1024) == 24_576
    assert rule(20_000, 4, 256, rows_gather=True, dense_bucket=1024) == 20_224


# -- the bank ------------------------------------------------------------------


def test_a_dense_bank_is_built_on_its_bucket_and_a_check_reads_all_of_it(cpu_layer, monkeypatch):
    monkeypatch.delenv("MTPLX_QSA_GATHER", raising=False)
    Bank = graphbank.TensorOffsetQSACache
    bank = Bank.from_qsa_cache(
        bucket_tests._prefilled_entry(cpu_layer), reserve_tokens=32, capacity_bucket=8192,
        dense_bucket=1024,
    )
    assert not bank.fixed_rows_gather
    assert bank.dense_capacity == 46  # 13 tokens + 32, on the ratio of 2
    assert bank.capacity == 1022 and int(bank.kv.keys.shape[2]) == 1022
    assert int(bank.raw_keys.shape[1]) == 1022 and int(bank.pooled.shape[1]) == 511
    # A forward of several rows reads the whole bank; a single row the parent's width.
    assert [bank.attention_capacity(rows) for rows in (2, 3, 4, 5, 8, 9, 13, 25)] == [1022] * 8
    assert bank.attention_capacity(1) == 46
    for rows, reads in ((1, 46), (3, 1022), (13, 1022)):
        keys, values = bank.attention_kv(bank.kv.keys, bank.kv.values, rows)
        assert int(keys.shape[2]) == int(values.shape[2]) == reads
        assert int(bank.selector_pooled(bank.pooled, rows).shape[1]) == reads // 2
    # The parent's grant grows when the parent's would; the bank only when it must.
    assert bank.ensure_capacity(100) is False
    assert bank.dense_capacity == 100 and bank.capacity == 1022
    assert bank.ensure_capacity(1030) is True
    assert bank.dense_capacity == 1030 and bank.capacity == 2048

    # Without a bucket (a generic bank, or an admission that removed it): exact.
    plain = Bank.from_qsa_cache(
        bucket_tests._prefilled_entry(cpu_layer), reserve_tokens=32, dense_bucket=1024
    )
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
    again = Bank.from_qsa_cache(kept, reserve_tokens=1500, capacity_bucket=8192, dense_bucket=1024)
    assert again.promotion == "adopted" and again.capacity == 2048 and again.dense_capacity == 1514


def test_with_the_setting_off_the_dense_bank_is_the_parents(cpu_layer, monkeypatch):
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
        if rows > 8:
            continue  # the matrix path: only the slice comparison below applies
        where = {capacity: index for index, members in enumerate(groups) for capacity in members}
        for capacity, index in where.items():
            top = _rule(capacity)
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


def _copy_round_forward(pack, monkeypatch, width: int, *, full: int | None = None) -> dict:
    """The forward a context-copy round makes, in place of a request's fourth verify round.

    The primary and a block of tokens, ``width`` rows, eager, on the request's
    bank, under the scopes ``generate_mtpk`` runs it in. The rounds before it
    are the same in every arm, so what comes back compares this forward alone.
    ``full``: a bank of so many rows, all of them in use.
    """

    import contextlib

    import mtplx.generation as generation
    from mtplx.attention_context import model_forward_kind
    from mtplx.qwen4_fixed_verify import install_qwen4_fixed_verify_route

    smoke, model = pack
    seen: dict = {"round": 0}
    real = graphbank.CompiledVerifyBank._forward_installed_fixed_m4

    class Done(Exception):
        pass

    def probe(self, input_ids, host_input_ids, completion_tokens, committed_count, cache, **kwargs):
        seen["round"] += 1
        if seen["round"] < 4:
            return real(self, input_ids, host_input_ids, completion_tokens, committed_count, cache, **kwargs)
        ids = [int(host_input_ids[0]), *[(11 * i + 5) % 128 for i in range(width - 1)]]
        dispatch = self._fixed_m4_dispatch
        self.reserve_fixed_m4_window(cache, committed_count=committed_count, window_tokens=width)
        graphbank.ensure_eager_window_capacity(cache, width)
        capture = getattr(rt.model, "verify_capture_scope", contextlib.nullcontext)
        with generation._decode_trunk_scope(None), model_forward_kind("target_verify"), capture():
            logits, hidden = rt.forward_ar(
                mx.array([ids]), cache=cache, return_hidden=True,
                hidden_variant=dispatch["hidden_variant"],
            )
            mx.eval(logits, hidden)
        seen.update(
            capacity=int(dispatch["capacity"]),
            parent_rows=int(dispatch["dense_capacity"]),
            logits=bucket_tests._bits(logits),
            hidden=bucket_tests._bits(hidden),
        )
        raise Done()

    with monkeypatch.context() as patch:
        patch.setattr(graphbank.CompiledVerifyBank, "_forward_installed_fixed_m4", probe)
        if full is not None:
            patch.setattr(graphbank.TensorOffsetQSACache, "_bank_capacity", staticmethod(lambda *_, **__: full))
        patch.setenv("MTPLX_COMPILED_VERIFY", "1")
        rt = smoke._tiny_runtime(model)
        install_qwen4_fixed_verify_route(rt)
        with pytest.raises(Done):
            generation.generate_mtpk(
                rt,
                list(bucket_tests.PROMPT),
                max_tokens=bucket_tests.MAX_TOKENS,
                sampler=bucket_tests.NATIVE,
                draft_sampler=bucket_tests.NATIVE,
                speculative_depth=3,
                seed=bucket_tests.SEED,
                mtp_cache_policy="persistent",
                mtp_history_policy="committed",
                verify_strategy="batched",
                stop_token_ids=set(),
            )
    return seen


@pytest.mark.parametrize("width", [2, 5, 8, 9, 13, 25])
def test_a_copy_rounds_forward_on_a_bucketed_dense_bank(pack, lane, width):
    """A cut-short block (2 to 8 rows) and a full one (9 to 25), eager.

    At any width no bit tells how many of the bank's rows are in use. Up to 8 rows the bits are
    2.12.3's, which has a bank of exactly those rows.
    """

    import numpy as np

    lane.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")
    exact = _copy_round_forward(pack, lane, width)
    full = _copy_round_forward(pack, lane, width, full=1020)
    lane.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "1024")
    rounded = _copy_round_forward(pack, lane, width)
    assert exact["capacity"] == exact["parent_rows"] == rounded["parent_rows"]
    assert rounded["capacity"] == full["capacity"] == full["parent_rows"] == 1020 > exact["capacity"]
    for same in (full, exact) if width <= 8 else (full,):
        assert np.array_equal(rounded["logits"], same["logits"])
        assert np.array_equal(rounded["hidden"], same["hidden"])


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
