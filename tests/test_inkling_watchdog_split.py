"""CPU-only tests for #422: M1/M2 Inkling cold prefill key-axis splitting & command-buffer flushing.

Every test here runs strictly on ``mx.cpu`` / NumPy and never opens or
dispatches to Metal.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mtplx.models.inkling.fast import prompt_flash as F  # noqa: E402
from mtplx.models.inkling.fast import prompt_route as PR  # noqa: E402


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert mx.default_device() == mx.cpu
        yield
    finally:
        mx.set_default_device(prev)


# ---- GPU generation detection & split routing ------------------------------


def test_gpu_generation_parses_apple_gpu_families():
    assert F.gpu_generation("applegpu_g13g") == 13
    assert F.gpu_generation("applegpu_g13s") == 13
    assert F.gpu_generation("applegpu_g14g") == 14
    assert F.gpu_generation("applegpu_g14s") == 14
    assert F.gpu_generation("applegpu_g14d") == 14
    assert F.gpu_generation("applegpu_g15s") == 15
    assert F.gpu_generation("applegpu_g16s") == 16
    assert F.gpu_generation("applegpu_g17s") == 17
    assert F.gpu_generation(None) == 0 or isinstance(F.gpu_generation(None), int)
    assert F.gpu_generation("unknown") == 0


def test_key_split_plan_splits_m1_m2_past_budget_and_leaves_m5_untouched(monkeypatch):
    monkeypatch.delenv(F.KEY_SPLIT_ENV, raising=False)
    monkeypatch.delenv(F.WORK_BUDGET_ENV, raising=False)

    # M1 / M2: short/medium full attention stays single-launch up to 512 x 8192 = 4M.
    assert F.key_split_plan(512, 4096, 0, launch_form="simd", architecture="applegpu_g14s") == [(0, 128)]
    assert F.key_split_plan(512, 8192, 0, launch_form="simd", architecture="applegpu_g13s") == [(0, 256)]

    # M2 Max (g14s) cold 30K prefill at 512 rows: splits into 4 slices of <=8192 keys.
    plan_30k_512 = F.key_split_plan(512, 30000, 0, launch_form="simd", architecture="applegpu_g14s")
    assert len(plan_30k_512) == 4
    assert plan_30k_512 == [(0, 256), (256, 512), (512, 768), (768, 938)]

    # M2 Max (g14s) cold 30K prefill at default 2048 rows: 4M / 2048 = 2048 keys (64 tiles) -> 15 slices.
    plan_30k_2048 = F.key_split_plan(2048, 30000, 0, launch_form="simd", architecture="applegpu_g14s")
    assert len(plan_30k_2048) == 15
    assert plan_30k_2048[0] == (0, 64)
    assert plan_30k_2048[-1] == (896, 938)

    # 262K context at 512 rows on M1/M2: contiguous, non-overlapping coverage of all 8192 tiles.
    plan_262k = F.key_split_plan(512, 262144, 0, launch_form="simd", architecture="applegpu_g14d")
    assert len(plan_262k) == 32
    assert plan_262k[0][0] == 0 and plan_262k[-1][1] == 8192
    for prev_s, next_s in zip(plan_262k, plan_262k[1:]):
        assert prev_s[1] == next_s[0]

    # Window visits never split (keys attended <= 1024).
    assert len(F.key_split_plan(2048, 65536, 1024, launch_form="simd", architecture="applegpu_g14s")) == 1

    # M5 Max tensor-unit path stays 100% single-launch regardless of length.
    for rows, keys in ((512, 30000), (2048, 30000), (512, 65536), (2048, 262144)):
        plan_m5 = F.key_split_plan(rows, keys, 0, launch_form="tensor", architecture="applegpu_g17s")
        assert len(plan_m5) == 1

    # M3/M4 uses 16M / 16384 budget: unsplit at 512 x 16384, splits at 512 x 30000.
    assert len(F.key_split_plan(512, 16384, 0, launch_form="simd", architecture="applegpu_g16s")) == 1
    plan_m4_30k = F.key_split_plan(512, 30000, 0, launch_form="simd", architecture="applegpu_g16s")
    assert plan_m4_30k == [(0, 512), (512, 938)]


def test_key_split_plan_honors_env_overrides(monkeypatch):
    monkeypatch.setenv(F.KEY_SPLIT_ENV, "0")
    assert len(F.key_split_plan(2048, 65536, 0, launch_form="simd", architecture="applegpu_g14s")) == 1

    monkeypatch.setenv(F.KEY_SPLIT_ENV, "4096")
    monkeypatch.setenv(F.WORK_BUDGET_ENV, str(8 * 1024 * 1024))
    plan = F.key_split_plan(512, 16384, 0, launch_form="simd", architecture="applegpu_g14s")
    assert plan == [(0, 128), (128, 256), (256, 384), (384, 512)]

    # Explicit MTPLX_INKLING_FLASH_MAX_KEYS_PER_DISPATCH < 1024 must NEVER be clamped up to 1024.
    monkeypatch.delenv(F.WORK_BUDGET_ENV, raising=False)
    monkeypatch.setenv(F.KEY_SPLIT_ENV, "256")
    plan_256 = F.key_split_plan(512, 1024, 0, launch_form="simd", architecture="applegpu_g14s")
    assert plan_256 == [(0, 8), (8, 16), (16, 24), (24, 32)]

    monkeypatch.setenv(F.KEY_SPLIT_ENV, "512")
    plan_512 = F.key_split_plan(512, 2048, 0, launch_form="simd", architecture="applegpu_g14s")
    assert plan_512 == [(0, 16), (16, 32), (32, 48), (48, 64)]

    # Large rows (e.g. 8192) must NEVER exceed work_budget via MIN_SLICE_KEYS clamp.
    monkeypatch.delenv(F.KEY_SPLIT_ENV, raising=False)
    plan_wide_rows = F.key_split_plan(8192, 8192, 0, launch_form="simd", architecture="applegpu_g14s")
    assert len(plan_wide_rows) == 16
    for t_lo, t_hi in plan_wide_rows:
        assert 8192 * (t_hi - t_lo) * F.TILE_KEYS <= F.SIMD_WORK_BUDGET_M1_M2

    # Unrecognized non-tensor GPU fails closed to conservative M1/M2 budget.
    plan_unknown = F.key_split_plan(512, 16384, 0, launch_form="simd", architecture="unknown")
    assert plan_unknown == [(0, 256), (256, 512)]


def test_key_split_plan_rejects_sub_tile_max_keys_and_over_budget_single_tile(monkeypatch):
    """Explicit sub-tile key limits (< TILE_KEYS=32, e.g. 16) and tight work budgets
    where even a single 32-key tile exceeds max_work (e.g. 128 rows * 32 = 4096 > 1024)
    must NEVER be silently clamped up; key_split_plan rejects them explicitly and
    the flash route selectors decline cleanly to stock."""
    from types import SimpleNamespace

    from mtplx.models.inkling import head

    monkeypatch.setattr(F, "form", lambda: "simd")
    monkeypatch.setattr(F, "gpu_generation", lambda arch=None: 14)
    monkeypatch.setattr(F, "_read_width", lambda: 2048)
    monkeypatch.setenv("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", "16384")
    monkeypatch.setattr(head, "fits_route", lambda _extra: True)

    full_layer = SimpleNamespace(
        sliding=False,
        cfg={"num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128},
    )
    kv = SimpleNamespace(offset=1024, keys=mx.zeros((1, 8, 2048, 128), mx.bfloat16))

    # Case 1: explicit sub-tile max_keys=16 (< TILE_KEYS=32) must NOT bump 16 -> 32.
    monkeypatch.delenv(F.WORK_BUDGET_ENV, raising=False)
    monkeypatch.setenv(F.KEY_SPLIT_ENV, "16")
    assert (
        F.split_budget_decline(512, 1024, 0, launch_form="simd", architecture="applegpu_g14s")
        == "split_sub_tile_max_keys"
    )
    with pytest.raises(ValueError, match="minimum 32-key tile"):
        F.key_split_plan(512, 1024, 0, launch_form="simd", architecture="applegpu_g14s")
    assert F._select(full_layer, kv, 128, mx.bfloat16, heads=24) == "split_sub_tile_max_keys"
    assert F.select_call(1024, rows=128, window=0, heads=24) == "split_sub_tile_max_keys"

    # Case 2: 128 query rows with max_work=1024 -> single 32-key tile is 4096 > 1024.
    monkeypatch.delenv(F.KEY_SPLIT_ENV, raising=False)
    monkeypatch.setenv(F.WORK_BUDGET_ENV, "1024")
    assert (
        F.split_budget_decline(128, 256, 0, launch_form="simd", architecture="applegpu_g14s")
        == "split_work_budget"
    )
    with pytest.raises(ValueError, match="exceeding work_budget=1024"):
        F.key_split_plan(128, 256, 0, launch_form="simd", architecture="applegpu_g14s")
    assert F._select(full_layer, kv, 128, mx.bfloat16, heads=24) == "split_work_budget"
    assert F.select_call(256, rows=128, window=0, heads=24) == "split_work_budget"

    # A tiny unsplit call whose rows * keys <= 1024 (128 * 8 = 1024) still fits cleanly.
    assert (
        F.key_split_plan(128, 8, 0, launch_form="simd", architecture="applegpu_g14s")
        == [(0, 1)]
    )


def test_visit_handover_policy_flushes_synchronously_on_m1_m2_only(monkeypatch):
    monkeypatch.delenv(PR.SYNC_ENV, raising=False)

    # Small decode / verify batches never hand over inside forward.
    assert PR.visit_handover_policy(1, architecture="applegpu_g14s", is_tensor=False) == (0, False)
    assert PR.visit_handover_policy(32, architecture="applegpu_g14s", is_tensor=False) == (0, False)

    # M5+ preserves existing async HAND_OVER_VISITS behavior unchanged.
    assert PR.visit_handover_policy(512, architecture="applegpu_g17s", is_tensor=True) == (
        PR.HAND_OVER_VISITS,
        False,
    )
    assert PR.visit_handover_policy(2048, architecture="applegpu_g17s", is_tensor=True) == (
        PR.HAND_OVER_VISITS,
        False,
    )

    # M1/M2 flushes synchronously every 2 visits at <=512 rows and every visit at >=1024 rows.
    assert PR.visit_handover_policy(512, architecture="applegpu_g14s", is_tensor=False) == (2, True)
    assert PR.visit_handover_policy(2048, architecture="applegpu_g13s", is_tensor=False) == (1, True)

    # Unrecognized non-tensor GPU fails closed to conservative M1/M2 sync flushes.
    assert PR.visit_handover_policy(512, architecture="unknown", is_tensor=False) == (2, True)
    assert PR.visit_handover_policy(2048, architecture="unknown", is_tensor=False) == (1, True)

    # M3/M4 keeps async handover (tighter at >=1024 rows) when async is enabled.
    assert PR.visit_handover_policy(512, architecture="applegpu_g16s", is_tensor=False) == (
        PR.HAND_OVER_VISITS,
        False,
    )
    assert PR.visit_handover_policy(2048, architecture="applegpu_g16s", is_tensor=False) == (2, False)

    # Explicit MTPLX_INKLING_PROMPT_SYNC=1 is honored on EVERY GPU including M1/M2.
    monkeypatch.setenv(PR.SYNC_ENV, "1")
    assert PR.visit_handover_policy(2048, architecture="applegpu_g17s", is_tensor=True) == (0, False)
    assert PR.visit_handover_policy(512, architecture="applegpu_g14s", is_tensor=False) == (0, False)
    assert PR.visit_handover_policy(2048, architecture="applegpu_g13s", is_tensor=False) == (0, False)
    assert PR.visit_handover_policy(2048, architecture="unknown", is_tensor=False) == (0, False)
    assert PR.visit_handover_policy(2048, architecture="applegpu_g16s", is_tensor=False) == (0, False)


# ---- Online-softmax merge math & CPU kernel simulation ---------------------


def _cpu_partial_slice(q, k, v, prof, sink, window, t_lo, t_hi, include_sink):
    """Exact CPU reference for one key-tile slice [t_lo, t_hi) matching _SOURCE_SIMD_PARTIAL."""
    _, heads, rows, dim = q.shape
    kv_heads, keys = k.shape[1], k.shape[2]
    group = heads // kv_heads
    extent = prof.shape[3]
    hist = keys - rows
    log2e = 1.4426950408889634
    scale_log2 = (dim**-0.5) * log2e

    t_end_all = (keys - 1) // 32 + 1
    t_begin = max(0, t_lo)
    t_end = min(t_end_all, t_hi)
    key_lo = t_begin * 32
    key_hi = min(keys, t_end * 32)

    q_f = q.astype(mx.float32)
    k_rep = mx.repeat(k.astype(mx.float32), group, axis=1)
    v_rep = mx.repeat(v.astype(mx.float32), group, axis=1)
    prof_f = prof.astype(mx.float32).transpose(0, 2, 1, 3) * log2e  # (1, heads, rows, extent)
    sink_log2 = sink.astype(mx.float32).transpose(0, 2, 1) * log2e  # (1, heads, rows)

    if key_lo < key_hi:
        k_sl = k_rep[:, :, key_lo:key_hi, :]
        v_sl = v_rep[:, :, key_lo:key_hi, :]
        scores = (q_f @ k_sl.transpose(0, 1, 3, 2)) * scale_log2
        pos = hist + mx.arange(rows)[:, None]
        d = pos - mx.arange(key_lo, key_hi)[None, :]
        bias = mx.take_along_axis(
            prof_f,
            mx.broadcast_to(mx.clip(d, 0, extent - 1)[None, None], (1, heads, rows, key_hi - key_lo)),
            axis=-1,
        )
        bias = mx.where(d >= extent, 0.0, bias)
        seen = (d >= 0) if not window else ((d >= 0) & (d < window))
        logits = mx.where(seen, scores + bias, -mx.inf)
        row_max = mx.max(logits, axis=-1)
    else:
        logits = None
        v_sl = None
        row_max = mx.full((1, heads, rows), -mx.inf, mx.float32)

    if include_sink:
        part_max = mx.maximum(row_max, sink_log2)
    else:
        part_max = row_max

    finite = mx.isfinite(part_max)
    safe_max = mx.where(finite, part_max, 0.0)
    ln2 = 0.6931471805599453
    if logits is not None:
        weights = mx.where(finite[..., None], mx.exp((logits - safe_max[..., None]) * ln2), 0.0)
        part_sum = weights.sum(axis=-1)
        part_acc = weights @ v_sl
    else:
        part_sum = mx.zeros((1, heads, rows), mx.float32)
        part_acc = mx.zeros((1, heads, rows, dim), mx.float32)

    if include_sink:
        part_sum = part_sum + mx.exp((sink_log2 - safe_max) * ln2)

    return (
        part_acc.transpose(0, 2, 1, 3),
        part_max.transpose(0, 2, 1),
        part_sum.transpose(0, 2, 1),
    )


def test_merge_online_softmax_handles_empty_inf_slices_without_nan():
    dim = 4
    acc_valid = mx.array([[[[2.0, -4.0, 1.0, 0.5]]]], mx.float32)
    max_valid = mx.array([[[3.0]]], mx.float32)
    sum_valid = mx.array([[[2.5]]], mx.float32)

    acc_empty = mx.zeros((1, 1, 1, dim), mx.float32)
    max_empty = mx.array([[[-mx.inf]]], mx.float32)
    sum_empty = mx.array([[[0.0]]], mx.float32)

    for a, b in (
        ((acc_valid, max_valid, sum_valid), (acc_empty, max_empty, sum_empty)),
        ((acc_empty, max_empty, sum_empty), (acc_valid, max_valid, sum_valid)),
    ):
        merged_acc, merged_max, merged_sum = F.merge_online_softmax(*a, *b)
        mx.eval(merged_acc, merged_max, merged_sum)
        assert np.allclose(np.array(merged_acc), np.array(acc_valid))
        assert float(merged_max.item()) == pytest.approx(3.0)
        assert float(merged_sum.item()) == pytest.approx(2.5)

    both_acc, both_max, both_sum = F.merge_online_softmax(
        acc_empty, max_empty, sum_empty, acc_empty, max_empty, sum_empty
    )
    mx.eval(both_acc, both_max, both_sum)
    assert np.all(np.isfinite(np.array(both_acc)))
    assert np.all(np.array(both_acc) == 0.0)
    assert math.isinf(float(both_max.item())) and float(both_max.item()) < 0
    assert float(both_sum.item()) == 0.0


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_multi_slice_online_softmax_matches_unsplit_reference_on_cpu(dtype_name):
    dtype = getattr(mx, dtype_name)
    rng = np.random.default_rng(20261123 + (0 if dtype_name == "float16" else 1))
    rows, keys, heads, kv_heads, dim, extent = 37, 290, 24, 8, 128, 64

    def rand_normed(shape, scale):
        arr = rng.normal(0.0, scale, size=shape).astype(np.float32)
        return mx.array(arr).astype(dtype)

    q = rand_normed((1, heads, rows, dim), 0.3)
    k = rand_normed((1, kv_heads, keys, dim), 0.3)
    v = rand_normed((1, kv_heads, keys, dim), 0.5)
    prof = rand_normed((1, rows, heads, extent), 0.4)
    sink = rand_normed((1, rows, heads), 0.8)

    # Deliberately force 5 slices including an empty slice past t_end_all, causal
    # partial tiles, and profile-extent boundary crossings.
    splits = [(0, 2), (2, 4), (4, 7), (7, 10), (10, 12)]
    acc = run_max = run_sum = None
    for idx, (t_lo, t_hi) in enumerate(splits):
        p_acc, p_max, p_sum = _cpu_partial_slice(
            q, k, v, prof, sink, 0, t_lo, t_hi, include_sink=(idx == 0)
        )
        if acc is None:
            acc, run_max, run_sum = p_acc, p_max, p_sum
        else:
            acc, run_max, run_sum = F.merge_online_softmax(
                acc, run_max, run_sum, p_acc, p_max, p_sum
            )
        mx.eval(acc, run_max, run_sum)

    got_f32 = (acc / run_sum[..., None]).transpose(0, 2, 1, 3)
    got_q = got_f32.astype(dtype).astype(mx.float32)
    ref_f32 = F.reference(q, k, v, prof, sink, 0)
    mx.eval(got_f32, got_q, ref_f32)

    got_np = np.array(got_f32, dtype=np.float64)
    got_q_np = np.array(got_q, dtype=np.float64)
    ref_np = np.array(ref_f32, dtype=np.float64)

    # Independent float64 NumPy reference (unsplit, exact math) cross-check.
    q64 = np.array(q.astype(mx.float32), dtype=np.float64)
    k64 = np.repeat(np.array(k.astype(mx.float32), dtype=np.float64), heads // kv_heads, axis=1)
    v64 = np.repeat(np.array(v.astype(mx.float32), dtype=np.float64), heads // kv_heads, axis=1)
    prof64 = np.array(prof.astype(mx.float32), dtype=np.float64).transpose(0, 2, 1, 3)
    sink64 = np.array(sink.astype(mx.float32), dtype=np.float64).transpose(0, 2, 1)[..., None]
    scores64 = np.matmul(q64, k64.transpose(0, 1, 3, 2)) * (dim**-0.5)
    pos64 = (keys - rows) + np.arange(rows)[:, None]
    d64 = pos64 - np.arange(keys)[None, :]
    bias64 = np.take_along_axis(
        prof64, np.broadcast_to(np.clip(d64, 0, extent - 1)[None, None], (1, heads, rows, keys)), axis=-1
    )
    bias64 = np.where(d64 >= extent, 0.0, bias64)
    logits64 = np.where(d64 >= 0, scores64 + bias64, -np.inf)
    top64 = np.maximum(np.max(logits64, axis=-1, keepdims=True), sink64)
    w64 = np.exp(logits64 - top64)
    denom64 = w64.sum(axis=-1, keepdims=True) + np.exp(sink64 - top64)
    ref64 = np.matmul(w64, v64) / denom64

    assert np.all(np.isfinite(got_np))
    rel_f32 = np.linalg.norm(got_np - ref_np) / np.linalg.norm(ref_np)
    rel_np64 = np.linalg.norm(got_np - ref64) / np.linalg.norm(ref64)
    rel_q = np.linalg.norm(got_q_np - ref64) / np.linalg.norm(ref64)
    assert rel_f32 <= 1e-5
    assert rel_np64 <= 1e-5
    assert rel_q <= (5e-4 if dtype_name == "float16" else 3e-3)


# ---- Kernel source structural check & flash_attention CPU orchestration ----


def test_partial_simd_kernel_source_is_well_formed():
    src = F._SOURCE_SIMD_PARTIAL
    assert src.count("{") == src.count("}")
    assert src.count("(") == src.count(")")
    assert "int(params[2])" in src and "int(params[3])" in src and "int(params[4])" in src
    assert "out_acc" in src and "out_max" in src and "out_sum" in src
    assert "INK_GATE_ROW" not in src and "INK_RESULT" not in src


@pytest.mark.parametrize("gated", [False, True])
def test_flash_attention_routes_split_slices_and_flushes_eval_per_slice(monkeypatch, gated):
    rng = np.random.default_rng(77 if not gated else 88)
    rows, keys, heads, kv_heads, dim, extent = 40, 160, 24, 8, 128, 32
    dtype = mx.float16

    q = mx.array(rng.normal(0.0, 0.3, (1, heads, rows, dim)).astype(np.float32)).astype(dtype)
    k = mx.array(rng.normal(0.0, 0.3, (1, kv_heads, keys, dim)).astype(np.float32)).astype(dtype)
    v = mx.array(rng.normal(0.0, 0.4, (1, kv_heads, keys, dim)).astype(np.float32)).astype(dtype)
    prof = mx.array(rng.normal(0.0, 0.3, (1, rows, heads, extent)).astype(np.float32)).astype(dtype)
    sink = mx.array(rng.normal(0.0, 0.6, (1, rows, heads)).astype(np.float32)).astype(dtype)
    gate = (
        mx.array(rng.normal(0.0, 0.5, (1, rows, heads * dim)).astype(np.float32)).astype(dtype)
        if gated
        else None
    )

    monkeypatch.setattr(F, "form", lambda: "simd")
    monkeypatch.setattr(F, "gpu_generation", lambda arch=None: 14)
    # Trigger splitting past 64 keys at 40 rows: 40 * 160 = 6400 > 2560, slice = 2 tiles (64 keys).
    monkeypatch.setenv(F.WORK_BUDGET_ENV, "2560")
    monkeypatch.setenv(F.KEY_SPLIT_ENV, "64")

    partial_calls: list[tuple[int, int, int]] = []

    def fake_partial_kernel():
        def invoke(*, inputs, template, **_kwargs):
            q_in, k_in, v_in, p_in, s_in, params = inputs
            t_dict = dict(template)
            _, _, t_lo, t_hi, inc_sink = [int(x) for x in params.tolist()]
            partial_calls.append((t_lo, t_hi, inc_sink))
            return _cpu_partial_slice(
                q_in, k_in, v_in, p_in, s_in, t_dict["WINDOW"], t_lo, t_hi, bool(inc_sink)
            )

        return invoke

    eval_calls = {"count": 0}
    real_eval = mx.eval

    def counting_eval(*args, **kwargs):
        eval_calls["count"] += 1
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(F, "_kernel_simd_partial", fake_partial_kernel)
    monkeypatch.setattr(
        F,
        "_kernel_simd",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should take split path")),
    )
    monkeypatch.setattr(mx, "eval", counting_eval)

    got = F.flash_attention(q, k, v, prof, sink, 0, gate=gate)
    real_eval(got)

    assert partial_calls == [(0, 2, 1), (2, 4, 0), (4, 5, 0)]
    assert eval_calls["count"] >= len(partial_calls)

    ref = F.reference(q, k, v, prof, sink, 0)
    if gated:
        expected = (
            ref.transpose(0, 2, 1, 3).reshape(1, rows, heads * dim)
            * mx.sigmoid(gate.astype(mx.float32))
        ).astype(dtype)
        assert got.shape == (1, rows, heads * dim)
    else:
        expected = ref.astype(dtype)
        assert got.shape == (1, heads, rows, dim)
    real_eval(expected)

    got_np = np.array(got.astype(mx.float32), dtype=np.float64)
    exp_np = np.array(expected.astype(mx.float32), dtype=np.float64)
    rel = np.linalg.norm(got_np - exp_np) / np.linalg.norm(exp_np)
    assert rel <= 5e-4


def test_flash_attention_tensor_form_never_routes_to_split_kernel(monkeypatch):
    monkeypatch.setattr(F, "form", lambda: "tensor")
    called: list[str] = []

    def fake_tensor_kernel(gated=False):
        def invoke(*, output_shapes, output_dtypes, **_kwargs):
            called.append(f"tensor:{gated}")
            return (mx.zeros(output_shapes[0], output_dtypes[0]),)

        return invoke

    monkeypatch.setattr(F, "_kernel", fake_tensor_kernel)
    monkeypatch.setattr(
        F,
        "_kernel_simd_partial",
        lambda: (_ for _ in ()).throw(AssertionError("tensor form must never split")),
    )

    rows, keys, heads, kv_heads, dim = 64, 128, 24, 8, 128
    q = mx.zeros((1, heads, rows, dim), mx.bfloat16)
    k = mx.zeros((1, kv_heads, keys, dim), mx.bfloat16)
    v = mx.zeros((1, kv_heads, keys, dim), mx.bfloat16)
    prof = mx.zeros((1, rows, heads, 16), mx.bfloat16)
    sink = mx.zeros((1, rows, heads), mx.bfloat16)

    out = F.flash_attention(q, k, v, prof, sink, 0)
    assert called == ["tensor:False"]
    assert out.shape == (1, heads, rows, dim)


def test_model_forward_flushes_sync_on_m1_m2_and_async_on_m5(monkeypatch):
    from types import SimpleNamespace

    from mtplx.models.inkling import model as inkling_model

    fake = SimpleNamespace(
        start=99,
        end=99,
        visit_order=[0, 1, 2, 3, 4],
        eps=1e-6,
        config={"attn_res_normalize_values": False},
        final_query=mx.zeros((1, 1, 8), mx.float32),
        final_norm=mx.ones((8,), mx.float32),
        layers=[lambda x, *_a, **_kw: x + 1.0 for _ in range(5)],
    )

    monkeypatch.setattr(
        inkling_model,
        "depth_reader",
        lambda *_a: (lambda _c, cur, *_r: cur[..., None, :]),
    )

    calls: list[str] = []
    real_eval = mx.eval
    real_async_eval = mx.async_eval

    def rec_eval(*args, **kwargs):
        calls.append("eval")
        return real_eval(*args, **kwargs)

    def rec_async(*args, **kwargs):
        calls.append("async_eval")
        return real_async_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", rec_eval)
    monkeypatch.setattr(mx, "async_eval", rec_async)

    cache = [None] * (2 * len(fake.visit_order))
    emb = mx.zeros((1, 512, 8), mx.float16)

    # M2 Max (g14s, 512 rows): handover every 2 visits synchronously (visits 2 & 4).
    monkeypatch.setattr(
        inkling_model,
        "visit_handover_policy",
        lambda rows: PR.visit_handover_policy(rows, architecture="applegpu_g14s", is_tensor=False),
    )
    calls.clear()
    inkling_model.Model.forward(fake, None, cache, embeddings=emb)
    assert calls == ["eval", "eval"]

    # M5 Max (g17s, 512 rows): handover every 4 visits asynchronously (visit 4).
    monkeypatch.setattr(
        inkling_model,
        "visit_handover_policy",
        lambda rows: PR.visit_handover_policy(rows, architecture="applegpu_g17s", is_tensor=True),
    )
    calls.clear()
    inkling_model.Model.forward(fake, None, cache, embeddings=emb)
    assert calls == ["async_eval"]


# ---- First-use partial-kernel warm-up & split scratch pricing --------------


def test_flash_first_use_warms_and_proves_simd_partial_kernel(monkeypatch):
    from mtplx.models.inkling import attention as A

    monkeypatch.setattr(F, "form", lambda: "simd")
    monkeypatch.setattr(A, "_flash_checks", {})

    unsplit_calls = []
    partial_calls = []

    def fake_flash(q, k, v, prof, sink, w, *, key_splits=None, **_kw):
        if key_splits is not None and len(key_splits) > 1:
            partial_calls.append((w, list(key_splits)))
            return F.reference(q, k, v, prof, sink, w).astype(q.dtype)
        unsplit_calls.append(w)
        return F.reference(q, k, v, prof, sink, w).astype(q.dtype)

    monkeypatch.setattr(F, "flash_attention", fake_flash)

    # Window visit only checks unsplit; full-attention SIMD visit also proves split partial path.
    assert A._flash_first_use(mx.bfloat16, True) is None
    assert unsplit_calls == [1024]
    assert partial_calls == []

    assert A._flash_first_use(mx.bfloat16, False) is None
    assert unsplit_calls == [1024, 0]
    assert len(partial_calls) == 1
    assert partial_calls[0][0] == 0 and len(partial_calls[0][1]) >= 2

    # If the split partial kernel raises a Metal compile error, first-use fails and caches it.
    monkeypatch.setattr(A, "_flash_checks", {})

    def failing_split_flash(q, k, v, prof, sink, w, *, key_splits=None, **_kw):
        if key_splits is not None and len(key_splits) > 1:
            raise RuntimeError("synthetic partial kernel compile error")
        return F.reference(q, k, v, prof, sink, w).astype(q.dtype)

    monkeypatch.setattr(F, "flash_attention", failing_split_flash)
    assert A._flash_first_use(mx.bfloat16, False) == "first_use_error"
    assert A._flash_checks[(str(mx.bfloat16), False, "simd")] == "first_use_error"

    # If the split partial kernel returns bad numbers, first-use rejects it.
    monkeypatch.setattr(A, "_flash_checks", {})

    def bad_split_flash(q, k, v, prof, sink, w, *, key_splits=None, **_kw):
        ref = F.reference(q, k, v, prof, sink, w).astype(q.dtype)
        if key_splits is not None and len(key_splits) > 1:
            return mx.zeros_like(ref)
        return ref

    monkeypatch.setattr(F, "flash_attention", bad_split_flash)
    assert A._flash_first_use(mx.bfloat16, False) == "first_use_split_numbers"


def test_split_partial_scratch_bytes_and_conditional_memory_gates(monkeypatch):
    from types import SimpleNamespace

    from mtplx.models.inkling import attention as A
    from mtplx.models.inkling import head

    # 2 * 2048 * 24 * (128 + 2) * 4 = 51,118,080 bytes = 48.75 MiB.
    expected_2048 = 2 * 2048 * 24 * (128 + 2) * 4
    assert expected_2048 == 51_118_080
    assert F.split_partial_scratch_bytes(2048) == expected_2048
    assert F.split_partial_scratch_bytes(2048, heads=24) == expected_2048
    assert F.split_partial_scratch_bytes(512, heads=24) == expected_2048 // 4

    monkeypatch.delenv(F.KEY_SPLIT_ENV, raising=False)
    monkeypatch.delenv(F.WORK_BUDGET_ENV, raising=False)
    monkeypatch.setenv("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", "30000")
    monkeypatch.setattr(F, "gpu_generation", lambda arch=None: 14)
    monkeypatch.setattr(F, "_read_width", lambda: 2048)

    asked_extra: list[int] = []

    def record_fits(extra):
        asked_extra.append(int(extra))
        return True

    monkeypatch.setattr(head, "fits_route", record_fits)

    # 1) Stage gate (_select): charges split_partial_scratch_bytes on SIMD full split, not on tensor/window.
    full_layer = SimpleNamespace(
        sliding=False,
        cfg={"num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128},
    )
    window_layer = SimpleNamespace(
        sliding=True,
        cfg={"num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128},
    )
    kv = SimpleNamespace(offset=27952, keys=mx.zeros((1, 8, 30208, 128), mx.bfloat16))

    monkeypatch.setattr(F, "form", lambda: "simd")
    asked_extra.clear()
    assert F._select(full_layer, kv, 2048, mx.bfloat16, heads=24) is None
    assert asked_extra == [F.EXTRA_PEAK_BYTES + expected_2048]

    asked_extra.clear()
    assert F._select(window_layer, kv, 2048, mx.bfloat16, heads=24) is None
    assert asked_extra == [F.EXTRA_PEAK_BYTES]

    monkeypatch.setattr(F, "form", lambda: "tensor")
    asked_extra.clear()
    assert F._select(full_layer, kv, 2048, mx.bfloat16, heads=24) is None
    assert asked_extra == [F.EXTRA_PEAK_BYTES]

    # 2) Direct attention gate (select_call & _flash_route): charges conditionally on split only.
    monkeypatch.setattr(F, "form", lambda: "simd")
    asked_extra.clear()
    assert F.select_call(30000, rows=2048, window=0, heads=24) is None
    assert asked_extra == [F.EXTRA_PEAK_BYTES + expected_2048]

    asked_extra.clear()
    assert F.select_call(30000, rows=2048, window=1024, heads=24) is None
    assert asked_extra == [F.EXTRA_PEAK_BYTES]

    # Unsplit SIMD call (512 x 4096 <= 4M, <= 8192 keys): no split scratch charged.
    asked_extra.clear()
    assert F.select_call(4096, rows=512, window=0, heads=24) is None
    assert asked_extra == [F.EXTRA_PEAK_BYTES]

    # Tight budget that fits EXTRA_PEAK_BYTES but NOT EXTRA_PEAK_BYTES + split_partial_scratch_bytes
    # must decline with "memory" through _flash_route.
    monkeypatch.setattr(head, "fits_route", lambda extra: extra <= F.EXTRA_PEAK_BYTES + 1024)
    assert F.select_call(30000, rows=2048, window=0, heads=24) == "memory"
    assert F.select_call(30000, rows=2048, window=1024, heads=24) is None

    # Verify _flash_route passes rows/window/heads into select_call.
    seen_select: list[tuple] = []
    monkeypatch.setattr(F, "decline", lambda *_a: None)
    monkeypatch.setattr(
        F,
        "select_call",
        lambda keys, *, rows=None, window=0, heads=24: (
            seen_select.append((keys, rows, window, heads)) or "memory"
        ),
    )
    dummy_q = SimpleNamespace(shape=(1, 24, 2048, 128), dtype=mx.bfloat16)
    dummy_k = SimpleNamespace(shape=(1, 8, 30000, 128), dtype=mx.bfloat16)
    assert A._flash_route((dummy_q, dummy_k, dummy_k, None, None), 0) is None
    assert seen_select == [(30000, 2048, 0, 24)]


def test_flash_first_use_and_explicit_splits_respect_tight_watchdog_budget(monkeypatch):
    """With MTPLX_INKLING_FLASH_MAX_KEYS_PER_DISPATCH=64 and
    MTPLX_INKLING_FLASH_WORK_BUDGET=12800, every dispatched slice during
    _flash_first_use AND explicit key_splits calls must stay within both caps."""
    from mtplx.models.inkling import attention as A

    monkeypatch.setenv(F.KEY_SPLIT_ENV, "64")
    monkeypatch.setenv(F.WORK_BUDGET_ENV, "12800")
    monkeypatch.setattr(F, "form", lambda: "simd")
    monkeypatch.setattr(F, "gpu_generation", lambda arch=None: 14)
    monkeypatch.setattr(A, "_flash_checks", {})

    dispatched: list[tuple[int, int, int, int]] = []  # (rows, keys, t_lo, t_hi)

    def cpu_fake_partial_kernel():
        def launch(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            q, k, v, prof, sink, meta = inputs
            rows_i, keys_i, t_lo, t_hi, include_sink = [int(x) for x in meta.tolist()]
            window = dict(template)["WINDOW"]
            dispatched.append((rows_i, keys_i, t_lo, t_hi))
            return _cpu_partial_slice(q, k, v, prof, sink, window, t_lo, t_hi, include_sink)

        return launch

    monkeypatch.setattr(F, "_kernel_simd_partial", cpu_fake_partial_kernel)
    monkeypatch.setattr(
        F,
        "_kernel_simd",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("unsplit _kernel_simd must not run when budget requires splitting")
        ),
    )

    reason = A._flash_first_use(mx.bfloat16, False)
    assert reason is None
    assert dispatched, "must have dispatched split partial slices during first-use warm-up"

    saw_small_3slice = False
    for rows_i, keys_i, t_lo, t_hi in dispatched:
        slice_keys = (t_hi - t_lo) * F.TILE_KEYS
        assert slice_keys <= 64, (
            f"dispatch ({t_lo}, {t_hi}) has {slice_keys} keys > max_keys=64"
        )
        assert rows_i * slice_keys <= 12800, (
            f"dispatch rows={rows_i} * {slice_keys} = {rows_i * slice_keys} > work_budget=12800"
        )
        if rows_i == 64 and keys_i == 88:
            saw_small_3slice = True
    assert saw_small_3slice, "first-use must run the bounded 3-slice split warm-up"

    # Even an explicit oversized key_splits=[(0, 35), (35, 66), (66, 71)] passed
    # directly to flash_attention must be subdivided to respect max_keys=64 & work_budget=12800.
    bounded = F._enforce_explicit_key_splits(
        200, 2248, 0, [(0, 35), (35, 66), (66, 71)], launch_form="simd", architecture="applegpu_g14s"
    )
    assert bounded[0][0] == 0 and bounded[-1][1] == 71
    for prev_s, next_s in zip(bounded, bounded[1:]):
        assert prev_s[1] == next_s[0]
    for t_lo, t_hi in bounded:
        slice_keys = (t_hi - t_lo) * F.TILE_KEYS
        assert slice_keys <= 64
        assert 200 * slice_keys <= 12800


def test_prove_at_load_checks_both_window_and_full_even_when_window_fails(monkeypatch):
    from mtplx.models.inkling import attention as A

    seen: list[bool] = []
    monkeypatch.setattr(F, "tensor_units", lambda: False)
    monkeypatch.setattr(F, "runs_here", lambda: True)
    monkeypatch.setattr(
        A,
        "_flash_first_use",
        lambda _dtype, window: (seen.append(bool(window)), "failed" if window else None)[1],
    )
    assert F.prove_at_load() is False
    assert seen == [True, False]
