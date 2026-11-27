"""Offline Metal compile, CPU parity, and GPU parity tests for Inkling batched fast verify.

Covers:
1. Offline Metal 3.1 syntax & typecheck compilation of EVERY custom shader in
   ``mtplx/models/inkling/fast/batch_kernels.py`` via
   ``xcrun -sdk macosx metal -std=metal3.1 -fsyntax-only`` (zero errors, zero warnings).
2. Pure-CPU parity tests (``MLX_DEFAULT_DEVICE=cpu``):
   - Fast per-row KV ring/bank cursors: ``ensure_fast_batch_kv``, ``commit_fast_batch_kv``,
     ``filter_inkling_batch_cache``, ``extend_inkling_batch_cache``, ``extract_inkling_batch_cache``,
     and ``materialize_batch_kv_cache`` across sliding-window wrap and ragged commits.
   - ``batch_short_conv``, ``batch_heads``, ``batch_rel_attend``, ``batch_rollback_conv``.
   - Full multi-round ``batch_verify_step`` + ``batch_commit_step`` parity vs stock
     ``verify_batch`` + ``commit_batch`` and serial ``B=1`` for ``B=1, 2, 4``.
   - End-to-end ``generate_batch`` and ``InklingMTPBatchService`` under
     ``MTPLX_INKLING_BATCH_FAST_VERIFY=force`` and rollback ``=0``, solo ``B=1`` untouched,
     and single-sync-per-round verification.
   - ``Drafter.propose_batch`` using SLC Q8 ``fold_packed`` (never materializing dense
     ``self.fold``) and joined QKV projection in ``DraftBlock.attend``.
3. GPU parity tests (skipped automatically under ``MLX_DEFAULT_DEVICE=cpu``) comparing
   all compiled Metal kernels and full ``batch_verify_step`` against stock ``model(...)``.
"""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
)

from mtplx.engine.site import ReplaySite
from mtplx.models.inkling import batch_generation as bg
from mtplx.models.inkling.batch_generation import (
    InklingBatchRequest,
    InklingMTPBatchService,
    generate_batch,
)
from mtplx.models.inkling.cache import (
    WindowCache,
    commit_fast_batch_kv,
    ensure_fast_batch_kv,
    extend_inkling_batch_cache,
    extract_inkling_batch_cache,
    filter_inkling_batch_cache,
    is_fast_batch_kv,
    materialize_batch_kv_cache,
    merge_inkling_caches,
    rollback_batch_conv_tape,
)
from mtplx.models.inkling.draft import Drafter
from mtplx.models.inkling.fast import batch_kernels as bk
from mtplx.models.inkling.fast.batch_kernels import (
    BATCH_FAST_VERIFY_ENV,
    BATCH_NATIVE_REPLAY_ENV,
    BATCH_VERIFY_SITE_NAME,
    all_metal_shaders,
    batch_commit_step,
    batch_fast_verify_enabled,
    batch_heads,
    batch_markov_fold_q8_add,
    batch_markov_rnn_step,
    batch_native_replay_enabled,
    batch_rel_attend,
    batch_rollback_conv,
    batch_rollback_conv_pair,
    batch_short_conv,
    batch_verify_program_key,
    batch_verify_site,
    batch_verify_step,
    flatten_batch_verify_outputs,
    prepare_batch_verify_inputs,
    unflatten_batch_verify_outputs,
)
from mtplx.models.inkling.model import (
    Model,
    _batched_attention,
    clip_heads,
    norm,
    temporal_order_kv,
)
from mtplx.models.inkling.precision import AffineWeight
from mtplx.sampling import SamplerConfig
from tests.engine.site_fakes import FakeEngine
from tests.test_inkling_ar_batch import _tiny_inkling_model
from tests.test_inkling_mtp_batch import _serial_greedy_tokens, _tiny_drafter, _tiny_runtime

_ON_METAL_GPU = (
    os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() != "cpu"
    and mx.default_device() == mx.gpu
    and mx.metal.is_available()
)


def _cpu_device_guard():
    return mx.default_device()


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 Compile Verification (No GPU Execution Required)
# ---------------------------------------------------------------------------


def test_all_batch_metal_shaders_compile_offline_metal31():
    """Every Metal shader in ``batch_kernels.py`` must compile cleanly under
    ``xcrun -sdk macosx metal -std=metal3.1`` (syntax check AND offline AIR codegen)
    with zero errors or warnings."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available on this host")
    shaders = all_metal_shaders()
    assert len(shaders) >= 10
    with tempfile.TemporaryDirectory() as td:
        for name, source in shaders:
            path = Path(td) / f"{name}.metal"
            air_path = Path(td) / f"{name}.air"
            path.write_text(source)
            for cmd in (
                ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fsyntax-only", str(path)],
                ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-c", str(path), "-o", str(air_path)],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"Metal compile failed for {name}:\n{proc.stderr}"
                assert proc.stderr.strip() == "", f"Metal compile warnings for {name}:\n{proc.stderr}"
            assert air_path.is_file() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 2. Pure-CPU Unit & Orchestration Parity Tests
# ---------------------------------------------------------------------------


def test_fast_batch_kv_cursors_commit_filter_extend_extract_materialize():
    """Fast per-row KV ring/bank cursors match solo ``WindowCache`` and ``KVCache``
    bit-for-bit across ragged commits, ring wraps, filter, extend, extract, and materialize."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        B, H, D = 4, 2, 4
        max_size = 6
        init_lens = [3, 6, 5, 2]

        solo_full = [KVCache() for _ in range(B)]
        solo_rot = [WindowCache(max_size=max_size) for _ in range(B)]
        for b, L in enumerate(init_lens):
            for t in range(L):
                val = float(b * 100 + t)
                k = mx.full((1, H, 1, D), val, dtype=mx.float32)
                v = k + 1000.0
                solo_full[b].update_and_fetch(k, v)
                solo_rot[b].update_and_fetch(k, v)

        batch_full = BatchKVCache.merge(solo_full)
        batch_rot = BatchRotatingKVCache.merge(solo_rot)
        ensure_fast_batch_kv(batch_full, B, H, D, mx.float32)
        ensure_fast_batch_kv(batch_rot, B, H, D, mx.float32)
        assert is_fast_batch_kv(batch_full)
        assert is_fast_batch_kv(batch_rot)

        rounds = [
            (4, [1, 4, 2, 3]),
            (4, [4, 1, 3, 2]),
            (4, [2, 3, 1, 4]),
        ]
        step_base = 10
        for total, kept in rounds:
            k_blk = mx.stack(
                [
                    mx.full((H, total, D), float(b * 100 + step_base), dtype=mx.float32)
                    + mx.arange(total, dtype=mx.float32)[None, :, None]
                    for b in range(B)
                ],
                axis=0,
            )
            v_blk = k_blk + 1000.0
            sc: dict = {}
            commit_fast_batch_kv(batch_full, k_blk, v_blk, kept, scatter_cache=sc, bank_step=8)
            commit_fast_batch_kv(batch_rot, k_blk, v_blk, kept, scatter_cache=sc)
            for b in range(B):
                for t in range(kept[b]):
                    solo_full[b].update_and_fetch(
                        k_blk[b : b + 1, :, t : t + 1], v_blk[b : b + 1, :, t : t + 1]
                    )
                    solo_rot[b].update_and_fetch(
                        k_blk[b : b + 1, :, t : t + 1], v_blk[b : b + 1, :, t : t + 1]
                    )
            for b in range(B):
                ef, er = extract_inkling_batch_cache([batch_full, batch_rot], b)
                assert ef.offset == solo_full[b].offset
                assert mx.array_equal(ef.state[0], solo_full[b].state[0]).item()
                assert mx.array_equal(ef.state[1], solo_full[b].state[1]).item()
                assert isinstance(er, WindowCache)
                assert er.offset == solo_rot[b].offset
                sk, sv = temporal_order_kv(solo_rot[b])
                ek, ev = temporal_order_kv(er)
                assert mx.array_equal(ek, sk).item()
                assert mx.array_equal(ev, sv).item()
            step_base += 10

        # Filter out rows 1 and 3 -> keep [0, 2]
        filter_inkling_batch_cache([batch_full, batch_rot], [0, 2])
        assert is_fast_batch_kv(batch_full) and is_fast_batch_kv(batch_rot)

        # Dynamically extend with a fresh standard solo cache (row 4).
        new_full = KVCache()
        new_rot = WindowCache(max_size=max_size)
        for t in range(4):
            k = mx.full((1, H, 1, D), float(900 + t), dtype=mx.float32)
            v = k + 1000.0
            new_full.update_and_fetch(k, v)
            new_rot.update_and_fetch(k, v)
        new_batch = merge_inkling_caches([[new_full, new_rot]])
        extend_inkling_batch_cache([batch_full, batch_rot], new_batch)

        expected_full = [solo_full[0], solo_full[2], new_full]
        expected_rot = [solo_rot[0], solo_rot[2], new_rot]
        for b in range(3):
            ef, er = extract_inkling_batch_cache([batch_full, batch_rot], b)
            assert ef.offset == expected_full[b].offset
            assert mx.array_equal(ef.state[0], expected_full[b].state[0]).item()
            sk, sv = temporal_order_kv(expected_rot[b])
            ek, ev = temporal_order_kv(er)
            assert mx.array_equal(ek, sk).item()
            assert mx.array_equal(ev, sv).item()

        # Materialize back to standard right-aligned caches and re-verify extraction.
        materialize_batch_kv_cache(batch_full)
        materialize_batch_kv_cache(batch_rot)
        assert not is_fast_batch_kv(batch_full) and not is_fast_batch_kv(batch_rot)
        for b in range(3):
            ef, er = extract_inkling_batch_cache([batch_full, batch_rot], b)
            assert ef.offset == expected_full[b].offset
            assert mx.array_equal(ef.state[0], expected_full[b].state[0]).item()
            sk, sv = temporal_order_kv(expected_rot[b])
            ek, ev = temporal_order_kv(er)
            assert mx.array_equal(ek, sk).item()
            assert mx.array_equal(ev, sv).item()
    finally:
        mx.set_default_device(prev_dev)


def test_batch_short_conv_heads_rel_attend_and_rollback_cpu():
    """CPU wrapper parity for ``batch_short_conv``, ``batch_heads``, ``batch_rel_attend``,
    and ``batch_rollback_conv``."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.float32, seed=109)
        keys = iter(mx.random.split(mx.random.key(111), 64))
        B, W = 4, 4

        # 1. Static + dynamic short_conv parity vs model.Convolution
        for layer_idx, slot in ((0, 0), (2, 0), (0, 2)):
            layer = model.layers[layer_idx]
            conv = layer.convs[slot]
            C = int(conv.weight.shape[1])
            x = mx.random.normal((B, W, C), key=next(keys))
            prev = mx.random.normal((B, conv.size - 1, C), key=next(keys))
            drive = mx.random.normal((B, W, int(layer.q.shape[1])), key=next(keys)) if conv.dynamic is not None else None
            change = None if drive is None else (drive @ conv.dynamic.T)
            add = mx.random.normal((B, W, C), key=next(keys)) if slot == 2 else None
            out_dt = mx.float32 if slot == 2 else None

            ref_cache = ArraysCache(4)
            ref_cache[slot] = prev
            ref_tape: dict = {}
            ref_out = conv(x, ref_cache, slot, drive=drive, tape=ref_tape, add=add, out_dtype=out_dt)

            got_out, got_tail, got_tape = batch_short_conv(
                x, prev, conv.weight, change, add=add, out_dtype=out_dt,
                write_tail=True, write_tape=True, use_metal=False,
            )
            assert mx.max(mx.abs(got_out - ref_out)).item() < 1e-5
            assert mx.array_equal(got_tail, ref_cache[slot]).item()
            assert mx.array_equal(got_tape, ref_tape[slot]).item()

        # 2. batch_heads parity vs Layer clip_heads + value norm + per-batch global tau
        from mtplx.models.inkling.model import clip_heads, norm as model_norm

        for layer_idx in (0, 2):  # sliding + global
            layer = model.layers[layer_idx]
            qh, hd = int(layer.q_scale.shape[0]), int(layer.q_scale.shape[1])
            rd = int(layer.r_scale.shape[1])
            kh = int(layer.convs[0].weight.shape[1]) // hd
            ql = mx.random.normal((B, W, qh * hd), key=next(keys)) * 2.0
            rl = mx.random.normal((B, W, qh * rd), key=next(keys)) * 2.0
            kc = mx.random.normal((B, W, kh * hd), key=next(keys)) * 2.0
            vc = mx.random.normal((B, W, kh * hd), key=next(keys)) * 2.0
            offs = [0, 3, 19, 100]
            got_q, got_r, got_k, got_v = batch_heads(layer, ql, rl, kc, vc, mx.array(offs, mx.int32), use_metal=False)
            ref_q = clip_heads(ql.reshape(B, W, qh, hd), layer.cfg["qk_l2_clip_threshold"], layer.q_scale)
            ref_r = clip_heads(rl.reshape(B, W, qh, rd), layer.cfg["rel_l2_clip_threshold"], layer.r_scale)
            ref_k = clip_heads(kc.reshape(B, W, kh, hd), layer.cfg["qk_l2_clip_threshold"])
            ref_v = model_norm(vc.reshape(B, W, kh, hd), None, layer.eps) if layer.cfg["use_value_norm_no_gamma"] else vc.reshape(B, W, kh, hd)
            if not layer.sliding:
                pos = mx.arange(W, dtype=mx.int32)[None, :] + mx.array(offs, mx.int32)[:, None] + 1
                tau = 1 + layer.cfg["log_scaling_alpha"] * mx.log(mx.maximum(pos / layer.cfg["log_scaling_n_floor"], 1))
                ref_q = ref_q * tau[:, :, None, None]
                ref_r = ref_r * tau[:, :, None, None]
            assert mx.max(mx.abs(got_q - ref_q)).item() < 1e-5
            assert mx.max(mx.abs(got_r - ref_r)).item() < 1e-5
            assert mx.max(mx.abs(got_k - ref_k.transpose(0, 2, 1, 3))).item() < 1e-5
            assert mx.max(mx.abs(got_v - ref_v.transpose(0, 2, 1, 3))).item() < 1e-5

        # 3. batch_rollback_conv parity vs rollback_batch_conv_tape
        kept = [1, 4, 2, 3]
        widths = [32, 32, 64, 64]
        prevs = [mx.random.normal((B, 3, w), key=next(keys)) for w in widths]
        taps = tuple(mx.random.normal((B, W, w), key=next(keys)) for w in widths)
        got_tails = batch_rollback_conv(prevs, taps, mx.array(kept, mx.int32), 3, use_metal=False)
        ref_conv = ArraysCache(4)
        tape_dict = {s: mx.concatenate([prevs[s], taps[s]], axis=1) for s in range(4)}
        rollback_batch_conv_tape(ref_conv, tape_dict, kept, W)
        for s in range(4):
            assert mx.array_equal(got_tails[s], ref_conv[s]).item()

        # 3. batch_rel_attend parity vs _batched_attention + sigmoid(gate)
        QH, KH, HD, EXT, WIN = 4, 2, 16, 16, 6
        q = mx.random.normal((B, W, QH, HD), key=next(keys))
        kr = mx.random.normal((B, KH, W, HD), key=next(keys))
        vr = mx.random.normal((B, KH, W, HD), key=next(keys))
        prof = mx.random.normal((B, W, QH, EXT), key=next(keys)) * 0.2
        sink = mx.random.normal((B, W, QH), key=next(keys)) * 0.5
        gate = mx.random.normal((B, W, QH * HD), key=next(keys))

        # Test both sliding (rotated ring + ragged counts) and global (ragged bank).
        for win in (WIN, 0):
            solo_kvs = [WindowCache(max_size=WIN) if win else KVCache() for _ in range(B)]
            for b, L in enumerate([0, 3, 7, 5]):
                for t in range(L):
                    k1 = mx.random.normal((1, KH, 1, HD), key=mx.random.key(500 + b * 20 + t))
                    v1 = mx.random.normal((1, KH, 1, HD), key=mx.random.key(700 + b * 20 + t))
                    solo_kvs[b].update_and_fetch(k1, v1)
            bkv_fast = (BatchRotatingKVCache if win else BatchKVCache).merge(solo_kvs)
            bkv_ref = (BatchRotatingKVCache if win else BatchKVCache).merge(solo_kvs)

            hs, hc, _ = ensure_fast_batch_kv(bkv_fast, B, KH, HD, mx.float32)
            got_hg = batch_rel_attend(
                q, bkv_fast.keys, bkv_fast.values, kr, vr, prof, sink, gate,
                hs, hc, window=win, use_metal=False,
            )
            k_all, v_all = bkv_ref.update_and_fetch(kr, vr)
            if win:
                k_all, v_all = temporal_order_kv(bkv_ref, k_all, v_all)
            ref_h = _batched_attention(
                q.transpose(0, 2, 1, 3), k_all, v_all, prof, sink, win, bkv_ref.left_padding
            )
            ref_hg = (
                ref_h.transpose(0, 2, 1, 3).reshape(B, W, QH * HD).astype(mx.float32)
                * mx.sigmoid(gate.astype(mx.float32))
            ).astype(q.dtype)
            assert mx.max(mx.abs(got_hg - ref_hg)).item() < 1e-5
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_batch_verify_step_and_commit_step_multi_round_parity_cpu(tmp_path, batch_size):
    """Multi-round ``batch_verify_step`` + ``batch_commit_step`` matches stock
    ``rt.verify_batch`` + ``rt.commit_batch`` and serial ``B=1`` across ragged prompts,
    sliding-window wrap, and heterogeneous keeps."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=29)
        prompts = [
            [3, 7, 11],
            [5, 9, 13, 17, 21, 25, 29],
            [2, 4, 6, 8, 10],
            [1, 12, 23, 34, 45, 56, 7, 18, 29],
        ][:batch_size]

        fast_src, stock_src, anchors = [], [], []
        for p in prompts:
            c1 = rt.make_cache()
            l1 = rt.forward_ar(mx.array([p], dtype=mx.int32), cache=c1, logits_keep=1)
            mx.eval(l1)
            fast_src.append(c1)

            c2 = rt.make_cache()
            l2 = rt.forward_ar(mx.array([p], dtype=mx.int32), cache=c2, logits_keep=1)
            mx.eval(l2)
            stock_src.append(c2)
            anchors.append(int(mx.argmax(l1[0, -1]).item()))

        fast_cache = merge_inkling_caches(fast_src)
        stock_cache = merge_inkling_caches(stock_src)

        schedules = [
            [1, 4, 2, 3][:batch_size],
            [4, 1, 3, 2][:batch_size],
            [2, 3, 4, 1][:batch_size],
        ]
        for r_idx, kept in enumerate(schedules):
            prop_f = rt.drafter.propose_batch(rt.model, anchors, fast_cache[rt.trunk_entries :], 3)
            prop_s = rt.drafter.propose_batch(rt.model, anchors, stock_cache[rt.trunk_entries :], 3)
            mx.eval(prop_f, prop_s)
            assert prop_f.tolist() == prop_s.tolist(), f"round {r_idx} draft mismatch"

            blocks = [[anchors[b], *prop_f[b].tolist()] for b in range(batch_size)]
            lf, ff, pf = batch_verify_step(
                rt.model, blocks, fast_cache, capture_ids=rt.model.capture_ids, use_metal=False
            )
            ls, fs, ts = rt.verify_batch(blocks, stock_cache)
            mx.eval(lf, ls)
            diff = float(mx.max(mx.abs(lf - ls)).item())
            assert diff < 1e-4, f"round {r_idx} B={batch_size} logits max_diff={diff}"
            for a, b_feat in zip(ff, fs):
                assert float(mx.max(mx.abs(a - b_feat)).item()) < 1e-4

            batch_commit_step(
                fast_cache, ff, pf, kept, drafter=rt.drafter, trunk_entries=rt.trunk_entries, use_metal=False
            )
            rt.commit_batch(stock_cache, fs, ts, kept, 4)
            anchors = [int(mx.argmax(ls[b, kept[b] - 1]).item()) for b in range(batch_size)]
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("batch_size", [2, 4])
def test_generate_batch_forced_fast_verify_matches_serial_b1_cpu(tmp_path, monkeypatch, batch_size):
    """End-to-end ``generate_batch`` with ``MTPLX_INKLING_BATCH_FAST_VERIFY=force`` matches
    serial ``B=1`` token-for-token and executes with exactly 1 ``settle_owner_work`` sync
    per greedy speculative round."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "force")
    try:
        rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=31)
        prompts = [
            [3, 7, 11],
            [5, 9, 13, 17, 21, 25, 29],
            [2, 4, 6, 8, 10],
            [1, 12, 23, 34, 45, 56, 7, 18],
        ][:batch_size]
        budgets = [12, 7, 15, 9][:batch_size]
        reqs = [
            InklingBatchRequest(
                request_id=f"fast-{i}",
                prompt_ids=tuple(p),
                max_tokens=m,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                seed=42 + i,
                stop_token_ids=frozenset(),
            )
            for i, (p, m) in enumerate(zip(prompts, budgets))
        ]

        # Count settle_owner_work calls during decode rounds (excluding prefill).
        orig_settle = bg.settle_owner_work
        in_round = [False]
        round_syncs = [0]
        round_count = [0]
        orig_step = bg._step_batch_round

        def counted_settle(*args, **kwargs):
            if in_round[0]:
                round_syncs[0] += 1
            return orig_settle(*args, **kwargs)

        def wrapped_step(*args, **kwargs):
            in_round[0] = True
            round_count[0] += 1
            try:
                return orig_step(*args, **kwargs)
            finally:
                in_round[0] = False

        monkeypatch.setattr(bg, "settle_owner_work", counted_settle)
        monkeypatch.setattr(bg, "_step_batch_round", wrapped_step)

        results = generate_batch(rt, reqs, depth=3)
        for i, (res, p, m) in enumerate(zip(results, prompts, budgets)):
            expected = _serial_greedy_tokens(rt.model, p, m)
            assert res.tokens == expected, f"B={batch_size} slot {i}: {res.tokens} != {expected}"
        # Exactly 1 GPU sync per greedy speculative round!
        assert round_count[0] >= 2
        assert round_syncs[0] == round_count[0], (
            f"Expected 1 sync/round, got {round_syncs[0]} syncs across {round_count[0]} rounds"
        )
    finally:
        mx.set_default_device(prev_dev)


def test_rollback_switch_and_solo_b1_untouched_cpu(tmp_path, monkeypatch):
    """``MTPLX_INKLING_BATCH_FAST_VERIFY=0`` disables fast verify cleanly, and ``B == 1``
    in ``InklingMTPBatchService`` keeps taking ``solo_runner`` untouched."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "0")
        assert batch_fast_verify_enabled() is False
        rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=53)
        assert bg._use_fast_batch_verify(rt, 4, 4) is False

        monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "force")
        assert batch_fast_verify_enabled() is True
        assert bg._use_fast_batch_verify(rt, 4, 4) is True

        state = SimpleNamespace(
            runtime=rt,
            args=SimpleNamespace(scheduler_mode="mtp_batch"),
            model_scheduler=None,
        )
        svc = InklingMTPBatchService(state, decode_batch_max=4, batch_wait_s=0.0, depth=3, auto_schedule=False)
        solo_ran = []
        f = svc.submit(
            InklingBatchRequest(
                request_id="solo-untouched",
                prompt_ids=(1, 2, 3),
                max_tokens=5,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                stop_token_ids=frozenset(),
                solo_runner=lambda: (solo_ran.append(True) or {"tokens": [1, 2], "text": "ok", "stats": {}}),
            )
        )
        assert svc.pump_once(wait=False) is True
        res = f.result(timeout=5)
        assert solo_ran == [True]
        assert res["_inkling_mtp_batch_solo"] is True
    finally:
        mx.set_default_device(prev_dev)


def test_drafter_propose_batch_uses_fold_packed_slc_q8_and_joined_qkv_cpu(tmp_path, monkeypatch):
    """On BF16 drafter with ``markov_rank=64`` and ``MTPLX_INKLING_DRAFT_QUANT=8``,
    ``Drafter.propose_batch`` uses SLC-resident Q8 ``fold_packed`` (never building dense
    ``self.fold``), uses joined ``_qkv_weight`` in ``DraftBlock.attend``, and matches
    solo ``Drafter.propose`` token-for-token."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("MTPLX_INKLING_DRAFT_QUANT", "8")
    try:
        model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.bfloat16, seed=83)
        d_model = int(model.embed_tokens.weight.shape[1])
        vocab = int(model.config["unpadded_vocab_size"])
        rank = 64  # Eligible for Q8 g64 fold_packed!
        n_layers = 2
        n_captures = len(model.capture_ids)
        draft_cfg = {
            "num_hidden_layers": n_layers,
            "local_layer_ids": [0],
            "sliding_window_size": 6,
            "rms_norm_eps": 1e-6,
            "head_dim": 16,
            "rope_theta": 10000.0,
            "block_size": 4,
            "markov_rank": rank,
        }
        ks = iter(mx.random.split(mx.random.key(89), 128))

        def rand(shape, scale=0.08):
            return (mx.random.normal(shape, key=next(ks)) * scale).astype(mx.bfloat16)

        weights = {
            "fuse_weight": rand((n_layers + 1, n_captures), 0.2),
            "mask_embed": rand((1, 1, d_model), 0.1),
            "norm.weight": mx.ones((d_model,), dtype=mx.bfloat16),
            "markov_head.dflare_norm.weight": mx.ones((d_model,), dtype=mx.bfloat16),
            "markov_head.markov_w1.weight": rand((vocab, rank), 0.1),
            "markov_head.rnn_proj.weight": rand((3 * rank, 2 * rank + 2 * d_model), 0.08),
            "markov_head.rnn_proj.bias": rand((3 * rank,), 0.05),
            "markov_head.hidden_out.weight": rand((d_model, rank), 0.08),
            "markov_head.hidden_out.bias": rand((d_model,), 0.05),
        }
        for i in range(n_layers):
            stem = f"layers.{i}."
            weights[stem + "dflare_norm.weight"] = mx.ones((d_model,), dtype=mx.bfloat16)
            weights[stem + "input_layernorm.weight"] = mx.ones((d_model,), dtype=mx.bfloat16)
            weights[stem + "post_attention_layernorm.weight"] = mx.ones((d_model,), dtype=mx.bfloat16)
            weights[stem + "self_attn.q_proj.weight"] = rand((64, d_model))
            weights[stem + "self_attn.k_proj.weight"] = rand((32, d_model))
            weights[stem + "self_attn.v_proj.weight"] = rand((32, d_model))
            weights[stem + "self_attn.k_proj_ctx.weight"] = rand((32, d_model))
            weights[stem + "self_attn.v_proj_ctx.weight"] = rand((32, d_model))
            weights[stem + "self_attn.o_proj.weight"] = rand((d_model, 64))
            weights[stem + "self_attn.q_norm.weight"] = mx.ones((16,), dtype=mx.bfloat16)
            weights[stem + "self_attn.k_norm.weight"] = mx.ones((16,), dtype=mx.bfloat16)
            weights[stem + "self_attn.k_norm_ctx.weight"] = mx.ones((16,), dtype=mx.bfloat16)
            weights[stem + "mlp.gate_proj.weight"] = rand((64, d_model))
            weights[stem + "mlp.up_proj.weight"] = rand((64, d_model))
            weights[stem + "mlp.down_proj.weight"] = rand((d_model, 64))

        mtp_dir = tmp_path / "bf16_q8_drafter"
        mtp_dir.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(mtp_dir / "mtp.safetensors"), weights)
        drafter = Drafter(mtp_dir, draft_cfg, model)
        mx.eval(drafter.parameters())
        assert drafter.blocks[0]._qkv_weight is not None

        prompts = [[2, 4, 6], [1, 3, 5, 7, 9, 11, 13]]
        solo_dc, batch_dc_src, anchors = [], [], []
        for p in prompts:
            tc = model.make_cache()
            _, feats = model.forward(mx.array([p], mx.int32), tc, capture_ids=model.capture_ids)
            dc_s = drafter.make_cache()
            drafter.observe(feats, dc_s)
            solo_dc.append(dc_s)
            dc_b = drafter.make_cache()
            drafter.observe(feats, dc_b)
            batch_dc_src.append(dc_b)
            anchors.append(p[-1])
        batch_dc = merge_inkling_caches(batch_dc_src)

        got_b = drafter.propose_batch(model, anchors, batch_dc, 3)
        mx.eval(got_b)
        assert drafter._folded_q is not None
        assert drafter.folded is None  # Dense 102.4 MB table must NOT be materialized!

        for b in range(2):
            got_s = drafter.propose(model, anchors[b], solo_dc[b], 3)
            mx.eval(got_s)
            assert got_b[b].tolist() == got_s.tolist()
    finally:
        mx.set_default_device(prev_dev)


def test_mtp_batch_service_concurrent_and_ar_forced_fast_verify_cpu(tmp_path, monkeypatch):
    """``InklingMTPBatchService`` multi-request continuous batching (both speculative and
    AR-only ``drafter=None``) under ``MTPLX_INKLING_BATCH_FAST_VERIFY=force`` matches
    serial ``B=1`` token-for-token across staggered completions."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "force")
    try:
        for with_drafter in (True, False):
            rt = _tiny_runtime(tmp_path / f"svc_{with_drafter}", sliding_window_size=6, width=4, seed=67)
            if not with_drafter:
                rt.drafter = None
            state = SimpleNamespace(
                runtime=rt,
                args=SimpleNamespace(scheduler_mode="mtp_batch"),
                model_scheduler=None,
            )
            svc = InklingMTPBatchService(state, decode_batch_max=4, batch_wait_s=0.0, depth=3, auto_schedule=False)
            prompts = [
                (2, 5, 8),
                (1, 4, 7, 10, 13, 16, 19),
                (3, 6, 9, 12),
                (9, 11, 13, 15, 17, 19, 21, 23),
            ]
            budgets = [6, 11, 4, 9]
            futures = [
                svc.submit(
                    InklingBatchRequest(
                        request_id=f"svc-{with_drafter}-{i}",
                        prompt_ids=p,
                        max_tokens=m,
                        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                        seed=100 + i,
                        stop_token_ids=frozenset(),
                    )
                )
                for i, (p, m) in enumerate(zip(prompts, budgets))
            ]
            assert svc.pump_once(wait=False) is True
            for i, (f, p, m) in enumerate(zip(futures, prompts, budgets)):
                res = f.result(timeout=10)
                expected = _serial_greedy_tokens(rt.model, list(p), m)
                assert res["tokens"] == expected, f"with_drafter={with_drafter} slot {i}: {res['tokens']} != {expected}"
    finally:
        mx.set_default_device(prev_dev)


def test_batch_verify_flat_marshaling_and_key_bucketing_cpu():
    """Flat input/output marshaling is pure-array & invertible, and ``nsplits`` buckets
    strictly into the 5 fixed tiers ``(1, 4, 8, 16, 32)`` across 0..200K context."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Verify exact 5-tier nsplits bucketing across 0..200K.
        expected_global = [
            (0, 1), (1, 1), (128, 1),
            (129, 4), (512, 4), (1024, 4),
            (1025, 8), (2335, 8), (4096, 8),
            (4097, 16), (16384, 16),
            (16385, 32), (65536, 32), (200000, 32),
        ]
        seen_tiers = set()
        for hist, want in expected_global:
            got = bk._choose_attention_splits(hist, 0)
            assert got == want, f"global hist={hist}: got {got}, want {want}"
            seen_tiers.add(got)
        assert seen_tiers == {1, 4, 8, 16, 32}

        # Sliding window=1024 caps effective history at 1024 -> tier <= 4.
        assert bk._choose_attention_splits(64, 1024) == 1
        assert bk._choose_attention_splits(128, 1024) == 1
        assert bk._choose_attention_splits(129, 1024) == 4
        assert bk._choose_attention_splits(200000, 1024) == 4

        # 2. Prepare inputs on a cold cache (None conv tails -> materialized zero arrays).
        model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.float32, seed=41)
        B, W = 4, 4
        n_visits = len(model.visit_order)
        cold_cache = merge_inkling_caches([model.make_cache() for _ in range(B)])
        ids = mx.array([[1, 2, 3, 4], [5, 6, 7, 8], [2, 3, 4, 5], [6, 7, 8, 9]], dtype=mx.int32)
        prep = prepare_batch_verify_inputs(model, ids, cold_cache, capture_ids=model.capture_ids)

        assert len(prep.flat_inputs) == 4 + 6 * n_visits
        assert all(isinstance(arr, mx.array) for arr in prep.flat_inputs)
        assert prep.flat_inputs[0].shape == (B, W)
        assert prep.flat_inputs[1].shape == (n_visits, B)  # off_all
        assert prep.flat_inputs[2].shape == (n_visits, B)  # hs_all
        assert prep.flat_inputs[3].shape == (n_visits, B)  # hc_all
        assert set(prep.nsplits_per_visit) <= {1, 4, 8, 16, 32}
        assert prep.geometry == batch_verify_program_key(
            B, W, model.embed_tokens.weight.dtype, prep.kv_caps, prep.nsplits_per_visit, tuple(model.capture_ids)
        )

        # 3. Advancing cursors within the same bucket & capacity preserves geometry key identically.
        lf1, ff1, pf1 = batch_verify_step(
            model, ids, cold_cache, capture_ids=model.capture_ids, use_metal=False
        )
        batch_commit_step(cold_cache, ff1, pf1, [1, 4, 2, 3], use_metal=False)
        prep2 = prepare_batch_verify_inputs(model, ids, cold_cache, capture_ids=model.capture_ids)
        assert prep2.geometry == prep.geometry
        assert prep2.family == prep.family
        assert prep2.kin == prep.kin
        # Cursor values DID update in flat_inputs without changing geometry!
        assert not mx.array_equal(prep2.flat_inputs[1], prep.flat_inputs[1]).item()

        # 4. Flat output flatten/unflatten round-trip is bit-identical.
        flat_out = flatten_batch_verify_outputs(lf1, ff1, pf1)
        assert len(flat_out) == 1 + len(model.capture_ids) + 6 * n_visits
        u_logits, u_feats, u_pend = unflatten_batch_verify_outputs(
            flat_out, len(model.capture_ids), n_visits, B, W, pf1.conv_keep
        )
        assert mx.array_equal(u_logits, lf1).item()
        for a, b in zip(u_feats, ff1):
            assert mx.array_equal(a, b).item()
        assert len(u_pend.k_rows) == n_visits and u_pend.taps_23_contiguous is True
        for v in range(n_visits):
            assert mx.array_equal(u_pend.k_rows[v], pf1.k_rows[v]).item()
            assert mx.array_equal(u_pend.v_rows[v], pf1.v_rows[v]).item()
            for s in range(4):
                assert mx.array_equal(u_pend.conv_taps[v][s], pf1.conv_taps[v][s]).item()
    finally:
        mx.set_default_device(prev_dev)


def test_batch_verify_replay_site_lifecycle_pinning_and_rollback_cpu(tmp_path, monkeypatch):
    """Full ``ReplaySite("inkling.batch_verify", fence_strided=False, split=0)`` lifecycle
    (warming -> record -> record -> seal -> verify -> live native replay) works bit-identically
    across multi-round ragged commits, pins model weights & extra tables, and respects
    ``MTPLX_INKLING_BATCH_NATIVE_REPLAY=0``."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Rollback switch check
        monkeypatch.delenv(BATCH_NATIVE_REPLAY_ENV, raising=False)
        assert batch_native_replay_enabled() is True
        monkeypatch.setenv(BATCH_NATIVE_REPLAY_ENV, "0")
        assert batch_native_replay_enabled() is False
        monkeypatch.setenv(BATCH_NATIVE_REPLAY_ENV, "1")
        assert batch_native_replay_enabled() is True

        rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=43)
        model = rt.model
        # Verify site construction options and weight pinning (no native module loaded on CPU).
        attached = batch_verify_site(model)
        assert attached.name == BATCH_VERIFY_SITE_NAME
        assert attached._fence_strided is False
        assert attached._split == 0
        assert bk._batch_verify_extra_tables in attached._pin_live
        pinned_weights = bk._batch_verify_weights(model)
        assert len(pinned_weights) > 0
        assert any(a is model.embed_tokens.weight for a in pinned_weights)

        # Build two identical batched caches (one driven through ReplaySite + FakeEngine,
        # one driven eagerly) and run 8 multi-round speculative steps with ragged keeps.
        B, W = 4, 4
        prompts = [
            [3, 7, 11],
            [5, 9, 13, 17, 21, 25, 29],
            [2, 4, 6, 8, 10],
            [1, 12, 23, 34, 45, 56, 7, 18, 29],
        ]
        replay_src, eager_src = [], []
        for p in prompts:
            c1 = model.make_cache()
            mx.eval(model(mx.array([p], mx.int32), cache=c1))
            replay_src.append(c1)
            c2 = model.make_cache()
            mx.eval(model(mx.array([p], mx.int32), cache=c2))
            eager_src.append(c2)
        replay_cache = merge_inkling_caches(replay_src)
        eager_cache = merge_inkling_caches(eager_src)

        capture_tuple = tuple(int(c) for c in model.capture_ids)
        nsplits_state = {"val": None}

        def fake_replay_fn(flat_inputs):
            return bk._batch_verify_flat_forward(
                model,
                flat_inputs,
                B=B,
                W=W,
                capture_tuple=capture_tuple,
                nsplits_per_visit=nsplits_state["val"],
                gpu=False,
            )

        class _FakeProgram(dict):
            split = None
            dispatch = None
            barriers_form = None

        class _SplitAwareFakeEngine(FakeEngine):
            def seal(self, ir):
                return _FakeProgram(ir=ir)

        fake_engine = _SplitAwareFakeEngine(fake_replay_fn)
        test_site = ReplaySite(
            BATCH_VERIFY_SITE_NAME,
            engine=fake_engine,
            output_names=bk._make_batch_output_namer(len(capture_tuple)),
            fence_strided=False,
            split=0,
        )
        test_site.pin_from(lambda: bk._batch_verify_weights(model))
        test_site.pin_before_each_recording(bk._batch_verify_extra_tables)

        schedules = [
            [1, 4, 2, 3],  # Round 0: prefill global kv_cap=9; commit grows global cap to bank_step=512
            [4, 1, 3, 2],  # Round 1: warm 1 at cap=512
            [2, 3, 4, 1],  # Round 2: warm 2 at cap=512
            [3, 3, 3, 3],  # Round 3: record 1 at cap=512 (uniform keep -> aligned slice fast-path)
            [1, 2, 3, 4],  # Round 4: record 2 -> seal (split=0)
            [4, 4, 4, 4],  # Round 5: verify bit-for-bit -> live! (uniform keep)
            [2, 1, 4, 3],  # Round 6: native replay 1
            [3, 2, 1, 4],  # Round 7: native replay 2
            [1, 3, 2, 4],  # Round 8: native replay 3
        ]
        seen_geometries = []
        for r_idx, kept in enumerate(schedules):
            blocks = mx.array(
                [[(b * 11 + r_idx * 7 + t) % 64 for t in range(W)] for b in range(B)],
                dtype=mx.int32,
            )
            prep_check = prepare_batch_verify_inputs(
                model, blocks, replay_cache, capture_ids=capture_tuple
            )
            nsplits_state["val"] = prep_check.nsplits_per_visit
            seen_geometries.append(prep_check.geometry)

            lr, fr, pr = batch_verify_step(
                model,
                blocks,
                replay_cache,
                capture_ids=capture_tuple,
                use_metal=False,
                _replay_site=test_site,
            )
            le, fe, pe = batch_verify_step(
                model,
                blocks,
                eager_cache,
                capture_ids=capture_tuple,
                use_metal=False,
            )
            mx.eval(lr, le, *fr, *fe)
            assert mx.array_equal(lr, le).item(), f"round {r_idx} logits diverged under ReplaySite"
            for a, b_arr in zip(fr, fe):
                assert mx.array_equal(a, b_arr).item(), f"round {r_idx} capture diverged"

            batch_commit_step(replay_cache, fr, pr, kept, use_metal=False)
            batch_commit_step(eager_cache, fe, pe, kept, use_metal=False)

        # Round 0 ran at prefill cap=9; rounds 1..8 all shared the steady bank_step=512 geometry.
        assert seen_geometries[0] != seen_geometries[1]
        assert len(set(seen_geometries[1:])) == 1
        # 1 warm at cap=9 + (2 warm + 2 record + 1 verify + 3 native) at cap=512 = 9 calls.
        assert test_site.counters["calls"] == 9
        assert test_site.counters["programs_built"] == 1
        assert test_site.counters["programs_live"] == 1
        assert test_site.counters["native"] == 3
        assert test_site.counters["programs_refused"] == {}
        assert len(fake_engine.pinned) >= len(pinned_weights)
        # Verify sealed program kept split=0 (single Metal command buffer) and 0 clobbered inputs.
        live_entries = [e for e in test_site._entries.values() if e.state == "live"]
        assert len(live_entries) == 1
        assert live_entries[0].program is not None
        assert live_entries[0].program.split == 0
        assert live_entries[0].clobbered == ()

        # Verify rollback switch MTPLX_INKLING_BATCH_NATIVE_REPLAY=0 bypasses batch_verify_site.
        site_lookups = []
        monkeypatch.setattr(bk, "batch_verify_site", lambda m: (site_lookups.append(m) or test_site))
        monkeypatch.setenv(BATCH_NATIVE_REPLAY_ENV, "0")
        blocks_rb = mx.array([[1, 2, 3, 4]] * B, dtype=mx.int32)
        l_rb, _, _ = batch_verify_step(
            model, blocks_rb, replay_cache, capture_ids=capture_tuple, use_metal=False
        )
        mx.eval(l_rb)
        assert site_lookups == []
    finally:
        mx.set_default_device(prev_dev)


def test_recorded_closure_zero_host_syncs_and_clean_moe_and_commit_cpu(monkeypatch):
    """Verify:
    1. ``_batch_verify_flat_forward`` + GPU helpers contain ZERO ``.item()``/``.tolist()``/``mx.eval()``
       calls on the GPU path and do NOT route through regressed ``PANEL_GU_SWIGLU``/``PANEL_DN_QUANT``.
    2. ``batch_rel_attend(..., nsplits=4)`` never calls ``mx.max``/``.item()`` when ``nsplits`` is supplied.
    3. Steady-state ``batch_commit_step`` executes ZERO synchronous ``mx.eval``/``.tolist()``/``.item()``
       calls on GPU (both uniform aligned slice path and ragged scatter path) and matches CPU parity.
    """
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Static AST audit of recorded closure & GPU helpers in batch_kernels.py.
        for fn in (
            bk._batch_verify_flat_forward,
            bk._batch_attn_inputs,
            bk._batch_project_qkv,
            bk._batch_ffn_source,
            bk._batch_experts_and_conv,
            bk._batch_head_logits,
            bk.batch_heads,
            bk.batch_short_conv,
            bk._commit_fast_batch_kv_step,
            bk.batch_commit_step,
        ):
            src = inspect.getsource(fn)
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in ("item", "tolist"):
                    raise AssertionError(f"Forbidden .{node.attr}() inside {fn.__name__}")
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "eval"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "mx"
                ):
                    raise AssertionError(f"Forbidden mx.eval() inside {fn.__name__}")

        # Verify _batch_experts_and_conv never hits regressed fused SwiGLU / indirect MoE paths.
        moe_src = inspect.getsource(bk._batch_experts_and_conv)
        for forbidden in (
            "moe_fused_swiglu_enabled",
            "moe_indirect_enabled",
            "PANEL_GU_SWIGLU",
            "PANEL_DN_QUANT",
            "_collapsed_panel_visit",
        ):
            assert forbidden not in moe_src

        # 2. Runtime guard: batch_rel_attend with explicit nsplits does NOT call mx.max() on hc_arr.
        called_kernels = []

        def fake_rel_kernel(single_pass):
            def _run(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
                called_kernels.append((single_pass, dict(template)))
                return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]
            return _run

        def fake_merge_kernel():
            def _run(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
                called_kernels.append(("merge", dict(template)))
                return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]
            return _run

        monkeypatch.setattr(bk, "_batch_rel_attend_kernel", fake_rel_kernel)
        monkeypatch.setattr(bk, "_batch_rel_attend_merge_kernel", fake_merge_kernel)
        orig_max = mx.max

        def forbid_max(*args, **kwargs):
            raise AssertionError("batch_rel_attend must not call mx.max when nsplits is provided!")

        monkeypatch.setattr(mx, "max", forbid_max)
        try:
            B, W, QH, KH, HD, EXT, CAP = 4, 4, 24, 8, 128, 1024, 1024
            out_hg = batch_rel_attend(
                mx.zeros((B, W, QH, HD), dtype=mx.bfloat16),
                mx.zeros((B, KH, CAP, HD), dtype=mx.bfloat16),
                mx.zeros((B, KH, CAP, HD), dtype=mx.bfloat16),
                mx.zeros((B, KH, W, HD), dtype=mx.bfloat16),
                mx.zeros((B, KH, W, HD), dtype=mx.bfloat16),
                mx.zeros((B, W, QH, EXT), dtype=mx.bfloat16),
                mx.zeros((B, W, QH), dtype=mx.bfloat16),
                mx.zeros((B, W, QH * HD), dtype=mx.bfloat16),
                mx.zeros((B,), dtype=mx.int32),
                mx.array([100, 500, 900, 1024], dtype=mx.int32),
                window=1024,
                nsplits=4,
                use_metal=True,
            )
            assert out_hg.shape == (B, W, QH * HD)
            assert len(called_kernels) == 2
            assert called_kernels[0][0] is False and called_kernels[0][1]["NSPLITS"] == 4
            assert called_kernels[1][0] == "merge" and called_kernels[1][1]["NSPLITS"] == 4
        finally:
            monkeypatch.setattr(mx, "max", orig_max)

        # 3. Runtime guard on batch_commit_step: aligned uniform fast-path + paired conv rollback
        #    parity and zero synchronous mx.eval on GPU path.
        model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.float32, seed=59)
        B, W = 4, 4
        # Same prompt length so initial cursors are aligned -> triggers uniform slice fast-path!
        p_same = [2, 5, 8, 11]
        c_fast_list, c_ref_list = [], []
        for _ in range(B):
            c1 = model.make_cache()
            mx.eval(model(mx.array([p_same], mx.int32), cache=c1))
            c_fast_list.append(c1)
            c2 = model.make_cache()
            mx.eval(model(mx.array([p_same], mx.int32), cache=c2))
            c_ref_list.append(c2)
        c_fast = merge_inkling_caches(c_fast_list)
        c_ref = merge_inkling_caches(c_ref_list)

        blocks = mx.array([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]], dtype=mx.int32)
        for kept in ([2, 2, 2, 2], [1, 4, 2, 3], [3, 3, 3, 3]):
            lf, ff, pf = batch_verify_step(model, blocks, c_fast, capture_ids=model.capture_ids, use_metal=False)
            tapes = [{} for _ in model.visit_order]
            hs, _ = model.forward(blocks, c_ref, capture_ids=model.capture_ids, tapes=tapes)
            ls = model.head(hs)
            mx.eval(lf, ls)
            assert float(mx.max(mx.abs(lf - ls)).item()) < 1e-4

            batch_commit_step(c_fast, ff, pf, kept, use_metal=False)
            from mtplx.models.inkling.cache import rollback_batch_kv_cache

            for visit, tape in enumerate(tapes):
                kv, conv = c_ref[2 * visit : 2 * visit + 2]
                rollback_batch_kv_cache(kv, kept, W)
                if any(k < W for k in kept):
                    rollback_batch_conv_tape(conv, tape, kept, W)

        # Verify paired rollback CPU wrapper matches single rollback bit-for-bit.
        ks = iter(mx.random.split(mx.random.key(909), 20))
        widths = [32, 32, 64, 64]
        pa = [mx.random.normal((B, 3, w), key=next(ks)) for w in widths]
        pb = [mx.random.normal((B, 3, w), key=next(ks)) for w in widths]
        ta = tuple(mx.random.normal((B, W, w), key=next(ks)) for w in widths)
        tb = tuple(mx.random.normal((B, W, w), key=next(ks)) for w in widths)
        ka = mx.array([1, 4, 2, 3], dtype=mx.int32)
        got_a, got_b = batch_rollback_conv_pair(pa, ta, pb, tb, ka, 3, use_metal=False)
        ref_a = batch_rollback_conv(pa, ta, ka, 3, use_metal=False)
        ref_b = batch_rollback_conv(pb, tb, ka, 3, use_metal=False)
        for s in range(4):
            assert mx.array_equal(got_a[s], ref_a[s]).item()
            assert mx.array_equal(got_b[s], ref_b[s]).item()
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 3. Metal GPU Parity Tests (Skipped Under MLX_DEFAULT_DEVICE=cpu)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _ON_METAL_GPU, reason="Requires Metal GPU (MLX_DEFAULT_DEVICE != cpu)")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("B", [2, 4])
def test_gpu_batch_short_conv_parity(dtype, B):
    """Compiled Metal ``mtplx_inkling_batch_short_conv`` matches CPU reference bit-tightly
    for static, dynamic, residual, tail, and tape outputs."""
    W, C, size, heads = 4, 1024, 4, 8
    ks = iter(mx.random.split(mx.random.key(2026 + B), 8))
    x = (mx.random.normal((B, W, C), key=next(ks)) * 2.0).astype(dtype)
    prev = mx.random.normal((B, size - 1, C), key=next(ks)).astype(mx.float32)
    weight = mx.random.normal((size, C), key=next(ks)).astype(mx.float32)
    change = (mx.random.normal((B, W, heads * size), key=next(ks)) * 0.4).astype(dtype)
    add = mx.random.normal((B, W, C), key=next(ks)).astype(mx.float32)

    for dyn, chg in ((False, None), (True, change)):
        g_out, g_tail, g_tape = batch_short_conv(
            x, prev, weight, chg, write_tail=True, write_tape=True, use_metal=True
        )
        r_out, r_tail, r_tape = batch_short_conv(
            x, prev, weight, chg, write_tail=True, write_tape=True, use_metal=False
        )
        mx.eval(g_out, g_tail, g_tape, r_out, r_tail, r_tape)
        tol = 2e-2 if dtype == mx.bfloat16 else 3e-3
        assert float(mx.max(mx.abs(g_out.astype(mx.float32) - r_out.astype(mx.float32))).item()) <= tol
        assert mx.array_equal(g_tail, r_tail).item()
        assert mx.array_equal(g_tape, r_tape).item()

    g_res = batch_short_conv(x, prev, weight, None, add=add, out_dtype=mx.float32, use_metal=True)
    r_res = batch_short_conv(x, prev, weight, None, add=add, out_dtype=mx.float32, use_metal=False)
    mx.eval(g_res, r_res)
    tol = 2e-2 if dtype == mx.bfloat16 else 3e-3
    assert float(mx.max(mx.abs(g_res - r_res)).item()) <= tol


@pytest.mark.skipif(not _ON_METAL_GPU, reason="Requires Metal GPU (MLX_DEFAULT_DEVICE != cpu)")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("B", [2, 4])
def test_gpu_batch_heads_parity(dtype, B):
    """Compiled Metal ``mtplx_inkling_batch_heads`` matches CPU reference on sliding and
    global layers with per-batch log-position scaling."""
    model = _tiny_inkling_model(sliding_window_size=6, dtype=dtype, seed=211)
    ks = iter(mx.random.split(mx.random.key(2222 + B), 32))
    W = 4
    offs = mx.array([0, 7, 63, 512][:B], dtype=mx.int32)
    for layer_idx in (0, 2):
        layer = model.layers[layer_idx]
        qh, hd = int(layer.q_scale.shape[0]), int(layer.q_scale.shape[1])
        rd = int(layer.r_scale.shape[1])
        kh = int(layer.convs[0].weight.shape[1]) // hd
        ql = (mx.random.normal((B, W, qh * hd), key=next(ks)) * 2.0).astype(dtype)
        rl = (mx.random.normal((B, W, qh * rd), key=next(ks)) * 2.0).astype(dtype)
        kc = (mx.random.normal((B, W, kh * hd), key=next(ks)) * 2.0).astype(dtype)
        vc = (mx.random.normal((B, W, kh * hd), key=next(ks)) * 2.0).astype(dtype)
        got = batch_heads(layer, ql, rl, kc, vc, offs, use_metal=True)
        ref = batch_heads(layer, ql, rl, kc, vc, offs, use_metal=False)
        mx.eval(*got, *ref)
        tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
        for g, r in zip(got, ref):
            assert float(mx.max(mx.abs(g.astype(mx.float32) - r.astype(mx.float32))).item()) <= tol


@pytest.mark.skipif(not _ON_METAL_GPU, reason="Requires Metal GPU (MLX_DEFAULT_DEVICE != cpu)")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("B", [2, 4])
@pytest.mark.parametrize("window", [1024, 0])
@pytest.mark.parametrize("nsplits", [1, 4])
def test_gpu_batch_rel_attend_parity(dtype, B, window, nsplits):
    """Compiled Metal ``mtplx_inkling_batch_rel_attend`` (single-pass & split-K) matches
    stock ``_batched_attention`` + inline ``sigmoid(gate)`` across ragged left_padding,
    sliding-window ring wrap, and global KV."""
    W, QH, KH, HD, EXT = 4, 24, 8, 128, 1024
    ks = iter(mx.random.split(mx.random.key(3030 + B + window + nsplits), 12))
    q = (mx.random.normal((B, W, QH, HD), key=next(ks)) * 0.5).astype(dtype)
    kr = (mx.random.normal((B, KH, W, HD), key=next(ks)) * 0.5).astype(dtype)
    vr = (mx.random.normal((B, KH, W, HD), key=next(ks)) * 0.5).astype(dtype)
    prof = (mx.random.normal((B, W, QH, EXT), key=next(ks)) * 0.2).astype(dtype)
    sink = (mx.random.normal((B, W, QH), key=next(ks)) * 0.5).astype(dtype)
    gate = (mx.random.normal((B, W, QH * HD), key=next(ks)) * 1.5).astype(dtype)

    lens = [17, 1300, 412, 1024][:B]
    solo_kvs = [WindowCache(max_size=1024) if window else KVCache() for _ in range(B)]
    for b, L in enumerate(lens):
        k_seq = (mx.random.normal((1, KH, L, HD), key=mx.random.key(4000 + b)) * 0.5).astype(dtype)
        v_seq = (mx.random.normal((1, KH, L, HD), key=mx.random.key(5000 + b)) * 0.5).astype(dtype)
        solo_kvs[b].update_and_fetch(k_seq, v_seq)

    bkv_fast = (BatchRotatingKVCache if window else BatchKVCache).merge(solo_kvs)
    bkv_ref = (BatchRotatingKVCache if window else BatchKVCache).merge(solo_kvs)
    hs, hc, _ = ensure_fast_batch_kv(bkv_fast, B, KH, HD, dtype)

    got = batch_rel_attend(
        q, bkv_fast.keys, bkv_fast.values, kr, vr, prof, sink, gate,
        hs, hc, window=window, nsplits=nsplits, use_metal=True,
    )
    k_all, v_all = bkv_ref.update_and_fetch(kr, vr)
    if window:
        k_all, v_all = temporal_order_kv(bkv_ref, k_all, v_all)
    ref_h = _batched_attention(
        q.transpose(0, 2, 1, 3), k_all, v_all, prof, sink, window, bkv_ref.left_padding
    )
    ref = (
        ref_h.transpose(0, 2, 1, 3).reshape(B, W, QH * HD).astype(mx.float32)
        * mx.sigmoid(gate.astype(mx.float32))
    ).astype(dtype)
    mx.eval(got, ref)
    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    tol = 2.5e-2 if dtype == mx.bfloat16 else 5e-3
    assert diff <= tol, f"batch_rel_attend max_diff={diff} > {tol}"


@pytest.mark.skipif(not _ON_METAL_GPU, reason="Requires Metal GPU (MLX_DEFAULT_DEVICE != cpu)")
def test_gpu_batch_rollback_conv_and_markov_parity():
    """Compiled Metal ``mtplx_inkling_batch_rollback_conv`` and batched Markov RNN / Q8 fold."""
    B, W, keep = 4, 4, 3
    widths = [1024, 1024, 2304, 2304]
    ks = iter(mx.random.split(mx.random.key(6060), 32))
    prevs = [mx.random.normal((B, keep, w), key=next(ks)).astype(mx.float32) for w in widths]
    taps = tuple(mx.random.normal((B, W, w), key=next(ks)).astype(mx.bfloat16) for w in widths)
    kept = mx.array([1, 4, 2, 3], dtype=mx.int32)
    got = batch_rollback_conv(prevs, taps, kept, keep, use_metal=True)
    ref = batch_rollback_conv(prevs, taps, kept, keep, use_metal=False)
    mx.eval(*got, *ref)
    for g, r in zip(got, ref):
        assert mx.array_equal(g, r).item()

    # Paired 2-visit rollback parity (including strided taps[0:2] from joined projections)
    prevs_b = [mx.random.normal((B, keep, w), key=next(ks)).astype(mx.float32) for w in widths]
    proj_a = mx.random.normal((B, W, 3072), key=next(ks)).astype(mx.bfloat16)
    proj_b = mx.random.normal((B, W, 3072), key=next(ks)).astype(mx.bfloat16)
    taps_a_strided = (proj_a[..., :1024], proj_a[..., 1024:2048], taps[2], taps[3])
    taps_b_strided = (proj_b[..., :1024], proj_b[..., 1024:2048], taps[2], taps[3])
    gp_a, gp_b = batch_rollback_conv_pair(prevs, taps_a_strided, prevs_b, taps_b_strided, kept, keep, use_metal=True)
    rp_a, rp_b = batch_rollback_conv_pair(prevs, taps_a_strided, prevs_b, taps_b_strided, kept, keep, use_metal=False)
    mx.eval(*gp_a, *gp_b, *rp_a, *rp_b)
    for g, r in zip([*gp_a, *gp_b], [*rp_a, *rp_b]):
        assert mx.array_equal(g, r).item()

    # Batched Markov RNN + Q8 g64 fold+add parity
    R, V = 256, 1024
    state = (mx.random.normal((B, R), key=next(ks)) * 0.2).astype(mx.bfloat16)
    table = (mx.random.normal((V, R), key=next(ks)) * 0.2).astype(mx.bfloat16)
    prev_tok = mx.array([3, 17, 42, 99], dtype=mx.int32)
    rnn_w = (mx.random.normal((3 * R, 2 * R + 64), key=next(ks)) * 0.05).astype(mx.bfloat16)
    cond = (mx.random.normal((B, 3 * R), key=next(ks)) * 0.1).astype(mx.float32)
    g_st, g_sig = batch_markov_rnn_step(state, table, prev_tok, rnn_w, cond, use_metal=True)
    step_in = mx.concatenate([state, table[prev_tok]], axis=-1).astype(mx.float32)
    upd = (step_in @ rnn_w[:, : 2 * R].astype(mx.float32).T + cond).astype(mx.bfloat16)
    ug, uc, uo = mx.split(upd, 3, axis=-1)
    gate_r = mx.sigmoid(ug.astype(mx.float32)).astype(mx.bfloat16)
    r_st = gate_r * state + (1 - gate_r) * mx.tanh(uc.astype(mx.float32)).astype(mx.bfloat16)
    r_sig = mx.tanh(uo.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(g_st, g_sig, r_st, r_sig)
    assert float(mx.max(mx.abs(g_st.astype(mx.float32) - r_st.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(g_sig.astype(mx.float32) - r_sig.astype(mx.float32))).item()) < 2e-2

    fold_w = (mx.random.normal((V, R), key=next(ks)) * 0.1).astype(mx.bfloat16)
    codes, scales, biases = mx.quantize(fold_w, group_size=64, bits=8)
    fq = AffineWeight(codes, scales, biases, bits=8, group_size=64)
    fb = (mx.random.normal((V,), key=next(ks)) * 0.1).astype(mx.bfloat16)
    base_rows = (mx.random.normal((B, V), key=next(ks)) * 0.5).astype(mx.bfloat16)
    g_sc = batch_markov_fold_q8_add(g_sig, base_rows, fq, fb, use_metal=True)
    r_sc = base_rows + (fq.product(g_sig) + fb)
    mx.eval(g_sc, r_sc)
    assert float(mx.max(mx.abs(g_sc.astype(mx.float32) - r_sc.astype(mx.float32))).item()) < 5e-2


@pytest.mark.skipif(not _ON_METAL_GPU, reason="Requires Metal GPU (MLX_DEFAULT_DEVICE != cpu)")
@pytest.mark.parametrize("B", [2, 4])
def test_gpu_batch_verify_step_full_model_parity(tmp_path, B):
    """End-to-end GPU ``batch_verify_step`` + ``batch_commit_step`` matches stock
    ``Model.forward`` + ``commit_batch`` across ragged prompts, ring wraps, and rollbacks."""
    model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.bfloat16, seed=707)
    prompts = [
        [3, 7, 11],
        [5, 9, 13, 17, 21, 25, 29],
        [2, 4, 6, 8, 10],
        [1, 12, 23, 34, 45, 56, 7, 18, 29],
    ][:B]
    fast_src, stock_src = [], []
    for p in prompts:
        c1 = model.make_cache()
        mx.eval(model(mx.array([p], mx.int32), cache=c1))
        fast_src.append(c1)
        c2 = model.make_cache()
        mx.eval(model(mx.array([p], mx.int32), cache=c2))
        stock_src.append(c2)
    fast_cache = merge_inkling_caches(fast_src)
    stock_cache = merge_inkling_caches(stock_src)

    schedules = [[1, 4, 2, 3][:B], [4, 2, 3, 1][:B]]
    for r_idx, kept in enumerate(schedules):
        blocks = mx.array([[(b * 7 + r_idx * 5 + t) % 64 for t in range(4)] for b in range(B)], mx.int32)
        lf, ff, pf = batch_verify_step(model, blocks, fast_cache, capture_ids=model.capture_ids, use_metal=True)
        tapes = [{} for _ in model.visit_order]
        hs, fs = model.forward(blocks, stock_cache, capture_ids=model.capture_ids, tapes=tapes)
        ls = model.head(hs)
        mx.eval(lf, ls)
        diff = float(mx.max(mx.abs(lf.astype(mx.float32) - ls.astype(mx.float32))).item())
        lf_f, ls_f = lf.astype(mx.float32), ls.astype(mx.float32)
        rel_rms = float((mx.sqrt(mx.mean((lf_f - ls_f) ** 2)) / mx.maximum(mx.sqrt(mx.mean(ls_f ** 2)), 1e-6)).item())
        assert diff < 0.2 and rel_rms < 3e-2, f"GPU round {r_idx} B={B} max_diff={diff} rel_rms={rel_rms}"
        assert bool(mx.array_equal(mx.argmax(lf_f, axis=-1), mx.argmax(ls_f, axis=-1)).item())

        batch_commit_step(fast_cache, ff, pf, kept, use_metal=True)
        from mtplx.models.inkling.cache import rollback_batch_kv_cache

        for visit, tape in enumerate(tapes):
            kv, conv = stock_cache[2 * visit : 2 * visit + 2]
            rollback_batch_kv_cache(kv, kept, 4)
            if any(k < 4 for k in kept):
                rollback_batch_conv_tape(conv, tape, kept, 4)
