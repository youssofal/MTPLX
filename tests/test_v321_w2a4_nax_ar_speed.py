# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for Wave 2A-4 Stream 2 (NAX + Fast AR):
1. Native C++ batch_mtp_step paged ar_ssd fast path across B=8, 16, 24, 32, 48, 64
   (0 ssd_ar_unavailable when aux index 3 + target leaves are clobbered) and
   fail-closed guards (< 3, >= target_end, Py_REFCNT > 2).
2. Fused [w_down; w_inject] hc_verify_read (6 -> 5 dispatches/read at M >= 16),
   bit-exact BF16/FP16 parity across M=16..64, pinning/compile cache, and
   per-width fail-safe.
3. Lossless M5 NAX grouped MoE unlock at M=17..64 (fail-closed per layer/width,
   M <= 16 solo untouched, M1-M4 fallback + kill switch) and extended 1-launch
   route_logits_shared for M=17..64.
4. Fused _PagedGraphCache scatter & pooled row (bit-exact BF16/FP16 across
   B=1..64, W=1..4, page boundary crossings, COW immutability, PagedPageOffsets
   windows, zero-copy in-place donation).
5. Offline xcrun -sdk macosx metal (-Wall -Werror) AIR compiles across Metal
   2.3, 3.1, and 4.0 for every touched Metal kernel (TG <= 704, 64-bit size_t).
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.batching import qwen4_mtp, qwen4_mtp_graph
from mtplx.batching.qwen4_mtp import (
    _normalize_target_contiguous,
    _weights as mtp_weights,
    full_batch_mask,
)
from mtplx.batching.qwen4_mtp_graph import (
    _PagedGraphCache,
    paged_pooled_row_standalone_metal,
    paged_scatter_indices_standalone_metal,
)
from mtplx.batching.v3_scheduler import V3DecodeStepResult
from mtplx.compile_state import compiled_step_body
from mtplx.engine import sites as engine_sites
from mtplx.engine.contracts import StopReason
from mtplx.engine.site import PagedPageOffsets
from mtplx.kernels import hc_verify_read, moe_grouped_verify, moe_staged_nax
from mtplx.models.qwen4_exp import GatedResidual, PagedBatchedQSACache

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ENGINE_SO = Path(
    "/Users/youssof/Projects/MTPLX-release/mtplx/outputs/v32-plan-20261219/"
    "scratch/w2a4-s2-build/cpython-314-darwin/out/_engine.cpython-314-darwin.so"
)
M1_MAX_THREADS = 704


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _bits16(arr: mx.array) -> np.ndarray:
    return np.asarray(arr.view(mx.uint16)).copy()


def _compile_metal_offline(
    source: str,
    *,
    std: str,
    label: str,
) -> None:
    """Offline AIR compile via stdin with -Wall -Werror (zero GPU work, zero /tmp files)."""
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-x",
        "metal",
        f"-std={std}",
        "-Wall",
        "-Werror",
        "-c",
        "-",
        "-o",
        "/dev/null",
    ]
    proc = subprocess.run(
        cmd,
        input=source,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Offline Metal AIR compile failed ({label}, std={std}, rc={proc.returncode}):\n"
            f"stderr:\n{proc.stderr}\n"
        )


@lru_cache(maxsize=1)
def _load_w2a4_engine() -> Any:
    """Return mtplx._engine if already bound to the 64-lane build, else load scratch .so."""
    try:
        from mtplx.engine import runtime as _eng_rt

        mod = _eng_rt.native_module()
        if getattr(mod, "BATCH_MTP_MAX_BATCH", 0) >= 64:
            # Verify whether the loaded module already points to our scratch build or override.
            loaded_file = Path(getattr(mod, "__file__", "")).resolve()
            env_override = os.environ.get("W2A4_TEST_ENGINE_SO", "").strip()
            target_so = Path(env_override).resolve() if env_override else SCRATCH_ENGINE_SO.resolve()
            if not target_so.is_file() or loaded_file == target_so:
                return mod
    except Exception:
        pass
    candidates: list[Path] = []
    for env_key in ("W2A4_TEST_ENGINE_SO", "W2A3_TEST_ENGINE_SO", "MTPLX_NATIVE_ENGINE_MODULE"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val))
    candidates.append(SCRATCH_ENGINE_SO)
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("_engine_w2a4_test", str(path))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    from mtplx import _engine

    return _engine


def _make_tiny_ple_ssd_table(
    eng: Any,
    tmp_path: Path,
    *,
    num_rows: int = 64,
    dim: int = 32,
    bits: int = 4,
    group_size: int = 32,
    dtype_tag: str = "BF16",
) -> Any:
    """Write a minimal valid 4-bit quantized PLE safetensors fixture and open PleSsdTable."""
    rng = np.random.default_rng(20261220)
    packed_cols = (dim * bits) // 32
    groups = dim // group_size
    w_gt = rng.integers(0, 1 << 32, size=(num_rows, packed_cols), dtype=np.uint32)
    s_gt = rng.integers(0x3C00, 0x3F80, size=(num_rows, groups), dtype=np.uint16)
    b_gt = np.zeros((num_rows, groups), dtype=np.uint16)

    w_bytes = w_gt.tobytes()
    s_bytes = s_gt.tobytes()
    b_bytes = b_gt.tobytes()
    o0 = 0
    o1 = o0 + len(w_bytes)
    o2 = o1 + len(s_bytes)
    o3 = o2 + len(b_bytes)
    header_obj = {
        "ngram.weight": {"dtype": "U32", "shape": [num_rows, packed_cols], "data_offsets": [o0, o1]},
        "ngram.scales": {"dtype": dtype_tag, "shape": [num_rows, groups], "data_offsets": [o1, o2]},
        "ngram.biases": {"dtype": dtype_tag, "shape": [num_rows, groups], "data_offsets": [o2, o3]},
    }
    hdr_raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_raw) % 8)) % 8
    hdr_padded = hdr_raw + b" " * pad
    path = tmp_path / f"ple_w2a4_{num_rows}x{dim}_{dtype_tag.lower()}.safetensors"
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_padded)))
        fh.write(hdr_padded)
        fh.write(w_bytes)
        fh.write(s_bytes)
        fh.write(b_bytes)
    data_start = 8 + len(hdr_padded)
    return eng.PleSsdTable(
        str(path),
        data_start + o0,
        o1 - o0,
        packed_cols * 4,
        num_rows,
        dim,
        bits,
        group_size,
        data_start + o1,
        o2 - o1,
        data_start + o2,
        o3 - o2,
        dtype_tag.lower(),
        True,
    )


def _array_spec_tuple(
    buf_idx: int,
    arr: mx.array,
    *,
    is_output: bool = False,
    alias_input: int = -1,
) -> tuple[Any, ...]:
    dtype_name = str(arr.dtype).split(".")[-1]
    shape = tuple(int(d) for d in arr.shape)
    strides: list[int] = []
    acc = 1
    for d in reversed(shape):
        strides.append(acc)
        acc *= max(1, d)
    strides.reverse()
    base = (buf_idx, 0, shape, dtype_name, tuple(strides), int(arr.size), 3)
    if is_output:
        return (*base, alias_input)
    return base


def _make_ar_ssd_target_and_extras(
    batch_size: int,
    *,
    page_size: int = 16,
    pool_cap: int = 128,
    max_pages: int = 4,
    h_kv: int = 2,
    head_dim: int = 32,
    ratio: int = 4,
) -> tuple[list[Any], tuple[mx.array, mx.array]]:
    """Build 1 linear/PLE layer + 1 PagedBatchedQSACache + read-only (pt, wp) extras."""
    # Linear layer with 4 leaves: [conv, ssm, ple_conv, ple_prev_int64]
    lin_entry = SimpleNamespace(
        cache=[
            mx.zeros((batch_size, 3, 16), dtype=mx.bfloat16),
            mx.zeros((batch_size, 2, 16, 16), dtype=mx.float32),
            mx.zeros((batch_size, 3, 16), dtype=mx.bfloat16),
            mx.zeros((batch_size, 2), dtype=mx.int64),
        ]
    )
    paged = PagedBatchedQSACache(batch_size, compress_ratio=ratio, page_size=page_size)
    paged.k_pages = mx.zeros((pool_cap, h_kv, page_size, head_dim), dtype=mx.bfloat16)
    paged.v_pages = mx.zeros((pool_cap, h_kv, page_size, head_dim), dtype=mx.bfloat16)
    paged.raw_pages = mx.zeros((pool_cap, page_size, head_dim), dtype=mx.bfloat16)
    paged.pooled_pages = mx.zeros((pool_cap, page_size // ratio, head_dim), dtype=mx.bfloat16)
    paged._pool_cap = pool_cap
    paged.offsets = [16] * batch_size
    paged.pooled_lens = [16 // ratio] * batch_size

    pt = mx.array([[0, 1 + b, 0, 0] for b in range(batch_size)], dtype=mx.int32)
    wp = mx.array([1 + b for b in range(batch_size)], dtype=mx.int32)
    mx.eval(*lin_entry.cache, paged.k_pages, paged.v_pages, paged.raw_pages, paged.pooled_pages, pt, wp)
    return [lin_entry, paged], (pt, wp)


def _seal_zero_step_ar_ssd_program(
    native_eng: Any,
    batch_size: int,
    sample_inputs: list[mx.array],
    *,
    clobbered_indices: set[int],
    target_start: int = 4,
    target_count: int = 8,
) -> Any:
    """Seal a 0-step native Program (0 GPU command buffers) matching ar_ssd I/O layout."""
    buffers: list[tuple[Any, ...]] = []
    in_specs: list[tuple[Any, ...]] = []
    for idx, arr in enumerate(sample_inputs):
        # Role::Input == 0
        buffers.append((0, int(arr.nbytes), -1, idx in clobbered_indices, None))
        in_specs.append(_array_spec_tuple(idx, arr, is_output=False))

    pkt_np = np.array([[0, 1, 1, 0, 42, 42] for _ in range(batch_size)], dtype=np.int32)
    pos_np = np.array([[42, 17, 0, 0] for _ in range(batch_size)], dtype=np.int32)
    hid_np = np.zeros((batch_size, 1, 16), dtype=np.uint16)  # bfloat16 zeros
    lgt_np = np.zeros((batch_size, 1, 64), dtype=np.float32)

    out_templates = [
        (mx.array(pkt_np, dtype=mx.int32), pkt_np.tobytes()),
        (mx.array(pos_np, dtype=mx.int32), pos_np.tobytes()),
        (mx.zeros((batch_size, 1, 16), dtype=mx.bfloat16), hid_np.tobytes()),
        (mx.zeros((batch_size, 1, 64), dtype=mx.float32), lgt_np.tobytes()),
    ]
    out_specs: list[tuple[Any, ...]] = []
    for arr, raw_bytes in out_templates:
        b_idx = len(buffers)
        # Role::Output == 1 with seeded bytes so build_outputs returns valid packet/pos/hid/logits
        buffers.append((1, int(arr.nbytes), -1, False, raw_bytes))
        out_specs.append(_array_spec_tuple(b_idx, arr, is_output=True, alias_input=-1))

    # Target leaf outputs alias their corresponding target input indices 4..target_start+target_count-1.
    for j in range(target_count):
        in_idx = target_start + j
        out_specs.append(
            _array_spec_tuple(in_idx, sample_inputs[in_idx], is_output=True, alias_input=in_idx)
        )

    spec = ("test_ar_ssd_zero_step", buffers, [], in_specs, out_specs)
    return native_eng.seal(spec)


def _make_publish_bundle(batch_size: int) -> tuple[Any, ...]:
    states = []
    slots = []
    for b in range(batch_size):
        states.append(
            SimpleNamespace(
                slot_id=b + 1,
                extra={
                    "pending_token": 10 + (b % 30),
                    "pending_token_emitted": True,
                    "committed_tokens": [5, 6, 7, 8],
                    "stop_token_ids": {0},
                    "token_counts": {},
                },
            )
        )
        slots.append(
            SimpleNamespace(
                slot_id=b + 1,
                prompt_ids=(5, 6, 7, 8),
                tokens_generated=4,
                max_tokens=64,
                decode_rounds_run=1,
                verify_width=1,
                rope_delta=0,
                reserved_tokens=128,
                rng=SimpleNamespace(seed=100 + b),
                cancel_event=None,
                metadata={},
            )
        )
    reasons = (StopReason.NONE, StopReason.EOS, StopReason.MAX_TOKENS, StopReason.CANCELLED)
    stages: dict[str, Any] = {}
    return (tuple(states), tuple(slots), V3DecodeStepResult, reasons, stages)


# ---------------------------------------------------------------------------
# 1. Native C++ batch_mtp_step paged ar_ssd fast path (0 ssd_ar_unavailable)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [8, 16, 24, 32, 48, 64])
def test_batch_mtp_step_paged_ar_ssd_succeeds_zero_unavailable(
    tmp_path: Path, batch_size: int
) -> None:
    """Exercise freshly built C++ batch_mtp_step with paged ar_ssd across B=8..64."""
    eng_mod = _load_w2a4_engine()
    assert getattr(eng_mod, "BATCH_MTP_MAX_BATCH", 0) == 64
    assert getattr(eng_mod, "SUPPORTS_PLE_SSD_TABLE", False) is True

    native_eng = eng_mod.Engine()
    ple_tbl = _make_tiny_ple_ssd_table(eng_mod, tmp_path, num_rows=64, dim=32, bits=4, group_size=32)
    try:
        target_cache, (pt, wp) = _make_ar_ssd_target_and_extras(batch_size)
        cursor = mx.array([[11 + (b % 20), 16, 0, 0] for b in range(batch_size)], dtype=mx.int32)
        meta = mx.array([[16, 1, -1] for _ in range(batch_size)], dtype=mx.int32)
        draws = mx.zeros((batch_size, 3, 1), dtype=mx.float32)
        # aux has shape (B, 1, dim * h) = (B, 1, 64) for dim=32, h=2
        sample_aux = mx.zeros((batch_size, 1, 64), dtype=mx.bfloat16)
        mx.eval(cursor, meta, draws, sample_aux)

        # Build sample_inputs in a helper scope so NO extra Python refs survive on target leaves!
        def _seal_prog():
            lin_leaves = list(target_cache[0].cache)
            pg = target_cache[1]
            qsa_leaves = [pg.k_pages, pg.v_pages, pg.raw_pages, pg.pooled_pages]
            sample_inputs = [cursor, meta, draws, sample_aux, *lin_leaves, *qsa_leaves, pt, wp]
            # Clobber aux (index 3) AND all 8 target leaves (indices 4..11): the exact pattern
            # that previously caused 97-100% ssd_ar_unavailable when min_clobber was 4!
            clobbered = {3, 4, 5, 6, 7, 8, 9, 10, 11}
            return _seal_zero_step_ar_ssd_program(
                native_eng,
                batch_size,
                sample_inputs,
                clobbered_indices=clobbered,
                target_start=4,
                target_count=8,
            )

        prog = _seal_prog()
        del sample_aux

        mult = [31, 131, 1313]
        sizes = [32, 32]
        offsets = [0, 32]
        eos = 0
        with mx.stream(mx.cpu):
            ar_ids = mx.contiguous(cursor[:, :1])
        mx.eval(ar_ids)

        # Run TWO consecutive rounds to confirm zero refcount leak & clean multi-round donation!
        for rnd in range(2):
            publish = _make_publish_bundle(batch_size)
            stages = publish[4]
            res = native_eng.batch_mtp_copy_step(
                (),
                (prog, 0, 0, 0, 2, False),
                (cursor, None, meta, draws),
                [],
                target_cache,
                ple_tbl,
                0,
                mult,
                sizes,
                offsets,
                eos,
                (ar_ids,),
                publish,
                (pt, wp),
                full_batch_mask(batch_size),
            )
            assert res is not None, f"batch_mtp_copy_step returned None (ssd_ar_unavailable) at B={batch_size} rnd={rnd}"
            reason, draft_stats, verify_stats, bridge_ns, payload = res
            assert reason == "", f"Unexpected decline reason at B={batch_size} rnd={rnd}: {reason}"
            assert draft_stats == {}
            assert isinstance(verify_stats, dict)
            assert bridge_ns >= 0
            assert stages.get("ssd_ar_step") == 1
            assert stages.get("ar_replay") == 1
            assert stages.get("verify_replay") == 1
            assert stages.get("commit_replay") == 1
            assert "ssd_ar_unavailable" not in stages
            positions, wide, (delivered, accepted) = payload
            assert positions.shape == (batch_size, 4)
            assert wide.shape == (batch_size, 1, 16)
            assert len(delivered) == batch_size
            assert accepted == 0
            assert target_cache[1].offsets == [16 + rnd + 1] * batch_size
            # Carry returned positions directly into next round as cursor.
            cursor = positions
            with mx.stream(mx.cpu):
                ar_ids = mx.contiguous(cursor[:, :1])
            mx.eval(ar_ids)
    finally:
        ple_tbl.close()


def test_batch_mtp_step_ar_ssd_fail_closed_guards_and_normalize_refcnt(tmp_path: Path) -> None:
    """Verify <3 clobber, >=target_end clobber, Py_REFCNT>2 fail closed, and normalize leaks 0 refs."""
    eng_mod = _load_w2a4_engine()
    native_eng = eng_mod.Engine()
    ple_tbl = _make_tiny_ple_ssd_table(eng_mod, tmp_path, num_rows=64, dim=32, bits=4, group_size=32)
    batch_size = 16
    try:
        target_cache, (pt, wp) = _make_ar_ssd_target_and_extras(batch_size)
        cursor = mx.array([[10 + b, 16, 0, 0] for b in range(batch_size)], dtype=mx.int32)
        meta = mx.array([[16, 1, -1] for _ in range(batch_size)], dtype=mx.int32)
        draws = mx.zeros((batch_size, 3, 1), dtype=mx.float32)
        with mx.stream(mx.cpu):
            ar_ids = mx.contiguous(cursor[:, :1])
        mx.eval(cursor, meta, draws, ar_ids)

        def _make_prog(clobbered: set[int]):
            sample_aux = mx.zeros((batch_size, 1, 64), dtype=mx.bfloat16)
            mx.eval(sample_aux)
            pg = target_cache[1]
            sample_inputs = [
                cursor,
                meta,
                draws,
                sample_aux,
                *target_cache[0].cache,
                pg.k_pages,
                pg.v_pages,
                pg.raw_pages,
                pg.pooled_pages,
                pt,
                wp,
            ]
            return _seal_zero_step_ar_ssd_program(
                native_eng,
                batch_size,
                sample_inputs,
                clobbered_indices=clobbered,
                target_start=4,
                target_count=8,
            )

        def _call(prog: Any) -> Any:
            return native_eng.batch_mtp_copy_step(
                (),
                (prog, 0, 0, 0, 2, False),
                (cursor, None, meta, draws),
                [],
                target_cache,
                ple_tbl,
                0,
                [31, 131, 1313],
                [32, 32],
                [0, 32],
                0,
                (ar_ids,),
                _make_publish_bundle(batch_size),
                (pt, wp),
                full_batch_mask(batch_size),
            )

        # 1. Borrowed inputs < 3 (cursor=0, meta=1, draws=2) must fail closed -> None.
        for bad_idx in (0, 1, 2):
            assert _call(_make_prog({bad_idx, 3, 4})) is None

        # 2. Extra inputs >= target_end (pt=12, wp=13) must fail closed -> None.
        for bad_extra in (12, 13):
            assert _call(_make_prog({3, 4, bad_extra})) is None

        # 3. Extra Python reference on a clobbered target leaf (Py_REFCNT > 2) must fail closed -> None,
        #    and releasing that reference restores success immediately!
        ok_prog = _make_prog({3, 4, 5, 6, 7, 8, 9, 10, 11})
        extra_ref = target_cache[0].cache[0]
        assert _call(ok_prog) is None
        del extra_ref
        ok_res = _call(ok_prog)
        assert ok_res is not None and ok_res[0] == ""

        # 4. _normalize_target_contiguous fixes strided linear leaves without leaking Python refs!
        big = mx.zeros((batch_size, 6, 16), dtype=mx.bfloat16)
        mx.eval(big)
        target_cache[0].cache[0] = big[:, ::2, :]  # non-contiguous strided view
        layers = [SimpleNamespace(is_linear=True), SimpleNamespace(is_linear=False)]
        _normalize_target_contiguous(layers, target_cache, is_paged=True)
        # Immediately after _normalize_target_contiguous, refcount on every linear leaf is 1 (2 w/ getrefcount arg)!
        for i in range(4):
            assert sys.getrefcount(target_cache[0].cache[i]) == 2
        # And batch_mtp_copy_step succeeds right after normalization!
        mx.eval(*target_cache[0].cache)
        ok_after_norm = _call(ok_prog)
        assert ok_after_norm is not None and ok_after_norm[0] == ""
    finally:
        ple_tbl.close()


# ---------------------------------------------------------------------------
# 2. Concatenated [w_down; w_inject] hc_verify_read (6 -> 5 dispatches/read)
# ---------------------------------------------------------------------------


def _stock_hc_cpu(
    x: mx.array,
    norm_w: mx.array,
    w_down: mx.array,
    w_up: mx.array,
    w_inject: mx.array | None,
    *,
    hc: int,
    width: int,
    eps: float = 1e-6,
    pending_block_out: mx.array | None = None,
    pending_inject: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array | None]:
    rows = int(x.shape[0])
    dtype = x.dtype
    x_s = x.reshape(rows, hc, width)
    if pending_block_out is not None and pending_inject is not None:
        x_s = x_s + pending_inject.reshape(rows, hc, 1) * pending_block_out.reshape(rows, 1, width)
    written = x_s.reshape(rows, hc * width)
    unit = mx.fast.rms_norm(x_s, mx.ones((width,), dtype=dtype), eps)
    normed = (unit * norm_w.reshape(1, hc, width)).reshape(rows, hc * width)
    hc_t = mx.array(float(hc), dtype=dtype)
    two_t = mx.array(2.0, dtype=dtype)
    down_scaled = (normed @ w_down.T) / hc_t
    mix = down_scaled * mx.sigmoid(down_scaled)
    up_raw = mix @ w_up.T
    up_g = up_raw.reshape(rows, hc, width)
    n_g = normed.reshape(rows, hc, width)
    inv_hc = mx.array(1.0 / hc, dtype=dtype)
    zero = mx.array(0.0, dtype=dtype)
    total = None
    for s in range(hc):
        lane = (mx.sigmoid(up_g[:, s, :]) * n_g[:, s, :]) + zero
        total = lane if s == 0 else (lane + total)
    assert total is not None
    mixed = total * inv_hc
    inject = None
    if w_inject is not None:
        inj_scaled = (normed @ w_inject.T) / hc_t
        inject = two_t * mx.sigmoid(inj_scaled)
    return mixed, written, inject


def _install_hc_cpu_shims(monkeypatch: pytest.MonkeyPatch, call_log: list[str] | None = None) -> None:
    def _norm_shim(hc: int, width: int, lowrank: int, eps: float, pending: bool):
        def _run(*, inputs, **kw):
            if call_log is not None:
                call_log.append("norm")
            x_2d, p_out, p_inj, gamma = inputs
            rows = int(x_2d.shape[0])
            x_s = x_2d.reshape(rows, hc, width)
            if pending:
                x_s = x_s + p_inj.reshape(rows, hc, 1) * p_out.reshape(rows, 1, width)
                written = x_s.reshape(rows, hc * width)
            else:
                written = x_2d
            unit = mx.fast.rms_norm(x_s, mx.ones((width,), dtype=x_2d.dtype), eps)
            normed = (unit * gamma.reshape(1, hc, width)).reshape(rows, hc * width)
            return (written, normed) if pending else (normed,)

        return _run

    def _down_gate_shim(
        hc: int, width: int, lowrank: int, eps: float, rows: int, inject: bool, fused_di: bool = False
    ):
        def _run(*, inputs, **kw):
            if call_log is not None:
                call_log.append("down_gate_fused" if fused_di else "down_gate_split")
            dtype = inputs[0].dtype
            hc_t = mx.array(float(hc), dtype=dtype)
            two_t = mx.array(2.0, dtype=dtype)
            if inject and fused_di:
                di_raw, sig = inputs
                down_raw = di_raw[:, :lowrank]
                inj_raw = di_raw[:, lowrank : lowrank + hc]
                fused = sig[: 1 << 16]
                d_s = down_raw / hc_t
                i_s = inj_raw / hc_t
                return (
                    d_s * fused[mx.view(d_s, mx.uint16).astype(mx.uint32)],
                    two_t * fused[mx.view(i_s, mx.uint16).astype(mx.uint32)],
                )
            if inject:
                down_raw, inj_raw, sig = inputs
                fused = sig[: 1 << 16]
                d_s = down_raw / hc_t
                i_s = inj_raw / hc_t
                return (
                    d_s * fused[mx.view(d_s, mx.uint16).astype(mx.uint32)],
                    two_t * fused[mx.view(i_s, mx.uint16).astype(mx.uint32)],
                )
            down_raw, sig = inputs
            fused = sig[: 1 << 16]
            d_s = down_raw / hc_t
            return (d_s * fused[mx.view(d_s, mx.uint16).astype(mx.uint32)],)

        return _run

    def _up_mix_shim(hc: int, width: int, lowrank: int, eps: float, rows: int):
        def _run(*, inputs, **kw):
            if call_log is not None:
                call_log.append("up_mix")
            up_raw, normed, sig = inputs
            dtype = up_raw.dtype
            standalone = sig[1 << 16 :]
            inv_hc = mx.array(1.0 / hc, dtype=dtype)
            zero = mx.array(0.0, dtype=dtype)
            up_g = up_raw.reshape(rows, hc, width)
            n_g = normed.reshape(rows, hc, width)
            total = None
            for s in range(hc):
                lane = (standalone[mx.view(up_g[:, s, :], mx.uint16).astype(mx.uint32)] * n_g[:, s, :]) + zero
                total = lane if s == 0 else (lane + total)
            assert total is not None
            return (total * inv_hc,)

        return _run

    monkeypatch.setattr(hc_verify_read, "_norm_kernel", _norm_shim)
    monkeypatch.setattr(hc_verify_read, "_down_gate_inject_kernel", _down_gate_shim)
    monkeypatch.setattr(hc_verify_read, "_up_mix_from_raw_kernel", _up_mix_shim)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows", [16, 24, 32, 48, 64])
@pytest.mark.parametrize("pending", [False, True], ids=["no_pend", "with_pend"])
def test_hc_verify_read_fused_down_inject_bit_exact_and_dispatch_cut(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, rows: int, pending: bool
) -> None:
    """Verify [w_down; w_inject] is bit-exact on BF16/FP16 for M=16..64 and cuts 6 -> 5 dispatches."""
    hc_verify_read.reset_for_tests()
    calls: list[str] = []
    _install_hc_cpu_shims(monkeypatch, calls)

    orig_matmul = mx.matmul
    mm_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _counting_matmul(a: mx.array, b: mx.array, *args: Any, **kw: Any) -> mx.array:
        mm_shapes.append((tuple(int(d) for d in a.shape), tuple(int(d) for d in b.shape)))
        return orig_matmul(a, b, *args, **kw)

    monkeypatch.setattr(mx, "matmul", _counting_matmul)
    try:
        hc, width, lowrank = 4, 64, 32
        hcd = hc * width
        keys = mx.random.split(mx.random.key(100 + rows + int(pending)), 7)
        x = (1.5 * mx.random.normal((rows, hcd), key=keys[0])).astype(dtype)
        norm_w = (1.0 + 0.1 * mx.random.normal((hcd,), key=keys[1])).astype(dtype)
        w_down = (0.04 * mx.random.normal((lowrank, hcd), key=keys[2])).astype(dtype)
        w_up = (0.04 * mx.random.normal((hcd, lowrank), key=keys[3])).astype(dtype)
        w_inject = (0.04 * mx.random.normal((hc, hcd), key=keys[4])).astype(dtype)
        p_out = (0.5 * mx.random.normal((rows, width), key=keys[5])).astype(dtype) if pending else None
        p_inj = (0.5 * mx.random.normal((rows, hc), key=keys[6])).astype(dtype) if pending else None
        sig = hc_verify_read.sigmoid_table(dtype)
        mx.eval(x, norm_w, w_down, w_up, w_inject, sig)
        if pending:
            mx.eval(p_out, p_inj)

        exp_mixed, exp_written, exp_inj = _stock_hc_cpu(
            x, norm_w, w_down, w_up, w_inject,
            hc=hc, width=width, eps=1e-6,
            pending_block_out=p_out, pending_inject=p_inj,
        )
        mx.eval(exp_mixed, exp_written, exp_inj)

        # Compare fused 5-dispatch path bit-for-bit against BOTH 6-dispatch hc_verify_read AND stock math!
        with hc_verify_read._fused_down_inject_override(False):
            ref_mixed, ref_written, ref_inj = hc_verify_read.read_rows(
                x, norm_w, w_down, w_up, w_inject, p_out, p_inj,
                hc=hc, eps=1e-6, sigmoid=sig,
            )
        mx.eval(ref_mixed, ref_written, ref_inj)

        # Reset counters before fused call.
        calls.clear()
        mm_shapes.clear()
        with hc_verify_read._fused_down_inject_override(True):
            got_mixed, got_written, got_inj = hc_verify_read.read_rows(
                x, norm_w, w_down, w_up, w_inject, p_out, p_inj,
                hc=hc, eps=1e-6, sigmoid=sig,
            )
        mx.eval(got_mixed, got_written, got_inj)

        # Bit-exact parity vs 6-dispatch path on BOTH BF16 & FP16 (mixed, written, inject)!
        np.testing.assert_array_equal(_bits16(got_mixed), _bits16(ref_mixed))
        np.testing.assert_array_equal(_bits16(got_written), _bits16(ref_written))
        np.testing.assert_array_equal(_bits16(got_inj), _bits16(ref_inj))
        # On BF16 also verify bit-exact match vs pure-Python stock chain; on FP16 verify tight CPU parity
        # (FP16 CPU eager mx.sigmoid vs GPU sigmoid_table LUT can differ by 1 ULP on CPU fallback).
        if dtype == mx.bfloat16:
            np.testing.assert_array_equal(_bits16(got_mixed), _bits16(exp_mixed))
            np.testing.assert_array_equal(_bits16(got_written), _bits16(exp_written))
            np.testing.assert_array_equal(_bits16(got_inj), _bits16(exp_inj))
        else:
            np.testing.assert_array_equal(_bits16(got_written), _bits16(exp_written))
            np.testing.assert_allclose(
                np.asarray(got_mixed.astype(mx.float32)),
                np.asarray(exp_mixed.astype(mx.float32)),
                atol=5e-3,
                rtol=5e-3,
            )
            np.testing.assert_allclose(
                np.asarray(got_inj.astype(mx.float32)),
                np.asarray(exp_inj.astype(mx.float32)),
                atol=5e-3,
                rtol=5e-3,
            )

        # Exact 5 dispatches: norm + 1 fused [w_down; w_inject] matmul + down_gate_fused + w_up matmul + up_mix!
        assert calls == ["norm", "down_gate_fused", "up_mix"]
        assert len(mm_shapes) == 2
        assert mm_shapes[0] == ((1, rows, hcd), (hcd, lowrank + hc))
        assert mm_shapes[1] == ((1, rows, lowrank), (lowrank, hcd))
        assert hc_verify_read._engaged_dispatch_count(rows, hc_verify_read.COMPILED) == 5
        # Verify per-width fail-safe dispatch count reports 6 when fused_di_disabled marks a width.
        hc_verify_read._STATE["fused_di_disabled"] = {rows}
        assert hc_verify_read._engaged_dispatch_count(rows, hc_verify_read.COMPILED) == 6
    finally:
        hc_verify_read.reset_for_tests()


def test_hc_down_inject_cache_pinning_compile_and_per_width_failsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify [w_down; w_inject] priming, pinning, 0 compile-time concat ops, and 6-dispatch fail-safe."""
    hc_verify_read.reset_for_tests()
    _install_hc_cpu_shims(monkeypatch)
    try:
        import mlx.nn as nn

        args = SimpleNamespace(hc_count=4, hidden_size=64, hc_lowrank=32, rms_norm_eps=1e-6)
        mod = GatedResidual(args, use_combine=True)
        mod.set_dtype(mx.bfloat16)
        mx.eval(mod.parameters())

        class _FakeLayer(nn.Module):
            def __init__(self, hc_mod: GatedResidual) -> None:
                super().__init__()
                self.is_linear = False
                self.attn_hyper_connection = hc_mod
                self.mlp_hyper_connection = hc_mod

        class _FakeTextModel(nn.Module):
            def __init__(self, layer: _FakeLayer) -> None:
                super().__init__()
                self.layers = [layer]
                self.fa_idx = 0
                self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
                self.hyper_connection_mixer.set_dtype(mx.bfloat16)
                mx.eval(self.hyper_connection_mixer.parameters())

        class _FakeLM(nn.Module):
            def __init__(self, tm: _FakeTextModel) -> None:
                super().__init__()
                self.args = args
                self.model = tm
                self.mtp = None

        tm = _FakeTextModel(_FakeLayer(mod))
        lm = _FakeLM(tm)

        # 1. Prime attaches [w_down; w_inject] onto MIXER_ATTR for automatic ReplaySite pinning,
        #    while mixer_row() ignores combine=True modules!
        hc_verify_read._prime_down_inject_weights(tm)
        cached = hc_verify_read.cached_down_inject_arrays()
        assert len(cached) == 1
        assert tuple(cached[0].shape) == (args.hc_lowrank + args.hc_count, args.hc_count * args.hidden_size)
        assert hc_verify_read.mixer_row(mod, mx.zeros((1, 1, args.hc_count * args.hidden_size), dtype=mx.bfloat16)) is None
        pinned_ids = {id(a) for a in engine_sites.module_weights(lm)}
        assert id(cached[0]) in pinned_ids
        mtp_pinned_ids = {id(a) for a in mtp_weights(lm)}
        assert id(cached[0]) in mtp_pinned_ids

        # 2. Inside compiled_step_body + mx.compile, _get_down_inject_weight hits cache with 0 concatenate ops!
        sig = hc_verify_read.sigmoid_table(mx.bfloat16)
        x = mx.zeros((16, args.hc_count * args.hidden_size), dtype=mx.bfloat16)
        mx.eval(sig, x)

        concat_calls = 0
        orig_concat = mx.concatenate

        def _spy_concat(*a: Any, **kw: Any) -> mx.array:
            nonlocal concat_calls
            concat_calls += 1
            return orig_concat(*a, **kw)

        monkeypatch.setattr(mx, "concatenate", _spy_concat)

        @mx.compile
        def _compiled_step(x_in, s_tbl):
            with compiled_step_body():
                return hc_verify_read.read_rows(
                    x_in,
                    mod.hc_norm.weight,
                    mod.input_mix_weight_down.weight,
                    mod.input_mix_weight_up.weight,
                    mod.block_inject_weight.weight,
                    None,
                    None,
                    hc=4,
                    eps=1e-6,
                    sigmoid=s_tbl,
                )

        out = _compiled_step(x, sig)
        mx.eval(*out)
        assert concat_calls == 0

        # 3. Per-width fail-safe in extend(): if fused_down_inject=True fails bit-check at M=32,
        #    extend() retries fused_down_inject=False (6 dispatches) and STILL admits M=32!
        orig_probe = hc_verify_read._probe_case

        def _fail_fused_at_32(module, rows, dtype, sigmoid, pending, *, fused_down_inject=True):
            if rows == 32 and fused_down_inject:
                return 1  # simulate 1-ULP split-K diff on fused path
            return orig_probe(module, rows, dtype, sigmoid, pending, fused_down_inject=fused_down_inject)

        monkeypatch.setattr(hc_verify_read, "_probe_case", _fail_fused_at_32)
        monkeypatch.setattr(mx.metal, "is_available", lambda: True)
        hc_verify_read._STATE.update(
            installed=True,
            rows=(16,),
            eager_rows={hc_verify_read.EAGER_VERIFY: (16,), hc_verify_read.EAGER_PLAIN: ()},
            dtype=mx.bfloat16,
            geometry=(4, 64, 32),
            prequant_q8=False,
            fused_di_disabled=set(),
        )
        ext_res = hc_verify_read.extend(tm, (32,))
        assert isinstance(ext_res, dict) and 32 in hc_verify_read._STATE["rows"]
        assert 32 in hc_verify_read._STATE["fused_di_disabled"]
        assert 16 not in hc_verify_read._STATE["fused_di_disabled"]
        assert hc_verify_read._engaged_dispatch_count(32, hc_verify_read.COMPILED) == 6
        assert hc_verify_read._engaged_dispatch_count(16, hc_verify_read.COMPILED) == 5
    finally:
        hc_verify_read.reset_for_tests()


def test_offline_air_hc_down_gate_inject_fused() -> None:
    """Offline AIR compile _DOWN_GATE_INJECT_FUSED_SOURCE across Metal 2.3, 3.1, 4.0."""
    src_tmpl = hc_verify_read._DOWN_GATE_INJECT_FUSED_SOURCE
    assert "size_t" in src_tmpl
    assert "#pragma clang fp contract(off)" in src_tmpl

    compiled = 0
    for rows in (16, 24, 32, 48, 64):
        for lowrank in (256, 320):
            hc = 4
            assert 256 <= M1_MAX_THREADS
            for std, dtypes in (
                ("macos-metal2.3", ("half",)),
                ("metal3.1", ("half", "bfloat")),
                ("metal4.0", ("half", "bfloat")),
            ):
                for tname in dtypes:
                    hdr = hc_verify_read._header(hc, 2048, lowrank, 1e-6) + hc_verify_read._COMMON
                    full_src = (
                        "#include <metal_stdlib>\nusing namespace metal;\n"
                        f"using T = {tname};\n"
                        f"{hdr}\n"
                        f"constant constexpr int ROWS = {rows};\n"
                        "#define HC_HAS_INJECT 1\n"
                        "kernel void hc_down_gate_inject_fused(\n"
                        "    const device T* down_inject_raw [[buffer(0)]],\n"
                        "    const device T* sigmoid [[buffer(1)]],\n"
                        "    device T* mix [[buffer(2)]],\n"
                        "    device T* inject [[buffer(3)]],\n"
                        "    uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n"
                        f"{src_tmpl}\n"
                        "}\n"
                    )
                    _compile_metal_offline(
                        full_src,
                        std=std,
                        label=f"hc_down_gate_inject_fused_M{rows}_L{lowrank}_{tname}",
                    )
                    compiled += 1
    assert compiled == 50


# ---------------------------------------------------------------------------
# 3. Lossless M5 NAX (M=17..64) + Extended 1-launch route_logits_shared
# ---------------------------------------------------------------------------


def _make_affine_moe_block(layer_id: int, *, bits: int = 8, group_size: int = 64, dtype=mx.bfloat16) -> Any:
    """Synthetic affine Lossless Qwen4SparseMoeBlock for CPU gate/extend verification."""
    hidden, inter, shared_inter, num_experts, top_k = 64, 64, 64, 8, 2
    packed_in = (hidden * bits) // 32
    packed_inter = (inter * bits) // 32
    groups_in = hidden // group_size
    groups_inter = inter // group_size

    def _qproj(out_f: int, in_f: int, expert_dim: int | None = None, tag: int = 0):
        p_in = (in_f * bits) // 32
        g_in = in_f // group_size
        shape_w = (expert_dim, out_f, p_in) if expert_dim is not None else (out_f, p_in)
        shape_s = (expert_dim, out_f, g_in) if expert_dim is not None else (out_f, g_in)
        w = mx.full(shape_w, tag, dtype=mx.uint32)
        s = mx.full(shape_s, 0.01, dtype=dtype)
        b = mx.zeros(shape_s, dtype=dtype)
        mx.eval(w, s, b)
        return SimpleNamespace(weight=w, scales=s, biases=b, bits=bits, group_size=group_size, mode="affine")

    gate_w = mx.zeros((num_experts, hidden), dtype=dtype)
    se_gate_w = mx.zeros((1, hidden), dtype=dtype)
    mx.eval(gate_w, se_gate_w)

    switch_mlp = SimpleNamespace(
        gate_proj=_qproj(inter, hidden, num_experts, tag=layer_id),
        up_proj=_qproj(inter, hidden, num_experts, tag=layer_id),
        down_proj=_qproj(hidden, inter, num_experts, tag=layer_id),
    )
    shared_expert = SimpleNamespace(
        gate_proj=_qproj(shared_inter, hidden),
        up_proj=_qproj(shared_inter, hidden),
        down_proj=_qproj(hidden, shared_inter),
    )

    class _FakeAffineMoe:
        def __init__(self) -> None:
            self.layer_id = layer_id
            self.top_k = top_k
            self.num_experts = num_experts
            self.gate = SimpleNamespace(weight=gate_w)
            self.shared_expert_gate = SimpleNamespace(weight=se_gate_w)
            self.shared_expert = shared_expert
            self.switch_mlp = switch_mlp

        def __call__(self, x: mx.array) -> mx.array:
            return mx.full(x.shape, 1.0, dtype=x.dtype)

    return _FakeAffineMoe()


def test_lossless_m5_nax_gate_fail_closed_and_m1_m4_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M5 Lossless NAX unlocks ONLY at M=17..64, fails closed per-layer/width, keeps M<=16 untouched."""
    assert moe_grouped_verify.LOSSLESS_STAGED_NAX_MIN_ROWS == 17
    dtype = mx.bfloat16
    geom = moe_grouped_verify.GroupedMoeGeometry(
        hidden=2048,
        num_experts=256,
        top_k=8,
        inter=512,
        shared_inter=512,
        hc_count=4,
        norm_topk_prob=True,
    )
    packing = moe_grouped_verify.GroupedMoePacking(
        router_bits=8,
        router_group=64,
        routed_bits=8,
        routed_group=64,
        shared_bits=8,
        shared_group=64,
        shared_gate_bits=8,
        shared_gate_group=64,
    )
    fail_staged_targets: set[tuple[int, int]] = set()
    fail_wide_fused_route_widths: set[int] = set()

    def _make_affine_block(layer_id: int) -> Any:
        tag_w = mx.full((1, 1, 1), layer_id, dtype=mx.uint32)
        dummy_s = mx.ones((1, 1, 1), dtype=dtype)
        dummy_b = mx.zeros((1, 1, 1), dtype=dtype)
        sdown_w = mx.zeros((geom.hidden, geom.shared_inter // 4), dtype=mx.uint32)
        sdown_s = mx.zeros((geom.hidden, geom.shared_inter // 64), dtype=dtype)
        sdown_b = mx.zeros((geom.hidden, geom.shared_inter // 64), dtype=dtype)
        mx.eval(tag_w, dummy_s, dummy_b, sdown_w, sdown_s, sdown_b)
        gate = SimpleNamespace(weight=tag_w, scales=dummy_s, biases=dummy_b, mode="affine")
        sgate = SimpleNamespace(weight=tag_w, scales=dummy_s, biases=dummy_b, mode="affine")
        shared = SimpleNamespace(
            gu_weight=tag_w,
            gu_scales=dummy_s,
            gu_biases=dummy_b,
            down_proj=SimpleNamespace(weight=sdown_w, scales=sdown_s, biases=sdown_b),
        )
        sw = SimpleNamespace(
            gu_weight=tag_w,
            gu_scales=dummy_s,
            gu_biases=dummy_b,
            down_proj=SimpleNamespace(weight=tag_w, scales=dummy_s, biases=dummy_b),
        )
        return SimpleNamespace(
            layer_id=layer_id,
            gate=gate,
            shared_expert_gate=sgate,
            shared_expert=shared,
            switch_mlp=sw,
        )

    def _dummy_groups(rows: int) -> moe_grouped_verify.ExpertGroups:
        pairs = rows * geom.top_k
        return moe_grouped_verify.ExpertGroups(
            unique_experts=mx.zeros((pairs,), dtype=mx.uint32),
            pair_offsets=mx.zeros((pairs + 1,), dtype=mx.uint32),
            pair_indices=mx.zeros((pairs,), dtype=mx.uint32),
            num_unique=mx.array([1], dtype=mx.uint32),
            indirect_grid=mx.array([16, 1, 1, 32, 1, 1], dtype=mx.uint32),
        )

    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED_DOWN", raising=False)
    monkeypatch.delenv(moe_staged_nax.ENV_MOE_STAGED_NAX, raising=False)
    monkeypatch.delenv(moe_staged_nax.ENV_MOE_STAGED_NAX_MIN_ROWS, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(
        mx.fast,
        "metal_kernel",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no GPU")),
    )
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(moe_staged_nax, "available", lambda: True)
    monkeypatch.setattr(moe_staged_nax, "serves", lambda *a, **kw: True)
    monkeypatch.setattr(moe_grouped_verify, "_block_contract_reason", lambda *a, **kw: None)
    monkeypatch.setattr(moe_grouped_verify, "packing_of", lambda blk: packing)
    monkeypatch.setattr(moe_grouped_verify, "geometry_of", lambda blk, **kw: geom)
    monkeypatch.setattr(moe_grouped_verify, "_stream_dtype_of", lambda blk: dtype)
    monkeypatch.setattr(moe_grouped_verify, "_prime_routed_views", lambda blk: None)
    monkeypatch.setattr(
        moe_grouped_verify,
        "_cached_routed_views",
        lambda blk, **kw: (
            (blk.switch_mlp.gu_weight, blk.switch_mlp.gu_scales, blk.switch_mlp.gu_biases),
            (blk.switch_mlp.down_proj.weight, blk.switch_mlp.down_proj.scales, blk.switch_mlp.down_proj.biases),
        ),
    )
    monkeypatch.setattr(
        moe_grouped_verify,
        "_tables_for_context",
        lambda dt, ctx: (mx.zeros((1,), dtype=dt), mx.zeros((1,), dtype=dt)),
    )
    monkeypatch.setattr(moe_grouped_verify, "_run_in_context", lambda ctx, fn, *args: fn(*args))
    monkeypatch.setattr(moe_grouped_verify, "_stock_block_forward", lambda blk, x, h, i: mx.ones_like(x))

    # Stub kernels on CPU so we verify the exact Lossless eligibility / probe / fail-closed control plane.
    def _stub_route_logits(flat_x, *a, allow_wide_fused: bool = True, **kw):
        m = int(flat_x.shape[0])
        # Simulate a 1-ULP BF16 GPU qmm_t diff (0.008 on col 0): fails Class A bits_equal on scalar,
        # while staying inside Class C staged_nax tolerance (max_err <= 2e-2, mean_err <= 1e-3)!
        val = 1.0 if (allow_wide_fused and m in fail_wide_fused_route_widths) else 0.0
        return mx.full((m, geom.num_experts), val, dtype=dtype), mx.zeros((m,), dtype=dtype)

    def _stub_route_shared(flat_x, *a, allow_wide_fused: bool = True, **kw):
        m = int(flat_x.shape[0])
        val = 1.0 if (allow_wide_fused and m in fail_wide_fused_route_widths) else 0.0
        return (
            mx.full((m, geom.num_experts), val, dtype=dtype),
            mx.zeros((m,), dtype=dtype),
            mx.zeros((m, geom.shared_inter), dtype=dtype),
        )

    def _stub_route_tail(logits, *a, **kw):
        m = int(logits.shape[0])
        tag = float(logits[0, 0].item())
        return (
            mx.zeros((m, geom.top_k), dtype=mx.uint32),
            mx.full((m, geom.top_k), (1.0 + 0.008 * tag) / geom.top_k, dtype=mx.float32),
            mx.ones((m,), dtype=mx.float32),
            _dummy_groups(m),
        )

    def _stub_route_tail_with_shared(logits, *a, **kw):
        m = int(logits.shape[0])
        tag = float(logits[0, 0].item())
        return (
            mx.zeros((m, geom.top_k), dtype=mx.uint32),
            mx.full((m, geom.top_k), (1.0 + 0.008 * tag) / geom.top_k, dtype=mx.float32),
            mx.zeros((m, geom.hidden), dtype=dtype),
            _dummy_groups(m),
        )

    def _stub_grouped_glu(flat_x, *a, **kw):
        return mx.ones((int(flat_x.shape[0]), geom.top_k, geom.inter), dtype=dtype)

    def _stub_grouped_glu_shared(flat_x, *a, **kw):
        m = int(flat_x.shape[0])
        return mx.ones((m, geom.top_k, geom.inter), dtype=dtype), mx.zeros((m, geom.shared_inter), dtype=dtype)

    def _stub_grouped_down(h, *a, out_dtype=mx.float32, **kw):
        return mx.ones((int(h.shape[0]), geom.top_k, geom.hidden), dtype=out_dtype)

    def _apply_one_col_ulp(base: mx.array, route_scores: mx.array | None) -> mx.array:
        if route_scores is None:
            return base.astype(dtype)
        # Apply route_scores delta ONLY on column 0 so 1-ULP diff (0.008) fails Class A bits_equal
        # while mean_err = 0.008 / 2048 = 4e-6 stays well inside Class C staged_nax tolerance!
        delta = (mx.sum(route_scores, axis=1, keepdims=True) - 1.0).astype(mx.float32)
        col_mask = (mx.arange(geom.hidden) == 0).astype(mx.float32)[None, :]
        return (base.astype(mx.float32) + delta * col_mask).astype(dtype)

    def _stub_fused_down(h, *a, route_scores=None, **kw):
        m = int(h.shape[0])
        return _apply_one_col_ulp(mx.ones((m, geom.hidden), dtype=mx.float32), route_scores)

    def _stub_reduce(routed_y, route_scores, *a, **kw):
        return _apply_one_col_ulp(mx.mean(routed_y, axis=1), route_scores)

    def _stub_reduce_pre(routed_y, route_scores, *a, **kw):
        return _apply_one_col_ulp(mx.mean(routed_y, axis=1), route_scores)

    def _stub_snax_gu(flat_x, *a, **kw):
        return mx.ones((int(flat_x.shape[0]), geom.top_k, geom.inter), dtype=dtype)

    def _stub_snax_down(h, rdown_w, *a, rows: int, out_dtype=mx.float32, **kw):
        lid = int(rdown_w[0, 0, 0].item())
        val = 5.0 if (lid, int(rows)) in fail_staged_targets else 1.0
        return mx.full((int(rows), geom.top_k, geom.hidden), val, dtype=out_dtype)

    def _stub_snax_down_fused(h, rdown_w, *a, rows: int, **kw):
        lid = int(rdown_w[0, 0, 0].item())
        val = 5.0 if (lid, int(rows)) in fail_staged_targets else 1.0
        return mx.full((int(rows), geom.hidden), val, dtype=dtype)

    monkeypatch.setattr(moe_grouped_verify, "route_logits", _stub_route_logits)
    monkeypatch.setattr(moe_grouped_verify, "route_logits_shared", _stub_route_shared)
    monkeypatch.setattr(moe_grouped_verify, "route_tail_grouped", _stub_route_tail)
    monkeypatch.setattr(moe_grouped_verify, "route_tail_grouped_with_shared_down", _stub_route_tail_with_shared)
    monkeypatch.setattr(moe_grouped_verify, "grouped_routed_glu", _stub_grouped_glu)
    monkeypatch.setattr(moe_grouped_verify, "grouped_routed_glu_shared", _stub_grouped_glu_shared)
    monkeypatch.setattr(moe_grouped_verify, "grouped_routed_down", _stub_grouped_down)
    monkeypatch.setattr(moe_grouped_verify, "fused_routed_down_shared", _stub_fused_down)
    monkeypatch.setattr(moe_grouped_verify, "reduce_shared_residual", _stub_reduce)
    monkeypatch.setattr(moe_grouped_verify, "reduce_precomputed_shared_residual", _stub_reduce_pre)
    monkeypatch.setattr(moe_staged_nax, "moe_staged_nax_gate_up_glu", _stub_snax_gu)
    monkeypatch.setattr(moe_staged_nax, "moe_staged_nax_down", _stub_snax_down)
    monkeypatch.setattr(moe_staged_nax, "moe_staged_nax_down_fused", _stub_snax_down_fused)
    monkeypatch.setattr(
        mx,
        "quantized_matmul",
        lambda x_in, *a, **kw: mx.zeros((int(x_in.shape[0]), geom.hidden), dtype=dtype),
    )

    def _run_forward(blk: Any, m: int) -> set[str]:
        x = mx.ones((1, m, geom.hidden), dtype=dtype)
        with launch_cuts.capture_forward() as routes:
            out = moe_grouped_verify.forward(blk, x, down_mode="auto")
            mx.eval(out)
        assert moe_grouped_verify.CUT in routes.used
        return set(routes.used)

    saved_report = dict(moe_grouped_verify._REPORT)
    try:
        moe_grouped_verify.reset_state()
        blk0 = _make_affine_block(0)
        blk1 = _make_affine_block(1)
        layers = [SimpleNamespace(mlp=blk0), SimpleNamespace(mlp=blk1)]

        # 1. Boot install at M=1..16 (Lossless, smode=False): M<=16 MUST NOT unlock staged_nax!
        rep = moe_grouped_verify.install(layers, rows=(1, 4, 8, 16))
        assert rep["bound"] == 2
        assert rep.get("staged_nax_rows", ()) == ()
        assert getattr(blk0, moe_grouped_verify._STAGED_NAX_ROWS_ATTR, frozenset()) == frozenset()
        assert "moe_staged_nax" not in _run_forward(blk0, 4)
        assert "moe_staged_nax" not in _run_forward(blk0, 16)

        # 2. Extend Lossless to M=24 with layer 0 failing staged_nax probe:
        #    layer 0 fails CLOSED to scalar SIMT; layer 1 unlocks Lossless M5 NAX!
        fail_staged_targets.add((0, 24))
        ext24 = moe_grouped_verify.extend(layers, rows=(24,))
        assert ext24["extended"] == 2
        assert ext24["declined"] == {}
        assert "moe_staged_nax" not in _run_forward(blk0, 24)
        assert "moe_staged_nax" in _run_forward(blk1, 24)
        assert getattr(blk0, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset()
        assert getattr(blk1, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset({24})

        # 3. Extend Lossless to M=17, 32, 64: BOTH layers unlock M5 NAX at 17, 32, 64!
        #    Also simulate GPU qmm_t 1-ULP diff on scalar fused route at M=32 to prove
        #    scalar falls back to allow_wide_fused_route=False while staged_nax STILL unlocks!
        fail_wide_fused_route_widths.add(32)
        ext_wide = moe_grouped_verify.extend(layers, rows=(17, 32, 64))
        assert ext_wide["extended"] == 2
        assert ext_wide["declined"] == {}
        for m_ok in (17, 32, 64):
            assert "moe_staged_nax" in _run_forward(blk0, m_ok)
            assert "moe_staged_nax" in _run_forward(blk1, m_ok)
        # Layer 0 still fails closed at M=24; M=16 still untouched!
        assert "moe_staged_nax" not in _run_forward(blk0, 24)
        assert "moe_staged_nax" not in _run_forward(blk0, 16)
        # M=32 scalar wide-fused route was declined, M=64 kept wide-fused route!
        assert 32 not in getattr(blk0, moe_grouped_verify._WIDE_FUSED_ROUTE_ROWS_ATTR)
        assert 64 in getattr(blk0, moe_grouped_verify._WIDE_FUSED_ROUTE_ROWS_ATTR)

        # 4. Kill switch MTPLX_MOE_STAGED_NAX=0 disables Lossless M5 NAX immediately!
        monkeypatch.setenv(moe_staged_nax.ENV_MOE_STAGED_NAX, "0")
        assert "moe_staged_nax" not in _run_forward(blk0, 64)
        monkeypatch.delenv(moe_staged_nax.ENV_MOE_STAGED_NAX, raising=False)
        assert "moe_staged_nax" in _run_forward(blk0, 64)

        # 5. Non-NAX Mac (M1-M4 / MTPLX_FORCE_GPU_FAMILY_FALLBACK=1) disables Lossless M5 NAX!
        monkeypatch.undo()
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
        monkeypatch.setattr(mx.metal, "is_available", lambda: True)
        monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
        assert moe_staged_nax.available() is False
        assert moe_staged_nax.enabled(smode=True) is False
    finally:
        moe_grouped_verify._REPORT.clear()
        moe_grouped_verify._REPORT.update(saved_report)


def test_route_logits_shared_wide_single_launch_and_offline_air(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M=17..64 routes via single fused Metal kernel on GPU and compiles cleanly on Metal 2.3/3.1/4.0."""
    # 1. Verify route_logits_shared calls the SINGLE fused kernel at M=17..64 when default device is GPU.
    kernel_calls: list[tuple[int, int, int]] = []

    def _fake_rls_kernel(
        rows, hidden, num_experts, shared_inter,
        router_bits, router_group, shared_bits, shared_group,
        shared_gate_bits, shared_gate_group, dtype,
        prerotate_h32=False, has_h32_signs=False,
    ):
        def _run(*, inputs, output_shapes, output_dtypes, **kw):
            kernel_calls.append((int(rows), int(num_experts), int(shared_inter)))
            return tuple(mx.zeros(s, dtype=d) for s, d in zip(output_shapes, output_dtypes))

        return _run, ((1, 1, 1), (256, 1, 1))

    monkeypatch.setattr(moe_grouped_verify, "_route_logits_shared_kernel", _fake_rls_kernel)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)

    hidden, num_experts, shared_inter, bits, gs = 64, 8, 64, 8, 64
    p_in = (hidden * bits) // 32
    g_in = hidden // gs
    r_pack = (
        mx.zeros((num_experts, p_in), dtype=mx.uint32),
        mx.zeros((num_experts, g_in), dtype=mx.bfloat16),
        mx.zeros((num_experts, g_in), dtype=mx.bfloat16),
    )
    g_pack = (
        mx.zeros((1, p_in), dtype=mx.uint32),
        mx.zeros((1, g_in), dtype=mx.bfloat16),
        mx.zeros((1, g_in), dtype=mx.bfloat16),
    )
    sgu_pack = (
        mx.zeros((2 * shared_inter, p_in), dtype=mx.uint32),
        mx.zeros((2 * shared_inter, g_in), dtype=mx.bfloat16),
        mx.zeros((2 * shared_inter, g_in), dtype=mx.bfloat16),
    )
    silu_tbl = mx.zeros((65536,), dtype=mx.bfloat16)
    geom = moe_grouped_verify.GroupedMoeGeometry(
        hidden=hidden,
        inter=shared_inter,
        num_experts=num_experts,
        top_k=2,
        norm_topk_prob=True,
        shared_inter=shared_inter,
    )
    packing = moe_grouped_verify.GroupedMoePacking(
        router_bits=bits,
        router_group=gs,
        routed_bits=bits,
        routed_group=gs,
        shared_bits=bits,
        shared_group=gs,
        shared_gate_bits=bits,
        shared_gate_group=gs,
    )

    for m in (16, 17, 24, 32, 48, 64):
        x = mx.zeros((m, hidden), dtype=mx.bfloat16)
        kernel_calls.clear()
        outs = moe_grouped_verify.route_logits_shared(
            x, r_pack, g_pack, sgu_pack, silu_tbl, packing=packing, geom=geom
        )
        assert len(outs) == 3
        assert tuple(outs[0].shape) == (m, num_experts)
        assert tuple(outs[1].shape) == (m,)
        assert tuple(outs[2].shape) == (m, shared_inter)
        # Exactly ONE fused kernel launch (not 4 split dispatches)!
        assert kernel_calls == [(m, num_experts, shared_inter)]

    # 2. Offline AIR compile route_logits_shared_standalone_metal across M=16..64, Q4/Q8,
    #    BF16/FP16, prerotate=False/True, Metal 2.3/3.1/4.0!
    compiled = 0
    for rows in (16, 17, 24, 32, 48, 64):
        for bits_c, gs_c in ((4, 32), (8, 64)):
            for prerot in (False, True):
                if prerot and rows not in (16, 24, 64):
                    continue
                for std, dtypes in (
                    ("macos-metal2.3", (mx.float16,)),
                    ("metal3.1", (mx.float16, mx.bfloat16)),
                    ("metal4.0", (mx.float16, mx.bfloat16)),
                ):
                    for dt in dtypes:
                        src, _grid, tg = moe_grouped_verify.route_logits_shared_standalone_metal(
                            rows=rows,
                            hidden=2048,
                            num_experts=256,
                            shared_inter=512,
                            router_bits=8,
                            router_group=64,
                            shared_bits=bits_c,
                            shared_group=gs_c,
                            shared_gate_bits=8,
                            shared_gate_group=64,
                            dtype=dt,
                            prerotate_h32=prerot,
                            has_h32_signs=prerot,
                        )
                        tg_total = tg[0] * tg[1] * tg[2]
                        assert tg_total <= M1_MAX_THREADS
                        assert "size_t" in src
                        _compile_metal_offline(
                            src,
                            std=std,
                            label=f"route_logits_shared_M{rows}_b{bits_c}_pr{int(prerot)}_{dt}",
                        )
                        compiled += 1
    assert compiled >= 80


# ---------------------------------------------------------------------------
# 4. Fused _PagedGraphCache scatter & pooled row (BF16/FP16, B=1..64, COW, AIR)
# ---------------------------------------------------------------------------


def _make_stub_indexer(d_idx: int, dtype: mx.Dtype) -> Any:
    import mlx.nn as nn

    ln = nn.LayerNorm(d_idx, affine=True, bias=False)
    ln.weight = mx.ones((d_idx,), dtype=dtype)
    inv_freq = mx.power(10000.0, -mx.arange(0, d_idx // 2, 2, dtype=mx.float32) / (d_idx // 2))
    mx.eval(ln.weight, inv_freq)
    return SimpleNamespace(
        k_layernorm=ln,
        _inv_freq=inv_freq,
        _rope_attention_scaling=1.0,
        _mrope_axes=None,
    )


def _unfused_paged_step_reference(
    k_pages: mx.array,
    v_pages: mx.array,
    raw_pages: mx.array,
    pooled_pages: mx.array,
    k_new: mx.array,
    v_new: mx.array,
    raw_new: mx.array,
    offsets: mx.array,
    write_pid_0: mx.array,
    write_pid_1: mx.array,
    indexer: Any,
    *,
    page_size: int,
    ratio: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Exact unfused multi-dim MLX reference for write_raw_batched + compiled_pool + update_kv_batched."""
    from mtplx.models import qwen4_exp as q4

    width = int(raw_new.shape[1])
    bpp = page_size // ratio
    kp = mx.array(k_pages)
    vp = mx.array(v_pages)
    rp = mx.array(raw_pages)
    pp = mx.array(pooled_pages)

    col = offsets[:, None] + mx.arange(width)[None, :]
    lp = col // page_size
    ip = col - lp * page_size
    if width == 1:
        pids = write_pid_0[:, None]
    else:
        base_lp = offsets // page_size
        pids = mx.where(lp == base_lp[:, None], write_pid_0[:, None], write_pid_1[:, None])

    # 1. Unfused multi-dim raw scatter
    rp[pids, ip, :] = raw_new

    # 2. Unfused pooled row (block at offsets // ratio in write_pid_0)
    block = offsets // ratio
    bp = block - (block // bpp) * bpp
    start_in_page = bp * ratio
    raw_blk = rp[write_pid_0[:, None], start_in_page[:, None] + mx.arange(ratio)[None, :], :]
    avg = raw_blk.astype(mx.float32).mean(axis=1, keepdims=True).astype(raw_blk.dtype)
    start = block * ratio
    pooled = q4._apply_partial_rope_batched(
        indexer.k_layernorm(avg),
        start[:, None],
        indexer._inv_freq,
        indexer._rope_attention_scaling,
    )
    pp[write_pid_0, bp, :] = pooled[:, 0, :]

    # 3. Unfused multi-dim KV scatter
    h_idx = mx.arange(int(k_new.shape[1]))[None, :, None]
    kp[pids[:, None, :], h_idx, ip[:, None, :], :] = k_new
    vp[pids[:, None, :], h_idx, ip[:, None, :], :] = v_new
    mx.eval(kp, vp, rp, pp)
    return kp, vp, rp, pp


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("batch_size", [1, 8, 16, 32, 64])
@pytest.mark.parametrize("width", [1, 4])
def test_paged_graph_cache_fused_scatter_bit_exact_and_cow_safe(
    dtype: mx.Dtype, batch_size: int, width: int
) -> None:
    """Verify fused _PagedGraphCache scatter + pooled row matches reference bit-for-bit across B=1..64."""
    page_size = 16
    ratio = 4
    h_kv = 2
    d_kv = 32
    d_idx = 32
    indexer = _make_stub_indexer(d_idx, dtype)
    # Reserve 2 immutable shared prefix pages (0, 1) + 2 private pages per lane (power-of-2 pool_cap
    # matching real PagedBatchedQSACache geometric bucketing so MLX allocates exact-size buffers).
    min_pages = 2 + 2 * batch_size + 4
    pool_cap = 1 << (min_pages - 1).bit_length()

    keys = mx.random.split(mx.random.key(500 + batch_size * 7 + width), 8)
    k_init = (0.5 * mx.random.normal((pool_cap, h_kv, page_size, d_kv), key=keys[0])).astype(dtype)
    v_init = (0.5 * mx.random.normal((pool_cap, h_kv, page_size, d_kv), key=keys[1])).astype(dtype)
    r_init = (0.5 * mx.random.normal((pool_cap, page_size, d_idx), key=keys[2])).astype(dtype)
    p_init = (0.5 * mx.random.normal((pool_cap, page_size // ratio, d_idx), key=keys[3])).astype(dtype)

    k_new = (0.5 * mx.random.normal((batch_size, h_kv, width, d_kv), key=keys[4])).astype(dtype)
    v_new = (0.5 * mx.random.normal((batch_size, h_kv, width, d_kv), key=keys[5])).astype(dtype)
    r_new = (0.5 * mx.random.normal((batch_size, width, d_idx), key=keys[6])).astype(dtype)

    # Mix offsets so lanes hit:
    # - exact block end (15 + 1 = 16, 12 + 4 = 16)
    # - mid-block (17 + 1 = 18)
    # - page boundary crossing (offset = 14 with W=4 -> positions 14,15 in w0 and 16,17 in w1!)
    # - exact page start after boundary (offset = 16)
    offset_patterns = [15, 14, 12, 17, 13, 16, 19, 30]
    offs_list = [offset_patterns[b % len(offset_patterns)] for b in range(batch_size)]
    w0_list = [2 + 2 * b for b in range(batch_size)]
    w1_list = [2 + 2 * b + 1 for b in range(batch_size)]
    pt_list = [[0, 1, w0_list[b], w1_list[b]] for b in range(batch_size)]

    offsets_mx = mx.array(offs_list, dtype=mx.int32)
    w0_mx = mx.array(w0_list, dtype=mx.int32)
    w1_mx = mx.array(w1_list, dtype=mx.int32)
    pt_mx = mx.array(pt_list, dtype=mx.int32)
    mx.eval(k_init, v_init, r_init, p_init, k_new, v_new, r_new, offsets_mx, w0_mx, w1_mx, pt_mx)

    # Snapshot immutable shared COW pages 0 and 1 BEFORE step.
    shared_snap = (
        _bits16(k_init[:2]),
        _bits16(v_init[:2]),
        _bits16(r_init[:2]),
        _bits16(p_init[:2]),
    )

    exp_k, exp_v, exp_r, exp_p = _unfused_paged_step_reference(
        k_init, v_init, r_init, p_init,
        k_new, v_new, r_new,
        offsets_mx, w0_mx, w1_mx,
        indexer,
        page_size=page_size, ratio=ratio,
    )

    # Run fused _PagedGraphCache inside mx.compile (testing both bit-exactness AND in-place donation!).
    def _fused_step(kp, vp, rp, pp, kn, vn, rn, offs, pt, w0, w1):
        pgc = _PagedGraphCache(
            (kp, vp, rp, pp),
            offs,
            None,
            4 * (page_size // ratio),
            ratio,
            page_size=page_size,
            page_table=pt,
            write_pid_0=w0,
            write_pid_1=w1,
            dense_cap=4 * page_size,
        )
        pgc.write_raw_batched(rn)
        pgc.compiled_pool(indexer, width)
        pgc.update_kv_batched(kn, vn)
        return pgc.leaves()

    compiled_fn = mx.compile(_fused_step)
    from mtplx.engine import runtime as eng_rt

    eng = eng_rt.engine()

    def _buf_ptrs(xs: tuple[mx.array, ...]) -> tuple[int, ...]:
        return tuple(int(r.ptr) for r in eng.describe(list(xs)))

    # Give compiled_fn sole ownership of freshly allocated non-view bank arrays to verify in-place donation!
    zero_s = mx.array(0, dtype=dtype)
    kb = mx.contiguous(k_init + zero_s)
    vb = mx.contiguous(v_init + zero_s)
    rb = mx.contiguous(r_init + zero_s)
    pb = mx.contiguous(p_init + zero_s)
    mx.eval(kb, vb, rb, pb)
    mx.synchronize(mx.cpu)
    pre_ptrs = _buf_ptrs((kb, vb, rb, pb))
    # Release local aliases before eval so MLX donates buffers in-place.
    got_k, got_v, got_r, got_p = compiled_fn(
        kb, vb, rb, pb, k_new, v_new, r_new, offsets_mx, pt_mx, w0_mx, w1_mx
    )
    del kb, vb, rb, pb
    mx.eval(got_k, got_v, got_r, got_p)

    # Bit-exact parity across ALL 4 paged banks!
    np.testing.assert_array_equal(_bits16(got_k), _bits16(exp_k))
    np.testing.assert_array_equal(_bits16(got_v), _bits16(exp_v))
    np.testing.assert_array_equal(_bits16(got_r), _bits16(exp_r))
    np.testing.assert_array_equal(_bits16(got_p), _bits16(exp_p))

    # Zero mutation on shared immutable COW prefix pages 0 and 1!
    np.testing.assert_array_equal(_bits16(got_k[:2]), shared_snap[0])
    np.testing.assert_array_equal(_bits16(got_v[:2]), shared_snap[1])
    np.testing.assert_array_equal(_bits16(got_r[:2]), shared_snap[2])
    np.testing.assert_array_equal(_bits16(got_p[:2]), shared_snap[3])

    # Verify zero-copy in-place donation on steady-state compiled replay across ALL 4 paged banks!
    # (On round 1, an oversized cached allocator buffer from prior unrelated allocations may shrink to
    # exact size; round 2 verifies steady-state in-place donation with exact-size bank buffers.)
    rnd1_ptrs = _buf_ptrs((got_k, got_v, got_r, got_p))
    got2 = compiled_fn(
        got_k, got_v, got_r, got_p, k_new, v_new, r_new, offsets_mx, pt_mx, w0_mx, w1_mx
    )
    del got_k, got_v, got_r, got_p
    mx.eval(*got2)
    rnd2_ptrs = _buf_ptrs(got2)
    assert rnd2_ptrs == rnd1_ptrs, f"Paged scatter broke in-place donation: {rnd1_ptrs} != {rnd2_ptrs}"
    got_k = got2[0]

    # Verify PagedPageOffsets replay window covers ONLY writable pids (never shared pages 0, 1).
    win = PagedPageOffsets((1, 2) if width > 1 else (1,))
    win_inputs = [got_k, w0_mx, w1_mx] if width > 1 else [got_k, w0_mx]
    chunks = win.chunks(win_inputs, tuple(got_k.shape), int(got_k.dtype.size))
    assert len(chunks) > 0
    assert 0 not in w0_list and 1 not in w0_list
    assert 0 not in w1_list and 1 not in w1_list


def test_offline_air_paged_scatter_and_pooled_row_kernels() -> None:
    """Offline AIR compile paged_scatter_indices + paged_pooled_row across Metal 2.3, 3.1, 4.0."""
    compiled = 0
    # 1. paged_scatter_indices_standalone_metal (int32/uint32 index math -> Metal 2.3, 3.1, 4.0)
    for batch in (1, 8, 16, 32, 64):
        for width, has_pid1 in ((1, False), (4, True)):
            src, grid, tg = paged_scatter_indices_standalone_metal(
                batch, 2, width, 256, 4, has_pid1=has_pid1
            )
            tg_total = tg[0] * tg[1] * tg[2]
            assert tg_total <= 256 and tg_total <= M1_MAX_THREADS
            assert grid[0] >= batch * 2 * width
            assert "size_t" in src
            for std in ("macos-metal2.3", "metal3.1", "metal4.0"):
                _compile_metal_offline(
                    src,
                    std=std,
                    label=f"paged_scatter_indices_B{batch}_W{width}_p1{int(has_pid1)}",
                )
                compiled += 1

    # 2. paged_pooled_row_standalone_metal (BF16 & FP16, spellings/rotations/amp/delta, Metal 2.3/3.1/4.0)
    for sum_spelling, rotation in ((0, 0), (1, 0), (2, 1)):
        for has_delta, amp in ((False, False), (True, True)):
            if sum_spelling != 0 and has_delta:
                continue
            for std, dtypes in (
                ("macos-metal2.3", (mx.float16,)),
                ("metal3.1", (mx.float16, mx.bfloat16)),
                ("metal4.0", (mx.float16, mx.bfloat16)),
            ):
                for dt in dtypes:
                    src, tg = paged_pooled_row_standalone_metal(
                        dt,
                        head_dim=128,
                        half=32,
                        ratio=4,
                        bpp=64,
                        amp=amp,
                        has_delta=has_delta,
                        sum_spelling=sum_spelling,
                        rotation=rotation,
                    )
                    tg_total = tg[0] * tg[1] * tg[2]
                    assert tg_total <= 256 and tg_total <= M1_MAX_THREADS
                    assert "size_t" in src
                    _compile_metal_offline(
                        src,
                        std=std,
                        label=f"paged_pooled_row_sp{sum_spelling}_rot{rotation}_d{int(has_delta)}_{dt}",
                    )
                    compiled += 1
    assert compiled >= 50


# ---------------------------------------------------------------------------
# 5. R1 review fixes: Lossless raw expert output probe, wide router fallback,
#    and hc_verify_read.read_rows public signature lock
# ---------------------------------------------------------------------------


def _build_qwen4_hc_decoder_layer_fixture(dt: mx.Dtype, *, lut: bool) -> Any:
    """Build a synthetic Qwen4 DecoderLayer with HC + 256-expert MoE (shape-only, CPU-safe)."""
    from mtplx.models.qwen4_exp import DecoderLayer

    h, ni, k, e = 2048, 512, 8, 256

    def _affine(*shape: int) -> SimpleNamespace:
        o = (*shape[:-1], shape[-1] // 64)
        return SimpleNamespace(
            mode="affine",
            bits=8,
            group_size=64,
            weight=mx.zeros((*shape[:-1], shape[-1] // 4), mx.uint32),
            scales=mx.ones(o, dt),
            biases=mx.zeros(o, dt),
        )

    class _CountingBlock:
        fallback = 0

        def __call__(self, x: mx.array) -> mx.array:
            self.fallback += 1
            return x

    block = _CountingBlock()
    block.num_experts = e
    block.top_k = k
    block.gate = _affine(e, h)
    block.shared_expert_gate = _affine(1, h)
    shared = _affine(2 * ni, h)
    block.shared_expert = SimpleNamespace(
        gu_weight=shared.weight,
        gu_scales=shared.scales,
        gu_biases=shared.biases,
        mode="affine",
        bits=8,
        group_size=64,
        down_proj=_affine(h, ni),
    )
    sw = SimpleNamespace(
        mode=("lut4_lm" if lut else "affine"),
        bits=(4 if lut else 8),
        group_size=(32 if lut else 64),
    )
    dn = _affine(1, h, ni)
    for key in ("weight", "scales", "biases"):
        arr = getattr(dn, key)
        setattr(dn, key, mx.broadcast_to(arr, (e, *arr.shape[1:])))
    sw.down_proj = dn
    sw.gu_scales = mx.broadcast_to(mx.ones((), dt), (e, 2 * ni, h // sw.group_size))
    if lut:
        sw.gu_lut4_weight = mx.broadcast_to(mx.zeros((), mx.uint32), (e, 2 * ni, h // 8))
    else:
        sw.gu_weight = mx.broadcast_to(mx.zeros((), mx.uint32), (e, 2 * ni, h // 4))
        sw.gu_biases = sw.gu_scales
    block.switch_mlp = sw

    layer = DecoderLayer.__new__(DecoderLayer)
    layer._no_grad = set()
    layer._training = False
    layer.is_linear = False

    def _hc(x: mx.array, pending: Any = None) -> tuple[mx.array, mx.array, mx.array]:
        return x[:, :, :h], x, mx.ones((*x.shape[:2], 4), dt)

    layer.attn_hyper_connection = _hc
    layer.mlp_hyper_connection = _hc
    layer.self_attn = lambda x, c: x
    layer.mlp = block
    return layer


def _run_m24_decoder_probe(
    monkeypatch: pytest.MonkeyPatch,
    dt: mx.Dtype,
    *,
    case: str,
    lut: bool,
    proofs: Any = None,
    ref_fault: tuple[str, str, bool] | None = None,
    cand_fault: tuple[str, bool] | None = None,
) -> dict[str, Any]:
    """Run real extend_qwen4_moe_grouped_verify + DecoderLayer(defer_combine=True) on CPU."""
    from mtplx import runtime as runtime_mod
    from mtplx.models.qwen4_exp import _hyper_residual_write

    cpu_default = mx.default_device
    assert cpu_default() == mx.cpu

    lay = _build_qwen4_hc_decoder_layer_fixture(dt, lut=lut)
    block = lay.mlp
    assert moe_grouped_verify._block_contract_reason(block, lay, rows=24) is None
    rt = SimpleNamespace(layers=[lay])
    if proofs is not None:
        rt._mtplx_moe_grouped_proofs = proofs
    checks: list[dict[str, Any]] = []
    seen_inputs: list[tuple[Any, ...]] = []
    ref_calls: list[str] = []
    ref_fault_tripped = False
    cand_fault_tripped = False
    raw_views = moe_grouped_verify._cached_routed_views
    orig_run_in_ctx = moe_grouped_verify._run_in_context

    def _value(x: mx.array, hyper: Any, inj: Any, factor: float) -> mx.array:
        blk = (x * factor).astype(x.dtype)
        with compiled_step_body():
            return _hyper_residual_write(hyper, blk, inj) if hyper is not None else blk

    def _ref(blk: Any, x: mx.array, hyper: Any, inj: Any) -> mx.array:
        nonlocal ref_fault_tripped
        kind = "raw" if hyper is None else "combined"
        ref_calls.append(kind)
        if case == "stock_error":
            raise RuntimeError("unrelated stock failure")
        if ref_fault is not None:
            point, msg, persistent = ref_fault
            if kind == point and (persistent or not ref_fault_tripped):
                ref_fault_tripped = True
                raise RuntimeError(msg)
        return _value(x, hyper, inj, 0.025)

    def _capture(context: str, fn: Any, *inputs: Any) -> mx.array:
        seen_inputs.append(inputs)
        return orig_run_in_ctx(context, fn, *inputs)

    def _route(x: mx.array, *a: Any, allow_wide_fused: bool = True, **kw: Any) -> tuple[mx.array, None, mx.array]:
        nonlocal cand_fault_tripped
        assert cpu_default() == mx.cpu
        checks.append(dict(fused=allow_wide_fused))
        if cand_fault is not None and allow_wide_fused:
            msg, persistent = cand_fault
            if persistent or not cand_fault_tripped:
                cand_fault_tripped = True
                raise RuntimeError(msg)
        if case in ("compile_affine", "compile_lut4") and allow_wide_fused:
            raise RuntimeError("controlled wide route compile refusal")
        if case == "gpu_exec_fault" and allow_wide_fused:
            raise RuntimeError("[METAL] Command buffer execution failed: GPU timeout")
        if case == "lut_persistent_mismatch":
            scale = 1.0
        elif case in ("affine_mismatch", "lut_mismatch") and allow_wide_fused:
            scale = 1.0
        else:
            scale = 0.025
        y = x * scale
        if case == "router_outlier" and allow_wide_fused:
            y = mx.where(mx.arange(x.shape[0])[:, None] == 0, y * 1.5, y)
        return y, None, mx.zeros((x.shape[0], 512), dt)

    def _tail(logits: mx.array, *a: Any, **kw: Any) -> tuple[None, mx.array, None, SimpleNamespace]:
        groups = SimpleNamespace(
            unique_experts=None,
            pair_indices=None,
            pair_offsets=None,
            num_unique=None,
            indirect_grid=None,
        )
        return None, logits, None, groups

    def _snax_down(x: mx.array, *a: Any, **kw: Any) -> mx.array:
        assert kw["out_dtype"] == mx.float32 and kw["use_int8_nax"] is False
        return x

    def _reduce(y: mx.array, scores: mx.array, shared: Any, hyper: Any, inject: Any, **kw: Any) -> mx.array:
        snax = not kw.get("exact_col_reduce", False)
        checks[-1].update(staged=snax, residual=hyper is not None)
        factor = 1.1 if (snax and case in ("residual_mask", "lut4_residual_mask")) else 1.0
        if hyper is not None:
            scores = scores.reshape(1, -1, 2048)
        return _value(scores, hyper, inject, factor)

    def _first(x: mx.array, *a: Any, **kw: Any) -> mx.array:
        return x

    with monkeypatch.context() as mp:
        mp.delenv(moe_staged_nax.ENV_MOE_STAGED_NAX, raising=False)
        mp.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
        mp.setattr(mx, "default_device", lambda: mx.gpu)
        mp.setattr(mx.metal, "is_available", lambda: True)
        mp.setattr(moe_staged_nax, "available", lambda: True)
        mp.setattr(
            mx.fast,
            "metal_kernel",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no GPU")),
        )
        for name, stub in {
            "_run_in_context": _capture,
            "_stock_block_forward": _ref,
            "_lut4_block_reference": _ref,
            "_prime_routed_views": lambda b: None,
            "_cached_routed_views": lambda b, **kw: raw_views(b, use_one_expert_view=False),
            "_tables_for_context": lambda *a: (None, None),
            "route_logits_shared": _route,
            "route_logits_shared_prerotate": lambda x, *a, **kw: (*_route(x, *a, **kw), x),
            "route_tail_grouped": _tail,
            "grouped_routed_glu": _first,
            "grouped_routed_down": _first,
            "reduce_precomputed_shared_residual": _reduce,
        }.items():
            mp.setattr(moe_grouped_verify, name, stub)
        mp.setattr(moe_staged_nax, "moe_staged_nax_gate_up_glu", _first)
        mp.setattr(moe_staged_nax, "moe_staged_nax_down", _snax_down)
        mp.setattr(mx, "quantized_matmul", _first)

        saved_report = dict(moe_grouped_verify._REPORT)
        try:
            setattr(block, moe_grouped_verify._ATTR, (16,))
            setattr(block, moe_grouped_verify._DTYPE_ATTR, dt)
            setattr(block, moe_grouped_verify._STAGED_NAX_ROWS_ATTR, frozenset())
            rt.qwen4_moe_coalesced_report = dict(layers=1, bound=1, rows=(16,))
            rep = runtime_mod.extend_qwen4_moe_grouped_verify(rt, (24,))
            probe_checks = list(checks)
            probe_ref_calls = list(ref_calls)

            probe_x = seen_inputs[0][0] if seen_inputs else mx.ones((1, 24, 2048), dtype=dt)
            x = mx.concatenate([probe_x.reshape(24, 1, 2048)] * 4, axis=-1)
            with launch_cuts.capture_forward() as routes:
                actual = lay(x, input_ids=None, ssm_mask=None, cache=None, defer_combine=True)[1][0]
                mx.eval(actual)
            deferred_err = None
            if case != "stock_error" and ref_fault is None:
                deferred_err = moe_grouped_verify._lut4_outputs_close(
                    _ref(block, x[:, :, :2048], None, None), actual, dt
                )
            return {
                "report": rep,
                "block": block,
                "bound": list(getattr(block, moe_grouped_verify._ATTR)),
                "staged_rows": set(getattr(block, moe_grouped_verify._STAGED_NAX_ROWS_ATTR)),
                "wfr_rows": set(getattr(block, moe_grouped_verify._WIDE_FUSED_ROUTE_ROWS_ATTR)),
                "probes": probe_checks,
                "reference_calls": probe_ref_calls,
                "live_route": checks[len(probe_checks)] if not block.fallback else None,
                "served": sorted(routes.used),
                "stock_calls": block.fallback,
                "deferred_error": deferred_err,
            }
        finally:
            moe_grouped_verify._REPORT.clear()
            moe_grouped_verify._REPORT.update(saved_report)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_lossless_wide_staged_nax_raw_expert_probe_rejects_residual_masked_errors(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype
) -> None:
    """P1 #1: M=24 Lossless staged NAX verifies raw expert output before residual across BF16 & FP16."""
    # 1. 10% staged-only error masked by HC residual MUST be rejected by the raw expert probe.
    res_mask = _run_m24_decoder_probe(monkeypatch, dtype, case="residual_mask", lut=False)
    assert res_mask["bound"] == [16, 24]
    assert 24 not in res_mask["staged_rows"]
    assert res_mask["served"] == [moe_grouped_verify.CUT]
    assert res_mask["stock_calls"] == 0
    assert res_mask["deferred_error"] is None
    assert res_mask["live_route"] == {"fused": True, "staged": False, "residual": False}
    assert any(
        "raw expert output" in msg for msg in res_mask["report"]["staged_nax_declined"]
    ), res_mask["report"]["staged_nax_declined"]
    # Verify both combined (residual=True) and raw (residual=False) staged probes executed.
    assert any(p.get("staged") and p.get("residual") is True for p in res_mask["probes"])
    assert any(p.get("staged") and p.get("residual") is False for p in res_mask["probes"])

    # 2. 50% one-row outlier in wide fused router fails scalar fused check (retries unfused)
    #    AND fails staged NAX raw check instead of sneaking past via residual magnitude.
    res_out = _run_m24_decoder_probe(monkeypatch, dtype, case="router_outlier", lut=False)
    assert res_out["bound"] == [16, 24]
    assert 24 not in res_out["staged_rows"]
    assert 24 not in res_out["wfr_rows"]
    assert res_out["served"] == [moe_grouped_verify.CUT]
    assert res_out["stock_calls"] == 0
    assert res_out["deferred_error"] is None
    assert res_out["live_route"] == {"fused": False, "staged": False, "residual": False}
    assert any(
        "raw expert output" in msg for msg in res_out["report"]["staged_nax_declined"]
    ), res_out["report"]["staged_nax_declined"]
    assert res_out["report"]["wide_fused_route_declined"]

    # 3. Bare-Speed LUT4 10% staged-only error AND 50% one-row router outlier masked by HC residual
    #    are both caught on raw checks, falling back to verified scalar / unfused router!
    res_lut_mask = _run_m24_decoder_probe(monkeypatch, dtype, case="lut4_residual_mask", lut=True)
    assert res_lut_mask["bound"] == [16, 24]
    assert 24 not in res_lut_mask["staged_rows"]
    assert res_lut_mask["served"] == [moe_grouped_verify.CUT]
    assert res_lut_mask["stock_calls"] == 0
    assert res_lut_mask["deferred_error"] is None
    assert any(
        "raw expert output" in msg for msg in res_lut_mask["report"]["staged_nax_declined"]
    ), res_lut_mask["report"]["staged_nax_declined"]

    res_lut_out = _run_m24_decoder_probe(monkeypatch, dtype, case="router_outlier", lut=True)
    assert res_lut_out["bound"] == [16, 24]
    assert 24 not in res_lut_out["staged_rows"]
    assert 24 not in res_lut_out["wfr_rows"]
    assert res_lut_out["served"] == [moe_grouped_verify.CUT]
    assert res_lut_out["stock_calls"] == 0
    assert res_lut_out["deferred_error"] is None
    assert res_lut_out["live_route"] == {"fused": False, "staged": False, "residual": False}
    assert any(
        "raw expert output" in msg for msg in res_lut_out["report"]["wide_fused_route_declined"]
    ), res_lut_out["report"]["wide_fused_route_declined"]
    assert any(
        "raw expert output" in msg for msg in res_lut_out["report"]["staged_nax_declined"]
    ), res_lut_out["report"]["staged_nax_declined"]

    # 4. Healthy M=24 Lossless layer passes BOTH combined & raw probes and serves moe_staged_nax.
    res_ok = _run_m24_decoder_probe(monkeypatch, dtype, case="clean", lut=False)
    assert res_ok["bound"] == [16, 24]
    assert 24 in res_ok["staged_rows"]
    assert 24 in res_ok["wfr_rows"]
    assert res_ok["served"] == [moe_grouped_verify.CUT, "moe_staged_nax"]
    assert res_ok["stock_calls"] == 0
    assert res_ok["deferred_error"] is None
    assert res_ok["live_route"] == {"fused": True, "staged": True, "residual": False}
    assert res_ok["report"]["staged_nax_declined"] == {}


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_wide_fused_router_fallback_on_lut4_mismatch_and_compile_refusal(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype
) -> None:
    """P1 #2: M=24 fused-router LUT4 mismatch and compile refusal fall back to scalar/split router."""
    # 1. Bare-Speed LUT4 fused-router mismatch retries unfused router and keeps grouped MoE active.
    res_lut = _run_m24_decoder_probe(monkeypatch, dtype, case="lut_mismatch", lut=True)
    assert res_lut["bound"] == [16, 24]
    assert 24 not in res_lut["wfr_rows"]
    assert 24 not in res_lut["staged_rows"]
    assert res_lut["served"] == [moe_grouped_verify.CUT]
    assert res_lut["stock_calls"] == 0
    assert res_lut["deferred_error"] is None
    assert res_lut["live_route"] == {"fused": False, "staged": False, "residual": False}
    assert res_lut["report"]["declined"] == {}
    assert any(
        "lut4_lm mismatch" in msg for msg in res_lut["report"]["wide_fused_route_declined"]
    ), res_lut["report"]["wide_fused_route_declined"]

    # 2. Recoverable fused-router compile refusal (affine & LUT4) retries unfused router cleanly.
    for case_name, is_lut in (("compile_affine", False), ("compile_lut4", True)):
        res_cmp = _run_m24_decoder_probe(monkeypatch, dtype, case=case_name, lut=is_lut)
        assert res_cmp["bound"] == [16, 24]
        assert 24 not in res_cmp["wfr_rows"]
        assert 24 not in res_cmp["staged_rows"]
        assert res_cmp["served"] == [moe_grouped_verify.CUT]
        assert res_cmp["stock_calls"] == 0
        assert res_cmp["deferred_error"] is None
        assert res_cmp["live_route"] == {"fused": False, "staged": False, "residual": False}
        assert res_cmp["report"]["declined"] == {}
        assert any(
            "controlled wide route compile refusal" in msg
            for msg in res_cmp["report"]["wide_fused_route_declined"]
        ), res_cmp["report"]["wide_fused_route_declined"]

    # 3. Negative controls: unrelated stock failure, submitted GPU execution fault, and persistent
    #    LUT4 mismatch MUST still fail closed and surface in report["declined"].
    res_stock = _run_m24_decoder_probe(monkeypatch, dtype, case="stock_error", lut=False)
    assert res_stock["bound"] == [16]
    assert res_stock["stock_calls"] == 1
    assert any("unrelated stock failure" in msg for msg in res_stock["report"]["declined"])
    assert res_stock["probes"] == []

    res_gpu = _run_m24_decoder_probe(monkeypatch, dtype, case="gpu_exec_fault", lut=False)
    assert res_gpu["bound"] == [16]
    assert res_gpu["stock_calls"] == 1
    assert any("Command buffer execution failed" in msg for msg in res_gpu["report"]["declined"])
    assert len(res_gpu["probes"]) == 1 and res_gpu["probes"][0]["fused"] is True

    res_persist = _run_m24_decoder_probe(
        monkeypatch, dtype, case="lut_persistent_mismatch", lut=True
    )
    assert res_persist["bound"] == [16]
    assert res_persist["stock_calls"] == 1
    assert any("lut4_lm mismatch at M=24" in msg for msg in res_persist["report"]["declined"])


def test_hc_verify_read_public_signature_preserved_and_override_scoped() -> None:
    """Test #3: hc_verify_read.read_rows preserves its locked public signature and private override resets."""
    import inspect

    assert list(inspect.signature(hc_verify_read.read_rows).parameters.keys()) == [
        "x",
        "gamma",
        "w_down",
        "w_up",
        "w_inject",
        "block_out",
        "inject",
        "hc",
        "eps",
        "sigmoid",
        "plain_inject",
    ]
    assert hc_verify_read._FUSED_DI_OVERRIDE.get() is None
    with hc_verify_read._fused_down_inject_override(False):
        assert hc_verify_read._FUSED_DI_OVERRIDE.get() is False
        with hc_verify_read._fused_down_inject_override(True):
            assert hc_verify_read._FUSED_DI_OVERRIDE.get() is True
        assert hc_verify_read._FUSED_DI_OVERRIDE.get() is False
    assert hc_verify_read._FUSED_DI_OVERRIDE.get() is None
    with pytest.raises(RuntimeError, match="boom"):
        with hc_verify_read._fused_down_inject_override(True):
            raise RuntimeError("boom")
    assert hc_verify_read._FUSED_DI_OVERRIDE.get() is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cached", [False, True], ids=["uncached", "disk_proofs"])
def test_lut4_proof_cache_reference_fault_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dtype: mx.Dtype,
    cached: bool,
) -> None:
    """R2 P1: LUT4 reference failures with disk ProofCache enabled MUST fail closed without router retry."""
    from mtplx.kernels.first_use import ProofCache

    cmd_msg = "[METAL] Command buffer execution failed: Impacting Interactivity"
    unrelated_msg = "unrelated stock failure"

    def _make_proofs(tag: str) -> ProofCache | None:
        if not cached:
            return None
        return ProofCache({"fixture": f"r2-{tag}-{dtype}"}, tmp_path / tag)

    # 1. One-shot command-buffer error in combined LUT4 reference (direct proof_fault.py repro).
    proofs_cmd = _make_proofs("cmd-combined")
    res_cmd = _run_m24_decoder_probe(
        monkeypatch,
        dtype,
        case="clean",
        lut=True,
        proofs=proofs_cmd,
        ref_fault=("combined", cmd_msg, False),
    )
    assert res_cmd["reference_calls"] == ["combined"]
    assert res_cmd["bound"] == [16]
    assert res_cmd["served"] == []
    assert res_cmd["stock_calls"] == 1
    assert any(cmd_msg in why for why in res_cmd["report"]["declined"]), res_cmd["report"]
    assert not any("lut4_lm mismatch" in why for why in res_cmd["report"]["declined"])
    assert res_cmd["report"]["wide_fused_route_declined"] == {}
    if proofs_cmd is not None:
        assert proofs_cmd.directory is not None
        assert list(proofs_cmd.directory.glob("moe_lut4-*.json")) == []

    # 2. Persistent command-buffer error in combined LUT4 reference stops after 1 call (no split retry).
    res_persist = _run_m24_decoder_probe(
        monkeypatch,
        dtype,
        case="clean",
        lut=True,
        proofs=_make_proofs("cmd-persistent"),
        ref_fault=("combined", cmd_msg, True),
    )
    assert res_persist["reference_calls"] == ["combined"]
    assert res_persist["bound"] == [16]
    assert res_persist["served"] == []
    assert res_persist["stock_calls"] == 1
    assert any(cmd_msg in why for why in res_persist["report"]["declined"])
    assert not any("lut4_lm mismatch" in why for why in res_persist["report"]["declined"])
    assert res_persist["report"]["wide_fused_route_declined"] == {}

    # 3. One-shot unrelated error in combined LUT4 reference fails closed after 1 call.
    res_unrel = _run_m24_decoder_probe(
        monkeypatch,
        dtype,
        case="clean",
        lut=True,
        proofs=_make_proofs("unrelated"),
        ref_fault=("combined", unrelated_msg, False),
    )
    assert res_unrel["reference_calls"] == ["combined"]
    assert res_unrel["bound"] == [16]
    assert res_unrel["served"] == []
    assert res_unrel["stock_calls"] == 1
    assert any(unrelated_msg in why for why in res_unrel["report"]["declined"])
    assert res_unrel["report"]["wide_fused_route_declined"] == {}

    # 4. One-shot command-buffer error in raw LUT4 reference fails closed (never retries split route).
    res_raw = _run_m24_decoder_probe(
        monkeypatch,
        dtype,
        case="clean",
        lut=True,
        proofs=_make_proofs("cmd-raw"),
        ref_fault=("raw", cmd_msg, False),
    )
    assert res_raw["reference_calls"] == ["combined", "raw"]
    assert res_raw["bound"] == [16]
    assert res_raw["served"] == []
    assert res_raw["stock_calls"] == 1
    assert any(cmd_msg in why for why in res_raw["report"]["declined"])
    assert res_raw["report"]["wide_fused_route_declined"] == {}

    if cached:
        # 5. Re-probing with the same in-memory ProofCache after an Incomplete hit stays fail-closed.
        assert proofs_cmd is not None
        res_memo = _run_m24_decoder_probe(
            monkeypatch,
            dtype,
            case="clean",
            lut=True,
            proofs=proofs_cmd,
        )
        assert res_memo["reference_calls"] == []
        assert res_memo["bound"] == [16]
        assert res_memo["served"] == []
        assert res_memo["stock_calls"] == 1
        assert any(cmd_msg in why for why in res_memo["report"]["declined"])
        assert not any("lut4_lm mismatch" in why for why in res_memo["report"]["declined"])
        assert res_memo["report"]["wide_fused_route_declined"] == {}

        # 6. Genuine fused-router LUT4 mismatch and compile refusal still retry unfused cleanly with ProofCache.
        res_mm = _run_m24_decoder_probe(
            monkeypatch, dtype, case="lut_mismatch", lut=True, proofs=_make_proofs("lut-mm")
        )
        assert res_mm["bound"] == [16, 24]
        assert 24 not in res_mm["wfr_rows"]
        assert 24 not in res_mm["staged_rows"]
        assert res_mm["served"] == [moe_grouped_verify.CUT]
        assert res_mm["stock_calls"] == 0
        assert res_mm["deferred_error"] is None
        assert res_mm["live_route"] == {"fused": False, "staged": False, "residual": False}
        assert res_mm["report"]["declined"] == {}
        assert any(
            "lut4_lm mismatch" in msg for msg in res_mm["report"]["wide_fused_route_declined"]
        )

        res_cmp = _run_m24_decoder_probe(
            monkeypatch, dtype, case="compile_lut4", lut=True, proofs=_make_proofs("compile-lut4")
        )
        assert res_cmp["bound"] == [16, 24]
        assert 24 not in res_cmp["wfr_rows"]
        assert 24 not in res_cmp["staged_rows"]
        assert res_cmp["served"] == [moe_grouped_verify.CUT]
        assert res_cmp["stock_calls"] == 0
        assert res_cmp["deferred_error"] is None
        assert res_cmp["live_route"] == {"fused": False, "staged": False, "residual": False}
        assert res_cmp["report"]["declined"] == {}
        assert any(
            "controlled wide route compile refusal" in msg
            for msg in res_cmp["report"]["wide_fused_route_declined"]
        )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_wide_fused_router_rejects_allocation_and_unrelated_candidate_faults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dtype: mx.Dtype
) -> None:
    """R2 P1: Candidate retries allow only recognized router build refusals, excluding allocation/unrelated faults."""
    from mtplx.kernels.first_use import ProofCache

    # Direct predicate unit checks.
    for recoverable in (
        RuntimeError("controlled wide route compile refusal"),
        RuntimeError("[metal::Device] Thread group size (1024) is greater than the maximum allowed (896)"),
        RuntimeError("[metal::Device] Unable to build metal library from source"),
        RuntimeError("[metal::Device] Unable to load kernel mtplx_moe_route_logits_shared"),
        RuntimeError("Failed to create compute pipeline state"),
        RuntimeError("Metal shader compilation failed"),
    ):
        assert moe_grouped_verify._is_recoverable_wide_fused_route_exc(recoverable) is True

    for non_recoverable in (
        RuntimeError("[metal::malloc] Resource limit (499000) exceeded."),
        RuntimeError("[metal::malloc] Attempting to allocate 8589934592 bytes which is greater than the maximum allowed buffer size"),
        RuntimeError("Insufficient Memory"),
        RuntimeError("kIOGPUCommandBufferCallbackErrorOutOfMemory"),
        MemoryError("out of memory"),
        RuntimeError("[METAL] Command buffer execution failed: Impacting Interactivity"),
        RuntimeError("unrelated candidate failure"),
        ValueError("shape mismatch"),
    ):
        assert moe_grouped_verify._is_recoverable_wide_fused_route_exc(non_recoverable) is False

    # End-to-end decoder probe: one-shot resource-limit & unrelated candidate errors fail closed
    # across affine and LUT4 (with disk ProofCache enabled), never binding M=24.
    alloc_msg = "[metal::malloc] Resource limit (499000) exceeded."
    unrel_msg = "unrelated candidate failure"
    for is_lut, tag in ((False, "affine"), (True, "lut4")):
        for fault_name, msg in (("alloc", alloc_msg), ("unrelated", unrel_msg)):
            proofs = ProofCache({"fixture": f"cand-{tag}-{fault_name}-{dtype}"}, tmp_path / f"{tag}-{fault_name}") if is_lut else None
            res = _run_m24_decoder_probe(
                monkeypatch,
                dtype,
                case="clean",
                lut=is_lut,
                proofs=proofs,
                cand_fault=(msg, False),
            )
            assert res["bound"] == [16], (tag, fault_name, res["report"])
            assert res["served"] == []
            assert res["stock_calls"] == 1
            assert len(res["probes"]) == 1 and res["probes"][0]["fused"] is True
            assert any(msg in why for why in res["report"]["declined"]), res["report"]
            assert res["report"]["wide_fused_route_declined"] == {}
