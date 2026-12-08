"""W2-EXP verification suite: SSD n-gram async overlap, multi-block QSA pooled_row
fusion, bits==8 _projection route, _PREFILL_DQ_GEMM_MIN_ROWS=512, and warm-turn
verify geometry reuse + adaptive 4/8 warm-turn start.

Runs brief synthetic GPU tests only (zero full 35B model loads, zero live thermalforge).
"""

from __future__ import annotations

import collections
import inspect
import json
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.block_draft import depth as bd_depth
from mtplx.block_draft import serve_loop as sl
from mtplx.compile_state import compiled_step_body
from mtplx.kernels import nax_q8_matmul as nq8
from mtplx.kernels import qsa_pooled_row as qpr
from mtplx.kernels.nax_verify_qmm import smode_nax_verify_scope
from mtplx.models import qwen4_exp
from mtplx.models.qwen4_exp import QSAIndexer, TextArgs
from mtplx.ple_row_gather import get_native_ple_ssd_cls, open_native_ple_table

RATIO = 4
YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 16}


def _bits_u16(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.array(mx.view(arr, mx.uint16))


def _make_indexer(dtype=mx.bfloat16, rope=None) -> QSAIndexer:
    args = TextArgs.from_dict(
        {
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 128,
            "layer_types": ["full_attention"] * 2,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
                **(rope or {}),
            },
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": RATIO,
        }
    )
    idx = QSAIndexer(args)
    idx.k_layernorm.weight = (
        1.0 + 0.2 * mx.random.normal((128,), key=mx.random.key(11))
    ).astype(dtype)
    mx.eval(idx.parameters(), idx._inv_freq)
    return idx


def _model_wrap(indexer: QSAIndexer) -> Any:
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))]
    )


class _DummyBank:
    fixed_capacity = True

    def __init__(self, raw_keys, pooled, offset, rows, delta):
        self.raw_keys = raw_keys
        self.pooled = pooled
        self.offset = offset
        self._last_write_rows = rows
        self.rope_delta = delta


def _make_banks(blocks: int, seed: int, dtype=mx.bfloat16):
    keys = mx.random.split(mx.random.key(seed), 3)
    raw = (
        mx.random.normal((1, blocks * RATIO, 128), key=keys[0])
        * mx.exp(1.8 * mx.random.normal((1, blocks * RATIO, 128), key=keys[1]))
    ).astype(dtype)
    pooled = mx.random.normal((1, blocks, 128), key=keys[2]).astype(dtype)
    mx.eval(raw, pooled)
    return raw, pooled


def _run_extend(indexer: QSAIndexer, raw, pooled, offset: int, rows: int, delta):
    def _fn(r, p, off, tot):
        bank = _DummyBank(r, p, off, rows, delta)
        out = indexer._extend_pooled_fixed(bank, tot)
        assert bank.pooled is out, "_extend_pooled_fixed must update cache.pooled"
        return bank.pooled

    with compiled_step_body():
        out = mx.compile(_fn)(
            raw,
            pooled,
            mx.array(offset, dtype=mx.int32),
            mx.array(offset + rows, dtype=mx.int32),
        )
    mx.eval(out)
    return out


def _dot_ops(indexer: QSAIndexer, raw, pooled, offset: int, rows: int, tmp_path: Path):
    def _fn(r, p, off, tot):
        return indexer._extend_pooled_fixed(_DummyBank(r, p, off, rows, None), tot)

    with compiled_step_body():
        out = mx.compile(_fn)(
            raw,
            pooled,
            mx.array(offset, dtype=mx.int32),
            mx.array(offset + rows, dtype=mx.int32),
        )
    path = tempfile.mktemp(suffix=".dot", dir=tmp_path)
    mx.export_to_dot(path, out)
    with open(path) as f:
        names = [
            line.split('label ="')[1].split('"')[0]
            for line in f
            if "shape=rectangle" in line
        ]
    views = {
        "Reshape",
        "Broadcast",
        "Slice",
        "Transpose",
        "ExpandDims",
        "Squeeze",
        "Flatten",
        "Unflatten",
        "AsStrided",
    }
    return collections.Counter(name for name in names if name not in views)


def _write_q4_safetensors(
    path: Path,
    *,
    num_rows: int = 256,
    dim: int = 128,
    group_size: int = 32,
    dtype=mx.bfloat16,
    seed: int = 77,
) -> tuple[dict[str, tuple[dict[str, Any], int]], mx.array]:
    mx.random.seed(seed)
    raw = (mx.random.normal((num_rows, dim)) * 0.25).astype(dtype)
    wq, sc, bi = mx.quantize(raw, group_size=group_size, bits=4, mode="affine")
    deq = mx.dequantize(wq, sc, bi, group_size=group_size, bits=4, mode="affine").astype(dtype)
    mx.eval(wq, sc, bi, deq)

    dt_tag = "BF16" if dtype == mx.bfloat16 else "F16"
    w_bytes = np.ascontiguousarray(np.asarray(wq, dtype=np.uint32)).tobytes()
    s_bytes = np.ascontiguousarray(np.asarray(mx.view(sc, mx.uint16), dtype=np.uint16)).tobytes()
    b_bytes = np.ascontiguousarray(np.asarray(mx.view(bi, mx.uint16), dtype=np.uint16)).tobytes()

    off = 0
    header: dict[str, Any] = {}
    for name, tag, shape, payload in (
        ("weight", "U32", list(wq.shape), w_bytes),
        ("scales", dt_tag, list(sc.shape), s_bytes),
        ("biases", dt_tag, list(bi.shape), b_bytes),
    ):
        header[name] = {
            "dtype": tag,
            "shape": shape,
            "data_offsets": [off, off + len(payload)],
        }
        off += len(payload)
    h_bytes = json.dumps(header).encode("utf-8")
    pad = (-len(h_bytes)) % 8
    h_bytes += b" " * pad
    data_start = 8 + len(h_bytes)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h_bytes)))
        f.write(h_bytes)
        f.write(w_bytes)
        f.write(s_bytes)
        f.write(b_bytes)
    entries = {k: (v, data_start) for k, v in header.items()}
    return entries, deq


@pytest.fixture(autouse=True)
def _reset_qpr(monkeypatch):
    monkeypatch.delenv(qpr.ENV, raising=False)
    qpr.reset_for_tests()
    yield
    qpr.reset_for_tests()


# ---------------------------------------------------------------------------
# Goal 2: Multi-block qsa_pooled_row fusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_qsa_pooled_row_install_and_multiblock_bit_exact(dtype, capsys):
    assert mx.metal.is_available()
    indexer = _make_indexer(dtype=dtype)
    report = qpr.install(_model_wrap(indexer), dtype=dtype)
    assert report["installed"], report
    expected_cases = len(qpr._probe_cases(indexer, dtype, 20260929))
    assert expected_cases >= 48
    out_log = capsys.readouterr().out
    assert f"{expected_cases} float32 and {expected_cases}" in out_log

    raw, pooled = _make_banks(128, seed=901, dtype=dtype)
    installed = dict(qpr._STATE)

    test_cases: list[tuple[int, int, Any]] = [
        (37 * RATIO + 1, 1, None),
        (40 * RATIO - 1, 1, 7),
    ]
    for width in (4, 5, 6, 7, 8, 12, 16):
        for phase in range(RATIO):
            test_cases.append(((44 + width) * RATIO + phase, width, None))
        test_cases.append(((44 + width) * RATIO + 2, width, 7))
        test_cases.append(((44 + width) * RATIO + 1, width, -12))
        test_cases.append((128 * RATIO - width, width, None))

    for offset, rows, delta in test_cases:
        qpr._STATE["installed"] = False
        want = _run_extend(indexer, raw, pooled, offset, rows, delta)
        qpr._STATE.update(installed)
        got = _run_extend(indexer, raw, pooled, offset, rows, delta)
        np.testing.assert_array_equal(
            _bits_u16(got),
            _bits_u16(want),
            err_msg=f"mismatch dtype={dtype} offset={offset} rows={rows} delta={delta}",
        )


def test_qsa_pooled_row_yarn_and_oob_and_degenerate_bank():
    yarn = _make_indexer(dtype=mx.bfloat16, rope=YARN)
    assert yarn._rope_attention_scaling != 1.0
    rep = qpr.install(_model_wrap(yarn))
    assert rep["installed"], rep
    raw, pooled = _make_banks(64, seed=55, dtype=mx.bfloat16)
    installed = dict(qpr._STATE)

    for width in (4, 8, 12, 16):
        offset = 30 * RATIO + 3
        qpr._STATE["installed"] = False
        want = _run_extend(yarn, raw, pooled, offset, width, 5)
        qpr._STATE.update(installed)
        got = _run_extend(yarn, raw, pooled, offset, width, 5)
        np.testing.assert_array_equal(_bits_u16(got), _bits_u16(want))

    # Out-of-bounds clamping exactness on always=False multi-block kernel.
    for num_blocks in (1, 2, 3, 4):
        cap = int(pooled.shape[1])
        for blk in (cap - 1, cap, cap + 2):
            for nb_tot in (blk, blk + 1, blk + num_blocks):
                got_rows = qpr.pooled_row(
                    raw,
                    pooled,
                    blk,
                    nb_tot,
                    7,
                    yarn.k_layernorm.weight,
                    yarn._inv_freq,
                    ratio=RATIO,
                    eps=yarn.k_layernorm.eps,
                    amplitude=yarn._rope_attention_scaling,
                    always=False,
                    num_blocks=num_blocks,
                )
                base = max(0, min(blk, cap - num_blocks))
                ref_bank = pooled
                for rel in range(num_blocks):
                    b_i = blk + rel
                    safe_b = min(b_i, cap - 1)
                    single = qpr.pooled_row(
                        raw,
                        ref_bank,
                        b_i,
                        nb_tot,
                        7,
                        yarn.k_layernorm.weight,
                        yarn._inv_freq,
                        ratio=RATIO,
                        eps=yarn.k_layernorm.eps,
                        amplitude=yarn._rope_attention_scaling,
                        always=False,
                        num_blocks=1,
                    )
                    ref_bank = mx.slice_update(
                        ref_bank, single, mx.array(safe_b, dtype=mx.int32), axes=(1,)
                    )
                got_bank = mx.slice_update(
                    pooled, got_rows, mx.array(base, dtype=mx.int32), axes=(1,)
                )
                np.testing.assert_array_equal(_bits_u16(got_bank), _bits_u16(ref_bank))

    # Degenerate tiny bank (pooled_capacity < max_new) stays bit-exact.
    raw_tiny, pooled_tiny = _make_banks(1, seed=71, dtype=mx.bfloat16)
    qpr._STATE["installed"] = False
    want_t = _run_extend(yarn, raw_tiny, pooled_tiny, 0, 8, None)
    qpr._STATE.update(installed)
    got_t = _run_extend(yarn, raw_tiny, pooled_tiny, 0, 8, None)
    np.testing.assert_array_equal(_bits_u16(got_t), _bits_u16(want_t))

    # Registered launch-cut inplace probe covers num_blocks=1..4 on BF16+FP16.
    assert qpr._inplace_probe() is None


def test_qsa_pooled_row_multiblock_single_dispatch_parity(tmp_path: Path):
    indexer = _make_indexer(dtype=mx.bfloat16)
    assert qpr.install(_model_wrap(indexer))["installed"]
    raw, pooled = _make_banks(128, seed=19, dtype=mx.bfloat16)

    ops_by_w = {
        w: _dot_ops(indexer, raw, pooled, 40 * RATIO + 2, w, tmp_path)
        for w in (4, 8, 12, 16)
    }
    base_ops = ops_by_w[4]
    for w, ops in ops_by_w.items():
        assert ops["CustomKernel"] == 1, (w, ops)
        assert ops["DynamicSliceUpdate"] == 1, (w, ops)
        assert ops == base_ops, f"width {w} emitted extra ops vs M=4: {ops} vs {base_ops}"

    # Partial multi-block (M=6, max_new=2, always=False) also stays 1 CustomKernel + 1 DynamicSliceUpdate.
    ops_m6 = _dot_ops(indexer, raw, pooled, 40 * RATIO + 2, 6, tmp_path)
    assert ops_m6["CustomKernel"] == 1, ops_m6
    assert ops_m6["DynamicSliceUpdate"] == 1, ops_m6


def test_qsa_pooled_row_persists_cache_pooled_across_discarded_return_steps():
    """Regression: dense_causal_fused and _QSA_HISTORY_ONLY discard _extend_pooled's
    return value and rely on cache.pooled being updated across verify steps."""
    indexer = _make_indexer(dtype=mx.bfloat16)
    assert qpr.install(_model_wrap(indexer))["installed"]
    installed = dict(qpr._STATE)

    blocks = 64
    raw, pooled_init = _make_banks(blocks, seed=314, dtype=mx.bfloat16)

    for width in (1, 4, 6, 8, 12, 16):
        def _step_discard_return(r, p, off, tot, _w=width):
            bank = _DummyBank(r, p, off, _w, None)
            _ = indexer._extend_pooled_fixed(bank, tot)
            return bank.pooled

        qpr._STATE["installed"] = False
        stock_fn = mx.compile(_step_discard_return)
        want_p = pooled_init
        off = 4 * RATIO
        with compiled_step_body():
            for _ in range(3):
                want_p = stock_fn(
                    raw,
                    want_p,
                    mx.array(off, dtype=mx.int32),
                    mx.array(off + width, dtype=mx.int32),
                )
                mx.eval(want_p)
                off += width

        qpr._STATE.update(installed)
        fused_fn = mx.compile(_step_discard_return)
        got_p = pooled_init
        off = 4 * RATIO
        with compiled_step_body():
            for _ in range(3):
                got_p = fused_fn(
                    raw,
                    got_p,
                    mx.array(off, dtype=mx.int32),
                    mx.array(off + width, dtype=mx.int32),
                )
                mx.eval(got_p)
                off += width

        np.testing.assert_array_equal(
            _bits_u16(got_p),
            _bits_u16(want_p),
            err_msg=f"cache.pooled stale across discarded-return steps for width={width}",
        )
        if width >= RATIO:
            assert not np.array_equal(_bits_u16(got_p), _bits_u16(pooled_init)), width


# ---------------------------------------------------------------------------
# Goal 1: SSD n-gram async overlap (Class A bit-exact, zero UAF/aliasing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_ple_ssd_async_overlap_serve_loop_bit_exact_and_pool_reuse(
    tmp_path: Path, dtype, monkeypatch
):
    assert get_native_ple_ssd_cls() is not None
    st_path = tmp_path / f"ple_{str(dtype).split('.')[-1]}.safetensors"
    entries, deq_ref = _write_q4_safetensors(
        st_path, num_rows=256, dim=128, group_size=32, dtype=dtype, seed=101
    )
    tbl = open_native_ple_table(
        st_path, entries, bits=4, group_size=32, pin_metadata=True, hot_cache_mb=1
    )
    assert tbl is not None
    assert tbl.hot_cache_slots > 0
    dt_tag = "BF16" if dtype == mx.bfloat16 else "F16"
    try:
        rows_mat_calls = [0]

        class _Sidecar:
            bits = 4
            group_size = 32
            dtype_tag = dt_tag
            _use_segmented_gather = False
            _verify_revision_on_gather = False
            _maps = {"scales": (None, dt_tag), "weight": (None, "U32"), "biases": (None, dt_tag)}
            # Simulate live Qwen4-35B 80M hot cache present alongside native PleSsdTable.
            _flat_hot = object()
            _hot_cap_rows = 1024
            _native_ssd = tbl
            native_gathers = 0

            def _rows_matrices(self, flat_ids, names):
                rows_mat_calls[0] += 1
                raise AssertionError("should use native_ssd when hot_cache_slots > 0")

        sidecar = _Sidecar()
        mult = np.array([1000003, 2000003, 3000017], dtype=np.int64)
        sizes = np.array([64, 64, 64, 64], dtype=np.int64)
        offs = np.array([0, 64, 128, 192], dtype=np.int64)
        ple_emb = SimpleNamespace(
            ngram_embedding=SimpleNamespace(_sidecar=sidecar),
            context_len=2,
            eos_id=0,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_heads=4,
            _np_consts=lambda: (mult, sizes, offs),
        )
        ple = SimpleNamespace(
            ple_embedding=ple_emb,
            NGRAM_IDX=3,
            norm_key=SimpleNamespace(weight=mx.ones((128,), dtype=dtype)),
        )
        layer0 = SimpleNamespace(ple=None)
        layer1 = SimpleNamespace(ple=None)
        layer2 = SimpleNamespace(ple=ple)
        inner = SimpleNamespace(layers=[layer0, layer1, layer2], _ple_stage_idx=2)
        text_model = SimpleNamespace(model=inner)

        adapter = sl.BlockDraftTargetAdapter.__new__(sl.BlockDraftTargetAdapter)
        adapter.text_model = text_model
        adapter.inner = inner
        adapter.cache = [None, None, None]
        adapter._target_stream_dtype = dtype
        adapter._has_ssd_ple = True
        adapter._ple_host_hist = np.array([[5, 9]], dtype=np.int64)
        adapter.ple_anchor_prefetches = 0
        adapter.ple_async_overlaps = 0
        adapter._ple_stage_pool = {}
        adapter._ple_anchor_pool = {}
        adapter._pending_ple_anchor = []
        adapter._pending_ple_aux_job = None

        monkeypatch.delenv(sl._SSD_ASYNC_OVERLAP_ENV, raising=False)
        try:
            # 1) Cold -> warm + unaligned tail widths S=1, 3, 4, 5, 7, 8, 12, 16.
            for width in (1, 3, 4, 5, 7, 8, 12, 16):
                block = [10 + i for i in range(width)]
                started_a = adapter.prefetch_ple_anchor(block[0])
                assert started_a == 4
                assert adapter.start_ple_aux_async(block) is True
                consumed = adapter._consume_ple_aux_async(block)
                assert consumed is not None
                groups, aux_args, rel_slots = consumed
                assert groups == ((2,),)
                got = aux_args[0]
                want = sl._prepare_qwen4_ple_aux_for_layer(
                    text_model,
                    2,
                    block,
                    adapter.cache,
                    host_prev_np=adapter._ple_host_hist,
                    block_tokens=block,
                    out_dtype=dtype,
                )
                np.testing.assert_array_equal(_bits_u16(got), _bits_u16(want))
                # Recycle back as native verify does after GPU completion.
                for pkey, arr in rel_slots:
                    sl._release_ple_stage_buf(adapter._ple_stage_pool, pkey, arr)

            # 2) Pre-allocated unified Metal buffer identity is reused on steady width.
            block8 = [10, 11, 12, 13, 14, 15, 16, 17]
            assert adapter.start_ple_aux_async(block8)
            _, args1, rel1 = adapter._consume_ple_aux_async(block8)
            buf1 = args1[0]
            for pkey, arr in rel1:
                sl._release_ple_stage_buf(adapter._ple_stage_pool, pkey, arr)
            assert adapter.start_ple_aux_async([20, 21, 22, 23, 24, 25, 26, 27])
            _, args2, rel2 = adapter._consume_ple_aux_async([20, 21, 22, 23, 24, 25, 26, 27])
            buf2 = args2[0]
            assert buf2 is buf1
            want2 = sl._prepare_qwen4_ple_aux_for_layer(
                text_model,
                2,
                [20, 21, 22, 23, 24, 25, 26, 27],
                adapter.cache,
                host_prev_np=adapter._ple_host_hist,
                block_tokens=[20, 21, 22, 23, 24, 25, 26, 27],
                out_dtype=dtype,
            )
            np.testing.assert_array_equal(_bits_u16(buf2), _bits_u16(want2))
            for pkey, arr in rel2:
                sl._release_ple_stage_buf(adapter._ple_stage_pool, pkey, arr)

            # 3) Token mismatch and history mismatch drain cleanly and return None.
            assert adapter.start_ple_aux_async([1, 2, 3, 4])
            assert adapter._consume_ple_aux_async([1, 2, 3, 99]) is None
            assert adapter._pending_ple_aux_job is None
            assert adapter.start_ple_aux_async([1, 2, 3, 4])
            adapter._ple_host_hist = np.array([[5, 10]], dtype=np.int64)
            assert adapter._consume_ple_aux_async([1, 2, 3, 4]) is None

            # 4) Idempotent cancel drains both anchor and block tasks cleanly.
            adapter.prefetch_ple_anchor(7)
            assert adapter.start_ple_aux_async([7, 8, 9, 10])
            adapter.cancel_pending_ple_aux()
            adapter.cancel_pending_ple_aux()
            assert adapter._pending_ple_aux_job is None
            assert adapter._pending_ple_anchor == []

            # 5) Kill switch disables async overlap cleanly.
            monkeypatch.setenv(sl._SSD_ASYNC_OVERLAP_ENV, "0")
            assert adapter.start_ple_aux_async([7, 8, 9, 10]) is False
            assert rows_mat_calls[0] == 0
            assert tbl.stats()["async_calls"] >= 10
        finally:
            adapter.cancel_pending_ple_aux()
    finally:
        tbl.close()


def test_qwen4_exp_ngram_layer0_overlap_and_gather_np_direct(tmp_path: Path):
    st_path = tmp_path / "ple_exp.safetensors"
    entries, deq_ref = _write_q4_safetensors(
        st_path, num_rows=256, dim=128, group_size=32, dtype=mx.bfloat16, seed=202
    )
    tbl = open_native_ple_table(
        st_path, entries, bits=4, group_size=32, pin_metadata=True, hot_cache_mb=1
    )
    assert tbl is not None
    try:
        args = TextArgs.from_dict(
            {
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 128,
                "layer_types": ["linear_attention"] * 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ple_embed_dim": 512,
                "ngram_vocab_size_base": 64,
                "make_ngram_vocab_size_divisible_by": 64,
                "eos_id": 0,
            }
        )
        emb = qwen4_exp.NGramEmbedding(args, ple_index=0)
        emb.ngram_heads_vocab_sizes = mx.array([64, 64, 64, 64], dtype=mx.int64)
        emb.ngram_heads_offsets = mx.array([0, 64, 128, 192], dtype=mx.int64)
        emb.layer_multipliers = mx.array([1000003, 2000003, 3000017], dtype=mx.int64)
        mx.eval(emb.ngram_heads_vocab_sizes, emb.ngram_heads_offsets, emb.layer_multipliers)

        sidecar = qwen4_exp._SidecarGather.__new__(qwen4_exp._SidecarGather)
        sidecar.bits = 4
        sidecar.group_size = 32
        sidecar._maps = {"scales": (None, "BF16"), "weight": (None, "U32"), "biases": (None, "BF16")}
        sidecar._use_segmented_gather = False
        sidecar._verify_revision_on_gather = False
        sidecar._flat_hot = object()
        sidecar._hot_cap_rows_val = 256
        sidecar._native_ssd = tbl
        sidecar.native_gathers = 0
        emb.ngram_embedding._sidecar = sidecar

        # 1) gather_np routes directly to gather_dequant_mlx_sync with hot_cache_slots > 0.
        ids_flat = np.array([0, 7, 63, 128, 255, 7], dtype=np.int64)
        got_g = sidecar.gather_np(ids_flat)
        want_g = deq_ref[mx.array(ids_flat, dtype=mx.int32)]
        np.testing.assert_array_equal(_bits_u16(got_g), _bits_u16(want_g))
        assert sidecar.native_gathers == 1

        # 2) start_stage_overlap + finish_stage_overlap returns direct handle & matches bit-exact.
        prev = mx.array([[3, 11]], dtype=mx.int64)
        ids_a = mx.array([[12, 13, 14, 15, 16]], dtype=mx.int32)
        ids_b = mx.array([[21, 22, 23, 24, 25]], dtype=mx.int32)
        cache_a = [None, None, None, prev]
        cache_b = [None, None, None, prev]

        h_a = emb.start_stage_overlap(ids_a, cache_a, 3, ple_idx=2)
        assert isinstance(h_a, qwen4_exp._NativeDirectPLEOverlapHandle)
        emb.finish_stage_overlap(h_a)
        lazy_a = emb(ids_a, cache_a, 3) + mx.zeros((1, 5, 512), dtype=mx.bfloat16)

        # Chain a second call BEFORE evaluating lazy_a: must NOT alias lazy_a's buffer!
        h_b = emb.start_stage_overlap(ids_b, cache_b, 3, ple_idx=2)
        assert isinstance(h_b, qwen4_exp._NativeDirectPLEOverlapHandle)
        emb.finish_stage_overlap(h_b)
        lazy_b = emb(ids_b, cache_b, 3) + mx.zeros((1, 5, 512), dtype=mx.bfloat16)

        mx.eval(lazy_a, lazy_b)
        ref_rows_a, ref_hist_a = emb._rows_np(
            np.asarray(ids_a, dtype=np.int64), np.asarray(prev, dtype=np.int64)
        )
        ref_rows_b, ref_hist_b = emb._rows_np(
            np.asarray(ids_b, dtype=np.int64), np.asarray(prev, dtype=np.int64)
        )
        ref_a = deq_ref[mx.array(ref_rows_a.reshape(-1), dtype=mx.int32)].reshape(1, 5, 512)
        ref_b = deq_ref[mx.array(ref_rows_b.reshape(-1), dtype=mx.int32)].reshape(1, 5, 512)
        np.testing.assert_array_equal(_bits_u16(lazy_a), _bits_u16(ref_a))
        np.testing.assert_array_equal(_bits_u16(lazy_b), _bits_u16(ref_b))
        np.testing.assert_array_equal(np.asarray(cache_a[3]), ref_hist_a)
        np.testing.assert_array_equal(np.asarray(cache_b[3]), ref_hist_b)

        # 3) cancel() drains an unjoined direct handle safely.
        h_c = emb.start_stage_overlap(ids_a, [None, None, None, prev], 3, ple_idx=2)
        assert isinstance(h_c, qwen4_exp._NativeDirectPLEOverlapHandle)
        h_c.cancel()
        h_c.cancel()
        assert h_c._done is True and h_c._out_buf is None
    finally:
        tbl.close()


# ---------------------------------------------------------------------------
# Goal 3: bits == 8 _projection route
# ---------------------------------------------------------------------------


def test_projection_bits8_routes_to_nax_q8_matmul_under_smode(monkeypatch):
    mx.random.seed(12)
    w = (mx.random.normal((256, 128)) * 0.05).astype(mx.float16)
    wq, sc, bi = mx.quantize(w, group_size=64, bits=8, mode="affine")
    x = (mx.random.normal((1, 8, 128)) * 0.2).astype(mx.float16)
    mx.eval(wq, sc, bi, x)
    sentinel = mx.ones((1, 8, 256), dtype=mx.float16) * 3.0
    calls: list[tuple[int, int, int, bool]] = []

    monkeypatch.setattr(nq8, "smode_enabled", lambda: True)
    monkeypatch.setattr(nq8, "wins_smode_fence", lambda m, k, n, **kw: True)

    def _fake_q8(xin, win, sin, bin_, *, group_size=64, nontemporal_w=True):
        calls.append((int(xin.shape[1]), int(xin.shape[2]), int(win.shape[0]), nontemporal_w))
        return sentinel

    monkeypatch.setattr(nq8, "nax_q8_matmul", _fake_q8)
    monkeypatch.delenv("MTPLX_SMODE_DENSE_W8A8", raising=False)

    with attention_phase("decode_verify"), smode_nax_verify_scope(True):
        got = qwen4_exp._projection(x, wq, sc, bi, group_size=64, bits=8, mode="affine")
    assert calls == [(8, 128, 256, True)]
    np.testing.assert_array_equal(_bits_u16(got), _bits_u16(sentinel))

    # Outside smode scope -> falls back to stock quantized_matmul.
    calls.clear()
    ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=8, mode="affine")
    with attention_phase("decode_verify"), smode_nax_verify_scope(False):
        got_ll = qwen4_exp._projection(x, wq, sc, bi, group_size=64, bits=8, mode="affine")
    assert calls == []
    np.testing.assert_array_equal(_bits_u16(got_ll), _bits_u16(ref))

    # Kill switch MTPLX_SMODE_DENSE_W8A8=0 -> falls back.
    monkeypatch.setenv("MTPLX_SMODE_DENSE_W8A8", "0")
    with attention_phase("decode_verify"), smode_nax_verify_scope(True):
        got_off = qwen4_exp._projection(x, wq, sc, bi, group_size=64, bits=8, mode="affine")
    assert calls == []
    np.testing.assert_array_equal(_bits_u16(got_off), _bits_u16(ref))

    # If nax_q8_matmul returns None -> falls back cleanly.
    monkeypatch.delenv("MTPLX_SMODE_DENSE_W8A8", raising=False)
    monkeypatch.setattr(nq8, "nax_q8_matmul", lambda *a, **kw: None)
    with attention_phase("decode_verify"), smode_nax_verify_scope(True):
        got_none = qwen4_exp._projection(x, wq, sc, bi, group_size=64, bits=8, mode="affine")
    np.testing.assert_array_equal(_bits_u16(got_none), _bits_u16(ref))


# ---------------------------------------------------------------------------
# Goal 4: _PREFILL_DQ_GEMM_MIN_ROWS == 512 (bit-exact + small/non-NAX guard)
# ---------------------------------------------------------------------------


def test_prefill_dq_gemm_floor_512_and_bit_exact(monkeypatch):
    assert qwen4_exp._PREFILL_DQ_GEMM_MIN_ROWS == 512
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_DQ_GEMM", raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.setattr(nax_detect, "nax_hardware_available", lambda: True)

    with attention_phase("prefill"):
        assert not qwen4_exp._prefill_dq_gemm_applies(mx.zeros((1, 511, 64), dtype=mx.bfloat16))
        for rows in (512, 593, 1582, 2048, 4096):
            assert qwen4_exp._prefill_dq_gemm_applies(mx.zeros((1, rows, 64), dtype=mx.bfloat16))
    with attention_phase("decode_verify"):
        assert not qwen4_exp._prefill_dq_gemm_applies(mx.zeros((1, 1024, 64), dtype=mx.bfloat16))

    # Non-NAX Macs (M1-M4) stay off by default (zero extra weight copy on small older Macs).
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    with attention_phase("prefill"):
        assert not qwen4_exp._prefill_dq_gemm_applies(mx.zeros((1, 1582, 64), dtype=mx.bfloat16))
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)

    # Bit-exact check on real M5 NAX hardware across Pi/37.5K tail chunk widths.
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_DQ_GEMM", "1")
    for dt in (mx.bfloat16, mx.float16):
        for n, k, bits, g in ((1280, 2560, 4, 32), (2048, 4096, 8, 64)):
            mx.random.seed(3)
            w = (mx.random.normal((n, k)) * 0.02).astype(dt)
            wq, sc, bi = mx.quantize(w, group_size=g, bits=bits)
            for rows in (512, 593, 1582):
                x = (mx.random.normal((1, rows, k)) * 0.5).astype(dt)
                with attention_phase("prefill"):
                    got = qwen4_exp._projection(x, wq, sc, bi, group_size=g, bits=bits, mode="affine")
                want = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=g, bits=bits)
                np.testing.assert_array_equal(_bits_u16(got), _bits_u16(want))


# ---------------------------------------------------------------------------
# Goal 5: Warm-turn verify geometry reuse (3 -> 1 declines) + adaptive 4,8 start
# ---------------------------------------------------------------------------


def test_cache_capacity_signature_stable_across_warm_turn_dense_steps(monkeypatch):
    monkeypatch.delenv("MTPLX_QSA_SCORE_TILE_ROWS", raising=False)

    class _FakeQsa:
        def __init__(self, cap: int, dcap: int, rows_gather: bool, i8: bool = True):
            self.capacity = cap
            self.dense_capacity = dcap
            self.fixed_rows_gather = rows_gather
            self.kv_i8 = object() if i8 else None

        def attention_capacity(self, rows: int) -> int:
            tile = qwen4_exp._qsa_score_tile_rows()
            if rows == 1 or 0 < tile < rows:
                return self.dense_capacity
            if not self.fixed_rows_gather:
                return self.capacity if rows == 4 else self.dense_capacity
            return self.capacity

    adapter = sl.BlockDraftTargetAdapter.__new__(sl.BlockDraftTargetAdapter)
    adapter._state_plan = [(3, "qsa", 6)]

    # Rows-gather active (>= 2K, all Pi T1/T2/T3 turns inside 32768 bucket):
    # every 256-row dense_capacity step MUST map to the exact same geometry key!
    sigs_w8 = set()
    sigs_w4 = set()
    for dcap in (27392, 31744, 32000, 32256, 32512, 32768):
        adapter.cache = {3: _FakeQsa(32768, dcap, rows_gather=True)}
        sigs_w8.add(adapter._cache_capacity_signature(width=8))
        sigs_w4.add(adapter._cache_capacity_signature(width=4))
    assert len(sigs_w8) == 1
    assert len(sigs_w4) == 1

    # Different 8K physical bucket still gets a distinct signature.
    adapter.cache = {3: _FakeQsa(40960, 34816, rows_gather=True)}
    assert adapter._cache_capacity_signature(width=8) not in sigs_w8

    # Dense lane (rows_gather=False): w=8 distinguishes dense_capacity; w=4 stays bucketed.
    adapter.cache = {3: _FakeQsa(2048, 1280, rows_gather=False)}
    s_d1_w8 = adapter._cache_capacity_signature(width=8)
    s_d1_w4 = adapter._cache_capacity_signature(width=4)
    adapter.cache = {3: _FakeQsa(2048, 1536, rows_gather=False)}
    assert adapter._cache_capacity_signature(width=8) != s_d1_w8
    assert adapter._cache_capacity_signature(width=4) == s_d1_w4

    # Tiled scoring (0 < tile < width) still tracks dense_capacity safely.
    monkeypatch.setenv("MTPLX_QSA_SCORE_TILE_ROWS", "4")
    adapter.cache = {3: _FakeQsa(32768, 32000, rows_gather=True)}
    t1 = adapter._cache_capacity_signature(width=8)
    adapter.cache = {3: _FakeQsa(32768, 32256, rows_gather=True)}
    assert adapter._cache_capacity_signature(width=8) != t1


def test_warm_turn_adaptive_4_8_starts_at_w4_and_keeps_t_pos_exact():
    # Verify warm-turn seeding logic matches serve_loop behavior:
    # after a high-accept Turn 1, a warm Turn 2 starts on w=4 for 4 rounds.
    shared = bd_depth.SharedDepthStats(greedy=False)
    t = 0.0
    for _ in range(10):
        shared.costs.record(2, 4, 15.0, after_reject=False, now_ms=t)
        shared.costs.record(2, 8, 17.5, after_reject=False, now_ms=t)
        for p in range(7):
            shared.accept.record(False, p, 0.90)
            shared.accept.record(True, p, 0.90)
        t += 20.0

    # Short low-accept warm tool turn stays on w=4.
    ctrl_low = bd_depth.CausalDepthController(shared, block_size=8, candidates=(4, 8))
    ctrl_low._anchor_width = 4
    ctrl_low._anchor_dwell_rounds = max(0, int(ctrl_low._min_dwell_rounds) - 4)
    picks_low = []
    for _ in range(8):
        w, _ = ctrl_low.choose_width(context_tokens=31200, remaining_tokens=512, now_ms=t)
        picks_low.append(w)
        ctrl_low.observe(
            verify_width=w, accepted=0, round_ms=15.0, context_tokens=31200, now_ms=t
        )
        t += 15.0
    assert picks_low[:4] == [4, 4, 4, 4]

    # High-accept warm continuation starts w=4 for 4 rounds then promotes cleanly to w=8.
    ctrl_hi = bd_depth.CausalDepthController(shared, block_size=8, candidates=(4, 8))
    ctrl_hi._anchor_width = 4
    ctrl_hi._anchor_dwell_rounds = max(0, int(ctrl_hi._min_dwell_rounds) - 4)
    picks_hi = []
    for _ in range(6):
        w, _ = ctrl_hi.choose_width(context_tokens=31200, remaining_tokens=512, now_ms=t)
        picks_hi.append(w)
        ctrl_hi.observe(
            verify_width=w, accepted=w - 1, round_ms=15.0 if w == 4 else 17.5,
            context_tokens=31200, now_ms=t,
        )
        t += 16.0
    assert picks_hi[:4] == [4, 4, 4, 4]
    assert picks_hi[4] == 8

    # Hard constraint check: T > 0 fused sampled round keeps exact_verify(False) & row_stable_verify(False).
    src = inspect.getsource(sl.BlockDraftTargetAdapter._get_compiled_fused_round_sampled_program)
    assert "exact_verify(False)" in src
    assert "row_stable_verify(False)" in src


def test_generate_block_draft_warm_turn_seeds_w4_and_cancels_ple_on_error(
    monkeypatch: pytest.MonkeyPatch,
):
    from mtplx.block_draft.spec import (
        BlockDrafterSpec,
        LayerAttention,
        ProposalHead,
    )
    Sampler = sl.Sampler

    spec = BlockDrafterSpec(
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        vocab_size=32,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=8,
        mask_token_id=0,
        tap_layers=(0,),
        target_layers=1,
        layers=(LayerAttention(causal=True, window=64),),
        head=ProposalHead.INDEPENDENT,
    )
    monkeypatch.delenv(bd_depth.ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(bd_depth.ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.setenv(bd_depth.ENV_DEPTH_CANDIDATES, "4,8")
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda _m: True)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sl.mx, "default_device", lambda: mx.gpu)

    rt = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
    # Pre-seed shared stats with high-accept Turn 1 where w=8 looks attractive.
    shared = bd_depth.get_shared_depth_stats(
        rt, mode_tag="lossless", block_size=8, greedy=False
    )
    for k in range(10):
        shared.costs.record(2, 4, 15.0, after_reject=False, now_ms=float(k * 20))
        shared.costs.record(2, 8, 17.0, after_reject=False, now_ms=float(k * 20))
        for p in range(7):
            shared.accept.record(False, p, 0.92)
            shared.accept.record(True, p, 0.92)

    events: list[str] = []
    seen_widths: list[int] = []

    class _WarmSsdAdapter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.length = 31204
            self.hidden_size = spec.hidden_size
            self.is_widened = True
            self._can_compile_verify = True
            self._deferred_gdn_enabled = True
            self._has_ssd_ple = True
            self.text_model = SimpleNamespace()
            self.cache: list[Any] = []
            self.rope_delta = None
            self.tap_capture_mode = "next_attn_hc"
            self.prefill_tokens_completed = 64
            self.prefill_chunks_total = 1
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = 64
            self.prefill_tap_rows_skipped = 0
            self.deferred_gdn_rounds = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.native_verify_rounds = 0
            self.compiled_verify_rounds = 0
            self.eager_verify_rounds = 0
            self.ple_anchor_prefetches = 0
            self.ple_async_overlaps = 0

        def prefill(self, prompt_ids: Any, **kwargs: Any):
            logits = np.full((spec.vocab_size,), -20.0, dtype=np.float32)
            logits[2] = 20.0
            return mx.array(logits), mx.zeros((64, spec.hidden_size), dtype=mx.float32)

        def _resolve_read_plan(self, sampler: Any):
            return (20, 0.95, True)

        def prefetch_ple_anchor(self, anchor: int) -> int:
            events.append(f"anchor:{anchor}")
            return 4

        def start_ple_aux_async(self, block: list[int]) -> bool:
            events.append(f"start:{len(block)}")
            return True

        def cancel_pending_ple_aux(self) -> None:
            events.append("cancel")

        def verify(self, block: list[int], **kwargs: Any):
            seen_widths.append(len(block))
            if len(seen_widths) == 4:
                raise RuntimeError("boom_mid_round")
            self.native_verify_rounds += 1
            on_sub = kwargs.get("on_submitted")
            if callable(on_sub):
                on_sub()
            logits = np.full((len(block), spec.vocab_size), -20.0, dtype=np.float32)
            logits[0, 3] = 20.0
            return sl.VerifyStepResult(
                logits=mx.array(logits),
                taps=mx.zeros((len(block), spec.hidden_size), dtype=mx.float32),
                route="native",
                fused_accept_decision=mx.array([0, 3], dtype=mx.int32),
                fused_accept_ok=mx.array(True),
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.length += int(keep)

        def flush_deferred_gdn(self) -> bool:
            return False

    class _StubDrafter:
        _compiled_enabled = True
        _native_enabled = True
        _fused_kernels_enabled = True
        propose_native = 0
        propose_compiled = 0
        propose_eager = 0
        _compact_head = None

        quantization_info = {"bits": 4, "group_size": 64, "hadamard_h32": False}
        _site = None

        def __init__(self) -> None:
            self.spec = spec

        def _resolve_width(self, candidates: int | None) -> int:
            return 2

        def _default_ring_dtype(self) -> mx.Dtype:
            return mx.float32

        def new_ring(
            self,
            *,
            initial_capacity: int | None = None,
            dtype=None,
            headroom: int = 0,
        ):
            cap = 64 + int(headroom)
            return SimpleNamespace(
                capacity=cap,
                dtype=dtype or mx.float32,
                num_layers=1,
                start=31076,
                end=31140,
                held=64,
                bounded=True,
                window=64,
                keys=[mx.zeros((1, 1, cap, 4), dtype=mx.float32)],
                values=[mx.zeros((1, 1, cap, 4), dtype=mx.float32)],
            )

        def observe(self, ring, taps, *, position: int, sync: bool = False) -> None:
            ring.end = position + int(taps.shape[0])
            ring.held = min(64, ring.end - ring.start)

        def propose(self, ring, anchor: int, *, block_size_override: int | None = None, **kw):
            w = int(block_size_override or spec.block_size)
            n_d = max(1, w - 1)
            cands = np.tile(np.array([[4, 5]], dtype=np.int64), (n_d, 1))
            trans = np.zeros((n_d, 2, 2), dtype=np.float32)
            trans[:, :, 0] = 10.0
            trans[:, :, 1] = -10.0
            return SimpleNamespace(
                candidates=cands,
                transitions=trans,
                nucleus=False,
                vocab_size=spec.vocab_size,
            )

        def propose_with_observe(self, ring, prev_taps, prev_pos, anchor: int, **kw):
            return self.propose(ring, anchor, **kw)

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _WarmSsdAdapter)
    with pytest.raises(RuntimeError, match="boom_mid_round"):
        sl.generate_block_draft(
            rt,
            [1] * 31204,
            drafter_rt=_StubDrafter(),
            sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
            max_tokens=64,
            stop_token_ids=frozenset(),
            restored_length=31140,
        )
    # First 4 rounds of warm turn started at w=4 despite high-accept Turn 1 stats.
    assert seen_widths == [4, 4, 4, 4]
    # Every round kicked anchor prefetch + async block stage, and finally drained on error.
    assert events.count("start:4") == 4
    assert events[-1] == "cancel"
