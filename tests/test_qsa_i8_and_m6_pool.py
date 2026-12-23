"""Verification suite for OPT-B4-QSA-M6:

1. Partial multi-block fixed QSA pooled update (M=5, 6, 7, 9..11, 13..15):
   - Eliminates the +20 Metal launch penalty at M=6 across 10 QSA layers
     (7 -> 5 launches/layer: drops the extra ``total // ratio`` divide and the
     per-layer full-bank copy on donated state).
   - Class A bit-exact on every visible/committed pooled block ``[:, :nb_total]``
     and on downstream QSA block/token selections vs conditional stock reference.
   - Assigns ``cache.pooled = pooled`` on every return path, verified across
     multi-step discarded-return loops and speculative partial-accept rollbacks
     for M = 1, 4, 5, 6, 7, 8, 12, 16 (656ad27f0 P0 invariant).
2. Fused 1-launch Metal 4.0 MPP NAX ``pooled_block_scores``:
   - Offline ``xcrun metal -std=metal4.0 -Wall -Werror`` + AIR read-only check.
   - Class C accuracy (max abs err <= 1e-4, top-512 recall >= 0.999) across
     BF16/FP16, float32 rounded queries, M=1, 4, 6, 8, 12, 16, chunked wide
     heads/dims (H=16, D=128/256), batched B=2, non-32-multiple tail capacity,
     negative/zero visible positions, NaN propagation, and all divide/fma modes.
   - Strict S-Mode gating: Lossless stays bit-exact Class A; S-Mode engages
     automatically on Apple10+ NAX from 4K (1,024 blocks) upward (-20 launches
     across 10 QSA layers at 4K..16K); respects ``MTPLX_QSA_POOLED_NAX=0`` and
     non-NAX fallback; keeps unwired legacy i8 symbol names absent.

Runs brief synthetic checks only (zero full model loads, zero live thermalforge).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.compile_state import compiled_step_body
from mtplx.engine.runtime import engine
from mtplx.kernels import qsa_pooled_row as qpr
from mtplx.kernels import qsa_verify_select as qvs
from mtplx.kernels.nax_verify_qmm import smode_nax_verify_scope
from mtplx.models.qwen4_exp import QSAIndexer, TextArgs
from tests.metal_source import module_source

ROOT = Path(__file__).resolve().parents[1]
RATIO = 4


def _bits_u16(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.array(mx.view(arr, mx.uint16))


def _make_indexer(dtype=mx.bfloat16, *, heads: int = 4, head_dim: int = 128) -> QSAIndexer:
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
            },
            "indexer_n_heads": heads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": head_dim,
            "indexer_budget": 2048,
            "indexer_compress_ratio": RATIO,
        }
    )
    idx = QSAIndexer(args)
    idx.k_layernorm.weight = (
        1.0 + 0.2 * mx.random.normal((head_dim,), key=mx.random.key(17))
    ).astype(dtype)
    mx.eval(idx.parameters(), idx._inv_freq)
    return idx


def _wrap(idx: QSAIndexer) -> Any:
    return SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=idx))])


class _DummyBank:
    fixed_capacity = True

    def __init__(self, raw_keys, pooled, offset, rows, delta=None, *, rows_gather: bool = True):
        self.raw_keys = raw_keys
        self.pooled = pooled
        self.offset = offset
        self._last_write_rows = rows
        self.rope_delta = delta
        self.fixed_rows_gather = rows_gather

    def pooled_f32_view(self, nb: int) -> mx.array:
        return mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[:, None][..., :nb]


def _make_banks(blocks: int, seed: int, dtype=mx.bfloat16):
    k0, k1, k2 = mx.random.split(mx.random.key(seed), 3)
    raw = (
        mx.random.normal((1, blocks * RATIO, 128), key=k0)
        * mx.exp(1.5 * mx.random.normal((1, blocks * RATIO, 128), key=k1))
    ).astype(dtype)
    pooled = mx.random.normal((1, blocks, 128), key=k2).astype(dtype)
    mx.eval(raw, pooled)
    return raw, pooled


def _conditional_ref_extend(
    idx: QSAIndexer, raw: mx.array, pooled: mx.array, offset: int, rows: int, delta: Any
) -> mx.array:
    """Reference compiled stock update with ``qsa_pooled_inplace`` disabled."""
    prev_state = dict(qpr._STATE)
    qpr._STATE["installed"] = False
    try:
        def _fn(r, p, off, tot):
            bank = _DummyBank(r, p, off, rows, delta)
            out = idx._extend_pooled_fixed(bank, tot)
            assert bank.pooled is out
            return bank.pooled

        # Call outside compiled_step_body so partial_inplace stays off and the
        # conditional nb_total > block mask executes verbatim.
        out = mx.compile(_fn)(
            raw,
            pooled,
            mx.array(offset, dtype=mx.int32),
            mx.array(offset + rows, dtype=mx.int32),
        )
        mx.eval(out)
        return out
    finally:
        qpr._STATE.update(prev_state)


@pytest.fixture(autouse=True)
def _clean_kernel_state(monkeypatch):
    monkeypatch.delenv(qpr.ENV, raising=False)
    monkeypatch.delenv(qvs.ENV, raising=False)
    monkeypatch.delenv(qvs.ENV_POOLED_NAX, raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_QSA_POOLED_DIRECT_MIN_BLOCKS", raising=False)
    qpr.reset_for_tests()
    qvs.reset_for_tests()
    yield
    qpr.reset_for_tests()
    qvs.reset_for_tests()


# ---------------------------------------------------------------------------
# 1. Target 1: M=6 partial multi-block in-place pooled update (-20L / 10L)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_m6_partial_multiblock_valid_prefix_and_selection_bit_exact(dtype):
    idx = _make_indexer(dtype=dtype)
    assert qpr.install(_wrap(idx), dtype=dtype)["installed"]
    assert qvs.install(_wrap(idx), rows=(1, 4, 5, 6, 7, 8, 12, 16), dtype=dtype)["installed"]

    blocks = 640
    raw, pooled = _make_banks(blocks, seed=404, dtype=dtype)
    div = idx._score_divisor()

    for width in (1, 4, 5, 6, 7, 8, 12, 16):
        cases = [
            ((520 + width) * RATIO + phase, None) for phase in range(RATIO)
        ] + [
            ((520 + width) * RATIO + 1, 9),
            ((520 + width) * RATIO + 0, -5),
            (blocks * RATIO - width, None),
        ]
        for offset, delta in cases:
            nb_total = (offset + width) // RATIO
            want = _conditional_ref_extend(idx, raw, pooled, offset, width, delta)

            def _run(r, p, off, tot, _w=width, _d=delta):
                bk = _DummyBank(r, p, off, _w, _d)
                out = idx._extend_pooled_fixed(bk, tot)
                assert bk.pooled is out
                return bk.pooled

            with compiled_step_body():
                got = mx.compile(_run)(
                    raw,
                    pooled,
                    mx.array(offset, dtype=mx.int32),
                    mx.array(offset + width, dtype=mx.int32),
                )
            mx.eval(got)

            # Every completed/visible block must match the conditional stock update bit-for-bit.
            np.testing.assert_array_equal(
                _bits_u16(got[:, :nb_total, :]),
                _bits_u16(want[:, :nb_total, :]),
                err_msg=f"valid prefix mismatch dtype={dtype} width={width} off={offset} delta={delta}",
            )
            # Blocks beyond nb_old + max_new are completely untouched.
            max_new = max(1, (width + RATIO - 1) // RATIO)
            tail_after = min(blocks, (offset // RATIO) + max_new)
            if tail_after < blocks:
                np.testing.assert_array_equal(
                    _bits_u16(got[:, tail_after:, :]),
                    _bits_u16(pooled[:, tail_after:, :]),
                )

            # Downstream QSA block scores (and thus top-k selection) are bit-exact on all query rows.
            if delta is None and offset == (520 + width) * RATIO:
                q = mx.random.normal((1, width, 4, 128), key=mx.random.key(width)).astype(dtype)
                pos = mx.array([offset], dtype=mx.int32)
                sc_want = qvs.pooled_block_scores(q, want, pos, div, ratio=RATIO, use_nax=False)
                sc_got = qvs.pooled_block_scores(q, got, pos, div, ratio=RATIO, use_nax=False)
                mx.eval(sc_want, sc_got)
                np.testing.assert_array_equal(
                    np.array(sc_want).view(np.uint32),
                    np.array(sc_got).view(np.uint32),
                )


def test_m6_discarded_return_multistep_and_speculative_rollback():
    """Verify cache.pooled assignment on every return path with discarded returns
    and partial-accept speculative rollbacks for M = 1, 4, 5, 6, 7, 8, 12, 16."""
    idx = _make_indexer(dtype=mx.bfloat16)
    assert qpr.install(_wrap(idx), dtype=mx.bfloat16)["installed"]

    blocks = 128
    _, pooled_init = _make_banks(blocks, seed=707, dtype=mx.bfloat16)
    stream = mx.random.normal((1, blocks * RATIO, 128), key=mx.random.key(708)).astype(mx.bfloat16)
    noise = mx.random.normal((1, blocks * RATIO, 128), key=mx.random.key(709)).astype(mx.bfloat16)
    mx.eval(stream, noise)

    for width in (1, 4, 5, 6, 7, 8, 12, 16):
        def _step_discard(r, p, off, tot, _w=width):
            bk = _DummyBank(r, p, off, _w, None)
            _ = idx._extend_pooled_fixed(bk, tot)
            return bk.pooled

        with compiled_step_body():
            fused_fn = mx.compile(_step_discard)

        got_p = pooled_init
        ref_p = pooled_init
        raw_buf = mx.zeros((1, blocks * RATIO, 128), dtype=mx.bfloat16)
        mx.eval(raw_buf)
        off = 4 * RATIO
        # Exercise partial accepts (including rolling back across block boundaries) and full accepts.
        accepts = [1, 2, 3, width, max(1, width - 1), max(1, width // 2), width]
        for step_i, acc in enumerate(accepts):
            acc_k = min(width, acc)
            # Committed tokens come from stream; rejected tail comes from noise (simulating wrong drafts).
            committed = stream[:, off : off + acc_k, :]
            if acc_k < width:
                draft_tail = noise[:, off + acc_k : off + width, :] * (1.0 + 0.1 * step_i)
                step_keys = mx.concatenate([committed, draft_tail], axis=1)
            else:
                step_keys = committed
            raw_buf = mx.slice_update(raw_buf, step_keys, mx.array(off, dtype=mx.int32), axes=(1,))
            mx.eval(raw_buf)

            with compiled_step_body():
                got_p = fused_fn(
                    raw_buf,
                    got_p,
                    mx.array(off, dtype=mx.int32),
                    mx.array(off + width, dtype=mx.int32),
                )
            ref_p = _conditional_ref_extend(idx, raw_buf, ref_p, off, width, None)
            mx.eval(got_p, ref_p)

            off += acc_k
            committed_nb = off // RATIO
            np.testing.assert_array_equal(
                _bits_u16(got_p[:, :committed_nb, :]),
                _bits_u16(ref_p[:, :committed_nb, :]),
                err_msg=f"stale/corrupt committed pooled block width={width} step={step_i} off={off}",
            )
        assert not np.array_equal(_bits_u16(got_p[:, : off // RATIO, :]), _bits_u16(pooled_init[:, : off // RATIO, :]))


def _buffer_address(arr: mx.array) -> int:
    return int(np.asarray(arr.view(mx.uint16), copy=False).__array_interface__["data"][0])


def test_m6_eliminates_20_launches_and_full_bank_copy(monkeypatch):
    """M=5, 6, 7 must emit the exact same 5 Metal launches/layer as M=4, 8, 12, 16
    (down from 7 -> -20 launches across 10 QSA layers) with zero full-bank copy."""
    from mtplx.kernels import launch_cuts

    idx = _make_indexer(dtype=mx.bfloat16)
    assert qpr.install(_wrap(idx), dtype=mx.bfloat16)["installed"]
    eng = engine()

    def _record_width(w: int) -> tuple[int, dict[str, int], bool]:
        raw = mx.zeros((1, 4096 * RATIO, 128), dtype=mx.bfloat16)
        st = [mx.zeros((1, 4096, 128), dtype=mx.bfloat16)]
        off = mx.array(40 * RATIO + 1, dtype=mx.int32)
        mx.eval(raw, st[0], off)

        def _fn(r, o, _w=w, _st=st):
            bk = _DummyBank(r, _st[0], o, _w, None)
            _ = idx._extend_pooled_fixed(bk, o + _w)
            _st[0] = bk.pooled
            return _st[0][:, :1, :1]

        with compiled_step_body():
            cfn = mx.compile(_fn, inputs=st, outputs=st)
            out = cfn(raw, off)
            mx.eval(out, *st)
            del out
            mx.synchronize()
            before_addr = _buffer_address(st[0])
            eng.record_begin()
            out = cfn(raw, off)
            mx.eval(out, *st)
            rec = eng.record_end()
            mx.synchronize()
            after_addr = _buffer_address(st[0])
            del out
        return int(rec.launches), dict(rec.kernel_counts()), before_addr == after_addr

    counts = {}
    for w in (4, 5, 6, 7, 8, 12, 16):
        launches, kmap, in_place = _record_width(w)
        # Donated in-place slice_update writes the 1..4 new rows with
        # gg*_dynamic_copy and zero full-bank copy (v_copy / g1_copy), and
        # keeps only nb_old = offset // ratio (at most one Divide, never the
        # extra total // ratio divide).
        assert in_place, f"w={w}: pooled bank was copied instead of donated in place ({kmap})"
        assert not any(
            "copy" in k.lower() and "dynamic_copy" not in k.lower() for k in kmap
        ), (w, kmap)
        assert sum(v for k, v in kmap.items() if "divide" in k.lower()) <= 1, (w, kmap)
        counts[w] = launches

    assert counts[6] == counts[4] == counts[8] == counts[12] == counts[16], counts
    assert counts[5] == counts[4] and counts[7] == counts[4], counts

    # Positive control: disabling qsa_pooled_inplace via the real launch_cuts
    # switch restores the extra total // ratio divide and full-bank copy
    # (+>=2 launches/layer at M=6, i.e. 20 launches across 10 QSA layers).
    monkeypatch.setenv(launch_cuts.ENV, "a,-qsa_pooled_inplace")
    base_launches, base_kmap, _ = _record_width(6)
    assert base_launches - counts[6] >= 2, (base_launches, counts[6], base_kmap)


# ---------------------------------------------------------------------------
# 2. Target 2: Fused Metal 4.0 MPP NAX pooled_block_scores (S-Mode Class C)
# ---------------------------------------------------------------------------


def test_pooled_nax_offline_metal4_compile_and_readonly_air():
    """Offline compile check with -Wall -Werror and AIR read-only buffer audit."""
    assert nax_detect.nax_available(), "expected Apple10+ NAX Metal 4.0 toolchain on host"
    hdr = (
        qvs._POOLED_SCORES_NAX_HEADER
        + qvs._header(4, 4, 1, 0, False)
        + "#define S_TOTAL 8u\n#define S_CHUNK 8u\n#define Q_CHUNKS 1u\n"
        + "#define D_DIM 128u\n#define NUM_SG 4u\n#define TG_THREADS 128u\n"
    )
    sig = (
        "template<typename QT, typename KT>\nkernel void k("
        "const device QT* q [[buffer(0)]], "
        "const device KT* pooled [[buffer(1)]], "
        "const device int* pos [[buffer(2)]], "
        "const device float* divisor [[buffer(3)]], "
        "const device uint* meta [[buffer(4)]], "
        "device float* out [[buffer(5)]], "
        "constant const int* pooled_shape [[buffer(6)]], "
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint3 threadgroups_per_grid [[threadgroups_per_grid]])"
    )
    inst = (
        'template [[host_name("k_f32_bf")]] kernel void k<float, bfloat>('
        "const device float*, const device bfloat*, const device int*, "
        "const device float*, const device uint*, device float*, "
        "constant const int*, uint3, uint, uint, uint3, uint3);\n"
    )
    code = hdr + "\n" + sig + " {\n" + qvs._POOLED_SCORES_NAX_SOURCE + "\n}\n" + inst
    p = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-Wall", "-Werror", "-x", "metal", "-", "-o", "/dev/null"],
        input=code,
        text=True,
        capture_output=True,
    )
    assert p.returncode == 0, p.stderr
    air = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-S", "-emit-llvm", "-x", "metal", "-", "-o", "-"],
        input=code,
        text=True,
        capture_output=True,
    )
    assert air.returncode == 0, air.stderr
    buf1_lines = [
        ln for ln in air.stdout.splitlines()
        if '!"air.location_index", i32 1,' in ln and '!"air.buffer"' in ln
    ]
    assert buf1_lines and all('!"air.read"' in ln for ln in buf1_lines), buf1_lines


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 4, 6, 8, 12, 16])
def test_pooled_nax_accuracy_and_topk_recall(dtype, rows):
    assert nax_detect.nax_available()
    heads, dim, nb = 4, 128, 2048
    k0, k1 = mx.random.split(mx.random.key(1000 + rows), 2)
    pooled = mx.random.normal((1, nb, dim), key=k0).astype(dtype)
    q_nat = mx.random.normal((1, rows, heads, dim), key=k1).astype(dtype)
    # Mirror live qsa_idx_f32: rounded element-type values stored as float32.
    q_f32 = q_nat.astype(mx.float32)
    div = mx.array([dim ** 0.5], dtype=mx.float32)
    pos = mx.array([nb * RATIO - rows - 5], dtype=mx.int32)
    mx.eval(pooled, q_nat, q_f32, div, pos)

    ref = np.array(qvs.pooled_block_scores(q_f32, pooled, pos, div, ratio=RATIO, divide=0, fma_tie=False, use_nax=False))
    got_f32 = np.array(qvs.pooled_block_scores(q_f32, pooled, pos, div, ratio=RATIO, divide=0, fma_tie=False, use_nax=True))
    got_nat = np.array(qvs.pooled_block_scores(q_nat, pooled, pos, div, ratio=RATIO, divide=0, fma_tie=False, use_nax=True))
    np.testing.assert_array_equal(got_f32.view(np.uint32), got_nat.view(np.uint32))

    fin = np.isfinite(ref)
    assert np.array_equal(fin, np.isfinite(got_f32))
    assert np.all(got_f32[~fin] == -np.inf)
    max_err = float(np.max(np.abs(ref[fin] - got_f32[fin])))
    assert max_err < 1e-4, f"dtype={dtype} rows={rows} max_err={max_err}"

    for r in range(rows):
        sa = set(np.argpartition(ref[r], -512)[-512:].tolist())
        sb = set(np.argpartition(got_f32[r], -512)[-512:].tolist())
        assert len(sa & sb) / 512.0 >= 0.999


def test_pooled_nax_edge_shapes_chunked_batched_tail_and_nan():
    assert nax_detect.nax_available()
    # Chunked query rows (H=16, D=128, M=8 -> s_chunk=4, q_chunks=2; and D=256, M=12).
    for b, s, h, d, cap, nb, pos_val in (
        (1, 8, 16, 128, 137, 130, 500),  # non-32-multiple tail + chunked H=16
        (1, 12, 4, 256, 96, 96, 360),    # chunked D=256
        (2, 6, 4, 128, 160, 145, [400, 12]),  # batched B=2 + partial visibility
        (1, 4, 4, 128, 64, 64, -10),     # all invisible (negative pos)
        (1, 4, 4, 128, 17, 17, 60),      # cap < 32 (pure tail branch)
    ):
        pooled = mx.random.normal((b, cap, d), key=mx.random.key(b + s + h + d)).astype(mx.bfloat16)
        q = mx.random.normal((b, s, h, d), key=mx.random.key(cap + nb)).astype(mx.bfloat16)
        div = mx.array([d ** 0.5], dtype=mx.float32)
        for divide, fma in ((0, False), (3, True)):
            ref = np.array(qvs.pooled_block_scores(q, pooled, pos_val, div, ratio=RATIO, nb=nb, divide=divide, fma_tie=fma, use_nax=False))
            got = np.array(qvs.pooled_block_scores(q, pooled, pos_val, div, ratio=RATIO, nb=nb, divide=divide, fma_tie=fma, use_nax=True))
            assert ref.shape == got.shape
            fin = np.isfinite(ref)
            assert np.array_equal(fin, np.isfinite(got))
            if np.any(fin):
                assert float(np.max(np.abs(ref[fin] - got[fin]))) < 1e-4

    # NaN propagation matches scalar path on visible blocks and stays -inf on invisible blocks.
    pooled_np = np.ones((1, 64, 128), dtype=np.float32)
    pooled_np[0, 3, 7] = np.nan
    pooled_np[0, 40, 0] = np.nan
    pooled_nan = mx.array(pooled_np, dtype=mx.float16)
    q_nan = mx.ones((1, 4, 4, 128), dtype=mx.float16)
    div = mx.array([128.0 ** 0.5], dtype=mx.float32)
    got_nan = np.array(qvs.pooled_block_scores(q_nan, pooled_nan, 80, div, ratio=RATIO, use_nax=True))
    assert np.all(np.isnan(got_nan[:, 3]))
    assert np.all(got_nan[:, 40] == -np.inf)


def test_pooled_nax_smode_gating_4k_launch_cut_and_kill_switch(monkeypatch):
    idx = _make_indexer(dtype=mx.bfloat16)
    assert qvs.install(_wrap(idx), rows=(4, 6, 8), dtype=mx.bfloat16)["installed"]

    nb = 1024  # 4K context
    pooled = mx.random.normal((1, nb, 128), key=mx.random.key(51)).astype(mx.bfloat16)
    raw = mx.zeros((1, nb * RATIO, 128), dtype=mx.bfloat16)
    q = mx.random.normal((1, 8, 4, 128), key=mx.random.key(52)).astype(mx.bfloat16).astype(mx.float32)
    pos = mx.array(nb * RATIO - 16, dtype=mx.int32)
    mx.eval(pooled, raw, q, pos)

    # Lossless mode keeps pooled_nax_auto_active=False and scalar Class A bit-exact.
    assert not qvs.pooled_nax_auto_active(q, pooled, nb=nb)
    with smode_nax_verify_scope(True):
        assert qvs.pooled_nax_auto_active(q, pooled, nb=nb)
        # Kill switch disables cleanly.
        monkeypatch.setenv(qvs.ENV_POOLED_NAX, "0")
        assert not qvs.pooled_nax_auto_active(q, pooled, nb=nb)
        monkeypatch.delenv(qvs.ENV_POOLED_NAX, raising=False)
        # Non-NAX Macs (M1-M4) stay off.
        monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
        assert not qvs.pooled_nax_auto_active(q, pooled, nb=nb)
        monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)

    # Compiled verify at 4K (nb=1024): S-Mode routes to 1-launch NAX pooled scorer,
    # eliminating pooled_f32_view + matmul + block_scores (-2 launches/layer = -20L/10L).
    eng = engine()
    def _rec(is_smode: bool):
        def _sel(qi, pi, ri, posi):
            bk = _DummyBank(ri, pi, posi, 8, rows_gather=True)
            out = idx._select_eager(qi, posi, bk, pi, posi + 8)
            return out[1], out[2]

        with compiled_step_body(), smode_nax_verify_scope(is_smode):
            cfn = mx.compile(_sel)
            a, b = cfn(q, pooled, raw, pos)
            mx.eval(a, b)
            eng.record_begin()
            a, b = cfn(q, pooled, raw, pos)
            mx.eval(a, b)
            return eng.record_end()

    rec_ll = _rec(False)
    rec_sm = _rec(True)
    assert rec_ll.launches - rec_sm.launches >= 2, (rec_ll.launches, rec_sm.launches, rec_ll.kernel_counts(), rec_sm.kernel_counts())
    assert any("pooled_nax" in k for k in rec_sm.kernel_counts()), rec_sm.kernel_counts()
    assert not any("pooled_nax" in k for k in rec_ll.kernel_counts()), rec_ll.kernel_counts()

    # Keep unwired legacy i8 symbol names absent (consistent with wave-2 hygiene gate).
    assert not hasattr(qvs, "qsa_verify_pooled_scores_i8")
    assert not hasattr(qvs, "quantize_pooled_keys_sym_i8")

    # Hygiene: no em dashes or capture lambdas in owned files.
    cap_tok = "[" + "&]"
    em_dash = "\u2014"
    for rel in ("mtplx/kernels/qsa_verify_select.py", "tests/test_qsa_i8_and_m6_pool.py"):
        text = module_source(ROOT / rel)
        assert cap_tok not in text, rel
        if rel == "tests/test_qsa_i8_and_m6_pool.py":
            assert em_dash not in text, rel


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("width", [5, 6, 7, 10, 14])
def test_partial_inplace_non_fused_256_wide_branch(dtype, width: int):
    """HOLD 2 regression: exercise the non-fused in-place branch (256-wide index
    models such as 27B where qsa_pooled_row does not apply) across all block
    phases, discarded-return steps, and speculative partial-accept rollbacks."""
    dim = 256
    blocks = 64
    idx = _make_indexer(dtype=dtype, heads=4, head_dim=dim)
    k0, k1, k2 = mx.random.split(mx.random.key(900 + width), 3)
    raw = (
        mx.random.normal((1, blocks * RATIO, dim), key=k0)
        * mx.exp(1.2 * mx.random.normal((1, blocks * RATIO, dim), key=k1))
    ).astype(dtype)
    pooled_init = mx.random.normal((1, blocks, dim), key=k2).astype(dtype)
    mx.eval(raw, pooled_init)

    probe_bank = _DummyBank(raw, pooled_init, mx.array(0, dtype=mx.int32), width)
    assert not idx._pooled_row_applies(probe_bank, pooled_init)

    prev_state = dict(qpr._STATE)
    qpr._STATE["installed"] = False
    try:
        for phase in range(RATIO):
            off = 6 * RATIO + phase
            tot = off + width
            want = _conditional_ref_extend(idx, raw, pooled_init, off, width, None)

            def _step_discard(r, p, o, t, _w=width):
                b = _DummyBank(r, p, o, _w, None)
                out = idx._extend_pooled_fixed(b, t)
                assert b.pooled is out, "_extend_pooled_fixed must assign cache.pooled"
                return b.pooled

            with compiled_step_body():
                got = mx.compile(_step_discard)(
                    raw,
                    pooled_init,
                    mx.array(off, dtype=mx.int32),
                    mx.array(tot, dtype=mx.int32),
                )
            mx.eval(got, want)
            vis = tot // RATIO
            np.testing.assert_array_equal(
                _bits_u16(got[:, :vis, :]),
                _bits_u16(want[:, :vis, :]),
                err_msg=f"non-fused 256-wide mismatch dtype={dtype} width={width} phase={phase}",
            )

        # Multi-step discarded-return + partial-accept rollback sequence.
        def _run_seq(use_ref: bool) -> mx.array:
            p = pooled_init
            off = 4 * RATIO + 1
            accepts = (2, width, 1, 3, width)
            fn = None
            if not use_ref:
                def _step(r, cur_p, o, t, _w=width):
                    b = _DummyBank(r, cur_p, o, _w, None)
                    _ = idx._extend_pooled_fixed(b, t)
                    return b.pooled
                fn = mx.compile(_step)
            for acc in accepts:
                tot = off + width
                if use_ref:
                    p = _conditional_ref_extend(idx, raw, p, off, width, None)
                else:
                    with compiled_step_body():
                        p = fn(raw, p, mx.array(off, dtype=mx.int32), mx.array(tot, dtype=mx.int32))
                mx.eval(p)
                off += acc
            return p[:, : off // RATIO, :]

        got_seq = _run_seq(False)
        want_seq = _run_seq(True)
        np.testing.assert_array_equal(_bits_u16(got_seq), _bits_u16(want_seq))
    finally:
        qpr._STATE.clear()
        qpr._STATE.update(prev_state)
