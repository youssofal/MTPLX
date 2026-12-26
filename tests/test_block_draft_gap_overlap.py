"""OPT-A-IDLE-GAPS verification suite (CPU + tiny synthetic Metal GPU only).

Verifies:
1. Bit-exact SSD PLE Layer-0 split-CB overlap vs synchronous gather (BF16/FP16,
   split=0 and split>0, s_wait>0 and s_wait==0, OOB error fail-closed, broadcast
   latch join safety, and 2-layer widened Qwen4 first-use ordering).
2. MTLSharedEvent bounded spin wakeup coherency across chained multi-CB replays.
3. FastLayoutCache + begin_site_with_overlap invalidation on generation bump,
   count/shape/dtype/stride/alias/unevaluated drift, entry eviction,
   before_fallback join guard, and callback-exception non-refusal.
4. On-GPU propose_with_observe_chain (greedy bit-exact + sampled exactness),
   _write_i32_slot in-place mutation + shared-buffer fallback, _read_accept_pair.
5. Reordered P_CB[0] submit with deferred verify rebind/commit: ordering
   (commit strictly before prefetch_ple_anchor), callback-exception one-copy
   lease demotion, abort_check cancel flush, and internal error fail-closed.
6. Dead deferred-MTP hooks removed from mtplx.generation.
"""

from __future__ import annotations

import inspect
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map

from mtplx import generation as gen
from mtplx.attention_context import attention_phase, model_forward_kind
from mtplx.block_draft import serve_loop as sl
from mtplx.block_draft.chain import Sampler, draft_chain
from mtplx.block_draft.model import BlockDrafter, TargetHead
from mtplx.block_draft.runtime import (
    FastBlockDrafterRuntime,
    FastLayoutCache,
    _write_i32_slot,
    begin_site_with_overlap,
)
from mtplx.block_draft.spec import BlockDrafterSpec, LayerAttention, ProposalHead
from mtplx.compile_state import compiled_step_body
from mtplx.engine import runtime as engine_rt
from mtplx.engine.site import ReplaySite, load_early
from mtplx.graphbank import TensorOffsetQSACache
from mtplx.models.qwen4_exp import (
    QSACache,
    TextArgs,
    TextModel,
    compiled_verify_ple_scope,
    verify_capture_scope,
)
from mtplx.ple_row_gather import open_native_ple_table
from mtplx.session_bank import SessionBank, _lease_advance


def _bits_u16(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.array(mx.view(arr, mx.uint16))


def _write_q4_ple_safetensors(
    path: Path,
    *,
    num_rows: int = 256,
    dim: int = 64,
    group_size: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 17,
) -> tuple[dict[str, tuple[int, int]], mx.array]:
    key = mx.random.key(seed)
    dense = (mx.random.normal((num_rows, dim), key=key) * 0.5).astype(dtype)
    w, s, b = mx.quantize(dense, group_size=group_size, bits=4, mode="affine")
    deq = mx.dequantize(w, s, b, group_size=group_size, bits=4, mode="affine")
    mx.eval(w, s, b, deq)

    dt_tag = "BF16" if dtype == mx.bfloat16 else "F16"
    w_bytes = np.array(w, dtype=np.uint32).tobytes()
    s_bytes = np.array(mx.view(s, mx.uint16), dtype=np.uint16).tobytes()
    b_bytes = np.array(mx.view(b, mx.uint16), dtype=np.uint16).tobytes()
    header_obj = {
        "weight": {"dtype": "U32", "shape": list(w.shape), "data_offsets": [0, len(w_bytes)]},
        "scales": {
            "dtype": dt_tag,
            "shape": list(s.shape),
            "data_offsets": [len(w_bytes), len(w_bytes) + len(s_bytes)],
        },
        "biases": {
            "dtype": dt_tag,
            "shape": list(b.shape),
            "data_offsets": [
                len(w_bytes) + len(s_bytes),
                len(w_bytes) + len(s_bytes) + len(b_bytes),
            ],
        },
    }
    h_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(h_bytes) % 8)) % 8
    h_bytes += b" " * pad
    data_base = 8 + len(h_bytes)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(h_bytes)))
        fh.write(h_bytes)
        fh.write(w_bytes)
        fh.write(s_bytes)
        fh.write(b_bytes)
    entries = {
        "weight": (header_obj["weight"], data_base),
        "scales": (header_obj["scales"], data_base),
        "biases": (header_obj["biases"], data_base),
    }
    return entries, deq


def _open_ple_table(
    path: Path,
    entries: dict[str, tuple[dict[str, Any], int]],
    *,
    num_rows: int = 256,
    dim: int = 64,
    group_size: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
    hot_cache_mb: int = 0,
    pin_metadata: bool = True,
    nocache: bool | None = None,
):
    del num_rows, dim, dtype
    tbl = open_native_ple_table(
        path,
        entries,
        bits=4,
        group_size=group_size,
        pin_metadata=pin_metadata,
        hot_cache_mb=hot_cache_mb,
        nocache=nocache,
    )
    assert tbl is not None
    return tbl


def _make_qsa_cache(prompt_len: int, *, capacity: int = 32) -> list[Any]:
    qsa = QSACache(4)
    qsa.kv.step = 4
    qsa.kv.offset = prompt_len
    qsa.kv.keys = mx.ones((1, 1, capacity, 4), dtype=mx.bfloat16)
    qsa.kv.values = mx.full((1, 1, capacity, 4), 2.0, dtype=mx.bfloat16)
    qsa.indexer_budget = 4
    qsa.raw_keys = mx.ones((1, capacity, 4), dtype=mx.bfloat16)
    qsa.pooled = mx.ones((1, capacity // 4, 4), dtype=mx.bfloat16)
    rec = SimpleNamespace(
        cache=[
            mx.full((1, 2, 4), 7.0, dtype=mx.bfloat16),
            mx.full((1, 2, 2), 9.0, dtype=mx.bfloat16),
        ],
        offset=prompt_len,
    )
    mx.eval(qsa.kv.keys, qsa.kv.values, qsa.raw_keys, qsa.pooled, rec.cache[0], rec.cache[1])
    return [qsa, rec]


def _make_tiny_q4_model_and_drafter(
    *,
    hidden: int = 64,
    vocab: int = 96,
    block_size: int = 4,
    candidates: int = 8,
    head_kind: ProposalHead = ProposalHead.PAIRWISE,
):
    load_early()
    spec = BlockDrafterSpec(
        head=head_kind,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        target_layers=2,
        tap_layers=(1,),
        block_size=block_size,
        mask_token_id=0,
        candidates=candidates,
        layers=(LayerAttention(causal=False, window=64),),
        vocab_size=vocab,
        selector_rank=16 if head_kind is ProposalHead.PAIRWISE else 0,
        conv_kernel=2 if head_kind is ProposalHead.PAIRWISE else 0,
        conv_group=4 if head_kind is ProposalHead.PAIRWISE else 0,
    )
    drafter = BlockDrafter(spec)
    emb_w = (mx.random.normal((vocab, hidden), key=mx.random.key(3)) * 0.1).astype(mx.float16)
    lm_w = (mx.random.normal((vocab, hidden), key=mx.random.key(5)) * 0.1).astype(mx.float16)
    drafter.update(
        tree_map(
            lambda a: a.astype(mx.float16)
            if isinstance(a, mx.array) and mx.issubdtype(a.dtype, mx.floating)
            else a,
            drafter.parameters(),
        )
    )
    mx.eval(drafter.parameters(), emb_w, lm_w)

    class _TinyTarget:
        def __init__(self):
            self.args = SimpleNamespace(hidden_size=hidden, vocab_size=vocab, tie_word_embeddings=False)
            self.embed_w = emb_w
            self.lm_w = lm_w
            self.model = SimpleNamespace(
                embed_tokens=lambda ids: self.embed_w[ids],
                layers=[SimpleNamespace(), SimpleNamespace()],
            )
            self.lm_head = lambda x: x @ self.lm_w.T

    class _TinyHead(TargetHead):
        def __init__(self, tm):
            super().__init__(tm)
            self._tm = tm

        def embed(self, token_ids: mx.array) -> mx.array:
            return self._tm.embed_w[token_ids]

        def logits(self, rows: mx.array) -> mx.array:
            return rows.astype(mx.float16) @ self._tm.lm_w.T

        def pinned_arrays(self) -> list[mx.array]:
            return [self._tm.embed_w, self._tm.lm_w]

    tm = _TinyTarget()
    rt = FastBlockDrafterRuntime(drafter, _TinyHead(tm))
    return spec, rt


# ---------------------------------------------------------------------------
# 1. A1: Native Layer-0 split-CB SSD overlap (bit-exact parity & error safety)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("split_val", [0, 4])
def test_native_ple_layer0_overlap_bit_exact_and_join_safe(
    tmp_path: Path, dtype: mx.Dtype, split_val: int
):
    """Unjoined PleSsdTable.stage_async(..., out=aux_buf) handed directly to
    native Engine produces bit-identical output vs synchronous gather for both
    split=0 (proving force_chain fences work) and split>0, and subsequent join()
    never deadlocks."""

    eng = engine_rt.engine()
    dt_str = "bf16" if dtype == mx.bfloat16 else "f16"
    st_path = tmp_path / f"ple_{dt_str}_{split_val}.safetensors"
    num_rows, dim = 256, 64
    meta, deq_ref = _write_q4_ple_safetensors(
        st_path, num_rows=num_rows, dim=dim, group_size=32, dtype=dtype, seed=31
    )
    tbl = _open_ple_table(
        st_path, meta, num_rows=num_rows, dim=dim, group_size=32, dtype=dtype, hot_cache_mb=0
    )
    try:
        seq_rows = 8
        proj = (mx.random.normal((dim, dim), key=mx.random.key(9)) * 0.1).astype(dtype)
        mx.eval(proj)
        eng.pin([proj])

        # First 10 ops only touch x (like embed_tokens + Layer 0); aux is read late.
        def layered_fn(x_in: mx.array, aux_in: mx.array):
            h = x_in
            for _ in range(10):
                h = mx.tanh(h @ proj) + h
            out = h + (aux_in @ proj)
            return out

        x = mx.ones((seq_rows, dim), dtype=dtype)
        aux_buf = mx.zeros((seq_rows, dim), dtype=dtype, stream=mx.cpu)
        mx.eval(x, aux_buf)
        prog, _ = eng.record_function(mx.compile(layered_fn), [x, aux_buf], name="ple_l0_test")
        prog.split = split_val

        aux_ir_buf = prog.ir.inputs[1].buffer
        uses = [
            i
            for i, s in enumerate(prog.ir.steps)
            if any(b == aux_ir_buf for (_, b, _, _) in s.bindings)
        ]
        assert uses and uses[0] > 0, f"expected aux after pre-layer ops, got uses={uses}"

        rng = np.random.default_rng(123)
        for _rd in range(6):
            rids = np.ascontiguousarray(rng.integers(0, num_rows, size=(seq_rows,), dtype=np.int64))
            # Reference synchronous dequant.
            ref_aux = deq_ref[mx.array(rids, dtype=mx.int32)]
            mx.eval(ref_aux)
            ref_out, r_ref = eng.try_run(prog, [x, ref_aux])
            assert r_ref == "" and ref_out is not None

            # Overlapped unjoined stage_async writing directly into aux_buf.
            # Poison aux_buf with zeros first so reading stale bytes would fail immediately.
            aux_buf_np = np.asarray(mx.view(aux_buf, mx.uint16))
            aux_buf_np.fill(0)
            handle = tbl.stage_async(rids, dequant=True, out_dtype=dt_str, out=aux_buf)
            got_out, r_got = eng.run_patient(prog, [x, aux_buf])
            assert r_got == "" and got_out is not None
            # Broadcast latch: calling join() after Engine waited must return immediately.
            joined = tbl.join(handle)
            assert joined is aux_buf
            np.testing.assert_array_equal(_bits_u16(got_out[0]), _bits_u16(ref_out[0]))
    finally:
        tbl.close()


def test_native_ple_layer0_held_cb_split_deterministic(tmp_path: Path):
    """Large uncached cold stage (131,072 rows, hot_cache_mb=0, nocache=True,
    pin_metadata=False) is guaranteed still active when commit_run begins,
    forcing the held command-buffer split (+1 CB vs unsplit) with bit-exact
    output across every row."""

    eng = engine_rt.engine()
    dtype = mx.bfloat16
    num_rows, seq_rows, dim = 131_072, 131_072, 32
    st_path = tmp_path / "ple_held_split.safetensors"
    meta, deq_ref = _write_q4_ple_safetensors(
        st_path, num_rows=num_rows, dim=dim, group_size=32, dtype=dtype, seed=41
    )
    tbl = _open_ple_table(
        st_path,
        meta,
        num_rows=num_rows,
        dim=dim,
        group_size=32,
        dtype=dtype,
        hot_cache_mb=0,
        pin_metadata=False,
        nocache=True,
    )
    try:
        proj = (mx.random.normal((dim, dim), key=mx.random.key(11)) * 0.1).astype(dtype)
        mx.eval(proj)
        eng.pin([proj])

        def layered_fn(x_in: mx.array, aux_in: mx.array):
            h = x_in
            for _ in range(10):
                h = mx.tanh(h @ proj) + h
            return aux_in + h

        x = mx.ones((1, dim), dtype=dtype)
        aux_buf = mx.zeros((seq_rows, dim), dtype=dtype, stream=mx.cpu)
        mx.eval(x, aux_buf)
        prog, _ = eng.record_function(mx.compile(layered_fn), [x, aux_buf], name="ple_held_split")
        prog.split = 0

        aux_ir_buf = prog.ir.inputs[1].buffer
        uses = [
            i
            for i, s in enumerate(prog.ir.steps)
            if any(b == aux_ir_buf for (_, b, _, _) in s.bindings)
        ]
        assert uses and uses[0] > 0, f"expected late aux binding, got uses={uses}"

        rng = np.random.default_rng(77)
        rids = np.ascontiguousarray(rng.permutation(num_rows).astype(np.int64))
        ref_aux = deq_ref[mx.array(rids, dtype=mx.int32)]
        mx.eval(ref_aux)
        ref_out, r_ref = eng.try_run(prog, [x, ref_aux])
        assert r_ref == "" and ref_out is not None
        unsplit_cbs = eng.last_run()["command_buffers"]
        assert unsplit_cbs == 1

        aux_buf_np = np.asarray(mx.view(aux_buf, mx.uint16))
        aux_buf_np.fill(0)
        handle = tbl.stage_async(rids, dequant=True, out_dtype="bf16", out=aux_buf)
        got_out, r_got = eng.run_patient(prog, [x, aux_buf])
        assert r_got == "" and got_out is not None
        split_cbs = eng.last_run()["command_buffers"]
        assert split_cbs == unsplit_cbs + 1, (
            f"expected held-CB split ({unsplit_cbs + 1} CBs), got {split_cbs}"
        )
        assert tbl.join(handle) is aux_buf
        np.testing.assert_array_equal(_bits_u16(got_out[0]), _bits_u16(ref_out[0]))
    finally:
        tbl.close()


def test_native_ple_layer0_post_split_failure_and_recovery(tmp_path: Path):
    """Late-binding program (first_step_using_buffer > 0) with a tail OOB row ID
    commits the pre-PLE command buffer before DedupPlan::build throws, hits the
    post-split failed:ple_stage verdict (waiting on the pre-PLE CB), and leaves
    the engine healthy for a subsequent valid run."""

    eng = engine_rt.engine()
    dtype = mx.bfloat16
    num_rows, seq_rows, dim = 131_072, 131_072, 32
    st_path = tmp_path / "ple_post_split_oob.safetensors"
    meta, deq_ref = _write_q4_ple_safetensors(
        st_path, num_rows=num_rows, dim=dim, group_size=32, dtype=dtype, seed=53
    )
    tbl = _open_ple_table(
        st_path,
        meta,
        num_rows=num_rows,
        dim=dim,
        group_size=32,
        dtype=dtype,
        hot_cache_mb=0,
        pin_metadata=False,
        nocache=True,
    )
    try:
        proj = (mx.random.normal((dim, dim), key=mx.random.key(13)) * 0.1).astype(dtype)
        mx.eval(proj)
        eng.pin([proj])

        def layered_fn(x_in: mx.array, aux_in: mx.array):
            h = x_in
            for _ in range(10):
                h = mx.tanh(h @ proj) + h
            return aux_in + h

        x = mx.ones((1, dim), dtype=dtype)
        aux_buf = mx.zeros((seq_rows, dim), dtype=dtype, stream=mx.cpu)
        mx.eval(x, aux_buf)
        prog, _ = eng.record_function(
            mx.compile(layered_fn), [x, aux_buf], name="ple_post_split_oob"
        )
        prog.split = 0

        aux_ir_buf = prog.ir.inputs[1].buffer
        uses = [
            i
            for i, s in enumerate(prog.ir.steps)
            if any(b == aux_ir_buf for (_, b, _, _) in s.bindings)
        ]
        assert uses and uses[0] > 0, f"expected late aux binding, got uses={uses}"

        rng = np.random.default_rng(91)
        valid_ids = np.ascontiguousarray(rng.permutation(num_rows).astype(np.int64))
        bad_ids = valid_ids.copy()
        # Placing the OOB row at the tail forces DedupPlan::build through 131,071
        # hash-table inserts on GCD so commit_run enters the split path first.
        bad_ids[-1] = num_rows + 5

        h_bad = tbl.stage_async(bad_ids, dequant=True, out_dtype="bf16", out=aux_buf)
        with pytest.raises(engine_rt.ReplayLost) as exc_info:
            eng.try_run(prog, [x, aux_buf])
        assert exc_info.value.code == "ple_stage"
        assert exc_info.value.reason.startswith("failed:ple_stage:")
        with pytest.raises(IndexError):
            tbl.join(h_bad)

        assert not eng.stuck()

        # Subsequent healthy overlapped run must succeed cleanly and stay bit-exact.
        ref_aux = deq_ref[mx.array(valid_ids, dtype=mx.int32)]
        mx.eval(ref_aux)
        ref_out, r_ref = eng.try_run(prog, [x, ref_aux])
        assert r_ref == "" and ref_out is not None

        np.asarray(mx.view(aux_buf, mx.uint16)).fill(0)
        h_ok = tbl.stage_async(valid_ids, dequant=True, out_dtype="bf16", out=aux_buf)
        got_out, r_got = eng.run_patient(prog, [x, aux_buf])
        assert r_got == "" and got_out is not None
        assert tbl.join(h_ok) is aux_buf
        np.testing.assert_array_equal(_bits_u16(got_out[0]), _bits_u16(ref_out[0]))
    finally:
        tbl.close()


def test_native_ple_overlap_step0_and_oob_error_fail_closed(tmp_path: Path):
    """Verify (1) s_wait==0 (aux read at step 0) still waits and stays bit-exact,
    and (2) an unjoined OOB stage_async fails closed before reading stale bytes."""

    eng = engine_rt.engine()
    st_path = tmp_path / "ple_oob.safetensors"
    num_rows, dim = 64, 64
    meta, deq_ref = _write_q4_ple_safetensors(
        st_path, num_rows=num_rows, dim=dim, group_size=32, dtype=mx.bfloat16, seed=7
    )
    tbl = _open_ple_table(
        st_path, meta, num_rows=num_rows, dim=dim, group_size=32, dtype=mx.bfloat16
    )
    try:
        # s_wait == 0 program (reads aux directly at launch 0).
        def immediate_fn(aux_in: mx.array):
            return aux_in * mx.array(2.0, dtype=mx.bfloat16)

        aux = mx.zeros((4, dim), dtype=mx.bfloat16, stream=mx.cpu)
        mx.eval(aux)
        prog0, _ = eng.record_function(mx.compile(immediate_fn), [aux], name="ple_s0")

        rids = np.array([3, 17, 42, 61], dtype=np.int64)
        h_ok = tbl.stage_async(rids, dequant=True, out_dtype="bf16", out=aux)
        out_ok, reason_ok = eng.try_run(prog0, [aux])
        assert reason_ok == "" and out_ok is not None
        tbl.join(h_ok)
        want = deq_ref[mx.array(rids, dtype=mx.int32)] * mx.array(2.0, dtype=mx.bfloat16)
        np.testing.assert_array_equal(_bits_u16(out_ok[0]), _bits_u16(want))

        # OOB unjoined task must NEVER succeed silently on try_run.
        bad_ids = np.array([1, num_rows + 5, 2, 3], dtype=np.int64)
        h_bad = tbl.stage_async(bad_ids, dequant=True, out_dtype="bf16", out=aux)
        got_bad, reason_bad = eng.try_run(prog0, [aux])
        assert got_bad is None and reason_bad == "ple_stage_error"
        with pytest.raises(IndexError):
            tbl.join(h_bad)

        # After join retired the failed entry, valid replays resume cleanly.
        h_after = tbl.stage_async(rids, dequant=True, out_dtype="bf16", out=aux)
        out_after, reason_after = eng.try_run(prog0, [aux])
        assert reason_after == "" and out_after is not None
        tbl.join(h_after)
        np.testing.assert_array_equal(_bits_u16(out_after[0]), _bits_u16(want))
    finally:
        tbl.close()


def test_qwen4_tiny_2layer_ple_first_use_after_layer0_and_ssd_parity(tmp_path: Path):
    """Real 2-layer widened qwen4_exp.TextModel with ple_layer_ids=[2] places
    aux_in's first binding strictly after embed_tokens + Layer 0, and unjoined
    stage_async replay matches synchronous gather bit-for-bit."""

    eng = engine_rt.engine()
    args = TextArgs.from_dict(
        {
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 128,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "linear_attention"],
            "hc_count": 2,
            "hc_lowrank": 16,
            "ple_layer_ids": [2],
            "ple_embed_dim": 64,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ngram_vocab_sizes": [64, 64],
            "ple_conv_kernel_size": 2,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 2,
        }
    )
    m = TextModel(args)
    m.update(
        tree_map(
            lambda a: a.astype(mx.bfloat16)
            if isinstance(a, mx.array) and mx.issubdtype(a.dtype, mx.floating)
            else a,
            m.parameters(),
        )
    )
    mx.eval(m.parameters())
    eng.pin([v for _, v in tree_flatten(m.parameters()) if isinstance(v, mx.array)])

    c0 = m.make_cache()
    out_p = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=c0)
    mx.eval(out_p, *[a for e in c0 for a in e.cache if isinstance(a, mx.array)])
    base_state = [
        c0[0].cache[0],
        c0[0].cache[1],
        c0[1].cache[0],
        c0[1].cache[1],
        c0[1].cache[2],
        c0[1].cache[3],
    ]

    def step(ids_in, aux_in, *st):
        c = m.make_cache()
        c[0].cache[0], c[0].cache[1] = st[0], st[1]
        c[1].cache[0], c[1].cache[1], c[1].cache[2], c[1].cache[3] = st[2], st[3], st[4], st[5]
        taps = {1: None, "_reduced": True}
        with (
            attention_phase("decode_verify"),
            model_forward_kind("target_verify"),
            compiled_step_body(),
            verify_capture_scope(),
            compiled_verify_ple_scope(aux_in),
        ):
            logits = m(ids_in, cache=c, taps=taps)
        return (logits, taps[1])

    cfn = mx.compile(step)
    inp_v = mx.array([[5, 6, 7, 8]], dtype=mx.int32)
    aux_v = mx.zeros((1, 4, 64), dtype=mx.bfloat16, stream=mx.cpu)
    mx.eval(inp_v, aux_v)
    mx.eval(*cfn(inp_v, aux_v, *base_state))
    prog, _ = eng.record_function(cfn, [inp_v, aux_v, *base_state], name="q4_2l_ple")
    aux_b = prog.ir.inputs[1].buffer
    uses = [i for i, s in enumerate(prog.ir.steps) if any(b == aux_b for (_, b, _, _) in s.bindings)]
    assert uses and uses[0] >= 15, f"expected Layer 0 before PLE aux use, got uses={uses}"

    st_path = tmp_path / "q4_ple.safetensors"
    meta, deq = _write_q4_ple_safetensors(
        st_path, num_rows=128, dim=32, group_size=32, dtype=mx.bfloat16, seed=99
    )
    tbl = _open_ple_table(
        st_path, meta, num_rows=128, dim=32, group_size=32, dtype=mx.bfloat16, hot_cache_mb=0
    )
    try:
        rids = np.array([2, 11, 23, 37, 51, 67, 83, 101], dtype=np.int64)
        ref_aux = deq[mx.array(rids, dtype=mx.int32)].reshape(1, 4, 64)
        mx.eval(ref_aux)
        ref_out, r1 = eng.try_run(prog, [inp_v, ref_aux, *base_state])
        assert r1 == "" and ref_out is not None

        h = tbl.stage_async(rids, dequant=True, out_dtype="bf16", out=aux_v)
        got_out, r2 = eng.run_patient(prog, [inp_v, aux_v, *base_state])
        assert r2 == "" and got_out is not None
        tbl.join(h)
        np.testing.assert_array_equal(_bits_u16(got_out[0]), _bits_u16(ref_out[0]))
        np.testing.assert_array_equal(_bits_u16(got_out[1]), _bits_u16(ref_out[1]))
    finally:
        tbl.close()


# ---------------------------------------------------------------------------
# 2. A2: MTLSharedEvent spin wakeup coherency across chained multi-CB runs
# ---------------------------------------------------------------------------


def test_shared_event_spin_wakeup_coherent_multi_cb():
    """Bounded spin_lead_us using MTLSharedEvent wakes coherently with zero
    stale reads across chained multi-CB replays."""

    eng = engine_rt.engine()
    prev_spin = eng.spin_lead_us()
    try:
        eng.set_spin_lead_us(500)

        eye = mx.eye(128, dtype=mx.float32)
        mx.eval(eye)
        eng.pin([eye])

        def chain_fn(x_in: mx.array, add_in: mx.array):
            z = x_in
            for _ in range(10):
                z = (z @ eye) + add_in
            return z

        x = mx.zeros((128, 128), dtype=mx.float32)
        inc = mx.ones((1, 1), dtype=mx.float32)
        mx.eval(x, inc)
        prog, _ = eng.record_function(mx.compile(chain_fn), [x, inc], name="ev_spin_test")
        prog.split = 4
        for r in range(1, 13):
            x_r = mx.full((128, 128), float(r), dtype=mx.float32)
            mx.eval(x_r)
            outs, reason = eng.run_patient(prog, [x_r, inc])
            assert reason == "" and outs is not None
            got = np.asarray(outs[0])
            expected = float(r + 10)
            assert got[0, 0] == expected and got[-1, -1] == expected
            st = eng.last_run()
            assert st["gpu_ns"] > 0
            assert st["command_buffers"] >= 2
    finally:
        eng.set_spin_lead_us(prev_spin)


def test_p2_1_deferred_cb_error_state_machine_and_contract():
    """Verify the P2-1 per-flight atomic error-handoff protocol exhaustively and
    check the matching native executor.h / executor.mm contract.

    Metal limitation: synthetically forcing MTLCommandBufferStatusError on a
    live Metal command buffer requires an out-of-bounds GPU page fault or a
    multi-second Metal watchdog kill, which can reset WindowServer and violates
    safety rules. We therefore verify the exact 4-state single-atomic CAS
    transition table across every thread ordering and inspect the native source
    invariants directly instead of fabricating a GPU fault pass.
    """

    k_pending = 0
    k_left_event_clean = 1
    k_reported_or_abandoned = 2
    k_handler_saw_error = 3

    def run_interleaving(
        *,
        mode: str,
        cb_statuses: tuple[str, ...],
        visible_bad_at_verdict: bool,
        handler_first: bool,
    ) -> tuple[bool, bool]:
        """Return (reported_on_current, deferred_err_armed_for_next)."""
        state = k_pending
        deferred_err = False
        reported_current = False

        def handler() -> None:
            nonlocal state, deferred_err
            # Matches completed_cb + prior_cbs check across all flight CBs.
            any_error = any(s == "error" for s in cb_statuses)
            if any_error:
                if state == k_pending:
                    state = k_handler_saw_error
                elif state == k_left_event_clean:
                    deferred_err = True

        def waiter() -> None:
            nonlocal state, reported_current
            if mode == "abandon":
                state = k_reported_or_abandoned
                return
            bad = visible_bad_at_verdict
            if not bad:
                if mode == "event":
                    if state == k_pending:
                        state = k_left_event_clean
                    elif state == k_handler_saw_error:
                        reported_current = True
                        state = k_reported_or_abandoned
                else:
                    prev = state
                    state = k_reported_or_abandoned
                    if prev == k_handler_saw_error:
                        reported_current = True
            else:
                state = k_reported_or_abandoned
                reported_current = True

        if handler_first:
            handler()
            waiter()
        else:
            waiter()
            handler()
        return reported_current, deferred_err

    for handler_first in (True, False):
        # Clean multi-CB flight never reports or poisons.
        assert run_interleaving(
            mode="event",
            cb_statuses=("completed", "completed"),
            visible_bad_at_verdict=False,
            handler_first=handler_first,
        ) == (False, False)
        assert run_interleaving(
            mode="semaphore",
            cb_statuses=("completed", "completed"),
            visible_bad_at_verdict=False,
            handler_first=handler_first,
        ) == (False, False)

        for err_cbs in (("error", "completed"), ("completed", "error"), ("error",)):
            # Event wake with error already visible reports once, never poisons next.
            assert run_interleaving(
                mode="event",
                cb_statuses=err_cbs,
                visible_bad_at_verdict=True,
                handler_first=handler_first,
            ) == (True, False)
            # Semaphore wake with visible error reports once, never poisons next.
            assert run_interleaving(
                mode="semaphore",
                cb_statuses=err_cbs,
                visible_bad_at_verdict=True,
                handler_first=handler_first,
            ) == (True, False)
            # Abandoned/timed-out flight never arms deferred_err for the next run.
            assert run_interleaving(
                mode="abandon",
                cb_statuses=err_cbs,
                visible_bad_at_verdict=False,
                handler_first=handler_first,
            ) == (False, False)

    # Event wake when status was still Scheduled at initial scan:
    # - handler before waiter CAS -> caught immediately on current flight, no poison.
    # - waiter CAS before handler -> deferred_err armed once, never silently dropped.
    for err_cbs in (("error", "completed"), ("completed", "error"), ("error",)):
        assert run_interleaving(
            mode="event",
            cb_statuses=err_cbs,
            visible_bad_at_verdict=False,
            handler_first=True,
        ) == (True, False)
        assert run_interleaving(
            mode="event",
            cb_statuses=err_cbs,
            visible_bad_at_verdict=False,
            handler_first=False,
        ) == (False, True)

    repo_root = Path(__file__).resolve().parents[1]
    exec_h = (repo_root / "native" / "engine" / "executor.h").read_text(encoding="utf-8")
    exec_mm = (repo_root / "native" / "engine" / "executor.mm").read_text(encoding="utf-8")
    for sym in (
        "kErrPending = 0",
        "kErrLeftByEventClean = 1",
        "kErrReportedOrAbandoned = 2",
        "kErrHandlerSawError = 3",
        "std::shared_ptr<std::atomic<uint8_t>> err_state;",
    ):
        assert sym in exec_h, sym
    for needle in (
        "[flight->all copy]",
        "for (id<MTLCommandBuffer> cb in prior_cbs)",
        "err_state->compare_exchange_strong(",
        "Flight::kErrLeftByEventClean",
        "Flight::kErrHandlerSawError",
        "Flight::kErrReportedOrAbandoned",
    ):
        assert needle in exec_mm, needle


# ---------------------------------------------------------------------------
# 3. A3: FastLayoutCache & begin_site_with_overlap strict invalidation
# ---------------------------------------------------------------------------


def test_fast_layout_cache_unit_invalidations():
    """FastLayoutCache hits only when geometry, generation, count, live entry,
    and prefix (shape, dtype) all match verbatim."""

    cache = FastLayoutCache(max_entries=2)
    a0 = mx.zeros((1, 4), dtype=mx.int32)
    a1 = mx.zeros((2, 8), dtype=mx.bfloat16)
    entry = SimpleNamespace(state="live", program=object())
    entries = {("g1", 42): entry}

    assert cache.lookup("g1", entries, [a0, a1], generation=1, prefix_check_count=1) is None
    cache.record("g1", ("g1", 42), entry, [a0, a1], generation=1, prefix_check_count=1)
    assert cache.lookup("g1", entries, [a0, a1], generation=1, prefix_check_count=1) == (
        ("g1", 42),
        entry,
    )
    assert cache.hits == 1

    # Generation bump invalidates.
    assert cache.lookup("g1", entries, [a0, a1], generation=2, prefix_check_count=1) is None
    cache.record("g1", ("g1", 42), entry, [a0, a1], generation=2, prefix_check_count=1)

    # Prefix shape drift invalidates.
    a0_bad_shape = mx.zeros((1, 8), dtype=mx.int32)
    assert cache.lookup("g1", entries, [a0_bad_shape, a1], generation=2, prefix_check_count=1) is None
    cache.record("g1", ("g1", 42), entry, [a0, a1], generation=2, prefix_check_count=1)

    # Prefix dtype drift invalidates.
    a0_bad_dt = mx.zeros((1, 4), dtype=mx.float32)
    assert cache.lookup("g1", entries, [a0_bad_dt, a1], generation=2, prefix_check_count=1) is None
    cache.record("g1", ("g1", 42), entry, [a0, a1], generation=2, prefix_check_count=1)

    # Input count change invalidates.
    assert cache.lookup("g1", entries, [a0], generation=2, prefix_check_count=1) is None
    cache.record("g1", ("g1", 42), entry, [a0, a1], generation=2, prefix_check_count=1)

    # Entry state leaving live invalidates.
    entry.state = "refused"
    assert cache.lookup("g1", entries, [a0, a1], generation=2, prefix_check_count=1) is None
    entry.state = "live"
    cache.record("g1", ("g1", 42), entry, [a0, a1], generation=2, prefix_check_count=1)

    # Eviction / replacement in entries dict invalidates.
    entries[("g1", 42)] = SimpleNamespace(state="live", program=object())
    assert cache.lookup("g1", entries, [a0, a1], generation=2, prefix_check_count=1) is None
    assert cache.invalidations >= 5


def test_begin_site_with_overlap_real_engine_drift_invalidates_and_joins_fallback():
    """Against the real native Engine, out-of-band stride, shape, dtype, alias,
    and unevaluated changes invalidate FastLayoutCache safely, never execute a
    stale layout, fire before_fallback on fallback, and never refuse a healthy
    program when on_submitted raises."""

    eng = engine_rt.engine()

    def write_add(state: mx.array, delta: mx.array):
        return mx.slice_update(state, state[:, :2] + delta[:, :2], mx.array([0, 0]), axes=(0, 1))

    s0 = mx.zeros((4, 4), dtype=mx.float32)
    d0 = mx.ones((4, 4), dtype=mx.float32)
    mx.eval(s0, d0)
    prog, _ = eng.record_function(mx.compile(write_add), [s0, d0], name="drift_test")

    site = ReplaySite("test.gap_overlap_drift", split=0, fence_strided=False)
    site._engine = eng
    lk_calls = [0]
    orig_lk = site._layout_key

    def _counting_lk(e, arrs):
        lk_calls[0] += 1
        return orig_lk(e, arrs)

    site._layout_key = _counting_lk  # type: ignore[method-assign]
    geom = ("drift", 4, 4)
    base_key = (geom, orig_lk(eng, [s0, d0]))
    live_entry = SimpleNamespace(
        state="live",
        program=prog,
        calls=0,
        native_runs=0,
        cut_dispatches={},
        digest="deadbeef",
        refused="",
    )
    site._entries[base_key] = live_entry  # type: ignore[index]
    cache = FastLayoutCache(max_entries=4)

    # Prime cache (1 layout_key call).
    s1 = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s1)
    t1 = begin_site_with_overlap(
        site, geom, [s1, d0], extra_refs=1, quiet=False, planned=True,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    )
    assert t1.native and lk_calls[0] == 1

    # Steady hit skips layout_key completely!
    s2 = t1.outputs[0]
    t1.outputs = []
    t2 = begin_site_with_overlap(
        site, geom, [s2, d0], extra_refs=1, quiet=False, planned=True,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    )
    assert t2.native and lk_calls[0] == 1 and cache.hits == 1

    # 1) Stride view drift on non-prefix tail input -> rejected in C++, invalidated,
    #    recomputes layout_key, and calls before_fallback before site.begin().
    big = mx.ones((8, 8), dtype=mx.float32)
    mx.eval(big)
    strided_d = big[:4, :4]  # stride (8, 1) != (4, 1)
    fb_hits = [0]
    s3 = t2.outputs[0]
    t2.outputs = []
    t3 = begin_site_with_overlap(
        site, geom, [s3, strided_d], extra_refs=1, quiet=True, planned=False,
        windows=None, kin=geom,
        before_fallback=lambda: fb_hits.__setitem__(0, fb_hits[0] + 1),
        fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    )
    assert not t3.native
    assert fb_hits[0] == 1
    assert lk_calls[0] >= 2
    assert cache.invalidations >= 1

    # Re-prime with contiguous inputs.
    s4 = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s4)
    t4 = begin_site_with_overlap(
        site, geom, [s4, d0], extra_refs=1, quiet=False, planned=True,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    )
    assert t4.native
    inv_before = cache.invalidations

    # 2) Shape drift on tail input (unchecked by prefix_check_count=0).
    d_bad_shape = mx.ones((4, 8), dtype=mx.float32)
    mx.eval(d_bad_shape)
    s5 = t4.outputs[0]
    t4.outputs = []
    t5 = begin_site_with_overlap(
        site, geom, [s5, d_bad_shape], extra_refs=1, quiet=True, planned=False,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    )
    assert not t5.native and cache.invalidations > inv_before

    # 3) Dtype drift on tail input.
    s6 = mx.zeros((4, 4), dtype=mx.float32)
    d_bad_dt = mx.ones((4, 4), dtype=mx.float16)
    mx.eval(s6, d_bad_dt)
    assert begin_site_with_overlap(
        site, geom, [s6, d0], extra_refs=1, quiet=False, planned=True,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    ).native
    inv_before = cache.invalidations
    s7 = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s7)
    assert not begin_site_with_overlap(
        site, geom, [s7, d_bad_dt], extra_refs=1, quiet=True, planned=False,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    ).native
    assert cache.invalidations > inv_before

    # 4) Buffer alias on clobbered program ([s, s]).
    s8 = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s8)
    assert begin_site_with_overlap(
        site, geom, [s8, d0], extra_refs=1, quiet=False, planned=True,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    ).native
    inv_before = cache.invalidations
    s_alias = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s_alias)
    if prog.clobbered_inputs:
        t_al = begin_site_with_overlap(
            site, geom, [s_alias, s_alias], extra_refs=1, quiet=True, planned=False,
            windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
            prefix_check_count=0, dirty_inputs=[],
        )
        assert not t_al.native and cache.invalidations > inv_before

    # 5) Unevaluated lazy input -> catches input_not_evaluated, evaluates all, succeeds natively!
    s9 = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s9)
    assert begin_site_with_overlap(
        site, geom, [s9, d0], extra_refs=1, quiet=False, planned=True,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    ).native
    inv_before = cache.invalidations
    s10 = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s10)
    lazy_d = d0 + 1.0  # intentionally unevaluated
    t_lazy = begin_site_with_overlap(
        site, geom, [s10, lazy_d], extra_refs=1, quiet=False, planned=True,
        windows=None, kin=geom, fast_cache=cache, layout_trusted=True, layout_gen=0,
        prefix_check_count=0, dirty_inputs=[],
    )
    assert t_lazy.native and cache.invalidations > inv_before
    assert float(np.asarray(t_lazy.outputs[0])[0, 0]) == 2.0

    # 6) Callback exception in on_submitted propagates WITHOUT refusing live entry.
    class _CancelBoom(Exception):
        pass

    s11 = mx.zeros((4, 4), dtype=mx.float32)
    mx.eval(s11)
    with pytest.raises(_CancelBoom):
        begin_site_with_overlap(
            site, geom, [s11, d0], extra_refs=1, quiet=False, planned=True,
            windows=None, kin=geom,
            on_submitted=lambda: (_ for _ in ()).throw(_CancelBoom()),
            fast_cache=cache, layout_trusted=True, layout_gen=0,
            prefix_check_count=0, dirty_inputs=[],
        )
    assert live_entry.state == "live" and live_entry.refused == ""


@pytest.mark.parametrize("raise_kind", ["replay_lost_no_write", "generic_error"])
def test_begin_site_with_overlap_propagates_cb_exc_on_nonfatal_run_error(
    monkeypatch: pytest.MonkeyPatch, raise_kind: str
):
    """P3-7: callback exception recorded in cb_exc_box must propagate instead of
    being swallowed behind a fallback Ticket when replay fails without writing
    inputs (or raises a generic exception)."""

    class _CbBoom(RuntimeError):
        pass

    monkeypatch.setattr(engine_rt, "mode", lambda: "1")
    entry = SimpleNamespace(state="live", program=object(), calls=0, refused="")
    refused_calls: list[tuple[str, str]] = []
    counted: list[str] = []

    def _run_patient(_prog, _inputs, **kwargs):
        tp = kwargs.get("then_prepare")
        if callable(tp):
            tp()
        if raise_kind == "replay_lost_no_write":
            raise engine_rt.ReplayLost("failed:command_buffer: synthetic", wrote_inputs=False)
        raise RuntimeError("synthetic run failure")

    fake_engine = SimpleNamespace(run_patient=_run_patient)
    site = SimpleNamespace(
        _open=None,
        _entries={("g", 1): entry},
        _resolve_engine=lambda: fake_engine,
        _layout_key=lambda _eng, _inp: 1,
        _mixed_declines=lambda: False,
        _refuse=lambda e, code, detail: (
            setattr(e, "refused", code),
            refused_calls.append((code, detail)),
        ),
        _count=lambda key: counted.append(key),
        counters={"calls": 0},
    )

    with pytest.raises(_CbBoom, match="callback boom"):
        begin_site_with_overlap(
            site,
            "g",
            [],
            extra_refs=1,
            quiet=True,
            planned=False,
            windows=None,
            kin="g",
            on_submitted=lambda: (_ for _ in ()).throw(_CbBoom("callback boom")),
            layout_trusted=True,
            dirty_inputs=[],
        )
    assert len(refused_calls) == 1
    assert any(c.startswith("refused:") for c in counted)


# ---------------------------------------------------------------------------
# 4. A2: GPU propose_with_observe_chain, _write_i32_slot, _read_accept_pair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_kind", [ProposalHead.INDEPENDENT, ProposalHead.PAIRWISE])
@pytest.mark.parametrize("block_size", [4, 8])
def test_propose_with_observe_chain_greedy_bit_exact_and_sampled_valid(
    head_kind: ProposalHead, block_size: int
):
    spec, rt = _make_tiny_q4_model_and_drafter(head_kind=head_kind, block_size=block_size)
    ring_a = rt.new_ring(headroom=spec.block_size)
    ring_b = rt.new_ring(headroom=spec.block_size)
    taps0 = (mx.random.normal((4, spec.hidden_size), key=mx.random.key(1)) * 0.1).astype(mx.float16)
    mx.eval(taps0)
    rt.observe(ring_a, taps0, position=0, sync=True)
    rt.observe(ring_b, taps0, position=0, sync=True)

    # Greedy bit-exact parity vs propose_with_observe + draft_chain across
    # zero draft accept (keep=1, bonus token only), partial accept, and full accept.
    cand_kw = spec.candidates if head_kind is ProposalHead.INDEPENDENT else None
    prev_pos = 4
    cases = (
        (1, 7, 2),                   # zero draft tokens accepted (bonus only)
        (block_size // 2, 13, 19),   # partial accept
        (block_size, 29, 23),        # full accept
    )
    for keep, anchor, seed in cases:
        taps_r = (
            mx.random.normal((spec.block_size, spec.hidden_size), key=mx.random.key(seed)) * 0.1
        ).astype(mx.float16)
        mx.eval(taps_r)
        ring_a.end = prev_pos + keep
        ring_b.end = prev_pos + keep
        ref_prop = rt.propose_with_observe(
            ring_a, taps_r, prev_pos, anchor=anchor, candidates=cand_kw, quiet=True
        )
        ref_drafts, _ = draft_chain(ref_prop, Sampler(0.0, 1.0, 0), np.random.default_rng(0))
        hk_calls = [0]
        b_mx, b_toks, c_mx, q_mx, sure_mx = rt.propose_with_observe_chain(
            ring_b,
            taps_r,
            prev_pos,
            anchor=anchor,
            greedy=True,
            candidates=cand_kw,
            quiet=True,
            on_submitted=lambda: hk_calls.__setitem__(0, hk_calls[0] + 1),
        )
        assert hk_calls[0] == 1
        assert c_mx is None and q_mx is None and sure_mx is None
        assert tuple(b_mx.shape) == (1, spec.block_size)
        assert b_toks == [anchor, *ref_drafts], (
            f"mismatch block_size={block_size} head={head_kind} keep={keep}: "
            f"{b_toks} != {[anchor, *ref_drafts]}"
        )
        prev_pos += keep

    # Sampled chain walk emits valid block tokens + normalized q_probs rows.
    taps_s = (
        mx.random.normal((spec.block_size, spec.hidden_size), key=mx.random.key(31)) * 0.1
    ).astype(mx.float16)
    rng = np.random.default_rng(42)
    u = mx.array(rng.random(spec.block_size - 1).astype(np.float32), dtype=mx.float32)
    nuc_flag = 1.0 if head_kind is not ProposalHead.PAIRWISE else 0.0
    sp = mx.array([1.0, 0.95, nuc_flag, 0.0, 0.0], dtype=mx.float32)
    mx.eval(taps_s, u, sp)
    ring_b.end = prev_pos + 2
    hk_s = [0]
    bs_mx, bs_toks, cs_mx, qs_mx, sure_mx = rt.propose_with_observe_chain(
        ring_b,
        taps_s,
        prev_pos,
        anchor=11,
        greedy=False,
        uniforms=u,
        sampler_params=sp,
        candidates=cand_kw,
        quiet=True,
        on_submitted=lambda: hk_s.__setitem__(0, hk_s[0] + 1),
    )
    assert hk_s[0] == 1
    assert bs_toks[0] == 11 and len(bs_toks) == spec.block_size
    assert cs_mx is not None and qs_mx is not None and tuple(sure_mx.shape) == (spec.block_size - 1, 2)
    assert tuple(cs_mx.shape) == (spec.block_size - 1, spec.candidates)
    assert tuple(qs_mx.shape) == (spec.block_size - 1, spec.candidates)
    q_np = np.asarray(qs_mx, dtype=np.float32)
    assert np.all(q_np >= 0.0)
    np.testing.assert_allclose(q_np.sum(axis=-1), np.ones(spec.block_size - 1), atol=1e-4)
    c_np = np.asarray(cs_mx, dtype=np.int32)
    for row_i in range(spec.block_size - 1):
        assert bs_toks[row_i + 1] in c_np[row_i].tolist()


def test_write_i32_slot_and_read_accept_pair():
    engine_rt.engine()
    slots: dict[str, mx.array] = {}
    a1, d1 = _write_i32_slot(slots, "anchor", (1, 1), (42,))
    assert d1 is True
    mx.eval(a1)
    a2, d2 = _write_i32_slot(slots, "anchor", (1, 1), (99,))
    assert d2 is False and a2 is a1
    assert int(np.asarray(a2)[0, 0]) == 99

    # Shared view makes buffer non-donatable -> allocates fresh without mutating view!
    alias_view = a2.reshape(1)
    mx.eval(alias_view)
    a3, d3 = _write_i32_slot(slots, "anchor", (1, 1), (777,))
    assert d3 is True and a3 is not a2
    assert int(np.asarray(alias_view)[0]) == 99
    assert int(np.asarray(a3)[0, 0]) == 777

    # _read_accept_pair handles positive and negative signed int32.
    p_pos = mx.array([5, 123456], dtype=mx.int32)
    p_neg = mx.array([-1, 0], dtype=mx.int32)
    mx.eval(p_pos, p_neg)
    assert sl._read_accept_pair(p_pos) == (5, 123456)
    assert sl._read_accept_pair(p_neg) == (-1, 0)


# ---------------------------------------------------------------------------
# 5. A3: Reordered P_CB[0] submit + B1 callback cancel / abort / round error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["normal_order", "callback_cancel", "abort_cancel", "propose_error"])
def test_reordered_propose_submit_ordering_and_lease_demotion(
    monkeypatch: pytest.MonkeyPatch, mode: str
):
    """With reordered P_CB[0] submit, verify:
    - propose commits BEFORE finalize_pending_verify / commit / prefetch_ple_anchor / callback;
    - commit ALWAYS runs strictly BEFORE prefetch_ple_anchor (valid _ple_host_hist);
    - callback cancel inside propose on_submitted demotes one-copy lease cleanly;
    - abort_check cancel flushes pending deferred commit cleanly;
    - internal propose error leaves adapters intact so bank fails closed."""

    from mtplx.one_copy import prompt_lease_fields

    class _CbCancel(Exception):
        pass

    class _PropBoom(Exception):
        pass

    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    monkeypatch.setenv(sl._OVERLAP_SUBMIT_ENV, "1")
    monkeypatch.setattr(sl, "_needs_qwen4_sidecar_aux", lambda _m: False)
    monkeypatch.setattr("mtplx.models.qwen4_exp._qsa_gather_enabled", lambda: True)
    monkeypatch.setattr("mtplx.models.qwen4_exp._qsa_gather_min_context", lambda: 4)

    prompt_ids = list(range(1, 9))
    live_cache = _make_qsa_cache(len(prompt_ids), capacity=32)
    orig_keys_buf = live_cache[0].kv.keys
    bank = SessionBank(
        max_entries=8,
        max_bytes=128 * 1024 * 1024,
        per_session_max_bytes=64 * 1024 * 1024,
    )

    spec, real_drafter = _make_tiny_q4_model_and_drafter(hidden=16, vocab=32, block_size=4, candidates=4)
    events: list[str] = []
    prop_round = [0]

    # Patch methods on the real FastBlockDrafterRuntime instance to record exact
    # submission ordering relative to on_submitted without loading a 35B model.
    def _fake_propose(ring, anchor, *, on_submitted=None, block_size_override=None, **kw):
        prop_round[0] += 1
        events.append(f"propose_submit:{prop_round[0]}")
        if callable(on_submitted):
            on_submitted()
        events.append(f"propose_collect:{prop_round[0]}")
        w = int(block_size_override or spec.block_size)
        return SimpleNamespace(
            candidates=np.tile(np.array([[4, 5, 6, 7]], dtype=np.int64), (w - 1, 1)),
            transitions=np.zeros((w - 1, 4, 4), dtype=np.float32),
            nucleus=True,
            vocab_size=spec.vocab_size,
        )

    def _fake_propose_chain(ring, prev_taps, prev_pos, anchor, *, greedy, on_submitted=None, block_size_override=None, **kw):
        prop_round[0] += 1
        events.append(f"propose_chain_submit:{prop_round[0]}")
        if mode == "propose_error" and prop_round[0] == 2:
            raise _PropBoom("synthetic_propose_err")
        if callable(on_submitted):
            on_submitted()
        events.append(f"propose_chain_collect:{prop_round[0]}")
        w = int(block_size_override or spec.block_size)
        toks = [int(anchor)] + [4] * (w - 1)
        b_mx = mx.array([toks], dtype=mx.int32)
        if greedy:
            mx.eval(b_mx)
            return b_mx, toks, None, None, None
        c_mx = mx.array(np.tile(np.array([[4, 5, 6, 7]], dtype=np.int32), (w - 1, 1)))
        q_mx = mx.full((w - 1, 4), 0.25, dtype=mx.float32)
        sure_mx = mx.full((w - 1, 2), 0.25, dtype=mx.float32)
        mx.eval(b_mx, c_mx, q_mx, sure_mx)
        return b_mx, toks, c_mx, q_mx, sure_mx

    monkeypatch.setattr(real_drafter, "propose", _fake_propose)
    monkeypatch.setattr(real_drafter, "propose_with_observe_chain", _fake_propose_chain)

    inner = SimpleNamespace(
        layers=[],
        embed_tokens=SimpleNamespace(weight=mx.zeros((spec.vocab_size, spec.hidden_size), dtype=mx.bfloat16)),
    )
    text_model = SimpleNamespace(
        model=inner,
        args=SimpleNamespace(hidden_size=spec.hidden_size, vocab_size=spec.vocab_size),
    )
    rt = SimpleNamespace(
        model=text_model,
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        model_path="/fake/qwen4",
        mtp_enabled=True,
        qwen4_fixed_m4_compiled_verify=True,
        one_copy_store=True,
    )

    class _TestAdapter(sl.BlockDraftTargetAdapter):
        def __init__(self, *a, **kw):
            self.rt = rt
            self.text_model = text_model
            self.inner = inner
            self.cache = live_cache
            self.length = len(prompt_ids)
            self.is_widened = True
            self.hidden_size = spec.hidden_size
            self.tap_layers = spec.tap_layers
            self.block_size = spec.block_size
            self.smode_session = None
            self._can_compile_verify = True
            self._native_enabled = True
            self._has_ssd_ple = True
            self._deferred_gdn_enabled = False
            self._deferred_pending_keep = 0
            self._qsa_trim_entries = []
            self._pending_verify_finalize = None
            self._pending_ple_aux_job = None
            self._pending_ple_anchor = []
            self.native_verify_rounds = 0
            self.compiled_verify_rounds = 0
            self.eager_verify_rounds = 0
            self.deferred_gdn_rounds = 0
            self.fused_round_rounds = 0
            self.fused_round_native_rounds = 0
            self.prefill_chunks_total = 1
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = 0
            self.prefill_tap_rows_skipped = 0
            self.prefill_tokens_completed = len(prompt_ids)
            self.ple_anchor_prefetches = 0
            self.ple_async_overlaps = 0
            self.verify_decline_reasons = {}
            self.propose_decline_reasons = {}
            self.verify_site_lifecycle = {}
            self.propose_site_lifecycle = {}
            self.qsa_kv_int8_active = False
            self.qsa_kv_int8_layers = 0
            self._verify_site = None
            self._verify_fast_layout_cache = FastLayoutCache()
            self._round_fast_layout_cache = FastLayoutCache()
            self._verify_layout_trusted = False
            self._verify_layout_gen = 0
            self._round_layout_trusted = False
            self._round_layout_gen = 0
            self._round_last_ring_id = 0
            self._cached_min_cap = 0
            self._cap_epoch = 0
            self._cap_sig_cache = {}
            self._dirty_commit_offsets = []
            self.rope_delta = None
            self.tap_capture_mode = "widened"
            self.prompt_eval_s = 0.0
            self.ple_async_launches = 0
            self.ple_async_waits = 0
            self.ple_async_fallbacks = 0

        def prefill(self, pids, **kw):
            # Bank prompt lease and promote QSACache -> TensorOffsetQSACache.
            logits = np.full((spec.vocab_size,), -10.0, dtype=np.float32)
            logits[9] = 10.0
            last_logits_mx = mx.array(logits)
            pf = prompt_lease_fields(
                self.cache,
                committed_mtp_cache=None,
                hidden=None,
                prompt_len=len(pids),
                boundaries=[],
                runtime=rt,
                resumed_at=0,
                lease_point=None,
            )
            entry = bank.put(
                runtime=rt,
                token_ids=list(pids),
                cache=self.cache,
                logits=last_logits_mx.reshape(1, -1),
                hidden=None,
                hidden_variant="post_norm",
                session_id="s1",
                template_hash="tmpl",
                mtp_history_policy="cycle",
                snapshot_epoch=len(pids),
                **pf,
            )
            assert entry is not None
            self.cache[0] = TensorOffsetQSACache.from_qsa_cache(
                self.cache[0], reserve_tokens=8, capacity_bucket=32
            )
            return last_logits_mx, mx.zeros((4, spec.hidden_size), dtype=mx.float16)

        def prefetch_ple_anchor(self, anchor: int) -> int:
            events.append(f"prefetch_anchor:{anchor}@len={self.length}")
            self.ple_anchor_prefetches += 1
            return 4

        def start_ple_aux_async(self, block) -> bool:
            events.append(f"start_ple:{len(block)}")
            return True

        def cancel_pending_ple_aux(self) -> None:
            events.append("cancel_ple")

        def verify(self, block, *, defer_rebind=False, on_submitted=None, **kw):
            self.finalize_pending_verify()
            events.append(f"verify:defer={defer_rebind}")
            self.native_verify_rounds += 1
            if callable(on_submitted):
                on_submitted()
            # Advance TensorOffsetQSACache offset ahead of prompt just like real verify.
            cur_off = int(self.cache[0].kv.cache[2].item())
            self.cache[0].kv.cache[2] = mx.array(cur_off + len(block), dtype=mx.int32)
            mx.eval(self.cache[0].kv.cache[2])
            if defer_rebind:
                def _fin():
                    events.append("finalize_verify")
                self._pending_verify_finalize = _fin
            logits = mx.zeros((len(block), spec.vocab_size), dtype=mx.float32)
            taps = mx.zeros((len(block), spec.hidden_size), dtype=mx.float16)
            dec = mx.array([1, 10], dtype=mx.int32)
            ok = mx.array(True)
            mx.eval(logits, taps, dec, ok)
            return sl.VerifyStepResult(
                logits=logits,
                taps=taps,
                route="native",
                fused_accept_decision=dec,
                fused_accept_ok=ok,
            )

        def commit(self, keep: int, *, committed_tokens: int) -> None:
            self.finalize_pending_verify()
            self.length += int(keep)
            events.append(f"commit:{keep}->len={self.length}")

    created_adapters: list[_TestAdapter] = []

    def _factory(*a, **kw):
        inst = _TestAdapter(*a, **kw)
        created_adapters.append(inst)
        return inst

    monkeypatch.setattr(sl, "BlockDraftTargetAdapter", _factory)

    cb_seen: list[list[int]] = []

    def _tok_cb(chunk: list[int]) -> None:
        cb_seen.append(list(chunk))
        events.append(f"tok_cb:{chunk}")
        if mode == "callback_cancel" and len(cb_seen) == 2:
            raise _CbCancel("client_gone")

    abort_checks = [0]

    def _abort_fn() -> bool:
        abort_checks[0] += 1
        return mode == "abort_cancel" and abort_checks[0] >= 2

    common_kw = dict(
        drafter_rt=real_drafter,
        sampler=Sampler(temperature=1.0, top_p=0.95, top_k=20),
        max_tokens=7,
        stop_token_ids=frozenset(),
        token_callback=_tok_cb,
        abort_check=_abort_fn,
    )
    if mode == "callback_cancel":
        with pytest.raises(_CbCancel):
            sl.generate_block_draft(rt, prompt_ids, **common_kw)
        # B1: adapter demoted back to stock QSACache with original buffer; lease restorable!
        assert type(live_cache[0]) is QSACache
        assert live_cache[0].kv.keys is orig_keys_buf
        assert created_adapters[0]._pending_verify_finalize is None
        lease = next(iter(bank._entries.values()))
        assert lease.cache_ref is live_cache
        assert _lease_advance(lease) is not None
    elif mode == "propose_error":
        with pytest.raises(_PropBoom):
            sl.generate_block_draft(rt, prompt_ids, **common_kw)
        # Fail closed: adapter stayed TensorOffsetQSACache -> _lease_advance returns None.
        assert isinstance(live_cache[0], TensorOffsetQSACache)
        lease = next(iter(bank._entries.values()))
        assert _lease_advance(lease) is None
        assert created_adapters[0]._pending_verify_finalize is None
        assert "cancel_ple" in events
    elif mode == "abort_cancel":
        sl.generate_block_draft(rt, prompt_ids, **common_kw)
        assert created_adapters[0]._pending_verify_finalize is None
        assert any(e.startswith("commit:") for e in events)
    else:
        sl.generate_block_draft(rt, prompt_ids, **common_kw)
        assert created_adapters[0]._pending_verify_finalize is None
        # The first proposal that follows a verify (a copied prompt continuation can
        # open the answer without one) was submitted BEFORE that verify was
        # finalized, and commit ran strictly BEFORE prefetch_anchor!
        idx_ver = next(i for i, e in enumerate(events) if e.startswith("verify:"))
        idx_sub = next(i for i, e in enumerate(events) if e.startswith("propose_chain_submit:") and i > idx_ver)
        idx_fin = events.index("finalize_verify")
        idx_com = next(i for i, e in enumerate(events) if e.startswith("commit:") and i > idx_sub)
        idx_anc = next(i for i, e in enumerate(events) if e.startswith("prefetch_anchor:") and i > idx_sub)
        idx_col = events.index(events[idx_sub].replace("submit", "collect"))
        assert idx_ver < idx_sub < idx_fin < idx_com < idx_anc < idx_col, events
        # Anchor prefetch saw the incremented committed length (8 + 2 = 10).
        assert events[idx_anc].endswith("@len=10"), events[idx_anc]


# ---------------------------------------------------------------------------
# 6. Cleanup from REV_FIX-MEM_R2.md: dead deferred-MTP hooks removed
# ---------------------------------------------------------------------------


def test_dead_deferred_mtp_hooks_removed():
    src = inspect.getsource(gen._maybe_generate_block_draft) + inspect.getsource(gen.generate_mtpk)
    assert "_mtplx_mtp_deferred_for_block_drafter" not in src
    assert "_mtplx_load_deferred_mtp" not in src
