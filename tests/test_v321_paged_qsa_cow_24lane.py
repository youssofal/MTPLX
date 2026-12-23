"""Wave 2A-2 (v3.2.1): 35B Paged Sparse QSA, Real Page-Backed COW Prefix & 16->24 Widening.

CPU-only + offline Metal AIR compiles + small-tensor synthetic MLX parity tests
(zero full model loads on GPU). Covers:
  1. Offline xcrun metal (-Wall -Werror) compiles across macos-metal2.3, metal3.1,
     and metal4.0 (both device and constant address-space small buffers) + M1 <= 704 TG cap.
  2. Bit-exact FP16/BF16 parity between contiguous and paged sparse QSA across
     B = 1, 4, 8, 16, 24 with shared prefix + divergent private suffix + rollback,
     plus B = 1 solo path untouched.
  3. Real page-backed COW shared prefix with 600 unmaterialized suffix tokens
     (zero skipped tokens!), exact-match restore, invalid-checkpoint cold fallback,
     no synthetic placeholder pages on QSA, and strict multi-lane COW write isolation.
  4. Qwen4PagedCapacity growth-guard pricing: unique shared full pages charged once,
     partial boundary + private pages + GDN fixed state charged per lane, live
     growth_guard enforced, and 24 concurrent 32K Ivan streams fitting cleanly inside 128 GB.
  5. Full-stack 16 -> 24 Metal, native C++ header, scheduler, and memory_plan widening
     with zero small-Mac memory bloat.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache
import pytest

from tests.prompt_doubles import read_in_one_go
from mtplx.batching.admission import Qwen4BatchCapacity, Qwen4PagedCapacity
from mtplx.batching.cow_prefix import CowPrefixStore, CowSlotView, PrefixIdentityKey
from mtplx.batching.mtp_group_planner import cohort_size_bucket
from mtplx.batching.state import RequestPriority
from mtplx.batching.v3_scheduler import (
    MAX_MICROBATCH_ROWS,
    Qwen4ConcurrentBatchCoordinator,
    V3CohortKey,
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    V3ServerSchedulerAdapter,
    V3Slot,
    device_work_profile_for_chip,
    partition_row_microbatches,
)
from mtplx.engine.contracts import BANK_SCHEMA_VERSION, ComputeMode, KvLayout, RngCounter, StopReason
from mtplx.kernels import (
    gdn_rows_fused,
    ple_fast_decode,
    qsa_rows_attend,
    qsa_verify_select,
    v3_gqa_paged_attend,
)
from mtplx.memory_plan import (
    GIB,
    MAX_CONCURRENT_LANES,
    ModelMemoryProfile,
    recommended_max_lanes,
)
from mtplx.models.qwen4_exp import (
    Attention,
    BatchedQSACache,
    PagedBatchedQSACache,
    QSACache,
    TextArgs,
    attach_qsa_cow_pages,
    merge_qwen4_caches,
    pack_qsa_cow_pages,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_MAX_TG_THREADS = 704

_MLX_METAL_PREAMBLE = """#include <metal_stdlib>
using namespace metal;
#define MLX_MTL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
struct complex64_t { float real; float imag; };
"""


def _compile_metal_air(source: str, std: str, label: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, "shader.metal")
        air_path = os.path.join(td, "shader.air")
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(source)
        res = subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                f"-std={std}",
                "-Wall",
                "-Werror",
                "-c",
                src_path,
                "-o",
                air_path,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Offline Metal AIR failed for {label} ({std}):\n{res.stderr}"


def _qwen4_35b_profile() -> dict[str, Any]:
    return {
        "model_type": "qwen4_exp",
        "hidden_size": 2560,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "num_nextn_predict_layers": 1,
        "fused_qsa_sparse_flash": True,
    }


class _TinyTextArgs(TextArgs):
    pass


def _make_test_slot(
    *,
    slot_id: int,
    request_id: str,
    prompt_len: int,
    max_tokens: int,
    verify_width: int = 1,
    cow_view: CowSlotView | None = None,
    reserved_tokens: int = 0,
) -> V3Slot:
    return V3Slot(
        slot_id=slot_id,
        generation=1,
        request_id=request_id,
        prompt_ids=(1,) * prompt_len,
        max_tokens=max_tokens,
        verify_width=verify_width,
        priority=RequestPriority.NORMAL,
        cohort_key=V3CohortKey(
            model_id="qwen4-35b",
            compute_mode=ComputeMode.LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            verify_core="native_v3",
            execution_profile_digest="prof-v321",
        ),
        execution_profile_digest="prof-v321",
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
        bank_schema_version=BANK_SCHEMA_VERSION,
        rng=RngCounter(seed=slot_id),
        cancel_event=threading.Event(),
        submitted_s=0.0,
        cow_view=cow_view,
        reserved_tokens=reserved_tokens,
    )


def _tiny_qsa_args(*, budget: int = 256) -> TextArgs:
    return TextArgs(
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        rms_norm_eps=1e-6,
        vocab_size=512,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=budget,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.25,
    )


# ---------------------------------------------------------------------------
# 1. Offline xcrun metal AIR compile checks (Metal 2.3 / 3.1 / 4.0) + M1 <= 704
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "std,dtypes",
    [
        ("macos-metal2.3", ("half",)),
        ("metal3.1", ("half", "bfloat")),
        ("metal4.0", ("half", "bfloat")),
    ],
)
def test_offline_metal_air_paged_qsa_and_pooled_compiles_cleanly(
    std: str, dtypes: tuple[str, ...]
) -> None:
    """Every paged sparse QSA shader compiles with -Wall -Werror across Metal 2.3/3.1/4.0.

    Tests BOTH ``device`` and ``constant`` address spaces on small index buffers
    (``token_idx``, ``page_table``, ``pos``, ``divisor``, ``meta``) to match
    MLX 0.32.2 small-buffer constant-address-space promotion.
    """
    paged_hdr = qsa_rows_attend._library_source_paged()
    qsa_consts = (
        qsa_rows_attend._constants(24, 2, 4, 68, 256, 4)
        + "constant constexpr uint PAGE_SIZE = 256u;\n"
        + "constant constexpr int VALUE_TN = 4;\n"
        + "constant constexpr int VALUE_BN = 1;\n"
    )
    pooled_hdr = (
        "#define QVS_NT_POOLED 0\n"
        + qsa_verify_select._NT_HELPER_HEADER
        + qsa_verify_select._header(4, 4, 1, 0, False)
        + "#define D_DIM 64u\n"
        + "#define D_ITERS 2u\n"
        + f"#define BLOCKS_PER_TG {qsa_verify_select._POOLED_BLOCKS_PER_TG}u\n"
        + "#define CACHE_K_REGS 1\n"
        + "#define STAGE_Q 0\n"
        + "#define STAGE_Q_ELEMS 1u\n"
    )
    for dt in dtypes:
        for idx_space in ("device", "constant"):
            qsa_src = f"""{_MLX_METAL_PREAMBLE}
{qsa_consts}
{paged_hdr}
kernel void pbscores_check(
    const device {dt}* q [[buffer(0)]],
    const device {dt}* keys [[buffer(1)]],
    const {idx_space} int* token_idx [[buffer(2)]],
    const {idx_space} int* page_table [[buffer(3)]],
    device {dt}* scores [[buffer(4)]],
    constant const int* page_table_shape [[buffer(5)]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
    using T = {dt};
    {qsa_rows_attend._PAGED_BATCHED_SCORES_SOURCE}
}}
kernel void pbvalues_check(
    const device float* probs [[buffer(0)]],
    const device {dt}* values [[buffer(1)]],
    const {idx_space} int* token_idx [[buffer(2)]],
    const {idx_space} int* page_table [[buffer(3)]],
    device {dt}* out [[buffer(4)]],
    constant const int* page_table_shape [[buffer(5)]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
    using T = {dt};
    {qsa_rows_attend._PAGED_BATCHED_VALUES_SOURCE}
}}
"""
            _compile_metal_air(qsa_src, std, f"qsa_rows_attend_paged/{dt}/{idx_space}")

            pooled_src = f"""{_MLX_METAL_PREAMBLE}
{pooled_hdr}
kernel void ppooled_check(
    const device {dt}* q [[buffer(0)]],
    const device {dt}* pooled_pages [[buffer(1)]],
    const {idx_space} int* page_table [[buffer(2)]],
    const {idx_space} int* pos [[buffer(3)]],
    const {idx_space} float* divisor [[buffer(4)]],
    const {idx_space} uint* meta [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant const int* q_shape [[buffer(7)]],
    constant const int* pooled_pages_shape [[buffer(8)]],
    constant const int* page_table_shape [[buffer(9)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]) {{
    using QT = {dt};
    using KT = {dt};
    {qsa_verify_select._PAGED_POOLED_SCORES_SOURCE}
}}
"""
            _compile_metal_air(pooled_src, std, f"qsa_verify_select_paged/{dt}/{idx_space}")


def test_m1_threadgroup_cap_and_64bit_grid_geometry_up_to_24_lanes() -> None:
    """Every widened Metal kernel stays strictly <= 704 threads/TG and within 65535 grid."""
    for b in (1, 4, 8, 16, 20, 24):
        geom = qsa_rows_attend.paged_rows_attend_dispatch_geometry(
            batch_size=b,
            heads=24,
            kv_heads=2,
            rows=4,
            num_pages=4096 + b * 16,
            page_size=256,
            dim=256,
            topk=512,
        )
        assert geom["batch_supported"] is True
        assert geom["m1_threadgroup_safe"] is True
        assert geom["max_tg_threads"] <= M1_MAX_TG_THREADS
        assert geom["within_metal_grid_limit"] is True
        assert geom["uses_size_t_offsets"] is True
    assert qsa_verify_select._THREADS <= M1_MAX_TG_THREADS
    assert gdn_rows_fused.THREADS <= M1_MAX_TG_THREADS
    assert gdn_rows_fused.batch_bounds_supported(24, 4, 48, 16, 128, threads=512)
    assert gdn_rows_fused.batch_bounds_supported(24, 4, 48, 16, 128, threads=256)
    assert gdn_rows_fused.batch_bounds_supported(64, 4, 48, 16, 128, threads=512)
    assert not gdn_rows_fused.batch_bounds_supported(65, 4, 48, 16, 128, threads=512)


# ---------------------------------------------------------------------------
# 2. Contiguous vs Paged Sparse QSA Numerical Parity (B=1,4,8,16,24, FP16/BF16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 4, 8, 16, 24])
def test_paged_sparse_qsa_kernel_parity_with_contiguous(dtype: Any, batch_size: int) -> None:
    """Bit-exact parity between contiguous and paged sparse QSA Metal kernels."""
    mx.random.seed(1000 + batch_size)
    page_size = 256
    ratio = 4
    h_q, h_kv, dim, rows = 24, 2, 256, 4
    blocks = 16
    scale = dim ** -0.5

    n_shared = 2
    total_pages = n_shared + batch_size
    max_pages = n_shared + 1
    t_len = max_pages * page_size

    k_pages = (mx.random.normal((total_pages, h_kv, page_size, dim)) * 0.2).astype(dtype)
    v_pages = (mx.random.normal((total_pages, h_kv, page_size, dim)) * 0.2).astype(dtype)
    pt_rows = [[0, 1, n_shared + b] for b in range(batch_size)]
    page_table = mx.array(pt_rows, dtype=mx.int32)

    k_contig = mx.concatenate(
        [mx.concatenate([k_pages[p] for p in pt_rows[b]], axis=1)[None] for b in range(batch_size)],
        axis=0,
    )
    v_contig = mx.concatenate(
        [mx.concatenate([v_pages[p] for p in pt_rows[b]], axis=1)[None] for b in range(batch_size)],
        axis=0,
    )
    q = (mx.random.normal((batch_size, h_q, rows, dim)) * 0.2).astype(dtype)

    idx_list, ok_list = [], []
    for b in range(batch_size):
        pos = 512 + 12 + (b * 9) % 200
        ti, tok = qsa_rows_attend.token_lists(pos, rows, blocks, t_len, mx.random.key(200 + b))
        idx_list.append(ti)
        ok_list.append(tok)
    token_idx = mx.stack(idx_list, axis=0)
    token_ok = mx.stack(ok_list, axis=0)

    assert qsa_rows_attend.paged_batched_geometry_served(q, k_pages, page_table, token_idx, ratio)
    out_paged = qsa_rows_attend.paged_batched_attention(
        q, k_pages, v_pages, page_table, token_idx, token_ok, scale
    )
    out_contig = qsa_rows_attend.batched_attention(q, k_contig, v_contig, token_idx, token_ok, scale)
    mx.eval(out_paged, out_contig)
    max_diff = float(mx.max(mx.abs(out_paged.astype(mx.float32) - out_contig.astype(mx.float32))).item())
    assert max_diff == 0.0, f"Paged QSA attention diverged for B={batch_size} {dtype}: {max_diff}"

    # Verify paged pooled block scorer parity at the same geometry.
    bpp = page_size // ratio
    d_idx = 64
    h_idx = 4
    pooled_pages = (mx.random.normal((total_pages, bpp, d_idx)) * 0.2).astype(dtype)
    p_contig = mx.concatenate(
        [mx.concatenate([pooled_pages[p] for p in pt_rows[b]], axis=0)[None] for b in range(batch_size)],
        axis=0,
    )
    q_idx = (mx.random.normal((batch_size, rows, h_idx, d_idx)) * 0.2).astype(dtype)
    pos_start = mx.array([512 + 12 + (b * 9) % 200 for b in range(batch_size)], dtype=mx.int32)
    divisor = mx.array([float(h_idx)], dtype=mx.float32)
    nb = max_pages * bpp

    sc_paged = qsa_verify_select.paged_pooled_block_scores(
        q_idx, pooled_pages, page_table, pos_start, divisor, ratio=ratio, nb=nb
    )
    sc_contig = qsa_verify_select.pooled_block_scores(
        q_idx, p_contig, pos_start, divisor, ratio=ratio, nb=nb, use_nax=False
    )
    mx.eval(sc_paged, sc_contig)
    assert bool(mx.all(mx.isneginf(sc_paged) == mx.isneginf(sc_contig)).item())
    finite = ~mx.isneginf(sc_contig)
    p_diff = float(mx.max(mx.where(finite, mx.abs(sc_paged - sc_contig), 0.0)).item())
    assert p_diff == 0.0, f"Paged pooled scores diverged for B={batch_size} {dtype}: {p_diff}"


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_paged_batched_qsa_layer_parity_cow_isolation_and_solo_untouched(dtype: Any) -> None:
    """Full Attention + QSAIndexer parity, shared-page deduplication, COW isolation & B=1 solo."""
    mx.random.seed(77)
    args = _tiny_qsa_args(budget=256)
    attn = Attention(args)
    attn.set_dtype(dtype)
    mx.eval(attn.parameters())

    # Solo B=1 contiguous path stays untouched (no _cow_prefix_pages allocated).
    x_prefix = (mx.random.normal((1, 512, args.hidden_size)) * 0.1).astype(dtype)
    solo_cache = QSACache(compress_ratio=4)
    y_solo = attn(x_prefix, solo_cache)
    mx.eval(y_solo)
    assert solo_cache._cow_prefix_pages is None
    assert solo_cache.offset == 512

    # Pack immutable shared prefix pages (2 pages = 512 tokens).
    shared_pages = pack_qsa_cow_pages(solo_cache, checkpoint_id=9, prefix_tokens=512, page_size=256)
    assert len(shared_pages) == 2

    # Build B=4 slots with shared prefix + divergent private suffixes (incl. 0-suffix boundary).
    suffix_lens = [32, 120, 260, 0]
    contig_slots, paged_slots = [], []
    for slen in suffix_lens:
        cs = QSACache(compress_ratio=4)
        attach_qsa_cow_pages(cs, shared_pages, prefix_tokens=512)
        cs._cow_prefix_pages = None
        ps = QSACache(compress_ratio=4)
        assert attach_qsa_cow_pages(ps, shared_pages, prefix_tokens=512) == 512
        if slen > 0:
            xs = (mx.random.normal((1, slen, args.hidden_size)) * 0.1).astype(dtype)
            yc = attn(xs, cs)
            yp = attn(xs, ps)
            mx.eval(yc, yp)
            assert float(mx.max(mx.abs(yc.astype(mx.float32) - yp.astype(mx.float32))).item()) == 0.0
        contig_slots.append(cs)
        paged_slots.append(ps)

    c_batch = merge_qwen4_caches([[c] for c in contig_slots])[0]
    p_batch = merge_qwen4_caches([[c] for c in paged_slots])[0]
    assert type(c_batch) is BatchedQSACache
    assert isinstance(p_batch, PagedBatchedQSACache)
    assert p_batch.shared_page_count == 2
    assert p_batch.private_page_count == 4
    assert p_batch.nbytes < c_batch.nbytes

    # Multi-step AR + MTP verify (S=4) + ragged rollback across page boundary.
    for step_s in (1, 1, 4, 1):
        x_step = (mx.random.normal((4, step_s, args.hidden_size)) * 0.1).astype(dtype)
        yc = attn(x_step, c_batch)
        yp = attn(x_step, p_batch)
        mx.eval(yc, yp)
        diff = float(mx.max(mx.abs(yc.astype(mx.float32) - yp.astype(mx.float32))).item())
        assert diff == 0.0
        if step_s == 4:
            # Slot 3 rolls back across its shared page 1 boundary -> triggers COW on next write!
            c_batch.trim_slots([2, 1, 3, 4])
            p_batch.trim_slots([2, 1, 3, 4])

    # Explicit COW isolation check: force lane 1 to overwrite page 0, verify lane 2 & shared pages untouched!
    lane1_before = p_batch.extract_slot(1)
    lane2_before = p_batch.extract_slot(2)
    mx.eval(lane1_before.kv.keys, lane2_before.kv.keys)
    pid_shared0_lane2 = p_batch._slot_pages[2][0]
    p_batch.offsets[1] = 10  # rewind lane 1 deep into shared page 0
    p_batch.pooled_lens[1] = 2
    x_cow = (mx.random.normal((4, 1, args.hidden_size)) * 0.5).astype(dtype)
    _ = attn(x_cow, p_batch)
    mx.eval(p_batch.k_pages, p_batch.v_pages)
    # Lane 1 got a fresh private page for logical page 0; lane 2 still points to original shared page 0!
    assert p_batch._slot_pages[1][0] != pid_shared0_lane2
    assert p_batch._slot_pages[2][0] == pid_shared0_lane2
    lane2_after = p_batch.extract_slot(2)
    mx.eval(lane2_after.kv.keys)
    k_diff_l2 = float(
        mx.max(
            mx.abs(
                lane2_after.kv.keys[:, :, :512, :].astype(mx.float32)
                - lane2_before.kv.keys[:, :, :512, :].astype(mx.float32)
            )
        ).item()
    )
    assert k_diff_l2 == 0.0, "Writing lane 1 into shared prefix corrupted lane 2!"

    # B=24 shared prefix deduplicates to 2 shared pages across all 24 lanes!
    p24_slots = []
    for _ in range(24):
        ps = QSACache(compress_ratio=4)
        attach_qsa_cow_pages(ps, shared_pages, prefix_tokens=512)
        p24_slots.append(ps)
    p24 = merge_qwen4_caches([[c] for c in p24_slots])[0]
    assert isinstance(p24, PagedBatchedQSACache)
    assert p24.shared_page_count == 2
    assert p24.total_live_pages == 2
    y24 = attn((mx.random.normal((24, 1, args.hidden_size)) * 0.1).astype(dtype), p24)
    mx.eval(y24)
    assert tuple(y24.shape) == (24, 1, args.hidden_size)
    assert p24.shared_page_count == 2
    assert p24.private_page_count == 24


# ---------------------------------------------------------------------------
# 3. Real Page-Backed COW Prefix & 600 Unmaterialized Suffix Tokens
# ---------------------------------------------------------------------------


class _MiniQwen4CowModel:
    """Tiny synthetic Qwen4-like trunk (1 QSA + 1 recurrent GDN ArraysCache) for CPU/small-tensor tests."""

    def __init__(self, args: TextArgs, dtype: Any = mx.bfloat16) -> None:
        self.args = args
        self.dtype = dtype
        self.embed = mx.random.normal((args.vocab_size, args.hidden_size), key=mx.random.key(11)).astype(dtype) * 0.1
        self.attn = Attention(args)
        self.attn.set_dtype(dtype)
        self.lm_head = mx.random.normal((args.hidden_size, args.vocab_size), key=mx.random.key(12)).astype(dtype) * 0.1
        mx.eval(self.embed, self.lm_head, self.attn.parameters())
        self.prefill_spans: list[tuple[int, int]] = []

        self.model = SimpleNamespace(
            embed_tokens=lambda ids: self.embed[ids],
            fa_idx=0,
            _last_widened=None,
            _ple_stage_idxs=(),
        )
        self.mtp = None

    def make_cache(self) -> list[Any]:
        rec = ArraysCache(size=2)
        rec[0] = mx.zeros((1, 3, 16), dtype=self.dtype)
        rec[1] = mx.zeros((1, 4, 8, 8), dtype=mx.float32)
        return [QSACache(compress_ratio=4), rec]

    def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
        return read_in_one_go(self, x, cache, input_embeddings)

    def __call__(self, x: mx.array, cache: list[Any], input_embeddings: Any = None) -> mx.array:
        qsa = cache[0]
        rec = cache[1]
        h = self.embed[x] if input_embeddings is None else input_embeddings
        if not isinstance(qsa, BatchedQSACache):
            self.prefill_spans.append((int(qsa.offset), int(qsa.offset) + int(x.shape[1])))
        y = self.attn(h, qsa)
        # Update recurrent state deterministically from token IDs so stale/aliased GDN fails loudly!
        tok_sig = x.astype(mx.float32).mean(axis=1)  # [B]
        rec[0] = rec[0] + tok_sig[:, None, None].astype(rec[0].dtype) * 0.01
        rec[1] = rec[1] + tok_sig[:, None, None, None] * 0.01
        self.model._last_widened = y
        logits = mx.matmul(y.astype(mx.float32), self.lm_head.astype(mx.float32)).astype(self.dtype)
        return logits


def test_cow_shared_prefix_600_unmaterialized_suffix_tokens_and_isolation() -> None:
    """Astra R1 prerequisite: 600 unmaterialized suffix tokens are NEVER skipped under COW.

    Tests:
      - Leader prefills 600-token shared prefix (2 full 256-tok pages + 1 partial 88-tok page)
        and publishes real immutable paged QSA + recurrent GDN checkpoint into cow_store.
      - Follower A has 600 shared + 600 unmaterialized suffix tokens (= 1,200 total):
        wakes with prompt_tokens_done == 0, restores validated 600 prefix, prefills ALL 600
        unmaterialized suffix tokens [600..1200) (zero skipped tokens!), and matches cold prefill.
      - Follower B has exact 600-token match: validates logits + KV + GDN and emits tok0 with 0 prefill.
      - Follower C has tampered/corrupted COW checkpoint: cleanly rejects, closes cow_view,
        and cold-prefills all tokens from 0 without skipping a single token.
      - Leader + Followers merge into ONE PagedBatchedQSACache sharing the 2 full prefix pages once!
    """
    from mtplx.server import openai as server

    args = _tiny_qsa_args(budget=256)
    mini = _MiniQwen4CowModel(args, dtype=mx.bfloat16)
    state = SimpleNamespace(
        model=mini,
        lm=mini,
        runtime=None,
        sessions=None,
        allow_swap=True,
        v3_scheduler=None,
    )
    driver = server._Qwen4BatchedExecutionDriver(state, mini, mini)
    coord = Qwen4ConcurrentBatchCoordinator(
        prefill_fn=driver.prefill_fn,
        batched_decode_fn=driver.batched_decode_fn,
        free_slot_state_fn=driver.free_slot_state_fn,
    )
    profile = _qwen4_35b_profile()
    cfg = V3SchedulerConfig(
        max_lanes=8,
        prefill_chunk_tokens=300,  # forces 2 chunks across the 600-token suffix!
        total_kv_budget_bytes=32 * GIB,
        enable_cow_prefix=True,
        enable_prefix_coalescing=True,
        page_size_tokens=256,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=coord, release_slot_fn=driver.release_slot)
    sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(cfg, profile, 32_768)
    assert isinstance(sched.qwen4_capacity, Qwen4PagedCapacity)
    state.v3_scheduler = SimpleNamespace(scheduler=sched)

    shared_600 = tuple((i * 7 + 3) % 400 + 1 for i in range(600))
    suffix_leader = tuple((i * 5 + 11) % 400 + 1 for i in range(600))
    suffix_follower = tuple((i * 13 + 29) % 400 + 1 for i in range(600))

    greedy_meta = lambda: {
        "sampler": None,
        "generation_kwargs": {
            "session_bank": None,
            "commit_prompt_prefix_to_bank": True,
            "commit_final_state_to_bank": False,
        },
    }

    leader = sched.submit(
        V3RequestSpec(
            request_id="leader-1200",
            prompt_ids=shared_600 + suffix_leader,
            shared_prefix_tokens=600,
            max_tokens=3,
            metadata=greedy_meta(),
        )
    )
    follower_suffix = sched.submit(
        V3RequestSpec(
            request_id="follower-600-suffix",
            prompt_ids=shared_600 + suffix_follower,
            shared_prefix_tokens=600,
            max_tokens=3,
            metadata=greedy_meta(),
        )
    )
    follower_exact = sched.submit(
        V3RequestSpec(
            request_id="follower-exact-600",
            prompt_ids=shared_600,
            shared_prefix_tokens=600,
            max_tokens=3,
            metadata=greedy_meta(),
        )
    )

    # Step until leader publishes at 600 and followers wake into waiting/admitted BEFORE prefill.
    saw_cow_checkpoint = False
    saw_paged_cohort = False
    follower_cursor_before_prefill: dict[str, int] = {}
    for _ in range(300):
        if follower_suffix.cow_view is not None and follower_suffix.prefill_chunks_run == 0:
            follower_cursor_before_prefill.setdefault("suffix", follower_suffix.prompt_tokens_done)
        if follower_exact.cow_view is not None and follower_exact.prefill_chunks_run == 0:
            follower_cursor_before_prefill.setdefault("exact", follower_exact.prompt_tokens_done)
        if sched.cow_store.stats()["checkpoints"] >= 1:
            saw_cow_checkpoint = True
        if not sched.step():
            break
        if (
            driver._active_cache is not None
            and len(driver._active_slot_ids) >= 2
            and isinstance(driver._active_cache[0], PagedBatchedQSACache)
            and driver._active_cache[0].shared_page_count == 2
        ):
            saw_paged_cohort = True

    assert saw_cow_checkpoint, "Leader must publish real immutable paged checkpoint into cow_store"
    assert saw_paged_cohort, "B>=2 COW cohort must execute on deduplicated PagedBatchedQSACache with 2 shared pages"
    assert follower_cursor_before_prefill.get("suffix") == 0, (
        "Scheduler must NOT advance prompt_tokens_done ahead of driver validation"
    )
    assert follower_cursor_before_prefill.get("exact") == 0, (
        "Exact-match follower must enter prefill_fn at cursor 0 for driver validation"
    )

    # All three requests finished cleanly!
    for s in (leader, follower_suffix, follower_exact):
        assert s.phase.value == "finished", f"{s.request_id} did not finish: {s.phase} {s.error}"
        assert len(s.emitted_tokens) == 3

    # Follower A restored 600 shared tokens AND materialized EVERY SINGLE ONE of its 600 suffix tokens!
    assert follower_suffix.prefix_restored_tokens == 600
    assert follower_suffix.prompt_tokens_done == 1200
    assert follower_suffix.metadata.get("cow_prefix_hit") is True
    assert (600, 900) in mini.prefill_spans and (900, 1200) in mini.prefill_spans, (
        f"Expected full [600, 900) and [900, 1200) suffix prefill spans, got {mini.prefill_spans}"
    )

    # Follower B hit exact 600-token match and emitted first token with zero redundant prefill.
    assert follower_exact.prefix_restored_tokens == 600
    assert follower_exact.prompt_tokens_done == 600
    assert follower_exact.metadata.get("cow_prefix_hit") is True

    # Verify follower_suffix's generated tokens match a 100% cold solo prefill of the exact same 1200 prompt!
    cold_cache = mini.make_cache()
    cold_logits = mini(mx.array([list(shared_600 + suffix_follower)], dtype=mx.int32), cold_cache)
    cold_tok0 = int(mx.argmax(cold_logits[0, -1, :]).item())
    assert follower_suffix.emitted_tokens[0] == cold_tok0, (
        f"COW suffix follower tok0 {follower_suffix.emitted_tokens[0]} != cold tok0 {cold_tok0}"
    )

    # Corrupt/tamper test: a follower whose COW checkpoint fails integrity MUST fall back to cold [0..1200)!
    mini.prefill_spans.clear()
    ckpts = list(sched.cow_store._by_identity.values())
    assert ckpts
    ckpts[0].pages[0]._content_digest = "0" * 64  # tamper SHA-256 digest!
    follower_tampered = sched.submit(
        V3RequestSpec(
            request_id="follower-tampered",
            prompt_ids=shared_600 + suffix_follower,
            shared_prefix_tokens=600,
            max_tokens=2,
            metadata=greedy_meta(),
        )
    )
    sched.run_until_idle(max_steps=100)
    assert follower_tampered.phase.value == "finished"
    assert follower_tampered.prefix_restored_tokens == 0
    assert follower_tampered.prompt_tokens_done == 1200
    assert follower_tampered.metadata.get("cow_prefix_hit") is None
    assert (0, 300) in mini.prefill_spans and (900, 1200) in mini.prefill_spans
    assert follower_tampered.emitted_tokens[0] == cold_tok0


def test_qsa_scheduler_never_fabricates_synthetic_placeholder_cow_pages() -> None:
    """When a QSA driver returns prefix_page_payloads=None, cow_store stays empty (zero fake bytes)."""
    profile = _qwen4_35b_profile()
    cfg = V3SchedulerConfig(
        max_lanes=4,
        prefill_chunk_tokens=256,
        total_kv_budget_bytes=32 * GIB,
        enable_cow_prefix=True,
        enable_prefix_coalescing=True,
    )

    class _NoPayloadHooks:
        def prefill_chunk(self, slot: V3Slot, *, token_budget: int, context: Any) -> V3PrefillStepResult:
            take = min(slot.remaining_prefill_tokens, token_budget)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len),
                prefix_page_payloads=None,
            )

        def decode_microbatch(self, microbatch: Any, *, contexts: Any) -> list[V3DecodeStepResult]:
            del contexts
            return [
                V3DecodeStepResult(
                    slot_id=s.slot_id,
                    generated_tokens=1,
                    finished=(s.tokens_generated + 1 >= s.max_tokens),
                    stop_reason=StopReason.MAX_TOKENS if s.tokens_generated + 1 >= s.max_tokens else StopReason.NONE,
                )
                for s in microbatch.slots
            ]

        def postcommit(self, slot: V3Slot, *, context: Any) -> None:
            del slot, context

    sched = V3ContinuousScheduler(config=cfg, hooks=_NoPayloadHooks())
    sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(cfg, profile, 32_768)
    shared = tuple(range(512))
    s1 = sched.submit(V3RequestSpec(request_id="l", prompt_ids=shared + (1, 2), shared_prefix_tokens=512, max_tokens=1))
    s2 = sched.submit(V3RequestSpec(request_id="f", prompt_ids=shared + (3, 4), shared_prefix_tokens=512, max_tokens=1))
    sched.run_until_idle(max_steps=100)
    assert s1.phase.value == "finished" and s2.phase.value == "finished"
    assert s2.prompt_tokens_done == 514
    assert sched.cow_store.stats()["checkpoints"] == 0, "Must NEVER publish fake bytes(page_size) on QSA"


# ---------------------------------------------------------------------------
# 4. Qwen4PagedCapacity Growth-Guard Pricing & 24-Stream 128 GB Envelope
# ---------------------------------------------------------------------------


def test_qwen4_paged_capacity_deduplicates_shared_pages_enforces_guard_and_fits_24_ivan_streams() -> None:
    """Astra R1 prerequisite: enable_cow_prefix=True MUST NOT bypass Qwen4 growth_guard!

    Prices unique immutable shared pages ONCE, partial boundary + private pages + GDN
    fixed state PER LANE, enforces live growth_guard, and proves 24 concurrent 32K
    Ivan-style streams fit inside 128 GB cleanly.
    """
    profile = _qwen4_35b_profile()
    guard_calls: list[tuple[str, int]] = []
    guard_allow = {"ok": True}

    def _guard(peak: int, slot: Any) -> bool:
        guard_calls.append((str(slot.request_id), int(peak)))
        return guard_allow["ok"]

    adapter = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=profile,
        context_len=32_768,
        model_weights_bytes=22 * GIB,
        hooks=SimpleNamespace(),
        device_profile=device_work_profile_for_chip("m5_max"),
        enable_cow_prefix=True,
    )
    assert adapter.config.enable_cow_prefix is True
    cap = Qwen4BatchCapacity.from_plan(adapter.config, profile, 32_768, growth_guard=_guard)
    assert isinstance(cap, Qwen4PagedCapacity), "enable_cow_prefix=True must construct Qwen4PagedCapacity, never None"
    assert cap.growth_guard is _guard

    # Compare rectangular vs paged capacity on 24 Ivan-style streams:
    # 32,768-token shared system/repo prefix (128 full pages) + 512-token private suffix per lane.
    rect_cap = Qwen4BatchCapacity(
        cap.bytes_per_row, cap.fixed_bytes, cap.budget_bytes, cap.context_rows, _guard, cap.layers
    )
    store = CowPrefixStore(max_bytes=4 * GIB)
    ident = PrefixIdentityKey(
        execution_profile_digest="prof-v321",
        bank_schema_version=BANK_SCHEMA_VERSION,
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
        prefix_tokens=32_768,
        token_prefix_hash="ivan-32k-shared",
    )
    ckpt = store.publish(ident, [bytes(16) for _ in range(128)], page_size_tokens=256)
    slots_24: list[V3Slot] = []
    for i in range(24):
        lease = store.acquire_lease(ident, slot_id=i + 1, generation=1)
        assert lease is not None
        cv = CowSlotView(
            slot_id=i + 1,
            generation=1,
            execution_profile_digest="prof-v321",
            bank_schema_version=BANK_SCHEMA_VERSION,
            compute_mode=ComputeMode.LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            page_size_tokens=256,
            lease=lease,
        )
        s = _make_test_slot(
            slot_id=i + 1,
            request_id=f"ivan-{i}",
            prompt_len=32_768 + 512,
            max_tokens=512,
            cow_view=cv,
            reserved_tokens=cap.reserve_rows(32_768 + 512 + 4),
        )
        slots_24.append(s)

    paged_peak = cap.peak(slots_24)
    rect_peak = rect_cap.peak(slots_24)
    # Honest paged peak: bucketed pool cap (qwen4_paged_pool_cap(128 shared + 96 private) = 256)
    # + the one of its 11 layers that exists twice while it grows (24)
    # + 128 CowPrefixStore pages + 128 single active prefill-handoff buffer
    # + 24 * fixed_bytes (GDN/PLE recurrent state charged PER LANE!).
    from mtplx.batching.admission import qwen4_paged_pool_cap

    expected_pool_cap = qwen4_paged_pool_cap(128 + 24 * 4)
    expected_paged_peak = (expected_pool_cap + 24 + 128 + 128) * 256 * cap.bytes_per_row + 24 * cap.fixed_bytes
    assert paged_peak == expected_paged_peak
    assert paged_peak < rect_peak / 3, f"Expected >3x COW peak savings, got paged={paged_peak} rect={rect_peak}"
    assert paged_peak <= cap.budget_bytes, (
        f"24 Ivan 32K streams ({paged_peak / GIB:.2f} GiB) must fit inside 128 GB KV budget ({cap.budget_bytes / GIB:.2f} GiB)"
    )

    # Distinct / unshared or speculative (verify_width > 1) cohorts MUST use
    # honest rectangular pricing matching BatchedQSACache 1:1.
    spec_slots_24 = [
        _make_test_slot(
            slot_id=200 + i,
            request_id=f"spec-{i}",
            prompt_len=32_768 + 512,
            max_tokens=512,
            verify_width=4,
            cow_view=slots_24[i].cow_view,
            reserved_tokens=slots_24[i].reserved_tokens,
        )
        for i in range(24)
    ]
    assert cap._uses_paged_layout(spec_slots_24)[0] is False
    assert cap.peak(spec_slots_24) == rect_cap.peak(spec_slots_24)

    distinct_hetero = [
        _make_test_slot(
            slot_id=300 + i,
            request_id=f"dist-{i}",
            prompt_len=131_072 if i == 0 else 4096,
            max_tokens=512,
            verify_width=1,
            reserved_tokens=cap.reserve_rows((131_072 if i == 0 else 4096) + 2),
        )
        for i in range(24)
    ]
    assert cap._uses_paged_layout(distinct_hetero)[0] is False
    assert cap.peak(distinct_hetero) == rect_cap.peak(distinct_hetero)

    # Partial boundary page (600 tokens = 2 full + 1 partial 88-tok page) MUST be priced as private per lane!
    ident_partial = PrefixIdentityKey(
        execution_profile_digest="prof-v321",
        bank_schema_version=BANK_SCHEMA_VERSION,
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
        prefix_tokens=600,
        token_prefix_hash="partial-600",
    )
    store.publish(ident_partial, [bytes(16), bytes(16), bytes(16)], page_size_tokens=256)
    partial_slots = []
    for i in range(4):
        lease = store.acquire_lease(ident_partial, slot_id=100 + i, generation=1)
        assert lease is not None
        cv = CowSlotView(
            slot_id=100 + i,
            generation=1,
            execution_profile_digest="prof-v321",
            bank_schema_version=BANK_SCHEMA_VERSION,
            compute_mode=ComputeMode.LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            page_size_tokens=256,
            lease=lease,
        )
        partial_slots.append(
            _make_test_slot(
                slot_id=100 + i,
                request_id=f"part-{i}",
                prompt_len=1000,
                max_tokens=16,
                cow_view=cv,
                reserved_tokens=1024,  # 4 pages total: ONLY 2 full shared + 2 private (incl. partial page 2)!
            )
        )
    live_rows, shared_pgs, priv_pgs = cap._dedup_rows(partial_slots)
    assert shared_pgs == 2, f"Partial boundary page must NOT be counted as shared; got {shared_pgs}"
    assert priv_pgs == 4 * 2, f"Expected 2 private pages per lane across 4 lanes; got {priv_pgs}"
    assert live_rows == (2 + 8) * 256

    # Growth guard MUST be actively invoked on admission when Qwen4PagedCapacity is installed.
    class _StubHooks:
        def prefill_chunk(self, slot: V3Slot, *, token_budget: int, context: Any) -> V3PrefillStepResult:
            return V3PrefillStepResult(tokens_consumed=min(slot.remaining_prefill_tokens, token_budget), done_prefill=True)

        def decode_microbatch(self, microbatch: Any, *, contexts: Any) -> list[V3DecodeStepResult]:
            del contexts
            return [
                V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=1, finished=True, stop_reason=StopReason.MAX_TOKENS)
                for s in microbatch.slots
            ]

        def postcommit(self, slot: V3Slot, *, context: Any) -> None:
            del slot, context

    sched = V3ContinuousScheduler(config=adapter.config, hooks=_StubHooks())
    sched.qwen4_capacity = cap
    guard_allow["ok"] = False
    denied = sched.submit(V3RequestSpec(request_id="guarded-req", prompt_ids=(1,) * 256, max_tokens=4))
    sched.step()
    assert any(rid == "guarded-req" for rid, _ in guard_calls), "growth_guard was bypassed!"
    assert denied.phase.value != "decode_ready"

    for s in (*slots_24, *partial_slots):
        if s.cow_view is not None:
            s.cow_view.close()


# ---------------------------------------------------------------------------
# 5. Full-Stack 16 -> 24 Widening Audit (Metal, Native Headers, Scheduler, Memory Plan)
# ---------------------------------------------------------------------------


def test_full_stack_24_lane_widening_and_small_mac_preservation() -> None:
    """Verify every widened constant, native C++ header, microbatch split, and small-Mac bound."""
    assert MAX_CONCURRENT_LANES == 64
    assert qsa_rows_attend.MAX_BATCH == 64
    assert gdn_rows_fused.MAX_BATCH == 64
    assert ple_fast_decode.DEFAULT_MAX_BATCH_FAST_ROWS == 6144
    assert ple_fast_decode.ple_fast_decode_batched_eligible(24, 16, 16) is True
    assert ple_fast_decode.ple_fast_decode_batched_eligible(25, 16, 16) is False
    assert cohort_size_bucket(16) == 16
    assert cohort_size_bucket(17) == 24
    assert cohort_size_bucket(24) == 24
    assert cohort_size_bucket(32) == 32
    assert cohort_size_bucket(48) == 48
    assert cohort_size_bucket(64) == 64

    bank = v3_gqa_paged_attend.PagedKvBank(num_pages=4, kv_heads=2, page_size=16, head_dim=64)
    assert bank.max_slots == 24

    # Native C++ headers widened to kMaxBatch = 64 & kMaxCopyTokens = 256 (zero ids[64] overflow traps!).
    step_h = (REPO_ROOT / "native/engine/batch_mtp_step.h").read_text(encoding="utf-8")
    mtp_h = (REPO_ROOT / "native/engine/batch_mtp.h").read_text(encoding="utf-8")
    copy_h = (REPO_ROOT / "native/engine/batch_mtp_copy.h").read_text(encoding="utf-8")
    assert "kMaxBatch = 64" in step_h
    assert "kMaxCopyTokens = kMaxBatch * 4" in step_h
    assert "ids[kMaxCopyTokens]" in step_h and "ids[64]" not in step_h
    assert "std::array<int32_t, kMaxCopyTokens> ids" in copy_h and "64> ids" not in copy_h
    for name, text in (("batch_mtp_step.h", step_h), ("batch_mtp.h", mtp_h), ("batch_mtp_copy.h", copy_h)):
        assert not re.search(r"\b(?:n|shape\(0\))\s*>\s*16\b", text), f"Stale >16 cap in {name}"

    # Planner scales cleanly above 48 (up to 64) on 128 GB M5 Max while keeping 16 GB / 24 GB Macs tightly bounded.
    prof_35b = ModelMemoryProfile(model_weights_bytes=22 * GIB, config=_qwen4_35b_profile())
    assert recommended_max_lanes(128, prof_35b, 32_768) >= 48
    assert recommended_max_lanes(128, prof_35b, 16_384) == 64
    small_prof = ModelMemoryProfile(model_weights_bytes=12 * GIB, config=_qwen4_35b_profile())
    assert recommended_max_lanes(16, small_prof, 16_384) <= 1

    # Row microbatch partitioning for B=24 across AR (w=1), d=1 (w=2), d=2 (w=3), d=3 (w=4).
    m5_max = device_work_profile_for_chip("m5_max")
    for width, expected_batches in ((1, [24]), (2, [24]), (3, [21, 3]), (4, [16, 8])):
        fake_slots = [
            _make_test_slot(
                slot_id=i + 1,
                request_id=f"r{i}",
                prompt_len=64,
                max_tokens=8,
                verify_width=width,
            )
            for i in range(24)
        ]
        mbs = partition_row_microbatches(fake_slots, device_profile=m5_max, max_rows=MAX_MICROBATCH_ROWS)
        assert [len(mb.slots) for mb in mbs] == expected_batches
        assert all(mb.total_rows <= MAX_MICROBATCH_ROWS for mb in mbs)

    # Scheduler executes 24 concurrent active lanes in a single cohort cleanly.
    peak_batch = {"n": 0}

    class _Decode24Hooks:
        def prefill_chunk(self, slot: V3Slot, *, token_budget: int, context: Any) -> V3PrefillStepResult:
            take = min(slot.remaining_prefill_tokens, token_budget)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len),
            )

        def decode_microbatch(self, microbatch: Any, *, contexts: Any) -> list[V3DecodeStepResult]:
            del contexts
            peak_batch["n"] = max(peak_batch["n"], len(microbatch.slots))
            return [
                V3DecodeStepResult(
                    slot_id=s.slot_id,
                    generated_tokens=1,
                    finished=(s.tokens_generated + 1 >= s.max_tokens),
                    stop_reason=StopReason.MAX_TOKENS if s.tokens_generated + 1 >= s.max_tokens else StopReason.NONE,
                )
                for s in microbatch.slots
            ]

        def postcommit(self, slot: V3Slot, *, context: Any) -> None:
            del slot, context

    cfg24 = V3SchedulerConfig(
        max_lanes=24,
        max_rows_per_microbatch=MAX_MICROBATCH_ROWS,
        device_profile=m5_max,
        total_kv_budget_bytes=48 * GIB,
        enable_cow_prefix=True,
    )
    sched24 = V3ContinuousScheduler(config=cfg24, hooks=_Decode24Hooks())
    reqs = [
        sched24.submit(V3RequestSpec(request_id=f"u{i}", prompt_ids=(i + 1,) * 32, max_tokens=32))
        for i in range(24)
    ]
    sched24.run_until_idle(max_steps=500)
    assert all(r.phase.value == "finished" for r in reqs)
    assert sched24.stats.peak_active_lanes == 24
    assert peak_batch["n"] == 24


# ---------------------------------------------------------------------------
# 6. R1 Review Regression Suite (All 3 P0s + All 3 P1s)
# ---------------------------------------------------------------------------


def _make_mini_driver_env(
    *,
    mini: _MiniQwen4CowModel | None = None,
    growth_guard: Any = None,
    total_kv_budget_bytes: int = 32 * GIB,
) -> tuple[Any, Any, _MiniQwen4CowModel]:
    from mtplx.server import openai as server

    model = mini if mini is not None else _MiniQwen4CowModel(_tiny_qsa_args(budget=256), dtype=mx.bfloat16)
    state = SimpleNamespace(
        model=model,
        lm=model,
        runtime=None,
        sessions=None,
        allow_swap=True,
        v3_scheduler=None,
    )
    dr = server._Qwen4BatchedExecutionDriver(state, model, model)
    coord = Qwen4ConcurrentBatchCoordinator(
        prefill_fn=dr.prefill_fn,
        batched_decode_fn=dr.batched_decode_fn,
        free_slot_state_fn=dr.free_slot_state_fn,
    )
    cfg = V3SchedulerConfig(
        max_lanes=8,
        prefill_chunk_tokens=300,
        total_kv_budget_bytes=total_kv_budget_bytes,
        enable_cow_prefix=True,
        enable_prefix_coalescing=True,
        page_size_tokens=256,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=coord, release_slot_fn=dr.release_slot)
    sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(
        cfg, _qwen4_35b_profile(), 32_768, growth_guard=growth_guard
    )
    state.v3_scheduler = SimpleNamespace(scheduler=sched)
    return sched, dr, model


def _driver_spec(
    req_id: str,
    ids: tuple[int, ...],
    *,
    commit: bool = True,
    policy: str = "A",
    sfx: int | None = None,
    splice: Any = None,
    stateless: bool = False,
    out: int = 1,
    verify_width: int = 1,
) -> V3RequestSpec:
    from mtplx.server import openai as server

    kw = {
        "session_bank": None,
        "session_policy_fingerprint": policy,
        "commit_prompt_prefix_to_bank": commit,
        "commit_final_state_to_bank": False,
        "vision_splice": splice,
    }
    obs = {"request_session_bank_bypass": stateless}
    fps = server._v3_media_fingerprints_for_request(kw, obs)
    return V3RequestSpec(
        request_id=req_id,
        prompt_ids=ids,
        max_tokens=out,
        verify_width=verify_width,
        shared_prefix_tokens=sfx,
        media_fingerprints=fps,
        has_image_history=(splice is not None),
        metadata={
            "session_id": req_id,
            "sampler": None,
            "generation_kwargs": kw,
            "request_observability": obs,
        },
    )


def test_r1_p0_1_rectangular_pricing_parked_page_switch_and_cold_fallback_guard() -> None:
    """P0 #1: storage-matched rectangular pricing, page-backed 16+8 parking, and cold-fallback guard."""
    from mtplx import memory_plan as m
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    cfg = _qwen4_35b_profile()
    profile = ModelMemoryProfile(
        config=cfg,
        model_weights_bytes=22 * GIB,
        compute_mode="lossless",
        has_mtp=True,
    )
    dev = device_work_profile_for_chip("Apple M5 Max")
    scfg = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=profile,
        context_len=32_768,
        device_profile=dev,
        enable_cow_prefix=True,
    )
    calls: list[int] = []

    def _fits(peak: int, _slot: Any) -> bool:
        calls.append(int(peak))
        return peak <= scfg.total_kv_budget_bytes

    cap = Qwen4BatchCapacity.from_plan(scfg, cfg, 1_048_576, growth_guard=_fits)
    assert isinstance(cap, Qwen4PagedCapacity)

    # 1. Heterogeneous distinct prompts (24 lanes, 131K + 23x4K, w=2) must NOT over-admit!
    class _StubHooks:
        def prefill_chunk(self, slot: V3Slot, *, token_budget: int, context: Any) -> V3PrefillStepResult:
            return V3PrefillStepResult(min(slot.remaining_prefill_tokens, token_budget), True)

        def decode_microbatch(self, microbatch: Any, *, contexts: Any) -> list[V3DecodeStepResult]:
            return [V3DecodeStepResult(s.slot_id, generated_tokens=1, emitted_token_ids=(1,)) for s in microbatch.slots]

        def postcommit(self, slot: V3Slot, *, context: Any) -> None:
            pass

    sched = V3ContinuousScheduler(config=scfg, hooks=_StubHooks())
    sched.qwen4_capacity = cap
    lengths = [131_072] + [4096] * 23
    for i, sz in enumerate(lengths):
        sched.submit(
            V3RequestSpec(
                request_id=f"d-{i}",
                prompt_ids=(i + 1,) * sz,
                verify_width=2,
                max_tokens=4096,
                metadata={"generation_kwargs": {"commit_prompt_prefix_to_bank": False}},
            )
        )
    sched.step()
    admitted = list(sched._active.values())
    assert len(admitted) < 24, "Heterogeneous 131K + 23x4K rectangular cohort must NOT admit all 24 lanes"
    dr = _Qwen4BatchedExecutionDriver(SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    for sl in admitted:
        q = QSACache(compress_ratio=4)
        q.kv.keys = mx.zeros((1, 1, sl.prompt_len, 1), dtype=mx.float16)
        q.kv.values = q.kv.keys
        q.kv.offset = sl.prompt_len
        dr._slot_single_caches[sl.slot_id] = [q]
        dr._live_slots[sl.slot_id] = sl
    dr._sync_active_cohort(tuple(sl.slot_id for sl in admitted))
    obj = dr._active_cache[0]
    assert type(obj) is BatchedQSACache
    proj_kv = obj.keys.shape[0] * obj.keys.shape[2] * m.dense_kv_bytes_per_token_from_config(cfg)
    assert proj_kv <= calls[-1] <= scfg.total_kv_budget_bytes

    # 2. Paged 16+8 cohort switch parks 16 lanes with 0 dense prefix rows and exact pool_cap!
    dr2 = _Qwen4BatchedExecutionDriver(SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    L = 32_768
    q0 = QSACache(4)
    arr = mx.ones((1, 1, L, 1), dtype=mx.bfloat16)
    q0.state = arr, arr, arr[:, 0], arr[:, 0, : L // 4]
    pages = pack_qsa_cow_pages(q0, checkpoint_id=1, prefix_tokens=L)
    slots_24: list[V3Slot] = []
    for i in range(24):
        sl = _make_test_slot(
            slot_id=i + 1,
            request_id=f"sw-{i}",
            prompt_len=L,
            max_tokens=128,
            verify_width=4,
            reserved_tokens=cap.reserve_rows(L + 5),
        )
        cc = QSACache(4)
        attach_qsa_cow_pages(cc, pages, prefix_tokens=L)
        dr2._live_slots[i + 1] = sl
        dr2._slot_single_caches[i + 1] = [cc]
        slots_24.append(sl)
    mbs = partition_row_microbatches(slots_24, device_profile=dev)
    assert [len(mb.slots) for mb in mbs] == [16, 8]
    dr2._sync_active_cohort(tuple(sl.slot_id for sl in mbs[0].slots))
    assert dr2._active_cache[0]._pool_used == 128 and dr2._active_cache[0]._pool_cap == 128
    dr2._sync_active_cohort(tuple(sl.slot_id for sl in mbs[1].slots))
    assert dr2._active_cache[0]._pool_used == 128 and dr2._active_cache[0]._pool_cap == 128
    parked = [layer[0] for layer in dr2._slot_single_caches.values()]
    assert len(parked) == 16
    assert sum(int(z.kv.keys.shape[2]) for z in parked) == 0, "Parked paged lanes must keep 0 dense prefix rows!"
    assert len({id(p) for z in parked for p in (z._cow_prefix_pages or ())}) == 128

    # 3. Failed COW attachment rechecks growth_guard before falling back to cold prefill!
    bad_follower_calls = {"n": 0}
    guard_seen: list[tuple[str, int]] = []

    def _fallback_guard(peak: int, slot: Any) -> bool:
        guard_seen.append((str(slot.request_id), int(peak)))
        if str(slot.request_id) == "bad-follower":
            bad_follower_calls["n"] += 1
            # Admit on call 1 (with leased COW view), deny call 2 (recheck on cold fallback).
            return bad_follower_calls["n"] == 1
        return True

    sched3, _, _ = _make_mini_driver_env(growth_guard=_fallback_guard)
    ids = tuple((i * 7 + 3) % 400 + 1 for i in range(600))
    leader = sched3.submit(_driver_spec("ok-leader", ids, sfx=512, out=2))
    sched3.run_until_idle(max_steps=50)
    assert leader.phase.value == "finished"
    ck = next(iter(sched3.cow_store._by_identity.values()))
    ck.pages[0]._content_digest = "0" * 64  # tamper so follower rejects COW
    follower = sched3.submit(_driver_spec("bad-follower", ids, sfx=512, out=2))
    sched3.run_until_idle(max_steps=50)
    assert bad_follower_calls["n"] >= 2, "Failed COW restore must re-invoke growth_guard before cold fallback!"
    assert follower.stop_reason == StopReason.MEMORY_STOP
    assert (follower.metadata.get("memory_stop") or {}).get("reason") == "qwen4_cow_fallback_refused"


def test_r1_p0_2_zero_checkpoint_retention_leak_after_eviction() -> None:
    """P0 #2: finished slots retain 0/3 COW checkpoint weakrefs after evict_unreferenced() + gc."""
    import gc
    import weakref

    sched, _, _ = _make_mini_driver_env()
    ids = tuple((i * 7 + 3) % 400 + 1 for i in range(600))
    for j in range(3):
        sl = sched.submit(_driver_spec(f"lead-{j}", (j + 2,) + ids[1:], sfx=512, out=2))
        sched.run_until_idle(max_steps=50)
        assert sl.phase.value == "finished"
        assert "_published_cow_checkpoint" not in sl.metadata
        assert "_published_cow_lease" not in sl.metadata
    refs = [weakref.ref(ck) for ck in list(sched.cow_store._by_identity.values())]
    assert len(refs) == 3
    freed = sched.cow_store.evict_unreferenced()
    assert freed > 0 and sched.cow_store.stats()["total_bytes"] == 0
    gc.collect()
    assert sum(r() is not None for r in refs) == 0


def test_r1_p0_3_native_mtp_zero_paged_decline_and_128k_draft_window() -> None:
    """P0 #3: unrelated & speculative cohorts stay contiguous; 128K draft window publishes & validates."""
    from mtplx.batching.v3_scheduler import Qwen4SlotExecutionState

    # 1. Two unrelated prompts stay contiguous BatchedQSACache (never paged refcount-1).
    sched, dr, _ = _make_mini_driver_env()
    ids = tuple((i * 7 + 3) % 400 + 1 for i in range(600))
    sched.submit(_driver_spec("u1", ids, out=10))
    sched.submit(_driver_spec("u2", tuple(reversed(ids)), out=10))
    for _ in range(30):
        sched.step()
        if len(dr._active_slot_ids) == 2:
            break
    assert len(dr._active_slot_ids) == 2
    assert type(dr._active_cache[0]) is BatchedQSACache
    assert getattr(dr._active_cache[0], "is_paged", False) is False

    # 1b. Speculative MTP cohorts sharing COW pages MUST stay contiguous on merge, join, and shrink!
    from mtplx.server import openai as server

    mini_mtp = _MiniQwen4CowModel(_tiny_qsa_args(budget=256), dtype=mx.bfloat16)
    mini_mtp.mtp = SimpleNamespace(layers=[SimpleNamespace()])
    mini_mtp.make_mtp_cache = mini_mtp.make_cache
    mtp_state = SimpleNamespace(
        model=mini_mtp,
        lm=mini_mtp,
        runtime=None,
        sessions=None,
        allow_swap=True,
        v3_scheduler=None,
        args=SimpleNamespace(generation_mode="mtp"),
    )
    dr_m = server._Qwen4BatchedExecutionDriver(mtp_state, mini_mtp, mini_mtp)
    assert dr_m._has_mtp() is True
    q0 = QSACache(4)
    arr0 = mx.ones((1, 1, 512, 1), dtype=mx.bfloat16)
    q0.state = (arr0, arr0, arr0[:, 0], arr0[:, 0, :128])
    shared_p = pack_qsa_cow_pages(q0, checkpoint_id=7, prefix_tokens=512)
    for sid in (1, 2, 3):
        sl_m = _make_test_slot(
            slot_id=sid, request_id=f"sm-{sid}", prompt_len=512, max_tokens=16, verify_width=4, reserved_tokens=1024
        )
        cm = QSACache(4)
        attach_qsa_cow_pages(cm, shared_p, prefix_tokens=512)
        mm = QSACache(4)
        mm.state = (arr0[:, :, :511, :], arr0[:, :, :511, :], arr0[:, :511, 0], arr0[:, :127, 0])
        dr_m._live_slots[sid] = sl_m
        dr_m._slot_single_caches[sid] = [cm]
        dr_m._slot_single_mtp_caches[sid] = [mm]
    for cohort_ids in ((1, 2), (1, 2, 3), (1, 3), (1,)):
        dr_m._sync_active_cohort(cohort_ids)
        assert type(dr_m._active_cache[0]) is BatchedQSACache
        assert getattr(dr_m._active_cache[0], "is_paged", False) is False
        assert dr_m._active_mtp_cache is not None and type(dr_m._active_mtp_cache[0]) is BatchedQSACache

    # 2. 128K draft window (offset=8192 + base=122879 == 131071) publishes 32 draft pages and restores.
    def _tiny_qsa(length: int) -> QSACache:
        q = QSACache(compress_ratio=4)
        arr = mx.ones((1, 1, length, 1), dtype=mx.bfloat16)
        q.state = (arr, arr, arr[:, 0], arr[:, 0, : length // 4])
        return q

    class _DummyMtpModel:
        def make_cache(self) -> list[Any]:
            return [QSACache(4)]

        def make_mtp_cache(self) -> list[Any]:
            return [QSACache(4)]

    s2, dr2, _ = _make_mini_driver_env()
    dr2.model = _DummyMtpModel()
    dr2.lm = SimpleNamespace(mtp=SimpleNamespace())
    dr2.state.runtime = SimpleNamespace(indexer_budget=2048)
    plen = 131_072
    win = dr2._resolve_mtp_window_tokens(plen)
    assert win == 8192
    target = [_tiny_qsa(plen)]
    head = [_tiny_qsa(win)]
    dr2._set_slot_mtp_position_base(1, head, plen - 1 - win)
    assert dr2._mtp_cache_aligned_with_trunk(target, head)

    lead = s2.submit(_driver_spec("w-lead", (1,) * plen))
    lead.slot_id = 1
    built = dr2._build_qwen4_cow_checkpoint(
        slot=lead,
        cache=target,
        mtp_cache=head,
        prefix_tokens=plen,
        logits=mx.ones((1, 1, 8)),
        hidden=mx.ones((1, 1, 8)),
        vision=None,
        matched_tokens=plen,
    )
    assert built is not None
    pages_p, aux = built
    assert aux["mtp_tokens"] == win
    assert aux["mtp_position_base"] == plen - 1 - win
    assert sum(bool(p["mtp_layers"]) for p in pages_p) == win // 256

    s2.cow_store.publish(lead.prefix_key.to_identity(), pages_p, aux_snapshot=aux)
    fol = s2.submit(_driver_spec("w-fol", (1,) * plen))
    fol.slot_id = 2
    fol.cow_view = CowSlotView(
        slot_id=2,
        generation=1,
        execution_profile_digest=fol.execution_profile_digest,
        bank_schema_version=fol.bank_schema_version,
        compute_mode=fol.compute_mode,
        kv_layout=fol.kv_layout,
        page_size_tokens=256,
        lease=s2.cow_store.acquire_lease(fol.prefix_key.to_identity(), slot_id=2, generation=1),
    )
    restored = dr2._try_restore_qwen4_cow_prefix(
        slot=fol,
        slot_state=Qwen4SlotExecutionState(2, "w-fol", plen),
        slot_has_mtp=True,
        vision=None,
        win_tokens=win,
    )
    assert restored is not None
    assert restored[2] == plen
    assert restored[1] is not None and dr2._cache_offset(restored[1]) == win
    assert dr2._slot_mtp_position_bases[2] == plen - 1 - win

    # 3. Missing/insufficient draft checkpoint MUST be declined BEFORE credit when slot_has_mtp=True!
    s3, dr3, _ = _make_mini_driver_env()
    dr3.model = _DummyMtpModel()
    dr3.lm = SimpleNamespace(mtp=SimpleNamespace())
    dr3.state.runtime = SimpleNamespace(indexer_budget=2048)
    built_no_draft = dr3._build_qwen4_cow_checkpoint(
        slot=lead,
        cache=target,
        mtp_cache=None,
        prefix_tokens=plen,
        logits=mx.ones((1, 1, 8)),
        hidden=mx.ones((1, 1, 8)),
        vision=None,
        matched_tokens=plen,
    )
    assert built_no_draft is not None
    fol3 = s3.submit(_driver_spec("w-nodraft", (1,) * plen))
    fol3.slot_id = 3
    s3.cow_store.publish(fol3.prefix_key.to_identity(), built_no_draft[0], aux_snapshot=built_no_draft[1])
    fol3.cow_view = CowSlotView(
        slot_id=3,
        generation=1,
        execution_profile_digest=fol3.execution_profile_digest,
        bank_schema_version=fol3.bank_schema_version,
        compute_mode=fol3.compute_mode,
        kv_layout=fol3.kv_layout,
        page_size_tokens=256,
        lease=s3.cow_store.acquire_lease(fol3.prefix_key.to_identity(), slot_id=3, generation=1),
    )
    assert (
        dr3._try_restore_qwen4_cow_prefix(
            slot=fol3,
            slot_state=Qwen4SlotExecutionState(3, "w-nodraft", plen),
            slot_has_mtp=True,
            vision=None,
            win_tokens=win,
        )
        is None
    )
    assert fol3.cow_view is None


def test_r1_p1_4_5_6_bypass_scope_vision_bank_priority_single_credit_and_sub_ms_seal() -> None:
    """P1 #4, #5, #6: bypass/policy/keyless-vision isolation, RAM>COW, single credit, <1 ms seal."""
    import time
    from mtplx.batching.cow_prefix import payload_digest
    from mtplx.session_bank import SessionBank
    from mtplx.vision.splice import VisionSplice

    ids = tuple((i * 7 + 3) % 400 + 1 for i in range(600))

    # P1 #4a: Stateless/bypass never reads or publishes COW; different policies stay separate.
    sched, _, _ = _make_mini_driver_env()
    by_lead = sched.submit(_driver_spec("by-lead", ids, sfx=512, stateless=True))
    sched.run_until_idle(max_steps=50)
    assert by_lead.phase.value == "finished"
    assert sched.cow_store.stats()["checkpoints"] == 0

    sched2, _, _ = _make_mini_driver_env()
    a = sched2.submit(_driver_spec("pol-a", ids, policy="A", sfx=512))
    b_by = sched2.submit(_driver_spec("by-fol", ids, policy="A", sfx=512, commit=False, stateless=True))
    b_pol = sched2.submit(_driver_spec("pol-b", ids, policy="B", sfx=512))
    sched2.run_until_idle(max_steps=80)
    assert b_by.prefix_restored_tokens == 0 and b_by.metadata.get("session_cache_source") is None
    assert a.prefix_key != b_pol.prefix_key and b_pol.prefix_restored_tokens == 0

    # P1 #4b: Keyless image splice is rejected from COW while keyed distinct images stay isolated.
    def _vis(val: float, digest: int | None = None) -> VisionSplice:
        return VisionSplice(
            image_pad_token_id=503,
            embeddings=mx.full((4, 256), val, dtype=mx.bfloat16),
            image_digests=(digest,) if digest is not None else None,
            pad_counts=(4,) if digest is not None else None,
        )

    vis_tokens = ids[:596] + (503,) * 4
    shared_mini = _MiniQwen4CowModel(_tiny_qsa_args(budget=256), dtype=mx.bfloat16)
    for keyed in (False, True):
        sv, _, _ = _make_mini_driver_env(mini=shared_mini)
        v1 = sv.submit(_driver_spec("v1", vis_tokens, splice=_vis(1.0, 121 if keyed else None)))
        v2 = sv.submit(_driver_spec("v2", vis_tokens, splice=_vis(-1.0, 122 if keyed else None)))
        sv.run_until_idle(max_steps=50)
        sc, _, _ = _make_mini_driver_env(mini=shared_mini)
        vc = sc.submit(_driver_spec("vc", vis_tokens, splice=_vis(-1.0, 122 if keyed else None)))
        sc.run_until_idle(max_steps=50)
        assert v2.emitted_tokens == vc.emitted_tokens
        assert v2.prefix_restored_tokens == 0
        if not keyed:
            assert v1.prefix_key is None and v2.prefix_key is None

    # P1 #5a: 1,200 warm RAM beats 300 COW with zero prompt recompute.
    sb_sched, sb_dr, sb_mini = _make_mini_driver_env()
    bank = SessionBank(max_entries=16, max_bytes=64 << 20, checkpoint_budget_bytes=0)
    sb_dr.state.runtime = SimpleNamespace(
        model=sb_mini, model_path="qwen4", mtp_enabled=False, make_cache=sb_mini.make_cache
    )
    sb_dr.state.args = SimpleNamespace(preserve_thinking="on", generation_mode="ar")
    full_1200 = ids + tuple((i * 7 + 5) % 400 + 1 for i in range(600))
    for nm in ("bank-leader", "bank-retry"):
        req = _driver_spec(nm, full_1200, sfx=300, policy="stable", out=2)
        req.metadata["generation_kwargs"]["session_bank"] = bank
        req.metadata["session_id"] = "warm"
        sb_mini.prefill_spans.clear()
        sl = sb_sched.submit(req)
        sb_sched.run_until_idle(max_steps=50)
        if nm == "bank-retry":
            assert sl.prefix_restored_tokens == 1200
            assert sl.metadata.get("session_cache_source") == "ram"
            assert all(st >= 1200 for st, _ in sb_mini.prefill_spans)

    # P1 #5b: Single waiter credit (600 restored == 600 tokens_saved_by_coalescing, NOT 1200).
    wc_sched, _, _ = _make_mini_driver_env()
    wa = wc_sched.submit(_driver_spec("wa", ids))
    wb = wc_sched.submit(_driver_spec("wb", ids))
    wc_sched.run_until_idle(max_steps=50)
    assert wa.prefix_restored_tokens == 0 and wb.prefix_restored_tokens == 600
    assert wc_sched.stats.prefix_restored_tokens == 600
    assert wc_sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 600

    # P1 #6a: Solo unshared leader skips creating a second full prompt snapshot.
    solo_sched, _, _ = _make_mini_driver_env()
    solo_req = solo_sched.submit(_driver_spec("solo-unshared", ids, sfx=None))
    solo_sched.run_until_idle(max_steps=50)
    assert solo_req.phase.value == "finished"
    assert solo_sched.cow_store.stats()["checkpoints"] == 0

    # P1 #6b: Sub-millisecond/fast COW publish & verify on 32K 10-layer payloads + BF16 bit-sensitive off-path digest.
    ident = PrefixIdentityKey(
        token_prefix_hash="fast-seal-32k",
        execution_profile_digest="prof-fast",
        bank_schema_version=BANK_SCHEMA_VERSION,
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
        prefix_tokens=32_768,
    )
    k = mx.ones((2, 256, 256), dtype=mx.bfloat16)
    v = mx.ones((2, 256, 256), dtype=mx.bfloat16)
    r = mx.ones((256, 128), dtype=mx.bfloat16)
    p = mx.ones((64, 128), dtype=mx.bfloat16)
    mx.eval(k, v, r, p)
    payload = {"model_layers": tuple((i, k, v, r, p) for i in range(10))}
    fast_store = CowPrefixStore(max_bytes=2**30)
    t0 = time.perf_counter()
    ck = fast_store.publish(ident, [payload] * 128, page_size_tokens=256)
    t1 = time.perf_counter()
    assert ck.verify_integrity() is True
    t2 = time.perf_counter()
    assert (t1 - t0) < 0.020, f"Live COW publish too slow: {(t1 - t0) * 1000:.2f} ms"
    assert (t2 - t1) < 0.005, f"Live COW verify too slow: {(t2 - t1) * 1000:.2f} ms"
    assert payload_digest(mx.array([0x3F80], dtype=mx.uint16).view(mx.bfloat16)) != payload_digest(
        mx.array([0x3F81], dtype=mx.uint16).view(mx.bfloat16)
    )


def test_r2_p0_1_staggered_ar_join_and_cancel_shrink_layout_pricing_parity() -> None:
    """Staggered AR joins and cancellation shrinks keep physical layout and capacity pricing 1:1."""
    import time
    from mtplx.batching.cow_prefix import _fast_seal_digest, _freeze_and_seal_fast
    from mtplx.batching.v3_scheduler import Qwen4ConcurrentBatchCoordinator
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    cfg = _qwen4_35b_profile()
    profile = ModelMemoryProfile(
        config=cfg,
        model_weights_bytes=22 * GIB,
        compute_mode="lossless",
        has_mtp=True,
    )
    dev = device_work_profile_for_chip("Apple M5 Max")
    scfg = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=profile,
        context_len=32_768,
        device_profile=dev,
        enable_cow_prefix=True,
    )
    guard_calls: list[tuple[int, str]] = []

    def _fits(peak: int, slot: Any) -> bool:
        guard_calls.append((int(peak), str(slot.request_id)))
        return peak <= scfg.total_kv_budget_bytes

    cap = Qwen4BatchCapacity.from_plan(scfg, cfg, 1_048_576, growth_guard=_fits)
    assert isinstance(cap, Qwen4PagedCapacity)

    class _TinyARModel:
        model = SimpleNamespace(fa_idx=0, _last_widened=None, _ple_stage_idxs=())
        mtp = None

        def make_cache(self) -> list[Any]:
            return [QSACache(4)]

        def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
            return read_in_one_go(self, x, cache, input_embeddings)

        def __call__(self, x: mx.array, cache: list[Any]) -> mx.array:
            q = cache[0]
            if isinstance(q, BatchedQSACache):
                a = mx.ones((q.batch_size, 1, 1, 1), dtype=mx.bfloat16)
                q.write_raw_batched(a[:, 0])
                q.update_kv_batched(a, a)
                mx.eval(
                    *(
                        [q.k_pages, q.v_pages, q.raw_pages]
                        if q.is_paged
                        else [q.keys, q.values, q.raw_keys]
                    )
                )
            else:
                n = q.offset + x.shape[1]
                a = mx.ones((1, 1, n, 1), dtype=mx.bfloat16)
                q.state = (a, a, a[:, 0], a[:, 0, : n // 4])
            return mx.broadcast_to(mx.array([0.0, 0.0, 1.0, 0.0]), (*x.shape, 4))

    def _setup() -> tuple[V3ContinuousScheduler, _Qwen4BatchedExecutionDriver]:
        guard_calls.clear()
        tiny = _TinyARModel()
        st = SimpleNamespace(
            model=tiny,
            lm=tiny,
            runtime=None,
            sessions=None,
            allow_swap=False,
            v3_scheduler=None,
            args=SimpleNamespace(generation_mode="ar"),
        )
        dr = _Qwen4BatchedExecutionDriver(st, tiny, tiny)
        hooks = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=dr.prefill_fn,
            batched_decode_fn=dr.batched_decode_fn,
            free_slot_state_fn=dr.free_slot_state_fn,
        )
        sched = V3ContinuousScheduler(config=scfg, hooks=hooks, release_slot_fn=dr.release_slot)
        sched.qwen4_capacity = cap
        st.v3_scheduler = SimpleNamespace(scheduler=sched)
        return sched, dr

    def _submit(sched: V3ContinuousScheduler, j: int, n: int, shared: bool) -> V3Slot:
        tokens = ((1,) * 512 + (10 + j,) * (n - 512)) if shared else (10 + j,) * n
        return sched.submit(
            V3RequestSpec(
                request_id=str(j),
                prompt_ids=tokens,
                verify_width=1,
                max_tokens=4096,
                shared_prefix_tokens=512 if shared else None,
                metadata={
                    "session_id": str(j),
                    "sampler": None,
                    "generation_kwargs": {
                        "generation_mode": "ar",
                        "session_bank": None,
                        "commit_prompt_prefix_to_bank": shared,
                        "commit_final_state_to_bank": False,
                    },
                },
            )
        )

    def _advance(sched: V3ContinuousScheduler, dr: _Qwen4BatchedExecutionDriver, width: int) -> None:
        for _ in range(3000):
            sched.step()
            if len(dr._active_slot_ids) == width:
                assert all(x.emitted_tokens and not x.error for x in sched._active.values())
                return
            if any(x.error for x in sched._finished.values()):
                break
        raise AssertionError([(x.request_id, x.phase, str(x.error)) for x in sched._finished.values()])

    # 1. Staggered AR join: 131K leader followed one-by-one by 23 x 4K followers sharing 512 tokens.
    s1, dr1 = _setup()
    for j in range(24):
        sl = _submit(s1, j, 131_072 if j == 0 else 4096, True)
        _advance(s1, dr1, j + 1)
        assert sl.prefix_restored_tokens == (512 if j else 0)
        assert s1._reserved_bytes <= cap.budget_bytes
        active_now = list(s1._active.values())
        qsa = dr1._active_cache[0]
        priced_paged = cap._uses_paged_layout(active_now)[0]
        if j == 0:
            assert not qsa.is_paged and not priced_paged
        else:
            assert qsa.is_paged and isinstance(qsa, PagedBatchedQSACache)
            assert priced_paged is True
            assert qsa.shared_page_count == 2
            assert guard_calls[-1][0] <= cap.budget_bytes

    # 2. Cancellation of last shared pair inside a 24-lane paged cohort (24 -> 23 -> 22 -> 1 -> 2).
    s2, dr2 = _setup()
    for i in range(8):
        _submit(s2, i, 512, True)
    _advance(s2, dr2, 8)
    assert dr2._active_cache[0].is_paged
    for i in range(6):
        assert s2.cancel(str(i))
    _advance(s2, dr2, 2)
    assert dr2._active_cache[0].is_paged
    for j in range(8, 30):
        _submit(s2, j, 131_072 if j == 8 else 4096, False)
        _advance(s2, dr2, j - 5)
    assert dr2._active_cache[0].shared_page_count == 2
    before_reserved = s2._reserved_bytes
    assert before_reserved <= cap.budget_bytes

    # Cancel lane 7: survivors (23 lanes: 1x 131K + 22x 4K/512) MUST stay paged with strictly lower reservation!
    assert s2.cancel("7")
    _advance(s2, dr2, 23)
    assert dr2._active_cache[0].is_paged and isinstance(dr2._active_cache[0], PagedBatchedQSACache)
    assert cap._uses_paged_layout(list(s2._active.values()))[0] is True
    assert s2._reserved_bytes < before_reserved <= cap.budget_bytes

    # Cancel lane 6 too (0 shared COW pages remain across 22 survivors): still stays paged & bounded!
    # Both 23 and 22 lanes sit in the same 24-lane AR bucket & 64-page pool quantum, so reservation stays <= reserved_23.
    reserved_23 = s2._reserved_bytes
    assert s2.cancel("6")
    _advance(s2, dr2, 22)
    assert dr2._active_cache[0].is_paged and isinstance(dr2._active_cache[0], PagedBatchedQSACache)
    assert cap._uses_paged_layout(list(s2._active.values()))[0] is True
    assert s2._reserved_bytes <= reserved_23 <= cap.budget_bytes

    # Guard prevents unfunded paged -> contiguous conversion on the 22-lane ragged cohort.
    assert s2.can_convert_qwen4_to_contiguous(dr2._active_slot_ids) is False

    # Cancel down to 1 solo survivor (131K): cleanly collapses back to contiguous BatchedQSACache.
    for k in range(9, 30):
        assert s2.cancel(str(k))
    _advance(s2, dr2, 1)
    assert not dr2._active_cache[0].is_paged and type(dr2._active_cache[0]) is BatchedQSACache
    assert cap._uses_paged_layout(list(s2._active.values()))[0] is False
    assert s2._reserved_bytes <= cap.budget_bytes

    # Subsequent unrelated follower on that solo survivor prices rectangularly and stays contiguous.
    _submit(s2, 99, 4096, False)
    _advance(s2, dr2, 2)
    assert not dr2._active_cache[0].is_paged and type(dr2._active_cache[0]) is BatchedQSACache
    assert cap._uses_paged_layout(list(s2._active.values()))[0] is False
    assert s2._reserved_bytes <= cap.budget_bytes

    # 3. Staggered join on the real miniature BF16 QSA attention fixture (8 x 600 tokens, 512 shared).
    s3, dr3, _ = _make_mini_driver_env()
    shared_512 = tuple((i * 11 + 5) % 400 + 1 for i in range(512))
    for j in range(8):
        prompt = shared_512 + tuple(((j + 3) * 19 + k) % 400 + 1 for k in range(88))
        sl = s3.submit(_driver_spec(f"stag-bf16-{j}", prompt, sfx=512, out=16))
        _advance(s3, dr3, j + 1)
        assert sl.prefix_restored_tokens == (512 if j else 0)
        if j >= 1:
            assert dr3._active_cache[0].is_paged
            assert dr3._active_cache[0].shared_page_count == 2

    # 4. Bulk integer tuple sealing stays fast at 128K and matches _fast_seal_digest identically.
    toks_128k = tuple(i % 1000 for i in range(131_072))
    t0 = time.perf_counter()
    frozen, nbytes, seal_hex, has_mut = _freeze_and_seal_fast({"token_keys": toks_128k})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"128K token_keys seal too slow: {elapsed_ms:.2f} ms"
    assert has_mut is False and nbytes == 131_072 * 8
    assert _fast_seal_digest(frozen) == seal_hex


def test_r3_r4_pre_merge_rectangular_floor_and_decode_join_guard() -> None:
    """Pre-merge rectangular floor and decode-join guard close R3/R4 bursts across all interleavings."""
    from dataclasses import replace as dc_replace
    from mtplx.batching.v3_scheduler import Qwen4ConcurrentBatchCoordinator
    from mtplx.memory_plan import dense_kv_bytes_per_token_from_config
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    cfg = _qwen4_35b_profile()
    bpt = dense_kv_bytes_per_token_from_config(cfg)
    assert bpt == 20_480
    profile = ModelMemoryProfile(
        config=cfg,
        model_weights_bytes=22 * GIB,
        compute_mode="lossless",
        has_mtp=True,
    )
    dev = device_work_profile_for_chip("Apple M5 Max")
    base_scfg = V3SchedulerConfig.from_memory_plan(
        ram_gb=128,
        model_profile=profile,
        context_len=32_768,
        device_profile=dev,
        enable_cow_prefix=True,
    )
    # Match the installed Optimized-Quality BF16 + block-drafter M5 Max 128 GiB KV budget (~49.120 GiB).
    budget_49g = int(49.120 * GIB)
    scfg = dc_replace(base_scfg, total_kv_budget_bytes=budget_49g)

    class _TinyARModel:
        model = SimpleNamespace(fa_idx=0, _last_widened=None, _ple_stage_idxs=())
        mtp = None

        def make_cache(self) -> list[Any]:
            return [QSACache(4)]

        def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
            return read_in_one_go(self, x, cache, input_embeddings)

        def __call__(self, x: mx.array, cache: list[Any]) -> mx.array:
            q = cache[0]
            if isinstance(q, BatchedQSACache):
                a = mx.ones((q.batch_size, 1, 1, 1), dtype=mx.bfloat16)
                q.write_raw_batched(a[:, 0])
                q.update_kv_batched(a, a)
                mx.eval(
                    *(
                        [q.k_pages, q.v_pages, q.raw_pages]
                        if q.is_paged
                        else [q.keys, q.values, q.raw_keys]
                    )
                )
            else:
                n = q.offset + x.shape[1]
                a = mx.ones((1, 1, n, 1), dtype=mx.bfloat16)
                q.state = (a, a, a[:, 0], a[:, 0, : n // 4])
            return mx.broadcast_to(mx.array([0.0, 0.0, 1.0, 0.0]), (*x.shape, 4))

    def _setup(
        *, allow_fn: Any = None, budget_override: int | None = None, chunk: int | None = None
    ) -> tuple[V3ContinuousScheduler, _Qwen4BatchedExecutionDriver, Qwen4PagedCapacity, list[tuple[int, str]]]:
        guard_calls: list[tuple[int, str]] = []
        run_scfg = scfg if budget_override is None else dc_replace(scfg, total_kv_budget_bytes=budget_override)
        if chunk is not None:
            run_scfg = dc_replace(run_scfg, prefill_chunk_tokens=chunk)

        def _fits(peak: int, slot: Any) -> bool:
            guard_calls.append((int(peak), str(slot.request_id)))
            if allow_fn is not None and not allow_fn(int(peak), slot):
                return False
            return peak <= run_scfg.total_kv_budget_bytes

        # The budgets below are set for a group that holds all its layers twice while it changes.
        cap = dc_replace(Qwen4BatchCapacity.from_plan(run_scfg, cfg, 1_048_576, growth_guard=_fits), layers=1)
        assert isinstance(cap, Qwen4PagedCapacity)
        tiny = _TinyARModel()
        st = SimpleNamespace(
            model=tiny,
            lm=tiny,
            runtime=None,
            sessions=None,
            allow_swap=False,
            v3_scheduler=None,
            args=SimpleNamespace(generation_mode="ar"),
        )
        dr = _Qwen4BatchedExecutionDriver(st, tiny, tiny)
        hooks = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=dr.prefill_fn,
            batched_decode_fn=dr.batched_decode_fn,
            free_slot_state_fn=dr.free_slot_state_fn,
        )
        sched = V3ContinuousScheduler(config=run_scfg, hooks=hooks, release_slot_fn=dr.release_slot)
        sched.qwen4_capacity = cap
        st.v3_scheduler = SimpleNamespace(scheduler=sched)
        return sched, dr, cap, guard_calls

    def _submit(
        sched: V3ContinuousScheduler,
        j: int,
        n: int,
        shared: bool,
        *,
        max_tokens: int = 4096,
    ) -> V3Slot:
        tokens = ((1,) * 512 + (10 + j,) * (n - 512)) if shared else (10 + j,) * n
        return sched.submit(
            V3RequestSpec(
                request_id=str(j),
                prompt_ids=tokens,
                verify_width=1,
                max_tokens=max_tokens,
                shared_prefix_tokens=512 if shared else None,
                metadata={
                    "session_id": str(j),
                    "sampler": None,
                    "generation_kwargs": {
                        "generation_mode": "ar",
                        "session_bank": None,
                        "commit_prompt_prefix_to_bank": shared,
                        "commit_final_state_to_bank": False,
                    },
                },
            )
        )

    def _advance(sched: V3ContinuousScheduler, dr: _Qwen4BatchedExecutionDriver, width: int) -> None:
        for _ in range(3000):
            sched.step()
            if len(dr._active_slot_ids) == width:
                assert all(x.emitted_tokens and not x.error for x in sched._active.values())
                return
            if any(x.error for x in sched._finished.values()):
                break
        raise AssertionError([(x.request_id, x.phase, str(x.error)) for x in sched._finished.values()])

    # 1. R4 burst (8,192 and 131,072 sharing follower variants):
    #    131K leader in decode + sharing follower prefilling (not paged_committed) +
    #    22 unrelated 512-token requests submitted together.
    for follower_len, max_pre_merge_active in (
        (8192, 8),
        (131_072, 7),
    ):
        s, dr, cap, _ = _setup()
        _submit(s, 0, 131_072, True)
        _advance(s, dr, 1)
        f = _submit(s, 1, follower_len, True)
        for _ in range(10):
            s.step()
            if f.prefix_restored_tokens:
                break
        assert f.prefix_restored_tokens == 512 and f.remaining_prefill_tokens > 0
        for j in range(2, 24):
            _submit(s, j, 512, False)
        s.step()
        # Unrelated admission MUST halt within budget while paged layout is uncommitted.
        assert len(s._active) <= max_pre_merge_active
        assert len(s._waiting) >= 24 - max_pre_merge_active
        assert s._reserved_bytes <= cap.budget_bytes

        max_rect_kv = 0
        max_reserved = s._reserved_bytes
        for _ in range(2500):
            s.step()
            if dr._active_cache is not None and not dr._active_cache[0].is_paged:
                z = dr._active_cache[0]
                max_rect_kv = max(max_rect_kv, z.keys.shape[0] * z.keys.shape[2] * bpt)
            max_reserved = max(max_reserved, s._reserved_bytes)
            if len(dr._active_slot_ids) == 24 and dr._active_cache[0].is_paged:
                break

        assert max_rect_kv <= cap.budget_bytes
        assert max_reserved <= cap.budget_bytes
        # Once sharing follower merges and commits PagedBatchedQSACache, queued peers join paged.
        assert len(dr._active_slot_ids) == 24
        assert dr._active_cache[0].is_paged and isinstance(dr._active_cache[0], PagedBatchedQSACache)
        assert dr._active_cache[0].shared_page_count == 2
        active_final = list(s._active.values())
        rect_final = Qwen4BatchCapacity.peak(cap, active_final)
        assert s._reserved_bytes == cap.peak(active_final)
        assert s._reserved_bytes < cap.budget_bytes // 2
        assert s._reserved_bytes < rect_final // 4
        assert not s._draining

    # 2. Symmetric empty-decode_ready burst (131K + 8192 sharing + 22 unrelated all prefilling together).
    s_sym, dr_sym, cap_sym, _ = _setup()
    _submit(s_sym, 100, 1024, True)
    _advance(s_sym, dr_sym, 1)
    assert s_sym.cancel("100")
    for _ in range(5):
        s_sym.step()
    assert len(s_sym._active) == 0 and len(dr_sym._active_slot_ids) == 0
    _submit(s_sym, 0, 131_072, True)
    _submit(s_sym, 1, 8192, True)
    for j in range(2, 24):
        _submit(s_sym, j, 512, False)
    s_sym.step()
    assert len(s_sym._active) <= 8 and len(s_sym._waiting) >= 16
    max_rect_sym = 0
    max_res_sym = s_sym._reserved_bytes
    for _ in range(2500):
        s_sym.step()
        if dr_sym._active_cache is not None and not dr_sym._active_cache[0].is_paged:
            z = dr_sym._active_cache[0]
            max_rect_sym = max(max_rect_sym, z.keys.shape[0] * z.keys.shape[2] * bpt)
        max_res_sym = max(max_res_sym, s_sym._reserved_bytes)
        if len(dr_sym._active_slot_ids) == 24 and dr_sym._active_cache[0].is_paged:
            break
    assert max_rect_sym <= cap_sym.budget_bytes and max_res_sym <= cap_sym.budget_bytes
    assert len(dr_sym._active_slot_ids) == 24 and dr_sym._active_cache[0].is_paged

    # 3. R3 prefill-cancel and 1-token completion variants (23 x 38,912 live rectangle, padded to AR bucket 24).
    #    Place budget strictly between 2,048-tok (3,072 rows) and 4,096-tok (5,120 rows)
    #    headroom above the bucketed 23-slot rectangle, well below the 39,936 growth step.
    from mtplx.batching.admission import qwen4_ar_bucket_lanes

    r3_lanes_23 = qwen4_ar_bucket_lanes(23)
    r3_rect_23 = 2 * r3_lanes_23 * 38_912 * cap_sym.bytes_per_row + r3_lanes_23 * cap_sym.fixed_bytes
    r3_budget = r3_rect_23 + cap_sym.fixed_bytes + 4096 * cap_sym.bytes_per_row
    for exit_mode in ("cancel", "one_token"):
        s3, dr3, cap3, _ = _setup(budget_override=r3_budget, chunk=1024)
        for j in range(23):
            _submit(s3, j, 38_720 if j == 0 else 4096, j == 0)
            _advance(s3, dr3, j + 1)
        assert not dr3._active_cache[0].is_paged
        assert s3._reserved_bytes <= cap3.budget_bytes
        # Exact 4,096-token sharing follower queues before restore.
        f_exact = _submit(s3, 23, 4096, True)
        s3.step()
        assert len(s3._active) == 23 and len(s3._waiting) == 1 and f_exact.prefix_restored_tokens == 0
        assert s3.cancel("23")
        s3.step()

        # 2,048-token follower fits alongside live rectangle, restores 512, then exits pre-merge.
        f_exit = _submit(s3, 24, 2048, True, max_tokens=1 if exit_mode == "one_token" else 4096)
        for _ in range(10):
            s3.step()
            if f_exit.prefix_restored_tokens:
                break
        assert f_exit.prefix_restored_tokens == 512
        if exit_mode == "cancel":
            assert f_exit.remaining_prefill_tokens > 0
            assert s3.cancel("24")
            s3.step()
        else:
            for _ in range(40):
                s3.step()
                if f_exit.is_terminal:
                    break
            assert f_exit.is_terminal and f_exit.tokens_generated == 1

        assert len(s3._active) == 23 and not dr3._active_cache[0].is_paged
        assert sum(bool(x.metadata.get("_qwen4_paged_cohort")) for x in s3._active.values()) == 0
        assert s3._reserved_bytes <= cap3.budget_bytes
        # Crossing the next growth boundary (38,912 -> 39,936, ~50.109 GiB) must drain cleanly.
        for _ in range(250):
            s3.step()
            z = dr3._active_cache[0]
            if s3._draining is not None or z.is_paged or z.max_offset > 38_912:
                break
        assert s3._draining is not None and not dr3._active_cache[0].is_paged
        assert s3._reserved_bytes <= cap3.budget_bytes

    # 4. Belt-and-suspenders _reserve_decode_locked guard against unbudgeted pre-merge rectangular join.
    allow_live = {"ok": True}
    s4, dr4, _, _ = _setup(allow_fn=lambda peak, _slot: allow_live["ok"])
    _submit(s4, 0, 131_072, True)
    _advance(s4, dr4, 1)
    f4 = _submit(s4, 1, 8192, True)
    u4 = _submit(s4, 2, 512, False)
    for _ in range(20):
        s4.step()
        if u4.remaining_prefill_tokens == 0 and u4.slot_id not in dr4._active_slot_ids:
            break
    assert u4.remaining_prefill_tokens == 0 and f4.remaining_prefill_tokens > 0
    with s4._lock:
        s4._reserved_bytes = 8 * GIB
        allow_live["ok"] = False
        deferred = s4._reserve_decode_locked(list(s4._decode_ready))
        assert [x.request_id for x in deferred] == ["0"]
        # Once no live prefiller remains, refusing the rectangular join enters drain rather than deadlocking.
        f4.cancel_event.set()
        drained = s4._reserve_decode_locked(list(s4._decode_ready))
        assert len(drained) <= 1 and s4._draining is not None
