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
    assert not gdn_rows_fused.batch_bounds_supported(25, 4, 48, 16, 128, threads=512)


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
        active_decode_prefill_chunk_tokens=300,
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
        cap.bytes_per_row, cap.fixed_bytes, cap.budget_bytes, cap.context_rows, _guard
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
    # 128 shared pages charged ONCE + 24 * 4 private pages = 224 live pages -> 2x replacement = 448 pages!
    # Plus 24 * fixed_bytes (GDN/PLE recurrent state charged PER LANE!).
    expected_paged_peak = 2 * (128 + 24 * 4) * 256 * cap.bytes_per_row + 24 * cap.fixed_bytes
    assert paged_peak == expected_paged_peak
    assert paged_peak < rect_peak / 4, f"Expected >4x COW peak savings, got paged={paged_peak} rect={rect_peak}"
    assert paged_peak <= cap.budget_bytes, (
        f"24 Ivan 32K streams ({paged_peak / GIB:.2f} GiB) must fit inside 128 GB KV budget ({cap.budget_bytes / GIB:.2f} GiB)"
    )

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
    assert MAX_CONCURRENT_LANES == 24
    assert qsa_rows_attend.MAX_BATCH == 24
    assert gdn_rows_fused.MAX_BATCH == 24
    assert ple_fast_decode.DEFAULT_MAX_BATCH_FAST_ROWS == 6144
    assert ple_fast_decode.ple_fast_decode_batched_eligible(24, 16, 16) is True
    assert ple_fast_decode.ple_fast_decode_batched_eligible(25, 16, 16) is False
    assert cohort_size_bucket(16) == 16
    assert cohort_size_bucket(17) == 24
    assert cohort_size_bucket(24) == 24

    bank = v3_gqa_paged_attend.PagedKvBank(num_pages=4, kv_heads=2, page_size=16, head_dim=64)
    assert bank.max_slots == 24

    # Native C++ headers widened to kMaxBatch = 24 & kMaxCopyTokens = 96 (zero ids[64] overflow traps!).
    step_h = (REPO_ROOT / "native/engine/batch_mtp_step.h").read_text(encoding="utf-8")
    mtp_h = (REPO_ROOT / "native/engine/batch_mtp.h").read_text(encoding="utf-8")
    copy_h = (REPO_ROOT / "native/engine/batch_mtp_copy.h").read_text(encoding="utf-8")
    assert "kMaxBatch = 24" in step_h
    assert "kMaxCopyTokens = kMaxBatch * 4" in step_h
    assert "ids[kMaxCopyTokens]" in step_h and "ids[64]" not in step_h
    assert "std::array<int32_t, kMaxCopyTokens> ids" in copy_h and "64> ids" not in copy_h
    for name, text in (("batch_mtp_step.h", step_h), ("batch_mtp.h", mtp_h), ("batch_mtp_copy.h", copy_h)):
        assert not re.search(r"\b(?:n|shape\(0\))\s*>\s*16\b", text), f"Stale >16 cap in {name}"

    # Planner scales cleanly to 24 on 128 GB M5 Max while keeping 16 GB / 24 GB Macs tightly bounded.
    prof_35b = ModelMemoryProfile(model_weights_bytes=22 * GIB, config=_qwen4_35b_profile())
    assert recommended_max_lanes(128, prof_35b, 32_768) == 24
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
