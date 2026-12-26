"""Run the exact vector attention reduction to the logical end of a dense KV bank,
and integrate MTPLX v3 clean-room pure-Metal paged GQA attention (Class C)."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from threading import Lock

import mlx.core as mx

from mtplx import nax_detect
from mtplx.engine.contracts import KvLayout, parse_kv_layout
from mtplx.float32_operand import float32_operand

from . import launch_cuts, qsa_draft_rows, v3_gqa_paged_attend
from .expert_block import products
from .first_use import Mismatch, ProofCache, gpu_minima
from .hc_prefill import M1_MAX_THREADS, device_threadgroup_cap

CUT = "dense_causal_attention"
V3_PAGED_CUT = v3_gqa_paged_attend.CUT
# The long-turn comparison starts here. At shorter contexts the ordinary
# compiled attention uses its existing reduction and needs no calibration.
MIN_ROWS = 32769
# From a 64K view on, only the request's own verify width (its drafts plus the
# bonus row) takes this read or a native recording (``graphbank``). Any other
# width there (a truncated last round, a copy window) comes once or twice an
# answer, and its first priced proof and bit check cost 0.18-0.27 s each on the
# M5 inside a 256-token 64K answer. The library reduction on the compiled path
# serves it as the parent did.
LONG_ROWS = 65536
_current = ContextVar("mtplx_dense_causal_read", default=None)

_V3_LOCK = Lock()
_V3_COUNTS: Counter[str] = Counter()


def _count_v3(name: str, n: int = 1) -> None:
    with _V3_LOCK:
        _V3_COUNTS[name] += n


def v3_route_counts() -> dict[str, int]:
    """Combined route counters for dense v3 paged attention integration and backend dispatches."""
    with _V3_LOCK:
        dense_counts = dict(_V3_COUNTS)
    return {
        "dense": dense_counts,
        "kernel": v3_gqa_paged_attend.route_counts(),
    }


def reset_v3_route_counts() -> None:
    """Reset dense v3 route counters and underlying paged GQA kernel counters."""
    with _V3_LOCK:
        _V3_COUNTS.clear()
    v3_gqa_paged_attend.reset_route_counts()


def secondary_long_width(bound: int, rows: int, primary: int | None) -> bool:
    """A verify width other than the request's own at a long view (``LONG_ROWS``)."""
    return bound >= LONG_ROWS and primary is not None and rows != primary


# The route a verify takes in that cell: the compiled bank's eager fallback reason, the
# dense admission record's reason, and the ledger's ``dense_older_fp16_long_eager``.
OLDER_FP16_LONG = "older_fp16_long"


def older_fp16_long(heads: int, kv_heads: int, dim: int, dtype, rows: int) -> bool:
    """The measured older-family FP16 cell: 16 query heads over 4 KV heads of 256 dims, FP16,
    no tensor units, a view of ``LONG_ROWS`` or more. Naming this cut in the switch measures it
    again on the native path."""
    return (rows >= LONG_ROWS and dtype == mx.float16 and (heads, kv_heads, dim) == (16, 4, 256)
            and not nax_detect.nax_available())


@contextmanager
def trace(plan):
    """Only the canonical mask built inside this verify may be elided."""
    token = _current.set((plan, None, None))
    try:
        yield
    finally:
        _current.reset(token)


def mark_causal(mask, offset, rows):
    scope = _current.get()
    if scope is not None:
        _current.set((scope[0], mask, offset + rows))


def _max_first_pass_simds() -> int:
    """Max simdgroups (ratio * rows) in the 2-pass score launch (704 threads on M1/M2, 1024 on M3+)."""
    return 32 if device_threadgroup_cap() >= 1024 else (M1_MAX_THREADS // 32)


@lru_cache(maxsize=None)
def _kernels(blocks, dim, reduce_tg=1024):
    first, second = qsa_draft_rows.vector_passes()
    header = qsa_draft_rows._header(blocks, first + "\n" + second, causal=True)
    source = f"""
        mtplx_sdpa_vector_2pass_1<T, {dim}, {dim}>(
            q, keys, values, partials, sums, maxs, end[0], keys_strides[1], keys_strides[2],
            values_strides[1], values_strides[2], scale[0], nullptr, nullptr, 0, 0, 0, nullptr,
            threads_per_threadgroup, thread_position_in_threadgroup, threadgroup_position_in_grid,
            threadgroups_per_grid, thread_index_in_simdgroup);
    """
    first = mx.fast.metal_kernel(
        name=f"mtplx_dense_causal_score_b{blocks}_d{dim}", input_names=["q", "keys", "values", "end", "scale"],
        output_names=["partials", "sums", "maxs"], header=header, source=source, ensure_row_contiguous=False,
    )
    if int(reduce_tg) == 1024:
        second_name = f"mtplx_dense_causal_reduce_b{blocks}_d{dim}"
        second_source = f"""
            threadgroup float scratch[1024];
            mtplx_sdpa_vector_2pass_2<T, {dim}>(partials, sums, maxs, out, blocks, threadgroup_position_in_grid,
                threadgroups_per_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, scratch);
        """
    else:
        # Virtual-32-simdgroup reduction on 16 physical simdgroups (512 threads):
        # preserves the exact per-block FP32 accumulation and simd_sum order of BN=32 (class A).
        second_name = f"mtplx_dense_causal_reduce_b{blocks}_d{dim}_tg512"
        second_source = f"""
            constexpr int D = {dim};
            constexpr int BN_VIRT = 32;
            constexpr int BN_PHYS = 16;
            constexpr int BD = 32;
            constexpr int elem_per_thread = D / BD;
            threadgroup float outputs[BN_VIRT * BD];
            const int head_idx = threadgroup_position_in_grid.x;
            const int q_seq_idx = threadgroup_position_in_grid.y;
            const size_t q_offset = (size_t)head_idx * (size_t)threadgroups_per_grid.y + (size_t)q_seq_idx;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;
            const device float* s_base = sums + q_offset * (size_t)blocks;
            const device float* m_base = maxs + q_offset * (size_t)blocks;
            const size_t p_head_base = q_offset * (size_t)blocks * (size_t)D;
            const size_t o_head_base = q_offset * (size_t)D;
            float max_score = Limits<float>::finite_min;
            for (int b = 0; b < blocks / BN_VIRT; ++b) {{
                max_score = metal::max(max_score, m_base[simd_lid + BN_VIRT * b]);
            }}
            max_score = simd_max(max_score);
            float sum_exp_score = 0.0f;
            for (int b = 0; b < blocks / BN_VIRT; ++b) {{
                float factor = fast::exp(m_base[simd_lid + BN_VIRT * b] - max_score);
                sum_exp_score += factor * s_base[simd_lid + BN_VIRT * b];
            }}
            sum_exp_score = simd_sum(sum_exp_score);
            thread float o[2][elem_per_thread];
            for (int p = 0; p < 2; ++p) {{
                for (int i = 0; i < elem_per_thread; ++i) o[p][i] = 0.0f;
                const int v_sg = int(simd_gid) + p * BN_PHYS;
                size_t p_idx = p_head_base + (size_t)v_sg * (size_t)D + (size_t)simd_lid * elem_per_thread;
                for (int b = 0; b < blocks / BN_VIRT; ++b) {{
                    float factor = fast::exp(m_base[v_sg + BN_VIRT * b] - max_score);
                    for (int i = 0; i < elem_per_thread; ++i) {{
                        o[p][i] += factor * static_cast<float>(partials[p_idx + i]);
                    }}
                    p_idx += (size_t)BN_VIRT * (size_t)D;
                }}
            }}
            for (int i = 0; i < elem_per_thread; ++i) {{
                outputs[simd_lid * BD + simd_gid] = o[0][i];
                outputs[simd_lid * BD + simd_gid + BN_PHYS] = o[1][i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int p = 0; p < 2; ++p) {{
                    const int v_sg = int(simd_gid) + p * BN_PHYS;
                    float red = simd_sum(outputs[v_sg * BD + simd_lid]);
                    o[p][i] = sum_exp_score == 0.0f ? red : (red / sum_exp_score);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            if (simd_lid == 0) {{
                for (int p = 0; p < 2; ++p) {{
                    const int v_sg = int(simd_gid) + p * BN_PHYS;
                    for (int i = 0; i < elem_per_thread; ++i) {{
                        out[o_head_base + (size_t)v_sg * elem_per_thread + i] = static_cast<T>(o[p][i]);
                    }}
                }}
            }}
        """
    second = mx.fast.metal_kernel(
        name=second_name, input_names=["partials", "sums", "maxs"],
        output_names=["out"], header=header, source=second_source,
    )
    return first, second


def _attention(q, keys, values, end, scale, blocks):
    _, heads, rows, dim = q.shape
    kv_heads = keys.shape[1]
    ratio = heads // kv_heads
    max_simds = _max_first_pass_simds()
    if ratio * rows > max_simds:
        if ratio > max_simds:
            raise ValueError(
                f"dense_causal_attention GQA ratio {ratio} exceeds {max_simds * 32}-thread device limit"
            )
        chunk = max_simds // ratio
        outs = []
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            delta = rows - r1
            end_chunk = end if delta == 0 else (end - delta)
            outs.append(_attention(q[:, :, r0:r1, :], keys, values, end_chunk, scale, blocks))
        return mx.concatenate(outs, axis=2)
    reduce_tg = 1024 if device_threadgroup_cap() >= 1024 else 512
    partials = heads * rows * blocks
    first, second = _kernels(blocks, dim, reduce_tg)
    parts = first(
        inputs=[mx.contiguous(q), keys, values, end.reshape(1), float32_operand(scale)],
        grid=(32 * kv_heads, ratio, rows * blocks), threadgroup=(32, ratio, rows), template=[("T", q.dtype)],
        output_shapes=[(partials * dim,), (partials,), (partials,)], output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    return second(inputs=parts, grid=(reduce_tg * heads, rows, 1), threadgroup=(reduce_tg, 1, 1),
                  template=[("T", q.dtype)], output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def read(q, keys, values, scale, mask):
    scope = _current.get()
    if scope is None or mask is None or scope[1] is not mask:
        return None
    plan, _, end = scope
    if len(plan) >= 7 and plan[6] == "v3_paged":
        heads, kv_heads, dim, rows, split_kv, dtype, _tag = plan[:7]
        layout = plan[7] if len(plan) > 7 else KvLayout.TOKEN_MAJOR
        backend = plan[8] if len(plan) > 8 else "auto"
        kv_layout = parse_kv_layout(layout)
        dim_major_v = kv_layout == KvLayout.DIM_MAJOR_V
        v_ok = (
            values.shape == (1, kv_heads, dim, keys.shape[2])
            if dim_major_v
            else values.shape == keys.shape
        )
        if (q.shape != (1, heads, rows, dim) or not v_ok
                or keys.shape[1] != kv_heads or keys.shape[-1] != dim or str(q.dtype) != dtype
                or keys.dtype != q.dtype or values.dtype != q.dtype or mask.shape[-1] > keys.shape[2]):
            _count_v3("declined.shape_mismatch")
            launch_cuts.declined(V3_PAGED_CUT, "layer differs from the proved v3 paged attention shape")
            return None
        return read_dense_v3(
            q, keys, values, scale, end,
            layout=kv_layout,
            split_kv=split_kv,
            backend=backend,
            named_override=launch_cuts.named(V3_PAGED_CUT),
        )
    heads, kv_heads, dim, rows, blocks, dtype = plan
    if (q.shape != (1, heads, rows, dim) or keys.shape != values.shape
            or keys.shape[1] != kv_heads or keys.shape[-1] != dim or str(q.dtype) != dtype
            or keys.dtype != q.dtype or values.dtype != q.dtype or mask.shape[-1] > keys.shape[2]
            or (heads // kv_heads) * rows > _max_first_pass_simds()):
        launch_cuts.declined(CUT, "layer differs from the proved causal attention shape")
        return None
    launch_cuts.engaged(CUT)
    return _attention(q, keys, values, end, scale, blocks)


def read_v3_paged(
    q,
    k_pages,
    v_pages,
    page_table,
    seq_lens,
    scale,
    *,
    layout: KvLayout | str = KvLayout.DIM_MAJOR_V,
    tree_mask=None,
    split_kv: int | None = None,
    backend: str = "auto",
    model_family: str | None = None,
    named_override: bool = False,
    verify_oracle: bool = False,
    kl_bound: float = v3_gqa_paged_attend.DEFAULT_KL_BOUND,
    max_abs_bound: float = v3_gqa_paged_attend.DEFAULT_MAX_ABS_BOUND,
    max_seq_len_hint: int | None = None,
):
    """Dispatch paged GQA attention through ``v3_gqa_paged_attend`` with fences, counters, and optional oracle."""
    if not v3_gqa_paged_attend.enabled() and not named_override:
        _count_v3("declined.disabled")
        launch_cuts.declined(V3_PAGED_CUT, "disabled by environment switch")
        return None
    if q.ndim != 4 or k_pages.ndim != 4 or v_pages.ndim != 4:
        _count_v3("declined.rank")
        launch_cuts.declined(V3_PAGED_CUT, "expected 4D query and paged KV tensors")
        return None

    _, heads, rows, dim = (int(x) for x in q.shape)
    kv_heads = int(k_pages.shape[1])
    seq_arr = seq_lens.astype(mx.int32).reshape(-1) if isinstance(seq_lens, mx.array) else mx.array(seq_lens, mx.int32).reshape(-1)
    max_len = int(max_seq_len_hint) if max_seq_len_hint is not None else int(mx.max(seq_arr).item())
    admitted, reason = v3_gqa_paged_attend.capability_fence(
        heads, kv_heads, dim, rows, q.dtype, max_len,
        model_family=model_family,
        named_override=named_override,
    )
    if not admitted:
        _count_v3(f"declined.{reason}")
        launch_cuts.declined(V3_PAGED_CUT, reason or "capability_fence")
        return None

    kv_layout = parse_kv_layout(layout)
    out = v3_gqa_paged_attend.paged_gqa_attention(
        q, k_pages, v_pages, page_table, seq_arr,
        scale=scale,
        layout=kv_layout,
        tree_mask=tree_mask,
        split_kv=split_kv,
        backend=backend,
        model_family=model_family,
        named_override=named_override,
        max_seq_len_hint=max_len,
    )
    if verify_oracle:
        ref = v3_gqa_paged_attend.reference_paged_gqa_attention(
            q, k_pages, v_pages, page_table, seq_arr,
            scale=scale,
            layout=kv_layout,
            tree_mask=tree_mask,
        )
        mx.eval(out, ref)
        report = v3_gqa_paged_attend.verify_paged_gqa_parity(
            out, ref, max_abs_bound=max_abs_bound, kl_bound=kl_bound
        )
        _count_v3("oracle.passed" if report["passed"] else "oracle.failed")
        if not report["passed"]:
            launch_cuts.declined(
                V3_PAGED_CUT,
                f"oracle mismatch max_abs={report['max_abs_err']:.4g} kl={report['kl']:.4g}",
            )
            return None
    _count_v3(f"engaged.{kv_layout.wire_name}")
    launch_cuts.engaged(V3_PAGED_CUT)
    return out


def read_dense_v3(
    q,
    keys,
    values,
    scale,
    valid_len,
    *,
    layout: KvLayout | str = KvLayout.TOKEN_MAJOR,
    tree_mask=None,
    split_kv: int | None = None,
    backend: str = "auto",
    model_family: str | None = None,
    named_override: bool = False,
    verify_oracle: bool = False,
):
    """Zero-copy dense contiguous KV bridge into ``v3_gqa_paged_attend``."""
    kv_layout = parse_kv_layout(layout)
    k_pages, v_pages, page_table, seq_lens = v3_gqa_paged_attend.contiguous_as_paged(
        keys, values, valid_len, layout=kv_layout
    )
    hint = int(keys.shape[2]) if isinstance(valid_len, mx.array) else int(valid_len)
    return read_v3_paged(
        q, k_pages, v_pages, page_table, seq_lens, scale,
        layout=kv_layout,
        tree_mask=tree_mask,
        split_kv=split_kv,
        backend=backend,
        model_family=model_family,
        named_override=named_override,
        verify_oracle=verify_oracle,
        max_seq_len_hint=hint,
    )


def verify_v3_dense_parity(
    q,
    keys,
    values,
    scale,
    valid_len: int,
    *,
    layout: KvLayout | str = KvLayout.DIM_MAJOR_V,
    page_size: int = 64,
    tree_mask=None,
    split_kv: int | None = None,
    backend: str = "auto",
    kl_bound: float = v3_gqa_paged_attend.DEFAULT_KL_BOUND,
    max_abs_bound: float = v3_gqa_paged_attend.DEFAULT_MAX_ABS_BOUND,
) -> dict:
    """Bit/KL parity oracle comparing ``v3_gqa_paged_attend`` against FP32 MLX and stock SDPA."""
    kv_layout = parse_kv_layout(layout)
    k_pages, v_pages, page_table, seq_lens = v3_gqa_paged_attend.pack_kv_pages(
        keys, values, page_size=page_size, layout=kv_layout, seq_lens=[int(valid_len)] * int(q.shape[0])
    )
    resolved = v3_gqa_paged_attend.resolve_backend(backend)
    got = v3_gqa_paged_attend.paged_gqa_attention(
        q, k_pages, v_pages, page_table, seq_lens,
        scale=scale,
        layout=kv_layout,
        tree_mask=tree_mask,
        split_kv=split_kv,
        backend=resolved,
        named_override=True,
    )
    ref_fp32 = v3_gqa_paged_attend.reference_paged_gqa_attention(
        q, k_pages, v_pages, page_table, seq_lens,
        scale=scale,
        layout=kv_layout,
        tree_mask=tree_mask,
    )
    mx.eval(got, ref_fp32)
    report = v3_gqa_paged_attend.verify_paged_gqa_parity(
        got, ref_fp32, max_abs_bound=max_abs_bound, kl_bound=kl_bound
    )
    if tree_mask is None:
        stock = mx.fast.scaled_dot_product_attention(
            q, keys[:, :, :valid_len], values[:, :, :valid_len], scale=scale, mask="causal"
        )
        mx.eval(stock)
        stock_diff = mx.abs(got.astype(mx.float32) - stock.astype(mx.float32))
        report["stock_max_abs_err"] = float(mx.max(stock_diff).item())
        report["stock_kl"] = v3_gqa_paged_attend.attention_kl_divergence(got, stock)
    report["backend"] = resolved
    report["layout"] = kv_layout.wire_name
    report["split_kv"] = (
        int(split_kv)
        if split_kv is not None
        else v3_gqa_paged_attend.choose_split_kv(
            valid_len, int(q.shape[0]), int(q.shape[1]), int(keys.shape[1]), int(q.shape[2]), backend=resolved
        )
    )
    return report


def _arms(shape, keys, values, valid, bound):
    """The compiled masked read, the compiled direct one, and the operands both are run on."""
    heads, kv_heads, dim, rows, blocks = shape
    scale = dim ** -0.5
    end = mx.array(valid, dtype=mx.int32)
    q = mx.random.normal((1, heads, rows, dim), key=mx.random.key(114)).astype(keys.dtype)

    def stock(query, k, v, offset):
        mask = (offset - rows + mx.arange(rows))[:, None] >= mx.arange(bound)[None, :]
        return mx.fast.scaled_dot_product_attention(query, k[:, :, :bound], v[:, :, :bound], scale=scale, mask=mask)

    def direct(query, k, v, offset):
        return _attention(query, k, v, offset, scale, blocks)

    return mx.compile(stock), mx.compile(direct), [q, keys, values, end]


def _proof(shape, keys, values, valid, bound):
    """The proof cache's pair: the shape when both reads give the library's bits on the live rows, or why not."""
    compiled, candidate, arguments = _arms(shape, keys, values, valid, bound)
    reference = mx.fast.scaled_dot_product_attention(
        arguments[0], keys[:, :, :valid], values[:, :, :valid], scale=shape[2] ** -0.5, mask="causal")
    if not products.same(reference, compiled(*arguments)) or not products.same(reference, candidate(*arguments)):
        return None, Mismatch("the causal read differs from the stock attention reduction")
    return list(shape), None


def _probe():
    length, heads, rows, dim = 4100, 4, 4, 128
    keys = mx.random.normal((1, 1, length, dim), key=mx.random.key(51)).astype(mx.float16)
    values = mx.random.normal(keys.shape, key=mx.random.key(52)).astype(mx.float16)
    blocks = qsa_draft_rows.blocks_for(length, heads * rows)
    return _proof((heads, 1, dim, rows, blocks), keys, values, length-2, length)[1]


def _probe_v3_paged():
    length, heads, kv_heads, rows, dim = 197, 8, 2, 4, 128
    q = (mx.random.normal((1, heads, rows, dim), key=mx.random.key(61)) * 0.5).astype(mx.bfloat16)
    keys = (mx.random.normal((1, kv_heads, length, dim), key=mx.random.key(62)) * 0.5).astype(mx.bfloat16)
    values = (mx.random.normal((1, kv_heads, length, dim), key=mx.random.key(63)) * 0.5).astype(mx.bfloat16)
    for layout in (KvLayout.DIM_MAJOR_V, KvLayout.TOKEN_MAJOR):
        rep = verify_v3_dense_parity(
            q, keys, values, dim ** -0.5, length,
            layout=layout, page_size=64, split_kv=2,
        )
        if not rep["passed"]:
            return (
                f"v3_gqa_paged_attend {layout.wire_name} parity failed: "
                f"max_abs={rep['max_abs_err']:.4g} kl={rep['kl']:.4g}"
            )
    return None


launch_cuts.register(CUT, "A", "verify long causal attention using the live KV length in two dispatches", _probe)
launch_cuts.register(
    V3_PAGED_CUT,
    "C",
    "clean-room pure-Metal paged causal/tree GQA attention (dim-major V and token-major, NAX + SIMD)",
    _probe_v3_paged,
    replay_markers=(
        "mtplx_v3_gqa_paged_nax_",
        "mtplx_v3_gqa_paged_simd_",
        "mtplx_v3_gqa_paged_merge",
    ),
)


def prepare_v3_paged(
    heads: int,
    kv_heads: int,
    dim: int,
    rows: int,
    dtype,
    bound: int,
    *,
    layout: KvLayout | str = KvLayout.DIM_MAJOR_V,
    backend: str = "auto",
    split_kv: int | None = None,
    model_family: str | None = None,
):
    """Build a qualified V3 paged attention trace plan or return None (counted) on fence decline."""
    named = launch_cuts.named(V3_PAGED_CUT)
    if not (v3_gqa_paged_attend.enabled() or named):
        _count_v3("declined.disabled")
        return None
    admitted, reason = v3_gqa_paged_attend.capability_fence(
        heads, kv_heads, dim, rows, dtype, bound,
        model_family=model_family,
        named_override=named,
    )
    if not admitted:
        _count_v3(f"declined.{reason}")
        launch_cuts.declined(V3_PAGED_CUT, reason or "capability_fence")
        return None
    kv_layout = parse_kv_layout(layout)
    resolved = v3_gqa_paged_attend.resolve_backend(backend)
    ns = (
        int(split_kv)
        if split_kv is not None
        else v3_gqa_paged_attend.choose_split_kv(bound, 1, heads, kv_heads, rows, backend=resolved)
    )
    return (int(heads), int(kv_heads), int(dim), int(rows), ns, str(dtype), "v3_paged", kv_layout, resolved)


def prepare(bank, entries, rows):
    """Qualify a reduction class once per loaded runtime, before MLX traces it."""
    runtime, cache = bank.runtime, entries[0]
    bound = cache.attention_rows
    if bound < MIN_ROWS or rows not in range(1, 9) or not launch_cuts.requested(CUT):
        return None
    primary = getattr(bank, "primary_width", None)
    if secondary_long_width(bound, rows, primary):
        launch_cuts.declined(CUT, f"{rows} rows at 64K or above: only the {primary}-row verify is priced")
        return None
    model = getattr(runtime.model, "language_model", runtime.model)
    from mtplx.attention_split import packed_verify_serves

    if packed_verify_serves(model, cache, rows):
        return None
    heads = int(getattr(getattr(model, "args", None), "num_attention_heads", 0))
    _, kv_heads, _, dim = cache.keys.shape
    # At 64K on the older FP16 path, even a declined first-use race cost
    # 0.34–0.90 seconds per width on the M4. The stock masked reduction won.
    if older_fp16_long(heads, kv_heads, dim, cache.keys.dtype, bound) and not launch_cuts.named(CUT):
        launch_cuts.declined(CUT, f"{rows} rows at 64K or above: stock FP16 attention won")
        return None
    if not launch_cuts.serves(CUT):
        return None
    ratio = heads // kv_heads
    if not heads or heads % kv_heads or ratio * rows > _max_first_pass_simds() or dim % 32:
        launch_cuts.declined(CUT, f"unproved geometry at {heads}/{kv_heads} heads, {rows} rows, {dim} coordinates")
        return None
    blocks = qsa_draft_rows.blocks_for(bound, ratio * rows)
    shape = (heads, kv_heads, dim, rows, blocks)
    key = (shape, cache.keys.dtype, (bound - 1) // 32768)
    from mtplx.engine import runtime as native

    if bank._dense_unit_coordinates is None:
        # The installed vector pass takes head and sequence strides. Check
        # the coordinate stride on every layer before choosing it, so a
        # restored KV view never needs a full-bank contiguous copy.
        if not native.available():
            bank._dense_unit_coordinates = False
            launch_cuts.declined(CUT, native.unavailable())
            return None
        buffers = [leaf for entry in entries for leaf in (entry.keys, entry.values)]
        mx.eval(buffers)
        refs = native.engine().describe(buffers)
        bank._dense_unit_coordinates = all(ref.strides[-1] == 1 for ref in refs)
        if not bank._dense_unit_coordinates:
            launch_cuts.declined(CUT, "KV coordinates are not contiguous")
    if not bank._dense_unit_coordinates:
        return None
    decisions = vars(runtime).setdefault("_dense_causal_attention_plans", {})
    if key not in decisions:
        # This runs inside an answer (0.2 to 0.9 s a width), so its answer is kept with the pack's other proofs:
        # a Mac pays for it once, not after every start.
        live = (shape, cache.keys, cache.values, cache.size() + rows, bound)
        proofs = getattr(runtime, "kernel_proofs", None) or ProofCache(None, None)
        plan, why = proofs.decide(CUT, [*shape, str(cache.keys.dtype), key[2]], lambda: _proof(*live),
                                  race=lambda _plan: gpu_minima(*_arms(*live)))
        decisions[key] = None if plan is None else (*shape, str(cache.keys.dtype))
        if why:
            launch_cuts.declined(CUT, why)
    return decisions[key]
