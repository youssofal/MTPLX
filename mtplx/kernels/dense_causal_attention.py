"""Run the exact vector attention reduction to the logical end of a dense KV bank."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.float32_operand import float32_operand

from . import launch_cuts, qsa_draft_rows
from .expert_block import products
from .first_use import gpu_minima

CUT = "dense_causal_attention"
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


@lru_cache(maxsize=None)
def _kernels(blocks, dim):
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
    second = mx.fast.metal_kernel(
        name=f"mtplx_dense_causal_reduce_b{blocks}_d{dim}", input_names=["partials", "sums", "maxs"],
        output_names=["out"], header=header, source=f"""
            threadgroup float scratch[1024];
            mtplx_sdpa_vector_2pass_2<T, {dim}>(partials, sums, maxs, out, blocks, threadgroup_position_in_grid,
                threadgroups_per_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, scratch);
        """,
    )
    return first, second


def _attention(q, keys, values, end, scale, blocks):
    _, heads, rows, dim = q.shape
    kv_heads = keys.shape[1]
    ratio = heads // kv_heads
    partials = heads * rows * blocks
    first, second = _kernels(blocks, dim)
    parts = first(
        inputs=[mx.contiguous(q), keys, values, end.reshape(1), float32_operand(scale)],
        grid=(32 * kv_heads, ratio, rows * blocks), threadgroup=(32, ratio, rows), template=[("T", q.dtype)],
        output_shapes=[(partials * dim,), (partials,), (partials,)], output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    return second(inputs=parts, grid=(1024 * heads, rows, 1), threadgroup=(1024, 1, 1),
                  template=[("T", q.dtype)], output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def read(q, keys, values, scale, mask):
    scope = _current.get()
    if scope is None or mask is None or scope[1] is not mask:
        return None
    plan, _, end = scope
    heads, kv_heads, dim, rows, blocks, dtype = plan
    if (q.shape != (1, heads, rows, dim) or keys.shape != values.shape
            or keys.shape[1] != kv_heads or keys.shape[-1] != dim or str(q.dtype) != dtype
            or keys.dtype != q.dtype or values.dtype != q.dtype or mask.shape[-1] > keys.shape[2]):
        launch_cuts.declined(CUT, "layer differs from the proved causal attention shape")
        return None
    launch_cuts.engaged(CUT)
    return _attention(q, keys, values, end, scale, blocks)


def _proof(shape, keys, values, valid, bound, *, price):
    heads, kv_heads, dim, rows, blocks = shape
    scale = dim ** -0.5
    end = mx.array(valid, dtype=mx.int32)
    q = mx.random.normal((1, heads, rows, dim), key=mx.random.key(114)).astype(keys.dtype)

    def stock(query, k, v, offset):
        mask = (offset - rows + mx.arange(rows))[:, None] >= mx.arange(bound)[None, :]
        return mx.fast.scaled_dot_product_attention(query, k[:, :, :bound], v[:, :, :bound], scale=scale, mask=mask)

    def direct(query, k, v, offset):
        return _attention(query, k, v, offset, scale, blocks)

    arguments = [q, keys, values, end]
    reference = mx.fast.scaled_dot_product_attention(q, keys[:, :, :valid], values[:, :, :valid], scale=scale, mask="causal")
    compiled, candidate = mx.compile(stock), mx.compile(direct)
    if not products.same(reference, compiled(*arguments)) or not products.same(reference, candidate(*arguments)):
        return "the causal read differs from the stock attention reduction"
    if price:
        before, after = gpu_minima(compiled, candidate, arguments)
        # Use the same five-percent admission margin as the install-time races.
        if not (0 < after and after * 100 <= before * 95):
            return f"causal read {after} ns vs masked {before} ns at {valid} rows"
    return None


def _probe():
    length, heads, rows, dim = 4100, 4, 4, 128
    keys = mx.random.normal((1, 1, length, dim), key=mx.random.key(51)).astype(mx.float16)
    values = mx.random.normal(keys.shape, key=mx.random.key(52)).astype(mx.float16)
    blocks = qsa_draft_rows.blocks_for(length, heads * rows)
    return _proof((heads, 1, dim, rows, blocks), keys, values, length-2, length, price=False)


launch_cuts.register(CUT, "A", "verify long causal attention using the live KV length in two dispatches", _probe)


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
    if not heads or heads % kv_heads or ratio * rows > 32 or dim % 32:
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
        try:
            why = _proof(shape, cache.keys, cache.values, cache.size() + rows, bound, price=True)
        except (OSError, RuntimeError, ValueError) as exc:
            why = f"long causal attention check failed: {exc}"
        decisions[key] = None if why else (*shape, str(cache.keys.dtype))
        if why:
            launch_cuts.declined(CUT, why)
    return decisions[key]
