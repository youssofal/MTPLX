"""The attention epilogue of a verify forward in one launch (class A).

After its SDPA an attention layer of a verify forward still launches a chain of
kernels that compute nothing new.  The SDPA ran as head chunks (so each stays
on MLX's fused vector kernel), and then:

    out  = concatenate(chunks, axis=1)                one copy per chunk
    out  = out.transpose(0, 2, 1, 3).reshape(...)     one copy
    gate = gate.reshape(B, S, -1)                     one copy (the gate is a
                                                      strided half of q_proj's rows)
    out  = out * sigmoid(gate)                        one fused kernel

At four rows that is seven launches per layer, twelve layers a forward; a copy
window of 17 or 25 rows has 24 chunks and 27 launches.  This kernel reads each
chunk where SDPA wrote it and the gate where the projection wrote it, and
writes the gated output in the ``[rows, heads * dim]`` layout the output
projection reads.

EXACTNESS.  Bit for bit with the chain it replaces:

* the copies move values;
* the sigmoid is not evaluated here: it is read from a table holding the live
  ``attention_gate`` lowering's own result at every 16-bit input (in bfloat16
  that lowering is a compiled kernel whose fast ``exp`` differs from the
  standalone sigmoid at some inputs, mtplx/attention_math.py);
* the product of two 16-bit floats is exact in float32, and the kernel rounds
  it to the element type once, as the fused multiply does.

The probe checks the table against the live lowering at all 65,536 inputs and
the kernel against the stock chain on random rows for every chunk plan it will
serve, on this GPU, before the cut engages.  bfloat16 and float16 only; a
float32 stream keeps the stock chain.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence

import mlx.core as mx

from mtplx.kernels import launch_cuts

CUT = "qsa_epilogue"
_THREADS = 256
_SUPPORTED = (mx.bfloat16, mx.float16)
#: Metal binds at most 31 buffers; the kernel needs the gate, its strides, the
#: table and the output beside the chunks.
MAX_CHUNKS = 24

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def _source(chunk_heads: Sequence[int]) -> str:
    """Kernel body for a plan: ``chunk_heads[i]`` heads in chunk ``i``, in head order."""

    select = []
    start = 0
    for index, heads in enumerate(chunk_heads):
        end = start + int(heads)
        keyword = "if" if index == 0 else "else if"
        select.append(
            f"    {keyword} (head < {end}u) {{ value = float(c{index}[((size_t)(head - {start}u) * ROWS + row) * DIM + dim]); }}"
        )
        start = end
    return (
        """
    const uint element = thread_position_in_grid.x;
    if (element >= ROWS * HEADS * DIM) return;
    const uint row = element / (HEADS * DIM);
    const uint rest = element - row * (HEADS * DIM);
    const uint head = rest / DIM;
    const uint dim = rest - head * DIM;

    float value = 0.0f;
"""
        + "\n".join(select)
        + """

    // The gate of (row, head, dim), read where the projection wrote it.
    const T g = gate[(size_t)row * (size_t)gate_strides[1]
                     + (size_t)head * (size_t)gate_strides[2]
                     + (size_t)dim * (size_t)gate_strides[3]];
    const float s = float(table[as_type<ushort>(g)]);
    out[element] = static_cast<T>(value * s);
"""
    )


@lru_cache(maxsize=64)
def _kernel(chunk_heads: tuple[int, ...], rows: int, heads: int, dim: int, dtype):
    tag = "bf16" if dtype == mx.bfloat16 else "f16"
    plan = "_".join(str(h) for h in chunk_heads)
    header = _HEADER + (
        f"constant constexpr uint ROWS = {rows}u;\n"
        f"constant constexpr uint HEADS = {heads}u;\n"
        f"constant constexpr uint DIM = {dim}u;\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_epilogue_r{rows}_h{heads}_d{dim}_c{plan}_{tag}",
        input_names=["gate", "table"] + [f"c{i}" for i in range(len(chunk_heads))],
        output_names=["out"],
        header=header,
        source=_source(chunk_heads),
        ensure_row_contiguous=False,
    )


def _stock_gate(output: mx.array, gate: mx.array) -> mx.array:
    from mtplx.attention_context import attention_phase
    from mtplx.attention_math import attention_gate

    with attention_phase("decode_verify"):
        return attention_gate(output, gate)


@lru_cache(maxsize=8)
def _gate_table_for(dtype, device_key: str, row_stable: bool) -> mx.array:
    values = mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)
    ones = mx.ones((1 << 16,), dtype=dtype)
    table = mx.compile(_stock_gate)(ones, values)
    mx.eval(table)
    return table


def gate_table(dtype) -> mx.array:
    """The verify lowering's ``sigmoid(gate)`` at every 16-bit input.

    Made by the lowering itself: ``attention_gate(1, gate)`` is the sigmoid
    rounded to the element type times one. Keyed by default device and
    ``row_stable_verify_required()`` so a table built under a CPU fixture or
    alternate lowering mode never leaks into a later GPU forward.
    """
    from mtplx.attention_context import row_stable_verify_required

    return _gate_table_for(
        dtype,
        str(mx.default_device()),
        bool(row_stable_verify_required()),
    )


gate_table.cache_clear = _gate_table_for.cache_clear  # type: ignore[attr-defined]
gate_table.cache_info = _gate_table_for.cache_info  # type: ignore[attr-defined]


def gated_output(chunks: Sequence[mx.array], gate: mx.array, table: Optional[mx.array] = None) -> mx.array:
    """``[1, rows, heads * dim]``: the chunks in head order, gated.

    ``chunks[i]`` is ``[1, heads_i, rows, dim]`` (an SDPA output); ``gate`` is
    ``[1, rows, heads, dim]``, contiguous or a strided view.  ``table`` is the
    sigmoid the stock chain of this call evaluates, at every 16-bit input: the
    verify lowering's when not given, ``plain_table`` for a call outside a
    verify forward.
    """

    rows, heads, dim = int(gate.shape[1]), int(gate.shape[2]), int(gate.shape[3])
    dtype = gate.dtype
    plan = tuple(int(chunk.shape[1]) for chunk in chunks)
    kernel = _kernel(plan, rows, heads, dim, dtype)
    total = rows * heads * dim
    (out,) = kernel(
        inputs=[gate, gate_table(dtype) if table is None else table, *[mx.contiguous(chunk) for chunk in chunks]],
        template=[("T", dtype)],
        grid=(total, 1, 1),
        threadgroup=(min(_THREADS, total), 1, 1),
        output_shapes=[(1, rows, heads * dim)],
        output_dtypes=[dtype],
    )
    return out


def serves(chunks: Sequence[mx.array], gate: mx.array) -> Optional[str]:
    """None when this call can take the cut, else the reason it keeps the stock chain."""

    if gate.dtype not in _SUPPORTED:
        return "dtype"
    if gate.ndim != 4 or int(gate.shape[0]) != 1:
        return "shape"
    if not 1 <= len(chunks) <= MAX_CHUNKS:
        return "chunks"
    rows, heads, dim = (int(v) for v in gate.shape[1:])
    if sum(int(chunk.shape[1]) for chunk in chunks) != heads:
        return "heads"
    for chunk in chunks:
        if chunk.dtype != gate.dtype or chunk.ndim != 4:
            return "chunk dtype"
        if int(chunk.shape[0]) != 1 or int(chunk.shape[2]) != rows or int(chunk.shape[3]) != dim:
            return "chunk shape"
    return None


def stock_chain(chunks: Sequence[mx.array], gate: mx.array) -> mx.array:
    """The chain the kernel replaces, spelled as the model spells it."""

    out = mx.concatenate(list(chunks), axis=1) if len(chunks) > 1 else chunks[0]
    rows = int(gate.shape[1])
    out = out.transpose(0, 2, 1, 3).reshape(1, rows, -1)
    return _stock_gate(out, gate.reshape(1, rows, -1))


def _plans(rows: int, heads: int, kv_heads: int) -> list[tuple[int, ...]]:
    """Chunk plans a ``rows``-row forward can hand over at this geometry."""

    from mtplx.models import qwen4_exp as model

    plans = {(heads,)}
    plan = model._verify_sdpa_head_chunk_plan(rows, heads, kv_heads)
    if plan is not None:
        per_chunk = int(plan[0])
        gqa = heads // kv_heads
        one = tuple(min(per_chunk, gqa - start) for start in range(0, gqa, per_chunk))
        plans.add(one * kv_heads)
    return sorted(plans)


def _probe() -> Optional[str]:
    """Table at every input, then the kernel against the compiled stock chain."""

    heads, kv_heads, dim = 24, 2, 256
    for dtype in _SUPPORTED:
        n = 1 << 16
        values = mx.view(mx.arange(n, dtype=mx.uint32).astype(mx.uint16), dtype)
        table = gate_table(dtype)
        # The table against the lowering inside a wider trace, with a second
        # operand that is not one: the product must round the same way.
        other = mx.view(((mx.arange(n, dtype=mx.uint32) * 40503) % n).astype(mx.uint16), dtype)
        want = mx.compile(_stock_gate)(other, values)
        got = (other.astype(mx.float32) * table.astype(mx.float32)).astype(dtype)
        finite = mx.logical_and(
            mx.abs(values.astype(mx.float32)) < float("inf"),
            mx.abs(other.astype(mx.float32)) < float("inf"),
        )
        nan = mx.logical_or(mx.isnan(values.astype(mx.float32)), mx.isnan(other.astype(mx.float32)))
        same = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
        ok = mx.all(mx.logical_or(mx.logical_or(mx.logical_not(finite), nan), same))
        mx.eval(ok)
        if not bool(ok.item()):
            return f"the gate lowering no longer matches its table ({dtype})"
        for rows in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 25):
            for plan in _plans(rows, heads, kv_heads):
                keys = mx.random.split(mx.random.key(1009 * rows + len(plan)), len(plan) + 1)
                chunks = [
                    (mx.random.normal((1, h, rows, dim), key=keys[i]) * 2.0).astype(dtype)
                    for i, h in enumerate(plan)
                ]
                # The gate as the model has it: the second half of each head's
                # 2 * dim projection outputs, a strided view.
                wide = (mx.random.normal((1, rows, heads, 2 * dim), key=keys[-1]) * 4.0).astype(dtype)
                gate = wide[..., dim:]
                why = serves(chunks, gate)
                if why is not None:
                    return f"plan {plan} at {rows} rows is not served: {why}"
                want = mx.compile(stock_chain)(chunks, gate)
                got = gated_output(chunks, gate)
                mx.eval(want, got)
                if not launch_cuts.bits_equal(want, got):
                    return f"output differs at {rows} rows, plan {plan}, {dtype}"
    return None


launch_cuts.register(
    CUT,
    "A",
    "attention output: chunk concatenation, transpose, gate reshape and gate multiply in one launch",
    _probe,
)


# ---------------------------------------------------------------------------
# One row outside a verify forward (launch cut ``qsa_epilogue_row``, class A)
# ---------------------------------------------------------------------------
#
# A one-row attention call that is not part of a verify forward (a draft step,
# the eager one-row decode forward) runs the same chain eagerly: the gate's
# reshape (a copy: the gate is a strided half of the projection's rows), the
# output's transpose and reshape (a copy), the standalone sigmoid and the
# multiply.  Four launches, in every draft step.  The kernel above does it in
# one when it reads the standalone sigmoid from a table of its own: the eager
# chain rounds the sigmoid to the element type and then the product once,
# which is what the kernel does with any table.

ROW_CUT = "qsa_epilogue_row"


@lru_cache(maxsize=8)
def _plain_table_for(dtype, device_key: str) -> mx.array:
    values = mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)
    table = mx.sigmoid(values)
    mx.eval(table)
    return table


def plain_table(dtype) -> mx.array:
    """The standalone sigmoid at every 16-bit input: ``attention_gate``'s
    lowering outside a verify forward, evaluated eagerly. Keyed by default
    device so a CPU fixture never leaks into a later GPU forward."""

    return _plain_table_for(dtype, str(mx.default_device()))


plain_table.cache_clear = _plain_table_for.cache_clear  # type: ignore[attr-defined]
plain_table.cache_info = _plain_table_for.cache_info  # type: ignore[attr-defined]


def stock_chain_plain(chunks: Sequence[mx.array], gate: mx.array) -> mx.array:
    """The eager chain outside a verify forward, spelled as the model spells it."""

    from mtplx.attention_context import attention_phase
    from mtplx.attention_math import attention_gate

    out = mx.concatenate(list(chunks), axis=1) if len(chunks) > 1 else chunks[0]
    rows = int(gate.shape[1])
    out = out.transpose(0, 2, 1, 3).reshape(1, rows, -1)
    with attention_phase("unknown"):
        return attention_gate(out, gate.reshape(1, rows, -1))


def serves_row(chunks: Sequence[mx.array], gate: mx.array) -> Optional[str]:
    """None when a one-row call outside a verify forward can take the cut."""

    why = serves(chunks, gate)
    if why is None and int(gate.shape[1]) != 1:
        return "rows"
    return why


def _row_probe() -> Optional[str]:
    """The plain table at every input, then the kernel against the eager chain at one row."""

    heads, dim = 24, 256
    for dtype in _SUPPORTED:
        n = 1 << 16
        values = mx.view(mx.arange(n, dtype=mx.uint32).astype(mx.uint16), dtype)
        table = plain_table(dtype)
        # The eager product with a second operand that is not one: it must
        # round the way the kernel's single rounding does.
        other = mx.view(((mx.arange(n, dtype=mx.uint32) * 40503) % n).astype(mx.uint16), dtype)
        want = other * mx.sigmoid(values)
        got = (other.astype(mx.float32) * table.astype(mx.float32)).astype(dtype)
        finite = mx.logical_and(
            mx.abs(values.astype(mx.float32)) < float("inf"),
            mx.abs(other.astype(mx.float32)) < float("inf"),
        )
        nan = mx.logical_or(mx.isnan(values.astype(mx.float32)), mx.isnan(other.astype(mx.float32)))
        same = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
        ok = mx.all(mx.logical_or(mx.logical_or(mx.logical_not(finite), nan), same))
        mx.eval(ok)
        if not bool(ok.item()):
            return f"the eager gate no longer matches its table ({dtype})"
        for case, (out_scale, gate_scale) in enumerate(((2.0, 4.0), (0.01, 0.5), (60.0, 12.0))):
            keys = mx.random.split(mx.random.key(4409 + case), 2)
            chunks = [(mx.random.normal((1, heads, 1, dim), key=keys[0]) * out_scale).astype(dtype)]
            wide = (mx.random.normal((1, 1, heads, 2 * dim), key=keys[1]) * gate_scale).astype(dtype)
            gate = wide[..., dim:]
            why = serves_row(chunks, gate)
            if why is not None:
                return f"one row is not served: {why}"
            want = stock_chain_plain(chunks, gate)
            got = gated_output(chunks, gate, table)
            mx.eval(want, got)
            if not launch_cuts.bits_equal(want, got):
                return f"output differs from the eager chain at one row, {dtype}"
    return None


launch_cuts.register(
    ROW_CUT,
    "A",
    "attention output at one row outside a verify forward: transpose, gate reshape, sigmoid and multiply in one launch (four eager launches, every draft step)",
    _row_probe,
)
