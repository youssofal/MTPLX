"""Rows-gather attention of the verify rows straight from the K/V bank (class A).

Past the rows-gather floor (16,384 tokens of context) each verify row attends
to its own token list: the tokens of its selected blocks and its visible tail,
``K = topk * ratio + ratio`` of them (2,052 on Flash-Next).  The stock chain
(``_qsa_rows_gather_attention``) is, per attention layer and per verify:

1. a gather of the listed K and V rows into ``[1, H_kv, S, K, D]`` copies,
2. ``matmul(q, K^T)``: the library's matrix-vector kernel, once per (head, row),
3. cast, scale, the validity select and the softmax (float32),
4. a cast of the weights to the element type,
5. ``matmul(weights, V)``: the library's vector-matrix kernel.

Steps 1, 2, 4 and 5 are two kernels here, and the gathered copies are never
made (16.8 MB written per layer per verify at 4 rows):

* ``scores``: step 2 on the bank's own rows.  A thread group of four listed
  tokens is four consecutive rows of the bank (a block is ``ratio`` = 4
  consecutive tokens, and so is the tail), so the product reads them in place,
  and a thread serves several heads of its K/V group from the same rows.
* ``values``: steps 4 and 5 on the bank's own rows, each row found through the
  token list, exactly the rows the gather would have copied (an invalid slot
  reads token 0, as the gather does).

Step 3 stays the library's own kernels, on the same graph.

EXACTNESS.  The sums are the library's sums because the kernels run the
library's own templates (``GEMVKernel`` and ``GEMVTKernel`` of the installed
MLX, read from its ``mlx/backend/metal/kernels/gemv.h`` when the kernels are
built; no copy lives in this tree), instantiated with the parameters the
library picks for these two products.  Only where a row lives changes: the
scores template is handed the bank row that the gathered matrix would hold,
and the values template reads its rows through the token list and its weights
through the element-type cast (three textual edits to addressing, checked to
apply exactly; the accumulation statements are untouched).  How columns are
spread over threads differs from the library's dispatch; each output's lanes
and their order do not.

An invalid slot's score is replaced by -inf in step 3 whatever was read, so
the scores kernel may read the three rows after token 0 there (inside the
bank).  The values kernel never relies on that: it reads the listed row.

``_probe`` compares the whole attention against the stock function, bit for
bit, on this GPU before the cut serves: random banks, token lists with
invalid blocks and partly visible tails, three row counts, eager and compiled.
An install whose header is not readable, whose templates are not the ones
these kernels call, or whose GPU picks other kernels for the stock products
(the probe then differs) keeps the stock chain with a printed reason.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels import launch_cuts

_LOG = logging.getLogger(__name__)
_NAX_SPLIT_PROVED: bool = False
_NAX_SPLIT_PROVED_DTYPES: set[Any] = set()
_DECLINE_COUNTERS: dict[str, int] = {}

#: Env toggle for paired-query QSA prefill (``PAIR=1`` on M5+/NAX, paired
#: ``GEMVKernel`` reuse on non-NAX gather tier). Default ON; set ``=0`` for ABBA.
PAIRED_PREFILL_ENV = "MTPLX_QSA_PAIRED_PREFILL"
_OFF_VALUES = frozenset({"0", "off", "false", "no"})
_PAIRED_PREFILL_STATS: dict[str, int] = {
    "nax_paired": 0,
    "nax_unpaired": 0,
    "gemv_paired": 0,
    "fallback_gather": 0,
}


def paired_prefill_override() -> Optional[bool]:
    """Return explicit ``MTPLX_QSA_PAIRED_PREFILL`` override, or ``None`` when unset."""

    raw = os.environ.get(PAIRED_PREFILL_ENV)
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() not in _OFF_VALUES


def paired_prefill_enabled() -> bool:
    """True unless ``MTPLX_QSA_PAIRED_PREFILL`` is explicitly set off (default ON)."""

    override = paired_prefill_override()
    return True if override is None else override


def paired_prefill_stats() -> dict[str, int]:
    """Return process-lifetime paired-query QSA prefill dispatch counters."""

    return dict(_PAIRED_PREFILL_STATS)


def reset_paired_prefill_stats() -> None:
    """Zero paired-query QSA prefill dispatch counters."""

    for key in _PAIRED_PREFILL_STATS:
        _PAIRED_PREFILL_STATS[key] = 0


def nax_split_proved(dtype: Any = None) -> bool:
    """True when split-K NAX verify passed exact Class A bit-equality on this GPU.

    When ``dtype`` is supplied (e.g. ``mx.bfloat16`` or ``mx.float16``), requires
    an explicit proof verdict for that exact dtype so FP16 never inherits BF16's
    rounding verdict.
    """

    if dtype is None:
        return bool(_NAX_SPLIT_PROVED)
    if dtype == mx.bfloat16:
        if not _NAX_SPLIT_PROVED:
            return False
        return (not _NAX_SPLIT_PROVED_DTYPES) or (mx.bfloat16 in _NAX_SPLIT_PROVED_DTYPES)
    return dtype in _NAX_SPLIT_PROVED_DTYPES


def decline_counters() -> dict[str, int]:
    """Return explicit decline counters for Class A split-K proof checks."""

    return dict(_DECLINE_COUNTERS)


def reset_decline_counters() -> None:
    """Clear recorded split-K decline counters."""

    _DECLINE_COUNTERS.clear()

CUT = "qsa_rows_attend"
RATIO = 4  # tokens per block; equal to the library kernel's rows per thread
MIN_ROWS = 2
MAX_ROWS = 32  # the widest rows-gather window the server stamps (copy windows)
MAX_BATCH = 64
DEFAULT_PAGE_SIZE = 256
MAX_METAL_GRID_TGS = 65535
_SUPPORTED = (mx.bfloat16, mx.float16)

#: Preferred heads of one K/V group a scores thread serves from the rows it has loaded.
SCORE_HEADS_PER_THREAD = 4
#: Columns per thread and simdgroups per threadgroup of the values kernel
#: (the library dispatches 4 and 2; timed here, 16 and 1 is the shortest).
VALUE_COLUMNS_PER_THREAD = 16
VALUE_SIMDGROUPS = 1


def _score_heads_for_gqa(gqa: int) -> int:
    """Pick the largest divisor of ``gqa`` in ``(4, 3, 2, 1)``.

    Keeps 4 for Flash-Next (gqa=12), Qwen4-35B-A3B (gqa=8), and Qwen4-4B (gqa=4),
    and unlocks Qwen4-27B (gqa=6 -> 3) without wasting K/V gather copies.
    """

    g = int(gqa)
    for cand in (4, 3, 2, 1):
        if g > 0 and g % cand == 0:
            return cand
    return 1

_GEMV_HEADER = "mlx/backend/metal/kernels/gemv.h"
_SCALAR_PARAMETER = re.compile(r"const constant (int|float)& (\w+) \[\[buffer\(\d+\)\]\]")


def _once(text: str, before: str, after: str, count: int = 1) -> str:
    if text.count(before) != count:
        raise ValueError(f"expected {count} of {before!r}, found {text.count(before)}")
    return text.replace(before, after)


_LOOP_BARRIER = re.compile(r"\n[ \t]*threadgroup_barrier\(mem_flags::mem_none\);(?=\s*MLX_MTL_PRAGMA_UNROLL\s*for \(int tm = 0; tm < TM; tm\+\+\) \{\s*v_coeff\[tm\])")


@lru_cache(maxsize=2)
def _library_templates(loop_barrier: bool = True) -> tuple[Optional[str], Optional[str]]:
    """``(source, None)`` with the installed library's two product templates, or
    ``(None, reason)``.  ``loop_barrier=False`` drops the vector-matrix loop's
    per-iteration barrier (it synchronizes nothing: ``mem_none``)."""

    from pathlib import Path

    from mtplx.kernels.hc_verify_read import _balanced_block

    try:
        root = Path(mx.__file__).resolve().parent / "include"
        text = (root / _GEMV_HEADER).read_text()
        define = next(line for line in text.splitlines() if line.startswith("#define MLX_MTL_CONST "))
        acc = _balanced_block(text, "struct DefaultAccT {")
        acc_complex = _balanced_block(text, "struct DefaultAccT<complex64_t> {")
        rows = _balanced_block(text, "struct GEMVKernel {")
        columns = _balanced_block(text, "struct GEMVTKernel {")
        # Sizes arrive by value (the library binds them as buffers of its own kernel).
        rows, found_rows = _SCALAR_PARAMETER.subn(r"const \1 \2", rows)
        columns, found_columns = _SCALAR_PARAMETER.subn(r"const \1 \2", columns)
        if found_rows != 6 or found_columns != 6:
            raise ValueError("the templates' size parameters are not the six these kernels pass")
        # The values product reads float32 weights through the element-type
        # cast, and each matrix row through the token list.
        columns = _once(
            columns,
            "const device T* in_vec [[buffer(1)]],",
            "const device float* in_vec [[buffer(1)]],\n      const device int* mtplx_rows,",
        )
        columns = _once(
            columns,
            "static_cast<AccT>(in_vec[bm + tm])",
            "static_cast<AccT>(static_cast<T>(in_vec[bm + tm]))",
            2,
        )
        columns = _once(
            columns,
            "mat[size_t(bm + tm) * marix_ld + out_col + tn]",
            "mat[size_t(mtplx_rows[bm + tm]) * marix_ld + out_col + tn]",
            2,
        )
        if not loop_barrier:
            columns, dropped = _LOOP_BARRIER.subn("", columns)
            if dropped != 1:
                raise ValueError("the vector-matrix loop's barrier is not where these kernels expect it")
        for needle in ("result[tm] += inter[tn] * v_coeff[tn];", "simd_shuffle_down(result[tm], sn)"):
            if needle not in rows:
                raise ValueError(f"the matrix-vector template has no {needle!r}")
        for needle in ("result[tn] += vc * inter[tn];", "simd_shuffle_down(result[tn], SN * sm)"):
            if needle not in columns:
                raise ValueError(f"the vector-matrix template has no {needle!r}")
    except (OSError, ValueError, StopIteration) as exc:
        return None, f"the installed MLX product templates are not usable here ({type(exc).__name__}: {exc})"
    return "\n".join((define, acc, acc_complex, rows, columns)) + "\n", None


@lru_cache(maxsize=2)
def _library_templates_paged(loop_barrier: bool = True) -> tuple[Optional[str], Optional[str]]:
    """``(source, None)`` with MLX's GEMV/GEMVT templates adapted for page-table-indexed KV.

    Keeps :func:`_library_templates` 100% untouched for the solo ``B=1`` and
    contiguous paths. Templates the ``mtplx_rows`` and ``mtplx_page_table``
    pointer parameters so MLX's small-buffer ``constant`` address-space
    promotion compiles cleanly across Metal 2.3, 3.1, and 4.0.
    """

    from pathlib import Path

    from mtplx.kernels.hc_verify_read import _balanced_block

    try:
        root = Path(mx.__file__).resolve().parent / "include"
        text = (root / _GEMV_HEADER).read_text()
        define = next(line for line in text.splitlines() if line.startswith("#define MLX_MTL_CONST "))
        acc = _balanced_block(text, "struct DefaultAccT {")
        acc_complex = _balanced_block(text, "struct DefaultAccT<complex64_t> {")
        rows = _balanced_block(text, "struct GEMVKernel {")
        columns = _balanced_block(text, "struct GEMVTKernel {")
        rows, found_rows = _SCALAR_PARAMETER.subn(r"const \1 \2", rows)
        columns, found_columns = _SCALAR_PARAMETER.subn(r"const \1 \2", columns)
        if found_rows != 6 or found_columns != 6:
            raise ValueError("the templates' size parameters are not the six these kernels pass")
        columns = _once(
            columns,
            "static METAL_FUNC void run(",
            "template <typename RowPtr, typename PagePtr>\n  static METAL_FUNC void run(",
        )
        columns = _once(
            columns,
            "const device T* in_vec [[buffer(1)]],",
            "const device float* in_vec [[buffer(1)]],\n      RowPtr mtplx_rows,\n      PagePtr mtplx_page_table,\n      const uint mtplx_max_pages,",
        )
        columns = _once(
            columns,
            "static_cast<AccT>(in_vec[bm + tm])",
            "static_cast<AccT>(static_cast<T>(in_vec[bm + tm]))",
            2,
        )
        # One page lookup per token, ahead of its columns. Written inside the
        # column loop the lookup's guarded load is repeated for every element,
        # which made this read four times as slow as the contiguous one.
        paged_row = (
            "const uint mtplx_token = uint(max(0, mtplx_rows[bm + tm]));\n"
            "          const uint mtplx_page = mtplx_token / PAGE_SIZE;\n"
            "          const size_t mtplx_pool = mtplx_page < mtplx_max_pages "
            "? size_t(max(0, mtplx_page_table[mtplx_page])) : size_t(0);\n"
            "          const device T* mtplx_row = mat + (mtplx_pool * size_t(KV_HEADS) * size_t(PAGE_SIZE) "
            "+ size_t(mtplx_token % PAGE_SIZE)) * size_t(marix_ld) + out_col;\n"
        )
        for head in (
            "auto vc = static_cast<AccT>(v_coeff[tm]);\n",
            "for (int tm = 0; tm < TM && bm + tm < in_vec_size; tm++) {\n",
        ):
            columns = _once(columns, head, head + "          " + paged_row)
        columns = _once(
            columns,
            "mat[size_t(bm + tm) * marix_ld + out_col + tn]",
            "mtplx_row[tn]",
            2,
        )
        if not loop_barrier:
            columns, dropped = _LOOP_BARRIER.subn("", columns)
            if dropped != 1:
                raise ValueError("the vector-matrix loop's barrier is not where these kernels expect it")
        for needle in ("result[tm] += inter[tn] * v_coeff[tn];", "simd_shuffle_down(result[tm], sn)"):
            if needle not in rows:
                raise ValueError(f"the matrix-vector template has no {needle!r}")
        for needle in ("result[tn] += vc * inter[tn];", "simd_shuffle_down(result[tn], SN * sm)"):
            if needle not in columns:
                raise ValueError(f"the vector-matrix template has no {needle!r}")
    except (OSError, ValueError, StopIteration) as exc:
        return None, f"the installed MLX paged product templates are not usable here ({type(exc).__name__}: {exc})"
    return "\n".join((define, acc, acc_complex, rows, columns)) + "\n", None


def _constants(heads: int, kv_heads: int, rows: int, selected: int, dim: int, score_heads: int = SCORE_HEADS_PER_THREAD) -> str:
    return (
        f"constant constexpr uint HEADS = {heads}u;\n"
        f"constant constexpr uint KV_HEADS = {kv_heads}u;\n"
        f"constant constexpr uint REP = {heads // kv_heads}u;\n"
        + (f"constant constexpr uint ROWS = {rows}u;\n" if rows else "")
        + f"constant constexpr int SELECTED = {selected};\n"
        f"constant constexpr int DIM = {dim};\n"
        f"constant constexpr uint SCORE_HEADS = {score_heads}u;\n"
    )


# One simdgroup: four listed tokens of one (K/V head, row), 32 column lanes, the
# library's matrix-vector layout.  The four tokens are four consecutive bank
# rows starting at the first one's (module docstring), so the template is
# handed that row as its matrix and writes its four outputs in place.
_SCORES_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint pair = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint kvh = pair / ROWS;
    const uint row = pair % ROWS;
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)keys_shape[2];
    const size_t token = (size_t)token_idx[(size_t)row * SELECTED + first];
    const device T* mat = keys + ((size_t)kvh * capacity + token) * DIM;
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const size_t slot = (size_t)(kvh * REP + group * SCORE_HEADS + j) * ROWS + row;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat, q + slot * DIM, no_bias, scores + slot * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }
"""

# One threadgroup: a tile of columns of one (head, row), the library's
# vector-matrix layout (eight row lanes per column).
_VALUES_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint head = slot / ROWS;
    const uint row = slot % ROWS;
    const uint kvh = head / REP;
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)values_shape[2];
    GEMVTKernel<T, 1, VALUE_BN, 8, 4, 4, VALUE_TN, false>::run(
        values + (size_t)kvh * capacity * DIM,
        probs + (size_t)slot * SELECTED,
        token_idx + (size_t)row * SELECTED,
        no_bias,
        out + (size_t)slot * DIM,
        SELECTED, DIM, DIM, 1.0f, 0.0f, 0, no_memory,
        uint3(tile, 0, 0), uint3(lane, sg, 0), sg, lane);
"""

# Batched (B = 1..24, rows = 1..32) scores kernel with 64-bit size_t bank offsets.
_BATCHED_SCORES_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint unit = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint kv_rows = KV_HEADS * ROWS;
    const uint b = unit / kv_rows;
    const uint rem = unit - b * kv_rows;
    const uint kvh = rem / ROWS;
    const uint row = rem - kvh * ROWS;
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)keys_shape[2];
    const size_t token = (size_t)token_idx[((size_t)b * ROWS + row) * SELECTED + first];
    const device T* mat = keys + (((size_t)b * KV_HEADS + kvh) * capacity + token) * DIM;
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const uint head = kvh * REP + group * SCORE_HEADS + j;
        const size_t slot = ((size_t)b * HEADS + head) * ROWS + row;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat, q + slot * DIM, no_bias, scores + slot * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }
"""

# Batched (B = 1..24, rows = 1..32) values kernel with 64-bit size_t bank offsets.
_BATCHED_VALUES_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint head_rows = HEADS * ROWS;
    const uint b = slot / head_rows;
    const uint rem = slot - b * head_rows;
    const uint head = rem / ROWS;
    const uint row = rem - head * ROWS;
    const uint kvh = head / REP;
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)values_shape[2];
    GEMVTKernel<T, 1, VALUE_BN, 8, 4, 4, VALUE_TN, false>::run(
        values + ((size_t)b * KV_HEADS + kvh) * capacity * DIM,
        probs + (size_t)slot * SELECTED,
        token_idx + ((size_t)b * ROWS + row) * SELECTED,
        no_bias,
        out + (size_t)slot * DIM,
        SELECTED, DIM, DIM, 1.0f, 0.0f, 0, no_memory,
        uint3(tile, 0, 0), uint3(lane, sg, 0), sg, lane);
"""

# Paged batched (B = 1..24, rows = 1..32) sparse QSA scores kernel reading
# directly from shared/private physical pages [NUM_PAGES, KV_HEADS, PAGE_SIZE, DIM]
# via page_table [B, MAX_PAGES]. Because PAGE_SIZE % RATIO == 0 and every
# selected QSA block and tail aligns to RATIO = 4, the 4 consecutive tokens
# starting at ``first`` always reside contiguously inside one physical page.
# TG = 128 <= 704 (M1-M5 safe), 64-bit size_t indexing, Class A bit-exact.
_PAGED_BATCHED_SCORES_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint unit = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint kv_rows = KV_HEADS * ROWS;
    const uint b = unit / kv_rows;
    const uint rem = unit - b * kv_rows;
    const uint kvh = rem / ROWS;
    const uint row = rem - kvh * ROWS;
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t max_pages = (size_t)page_table_shape[1];
    const uint token = (uint)max(0, token_idx[((size_t)b * ROWS + row) * SELECTED + first]);
    const uint lp = token / PAGE_SIZE;
    const uint ip = token - lp * PAGE_SIZE;
    const size_t pp = (lp < (uint)max_pages)
        ? (size_t)max(0, page_table[(size_t)b * max_pages + (size_t)lp])
        : 0u;
    const device T* mat =
        keys + (((pp * (size_t)KV_HEADS + (size_t)kvh) * (size_t)PAGE_SIZE) + (size_t)ip) * (size_t)DIM;
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const uint head = kvh * REP + group * SCORE_HEADS + j;
        const size_t slot = ((size_t)b * HEADS + head) * ROWS + row;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat, q + slot * DIM, no_bias, scores + slot * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }
"""

# Paged batched (B = 1..24, rows = 1..32) sparse QSA values kernel reading
# directly from [NUM_PAGES, KV_HEADS, PAGE_SIZE, DIM] via page_table [B, MAX_PAGES].
# TG = 32 * VALUE_SIMDGROUPS (32 <= 704, M1-M5 safe), 64-bit size_t indexing.
_PAGED_BATCHED_VALUES_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint head_rows = HEADS * ROWS;
    const uint b = slot / head_rows;
    const uint rem = slot - b * head_rows;
    const uint head = rem / ROWS;
    const uint row = rem - head * ROWS;
    const uint kvh = head / REP;
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t max_pages = (size_t)page_table_shape[1];
    GEMVTKernel<T, 1, VALUE_BN, 8, 4, 4, VALUE_TN, false>::run(
        values + (size_t)kvh * (size_t)PAGE_SIZE * (size_t)DIM,
        probs + (size_t)slot * SELECTED,
        token_idx + ((size_t)b * ROWS + row) * SELECTED,
        page_table + (size_t)b * max_pages,
        (uint)max_pages,
        no_bias,
        out + (size_t)slot * DIM,
        SELECTED, DIM, DIM, 1.0f, 0.0f, 0, no_memory,
        uint3(tile, 0, 0), uint3(lane, sg, 0), sg, lane);
"""


# Paired-query Class-A scores kernel: each threadgroup owns two adjacent query
# rows (2*p, 2*p+1) for one K/V head. When both rows select the same 4-token KV
# block at slot ``first``, both run back-to-back against the exact same bank
# pointer while keeping MLX's identical GEMVKernel accumulation order (odd ROWS
# safe via ``has_r1``, dynamic row count from ``q_shape[2]``, TG = 128 <= 704).
_PAIRED_SCORES_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint pair = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint rows_dyn = (uint)q_shape[2];
    const uint pair_rows = (rows_dyn + 1u) >> 1;
    const uint kvh = pair / pair_rows;
    const uint p_idx = pair - kvh * pair_rows;
    const uint r0 = p_idx << 1;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < rows_dyn);
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED || r0 >= rows_dyn) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)keys_shape[2];
    const size_t kvh_base = (size_t)kvh * capacity;
    const size_t tok0 = (size_t)token_idx[(size_t)r0 * SELECTED + first];
    const device T* mat0 = keys + (kvh_base + tok0) * DIM;
    if (has_r1) {
        const size_t tok1 = (size_t)token_idx[(size_t)r1 * SELECTED + first];
        if (tok0 == tok1) {
            for (uint j = 0; j < SCORE_HEADS; ++j) {
                const size_t head_base = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn;
                const size_t slot0 = head_base + r0;
                const size_t slot1 = head_base + r1;
                GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                    mat0, q + slot0 * DIM, no_bias, scores + slot0 * SELECTED + first,
                    DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                    uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
                GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                    mat0, q + slot1 * DIM, no_bias, scores + slot1 * SELECTED + first,
                    DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                    uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
            }
            return;
        }
        for (uint j = 0; j < SCORE_HEADS; ++j) {
            const size_t slot0 = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn + r0;
            GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                mat0, q + slot0 * DIM, no_bias, scores + slot0 * SELECTED + first,
                DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
        }
        const device T* mat1 = keys + (kvh_base + tok1) * DIM;
        for (uint j = 0; j < SCORE_HEADS; ++j) {
            const size_t slot1 = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn + r1;
            GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                mat1, q + slot1 * DIM, no_bias, scores + slot1 * SELECTED + first,
                DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
        }
        return;
    }
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const size_t slot0 = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn + r0;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat0, q + slot0 * DIM, no_bias, scores + slot0 * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }
"""


def _library_source(loop_barrier: bool = True) -> str:
    source, reason = _library_templates(loop_barrier)
    if source is None:
        raise RuntimeError(reason)
    return source


def _library_source_paged(loop_barrier: bool = True) -> str:
    source, reason = _library_templates_paged(loop_barrier)
    if source is None:
        raise RuntimeError(reason)
    return source


def _built_rows(rows: int) -> int:
    """The row count a kernel is built for; 0 takes it from the input and serves every count.

    Only the arithmetic of positions uses it. Rounds check 4 or 8 rows and keep a build each.
    The end of a prompt has any count: M5 brings 17 to 32 rows here, M1 to M4 2 to 32, and
    building both kernels again for a new count held the first word by 0.4 s.
    """

    return rows if rows in (4, 8) else 0


@lru_cache(maxsize=None)
def _scores_kernel(heads: int, kv_heads: int, rows: int, selected: int, dim: int, score_heads: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_rows_scores_h{heads}_k{kv_heads}_r{rows}_s{selected}_d{dim}_p{score_heads}",
        input_names=["q", "keys", "token_idx"],
        output_names=["scores"],
        header=_library_source() + _constants(heads, kv_heads, rows, selected, dim, score_heads),
        source=("" if rows else "    const uint ROWS = uint(q_shape[2]);") + _SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _values_kernel(heads: int, kv_heads: int, rows: int, selected: int, dim: int, columns: int, simdgroups: int, loop_barrier: bool = True):
    header = (
        _library_source(loop_barrier)
        + _constants(heads, kv_heads, rows, selected, dim)
        + f"constant constexpr int VALUE_TN = {columns};\n"
        + f"constant constexpr int VALUE_BN = {simdgroups};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_rows_values_h{heads}_k{kv_heads}_r{rows}_s{selected}_d{dim}_t{columns}_b{simdgroups}{'' if loop_barrier else '_nb'}",
        input_names=["probs", "values", "token_idx"],
        output_names=["out"],
        header=header,
        source=("" if rows else "    const uint ROWS = uint(token_idx_shape[0]);") + _VALUES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _batched_scores_kernel(heads: int, kv_heads: int, rows: int, selected: int, dim: int, score_heads: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_rows_bscores_h{heads}_k{kv_heads}_r{rows}_s{selected}_d{dim}_p{score_heads}",
        input_names=["q", "keys", "token_idx"],
        output_names=["scores"],
        header=_library_source() + _constants(heads, kv_heads, rows, selected, dim, score_heads),
        source=_BATCHED_SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _batched_values_kernel(heads: int, kv_heads: int, rows: int, selected: int, dim: int, columns: int, simdgroups: int, loop_barrier: bool = True):
    header = (
        _library_source(loop_barrier)
        + _constants(heads, kv_heads, rows, selected, dim)
        + f"constant constexpr int VALUE_TN = {columns};\n"
        + f"constant constexpr int VALUE_BN = {simdgroups};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_rows_bvalues_h{heads}_k{kv_heads}_r{rows}_s{selected}_d{dim}_t{columns}_b{simdgroups}{'' if loop_barrier else '_nb'}",
        input_names=["probs", "values", "token_idx"],
        output_names=["out"],
        header=header,
        source=_BATCHED_VALUES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _paged_batched_scores_kernel(
    heads: int,
    kv_heads: int,
    rows: int,
    selected: int,
    dim: int,
    score_heads: int,
    page_size: int,
):
    header = (
        _constants(heads, kv_heads, rows, selected, dim, score_heads)
        + f"constant constexpr uint PAGE_SIZE = {int(page_size)}u;\n"
        + _library_source_paged()
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_rows_pbscores_h{heads}_k{kv_heads}_r{rows}_s{selected}_"
            f"d{dim}_p{score_heads}_pg{int(page_size)}"
        ),
        input_names=["q", "keys", "token_idx", "page_table"],
        output_names=["scores"],
        header=header,
        source=_PAGED_BATCHED_SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _paged_batched_values_kernel(
    heads: int,
    kv_heads: int,
    rows: int,
    selected: int,
    dim: int,
    columns: int,
    simdgroups: int,
    page_size: int,
    loop_barrier: bool = True,
):
    header = (
        _constants(heads, kv_heads, rows, selected, dim)
        + f"constant constexpr uint PAGE_SIZE = {int(page_size)}u;\n"
        + f"constant constexpr int VALUE_TN = {columns};\n"
        + f"constant constexpr int VALUE_BN = {simdgroups};\n"
        + _library_source_paged(loop_barrier)
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_rows_pbvalues_h{heads}_k{kv_heads}_r{rows}_s{selected}_"
            f"d{dim}_t{columns}_b{simdgroups}_pg{int(page_size)}{'' if loop_barrier else '_nb'}"
        ),
        input_names=["probs", "values", "token_idx", "page_table"],
        output_names=["out"],
        header=header,
        source=_PAGED_BATCHED_VALUES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _paired_scores_kernel(heads: int, kv_heads: int, selected: int, dim: int, score_heads: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_rows_pscores_h{heads}_k{kv_heads}_s{selected}_d{dim}_p{score_heads}",
        input_names=["q", "keys", "token_idx"],
        output_names=["scores"],
        header=_library_source() + _constants(heads, kv_heads, 1, selected, dim, score_heads),
        source=_PAIRED_SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


def scores(
    q: mx.array,
    keys: mx.array,
    token_idx: mx.array,
    *,
    heads_per_thread: Optional[int] = None,
) -> mx.array:
    """``matmul(q, gathered K^T)`` as the stock chain stores it: ``[1, H_kv, rep, S, K]``."""

    _, heads, rows, dim = (int(v) for v in q.shape)
    kv_heads = int(keys.shape[1])
    selected = int(token_idx.shape[-1])
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep) if heads_per_thread is None else int(heads_per_thread)
    (out,) = _scores_kernel(heads, kv_heads, _built_rows(rows), selected, dim, hpt)(
        inputs=[q, keys, token_idx],
        template=[("T", q.dtype)],
        grid=((selected + 15) // 16 * 128, kv_heads * rows, rep // hpt),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, kv_heads, rep, rows, selected)],
        output_dtypes=[q.dtype],
    )
    return out


def values(
    probs: mx.array,
    bank: mx.array,
    token_idx: mx.array,
    *,
    heads: int,
    dtype,
    columns: int = VALUE_COLUMNS_PER_THREAD,
    simdgroups: int = VALUE_SIMDGROUPS,
    loop_barrier: bool = True,
) -> mx.array:
    """``matmul(weights, gathered V)`` from float32 weights: ``[1, H, S, D]``."""

    kv_heads, dim = int(bank.shape[1]), int(bank.shape[-1])
    rows, selected = (int(v) for v in token_idx.shape)
    per_group = 4 * columns * simdgroups
    (out,) = _values_kernel(heads, kv_heads, _built_rows(rows), selected, dim, columns, simdgroups, loop_barrier)(
        inputs=[probs, bank, token_idx],
        template=[("T", dtype)],
        grid=(dim // per_group * 32 * simdgroups, heads * rows, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(1, heads, rows, dim)],
        output_dtypes=[dtype],
    )
    return out


def paired_scores(
    q: mx.array,
    keys: mx.array,
    token_idx: mx.array,
    *,
    heads_per_thread: Optional[int] = None,
) -> mx.array:
    """Paired-query ``matmul(q, gathered K^T)`` for any ``rows >= 1``: ``[1, H_kv, rep, S, K]``.

    Pairs adjacent query rows ``(2*p, 2*p+1)`` inside one threadgroup (TG=128)
    so matching 4-token KV blocks are reused immediately with Class A bit-exact
    ``GEMVKernel`` accumulation order. Handles odd ``rows`` cleanly.
    """

    _, heads, rows, dim = (int(v) for v in q.shape)
    kv_heads = int(keys.shape[1])
    selected = int(token_idx.shape[-1])
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep) if heads_per_thread is None else int(heads_per_thread)
    pair_rows = (rows + 1) // 2
    tgs_x = (selected + 15) // 16
    tgs_y = kv_heads * pair_rows
    tgs_z = rep // hpt
    if max(tgs_x, tgs_y, tgs_z) > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"paired_scores grid {(tgs_x, tgs_y, tgs_z)} exceeds Metal {MAX_METAL_GRID_TGS} threadgroup limit"
        )
    (out,) = _paired_scores_kernel(heads, kv_heads, selected, dim, hpt)(
        inputs=[q, keys, token_idx],
        template=[("T", q.dtype)],
        grid=(tgs_x * 128, tgs_y, tgs_z),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, kv_heads, rep, rows, selected)],
        output_dtypes=[q.dtype],
    )
    return out


def paired_geometry_served(q: mx.array, keys: mx.array, token_idx: mx.array, ratio: int) -> bool:
    """Return True when ``paired_scores`` + ``values`` serves ``rows >= 1`` within Metal grid limits."""

    if q.ndim != 4 or keys.ndim != 4 or token_idx.ndim != 2:
        return False
    batch, heads, rows, dim = (int(v) for v in q.shape)
    kv_heads = int(keys.shape[1])
    selected = int(token_idx.shape[-1])
    if batch != 1 or int(keys.shape[0]) != 1 or rows < 1:
        return False
    if kv_heads <= 0 or heads == kv_heads or heads % kv_heads != 0:
        return False
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep)
    tgs_scores_x = (selected + 15) // 16
    tgs_scores_y = kv_heads * ((rows + 1) // 2)
    tgs_values_y = heads * rows
    return (
        q.dtype in _SUPPORTED
        and keys.dtype == q.dtype
        and int(ratio) == RATIO
        and int(token_idx.shape[0]) == rows
        and rep % hpt == 0
        and selected % RATIO == 0
        and selected >= 2 * RATIO
        and dim % (4 * VALUE_COLUMNS_PER_THREAD * VALUE_SIMDGROUPS) == 0
        and dim % 128 == 0
        and int(keys.shape[2]) % RATIO == 0
        and int(keys.shape[2]) >= RATIO
        and max(tgs_scores_x, tgs_scores_y, tgs_values_y) <= MAX_METAL_GRID_TGS
    )


def paired_prefill_token_attention(
    q: mx.array,
    keys: mx.array,
    bank_values: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    scale: float,
) -> mx.array:
    """Zero-copy paired-query token-list attention (Class A bit-exact with stock gather)."""

    from mtplx.float32_operand import float32_operand

    heads = int(q.shape[1])
    raw = paired_scores(q, keys, token_idx)
    scaled = raw.astype(mx.float32) * float32_operand(scale)
    scaled = mx.where(token_ok[None, None, None], scaled, mx.array(-mx.inf, dtype=mx.float32))
    probs = mx.softmax(scaled, axis=-1)
    _PAIRED_PREFILL_STATS["gemv_paired"] += 1
    return values(probs, bank_values, token_idx, heads=heads, dtype=q.dtype)


def paired_prefill_attention(
    q: mx.array,
    keys: mx.array,
    bank_values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = RATIO,
    paired: Optional[bool] = None,
    tile_rows: int = 64,
    check_device: bool = True,
) -> mx.array:
    """Dispatch paired-query ``PAIR=1`` QSA prefill attention across M5+/NAX and portable GPUs.

    On M5+ tensor-unit GPUs (when ``qsa_nax_half2`` is available and supports
    the geometry), routes to :func:`mtplx.kernels.qsa_nax_half2.qsa_nax_half2`
    with ``paired`` governed by the explicit argument or
    ``MTPLX_QSA_PAIRED_PREFILL`` (default ON for ``GQA <= 8, rows >= 2``).
    On non-NAX Macs (M1-M4 or when NAX is disabled), uses tiled Class-A
    bit-exact :func:`paired_prefill_token_attention` directly from the KV bank
    with zero gathered K/V copies, falling back to ``stock_attention`` only if
    Metal templates or geometry are unavailable.
    """

    from mtplx.kernels import qsa_nax_half2

    use_paired = paired_prefill_override() if paired is None else bool(paired)
    if qsa_nax_half2.qsa_nax_half2_supported(
        q, keys, bank_values, compress_ratio=compress_ratio, check_device=check_device
    ):
        before_paired = qsa_nax_half2.stats()["nax_paired_calls"]
        out = qsa_nax_half2.qsa_nax_half2(
            q,
            keys,
            bank_values,
            block_ids,
            block_valid,
            pos_start=pos_start,
            total_tokens=total_tokens,
            scale=scale,
            compress_ratio=compress_ratio,
            paired=use_paired,
        )
        did_pair = qsa_nax_half2.stats()["nax_paired_calls"] > before_paired
        _PAIRED_PREFILL_STATS["nax_paired" if did_pair else "nax_unpaired"] += 1
        return out

    rows_i = int(q.shape[2])
    ratio_i = int(compress_ratio)
    step = max(1, int(tile_rows))
    arange_ratio = mx.arange(ratio_i, dtype=mx.int32)
    tpl_ok = _library_templates()[0] is not None and mx.metal.is_available() and mx.default_device() == mx.gpu
    outputs = []
    for r0 in range(0, rows_i, step):
        r1 = min(r0 + step, rows_i)
        qpos = mx.arange(int(pos_start) + r0, int(pos_start) + r1, dtype=mx.int32)
        nb_q = (qpos + 1) // ratio_i
        ids_t = block_ids[r0:r1].astype(mx.int32)
        ok_t = block_valid[r0:r1].astype(mx.bool_) & (ids_t >= 0) & (ids_t < nb_q[:, None])
        tok_blocks = (ids_t[:, :, None] * ratio_i + arange_ratio).reshape(r1 - r0, -1)
        blocks_ok = mx.repeat(ok_t, ratio_i, axis=1)
        tail_tok = nb_q[:, None] * ratio_i + arange_ratio
        tail_ok = (tail_tok <= qpos[:, None]) & (tail_tok < int(total_tokens))
        token_idx = mx.concatenate([tok_blocks, tail_tok], axis=1)
        token_ok = mx.concatenate([blocks_ok, tail_ok], axis=1)
        token_idx = mx.where(token_ok, token_idx, mx.array(0, dtype=mx.int32))
        q_t = q[:, :, r0:r1]
        if (
            use_paired is not False
            and tpl_ok
            and paired_geometry_served(q_t, keys, token_idx, ratio_i)
        ):
            out_t = paired_prefill_token_attention(q_t, keys, bank_values, token_idx, token_ok, scale)
        else:
            _PAIRED_PREFILL_STATS["fallback_gather"] += 1
            out_t = stock_attention(q_t, keys, bank_values, token_idx, token_ok, scale)
        outputs.append(out_t)
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def batched_scores(
    q: mx.array,
    keys: mx.array,
    token_idx: mx.array,
    *,
    heads_per_thread: Optional[int] = None,
) -> mx.array:
    """Batched ``matmul(q, gathered K^T)`` for ``B = 1..24, rows = 1..32``: ``[B, H_kv, rep, S, K]``."""

    batch, heads, rows, dim = (int(v) for v in q.shape)
    kv_heads = int(keys.shape[1])
    selected = int(token_idx.shape[-1])
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep) if heads_per_thread is None else int(heads_per_thread)
    tgs_x = (selected + 15) // 16
    tgs_y = batch * kv_heads * rows
    tgs_z = rep // hpt
    if max(tgs_x, tgs_y, tgs_z) > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"batched_scores grid {(tgs_x, tgs_y, tgs_z)} exceeds Metal 65,535 threadgroup limit"
        )
    (out,) = _batched_scores_kernel(heads, kv_heads, rows, selected, dim, hpt)(
        inputs=[q, keys, token_idx],
        template=[("T", q.dtype)],
        grid=(tgs_x * 128, tgs_y, tgs_z),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, kv_heads, rep, rows, selected)],
        output_dtypes=[q.dtype],
    )
    return out


def batched_values(
    probs: mx.array,
    bank: mx.array,
    token_idx: mx.array,
    *,
    heads: int,
    dtype,
    columns: int = VALUE_COLUMNS_PER_THREAD,
    simdgroups: int = VALUE_SIMDGROUPS,
    loop_barrier: bool = True,
) -> mx.array:
    """Batched ``matmul(weights, gathered V)`` for ``B = 1..24, rows = 1..32``: ``[B, H, S, D]``."""

    batch, kv_heads, _, dim = (int(v) for v in bank.shape)
    rows, selected = int(token_idx.shape[1]), int(token_idx.shape[2])
    per_group = 4 * columns * simdgroups
    tgs_x = dim // per_group
    tgs_y = batch * heads * rows
    if max(tgs_x, tgs_y) > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"batched_values grid {(tgs_x, tgs_y, 1)} exceeds Metal 65,535 threadgroup limit"
        )
    (out,) = _batched_values_kernel(heads, kv_heads, rows, selected, dim, columns, simdgroups, loop_barrier)(
        inputs=[probs, bank, token_idx],
        template=[("T", dtype)],
        grid=(tgs_x * 32 * simdgroups, tgs_y, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(batch, heads, rows, dim)],
        output_dtypes=[dtype],
    )
    return out


def paged_batched_scores(
    q: mx.array,
    k_pages: mx.array,
    page_table: mx.array,
    token_idx: mx.array,
    *,
    page_size: Optional[int] = None,
    heads_per_thread: Optional[int] = None,
) -> mx.array:
    """Page-table-indexed batched ``matmul(q, gathered K^T)`` for ``B = 1..24, rows = 1..32``."""

    batch, heads, rows, dim = (int(v) for v in q.shape)
    kv_heads = int(k_pages.shape[1])
    pg = int(k_pages.shape[2]) if page_size is None else int(page_size)
    if pg != int(k_pages.shape[2]) or pg < RATIO or pg % RATIO != 0:
        raise ValueError(f"paged_batched_scores requires page_size % {RATIO} == 0 matching k_pages[2], got {pg} vs {k_pages.shape[2]}")
    selected = int(token_idx.shape[-1])
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep) if heads_per_thread is None else int(heads_per_thread)
    tgs_x = (selected + 15) // 16
    tgs_y = batch * kv_heads * rows
    tgs_z = rep // hpt
    if max(tgs_x, tgs_y, tgs_z) > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"paged_batched_scores grid {(tgs_x, tgs_y, tgs_z)} exceeds Metal 65,535 threadgroup limit"
        )
    pt_i32 = page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
    (out,) = _paged_batched_scores_kernel(heads, kv_heads, rows, selected, dim, hpt, pg)(
        inputs=[q, k_pages, token_idx, pt_i32],
        template=[("T", q.dtype)],
        grid=(tgs_x * 128, tgs_y, tgs_z),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, kv_heads, rep, rows, selected)],
        output_dtypes=[q.dtype],
    )
    return out


def paged_batched_values(
    probs: mx.array,
    v_pages: mx.array,
    page_table: mx.array,
    token_idx: mx.array,
    *,
    heads: int,
    dtype,
    page_size: Optional[int] = None,
    columns: int = VALUE_COLUMNS_PER_THREAD,
    simdgroups: int = VALUE_SIMDGROUPS,
    loop_barrier: bool = True,
) -> mx.array:
    """Page-table-indexed batched ``matmul(weights, gathered V)`` for ``B = 1..24, rows = 1..32``."""

    kv_heads, pg_dim, dim = int(v_pages.shape[1]), int(v_pages.shape[2]), int(v_pages.shape[3])
    pg = pg_dim if page_size is None else int(page_size)
    if pg != pg_dim or pg < RATIO or pg % RATIO != 0:
        raise ValueError(f"paged_batched_values requires page_size % {RATIO} == 0 matching v_pages[2], got {pg} vs {pg_dim}")
    batch, rows, selected = int(token_idx.shape[0]), int(token_idx.shape[1]), int(token_idx.shape[2])
    per_group = 4 * columns * simdgroups
    tgs_x = dim // per_group
    tgs_y = batch * heads * rows
    if max(tgs_x, tgs_y) > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"paged_batched_values grid {(tgs_x, tgs_y, 1)} exceeds Metal 65,535 threadgroup limit"
        )
    pt_i32 = page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
    (out,) = _paged_batched_values_kernel(
        heads, kv_heads, rows, selected, dim, columns, simdgroups, pg, loop_barrier
    )(
        inputs=[probs, v_pages, token_idx, pt_i32],
        template=[("T", dtype)],
        grid=(tgs_x * 32 * simdgroups, tgs_y, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(batch, heads, rows, dim)],
        output_dtypes=[dtype],
    )
    return out


def geometry_served(q: mx.array, keys: mx.array, token_idx: mx.array, ratio: int) -> bool:
    """The shapes the single-sequence kernels are written for (no probe, no switch)."""

    if q.ndim != 4 or keys.ndim != 4 or token_idx.ndim != 2:
        return False
    batch, heads, rows, dim = (int(v) for v in q.shape)
    kv_heads = int(keys.shape[1])
    selected = int(token_idx.shape[-1])
    if batch != 1 or int(keys.shape[0]) != 1:
        return False
    if kv_heads <= 0 or heads == kv_heads or heads % kv_heads != 0:
        return False
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep)
    return (
        q.dtype in _SUPPORTED
        and keys.dtype == q.dtype
        and int(ratio) == RATIO
        and MIN_ROWS <= rows <= MAX_ROWS
        and int(token_idx.shape[0]) == rows
        and rep % hpt == 0
        and selected % RATIO == 0  # whole blocks, then one tail of four tokens
        and selected >= 2 * RATIO
        and dim % (4 * VALUE_COLUMNS_PER_THREAD * VALUE_SIMDGROUPS) == 0
        and dim % 128 == 0
        and int(keys.shape[2]) % RATIO == 0
        and int(keys.shape[2]) >= RATIO
    )


def batched_geometry_served(q: mx.array, keys: mx.array, token_idx: mx.array, ratio: int) -> bool:
    """Return True when ``batched_attention`` serves ``B = 1..24, rows = 1..32`` safely."""

    if q.ndim != 4 or keys.ndim != 4 or token_idx.ndim != 3:
        return False
    batch, heads, rows, dim = (int(v) for v in q.shape)
    kv_heads = int(keys.shape[1])
    selected = int(token_idx.shape[-1])
    if not (1 <= batch <= MAX_BATCH) or int(keys.shape[0]) != batch:
        return False
    if int(token_idx.shape[0]) != batch or int(token_idx.shape[1]) != rows:
        return False
    if kv_heads <= 0 or heads < kv_heads or heads % kv_heads != 0:
        return False
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep)
    tgs_scores_x = (selected + 15) // 16
    tgs_scores_y = batch * kv_heads * rows
    tgs_values_y = batch * heads * rows
    return (
        q.dtype in _SUPPORTED
        and keys.dtype == q.dtype
        and int(ratio) == RATIO
        and 1 <= rows <= MAX_ROWS
        and rep % hpt == 0
        and selected % RATIO == 0
        and selected >= 2 * RATIO
        and dim % (4 * VALUE_COLUMNS_PER_THREAD * VALUE_SIMDGROUPS) == 0
        and dim % 128 == 0
        and int(keys.shape[2]) % RATIO == 0
        and int(keys.shape[2]) >= RATIO
        and max(tgs_scores_x, tgs_scores_y, tgs_values_y) <= MAX_METAL_GRID_TGS
    )


def paged_batched_geometry_served(
    q: mx.array,
    k_pages: mx.array,
    page_table: mx.array,
    token_idx: mx.array,
    ratio: int,
    *,
    page_size: Optional[int] = None,
) -> bool:
    """Return True when ``paged_batched_attention`` serves ``B = 1..24, rows = 1..32`` safely."""

    if q.ndim != 4 or k_pages.ndim != 4 or page_table.ndim != 2 or token_idx.ndim != 3:
        return False
    batch, heads, rows, dim = (int(v) for v in q.shape)
    num_pages, kv_heads, pg_dim, k_dim = (int(v) for v in k_pages.shape)
    pg = pg_dim if page_size is None else int(page_size)
    selected = int(token_idx.shape[-1])
    if not (1 <= batch <= MAX_BATCH) or num_pages < 1 or k_dim != dim:
        return False
    if int(page_table.shape[0]) != batch or int(page_table.shape[1]) < 1:
        return False
    if int(token_idx.shape[0]) != batch or int(token_idx.shape[1]) != rows:
        return False
    if kv_heads <= 0 or heads < kv_heads or heads % kv_heads != 0:
        return False
    rep = heads // kv_heads
    hpt = _score_heads_for_gqa(rep)
    tgs_scores_x = (selected + 15) // 16
    tgs_scores_y = batch * kv_heads * rows
    tgs_values_y = batch * heads * rows
    return (
        q.dtype in _SUPPORTED
        and k_pages.dtype == q.dtype
        and int(ratio) == RATIO
        and pg == pg_dim
        and pg >= RATIO
        and pg % RATIO == 0
        and 1 <= rows <= MAX_ROWS
        and rep % hpt == 0
        and selected % RATIO == 0
        and selected >= 2 * RATIO
        and dim % (4 * VALUE_COLUMNS_PER_THREAD * VALUE_SIMDGROUPS) == 0
        and dim % 128 == 0
        and max(tgs_scores_x, tgs_scores_y, tgs_values_y) <= MAX_METAL_GRID_TGS
        and _library_templates_paged()[0] is not None
    )


def serves(q: mx.array, keys: mx.array, token_idx: mx.array, ratio: int) -> bool:
    return geometry_served(q, keys, token_idx, ratio) and launch_cuts.serves(CUT)


def attention(
    q: mx.array,
    keys: mx.array,
    bank_values: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    scale: float,
    *,
    use_nax_split: Optional[bool] = None,
    ancestors_u32: Optional[mx.array] = None,
    anchor_pos: Optional[int | mx.array] = None,
) -> mx.array:
    """``_qsa_rows_gather_attention`` for a group-shared K/V bank, without the gathered copies.

    Default Class A serving routes ``2 <= S <= 16, D = 256`` through
    :mod:`mtplx.kernels.qsa_nax_split_verify` ONLY after ``_probe()`` proves
    exact bit-equality against stock attention on this GPU (including BF16 dot
    rounding). Pass ``use_nax_split=True`` to opt in explicitly or
    ``use_nax_split=False`` to force the 4-launch ``GEMVKernel``/``GEMVTKernel`` path.
    Optional ``ancestors_u32`` + ``anchor_pos`` apply tree visibility on top of
    ``token_ok`` for ``t >= anchor_pos`` (zero cost when ``None``).
    """

    from mtplx.kernels import qsa_nax_split_verify

    want_split = (use_nax_split is True) or (
        use_nax_split is None and qsa_nax_split_verify.proof_admitted(q.dtype)
    )
    if want_split:
        if qsa_nax_split_verify.serves_tokens(
            q,
            keys,
            bank_values,
            token_idx,
            token_ok,
            check_device=(use_nax_split is None),
            require_proof=(use_nax_split is None),
        ):
            launch_cuts.engaged(CUT)
            return qsa_nax_split_verify.qsa_nax_split_verify_tokens(
                q,
                keys,
                bank_values,
                token_idx,
                token_ok,
                scale=scale,
                ancestors_u32=ancestors_u32,
                anchor_pos=anchor_pos,
            )

    from mtplx.float32_operand import float32_operand

    eff_ok = token_ok
    if ancestors_u32 is not None:
        rows = int(q.shape[2])
        if anchor_pos is None:
            raise ValueError("anchor_pos is required when ancestors_u32 is provided")
        anc = (
            anchor_pos.astype(mx.int32).reshape((1, 1))
            if isinstance(anchor_pos, mx.array)
            else mx.array([[int(anchor_pos)]], dtype=mx.int32)
        )
        rel = token_idx.astype(mx.int32) - anc
        is_prefix = rel < 0
        in_win = (rel >= 0) & (rel < min(rows, 32))
        safe_shift = mx.where(in_win, rel, mx.zeros_like(rel)).astype(mx.uint32)
        bit_set = ((ancestors_u32[:, None] >> safe_shift) & mx.array(1, dtype=mx.uint32)) != 0
        eff_ok = token_ok & (is_prefix | (in_win & bit_set))

    heads = int(q.shape[1])
    raw = scores(q, keys, token_idx)
    scaled = raw.astype(mx.float32) * float32_operand(scale)
    scaled = mx.where(eff_ok[None, None, None], scaled, mx.array(-mx.inf, dtype=mx.float32))
    probs = mx.softmax(scaled, axis=-1)
    launch_cuts.engaged(CUT)
    return values(probs, bank_values, token_idx, heads=heads, dtype=q.dtype)


def batched_attention(
    q: mx.array,
    keys: mx.array,
    bank_values: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    scale: float,
) -> mx.array:
    """Batched rows-gather attention (``B = 1..24, rows = 1..32``) directly from K/V banks.

    Eliminates ``[B, H_kv, S, K, D]`` K/V gather copies while matching the
    per-slot stock attention bit-for-bit via MLX's ``GEMVKernel``/``GEMVTKernel``
    templates and 64-bit ``size_t`` addressing (safe past 1M context x B=24).
    """

    from mtplx.float32_operand import float32_operand

    heads = int(q.shape[1])
    raw = batched_scores(q, keys, token_idx)
    scaled = raw.astype(mx.float32) * float32_operand(scale)
    scaled = mx.where(
        token_ok[:, None, None, :, :],
        scaled,
        mx.array(-mx.inf, dtype=mx.float32),
    )
    probs = mx.softmax(scaled, axis=-1)
    return batched_values(probs, bank_values, token_idx, heads=heads, dtype=q.dtype)


def paged_batched_attention(
    q: mx.array,
    k_pages: mx.array,
    v_pages: mx.array,
    page_table: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    scale: float,
    *,
    page_size: Optional[int] = None,
) -> mx.array:
    """Page-table-indexed batched sparse QSA attention (``B = 1..24, rows = 1..32``).

    Reads directly from shared and private physical pages ``[NUM_PAGES, H_kv, P, D]``
    using ``page_table [B, MAX_PAGES]`` with zero dense KV gather copies, zero
    Python hot loops, and Class A bit-exact parity with contiguous ``batched_attention``.
    Leaves the solo ``B=1`` contiguous path completely untouched.
    """

    from mtplx.float32_operand import float32_operand
    from mtplx.kernels import qsa_group_attend

    if qsa_group_attend.serves(q, k_pages, token_idx):
        return qsa_group_attend.attention(q, k_pages, v_pages, page_table, token_idx, token_ok, scale)
    heads = int(q.shape[1])
    pg = int(k_pages.shape[2]) if page_size is None else int(page_size)
    raw = paged_batched_scores(q, k_pages, page_table, token_idx, page_size=pg)
    scaled = raw.astype(mx.float32) * float32_operand(scale)
    scaled = mx.where(
        token_ok[:, None, None, :, :],
        scaled,
        mx.array(-mx.inf, dtype=mx.float32),
    )
    probs = mx.softmax(scaled, axis=-1)
    return paged_batched_values(
        probs,
        v_pages,
        page_table,
        token_idx,
        heads=heads,
        dtype=q.dtype,
        page_size=pg,
    )


def paged_rows_attend_dispatch_geometry(
    *,
    batch_size: int,
    heads: int,
    kv_heads: int,
    rows: int,
    num_pages: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    dim: int = 256,
    topk: int = 512,
    ratio: int = RATIO,
) -> dict[str, Any]:
    """Pure-arithmetic Metal grid, threadgroup, and 64-bit offset audit for paged sparse QSA."""

    b = int(batch_size)
    h = int(heads)
    hkv = int(kv_heads)
    s = int(rows)
    npages = int(num_pages)
    pg = int(page_size)
    d = int(dim)
    r = int(ratio)
    selected = int(topk) * r + r
    rep = h // hkv
    hpt = _score_heads_for_gqa(rep)
    per_group = 4 * VALUE_COLUMNS_PER_THREAD * VALUE_SIMDGROUPS

    scores_tgs = ((selected + 15) // 16, b * hkv * s, rep // hpt)
    values_tgs = (d // per_group, b * h * s, 1)
    max_tg = max(*scores_tgs, *values_tgs)
    scores_tg_threads = 128
    values_tg_threads = 32 * VALUE_SIMDGROUPS
    max_kv_elem_offset = ((npages - 1) * hkv + (hkv - 1)) * pg * d + (pg - 1) * d + (d - 1)
    return {
        "batch_size": b,
        "heads": h,
        "kv_heads": hkv,
        "gqa_ratio": rep,
        "score_heads_per_thread": hpt,
        "rows": s,
        "num_pages": npages,
        "page_size": pg,
        "selected_tokens": selected,
        "scores_tgs": scores_tgs,
        "values_tgs": values_tgs,
        "scores_tg_threads": scores_tg_threads,
        "values_tg_threads": values_tg_threads,
        "max_tg_threads": max(scores_tg_threads, values_tg_threads),
        "m1_threadgroup_safe": max(scores_tg_threads, values_tg_threads) <= 704,
        "max_grid_dim_tgs": max_tg,
        "within_metal_grid_limit": max_tg <= MAX_METAL_GRID_TGS,
        "batch_supported": 1 <= b <= MAX_BATCH,
        "max_kv_element_offset": max_kv_elem_offset,
        "uses_size_t_offsets": True,
    }


def rows_attend_dispatch_geometry(
    *,
    batch_size: int,
    heads: int,
    kv_heads: int,
    rows: int,
    capacity: int,
    dim: int = 256,
    topk: int = 512,
    ratio: int = RATIO,
    n_qsa_layers: int = 10,
) -> dict[str, Any]:
    """Pure-arithmetic 1M-context & batched Metal grid / 64-bit offset audit."""

    b = int(batch_size)
    h = int(heads)
    hkv = int(kv_heads)
    s = int(rows)
    cap = int(capacity)
    d = int(dim)
    r = int(ratio)
    selected = int(topk) * r + r
    rep = h // hkv
    hpt = _score_heads_for_gqa(rep)
    per_group = 4 * VALUE_COLUMNS_PER_THREAD * VALUE_SIMDGROUPS

    scores_tgs = ((selected + 15) // 16, b * hkv * s, rep // hpt)
    values_tgs = (d // per_group, b * h * s, 1)
    max_tg = max(*scores_tgs, *values_tgs)
    max_kv_elem_offset = ((b - 1) * hkv + (hkv - 1)) * cap * d + (cap - 1) * d + (d - 1)
    # Stock gather writes + reads K and V copies of shape [B, H_kv, S, selected, D] in bf16 (2 bytes).
    saved_gather_bytes_per_round = n_qsa_layers * b * hkv * s * selected * d * 2 * 2
    return {
        "batch_size": b,
        "heads": h,
        "kv_heads": hkv,
        "gqa_ratio": rep,
        "score_heads_per_thread": hpt,
        "rows": s,
        "capacity": cap,
        "selected_tokens": selected,
        "scores_tgs": scores_tgs,
        "values_tgs": values_tgs,
        "max_grid_dim_tgs": max_tg,
        "within_metal_grid_limit": max_tg <= MAX_METAL_GRID_TGS,
        "max_kv_element_offset": max_kv_elem_offset,
        "exceeds_int32_element_index": max_kv_elem_offset > (1 << 31) - 1,
        "uses_size_t_offsets": True,
        "saved_gather_bytes_per_round": saved_gather_bytes_per_round,
    }


# ---------------------------------------------------------------------------
# The proof at install.
# ---------------------------------------------------------------------------


def token_lists(position: int, rows: int, blocks: int, capacity: int, key) -> tuple[mx.array, mx.array]:
    """Token lists as the selector hands them over, for verify rows at ``position``.

    ``blocks`` selected blocks per row, drawn from the bank's complete blocks,
    some of them not yet visible to the row (those slots are invalid and point
    at token 0), then the row's tail of four tokens, visible up to the row's
    own position.
    """

    import numpy as np

    seed = int(mx.random.randint(0, 1 << 30, (1,), key=key).item())
    rng = np.random.default_rng(seed)
    idx = np.zeros((rows, blocks * RATIO + RATIO), dtype=np.int32)
    ok = np.zeros((rows, blocks * RATIO + RATIO), dtype=bool)
    for row in range(rows):
        qpos = position + row
        visible = (qpos + 1) // RATIO
        chosen = rng.choice(capacity // RATIO, size=blocks, replace=False)
        for slot, block in enumerate(chosen):
            valid = int(block) < visible
            for j in range(RATIO):
                ok[row, slot * RATIO + j] = valid
                idx[row, slot * RATIO + j] = int(block) * RATIO + j if valid else 0
        for j in range(RATIO):
            token = visible * RATIO + j
            valid = token <= qpos
            ok[row, blocks * RATIO + j] = valid
            idx[row, blocks * RATIO + j] = token if valid else 0
    return mx.array(idx), mx.array(ok)


def stock_attention(q, keys, bank_values, token_idx, token_ok, scale):
    from mtplx.models.qwen4_exp import _qsa_rows_gather_attention, _qsa_stock_rows_gather_kv

    return _qsa_rows_gather_attention(q, keys, bank_values, token_idx, token_ok, scale, _qsa_stock_rows_gather_kv)


def check(
    *,
    heads: int = 24,
    kv_heads: int = 2,
    dim: int = 256,
    blocks: int = 512,
    capacity: int = 4096,
    rows: int = 4,
    position: int = 3001,
    seed: int = 0,
    dtype=mx.bfloat16,
    compiled: bool = False,
    spread: float = 1.0,
    use_nax_split: Optional[bool] = None,
) -> Optional[str]:
    """One comparison against the stock function through the active serving dispatch."""

    keys_ = mx.random.split(mx.random.key(9100 + seed), 4)
    q = (mx.random.normal((1, heads, rows, dim), key=keys_[0]) * spread).astype(dtype)
    bank_k = mx.random.normal((1, kv_heads, capacity, dim), key=keys_[1]).astype(dtype)
    bank_v = (mx.random.normal((1, kv_heads, capacity, dim), key=keys_[2]) * spread).astype(dtype)
    token_idx, token_ok = token_lists(position, rows, blocks, capacity, keys_[3])
    scale = float(dim) ** -0.5
    if not geometry_served(q, bank_k, token_idx, RATIO):
        return f"geometry not served ({heads} heads, {kv_heads} K/V heads, {rows} rows, {dim} wide, {blocks} blocks)"

    def stock(q, k, v, idx, ok):
        return stock_attention(q, k, v, idx, ok, scale)

    def mine(q, k, v, idx, ok):
        return attention(q, k, v, idx, ok, scale, use_nax_split=use_nax_split)

    want = (mx.compile(stock) if compiled else stock)(q, bank_k, bank_v, token_idx, token_ok)
    got = (mx.compile(mine) if compiled else mine)(q, bank_k, bank_v, token_idx, token_ok)
    mx.eval(want, got)
    if tuple(want.shape) != tuple(got.shape):
        return f"shape {tuple(got.shape)} against {tuple(want.shape)}"
    if not launch_cuts.bits_equal(want, got):
        return (
            f"attention output differs ({rows} rows at position {position}, seed {seed}, "
            f"{'compiled' if compiled else 'eager'}, {dtype})"
        )
    return None


def _check_bf16_dot_rounding(*, use_nax_split: Optional[bool] = None) -> Optional[str]:
    """Verify BF16 dot-product rounding (256 vs 257 with scale 1/16, values 0 and 1 -> 0.5)."""

    import numpy as np

    heads, kv_heads, rows, dim, cap = 8, 2, 2, 256, 8
    q = mx.ones((1, heads, rows, dim), dtype=mx.bfloat16)
    k_np = np.zeros((1, kv_heads, cap, dim), dtype=np.float32)
    k_np[:, :, 0, :] = 1.0  # exact dot = 256
    k_np[:, :, 1, :] = 1.0
    k_np[:, :, 1, 0] = 2.0  # exact dot = 257 (rounds to 256 in BF16)
    v_np = np.zeros((1, kv_heads, cap, dim), dtype=np.float32)
    v_np[:, :, 1, :] = 1.0
    bank_k = mx.array(k_np).astype(mx.bfloat16)
    bank_v = mx.array(v_np).astype(mx.bfloat16)
    idx_np = np.zeros((rows, 2 * RATIO), dtype=np.int32)
    idx_np[:, 1] = 1
    ok_np = np.zeros((rows, 2 * RATIO), dtype=bool)
    ok_np[:, 0] = True
    ok_np[:, 1] = True
    token_idx = mx.array(idx_np)
    token_ok = mx.array(ok_np)
    scale = 1.0 / 16.0
    want = stock_attention(q, bank_k, bank_v, token_idx, token_ok, scale)
    got = attention(q, bank_k, bank_v, token_idx, token_ok, scale, use_nax_split=use_nax_split)
    mx.eval(want, got)
    if not launch_cuts.bits_equal(want, got):
        return "BF16 dot-rounding canary (256 vs 257, scale=1/16) differs from stock attention"
    return None


def _run_probe_cases(
    cases: tuple[dict[str, Any], ...],
    *,
    dtype: Any = mx.bfloat16,
    use_nax_split: Optional[bool] = None,
) -> Optional[str]:
    if dtype == mx.bfloat16:
        why = _check_bf16_dot_rounding(use_nax_split=use_nax_split)
        if why is not None:
            return why
    for case in cases:
        for compiled in (True, False):
            why = check(compiled=compiled, dtype=dtype, use_nax_split=use_nax_split, **case)
            if why is not None:
                return why
    return None


def _probe() -> Optional[str]:
    global _NAX_SPLIT_PROVED
    _NAX_SPLIT_PROVED = False
    _NAX_SPLIT_PROVED_DTYPES.clear()
    source, reason = _library_templates()
    if source is None:
        return reason
    cases = (
        # rows, position: every block visible; early (most blocks invalid); a partly visible tail
        dict(rows=4, position=4093 - 4, seed=0),
        dict(rows=4, position=1202, seed=1, spread=4.0),
        dict(rows=4, position=37, seed=2),
        dict(rows=2, position=2500, seed=3),
        dict(rows=7, position=3000, seed=4, spread=0.25),
    )
    from mtplx.kernels import gdn_conv_norm, qsa_nax_split_verify

    probe_dtypes = gdn_conv_norm.gdn_probe_dtypes()
    proved_dtypes: set[Any] = set()
    if qsa_nax_split_verify.available():
        for probe_dtype in probe_dtypes:
            try:
                split_why = _run_probe_cases(cases, dtype=probe_dtype, use_nax_split=True)
            except Exception as exc:
                split_why = f"{type(exc).__name__}: {exc}"
            if split_why is None:
                proved_dtypes.add(probe_dtype)
            else:
                key = (
                    "nax_split_not_bit_exact"
                    if probe_dtype == mx.bfloat16
                    else "nax_split_not_bit_exact_fp16"
                )
                _DECLINE_COUNTERS[key] = _DECLINE_COUNTERS.get(key, 0) + 1
                _LOG.warning(
                    "[mtplx] qsa_rows_attend declined split-K NAX verify for Class A %s (%s); "
                    "keeping exact 4-launch stock-rounding path",
                    probe_dtype,
                    split_why,
                )
        _NAX_SPLIT_PROVED_DTYPES.update(proved_dtypes)
        _NAX_SPLIT_PROVED = mx.bfloat16 in proved_dtypes
    for probe_dtype in probe_dtypes:
        if probe_dtype in proved_dtypes:
            continue
        why = _run_probe_cases(cases, dtype=probe_dtype, use_nax_split=False)
        if why is not None:
            return why
    return None


launch_cuts.register(
    CUT,
    "A",
    "rows-gather attention from the bank's own rows: no gathered K/V copies, heads share the key rows (7 launches to 4)",
    _probe,
)
