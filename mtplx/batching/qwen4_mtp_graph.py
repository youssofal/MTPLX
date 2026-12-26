"""Fixed-shape Qwen4 MTP graphs. Python runs here only when tracing a new shape."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import ArraysCache

from ..attention_context import attention_phase
from ..block_draft.runtime import _quantized_linear_call
from ..compile_state import compile_step, compile_trace, compiled_step_body
from ..engine.site import PagedPageOffsets, ReadPastItsRows, RowOffsets
from ..fast_sampling import apply_grammar_bitmask_gpu
from ..float32_operand import float32_operand
from ..kernels import gdn_batched_commit as gdn_commit
from ..kernels import qsa_pooled_row
from ..kernels.launch_cuts import traced_body
from ..kernels.qwen4_qproduct import group_round
from ..models import qwen4_exp as q4
from .penalties import penalise

_PAGED_SCATTER_MAX_TG = 256
_PAGED_FLAT_MAX_INDEX = 0x7FFFFFFF

_PAGED_SCATTER_INDICES_SOURCE = r"""
    const uint idx = thread_position_in_grid.x;
    if (idx >= (uint)(BATCH * H_KV * WIDTH)) {
        return;
    }
    const uint w = idx % (uint)WIDTH;
    const uint bh = idx / (uint)WIDTH;
    const uint h = bh % (uint)H_KV;
    const uint b = bh / (uint)H_KV;

    const int base_off = offsets[(size_t)b * (size_t)offsets_strides[0]];
    const int col = base_off + (int)w;
    const int lp = col / PAGE_SIZE;
    const int ip = col - lp * PAGE_SIZE;
    const int pid0 = write_pid_0[(size_t)b * (size_t)write_pid_0_strides[0]];
#if HAS_PID1
    const int base_lp = base_off / PAGE_SIZE;
    const int pid = (lp == base_lp) ? pid0 : write_pid_1[(size_t)b * (size_t)write_pid_1_strides[0]];
#else
    const int pid = pid0;
#endif

    kv_idx[(size_t)idx] = uint(((size_t)pid * (size_t)H_KV + (size_t)h) * (size_t)PAGE_SIZE + (size_t)ip);
    if (h == 0u) {
        raw_idx[(size_t)b * (size_t)WIDTH + (size_t)w] = uint((size_t)pid * (size_t)PAGE_SIZE + (size_t)ip);
        if (w == 0u) {
            const int blk = base_off / RATIO;
            const int bp = blk - (blk / BPP) * BPP;
            pool_idx[(size_t)b] = uint((size_t)pid0 * (size_t)BPP + (size_t)bp);
        }
    }
"""

_PAGED_POOLED_ROW_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.y;
    threadgroup T normed_row[D];
    const int pid = write_pid_0[(size_t)b * (size_t)write_pid_0_strides[0]];
    const int off = offsets[(size_t)b * (size_t)offsets_strides[0]];
    const int blk = off / RATIO;
    const int bp = blk - (blk / BPP) * BPP;
    const int start_in_page = bp * RATIO;
    const int start = blk * RATIO;
    const int page_cap = int(raw_pages_shape[1]);
    const int safe_start = max(0, min(start_in_page, max(0, page_cap - RATIO)));
    const size_t raw_p_off = (size_t)pid * (size_t)raw_pages_strides[0];
    const size_t raw_t_stride = (size_t)raw_pages_strides[1];
    const size_t raw_d_stride = (size_t)raw_pages_strides[2];
    const size_t gamma_stride = (size_t)gamma_strides[0];
    const size_t freq_stride = (size_t)inv_freq_strides[0];

    T cand[4];
    float squares = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const size_t d_off = (size_t)d * raw_d_stride;
#if POOL_SUM == 1
        float even = 0.0f;
        float odd = 0.0f;
        for (int r = 0; r < RATIO; r += 2) {
            even = float(raw_pages[raw_p_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + even;
            odd = float(raw_pages[raw_p_off + (size_t)(safe_start + r + 1) * raw_t_stride + d_off]) + odd;
        }
        const float sum = odd + even;
#else
        float sum = 0.0f;
        for (int r = 0; r < RATIO; ++r) {
            sum = float(raw_pages[raw_p_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + sum;
        }
#endif
        cand[i] = static_cast<T>(sum * MEAN_SCALE);
        const float f = float(cand[i]);
        squares += f * f;
    }
    const float first = simd_sum(squares);
    const float total = simd_sum(lane == 0 ? first : 0.0f);
    const float inv = metal::precise::rsqrt(metal::precise::divide(total, float(D)) + NORM_EPS);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const T unit = static_cast<T>(float(cand[i]) * inv);
        normed_row[d] = gamma[(size_t)d * gamma_stride] * unit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if POOL_DELTA
    const int pos_i = start + delta[(size_t)b * (size_t)delta_strides[0]];
#else
    const int pos_i = start;
#endif
    const float position = float(pos_i);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        T value = normed_row[d];
        if (d < 2u * HALF) {
            const uint j = d < HALF ? d : d - HALF;
            const float angle = position * inv_freq[(size_t)j * freq_stride];
#if POOL_AMP
            const float c = metal::precise::cos(angle) * amp[0];
            const float s = metal::precise::sin(angle) * amp[0];
#else
            const float c = metal::precise::cos(angle);
            const float s = metal::precise::sin(angle);
#endif
            const float a = float(normed_row[d]);
            const float b_val = d < HALF ? float(-normed_row[d + HALF]) : float(normed_row[j]);
#if POOL_ROTATION == 1
            const float rotated = metal::fma(a, c, b_val * s);
#elif POOL_ROTATION == 2
            const float rotated = metal::fma(b_val, s, a * c);
#else
            const float cos_part = a * c;
            const float sin_part = b_val * s;
            const float rotated = cos_part + sin_part;
#endif
            value = static_cast<T>(rotated);
        }
        row[(size_t)b * (size_t)D + (size_t)d] = value;
    }
"""


def _paged_scatter_indices_header(
    batch: int,
    h_kv: int,
    width: int,
    page_size: int,
    ratio: int,
    has_pid1: bool,
) -> tuple[str, int, int]:
    b, h, w, pg, r = int(batch), int(h_kv), int(width), int(page_size), int(ratio)
    bpp = pg // r
    total = b * h * w
    threads = min(_PAGED_SCATTER_MAX_TG, max(32, ((total + 31) // 32) * 32))
    grid_x = ((total + threads - 1) // threads) * threads
    header = (
        f"#define BATCH {b}\n"
        f"#define H_KV {h}\n"
        f"#define WIDTH {w}\n"
        f"#define PAGE_SIZE {pg}\n"
        f"#define RATIO {r}\n"
        f"#define BPP {bpp}\n"
        f"#define HAS_PID1 {1 if has_pid1 else 0}\n"
    )
    return header, grid_x, threads


@lru_cache(maxsize=64)
def _paged_scatter_indices_kernel(
    batch: int,
    h_kv: int,
    width: int,
    page_size: int,
    ratio: int,
    has_pid1: bool,
):
    header, grid_x, threads = _paged_scatter_indices_header(
        batch, h_kv, width, page_size, ratio, has_pid1
    )
    inputs = ["offsets", "write_pid_0", "write_pid_1"] if has_pid1 else ["offsets", "write_pid_0"]
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_paged_scatter_idx_b{batch}_h{h_kv}_w{width}_p{page_size}_r{ratio}_p1{int(has_pid1)}",
        input_names=inputs,
        output_names=["raw_idx", "pool_idx", "kv_idx"],
        header=header,
        source=_PAGED_SCATTER_INDICES_SOURCE,
        ensure_row_contiguous=False,
    )
    return kernel, (grid_x, 1, 1), (threads, 1, 1)


def paged_scatter_indices_standalone_metal(
    batch: int,
    h_kv: int,
    width: int,
    page_size: int,
    ratio: int,
    *,
    has_pid1: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    """Emit a standalone compilable ``.metal`` unit and ``(grid, tg)`` for paged scatter indices."""

    header, grid_x, threads = _paged_scatter_indices_header(
        batch, h_kv, width, page_size, ratio, has_pid1
    )
    params = [
        "    const device int* offsets [[buffer(0)]]",
        "    const constant size_t* offsets_strides [[buffer(1)]]",
        "    const device int* write_pid_0 [[buffer(2)]]",
        "    const constant size_t* write_pid_0_strides [[buffer(3)]]",
    ]
    slot = 4
    if has_pid1:
        params.append(f"    const device int* write_pid_1 [[buffer({slot})]]")
        params.append(f"    const constant size_t* write_pid_1_strides [[buffer({slot + 1})]]")
        slot += 2
    params.extend([
        f"    device uint* raw_idx [[buffer({slot})]]",
        f"    device uint* pool_idx [[buffer({slot + 1})]]",
        f"    device uint* kv_idx [[buffer({slot + 2})]]",
        "    uint3 thread_position_in_grid [[thread_position_in_grid]]",
    ])
    src = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + header
        + f"\nkernel void mtplx_paged_scatter_idx_b{batch}_h{h_kv}_w{width}_p{page_size}_r{ratio}_p1{int(has_pid1)}(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + _PAGED_SCATTER_INDICES_SOURCE
        + "\n}\n"
    )
    return src, (grid_x, 1, 1), (threads, 1, 1)


def _paged_pooled_row_header(
    head_dim: int,
    half: int,
    ratio: int,
    bpp: int,
    eps: float,
    amp: bool,
    has_delta: bool,
    sum_spelling: int,
    rotation: int,
) -> str:
    return (
        f"#define D {int(head_dim)}u\n"
        f"#define HALF {int(half)}u\n"
        f"#define RATIO {int(ratio)}\n"
        f"#define BPP {int(bpp)}\n"
        f"#define MEAN_SCALE {1.0 / int(ratio)!r}f\n"
        f"#define NORM_EPS {float(np.float32(eps))!r}f\n"
        f"#define POOL_AMP {1 if amp else 0}\n"
        f"#define POOL_DELTA {1 if has_delta else 0}\n"
        f"#define POOL_SUM {int(sum_spelling)}\n"
        f"#define POOL_ROTATION {int(rotation)}\n"
    )


@lru_cache(maxsize=64)
def _paged_pooled_row_kernel(
    dtype_name: str,
    head_dim: int,
    half: int,
    ratio: int,
    bpp: int,
    eps: float,
    amp: bool,
    has_delta: bool,
    sum_spelling: int,
    rotation: int,
):
    header = _paged_pooled_row_header(
        head_dim, half, ratio, bpp, eps, amp, has_delta, sum_spelling, rotation
    )
    inputs = ["raw_pages", "write_pid_0", "offsets", "gamma", "inv_freq"]
    if has_delta:
        inputs.append("delta")
    if amp:
        inputs.append("amp")
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_paged_pooled_row_{dtype_name}_d{head_dim}_h{half}_r{ratio}_bpp{bpp}"
            f"_s{sum_spelling}_o{rotation}{'_d' if has_delta else ''}{'_amp' if amp else ''}"
        ),
        input_names=inputs,
        output_names=["row"],
        header=header,
        source=_PAGED_POOLED_ROW_SOURCE,
        ensure_row_contiguous=False,
    )


def paged_pooled_row_standalone_metal(
    dtype: mx.Dtype,
    *,
    head_dim: int = 128,
    half: int = 32,
    ratio: int = 4,
    bpp: int = 64,
    eps: float = 1e-6,
    amp: bool = False,
    has_delta: bool = False,
    sum_spelling: int = 0,
    rotation: int = 0,
) -> tuple[str, tuple[int, int, int]]:
    """Emit a standalone compilable ``.metal`` unit and threadgroup tuple for paged pooled row."""

    dt = "bfloat" if dtype == mx.bfloat16 else "half"
    header = _paged_pooled_row_header(
        head_dim, half, ratio, bpp, eps, amp, has_delta, sum_spelling, rotation
    )
    params = [
        f"    const device {dt}* raw_pages [[buffer(0)]]",
        "    const constant int* raw_pages_shape [[buffer(1)]]",
        "    const constant size_t* raw_pages_strides [[buffer(2)]]",
        "    const device int* write_pid_0 [[buffer(3)]]",
        "    const constant size_t* write_pid_0_strides [[buffer(4)]]",
        "    const device int* offsets [[buffer(5)]]",
        "    const constant size_t* offsets_strides [[buffer(6)]]",
        f"    const device {dt}* gamma [[buffer(7)]]",
        "    const constant size_t* gamma_strides [[buffer(8)]]",
        "    const device float* inv_freq [[buffer(9)]]",
        "    const constant size_t* inv_freq_strides [[buffer(10)]]",
    ]
    slot = 11
    if has_delta:
        params.append(f"    const device int* delta [[buffer({slot})]]")
        params.append(f"    const constant size_t* delta_strides [[buffer({slot + 1})]]")
        slot += 2
    if amp:
        params.append(f"    const device float* amp [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    device {dt}* row [[buffer({slot})]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
    ])
    src = (
        "#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n"
        f"using T = {dt};\n"
        + header
        + f"\nkernel void mtplx_paged_pooled_row_{dt}_d{head_dim}_h{half}_r{ratio}_bpp{bpp}(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + _PAGED_POOLED_ROW_SOURCE
        + "\n}\n"
    )
    return src, (32, 1, 1)


def _paged_pooled_row_serves(indexer, pooled_pages: mx.array, raw_pages: mx.array, batch_size: int, ratio: int, bpp: int) -> bool:
    """True when ``_paged_pooled_row_kernel`` matches the proven GPU spelling for this indexer."""

    if not (mx.default_device() == mx.gpu and mx.metal.is_available() and qsa_pooled_row.switched_on()):
        return False
    state = qsa_pooled_row._STATE
    if not state.get("batched_installed") or state.get("batched_spelling") is None:
        return False
    if raw_pages.ndim != 3 or pooled_pages.ndim != 3:
        return False
    if not (1 <= int(batch_size) <= qsa_pooled_row.MAX_BATCH):
        return False
    if pooled_pages.dtype != raw_pages.dtype or raw_pages.dtype not in (mx.bfloat16, mx.float16):
        return False
    if int(raw_pages.shape[1]) < int(ratio) or int(raw_pages.shape[1]) != int(bpp) * int(ratio):
        return False
    return qsa_pooled_row._geometry(indexer, pooled_pages.dtype) == state.get("geometry")


class _GraphCache(q4.BatchedQSACache):
    """Bank capacities are static. Positions and image shifts are graph inputs."""

    def __init__(self, arrays, offsets, delta, blocks, ratio, *, arange=None):
        self.keys, self.values, self.raw_keys, self.pooled = arrays
        self.batch_size = offsets.size
        self.ratio = ratio
        self.compiled_offsets = mx.contiguous(offsets)
        self.rope_delta = delta
        self.compiled_blocks = blocks
        # MLX emits a launch for each arange. Share only the short integer
        # ranges within this trace. Live offsets and image shifts stay per row.
        self.arange = arange or lru_cache(None)(mx.arange)
        self.rows = self.arange(offsets.size)

    def write_raw_batched(self, raw):
        col = self.compiled_offsets[:, None] + self.arange(raw.shape[1])
        self.raw_keys[self.rows[:, None], col] = raw

    def compiled_pool(self, indexer, width):
        # width <= ratio: at most one block per row is completed, including
        # when a rejected suffix has left invalid bytes beyond the frontier.
        r = self.ratio
        block = self.compiled_offsets // r
        shifted = self.rope_delta is not None and indexer._mrope_axes is not None and q4.vision_qsa_enabled()
        if (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and int(width) <= r
            and qsa_pooled_row.serves_batched(indexer, self.pooled, self.raw_keys)
        ):
            pooled_row = qsa_pooled_row.pooled_row_batched(
                self.raw_keys,
                block,
                self.rope_delta if shifted else None,
                indexer.k_layernorm.weight,
                indexer._inv_freq,
                ratio=r,
                eps=float(indexer.k_layernorm.eps),
                amplitude=float(indexer._rope_attention_scaling),
            )
            qsa_pooled_row.note_engaged("batched fixed bank")
            self.pooled[self.rows, block] = pooled_row
            return self.pooled
        start = block * r
        raw = self.raw_keys[self.rows[:, None], start[:, None] + self.arange(r)]
        avg = raw.astype(mx.float32).mean(axis=1, keepdims=True).astype(raw.dtype)
        pos = start + self.rope_delta if shifted else start
        pooled = q4._apply_partial_rope_batched(
            indexer.k_layernorm(avg), pos[:, None], indexer._inv_freq,
            indexer._rope_attention_scaling,
        )
        # The destination is always just past the valid prefix. An incomplete
        # block is masked by logical length and overwritten before its first read.
        self.pooled[self.rows, block] = pooled[:, 0, :]
        return self.pooled

    def update_kv_batched(self, k, v):
        width = k.shape[2]
        col = self.compiled_offsets[:, None, None] + self.arange(width)
        idx = self.rows[:, None, None], self.arange(k.shape[1])[None, :, None], col
        self.keys[idx] = k
        self.values[idx] = v
        self.compiled_offsets = self.compiled_offsets + width
        return self.keys, self.values

    def leaves(self):
        return self.keys, self.values, self.raw_keys, self.pooled


class _PagedGraphCache(q4.BatchedQSACache):
    """Compiled graph view over a ``PagedBatchedQSACache`` pool.

    Scatters newly written K/V/raw/pooled tokens strictly into host-verified
    private writable tail pages ``(write_pid_0, write_pid_1)`` while keeping
    immutable COW prefix pages read-only. Reads go through the existing batched
    Metal ``paged_pooled_block_scores`` and ``paged_batched_attention`` kernels.
    """

    is_paged = True

    def __init__(
        self,
        arrays,
        offsets,
        delta,
        blocks,
        ratio,
        *,
        page_size,
        page_table=None,
        write_pid_0=None,
        write_pid_1=None,
        dense_cap=None,
        arange=None,
        shared_next_offsets=None,
    ):
        self.k_pages, self.v_pages, self.raw_pages, self.pooled_pages = arrays
        self.batch_size = offsets.size
        self.ratio = int(ratio)
        self.page_size = int(page_size)
        self.bpp = self.page_size // self.ratio
        self.compiled_offsets = mx.contiguous(offsets)
        self.rope_delta = delta
        self.compiled_blocks = blocks
        self.page_table = page_table
        self.write_pid_0 = write_pid_0
        self.write_pid_1 = write_pid_1
        self.compiled_kv_cap = int(dense_cap) if dense_cap is not None else None
        self.arange = arange or lru_cache(None)(mx.arange)
        self.rows = self.arange(offsets.size)
        self._shared_next_offsets = shared_next_offsets
        self._writes_done = 0
        self._cached_scatter = None
        self._window = None

    def bind_paged_inputs(self, page_table, write_pid_0, write_pid_1=None, window=None):
        """``window``: the first row the two pages were picked for, when this cache writes
        that window in several steps or starts past its first row (the draft head)."""

        self.page_table = page_table
        self.write_pid_0 = write_pid_0
        self.write_pid_1 = write_pid_1
        self._cached_scatter = None
        self._window = None if window is None else (window // self.page_size, write_pid_0, write_pid_1)
        self._turn_page()
        if self.compiled_kv_cap is None:
            self.compiled_kv_cap = int(page_table.shape[1]) * self.page_size

    def _turn_page(self):
        """Name the page of the next row first: a step may start on the window's second page."""

        if self._window is not None:
            page, first, second = self._window
            self.write_pid_0 = mx.where(self.compiled_offsets // self.page_size == page, first, second)

    def page_table_array(self):
        return self.page_table

    def _can_use_flat_scatter(self) -> bool:
        if (
            self.k_pages is None
            or self.v_pages is None
            or self.raw_pages is None
            or self.pooled_pages is None
        ):
            return False
        pool_cap = int(self.k_pages.shape[0])
        h_kv = int(self.k_pages.shape[1])
        return (
            pool_cap > 0
            and h_kv > 0
            and self.page_size > 0
            and (pool_cap * h_kv * self.page_size) <= _PAGED_FLAT_MAX_INDEX
        )

    def _scatter_indices(self, width: int):
        """Compute & cache flat uint32 scatter indices ``(raw_idx, pool_idx, kv_idx)`` once per layer."""

        w = int(width)
        cached = self._cached_scatter
        if cached is not None and cached[0] == w:
            return cached[1], cached[2], cached[3]
        h_kv = int(self.k_pages.shape[1])
        has_pid1 = w > 1 and self.write_pid_1 is not None
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            kern, grid, tg = _paged_scatter_indices_kernel(
                int(self.batch_size), h_kv, w, self.page_size, self.ratio, has_pid1
            )
            offs_i32 = (
                self.compiled_offsets
                if self.compiled_offsets.dtype == mx.int32
                else self.compiled_offsets.astype(mx.int32)
            )
            p0_i32 = (
                self.write_pid_0
                if self.write_pid_0.dtype == mx.int32
                else self.write_pid_0.astype(mx.int32)
            )
            inputs = [offs_i32, p0_i32]
            if has_pid1:
                p1_i32 = (
                    self.write_pid_1
                    if self.write_pid_1.dtype == mx.int32
                    else self.write_pid_1.astype(mx.int32)
                )
                inputs.append(p1_i32)
            raw_idx, pool_idx, kv_idx = kern(
                inputs=inputs,
                grid=grid,
                threadgroup=tg,
                output_shapes=[
                    (int(self.batch_size) * w,),
                    (int(self.batch_size),),
                    (int(self.batch_size) * h_kv * w,),
                ],
                output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
            )
        else:
            pg = self.page_size
            col = self.compiled_offsets[:, None] + self.arange(w)[None, :]
            lp = col // pg
            ip = col - lp * pg
            if not has_pid1:
                pids = self.write_pid_0[:, None]
            else:
                base_lp = self.compiled_offsets // pg
                pids = mx.where(
                    lp == base_lp[:, None], self.write_pid_0[:, None], self.write_pid_1[:, None]
                )
            pids_u = pids.astype(mx.uint32)
            ip_u = ip.astype(mx.uint32)
            pg_u = mx.array(pg, dtype=mx.uint32)
            bpp_u = mx.array(self.bpp, dtype=mx.uint32)
            h_kv_u = mx.array(h_kv, dtype=mx.uint32)
            raw_idx = (pids_u * pg_u + ip_u).reshape(-1)
            blk = self.compiled_offsets // self.ratio
            bp = blk - (blk // self.bpp) * self.bpp
            pool_idx = self.write_pid_0.astype(mx.uint32) * bpp_u + bp.astype(mx.uint32)
            h_u = self.arange(h_kv).astype(mx.uint32)[None, :, None]
            kv_idx = ((pids_u[:, None, :] * h_kv_u + h_u) * pg_u + ip_u[:, None, :]).reshape(-1)
        self._cached_scatter = (w, raw_idx, pool_idx, kv_idx)
        return raw_idx, pool_idx, kv_idx

    def _write_locs(self, width):
        pg = self.page_size
        col = self.compiled_offsets[:, None] + self.arange(width)[None, :]
        lp = col // pg
        ip = col - lp * pg
        if width == 1 or self.write_pid_1 is None:
            return self.write_pid_0[:, None], ip
        base_lp = self.compiled_offsets // pg
        pids = mx.where(lp == base_lp[:, None], self.write_pid_0[:, None], self.write_pid_1[:, None])
        return pids, ip

    def write_raw_batched(self, raw):
        width = int(raw.shape[1])
        if self._writes_done:
            # A draft's next row: the last one's block key reads this bank first. Left to the end,
            # it would keep the bank of that row alive, and the whole bank would be copied.
            raw = mx.depends(raw, [self.pooled_pages])
        if self._can_use_flat_scatter():
            raw_idx, _, _ = self._scatter_indices(width)
            d_idx = int(self.raw_pages.shape[-1])
            flat = self.raw_pages.reshape(-1, d_idx)
            flat[raw_idx] = raw.reshape(-1, d_idx)
            self.raw_pages = flat.reshape(self.raw_pages.shape)
            return
        pids, ip = self._write_locs(width)
        self.raw_pages[pids, ip, :] = raw

    def compiled_pool(self, indexer, width):
        r = self.ratio
        bpp = self.bpp
        shifted = (
            self.rope_delta is not None
            and indexer._mrope_axes is not None
            and q4.vision_qsa_enabled()
        )
        if int(width) <= r and _paged_pooled_row_serves(
            indexer, self.pooled_pages, self.raw_pages, self.batch_size, r, bpp
        ):
            head_dim = int(self.raw_pages.shape[-1])
            inv_freq = indexer._inv_freq
            half = int(inv_freq.shape[-1])
            freqs = inv_freq.astype(mx.float32) if inv_freq.dtype != mx.float32 else inv_freq
            amp_val = float(indexer._rope_attention_scaling)
            has_amp = amp_val != 1.0
            spelling = qsa_pooled_row._STATE["batched_spelling"] or (0, 0)
            kern = _paged_pooled_row_kernel(
                str(self.raw_pages.dtype).split(".")[-1],
                head_dim,
                half,
                r,
                bpp,
                float(indexer.k_layernorm.eps),
                has_amp,
                shifted,
                int(spelling[0]),
                int(spelling[1]),
            )
            p0_i32 = (
                self.write_pid_0
                if self.write_pid_0.dtype == mx.int32
                else self.write_pid_0.astype(mx.int32)
            )
            offs_i32 = (
                self.compiled_offsets
                if self.compiled_offsets.dtype == mx.int32
                else self.compiled_offsets.astype(mx.int32)
            )
            inputs = [self.raw_pages, p0_i32, offs_i32, indexer.k_layernorm.weight, freqs]
            if shifted:
                delta_arr = (
                    self.rope_delta
                    if self.rope_delta.dtype == mx.int32
                    else self.rope_delta.astype(mx.int32)
                )
                inputs.append(delta_arr)
            if has_amp:
                inputs.append(float32_operand(amp_val))
            (pooled_row,) = kern(
                inputs=inputs,
                template=[("T", self.raw_pages.dtype)],
                grid=(32, int(self.batch_size), 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(int(self.batch_size), head_dim)],
                output_dtypes=[self.raw_pages.dtype],
            )
            qsa_pooled_row.note_engaged("batched paged bank")
            if self._can_use_flat_scatter():
                pool_idx = (
                    self._cached_scatter[2]
                    if self._cached_scatter is not None
                    else self._scatter_indices(int(width))[1]
                )
                flat = self.pooled_pages.reshape(-1, head_dim)
                flat[pool_idx] = pooled_row
                self.pooled_pages = flat.reshape(self.pooled_pages.shape)
                return self.pooled_pages
            block = self.compiled_offsets // r
            bp = block - (block // bpp) * bpp
            self.pooled_pages[self.write_pid_0, bp, :] = pooled_row
            return self.pooled_pages

        block = self.compiled_offsets // r
        bp = block - (block // bpp) * bpp
        start_in_page = bp * r
        raw = self.raw_pages[
            self.write_pid_0[:, None],
            start_in_page[:, None] + self.arange(r)[None, :],
            :,
        ]
        avg = raw.astype(mx.float32).mean(axis=1, keepdims=True).astype(raw.dtype)
        start = block * r
        pos = start + self.rope_delta if shifted else start
        pooled = q4._apply_partial_rope_batched(
            indexer.k_layernorm(avg),
            pos[:, None],
            indexer._inv_freq,
            indexer._rope_attention_scaling,
        )
        if self._can_use_flat_scatter():
            pool_idx = (
                self._cached_scatter[2]
                if self._cached_scatter is not None
                else self._scatter_indices(int(width))[1]
            )
            d_idx = int(self.pooled_pages.shape[-1])
            flat = self.pooled_pages.reshape(-1, d_idx)
            flat[pool_idx] = pooled[:, 0, :]
            self.pooled_pages = flat.reshape(self.pooled_pages.shape)
            return self.pooled_pages
        self.pooled_pages[self.write_pid_0, bp, :] = pooled[:, 0, :]
        return self.pooled_pages

    def update_kv_batched(self, k, v):
        width = int(k.shape[2])
        if self._can_use_flat_scatter():
            _, _, kv_idx = self._scatter_indices(width)
            d_k = int(self.k_pages.shape[-1])
            d_v = int(self.v_pages.shape[-1])
            flat_k = self.k_pages.reshape(-1, d_k)
            flat_k[kv_idx] = k.reshape(-1, d_k)
            self.k_pages = flat_k.reshape(self.k_pages.shape)
            flat_v = self.v_pages.reshape(-1, d_v)
            flat_v[kv_idx] = v.reshape(-1, d_v)
            self.v_pages = flat_v.reshape(self.v_pages.shape)
        else:
            pids, ip = self._write_locs(width)
            h_idx = self.arange(int(k.shape[1]))[None, :, None]
            self.k_pages[pids[:, None, :], h_idx, ip[:, None, :], :] = k
            self.v_pages[pids[:, None, :], h_idx, ip[:, None, :], :] = v
        if self._shared_next_offsets is not None and self._writes_done == 0:
            nxt = self._shared_next_offsets.get(width)
            if nxt is None:
                nxt = self.compiled_offsets + width
                self._shared_next_offsets[width] = nxt
            self.compiled_offsets = nxt
        else:
            self.compiled_offsets = self.compiled_offsets + width
        self._writes_done += 1
        self._cached_scatter = None
        self._turn_page()
        return self.k_pages, self.v_pages

    def materialize_dense_kv(self, t_max):
        t_n = max(1, int(t_max))
        t_arr = self.arange(t_n)
        lp = t_arr // self.page_size
        ip = t_arr - lp * self.page_size
        pids = self.page_table[:, lp]
        h_idx = self.arange(int(self.k_pages.shape[1]))[None, :, None]
        return (
            self.k_pages[pids[:, None, :], h_idx, ip[None, None, :], :],
            self.v_pages[pids[:, None, :], h_idx, ip[None, None, :], :],
        )

    def materialize_pooled_cpu(self, max_nb):
        nb = max(1, int(max_nb))
        blk = self.arange(nb)
        lp = blk // self.bpp
        bp = blk - lp * self.bpp
        pids = self.page_table[:, lp]
        return self.pooled_pages[pids, bp[None, :], :]

    def leaves(self):
        return self.k_pages, self.v_pages, self.raw_pages, self.pooled_pages


def _tail(before, rows, keeps):
    """Last history-length rows through the per-slot kept prefix."""
    idx = keeps[:, None] + mx.arange(before.shape[1])
    stream = mx.concatenate([before, rows], axis=1)
    return mx.contiguous(stream[mx.arange(keeps.size)[:, None], idx])


def _commit_recurrent(layer, pre, cache, keeps, ids):
    qkv, q, k, v, a, b = cache._mtplx_verify_rows
    gdn = layer.linear_attn
    n = gdn.conv_kernel_size - 1
    if q4._gdn_batched_commit_enabled() and gdn_commit.gdn_batched_commit_supported(
        k, v, a, b, qkv, ssm_dtype=cache[1].dtype, n_keep=n
    ):
        conv, state = gdn_commit.gdn_batched_commit(
            k, v, a, b, gdn.A_log, gdn.dt_bias, qkv, pre[0], pre[1], keeps,
            conv_post=cache[0], ssm_post=cache[1], n_keep=n,
        )
    else:
        # Portable masked recurrence, with the same pre-state and captured rows.
        from mlx_lm.models.gated_delta import gated_delta_update

        conv = _tail(pre[0], qkv, keeps)
        mask = mx.arange(ids.shape[1])[None, :] < keeps[:, None]
        _, state = gated_delta_update(q, k, v, a, b, gdn.A_log, gdn.dt_bias, pre[1], mask)
        state = mx.where((keeps == ids.shape[1])[:, None, None, None], cache[1], state)
    if len(pre) == 2:
        return conv, state
    # PLE's convolution stores the last nine inputs, so the entire verified
    # window is available without recomputing an embedding or reading the SSD.
    ple = _tail(pre[2], cache[2][:, -ids.shape[1]:], keeps)
    history = _tail(pre[3], ids.astype(pre[3].dtype), keeps)
    return conv, state, ple, history


def _decide(ids, raw, final, meta):
    """Apply each slot's stop and budget in emission order, before cache commit."""
    width = ids.shape[1]
    col = mx.arange(width, dtype=mx.int32)
    budget = meta[:, 0]
    active_lane = budget > 0
    prior = meta[:, 1]
    shifted = mx.where(col[None, :] < raw[:, None],
                       mx.concatenate([ids[:, 1:], final[:, None]], axis=1), final[:, None])
    tokens = mx.where(prior[:, None] != 0, shifted, ids)
    eos = mx.any(tokens[:, :, None] == meta[:, None, 2:], axis=-1)
    limit = mx.minimum(mx.maximum(budget, 0), raw + 1)
    active = (col[None, :] < limit[:, None]) & ~eos
    count = mx.sum(mx.cumprod(active.astype(mx.int32), axis=1), axis=1).astype(mx.int32)
    keep = 1 + mx.minimum(raw, mx.maximum(count + prior - 1, 0))
    reason = mx.where(count < limit, 1, mx.where(count == budget, 2, 0))
    # Inactive padded lanes (budget <= 0): offset_delta=0, emitted=0, status=-1.
    zero = mx.array(0, dtype=mx.int32)
    neg1 = mx.array(-1, dtype=mx.int32)
    raw_out = mx.where(active_lane, raw, zero)
    keep_out = mx.where(active_lane, keep, zero)
    count_out = mx.where(active_lane, count, zero)
    reason_out = mx.where(active_lane, reason, neg1)
    final_out = mx.where(active_lane, final, neg1)
    header = mx.stack([raw_out, keep_out, count_out, reason_out, final_out], axis=1)
    emitted = mx.where(active_lane[:, None] & (col[None, :] < count_out[:, None]), tokens, -1)
    return keep_out, mx.contiguous(mx.concatenate([header, emitted], axis=1))


@lru_cache(maxsize=1)
def _packet_kernel():
    # One lane per stream (up to 64 lanes). Guard b >= N for non-multiple-of-32 grids.
    return mx.fast.metal_kernel(
        name="mtplx_qwen4_batch_packet",
        input_names=["cursor", "ids", "accepted", "sampled", "meta"],
        output_names=["keeps", "packet", "positions"],
        source=r"""
            const int b = int(thread_position_in_grid.x);
            if (b >= N) return;
            const int p = b * (W + 5);
            const int budget = meta[b * COLS], prior = meta[b * COLS + 1];
            if (budget <= 0) {
                keeps[b] = 0;
                packet[p] = 0;
                packet[p + 1] = 0;
                packet[p + 2] = 0;
                packet[p + 3] = -1;
                packet[p + 4] = -1;
                for (int j = 0; j < W; ++j) packet[p + 5 + j] = -1;
                positions[4 * b] = 0;
                positions[4 * b + 1] = cursor[4 * b + 1];
                positions[4 * b + 2] = cursor[4 * b + 2];
                positions[4 * b + 3] = cursor[4 * b + 3];
                return;
            }
            const int raw = accepted[b], limit = min(budget, raw + 1);
            int count = 0;
            for (int j = 0; j < W; ++j) {
                int token = -1;
                if (j == count && j < limit) {
                    token = prior && j == raw ? sampled[b] : ids[b * W + j + prior];
                    for (int i = 2; i < COLS; ++i)
                        if (token == meta[b * COLS + i]) token = -1;
                    if (token >= 0) ++count;
                }
                packet[p + 5 + j] = token;
            }
            const int keep = 1 + min(raw, max(0, count + prior - 1));
            keeps[b] = keep;
            packet[p] = raw;
            packet[p + 1] = keep;
            packet[p + 2] = count;
            packet[p + 3] = count < limit ? 1 : (count == budget ? 2 : 0);
            packet[p + 4] = sampled[b];
            positions[4 * b] = sampled[b];
            positions[4 * b + 1] = cursor[4 * b + 1] + keep;
            positions[4 * b + 2] = cursor[4 * b + 2] + (W == 1 ? 0 : keep);
            positions[4 * b + 3] = cursor[4 * b + 3];
        """,
    )


def _commit_packet(cursor, ids, raw, final, meta):
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        n, width = ids.shape
        return _packet_kernel()(
            inputs=[cursor, ids, raw, final, meta],
            template=[("N", n), ("W", width), ("COLS", meta.shape[1])],
            grid=(n, 1, 1), threadgroup=(min(n, 32), 1, 1),
            output_shapes=[(n,), (n, width + 5), (n, 4)],
            output_dtypes=[mx.int32] * 3,
        )
    keep, packet = _decide(ids, raw, final, meta)
    active_lane = meta[:, 0] > 0
    next_tok = mx.where(active_lane, final, mx.array(0, dtype=mx.int32))
    draft_keep = mx.zeros_like(keep) if ids.shape[1] == 1 else keep
    positions = mx.concatenate(
        [
            next_tok[:, None],
            (cursor[:, 1] + keep)[:, None],
            (cursor[:, 2] + draft_keep)[:, None],
            cursor[:, 3:],
        ],
        axis=1,
    )
    return keep, packet, positions


class RoundGraph:
    """One model, width, sampler grouping and attention bucket. No live slots captured."""

    def __init__(
        self,
        lm,
        depth,
        samplers,
        target_blocks,
        draft_blocks,
        *,
        paged_page_size=None,
        paged_dense_cap=None,
        short_head=None,
        draft_dense_cap=None,
    ):
        from ..server.openai import _qwen4_sampler_key

        self.lm = lm
        self.short_head = short_head  # (projection, token ids) of the likely words, or None: drafts read the whole head
        self.depth = depth
        self.samplers = samplers
        self.blocks = target_blocks
        self.draft_blocks = draft_blocks
        self.ratio = lm.model.args.indexer_compress_ratio
        self.paged_page_size = int(paged_page_size) if paged_page_size is not None else None
        self.paged_dense_cap = int(paged_dense_cap) if paged_dense_cap is not None else None
        # Set when the draft head's context is on pages too (None: one rectangle).
        self.draft_dense_cap = int(draft_dense_cap) if draft_dense_cap is not None else None
        # Split graphs hand only the sampled support, never full draft logits,
        # through the SSD boundary. The target reuses the server's exact laws.
        self.keys = tuple(_qwen4_sampler_key(s) for s in samplers)
        self.groups = tuple(
            (key, 2 if 0 < key[2] <= 256 and key[2] < lm.args.vocab_size else 1)
            for key in dict.fromkeys(self.keys) if not key[0]
        )

    def _unpack_target(self, flat, cursor, arange, *, include_before, write_pid_count):
        target, before, qsa_entries = [], [], []
        shared_offsets = mx.contiguous(cursor[:, 1])
        shared_next_offsets: dict[int, mx.array] = {}
        for layer in self.lm.model.layers:
            if layer.is_linear:
                state = tuple(next(flat) for _ in range(4 if "ple" in layer else 2))
                entry = ArraysCache(size=len(state))
                entry.cache = list(state)
                if include_before:
                    before.append(state)
            else:
                leaves = tuple(next(flat) for _ in range(4))
                if self.paged_page_size is not None:
                    entry = _PagedGraphCache(
                        leaves,
                        shared_offsets,
                        cursor[:, 3],
                        self.blocks,
                        self.ratio,
                        page_size=self.paged_page_size,
                        dense_cap=self.paged_dense_cap,
                        arange=arange,
                        shared_next_offsets=shared_next_offsets,
                    )
                    qsa_entries.append(entry)
                else:
                    entry = _GraphCache(
                        leaves,
                        shared_offsets,
                        cursor[:, 3],
                        self.blocks,
                        self.ratio,
                        arange=arange,
                    )
                if include_before:
                    before.append(None)
            target.append(entry)
        if self.paged_page_size is not None:
            for entry in qsa_entries:
                pt = next(flat)
                w0 = next(flat)
                w1 = next(flat) if write_pid_count > 1 else None
                entry.bind_paged_inputs(pt, w0, w1)
        return target, before

    def _scores(self, logits, ids, draws):
        """What the target chooses by: its logits, under the penalties that came behind the draws."""
        tables = draws[:, :, self.depth + 1:]
        return penalise(logits, ids, tables) if tables.shape[2] else logits

    def ar(self, cursor, meta, draws, *rest, aux=None):
        """Native compiled AR step (W=1, depth=0): skips draft, history, and GDN rollback."""
        from ..server.openai import _gpu_batched_sample_tokens

        arange = lru_cache(None)(mx.arange)
        flat = iter(rest)
        target, _ = self._unpack_target(flat, cursor, arange, include_before=False, write_pid_count=1)
        ids = mx.contiguous(cursor[:, :1])
        with attention_phase("decode"), q4.compiled_verify_ple_scope(aux):
            try:
                logits, wide = self.lm(ids, cache=target, return_hidden=True)
            finally:
                self.lm.model._last_widened = None
        scores = self._scores(logits, ids, draws)[:, 0, :]
        for allowed in flat:  # behind everything else: the tokens each stream's grammar allows
            scores = apply_grammar_bitmask_gpu(scores, allowed)
        final, _, _ = _gpu_batched_sample_tokens(scores, self.samplers, draws[:, 2, 0])
        raw = mx.zeros((ids.shape[0],), dtype=mx.int32)
        _, packet, positions = _commit_packet(cursor, ids, raw, final, meta)
        nxt = mx.contiguous(wide[:, :1, :])
        out = [packet, positions, nxt, logits]
        for layer, cache in zip(self.lm.model.layers, target):
            if layer.is_linear:
                out.extend(mx.contiguous(leaf) for leaf in cache.cache)
            else:
                out.extend(cache.leaves())
        return tuple(out)

    def _head_cache(self, leaves, offsets, window, pages, arange=None):
        """The draft head's context: ``offsets`` is the next row, ``window`` the round's first."""

        if self.draft_dense_cap is None:
            return _GraphCache(leaves, offsets, None, self.draft_blocks, self.ratio, arange=arange)
        cache = _PagedGraphCache(
            leaves, offsets, None, self.draft_blocks, self.ratio,
            page_size=self.paged_page_size, dense_cap=self.draft_dense_cap, arange=arange,
        )
        cache.bind_paged_inputs(*pages, window=window)
        return cache

    def draft(self, cursor, hidden, draws, *banks):
        from ..server.openai import _gpu_batched_sample_tokens

        cache = self._head_cache(banks[:4], cursor[:, 2], cursor[:, 2], banks[4:])
        ids, supports = [cursor[:, 0]], []
        with attention_phase("decode"):
            for i in range(self.depth):
                embed = self.lm.model.embed_tokens(ids[-1][:, None])
                hidden = self.lm.mtp.fuse_and_run(hidden, embed, [cache])
                mixed = self.lm.mtp.hyper_connection_mixer(hidden)
                if self.short_head is None:
                    logits, words = self.lm._head_logits(mixed), None
                else:
                    head, words = self.short_head
                    logits = _quantized_linear_call(head, mixed)
                token, _, distributions = _gpu_batched_sample_tokens(
                    logits[:, 0, :], self.samplers, draws[:, 0, i], return_dists=True,
                )
                ids.append(token if words is None else words[token])
                for key, _ in self.groups:
                    near, *mass = distributions[key][2:]
                    supports.extend((near if words is None else words[near], *mass))
        return mx.stack(ids, axis=1), *supports, *cache.leaves()

    def _history(self, cache, hidden, ids):
        # The one-layer MTP head only needs the KV/index writes for history.
        # Rows come from target hidden states. Logical lengths hide unused rows.
        mtp = self.lm.mtp
        layer = mtp.layers[0]
        h = mtp._prepare_inputs_eager(hidden, self.lm.model.embed_tokens(ids))
        mixed, _, _ = layer.attn_hyper_connection(h)
        token = q4._QSA_HISTORY_ONLY.set(True)
        try:
            with attention_phase("decode"):
                layer.self_attn(mixed, cache)
        finally:
            q4._QSA_HISTORY_ONLY.reset(token)

    def _copy_supports(self, ids):
        # Dense verification already has the proposed ids. A point mass
        # needs no [batch, depth, vocabulary] probability array.
        for key, n in self.groups:
            if n == 1:
                yield key, ("point",)
                continue
            rows = [i for i, k in enumerate(self.keys) if k == key]
            tok = ids if len(rows) == len(self.keys) else ids[mx.array(rows)]
            yield key, ("sparse", None, tok, mx.ones(tok.shape, dtype=mx.float32))

    def verify(self, cursor, meta, draws, ids, *rest, aux=None, prior=None):
        from ..server.openai import _gpu_batched_speculative_verify

        flat = iter(rest)
        proposals = []
        for j in range(self.depth):
            if prior is not None:
                proposals.append(dict(self._copy_supports(ids[:, j + 1:j + 2])))
            else:
                step = {}
                for key, n in self.groups:
                    step[key] = ("sparse" if n == 2 else "dense", None, *(next(flat) for _ in range(n)))
                proposals.append(step)
        head = tuple(next(flat) for _ in range(4))
        arange = lru_cache(None)(mx.arange)
        target, before = self._unpack_target(
            flat, cursor, arange, include_before=True, write_pid_count=2
        )
        draft = self._head_cache(head, cursor[:, 2] + int(prior is None), cursor[:, 2], tuple(flat), arange)
        with attention_phase("decode_verify"), q4.verify_capture_scope(), q4.compiled_verify_ple_scope(aux):
            try:
                logits, wide = self.lm(ids, cache=target, return_hidden=True)
            finally:
                self.lm.model._last_widened = None

        raw, final = _gpu_batched_speculative_verify(
            self._scores(logits, ids, draws), ids[:, 1:], proposals, self.samplers,
            draws[:, 1, :self.depth], draws[:, 2, :self.depth + 1],
        )
        keep, packet, positions = _commit_packet(cursor, ids, raw, final, meta)
        rows = draft.arange(ids.shape[0])
        nxt = mx.contiguous(wide[rows, keep - 1][:, None, :])
        # A copy skips the entire drafter, including its first cache write.
        if prior is None:
            self._history(draft, wide[:, :-1, :], ids[:, 1:])
        else:
            self._history(draft, mx.concatenate([prior, wide[:, :-1, :]], axis=1), ids)
        out = [packet, positions, nxt, logits, *draft.leaves()]
        for layer, pre, cache in zip(self.lm.model.layers, before, target):
            out.extend(cache.leaves() if pre is None else _commit_recurrent(layer, pre, cache, keep, ids))
        return tuple(out)

    def _windows(self, stage):
        """Exact KV, raw and pooled write ranges in the flattened graph ABI."""
        supports = 1 + self.depth * sum(n for _, n in self.groups)
        src = {
            "draft": 3,
            "verify": 4 + supports,
            "round": 4,
            "copy": 5,
            "copy_ssd": 6,
            "ar": 3,
            "ar_ssd": 4,
        }[stage]
        dst = supports if stage == "draft" else 4
        windows = []

        def bank(column, shift, rows, pool_rows):
            start = RowOffsets(0, column, shift)
            pooled = RowOffsets(0, column, shift, self.ratio)
            for i, axis in enumerate((2, 2, 1)):
                windows.append((src + i, axis, start, rows, dst + i))
            windows.append((src + 3, 1, pooled, pool_rows, dst + 3))

        def pages(pids, src, dst):
            for i in range(4):
                windows.append((src + i, 0, pids, 1, dst + i))

        # Draft writes at d, d+1, ... and the repair writes at d+1 in
        # one pass. A skipped draft instead repairs from d, anchor included.
        head = None
        if stage == "draft":
            if self.draft_dense_cap is None:
                bank(2, 0, self.depth, self.depth)
            else:
                pages(PagedPageOffsets((src + 5, src + 6)), src, dst)
            return windows
        if stage not in ("ar", "ar_ssd"):
            shift = int(stage == "verify")
            if self.draft_dense_cap is None:
                bank(2, shift, self.depth + 1 - shift, max(2, self.depth) if stage == "round" else 1)
            else:
                head = src, dst
            src += 4
            dst += 4
        paged_qsa: list[tuple[int, int]] = []
        for layer in self.lm.model.layers:
            if not layer.is_linear:
                if self.paged_page_size is not None:
                    paged_qsa.append((src, dst))
                else:
                    bank(1, 0, self.depth + 1, 1)
            leaves = 2 if layer.is_linear and "ple" not in layer else 4
            src += leaves
            dst += leaves
        if self.paged_page_size is not None:
            extra_start = src
            is_ar = stage in ("ar", "ar_ssd")
            stride_p = 2 if is_ar else 3
            for q_idx, (q_src, q_dst) in enumerate(paged_qsa):
                w0_idx = extra_start + q_idx * stride_p + 1
                kv_pids = PagedPageOffsets((w0_idx,) if is_ar else (w0_idx, w0_idx + 1))
                pool_pids = PagedPageOffsets((w0_idx,))
                for i in range(3):
                    windows.append((q_src + i, 0, kv_pids, 1, q_dst + i))
                windows.append((q_src + 3, 0, pool_pids, 1, q_dst + 3))
            if head is not None:
                tail = extra_start + len(paged_qsa) * stride_p
                pages(PagedPageOffsets((tail + 1, tail + 2)), *head)
        if stage == "round":
            # A third draft may open an index block. Its key is computed from raw rows that the repair
            # writes later in the same step, and nobody reads it before the block is full.
            raw = 4 + 2
            windows = [ReadPastItsRows(w) if w[0] == raw else w for w in windows]
        return windows

    def compile(self, stage):
        # The SSD variant splits at the existing n-gram gather. A resident
        # table needs no CPU lookup and runs draft through commit in one graph.
        def trace(cursor, x, draws, *args):
            with compile_trace(), compiled_step_body(), traced_body(), group_round():
                if stage == "ar":
                    return self.ar(cursor, x, draws, *args)
                if stage == "ar_ssd":
                    return self.ar(cursor, x, draws, *args[1:], aux=args[0])
                if stage == "draft":
                    return self.draft(cursor, x, draws, *args)
                if stage == "verify":
                    return self.verify(cursor, x, draws, *args[1:], aux=args[0])
                if stage == "copy":
                    return self.verify(cursor, x, draws, args[0], *args[2:], prior=args[1])
                if stage == "copy_ssd":
                    return self.verify(cursor, x, draws, args[0], *args[3:], prior=args[1], aux=args[2])
                pages = args[-3:] if self.draft_dense_cap is not None else ()
                proposals = self.draft(cursor, args[0], draws, *args[1:5], *pages)
                return self.verify(cursor, x, draws, *proposals, *args[5:])

        return compile_step(trace), self._windows(stage)
