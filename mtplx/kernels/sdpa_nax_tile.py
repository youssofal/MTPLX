"""TensorOps (NAX) wide-M tail-causal SDPA — Phase 2.2 of the hyper campaign.

The whole verify walk for one KV head is a matrix problem: GQA_F(6) x QL(4)
query rows = M=24 rows sharing one K/V stream.  This kernel feeds that M block
through the M5 per-core Neural Accelerators via Metal 4 TensorOps
(``mpp::tensor_ops::matmul2d``), reading each K/V tile ONCE per simdgroup pair
instead of once per scalar row-chain.

Contract: identical to :func:`mtplx.kernels.sdpa_gqa_packed.sdpa_gqa_packed_tail`
(tail-causal, ``row j`` attends to ``n <= offset - q_len + j``; whole-capacity
buffers; bf16/fp16 in, same dtype out).  Split-KV partials are emitted in the
packed kernel's exact ``[1, HQ, QL, BLOCKS, D]`` layout so its reduce kernel is
reused verbatim — the fp32 LSE merge contract is shared, not reimplemented.

Fragment/coordinate mapping follows the proven M5 pattern from
Mininglamp-AI/cider (w8a8_matmul.metal, Apache-2.0): descriptor
``matmul2d_descriptor(16, 32, 16, false, true, true, multiply_accumulate)``
with the NAXFrag 8-elements-per-thread register layout.  PV reuses the SAME
transposed-right descriptor by staging V transposed in threadgroup memory.

Requires macOS >= 26.2 (bf16 TensorOps).  Gated: returns None on any contract
miss; env kill-switch MTPLX_NAX_TILE=0.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from ..nax_verify import nax_available
from .sdpa_2pass import unnormalized_partials_dtype
from .sdpa_gqa_packed import _blocks_for_capacity, _paged_reduce_kernel

_METAL = metal_beside(__file__)

nax_tile_bail_counts: dict[str, int] = {}

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr short kElemsPerFrag = 8;
constant constexpr short kElemCols = 4;
constant constexpr short kElemRowsJump = 8;

// NAXFrag lane -> (col, row) coordinate map (cider convention, M5 G17G).
inline short2 nax_get_coord(ushort lid) {
  short qid = short(lid >> 2);
  short fm = ((qid & 4) | ((short(lid) >> 1) & 3));
  short fn = ((qid & 2) | (short(lid) & 1)) * 4;
  return short2{fn, fm};
}
"""

# Template params injected by mx.fast.metal_kernel: InT, PartT, D, QL, GQA_F.
# Inputs: queries, keys, values, offset(i32[1]), kcap(int), scale(f32), blocks(int)
# Outputs: partials [1, HQ, QL, blocks, D] PartT (f32 for fp16 queries, else InT),
# sums/maxs [1, HQ, QL, blocks] f32
_SOURCE = _METAL["_SOURCE"]


@lru_cache(maxsize=4)
def _nax_tile_kernel():
    try:
        return mx.fast.metal_kernel(
            name="mtplx_nax_tile_partials",
            input_names=["queries", "keys", "values", "offset", "kcap",
                         "scale", "blocks"],
            output_names=["partials", "sums", "maxs"],
            header=_HEADER,
            source=_SOURCE,
        )
    except Exception:  # noqa: BLE001 — toolchain without Metal4/MPP support
        return None


def _bail(reason: str):
    nax_tile_bail_counts[reason] = nax_tile_bail_counts.get(reason, 0) + 1
    if os.environ.get("MTPLX_NAX_TILE_DEBUG"):
        print(f"[nax-tile bail] {reason}")
    return None


def sdpa_nax_tile(
    *,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    offset: int | mx.array,
    scale: float,
) -> mx.array | None:
    """TensorOps wide-M tail-causal SDPA. Same contract as the packed kernel."""
    if os.environ.get("MTPLX_NAX_TILE", "1") == "0":
        return _bail("env_disabled")
    if not mx.metal.is_available():
        return _bail("metal_unavailable")
    if not nax_available():
        return _bail("gpu_family_or_os")
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return _bail("ndim")
    bsz, hq, q_len, d = (int(x) for x in queries.shape)
    if bsz != 1 or d != 256:
        return _bail("shape_gate")
    hk = int(keys.shape[1])
    capacity = int(keys.shape[2])
    if hk <= 0 or hq % hk:
        return _bail("gqa_heads")
    gqa_factor = hq // hk
    if gqa_factor * q_len > 64:
        return _bail("m_rows_gt_64")
    if q_len < 1 or q_len > 10:
        return _bail("q_len")
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return _bail("query_dtype")
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return _bail("kv_dtype_mismatch")
    if int(values.shape[1]) != hk or int(values.shape[2]) != capacity \
            or int(keys.shape[3]) != d or int(values.shape[3]) != d:
        return _bail("kv_layout_mismatch")

    if isinstance(offset, mx.array):
        if offset.size != 1:
            return _bail("offset_shape")
        offset_arr = offset.astype(mx.int32).reshape(1)
    else:
        offset_int = int(offset)
        if offset_int <= 0 or offset_int > capacity:
            return _bail("offset_range")
        offset_arr = mx.array([offset_int], dtype=mx.int32)

    blocks = _blocks_for_capacity(capacity)
    # Partial-traffic cap (2026-08-26 Pulse receipt: 210 GB/s of partial
    # writes at the scalar kernel's block count = 3x read amplification).
    # The tile kernel fills the GPU with (hk x NSGS-simdgroup) threadgroups;
    # far fewer, fatter blocks cut partials linearly. Env-tunable for cells.
    cap_blocks = int(os.environ.get("MTPLX_NAX_TILE_BLOCKS", "0") or 0)
    if cap_blocks > 0:
        blocks = min(blocks, max(32, (cap_blocks // 32) * 32))
    if blocks <= 0 or blocks % 32:
        return _bail("blocks_geometry")
    blocks_arr = mx.array([blocks], dtype=mx.int32)

    kernel = _nax_tile_kernel()
    reduce_kernel = _paged_reduce_kernel()
    if kernel is None or reduce_kernel is None:
        return _bail("kernel_unavailable")

    partial_shape = (bsz, hq, q_len, blocks, d)
    stats_shape = (bsz, hq, q_len, blocks)
    try:
        partials, sums, maxs = kernel(
            inputs=[queries, keys, values, offset_arr, capacity,
                    float(scale), blocks_arr],
            template=[
                ("InT", queries.dtype),
                ("PartT", unnormalized_partials_dtype(queries.dtype)),
                ("D", d),
                ("QL", q_len),
                ("GQA_F", gqa_factor),
                ("DIRECTV", 1 if os.environ.get("MTPLX_NAX_TILE_DIRECTV") == "1" else 0),
            ],
            grid=(hk * 32 * ((gqa_factor * q_len + 15) // 16), 1, blocks),
            threadgroup=(32 * ((gqa_factor * q_len + 15) // 16), 1, 1),
            output_shapes=[partial_shape, stats_shape, stats_shape],
            output_dtypes=[unnormalized_partials_dtype(queries.dtype), mx.float32, mx.float32],
        )
    except Exception:  # noqa: BLE001 — dispatch/compile failure => stock fallback
        return _bail("dispatch_failed")

    (out,) = reduce_kernel(
        inputs=[partials, sums, maxs, int(blocks)],
        template=[
            ("InT", queries.dtype),
            ("V", d),
        ],
        grid=(bsz * hq * 1024, q_len, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(bsz, hq, q_len, d)],
        output_dtypes=[queries.dtype],
    )
    return out
