"""TensorOps (NAX) flash-decoding SDPA for the MTP verify window (hyper K2, 2026-09-01).

Successor to :mod:`mtplx.kernels.sdpa_nax_tile`. Same contract as
:func:`mtplx.kernels.sdpa_gqa_packed.sdpa_gqa_packed_tail` (tail-causal, whole-capacity
buffers, bf16/fp16 in, same dtype out, split-KV partials merged by the shared reduce
kernel), same NAXFrag register layout (cider / mlx steel convention). What changes:

* **No V staging.** PV runs the ``transpose_right=false`` descriptor and loads V
  fragments straight from device memory the way mlx's ``attention_nax`` does; the
  16 KB threadgroup transpose scatter and its two barriers per tile are gone.
* **Key-split inside the threadgroup.** A threadgroup is ``NSGM x KS`` simdgroups: KS
  simdgroups interleave 32-key tiles of one contiguous KV chunk and merge their
  online-softmax state through threadgroup memory at the end, so one partial per
  threadgroup reaches DRAM instead of one per simdgroup. At the tile kernel's block
  count that was 50 MB of partials per layer plus the reduce read-back; at
  KS=4 / 128 blocks it is 6 MB.
* **Q optionally staged once** in threadgroup memory (``MTPLX_NAX_FLASH_QTG=1``)
  instead of re-read from device per tile.

Gated: returns None on any contract miss; env kill-switch MTPLX_NAX_FLASH=0.
Tunables (cells only): MTPLX_NAX_FLASH_KS (default 1), MTPLX_NAX_FLASH_BLOCKS,
MTPLX_NAX_FLASH_QTG.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from ..nax_verify import nax_available
from .sdpa_2pass import unnormalized_partials_dtype
from .sdpa_gqa_packed import _paged_reduce_kernel

_METAL = metal_beside(__file__)

nax_flash_bail_counts: dict[str, int] = {}
# Successful dispatches, so /health can show the route engaged (not only
# its bails) — the one-line receipt the #459 reports needed.
nax_flash_dispatch_counts: dict[str, int] = {}

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr short kElemsPerFrag = 8;
constant constexpr short kElemCols = 4;
constant constexpr short kElemRowsJump = 8;

// NAXFrag lane -> (col, row) coordinate map (cider / mlx steel convention).
inline short2 nax_get_coord(ushort lid) {
  short qid = short(lid >> 2);
  short fm = ((qid & 4) | ((short(lid) >> 1) & 3));
  short fn = ((qid & 2) | (short(lid) & 1)) * 4;
  return short2{fn, fm};
}
"""

# Template params (mx.fast.metal_kernel): InT, PartT, D, QL, GQA_F, KS, QTG.
# Inputs: queries [HQ*QL, D] flat, keys/values [HK, kcap, D], offset(i32[1]), kcap,
#         scale(f32), blocks(i32[1]).
# Outputs: partials [1, HQ, QL, blocks, D] PartT (sdpa_2pass.unnormalized_partials_dtype:
# f32 for fp16 queries, else InT); sums/maxs [1, HQ, QL, blocks] f32.
_SOURCE = _METAL["_SOURCE"]


@lru_cache(maxsize=4)
def _nax_flash_kernel():
    try:
        return mx.fast.metal_kernel(
            name="mtplx_nax_flash_partials",
            input_names=["queries", "keys", "values", "offset", "kcap",
                         "scale", "blocks"],
            output_names=["partials", "sums", "maxs"],
            header=_HEADER,
            source=_SOURCE,
        )
    except Exception:  # noqa: BLE001 — toolchain without Metal4/MPP support
        return None


def _bail(reason: str):
    nax_flash_bail_counts[reason] = nax_flash_bail_counts.get(reason, 0) + 1
    if os.environ.get("MTPLX_NAX_FLASH_DEBUG"):
        print(f"[nax-flash bail] {reason}")
    return None


def _default_blocks(capacity: int) -> int:
    # 2026-09-01 walk bench, 72.7k QL4: KS=1/512 blocks 1.015 ms/layer beat KS=4/128 (1.080),
    # KS=2/256 (1.069), KS=4/64 (1.055), KS=8/64 (1.195). Shorter contexts: 16k/128k sweep pins.
    if capacity >= 65536:
        return 512
    if capacity >= 16384:
        return 256
    return 128


def sdpa_nax_flash(
    *,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    offset: int | mx.array,
    scale: float,
) -> mx.array | None:
    """TensorOps flash-decoding tail-causal SDPA. Same contract as the packed kernel."""
    if os.environ.get("MTPLX_NAX_FLASH", "1") == "0":
        return _bail("env_disabled")
    if not mx.metal.is_available():
        return _bail("metal_unavailable")
    if not nax_available():
        return _bail("gpu_family_or_os")
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return _bail("ndim")
    bsz, hq, q_len, d = (int(x) for x in queries.shape)
    if bsz != 1 or d not in (128, 256):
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

    ks = int(os.environ.get("MTPLX_NAX_FLASH_KS", "1") or 1)
    ks = max(1, min(8, ks))
    qtg = 1 if os.environ.get("MTPLX_NAX_FLASH_QTG", "0") == "1" else 0
    blocks = int(os.environ.get("MTPLX_NAX_FLASH_BLOCKS", "0") or 0) or _default_blocks(capacity)
    blocks = max(32, (blocks // 32) * 32)
    blocks_arr = mx.array([blocks], dtype=mx.int32)

    kernel = _nax_flash_kernel()
    reduce_kernel = _paged_reduce_kernel()
    if kernel is None or reduce_kernel is None:
        return _bail("kernel_unavailable")

    nsgm = (gqa_factor * q_len + 15) // 16
    nthreads = 32 * nsgm * ks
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
                ("KS", ks),
                ("QTG", qtg),
            ],
            grid=(hk * nthreads, 1, blocks),
            threadgroup=(nthreads, 1, 1),
            output_shapes=[partial_shape, stats_shape, stats_shape],
            output_dtypes=[unnormalized_partials_dtype(queries.dtype), mx.float32, mx.float32],
        )
    except Exception as exc:  # noqa: BLE001 — dispatch/compile failure => stock fallback
        return _bail(f"dispatch_failed: {type(exc).__name__}: {str(exc)[:2000]}")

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
    nax_flash_dispatch_counts["dispatched"] = nax_flash_dispatch_counts.get("dispatched", 0) + 1
    return out
