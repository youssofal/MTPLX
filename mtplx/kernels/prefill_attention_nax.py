"""Tensor-unit causal attention for a prefill chunk of 256-wide heads.

MLX's tensor-unit attention kernels cover heads 64, 96 and 128 wide; a
256-wide head (the Qwen 3.6 35B-A3B's ten attention layers) takes MLX's
ordinary-pipe kernel, which ran at 23 to 32 TFLOP/s in tonight's rows against
a measured 58.7 TFLOP/s bf16 tensor-unit peak, and that attention is about half
of a cold 64K read and of a 2,048-row forward at 30K of history.

This kernel computes the same attention on the tensor units, with the
arithmetic of ``qsa_prefill_flash``'s split source (Metal 4 MPP ``matmul2d``,
fp32 scores and online softmax, the head dimension split in two halves across
two simdgroups that sum their partial scores through threadgroup memory, a
probability entering PV as two half-precision pieces), on dense causal tiles:

* an M block of 16 rows is ``16 // GQA`` consecutive query rows times the
  query heads that share one KV head (two rows of eight for the 35B-A3B, all
  sixteen live; two rows of six for the 27B packs, twelve live), so every K and
  V fragment a block loads serves all of them;
* a threadgroup is ``TG_M`` such blocks over consecutive query rows, each block
  two simdgroups (one per head-dimension half); all of them walk the same
  32-token key tiles, from the first token to the causal limit of the
  threadgroup's last row, and mask what each row may not see;
* causal alignment is MLX's: query row ``i`` of ``S`` sees keys up to
  ``i + (T - S)`` of ``T``.

Class C against MLX's kernel (another order of the same sums, both in fp32).
``prefill_attention`` checks its first call per shape class against
``mx.fast.scaled_dot_product_attention`` and serves MLX's call on a failed
check, a build failure or a layout it does not cover, counted in :func:`stats`.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

import mlx.core as mx

from mtplx.kernels.qsa_prefill_flash import _SPLIT_HEADER
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

ENV = "MTPLX_PREFILL_ATTENTION_NAX"
HEAD_DIM = 256
#: Query heads per KV head the kernel takes: 8 (Qwen 3.6 35B-A3B), 6 (the
#: Qwen 3.5 to 3.8 27B packs), 12 (24 query heads on 2), 4 and 16. An M block
#: of 16 rows is 16 // GQA query rows times GQA heads (12 of 16 rows live at
#: GQA 6 and 12).
GQAS = (4, 6, 8, 12, 16)
TG_M = 4
CHECK_RMS_BOUND = 1e-2
CHECK_MAX_BOUND = 5e-2

_STATS = {"calls": 0, "checks": 0, "check_failures": 0, "fallbacks": 0}
_CHECKED: dict[tuple, bool] = {}

__all__ = ["ENV", "causal_attention", "prefill_attention", "route_enabled", "stats", "supported"]


_SOURCE = _METAL["_SOURCE"]


def enabled() -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    from mtplx.nax_detect import nax_available

    return bool(nax_available())


def route_enabled() -> bool:
    """Whether prefill forwards take this kernel: only with
    ``MTPLX_PREFILL_ATTENTION_NAX=1`` until a window shows it faster on the
    real pack (then on by default wherever :func:`enabled` holds)."""

    raw = (os.environ.get(ENV) or "").strip().lower()
    return raw in {"1", "true", "yes", "on"} and enabled()


def stats() -> dict[str, int]:
    return dict(_STATS)


@lru_cache(maxsize=2)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_prefill_attention_nax_d256",
        input_names=["q", "k", "v", "params", "scale"],
        output_names=["out"],
        header=_SPLIT_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def supported(queries: mx.array, keys: mx.array, values: mx.array) -> bool:
    """The layouts the kernel covers: batch 1, 256-wide heads, 4, 6, 8, 12 or
    16 query heads a KV head, bf16 or fp16, and at least as many keys as query
    rows (any strides: unit stride along the head dimension takes vector
    loads)."""

    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return False
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return False
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return False
    batch, q_heads, rows, dim = (int(x) for x in queries.shape)
    if batch != 1 or dim != HEAD_DIM or int(keys.shape[-1]) != HEAD_DIM:
        return False
    if int(keys.shape[0]) != 1 or tuple(keys.shape) != tuple(values.shape):
        return False
    kv_heads, total = int(keys.shape[1]), int(keys.shape[2])
    if kv_heads <= 0 or q_heads % kv_heads or q_heads // kv_heads not in GQAS:
        return False
    return 0 < rows <= total


def causal_attention(queries: mx.array, keys: mx.array, values: mx.array, *, scale: float) -> mx.array:
    """``softmax(scale * Q K^T + causal) V`` for a ``[1, GQA*Hkv, S, 256]``
    chunk against ``[1, Hkv, T, 256]`` keys and values (T >= S, MLX's
    alignment). No checks: callers use :func:`prefill_attention`."""

    rows = int(queries.shape[2])
    kv_heads = int(keys.shape[1])
    total = int(keys.shape[2])
    gqa = int(queries.shape[1]) // kv_heads
    rows_per_block = 16 // gqa
    threads = TG_M * 2 * 32
    groups = (rows + TG_M * rows_per_block - 1) // (TG_M * rows_per_block)
    (out,) = _kernel()(
        inputs=[
            queries,
            keys,
            values,
            mx.array([rows, total], dtype=mx.int32),
            mx.array([float(scale)], dtype=mx.float32),
        ],
        template=[
            ("T", queries.dtype),
            ("PT", mx.float16),
            ("HEAD_DIM", HEAD_DIM),
            ("GQA", gqa),
            ("ROWS_PER_BLOCK", rows_per_block),
            ("TG_M", TG_M),
        ],
        grid=(groups * threads, kv_heads, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[tuple(queries.shape)],
        output_dtypes=[queries.dtype],
    )
    return out


def _fail(key: tuple, reason: str) -> None:
    _CHECKED[key] = False
    _STATS["check_failures"] += 1
    print(
        f"[prefill-attention-nax] off for {key}: {reason}; MLX's attention serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("prefill_attention_nax_check_failed", reason)


def prefill_attention(queries: mx.array, keys: mx.array, values: mx.array, *, scale: float) -> mx.array | None:
    """The kernel's attention, or None where MLX's call must serve (switched
    off, a layout it does not cover, a failed first-use check). The first call
    per dtype is compared with ``mx.fast.scaled_dot_product_attention`` over
    the whole call: relative RMS within 1% and the largest difference within
    5% of the largest output."""

    if not enabled() or not supported(queries, keys, values):
        return None
    key = (str(queries.dtype),)
    passed = _CHECKED.get(key)
    if passed is False:
        _STATS["fallbacks"] += 1
        return None
    if passed is True:
        _STATS["calls"] += 1
        return causal_attention(queries, keys, values, scale=scale)
    _STATS["checks"] += 1
    try:
        ours = causal_attention(queries, keys, values, scale=scale)
        reference = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask="causal"
        )
        a = ours.astype(mx.float32)
        b = reference.astype(mx.float32)
        delta = a - b
        rms = mx.sqrt(mx.mean(delta * delta)) / mx.maximum(mx.sqrt(mx.mean(b * b)), 1e-30)
        largest = mx.max(mx.abs(delta)) / mx.maximum(mx.max(mx.abs(b)), 1e-30)
        finite = mx.all(mx.isfinite(a))
        mx.eval(ours, rms, largest, finite)
        rms_f, largest_f, finite_b = float(rms.item()), float(largest.item()), bool(finite.item())
    except Exception as exc:  # noqa: BLE001 - a build or dispatch failure
        _fail(key, f"{type(exc).__name__}: {exc}")
        _STATS["fallbacks"] += 1
        return None
    if not finite_b or rms_f > CHECK_RMS_BOUND or largest_f > CHECK_MAX_BOUND:
        _fail(key, f"first call {rms_f:.2e} RMS, {largest_f:.2e} of the largest output, finite={finite_b}")
        _STATS["fallbacks"] += 1
        return reference
    _CHECKED[key] = True
    _STATS["calls"] += 1
    print(
        f"[prefill-attention-nax] on for {key}: first call within {rms_f:.2e} RMS and "
        f"{largest_f:.2e} of the largest output of MLX's attention",
        file=sys.stderr,
        flush=True,
    )
    return ours
