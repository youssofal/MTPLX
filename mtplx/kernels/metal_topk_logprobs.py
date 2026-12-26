# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused 2-stage Metal top-k + exact full-vocabulary log-probabilities (Class C).

Replaces full-vocabulary ``mx.argpartition`` + ``mx.logsumexp`` + temperature
scaling copies with two compact Metal dispatches and a single full-vocabulary
read of ``logits``:

1. ``mtplx_topk_chunk_scan``: partitions each row into ``C = 128``-element
   chunks (64 threads/threadgroup, 2 coalesced loads/thread), scales logits by
   ``inv_temp = float32(1.0 / temperature)`` in registers (no ``[R, V]`` scaled
   allocation), and writes each chunk's order-preserving maximum key and
   shifted exponential sum ``sum_{j in chunk} exp(val_j - chunk_max)``.
2. ``mtplx_topk_merge_logprobs`` / ``mtplx_topk_merge_probs``: one 256-thread
   threadgroup per row reduces all chunk statistics to the exact full-vocabulary
   ``global_max`` and ``log_total_sum = log(sum_c chunk_sum[c] * exp(chunk_max[c] - global_max))``,
   selects the ``M = min(k, num_chunks)`` winning chunks under ``(chunk_max DESC,
   chunk_id ASC)``, re-scans only those ``M`` chunks from ``logits`` (at most
   ``k * 128`` elements, hot in SLC/L2), and emits the exact sorted top-``k``
   ``(top_ids, top_logprobs, top_logits)`` or normalized ``(top_ids, top_probs)``
   after exact full-vocabulary ``top_p`` nucleus and ``min_p`` filtering.

Correctness theorem for chunk pruning
-------------------------------------
Chunks partition ``[0, V)`` contiguously, so ``c1 < c2`` implies every token
index in chunk ``c1`` is strictly smaller than every token index in chunk
``c2``. If a token ``x`` in chunk ``c_x`` lies in the global top-``k`` under
``(value DESC, token_id ASC)``, then at most ``k - 1`` chunks can beat ``c_x``
under ``(chunk_max DESC, chunk_id ASC)`` (otherwise each of ``k`` beating
chunks supplies a distinct token strictly ahead of ``x``). Hence all global
top-``k`` tokens necessarily reside in the top ``min(k, num_chunks)`` chunks,
including under arbitrary tie groups and ``-inf`` masks.

No GPU work runs at import time. Call :func:`probe_supported` to run the
startup self-verification probe on the active Metal GPU.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

__all__ = [
    "MAX_ROWS",
    "MAX_TOP_K",
    "MAX_VOCAB_SIZE",
    "MIN_VOCAB_SIZE",
    "fused_topk_logprobs",
    "fused_topk_logprobs_with_logits",
    "fused_topk_topp_probs",
    "probe_supported",
    "supported",
]

MIN_ROWS = 1
MAX_ROWS = 16
MIN_VOCAB_SIZE = 256
MAX_VOCAB_SIZE = 262_144
MIN_TOP_K = 1
MAX_TOP_K = 64

_CHUNK_SIZE = 128
_CHUNK_SHIFT = 7
_CHUNK_MASK = _CHUNK_SIZE - 1
_STAGE1_TG = 64
_STAGE1_ELEMS = _CHUNK_SIZE // _STAGE1_TG
_STAGE1_SGS = _STAGE1_TG // 32
_STAGE2_TG = 256

_SUPPORTED_DTYPES = (mx.float32, mx.bfloat16, mx.float16)
_DTYPE_TAG = {
    mx.float32: "f32",
    mx.bfloat16: "bf16",
    mx.float16: "f16",
}

_PROBE_RESULT: bool | None = None

_HEADER_COMMON = _METAL["_HEADER_COMMON"]

_STAGE1_SOURCE = _METAL["_STAGE1_SOURCE"]

_STAGE2_BODY_PREFIX = _METAL["_STAGE2_BODY_PREFIX"]

_STAGE2_LOGPROBS_SUFFIX = _METAL["_STAGE2_LOGPROBS_SUFFIX"]

_STAGE2_PROBS_SUFFIX = _METAL["_STAGE2_PROBS_SUFFIX"]


def _chunk_cap_for(num_chunks: int) -> int:
    iters = (num_chunks + _STAGE2_TG - 1) // _STAGE2_TG
    if iters <= 2:
        return 2
    if iters <= 4:
        return 4
    return 8


def _elem_cap_for(top_k: int) -> int:
    if top_k <= 2:
        return 1
    if top_k <= 8:
        return 4
    if top_k <= 20:
        return 10
    if top_k <= 40:
        return 20
    return 32


@lru_cache(maxsize=8)
def _stage1_kernel(dtype_tag: str):
    header = (
        _HEADER_COMMON
        + f"constant constexpr uint CHUNK_SIZE = {_CHUNK_SIZE}u;\n"
        + f"constant constexpr uint S1_TG = {_STAGE1_TG}u;\n"
        + f"constant constexpr uint S1_ELEMS = {_STAGE1_ELEMS}u;\n"
        + f"constant constexpr uint S1_SGS = {_STAGE1_SGS}u;\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_topk_chunk_scan_{dtype_tag}",
        input_names=["logits", "meta", "params"],
        output_names=["chunk_key", "chunk_sum"],
        header=header,
        source=_STAGE1_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=64)
def _stage2_logprobs_kernel(dtype_tag: str, chunk_cap: int, elem_cap: int):
    header = (
        _HEADER_COMMON
        + f"constant constexpr uint CHUNK_SIZE = {_CHUNK_SIZE}u;\n"
        + f"constant constexpr uint CHUNK_SHIFT = {_CHUNK_SHIFT}u;\n"
        + f"constant constexpr uint CHUNK_MASK = {_CHUNK_MASK}u;\n"
        + f"constant constexpr uint CHUNK_CAP = {chunk_cap}u;\n"
        + f"constant constexpr uint ELEM_CAP = {elem_cap}u;\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_topk_merge_logprobs_{dtype_tag}_cc{chunk_cap}_ec{elem_cap}",
        input_names=["logits", "chunk_key", "chunk_sum", "meta", "params"],
        output_names=["top_ids", "top_logprobs", "top_logits"],
        header=header,
        source=_STAGE2_BODY_PREFIX + _STAGE2_LOGPROBS_SUFFIX,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=64)
def _stage2_probs_kernel(dtype_tag: str, chunk_cap: int, elem_cap: int):
    header = (
        _HEADER_COMMON
        + f"constant constexpr uint CHUNK_SIZE = {_CHUNK_SIZE}u;\n"
        + f"constant constexpr uint CHUNK_SHIFT = {_CHUNK_SHIFT}u;\n"
        + f"constant constexpr uint CHUNK_MASK = {_CHUNK_MASK}u;\n"
        + f"constant constexpr uint CHUNK_CAP = {chunk_cap}u;\n"
        + f"constant constexpr uint ELEM_CAP = {elem_cap}u;\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_topk_merge_probs_{dtype_tag}_cc{chunk_cap}_ec{elem_cap}",
        input_names=["logits", "chunk_key", "chunk_sum", "meta", "params"],
        output_names=["top_ids", "top_probs"],
        header=header,
        source=_STAGE2_BODY_PREFIX + _STAGE2_PROBS_SUFFIX,
        ensure_row_contiguous=True,
    )


_MAX_PERSISTENT_PINS = 256
_PERSISTENT_PIN_KEYS: set[tuple] = set()


def _register_persistent_pin(key: tuple, arr: mx.array) -> mx.array:
    """Expose small constant buffers to ``sites.persistent_operands()`` before
    the first ``ReplaySite`` recording so cross-site pinning (e.g. ``qwen4.draft``
    pinning ``params`` between recordings of ``qwen4.verify``) never trips
    ``signature_unstable``."""
    if key not in _PERSISTENT_PIN_KEYS and len(_PERSISTENT_PIN_KEYS) < _MAX_PERSISTENT_PINS:
        from .. import float32_operand

        float32_operand._BUFFERS[key] = arr  # type: ignore[index]
        _PERSISTENT_PIN_KEYS.add(key)
    return arr


@lru_cache(maxsize=256)
def _meta_array(vocab: int, num_chunks: int, top_k: int) -> mx.array:
    """Persistent uint32 kernel metadata buffer (stable pointer for ReplaySite/compile)."""
    arr = mx.array([vocab, num_chunks, top_k], dtype=mx.uint32)
    mx.eval(arr)
    return _register_persistent_pin(("metal_topk_meta", int(vocab), int(num_chunks), int(top_k)), arr)


@lru_cache(maxsize=256)
def _params_array(
    inv_temp: float,
    top_p: float = 1.0,
    min_p: float = 0.0,
    greedy: bool = False,
) -> mx.array:
    """Persistent float32 parameter buffer (stable pointer for ReplaySite/compile)."""
    arr = mx.array(
        [inv_temp, top_p, min_p, 1.0 if greedy else 0.0],
        dtype=mx.float32,
    )
    mx.eval(arr)
    return _register_persistent_pin(
        ("metal_topk_params", float(inv_temp), float(top_p), float(min_p), bool(greedy)),
        arr,
    )


def _leading_rows(logits: mx.array) -> int | None:
    if logits.ndim == 1:
        return 1
    if logits.ndim == 2:
        return int(logits.shape[0])
    if logits.ndim == 3:
        return int(logits.shape[0]) * int(logits.shape[1])
    return None


def supported(logits: mx.array, k: int) -> bool:
    """Return True iff the fused 2-stage Metal top-k kernel supports ``(logits, k)``."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    if not isinstance(logits, mx.array):
        return False
    if logits.dtype not in _SUPPORTED_DTYPES:
        return False
    if isinstance(k, bool) or not isinstance(k, int):
        return False
    if not (MIN_TOP_K <= k <= MAX_TOP_K):
        return False
    rows = _leading_rows(logits)
    if rows is None or not (MIN_ROWS <= rows <= MAX_ROWS):
        return False
    vocab = int(logits.shape[-1])
    if not (MIN_VOCAB_SIZE <= vocab <= MAX_VOCAB_SIZE):
        return False
    return k <= vocab


def _validate_inputs(logits: mx.array, k: int) -> tuple[tuple[int, ...], int, int, int, str]:
    if not supported(logits, k):
        raise ValueError(
            "fused Metal top-k logprobs requires GPU, float32/bfloat16/float16, "
            f"1D/2D/3D logits with rows in {MIN_ROWS}..{MAX_ROWS}, "
            f"vocab in {MIN_VOCAB_SIZE}..{MAX_VOCAB_SIZE}, and k in {MIN_TOP_K}..{MAX_TOP_K}; "
            f"got shape={getattr(logits, 'shape', None)}, "
            f"dtype={getattr(logits, 'dtype', None)}, k={k!r}, device={mx.default_device()}"
        )
    prefix = tuple(int(d) for d in logits.shape[:-1])
    vocab = int(logits.shape[-1])
    rows = _leading_rows(logits)
    assert rows is not None
    return prefix, rows, vocab, int(k), _DTYPE_TAG[logits.dtype]


def _inv_temp_f32(temperature: float) -> float:
    with np.errstate(over="ignore", under="ignore"):
        inv = float(np.float32(1.0 / temperature))
    if not math.isfinite(inv) or inv <= 0.0:
        raise ValueError(
            f"1.0 / temperature overflows or underflows float32 for temperature={temperature!r}"
        )
    return inv


def fused_topk_logprobs_with_logits(
    logits: mx.array,
    k: int,
    *,
    temperature: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return ``(top_ids, top_logprobs, top_logits)`` via 2 Metal dispatches.

    - ``top_ids``: ``[..., k]`` ``int32`` sorted by scaled logit descending,
      ties broken deterministically by lowest token id.
    - ``top_logprobs``: ``[..., k]`` ``float32`` exact full-vocabulary
      log-probabilities ``scaled_logit - logsumexp(scaled_logits)``.
    - ``top_logits``: ``[..., k]`` ``float32`` temperature-scaled logits.
    """
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be a positive finite number, got {temperature!r}")

    prefix, rows, vocab, top_k, dtype_tag = _validate_inputs(logits, k)
    flat_logits = logits.reshape(rows, vocab)
    num_chunks = (vocab + _CHUNK_SIZE - 1) // _CHUNK_SIZE
    inv_temp = _inv_temp_f32(temp)

    meta = _meta_array(vocab, num_chunks, top_k)
    params = _params_array(inv_temp)

    k1 = _stage1_kernel(dtype_tag)
    k2 = _stage2_logprobs_kernel(
        dtype_tag,
        _chunk_cap_for(num_chunks),
        _elem_cap_for(top_k),
    )

    chunk_key, chunk_sum = k1(
        inputs=[flat_logits, meta, params],
        grid=(num_chunks * _STAGE1_TG, rows, 1),
        threadgroup=(_STAGE1_TG, 1, 1),
        output_shapes=[(rows, num_chunks), (rows, num_chunks)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    top_ids, top_logprobs, top_logits = k2(
        inputs=[flat_logits, chunk_key, chunk_sum, meta, params],
        grid=(rows * _STAGE2_TG, 1, 1),
        threadgroup=(_STAGE2_TG, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k), (rows, top_k)],
        output_dtypes=[mx.int32, mx.float32, mx.float32],
    )

    out_shape = (*prefix, top_k)
    if out_shape != (rows, top_k):
        top_ids = top_ids.reshape(out_shape)
        top_logprobs = top_logprobs.reshape(out_shape)
        top_logits = top_logits.reshape(out_shape)
    return top_ids, top_logprobs, top_logits


def fused_topk_logprobs(
    logits: mx.array,
    k: int,
    *,
    temperature: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Return ``(top_ids, top_logprobs)`` shaped ``[..., k]`` via 2 Metal dispatches.

    Works cleanly eagerly, inside ``mx.compile``, and inside native ``ReplaySite``.
    """
    top_ids, top_logprobs, _ = fused_topk_logprobs_with_logits(
        logits,
        k,
        temperature=temperature,
    )
    return top_ids, top_logprobs


def fused_topk_topp_probs(
    logits: mx.array,
    *,
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 0.95,
    min_p: float = 0.0,
) -> tuple[mx.array, mx.array]:
    """Fused 2-dispatch top-k + exact full-vocab top-p + min-p probabilities.

    Applies temperature scaling, exact top-``k`` selection (value descending,
    lowest token id tie-break), exact full-vocabulary ``top_p`` nucleus cutoff,
    optional ``min_p`` filtering, and renormalization in two Metal dispatches
    with zero ``[rows, vocab]`` intermediate allocations.

    Returns ``(top_ids, top_probs)`` shaped ``[..., top_k]`` with dtypes
    ``(int32, float32)``, matching :mod:`mtplx.sampling` semantics.
    """
    temp = float(temperature)
    p_top_p = float(top_p)
    p_min_p = float(min_p)
    if not math.isfinite(temp):
        raise ValueError(f"temperature must be finite, got {temperature!r}")
    if not math.isfinite(p_top_p) or not (0.0 <= p_top_p <= 1.0):
        raise ValueError(f"top_p must be finite in [0, 1], got {top_p!r}")
    if not math.isfinite(p_min_p) or not (0.0 <= p_min_p <= 1.0):
        raise ValueError(f"min_p must be finite in [0, 1], got {min_p!r}")

    prefix, rows, vocab, k, dtype_tag = _validate_inputs(logits, top_k)
    flat_logits = logits.reshape(rows, vocab)
    num_chunks = (vocab + _CHUNK_SIZE - 1) // _CHUNK_SIZE

    greedy = temp <= 0.0
    inv_temp = 1.0 if greedy else _inv_temp_f32(temp)

    meta = _meta_array(vocab, num_chunks, k)
    params = _params_array(inv_temp, p_top_p, p_min_p, greedy)

    k1 = _stage1_kernel(dtype_tag)
    k2 = _stage2_probs_kernel(
        dtype_tag,
        _chunk_cap_for(num_chunks),
        _elem_cap_for(k),
    )

    chunk_key, chunk_sum = k1(
        inputs=[flat_logits, meta, params],
        grid=(num_chunks * _STAGE1_TG, rows, 1),
        threadgroup=(_STAGE1_TG, 1, 1),
        output_shapes=[(rows, num_chunks), (rows, num_chunks)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    top_ids, top_probs = k2(
        inputs=[flat_logits, chunk_key, chunk_sum, meta, params],
        grid=(rows * _STAGE2_TG, 1, 1),
        threadgroup=(_STAGE2_TG, 1, 1),
        output_shapes=[(rows, k), (rows, k)],
        output_dtypes=[mx.int32, mx.float32],
    )

    out_shape = (*prefix, k)
    if out_shape != (rows, k):
        top_ids = top_ids.reshape(out_shape)
        top_probs = top_probs.reshape(out_shape)
    return top_ids, top_probs


def _ref_topk_logprobs_np(logits_np: np.ndarray, k: int, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    scaled = logits_np.astype(np.float32) * np.float32(1.0 / float(temperature))
    rows, vocab = scaled.shape
    ids_out = np.empty((rows, k), dtype=np.int32)
    lp_out = np.empty((rows, k), dtype=np.float32)
    arange_v = np.arange(vocab, dtype=np.int32)
    for r in range(rows):
        row = scaled[r].astype(np.float64)
        order = np.lexsort((arange_v, -row))[:k]
        max_v = float(np.max(row))
        lse = max_v + math.log(float(np.sum(np.exp(row - max_v))))
        ids_out[r] = order
        lp_out[r] = (row[order] - lse).astype(np.float32)
    return ids_out, lp_out


def probe_supported(*, force: bool = False) -> bool:
    """Run startup GPU self-verification probe and return True iff verified."""
    global _PROBE_RESULT
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    if _PROBE_RESULT is not None and not force:
        return _PROBE_RESULT

    try:
        from mtplx.sampling import apply_top_p_top_k, min_p_filter, softmax

        rng = np.random.default_rng(20261204)
        cases = (
            (2, 300, mx.float32, 20, 1.0),
            (4, 2048, mx.bfloat16, 20, 0.85),
            (1, 513, mx.float16, 10, 1.25),
        )
        for rows, vocab, dtype, k, temp in cases:
            raw = rng.standard_normal((rows, vocab)).astype(np.float32) * 3.0
            # Plant exact ties spanning chunk boundaries and masked -inf entries.
            raw[:, 0] = 9.0
            raw[:, 127] = 9.0
            raw[:, 128] = 9.0
            raw[:, vocab - 1] = 9.0
            raw[:, 10:25] = -np.inf
            x = mx.array(raw).astype(dtype)
            mx.eval(x)

            # Verify fused_topk_logprobs (eager + compiled)
            got_ids, got_lp = fused_topk_logprobs(x, k, temperature=temp)
            comp_fn = mx.compile(lambda a, _k=k, _t=temp: fused_topk_logprobs(a, _k, temperature=_t))
            comp_ids, comp_lp = comp_fn(x)
            mx.eval(got_ids, got_lp, comp_ids, comp_lp)

            x_f32 = np.asarray(x.astype(mx.float32), dtype=np.float32)
            want_ids, want_lp = _ref_topk_logprobs_np(x_f32, k, temp)

            if not np.array_equal(np.asarray(got_ids), want_ids):
                _PROBE_RESULT = False
                return False
            if not np.array_equal(np.asarray(comp_ids), want_ids):
                _PROBE_RESULT = False
                return False
            if float(np.max(np.abs(np.asarray(got_lp) - want_lp))) >= 1e-5:
                _PROBE_RESULT = False
                return False
            if float(np.max(np.abs(np.asarray(comp_lp) - want_lp))) >= 1e-5:
                _PROBE_RESULT = False
                return False

            # Verify fused_topk_topp_probs against mtplx.sampling reference
            p_ids, p_probs = fused_topk_topp_probs(
                x, temperature=temp, top_k=k, top_p=0.95, min_p=0.05
            )
            mx.eval(p_ids, p_probs)
            p_ids_np = np.asarray(p_ids)
            p_probs_np = np.asarray(p_probs, dtype=np.float64)
            if not np.array_equal(p_ids_np, want_ids):
                _PROBE_RESULT = False
                return False
            for r in range(rows):
                dense_ref = min_p_filter(
                    apply_top_p_top_k(
                        softmax(x_f32[r], temperature=temp),
                        top_p=0.95,
                        top_k=k,
                    ),
                    0.05,
                )
                ref_on_ids = dense_ref[p_ids_np[r]]
                if float(np.max(np.abs(p_probs_np[r] - ref_on_ids))) >= 1e-5:
                    _PROBE_RESULT = False
                    return False

        _PROBE_RESULT = True
        return True
    except Exception:  # noqa: BLE001 - probe failure cleanly disables fast path
        _PROBE_RESULT = False
        return False
