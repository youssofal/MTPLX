# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Split-K Apple M5+ NAX verify attention kernels for QSA (``S = 2..16``).

At speculative-decoding verify widths (``2 <= S <= 16``, ``KVH = 2``,
``GQA = 8`` on 35B or ``GQA = 12`` on 48L models), unsplit sparse attention
dispatches only ``S * KVH = 4..32`` threadgroups, starving 40-core and 80-core
Apple Silicon GPUs.

This clean-room module splits the key/block loop across ``NSPLIT`` threadgroups
per ``(row, kv_head)``:

- ``NSPLIT = 32`` for ``S <= 4`` (e.g. ``S=4, KVH=2 -> 256`` TGs).
- ``NSPLIT = 16`` for ``5 <= S <= 15`` (e.g. ``S=8, KVH=2 -> 256`` TGs).
- ``NSPLIT = 8`` for ``S = 16`` (e.g. ``S=16, KVH=2 -> 256`` TGs, half the
  ``pacc`` bandwidth vs ``NSPLIT=16``; ON by default, disable with
  ``MTPLX_QSA_NAX_SPLIT_VERIFY_M16=0``).

Key design properties:

- Strictly gated on ``mtplx.nax_detect.nax_available()`` (Apple10 / M5+).
  Non-NAX GPUs (M1-M4) return ``False`` from all ``serves_*`` predicates and
  keep their non-NAX paths.
- Pass 1 uses ``2`` simdgroups x ``32`` lanes = ``64`` threads/TG (each
  simdgroup owns a 128-dim half of ``D = 256``), compact ``2,048 B``
  cross-simdgroup score exchange (one 16-key half at a time), 16-byte aligned
  ``uint4`` lane-permuted loads (8 contiguous BF16/FP16 elements per load),
  1-step-ahead metadata prefetch, ``16x32x32`` ``mpp::tensor_ops::matmul2d``
  for both ``QK^T`` and two-term FP16 (hi+lo) packed-K ``PV`` (~2^-24 prob
  accuracy), NaN-proof tail index clamping, and FP32 base-2 online softmax.
- Pass 2 merges across ``NSPLIT`` using ``256`` threads/TG (1 thread per head
  dimension, 100% coalesced reads and writes) with FP32 log-sum-exp rescaling
  and optional fused exact ``sigmoid(gate)`` output multiply.
- Never runs in Lossless: it rounds differently from the library. Opt-in S-Mode or an
  explicit ``MTPLX_QSA_NAX_SPLIT_VERIFY=1`` enables split-K, and
  ``MTPLX_QSA_NAX_SPLIT_VERIFY=0`` is the hard kill switch everywhere.
- Static-shape grids (independent of runtime KV length) for full ``mx.compile``
  and native replay-site compatibility.
"""

from __future__ import annotations

from functools import lru_cache
import math
import operator
import os
import struct
from threading import Lock
from typing import Any, Optional

import mlx.core as mx

from mtplx import nax_detect
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

__all__ = [
    "ENV_NDH",
    "ENV_NONTEMPORAL",
    "ENV_SWITCH",
    "ENV_WIDE_M16",
    "HEAD_DIM",
    "MAX_GQA",
    "MAX_ROWS",
    "MIN_ROWS",
    "NONTEMPORAL_MIN_KV",
    "NSPLIT_HIGH",
    "NSPLIT_LOW",
    "NSPLIT_WIDE",
    "RATIO",
    "available",
    "choose_n_splits",
    "choose_ndh",
    "dispatch_geometry",
    "effective_max_rows",
    "enabled",
    "explicitly_enabled",
    "nontemporal_kv_enabled",
    "proof_admitted",
    "qsa_nax_split_verify_blocks",
    "qsa_nax_split_verify_dense",
    "qsa_nax_split_verify_tokens",
    "serves_blocks",
    "serves_dense",
    "serves_tokens",
    "smode_active",
    "stats",
    "wide_m16_enabled",
]

ENV_SWITCH = "MTPLX_QSA_NAX_SPLIT_VERIFY"
ENV_WIDE_M16 = "MTPLX_QSA_NAX_SPLIT_VERIFY_M16"
ENV_NDH = "MTPLX_QSA_NAX_SPLIT_VERIFY_NDH"
ENV_NONTEMPORAL = "MTPLX_QSA_NAX_SPLIT_VERIFY_NT"
NONTEMPORAL_MIN_KV = 16384
NDH4_AUTO_MIN_KV = 8192
_OFF_VALUES = frozenset({"0", "off", "false", "no"})
_ON_VALUES = frozenset({"1", "on", "true", "yes"})

MIN_ROWS = 2
MAX_ROWS = 16
_LEGACY_MAX_ROWS = 15
HEAD_DIM = 256
MAX_GQA = 16
RATIO = 4
NSPLIT_LOW = 32   # 2 <= S <= 4  (e.g. S=4, KVH=2 -> 256 TGs)
NSPLIT_HIGH = 16  # 5 <= S <= 15 (e.g. S=8, KVH=2 -> 256 TGs)
NSPLIT_WIDE = 8   # S == 16      (e.g. S=16, KVH=2 -> 256 TGs, 2 MiB pacc)
_PASS1_THREADS = 64   # 2 simdgroups x 32 lanes (<= 704 Apple7 ceiling)
_PASS2_THREADS = 256  # 8 simdgroups x 32 lanes (1 thread per dim of D=256)
_LOG2E = 1.4426950408889634
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)
_OUT_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_LOCK = Lock()
_STATS: dict[str, int] = {
    "token_calls": 0,
    "block_calls": 0,
    "dense_calls": 0,
}


def stats() -> dict[str, int]:
    """Return process-lifetime dispatch counts for split-K NAX verify."""
    with _LOCK:
        return dict(_STATS)


def _bump(key: str) -> None:
    with _LOCK:
        _STATS[key] += 1


def wide_m16_enabled() -> bool:
    """Return True unless ``MTPLX_QSA_NAX_SPLIT_VERIFY_M16=0`` disables ``S=16``."""
    raw = (os.environ.get(ENV_WIDE_M16) or "1").strip().lower()
    return raw not in _OFF_VALUES


def effective_max_rows() -> int:
    """Active upper verify row bound (``16`` by default; ``15`` when M16 is disabled)."""
    return MAX_ROWS if wide_m16_enabled() else _LEGACY_MAX_ROWS


def enabled() -> bool:
    """Return True unless ``MTPLX_QSA_NAX_SPLIT_VERIFY=0`` opts out."""
    raw = (os.environ.get(ENV_SWITCH) or "1").strip().lower()
    return raw not in _OFF_VALUES


def explicitly_enabled() -> bool:
    """Return True when ``MTPLX_QSA_NAX_SPLIT_VERIFY=1`` explicitly opts in."""
    raw = (os.environ.get(ENV_SWITCH) or "").strip().lower()
    return raw in _ON_VALUES


def smode_active() -> bool:
    """Return True when an opt-in S-Mode execution scope is active."""
    try:
        from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

        if smode_nax_verify_active():
            return True
    except Exception:
        pass
    try:
        from mtplx.kernels.v3_qsa_index import smode_qsa_rot8_active

        if smode_qsa_rot8_active():
            return True
    except Exception:
        pass
    return False


def proof_admitted(dtype: Any = None) -> bool:
    """Whether this process may run split-K: in S-Mode, or named with ``MTPLX_QSA_NAX_SPLIT_VERIFY=1``.

    It rounds differently from the library (class C), so Lossless never runs it and no start offers it to a bit check.
    """
    return enabled() and (explicitly_enabled() or smode_active())


def available() -> bool:
    """Return True on Apple M5+ (NAX) Metal GPU when enabled."""
    if not enabled():
        return False
    if not nax_detect.nax_available():
        return False
    return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)


def choose_n_splits(rows: int, *, n_splits: Optional[int] = None) -> int:
    """Static split-K factor (``32`` for ``S<=4``, ``16`` for ``5<=S<=15``, ``8`` for ``S>=16``)."""
    if n_splits is not None:
        s = int(n_splits)
        if not (1 <= s <= 64):
            raise ValueError(f"n_splits must be in [1, 64], got {s}")
        return s
    r = int(rows)
    if r <= 4:
        return NSPLIT_LOW
    if r <= _LEGACY_MAX_ROWS:
        return NSPLIT_HIGH
    return NSPLIT_WIDE


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _pack_params_2(a: int | mx.array, b: int | mx.array) -> mx.array:
    if isinstance(a, mx.array) or isinstance(b, mx.array):
        pa = a.astype(mx.int32).reshape((1,)) if isinstance(a, mx.array) else mx.array([operator.index(a)], dtype=mx.int32)
        pb = b.astype(mx.int32).reshape((1,)) if isinstance(b, mx.array) else mx.array([operator.index(b)], dtype=mx.int32)
        return mx.concatenate([pa, pb], axis=0)
    return mx.array([operator.index(a), operator.index(b)], dtype=mx.int32)


def nontemporal_kv_enabled(capacity: int, override: Optional[bool] = None) -> bool:
    """True when cold KV streaming loads should use ``__builtin_nontemporal_load``."""
    if override is not None:
        return bool(override)
    raw = (os.environ.get(ENV_NONTEMPORAL) or "auto").strip().lower()
    if raw in _OFF_VALUES:
        return False
    if raw in _ON_VALUES:
        return True
    return int(capacity) >= NONTEMPORAL_MIN_KV


def choose_ndh(
    *,
    capacity: int = 0,
    gqa: int = 8,
    ndh: Optional[int] = None,
) -> int:
    """Head-dim split factor per threadgroup: ``2`` (64 thr, 128 dims/SG) or ``4`` (128 thr, 64 dims/SG).

    ``MTPLX_QSA_NAX_SPLIT_VERIFY_NDH`` overrides with ``2`` or ``4``; ``auto``
    defaults to ``4`` for long-context 27B/35B banks (``capacity >= 8192``) and
    ``2`` on shorter caches.
    """
    if ndh is not None:
        v = int(ndh)
        if v not in (2, 4):
            raise ValueError(f"ndh must be 2 or 4, got {v}")
        return v
    raw = (os.environ.get(ENV_NDH) or "auto").strip().lower()
    if raw == "2":
        return 2
    if raw == "4":
        return 4
    _ = gqa
    return 4 if int(capacity) >= NDH4_AUTO_MIN_KV else 2


def _pack_params_3(a: int | mx.array, b: int | mx.array, c: int | mx.array) -> mx.array:
    if isinstance(a, mx.array) or isinstance(b, mx.array) or isinstance(c, mx.array):
        pa = a.astype(mx.int32).reshape((1,)) if isinstance(a, mx.array) else mx.array([operator.index(a)], dtype=mx.int32)
        pb = b.astype(mx.int32).reshape((1,)) if isinstance(b, mx.array) else mx.array([operator.index(b)], dtype=mx.int32)
        pc = c.astype(mx.int32).reshape((1,)) if isinstance(c, mx.array) else mx.array([operator.index(c)], dtype=mx.int32)
        return mx.concatenate([pa, pb, pc], axis=0)
    return mx.array([operator.index(a), operator.index(b), operator.index(c)], dtype=mx.int32)


def _validate_ancestors_u32(ancestors_u32: mx.array, rows: int) -> None:
    if not isinstance(ancestors_u32, mx.array):
        raise TypeError("ancestors_u32 must be an mx.array")
    if rows > 32:
        raise ValueError(f"uint32 ancestors_u32 supports rows <= 32, got {rows}")
    if ancestors_u32.ndim != 1 or int(ancestors_u32.shape[0]) != rows:
        raise ValueError(f"ancestors_u32 must have shape ({rows},), got {tuple(ancestors_u32.shape)}")
    if ancestors_u32.dtype != mx.uint32:
        raise ValueError(f"ancestors_u32 must be uint32, got {ancestors_u32.dtype}")


def dispatch_geometry(
    *,
    heads: int,
    kv_heads: int,
    rows: int,
    selected_blocks: int = 512,
    head_dim: int = HEAD_DIM,
    ratio: int = RATIO,
    n_splits: Optional[int] = None,
    ndh: int = 2,
) -> dict[str, Any]:
    """Pure-arithmetic dispatch geometry & TG memory audit (zero GPU work)."""
    h = int(heads)
    hkv = int(kv_heads)
    s = int(rows)
    d = int(head_dim)
    gqa = h // max(1, hkv)
    ns = choose_n_splits(s, n_splits=n_splits)
    n_dh = choose_ndh(ndh=ndh)
    p1_threads = 32 * n_dh
    nsteps = (int(selected_blocks) + 7) // 8 + 1
    return {
        "heads": h,
        "kv_heads": hkv,
        "gqa": gqa,
        "rows": s,
        "head_dim": d,
        "ratio": int(ratio),
        "n_splits": ns,
        "ndh": n_dh,
        "pass1_threads": p1_threads,
        "pass2_threads": _PASS2_THREADS,
        "pass1_tgs": (s, hkv, ns),
        "pass1_total_tgs": s * hkv * ns,
        "pass2_tgs": (1, h * s, 1),
        "pass2_total_tgs": h * s,
        "pass1_tg_bytes": (2 * 8 * 32 * 4) if n_dh == 2 else (2 * n_dh * 16 * 32 * 4),
        "n_steps": nsteps,
        "pacc_bytes_f32": h * s * ns * d * 4,
        "pml_bytes_f32": h * s * ns * 2 * 4,
        "dispatches": 2,
    }


def _check_base_qkv(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    min_gqa: int = 1,
    check_device: bool = True,
    require_proof: Optional[bool] = None,
) -> bool:
    if check_device and not available():
        return False
    if not (isinstance(q, mx.array) and isinstance(k, mx.array) and isinstance(v, mx.array)):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    need_proof = check_device if require_proof is None else bool(require_proof)
    if need_proof and not proof_admitted(q.dtype):
        return False
    b, hq, rows, hd = (int(x) for x in q.shape)
    kb, hkv, cap, kd = (int(x) for x in k.shape)
    if b != 1 or kb != 1 or hd != HEAD_DIM or kd != HEAD_DIM:
        return False
    if not (MIN_ROWS <= rows <= effective_max_rows()) or cap <= 0:
        return False
    if hkv <= 0 or hq <= 0 or (hq % hkv) != 0:
        return False
    gqa = hq // hkv
    if not (min_gqa <= gqa <= MAX_GQA):
        return False
    return tuple(int(x) for x in v.shape) == (1, hkv, cap, HEAD_DIM)


def serves_tokens(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    *,
    min_gqa: int = 1,
    check_device: bool = True,
    require_proof: Optional[bool] = None,
) -> bool:
    """True when split-K M5 NAX verify serves ``(q, k, v, token_idx, token_ok)``."""
    if not _check_base_qkv(
        q, k, v, min_gqa=min_gqa, check_device=check_device, require_proof=require_proof
    ):
        return False
    if not (isinstance(token_idx, mx.array) and isinstance(token_ok, mx.array)):
        return False
    rows = int(q.shape[2])
    if token_idx.ndim == 2:
        if int(token_idx.shape[0]) != rows:
            return False
        k_len = int(token_idx.shape[1])
        ok_match = token_ok.ndim == 2 and tuple(int(x) for x in token_ok.shape) == (rows, k_len)
    elif token_idx.ndim == 3:
        if int(token_idx.shape[0]) != 1 or int(token_idx.shape[1]) != rows:
            return False
        k_len = int(token_idx.shape[2])
        ok_match = token_ok.ndim == 3 and tuple(int(x) for x in token_ok.shape) == (1, rows, k_len)
    else:
        return False
    return ok_match and k_len > 0


def serves_blocks(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    compress_ratio: int = RATIO,
    min_gqa: int = 1,
    check_device: bool = True,
    require_proof: Optional[bool] = None,
) -> bool:
    """True when split-K M5 NAX verify serves block-indexed selections."""
    if int(compress_ratio) != RATIO:
        return False
    return serves_tokens(
        q,
        k,
        v,
        block_ids,
        block_valid,
        min_gqa=min_gqa,
        check_device=check_device,
        require_proof=require_proof,
    )


def serves_dense(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    gate: mx.array,
    *,
    min_gqa: int = 8,
    min_kv_capacity: int = 257,
    check_device: bool = True,
    require_proof: Optional[bool] = None,
) -> bool:
    """True when split-K M5 NAX verify serves dense causal verify + gate."""
    if not _check_base_qkv(
        q, k, v, min_gqa=min_gqa, check_device=check_device, require_proof=require_proof
    ):
        return False
    if not isinstance(gate, mx.array) or gate.dtype != q.dtype:
        return False
    if int(k.shape[2]) < int(min_kv_capacity):
        return False
    hq = int(q.shape[1])
    rows = int(q.shape[2])
    if gate.ndim == 4:
        return tuple(int(x) for x in gate.shape) == (1, rows, hq, HEAD_DIM)
    if gate.ndim == 3:
        return tuple(int(x) for x in gate.shape) == (1, rows, hq * HEAD_DIM)
    return False


# ---------------------------------------------------------------------------
# Pass 1: Split-K M5 NAX Attention (64 threads/TG, 2,048 B TG memory)
# ---------------------------------------------------------------------------
# MODE 0: block_ids [S, K_blk] + block_valid [S, K_blk] + causal tail (ratio=4)
# MODE 1: token_idx [S, K_sel] + token_ok [S, K_sel]
# MODE 2: dense causal (kv_len in params[0], total rows in q_shape[2])

_PASS1_HEADER = _METAL["_PASS1_HEADER"]

_PASS1_SOURCE = _METAL["_PASS1_SOURCE"]

# ---------------------------------------------------------------------------
# Pass 2: LSE Merge (256 threads/TG, 1 thread per head dim d in 0..255)
# ---------------------------------------------------------------------------

_MERGE_HEADER = """
#include <metal_stdlib>
using namespace metal;

template <typename U>
inline U qsv_exact_sigmoid(U v) {
    const U one = static_cast<U>(1.0f);
    const U yv = one / (one + static_cast<U>(metal::precise::exp(metal::abs(float(v)))));
    return (v < static_cast<U>(0.0f)) ? yv : (one - yv);
}
"""

_MERGE_PLAIN_SOURCE = _METAL["_MERGE_PLAIN_SOURCE"]

_MERGE_GATED_SOURCE = _METAL["_MERGE_GATED_SOURCE"]


@lru_cache(maxsize=16)
def _pass1_kernel(ndh: int = 2, use_tree: bool = False, nt_kv: bool = False):
    inputs = ["q", "k", "v", "idx_buf", "idx_valid", "params"]
    if use_tree:
        inputs.append("ancestors_u32")
    suffix = ""
    if ndh != 2:
        suffix += f"_ndh{ndh}"
    if use_tree:
        suffix += "_tree"
    if nt_kv:
        suffix += "_nt"
    defs = (
        f"#define QSV_NDH {int(ndh)}\n"
        f"#define QSV_USE_TREE {1 if use_tree else 0}\n"
        f"#define QSV_NT_KV {'true' if nt_kv else 'false'}\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_nax_split_verify_p1{suffix}",
        input_names=inputs,
        output_names=["pacc", "pml"],
        header=defs + _PASS1_HEADER,
        source=_PASS1_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _merge_plain_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_qsa_nax_split_verify_merge",
        input_names=["pacc", "pml"],
        output_names=["out"],
        header=_MERGE_HEADER,
        source=_MERGE_PLAIN_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _merge_gated_kernel(has_table: bool):
    inputs = ["pacc", "pml", "gate", "gate_table"] if has_table else ["pacc", "pml", "gate"]
    tag = "lut" if has_table else "reg"
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_nax_split_verify_merge_gated_{tag}",
        input_names=inputs,
        output_names=["out"],
        header=_MERGE_HEADER + f"#define QSV_HAS_TABLE {1 if has_table else 0}\n",
        source=_MERGE_GATED_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _dummy_i32_2d() -> mx.array:
    return mx.zeros((1, 1), dtype=mx.int32)


@lru_cache(maxsize=2)
def _dummy_bool_2d() -> mx.array:
    return mx.zeros((1, 1), dtype=mx.bool_)


def _require_nax(op_name: str) -> None:
    if not nax_detect.nax_available():
        raise RuntimeError(f"{op_name} requires Apple M5+ NAX tensor units")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(f"{op_name} requires an active Metal GPU")


def _normalize_2d_sel(arr: mx.array, rows: int, name: str) -> mx.array:
    if arr.ndim == 2 and int(arr.shape[0]) == rows:
        return arr
    if arr.ndim == 3 and int(arr.shape[0]) == 1 and int(arr.shape[1]) == rows:
        return arr.reshape((rows, int(arr.shape[2])))
    raise ValueError(f"{name} must have shape ({rows}, K) or (1, {rows}, K), got {tuple(arr.shape)}")


def _run_pass1(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    idx_2d: mx.array,
    ok_2d: mx.array,
    params: mx.array,
    *,
    mode: int,
    scale: float,
    n_splits: int,
    ndh: Optional[int] = None,
    nontemporal_kv: Optional[bool] = None,
    ancestors_u32: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    _, hq, rows, _ = (int(x) for x in q.shape)
    hkv = int(k.shape[1])
    cap = int(k.shape[2])
    gqa = hq // hkv
    eff_ndh = choose_ndh(capacity=cap, gqa=gqa, ndh=ndh)
    eff_nt = nontemporal_kv_enabled(cap, nontemporal_kv)
    use_tree = ancestors_u32 is not None
    p1_threads = 32 * eff_ndh
    scale_log2_bits = _f32_bits(float(scale) * _LOG2E)
    inputs: list[mx.array] = [q, k, v, idx_2d, ok_2d, params]
    if use_tree:
        assert ancestors_u32 is not None
        inputs.append(ancestors_u32)
    pacc, pml = _pass1_kernel(eff_ndh, use_tree, eff_nt)(
        inputs=inputs,
        template=[
            ("T", q.dtype),
            ("GQA", gqa),
            ("MODE", int(mode)),
            ("NSPLIT", int(n_splits)),
            ("SCALE_LOG2_BITS", scale_log2_bits),
        ],
        grid=(rows * p1_threads, hkv, int(n_splits)),
        threadgroup=(p1_threads, 1, 1),
        output_shapes=[
            (hq, rows, int(n_splits), HEAD_DIM),
            (hq, rows, int(n_splits), 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    return pacc, pml


def qsa_nax_split_verify_tokens(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    *,
    scale: float,
    n_splits: Optional[int] = None,
    output_dtype: Optional[mx.Dtype] = None,
    ndh: Optional[int] = None,
    nontemporal_kv: Optional[bool] = None,
    ancestors_u32: Optional[mx.array] = None,
    anchor_pos: Optional[int | mx.array] = None,
) -> mx.array:
    """Split-K M5 NAX sparse verify attention over ``token_idx`` / ``token_ok``.

    Returns ``[1, Hq, S, 256]`` in ``output_dtype`` (default ``q.dtype``).
    When ``ancestors_u32: [S] uint32`` is provided, keys with ``t >= anchor_pos``
    require bit ``(t - anchor_pos)`` of ``ancestors_u32[row]`` set.
    """
    _require_nax("qsa_nax_split_verify_tokens")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    if not serves_tokens(q, k, v, token_idx, token_ok, check_device=False):
        raise ValueError(
            f"unsupported qsa_nax_split_verify_tokens geometry: q={tuple(q.shape)}/{q.dtype}, "
            f"k={tuple(k.shape)}/{k.dtype}, token_idx={tuple(token_idx.shape)}"
        )
    _, hq, rows, _ = (int(x) for x in q.shape)
    out_dt = q.dtype if output_dtype is None else output_dtype
    if out_dt not in _OUT_DTYPES:
        raise TypeError(f"unsupported output_dtype {out_dt}")
    if ancestors_u32 is not None:
        _validate_ancestors_u32(ancestors_u32, rows)
        if anchor_pos is None:
            raise ValueError("anchor_pos is required when ancestors_u32 is provided")
        params = _pack_params_2(anchor_pos, 0)
    else:
        params = _pack_params_2(0, 0)
    idx_2d = _normalize_2d_sel(token_idx, rows, "token_idx").astype(mx.int32)
    ok_2d = _normalize_2d_sel(token_ok, rows, "token_ok").astype(mx.bool_)
    ns = choose_n_splits(rows, n_splits=n_splits)

    pacc, pml = _run_pass1(
        q, k, v, idx_2d, ok_2d, params,
        mode=1, scale=scale, n_splits=ns,
        ndh=ndh, nontemporal_kv=nontemporal_kv, ancestors_u32=ancestors_u32,
    )
    (out,) = _merge_plain_kernel()(
        inputs=[pacc, pml],
        template=[("OUT_T", out_dt), ("NSPLIT", ns)],
        grid=(_PASS2_THREADS, hq * rows, 1),
        threadgroup=(_PASS2_THREADS, 1, 1),
        output_shapes=[(1, hq, rows, HEAD_DIM)],
        output_dtypes=[out_dt],
    )
    _bump("token_calls")
    return out


def qsa_nax_split_verify_blocks(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    scale: float,
    compress_ratio: int = RATIO,
    n_splits: Optional[int] = None,
    output_dtype: Optional[mx.Dtype] = None,
    ndh: Optional[int] = None,
    nontemporal_kv: Optional[bool] = None,
    ancestors_u32: Optional[mx.array] = None,
    anchor_pos: Optional[int | mx.array] = None,
) -> mx.array:
    """Split-K M5 NAX sparse verify attention over 4-token block selections + causal tail.

    Returns ``[1, Hq, S, 256]`` in ``output_dtype`` (default ``q.dtype``).
    """
    _require_nax("qsa_nax_split_verify_blocks")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    if not serves_blocks(
        q, k, v, block_ids, block_valid, compress_ratio=compress_ratio, check_device=False
    ):
        raise ValueError(
            f"unsupported qsa_nax_split_verify_blocks geometry: q={tuple(q.shape)}/{q.dtype}, "
            f"k={tuple(k.shape)}/{k.dtype}, block_ids={tuple(block_ids.shape)}, ratio={compress_ratio}"
        )
    _, hq, rows, _ = (int(x) for x in q.shape)
    out_dt = q.dtype if output_dtype is None else output_dtype
    if out_dt not in _OUT_DTYPES:
        raise TypeError(f"unsupported output_dtype {out_dt}")
    if ancestors_u32 is not None:
        _validate_ancestors_u32(ancestors_u32, rows)
        eff_anc = pos_start if anchor_pos is None else anchor_pos
        params = _pack_params_3(pos_start, total_tokens, eff_anc)
    else:
        params = _pack_params_2(pos_start, total_tokens)
    ids_2d = _normalize_2d_sel(block_ids, rows, "block_ids").astype(mx.int32)
    val_2d = _normalize_2d_sel(block_valid, rows, "block_valid").astype(mx.bool_)
    ns = choose_n_splits(rows, n_splits=n_splits)

    pacc, pml = _run_pass1(
        q, k, v, ids_2d, val_2d, params,
        mode=0, scale=scale, n_splits=ns,
        ndh=ndh, nontemporal_kv=nontemporal_kv, ancestors_u32=ancestors_u32,
    )
    (out,) = _merge_plain_kernel()(
        inputs=[pacc, pml],
        template=[("OUT_T", out_dt), ("NSPLIT", ns)],
        grid=(_PASS2_THREADS, hq * rows, 1),
        threadgroup=(_PASS2_THREADS, 1, 1),
        output_shapes=[(1, hq, rows, HEAD_DIM)],
        output_dtypes=[out_dt],
    )
    _bump("block_calls")
    return out


def qsa_nax_split_verify_dense(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    gate: mx.array,
    *,
    scale: float,
    kv_len: Optional[int | mx.array] = None,
    n_splits: Optional[int] = None,
    gate_table: Optional[mx.array] = None,
    ndh: Optional[int] = None,
    nontemporal_kv: Optional[bool] = None,
    ancestors_u32: Optional[mx.array] = None,
    anchor_pos: Optional[int | mx.array] = None,
) -> mx.array:
    """Split-K M5 NAX dense causal verify attention + exact ``sigmoid(gate)`` -> ``[1, S, Hq*256]``."""
    _require_nax("qsa_nax_split_verify_dense")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    if not serves_dense(q, k, v, gate, min_gqa=1, min_kv_capacity=1, check_device=False):
        raise ValueError(
            f"unsupported qsa_nax_split_verify_dense geometry: q={tuple(q.shape)}/{q.dtype}, "
            f"k={tuple(k.shape)}/{k.dtype}, gate={tuple(gate.shape)}/{gate.dtype}"
        )
    _, hq, rows, _ = (int(x) for x in q.shape)
    cap = int(k.shape[2])
    dtype = q.dtype
    gate_4d = gate if gate.ndim == 4 else gate.reshape((1, rows, hq, HEAD_DIM))
    has_table = gate_table is not None
    if has_table:
        assert gate_table is not None
        if gate_table.ndim != 1 or int(gate_table.shape[0]) != (1 << 16) or gate_table.dtype != dtype:
            raise ValueError(
                f"gate_table must be (65536,) {dtype}, got {tuple(gate_table.shape)} {gate_table.dtype}"
            )
    kv_val = cap if kv_len is None else kv_len
    if ancestors_u32 is not None:
        _validate_ancestors_u32(ancestors_u32, rows)
        if anchor_pos is None:
            params = _pack_params_3(kv_val, 0, 0)
        else:
            params = _pack_params_3(kv_val, 1, anchor_pos)
    else:
        params = _pack_params_2(kv_val, 0)
    ns = choose_n_splits(rows, n_splits=n_splits)

    pacc, pml = _run_pass1(
        q, k, v, _dummy_i32_2d(), _dummy_bool_2d(), params,
        mode=2, scale=scale, n_splits=ns,
        ndh=ndh, nontemporal_kv=nontemporal_kv, ancestors_u32=ancestors_u32,
    )
    m_inputs = [pacc, pml, gate_4d, gate_table] if has_table else [pacc, pml, gate_4d]
    (out,) = _merge_gated_kernel(has_table)(
        inputs=m_inputs,
        template=[("T", dtype), ("NSPLIT", ns), ("HQ", hq), ("ROWS", rows)],
        grid=(_PASS2_THREADS, hq * rows, 1),
        threadgroup=(_PASS2_THREADS, 1, 1),
        output_shapes=[(1, rows, hq * HEAD_DIM)],
        output_dtypes=[dtype],
    )
    _bump("dense_calls")
    return out
