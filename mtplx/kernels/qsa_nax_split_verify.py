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
- In default lossless mode, strictly gated on ``qsa_rows_attend.nax_split_proved()``
  (Class A bit-equality proof on this GPU). Opt-in S-Mode or an explicit
  ``MTPLX_QSA_NAX_SPLIT_VERIFY=1`` toggle enables split-K for benchmarking, and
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
    """Return True when split-K verify is authorized for serving dispatch.

    Default lossless execution strictly requires ``qsa_rows_attend.nax_split_proved(dtype)``
    so FP16 never inherits BF16's rounding verdict. Opt-in S-Mode scopes or an
    explicit ``MTPLX_QSA_NAX_SPLIT_VERIFY=1`` allow benchmarking while
    ``MTPLX_QSA_NAX_SPLIT_VERIFY=0`` always disables dispatch.
    """
    if not enabled():
        return False
    if explicitly_enabled() or smode_active():
        return True
    from mtplx.kernels.qsa_rows_attend import nax_split_proved

    return nax_split_proved(dtype)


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

_PASS1_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#ifndef QSV_NDH
#define QSV_NDH 2
#endif
#ifndef QSV_USE_TREE
#define QSV_USE_TREE 0
#endif
#ifndef QSV_NT_KV
#define QSV_NT_KV false
#endif

#define QSV_UNROLL _Pragma("clang loop unroll(full)")

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define QSV_HAS_NT 1
#endif
#endif

inline short2 qsv_lane_coord(ushort lane) {
    const short q = short(lane >> 2);
    const short r = (q & 4) | ((short(lane) >> 1) & 3);
    const short c = ((q & 2) | (short(lane) & 1)) * 4;
    return short2{c, r};
}

template <typename E>
struct QsvVec8 {
    vec<E, 8> e;
};

template <typename E>
inline bool qsv_is_16b_aligned(const device E* ptr) {
    return (reinterpret_cast<size_t>(ptr) & 15u) == 0u;
}

template <typename E>
inline bool qsv_is_16b_aligned(const constant E* ptr) {
    return (reinterpret_cast<size_t>(ptr) & 15u) == 0u;
}

template <typename E, bool NT = false>
inline QsvVec8<E> qsv_load16b(const device E* p) {
#if defined(QSV_HAS_NT)
    const uint4 raw = NT
        ? __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(p))
        : *reinterpret_cast<const device uint4*>(p);
#else
    const uint4 raw = *reinterpret_cast<const device uint4*>(p);
#endif
    QsvVec8<E> out;
    const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
    const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
    QSV_UNROLL for (short i = 0; i < 4; ++i) {
        out.e[i] = lo[i];
        out.e[4 + i] = hi[i];
    }
    return out;
}

template <typename E, bool NT = false>
inline QsvVec8<E> qsv_load16b(const constant E* p) {
    const uint4 raw = *reinterpret_cast<const constant uint4*>(p);
    QsvVec8<E> out;
    const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
    const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
    QSV_UNROLL for (short i = 0; i < 4; ++i) {
        out.e[i] = lo[i];
        out.e[4 + i] = hi[i];
    }
    return out;
}

template <typename E, bool NT = false, typename Ptr>
inline QsvVec8<E> qsv_load8(Ptr base, size_t at, size_t d_stride, bool vec16) {
    if (vec16) {
        return qsv_load16b<E, NT>(base + at);
    }
    QsvVec8<E> out;
    if (d_stride == 1u) {
        QSV_UNROLL for (short i = 0; i < 8; ++i) {
            out.e[i] = base[at + size_t(i)];
        }
        return out;
    }
    QSV_UNROLL for (short i = 0; i < 8; ++i) {
        out.e[i] = base[at + size_t(i) * d_stride];
    }
    return out;
}

#if QSV_USE_TREE
#define QSV_APPLY_TREE_MASK(_OK, _TOK)                                                  \\
    if ((_OK) && (_TOK) >= tree_anchor) {                                               \\
        const uint _rel = uint((_TOK) - tree_anchor);                                   \\
        if (_rel >= uint(rows) || _rel >= 32u || (((tree_anc >> _rel) & 1u) == 0u)) {   \\
            (_OK) = false;                                                              \\
        }                                                                               \\
    }
#else
#define QSV_APPLY_TREE_MASK(_OK, _TOK)
#endif

#define QSV_RESOLVE_STEP(ST, OUT_MASK, OUT_TOK)                                         \\
    {                                                                                   \\
        bool _ok = false;                                                               \\
        int _tok = last_valid_cap;                                                      \\
        if constexpr (MODE == 0) {                                                      \\
            if ((ST) == num_blk_steps) {                                                \\
                const int _t = tail_start + int(lane);                                  \\
                if (int(lane) < tail_count && _t >= 0 && _t < total_toks && _t < cap) { \\
                    _ok = true;                                                         \\
                    _tok = _t;                                                          \\
                }                                                                       \\
            } else {                                                                    \\
                const int _lb = int(lane) >> 2;                                         \\
                const int _wi = int(lane) & 3;                                          \\
                const int _bs = (ST) * 8 + _lb;                                         \\
                if (_bs < sel_len) {                                                    \\
                    if (bool(idx_valid[ok_row_base + size_t(_bs) * ok_st])) {           \\
                        const int _bid = int(idx_buf[id_row_base + size_t(_bs) * id_st]); \\
                        if (_bid >= 0 && _bid < complete_blocks) {                      \\
                            const int _t = _bid * 4 + _wi;                              \\
                            if (_t < cap) {                                             \\
                                _ok = true;                                             \\
                                _tok = _t;                                              \\
                            }                                                           \\
                        }                                                               \\
                    }                                                                   \\
                }                                                                       \\
            }                                                                           \\
        } else if constexpr (MODE == 1) {                                               \\
            const int _slot = (ST) * 32 + int(lane);                                    \\
            if (_slot < sel_len) {                                                      \\
                if (bool(idx_valid[ok_row_base + size_t(_slot) * ok_st])) {             \\
                    const int _t = int(idx_buf[id_row_base + size_t(_slot) * id_st]);   \\
                    if (_t >= 0 && _t < cap) {                                          \\
                        _ok = true;                                                     \\
                        _tok = _t;                                                      \\
                    }                                                                   \\
                }                                                                       \\
            }                                                                           \\
        } else {                                                                        \\
            const int _t = (ST) * 32 + int(lane);                                       \\
            if (_t < dense_valid_end && _t < cap) {                                     \\
                _ok = true;                                                             \\
                _tok = _t;                                                              \\
            }                                                                           \\
        }                                                                               \\
        QSV_APPLY_TREE_MASK(_ok, _tok)                                                  \\
        const uint _bm = uint(simd_vote::vote_t(simd_ballot(_ok)));                     \\
        (OUT_MASK) = _bm;                                                               \\
        if (_bm != 0u) {                                                                \\
            const int _first = simd_shuffle(_tok, ushort(metal::ctz(_bm)));             \\
            (OUT_TOK) = _ok ? _tok : _first;                                            \\
        } else {                                                                        \\
            (OUT_TOK) = last_valid_cap;                                                 \\
        }                                                                               \\
    }

#define QSV_PV_GROUP(GRP, DEST)                                                         \\
    {                                                                                   \\
        const size_t _goff = size_t((GRP) * 32) * v_d_st;                               \\
        const QsvVec8<T> _v0 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at0 + _goff, v_d_st, v_vec16); \\
        const QsvVec8<T> _v1 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at1 + _goff, v_d_st, v_vec16); \\
        QSV_UNROLL for (short _e = 0; _e < 8; ++_e) {                                   \\
            const short _at = (_e >> 2) * 8 + (_e & 3);                                 \\
            pv_b[_at] = _v0.e[_e];                                                      \\
            pv_b[_at + 4] = _v1.e[_e];                                                  \\
            pv_b[16 + _at] = _v0.e[_e];                                                 \\
            pv_b[16 + _at + 4] = _v1.e[_e];                                             \\
            pv_a[_e] = p_hi[_e];                                                        \\
            pv_a[8 + _e] = p_lo[_e];                                                    \\
        }                                                                               \\
        mm_pv.run(pv_a, pv_b, DEST);                                                    \\
        if (has_hi_half) {                                                              \\
            const QsvVec8<T> _v2 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at2 + _goff, v_d_st, v_vec16); \\
            const QsvVec8<T> _v3 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at3 + _goff, v_d_st, v_vec16); \\
            QSV_UNROLL for (short _e = 0; _e < 8; ++_e) {                               \\
                const short _at = (_e >> 2) * 8 + (_e & 3);                             \\
                pv_b[_at] = _v2.e[_e];                                                  \\
                pv_b[_at + 4] = _v3.e[_e];                                              \\
                pv_b[16 + _at] = _v2.e[_e];                                             \\
                pv_b[16 + _at + 4] = _v3.e[_e];                                         \\
                pv_a[_e] = p_hi[8 + _e];                                                \\
                pv_a[8 + _e] = p_lo[8 + _e];                                            \\
            }                                                                           \\
            mm_pv.run(pv_a, pv_b, DEST);                                                \\
        }                                                                               \\
    }

#define QSV_RESCALE(DEST)                                                               \\
    QSV_UNROLL for (short _c = 0; _c < 4; ++_c) {                                       \\
        DEST[_c] *= factor[0];                                                          \\
        DEST[4 + _c] *= factor[1];                                                      \\
        DEST[8 + _c] *= factor[0];                                                      \\
        DEST[12 + _c] *= factor[1];                                                     \\
    }

#define QSV_STORE_PART(GRP, DEST)                                                       \\
    {                                                                                   \\
        float4 _lo, _hi;                                                                \\
        QSV_UNROLL for (short _c = 0; _c < 4; ++_c) {                                   \\
            _lo[_c] = DEST[rp * 4 + _c];                                                \\
            _hi[_c] = DEST[8 + rp * 4 + _c];                                            \\
        }                                                                               \\
        device float* _dst = pacc + part_base + size_t((GRP) * 32 + 2 * int(sc.x));     \\
        *reinterpret_cast<device float4*>(_dst) = _lo;                                  \\
        *reinterpret_cast<device float4*>(_dst + 4) = _hi;                              \\
    }
"""

_PASS1_SOURCE = r"""
    constexpr int D = 256;
    constexpr int PART_D = D / QSV_NDH;       // 128 (NDH=2) or 64 (NDH=4)
    constexpr int QK_ITERS = PART_D / 32;     // 4 (NDH=2) or 2 (NDH=4)
    constexpr int NGROUPS = PART_D / 32;      // 4 (NDH=2) or 2 (NDH=4)

    // Grid layout: (S * (32 * QSV_NDH), KVH, NSPLIT) with TG = (32 * QSV_NDH, 1, 1).
    const uint tid = thread_position_in_threadgroup.x;
    const uint dh = tid >> 5;                 // 0..QSV_NDH-1
    const ushort lane = ushort(tid & 31u);
    const int part_base_d = int(dh) * PART_D;

    const int row = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int split = int(threadgroup_position_in_grid.z);

    const int q_heads = int(q_shape[1]);
    const int rows = int(q_shape[2]);
    const int cap = int(k_shape[2]);
    const int last_valid_cap = (cap > 0) ? (cap - 1) : 0;
    const int q_head_base = kvh * GQA;
    const short2 sc = qsv_lane_coord(lane);

    int sel_len = 0;
    int complete_blocks = 0;
    int tail_start = 0;
    int tail_count = 0;
    int total_toks = 0;
    int num_blk_steps = 0;
    int dense_valid_end = 0;
    int nsteps = 0;
#if QSV_USE_TREE
    int tree_anchor = 0;
    const uint tree_anc = (row < rows) ? ancestors_u32[size_t(row) * size_t(ancestors_u32_strides[0])] : 0u;
#endif

    if constexpr (MODE == 0) {
        sel_len = int(idx_buf_shape[1]);
        const int pos_start = int(params[0]);
        total_toks = int(params[1]);
#if QSV_USE_TREE
        tree_anchor = int(params[2]);
        const int qpos = pos_start + rows - 1;
#else
        const int qpos = pos_start + row;
#endif
        complete_blocks = (qpos >= 0) ? ((qpos + 1) / 4) : 0;
        tail_start = complete_blocks * 4;
        tail_count = metal::max(0, metal::min(qpos + 1, total_toks) - tail_start);
        num_blk_steps = (sel_len + 7) / 8;
        nsteps = num_blk_steps + (tail_count > 0 ? 1 : 0);
    } else if constexpr (MODE == 1) {
        sel_len = int(idx_buf_shape[1]);
#if QSV_USE_TREE
        tree_anchor = int(params[0]);
#endif
        nsteps = (sel_len + 31) / 32;
    } else {
        const int kv_len = metal::min(int(params[0]), cap);
#if QSV_USE_TREE
        tree_anchor = (int(params[1]) != 0) ? int(params[2]) : (kv_len - rows);
        dense_valid_end = metal::max(0, kv_len);
#else
        const int q_max_t = kv_len - rows + row;
        dense_valid_end = (q_max_t < 0) ? 0 : metal::min(q_max_t + 1, kv_len);
#endif
        nsteps = (dense_valid_end + 31) / 32;
    }

    const int s_lo = (split * nsteps) / NSPLIT;
    const int s_hi = ((split + 1) * nsteps) / NSPLIT;

    // Fast empty-split exit: avoid loading Q fragments when this split has no steps.
    if (s_lo >= s_hi) {
        QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * 8;
            if (m_row >= GQA) continue;
            const int qh = q_head_base + m_row;
            const size_t ml_slot = (size_t(qh) * size_t(rows) + size_t(row)) * size_t(NSPLIT) + size_t(split);
            if (dh == 0u && sc.x == 0) {
                pml[ml_slot * 2u + 0u] = -INFINITY;
                pml[ml_slot * 2u + 1u] = 0.0f;
            }
            const size_t part_base = ml_slot * size_t(D) + size_t(part_base_d) + size_t(2 * int(sc.x));
            QSV_UNROLL for (int g = 0; g < NGROUPS; ++g) {
                device float* dst = pacc + part_base + size_t(g * 32);
                *reinterpret_cast<device float4*>(dst) = float4(0.0f);
                *reinterpret_cast<device float4*>(dst + 4) = float4(0.0f);
            }
        }
        return;
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<half, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<half, T, float>();

    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#if QSV_NDH == 2
    auto out_2 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_3 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#endif
    QSV_UNROLL for (short e = 0; e < 16; ++e) {
        out_0[e] = 0.0f;
        out_1[e] = 0.0f;
#if QSV_NDH == 2
        out_2[e] = 0.0f;
        out_3[e] = 0.0f;
#endif
    }

    const size_t q_d_st = size_t(q_strides[3]);
    const size_t k_d_st = size_t(k_strides[3]);
    const size_t v_d_st = size_t(v_strides[3]);
    const size_t k_r_st = size_t(k_strides[2]);
    const size_t v_r_st = size_t(v_strides[2]);

    const bool q_vec16 = (q_d_st == 1u)
        && ((size_t(q_strides[1]) & 7u) == 0u)
        && ((size_t(q_strides[2]) & 7u) == 0u)
        && qsv_is_16b_aligned(q);
    const bool k_vec16 = (k_d_st == 1u)
        && ((size_t(k_strides[1]) & 7u) == 0u)
        && ((k_r_st & 7u) == 0u)
        && qsv_is_16b_aligned(k);
    const bool v_vec16 = (v_d_st == 1u)
        && ((size_t(v_strides[1]) & 7u) == 0u)
        && ((v_r_st & 7u) == 0u)
        && qsv_is_16b_aligned(v);

    const int lane_dim = part_base_d + 2 * int(sc.x);
    auto k_lane = k + size_t(kvh) * size_t(k_strides[1]) + size_t(lane_dim) * k_d_st;
    auto v_lane = v + size_t(kvh) * size_t(v_strides[1]) + size_t(lane_dim) * v_d_st;

    // Load lane-permuted Q fragments once for this (row, kv_head, split).
    T q_frag[QK_ITERS][16];
    QSV_UNROLL for (int it = 0; it < QK_ITERS; ++it) {
        QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * 8;
            QsvVec8<T> qv;
            if (m_row < GQA) {
                const int qh = q_head_base + m_row;
                auto q_ptr = q + size_t(qh) * size_t(q_strides[1])
                               + size_t(row) * size_t(q_strides[2])
                               + size_t(lane_dim) * q_d_st;
                qv = qsv_load8<T>(q_ptr, size_t(it * 32) * q_d_st, q_d_st, q_vec16);
            } else {
                QSV_UNROLL for (short e = 0; e < 8; ++e) {
                    qv.e[e] = T(0);
                }
            }
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                q_frag[it][(e >> 2) * 8 + rp * 4 + (e & 3)] = qv.e[e];
            }
        }
    }

    const size_t id_row_base = (MODE < 2) ? (size_t(row) * size_t(idx_buf_strides[0])) : 0u;
    const size_t ok_row_base = (MODE < 2) ? (size_t(row) * size_t(idx_valid_strides[0])) : 0u;
    const size_t id_st = (MODE < 2) ? size_t(idx_buf_strides[1]) : 0u;
    const size_t ok_st = (MODE < 2) ? size_t(idx_valid_strides[1]) : 0u;

#if QSV_NDH == 2
    // Compact 2,048 B cross-simdgroup score exchange (preserves max TG residency).
    threadgroup float xchg[2][8 * 32];
#else
    // Double-buffered 16 KiB cross-simdgroup score exchange: 1 barrier per 32-key tile.
    threadgroup float xchg[2][QSV_NDH][16 * 32];
    uint xchg_par = 0u;
#endif

    float row_max[2] = {-INFINITY, -INFINITY};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));

    // 1-step-ahead metadata prefetch.
    uint cur_mask = 0u;
    int cur_tok = last_valid_cap;
    QSV_RESOLVE_STEP(s_lo, cur_mask, cur_tok)

    for (int st = s_lo; st < s_hi; ++st) {
        uint next_mask = 0u;
        int next_tok = last_valid_cap;
        if (st + 1 < s_hi) {
            QSV_RESOLVE_STEP(st + 1, next_mask, next_tok)
        }

        const uint tile_mask = cur_mask;
        const int safe_tok = cur_tok;
        cur_mask = next_mask;
        cur_tok = next_tok;

        if (tile_mask == 0u) {
            continue;
        }

        const int tok0 = simd_shuffle(safe_tok, ushort(sc.y));
        const int tok1 = simd_shuffle(safe_tok, ushort(sc.y + 8));
        const int tok2 = simd_shuffle(safe_tok, ushort(16 + sc.y));
        const int tok3 = simd_shuffle(safe_tok, ushort(16 + sc.y + 8));

        const size_t k_at0 = size_t(tok0) * k_r_st;
        const size_t k_at1 = size_t(tok1) * k_r_st;
        const size_t k_at2 = size_t(tok2) * k_r_st;
        const size_t k_at3 = size_t(tok3) * k_r_st;
        const size_t v_at0 = size_t(tok0) * v_r_st;
        const size_t v_at1 = size_t(tok1) * v_r_st;
        const size_t v_at2 = size_t(tok2) * v_r_st;
        const size_t v_at3 = size_t(tok3) * v_r_st;

        // 4 iterations of 16x32x32 NAX matmul2d across 128 head dims.
        QSV_UNROLL for (short e = 0; e < 16; ++e) {
            qk_c[e] = 0.0f;
        }
        QSV_UNROLL for (int it = 0; it < QK_ITERS; ++it) {
            QSV_UNROLL for (short e = 0; e < 16; ++e) {
                qk_a[e] = q_frag[it][e];
            }
            const size_t d_off = size_t(it * 32) * k_d_st;
            const QsvVec8<T> l0 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at0 + d_off, k_d_st, k_vec16);
            const QsvVec8<T> l1 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at1 + d_off, k_d_st, k_vec16);
            const QsvVec8<T> l2 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at2 + d_off, k_d_st, k_vec16);
            const QsvVec8<T> l3 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at3 + d_off, k_d_st, k_vec16);
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                const short dst_base = (e >> 2) * 16 + (e & 3);
                qk_b[dst_base + 0] = l0.e[e];
                qk_b[dst_base + 4] = l1.e[e];
                qk_b[dst_base + 8] = l2.e[e];
                qk_b[dst_base + 12] = l3.e[e];
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        const bool has_hi_half = ((tile_mask >> 16u) != 0u);
        float scores[16];
#if QSV_NDH == 2
        const uint my_off = uint(lane) * 8u;
        const uint other = 1u - dh;
        QSV_UNROLL for (short e = 0; e < 8; ++e) {
            xchg[dh][my_off + uint(e)] = qk_c[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        QSV_UNROLL for (short e = 0; e < 8; ++e) {
            scores[e] = qk_c[e] + xchg[other][my_off + uint(e)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_hi_half) {
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                xchg[dh][my_off + uint(e)] = qk_c[8 + e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                scores[8 + e] = qk_c[8 + e] + xchg[other][my_off + uint(e)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                scores[8 + e] = -INFINITY;
            }
        }
#else
        const uint my_off = uint(lane) * 16u;
        threadgroup float* my_xchg = &xchg[xchg_par][dh][my_off];
        QSV_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            *reinterpret_cast<threadgroup float4*>(my_xchg + uint(q4) * 4u) = float4(
                qk_c[q4 * 4 + 0], qk_c[q4 * 4 + 1], qk_c[q4 * 4 + 2], qk_c[q4 * 4 + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Deterministic ascending sum across od=0..QSV_NDH-1 so every SG observes identical bits.
        QSV_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            float4 acc4 = *reinterpret_cast<const threadgroup float4*>(&xchg[xchg_par][0][my_off + uint(q4) * 4u]);
            QSV_UNROLL for (uint od = 1u; od < uint(QSV_NDH); ++od) {
                acc4 += *reinterpret_cast<const threadgroup float4*>(&xchg[xchg_par][od][my_off + uint(q4) * 4u]);
            }
            scores[q4 * 4 + 0] = acc4.x;
            scores[q4 * 4 + 1] = acc4.y;
            scores[q4 * 4 + 2] = acc4.z;
            scores[q4 * 4 + 3] = acc4.w;
        }
        if (!has_hi_half) {
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                scores[8 + e] = -INFINITY;
            }
        }
        xchg_par ^= 1u;
#endif

        // Online base-2 FP32 softmax with NaN-safe empty/masked guard.
        float probs[16];
        float factor[2];
        QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * 8;
            const bool live_row = (m_row < GQA);
            float tile_max = -INFINITY;
            QSV_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSV_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool ok = live_row && (((tile_mask >> bit) & 1u) != 0u);
                    float sc_val = -INFINITY;
                    if (ok) {
                        float raw_score = scores[at];
                        if constexpr (MODE == 1) {
                            // Match stock _qsa_rows_gather_attention: matmul(q, k^T) rounds raw dots
                            // to T (e.g. BF16 256 and 257 both round to 256) before FP32 scaling.
                            raw_score = float(static_cast<T>(raw_score));
                        }
                        sc_val = raw_score * scale_log2;
                    }
                    probs[at] = sc_val;
                    tile_max = metal::max(tile_max, sc_val);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));

            const bool had_prev = (row_sum[rp] > 0.0f);
            const bool has_tile = (tile_max > -INFINITY);
            const float new_max = had_prev ? metal::max(row_max[rp], tile_max) : tile_max;
            const float corr = (had_prev && new_max > row_max[rp])
                ? fast::exp2(row_max[rp] - new_max)
                : 1.0f;
            factor[rp] = corr;

            float tile_sum = 0.0f;
            QSV_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSV_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool ok = live_row && has_tile && (((tile_mask >> bit) & 1u) != 0u);
                    const float p = ok ? fast::exp2(probs[at] - new_max) : 0.0f;
                    probs[at] = p;
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            if (has_tile) {
                row_max[rp] = new_max;
                row_sum[rp] = metal::fma(row_sum[rp], corr, tile_sum);
            }
        }

        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            QSV_RESCALE(out_0)
            QSV_RESCALE(out_1)
#if QSV_NDH == 2
            QSV_RESCALE(out_2)
            QSV_RESCALE(out_3)
#endif
        }

        // Two-term FP16 (hi + lo) probability split packed into a single 16x32x32 NAX PV op.
        half p_hi[16];
        half p_lo[16];
        QSV_UNROLL for (short e = 0; e < 16; ++e) {
            const half hi = half(probs[e]);
            p_hi[e] = hi;
            p_lo[e] = half(probs[e] - float(hi));
        }

        QSV_PV_GROUP(0, out_0)
        QSV_PV_GROUP(1, out_1)
#if QSV_NDH == 2
        QSV_PV_GROUP(2, out_2)
        QSV_PV_GROUP(3, out_3)
#endif
    }

    // Store unnormalized FP32 partials [H, S, NSPLIT, 256] and stats [H, S, NSPLIT, 2].
    (void)q_heads;
    QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
        const int m_row = int(sc.y) + int(rp) * 8;
        if (m_row >= GQA) continue;
        const int qh = q_head_base + m_row;
        const size_t ml_slot = (size_t(qh) * size_t(rows) + size_t(row)) * size_t(NSPLIT) + size_t(split);
        if (dh == 0u && sc.x == 0) {
            pml[ml_slot * 2u + 0u] = row_max[rp];
            pml[ml_slot * 2u + 1u] = row_sum[rp];
        }
        const size_t part_base = ml_slot * size_t(D) + size_t(part_base_d);
        QSV_STORE_PART(0, out_0)
        QSV_STORE_PART(1, out_1)
#if QSV_NDH == 2
        QSV_STORE_PART(2, out_2)
        QSV_STORE_PART(3, out_3)
#endif
    }
"""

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

_MERGE_PLAIN_SOURCE = r"""
    const uint d = thread_position_in_threadgroup.x;
    const size_t slot = size_t(threadgroup_position_in_grid.y);
    const device float* ml_base = pml + slot * size_t(NSPLIT) * 2u;
    const device float* o_base = pacc + slot * size_t(NSPLIT) * 256u + size_t(d);

    float m_max = -INFINITY;
    for (int sp = 0; sp < NSPLIT; ++sp) {
        if (ml_base[sp * 2 + 1] > 0.0f) {
            m_max = metal::max(m_max, ml_base[sp * 2 + 0]);
        }
    }

    float l_tot = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const float l_sp = ml_base[sp * 2 + 1];
            if (l_sp > 0.0f) {
                const float w = metal::precise::exp2(ml_base[sp * 2 + 0] - m_max);
                l_tot = metal::fma(l_sp, w, l_tot);
                acc = metal::fma(w, o_base[size_t(sp) * 256u], acc);
            }
        }
    }
    const float norm_val = (l_tot > 0.0f) ? metal::precise::divide(acc, l_tot) : 0.0f;
    out[slot * 256u + size_t(d)] = OUT_T(norm_val);
"""

_MERGE_GATED_SOURCE = r"""
    const uint d = thread_position_in_threadgroup.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint qh = slot / uint(ROWS);
    const uint row = slot - qh * uint(ROWS);

    const device float* ml_base = pml + size_t(slot) * size_t(NSPLIT) * 2u;
    const device float* o_base = pacc + size_t(slot) * size_t(NSPLIT) * 256u + size_t(d);

    float m_max = -INFINITY;
    for (int sp = 0; sp < NSPLIT; ++sp) {
        if (ml_base[sp * 2 + 1] > 0.0f) {
            m_max = metal::max(m_max, ml_base[sp * 2 + 0]);
        }
    }

    float l_tot = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const float l_sp = ml_base[sp * 2 + 1];
            if (l_sp > 0.0f) {
                const float w = metal::precise::exp2(ml_base[sp * 2 + 0] - m_max);
                l_tot = metal::fma(l_sp, w, l_tot);
                acc = metal::fma(w, o_base[size_t(sp) * 256u], acc);
            }
        }
    }
    const float norm_val = (l_tot > 0.0f) ? metal::precise::divide(acc, l_tot) : 0.0f;
    const T attn_val = static_cast<T>(norm_val);
    const size_t g_off = size_t(row) * size_t(gate_strides[1])
                       + size_t(qh) * size_t(gate_strides[2])
                       + size_t(d) * size_t(gate_strides[3]);
    const T gv = gate[g_off];
#if QSV_HAS_TABLE
    const T sig = gate_table[as_type<ushort>(gv)];
#else
    const T sig = qsv_exact_sigmoid(gv);
#endif
    const size_t out_off = (size_t(row) * size_t(HQ) + size_t(qh)) * 256u + size_t(d);
    out[out_off] = static_cast<T>(float(attn_val) * float(sig));
"""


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
