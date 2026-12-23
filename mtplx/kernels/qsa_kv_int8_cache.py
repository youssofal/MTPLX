# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Symmetric INT8 KV cache bank helper for QSA / ``TensorOffsetQSACache``.

Stores ``(k_i8, k_sc, v_i8, v_sc)`` as a 4-leaf fixed-capacity bank compatible
with ``mx.compile`` and single-CB ``ReplaySite`` buffer donation (zero host
syncs, zero ``.item()`` on dynamic ``mx.array`` offsets).

Memory footprint per layer is ``2 * Hkv * T_cap * (D + 4)`` bytes versus
``2 * Hkv * T_cap * (2 * D)`` bytes for BF16/FP16 (~1.97x smaller at ``D=256``,
~1.94x smaller at ``D=128``).

Exactness class: Class C (per-token per-head symmetric INT8, opt-in via
``MTPLX_QSA_KV_INT8`` in ``{0, 1, auto}``; default ``0`` / OFF until gated).
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import os
import threading

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels.kv_int8_nax_attend import (
    EXACTNESS_CLASS,
    NONTEMPORAL_MIN_KV,
    SUPPORTED_HEAD_DIMS,
    SUPPORTED_QUANT_DTYPES,
    append_kv_sym_int8,
    nontemporal_kv_enabled,
    quantize_kv_sym_int8,
)

__all__ = [
    "DEFAULT_STEP",
    "ENV_QSA_KV_INT8",
    "EXACTNESS_CLASS",
    "NONTEMPORAL_MIN_KV",
    "SymInt8KVBank",
    "kv_int8_env_mode",
    "kv_int8_smode_enabled",
    "nontemporal_kv_enabled",
    "smode_active",
]

logger = logging.getLogger(__name__)

ENV_QSA_KV_INT8 = "MTPLX_QSA_KV_INT8"
DEFAULT_STEP = 256

_ON_VALUES = frozenset({"1", "on", "true", "yes"})
_OFF_VALUES = frozenset({"0", "off", "false", "no", "disabled"})
_WARN_LOCK = threading.Lock()
_WARNED_BAD_VALUES: set[str] = set()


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


def kv_int8_env_mode() -> str:
    """Parse ``MTPLX_QSA_KV_INT8`` into ``'on'``, ``'off'``, or ``'auto'``.

    Unset or empty defaults to ``'off'`` (default lossless mode never enables
    quantized KV implicitly). Unknown values log a warning once and resolve to
    ``'off'``.
    """
    raw = (os.environ.get(ENV_QSA_KV_INT8) or "").strip().lower()
    if not raw or raw in _OFF_VALUES:
        return "off"
    if raw in _ON_VALUES:
        return "on"
    if raw == "auto":
        return "auto"
    with _WARN_LOCK:
        if raw not in _WARNED_BAD_VALUES:
            _WARNED_BAD_VALUES.add(raw)
            logger.warning(
                "[mtplx] Unrecognized %s=%r (expected 1, 0, or auto); defaulting to off",
                ENV_QSA_KV_INT8,
                raw,
            )
    return "off"


def kv_int8_smode_enabled(*, smode: bool | None = None) -> bool:
    """Gate helper for ``MTPLX_QSA_KV_INT8`` (``1`` / ``0`` / ``auto``).

    - ``1`` / ``on`` / ``true`` / ``yes``: always ``True`` (explicit opt-in).
    - ``0`` / ``off`` / ``false`` / ``no`` / unset: always ``False``.
    - ``auto``: ``True`` iff S-Mode is active (or ``smode=True``) AND Apple M5+
      NAX hardware is available (``nax_detect.nax_available()``).
    """
    mode = kv_int8_env_mode()
    if mode == "on":
        return True
    if mode == "off":
        return False
    is_smode = smode_active() if smode is None else bool(smode)
    return bool(is_smode and nax_detect.nax_available())


def _validate_bank_leaves(
    k_i8: mx.array,
    k_sc: mx.array,
    v_i8: mx.array,
    v_sc: mx.array,
) -> tuple[int, int, int]:
    if not all(isinstance(x, mx.array) for x in (k_i8, k_sc, v_i8, v_sc)):
        raise TypeError("k_i8, k_sc, v_i8, and v_sc must be mx.array instances")
    if k_i8.ndim != 3 or v_i8.ndim != 3:
        raise ValueError(
            f"k_i8 and v_i8 must be 3D [Hkv, T_cap, D], got {k_i8.shape} and {v_i8.shape}"
        )
    if k_sc.ndim != 2 or v_sc.ndim != 2:
        raise ValueError(
            f"k_sc and v_sc must be 2D [Hkv, T_cap], got {k_sc.shape} and {v_sc.shape}"
        )
    if k_i8.dtype != mx.int8 or v_i8.dtype != mx.int8:
        raise ValueError(
            f"k_i8 and v_i8 must be int8, got {k_i8.dtype} and {v_i8.dtype}"
        )
    if k_sc.dtype != mx.float32 or v_sc.dtype != mx.float32:
        raise ValueError(
            f"k_sc and v_sc must be float32, got {k_sc.dtype} and {v_sc.dtype}"
        )
    hkv, t_cap, d = (int(x) for x in k_i8.shape)
    if hkv < 1:
        raise ValueError(f"hkv must be >= 1, got {hkv}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    if tuple(int(x) for x in v_i8.shape) != (hkv, t_cap, d):
        raise ValueError(f"v_i8 shape {v_i8.shape} != k_i8 shape {k_i8.shape}")
    if (
        tuple(int(x) for x in k_sc.shape) != (hkv, t_cap)
        or tuple(int(x) for x in v_sc.shape) != (hkv, t_cap)
    ):
        raise ValueError(
            f"k_sc/v_sc must have shape {(hkv, t_cap)}, got {k_sc.shape} and {v_sc.shape}"
        )
    return hkv, t_cap, d


class SymInt8KVBank:
    """Fixed-or-growable 4-leaf symmetric INT8 KV cache for one attention layer.

    Layouts:
      - ``k_i8``: ``[Hkv, T_cap, D] int8``
      - ``k_sc``: ``[Hkv, T_cap] float32``
      - ``v_i8``: ``[Hkv, T_cap, D] int8``
      - ``v_sc``: ``[Hkv, T_cap] float32``

    Keeping ``T_cap`` aligned to ``step`` (default ``256`` tokens, matching
    ``QSACache.step``) ensures ``k_i8`` and ``v_i8`` occupy exact multiples of
    macOS 16 KiB pages for ``D in (128, 256)``, which keeps MLX's in-place
    ``slice_update`` donation active inside ``mx.compile`` + ``ReplaySite``.
    """

    def __init__(
        self,
        k_i8: mx.array,
        k_sc: mx.array,
        v_i8: mx.array,
        v_sc: mx.array,
        *,
        step: int = DEFAULT_STEP,
    ) -> None:
        _validate_bank_leaves(k_i8, k_sc, v_i8, v_sc)
        st = int(step)
        if st < 1:
            raise ValueError(f"step must be >= 1, got {st}")
        self.k_i8 = k_i8
        self.k_sc = k_sc
        self.v_i8 = v_i8
        self.v_sc = v_sc
        self.step = st

    @property
    def hkv(self) -> int:
        return int(self.k_i8.shape[0])

    @property
    def capacity(self) -> int:
        return int(self.k_i8.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.k_i8.shape[2])

    @property
    def bytes_per_token(self) -> int:
        """Exact storage bytes per logical token slot across K and V."""
        return 2 * self.hkv * (self.head_dim + 4)

    @property
    def nbytes(self) -> int:
        """Exact byte footprint across all four resident arrays."""
        return int(
            self.k_i8.nbytes + self.k_sc.nbytes + self.v_i8.nbytes + self.v_sc.nbytes
        )

    @staticmethod
    def grown_capacity(needed: int, current: int, step: int = DEFAULT_STEP) -> int:
        """Geometric (doubling) growth aligned to ``step`` to avoid O(N^2) copies."""
        need = int(needed)
        cur = int(current)
        st = int(step)
        if need < 0 or cur < 0:
            raise ValueError(f"needed ({need}) and current ({cur}) must be >= 0")
        if st < 1:
            raise ValueError(f"step must be >= 1, got {st}")
        if need <= cur:
            return cur
        target = max(need, cur * 2) if cur > 0 else need
        return ((target + st - 1) // st) * st

    @classmethod
    def empty(
        cls,
        hkv: int,
        capacity: int,
        head_dim: int,
        *,
        step: int = DEFAULT_STEP,
    ) -> SymInt8KVBank:
        """Allocate a zero-initialized ``SymInt8KVBank`` with fixed ``capacity``."""
        n_hkv = int(hkv)
        cap = int(capacity)
        d = int(head_dim)
        if n_hkv < 1:
            raise ValueError(f"hkv must be >= 1, got {n_hkv}")
        if cap < 0:
            raise ValueError(f"capacity must be >= 0, got {cap}")
        if d not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
        return cls(
            mx.zeros((n_hkv, cap, d), dtype=mx.int8),
            mx.zeros((n_hkv, cap), dtype=mx.float32),
            mx.zeros((n_hkv, cap, d), dtype=mx.int8),
            mx.zeros((n_hkv, cap), dtype=mx.float32),
            step=step,
        )

    @classmethod
    def from_bf16_kv(
        cls,
        keys: mx.array,
        values: mx.array,
        *,
        capacity: int | None = None,
        step: int = DEFAULT_STEP,
    ) -> SymInt8KVBank:
        """Quantize an existing ``[1, Hkv, T, D]`` KV prefix once into a bank.

        Accepts ``bfloat16``, ``float16``, or ``float32`` inputs (matching
        ``quantize_kv_sym_int8``). When ``capacity > T``, the tail ``[T, capacity)``
        is zero-padded once at promotion time; when ``capacity == T`` (or
        ``None``), the quantized outputs are adopted directly without copying.
        """
        if not (isinstance(keys, mx.array) and isinstance(values, mx.array)):
            raise TypeError("keys and values must be mx.array instances")
        if keys.ndim != 4 or values.ndim != 4:
            raise ValueError(
                f"keys and values must be 4D [1, Hkv, T, D], got {keys.shape} and {values.shape}"
            )
        if tuple(int(x) for x in keys.shape) != tuple(int(x) for x in values.shape):
            raise ValueError(f"keys shape {keys.shape} != values shape {values.shape}")
        if keys.dtype not in SUPPORTED_QUANT_DTYPES or values.dtype != keys.dtype:
            raise ValueError(
                f"keys and values must share a dtype in {SUPPORTED_QUANT_DTYPES}, "
                f"got {keys.dtype} and {values.dtype}"
            )
        b, hkv, t_len, d = (int(x) for x in keys.shape)
        if b != 1:
            raise ValueError(f"batch size must be 1, got {b}")
        if hkv < 1:
            raise ValueError(f"hkv must be >= 1, got {hkv}")
        if d not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")

        cap = t_len if capacity is None else int(capacity)
        if cap < t_len:
            raise ValueError(
                f"capacity ({cap}) must be >= prefix length ({t_len})"
            )
        if t_len == 0:
            return cls.empty(hkv, cap, d, step=step)

        qk_i8, qk_sc, qv_i8, qv_sc = quantize_kv_sym_int8(keys, values)
        pad = cap - t_len
        if pad > 0:
            zero_i8 = mx.zeros((hkv, pad, d), dtype=mx.int8)
            zero_sc = mx.zeros((hkv, pad), dtype=mx.float32)
            qk_i8 = mx.concatenate([qk_i8, zero_i8], axis=1)
            qk_sc = mx.concatenate([qk_sc, zero_sc], axis=1)
            qv_i8 = mx.concatenate([qv_i8, zero_i8], axis=1)
            qv_sc = mx.concatenate([qv_sc, zero_sc], axis=1)
        return cls(qk_i8, qk_sc, qv_i8, qv_sc, step=step)

    def ensure_capacity(self, needed: int, *, valid_len: int | None = None) -> bool:
        """Eagerly grow capacity geometrically to hold at least ``needed`` tokens.

        Returns ``True`` if buffers were grown, ``False`` if already large enough.
        Never call inside a compiled fixed-bank trace.
        """
        need = int(needed)
        cur = self.capacity
        if need <= cur:
            return False
        new_cap = self.grown_capacity(need, cur, self.step)
        keep = cur if valid_len is None else max(0, min(int(valid_len), cur))
        pad = new_cap - keep
        hkv, d = self.hkv, self.head_dim
        if keep == 0:
            self.k_i8 = mx.zeros((hkv, new_cap, d), dtype=mx.int8)
            self.k_sc = mx.zeros((hkv, new_cap), dtype=mx.float32)
            self.v_i8 = mx.zeros((hkv, new_cap, d), dtype=mx.int8)
            self.v_sc = mx.zeros((hkv, new_cap), dtype=mx.float32)
            return True
        zero_i8 = mx.zeros((hkv, pad, d), dtype=mx.int8)
        zero_sc = mx.zeros((hkv, pad), dtype=mx.float32)
        self.k_i8 = mx.concatenate([self.k_i8[:, :keep, :], zero_i8], axis=1)
        self.k_sc = mx.concatenate([self.k_sc[:, :keep], zero_sc], axis=1)
        self.v_i8 = mx.concatenate([self.v_i8[:, :keep, :], zero_i8], axis=1)
        self.v_sc = mx.concatenate([self.v_sc[:, :keep], zero_sc], axis=1)
        return True

    def with_capacity(
        self,
        target_capacity: int,
        *,
        valid_len: int | None = None,
    ) -> SymInt8KVBank:
        """Return a ``SymInt8KVBank`` holding at least ``valid_len`` rows in exact ``target_capacity``.

        Zero-copy when ``target_capacity == self.capacity`` and no tail truncation is
        requested; pads once with zeros when growing to a larger bucket capacity.
        """
        cap = int(target_capacity)
        cur = self.capacity
        keep = cur if valid_len is None else max(0, min(int(valid_len), cur))
        if cap < keep:
            raise ValueError(
                f"target_capacity ({cap}) must be >= valid_len ({keep})"
            )
        if cap == cur and keep == cur:
            return SymInt8KVBank(
                self.k_i8,
                self.k_sc,
                self.v_i8,
                self.v_sc,
                step=self.step,
            )
        hkv, d = self.hkv, self.head_dim
        if keep == 0:
            return SymInt8KVBank.empty(hkv, cap, d, step=self.step)
        if cap == keep:
            return SymInt8KVBank(
                self.k_i8[:, :keep, :],
                self.k_sc[:, :keep],
                self.v_i8[:, :keep, :],
                self.v_sc[:, :keep],
                step=self.step,
            )
        pad = cap - keep
        zero_i8 = mx.zeros((hkv, pad, d), dtype=mx.int8)
        zero_sc = mx.zeros((hkv, pad), dtype=mx.float32)
        return SymInt8KVBank(
            mx.concatenate([self.k_i8[:, :keep, :], zero_i8], axis=1),
            mx.concatenate([self.k_sc[:, :keep], zero_sc], axis=1),
            mx.concatenate([self.v_i8[:, :keep, :], zero_i8], axis=1),
            mx.concatenate([self.v_sc[:, :keep], zero_sc], axis=1),
            step=self.step,
        )

    def append(
        self,
        k_new: mx.array,
        v_new: mx.array,
        offset: int | mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Quantize and write ``[1, Hkv, S, D]`` K/V at ``offset``.

        - When ``offset`` is an ``mx.array`` (scalar ``()`` or ``(1,)``
          ``int32``/``uint32``): performs pure ``mx.slice_update`` with zero
          ``.item()`` and no dynamic reallocation (for ``mx.compile`` +
          ``ReplaySite``).
        - When ``offset`` is a Python ``int``: grows geometrically if
          ``offset + S > capacity``, then writes in place.
        """
        if not (isinstance(k_new, mx.array) and isinstance(v_new, mx.array)):
            raise TypeError("k_new and v_new must be mx.array instances")
        if k_new.ndim != 4 or v_new.ndim != 4:
            raise ValueError(
                f"k_new and v_new must be 4D [1, Hkv, S, D], got {k_new.shape} and {v_new.shape}"
            )
        if tuple(int(x) for x in k_new.shape) != tuple(int(x) for x in v_new.shape):
            raise ValueError(f"k_new shape {k_new.shape} != v_new shape {v_new.shape}")
        if k_new.dtype not in SUPPORTED_QUANT_DTYPES or v_new.dtype != k_new.dtype:
            raise ValueError(
                f"k_new and v_new must share a dtype in {SUPPORTED_QUANT_DTYPES}, "
                f"got {k_new.dtype} and {v_new.dtype}"
            )
        b, hkv, s_len, d = (int(x) for x in k_new.shape)
        if b != 1 or hkv != self.hkv or d != self.head_dim:
            raise ValueError(
                f"slice shape {k_new.shape} incompatible with bank shape {self.k_i8.shape}"
            )
        if not isinstance(offset, mx.array):
            if isinstance(offset, bool) or not isinstance(offset, int):
                raise TypeError(
                    f"offset must be an int or scalar mx.array, got {type(offset).__name__}"
                )
            if offset < 0:
                raise ValueError(f"offset must be >= 0, got {offset}")
            if s_len > 0 and offset + s_len > self.capacity:
                self.ensure_capacity(offset + s_len, valid_len=offset)
            elif s_len == 0 and offset > self.capacity:
                raise ValueError(
                    f"append range [{offset}, {offset}) out of bounds for capacity {self.capacity}"
                )

        self.k_i8, self.k_sc, self.v_i8, self.v_sc = append_kv_sym_int8(
            k_new,
            v_new,
            self.k_i8,
            self.k_sc,
            self.v_i8,
            self.v_sc,
            offset,
        )
        return self.leaves()

    def leaves(self) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Return the 4 fixed-bank arrays for ``mx.compile`` / ``ReplaySite`` state."""
        return (self.k_i8, self.k_sc, self.v_i8, self.v_sc)

    def restore_leaves(self, leaves: Sequence[mx.array]) -> None:
        """Restore the 4 fixed-bank arrays from a compiled state handoff."""
        if len(leaves) != 4:
            raise ValueError(f"expected exactly 4 leaves, got {len(leaves)}")
        k_i8, k_sc, v_i8, v_sc = leaves
        hkv, _t_cap, d = _validate_bank_leaves(k_i8, k_sc, v_i8, v_sc)
        if hkv != self.hkv or d != self.head_dim:
            raise ValueError(
                f"leaf geometry (hkv={hkv}, head_dim={d}) incompatible with "
                f"bank (hkv={self.hkv}, head_dim={self.head_dim})"
            )
        self.k_i8 = k_i8
        self.k_sc = k_sc
        self.v_i8 = v_i8
        self.v_sc = v_sc

    def dequant_slice(
        self,
        start: int = 0,
        end: int | None = None,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        """Dequantize ``[start, end)`` to ``[1, Hkv, end - start, D]``.

        Intended strictly for rare inspection or session-bank round-trip
        parity. NEVER call on the decode hot path.
        """
        if isinstance(start, bool) or (end is not None and isinstance(end, bool)):
            raise TypeError("start and end must be integers, not bool")
        s0 = int(start)
        s1 = self.capacity if end is None else int(end)
        if not (0 <= s0 <= s1 <= self.capacity):
            raise ValueError(
                f"slice [{s0}, {s1}) out of bounds for capacity {self.capacity}"
            )
        if dtype not in SUPPORTED_QUANT_DTYPES:
            raise ValueError(
                f"dtype must be in {SUPPORTED_QUANT_DTYPES}, got {dtype}"
            )
        if s0 == s1:
            empty = mx.zeros((1, self.hkv, 0, self.head_dim), dtype=dtype)
            return empty, mx.zeros((1, self.hkv, 0, self.head_dim), dtype=dtype)
        ks = self.k_sc[:, s0:s1, None]
        vs = self.v_sc[:, s0:s1, None]
        k = (self.k_i8[:, s0:s1, :].astype(mx.float32) * ks).astype(dtype)[None, :, :, :]
        v = (self.v_i8[:, s0:s1, :].astype(mx.float32) * vs).astype(dtype)[None, :, :, :]
        return k, v
