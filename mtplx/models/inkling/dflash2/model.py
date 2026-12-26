"""DFlash2 draft model, Q8 g64 draft-only quantization, and O(1) 2048-window ContextKv ring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable
import weakref

_LOG = logging.getLogger(__name__)

import mlx.core as mx
import mlx.nn as nn

from mtplx.engine import runtime as engine_runtime
from mtplx.engine import sites

from .. import launch_limits
from ..draft import draft_head_group_size, quantize_draft_head
from ..precision import AffineWeight
from . import kernels as dflash2_kernels
from .config import DFlash2Config, dflash2_quant_bits
from .kernels import (
    grouped_dynamic_conv,
    qkv_prep_fused,
    ring_block_mask_gpu,
    selector_edge_scores,
    selector_edge_scores_batch,
    swiglu_joined,
    topk_logits_sharded,
)

DRAFT_REPLAY_ENV = "MTPLX_INKLING_DFLASH2_DRAFT_REPLAY"
JOINED_PROJ_ENV = "MTPLX_INKLING_DFLASH2_JOINED_PROJ"
DRAFT_HEAD_BITS_ENV = "MTPLX_INKLING_DFLASH2_DRAFT_HEAD_BITS"
DRAFT_REPLAY_NAME = "inkling.dflash2_draft"
_DRAFT_SITE_ATTR = "_mtplx_inkling_dflash2_draft_site"
_REPLAY_OFF_VALUES = ("0", "off", "false", "no")
_OFF_HEAD_VALUES = ("", "0", "off", "false", "no", "none")
_VALID_HEAD_BITS = (4, 6, 8)
_METAL_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_AUTO_DRAFT_HEAD = object()


def draft_replay_enabled() -> bool:
    """Whether native 1-CB ReplaySite acceleration for DFlash2 drafting is enabled (default True)."""
    return os.environ.get(DRAFT_REPLAY_ENV, "1").strip().lower() not in _REPLAY_OFF_VALUES


def joined_proj_enabled() -> bool:
    """Whether load-time QKV/KV and Gate+Up joined projections are enabled (default True)."""
    return os.environ.get(JOINED_PROJ_ENV, "1").strip().lower() not in _REPLAY_OFF_VALUES


def dflash2_draft_head_bits(default: int | None = 8) -> int | None:
    """Resolve Q8 draft-only vocabulary head bit-width for DFlash2 (default 8-bit g64).

    Checks ``MTPLX_INKLING_DFLASH2_DRAFT_HEAD_BITS`` first, then ``MTPLX_INKLING_DRAFT_HEAD_BITS``,
    defaulting to ``8`` so BF16/FP16 target unembeds are automatically quantized into a draft-only
    Q8 g64 ``AffineWeight`` (never mutating target weights).
    """
    raw = os.environ.get(DRAFT_HEAD_BITS_ENV)
    if raw is None:
        raw = os.environ.get("MTPLX_INKLING_DRAFT_HEAD_BITS")
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _OFF_HEAD_VALUES:
        return None
    try:
        bits = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"{DRAFT_HEAD_BITS_ENV} must be off or one of {_VALID_HEAD_BITS}; got {raw!r}"
        ) from exc
    if bits not in _VALID_HEAD_BITS:
        raise ValueError(
            f"{DRAFT_HEAD_BITS_ENV} must be off or one of {_VALID_HEAD_BITS}; got {bits}"
        )
    return bits


def _draft_replay_ready(use_metal: bool) -> bool:
    return bool(use_metal and mx.default_device() == mx.gpu and mx.metal.is_available())


def _extract_weight_arrays(obj: Any) -> list[mx.array]:
    """Collect unique ``mx.array`` weights owned by an unembed head or target embedding."""
    out: list[mx.array] = []
    seen: set[int] = set()

    def _add(arr: Any) -> None:
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            out.append(arr)

    if obj is None:
        return out
    if isinstance(obj, mx.array):
        _add(obj)
        return out
    if isinstance(obj, AffineWeight):
        _add(obj.codes)
        _add(obj.scales)
        _add(obj.biases)
        return out
    if isinstance(obj, nn.Module):
        from mlx.utils import tree_flatten

        for _name, val in tree_flatten(obj.parameters()):
            _add(val)
        return out
    if hasattr(obj, "weight") and hasattr(obj, "gain"):
        _add(getattr(obj, "weight", None))
        _add(getattr(obj, "gain", None))
        packed = getattr(obj, "packed", None)
        if packed is not None:
            for arr in _extract_weight_arrays(packed):
                _add(arr)
    return out


def _drafter_weights(drafter: Any) -> list:
    return sites.module_weights(drafter)


def _named_drafter_weights(drafter: Any) -> list[tuple[str, Any]]:
    if drafter is None:
        return []
    from mlx.utils import tree_flatten

    return [
        (name, value)
        for name, value in tree_flatten(drafter.parameters())
        if hasattr(value, "nbytes")
    ]


def _draft_output_name(index: int) -> str:
    names = ("candidates", "unary", "all_scores")
    return names[index] if 0 <= index < len(names) else f"out[{index}]"


def draft_site(drafter: Any):
    """The process-lifetime ReplaySite for ``DFlash2Drafter.draft_lattice`` stored on ``drafter``."""
    replay = getattr(drafter, _DRAFT_SITE_ATTR, None)
    if replay is None:
        replay = sites.site_for(
            drafter,
            _DRAFT_SITE_ATTR,
            DRAFT_REPLAY_NAME,
            weights=_drafter_weights,
            pin_operands=True,
            names=_named_drafter_weights,
            output_names=_draft_output_name,
            fence_strided=False,
            settle_copies=True,
            split=0,
            family_spans_rows=True,
        )
        ref = weakref.ref(drafter)

        def _extra_pins() -> list:
            owner = ref()
            if owner is None:
                return []
            return list(getattr(owner, "_replay_extra_pins", ()))

        replay.pin_before_each_recording(_extra_pins)
    return replay


class DraftLinear(nn.Module):
    """Linear projection for draft layers only (dense or load-time affine Q8 g64).

    Never mutates target weights; only sidecar draft projections are quantized.
    """

    def __init__(self, weight: mx.array | AffineWeight):
        super().__init__()
        self.affine = weight if isinstance(weight, AffineWeight) else None
        self.weight = None if self.affine is not None else weight

    @property
    def is_quantized(self) -> bool:
        return self.affine is not None

    @property
    def bits(self) -> int | None:
        return None if self.affine is None else int(self.affine.bits)

    @property
    def group_size(self) -> int | None:
        return None if self.affine is None else int(self.affine.group_size)

    @property
    def out_features(self) -> int:
        if self.affine is not None:
            return int(self.affine.codes.shape[0])
        return int(self.weight.shape[0])

    @property
    def in_features(self) -> int:
        if self.affine is not None:
            return int(self.affine.scales.shape[1]) * int(self.affine.group_size)
        return int(self.weight.shape[1])

    @property
    def nbytes(self) -> int:
        if self.affine is not None:
            return int(
                self.affine.codes.nbytes
                + self.affine.scales.nbytes
                + self.affine.biases.nbytes
            )
        return int(self.weight.nbytes)

    @classmethod
    def from_weight(
        cls,
        weight: mx.array | AffineWeight,
        *,
        bits: int | None = 8,
        group_size: int = 64,
    ) -> DraftLinear:
        if isinstance(weight, AffineWeight):
            return cls(weight)
        if (
            bits is not None
            and int(bits) > 0
            and isinstance(weight, mx.array)
            and weight.ndim == 2
            and weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            in_features = int(weight.shape[1])
            gs = draft_head_group_size(in_features, preferred=group_size)
            if gs is not None:
                src = weight if weight.dtype in (mx.bfloat16, mx.float16) else weight.astype(mx.bfloat16)
                codes, scales, biases = mx.quantize(src, group_size=gs, bits=int(bits))
                packed = AffineWeight(codes, scales, biases, bits=int(bits), group_size=gs)
                return cls(packed)
        return cls(weight)

    def __call__(self, x: mx.array) -> mx.array:
        if self.affine is not None:
            return self.affine.product(x)
        return x @ self.weight.T

    def slice_rows(self, start: int, end: int) -> DraftLinear:
        """Return a zero-copy contiguous row view ``[start:end]`` of this projection."""
        s, e = int(start), int(end)
        if self.affine is not None:
            return DraftLinear(
                AffineWeight(
                    self.affine.codes[s:e],
                    self.affine.scales[s:e],
                    self.affine.biases[s:e],
                    bits=self.affine.bits,
                    group_size=self.affine.group_size,
                )
            )
        return DraftLinear(self.weight[s:e])

    @classmethod
    def join(
        cls,
        weights: list[mx.array | AffineWeight],
        *,
        bits: int | None = 8,
        group_size: int = 64,
        allow_join: bool | None = None,
    ) -> tuple[DraftLinear | None, list[DraftLinear]]:
        """Concatenate compatible projections along output rows at load time.

        Supports both dense 2D ``mx.array`` matrices (quantizing once after concatenation)
        and pre-packed ``AffineWeight`` matrices with identical quantization metadata.
        Returns ``(joined_linear_or_None, individual_row_views)``.
        """
        use_join = joined_proj_enabled() if allow_join is None else bool(allow_join)
        if not use_join or len(weights) < 2:
            return None, [cls.from_weight(w, bits=bits, group_size=group_size) for w in weights]

        first = weights[0]
        if isinstance(first, AffineWeight) and all(
            isinstance(w, AffineWeight)
            and int(w.bits) == int(first.bits)
            and int(w.group_size) == int(first.group_size)
            and int(w.codes.shape[1]) == int(first.codes.shape[1])
            and int(w.scales.shape[1]) == int(first.scales.shape[1])
            and w.codes.dtype == first.codes.dtype
            and w.scales.dtype == first.scales.dtype
            and w.biases.dtype == first.biases.dtype
            for w in weights[1:]
        ):
            joined_aff = AffineWeight(
                mx.concatenate([w.codes for w in weights], axis=0),
                mx.concatenate([w.scales for w in weights], axis=0),
                mx.concatenate([w.biases for w in weights], axis=0),
                bits=int(first.bits),
                group_size=int(first.group_size),
            )
            joined_lin = cls(joined_aff)
            views: list[DraftLinear] = []
            at = 0
            for w in weights:
                n = int(w.codes.shape[0])
                views.append(joined_lin.slice_rows(at, at + n))
                at += n
            return joined_lin, views

        if isinstance(first, mx.array) and first.ndim == 2 and all(
            isinstance(w, mx.array)
            and w.ndim == 2
            and w.dtype == first.dtype
            and int(w.shape[1]) == int(first.shape[1])
            for w in weights[1:]
        ):
            cat_w = mx.concatenate(weights, axis=0)
            joined_lin = cls.from_weight(cat_w, bits=bits, group_size=group_size)
            views = []
            at = 0
            for w in weights:
                n = int(w.shape[0])
                views.append(joined_lin.slice_rows(at, at + n))
                at += n
            return joined_lin, views

        return None, [cls.from_weight(w, bits=bits, group_size=group_size) for w in weights]


@dataclass
class _RingUndoRecord:
    """Bounded rollback record capturing overwritten slots from one append."""

    prev_logical_len: int
    prev_stored: int
    prev_write_idx: int
    appended: int
    # Per layer: list of (start_slot, saved_k, saved_v) covering overwritten physical slices.
    overwritten: list[list[tuple[int, mx.array, mx.array]]]
    # Starting physical slot where this append wrote its surviving rows (0 for full-replace
    # appends with n >= capacity or skipped_prefix > 0, else prev_write_idx), and how many
    # leading appended rows were discarded before that slot.
    write_start: int = 0
    dropped_prefix: int = 0


class ContextKv:
    """Fixed-window sliding KV ring across all DFlash2 draft layers.

    Guarantees strict **O(1) bounded memory** at arbitrary logical positions (e.g., 200K+
    tokens): physical buffers never exceed ``capacity = window`` rows per layer, while
    maintaining exact logical positions and exact bounded rollback across wrap boundaries.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        window: int = 2048,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        max_undo_records: int = 8,
    ):
        if window < 2:
            raise ValueError(f"ContextKv window must be >= 2, got {window}")
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.window = int(window)
        self.capacity = int(window)
        self.dtype = dtype

        shape = (1, self.num_kv_heads, self.capacity, self.head_dim)
        # Pre-allocate fixed-shape rotating ring buffers once so buffer geometry never changes
        # across decode steps (enabling 1-CB ReplaySite replay on every round).
        self._keys: list[mx.array | None] = [
            mx.zeros(shape, dtype=self.dtype) for _ in range(self.num_layers)
        ]
        self._values: list[mx.array | None] = [
            mx.zeros(shape, dtype=self.dtype) for _ in range(self.num_layers)
        ]
        self.logical_len: int = 0
        self.stored: int = 0
        self.write_idx: int = 0
        self._min_rollback_len: int = 0
        self.missing_window_rows: int = 0
        self._undo: deque[_RingUndoRecord] = deque(maxlen=max(1, int(max_undo_records)))

    @property
    def base_pos(self) -> int:
        """Absolute logical position of the oldest token currently held in the ring."""
        return self.logical_len - self.stored

    @property
    def nbytes(self) -> int:
        """Total live KV buffer bytes (excluding tiny bounded undo snapshots)."""
        total = 0
        for k, v in zip(self._keys, self._values):
            if k is not None:
                total += int(k.nbytes)
            if v is not None:
                total += int(v.nbytes)
        return total

    @property
    def undo_nbytes(self) -> int:
        total = 0
        for rec in self._undo:
            for layer_slices in rec.overwritten:
                for _, sk, sv in layer_slices:
                    total += int(sk.nbytes + sv.nbytes)
        return total

    def _ensure_layer_buffers(self, layer_idx: int, dtype: mx.Dtype) -> None:
        shape = (1, self.num_kv_heads, self.capacity, self.head_dim)
        kb = self._keys[layer_idx]
        vb = self._values[layer_idx]
        if (
            kb is None
            or vb is None
            or kb.dtype != dtype
            or tuple(kb.shape) != shape
            or tuple(vb.shape) != shape
        ):
            self._keys[layer_idx] = mx.zeros(shape, dtype=dtype)
            self._values[layer_idx] = mx.zeros(shape, dtype=dtype)
            self.dtype = dtype

    def append(
        self,
        layer_kvs: list[tuple[mx.array, mx.array]],
        *,
        record_undo: bool = True,
        skipped_prefix: int = 0,
    ) -> None:
        """Append ``n`` committed tokens' ``(k, v)`` across all layers in O(n) space/time."""
        if len(layer_kvs) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} layer KV pairs, got {len(layer_kvs)}"
            )
        n = int(layer_kvs[0][0].shape[2])
        skip = max(0, int(skipped_prefix))
        if n <= 0 and skip <= 0:
            return
        for li, (k, v) in enumerate(layer_kvs):
            if k.shape != v.shape or k.ndim != 4 or int(k.shape[2]) != n:
                raise ValueError(f"Mismatched KV shapes at layer {li}: {k.shape} vs {v.shape}")

        cap = self.capacity
        prev_logical = self.logical_len
        prev_stored = self.stored
        prev_write = self.write_idx
        overwritten: list[list[tuple[int, mx.array, mx.array]]] = []

        if n >= cap or skip > 0:
            # Only the newest ``cap`` tokens survive inside the window, placed from slot 0.
            take = min(n, cap)
            write_start = 0
            dropped_prefix = skip + max(0, n - take)
            for li, (k, v) in enumerate(layer_kvs):
                self._ensure_layer_buffers(li, k.dtype)
                if record_undo and prev_stored > 0:
                    overwritten.append(
                        [(0, mx.array(self._keys[li]), mx.array(self._values[li]))]
                    )
                else:
                    overwritten.append([])
                if take == cap:
                    self._keys[li] = mx.contiguous(k[:, :, -cap:, :])
                    self._values[li] = mx.contiguous(v[:, :, -cap:, :])
                else:
                    kb = mx.zeros((1, self.num_kv_heads, cap, self.head_dim), dtype=k.dtype)
                    vb = mx.zeros((1, self.num_kv_heads, cap, self.head_dim), dtype=v.dtype)
                    kb[:, :, :take, :] = k[:, :, -take:, :]
                    vb[:, :, :take, :] = v[:, :, -take:, :]
                    self._keys[li] = kb
                    self._values[li] = vb
            self.logical_len = prev_logical + skip + n
            self.stored = take
            self.write_idx = take % cap
        else:
            write_start = prev_write
            dropped_prefix = 0
            first_len = min(n, cap - prev_write)
            second_len = n - first_len
            for li, (k, v) in enumerate(layer_kvs):
                self._ensure_layer_buffers(li, k.dtype)
                kb = self._keys[li]
                vb = self._values[li]
                saved: list[tuple[int, mx.array, mx.array]] = []
                if record_undo and prev_stored > 0:
                    s1_end = prev_write + first_len
                    saved.append(
                        (
                            prev_write,
                            mx.array(kb[:, :, prev_write:s1_end, :]),
                            mx.array(vb[:, :, prev_write:s1_end, :]),
                        )
                    )
                    if second_len > 0:
                        saved.append(
                            (
                                0,
                                mx.array(kb[:, :, :second_len, :]),
                                mx.array(vb[:, :, :second_len, :]),
                            )
                        )
                overwritten.append(saved)

                kb[:, :, prev_write : prev_write + first_len, :] = k[:, :, :first_len, :]
                vb[:, :, prev_write : prev_write + first_len, :] = v[:, :, :first_len, :]
                if second_len > 0:
                    kb[:, :, :second_len, :] = k[:, :, first_len:, :]
                    vb[:, :, :second_len, :] = v[:, :, first_len:, :]
                self._keys[li] = kb
                self._values[li] = vb

            self.logical_len = prev_logical + n
            self.stored = min(cap, prev_stored + n)
            self.write_idx = (prev_write + n) % cap

        if record_undo:
            self._undo.append(
                _RingUndoRecord(
                    prev_logical_len=prev_logical,
                    prev_stored=prev_stored,
                    prev_write_idx=prev_write,
                    appended=skip + n,
                    overwritten=overwritten,
                    write_start=write_start,
                    dropped_prefix=dropped_prefix,
                )
            )
        else:
            # An unrecorded append invalidates older undo snapshots; if it overwrote live
            # ring slots or wrapped/skipped past capacity, forbid rolling back across it.
            self._undo.clear()
            if skip > 0 or (prev_stored + n > cap) or (self.logical_len != self.stored):
                self._min_rollback_len = max(self._min_rollback_len, self.logical_len)

    def rollback(self, target_logical_len: int) -> None:
        """Roll back the ring to ``target_logical_len``, restoring overwritten slots bit-for-bit."""
        target = int(target_logical_len)
        if target < 0 or target > self.logical_len:
            raise ValueError(
                f"Cannot roll back ContextKv from {self.logical_len} to {target}"
            )
        if target == self.logical_len:
            return
        if target == 0:
            self.reset()
            return
        if target < self._min_rollback_len:
            raise ValueError(
                f"Cannot roll back ContextKv from {self.logical_len} to {target}: "
                f"unrecorded append invalidated history before logical_len {self._min_rollback_len}"
            )

        # Pre-validate atomically against the undo stack before mutating any state.
        sim_len = self.logical_len
        sim_stored = self.stored
        for rec in reversed(self._undo):
            if sim_len <= target:
                break
            if rec.prev_logical_len + rec.appended != sim_len:
                raise ValueError(
                    f"Cannot roll back ContextKv from {self.logical_len} to {target}: "
                    f"undo history is discontinuous at logical_len {sim_len}"
                )
            if rec.prev_logical_len < target:
                if rec.dropped_prefix > 0:
                    raise ValueError(
                        f"Cannot partially roll back ContextKv from {self.logical_len} to {target}: "
                        f"leading {rec.dropped_prefix} tokens of the append were evicted beyond capacity {self.capacity}"
                    )
                sim_len = target
                break
            sim_len = rec.prev_logical_len
            sim_stored = rec.prev_stored
        if sim_len > target:
            delta = sim_len - target
            if not (sim_len <= self.capacity and sim_stored == sim_len and delta <= sim_stored):
                raise ValueError(
                    f"Rollback from {self.logical_len} to {target} exceeds bounded undo history"
                )

        # Rewind exact undo records where available (handles wrap-around past 200K exactly).
        while self.logical_len > target:
            if not self._undo:
                # Ring has never wrapped: simple cursor rewind is exact.
                self.logical_len = target
                self.stored = target
                self.write_idx = target % self.capacity
                return
            rec = self._undo.pop()
            if rec.prev_logical_len < target:
                # Partial rollback inside the most recent append: extract the kept prefix from
                # where ``rec`` actually wrote it (``rec.write_start`` — slot 0 for capacity-sized
                # replaces, ``rec.prev_write_idx`` for incremental appends), restore all slots
                # overwritten by ``rec``, write the kept prefix at ``rec.prev_write_idx``, and push
                # a trimmed undo record so any further rollback stays bit-exact.
                keep_from_rec = target - rec.prev_logical_len
                cap = self.capacity
                src0 = rec.write_start
                s1 = min(keep_from_rec, cap - src0)
                s2 = keep_from_rec - s1
                dst0 = rec.prev_write_idx
                f1 = min(keep_from_rec, cap - dst0)
                f2 = keep_from_rec - f1
                trimmed_overwritten: list[list[tuple[int, mx.array, mx.array]]] = []
                for li in range(self.num_layers):
                    kb = self._keys[li]
                    vb = self._values[li]
                    if s2 > 0:
                        kept_k = mx.concatenate(
                            [mx.array(kb[:, :, src0 : src0 + s1, :]), mx.array(kb[:, :, :s2, :])],
                            axis=2,
                        )
                        kept_v = mx.concatenate(
                            [mx.array(vb[:, :, src0 : src0 + s1, :]), mx.array(vb[:, :, :s2, :])],
                            axis=2,
                        )
                    else:
                        kept_k = mx.array(kb[:, :, src0 : src0 + s1, :])
                        kept_v = mx.array(vb[:, :, src0 : src0 + s1, :])
                    # Restore pre-rec slots completely.
                    for start, sk, sv in rec.overwritten[li]:
                        end = start + int(sk.shape[2])
                        kb[:, :, start:end, :] = sk
                        vb[:, :, start:end, :] = sv
                    # Record exact pre-rec contents for ONLY the kept prefix before re-writing it.
                    saved_trimmed: list[tuple[int, mx.array, mx.array]] = []
                    if rec.prev_stored > 0:
                        saved_trimmed.append(
                            (dst0, mx.array(kb[:, :, dst0 : dst0 + f1, :]), mx.array(vb[:, :, dst0 : dst0 + f1, :]))
                        )
                        if f2 > 0:
                            saved_trimmed.append(
                                (0, mx.array(kb[:, :, :f2, :]), mx.array(vb[:, :, :f2, :]))
                            )
                    trimmed_overwritten.append(saved_trimmed)
                    # Write back only the kept prefix starting at rec.prev_write_idx.
                    kb[:, :, dst0 : dst0 + f1, :] = kept_k[:, :, :f1, :]
                    vb[:, :, dst0 : dst0 + f1, :] = kept_v[:, :, :f1, :]
                    if f2 > 0:
                        kb[:, :, :f2, :] = kept_k[:, :, f1:, :]
                        vb[:, :, :f2, :] = kept_v[:, :, f1:, :]
                    self._keys[li] = kb
                    self._values[li] = vb
                self.logical_len = target
                self.stored = min(cap, rec.prev_stored + keep_from_rec)
                self.write_idx = (dst0 + keep_from_rec) % cap
                self._undo.append(
                    _RingUndoRecord(
                        prev_logical_len=rec.prev_logical_len,
                        prev_stored=rec.prev_stored,
                        prev_write_idx=dst0,
                        appended=keep_from_rec,
                        overwritten=trimmed_overwritten,
                        write_start=dst0,
                        dropped_prefix=0,
                    )
                )
                return

            for li in range(self.num_layers):
                kb = self._keys[li]
                vb = self._values[li]
                if kb is None:
                    continue
                for start, sk, sv in rec.overwritten[li]:
                    end = start + int(sk.shape[2])
                    kb[:, :, start:end, :] = sk
                    vb[:, :, start:end, :] = sv
                self._keys[li] = kb
                self._values[li] = vb
            self.logical_len = rec.prev_logical_len
            self.stored = rec.prev_stored
            self.write_idx = rec.prev_write_idx

    def ordered_kv(
        self,
        layer_idx: int,
        *,
        max_tokens: int | None = None,
    ) -> tuple[mx.array, mx.array, int]:
        """Return chronological ``(k, v, base_pos)`` for ``layer_idx`` with at most ``max_tokens`` rows."""
        if self.stored == 0 or self._keys[layer_idx] is None:
            empty = mx.zeros((1, self.num_kv_heads, 0, self.head_dim), dtype=self.dtype)
            return empty, empty, self.logical_len

        kb = self._keys[layer_idx]
        vb = self._values[layer_idx]
        cap = self.capacity
        if self.stored < cap:
            k_ord = kb[:, :, : self.stored, :]
            v_ord = vb[:, :, : self.stored, :]
        elif self.write_idx == 0:
            k_ord = kb
            v_ord = vb
        else:
            k_ord = mx.concatenate([kb[:, :, self.write_idx :, :], kb[:, :, : self.write_idx, :]], axis=2)
            v_ord = mx.concatenate([vb[:, :, self.write_idx :, :], vb[:, :, : self.write_idx, :]], axis=2)

        base = self.base_pos
        if max_tokens is not None and int(max_tokens) < self.stored:
            take = max(0, int(max_tokens))
            skip = self.stored - take
            k_ord = k_ord[:, :, skip:, :]
            v_ord = v_ord[:, :, skip:, :]
            base += skip
        return k_ord, v_ord, base

    def advance_empty(self, target_logical_len: int) -> None:
        """Advance logical cursor when resuming after a prefix restore without prior ContextKv.

        Keeps stored rows at 0 and sets ``logical_len = target_logical_len`` so newly
        observed suffix taps receive exact absolute RoPE positions.
        """
        target = int(target_logical_len)
        if target < 0:
            raise ValueError(f"target_logical_len must be >= 0, got {target}")
        if self.stored > 0:
            raise ValueError("advance_empty is only valid on an empty ContextKv")
        self.logical_len = target
        self.write_idx = 0
        if target > 0:
            self._undo.clear()
            self._min_rollback_len = max(self._min_rollback_len, target)

    def reset(self) -> None:
        shape = (1, self.num_kv_heads, self.capacity, self.head_dim)
        self._keys = [mx.zeros(shape, dtype=self.dtype) for _ in range(self.num_layers)]
        self._values = [mx.zeros(shape, dtype=self.dtype) for _ in range(self.num_layers)]
        self.logical_len = 0
        self.stored = 0
        self.write_idx = 0
        self._min_rollback_len = 0
        self.missing_window_rows = 0
        self._undo.clear()

    def eval_state(self) -> None:
        arrays = [arr for pair in zip(self._keys, self._values) for arr in pair if arr is not None]
        if arrays:
            mx.eval(*arrays)


class GroupedDynamicCausalConv(nn.Module):
    """DFlash2 two-half grouped dynamic causal convolution (prepare + finish)."""

    def __init__(
        self,
        base_kernel: mx.array,
        kernel_projection: DraftLinear,
        *,
        kernel_size: int,
        group_size: int,
    ):
        super().__init__()
        self.base_kernel = base_kernel  # [2, ksize, H]
        self.kernel_projection = kernel_projection  # [2 * ksize * groups, H]
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)

    def prepare(
        self,
        normed: mx.array,
        *,
        use_metal: bool = True,
    ) -> tuple[mx.array, mx.array]:
        bsz, seq_len, hidden = normed.shape
        groups = hidden // self.group_size
        dyn_all = self.kernel_projection(normed).reshape(
            bsz, seq_len, 2, self.kernel_size, groups
        )
        out = grouped_dynamic_conv(
            normed,
            dyn_all,
            self.base_kernel,
            self.group_size,
            stage=0,
            use_metal=use_metal,
        )
        return out, dyn_all

    def finish(
        self,
        sublayer_out: mx.array,
        finish_dyn: mx.array,
        *,
        residual: mx.array | None = None,
        use_metal: bool = True,
    ) -> mx.array:
        if finish_dyn.ndim == 5:
            return grouped_dynamic_conv(
                sublayer_out,
                finish_dyn,
                self.base_kernel,
                self.group_size,
                stage=1,
                residual=residual,
                use_metal=use_metal,
            )
        return grouped_dynamic_conv(
            sublayer_out,
            finish_dyn,
            self.base_kernel[1],
            self.group_size,
            residual=residual,
            use_metal=use_metal,
        )


def _build_block_mask(
    layer_type: str,
    ctx_base_pos: int,
    ctx_len: int,
    anchor_pos: int,
    q_len: int,
    window: int,
    dtype: mx.Dtype,
) -> mx.array | None:
    """Bidirectional sliding-window mask over ``[ctx_keys, block_keys]``, or ``None`` if unmasked."""
    if layer_type != "sliding_attention" or window <= 0 or ctx_len == 0:
        return None
    if anchor_pos + q_len - 1 - ctx_base_pos < window:
        return None
    ctx_pos = mx.arange(ctx_base_pos, ctx_base_pos + ctx_len, dtype=mx.int32)
    blk_pos = mx.arange(anchor_pos, anchor_pos + q_len, dtype=mx.int32)
    k_pos = mx.concatenate([ctx_pos, blk_pos], axis=0)[None, :]  # [1, kv_len]
    q_pos = blk_pos[:, None]  # [q_len, 1]
    allowed = mx.abs(q_pos - k_pos) < window
    zero = mx.array(0.0, dtype=dtype)
    ninf = mx.array(-float("inf"), dtype=dtype)
    return mx.where(allowed, zero, ninf)[None, None, :, :]


def _build_ring_block_mask(
    layer_type: str,
    cap: int,
    window: int,
    q_len: int,
    anchor_pos_mx: mx.array,
    ctx_meta: mx.array,
    dtype: mx.Dtype,
    *,
    bsz: int = 1,
    use_metal: bool = True,
) -> mx.array:
    """Fixed-shape ``[B, 1, q_len, cap + q_len]`` ring mask (1 Metal launch on GPU, pure MLX on CPU).

    Reads physical ring buffers in place (zero ring-unrotation copy) and matches
    ``ContextKv.ordered_kv(max_tokens=window-1)`` + ``_build_block_mask`` identically for
    every ``stored in [1, cap]``, ``write_idx in [0, cap)``, and arbitrary ``anchor_pos``.
    """
    gpu_mask = ring_block_mask_gpu(
        layer_type,
        cap,
        window,
        q_len,
        anchor_pos_mx,
        ctx_meta,
        dtype,
        bsz=bsz,
        use_metal=use_metal,
    )
    if gpu_mask is not None:
        return gpu_mask

    zero = mx.array(0.0, dtype=dtype)
    ninf = mx.array(-float("inf"), dtype=dtype)
    slots = mx.arange(cap, dtype=mx.int32)
    q_offsets = mx.arange(q_len, dtype=mx.int32)

    if int(bsz) == 1 and ctx_meta.ndim == 1:
        base_p = ctx_meta[0]
        stored_n = ctx_meta[1]
        write_p = ctx_meta[2]
        is_full = stored_n >= cap
        chrono_wrapped = (slots - write_p + cap) % cap
        chrono = mx.where(is_full, chrono_wrapped, slots)
        valid_slot = mx.where(is_full, mx.ones((cap,), dtype=mx.bool_), slots < stored_n)
        if window > 0:
            min_chrono = mx.maximum(stored_n - (window - 1), 0)
            valid_slot = valid_slot & (chrono >= min_chrono)
        slot_pos = base_p + chrono
        blk_pos = anchor_pos_mx + q_offsets
        q_pos = blk_pos[:, None]
        if layer_type == "sliding_attention" and window > 0:
            ctx_allowed = valid_slot[None, :] & (mx.abs(q_pos - slot_pos[None, :]) < window)
            blk_allowed = mx.abs(q_pos - blk_pos[None, :]) < window
        else:
            ctx_allowed = mx.broadcast_to(valid_slot[None, :], (q_len, cap))
            blk_allowed = mx.ones((q_len, q_len), dtype=mx.bool_)
        allowed = mx.concatenate([ctx_allowed, blk_allowed], axis=1)
        return mx.where(allowed, zero, ninf)[None, None, :, :]

    meta_2d = ctx_meta.reshape(int(bsz), 3)
    anc_1d = anchor_pos_mx.reshape(int(bsz))
    base_p = meta_2d[:, 0:1]
    stored_n = meta_2d[:, 1:2]
    write_p = meta_2d[:, 2:3]
    is_full = stored_n >= cap
    chrono_wrapped = (slots[None, :] - write_p + cap) % cap
    chrono = mx.where(is_full, chrono_wrapped, slots[None, :])
    valid_slot = mx.where(is_full, mx.ones((int(bsz), cap), dtype=mx.bool_), slots[None, :] < stored_n)
    if window > 0:
        min_chrono = mx.maximum(stored_n - (window - 1), 0)
        valid_slot = valid_slot & (chrono >= min_chrono)
    slot_pos = base_p + chrono  # [B, cap]
    blk_pos = anc_1d[:, None] + q_offsets[None, :]  # [B, q_len]
    q_pos = blk_pos[:, :, None]  # [B, q_len, 1]
    if layer_type == "sliding_attention" and window > 0:
        ctx_allowed = valid_slot[:, None, :] & (mx.abs(q_pos - slot_pos[:, None, :]) < window)
        blk_allowed = mx.abs(q_pos - blk_pos[:, None, :]) < window
    else:
        ctx_allowed = mx.broadcast_to(valid_slot[:, None, :], (int(bsz), q_len, cap))
        blk_allowed = mx.ones((int(bsz), q_len, q_len), dtype=mx.bool_)
    allowed = mx.concatenate([ctx_allowed, blk_allowed], axis=2)
    return mx.where(allowed, zero, ninf)[:, None, :, :]


class DFlash2Layer(nn.Module):
    """One sliding-attention transformer block with grouped dynamic convs."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        cfg: DFlash2Config,
        layer_idx: int,
        *,
        quant_bits: int | None = 8,
        quant_group_size: int = 64,
    ):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.layer_type = cfg.layer_types[layer_idx]
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.rope_theta = cfg.rope_theta
        self.window = cfg.sliding_window if self.layer_type == "sliding_attention" else 0

        self.input_norm = weights.pop("input_layernorm.weight")
        self.post_attn_norm = weights.pop("post_attention_layernorm.weight")
        self.q_norm = weights.pop("self_attn.q_norm.weight")
        self.k_norm = weights.pop("self_attn.k_norm.weight")

        q_w = weights.pop("self_attn.q_proj.weight")
        k_w = weights.pop("self_attn.k_proj.weight")
        v_w = weights.pop("self_attn.v_proj.weight")
        qkv_joined, (q_lin, k_lin, v_lin) = DraftLinear.join(
            [q_w, k_w, v_w], bits=quant_bits, group_size=quant_group_size
        )
        if qkv_joined is not None:
            # Register only the single joined projection in nn.Module.parameters() so
            # drafter.nbytes and ReplaySite pins never double-count weight bytes, while
            # exposing zero-copy DraftLinear views for q_proj/k_proj/v_proj/kv_proj.
            self.qkv_proj: DraftLinear | None = qkv_joined
            q_out = q_lin.out_features
            kv_out = k_lin.out_features + v_lin.out_features
            object.__setattr__(self, "kv_proj", qkv_joined.slice_rows(q_out, q_out + kv_out))
            object.__setattr__(self, "q_proj", q_lin)
            object.__setattr__(self, "k_proj", k_lin)
            object.__setattr__(self, "v_proj", v_lin)
        else:
            self.qkv_proj = None
            kv_joined, (k_lin2, v_lin2) = DraftLinear.join(
                [k_w, v_w], bits=quant_bits, group_size=quant_group_size
            )
            self.q_proj = q_lin
            if kv_joined is not None:
                self.kv_proj: DraftLinear | None = kv_joined
                object.__setattr__(self, "k_proj", k_lin2)
                object.__setattr__(self, "v_proj", v_lin2)
            else:
                self.kv_proj = None
                self.k_proj = k_lin2
                self.v_proj = v_lin2

        self.o_proj = DraftLinear.from_weight(
            weights.pop("self_attn.o_proj.weight"), bits=quant_bits, group_size=quant_group_size
        )

        gate_w = weights.pop("mlp.gate_proj.weight")
        up_w = weights.pop("mlp.up_proj.weight")
        gu_joined, (gate_lin, up_lin) = DraftLinear.join(
            [gate_w, up_w], bits=quant_bits, group_size=quant_group_size
        )
        if gu_joined is not None:
            self.gate_up_proj: DraftLinear | None = gu_joined
            object.__setattr__(self, "gate_proj", gate_lin)
            object.__setattr__(self, "up_proj", up_lin)
        else:
            self.gate_up_proj = None
            self.gate_proj = gate_lin
            self.up_proj = up_lin

        self.down_proj = DraftLinear.from_weight(
            weights.pop("mlp.down_proj.weight"), bits=quant_bits, group_size=quant_group_size
        )

        self.attention_conv: GroupedDynamicCausalConv | None = None
        self.mlp_conv: GroupedDynamicCausalConv | None = None
        if cfg.has_dynamic_conv:
            self.attention_conv = GroupedDynamicCausalConv(
                weights.pop("attention_conv.base_kernel"),
                DraftLinear.from_weight(
                    weights.pop("attention_conv.kernel_projection.weight"),
                    bits=quant_bits,
                    group_size=quant_group_size,
                ),
                kernel_size=cfg.conv_kernel_size,
                group_size=cfg.conv_group_size,
            )
            self.mlp_conv = GroupedDynamicCausalConv(
                weights.pop("mlp_conv.base_kernel"),
                DraftLinear.from_weight(
                    weights.pop("mlp_conv.kernel_projection.weight"),
                    bits=quant_bits,
                    group_size=quant_group_size,
                ),
                kernel_size=cfg.conv_kernel_size,
                group_size=cfg.conv_group_size,
            )

        if weights:
            raise ValueError(f"Unknown DFlash2 layer {layer_idx} weights: {sorted(weights)}")

    def _project_q(self, x: mx.array, offset: int | mx.array) -> mx.array:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.head_dim)
        q = mx.fast.rms_norm(q, self.q_norm, self.eps).transpose(0, 2, 1, 3)
        return mx.fast.rope(
            q,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )

    def _project_k(self, x: mx.array, offset: int | mx.array) -> mx.array:
        bsz, seq_len, _ = x.shape
        k = self.k_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
        k = mx.fast.rms_norm(k, self.k_norm, self.eps).transpose(0, 2, 1, 3)
        return mx.fast.rope(
            k,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )

    def _project_v(self, x: mx.array) -> mx.array:
        bsz, seq_len, _ = x.shape
        return self.v_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )

    def _project_qkv(
        self,
        x: mx.array,
        offset: int | mx.array,
        *,
        use_metal: bool = True,
    ) -> tuple[mx.array, mx.array, mx.array]:
        if self.qkv_proj is not None:
            qkv = self.qkv_proj(x)
            return qkv_prep_fused(
                qkv,
                self.q_norm,
                self.k_norm,
                offset,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                eps=self.eps,
                rope_theta=self.rope_theta,
                use_metal=use_metal,
            )
        bsz = int(x.shape[0])
        if isinstance(offset, mx.array) and offset.ndim == 1 and int(offset.shape[0]) == bsz and bsz > 1:
            qs = [self._project_q(x[b : b + 1], offset[b]) for b in range(bsz)]
            ks = [self._project_k(x[b : b + 1], offset[b]) for b in range(bsz)]
            return mx.concatenate(qs, axis=0), mx.concatenate(ks, axis=0), self._project_v(x)
        off_arg = offset[0] if (isinstance(offset, mx.array) and offset.ndim == 1) else offset
        return self._project_q(x, off_arg), self._project_k(x, off_arg), self._project_v(x)

    def project_context(self, enc: mx.array, first_pos: int) -> tuple[mx.array, mx.array]:
        if self.kv_proj is not None:
            bsz, seq_len, _ = enc.shape
            kv_dim = self.n_kv_heads * self.head_dim
            kv = self.kv_proj(enc)
            k = kv[..., :kv_dim].reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
            k = mx.fast.rms_norm(k, self.k_norm, self.eps).transpose(0, 2, 1, 3)
            k = mx.fast.rope(
                k,
                self.head_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=first_pos,
            )
            v = kv[..., kv_dim:].reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(
                0, 2, 1, 3
            )
            return k, v
        return self._project_k(enc, first_pos), self._project_v(enc)

    def forward_block(
        self,
        x: mx.array,
        ctx: ContextKv,
        anchor_pos: int,
        *,
        use_metal: bool = True,
    ) -> mx.array:
        bsz, q_len, _ = x.shape
        normed = mx.fast.rms_norm(x, self.input_norm, self.eps)
        attn_finish_dyn = None
        if self.attention_conv is not None:
            attn_in, attn_finish_dyn = self.attention_conv.prepare(normed, use_metal=use_metal)
        else:
            attn_in = normed

        q, bk, bv = self._project_qkv(attn_in, anchor_pos, use_metal=use_metal)

        max_ctx = (self.window - 1) if self.window > 0 else None
        ctx_k, ctx_v, ctx_base = ctx.ordered_kv(self.layer_idx, max_tokens=max_ctx)
        ctx_len = int(ctx_k.shape[2])
        kv_k = mx.concatenate([ctx_k, bk], axis=2) if ctx_len > 0 else bk
        kv_v = mx.concatenate([ctx_v, bv], axis=2) if ctx_len > 0 else bv

        mask = _build_block_mask(
            self.layer_type, ctx_base, ctx_len, anchor_pos, q_len, self.window, x.dtype
        )
        attn = mx.fast.scaled_dot_product_attention(
            q, kv_k, kv_v, scale=self.head_dim ** -0.5, mask=mask
        )
        attn_flat = attn.transpose(0, 2, 1, 3).reshape(bsz, q_len, self.n_heads * self.head_dim)
        o_out = self.o_proj(attn_flat)
        if self.attention_conv is not None and attn_finish_dyn is not None:
            x = self.attention_conv.finish(
                o_out, attn_finish_dyn, residual=x, use_metal=use_metal
            )
        else:
            x = x + o_out

        ff_normed = mx.fast.rms_norm(x, self.post_attn_norm, self.eps)
        mlp_finish_dyn = None
        if self.mlp_conv is not None:
            mlp_in, mlp_finish_dyn = self.mlp_conv.prepare(ff_normed, use_metal=use_metal)
        else:
            mlp_in = ff_normed

        if self.gate_up_proj is not None:
            mlp_mid = swiglu_joined(self.gate_up_proj(mlp_in), use_metal=use_metal)
        else:
            gate = self.gate_proj(mlp_in)
            up = self.up_proj(mlp_in)
            mlp_mid = nn.silu(gate) * up
        mlp_out = self.down_proj(mlp_mid)
        if self.mlp_conv is not None and mlp_finish_dyn is not None:
            return self.mlp_conv.finish(
                mlp_out, mlp_finish_dyn, residual=x, use_metal=use_metal
            )
        return x + mlp_out

    def forward_block_ring(
        self,
        x: mx.array,
        ctx_k: mx.array,
        ctx_v: mx.array,
        anchor_pos: mx.array,
        ring_mask: mx.array,
        *,
        use_metal: bool = True,
    ) -> mx.array:
        """Pure-array block forward reading fixed-shape physical ring buffers in place (B >= 1)."""
        bsz, q_len, _ = x.shape
        normed = mx.fast.rms_norm(x, self.input_norm, self.eps)
        attn_finish_dyn = None
        if self.attention_conv is not None:
            attn_in, attn_finish_dyn = self.attention_conv.prepare(normed, use_metal=use_metal)
        else:
            attn_in = normed

        q, bk, bv = self._project_qkv(attn_in, anchor_pos, use_metal=use_metal)

        kv_k = mx.concatenate([ctx_k, bk], axis=2)
        kv_v = mx.concatenate([ctx_v, bv], axis=2)

        attn = mx.fast.scaled_dot_product_attention(
            q, kv_k, kv_v, scale=self.head_dim ** -0.5, mask=ring_mask
        )
        attn_flat = attn.transpose(0, 2, 1, 3).reshape(bsz, q_len, self.n_heads * self.head_dim)
        o_out = self.o_proj(attn_flat)
        if self.attention_conv is not None and attn_finish_dyn is not None:
            x = self.attention_conv.finish(
                o_out, attn_finish_dyn, residual=x, use_metal=use_metal
            )
        else:
            x = x + o_out

        ff_normed = mx.fast.rms_norm(x, self.post_attn_norm, self.eps)
        mlp_finish_dyn = None
        if self.mlp_conv is not None:
            mlp_in, mlp_finish_dyn = self.mlp_conv.prepare(ff_normed, use_metal=use_metal)
        else:
            mlp_in = ff_normed

        if self.gate_up_proj is not None:
            mlp_mid = swiglu_joined(self.gate_up_proj(mlp_in), use_metal=use_metal)
        else:
            gate = self.gate_proj(mlp_in)
            up = self.up_proj(mlp_in)
            mlp_mid = nn.silu(gate) * up
        mlp_out = self.down_proj(mlp_mid)
        if self.mlp_conv is not None and mlp_finish_dyn is not None:
            return self.mlp_conv.finish(
                mlp_out, mlp_finish_dyn, residual=x, use_metal=use_metal
            )
        return x + mlp_out


class CandidateSelector(nn.Module):
    """DFlash2 low-rank pairwise candidate selector with dense gather codebooks."""

    def __init__(
        self,
        pred_codebook: mx.array,
        succ_codebook: mx.array,
        hidden_projection: DraftLinear,
        *,
        top_k: int = 16,
        softcap: float = 30.0,
        softcap_mode: str = "after_correction",
    ):
        super().__init__()
        if pred_codebook.ndim != 2 or succ_codebook.ndim != 2:
            raise ValueError(
                f"Selector codebooks must be 2D; got {pred_codebook.shape} and {succ_codebook.shape}"
            )
        rank = int(pred_codebook.shape[1])
        if int(succ_codebook.shape[1]) != rank:
            raise ValueError(
                f"Selector codebook rank mismatch: pred={rank}, succ={int(succ_codebook.shape[1])}"
            )
        if hidden_projection.out_features != rank:
            raise ValueError(
                f"Selector hidden_projection output width ({hidden_projection.out_features}) != codebook rank ({rank})"
            )
        self.pred_codebook = pred_codebook  # [vocab, rank] dense BF16/FP16
        self.succ_codebook = succ_codebook  # [vocab, rank] dense BF16/FP16
        self.hidden_projection = hidden_projection  # [rank, hidden]
        self.top_k = int(top_k)
        self.softcap = float(softcap)
        self.softcap_mode = str(softcap_mode)

    def score_lattice(
        self,
        draft_hidden: mx.array,
        draft_logits: mx.array,
        anchor_id: int,
        *,
        edge_weight: float = 1.0,
        use_metal: bool = True,
    ) -> dict[str, mx.array]:
        """Extract top-K unary candidates and compute pairwise selector edge scores."""
        vocab_dim = int(draft_logits.shape[-1])
        pred_rows = int(self.pred_codebook.shape[0])
        succ_rows = int(self.succ_codebook.shape[0])
        if vocab_dim > pred_rows or vocab_dim > succ_rows:
            raise ValueError(
                f"Selector codebooks ({pred_rows}, {succ_rows}) do not cover logits vocab ({vocab_dim})"
            )
        aid = int(anchor_id)
        if aid < 0 or aid >= pred_rows:
            raise ValueError(
                f"anchor_id ({aid}) out of bounds for predecessor_codebook ({pred_rows} rows)"
            )
        cands, unary = topk_logits_sharded(draft_logits, self.top_k, use_metal=use_metal)
        h_proj = self.hidden_projection(draft_hidden)
        scores0, scores_edges = selector_edge_scores(
            cands,
            unary,
            h_proj,
            self.pred_codebook,
            self.succ_codebook,
            int(anchor_id),
            softcap=self.softcap,
            softcap_mode=self.softcap_mode,
            edge_weight=edge_weight,
            use_metal=use_metal,
        )
        return {
            "candidates": cands[0] if cands.ndim == 3 else cands,
            "unary": unary[0] if unary.ndim == 3 else unary,
            "scores0": scores0,
            "scores_edges": scores_edges,
        }

    def score_lattice_arrays(
        self,
        draft_hidden: mx.array,
        draft_logits: mx.array,
        anchor_arr: mx.array,
        selector_params: mx.array,
        *,
        use_metal: bool = True,
    ) -> list[mx.array]:
        """Pure-array selector scoring for 1-CB ReplaySite (zero dynamic Python-scalar constants).

        Returns 3 disjoint contiguous arrays ``[candidates, unary, all_scores]`` so ``ReplaySite``
        outputs never alias each other; callers slice ``scores0 = all_scores[0]`` and
        ``scores_edges = all_scores[1:].reshape(m - 1, k, k)`` outside the recorded graph.
        """
        # ``squeeze``, a view, not ``[0]``: a plain number is a gather by an index buffer the library makes, and a program
        # whose index was recycled while it was recorded is refused for good.
        logits_2d = draft_logits.squeeze(0) if draft_logits.ndim == 3 else draft_logits
        c2, u2 = topk_logits_sharded(logits_2d, self.top_k, use_metal=use_metal)
        h_proj = self.hidden_projection(draft_hidden)
        hp = h_proj.squeeze(0) if h_proj.ndim == 3 else h_proj
        m, k = int(c2.shape[0]), int(c2.shape[1])
        rank = int(hp.shape[-1])

        if (
            dflash2_kernels._gpu_ready(use_metal)
            and 1 <= k <= 16
            and self.pred_codebook.dtype in _METAL_DTYPES
            and self.succ_codebook.dtype == self.pred_codebook.dtype
        ):
            dt = self.pred_codebook.dtype
            total_rows = 1 + max(0, m - 1) * k
            try:
                all_scores = dflash2_kernels._selector_edges_kernel()(
                    inputs=[
                        mx.contiguous(c2.astype(mx.int32)),
                        mx.contiguous(u2.astype(mx.float32)),
                        mx.contiguous(hp.astype(dt)),
                        mx.contiguous(self.pred_codebook),
                        mx.contiguous(self.succ_codebook),
                        anchor_arr,
                        selector_params,
                    ],
                    template=[
                        ("T", dt),
                        ("M", m),
                        ("K", k),
                        ("R", rank),
                        ("AFTER_CORRECTION", 1 if self.softcap_mode == "after_correction" else 0),
                    ],
                    grid=(32 * k, total_rows, 1),
                    threadgroup=(32 * k, 1, 1),
                    output_shapes=[(total_rows, k)],
                    output_dtypes=[mx.float32],
                )[0]
                return [c2, u2, all_scores]
            except launch_limits.GroupRefused:
                pass

        # Pure-MLX fallback reading anchor_arr & selector_params dynamically (no Python scalars).
        u_f = u2.astype(mx.float32)
        hp_f = hp.astype(mx.float32)
        cap = float(self.softcap or 0.0)
        ew = selector_params[1]
        u_base = (
            (mx.tanh(u_f / cap) * cap)
            if (cap > 0.0 and self.softcap_mode == "before_correction")
            else u_f
        )
        flat_cands = c2.reshape(-1)
        pred_rows = self.pred_codebook[flat_cands].astype(mx.float32).reshape(m, k, -1)
        succ_rows = self.succ_codebook[flat_cands].astype(mx.float32).reshape(m, k, -1)
        anchor_vec = self.pred_codebook[anchor_arr[0]].astype(mx.float32)
        ah0 = anchor_vec * hp_f[0]
        dot0 = succ_rows[0] @ ah0
        raw0 = u_base[0] + ew * dot0
        scores0 = (
            (mx.tanh(raw0 / cap) * cap)
            if (cap > 0.0 and self.softcap_mode == "after_correction")
            else raw0
        ).astype(mx.float32)
        if m > 1:
            ah = pred_rows[:-1] * hp_f[1:, None, :]
            dots = ah @ succ_rows[1:].swapaxes(-1, -2)
            raw_edges = u_base[1:, None, :] + ew * dots
            scores_edges = (
                (mx.tanh(raw_edges / cap) * cap)
                if (cap > 0.0 and self.softcap_mode == "after_correction")
                else raw_edges
            ).astype(mx.float32)
            all_scores = mx.concatenate([scores0[None, :], scores_edges.reshape(-1, k)], axis=0)
        else:
            all_scores = scores0[None, :]
        return [c2, u2, all_scores]

    def score_lattice_batch(
        self,
        draft_hidden: mx.array,
        draft_logits: mx.array,
        anchor_ids: list[int] | tuple[int, ...] | mx.array,
        *,
        edge_weight: float = 1.0,
        use_metal: bool = True,
    ) -> dict[str, mx.array]:
        """Batched candidate lattice scoring for ``B >= 1`` returning ``[B, ...]`` tensors."""
        vocab_dim = int(draft_logits.shape[-1])
        pred_rows = int(self.pred_codebook.shape[0])
        succ_rows = int(self.succ_codebook.shape[0])
        if vocab_dim > pred_rows or vocab_dim > succ_rows:
            raise ValueError(
                f"Selector codebooks ({pred_rows}, {succ_rows}) do not cover logits vocab ({vocab_dim})"
            )
        cands, unary = topk_logits_sharded(draft_logits, self.top_k, use_metal=use_metal)
        h_proj = self.hidden_projection(draft_hidden)
        scores0, scores_edges = selector_edge_scores_batch(
            cands,
            unary,
            h_proj,
            self.pred_codebook,
            self.succ_codebook,
            anchor_ids,
            softcap=self.softcap,
            softcap_mode=self.softcap_mode,
            edge_weight=edge_weight,
            use_metal=use_metal,
        )
        return {
            "candidates": cands,
            "unary": unary,
            "scores0": scores0,
            "scores_edges": scores_edges,
        }


class DFlash2Drafter(nn.Module):
    """Complete 5-layer Inkling DFlash2 sidecar drafter with Q8 g64 draft projections."""

    def __init__(
        self,
        config: DFlash2Config,
        weights: dict[str, mx.array],
        *,
        quant_bits: int | None = 8,
        quant_group_size: int = 64,
        target_unembed: mx.array | AffineWeight | None = None,
        draft_head_bits: int | None | object = _AUTO_DRAFT_HEAD,
    ):
        super().__init__()
        self.cfg = config
        self.quant_bits = quant_bits
        self.quant_group_size = int(quant_group_size)
        remaining = dict(weights)

        fc_key = "fc.weight" if "fc.weight" in remaining else "encoder.fc.weight"
        enc_norm_key = (
            "hidden_norm.weight"
            if "hidden_norm.weight" in remaining
            else "encoder.output_norm_enc.weight"
        )
        self.fc = DraftLinear.from_weight(
            remaining.pop(fc_key), bits=quant_bits, group_size=quant_group_size
        )
        self.hidden_norm = remaining.pop(enc_norm_key)
        self.norm = remaining.pop("norm.weight")

        self.layers: list[DFlash2Layer] = []
        for idx in range(config.num_hidden_layers):
            stem = f"layers.{idx}."
            local = {
                key[len(stem) :]: remaining.pop(key)
                for key in tuple(remaining)
                if key.startswith(stem)
            }
            self.layers.append(
                DFlash2Layer(
                    local,
                    config,
                    idx,
                    quant_bits=quant_bits,
                    quant_group_size=quant_group_size,
                )
            )

        self.selector: CandidateSelector | None = None
        if config.has_selector:
            pred_key = (
                "candidate_selector.predecessor_codebook"
                if "candidate_selector.predecessor_codebook" in remaining
                else "candidate_selector.predecessor_codebook.weight"
            )
            succ_key = (
                "candidate_selector.successor_codebook"
                if "candidate_selector.successor_codebook" in remaining
                else "candidate_selector.successor_codebook.weight"
            )
            pred_cb = remaining.pop(pred_key)
            succ_cb = remaining.pop(succ_key)
            min_vocab = config.effective_vocab_size
            if pred_cb.ndim != 2 or int(pred_cb.shape[1]) != config.selector_rank:
                raise ValueError(
                    f"predecessor_codebook shape {pred_cb.shape} incompatible with rank {config.selector_rank}"
                )
            if int(pred_cb.shape[0]) < min_vocab:
                raise ValueError(
                    f"predecessor_codebook rows ({int(pred_cb.shape[0])}) < effective_vocab_size ({min_vocab})"
                )
            if succ_cb.ndim != 2 or int(succ_cb.shape[1]) != config.selector_rank:
                raise ValueError(
                    f"successor_codebook shape {succ_cb.shape} incompatible with rank {config.selector_rank}"
                )
            if int(succ_cb.shape[0]) < min_vocab:
                raise ValueError(
                    f"successor_codebook rows ({int(succ_cb.shape[0])}) < effective_vocab_size ({min_vocab})"
                )
            hproj_w = remaining.pop("candidate_selector.hidden_projection.weight")
            if isinstance(hproj_w, mx.array) and hproj_w.ndim != 2:
                raise ValueError(
                    f"candidate_selector.hidden_projection.weight must be 2D; got {hproj_w.shape}"
                )
            hproj = DraftLinear.from_weight(
                hproj_w,
                bits=quant_bits,
                group_size=quant_group_size,
            )
            if hproj.out_features != config.selector_rank or hproj.in_features != config.hidden_size:
                raise ValueError(
                    f"candidate_selector.hidden_projection shape ({hproj.out_features}, {hproj.in_features}) "
                    f"incompatible with (selector_rank={config.selector_rank}, hidden_size={config.hidden_size})"
                )
            self.selector = CandidateSelector(
                pred_cb,
                succ_cb,
                hproj,
                top_k=config.selector_top_k,
                softcap=config.final_logit_softcapping,
                softcap_mode=config.selector_softcap_mode,
            )

        if remaining:
            raise ValueError(f"Unrecognized DFlash2 weights: {sorted(remaining)}")

        self.width = config.block_size
        self.mask_token_id = config.mask_token_id
        self.target_layer_ids = config.target_layer_ids
        self.quant_bits = quant_bits
        eff_head_bits = (
            dflash2_draft_head_bits()
            if draft_head_bits is _AUTO_DRAFT_HEAD
            else draft_head_bits
        )
        self.draft_unembed = (
            quantize_draft_head(target_unembed, bits=eff_head_bits)
            if target_unembed is not None and eff_head_bits is not None
            else None
        )
        # Native ReplaySite telemetry (stored via object.__setattr__ so nn.Module never
        # registers replay state or external weight pins inside self.parameters()).
        object.__setattr__(self, "_replay_extra_pins", [])
        object.__setattr__(self, "_draft_replay_native_rounds", 0)
        object.__setattr__(self, "_draft_replay_mlx_rounds", 0)
        object.__setattr__(self, "_draft_replay_eager_rounds", 0)
        object.__setattr__(self, "_draft_replay_last_route", "")
        object.__setattr__(self, "_draft_replay_last_decline", None)
        object.__setattr__(self, "_draft_replay_declines", {})

    def draft_head(self, target_unembed: mx.array | AffineWeight) -> mx.array | AffineWeight:
        """Return the active draft vocabulary head (Q8 draft_unembed when engaged, else target)."""
        return self.draft_unembed if self.draft_unembed is not None else target_unembed

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        target_text_config: dict[str, Any] | None = None,
        quant_bits: int | None = None,
        quant_group_size: int = 64,
        target_unembed: mx.array | AffineWeight | None = None,
        draft_head_bits: int | None | object = _AUTO_DRAFT_HEAD,
    ) -> DFlash2Drafter:
        root = Path(directory)
        target_vocab = (
            int(target_text_config.get("unpadded_vocab_size") or target_text_config["vocab_size"])
            if target_text_config is not None
            else None
        )
        cfg = DFlash2Config.from_dir(root, target_vocab_size=target_vocab)
        if target_text_config is not None:
            cfg.validate_against_target(target_text_config)

        weight_files = sorted(root.glob("*.safetensors"))
        if not weight_files:
            raise FileNotFoundError(f"No .safetensors files found in DFlash2 directory {root}")
        weights: dict[str, mx.array] = {}
        for wf in weight_files:
            loaded = mx.load(str(wf))
            for k, v in loaded.items():
                if k in weights:
                    raise ValueError(f"Duplicate DFlash2 weight tensor {k!r}")
                weights[k] = v

        eff_bits = dflash2_quant_bits() if quant_bits is None else quant_bits
        drafter = cls(
            cfg,
            weights,
            quant_bits=eff_bits,
            quant_group_size=quant_group_size,
            target_unembed=target_unembed,
            draft_head_bits=draft_head_bits,
        )
        mx.eval(drafter.parameters())
        return drafter

    def make_cache(self, *, dtype: mx.Dtype | None = None) -> ContextKv:
        dt = self.hidden_norm.dtype if dtype is None else dtype
        return ContextKv(
            num_layers=self.cfg.num_hidden_layers,
            num_kv_heads=self.cfg.num_key_value_heads,
            head_dim=self.cfg.head_dim,
            window=self.cfg.sliding_window or 2048,
            dtype=dt,
        )

    @property
    def nbytes(self) -> int:
        """Total resident parameter bytes owned by this DFlash2 sidecar drafter."""
        from mlx.utils import tree_flatten

        seen: set[int] = set()
        total = 0
        for _name, value in tree_flatten(self.parameters()):
            if isinstance(value, mx.array) and id(value) not in seen:
                seen.add(id(value))
                total += int(value.nbytes)
        return total

    def encode_context(self, captures: list[mx.array] | tuple[mx.array, ...]) -> mx.array:
        """Fuse target trunk taps ``[5, 23, 41, final_norm]`` -> ``fc`` -> ``hidden_norm``."""
        if len(captures) != len(self.cfg.target_layer_ids):
            raise ValueError(
                f"Expected {len(self.cfg.target_layer_ids)} target taps, got {len(captures)}"
            )
        cat = mx.concatenate(list(captures), axis=-1).astype(self.hidden_norm.dtype)
        projected = self.fc(cat)
        return mx.fast.rms_norm(projected, self.hidden_norm, self.cfg.rms_norm_eps)

    def observe(
        self,
        captures: list[mx.array] | tuple[mx.array, ...],
        ctx: ContextKv,
        *,
        first_pos: int | None = None,
        record_undo: bool = True,
    ) -> None:
        """Project newly committed target taps and append into the 2048-window ``ContextKv``."""
        pos = ctx.logical_len if first_pos is None else int(first_pos)
        if pos != ctx.logical_len:
            raise ValueError(
                f"Non-contiguous ContextKv append: first_pos={pos} != logical_len={ctx.logical_len}"
            )
        enc = self.encode_context(captures)
        # Skip oldest rows if a large prompt chunk exceeds the sliding window; keep absolute RoPE pos!
        n = int(enc.shape[1])
        skip = 0
        if n > ctx.capacity:
            skip = n - ctx.capacity
            enc = enc[:, skip:, :]
            pos += skip
        layer_kvs = [layer.project_context(enc, pos) for layer in self.layers]
        ctx.append(layer_kvs, record_undo=record_undo, skipped_prefix=skip)

    def forward_block(
        self,
        noise_embeds: mx.array,
        ctx: ContextKv,
        anchor_pos: int | None = None,
        *,
        use_metal: bool = True,
    ) -> mx.array:
        """Run 5 parallel sliding-attention layers over ``[anchor, mask_1 .. mask_{B-1}]``.

        Never mutates ``ctx`` (block KV stay ephemeral).
        """
        pos = ctx.logical_len if anchor_pos is None else int(anchor_pos)
        x = noise_embeds.astype(self.hidden_norm.dtype)
        for layer in self.layers:
            x = layer.forward_block(x, ctx, pos, use_metal=use_metal)
        return mx.fast.rms_norm(x, self.norm, self.cfg.rms_norm_eps)

    def draft_logits(
        self,
        draft_hidden: mx.array,
        target_unembed: mx.array | AffineWeight,
    ) -> mx.array:
        """Project draft hidden rows ``[1, m, H]`` through target/draft head, cropped to valid vocab.

        When a candidate selector is active, raw unary logits (after ``output_multiplier``) are
        returned without softcapping so ``CandidateSelector`` applies ``final_logit_softcapping``
        exactly once according to ``selector_softcap_mode``.
        """
        head = self.draft_unembed if self.draft_unembed is not None else target_unembed
        if isinstance(head, AffineWeight):
            x_head = (
                draft_hidden
                if draft_hidden.dtype == head.scales.dtype
                else draft_hidden.astype(head.scales.dtype)
            )
            logits = head.product(x_head)
        else:
            logits = draft_hidden.astype(head.dtype) @ head.T
        valid_v = self.cfg.effective_vocab_size
        if int(logits.shape[-1]) > valid_v:
            logits = logits[..., :valid_v]
        if self.cfg.output_multiplier != 1.0:
            logits = logits * mx.array(self.cfg.output_multiplier, dtype=logits.dtype)
        if self.cfg.final_logit_softcapping > 0.0 and not self.cfg.has_selector:
            cap = mx.array(self.cfg.final_logit_softcapping, dtype=logits.dtype)
            logits = mx.tanh(logits / cap) * cap
        return logits

    def _record_draft_decline(self, reason: str | None) -> None:
        key = str(reason or "unknown").strip().lower().replace(" ", "_")
        if not key.startswith("dflash2_draft_"):
            key = f"dflash2_draft_{key}"
        counts = getattr(self, "_draft_replay_declines", None)
        if not isinstance(counts, dict):
            counts = {}
            object.__setattr__(self, "_draft_replay_declines", counts)
        counts[key] = int(counts.get(key, 0)) + 1

    def draft_replay_stats(self) -> dict[str, Any]:
        """Return native ReplaySite telemetry for ``DFlash2Drafter.draft_lattice``."""
        return {
            "enabled": draft_replay_enabled(),
            "native_rounds": int(getattr(self, "_draft_replay_native_rounds", 0)),
            "mlx_rounds": int(getattr(self, "_draft_replay_mlx_rounds", 0)),
            "eager_rounds": int(getattr(self, "_draft_replay_eager_rounds", 0)),
            "last_route": str(getattr(self, "_draft_replay_last_route", "")),
            "last_decline": getattr(self, "_draft_replay_last_decline", None),
            "decline_counts": dict(getattr(self, "_draft_replay_declines", {}) or {}),
        }

    def _draft_forward_body(
        self,
        embed_fn: Callable[[mx.array], mx.array],
        target_unembed: mx.array | AffineWeight,
        x_in: mx.array,
        anchor_pos_mx: mx.array,
        ctx_meta: mx.array,
        anchor_arr: mx.array,
        selector_params: mx.array,
        ctx_ks: list[mx.array],
        ctx_vs: list[mx.array],
        *,
        embed_in_site: bool,
        cap: int,
        use_metal: bool,
    ) -> list[mx.array]:
        """Pure-array 5-layer draft forward + selector scoring for 1-CB ReplaySite."""
        noise_embeds = embed_fn(x_in) if embed_in_site else x_in
        x = noise_embeds.astype(self.hidden_norm.dtype)
        q_len = int(x.shape[1])

        ring_masks: dict[tuple[str, int], mx.array] = {}
        for li, layer in enumerate(self.layers):
            mkey = (layer.layer_type, layer.window)
            rmask = ring_masks.get(mkey)
            if rmask is None:
                rmask = _build_ring_block_mask(
                    layer.layer_type,
                    cap,
                    layer.window,
                    q_len,
                    anchor_pos_mx,
                    ctx_meta,
                    x.dtype,
                    bsz=1,
                    use_metal=use_metal,
                )
                ring_masks[mkey] = rmask
            x = layer.forward_block_ring(
                x, ctx_ks[li], ctx_vs[li], anchor_pos_mx, rmask, use_metal=use_metal
            )

        blk_hidden = mx.fast.rms_norm(x, self.norm, self.cfg.rms_norm_eps)
        draft_hidden = blk_hidden[:, 1:, :]
        logits = self.draft_logits(draft_hidden, target_unembed)
        assert self.selector is not None
        return self.selector.score_lattice_arrays(
            draft_hidden,
            logits,
            anchor_arr,
            selector_params,
            use_metal=use_metal,
        )

    def draft_lattice(
        self,
        embed_fn: Callable[[mx.array], mx.array],
        target_unembed: mx.array | AffineWeight,
        anchor_id: int,
        ctx: ContextKv,
        *,
        anchor_pos: int | None = None,
        block_size: int | None = None,
        edge_weight: float = 1.0,
        use_metal: bool = True,
    ) -> dict[str, mx.array]:
        """Run one parallel block forward + selector lattice scoring for ``anchor_id``.

        Uses a single-command-buffer native ``ReplaySite`` (``inkling.dflash2_draft``,
        ``split=0``) over pre-allocated fixed-shape ``ContextKv`` ring buffers on Metal GPU,
        with clean eager fallback when ``MTPLX_INKLING_DFLASH2_DRAFT_REPLAY=0``,
        ``ctx.stored == 0``, ``use_metal=False``, or off GPU.
        """
        bs = self.cfg.block_size if block_size is None else int(block_size)
        if bs < 2 or bs > self.cfg.block_size:
            raise ValueError(f"block_size must be in [2, {self.cfg.block_size}], got {bs}")
        aid = int(anchor_id)
        pos = ctx.logical_len if anchor_pos is None else int(anchor_pos)
        block_ids = mx.array([[aid] + [self.mask_token_id] * (bs - 1)], dtype=mx.int32)

        replay_decline: str | None = None
        if not draft_replay_enabled():
            replay_decline = "draft_replay_disabled_by_env"
        elif not _draft_replay_ready(use_metal):
            replay_decline = "cpu_or_metal_off"
        elif engine_runtime.mode() == "0":
            replay_decline = "native_engine_off"
        elif self.selector is None:
            replay_decline = "no_selector"
        elif ctx.stored <= 0:
            replay_decline = "empty_ctx"
        elif len(ctx._keys) != len(self.layers) or any(
            k is None or v is None for k, v in zip(ctx._keys, ctx._values)
        ):
            replay_decline = "unallocated_ctx"
        else:
            expected_kv_shape = (1, self.cfg.num_key_value_heads, ctx.capacity, self.cfg.head_dim)
            if any(
                tuple(k.shape) != expected_kv_shape or tuple(v.shape) != expected_kv_shape
                for k, v in zip(ctx._keys, ctx._values)
            ):
                replay_decline = "unexpected_ctx_shape"

        if replay_decline is None:
            pred_rows = int(self.selector.pred_codebook.shape[0])
            succ_rows = int(self.selector.succ_codebook.shape[0])
            if self.cfg.effective_vocab_size > pred_rows or self.cfg.effective_vocab_size > succ_rows:
                raise ValueError(
                    f"Selector codebooks ({pred_rows}, {succ_rows}) do not cover logits vocab ({self.cfg.effective_vocab_size})"
                )
            if aid < 0 or aid >= pred_rows:
                raise ValueError(
                    f"anchor_id ({aid}) out of bounds for predecessor_codebook ({pred_rows} rows)"
                )

            replay = draft_site(self)
            if replay.declined():
                replay_decline = "engine_unavailable"
            else:
                head = self.draft_unembed if self.draft_unembed is not None else target_unembed
                embed_pins = _extract_weight_arrays(embed_fn)
                embed_in_site = bool(embed_pins)
                extra_pins = _extract_weight_arrays(head)
                if embed_in_site:
                    extra_pins.extend(embed_pins)
                object.__setattr__(self, "_replay_extra_pins", extra_pins)

                x_in = block_ids if embed_in_site else embed_fn(block_ids)
                anchor_pos_mx = mx.array(pos, dtype=mx.int32)
                ctx_meta = mx.array([ctx.base_pos, ctx.stored, ctx.write_idx], dtype=mx.int32)
                anchor_arr = mx.array([aid], dtype=mx.int32)
                selector_params = mx.array(
                    [float(self.selector.softcap or 0.0), float(edge_weight)], dtype=mx.float32
                )
                ctx_ks = [k for k in ctx._keys if k is not None]
                ctx_vs = [v for v in ctx._values if v is not None]
                inputs: list[mx.array] = [
                    x_in,
                    anchor_pos_mx,
                    ctx_meta,
                    anchor_arr,
                    selector_params,
                ]
                for k_buf, v_buf in zip(ctx_ks, ctx_vs):
                    inputs.append(k_buf)
                    inputs.append(v_buf)

                geometry = (
                    bs,
                    ctx.capacity,
                    str(ctx.dtype),
                    embed_in_site,
                    id(head),
                    id(embed_fn) if embed_in_site else 0,
                    bool(use_metal),
                )
                started = time.perf_counter()
                if not replay.plan(geometry, family=geometry):
                    reason = replay.last_decline or "declined"
                    del inputs
                    outputs = self._draft_forward_body(
                        embed_fn,
                        target_unembed,
                        x_in,
                        anchor_pos_mx,
                        ctx_meta,
                        anchor_arr,
                        selector_params,
                        ctx_ks,
                        ctx_vs,
                        embed_in_site=embed_in_site,
                        cap=ctx.capacity,
                        use_metal=use_metal,
                    )
                    object.__setattr__(
                        self,
                        "_draft_replay_mlx_rounds",
                        int(getattr(self, "_draft_replay_mlx_rounds", 0)) + 1,
                    )
                    object.__setattr__(self, "_draft_replay_last_route", f"draft_replay_mlx:{reason}")
                    object.__setattr__(self, "_draft_replay_last_decline", reason)
                    self._record_draft_decline(reason)
                else:
                    ticket = replay.begin(geometry, inputs, planned=True, started=started)
                    del inputs
                    if ticket.native:
                        outputs = ticket.outputs
                        ticket.finish(outputs)
                        object.__setattr__(
                            self,
                            "_draft_replay_native_rounds",
                            int(getattr(self, "_draft_replay_native_rounds", 0)) + 1,
                        )
                        object.__setattr__(self, "_draft_replay_last_route", f"draft_native_b{bs}")
                        object.__setattr__(self, "_draft_replay_last_decline", None)
                    else:
                        outputs = self._draft_forward_body(
                            embed_fn,
                            target_unembed,
                            x_in,
                            anchor_pos_mx,
                            ctx_meta,
                            anchor_arr,
                            selector_params,
                            ctx_ks,
                            ctx_vs,
                            embed_in_site=embed_in_site,
                            cap=ctx.capacity,
                            use_metal=use_metal,
                        )
                        ticket.finish(outputs)
                        reason = ticket.reason or ticket.kind
                        object.__setattr__(
                            self,
                            "_draft_replay_mlx_rounds",
                            int(getattr(self, "_draft_replay_mlx_rounds", 0)) + 1,
                        )
                        object.__setattr__(
                            self, "_draft_replay_last_route", f"draft_replay_{ticket.kind}"
                        )
                        object.__setattr__(
                            self,
                            "_draft_replay_last_decline",
                            reason if ticket.kind == "fallback" else None,
                        )
                        self._record_draft_decline(reason)
                c_out, u_out, all_scores = outputs[0], outputs[1], outputs[2]
                m_out, k_out = int(c_out.shape[0]), int(c_out.shape[1])
                scores0_out = all_scores[0]
                scores_edges_out = (
                    all_scores[1:].reshape(m_out - 1, k_out, k_out)
                    if m_out > 1
                    else mx.zeros((0, k_out, k_out), dtype=mx.float32)
                )
                return {
                    "candidates": c_out,
                    "unary": u_out,
                    "scores0": scores0_out,
                    "scores_edges": scores_edges_out,
                }

        object.__setattr__(
            self,
            "_draft_replay_eager_rounds",
            int(getattr(self, "_draft_replay_eager_rounds", 0)) + 1,
        )
        object.__setattr__(self, "_draft_replay_last_route", "draft_eager")
        object.__setattr__(self, "_draft_replay_last_decline", replay_decline)
        self._record_draft_decline(replay_decline)

        noise_embeds = embed_fn(block_ids)
        blk_hidden = self.forward_block(
            noise_embeds, ctx, anchor_pos=pos, use_metal=use_metal
        )
        draft_hidden = blk_hidden[:, 1:, :]
        logits = self.draft_logits(draft_hidden, target_unembed)
        if self.selector is not None:
            return self.selector.score_lattice(
                draft_hidden,
                logits,
                aid,
                edge_weight=edge_weight,
                use_metal=use_metal,
            )
        # Fallback if a config disables the selector: unary top-K with zero edge scores.
        cands, unary = topk_logits_sharded(logits, k=min(16, int(logits.shape[-1])), use_metal=use_metal)
        c2 = cands[0]
        u2 = unary[0]
        m, k = int(c2.shape[0]), int(c2.shape[1])
        scores0 = u2[0]
        scores_edges = (
            mx.broadcast_to(u2[1:, None, :], (m - 1, k, k))
            if m > 1
            else mx.zeros((0, k, k), dtype=mx.float32)
        )
        return {
            "candidates": c2,
            "unary": u2,
            "scores0": scores0,
            "scores_edges": scores_edges,
        }

    def draft_lattice_batch(
        self,
        embed_fn: Callable[[mx.array], mx.array],
        target_unembed: mx.array | AffineWeight,
        anchor_ids: list[int] | tuple[int, ...] | mx.array,
        ctxs: list[ContextKv] | tuple[ContextKv, ...],
        *,
        anchor_positions: list[int] | tuple[int, ...] | None = None,
        block_size: int | None = None,
        edge_weight: float = 1.0,
        use_metal: bool = True,
    ) -> dict[str, mx.array]:
        """Batched 5-layer DFlash2 forward + Q8 draft head + selector lattice for ``B >= 1`` lanes.

        Shares every draft layer and draft-head weight read across all ``B`` concurrent slots
        in one forward pass while preserving exact per-lane ``ContextKv`` ring positions and masks.
        Returns tensors with leading batch dimension ``B``:
        ``{"candidates": [B, m, K], "unary": [B, m, K], "scores0": [B, K], "scores_edges": [B, m-1, K, K]}``.
        """
        anc_list = (
            [int(v) for v in anchor_ids.reshape(-1).tolist()]
            if isinstance(anchor_ids, mx.array)
            else [int(v) for v in anchor_ids]
        )
        bsz = len(anc_list)
        if bsz == 0 or len(ctxs) != bsz:
            raise ValueError(f"Mismatched batch anchor_ids ({bsz}) and ctxs ({len(ctxs)})")

        if bsz == 1:
            pos0 = ctxs[0].logical_len if anchor_positions is None else int(anchor_positions[0])
            single = self.draft_lattice(
                embed_fn,
                target_unembed,
                anc_list[0],
                ctxs[0],
                anchor_pos=pos0,
                block_size=block_size,
                edge_weight=edge_weight,
                use_metal=use_metal,
            )
            return {k: v[None] for k, v in single.items()}

        bs = self.cfg.block_size if block_size is None else int(block_size)
        if bs < 2 or bs > self.cfg.block_size:
            raise ValueError(f"block_size must be in [2, {self.cfg.block_size}], got {bs}")
        positions = (
            [int(c.logical_len) for c in ctxs]
            if anchor_positions is None
            else [int(p) for p in anchor_positions]
        )
        if len(positions) != bsz:
            raise ValueError(f"anchor_positions length ({len(positions)}) != batch size ({bsz})")

        cap = int(ctxs[0].capacity)
        if any(int(c.capacity) != cap for c in ctxs):
            raise ValueError("All batched ContextKv instances must share the same ring capacity")

        object.__setattr__(
            self,
            "_draft_replay_eager_rounds",
            int(getattr(self, "_draft_replay_eager_rounds", 0)) + 1,
        )
        object.__setattr__(self, "_draft_replay_last_route", f"draft_batch_eager_b{bsz}")
        object.__setattr__(self, "_draft_replay_last_decline", "batch_multi_slot_eager")
        self._record_draft_decline("batch_multi_slot_eager")
        if not bool(getattr(self, "_warned_batch_multi_slot_eager", False)):
            object.__setattr__(self, "_warned_batch_multi_slot_eager", True)
            _LOG.warning(
                "Inkling DFlash2 multi-slot batch drafting (bsz=%d) running eager MLX path "
                "(decline=%s).",
                bsz,
                "dflash2_draft_batch_multi_slot_eager",
            )

        block_ids = mx.array(
            [[aid] + [self.mask_token_id] * (bs - 1) for aid in anc_list], dtype=mx.int32
        )
        x = embed_fn(block_ids).astype(self.hidden_norm.dtype)
        anchor_pos_mx = mx.array(positions, dtype=mx.int32)
        ctx_meta = mx.array(
            [[int(c.base_pos), int(c.stored), int(c.write_idx)] for c in ctxs],
            dtype=mx.int32,
        )

        ring_masks: dict[tuple[str, int], mx.array] = {}
        for li, layer in enumerate(self.layers):
            mkey = (layer.layer_type, layer.window)
            rmask = ring_masks.get(mkey)
            if rmask is None:
                rmask = _build_ring_block_mask(
                    layer.layer_type,
                    cap,
                    layer.window,
                    bs,
                    anchor_pos_mx,
                    ctx_meta,
                    x.dtype,
                    bsz=bsz,
                    use_metal=use_metal,
                )
                ring_masks[mkey] = rmask
            for c in ctxs:
                if c._keys[li] is None or c._values[li] is None:
                    c._ensure_layer_buffers(li, x.dtype)
            ctx_k_b = mx.concatenate([c._keys[li].astype(x.dtype) for c in ctxs], axis=0)
            ctx_v_b = mx.concatenate([c._values[li].astype(x.dtype) for c in ctxs], axis=0)
            x = layer.forward_block_ring(
                x, ctx_k_b, ctx_v_b, anchor_pos_mx, rmask, use_metal=use_metal
            )

        blk_hidden = mx.fast.rms_norm(x, self.norm, self.cfg.rms_norm_eps)
        draft_hidden = blk_hidden[:, 1:, :]
        logits = self.draft_logits(draft_hidden, target_unembed)
        if self.selector is not None:
            return self.selector.score_lattice_batch(
                draft_hidden,
                logits,
                anc_list,
                edge_weight=edge_weight,
                use_metal=use_metal,
            )
        cands, unary = topk_logits_sharded(
            logits, k=min(16, int(logits.shape[-1])), use_metal=use_metal
        )
        m, k = int(cands.shape[1]), int(cands.shape[2])
        scores0 = unary[:, 0, :]
        scores_edges = (
            mx.broadcast_to(unary[:, 1:, None, :], (bsz, m - 1, k, k))
            if m > 1
            else mx.zeros((bsz, 0, k, k), dtype=mx.float32)
        )
        return {
            "candidates": cands,
            "unary": unary,
            "scores0": scores0,
            "scores_edges": scores_edges,
        }


__all__ = [
    "CandidateSelector",
    "ContextKv",
    "DRAFT_HEAD_BITS_ENV",
    "DRAFT_REPLAY_ENV",
    "DRAFT_REPLAY_NAME",
    "DFlash2Drafter",
    "DFlash2Layer",
    "DraftLinear",
    "GroupedDynamicCausalConv",
    "JOINED_PROJ_ENV",
    "dflash2_draft_head_bits",
    "draft_replay_enabled",
    "draft_site",
    "joined_proj_enabled",
]
