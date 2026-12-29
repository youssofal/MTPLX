"""No-pickle tensor/tree codec for persistent SessionBank snapshots."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from mtplx.cache_state import CacheSnapshot

# v3 added interior recurrent boundaries; v4 adds optional reply_fold_snapshots
# and preserves mixed int/str keys inside boundary_aux_state; v5 adds axis-1
# sequence blocking and partial-prefix decode for 6-leaf sym-INT8 QSA KV layers.
# Legacy v3/v4 specs without codec_version or qsa_layout decode cleanly.
CODEC_SCHEMA_VERSION = 5
LEGACY_CODEC_SCHEMA_VERSION = 3


_MLX_TO_NUMPY_DTYPE: dict[str, Any] = {
    "bool": np.bool_,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
}

_NUMPY_TO_MLX_DTYPE: dict[str, Any] = {
    "bool": mx.bool_,
    "uint8": mx.uint8,
    "uint16": mx.uint16,
    "uint32": mx.uint32,
    "uint64": mx.uint64,
    "int8": mx.int8,
    "int16": mx.int16,
    "int32": mx.int32,
    "int64": mx.int64,
    "float16": mx.float16,
    "float32": mx.float32,
    "float64": mx.float64,
}


@dataclass(frozen=True)
class EncodedPayload:
    spec: dict[str, Any]
    tensors: dict[str, bytes]
    nbytes: int
    # Incremental encode (MTPLX_SSD_INCREMENTAL_ENCODE): tensor names whose
    # bytes were not captured because the tier already holds an identical
    # blob ({"sha256", "nbytes"}), and the content key of every
    # fingerprinted name, for the tier's per-session block memo.
    reused: dict[str, dict[str, Any]] = field(default_factory=dict)
    reused_nbytes: int = 0
    fingerprints: dict[str, tuple] = field(default_factory=dict)


@dataclass(frozen=True)
class StagedPayload:
    """Immutable CPU-staged snapshot tree ready for background block-slicing.

    Contains ZERO MLX array references: every tensor was evaluated and copied
    into an independent Python ``bytes`` buffer on the owner thread in bounded
    units, so the background writer thread can slice axis-2 blocks, hash,
    optionally compress, and write to disk without ever touching MLX or
    aliasing live GPU buffers.
    """

    tree: dict[str, Any]
    buffers: list[bytes | None]
    nbytes: int
    block_size: int
    has_recurrent: bool


@dataclass(frozen=True)
class DecodedPayload:
    cache_snapshot: CacheSnapshot
    logits: Any
    hidden: Any | None
    mtp_history_snapshot: CacheSnapshot | None
    # v3: (token_count, recurrent-only CacheSnapshot, hidden_last|None)
    gdn_boundaries: tuple = ()
    has_recurrent: bool = False
    # When a cold prefix restore decodes only the attention-KV blocks that
    # precede a safe boundary, these fields describe the materialized prefix
    # lengths.  The SessionBank keeps the entry's original token identity;
    # these are strictly the lengths represented by the decoded snapshots.
    cache_snapshot_prefix_len: int | None = None
    mtp_history_snapshot_prefix_len: int | None = None
    pinned_boundary_positions: tuple[int, ...] = ()
    rotatable_pinned_positions: tuple[int, ...] = ()
    pinned_preamble: bool = False
    boundary_aux_state: dict[int, dict[Any, Any]] = field(default_factory=dict)
    reply_fold_snapshots: dict[int, Any] = field(default_factory=dict)
    codec_version: int = LEGACY_CODEC_SCHEMA_VERSION


class HostTensor:
    """One tensor of a saved chat in host memory of its own. The model's thread copied it, the writer's thread
    reads it and never touches MLX."""

    __slots__ = ("dtype", "bits")

    def __init__(self, dtype: str, bits: np.ndarray) -> None:
        self.dtype, self.bits = dtype, bits

    shape = property(lambda self: self.bits.shape)
    ndim = property(lambda self: self.bits.ndim)
    nbytes = property(lambda self: self.bits.nbytes)

    def __getitem__(self, rows: Any) -> HostTensor:
        return HostTensor(self.dtype, self.bits[rows])


_TENSORS = (mx.array, HostTensor)


class ColdEncodeInterrupted(RuntimeError):
    """Raised between tensor evals when the encode's should_abort fires.

    The SSD cold-tier encode runs on the single model-owner thread and a
    16k-context entry is ~2.5 GB of eval+copy — long enough that an arriving
    foreground request would queue behind it (surfacing as unattributed
    prompt-state wall, 0.66-3.6 s in the 2026-08-06/07 receipts). Aborting at
    a tensor boundary bounds that collision to one tensor's eval; the caller
    re-dispatches the job for the next quiet window.
    """


# One unit of owner-thread work between two abort checks: one eval plus one
# host copy of at most this many bytes. The encode runs on the single
# model-owner thread, so a request that arrives mid-encode waits for the unit
# in flight and no longer for the tensor in flight (issue #505: the check sat
# before an eval and a copy whose size nothing bounded). 32 MiB is a few
# milliseconds of copy on any Apple Silicon Mac.
DEFAULT_ENCODE_UNIT_BYTES = 32 * 1024 * 1024

# Incremental encode: tensors below this size are always captured whole (a
# fingerprint pass costs about as much as their copy). KV blocks are keyed
# per 256-token block regardless of size.
INCREMENTAL_WHOLE_TENSOR_MIN_BYTES = 1024 * 1024

# A tensor with its tokens on axis 1 (the search index of the 35B's attention, every row of Nano) goes to the disk in
# files of this many blocks. Its rows are a tenth as wide as keys and values: one block to a file would double the files
# of a long chat.
AXIS_1_FILE_BLOCKS = 8

_UINT_VIEW_BY_ITEMSIZE: dict[int, Any] = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32}


def tokens_per_file(shape: list[int], block_size: int, axis: int | None = None) -> tuple[int, int] | None:
    """On which axis a tensor has its tokens, and how many of them go into one file, so that a chat that went on writes
    its new rows and finds the others there. None: the whole tensor is one file. ``axis``: the caller knows it.

    Rows of several heads have their tokens on axis 2, all others on axis 1. The last axis of a recurrent state or of
    the word scores is channels or words: cut there, 20 MB of a chat became 13,000 files."""

    if axis is not None:
        return (axis, block_size) if axis < len(shape) and shape[axis] >= block_size * 2 else None
    if len(shape) == 3 and shape[1] > block_size * AXIS_1_FILE_BLOCKS:
        return 1, block_size * AXIS_1_FILE_BLOCKS
    if len(shape) >= 4 and shape[2] >= block_size * 2:
        return 2, block_size
    return None


def _mix32(bits: Any) -> Any:
    """Per-element uint32 mixer (lowbias32 variant; uint32 ops wrap in MLX)."""
    h = bits ^ (bits >> mx.array(16, dtype=mx.uint32))
    h = h * mx.array(0x7FEB352D, dtype=mx.uint32)
    h = h ^ (h >> mx.array(15, dtype=mx.uint32))
    h = h * mx.array(0x846CA68B, dtype=mx.uint32)
    return h ^ (h >> mx.array(16, dtype=mx.uint32))


def _is_qsa_sym_int8_state_tuple(value: Any) -> bool:
    """True when ``value`` is a 6-leaf sym-INT8 ``QSACache.state`` tuple."""
    if not isinstance(value, tuple) or len(value) != 6:
        return False
    if not all(isinstance(leaf, _TENSORS) for leaf in value[:4]):
        return False
    k_i8, k_sc, v_i8, v_sc = value[:4]
    return (
        (k_i8.ndim, k_sc.ndim, v_i8.ndim, v_sc.ndim) == (3, 2, 3, 2)
        and [str(leaf.dtype).removeprefix("mlx.core.") for leaf in value[:4]]
        == ["int8", "float32", "int8", "float32"]
        and tuple(int(d) for d in k_i8.shape[:2]) == tuple(int(d) for d in k_sc.shape)
        and tuple(int(d) for d in v_i8.shape[:2]) == tuple(int(d) for d in v_sc.shape)
        and int(k_i8.shape[1]) == int(v_i8.shape[1])
    )


def content_fingerprints(
    value: Any,
    *,
    rows: int | None = None,
    axis: int = 2,
) -> list[int] | None:
    """64-bit content fingerprints of a tensor, computed on the GPU.

    With ``rows`` set, one fingerprint per consecutive ``rows``-slice along
    ``axis`` (default axis 2; axis 1 for sym-INT8 QSA KV leaves); without it,
    one fingerprint for the whole tensor.
    """
    view_dtype = _UINT_VIEW_BY_ITEMSIZE.get(int(value.dtype.size))
    if view_dtype is None:
        return None
    shape = [int(dim) for dim in value.shape]
    if rows is None:
        blocks = 1
        flat = value.reshape(1, -1)
    else:
        ax = int(axis)
        if ax < 0 or ax >= len(shape) or rows <= 0 or shape[ax] % rows:
            return None
        blocks = shape[ax] // rows
        if blocks == 0:
            return []
        outer = int(math.prod(shape[:ax])) if ax > 0 else 1
        inner = rows * (int(math.prod(shape[ax + 1 :])) if ax + 1 < len(shape) else 1)
        flat = value.reshape(outer, blocks, inner).transpose(1, 0, 2).reshape(blocks, -1)
    bits = flat.view(view_dtype).astype(mx.uint32)
    width = int(bits.shape[1])
    index = mx.arange(width, dtype=mx.uint32)
    weight_a = (index * mx.array(0x9E3779B1, dtype=mx.uint32)
                + mx.array(0x7F4A7C15, dtype=mx.uint32)) | mx.array(1, dtype=mx.uint32)
    weight_b = (index * mx.array(0x85EBCA6B, dtype=mx.uint32)
                + mx.array(0xC2B2AE35, dtype=mx.uint32)) | mx.array(1, dtype=mx.uint32)
    sum_a = mx.sum(bits * weight_a, axis=1)
    sum_b = mx.sum(_mix32(bits) * weight_b, axis=1)
    mx.eval(sum_a, sum_b)
    return [
        ((int(a) & 0xFFFFFFFF) << 32) | (int(b) & 0xFFFFFFFF)
        for a, b in zip(sum_a.tolist(), sum_b.tolist())
    ]


class TreeCodec:
    """Flatten JSON-safe trees plus MLX arrays into raw tensor blobs."""

    def __init__(
        self,
        *,
        block_size: int = 256,
        should_abort: Callable[[], bool] | None = None,
        unit_bytes: int | None = None,
        on_unit: Callable[[str, float, int], None] | None = None,
        reuse: dict[tuple, dict[str, Any]] | None = None,
    ) -> None:
        self._next_tensor_id = 0
        # Incremental encode (opt-in): None keeps the legacy full capture.
        # A dict (possibly empty) maps a content key (dtype, shape, block
        # start, fingerprint) to a blob the tier already holds; matching
        # blocks are referenced instead of evaluated, copied and hashed,
        # and every fingerprinted name is recorded for the next memo.
        self.reuse = reuse
        self.reused: dict[str, dict[str, Any]] = {}
        self.fingerprints: dict[str, tuple] = {}
        self.tensors: dict[str, bytes] = {}
        self.block_size = max(1, int(block_size))
        self.should_abort = should_abort
        self.unit_bytes = max(
            1, int(DEFAULT_ENCODE_UNIT_BYTES if unit_bytes is None else unit_bytes)
        )
        # on_unit(kind, seconds, nbytes) after every unit, so the tier can
        # report the longest one. A stall is then named by its own counters
        # instead of being inferred from a watchdog line.
        self.on_unit = on_unit
        self._seq_axis_override: int | None = None

    def _materialize(self, kind: str, array: Any) -> bytes:
        """One bounded unit: evaluate ``array``, copy it to host bytes, report
        the wall time, then look for a waiting request.

        The check AFTER the unit is what bounds the wait: the caller's check
        before the next unit only runs once the caller gets there, and the
        last unit of a tensor is followed by hashing, a blob write or the
        next tensor's graph build.
        """
        started = time.perf_counter()
        if isinstance(array, HostTensor):
            raw = array.bits.tobytes()
        else:
            mx.eval(array)
            raw = bytes(memoryview(array))
        observer = self.on_unit
        if observer is not None:
            try:
                observer(kind, time.perf_counter() - started, len(raw))
            except Exception:
                pass
        self._check_abort()
        return raw

    def _fingerprints(
        self,
        value: Any,
        *,
        rows: int | None,
        axis: int = 2,
    ) -> list[int] | None:
        """One bounded unit like _materialize: a single GPU reduction over
        ``value``, reported to on_unit, followed by the abort check."""
        started = time.perf_counter()
        fps = content_fingerprints(value, rows=rows, axis=axis)
        observer = self.on_unit
        if observer is not None:
            try:
                observer(
                    "fingerprint",
                    time.perf_counter() - started,
                    int(getattr(value, "nbytes", 0) or 0),
                )
            except Exception:
                pass
        self._check_abort()
        return fps

    def _check_abort(self) -> None:
        check = self.should_abort
        if check is None:
            return
        try:
            interrupted = bool(check())
        except Exception:
            return
        if interrupted:
            raise ColdEncodeInterrupted()

    def encode(self, value: Any) -> Any:
        if value is None:
            return {"kind": "none"}
        if isinstance(value, bool):
            return {"kind": "bool", "value": bool(value)}
        if isinstance(value, int):
            return {"kind": "int", "value": int(value)}
        if isinstance(value, float):
            return {"kind": "float", "value": float(value)}
        if isinstance(value, str):
            return {"kind": "str", "value": value}
        if isinstance(value, np.generic):
            return self.encode(value.item())
        if isinstance(value, Path):
            return {"kind": "str", "value": str(value)}
        if isinstance(value, _TENSORS):
            return self._encode_tensor(value)
        if isinstance(value, tuple):
            if _is_qsa_sym_int8_state_tuple(value):
                prev_axis = self._seq_axis_override
                items = []
                try:
                    for idx, item in enumerate(value):
                        self._seq_axis_override = 1 if idx < 5 else None
                        items.append(self.encode(item))
                finally:
                    self._seq_axis_override = prev_axis
                return {
                    "kind": "tuple",
                    "qsa_layout": "qsa_sym_int8_v1",
                    "items": items,
                }
            return {"kind": "tuple", "items": [self.encode(item) for item in value]}
        if isinstance(value, list):
            return {"kind": "list", "items": [self.encode(item) for item in value]}
        if isinstance(value, dict):
            items = []
            for key, item in value.items():
                if not isinstance(key, (str, int, float, bool)):
                    raise TypeError(f"unsupported dict key in SessionBank snapshot: {type(key)!r}")
                items.append([self.encode(key), self.encode(item)])
            return {"kind": "dict", "items": items}
        if callable(copied := getattr(type(value), "state_for_writing", None)):
            # One layer of a chat that lives in its group's pages: copied for this write alone, so that the chat
            # is never in memory twice.
            return self.encode(copied(value))
        raise TypeError(f"unsupported SessionBank snapshot leaf: {type(value)!r}")

    def _encode_tensor(self, value: Any) -> dict[str, Any]:
        self._check_abort()
        # dtype and shape are graph metadata: reading them evaluates nothing.
        # The whole-tensor mx.eval that used to sit here was the unbounded
        # unit of issue #505; every eval now happens inside _materialize on a
        # slice of bounded size.
        dtype = _dtype_name(value.dtype)
        shape = [int(dim) for dim in value.shape]
        seq_axis = self._seq_axis_override
        if (cut := tokens_per_file(shape, self.block_size, seq_axis)) is not None:
            return self._encode_tensor_blocks(value, dtype=dtype, shape=shape, axis=cut[0], rows=cut[1])
        name = f"tensor_{self._next_tensor_id:08d}"
        self._next_tensor_id += 1
        if (
            self.reuse is not None
            and int(getattr(value, "nbytes", 0) or 0)
            >= INCREMENTAL_WHOLE_TENSOR_MIN_BYTES
        ):
            fps = self._fingerprints(value, rows=None)
            if fps:
                key = (dtype, tuple(shape), -1, fps[0])
                self.fingerprints[name] = key
                hit = self.reuse.get(key)
                if hit is not None:
                    self.reused[name] = dict(hit)
                    out_spec: dict[str, Any] = {
                        "kind": "tensor",
                        "name": name,
                        "dtype": dtype,
                        "shape": list(shape),
                        "nbytes": int(hit["nbytes"]),
                    }
                    if seq_axis is not None:
                        out_spec["seq_axis"] = int(seq_axis)
                    return out_spec
        raw = self._tensor_bytes(value, shape)
        self.tensors[name] = raw
        out_spec = {
            "kind": "tensor",
            "name": name,
            "dtype": dtype,
            "shape": [int(dim) for dim in value.shape],
            "nbytes": len(raw),
        }
        if seq_axis is not None:
            out_spec["seq_axis"] = int(seq_axis)
        return out_spec

    def _tensor_bytes(self, value: Any, shape: list[int]) -> bytes:
        """Row-major bytes of a tensor stored as ONE blob, captured in units
        of at most ``unit_bytes``.

        The on-disk format is unchanged (a single ``tensor`` blob, the same
        bytes and therefore the same content hash as before): only the work
        is sliced. The slices run along the first axis longer than one,
        because with every earlier axis of length one the slices' bytes
        concatenate to exactly the whole tensor's row-major bytes.
        """
        nbytes = int(getattr(value, "nbytes", 0) or 0)
        axis = next((i for i, dim in enumerate(shape) if dim > 1), None)
        if axis is None or nbytes <= self.unit_bytes:
            return self._materialize("tensor", value)
        row_bytes = max(1, nbytes // shape[axis])
        rows = max(1, self.unit_bytes // row_bytes)
        out = bytearray()
        for start in range(0, shape[axis], rows):
            end = min(shape[axis], start + rows)
            slices = [slice(None)] * len(shape)
            slices[axis] = slice(start, end)
            sub = value[tuple(slices)]
            sub_len = end - start
            if sub_len == 1 and row_bytes > self.unit_bytes and any(
                dim > 1 for dim in shape[axis + 1 :]
            ):
                sub_shape = [*shape[:axis], 1, *shape[axis + 1 :]]
                out += self._tensor_bytes(sub, sub_shape)
            else:
                out += self._materialize("tensor_slice", sub)
        return bytes(out)

    def _encode_tensor_blocks(
        self,
        value: Any,
        *,
        dtype: str,
        shape: list[int],
        axis: int,
        rows: int,
    ) -> dict[str, Any]:
        axis = int(axis)
        blocks: list[dict[str, Any]] = []
        total = 0
        block_fps: list[int] | None = None
        if self.reuse is not None:
            full = (shape[axis] // rows) * rows
            if full:
                slices = [slice(None)] * len(shape)
                slices[axis] = slice(0, full)
                block_fps = self._fingerprints(
                    value[tuple(slices)], rows=rows, axis=axis
                )
        for start in range(0, shape[axis], rows):
            # No check here: _encode_tensor checked before the first block and
            # _materialize checks after every block.
            end = min(shape[axis], start + rows)
            slices = [slice(None)] * len(shape)
            slices[axis] = slice(start, end)
            chunk = value[tuple(slices)]
            name = f"tensor_{self._next_tensor_id:08d}"
            self._next_tensor_id += 1
            block_index = start // rows
            if block_fps is not None and block_index < len(block_fps):
                chunk_shape = [int(dim) for dim in chunk.shape]
                key = (dtype, tuple(chunk_shape), int(start), block_fps[block_index])
                self.fingerprints[name] = key
                hit = self.reuse.get(key) if self.reuse is not None else None
                if hit is not None:
                    nbytes = int(hit["nbytes"])
                    self.reused[name] = dict(hit)
                    total += nbytes
                    blocks.append(
                        {
                            "name": name,
                            "start": int(start),
                            "end": int(end),
                            "shape": chunk_shape,
                            "nbytes": nbytes,
                        }
                    )
                    continue
            raw = self._materialize("block", chunk)
            self.tensors[name] = raw
            total += len(raw)
            blocks.append(
                {
                    "name": name,
                    "start": int(start),
                    "end": int(end),
                    "shape": [int(dim) for dim in chunk.shape],
                    "nbytes": len(raw),
                }
            )
        return {
            "kind": "tensor_blocks",
            "dtype": dtype,
            "shape": shape,
            "axis": axis,
            "block_size": rows,
            "blocks": blocks,
            "nbytes": total,
        }


def decode_tree(
    spec: Any,
    read_tensor: Callable[[str], bytes],
    *,
    stream: Any = None,
) -> Any:
    kind = spec.get("kind") if isinstance(spec, dict) else None
    if kind == "none":
        return None
    if kind == "bool":
        return bool(spec["value"])
    if kind == "int":
        return int(spec["value"])
    if kind == "float":
        return float(spec["value"])
    if kind == "str":
        return str(spec["value"])
    if kind == "tuple":
        return tuple(
            decode_tree(item, read_tensor, stream=stream)
            for item in spec.get("items", [])
        )
    if kind == "list":
        return [
            decode_tree(item, read_tensor, stream=stream)
            for item in spec.get("items", [])
        ]
    if kind == "dict":
        return {
            decode_tree(key, read_tensor, stream=stream): decode_tree(
                value, read_tensor, stream=stream
            )
            for key, value in spec.get("items", [])
        }
    if kind == "tensor":
        return _decode_tensor(spec, read_tensor, stream=stream)
    if kind == "tensor_blocks":
        return _decode_tensor_blocks(spec, read_tensor, stream=stream)
    raise ValueError(f"unsupported SessionBank payload spec kind: {kind!r}")


class _StagingTreeCodec(TreeCodec):
    """Owner-thread staging codec: copies MLX leaves to flat CPU ``bytes``
    without building per-block MLX slice graphs.

    Block-slicing along axis 2 runs later on the background writer thread via
    :func:`encode_staged_payload`, producing byte-identical specs and blobs.
    """

    def __init__(
        self,
        *,
        block_size: int = 256,
        should_abort: Callable[[], bool] | None = None,
        unit_bytes: int | None = None,
        on_unit: Callable[[str, float, int], None] | None = None,
    ) -> None:
        super().__init__(
            block_size=block_size,
            should_abort=should_abort,
            unit_bytes=unit_bytes,
            on_unit=on_unit,
            reuse=None,
        )
        self.buffers: list[bytes | None] = []
        self.total_nbytes = 0

    def _encode_tensor(self, value: Any) -> dict[str, Any]:
        self._check_abort()
        dtype = _dtype_name(value.dtype)
        shape = [int(dim) for dim in value.shape]
        itemsize = int(value.dtype.size)
        raw = self._tensor_bytes(value, shape)
        buf_idx = len(self.buffers)
        self.buffers.append(raw)
        self.total_nbytes += len(raw)
        spec: dict[str, Any] = {
            "kind": "staged_tensor",
            "buf_idx": buf_idx,
            "dtype": dtype,
            "shape": shape,
            "itemsize": itemsize,
            "nbytes": len(raw),
        }
        if self._seq_axis_override is not None:
            spec["seq_axis"] = int(self._seq_axis_override)
        return spec


def _normalize_reply_fold_map(
    reply_fold_snapshots: dict[int, Any] | list[Any] | tuple[Any, ...] | None,
) -> dict[int, dict[str, Any]]:
    if not reply_fold_snapshots:
        return {}
    out: dict[int, dict[str, Any]] = {}
    if isinstance(reply_fold_snapshots, dict):
        items = list(reply_fold_snapshots.items())
    else:
        items = [
            (
                int(getattr(snap, "token_count", snap.get("token_count", 0) if isinstance(snap, dict) else 0)),
                snap,
            )
            for snap in reply_fold_snapshots
            if snap is not None
        ]
    for raw_pos, snap in items:
        if snap is None:
            continue
        pos = int(raw_pos)
        if pos <= 0:
            continue
        encoded_val = snap.to_dict() if hasattr(snap, "to_dict") else snap
        if isinstance(encoded_val, dict) and encoded_val:
            out[pos] = encoded_val
    return out


def build_payload_spec(
    codec: TreeCodec,
    *,
    cache_snapshot: CacheSnapshot,
    logits: Any,
    hidden: Any | None,
    mtp_history_snapshot: CacheSnapshot | None,
    gdn_boundaries: tuple | list | None = None,
    has_recurrent: bool | None = None,
    pinned_boundary_positions: tuple[int, ...] | list[int] | set[int] | None = None,
    rotatable_pinned_positions: tuple[int, ...] | list[int] | set[int] | None = None,
    pinned_preamble: bool = False,
    boundary_aux_state: dict[int, dict[Any, Any]] | None = None,
    reply_fold_snapshots: dict[int, Any] | list[Any] | tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """The payload spec structure, shared by the staged and streaming
    encoders (cold_tier.put_entry vs cold_tier.spill_entry) so the two can
    never drift into incompatible on-disk formats."""
    spec: dict[str, Any] = {
        "codec_version": CODEC_SCHEMA_VERSION,
        "cache_snapshot": {
            "states": codec.encode(cache_snapshot.states),
            "meta_states": codec.encode(cache_snapshot.meta_states),
        },
        "logits": codec.encode(logits),
        "hidden": codec.encode(hidden),
        "mtp_history_snapshot": (
            None
            if mtp_history_snapshot is None
            else {
                "states": codec.encode(mtp_history_snapshot.states),
                "meta_states": codec.encode(mtp_history_snapshot.meta_states),
            }
        ),
        # v3: interior recurrent boundaries make persisted entries usable for
        # sub-prefix (partial) restores on hybrid models after a restart.
        "gdn_boundaries": [
            {
                "tokens": int(record[0]),
                "states": codec.encode(record[1].states),
                "meta_states": codec.encode(record[1].meta_states),
                "hidden_last": codec.encode(
                    record[2] if len(record) > 2 else None
                ),
            }
            for record in (gdn_boundaries or [])
        ],
        "has_recurrent": bool(
            has_recurrent
            if has_recurrent is not None
            else bool(gdn_boundaries)
        ),
    }
    if pinned_boundary_positions:
        spec["pinned_boundary_positions"] = sorted(
            {int(pos) for pos in pinned_boundary_positions if int(pos) > 0}
        )
    if rotatable_pinned_positions:
        spec["rotatable_pinned_positions"] = sorted(
            {int(pos) for pos in rotatable_pinned_positions if int(pos) > 0}
        )
    if pinned_preamble:
        spec["pinned_preamble"] = True
    if boundary_aux_state:
        encoded_aux: dict[str, Any] = {}
        for pos in sorted(int(k) for k in boundary_aux_state):
            aux_val = boundary_aux_state.get(pos)
            if aux_val:
                encoded_aux[str(pos)] = codec.encode(aux_val)
        if encoded_aux:
            spec["boundary_aux_state"] = encoded_aux
    norm_reply_fold = _normalize_reply_fold_map(reply_fold_snapshots)
    if norm_reply_fold:
        spec["reply_fold_snapshots"] = {
            str(pos): codec.encode(norm_reply_fold[pos])
            for pos in sorted(norm_reply_fold)
        }
    return spec


def stage_payload(
    *,
    cache_snapshot: CacheSnapshot,
    logits: Any,
    hidden: Any | None,
    mtp_history_snapshot: CacheSnapshot | None,
    gdn_boundaries: tuple | list | None = None,
    has_recurrent: bool | None = None,
    block_size: int = 256,
    should_abort: Callable[[], bool] | None = None,
    unit_bytes: int | None = None,
    on_unit: Callable[[str, float, int], None] | None = None,
    pinned_boundary_positions: tuple[int, ...] | list[int] | set[int] | None = None,
    rotatable_pinned_positions: tuple[int, ...] | list[int] | set[int] | None = None,
    pinned_preamble: bool = False,
    boundary_aux_state: dict[int, dict[Any, Any]] | None = None,
    reply_fold_snapshots: dict[int, Any] | list[Any] | tuple[Any, ...] | None = None,
) -> StagedPayload:
    """Copy a snapshot's MLX tensors into immutable CPU bytes on the owner thread.

    No MLX arrays remain in the returned :class:`StagedPayload`, making it safe
    to hand across threads to the cold-tier background worker for block-slicing,
    optional compression, hashing, and disk I/O.
    """
    codec = _StagingTreeCodec(
        block_size=block_size,
        should_abort=should_abort,
        unit_bytes=unit_bytes,
        on_unit=on_unit,
    )
    tree = build_payload_spec(
        codec,
        cache_snapshot=cache_snapshot,
        logits=logits,
        hidden=hidden,
        mtp_history_snapshot=mtp_history_snapshot,
        gdn_boundaries=gdn_boundaries,
        has_recurrent=has_recurrent,
        pinned_boundary_positions=pinned_boundary_positions,
        rotatable_pinned_positions=rotatable_pinned_positions,
        pinned_preamble=pinned_preamble,
        boundary_aux_state=boundary_aux_state,
        reply_fold_snapshots=reply_fold_snapshots,
    )
    return StagedPayload(
        tree=tree,
        buffers=codec.buffers,
        nbytes=int(codec.total_nbytes),
        block_size=codec.block_size,
        has_recurrent=bool(tree["has_recurrent"]),
    )


def _map_staged_tensors(node: Any, cut: Callable[[dict[str, Any]], dict[str, Any]]) -> Any:
    """``node`` with ``cut(tensor)`` in the place of every staged tensor. A module's function and not a nested one: one
    that calls itself through its own closure keeps all it captured, here every byte of the chat, until Python's
    collector makes one of its rare full passes."""

    if not isinstance(node, dict):
        return node
    kind = node.get("kind")
    if kind == "staged_tensor":
        return cut(node)
    if kind in {"tuple", "list"}:
        out = {"kind": kind, "items": [_map_staged_tensors(item, cut) for item in node.get("items", ())]}
        if "qsa_layout" in node:
            out["qsa_layout"] = str(node["qsa_layout"])
        return out
    if kind == "dict":
        return {
            "kind": "dict",
            "items": [[_map_staged_tensors(k, cut), _map_staged_tensors(v, cut)] for k, v in node.get("items", ())],
        }
    return dict(node)


def encode_staged_payload(
    staged: StagedPayload,
    *,
    on_yield: Callable[[], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    consume: bool = False,
) -> EncodedPayload:
    """Convert a pure-CPU :class:`StagedPayload` into an :class:`EncodedPayload`.

    100% MLX-free so it is safe to run on a background worker thread. Produces
    tensor names, payload specs, and axis-2 block bytes byte-for-byte identical
    to :func:`encode_payload`. Calls ``on_yield`` (e.g. foreground pause) and
    checks ``should_abort`` between every tensor and every block slice.
    When ``consume=True``, each staged raw buffer is cleared once sliced so
    peak RAM does not double for large blocked KV snapshots.
    """
    block_size = max(1, int(staged.block_size))
    buffers = staged.buffers
    tensors: dict[str, bytes] = {}
    next_id = 0

    def _yield_and_check() -> None:
        if on_yield is not None:
            on_yield()
        if should_abort is not None and should_abort():
            raise ColdEncodeInterrupted()

    def _slice_staged_tensor(node: dict[str, Any]) -> dict[str, Any]:
        nonlocal next_id
        _yield_and_check()
        buf_idx = int(node["buf_idx"])
        raw = buffers[buf_idx]
        if raw is None:
            raise ValueError(f"staged tensor buffer {buf_idx} was already consumed")
        dtype = str(node["dtype"])
        shape = [int(dim) for dim in node["shape"]]
        itemsize = int(node["itemsize"])
        seq_axis_override = node.get("seq_axis")
        if (cut := tokens_per_file(shape, block_size, None if seq_axis_override is None else int(seq_axis_override))) is not None:
            axis, rows = cut
            seq_len = shape[axis]
            outer = int(math.prod(shape[:axis]))
            inner = int(itemsize * math.prod(shape[axis + 1 :]))
            view_3d = (
                np.frombuffer(raw, dtype=np.uint8).reshape(outer, seq_len, inner)
                if outer > 1 and inner > 0
                else None
            )
            blocks: list[dict[str, Any]] = []
            total = 0
            try:
                for start in range(0, seq_len, rows):
                    if start > 0:
                        _yield_and_check()
                    end = min(seq_len, start + rows)
                    chunk_shape = [*shape[:axis], end - start, *shape[axis + 1 :]]
                    if outer == 0 or inner == 0:
                        chunk_raw = b""
                    elif outer == 1:
                        chunk_raw = raw[start * inner : end * inner]
                    else:
                        assert view_3d is not None
                        chunk_raw = view_3d[:, start:end, :].tobytes()
                    name = f"tensor_{next_id:08d}"
                    next_id += 1
                    tensors[name] = chunk_raw
                    chunk_len = len(chunk_raw)
                    total += chunk_len
                    blocks.append(
                        {
                            "name": name,
                            "start": int(start),
                            "end": int(end),
                            "shape": chunk_shape,
                            "nbytes": chunk_len,
                        }
                    )
            finally:
                view_3d = None
                if consume:
                    buffers[buf_idx] = None
            return {
                "kind": "tensor_blocks",
                "dtype": dtype,
                "shape": shape,
                "axis": axis,
                "block_size": rows,
                "blocks": blocks,
                "nbytes": total,
            }
        name = f"tensor_{next_id:08d}"
        next_id += 1
        tensors[name] = raw
        if consume:
            buffers[buf_idx] = None
        out_spec = {
            "kind": "tensor",
            "name": name,
            "dtype": dtype,
            "shape": shape,
            "nbytes": len(raw),
        }
        if seq_axis_override is not None:
            out_spec["seq_axis"] = int(seq_axis_override)
        return out_spec

    def _walk_node(node: Any) -> Any:
        return _map_staged_tensors(node, _slice_staged_tensor)

    tree = staged.tree
    cache_node = tree["cache_snapshot"]
    spec: dict[str, Any] = {
        "codec_version": int(tree.get("codec_version", CODEC_SCHEMA_VERSION)),
        "cache_snapshot": {
            "states": _walk_node(cache_node["states"]),
            "meta_states": _walk_node(cache_node["meta_states"]),
        },
        "logits": _walk_node(tree["logits"]),
        "hidden": _walk_node(tree["hidden"]),
        "mtp_history_snapshot": (
            None
            if tree.get("mtp_history_snapshot") is None
            else {
                "states": _walk_node(tree["mtp_history_snapshot"]["states"]),
                "meta_states": _walk_node(tree["mtp_history_snapshot"]["meta_states"]),
            }
        ),
        "gdn_boundaries": [
            {
                "tokens": int(rec["tokens"]),
                "states": _walk_node(rec["states"]),
                "meta_states": _walk_node(rec["meta_states"]),
                "hidden_last": _walk_node(rec["hidden_last"]),
            }
            for rec in (tree.get("gdn_boundaries") or ())
        ],
        "has_recurrent": bool(tree.get("has_recurrent", False)),
    }
    if "pinned_boundary_positions" in tree:
        spec["pinned_boundary_positions"] = [
            int(pos) for pos in tree["pinned_boundary_positions"]
        ]
    if "rotatable_pinned_positions" in tree:
        spec["rotatable_pinned_positions"] = [
            int(pos) for pos in tree["rotatable_pinned_positions"]
        ]
    if tree.get("pinned_preamble"):
        spec["pinned_preamble"] = True
    raw_aux = tree.get("boundary_aux_state")
    if isinstance(raw_aux, dict) and raw_aux:
        spec["boundary_aux_state"] = {
            str(pos_key): _walk_node(raw_aux[pos_key])
            for pos_key in sorted(raw_aux, key=lambda k: int(k))
        }
    raw_fold = tree.get("reply_fold_snapshots")
    if isinstance(raw_fold, dict) and raw_fold:
        spec["reply_fold_snapshots"] = {
            str(pos_key): _walk_node(raw_fold[pos_key])
            for pos_key in sorted(raw_fold, key=lambda k: int(k))
        }
    return EncodedPayload(
        spec=spec,
        tensors=tensors,
        nbytes=sum(len(raw) for raw in tensors.values()),
    )


def encode_payload(
    *,
    cache_snapshot: CacheSnapshot,
    logits: Any,
    hidden: Any | None,
    mtp_history_snapshot: CacheSnapshot | None,
    gdn_boundaries: tuple | list | None = None,
    has_recurrent: bool | None = None,
    block_size: int = 256,
    should_abort: Callable[[], bool] | None = None,
    unit_bytes: int | None = None,
    on_unit: Callable[[str, float, int], None] | None = None,
    reuse: dict[tuple, dict[str, Any]] | None = None,
    pinned_boundary_positions: tuple[int, ...] | list[int] | set[int] | None = None,
    rotatable_pinned_positions: tuple[int, ...] | list[int] | set[int] | None = None,
    pinned_preamble: bool = False,
    boundary_aux_state: dict[int, dict[Any, Any]] | None = None,
    reply_fold_snapshots: dict[int, Any] | list[Any] | tuple[Any, ...] | None = None,
) -> EncodedPayload:
    codec = TreeCodec(
        block_size=block_size,
        should_abort=should_abort,
        unit_bytes=unit_bytes,
        on_unit=on_unit,
        reuse=reuse,
    )
    spec = build_payload_spec(
        codec,
        cache_snapshot=cache_snapshot,
        logits=logits,
        hidden=hidden,
        mtp_history_snapshot=mtp_history_snapshot,
        gdn_boundaries=gdn_boundaries,
        has_recurrent=has_recurrent,
        pinned_boundary_positions=pinned_boundary_positions,
        rotatable_pinned_positions=rotatable_pinned_positions,
        pinned_preamble=pinned_preamble,
        boundary_aux_state=boundary_aux_state,
        reply_fold_snapshots=reply_fold_snapshots,
    )
    return EncodedPayload(
        spec=spec,
        tensors=dict(codec.tensors),
        nbytes=sum(len(raw) for raw in codec.tensors.values()),
        reused=dict(codec.reused),
        reused_nbytes=sum(int(blob["nbytes"]) for blob in codec.reused.values()),
        fingerprints=dict(codec.fingerprints),
    )


def _restore_aux_key(key: Any) -> Any:
    if isinstance(key, int) and not isinstance(key, bool):
        return key
    if isinstance(key, str) and key.lstrip("-").isdigit():
        return int(key)
    return key


def _decode_boundary_aux_map(
    spec: dict[str, Any],
    read_tensor: Callable[[str], bytes],
    *,
    only_positions: set[int] | None = None,
    stream: Any = None,
) -> dict[int, dict[Any, Any]]:
    raw_aux = spec.get("boundary_aux_state")
    if not isinstance(raw_aux, dict) or not raw_aux:
        return {}
    out: dict[int, dict[Any, Any]] = {}
    for raw_pos, aux_spec in raw_aux.items():
        try:
            pos = int(raw_pos)
        except (TypeError, ValueError):
            continue
        if only_positions is not None and pos not in only_positions:
            continue
        val = decode_tree(aux_spec, read_tensor, stream=stream)
        if isinstance(val, dict) and val:
            out[pos] = {_restore_aux_key(k): v for k, v in val.items()}
    return out


def _decode_reply_fold_map(
    spec: dict[str, Any],
    read_tensor: Callable[[str], bytes],
    *,
    only_positions: set[int] | None = None,
    stream: Any = None,
) -> dict[int, Any]:
    raw_fold = spec.get("reply_fold_snapshots")
    if not isinstance(raw_fold, dict) or not raw_fold:
        return {}
    from mtplx.qwen4_reply_fold import ReplyFoldSnapshot

    out: dict[int, Any] = {}
    for raw_pos, fold_spec in raw_fold.items():
        try:
            pos = int(raw_pos)
        except (TypeError, ValueError):
            continue
        if only_positions is not None and pos not in only_positions:
            continue
        val = decode_tree(fold_spec, read_tensor, stream=stream)
        if isinstance(val, dict) and val:
            out[pos] = ReplyFoldSnapshot.from_dict(val)
    return out


def decode_payload(
    spec: dict[str, Any],
    read_tensor: Callable[[str], bytes],
    *,
    include_gdn_boundaries: bool = True,
    stream: Any = None,
) -> DecodedPayload:
    cache_spec = spec["cache_snapshot"]
    cache_snapshot = CacheSnapshot(
        states=tuple(decode_tree(cache_spec["states"], read_tensor, stream=stream)),
        meta_states=tuple(
            decode_tree(cache_spec["meta_states"], read_tensor, stream=stream)
        ),
    )
    mtp_spec = spec.get("mtp_history_snapshot")
    mtp_history_snapshot = None
    if mtp_spec is not None:
        mtp_history_snapshot = CacheSnapshot(
            states=tuple(decode_tree(mtp_spec["states"], read_tensor, stream=stream)),
            meta_states=tuple(
                decode_tree(mtp_spec["meta_states"], read_tensor, stream=stream)
            ),
        )
    gdn_boundaries = (
        decode_gdn_boundaries(spec, read_tensor, stream=stream)
        if include_gdn_boundaries
        else ()
    )
    pinned_positions = tuple(
        sorted({int(p) for p in (spec.get("pinned_boundary_positions") or ()) if int(p) > 0})
    )
    rotatable_positions = tuple(
        sorted({int(p) for p in (spec.get("rotatable_pinned_positions") or ()) if int(p) > 0})
    )
    boundary_aux_state = _decode_boundary_aux_map(spec, read_tensor, stream=stream)
    reply_fold_snapshots = _decode_reply_fold_map(spec, read_tensor, stream=stream)
    decoded = DecodedPayload(
        cache_snapshot=cache_snapshot,
        logits=decode_tree(spec["logits"], read_tensor, stream=stream),
        hidden=decode_tree(spec["hidden"], read_tensor, stream=stream),
        mtp_history_snapshot=mtp_history_snapshot,
        gdn_boundaries=gdn_boundaries,
        has_recurrent=bool(spec.get("has_recurrent", False)),
        pinned_boundary_positions=pinned_positions,
        rotatable_pinned_positions=rotatable_positions,
        pinned_preamble=bool(spec.get("pinned_preamble", False)),
        boundary_aux_state=boundary_aux_state,
        reply_fold_snapshots=reply_fold_snapshots,
        codec_version=int(spec.get("codec_version", LEGACY_CODEC_SCHEMA_VERSION)),
    )
    _eval_decoded_arrays(decoded)
    return decoded


def decode_payload_prefix(
    spec: dict[str, Any],
    read_tensor: Callable[[str], bytes],
    *,
    cache_prefix_len: int,
    mtp_history_prefix_len: int | None = None,
    boundary_prefix_len: int | None = None,
    stream: Any = None,
) -> DecodedPayload:
    """Decode only the SSD payload needed for a sub-prefix restore.

    The cold tier stores attention tensors in fixed token blocks.  A normal
    ``decode_payload`` reconstructs every block in a long snapshot, even when
    a divergent follow-up can restore only a short recurrent-safe boundary.
    This variant reads only the attention blocks through that boundary and,
    when needed, the single matching recurrent boundary.  Non-trimmable top
    level states are deliberately skipped: the boundary snapshot owns those
    states and will overwrite them during restore.
    """

    cache_prefix_len = max(0, int(cache_prefix_len))
    mtp_prefix_len = (
        None
        if mtp_history_prefix_len is None
        else max(0, int(mtp_history_prefix_len))
    )
    has_recurrent = bool(spec.get("has_recurrent", False))
    selected_boundary = _gdn_boundary_spec_at_or_below(
        spec, boundary_prefix_len
    )
    if has_recurrent and selected_boundary is None:
        raise ValueError(
            "Partial prefix decode requires a real recurrent boundary "
            f"(requested boundary_prefix_len={boundary_prefix_len!r}, "
            f"cache_prefix_len={cache_prefix_len})"
        )
    boundary_states = (
        selected_boundary.get("states") if selected_boundary is not None else None
    )
    cache_spec = spec["cache_snapshot"]
    cache_snapshot = CacheSnapshot(
        states=_decode_cache_states_prefix(
            cache_spec["states"],
            boundary_states,
            read_tensor,
            prefix_len=cache_prefix_len,
            stream=stream,
        ),
        # Restoring a partial tensor state must not reinstate the original
        # full-prefix offset. Real attention cache state setters derive the
        # offset from the truncated tensors; recurrent meta is restored from
        # the selected boundary below. Sym-INT8 QSA meta carries only
        # (tag, dtype_name, step) with no offset, so preserve it across
        # partial restores to keep BF16 vs FP16 intact.
        meta_states=_prefix_meta_states_like(
            cache_spec["meta_states"], read_tensor, stream=stream
        ),
    )
    mtp_spec = spec.get("mtp_history_snapshot")
    mtp_history_snapshot = None
    if mtp_spec is not None:
        if mtp_prefix_len is None:
            mtp_history_snapshot = CacheSnapshot(
                states=tuple(
                    decode_tree(mtp_spec["states"], read_tensor, stream=stream)
                ),
                meta_states=tuple(
                    decode_tree(mtp_spec["meta_states"], read_tensor, stream=stream)
                ),
            )
        else:
            mtp_history_snapshot = CacheSnapshot(
                states=_decode_tree_prefix(
                    mtp_spec["states"],
                    read_tensor,
                    prefix_len=mtp_prefix_len,
                    stream=stream,
                ),
                meta_states=_none_tree_like(mtp_spec["meta_states"]),
            )
    boundaries = ()
    if selected_boundary is not None:
        boundaries = (
            (
                int(selected_boundary["tokens"]),
                CacheSnapshot(
                    states=tuple(
                        decode_tree(item, read_tensor, stream=stream)
                        for item in _spec_items(selected_boundary["states"])
                    ),
                    meta_states=tuple(
                        decode_tree(item, read_tensor, stream=stream)
                        for item in _spec_items(selected_boundary["meta_states"])
                    ),
                ),
                decode_tree(
                    selected_boundary.get("hidden_last") or {"kind": "none"},
                    read_tensor,
                    stream=stream,
                ),
            ),
        )
    keep_aux_positions: set[int] = {int(cache_prefix_len)}
    if selected_boundary is not None:
        keep_aux_positions.add(int(selected_boundary["tokens"]))
    pinned_positions = tuple(
        sorted({int(p) for p in (spec.get("pinned_boundary_positions") or ()) if int(p) > 0})
    )
    rotatable_positions = tuple(
        sorted({int(p) for p in (spec.get("rotatable_pinned_positions") or ()) if int(p) > 0})
    )
    decoded = DecodedPayload(
        cache_snapshot=cache_snapshot,
        # These are small final-token tensors and remain useful to callers
        # that reject the partial candidate before it reaches the boundary
        # restore.  They are not the source of the multi-GB hydration.
        logits=decode_tree(spec["logits"], read_tensor, stream=stream),
        hidden=decode_tree(spec["hidden"], read_tensor, stream=stream),
        mtp_history_snapshot=mtp_history_snapshot,
        gdn_boundaries=boundaries,
        has_recurrent=has_recurrent,
        cache_snapshot_prefix_len=cache_prefix_len,
        mtp_history_snapshot_prefix_len=mtp_prefix_len,
        pinned_boundary_positions=pinned_positions,
        rotatable_pinned_positions=rotatable_positions,
        pinned_preamble=bool(spec.get("pinned_preamble", False)),
        boundary_aux_state=_decode_boundary_aux_map(
            spec, read_tensor, only_positions=keep_aux_positions, stream=stream
        ),
        reply_fold_snapshots=_decode_reply_fold_map(
            spec, read_tensor, only_positions=keep_aux_positions, stream=stream
        ),
        codec_version=int(spec.get("codec_version", LEGACY_CODEC_SCHEMA_VERSION)),
    )
    _eval_decoded_arrays(decoded)
    return decoded


def _collect_arrays(value: Any, arrays: list[Any]) -> None:
    if isinstance(value, mx.array):
        arrays.append(value)
    elif isinstance(value, CacheSnapshot):
        _collect_arrays(value.states, arrays)
        _collect_arrays(value.meta_states, arrays)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_arrays(item, arrays)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_arrays(item, arrays)
    elif callable(getattr(value, "iter_arrays", None)):
        arrays.extend(value.iter_arrays())


def _eval_decoded_arrays(decoded: DecodedPayload) -> None:
    """Single batched evaluation of every decoded array (vs per-tensor eval).

    The walker is a module function, never a closure that calls itself: such
    a closure is a reference cycle, and its list held every decoded tensor
    until the cyclic collector next ran. A candidate the caller rejected
    stayed resident through the cold prefill that followed (2026-10-01: a
    4.17 GB decode still active a second after its last reference went).
    """
    arrays: list[Any] = []
    for part in (
        decoded.cache_snapshot,
        decoded.logits,
        decoded.hidden,
        decoded.mtp_history_snapshot,
        decoded.gdn_boundaries,
        getattr(decoded, "boundary_aux_state", None),
        getattr(decoded, "reply_fold_snapshots", None),
    ):
        _collect_arrays(part, arrays)
    if arrays:
        mx.eval(*arrays)


def decode_gdn_boundaries(
    spec: dict[str, Any],
    read_tensor: Callable[[str], bytes],
    *,
    should_abort: Callable[[], bool] | None = None,
    stream: Any = None,
) -> tuple:
    """Decode only the interior recurrent boundaries from a payload spec.

    Used lazily by SSD-restored entries: exact restores skip the MB-scale
    boundary payloads entirely, and partial restores load them on demand
    through this helper.

    One record is read and evaluated at a time (a record is ~90 MB on the
    27B and an entry keeps up to eight). With ``should_abort`` the decode
    raises ColdEncodeInterrupted between records: the idle-lane persistence
    job hydrates these on the model-owner thread before it encodes, and that
    hydration used to be one unchecked read-and-eval of every record while a
    request waited (issue #505). A restore passes nothing and is never
    interrupted.
    """

    def interrupted() -> bool:
        if should_abort is None:
            return False
        try:
            return bool(should_abort())
        except Exception:
            return False

    boundaries = []
    for record in spec.get("gdn_boundaries") or []:
        if interrupted():
            raise ColdEncodeInterrupted()
        decoded = (
            int(record["tokens"]),
            CacheSnapshot(
                states=tuple(
                    decode_tree(record["states"], read_tensor, stream=stream)
                ),
                meta_states=tuple(
                    decode_tree(record["meta_states"], read_tensor, stream=stream)
                ),
            ),
            decode_tree(
                record.get("hidden_last") or {"kind": "none"},
                read_tensor,
                stream=stream,
            ),
        )
        arrays: list[Any] = []
        _collect_arrays(decoded, arrays)
        if arrays:
            mx.eval(*arrays)
        boundaries.append(decoded)
    return tuple(boundaries)


def _gdn_boundary_spec_at_or_below(
    spec: dict[str, Any], prefix_len: int | None
) -> dict[str, Any] | None:
    if prefix_len is None:
        return None
    limit = int(prefix_len)
    best: dict[str, Any] | None = None
    for record in spec.get("gdn_boundaries") or []:
        try:
            tokens = int(record.get("tokens", 0))
        except (AttributeError, TypeError, ValueError):
            continue
        if 0 < tokens <= limit and (best is None or tokens > int(best["tokens"])):
            best = record
    return best


def payload_supports_prefix_decode(spec: dict[str, Any]) -> bool:
    return snapshot_supports_prefix_decode(spec.get("cache_snapshot"))


def snapshot_supports_prefix_decode(snapshot_spec: Any) -> bool:
    """Whether the target-cache representation can be safely block-sliced.

    Most attention caches derive their offset from the restored K/V tensors.
    A few cache layouts instead require coupled, model-specific metadata (or
    physically rotate their backing rows).  Reconstructing only their first
    tensor blocks is not equivalent to a trim, so those entries retain the
    established full-decode restore path.
    """

    try:
        meta_items = _spec_items(snapshot_spec["meta_states"])
    except (KeyError, ValueError, TypeError):
        return False
    for meta_spec in meta_items:
        values = _flat_string_sequence(meta_spec)
        if values is None:
            continue
        # DeepSeek-V4's five fields include rolling-window and compressor
        # counters which must stay coupled to its compressed tensor state.
        if values and values[0] == "mtplx-deepseek-v4-cache-v1":
            return False
        # Nano stores tokens on axis 1 and carries a separate indexer cursor.
        # Decode the full entry and let the cache trim both cursors together.
        if values and values[0] == "nemochonk_dsa_v1":
            return False
        # Gemma's rotating cache carries (keep, max_size, offset, write_idx).
        # The persisted tensor order is ring-buffer order once full, so a
        # token-prefix slice cannot faithfully reconstruct it.
        if len(values) == 4 and all(_is_decimal_string(value) for value in values):
            return False
    return True


def _flat_string_sequence(spec: Any) -> tuple[str, ...] | None:
    kind = spec.get("kind") if isinstance(spec, dict) else None
    if kind == "none":
        return ()
    if kind not in {"tuple", "list"}:
        return None
    values: list[str] = []
    for item in spec.get("items") or []:
        if not isinstance(item, dict) or item.get("kind") != "str":
            return None
        values.append(str(item.get("value", "")))
    return tuple(values)


def _is_decimal_string(value: str) -> bool:
    return value.lstrip("-").isdigit()


def _spec_items(spec: Any) -> list[Any]:
    if not isinstance(spec, dict) or spec.get("kind") not in {"tuple", "list"}:
        raise ValueError("expected tuple/list cache-state payload spec")
    return list(spec.get("items") or [])


def _none_tree_like(spec: Any) -> Any:
    """Return a positional tree of ``None``: one ``None`` per top-level item.

    CacheSnapshot's outer state/meta tuples are positional.  Keeping that
    shape lets ``restore_cache`` skip every original full-prefix meta state,
    but it only skips an item that *is* ``None``.  The items must therefore
    not be recursed into: a layer whose meta state is a tuple (the paged KV
    cache's ``(block_size, num_blocks, offset)``) would otherwise become
    ``(None, None, None)``, not be skipped, and crash ``int(value[2])`` in
    its ``meta_state`` setter (TypeError on every partial-prefix SSD restore).
    """

    kind = spec.get("kind") if isinstance(spec, dict) else None
    if kind == "tuple":
        return tuple(None for _ in spec.get("items") or [])
    if kind == "list":
        return [None for _ in spec.get("items") or []]
    return None


def _prefix_meta_states_like(
    spec: Any,
    read_tensor: Callable[[str], bytes],
    *,
    stream: Any = None,
) -> Any:
    """Blank offset-bearing layer meta_states to ``None`` while preserving
    offset-free layout tags like ``qsa_sym_int8_v1`` across partial restores."""
    kind = spec.get("kind") if isinstance(spec, dict) else None
    if kind not in {"tuple", "list"}:
        return None
    out = []
    for item in spec.get("items") or []:
        vals = _flat_string_sequence(item)
        if vals and vals[0] == "qsa_sym_int8_v1":
            out.append(decode_tree(item, read_tensor, stream=stream))
        else:
            out.append(None)
    return tuple(out) if kind == "tuple" else out


def _decode_cache_states_prefix(
    states_spec: Any,
    boundary_states_spec: Any,
    read_tensor: Callable[[str], bytes],
    *,
    prefix_len: int,
    stream: Any = None,
) -> Any:
    states = _spec_items(states_spec)
    boundary_states = (
        _spec_items(boundary_states_spec)
        if boundary_states_spec is not None
        else [None] * len(states)
    )
    if len(states) != len(boundary_states):
        raise ValueError("SSD boundary cache-state shape mismatch")
    decoded = []
    for state_spec, boundary_spec in zip(states, boundary_states):
        # A non-None boundary state identifies a recurrent/non-trimmable
        # cache entry.  Its state comes from the selected boundary; loading
        # the full final snapshot here is both unnecessary and expensive.
        if isinstance(boundary_spec, dict) and boundary_spec.get("kind") != "none":
            decoded.append(None)
        else:
            decoded.append(
                _decode_tree_prefix(
                    state_spec, read_tensor, prefix_len=prefix_len, stream=stream
                )
            )
    kind = states_spec.get("kind") if isinstance(states_spec, dict) else None
    return tuple(decoded) if kind == "tuple" else decoded


def _decode_tree_prefix(
    spec: Any,
    read_tensor: Callable[[str], bytes],
    *,
    prefix_len: int | None,
    stream: Any = None,
) -> Any:
    kind = spec.get("kind") if isinstance(spec, dict) else None
    if kind == "tuple":
        items = spec.get("items") or []
        if spec.get("qsa_layout") == "qsa_sym_int8_v1" and prefix_len is not None and len(items) == 6:
            decoded_items = [
                _decode_tree_prefix(
                    items[idx], read_tensor, prefix_len=prefix_len, stream=stream
                )
                for idx in range(5)
            ]
            pooled_item = (
                None
                if int(prefix_len) <= 0
                else decode_tree(items[5], read_tensor, stream=stream)
            )
            decoded_items.append(pooled_item)
            return tuple(decoded_items)
        return tuple(
            _decode_tree_prefix(item, read_tensor, prefix_len=prefix_len, stream=stream)
            for item in items
        )
    if kind == "list":
        return [
            _decode_tree_prefix(item, read_tensor, prefix_len=prefix_len, stream=stream)
            for item in spec.get("items") or []
        ]
    if kind == "dict":
        return {
            _decode_tree_prefix(key, read_tensor, prefix_len=prefix_len, stream=stream):
            _decode_tree_prefix(value, read_tensor, prefix_len=prefix_len, stream=stream)
            for key, value in spec.get("items") or []
        }
    if kind == "tensor_blocks":
        return _decode_tensor_blocks(
            spec, read_tensor, prefix_len=prefix_len, stream=stream
        )
    if kind == "tensor" and prefix_len is not None and "seq_axis" in spec:
        arr = _decode_tensor(spec, read_tensor, stream=stream)
        axis = int(spec["seq_axis"])
        limit = max(0, int(prefix_len))
        if axis < int(arr.ndim) and int(arr.shape[axis]) > limit:
            arr = _slice_axis_prefix(arr, axis, limit, stream=stream)
        return arr
    return decode_tree(spec, read_tensor, stream=stream)


def _reshape_array(arr: Any, shape: tuple[int, ...], *, stream: Any = None) -> Any:
    if stream is not None:
        return mx.reshape(arr, shape, stream=stream)
    return mx.reshape(arr, shape)


def _slice_axis_prefix(
    arr: Any, axis: int, limit: int, *, stream: Any = None
) -> Any:
    ax = axis if axis >= 0 else int(arr.ndim) + axis
    if limit >= int(arr.shape[ax]):
        return arr
    if stream is None:
        slices = [slice(None)] * int(arr.ndim)
        slices[ax] = slice(0, limit)
        return arr[tuple(slices)]
    if limit <= 0:
        target_shape = (*arr.shape[:ax], 0, *arr.shape[ax + 1 :])
        return mx.zeros(target_shape, dtype=arr.dtype, stream=stream)
    return mx.split(arr, [limit], axis=ax, stream=stream)[0]


def _array_from_buffer(raw: Any, dtype: str, *, stream: Any = None) -> Any:
    """One host copy of ``raw`` (bytes or a byte buffer) into a flat array."""
    if dtype == "bfloat16":
        raw_u16 = mx.array(np.frombuffer(raw, dtype=np.uint16))
        if stream is not None:
            return mx.view(raw_u16, mx.bfloat16, stream=stream)
        return mx.view(raw_u16, mx.bfloat16)
    np_dtype = _MLX_TO_NUMPY_DTYPE.get(dtype)
    mlx_dtype = _NUMPY_TO_MLX_DTYPE.get(dtype)
    if np_dtype is None or mlx_dtype is None:
        raise ValueError(f"unsupported persisted tensor dtype: {dtype!r}")
    return mx.array(np.frombuffer(raw, dtype=np_dtype), dtype=mlx_dtype)


def _read_into_buffer(
    read_tensor: Callable[[str], bytes], parts: list[dict[str, Any]]
) -> Any | None:
    """Read the blobs named by ``parts`` back to back into one host buffer.

    Only when ``read_tensor`` carries a ``read_into`` hook (the cold tier's
    parallel reader) and every part records its ``nbytes``; otherwise None,
    and the caller reads blob by blob as before.
    """
    read_into = getattr(read_tensor, "read_into", None)
    if read_into is None:
        return None
    try:
        sizes = [int(part["nbytes"]) for part in parts]
    except (KeyError, TypeError, ValueError):
        return None
    allocate = getattr(read_tensor, "allocate", None)
    total = sum(sizes)
    buffer = allocate(total) if allocate is not None else memoryview(bytearray(total))
    items = []
    offset = 0
    for part, size in zip(parts, sizes):
        items.append((str(part["name"]), buffer[offset : offset + size]))
        offset += size
    read_into(items)
    return buffer


def _decode_tensor(
    spec: dict[str, Any],
    read_tensor: Callable[[str], bytes],
    *,
    stream: Any = None,
) -> Any:
    dtype = str(spec["dtype"])
    shape = tuple(int(dim) for dim in spec.get("shape") or [])
    raw = _read_into_buffer(read_tensor, [spec])
    if raw is None:
        raw = read_tensor(str(spec["name"]))
    arr = _array_from_buffer(raw, dtype, stream=stream)
    if shape:
        arr = _reshape_array(arr, shape, stream=stream)
    return arr


def _decode_blocks_from_buffer(
    blocks: list[dict[str, Any]],
    dtype: str,
    read_tensor: Callable[[str], bytes],
    *,
    stream: Any = None,
) -> list[Any] | None:
    """Every block of one tensor in one parallel read and one host copy.

    The chunks are views of a single flat array; the concatenate that
    follows is the only other copy, and it runs on ``stream`` (or the
    default device when omitted).
    """
    raw = _read_into_buffer(read_tensor, blocks)
    if raw is None:
        return None
    flat = _array_from_buffer(raw, dtype, stream=stream)
    itemsize = int(flat.dtype.size)
    if stream is not None:
        if len(blocks) == 1:
            count = int(blocks[0]["nbytes"]) // itemsize
            chunk = (
                flat
                if int(flat.size) == count
                else _slice_axis_prefix(flat, 0, count, stream=stream)
            )
            shape = blocks[0].get("shape")
            if shape:
                chunk = _reshape_array(
                    chunk, tuple(int(dim) for dim in shape), stream=stream
                )
            return [chunk]
        split_indices: list[int] = []
        offset = 0
        for block in blocks:
            offset += int(block["nbytes"]) // itemsize
            split_indices.append(offset)
        if offset == int(flat.size):
            split_indices.pop()
        parts = mx.split(flat, split_indices, axis=0, stream=stream)
        chunks = []
        for chunk, block in zip(parts, blocks):
            shape = block.get("shape")
            if shape:
                chunk = _reshape_array(
                    chunk, tuple(int(dim) for dim in shape), stream=stream
                )
            chunks.append(chunk)
        return chunks
    chunks = []
    offset = 0
    for block in blocks:
        count = int(block["nbytes"]) // itemsize
        chunk = flat[offset : offset + count]
        shape = block.get("shape")
        if shape:
            chunk = _reshape_array(chunk, tuple(int(dim) for dim in shape))
        chunks.append(chunk)
        offset += count
    return chunks


def _decode_tensor_blocks(
    spec: dict[str, Any],
    read_tensor: Callable[[str], bytes],
    *,
    prefix_len: int | None = None,
    stream: Any = None,
) -> Any:
    axis = int(spec.get("axis", 2))
    limit = None if prefix_len is None else max(0, int(prefix_len))
    blocks = list(spec.get("blocks", []))
    if limit is not None:
        blocks = [block for block in blocks if int(block.get("start", 0)) < limit]
    chunks = (
        _decode_blocks_from_buffer(
            blocks, str(spec["dtype"]), read_tensor, stream=stream
        )
        if blocks
        else None
    )
    if chunks is None:
        chunks = [
            _decode_tensor(
                {**block, "dtype": spec["dtype"]}, read_tensor, stream=stream
            )
            for block in blocks
        ]
    if not chunks:
        shape = tuple(int(dim) for dim in spec.get("shape") or [])
        if limit is not None and axis < len(shape):
            shape = (*shape[:axis], min(limit, shape[axis]), *shape[axis + 1 :])
        dtype_name = str(spec.get("dtype", "float32"))
        empty_dtype = (
            mx.bfloat16
            if dtype_name == "bfloat16"
            else _NUMPY_TO_MLX_DTYPE.get(dtype_name, mx.float32)
        )
        if stream is not None:
            return mx.zeros(shape, dtype=empty_dtype, stream=stream)
        return mx.zeros(shape, dtype=empty_dtype)
    if stream is not None:
        arr = mx.concatenate(chunks, axis=axis, stream=stream)
    else:
        arr = mx.concatenate(chunks, axis=axis)
    shape = tuple(int(dim) for dim in spec.get("shape") or [])
    if limit is not None and axis < len(shape):
        size = min(limit, shape[axis])
        if int(arr.shape[axis]) > size:
            arr = _slice_axis_prefix(arr, axis, size, stream=stream)
        shape = (*shape[:axis], size, *shape[axis + 1 :])
    if shape:
        arr = _reshape_array(arr, shape, stream=stream)
    if len(chunks) > 1:
        # The tensor is built here, and what it was read into goes before the
        # next one is read. The blocks (or the one buffer they are views of)
        # are the tensor's bytes once; the concatenate writes them a second
        # time. Left lazy, every tensor's blocks waited for one evaluation at
        # the end of the decode, which allocated every concatenate while the
        # blocks it read were still held: the decode peaked at twice the
        # state it restores (window n4l2, 2026-11-12: a 247,546-token
        # follow-up's restore grew 16.1 GB for an 8.66 GB entry and stopped
        # 3.2 GB past the engine's limit). A buffer read by the stream is let
        # go when its work completes, which ``eval`` does not wait for
        # (``one_copy._resize_layer``).
        mx.eval(arr)
        del chunks
        if stream is not None:
            mx.synchronize(stream)
        else:
            mx.synchronize()
    return arr


def _dtype_name(dtype: Any) -> str:
    raw = str(dtype)
    if raw.startswith("mlx.core."):
        raw = raw.removeprefix("mlx.core.")
    if raw == "bfloat16":
        return raw
    if raw in _MLX_TO_NUMPY_DTYPE:
        return raw
    raise TypeError(f"unsupported MLX tensor dtype for SessionBank SSD cache: {dtype!r}")
