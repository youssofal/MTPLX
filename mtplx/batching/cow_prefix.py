"""Immutable shared prefix checkpoints and copy-on-write (COW) private tails.

Implements Contract C5 prefix-sharing isolation for MTPLX v3:
- Shared prefix pages are sealed read-only upon publication with SHA-256 content
  digests and reference-counted leases so active slots can never lose pages to
  eviction or mutate another slot's prefix state.
- Every checkpoint is keyed strictly by ``(token_prefix_hash,
  execution_profile_digest, bank_schema_version, compute_mode, kv_layout)`` so
  Lossless, S-Mode Standard, S-Mode Extreme, legacy bank schemas, and distinct
  KV layouts can NEVER share pages.
- Image/media content fingerprints are folded into ``token_prefix_hash`` so
  identical surrogate token IDs carrying different pixels never collide.
- Recurrent/auxiliary state (GDN matrix, short-conv history, QSA tail/mirror,
  MTP cursor) is deep-copied per slot on attach so mutable recurrent state is
  never aliased across concurrent lanes.

Pure standard library (optional NumPy/MLX duck-typing without importing MLX at
module load time) so CPU admission tests and server components import cleanly.
"""

from __future__ import annotations

import array
from collections import OrderedDict
import copy
from dataclasses import dataclass, field
import hashlib
import struct
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ..engine.contracts import (
    BANK_SCHEMA_VERSION,
    ComputeMode,
    ExecutionProfile,
    KvLayout,
    parse_compute_mode,
    parse_kv_layout,
)


class ReadOnlyPrefixPageError(PermissionError):
    """Raised when attempting to mutate an immutable shared prefix page."""


class PrefixIdentityMismatchError(ValueError):
    """Raised when a slot attempts to bind a prefix checkpoint of another profile."""


def compute_token_prefix_hash(
    token_ids: Sequence[int],
    *,
    media_fingerprints: Sequence[str] = (),
) -> str:
    """Compute a canonical SHA-256 hash over prompt token IDs and media digests.

    Folding ``media_fingerprints`` guarantees that two multimodal prompts with
    identical surrogate token IDs but different pixel payloads hash distinctly.
    """
    hasher = hashlib.sha256()
    n_tok = len(token_ids)
    hasher.update(struct.pack("<Q", n_tok))
    if n_tok:
        try:
            buf = array.array("q", token_ids)
            if sys.byteorder != "little":
                buf.byteswap()
            hasher.update(buf)
        except (TypeError, OverflowError):
            tokens = tuple(int(tok) for tok in token_ids)
            hasher.update(struct.pack(f"<{len(tokens)}q", *tokens))
    hasher.update(struct.pack("<Q", len(media_fingerprints)))
    for fp in media_fingerprints:
        encoded = str(fp).encode("utf-8")
        hasher.update(struct.pack("<I", len(encoded)))
        hasher.update(encoded)
    return hasher.hexdigest()


@dataclass(frozen=True)
class PrefixIdentityKey:
    """Strict immutable cache/coalescing identity for a shared prefix checkpoint."""

    token_prefix_hash: str
    execution_profile_digest: str
    bank_schema_version: int = BANK_SCHEMA_VERSION
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    prefix_tokens: int = 0

    def __post_init__(self) -> None:
        if not str(self.token_prefix_hash or "").strip():
            raise ValueError("token_prefix_hash must be non-empty")
        if not str(self.execution_profile_digest or "").strip():
            raise ValueError("execution_profile_digest must be non-empty")
        if int(self.bank_schema_version) < 1:
            raise ValueError(f"bank_schema_version must be >= 1, got {self.bank_schema_version}")
        if int(self.prefix_tokens) < 0:
            raise ValueError(f"prefix_tokens must be >= 0, got {self.prefix_tokens}")
        object.__setattr__(self, "token_prefix_hash", str(self.token_prefix_hash).strip())
        object.__setattr__(
            self,
            "execution_profile_digest",
            str(self.execution_profile_digest).strip(),
        )
        object.__setattr__(self, "bank_schema_version", int(self.bank_schema_version))
        object.__setattr__(self, "compute_mode", parse_compute_mode(self.compute_mode))
        object.__setattr__(self, "kv_layout", parse_kv_layout(self.kv_layout))
        object.__setattr__(self, "prefix_tokens", int(self.prefix_tokens))

    @classmethod
    def from_execution_profile(
        cls,
        profile: ExecutionProfile,
        token_ids: Sequence[int],
        *,
        media_fingerprints: Sequence[str] = (),
        bank_schema_version: int | None = None,
    ) -> "PrefixIdentityKey":
        return cls(
            token_prefix_hash=compute_token_prefix_hash(
                token_ids,
                media_fingerprints=media_fingerprints,
            ),
            execution_profile_digest=profile.profile_digest,
            bank_schema_version=(
                int(profile.schema_version)
                if bank_schema_version is None
                else int(bank_schema_version)
            ),
            compute_mode=profile.compute_mode,
            kv_layout=profile.kv_layout,
            prefix_tokens=len(token_ids),
        )

    def compatibility_tuple(self) -> tuple[str, int, ComputeMode, KvLayout]:
        return (
            self.execution_profile_digest,
            self.bank_schema_version,
            self.compute_mode,
            self.kv_layout,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_prefix_hash": self.token_prefix_hash,
            "execution_profile_digest": self.execution_profile_digest,
            "bank_schema_version": self.bank_schema_version,
            "compute_mode": self.compute_mode.wire_name,
            "kv_layout": self.kv_layout.wire_name,
            "prefix_tokens": self.prefix_tokens,
        }


# ------------------------------------------------ payload freeze / clone / hash


_MX_ARRAY_TYPE: type[Any] | None = None
_NP_NDARRAY_TYPE: type[Any] | None = None
_IMMUTABLE_SCALARS = (type(None), bool, int, float, str, bytes)


def _is_numpy_array(obj: Any) -> bool:
    global _NP_NDARRAY_TYPE
    cls = type(obj)
    if _NP_NDARRAY_TYPE is not None:
        return cls is _NP_NDARRAY_TYPE or issubclass(cls, _NP_NDARRAY_TYPE)
    if cls.__module__.startswith("numpy") and hasattr(obj, "flags") and hasattr(obj, "tobytes"):
        _NP_NDARRAY_TYPE = cls
        return True
    return False


def _is_mlx_array(obj: Any) -> bool:
    global _MX_ARRAY_TYPE
    cls = type(obj)
    if _MX_ARRAY_TYPE is not None:
        return cls is _MX_ARRAY_TYPE
    if cls.__module__.startswith("mlx") and hasattr(obj, "nbytes") and hasattr(obj, "dtype"):
        _MX_ARRAY_TYPE = cls
        return True
    return False


def _freeze_payload(value: Any) -> Any:
    """Seal arbitrary page/aux payload into a read-only snapshot."""
    if isinstance(value, _IMMUTABLE_SCALARS):
        return value
    if _is_mlx_array(value):
        # MLX arrays are immutable values; keep the array handle directly.
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, memoryview):
        return value.tobytes()
    if _is_numpy_array(value):
        arr = value.copy()
        arr.flags.writeable = False
        return arr
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_payload(item) for item in value)
    if isinstance(value, Mapping):
        frozen_dict = {k: _freeze_payload(v) for k, v in value.items()}
        return MappingProxyType(frozen_dict)
    if hasattr(value, "freeze") and callable(value.freeze):
        return value.freeze()
    return copy.deepcopy(value)


def _clone_mutable_payload(value: Any) -> Any:
    """Create a fresh writable copy of a frozen page or auxiliary snapshot."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytearray(value)
    if isinstance(value, memoryview):
        return bytearray(value.tobytes())
    if _is_numpy_array(value):
        arr = value.copy()
        arr.flags.writeable = True
        return arr
    if _is_mlx_array(value):
        # For MLX arrays, slicing/addition returns a new array; returning the
        # immutable handle lets COW writers replace it cleanly without aliasing.
        return value
    if isinstance(value, tuple):
        return [_clone_mutable_payload(item) for item in value]
    if isinstance(value, list):
        return [_clone_mutable_payload(item) for item in value]
    if isinstance(value, Mapping):
        return {k: _clone_mutable_payload(v) for k, v in value.items()}
    return copy.deepcopy(value)


def _payload_nbytes(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, memoryview):
        return value.nbytes
    if hasattr(value, "nbytes"):
        try:
            return int(value.nbytes)
        except (TypeError, ValueError):
            pass
    if isinstance(value, (list, tuple)):
        return sum(_payload_nbytes(item) for item in value)
    if isinstance(value, Mapping):
        return sum(_payload_nbytes(v) for v in value.values())
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (int, float, bool)):
        return 8
    return 64


def _update_hash(hasher: "hashlib._Hash", value: Any) -> None:
    if value is None:
        hasher.update(b"N")
        return
    if isinstance(value, bool):
        hasher.update(b"B1" if value else b"B0")
        return
    if isinstance(value, int):
        hasher.update(b"I" + str(value).encode("ascii") + b";")
        return
    if isinstance(value, float):
        hasher.update(b"F" + struct.pack("<d", value))
        return
    if isinstance(value, str):
        raw = value.encode("utf-8")
        hasher.update(b"S" + struct.pack("<I", len(raw)) + raw)
        return
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        hasher.update(b"Y" + struct.pack("<Q", len(raw)) + raw)
        return
    if isinstance(value, memoryview):
        raw = value.tobytes()
        hasher.update(b"Y" + struct.pack("<Q", len(raw)) + raw)
        return
    if _is_numpy_array(value):
        meta = f"{value.dtype.str}:{value.shape}".encode("ascii")
        raw = value.tobytes(order="C")
        hasher.update(b"A" + struct.pack("<I", len(meta)) + meta + struct.pack("<Q", len(raw)) + raw)
        return
    if _is_mlx_array(value):
        meta = f"{value.dtype}:{tuple(value.shape)}".encode("ascii")
        try:
            import mlx.core as mx

            byte_view = mx.contiguous(value).view(mx.uint8)
            mx.eval(byte_view)
            raw = memoryview(byte_view).tobytes()
        except Exception:
            try:
                raw = memoryview(value).tobytes()
            except Exception:
                raw = repr(value.tolist()).encode("utf-8")
        hasher.update(b"M" + struct.pack("<I", len(meta)) + meta + struct.pack("<Q", len(raw)) + raw)
        return
    if isinstance(value, (list, tuple)):
        hasher.update(b"L" + struct.pack("<I", len(value)))
        for item in value:
            _update_hash(hasher, item)
        return
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda kv: str(kv[0]))
        hasher.update(b"D" + struct.pack("<I", len(items)))
        for k, v in items:
            _update_hash(hasher, str(k))
            _update_hash(hasher, v)
        return
    raw = repr(value).encode("utf-8")
    hasher.update(b"R" + struct.pack("<I", len(raw)) + raw)


def payload_digest(value: Any) -> str:
    """Compute a deterministic bytewise SHA-256 digest of a page or aux state payload.

    Intended for explicit off-path audits and diagnostics. Live COW sealing and
    follower attachment use ``_freeze_and_seal_fast`` (immutable ownership +
    metadata/identity/shape/version fingerprint) so the scheduler owner thread
    never blocks on synchronous full-tensor host copies.
    """
    hasher = hashlib.sha256()
    _update_hash(hasher, value)
    return hasher.hexdigest()


_PACK_QSA_ROW = struct.Struct("<qQQQQQ").pack


def _fast_seal_int_tuple(val: tuple[Any, ...], parts: list[bytes]) -> tuple[int, bool]:
    """Bulk-encode an immutable tuple of 64-bit ints in C via ``array('q')``."""
    n = len(val)
    if n < 8 or type(val[0]) is not int:
        return 0, False
    try:
        buf = array.array("q", val)
    except (TypeError, OverflowError):
        return 0, False
    if sys.byteorder != "little":
        buf.byteswap()
    parts.append(b"LI" + struct.pack("<I", n) + hashlib.sha256(buf).digest())
    return 8 * n, True


def _fast_seal_mlx_layer_rows(rows: tuple[Any, ...], parts: list[bytes]) -> tuple[int, bool]:
    """Fast flat-loop nbytes + immutable identity/version seal for QSA layer tuples.

    Returns ``(nbytes, True)`` if ``rows`` is already a frozen tuple of immutable
    ``(int, mx.array | None, ...)`` rows, or ``(0, False)`` to fall back cleanly
    to the general recursive path.
    """
    mx_cls = _MX_ARRAY_TYPE
    if mx_cls is None and rows and type(rows[0]) is tuple and len(rows[0]) >= 2:
        _is_mlx_array(rows[0][1])
        mx_cls = _MX_ARRAY_TYPE
    if mx_cls is None:
        return 0, False
    total_bytes = 0
    pack = _PACK_QSA_ROW
    append = parts.append
    for row in rows:
        if type(row) is not tuple:
            return 0, False
        if len(row) == 5:
            idx, a, b, c, d = row
            if (
                type(idx) is int
                and type(a) is mx_cls
                and type(b) is mx_cls
                and type(c) is mx_cls
                and (d is None or type(d) is mx_cls)
            ):
                nb = a.nbytes + b.nbytes + c.nbytes + (0 if d is None else d.nbytes) + 8
                total_bytes += nb
                append(pack(idx, id(a), id(b), id(c), 0 if d is None else id(d), nb))
                continue
            return 0, False
        for item in row:
            t = type(item)
            if t is mx_cls:
                nb = item.nbytes
                total_bytes += nb
                append(f"M{id(item):x}:{nb};".encode("ascii"))
            elif t is int:
                total_bytes += 8
                append(f"I{item};".encode("ascii"))
            elif item is None:
                append(b"N")
            else:
                return 0, False
    return total_bytes, True


_KEY_BYTES_CACHE: dict[str, bytes] = {}


def _encoded_key_bytes(key: Any) -> bytes:
    ks = key if type(key) is str else str(key)
    cached = _KEY_BYTES_CACHE.get(ks)
    if cached is None:
        raw = ks.encode("utf-8")
        cached = b"K" + struct.pack("<I", len(raw)) + raw
        if len(_KEY_BYTES_CACHE) < 256:
            _KEY_BYTES_CACHE[ks] = cached
    return cached


def _freeze_and_seal_fast(value: Any) -> tuple[Any, int, str, bool]:
    """Single-pass freeze, byte count, and cheap immutable metadata/identity seal.

    Returns ``(frozen_value, nbytes, seal_digest_hex, has_mutable_leaf)``.
    Never calls ``mx.eval`` or copies MLX tensor payloads to host memory.
    """
    parts: list[bytes] = []
    has_mutable = False
    append = parts.append

    def _walk(val: Any) -> tuple[Any, int]:
        nonlocal has_mutable
        t = type(val)
        if val is None:
            append(b"N")
            return None, 0
        if t is bool:
            append(b"B1" if val else b"B0")
            return val, 8
        if t is int:
            append(f"I{val};".encode("ascii"))
            return val, 8
        if t is float:
            append(b"F" + struct.pack("<d", val))
            return val, 8
        if t is str:
            raw = val.encode("utf-8")
            append(b"S" + struct.pack("<I", len(raw)) + raw)
            return val, len(raw)
        if t is bytes:
            if len(val) <= 65536:
                append(b"Y" + struct.pack("<Q", len(val)) + val)
            else:
                append(f"YL{id(val):x}:{len(val)};".encode("ascii"))
            return val, len(val)
        if (_MX_ARRAY_TYPE is not None and t is _MX_ARRAY_TYPE) or _is_mlx_array(val):
            nb = int(val.nbytes)
            append(f"M{id(val):x}:{val.dtype}:{val.shape}:{nb};".encode("ascii"))
            return val, nb
        if t is bytearray:
            frozen_b = bytes(val)
            if len(frozen_b) <= 65536:
                append(b"Y" + struct.pack("<Q", len(frozen_b)) + frozen_b)
            else:
                append(f"YL{id(frozen_b):x}:{len(frozen_b)};".encode("ascii"))
            return frozen_b, len(frozen_b)
        if t is memoryview:
            frozen_b = val.tobytes()
            if len(frozen_b) <= 65536:
                append(b"Y" + struct.pack("<Q", len(frozen_b)) + frozen_b)
            else:
                append(f"YL{id(frozen_b):x}:{len(frozen_b)};".encode("ascii"))
            return frozen_b, len(frozen_b)
        if _is_numpy_array(val):
            arr = val.copy()
            arr.flags.writeable = False
            has_mutable = True
            meta = f"A{arr.dtype.str}:{arr.shape}:".encode("ascii")
            nb = int(arr.nbytes)
            if nb <= 65536:
                append(meta + arr.tobytes(order="C"))
            else:
                append(meta + f"{id(arr):x}:{nb};".encode("ascii"))
            return arr, nb
        if t is tuple:
            if val and type(val[0]) is tuple:
                snap_len = len(parts)
                append(b"LT")
                fast_nb, ok = _fast_seal_mlx_layer_rows(val, parts)
                if ok:
                    return val, fast_nb
                del parts[snap_len:]
            elif len(val) >= 8 and type(val[0]) is int:
                fast_nb, ok = _fast_seal_int_tuple(val, parts)
                if ok:
                    return val, fast_nb
            append(f"L{len(val)}:".encode("ascii"))
            total = 0
            out_items: list[Any] = []
            changed = False
            for item in val:
                f_item, nb = _walk(item)
                total += nb
                if f_item is not item:
                    changed = True
                out_items.append(f_item)
            return (tuple(out_items) if changed else val), total
        if t is list:
            append(f"L{len(val)}:".encode("ascii"))
            total = 0
            out_items = []
            for item in val:
                f_item, nb = _walk(item)
                total += nb
                out_items.append(f_item)
            return tuple(out_items), total
        if t is dict or isinstance(val, Mapping):
            n_items = len(val)
            items = list(val.items()) if n_items <= 1 else sorted(val.items(), key=lambda kv: str(kv[0]))
            append(b"D")
            total = 0
            frozen_dict: dict[Any, Any] = {}
            for k, v in items:
                append(_encoded_key_bytes(k))
                f_v, nb = _walk(v)
                total += nb
                frozen_dict[k] = f_v
            return MappingProxyType(frozen_dict), total
        if hasattr(val, "freeze") and callable(val.freeze):
            f_val = val.freeze()
            has_mutable = True
            nb = _payload_nbytes(f_val)
            append(f"R{id(f_val):x}:{type(f_val).__name__}:{nb};".encode("ascii"))
            return f_val, nb
        copied = copy.deepcopy(val)
        has_mutable = True
        nb = _payload_nbytes(copied)
        append(f"R{id(copied):x}:{type(copied).__name__}:{nb};".encode("ascii"))
        return copied, nb

    frozen, nbytes = _walk(value)
    digest = hashlib.sha256(b"".join(parts)).hexdigest()
    return frozen, nbytes, digest, has_mutable


def _fast_seal_digest(value: Any) -> str:
    """Recompute fast immutable metadata/identity seal without mutating ``value``."""
    parts: list[bytes] = []

    def _walk(val: Any) -> None:
        t = type(val)
        if val is None:
            parts.append(b"N")
            return
        if t is bool:
            parts.append(b"B1" if val else b"B0")
            return
        if t is int:
            parts.append(f"I{val};".encode("ascii"))
            return
        if t is float:
            parts.append(b"F" + struct.pack("<d", val))
            return
        if t is str:
            raw = val.encode("utf-8")
            parts.append(b"S" + struct.pack("<I", len(raw)) + raw)
            return
        if t is bytes:
            if len(val) <= 65536:
                parts.append(b"Y" + struct.pack("<Q", len(val)) + val)
            else:
                parts.append(f"YL{id(val):x}:{len(val)};".encode("ascii"))
            return
        if (_MX_ARRAY_TYPE is not None and t is _MX_ARRAY_TYPE) or _is_mlx_array(val):
            parts.append(f"M{id(val):x}:{val.dtype}:{val.shape}:{int(val.nbytes)};".encode("ascii"))
            return
        if _is_numpy_array(val):
            meta = f"A{val.dtype.str}:{val.shape}:".encode("ascii")
            nb = int(val.nbytes)
            if nb <= 65536:
                parts.append(meta + val.tobytes(order="C"))
            else:
                parts.append(meta + f"{id(val):x}:{nb};".encode("ascii"))
            return
        if t is tuple:
            if val and type(val[0]) is tuple:
                snap_len = len(parts)
                parts.append(b"LT")
                _, ok = _fast_seal_mlx_layer_rows(val, parts)
                if ok:
                    return
                del parts[snap_len:]
            elif len(val) >= 8 and type(val[0]) is int:
                _, ok = _fast_seal_int_tuple(val, parts)
                if ok:
                    return
            parts.append(f"L{len(val)}:".encode("ascii"))
            for item in val:
                _walk(item)
            return
        if t is list:
            parts.append(f"L{len(val)}:".encode("ascii"))
            for item in val:
                _walk(item)
            return
        if t is dict or isinstance(val, Mapping):
            n_items = len(val)
            items = list(val.items()) if n_items <= 1 else sorted(val.items(), key=lambda kv: str(kv[0]))
            parts.append(b"D")
            for k, v in items:
                parts.append(_encoded_key_bytes(k))
                _walk(v)
            return
        nb = _payload_nbytes(val)
        parts.append(f"R{id(val):x}:{type(val).__name__}:{nb};".encode("ascii"))

    _walk(value)
    return hashlib.sha256(b"".join(parts)).hexdigest()


# --------------------------------------------- immutable pages & checkpoints


class SharedPrefixPage:
    """Single read-only physical KV page belonging to an immutable checkpoint."""

    __slots__ = (
        "_page_index",
        "_physical_page_id",
        "_token_count",
        "_page_size_tokens",
        "_payload",
        "_nbytes",
        "_content_digest",
        "_seal_digest",
        "_sealed_payload_ref",
        "_sealed_meta",
        "_has_mutable_leaf",
        "_bytewise_digest",
    )

    def __init__(
        self,
        *,
        page_index: int,
        physical_page_id: int,
        token_count: int,
        page_size_tokens: int,
        payload: Any,
        nbytes_override: int | None = None,
        compute_bytewise_digest: bool = False,
    ) -> None:
        frozen, computed_nbytes, seal_digest, has_mutable = _freeze_and_seal_fast(payload)
        self._page_index = int(page_index)
        self._physical_page_id = int(physical_page_id)
        self._token_count = int(token_count)
        self._page_size_tokens = int(page_size_tokens)
        self._payload = frozen
        self._nbytes = (
            max(0, int(nbytes_override))
            if nbytes_override is not None
            else computed_nbytes
        )
        self._content_digest = seal_digest
        self._seal_digest = seal_digest
        self._sealed_payload_ref = frozen
        self._sealed_meta = (
            self._page_index,
            self._physical_page_id,
            self._token_count,
            self._page_size_tokens,
            self._nbytes,
        )
        self._has_mutable_leaf = has_mutable
        self._bytewise_digest = (
            payload_digest(frozen) if compute_bytewise_digest else None
        )

    @property
    def page_index(self) -> int:
        return self._page_index

    @property
    def physical_page_id(self) -> int:
        return self._physical_page_id

    @property
    def token_count(self) -> int:
        return self._token_count

    @property
    def page_size_tokens(self) -> int:
        return self._page_size_tokens

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def content_digest(self) -> str:
        return self._content_digest

    @property
    def read_only(self) -> bool:
        return True

    def read(self) -> Any:
        """Return the read-only payload snapshot."""
        return self._payload

    def write(self, *_args: Any, **_kwargs: Any) -> None:
        """Forbid direct mutation of shared prefix pages."""
        raise ReadOnlyPrefixPageError(
            f"shared prefix page {self._page_index} (phys={self._physical_page_id}) "
            "is read-only; copy-on-write into a private slot tail first"
        )

    def clone_mutable(self) -> Any:
        """Materialize a brand-new writable copy for a slot's COW tail."""
        return _clone_mutable_payload(self._payload)

    def verify_integrity(self, *, deep: bool = False) -> bool:
        """Verify page ownership, shape/identity seal, and optional deep bytewise digest."""
        if self._content_digest != self._seal_digest:
            return False
        if self._payload is not self._sealed_payload_ref:
            return False
        if (
            self._page_index,
            self._physical_page_id,
            self._token_count,
            self._page_size_tokens,
            self._nbytes,
        ) != self._sealed_meta:
            return False
        if deep:
            if self._bytewise_digest is not None:
                return payload_digest(self._payload) == self._bytewise_digest
            return _fast_seal_digest(self._payload) == self._content_digest and bool(
                payload_digest(self._payload)
            )
        if self._has_mutable_leaf:
            return _fast_seal_digest(self._payload) == self._content_digest
        return True


@dataclass(frozen=True)
class ImmutablePrefixCheckpoint:
    """Committed read-only prefix checkpoint shared across compatible slots."""

    checkpoint_id: int
    identity: PrefixIdentityKey
    pages: tuple[SharedPrefixPage, ...]
    page_size_tokens: int
    prefix_tokens: int
    aux_snapshot: Mapping[str, Any]
    aux_digest: str
    total_bytes: int
    visibility_epoch: int = 0
    created_s: float = field(default_factory=time.monotonic)
    _refcount_reader: Callable[[int], int] | None = field(default=None, repr=False, compare=False)
    _sealed_aux_digest: str = field(default="", repr=False, compare=False)
    _sealed_aux_ref: Any = field(default=None, repr=False, compare=False)
    _aux_has_mutable_leaf: bool = field(default=True, repr=False, compare=False)
    _aux_bytewise_digest: str | None = field(default=None, repr=False, compare=False)

    @property
    def refcount(self) -> int:
        if self._refcount_reader is None:
            return 0
        return int(self._refcount_reader(self.checkpoint_id))

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def clone_aux_state(self) -> dict[str, Any]:
        """Deep-copy immutable aux/recurrent snapshot into private mutable state."""
        cloned = _clone_mutable_payload(self.aux_snapshot)
        return dict(cloned) if isinstance(cloned, Mapping) else {}

    def verify_integrity(self, *, deep: bool = False) -> bool:
        """Verify every shared page and aux snapshot remained intact."""
        if self._sealed_aux_digest:
            if self.aux_digest != self._sealed_aux_digest:
                return False
            if self.aux_snapshot is not self._sealed_aux_ref:
                return False
        if deep:
            if self._aux_bytewise_digest is not None:
                if payload_digest(self.aux_snapshot) != self._aux_bytewise_digest:
                    return False
            elif not payload_digest(self.aux_snapshot):
                return False
            return all(page.verify_integrity(deep=True) for page in self.pages)
        if self._aux_has_mutable_leaf or not self._sealed_aux_digest:
            if _fast_seal_digest(self.aux_snapshot) != self.aux_digest:
                return False
        return all(page.verify_integrity(deep=False) for page in self.pages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "identity": self.identity.to_dict(),
            "page_count": len(self.pages),
            "page_size_tokens": self.page_size_tokens,
            "prefix_tokens": self.prefix_tokens,
            "total_bytes": self.total_bytes,
            "visibility_epoch": self.visibility_epoch,
            "refcount": self.refcount,
        }


class PrefixLease:
    """Reference-counted lease pinning an ``ImmutablePrefixCheckpoint`` for one slot."""

    def __init__(
        self,
        *,
        lease_id: int,
        checkpoint: ImmutablePrefixCheckpoint,
        slot_id: int,
        generation: int,
        release_fn: Callable[[int], bool],
    ) -> None:
        self.lease_id = int(lease_id)
        self.checkpoint = checkpoint
        self.slot_id = int(slot_id)
        self.generation = int(generation)
        self._release_fn = release_fn
        self._released = False
        self._lock = threading.Lock()

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> bool:
        """Idempotently release this lease and decrement the checkpoint refcount."""
        with self._lock:
            if self._released:
                return False
            self._released = True
        return self._release_fn(self.lease_id)

    def __enter__(self) -> "PrefixLease":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


# -------------------------------------------------------- refcounted store


class CowPrefixStore:
    """Thread-safe registry of immutable shared prefix checkpoints with refcounted leases.

    Eviction strictly skips checkpoints with ``refcount > 0`` so no active slot
    can ever see its leased prefix pages disappear mid-flight. With a limit of 0
    bytes a checkpoint goes with its last lease.
    """

    REMEMBERED = 64  # beginnings whose numbers stay known after they went

    def __init__(
        self,
        *,
        max_bytes: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self._clock = clock
        self._lock = threading.RLock()
        self._next_checkpoint_id = 1
        self._next_physical_page_id = 1
        self._next_lease_id = 1
        # OrderedDict preserves LRU order (oldest first, recently used moved to end).
        self._by_identity: OrderedDict[PrefixIdentityKey, ImmutablePrefixCheckpoint] = OrderedDict()
        self._by_id: dict[int, ImmutablePrefixCheckpoint] = {}
        self._numbers: OrderedDict[tuple[Any, ...], tuple[int, int]] = OrderedDict()  # -> (checkpoint, its first page)
        self._refcounts: dict[int, int] = {}
        self._active_leases: dict[int, tuple[int, int, int]] = {}  # lease_id -> (ckpt_id, slot_id, gen)
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._identity_rejections = 0

    def allocate_private_page_id(self) -> int:
        with self._lock:
            pid = self._next_physical_page_id
            self._next_physical_page_id += 1
            return pid

    def _read_refcount(self, checkpoint_id: int) -> int:
        with self._lock:
            return int(self._refcounts.get(checkpoint_id, 0))

    def publish(
        self,
        identity: PrefixIdentityKey,
        page_payloads: Sequence[Any],
        *,
        page_size_tokens: int = 256,
        aux_snapshot: Mapping[str, Any] | None = None,
        visibility_epoch: int = 0,
        bytes_per_page_override: int | None = None,
        compute_bytewise_digest: bool = False,
    ) -> ImmutablePrefixCheckpoint:
        """Seal ``page_payloads`` and ``aux_snapshot`` into an immutable checkpoint."""
        page_size = max(1, int(page_size_tokens))
        with self._lock:
            existing = self._by_identity.get(identity)
            if existing is not None:
                self._by_identity.move_to_end(identity)
                return existing

            ckpt_id, first_page = self._numbers_for(identity, len(page_payloads), aux_snapshot or {})
            remaining_tokens = identity.prefix_tokens
            sealed_pages: list[SharedPrefixPage] = []
            for idx, payload in enumerate(page_payloads):
                phys_id = first_page + idx
                if identity.prefix_tokens > 0:
                    tok_count = min(page_size, max(0, remaining_tokens))
                    remaining_tokens = max(0, remaining_tokens - tok_count)
                else:
                    tok_count = page_size
                sealed_pages.append(
                    SharedPrefixPage(
                        page_index=idx,
                        physical_page_id=phys_id,
                        token_count=tok_count,
                        page_size_tokens=page_size,
                        payload=payload,
                        nbytes_override=bytes_per_page_override,
                        compute_bytewise_digest=compute_bytewise_digest,
                    )
                )

            frozen_aux, aux_bytes, aux_seal, aux_mutable = _freeze_and_seal_fast(
                dict(aux_snapshot or {})
            )
            if not isinstance(frozen_aux, Mapping):
                frozen_aux = MappingProxyType({})
                aux_bytes = 0
                aux_seal = _fast_seal_digest(frozen_aux)
                aux_mutable = False
            aux_bytewise = (
                payload_digest(frozen_aux) if compute_bytewise_digest else None
            )
            total_bytes = sum(p.nbytes for p in sealed_pages) + aux_bytes
            prefix_tokens = (
                identity.prefix_tokens
                if identity.prefix_tokens > 0
                else sum(p.token_count for p in sealed_pages)
            )
            ckpt = ImmutablePrefixCheckpoint(
                checkpoint_id=ckpt_id,
                identity=identity,
                pages=tuple(sealed_pages),
                page_size_tokens=page_size,
                prefix_tokens=prefix_tokens,
                aux_snapshot=frozen_aux,
                aux_digest=aux_seal,
                total_bytes=total_bytes,
                visibility_epoch=int(visibility_epoch),
                created_s=self._clock(),
                _refcount_reader=self._read_refcount,
                _sealed_aux_digest=aux_seal,
                _sealed_aux_ref=frozen_aux,
                _aux_has_mutable_leaf=aux_mutable,
                _aux_bytewise_digest=aux_bytewise,
            )
            self._by_identity[identity] = ckpt
            self._by_id[ckpt_id] = ckpt
            self._refcounts[ckpt_id] = 0
            self._total_bytes += total_bytes
            self._evict_if_over_budget_locked(exclude_checkpoint_id=ckpt_id)
            return ckpt

    def _numbers_for(self, identity: PrefixIdentityKey, pages: int, aux: Mapping[str, Any]) -> tuple[int, int]:
        """The number of a new checkpoint and of its first page: the ones the same beginning had before, if it went and
        comes back. A group's pool knows its pages by them, so the next agents share those instead of adding their own.
        The draft head's rows are the same only if its history begins at the same place."""

        name = (identity, pages, aux.get("mtp_position_base"), aux.get("mtp_tokens"))
        known = self._numbers.pop(name, None)
        if known is None or known[0] in self._by_id:
            known = self._next_checkpoint_id, self._next_physical_page_id
            self._next_checkpoint_id += 1
            self._next_physical_page_id += pages
        self._numbers[name] = known
        while len(self._numbers) > self.REMEMBERED:
            self._numbers.popitem(last=False)
        return known

    def lookup(self, identity: PrefixIdentityKey) -> ImmutablePrefixCheckpoint | None:
        """Exact identity lookup (returns None on any digest/mode/layout/schema mismatch)."""
        with self._lock:
            ckpt = self._by_identity.get(identity)
            if ckpt is None:
                # Track whether a same-token-hash checkpoint exists under another profile/mode.
                if any(k.token_prefix_hash == identity.token_prefix_hash for k in self._by_identity):
                    self._identity_rejections += 1
                self._misses += 1
                return None
            self._by_identity.move_to_end(identity)
            self._hits += 1
            return ckpt

    def acquire_lease(
        self,
        identity: PrefixIdentityKey,
        *,
        slot_id: int,
        generation: int = 0,
    ) -> PrefixLease | None:
        """Look up ``identity`` and acquire a refcounted lease atomically."""
        with self._lock:
            ckpt = self._by_identity.get(identity)
            if ckpt is None:
                if any(k.token_prefix_hash == identity.token_prefix_hash for k in self._by_identity):
                    self._identity_rejections += 1
                self._misses += 1
                return None
            self._by_identity.move_to_end(identity)
            self._hits += 1
            return self._acquire_lease_locked(ckpt, slot_id=slot_id, generation=generation)

    def acquire_lease_for_checkpoint(
        self,
        checkpoint: ImmutablePrefixCheckpoint,
        *,
        slot_id: int,
        generation: int = 0,
    ) -> PrefixLease:
        """Pin a known ``ImmutablePrefixCheckpoint`` with a new refcounted lease."""
        with self._lock:
            if checkpoint.checkpoint_id not in self._by_id:
                self._by_id[checkpoint.checkpoint_id] = checkpoint
                self._refcounts.setdefault(checkpoint.checkpoint_id, 0)
            return self._acquire_lease_locked(checkpoint, slot_id=slot_id, generation=generation)

    def _acquire_lease_locked(
        self,
        checkpoint: ImmutablePrefixCheckpoint,
        *,
        slot_id: int,
        generation: int,
    ) -> PrefixLease:
        lease_id = self._next_lease_id
        self._next_lease_id += 1
        ckpt_id = checkpoint.checkpoint_id
        self._refcounts[ckpt_id] = int(self._refcounts.get(ckpt_id, 0)) + 1
        self._active_leases[lease_id] = (ckpt_id, int(slot_id), int(generation))
        return PrefixLease(
            lease_id=lease_id,
            checkpoint=checkpoint,
            slot_id=int(slot_id),
            generation=int(generation),
            release_fn=self._release_lease,
        )

    def _release_lease(self, lease_id: int) -> bool:
        with self._lock:
            entry = self._active_leases.pop(lease_id, None)
            if entry is None:
                return False
            ckpt_id = entry[0]
            remaining = max(0, int(self._refcounts.get(ckpt_id, 0)) - 1)
            self._refcounts[ckpt_id] = remaining
            if remaining == 0:
                ckpt = self._by_id.get(ckpt_id)
                if ckpt is not None and self._by_identity.get(ckpt.identity) is not ckpt:
                    # Detached checkpoint whose last lease just exited.
                    self._by_id.pop(ckpt_id, None)
                    self._refcounts.pop(ckpt_id, None)
                else:
                    self._evict_if_over_budget_locked()
            return True

    def evict_unreferenced(self, *, target_bytes: int | None = None) -> int:
        """Evict LRU unreferenced checkpoints until ``total_bytes <= target_bytes`` (or all unreferenced)."""
        with self._lock:
            limit = 0 if target_bytes is None else max(0, int(target_bytes))
            return self._evict_to_limit_locked(limit)

    def _evict_if_over_budget_locked(self, *, exclude_checkpoint_id: int | None = None) -> int:
        if self.max_bytes is None or self._total_bytes <= self.max_bytes:
            return 0
        return self._evict_to_limit_locked(
            self.max_bytes,
            exclude_checkpoint_id=exclude_checkpoint_id,
        )

    def _evict_to_limit_locked(
        self,
        limit_bytes: int,
        *,
        exclude_checkpoint_id: int | None = None,
    ) -> int:
        freed = 0
        victims: list[PrefixIdentityKey] = []
        for identity, ckpt in self._by_identity.items():
            if self._total_bytes - freed <= limit_bytes:
                break
            if exclude_checkpoint_id is not None and ckpt.checkpoint_id == exclude_checkpoint_id:
                continue
            if self._refcounts.get(ckpt.checkpoint_id, 0) > 0:
                continue
            victims.append(identity)
            freed += ckpt.total_bytes
        for identity in victims:
            ckpt = self._by_identity.pop(identity, None)
            if ckpt is None:
                continue
            self._by_id.pop(ckpt.checkpoint_id, None)
            self._refcounts.pop(ckpt.checkpoint_id, None)
            self._total_bytes = max(0, self._total_bytes - ckpt.total_bytes)
            self._evictions += 1
        return freed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            pinned_bytes = sum(
                ckpt.total_bytes
                for ckpt in self._by_identity.values()
                if self._refcounts.get(ckpt.checkpoint_id, 0) > 0
            )
            return {
                "checkpoints": len(self._by_identity),
                "active_leases": len(self._active_leases),
                "total_bytes": int(self._total_bytes),
                "pinned_bytes": int(pinned_bytes),
                "max_bytes": self.max_bytes,
                "hits": int(self._hits),
                "misses": int(self._misses),
                "evictions": int(self._evictions),
                "identity_rejections": int(self._identity_rejections),
            }


# ------------------------------------------------ per-slot COW private tail


@dataclass
class _PrivatePage:
    page_index: int
    physical_page_id: int
    payload: Any
    token_count: int = 0
    copied_from_shared: bool = False


class CowSlotView:
    """Per-slot KV & recurrent view combining a read-only prefix lease with COW private tail pages."""

    def __init__(
        self,
        *,
        slot_id: int,
        generation: int,
        execution_profile_digest: str,
        bank_schema_version: int = BANK_SCHEMA_VERSION,
        compute_mode: ComputeMode = ComputeMode.LOSSLESS,
        kv_layout: KvLayout = KvLayout.TOKEN_MAJOR,
        page_size_tokens: int = 256,
        lease: PrefixLease | None = None,
        page_id_allocator: Callable[[], int] | None = None,
        initial_aux_state: Mapping[str, Any] | None = None,
    ) -> None:
        self.slot_id = int(slot_id)
        self.generation = int(generation)
        self.execution_profile_digest = str(execution_profile_digest).strip()
        self.bank_schema_version = int(bank_schema_version)
        self.compute_mode = parse_compute_mode(compute_mode)
        self.kv_layout = parse_kv_layout(kv_layout)
        self.page_size_tokens = max(1, int(page_size_tokens))
        self._alloc_page_id = page_id_allocator or self._default_page_id_alloc()
        self._lease: PrefixLease | None = None
        self._shared_pages: tuple[SharedPrefixPage, ...] = ()
        self._private_pages: dict[int, _PrivatePage] = {}
        self.aux_state: dict[str, Any] = {}
        self.committed_base_tokens: int = 0
        self.total_tokens: int = 0
        self.cow_copies_performed: int = 0
        self._undo_stack: list[tuple[int, dict[int, _PrivatePage], dict[str, Any]]] = []
        self._closed = False

        if lease is not None:
            self._attach_lease(lease)
        elif initial_aux_state is not None:
            cloned = _clone_mutable_payload(initial_aux_state)
            self.aux_state = dict(cloned) if isinstance(cloned, Mapping) else {}

    @staticmethod
    def _default_page_id_alloc() -> Callable[[], int]:
        counter = [1_000_000]

        def _next() -> int:
            counter[0] += 1
            return counter[0]

        return _next

    def _attach_lease(self, lease: PrefixLease) -> None:
        ident = lease.checkpoint.identity
        expected = (
            self.execution_profile_digest,
            self.bank_schema_version,
            self.compute_mode,
            self.kv_layout,
        )
        actual = ident.compatibility_tuple()
        if actual != expected:
            raise PrefixIdentityMismatchError(
                "refused to attach shared prefix checkpoint across mismatched execution profile: "
                f"slot={expected} checkpoint={actual}"
            )
        if lease.released:
            raise ValueError("cannot attach a released PrefixLease")
        self._lease = lease
        self._shared_pages = lease.checkpoint.pages
        self.page_size_tokens = lease.checkpoint.page_size_tokens
        self.committed_base_tokens = lease.checkpoint.prefix_tokens
        self.total_tokens = lease.checkpoint.prefix_tokens
        # Recurrent/GDN/conv/MTP state ALWAYS starts as an isolated private copy.
        self.aux_state = lease.checkpoint.clone_aux_state()

    @property
    def lease(self) -> PrefixLease | None:
        return self._lease

    @property
    def shared_page_count(self) -> int:
        return len(self._shared_pages)

    @property
    def private_page_count(self) -> int:
        return len(self._private_pages)

    @property
    def total_page_count(self) -> int:
        max_priv = max(self._private_pages.keys(), default=-1) + 1
        return max(len(self._shared_pages), max_priv)

    @property
    def private_bytes(self) -> int:
        return sum(_payload_nbytes(p.payload) for p in self._private_pages.values()) + _payload_nbytes(
            self.aux_state
        )

    def shared_page(self, page_index: int) -> SharedPrefixPage:
        """Return the underlying read-only ``SharedPrefixPage`` for ``page_index``."""
        return self._shared_pages[page_index]

    def is_private_page(self, page_index: int) -> bool:
        return int(page_index) in self._private_pages

    def read_page(self, page_index: int) -> Any:
        idx = int(page_index)
        if idx in self._private_pages:
            return self._private_pages[idx].payload
        if 0 <= idx < len(self._shared_pages):
            return self._shared_pages[idx].read()
        raise IndexError(f"page_index {idx} out of range (total_pages={self.total_page_count})")

    def ensure_writable_page(
        self,
        page_index: int,
        *,
        default_factory: Callable[[], Any] | None = None,
    ) -> Any:
        """Return a writable private payload for ``page_index``, performing COW if shared."""
        if self._closed:
            raise RuntimeError("CowSlotView is closed")
        idx = int(page_index)
        if idx < 0:
            raise ValueError(f"page_index must be >= 0, got {idx}")
        existing = self._private_pages.get(idx)
        if existing is not None:
            return existing.payload
        if idx < len(self._shared_pages):
            shared = self._shared_pages[idx]
            private_payload = shared.clone_mutable()
            self._private_pages[idx] = _PrivatePage(
                page_index=idx,
                physical_page_id=self._alloc_page_id(),
                payload=private_payload,
                token_count=shared.token_count,
                copied_from_shared=True,
            )
            self.cow_copies_performed += 1
            return private_payload
        new_payload = default_factory() if default_factory is not None else bytearray()
        self._private_pages[idx] = _PrivatePage(
            page_index=idx,
            physical_page_id=self._alloc_page_id(),
            payload=new_payload,
            token_count=0,
            copied_from_shared=False,
        )
        return new_payload

    def write_page(
        self,
        page_index: int,
        payload_or_mutator: Any,
        *,
        token_count: int | None = None,
    ) -> Any:
        """Write to ``page_index`` via COW isolation; shared prefix pages are never touched."""
        if self._closed:
            raise RuntimeError("CowSlotView is closed")
        idx = int(page_index)
        if callable(payload_or_mutator):
            buf = self.ensure_writable_page(idx)
            updated = payload_or_mutator(buf)
            if updated is not None:
                self._private_pages[idx].payload = updated
        else:
            copied = _clone_mutable_payload(payload_or_mutator)
            if idx in self._private_pages:
                self._private_pages[idx].payload = copied
            else:
                was_shared = idx < len(self._shared_pages)
                self._private_pages[idx] = _PrivatePage(
                    page_index=idx,
                    physical_page_id=self._alloc_page_id(),
                    payload=copied,
                    token_count=(
                        self._shared_pages[idx].token_count if was_shared else 0
                    ),
                    copied_from_shared=was_shared,
                )
                if was_shared:
                    self.cow_copies_performed += 1
        if token_count is not None:
            self._private_pages[idx].token_count = max(0, int(token_count))
        return self._private_pages[idx].payload

    def append_tail_tokens(
        self,
        token_count: int,
        *,
        page_factory: Callable[[int, int], Any] | None = None,
    ) -> list[int]:
        """Advance logical token length into private tail pages (COW boundary page if partial)."""
        if self._closed:
            raise RuntimeError("CowSlotView is closed")
        remaining = max(0, int(token_count))
        touched: list[int] = []
        while remaining > 0:
            page_idx = self.total_tokens // self.page_size_tokens
            offset_in_page = self.total_tokens % self.page_size_tokens
            space = self.page_size_tokens - offset_in_page
            add = min(remaining, space)
            if page_idx not in self._private_pages:
                if page_idx < len(self._shared_pages):
                    self.ensure_writable_page(page_idx)
                else:
                    default_payload = (
                        page_factory(page_idx, add)
                        if page_factory is not None
                        else bytearray(add)
                    )
                    self._private_pages[page_idx] = _PrivatePage(
                        page_index=page_idx,
                        physical_page_id=self._alloc_page_id(),
                        payload=default_payload,
                        token_count=0,
                        copied_from_shared=False,
                    )
            self._private_pages[page_idx].token_count = offset_in_page + add
            self.total_tokens += add
            remaining -= add
            if page_idx not in touched:
                touched.append(page_idx)
        return touched

    def snapshot_undo(self) -> int:
        """Capture a pre-round undo snapshot of private tail pages and recurrent aux state."""
        pages_copy = {
            idx: _PrivatePage(
                page_index=p.page_index,
                physical_page_id=p.physical_page_id,
                payload=_clone_mutable_payload(p.payload),
                token_count=p.token_count,
                copied_from_shared=p.copied_from_shared,
            )
            for idx, p in self._private_pages.items()
        }
        aux_copy = _clone_mutable_payload(self.aux_state)
        self._undo_stack.append((self.total_tokens, pages_copy, dict(aux_copy)))
        return len(self._undo_stack) - 1

    def rollback_undo(self) -> bool:
        """Restore the most recent pre-round private tail + aux snapshot."""
        if not self._undo_stack:
            return False
        tokens, pages_copy, aux_copy = self._undo_stack.pop()
        self.total_tokens = tokens
        self._private_pages = pages_copy
        self.aux_state = aux_copy
        return True

    def page_table(self) -> tuple[int, ...]:
        """Physical page ID table for C2 ``RoundSlotInput`` (shared IDs + private COW IDs)."""
        count = self.total_page_count
        table: list[int] = []
        for idx in range(count):
            priv = self._private_pages.get(idx)
            if priv is not None:
                table.append(priv.physical_page_id)
            elif idx < len(self._shared_pages):
                table.append(self._shared_pages[idx].physical_page_id)
            else:
                table.append(0)
        return tuple(table)

    def verify_shared_integrity(self) -> bool:
        """Verify that the leased shared prefix checkpoint is still bit-identical."""
        if self._lease is None:
            return True
        return self._lease.checkpoint.verify_integrity()

    def promote_to_checkpoint(
        self,
        store: CowPrefixStore,
        *,
        token_ids: Sequence[int],
        media_fingerprints: Sequence[str] = (),
        visibility_epoch: int = 0,
    ) -> ImmutablePrefixCheckpoint:
        """Seal this slot's committed pages into a new immutable shared prefix checkpoint."""
        identity = PrefixIdentityKey(
            token_prefix_hash=compute_token_prefix_hash(
                token_ids,
                media_fingerprints=media_fingerprints,
            ),
            execution_profile_digest=self.execution_profile_digest,
            bank_schema_version=self.bank_schema_version,
            compute_mode=self.compute_mode,
            kv_layout=self.kv_layout,
            prefix_tokens=len(token_ids),
        )
        n_pages = (len(token_ids) + self.page_size_tokens - 1) // self.page_size_tokens if token_ids else 0
        payloads = [self.read_page(idx) for idx in range(n_pages)]
        return store.publish(
            identity,
            payloads,
            page_size_tokens=self.page_size_tokens,
            aux_snapshot=self.aux_state,
            visibility_epoch=visibility_epoch,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shared_pages = ()
        self._private_pages.clear()
        self.aux_state.clear()
        self._undo_stack.clear()
        if self._lease is not None:
            self._lease.release()
            self._lease = None


__all__ = [
    "CowPrefixStore",
    "CowSlotView",
    "ImmutablePrefixCheckpoint",
    "PrefixIdentityKey",
    "PrefixIdentityMismatchError",
    "PrefixLease",
    "ReadOnlyPrefixPageError",
    "SharedPrefixPage",
    "compute_token_prefix_hash",
    "payload_digest",
]
