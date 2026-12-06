"""Frequency-split mixed-precision vocabulary head and embedding modules.

Partitions a large vocabulary (for example 248,320 tokens) into two contiguous
packed bands via a deterministic ``uint32`` permutation:

- **Hot band** (default top 5% = 12,416 rows): 8-bit affine ``g=64``,
  optionally rotated along the hidden axis with normalized H128.
- **Cold band** (remaining 95% = 235,904 rows): 4-bit affine ``g=64``,
  optionally rotated along the hidden axis with normalized H32.

For ``vocab_size=248,320, hidden_size=2048, g=64`` (BF16 scales/biases), this
cuts each table from ``540.34 MB`` (uniform 8-bit) to ``300.77 MB`` including
both ``row_positions`` and ``inv_row_positions`` maps (``298.78 MB`` weight
payload, ``-44.3%`` total / ``-44.7%`` payload RAM and ``lm_head`` bandwidth).

Permutation convention:
- ``row_positions[token_id] = packed_slot`` in ``[0, vocab_size)``.
  Slots ``[0, hot_count)`` index ``hot_weight``; slots ``[hot_count, V)``
  index ``cold_weight`` at offset ``packed_slot - hot_count``.
- ``inv_row_positions[packed_slot] = token_id`` (exact inverse permutation).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mtplx.kernels.hc_prefill import device_threadgroup_cap
from mtplx.quant_hadamard import (
    M1_THREADGROUP_LIMIT,
    SUPPORTED_BLOCK_SIZES,
    SUPPORTED_QUANT_BITS,
    SUPPORTED_SIGN_MODES,
    affine_wls_quantize,
    fwht_block,
    inverse_sign_mode,
    make_incoherence_signs,
    rotate_diagonal_imatrix,
)

DEFAULT_VOCAB_SIZE = 248_320
DEFAULT_HIDDEN_SIZE = 2048
DEFAULT_HOT_COUNT = 12_416  # exactly 5.0% of 248,320
DEFAULT_GROUP_SIZE = 64
DEFAULT_PI_SESSIONS_DIR = Path.home() / ".pi" / "agent" / "sessions"
_MAX_MERGE_THREADGROUP = 256

_DTYPE_MAP: dict[str, mx.Dtype] = {
    "bfloat16": mx.bfloat16,
    "bf16": mx.bfloat16,
    "float16": mx.float16,
    "fp16": mx.float16,
    "f16": mx.float16,
    "float32": mx.float32,
    "fp32": mx.float32,
    "f32": mx.float32,
    "int8": mx.int8,
    "i8": mx.int8,
}

_DTYPE_ITEMSIZE: dict[str, int] = {
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "f16": 2,
    "float32": 4,
    "fp32": 4,
    "f32": 4,
    "int8": 1,
    "i8": 1,
}

_FALLBACK_CALIB_TEXTS: tuple[str, ...] = (
    """def binary_search(items: list[int], target: int) -> int:
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
""",
    """{"status": "ok", "count": 42, "items": [{"id": 1, "name": "alpha", "enabled": true}]}
SELECT id, region, SUM(amount_cents) AS total FROM orders WHERE status = 'paid' GROUP BY 1, 2;
""",
    """The server listens on localhost, reads JSON requests over HTTP, validates input parameters,
executes the requested tool call, and streams UTF-8 text chunks back to the client.
""",
)


def _resolve_dtype(name: str | mx.Dtype) -> mx.Dtype:
    if isinstance(name, mx.Dtype):
        return name
    key = str(name).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {name!r}")
    return _DTYPE_MAP[key]


def _canonical_dtype_name(dtype: str | mx.Dtype) -> str:
    resolved = _resolve_dtype(dtype)
    if resolved == mx.bfloat16:
        return "bfloat16"
    if resolved == mx.float16:
        return "float16"
    if resolved == mx.float32:
        return "float32"
    if resolved == mx.int8:
        return "int8"
    raise ValueError(f"Unsupported dtype {dtype!r}")


def _affine_row_bytes(hidden_size: int, bits: int, group_size: int, scale_itemsize: int) -> int:
    weight_bytes = (hidden_size * bits) // 8
    meta_bytes = 2 * (hidden_size // group_size) * scale_itemsize
    return weight_bytes + meta_bytes


@dataclass(frozen=True)
class SplitPrecisionVocabSpec:
    """Configuration for a frequency-split mixed-precision vocabulary table."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    hot_count: int = DEFAULT_HOT_COUNT
    hot_bits: int = 8
    cold_bits: int = 4
    hot_group_size: int = DEFAULT_GROUP_SIZE
    cold_group_size: int = DEFAULT_GROUP_SIZE
    hot_block_size: int = 128
    cold_block_size: int = 32
    sign_mode: str = "sandwich"
    scale_dtype: str = "bfloat16"
    signs_dtype: str = "int8"
    seed: int = 4042

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if not (0 <= self.hot_count <= self.vocab_size):
            raise ValueError(
                f"hot_count={self.hot_count} must lie in [0, vocab_size={self.vocab_size}]"
            )
        for label, bits, gs, bs in (
            ("hot", self.hot_bits, self.hot_group_size, self.hot_block_size),
            ("cold", self.cold_bits, self.cold_group_size, self.cold_block_size),
        ):
            if bits not in SUPPORTED_QUANT_BITS:
                raise ValueError(f"Unsupported {label}_bits={bits}")
            if gs <= 0 or self.hidden_size % gs != 0:
                raise ValueError(
                    f"hidden_size={self.hidden_size} must be divisible by {label}_group_size={gs}"
                )
            if (self.hidden_size * bits) % 32 != 0:
                raise ValueError(
                    f"hidden_size={self.hidden_size} x {label}_bits={bits} must pack into uint32"
                )
            if bs != 0:
                if bs not in SUPPORTED_BLOCK_SIZES:
                    raise ValueError(
                        f"Unsupported {label}_block_size={bs}; expected 0 or {SUPPORTED_BLOCK_SIZES}"
                    )
                if self.hidden_size % bs != 0:
                    raise ValueError(
                        f"hidden_size={self.hidden_size} must be divisible by {label}_block_size={bs}"
                    )
        if self.sign_mode not in SUPPORTED_SIGN_MODES:
            raise ValueError(f"Unsupported sign_mode={self.sign_mode!r}")
        _resolve_dtype(self.scale_dtype)
        _resolve_dtype(self.signs_dtype)

    @property
    def cold_count(self) -> int:
        return self.vocab_size - self.hot_count

    @property
    def hot_fraction(self) -> float:
        return self.hot_count / float(self.vocab_size)

    @property
    def scale_mx_dtype(self) -> mx.Dtype:
        return _resolve_dtype(self.scale_dtype)

    @property
    def signs_mx_dtype(self) -> mx.Dtype:
        return _resolve_dtype(self.signs_dtype)

    @property
    def scale_itemsize(self) -> int:
        return _DTYPE_ITEMSIZE[str(self.scale_dtype).strip().lower()]

    @property
    def signs_itemsize(self) -> int:
        return _DTYPE_ITEMSIZE[str(self.signs_dtype).strip().lower()]

    def byte_budget(self, *, include_inv_positions: bool = True) -> dict[str, Any]:
        """Exact byte counts and savings vs uniform 8-bit / 4-bit affine tables."""
        s_sz = self.scale_itemsize
        hot_row = _affine_row_bytes(self.hidden_size, self.hot_bits, self.hot_group_size, s_sz)
        cold_row = _affine_row_bytes(self.hidden_size, self.cold_bits, self.cold_group_size, s_sz)
        hot_bytes = self.hot_count * hot_row
        cold_bytes = self.cold_count * cold_row
        payload_bytes = hot_bytes + cold_bytes
        row_pos_bytes = self.vocab_size * 4
        inv_pos_bytes = (self.vocab_size * 4) if include_inv_positions else 0
        signs_bytes = 0
        if self.hot_count > 0 and self.hot_block_size > 0:
            signs_bytes += self.hidden_size * self.signs_itemsize
        if self.cold_count > 0 and self.cold_block_size > 0:
            signs_bytes += self.hidden_size * self.signs_itemsize
        total_bytes = payload_bytes + row_pos_bytes + inv_pos_bytes + signs_bytes

        u8_row = _affine_row_bytes(self.hidden_size, 8, self.hot_group_size, s_sz)
        u4_row = _affine_row_bytes(self.hidden_size, 4, self.cold_group_size, s_sz)
        u8_bytes = self.vocab_size * u8_row
        u4_bytes = self.vocab_size * u4_row
        saved_total = u8_bytes - total_bytes
        saved_payload = u8_bytes - payload_bytes
        return {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "hot_count": self.hot_count,
            "cold_count": self.cold_count,
            "hot_row_bytes": hot_row,
            "cold_row_bytes": cold_row,
            "hot_bytes": hot_bytes,
            "cold_bytes": cold_bytes,
            "weight_payload_bytes": payload_bytes,
            "row_positions_bytes": row_pos_bytes,
            "inv_row_positions_bytes": inv_pos_bytes,
            "signs_bytes": signs_bytes,
            "total_bytes": total_bytes,
            "uniform_8bit_bytes": u8_bytes,
            "uniform_4bit_bytes": u4_bytes,
            "saved_vs_uniform_8bit_bytes": saved_total,
            "saved_vs_uniform_8bit_pct": (100.0 * saved_total / u8_bytes) if u8_bytes else 0.0,
            "payload_saved_vs_uniform_8bit_bytes": saved_payload,
            "payload_saved_vs_uniform_8bit_pct": (
                (100.0 * saved_payload / u8_bytes) if u8_bytes else 0.0
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["cold_count"] = self.cold_count
        payload["scale_dtype"] = _canonical_dtype_name(self.scale_dtype)
        payload["signs_dtype"] = _canonical_dtype_name(self.signs_dtype)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SplitPrecisionVocabSpec":
        allowed = {
            "vocab_size",
            "hidden_size",
            "hot_count",
            "hot_bits",
            "cold_bits",
            "hot_group_size",
            "cold_group_size",
            "hot_block_size",
            "cold_block_size",
            "sign_mode",
            "scale_dtype",
            "signs_dtype",
            "seed",
        }
        filtered = {k: data[k] for k in allowed if k in data}
        return cls(**filtered)


@dataclass
class TokenFrequencyRanking:
    """Deterministic frequency-based vocabulary permutation."""

    vocab_size: int
    hot_count: int
    row_positions: np.ndarray
    inv_row_positions: np.ndarray
    total_tokens_counted: int
    unique_tokens_seen: int
    hot_token_coverage: float
    sources_used: int
    method: str

    @property
    def hot_token_ids(self) -> np.ndarray:
        return self.inv_row_positions[: self.hot_count]

    @property
    def cold_token_ids(self) -> np.ndarray:
        return self.inv_row_positions[self.hot_count :]

    def to_spec(
        self,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        **kwargs: Any,
    ) -> SplitPrecisionVocabSpec:
        return SplitPrecisionVocabSpec(
            vocab_size=self.vocab_size,
            hidden_size=hidden_size,
            hot_count=self.hot_count,
            **kwargs,
        )

    def save_npz(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "vocab_size": int(self.vocab_size),
                "hot_count": int(self.hot_count),
                "total_tokens_counted": int(self.total_tokens_counted),
                "unique_tokens_seen": int(self.unique_tokens_seen),
                "hot_token_coverage": float(self.hot_token_coverage),
                "sources_used": int(self.sources_used),
                "method": str(self.method),
            }
        )
        np.savez(
            out,
            row_positions=self.row_positions.astype(np.uint32, copy=False),
            inv_row_positions=self.inv_row_positions.astype(np.uint32, copy=False),
            meta_json=np.array(meta),
        )
        return out

    @classmethod
    def load_npz(
        cls,
        path: Path | str,
        *,
        hot_count: int | None = None,
    ) -> "TokenFrequencyRanking":
        with np.load(Path(path), allow_pickle=False) as data:
            row_pos = np.asarray(data["row_positions"], dtype=np.uint32)
            inv_pos = np.asarray(data["inv_row_positions"], dtype=np.uint32)
            meta = json.loads(str(data["meta_json"])) if "meta_json" in data else {}
        vocab_size = int(meta.get("vocab_size", row_pos.shape[0]))
        eff_hot = int(meta.get("hot_count", DEFAULT_HOT_COUNT) if hot_count is None else hot_count)
        validate_permutation(row_pos, inv_pos, vocab_size)
        return cls(
            vocab_size=vocab_size,
            hot_count=eff_hot,
            row_positions=row_pos,
            inv_row_positions=inv_pos,
            total_tokens_counted=int(meta.get("total_tokens_counted", 0)),
            unique_tokens_seen=int(meta.get("unique_tokens_seen", 0)),
            hot_token_coverage=float(meta.get("hot_token_coverage", 0.0)),
            sources_used=int(meta.get("sources_used", 0)),
            method=str(meta.get("method", "loaded_npz")),
        )


def invert_permutation(perm: np.ndarray) -> np.ndarray:
    """Compute exact inverse permutation ``inv[perm[i]] = i`` as ``uint32``."""
    p = np.asarray(perm, dtype=np.uint32)
    if p.ndim != 1:
        raise ValueError(f"Expected 1D permutation, got shape {p.shape}")
    inv = np.empty_like(p)
    inv[p] = np.arange(p.shape[0], dtype=np.uint32)
    return inv


def validate_permutation(
    row_positions: np.ndarray | mx.array,
    inv_row_positions: np.ndarray | mx.array,
    vocab_size: int,
) -> None:
    """Fail-closed check that ``row_positions`` and ``inv_row_positions`` are bijective."""
    rp = np.asarray(row_positions, dtype=np.int64)
    ip = np.asarray(inv_row_positions, dtype=np.int64)
    if rp.shape != (vocab_size,) or ip.shape != (vocab_size,):
        raise ValueError(
            f"Permutation shape mismatch: got {rp.shape} / {ip.shape}, expected ({vocab_size},)"
        )
    if int(rp.min()) < 0 or int(rp.max()) >= vocab_size:
        raise ValueError("row_positions contains out-of-range slot index")
    if int(ip.min()) < 0 or int(ip.max()) >= vocab_size:
        raise ValueError("inv_row_positions contains out-of-range token id")
    ident = np.arange(vocab_size, dtype=np.int64)
    if not np.array_equal(rp[ip], ident) or not np.array_equal(ip[rp], ident):
        raise ValueError("row_positions and inv_row_positions are not exact inverses")


def _extract_pi_jsonl_texts(path: Path, max_bytes: int) -> list[str]:
    """Extract text, thinking, and tool-call strings from a Pi session JSONL."""
    texts: list[str] = []
    consumed = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if consumed >= max_bytes:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                rec_type = obj.get("type")
                if rec_type == "message":
                    msg = obj.get("message")
                    if not isinstance(msg, dict):
                        continue
                    content = msg.get("content")
                    if isinstance(content, str):
                        texts.append(content)
                        consumed += len(content)
                    elif isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            btype = block.get("type")
                            if btype == "text" and isinstance(block.get("text"), str):
                                t = block["text"]
                                texts.append(t)
                                consumed += len(t)
                            elif btype == "thinking" and isinstance(block.get("thinking"), str):
                                t = block["thinking"]
                                texts.append(t)
                                consumed += len(t)
                            elif btype == "toolCall":
                                name = block.get("name")
                                args = block.get("arguments")
                                chunk = ""
                                if isinstance(name, str):
                                    chunk += name + " "
                                if isinstance(args, str):
                                    chunk += args
                                elif isinstance(args, (dict, list)):
                                    chunk += json.dumps(args, ensure_ascii=False)
                                if chunk:
                                    texts.append(chunk)
                                    consumed += len(chunk)
                elif rec_type == "compaction" and isinstance(obj.get("summary"), str):
                    s = obj["summary"]
                    texts.append(s)
                    consumed += len(s)
    except OSError:
        return texts
    return texts


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    try:
        enc = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tokenizer.encode(text)
    if hasattr(enc, "ids"):
        return [int(i) for i in enc.ids]
    return [int(i) for i in enc]


def _accumulate_ids(counts: np.ndarray, ids: Sequence[int] | np.ndarray, vocab_size: int) -> int:
    arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return 0
    valid = arr[(arr >= 0) & (arr < vocab_size)]
    if valid.size == 0:
        return 0
    np.add.at(counts, valid, 1)
    return int(valid.size)


def _discover_trace_files(
    trace_paths: Sequence[Path | str] | Path | str | None,
    *,
    max_files: int,
    exclude_substrings: tuple[str, ...],
) -> list[Path]:
    if trace_paths is None:
        roots = [DEFAULT_PI_SESSIONS_DIR] if DEFAULT_PI_SESSIONS_DIR.is_dir() else []
    elif isinstance(trace_paths, (Path, str)):
        roots = [Path(trace_paths)]
    else:
        roots = [Path(p) for p in trace_paths]

    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            s = str(root)
            if not any(ex and ex in s for ex in exclude_substrings):
                found.append(root)
        elif root.is_dir():
            candidates = sorted(
                (p for p in root.rglob("*") if p.is_file() and p.suffix in (".jsonl", ".txt", ".md")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in candidates:
                s = str(p)
                if any(ex and ex in s for ex in exclude_substrings):
                    continue
                found.append(p)
                if len(found) >= max_files:
                    break
        if len(found) >= max_files:
            break
    return found[:max_files]


def build_token_frequency_ranking(
    tokenizer_or_traces: Any,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    hot_count: int = DEFAULT_HOT_COUNT,
    *,
    trace_paths: Sequence[Path | str] | Path | str | None = None,
    extra_texts: Iterable[str] | None = None,
    max_files: int = 200,
    max_text_bytes: int = 8_000_000,
    exclude_substrings: tuple[str, ...] = ("kld_stage3b",),
    pin_token_ids: Iterable[int] | None = None,
) -> TokenFrequencyRanking:
    """Build a deterministic frequency ranking over ``[0, vocab_size)``.

    Accepts any of:
    - a tokenizer object exposing ``.encode(text)`` (scans local Pi session
      JSONLs under ``trace_paths`` or ``~/.pi/agent/sessions``, excluding any
      path matching ``exclude_substrings`` so eval suites stay leak-free, plus
      ``extra_texts`` and a built-in coding/prose fallback),
    - a ``Mapping[int, int]`` of explicit token counts,
    - a pre-tokenized iterable of token-ID sequences,
    - a ``Path`` to a saved ``.npz`` ranking, or
    - ``None`` (canonical ascending token-ID fallback).

    Unseen token IDs always break ties strictly by ascending canonical token ID
    (matching BPE merge frequency order).
    """
    v = int(vocab_size)
    k = int(hot_count)
    if v <= 0 or not (0 <= k <= v):
        raise ValueError(f"Invalid vocab_size={v}, hot_count={k}")

    if isinstance(tokenizer_or_traces, (Path, str)):
        p = Path(tokenizer_or_traces)
        if p.suffix == ".npz":
            loaded = TokenFrequencyRanking.load_npz(p, hot_count=k)
            if loaded.vocab_size != v:
                raise ValueError(f"{p} vocab_size={loaded.vocab_size} != expected {v}")
            return loaded
        raise ValueError(
            f"Pass a tokenizer object with trace_paths={p!r}, or an .npz ranking file"
        )

    counts = np.zeros(v, dtype=np.int64)
    total_counted = 0
    sources_used = 0
    method = "canonical_fallback"

    if tokenizer_or_traces is None:
        method = "canonical_fallback"
    elif isinstance(tokenizer_or_traces, Mapping):
        for tid, cnt in tokenizer_or_traces.items():
            ti = int(tid)
            ci = int(cnt)
            if 0 <= ti < v and ci > 0:
                counts[ti] += ci
                total_counted += ci
        sources_used = 1 if total_counted > 0 else 0
        method = "explicit_counts"
    elif callable(getattr(tokenizer_or_traces, "encode", None)):
        tok = tokenizer_or_traces
        remaining = max(0, int(max_text_bytes))
        files = _discover_trace_files(
            trace_paths,
            max_files=max_files,
            exclude_substrings=exclude_substrings,
        )
        for fpath in files:
            if remaining <= 0:
                break
            if fpath.suffix == ".jsonl":
                chunks = _extract_pi_jsonl_texts(fpath, remaining)
            else:
                try:
                    raw = fpath.read_text(encoding="utf-8", errors="replace")[:remaining]
                    chunks = [raw] if raw else []
                except OSError:
                    chunks = []
            file_toks = 0
            for chunk in chunks:
                if remaining <= 0:
                    break
                piece = chunk[:remaining]
                remaining -= len(piece)
                file_toks += _accumulate_ids(counts, _encode_text(tok, piece), v)
            if file_toks > 0:
                total_counted += file_toks
                sources_used += 1

        if extra_texts is not None:
            for text in extra_texts:
                if not text:
                    continue
                added = _accumulate_ids(counts, _encode_text(tok, text), v)
                if added > 0:
                    total_counted += added
                    sources_used += 1

        if total_counted == 0:
            for text in _FALLBACK_CALIB_TEXTS:
                total_counted += _accumulate_ids(counts, _encode_text(tok, text), v)
            method = "tokenizer_builtin_fallback"
        else:
            method = "tokenizer_traces"
    elif isinstance(tokenizer_or_traces, Iterable):
        for seq in tokenizer_or_traces:
            if isinstance(seq, (int, np.integer)):
                ti = int(seq)
                if 0 <= ti < v:
                    counts[ti] += 1
                    total_counted += 1
            else:
                added = _accumulate_ids(counts, seq, v)
                if added > 0:
                    total_counted += added
                    sources_used += 1
        if total_counted > 0 and sources_used == 0:
            sources_used = 1
        method = "token_sequences" if total_counted > 0 else "canonical_fallback"
    else:
        raise TypeError(f"Unsupported tokenizer_or_traces type: {type(tokenizer_or_traces)!r}")

    sort_weights = counts.copy()
    if pin_token_ids is not None:
        pin_val = int(sort_weights.max()) + 1
        for tid in pin_token_ids:
            ti = int(tid)
            if 0 <= ti < v:
                sort_weights[ti] = max(int(sort_weights[ti]), pin_val)

    token_ids = np.arange(v, dtype=np.int64)
    # Primary key: -sort_weights (descending); secondary key: canonical token_id (ascending).
    order = np.lexsort((token_ids, -sort_weights)).astype(np.uint32)
    row_positions = invert_permutation(order)

    unique_seen = int(np.count_nonzero(counts))
    hot_hits = int(counts[order[:k]].sum()) if k > 0 else 0
    coverage = (hot_hits / float(total_counted)) if total_counted > 0 else 0.0

    return TokenFrequencyRanking(
        vocab_size=v,
        hot_count=k,
        row_positions=row_positions,
        inv_row_positions=order,
        total_tokens_counted=total_counted,
        unique_tokens_seen=unique_seen,
        hot_token_coverage=coverage,
        sources_used=sources_used,
        method=method,
    )


@lru_cache(maxsize=None)
def _split_vocab_merge_kernel():
    """Single-dispatch Metal gather-merge removing concat + take DRAM traffic."""
    source = """
        uint col = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint num_rows = meta[0];
        uint vocab_size = meta[1];
        if (row >= num_rows || col >= vocab_size) {
            return;
        }
        uint hot_count = meta[2];
        uint cold_count = meta[3];
        uint pos = row_positions[col];
        T val = (pos < hot_count)
            ? y_hot[size_t(row) * size_t(hot_count) + size_t(pos)]
            : y_cold[size_t(row) * size_t(cold_count) + size_t(pos - hot_count)];
        out[size_t(row) * size_t(vocab_size) + size_t(col)] = val;
    """
    return mx.fast.metal_kernel(
        name="mtplx_split_vocab_merge",
        input_names=["y_hot", "y_cold", "row_positions", "meta"],
        output_names=["out"],
        header="using namespace metal;\n",
        source=source,
        ensure_row_contiguous=True,
    )


def merge_split_logits(
    y_hot: mx.array,
    y_cold: mx.array,
    row_positions: mx.array,
    *,
    use_metal: bool = True,
) -> mx.array:
    """Un-permute ``(y_hot, y_cold)`` back into canonical token-ID order."""
    hot_count = int(y_hot.shape[-1])
    cold_count = int(y_cold.shape[-1])
    vocab_size = hot_count + cold_count
    lead = y_hot.shape[:-1]
    if hot_count == 0:
        return mx.take(y_cold, row_positions, axis=-1)
    if cold_count == 0:
        return mx.take(y_hot, row_positions, axis=-1)

    can_metal = (
        use_metal
        and mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and y_hot.dtype == y_cold.dtype
        and y_hot.dtype in (mx.float32, mx.float16, mx.bfloat16)
        and y_hot.size > 0
    )
    if not can_metal:
        combined = mx.concatenate([y_hot, y_cold], axis=-1)
        return mx.take(combined, row_positions, axis=-1)

    num_rows = int(y_hot.size) // hot_count
    hw_cap = min(M1_THREADGROUP_LIMIT, _MAX_MERGE_THREADGROUP, int(device_threadgroup_cap()))
    tg_x = max(32, (hw_cap // 32) * 32)
    grid_x = ((vocab_size + tg_x - 1) // tg_x) * tg_x
    meta = mx.array([num_rows, vocab_size, hot_count, cold_count], dtype=mx.uint32)
    kernel = _split_vocab_merge_kernel()
    (out,) = kernel(
        inputs=[
            y_hot.reshape(num_rows, hot_count),
            y_cold.reshape(num_rows, cold_count),
            row_positions.astype(mx.uint32),
            meta,
        ],
        template=[("T", y_hot.dtype)],
        grid=(grid_x, num_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(num_rows, vocab_size)],
        output_dtypes=[y_hot.dtype],
    )
    return out.reshape(*lead, vocab_size)


def _quantize_band_chunked(
    weight: mx.array,
    row_indices: np.ndarray,
    *,
    bits: int,
    group_size: int,
    block_size: int,
    sign_mode: str,
    scale_dtype: mx.Dtype,
    signs_dtype: mx.Dtype,
    seed: str,
    imatrix: mx.array | None,
    als_iters: int,
    row_chunk: int,
    use_metal_fwht: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
    hidden_size = int(weight.shape[1])
    packed_cols = (hidden_size * bits) // 32
    groups = hidden_size // group_size
    n_rows = int(row_indices.shape[0])
    if n_rows == 0:
        return (
            mx.zeros((0, packed_cols), dtype=mx.uint32),
            mx.zeros((0, groups), dtype=scale_dtype),
            mx.zeros((0, groups), dtype=scale_dtype),
            None,
        )

    signs: mx.array | None = None
    eff_imatrix = imatrix
    if block_size > 0:
        signs = make_incoherence_signs(hidden_size, seed=seed, dtype=signs_dtype)
        if imatrix is not None:
            eff_imatrix = rotate_diagonal_imatrix(imatrix, block_size)

    parts_q: list[mx.array] = []
    parts_s: list[mx.array] = []
    parts_b: list[mx.array] = []
    step = max(1, int(row_chunk))
    for start in range(0, n_rows, step):
        end = min(start + step, n_rows)
        idx_mx = mx.array(row_indices[start:end], dtype=mx.uint32)
        chunk = weight[idx_mx]
        if block_size > 0:
            chunk_in = fwht_block(
                chunk.astype(mx.float32),
                block_size,
                signs,
                sign_mode=sign_mode,
                use_metal=use_metal_fwht,
            )
        else:
            chunk_in = chunk
        q, s, b = affine_wls_quantize(
            chunk_in,
            bits=bits,
            group_size=group_size,
            imatrix=eff_imatrix,
            als_iters=als_iters,
            scale_dtype=scale_dtype,
        )
        mx.eval(q, s, b)
        parts_q.append(q)
        parts_s.append(s)
        parts_b.append(b)
        if n_rows > step:
            mx.clear_cache()

    if len(parts_q) == 1:
        return parts_q[0], parts_s[0], parts_b[0], signs
    return (
        mx.concatenate(parts_q, axis=0),
        mx.concatenate(parts_s, axis=0),
        mx.concatenate(parts_b, axis=0),
        signs,
    )


def _qmm_subset_exact(
    x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    rows: np.ndarray,
    *,
    band_size: int,
    group_size: int,
    bits: int,
) -> mx.array:
    """Run ``mx.quantized_matmul`` on selected rows matching full-band kernel tiling."""
    n = int(rows.shape[0])
    if n == 0:
        return mx.zeros((int(x_2d.shape[0]), 0), dtype=x_2d.dtype)
    # Pad odd subset counts to a multiple of 8 when the full band is a multiple
    # of 8 so MLX selects the identical 8-row qmv_fast kernel (bit-exact in fp32).
    pad = (8 - (n % 8)) % 8 if (band_size % 8 == 0) else 0
    if pad:
        padded = np.concatenate([rows, np.full((pad,), rows[0], dtype=np.uint32)])
        idx_mx = mx.array(padded, dtype=mx.uint32)
        out = mx.quantized_matmul(
            x_2d,
            w[idx_mx],
            scales[idx_mx],
            biases[idx_mx],
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="affine",
        )
        return out[:, :n]
    idx_mx = mx.array(rows, dtype=mx.uint32)
    return mx.quantized_matmul(
        x_2d,
        w[idx_mx],
        scales[idx_mx],
        biases[idx_mx],
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )


class SplitPrecisionLMHead(nn.Module):
    """Mixed-precision frequency-split language-model output projection.

    Intentionally omits ``to_quantized`` so ``mlx_lm`` / ``nn.quantize`` passes
    skip it cleanly during checkpoint load.
    """

    def __init__(
        self,
        spec: SplitPrecisionVocabSpec,
        *,
        use_metal_merge: bool = True,
        use_metal_fwht: bool = True,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.use_metal_merge = bool(use_metal_merge)
        self.use_metal_fwht = bool(use_metal_fwht)

        s_dt = spec.scale_mx_dtype
        h_cols = (spec.hidden_size * spec.hot_bits) // 32
        c_cols = (spec.hidden_size * spec.cold_bits) // 32
        h_grp = spec.hidden_size // spec.hot_group_size
        c_grp = spec.hidden_size // spec.cold_group_size

        self.hot_weight = mx.zeros((spec.hot_count, h_cols), dtype=mx.uint32)
        self.hot_scales = mx.zeros((spec.hot_count, h_grp), dtype=s_dt)
        self.hot_biases = mx.zeros((spec.hot_count, h_grp), dtype=s_dt)

        self.cold_weight = mx.zeros((spec.cold_count, c_cols), dtype=mx.uint32)
        self.cold_scales = mx.zeros((spec.cold_count, c_grp), dtype=s_dt)
        self.cold_biases = mx.zeros((spec.cold_count, c_grp), dtype=s_dt)

        ident = mx.arange(spec.vocab_size, dtype=mx.uint32)
        self.row_positions = ident
        self.inv_row_positions = ident

        if spec.hot_count > 0 and spec.hot_block_size > 0:
            self.hot_signs = mx.ones((spec.hidden_size,), dtype=spec.signs_mx_dtype)
        if spec.cold_count > 0 and spec.cold_block_size > 0:
            self.cold_signs = mx.ones((spec.hidden_size,), dtype=spec.signs_mx_dtype)

    @classmethod
    def from_weight(
        cls,
        weight: mx.array,
        spec: SplitPrecisionVocabSpec,
        row_positions: mx.array | np.ndarray,
        inv_row_positions: mx.array | np.ndarray | None = None,
        *,
        imatrix: mx.array | None = None,
        als_iters: int = 3,
        row_chunk: int = 16_384,
        seed_prefix: str = "lm_head",
        use_metal_merge: bool = True,
        use_metal_fwht: bool = True,
    ) -> "SplitPrecisionLMHead":
        if tuple(weight.shape) != (spec.vocab_size, spec.hidden_size):
            raise ValueError(
                f"Expected weight shape {(spec.vocab_size, spec.hidden_size)}, got {tuple(weight.shape)}"
            )
        rp_np = np.asarray(row_positions, dtype=np.uint32)
        ip_np = (
            invert_permutation(rp_np)
            if inv_row_positions is None
            else np.asarray(inv_row_positions, dtype=np.uint32)
        )
        validate_permutation(rp_np, ip_np, spec.vocab_size)

        hot_ids = ip_np[: spec.hot_count]
        cold_ids = ip_np[spec.hot_count :]

        hq, hs, hb, h_signs = _quantize_band_chunked(
            weight,
            hot_ids,
            bits=spec.hot_bits,
            group_size=spec.hot_group_size,
            block_size=spec.hot_block_size,
            sign_mode=spec.sign_mode,
            scale_dtype=spec.scale_mx_dtype,
            signs_dtype=spec.signs_mx_dtype,
            seed=f"{seed_prefix}:hot:{spec.seed}",
            imatrix=imatrix,
            als_iters=als_iters,
            row_chunk=row_chunk,
            use_metal_fwht=use_metal_fwht,
        )
        cq, cs, cb, c_signs = _quantize_band_chunked(
            weight,
            cold_ids,
            bits=spec.cold_bits,
            group_size=spec.cold_group_size,
            block_size=spec.cold_block_size,
            sign_mode=spec.sign_mode,
            scale_dtype=spec.scale_mx_dtype,
            signs_dtype=spec.signs_mx_dtype,
            seed=f"{seed_prefix}:cold:{spec.seed}",
            imatrix=imatrix,
            als_iters=als_iters,
            row_chunk=row_chunk,
            use_metal_fwht=use_metal_fwht,
        )

        mod = cls(
            spec,
            use_metal_merge=use_metal_merge,
            use_metal_fwht=use_metal_fwht,
        )
        mod.hot_weight, mod.hot_scales, mod.hot_biases = hq, hs, hb
        mod.cold_weight, mod.cold_scales, mod.cold_biases = cq, cs, cb
        mod.row_positions = mx.array(rp_np, dtype=mx.uint32)
        mod.inv_row_positions = mx.array(ip_np, dtype=mx.uint32)
        if h_signs is not None:
            mod.hot_signs = h_signs
        if c_signs is not None:
            mod.cold_signs = c_signs
        return mod

    def _rotate_inputs(self, x: mx.array) -> tuple[mx.array, mx.array]:
        spec = self.spec
        h_signs = getattr(self, "hot_signs", None)
        c_signs = getattr(self, "cold_signs", None)
        x_hot = (
            fwht_block(
                x,
                spec.hot_block_size,
                h_signs,
                sign_mode=spec.sign_mode,
                use_metal=self.use_metal_fwht,
            )
            if (spec.hot_count > 0 and spec.hot_block_size > 0)
            else x
        )
        if (
            spec.cold_count > 0
            and spec.cold_block_size > 0
            and spec.cold_block_size == spec.hot_block_size
            and h_signs is c_signs
        ):
            x_cold = x_hot
        elif spec.cold_count > 0 and spec.cold_block_size > 0:
            x_cold = fwht_block(
                x,
                spec.cold_block_size,
                c_signs,
                sign_mode=spec.sign_mode,
                use_metal=self.use_metal_fwht,
            )
        else:
            x_cold = x
        return x_hot, x_cold

    def forward(self, x: mx.array, *, use_metal_merge: bool | None = None) -> mx.array:
        """Full-vocabulary logits in canonical token-ID order."""
        spec = self.spec
        if int(x.shape[-1]) != spec.hidden_size:
            raise ValueError(f"Expected last dim {spec.hidden_size}, got {x.shape[-1]}")
        lead = x.shape[:-1]
        x_2d = x.reshape(-1, spec.hidden_size)
        x_hot, x_cold = self._rotate_inputs(x_2d)

        if spec.hot_count == 0:
            y_cold = mx.quantized_matmul(
                x_cold,
                self.cold_weight,
                self.cold_scales,
                self.cold_biases,
                transpose=True,
                group_size=spec.cold_group_size,
                bits=spec.cold_bits,
                mode="affine",
            )
            return mx.take(y_cold, self.row_positions, axis=-1).reshape(*lead, spec.vocab_size)

        if spec.cold_count == 0:
            y_hot = mx.quantized_matmul(
                x_hot,
                self.hot_weight,
                self.hot_scales,
                self.hot_biases,
                transpose=True,
                group_size=spec.hot_group_size,
                bits=spec.hot_bits,
                mode="affine",
            )
            return mx.take(y_hot, self.row_positions, axis=-1).reshape(*lead, spec.vocab_size)

        y_hot = mx.quantized_matmul(
            x_hot,
            self.hot_weight,
            self.hot_scales,
            self.hot_biases,
            transpose=True,
            group_size=spec.hot_group_size,
            bits=spec.hot_bits,
            mode="affine",
        )
        y_cold = mx.quantized_matmul(
            x_cold,
            self.cold_weight,
            self.cold_scales,
            self.cold_biases,
            transpose=True,
            group_size=spec.cold_group_size,
            bits=spec.cold_bits,
            mode="affine",
        )
        metal_flag = self.use_metal_merge if use_metal_merge is None else bool(use_metal_merge)
        merged = merge_split_logits(y_hot, y_cold, self.row_positions, use_metal=metal_flag)
        return merged.reshape(*lead, spec.vocab_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward(x)

    def forward_gather(self, x: mx.array, token_ids: mx.array) -> mx.array:
        """Project only requested canonical ``token_ids`` (hot/cold sparse rescore).

        Supports shared 1D ``token_ids`` of shape ``(C,)`` -> ``(*x.shape[:-1], C)``
        and per-row ``token_ids`` of shape ``(*x.shape[:-1], C)`` -> ``(*x.shape[:-1], C)``.
        Matches ``self.forward(x)[..., token_ids]`` bit-exactly.
        """
        spec = self.spec
        if int(x.shape[-1]) != spec.hidden_size:
            raise ValueError(f"Expected last dim {spec.hidden_size}, got {x.shape[-1]}")
        lead = x.shape[:-1]
        x_2d = x.reshape(-1, spec.hidden_size)
        num_rows = int(x_2d.shape[0])

        tids = token_ids if isinstance(token_ids, mx.array) else mx.array(token_ids, dtype=mx.uint32)
        if tids.ndim == 0:
            return self.forward_gather(x, tids.reshape(1))[..., 0]
        if tids.ndim == 1:
            return self._gather_shared_2d(x_2d, tids).reshape(*lead, int(tids.shape[0]))
        if tuple(tids.shape[:-1]) != tuple(lead):
            raise ValueError(
                f"token_ids leading shape {tuple(tids.shape[:-1])} != x leading shape {tuple(lead)}"
            )
        cand_k = int(tids.shape[-1])
        flat_np = np.asarray(tids.reshape(num_rows, cand_k), dtype=np.uint32)
        uniq, inv = np.unique(flat_np, return_inverse=True)
        uniq_logits = self._gather_shared_2d(x_2d, mx.array(uniq, dtype=mx.uint32))
        inv_mx = mx.array(inv.reshape(num_rows, cand_k), dtype=mx.uint32)
        picked = mx.take_along_axis(uniq_logits, inv_mx, axis=-1)
        return picked.reshape(*lead, cand_k)

    def _gather_shared_2d(self, x_2d: mx.array, token_ids_1d: mx.array) -> mx.array:
        spec = self.spec
        cand_n = int(token_ids_1d.shape[0])
        num_rows = int(x_2d.shape[0])
        if cand_n == 0 or num_rows == 0:
            return mx.zeros((num_rows, cand_n), dtype=x_2d.dtype)

        slots_np = np.asarray(self.row_positions[token_ids_1d.astype(mx.uint32)], dtype=np.uint32)
        is_hot = slots_np < spec.hot_count
        hot_pos = np.nonzero(is_hot)[0]
        cold_pos = np.nonzero(~is_hot)[0]

        hot_rows = slots_np[hot_pos]
        cold_rows = (slots_np[cold_pos] - np.uint32(spec.hot_count)).astype(np.uint32, copy=False)

        x_hot, x_cold = self._rotate_inputs(x_2d)
        if cold_pos.size == 0:
            return _qmm_subset_exact(
                x_hot,
                self.hot_weight,
                self.hot_scales,
                self.hot_biases,
                hot_rows,
                band_size=spec.hot_count,
                group_size=spec.hot_group_size,
                bits=spec.hot_bits,
            )
        if hot_pos.size == 0:
            return _qmm_subset_exact(
                x_cold,
                self.cold_weight,
                self.cold_scales,
                self.cold_biases,
                cold_rows,
                band_size=spec.cold_count,
                group_size=spec.cold_group_size,
                bits=spec.cold_bits,
            )

        y_h = _qmm_subset_exact(
            x_hot,
            self.hot_weight,
            self.hot_scales,
            self.hot_biases,
            hot_rows,
            band_size=spec.hot_count,
            group_size=spec.hot_group_size,
            bits=spec.hot_bits,
        )
        y_c = _qmm_subset_exact(
            x_cold,
            self.cold_weight,
            self.cold_scales,
            self.cold_biases,
            cold_rows,
            band_size=spec.cold_count,
            group_size=spec.cold_group_size,
            bits=spec.cold_bits,
        )
        out_order = np.empty(cand_n, dtype=np.uint32)
        out_order[hot_pos] = np.arange(hot_pos.size, dtype=np.uint32)
        out_order[cold_pos] = np.arange(cold_pos.size, dtype=np.uint32) + np.uint32(hot_pos.size)
        return mx.take(
            mx.concatenate([y_h, y_c], axis=-1),
            mx.array(out_order, dtype=mx.uint32),
            axis=-1,
        )

    def dequantize_canonical(self, dtype: mx.Dtype | None = None) -> mx.array:
        """Reconstruct unrotated canonical ``[vocab_size, hidden_size]`` weights."""
        spec = self.spec
        inv_mode = inverse_sign_mode(spec.sign_mode)
        out_dt = spec.scale_mx_dtype if dtype is None else dtype
        parts: list[mx.array] = []
        if spec.hot_count > 0:
            wh = mx.dequantize(
                self.hot_weight,
                self.hot_scales,
                self.hot_biases,
                group_size=spec.hot_group_size,
                bits=spec.hot_bits,
                mode="affine",
            ).astype(mx.float32)
            if spec.hot_block_size > 0:
                wh = fwht_block(
                    wh,
                    spec.hot_block_size,
                    getattr(self, "hot_signs", None),
                    sign_mode=inv_mode,
                    use_metal=self.use_metal_fwht,
                )
            parts.append(wh)
        if spec.cold_count > 0:
            wc = mx.dequantize(
                self.cold_weight,
                self.cold_scales,
                self.cold_biases,
                group_size=spec.cold_group_size,
                bits=spec.cold_bits,
                mode="affine",
            ).astype(mx.float32)
            if spec.cold_block_size > 0:
                wc = fwht_block(
                    wc,
                    spec.cold_block_size,
                    getattr(self, "cold_signs", None),
                    sign_mode=inv_mode,
                    use_metal=self.use_metal_fwht,
                )
            parts.append(wc)
        packed = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        return mx.take(packed, self.row_positions, axis=0).astype(out_dt)

    def nbytes(self) -> int:
        from mlx.utils import tree_flatten

        return sum(int(v.nbytes) for _, v in tree_flatten(self.parameters()))


class SplitPrecisionEmbedding(nn.Module):
    """O(1) frequency-split mixed-precision token embedding table.

    Zero host sync in ``forward`` so lookup stays graph-capturable inside
    ``mx.compile`` for decode and prefill alike. Omits ``to_quantized`` so
    ``nn.quantize`` passes skip it automatically.
    """

    def __init__(
        self,
        spec: SplitPrecisionVocabSpec,
        *,
        use_metal_fwht: bool = True,
        use_metal_merge: bool = True,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.use_metal_fwht = bool(use_metal_fwht)
        self.use_metal_merge = bool(use_metal_merge)

        s_dt = spec.scale_mx_dtype
        h_cols = (spec.hidden_size * spec.hot_bits) // 32
        c_cols = (spec.hidden_size * spec.cold_bits) // 32
        h_grp = spec.hidden_size // spec.hot_group_size
        c_grp = spec.hidden_size // spec.cold_group_size

        self.hot_weight = mx.zeros((spec.hot_count, h_cols), dtype=mx.uint32)
        self.hot_scales = mx.zeros((spec.hot_count, h_grp), dtype=s_dt)
        self.hot_biases = mx.zeros((spec.hot_count, h_grp), dtype=s_dt)

        self.cold_weight = mx.zeros((spec.cold_count, c_cols), dtype=mx.uint32)
        self.cold_scales = mx.zeros((spec.cold_count, c_grp), dtype=s_dt)
        self.cold_biases = mx.zeros((spec.cold_count, c_grp), dtype=s_dt)

        self.row_positions = mx.arange(spec.vocab_size, dtype=mx.uint32)
        if spec.hot_count > 0 and spec.hot_block_size > 0:
            self.hot_signs = mx.ones((spec.hidden_size,), dtype=spec.signs_mx_dtype)
        if spec.cold_count > 0 and spec.cold_block_size > 0:
            self.cold_signs = mx.ones((spec.hidden_size,), dtype=spec.signs_mx_dtype)

    @classmethod
    def from_weight(
        cls,
        weight: mx.array,
        spec: SplitPrecisionVocabSpec,
        row_positions: mx.array | np.ndarray,
        inv_row_positions: mx.array | np.ndarray | None = None,
        *,
        imatrix: mx.array | None = None,
        als_iters: int = 3,
        row_chunk: int = 16_384,
        seed_prefix: str = "embed_tokens",
        use_metal_fwht: bool = True,
        use_metal_merge: bool = True,
    ) -> "SplitPrecisionEmbedding":
        if tuple(weight.shape) != (spec.vocab_size, spec.hidden_size):
            raise ValueError(
                f"Expected weight shape {(spec.vocab_size, spec.hidden_size)}, got {tuple(weight.shape)}"
            )
        rp_np = np.asarray(row_positions, dtype=np.uint32)
        ip_np = (
            invert_permutation(rp_np)
            if inv_row_positions is None
            else np.asarray(inv_row_positions, dtype=np.uint32)
        )
        validate_permutation(rp_np, ip_np, spec.vocab_size)

        hq, hs, hb, h_signs = _quantize_band_chunked(
            weight,
            ip_np[: spec.hot_count],
            bits=spec.hot_bits,
            group_size=spec.hot_group_size,
            block_size=spec.hot_block_size,
            sign_mode=spec.sign_mode,
            scale_dtype=spec.scale_mx_dtype,
            signs_dtype=spec.signs_mx_dtype,
            seed=f"{seed_prefix}:hot:{spec.seed}",
            imatrix=imatrix,
            als_iters=als_iters,
            row_chunk=row_chunk,
            use_metal_fwht=use_metal_fwht,
        )
        cq, cs, cb, c_signs = _quantize_band_chunked(
            weight,
            ip_np[spec.hot_count :],
            bits=spec.cold_bits,
            group_size=spec.cold_group_size,
            block_size=spec.cold_block_size,
            sign_mode=spec.sign_mode,
            scale_dtype=spec.scale_mx_dtype,
            signs_dtype=spec.signs_mx_dtype,
            seed=f"{seed_prefix}:cold:{spec.seed}",
            imatrix=imatrix,
            als_iters=als_iters,
            row_chunk=row_chunk,
            use_metal_fwht=use_metal_fwht,
        )

        mod = cls(
            spec,
            use_metal_fwht=use_metal_fwht,
            use_metal_merge=use_metal_merge,
        )
        mod.hot_weight, mod.hot_scales, mod.hot_biases = hq, hs, hb
        mod.cold_weight, mod.cold_scales, mod.cold_biases = cq, cs, cb
        mod.row_positions = mx.array(rp_np, dtype=mx.uint32)
        if h_signs is not None:
            mod.hot_signs = h_signs
        if c_signs is not None:
            mod.cold_signs = c_signs
        return mod

    def forward(self, inputs: mx.array) -> mx.array:
        """O(1) embedding lookup returning ``(*inputs.shape, hidden_size)``."""
        spec = self.spec
        inv_mode = inverse_sign_mode(spec.sign_mode)
        slots = self.row_positions[inputs.astype(mx.uint32)]
        if spec.hot_count == 0:
            emb = mx.dequantize(
                self.cold_weight[slots],
                self.cold_scales[slots],
                self.cold_biases[slots],
                group_size=spec.cold_group_size,
                bits=spec.cold_bits,
                mode="affine",
            )
            if spec.cold_block_size > 0:
                emb = fwht_block(
                    emb,
                    spec.cold_block_size,
                    getattr(self, "cold_signs", None),
                    sign_mode=inv_mode,
                    use_metal=self.use_metal_fwht,
                )
            return emb
        if spec.cold_count == 0:
            emb = mx.dequantize(
                self.hot_weight[slots],
                self.hot_scales[slots],
                self.hot_biases[slots],
                group_size=spec.hot_group_size,
                bits=spec.hot_bits,
                mode="affine",
            )
            if spec.hot_block_size > 0:
                emb = fwht_block(
                    emb,
                    spec.hot_block_size,
                    getattr(self, "hot_signs", None),
                    sign_mode=inv_mode,
                    use_metal=self.use_metal_fwht,
                )
            return emb

        is_hot = slots < spec.hot_count
        zeros = mx.zeros_like(slots)
        safe_hot = mx.where(is_hot, slots, zeros)
        safe_cold = mx.where(is_hot, zeros, slots - spec.hot_count)

        h_emb = mx.dequantize(
            self.hot_weight[safe_hot],
            self.hot_scales[safe_hot],
            self.hot_biases[safe_hot],
            group_size=spec.hot_group_size,
            bits=spec.hot_bits,
            mode="affine",
        )
        c_emb = mx.dequantize(
            self.cold_weight[safe_cold],
            self.cold_scales[safe_cold],
            self.cold_biases[safe_cold],
            group_size=spec.cold_group_size,
            bits=spec.cold_bits,
            mode="affine",
        )
        if spec.hot_block_size > 0:
            h_emb = fwht_block(
                h_emb,
                spec.hot_block_size,
                getattr(self, "hot_signs", None),
                sign_mode=inv_mode,
                use_metal=self.use_metal_fwht,
            )
        if spec.cold_block_size > 0:
            c_emb = fwht_block(
                c_emb,
                spec.cold_block_size,
                getattr(self, "cold_signs", None),
                sign_mode=inv_mode,
                use_metal=self.use_metal_fwht,
            )
        return mx.where(is_hot[..., None], h_emb, c_emb)

    def __call__(self, inputs: mx.array) -> mx.array:
        return self.forward(inputs)

    def as_linear(self, x: mx.array) -> mx.array:
        """Project ``x`` with tied embedding weights (when ``tie_word_embeddings=True``)."""
        spec = self.spec
        lead = x.shape[:-1]
        x_2d = x.reshape(-1, spec.hidden_size)
        x_hot = (
            fwht_block(
                x_2d,
                spec.hot_block_size,
                getattr(self, "hot_signs", None),
                sign_mode=spec.sign_mode,
                use_metal=self.use_metal_fwht,
            )
            if (spec.hot_count > 0 and spec.hot_block_size > 0)
            else x_2d
        )
        x_cold = (
            fwht_block(
                x_2d,
                spec.cold_block_size,
                getattr(self, "cold_signs", None),
                sign_mode=spec.sign_mode,
                use_metal=self.use_metal_fwht,
            )
            if (spec.cold_count > 0 and spec.cold_block_size > 0)
            else x_2d
        )
        y_hot = (
            mx.quantized_matmul(
                x_hot,
                self.hot_weight,
                self.hot_scales,
                self.hot_biases,
                transpose=True,
                group_size=spec.hot_group_size,
                bits=spec.hot_bits,
                mode="affine",
            )
            if spec.hot_count > 0
            else mx.zeros((int(x_2d.shape[0]), 0), dtype=x_2d.dtype)
        )
        y_cold = (
            mx.quantized_matmul(
                x_cold,
                self.cold_weight,
                self.cold_scales,
                self.cold_biases,
                transpose=True,
                group_size=spec.cold_group_size,
                bits=spec.cold_bits,
                mode="affine",
            )
            if spec.cold_count > 0
            else mx.zeros((int(x_2d.shape[0]), 0), dtype=x_2d.dtype)
        )
        return merge_split_logits(
            y_hot, y_cold, self.row_positions, use_metal=self.use_metal_merge
        ).reshape(*lead, spec.vocab_size)

    def nbytes(self) -> int:
        from mlx.utils import tree_flatten

        return sum(int(v.nbytes) for _, v in tree_flatten(self.parameters()))


__all__ = [
    "DEFAULT_GROUP_SIZE",
    "DEFAULT_HIDDEN_SIZE",
    "DEFAULT_HOT_COUNT",
    "DEFAULT_PI_SESSIONS_DIR",
    "DEFAULT_VOCAB_SIZE",
    "SplitPrecisionEmbedding",
    "SplitPrecisionLMHead",
    "SplitPrecisionVocabSpec",
    "TokenFrequencyRanking",
    "build_token_frequency_ranking",
    "invert_permutation",
    "merge_split_logits",
    "validate_permutation",
]
