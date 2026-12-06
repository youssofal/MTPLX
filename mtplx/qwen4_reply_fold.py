"""Reply-boundary full state folding for hybrid GDN + PLE + QSA models.

Captures and restores the exact recurrent tail across an assistant reply
boundary without re-forwarding accepted tokens (Class A, bit-identical to a
fresh full-prefix prefill):

* GDN linear-attention layers: ``conv_state`` and ``ssm_state``.
* PLE (Per-Layer Embedding) layer: short-conv history (both 3-row undilated
  and 9-row dilated ``(k - 1) * d`` histories) and n-gram tail token IDs
  (``ngram_size - 1`` raw IDs, EOS-padded on cold start).
* QSA sparse-attention indexer layers: incomplete ``block_size`` (default 4)
  raw key accumulator modulo ``block_size``, any newly completed pooled block
  keys, optional 3-axis M-RoPE ``position_ids`` and ``_vision_table_end``,
  and invalidation of any stale rotated-INT8 indexer adapter frontier on
  restore.

Supports both 40-layer Qwen4 MoE (30 GDN + 10 QSA + Layer 1 PLE) and 48-layer
Flash-Next (36 GDN + 12 QSA + Layer 1 PLE), BF16 and FP16 activations, native
MTP and block-drafter S-Mode lanes, linear and tree-masked speculative paths,
and gracefully skips models without PLE or QSA layers.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, NamedTuple

import mlx.core as mx

REPLY_BOUNDARY_FOLD_ENV = "MTPLX_REPLY_BOUNDARY_FOLD"
REPLY_FOLD_SCHEMA_VERSION = 1
REPLY_FOLD_AUX_KEY = "reply_fold"

PLE_CONV_SLOT = 2
PLE_NGRAM_SLOT = 3
DEFAULT_PLE_CONV_HIST_LEN = 3
DEFAULT_PLE_NGRAM_CONTEXT_LEN = 2
DEFAULT_QSA_BLOCK_SIZE = 4


def reply_boundary_fold_enabled() -> bool:
    """Return True unless ``MTPLX_REPLY_BOUNDARY_FOLD`` is explicitly disabled.

    Defaults to ON so multi-turn serving pins exact post-reply recurrent, PLE,
    and QSA pending states across CLI, server, and desktop app presets.
    Set ``MTPLX_REPLY_BOUNDARY_FOLD=0`` for interleaved A/B benchmarking.
    """
    raw = os.environ.get(REPLY_BOUNDARY_FOLD_ENV)
    if raw is None:
        return True
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


class QSAPendingFoldResult(NamedTuple):
    """Unpackable result of :func:`fold_qsa_pending_indexer_keys`."""

    pending_keys: mx.array | None
    pending_count: int
    completed_blocks: mx.array | None


def _clone_array(value: mx.array) -> mx.array:
    """Return a fresh contiguous array detached from any parent slice buffer."""
    return mx.contiguous(mx.array(value))


def _resolve_accepted_indices(
    total_rows: int,
    fold_rows: int,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None = None,
) -> tuple[list[int], int]:
    """Return ``(accepted_indices, retained_mask_bits)`` for ``fold_rows`` rows.

    Accepts:
    * ``None``: contiguous prefix ``[0, 1, ..., fold_rows - 1]``.
    * ``int`` bitmask: bit ``i`` selects row ``i`` (ascending order).
    * Boolean/0-1 sequence or 1D ``mx.array`` of length ``total_rows``.
    """
    total = int(total_rows)
    fold = int(fold_rows)
    if total < 0:
        raise ValueError(f"total_rows must be non-negative, got {total}")
    if fold < 0:
        raise ValueError(f"fold_rows must be non-negative, got {fold}")
    if retained_row_mask is None:
        if fold > total:
            raise ValueError(
                f"fold_rows ({fold}) exceeds available rows ({total})"
            )
        indices = list(range(fold))
        mask_bits = (1 << fold) - 1 if fold > 0 else 0
        return indices, mask_bits

    if isinstance(retained_row_mask, bool):
        raise TypeError("retained_row_mask cannot be a bare bool")

    if isinstance(retained_row_mask, int):
        if retained_row_mask < 0:
            raise ValueError(
                f"retained_row_mask bitmask must be non-negative, got {retained_row_mask}"
            )
        if retained_row_mask.bit_length() > total:
            raise ValueError(
                f"retained_row_mask bitmask references row >= total_rows ({total})"
            )
        selected = [i for i in range(total) if (retained_row_mask >> i) & 1]
    else:
        if isinstance(retained_row_mask, mx.array):
            if retained_row_mask.ndim != 1:
                raise ValueError(
                    f"retained_row_mask array must be 1D, got shape {tuple(retained_row_mask.shape)}"
                )
            flags = retained_row_mask.tolist()
        else:
            flags = list(retained_row_mask)
        if len(flags) != total:
            raise ValueError(
                f"retained_row_mask length ({len(flags)}) must match row count ({total})"
            )
        selected = []
        for idx, flag in enumerate(flags):
            if isinstance(flag, bool):
                if flag:
                    selected.append(idx)
            elif isinstance(flag, (int, float)) and flag in (0, 1):
                if int(flag) == 1:
                    selected.append(idx)
            else:
                raise ValueError(
                    f"retained_row_mask entries must be bool or 0/1, got {flag!r} at {idx}"
                )

    if fold > len(selected):
        raise ValueError(
            f"fold_rows ({fold}) exceeds retained_row_mask true count ({len(selected)})"
        )
    kept = selected[:fold]
    mask_bits = 0
    for idx in kept:
        mask_bits |= 1 << idx
    return kept, mask_bits


def _is_contiguous_prefix(indices: Sequence[int]) -> bool:
    return all(int(idx) == pos for pos, idx in enumerate(indices))


def _select_rows_axis(
    array: mx.array,
    indices: Sequence[int],
    *,
    axis: int = 1,
) -> mx.array:
    """Gather ``indices`` along ``axis`` (zero-copy slice when contiguous)."""
    n = len(indices)
    if n == 0:
        slices = [slice(None)] * int(array.ndim)
        slices[axis] = slice(0, 0)
        return array[tuple(slices)]
    if _is_contiguous_prefix(indices):
        slices = [slice(None)] * int(array.ndim)
        slices[axis] = slice(0, n)
        return array[tuple(slices)]
    return mx.take(array, mx.array(list(indices), dtype=mx.int32), axis=axis)


def _shift_history_window(
    prior: mx.array,
    kept: mx.array,
    hist_len: int,
    *,
    axis: int = 1,
) -> mx.array:
    """Shift a fixed-width ``hist_len`` rolling window forward by ``kept`` rows."""
    h = int(hist_len)
    if h <= 0:
        slices = [slice(None)] * int(prior.ndim)
        slices[axis] = slice(0, 0)
        return mx.contiguous(prior[tuple(slices)])
    f = int(kept.shape[axis])
    if f == 0:
        slices = [slice(None)] * int(prior.ndim)
        slices[axis] = slice(max(0, int(prior.shape[axis]) - h), int(prior.shape[axis]))
        return _clone_array(prior[tuple(slices)])
    if kept.dtype != prior.dtype:
        kept = kept.astype(prior.dtype)
    if f >= h:
        slices = [slice(None)] * int(kept.ndim)
        slices[axis] = slice(f - h, f)
        return _clone_array(kept[tuple(slices)])
    prior_len = int(prior.shape[axis])
    keep_prior = h - f
    if prior_len < keep_prior:
        pad_shape = list(prior.shape)
        pad_shape[axis] = keep_prior - prior_len
        pad = mx.zeros(tuple(pad_shape), dtype=prior.dtype)
        tail = mx.concatenate([pad, prior], axis=axis)
    else:
        slices = [slice(None)] * int(prior.ndim)
        slices[axis] = slice(prior_len - keep_prior, prior_len)
        tail = prior[tuple(slices)]
    return mx.contiguous(mx.concatenate([tail, kept], axis=axis))


def fold_ple_ngram_tail(
    prior_tokens: mx.array | None,
    accepted_token_ids: mx.array | Sequence[int] | None,
    fold_rows: int,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None = None,
    *,
    context_len: int | None = None,
    eos_id: int = 0,
) -> mx.array | None:
    """Advance PLE n-gram tail token IDs ``[B, ngram_size - 1]`` (``int64``).

    When ``prior_tokens`` is None, left-pads with ``eos_id`` to match
    ``PLELayer`` cold-start history exactly.
    """
    fold = int(fold_rows)
    if fold < 0:
        raise ValueError(f"fold_rows must be non-negative, got {fold}")
    if prior_tokens is None and accepted_token_ids is None:
        if fold > 0:
            raise ValueError("accepted_token_ids is required when fold_rows > 0")
        return None

    ids_arr: mx.array | None = None
    if accepted_token_ids is not None:
        if isinstance(accepted_token_ids, mx.array):
            ids_arr = accepted_token_ids.astype(mx.int64)
        else:
            ids_arr = mx.array(list(accepted_token_ids), dtype=mx.int64)
        if ids_arr.ndim == 1:
            ids_arr = ids_arr[None, :]
        elif ids_arr.ndim != 2:
            raise ValueError(
                f"accepted_token_ids must be 1D or 2D, got shape {tuple(ids_arr.shape)}"
            )

    if prior_tokens is not None:
        prior = prior_tokens.astype(mx.int64)
        if prior.ndim == 1:
            prior = prior[None, :]
        elif prior.ndim != 2:
            raise ValueError(
                f"prior_tokens must be 1D or 2D, got shape {tuple(prior.shape)}"
            )
        ctx = int(prior.shape[1]) if context_len is None else int(context_len)
        batch = int(prior.shape[0])
    else:
        assert ids_arr is not None
        ctx = DEFAULT_PLE_NGRAM_CONTEXT_LEN if context_len is None else int(context_len)
        batch = int(ids_arr.shape[0])
        prior = mx.full((batch, ctx), int(eos_id), dtype=mx.int64)

    if ctx <= 0:
        return mx.zeros((batch, 0), dtype=mx.int64)
    if fold == 0:
        if retained_row_mask is not None and ids_arr is not None:
            _resolve_accepted_indices(int(ids_arr.shape[1]), 0, retained_row_mask)
        if int(prior.shape[1]) < ctx:
            pad = mx.full((batch, ctx - int(prior.shape[1])), int(eos_id), dtype=mx.int64)
            return mx.contiguous(mx.concatenate([pad, prior], axis=1))
        return _clone_array(prior[:, -ctx:])

    if ids_arr is None:
        raise ValueError("accepted_token_ids is required when fold_rows > 0")
    if int(ids_arr.shape[0]) != batch:
        raise ValueError(
            f"batch mismatch between prior_tokens ({batch}) and accepted_token_ids ({ids_arr.shape[0]})"
        )
    indices, _ = _resolve_accepted_indices(int(ids_arr.shape[1]), fold, retained_row_mask)
    kept = _select_rows_axis(ids_arr, indices, axis=1)
    if fold >= ctx:
        return _clone_array(kept[:, -ctx:])
    keep_prior = ctx - fold
    if int(prior.shape[1]) < keep_prior:
        pad = mx.full((batch, keep_prior - int(prior.shape[1])), int(eos_id), dtype=mx.int64)
        tail = mx.concatenate([pad, prior], axis=1)
    else:
        tail = prior[:, -keep_prior:]
    return mx.contiguous(mx.concatenate([tail, kept], axis=1))


def fold_ple_conv_history(
    prior_hist: mx.array | None,
    accepted_rows: mx.array | None,
    fold_rows: int,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None = None,
    *,
    prior_ngram_tokens: mx.array | None = None,
    accepted_token_ids: mx.array | Sequence[int] | None = None,
    hist_len: int | None = None,
    ngram_context_len: int | None = None,
    eos_id: int = 0,
) -> mx.array | None | tuple[mx.array | None, mx.array | None]:
    """Shift a PLE short-conv history ``[B, H, C]`` along the accepted path.

    Handles ``fold_rows = 0, 1, 2, 3, >3``, arbitrary speculative tree path
    masks, BF16/FP16 dtypes, and both 3-row undilated and 9-row dilated
    (``(conv_kernel_size - 1) * ngram_size``) PLE conv windows without
    re-running PLE forward.

    Returns ``new_hist`` when neither ``prior_ngram_tokens`` nor
    ``accepted_token_ids`` is given; otherwise returns
    ``(new_hist, new_ngram_tail)`` shifted along the exact same accepted path.
    """
    fold = int(fold_rows)
    if fold < 0:
        raise ValueError(f"fold_rows must be non-negative, got {fold}")

    want_ngram = prior_ngram_tokens is not None or accepted_token_ids is not None
    new_hist: mx.array | None

    if prior_hist is None and accepted_rows is None:
        if fold > 0 and not want_ngram:
            raise ValueError("accepted_rows is required when fold_rows > 0")
        new_hist = None
    else:
        if prior_hist is not None and prior_hist.ndim != 3:
            raise ValueError(
                f"prior_hist must be 3D [B, H, C], got shape {tuple(prior_hist.shape)}"
            )
        if accepted_rows is not None and accepted_rows.ndim != 3:
            raise ValueError(
                f"accepted_rows must be 3D [B, M, C], got shape {tuple(accepted_rows.shape)}"
            )
        if prior_hist is not None:
            h = int(prior_hist.shape[1]) if hist_len is None else int(hist_len)
            prior = prior_hist
        else:
            assert accepted_rows is not None
            h = DEFAULT_PLE_CONV_HIST_LEN if hist_len is None else int(hist_len)
            prior = mx.zeros(
                (int(accepted_rows.shape[0]), h, int(accepted_rows.shape[2])),
                dtype=accepted_rows.dtype,
            )

        if fold == 0:
            if retained_row_mask is not None and accepted_rows is not None:
                _resolve_accepted_indices(
                    int(accepted_rows.shape[1]), 0, retained_row_mask
                )
            empty = mx.zeros(
                (int(prior.shape[0]), 0, int(prior.shape[2])), dtype=prior.dtype
            )
            new_hist = _shift_history_window(prior, empty, h, axis=1)
        else:
            if accepted_rows is None:
                raise ValueError("accepted_rows is required when fold_rows > 0")
            if (
                int(accepted_rows.shape[0]) != int(prior.shape[0])
                or int(accepted_rows.shape[2]) != int(prior.shape[2])
            ):
                raise ValueError(
                    "shape mismatch between prior_hist "
                    f"{tuple(prior.shape)} and accepted_rows {tuple(accepted_rows.shape)}"
                )
            indices, _ = _resolve_accepted_indices(
                int(accepted_rows.shape[1]), fold, retained_row_mask
            )
            kept = _select_rows_axis(accepted_rows, indices, axis=1)
            new_hist = _shift_history_window(prior, kept, h, axis=1)

    if not want_ngram:
        return new_hist

    new_ngram = fold_ple_ngram_tail(
        prior_ngram_tokens,
        accepted_token_ids,
        fold,
        retained_row_mask,
        context_len=ngram_context_len,
        eos_id=eos_id,
    )
    return new_hist, new_ngram


def _default_pool_block_keys(fresh: mx.array, block_size: int) -> mx.array:
    """Raw float32-mean block pooling matching ``QSAIndexer._pool_keys_eager``."""
    b, total, dim = (int(fresh.shape[0]), int(fresh.shape[1]), int(fresh.shape[2]))
    n_blocks = total // int(block_size)
    grouped = fresh.reshape(b, n_blocks, int(block_size), dim)
    return mx.contiguous(mx.mean(grouped.astype(mx.float32), axis=2).astype(fresh.dtype))


def fold_qsa_pending_indexer_keys(
    prior_pending: mx.array | None,
    prior_count: int,
    new_keys: mx.array | None,
    fold_rows: int,
    block_size: int = DEFAULT_QSA_BLOCK_SIZE,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None = None,
    *,
    block_start: int = 0,
    pool_fn: Callable[[mx.array, int, int], mx.array] | None = None,
) -> QSAPendingFoldResult:
    """Advance an incomplete ``block_size`` QSA indexer key accumulator modulo ``block_size``.

    Combines ``prior_pending[:, :prior_count, :]`` with the accepted rows of
    ``new_keys``, emits any newly completed pooled block keys covering
    ``[block_start, block_start + num_completed)`` using ``pool_fn`` (or exact
    float32 mean cast back to input dtype when ``pool_fn`` is None), and
    returns ``QSAPendingFoldResult(pending_keys, pending_count, completed_blocks)``.
    """
    bsize = int(block_size)
    pcount = int(prior_count)
    fold = int(fold_rows)
    if bsize <= 0:
        raise ValueError(f"block_size must be positive, got {bsize}")
    if pcount < 0 or pcount >= bsize:
        raise ValueError(
            f"prior_count ({pcount}) must satisfy 0 <= prior_count < block_size ({bsize})"
        )
    if fold < 0:
        raise ValueError(f"fold_rows must be non-negative, got {fold}")

    if pcount > 0:
        if prior_pending is None or prior_pending.ndim != 3:
            raise ValueError("prior_pending must be a 3D [B, P, D] array when prior_count > 0")
        if int(prior_pending.shape[1]) < pcount:
            raise ValueError(
                f"prior_pending length ({prior_pending.shape[1]}) < prior_count ({pcount})"
            )
        prior_tail = prior_pending[:, :pcount, :]
    else:
        prior_tail = None
        if prior_pending is not None and prior_pending.ndim != 3:
            raise ValueError(
                f"prior_pending must be 3D [B, P, D], got shape {tuple(prior_pending.shape)}"
            )

    if fold > 0:
        if new_keys is None or new_keys.ndim != 3:
            raise ValueError("new_keys must be a 3D [B, M, D] array when fold_rows > 0")
        indices, _ = _resolve_accepted_indices(
            int(new_keys.shape[1]), fold, retained_row_mask
        )
        kept = _select_rows_axis(new_keys, indices, axis=1)
    else:
        kept = None
        if new_keys is not None:
            if new_keys.ndim != 3:
                raise ValueError(
                    f"new_keys must be 3D [B, M, D], got shape {tuple(new_keys.shape)}"
                )
            if retained_row_mask is not None:
                _resolve_accepted_indices(int(new_keys.shape[1]), 0, retained_row_mask)

    if prior_tail is None and kept is None:
        ref = prior_pending if prior_pending is not None else new_keys
        if ref is None:
            return QSAPendingFoldResult(None, 0, None)
        empty = mx.zeros((int(ref.shape[0]), 0, int(ref.shape[2])), dtype=ref.dtype)
        return QSAPendingFoldResult(empty, 0, None)
    if prior_tail is None:
        assert kept is not None
        combined = kept
    elif kept is None:
        combined = prior_tail
    else:
        if (
            int(prior_tail.shape[0]) != int(kept.shape[0])
            or int(prior_tail.shape[2]) != int(kept.shape[2])
        ):
            raise ValueError(
                "shape mismatch between prior_pending "
                f"{tuple(prior_tail.shape)} and new_keys {tuple(kept.shape)}"
            )
        if kept.dtype != prior_tail.dtype:
            kept = kept.astype(prior_tail.dtype)
        combined = mx.concatenate([prior_tail, kept], axis=1)

    total = pcount + fold
    n_completed = total // bsize
    rem_count = total % bsize
    full_end = n_completed * bsize

    if n_completed > 0:
        fresh = combined[:, :full_end, :]
        if pool_fn is not None:
            nb_old = int(block_start)
            completed = mx.contiguous(pool_fn(fresh, nb_old, nb_old + n_completed))
        else:
            completed = _default_pool_block_keys(fresh, bsize)
    else:
        completed = None

    pending_out = _clone_array(combined[:, full_end:, :])
    return QSAPendingFoldResult(pending_out, int(rem_count), completed)


def _fold_qsa_position_ids(
    prior_pos: mx.array | None,
    prior_count: int,
    new_pos: mx.array | None,
    fold_rows: int,
    block_size: int,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None = None,
) -> mx.array | None:
    """Fold 3-axis M-RoPE ``position_ids`` ``[3, T]`` matching pending keys."""
    if prior_pos is None and new_pos is None:
        return None
    parts: list[mx.array] = []
    if prior_count > 0 and prior_pos is not None:
        p = prior_pos.astype(mx.int32)
        if p.ndim == 3:
            p = p[:, 0, :]
        parts.append(p[:, :prior_count])
    if fold_rows > 0 and new_pos is not None:
        n = new_pos.astype(mx.int32)
        if n.ndim == 3:
            n = n[:, 0, :]
        indices, _ = _resolve_accepted_indices(int(n.shape[1]), fold_rows, retained_row_mask)
        parts.append(_select_rows_axis(n, indices, axis=1))
    if not parts:
        ref = prior_pos if prior_pos is not None else new_pos
        assert ref is not None
        axes = int(ref.shape[0])
        return mx.zeros((axes, 0), dtype=mx.int32)
    combined = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    total = int(combined.shape[1])
    rem_start = (total // int(block_size)) * int(block_size)
    return _clone_array(combined[:, rem_start:])


@dataclass(frozen=True)
class ReplyFoldSnapshot:
    """Complete Class-A recurrent tail state at an assistant reply boundary.

    Field order matches the frozen S3 contract:
    ``(token_count, gdn_conv_states, gdn_ssm_states, ple_conv_history,
    ple_ngram_tail_tokens, qsa_pending_block_keys, qsa_pending_count,
    qsa_completed_blocks, retained_mask_bits, schema_version=1)``,
    followed by optional alignment/vision M-RoPE metadata.
    """

    token_count: int
    gdn_conv_states: dict[int, mx.array] = field(default_factory=dict)
    gdn_ssm_states: dict[int, mx.array] = field(default_factory=dict)
    ple_conv_history: dict[int, mx.array] = field(default_factory=dict)
    ple_ngram_tail_tokens: dict[int, mx.array] = field(default_factory=dict)
    qsa_pending_block_keys: dict[int, mx.array] = field(default_factory=dict)
    qsa_pending_count: dict[int, int] = field(default_factory=dict)
    qsa_completed_blocks: dict[int, mx.array] = field(default_factory=dict)
    retained_mask_bits: int = 0
    schema_version: int = REPLY_FOLD_SCHEMA_VERSION
    qsa_block_start: dict[int, int] = field(default_factory=dict)
    qsa_block_size: dict[int, int] = field(default_factory=dict)
    qsa_pending_position_ids: dict[int, mx.array] = field(default_factory=dict)
    qsa_vision_table_end: dict[int, int] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not (
            self.gdn_conv_states
            or self.gdn_ssm_states
            or self.ple_conv_history
            or self.ple_ngram_tail_tokens
            or self.qsa_pending_block_keys
            or self.qsa_pending_count
            or self.qsa_completed_blocks
        )

    def iter_arrays(self) -> Iterator[mx.array]:
        """Yield every MLX array leaf held by this snapshot."""
        for mapping in (
            self.gdn_conv_states,
            self.gdn_ssm_states,
            self.ple_conv_history,
            self.ple_ngram_tail_tokens,
            self.qsa_pending_block_keys,
            self.qsa_completed_blocks,
            self.qsa_pending_position_ids,
        ):
            for arr in mapping.values():
                if isinstance(arr, mx.array):
                    yield arr

    @property
    def nbytes(self) -> int:
        return sum(int(arr.nbytes) for arr in self.iter_arrays())

    def clone(self) -> "ReplyFoldSnapshot":
        """Deep-clone every tensor leaf so callers cannot alias this snapshot."""
        return ReplyFoldSnapshot(
            token_count=int(self.token_count),
            gdn_conv_states={int(k): _clone_array(v) for k, v in self.gdn_conv_states.items()},
            gdn_ssm_states={int(k): _clone_array(v) for k, v in self.gdn_ssm_states.items()},
            ple_conv_history={int(k): _clone_array(v) for k, v in self.ple_conv_history.items()},
            ple_ngram_tail_tokens={
                int(k): _clone_array(v) for k, v in self.ple_ngram_tail_tokens.items()
            },
            qsa_pending_block_keys={
                int(k): _clone_array(v) for k, v in self.qsa_pending_block_keys.items()
            },
            qsa_pending_count={int(k): int(v) for k, v in self.qsa_pending_count.items()},
            qsa_completed_blocks={
                int(k): _clone_array(v) for k, v in self.qsa_completed_blocks.items()
            },
            retained_mask_bits=int(self.retained_mask_bits),
            schema_version=int(self.schema_version),
            qsa_block_start={int(k): int(v) for k, v in self.qsa_block_start.items()},
            qsa_block_size={int(k): int(v) for k, v in self.qsa_block_size.items()},
            qsa_pending_position_ids={
                int(k): _clone_array(v) for k, v in self.qsa_pending_position_ids.items()
            },
            qsa_vision_table_end={
                int(k): int(v) for k, v in self.qsa_vision_table_end.items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain ``TreeCodec``-compatible dict (no pickle)."""
        payload: dict[str, Any] = {
            "schema_version": int(self.schema_version),
            "token_count": int(self.token_count),
            "retained_mask_bits": int(self.retained_mask_bits),
            "gdn_conv_states": {int(k): v for k, v in sorted(self.gdn_conv_states.items())},
            "gdn_ssm_states": {int(k): v for k, v in sorted(self.gdn_ssm_states.items())},
            "ple_conv_history": {int(k): v for k, v in sorted(self.ple_conv_history.items())},
            "ple_ngram_tail_tokens": {
                int(k): v for k, v in sorted(self.ple_ngram_tail_tokens.items())
            },
            "qsa_pending_block_keys": {
                int(k): v for k, v in sorted(self.qsa_pending_block_keys.items())
            },
            "qsa_pending_count": {
                int(k): int(v) for k, v in sorted(self.qsa_pending_count.items())
            },
            "qsa_completed_blocks": {
                int(k): v for k, v in sorted(self.qsa_completed_blocks.items())
            },
        }
        if self.qsa_block_start:
            payload["qsa_block_start"] = {
                int(k): int(v) for k, v in sorted(self.qsa_block_start.items())
            }
        if self.qsa_block_size:
            payload["qsa_block_size"] = {
                int(k): int(v) for k, v in sorted(self.qsa_block_size.items())
            }
        if self.qsa_pending_position_ids:
            payload["qsa_pending_position_ids"] = {
                int(k): v for k, v in sorted(self.qsa_pending_position_ids.items())
            }
        if self.qsa_vision_table_end:
            payload["qsa_vision_table_end"] = {
                int(k): int(v) for k, v in sorted(self.qsa_vision_table_end.items())
            }
        return payload

    @classmethod
    def from_dict(cls, raw: "ReplyFoldSnapshot | Mapping[str, Any]") -> "ReplyFoldSnapshot":
        """Reconstruct safely from a dict or older partial snapshot mapping."""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"expected ReplyFoldSnapshot or mapping, got {type(raw)!r}")

        def _arr_map(key: str) -> dict[int, mx.array]:
            src = raw.get(key)
            if not isinstance(src, Mapping):
                return {}
            return {int(k): v for k, v in src.items() if isinstance(v, mx.array)}

        def _int_map(key: str) -> dict[int, int]:
            src = raw.get(key)
            if not isinstance(src, Mapping):
                return {}
            return {int(k): int(v) for k, v in src.items() if v is not None}

        return cls(
            token_count=int(raw.get("token_count", 0) or 0),
            gdn_conv_states=_arr_map("gdn_conv_states"),
            gdn_ssm_states=_arr_map("gdn_ssm_states"),
            ple_conv_history=_arr_map("ple_conv_history"),
            ple_ngram_tail_tokens=_arr_map("ple_ngram_tail_tokens"),
            qsa_pending_block_keys=_arr_map("qsa_pending_block_keys"),
            qsa_pending_count=_int_map("qsa_pending_count"),
            qsa_completed_blocks=_arr_map("qsa_completed_blocks"),
            retained_mask_bits=int(raw.get("retained_mask_bits", 0) or 0),
            schema_version=int(
                raw.get("schema_version", REPLY_FOLD_SCHEMA_VERSION)
                or REPLY_FOLD_SCHEMA_VERSION
            ),
            qsa_block_start=_int_map("qsa_block_start"),
            qsa_block_size=_int_map("qsa_block_size"),
            qsa_pending_position_ids=_arr_map("qsa_pending_position_ids"),
            qsa_vision_table_end=_int_map("qsa_vision_table_end"),
        )


def _as_layer_map(items: Mapping[int, Any] | Sequence[Any] | None) -> dict[int, Any]:
    if items is None:
        return {}
    if isinstance(items, Mapping):
        return {int(k): v for k, v in items.items() if v is not None}
    return {int(i): v for i, v in enumerate(items) if v is not None}


def _entry_is_trimmable(entry: Any) -> bool:
    fn = getattr(entry, "is_trimmable", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return False


def _entry_is_qsa(entry: Any) -> bool:
    return hasattr(entry, "ratio") and hasattr(entry, "raw_keys")


def _entry_int_offset(entry: Any) -> int:
    off = getattr(entry, "offset", None)
    if off is None and hasattr(entry, "kv"):
        off = getattr(entry.kv, "offset", None)
    if isinstance(off, mx.array):
        return int(off.item())
    if off is not None:
        return int(off)
    return 0


def _read_slot(entry: Any, idx: int) -> Any:
    if isinstance(entry, (list, tuple)):
        return entry[idx] if idx < len(entry) else None
    cache_list = getattr(entry, "cache", None)
    if isinstance(cache_list, (list, tuple)):
        return cache_list[idx] if idx < len(cache_list) else None
    state = getattr(entry, "state", None)
    if isinstance(state, (list, tuple)):
        return state[idx] if idx < len(state) else None
    if hasattr(entry, "__getitem__"):
        try:
            return entry[idx]
        except (IndexError, KeyError, TypeError):
            return None
    return None


def _entry_slot_count(entry: Any) -> int:
    if isinstance(entry, (list, tuple)):
        return len(entry)
    cache_list = getattr(entry, "cache", None)
    if isinstance(cache_list, (list, tuple)):
        return len(cache_list)
    state = getattr(entry, "state", None)
    if isinstance(state, (list, tuple)):
        return len(state)
    return 0


def _read_gdn_pair(entry: Any) -> tuple[mx.array | None, mx.array | None]:
    conv = getattr(entry, "conv_state", None)
    ssm = getattr(entry, "ssm_state", None)
    if isinstance(conv, mx.array) or isinstance(ssm, mx.array):
        return (
            conv if isinstance(conv, mx.array) else None,
            ssm if isinstance(ssm, mx.array) else None,
        )
    s0 = _read_slot(entry, 0)
    s1 = _read_slot(entry, 1)
    return (
        s0 if isinstance(s0, mx.array) else None,
        s1 if isinstance(s1, mx.array) else None,
    )


def _write_gdn_pair(entry: Any, conv: mx.array | None, ssm: mx.array | None) -> None:
    if hasattr(entry, "conv_state") or hasattr(entry, "ssm_state"):
        if conv is not None and hasattr(entry, "conv_state"):
            entry.conv_state = conv
        if ssm is not None and hasattr(entry, "ssm_state"):
            entry.ssm_state = ssm
        return
    if hasattr(entry, "__setitem__") and _entry_slot_count(entry) >= 2:
        if conv is not None:
            entry[0] = conv
        if ssm is not None:
            entry[1] = ssm
        return
    state = getattr(entry, "state", None)
    if isinstance(state, (list, tuple)) and len(state) >= 2:
        updated = list(state)
        if conv is not None:
            updated[0] = conv
        if ssm is not None:
            updated[1] = ssm
        entry.state = updated
        return
    if hasattr(entry, "state"):
        entry.state = [conv, ssm]


def _read_ple_pair(entry: Any) -> tuple[mx.array | None, mx.array | None]:
    if isinstance(entry, mx.array):
        return entry, None
    if isinstance(entry, Mapping):
        c = entry.get("conv_history", entry.get("conv_state"))
        n = entry.get("ngram_tail_tokens", entry.get("ngram_tokens"))
        return (
            c if isinstance(c, mx.array) else None,
            n if isinstance(n, mx.array) else None,
        )
    if isinstance(entry, tuple) and len(entry) == 2:
        c, n = entry
        return (
            c if isinstance(c, mx.array) else None,
            n if isinstance(n, mx.array) else None,
        )
    conv_attr = getattr(entry, "conv_history", None)
    ng_attr = getattr(entry, "ngram_tail_tokens", None)
    if isinstance(conv_attr, mx.array) or isinstance(ng_attr, mx.array):
        return (
            conv_attr if isinstance(conv_attr, mx.array) else None,
            ng_attr if isinstance(ng_attr, mx.array) else None,
        )
    if _entry_slot_count(entry) >= 4:
        c = _read_slot(entry, PLE_CONV_SLOT)
        n = _read_slot(entry, PLE_NGRAM_SLOT)
        return (
            c if isinstance(c, mx.array) else None,
            n if isinstance(n, mx.array) else None,
        )
    return None, None


def _write_ple_pair(
    entry: Any, conv_hist: mx.array | None, ngram_tail: mx.array | None
) -> None:
    if _entry_slot_count(entry) >= 4 and hasattr(entry, "__setitem__"):
        if conv_hist is not None:
            entry[PLE_CONV_SLOT] = conv_hist
        if ngram_tail is not None:
            entry[PLE_NGRAM_SLOT] = ngram_tail
        return
    if _entry_slot_count(entry) >= 4 and hasattr(entry, "state"):
        updated = list(entry.state)
        if conv_hist is not None:
            updated[PLE_CONV_SLOT] = conv_hist
        if ngram_tail is not None:
            updated[PLE_NGRAM_SLOT] = ngram_tail
        entry.state = updated
        return
    if conv_hist is not None and hasattr(entry, "conv_history"):
        entry.conv_history = conv_hist
    if ngram_tail is not None and hasattr(entry, "ngram_tail_tokens"):
        entry.ngram_tail_tokens = ngram_tail


def _invalidate_qsa_rot8_adapters(entry: Any, *, from_block: int = 0) -> None:
    """Clear stale rotated-INT8 indexer adapter mirrors on a QSA cache entry."""
    inv = getattr(entry, "_invalidate_rot8_adapters", None)
    if callable(inv):
        inv(from_block=int(from_block))
        return
    adapters = getattr(entry, "__dict__", {}).get("_rot8_adapters")
    if isinstance(adapters, dict) and adapters:
        if from_block <= 0:
            for item in adapters.values():
                adapter = item[0] if isinstance(item, (list, tuple)) else item
                reset = getattr(adapter, "reset", None)
                if callable(reset):
                    reset()
            adapters.clear()
            entry._rot8_generation = int(entry.__dict__.get("_rot8_generation", 0)) + 1
        else:
            for key, item in list(adapters.items()):
                adapter = item[0] if isinstance(item, (list, tuple)) else item
                committed = int(getattr(adapter, "committed_blocks", 0) or 0)
                if committed > from_block:
                    reset = getattr(adapter, "reset", None)
                    if callable(reset):
                        reset()
                    del adapters[key]


def _make_qsa_pool_fn(
    indexer: Any, qsa_cache: Any
) -> Callable[[mx.array, int, int], mx.array] | None:
    if indexer is None:
        return None
    if hasattr(indexer, "_pool_keys_eager"):
        def _pool(fresh: mx.array, nb_old: int, nb_total: int) -> mx.array:
            ratio = int(getattr(indexer, "ratio", DEFAULT_QSA_BLOCK_SIZE) or DEFAULT_QSA_BLOCK_SIZE)
            span_start = nb_old * ratio
            delta_fn = getattr(indexer, "_vision_rope_delta_for_span", None)
            rope_delta = int(delta_fn(span_start)) if callable(delta_fn) else 0
            prep_ok = getattr(indexer, "_prepare_kernel_supported", None)
            pos_ids = getattr(qsa_cache, "position_ids", None)
            if (
                pos_ids is None
                and (rope_delta == 0 or (rope_delta % ratio) == 0)
                and callable(prep_ok)
                and prep_ok(
                    fresh,
                    indexer.k_layernorm.weight,
                    expected_ndim=3,
                    pos_start=span_start,
                )
            ):
                from mtplx.kernels.qsa_indexer_prepare import (
                    qsa_indexer_pool_keys_metal,
                )

                return qsa_indexer_pool_keys_metal(
                    fresh,
                    indexer.k_layernorm.weight,
                    indexer._inv_freq,
                    block_start=nb_old + (rope_delta // ratio),
                    compress_ratio=ratio,
                    eps=indexer.rms_norm_eps,
                    attention_scaling=indexer._rope_attention_scaling,
                )
            return indexer._pool_keys_eager(fresh, nb_old, nb_total, cache=qsa_cache)

        return _pool
    if callable(indexer):
        return indexer
    return None


def extract_qwen4_cache_topology(
    cache: Sequence[Any] | None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(gdn_indices, ple_indices, qsa_indices)`` for ``cache``.

    Qwen4-35B-A3B yields 30 GDN, 1 PLE (layer 1), 10 QSA.
    Flash-Next yields 36 GDN, 1 PLE (layer 1), 12 QSA.
    Plain KV caches yield ``((), (), ())``.
    """
    gdn_idxs: list[int] = []
    ple_idxs: list[int] = []
    qsa_idxs: list[int] = []
    for idx, entry in enumerate(cache or ()):
        if entry is None:
            continue
        if _entry_is_qsa(entry):
            qsa_idxs.append(idx)
            continue
        if not _entry_is_trimmable(entry):
            conv, ssm = _read_gdn_pair(entry)
            if conv is not None or ssm is not None or _entry_slot_count(entry) >= 2:
                gdn_idxs.append(idx)
            ple_conv, ple_ng = _read_ple_pair(entry)
            if (
                ple_conv is not None
                or ple_ng is not None
                or _entry_slot_count(entry) >= 4
            ):
                ple_idxs.append(idx)
        else:
            if (
                getattr(entry, "conv_history", None) is not None
                or getattr(entry, "ngram_tail_tokens", None) is not None
            ):
                ple_idxs.append(idx)
    return tuple(gdn_idxs), tuple(ple_idxs), tuple(qsa_idxs)


def _fold_single_gdn_layer(
    prior_conv: mx.array | None,
    prior_ssm: mx.array | None,
    capture: Mapping[str, Any] | None,
    fold_rows: int,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None,
) -> tuple[mx.array | None, mx.array | None, int]:
    """Fold one GDN layer's ``(conv_state, ssm_state)`` strictly along accepted rows."""
    fold = int(fold_rows)
    if capture is None or fold == 0:
        return (
            _clone_array(prior_conv) if prior_conv is not None else None,
            _clone_array(prior_ssm) if prior_ssm is not None else None,
            0,
        )

    tree_captured = bool(capture.get("tree_captured", False))
    replay_fn = capture.get("replay_fn")
    qkv = capture.get("qkv")
    conv_states = capture.get("conv_states")
    states = capture.get("states")

    row_source = qkv if isinstance(qkv, mx.array) else conv_states
    if row_source is None and isinstance(states, mx.array):
        row_source = states
    if row_source is None:
        raise ValueError("GDN capture lacks row tensor (qkv, conv_states, or states)")

    indices, mask_bits = _resolve_accepted_indices(
        int(row_source.shape[1]), fold, retained_row_mask
    )
    contiguous = _is_contiguous_prefix(indices)

    if isinstance(qkv, mx.array) and (not contiguous or conv_states is None):
        if prior_conv is None:
            keep_len = int(capture.get("conv_keep", 3))
            base_conv = mx.zeros(
                (int(qkv.shape[0]), keep_len, int(qkv.shape[2])), dtype=qkv.dtype
            )
        else:
            keep_len = int(prior_conv.shape[1])
            base_conv = prior_conv
        kept_qkv = _select_rows_axis(qkv, indices, axis=1)
        out_conv = _shift_history_window(base_conv, kept_qkv, keep_len, axis=1)
    elif isinstance(conv_states, mx.array):
        if not contiguous and not tree_captured:
            raise ValueError(
                "non-contiguous retained_row_mask requires raw qkv or tree_captured=True GDN conv_states"
            )
        capture_start = int(capture.get("capture_start", 0))
        sel = indices[-1] - capture_start
        if sel < 0 or sel >= int(conv_states.shape[1]):
            raise IndexError(
                f"GDN conv_states index {sel} out of bounds for width {conv_states.shape[1]}"
            )
        out_conv = _clone_array(conv_states[:, sel, :, :])
    else:
        out_conv = _clone_array(prior_conv) if prior_conv is not None else None

    if callable(replay_fn):
        out_ssm = _clone_array(replay_fn(prior_ssm, indices))
    elif isinstance(states, mx.array):
        if not contiguous and not tree_captured:
            raise ValueError(
                "non-contiguous retained_row_mask requires replay_fn or tree_captured=True GDN states"
            )
        capture_start = int(capture.get("capture_start", 0))
        sel = indices[-1] - capture_start
        if sel < 0 or sel >= int(states.shape[1]):
            raise IndexError(
                f"GDN states index {sel} out of bounds for width {states.shape[1]}"
            )
        out_ssm = _clone_array(states[:, sel, :, :, :])
    elif "tape" in capture:
        if not contiguous:
            raise ValueError(
                "non-contiguous retained_row_mask cannot use linear GDN tape replay"
            )
        from .gdn_capture import _linear_gated_delta_from_conv_tape_replay

        replayed = _linear_gated_delta_from_conv_tape_replay(
            capture["tape"],
            capture["conv_out"],
            capture["g"],
            capture["state_in"],
            capture.get("gdn_meta", capture.get("gdn")),
            steps=indices[-1] + 1,
        )
        if replayed is None:
            raise RuntimeError("GDN tape replay returned None during reply fold")
        out_ssm = _clone_array(replayed)
    else:
        out_ssm = _clone_array(prior_ssm) if prior_ssm is not None else None

    return out_conv, out_ssm, mask_bits


def fold_reply_boundary_state(
    gdn_caches: Mapping[int, Any] | Sequence[Any] | None,
    ple_conv_state: Mapping[int, Any] | Sequence[Any] | mx.array | None,
    qsa_indexer_caches: Mapping[int, Any] | Sequence[Any] | None,
    fold_rows: int = 0,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None = None,
    *,
    token_count: int | None = None,
    gdn_captures: Mapping[int, Mapping[str, Any]] | None = None,
    ple_accepted_rows: Mapping[int, mx.array] | mx.array | None = None,
    ple_accepted_token_ids: Mapping[int, mx.array | Sequence[int]] | mx.array | Sequence[int] | None = None,
    ple_ngram_tail: Mapping[int, mx.array] | mx.array | None = None,
    qsa_new_keys: Mapping[int, mx.array] | None = None,
    qsa_new_position_ids: Mapping[int, mx.array] | None = None,
    qsa_indexers: Mapping[int, Any] | Sequence[Any] | None = None,
    block_size: int = DEFAULT_QSA_BLOCK_SIZE,
    eos_id: int = 0,
) -> ReplyFoldSnapshot:
    """Fold GDN, PLE, and QSA pending states across an assistant reply boundary.

    Works identically for:
    * Zero-re-forward speculative fold (``fold_rows > 0`` with optional
      ``retained_row_mask`` over linear or tree verify captures).
    * Already-committed turn-end snapshot (``fold_rows == 0``, no extra rows:
      captures exact cloned GDN states, PLE conv + n-gram tail, and any
      incomplete QSA ``offset % block_size`` raw keys, completing any lagging
      unpooled blocks modulo ``block_size``).
    * Models without PLE or QSA (empty dicts for absent components).
    """
    fold = int(fold_rows)
    if fold < 0:
        raise ValueError(f"fold_rows must be non-negative, got {fold}")

    gdn_map = _as_layer_map(gdn_caches)
    qsa_map = _as_layer_map(qsa_indexer_caches)
    indexer_map = _as_layer_map(qsa_indexers)
    cap_map = {int(k): v for k, v in (gdn_captures or {}).items() if v is not None}

    if isinstance(ple_conv_state, mx.array):
        ple_map: dict[int, Any] = {1: ple_conv_state}
    else:
        ple_map = _as_layer_map(ple_conv_state)

    ple_rows_map: dict[int, mx.array] = {}
    if isinstance(ple_accepted_rows, Mapping):
        ple_rows_map = {int(k): v for k, v in ple_accepted_rows.items() if v is not None}
    elif isinstance(ple_accepted_rows, mx.array):
        target_key = next(iter(ple_map), 1)
        ple_rows_map = {target_key: ple_accepted_rows}

    ple_ids_map: dict[int, Any] = {}
    if isinstance(ple_accepted_token_ids, Mapping):
        ple_ids_map = {
            int(k): v for k, v in ple_accepted_token_ids.items() if v is not None
        }
    elif ple_accepted_token_ids is not None:
        target_keys = list(ple_map.keys()) or list(ple_rows_map.keys()) or [1]
        for k in target_keys:
            ple_ids_map[k] = ple_accepted_token_ids

    ple_ng_override: dict[int, mx.array] = {}
    if isinstance(ple_ngram_tail, Mapping):
        ple_ng_override = {int(k): v for k, v in ple_ngram_tail.items() if v is not None}
    elif isinstance(ple_ngram_tail, mx.array):
        target_key = next(iter(ple_map), 1)
        ple_ng_override = {target_key: ple_ngram_tail}

    qsa_new_map = {
        int(k): v for k, v in (qsa_new_keys or {}).items() if v is not None
    }
    qsa_pos_map = {
        int(k): v for k, v in (qsa_new_position_ids or {}).items() if v is not None
    }

    retained_bits = 0
    mask_bits_set = False

    def _record_bits(bits: int) -> None:
        nonlocal retained_bits, mask_bits_set
        if not mask_bits_set:
            retained_bits = int(bits)
            mask_bits_set = True

    # 1. GDN recurrent states (conv_state + ssm_state).
    gdn_conv_out: dict[int, mx.array] = {}
    gdn_ssm_out: dict[int, mx.array] = {}
    for idx in sorted(set(gdn_map) | set(cap_map)):
        entry = gdn_map.get(idx)
        prior_conv, prior_ssm = (
            _read_gdn_pair(entry) if entry is not None else (None, None)
        )
        cap = cap_map.get(idx)
        out_conv, out_ssm, bits = _fold_single_gdn_layer(
            prior_conv, prior_ssm, cap, fold, retained_row_mask
        )
        if cap is not None and fold > 0:
            _record_bits(bits)
        if out_conv is not None:
            gdn_conv_out[idx] = out_conv
        if out_ssm is not None:
            gdn_ssm_out[idx] = out_ssm

    # 2. PLE conv history + trigram/n-gram tail token IDs.
    ple_conv_out: dict[int, mx.array] = {}
    ple_ng_out: dict[int, mx.array] = {}
    all_ple_idxs = sorted(
        set(ple_map) | set(ple_rows_map) | set(ple_ng_override)
    )
    for idx in all_ple_idxs:
        entry = ple_map.get(idx)
        prior_hist, prior_ng = (
            _read_ple_pair(entry) if entry is not None else (None, None)
        )
        if idx in ple_ng_override:
            prior_ng = ple_ng_override[idx]
        acc_rows = ple_rows_map.get(idx)
        acc_ids = ple_ids_map.get(idx)
        layer_fold = fold if (acc_rows is not None or acc_ids is not None) else 0
        if layer_fold > 0:
            if acc_rows is not None:
                _, bits = _resolve_accepted_indices(
                    int(acc_rows.shape[1]), layer_fold, retained_row_mask
                )
                _record_bits(bits)
            elif acc_ids is not None:
                n_ids = (
                    int(acc_ids.shape[-1])
                    if isinstance(acc_ids, mx.array)
                    else len(acc_ids)
                )
                _, bits = _resolve_accepted_indices(n_ids, layer_fold, retained_row_mask)
                _record_bits(bits)
        if acc_rows is not None or prior_hist is not None:
            folded_hist = fold_ple_conv_history(
                prior_hist,
                acc_rows,
                layer_fold if acc_rows is not None else 0,
                retained_row_mask if acc_rows is not None else None,
            )
            if isinstance(folded_hist, mx.array):
                ple_conv_out[idx] = folded_hist
        if acc_ids is not None or prior_ng is not None:
            folded_ng = fold_ple_ngram_tail(
                prior_ng,
                acc_ids,
                layer_fold if acc_ids is not None else 0,
                retained_row_mask if acc_ids is not None else None,
                eos_id=eos_id,
            )
            if folded_ng is not None:
                ple_ng_out[idx] = folded_ng

    # 3. QSA sparse indexer pending block keys (mod block_size) + completed blocks.
    qsa_pending_out: dict[int, mx.array] = {}
    qsa_pcount_out: dict[int, int] = {}
    qsa_completed_out: dict[int, mx.array] = {}
    qsa_bstart_out: dict[int, int] = {}
    qsa_bsize_out: dict[int, int] = {}
    qsa_ppos_out: dict[int, mx.array] = {}
    qsa_vis_out: dict[int, int] = {}
    inferred_token_count: int | None = None

    for idx in sorted(set(qsa_map) | set(qsa_new_map)):
        q_entry = qsa_map.get(idx)
        bsize = int(
            getattr(q_entry, "ratio", block_size) if q_entry is not None else block_size
        )
        bsize = max(1, bsize)
        new_k = qsa_new_map.get(idx)
        new_p = qsa_pos_map.get(idx)

        if q_entry is not None and isinstance(q_entry, Mapping):
            prior_pending = q_entry.get("pending_keys")
            prior_count = int(q_entry.get("pending_count", 0) or 0)
            nb_base = int(q_entry.get("block_start", 0) or 0)
            prior_pos = q_entry.get("pending_position_ids")
            vis_end = int(q_entry.get("vision_table_end", 0) or 0)
            base_off = nb_base * bsize + prior_count
            lagging_keys = None
        elif q_entry is not None:
            raw_keys = getattr(q_entry, "raw_keys", None)
            base_off = _entry_int_offset(q_entry)
            if token_count is not None and new_k is None:
                # Committed snapshot at explicit boundary position <= raw capacity.
                base_off = int(token_count)
            pooled_len_raw = getattr(q_entry, "pooled_len", None)
            max_pooled = max(0, base_off) // bsize
            if pooled_len_raw is None:
                nb_base = max_pooled
            else:
                nb_base = min(int(pooled_len_raw), max_pooled)
            unpooled_start = nb_base * bsize
            tail_start = max_pooled * bsize
            raw_cap = (
                int(raw_keys.shape[1])
                if isinstance(raw_keys, mx.array) and raw_keys.ndim == 3
                else 0
            )
            pos_ids = getattr(q_entry, "position_ids", None)
            pos_cap = (
                int(pos_ids.shape[1])
                if isinstance(pos_ids, mx.array) and pos_ids.ndim >= 2
                else 0
            )
            vis_end = int(getattr(q_entry, "_vision_table_end", 0) or 0)
            if unpooled_start < tail_start and base_off <= raw_cap:
                # Cache holds already-written full raw blocks not yet pooled.
                lagging_keys = raw_keys[:, unpooled_start:base_off, :]
                prior_pending = None
                prior_count = 0
                prior_pos = (
                    pos_ids[:, unpooled_start:base_off]
                    if pos_ids is not None and base_off <= pos_cap
                    else None
                )
            elif tail_start < base_off <= raw_cap:
                lagging_keys = None
                prior_pending = raw_keys[:, tail_start:base_off, :]
                prior_count = base_off - tail_start
                prior_pos = (
                    pos_ids[:, tail_start:base_off]
                    if pos_ids is not None and base_off <= pos_cap
                    else None
                )
            else:
                lagging_keys = None
                prior_pending = (
                    mx.zeros(
                        (int(raw_keys.shape[0]), 0, int(raw_keys.shape[2])),
                        dtype=raw_keys.dtype,
                    )
                    if isinstance(raw_keys, mx.array) and raw_keys.ndim == 3
                    else None
                )
                prior_count = 0
                prior_pos = None
        else:
            prior_pending = None
            prior_count = 0
            nb_base = 0
            prior_pos = None
            vis_end = 0
            base_off = 0
            lagging_keys = None

        layer_fold = fold if new_k is not None else 0
        kept_new_p: mx.array | None = None
        if layer_fold > 0 and new_k is not None:
            indices, bits = _resolve_accepted_indices(
                int(new_k.shape[1]), layer_fold, retained_row_mask
            )
            _record_bits(bits)
            kept_new_k = _select_rows_axis(new_k, indices, axis=1)
            if new_p is not None:
                np_arr = new_p.astype(mx.int32)
                if np_arr.ndim == 3:
                    np_arr = np_arr[:, 0, :]
                kept_new_p = _select_rows_axis(np_arr, indices, axis=1)
        else:
            kept_new_k = None

        pool_cache = q_entry
        if (
            kept_new_p is not None
            and q_entry is not None
            and not isinstance(q_entry, Mapping)
            and isinstance(getattr(q_entry, "position_ids", None), mx.array)
        ):
            cur_pos_ids = q_entry.position_ids
            if int(cur_pos_ids.shape[1]) >= base_off:
                pool_cache = SimpleNamespace(
                    position_ids=mx.concatenate(
                        [cur_pos_ids[:, :base_off], kept_new_p], axis=1
                    )
                )
        pool_fn = _make_qsa_pool_fn(indexer_map.get(idx), pool_cache)

        if lagging_keys is not None:
            combined_new = (
                mx.concatenate([lagging_keys, kept_new_k], axis=1)
                if kept_new_k is not None
                else lagging_keys
            )
            res = fold_qsa_pending_indexer_keys(
                None,
                0,
                combined_new,
                int(combined_new.shape[1]),
                block_size=bsize,
                block_start=nb_base,
                pool_fn=pool_fn,
            )
            folded_pos = _fold_qsa_position_ids(
                prior_pos,
                int(prior_pos.shape[1]) if prior_pos is not None else 0,
                new_p,
                layer_fold if new_p is not None else 0,
                bsize,
                retained_row_mask if new_p is not None else None,
            )
        else:
            res = fold_qsa_pending_indexer_keys(
                prior_pending,
                prior_count,
                new_k,
                layer_fold,
                block_size=bsize,
                retained_row_mask=retained_row_mask if new_k is not None else None,
                block_start=nb_base,
                pool_fn=pool_fn,
            )
            folded_pos = _fold_qsa_position_ids(
                prior_pos,
                prior_count,
                new_p,
                layer_fold if new_p is not None else 0,
                bsize,
                retained_row_mask if new_p is not None else None,
            )

        qsa_pcount_out[idx] = int(res.pending_count)
        qsa_bstart_out[idx] = int(nb_base)
        qsa_bsize_out[idx] = int(bsize)
        if res.pending_keys is not None:
            qsa_pending_out[idx] = res.pending_keys
        if res.completed_blocks is not None:
            qsa_completed_out[idx] = res.completed_blocks
        if folded_pos is not None and int(folded_pos.shape[1]) == int(res.pending_count):
            if res.pending_count > 0:
                qsa_ppos_out[idx] = folded_pos
        if vis_end > 0:
            qsa_vis_out[idx] = vis_end

        end_off = base_off + layer_fold
        if inferred_token_count is None:
            inferred_token_count = end_off

    if not mask_bits_set and fold > 0:
        if retained_row_mask is None:
            retained_bits = (1 << fold) - 1
        elif isinstance(retained_row_mask, int):
            selected = [
                i for i in range(retained_row_mask.bit_length())
                if (retained_row_mask >> i) & 1
            ]
            for i in selected[:fold]:
                retained_bits |= 1 << i
        else:
            total = (
                int(retained_row_mask.shape[0])
                if isinstance(retained_row_mask, mx.array)
                else len(retained_row_mask)
            )
            _, retained_bits = _resolve_accepted_indices(total, fold, retained_row_mask)

    resolved_tokens = (
        int(token_count)
        if token_count is not None
        else int(inferred_token_count or 0)
    )
    return ReplyFoldSnapshot(
        token_count=resolved_tokens,
        gdn_conv_states=gdn_conv_out,
        gdn_ssm_states=gdn_ssm_out,
        ple_conv_history=ple_conv_out,
        ple_ngram_tail_tokens=ple_ng_out,
        qsa_pending_block_keys=qsa_pending_out,
        qsa_pending_count=qsa_pcount_out,
        qsa_completed_blocks=qsa_completed_out,
        retained_mask_bits=int(retained_bits),
        schema_version=REPLY_FOLD_SCHEMA_VERSION,
        qsa_block_start=qsa_bstart_out,
        qsa_block_size=qsa_bsize_out,
        qsa_pending_position_ids=qsa_ppos_out,
        qsa_vision_table_end=qsa_vis_out,
    )


def fold_cache_reply_boundary(
    cache: Sequence[Any] | None,
    *,
    token_count: int | None = None,
    fold_rows: int = 0,
    retained_row_mask: Sequence[bool] | Sequence[int] | mx.array | int | None = None,
    gdn_captures: Mapping[int, Mapping[str, Any]] | None = None,
    ple_accepted_rows: Mapping[int, mx.array] | mx.array | None = None,
    ple_accepted_token_ids: Mapping[int, mx.array | Sequence[int]] | mx.array | Sequence[int] | None = None,
    qsa_new_keys: Mapping[int, mx.array] | None = None,
    qsa_new_position_ids: Mapping[int, mx.array] | None = None,
    qsa_indexers: Mapping[int, Any] | Sequence[Any] | None = None,
    block_size: int = DEFAULT_QSA_BLOCK_SIZE,
    eos_id: int = 0,
    respect_env: bool = True,
) -> ReplyFoldSnapshot | None:
    """Convenience entry point accepting a model's full per-layer ``cache`` list.

    Returns None when disabled (with ``respect_env=True``) or when ``cache``
    has no GDN, PLE, or QSA entries (e.g. dense KV-only models).
    """
    if respect_env and not reply_boundary_fold_enabled():
        return None
    if not cache:
        return None
    gdn_idxs, ple_idxs, qsa_idxs = extract_qwen4_cache_topology(cache)
    if not (gdn_idxs or ple_idxs or qsa_idxs):
        return None
    return fold_reply_boundary_state(
        {i: cache[i] for i in gdn_idxs},
        {i: cache[i] for i in ple_idxs},
        {i: cache[i] for i in qsa_idxs},
        fold_rows=fold_rows,
        retained_row_mask=retained_row_mask,
        token_count=token_count,
        gdn_captures=gdn_captures,
        ple_accepted_rows=ple_accepted_rows,
        ple_accepted_token_ids=ple_accepted_token_ids,
        qsa_new_keys=qsa_new_keys,
        qsa_new_position_ids=qsa_new_position_ids,
        qsa_indexers=qsa_indexers,
        block_size=block_size,
        eos_id=eos_id,
    )


def _restore_qsa_layer(
    entry: Any,
    *,
    token_count: int,
    block_size: int,
    block_start: int,
    pending_count: int,
    pending_keys: mx.array | None,
    completed_blocks: mx.array | None,
    pending_pos: mx.array | None,
    vision_table_end: int | None,
) -> None:
    """Restore one QSA cache entry's completed blocks, pending tail, and M-RoPE state."""
    bsize = max(1, int(block_size))
    pcount = max(0, int(pending_count))
    n_comp = int(completed_blocks.shape[1]) if completed_blocks is not None else 0
    nb_start = max(0, int(block_start))
    nb_after_comp = nb_start + n_comp
    if token_count > 0:
        target_pooled = int(token_count) // bsize
        tail_start = target_pooled * bsize
        target_offset = tail_start + pcount
    else:
        target_pooled = nb_after_comp
        tail_start = target_pooled * bsize
        target_offset = tail_start + pcount

    # Always clone buffers before slice-assigning so snapshot tensors and
    # prior cache donors are never mutated in place.
    if completed_blocks is not None and n_comp > 0:
        comp_copy = _clone_array(completed_blocks)
        cur_pooled = getattr(entry, "pooled", None)
        need_blocks = max(nb_after_comp, target_pooled)
        if cur_pooled is None:
            buf = mx.zeros(
                (int(comp_copy.shape[0]), need_blocks, int(comp_copy.shape[2])),
                dtype=comp_copy.dtype,
            )
            buf[:, nb_start:nb_after_comp, :] = comp_copy
            entry.pooled = buf
        else:
            cur_cap = int(cur_pooled.shape[1])
            cap = max(cur_cap, need_blocks)
            if cur_cap < cap:
                buf = mx.zeros(
                    (int(cur_pooled.shape[0]), cap, int(cur_pooled.shape[2])),
                    dtype=cur_pooled.dtype,
                )
                keep_old = min(cur_cap, nb_start)
                if keep_old > 0:
                    buf[:, :keep_old, :] = cur_pooled[:, :keep_old, :]
            else:
                buf = _clone_array(cur_pooled)
            if comp_copy.dtype != buf.dtype:
                comp_copy = comp_copy.astype(buf.dtype)
            buf[:, nb_start:nb_after_comp, :] = comp_copy
            if cap > target_pooled:
                buf[:, target_pooled:cap, :] = 0
            entry.pooled = buf
    else:
        cur_pooled = getattr(entry, "pooled", None)
        if isinstance(cur_pooled, mx.array) and int(cur_pooled.shape[1]) > target_pooled:
            buf = _clone_array(cur_pooled)
            buf[:, target_pooled : int(cur_pooled.shape[1]), :] = 0
            entry.pooled = buf

    if not getattr(entry, "fixed_capacity", False) and hasattr(entry, "pooled_len"):
        cur_pooled = getattr(entry, "pooled", None)
        if isinstance(cur_pooled, mx.array):
            entry.pooled_len = min(int(cur_pooled.shape[1]), target_pooled)
        else:
            entry.pooled_len = 0

    if pending_keys is not None and pcount > 0:
        pend_copy = _clone_array(pending_keys[:, :pcount, :])
        cur_raw = getattr(entry, "raw_keys", None)
        if cur_raw is None:
            buf = mx.zeros(
                (int(pend_copy.shape[0]), target_offset, int(pend_copy.shape[2])),
                dtype=pend_copy.dtype,
            )
            buf[:, tail_start:target_offset, :] = pend_copy
            entry.raw_keys = buf
        else:
            cur_cap = int(cur_raw.shape[1])
            cap = max(cur_cap, target_offset)
            if cur_cap < cap:
                buf = mx.zeros(
                    (int(cur_raw.shape[0]), cap, int(cur_raw.shape[2])),
                    dtype=cur_raw.dtype,
                )
                keep_old = min(cur_cap, tail_start)
                if keep_old > 0:
                    buf[:, :keep_old, :] = cur_raw[:, :keep_old, :]
            else:
                buf = _clone_array(cur_raw)
            if pend_copy.dtype != buf.dtype:
                pend_copy = pend_copy.astype(buf.dtype)
            buf[:, tail_start:target_offset, :] = pend_copy
            if cap > target_offset:
                buf[:, target_offset:cap, :] = 0
            entry.raw_keys = buf
    else:
        cur_raw = getattr(entry, "raw_keys", None)
        if isinstance(cur_raw, mx.array) and int(cur_raw.shape[1]) > target_offset:
            buf = _clone_array(cur_raw)
            buf[:, target_offset : int(cur_raw.shape[1]), :] = 0
            entry.raw_keys = buf

    if pending_pos is not None and pcount > 0:
        pos_copy = _clone_array(pending_pos[:, :pcount].astype(mx.int32))
        cur_pos = getattr(entry, "position_ids", None)
        if cur_pos is None:
            pbuf = mx.zeros((int(pos_copy.shape[0]), target_offset), dtype=mx.int32)
            pbuf[:, tail_start:target_offset] = pos_copy
            entry.position_ids = pbuf
        else:
            cur_cap = int(cur_pos.shape[1])
            cap = max(cur_cap, target_offset)
            if cur_cap < cap:
                pbuf = mx.zeros((int(cur_pos.shape[0]), cap), dtype=mx.int32)
                keep_old = min(cur_cap, tail_start)
                if keep_old > 0:
                    pbuf[:, :keep_old] = cur_pos[:, :keep_old]
            else:
                pbuf = _clone_array(cur_pos)
            pbuf[:, tail_start:target_offset] = pos_copy
            if cap > target_offset:
                pbuf[:, target_offset:cap] = 0
            entry.position_ids = pbuf
    elif isinstance(getattr(entry, "position_ids", None), mx.array):
        cur_pos = entry.position_ids
        if int(cur_pos.shape[1]) > target_offset:
            pbuf = _clone_array(cur_pos)
            pbuf[:, target_offset : int(cur_pos.shape[1])] = 0
            entry.position_ids = pbuf

    if vision_table_end is not None and hasattr(entry, "_vision_table_end"):
        entry._vision_table_end = int(vision_table_end)

    if hasattr(entry, "pooled_f32_t"):
        entry.pooled_f32_t = None
    if hasattr(entry, "_spec_stack"):
        entry._spec_stack = []
    if hasattr(entry, "_reserved_raw_capacity") and isinstance(
        getattr(entry, "raw_keys", None), mx.array
    ):
        entry._reserved_raw_capacity = max(
            int(getattr(entry, "_reserved_raw_capacity", 0) or 0),
            int(entry.raw_keys.shape[1]),
        )
    if hasattr(entry, "_reserved_pooled_capacity") and isinstance(
        getattr(entry, "pooled", None), mx.array
    ):
        entry._reserved_pooled_capacity = max(
            int(getattr(entry, "_reserved_pooled_capacity", 0) or 0),
            int(entry.pooled.shape[1]),
        )

    # Always invalidate any stale rotated-INT8 indexer adapter frontier so
    # S-Mode resynchronizes cleanly with the restored pooled blocks.
    _invalidate_qsa_rot8_adapters(entry, from_block=0)


def restore_reply_boundary_state(
    snapshot: ReplyFoldSnapshot | Mapping[str, Any] | None,
    cache: Sequence[Any] | None = None,
    *,
    gdn_caches: Mapping[int, Any] | Sequence[Any] | None = None,
    ple_caches: Mapping[int, Any] | Sequence[Any] | None = None,
    qsa_caches: Mapping[int, Any] | Sequence[Any] | None = None,
) -> bool:
    """Restore a :class:`ReplyFoldSnapshot` into live model caches without aliasing.

    Accepts either a full per-layer ``cache`` list or explicit component maps
    (``gdn_caches``, ``ple_caches``, ``qsa_caches``). Safely handles older or
    partial snapshot dicts that omit PLE or QSA fields, and invalidates stale
    rotated-INT8 indexer adapters on every touched QSA cache.

    Returns True if at least one layer was updated.
    """
    if snapshot is None:
        return False
    snap = ReplyFoldSnapshot.from_dict(snapshot)
    if snap.is_empty:
        return False

    full_map = _as_layer_map(cache)
    gdn_map = _as_layer_map(gdn_caches) if gdn_caches is not None else full_map
    ple_map = _as_layer_map(ple_caches) if ple_caches is not None else full_map
    qsa_map = _as_layer_map(qsa_caches) if qsa_caches is not None else full_map
    updated = False

    # 1. Restore GDN conv + SSM states.
    for idx in sorted(set(snap.gdn_conv_states) | set(snap.gdn_ssm_states)):
        entry = gdn_map.get(idx)
        if entry is None:
            continue
        conv = (
            _clone_array(snap.gdn_conv_states[idx])
            if idx in snap.gdn_conv_states
            else None
        )
        ssm = (
            _clone_array(snap.gdn_ssm_states[idx])
            if idx in snap.gdn_ssm_states
            else None
        )
        _write_gdn_pair(entry, conv, ssm)
        if getattr(entry, "_mtplx_verify_rows", None) is not None:
            entry._mtplx_verify_rows = None
        updated = True

    # 2. Restore PLE conv history + n-gram tail token IDs.
    for idx in sorted(set(snap.ple_conv_history) | set(snap.ple_ngram_tail_tokens)):
        entry = ple_map.get(idx)
        if entry is None:
            continue
        conv_hist = (
            _clone_array(snap.ple_conv_history[idx])
            if idx in snap.ple_conv_history
            else None
        )
        ng_tail = (
            _clone_array(snap.ple_ngram_tail_tokens[idx])
            if idx in snap.ple_ngram_tail_tokens
            else None
        )
        _write_ple_pair(entry, conv_hist, ng_tail)
        if getattr(entry, "_mtplx_verify_ple", None) is not None:
            entry._mtplx_verify_ple = None
        updated = True

    # 3. Restore QSA pending raw keys + newly completed pooled blocks.
    qsa_idxs = sorted(
        set(snap.qsa_pending_count)
        | set(snap.qsa_pending_block_keys)
        | set(snap.qsa_completed_blocks)
    )
    for idx in qsa_idxs:
        entry = qsa_map.get(idx)
        if entry is None:
            continue
        bsize = snap.qsa_block_size.get(
            idx, int(getattr(entry, "ratio", DEFAULT_QSA_BLOCK_SIZE) or DEFAULT_QSA_BLOCK_SIZE)
        )
        pending_k = snap.qsa_pending_block_keys.get(idx)
        pcount = snap.qsa_pending_count.get(
            idx,
            int(pending_k.shape[1]) if isinstance(pending_k, mx.array) else 0,
        )
        comp = snap.qsa_completed_blocks.get(idx)
        n_comp = int(comp.shape[1]) if isinstance(comp, mx.array) else 0
        default_bstart = max(0, (int(snap.token_count) // max(1, bsize)) - n_comp)
        bstart = snap.qsa_block_start.get(idx, default_bstart)
        _restore_qsa_layer(
            entry,
            token_count=int(snap.token_count),
            block_size=bsize,
            block_start=bstart,
            pending_count=pcount,
            pending_keys=pending_k,
            completed_blocks=comp,
            pending_pos=snap.qsa_pending_position_ids.get(idx),
            vision_table_end=snap.qsa_vision_table_end.get(idx),
        )
        updated = True

    return updated


def attach_reply_fold_to_aux(
    boundary_aux_state: dict[int, dict[Any, Any]] | None,
    snapshot: ReplyFoldSnapshot,
) -> dict[int, dict[Any, Any]]:
    """Return a copy of ``boundary_aux_state`` storing ``snapshot`` at ``token_count``."""
    out: dict[int, dict[Any, Any]] = {
        int(pos): dict(val)
        for pos, val in (boundary_aux_state or {}).items()
        if isinstance(val, Mapping)
    }
    pos = int(snapshot.token_count)
    slot = dict(out.get(pos) or {})
    slot[REPLY_FOLD_AUX_KEY] = snapshot.to_dict()
    out[pos] = slot
    return out


def extract_reply_fold_from_aux(
    boundary_aux_state: Mapping[int, Mapping[Any, Any]] | None,
    position: int,
) -> ReplyFoldSnapshot | None:
    """Extract a :class:`ReplyFoldSnapshot` from ``boundary_aux_state[position]``.

    Returns None for older boundary entries that contain no reply-fold payload.
    """
    if not isinstance(boundary_aux_state, Mapping):
        return None
    slot = boundary_aux_state.get(int(position))
    if not isinstance(slot, Mapping):
        return None
    raw = slot.get(REPLY_FOLD_AUX_KEY)
    if raw is None:
        return None
    return ReplyFoldSnapshot.from_dict(raw)


__all__ = [
    "DEFAULT_PLE_CONV_HIST_LEN",
    "DEFAULT_PLE_NGRAM_CONTEXT_LEN",
    "DEFAULT_QSA_BLOCK_SIZE",
    "PLE_CONV_SLOT",
    "PLE_NGRAM_SLOT",
    "QSAPendingFoldResult",
    "REPLY_BOUNDARY_FOLD_ENV",
    "REPLY_FOLD_AUX_KEY",
    "REPLY_FOLD_SCHEMA_VERSION",
    "ReplyFoldSnapshot",
    "attach_reply_fold_to_aux",
    "extract_qwen4_cache_topology",
    "extract_reply_fold_from_aux",
    "fold_cache_reply_boundary",
    "fold_ple_conv_history",
    "fold_ple_ngram_tail",
    "fold_qsa_pending_indexer_keys",
    "fold_reply_boundary_state",
    "reply_boundary_fold_enabled",
    "restore_reply_boundary_state",
]
