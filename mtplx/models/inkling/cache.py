"""Window state saved at a conversation boundary, including its physical write cursor; and the
rows a prompt read will reach, so its global banks are allocated once."""

import contextlib
import contextvars

import mlx.core as mx
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    RotatingKVCache,
)

_PROMPT_ROWS: contextvars.ContextVar = contextvars.ContextVar("inkling_prompt_rows", default=None)


@contextlib.contextmanager
def prompt_rows(rows):
    """The prompt read inside this block reaches ``rows`` tokens (``size_global_banks``)."""
    token = _PROMPT_ROWS.set(int(rows) if rows else None)
    try:
        yield
    finally:
        _PROMPT_ROWS.reset(token)


def _round_up(value, step):
    return -(-int(value) // step) * step


def size_global_banks(caches, rows):
    """Room for a forward of ``rows`` rows in every global visit's cache, allocated once.

    The stock cache grows a global visit by copying its whole history into a buffer a chunk
    longer, at every chunk of a prompt read: a 512-row chunk at history H copied 8 visits x H x
    4 KB, about 132 GB over a 64K read and 0.5 TB over a 128K one, and held the old buffer beside
    the new one while it did. A cache that would overflow is grown here instead, straight to the
    rows the read reaches (``prompt_rows``; else this forward's end) in whole ``BANK_STEP``
    steps: an empty one by allocating that capacity on its first write, one that holds rows by
    one copy into it, evaluated a visit at a time so one old buffer at most lives beside the new.
    The rows the attention reads are the same rows (class A); the fast path's ``prepare`` then
    finds its banks already in whole capacity steps and copies nothing at the decode start.
    Returns how many caches it grew."""
    from .fast.state import BANK_STEP

    target = _PROMPT_ROWS.get()
    grown = 0
    for kv in caches:
        if type(kv) is not KVCache:
            continue
        need = int(kv.offset) + int(rows)
        held = 0 if kv.keys is None else int(kv.keys.shape[2])
        if need <= held:
            continue
        capacity = _round_up(max(need, target or 0), BANK_STEP)
        if kv.keys is None:
            # The stock cache allocates ``step`` rows (a whole number of them) on its first write.
            kv.step = capacity
        else:
            k_shape = (*kv.keys.shape[:2], capacity, kv.keys.shape[3])
            v_shape = (*kv.values.shape[:2], capacity, kv.values.shape[3])
            keys, values = mx.zeros(k_shape, kv.keys.dtype), mx.zeros(v_shape, kv.values.dtype)
            keys[:, :, : kv.offset, :] = kv.keys[:, :, : kv.offset, :]
            values[:, :, : kv.offset, :] = kv.values[:, :, : kv.offset, :]
            mx.eval(keys, values)
            kv.keys, kv.values = keys, values
            kv.step = BANK_STEP
        grown += 1
    return grown


def settle_bank_steps(caches):
    """After the forward that allocated: later growth goes in ``BANK_STEP`` rows again."""
    from .fast.state import BANK_STEP

    for kv in caches:
        if type(kv) is KVCache and kv.step != BANK_STEP and kv.keys is not None:
            kv.step = BANK_STEP


class WindowCache(RotatingKVCache):
    # The same number of rows can describe different absolute positions and ring orders.
    requires_restore_meta = True
    # The session bank keeps a conversation of these caches once (``mtplx/one_copy.py``): a
    # lease on the live cache with its window rings and convolution tails as the anchor, never
    # views of the live buffers. Decode writes the global banks in place, and a view held by a
    # banked snapshot made that write copy every global visit's whole history: 32 KB a token
    # held twice at the decode start of a prompt and through every follow-up turn.
    one_copy_store = True
    # During a chunked prompt read the ring's state is the last window of a window + chunk - 1 row
    # buffer: a checkpoint left lazy pins that whole buffer (``generation._capture_gdn_boundary``
    # materializes a kept one).
    materialize_checkpoints = True

    def is_trimmable(self):
        # A short prefix is still present now, but may be overwritten by the time it is restored.
        return False

    @RotatingKVCache.state.getter
    def state(self):
        if self.keys is not None and self.keys.shape[2] > self.max_size:
            # Multi-token attention used these extra rows for its earliest queries. Only
            # the last window can be read by the first query after this checkpoint.
            return self.keys[:, :, -self.max_size :], self.values[
                :, :, -self.max_size :
            ]
        return super().state

    @RotatingKVCache.meta_state.getter
    def meta_state(self):
        return tuple(
            map(
                str,
                (self.keep, self.max_size, self.offset, min(self._idx, self.max_size)),
            )
        )


def _chronological_batch_rotating(kv: BatchRotatingKVCache):
    """Return chronological ``(keys, values)`` sliced to the valid prefix of ``kv``."""
    keys, values = kv.keys, kv.values
    if kv.rotated and keys.shape[2]:
        shift = kv._idx % keys.shape[2]
        if shift:
            keys = mx.roll(keys, -shift, axis=2)
            values = mx.roll(values, -shift, axis=2)
        return keys, values, keys.shape[2]
    valid = min(int(kv._idx), int(keys.shape[2]))
    if keys.shape[2] > valid:
        keys = keys[..., :valid, :]
        values = values[..., :valid, :]
    return keys, values, valid


def _shift_rows_right(tensor: mx.array, shifts: list[int], width: int) -> mx.array:
    """Shift each batch row ``b`` right by ``shifts[b]`` within ``tensor[..., :width, :]``.

    Positions ``[0, shifts[b])`` are clamped to index 0 (masked out by
    ``left_padding`` on every subsequent attention call) and never read wrapped
    rejected tail entries.
    """
    col = mx.arange(width, dtype=mx.int32)[None, :] - mx.array(shifts, dtype=mx.int32)[:, None]
    idx = mx.maximum(col, 0)
    return mx.take_along_axis(tensor, idx[:, None, :, None], axis=2)


def rollback_batch_kv_cache(kv, kept_by_row, total: int) -> None:
    """Roll back a batched KV cache per row after verifying ``total`` tokens.

    Each batch row ``b`` retains ``kept_by_row[b]`` tokens (``1 <= kept <= total``)
    and drops ``rejected[b] = total - kept_by_row[b]`` tokens.

    - Common rejected suffix ``min(rejected)`` is trimmed from the right once.
    - Rows that rejected more than ``min(rejected)`` shift right behind added
      ``left_padding``, aligning all rows' newest committed tokens at the right
      edge of the active logical slice.
    - ``left_padding`` is materialized on the host so subsequent batched
      attention or extraction calls never stall on a pending GPU addition.
    - For ``BatchRotatingKVCache``, negative ``left_padding`` from prior ring
      wraps is clamped to ``>= 0`` before shifting so wrapped slots can never
      leak into attention, and the retained ring is bounded to ``kv.max_size``.
    """
    total = int(total)
    kept = [int(k) for k in kept_by_row]
    if not kept or any(not 1 <= k <= total for k in kept):
        raise ValueError(
            f"Each batch row must keep between 1 and {total} verified tokens; got {kept}"
        )
    rejected = [total - k for k in kept]
    if kv.keys is None or kv.values is None:
        return

    if isinstance(kv, BatchRotatingKVCache):
        keys, values, valid_len = _chronological_batch_rotating(kv)
        common = min(rejected)
        extra = [r - common for r in rejected]
        new_len = max(0, valid_len - common)
        if common > 0:
            keys = keys[..., :new_len, :]
            values = values[..., :new_len, :]
        raw_lp = [int(x) for x in kv.left_padding.tolist()]
        if any(extra) and new_len > 0:
            keys = _shift_rows_right(keys, extra, new_len)
            values = _shift_rows_right(values, extra, new_len)
            lp_after = [max(0, p) + e for p, e in zip(raw_lp, extra)]
        else:
            lp_after = [max(0, p) for p in raw_lp]
        drop = max(0, new_len - int(kv.max_size))
        if drop > 0:
            keys = keys[..., drop:, :]
            values = values[..., drop:, :]
            new_len -= drop
            lp_after = [max(0, p - drop) for p in lp_after]
        kv.keys = keys
        kv.values = values
        kv.left_padding = mx.array(lp_after, dtype=kv.left_padding.dtype)
        if any(rejected):
            kv.offset = kv.offset - mx.array(rejected, dtype=kv.offset.dtype)
        kv._idx = new_len
        kv._offset = new_len
        kv.rotated = False
        return

    if isinstance(kv, BatchKVCache):
        if not any(rejected):
            return
        common = min(rejected)
        extra = [r - common for r in rejected]
        new_len = max(0, int(kv._idx) - common)
        if any(extra) and new_len > 0:
            k_pre = _shift_rows_right(kv.keys[..., :new_len, :], extra, new_len)
            v_pre = _shift_rows_right(kv.values[..., :new_len, :], extra, new_len)
            if kv.keys.shape[2] == new_len:
                kv.keys = k_pre
                kv.values = v_pre
            else:
                kv.keys[..., :new_len, :] = k_pre
                kv.values[..., :new_len, :] = v_pre
            raw_lp = [int(x) for x in kv.left_padding.tolist()]
            kv.left_padding = mx.array(
                [p + e for p, e in zip(raw_lp, extra)],
                dtype=kv.left_padding.dtype,
            )
        kv._idx = new_len
        kv.offset = kv.offset - mx.array(rejected, dtype=kv.offset.dtype)
        return

    raise TypeError(
        f"Unsupported batched KV cache type for per-row rollback: {type(kv).__name__}"
    )


def rollback_batch_conv_tape(conv, tape, kept_by_row, total: int) -> None:
    """Restore each row's short-convolution tail at its own committed position.

    ``tape`` maps convolution slot index -> ``[B, prefix + total, width]``
    float32 history captured during the batched verify forward. Row ``b`` keeps
    the ``prefix`` rows immediately ending at committed position ``kept[b]``,
    i.e. ``history[b, kept[b] : kept[b] + prefix, :]``.
    """
    if not tape:
        return
    total = int(total)
    kept = [int(k) for k in kept_by_row]
    uniform = len(set(kept)) == 1
    for slot, history in tape.items():
        prefix = int(history.shape[1]) - total
        if uniform:
            start = kept[0]
            conv[slot] = history[:, start : start + prefix, :]
        else:
            idx = (
                mx.array(kept, dtype=mx.int32)[:, None]
                + mx.arange(prefix, dtype=mx.int32)[None, :]
            )
            conv[slot] = mx.take_along_axis(history, idx[:, :, None], axis=1)


def merge_inkling_caches(caches):
    """Merge ``B`` solo Inkling caches into one batched cache list.

    Accepts trunk-only caches (from ``Model.make_cache()``) or full runtime
    caches (``InklingRuntime.make_cache()``, trunk + drafter).
    """
    if not caches:
        raise ValueError("merge_inkling_caches requires at least one cache")
    merged = []
    for entries in zip(*caches):
        first = entries[0]
        if isinstance(first, RotatingKVCache):
            merged.append(BatchRotatingKVCache.merge(list(entries)))
        elif isinstance(first, KVCache):
            merged.append(BatchKVCache.merge(list(entries)))
        elif isinstance(first, ArraysCache):
            merged.append(ArraysCache.merge(list(entries)))
        elif isinstance(first, (BatchRotatingKVCache, BatchKVCache)):
            out = first
            for other in entries[1:]:
                out.extend(other)
            merged.append(out)
        else:
            merged.append(type(first).merge(list(entries)))
    return merged


def extend_inkling_batch_cache(dst, src) -> None:
    """In-place append rows of ``src`` batched cache onto ``dst``."""
    if len(dst) != len(src):
        raise ValueError(
            f"Inkling batch cache length mismatch: {len(dst)} vs {len(src)}"
        )
    for d, s in zip(dst, src):
        d.extend(s)


def filter_inkling_batch_cache(cache, keep_indices) -> None:
    """In-place keep only ``keep_indices`` rows in every entry of ``cache``."""
    idx = (
        keep_indices
        if isinstance(keep_indices, mx.array)
        else mx.array([int(i) for i in keep_indices], dtype=mx.int32)
    )
    for entry in cache:
        entry.filter(idx)


def extract_inkling_batch_cache(cache, idx: int):
    """Extract row ``idx`` from a batched Inkling cache into a solo cache list.

    Rotating entries are returned as ``WindowCache`` instances so session-bank
    metadata and one-copy invariants remain intact.
    """
    idx = int(idx)
    solo = []
    for entry in cache:
        if isinstance(entry, BatchRotatingKVCache):
            extracted = entry.extract(idx)
            win = WindowCache(max_size=int(extracted.max_size))
            win.keys = extracted.keys
            win.values = extracted.values
            win.offset = int(extracted.offset)
            win._idx = int(extracted._idx)
            solo.append(win)
        else:
            solo.append(entry.extract(idx))
    return solo
