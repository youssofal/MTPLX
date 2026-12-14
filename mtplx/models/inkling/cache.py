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


def is_fast_batch_kv(kv) -> bool:
    """True when ``kv`` holds per-row ring/bank cursors for zero-copy batched verify."""
    return hasattr(kv, "_mtplx_ring_write") or hasattr(kv, "_mtplx_bank_start")


def _clear_fast_batch_kv_attrs(kv) -> None:
    for attr in (
        "_mtplx_ring_write",
        "_mtplx_ring_count",
        "_mtplx_bank_start",
        "_mtplx_bank_end",
        "_mtplx_offset_list",
    ):
        if hasattr(kv, attr):
            delattr(kv, attr)


def ensure_fast_batch_kv(
    kv,
    batch_size: int,
    kv_heads: int,
    head_dim: int,
    dtype,
    *,
    bank_step: int = 512,
) -> tuple[list[int], list[int], list[int]]:
    """Prepare ``kv`` (``BatchRotatingKVCache`` or ``BatchKVCache``) for zero-copy
    per-row batched attention and O(kept) commit scatter.

    Returns host-side ``(hist_start, hist_count, offsets)`` lists of length ``B``.
    On steady-state rounds this performs zero copies and zero GPU syncs.
    """
    B = int(batch_size)
    if isinstance(kv, BatchRotatingKVCache):
        max_size = int(kv.max_size)
        if hasattr(kv, "_mtplx_ring_write"):
            rw = kv._mtplx_ring_write
            rc = kv._mtplx_ring_count
            offs = kv._mtplx_offset_list
            if (
                len(rw) == B
                and kv.keys is not None
                and int(kv.keys.shape[0]) == B
                and int(kv.keys.shape[2]) == max_size
            ):
                hs = [(w - c) % max_size for w, c in zip(rw, rc)]
                return hs, list(rc), list(offs)
            materialize_batch_kv_cache(kv)

        raw_lp = [int(x) for x in kv.left_padding.tolist()]
        raw_off = [int(x) for x in kv.offset.tolist()]
        if kv.keys is None:
            kv.keys = mx.zeros((B, kv_heads, max_size, head_dim), dtype=dtype)
            kv.values = mx.zeros((B, kv_heads, max_size, head_dim), dtype=dtype)
            rw = [0] * B
            rc = [0] * B
            kv._idx = 0
            kv._offset = 0
            kv.rotated = False
        else:
            cap = int(kv.keys.shape[2])
            if cap == max_size:
                if kv.rotated:
                    lp = [max(0, min(p, max_size)) for p in raw_lp]
                    rw = [int(kv._idx) % max_size] * B
                    rc = [max(0, max_size - p) for p in lp]
                else:
                    valid_len = min(int(kv._idx), cap)
                    lp = [max(0, min(p, valid_len)) for p in raw_lp]
                    rw = [valid_len % max_size] * B
                    rc = [max(0, valid_len - p) for p in lp]
            else:
                k_chr, v_chr, valid_len = _chronological_batch_rotating(kv)
                lp = [max(0, p) for p in raw_lp]
                if valid_len > max_size:
                    drop = valid_len - max_size
                    k_chr = k_chr[..., drop:, :]
                    v_chr = v_chr[..., drop:, :]
                    lp = [max(0, p - drop) for p in lp]
                    valid_len = max_size
                if valid_len < max_size:
                    pad_spec = [(0, 0), (0, 0), (0, max_size - valid_len), (0, 0)]
                    kv.keys = mx.pad(k_chr, pad_spec)
                    kv.values = mx.pad(v_chr, pad_spec)
                else:
                    kv.keys = mx.contiguous(k_chr)
                    kv.values = mx.contiguous(v_chr)
                lp = [min(p, valid_len) for p in lp]
                rw = [valid_len % max_size] * B
                rc = [max(0, valid_len - p) for p in lp]
                kv._idx = valid_len
                kv._offset = valid_len
                kv.rotated = False
        kv._mtplx_ring_write = rw
        kv._mtplx_ring_count = rc
        kv._mtplx_offset_list = list(raw_off)
        hs = [(w - c) % max_size for w, c in zip(rw, rc)]
        return hs, list(rc), list(raw_off)

    if isinstance(kv, BatchKVCache):
        if hasattr(kv, "_mtplx_bank_start"):
            bs = kv._mtplx_bank_start
            be = kv._mtplx_bank_end
            offs = kv._mtplx_offset_list
            if len(bs) == B and kv.keys is not None and int(kv.keys.shape[0]) == B:
                return list(bs), [e - s for s, e in zip(bs, be)], list(offs)
            materialize_batch_kv_cache(kv)

        raw_lp = [int(x) for x in kv.left_padding.tolist()]
        raw_off = [int(x) for x in kv.offset.tolist()]
        if kv.keys is None:
            kv.keys = mx.zeros((B, kv_heads, bank_step, head_dim), dtype=dtype)
            kv.values = mx.zeros((B, kv_heads, bank_step, head_dim), dtype=dtype)
            bs = [0] * B
            be = [0] * B
            kv._idx = 0
        else:
            valid_end = int(kv._idx)
            bs = [max(0, min(p, valid_end)) for p in raw_lp]
            be = [valid_end] * B
        kv._mtplx_bank_start = bs
        kv._mtplx_bank_end = be
        kv._mtplx_offset_list = list(raw_off)
        return list(bs), [e - s for s, e in zip(bs, be)], list(raw_off)

    raise TypeError(
        f"Unsupported batched KV cache type for fast batched verify: {type(kv).__name__}"
    )


def _build_scatter_indices(
    batch_slots: list[tuple[int, int, int]],
    kv_heads: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Build 3D scatter index arrays ``(b_idx, h_idx, pos_idx, src_t_idx)`` for ``(B, H, CAP, D)``."""
    n = len(batch_slots)
    b_arr = mx.array([x[0] for x in batch_slots], dtype=mx.int32)
    p_arr = mx.array([x[1] for x in batch_slots], dtype=mx.int32)
    t_arr = mx.array([x[2] for x in batch_slots], dtype=mx.int32)
    b_e = mx.repeat(b_arr, kv_heads)
    h_e = mx.tile(mx.arange(kv_heads, dtype=mx.int32), (n,))
    p_e = mx.repeat(p_arr, kv_heads)
    t_e = mx.repeat(t_arr, kv_heads)
    return b_e, h_e, p_e, t_e


def commit_fast_batch_kv(
    kv,
    k_rows: mx.array,
    v_rows: mx.array,
    kept_by_row,
    *,
    scatter_cache: dict | None = None,
    bank_step: int = 512,
) -> None:
    """Commit ``kept_by_row[b]`` new K/V tokens per batch row in O(sum(kept)) time
    without shifting global history or copying untouched sliding-ring slots."""
    kept = [int(k) for k in kept_by_row]
    B = len(kept)
    kv_heads = int(k_rows.shape[1])

    if isinstance(kv, BatchRotatingKVCache) and hasattr(kv, "_mtplx_ring_write"):
        max_size = int(kv.max_size)
        rw = kv._mtplx_ring_write
        rc = kv._mtplx_ring_count
        offs = kv._mtplx_offset_list
        key = ("rot", max_size, kv_heads, tuple(rw), tuple(kept))
        indices = scatter_cache.get(key) if scatter_cache is not None else None
        if indices is None:
            slots: list[tuple[int, int, int]] = []
            for b, k in enumerate(kept):
                t0 = max(0, k - max_size)
                w0 = rw[b]
                for t in range(t0, k):
                    slots.append((b, (w0 + t) % max_size, t))
            indices = _build_scatter_indices(slots, kv_heads)
            if scatter_cache is not None:
                scatter_cache[key] = indices
        b_e, h_e, p_e, t_e = indices
        kv.keys[b_e, h_e, p_e] = k_rows[b_e, h_e, t_e]
        kv.values[b_e, h_e, p_e] = v_rows[b_e, h_e, t_e]
        for b, k in enumerate(kept):
            rw[b] = (rw[b] + k) % max_size
            rc[b] = min(max_size, rc[b] + k)
            offs[b] += k
        kv.offset = mx.array(offs, dtype=kv.offset.dtype)
        return

    if isinstance(kv, BatchKVCache) and hasattr(kv, "_mtplx_bank_start"):
        be = kv._mtplx_bank_end
        offs = kv._mtplx_offset_list
        need = max(e + k for e, k in zip(be, kept))
        cap = int(kv.keys.shape[2])
        if need > cap:
            new_cap = _round_up(need, bank_step)
            pad_len = new_cap - cap
            pad_shape = (B, kv_heads, pad_len, int(kv.keys.shape[3]))
            kv.keys = mx.concatenate([kv.keys, mx.zeros(pad_shape, kv.keys.dtype)], axis=2)
            kv.values = mx.concatenate([kv.values, mx.zeros(pad_shape, kv.values.dtype)], axis=2)
        key = ("bank", kv_heads, tuple(be), tuple(kept))
        indices = scatter_cache.get(key) if scatter_cache is not None else None
        if indices is None:
            slots = []
            for b, k in enumerate(kept):
                e0 = be[b]
                for t in range(k):
                    slots.append((b, e0 + t, t))
            indices = _build_scatter_indices(slots, kv_heads)
            if scatter_cache is not None:
                scatter_cache[key] = indices
        b_e, h_e, p_e, t_e = indices
        kv.keys[b_e, h_e, p_e] = k_rows[b_e, h_e, t_e]
        kv.values[b_e, h_e, p_e] = v_rows[b_e, h_e, t_e]
        for b, k in enumerate(kept):
            be[b] += k
            offs[b] += k
        kv.offset = mx.array(offs, dtype=kv.offset.dtype)
        kv._idx = max(be)
        return

    # Standard fallback if cache was not in fast cursor mode.
    kv.update_and_fetch(k_rows, v_rows)
    rollback_batch_kv_cache(kv, kept, int(k_rows.shape[2]))


def materialize_batch_kv_cache(kv) -> None:
    """Convert a fast-cursor batched KV cache back to standard right-aligned
    ``BatchRotatingKVCache`` / ``BatchKVCache`` layout (no-op if already standard)."""
    if isinstance(kv, BatchRotatingKVCache) and hasattr(kv, "_mtplx_ring_write"):
        max_size = int(kv.max_size)
        rw = kv._mtplx_ring_write
        rc = kv._mtplx_ring_count
        offs = kv._mtplx_offset_list
        B = len(rw)
        new_len = max(rc) if rc else 0
        if new_len == 0 or kv.keys is None:
            kv.keys = None
            kv.values = None
            kv.left_padding = mx.zeros((B,), dtype=kv.left_padding.dtype)
            kv.offset = mx.array(offs, dtype=kv.offset.dtype)
            kv._idx = 0
            kv._offset = 0
            kv.rotated = False
            _clear_fast_batch_kv_attrs(kv)
            return
        pos = mx.arange(new_len, dtype=mx.int32)[None, :]
        lp_list = [new_len - c for c in rc]
        start_arr = mx.array([(w - c) % max_size for w, c in zip(rw, rc)], dtype=mx.int32)[:, None]
        lp_arr = mx.array(lp_list, dtype=mx.int32)[:, None]
        rel = mx.maximum(pos - lp_arr, 0)
        phys = (start_arr + rel) % max_size
        kv.keys = mx.take_along_axis(kv.keys, phys[:, None, :, None], axis=2)
        kv.values = mx.take_along_axis(kv.values, phys[:, None, :, None], axis=2)
        kv.left_padding = mx.array(lp_list, dtype=kv.left_padding.dtype)
        kv.offset = mx.array(offs, dtype=kv.offset.dtype)
        kv._idx = new_len
        kv._offset = new_len
        kv.rotated = False
        _clear_fast_batch_kv_attrs(kv)
        return

    if isinstance(kv, BatchKVCache) and hasattr(kv, "_mtplx_bank_start"):
        bs = kv._mtplx_bank_start
        be = kv._mtplx_bank_end
        offs = kv._mtplx_offset_list
        B = len(bs)
        lengths = [max(0, e - s) for s, e in zip(bs, be)]
        max_len = max(lengths) if lengths else 0
        if max_len == 0 or kv.keys is None:
            kv.keys = None
            kv.values = None
            kv.left_padding = mx.zeros((B,), dtype=kv.left_padding.dtype)
            kv.offset = mx.array(offs, dtype=kv.offset.dtype)
            kv._idx = 0
            _clear_fast_batch_kv_attrs(kv)
            return
        if len(set(be)) == 1:
            kv._idx = int(be[0])
            kv.left_padding = mx.array(bs, dtype=kv.left_padding.dtype)
            kv.offset = mx.array(offs, dtype=kv.offset.dtype)
            _clear_fast_batch_kv_attrs(kv)
            return
        cap = int(kv.keys.shape[2])
        lp_list = [max_len - l for l in lengths]
        pos = mx.arange(max_len, dtype=mx.int32)[None, :]
        bs_arr = mx.array(bs, dtype=mx.int32)[:, None]
        lp_arr = mx.array(lp_list, dtype=mx.int32)[:, None]
        phys = mx.clip(bs_arr + mx.maximum(pos - lp_arr, 0), 0, max(0, cap - 1))
        kv.keys = mx.take_along_axis(kv.keys, phys[:, None, :, None], axis=2)
        kv.values = mx.take_along_axis(kv.values, phys[:, None, :, None], axis=2)
        kv.left_padding = mx.array(lp_list, dtype=kv.left_padding.dtype)
        kv.offset = mx.array(offs, dtype=kv.offset.dtype)
        kv._idx = max_len
        _clear_fast_batch_kv_attrs(kv)


def materialize_inkling_batch_cache(cache) -> None:
    """Materialize every fast-cursor KV entry in ``cache`` to standard layout."""
    for entry in cache:
        if is_fast_batch_kv(entry):
            materialize_batch_kv_cache(entry)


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
    if is_fast_batch_kv(kv):
        materialize_batch_kv_cache(kv)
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


def _inkling_global_kv_bytes_per_token(rt) -> int:
    """Global KV bytes per token across trunk and drafter for one Inkling slot."""
    total = 0
    target_fp = getattr(rt, "target_footprint", None)
    if target_fp is not None:
        total += int(getattr(target_fp, "full_bytes_per_token", 0) or 0)
        draft_fp = getattr(rt, "draft_footprint", None)
        if draft_fp is not None:
            total += int(getattr(draft_fp, "full_bytes_per_token", 0) or 0)
        return max(0, total)
    resident_fn = getattr(rt, "resident_kv_bytes_per_token", None)
    if callable(resident_fn):
        try:
            total = int(resident_fn() or 0)
        except Exception:
            total = 0
        if total > 0:
            return total
    model = getattr(rt, "model", None)
    cfg = getattr(model, "config", None) if model is not None else None
    if isinstance(cfg, dict) and "loop_config" in cfg:
        try:
            from .layout import cache_footprint

            fp = cache_footprint(cfg)
            total = int(fp.full_bytes_per_token)
            drafter = getattr(rt, "drafter", None)
            d_cfg = getattr(drafter, "cfg", None) if drafter is not None else None
            if isinstance(d_cfg, dict) and "num_hidden_layers" in d_cfg:
                total += int(cache_footprint(d_cfg, draft=True).full_bytes_per_token)
            return max(0, total)
        except Exception:
            pass
    return 0


def _inkling_slot_fixed_bytes(rt) -> int:
    """Bounded per-slot sliding-window ring + short-conv state bytes."""
    target_fp = getattr(rt, "target_footprint", None)
    if target_fp is not None:
        total = int(target_fp.bounded_bytes(int(target_fp.window)))
        draft_fp = getattr(rt, "draft_footprint", None)
        if draft_fp is not None:
            total += int(draft_fp.bounded_bytes(int(draft_fp.window)))
        return max(0, total)
    ring_fn = getattr(rt, "ring_bytes", None)
    if callable(ring_fn):
        try:
            return max(0, int(ring_fn() or 0))
        except Exception:
            return 0
    return 0


def resolve_inkling_batch_prefill_chunk(
    rt,
    prompt_tokens: int,
) -> tuple[int, bool, int]:
    """Resolve ``(admitted_width, explicit, max_exec_rows)`` for one Inkling batch prefill.

    Shared by batch memory admission (``estimate_inkling_batch_kv_bytes``) and
    slot prefill execution (``_prefill_slot``) so the prefill loop can never
    execute a wider forward than admission priced:
    - On roomy Macs where ``admitted_width`` reaches the default wide chunk width
      and sustained prefill is enabled, ``explicit=False`` preserves trailing
      tail-coalescing while ``max_exec_rows`` prices that actual coalesced span.
    - When headroom restricts ``admitted_width`` below default, an explicit
      override/pin is active, or sustained prefill is off, ``explicit=True``
      clamps the prefill loop to at most ``admitted_width`` rows.
    """
    from mtplx.generation import (
        _DEFAULT_PREFILL_CHUNK_ROWS,
        _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT,
        _prefill_chunk_env_is_pinned,
        _sustained_prefill_enabled,
        current_prefill_chunk_override,
        prefill_max_coalesced_chunk_rows,
    )

    tokens = max(1, int(prompt_tokens))
    prior_override = current_prefill_chunk_override()
    prior_explicit = bool(
        prior_override is not None and _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.get()
    )
    sustained = _sustained_prefill_enabled()
    env_pinned = _prefill_chunk_env_is_pinned()
    chunk_fn = getattr(rt, "prompt_chunk_rows", None)
    if prior_override is not None:
        admitted_width = max(1, int(prior_override))
    elif callable(chunk_fn):
        admitted_width = max(1, int(chunk_fn(tokens)))
    else:
        admitted_width = max(1, int(getattr(rt, "PROMPT_CHUNK_ROWS", 512) or 512))

    default_width = max(1, int(_DEFAULT_PREFILL_CHUNK_ROWS))
    if not sustained or prior_explicit or env_pinned or admitted_width < default_width:
        explicit = True
    else:
        explicit = False
    max_exec_rows = min(
        tokens,
        prefill_max_coalesced_chunk_rows(tokens, admitted_width, explicit_cap=explicit),
    )
    return admitted_width, explicit, max(1, int(max_exec_rows))


def estimate_batch_kv_growth_bytes(
    batch_cache,
    next_step_tokens: int,
    *,
    bank_step: int = 512,
) -> int:
    """Return peak transient bytes required if the next decode step grows any global KV bank.

    Returns ``0`` with zero allocations or MLX queries on steady-state rounds
    where every ``BatchKVCache`` already has capacity for ``next_step_tokens``.
    """
    if not batch_cache:
        return 0
    step_tokens = max(1, int(next_step_tokens))
    default_step = max(1, int(bank_step))
    total_growth_peak = 0
    for entry in batch_cache:
        if not isinstance(entry, BatchKVCache):
            continue
        keys = getattr(entry, "keys", None)
        if keys is None:
            continue
        cap = int(keys.shape[2])
        if hasattr(entry, "_mtplx_bank_end"):
            be = entry._mtplx_bank_end
            cur_end = max(be) if be else 0
            step = default_step
        else:
            cur_end = int(getattr(entry, "_idx", 0) or 0)
            step = max(1, int(getattr(entry, "step", 256) or 256))
        need = cur_end + step_tokens
        if need <= cap:
            continue
        new_cap = _round_up(need, step)
        kv_b = int(keys.shape[0])
        kv_h = int(keys.shape[1])
        kv_d = int(keys.shape[3])
        itemsize = int(getattr(keys.dtype, "size", 2) or 2)
        # Concatenate allocates fresh [B, H, new_cap, D] keys + values while the
        # previous buffers stay live until the async commit evaluates.
        total_growth_peak += 2 * kv_b * kv_h * new_cap * kv_d * itemsize
    return int(total_growth_peak)


def estimate_inkling_batch_kv_bytes(
    rt,
    new_prompt_lengths,
    *,
    existing_batch_size: int = 0,
    existing_max_len: int = 0,
    decode_headroom_tokens: int = 0,
) -> dict[str, int]:
    """Price the padded KV and transient merge allocation for admitting Inkling batch slots.

    ``merge_inkling_caches`` and ``extend_inkling_batch_cache`` pad every global
    ``BatchKVCache`` row to ``max(prompt_len)`` across the batch, and hold the
    solo/previous buffers alongside the newly allocated padded batch tensor until
    concatenation finishes.
    """
    global_kv_bpt = _inkling_global_kv_bytes_per_token(rt)
    slot_fixed = _inkling_slot_fixed_bytes(rt)
    existing_b = max(0, int(existing_batch_size))
    existing_max = max(0, int(existing_max_len))
    new_lens = [max(0, int(n)) for n in new_prompt_lengths]
    new_b = len(new_lens)
    total_b = existing_b + new_b
    max_prompt = max([existing_max, *new_lens]) if (existing_b or new_b) else 0
    padded_len = max_prompt + max(0, int(decode_headroom_tokens))

    # Each new slot keeps its private DFlash2 ring through merge and extension.
    # Existing rings are already resident. Only the other rings get copied.
    new_draft_ring_bytes = 0
    ring_bytes = getattr(rt, "ring_bytes", None)
    if new_b and getattr(rt, "dflash2", None) is not None and callable(ring_bytes):
        from .batch_generation import batch_dflash2_enabled

        if batch_dflash2_enabled():
            new_draft_ring_bytes = new_b * max(0, int(ring_bytes()) - slot_fixed)

    solo_new_kv = sum(new_lens) * global_kv_bpt + new_b * slot_fixed + new_draft_ring_bytes
    existing_kv = existing_b * existing_max * global_kv_bpt + existing_b * slot_fixed
    merged_kv = total_b * padded_len * global_kv_bpt + total_b * slot_fixed
    steady_delta = max(0, merged_kv - existing_kv) + new_draft_ring_bytes
    # Peak additional allocation above currently resident buffers:
    # solo prefill of new slots + newly allocated padded merged/extended batch cache.
    peak_delta = solo_new_kv + merged_kv

    prefill_scratch = 0
    if new_lens:
        working_fn = getattr(rt, "prefill_working_bytes", None)
        if callable(working_fn):
            try:
                max_exec = max(
                    resolve_inkling_batch_prefill_chunk(rt, n)[2] for n in new_lens
                )
                prefill_scratch = max(0, int(working_fn(max_exec) or 0))
            except Exception:
                prefill_scratch = 0

    return {
        "global_kv_bytes_per_token": int(global_kv_bpt),
        "slot_fixed_bytes": int(slot_fixed),
        "new_dflash2_ring_bytes": new_draft_ring_bytes,
        "existing_batch_size": int(existing_b),
        "new_batch_size": int(new_b),
        "total_batch_size": int(total_b),
        "padded_len": int(padded_len),
        "solo_new_kv_bytes": int(solo_new_kv),
        "merged_kv_bytes": int(merged_kv),
        "steady_delta_bytes": int(steady_delta),
        "peak_delta_bytes": int(peak_delta),
        "prefill_scratch_bytes": int(prefill_scratch),
        "total_peak_delta_bytes": int(peak_delta + prefill_scratch),
    }


def extend_inkling_batch_cache(dst, src) -> None:
    """In-place append rows of ``src`` batched cache onto ``dst``."""
    if len(dst) != len(src):
        raise ValueError(
            f"Inkling batch cache length mismatch: {len(dst)} vs {len(src)}"
        )
    for d, s in zip(dst, src):
        if isinstance(d, BatchRotatingKVCache) and hasattr(d, "_mtplx_ring_write"):
            if isinstance(s, BatchRotatingKVCache):
                s_b = int(s.offset.shape[0])
                ensure_fast_batch_kv(
                    s,
                    s_b,
                    int(d.keys.shape[1]),
                    int(d.keys.shape[3]),
                    d.keys.dtype,
                )
                d.keys = mx.concatenate([d.keys, s.keys], axis=0)
                d.values = mx.concatenate([d.values, s.values], axis=0)
                d._mtplx_ring_write.extend(s._mtplx_ring_write)
                d._mtplx_ring_count.extend(s._mtplx_ring_count)
                d._mtplx_offset_list.extend(s._mtplx_offset_list)
                d.offset = mx.array(d._mtplx_offset_list, dtype=d.offset.dtype)
                d.left_padding = mx.zeros((len(d._mtplx_ring_write),), dtype=d.left_padding.dtype)
                continue
        if isinstance(d, BatchKVCache) and hasattr(d, "_mtplx_bank_start"):
            if isinstance(s, BatchKVCache):
                s_b = int(s.offset.shape[0])
                ensure_fast_batch_kv(
                    s,
                    s_b,
                    int(d.keys.shape[1]),
                    int(d.keys.shape[3]),
                    d.keys.dtype,
                )
                cap_d = int(d.keys.shape[2])
                cap_s = int(s.keys.shape[2])
                max_cap = max(cap_d, cap_s)
                dk, dv = d.keys, d.values
                sk, sv = s.keys, s.values
                if cap_d < max_cap:
                    pad_d = [(0, 0), (0, 0), (0, max_cap - cap_d), (0, 0)]
                    dk, dv = mx.pad(dk, pad_d), mx.pad(dv, pad_d)
                if cap_s < max_cap:
                    pad_s = [(0, 0), (0, 0), (0, max_cap - cap_s), (0, 0)]
                    sk, sv = mx.pad(sk, pad_s), mx.pad(sv, pad_s)
                d.keys = mx.concatenate([dk, sk], axis=0)
                d.values = mx.concatenate([dv, sv], axis=0)
                d._mtplx_bank_start.extend(s._mtplx_bank_start)
                d._mtplx_bank_end.extend(s._mtplx_bank_end)
                d._mtplx_offset_list.extend(s._mtplx_offset_list)
                d.offset = mx.array(d._mtplx_offset_list, dtype=d.offset.dtype)
                d.left_padding = mx.array(d._mtplx_bank_start, dtype=d.left_padding.dtype)
                d._idx = max(d._mtplx_bank_end) if d._mtplx_bank_end else 0
                continue
        if is_fast_batch_kv(d):
            materialize_batch_kv_cache(d)
        if is_fast_batch_kv(s):
            materialize_batch_kv_cache(s)
        d.extend(s)


def filter_inkling_batch_cache(cache, keep_indices) -> None:
    """In-place keep only ``keep_indices`` rows in every entry of ``cache``."""
    keep_list = (
        [int(i) for i in keep_indices.tolist()]
        if isinstance(keep_indices, mx.array)
        else [int(i) for i in keep_indices]
    )
    idx = (
        keep_indices
        if isinstance(keep_indices, mx.array)
        else mx.array(keep_list, dtype=mx.int32)
    )
    for entry in cache:
        if isinstance(entry, BatchRotatingKVCache) and hasattr(entry, "_mtplx_ring_write"):
            if entry.keys is not None:
                entry.keys = entry.keys[idx]
                entry.values = entry.values[idx]
            entry._mtplx_ring_write = [entry._mtplx_ring_write[i] for i in keep_list]
            entry._mtplx_ring_count = [entry._mtplx_ring_count[i] for i in keep_list]
            entry._mtplx_offset_list = [entry._mtplx_offset_list[i] for i in keep_list]
            entry.offset = mx.array(entry._mtplx_offset_list, dtype=entry.offset.dtype)
            entry.left_padding = mx.zeros((len(keep_list),), dtype=entry.left_padding.dtype)
        elif isinstance(entry, BatchKVCache) and hasattr(entry, "_mtplx_bank_start"):
            if entry.keys is not None:
                entry.keys = entry.keys[idx]
                entry.values = entry.values[idx]
            entry._mtplx_bank_start = [entry._mtplx_bank_start[i] for i in keep_list]
            entry._mtplx_bank_end = [entry._mtplx_bank_end[i] for i in keep_list]
            entry._mtplx_offset_list = [entry._mtplx_offset_list[i] for i in keep_list]
            min_s = min(entry._mtplx_bank_start) if entry._mtplx_bank_start else 0
            if min_s > 0 and entry.keys is not None:
                entry.keys = entry.keys[..., min_s:, :]
                entry.values = entry.values[..., min_s:, :]
                entry._mtplx_bank_start = [s - min_s for s in entry._mtplx_bank_start]
                entry._mtplx_bank_end = [e - min_s for e in entry._mtplx_bank_end]
            entry.offset = mx.array(entry._mtplx_offset_list, dtype=entry.offset.dtype)
            entry.left_padding = mx.array(entry._mtplx_bank_start, dtype=entry.left_padding.dtype)
            entry._idx = max(entry._mtplx_bank_end) if entry._mtplx_bank_end else 0
        else:
            entry.filter(idx)


def extract_inkling_batch_cache(cache, idx: int):
    """Extract row ``idx`` from a batched Inkling cache into a solo cache list.

    Rotating entries are returned as ``WindowCache`` instances so session-bank
    metadata and one-copy invariants remain intact.
    """
    idx = int(idx)
    solo = []
    for entry in cache:
        if isinstance(entry, BatchRotatingKVCache) and hasattr(entry, "_mtplx_ring_write"):
            max_size = int(entry.max_size)
            rw = int(entry._mtplx_ring_write[idx])
            rc = int(entry._mtplx_ring_count[idx])
            off = int(entry._mtplx_offset_list[idx])
            win = WindowCache(max_size=max_size)
            if rc > 0 and entry.keys is not None:
                start = (rw - rc) % max_size
                slots = (mx.arange(rc, dtype=mx.int32) + start) % max_size
                win.keys = mx.contiguous(mx.take(entry.keys[idx : idx + 1], slots, axis=2))
                win.values = mx.contiguous(mx.take(entry.values[idx : idx + 1], slots, axis=2))
            win.offset = off
            win._idx = rc
            solo.append(win)
        elif isinstance(entry, BatchKVCache) and hasattr(entry, "_mtplx_bank_start"):
            bs = int(entry._mtplx_bank_start[idx])
            be = int(entry._mtplx_bank_end[idx])
            off = int(entry._mtplx_offset_list[idx])
            kv = KVCache()
            if be > bs and entry.keys is not None:
                kv.keys = mx.contiguous(entry.keys[idx : idx + 1, :, bs:be, :])
                kv.values = mx.contiguous(entry.values[idx : idx + 1, :, bs:be, :])
            kv.offset = off
            solo.append(kv)
        elif isinstance(entry, BatchRotatingKVCache):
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


def cache_arrays(entries) -> list[mx.array]:
    """Collect live backing arrays from Inkling cache entries without creating lazy state slices."""
    out: list[mx.array] = []
    for entry in entries or ():
        if entry is None:
            continue
        if hasattr(entry, "keys") or hasattr(entry, "values"):
            for arr in (getattr(entry, "keys", None), getattr(entry, "values", None)):
                if isinstance(arr, mx.array):
                    out.append(arr)
        elif hasattr(entry, "cache"):
            for arr in getattr(entry, "cache", None) or ():
                if isinstance(arr, mx.array):
                    out.append(arr)
        elif hasattr(entry, "state"):
            state = entry.state
            for arr in (state if isinstance(state, (list, tuple)) else (state,)):
                if isinstance(arr, mx.array):
                    out.append(arr)
    return out
