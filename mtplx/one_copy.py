"""One copy of the conversation's attention state (Flash-Next).

On 2026-09-29 a 138K-token Pi session held the same conversation two or three
times: the session bank's snapshot views, the live cache the next request
wrote into (a view blocks MLX's in-place write, so the first write copied the
whole buffer), and the fixed-M4 verifier's padded bank (promotion
concatenated the history into new arrays). The duplicates switched the
compiled decode route off from 98K tokens and caused both mid-answer 507s.

The one-copy store keeps a single set of buffers per conversation:

- the prefill sizes the QSA buffers once to the rows the verifier's bank will
  have (``qwen4_exp.qsa_rows_target``), so the bank adopts them instead of
  copying (``graphbank.TensorOffsetQSACache.adoptable_rows``);
- buffers a turn left at other rows (the prompt fits them and the bank's
  reserve does not, or a turn on the eager verifier grew them its own way)
  are resized to the bank's rows one layer at a time before the bank adopts
  them (``resize_qsa_buffers``);
- the bank hands the same buffers back at the end of the request
  (``demote(keep_capacity=True)``);
- the session bank keeps the conversation as a reference lease with its
  recurrent anchors and never as views of the live buffers.

Numerics do not change: every reader still reads the rows it read before,
at the widths it read them.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

_DISABLE_VALUES = {"0", "false", "no", "off"}


def one_copy_enabled() -> bool:
    """The one-copy conversation store (MTPLX_ONE_COPY, on unless set off)."""

    return str(os.environ.get("MTPLX_ONE_COPY", "1")).strip().lower() not in _DISABLE_VALUES


def one_copy_runtime(rt: Any) -> bool:
    """True for a runtime whose verifier keeps the conversation in fixed QSA banks."""

    return one_copy_enabled() and bool(getattr(rt, "qwen4_fixed_m4_compiled_verify", False))


def one_copy_store(rt: Any) -> bool:
    """True for a runtime whose conversations the one-copy store keeps: its prompt and its
    answer are banked as leases on the live cache with recurrent anchors, never as views of it.

    The fixed-M4 verifier's runtime (``one_copy_runtime``, which keeps answering for the
    verifier's own buffers: adoption, resizing, hand-back), and any runtime that declares
    ``one_copy_store`` because its decode writes its caches in place and a view would make
    that write copy the whole history.
    """

    return one_copy_runtime(rt) or (
        one_copy_enabled() and bool(getattr(rt, "one_copy_store", False))
    )


def one_copy_store_cache(cache: Any) -> bool:
    """Whether the one-copy store keeps ``cache``: a lease on the live buffers, never views.

    A cache with QSA layers (``one_copy_runtime``'s), or one with a layer whose class
    declares ``one_copy_store`` (a backend that opts its caches in, see ``one_copy_store``).
    """

    if not one_copy_enabled() or not cache:
        return False
    if any(bool(getattr(entry, "one_copy_store", False)) for entry in cache):
        return True
    return bool(qsa_entries(cache))


def qsa_entries(cache: Any) -> list[Any]:
    """The QSA layers of a trunk cache, stock or promoted."""

    from .graphbank import TensorOffsetQSACache
    from .models.qwen4_exp import QSACache

    return [
        entry for entry in (cache or ())
        if isinstance(entry, (QSACache, TensorOffsetQSACache))
    ]


def held_qsa_rows(cache: Any) -> int | None:
    """Rows every stock QSA layer of ``cache`` already holds, or None.

    None when the cache has no QSA layer or its layers disagree (then the
    buffers are resized to the bank's rows or the promotion copies them; see
    ``resize_qsa_buffers``).
    """

    from .graphbank import TensorOffsetQSACache

    rows: set[int] = set()
    entries = qsa_entries(cache)
    if not entries:
        return None
    for entry in entries:
        held = (
            entry.capacity
            if isinstance(entry, TensorOffsetQSACache)
            else TensorOffsetQSACache.held_rows(entry)
        )
        if held is None:
            return None
        rows.add(int(held))
    return rows.pop() if len(rows) == 1 else None


def qsa_buffers_short(cache: Any, rows: int) -> bool:
    """Whether a QSA layer of ``cache`` has a buffer shorter than a ``rows``-row bank's.

    Keys, values and raw index keys against ``rows``, the pooled index keys
    against ``rows // ratio`` blocks. The bank grows a short buffer as it is
    built; a suffix that completes no pooled block leaves the pooled buffer
    at its old size while the prefill grew the others to the bank's rows.
    """

    rows = int(rows)
    for entry in qsa_entries(cache):
        blocks = rows // max(1, int(entry.ratio))
        kv_i8 = getattr(entry, "kv_i8", None)
        if kv_i8 is not None:
            leaves = (kv_i8.k_i8, kv_i8.k_sc, kv_i8.v_i8, kv_i8.v_sc, entry.raw_keys, entry.pooled)
            if any(leaf is None for leaf in leaves):
                return True
            if (
                min(
                    int(kv_i8.k_i8.shape[1]),
                    int(kv_i8.k_sc.shape[1]),
                    int(kv_i8.v_i8.shape[1]),
                    int(kv_i8.v_sc.shape[1]),
                    int(entry.raw_keys.shape[1]),
                )
                < rows
                or int(entry.pooled.shape[1]) < blocks
            ):
                return True
            continue
        kv = getattr(entry, "kv", None)
        leaves = (
            getattr(kv, "keys", None), getattr(kv, "values", None),
            entry.raw_keys, entry.pooled,
        )
        if any(leaf is None for leaf in leaves):
            return True
        keys, values, raw, pooled = leaves
        if (
            min(int(keys.shape[2]), int(values.shape[2]), int(raw.shape[1])) < rows
            or int(pooled.shape[1]) < blocks
        ):
            return True
    return False


def resize_qsa_buffers(
    cache: Any, rows: int, *, admit: Callable[[int], bool] | None = None,
) -> int:
    """Give every stock QSA layer of ``cache`` buffers of exactly ``rows`` rows.

    For a conversation whose held buffers are not ones its fixed-M4 bank can
    adopt: the prompt fits them but the bank's reserve does not (the
    2026-10-01 Pi session at 147,396 tokens in 147,456 rows, against a
    1,024-row reserve), or a turn on the eager verifier, or a resize that
    stopped, left the layers at other or unequal rows. Each buffer gets what
    the bank's promotion would have padded or cut it into (its rows, then
    zeros) in an allocation of its own, which the bank then adopts.

    One layer at a time: ``admit`` is asked for the layer's new bytes before
    any of them is allocated, the new buffers are written, and only then do
    they replace the old ones, which go with their last reference. A refusal,
    or an allocation that fails while a layer is written, leaves every layer
    whole, at its old rows or at ``rows``, so the conversation's only copy
    stays good. Returns how many layers are still at other rows: 0 when all
    hold ``rows``.
    """

    pending = _pending_layers(cache, rows)
    for done, entry in enumerate(pending):
        if admit is not None and not admit(_layer_bytes(entry, rows)[0]):
            return len(pending) - done
        _resize_layer(entry, rows)
    return 0


def layers_to_resize(cache: Any, rows: int) -> int:
    """How many QSA layers ``resize_qsa_buffers(cache, rows)`` would resize now."""

    return len(_pending_layers(cache, rows))


def _pending_layers(cache: Any, rows: int) -> list[Any]:
    entries = _resizable(cache)
    if entries is None:
        raise ValueError("this cache has a QSA layer that cannot be resized in place")
    return [entry for entry in entries if _layer_bytes(entry, rows)[0] > 0]


def resize_bill(cache: Any, rows: int) -> int | None:
    """Bytes ``resize_qsa_buffers(cache, rows)`` adds, at its peak, to what ``cache`` holds.

    The rows the layers resized before the peak gained, plus one layer's new
    buffers written beside its old ones. On the 2026-10-01 turn (12 layers
    of 147,456 rows, a 148,480-row bank) that is 0.38 GB, where the padded
    copy of the same bank was priced at 4.22 GB. None when a QSA layer of
    ``cache`` cannot be resized (a promoted bank, a missing buffer): the
    promotion then copies, as it always did.
    """

    entries = _resizable(cache)
    if entries is None:
        return None
    gained = peak = 0
    for entry in entries:
        new, old = _layer_bytes(entry, rows)
        peak = max(peak, gained + new)
        gained += new - old
    return peak


def _int8_layer_bytes(entry: Any, rows: int) -> tuple[int, int]:
    """(new, old) bytes for converting one stock QSA layer to sym-INT8 at ``rows``."""

    rows = int(rows)
    if getattr(entry, "kv_i8", None) is not None:
        return _layer_bytes(entry, rows)
    keys = getattr(getattr(entry, "kv", None), "keys", None)
    values = getattr(getattr(entry, "kv", None), "values", None)
    if keys is None or values is None:
        return 0, 0
    hkv = int(keys.shape[1])
    head_dim = int(keys.shape[3])
    new = 2 * hkv * (head_dim + 4) * rows
    old = int(keys.nbytes) + int(values.nbytes)
    offset = int(entry.kv.offset)
    ratio = max(1, int(entry.ratio))
    aux_wanted = (
        ("raw_keys", entry.raw_keys, 1, rows, offset),
        ("pooled", entry.pooled, 1, rows // ratio, min(int(entry.pooled_len), offset // ratio)),
    )
    for name, buffer, axis, target, held in aux_wanted:
        if int(buffer.shape[axis]) == target:
            continue
        if target < held:
            raise ValueError(f"QSA {name} hold {held} rows; resizing to {target} would cut them")
        row_bytes = int(buffer.dtype.size)
        for dim, extent in enumerate(buffer.shape):
            if dim != axis:
                row_bytes *= int(extent)
        new += row_bytes * target
        old += int(buffer.nbytes)
    return new, old


def int8_conversion_bill(cache: Any, rows: int) -> int | None:
    """Peak byte increment of layer-by-layer dense-to-INT8 QSA conversion at ``rows``.

    Each dense layer allocates its sym-INT8 bank (plus any resized raw/pooled
    buffers), evaluates it, and immediately releases its dense K/V before the
    next layer starts (~0.254 GiB overlap at 256K when raw/pooled already match
    ``rows``). Returns None when a QSA layer cannot be converted in place.
    """

    entries = _resizable(cache)
    if entries is None:
        return None
    gained = peak = 0
    for entry in entries:
        new, old = _int8_layer_bytes(entry, rows)
        peak = max(peak, gained + new)
        gained += new - old
    return peak


def _quantize_dense_kv_into_int8_bank(
    k_src: Any,
    v_src: Any,
    *,
    offset: int,
    capacity: int,
    step: int,
    chunk_rows: int = 8192,
) -> Any:
    """Build a ``SymInt8KVBank`` of exact ``capacity`` without 2x full-layer pad copies."""

    import mlx.core as mx

    from .kernels.qsa_kv_int8_cache import SymInt8KVBank

    hkv = int(k_src.shape[1])
    head_dim = int(k_src.shape[3])
    valid = max(0, min(int(offset), int(k_src.shape[2]), int(capacity)))
    if valid == 0:
        bank = SymInt8KVBank.empty(hkv, int(capacity), head_dim, step=step)
        mx.eval(*bank.leaves())
        return bank
    if int(capacity) == valid or valid <= int(chunk_rows):
        bank = SymInt8KVBank.from_bf16_kv(
            k_src[:, :, :valid, :],
            v_src[:, :, :valid, :],
            capacity=int(capacity),
            step=step,
        )
        mx.eval(*bank.leaves())
        return bank
    bank = SymInt8KVBank.empty(hkv, int(capacity), head_dim, step=step)
    mx.eval(*bank.leaves())
    for start in range(0, valid, int(chunk_rows)):
        end = min(valid, start + int(chunk_rows))
        bank.append(k_src[:, :, start:end, :], v_src[:, :, start:end, :], start)
        mx.eval(*bank.leaves())
    return bank


def _convert_layer_to_int8(entry: Any, rows: int) -> None:
    """Convert one stock QSA layer to sym-INT8 at ``rows`` and immediately release dense K/V."""

    import mlx.core as mx

    from .graphbank import TensorOffsetQSACache

    if getattr(entry, "kv_i8", None) is not None:
        _resize_layer(entry, rows)
        return
    rows = int(rows)
    offset = int(entry.kv.offset)
    ratio = max(1, int(entry.ratio))
    kv_step = max(1, int(getattr(entry.kv, "step", 256) or 256))
    k_src = entry.kv.keys
    v_src = entry.kv.values
    kv_dtype = getattr(k_src, "dtype", None) or getattr(entry.raw_keys, "dtype", None)
    bank = _quantize_dense_kv_into_int8_bank(
        k_src,
        v_src,
        offset=offset,
        capacity=rows,
        step=kv_step,
    )
    resized_aux = {}
    for name, buffer, axis, target, held in (
        ("raw_keys", entry.raw_keys, 1, rows, offset),
        ("pooled", entry.pooled, 1, rows // ratio, min(int(entry.pooled_len), offset // ratio)),
    ):
        if int(buffer.shape[axis]) == target:
            continue
        if target < held:
            raise ValueError(f"QSA {name} hold {held} rows; resizing to {target} would cut them")
        value = TensorOffsetQSACache._fixed_bank(buffer, target, axis)
        if int(buffer.shape[axis]) > target:
            value = mx.asarray(value, copy=True)
        resized_aux[name] = value
    if resized_aux:
        mx.eval(*resized_aux.values())
    entry.kv_i8 = bank
    entry._kv_dtype = kv_dtype
    entry.kv.keys = None
    entry.kv.values = None
    if "raw_keys" in resized_aux:
        entry.raw_keys = resized_aux["raw_keys"]
    if "pooled" in resized_aux:
        entry.pooled = resized_aux["pooled"]
        entry.pooled_f32_t = None
        entry.pooled_len = min(int(entry.pooled_len), offset // ratio)
    # Wait for the GPU to finish reading the old dense layer buffers so their
    # memory returns before the next layer allocates its INT8 bank.
    mx.synchronize()


def convert_qsa_buffers_to_int8(
    cache: Any, rows: int, *, admit: Callable[[int], bool] | None = None,
) -> int:
    """Convert every stock QSA layer of ``cache`` to sym-INT8 at ``rows``, one layer at a time.

    Returns how many QSA layers remain unconverted or unresized (0 on full success).
    """

    entries = _resizable(cache)
    if entries is None:
        raise ValueError("this cache has a QSA layer that cannot be converted in place")
    pending = [
        entry
        for entry in entries
        if getattr(entry, "kv_i8", None) is None or _layer_bytes(entry, rows)[0] > 0
    ]
    for done, entry in enumerate(pending):
        need = _int8_layer_bytes(entry, rows)[0]
        if need > 0 and admit is not None and not admit(need):
            return len(pending) - done
        _convert_layer_to_int8(entry, rows)
    return 0


def _resizable(cache: Any) -> list[Any] | None:
    """The QSA layers of ``cache`` when every one is stock with all its buffers."""

    from .models.qwen4_exp import QSACache

    entries = qsa_entries(cache)
    if not entries:
        return None
    for entry in entries:
        if not isinstance(entry, QSACache):
            return None
        kv_i8 = getattr(entry, "kv_i8", None)
        if kv_i8 is not None:
            if any(
                leaf is None
                for leaf in (
                    kv_i8.k_i8,
                    kv_i8.k_sc,
                    kv_i8.v_i8,
                    kv_i8.v_sc,
                    entry.raw_keys,
                    entry.pooled,
                )
            ):
                return None
        elif any(
            leaf is None
            for leaf in (entry.kv.keys, entry.kv.values, entry.raw_keys, entry.pooled)
        ):
            return None
    return entries


def _resized_buffers(entry: Any, rows: int) -> list[tuple[str, Any, int, int]]:
    """(name, buffer, row axis, rows) for each buffer of ``entry`` not at the bank's rows.

    Keys, values (or sym-INT8 bank leaves) and raw index keys take ``rows`` rows
    and the pooled index keys one block per ``ratio`` of them, as in the bank. A
    resize never cuts into the rows a layer holds. Its pooled blocks are the ones
    its keys cover: a count past them (#592: a restore below a longer entry's end
    handed over that entry's count) names no rows of this conversation.
    """

    rows = int(rows)
    offset = int(entry.kv.offset)
    ratio = max(1, int(entry.ratio))
    kv_i8 = getattr(entry, "kv_i8", None)
    if kv_i8 is not None:
        kv_wanted = (
            ("k_i8", kv_i8.k_i8, 1, rows, offset),
            ("k_sc", kv_i8.k_sc, 1, rows, offset),
            ("v_i8", kv_i8.v_i8, 1, rows, offset),
            ("v_sc", kv_i8.v_sc, 1, rows, offset),
        )
    else:
        kv_wanted = (
            ("keys", entry.kv.keys, 2, rows, offset),
            ("values", entry.kv.values, 2, rows, offset),
        )
    wanted = (
        *kv_wanted,
        ("raw_keys", entry.raw_keys, 1, rows, offset),
        ("pooled", entry.pooled, 1, rows // ratio, min(int(entry.pooled_len), offset // ratio)),
    )
    resized = []
    for name, buffer, axis, target, held in wanted:
        if int(buffer.shape[axis]) == target:
            continue
        if target < held:
            raise ValueError(f"QSA {name} hold {held} rows; resizing to {target} would cut them")
        resized.append((name, buffer, axis, target))
    return resized


def _layer_bytes(entry: Any, rows: int) -> tuple[int, int]:
    """(new, old) bytes of the buffers resizing ``entry`` to ``rows`` replaces."""

    new = old = 0
    for _name, buffer, axis, target in _resized_buffers(entry, rows):
        row_bytes = int(buffer.dtype.size)
        for dim, extent in enumerate(buffer.shape):
            if dim != axis:
                row_bytes *= int(extent)
        new += row_bytes * target
        old += int(buffer.nbytes)
    return new, old


def _resize_layer(entry: Any, rows: int) -> None:
    """One layer's new buffers, written, then swapped in for its old ones.

    Each holds the bank promotion's pad or cut (``TensorOffsetQSACache
    ._fixed_bank``, whose pad is a broadcast zero and never a block of its
    own). A cut is copied, where the bank's slice would be a view that keeps
    the old buffer. Either way only the new buffers are allocated.
    """

    import mlx.core as mx

    from .graphbank import TensorOffsetQSACache

    resized = {}
    for name, buffer, axis, target in _resized_buffers(entry, rows):
        value = TensorOffsetQSACache._fixed_bank(buffer, target, axis)
        if int(buffer.shape[axis]) > target:
            value = mx.asarray(value, copy=True)
        resized[name] = value
    mx.eval(*resized.values())
    if "k_i8" in resized:
        entry.kv_i8.k_i8 = resized["k_i8"]
    if "k_sc" in resized:
        entry.kv_i8.k_sc = resized["k_sc"]
    if "v_i8" in resized:
        entry.kv_i8.v_i8 = resized["v_i8"]
    if "v_sc" in resized:
        entry.kv_i8.v_sc = resized["v_sc"]
    if "keys" in resized:
        entry.kv.keys = resized["keys"]
    if "values" in resized:
        entry.kv.values = resized["values"]
    if "raw_keys" in resized:
        entry.raw_keys = resized["raw_keys"]
    if "pooled" in resized:
        entry.pooled = resized["pooled"]
        # Derived from ``pooled``; rebuilt on the next stock read.
        entry.pooled_f32_t = None
        # The new buffer holds the blocks the keys cover, and the count says so.
        entry.pooled_len = min(
            int(entry.pooled_len), int(entry.kv.offset) // max(1, int(entry.ratio)),
        )
    # The old buffers are let go when the command buffer that read them
    # completes, which ``eval`` does not wait for: without this the next
    # layer is admitted and allocated beside them (two layers at once).
    mx.synchronize()


def prefill_rows_target(rt: Any, prompt_tokens: int, plan: Any) -> int:
    """Rows a request's prefill should size its QSA buffers to, or 0.

    The rows the fixed-M4 bank will be built with for this prompt
    (``FixedM4CapacityPlan.rows``), when the prompt starts on the rows-gather
    lane with the capacity bucket in force: there the capacity is a whole
    number of pages (in-place writes stay in place) and a bucket-larger
    buffer changes no value. The dense lane keeps its exact capacity and the
    stock step growth (its buffers are small and its width is arithmetic), so
    it gets 0.
    """

    if plan is None or not one_copy_runtime(rt):
        return 0
    from .graphbank import TensorOffsetQSACache
    from .models.qwen4_exp import _qsa_gather_enabled, _qsa_gather_min_context

    prompt_tokens = max(0, int(prompt_tokens))
    if not (_qsa_gather_enabled() and prompt_tokens >= _qsa_gather_min_context()):
        return 0
    rows = int(plan.rows(prompt_tokens, _qsa_ratio(rt), TensorOffsetQSACache.step))
    if int(getattr(plan, "bucket", 0) or 0) <= 0:
        return 0
    return rows


def trim_oversized_window_caches(cache: Any) -> int:
    """Compact oversized one-copy sliding-window caches back to ``max_size`` rows.

    During chunked prefill, ``RotatingKVCache._update_concat`` grows each
    sliding-window buffer to ``max_size + chunk_rows - 1`` rows (up to 3,071
    rows for a 1,024-row window under 2,048-row chunks). When the cache is
    banked as a ``one_copy_lease``, that dead prefill overhang would otherwise
    stay pinned in RAM for the lease's lifetime. Compacts each oversized
    ``one_copy_store`` ``RotatingKVCache`` (``keep == 0``) to a contiguous
    buffer holding its newest ``min(offset, max_size)`` chronological rows and
    returns the bytes freed.
    """
    if not cache:
        return 0
    import mlx.core as mx
    from mlx_lm.models.cache import RotatingKVCache

    freed = 0
    for kv in cache:
        if not isinstance(kv, RotatingKVCache):
            continue
        if not getattr(kv, "one_copy_store", False):
            continue
        max_size = int(getattr(kv, "max_size", 0) or 0)
        keep = int(getattr(kv, "keep", 0) or 0)
        keys = getattr(kv, "keys", None)
        values = getattr(kv, "values", None)
        if (
            keep != 0
            or max_size <= 0
            or keys is None
            or values is None
            or getattr(keys, "ndim", 0) != 4
            or getattr(values, "ndim", 0) != 4
        ):
            continue
        held_rows = int(keys.shape[2])
        if held_rows <= max_size:
            continue
        old_nbytes = int(keys.nbytes) + int(values.nbytes)
        offset = int(getattr(kv, "offset", 0) or 0)
        idx = int(getattr(kv, "_idx", held_rows) or 0)
        if idx == held_rows:
            ordered_k, ordered_v = keys, values
        elif idx < offset:
            ordered_k = mx.concatenate([keys[:, :, idx:, :], keys[:, :, :idx, :]], axis=2)
            ordered_v = mx.concatenate([values[:, :, idx:, :], values[:, :, :idx, :]], axis=2)
        else:
            ordered_k, ordered_v = keys[:, :, :idx, :], values[:, :, :idx, :]
        count = min(max(0, offset), max_size, int(ordered_k.shape[2]))
        if count <= 0:
            continue
        tail_k = mx.asarray(ordered_k[:, :, -count:, :], copy=True)
        tail_v = mx.asarray(ordered_v[:, :, -count:, :], copy=True)
        mx.eval(tail_k, tail_v)
        kv.keys = tail_k
        kv.values = tail_v
        kv._idx = count
        new_nbytes = int(tail_k.nbytes) + int(tail_v.nbytes)
        if old_nbytes > new_nbytes:
            freed += old_nbytes - new_nbytes
    return freed


def prompt_lease_fields(
    cache: Any,
    *,
    committed_mtp_cache: Any,
    hidden: Any,
    prompt_len: int,
    boundaries: Any,
    runtime: Any = None,
    resumed_at: int = 0,
    lease_point: tuple | None = None,
) -> dict[str, Any]:
    """``SessionBank.put`` arguments that bank a finished prompt as a lease.

    The prompt's prefill used to be banked as a snapshot of views before the
    answer decoded into the same buffers, which made the first decode write
    copy the whole history. Here the bank takes a lease on the live cache
    and a recurrent anchor at the prompt's end: if the answer is committed,
    its entry replaces this lease and inherits the anchor; if it is not
    (cancelled, refused), a restore rewinds the lease to the anchor. The
    anchor is evaluated now, so it holds its own 115 MB and never pins the
    live recurrent buffers the verifier writes in place. Its size is recorded
    on ``runtime`` (``anchor_nbytes``): it is what the server's admission
    charges for publishing a prompt.

    The lease also keeps a checkpoint where the prompt's prefill resumed the
    stored conversation (``resumed_at``), for the client that cancels the
    answer and sends another message in its place: that prompt leaves this
    one where the last turn ended, below the anchor. ``lease_point`` is that
    checkpoint when the restore took the conversation's only copy at its end,
    where no checkpoint is stored (``LeaseReturn.anchor``). Without it the
    next turn resumed at whatever older checkpoint the budget had kept, or
    read the conversation back from SSD beside this lease (12 November: 1.83
    s to first text and two copies for a moment, at 118K tokens).
    """

    import mlx.core as mx

    from .cache_state import snapshot_untrimmable_cache

    prompt_len = int(prompt_len)
    if one_copy_store_cache(cache) and not qsa_entries(cache):
        trim_oversized_window_caches(cache)
    # For a runtime that opted into the store (``one_copy_store``; Inkling 2 Mini), the read's own
    # checkpoint at the prompt's end, when its retention kept one, is this state already copied and
    # evaluated (``generation._capture_gdn_boundary``): the anchor is that record, not a second
    # copy beside it for the whole answer (180 MB). The fixed-M4 verifier's runtime keeps its own
    # copy, as it always has.
    at_end = None
    if runtime is not None and not one_copy_runtime(runtime):
        at_end = next(
            (record for record in (boundaries or ()) if int(record[0]) == prompt_len), None
        )
    snapshot = at_end[1] if at_end is not None else snapshot_untrimmable_cache(cache)
    leaves = [
        leaf
        for state in snapshot.states
        if state is not None
        for leaf in (state if isinstance(state, (list, tuple)) else [state])
        if isinstance(leaf, mx.array)
    ]
    if leaves:
        mx.eval(*leaves)
    if runtime is not None:
        _record_anchor_nbytes(runtime, sum(int(leaf.nbytes) for leaf in leaves))
    kept = [
        record for record in (boundaries or ())
        if int(record[0]) != prompt_len
    ]
    if (
        runtime is not None
        and not one_copy_runtime(runtime)
        and any(int(record[0]) < prompt_len - 1 for record in kept)
    ):
        # Prefill captures a boundary at prompt_len - 1 (prompt_ids[:-1]); with
        # the prompt-end anchor right beside it at prompt_len, keeping both
        # duplicates a full recurrent/window snapshot (180+ MiB) for a 1-token
        # gap while an earlier anchor already covers divergent restores.
        kept = [
            record for record in kept
            if int(record[0]) != prompt_len - 1
        ]
    if lease_point is not None:
        kept.append(lease_point)
    return {
        "keep_live_ref": True,
        "mtp_history_snapshot": None,
        "mtp_history_cache_ref": committed_mtp_cache,
        "gdn_boundaries": [*kept, (prompt_len, snapshot, hidden)],
        "resumed_at": int(resumed_at),
    }


def anchor_nbytes(rt: Any) -> int | None:
    """Bytes one prompt anchor holds on this runtime, once one was measured.

    The recurrent state is fixed-size (115,642,384 bytes on Flash-Next), so
    the first prefill measures it for every later admission (``note_anchor``;
    a prompt lease measures it too). None before that: the admission then
    prices the publication as the copy it used to be, which only ever
    over-charges.
    """

    value = getattr(rt, "one_copy_anchor_nbytes", None)
    return int(value) if isinstance(value, int) and value > 0 else None


def note_anchor(rt: Any, cache: Any) -> None:
    """Measure, without taking one, what a prompt anchor of ``cache`` holds.

    An anchor is a copy of the cache's recurrent (untrimmable) state, so its
    size is the sum of those leaves' sizes, read from their shapes. Until a
    prompt lease measured it, the admission priced a publication at the
    whole conversation: the first long prompt of every process was charged a
    second copy of its state (6.3 GB at 194K tokens, 2026-11-12 n4a2) that
    the one-copy store never makes, which shed other sessions' banks to make
    room and put a cold prompt near the full window over the engine's limit.
    Every prefill measures it here, the server's boot warmup first.
    """

    if rt is None or anchor_nbytes(rt) is not None:
        return
    from .cache_state import _is_trimmable

    import mlx.core as mx

    def leaves(value: Any):
        if isinstance(value, mx.array):
            yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from leaves(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from leaves(item)

    total = 0
    for entry in cache or ():
        if _is_trimmable(entry):
            continue
        total += sum(int(leaf.nbytes) for leaf in leaves(getattr(entry, "state", None)))
    _record_anchor_nbytes(rt, total)


def prefill_slack_rows(rt: Any, prompt_tokens: int, max_tokens: int) -> int:
    """Rows a one-copy prefill allocates past the prompt, or 0.

    The prefill sizes its QSA buffers once to the verifier bank's rows
    (``prefill_rows_target``): the answer's reserve rounded up to the
    capacity bucket, allocated when the prompt is written instead of when
    the bank is built.
    """

    if not one_copy_runtime(rt):
        return 0
    from .graphbank import FixedM4CapacityPlan

    plan = FixedM4CapacityPlan.for_request(max(1, int(max_tokens)), runtime=rt)
    target = prefill_rows_target(rt, prompt_tokens, plan)
    return max(0, int(target) - max(0, int(prompt_tokens)))


def _record_anchor_nbytes(rt: Any, nbytes: int) -> None:
    if int(nbytes) <= 0:
        return
    try:
        rt.one_copy_anchor_nbytes = int(nbytes)
    except Exception:
        # A runtime that takes no attributes keeps the copy price.
        pass


class LeaseReturn:
    """What a warm prefill needs to give its lease back if it stops early.

    Taken right after the restore handed the prefill a one-copy lease, before
    anything is written: the recurrent state at the restore point (the
    entry's checkpoint there or a real copy, 115.6 MB on Flash-Next, so the
    prefill's in-place writes cannot touch it) and the attention and
    draft-history offsets there. ``give_back``
    banks the lease again at that point (``SessionBank.return_lease``); a
    later restore rewinds whatever the prefill wrote past it.
    """

    def __init__(self, bank, runtime, *, cache, mtp_history_cache, token_ids,
                 hidden, source, boundaries=()):
        import mlx.core as mx

        from .cache_state import snapshot_untrimmable_cache
        from .session_bank import _cache_kv_offset

        self.bank = bank
        self.runtime = runtime
        self.cache = cache
        self.mtp_history_cache = mtp_history_cache
        self.token_ids = token_ids
        self.source = source
        self.boundaries = list(boundaries or ())
        self.kv_offset = _cache_kv_offset(cache)
        self.mtp_offset = (
            _cache_kv_offset(mtp_history_cache) if mtp_history_cache is not None else None
        )
        # An answer is kept with a copy of the recurrent state at its end, the entry's checkpoint
        # at its own length: this very state, made while the client was at work. Another copy, and
        # the wait for it, cost every turn 78 ms beside a busy processor (17 turns, 26 December 2026).
        end = len(self.token_ids)
        snapshot = next((record[1] for record in self.boundaries if int(record[0]) == end), None)
        if snapshot is None:
            snapshot = snapshot_untrimmable_cache(cache)
        leaves = [
            leaf
            for state in snapshot.states
            if state is not None
            for leaf in (state if isinstance(state, (list, tuple)) else [state])
            if isinstance(leaf, mx.array)
        ]
        if leaves:
            mx.eval(*leaves)
        self.anchor = (end, snapshot, hidden)

    def give_back(self) -> Any:
        if self.kv_offset is None:
            return None
        return self.bank.return_lease(
            self.runtime,
            token_ids=self.token_ids,
            cache=self.cache,
            mtp_history_cache=self.mtp_history_cache,
            anchor=self.anchor,
            kv_offset=self.kv_offset,
            mtp_offset=self.mtp_offset,
            source=self.source,
            boundaries=self.boundaries,
        )


def lease_return(bank, runtime, *, restore_mode, cache, mtp_history_cache, token_ids,
                 hidden, source, boundaries=()) -> LeaseReturn | None:
    """A ``LeaseReturn`` when the restore handed over a one-copy lease, else None."""

    if (
        str(restore_mode) != "reference_lease"
        or token_ids is None
        or not callable(getattr(bank, "return_lease", None))
    ):
        return None
    from .session_bank import _one_copy_cache

    if not _one_copy_cache(cache):
        return None
    return LeaseReturn(
        bank, runtime, cache=cache, mtp_history_cache=mtp_history_cache,
        token_ids=token_ids, hidden=hidden, source=source, boundaries=boundaries,
    )


def hand_back_on_raise(callback, bank, live_cache):
    """``callback`` that hands the verifier's buffers back before a raise leaves.

    A client that cancels an answer raises out of the token callback. The
    prompt's lease is then the conversation's only copy, and the verifier's
    bank still holds it as tensor-offset adapters whose offset the session
    bank cannot read: the restore took the answer's rows for the prompt's own
    and resumed a recurrent state the answer had already advanced (a retry
    decoded other tokens than an uninterrupted turn, 2026-09-30). Demoting
    here, as the end of every answer does (whole buffers, no compaction),
    leaves stock containers that say how far the answer ran, and the restore
    rewinds them to the prompt's anchor. The callback runs between rounds,
    when every buffer is whole; a raise inside a round leaves the adapters,
    and the bank refuses a lease it cannot read (``session_bank._lease_advance``).
    ``live_cache`` returns the trunk cache the answer is decoding into.

    The containers are converted on a copy of that list and published in one
    step. Converted in place, a demotion that failed halfway left stock layers
    beside adapters, and the bank read the stock layers' offset as the whole
    lease's; now a failure leaves every adapter, and the lease is refused.
    """

    def emit(tokens):
        try:
            callback(tokens)
        except BaseException:
            try:
                live = live_cache()
                restored = list(live)
                bank.demote(restored, compact=False, keep_capacity=True)
                live[:] = restored
            except Exception as exc:  # the raise below is the caller's news
                import sys

                print(
                    f"[mtplx] one-copy hand-back on a cancelled answer failed ({exc}); "
                    "its lease will not be served",
                    file=sys.stderr,
                )
            raise

    return emit


def prefill_rows_scope(rows: int):
    """``qwen4_exp.qsa_rows_target(rows)``, or a no-op for 0 (no model import)."""

    import contextlib

    if int(rows or 0) <= 0:
        return contextlib.nullcontext()
    from .models.qwen4_exp import qsa_rows_target

    return qsa_rows_target(int(rows))


def _qsa_ratio(rt: Any) -> int:
    model = getattr(rt, "model", None)
    text = getattr(model, "language_model", model)
    args = getattr(text, "args", None) or getattr(getattr(text, "model", None), "args", None)
    return max(1, int(getattr(args, "indexer_compress_ratio", 4) or 4))
