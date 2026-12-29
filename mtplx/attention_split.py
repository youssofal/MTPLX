"""Split-SDPA hooks for long-context full-attention diagnostics."""

from __future__ import annotations

import inspect
import io
import os
import re
import threading
import weakref
from typing import Any

import mlx.core as mx

from .attention_context import (
    current_attention_phase,
    format_kv_attention_record,
    note_kv_attention_record,
)
from .attention_math import attention_gate
from .compile_state import in_compiled_step_body, is_compile_trace_error
from .kernels import attention_verify
from .rope_origin import (
    cache_owns_rotary_origin,
    note_unowned_rotary_origin,
    rope_offset_of,
)


#: A prefill forward at least this wide may take the tensor-unit attention for
#: 256-wide heads (kernels/prefill_attention_nax.py); narrower ones keep MLX's.
_PREFILL_ATTENTION_NAX_MIN_ROWS = 256

# macOS interactive GPU watchdog budgets (query_rows * kv_len) for eager
# full-attention prefill on non-NAX Apple Silicon (#422). M1/M2 matches the
# proven 4M budget used in the Inkling watchdog split; M3 and M4 get 16M so only
# long-context prefills/restored suffixes split. The M3 needs it for its time
# limit, the M4 for its memory: without tensor units MLX writes the score of every
# new token against every earlier one for a 256-wide head. For 16 heads, 2,048 rows
# and 32,771 keys that call peaked at 2.2 GB, its slices at 0.6, and no memory bill
# counts it. M5+ has a fused kernel without such a table and stays single-launch (0).
_PREFILL_WATCHDOG_BUDGET_M1_M2 = 4 * 1024 * 1024
_PREFILL_WATCHDOG_BUDGET_M3_M4 = 16 * 1024 * 1024


def _gpu_generation() -> int:
    """Return Apple Silicon GPU generation (13=M1, 14=M2, 15=M3, 16=M4, 17=M5), or 0."""
    try:
        from .nax_detect import gpu_architecture

        arch = gpu_architecture() or ""
    except Exception:
        return 0
    match = re.search(r"g(\d+)", str(arch).lower())
    return int(match.group(1)) if match else 0


def _prefill_watchdog_work_budget() -> int:
    """Max ``q_len * kv_len`` per synchronous SDPA Metal command buffer during eager prefill.

    Returns 0 when disabled (M5+ or explicit ``MTPLX_PREFILL_SDPA_WATCHDOG_SPLIT=0``).
    """
    raw = os.environ.get("MTPLX_PREFILL_SDPA_WATCHDOG_SPLIT")
    if raw is not None and raw.strip():
        low = raw.strip().lower()
        if low in {"0", "false", "no", "off"}:
            return 0
        if low in {"1", "true", "yes", "on"}:
            return _PREFILL_WATCHDOG_BUDGET_M1_M2
        try:
            return max(0, int(low))
        except ValueError:
            pass
    gen = _gpu_generation()
    if 0 < gen <= 14:
        return _PREFILL_WATCHDOG_BUDGET_M1_M2
    if gen in (15, 16):
        return _PREFILL_WATCHDOG_BUDGET_M3_M4
    return 0


def _kv_seq_len(kv: Any) -> int:
    if isinstance(kv, mx.array) and kv.ndim >= 3:
        return int(kv.shape[2])
    if isinstance(kv, tuple) and kv and all(isinstance(t, mx.array) and t.ndim >= 3 for t in kv):
        return int(kv[0].shape[2])
    return 0


def _slice_kv_prefix(kv: Any, key_end: int) -> Any | None:
    if isinstance(kv, mx.array) and kv.ndim >= 3:
        return kv[:, :, :key_end, :]
    if isinstance(kv, tuple) and kv and all(isinstance(t, mx.array) and t.ndim >= 3 for t in kv):
        return tuple(t[:, :, :key_end, :] for t in kv)
    return None


def _env_enabled(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Packed-GQA verify threshold defaults (#506):
# - 8192 on M5+ (tensor-unit GPUs where NAX/stock SDPA crossover sits near 8K).
# - 2048 on M1-M4 Macs (no tensor units; stock MLX SDPA sweeps KV per query
#   row on GQA!=8 / head_dim=256 verify windows, so packed-GQA wins far below
#   8K).
_DEFAULT_GQA_PACKED_SDPA_THRESHOLD = 8192
_NON_NAX_GQA_PACKED_SDPA_THRESHOLD = 2048
_INT32_MAX = 0x7FFFFFFF
_UNSET = object()
_TAIL_CAUSAL_MASK_REGISTRY: dict[
    int,
    tuple[
        weakref.ref[mx.array],
        int,
        int,
        weakref.ref[Any] | None,
        int | None,
        int | None,
        weakref.ref[Any] | None,
        int | None,
        tuple[str, str],
    ],
] = {}
_TAIL_CAUSAL_MASK_LOCK = threading.Lock()
_CACHE_MASK_GROUP_COUNTER = 0
_DOT_SINK_PRODUCER_RE = re.compile(
    r'\{ rank=sink; "([^"]+)"; \}\s*\n(\d+) -> "\1"'
)
_DOT_PRIMITIVE_LABEL_RE = re.compile(r'\{ (\d+) \[label ="([^"]+)",')


def bump_cache_mask_epoch(cache: Any) -> int:
    """Increment ``cache._mtplx_mask_epoch`` whenever offset or buffer state changes.

    Pure Python integer counter — zero host/device sync and trace-safe under
    ``mx.compile``.
    """
    if cache is None:
        return 0
    epoch = int(getattr(cache, "_mtplx_mask_epoch", 0)) + 1
    try:
        cache._mtplx_mask_epoch = epoch
    except Exception:
        pass
    return epoch


def link_cache_mask_group(caches: Any) -> None:
    """Link sibling tensor-offset caches from one model cache list for shared mask reuse.

    Multi-layer models (e.g. Qwen3-Next / Qwen4) build one full-attention mask
    via ``cache[fa_idx].make_mask(N)`` and pass it to every full-attention layer
    in the same forward pass. Sharing a group token lets sibling layers accept
    that mask ONLY while their own pre-update epoch matches the mask's epoch,
    while unrelated caches (even with identical dimensions) never match.
    """
    global _CACHE_MASK_GROUP_COUNTER
    if not caches:
        return
    members = [
        entry
        for entry in caches
        if entry is not None and hasattr(entry, "_mtplx_mask_epoch")
    ]
    if len(members) < 2:
        return
    existing = getattr(members[0], "_mtplx_mask_group_id", None)
    concrete_offsets = [
        _mask_offset_concrete_int(getattr(entry, "offset", None))
        for entry in members
    ]
    offsets_aligned = (
        all(off is not None for off in concrete_offsets)
        and len(set(concrete_offsets)) == 1
    )
    if existing is not None and all(
        getattr(entry, "_mtplx_mask_group_id", None) == existing for entry in members
    ):
        for entry in members:
            try:
                entry._mtplx_mask_group_aligned = offsets_aligned
            except Exception:
                pass
        return
    with _TAIL_CAUSAL_MASK_LOCK:
        _CACHE_MASK_GROUP_COUNTER += 1
        group_id = _CACHE_MASK_GROUP_COUNTER
    for entry in members:
        try:
            entry._mtplx_mask_group_id = group_id
            entry._mtplx_mask_group_aligned = offsets_aligned
        except Exception:
            pass


def _tail_causal_mask_graph_sig(mask: mx.array) -> tuple[str, str] | None:
    """Zero-sync sink-primitive fingerprint for a bool mask (trace-safe under ``mx.compile``).

    ``mx.export_to_dot`` inspects MLX's in-memory C++ computation graph without
    calling ``mx.eval()`` or touching device memory. Recording ONLY the mask's
    own sink producer ``(primitive_id, label)`` (e.g. ``GreaterEqual``) stays
    invariant when an ancestor such as ``cache.offset`` is later evaluated, while
    immediately changing on in-place mutations like ``mask[:, 0] = False`` (which
    replace the sink producer with a new ``SliceUpdate`` node) or materialization
    (which drops the producer node entirely -> ``None``).
    """
    try:
        buf = io.StringIO()
        mx.export_to_dot(buf, mask)
        text = buf.getvalue()
        sink_match = _DOT_SINK_PRODUCER_RE.search(text)
        if sink_match is None:
            return None
        node_id = sink_match.group(2)
        label = ""
        for node_match in _DOT_PRIMITIVE_LABEL_RE.finditer(text):
            if node_match.group(1) == node_id:
                label = node_match.group(2)
                break
        return (node_id, label)
    except Exception:
        return None


def _mask_offset_concrete_int(offset_obj: Any) -> int | None:
    """Return a concrete integer offset without host sync under ``mx.compile``."""
    if offset_obj is None or isinstance(offset_obj, bool):
        return None
    if isinstance(offset_obj, int):
        return int(offset_obj)
    if isinstance(offset_obj, mx.array):
        if in_compiled_step_body() or offset_obj.size != 1:
            return None
        try:
            val = _host_value(offset_obj)
        except Exception:
            return None
        if val is None or isinstance(val, bool):
            return None
        return int(val)
    return None


def mark_tail_causal_mask(
    mask: mx.array,
    *,
    q_len: int,
    capacity: int,
    cache: Any = None,
) -> mx.array:
    """Record provenance for a cache-adapter tail-causal bool mask without host reads.

    Trace-safe under ``mx.compile``: binds the mask weakref to static
    ``(q_len, capacity)`` dimensions, the originating ``cache`` weakref (plus
    sibling group token when linked), its monotonic ``_mtplx_mask_epoch``,
    offset-array identity and materialized concrete offset, and a zero-sync
    graph fingerprint so stale-offset, cross-cache, misaligned-sibling, or
    in-place mutated masks never pass.

    Fails closed when ``_tail_causal_mask_graph_sig`` is unavailable (returns
    ``None``): the mask is NOT registered and will never pass provenance.
    """
    graph_sig = _tail_causal_mask_graph_sig(mask)
    if graph_sig is None:
        return mask

    mask_id = id(mask)
    cache_ref: weakref.ref[Any] | None = None
    group_id: int | None = None
    cache_epoch: int | None = None
    offset_ref: weakref.ref[Any] | None = None
    recorded_offset_int: int | None = None
    if cache is not None:
        try:
            cache_ref = weakref.ref(cache)
        except TypeError:
            cache_ref = None
        group_id = getattr(cache, "_mtplx_mask_group_id", None)
        cache_epoch = int(getattr(cache, "_mtplx_mask_epoch", 0))
        offset_obj = getattr(cache, "offset", None)
        recorded_offset_int = _mask_offset_concrete_int(offset_obj)
        if isinstance(offset_obj, mx.array):
            try:
                offset_ref = weakref.ref(offset_obj)
            except TypeError:
                offset_ref = None

    def _cleanup(_ref, key: int = mask_id) -> None:
        with _TAIL_CAUSAL_MASK_LOCK:
            entry = _TAIL_CAUSAL_MASK_REGISTRY.get(key)
            if entry is not None and entry[0] is _ref:
                _TAIL_CAUSAL_MASK_REGISTRY.pop(key, None)

    with _TAIL_CAUSAL_MASK_LOCK:
        _TAIL_CAUSAL_MASK_REGISTRY[mask_id] = (
            weakref.ref(mask, _cleanup),
            int(q_len),
            int(capacity),
            cache_ref,
            group_id,
            cache_epoch,
            offset_ref,
            recorded_offset_int,
            graph_sig,
        )
    return mask


def is_proven_tail_causal_mask(
    mask: Any,
    *,
    q_len: int,
    capacity: int,
    cache: Any = None,
    expected_epoch: int | None = None,
    expected_offset: Any = _UNSET,
) -> bool:
    """True iff ``mask`` came from our tail-causal cache-adapter ``make_mask`` helper
    for this exact cache (or linked sibling with matching offset) at its current
    offset epoch and has not been mutated in-place."""
    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_ or mask.ndim != 2:
        return False
    if int(mask.shape[-2]) != int(q_len) or int(mask.shape[-1]) != int(capacity):
        return False
    with _TAIL_CAUSAL_MASK_LOCK:
        entry = _TAIL_CAUSAL_MASK_REGISTRY.get(id(mask))
    if entry is None:
        return False
    (
        ref,
        expected_q,
        expected_cap,
        cache_ref,
        recorded_group_id,
        recorded_epoch,
        offset_ref,
        recorded_offset_int,
        recorded_graph_sig,
    ) = entry
    if (
        ref() is not mask
        or expected_q != int(q_len)
        or expected_cap != int(capacity)
    ):
        return False
    if cache_ref is not None:
        origin_cache = cache_ref()
        if origin_cache is None:
            return False
        if cache is not None:
            if origin_cache is cache:
                live_epoch = (
                    int(getattr(cache, "_mtplx_mask_epoch", 0))
                    if expected_epoch is None
                    else int(expected_epoch)
                )
                if live_epoch != recorded_epoch:
                    return False
                live_offset = (
                    getattr(cache, "offset", None)
                    if expected_offset is _UNSET
                    else expected_offset
                )
                if offset_ref is not None:
                    if offset_ref() is not live_offset:
                        return False
                elif recorded_offset_int is not None:
                    if _mask_offset_concrete_int(live_offset) != recorded_offset_int:
                        return False
            else:
                cache_group = getattr(cache, "_mtplx_mask_group_id", None)
                if recorded_group_id is None or cache_group != recorded_group_id:
                    return False
                live_epoch = (
                    int(getattr(cache, "_mtplx_mask_epoch", 0))
                    if expected_epoch is None
                    else int(expected_epoch)
                )
                if live_epoch != recorded_epoch:
                    return False
                # Sibling caches must ALSO prove equal offset (shared offset
                # array identity or equal materialized concrete integer) —
                # group + epoch alone allows linked caches initialized at
                # different offsets (e.g. 16 vs 32) to share a mismatched mask.
                live_offset = (
                    getattr(cache, "offset", None)
                    if expected_offset is _UNSET
                    else expected_offset
                )
                same_offset_obj = (
                    offset_ref is not None
                    and live_offset is not None
                    and offset_ref() is live_offset
                )
                if not same_offset_obj:
                    live_offset_int = _mask_offset_concrete_int(live_offset)
                    if recorded_offset_int is not None or live_offset_int is not None:
                        if (
                            recorded_offset_int is None
                            or live_offset_int is None
                            or live_offset_int != recorded_offset_int
                        ):
                            return False
                    else:
                        # Inside mx.compile, each promoted layer in a multi-layer
                        # cache (e.g. CompiledVerifyBank shadow twins) receives its
                        # own distinct tracer leaf for `cache[2]`. When sibling
                        # layers were linked outside the trace with proven-identical
                        # concrete offsets (`_mtplx_mask_group_aligned=True`) and
                        # still share the exact same pre-update mask epoch, their
                        # traced offsets remain in lockstep.
                        aligned_siblings = bool(
                            getattr(origin_cache, "_mtplx_mask_group_aligned", False)
                        ) and bool(getattr(cache, "_mtplx_mask_group_aligned", False))
                        if not aligned_siblings:
                            return False
        else:
            live_epoch = (
                int(getattr(origin_cache, "_mtplx_mask_epoch", 0))
                if expected_epoch is None
                else int(expected_epoch)
            )
            if live_epoch != recorded_epoch:
                return False
            live_offset = (
                getattr(origin_cache, "offset", None)
                if expected_offset is _UNSET
                else expected_offset
            )
            if offset_ref is not None:
                if offset_ref() is not live_offset:
                    return False
            elif recorded_offset_int is not None:
                if _mask_offset_concrete_int(live_offset) != recorded_offset_int:
                    return False
    elif cache is not None:
        return False
    if recorded_graph_sig is None:
        return False
    if _tail_causal_mask_graph_sig(mask) != recorded_graph_sig:
        return False
    return True


def _gqa_packed_nax_available() -> bool:
    try:
        from .nax_detect import nax_available

        return bool(nax_available())
    except Exception:
        return False


def _default_gqa_packed_threshold(*, enabled: bool) -> int:
    if not enabled:
        return _DEFAULT_GQA_PACKED_SDPA_THRESHOLD
    return (
        _DEFAULT_GQA_PACKED_SDPA_THRESHOLD
        if _gqa_packed_nax_available()
        else _NON_NAX_GQA_PACKED_SDPA_THRESHOLD
    )


def _parse_gqa_packed_threshold(
    raw: str | None,
    *,
    default: int,
    auto_default: int | None = None,
) -> tuple[int, bool]:
    """Parse ``MTPLX_GQA_PACKED_SDPA_THRESHOLD`` without raising on blanks.

    Returns ``(threshold, explicit)``. Accepts non-negative integers (including
    ``"0"`` to force packed-GQA on at any valid buffer capacity) and ``"auto"``
    for the hardware-appropriate default.
    """
    if raw is None:
        return max(0, int(default)), False
    token = str(raw).strip().lower()
    if not token:
        return max(0, int(default)), False
    if token == "auto":
        target = default if auto_default is None else auto_default
        return max(0, int(target)), False
    try:
        return max(0, int(token)), True
    except ValueError:
        return max(0, int(default)), False


def _resolve_gqa_packed_threshold(attn: Any) -> int:
    """Resolve the active packed-GQA threshold, honoring live env overrides."""
    hw_default = _default_gqa_packed_threshold(enabled=True)
    raw = os.environ.get("MTPLX_GQA_PACKED_SDPA_THRESHOLD")
    if raw is not None and raw.strip():
        configured = max(
            0,
            int(getattr(attn, "_mtplx_gqa_packed_sdpa_threshold", hw_default)),
        )
        parsed, _ = _parse_gqa_packed_threshold(
            raw,
            default=configured,
            auto_default=hw_default,
        )
        return parsed
    configured = getattr(attn, "_mtplx_gqa_packed_sdpa_threshold", None)
    if configured is not None:
        if getattr(attn, "_mtplx_gqa_packed_sdpa_threshold_explicit", False):
            return max(0, int(configured))
        if int(configured) != _DEFAULT_GQA_PACKED_SDPA_THRESHOLD:
            return max(0, int(configured))
    return hw_default


def _dense_kv_buffers(
    cache: Any,
    fetched_keys: Any,
    fetched_values: Any,
) -> tuple[mx.array | None, mx.array | None]:
    """Return dense backing ``(keys, values)`` buffers once without copies.

    Prefers plain full-capacity instance buffers (``KVCache`` /
    ``TailOwnedKVCache``) and tensor-offset adapter slots
    (``TensorOffsetKVCache``) so the packed kernel never forces a whole-buffer
    slice copy or re-evaluates concatenating ``.keys`` properties multiple
    times. Rejects non-array containers (e.g. ``QuantizedKVCache`` tuples) so
    callers fall back cleanly.
    """
    if cache is None:
        return None, None
    fields = getattr(cache, "__dict__", {})
    if "keys" in fields or "values" in fields:
        k = fields.get("keys")
        v = fields.get("values")
        if isinstance(k, mx.array) and isinstance(v, mx.array):
            return k, v
        return None, None
    slots = fields.get("cache")
    if (
        isinstance(slots, (list, tuple))
        and len(slots) >= 2
        and isinstance(slots[0], mx.array)
        and isinstance(slots[1], mx.array)
    ):
        return slots[0], slots[1]
    if hasattr(cache, "active_block_slices"):
        if isinstance(fetched_keys, mx.array) and isinstance(fetched_values, mx.array):
            return fetched_keys, fetched_values
        return None, None
    if not hasattr(cache, "paged_attention"):
        k = getattr(cache, "keys", None)
        v = getattr(cache, "values", None)
        if isinstance(k, mx.array) and isinstance(v, mx.array):
            return k, v
    return None, None


# KV attention diagnostic (issue #526: all-NaN logits under q4/q8 KV with no
# way to tell from the log which attention route produced them).
#
#   MTPLX_KV_ATTENTION_TRACE=1          one line per full-attention call here
#   MTPLX_KV_ATTENTION_TRACE=nonfinite  every call's output is checked; only
#                                       non-finite ones print
#   unset                               no device read and no sync
#
# In every mode each trunk layer's latest call is recorded, host facts only,
# in the current request's record (attention_context), and a request that
# fails with non-finite logits reports the first layer's record. Checking an
# output costs a sync per layer, which is why it is opt-in. A compiled step
# runs this Python body at trace time only: its record is kept as a trace
# and its printed line says offset=traced and finite=traced.


def _kv_attention_trace_mode() -> str:
    raw = (os.environ.get("MTPLX_KV_ATTENTION_TRACE") or "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return ""
    if raw in ("nonfinite", "non_finite", "non-finite"):
        return "nonfinite"
    return "all"


def _kv_cache_bits(cache: Any) -> int | str:
    if cache is None:
        return "-"
    if getattr(cache, "turboquant", False):
        return "turboquant"
    bits = getattr(cache, "kv_bits", None)  # promoted quantized adapter
    if bits is None and getattr(cache, "kv_quant", False):
        bits = cache.kv_quant_config.bits  # eager quantized pages
    return 16 if bits is None else int(bits)


def _kv_cache_capacity(cache: Any) -> int | None:
    if cache is None:
        return None
    capacity = getattr(cache, "capacity", None)  # paged caches and adapters
    if isinstance(capacity, int):
        return capacity
    # Plain instance attributes only: on some containers ``keys`` is a
    # property that dequantizes or concatenates the whole cache.
    fields = getattr(cache, "__dict__", {})
    keys = fields.get("keys")
    if keys is None and isinstance(fields.get("cache"), list) and fields["cache"]:
        keys = fields["cache"][0]  # tensor-offset adapters: [keys, values, offset]
    shape = getattr(keys, "shape", None)
    return int(shape[2]) if shape is not None and len(shape) == 4 else None


def _kv_mask_kind(mask: Any) -> str:
    if mask is None:
        return "none"
    if isinstance(mask, str):
        return mask
    return "array_" + str(getattr(mask, "dtype", "?")).removeprefix("mlx.core.")


def _host_value(value: Any) -> Any:
    """``value.item()`` eagerly; None while ``mx.compile`` traces it."""
    try:
        return value.item()
    except ValueError as exc:
        if is_compile_trace_error(exc):
            return None
        raise


def _note_kv_attention(
    attn: Any,
    cache: Any,
    queries: Any,
    output: Any,
    mask: Any,
    route: str,
    fallback: str,
) -> None:
    layer = int(getattr(attn, "_mtplx_full_attention_index", -1))
    if layer < 0:
        # Not a trunk full-attention layer (a draft head sharing the class):
        # its call never feeds the target logits a failure reports.
        return
    offset = getattr(cache, "offset", None) if cache is not None else None
    shown_offset: Any = (
        offset if isinstance(offset, int) else ("array" if isinstance(offset, mx.array) else "-")
    )
    traced = in_compiled_step_body()
    finite = "unchecked"
    mode = _kv_attention_trace_mode()
    if mode:
        verdict = _host_value(mx.all(mx.isfinite(output)))
        if verdict is None:
            traced = True
        finite = "traced" if verdict is None else str(int(bool(verdict)))
        if isinstance(offset, mx.array):
            value = _host_value(offset)
            shown_offset = "traced" if value is None else int(value)
    record = (
        layer,
        current_attention_phase(),
        "none" if cache is None else type(cache).__name__,
        _kv_cache_bits(cache),
        route,
        queries.dtype,
        shown_offset,
        _kv_cache_capacity(cache),
        int(queries.shape[2]),
        _kv_mask_kind(mask),
        fallback,
        finite,
    )
    note_kv_attention_record(layer, record, traced=traced)
    if mode == "all" or (mode == "nonfinite" and finite == "0"):
        import sys as _sys

        print(format_kv_attention_record(record), file=_sys.stderr, flush=True)


def _paged_route_label(cache: Any) -> str:
    """Route label for a call the cache's own ``paged_attention`` served."""
    if getattr(cache, "kv_quant", False):
        # Eager quantized pages latch one numerics route per request.
        return "paged_kv_quant_" + str(getattr(cache, "_kv_quant_route", None) or "unlatched")
    return "paged_kernel"


def _paged_decline_label(cache: Any, mask: Any) -> str:
    """Why ``paged_attention`` returned None (host data only)."""
    if isinstance(mask, mx.array) and hasattr(cache, "rollback_state"):
        # Tensor-offset paged adapters build capacity-wide array masks and
        # their kernels take only causal/None masks.
        return "array_mask"
    bailout = getattr(cache, "paged_attention_last_bailout", None)
    if isinstance(bailout, dict) and bailout.get("reason"):
        return "last_bailout_" + str(bailout["reason"])
    return "paged_declined"


# F23b (2026-08-16): packed-GQA route declines. Counted only when the lane
# is enabled AND the call is a verify-shaped dense-cache window (q_len 2..4,
# cache present, blockwise/paged lanes not owning attention) yet the route
# still fell back to fused SDPA. By-design non-applicability (q_len 1
# decode, prefill, paged-cache calls) is never counted. Import-stable
# surface for /health; increments happen only on the declined path —
# engaged calls skip the block via the same gate bool the router uses.
# Kernel-level contract bails have their own precise counters in
# mtplx.kernels.sdpa_gqa_packed.gqa_packed_bail_counts. Inside a compiled
# verify graph this python body runs at trace time only, so traced-path
# declines count once per trace, not once per replay.
gqa_packed_route_bail_counts: dict[str, int] = {}


def _count_gqa_packed_route_bail(reason: str) -> None:
    gqa_packed_route_bail_counts[reason] = (
        gqa_packed_route_bail_counts.get(reason, 0) + 1
    )


#: The positive receipt next to the bail counts above (issue #506): how often
#: the packed route ACCEPTED a verify window, keyed ``q<rows>_cap<bucket>``.
#: Read both the same way. They are cumulative since boot, and they tick in
#: Python, so inside the compiled verifier they count graph TRACES, not calls:
#: one trace per (window, capacity bucket), and the compiled graph then runs
#: the kernel on every call without coming back here. Warm-up traces small
#: capacities, so ``capacity_below_threshold`` on a fresh daemon is warm-up,
#: not the first request. Above the compiled-verify context fence the verifier
#: runs eagerly and both counters count calls.
gqa_packed_route_engaged_counts: dict[str, int] = {}


def _count_gqa_packed_route_engaged(q_len: int, capacity: int) -> None:
    # An eager cache grows 256 rows at a time; a power-of-two bucket keeps the
    # key set small over a long session.
    bucket = 1 << max(0, int(capacity).bit_length() - 1)
    key = f"q{int(q_len)}_cap{bucket}"
    gqa_packed_route_engaged_counts[key] = (
        gqa_packed_route_engaged_counts.get(key, 0) + 1
    )


def _env_index_set(name: str) -> set[int]:
    raw = os.environ.get(name, "")
    out: set[int] = set()
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        out.add(int(part))
    return out


def _cache_offset_value(cache: Any) -> int | mx.array:
    return getattr(cache, "offset", 0) if cache is not None else 0


def _cache_rope_offset(cache: Any) -> int | mx.array:
    """Where the rope rotates the next row: the cache's own rotary origin.

    A stock cache has none, so this is its host offset. A tensor-offset
    cache of the compiled routes owns one (``rope_origin.RotaryOrigin``): the
    plain offset array for a text request and ``offset + rope_delta`` for an
    image request, so the traced graph never reads the request context.
    """

    return rope_offset_of(cache) if cache is not None else 0


def _cache_offset_static_int(cache: Any) -> int | None:
    offset = _cache_offset_value(cache)
    if isinstance(offset, mx.array):
        return None
    return int(offset or 0)


def _cache_offset_int(cache: Any) -> int:
    offset = _cache_offset_value(cache)
    if isinstance(offset, mx.array):
        if offset.size != 1:
            return int(mx.max(offset).item())
        return int(offset.item())
    return int(offset or 0)


def split_sdpa_mask(
    mask: Any | None,
    *,
    query_start: int,
    query_end: int,
    key_end: int,
) -> Any | None:
    """Slice an SDPA mask for a query chunk without changing causal semantics."""

    if mask is None or mask == "causal":
        return mask
    return mask[..., query_start:query_end, :key_end]


#: Keys MLX's product of scores and values takes at a time without tensor units.
_KEY_STEP = 16


def _kept_for_reuse() -> int:
    """Bytes of freed buffers MLX keeps for the next array of nearly the same size."""

    limit = mx.set_cache_limit(1 << 60)  # the only way to read it; no other thread may meet a low one
    mx.set_cache_limit(limit)
    return int(limit)


def split_sdpa_output(
    *,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    scale: float,
    mask: Any | None,
    cache: Any | None,
    chunk_size: int,
    cached_prefix_len: int,
    sync_eval_chunks: bool = False,
) -> mx.array:
    """Run full-precision SDPA in query chunks.

    Each query row is independent mathematically, but MLX's fused SDPA kernels
    can use shape-dependent reduction paths. Treat this as a diagnostic or a
    candidate that still needs the normal acceptance-decision parity gates.
    When ``sync_eval_chunks`` is True, each query slice is synchronously
    evaluated so Metal commits and retires separate command buffers under the
    macOS interactive GPU watchdog (#422).
    """

    from mlx_lm.models.base import scaled_dot_product_attention

    q_len = int(queries.shape[2])
    chunk = max(1, int(chunk_size))
    kv_total = _kv_seq_len(keys)
    if q_len <= chunk or kv_total <= 0:
        return scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=scale,
            mask=mask,
        )

    # Without tensor units the library writes the score of every row against every key. A slice cut to the keys it may
    # see writes a table of a size of its own, and the next layer uses them all again while they fit into what MLX
    # keeps, beside the layer's other arrays. Past that every slice waits for new memory: 2,048 rows behind 75,000
    # tokens took a 27B 27 s instead of 22 with the kernels of an M3 Ultra (#768). There every slice reads all keys,
    # so one table serves them all, and its mask hides the later ones. That scores up to an eighth more pairs, so a
    # short chat keeps its own.
    tables = int(queries.shape[0]) * int(queries.shape[1]) * q_len * kv_total * queries.dtype.size
    fit = 4 * tables <= 3 * _kept_for_reuse()
    outputs: list[mx.array] = []
    end = 0
    while end < q_len:
        start, end = end, end + chunk
        if not fit:
            if q_len - end < _KEY_STEP:
                end = q_len
        elif chunk >= 8 * _KEY_STEP:
            # MLX adds a row's keys in steps of 16 and starts with what is left over. A slice whose keys end on a
            # step adds them in the order of the single call, so past 4,096 keys, where its softmax is one kernel,
            # every row gets the bits of the single call. A few last rows go with the slice before them: up to
            # eight would take yet another kernel.
            end -= (int(cached_prefix_len) + end) % _KEY_STEP
            if q_len - end < _KEY_STEP:
                end = q_len
        end = min(end, q_len)
        key_end = min(kv_total, int(cached_prefix_len) + end) if fit else kv_total
        sliced_keys = _slice_kv_prefix(keys, key_end)
        sliced_values = _slice_kv_prefix(values, key_end)
        if sliced_keys is None or sliced_values is None:
            return scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=scale,
                mask=mask,
            )
        chunk_mask = split_sdpa_mask(
            mask,
            query_start=start,
            query_end=end,
            key_end=key_end,
        )
        if not fit and isinstance(mask, str):  # "causal"
            rows = mx.arange(int(cached_prefix_len) + start, int(cached_prefix_len) + end)
            chunk_mask = rows[:, None] >= mx.arange(kv_total)[None]
        chunk_out = scaled_dot_product_attention(
            queries[:, :, start:end, :],
            sliced_keys,
            sliced_values,
            cache=cache,
            scale=scale,
            mask=chunk_mask,
        )
        if sync_eval_chunks:
            mx.eval(chunk_out)
        outputs.append(chunk_out)
    return mx.concatenate(outputs, axis=2)


def _attention_has_gated_q_proj(attn: Any) -> bool:
    q_proj = getattr(attn, "q_proj", None)
    q_norm = getattr(attn, "q_norm", None)
    if q_proj is None or q_norm is None:
        return False
    weight = getattr(q_proj, "weight", None)
    norm_weight = getattr(q_norm, "weight", None)
    if weight is None or norm_weight is None:
        return False
    num_heads = int(getattr(attn, "num_attention_heads", getattr(attn, "n_heads", 0)))
    expected = 2 * num_heads * int(norm_weight.shape[0])
    return int(weight.shape[0]) == expected


def _prefill_attention_nax_wanted(attn: Any, x: mx.array, mask: Any) -> bool:
    """Whether this forward takes the body below for the tensor-unit attention
    of 256-wide heads (kernels/prefill_attention_nax.py): an eager prefill
    forward of at least _PREFILL_ATTENTION_NAX_MIN_ROWS rows with the causal
    mask, on a layer whose heads are 256 wide, with the route switched on.
    The body is the stock forward row for row up to the attention call."""

    if not (isinstance(mask, str) and mask == "causal"):
        return False
    if x.ndim != 3 or int(x.shape[1]) < _PREFILL_ATTENTION_NAX_MIN_ROWS:
        return False
    if int(getattr(attn, "head_dim", 0) or 0) != 256:
        return False
    if current_attention_phase() != "prefill" or in_compiled_step_body():
        return False
    from .kernels import prefill_attention_nax

    return prefill_attention_nax.route_enabled()


def _stock_rotated_qk(attn, queries, keys, offset):
    batch, rows = queries.shape[:2]
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    keys = attn.k_norm(keys.reshape(batch, rows, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    if offset is None:
        return attn.rope(queries), attn.rope(keys)
    return attn.rope(queries, offset=offset), attn.rope(keys, offset=offset)


def _install_split_attention_hook(attn: Any) -> bool:
    cls = type(attn)
    if getattr(cls, "_mtplx_split_full_attention_installed", False):
        return False

    original_call = cls.__call__

    def split_call(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        *,
        projections=None,
        output_projection=None,
    ) -> mx.array:
        route_off = not getattr(self, "_mtplx_split_full_attention_enabled", False)
        nax_prefill = route_off and _prefill_attention_nax_wanted(self, x, mask)
        if route_off and not nax_prefill and not cache_owns_rotary_origin(cache):
            # No MTPLX attention route asked for, and the cache has no rotary
            # origin of its own: the stock forward, untouched. A cache that
            # owns one (an image request on a compiled route) rotates at it
            # below; the body under it is the stock forward's, row for row.
            # The canary first: a tensor-offset cache that SHOULD have owned
            # one is counted here, before the stock forward ropes it plainly.
            if current_attention_phase() != "decode_verify" or not (
                _attention_has_gated_q_proj(self)
            ):
                note_unowned_rotary_origin(cache)
                return original_call(self, x, mask=mask, cache=cache)
            # A gated verify forward takes the body as well (its rope reads
            # the offset through rope_offset_of, which runs the same canary).
            # With no route asked for, every lane below stays off (blockwise
            # included, which has a switch of its own) and the body is the
            # stock forward row for row, except that its gate goes through
            # attention_gate: mlx-lm's ``output * mx.sigmoid(gate)`` runs a
            # standalone sigmoid eagerly and a fused one inside the compiled
            # verifier's trace, which differ in the last bit of some bfloat16
            # and float32 values (mtplx/attention_math.py).
        if not _attention_has_gated_q_proj(self):
            return original_call(self, x, mask=mask, cache=cache)

        from mlx_lm.models.base import scaled_dot_product_attention

        B, L, _ = x.shape
        if projections is None:
            projections = attention_verify.project(self, x)
        if projections is None:
            q_proj_output, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        else:
            q_proj_output, keys, values = projections
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1),
            2,
            axis=-1,
        )
        # (The gate stays the split's 4-D view: see the tail.)

        rope_offset = _cache_rope_offset(cache)
        rotated = attention_verify.output(self, q_proj_output, keys, rope_offset)
        if rotated is None:
            queries, keys = _stock_rotated_qk(self, queries, keys, None if cache is None else rope_offset)
        else:
            queries, keys = rotated
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
            0,
            2,
            1,
            3,
        )

        cached_prefix_len = _cache_offset_static_int(cache)
        pre_update_mask_epoch = (
            int(getattr(cache, "_mtplx_mask_epoch", 0)) if cache is not None else None
        )
        pre_update_offset_obj = (
            getattr(cache, "offset", None) if cache is not None else _UNSET
        )
        blockwise_threshold = int(
            getattr(self, "_mtplx_blockwise_full_attention_threshold", 1024)
        )
        can_slice_mask = (
            mask is None
            or (isinstance(mask, str) and mask == "causal")
            or isinstance(mask, mx.array)
        )
        blockwise_enabled = bool(
            cache is not None
            and not (route_off and not cache_owns_rotary_origin(cache))
            and getattr(self, "_mtplx_blockwise_full_attention_enabled", False)
            and cached_prefix_len is not None
            and cached_prefix_len >= blockwise_threshold
            and hasattr(cache, "update_without_fetch")
            and hasattr(cache, "active_block_slices")
            and can_slice_mask
        )
        vllm_metal_paged_enabled = bool(
            cache is not None
            and getattr(self, "_mtplx_vllm_metal_paged_enabled", False)
            and hasattr(cache, "update_without_fetch")
            and hasattr(cache, "paged_attention")
            and int(B) == 1
            and can_slice_mask
        )
        if cache is not None:
            if blockwise_enabled or vllm_metal_paged_enabled:
                cache.update_without_fetch(keys, values)
            elif in_compiled_step_body() and getattr(self, "_mtplx_history_writer", None) is not None:
                from .graphbank import TensorOffsetKVCache
                from .kernels import history_rows
                if type(cache) is TensorOffsetKVCache:
                    write = history_rows.writer(self, cache.keys, cache.values, keys, values, cache.offset)
                    keys, values = cache.update_and_fetch(keys, values, write_rows=write)
                else:
                    keys, values = cache.update_and_fetch(keys, values)
            else:
                keys, values = cache.update_and_fetch(keys, values)

        chunk_size = int(getattr(self, "_mtplx_split_full_attention_chunk_size", 1))
        threshold = int(getattr(self, "_mtplx_split_full_attention_threshold", 1024))
        sdpa_2pass_enabled = bool(getattr(self, "_mtplx_sdpa_2pass_enabled", False))
        sdpa_2pass_threshold = int(getattr(self, "_mtplx_sdpa_2pass_threshold", 1024))
        sdpa_2pass_max_q = int(getattr(self, "_mtplx_sdpa_2pass_max_q", 16))
        should_use_2pass = (
            sdpa_2pass_enabled
            and cache is not None
            and cached_prefix_len is not None
            and cached_prefix_len >= sdpa_2pass_threshold
            and 0 < int(queries.shape[2]) <= sdpa_2pass_max_q
            and can_slice_mask
        )
        # Packed-row GQA verify kernel (speed-war Lane A, 2026-07-05): the
        # decode-verify q=2..4 window over a long dense KV. Uses the cache's
        # full capacity buffers + offset, so it works identically on the
        # eager stock KVCache (python offset) and inside the compiled verify
        # graph (TensorOffsetKVCache array offset). Threshold checks the
        # STATIC buffer capacity because the offset may be a traced array.
        gqa_packed_enabled = bool(
            getattr(self, "_mtplx_gqa_packed_sdpa_enabled", False)
        )
        raw_gqa_enable = os.environ.get("MTPLX_GQA_PACKED_SDPA")
        if (
            gqa_packed_enabled
            and raw_gqa_enable is not None
            and raw_gqa_enable.strip()
            and not _env_enabled("MTPLX_GQA_PACKED_SDPA", default=True)
        ):
            gqa_packed_enabled = False
        gqa_packed_threshold = _resolve_gqa_packed_threshold(self)
        if gqa_packed_enabled:
            from .kernel_selfcheck import lane_disabled

            gqa_packed_enabled = not lane_disabled("gqa_packed_sdpa")
        # MTPLX_GQA_PACKED_WIDE (2026-08-25 flat-decode): route q_len 5-16
        # to the query-group kernel instead of the second-bank path the QL
        # sweep measured as the depth cliff. Off = shipping behavior.
        gqa_packed_wide = _env_enabled("MTPLX_GQA_PACKED_WIDE")
        nax_flash = _env_enabled("MTPLX_NAX_FLASH_ROUTE", default=getattr(self, "_mtplx_default_nax_flash", False))
        nax_flash_wide = _env_enabled("MTPLX_NAX_FLASH_WIDE") and nax_flash
        gqa_packed_max_q = 16 if gqa_packed_wide else 8
        q_len = int(queries.shape[2])
        q_head_dim = int(queries.shape[3])
        packed_keys: mx.array | None = None
        packed_values: mx.array | None = None
        packed_capacity = 0
        packed_kv_valid = False
        packed_bounds_valid = False
        if (
            gqa_packed_enabled
            and cache is not None
            and not blockwise_enabled
            and not vllm_metal_paged_enabled
        ):
            packed_keys, packed_values = _dense_kv_buffers(cache, keys, values)
            if packed_keys is not None and packed_values is not None:
                packed_kv_valid = (
                    packed_keys.ndim == 4
                    and packed_values.ndim == 4
                    and int(packed_keys.shape[0]) == 1
                    and int(packed_values.shape[0]) == 1
                    and int(packed_keys.shape[1]) == int(packed_values.shape[1])
                    and int(packed_keys.shape[2]) == int(packed_values.shape[2])
                    and int(packed_keys.shape[3]) == q_head_dim
                    and int(packed_values.shape[3]) == q_head_dim
                )
                if packed_kv_valid:
                    packed_capacity = int(packed_keys.shape[2])
                    post_offset = _cache_offset_static_int(cache)
                    packed_bounds_valid = (
                        0 < packed_capacity <= _INT32_MAX
                        and q_len <= packed_capacity
                        and (
                            post_offset is None
                            or (q_len <= post_offset <= packed_capacity)
                        )
                    )
        should_use_gqa_packed = (
            gqa_packed_enabled
            and cache is not None
            and not blockwise_enabled
            and not vllm_metal_paged_enabled
            # 8 rows since 2026-07-21 (second float4 bank): depth 4's
            # verify window is q_len 5; QL <= 4 compiles identically.
            and 2 <= q_len <= max(
                gqa_packed_max_q,
                # MTPLX_NAX_FLASH_WIDE: the flash-decoding kernel also takes the
                # 9..32-row verify windows (context-copy blocks); the scalar
                # packed kernels still stop at their own limits and bail.
                32 if nax_flash_wide else 0,
            )
            and can_slice_mask
            and packed_kv_valid
            and packed_bounds_valid
            and packed_capacity >= gqa_packed_threshold
        )
        checked = getattr(self, "_mtplx_portable_thresholds", None)
        price_declined = False
        if should_use_gqa_packed and checked is not None:
            floor = checked.get(int(queries.shape[2]))
            if floor is None or int(cache.keys.shape[2]) < floor:
                price_declined = True
                should_use_gqa_packed = False
        if should_use_gqa_packed and isinstance(mask, mx.array):
            # Only the capacity-wide tail-causal bool mask emitted by our cache
            # adapters' make_mask helper for this exact cache & pre-update offset
            # epoch (and not mutated in-place) is equivalent to the kernel's
            # built-in semantics; any caller-supplied, windowed, stale-offset,
            # cross-cache, or mutated bool mask must fall back to stock SDPA.
            # A compiled check of the dense lane reads the bank up to the end of its reduction class (16,383 rows of
            # 16,384), and its mask ends there. A kernel with a reduction of its own stops at the last row written.
            view = 0 if checked is not None else int(getattr(cache, "attention_rows", 0) or 0)
            should_use_gqa_packed = is_proven_tail_causal_mask(
                mask,
                q_len=q_len,
                capacity=view or packed_capacity,
                cache=cache,
                expected_epoch=pre_update_mask_epoch,
                expected_offset=pre_update_offset_obj,
            )
        if (
            gqa_packed_enabled
            and not should_use_gqa_packed
            and cache is not None
            and not blockwise_enabled
            and not vllm_metal_paged_enabled
            and 2 <= q_len <= gqa_packed_max_q
        ):
            # F23b: enabled verify-shaped dense-cache window that the packed
            # route declined — record why (bail path only).
            if packed_keys is None or packed_values is None:
                _count_gqa_packed_route_bail("kv_buffers_none")
            elif not packed_kv_valid:
                _count_gqa_packed_route_bail("kv_layout_mismatch")
            elif not packed_bounds_valid:
                _count_gqa_packed_route_bail("offset_out_of_bounds")
            elif packed_capacity < gqa_packed_threshold:
                _count_gqa_packed_route_bail("capacity_below_threshold")
            elif price_declined:
                _count_gqa_packed_route_bail("portable_shape_below_winning_capacity")
                if getattr(self, "_mtplx_count_verify_attention", False):
                    from .kernels import launch_cuts
                    launch_cuts.declined("packed_verify_attention", "width or capacity not admitted by its race")
            elif not can_slice_mask:
                _count_gqa_packed_route_bail("mask_type_unsupported")
            elif (
                isinstance(mask, mx.array)
                and mask.ndim >= 2
                and mask.dtype == mx.bool_
                and int(mask.shape[-2]) == q_len
                and int(mask.shape[-1]) == packed_capacity
            ):
                _count_gqa_packed_route_bail("mask_unproven_semantics")
            else:
                _count_gqa_packed_route_bail("mask_shape_mismatch")
        should_use_vllm_metal_paged = (
            vllm_metal_paged_enabled
            and cache is not None
            and hasattr(cache, "paged_attention")
            and can_slice_mask
        )
        if _env_enabled("MTPLX_ROUTE_DEBUG"):
            # One line per layer for the first 2 decode-shaped calls: which
            # branch the ladder takes and why — the 147.4k lane went dark
            # because every fast branch declined SILENTLY (2026-08-26).
            dbg_count = int(getattr(self, "_mtplx_route_debug_calls", 0))
            if dbg_count < 8 and q_len <= 16:
                self._mtplx_route_debug_calls = dbg_count + 1
                import sys as _sys

                print(
                    "mtplx_route_debug "
                    f"layer={getattr(self, '_mtplx_full_attention_index', -1)} "
                    f"q_len={q_len} "
                    f"cache={type(cache).__name__} "
                    f"blockwise={blockwise_enabled} "
                    f"vllm_flag={bool(getattr(self, '_mtplx_vllm_metal_paged_enabled', False))} "
                    f"vllm_enabled={vllm_metal_paged_enabled} "
                    f"vllm_should={should_use_vllm_metal_paged} "
                    f"packed_enabled={gqa_packed_enabled} "
                    f"packed_should={should_use_gqa_packed} "
                    f"packed_threshold={gqa_packed_threshold} "
                    f"has_uwf={hasattr(cache, 'update_without_fetch')} "
                    f"has_pa={hasattr(cache, 'paged_attention')} "
                    f"keys_none={packed_keys is None} "
                    f"cap={packed_capacity} "
                    f"mask={type(mask).__name__} "
                    f"can_slice={can_slice_mask} "
                    f"twopass={should_use_2pass}",
                    file=_sys.stderr,
                    flush=True,
                )
        should_split = (
            cache is not None
            and getattr(self, "_mtplx_split_full_attention_explicit_enabled", False)
            and cached_prefix_len is not None
            and cached_prefix_len >= threshold
            and int(queries.shape[2]) > max(1, chunk_size)
            and can_slice_mask
        )
        route = "sdpa"
        fallback = ""
        if should_use_vllm_metal_paged:
            impl_override = (
                "fast_sdpa_gather"
                if getattr(self, "_mtplx_vllm_metal_exact_gather_layer", False)
                else None
            )
            output = cache.paged_attention(
                queries,
                scale=self.scale,
                mask=mask,
                impl_override=impl_override,
            )
            route = _paged_route_label(cache)
            if output is None:
                route = "dense_state_sdpa"
                fallback = _paged_decline_label(cache, mask)
                if hasattr(cache, "record_dense_fallback"):
                    cache.record_dense_fallback()
                elif hasattr(cache, "dense_fallback_calls"):
                    cache.dense_fallback_calls += 1
                if (
                    hasattr(cache, "long_context_dense_fallback_forbidden")
                    and cache.long_context_dense_fallback_forbidden()
                ):
                    raise RuntimeError(
                        "Sustained long-context paged attention attempted dense "
                        "cache.state fallback after the partition threshold"
                    )
                keys, values = cache.state
                output = scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    cache=cache,
                    scale=self.scale,
                    mask=mask,
                )
        elif should_use_gqa_packed:
            from .kernels.sdpa_gqa_packed import (
                sdpa_gqa_packed_portable,
                sdpa_gqa_packed_tail,
                sdpa_gqa_packed_tail_grouped,
            )

            output = None
            # MTPLX_NAX_FLASH_ROUTE (2026-09-01 hyper K2): TensorOps
            # flash-decoding kernel (in-threadgroup key split, no V staging)
            # for every packed-eligible window. Walk bench 72.7k QL4:
            # 1.08 ms/layer vs packed 1.42 (-24%) at half the power. Bails
            # fall through to the scalar routes unchanged.
            if nax_flash and int(queries.shape[2]) >= 2:
                from .kernels.sdpa_nax_flash import sdpa_nax_flash
                from .kernels.sdpa_nax_flash_dsplit import (
                    sdpa_nax_flash_dsplit,
                    sdpa_nax_flash_dsplit_wide,
                )

                # Variant B (head-dim split, 64 accumulators/thread, no spills) owns the
                # M<=32 windows (QL<=5 at GQA 6): 0.917 vs 1.015 ms/layer at 72.7k, 0.257 vs
                # 0.306 at 16k. Variant A covers the wider windows (QL 6-10). Both bail to
                # the scalar routes on any contract miss.
                if not lane_disabled("nax_flash_dsplit_sdpa"):
                    output = sdpa_nax_flash_dsplit(
                        queries=queries,
                        keys=packed_keys,
                        values=packed_values,
                        offset=cache.offset,
                        scale=self.scale,
                    )
                # MTPLX_NAX_FLASH_WIDE: q_len 9..32 (54..192 rows per KV head) in one
                # KV pass, the query rows tiled in groups inside the dsplit kernel.
                # q_len 6..8 stay on variant A, which is as fast there.
                if (
                    output is None
                    and nax_flash_wide
                    and int(queries.shape[2]) >= 9
                    and not lane_disabled("nax_flash_dsplit_wide_sdpa")
                ):
                    output = sdpa_nax_flash_dsplit_wide(
                        queries=queries,
                        keys=cache.keys,
                        values=cache.values,
                        offset=cache.offset,
                        scale=self.scale,
                    )
                if output is None and not lane_disabled("nax_flash_sdpa"):
                    output = sdpa_nax_flash(
                        queries=queries,
                        keys=packed_keys,
                        values=packed_values,
                        offset=cache.offset,
                        scale=self.scale,
                    )
                if output is not None:
                    route = "nax_flash"
                    self._mtplx_nax_flash_calls = (
                        int(getattr(self, "_mtplx_nax_flash_calls", 0)) + 1
                    )
                    if _env_enabled("MTPLX_GQA_PACKED_SDPA_TRACE") and (
                        self._mtplx_nax_flash_calls <= 2
                    ):
                        import sys as _sys

                        print(
                            "mtplx_nax_flash_route engaged "
                            f"layer={getattr(self, '_mtplx_full_attention_index', -1)} "
                            f"q_len={q_len} "
                            f"capacity={packed_capacity}",
                            file=_sys.stderr,
                            flush=True,
                        )
            if output is not None:
                pass
            # MTPLX_NAX_TILE_ROUTE (2026-08-26 hyper): TensorOps wide-M tile
            # kernel for q_len >= 6 — the M-curve regime where the scalar
            # kernels pay (Battery A + spot receipts: QL9 +34%/+45% at
            # 71k/128k). Bails fall through to the scalar routes unchanged.
            elif (
                _env_enabled("MTPLX_NAX_TILE_ROUTE")
                and q_len >= 6
                and not lane_disabled("nax_tile_sdpa")
            ):
                from .kernels.sdpa_nax_tile import sdpa_nax_tile

                output = sdpa_nax_tile(
                    queries=queries,
                    keys=packed_keys,
                    values=packed_values,
                    offset=cache.offset,
                    scale=self.scale,
                )
                if output is not None:
                    route = "nax_tile"
                    self._mtplx_nax_tile_calls = (
                        int(getattr(self, "_mtplx_nax_tile_calls", 0)) + 1
                    )
            if output is not None:
                pass
            elif checked is not None and int(queries.shape[2]) <= 8:
                route = "gqa_packed_portable"
                output = sdpa_gqa_packed_portable(
                    queries=queries, keys=cache.keys, values=cache.values, offset=cache.offset,
                    scale=self.scale, mask=mask if isinstance(mask, mx.array) else None,
                )
            # Grouped wins past the second-bank register cliff: 2026-08-25
            # three-way sweep at 71k — bank2 ahead at QL5-6; grouped ahead
            # from QL7 (QL8 68.6 vs stock 83.7; QL9 with the mixed 4+5 v3
            # tail 61.1 vs stock 83.6, -27%).
            elif gqa_packed_wide and q_len >= 7:
                route = "gqa_packed_grouped"
                output = sdpa_gqa_packed_tail_grouped(
                    queries=queries,
                    keys=packed_keys,
                    values=packed_values,
                    offset=cache.offset,
                    scale=self.scale,
                )
            else:
                route = "gqa_packed"
                output = sdpa_gqa_packed_tail(
                    queries=queries,
                    keys=packed_keys,
                    values=packed_values,
                    offset=cache.offset,
                    scale=self.scale,
                )
            if output is not None:
                if getattr(self, "_mtplx_count_verify_attention", False):
                    from .kernels import launch_cuts
                    launch_cuts.engaged("packed_verify_attention")
                self._mtplx_gqa_packed_sdpa_calls = (
                    int(getattr(self, "_mtplx_gqa_packed_sdpa_calls", 0)) + 1
                )
                _count_gqa_packed_route_engaged(q_len, packed_capacity)
                if _env_enabled("MTPLX_GQA_PACKED_SDPA_TRACE") and (
                    self._mtplx_gqa_packed_sdpa_calls <= 2
                ):
                    import sys as _sys

                    print(
                        "mtplx_gqa_packed_route engaged "
                        f"layer={getattr(self, '_mtplx_full_attention_index', -1)} "
                        f"q_len={q_len} "
                        f"capacity={packed_capacity}",
                        file=_sys.stderr,
                        flush=True,
                    )
            else:
                if _env_enabled("MTPLX_GQA_PACKED_SDPA_TRACE"):
                    import sys as _sys

                    print(
                        "mtplx_gqa_packed_route bailed_to_fused "
                        f"layer={getattr(self, '_mtplx_full_attention_index', -1)} "
                        f"q_len={int(queries.shape[2])}",
                        file=_sys.stderr,
                        flush=True,
                    )
                route = "sdpa"
                fallback = "gqa_packed_declined"
                output = scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    cache=cache,
                    scale=self.scale,
                    mask=mask,
                )
        elif should_use_2pass:
            from .kernels.sdpa_2pass import sdpa_2pass_tail

            output = sdpa_2pass_tail(
                queries=queries,
                keys=keys,
                values=values,
                scale=self.scale,
                mask=mask if isinstance(mask, mx.array) else None,
                max_q_len=sdpa_2pass_max_q,
            )
            route = "sdpa_2pass"
            if output is None:
                route = "sdpa"
                fallback = "sdpa_2pass_declined"
                output = scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    cache=cache,
                    scale=self.scale,
                    mask=mask,
                )
        elif blockwise_enabled and can_slice_mask:
            from .block_attention import blockwise_attention

            route = "blockwise"
            output = blockwise_attention(
                queries=queries,
                cache=cache,
                scale=self.scale,
                cached_prefix_len=cached_prefix_len,
            )
        elif should_split:
            self._mtplx_split_full_attention_calls = int(
                getattr(self, "_mtplx_split_full_attention_calls", 0)
            ) + 1
            route = "split_sdpa"
            output = split_sdpa_output(
                queries=queries,
                keys=keys,
                values=values,
                scale=self.scale,
                mask=mask,
                cache=cache,
                chunk_size=chunk_size,
                cached_prefix_len=cached_prefix_len,
            )
        else:
            from .kernels import wide_attention

            output = wide_attention.output(self, queries, keys, values, mask)
            if output is not None:
                route = "verify_wide_attention"
            if (
                isinstance(mask, str)
                and mask == "causal"
                and int(queries.shape[2]) >= _PREFILL_ATTENTION_NAX_MIN_ROWS
                and current_attention_phase() == "prefill"
                and not in_compiled_step_body()
            ):
                from .kernels import prefill_attention_nax

                if prefill_attention_nax.route_enabled():
                    output = prefill_attention_nax.prefill_attention(
                        queries, keys, values, scale=self.scale
                    )
                    if output is not None:
                        route = "prefill_attention_nax"
            if output is None and in_compiled_step_body() and getattr(cache, "attention_rows", 0):
                from .kernels import dense_causal_attention

                output = dense_causal_attention.read(queries, cache.keys, cache.values, self.scale, mask)
                if output is not None:
                    route = dense_causal_attention.CUT
            if output is None:
                watchdog_budget = (
                    _prefill_watchdog_work_budget()
                    if (
                        current_attention_phase() == "prefill"
                        and not in_compiled_step_body()
                        and can_slice_mask
                    )
                    else 0
                )
                kv_total = _kv_seq_len(keys) if watchdog_budget > 0 else 0
                q_rows = int(queries.shape[2])
                if (
                    watchdog_budget > 0
                    and q_rows > 1
                    and kv_total >= q_rows
                    and q_rows * kv_total > watchdog_budget
                ):
                    watchdog_chunk = max(1, watchdog_budget // kv_total)
                    if watchdog_chunk < q_rows:
                        route = "watchdog_split_sdpa"
                        output = split_sdpa_output(
                            queries=queries,
                            keys=keys,
                            values=values,
                            scale=self.scale,
                            mask=mask,
                            cache=cache,
                            chunk_size=watchdog_chunk,
                            cached_prefix_len=kv_total - q_rows,
                            sync_eval_chunks=True,
                        )
            if output is None:
                output = scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    cache=cache,
                    scale=self.scale,
                    mask=mask,
                )
        _note_kv_attention(self, cache, queries, output, mask, route, fallback)
        # The gate multiplies the output in its 4-D layout. Both operands are
        # strided views (the split's half, the transposed output): reshaped to
        # 3-D first, each was a copy launch of its own in every attention
        # layer of a verify forward. The gate reads them where they are and
        # writes a contiguous product, whose reshape is free. Same bits: an
        # elementwise product does not depend on its operands' layout
        # (tests/test_attention_gate_layout.py, eager and traced).
        gated = attention_gate(output.transpose(0, 2, 1, 3), gate)
        project = self.o_proj if output_projection is None else output_projection
        return project(gated.reshape(B, L, -1))

    cls.__call__ = split_call
    cls._mtplx_attention_with_projections = split_call
    cls._mtplx_split_full_attention_installed = True
    return True


def _takes_shared_kv(attn: Any) -> bool:
    """True for attention that threads KV through ``shared_kv``/``offset``.

    Gemma 4's ``Attention.__call__`` takes those keywords and returns
    ``(out, (keys, values), offset)``; the generic hook's signature and return
    value do not match. The Gemma 4 pair path runs its own attention and never
    installs the hook, so a plain Gemma 4 load must be left alone as well.
    """

    try:
        return "shared_kv" in inspect.signature(type(attn).__call__).parameters
    except (TypeError, ValueError):
        return False


def _full_attention_layers(model: Any):
    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    for layer in getattr(inner, "layers", []):
        if getattr(layer, "is_linear", False):
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        # Modules whose attention semantics are not plain dense SDPA (e.g.
        # the qwen4_exp QSA indexer mask) opt out class-side; hooking them
        # would replace their __call__ with a rewrite that drops those
        # semantics.
        if getattr(attn, "_mtplx_generic_sdpa_rewrites_unsupported", False):
            continue
        if _takes_shared_kv(attn):
            continue
        yield attn


def packed_verify_serves(model: Any, cache: Any, rows: int) -> bool:
    """Whether a check of ``rows`` rows over this bank takes the packed read, by the floors the load set."""
    from .kernel_selfcheck import lane_disabled

    attn = next(iter(_full_attention_layers(model)), None)
    if rows not in range(2, 9) or not getattr(attn, "_mtplx_gqa_packed_sdpa_enabled", False) or lane_disabled("gqa_packed_sdpa"):
        return False
    capacity, floors = int(cache.keys.shape[2]), attn._mtplx_portable_thresholds
    if floors is None:
        return capacity >= attn._mtplx_gqa_packed_sdpa_threshold
    return cache.attention_rows == capacity >= floors.get(rows, float("inf"))  # the library's bits: its own reduction


def configure_split_full_attention(
    model: Any,
    *,
    enabled: bool | None = None,
    chunk_size: int | None = None,
    threshold: int | None = None,
    portable_thresholds: dict[int, int] | None = None,
    count_verify: bool = False,
    packed_verify: bool | None = None,
) -> dict[str, int | bool]:
    """Configure query-chunked SDPA for Qwen3Next full-attention layers."""

    active = _env_enabled("MTPLX_SPLIT_FULL_ATTN", default=False) if enabled is None else bool(enabled)
    blockwise = _env_enabled("MTPLX_BLOCKWISE_ATTN", default=False)
    sdpa_2pass = _env_enabled("MTPLX_SDPA_2PASS", default=False)
    vllm_metal_paged = _env_enabled("MTPLX_VLLM_METAL_PAGED_ATTN", default=False)
    gqa_packed = _env_enabled("MTPLX_GQA_PACKED_SDPA") if packed_verify is None else packed_verify
    default_flash = packed_verify is True and portable_thresholds is None
    blockwise_threshold = int(os.environ.get("MTPLX_BLOCKWISE_ATTN_THRESHOLD", "1024"))
    sdpa_2pass_threshold = int(os.environ.get("MTPLX_SDPA_2PASS_THRESHOLD", "1024"))
    sdpa_2pass_max_q = int(os.environ.get("MTPLX_SDPA_2PASS_MAX_Q", "16"))
    from .kernels.sdpa_gqa_packed import PORTABLE_START, TENSOR_UNIT_FLOOR

    default_gqa_threshold = (
        PORTABLE_START
        if portable_thresholds is not None
        else (
            TENSOR_UNIT_FLOOR
            if packed_verify is True
            else _default_gqa_packed_threshold(enabled=gqa_packed)
        )
    )
    gqa_packed_threshold, gqa_packed_threshold_explicit = _parse_gqa_packed_threshold(
        os.environ.get("MTPLX_GQA_PACKED_SDPA_THRESHOLD"),
        default=default_gqa_threshold,
        auto_default=default_gqa_threshold,
    )
    exact_gather_last_n = int(
        os.environ.get("MTPLX_VLLM_METAL_PAGED_ATTN_EXACT_GATHER_LAST_N", "0")
        or "0"
    )
    exact_gather_indices = _env_index_set(
        "MTPLX_VLLM_METAL_PAGED_ATTN_EXACT_GATHER_INDICES"
    )
    chunk_was_explicit = chunk_size is not None or "MTPLX_SPLIT_FULL_ATTN_CHUNK_SIZE" in os.environ
    chunk = int(chunk_size if chunk_size is not None else os.environ.get("MTPLX_SPLIT_FULL_ATTN_CHUNK_SIZE", "1"))
    chunk_defaulted = False
    if active and chunk <= 1:
        chunk = 2048
        chunk_defaulted = True
    min_prefix = int(threshold if threshold is not None else os.environ.get("MTPLX_SPLIT_FULL_ATTN_THRESHOLD", "1024"))
    stats = {
        "enabled": bool(active or sdpa_2pass or vllm_metal_paged or gqa_packed),
        "split_full_attn_enabled": bool(active),
        "split_full_attn_chunk_size": int(chunk),
        "split_full_attn_chunk_size_was_explicit": bool(chunk_was_explicit),
        "split_full_attn_chunk_size_defaulted": bool(chunk_defaulted),
        "split_full_attn_calls": 0,
        "blockwise_enabled": bool(blockwise),
        "blockwise_threshold": int(blockwise_threshold),
        "sdpa_2pass_enabled": bool(sdpa_2pass),
        "sdpa_2pass_threshold": int(sdpa_2pass_threshold),
        "sdpa_2pass_max_q": int(sdpa_2pass_max_q),
        "gqa_packed_sdpa_enabled": bool(gqa_packed),
        "gqa_packed_sdpa_threshold": int(gqa_packed_threshold),
        "vllm_metal_paged_enabled": bool(vllm_metal_paged),
        "vllm_metal_exact_gather_last_n": int(exact_gather_last_n),
        "vllm_metal_exact_gather_indices": sorted(exact_gather_indices),
        "layers": 0,
        "installed": 0,
        "exact_gather_layers": 0,
        "chunk_size": int(chunk),
        "threshold": int(min_prefix),
    }
    full_layers = list(_full_attention_layers(model))
    full_layer_count = len(full_layers)
    for full_idx, attn in enumerate(full_layers):
        exact_gather_layer = bool(
            vllm_metal_paged
            and (
                full_idx in exact_gather_indices
                or (
                    exact_gather_last_n > 0
                    and full_idx >= max(0, full_layer_count - exact_gather_last_n)
                )
            )
        )
        stats["installed"] += int(_install_split_attention_hook(attn))
        attn._mtplx_split_full_attention_enabled = bool(
            active or sdpa_2pass or vllm_metal_paged or gqa_packed
        )
        attn._mtplx_split_full_attention_explicit_enabled = bool(active)
        attn._mtplx_blockwise_full_attention_enabled = bool(blockwise)
        attn._mtplx_blockwise_full_attention_threshold = int(blockwise_threshold)
        attn._mtplx_sdpa_2pass_enabled = bool(sdpa_2pass)
        attn._mtplx_sdpa_2pass_threshold = int(sdpa_2pass_threshold)
        attn._mtplx_sdpa_2pass_max_q = int(sdpa_2pass_max_q)
        attn._mtplx_portable_thresholds = portable_thresholds
        attn._mtplx_count_verify_attention = count_verify
        attn._mtplx_default_nax_flash = default_flash
        attn._mtplx_gqa_packed_sdpa_enabled = bool(gqa_packed)
        attn._mtplx_gqa_packed_sdpa_threshold = int(gqa_packed_threshold)
        attn._mtplx_gqa_packed_sdpa_threshold_explicit = bool(
            gqa_packed_threshold_explicit
        )
        attn._mtplx_gqa_packed_sdpa_calls = 0
        attn._mtplx_vllm_metal_paged_enabled = bool(vllm_metal_paged)
        attn._mtplx_vllm_metal_exact_gather_layer = exact_gather_layer
        attn._mtplx_full_attention_index = int(full_idx)
        attn._mtplx_full_attention_count = int(full_layer_count)
        attn._mtplx_split_full_attention_chunk_size = int(chunk)
        attn._mtplx_split_full_attention_threshold = int(min_prefix)
        attn._mtplx_split_full_attention_calls = 0
        stats["layers"] += 1
        stats["exact_gather_layers"] += int(exact_gather_layer)
    return stats
