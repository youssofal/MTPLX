"""Construction-bound fixed-M4 capture surface for Qwen4 Flash-Next."""

from __future__ import annotations

from collections import OrderedDict
import dataclasses
import os
from functools import partial
from pathlib import Path
import time
from types import MethodType
from typing import Any
import weakref

import mlx.core as mx
import numpy as np

from .backends import qwen4_defaults as _q4d
from .models.qwen4_exp import (
    _ngram_rows_np,
    compiled_verify_ple_scope,
    verify_capture_scope,
)

_GDN_ROW_NAMES = ("qkv", "q", "k", "v", "a", "b")
_PLE_ROW_NAMES = ("ple_hidden", "ple_ids")


def is_qwen4_fixed_verify_config(config: dict[str, Any]) -> bool:
    """Whether a pack's config is one the fixed verify step serves.

    The step is generic in every size (its kernels prove themselves on the
    loaded weights, the engine checks each program bit for bit on first use),
    so the answer is the lane plan's: a hyper-connection trunk inside the
    step's shape limits (``mtplx.backends.fences.FIXED_VERIFY``), plus
    validated multi-PLE Qwen4 hybrids whose PLE layers sit on linear slots.
    """

    from .backends import fences

    if not isinstance(config, dict):
        return False
    plan = fences.plan(config)
    if plan is None:
        return False
    if plan.serves(fences.FIXED_VERIFY):
        return True
    geom = plan.geometry
    return (
        _q4d.is_qwen4_config(config)
        and bool(geom.recurrent_layers)
        and bool(geom.attention_layers)
        and geom.selected_rows is not None
        and geom.ngram is not None
        and len(geom.ngram.layers) > 1
        and all(idx in geom.recurrent_layers for idx in geom.ngram.layers)
        and geom.ngram.size == 3
        and geom.ngram.dim % (2 * geom.ngram.heads) == 0
    )


def qwen4_fixed_verify_enabled() -> bool:
    raw = os.environ.get("MTPLX_QWEN4_FIXED_M4_VERIFY", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _text_model(runtime: Any):
    return getattr(runtime.model, "language_model", runtime.model)


def _inner(runtime: Any):
    return _text_model(runtime).model


def _no_ngram_aux(self: Any, input_ids, cache) -> mx.array:
    """The step's auxiliary input for a model without n-gram rows.

    The step is called as ``(ids, auxiliary, ...state)`` whatever the model:
    with no n-gram layer nothing reads the auxiliary, and one evaluated
    scalar keeps the call's shape without a second form of the step.
    """

    del input_ids, cache
    aux = getattr(self, "_mtplx_no_ngram_aux", None)
    if aux is None:
        aux = mx.zeros((1,), dtype=mx.int32)
        mx.eval(aux)
        self._mtplx_no_ngram_aux = aux
    return aux


class _CompiledVerifyPLEHook:
    """Per-layer traced-embedding provider for multi-layer SSD PLE inside ``mx.compile``."""

    __slots__ = ("embedding", "context_len", "eos_id")

    def __init__(self, embedding: mx.array, *, context_len: int, eos_id: int) -> None:
        self.embedding = embedding
        self.context_len = int(context_len)
        self.eos_id = int(eos_id)

    def forward_cache(
        self, input_ids: mx.array, cache: Any, state_idx: int
    ) -> mx.array:
        ids = input_ids.astype(mx.int64)
        bsz = int(ids.shape[0])
        if cache is not None and cache[state_idx] is not None:
            prev = cache[state_idx]
        else:
            prev = mx.full((bsz, self.context_len), self.eos_id, dtype=mx.int64)
        if cache is not None:
            cache[state_idx] = mx.concatenate([prev, ids], axis=1)[
                :, -self.context_len :
            ]
        return self.embedding


def _hashable_revision_key(rev: Any) -> Any:
    if rev is None:
        return None
    if hasattr(rev, "header_digest"):
        return (
            str(getattr(rev, "path", "")),
            int(getattr(rev, "size_bytes", 0)),
            int(getattr(rev, "mtime_ns", 0)),
            int(getattr(rev, "inode", 0)),
            str(getattr(rev, "header_digest", "")),
            str(getattr(rev, "format_kind", "")),
        )
    try:
        hash(rev)
        return rev
    except TypeError:
        return repr(rev)


def _ple_sidecar_identity(sidecar: Any) -> tuple[Any, ...]:
    """Stable identity key for an SSD PLE sidecar (deduplicates independent attachments)."""
    bits = int(getattr(sidecar, "bits", 0) or 0)
    group_size = int(getattr(sidecar, "group_size", 0) or 0)
    seg_table = getattr(sidecar, "_segmented_table", None)
    if seg_table is not None:
        segs_by_map = getattr(seg_table, "segments_by_map", None)
        if isinstance(segs_by_map, dict) and segs_by_map:
            seg_sig = tuple(
                (
                    str(name),
                    tuple(
                        (
                            str(Path(seg.path).resolve()),
                            _hashable_revision_key(getattr(seg, "revision", None)),
                            int(getattr(seg, "row_start", 0)),
                            int(getattr(seg, "row_end", 0)),
                            int(getattr(seg, "byte_offset", 0)),
                            int(getattr(seg, "byte_length", 0)),
                            str(getattr(seg, "dtype_tag", "")),
                        )
                        for seg in segs
                    ),
                )
                for name, segs in sorted(segs_by_map.items())
            )
            return ("segmented", bits, group_size, seg_sig)
        revs = getattr(seg_table, "revisions", None)
        if isinstance(revs, dict) and revs:
            rev_sig = tuple(
                sorted(
                    (str(Path(k).resolve()), _hashable_revision_key(v))
                    for k, v in revs.items()
                )
            )
            return ("revisions", bits, group_size, rev_sig)

    maps = getattr(sidecar, "_maps", None)
    if isinstance(maps, dict) and maps:
        map_sig: list[tuple[Any, ...]] = []
        for name, entry in sorted(maps.items()):
            arr = entry[0] if isinstance(entry, tuple) and len(entry) >= 1 else entry
            dtype_tag = entry[1] if isinstance(entry, tuple) and len(entry) >= 2 else ""
            fname = getattr(arr, "filename", None)
            if not fname:
                map_sig = []
                break
            try:
                canon = str(Path(fname).resolve())
            except OSError:
                canon = str(fname)
            map_sig.append(
                (
                    str(name),
                    canon,
                    int(getattr(arr, "offset", 0) or 0),
                    tuple(int(d) for d in getattr(arr, "shape", ())),
                    str(dtype_tag),
                )
            )
        if map_sig:
            row_meta = tuple(
                (int(off), int(rb))
                for off, rb in (getattr(sidecar, "_row_meta", None) or ())
            )
            return ("memmap", bits, group_size, tuple(map_sig), row_meta)

    for attr in ("path", "_path", "revision"):
        val = getattr(sidecar, attr, None)
        if val is not None:
            if attr in ("path", "_path"):
                try:
                    val = str(Path(val).resolve())
                except Exception:
                    val = str(val)
            else:
                val = _hashable_revision_key(val)
            rev = _hashable_revision_key(getattr(sidecar, "revision", None))
            return ("attr", bits, group_size, attr, val, rev)

    return ("id", id(sidecar))


def _non_gpu_ple_layer_indices(inner: Any) -> tuple[int, ...]:
    """Return PLE layer indices that are not served by a GPU-resident table."""
    layers = getattr(inner, "layers", None) or ()
    stage_idxs = getattr(inner, "_ple_stage_idxs", None)
    if stage_idxs is not None:
        raw_idxs = tuple(
            int(i)
            for i in stage_idxs
            if 0 <= int(i) < len(layers) and getattr(layers[int(i)], "ple", None) is not None
        )
    else:
        stage_idx = getattr(inner, "_ple_stage_idx", None)
        if stage_idx is not None and 0 <= int(stage_idx) < len(layers):
            raw_idxs = (
                (int(stage_idx),)
                if getattr(layers[int(stage_idx)], "ple", None) is not None
                else ()
            )
        else:
            raw_idxs = tuple(
                i for i, layer in enumerate(layers) if getattr(layer, "ple", None) is not None
            )
    out: list[int] = []
    for idx in raw_idxs:
        ple = getattr(layers[idx], "ple", None)
        ple_emb = getattr(ple, "ple_embedding", None) if ple is not None else None
        if ple_emb is None:
            continue
        gpu_tbl = getattr(ple_emb, "_gpu_ple_table", None)
        if gpu_tbl is not None and not isinstance(gpu_tbl, _CompiledVerifyPLEHook):
            continue
        out.append(idx)
    return tuple(out)


def _fixed_verify_ple_layer_signature(inner: Any, layer_index: int) -> tuple[Any, ...]:
    ple = inner.layers[int(layer_index)].ple
    ple_emb = ple.ple_embedding
    ngram_emb = ple_emb.ngram_embedding
    sidecar = getattr(ngram_emb, "_sidecar", None)
    mult, sizes, offs = ple_emb._np_consts()
    table_key = (
        ("sidecar", _ple_sidecar_identity(sidecar))
        if sidecar is not None
        else ("in_memory", id(ngram_emb))
    )
    return (
        table_key,
        int(ple_emb.eos_id),
        int(ple_emb.ngram_size),
        int(ple_emb.heads_per_ngram),
        tuple(np.asarray(mult, dtype=np.int64).reshape(-1).tolist()),
        tuple(np.asarray(sizes, dtype=np.int64).reshape(-1).tolist()),
        tuple(np.asarray(offs, dtype=np.int64).reshape(-1).tolist()),
    )


def _fixed_verify_ple_layer_groups(inner: Any) -> tuple[tuple[int, ...], ...]:
    """Group non-GPU PLE layers sharing identical backing table + hash parameters."""
    idxs = _non_gpu_ple_layer_indices(inner)
    if not idxs:
        return ()
    if len(idxs) == 1:
        return ((idxs[0],),)
    grouped: OrderedDict[tuple[Any, ...], list[int]] = OrderedDict()
    for idx in idxs:
        sig = _fixed_verify_ple_layer_signature(inner, idx)
        grouped.setdefault(sig, []).append(idx)
    return tuple(tuple(members) for members in grouped.values())


def _prepare_compiled_verify_aux(self: Any, input_ids, cache) -> mx.array | None:
    """Materialize host-backed PLE embedding(s) before graph dispatch (if present)."""

    inner = _inner(self)
    groups = _fixed_verify_ple_layer_groups(inner)
    if not groups:
        return None
    if len(groups) == 1:
        layer_index = groups[0][0]
        ple = inner.layers[layer_index].ple
        entry = cache[layer_index]
        previous = entry[ple.NGRAM_IDX]
        embedding = ple.ple_embedding._graph_path(
            input_ids,
            None,
            ple.NGRAM_IDX,
            prev=previous,
        )
        # The SSD sidecar returns a lazy dequantization graph whose inputs are
        # host-acquired row payloads.  It must cross the materialization boundary
        # before becoming an explicit input to mx.compile; otherwise MLX sees the
        # row graph's cache leaves as uncaptured inputs to the verifier graph.
        mx.eval(embedding)
        return embedding

    group_embeddings: list[mx.array] = []
    for group in groups:
        layer_index = group[0]
        ple = inner.layers[layer_index].ple
        entry = cache[layer_index]
        previous = entry[ple.NGRAM_IDX]
        group_embeddings.append(
            ple.ple_embedding._graph_path(
                input_ids,
                None,
                ple.NGRAM_IDX,
                prev=previous,
            )
        )
    stacked = mx.stack(group_embeddings, axis=0)
    mx.eval(stacked)
    return stacked


_FIXED_M4_NATIVE_KEYS = (
    "coalesced_pread_calls",
    "weight_pread_calls",
    "meta_pread_calls",
    "cold_pread_rows",
    "meta_cold_pread_rows",
    "warm_mmap_rows",
    "hot_cache_hits",
    "hot_cache_misses",
    "total_gather_us",
)

_GLOBAL_FIXED_M4_REPLAY = {
    "replay_calls": 0,
    "prefetch_calls": 0,
    "prefetch_rows": 0,
    "replay_rows": 0,
    "total_wait_ns": 0,
    "gather_wait_ns": 0,
}
_LAST_FIXED_M4_TELEMETRY: "FixedM4PleTelemetry | None" = None


def _safe_weakref(obj: Any):
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda _o=obj: _o


def _read_sidecar_ssd_snapshot(
    sidecar: Any,
) -> tuple[dict[str, Any] | None, str, bool | None, int]:
    layout = str(getattr(sidecar, "row_layout", "unknown") or "unknown")
    native_ssd = getattr(sidecar, "_native_ssd", None)
    if native_ssd is not None and not getattr(native_ssd, "closed", False):
        stats_fn = getattr(native_ssd, "stats", None)
        if callable(stats_fn):
            try:
                st = stats_fn()
            except Exception:
                st = None
            if isinstance(st, dict):
                pin = st.get("pin_metadata")
                if pin is None and hasattr(native_ssd, "pin_metadata"):
                    pin = bool(getattr(native_ssd, "pin_metadata"))
                pinned_b = int(
                    st.get("pinned_meta_bytes", getattr(native_ssd, "pinned_meta_bytes", 0)) or 0
                )
                return st, layout, (None if pin is None else bool(pin)), pinned_b
    pin_fallback = None
    if native_ssd is not None and hasattr(native_ssd, "pin_metadata"):
        pin_fallback = bool(getattr(native_ssd, "pin_metadata"))
    pinned_fallback = (
        int(getattr(native_ssd, "pinned_meta_bytes", 0) or 0)
        if native_ssd is not None
        else 0
    )
    return None, layout, pin_fallback, pinned_fallback


class FixedM4PleTelemetry:
    """Zero-overhead PLE replay telemetry bound to a fixed-M4 sidecar auxiliary."""

    __slots__ = (
        "replay_calls",
        "prefetch_calls",
        "prefetch_rows",
        "replay_rows",
        "total_wait_ns",
        "gather_wait_ns",
        "fast_decode_path",
        "layout",
        "pin_metadata",
        "pinned_meta_bytes",
        "_sidecar_ref",
        "_native_baseline",
        "_py_baseline",
    )

    now_ns = staticmethod(time.perf_counter_ns)

    def __init__(self, sidecar: Any, *, fast_decode_path: bool = False) -> None:
        self.replay_calls = 0
        self.prefetch_calls = 0
        self.prefetch_rows = 0
        self.replay_rows = 0
        self.total_wait_ns = 0
        self.gather_wait_ns = 0
        self.fast_decode_path = bool(fast_decode_path)
        self._sidecar_ref = _safe_weakref(sidecar)
        st, layout, pin, pinned_b = _read_sidecar_ssd_snapshot(sidecar)
        self.layout = layout
        self.pin_metadata = pin
        self.pinned_meta_bytes = pinned_b
        self._native_baseline: dict[str, float | int] = (
            {k: st.get(k, 0) for k in _FIXED_M4_NATIVE_KEYS} if st is not None else {}
        )
        self._py_baseline: dict[str, int] = {
            "pread_gathers": int(getattr(sidecar, "pread_gathers", 0) or 0),
            "hot_hits": int(getattr(sidecar, "hot_hits", 0) or 0),
            "hot_misses": int(getattr(sidecar, "hot_misses", 0) or 0),
        }

    def record_prefetch(self, n_rows: int) -> None:
        n = max(0, int(n_rows))
        self.prefetch_calls += 1
        self.prefetch_rows += n
        _GLOBAL_FIXED_M4_REPLAY["prefetch_calls"] += 1
        _GLOBAL_FIXED_M4_REPLAY["prefetch_rows"] += n

    def record_replay(self, n_rows: int, total_ns: int, gather_ns: int) -> None:
        n = max(0, int(n_rows))
        tot = max(0, int(total_ns))
        gat = max(0, int(gather_ns))
        self.replay_calls += 1
        self.replay_rows += n
        self.total_wait_ns += tot
        self.gather_wait_ns += gat
        _GLOBAL_FIXED_M4_REPLAY["replay_calls"] += 1
        _GLOBAL_FIXED_M4_REPLAY["replay_rows"] += n
        _GLOBAL_FIXED_M4_REPLAY["total_wait_ns"] += tot
        _GLOBAL_FIXED_M4_REPLAY["gather_wait_ns"] += gat

    def reset(self) -> None:
        self.replay_calls = 0
        self.prefetch_calls = 0
        self.prefetch_rows = 0
        self.replay_rows = 0
        self.total_wait_ns = 0
        self.gather_wait_ns = 0
        sidecar = self._sidecar_ref() if self._sidecar_ref is not None else None
        if sidecar is None:
            self._native_baseline = {}
            self._py_baseline = {}
            return
        st, layout, pin, pinned_b = _read_sidecar_ssd_snapshot(sidecar)
        self.layout = layout
        self.pin_metadata = pin
        self.pinned_meta_bytes = pinned_b
        self._native_baseline = (
            {k: st.get(k, 0) for k in _FIXED_M4_NATIVE_KEYS} if st is not None else {}
        )
        self._py_baseline = {
            "pread_gathers": int(getattr(sidecar, "pread_gathers", 0) or 0),
            "hot_hits": int(getattr(sidecar, "hot_hits", 0) or 0),
            "hot_misses": int(getattr(sidecar, "hot_misses", 0) or 0),
        }

    def snapshot(self) -> dict[str, Any]:
        sidecar = self._sidecar_ref() if self._sidecar_ref is not None else None
        layout = self.layout
        pin_meta = self.pin_metadata
        pinned_b = self.pinned_meta_bytes
        ssd_reads = 0
        weight_preads = 0
        meta_preads = 0
        cold_misses = 0
        meta_cold_misses = 0
        warm_mmap_rows = 0
        hot_hits = 0
        hot_misses = 0
        native_gather_us = 0.0
        native_active = False

        if sidecar is not None:
            st, live_layout, live_pin, live_pinned = _read_sidecar_ssd_snapshot(sidecar)
            layout = live_layout
            if live_pin is not None:
                pin_meta = live_pin
            pinned_b = live_pinned
            if st is not None:
                native_active = True
                base = self._native_baseline

                def _di(k: str) -> int:
                    cur = int(st.get(k, 0) or 0)
                    b = int(base.get(k, 0) or 0)
                    return max(0, cur - b) if cur >= b else cur

                def _df(k: str) -> float:
                    cur = float(st.get(k, 0.0) or 0.0)
                    b = float(base.get(k, 0.0) or 0.0)
                    return max(0.0, cur - b) if cur >= b else cur

                ssd_reads = _di("coalesced_pread_calls")
                weight_preads = _di("weight_pread_calls")
                meta_preads = _di("meta_pread_calls")
                cold_misses = _di("cold_pread_rows")
                meta_cold_misses = _di("meta_cold_pread_rows")
                warm_mmap_rows = _di("warm_mmap_rows")
                hot_hits = _di("hot_cache_hits")
                hot_misses = _di("hot_cache_misses")
                native_gather_us = _df("total_gather_us")
            else:
                pbase = self._py_baseline
                ssd_reads = max(
                    0,
                    int(getattr(sidecar, "pread_gathers", 0) or 0)
                    - int(pbase.get("pread_gathers", 0)),
                )
                hot_hits = max(
                    0,
                    int(getattr(sidecar, "hot_hits", 0) or 0)
                    - int(pbase.get("hot_hits", 0)),
                )
                hot_misses = max(
                    0,
                    int(getattr(sidecar, "hot_misses", 0) or 0)
                    - int(pbase.get("hot_misses", 0)),
                )

        total_wait_us = self.total_wait_ns * 1e-3
        gather_wait_us = self.gather_wait_ns * 1e-3
        avg_wait_us = (total_wait_us / self.replay_calls) if self.replay_calls > 0 else 0.0
        return {
            "replay_calls": int(self.replay_calls),
            "prefetch_calls": int(self.prefetch_calls),
            "prefetch_rows": int(self.prefetch_rows),
            "replay_rows": int(self.replay_rows),
            "fast_decode_path": bool(self.fast_decode_path),
            "layout": layout,
            "pin_metadata": pin_meta,
            "pinned_meta_bytes": int(pinned_b),
            "native_ssd_active": native_active,
            "ssd_reads": int(ssd_reads),
            "weight_pread_calls": int(weight_preads),
            "meta_pread_calls": int(meta_preads),
            "cold_misses": int(cold_misses),
            "meta_cold_misses": int(meta_cold_misses),
            "warm_mmap_rows": int(warm_mmap_rows),
            "hot_cache_hits": int(hot_hits),
            "hot_cache_misses": int(hot_misses),
            "native_gather_us": float(native_gather_us),
            "total_wait_us": float(total_wait_us),
            "gather_wait_us": float(gather_wait_us),
            "avg_wait_us": float(avg_wait_us),
        }


def fixed_m4_ple_replay_telemetry() -> dict[str, Any]:
    """Return process-wide fixed-M4 PLE replay telemetry for Stage G3 reporting."""
    last = _LAST_FIXED_M4_TELEMETRY
    if last is not None:
        snap = last.snapshot()
        snap["global_replay_calls"] = int(_GLOBAL_FIXED_M4_REPLAY["replay_calls"])
        snap["global_prefetch_calls"] = int(_GLOBAL_FIXED_M4_REPLAY["prefetch_calls"])
        snap["global_prefetch_rows"] = int(_GLOBAL_FIXED_M4_REPLAY["prefetch_rows"])
        snap["global_replay_rows"] = int(_GLOBAL_FIXED_M4_REPLAY["replay_rows"])
        snap["global_total_wait_us"] = _GLOBAL_FIXED_M4_REPLAY["total_wait_ns"] * 1e-3
        snap["global_gather_wait_us"] = _GLOBAL_FIXED_M4_REPLAY["gather_wait_ns"] * 1e-3
        return snap
    total_wait_us = _GLOBAL_FIXED_M4_REPLAY["total_wait_ns"] * 1e-3
    calls = int(_GLOBAL_FIXED_M4_REPLAY["replay_calls"])
    return {
        "replay_calls": calls,
        "prefetch_calls": int(_GLOBAL_FIXED_M4_REPLAY["prefetch_calls"]),
        "prefetch_rows": int(_GLOBAL_FIXED_M4_REPLAY["prefetch_rows"]),
        "replay_rows": int(_GLOBAL_FIXED_M4_REPLAY["replay_rows"]),
        "fast_decode_path": False,
        "layout": "unknown",
        "pin_metadata": None,
        "pinned_meta_bytes": 0,
        "native_ssd_active": False,
        "ssd_reads": 0,
        "weight_pread_calls": 0,
        "meta_pread_calls": 0,
        "cold_misses": 0,
        "meta_cold_misses": 0,
        "warm_mmap_rows": 0,
        "hot_cache_hits": 0,
        "hot_cache_misses": 0,
        "native_gather_us": 0.0,
        "total_wait_us": float(total_wait_us),
        "gather_wait_us": float(_GLOBAL_FIXED_M4_REPLAY["gather_wait_ns"] * 1e-3),
        "avg_wait_us": (total_wait_us / calls) if calls > 0 else 0.0,
        "global_replay_calls": calls,
        "global_prefetch_calls": int(_GLOBAL_FIXED_M4_REPLAY["prefetch_calls"]),
        "global_prefetch_rows": int(_GLOBAL_FIXED_M4_REPLAY["prefetch_rows"]),
        "global_replay_rows": int(_GLOBAL_FIXED_M4_REPLAY["replay_rows"]),
        "global_total_wait_us": float(total_wait_us),
        "global_gather_wait_us": float(_GLOBAL_FIXED_M4_REPLAY["gather_wait_ns"] * 1e-3),
    }


def reset_fixed_m4_ple_replay_telemetry() -> None:
    """Reset process-wide fixed-M4 PLE replay counters and active baseline."""
    global _LAST_FIXED_M4_TELEMETRY
    for k in _GLOBAL_FIXED_M4_REPLAY:
        _GLOBAL_FIXED_M4_REPLAY[k] = 0
    if _LAST_FIXED_M4_TELEMETRY is not None:
        _LAST_FIXED_M4_TELEMETRY.reset()


class _FixedM4SidecarAux:
    """Construction-bound host row gather for the physical-M4 verifier."""

    __slots__ = (
        "_count_cache",
        "_gather",
        "_output_dim",
        "_prefetch",
        "_prompt_tail",
        "_rows",
        "_telemetry",
    )

    def __init__(
        self,
        *,
        prompt_tail,
        rows,
        gather,
        output_dim,
        prefetch=None,
        count_cache=None,
        telemetry=None,
    ):
        self._prompt_tail = prompt_tail
        self._rows = rows
        self._gather = gather
        self._output_dim = output_dim
        self._prefetch = prefetch
        # MTPLX_QWEN4_EXPERT_COUNT only: the request's cache, whose capture
        # layer holds the previous round's expert ids (kernels/expert_count.py).
        self._count_cache = count_cache
        self._telemetry = telemetry

    def telemetry_snapshot(self) -> dict[str, Any]:
        if self._telemetry is None:
            return {}
        return self._telemetry.snapshot()

    def reset_telemetry(self) -> None:
        if self._telemetry is not None:
            self._telemetry.reset()

    def prefetch(self, host_input_prefix, completion_tokens, committed_count) -> int:
        """Warm the sidecar's hot rows for the first tokens of the next window.

        A position's rows depend only on that token and the two before it, so
        the rows of a window PREFIX are the first rows of the whole window.
        The draft loop knows the prefix one token at a time while the GPU is
        still drafting; the gather in ``__call__`` then reads warm rows.
        """

        if self._prefetch is None or not host_input_prefix:
            return 0
        ids_np = np.asarray((tuple(host_input_prefix),), dtype=np.int64)
        previous = _fixed_m4_previous_tokens(
            self._prompt_tail,
            completion_tokens,
            committed_count,
        )
        prev_np = np.asarray((previous,), dtype=np.int64)
        rows, _new_history = self._rows(ids_np, prev_np)
        count = int(self._prefetch(rows.reshape(-1)))
        tel = self._telemetry
        if tel is not None:
            tel.record_prefetch(count)
        return count

    def __call__(
        self,
        _input_ids,
        host_input_ids,
        completion_tokens,
        committed_count,
    ) -> mx.array:
        if self._count_cache is not None:
            from .kernels import expert_count

            expert_count.harvest_cache(self._count_cache)
        tel = self._telemetry
        if tel is None:
            ids_np = np.asarray((host_input_ids,), dtype=np.int64)
            previous = _fixed_m4_previous_tokens(
                self._prompt_tail,
                completion_tokens,
                committed_count,
            )
            prev_np = np.asarray((previous,), dtype=np.int64)
            rows, _new_history = self._rows(ids_np, prev_np)
            # One embedding row per window token: four for a verify round, the
            # block's width for a copy window (graphbank's copy-window replay).
            return self._gather(rows.reshape(-1)).reshape(
                1, int(ids_np.shape[1]), self._output_dim
            )
        t0 = tel.now_ns()
        ids_np = np.asarray((host_input_ids,), dtype=np.int64)
        previous = _fixed_m4_previous_tokens(
            self._prompt_tail,
            completion_tokens,
            committed_count,
        )
        prev_np = np.asarray((previous,), dtype=np.int64)
        rows, _new_history = self._rows(ids_np, prev_np)
        flat = rows.reshape(-1)
        tg0 = tel.now_ns()
        out = self._gather(flat).reshape(
            1, int(ids_np.shape[1]), self._output_dim
        )
        t1 = tel.now_ns()
        tel.record_replay(int(flat.size), t1 - t0, t1 - tg0)
        return out


class _FixedM4MultiSidecarAux:
    """Construction-bound host row gather for multi-group distinct-hash SSD PLE layers."""

    __slots__ = ("_count_cache", "_group_auxes")

    def __init__(self, group_auxes: tuple[_FixedM4SidecarAux, ...], *, count_cache=None):
        self._group_auxes = tuple(group_auxes)
        self._count_cache = count_cache

    def telemetry_snapshot(self) -> dict[str, Any]:
        return {
            "groups": [aux.telemetry_snapshot() for aux in self._group_auxes],
            "group_count": len(self._group_auxes),
        }

    def reset_telemetry(self) -> None:
        for aux in self._group_auxes:
            aux.reset_telemetry()

    def prefetch(self, host_input_prefix, completion_tokens, committed_count) -> int:
        return sum(
            aux.prefetch(host_input_prefix, completion_tokens, committed_count)
            for aux in self._group_auxes
        )

    def __call__(
        self,
        _input_ids,
        host_input_ids,
        completion_tokens,
        committed_count,
    ) -> mx.array:
        if self._count_cache is not None:
            from .kernels import expert_count

            expert_count.harvest_cache(self._count_cache)
        embs = [
            aux(_input_ids, host_input_ids, completion_tokens, committed_count)
            for aux in self._group_auxes
        ]
        return mx.stack(embs, axis=0)


def _fixed_m4_previous_tokens(
    prompt_tail: tuple[int, int], completion_tokens, committed_count: int
) -> tuple[int, int]:
    """Project the last two cache-owned tokens from the host token ledger."""

    if committed_count >= 2:
        return (
            int(completion_tokens[committed_count - 2]),
            int(completion_tokens[committed_count - 1]),
        )
    if committed_count == 1:
        return int(prompt_tail[1]), int(completion_tokens[0])
    return prompt_tail


def _build_single_group_fixed_m4_aux(
    inner: Any,
    cache: Any,
    prompt_ids: Any,
    group: tuple[int, ...],
    *,
    count_cache=None,
) -> _FixedM4SidecarAux:
    layer_index = int(group[0])
    ple = inner.layers[layer_index].ple
    embedding = ple.ple_embedding
    sidecar = embedding.ngram_embedding._sidecar
    entry = cache[layer_index]
    previous = entry[ple.NGRAM_IDX]
    ngram_size = int(embedding.ngram_size)
    context_len = int(embedding.context_len)
    heads_per_ngram = int(embedding.heads_per_ngram)
    ple_embed_dim = int(inner.args.ple_embed_dim)
    observed = (
        context_len,
        ngram_size,
        heads_per_ngram,
        tuple(previous.shape),
        previous.dtype,
        ple_embed_dim,
    )
    # The gathered rows enter the step at the table's own width (one row of
    # every hash head per token); the layer projects them to the trunk, so a
    # table narrower or wider than the trunk is served like Flash-Next's.
    consistent = (
        observed[0:2] == (2, 3)
        and observed[2] > 0
        and observed[3] == (1, 2)
        and observed[4] == mx.int64
        and observed[5] > 0
        and observed[5] % (observed[0] * observed[2]) == 0
    )
    if sidecar is None or not consistent:
        raise ValueError(
            f"qwen4 fixed-M4 sidecar auxiliary geometry mismatch: {observed}"
        )
    mult, sizes, offs = embedding._np_consts()
    const_shapes = tuple(tuple(value.shape) for value in (mult, sizes, offs))
    expected_tables = (ngram_size - 1) * heads_per_ngram
    if const_shapes != ((ngram_size,), (expected_tables,), (expected_tables,)):
        raise ValueError(
            f"qwen4 fixed-M4 sidecar auxiliary constants mismatch: {const_shapes}"
        )
    storage = _sidecar_storage_problem(sidecar)
    if storage:
        raise ValueError(f"qwen4 fixed-M4 sidecar auxiliary storage mismatch: {storage}")
    prompt_tail = tuple(
        [int(embedding.eos_id), int(embedding.eos_id)]
        + [int(token) for token in prompt_ids[-2:]]
    )[-2:]
    for member_idx in group:
        member_ple = inner.layers[int(member_idx)].ple
        member_prev = cache[int(member_idx)][member_ple.NGRAM_IDX]
        if tuple(member_prev.shape) != (1, 2) or member_prev.dtype != mx.int64:
            raise ValueError(
                f"qwen4 fixed-M4 sidecar auxiliary history mismatch at layer {member_idx}: "
                f"{(tuple(member_prev.shape), member_prev.dtype)}"
            )
        device_history = tuple(
            int(token)
            for token in np.asarray(member_prev, dtype=np.int64).reshape(-1)
        )
        if device_history != prompt_tail:
            raise ValueError(
                "qwen4 fixed-M4 prompt history does not match the prefetched cache"
            )
    fast_ple = os.environ.get("MTPLX_PLE_FAST_DECODE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if fast_ple:
        from .kernels import ple_fast_decode as _pfd

        rows = partial(
            _pfd.fast_ngram_rows_np,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos=int(embedding.eos_id),
            ngram_size=int(embedding.ngram_size),
            heads_per_ngram=int(embedding.heads_per_ngram),
        )
        gather_fn = partial(_pfd.fast_sidecar_gather_rows, sidecar)
    else:
        rows = partial(
            _ngram_rows_np,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos=int(embedding.eos_id),
            ngram_size=int(embedding.ngram_size),
            heads_per_ngram=int(embedding.heads_per_ngram),
        )
        gather_fn = sidecar.gather_np
    global _LAST_FIXED_M4_TELEMETRY
    telemetry = FixedM4PleTelemetry(sidecar, fast_decode_path=fast_ple)
    _LAST_FIXED_M4_TELEMETRY = telemetry
    return _FixedM4SidecarAux(
        prompt_tail=prompt_tail,
        rows=rows,
        gather=gather_fn,
        output_dim=int(inner.args.ple_embed_dim),
        prefetch=getattr(sidecar, "prefetch_rows_np", None),
        count_cache=count_cache,
        telemetry=telemetry,
    )


def _build_fixed_m4_compiled_verify_aux(self: Any, cache, prompt_ids):
    """Validate and bind the sidecar gather once after prefill (any Qwen4 geometry)."""

    inner = _inner(self)
    groups = _fixed_verify_ple_layer_groups(inner)
    if not groups:
        return None
    from .kernels import expert_count

    count_cache = cache if expert_count.enabled() else None
    if len(groups) == 1:
        return _build_single_group_fixed_m4_aux(
            inner, cache, prompt_ids, groups[0], count_cache=count_cache
        )
    group_auxes = tuple(
        _build_single_group_fixed_m4_aux(
            inner, cache, prompt_ids, group, count_cache=None
        )
        for group in groups
    )
    return _FixedM4MultiSidecarAux(group_auxes, count_cache=count_cache)


def _sidecar_storage_problem(sidecar: Any) -> str:
    """Why the staged gather does not serve a quantized n-gram sidecar; "" when it does.

    The gather is validated at one packing (``fences.STAGED_NGRAM_LAYOUT``,
    the one the forge writes), at whatever row width the table has: a row of
    ``d`` values at ``b`` bits in groups of ``g`` is ``d * b / 32`` words with
    ``d / g`` scales and as many biases (Flash-Next: 160 values, 20 words, 5
    and 5).  A raw table (0 bits), or a gather that is not a packed table at
    all (the suites bind their own), has no packing to agree with.
    """

    from .backends.fences import STAGED_NGRAM_LAYOUT

    bits = int(getattr(sidecar, "bits", 0) or 0)
    if bits <= 0:
        return ""
    group = int(sidecar.group_size)
    if (bits, group) != STAGED_NGRAM_LAYOUT:
        return f"{bits} bits in groups of {group}; the staged gather is validated at {STAGED_NGRAM_LAYOUT}"
    columns: dict[str, tuple[int, str]] = {}
    seg_table = getattr(sidecar, "_segmented_table", None)
    seg_meta = getattr(seg_table, "segments_by_map", None) if seg_table is not None else None
    for name, (mm_obj, dt_str) in sidecar._maps.items():
        if mm_obj is not None:
            columns[name] = (int(mm_obj.shape[1]), dt_str)
        elif seg_meta and seg_meta.get(name):
            seg0 = seg_meta[name][0]
            itemsize = 4 if dt_str == "U32" else 2
            row_bytes = int(getattr(seg0, "row_bytes", 0) or 0)
            if row_bytes <= 0 or (row_bytes % itemsize) != 0:
                return f"invalid sharded row_bytes for {name}"
            columns[name] = (row_bytes // itemsize, dt_str)
        else:
            return f"missing storage metadata for {name}"
    if set(columns) != {"weight", "scales", "biases"}:
        return f"arrays {sorted(columns)}"
    (words, word_type), (scales, scale_type), (biases, bias_type) = (columns[name] for name in ("weight", "scales", "biases"))
    # The forge writes bfloat16 scales and biases; an FP16 sibling (forge_fp16) float16 ones. Either way the
    # gather dequantizes to that type, as the in-graph table of the same file does.
    if word_type != "U32" or scale_type != bias_type or scale_type not in ("BF16", "F16"):
        return f"stored as {word_type} words with {scale_type} scales and {bias_type} biases"
    if scales != biases or words * 32 != scales * group * bits:
        return f"{bits} bits in groups of {group}: {words} words, {scales} scales, {biases} biases a row"
    return ""


def _forward_ar_capture(
    self: Any,
    input_ids,
    *,
    cache=None,
    return_hidden: bool = True,
    hidden_variant: str | None = None,
    capture_backend: str | None = None,
    compiled_aux: mx.array | None = None,
):
    del hidden_variant, capture_backend
    text = _text_model(self)
    if cache is None:
        cache = text.make_cache()
    from .kernels import expert_count

    counting = expert_count.begin()  # None unless MTPLX_QWEN4_EXPERT_COUNT is set
    expert_ids = None
    installed_ple_hooks: list[Any] = []
    scope_aux: mx.array | None = compiled_aux
    try:
        if compiled_aux is not None:
            groups = _fixed_verify_ple_layer_groups(text.model)
            if len(groups) > 1:
                if compiled_aux.ndim != 4 or int(compiled_aux.shape[0]) != len(groups):
                    raise ValueError(
                        f"qwen4 fixed-M4 multi-PLE aux shape mismatch: "
                        f"expected ({len(groups)}, B, S, D), got {tuple(compiled_aux.shape)}"
                    )
                for g_idx, group in enumerate(groups):
                    g_emb = compiled_aux[g_idx]
                    for layer_idx in group:
                        ple_emb = text.model.layers[layer_idx].ple.ple_embedding
                        if getattr(ple_emb, "_gpu_ple_table", None) is None:
                            ple_emb._gpu_ple_table = _CompiledVerifyPLEHook(
                                g_emb,
                                context_len=int(ple_emb.context_len),
                                eos_id=int(ple_emb.eos_id),
                            )
                            installed_ple_hooks.append(ple_emb)
                # Keep _COMPILED_VERIFY_PLE non-None so TextModel._forward skips host
                # staging inside mx.compile while each layer reads its per-group hook.
                scope_aux = compiled_aux[0]
        with verify_capture_scope(), compiled_verify_ple_scope(scope_aux):
            logits, hidden = text(
                input_ids,
                cache=cache,
                return_hidden=True,
            )
    finally:
        for ple_emb in installed_ple_hooks:
            ple_emb._gpu_ple_table = None
        if counting is not None:
            expert_ids = expert_count.end(counting, len(text.model.layers))

    captures: dict[int, dict[str, mx.array]] = {}
    for index, layer in enumerate(text.model.layers):
        if not layer.is_linear:
            continue
        entry = cache[index]
        rows = getattr(entry, "_mtplx_verify_rows", None)
        if rows is None or len(rows) != len(_GDN_ROW_NAMES):
            raise RuntimeError(
                f"qwen4 fixed-M4 capture missing GDN rows at layer {index}"
            )
        layer_capture = dict(zip(_GDN_ROW_NAMES, rows))
        if getattr(layer, "ple", None) is not None:
            ple_rows = getattr(entry, "_mtplx_verify_ple", None)
            if ple_rows is None or len(ple_rows) != len(_PLE_ROW_NAMES):
                raise RuntimeError(
                    f"qwen4 fixed-M4 capture missing PLE rows at layer {index}"
                )
            layer_capture.update(zip(_PLE_ROW_NAMES, ple_rows))
        captures[index] = layer_capture
    if expert_ids is not None:
        # The measuring switch: the routing of every block rides out as one
        # more capture of the layer chosen at install; an eager forward's is
        # written here (a compiled step's is read by the host next round).
        from .compile_state import in_compiled_step_body

        captures[expert_count.capture_layer()][expert_count.CAPTURE_NAME] = expert_ids
        if not in_compiled_step_body():
            expert_count.harvest(expert_ids)
    if return_hidden:
        return logits, hidden, captures
    return logits, captures


def _commit_compiled_verify_captures(
    self: Any, cache, captures: dict[int, dict[str, mx.array]]
) -> None:
    """Install materialized capture leaves on the live family cache."""

    for index, layer in enumerate(_inner(self).layers):
        if not layer.is_linear:
            continue
        layer_capture = captures[index]
        cache[index]._mtplx_verify_rows = tuple(
            layer_capture[name] for name in _GDN_ROW_NAMES
        )
        if getattr(layer, "ple", None) is not None:
            cache[index]._mtplx_verify_ple = tuple(
                layer_capture[name] for name in _PLE_ROW_NAMES
            )


def install_qwen4_fixed_verify_route(runtime: Any) -> dict[str, Any]:
    """Validate the Qwen4 state topology once and bind direct fixed-M4 hooks."""

    inner = _inner(runtime)
    layers = tuple(inner.layers)
    linear = tuple(index for index, layer in enumerate(layers) if layer.is_linear)
    qsa = tuple(index for index, layer in enumerate(layers) if not layer.is_linear)
    ple = tuple(
        index for index, layer in enumerate(layers) if getattr(layer, "ple", None)
    )
    from .backends import fences
    from .backends.geometry import Geometry

    geom = Geometry.from_config(dataclasses.asdict(inner.args))
    outside = fences.FIXED_VERIFY.why_not(geom)
    if outside:
        multi_ple_ok = (
            len(ple) > 1
            and bool(linear)
            and bool(qsa)
            and geom.selected_rows is not None
            and all(layers[idx].is_linear for idx in ple)
            and geom.ngram is not None
            and geom.ngram.size == 3
            and geom.ngram.dim % (2 * geom.ngram.heads) == 0
        )
        if not multi_ple_ok:
            raise ValueError(f"qwen4 fixed-M4 verifier does not serve this model: {outside}")
    ple_set = set(ple)

    from .kernels import expert_count

    count_layer = None
    if expert_count.enabled():
        # MTPLX_QWEN4_EXPERT_COUNT: one more capture, on the first GDN layer
        # that carries no n-gram rows (its extra slot is otherwise unused).
        count_layer = next(index for index in linear if index not in ple_set)
        expert_count.set_capture_layer(count_layer)
        print(
            f"[mtplx] expert count on: each 4-row verify forward writes a line to {expert_count.path()}",
            flush=True,
        )
    extra = []
    for index in linear:
        names = _GDN_ROW_NAMES + (_PLE_ROW_NAMES if index in ple_set else ())
        if index == count_layer:
            names = names + (expert_count.CAPTURE_NAME,)
        extra.append((index, names))

    runtime.forward_ar_capture = MethodType(_forward_ar_capture, runtime)
    non_gpu_ple = _non_gpu_ple_layer_indices(inner)
    if not non_gpu_ple:
        runtime.prepare_compiled_verify_aux = MethodType(_no_ngram_aux, runtime)
    else:
        runtime.prepare_compiled_verify_aux = MethodType(
            _prepare_compiled_verify_aux, runtime
        )
        if all(
            layers[idx].ple.ple_embedding.ngram_embedding._sidecar is not None
            for idx in non_gpu_ple
        ):
            runtime.build_fixed_m4_compiled_verify_aux = MethodType(
                _build_fixed_m4_compiled_verify_aux, runtime
            )
    runtime.commit_compiled_verify_captures = MethodType(
        _commit_compiled_verify_captures, runtime
    )
    runtime._mtplx_capture_layout = ()
    runtime._mtplx_capture_extra_layout = tuple(extra)
    runtime.qwen4_fixed_m4_compiled_verify = True

    # W70 MTPLX_QWEN4_VERIFY_GLUE: contract-check and bit-exactness-probe the
    # armed glue items here -- model build, outside any mx.compile trace, the
    # same place every other fixed-M4 lane validates itself.  Contract misses
    # raise; exactness misses disable the item and log.  A no-op when the flag
    # is off (the import itself is cheap and has no MLX side effects).
    from mtplx.runtime_options import qwen4_verify_glue_enabled

    if qwen4_verify_glue_enabled():
        from mtplx import qwen4_verify_glue as _glue

        runtime._mtplx_qwen4_verify_glue = _glue.install(
            tuple((index, layers[index].self_attn) for index in qsa),
            rows=4,
        )

    # The hyper-connection read at the verify width: three kernels proved bit
    # for bit against the compiled stock chain on this GPU, here, before the
    # first verify trace. A failed probe leaves the stock chain serving.
    from mtplx.kernels import hc_verify_read

    mtp_owner = getattr(_text_model(runtime), "mtp", None)
    runtime._mtplx_hc_verify_read = hc_verify_read.install(
        inner, rows=(4,), extra_models=(mtp_owner,) if mtp_owner is not None else ()
    )

    # Optional 4-bit / 8-bit packed multi-row HC verify read.
    # - Q4 (opt-in S-Mode via MTPLX_QWEN4_HC_VERIFY_Q4=1): cuts HC verify DRAM
    #   traffic 4x vs BF16, 2x vs Q8, keeping original module weights untouched.
    #   Pre-quantized checkpoint HC weights (e.g. affine 8b/g64) are temporarily
    #   dequantized only while building the Q4 pack so no dense copies persist.
    # - Q8 (MTPLX_QWEN4_HC_VERIFY_Q8=1 for dense BF16/FP16 HC weights, AND
    #   auto-installed unconditionally for checkpoint-native affine 8b/g64 HC
    #   modules because reusing their exact (weight, scales, biases) is Class A
    #   lossless with zero re-quantization).
    from mtplx.runtime_options import env_bool as _hc_q8_env_bool

    hc_modules = _iter_hc_modules(layers, inner, mtp=mtp_owner)
    q4_enabled = _hc_q8_env_bool("MTPLX_QWEN4_HC_VERIFY_Q4", default=False)
    q8_env_enabled = _hc_q8_env_bool("MTPLX_QWEN4_HC_VERIFY_Q8", default=False)

    if q4_enabled:
        from mtplx.kernels.hc_verify_read_q4 import (
            hc_verify_q4_group_size,
            hc_verify_q4_supported,
            prepare_q4_verify_pack,
        )

        q4_gs = hc_verify_q4_group_size()
        q4_packed = 0
        q4_from_prequant = 0
        q4_declined: dict[str, int] = {}
        q4_eval_arrays = []
        for mod in hc_modules:
            down = getattr(mod, "input_mix_weight_down", None)
            if down is None:
                continue
            is_quant = getattr(down, "scales", None) is not None
            dtype = _linear_stream_dtype(down)
            if dtype is None:
                continue
            lowrank = int(down.weight.shape[0])
            if not hc_verify_q4_supported(
                int(mod.hc_count), int(mod.hidden_size), lowrank, 4, dtype, group_size=q4_gs
            ):
                continue
            target = mod
            if is_quant:
                target = _dequantized_hc_proxy(mod)
                if target is None:
                    q4_declined["unsupported_prequant"] = q4_declined.get("unsupported_prequant", 0) + 1
                    continue
            try:
                pack = prepare_q4_verify_pack(target, group_size=q4_gs)
            except (ValueError, RuntimeError) as exc:
                key = f"{type(exc).__name__}: {exc}"
                q4_declined[key] = q4_declined.get(key, 0) + 1
                continue
            finally:
                target = None
            mod._q4_verify_pack = pack
            mod._q4_verify_group_size = q4_gs
            q4_eval_arrays.extend(pack)
            q4_packed += 1
            if is_quant:
                q4_from_prequant += 1
        if q4_eval_arrays:
            mx.eval(*q4_eval_arrays)
        runtime._mtplx_hc_verify_read_q4 = {
            "installed": q4_packed > 0,
            "modules": q4_packed,
            "prequantized_modules": q4_from_prequant,
            "group_size": q4_gs,
            "declined": q4_declined,
        }
        if q4_declined:
            print(
                f"[mtplx] WARNING: hyper-connection verify read Q4 declined modules: {q4_declined}",
                flush=True,
            )
        if q4_packed > 0:
            origin = (
                f" ({q4_from_prequant} repacked from checkpoint-native quantized HC)"
                if q4_from_prequant
                else ""
            )
            print(
                f"[mtplx] hyper-connection verify read Q4 (g={q4_gs}) enabled on {q4_packed} module(s)"
                f"{origin} (MTPLX_QWEN4_HC_VERIFY_Q4=1)",
                flush=True,
            )

    if not q4_enabled:
        has_any_quant_hc = any(
            getattr(getattr(mod, "input_mix_weight_down", None), "scales", None) is not None
            for mod in hc_modules
        )
        if q8_env_enabled or has_any_quant_hc:
            from mtplx.kernels import hc_verify_read_q8 as _hc_q8_mod

            hc_verify_q8_supported = _hc_q8_mod.hc_verify_q8_supported
            prepare_q8_verify_pack = _hc_q8_mod.prepare_q8_verify_pack
            q8_packed = 0
            q8_prequant_packed = 0
            q8_declined: dict[str, int] = {}
            q8_eval_arrays = []
            for mod in hc_modules:
                down = getattr(mod, "input_mix_weight_down", None)
                if down is None:
                    continue
                is_quant = getattr(down, "scales", None) is not None
                if is_quant:
                    if not _is_prequantized_hc_q8_g64(mod, _hc_q8_mod):
                        q8_declined["unsupported_prequant"] = (
                            q8_declined.get("unsupported_prequant", 0) + 1
                        )
                        continue
                    dtype = down.scales.dtype
                else:
                    if not q8_env_enabled:
                        continue
                    dtype = down.weight.dtype
                lowrank = int(down.weight.shape[0])
                if not hc_verify_q8_supported(
                    int(mod.hc_count), int(mod.hidden_size), lowrank, 4, dtype
                ):
                    if is_quant:
                        q8_declined["geometry_or_dtype_unsupported"] = (
                            q8_declined.get("geometry_or_dtype_unsupported", 0) + 1
                        )
                    continue
                try:
                    if is_quant:
                        pack = prepare_q8_verify_pack(mod)
                    else:
                        existing = getattr(mod, "_v3_pack", None)
                        pack = existing if existing is not None else prepare_q8_verify_pack(mod)
                except (ValueError, RuntimeError) as exc:
                    key = f"{type(exc).__name__}: {exc}"
                    q8_declined[key] = q8_declined.get(key, 0) + 1
                    continue
                mod._q8_verify_pack = pack
                mod._q8_verify_prequantized = bool(is_quant)
                q8_eval_arrays.extend(pack)
                q8_packed += 1
                if is_quant:
                    q8_prequant_packed += 1
            if q8_eval_arrays:
                mx.eval(*q8_eval_arrays)
            runtime._mtplx_hc_verify_read_q8 = {
                "installed": q8_packed > 0,
                "modules": q8_packed,
                "prequantized_modules": q8_prequant_packed,
                "declined": q8_declined,
            }
            if q8_declined:
                print(
                    f"[mtplx] WARNING: hyper-connection verify read Q8 declined modules: {q8_declined}",
                    flush=True,
                )
            if q8_packed > 0:
                if q8_prequant_packed == q8_packed:
                    reason = "auto: checkpoint-native 8b/g64"
                elif q8_prequant_packed > 0:
                    reason = f"{q8_prequant_packed} checkpoint-native 8b/g64 + MTPLX_QWEN4_HC_VERIFY_Q8=1"
                else:
                    reason = "MTPLX_QWEN4_HC_VERIFY_Q8=1"
                print(
                    f"[mtplx] hyper-connection verify read Q8 enabled on {q8_packed} module(s) "
                    f"({reason})",
                    flush=True,
                )

    # The fixed bank's QSA selection around the score GEMM and argpartition:
    # two kernels proved against the compiled stock selector the same way.
    from mtplx.kernels import qsa_verify_select

    stream_dtype = infer_model_stream_dtype(inner)
    runtime._mtplx_qsa_verify_select = qsa_verify_select.install(
        inner, rows=(4,), dtype=stream_dtype
    )

    # Every other decode width (launch cut decode_widths, class A): plain
    # decode's one row and the 2 to 8 rows of the other draft depths run the
    # same two lanes.  Each width is proved like the four-row one and added
    # only if it passes; the read is also proved against the eager verify
    # forward and the eager one-row decode forward, which is what plain decode
    # runs.  A width that fails keeps the stock chain and is counted.
    from mtplx.kernels import launch_cuts as _widths

    if _widths.serves(_widths.WIDTHS_CUT):
        reports = {
            "hc_read": [
                hc_verify_read.extend(
                    inner,
                    (1,) if context == hc_verify_read.EAGER_PLAIN else _widths.DECODE_WIDTHS,
                    context,
                )
                for context in hc_verify_read.CONTEXTS
            ],
            "qsa_select": [
                qsa_verify_select.extend(inner, _widths.DECODE_WIDTHS, dtype=stream_dtype)
            ],
        }
        for lane, lane_reports in reports.items():
            for report in lane_reports:
                for width, why in report["declined"].items():
                    _widths.declined(_widths.WIDTHS_CUT, f"{lane} {report.get('context', 'compiled')} {width} rows: {why}")
        runtime._mtplx_decode_widths = reports

    # The copy lane's windows. Its compiled route (MTPLX_FIXED_M4_COPY_WINDOWS,
    # off in 2.12.3) replays the verify step at the lane's own widths, 9 to 25
    # rows; without these two lines every layer of such a window runs the
    # stock chains, because the two lanes above are proved at 4 rows only.
    # Each width is proved the same way and added only if it passes: the
    # hyper-connection read where the library's wide product is still its
    # parent (9 and 13 rows; 17 and 25 keep the stock chain), the selection at
    # every width. With the route off nothing is proved and nothing changes.
    # Each lane also needs its own name in MTPLX_QWEN4_LAUNCH_CUTS
    # (hc_read_widths, qsa_select_widths): new, so off until named.
    from .graphbank import fixed_m4_copy_windows_enabled

    if fixed_m4_copy_windows_enabled():
        from mtplx.kernels import launch_cuts as _launch_cuts

        from .context_copy import (
            context_copy_block_k,
            context_copy_probation_k,
            ladder_widths,
        )

        copy_rows = tuple(
            sorted(
                set(ladder_widths((context_copy_block_k(), context_copy_probation_k())))
                | {9, 10, 11, 12, 13, 14, 15, 16}
            )
        )
        if _launch_cuts.serves("hc_read_widths"):
            runtime._mtplx_hc_verify_read_copy_rows = hc_verify_read.extend(inner, copy_rows)
        if _launch_cuts.serves("qsa_select_widths"):
            runtime._mtplx_qsa_verify_select_copy_rows = qsa_verify_select.extend(
                inner, copy_rows, dtype=stream_dtype
            )

    # The fixed bank's pooled-key row (mean, norm, rotation, select) in one
    # kernel before the stock bank write, proved against the compiled update.
    # Its own probe asks for a launch cut, which proves itself then: for this pack's dtype alone.
    from mtplx.kernels import gdn_conv_norm, qsa_pooled_row

    with gdn_conv_norm.probe_dtype_scope(stream_dtype):
        runtime._mtplx_qsa_pooled_row = qsa_pooled_row.install(inner)

    # Standalone bit-exact MoE routing-tail fusion for non-stage-3 packs
    # (e.g. Bare-Speed Q4/g64 and Q2 on M1/M2; PR #660). ON by default, with
    # MTPLX_QWEN4_ROUTE_TAIL=0 / MTPLX_QWEN4_ROUTE_KERNEL_FP16=0 kill-switches.
    from mtplx.kernels import qwen4_m4_route
    from mtplx.runtime_options import env_bool

    route_tail_on = env_bool("MTPLX_QWEN4_ROUTE_TAIL", default=True) and env_bool(
        "MTPLX_QWEN4_ROUTE_KERNEL_FP16", default=True
    )
    if route_tail_on:
        runtime._mtplx_qwen4_route_tail = qwen4_m4_route.install_route_tail(inner)
    else:
        runtime._mtplx_qwen4_route_tail = {"installed": False, "reason": "disabled_by_env"}

    # Launch cuts (mtplx/kernels/launch_cuts.py): each requested cut proves
    # itself bit for bit against the path it replaces here, so no trace runs a
    # probe and the first round finds its kernels built. Scope probes to this
    # pack's stream dtype so FP16 siblings never compile/probe bfloat16 kernels
    # (issue #720, M1/M2 Apple7-8 safety).
    from mtplx.kernels import launch_cuts

    with gdn_conv_norm.probe_dtype_scope(stream_dtype):
        runtime._mtplx_launch_cuts = launch_cuts.prove_all()

    # Launch cut hc_mixer_row: the trunk's mixer and the draft head's at one
    # row, each bound only after its own weights give the stock chain's bits.
    head = getattr(_text_model(runtime), "mtp", None)
    runtime._mtplx_hc_mixer_row = hc_verify_read.install_mixers(
        {
            "trunk": getattr(inner, "hyper_connection_mixer", None),
            "draft head": getattr(head, "hyper_connection_mixer", None),
        }
    )

    # Launch cut gdn_rows: each GDN layer is bound only after its own weights
    # give the six-launch chain's bits through the one launch.
    from mtplx.kernels import gdn_rows_fused

    with gdn_conv_norm.probe_dtype_scope(stream_dtype):
        runtime._mtplx_gdn_rows = gdn_rows_fused.install(inner)

    # Launch cut gdn_commit: the same layers' commit after a round that keeps
    # some rows, bound per layer on its own gate parameters.
    from mtplx.kernels import gdn_commit

    with gdn_conv_norm.probe_dtype_scope(stream_dtype):
        runtime._mtplx_gdn_commit = gdn_commit.install(inner)

    return {"installed": True, "linear_layers": len(linear), "rows": 4}


def _iter_hc_modules(layers: Any, inner: Any, *, mtp: Any = None) -> list[Any]:
    hc_modules: list[Any] = []
    for layer in layers:
        for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            mod = getattr(layer, attr, None)
            if mod is not None:
                hc_modules.append(mod)
    final_mixer = getattr(inner, "hyper_connection_mixer", None)
    if final_mixer is not None:
        hc_modules.append(final_mixer)
    if mtp is not None:
        for layer in getattr(mtp, "layers", ()) or ():
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                mod = getattr(layer, attr, None)
                if mod is not None:
                    hc_modules.append(mod)
        mtp_mixer = getattr(mtp, "hyper_connection_mixer", None)
        if mtp_mixer is not None:
            hc_modules.append(mtp_mixer)
    return hc_modules


def _linear_stream_dtype(mod: Any) -> mx.Dtype | None:
    """Return a linear or QuantizedLinear module's floating stream dtype."""
    if mod is None:
        return None
    scales = getattr(mod, "scales", None)
    if scales is not None:
        dt = getattr(scales, "dtype", None)
        return dt if dt is not None and dt in (mx.bfloat16, mx.float16) else None
    weight = getattr(mod, "weight", None)
    if weight is not None:
        dt = getattr(weight, "dtype", None)
        return dt if dt is not None and dt in (mx.bfloat16, mx.float16) else None
    return None


def _is_prequantized_q8_g64_linear_fallback(mod: Any) -> bool:
    if mod is None:
        return False
    scales = getattr(mod, "scales", None)
    biases = getattr(mod, "biases", None)
    weight = getattr(mod, "weight", None)
    if scales is None or biases is None or weight is None:
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    if int(getattr(mod, "bits", -1)) != 8 or int(getattr(mod, "group_size", -1)) != 64:
        return False
    if str(getattr(mod, "mode", "affine")) != "affine":
        return False
    if weight.dtype != mx.uint32:
        return False
    if scales.dtype not in (mx.bfloat16, mx.float16) or biases.dtype != scales.dtype:
        return False
    return weight.ndim == 2 and scales.ndim == 2 and biases.ndim == 2


def _is_prequantized_hc_q8_g64(mod: Any, q8_mod: Any) -> bool:
    """Defensively check whether ``mod`` carries checkpoint-native affine 8b/g64 HC weights."""
    checker = getattr(q8_mod, "is_prequantized_q8_g64_module", None)
    if callable(checker):
        return bool(checker(mod))
    down = getattr(mod, "input_mix_weight_down", None)
    up = getattr(mod, "input_mix_weight_up", None)
    if not (
        _is_prequantized_q8_g64_linear_fallback(down)
        and _is_prequantized_q8_g64_linear_fallback(up)
    ):
        return False
    dtype = down.scales.dtype
    if up.scales.dtype != dtype:
        return False
    try:
        has_inject = "block_inject_weight" in mod
    except TypeError:
        has_inject = getattr(mod, "block_inject_weight", None) is not None
    if has_inject:
        inj = getattr(mod, "block_inject_weight", None)
        if inj is None or getattr(inj, "bias", None) is not None:
            return False
        if getattr(inj, "scales", None) is not None:
            if not _is_prequantized_q8_g64_linear_fallback(inj) or inj.scales.dtype != dtype:
                return False
        else:
            # Lossless checkpoint-native route requires already-quantized block_inject_weight
            # so dense BF16/FP16 injection weights are never silently re-quantized (R-REV-4).
            return False
    return True


class _DenseLinearProxy:
    __slots__ = ("weight", "bias")

    def __init__(self, weight: mx.array):
        self.weight = weight
        self.bias = None


class _DequantizedHCProxy:
    """Ephemeral dense view used only during load-time Q4 packing of quantized HC layers."""

    __slots__ = (
        "hc_count",
        "hidden_size",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
        "_has_inject",
    )

    def __init__(
        self,
        *,
        hc_count: int,
        hidden_size: int,
        down: _DenseLinearProxy,
        up: _DenseLinearProxy,
        inject: _DenseLinearProxy | None,
    ):
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.input_mix_weight_down = down
        self.input_mix_weight_up = up
        self.block_inject_weight = inject
        self._has_inject = inject is not None

    def __contains__(self, key: object) -> bool:
        return key == "block_inject_weight" and self._has_inject


def _dequantize_linear_for_pack(mod: Any) -> _DenseLinearProxy | None:
    if mod is None or getattr(mod, "bias", None) is not None:
        return None
    scales = getattr(mod, "scales", None)
    if scales is None:
        w = getattr(mod, "weight", None)
        if w is None or w.dtype not in (mx.bfloat16, mx.float16):
            return None
        return _DenseLinearProxy(w)
    biases = getattr(mod, "biases", None)
    weight = getattr(mod, "weight", None)
    mode = str(getattr(mod, "mode", "affine"))
    bits = int(getattr(mod, "bits", 0) or 0)
    gs = int(getattr(mod, "group_size", 0) or 0)
    if weight is None or bits not in (2, 4, 6, 8) or gs <= 0 or mode != "affine":
        return None
    if scales.dtype not in (mx.bfloat16, mx.float16):
        return None
    deq = mx.dequantize(weight, scales, biases, group_size=gs, bits=bits, mode=mode)
    if deq.dtype != scales.dtype:
        deq = deq.astype(scales.dtype)
    return _DenseLinearProxy(deq)


def _dequantized_hc_proxy(mod: Any) -> _DequantizedHCProxy | None:
    down = _dequantize_linear_for_pack(getattr(mod, "input_mix_weight_down", None))
    up = _dequantize_linear_for_pack(getattr(mod, "input_mix_weight_up", None))
    if down is None or up is None or down.weight.dtype != up.weight.dtype:
        return None
    try:
        has_inject = "block_inject_weight" in mod
    except TypeError:
        has_inject = getattr(mod, "block_inject_weight", None) is not None
    inject = None
    if has_inject:
        inject = _dequantize_linear_for_pack(getattr(mod, "block_inject_weight", None))
        if inject is None or inject.weight.dtype != down.weight.dtype:
            return None
    return _DequantizedHCProxy(
        hc_count=int(mod.hc_count),
        hidden_size=int(mod.hidden_size),
        down=down,
        up=up,
        inject=inject,
    )


def infer_model_stream_dtype(inner: Any) -> mx.Dtype | None:
    """Infer the loaded trunk's floating stream dtype (``bfloat16`` or ``float16``).

    Inspects both quantized (``.scales.dtype``) and dense (``.weight.dtype``)
    parameters so FP16 siblings (including dense routers and pre-quantized HC
    layers) never fall back to ``mx.bfloat16`` during load-time probing.
    """
    layers = getattr(inner, "layers", None) or ()
    for layer in layers:
        lin = getattr(layer, "linear_attn", None)
        if lin is not None:
            conv = getattr(lin, "conv1d", None)
            dt = _linear_stream_dtype(conv)
            if dt is not None:
                return dt
        for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(layer, attr, None)
            if hc is not None:
                dt = _linear_stream_dtype(getattr(hc, "input_mix_weight_down", None))
                if dt is not None:
                    return dt
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            dt = _linear_stream_dtype(getattr(mlp, "gate", None))
            if dt is not None:
                return dt
    dt = _linear_stream_dtype(getattr(inner, "embed_tokens", None))
    if dt is not None:
        return dt
    mixer = getattr(inner, "hyper_connection_mixer", None)
    if mixer is not None:
        return _linear_stream_dtype(getattr(mixer, "input_mix_weight_down", None))
    return None


def fixed_m4_native_windows(
    state_plan: Any,
    width: int,
    *,
    rope_arg_count: int = 0,
    deferred_gdn: bool = False,
    first_output: int | None = None,
    qsa_kind: str = "qsa",
) -> list[tuple[int, ...]]:
    """In-place ``ReplaySite`` write windows for ``qwen4.verify`` QSA banks.

    When ``first_output`` (``2 + capture_leaf_count``) is supplied, appends the
    5th ``state_output`` element so ``ReplaySite._in_place_plan`` detects MLX
    allocator cross-bank buffer relocations (``ir.output_alias[state_output] !=
    bank``) instead of checking a relocated bank in place and permanently
    refusing the program with ``wrote_outside_window`` (e.g. ``input 11: chunks
    [15] outside rows [0, 16]`` at ``cap=1020``).
    """
    windows: list[tuple[int, ...]] = []
    first_state = 2 + int(rope_arg_count) + (1 if deferred_gdn else 0)
    base = first_state
    w = int(width)
    for kind, _entry, n_leaves in state_plan:
        if kind == qsa_kind and int(n_leaves) in (5, 7):
            if int(n_leaves) == 7:
                offset = base + 4
                specs = (
                    (base, 1, offset, w),      # k_i8 [heads, capacity, dim]
                    (base + 1, 1, offset, w),  # k_sc [heads, capacity]
                    (base + 2, 1, offset, w),  # v_i8 [heads, capacity, dim]
                    (base + 3, 1, offset, w),  # v_sc [heads, capacity]
                    (base + 5, 1, offset, w),  # raw index keys [1, capacity, dim]
                )
            else:
                offset = base + 2
                specs = (
                    (base, 2, offset, w),      # keys [1, heads, capacity, dim]
                    (base + 1, 2, offset, w),  # values
                    (base + 3, 1, offset, w),  # raw index keys [1, capacity, dim]
                )
            if first_output is None:
                windows.extend(specs)
            else:
                out_base = int(first_output)
                for bank, axis, off_idx, rows in specs:
                    windows.append((bank, axis, off_idx, rows, out_base + (bank - first_state)))
        base += int(n_leaves)
    return windows


__all__ = [
    "FixedM4PleTelemetry",
    "fixed_m4_native_windows",
    "fixed_m4_ple_replay_telemetry",
    "infer_model_stream_dtype",
    "is_qwen4_fixed_verify_config",
    "install_qwen4_fixed_verify_route",
    "qwen4_fixed_verify_enabled",
    "reset_fixed_m4_ple_replay_telemetry",
]
