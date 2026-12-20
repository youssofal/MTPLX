# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiled + native ReplaySite MTP draft step for Mistral 5 Nano (NemoChonk).

NemoChonk uses a 1-layer DSA + Shortcut Latent MoE MTP head backed by
``NemoChonkDSACache`` (``kv_cache``, optional ``idx_k_cache``, ``_offset_arr``)
and native sampling ``top_k=0, min_p=0.005``. Stock ``draft_program.py`` assumes
standard ``KVCache`` + ``top_k > 0`` + ``_text._mtp_core()``, which left Nano
MTP on 100% eager draft (``draft_native_pct = 0.00%``).

This module compiles each 1-token MTP draft step via ``mx.compile`` over fixed
power-of-two capacity buckets and replays it through a dedicated
``ReplaySite("nemochonk.draft")`` on GPU (falling back cleanly to compiled MLX
on CPU or during cold recording/verification calls).
"""

from __future__ import annotations

from collections import OrderedDict
import os
from typing import Any, Callable, Sequence

import mlx.core as mx

from .attention_context import attention_phase
from .compile_state import compiled_step_body
from .engine import runtime as _engine_runtime
from .engine import sites as _engine_sites
from .engine.site import ReplaySite, StateWindow, private_copy
from .models.nemochonk import NemoChonkDSACache

SITE_NAME = "nemochonk.draft"
_SITE_ATTR = "_mtplx_native_nemochonk_draft_site"
_COMPILED_ATTR = "_mtplx_nemochonk_draft_programs"
_BASE_BUCKET = 1024
_STEP_BUCKET = 4096
_MAX_COMPILED = 16
_FALSY = frozenset({"0", "off", "false", "no"})


def _env_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in _FALSY


def enabled() -> bool:
    return _env_enabled("MTPLX_NEMOCHONK_DRAFT_PROGRAM", default=True)


def native_enabled() -> bool:
    return (
        enabled()
        and _env_enabled("MTPLX_NEMOCHONK_DRAFT_NATIVE", default=True)
        and _engine_runtime.mode() != "0"
    )


def _next_bucket(needed: int, current_cap: int = 0) -> int:
    req = max(int(needed), int(current_cap), _BASE_BUCKET)
    if req <= _STEP_BUCKET:
        cap = _BASE_BUCKET
        while cap < req:
            cap *= 2
        return cap
    return ((req + _STEP_BUCKET - 1) // _STEP_BUCKET) * _STEP_BUCKET


def _write_i32_slot(
    slots: dict[Any, mx.array],
    key: Any,
    shape: tuple[int, ...],
    value: int,
) -> mx.array:
    buf = slots.get(key)
    if buf is not None and tuple(buf.shape) == shape and buf.dtype == mx.int32:
        try:
            native_mod = _engine_runtime._NATIVE
            writer = (
                getattr(native_mod, "write_scalar_inplace", None)
                if native_mod is not None
                else None
            )
            if writer is not None and writer(buf, (int(value),)):
                return buf
        except Exception:
            pass
    if len(shape) == 2:
        fresh = mx.array([[int(value)]], dtype=mx.int32)
    elif len(shape) == 1:
        fresh = mx.array([int(value)], dtype=mx.int32)
    else:
        fresh = mx.array(int(value), dtype=mx.int32)
    slots[key] = fresh
    return fresh


def draft_site(rt: Any, *, create: bool = True) -> ReplaySite | None:
    """Return (or lazily attach) ``ReplaySite("nemochonk.draft")`` on ``rt``."""
    existing = getattr(rt, _SITE_ATTR, None)
    if existing is not None or not create:
        return existing
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return None
    return _engine_sites.site_for(
        rt,
        _SITE_ATTR,
        SITE_NAME,
        weights=_engine_sites.model_arrays,
        pin_operands=True,
        names=_engine_sites.named_model_arrays,
        settle_copies=True,
    )


def ensure_mtp_cache_capacity(mtp_cache: Any, extra_tokens: int) -> None:
    """Grow tensor-offset-promoted ``NemoChonkDSACache`` entries before an append."""
    if not mtp_cache or int(extra_tokens) <= 0:
        return
    for entry in mtp_cache:
        if not isinstance(entry, NemoChonkDSACache):
            continue
        if entry._offset_arr is None or entry.kv_cache is None:
            continue
        needed = int(entry.offset) + int(extra_tokens)
        if needed > int(entry.capacity):
            target = _next_bucket(needed + 16, int(entry.capacity))
            entry.ensure_capacity(target)
            if entry.state_leaves:
                mx.eval(*entry.state_leaves)


def demote_mtp_cache(mtp_cache: Any) -> int:
    """Restore standard integer-offset mode on ``NemoChonkDSACache`` entries."""
    if not mtp_cache:
        return 0
    demoted = 0
    for entry in mtp_cache:
        if isinstance(entry, NemoChonkDSACache) and getattr(
            entry, "tensor_offset_active", False
        ):
            entry.demote_tensor_offset()
            demoted += 1
    return demoted


def _is_nemochonk_mtp_cache(mtp_cache: Any) -> bool:
    return (
        isinstance(mtp_cache, (list, tuple))
        and len(mtp_cache) >= 1
        and all(isinstance(entry, NemoChonkDSACache) for entry in mtp_cache)
    )


def _make_shadow_twin(entry: NemoChonkDSACache) -> NemoChonkDSACache:
    twin = NemoChonkDSACache(
        head_dim=entry.head_dim,
        index_head_dim=entry.index_head_dim,
        fp8_kv_cache=entry.fp8_kv_cache,
        fp8_indexer=entry.fp8_indexer,
        kv_group_size=entry.kv_group_size,
        step=entry.step,
    )
    twin._has_idx_leaf = entry.idx_k_cache is not None
    twin._tensor_offset_mode = True
    return twin


def _ensure_offset_zero_leaves(entries: Sequence[NemoChonkDSACache]) -> None:
    if mx.default_device() != mx.gpu:
        return
    try:
        eng = _engine_runtime.engine()
        if eng is None:
            return
        leaves_check = [leaf for entry in entries for leaf in entry.state_leaves]
        if not leaves_check:
            return
        mx.eval(*leaves_check)
        descs = eng.describe(leaves_check)
        pos = 0
        to_eval: list[mx.array] = []
        for entry in entries:
            cur_leaves = list(entry.state_leaves)
            updated = False
            for i, leaf in enumerate(cur_leaves):
                d = descs[pos + i]
                if d.offset != 0 or not (d.flags & 2):
                    fresh = private_copy(leaf)
                    cur_leaves[i] = fresh
                    to_eval.append(fresh)
                    updated = True
            if updated:
                entry.set_state_leaves(cur_leaves)
            pos += len(cur_leaves)
        if to_eval:
            mx.eval(*to_eval)
    except Exception:
        pass


class NemoChonkDraftProgram:
    """Compiled + native ``ReplaySite("nemochonk.draft")`` step executor."""

    def __init__(
        self,
        rt: Any,
        *,
        site: ReplaySite | None = None,
        native: bool | None = None,
    ) -> None:
        self.rt = rt
        model = getattr(rt, "model", None)
        self.text_model = getattr(model, "language_model", model)
        self._native_enabled = native_enabled() if native is None else bool(native)
        self._site: ReplaySite | None = (
            site
            if site is not None
            else (draft_site(rt, create=True) if self._native_enabled else None)
        )
        compiled_cache = getattr(rt, _COMPILED_ATTR, None)
        if not isinstance(compiled_cache, OrderedDict):
            compiled_cache = OrderedDict()
            try:
                setattr(rt, _COMPILED_ATTR, compiled_cache)
            except Exception:
                pass
        self._compiled_programs: OrderedDict[
            tuple[Any, ...], tuple[Any, dict[str, Any]]
        ] = compiled_cache
        self._scalar_slots: dict[Any, mx.array] = {}
        self.native_steps: int = 0
        self.compiled_steps: int = 0
        self.fallback_steps: int = 0

    @property
    def site(self) -> ReplaySite | None:
        return self._site

    def _get_program(
        self,
        entries: Sequence[NemoChonkDSACache],
        hidden_dtype: mx.Dtype,
        use_shortlist: bool,
        compact_shortlist: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        sig = tuple(
            (
                int(e.capacity),
                bool(e.idx_k_cache is not None),
                bool(e.fp8_kv_cache),
                bool(e.fp8_indexer),
                str(e.kv_cache.dtype) if e.kv_cache is not None else "none",
            )
            for e in entries
        )
        key = (sig, str(hidden_dtype), bool(use_shortlist), bool(compact_shortlist))
        cached = self._compiled_programs.get(key)
        if cached is not None:
            self._compiled_programs.move_to_end(key)
            return cached

        text_model = self.text_model
        leaf_counts = tuple(3 if e.idx_k_cache is not None else 2 for e in entries)
        host: dict[str, Any] = {
            "shadow": [_make_shadow_twin(e) for e in entries],
            "leaf_counts": leaf_counts,
        }

        def draft_step(
            hidden_3d: mx.array,
            token_2d: mx.array,
            *state_in: mx.array,
        ) -> tuple[mx.array, ...]:
            shadow: list[NemoChonkDSACache] = host["shadow"]
            pos = 0
            for twin, n_leaves in zip(shadow, leaf_counts):
                twin.set_state_leaves(state_in[pos : pos + n_leaves])
                pos += n_leaves
            with attention_phase("ar_decode"), compiled_step_body():
                if compact_shortlist and getattr(text_model, "_draft_shortlist_head", None) is not None:
                    next_hidden = text_model.mtp.forward_hidden(
                        hidden_3d,
                        token_2d,
                        text_model.model.embed_tokens,
                        cache=shadow,
                    )
                    cand_ids, cand_logits = text_model._draft_shortlist_head.draft_top_candidates(
                        next_hidden
                    )
                else:
                    logits, next_hidden = text_model.mtp_forward(
                        hidden_3d,
                        token_2d,
                        mtp_cache=shadow,
                        return_hidden=True,
                    )
            state_out: list[mx.array] = []
            for twin in shadow:
                state_out.extend(twin.state_leaves)
            if compact_shortlist and getattr(text_model, "_draft_shortlist_head", None) is not None:
                return (cand_ids, cand_logits, next_hidden, *state_out)
            return (logits, next_hidden, *state_out)

        compiled_fn = mx.compile(draft_step)
        while len(self._compiled_programs) >= _MAX_COMPILED:
            self._compiled_programs.popitem(last=False)
        entry_val = (compiled_fn, host)
        self._compiled_programs[key] = entry_val
        return entry_val

    def step(
        self,
        draft_hidden: mx.array,
        token_id: int,
        mtp_cache: Any,
        *,
        committed: int = 0,
        should_stop: Callable[[], bool] | None = None,
        draft_sampler: Any = None,
        return_distribution: bool = False,
    ) -> tuple[Any, ...] | None:
        """Run one compiled/native MTP draft step; returns ``None`` if ineligible.

        When ``return_distribution=True`` and ``draft_sampler`` is provided with
        ``temperature > 0``, returns ``(logits, next_hidden, distribution, metrics)``
        keeping shortlist candidate IDs/probabilities compact (zero 262K host copy).
        Otherwise returns ``(logits, next_hidden)``.
        """
        if not _is_nemochonk_mtp_cache(mtp_cache):
            return None
        entries: list[NemoChonkDSACache] = list(mtp_cache)
        if any(e.kv_cache is None for e in entries):
            # Let the first call initialize empty MTP KV buffers on stock eager.
            return None

        promoted_or_grew = False
        for e in entries:
            needed = int(e.offset) + 16
            if e._offset_arr is None:
                target_cap = _next_bucket(needed, int(e.capacity))
                e.promote_tensor_offset(target_cap)
                promoted_or_grew = True
            elif int(e.offset) + 1 > int(e.capacity):
                target_cap = _next_bucket(needed, int(e.capacity))
                e.ensure_capacity(target_cap)
                promoted_or_grew = True
        if promoted_or_grew:
            leaves_to_eval = [leaf for e in entries for leaf in e.state_leaves]
            if leaves_to_eval:
                mx.eval(*leaves_to_eval)
            del leaves_to_eval
            _ensure_offset_zero_leaves(entries)

        hidden_3d = (
            draft_hidden[:, -1:, :]
            if draft_hidden.ndim == 3 and int(draft_hidden.shape[1]) != 1
            else (
                draft_hidden.reshape(1, 1, -1)
                if draft_hidden.ndim != 3
                else draft_hidden
            )
        )
        tok_2d = _write_i32_slot(self._scalar_slots, "draft_tok", (1, 1), int(token_id))
        state_in: list[mx.array] = []
        leaf_counts: list[int] = []
        for e in entries:
            e_leaves = e.state_leaves
            state_in.extend(e_leaves)
            leaf_counts.append(len(e_leaves))
            del e_leaves

        shortlist_head = getattr(self.text_model, "_draft_shortlist_head", None)
        use_shortlist = shortlist_head is not None
        want_dist = bool(
            return_distribution
            and draft_sampler is not None
            and float(getattr(draft_sampler, "temperature", 0.0) or 0.0) > 0.0
        )
        compact_shortlist = bool(use_shortlist and want_dist)
        fn, host = self._get_program(
            entries, hidden_3d.dtype, use_shortlist, compact_shortlist=compact_shortlist
        )
        inputs = [hidden_3d, tok_2d, *state_in]
        del state_in

        cap_sig = tuple(
            (int(e.capacity), bool(e.idx_k_cache is not None), bool(e.fp8_kv_cache))
            for e in entries
        )
        family = (
            (len(entries), str(hidden_3d.dtype), bool(use_shortlist), True)
            if compact_shortlist
            else (len(entries), str(hidden_3d.dtype), bool(use_shortlist))
        )
        geometry = (*family, cap_sig)

        windows: list[StateWindow] = []
        in_pos = 2
        out_pos = 3 if compact_shortlist else 2
        for n_leaves in leaf_counts:
            if n_leaves == 3:
                offset_idx = in_pos + 2
                windows.append((in_pos, 1, offset_idx, 1, out_pos))
                windows.append((in_pos + 1, 1, offset_idx, 1, out_pos + 1))
            elif n_leaves == 2:
                offset_idx = in_pos + 1
                windows.append((in_pos, 1, offset_idx, 1, out_pos))
            in_pos += n_leaves
            out_pos += n_leaves

        site = self._site
        can_native = bool(
            site is not None
            and self._native_enabled
            and not site.declined()
        )
        ticket = None
        if can_native and site is not None:
            quiet = site.quiet_start(int(committed), family)
            if site.plan(geometry, quiet=quiet, family=family):
                # Only the cache entry itself holds each state bank besides ``inputs``.
                ticket = site.begin(
                    geometry,
                    inputs,
                    extra_refs=1,
                    quiet=quiet,
                    planned=True,
                    windows=windows or None,
                    kin=family,
                    should_stop=should_stop,
                )

        if ticket is not None and ticket.native:
            outputs = ticket.outputs
            self.native_steps += 1
        else:
            shadow: list[NemoChonkDSACache] = host["shadow"]
            for twin in shadow:
                twin.clear_shadow_leaves()
            try:
                outputs = fn(*inputs)
            except Exception as exc:
                if ticket is not None:
                    ticket.abandon(f"exception:{type(exc).__name__}", repr(exc)[:200])
                raise
            finally:
                for twin in shadow:
                    twin.clear_shadow_leaves()
            self.compiled_steps += 1

        del inputs
        if compact_shortlist:
            cand_ids = outputs[0]
            logits = outputs[1]
            next_hidden = outputs[2]
            state_out = outputs[3:]
        else:
            cand_ids = None
            logits = outputs[0]
            next_hidden = outputs[1]
            state_out = outputs[2:]

        pos = 0
        for e, n_leaves in zip(entries, leaf_counts):
            e.set_state_leaves(state_out[pos : pos + n_leaves])
            e._offset = int(e._offset) + 1
            if e.idx_k_cache is not None:
                e.idx_offset = int(e.idx_offset) + 1
            pos += n_leaves
        del state_out

        if ticket is not None:
            ticket.finish(outputs)
        else:
            mx.async_eval(*outputs)
        del outputs

        counter = getattr(self.rt, "_count", None)
        if callable(counter):
            counter("draft_mtp_calls")

        if not return_distribution:
            return logits, next_hidden

        draft_dist = None
        draft_metrics: dict[str, float] | None = None
        if want_dist:
            from .fast_sampling import (
                sparse_distribution_from_compact_candidates,
                sparse_distribution_from_mlx_logits,
            )

            if compact_shortlist and cand_ids is not None:
                vocab_size = int(
                    getattr(shortlist_head, "vocab_size", 0)
                    or getattr(getattr(self.text_model, "args", None), "vocab_size", 0)
                    or 0
                )
                draft_dist = sparse_distribution_from_compact_candidates(
                    cand_ids, logits, draft_sampler, vocab_size
                )
                if draft_dist is None and vocab_size > 0:
                    # Keep returned logits full-vocab whenever compact sampling declines
                    # (e.g. non-finite logits) so host fallback sees true vocab indices.
                    full_logits = mx.full((1, 1, vocab_size), -1e30, dtype=mx.float32)
                    c_ids_1d = cand_ids.reshape(-1).astype(mx.int32)
                    c_vals_1d = logits.reshape(-1).astype(mx.float32)
                    logits = full_logits.at[0, 0, c_ids_1d].set(c_vals_1d)
                else:
                    # Compute compact top2_margin directly from the already-evaluated shortlist logits.
                    vals_f32 = logits.reshape(-1)
                    if vals_f32.dtype != mx.float32:
                        vals_f32 = vals_f32.astype(mx.float32)
                    if int(vals_f32.shape[0]) >= 2:
                        import numpy as _np

                        mx.eval(vals_f32)
                        arr = _np.asarray(vals_f32, dtype=_np.float32)
                        if _np.isfinite(arr).any():
                            top2 = _np.sort(arr)[-2:]
                            draft_metrics = {"top2_margin": float(top2[-1] - top2[-2])}
            else:
                draft_dist = sparse_distribution_from_mlx_logits(
                    logits[:, -1, :][0], draft_sampler
                )
        return logits, next_hidden, draft_dist, draft_metrics


def for_request(
    rt: Any,
    *,
    site: ReplaySite | None = None,
    native: bool | None = None,
) -> NemoChonkDraftProgram | None:
    """Return a ``NemoChonkDraftProgram`` when ``rt`` serves NemoChonk MTP."""
    if not enabled():
        return None
    if str(getattr(rt, "backend_id", "") or "").strip().lower() != "nemochonk":
        return None
    model = getattr(rt, "model", None)
    text_model = getattr(model, "language_model", model)
    if getattr(text_model, "mtp", None) is None:
        return None
    return NemoChonkDraftProgram(rt, site=site, native=native)
