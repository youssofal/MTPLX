# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiled + native ReplaySite MTP draft step for Mistral 5 Nano (NemoChonk).

NemoChonk uses a 1-layer DSA + Shortcut Latent MoE MTP head backed by
``NemoChonkDSACache`` (``kv_cache``, optional ``idx_k_cache``, ``_offset_arr``)
and native sampling ``top_k=0, min_p=0.005``. Stock ``draft_program.py`` assumes
standard ``KVCache`` + ``top_k > 0`` + ``_text._mtp_core()``, which left Nano
MTP on 100% eager draft (``draft_native_pct = 0.00%``).

This module compiles each 1-token MTP draft step via ``mx.compile`` over the main
model's cache sizes (``graphbank.sparse_rows``) and replays it through a dedicated
``ReplaySite("nemochonk.draft")`` on GPU (falling back cleanly to compiled MLX
on CPU or during cold recording/verification calls).
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import os
from typing import Any, Callable, NamedTuple, Sequence

import mlx.core as mx

from .attention_context import attention_phase
from .compile_state import compiled_step_body
from .engine import runtime as _engine_runtime
from .engine import sites as _engine_sites
from .engine.site import ReplaySite, StateWindow, private_copy
from .graphbank import sparse_rows
from .models.nemochonk import NemoChonkDSACache

SITE_NAME = "nemochonk.draft"
_SITE_ATTR = "_mtplx_native_nemochonk_draft_site"
_ACCEPT_ATTR = "_mtplx_native_nemochonk_accept_site"
_COMPILED_ATTR = "_mtplx_nemochonk_draft_programs"
_MAX_COMPILED = 16
_FALSY = frozenset({"0", "off", "false", "no"})
NATIVE_SAMPLER = (1.0, 1.0, 0.005, 0)  # temperature, top_p, min_p, top_k
# The launcher's family draft inherits temperature/top-p/top-k only.
_PICK64_SAMPLERS = (NATIVE_SAMPLER, (1.0, 1.0, 0.0, 0))


class DeviceProposals(NamedTuple):
    """Evaluated Nano rollout outputs, borrowed until this round's accept."""

    tokens: mx.array
    ids: mx.array
    probs: mx.array


class OpenRollout(NamedTuple):
    """A rollout the GPU is still running, for the verifier that follows it there.

    ``window`` is the check's input: the primary token and every draft.
    ``proposals`` are what acceptance needs. ``read`` gives what ``rollout``
    returns without ``lead``, and waits for it. ``settle`` puts the draft
    history behind the primary once the number of kept drafts before it is
    known; until then the cache is as it was. ``declined`` says why MLX ran
    it, "" for a live program.
    """

    window: mx.array
    proposals: DeviceProposals
    read: Callable[[], tuple[list[int], list[Any] | DeviceProposals, mx.array]]
    settle: Callable[[int], None]
    declined: str


class Behind(NamedTuple):
    """The last check and what it kept: where a rollout starts.

    The values can still be on the GPU. ``rows`` are all its hidden rows
    ``[1, depth + 1, D]``, ``window`` its input tokens ``[1, depth + 1]``,
    ``kept`` how many drafts stand and ``token`` the one drawn behind them.
    """

    rows: mx.array
    window: mx.array
    kept: mx.array
    token: mx.array


def copied_drafts(primary: int, tokens: Sequence[int], vocab_size: int) -> OpenRollout:
    """Drafts taken from the text, as the check and the acceptance expect a rollout's.

    Each token was proposed with certainty: all of its mass on itself, and the other
    63 candidate places on neighbours with none.
    """
    import numpy as np

    drafts = np.array(tokens, dtype=np.int32)
    ids = (drafts[:, None] + np.arange(64, dtype=np.int32)) % vocab_size
    probs = np.zeros(ids.shape, dtype=np.float32)
    probs[:, 0] = 1.0
    proposals = DeviceProposals(mx.array(drafts), mx.array(ids), mx.array(probs))
    window = mx.array(np.array([[primary, *tokens]], dtype=np.int32))
    return OpenRollout(window, proposals, lambda: (list(tokens), proposals, None), lambda kept: None, "")


def native_min_p_probs(logits: mx.array) -> mx.array:
    """Nano's FP32 filter for compiled draft and verify graphs.

    The maximum always passes min_p <= 1, so there is no argmax or ID mask
    to build. Keep the original softmax and reductions, including the FP32
    probability-space cutoff. Invalid rows still reach the mass checks.
    """
    raw = mx.softmax(logits - mx.max(logits, axis=-1, keepdims=True), axis=-1)
    cutoff = mx.max(raw, axis=-1, keepdims=True) * NATIVE_SAMPLER[2]
    kept = mx.where(raw < cutoff, 0.0, raw)
    return kept / mx.maximum(mx.sum(kept, axis=-1, keepdims=True), 1e-30)


@lru_cache(maxsize=1)
def _pick64_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_nc_pick64",
        input_names=["ids", "probs", "cdf", "uniforms"],
        output_names=["token"],
        source="""
            // First positive hit wins. If u rounds up to the end of the
            // CDF, reverse ranks 64..127 select the last positive entry.
            const uint lane = thread_index_in_simdgroup;
            uint rank = 128u;
            bool exact = true;
            for (uint i = lane; i < 64u; i += 32u) {
                // For an unfiltered draft, smaller tails can change NumPy's
                // FP64 sum. Keep the host reference for those rounds.
                const uint bits = as_type<uint>(probs[i]);
                exact &= bits == 0u || (bits >= as_type<uint>(0x1p-29f)
                                     && bits <= as_type<uint>(1.0f));
                if (probs[i] > 0.0f)
                    rank = min(rank, cdf[i] > uniforms[STEP] ? i : 127u - i);
            }
            const uint best = simd_min(rank);
            const bool ok = simd_all(exact) && best < 128u;
            if (lane == 0u) {
                const int pick = ids[best < 64u ? best : (best < 128u ? 127u - best : 0u)];
                // A failed shortlist returns -1. Complementing it directly
                // would mark token zero as validated.
                const int safe = max(pick, 0);
                token[0] = safe;
                token[1] = ok && pick >= 0 ? pick : ~safe;
            }
        """,
    )


def _pick64(
    ids: mx.array, probs: mx.array, uniforms: mx.array, step: int, *, checked: bool = False
) -> mx.array:
    """Optionally return both the embedding ID and a sign-tagged ID for the verifier."""
    # Keep MLX's normalization and prefix sum order even at a CDF boundary.
    cdf = mx.cumsum(probs / mx.maximum(mx.sum(probs), 1e-30), axis=0)
    (token,) = _pick64_kernel()(
        inputs=[ids, probs, cdf, uniforms],
        template=[("STEP", step)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(2,)],
        output_dtypes=[mx.int32],
    )
    return token if checked else token[0]


@lru_cache(maxsize=1)
def _proposal64_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_nc_proposal64",
        input_names=["tokens", "ids", "probs"],
        output_names=["normalized", "selected"],
        source="""
            const uint row = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const uint base = row * 64u + lane;
            // pick64 checked that each FP32 weight is an integer multiple
            // of 2^-52. Sum two 26-bit limbs without losing a bit.
            const ulong pair = ulong(probs[base] * 0x1p52f)
                             + ulong(probs[base + 32u] * 0x1p52f);
            const long total = (long(simd_sum(uint(pair >> 26))) << 26)
                             + simd_sum(uint(pair & 0x3ffffffu));
            const long delta = (1l << 52) - total;
            float picked = 0.0f;
            for (uint i = base; i < base + 64u; i += 32u) {
                float q = probs[i];
                if (q > 0.0f && delta != 0) {
                    // Divide by the near-unit sum as p + p*(1-s)/s. Only
                    // the small correction needs a product. Half-ulp units
                    // also cover values that cross a power of two.
                    const uint bits = as_type<uint>(q);
                    const long sig = long((bits & 0x7fffffu) | 0x800000u) << 1;
                    const long correction = sig * delta;
                    const long step = correction / total;
                    long whole = sig + step;
                    long rem = correction - step * total;
                    if (rem < 0) { --whole; rem += total; }
                    const uint shift = uint(whole >= (1l << 24)) + uint(whole >= (1l << 25));
                    const long m = whole >> shift;
                    const long denom = total << shift;
                    const long twice_rem = (rem + (whole - (m << shift)) * total) << 1;
                    // FP64 has 29 extra bits. Within half an FP64 ulp of the
                    // FP32 midpoint, the first rounding makes this an even tie.
                    const long band = denom >> 29;
                    const bool up = twice_rem > denom + band
                                 || (twice_rem >= denom - band && (m & 1l));
                    const uint exponent = (bits >> 23) + shift - 2u;
                    q = as_type<float>((exponent << 23) + uint(m) + uint(up));
                }
                normalized[i] = q;
                if (ids[i] == tokens[row]) picked += q;
            }
            const float mass = simd_sum(picked);
            if (lane == 0u) selected[row] = mass;
        """,
    )


def proposal64(tokens: mx.array, ids: mx.array, probs: mx.array) -> tuple[mx.array, mx.array]:
    """Normalize and gather q(token) together inside the compiled acceptance graph."""
    if ids.shape != probs.shape or probs.shape != (tokens.size, 64):
        raise ValueError("Expected one 64-candidate proposal row per token")
    normalized, selected = _proposal64_kernel()(
        inputs=[tokens, ids, probs],
        grid=(32 * tokens.size, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[probs.shape, tokens.shape],
        output_dtypes=[mx.float32, mx.float32],
    )
    return normalized, selected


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
    """Rows for the draft history: the main model's few sizes, so both change together.

    Spare rows cost no time, and a chat that crosses into a new size records a program.
    """

    return sparse_rows(max(int(needed), int(current_cap)), reserve=0)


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


def accept_site(rt: Any) -> ReplaySite | None:
    """``ReplaySite("nemochonk.accept")``: the round's last launches."""
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return getattr(rt, _ACCEPT_ATTR, None)
    return _engine_sites.site_for(rt, _ACCEPT_ATTR, "nemochonk.accept", weights=lambda _rt: [], pin_operands=True)


def _reason_counted(site: ReplaySite | None, before: dict[str, int]) -> str:
    """Why ``site`` did not serve a call: the reason it counted since ``before``."""
    counted = site.counters["fallback"] if site is not None else {}
    return next((why for why, n in counted.items() if n > before.get(why, 0)), "compiled")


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
        # The next round's drafts, and the ``(kept, token)`` they start behind.
        self._ahead: tuple[OpenRollout, tuple[int, int]] | None = None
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
        compact_greedy: bool = False,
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
        key = (
            sig,
            str(hidden_dtype),
            bool(use_shortlist),
            bool(compact_shortlist),
            bool(compact_greedy),
        )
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
            shortlist = getattr(text_model, "_draft_shortlist_head", None) if use_shortlist else None
            with attention_phase("ar_decode"), compiled_step_body():
                if compact_greedy:
                    if shortlist is not None:
                        next_hidden = text_model.mtp.forward_hidden(
                            hidden_3d,
                            token_2d,
                            text_model.model.embed_tokens,
                            cache=shadow,
                        )
                        cand_ids, cand_logits = shortlist.draft_top_candidates(next_hidden)
                        c_ids_1d = cand_ids.reshape(-1).astype(mx.int32)
                        c_l = cand_logits.reshape(-1).astype(mx.float32)
                        step_bad = (
                            mx.any(mx.isnan(c_l))
                            | mx.any(c_l == float("inf"))
                            | mx.isneginf(mx.max(c_l))
                        )
                        pick_local = mx.argmax(c_l, axis=-1).astype(mx.int32)
                        tok_scalar = c_ids_1d[pick_local].astype(mx.int32)
                        logits_or_cands = cand_logits
                    else:
                        logits_or_cands, next_hidden = text_model.mtp_forward(
                            hidden_3d,
                            token_2d,
                            mtp_cache=shadow,
                            return_hidden=True,
                        )
                        row_l = logits_or_cands[:, -1, :][0].astype(mx.float32)
                        step_bad = (
                            mx.any(mx.isnan(row_l))
                            | mx.any(row_l == float("inf"))
                            | mx.isneginf(mx.max(row_l))
                        )
                        tok_scalar = mx.argmax(row_l, axis=-1).astype(mx.int32)
                elif compact_shortlist and shortlist is not None:
                    next_hidden = text_model.mtp.forward_hidden(
                        hidden_3d,
                        token_2d,
                        text_model.model.embed_tokens,
                        cache=shadow,
                    )
                    cand_ids, cand_logits = shortlist.draft_top_candidates(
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
            if compact_greedy:
                return (tok_scalar, step_bad, logits_or_cands, next_hidden, *state_out)
            if compact_shortlist and shortlist is not None:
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
        wants_metrics: bool = True,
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
        draft_temp = (
            float(getattr(draft_sampler, "temperature", 0.0) or 0.0)
            if draft_sampler is not None
            else 0.0
        )
        want_dist = bool(return_distribution and draft_sampler is not None and draft_temp > 0.0)
        compact_greedy = bool(return_distribution and draft_sampler is not None and draft_temp <= 0.0)
        compact_shortlist = bool(use_shortlist and want_dist)
        fn, host = self._get_program(
            entries,
            hidden_3d.dtype,
            use_shortlist,
            compact_shortlist=compact_shortlist,
            compact_greedy=compact_greedy,
        )
        inputs = [hidden_3d, tok_2d, *state_in]
        del state_in

        cap_sig = tuple(
            (int(e.capacity), bool(e.idx_k_cache is not None), bool(e.fp8_kv_cache))
            for e in entries
        )
        if compact_greedy:
            family = (len(entries), str(hidden_3d.dtype), bool(use_shortlist), "greedy")
        elif compact_shortlist:
            family = (len(entries), str(hidden_3d.dtype), bool(use_shortlist), True)
        else:
            family = (len(entries), str(hidden_3d.dtype), bool(use_shortlist))
        geometry = (*family, cap_sig)

        windows: list[StateWindow] = []
        in_pos = 2
        out_pos = 4 if compact_greedy else (3 if compact_shortlist else 2)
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
        if compact_greedy:
            tok_scalar = outputs[0]
            step_bad = outputs[1]
            cand_ids = None
            logits = outputs[2]
            next_hidden = outputs[3]
            state_out = outputs[4:]
        elif compact_shortlist:
            tok_scalar = None
            step_bad = None
            cand_ids = outputs[0]
            logits = outputs[1]
            next_hidden = outputs[2]
            state_out = outputs[3:]
        else:
            tok_scalar = None
            step_bad = None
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
        elif compact_greedy and tok_scalar is not None and step_bad is not None:
            mx.eval(tok_scalar, step_bad, *outputs[2:])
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
        if compact_greedy and tok_scalar is not None and step_bad is not None:
            from .sampling import NonFiniteLogitsError, SparseDistribution

            mx.eval(tok_scalar, step_bad)
            vocab_size = int(
                getattr(shortlist_head, "vocab_size", 0)
                or getattr(getattr(self.text_model, "args", None), "vocab_size", 0)
                or (int(logits.shape[-1]) if not use_shortlist else 0)
            )
            if bool(step_bad.item()):
                raise NonFiniteLogitsError(
                    "non-finite logits in nemochonk_draft_program.step",
                    vocab_size=vocab_size,
                )
            tok_int = int(tok_scalar.item())
            draft_dist = SparseDistribution.one_hot(tok_int, vocab_size)
            if wants_metrics and use_shortlist:
                vals_f32 = logits.reshape(-1)
                if vals_f32.dtype != mx.float32:
                    vals_f32 = vals_f32.astype(mx.float32)
                if int(vals_f32.shape[0]) >= 2:
                    import numpy as _np

                    arr = _np.asarray(vals_f32, dtype=_np.float32)
                    if _np.isfinite(arr).any():
                        top2 = _np.sort(arr)[-2:]
                        draft_metrics = {"top2_margin": float(top2[-1] - top2[-2])}
            return logits, next_hidden, draft_dist, draft_metrics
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
                if draft_dist is None:
                    import numpy as _np
                    from .sampling import NonFiniteLogitsError, non_finite_logits_error

                    c_vals_np = _np.asarray(
                        logits.reshape(-1).astype(mx.float32), dtype=_np.float32
                    )
                    if (
                        c_vals_np.size == 0
                        or not _np.isfinite(c_vals_np).any()
                        or _np.isnan(c_vals_np).any()
                        or _np.isposinf(c_vals_np).any()
                    ):
                        raise non_finite_logits_error(
                            c_vals_np, "nemochonk_draft_program.step"
                        )
                    raise NonFiniteLogitsError(
                        "non-finite or empty compact proposal mass in nemochonk_draft_program.step",
                        nan_count=int(_np.isnan(c_vals_np).sum()),
                        inf_count=int(_np.isinf(c_vals_np).sum()),
                        vocab_size=vocab_size or int(c_vals_np.size),
                    )
                elif wants_metrics:
                    # Compute compact top2_margin directly from the already-evaluated shortlist logits
                    # only when an adaptive policy actually requests draft metrics.
                    vals_f32 = logits.reshape(-1)
                    if vals_f32.dtype != mx.float32:
                        vals_f32 = vals_f32.astype(mx.float32)
                    if int(vals_f32.shape[0]) >= 2:
                        import numpy as _np

                        arr = _np.asarray(vals_f32, dtype=_np.float32)
                        if _np.isfinite(arr).any():
                            top2 = _np.sort(arr)[-2:]
                            draft_metrics = {"top2_margin": float(top2[-1] - top2[-2])}
            else:
                draft_dist = sparse_distribution_from_mlx_logits(
                    logits[:, -1, :][0], draft_sampler
                )
        return logits, next_hidden, draft_dist, draft_metrics

    def _get_rollout_program(
        self,
        entries: list[NemoChonkDSACache],
        hidden_dtype: mx.Dtype,
        depth: int,
        use_shortlist: bool,
        *,
        sampled: bool,
        sampler_sig: tuple[float, float, float, int],
        vocab_size: int,
    ) -> tuple[Callable[..., tuple[mx.array, ...]], dict[str, Any]]:
        cap_sig = tuple(
            (int(e.capacity), bool(e.idx_k_cache is not None), bool(e.fp8_kv_cache))
            for e in entries
        )
        key = (
            "rollout",
            int(depth),
            cap_sig,
            str(hidden_dtype),
            bool(use_shortlist),
            bool(sampled),
            sampler_sig if sampled else (),
            int(vocab_size),
        )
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
        temp, top_p, min_p, top_k = sampler_sig
        shortlist_r = min(64, max(1, int(vocab_size)))

        def draft_rollout(
            rows_3d: mx.array,
            checked: mx.array,
            kept: mx.array,
            primary: mx.array,
            *rest: mx.array,
        ) -> tuple[mx.array, ...]:
            if sampled:
                u_arr = rest[0]
                state_in = rest[1:]
            else:
                u_arr = None
                state_in = rest
            shadow: list[NemoChonkDSACache] = host["shadow"]
            pos = 0
            for twin, n_leaves in zip(shadow, leaf_counts):
                twin.set_state_leaves(state_in[pos : pos + n_leaves])
                pos += n_leaves

            if sampled:
                from .block_draft.serve_loop import (
                    _mlx_sample_full_vocab_row,
                    _nemochonk_sampling_fns,
                )

                apply_fn, _ = _nemochonk_sampling_fns()

            cur_h = mx.take(rows_3d, kept, axis=1)[:, None, :]
            cur_tok = primary.reshape(1, 1)
            tok_out_list: list[mx.array] = []
            fed: list[mx.array] = [cur_tok]
            cids_list: list[mx.array] = []
            cprobs_list: list[mx.array] = []
            bad_list: list[mx.array] = []
            shortlist = getattr(text_model, "_draft_shortlist_head", None) if use_shortlist else None

            with attention_phase("ar_decode"), compiled_step_body():
                # The rows the last check kept enter the draft layer's history
                # with the main model's hidden state. Every row is written and
                # the position then set behind the kept ones, so one program
                # serves any count: the drafts below overwrite the rest.
                starts = [twin._offset_arr for twin in shadow]
                text_model.mtp.forward_hidden(
                    rows_3d[:, :-1], checked[:, 1:], text_model.model.embed_tokens, cache=shadow
                )
                for twin, start in zip(shadow, starts):
                    twin._offset_arr = start + kept
                for step_i in range(int(depth)):
                    if shortlist is not None:
                        next_h = text_model.mtp.forward_hidden(
                            cur_h,
                            cur_tok,
                            text_model.model.embed_tokens,
                            cache=shadow,
                        )
                        c_ids, c_logits = shortlist.draft_top_candidates(next_h)
                        c_ids_1d = c_ids.reshape(-1).astype(mx.int32)
                        c_logits_1d = c_logits.reshape(-1).astype(mx.float32)
                    else:
                        step_logits, next_h = text_model.mtp_forward(
                            cur_h,
                            cur_tok,
                            mtp_cache=shadow,
                            return_hidden=True,
                        )
                        row_l = step_logits.reshape(-1).astype(mx.float32)
                        if sampled:
                            if vocab_size <= shortlist_r:
                                c_ids_1d = mx.arange(vocab_size, dtype=mx.int32)
                                c_logits_1d = row_l
                            else:
                                c_ids_1d = mx.argpartition(
                                    -row_l, kth=shortlist_r - 1
                                )[:shortlist_r].astype(mx.int32)
                                c_logits_1d = row_l[c_ids_1d]
                        else:
                            c_ids_1d = None
                            c_logits_1d = row_l

                    checked_tok = None
                    if sampled:
                        assert u_arr is not None and c_ids_1d is not None
                        if sampler_sig == NATIVE_SAMPLER:
                            probs_1d = native_min_p_probs(c_logits_1d[None, :])[0]
                        else:
                            probs_1d = apply_fn(
                                c_logits_1d[None, :],
                                temperature=temp,
                                top_p=top_p,
                                min_p=min_p,
                                top_k=top_k,
                            )[0]
                        if (
                            sampler_sig in _PICK64_SAMPLERS
                            and probs_1d.size == 64
                            and mx.default_device() == mx.gpu
                        ):
                            pick = _pick64(c_ids_1d, probs_1d, u_arr, step_i, checked=True)
                            tok_i, checked_tok = pick[0], pick[1]
                        else:
                            pick_local = _mlx_sample_full_vocab_row(probs_1d, u_arr[step_i])
                            tok_i = c_ids_1d[pick_local].astype(mx.int32)
                        cids_list.append(c_ids_1d)
                        cprobs_list.append(probs_1d)
                    else:
                        step_bad = (
                            mx.any(mx.isnan(c_logits_1d))
                            | mx.any(c_logits_1d == float("inf"))
                            | mx.isneginf(mx.max(c_logits_1d))
                        )
                        bad_list.append(step_bad)
                        if c_ids_1d is not None:
                            pick_local = mx.argmax(c_logits_1d, axis=-1).astype(mx.int32)
                            tok_i = c_ids_1d[pick_local].astype(mx.int32)
                        else:
                            tok_i = mx.argmax(c_logits_1d, axis=-1).astype(mx.int32)

                    tok_out_list.append(tok_i if checked_tok is None else checked_tok)
                    cur_h = next_h[:, -1:, :]
                    cur_tok = tok_i.reshape(1, 1)
                    fed.append(cur_tok)

            state_out: list[mx.array] = []
            for twin, start in zip(shadow, starts):
                # Only the primary's own row stands on the main model's hidden
                # state; the next rollout writes over the drafts' rows.
                twin._offset_arr = start + kept + 1
                state_out.extend(twin.state_leaves)
            toks_1d = mx.stack(tok_out_list, axis=0)
            window = mx.concatenate(fed, axis=1)
            if sampled:
                cids_2d = mx.stack(cids_list, axis=0)
                cprobs_2d = mx.stack(cprobs_list, axis=0)
                return (toks_1d, cids_2d, cprobs_2d, cur_h, window, *state_out)
            bad_1d = mx.stack(bad_list, axis=0)
            return (toks_1d, bad_1d, cur_h, window, *state_out)

        compiled_fn = mx.compile(draft_rollout)
        while len(self._compiled_programs) >= _MAX_COMPILED:
            self._compiled_programs.popitem(last=False)
        entry_val = (compiled_fn, host)
        self._compiled_programs[key] = entry_val
        return entry_val

    def rollout(
        self,
        draft_hidden: mx.array,
        primary_token: int,
        mtp_cache: Any,
        depth: int,
        *,
        committed: int = 0,
        should_stop: Callable[[], bool] | None = None,
        draft_sampler: Any = None,
        uniforms: Sequence[float] | None = None,
        return_distributions: bool = False,
        device_proposals: bool = False,
        lead: bool = False,
        resume: tuple[mx.array, Sequence[int]] | Behind | None = None,
    ) -> tuple[list[int], list[Any] | DeviceProposals, mx.array] | OpenRollout | None:
        """Run all ``depth`` MTP draft steps inside ONE compiled/native CB.

        Eliminates intermediate host syncs between draft steps 0..depth-1 while
        keeping 2/2 mutable DSA KV/index cache banks updated in place via
        ``StateWindow(..., rows=depth, ...)`` and returning exact Class B compact
        proposals for the verifier. Only the native verifier can consume raw
        device rows. All other callers retain the SparseDistribution contract.

        With ``lead`` a sampled rollout returns an :class:`OpenRollout`. A live
        program returns it as soon as its launches are committed, and the
        check is encoded while it runs.

        ``resume`` is ``(rows, tokens)`` of the last check, ``depth + 1`` hidden
        rows and the tokens it kept: the rollout adds them to the draft history
        itself and starts from the row behind them, so ``draft_hidden`` is not
        read. Without it the history already holds every kept token. A
        :class:`Behind` is the same with values the host has not seen; the
        caller settles the open rollout when it has.
        """
        n_depth = int(depth)
        if n_depth < 1 or not _is_nemochonk_mtp_cache(mtp_cache):
            return None
        entries: list[NemoChonkDSACache] = list(mtp_cache)
        if any(e.kv_cache is None for e in entries):
            return None
        engine = getattr(self._site, "_engine", None)
        if getattr(engine, "leads", None):
            engine.finish_leads(self._site)  # an ended request can leave its last one open

        unseen = isinstance(resume, Behind)
        promoted_or_grew = False
        for e in entries:
            needed = int(e.offset) + max(16, 2 * n_depth + 4)
            if unseen and (e._offset_arr is None or int(e.offset) + 2 * n_depth > int(e.capacity)):
                return None
            if e._offset_arr is None:
                target_cap = _next_bucket(needed, int(e.capacity))
                e.promote_tensor_offset(target_cap)
                promoted_or_grew = True
            elif int(e.offset) + 2 * n_depth > int(e.capacity):
                target_cap = _next_bucket(needed, int(e.capacity))
                e.ensure_capacity(target_cap)
                promoted_or_grew = True
        if promoted_or_grew:
            leaves_to_eval = [leaf for e in entries for leaf in e.state_leaves]
            if leaves_to_eval:
                mx.eval(*leaves_to_eval)
            del leaves_to_eval
            _ensure_offset_zero_leaves(entries)

        kept: Sequence[int] = ()
        if unseen:
            start = resume
        else:
            if resume is None:
                row = draft_hidden.reshape(1, -1, draft_hidden.shape[-1])[:, -1:, :]
                rows_3d = mx.concatenate([row] + [mx.zeros_like(row)] * n_depth, axis=1)
            else:
                rows_3d, kept = resume
            start = Behind(
                rows_3d,
                mx.array([[0, *kept, *[0] * (n_depth - len(kept))]], dtype=mx.int32),
                mx.array(len(kept), dtype=mx.int32),
                _write_i32_slot(self._scalar_slots, "rollout_tok", (), int(primary_token)),
            )
        state_in: list[mx.array] = []
        leaf_counts: list[int] = []
        for e in entries:
            e_leaves = e.state_leaves
            state_in.extend(e_leaves)
            leaf_counts.append(len(e_leaves))
            del e_leaves

        shortlist_head = getattr(self.text_model, "_draft_shortlist_head", None)
        use_shortlist = shortlist_head is not None
        vocab_size = int(
            getattr(shortlist_head, "vocab_size", 0)
            or getattr(getattr(self.text_model, "args", None), "vocab_size", 0)
            or (
                int(self.text_model.lm_head.weight.shape[0])
                if hasattr(getattr(self.text_model, "lm_head", None), "weight")
                else 0
            )
        )
        if vocab_size <= 0:
            return None

        draft_temp = float(getattr(draft_sampler, "temperature", 0.0) or 0.0) if draft_sampler is not None else 0.0
        sampled = draft_temp > 0.0
        if sampled:
            if uniforms is None or len(uniforms) < n_depth:
                return None
            sampler_sig = (
                round(draft_temp, 6),
                round(float(getattr(draft_sampler, "top_p", 1.0) or 1.0), 6),
                round(float(getattr(draft_sampler, "min_p", 0.0) or 0.0), 6),
                int(getattr(draft_sampler, "top_k", 0) or 0),
            )
            u_arr = mx.array([float(uniforms[i]) for i in range(n_depth)], dtype=mx.float32)
            inputs = [*start, u_arr, *state_in]
            in_pos = 5
            out_pos = 5
        else:
            sampler_sig = (0.0, 1.0, 0.0, 0)
            inputs = [*start, *state_in]
            in_pos = 4
            out_pos = 4
        del state_in

        fn, host = self._get_rollout_program(
            entries,
            start.rows.dtype,
            n_depth,
            use_shortlist,
            sampled=sampled,
            sampler_sig=sampler_sig,
            vocab_size=vocab_size,
        )

        cap_sig = tuple(
            (int(e.capacity), bool(e.idx_k_cache is not None), bool(e.fp8_kv_cache))
            for e in entries
        )
        family = (
            "rollout",
            n_depth,
            len(entries),
            str(start.rows.dtype),
            bool(use_shortlist),
            bool(sampled),
            sampler_sig if sampled else (),
        )
        geometry = (*family, cap_sig)

        windows: list[StateWindow] = []
        cur_in = in_pos
        cur_out = out_pos
        for n_leaves in leaf_counts:
            if n_leaves == 3:
                offset_idx = cur_in + 2
                windows.append((cur_in, 1, offset_idx, 2 * n_depth, cur_out))
                windows.append((cur_in + 1, 1, offset_idx, 2 * n_depth, cur_out + 1))
            elif n_leaves == 2:
                offset_idx = cur_in + 1
                windows.append((cur_in, 1, offset_idx, 2 * n_depth, cur_out))
            cur_in += n_leaves
            cur_out += n_leaves

        site = self._site if self._native_enabled else None
        ticket = None
        before = dict(site.counters["fallback"]) if site is not None else {}
        if site is not None and not site.declined():
            quiet = site.quiet_start(int(committed), family)
            if site.plan(geometry, quiet=quiet, family=family):
                ticket = site.begin(
                    geometry,
                    inputs,
                    extra_refs=1,
                    quiet=quiet,
                    planned=True,
                    windows=windows or None,
                    kin=family,
                    should_stop=should_stop,
                    lead=lead,
                    own_copies=True,
                )

        declined = "" if ticket is not None and ticket.native else _reason_counted(site, before)
        if not declined:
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
        toks_1d = outputs[0]
        cids_2d, cprobs_2d = (outputs[1], outputs[2]) if sampled else (None, None)
        bad_1d = None if sampled else outputs[1]
        state_out = list(outputs[5 if sampled else 4 :])
        last_hidden, window = outputs[3 if sampled else 2], outputs[4 if sampled else 3]

        def settle(n_kept: int) -> None:
            for e, n_leaves in zip(entries, leaf_counts):
                e.set_state_leaves(state_out[:n_leaves])
                del state_out[:n_leaves]
                e._offset = int(e._offset) + n_kept + 1
                if e.idx_k_cache is not None:
                    e.idx_offset = int(e.idx_offset) + n_kept + 1

        if not unseen:
            settle(len(kept))

        if ticket is not None:
            ticket.finish(outputs)
        else:
            mx.eval(*outputs)
        del outputs

        counter = getattr(self.rt, "_count", None)
        if callable(counter):
            for _ in range(n_depth):
                counter("draft_mtp_calls")

        def read() -> tuple[list[int], list[Any] | DeviceProposals, mx.array]:
            return NemoChonkDraftProgram._read_rollout(
                toks_1d, cids_2d, cprobs_2d, bad_1d, last_hidden, vocab_size,
                return_distributions=return_distributions,
                device_proposals=device_proposals and sampler_sig in _PICK64_SAMPLERS,
            )

        if unseen or (lead and sampled):
            return OpenRollout(window, DeviceProposals(toks_1d, cids_2d, cprobs_2d), read, settle, declined)
        return read()

    @staticmethod
    def _read_rollout(
        toks_1d: mx.array,
        cids_2d: mx.array | None,
        cprobs_2d: mx.array | None,
        bad_1d: mx.array | None,
        last_hidden: mx.array,
        vocab_size: int,
        *,
        return_distributions: bool,
        device_proposals: bool,
    ) -> tuple[list[int], list[Any] | DeviceProposals, mx.array]:
        """The drafts and what each was drawn from, checked."""
        toks_list = toks_1d.tolist()
        n_depth = len(toks_list)
        sampled = cids_2d is not None
        if (
            device_proposals
            and return_distributions
            and mx.default_device() == mx.gpu
            and cids_2d is not None
            and cprobs_2d is not None
            and cprobs_2d.shape == (n_depth, 64)
            and min(toks_list) >= 0
        ):
            return toks_list, DeviceProposals(toks_1d, cids_2d, cprobs_2d), last_hidden

        import numpy as _np
        from .sampling import (
            NonFiniteLogitsError,
            SparseDistribution,
            non_finite_logits_error,
        )

        dists: list[Any] = []
        if sampled and cids_2d is not None and cprobs_2d is not None:
            cids_np = _np.asarray(cids_2d, dtype=_np.int64)
            cprobs_np = _np.asarray(cprobs_2d, dtype=_np.float64)
            for i in range(n_depth):
                if toks_list[i] < 0:  # pick64 requested the original FP64 path.
                    toks_list[i] = ~toks_list[i]
                row_ids = cids_np[i]
                row_p = cprobs_np[i]
                if not _np.all(_np.isfinite(row_p)):
                    raise non_finite_logits_error(
                        row_p, f"nemochonk_draft_program.rollout[step={i}]"
                    )
                pos_mask = row_p > 0.0
                if not _np.any(pos_mask):
                    raise NonFiniteLogitsError(
                        f"non-finite or empty compact proposal mass in nemochonk_draft_program.rollout[step={i}]",
                        nan_count=int(_np.isnan(row_p).sum()),
                        inf_count=int(_np.isinf(row_p).sum()),
                        vocab_size=vocab_size,
                    )
                if return_distributions:
                    # SparseDistribution already checks and normalizes the sum.
                    dists.append(
                        SparseDistribution(
                            token_ids=row_ids[pos_mask],
                            probs=row_p[pos_mask],
                            vocab_size=vocab_size,
                        )
                    )
            if not return_distributions:
                dists = [None] * n_depth
        else:
            if bad_1d is not None:
                bad_np = _np.asarray(bad_1d, dtype=_np.bool_)
                if bool(_np.any(bad_np)):
                    bad_step = int(_np.flatnonzero(bad_np)[0])
                    raise NonFiniteLogitsError(
                        f"non-finite logits in nemochonk_draft_program.rollout[step={bad_step}]",
                        vocab_size=vocab_size,
                    )
            if return_distributions:
                for tok_v in toks_list:
                    dists.append(
                        SparseDistribution(
                            token_ids=_np.array([tok_v], dtype=_np.int64),
                            probs=_np.array([1.0], dtype=_np.float64),
                            vocab_size=vocab_size,
                        )
                    )
            else:
                dists = [None] * n_depth
        return toks_list, dists, last_hidden


    def accept(
        self,
        compiled: Callable[..., tuple[mx.array, ...]],
        logits: mx.array,
        rows: mx.array,
        drafts: OpenRollout,
        uniforms: Sequence[float],
        cache: Sequence[Any],
        *,
        committed: int,
        should_stop: Callable[[], bool] | None = None,
        ahead: Callable[..., OpenRollout | None] | None = None,
    ) -> tuple[tuple[mx.array, ...], float, str]:
        """Acceptance and the residual or bonus draw behind the check, as a replay.

        ``logits`` and the hidden ``rows`` are the check's. Returns
        ``compiled``'s five results, the GPU seconds of the drafts, and why
        MLX ran the acceptance ("" for a live program).
        ``uniforms`` holds one draw per draft and the last draw. The recurrent
        layers of ``cache`` are rewound to the kept rows on the way.

        ``ahead(resume=...)`` is ``rollout`` for the next round. It starts from
        this acceptance while that is still on the GPU, so the GPU drafts
        while the host reads this round, and ``claim`` hands the drafts over.
        """
        rewinds = [entry for entry in cache if getattr(entry, "rewinds_natively", False)]
        inputs = [logits, *drafts.proposals, mx.array(list(uniforms), dtype=mx.float32)]
        for entry in rewinds:
            inputs += [entry.ssm_snapshots, entry.conv_history]
        key = (tuple(logits.shape), str(logits.dtype), len(rewinds))
        site, ticket = accept_site(self.rt) if self._native_enabled else None, None
        before = dict(site.counters["fallback"]) if site is not None else {}
        if site is not None and not site.declined():
            quiet = site.quiet_start(int(committed), "accept")
            if site.plan(key, quiet=quiet, family="accept"):
                ticket = site.begin(
                    key, inputs, quiet=quiet, planned=True, kin="accept", should_stop=should_stop, lead=True
                )
        native = ticket is not None and ticket.native
        declined = "" if native else _reason_counted(site, before)
        outputs = ticket.outputs if native else compiled(*inputs)
        if ticket is not None:
            ticket.finish(outputs)
        else:
            mx.eval(*outputs)
        engine = getattr(self._site, "_engine", None)
        rollout, drafted_s = None, 0.0
        if engine is not None:
            drafted_s = engine.finish_leads(self._site)
            if native and ahead is not None:
                rollout = ahead(resume=Behind(rows, drafts.window, outputs[0], outputs[1]))
            engine.finish_leads(site if native else None)
        kept, token = int(outputs[0].item()), int(outputs[1].item())
        if rollout is not None:
            self._ahead = (rollout, (kept, token))
        for i, entry in enumerate(rewinds):
            entry.rewound = (entry.ssm_snapshots, kept + 1, *outputs[5 + 2 * i : 7 + 2 * i])
        return tuple(outputs[:5]), drafted_s, declined

    def claim(self, kept: int, token: int) -> OpenRollout | None:
        """The drafts ``accept`` started, if they began where this round does."""
        rollout, start = self._ahead or (None, None)
        if start != (kept, token):
            self.drop()
            return None
        self._ahead = None
        rollout.settle(kept)
        return rollout

    def skip(self) -> None:
        """Leave them: this round checks something else, and that follows them on the GPU."""
        self._ahead = None

    def drop(self) -> None:
        """Forget them. They wrote only rows behind the end of the draft history."""
        if self._ahead is not None:
            self._ahead = None
            self._site._engine.finish_leads()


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
