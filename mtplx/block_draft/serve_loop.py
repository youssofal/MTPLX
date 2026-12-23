"""Production block-drafter serving loop for MTPLX.

Provides:
- ``resolve_block_drafter_path``: auto-discovery via ``MTPLX_BLOCK_DRAFTER`` or
  ``<model_path>/block_drafter/``.
- ``load_or_cached_block_drafter``: target-validated, Q4-default cached loader
  returning a :class:`FastBlockDrafterRuntime`.
- ``BlockDraftTargetAdapter``: unified prefill + compiled/native multi-width
  target verify with tap extraction for both widened hyper-connection hybrids
  (``hc_count > 1``) and dense/MoE hybrid trunks (``hc_count == 1``), with full
  vision splice / M-RoPE ``rope_delta`` support and zero-leak S-Mode wiring.
- ``generate_block_draft``: production generation entry point returning tokens
  and full per-round latency / acceptance / native-replay telemetry.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import logging
import os
import sys
import time
import weakref
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..attention_context import (
    attention_phase,
    compiled_dispatch,
    exact_verify,
    exact_verify_required,
    model_forward_kind,
    row_stable_verify,
    row_stable_verify_required,
)
from ..cache_state import snapshot_untrimmable_cache_lazy
from ..compile_state import compiled_step_body
from ..decode_timing import decode_rate
from ..engine import runtime as _engine_runtime
from ..engine import sites as _engine_sites
from ..engine import sites_qwen4 as _sites_qwen4
from ..engine.site import ReplaySite, StateWindow, Ticket, load_early, private_copy
from ..fast_sampling import (
    GREEDY_STEP_READ_PLAN,
    apply_penalties_mlx,
    sparse_distributions_from_step_read,
    step_read,
    step_read_plan,
)
from ..gdn_capture import commit_captured_prefix, forward_with_gdn_capture
from ..graphbank import (
    TensorOffsetKVCache,
    TensorOffsetQSACache,
    promote_kv_cache_offsets,
)
from .. import progress_heartbeat
from ..rope_origin import as_rope_delta, stamp_rope_delta
from ..sampling import (
    NonFiniteLogitsError,
    SamplerConfig,
    SparseDistribution,
    acceptance_probability,
    client_controls,
    distribution_from_logits,
    non_finite_logits_error,
    residual_distribution,
    sample_from_distribution,
)
from ..thinking_guard import ThinkingGuard, ThinkingGuardConfig
from .chain import (
    ChainOutcome,
    Sampler,
    accept_chain,
    batched_stochastic_accept,
    batched_stochastic_accept_from_step_read,
    batched_target_distributions,
    draft_chain,
    target_rows,
)
from .depth import (
    AcceptanceEmaWidthSelector,
    CausalDepthController,
    DEFAULT_BASE_M4_MS,
    DEFAULT_PER_ROW_MS,
    _parse_depth_candidates_env,
    adaptive_width_enabled,
    causal_depth_controller_enabled,
    default_depth_candidates,
    depth_policy_summary,
    get_shared_depth_stats,
    raw_explicit_draft_width,
    resolve_explicit_draft_width,
)
from .model import TargetHead, load_block_drafter
from .probe import reduce_widened_tap
from .quantize import (
    drafter_parameter_bytes,
    drafter_quantization_info,
    quantize_block_drafter,
    resolve_hadamard_h32,
    resolve_quant_bits,
    resolve_quant_group_size,
)
from .runtime import (
    FastBlockDrafterRuntime,
    FastLayoutCache,
    _write_i32_slot,
    begin_site_with_overlap as _begin_site_with_overlap_impl,
)
from .spec import ProposalHead
from .tree import (
    DraftTree,
    find_prompt_lookup_continuation,
    resolve_tree_budget,
    resolve_tree_max_depth,
    retained_path_mask_u32,
    tree_lookup_enabled,
    tree_mode_enabled,
    verify_tree_greedy,
    verify_tree_stochastic,
)

BLOCK_DRAFTER_ENV = "MTPLX_BLOCK_DRAFTER"
DEFAULT_BLOCK_DRAFTER_SUBDIR = "block_drafter"
VERIFY_SITE = "block_draft.verify"
ROUND_SITE = "block_draft.round"
ROUND_SPLIT_ENV = "MTPLX_BLOCK_DRAFT_ROUND_SPLIT"
DEFAULT_ROUND_SPLIT = 128
VERIFY_NATIVE_SWITCH = "MTPLX_BLOCK_DRAFTER_VERIFY_NATIVE"
VERIFY_COMPILED_SWITCH = "MTPLX_BLOCK_DRAFTER_VERIFY_COMPILED"
PREFILL_CHUNK = 2048

_DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none", "disabled"})
_AUTO_VALUES = frozenset({"", "1", "on", "true", "yes", "auto"})
_CACHE_ATTR = "_mtplx_block_drafter_cache"
_VERIFY_SITE_ATTR = "_mtplx_block_draft_verify_site"
_ROUND_SITE_ATTR = "_mtplx_block_draft_round_sites"
_COMPILED_CACHE_ATTR = "_mtplx_block_draft_compiled_programs"
_ROUND_PROGRAMS_ATTR = "_mtplx_block_draft_round_programs"
_MAX_COMPILED_PROGRAMS = 8
_MAX_ROUND_PROGRAMS = 16
_DRAFT_LM_HEAD_Q4_ATTR = "_mtplx_block_draft_lm_head_q4"
_COMPACT_HEAD_ENV = "MTPLX_BLOCK_DRAFTER_COMPACT_HEAD"
_DRAFT_HEAD_BITS_ENV = "MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS"
_FUSED_ROUND_ENV = "MTPLX_BLOCK_DRAFTER_FUSED_ROUND"
_OVERLAP_SUBMIT_ENV = "MTPLX_BLOCK_DRAFT_SUBMIT_OVERLAP"
_CAPTURE_SKIP_ENV = "MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP"
_CAPTURE_WINDOW_ENV = "MTPLX_BLOCK_DRAFTER_CAPTURE_WINDOW"
_BATCHED_ACCEPT_ENV = "MTPLX_BLOCK_DRAFTER_BATCHED_ACCEPT"
_FUSED_SAMPLED_ACCEPT_ENV = "MTPLX_BLOCK_DRAFT_FUSED_SAMPLED_ACCEPT"
_TAP_UNPAD_ENV = "MTPLX_BLOCK_DRAFT_TAP_UNPAD"
_TAP_MODE_ENV = "MTPLX_BLOCK_DRAFTER_TAP_MODE"
_AUTO_COMPACT_MIN_VOCAB = 65536
_QSA_CAPACITY_BUCKET = 2048
_GDN_ROW_NAMES = ("qkv", "q", "k", "v", "a", "b")
_PLE_ROW_NAMES = ("ple_hidden", "ple_ids")
_MAX_PACING_DELAY_MS = 250.0
_PACING_SLEEP_SLICE_S = 0.025

BLOCK_DRAFT_RING_AUX_KEY = "block_draft_ring"
BLOCK_DRAFT_RING_MAX_PERSIST_ROWS = 2048
BLOCK_DRAFT_RING_MAX_PERSIST_BYTES = 32 * 1024 * 1024


def _resolve_pacing_delay_fn() -> Callable[[], float] | None:
    """Resolve optional ``mtplx.overdrive.active_pacing_delay_ms`` helper safely."""
    try:
        from .. import overdrive as overdrive_mod
    except Exception:
        return None
    fn = getattr(overdrive_mod, "active_pacing_delay_ms", None)
    return fn if callable(fn) else None


def _sleep_pacing_delay(
    delay_ms: float,
    abort_check: Callable[[], bool] | None,
) -> bool:
    """Sleep up to ``min(delay_ms, 250.0)`` ms interruptibly; True if aborted."""
    if not (delay_ms > 0.0):
        return False
    remaining_s = min(float(delay_ms), _MAX_PACING_DELAY_MS) / 1000.0
    if abort_check is None:
        time.sleep(remaining_s)
        return False
    while remaining_s > 1e-9:
        if abort_check():
            return True
        step = remaining_s if remaining_s <= _PACING_SLEEP_SLICE_S else _PACING_SLEEP_SLICE_S
        time.sleep(step)
        remaining_s -= step
    return bool(abort_check())


class _BlockDraftAborted(Exception):
    """Internal control-flow signal when ``abort_check()`` fires during prefill."""


_Q4_DRAFT_HEAD_OWNED_BYTES_ATTR = "_mtplx_q4_draft_head_owned_bytes"
_Q4_DRAFT_HEAD_SHORTLIST_ATTR = "_mtplx_shortlist_head"


class _QuantizedDraftTargetHead(TargetHead):
    """TargetHead borrowing a full-vocab 4-bit draft-only LM head copy.

    Target verify keeps the untouched original LM head; only drafter proposal
    scoring uses the faster full-vocab 4-bit projection (preserving 100%
    target vocabulary coverage, optional H32 input rotation, exact BF16
    shortlist reranking when attached, and Class A/B lossless target exactness).
    """

    def __init__(
        self,
        text_model: Any,
        draft_lm_head: Any,
        *,
        shortlist_head: Any | None = None,
    ) -> None:
        super().__init__(text_model)
        self._draft_lm_head = draft_lm_head
        self._shortlist_head = shortlist_head

    def logits(self, rows: mx.array) -> mx.array:
        head = self._draft_lm_head
        target_dt = self._head_stream_dtype(head, rows.dtype)
        rows_in = rows if rows.dtype == target_dt else rows.astype(target_dt)
        has_h32 = hasattr(head, "hadamard_in_signs")
        if has_h32:
            from ..quant_hadamard import fwht_block

            rows_proj = fwht_block(
                rows_in,
                int(getattr(head, "block_size", 32) or 32),
                head["hadamard_in_signs"],
                sign_mode=str(getattr(head, "sign_mode", "sandwich")),
                use_metal=bool(getattr(head, "use_metal", True)),
            )
            if rows_proj.dtype != target_dt:
                rows_proj = rows_proj.astype(target_dt)
        else:
            rows_proj = rows_in
        if (
            getattr(head, "bits", 0) == 4
            and hasattr(head, "weight")
            and hasattr(head, "scales")
            and hasattr(head, "biases")
        ):
            from ..kernels.nax_verify_qmm import (
                ENV_NAX_MIN_ROWS,
                nax_q4_matmul,
                nax_q4_supported,
            )

            gs = int(getattr(head, "group_size", 64) or 64)
            eff_min_rows = 5 if os.environ.get(ENV_NAX_MIN_ROWS) is None else None
            if nax_q4_supported(
                rows_proj,
                head.weight,
                head.scales,
                head.biases,
                group_size=gs,
                bits=4,
                mode=str(getattr(head, "mode", "affine") or "affine"),
                min_rows=eff_min_rows,
            ):
                out = nax_q4_matmul(
                    rows_proj, head.weight, head.scales, head.biases, group_size=gs
                )
                if has_h32 and "bias" in head:
                    out = out + head["bias"]
                return out
        if has_h32:
            out = mx.quantized_matmul(
                rows_proj,
                head["weight"],
                scales=head["scales"],
                biases=head.get("biases"),
                transpose=True,
                group_size=int(getattr(head, "group_size", 64) or 64),
                bits=int(getattr(head, "bits", 4) or 4),
                mode=str(getattr(head, "mode", "affine") or "affine"),
            )
            if "bias" in head:
                out = out + head["bias"]
            return out
        return head(rows_in)

    def _screen_block(self, rows: mx.array, count: int) -> tuple[mx.array, mx.array] | None:
        """Share a single Q4 vocabulary sweep across a block of proposals."""
        if count > 64:
            return None
        from ..kernels import metal_topk_logprobs as topk
        from ..kernels.nax_verify_qmm import ENV_NAX_MIN_ROWS, nax_q4_matmul, nax_q4_supported
        from ..models.nemochonk import DraftShortlistLMHead, _gather_exact_lm_head_rows

        head = self._shortlist_head
        if not isinstance(head, DraftShortlistLMHead) or head.bits != 4:
            return None
        weights = (head.shortlist_weight, head.shortlist_scales, head.shortlist_biases)
        if not nax_q4_supported(
            rows,
            *weights,
            group_size=head.group_size,
            min_rows=5 if os.environ.get(ENV_NAX_MIN_ROWS) is None else None,
        ):
            return None
        # Keep H32 activations and gathered weights in the same basis. The
        # matrix result only selects candidates, even on a shared Q4 head.
        x = head._rotate_input(rows)
        coarse = nax_q4_matmul(x, *weights, group_size=head.group_size)
        if not topk.supported(coarse, count) or not topk.probe_supported():
            return None
        ids, _, _ = topk.fused_topk_logprobs_with_logits(coarse, count)
        target = head._target_lm_head
        exact_rows = _gather_exact_lm_head_rows(target, ids, keep_rotated=head._rotated)
        scores = mx.sum(x.astype(mx.float32)[:, None, :] * exact_rows, axis=-1)
        bias = getattr(target, "bias", None)
        if bias is not None:
            scores = scores + bias[ids].astype(mx.float32)
        return ids, scores

    def topk_candidates(self, rows: mx.array, k: int) -> tuple[mx.array, mx.array]:
        """Exact top-``k`` candidate IDs and FP32 logits via shortlist exact rerank when attached."""
        shortlist = self._shortlist_head
        if shortlist is None:
            row_logits = self.logits(rows)
            ids = mx.argpartition(-row_logits.astype(mx.float32), kth=int(k) - 1, axis=-1)[
                :, : int(k)
            ]
            vals = mx.take_along_axis(row_logits, ids, axis=-1).astype(mx.float32)
            return ids.astype(mx.int32), vals
        target_dt = self._head_stream_dtype(self._draft_lm_head, rows.dtype)
        rows_in = rows if rows.dtype == target_dt else rows.astype(target_dt)
        vocab = int(
            getattr(shortlist, "vocab_size", 0)
            or getattr(self._draft_lm_head, "weight").shape[0]
        )
        base_r = max(int(k) * 2, int(getattr(shortlist, "shortlist_k", 32) or 32))
        if int(k) <= 64:
            shortlist_r = min(max(int(k), min(base_r, 64)), vocab)
        else:
            shortlist_r = min(base_r, vocab)
        screened = self._screen_block(rows_in, shortlist_r)
        if screened is not None:
            cand_ids, exact_logits = screened
        elif (
            getattr(shortlist, "_exact_aliases_shortlist", False)
            and int(k) <= 64
            and mx.default_device() == mx.gpu
        ):
            # The scalar merge on shared weights already has exact FP32 scores.
            return shortlist.draft_top_candidates(rows_in, top_k=int(k))
        else:
            cand_ids, exact_logits = shortlist.draft_top_candidates(rows_in, top_k=shortlist_r)
        exact_f32 = exact_logits.astype(mx.float32)
        if int(cand_ids.shape[-1]) <= int(k):
            return cand_ids.astype(mx.int32), exact_f32
        local = mx.argpartition(-exact_f32, kth=int(k) - 1, axis=-1)[:, : int(k)]
        top_ids = mx.take_along_axis(cand_ids, local, axis=-1).astype(mx.int32)
        top_vals = mx.take_along_axis(exact_f32, local, axis=-1).astype(mx.float32)
        return top_ids, top_vals

    def pinned_arrays(self) -> list[mx.array]:
        arrays = super().pinned_arrays()
        seen = {id(a) for a in arrays}
        for attr in ("weight", "scales", "biases", "bias", "hadamard_in_signs"):
            val = (
                self._draft_lm_head.get(attr)
                if isinstance(self._draft_lm_head, dict)
                else getattr(self._draft_lm_head, attr, None)
            )
            if val is None and hasattr(self._draft_lm_head, "__getitem__"):
                try:
                    val = self._draft_lm_head[attr]
                except Exception:
                    val = None
            if isinstance(val, mx.array) and id(val) not in seen:
                seen.add(id(val))
                arrays.append(val)
        return arrays


_SMODE_LM_HEAD_Q4_PACK_ATTR = "_mtplx_smode_q4_pack"
_Q4_LM_HEAD_QUANT_CHUNK_ROWS = 16384


def _wrap_q4_lm_head(
    q_w: mx.array, q_s: mx.array, q_b: mx.array, *, group_size: int = 64
) -> Any:
    """Wrap evaluated 4-bit affine ``(weight, scales, biases)`` in a frozen ``QuantizedLinear``."""

    import mlx.nn as nn

    in_dims = int(q_w.shape[1]) * 8
    out_dims = int(q_w.shape[0])
    head_q4 = nn.QuantizedLinear(
        in_dims, out_dims, bias=False, group_size=int(group_size), bits=4, mode="affine"
    )
    head_q4.weight = q_w
    head_q4.scales = q_s
    head_q4.biases = q_b
    head_q4.freeze()
    return head_q4


def _get_or_build_q4_draft_lm_head(
    rt: Any, text_model: Any, *, reuse_only: bool = False
) -> Any | None:
    """Reuse (or build when opted in) a 4-bit g64 full-vocab draft ``lm_head``.

    First reuses a cached draft copy or an existing ``_mtplx_smode_q4_pack``
    tuple on ``text_model.lm_head`` with zero extra memory. When
    ``reuse_only=True`` (the default unless ``MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS``
    explicitly requests 4-bit), skips duplicating ``lm_head`` so callers share
    the target head directly (Class B, lossless target verify unchanged). When
    building a dedicated copy, quantizes in row chunks to avoid a ~970 MiB
    transient full-vocab dense dequantization buffer.
    """

    cached = getattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, None)
    if cached is not None:
        return cached
    tied = bool(getattr(getattr(text_model, "args", None), "tie_word_embeddings", False))
    if tied:
        return None
    lm = getattr(text_model, "lm_head", None)
    if lm is None:
        return None
    existing_pack = getattr(lm, _SMODE_LM_HEAD_Q4_PACK_ATTR, None)
    if (
        isinstance(existing_pack, tuple)
        and len(existing_pack) == 4
        and all(isinstance(existing_pack[i], mx.array) for i in range(3))
        and int(existing_pack[3] or 0) in (32, 64)
    ):
        head_q4 = _wrap_q4_lm_head(
            existing_pack[0],
            existing_pack[1],
            existing_pack[2],
            group_size=int(existing_pack[3]),
        )
        object.__setattr__(head_q4, _Q4_DRAFT_HEAD_OWNED_BYTES_ATTR, 0)
        try:
            object.__setattr__(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
        except Exception:
            setattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
        return head_q4
    # Reuse Nano's already-resident 4-bit DraftShortlistLMHead zero-copy (dense OR
    # H32-rotated!) so DFlash2 propose scores against 403 MB with exact top-R
    # reranking instead of full output.weight while target verify stays 100% exact.
    shortlist = getattr(text_model, "_draft_shortlist_head", None)
    if (
        shortlist is not None
        and int(getattr(shortlist, "bits", 0) or 0) == 4
        and int(getattr(shortlist, "group_size", 0) or 0) in (32, 64)
        and isinstance(getattr(shortlist, "shortlist_weight", None), mx.array)
        and isinstance(getattr(shortlist, "shortlist_scales", None), mx.array)
        and isinstance(getattr(shortlist, "shortlist_biases", None), mx.array)
    ):
        head_q4 = _wrap_q4_lm_head(
            shortlist.shortlist_weight,
            shortlist.shortlist_scales,
            shortlist.shortlist_biases,
            group_size=int(shortlist.group_size),
        )
        if getattr(shortlist, "_rotated", False) and hasattr(shortlist, "hadamard_in_signs"):
            from ..quant_hadamard import HadamardRotatedQuantizedLinear

            head_q4 = HadamardRotatedQuantizedLinear(
                head_q4,
                block_size=int(getattr(shortlist, "_block_size", 32) or 32),
                signs=shortlist.hadamard_in_signs,
                sign_mode=str(getattr(shortlist, "_sign_mode", "sandwich")),
                use_metal=bool(getattr(shortlist, "_use_metal", True)),
            )
            head_q4.freeze()
        object.__setattr__(head_q4, _Q4_DRAFT_HEAD_OWNED_BYTES_ATTR, 0)
        object.__setattr__(head_q4, _Q4_DRAFT_HEAD_SHORTLIST_ATTR, shortlist)
        try:
            object.__setattr__(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
        except Exception:
            setattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
        return head_q4
    if reuse_only:
        return None
    if not hasattr(lm, "weight"):
        return None
    w = lm.weight
    if not isinstance(w, mx.array) or w.ndim != 2 or int(w.shape[0]) < 65536:
        return None
    has_scales = hasattr(lm, "scales") and isinstance(getattr(lm, "scales", None), mx.array)
    if has_scales:
        bits = int(getattr(lm, "bits", 0) or 0)
        gs = int(getattr(lm, "group_size", 0) or 0)
        mode = str(getattr(lm, "mode", "affine") or "affine").lower()
        if bits < 8 or gs not in (32, 64) or mode != "affine":
            return None
        scales = lm.scales
        biases = getattr(lm, "biases", None)
    else:
        # Dense BF16/FP16 full-vocab LM head (e.g. Nano without MTP shortlist).
        if w.dtype not in (mx.bfloat16, mx.float16) or (int(w.shape[1]) % 64) != 0:
            return None
        bits = 16
        gs = 64
        mode = "dense"
        scales = None
        biases = None
    total_rows = int(w.shape[0])
    qw_parts: list[mx.array] = []
    qs_parts: list[mx.array] = []
    qb_parts: list[mx.array] = []
    for row_start in range(0, total_rows, _Q4_LM_HEAD_QUANT_CHUNK_ROWS):
        row_end = min(total_rows, row_start + _Q4_LM_HEAD_QUANT_CHUNK_ROWS)
        if has_scales:
            dense_chunk = mx.dequantize(
                w[row_start:row_end],
                scales[row_start:row_end],
                biases[row_start:row_end] if biases is not None else None,
                group_size=gs,
                bits=bits,
                mode=mode,
            )
        else:
            dense_chunk = w[row_start:row_end]
        cw, cs, cb = mx.quantize(dense_chunk, group_size=64, bits=4, mode="affine")
        mx.eval(cw, cs, cb)
        del dense_chunk
        qw_parts.append(cw)
        qs_parts.append(cs)
        qb_parts.append(cb)
    q_w = qw_parts[0] if len(qw_parts) == 1 else mx.concatenate(qw_parts, axis=0)
    q_s = qs_parts[0] if len(qs_parts) == 1 else mx.concatenate(qs_parts, axis=0)
    q_b = qb_parts[0] if len(qb_parts) == 1 else mx.concatenate(qb_parts, axis=0)
    mx.eval(q_w, q_s, q_b)
    del qw_parts, qs_parts, qb_parts
    head_q4 = _wrap_q4_lm_head(q_w, q_s, q_b, group_size=64)
    if hasattr(lm, "hadamard_in_signs"):
        from ..quant_hadamard import HadamardRotatedQuantizedLinear

        head_q4 = HadamardRotatedQuantizedLinear(
            head_q4,
            block_size=int(getattr(lm, "block_size", 32) or 32),
            signs=lm["hadamard_in_signs"],
            sign_mode=str(getattr(lm, "sign_mode", "sandwich")),
            use_metal=bool(getattr(lm, "use_metal", True)),
        )
        head_q4.freeze()
    owned_bytes = int(q_w.nbytes + q_s.nbytes + q_b.nbytes)
    object.__setattr__(head_q4, _Q4_DRAFT_HEAD_OWNED_BYTES_ATTR, owned_bytes)
    try:
        object.__setattr__(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
    except Exception:
        setattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, head_q4)
    return head_q4


def _site_has_live_program(site: ReplaySite | None, geometry: Any) -> bool:
    """True when ``site`` already holds a sealed live native program for ``geometry``."""

    if site is None:
        return False
    entries = getattr(site, "_entries", None)
    if isinstance(entries, dict):
        entry = entries.get(geometry)
        if (
            entry is not None
            and getattr(entry, "state", None) == "live"
            and getattr(entry, "program", None) is not None
        ):
            return True
    geometries = getattr(site, "_geometries", None)
    known = geometries.get(geometry) if isinstance(geometries, dict) else None
    known_entries = getattr(known, "entries", None) if known is not None else None
    if isinstance(known_entries, dict):
        return any(
            getattr(e, "state", None) == "live" and getattr(e, "program", None) is not None
            for e in known_entries.values()
        )
    return False


def _read_accept_pair(decision: mx.array) -> tuple[int, int]:
    """Read ``(accepted, next_token)`` int32 pair without ``.tolist()`` overhead."""

    native_mod = _engine_runtime._NATIVE
    reader = getattr(native_mod, "read_u32_pair", None) if native_mod is not None else None
    if reader is not None:
        try:
            u0, u1 = reader(decision)
            a = int(u0) - 0x100000000 if int(u0) >= 0x80000000 else int(u0)
            b = int(u1) - 0x100000000 if int(u1) >= 0x80000000 else int(u1)
            return a, b
        except Exception:
            pass
    vals = decision.tolist()
    return int(vals[0]), int(vals[1])


def _write_scalar_i32_inplace(arr: mx.array, value: int) -> bool:
    """Attempt zero-alloc in-place scalar update on a sole-owned evaluated int32/uint32 array."""

    native_mod = _engine_runtime._NATIVE
    writer = getattr(native_mod, "write_scalar_inplace", None) if native_mod is not None else None
    if writer is None:
        return False
    try:
        return bool(writer(arr, (int(value),)))
    except Exception:
        return False


def _prev_hist_bytes(prev: Any) -> bytes:
    """Canonical int64 row bytes for ``_ple_host_hist`` without redundant copies."""

    if (
        isinstance(prev, np.ndarray)
        and prev.dtype == np.int64
        and prev.flags.c_contiguous
    ):
        return prev.tobytes()
    return np.asarray(prev, dtype=np.int64).reshape(1, -1).tobytes()


def _begin_site_with_overlap(
    site: ReplaySite,
    geometry: Any,
    inputs: list[mx.array],
    *,
    extra_refs: int,
    quiet: bool,
    planned: bool,
    windows: list[StateWindow] | None,
    kin: Any,
    should_stop: Callable[[], bool] | None = None,
    on_submitted: Callable[[], None] | None = None,
    before_fallback: Callable[[], None] | None = None,
    fast_cache: FastLayoutCache | None = None,
    layout_trusted: bool = False,
    layout_gen: int = 0,
    prefix_check_count: int = 0,
    dirty_inputs: Sequence[mx.array] | None = None,
) -> Ticket:
    """Delegate to ``runtime.begin_site_with_overlap`` (keeps single implementation)."""

    return _begin_site_with_overlap_impl(
        site,
        geometry,
        inputs,
        extra_refs=extra_refs,
        quiet=quiet,
        planned=planned,
        windows=windows,
        kin=kin,
        should_stop=should_stop,
        on_submitted=on_submitted,
        before_fallback=before_fallback,
        fast_cache=fast_cache,
        layout_trusted=layout_trusted,
        layout_gen=layout_gen,
        prefix_check_count=prefix_check_count,
        dirty_inputs=dirty_inputs,
    )


def _env_flag(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in _DISABLED_VALUES


def _text_model_of(rt: Any) -> Any:
    model = getattr(rt, "model", rt)
    return getattr(model, "language_model", model)


def _detect_target_stream_dtype(text_model: Any) -> mx.Dtype | None:
    """Detect target trunk activation stream dtype (``mx.float16`` or ``mx.bfloat16``).

    Inspects floating norm weights before embedding scales so MXFP4/FP8
    ``uint8`` embedding scales (#677) never leak as an activation dtype.
    """

    inner = getattr(text_model, "model", None)
    if inner is None:
        return None
    norm = getattr(inner, "norm", None)
    nw = getattr(norm, "weight", None)
    if isinstance(nw, mx.array) and nw.dtype in (mx.float16, mx.bfloat16):
        return nw.dtype
    layers = getattr(inner, "layers", None) or ()
    if layers:
        ln = getattr(layers[0], "input_layernorm", None)
        lnw = getattr(ln, "weight", None) if ln is not None else None
        if isinstance(lnw, mx.array) and lnw.dtype in (mx.float16, mx.bfloat16):
            return lnw.dtype
    emb = getattr(inner, "embed_tokens", None)
    if emb is not None:
        scales = getattr(emb, "scales", None)
        if (
            isinstance(scales, mx.array)
            and scales.dtype != mx.uint8
            and scales.dtype in (mx.float16, mx.bfloat16)
        ):
            return scales.dtype
        weight = getattr(emb, "weight", None)
        if isinstance(weight, mx.array) and weight.dtype in (mx.float16, mx.bfloat16):
            return weight.dtype
        try:
            probe = emb(mx.array([[0]], dtype=mx.int32))
            if isinstance(probe, mx.array) and probe.dtype in (mx.float16, mx.bfloat16):
                return probe.dtype
        except Exception:
            pass
    return None


def _resolve_prefill_chunk_size(prompt_tokens: int) -> int:
    """Resolve RAM/hardware-aware prefill chunk width (e.g. 4096 on M5+, 2048 on small Macs)."""

    try:
        from .. import generation

        resolved = int(generation._prefill_chunk_size(int(prompt_tokens)))
        if resolved > 0:
            return resolved
    except Exception:
        pass
    return int(PREFILL_CHUNK)


def _estimate_smode_q4_pack_bytes(text_model: Any) -> int:
    """Estimate resident byte cost of S-Mode verify-only Q4 shadow packs.

    Matches ``nax_verify_qmm.install_smode_q4_verify_packs``: 8-bit layer
    projections, shared-expert weights, 8-bit ``lm_head``, and 16-bit
    hyper-connection mixers when ``hc_verify_q4_enabled()`` or
    ``hidden_size > 2048``.
    """

    inner = getattr(text_model, "model", None)
    layers = getattr(inner, "layers", None) or ()
    total_8b = 0
    for layer in layers:
        for mod in (
            getattr(getattr(layer, "linear_attn", None), "out_proj", None),
            getattr(getattr(layer, "self_attn", None), "o_proj", None),
            getattr(getattr(layer, "self_attn", None), "qkv_fused", None)
            or getattr(getattr(layer, "self_attn", None), "q_proj", None),
        ):
            if mod is None or getattr(mod, "_mtplx_smode_q4_pack", None) is not None:
                continue
            w = getattr(mod, "weight", None)
            if isinstance(w, mx.array) and int(getattr(mod, "bits", 0) or 0) == 8:
                total_8b += int(w.nbytes)
        shared = getattr(getattr(layer, "mlp", None), "shared_expert", None)
        if (
            shared is not None
            and int(getattr(shared, "bits", 0) or 0) == 8
            and getattr(shared, "_mtplx_smode_q4_gu_pack", None) is None
        ):
            gw = getattr(shared, "gu_weight", None)
            if isinstance(gw, mx.array):
                total_8b += int(gw.nbytes)
            dn = getattr(shared, "down_proj", None)
            dw = getattr(dn, "weight", None) if dn is not None else None
            if isinstance(dw, mx.array) and int(getattr(dn, "bits", 0) or 0) == 8:
                total_8b += int(dw.nbytes)

    lm = getattr(text_model, "lm_head", None)
    if lm is not None and getattr(lm, "_mtplx_smode_q4_pack", None) is None:
        lm_w = getattr(lm, "weight", None)
        if isinstance(lm_w, mx.array) and int(getattr(lm, "bits", 0) or 0) == 8:
            total_8b += int(lm_w.nbytes)

    hc_16b = 0
    try:
        from ..kernels.hc_verify_read_q4 import hc_verify_q4_smode_enabled

        hc_q4_on = bool(hc_verify_q4_smode_enabled())
    except Exception:
        hc_q4_on = False
    if hc_q4_on:
        hc_mods: list[Any] = []
        for layer in layers:
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                mod = getattr(layer, attr, None)
                if mod is not None:
                    hc_mods.append(mod)
        final_mixer = getattr(inner, "hyper_connection_mixer", None)
        if final_mixer is not None:
            hc_mods.append(final_mixer)
        for mod in hc_mods:
            if getattr(mod, "_q4_verify_pack", None) is not None:
                continue
            down = getattr(mod, "input_mix_weight_down", None)
            up = getattr(mod, "input_mix_weight_up", None)
            inj = getattr(mod, "block_inject_weight", None)
            if (
                down is None
                or up is None
                or hasattr(down, "scales")
                or hasattr(up, "scales")
                or (inj is not None and hasattr(inj, "scales"))
            ):
                continue
            dw = getattr(down, "weight", None)
            uw = getattr(up, "weight", None)
            if isinstance(dw, mx.array) and isinstance(uw, mx.array):
                hc_16b += int(dw.nbytes) + int(uw.nbytes)
                iw = getattr(inj, "weight", None) if inj is not None else None
                if isinstance(iw, mx.array):
                    hc_16b += int(iw.nbytes)

    return ((total_8b * 9) // 16) + ((hc_16b * 9) // 32)


def _smode_q4_verify_packs_admitted(rt: Any, text_model: Any) -> bool:
    """Gate S-Mode Q4 shadow packs on NAX hardware availability + RAM headroom."""

    del rt
    try:
        from .. import nax_detect

        if not nax_detect.nax_available():
            return False
    except Exception:
        return False
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    est_bytes = max(0, int(_estimate_smode_q4_pack_bytes(text_model)))
    try:
        from ..memory_plan import (
            GIB,
            detect_total_ram_bytes,
            parse_memory_limit_bytes,
            usable_engine_bytes,
        )

        total_ram = detect_total_ram_bytes()
        if not total_ram:
            return False
        budget = int(usable_engine_bytes(int(total_ram)))
        cap_bytes = parse_memory_limit_bytes(os.environ.get("MTPLX_MEMORY_LIMIT_BYTES"))
        if cap_bytes is not None:
            budget = min(budget, cap_bytes)
        active = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
        min_headroom = 4 * GIB
        headroom = budget - active - min_headroom
        if headroom <= 0:
            return False
        return est_bytes <= headroom
    except Exception:
        return False


def _to_sampler(sampler: Sampler | SamplerConfig) -> Sampler:
    if isinstance(sampler, Sampler):
        return sampler
    return Sampler(
        temperature=float(sampler.temperature),
        top_p=float(sampler.top_p),
        top_k=int(sampler.top_k),
        min_p=float(getattr(sampler, "min_p", 0.0) or 0.0),
    )


def _to_sampler_config(sampler: Sampler | SamplerConfig) -> SamplerConfig:
    if isinstance(sampler, SamplerConfig):
        return sampler
    return SamplerConfig(
        temperature=float(sampler.temperature),
        top_p=float(sampler.top_p),
        top_k=int(sampler.top_k),
        min_p=float(getattr(sampler, "min_p", 0.0) or 0.0),
    )


def _penalized_sampler_config(
    sampler: Sampler | SamplerConfig, presence_penalty: float, frequency_penalty: float
) -> SamplerConfig:
    """``sampler`` with the request's penalties, keeping every filter it carries (``min_p``)."""
    return replace(
        _to_sampler_config(sampler),
        presence_penalty=float(presence_penalty),
        frequency_penalty=float(frequency_penalty),
    )


def _is_nemochonk_model(text_model: Any) -> bool:
    if text_model is None:
        return False
    mt = str(
        getattr(text_model, "model_type", "")
        or getattr(getattr(text_model, "args", None), "model_type", "")
        or ""
    ).strip().lower()
    if mt in ("nemochonk", "nemochonk_nano", "mistral_large5", "mistral5"):
        return True
    inner = getattr(text_model, "model", None)
    return type(inner).__name__ == "NemoChonkModel"


_SIBLING_DRAFTER_LOGGED: set[tuple[str, str]] = set()
_FP16_PACK_SUFFIX = "-fp16"


def is_block_drafter_disabled_by_env(env_override: str | None = None) -> bool:
    """Return True iff ``MTPLX_BLOCK_DRAFTER`` (or ``env_override``) explicitly disables it."""

    raw = env_override if env_override is not None else os.environ.get(BLOCK_DRAFTER_ENV)
    return raw is not None and str(raw).strip().lower() in _DISABLED_VALUES


def _is_complete_drafter_dir(path: Path) -> bool:
    """Return True iff ``path`` has ``config.json`` and every required non-zero safetensors shard."""

    try:
        if not path.is_dir() or not (path / "config.json").is_file():
            return False
        shards = list(path.glob("*.safetensors"))
        if any((not entry.is_file() or entry.stat().st_size <= 0) for entry in shards):
            return False
        index_path = path / "model.safetensors.index.json"
        if index_path.exists() or index_path.is_symlink():
            if not index_path.is_file():
                return False
            data = json.loads(index_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False
            weight_map = data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            indexed_shards: set[str] = set()
            for raw_name in weight_map.values():
                if not isinstance(raw_name, str) or not raw_name.strip():
                    return False
                indexed_shards.add(raw_name)
            for shard_name in indexed_shards:
                rel = Path(shard_name)
                if rel.is_absolute() or ".." in rel.parts:
                    return False
                shard_path = path / rel
                if not shard_path.is_file() or shard_path.stat().st_size <= 0:
                    return False
            return True
        return bool(shards)
    except (OSError, ValueError, TypeError):
        return False


def block_drafter_dir_has_weights(path: str | Path) -> bool:
    """Return True iff ``path`` is a complete block-drafter directory with non-zero weights."""

    return _is_complete_drafter_dir(Path(path).expanduser())


def _registered_block_drafter_repos(family: str) -> tuple[str, ...]:
    from ..model_updates import optional_drafter_repos_for_family

    return optional_drafter_repos_for_family(family)


def _block_drafter_hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache:
        roots.append(Path(hf_hub_cache).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    roots.append(Path.home() / "Models" / "hf" / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[Path] = set()
    unique: list[Path] = []
    for root in roots:
        if root not in seen:
            seen.add(root)
            unique.append(root)
    return unique


def resolve_hf_cache_block_drafter_snapshot(
    repo_id: str,
    *,
    cache_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Return a weights-complete local HF-cache or ``~/.mtplx/models`` dir for ``repo_id``."""

    if cache_roots is None:
        flat_name = repo_id.replace("/", "--")
        mtplx_roots: list[Path] = []
        env_models = os.environ.get("MTPLX_MODELS_DIR", "").strip()
        if env_models:
            mtplx_roots.append(Path(env_models).expanduser())
        mtplx_roots.append(Path.home() / ".mtplx" / "models")
        for mroot in mtplx_roots:
            cand = mroot / flat_name
            if _is_complete_drafter_dir(cand):
                return cand.resolve()

    folder = "models--" + repo_id.replace("/", "--")
    for root in (cache_roots if cache_roots is not None else _block_drafter_hf_cache_roots()):
        repo_dir = Path(root) / folder
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        ref_main = repo_dir / "refs" / "main"
        try:
            if ref_main.is_file():
                rev = ref_main.read_text(encoding="utf-8").strip()
                if rev and "/" not in rev and "\\" not in rev and rev not in (".", ".."):
                    candidate = snapshots_dir / rev
                    if _is_complete_drafter_dir(candidate):
                        return candidate.resolve()
        except OSError:
            pass
        try:
            snaps = [entry for entry in snapshots_dir.iterdir() if entry.is_dir()]
            snaps.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
        except OSError:
            snaps = []
        for snap in snaps:
            if _is_complete_drafter_dir(snap):
                return snap.resolve()
    return None


def _block_drafter_family_for_model_dir(model_dir: Path) -> str | None:
    """Return ``qwen4_moe``, ``qwen3_8``, or ``nemochonk`` ONLY when ``model_dir`` clearly identifies that family."""
    from ..model_updates import _detect_optional_drafter_family

    family = _detect_optional_drafter_family(model_dir)
    if family in {"qwen4_moe", "qwen3_8", "nemochonk"}:
        return family
    return None


def _hf_cache_bf16_sibling_candidates(base: Path) -> list[Path]:
    """Candidate ``block_drafter`` dirs in a shared HF cache for a ``-FP16`` snapshot."""

    if base.parent.name != "snapshots":
        return []
    repo_dir = base.parent.parent
    repo_name = repo_dir.name
    if not repo_name.startswith("models--") or not repo_name.lower().endswith(_FP16_PACK_SUFFIX):
        return []
    stem = repo_name[: -len(_FP16_PACK_SUFFIX)]
    if not stem or stem == "models--":
        return []
    sibling_repo = repo_dir.parent / stem
    snapshots_dir = sibling_repo / "snapshots"
    if not snapshots_dir.is_dir():
        return []

    candidates: list[Path] = []
    ref_main = sibling_repo / "refs" / "main"
    try:
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            if rev and "/" not in rev and "\\" not in rev and rev not in (".", ".."):
                candidates.append(snapshots_dir / rev / DEFAULT_BLOCK_DRAFTER_SUBDIR)
    except OSError:
        pass

    try:
        snaps = [entry for entry in snapshots_dir.iterdir() if entry.is_dir()]
        snaps.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    except OSError:
        snaps = []
    for snap in snaps:
        cand = snap / DEFAULT_BLOCK_DRAFTER_SUBDIR
        if cand not in candidates:
            candidates.append(cand)
    return candidates


def _log_sibling_drafter_once(model_dir: Path, resolved: Path) -> None:
    log_key = (str(model_dir), str(resolved))
    if log_key not in _SIBLING_DRAFTER_LOGGED:
        _SIBLING_DRAFTER_LOGGED.add(log_key)
        import logging

        logging.getLogger(__name__).info(
            "[mtplx] block_drafter missing in %s; resolved BF16 sibling drafter %s",
            model_dir,
            resolved,
        )


def resolve_block_drafter_path(
    model_path: str | Path | None,
    *,
    env_override: str | None = None,
    allow_hf_cache: bool = True,
    cache_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Resolve a block drafter checkpoint directory for ``model_path``, or ``None``.

    Checks ``env_override`` (or ``MTPLX_BLOCK_DRAFTER`` env var) first:
    - ``"0"`` / ``"off"`` / ``"false"`` / ``"no"`` / ``"none"`` / ``"disabled"`` disables cleanly.
    - An explicit directory (or ``config.json`` path) is validated for existence.
    - Empty or ``"1"`` / ``"auto"`` checks ``<model_path>/block_drafter/``, and
      if absent/incomplete on a ``-FP16`` pack (case-insensitive) falls back to
      the BF16 sibling ``<model_path_without_-FP16>/block_drafter/`` (and shared
      HF cache ``models--<org>--<name>/snapshots/<rev>/block_drafter/`` when
      ``model_path`` is a ``-FP16`` HF snapshot, preferring ``refs/main``), then
      checks shared HF cache / ``~/.mtplx/models`` for the registered family
      drafter repository (requiring complete non-zero ``*.safetensors`` weights).
    Returns ``None`` cleanly whenever disabled, absent, or incomplete.
    """

    raw = env_override if env_override is not None else os.environ.get(BLOCK_DRAFTER_ENV)
    if raw is not None:
        val = str(raw).strip()
        low = val.lower()
        if low in _DISABLED_VALUES:
            return None
        if low not in _AUTO_VALUES:
            candidate = Path(val).expanduser()
            if not candidate.exists() and not candidate.is_absolute() and model_path:
                rel = Path(model_path).expanduser() / val
                if rel.exists():
                    candidate = rel
            if candidate.is_file() and candidate.name == "config.json":
                parent = candidate.parent
                return parent.resolve() if _is_complete_drafter_dir(parent) else None
            if _is_complete_drafter_dir(candidate):
                return candidate.resolve()
            return None

    if not model_path:
        return None
    model_dir = Path(model_path).expanduser()
    default_dir = model_dir / DEFAULT_BLOCK_DRAFTER_SUBDIR
    if _is_complete_drafter_dir(default_dir):
        return default_dir.resolve()

    bases: list[Path] = [model_dir]
    if model_dir.is_symlink():
        try:
            resolved_model_dir = model_dir.resolve()
        except OSError:
            resolved_model_dir = None
        if resolved_model_dir is not None and resolved_model_dir != model_dir:
            bases.append(resolved_model_dir)

    seen_siblings: set[Path] = set()
    for base in bases:
        candidates: list[Path] = []
        name = base.name
        if name.lower().endswith(_FP16_PACK_SUFFIX):
            stem = name[: -len(_FP16_PACK_SUFFIX)]
            if stem:
                candidates.append(base.parent / stem / DEFAULT_BLOCK_DRAFTER_SUBDIR)
        candidates.extend(_hf_cache_bf16_sibling_candidates(base))

        for sibling_dir in candidates:
            if sibling_dir in seen_siblings:
                continue
            seen_siblings.add(sibling_dir)
            if _is_complete_drafter_dir(sibling_dir):
                resolved = sibling_dir.resolve()
                _log_sibling_drafter_once(model_dir, resolved)
                return resolved

    if allow_hf_cache:
        family = None
        for base in bases:
            family = _block_drafter_family_for_model_dir(base)
            if family is not None:
                break
        if family is not None:
            for repo_id in _registered_block_drafter_repos(family):
                snap = resolve_hf_cache_block_drafter_snapshot(
                    repo_id, cache_roots=cache_roots
                )
                if snap is not None:
                    return snap
    return None


_DRAFTER_FP16_ENV = "MTPLX_BLOCK_DRAFTER_FP16"


def _resolve_block_drafter_target_dtype(
    target_dtype: mx.Dtype | None,
) -> mx.Dtype | None:
    """Resolve optional weight cast dtype for a loaded block drafter.

    On M1/M2 GPUs (``Apple7``/``Apple8``, no hardware ``bfloat16`` ALU),
    keeping a BF16 drafter forces FP32 software emulation across every linear,
    Q4, attention, and selector op. When serving an FP16 pack on non-BF16
    hardware, cast drafter weights/ring to native ``float16`` (safe because
    ``FastBlockDrafterRuntime`` and ``BlockDrafter`` keep the residual stream
    and post-sublayer ``gated_conv(side=1)`` in ``float32`` so >65,504
    residuals never overflow). M3-M5+ GPUs with native BF16 keep BF16 unless
    ``MTPLX_BLOCK_DRAFTER_FP16=1`` is explicitly set.
    """

    raw = (os.environ.get(_DRAFTER_FP16_ENV) or "").strip().lower()
    if raw in _DISABLED_VALUES:
        return None
    if raw in {"1", "true", "on", "yes"}:
        return mx.float16
    if target_dtype is None or target_dtype != mx.float16:
        return None
    try:
        from .. import nax_detect
        from ..backends import fences

        spec = fences.classify_apple_chip_tier(gpu_arch=nax_detect.gpu_architecture())
        if spec is not None and not bool(spec.supports_bfloat):
            return mx.float16
    except Exception:
        pass
    return None


def load_or_cached_block_drafter(
    rt: Any,
    path: str | Path,
    *,
    quant_bits: int | None = None,
    quant_group_size: int | None = None,
    quantize_selector: bool = False,
    hadamard_h32: bool | None = None,
    use_compact_head: bool | None = None,
) -> FastBlockDrafterRuntime:
    """Load (or return cached) :class:`FastBlockDrafterRuntime` validated against ``rt``.

    Defaults to affine 4-bit (``group_size=64``) unless ``quant_bits`` or
    ``MTPLX_BLOCK_DRAFTER_BITS`` overrides (``2``, ``3``, ``4``, ``8``; ``0``/
    ``16``/``bf16`` keeps high precision). ``MTPLX_BLOCK_DRAFTER_GROUP_SIZE``
    overrides group size (``32``, ``64``, ``128``) when ``quant_group_size`` is
    omitted, and ``MTPLX_BLOCK_DRAFTER_H32=1`` (or ``hadamard_h32=True``) enables
    block-Hadamard-32 pre-rotation for low-bit accuracy. Reuses an attached
    FR-Spec compact draft LM head by default when present (100% Class B
    lossless target verify; disable via ``MTPLX_BLOCK_DRAFTER_COMPACT_HEAD=0``
    or ``use_compact_head=False``), and falls back to a full-vocabulary 4-bit
    draft-only LM head copy when ``compact_head`` is unavailable and the target
    LM head is 8-bit+ with >= 65,536 rows.
    """

    resolved = Path(path).expanduser().resolve()
    text_model = _text_model_of(rt)
    is_nemochonk = _is_nemochonk_model(text_model)
    from ..memory_plan import default_block_drafter_quant_bits

    # Keep BF16 Nano block drafters (~1.84 GB) un-quantized by default so on-the-fly
    # Q4 re-quantization never degrades tok/rd; pre-quantized drafters keep their
    # on-disk quantization and explicit quant_bits / MTPLX_BLOCK_DRAFTER_BITS win.
    effective_bits = resolve_quant_bits(
        quant_bits,
        default_bits=default_block_drafter_quant_bits("nemochonk" if is_nemochonk else ""),
        respect_env=True,
    )
    effective_group_size = resolve_quant_group_size(
        quant_group_size,
        default_group_size=64,
        respect_env=True,
    )
    effective_h32 = (
        resolve_hadamard_h32(hadamard_h32, default=False, respect_env=True)
        if effective_bits is not None
        else False
    )
    if use_compact_head is None:
        compact_flag = _env_flag(_COMPACT_HEAD_ENV, default=True)
    else:
        compact_flag = bool(use_compact_head)
    has_frspec_attr = (
        compact_flag
        and getattr(text_model, "_mtplx_frspec_draft_head", None) is not None
        and isinstance(getattr(text_model, "_mtplx_frspec_ids", None), mx.array)
    )
    draft_head_bits_raw = (os.environ.get(_DRAFT_HEAD_BITS_ENV) or "").strip().lower()
    forbid_q4_draft_head = draft_head_bits_raw in _DISABLED_VALUES
    explicit_q4_draft_head = draft_head_bits_raw in {"4", "q4", "1", "on", "true", "yes"}
    target_dtype = _detect_target_stream_dtype(text_model)
    drafter_target_dtype = _resolve_block_drafter_target_dtype(target_dtype)
    cache_key = (
        str(resolved),
        effective_bits,
        int(effective_group_size),
        bool(quantize_selector),
        bool(effective_h32),
        bool(compact_flag),
        bool(has_frspec_attr),
        bool(forbid_q4_draft_head),
        bool(explicit_q4_draft_head),
        str(target_dtype),
        str(drafter_target_dtype),
    )
    cache: dict[tuple[Any, ...], FastBlockDrafterRuntime] | None = getattr(rt, _CACHE_ATTR, None)
    if isinstance(cache, dict) and cache_key in cache:
        cached_rt = cache[cache_key]
        cached_bytes = int(getattr(cached_rt, "resident_bytes", 0) or 0)
        if cached_bytes > 0 and not int(getattr(rt, "block_drafter_bytes", 0) or 0):
            try:
                object.__setattr__(rt, "block_drafter_bytes", cached_bytes)
            except Exception:
                try:
                    setattr(rt, "block_drafter_bytes", cached_bytes)
                except Exception:
                    pass
        return cached_rt

    # Keep BF16-trained block drafters in BF16 on native-BF16 Macs (M3-M5+),
    # and run native FP16 weights + FP32 residual stream on non-BF16 Macs
    # (M1/M2) serving FP16 packs so the block drafter avoids software BF16 emulation
    # without overflowing >65,504 post-conv residuals.
    if hadamard_h32 is None:
        drafter = load_block_drafter(
            resolved,
            quant_bits=0 if effective_bits is None else effective_bits,
            quant_group_size=effective_group_size,
            quantize_selector=quantize_selector,
            target_dtype=drafter_target_dtype,
        )
    else:
        drafter = load_block_drafter(
            resolved,
            quant_bits=0,
            quant_group_size=effective_group_size,
            quantize_selector=quantize_selector,
            target_dtype=drafter_target_dtype,
        )
        if effective_bits is not None and drafter_quantization_info(drafter) is None:
            quantize_block_drafter(
                drafter,
                bits=effective_bits,
                group_size=effective_group_size,
                quantize_selector=quantize_selector,
                hadamard_h32=effective_h32,
            )

    compact_head = None
    compact_ids = None
    if compact_flag:
        cand_head = getattr(text_model, "_mtplx_frspec_draft_head", None)
        cand_ids = getattr(text_model, "_mtplx_frspec_ids", None)
        if cand_head is not None and isinstance(cand_ids, mx.array):
            # ``_mtplx_frspec_draft_head`` is a full-vocab wrapper whose ``.head``
            # attribute holds the actual N-row compact projection matching
            # ``_mtplx_frspec_ids`` (length N). Unwrap and verify output width
            # so ``compact_ids[local_ids]`` can never read out of bounds.
            inner_head = getattr(cand_head, "head", cand_head)
            n_ids = int(cand_ids.shape[0])
            head_weight = getattr(inner_head, "weight", None)
            head_out_rows = (
                int(head_weight.shape[0])
                if isinstance(head_weight, mx.array) and head_weight.ndim >= 1
                else None
            )
            if (
                n_ids >= max(1, int(drafter.spec.candidates))
                and head_out_rows == n_ids
            ):
                compact_head = inner_head
                compact_ids = cand_ids

    use_q4_draft_head = (compact_head is None) and (not forbid_q4_draft_head)
    draft_q4_lm = (
        _get_or_build_q4_draft_lm_head(
            rt,
            text_model,
            reuse_only=(not explicit_q4_draft_head),
        )
        if use_q4_draft_head
        else None
    )
    head: TargetHead = (
        _QuantizedDraftTargetHead(
            text_model,
            draft_q4_lm,
            shortlist_head=getattr(draft_q4_lm, _Q4_DRAFT_HEAD_SHORTLIST_ATTR, None),
        )
        if draft_q4_lm is not None
        else TargetHead(text_model)
    )
    inner = text_model.model
    args = getattr(text_model, "args", None)
    hidden_size = int(
        getattr(args, "hidden_size", 0)
        or head.embed(mx.array([[0]], dtype=mx.int32)).shape[-1]
    )
    num_layers = len(inner.layers)
    vocab_size = int(
        getattr(args, "vocab_size", 0) or inner.embed_tokens.weight.shape[0]
    )
    drafter.spec.check_target(
        hidden_size=hidden_size,
        num_layers=num_layers,
        vocab_size=vocab_size,
    )

    drafter_rt = FastBlockDrafterRuntime(
        drafter,
        head,
        compact_head=compact_head,
        compact_ids=compact_ids,
    )
    import hashlib as _hashlib

    _prod_payload = "|".join(
        [
            str(resolved),
            str(effective_bits),
            str(int(effective_group_size)),
            str(int(bool(quantize_selector))),
            str(int(bool(effective_h32))),
            str(int(drafter.spec.num_layers)),
            str(int(drafter.spec.num_kv_heads)),
            str(int(drafter.spec.head_dim)),
            ",".join(str(int(l)) for l in drafter.spec.tap_layers),
        ]
    )
    drafter_rt.producer_identity = _hashlib.sha256(_prod_payload.encode("utf-8")).hexdigest()[:24]
    try:
        owned_q4_head_bytes = (
            int(getattr(draft_q4_lm, _Q4_DRAFT_HEAD_OWNED_BYTES_ATTR, 0) or 0)
            if draft_q4_lm is not None
            else 0
        )
        resident_bytes = int(drafter_parameter_bytes(drafter)) + owned_q4_head_bytes
    except Exception:
        resident_bytes = 0
    drafter_rt.resident_bytes = resident_bytes
    if resident_bytes > 0:
        try:
            object.__setattr__(rt, "block_drafter_bytes", resident_bytes)
        except Exception:
            try:
                setattr(rt, "block_drafter_bytes", resident_bytes)
            except Exception:
                pass
    if not isinstance(cache, dict):
        cache = {}
        try:
            object.__setattr__(rt, _CACHE_ATTR, cache)
        except Exception:
            setattr(rt, _CACHE_ATTR, cache)
    cache[cache_key] = drafter_rt
    return drafter_rt


# ---------------------------------------------------------------------------
# Vision & S-Mode context helpers (Law 1 & Law 2 zero-leak)
# ---------------------------------------------------------------------------


def _vision_rope_scope_and_delta(
    vision_splice: Any | None,
) -> tuple[Callable[[], Any], int | None]:
    """Return ``(scope_factory, rope_delta)`` for a vision or text request."""

    if vision_splice is None:
        return contextlib.nullcontext, None
    if getattr(vision_splice, "dense_mrope", None) is not None:
        from ..dense_mrope import dense_mrope_scope, state_of

        state = state_of(vision_splice)
        if state is not None:
            return (lambda s=state: dense_mrope_scope(s)), int(state.delta)
    from ..vision.splice import mrope_rope_state

    mrope = mrope_rope_state(vision_splice)
    if mrope is not None:
        from ..attention_context import vision_rope

        table, delta = mrope
        if table is not None and not isinstance(table, mx.array):
            table = mx.array(table, dtype=mx.int32)
        return (lambda t=table, d=int(delta): vision_rope(t, d)), int(delta)
    return contextlib.nullcontext, None


def _smode_scope(smode_session: Any | None, method_name: str):
    if smode_session is None:
        return contextlib.nullcontext()
    fn = getattr(smode_session, method_name, None)
    if callable(fn):
        return fn()
    return contextlib.nullcontext()


def _smode_tag(smode_session: Any | None) -> str:
    if smode_session is None:
        return "lossless"
    profile = getattr(smode_session, "profile", None)
    digest = getattr(profile, "profile_digest", None)
    if digest:
        return f"smode:{digest}"
    mode = getattr(smode_session, "compute_mode", None)
    return f"smode:{getattr(mode, 'wire_name', mode)}"


def _exactness_class(sampler: Sampler, smode_session: Any | None) -> str:
    if smode_session is not None:
        mode = getattr(smode_session, "compute_mode", None)
        wire = str(getattr(mode, "wire_name", mode or "smode_std")).strip().lower()
        return wire if wire else "smode_std"
    return "class_a_greedy" if sampler.greedy else "class_b_exact"


# ---------------------------------------------------------------------------
# Verify ReplaySite & model-family helpers
# ---------------------------------------------------------------------------


def _verify_pins(rt: Any, is_widened: bool) -> list[mx.array]:
    arrays: list[mx.array] = []
    seen: set[int] = set()
    for arr in _engine_sites.model_arrays(rt):
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    if is_widened:
        try:
            from ..kernels import hc_verify_read

            sig_table = hc_verify_read._STATE.get("sigmoid")
            if isinstance(sig_table, mx.array) and id(sig_table) not in seen:
                seen.add(id(sig_table))
                arrays.append(sig_table)
        except Exception:
            pass
    else:
        try:
            from ..engine.sites_qwen35 import dense_lookup_tables

            model = getattr(rt, "model", rt)
            for arr in dense_lookup_tables(model):
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    arrays.append(arr)
        except Exception:
            pass
    return arrays


def _verify_live_pins_for(owner: Any) -> list[mx.array]:
    out = list(_engine_sites.persistent_operands())
    if owner is not None:
        model = getattr(owner, "model", None)
        if model is not None and hasattr(model, "named_modules"):
            seen = {id(a) for a in out}
            for _mname, sub in model.named_modules():
                for attr in (
                    "_q4_verify_pack",
                    "_mtplx_smode_q4_pack",
                    "_mtplx_smode_q4_gu_pack",
                    "_mtplx_smode_q4_down_pack",
                ):
                    pack = getattr(sub, attr, None)
                    if isinstance(pack, (tuple, list)):
                        for val in pack:
                            if isinstance(val, mx.array) and id(val) not in seen:
                                seen.add(id(val))
                                out.append(val)
    return out


def _verify_site(rt: Any, *, is_widened: bool) -> ReplaySite:
    site = getattr(rt, _VERIFY_SITE_ATTR, None)
    if site is not None:
        _ensure_round_spin_lead(site)
        return site
    load_early()
    try:
        ref = weakref.ref(rt)
        get_rt = ref
    except TypeError:
        def get_rt(_owner=rt):
            return _owner

    def output_name(index: int) -> str:
        if index == 0:
            return "logits"
        if index == 1:
            return "taps"
        return f"block_draft_verify_out[{index}]"

    prog_limit, prog_bytes = _resolve_block_draft_site_budget()
    site = ReplaySite(
        VERIFY_SITE,
        output_names=output_name,
        split=_resolve_round_split(),
        settle_copies=True,
        program_limit=prog_limit,
        program_bytes=prog_bytes,
    )
    site.pin_from(lambda: _verify_pins(get_rt(), is_widened) if get_rt() is not None else [])
    site.pin_before_each_recording(lambda: _verify_live_pins_for(get_rt()))
    _ensure_round_spin_lead(site)
    try:
        object.__setattr__(rt, _VERIFY_SITE_ATTR, site)
    except Exception:
        setattr(rt, _VERIFY_SITE_ATTR, site)
    _engine_sites.SITES.add(site)
    return site


def _resolve_block_draft_site_budget() -> tuple[int, int]:
    """Scale ReplaySite program cache by host RAM to prevent multi-turn LRU thrash."""

    try:
        from ..system_memory import read_system_memory

        reading = read_system_memory()
        total_gib = (
            int(reading.total_bytes) / float(1 << 30)
            if reading is not None and int(reading.total_bytes) > 0
            else 0.0
        )
    except Exception:
        total_gib = 0.0
    if total_gib >= 48.0:
        return 192, 512 << 20
    if total_gib >= 32.0:
        return 144, 384 << 20
    return 96, 256 << 20


def _normalize_fused_prev_taps(
    last_taps_3d: mx.array,
    verify_width: int,
    *,
    last_committed_keep: int,
    tap_unpad_on: bool,
) -> mx.array:
    """Normalize transitional ``prev_taps_3d`` row count to ``verify_width``.

    Eliminates one-shot transition geometries like ``(w=8, obs=4)`` on 4->8
    promotions and ``(w=4, obs=8)`` on 8->4 step-downs while keeping committed
    rows ``[0, last_committed_keep)`` bit-identical and offset-0 contiguous.
    """

    if not tap_unpad_on:
        return last_taps_3d
    prev_tap_rows = int(last_taps_3d.shape[1])
    if prev_tap_rows == int(verify_width):
        return last_taps_3d
    if prev_tap_rows < int(verify_width):
        padded = mx.pad(
            last_taps_3d,
            [(0, 0), (0, int(verify_width) - prev_tap_rows), (0, 0)],
        )
        mx.eval(padded)
        return padded
    if int(last_committed_keep) <= int(verify_width):
        sliced = private_copy(last_taps_3d[:, : int(verify_width), :])
        mx.eval(sliced)
        return sliced
    return last_taps_3d


def _resolve_dense_capacity_step(context_len: int) -> int:
    """Choose a coarse dense KV capacity step aligned to MLX attention classes."""

    ctx = max(0, int(context_len))
    if ctx > 32768:
        return 16384
    if ctx > 16384:
        return 8192
    if ctx > 4096:
        return 4096
    return _QSA_CAPACITY_BUCKET


def _resolve_round_split() -> int:
    """Resolve commit split interval (launches per CB) for ``block_draft.round``.

    Reads ``MTPLX_BLOCK_DRAFT_ROUND_SPLIT`` (``0`` disables splitting into one
    command buffer). Unset, non-integer, negative, or out-of-range values fail
    safe to ``DEFAULT_ROUND_SPLIT`` (128).
    """

    raw = (os.environ.get(ROUND_SPLIT_ENV) or "").strip()
    if not raw:
        return DEFAULT_ROUND_SPLIT
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_ROUND_SPLIT
    if value < 0 or value > 0x7FFFFFFF:
        return DEFAULT_ROUND_SPLIT
    return value


def _ensure_round_spin_lead(site: ReplaySite) -> None:
    """Configure low-jitter spin-lead wait once the site's native engine exists."""

    eng = getattr(site, "_engine", None)
    if eng is None:
        eng = _engine_runtime._ENGINE
    if eng is not None and not getattr(eng, "_mtplx_qwen4_spin_configured", False):
        _sites_qwen4.ensure_spin_lead(eng)


def _round_site(
    rt: Any,
    drafter_rt: FastBlockDrafterRuntime,
    *,
    is_widened: bool,
) -> ReplaySite:
    sites = getattr(rt, _ROUND_SITE_ATTR, None)
    if not isinstance(sites, dict):
        sites = {}
        try:
            object.__setattr__(rt, _ROUND_SITE_ATTR, sites)
        except Exception:
            setattr(rt, _ROUND_SITE_ATTR, sites)
    key = id(drafter_rt)
    existing = sites.get(key)
    if existing is not None:
        _ensure_round_spin_lead(existing)
        return existing
    load_early()
    try:
        get_rt = weakref.ref(rt)
    except TypeError:
        def get_rt(_owner=rt):
            return _owner
    try:
        get_dr = weakref.ref(drafter_rt)
    except TypeError:
        def get_dr(_owner=drafter_rt):
            return _owner

    def output_name(index: int) -> str:
        if index == 0:
            return "block_ids"
        if index == 1:
            return "greedy_ids"
        if index == 2:
            return "greedy_bad"
        if index == 3:
            return "taps"
        return f"block_draft_round_out[{index}]"

    def pins() -> list[mx.array]:
        owner = get_rt()
        dr = get_dr()
        out: list[mx.array] = []
        seen: set[int] = set()
        if owner is not None:
            for arr in _verify_pins(owner, is_widened):
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    out.append(arr)
        if dr is not None:
            for arr in dr.pinned_arrays():
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    out.append(arr)
        return out

    def live_pins() -> list[mx.array]:
        owner = get_rt()
        dr = get_dr()
        out: list[mx.array] = []
        seen: set[int] = set()
        for arr in _verify_live_pins_for(owner):
            if isinstance(arr, mx.array) and id(arr) not in seen:
                seen.add(id(arr))
                out.append(arr)
        if dr is not None:
            for arr in dr.live_pinned_arrays():
                if isinstance(arr, mx.array) and id(arr) not in seen:
                    seen.add(id(arr))
                    out.append(arr)
        return out

    prog_limit, prog_bytes = _resolve_block_draft_site_budget()
    site = ReplaySite(
        ROUND_SITE,
        output_names=output_name,
        split=_resolve_round_split(),
        settle_copies=True,
        program_limit=prog_limit,
        program_bytes=prog_bytes,
    )
    site.pin_from(pins)
    site.pin_before_each_recording(live_pins)
    _ensure_round_spin_lead(site)
    sites[key] = site
    _engine_sites.SITES.add(site)
    return site


def _make_prefill_cache(rt: Any, text_model: Any, prompt_tokens: int) -> list[Any]:
    make_cache = getattr(rt, "make_cache", None)
    if callable(make_cache):
        prev = os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS")
        os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = str(int(prompt_tokens))
        try:
            try:
                from .. import generation

                return generation._make_target_prefill_cache(rt)
            except Exception:
                return make_cache()
        finally:
            if prev is None:
                os.environ.pop("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", None)
            else:
                os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = prev
    return text_model.make_cache()


def _forward_prefill_chunk(
    text_model: Any,
    chunk_ids: mx.array,
    cache: list[Any],
    *,
    input_embeddings: mx.array | None,
    emit_logits: bool,
    logits_keep: int,
    taps: dict[int, Any] | None,
    tap_mode: str | None = None,
) -> mx.array | None:
    """Run one prefill chunk capturing ``taps`` on both patched and unpatched trunks."""

    try:
        params = inspect.signature(text_model.__call__).parameters
    except Exception:
        params = {}

    if "taps" in params:
        kwargs: dict[str, Any] = {"cache": cache, "taps": taps}
        if input_embeddings is not None and "input_embeddings" in params:
            kwargs["input_embeddings"] = input_embeddings
        if "emit_logits" in params:
            kwargs["emit_logits"] = bool(emit_logits)
        if "logits_keep" in params:
            kwargs["logits_keep"] = int(logits_keep)
        if tap_mode is not None and "tap_mode" in params:
            kwargs["tap_mode"] = tap_mode
        return text_model(chunk_ids, **kwargs)

    # Unpatched mlx-lm hybrid trunk: run the layer loop directly so taps are captured.
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    inner = text_model.model
    h = input_embeddings if input_embeddings is not None else inner.embed_tokens(chunk_ids)
    fa_mask = create_attention_mask(h, cache[inner.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])
    for layer_idx, (layer, layer_cache) in enumerate(zip(inner.layers, cache)):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=layer_cache)
        if taps is not None and layer_idx in taps:
            taps[layer_idx] = h
    if not emit_logits:
        return None
    post = inner.norm(h)
    if logits_keep > 0:
        post = post[:, -int(logits_keep) :, :]
    tied = bool(getattr(getattr(text_model, "args", None), "tie_word_embeddings", False))
    return inner.embed_tokens.as_linear(post) if tied else text_model.lm_head(post)


def _lru_get(cache: OrderedDict[Any, Any], key: Any) -> Any:
    val = cache.get(key)
    if val is not None:
        cache.move_to_end(key)
    return val


def _lru_put(
    cache: OrderedDict[Any, Any], key: Any, value: Any, max_entries: int
) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_entries:
        cache.popitem(last=False)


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


def _ple_layer_indices(text_model: Any) -> tuple[int, ...]:
    inner = getattr(text_model, "model", None)
    if inner is None:
        return ()
    layers = getattr(inner, "layers", None) or ()
    stage_idxs = getattr(inner, "_ple_stage_idxs", None)
    if stage_idxs is not None:
        return tuple(
            int(i)
            for i in stage_idxs
            if 0 <= int(i) < len(layers) and getattr(layers[int(i)], "ple", None) is not None
        )
    stage_idx = getattr(inner, "_ple_stage_idx", None)
    if stage_idx is not None and 0 <= int(stage_idx) < len(layers):
        if getattr(layers[int(stage_idx)], "ple", None) is not None:
            return (int(stage_idx),)
    return tuple(
        i for i, layer in enumerate(layers) if getattr(layer, "ple", None) is not None
    )


def _ssd_ple_layer_indices(text_model: Any) -> tuple[int, ...]:
    inner = getattr(text_model, "model", None)
    if inner is None:
        return ()
    layers = getattr(inner, "layers", None) or ()
    out: list[int] = []
    for idx in _ple_layer_indices(text_model):
        ple = getattr(layers[idx], "ple", None)
        emb = getattr(ple, "ple_embedding", None) if ple is not None else None
        if emb is None or getattr(emb, "_gpu_ple_table", None) is not None:
            continue
        ngram_emb = getattr(emb, "ngram_embedding", None)
        if getattr(ngram_emb, "_sidecar", None) is not None:
            out.append(idx)
    return tuple(out)


def _non_gpu_ple_layer_indices(text_model: Any) -> tuple[int, ...]:
    inner = getattr(text_model, "model", None)
    if inner is None:
        return ()
    layers = getattr(inner, "layers", None) or ()
    out: list[int] = []
    for idx in _ple_layer_indices(text_model):
        ple = getattr(layers[idx], "ple", None)
        emb = getattr(ple, "ple_embedding", None) if ple is not None else None
        if emb is None or getattr(emb, "_gpu_ple_table", None) is not None:
            continue
        out.append(idx)
    return tuple(out)


def _needs_qwen4_sidecar_aux(text_model: Any) -> bool:
    return bool(_ssd_ple_layer_indices(text_model))


def _ple_layer_target_dtype(
    text_model: Any,
    ple: Any,
    out_dtype: mx.Dtype | None,
) -> mx.Dtype | None:
    if out_dtype is not None:
        return out_dtype
    nk = getattr(ple, "norm_key", None)
    nkw = getattr(nk, "weight", None) if nk is not None else None
    if isinstance(nkw, mx.array) and nkw.dtype in (mx.bfloat16, mx.float16):
        return nkw.dtype
    return _detect_target_stream_dtype(text_model)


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


def _ple_layer_hash_signature(
    text_model: Any,
    layer_index: int,
    *,
    out_dtype: mx.Dtype | None = None,
) -> tuple[Any, ...]:
    inner = text_model.model
    ple = inner.layers[int(layer_index)].ple
    ple_emb = ple.ple_embedding
    sidecar = getattr(ple_emb.ngram_embedding, "_sidecar", None)
    tgt_dt = _ple_layer_target_dtype(text_model, ple, out_dtype)
    if sidecar is None:
        return ("graph", int(layer_index), str(tgt_dt))
    from ..kernels.ple_fast_decode import _embedding_host_consts

    mult_t, sizes, offs = _embedding_host_consts(ple_emb)
    return (
        "sidecar",
        _ple_sidecar_identity(sidecar),
        int(ple_emb.eos_id),
        int(ple_emb.ngram_size),
        int(ple_emb.heads_per_ngram),
        tuple(np.asarray(mult_t, dtype=np.int64).reshape(-1).tolist()),
        tuple(np.asarray(sizes, dtype=np.int64).reshape(-1).tolist()),
        tuple(np.asarray(offs, dtype=np.int64).reshape(-1).tolist()),
        str(tgt_dt),
    )


def _ssd_ple_layer_groups(
    text_model: Any,
    *,
    out_dtype: mx.Dtype | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Group non-GPU PLE layers sharing identical sidecar + hash parameters."""
    idxs = _non_gpu_ple_layer_indices(text_model)
    if not idxs:
        return ()
    if len(idxs) == 1:
        return ((idxs[0],),)
    grouped: OrderedDict[tuple[Any, ...], list[int]] = OrderedDict()
    for idx in idxs:
        sig = _ple_layer_hash_signature(text_model, idx, out_dtype=out_dtype)
        grouped.setdefault(sig, []).append(idx)
    return tuple(tuple(members) for members in grouped.values())


def _resolve_ple_layer_prev_np(
    ple: Any,
    ple_emb: Any,
    cache: list[Any] | None,
    layer_index: int,
    bsz: int,
    host_prev_np: np.ndarray | None,
) -> np.ndarray:
    ctx_len = int(ple_emb.context_len)
    if host_prev_np is not None:
        prev_np = np.asarray(host_prev_np, dtype=np.int64)
        if prev_np.ndim == 1:
            prev_np = prev_np.reshape(1, -1)
        if int(prev_np.shape[0]) == bsz and int(prev_np.shape[1]) == ctx_len:
            return prev_np
    entry = cache[layer_index] if cache is not None else None
    previous = entry[ple.NGRAM_IDX] if entry is not None else None
    if previous is not None:
        return np.asarray(previous, dtype=np.int64)
    return np.full((bsz, ctx_len), int(ple_emb.eos_id), dtype=np.int64)


_SSD_ASYNC_OVERLAP_ENV = "MTPLX_BLOCK_DRAFT_SSD_ASYNC_OVERLAP"
_PLE_STAGE_POOL_MAX_KEYS = 16
_PLE_STAGE_POOL_SLOTS = 2


def _native_ssd_direct_eligible(
    sidecar: Any,
    native_ssd: Any,
    *,
    bits: int,
    flat_size: int,
    src_tag: str,
    tgt_dt: mx.Dtype | None,
    require_async: bool = False,
) -> tuple[mx.Dtype, str] | None:
    """Return ``(eff_dt, dt_str)`` when zero-copy ``PleSsdTable`` NEON dequant applies.

    Preserves the legacy ``_rows_matrices`` fallback when Python hot cache is active
    and ``native_ssd`` lacks the C++ ``HotRowCache`` (``hot_cache_slots == 0``), while
    unlocking zero-copy C++ gather/dequant on real ``PleSsdTable`` instances with an
    active C++ hot cache.
    """
    if native_ssd is None or getattr(native_ssd, "closed", False):
        return None
    if getattr(sidecar, "_use_segmented_gather", False):
        return None
    if bits not in (0, 2, 4, 8):
        return None
    if bits == 0 and src_tag not in ("BF16", "F16"):
        return None
    if not (0 <= int(flat_size) <= 512):
        return None
    hot_ok = (
        getattr(sidecar, "_flat_hot", None) is None
        and not getattr(sidecar, "_hot_cap_rows", 0)
    ) or int(getattr(native_ssd, "hot_cache_slots", 0) or 0) > 0
    if not hot_ok:
        return None
    if require_async:
        if int(flat_size) == 0:
            return None
        if not (
            callable(getattr(native_ssd, "stage_async", None))
            and callable(getattr(native_ssd, "join", None))
            and int(getattr(native_ssd, "dim", 0) or 0) > 0
        ):
            return None
    elif not callable(getattr(native_ssd, "gather_dequant_mlx_sync", None)):
        return None
    src_dt = mx.bfloat16 if src_tag == "BF16" else mx.float16
    eff_dt = src_dt if tgt_dt is None else tgt_dt
    dt_str = (
        "bfloat16"
        if eff_dt == mx.bfloat16
        else ("float16" if eff_dt == mx.float16 else None)
    )
    if dt_str is None:
        return None
    return eff_dt, dt_str


def _acquire_ple_stage_buf(
    pool: dict[tuple[Any, ...], list[mx.array]],
    key: tuple[Any, ...],
    shape: tuple[int, ...],
    dtype: mx.Dtype,
) -> mx.array:
    """Pop a retired pre-allocated unified Metal buffer or allocate one on CPU stream."""
    free = pool.get(key)
    while free:
        cand = free.pop()
        if cand.shape == shape and cand.dtype == dtype:
            return cand
    buf = mx.zeros(shape, dtype=dtype, stream=mx.cpu)
    mx.eval(buf)
    return buf


def _release_ple_stage_buf(
    pool: dict[tuple[Any, ...], list[mx.array]],
    key: tuple[Any, ...],
    buf: mx.array,
) -> None:
    """Return a unified Metal staging buffer only after GPU/GCD readers completed."""
    free = pool.get(key)
    if free is None:
        if len(pool) >= _PLE_STAGE_POOL_MAX_KEYS:
            pool.pop(next(iter(pool)))
        pool[key] = [buf]
    elif len(free) < _PLE_STAGE_POOL_SLOTS:
        free.append(buf)


def _prepare_qwen4_ple_aux_for_layer(
    text_model: Any,
    layer_index: int,
    input_ids: mx.array | Sequence[int],
    cache: list[Any],
    *,
    host_prev_np: np.ndarray | None = None,
    block_tokens: Sequence[int] | None = None,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    inner = text_model.model
    ple = inner.layers[int(layer_index)].ple
    ple_emb = ple.ple_embedding
    sidecar = getattr(ple_emb.ngram_embedding, "_sidecar", None)
    if sidecar is None:
        ids_arr = (
            mx.array([list(block_tokens)], dtype=mx.int32)
            if block_tokens is not None
            else input_ids
        )
        entry = cache[int(layer_index)]
        previous = entry[ple.NGRAM_IDX]
        embedding = ple_emb._graph_path(
            ids_arr,
            None,
            ple.NGRAM_IDX,
            prev=previous,
        )
        mx.eval(embedding)
        return embedding

    from ..kernels.ple_fast_decode import (
        _embedding_host_consts,
        _sidecar_src_tag,
        cpu_dequantize_ple_rows_np,
        fast_gather_sidecar_rows_np,
        fast_ngram_rows_np,
    )

    if block_tokens is not None:
        ids_np = np.asarray([[int(t) for t in block_tokens]], dtype=np.int64)
    elif isinstance(input_ids, mx.array):
        ids_np = np.asarray(input_ids, dtype=np.int64)
    else:
        ids_np = np.asarray([list(input_ids)], dtype=np.int64)
    if ids_np.ndim == 1:
        ids_np = ids_np.reshape(1, -1)
    B, S = int(ids_np.shape[0]), int(ids_np.shape[1])

    prev_np = _resolve_ple_layer_prev_np(
        ple, ple_emb, cache, int(layer_index), B, host_prev_np
    )

    mult_t, sizes, offs = _embedding_host_consts(ple_emb)
    rows, _new_hist = fast_ngram_rows_np(
        ids_np,
        prev_np,
        mult=mult_t,
        sizes=sizes,
        offs=offs,
        eos=int(ple_emb.eos_id),
        ngram_size=int(ple_emb.ngram_size),
        heads_per_ngram=int(ple_emb.heads_per_ngram),
    )
    flat = rows.reshape(-1)
    bits = int(sidecar.bits)
    src_tag = _sidecar_src_tag(sidecar, bits)
    tgt_dt = _ple_layer_target_dtype(text_model, ple, out_dtype)
    native_ssd = getattr(sidecar, "_native_ssd", None)
    direct = _native_ssd_direct_eligible(
        sidecar,
        native_ssd,
        bits=bits,
        flat_size=int(flat.size),
        src_tag=src_tag,
        tgt_dt=tgt_dt,
        require_async=False,
    )
    if direct is not None:
        _eff_dt, dt_str = direct
        if getattr(sidecar, "_verify_revision_on_gather", False):
            seg_table = getattr(sidecar, "_segmented_table", None)
            if seg_table is not None:
                seg_table.verify_revisions()
        flat_c = np.ascontiguousarray(flat, dtype=np.int64)
        arr = native_ssd.gather_dequant_mlx_sync(flat_c, dt_str)
        if hasattr(sidecar, "native_gathers"):
            try:
                sidecar.native_gathers += 1
            except Exception:
                pass
        with mx.stream(mx.cpu):
            emb = arr.reshape(B, S, -1)
        mx.eval(emb)
        return emb
    names = ("weight",) if bits == 0 else ("weight", "scales", "biases")
    if not getattr(sidecar, "_use_segmented_gather", False) and hasattr(
        sidecar, "_rows_matrices"
    ):
        mats = sidecar._rows_matrices(flat, names)
    else:
        mats = fast_gather_sidecar_rows_np(
            sidecar,
            flat,
            names=names,
            hot_cache=getattr(sidecar, "_flat_hot", None),
        )

    out_u16, res_dt = cpu_dequantize_ple_rows_np(
        mats["weight"],
        None if bits == 0 else mats["scales"],
        None if bits == 0 else mats["biases"],
        bits=bits,
        group_size=int(getattr(sidecar, "group_size", 1) or 1),
        dtype_tag=src_tag,
        out_dtype=tgt_dt,
    )
    reshaped_u16 = out_u16.reshape(B, S, -1)
    if res_dt == mx.float16:
        return mx.array(reshaped_u16.view(np.float16))
    emb = mx.array(reshaped_u16).view(mx.bfloat16, stream=mx.cpu)
    mx.eval(emb)
    return emb


def _prepare_qwen4_ple_aux(
    text_model: Any,
    input_ids: mx.array | Sequence[int],
    cache: list[Any],
    *,
    host_prev_np: np.ndarray | None = None,
    block_tokens: Sequence[int] | None = None,
    out_dtype: mx.Dtype | None = None,
    layer_index: int | None = None,
) -> mx.array:
    """Zero-GPU-sync host-ledger PLE aux gather + exact CPU dequantization.

    Uses ``fast_ngram_rows_np`` + sidecar ``FlatPLEHotCache`` / QD16 ``pread``
    + ``cpu_dequantize_ple_rows_np`` so SSD-backed PLE verify rounds eliminate
    the 2 extra GPU CBs and 2 GPU-CPU syncs per round while staying bit-exact
    with ``NGramEmbedding._graph_path`` for both ``bfloat16`` and ``float16``.
    """

    if layer_index is None:
        ssd_idxs = _ssd_ple_layer_indices(text_model)
        resolved_idx = ssd_idxs[0] if ssd_idxs else int(text_model.model._ple_stage_idx)
    else:
        resolved_idx = int(layer_index)
    return _prepare_qwen4_ple_aux_for_layer(
        text_model,
        resolved_idx,
        input_ids,
        cache,
        host_prev_np=host_prev_np,
        block_tokens=block_tokens,
        out_dtype=out_dtype,
    )


def _prepare_qwen4_ple_aux_by_layer(
    text_model: Any,
    input_ids: mx.array | Sequence[int],
    cache: list[Any],
    *,
    host_prev_np: np.ndarray | None = None,
    block_tokens: Sequence[int] | None = None,
    out_dtype: mx.Dtype | None = None,
) -> dict[int, mx.array]:
    """Gather SSD PLE aux embeddings keyed by layer index, deduplicating shared hashes."""
    groups = _ssd_ple_layer_groups(text_model, out_dtype=out_dtype)
    if not groups:
        return {}
    inner = text_model.model
    if block_tokens is not None:
        bsz = 1
    elif isinstance(input_ids, mx.array):
        bsz = 1 if input_ids.ndim == 1 else int(input_ids.shape[0])
    else:
        arr = np.asarray(input_ids)
        bsz = 1 if arr.ndim == 1 else int(arr.shape[0])

    result: dict[int, mx.array] = {}
    for group in groups:
        rep_idx = group[0]
        rep_emb = _prepare_qwen4_ple_aux_for_layer(
            text_model,
            rep_idx,
            input_ids,
            cache,
            host_prev_np=host_prev_np,
            block_tokens=block_tokens,
            out_dtype=out_dtype,
        )
        result[rep_idx] = rep_emb
        if len(group) == 1:
            continue
        rep_ple = inner.layers[rep_idx].ple
        rep_prev = _resolve_ple_layer_prev_np(
            rep_ple, rep_ple.ple_embedding, cache, rep_idx, bsz, host_prev_np
        )
        for other_idx in group[1:]:
            if host_prev_np is not None:
                result[other_idx] = rep_emb
                continue
            other_ple = inner.layers[other_idx].ple
            other_prev = _resolve_ple_layer_prev_np(
                other_ple, other_ple.ple_embedding, cache, other_idx, bsz, None
            )
            if np.array_equal(rep_prev, other_prev):
                result[other_idx] = rep_emb
            else:
                result[other_idx] = _prepare_qwen4_ple_aux_for_layer(
                    text_model,
                    other_idx,
                    input_ids,
                    cache,
                    host_prev_np=None,
                    block_tokens=block_tokens,
                    out_dtype=out_dtype,
                )
    return result


def _split_full_attention_installed(text_model: Any) -> bool:
    inner = getattr(text_model, "model", None)
    layers = getattr(inner, "layers", None) or ()
    full_layers = [layer for layer in layers if not getattr(layer, "is_linear", False)]
    if not full_layers:
        return False
    return all(
        getattr(type(getattr(layer, "self_attn", None)), "_mtplx_split_full_attention_installed", False)
        for layer in full_layers
    )


def _qwen4_vision_compiled_admitted(
    text_model: Any,
    vision_splice: Any | None,
    prompt_ids: Sequence[int],
) -> bool:
    """True when a widened Qwen4 vision request can run on fixed ``TensorOffsetQSACache``."""

    if vision_splice is None:
        return True
    try:
        from ..models.qwen4_exp import vision_qsa_enabled

        if not vision_qsa_enabled():
            return False
    except Exception:
        return False
    inner = getattr(text_model, "model", None)
    layers = getattr(inner, "layers", None) or ()
    qsa_layers = [layer for layer in layers if not getattr(layer, "is_linear", False)]
    if not qsa_layers or any(
        getattr(getattr(layer, "self_attn", None), "_mrope_axes", None) is None
        for layer in qsa_layers
    ):
        return False
    ratio = int(getattr(getattr(text_model, "args", None), "indexer_compress_ratio", 0) or 0)
    if ratio <= 0:
        return False
    pad_id = int(vision_splice.image_pad_token_id)
    last_pad = next(
        (idx for idx in range(len(prompt_ids) - 1, -1, -1) if int(prompt_ids[idx]) == pad_id),
        -1,
    )
    return last_pad < (len(prompt_ids) // ratio) * ratio


def _gpu_native_verify_device_ready() -> bool:
    """Return True when the active MLX device supports Metal ReplaySite verify."""
    return mx.default_device() == mx.gpu


def _mlx_apply_native_sampling_probs(
    logits_f32: mx.array,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    top_k: int = 0,
) -> mx.array:
    """Pure-MLX on-device full-vocabulary probability filter (N9 fallback parity)."""
    logits = logits_f32.astype(mx.float32)
    last_dim = int(logits.shape[-1])
    flat = logits.reshape(-1, last_dim)
    if float(temperature) <= 0.0:
        best = mx.argmax(flat, axis=-1, keepdims=True)
        idx = mx.arange(last_dim, dtype=best.dtype).reshape(1, last_dim)
        return (idx == best).astype(mx.float32).reshape(logits_f32.shape)

    scaled = flat / float(temperature)
    shifted = scaled - mx.max(scaled, axis=-1, keepdims=True)
    raw_probs = mx.softmax(shifted, axis=-1)
    mask = mx.ones_like(raw_probs, dtype=mx.bool_)

    k = int(top_k)
    if 0 < k < last_dim:
        part = mx.sort(shifted, axis=-1)
        thresh = part[:, last_dim - k : last_dim - k + 1]
        mask = mask & (shifted >= thresh)

    mp = float(min_p)
    if mp > 0.0:
        max_p = mx.max(raw_probs, axis=-1, keepdims=True)
        min_mask = raw_probs >= (max_p * mp)
        best = mx.argmax(raw_probs, axis=-1, keepdims=True)
        idx = mx.arange(last_dim, dtype=best.dtype).reshape(1, last_dim)
        mask = mask & (min_mask | (idx == best))

    tp = float(top_p)
    if 0.0 < tp < 1.0:
        masked_p = mx.where(mask, raw_probs, mx.zeros_like(raw_probs))
        order = mx.argsort(-masked_p, axis=-1)
        sorted_p = mx.take_along_axis(masked_p, order, axis=-1)
        cdf = mx.cumsum(sorted_p, axis=-1)
        keep_sorted = (cdf - sorted_p) < tp
        first_col = mx.arange(last_dim).reshape(1, last_dim) == 0
        keep_sorted = keep_sorted | first_col
        inv_order = mx.argsort(order, axis=-1)
        mask = mask & mx.take_along_axis(keep_sorted, inv_order, axis=-1)

    filtered = mx.where(mask, raw_probs, mx.zeros_like(raw_probs))
    denom = mx.sum(filtered, axis=-1, keepdims=True)
    probs = filtered / mx.maximum(denom, mx.array(1e-30, dtype=mx.float32))
    return probs.reshape(logits_f32.shape)


def _mlx_exact_speculative_verify_probs(
    target_logits_f32: mx.array,
    draft_cand_ids: mx.array,
    draft_cand_probs: mx.array,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    top_k: int = 0,
) -> dict[str, mx.array]:
    """Pure-MLX on-device full-vocab speculative verification (N9 fallback parity)."""
    vocab = int(target_logits_f32.shape[-1])
    width_r = int(draft_cand_ids.shape[-1])
    target_2d = target_logits_f32.reshape(-1, vocab)
    rows_m = int(target_2d.shape[0])
    ids_2d = draft_cand_ids.reshape(rows_m, width_r).astype(mx.int32)
    q_cand_2d = draft_cand_probs.reshape(rows_m, width_r).astype(mx.float32)

    p_full = _mlx_apply_native_sampling_probs(
        target_2d,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
    )
    q_full = mx.zeros((rows_m, vocab), dtype=mx.float32)
    row_idx = mx.broadcast_to(mx.arange(rows_m, dtype=mx.int32).reshape(rows_m, 1), (rows_m, width_r))
    valid = (ids_2d >= 0) & (ids_2d < vocab)
    safe_ids = mx.where(valid, ids_2d, mx.zeros_like(ids_2d))
    safe_q = mx.where(valid, q_cand_2d, mx.zeros_like(q_cand_2d))
    q_full = q_full.at[row_idx, safe_ids].add(safe_q)

    p_at_cand = mx.take_along_axis(p_full, safe_ids, axis=-1)
    ratio = mx.where(safe_q > 0.0, p_at_cand / mx.maximum(safe_q, 1e-30), mx.zeros_like(safe_q))
    accept_probs = mx.minimum(mx.ones_like(ratio), ratio)

    diff = mx.maximum(p_full - q_full, mx.zeros_like(p_full))
    diff_sum = mx.sum(diff, axis=-1, keepdims=True)
    residual_probs = mx.where(
        diff_sum > 0.0,
        diff / mx.maximum(diff_sum, mx.array(1e-30, dtype=mx.float32)),
        p_full,
    )
    expected_accept = mx.sum(mx.minimum(p_full, q_full), axis=-1)
    return {
        "target_probs": p_full,
        "draft_full_probs": q_full,
        "accept_probs": accept_probs,
        "residual_probs": residual_probs,
        "expected_accept": expected_accept,
    }


def _nemochonk_sampling_fns() -> tuple[Callable[..., mx.array], Callable[..., dict[str, mx.array]]]:
    """Resolve N9's on-device ``nemochonk_lm_head`` full-vocab filter & verify helpers."""
    mod = sys.modules.get("mtplx.kernels.nemochonk_lm_head")
    if mod is None:
        try:
            mod = importlib.import_module("mtplx.kernels.nemochonk_lm_head")
        except ImportError:
            mod = None
    apply_fn = getattr(mod, "apply_native_sampling_probs", None) if mod is not None else None
    verify_fn = getattr(mod, "exact_speculative_verify_probs", None) if mod is not None else None
    return (
        apply_fn if callable(apply_fn) else _mlx_apply_native_sampling_probs,
        verify_fn if callable(verify_fn) else _mlx_exact_speculative_verify_probs,
    )


def _mlx_sample_full_vocab_row(probs_1d: mx.array, u: mx.array) -> mx.array:
    """Sample one token ID on-device from a full-vocabulary FP32 probability row."""
    vocab = int(probs_1d.shape[0])
    probs = probs_1d.astype(mx.float32)
    total = mx.sum(probs)
    normed = mx.where(
        total > 0.0,
        probs / mx.maximum(total, mx.array(1e-30, dtype=mx.float32)),
        probs,
    )
    cdf = mx.cumsum(normed, axis=0)
    nz = normed > 0.0
    hits = mx.logical_and(nz, cdf > u)
    idx = mx.arange(vocab, dtype=mx.int32)
    first_hit = mx.min(mx.where(hits, idx, mx.array(vocab, dtype=mx.int32)))
    last_nz = mx.max(mx.where(nz, idx, mx.array(0, dtype=mx.int32)))
    return mx.where(first_hit < vocab, first_hit, last_nz).astype(mx.int32)


def _nemochonk_on_device_accept(
    target_logits_2d: mx.array,
    draft_ids: mx.array,
    q_ids: mx.array,
    q_probs: mx.array,
    sampler: Sampler,
    u_accept: mx.array,
    u_sample: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """On-device full-vocab speculative accept & residual draw via N9 ``nemochonk_lm_head``.

    Keeps full-vocabulary ``min_p`` filtering, ``min(1, p/q)`` rejection coins,
    residual ``max(0, p - q)`` normalization, and token selection entirely on
    device (zero host NumPy copies of ``[M, V]`` logits).

    Returns lazy ``(decision [2] int32, alpha [D] float32, finite_ok bool)``.
    """
    from ..nemochonk_draft_program import NATIVE_SAMPLER, native_min_p_probs

    logits_f32 = target_logits_2d.astype(mx.float32)
    vocab = int(logits_f32.shape[-1])
    drafts = int(draft_ids.shape[0])
    finite_ok = mx.all(mx.isfinite(logits_f32))
    temp = float(sampler.temperature)
    top_p = float(sampler.top_p)
    min_p = float(sampler.min_p)
    top_k = int(sampler.top_k)

    # Share the MTP filter on Nano's native sampler. The maximum always
    # survives min_p, so no per-row argmax or full-vocabulary ID mask is needed.
    rows = logits_f32[: drafts + 1]
    if (temp, top_p, min_p, top_k) == NATIVE_SAMPLER:
        p_all = native_min_p_probs(rows)
    else:
        apply_fn, _ = _nemochonk_sampling_fns()
        p_all = apply_fn(
            rows,
            temperature=temp,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
        )
    if drafts == 0:
        next_tok = _mlx_sample_full_vocab_row(
            p_all[0], u_sample.reshape(-1)[0].astype(mx.float32)
        )
        decision = mx.stack([mx.array(0, dtype=mx.int32), next_tok], axis=0)
        return decision, mx.zeros((0,), dtype=mx.float32), finite_ok

    p_bonus = p_all[drafts]

    d_ids = draft_ids.reshape(drafts).astype(mx.int32)
    valid_d = mx.logical_and(d_ids >= 0, d_ids < vocab)
    safe_d = mx.where(valid_d, d_ids, mx.zeros_like(d_ids))
    rows_idx = mx.arange(drafts, dtype=mx.int32)
    p_tok = mx.where(valid_d, p_all[rows_idx, safe_d], mx.zeros((drafts,), dtype=mx.float32))

    # Normalize sparse draft distributions on [drafts, W] directly and gather q(d_i).
    q_ids_i32 = q_ids.reshape(drafts, -1).astype(mx.int32)
    q_probs_f32 = mx.maximum(q_probs.reshape(drafts, -1).astype(mx.float32), mx.array(0.0, dtype=mx.float32))
    valid_q = mx.logical_and(q_ids_i32 >= 0, q_ids_i32 < vocab)
    q_w = mx.where(valid_q, q_probs_f32, mx.zeros_like(q_probs_f32))
    q_sum = mx.sum(q_w, axis=-1, keepdims=True)
    q_w = mx.where(
        q_sum > 0.0,
        q_w / mx.maximum(q_sum, mx.array(1e-30, dtype=mx.float32)),
        q_w,
    )
    match_d = mx.logical_and(valid_q, q_ids_i32 == d_ids[:, None])
    q_tok = mx.where(
        valid_d,
        mx.sum(mx.where(match_d, q_w, mx.zeros_like(q_w)), axis=-1),
        mx.zeros((drafts,), dtype=mx.float32),
    )

    ratio = mx.minimum(
        mx.array(1.0, dtype=mx.float32),
        p_tok / mx.maximum(q_tok, mx.array(1e-30, dtype=mx.float32)),
    )
    alpha = mx.where(
        q_tok > 0.0,
        ratio,
        mx.where(p_tok > 0.0, mx.array(1.0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32)),
    )
    ua = u_accept.reshape(drafts).astype(mx.float32)
    us = u_sample.reshape(-1)[0].astype(mx.float32)
    rejected = ua >= alpha
    positions = mx.arange(drafts, dtype=mx.int32)
    accepted = mx.min(mx.where(rejected, positions, mx.array(drafts, dtype=mx.int32)))

    # Materialize residual distribution ONLY for the single first-rejected row (15x less DRAM).
    rej_row = mx.minimum(accepted, mx.array(drafts - 1, dtype=mx.int32))
    p_rej = p_all[rej_row]
    q_ids_rej = q_ids_i32[rej_row]
    q_w_rej = q_w[rej_row]
    valid_rej = valid_q[rej_row]
    safe_q_rej = mx.where(valid_rej, q_ids_rej, mx.zeros_like(q_ids_rej))
    q_row_full = mx.zeros((vocab,), dtype=mx.float32).at[safe_q_rej].add(
        mx.where(valid_rej, q_w_rej, mx.zeros_like(q_w_rej))
    )
    diff_rej = mx.maximum(p_rej - q_row_full, mx.array(0.0, dtype=mx.float32))
    diff_sum = mx.sum(diff_rej)
    res_rej = mx.where(
        diff_sum > 0.0,
        diff_rej / mx.maximum(diff_sum, mx.array(1e-30, dtype=mx.float32)),
        p_rej,
    )

    is_bonus = accepted == drafts
    draw_probs = mx.where(is_bonus, p_bonus, res_rej)
    next_tok = _mlx_sample_full_vocab_row(draw_probs, us)
    decision = mx.stack([accepted.astype(mx.int32), next_tok], axis=0)
    return decision, alpha.astype(mx.float32), finite_ok


def _layer_cache_leaves(entry: Any) -> tuple[str, list[mx.array]] | None:
    cls_name = type(entry).__name__
    if cls_name == "NemoChonkGDPCache":
        leaves = list(getattr(entry, "state_leaves", ()))
        if len(leaves) != 2 or any(leaf is None for leaf in leaves):
            return None
        return "nemochonk_gdp", leaves
    if cls_name == "NemoChonkDSACache":
        if getattr(entry, "_offset_arr", None) is None:
            return None
        leaves = list(getattr(entry, "state_leaves", ()))
        if not leaves or any(leaf is None for leaf in leaves):
            return None
        return "nemochonk_dsa", leaves
    if isinstance(entry, TensorOffsetQSACache):
        leaves = entry.state_leaves
        if any(leaf is None for leaf in leaves):
            return None
        return "qsa", leaves
    if isinstance(entry, TensorOffsetKVCache):
        leaves = [entry.cache[0], entry.cache[1], entry.cache[2]]
        if any(leaf is None for leaf in leaves):
            return None
        return "full_attn", leaves
    # Paged tensor-offset caches or recurrent ArraysCache
    raw_cache = getattr(entry, "cache", None)
    if isinstance(raw_cache, list) and raw_cache:
        if any(leaf is None for leaf in raw_cache):
            return None
        kind = "paged_attn" if hasattr(entry, "block_size") else "recurrent"
        return kind, list(raw_cache)
    return None


def _make_shadow_cache(cache: list[Any], plan: list[tuple[int, str, int]]) -> list[Any]:
    from ..cache_state import (
        TensorOffsetQuantizedPagedKVCache,
        TensorOffsetVllmMetalPagedKVCache,
    )

    shadow: list[Any] = [None] * len(cache)
    for idx, kind, _n in plan:
        entry = cache[idx]
        if kind == "qsa":
            kv = TensorOffsetKVCache(
                entry.kv.cache[0],
                entry.kv.cache[1],
                entry.kv.cache[2],
                step=entry.kv.step,
            )
            twin_kv_i8 = None
            if getattr(entry, "kv_i8", None) is not None:
                from ..kernels.qsa_kv_int8_cache import SymInt8KVBank

                twin_kv_i8 = SymInt8KVBank(
                    *entry.kv_i8.leaves(),
                    step=entry.kv_i8.step,
                )
            twin = TensorOffsetQSACache(
                kv,
                entry.raw_keys,
                entry.pooled,
                compress_ratio=entry.ratio,
                rows_gather=entry.fixed_rows_gather,
                rows_gather_kv_m4=entry.rows_gather_kv_m4,
                rows_gather_enabled=entry.rows_gather_enabled,
                rows_gather_min_context=entry.rows_gather_min_context,
                fused_rows_gather_kv_m4=entry.fused_rows_gather_kv_m4,
                rope_delta=entry.rope_delta,
                capacity_bucket=entry.capacity_bucket,
                dense_bucket=entry.dense_bucket,
                dense_capacity=entry.dense_capacity,
                indexer_budget=entry.indexer_budget,
                kv_i8=twin_kv_i8,
                kv_dtype=getattr(entry, "_kv_dtype", None),
                dense_window_widths=getattr(entry, "dense_window_widths", (4,)),
            )
        elif kind == "full_attn":
            twin = TensorOffsetKVCache(
                entry.cache[0],
                entry.cache[1],
                entry.cache[2],
                step=entry.step,
                rope_delta=entry.rope_delta,
            )
        elif kind == "paged_attn":
            if isinstance(entry, TensorOffsetQuantizedPagedKVCache):
                twin = TensorOffsetQuantizedPagedKVCache(
                    key_cache=entry.cache[0],
                    value_cache=entry.cache[1],
                    offset=entry.cache[2],
                    key_scale_cache=entry.cache[3],
                    value_scale_cache=entry.cache[4],
                    block_size=entry.block_size,
                    num_blocks=entry.num_blocks,
                    kv_quant_config=entry.kv_quant_config,
                    source_dtypes=entry.source_dtypes,
                    head_dims=entry.head_dims,
                    rope_delta=entry.rope_delta,
                )
            elif isinstance(entry, TensorOffsetVllmMetalPagedKVCache):
                twin = TensorOffsetVllmMetalPagedKVCache(
                    key_cache=entry.cache[0],
                    value_cache=entry.cache[1],
                    offset=entry.cache[2],
                    block_size=entry.block_size,
                    num_blocks=entry.num_blocks,
                    rope_delta=entry.rope_delta,
                )
            else:
                raise TypeError(f"unsupported paged cache type {type(entry).__name__}")
        elif kind == "nemochonk_gdp":
            twin = type(entry)(
                num_v_heads=entry.num_v_heads,
                v_head_dim=entry.v_head_dim,
                qk_head_dim=entry.qk_head_dim,
                conv_dim=entry.conv_dim,
                conv_kernel_size=entry.conv_kernel_size,
            )
            twin.ssm_state = entry.ssm_state
            twin.conv_state = entry.conv_state
            twin.offset = int(entry.offset)
        elif kind == "nemochonk_dsa":
            twin = type(entry)(
                head_dim=entry.head_dim,
                index_head_dim=entry.index_head_dim,
                fp8_kv_cache=entry.fp8_kv_cache,
                fp8_indexer=entry.fp8_indexer,
                kv_group_size=entry.kv_group_size,
                step=entry.step,
            )
            twin.kv_cache = entry.kv_cache
            twin.idx_k_cache = entry.idx_k_cache
            twin._offset_arr = entry._offset_arr
            twin._has_idx_leaf = entry.idx_k_cache is not None
            twin._tensor_offset_mode = True
            twin._offset = int(entry.offset)
            twin.idx_offset = int(entry.idx_offset)
        else:
            twin = type(entry)(len(entry.cache))
            for slot, leaf in enumerate(entry.cache):
                twin[slot] = leaf
        shadow[idx] = twin

    try:
        from ..attention_split import link_cache_mask_group

        link_cache_mask_group(shadow)
    except Exception:
        pass
    return shadow


def _clear_shadow_refs(shadow: list[Any] | None, plan: list[tuple[int, str, int]]) -> None:
    if not shadow:
        return
    for idx, kind, n_leaves in plan:
        entry = shadow[idx]
        if entry is None:
            continue
        if kind in ("qsa", "nemochonk_gdp", "nemochonk_dsa"):
            entry.clear_shadow_leaves()
        else:
            for slot in range(n_leaves):
                entry.cache[slot] = None
        if getattr(entry, "_mtplx_verify_rows", None) is not None:
            entry._mtplx_verify_rows = None
        if getattr(entry, "_mtplx_verify_ple", None) is not None:
            entry._mtplx_verify_ple = None


def _rebind_live_cache(
    cache: list[Any],
    plan: list[tuple[int, str, int]],
    state_out: Sequence[mx.array],
) -> None:
    pos = 0
    for idx, kind, n_leaves in plan:
        entry = cache[idx]
        if kind in ("qsa", "nemochonk_gdp", "nemochonk_dsa"):
            entry.set_state_leaves(state_out[pos : pos + n_leaves])
        elif kind in ("full_attn", "paged_attn"):
            for slot in range(n_leaves):
                entry.cache[slot] = state_out[pos + slot]
            if hasattr(entry, "rollback_state"):
                for slot in range(len(entry.rollback_state)):
                    entry.rollback_state[slot] = None
        else:
            for slot in range(n_leaves):
                entry.cache[slot] = state_out[pos + slot]
        pos += n_leaves


def _state_windows(
    plan: list[tuple[int, str, int]],
    first_input: int,
    first_output: int,
    width: int,
) -> list[StateWindow]:
    """In-place bank windows for ``ReplaySite`` first-use bit checks."""

    windows: list[StateWindow] = []
    in_pos = int(first_input)
    out_pos = int(first_output)
    for _idx, kind, n_leaves in plan:
        if kind == "qsa" and n_leaves == 5:
            offset = in_pos + 2
            windows.extend(
                (
                    (in_pos, 2, offset, int(width), out_pos),
                    (in_pos + 1, 2, offset, int(width), out_pos + 1),
                    (in_pos + 3, 1, offset, int(width), out_pos + 3),
                )
            )
        elif kind == "qsa" and n_leaves == 7:
            offset = in_pos + 4
            windows.extend(
                (
                    (in_pos, 1, offset, int(width), out_pos),
                    (in_pos + 1, 1, offset, int(width), out_pos + 1),
                    (in_pos + 2, 1, offset, int(width), out_pos + 2),
                    (in_pos + 3, 1, offset, int(width), out_pos + 3),
                    (in_pos + 5, 1, offset, int(width), out_pos + 5),
                )
            )
        elif kind == "full_attn" and n_leaves == 3:
            offset = in_pos + 2
            windows.extend(
                (
                    (in_pos, 2, offset, int(width), out_pos),
                    (in_pos + 1, 2, offset, int(width), out_pos + 1),
                )
            )
        elif kind == "nemochonk_dsa" and n_leaves == 3:
            offset = in_pos + 2
            windows.extend(
                (
                    (in_pos, 1, offset, int(width), out_pos),
                    (in_pos + 1, 1, offset, int(width), out_pos + 1),
                )
            )
        elif kind == "nemochonk_dsa" and n_leaves == 2:
            offset = in_pos + 1
            windows.append((in_pos, 1, offset, int(width), out_pos))
        in_pos += int(n_leaves)
        out_pos += int(n_leaves)
    return windows


@dataclass(frozen=True)
class VerifyStepResult:
    logits: mx.array  # [M, vocab]
    taps: mx.array  # [M, len(tap_layers) * hidden]
    route: str  # "native" | "compiled" | "eager"
    greedy_ids: mx.array | None = None
    greedy_bad: mx.array | None = None
    read_out: tuple[mx.array, ...] = ()
    read_plan: tuple[int, float, bool] | None = None
    fused_accept_decision: mx.array | None = None
    fused_accept_ok: mx.array | None = None


def _hybrid_conv_tape_supported(inner: Any) -> bool:
    if os.environ.get("MTPLX_CAPTURE_CUSTOM_KERNEL") is not None:
        return False
    if mx.default_device() != mx.gpu:
        return False
    layers = getattr(inner, "layers", ())
    saw_linear = False
    for layer in layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        saw_linear = True
        if int(getattr(gdn, "head_k_dim", 0) or 0) != 128 or int(getattr(gdn, "head_v_dim", 0) or 0) != 128:
            return False
    return saw_linear


_DEFERRED_GDN_ENV = "MTPLX_BLOCK_DRAFTER_DEFERRED_GDN"
_DYNAMIC_WIDTH_ENV = "MTPLX_BLOCK_DRAFTER_DYNAMIC_WIDTH"
_WIDTH_EMA_ATTR = "_mtplx_block_draft_width_ema"
_DEFERRED_ZERO_CACHE_ATTR = "_mtplx_block_draft_deferred_zeros"
_DEFERRED_KEEP_CACHE_ATTR = "_mtplx_block_draft_deferred_keeps"


def _chain_step_confidences(
    proposal: Any,
    drafts: Sequence[int],
    *,
    temperature: float = 1.0,
) -> list[float]:
    """Return drafter conditional probabilities ``p_0..p_{D-1}`` along ``drafts``."""

    candidates = np.asarray(proposal.candidates)
    table = np.asarray(proposal.transitions)
    n_rows = min(len(drafts), int(candidates.shape[0]))
    temp = float(temperature) if float(temperature) > 0.0 else 1.0
    probs_out: list[float] = []
    sender = 0
    for row in range(n_rows):
        tok = int(drafts[row])
        cand_row = candidates[row]
        hits = np.flatnonzero(cand_row == tok)
        if hits.size == 0:
            probs_out.append(0.0)
            break
        pick = int(hits[0])
        logits = table[row, sender].astype(np.float64)
        if temp != 1.0:
            logits = logits / temp
        m = float(np.max(logits))
        ex = np.exp(logits - m)
        total = float(np.sum(ex))
        p_i = float(ex[pick] / total) if total > 0.0 else 0.0
        probs_out.append(max(0.0, min(1.0, p_i)))
        sender = pick
    return probs_out


def _expected_tokens_for_width(step_probs: Sequence[float], width: int) -> float:
    """Expected committed tokens (1 bonus + accepted prefix) for verify width ``M``."""

    n_drafts = max(0, min(len(step_probs), int(width) - 1))
    ev = 1.0
    surv = 1.0
    for i in range(n_drafts):
        surv *= float(step_probs[i])
        ev += surv
    return ev


def _choose_dynamic_verify_width(
    proposal: Any,
    drafts: Sequence[int],
    *,
    block_size: int,
    remaining_tokens: int,
    cost_short_ms: float,
    cost_full_ms: float,
    temperature: float,
    short_width: int = 4,
) -> int:
    """Select ``short_width`` or ``block_size`` maximizing expected tokens/sec."""

    if int(block_size) <= int(short_width) or int(short_width) < 2:
        return int(block_size)
    if int(remaining_tokens) <= int(short_width):
        return int(short_width)
    step_probs = _chain_step_confidences(proposal, drafts, temperature=temperature)
    ev_short = _expected_tokens_for_width(step_probs, short_width)
    ev_full = _expected_tokens_for_width(step_probs, block_size)
    tps_short = ev_short / max(1e-3, float(cost_short_ms))
    tps_full = ev_full / max(1e-3, float(cost_full_ms))
    return int(short_width) if tps_short > tps_full else int(block_size)


def _resolve_deferred_gdn_specs(
    inner: Any,
    plan: list[tuple[int, str, int]],
    cache: list[Any],
) -> list[tuple[int, Any]] | None:
    """Return ``[(layer_idx, gdn_module), ...]`` if every linear layer supports packed deferred GDN."""

    layers = getattr(inner, "layers", None)
    if not layers:
        return None
    try:
        from ..kernels import gdn_deferred_verify
    except Exception:
        return None

    specs: list[tuple[int, Any]] = []
    for layer_idx, _kind, _n_leaves in plan:
        if layer_idx >= len(layers):
            return None
        layer = layers[layer_idx]
        if not getattr(layer, "is_linear", False):
            continue
        gdn = getattr(layer, "linear_attn", None)
        fused = getattr(gdn, "in_proj_fused", None) if gdn is not None else None
        if gdn is None or fused is None:
            return None
        hv = int(getattr(gdn, "num_v_heads", 0) or 0)
        hk = int(getattr(gdn, "num_k_heads", 0) or 0)
        hd = int(getattr(gdn, "head_v_dim", 0) or 0)
        if not gdn_deferred_verify.geometry_supported(hv, hk, hd):
            return None
        v_dim = hv * hd
        c = 2 * hk * hd + v_dim
        if (
            not hasattr(fused, "weight")
            or not hasattr(fused, "scales")
            or not hasattr(fused, "biases")
            or list(getattr(fused, "_splits", ())) != [c, c + v_dim, c + v_dim + hv]
            or int(fused.weight.shape[0]) != c + v_dim + 2 * hv
        ):
            return None
        entry = cache[layer_idx]
        if not hasattr(entry, "cache") or len(entry.cache) < 2:
            return None
        if entry.cache[0] is None or entry.cache[1] is None:
            return None
        specs.append((layer_idx, gdn))
    return specs if specs else None


def _warm_deferred_gdn_tables(rt: Any, specs: list[tuple[int, Any]]) -> None:
    """Warm deferred-GDN lookup tables once per runtime without caching donated arrays."""

    warm_set = getattr(rt, _DEFERRED_ZERO_CACHE_ATTR, None)
    if not isinstance(warm_set, set):
        warm_set = set()
        try:
            setattr(rt, _DEFERRED_ZERO_CACHE_ATTR, warm_set)
        except Exception:
            pass
    dtypes: set[mx.Dtype] = set()
    gate_types: set[str] = set()
    for _idx, gdn in specs:
        dtypes.add(gdn.conv1d.weight.dtype)
        gate_types.add(str(getattr(gdn, "output_gate_type", "sigmoid")))
    if not dtypes:
        return
    key = (tuple(sorted(str(d) for d in dtypes)), tuple(sorted(gate_types)))
    if key in warm_set:
        return
    from ..kernels import gdn_deferred_verify
    from ..kernels.launch_cuts import COMPILED

    gdn_deferred_verify.warm_tables(tuple(dtypes), (COMPILED,), tuple(gate_types))
    gdn_deferred_verify.serving_threads()
    warm_set.add(key)


def _get_or_build_deferred_zero_captures(
    rt: Any,
    specs: list[tuple[int, Any]],
    *,
    prev_max: int,
) -> list[tuple[mx.array, mx.array, mx.array]]:
    """Build fresh single-owner zero packed captures ``(proj, k, v)`` of width ``prev_max``.

    Never caches the returned arrays on ``rt``: native ReplaySite programs may donate
    ``deferred_prev_flat`` inputs in place into same-shape outputs (``alias_input``),
    so passing persistently cached zero arrays on ``pending_keep == 0`` (round 1 or
    after an adaptive width-switch flush) aliases outputs onto the cache and causes
    ``state_shared`` refusals on the following round.
    """

    from ..kernels import gdn_deferred_verify

    _warm_deferred_gdn_tables(rt, specs)
    caps: list[tuple[mx.array, mx.array, mx.array]] = []
    leaves: list[mx.array] = []
    for _idx, gdn in specs:
        dtype = gdn.conv1d.weight.dtype
        cap = gdn_deferred_verify.empty_packed_capture(
            int(prev_max),
            hv=int(gdn.num_v_heads),
            hk=int(gdn.num_k_heads),
            hd=int(gdn.head_v_dim),
            dtype=dtype,
            batched=True,
        )
        t3 = (cap.proj, cap.k, cap.v)
        caps.append(t3)
        leaves.extend(t3)
    if leaves:
        mx.eval(*leaves)
    return caps


def _get_or_build_deferred_keep_arrays(rt: Any, max_keep: int) -> dict[int, mx.array]:
    """Return cached ``[1]`` int32 scalar arrays for ``prev_keep in 0..max_keep``."""

    cached = getattr(rt, _DEFERRED_KEEP_CACHE_ATTR, None)
    if not isinstance(cached, dict):
        cached = {}
        try:
            setattr(rt, _DEFERRED_KEEP_CACHE_ATTR, cached)
        except Exception:
            pass
    missing = [k for k in range(int(max_keep) + 1) if k not in cached]
    if missing:
        new_arrs = {k: mx.array([k], dtype=mx.int32) for k in missing}
        mx.eval(*new_arrs.values())
        cached.update(new_arrs)
    return cached


_BLOCK_DRAFT_LIFECYCLE_REASONS = frozenset({"warming", "key_new", "recording", "verifying"})


def _site_non_native_reason(
    site: Any,
    ticket: Any,
    *,
    has_capture_schema: bool = True,
) -> str:
    """Extract the ReplaySite's actual non-native reason for a compiled fallback round."""
    if ticket is not None:
        kind = str(getattr(ticket, "kind", "") or "").strip().lower()
        if kind == "record":
            return "recording"
        if kind in ("verify", "shadow"):
            return "verifying"
        reason = str(getattr(ticket, "reason", "") or "").strip()
        if reason:
            return reason
    if site is None:
        return "no_site"
    if not has_capture_schema:
        return "no_capture_schema"
    last = str(getattr(site, "last_decline", "") or "").strip()
    return last or "unattributed"


def _classify_block_draft_decline(stage: str, reason: str) -> tuple[str, bool]:
    """Map a site reason to ``(decline_counter_key, is_lifecycle_transition)``."""
    clean = str(reason or "").strip() or "unattributed"
    if clean in _BLOCK_DRAFT_LIFECYCLE_REASONS:
        return f"block_draft_{stage}_compiled", True
    return f"block_draft_{stage}_{clean}", False


def _snapshot_site_fallback(site: Any) -> dict[str, int]:
    fb = getattr(site, "counters", {}).get("fallback")
    if not isinstance(fb, dict):
        return {}
    return {str(k): int(v or 0) for k, v in fb.items() if int(v or 0) > 0}


def _merge_propose_site_fallback_delta(
    site: Any,
    before: dict[str, int],
    decline_reasons: dict[str, int],
    lifecycle_reasons: dict[str, int],
) -> None:
    after = _snapshot_site_fallback(site)
    for reason, cnt_after in after.items():
        delta = cnt_after - int(before.get(reason, 0))
        if delta <= 0:
            continue
        key, is_life = _classify_block_draft_decline("propose", reason)
        decline_reasons[key] = decline_reasons.get(key, 0) + delta
        if is_life:
            lifecycle_reasons[reason] = lifecycle_reasons.get(reason, 0) + delta


def _default_block_draft_adapter_reasons(adapter: Any) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    return (
        dict(getattr(adapter, "verify_decline_reasons", None) or {}),
        dict(getattr(adapter, "propose_decline_reasons", None) or {}),
        dict(getattr(adapter, "verify_site_lifecycle", None) or {}),
        dict(getattr(adapter, "propose_site_lifecycle", None) or {}),
    )


class _BlockDraftAdapterReasonMixin:
    def _note_verify_decline(self, reason: str) -> None:
        v_key, is_life = _classify_block_draft_decline("verify", reason)
        v_map = getattr(self, "verify_decline_reasons", None)
        if v_map is None:
            v_map = {}
            self.verify_decline_reasons = v_map
        v_map[v_key] = v_map.get(v_key, 0) + 1
        if is_life:
            vl_map = getattr(self, "verify_site_lifecycle", None)
            if vl_map is None:
                vl_map = {}
                self.verify_site_lifecycle = vl_map
            vl_map[reason] = vl_map.get(reason, 0) + 1

    def _note_site_non_native(
        self,
        site: Any,
        ticket: Any,
        *,
        fused: bool,
        has_capture_schema: bool = True,
    ) -> str:
        reason = _site_non_native_reason(
            site, ticket, has_capture_schema=has_capture_schema
        )
        v_key, is_life = _classify_block_draft_decline("verify", reason)
        v_map = getattr(self, "verify_decline_reasons", None)
        if v_map is None:
            v_map = {}
            self.verify_decline_reasons = v_map
        v_map[v_key] = v_map.get(v_key, 0) + 1
        if is_life:
            vl_map = getattr(self, "verify_site_lifecycle", None)
            if vl_map is None:
                vl_map = {}
                self.verify_site_lifecycle = vl_map
            vl_map[reason] = vl_map.get(reason, 0) + 1
        if fused:
            p_key, _ = _classify_block_draft_decline("propose", reason)
            p_map = getattr(self, "propose_decline_reasons", None)
            if p_map is None:
                p_map = {}
                self.propose_decline_reasons = p_map
            p_map[p_key] = p_map.get(p_key, 0) + 1
            if is_life:
                pl_map = getattr(self, "propose_site_lifecycle", None)
                if pl_map is None:
                    pl_map = {}
                    self.propose_site_lifecycle = pl_map
                pl_map[reason] = pl_map.get(reason, 0) + 1
        return reason


class BlockDraftTargetAdapter(_BlockDraftAdapterReasonMixin):
    """Unified prefill + compiled/native multi-width verify adapter for block drafting.

    Supports both widened hyper-connection hybrids (``hc_count > 1``, e.g.
    Qwen4-35B-A3B) and dense/MoE hybrid trunks (``hc_count == 1``, e.g.
    Qwen3.8-27B), with full vision splice / ``rope_delta`` and S-Mode support.
    """

    _cached_ple_groups: tuple[tuple[int, ...], ...] | None = None
    _cached_ple_helpers: tuple[Any, Any, Any] | None = None
    _cached_min_cap: int = 0
    _cap_epoch: int = 0
    _pending_verify_finalize: Callable[[], None] | None = None
    _verify_layout_trusted: bool = False
    _verify_layout_gen: int = 0
    _round_layout_trusted: bool = False
    _round_layout_gen: int = 0
    _round_last_ring_id: int = 0
    _round_windows_cache: dict[tuple[int, int, int], Any] | None = None
    _verify_fast_layout_cache: FastLayoutCache | None = None
    _round_fast_layout_cache: FastLayoutCache | None = None
    _cap_sig_cache: dict[tuple[int | None, int], tuple[Any, ...]] | None = None
    _dirty_commit_offsets: list[mx.array] | None = None

    def __init__(
        self,
        rt: Any,
        *,
        tap_layers: Sequence[int],
        block_size: int,
        vision_splice: Any | None = None,
        smode_session: Any | None = None,
        compiled_verify: bool | None = None,
        native_verify: bool | None = None,
        verify_quiet: bool | None = None,
        tap_mode: str | None = None,
    ) -> None:
        self.rt = rt
        self.text_model = _text_model_of(rt)
        self.inner = self.text_model.model
        self.tap_layers = tuple(int(x) for x in tap_layers)
        self.block_size = int(block_size)
        self.vision_splice = vision_splice
        self.smode_session = smode_session

        args = getattr(self.text_model, "args", None)
        self.is_nemochonk = _is_nemochonk_model(self.text_model)
        if self.is_nemochonk:
            from ..models.nemochonk import resolve_nemochonk_dflash_tap_mode

            self.tap_mode: str | None = resolve_nemochonk_dflash_tap_mode(tap_mode)
        else:
            self.tap_mode = tap_mode
        self.hc_count = int(getattr(args, "hc_count", 1) or 1)
        self.is_widened = (self.hc_count > 1) and not self.is_nemochonk
        self.hidden_size = int(
            getattr(args, "hidden_size", 0)
            or self.inner.embed_tokens(mx.array([[0]], dtype=mx.int32)).shape[-1]
        )
        self.vocab_size = int(
            getattr(args, "vocab_size", 0)
            or self.inner.embed_tokens.weight.shape[0]
        )

        self._compiled_enabled = (
            _env_flag(VERIFY_COMPILED_SWITCH, default=True)
            if compiled_verify is None
            else bool(compiled_verify)
        )
        self._native_enabled = (
            _env_flag(VERIFY_NATIVE_SWITCH, default=True)
            if native_verify is None
            else bool(native_verify)
        )
        self._verify_quiet_override = verify_quiet

        self._vision_scope_factory, self.rope_delta = _vision_rope_scope_and_delta(
            vision_splice
        )
        # Unify text (delta=0) and vision (delta=k) onto one rope_delta graph input
        # on widened Qwen4 trunks so image turns share the pre-warmed native program.
        self._rope_delta_arr: mx.array | None = (
            as_rope_delta(0 if self.rope_delta is None else self.rope_delta)
            if self.is_widened
            else (as_rope_delta(self.rope_delta) if self.rope_delta is not None else None)
        )
        if self._rope_delta_arr is not None:
            mx.eval(self._rope_delta_arr)

        self.cache: list[Any] = []
        self.length: int = 0
        self._pending: tuple[str, Any, int] | None = None

        self._can_compile_verify = False
        self._state_plan: list[tuple[int, str, int]] = []
        self._shadow: list[Any] | None = None
        compiled_cache = getattr(rt, _COMPILED_CACHE_ATTR, None)
        if not isinstance(compiled_cache, OrderedDict):
            compiled_cache = (
                OrderedDict(compiled_cache)
                if isinstance(compiled_cache, dict)
                else OrderedDict()
            )
            try:
                setattr(rt, _COMPILED_CACHE_ATTR, compiled_cache)
            except Exception:
                pass
        self._compiled_programs: OrderedDict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = (
            compiled_cache
        )
        round_cache = getattr(rt, _ROUND_PROGRAMS_ATTR, None)
        if not isinstance(round_cache, OrderedDict):
            round_cache = (
                OrderedDict(round_cache)
                if isinstance(round_cache, dict)
                else OrderedDict()
            )
            try:
                setattr(rt, _ROUND_PROGRAMS_ATTR, round_cache)
            except Exception:
                pass
        self._round_programs: OrderedDict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = (
            round_cache
        )
        self._ple_arange_cache: dict[int, mx.array] = {}
        if (
            self.smode_session is not None
            and self.is_widened
            and _smode_q4_verify_packs_admitted(self.rt, self.text_model)
        ):
            try:
                from ..kernels.nax_verify_qmm import install_smode_q4_verify_packs

                install_smode_q4_verify_packs(self.rt, group_size=64)
            except Exception:
                pass

        self._verify_site: ReplaySite | None = None
        self.qsa_kv_int8_active: bool = False
        self.qsa_kv_int8_layers: int = 0
        self._target_stream_dtype: mx.Dtype | None = _detect_target_stream_dtype(
            self.text_model
        )
        raw_ctx = getattr(args, "max_position_embeddings", None) or getattr(
            self.rt, "max_context_tokens", None
        )
        self._context_window: int | None = (
            int(raw_ctx) if isinstance(raw_ctx, (int, np.integer)) and int(raw_ctx) > 0 else None
        )
        self._has_ssd_ple: bool = bool(
            self.is_widened and _needs_qwen4_sidecar_aux(self.text_model)
        )
        self._ple_host_hist: np.ndarray | None = None
        self._ple_context_len: int = 0
        self._ple_eos_id: int = 0
        self._last_verify_block_tokens: list[int] | None = None
        self.ple_anchor_prefetches: int = 0
        self.ple_async_overlaps: int = 0
        self._ple_stage_pool: dict[tuple[Any, ...], list[mx.array]] = {}
        self._ple_anchor_pool: dict[tuple[Any, ...], list[mx.array]] = {}
        self._pending_ple_anchor: list[tuple[Any, Any, tuple[Any, ...], mx.array]] = []
        self._pending_ple_aux_job: tuple[
            tuple[int, ...],
            bytes,
            tuple[tuple[int, ...], ...],
            list[tuple[tuple[int, ...], Any, Any, Any, tuple[Any, ...], mx.array]],
        ] | None = None
        if self._has_ssd_ple:
            try:
                ssd_idxs = _ssd_ple_layer_indices(self.text_model)
                first_ple_idx = ssd_idxs[0] if ssd_idxs else int(self.inner._ple_stage_idx)
                ple_emb = self.inner.layers[first_ple_idx].ple.ple_embedding
                self._ple_context_len = int(
                    getattr(ple_emb, "context_len", 0)
                    or max(0, int(getattr(ple_emb, "ngram_size", 3) or 3) - 1)
                )
                self._ple_eos_id = int(getattr(ple_emb, "eos_id", 0))
            except Exception:
                self._ple_context_len = 0
                self._ple_eos_id = 0

        # Deferred GDN commit state (widened Qwen4 trunks with fused GDN in_proj).
        self._deferred_gdn_enabled: bool = False
        self._deferred_gdn_specs: list[tuple[int, Any]] = []
        self._deferred_zero_captures: list[tuple[mx.array, mx.array, mx.array]] = []
        self._deferred_prev_captures: list[tuple[mx.array, mx.array, mx.array]] = []
        self._deferred_prev_width: int = 0
        self._deferred_pending_keep: int = 0
        self._deferred_keep_arrays: dict[int, mx.array] = {}
        self._pending_deferred_caps: list[tuple[mx.array, mx.array, mx.array]] | None = None
        self._deferred_ple_enabled: bool = False
        self._deferred_ple_specs: list[tuple[int, int, int, int, mx.Dtype]] = []
        self._deferred_ple_zero_captures: list[tuple[mx.array, mx.array]] = []
        self._deferred_ple_zero_captures_by_width: dict[int, list[tuple[mx.array, mx.array]]] = {}
        self._deferred_ple_prev_captures: list[tuple[mx.array, mx.array]] = []
        self._pending_deferred_ple_caps: list[tuple[mx.array, mx.array]] | None = None
        self._has_ple_layers: bool = any(
            getattr(layer, "ple", None) is not None for layer in self.inner.layers
        )
        self._qsa_trim_entries: list[Any] = []
        self._round_windows_cache: dict[tuple[int, int, int], Any] = {}
        self._verify_fast_layout_cache = FastLayoutCache(max_entries=16)
        self._round_fast_layout_cache = FastLayoutCache(max_entries=16)
        self._verify_layout_trusted: bool = False
        self._verify_layout_gen: int = 0
        self._round_layout_trusted: bool = False
        self._round_layout_gen: int = 0
        self._round_last_ring_id: int = 0
        self._scalar_i32_slots: dict[Any, mx.array] = {}
        self._cached_ple_groups: tuple[tuple[int, ...], ...] | None = None
        self._cached_ple_helpers: tuple[Any, Any, Any] | None = None
        self._cached_min_cap: int = 0
        self._cap_epoch: int = 0
        self._cap_sig_cache: dict[tuple[int | None, int], tuple[Any, ...]] = {}
        self._pending_verify_finalize: Callable[[], None] | None = None
        self._dirty_commit_offsets: list[mx.array] = []

        # Telemetry counters
        self.native_verify_rounds: int = 0
        self.compiled_verify_rounds: int = 0
        self.eager_verify_rounds: int = 0
        self.verify_decline_reasons: dict[str, int] = {}
        self.propose_decline_reasons: dict[str, int] = {}
        self.verify_site_lifecycle: dict[str, int] = {}
        self.propose_site_lifecycle: dict[str, int] = {}
        self.deferred_gdn_rounds: int = 0
        self.fused_round_rounds: int = 0
        self.fused_round_native_rounds: int = 0
        self.prefill_chunks_total: int = 0
        self.prefill_native_steps = 0
        self.prefill_chunks_tap_skipped: int = 0
        self.prefill_chunks_logits_dropped: int = 0
        self.prefill_tap_rows_captured: int = 0
        self.prefill_tap_rows_skipped: int = 0
        self.prefill_tokens_completed: int = 0
        raw_tap_mode = (os.environ.get(_TAP_MODE_ENV) or "next_attn_hc").strip().lower()
        self.tap_capture_mode: str = (
            raw_tap_mode if raw_tap_mode in ("next_attn_hc", "stream_mean") else "next_attn_hc"
        )

    def _tap_rows(self, tap: mx.array, layer_idx: int) -> mx.array:
        if self.is_widened:
            return reduce_widened_tap(
                self.inner,
                layer_idx,
                tap,
                hidden_size=self.hidden_size,
                mode=self.tap_capture_mode,
            )
        return tap

    def _init_ple_host_hist(self, prompt_ids: Sequence[int]) -> None:
        if not self._has_ssd_ple or self._ple_context_len <= 0:
            self._ple_host_hist = None
            return
        ctx = self._ple_context_len
        tail = [int(t) for t in prompt_ids[-ctx:]] if prompt_ids else []
        if len(tail) < ctx:
            tail = [self._ple_eos_id] * (ctx - len(tail)) + tail
        self._ple_host_hist = np.asarray([tail], dtype=np.int64)

    def _advance_ple_host_hist(self, committed_tokens: Sequence[int]) -> None:
        if not self._has_ssd_ple or self._ple_context_len <= 0 or not committed_tokens:
            return
        ctx = self._ple_context_len
        if self._ple_host_hist is None:
            prev = [self._ple_eos_id] * ctx
        else:
            prev = self._ple_host_hist[0].tolist()
        merged = (prev + [int(t) for t in committed_tokens])[-ctx:]
        self._ple_host_hist = np.asarray([merged], dtype=np.int64)

    def _shared_ple_arange(self, length: int) -> mx.array:
        n = int(length)
        arr = self._ple_arange_cache.get(n)
        if arr is None:
            arr = mx.arange(n, dtype=mx.int32)
            mx.eval(arr)
            self._ple_arange_cache[n] = arr
        return arr

    def _invalidate_layout_caches(self) -> None:
        self._verify_layout_trusted = False
        self._verify_layout_gen += 1
        self._round_layout_trusted = False
        self._round_layout_gen += 1
        self._round_last_ring_id = 0
        self._cached_min_cap = 0
        self._cap_epoch += 1
        if self._cap_sig_cache is not None:
            self._cap_sig_cache.clear()
        if self._verify_fast_layout_cache is not None:
            self._verify_fast_layout_cache.invalidate()
        if self._round_fast_layout_cache is not None:
            self._round_fast_layout_cache.invalidate()

    def _get_ssd_ple_layer_groups(self) -> tuple[tuple[int, ...], ...]:
        cached = self._cached_ple_groups
        if cached is not None:
            return cached
        groups = _ssd_ple_layer_groups(
            self.text_model, out_dtype=self._target_stream_dtype
        )
        self._cached_ple_groups = groups
        return groups

    def _get_ple_decode_helpers(self) -> tuple[Any, Any, Any]:
        cached = self._cached_ple_helpers
        if cached is not None:
            return cached
        from ..kernels.ple_fast_decode import (
            _embedding_host_consts,
            _sidecar_src_tag,
            fast_ngram_rows_np,
        )

        helpers = (_embedding_host_consts, _sidecar_src_tag, fast_ngram_rows_np)
        self._cached_ple_helpers = helpers
        return helpers

    def finalize_pending_verify(self) -> None:
        """Complete any deferred post-verify cache rebind/ticket finish/PLE pool recycle."""

        fn = self._pending_verify_finalize
        if fn is None:
            return
        self._pending_verify_finalize = None
        fn()

    def _drain_ple_anchor(self) -> None:
        """Join any in-flight anchor ``stage_async`` tasks and recycle their staging buffers."""
        pending = self._pending_ple_anchor
        if not pending:
            return
        self._pending_ple_anchor = []
        for native_ssd, nh, pool_key, buf in pending:
            ok = False
            try:
                native_ssd.join(nh)
                ok = True
            except Exception:
                pass
            if ok:
                _release_ple_stage_buf(self._ple_anchor_pool, pool_key, buf)

    def cancel_pending_ple_aux(self) -> None:
        """Drain and discard all in-flight SSD n-gram async tasks (zero UAF/aliasing)."""
        job = self._pending_ple_aux_job
        self._pending_ple_aux_job = None
        if job is not None:
            _toks, _prev_b, _groups, items = job
            for _grp, _sidecar, native_ssd, nh, pool_key, buf in items:
                ok = False
                try:
                    native_ssd.join(nh)
                    ok = True
                except Exception:
                    pass
                if ok:
                    _release_ple_stage_buf(self._ple_stage_pool, pool_key, buf)
        self._drain_ple_anchor()

    def start_ple_aux_async(self, block_tokens: Sequence[int]) -> bool:
        """Kick non-blocking ``PleSsdTable.stage_async`` for ``block_tokens`` into pre-allocated
        unified Metal buffers right after drafter ``propose`` returns.

        Overlaps NVMe ``pread`` + NEON dequantization with host accept-arg build and
        verify-input setup before ``block_draft.verify`` submits.
        """
        self.cancel_pending_ple_aux()
        if (
            not self._has_ssd_ple
            or self._ple_host_hist is None
            or not _env_flag(_SSD_ASYNC_OVERLAP_ENV, default=True)
        ):
            return False
        tok_tuple = tuple(int(t) for t in block_tokens)
        if not tok_tuple:
            return False
        groups = self._get_ssd_ple_layer_groups()
        if not groups:
            return False
        _embedding_host_consts, _sidecar_src_tag, fast_ngram_rows_np = (
            self._get_ple_decode_helpers()
        )

        ids_np = np.asarray([tok_tuple], dtype=np.int64)
        bsz, seq_len = 1, len(tok_tuple)
        prev_raw = self._ple_host_hist
        prev_np = (
            prev_raw
            if (isinstance(prev_raw, np.ndarray) and prev_raw.dtype == np.int64 and prev_raw.ndim == 2)
            else np.asarray(prev_raw, dtype=np.int64).reshape(1, -1)
        )
        prev_bytes = _prev_hist_bytes(prev_np)
        launched: list[tuple[tuple[int, ...], Any, Any, Any, tuple[Any, ...], mx.array]] = []
        try:
            for grp in groups:
                rep_idx = grp[0]
                ple = self.inner.layers[rep_idx].ple
                ple_emb = ple.ple_embedding
                sidecar = getattr(ple_emb.ngram_embedding, "_sidecar", None)
                if sidecar is None or int(prev_np.shape[0]) != bsz or int(prev_np.shape[1]) != int(ple_emb.context_len):
                    raise TypeError("ineligible_group")
                bits = int(sidecar.bits)
                src_tag = _sidecar_src_tag(sidecar, bits)
                tgt_dt = _ple_layer_target_dtype(
                    self.text_model, ple, self._target_stream_dtype
                )
                native_ssd = getattr(sidecar, "_native_ssd", None)
                n_heads = int(
                    getattr(ple_emb, "ngram_heads", 0)
                    or (int(ple_emb.ngram_size) - 1) * int(ple_emb.heads_per_ngram)
                )
                est_rows = bsz * seq_len * n_heads
                direct = _native_ssd_direct_eligible(
                    sidecar,
                    native_ssd,
                    bits=bits,
                    flat_size=est_rows,
                    src_tag=src_tag,
                    tgt_dt=tgt_dt,
                    require_async=True,
                )
                if direct is None:
                    raise TypeError("ineligible_native_async")
                if getattr(sidecar, "_verify_revision_on_gather", False):
                    seg_table = getattr(sidecar, "_segmented_table", None)
                    if seg_table is not None:
                        seg_table.verify_revisions()
                eff_dt, dt_str = direct
                row_dim = int(native_ssd.dim)
                mult_t, sizes, offs = _embedding_host_consts(ple_emb)
                rows, _new_hist = fast_ngram_rows_np(
                    ids_np,
                    prev_np,
                    mult=mult_t,
                    sizes=sizes,
                    offs=offs,
                    eos=int(ple_emb.eos_id),
                    ngram_size=int(ple_emb.ngram_size),
                    heads_per_ngram=int(ple_emb.heads_per_ngram),
                )
                flat_c = np.ascontiguousarray(rows.reshape(-1), dtype=np.int64)
                if int(flat_c.size) != est_rows:
                    raise TypeError("unexpected_row_count")
                shape = (bsz, seq_len, n_heads * row_dim)
                pool_key = (rep_idx, shape, dt_str)
                buf = _acquire_ple_stage_buf(self._ple_stage_pool, pool_key, shape, eff_dt)
                nh = native_ssd.stage_async(
                    flat_c, dequant=True, out_dtype=dt_str, out=buf
                )
                launched.append((grp, sidecar, native_ssd, nh, pool_key, buf))
        except Exception:
            for _grp, _sidecar, n_ssd, nh, pkey, buf in launched:
                ok = False
                try:
                    n_ssd.join(nh)
                    ok = True
                except Exception:
                    pass
                if ok:
                    _release_ple_stage_buf(self._ple_stage_pool, pkey, buf)
            return False
        self._pending_ple_aux_job = (tok_tuple, prev_bytes, groups, launched)
        return True

    def _peek_ple_aux_async(
        self,
        block_tokens: Sequence[int] | None,
        expected_groups: tuple[tuple[int, ...], ...],
    ) -> list[mx.array] | None:
        """Return pre-allocated staging buffers for an active matching PLE job without joining."""

        job = self._pending_ple_aux_job
        if job is None or block_tokens is None:
            return None
        cur_prev = self._ple_host_hist
        if cur_prev is None:
            return None
        tok_tuple, prev_bytes, groups, items = job
        if (
            groups != expected_groups
            or tuple(int(t) for t in block_tokens) != tok_tuple
            or _prev_hist_bytes(cur_prev) != prev_bytes
        ):
            return None
        bufs: list[mx.array] = []
        for _grp, _sidecar, _n_ssd, _nh, _pkey, buf in items:
            if not isinstance(buf, mx.array):
                return None
            bufs.append(buf)
        return bufs

    def _consume_ple_aux_async(
        self,
        block_tokens: Sequence[int] | None,
    ) -> tuple[
        tuple[tuple[int, ...], ...],
        list[mx.array],
        list[tuple[tuple[Any, ...], mx.array]],
    ] | None:
        """Join the pending async PLE job if its tokens and history match verbatim."""
        job = self._pending_ple_aux_job
        if job is None:
            return None
        self._pending_ple_aux_job = None
        tok_tuple, prev_bytes, groups, items = job
        cur_prev = self._ple_host_hist
        matched = (
            block_tokens is not None
            and cur_prev is not None
            and tuple(int(t) for t in block_tokens) == tok_tuple
            and _prev_hist_bytes(cur_prev) == prev_bytes
        )
        if not matched:
            for _grp, _sidecar, n_ssd, nh, pkey, buf in items:
                ok = False
                try:
                    n_ssd.join(nh)
                    ok = True
                except Exception:
                    pass
                if ok:
                    _release_ple_stage_buf(self._ple_stage_pool, pkey, buf)
            return None
        aux_args: list[mx.array] = []
        release_slots: list[tuple[tuple[Any, ...], mx.array]] = []
        first_err: BaseException | None = None
        for _grp, sidecar, n_ssd, nh, pkey, buf in items:
            try:
                out = n_ssd.join(nh)
                if hasattr(sidecar, "native_gathers"):
                    try:
                        sidecar.native_gathers += 1
                    except Exception:
                        pass
                arr = out if isinstance(out, mx.array) else buf
                aux_args.append(arr)
                release_slots.append((pkey, arr))
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            for pkey, arr in release_slots:
                _release_ple_stage_buf(self._ple_stage_pool, pkey, arr)
            raise first_err
        self.ple_async_overlaps += 1
        return groups, aux_args, release_slots

    def prefetch_ple_anchor(self, anchor: int) -> int:
        """Issue non-blocking SSD prefetch for ``anchor``'s n-gram rows before drafter propose."""

        self._drain_ple_anchor()
        if not self._has_ssd_ple or self._ple_host_hist is None:
            return 0
        try:
            _embedding_host_consts, _sidecar_src_tag, fast_ngram_rows_np = (
                self._get_ple_decode_helpers()
            )
            groups = self._get_ssd_ple_layer_groups()
            use_async = _env_flag(_SSD_ASYNC_OVERLAP_ENV, default=True)
            total_started = 0
            anchor_arr = np.asarray([[int(anchor)]], dtype=np.int64)
            for group in groups:
                rep_idx = group[0]
                ple = self.inner.layers[rep_idx].ple
                ple_emb = ple.ple_embedding
                sidecar = getattr(ple_emb.ngram_embedding, "_sidecar", None)
                if sidecar is None:
                    continue
                if int(self._ple_host_hist.shape[1]) != int(ple_emb.context_len):
                    continue
                mult_t, sizes, offs = _embedding_host_consts(ple_emb)
                rows, _ = fast_ngram_rows_np(
                    anchor_arr,
                    self._ple_host_hist,
                    mult=mult_t,
                    sizes=sizes,
                    offs=offs,
                    eos=int(ple_emb.eos_id),
                    ngram_size=int(ple_emb.ngram_size),
                    heads_per_ngram=int(ple_emb.heads_per_ngram),
                )
                flat = rows.reshape(-1)
                if use_async:
                    bits = int(getattr(sidecar, "bits", 0) or 0)
                    src_tag = _sidecar_src_tag(sidecar, bits)
                    tgt_dt = _ple_layer_target_dtype(
                        self.text_model, ple, self._target_stream_dtype
                    )
                    native_ssd = getattr(sidecar, "_native_ssd", None)
                    direct = _native_ssd_direct_eligible(
                        sidecar,
                        native_ssd,
                        bits=bits,
                        flat_size=int(flat.size),
                        src_tag=src_tag,
                        tgt_dt=tgt_dt,
                        require_async=True,
                    )
                    if direct is not None:
                        if getattr(sidecar, "_verify_revision_on_gather", False):
                            seg_table = getattr(sidecar, "_segmented_table", None)
                            if seg_table is not None:
                                seg_table.verify_revisions()
                        eff_dt, dt_str = direct
                        flat_c = np.ascontiguousarray(flat, dtype=np.int64)
                        shape = (1, 1, int(flat_c.size) * int(native_ssd.dim))
                        pkey = (rep_idx, shape, dt_str)
                        buf = _acquire_ple_stage_buf(
                            self._ple_anchor_pool, pkey, shape, eff_dt
                        )
                        try:
                            nh = native_ssd.stage_async(
                                flat_c, dequant=True, out_dtype=dt_str, out=buf
                            )
                        except TypeError:
                            _release_ple_stage_buf(self._ple_anchor_pool, pkey, buf)
                        else:
                            self._pending_ple_anchor.append((native_ssd, nh, pkey, buf))
                            total_started += int(flat_c.size)
                            continue
                if hasattr(sidecar, "prefetch_rows_np"):
                    total_started += int(sidecar.prefetch_rows_np(flat))
            if total_started > 0:
                self.ple_anchor_prefetches += 1
            return total_started
        except Exception:
            self._drain_ple_anchor()
            return 0

    def prefill(
        self,
        prompt_ids: Sequence[int],
        *,
        tail: int,
        reserve_tokens: int,
        restored_cache: list[Any] | None = None,
        restored_length: int = 0,
        restored_logits: mx.array | None = None,
        abort_check: Callable[[], bool] | None = None,
        on_prompt_prefilled: Callable[[list[Any], mx.array], None] | None = None,
        gdn_boundary_sink: list[Any] | None = None,
        gdn_boundary_edges: tuple[int, ...] = (),
        prefill_callback: Callable[[dict[str, Any]], None] | None = None,
        prefill_started_s: float | None = None,
        on_tap_chunk: Callable[[mx.array, int], None] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Prefill ``prompt_ids`` capturing ``tail`` tap rows and promoting verify caches.

        When ``restored_cache`` and ``restored_length > 0`` are supplied from the
        session bank, prefills only the uncovered suffix ``prompt_ids[restored_length:]``
        while preserving identical target KV/GDN/PLE state.
        """
        from ..generation import _PrefillCoverage

        total = len(prompt_ids)
        if total <= 0:
            raise ValueError("prompt_ids must not be empty")
        start_pos = (
            max(0, min(int(restored_length), total))
            if restored_cache is not None and int(restored_length) > 0
            else 0
        )
        if start_pos > 0 and restored_cache is not None:
            self.cache = restored_cache
            if self.vision_splice is not None:
                pad_id = int(self.vision_splice.image_pad_token_id)
                pads_before = sum(1 for t in prompt_ids[:start_pos] if int(t) == pad_id)
                self.vision_splice.cursor = pads_before
        else:
            self.cache = _make_prefill_cache(self.rt, self.text_model, total)
            start_pos = 0
        eff_tail = max(0, int(tail))
        tap_from = max(start_pos, total - eff_tail) if eff_tail > 0 else total
        self.prefill_chunks_total = 0
        self.prefill_native_steps = 0
        self.prefill_coverage = _PrefillCoverage()
        self.prefill_chunks_tap_skipped = 0
        self.prefill_chunks_logits_dropped = 0
        self.prefill_tap_rows_captured = 0
        self.prefill_tap_rows_skipped = 0
        self.prefill_peer_paced_chunks = 0
        self.prefill_tokens_completed = int(start_pos)
        tails: dict[int, list[mx.array]] = {layer: [] for layer in self.tap_layers}
        logits: mx.array | None = None

        spliced_fn = None
        if self.vision_splice is not None:
            from ..vision.splice import spliced_chunk_embeddings

            spliced_fn = spliced_chunk_embeddings

        if start_pos >= total and restored_logits is not None:
            logits = restored_logits
            self.prefill_tokens_completed = int(total)
            progress_heartbeat.tick()
        else:
            chunk_size = _resolve_prefill_chunk_size(total)
            from ..generation import spans_within_gpu_timeout

            spans = spans_within_gpu_timeout([
                (start, min(total, start + chunk_size))
                for start in range(start_pos, total, chunk_size)
            ])
            lookahead_ctx: Any = contextlib.nullcontext()
            if self._has_ssd_ple and spans:
                try:
                    from .. import generation
                    from ..batching.v3_scheduler import current_round_context
                    from ..ple_prefill_lookahead import enabled as _ple_la_enabled

                    # When a V3 peer is ALREADY active before chunk 0 and PLE
                    # lookahead would eagerly submit the full 4K chunk 0, skip
                    # arming lookahead so owner_prefill_spans can split chunk 0
                    # immediately without locking a 4K stall ahead of active peers.
                    # Uncontended B=1 solo (peer_prefill_limit is None or 0)
                    # stays 100% untouched.
                    _skip_la_for_active_peer = False
                    if _ple_la_enabled():
                        _peer_limit_fn = getattr(
                            current_round_context(), "peer_prefill_limit", None
                        )
                        if callable(_peer_limit_fn) and int(_peer_limit_fn() or 0) > 0:
                            _skip_la_for_active_peer = True
                    if not _skip_la_for_active_peer:
                        lookahead_ctx = generation._ple_prefill_lookahead_scope(
                            self.rt, list(prompt_ids), spans
                        )
                except Exception:
                    lookahead_ctx = contextlib.nullcontext()

            smode_moe_ctx: Any = contextlib.nullcontext()
            smode_rot8_ctx: Any = contextlib.nullcontext()
            prev_force_nax_env: str | None = None
            set_force_nax_env = False
            if self.smode_session is not None:
                from ..backends.family_settings import smode_dense_w4a8_enabled
                from ..kernels.prefill_moe_tiles import (
                    smode_moe_a8_enabled,
                    smode_moe_a8_prefill_scope,
                )
                from ..kernels.v3_qsa_index import smode_qsa_rot8_scope

                smode_prof = getattr(self.smode_session, "profile", None)
                smode_moe_ctx = smode_moe_a8_prefill_scope(bool(smode_moe_a8_enabled()))
                smode_rot8_ctx = smode_qsa_rot8_scope(True, profile=smode_prof)
                _smode_recipe = str(
                    getattr(smode_prof, "family_recipe_id", "") or ""
                ).strip().lower()
                if (
                    "MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX" not in os.environ
                    and _smode_recipe != "qwen3_8"
                    and smode_dense_w4a8_enabled(compute_mode=smode_prof or "smode_std")
                ):
                    prev_force_nax_env = os.environ.get("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX")
                    os.environ["MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX"] = "1"
                    set_force_nax_env = True

            from ..one_copy import prefill_rows_scope, prefill_rows_target

            _block_size = int(getattr(self, "block_size", 4) or 4)
            _, _prefill_qsa_plan = self._build_qsa_capacity_plan(
                total, max(_block_size * 4, int(reserve_tokens))
            )
            _qsa_rows = prefill_rows_target(getattr(self, "rt", None), total, _prefill_qsa_plan)

            try:
                with (
                    prefill_rows_scope(_qsa_rows),
                    lookahead_ctx as lookahead,
                    attention_phase("prefill"),
                    self._vision_scope_factory(),
                    smode_moe_ctx,
                    smode_rot8_ctx,
                    _smode_scope(self.smode_session, "prefill_w4a8_scope"),
                ):
                    _gen_mod = None
                    _inforward_hooks = None
                    first_safe_end = 0
                    if gdn_boundary_sink is not None:
                        if self.vision_splice is not None:
                            # Only natural chunk ends after the last complete image.
                            plan = getattr(gdn_boundary_sink, "plan", None)
                            image_spans = getattr(plan, "image_spans", ())
                            first_safe_end = image_spans[-1][1] if image_spans else total
                        try:
                            from .. import generation as _gen_mod

                            if _gen_mod._cache_has_recurrent_entries(self.cache):
                                _inforward_hooks = _gen_mod._resolve_inforward_boundary_hooks(
                                    self.rt, vision_splice=self.vision_splice
                                )
                            else:
                                _gen_mod = None
                        except Exception:
                            _gen_mod = None
                            _inforward_hooks = None
                    want_reduced_flag = self.tap_capture_mode == "next_attn_hc"
                    phase_start = (
                        time.perf_counter()
                        if prefill_started_s is None
                        else float(prefill_started_s)
                    )
                    suffix_total = max(0, int(total) - int(start_pos))
                    _natural_span_ends = frozenset(int(e) for _, e in spans)
                    _boundary_capture_ends = _natural_span_ends | frozenset(
                        int(e) for e in gdn_boundary_edges
                    )
                    _tokens_since_clear = 0
                    _clear_token_cadence = max(1, int(chunk_size)) * 4
                    from ..batching.v3_scheduler import (
                        current_round_context,
                        owner_prefill_spans,
                    )

                    reads = owner_prefill_spans(spans, prompt_ids, self.vision_splice, lookahead)
                    for chunk_idx, (start, end) in enumerate(reads, start=1):
                        if abort_check is not None and abort_check():
                            raise _BlockDraftAborted()
                        chunk_started_s = time.perf_counter()
                        last = end == total
                        chunk_len = end - start
                        capture_this_chunk = bool(self.tap_layers and eff_tail > 0 and end > tap_from)
                        chunk_rows_skipped = 0 if capture_this_chunk else chunk_len
                        chunk_rows_captured = 0
                        chunk_ids = mx.array([list(prompt_ids[start:end])], dtype=mx.int32)
                        input_embeddings = (
                            spliced_fn(self.inner.embed_tokens, chunk_ids, self.vision_splice)
                            if spliced_fn is not None
                            else None
                        )
                        taps: dict[Any, Any] | None = (
                            (
                                {**dict.fromkeys(self.tap_layers), "_reduced": True}
                                if want_reduced_flag
                                else dict.fromkeys(self.tap_layers)
                            )
                            if capture_this_chunk
                            else None
                        )
                        _capture_rows = (
                            tuple(int(e - start) for e in gdn_boundary_edges if start < int(e) < end)
                            if _inforward_hooks is not None and gdn_boundary_edges
                            else ()
                        )
                        _cap_ctx = (
                            _inforward_hooks[0](_capture_rows)
                            if _inforward_hooks is not None and _capture_rows
                            else contextlib.nullcontext()
                        )
                        # A boundary can run a peer's entire prefill. Only the
                        # actual trunk forward belongs to this request.
                        _tap_mode = getattr(self, "tap_mode", None)
                        with _cap_ctx, self.prefill_coverage.forward():
                            chunk_logits = _forward_prefill_chunk(
                                self.text_model,
                                chunk_ids,
                                self.cache,
                                input_embeddings=input_embeddings,
                                emit_logits=last,
                                logits_keep=1,
                                taps=taps,
                                **({"tap_mode": _tap_mode} if _tap_mode is not None else {}),
                            )
                        self.prefill_native_steps = self.prefill_coverage.native_steps
                        _captured = (
                            _inforward_hooks[1](self.cache)
                            if _inforward_hooks is not None and _capture_rows
                            else {}
                        )
                        if last:
                            logits = chunk_logits
                        else:
                            chunk_logits = None
                        fresh: list[mx.array] = []
                        slice_from = 0
                        if taps:
                            slice_from = max(0, tap_from - start)
                            chunk_rows_skipped += slice_from
                            chunk_rows_captured += max(0, chunk_len - slice_from)
                            for layer_idx in self.tap_layers:
                                row = self._tap_rows(
                                    taps[layer_idx][:, slice_from:, :], layer_idx
                                )[0]
                                if on_tap_chunk is None:
                                    tails[layer_idx].append(row)
                                fresh.append(row)
                        taps = None
                        cache_states = [
                            entry.state for entry in self.cache if hasattr(entry, "state")
                        ]
                        _cap_leaves: list[Any] = []
                        if _captured:
                            for _st_list in _captured.values():
                                for _st in _st_list:
                                    if _st is not None:
                                        _cap_leaves.extend(
                                            _a for _a in _st if _a is not None
                                        )
                        mx.eval(cache_states, fresh, _cap_leaves, logits if last else [])
                        if on_tap_chunk is not None and fresh:
                            chunk_taps = (
                                mx.concatenate(fresh, axis=-1) if len(fresh) > 1 else fresh[0]
                            )
                            on_tap_chunk(chunk_taps, start + slice_from)
                            del chunk_taps
                        del fresh
                        progress_heartbeat.tick()
                        if _gen_mod is not None and gdn_boundary_sink is not None:
                            if _capture_rows:
                                _gen_mod._bank_inforward_boundaries(
                                    self.rt,
                                    gdn_boundary_sink,
                                    self.cache,
                                    _captured,
                                    _capture_rows,
                                    span_start=start,
                                    position_base=0,
                                    hidden_chunk=None,
                                )
                            if (
                                not last
                                and end >= first_safe_end
                                and int(end) in _boundary_capture_ends
                            ):
                                _gen_mod._capture_gdn_boundary(gdn_boundary_sink, end, self.cache)
                        del _captured, _cap_leaves
                        self.prefill_chunks_total += 1
                        if (
                            not last
                            and chunk_len < chunk_size
                            and int(end) not in _natural_span_ends
                        ):
                            self.prefill_peer_paced_chunks += 1
                        if not last:
                            self.prefill_chunks_logits_dropped += 1
                        if not capture_this_chunk:
                            self.prefill_chunks_tap_skipped += 1
                        self.prefill_tap_rows_skipped += chunk_rows_skipped
                        self.prefill_tap_rows_captured += chunk_rows_captured
                        self.prefill_tokens_completed = int(end)
                        now_s = time.perf_counter()
                        chunk_elapsed = max(0.0, now_s - chunk_started_s)
                        if prefill_callback is not None:
                            try:
                                elapsed = max(0.0, now_s - phase_start)
                                new_done = max(0, int(end) - int(start_pos))
                                chunk_tok_s = (
                                    float(chunk_len) / chunk_elapsed
                                    if chunk_elapsed > 0.0 and chunk_len > 0
                                    else None
                                )
                                cumulative_tok_s = (
                                    float(new_done) / elapsed
                                    if elapsed > 0.0 and new_done > 0
                                    else None
                                )
                                prefill_callback(
                                    {
                                        "phase": "chunk",
                                        "prompt_tokens": int(total),
                                        "tokens_done": int(end),
                                        "tokens_total": int(total),
                                        "cached_tokens": int(start_pos),
                                        "new_prefill_tokens": int(suffix_total),
                                        "elapsed_s": elapsed,
                                        "started_s": phase_start,
                                        "prefill_tok_s": cumulative_tok_s,
                                        "cumulative_prefill_tok_s": cumulative_tok_s,
                                        "prefill_wall_tok_s": cumulative_tok_s,
                                        "live_prefill_tok_s": (
                                            chunk_tok_s
                                            if chunk_tok_s is not None
                                            else cumulative_tok_s
                                        ),
                                        "chunk_size": int(chunk_len),
                                        "chunk_elapsed_s": chunk_elapsed,
                                        "chunk_prefill_tok_s": chunk_tok_s,
                                    }
                                )
                            except Exception:
                                pass
                        else:
                            # Callers without a chunk progress callback (direct/non-callback
                            # prefill) still yield cleanly to active V3 peers at chunk bounds.
                            _peer_yield = getattr(
                                current_round_context(), "peer_prefill_yield", None
                            )
                            if callable(_peer_yield):
                                _peer_yield(chunk_elapsed)
                        _tokens_since_clear += int(chunk_len)
                        if _tokens_since_clear >= _clear_token_cadence:
                            _tokens_since_clear = 0
                            from ..generation import _effective_prefill_ram_bytes
                            from ..memory_plan import usable_engine_bytes
                            from ..server.prefill_safety import should_skip_prefill_cache_clear

                            _eff_ram = _effective_prefill_ram_bytes()
                            _limit = (
                                min(int(usable_engine_bytes(_eff_ram)), int(_eff_ram))
                                if _eff_ram
                                else None
                            )
                            try:
                                _active = int(mx.get_active_memory())
                                _held = int(mx.get_cache_memory())
                            except Exception:
                                _active, _held = None, 0
                            if not should_skip_prefill_cache_clear(
                                engine_bytes=_active,
                                limit_bytes=_limit,
                                cache_bytes=_held,
                                total_ram_bytes=_eff_ram,
                            ):
                                mx.clear_cache()
            finally:
                if set_force_nax_env:
                    if prev_force_nax_env is None:
                        os.environ.pop("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", None)
                    else:
                        os.environ["MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX"] = prev_force_nax_env

        if self.vision_splice is not None and self.vision_splice.remaining() > 0:
            raise ValueError(
                "vision splice overflow: block-draft prefill left "
                f"{self.vision_splice.remaining()} unconsumed vision rows"
            )

        assert logits is not None
        last_row = logits[0, -1] if logits.ndim == 3 else (logits[-1] if logits.ndim == 2 else logits)
        if on_prompt_prefilled is not None:
            on_prompt_prefilled(self.cache, last_row)

        if self.smode_session is not None:
            convert_kv = getattr(self.smode_session, "maybe_convert_cache_to_tiered_rot_kv", None)
            if callable(convert_kv):
                convert_kv(self.cache)
            compress_gdn = getattr(self.smode_session, "compress_gdn_states_dv", None)
            if callable(compress_gdn):
                compress_gdn(self.cache, stage="post_prefill")
        elif callable(getattr(self.rt, "repage_target_prefill_cache", None)):
            try:
                from .. import generation

                generation._maybe_repage_target_prefill_cache(self.rt, self.cache)
            except Exception:
                pass

        self.length = total
        self._cached_ple_groups = None
        self._invalidate_layout_caches()
        self._init_ple_host_hist(prompt_ids)
        self._setup_compiled_verify(
            reserve_tokens=max(self.block_size * 4, int(reserve_tokens)),
            prompt_ids=prompt_ids,
        )

        if self.tap_layers and tail > 0 and any(tails[layer_idx] for layer_idx in self.tap_layers):
            joined_layers = [
                mx.concatenate(tails[layer_idx], axis=0) for layer_idx in self.tap_layers
            ]
            prompt_taps = mx.concatenate(joined_layers, axis=-1)
            mx.eval(prompt_taps)
            progress_heartbeat.tick()
        else:
            empty_tap_dtype = self._target_stream_dtype
            if empty_tap_dtype is None:
                emb = self.inner.embed_tokens
                scales = getattr(emb, "scales", None)
                if (
                    isinstance(scales, mx.array)
                    and scales.dtype != mx.uint8
                    and mx.issubdtype(scales.dtype, mx.floating)
                ):
                    empty_tap_dtype = scales.dtype
                elif mx.issubdtype(emb.weight.dtype, mx.floating):
                    empty_tap_dtype = emb.weight.dtype
                else:
                    empty_tap_dtype = mx.bfloat16
            prompt_taps = mx.zeros(
                (0, len(self.tap_layers) * self.hidden_size),
                dtype=empty_tap_dtype,
            )

        return last_row, prompt_taps

    def demote_final_cache(
        self,
        *,
        last_token: int | None = None,
        pre_stop_out: dict[str, Any] | None = None,
    ) -> tuple[list[Any], mx.array | None, mx.array | None]:
        """Flush deferred commits, demote fixed banks to stock caches, and advance ``last_token``.

        When ``pre_stop_out`` is supplied alongside ``last_token`` (terminal-stop
        path only), snapshots ONLY the fixed-size untrimmable (recurrent/PLE)
        layers right BEFORE forwarding ``last_token`` (zero full-history KV
        copy), so callers stripping a trailing stop token (such as reasoning
        completion repair) can rewind cleanly by 1 token without leaving
        recurrent state 1 token ahead.

        Returns ``(demoted_cache, final_logits_2d, last_tap_2d)`` ready for
        ``session_bank`` storage on subsequent multi-turn requests.
        """

        from ..one_copy import one_copy_runtime

        progress_heartbeat.tick()
        self.finalize_pending_verify()
        self.flush_deferred_gdn()
        self._invalidate_layout_caches()
        self._qsa_trim_entries = []
        keep_cap = one_copy_runtime(self.rt)
        converted: list[Any] = []
        for idx in range(len(self.cache)):
            entry = self.cache[idx]
            if isinstance(entry, TensorOffsetQSACache):
                conv = entry.demote(compact=not keep_cap, keep_capacity=keep_cap)
            elif isinstance(entry, TensorOffsetKVCache):
                conv = entry.demote()
            elif type(entry).__name__ == "NemoChonkDSACache":
                entry.demote_tensor_offset()
                conv = entry
            elif callable(getattr(entry, "to_standard_kv_cache", None)):
                conv = entry.to_standard_kv_cache()
            else:
                conv = entry
            converted.append(conv)
        # Publish all demoted entries into self.cache in one step so list
        # identity stays intact for one-copy lease handoff (boundary_logits
        # inheritance) and a mid-loop error never mixes adapters with stock entries.
        self.cache[:] = converted
        demoted = self.cache
        progress_heartbeat.tick()

        if last_token is not None and pre_stop_out is not None:
            from ..cache_state import snapshot_untrimmable_cache
            from ..generation import (
                _cache_has_recurrent_entries,
                _physical_trimmable_cache_offset,
            )

            pre_offsets_ok, pre_phys_offset = _physical_trimmable_cache_offset(demoted)
            pre_has_recurrent = _cache_has_recurrent_entries(demoted)
            pre_rec_snap = None
            if pre_has_recurrent:
                pre_rec_snap = snapshot_untrimmable_cache(demoted)
                rec_leaves: list[mx.array] = []

                def _collect_mx(val: Any) -> None:
                    if isinstance(val, mx.array):
                        rec_leaves.append(val)
                    elif isinstance(val, (list, tuple)):
                        for item in val:
                            _collect_mx(item)
                    elif isinstance(val, dict):
                        for item in val.values():
                            _collect_mx(item)

                for st in pre_rec_snap.states:
                    if st is not None:
                        _collect_mx(st)
                if rec_leaves:
                    mx.eval(*rec_leaves)
            pre_stop_out["length"] = int(self.length)
            pre_stop_out["stop_token_id"] = int(last_token)
            pre_stop_out["offsets_consistent"] = bool(pre_offsets_ok)
            pre_stop_out["physical_offset"] = (
                int(pre_phys_offset)
                if pre_offsets_ok and pre_phys_offset is not None
                else (int(self.length) if pre_offsets_ok else None)
            )
            pre_stop_out["has_recurrent"] = bool(pre_has_recurrent)
            pre_stop_out["recurrent_snapshot"] = pre_rec_snap

        final_logits: mx.array | None = None
        last_tap: mx.array | None = None
        if last_token is not None:
            taps_dict: dict[Any, Any] | None = (
                {**dict.fromkeys(self.tap_layers), "_reduced": True}
                if self.tap_layers
                else None
            )
            with (
                attention_phase("ar_decode"),
                self._vision_scope_factory(),
                _smode_scope(self.smode_session, "tiered_rot_kv_attention_scope"),
            ):
                _tap_mode = getattr(self, "tap_mode", None)
                logits = _forward_prefill_chunk(
                    self.text_model,
                    mx.array([[int(last_token)]], dtype=mx.int32),
                    demoted,
                    input_embeddings=None,
                    emit_logits=True,
                    logits_keep=1,
                    taps=taps_dict,
                    **({"tap_mode": _tap_mode} if _tap_mode is not None else {}),
                )
            final_logits = logits[:, -1, :] if logits.ndim == 3 else logits
            if taps_dict:
                tap_parts = [
                    self._tap_rows(taps_dict[layer_idx], layer_idx)[0]
                    for layer_idx in self.tap_layers
                ]
                last_tap = mx.concatenate(tap_parts, axis=-1)
            cache_states = [
                entry.state for entry in demoted if hasattr(entry, "state")
            ]
            mx.eval(
                cache_states,
                final_logits,
                *([last_tap] if last_tap is not None else []),
            )
            progress_heartbeat.tick()
            self._advance_ple_host_hist([int(last_token)])
            self.length += 1
        return demoted, final_logits, last_tap

    def _build_qsa_capacity_plan(
        self, context_len: int, reserve_tokens: int
    ) -> tuple[int, Any | None]:
        """Compute shared ``(promoted_reserve, FixedM4CapacityPlan)`` for prefill & verify."""

        ctx = max(0, int(context_len))
        block_size = int(getattr(self, "block_size", 4) or 4)
        is_widened = bool(getattr(self, "is_widened", False))
        smode_session = getattr(self, "smode_session", None)
        rt = getattr(self, "rt", None)
        promoted_reserve = max(
            block_size * 4, min(int(reserve_tokens), _QSA_CAPACITY_BUCKET)
        )
        if is_widened and ctx + block_size * 4 <= _QSA_CAPACITY_BUCKET:
            # Keep every short/medium request (<2048 tokens, including unlimited
            # max_tokens=None coding/reasoning turns) inside the fast 2048-row
            # dense QSA bank on token 1 instead of overflowing to 4096 on entry.
            # When the generation grows past 2048, _ensure_verify_capacity doubles
            # cleanly (2048 -> 4096 -> 8192 -> 16384 -> 32768 -> ...).
            if smode_session is not None:
                promoted_reserve = _QSA_CAPACITY_BUCKET - ctx
            else:
                promoted_reserve = min(promoted_reserve, _QSA_CAPACITY_BUCKET - ctx)
        qsa_plan = None
        if is_widened and rt is not None:
            try:
                from ..graphbank import FixedM4CapacityPlan

                qsa_plan = FixedM4CapacityPlan.for_request(
                    promoted_reserve,
                    width=block_size,
                    runtime=rt,
                )
                if qsa_plan is not None:
                    # MLX small-query attention classes in _dense_lane_rows are
                    # bit-identical across 1..8 query rows, so block-draft
                    # verify widths (e.g. 4, 6, 8) share the dense-lane bucket.
                    if 1 <= block_size <= 8:
                        widths = {4, block_size}
                        if block_size >= 6:
                            widths.add(6)
                        qsa_plan.dense_window_widths = tuple(sorted(widths))
                    # Above 32K (rows-gather lane), coarsen default 8K buckets to
                    # 16K (matching _next_power_of_two_bucket) so multi-turn 66K+
                    # agent traffic hits half as many bucket geometries.
                    if (
                        ctx >= 32768
                        and int(qsa_plan.bucket) > 0
                        and not os.environ.get("MTPLX_QWEN4_FIXED_M4_CAPACITY_BUCKET", "").strip()
                    ):
                        qsa_plan.bucket = max(int(qsa_plan.bucket), 16384)
                    min_dense = min(_QSA_CAPACITY_BUCKET, int(qsa_plan.indexer_budget))
                    if int(qsa_plan.dense_bucket) < min_dense:
                        qsa_plan.dense_bucket = min_dense
                    if ctx + block_size * 4 <= min_dense:
                        if smode_session is not None:
                            qsa_plan.reserve_tokens = min_dense - ctx
                        else:
                            qsa_plan.reserve_tokens = min(
                                int(qsa_plan.reserve_tokens), min_dense - ctx
                            )
            except Exception:
                qsa_plan = None
        return promoted_reserve, qsa_plan

    def _setup_compiled_verify(
        self,
        *,
        reserve_tokens: int,
        prompt_ids: Sequence[int] = (),
    ) -> None:
        self._can_compile_verify = False
        self._state_plan = []
        self._shadow = None

        if not self._compiled_enabled:
            return
        if getattr(self, "is_nemochonk", False):
            ctx = max(0, int(self.length))
            promoted_reserve = max(self.block_size * 4, int(reserve_tokens))
            if ctx + self.block_size * 4 <= _QSA_CAPACITY_BUCKET:
                promoted_reserve = min(promoted_reserve, _QSA_CAPACITY_BUCKET - ctx)
            needed = ctx + promoted_reserve
            for entry in self.cache:
                if type(entry).__name__ == "NemoChonkDSACache":
                    base_step = max(256, int(getattr(entry, "step", 256) or 256))
                    target_cap = self._next_power_of_two_bucket(
                        needed,
                        int(getattr(entry, "capacity", 0) or 0),
                        base_step=base_step,
                        context_window=self._context_window,
                    )
                    entry.promote_tensor_offset(target_cap)
                    if entry.state_leaves:
                        mx.eval(*entry.state_leaves)
            if mx.default_device() == mx.gpu:
                try:
                    from ..engine import runtime as _eng_rt

                    eng = _eng_rt.engine()
                    if eng is not None:
                        nc_entries = [
                            entry
                            for entry in self.cache
                            if type(entry).__name__ in ("NemoChonkGDPCache", "NemoChonkDSACache")
                        ]
                        leaves_check = [
                            leaf for entry in nc_entries for leaf in entry.state_leaves
                        ]
                        if leaves_check:
                            mx.eval(*leaves_check)
                            descs = eng.describe(leaves_check)
                            pos = 0
                            to_eval: list[mx.array] = []
                            for entry in nc_entries:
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

            plan: list[tuple[int, str, int]] = []
            for idx, entry in enumerate(self.cache):
                info = _layer_cache_leaves(entry)
                if info is None:
                    self._note_verify_decline("nemochonk_cache_leaves_unavailable")
                    return
                kind, leaves = info
                plan.append((idx, kind, len(leaves)))
            self._state_plan = plan
            self._shadow = _make_shadow_cache(self.cache, plan)
            _clear_shadow_refs(self._shadow, plan)
            self._qsa_trim_entries = []
            if self._round_windows_cache is not None:
                self._round_windows_cache.clear()
            else:
                self._round_windows_cache = {}
            self._can_compile_verify = True
            if self._native_enabled and _gpu_native_verify_device_ready():
                self._verify_site = _verify_site(self.rt, is_widened=False)
            self._deferred_gdn_enabled = False
            self._deferred_ple_enabled = False
            return
        # S-Mode TieredRotKVCache runs custom Metal rotated KV attention eagerly.
        if self.smode_session is not None and getattr(
            self.smode_session, "tiered_kv_adapters", None
        ):
            self._note_verify_decline("tiered_rot_kv_eager")
            return
        # Bare unpatched qwen3_5 models read cache.offset instead of cache.rope_offset;
        # keep vision requests on eager where DenseMRopeAdapter applies state.plan().
        if (
            not self.is_widened
            and self.rope_delta is not None
            and not _split_full_attention_installed(self.text_model)
        ):
            self._note_verify_decline("dense_vision_unsplit_attention_eager")
            return
        # Widened Qwen4 vision requests require M-RoPE axes and a text-only tail block
        # for fixed-bank rope_delta parity (otherwise stay eager, bit-exact with AR).
        if (
            self.is_widened
            and self.rope_delta is not None
            and not _qwen4_vision_compiled_admitted(
                self.text_model, self.vision_splice, prompt_ids
            )
        ):
            self._note_verify_decline("qwen4_vision_compiled_not_admitted")
            return
        # Respect Qwen4 verify width ceiling so compiled trace matches eager verify routes.
        if self.is_widened:
            try:
                from ..models.qwen4_exp import verify_route_max_rows

                if self.block_size > verify_route_max_rows():
                    self._note_verify_decline("qwen4_verify_width_exceeds_route_max")
                    return
            except Exception:
                pass

        promoted_reserve, qsa_plan = self._build_qsa_capacity_plan(
            self.length, reserve_tokens
        )
        from ..backends.family_settings import smode_kv_quant_explicit_off
        from ..kernels.qsa_kv_int8_cache import kv_int8_smode_enabled

        use_qsa_kv_int8 = bool(
            self.smode_session is not None
            and not smode_kv_quant_explicit_off()
            and kv_int8_smode_enabled(smode=True)
        )
        _promoted, failures = promote_kv_cache_offsets(
            self.cache,
            reserve_tokens=promoted_reserve,
            preserve_paged=True,
            qsa_capacity_bucket=_QSA_CAPACITY_BUCKET,
            qsa_capacity_plan=qsa_plan,
            qsa_kv_int8=use_qsa_kv_int8,
            dense_capacity_step=_resolve_dense_capacity_step(self.length),
        )
        i8_layers = sum(
            1
            for e in self.cache
            if isinstance(e, TensorOffsetQSACache) and getattr(e, "kv_i8", None) is not None
        )
        self.qsa_kv_int8_layers = int(i8_layers)
        self.qsa_kv_int8_active = bool(i8_layers > 0)
        if failures:
            return

        if self._rope_delta_arr is not None:
            stamp_rope_delta(self.cache, self._rope_delta_arr)

        if mx.default_device() == mx.gpu:
            try:
                from ..engine import runtime as _eng_rt

                eng = _eng_rt.engine()
                if eng is not None:
                    state_refs: list[tuple[Any, str | int, mx.array]] = []
                    for e in self.cache:
                        if isinstance(e, TensorOffsetQSACache):
                            if getattr(e, "kv_i8", None) is not None:
                                for attr in ("k_i8", "k_sc", "v_i8", "v_sc"):
                                    leaf = getattr(e.kv_i8, attr)
                                    if isinstance(leaf, mx.array):
                                        state_refs.append((e.kv_i8, attr, leaf))
                            else:
                                for slot in (0, 1):
                                    leaf = e.kv.cache[slot]
                                    if isinstance(leaf, mx.array):
                                        state_refs.append((e.kv.cache, slot, leaf))
                            off_leaf = e.kv.cache[2]
                            if isinstance(off_leaf, mx.array):
                                state_refs.append((e.kv.cache, 2, off_leaf))
                            for attr in ("raw_keys", "pooled"):
                                leaf = getattr(e, attr, None)
                                if isinstance(leaf, mx.array):
                                    state_refs.append((e, attr, leaf))
                        elif isinstance(e, TensorOffsetKVCache):
                            for slot in range(len(e.cache)):
                                leaf = e.cache[slot]
                                if isinstance(leaf, mx.array):
                                    state_refs.append((e.cache, slot, leaf))
                        else:
                            raw_c = getattr(e, "cache", None)
                            if isinstance(raw_c, list) and not hasattr(e, "block_size"):
                                for slot, leaf in enumerate(raw_c):
                                    if isinstance(leaf, mx.array):
                                        state_refs.append((raw_c, slot, leaf))
                    if state_refs:
                        leaves_check = [leaf for _, _, leaf in state_refs]
                        mx.eval(*leaves_check)
                        descs = eng.describe(leaves_check)
                        to_eval: list[mx.array] = []
                        for (owner, key, leaf), d in zip(state_refs, descs):
                            if d.offset != 0 or not (d.flags & 2):
                                fresh = private_copy(leaf)
                                if isinstance(key, str):
                                    setattr(owner, key, fresh)
                                else:
                                    owner[key] = fresh
                                to_eval.append(fresh)
                        if to_eval:
                            mx.eval(*to_eval)
            except Exception:
                pass

        plan: list[tuple[int, str, int]] = []
        for idx, entry in enumerate(self.cache):
            info = _layer_cache_leaves(entry)
            if info is None:
                return
            kind, leaves = info
            plan.append((idx, kind, len(leaves)))

        self._state_plan = plan
        self._shadow = _make_shadow_cache(self.cache, plan)
        _clear_shadow_refs(self._shadow, plan)
        self._qsa_trim_entries = [
            entry
            for entry in self.cache
            if entry is not None
            and callable(getattr(entry, "is_trimmable", None))
            and entry.is_trimmable()
        ]
        if self._round_windows_cache is not None:
            self._round_windows_cache.clear()
        else:
            self._round_windows_cache = {}
        self._can_compile_verify = True
        if self._native_enabled and _gpu_native_verify_device_ready():
            self._verify_site = _verify_site(self.rt, is_widened=self.is_widened)

        # Enable deferred GDN commit for widened trunks with fused GDN projections:
        # fuses the previous round's GDN commit into the next verify round's single
        # Metal launch, cutting the commit command buffer and extra DRAM round-trip.
        self._deferred_gdn_enabled = False
        self._deferred_gdn_specs = []
        self._deferred_zero_captures = []
        self._deferred_prev_captures = []
        self._deferred_prev_width = 0
        self._deferred_pending_keep = 0
        self._pending_deferred_caps = None
        self._deferred_ple_enabled = False
        self._deferred_ple_specs = []
        self._deferred_ple_zero_captures = []
        self._deferred_ple_zero_captures_by_width = {}
        self._deferred_ple_prev_captures = []
        self._pending_deferred_ple_caps = None
        if (
            self.is_widened
            and mx.default_device() == mx.gpu
            and 2 <= self.block_size <= 16
            and _env_flag(_DEFERRED_GDN_ENV, default=True)
        ):
            specs = _resolve_deferred_gdn_specs(self.inner, plan, self.cache)
            if specs:
                self._deferred_gdn_specs = specs
                _warm_deferred_gdn_tables(self.rt, specs)
                self._deferred_zero_captures = []
                self._deferred_prev_captures = []
                self._deferred_keep_arrays = _get_or_build_deferred_keep_arrays(
                    self.rt, self.block_size
                )
                self._deferred_gdn_enabled = True
                if self._has_ple_layers:
                    ple_specs: list[tuple[int, int, int, int, mx.Dtype]] = []
                    ple_ok = True
                    for idx, layer in enumerate(self.inner.layers):
                        ple = getattr(layer, "ple", None)
                        if ple is None:
                            continue
                        conv_len = int(getattr(ple, "conv_state_len", 0) or 0)
                        emb = getattr(ple, "ple_embedding", None)
                        ngram_ctx = int(
                            getattr(emb, "context_len", 0)
                            or max(0, int(getattr(emb, "ngram_size", 3) or 3) - 1)
                        )
                        entry = self.cache[idx]
                        c_arr = (
                            entry.cache[2]
                            if hasattr(entry, "cache") and len(entry.cache) >= 4
                            else None
                        )
                        n_arr = (
                            entry.cache[3]
                            if hasattr(entry, "cache") and len(entry.cache) >= 4
                            else None
                        )
                        if (
                            isinstance(c_arr, mx.array)
                            and isinstance(n_arr, mx.array)
                            and c_arr.ndim == 3
                            and n_arr.ndim == 2
                            and int(c_arr.shape[0]) == 1
                            and int(c_arr.shape[1]) == conv_len
                            and int(n_arr.shape[1]) == ngram_ctx
                            and conv_len >= int(self.block_size)
                            and ngram_ctx >= 1
                        ):
                            ple_specs.append(
                                (idx, conv_len, ngram_ctx, int(c_arr.shape[2]), c_arr.dtype)
                            )
                        else:
                            ple_ok = False
                            break
                    if ple_ok and ple_specs:
                        self._deferred_ple_specs = ple_specs
                        self._deferred_ple_zero_captures = []
                        self._deferred_ple_zero_captures_by_width = {}
                        self._deferred_ple_prev_captures = []
                        self._deferred_ple_enabled = True

    def _deferred_zeros_for_width(self, width: int) -> list[tuple[mx.array, mx.array, mx.array]]:
        return _get_or_build_deferred_zero_captures(
            self.rt, self._deferred_gdn_specs, prev_max=int(width)
        )

    def _deferred_ple_zeros_for_width(self, width: int) -> list[tuple[mx.array, mx.array]]:
        w = int(width)
        ple_zeros = [
            (
                mx.zeros((1, w, c_dim), dtype=c_dt),
                mx.zeros((1, w), dtype=mx.int64),
            )
            for _idx, _cl, _nc, c_dim, c_dt in self._deferred_ple_specs
        ]
        if ple_zeros:
            mx.eval(*[arr for pair in ple_zeros for arr in pair])
        return ple_zeros

    @staticmethod
    def _next_power_of_two_bucket(
        needed: int,
        cur_cap: int,
        *,
        base_step: int,
        context_window: int | None = None,
    ) -> int:
        """Grow KV/QSA banks in power-of-two buckets up to 32K, then capped +16K steps.

        Up to 32K: 2K -> 4K -> 8K -> 16K -> 32K (eliminates linear +2K copies
        and guarantees ``nb_total = cap // 4`` stays a power-of-two multiple of
        2048). Above 32K: cap each jump to ``min(target, cur_cap + 16384)`` so
        long generations never suffer a 64K->128K->256K memory doubling spike,
        and clamp to ``context_window`` when known (never below ``needed``).
        """
        need = int(needed)
        cur = int(cur_cap)
        step = max(1, int(base_step))
        target = max(step, cur)
        if target < 32768:
            units = max(1, (target + step - 1) // step)
            pow_units = 1 << (units - 1).bit_length()
            target = pow_units * step
            while target < need and target < 32768:
                target *= 2
        if target < need:
            max_step = max(step, 16384)
            doubled = target
            while doubled < need:
                doubled *= 2
            linear = max(target, cur) + max_step
            while linear < need:
                linear += max_step
            target = min(doubled, linear)
        if context_window is not None and int(context_window) > 0:
            ctx_cap = max(need, int(context_window))
            if target > ctx_cap:
                target = ctx_cap
        return target

    def _ensure_verify_capacity(self, width: int) -> bool:
        needed = int(self.length) + int(width)
        if self._cached_min_cap > 0 and needed <= self._cached_min_cap:
            return False
        grew = False
        step = _QSA_CAPACITY_BUCKET
        plan = self._state_plan
        if not plan:
            plan = [
                (
                    idx,
                    "qsa" if isinstance(entry, TensorOffsetQSACache) else "full_attn",
                    0,
                )
                for idx, entry in enumerate(self.cache)
                if isinstance(entry, (TensorOffsetQSACache, TensorOffsetKVCache))
            ]
        min_safe_cap = 1 << 60
        for idx, kind, _n in plan:
            entry = self.cache[idx]
            if kind == "qsa":
                if needed > entry.capacity:
                    target = self._next_power_of_two_bucket(
                        needed,
                        int(entry.capacity),
                        base_step=step,
                        context_window=self._context_window,
                    )
                    entry.ensure_capacity(target)
                    grew = True
                elif needed > int(getattr(entry, "dense_capacity", entry.capacity)):
                    # Advance dense_capacity in place (no buffer reallocation)
                    # whenever generation grows past the initial dense grant
                    # while remaining inside the bucketed physical capacity, so
                    # M=8 dense verify and demote() never truncate live rows.
                    target_dense = min(
                        int(entry.capacity),
                        self._next_power_of_two_bucket(
                            needed,
                            int(entry.dense_capacity),
                            base_step=step,
                            context_window=self._context_window,
                        ),
                    )
                    prev_dense = int(entry.dense_capacity)
                    entry.ensure_capacity(target_dense)
                    if int(entry.dense_capacity) != prev_dense:
                        grew = True
                if (
                    getattr(entry, "rows_gather_enabled", False)
                    and not getattr(entry, "fixed_rows_gather", False)
                    and callable(getattr(entry, "activate_rows_gather", None))
                    and needed >= int(getattr(entry, "rows_gather_min_context", 0) or 0)
                ):
                    if entry.activate_rows_gather(needed):
                        grew = True
                eff_cap = min(
                    int(entry.capacity),
                    int(getattr(entry, "dense_capacity", entry.capacity)),
                )
                if (
                    getattr(entry, "rows_gather_enabled", False)
                    and not getattr(entry, "fixed_rows_gather", False)
                ):
                    rg_min = int(getattr(entry, "rows_gather_min_context", 0) or 0)
                    if rg_min > 0:
                        eff_cap = min(eff_cap, max(0, rg_min - 1))
                min_safe_cap = min(min_safe_cap, eff_cap)
            elif kind == "full_attn":
                if entry.keys is not None and needed > int(entry.keys.shape[2]):
                    target = self._next_power_of_two_bucket(
                        needed,
                        int(entry.keys.shape[2]),
                        base_step=step,
                        context_window=self._context_window,
                    )
                    entry.ensure_capacity(target)
                    grew = True
                if entry.keys is not None:
                    min_safe_cap = min(min_safe_cap, int(entry.keys.shape[2]))
            elif kind == "nemochonk_dsa":
                cur_cap = int(getattr(entry, "capacity", 0) or 0)
                if needed > cur_cap:
                    base_step = max(256, int(getattr(entry, "step", 256) or 256))
                    target = self._next_power_of_two_bucket(
                        needed,
                        cur_cap,
                        base_step=base_step,
                        context_window=self._context_window,
                    )
                    if entry.ensure_capacity(target):
                        grew = True
                        if entry.state_leaves:
                            mx.eval(*entry.state_leaves)
                cur_cap_after = int(getattr(entry, "capacity", 0) or 0)
                if cur_cap_after > 0:
                    min_safe_cap = min(min_safe_cap, cur_cap_after)
        if grew:
            self._invalidate_layout_caches()
            if self._state_plan:
                self._shadow = _make_shadow_cache(self.cache, self._state_plan)
                _clear_shadow_refs(self._shadow, self._state_plan)
        if self._state_plan and min_safe_cap < (1 << 60):
            self._cached_min_cap = min_safe_cap
        else:
            self._cached_min_cap = 0
        return grew

    def _read_state_leaves(self) -> list[mx.array]:
        leaves: list[mx.array] = []
        for idx, kind, n_leaves in self._state_plan:
            entry = self.cache[idx]
            if kind in ("qsa", "nemochonk_gdp", "nemochonk_dsa"):
                leaves.extend(entry.state_leaves)
            else:
                leaves.extend(entry.cache[:n_leaves])
        return leaves

    def _cache_capacity_signature(self, width: int | None = None) -> tuple[Any, ...]:
        ck = (int(width) if width is not None else None, self._cap_epoch)
        if self._cached_min_cap > 0 and self._cap_sig_cache is not None:
            cached = self._cap_sig_cache.get(ck)
            if cached is not None:
                return cached
        sig: list[Any] = []
        for idx, kind, _n in self._state_plan:
            entry = self.cache[idx]
            if kind == "qsa":
                attn_cap_fn = getattr(entry, "attention_capacity", None)
                if width is not None and callable(attn_cap_fn):
                    eff_attn_cap = int(attn_cap_fn(int(width)))
                elif bool(entry.fixed_rows_gather):
                    eff_attn_cap = int(entry.capacity)
                else:
                    eff_attn_cap = int(getattr(entry, "dense_capacity", entry.capacity))
                sig.append(
                    (
                        "qsa",
                        int(entry.capacity),
                        eff_attn_cap,
                        bool(entry.fixed_rows_gather),
                        bool(getattr(entry, "kv_i8", None) is not None),
                    )
                )
            elif kind == "full_attn":
                cap = int(entry.keys.shape[2]) if entry.keys is not None else 0
                sig.append(("fa", cap))
            elif kind == "paged_attn":
                sig.append(("paged", int(getattr(entry, "num_blocks", 0))))
            elif kind == "nemochonk_dsa":
                sig.append(("nc_dsa", int(getattr(entry, "capacity", 0) or 0)))
        out = tuple(sig)
        if self._cached_min_cap > 0 and self._cap_sig_cache is not None:
            self._cap_sig_cache[ck] = out
        return out

    def _get_compiled_verify_program(
        self,
        *,
        width: int,
        use_aux: bool,
        aux_groups: tuple[tuple[int, ...], ...] = (),
        use_rope_delta: bool,
        use_deferred_gdn: bool,
        read_plan: tuple[int, float, bool] | None,
        exact_flag: bool,
        row_stable_flag: bool,
        smode_tag: str,
        accept_spec: tuple[float, int, int] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        qsa_gather_sig = tuple(
            bool(getattr(self.cache[idx], "fixed_rows_gather", False))
            for idx, kind, _ in self._state_plan
            if kind == "qsa"
        )
        use_deferred_ple = bool(use_deferred_gdn and self._deferred_ple_enabled)
        resolved_aux_groups = (
            aux_groups
            if (use_aux and aux_groups)
            else (_ssd_ple_layer_groups(self.text_model, out_dtype=self._target_stream_dtype) if use_aux else ())
        )
        key = (
            int(width),
            self.tap_layers,
            bool(self.is_nemochonk),
            self.tap_mode,
            bool(use_aux),
            resolved_aux_groups,
            bool(use_rope_delta),
            bool(use_deferred_gdn),
            bool(use_deferred_ple),
            int(width) if use_deferred_gdn else 0,
            read_plan,
            accept_spec,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
            tuple(self._state_plan),
            qsa_gather_sig,
        )
        cached = _lru_get(self._compiled_programs, key)
        if cached is not None:
            return cached

        if not self.is_widened and not self.is_nemochonk and width > 4:
            try:
                from ..kernels import wide_attention

                wide_attention.prepare(self.rt, self.cache, int(width))
            except Exception:
                pass

        text_model = self.text_model
        inner = self.inner
        tap_layers = self.tap_layers
        hidden_size = self.hidden_size
        is_widened = self.is_widened
        is_nemochonk = self.is_nemochonk
        tap_mode = self.tap_mode
        plan = list(self._state_plan)
        deferred_indices = (
            tuple(idx for idx, _ in self._deferred_gdn_specs)
            if use_deferred_gdn
            else ()
        )
        ple_specs = tuple(self._deferred_ple_specs) if use_deferred_ple else ()
        ple_conv_aranges = {
            p_idx: self._shared_ple_arange(clen)
            for p_idx, clen, _nctx, _cdim, _cdt in ple_specs
        }
        ple_ng_aranges = {
            p_idx: self._shared_ple_arange(nctx)
            for p_idx, _clen, nctx, _cdim, _cdt in ple_specs
        }
        full_vocab_accept_sampler = (
            Sampler(
                temperature=float(accept_spec[1]),
                top_p=float(accept_spec[2]),
                top_k=int(accept_spec[4]),
                min_p=float(accept_spec[3]),
            )
            if (
                accept_spec is not None
                and len(accept_spec) == 7
                and accept_spec[0] == "full_vocab"
                and int(width) >= 2
            )
            else None
        )
        accept_sampler_obj = (
            Sampler(
                temperature=float(read_plan[1]),
                top_p=float(accept_spec[0]),
                top_k=int(read_plan[0]),
            )
            if (
                full_vocab_accept_sampler is None
                and accept_spec is not None
                and read_plan is not None
                and int(width) >= 2
            )
            else None
        )
        host: dict[str, Any] = {
            "active_shadow": None,
            "capture_schema": None,
            "capture_leaf_count": 0,
            "read_leaf_count": 0,
            "has_fused_accept": False,
            "deferred_gdn": bool(use_deferred_gdn),
            "deferred_ple": bool(use_deferred_ple),
            "deferred_indices": deferred_indices,
        }

        def verify_step(input_ids: mx.array, *args: mx.array):
            shadow = host["active_shadow"]
            if shadow is None:
                raise RuntimeError("block_draft verify traced without live shadow cache")
            rem = list(args)
            aux_inputs = (
                [rem.pop(0) for _ in range(len(resolved_aux_groups))]
                if resolved_aux_groups
                else []
            )
            compiled_aux = aux_inputs[0] if aux_inputs else None
            aux_by_layer = (
                {
                    layer_idx: aux_inputs[g_i]
                    for g_i, grp in enumerate(resolved_aux_groups)
                    for layer_idx in grp
                }
                if len(resolved_aux_groups) > 1
                else None
            )
            rope_delta = rem.pop(0) if use_rope_delta else None
            deferred_prev_keep = rem.pop(0) if use_deferred_gdn else None
            if accept_spec is not None:
                q_ids_in = rem.pop(0)
                q_probs_in = rem.pop(0)
                u_acc_in = rem.pop(0)
                u_smp_in = rem.pop(0)
            else:
                q_ids_in = None
                q_probs_in = None
                u_acc_in = None
                u_smp_in = None
            state_in = rem

            pos = 0
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    entry.set_state_leaves(state_in[pos : pos + n_leaves])
                    entry.rope_delta = rope_delta
                elif kind in ("nemochonk_gdp", "nemochonk_dsa"):
                    entry.set_state_leaves(state_in[pos : pos + n_leaves])
                elif kind in ("full_attn", "paged_attn"):
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                    if hasattr(entry, "rollback_state"):
                        for slot in range(len(entry.rollback_state)):
                            entry.rollback_state[slot] = None
                    entry.rope_delta = rope_delta
                else:
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                pos += n_leaves

            if use_deferred_gdn:
                for idx in deferred_indices:
                    shadow[idx]._mtplx_deferred_prev = tuple(state_in[pos : pos + 3])
                    pos += 3

            ple_committed: dict[int, tuple[mx.array, mx.array]] = {}
            if ple_specs:
                assert deferred_prev_keep is not None
                keep0 = deferred_prev_keep[0]
                for p_idx, _clen, _nctx, _cdim, _cdt in ple_specs:
                    p_entry = shadow[p_idx]
                    prev_rows = state_in[pos]
                    prev_ids = state_in[pos + 1]
                    pos += 2
                    full_conv = mx.concatenate([p_entry.cache[2], prev_rows], axis=1)
                    comm_conv = mx.take(full_conv, keep0 + ple_conv_aranges[p_idx], axis=1)
                    full_ng = mx.concatenate([p_entry.cache[3], prev_ids], axis=1)
                    comm_ng = mx.take(full_ng, keep0 + ple_ng_aranges[p_idx], axis=1)
                    p_entry.cache[2] = comm_conv
                    p_entry.cache[3] = comm_ng
                    ple_committed[p_idx] = (comm_conv, comm_ng)

            taps_dict: dict[Any, Any] = {layer_idx: None for layer_idx in tap_layers}
            if is_nemochonk:
                call_kwargs: dict[str, Any] = {
                    "cache": shadow,
                    "capture_rollback": True,
                    "taps": taps_dict if tap_layers else None,
                }
                if tap_mode is not None:
                    call_kwargs["tap_mode"] = tap_mode
                with (
                    attention_phase("decode_verify"),
                    model_forward_kind("target_verify"),
                    exact_verify(exact_flag),
                    row_stable_verify(row_stable_flag),
                    compiled_step_body(),
                ):
                    logits = text_model(input_ids, **call_kwargs)

                if tap_layers:
                    concatenated_taps = mx.concatenate(
                        [taps_dict[layer_idx][0] for layer_idx in tap_layers],
                        axis=-1,
                    )
                else:
                    concatenated_taps = mx.zeros((int(width), 0), dtype=logits.dtype)

                nc_schema: list[int] = []
                captures_flat = []
                for idx, kind, _n in plan:
                    if kind == "nemochonk_gdp":
                        entry = shadow[idx]
                        if entry.ssm_snapshots is None or entry.conv_history is None:
                            raise RuntimeError(
                                f"block_draft nemochonk verify missing GDP rollback snapshots at layer {idx}"
                            )
                        captures_flat.append(entry.ssm_snapshots)
                        captures_flat.append(entry.conv_history)
                        nc_schema.append(idx)
                host["capture_schema"] = nc_schema
                host["capture_leaf_count"] = len(captures_flat)
            elif is_widened:
                taps_dict["_reduced"] = True
                from ..kernels.nax_verify_qmm import smode_nax_verify_scope
                from ..models.qwen4_exp import (
                    compiled_verify_ple_scope,
                    deferred_gdn_verify_scope,
                    verify_capture_scope,
                )

                deferred_ctx = (
                    deferred_gdn_verify_scope(deferred_prev_keep)
                    if use_deferred_gdn
                    else contextlib.nullcontext()
                )
                smode_nax_ctx = (
                    smode_nax_verify_scope(True)
                    if smode_tag != "lossless"
                    else contextlib.nullcontext()
                )
                installed_ple_hooks: list[Any] = []
                try:
                    if aux_by_layer is not None:
                        for layer_idx, emb_arr in aux_by_layer.items():
                            ple_emb = inner.layers[layer_idx].ple.ple_embedding
                            if getattr(ple_emb, "_gpu_ple_table", None) is None:
                                ple_emb._gpu_ple_table = _CompiledVerifyPLEHook(
                                    emb_arr,
                                    context_len=int(ple_emb.context_len),
                                    eos_id=int(ple_emb.eos_id),
                                )
                                installed_ple_hooks.append(ple_emb)
                    with (
                        attention_phase("decode_verify"),
                        model_forward_kind("target_verify"),
                        exact_verify(exact_flag),
                        row_stable_verify(row_stable_flag),
                        compiled_step_body(),
                        verify_capture_scope(),
                        compiled_verify_ple_scope(compiled_aux),
                        deferred_ctx,
                        smode_nax_ctx,
                    ):
                        logits = text_model(input_ids, cache=shadow, taps=taps_dict)
                finally:
                    for ple_emb in installed_ple_hooks:
                        ple_emb._gpu_ple_table = None
                    if use_deferred_gdn:
                        for idx in deferred_indices:
                            shadow[idx]._mtplx_deferred_prev = None

                tap_rows = [
                    reduce_widened_tap(
                        inner,
                        layer_idx,
                        taps_dict[layer_idx],
                        hidden_size=hidden_size,
                    )[0]
                    for layer_idx in tap_layers
                ]
                concatenated_taps = mx.concatenate(tap_rows, axis=-1)

                schema: list[tuple[int, bool]] = []
                captures_flat: list[mx.array] = []
                for idx, layer in enumerate(inner.layers):
                    if not getattr(layer, "is_linear", False):
                        continue
                    entry = shadow[idx]
                    rows = getattr(entry, "_mtplx_verify_rows", None)
                    if rows is None or len(rows) != len(_GDN_ROW_NAMES):
                        raise RuntimeError(
                            f"block_draft widened verify missing GDN rows at layer {idx}"
                        )
                    if use_deferred_gdn:
                        # Native-width packed capture (proj, k, v) with zero padding copies.
                        captures_flat.extend((rows[0], rows[1], rows[3]))
                    else:
                        captures_flat.extend(rows)
                    has_ple = getattr(layer, "ple", None) is not None
                    if has_ple and not use_deferred_ple:
                        ple_rows = getattr(entry, "_mtplx_verify_ple", None)
                        if ple_rows is None or len(ple_rows) != len(_PLE_ROW_NAMES):
                            raise RuntimeError(
                                f"block_draft widened verify missing PLE rows at layer {idx}"
                            )
                        captures_flat.extend(ple_rows)
                    schema.append((idx, has_ple and not use_deferred_ple))
                if ple_specs:
                    for p_idx, clen, _nctx, _cdim, _cdt in ple_specs:
                        p_entry = shadow[p_idx]
                        cur_rows = p_entry.cache[2][:, clen - int(width) : clen, :]
                        captures_flat.append(cur_rows)
                        captures_flat.append(input_ids.astype(mx.int64))
                        comm_conv, comm_ng = ple_committed[p_idx]
                        p_entry.cache[2] = comm_conv
                        p_entry.cache[3] = comm_ng
                host["capture_schema"] = schema
                host["capture_leaf_count"] = len(captures_flat)
            else:
                _cap_backend = (
                    "linear_gdn_from_conv_tape"
                    if _hybrid_conv_tape_supported(inner)
                    else None
                )
                with (
                    attention_phase("decode_verify"),
                    model_forward_kind("target_verify"),
                    exact_verify(exact_flag),
                    row_stable_verify(row_stable_flag),
                    compiled_step_body(),
                ):
                    logits, captures = forward_with_gdn_capture(
                        text_model,
                        input_ids,
                        cache=shadow,
                        return_hidden=False,
                        capture_backend=_cap_backend,
                        taps=taps_dict,
                    )

                concatenated_taps = mx.concatenate(
                    [taps_dict[layer_idx][0] for layer_idx in tap_layers],
                    axis=-1,
                )

                hybrid_schema: list[tuple[int, tuple[str, ...], dict[str, Any]]] = []
                captures_flat = []
                for layer_idx in sorted(k for k in captures if isinstance(k, int)):
                    cap = captures[layer_idx]
                    arr_keys = tuple(
                        k for k, v in cap.items() if isinstance(v, mx.array)
                    )
                    meta = {
                        k: v for k, v in cap.items() if not isinstance(v, mx.array)
                    }
                    for k in arr_keys:
                        captures_flat.append(cap[k])
                    hybrid_schema.append((layer_idx, arr_keys, meta))
                host["capture_schema"] = hybrid_schema
                host["capture_leaf_count"] = len(captures_flat)

            state_out: list[mx.array] = []
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind in ("qsa", "nemochonk_gdp", "nemochonk_dsa"):
                    state_out.extend(entry.state_leaves)
                else:
                    state_out.extend(entry.cache[:n_leaves])

            read_out: tuple[mx.array, ...] = ()
            if read_plan is not None:
                read_out = step_read(logits, read_plan)
            host["read_leaf_count"] = len(read_out)
            accept_out: tuple[mx.array, ...] = ()
            if full_vocab_accept_sampler is not None:
                assert q_ids_in is not None and q_probs_in is not None
                assert u_acc_in is not None and u_smp_in is not None
                dec_arr, _alpha_arr, ok_arr = _nemochonk_on_device_accept(
                    logits[0],
                    input_ids[0, 1 : int(width)],
                    q_ids_in,
                    q_probs_in,
                    full_vocab_accept_sampler,
                    u_acc_in,
                    u_smp_in,
                )
                accept_out = (dec_arr, ok_arr)
            elif accept_sampler_obj is not None and read_plan is not None and read_out:
                assert accept_spec is not None
                assert q_ids_in is not None and q_probs_in is not None
                assert u_acc_in is not None and u_smp_in is not None
                b_res = batched_stochastic_accept_from_step_read(
                    input_ids[0, 1 : int(width)],
                    q_ids_in,
                    q_probs_in,
                    read_out,
                    read_plan,
                    accept_sampler_obj,
                    u_acc_in,
                    u_smp_in,
                    vocab_size=int(accept_spec[1]),
                )
                if b_res is not None:
                    dec_arr, _alpha_arr, ok_arr = b_res
                    accept_out = (dec_arr, ok_arr)
            host["has_fused_accept"] = bool(accept_out)
            return (
                logits,
                concatenated_taps,
                *captures_flat,
                *state_out,
                *read_out,
                *accept_out,
            )

        compiled_fn = mx.compile(verify_step)
        _lru_put(self._compiled_programs, key, (compiled_fn, host), _MAX_COMPILED_PROGRAMS)
        return compiled_fn, host

    def _get_compiled_fused_round_program(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        verify_width: int,
        ring_cap: int,
        cand_width: int,
        ring_dtype: mx.Dtype,
        exact_flag: bool,
        row_stable_flag: bool,
        smode_tag: str,
        propose_width: int | None = None,
        prev_tap_rows: int | None = None,
        tap_pad_max: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        qsa_gather_sig = tuple(
            bool(getattr(self.cache[idx], "fixed_rows_gather", False))
            for idx, kind, _ in self._state_plan
            if kind == "qsa"
        )
        width = int(verify_width)
        block_size = int(self.block_size)
        p_width = width if propose_width is None else max(width, min(int(propose_width), block_size))
        obs_rows = block_size if prev_tap_rows is None else int(prev_tap_rows)
        if obs_rows < 1 or obs_rows > block_size:
            raise ValueError(f"prev_tap_rows={obs_rows} out of range [1, {block_size}]")
        resolved_tap_pad_max = (
            (width if _env_flag(_TAP_UNPAD_ENV, default=True) else block_size)
            if tap_pad_max is None
            else int(tap_pad_max)
        )
        if resolved_tap_pad_max < width or resolved_tap_pad_max > block_size:
            raise ValueError(
                f"tap_pad_max={resolved_tap_pad_max} out of range [{width}, {block_size}]"
            )
        use_deferred_ple = bool(self._deferred_ple_enabled)
        key = (
            id(drafter_rt),
            obs_rows,
            width,
            p_width,
            resolved_tap_pad_max,
            int(ring_cap),
            int(cand_width),
            str(ring_dtype),
            self.tap_layers,
            self.tap_mode,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
            bool(use_deferred_ple),
            tuple(self._state_plan),
            qsa_gather_sig,
        )
        cached = _lru_get(self._round_programs, key)
        if cached is not None:
            return cached

        observe_propose = drafter_rt.build_fused_observe_propose_greedy_callable(
            ring_cap=ring_cap,
            width=cand_width,
            ring_dtype=ring_dtype,
            propose_block_size=p_width,
            observe_rows=obs_rows,
        )
        text_model = self.text_model
        inner = self.inner
        tap_layers = self.tap_layers
        hidden_size = self.hidden_size
        plan = list(self._state_plan)
        n_state = sum(n for _idx, _kind, n in plan)
        deferred_indices = tuple(idx for idx, _ in self._deferred_gdn_specs)
        n_deferred = 3 * len(deferred_indices)
        ple_specs = tuple(self._deferred_ple_specs) if use_deferred_ple else ()
        n_deferred_ple = 2 * len(ple_specs)
        ple_conv_aranges = {
            p_idx: self._shared_ple_arange(clen)
            for p_idx, clen, _nctx, _cdim, _cdt in ple_specs
        }
        ple_ng_aranges = {
            p_idx: self._shared_ple_arange(nctx)
            for p_idx, _clen, nctx, _cdim, _cdt in ple_specs
        }
        need_tap_pad = width < resolved_tap_pad_max
        tap_pad_n = resolved_tap_pad_max - width if need_tap_pad else 0
        host: dict[str, Any] = {
            "active_shadow": None,
            "capture_schema": None,
            "capture_leaf_count": 0,
            "deferred_ple": bool(use_deferred_ple),
        }

        def round_step(
            prev_taps_3d: mx.array,
            prev_pos_arr: mx.array,
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            rope_delta: mx.array,
            deferred_prev_keep: mx.array,
            *tail_args: mx.array,
        ):
            shadow = host["active_shadow"]
            if shadow is None:
                raise RuntimeError("block_draft fused round traced without live shadow cache")

            state_in = tail_args[:n_state]
            deferred_prev_flat = tail_args[n_state : n_state + n_deferred]
            deferred_ple_prev_flat = tail_args[
                n_state + n_deferred : n_state + n_deferred + n_deferred_ple
            ]
            flat_ring_kv = tail_args[n_state + n_deferred + n_deferred_ple :]

            block_ids, *updated_ring_kv = observe_propose(
                prev_taps_3d,
                prev_pos_arr,
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                *flat_ring_kv,
            )
            verify_block_ids = block_ids[:, :width] if p_width > width else block_ids

            pos = 0
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    entry.set_state_leaves(state_in[pos : pos + n_leaves])
                    entry.rope_delta = rope_delta
                elif kind in ("nemochonk_gdp", "nemochonk_dsa"):
                    entry.set_state_leaves(state_in[pos : pos + n_leaves])
                elif kind in ("full_attn", "paged_attn"):
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                    if hasattr(entry, "rollback_state"):
                        for slot in range(len(entry.rollback_state)):
                            entry.rollback_state[slot] = None
                    entry.rope_delta = rope_delta
                else:
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos + slot]
                pos += n_leaves

            dpos = 0
            for idx in deferred_indices:
                shadow[idx]._mtplx_deferred_prev = tuple(
                    deferred_prev_flat[dpos : dpos + 3]
                )
                dpos += 3

            ple_committed: dict[int, tuple[mx.array, mx.array]] = {}
            if ple_specs:
                keep0 = deferred_prev_keep[0]
                for p_i, (p_idx, _clen, _nctx, _cdim, _cdt) in enumerate(ple_specs):
                    p_entry = shadow[p_idx]
                    prev_rows = deferred_ple_prev_flat[2 * p_i]
                    prev_ids = deferred_ple_prev_flat[2 * p_i + 1]
                    full_conv = mx.concatenate([p_entry.cache[2], prev_rows], axis=1)
                    comm_conv = mx.take(full_conv, keep0 + ple_conv_aranges[p_idx], axis=1)
                    full_ng = mx.concatenate([p_entry.cache[3], prev_ids], axis=1)
                    comm_ng = mx.take(full_ng, keep0 + ple_ng_aranges[p_idx], axis=1)
                    p_entry.cache[2] = comm_conv
                    p_entry.cache[3] = comm_ng
                    ple_committed[p_idx] = (comm_conv, comm_ng)

            taps_dict: dict[Any, Any] = {layer_idx: None for layer_idx in tap_layers}
            taps_dict["_reduced"] = True
            from ..kernels.nax_verify_qmm import smode_nax_verify_scope
            from ..models.qwen4_exp import (
                compiled_verify_ple_scope,
                deferred_gdn_verify_scope,
                verify_capture_scope,
            )

            smode_nax_ctx = (
                smode_nax_verify_scope(True)
                if smode_tag != "lossless"
                else contextlib.nullcontext()
            )
            try:
                with (
                    attention_phase("decode_verify"),
                    model_forward_kind("target_verify"),
                    exact_verify(exact_flag),
                    row_stable_verify(row_stable_flag),
                    compiled_step_body(),
                    verify_capture_scope(),
                    compiled_verify_ple_scope(None),
                    deferred_gdn_verify_scope(deferred_prev_keep),
                    smode_nax_ctx,
                ):
                    logits = text_model(verify_block_ids, cache=shadow, taps=taps_dict)
            finally:
                for idx in deferred_indices:
                    shadow[idx]._mtplx_deferred_prev = None

            tap_rows = [
                reduce_widened_tap(
                    inner,
                    layer_idx,
                    taps_dict[layer_idx],
                    hidden_size=hidden_size,
                )[0]
                for layer_idx in tap_layers
            ]
            concatenated_taps = mx.concatenate(tap_rows, axis=-1)
            # Keep the inter-round tap buffer strictly in the drafter's native
            # ring dtype (BF16 on BF16-trained drafters, avoiding FP16 >65,504
            # SwiGLU overflow while stabilizing block_draft.round signatures
            # across cold/warm turns and M=4/M=8 transitions on FP16 targets).
            if ring_dtype in (mx.bfloat16, mx.float16) and concatenated_taps.dtype != ring_dtype:
                concatenated_taps = concatenated_taps.astype(ring_dtype)
            if need_tap_pad:
                if tap_pad_n == width:
                    concatenated_taps = mx.concatenate(
                        [concatenated_taps, concatenated_taps], axis=0
                    )
                else:
                    concatenated_taps = mx.pad(concatenated_taps, [(0, tap_pad_n), (0, 0)])
            concatenated_taps = concatenated_taps.reshape(1, resolved_tap_pad_max, -1)

            schema: list[tuple[int, bool]] = []
            captures_flat: list[mx.array] = []
            for idx, layer in enumerate(inner.layers):
                if not getattr(layer, "is_linear", False):
                    continue
                entry = shadow[idx]
                rows = getattr(entry, "_mtplx_verify_rows", None)
                if rows is None or len(rows) != len(_GDN_ROW_NAMES):
                    raise RuntimeError(
                        f"block_draft fused round missing GDN rows at layer {idx}"
                    )
                captures_flat.extend((rows[0], rows[1], rows[3]))
                has_ple = getattr(layer, "ple", None) is not None
                if has_ple and not use_deferred_ple:
                    ple_rows = getattr(entry, "_mtplx_verify_ple", None)
                    if ple_rows is None or len(ple_rows) != len(_PLE_ROW_NAMES):
                        raise RuntimeError(
                            f"block_draft fused round missing PLE rows at layer {idx}"
                        )
                    captures_flat.extend(ple_rows)
                schema.append((idx, has_ple and not use_deferred_ple))
            if ple_specs:
                for p_idx, clen, _nctx, _cdim, _cdt in ple_specs:
                    p_entry = shadow[p_idx]
                    cur_rows = p_entry.cache[2][:, clen - width : clen, :]
                    captures_flat.append(cur_rows)
                    captures_flat.append(verify_block_ids.astype(mx.int64))
                    comm_conv, comm_ng = ple_committed[p_idx]
                    p_entry.cache[2] = comm_conv
                    p_entry.cache[3] = comm_ng
            host["capture_schema"] = schema
            host["capture_leaf_count"] = len(captures_flat)

            state_out: list[mx.array] = []
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    state_out.extend(entry.state_leaves)
                else:
                    state_out.extend(entry.cache[:n_leaves])

            greedy_ids, greedy_bad = step_read(logits, GREEDY_STEP_READ_PLAN)
            return (
                block_ids,
                greedy_ids,
                greedy_bad,
                concatenated_taps,
                *captures_flat,
                *state_out,
                *updated_ring_kv,
            )

        compiled_fn = mx.compile(round_step)
        _lru_put(self._round_programs, key, (compiled_fn, host), _MAX_ROUND_PROGRAMS)
        return compiled_fn, host

    def _fused_round_site_keys(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        ring: StaticContextRing,
        cand_width: int,
        width: int,
        read_plan: tuple[int, float, bool] | None = None,
        propose_width: int | None = None,
        observe_rows: int | None = None,
        tap_pad_max: int | None = None,
        accept_spec: tuple[float, int] | None = None,
    ) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
        exact_flag = bool(self.smode_session is None and read_plan is None)
        row_stable_flag = bool(self.smode_session is None and read_plan is None)
        smode_tag = _smode_tag(self.smode_session)
        cap_sig = self._cache_capacity_signature(width=int(width))
        p_width = int(width) if propose_width is None else int(propose_width)
        obs_rows = int(self.block_size) if observe_rows is None else int(observe_rows)
        out_tap_rows = int(self.block_size) if tap_pad_max is None else int(tap_pad_max)
        family = (
            id(drafter_rt),
            int(ring.capacity),
            int(cand_width),
            str(ring.dtype),
            bool(drafter_rt._compact_head is not None),
            self.tap_layers,
            self.tap_mode,
            bool(exact_flag),
            bool(row_stable_flag),
            smode_tag,
            bool(self._deferred_ple_enabled),
            read_plan,
            accept_spec,
        )
        kin = (*family, int(width), p_width, obs_rows, out_tap_rows)
        geometry = (*kin, cap_sig)
        return family, kin, geometry

    def should_seal_full_width_first(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        ring: StaticContextRing,
        candidates: int | None,
        committed_tokens: int,
        read_plan: tuple[int, float, bool] | None = None,
        accept_spec: tuple[float, int] | None = None,
        target_width: int | None = None,
        propose_width: int | None = None,
        tap_unpad: bool = True,
    ) -> bool:
        """True when ``target_width`` (default ``block_size``) is past ``quiet_start`` and not yet sealed."""

        if not (self._native_enabled and drafter_rt._native_enabled and mx.default_device() == mx.gpu):
            return False
        site = _round_site(self.rt, drafter_rt, is_widened=self.is_widened)
        if site is None or site.declined():
            return False
        cand_width = drafter_rt._resolve_width(candidates)
        full_w = int(self.block_size)
        seal_w = full_w if target_width is None else max(2, min(int(target_width), full_w))
        p_w = seal_w if propose_width is None else max(seal_w, min(int(propose_width), full_w))
        tap_rows = seal_w if tap_unpad else full_w
        family, _kin, geom_target = self._fused_round_site_keys(
            drafter_rt=drafter_rt,
            ring=ring,
            cand_width=cand_width,
            width=seal_w,
            read_plan=read_plan,
            propose_width=p_w,
            observe_rows=tap_rows,
            tap_pad_max=tap_rows,
            accept_spec=accept_spec,
        )
        if _site_has_live_program(site, geom_target):
            return False
        return not self._verify_is_quiet(site, committed_tokens, family, geometry=geom_target)

    def _get_compiled_fused_round_sampled_program(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        verify_width: int,
        ring_cap: int,
        cand_width: int,
        ring_dtype: mx.Dtype,
        read_plan: tuple[int, float, bool],
        smode_tag: str,
        propose_width: int | None = None,
        prev_tap_rows: int | None = None,
        tap_pad_max: int | None = None,
        accept_top_p: float | None = None,
        vocab_size: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        qsa_gather_sig = tuple(
            bool(getattr(self.cache[idx], "fixed_rows_gather", False))
            for idx, kind, _ in self._state_plan
            if kind == "qsa"
        )
        width = int(verify_width)
        block_size = int(self.block_size)
        p_width = width if propose_width is None else max(width, min(int(propose_width), block_size))
        obs_rows = block_size if prev_tap_rows is None else int(prev_tap_rows)
        if obs_rows < 1 or obs_rows > block_size:
            raise ValueError(f"prev_tap_rows={obs_rows} out of range [1, {block_size}]")
        resolved_tap_pad_max = (
            (width if _env_flag(_TAP_UNPAD_ENV, default=True) else block_size)
            if tap_pad_max is None
            else int(tap_pad_max)
        )
        if resolved_tap_pad_max < width or resolved_tap_pad_max > block_size:
            raise ValueError(
                f"tap_pad_max={resolved_tap_pad_max} out of range [{width}, {block_size}]"
            )
        accept_spec: tuple[float, int] | None = (
            (float(accept_top_p) if read_plan[2] else 1.0, int(vocab_size))
            if (accept_top_p is not None and vocab_size is not None and width >= 2)
            else None
        )
        use_deferred_ple = bool(self._deferred_ple_enabled)
        key = (
            "sampled",
            id(drafter_rt),
            obs_rows,
            width,
            p_width,
            resolved_tap_pad_max,
            int(ring_cap),
            int(cand_width),
            str(ring_dtype),
            self.tap_layers,
            self.tap_mode,
            read_plan,
            accept_spec,
            smode_tag,
            bool(use_deferred_ple),
            tuple(self._state_plan),
            qsa_gather_sig,
        )
        cached = _lru_get(self._round_programs, key)
        if cached is not None:
            return cached

        observe_propose_sampled = drafter_rt.build_fused_observe_propose_sampled_callable(
            ring_cap=ring_cap,
            width=cand_width,
            ring_dtype=ring_dtype,
            propose_block_size=p_width,
            observe_rows=obs_rows,
        )
        text_model = self.text_model
        inner = self.inner
        tap_layers = self.tap_layers
        hidden_size = self.hidden_size
        plan = list(self._state_plan)
        n_state = sum(n for _idx, _kind, n in plan)
        deferred_indices = tuple(idx for idx, _ in self._deferred_gdn_specs)
        n_deferred = 3 * len(deferred_indices)
        ple_specs = tuple(self._deferred_ple_specs) if use_deferred_ple else ()
        n_deferred_ple = 2 * len(ple_specs)
        ple_conv_aranges = {
            p_idx: self._shared_ple_arange(clen)
            for p_idx, clen, _nctx, _cdim, _cdt in ple_specs
        }
        ple_ng_aranges = {
            p_idx: self._shared_ple_arange(nctx)
            for p_idx, _clen, nctx, _cdim, _cdt in ple_specs
        }
        need_tap_pad = width < resolved_tap_pad_max
        tap_pad_n = resolved_tap_pad_max - width if need_tap_pad else 0
        accept_sampler_obj = (
            Sampler(
                temperature=float(read_plan[1]),
                top_p=float(accept_spec[0]),
                top_k=int(read_plan[0]),
            )
            if accept_spec is not None
            else None
        )
        host: dict[str, Any] = {
            "active_shadow": None,
            "capture_schema": None,
            "capture_leaf_count": 0,
            "read_leaf_count": 0,
            "has_fused_accept": False,
            "deferred_ple": bool(use_deferred_ple),
        }

        def round_step_sampled(
            prev_taps_3d: mx.array,
            prev_pos_arr: mx.array,
            anchor_id_arr: mx.array,
            pos_arr: mx.array,
            ring_start_arr: mx.array,
            ring_end_arr: mx.array,
            uniforms_arr: mx.array,
            sampler_params_arr: mx.array,
            rope_delta: mx.array,
            deferred_prev_keep: mx.array,
            *tail_args: mx.array,
        ):
            shadow = host["active_shadow"]
            if shadow is None:
                raise RuntimeError("block_draft fused sampled round traced without live shadow cache")

            if accept_spec is not None:
                u_acc_in = tail_args[0]
                u_smp_in = tail_args[1]
                tail_off = 2
            else:
                u_acc_in = None
                u_smp_in = None
                tail_off = 0
            state_in = tail_args[tail_off : tail_off + n_state]
            deferred_prev_flat = tail_args[
                tail_off + n_state : tail_off + n_state + n_deferred
            ]
            deferred_ple_prev_flat = tail_args[
                tail_off + n_state + n_deferred : tail_off + n_state + n_deferred + n_deferred_ple
            ]
            flat_ring_kv = tail_args[tail_off + n_state + n_deferred + n_deferred_ple :]

            block_ids, cand_ids, q_probs, *updated_ring_kv = observe_propose_sampled(
                prev_taps_3d,
                prev_pos_arr,
                anchor_id_arr,
                pos_arr,
                ring_start_arr,
                ring_end_arr,
                uniforms_arr,
                sampler_params_arr,
                *flat_ring_kv,
            )
            verify_block_ids = block_ids[:, :width] if p_width > width else block_ids
            if p_width > width:
                cand_ids = cand_ids[: width - 1]
                q_probs = q_probs[: width - 1]

            pos_i = 0
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    entry.set_state_leaves(state_in[pos_i : pos_i + n_leaves])
                    entry.rope_delta = rope_delta
                else:
                    for slot in range(n_leaves):
                        entry.cache[slot] = state_in[pos_i + slot]
                pos_i += n_leaves

            dpos = 0
            for idx in deferred_indices:
                shadow[idx]._mtplx_deferred_prev = tuple(deferred_prev_flat[dpos : dpos + 3])
                dpos += 3

            ple_committed: dict[int, tuple[mx.array, mx.array]] = {}
            if ple_specs:
                keep0 = deferred_prev_keep[0]
                ppos = 0
                for p_idx, _clen, _nctx, _cdim, _cdt in ple_specs:
                    p_entry = shadow[p_idx]
                    prev_rows = deferred_ple_prev_flat[ppos]
                    prev_ids = deferred_ple_prev_flat[ppos + 1]
                    ppos += 2
                    full_conv = mx.concatenate([p_entry.cache[2], prev_rows], axis=1)
                    comm_conv = mx.take(full_conv, keep0 + ple_conv_aranges[p_idx], axis=1)
                    full_ng = mx.concatenate([p_entry.cache[3], prev_ids], axis=1)
                    comm_ng = mx.take(full_ng, keep0 + ple_ng_aranges[p_idx], axis=1)
                    p_entry.cache[2] = comm_conv
                    p_entry.cache[3] = comm_ng
                    ple_committed[p_idx] = (comm_conv, comm_ng)

            taps_dict: dict[Any, Any] = {layer_idx: None for layer_idx in tap_layers}
            taps_dict["_reduced"] = True
            from ..kernels.nax_verify_qmm import smode_nax_verify_scope
            from ..models.qwen4_exp import (
                compiled_verify_ple_scope,
                deferred_gdn_verify_scope,
                verify_capture_scope,
            )

            smode_nax_ctx = (
                smode_nax_verify_scope(True)
                if smode_tag != "lossless"
                else contextlib.nullcontext()
            )
            try:
                with (
                    attention_phase("decode_verify"),
                    model_forward_kind("target_verify"),
                    exact_verify(False),
                    row_stable_verify(False),
                    compiled_step_body(),
                    verify_capture_scope(),
                    compiled_verify_ple_scope(None),
                    deferred_gdn_verify_scope(deferred_prev_keep),
                    smode_nax_ctx,
                ):
                    logits = text_model(verify_block_ids, cache=shadow, taps=taps_dict)
            finally:
                for idx in deferred_indices:
                    shadow[idx]._mtplx_deferred_prev = None

            tap_rows = [
                reduce_widened_tap(
                    inner,
                    layer_idx,
                    taps_dict[layer_idx],
                    hidden_size=hidden_size,
                )[0]
                for layer_idx in tap_layers
            ]
            concatenated_taps = mx.concatenate(tap_rows, axis=-1)
            # Keep the inter-round tap buffer strictly in the drafter's native
            # ring dtype (BF16 on BF16-trained drafters, avoiding FP16 >65,504
            # SwiGLU overflow while stabilizing block_draft.round signatures
            # across cold/warm turns and M=4/M=8 transitions on FP16 targets).
            if ring_dtype in (mx.bfloat16, mx.float16) and concatenated_taps.dtype != ring_dtype:
                concatenated_taps = concatenated_taps.astype(ring_dtype)
            if need_tap_pad:
                if tap_pad_n == width:
                    concatenated_taps = mx.concatenate(
                        [concatenated_taps, concatenated_taps], axis=0
                    )
                else:
                    concatenated_taps = mx.pad(concatenated_taps, [(0, tap_pad_n), (0, 0)])
            concatenated_taps = concatenated_taps.reshape(1, resolved_tap_pad_max, -1)

            schema: list[tuple[int, bool]] = []
            captures_flat: list[mx.array] = []
            for idx, layer in enumerate(inner.layers):
                if not getattr(layer, "is_linear", False):
                    continue
                entry = shadow[idx]
                rows = getattr(entry, "_mtplx_verify_rows", None)
                if rows is None or len(rows) != len(_GDN_ROW_NAMES):
                    raise RuntimeError(
                        f"block_draft fused sampled round missing GDN rows at layer {idx}"
                    )
                captures_flat.extend((rows[0], rows[1], rows[3]))
                has_ple = getattr(layer, "ple", None) is not None
                if has_ple and not use_deferred_ple:
                    ple_rows = getattr(entry, "_mtplx_verify_ple", None)
                    if ple_rows is None or len(ple_rows) != len(_PLE_ROW_NAMES):
                        raise RuntimeError(
                            f"block_draft fused sampled round missing PLE rows at layer {idx}"
                        )
                    captures_flat.extend(ple_rows)
                schema.append((idx, has_ple and not use_deferred_ple))
            if ple_specs:
                for p_idx, clen, _nctx, _cdim, _cdt in ple_specs:
                    p_entry = shadow[p_idx]
                    cur_rows = p_entry.cache[2][:, clen - width : clen, :]
                    captures_flat.append(cur_rows)
                    captures_flat.append(verify_block_ids.astype(mx.int64))
                    comm_conv, comm_ng = ple_committed[p_idx]
                    p_entry.cache[2] = comm_conv
                    p_entry.cache[3] = comm_ng
            host["capture_schema"] = schema
            host["capture_leaf_count"] = len(captures_flat)

            state_out: list[mx.array] = []
            for idx, kind, n_leaves in plan:
                entry = shadow[idx]
                if kind == "qsa":
                    state_out.extend(entry.state_leaves)
                else:
                    state_out.extend(entry.cache[:n_leaves])

            read_out = step_read(logits, read_plan)
            host["read_leaf_count"] = len(read_out)
            accept_out: tuple[mx.array, ...] = ()
            if accept_sampler_obj is not None and read_out:
                assert accept_spec is not None
                assert u_acc_in is not None and u_smp_in is not None
                b_res = batched_stochastic_accept_from_step_read(
                    verify_block_ids[0, 1:width],
                    cand_ids,
                    q_probs,
                    read_out,
                    read_plan,
                    accept_sampler_obj,
                    u_acc_in,
                    u_smp_in,
                    vocab_size=int(accept_spec[1]),
                )
                if b_res is not None:
                    dec_arr, _alpha_arr, ok_arr = b_res
                    accept_out = (dec_arr, ok_arr)
            host["has_fused_accept"] = bool(accept_out)
            return (
                block_ids,
                cand_ids,
                q_probs,
                logits,
                concatenated_taps,
                *captures_flat,
                *state_out,
                *updated_ring_kv,
                *read_out,
                *accept_out,
            )

        compiled_fn = mx.compile(round_step_sampled)
        _lru_put(self._round_programs, key, (compiled_fn, host), _MAX_ROUND_PROGRAMS)
        return compiled_fn, host

    def fused_round_sampled(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        ring: Any,
        prev_taps_3d: mx.array,
        prev_pos: int,
        anchor: int,
        pos: int,
        candidates: int | None,
        uniforms: mx.array,
        sampler_params: mx.array,
        read_plan: tuple[int, float, bool],
        committed_tokens: int,
        verify_width: int | None = None,
        propose_width: int | None = None,
        u_accept: mx.array | None = None,
        u_sample: mx.array | None = None,
        accept_sampler: Sampler | None = None,
        vocab_size: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        tuple[mx.array, ...],
        mx.array,
        str,
        tuple[mx.array, mx.array] | None,
    ]:
        """Run ``observe + propose + sampled_chain + deferred-GDN verify + step_read [+ accept]`` in ONE CB."""

        width = int(self.block_size if verify_width is None else verify_width)
        block_size = int(self.block_size)
        p_width = width if propose_width is None else max(width, min(int(propose_width), block_size))
        if prev_taps_3d.ndim != 3:
            raise ValueError(f"expected 3D prev_taps_3d, got shape {tuple(prev_taps_3d.shape)}")
        obs_rows = int(prev_taps_3d.shape[1])
        if obs_rows < 1 or obs_rows > block_size:
            raise ValueError(f"prev_taps_3d rows={obs_rows} out of range [1, {block_size}]")
        tap_pad_max = width if _env_flag(_TAP_UNPAD_ENV, default=True) else block_size
        fuse_accept = (
            u_accept is not None
            and u_sample is not None
            and accept_sampler is not None
            and vocab_size is not None
            and width >= 2
        )
        accept_spec: tuple[float, int] | None = (
            (float(accept_sampler.top_p) if read_plan[2] else 1.0, int(vocab_size))
            if fuse_accept
            else None
        )
        self.finalize_pending_verify()
        self._ensure_verify_capacity(width)
        if self._deferred_pending_keep > 0 and self._deferred_prev_width != width:
            self.flush_deferred_gdn()
        use_deferred_ple = bool(self._deferred_ple_enabled)
        fast_deferred = (not self._has_ple_layers) or use_deferred_ple
        before_states = (
            None
            if fast_deferred
            else snapshot_untrimmable_cache_lazy(self.cache).states
        )

        cand_width = drafter_rt._resolve_width(candidates)
        smode_tag = _smode_tag(self.smode_session)

        if (
            ring.dtype in (mx.bfloat16, mx.float16)
            and prev_taps_3d.dtype != ring.dtype
        ):
            prev_taps_3d = prev_taps_3d.astype(ring.dtype)

        fn, host = self._get_compiled_fused_round_sampled_program(
            drafter_rt=drafter_rt,
            verify_width=width,
            ring_cap=int(ring.capacity),
            cand_width=cand_width,
            ring_dtype=ring.dtype,
            read_plan=read_plan,
            smode_tag=smode_tag,
            propose_width=p_width,
            prev_tap_rows=obs_rows,
            tap_pad_max=tap_pad_max,
            accept_top_p=(accept_spec[0] if accept_spec is not None else None),
            vocab_size=(accept_spec[1] if accept_spec is not None else None),
        )

        state_in = self._read_state_leaves()
        pending_keep = int(self._deferred_pending_keep)
        prev_keep_arr = self._deferred_keep_arrays[pending_keep]
        prev_caps = (
            self._deferred_prev_captures
            if pending_keep > 0
            else self._deferred_zeros_for_width(width)
        )
        self._deferred_prev_captures = []
        deferred_prev_flat: list[mx.array] = []
        for cap3 in prev_caps:
            deferred_prev_flat.extend(cap3)
        del prev_caps
        if use_deferred_ple:
            prev_ple = (
                self._deferred_ple_prev_captures
                if pending_keep > 0
                else self._deferred_ple_zeros_for_width(width)
            )
            self._deferred_ple_prev_captures = []
            for pair in prev_ple:
                deferred_prev_flat.extend(pair)
            del prev_ple
        self._deferred_pending_keep = 0
        self._deferred_prev_width = 0

        dirty_round: list[mx.array] = [uniforms]
        if self._dirty_commit_offsets:
            dirty_round.extend(self._dirty_commit_offsets)
            self._dirty_commit_offsets.clear()
        prev_pos_arr, d0 = _write_i32_slot(self._scalar_i32_slots, "r_prev_pos", (1,), (int(prev_pos),))
        anchor_id_arr, d1 = _write_i32_slot(self._scalar_i32_slots, "r_anchor", (1, 1), (int(anchor),))
        pos_arr, d2 = _write_i32_slot(self._scalar_i32_slots, "r_pos", (1,), (int(pos),))
        ring_start_arr, d3 = _write_i32_slot(self._scalar_i32_slots, "r_ring_start", (1,), (int(ring.start),))
        ring_end_arr, d4 = _write_i32_slot(self._scalar_i32_slots, "r_ring_end", (1,), (int(ring.end),))
        for _a, _d in (
            (prev_pos_arr, d0),
            (anchor_id_arr, d1),
            (pos_arr, d2),
            (ring_start_arr, d3),
            (ring_end_arr, d4),
        ):
            if _d:
                dirty_round.append(_a)
        assert self._rope_delta_arr is not None
        rope_delta_arr = self._rope_delta_arr

        n_ring_layers = int(ring.num_layers)
        flat_ring_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
        ring.keys = []
        ring.values = []

        accept_inputs: tuple[mx.array, ...] = ()
        if fuse_accept:
            assert u_accept is not None and u_sample is not None
            accept_inputs = (u_accept, u_sample)
            dirty_round.extend(accept_inputs)
        first_input = 10 + len(accept_inputs)
        n_state = len(state_in)
        inputs = [
            prev_taps_3d,
            prev_pos_arr,
            anchor_id_arr,
            pos_arr,
            ring_start_arr,
            ring_end_arr,
            uniforms,
            sampler_params,
            rope_delta_arr,
            prev_keep_arr,
            *accept_inputs,
            *state_in,
            *deferred_prev_flat,
            *flat_ring_kv,
        ]
        # Release extra Python holder refs before site.begin so native replay
        # does not trip state_shared refusals on clobbered state/deferred banks.
        del flat_ring_kv, state_in, deferred_prev_flat

        family, kin, geometry = self._fused_round_site_keys(
            drafter_rt=drafter_rt,
            ring=ring,
            cand_width=cand_width,
            width=width,
            read_plan=read_plan,
            propose_width=p_width,
            observe_rows=obs_rows,
            tap_pad_max=tap_pad_max,
            accept_spec=accept_spec,
        )

        site = (
            _round_site(self.rt, drafter_rt, is_widened=self.is_widened)
            if (
                self._native_enabled
                and drafter_rt._native_enabled
                and mx.default_device() == mx.gpu
            )
            else None
        )
        ticket = None
        if site is not None and not site.declined() and host["capture_schema"] is not None:
            quiet = self._verify_is_quiet(site, committed_tokens, family, geometry=geometry)
            if site.plan(geometry, quiet=quiet, family=family):
                _ensure_round_spin_lead(site)
                first_state_out = 5 + int(host["capture_leaf_count"])
                wkey = (width, first_input, first_state_out)
                windows = self._round_windows_cache.get(wkey)
                if windows is None:
                    windows = _state_windows(
                        self._state_plan,
                        first_input=first_input,
                        first_output=first_state_out,
                        width=width,
                    )
                    self._round_windows_cache[wkey] = windows
                r_trusted = bool(
                    self._round_layout_trusted and id(ring) == self._round_last_ring_id
                )
                ticket = _begin_site_with_overlap(
                    site,
                    geometry,
                    inputs,
                    extra_refs=2,
                    quiet=quiet,
                    planned=True,
                    windows=windows or None,
                    kin=kin,
                    should_stop=should_stop,
                    on_submitted=on_submitted,
                    fast_cache=self._round_fast_layout_cache,
                    layout_trusted=r_trusted,
                    layout_gen=self._round_layout_gen,
                    prefix_check_count=first_input,
                    dirty_inputs=dirty_round if r_trusted else None,
                )

        identity = (id(fn), width)
        try:
            with compiled_dispatch(identity):
                if ticket is not None and ticket.native:
                    outputs = ticket.outputs
                    route = "native"
                else:
                    _clear_shadow_refs(self._shadow, self._state_plan)
                    host["active_shadow"] = self._shadow
                    try:
                        outputs = fn(*inputs)
                    except Exception as exc:
                        if ticket is not None:
                            ticket.abandon(
                                f"exception:{type(exc).__name__}", repr(exc)[:200]
                            )
                        raise
                    finally:
                        host["active_shadow"] = None
                        _clear_shadow_refs(self._shadow, self._state_plan)
                    route = "compiled"
        except BaseException:
            self._round_layout_trusted = False
            self._round_layout_gen += 1
            self._round_last_ring_id = 0
            if not ring.keys:
                tail_kv = inputs[-(2 * n_ring_layers) :]
                ring.keys = [tail_kv[2 * i] for i in range(n_ring_layers)]
                ring.values = [tail_kv[2 * i + 1] for i in range(n_ring_layers)]
            raise

        n_captures = int(host["capture_leaf_count"])
        n_read = int(host["read_leaf_count"])
        has_fused_accept = bool(host.get("has_fused_accept", False))
        capture_end = 5 + n_captures
        state_end = capture_end + n_state
        ring_end_idx = state_end + 2 * n_ring_layers
        read_end = ring_end_idx + n_read
        block_ids = outputs[0]
        cand_ids = outputs[1]
        q_probs = outputs[2]
        logits = outputs[3]
        concatenated_taps = outputs[4]
        captures_flat = outputs[5:capture_end]
        state_out = outputs[capture_end:state_end]
        ring_out = outputs[state_end:ring_end_idx]
        read_out = tuple(outputs[ring_end_idx:read_end])
        fused_accept: tuple[mx.array, mx.array] | None = (
            (outputs[read_end], outputs[read_end + 1]) if has_fused_accept else None
        )

        _rebind_live_cache(self.cache, self._state_plan, state_out)
        ring.keys = [ring_out[2 * i] for i in range(n_ring_layers)]
        ring.values = [ring_out[2 * i + 1] for i in range(n_ring_layers)]

        if fast_deferred:
            n_gdn = len(host["capture_schema"])
            pending_caps = [
                (
                    captures_flat[3 * i],
                    captures_flat[3 * i + 1],
                    captures_flat[3 * i + 2],
                )
                for i in range(n_gdn)
            ]
            if use_deferred_ple:
                ple_off = 3 * n_gdn
                n_ple = len(self._deferred_ple_specs)
                self._pending_deferred_ple_caps = [
                    (captures_flat[ple_off + 2 * j], captures_flat[ple_off + 2 * j + 1])
                    for j in range(n_ple)
                ]
            else:
                self._pending_deferred_ple_caps = None
        else:
            cpos = 0
            pending_caps = []
            for idx, has_ple in host["capture_schema"]:
                cap3 = (
                    captures_flat[cpos],
                    captures_flat[cpos + 1],
                    captures_flat[cpos + 2],
                )
                pending_caps.append(cap3)
                self.cache[idx]._mtplx_verify_rows = cap3
                cpos += 3
                if has_ple:
                    self.cache[idx]._mtplx_verify_ple = tuple(
                        captures_flat[cpos : cpos + len(_PLE_ROW_NAMES)]
                    )
                    cpos += len(_PLE_ROW_NAMES)
            self._pending_deferred_ple_caps = None
        self._pending_deferred_caps = pending_caps
        self._pending = ("widened_deferred", before_states, width)

        del inputs

        if ticket is not None:
            ticket.finish(outputs)

        if route != "native" and (ticket is None or ticket.kind == "fallback"):
            mx.async_eval(*outputs)
            if fused_accept is not None:
                mx.eval(block_ids, fused_accept[0], fused_accept[1])
            else:
                mx.eval(block_ids, cand_ids, q_probs, *read_out)
        if on_submitted is not None and route != "native":
            on_submitted()
        progress_heartbeat.tick()

        self.deferred_gdn_rounds += 1
        self.fused_round_rounds += 1
        if route == "native":
            self._round_layout_trusted = True
            self._round_last_ring_id = id(ring)
            self._verify_layout_trusted = False
            self.fused_round_native_rounds += 1
            self.native_verify_rounds += 1
            drafter_rt.propose_native += 1
        else:
            self._round_layout_trusted = False
            self._round_layout_gen += 1
            self._round_last_ring_id = 0
            self.compiled_verify_rounds += 1
            drafter_rt.propose_compiled += 1
            self._note_site_non_native(
                site,
                ticket,
                fused=True,
                has_capture_schema=host["capture_schema"] is not None,
            )

        return (
            block_ids,
            cand_ids,
            q_probs,
            logits,
            read_out,
            concatenated_taps,
            route,
            fused_accept,
        )

    def fused_round_greedy(
        self,
        *,
        drafter_rt: FastBlockDrafterRuntime,
        ring: Any,
        prev_taps_3d: mx.array,
        prev_pos: int,
        anchor: int,
        pos: int,
        candidates: int | None,
        committed_tokens: int,
        verify_width: int | None = None,
        propose_width: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, str]:
        """Run ``observe + propose + greedy_chain + deferred-GDN verify`` in one CB."""

        width = int(self.block_size if verify_width is None else verify_width)
        block_size = int(self.block_size)
        p_width = width if propose_width is None else max(width, min(int(propose_width), block_size))
        if prev_taps_3d.ndim != 3:
            raise ValueError(f"expected 3D prev_taps_3d, got shape {tuple(prev_taps_3d.shape)}")
        obs_rows = int(prev_taps_3d.shape[1])
        if obs_rows < 1 or obs_rows > block_size:
            raise ValueError(f"prev_taps_3d rows={obs_rows} out of range [1, {block_size}]")
        tap_pad_max = width if _env_flag(_TAP_UNPAD_ENV, default=True) else block_size
        self.finalize_pending_verify()
        self._ensure_verify_capacity(width)
        if self._deferred_pending_keep > 0 and self._deferred_prev_width != width:
            self.flush_deferred_gdn()
        use_deferred_ple = bool(self._deferred_ple_enabled)
        fast_deferred = (not self._has_ple_layers) or use_deferred_ple
        before_states = (
            None
            if fast_deferred
            else snapshot_untrimmable_cache_lazy(self.cache).states
        )

        cand_width = drafter_rt._resolve_width(candidates)
        exact_flag = bool(self.smode_session is None)
        row_stable_flag = bool(self.smode_session is None)
        smode_tag = _smode_tag(self.smode_session)

        if (
            ring.dtype in (mx.bfloat16, mx.float16)
            and prev_taps_3d.dtype != ring.dtype
        ):
            prev_taps_3d = prev_taps_3d.astype(ring.dtype)

        fn, host = self._get_compiled_fused_round_program(
            drafter_rt=drafter_rt,
            verify_width=width,
            ring_cap=int(ring.capacity),
            cand_width=cand_width,
            ring_dtype=ring.dtype,
            exact_flag=exact_flag,
            row_stable_flag=row_stable_flag,
            smode_tag=smode_tag,
            propose_width=p_width,
            prev_tap_rows=obs_rows,
            tap_pad_max=tap_pad_max,
        )

        state_in = self._read_state_leaves()
        pending_keep = int(self._deferred_pending_keep)
        prev_keep_arr = self._deferred_keep_arrays[pending_keep]
        prev_caps = (
            self._deferred_prev_captures
            if pending_keep > 0
            else self._deferred_zeros_for_width(width)
        )
        self._deferred_prev_captures = []
        deferred_prev_flat: list[mx.array] = []
        for cap3 in prev_caps:
            deferred_prev_flat.extend(cap3)
        del prev_caps
        if use_deferred_ple:
            prev_ple = (
                self._deferred_ple_prev_captures
                if pending_keep > 0
                else self._deferred_ple_zeros_for_width(width)
            )
            self._deferred_ple_prev_captures = []
            for pair in prev_ple:
                deferred_prev_flat.extend(pair)
            del prev_ple
        self._deferred_pending_keep = 0
        self._deferred_prev_width = 0

        dirty_round: list[mx.array] = []
        if self._dirty_commit_offsets:
            dirty_round.extend(self._dirty_commit_offsets)
            self._dirty_commit_offsets.clear()
        prev_pos_arr, d0 = _write_i32_slot(self._scalar_i32_slots, "rg_prev_pos", (1,), (int(prev_pos),))
        anchor_id_arr, d1 = _write_i32_slot(self._scalar_i32_slots, "rg_anchor", (1, 1), (int(anchor),))
        pos_arr, d2 = _write_i32_slot(self._scalar_i32_slots, "rg_pos", (1,), (int(pos),))
        ring_start_arr, d3 = _write_i32_slot(self._scalar_i32_slots, "rg_ring_start", (1,), (int(ring.start),))
        ring_end_arr, d4 = _write_i32_slot(self._scalar_i32_slots, "rg_ring_end", (1,), (int(ring.end),))
        for _a, _d in (
            (prev_pos_arr, d0),
            (anchor_id_arr, d1),
            (pos_arr, d2),
            (ring_start_arr, d3),
            (ring_end_arr, d4),
        ):
            if _d:
                dirty_round.append(_a)
        first_input = 8
        assert self._rope_delta_arr is not None
        rope_delta_arr = self._rope_delta_arr

        n_ring_layers = int(ring.num_layers)
        flat_ring_kv = [arr for pair in zip(ring.keys, ring.values) for arr in pair]
        # Drop ring references before invocation so MLX/ReplaySite donate ring KV in place.
        ring.keys = []
        ring.values = []

        n_state = len(state_in)
        inputs = [
            prev_taps_3d,
            prev_pos_arr,
            anchor_id_arr,
            pos_arr,
            ring_start_arr,
            ring_end_arr,
            rope_delta_arr,
            prev_keep_arr,
            *state_in,
            *deferred_prev_flat,
            *flat_ring_kv,
        ]
        # Release extra Python holder refs before site.begin to prevent state_shared.
        del flat_ring_kv, state_in, deferred_prev_flat

        family, kin, geometry = self._fused_round_site_keys(
            drafter_rt=drafter_rt,
            ring=ring,
            cand_width=cand_width,
            width=width,
            propose_width=p_width,
            observe_rows=obs_rows,
            tap_pad_max=tap_pad_max,
        )

        site = (
            _round_site(self.rt, drafter_rt, is_widened=self.is_widened)
            if (
                self._native_enabled
                and drafter_rt._native_enabled
                and mx.default_device() == mx.gpu
            )
            else None
        )
        ticket = None
        if site is not None and not site.declined() and host["capture_schema"] is not None:
            quiet = self._verify_is_quiet(site, committed_tokens, family, geometry=geometry)
            if site.plan(geometry, quiet=quiet, family=family):
                _ensure_round_spin_lead(site)
                first_state_out = 4 + int(host["capture_leaf_count"])
                wkey = (width, 8, first_state_out)
                windows = self._round_windows_cache.get(wkey)
                if windows is None:
                    windows = _state_windows(
                        self._state_plan,
                        first_input=8,
                        first_output=first_state_out,
                        width=width,
                    )
                    self._round_windows_cache[wkey] = windows
                r_trusted = bool(
                    self._round_layout_trusted and id(ring) == self._round_last_ring_id
                )
                ticket = _begin_site_with_overlap(
                    site,
                    geometry,
                    inputs,
                    extra_refs=2,
                    quiet=quiet,
                    planned=True,
                    windows=windows or None,
                    kin=kin,
                    should_stop=should_stop,
                    on_submitted=on_submitted,
                    fast_cache=self._round_fast_layout_cache,
                    layout_trusted=r_trusted,
                    layout_gen=self._round_layout_gen,
                    prefix_check_count=first_input,
                    dirty_inputs=dirty_round if r_trusted else None,
                )

        identity = (id(fn), width)
        try:
            with compiled_dispatch(identity):
                if ticket is not None and ticket.native:
                    outputs = ticket.outputs
                    route = "native"
                else:
                    _clear_shadow_refs(self._shadow, self._state_plan)
                    host["active_shadow"] = self._shadow
                    try:
                        outputs = fn(*inputs)
                    except Exception as exc:
                        if ticket is not None:
                            ticket.abandon(
                                f"exception:{type(exc).__name__}", repr(exc)[:200]
                            )
                        raise
                    finally:
                        host["active_shadow"] = None
                        _clear_shadow_refs(self._shadow, self._state_plan)
                    route = "compiled"
        except BaseException:
            self._round_layout_trusted = False
            self._round_layout_gen += 1
            self._round_last_ring_id = 0
            if not ring.keys:
                tail_kv = inputs[-(2 * n_ring_layers) :]
                ring.keys = [tail_kv[2 * i] for i in range(n_ring_layers)]
                ring.values = [tail_kv[2 * i + 1] for i in range(n_ring_layers)]
            raise

        n_captures = int(host["capture_leaf_count"])
        capture_end = 4 + n_captures
        state_end = capture_end + n_state
        block_ids = outputs[0]
        greedy_ids = outputs[1]
        greedy_bad = outputs[2]
        concatenated_taps = outputs[3]
        captures_flat = outputs[4:capture_end]
        state_out = outputs[capture_end:state_end]
        ring_out = outputs[state_end : state_end + 2 * n_ring_layers]

        _rebind_live_cache(self.cache, self._state_plan, state_out)
        ring.keys = [ring_out[2 * i] for i in range(n_ring_layers)]
        ring.values = [ring_out[2 * i + 1] for i in range(n_ring_layers)]

        if fast_deferred:
            n_gdn = len(host["capture_schema"])
            pending_caps = [
                (
                    captures_flat[3 * i],
                    captures_flat[3 * i + 1],
                    captures_flat[3 * i + 2],
                )
                for i in range(n_gdn)
            ]
            if use_deferred_ple:
                ple_off = 3 * n_gdn
                n_ple = len(self._deferred_ple_specs)
                self._pending_deferred_ple_caps = [
                    (captures_flat[ple_off + 2 * j], captures_flat[ple_off + 2 * j + 1])
                    for j in range(n_ple)
                ]
            else:
                self._pending_deferred_ple_caps = None
        else:
            cpos = 0
            pending_caps = []
            for idx, has_ple in host["capture_schema"]:
                cap3 = (
                    captures_flat[cpos],
                    captures_flat[cpos + 1],
                    captures_flat[cpos + 2],
                )
                pending_caps.append(cap3)
                self.cache[idx]._mtplx_verify_rows = cap3
                cpos += 3
                if has_ple:
                    self.cache[idx]._mtplx_verify_ple = tuple(
                        captures_flat[cpos : cpos + len(_PLE_ROW_NAMES)]
                    )
                    cpos += len(_PLE_ROW_NAMES)
            self._pending_deferred_ple_caps = None
        self._pending_deferred_caps = pending_caps
        self._pending = ("widened_deferred", before_states, width)

        del inputs

        if ticket is not None:
            ticket.finish(outputs)

        if route != "native" and (ticket is None or ticket.kind == "fallback"):
            mx.async_eval(*outputs)
            mx.eval(block_ids, greedy_ids, greedy_bad)
        if on_submitted is not None and route != "native":
            on_submitted()
        progress_heartbeat.tick()

        self.deferred_gdn_rounds += 1
        self.fused_round_rounds += 1
        if route == "native":
            self._round_layout_trusted = True
            self._round_last_ring_id = id(ring)
            self._verify_layout_trusted = False
            self.fused_round_native_rounds += 1
            self.native_verify_rounds += 1
            drafter_rt.propose_native += 1
        else:
            self._round_layout_trusted = False
            self._round_layout_gen += 1
            self._round_last_ring_id = 0
            self.compiled_verify_rounds += 1
            drafter_rt.propose_compiled += 1
            self._note_site_non_native(
                site,
                ticket,
                fused=True,
                has_capture_schema=host["capture_schema"] is not None,
            )

        return block_ids, greedy_ids, greedy_bad, concatenated_taps, route

    def _resolve_read_plan(self, sampler: Sampler) -> tuple[int, float, bool] | None:
        if sampler.greedy:
            return GREEDY_STEP_READ_PLAN
        if float(getattr(sampler, "min_p", 0.0) or 0.0) > 0.0:
            return None
        return step_read_plan(_to_sampler_config(sampler))

    def _verify_is_quiet(
        self,
        site: ReplaySite,
        committed_tokens: int,
        family: Any,
        geometry: Any = None,
    ) -> bool:
        if self._verify_quiet_override is not None:
            return bool(self._verify_quiet_override)
        # Once a geometry already has a live sealed native program, never burn
        # compiled rounds on quiet_start.
        if geometry is not None and _site_has_live_program(site, geometry):
            return False
        return site.quiet_start(int(committed_tokens), family)

    def flush_deferred_gdn(self) -> bool:
        """Materialize any pending deferred GDN commit into ``self.cache`` (bit-identical)."""

        self.finalize_pending_verify()
        if not self._deferred_gdn_enabled or self._deferred_pending_keep <= 0:
            return False
        from ..kernels import gdn_deferred_verify

        keep = int(self._deferred_pending_keep)
        to_eval: list[mx.array] = []
        for (idx, gdn), cap3 in zip(
            self._deferred_gdn_specs, self._deferred_prev_captures
        ):
            entry = self.cache[idx]
            flushed = gdn_deferred_verify.flush_deferred_state(
                entry.cache[1],
                entry.cache[0],
                cap3,
                keep,
                A_log=gdn.A_log,
                dt_bias=gdn.dt_bias,
            )
            entry.cache[0] = flushed.conv_state
            entry.cache[1] = flushed.delta_state
            entry._mtplx_verify_rows = None
            to_eval.append(flushed.conv_state)
            to_eval.append(flushed.delta_state)
        if self._deferred_ple_enabled and self._deferred_ple_prev_captures:
            for (p_idx, conv_len, ngram_ctx, _cdim, _cdt), (prev_rows, prev_ids) in zip(
                self._deferred_ple_specs, self._deferred_ple_prev_captures
            ):
                p_entry = self.cache[p_idx]
                full_conv = mx.concatenate([p_entry.cache[2], prev_rows], axis=1)
                comm_conv = private_copy(full_conv[:, keep : keep + conv_len, :])
                full_ng = mx.concatenate([p_entry.cache[3], prev_ids], axis=1)
                comm_ng = private_copy(full_ng[:, keep : keep + ngram_ctx])
                p_entry.cache[2] = comm_conv
                p_entry.cache[3] = comm_ng
                p_entry._mtplx_verify_ple = None
                to_eval.append(comm_conv)
                to_eval.append(comm_ng)
        if to_eval:
            mx.eval(*to_eval)
        self._deferred_pending_keep = 0
        self._deferred_prev_width = 0
        self._deferred_prev_captures = []
        self._pending_deferred_caps = None
        if self._deferred_ple_enabled:
            self._deferred_ple_prev_captures = []
            self._pending_deferred_ple_caps = None
        self._verify_layout_trusted = False
        self._verify_layout_gen += 1
        self._round_layout_trusted = False
        self._round_layout_gen += 1
        self._round_last_ring_id = 0
        return True

    def verify(
        self,
        block: Sequence[int],
        *,
        sampler: Sampler,
        committed_tokens: int,
        q_ids: mx.array | None = None,
        q_probs: mx.array | None = None,
        u_accept: mx.array | None = None,
        u_sample: mx.array | None = None,
        accept_vocab_size: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        defer_rebind: bool = False,
        input_ids_override: mx.array | None = None,
    ) -> VerifyStepResult:
        """Verify ``block`` (width ``M``) returning logits, taps, and optional in-step reads."""

        self.finalize_pending_verify()
        width = len(block)
        block_list = [int(t) for t in block]
        self._last_verify_block_tokens = block_list
        input_ids_dirty = False
        if (
            input_ids_override is not None
            and input_ids_override.dtype == mx.int32
            and tuple(input_ids_override.shape) == (1, width)
        ):
            input_ids = input_ids_override
        else:
            input_ids, input_ids_dirty = _write_i32_slot(
                self._scalar_i32_slots,
                ("verify_ids", width),
                (1, width),
                block_list,
            )
        greedy = sampler.greedy
        exact_flag = bool(greedy and self.smode_session is None)
        row_stable_flag = bool(greedy and self.smode_session is None)
        read_plan = self._resolve_read_plan(sampler)

        if self._can_compile_verify:
            try:
                return self._verify_compiled(
                    input_ids=input_ids,
                    input_ids_dirty=input_ids_dirty,
                    block_tokens=block_list,
                    width=width,
                    greedy=greedy,
                    read_plan=read_plan,
                    exact_flag=exact_flag,
                    row_stable_flag=row_stable_flag,
                    committed_tokens=committed_tokens,
                    q_ids=q_ids,
                    q_probs=q_probs,
                    u_accept=u_accept,
                    u_sample=u_sample,
                    accept_temperature=float(sampler.temperature),
                    accept_top_p=float(sampler.top_p),
                    accept_min_p=float(sampler.min_p),
                    accept_top_k=int(sampler.top_k),
                    accept_vocab_size=accept_vocab_size,
                    on_submitted=on_submitted,
                    should_stop=should_stop,
                    defer_rebind=defer_rebind,
                )
            except Exception as exc:
                from ..engine.runtime import ReplayLost

                if isinstance(exc, ReplayLost):
                    raise
                import logging

                logging.getLogger(__name__).warning(
                    "block_draft compiled verify declined (%s: %s); falling back to eager",
                    type(exc).__name__,
                    exc,
                )
                self._can_compile_verify = False
                if self.is_nemochonk:
                    for entry in self.cache:
                        if type(entry).__name__ == "NemoChonkDSACache":
                            entry.demote_tensor_offset()

        self.flush_deferred_gdn()
        self._ensure_verify_capacity(width)
        return self._verify_eager(
            input_ids=input_ids,
            width=width,
            greedy=greedy,
            read_plan=read_plan,
            exact_flag=exact_flag,
            row_stable_flag=row_stable_flag,
        )

    def _verify_compiled(
        self,
        *,
        input_ids: mx.array,
        input_ids_dirty: bool = True,
        block_tokens: Sequence[int] | None = None,
        width: int,
        greedy: bool,
        read_plan: tuple[int, float, bool] | None,
        exact_flag: bool,
        row_stable_flag: bool,
        committed_tokens: int,
        q_ids: mx.array | None = None,
        q_probs: mx.array | None = None,
        u_accept: mx.array | None = None,
        u_sample: mx.array | None = None,
        accept_temperature: float = 1.0,
        accept_top_p: float = 1.0,
        accept_min_p: float = 0.0,
        accept_top_k: int = 0,
        accept_vocab_size: int | None = None,
        on_submitted: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        defer_rebind: bool = False,
    ) -> VerifyStepResult:
        self.finalize_pending_verify()
        self._ensure_verify_capacity(width)
        use_deferred_gdn = bool(
            self._deferred_gdn_enabled and 2 <= int(width) <= self.block_size
        )
        if not use_deferred_gdn or (
            self._deferred_pending_keep > 0 and self._deferred_prev_width != width
        ):
            self.flush_deferred_gdn()

        use_deferred_ple = bool(use_deferred_gdn and self._deferred_ple_enabled)
        fast_deferred = bool(
            self.is_widened
            and use_deferred_gdn
            and ((not self._has_ple_layers) or use_deferred_ple)
        )
        before_states = (
            snapshot_untrimmable_cache_lazy(self.cache).states
            if (self.is_widened and not fast_deferred)
            else None
        )

        use_aux = self.is_widened and _needs_qwen4_sidecar_aux(self.text_model)
        aux_groups: tuple[tuple[int, ...], ...] = ()
        aux_args: list[mx.array] = []
        ple_release_slots: list[tuple[tuple[Any, ...], mx.array]] = []
        defer_ple_join = False
        if use_aux:
            static_groups = self._get_ssd_ple_layer_groups()
            pending_job = self._pending_ple_aux_job
            cur_prev = self._ple_host_hist
            if (
                pending_job is not None
                and block_tokens is not None
                and cur_prev is not None
                and pending_job[0] == tuple(int(t) for t in block_tokens)
                and pending_job[2] == static_groups
                and _prev_hist_bytes(cur_prev) == pending_job[1]
            ):
                # Keep GCD stage_async running while program lookup, state_in gather,
                # geometry assembly, and (when live native) Layer 0 GPU execution run.
                aux_groups = static_groups
                defer_ple_join = True
            else:
                self.cancel_pending_ple_aux()
                compiled_aux_by_layer = _prepare_qwen4_ple_aux_by_layer(
                    self.text_model,
                    input_ids,
                    self.cache,
                    host_prev_np=self._ple_host_hist,
                    block_tokens=block_tokens,
                    out_dtype=self._target_stream_dtype,
                )
                groups_list: list[tuple[int, ...]] = []
                for grp in static_groups:
                    first_arr = compiled_aux_by_layer[grp[0]]
                    if all(compiled_aux_by_layer[idx] is first_arr for idx in grp):
                        groups_list.append(grp)
                        aux_args.append(first_arr)
                    else:
                        for idx in grp:
                            groups_list.append((idx,))
                            aux_args.append(compiled_aux_by_layer[idx])
                aux_groups = tuple(groups_list)
        elif self._pending_ple_aux_job is not None or self._pending_ple_anchor:
            self.cancel_pending_ple_aux()
        use_rope_delta = self._rope_delta_arr is not None
        smode_tag = _smode_tag(self.smode_session)
        fuse_accept = (
            not greedy
            and read_plan is not None
            and read_plan != GREEDY_STEP_READ_PLAN
            and int(width) >= 2
            and q_ids is not None
            and q_probs is not None
            and u_accept is not None
            and u_sample is not None
            and accept_vocab_size is not None
            and q_ids.ndim == 2
            and q_probs.ndim == 2
            and int(q_ids.shape[0]) == int(width) - 1
            and tuple(q_probs.shape) == tuple(q_ids.shape)
            and int(q_ids.shape[1]) >= 1
        )
        fuse_full_vocab_accept = (
            not fuse_accept
            and self.is_nemochonk
            and not greedy
            and int(width) >= 2
            and q_ids is not None
            and q_probs is not None
            and u_accept is not None
            and u_sample is not None
            and accept_vocab_size is not None
            and q_ids.ndim == 2
            and q_probs.ndim == 2
            and int(q_ids.shape[0]) == int(width) - 1
            and tuple(q_probs.shape) == tuple(q_ids.shape)
            and int(q_ids.shape[1]) >= 1
        )
        accept_spec: tuple[Any, ...] | None
        if fuse_accept and read_plan is not None and q_ids is not None and accept_vocab_size is not None:
            accept_spec = (
                float(accept_top_p) if read_plan[2] else 1.0,
                int(accept_vocab_size),
                int(q_ids.shape[1]),
            )
        elif fuse_full_vocab_accept and q_ids is not None and accept_vocab_size is not None:
            accept_spec = (
                "full_vocab",
                float(accept_temperature),
                float(accept_top_p),
                float(accept_min_p),
                int(accept_top_k),
                int(accept_vocab_size),
                int(q_ids.shape[1]),
            )
        else:
            accept_spec = None

        route = ""
        ple_overlap_active = False
        deferred_ple_to_finalize = False
        try:
            fn, host = self._get_compiled_verify_program(
                width=width,
                use_aux=use_aux,
                aux_groups=aux_groups,
                use_rope_delta=use_rope_delta,
                use_deferred_gdn=use_deferred_gdn,
                read_plan=read_plan,
                exact_flag=exact_flag,
                row_stable_flag=row_stable_flag,
                smode_tag=smode_tag,
                accept_spec=accept_spec,
            )

            state_in = self._read_state_leaves()
            deferred_prev_flat: list[mx.array] = []
            prev_keep_arr: mx.array | None = None
            if use_deferred_gdn:
                pending_keep = int(self._deferred_pending_keep)
                prev_keep_arr = self._deferred_keep_arrays[pending_keep]
                prev_caps = (
                    self._deferred_prev_captures
                    if pending_keep > 0
                    else self._deferred_zeros_for_width(width)
                )
                self._deferred_prev_captures = []
                for cap3 in prev_caps:
                    deferred_prev_flat.extend(cap3)
                del prev_caps
                if use_deferred_ple:
                    prev_ple = (
                        self._deferred_ple_prev_captures
                        if pending_keep > 0
                        else self._deferred_ple_zeros_for_width(width)
                    )
                    self._deferred_ple_prev_captures = []
                    for pair in prev_ple:
                        deferred_prev_flat.extend(pair)
                    del prev_ple
                self._deferred_pending_keep = 0
                self._deferred_prev_width = 0

            cap_sig = self._cache_capacity_signature(width=int(width))
            family = (
                self.tap_layers,
                bool(self.is_nemochonk),
                self.tap_mode,
                bool(use_aux),
                aux_groups,
                bool(use_rope_delta),
                bool(use_deferred_gdn),
                bool(use_deferred_ple),
                int(self.block_size) if use_deferred_gdn else 0,
                read_plan,
                accept_spec,
                bool(exact_flag),
                bool(row_stable_flag),
                smode_tag,
            )
            kin = (*family, int(width))
            geometry = (*kin, cap_sig)

            site = self._verify_site
            native_eligible = bool(
                site is not None
                and self._native_enabled
                and _gpu_native_verify_device_ready()
                and not site.declined()
                and host["capture_schema"] is not None
            )
            if defer_ple_join:
                # When a live sealed native program is ready, hand the pre-allocated
                # unified Metal staging buffer directly to Engine::commit_run so
                # embed_tokens + Layer 0 execute on GPU while PleSsdTable finishes
                # NVMe pread + NEON dequant into that buffer for Layer 1+.
                peeked = (
                    self._peek_ple_aux_async(block_tokens, aux_groups)
                    if (
                        native_eligible
                        and _site_has_live_program(site, geometry)
                        and _engine_runtime.mode() not in ("0", "shadow")
                        and _engine_runtime.available()
                    )
                    else None
                )
                if peeked is not None:
                    aux_args = peeked
                    ple_overlap_active = True
                else:
                    joined = self._consume_ple_aux_async(block_tokens)
                    if joined is not None:
                        aux_groups, aux_args, ple_release_slots = joined
                    else:
                        compiled_aux_by_layer = _prepare_qwen4_ple_aux_by_layer(
                            self.text_model,
                            input_ids,
                            self.cache,
                            host_prev_np=self._ple_host_hist,
                            block_tokens=block_tokens,
                            out_dtype=self._target_stream_dtype,
                        )
                        aux_args = [compiled_aux_by_layer[grp[0]] for grp in aux_groups]

            dirty_prefix: list[mx.array] = []
            if input_ids_dirty:
                dirty_prefix.append(input_ids)
            if self._dirty_commit_offsets:
                dirty_prefix.extend(self._dirty_commit_offsets)
                self._dirty_commit_offsets.clear()

            prefix_args: list[mx.array] = [input_ids]
            if aux_args:
                prefix_args.extend(aux_args)
                if not ple_overlap_active and not defer_ple_join:
                    dirty_prefix.extend(aux_args)
            if self._rope_delta_arr is not None:
                prefix_args.append(self._rope_delta_arr)
            if prev_keep_arr is not None:
                prefix_args.append(prev_keep_arr)
            if fuse_accept or fuse_full_vocab_accept:
                assert q_ids is not None and q_probs is not None
                assert u_accept is not None and u_sample is not None
                prefix_args.extend((q_ids, q_probs, u_accept, u_sample))
                dirty_prefix.extend((q_ids, q_probs, u_accept, u_sample))

            n_prefix = len(prefix_args)
            n_state = len(state_in)
            inputs = [*prefix_args, *state_in, *deferred_prev_flat]
            # Release extra Python holder refs before site.begin to prevent state_shared.
            del state_in, deferred_prev_flat
            del aux_args, prefix_args

            def _join_unjoined_ple() -> None:
                nonlocal ple_overlap_active, ple_release_slots, aux_groups
                if not ple_overlap_active:
                    return
                ple_overlap_active = False
                joined_now = self._consume_ple_aux_async(block_tokens)
                if joined_now is not None:
                    aux_groups, joined_args, ple_release_slots = joined_now
                    for g_i, arr in enumerate(joined_args):
                        inputs[1 + g_i] = arr

            ticket = None
            if native_eligible and site is not None:
                quiet = self._verify_is_quiet(site, committed_tokens, family, geometry=geometry)
                if site.plan(geometry, quiet=quiet, family=family):
                    _ensure_round_spin_lead(site)
                    first_state_out = 2 + int(host["capture_leaf_count"])
                    wkey = (int(width), n_prefix, first_state_out)
                    windows = self._round_windows_cache.get(wkey)
                    if windows is None:
                        windows = _state_windows(
                            self._state_plan,
                            first_input=n_prefix,
                            first_output=first_state_out,
                            width=width,
                        )
                        self._round_windows_cache[wkey] = windows
                    v_trusted = bool(self._verify_layout_trusted)
                    ticket = _begin_site_with_overlap(
                        site,
                        geometry,
                        inputs,
                        extra_refs=2,
                        quiet=quiet,
                        planned=True,
                        windows=windows or None,
                        kin=kin,
                        should_stop=should_stop,
                        on_submitted=on_submitted,
                        before_fallback=(_join_unjoined_ple if ple_overlap_active else None),
                        fast_cache=self._verify_fast_layout_cache,
                        layout_trusted=v_trusted,
                        layout_gen=self._verify_layout_gen,
                        prefix_check_count=n_prefix,
                        dirty_inputs=dirty_prefix if v_trusted else None,
                    )

            identity = (id(fn), tuple(input_ids.shape))
            use_sb_scope = (
                self.smode_session is not None
                and not self.is_widened
                and int(width) <= 4
                and not (ticket is not None and ticket.native)
            )
            sb_ctx = (
                _smode_scope(self.smode_session, "small_batch_dense_verify_scope")
                if use_sb_scope
                else contextlib.nullcontext()
            )
            with compiled_dispatch(identity), sb_ctx:
                if ticket is not None and ticket.native:
                    outputs = ticket.outputs
                    route = "native"
                else:
                    if ple_overlap_active:
                        _join_unjoined_ple()
                    _clear_shadow_refs(self._shadow, self._state_plan)
                    host["active_shadow"] = self._shadow
                    try:
                        outputs = fn(*inputs)
                    except Exception as exc:
                        if ticket is not None:
                            ticket.abandon(
                                f"exception:{type(exc).__name__}", repr(exc)[:200]
                            )
                        raise
                    finally:
                        host["active_shadow"] = None
                        _clear_shadow_refs(self._shadow, self._state_plan)
                    route = "compiled"

            del inputs
            if route == "native" and defer_rebind and self.is_widened and fast_deferred:
                deferred_ple_to_finalize = True
        finally:
            if not deferred_ple_to_finalize:
                if ple_overlap_active and route == "native":
                    ple_overlap_active = False
                    joined_fin = self._consume_ple_aux_async(block_tokens)
                    if joined_fin is not None:
                        _, _, ple_release_slots = joined_fin
                elif self._pending_ple_aux_job is not None:
                    self.cancel_pending_ple_aux()
                # Recycle unified staging buffers ONLY after synchronous native replay
                # has waited on GPU completion; compiled fallback lets MLX GC them safely.
                if route == "native" and ple_release_slots:
                    for pkey, arr in ple_release_slots:
                        _release_ple_stage_buf(self._ple_stage_pool, pkey, arr)
                ple_release_slots.clear()

        n_captures = int(host["capture_leaf_count"])
        n_read = int(host["read_leaf_count"])
        has_fused_accept = bool(host.get("has_fused_accept", False))
        capture_end = 2 + n_captures
        state_end = capture_end + n_state
        read_end = state_end + n_read
        logits = outputs[0]
        concatenated_taps = outputs[1]
        read_out = tuple(outputs[state_end:read_end])
        fused_accept_decision = outputs[read_end] if has_fused_accept else None
        fused_accept_ok = outputs[read_end + 1] if has_fused_accept else None

        greedy_ids: mx.array | None = None
        greedy_bad: mx.array | None = None
        if read_plan == GREEDY_STEP_READ_PLAN and len(read_out) == 2:
            greedy_ids, greedy_bad = read_out[0], read_out[1]

        if deferred_ple_to_finalize:
            self._verify_layout_trusted = True
            self._round_layout_trusted = False
            self.native_verify_rounds += 1
            self.deferred_gdn_rounds += 1
            _fin_outputs = outputs
            _fin_ticket = ticket
            _fin_host = host
            _fin_width = width
            _fin_use_ple = use_deferred_ple
            _fin_cap_end = capture_end
            _fin_state_end = state_end
            _fin_ple_overlap = ple_overlap_active
            _fin_block_tokens = block_tokens
            _fin_release_slots = list(ple_release_slots)
            ple_release_slots.clear()

            def _do_finalize_verify() -> None:
                rel = _fin_release_slots
                try:
                    if _fin_ple_overlap:
                        joined_def = self._consume_ple_aux_async(_fin_block_tokens)
                        if joined_def is not None:
                            rel = joined_def[2]
                    elif self._pending_ple_aux_job is not None:
                        self.cancel_pending_ple_aux()
                finally:
                    if rel:
                        for pkey, arr in rel:
                            _release_ple_stage_buf(self._ple_stage_pool, pkey, arr)
                        rel.clear()
                    captures_f = _fin_outputs[2:_fin_cap_end]
                    state_f = _fin_outputs[_fin_cap_end:_fin_state_end]
                    _rebind_live_cache(self.cache, self._state_plan, state_f)
                    n_gdn_f = len(_fin_host["capture_schema"])
                    self._pending_deferred_caps = [
                        (
                            captures_f[3 * i],
                            captures_f[3 * i + 1],
                            captures_f[3 * i + 2],
                        )
                        for i in range(n_gdn_f)
                    ]
                    if _fin_use_ple:
                        ple_off_f = 3 * n_gdn_f
                        n_ple_f = len(self._deferred_ple_specs)
                        self._pending_deferred_ple_caps = [
                            (
                                captures_f[ple_off_f + 2 * j],
                                captures_f[ple_off_f + 2 * j + 1],
                            )
                            for j in range(n_ple_f)
                        ]
                    else:
                        self._pending_deferred_ple_caps = None
                    self._pending = ("widened_deferred", None, _fin_width)
                    if _fin_ticket is not None:
                        _fin_ticket.finish(_fin_outputs)

            self._pending_verify_finalize = _do_finalize_verify
            return VerifyStepResult(
                logits=logits[0],
                taps=concatenated_taps,
                route="native",
                greedy_ids=greedy_ids,
                greedy_bad=greedy_bad,
                read_out=read_out,
                read_plan=read_plan,
                fused_accept_decision=fused_accept_decision,
                fused_accept_ok=fused_accept_ok,
            )

        captures_flat = outputs[2:capture_end]
        state_out = outputs[capture_end:state_end]

        # Rebinding can free convolution histories for use as scratch during
        # recording. Keep them alive until the trace closes so input writes
        # stay stable. KV banks and the large recurrent matrices can still donate.
        recording_histories = None
        if ticket is not None and ticket.kind == "record":
            if use_deferred_gdn:
                recording_histories = [self.cache[idx].cache[0] for idx, _ in self._deferred_gdn_specs]
                if use_deferred_ple:
                    recording_histories.extend(self.cache[spec[0]].cache[2] for spec in self._deferred_ple_specs)
            elif self.is_nemochonk:
                # Hold GDP ssm_state + conv_state buffers alive until recording
                # finishes so MLX never recycles them as larger scratch slabs
                # (fixes `writes past the array of inputs` & copy churn).
                recording_histories = []
                for idx, kind, _n in self._state_plan:
                    if kind == "nemochonk_gdp":
                        entry = self.cache[idx]
                        if getattr(entry, "ssm_state", None) is not None:
                            recording_histories.append(entry.ssm_state)
                        if getattr(entry, "conv_state", None) is not None:
                            recording_histories.append(entry.conv_state)
        _rebind_live_cache(self.cache, self._state_plan, state_out)
        if self.is_nemochonk:
            new_offset = int(self.length) + int(width)
            for idx, kind, _n in self._state_plan:
                entry = self.cache[idx]
                if kind == "nemochonk_gdp":
                    entry.offset = new_offset
                elif kind == "nemochonk_dsa":
                    entry._offset = new_offset
                    if entry.idx_k_cache is not None:
                        entry.idx_offset = new_offset
            cpos = 0
            for layer_idx in host["capture_schema"]:
                entry = self.cache[layer_idx]
                entry.ssm_snapshots = captures_flat[cpos]
                entry.conv_history = captures_flat[cpos + 1]
                entry.last_step_tokens = int(width)
                cpos += 2
            self._pending = ("nemochonk", None, width)
        elif self.is_widened:
            if fast_deferred:
                n_gdn = len(host["capture_schema"])
                pending_caps: list[tuple[mx.array, mx.array, mx.array]] | None = [
                    (
                        captures_flat[3 * i],
                        captures_flat[3 * i + 1],
                        captures_flat[3 * i + 2],
                    )
                    for i in range(n_gdn)
                ]
                if use_deferred_ple:
                    ple_off = 3 * n_gdn
                    n_ple = len(self._deferred_ple_specs)
                    self._pending_deferred_ple_caps = [
                        (captures_flat[ple_off + 2 * j], captures_flat[ple_off + 2 * j + 1])
                        for j in range(n_ple)
                    ]
                else:
                    self._pending_deferred_ple_caps = None
            else:
                cpos = 0
                pending_caps = [] if use_deferred_gdn else None
                step_gdn_leaves = 3 if use_deferred_gdn else len(_GDN_ROW_NAMES)
                for idx, has_ple in host["capture_schema"]:
                    if use_deferred_gdn:
                        cap3 = (
                            captures_flat[cpos],
                            captures_flat[cpos + 1],
                            captures_flat[cpos + 2],
                        )
                        assert pending_caps is not None
                        pending_caps.append(cap3)
                        self.cache[idx]._mtplx_verify_rows = cap3
                    else:
                        self.cache[idx]._mtplx_verify_rows = tuple(
                            captures_flat[cpos : cpos + step_gdn_leaves]
                        )
                    cpos += step_gdn_leaves
                    if has_ple:
                        self.cache[idx]._mtplx_verify_ple = tuple(
                            captures_flat[cpos : cpos + len(_PLE_ROW_NAMES)]
                        )
                        cpos += len(_PLE_ROW_NAMES)
                self._pending_deferred_ple_caps = None
            self._pending_deferred_caps = pending_caps
            self._pending = (
                "widened_deferred" if use_deferred_gdn else "widened",
                before_states,
                width,
            )
            if use_deferred_gdn:
                self.deferred_gdn_rounds += 1
        else:
            rebuilt: dict[int, dict[str, Any]] = {}
            cpos = 0
            for layer_idx, arr_keys, meta in host["capture_schema"]:
                entry_cap: dict[str, Any] = dict(meta)
                for k in arr_keys:
                    entry_cap[k] = captures_flat[cpos]
                    cpos += 1
                rebuilt[layer_idx] = entry_cap
            self._pending = ("hybrid", rebuilt, width)

        if ticket is not None:
            ticket.finish(outputs)

        del recording_histories

        # Single evaluation boundary: submit the whole verify step asynchronously for
        # in-place KV donation, then sync only the tiny host-consumed outputs.
        if route != "native" and (ticket is None or ticket.kind == "fallback"):
            mx.async_eval(*outputs)
            if fused_accept_decision is not None and fused_accept_ok is not None:
                mx.eval(fused_accept_decision, fused_accept_ok)
            elif greedy_ids is not None and greedy_bad is not None:
                mx.eval(greedy_ids, greedy_bad, concatenated_taps)
            elif read_out:
                mx.eval(*read_out, concatenated_taps)
            else:
                mx.eval(logits, concatenated_taps)

        if route == "native":
            self._verify_layout_trusted = True
            self._round_layout_trusted = False
            self.native_verify_rounds += 1
        else:
            self._verify_layout_trusted = False
            self._verify_layout_gen += 1
            if on_submitted is not None:
                on_submitted()
            self.compiled_verify_rounds += 1
            self._note_site_non_native(
                site,
                ticket,
                fused=False,
                has_capture_schema=host["capture_schema"] is not None,
            )
        progress_heartbeat.tick()

        return VerifyStepResult(
            logits=logits[0],
            taps=concatenated_taps,
            route=route,
            greedy_ids=greedy_ids,
            greedy_bad=greedy_bad,
            read_out=read_out,
            read_plan=read_plan,
            fused_accept_decision=fused_accept_decision,
            fused_accept_ok=fused_accept_ok,
        )

    def _verify_eager(
        self,
        *,
        input_ids: mx.array,
        width: int,
        greedy: bool,
        read_plan: tuple[int, float, bool] | None,
        exact_flag: bool,
        row_stable_flag: bool,
    ) -> VerifyStepResult:
        if self._pending_ple_aux_job is not None or self._pending_ple_anchor:
            self.cancel_pending_ple_aux()
        from ..kernels.nax_verify_qmm import smode_nax_verify_scope

        taps_dict: dict[Any, Any] = dict.fromkeys(self.tap_layers)
        if self.is_widened:
            taps_dict["_reduced"] = True
        if self.is_nemochonk:
            call_kwargs: dict[str, Any] = {
                "cache": self.cache,
                "capture_rollback": True,
                "taps": taps_dict if self.tap_layers else None,
            }
            if self.tap_mode is not None:
                call_kwargs["tap_mode"] = self.tap_mode
            with (
                attention_phase("decode_verify"),
                model_forward_kind("target_verify"),
                exact_verify(exact_flag),
                row_stable_verify(row_stable_flag),
                self._vision_scope_factory(),
            ):
                logits = self.text_model(input_ids, **call_kwargs)
            if self.tap_layers:
                concatenated_taps = mx.concatenate(
                    [taps_dict[l][0] for l in self.tap_layers],
                    axis=-1,
                )
            else:
                concatenated_taps = mx.zeros((width, 0), dtype=logits.dtype)
            self._pending = ("nemochonk", None, width)
        else:
            with (
                attention_phase("decode_verify"),
                model_forward_kind("target_verify"),
                exact_verify(exact_flag),
                row_stable_verify(row_stable_flag),
                self._vision_scope_factory(),
                _smode_scope(self.smode_session, "small_batch_dense_verify_scope"),
                _smode_scope(self.smode_session, "tiered_rot_kv_attention_scope"),
                smode_nax_verify_scope(self.smode_session is not None and self.is_widened),
            ):
                if self.is_widened:
                    from ..models.qwen4_exp import verify_capture_scope

                    before_states = snapshot_untrimmable_cache_lazy(self.cache).states
                    with verify_capture_scope():
                        logits = self.text_model(input_ids, cache=self.cache, taps=taps_dict)
                    concatenated_taps = mx.concatenate(
                        [self._tap_rows(taps_dict[l], l)[0] for l in self.tap_layers],
                        axis=-1,
                    )
                    self._pending = ("widened", before_states, width)
                else:
                    _cap_backend = (
                        "linear_gdn_from_conv_tape"
                        if _hybrid_conv_tape_supported(self.inner)
                        else None
                    )
                    logits, captures = forward_with_gdn_capture(
                        self.text_model,
                        input_ids,
                        cache=self.cache,
                        return_hidden=False,
                        capture_backend=_cap_backend,
                        taps=taps_dict,
                    )
                    concatenated_taps = mx.concatenate(
                        [taps_dict[l][0] for l in self.tap_layers],
                        axis=-1,
                    )
                    self._pending = ("hybrid", captures, width)

        read_out = step_read(logits, read_plan) if read_plan is not None else ()
        greedy_ids = (
            read_out[0]
            if read_plan == GREEDY_STEP_READ_PLAN and len(read_out) == 2
            else None
        )
        greedy_bad = (
            read_out[1]
            if read_plan == GREEDY_STEP_READ_PLAN and len(read_out) == 2
            else None
        )
        cache_eval: list[mx.array] = []
        if self.is_nemochonk:
            for entry in self.cache:
                leaves = getattr(entry, "state_leaves", None)
                if isinstance(leaves, list):
                    cache_eval.extend(leaves)
        if greedy_ids is not None and greedy_bad is not None:
            mx.eval(greedy_ids, greedy_bad, concatenated_taps, *cache_eval)
        elif read_out:
            mx.eval(*read_out, concatenated_taps, *cache_eval)
        else:
            mx.eval(logits, concatenated_taps, *cache_eval)

        self.eager_verify_rounds += 1
        progress_heartbeat.tick()
        return VerifyStepResult(
            logits=logits[0],
            taps=concatenated_taps,
            route="eager",
            greedy_ids=greedy_ids,
            greedy_bad=greedy_bad,
            read_out=read_out,
            read_plan=read_plan,
        )

    def step_single_steered(
        self,
        anchor: int,
        *,
        greedy: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Advance target state by one permanently-committed token for active guard steering.

        Used only while a request-level guard (e.g. ``ThinkingGuard``) is actively
        emitting a forced-close bridge or re-entry ban overlay. Does not pollute
        block-verify replay sites or non-native verify counters.
        """
        self.finalize_pending_verify()
        self.flush_deferred_gdn()
        if self._pending_ple_aux_job is not None or self._pending_ple_anchor:
            self.cancel_pending_ple_aux()
        self._ensure_verify_capacity(1)
        input_ids = mx.array([[int(anchor)]], dtype=mx.int32)
        taps_dict: dict[Any, Any] | None = (
            dict.fromkeys(self.tap_layers) if self.tap_layers else None
        )
        if taps_dict is not None and self.is_widened:
            taps_dict["_reduced"] = True
        exact_flag = bool(greedy and self.smode_session is None)
        with (
            attention_phase("decode_verify"),
            model_forward_kind("target_verify"),
            exact_verify(exact_flag),
            row_stable_verify(exact_flag),
            self._vision_scope_factory(),
            _smode_scope(self.smode_session, "small_batch_dense_verify_scope"),
            _smode_scope(self.smode_session, "tiered_rot_kv_attention_scope"),
        ):
            if self.is_widened:
                logits = self.text_model(input_ids, cache=self.cache, taps=taps_dict)
            else:
                _tap_mode = getattr(self, "tap_mode", None)
                logits = _forward_prefill_chunk(
                    self.text_model,
                    input_ids,
                    self.cache,
                    input_embeddings=None,
                    emit_logits=True,
                    logits_keep=1,
                    taps=taps_dict,
                    **({"tap_mode": _tap_mode} if _tap_mode is not None else {}),
                )
        logits_1d = logits[0, -1, :] if logits.ndim == 3 else logits[-1, :]
        tap_2d: mx.array | None = None
        if taps_dict is not None:
            if self.is_widened:
                tap_parts = [self._tap_rows(taps_dict[l], l)[0] for l in self.tap_layers]
            else:
                tap_parts = [taps_dict[l][0] for l in self.tap_layers]
            tap_2d = mx.concatenate(tap_parts, axis=-1)
        cache_leaves: list[mx.array] = []
        for entry in self.cache:
            leaves_fn = getattr(entry, "state_leaves", None)
            if callable(leaves_fn):
                cache_leaves.extend(x for x in leaves_fn() if isinstance(x, mx.array))
            elif hasattr(entry, "state"):
                st = entry.state
                if isinstance(st, mx.array):
                    cache_leaves.append(st)
                elif isinstance(st, (list, tuple)):
                    cache_leaves.extend(x for x in st if isinstance(x, mx.array))
            elif hasattr(entry, "cache") and isinstance(entry.cache, list):
                cache_leaves.extend(x for x in entry.cache if isinstance(x, mx.array))
        mx.eval(logits_1d, *([tap_2d] if tap_2d is not None else []), *cache_leaves)
        self._advance_ple_host_hist([int(anchor)])
        self.length += 1
        self._verify_layout_trusted = False
        self._verify_layout_gen += 1
        self._round_layout_trusted = False
        self._round_layout_gen += 1
        progress_heartbeat.tick()
        return logits_1d, tap_2d

    def commit(self, keep: int, *, committed_tokens: int) -> None:
        """Commit the first ``keep`` verified rows without redundant blocking syncs."""

        self.finalize_pending_verify()
        if self._pending is None:
            raise RuntimeError("commit called without a pending verify step")
        kind, pending, verified = self._pending
        self._pending = None
        keep = int(keep)
        committed_block_tokens = self._last_verify_block_tokens
        self._last_verify_block_tokens = None
        if self._has_ssd_ple and committed_block_tokens and keep > 0:
            self._advance_ple_host_hist(committed_block_tokens[:keep])
        deferred_this_round = kind == "widened_deferred"
        if (
            deferred_this_round
            and pending is None
            and ((not self._has_ple_layers) or self._deferred_ple_enabled)
        ):
            trim_n = verified - keep
            new_len = int(self.length) + keep
            if trim_n > 0:
                async_offsets: list[mx.array] = []
                for entry in self._qsa_trim_entries:
                    kv = entry.kv if isinstance(entry, TensorOffsetQSACache) else entry
                    if getattr(kv, "rollback_state", (None,))[0] is not None:
                        entry.trim(trim_n)
                        off = kv.cache[2]
                        if isinstance(off, mx.array):
                            async_offsets.append(off)
                    else:
                        off = kv.cache[2]
                        if not (isinstance(off, mx.array) and _write_scalar_i32_inplace(off, new_len)):
                            fresh_off = mx.array(new_len, dtype=off.dtype)
                            kv.cache[2] = fresh_off
                            if self._dirty_commit_offsets is not None:
                                self._dirty_commit_offsets.append(fresh_off)
                            else:
                                self._dirty_commit_offsets = [fresh_off]
                        kv._mtplx_mask_epoch = int(getattr(kv, "_mtplx_mask_epoch", 0)) + 1
                if async_offsets:
                    mx.async_eval(*async_offsets)
                    self._verify_layout_trusted = False
                    self._round_layout_trusted = False
            if self._pending_deferred_caps is None:
                raise RuntimeError("deferred GDN commit missing captured rows")
            self._deferred_prev_captures = self._pending_deferred_caps
            self._deferred_prev_width = verified
            if self._deferred_ple_enabled:
                if self._pending_deferred_ple_caps is None:
                    raise RuntimeError("deferred PLE commit missing captured rows")
                self._deferred_ple_prev_captures = self._pending_deferred_ple_caps
                self._pending_deferred_ple_caps = None
            self._deferred_pending_keep = keep
            self._pending_deferred_caps = None
            self.length = new_len
            return
        if kind == "nemochonk":
            trim_n = verified - keep
            new_len = int(self.length) + keep
            for entry in self.cache:
                cls_name = type(entry).__name__
                if cls_name == "NemoChonkGDPCache":
                    if keep < verified:
                        # Metal rollback already returns two private, offset-zero buffers.
                        entry.rollback_to(keep, detach_slice=private_copy)
                    else:
                        entry.commit_rollback_window()
                elif cls_name == "NemoChonkDSACache":
                    if trim_n > 0:
                        off_arr = getattr(entry, "_offset_arr", None)
                        if isinstance(off_arr, mx.array):
                            entry._offset = new_len
                            if entry.idx_k_cache is not None:
                                entry.idx_offset = new_len
                            if not _write_scalar_i32_inplace(off_arr, new_len):
                                fresh_off = mx.array(new_len, dtype=off_arr.dtype)
                                entry._offset_arr = fresh_off
                                if self._dirty_commit_offsets is not None:
                                    self._dirty_commit_offsets.append(fresh_off)
                                else:
                                    self._dirty_commit_offsets = [fresh_off]
                        else:
                            entry.trim(trim_n)
        elif kind in ("widened", "widened_deferred"):
            ok = self.text_model.model.commit_verified_window(
                self.cache,
                pending,
                keep_tokens=keep,
                verified_tokens=verified,
                committed_tokens=committed_tokens,
                defer_gdn=deferred_this_round,
            )
            if not ok:
                self._pending_deferred_caps = None
                raise RuntimeError(
                    f"widened target cache could not commit {keep} of {verified} verified rows"
                )
            if deferred_this_round:
                if self._pending_deferred_caps is None:
                    raise RuntimeError("deferred GDN commit missing captured rows")
                for idx, _gdn in self._deferred_gdn_specs:
                    entry = self.cache[idx]
                    if getattr(entry, "_mtplx_verify_rows", None) is not None:
                        entry._mtplx_verify_rows = None
                    if getattr(entry, "_mtplx_verify_ple", None) is not None:
                        entry._mtplx_verify_ple = None
                self._deferred_prev_captures = self._pending_deferred_caps
                self._deferred_prev_width = verified
                self._deferred_pending_keep = keep
                self._pending_deferred_caps = None
        else:
            if keep < verified:
                ok = commit_captured_prefix(self.cache, pending, keep, verified)
                if not ok:
                    raise RuntimeError(
                        f"hybrid target cache could not commit {keep} of {verified} verified rows"
                    )
                # Detach recurrent capture slices lazily into exact offset-0
                # buffers so ReplaySite never sees non-zero slice offsets into the
                # larger M-row capture buffer (prevents signature_unstable refusals
                # and releases the M-row capture buffer immediately). When conv-tape
                # replay produced slot 1 freshly, only detach conv slice (slot 0).
                for idx, entry in enumerate(self.cache):
                    if (
                        idx in pending
                        and hasattr(entry, "cache")
                        and isinstance(entry.cache, list)
                    ):
                        cap_entry = pending[idx]
                        replayed_gdn = isinstance(cap_entry, dict) and "tape" in cap_entry
                        for slot in range(len(entry.cache)):
                            if replayed_gdn and slot == 1:
                                continue
                            leaf = entry.cache[slot]
                            if isinstance(leaf, mx.array):
                                entry.cache[slot] = private_copy(leaf)
        self.length += keep
        self._verify_layout_trusted = False
        self._verify_layout_gen += 1
        self._round_layout_trusted = False
        self._round_layout_gen += 1
        # Schedule only tiny mutated recurrent states and scalar offsets asynchronously
        # so the GPU overlaps commit with host chain drafting / drafter propose.
        if keep < verified:
            async_leaves: list[mx.array] = []
            for entry in self.cache:
                if isinstance(entry, TensorOffsetQSACache):
                    if isinstance(entry.kv.cache[2], mx.array):
                        async_leaves.append(entry.kv.cache[2])
                elif isinstance(entry, TensorOffsetKVCache):
                    if isinstance(entry.cache[2], mx.array):
                        async_leaves.append(entry.cache[2])
                elif type(entry).__name__ == "NemoChonkGDPCache":
                    async_leaves.extend(entry.state_leaves)
                elif type(entry).__name__ == "NemoChonkDSACache":
                    off_arr = getattr(entry, "_offset_arr", None)
                    if isinstance(off_arr, mx.array):
                        async_leaves.append(off_arr)
                elif (
                    hasattr(entry, "cache")
                    and isinstance(entry.cache, list)
                    and not hasattr(entry, "block_size")
                ):
                    if deferred_this_round:
                        # GDN slots 0/1 stay deferred for next verify; only submit
                        # PLE extra slots (2+) if present.
                        if len(entry.cache) > 2:
                            async_leaves.extend(
                                leaf
                                for leaf in entry.cache[2:]
                                if isinstance(leaf, mx.array)
                            )
                    else:
                        async_leaves.extend(
                            leaf for leaf in entry.cache if isinstance(leaf, mx.array)
                        )
            if async_leaves:
                mx.async_eval(*async_leaves)


# ---------------------------------------------------------------------------
# Sampling helpers for single-row prefill and verify acceptance
# ---------------------------------------------------------------------------


def _ring_slice_logical(
    arr: mx.array,
    start: int,
    end: int,
    *,
    circular: bool,
) -> mx.array:
    """Extract contiguous logical positions ``[start, end)`` from a ring buffer tensor."""
    rows = end - start
    cap = int(arr.shape[2])
    if not circular:
        return private_copy(arr[:, :, -rows:, :]) if rows < cap else private_copy(arr)
    s_mod = start % cap
    e_mod = end % cap
    if rows == cap and s_mod == 0:
        return private_copy(arr)
    if s_mod < e_mod:
        return private_copy(arr[:, :, s_mod:e_mod, :])
    if e_mod == 0:
        return private_copy(arr[:, :, s_mod:, :])
    return private_copy(
        mx.concatenate([arr[:, :, s_mod:, :], arr[:, :, :e_mod, :]], axis=2)
    )


def pack_block_draft_ring_snapshot(
    ring: Any,
    *,
    max_rows: int = BLOCK_DRAFT_RING_MAX_PERSIST_ROWS,
    max_bytes: int = BLOCK_DRAFT_RING_MAX_PERSIST_BYTES,
    producer_identity: str | None = None,
) -> dict[str, Any] | None:
    """Pack a bounded, detached snapshot of the draft context ring for RAM/SSD persistence.

    Extracts only the valid logical tail ``[keep_start, end)`` (clamped to
    ``min(window, max_rows)``) into private evaluated tensors so persisted
    entries never alias live ring buffers and stay strictly bounded in memory
    and on disk (<= ``max_bytes``).
    """
    if ring is None:
        return None
    keys = getattr(ring, "keys", None)
    values = getattr(ring, "values", None)
    if not isinstance(keys, (list, tuple)) or not isinstance(values, (list, tuple)):
        return None
    if not keys or len(keys) != len(values):
        return None
    if any(not isinstance(k, mx.array) or k.ndim != 4 for k in keys):
        return None
    if any(not isinstance(v, mx.array) or v.ndim != 4 for v in values):
        return None
    try:
        start = int(getattr(ring, "start", 0))
        end = int(getattr(ring, "end", 0))
    except (TypeError, ValueError):
        return None
    held = end - start
    if held <= 0 or end <= 0:
        return None
    raw_win = getattr(ring, "window", None)
    bounded = bool(getattr(ring, "bounded", raw_win is not None))
    layer_caps = [int(k.shape[2]) for k in keys]
    min_cap = min(layer_caps) if layer_caps else 0
    if min_cap <= 0:
        return None
    win = int(raw_win) if raw_win is not None and int(raw_win) > 0 else int(max_rows)
    keep_rows = min(held, min_cap, max(1, min(win, int(max_rows))))
    keep_start = end - keep_rows
    num_kv_heads = int(keys[0].shape[1])
    head_dim = int(keys[0].shape[3])
    est_bytes = (
        len(keys)
        * 2
        * num_kv_heads
        * keep_rows
        * head_dim
        * int(keys[0].dtype.size)
    )
    if est_bytes <= 0 or est_bytes > int(max_bytes):
        return None
    ring_layer_caps = getattr(ring, "layer_capacities", None)
    packed_keys = []
    packed_values = []
    for idx, (k, v) in enumerate(zip(keys, values)):
        cap_i = layer_caps[idx]
        if isinstance(ring_layer_caps, (list, tuple)) and idx < len(ring_layer_caps):
            circular_i = int(ring_layer_caps[idx]) == cap_i
        else:
            circular_i = bool(hasattr(ring, "capacity") and int(getattr(ring, "capacity", 0) or 0) == cap_i)
        packed_keys.append(_ring_slice_logical(k, keep_start, end, circular=circular_i))
        packed_values.append(_ring_slice_logical(v, keep_start, end, circular=circular_i))
    mx.eval(*packed_keys, *packed_values)
    actual_bytes = sum(int(a.nbytes) for a in packed_keys) + sum(
        int(a.nbytes) for a in packed_values
    )
    if actual_bytes > int(max_bytes):
        return None
    prod_id = str(
        producer_identity
        if producer_identity is not None
        else (getattr(ring, "_producer_identity", None) or "")
    )
    snap: dict[str, Any] = {
        "version": 1,
        "start": int(keep_start),
        "end": int(end),
        "num_layers": len(packed_keys),
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "window": int(raw_win) if raw_win is not None and int(raw_win) > 0 else 0,
        "bounded": bounded,
        "keys": packed_keys,
        "values": packed_values,
    }
    if prod_id:
        snap["producer_identity"] = prod_id
    return snap


def _capture_ring_pre_stop_evicted_row(
    ring: Any,
    pre_stop_len: int,
    *,
    max_rows: int = BLOCK_DRAFT_RING_MAX_PERSIST_ROWS,
) -> dict[str, Any] | None:
    """Capture ONLY the single oldest row that observing a terminal stop token would evict.

    Returns ``None`` when observing 1 more row cannot shift the persisted window
    start (zero work on short prompts). When the ring window is full, copies a
    single ``[1, num_kv_heads, 1, head_dim]`` slice per drafter layer (~16 KiB)
    so :func:`derive_pre_stop_ring_snapshot` can reconstruct the exact pre-stop
    ring without packing two full rings on ordinary turns.
    """
    if ring is None or int(pre_stop_len) <= 0:
        return None
    keys = getattr(ring, "keys", None)
    values = getattr(ring, "values", None)
    if (
        not isinstance(keys, (list, tuple))
        or not isinstance(values, (list, tuple))
        or not keys
        or len(keys) != len(values)
    ):
        return None
    if any(not isinstance(k, mx.array) or k.ndim != 4 for k in keys) or any(
        not isinstance(v, mx.array) or v.ndim != 4 for v in values
    ):
        return None
    try:
        start = int(getattr(ring, "start", 0))
        end = int(getattr(ring, "end", 0))
    except (TypeError, ValueError):
        return None
    if end != int(pre_stop_len) or end <= start:
        return None
    cap = int(keys[0].shape[2])
    if cap <= 0:
        return None
    raw_win = getattr(ring, "window", None)
    win = int(raw_win) if raw_win is not None and int(raw_win) > 0 else int(max_rows)
    persist_cap = min(cap, max(1, min(win, int(max_rows))))
    held = end - start
    if held < persist_cap:
        return None
    evicted_pos = end - persist_cap
    if evicted_pos < start or evicted_pos >= end:
        return None
    circular = bool(
        hasattr(ring, "capacity") and int(getattr(ring, "capacity", 0) or 0) == cap
    )
    evicted_keys = [
        _ring_slice_logical(k, evicted_pos, evicted_pos + 1, circular=circular)
        for k in keys
    ]
    evicted_values = [
        _ring_slice_logical(v, evicted_pos, evicted_pos + 1, circular=circular)
        for v in values
    ]
    mx.eval(*evicted_keys, *evicted_values)
    return {
        "position": int(evicted_pos),
        "keys": evicted_keys,
        "values": evicted_values,
    }


def derive_pre_stop_ring_snapshot(
    final_ring_snap: Mapping[str, Any] | None,
    *,
    pre_stop_len: int,
    evicted_oldest: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Derive a packed ring snapshot ending cleanly at ``pre_stop_len`` from ``final_ring_snap``.

    Removes the trailing stop-token row (position ``pre_stop_len``) and, when
    ``evicted_oldest`` carries the single row displaced at ``start - 1``,
    prepends it so the resulting snapshot is bit-identical to packing the ring
    before the terminal stop token was observed.
    """
    target_end = int(pre_stop_len)
    if target_end <= 0 or not isinstance(final_ring_snap, Mapping):
        return None
    if int(final_ring_snap.get("version") or 0) != 1:
        return None
    try:
        orig_start = int(final_ring_snap["start"])
        orig_end = int(final_ring_snap["end"])
    except (KeyError, TypeError, ValueError):
        return None
    keys = final_ring_snap.get("keys")
    values = final_ring_snap.get("values")
    if (
        not isinstance(keys, (list, tuple))
        or not isinstance(values, (list, tuple))
        or not keys
        or len(keys) != len(values)
    ):
        return None
    if orig_end == target_end and orig_start < target_end:
        return dict(final_ring_snap)
    if orig_end != target_end + 1 or orig_start > target_end:
        return None
    keep_tail = target_end - orig_start
    if keep_tail < 0:
        return None
    prepend = False
    ev_keys: list[mx.array] | None = None
    ev_values: list[mx.array] | None = None
    if (
        isinstance(evicted_oldest, Mapping)
        and int(evicted_oldest.get("position", -1)) == orig_start - 1
        and orig_start > 0
    ):
        cand_k = evicted_oldest.get("keys")
        cand_v = evicted_oldest.get("values")
        if (
            isinstance(cand_k, (list, tuple))
            and isinstance(cand_v, (list, tuple))
            and len(cand_k) == len(keys)
            and len(cand_v) == len(values)
        ):
            prepend = True
            ev_keys = list(cand_k)
            ev_values = list(cand_v)
    new_start = orig_start - 1 if prepend else orig_start
    if target_end <= new_start:
        return None
    new_keys: list[mx.array] = []
    new_values: list[mx.array] = []
    for idx, (k, v) in enumerate(zip(keys, values)):
        k_tail = k[:, :, :keep_tail, :] if keep_tail > 0 else k[:, :, :0, :]
        v_tail = v[:, :, :keep_tail, :] if keep_tail > 0 else v[:, :, :0, :]
        if prepend and ev_keys is not None and ev_values is not None:
            k_out = mx.concatenate([ev_keys[idx], k_tail], axis=2) if keep_tail > 0 else ev_keys[idx]
            v_out = mx.concatenate([ev_values[idx], v_tail], axis=2) if keep_tail > 0 else ev_values[idx]
        else:
            k_out = k_tail
            v_out = v_tail
        new_keys.append(private_copy(k_out))
        new_values.append(private_copy(v_out))
    mx.eval(*new_keys, *new_values)
    snap = dict(final_ring_snap)
    snap["start"] = int(new_start)
    snap["end"] = int(target_end)
    snap["keys"] = new_keys
    snap["values"] = new_values
    return snap


def _packed_ring_covers_length(payload: Any, target_end: int) -> bool:
    """Return True when a packed ring snapshot covers ``target_end`` (> 0)."""
    if not isinstance(payload, Mapping) or int(payload.get("version") or 0) != 1:
        return False
    try:
        start = int(payload.get("start", -1))
        end = int(payload.get("end", -1))
    except (TypeError, ValueError):
        return False
    keys = payload.get("keys")
    values = payload.get("values")
    if (
        not isinstance(keys, (list, tuple))
        or not isinstance(values, (list, tuple))
        or not keys
        or len(keys) != len(values)
    ):
        return False
    return target_end > 0 and start < target_end <= end


def extract_ring_snapshot_from_entry(entry: Any, target_pos: int) -> dict[str, Any] | None:
    """Read a persisted draft ring snapshot covering ``target_pos`` from a SessionBankEntry."""
    if entry is None or int(target_pos) <= 0:
        return None
    aux_map = getattr(entry, "boundary_aux_state", None)
    if not isinstance(aux_map, Mapping) or not aux_map:
        return None
    pos_i = int(target_pos)
    exact_aux = aux_map.get(pos_i)
    if isinstance(exact_aux, Mapping):
        cand = exact_aux.get(BLOCK_DRAFT_RING_AUX_KEY)
        if _packed_ring_covers_length(cand, pos_i):
            return dict(cand)
    best_cand: dict[str, Any] | None = None
    best_rows = 0
    for raw_pos, aux in aux_map.items():
        if not isinstance(aux, Mapping):
            continue
        try:
            bpos = int(raw_pos)
        except (TypeError, ValueError):
            continue
        if bpos < pos_i:
            continue
        cand = aux.get(BLOCK_DRAFT_RING_AUX_KEY)
        if _packed_ring_covers_length(cand, pos_i):
            covered = pos_i - int(cand["start"])
            if covered > best_rows:
                best_rows = covered
                best_cand = dict(cand)
    return best_cand


def _checked_ring_span(payload: Any, drafter_rt: Any) -> tuple[int, int] | None:
    """Validate the producer and saved tensors before taking a session lease."""
    if not isinstance(payload, Mapping) or int(payload.get("version") or 0) != 1:
        return None
    spec = getattr(drafter_rt, "spec", None)
    if spec is None or not callable(getattr(drafter_rt, "new_ring", None)):
        return None
    expected_producer = str(getattr(drafter_rt, "producer_identity", None) or "")
    saved_producer = str(payload.get("producer_identity") or "")
    if (expected_producer or saved_producer) and expected_producer != saved_producer:
        return None
    keys = payload.get("keys")
    values = payload.get("values")
    if (
        not isinstance(keys, (list, tuple))
        or not isinstance(values, (list, tuple))
        or len(keys) != int(spec.num_layers)
        or len(values) != int(spec.num_layers)
    ):
        return None
    try:
        orig_start = int(payload["start"])
        orig_end = int(payload["end"])
    except (KeyError, TypeError, ValueError):
        return None
    orig_rows = orig_end - orig_start
    if orig_rows <= 0:
        return None
    for k, v in zip(keys, values):
        if (
            not isinstance(k, mx.array)
            or not isinstance(v, mx.array)
            or tuple(k.shape) != (1, int(spec.num_kv_heads), orig_rows, int(spec.head_dim))
            or tuple(v.shape) != (1, int(spec.num_kv_heads), orig_rows, int(spec.head_dim))
        ):
            return None
    return orig_start, orig_end


def restore_block_draft_ring_snapshot(
    payload: Any,
    drafter_rt: Any,
    *,
    expected_end: int | None = None,
    headroom: int = 0,
    initial_capacity: int | None = None,
) -> Any | None:
    """Rehydrate a packed draft ring snapshot into a fresh ``drafter_rt`` ring."""
    span = _checked_ring_span(payload, drafter_rt)
    if span is None:
        return None
    orig_start, orig_end = span
    spec = drafter_rt.spec
    keys, values = payload["keys"], payload["values"]
    eff_end = orig_end if expected_end is None else int(expected_end)
    if not (orig_start < eff_end <= orig_end):
        return None
    keep_rows = eff_end - orig_start
    default_dtype_fn = getattr(drafter_rt, "_default_ring_dtype", None)
    target_dtype = default_dtype_fn() if callable(default_dtype_fn) else keys[0].dtype
    ring_init_cap = (
        max(int(initial_capacity or 0), keep_rows + int(headroom))
        if spec.context_window is None
        else None
    )
    ring = drafter_rt.new_ring(
        initial_capacity=ring_init_cap,
        dtype=target_dtype,
        headroom=int(headroom),
    )
    cap = int(getattr(ring, "capacity", 0) or 0)
    if cap <= 0:
        return None
    raw_win = getattr(ring, "window", None)
    max_fit = min(cap, int(raw_win)) if raw_win is not None and int(raw_win) > 0 else cap
    if keep_rows > max_fit:
        drop = keep_rows - max_fit
        eff_start = orig_start + drop
        slice_start = drop
        slice_end = keep_rows
    else:
        eff_start = orig_start
        slice_start = 0
        slice_end = keep_rows
    n_rows = eff_end - eff_start
    for layer_idx in range(int(spec.num_layers)):
        k_buf = ring.keys[layer_idx]
        v_buf = ring.values[layer_idx]
        cap_i = int(k_buf.shape[2])
        if n_rows > cap_i:
            layer_drop = n_rows - cap_i
            layer_start = eff_start + layer_drop
            l_slice_start = slice_start + layer_drop
            l_rows = cap_i
        else:
            layer_start = eff_start
            l_slice_start = slice_start
            l_rows = n_rows
        k_src = keys[layer_idx][:, :, l_slice_start:slice_end, :]
        v_src = values[layer_idx][:, :, l_slice_start:slice_end, :]
        if k_src.dtype != ring.dtype:
            k_src = k_src.astype(ring.dtype)
        if v_src.dtype != ring.dtype:
            v_src = v_src.astype(ring.dtype)
        s_mod = layer_start % cap_i
        first_n = min(l_rows, cap_i - s_mod)
        second_n = l_rows - first_n
        k_buf[:, :, s_mod : s_mod + first_n, :] = k_src[:, :, :first_n, :]
        v_buf[:, :, s_mod : s_mod + first_n, :] = v_src[:, :, :first_n, :]
        if second_n > 0:
            k_buf[:, :, :second_n, :] = k_src[:, :, first_n:, :]
            v_buf[:, :, :second_n, :] = v_src[:, :, first_n:, :]
        ring.keys[layer_idx] = k_buf
        ring.values[layer_idx] = v_buf
    ring.start = int(eff_start)
    ring.end = int(eff_end)
    if hasattr(ring, "initialized"):
        ring.initialized = True
    if "held" in getattr(ring, "__dict__", {}):
        ring.held = int(eff_end - eff_start)
    mx.eval(*ring.keys, *ring.values)
    return ring


def _dense_dist_from_raw_row(
    row_1d: mx.array,
    cfg: SamplerConfig,
    *,
    token_counts: Mapping[int, int] | None = None,
    penalty_overlay: Mapping[int, float] | None = None,
    where: str = "block_draft.verify",
) -> np.ndarray:
    """Host-widened dense target distribution matching ``generation._distribution_from_mlx_logits``.

    Widens raw BF16/FP16/FP32 logits to float32 -> float64 before applying
    presence/frequency penalties and any steering overlay, preserving Class B
    support parity with serial AR/MTP when ``top_k <= 0``.
    """
    row_f32 = row_1d.reshape(-1).astype(mx.float32)
    mx.eval(row_f32)
    row_np = np.asarray(row_f32, dtype=np.float32).astype(np.float64)
    if np.any(np.isnan(row_np)) or not np.isfinite(float(np.max(row_np))):
        raise non_finite_logits_error(row_np, where)
    filtered_overlay: dict[int, float] | None = None
    if penalty_overlay:
        vocab = int(row_np.shape[-1])
        filtered_overlay = {
            int(tid): float(val)
            for tid, val in penalty_overlay.items()
            if 0 <= int(tid) < vocab
        }
        if not filtered_overlay:
            filtered_overlay = None
    return distribution_from_logits(
        row_np,
        cfg,
        token_counts=token_counts,
        penalty_overlay=filtered_overlay,
    )


def _sample_single_row(
    logits_1d: mx.array,
    sampler: Sampler,
    rng: np.random.Generator,
    *,
    penalty_overlay: Mapping[int, float] | None = None,
    token_counts: Mapping[int, int] | None = None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    controls: Any | None = None,
) -> int:
    vocab = int(logits_1d.shape[-1])
    if controls is not None:
        logits_1d = controls.logits(logits_1d)
    counts_active = bool(token_counts) and (
        presence_penalty != 0.0 or frequency_penalty != 0.0
    )
    if not sampler.greedy and sampler.top_k <= 0 and (counts_active or penalty_overlay):
        cfg = _penalized_sampler_config(sampler, presence_penalty, frequency_penalty)
        probs = _dense_dist_from_raw_row(
            logits_1d,
            cfg,
            token_counts=token_counts if counts_active else None,
            penalty_overlay=penalty_overlay,
            where="block_draft.steered" if penalty_overlay else "block_draft.prefill",
        )
        return int(rng.choice(vocab, p=probs))
    if counts_active:
        logits_1d = apply_penalties_mlx(
            logits_1d.reshape(-1),
            token_counts,
            presence_penalty,
            frequency_penalty,
        )
    if penalty_overlay:
        logits_np = np.asarray(
            logits_1d.reshape(-1).astype(mx.float32), dtype=np.float32
        ).copy()
        if not np.all(np.isfinite(logits_np)):
            raise non_finite_logits_error(logits_np, "block_draft.steered")
        for tid, val in penalty_overlay.items():
            idx = int(tid)
            if 0 <= idx < vocab:
                logits_np[idx] -= float(val)
        if sampler.greedy:
            return int(np.argmax(logits_np))
        probs = distribution_from_logits(logits_np, _to_sampler_config(sampler))
        return int(rng.choice(vocab, p=probs))
    if sampler.greedy:
        row_2d = logits_1d.reshape(1, vocab)
        chosen, bad = step_read(row_2d, GREEDY_STEP_READ_PLAN)
        mx.eval(chosen, bad)
        if bool(bad[0].item()):
            raise non_finite_logits_error(
                np.asarray(logits_1d.astype(mx.float32)),
                "block_draft.prefill",
            )
        return int(chosen[0].item())
    if sampler.top_k > 0:
        row = target_rows(logits_1d.reshape(1, vocab), sampler)[0]
        return int(rng.choice(row.token_ids, p=row.probs))
    logits_f32 = logits_1d.reshape(1, vocab).astype(mx.float32)
    finite_ok = mx.all(mx.isfinite(logits_f32))
    apply_fn, _ = _nemochonk_sampling_fns()
    probs_1d = apply_fn(
        logits_f32,
        temperature=float(sampler.temperature),
        top_p=float(sampler.top_p),
        min_p=float(sampler.min_p),
        top_k=int(sampler.top_k),
    )[0]
    u_draw = mx.array(float(rng.random()), dtype=mx.float32)
    tok_mx = _mlx_sample_full_vocab_row(probs_1d, u_draw)
    mx.eval(tok_mx, finite_ok)
    if not bool(finite_ok.item()):
        raise non_finite_logits_error(
            np.asarray(logits_1d.astype(mx.float32)),
            "block_draft.prefill",
        )
    return int(tok_mx.item())


def _accept_verify_step(
    drafts: list[int],
    q_rows: list[SparseDistribution],
    step: VerifyStepResult,
    sampler: Sampler,
    rng: np.random.Generator,
) -> ChainOutcome:
    if sampler.greedy:
        if step.greedy_ids is not None and step.greedy_bad is not None:
            bad_np = np.asarray(step.greedy_bad, dtype=bool).reshape(-1)
            if bool(bad_np.any()):
                mx.eval(step.logits)
                raise non_finite_logits_error(
                    np.asarray(step.logits.astype(mx.float32)),
                    "block_draft.verify",
                )
            best = np.asarray(step.greedy_ids, dtype=np.int64).reshape(-1)
        else:
            best = np.asarray(mx.argmax(step.logits, axis=-1), dtype=np.int64).reshape(-1)
        accept_probs = tuple(
            1.0 if int(d) == int(best[i]) else 0.0 for i, d in enumerate(drafts)
        )
        for i, d in enumerate(drafts):
            if int(d) != int(best[i]):
                return ChainOutcome(i, int(best[i]), accept_probs)
        return ChainOutcome(len(drafts), int(best[len(drafts)]), accept_probs)

    p_rows: list[SparseDistribution] | None = None
    if (
        step.read_out
        and step.read_plan is not None
        and step.read_plan != GREEDY_STEP_READ_PLAN
        and float(sampler.min_p) <= 0.0
    ):
        p_rows = sparse_distributions_from_step_read(
            step.read_out,
            step.read_plan,
            step.logits[None],
            _to_sampler_config(sampler),
        )
    if p_rows is None:
        if sampler.top_k > 0:
            p_rows = target_rows(step.logits, sampler)
        else:
            draft_count = len(drafts)
            if draft_count > 0:
                max_q_w = max(int(row.token_ids.shape[0]) for row in q_rows)
                q_ids_np = np.full((draft_count, max_q_w), -1, dtype=np.int32)
                q_probs_np = np.zeros((draft_count, max_q_w), dtype=np.float32)
                for row_i, row in enumerate(q_rows):
                    w_i = int(row.token_ids.shape[0])
                    q_ids_np[row_i, :w_i] = np.asarray(row.token_ids, dtype=np.int32)
                    q_probs_np[row_i, :w_i] = np.asarray(row.probs, dtype=np.float32)
                q_ids_mx = mx.array(q_ids_np, dtype=mx.int32)
                q_probs_mx = mx.array(q_probs_np, dtype=mx.float32)
            else:
                q_ids_mx = mx.zeros((0, 1), dtype=mx.int32)
                q_probs_mx = mx.zeros((0, 1), dtype=mx.float32)
            d_ids_mx = mx.array(drafts, dtype=mx.int32)
            u_acc_mx = mx.array(rng.random(draft_count).astype(np.float32), dtype=mx.float32)
            u_smp_mx = mx.array(rng.random(1).astype(np.float32), dtype=mx.float32)
            decision, alpha, finite_ok = _nemochonk_on_device_accept(
                step.logits,
                d_ids_mx,
                q_ids_mx,
                q_probs_mx,
                sampler,
                u_acc_mx,
                u_smp_mx,
            )
            mx.eval(decision, alpha, finite_ok)
            if not bool(finite_ok.item()):
                raise non_finite_logits_error(
                    np.asarray(step.logits.astype(mx.float32)),
                    "block_draft.verify",
                )
            acc_v, next_v = _read_accept_pair(decision)
            accept_probs = tuple(float(x) for x in alpha.tolist())
            return ChainOutcome(acc_v, next_v, accept_probs)
    return accept_chain(drafts, q_rows, p_rows, rng)


def _accept_verify_step_penalized(
    drafts: list[int],
    q_rows: list[SparseDistribution],
    logits: mx.array,
    sampler: Sampler,
    rng: np.random.Generator,
    *,
    committed_tokens: Sequence[int],
    presence_penalty: float,
    frequency_penalty: float,
    controls: Any | None = None,
) -> ChainOutcome:
    """Exact per-position speculative accept under the request's own row shaping.

    The proposal ``q_rows`` is unshaped; target row ``i`` applies the exact
    OpenAI count penalties for ``committed_tokens + drafts[:i]``, and with
    ``controls`` (``generation.ClientControlledDraw``) the client's logit bias
    and repetition penalty first, by the same code plain decoding uses.
    Evaluates rows lazily and stops at the first rejection so the output law
    matches autoregressive decoding exactly (Class A greedy / Class B stochastic).
    """
    rows_2d = logits[0] if logits.ndim == 3 else logits
    if controls is not None:
        controls.catch_up(committed_tokens)
    counts: Counter[int] = Counter(int(t) for t in committed_tokens)
    accept_probs: list[float] = []
    cfg = _penalized_sampler_config(sampler, presence_penalty, frequency_penalty)

    def _penalized_row(row_idx: int) -> mx.array:
        row = rows_2d[row_idx]
        if controls is not None:
            row = controls.logits(row)
        if counts:
            return apply_penalties_mlx(row, counts, presence_penalty, frequency_penalty)
        return row

    def _sparse_dist(row_idx: int) -> SparseDistribution:
        if sampler.top_k > 0:
            pen = _penalized_row(row_idx)
            dist = target_rows(pen[None], sampler)[0]
            if not np.all(np.isfinite(dist.probs)):
                raise non_finite_logits_error(
                    np.asarray(pen.astype(mx.float32)), "block_draft.verify"
                )
            return dist
        raw_row = rows_2d[row_idx]
        dense = _dense_dist_from_raw_row(
            raw_row if controls is None else controls.logits(raw_row),
            cfg,
            token_counts=counts if counts else None,
            where="block_draft.verify",
        )
        nz = np.flatnonzero(dense > 0).astype(np.int64, copy=False)
        return SparseDistribution(nz, dense[nz], int(dense.shape[-1]))

    if sampler.greedy:
        for i, d in enumerate(drafts):
            pen = _penalized_row(i)
            row_2d = pen.reshape(1, int(pen.shape[-1]))
            chosen, bad = step_read(row_2d, GREEDY_STEP_READ_PLAN)
            mx.eval(chosen, bad)
            if bool(bad[0].item()):
                raise non_finite_logits_error(
                    np.asarray(pen.astype(mx.float32)), "block_draft.verify"
                )
            best_tok = int(chosen[0].item())
            if int(d) != best_tok:
                accept_probs.append(0.0)
                return ChainOutcome(i, best_tok, tuple(accept_probs))
            accept_probs.append(1.0)
            counts[int(d)] += 1
            if controls is not None:
                controls.observe(int(d))
        bonus_pen = _penalized_row(len(drafts))
        bonus_2d = bonus_pen.reshape(1, int(bonus_pen.shape[-1]))
        chosen, bad = step_read(bonus_2d, GREEDY_STEP_READ_PLAN)
        mx.eval(chosen, bad)
        if bool(bad[0].item()):
            raise non_finite_logits_error(
                np.asarray(bonus_pen.astype(mx.float32)), "block_draft.verify"
            )
        return ChainOutcome(len(drafts), int(chosen[0].item()), tuple(accept_probs))

    for i, d in enumerate(drafts):
        p_row = _sparse_dist(i)
        q_row = q_rows[i]
        alpha = acceptance_probability(p_row, q_row, int(d))
        accept_probs.append(alpha)
        if rng.random() >= alpha:
            replacement = residual_distribution(p_row, q_row)
            return ChainOutcome(
                i, sample_from_distribution(replacement, rng), tuple(accept_probs)
            )
        counts[int(d)] += 1
        if controls is not None:
            controls.observe(int(d))
    p_bonus = _sparse_dist(len(drafts))
    return ChainOutcome(
        len(drafts), sample_from_distribution(p_bonus, rng), tuple(accept_probs)
    )


# ---------------------------------------------------------------------------
# Result dataclass & production entry point
# ---------------------------------------------------------------------------


@dataclass
class BlockDraftGenerationResult(Mapping[str, Any]):
    """Output and full telemetry of one :func:`generate_block_draft` request.

    Implements ``Mapping`` so callers may inspect fields either as dataclass
    attributes (``result.tokens``, ``result.tokens_per_round``) or via
    dictionary access (``result["tokens"]``, ``result.to_dict()``).
    """

    tokens: list[int]
    text: str
    finish_reason: str
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    prefill_s: float
    decode_s: float
    total_s: float
    tokens_per_second: float
    rounds: int
    accepted_drafts: int
    accepted_per_round: float
    tokens_per_round: float
    accepted_histogram: list[int]
    propose_ms_per_round: float
    verify_ms_per_round: float
    commit_ms_per_round: float
    propose_s: float
    verify_s: float
    commit_s: float
    native_propose_rounds: int
    compiled_propose_rounds: int
    eager_propose_rounds: int
    native_verify_rounds: int
    compiled_verify_rounds: int
    eager_verify_rounds: int
    exactness_class: str
    block_size: int
    head: str
    quant_bits: int | None = None
    vision_active: bool = False
    rope_delta: int | None = None
    smode_receipt: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def draft_bits(self) -> int | None:
        return self.quant_bits

    @property
    def draft_width(self) -> int | float:
        return self.extra.get("draft_width", self.block_size)

    @property
    def tree_active(self) -> bool:
        return bool(self.extra.get("tree_active", False))

    @property
    def avg_accept_len(self) -> float:
        return float(self.accepted_per_round)

    @property
    def draft_ms_per_round(self) -> float:
        return float(self.propose_ms_per_round)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        if key in self.__dataclass_fields__:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.__dataclass_fields__)

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)


def _decode_text(tokenizer: Any, tokens: list[int], stop_ids: frozenset[int]) -> str:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return ""
    stripped = list(tokens)
    while stripped and stripped[-1] in stop_ids:
        stripped.pop()
    if not stripped:
        return ""
    try:
        return str(tokenizer.decode(stripped))
    except Exception:
        return ""


def _default_stop_ids(tokenizer: Any) -> frozenset[int]:
    if tokenizer is None:
        return frozenset()
    ids: set[int] = set()
    for attr in ("eos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            ids.add(val)
    extra = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(extra, (list, tuple, set, frozenset)):
        ids.update(int(x) for x in extra if isinstance(x, int))
    return frozenset(ids)


def _update_censored_accept_ema(
    s_ema: float,
    f_ema: float,
    accepted: int,
    verify_width: int,
    *,
    decay: float = 0.85,
) -> tuple[float, float, float]:
    """Unbiased right-censored geometric MLE for per-draft acceptance probability ``p``.

    For any truncation width ``D = verify_width - 1``, observing ``k = accepted``
    successes and ``f = 0 if k >= D else 1`` failures satisfies
    ``E[k] / (E[k] + E[f]) == p`` identically for every ``D >= 1`` and ``p in (0, 1)``.
    Therefore switching between ``M=4`` and ``M=8`` never biases ``p_hat`` downward
    or locks into ``M=4`` when acceptance recovers.
    """

    max_drafts = max(1, int(verify_width) - 1)
    k = max(0, min(int(accepted), max_drafts))
    fail = 0.0 if k >= max_drafts else 1.0
    new_s = decay * float(s_ema) + float(k)
    new_f = decay * float(f_ema) + fail
    denom = new_s + new_f
    p_hat = (new_s / denom) if denom > 1e-9 else 0.80
    return new_s, new_f, min(0.985, max(0.05, p_hat))


def _choose_adaptive_round_width(
    p_hat: float,
    *,
    cost_4: float,
    cost_8: float,
    remaining_tokens: int,
    allow_tail_short: bool = True,
    current_width: int = 8,
    hysteresis: float = 0.0,
) -> int:
    """Pick ``M=4`` vs ``M=8`` maximizing expected tokens/ms under geometric ``p_hat``.

    Since ``E[T | M=8] / E[T | M=4] = 1 + p^4``, ``M=4`` wins strictly whenever
    ``1 + p^4 < cost_8 / cost_4``. Optional symmetric ``hysteresis`` avoids
    oscillating across the crossover on noisy single-round acceptance spikes.
    """

    if allow_tail_short and int(remaining_tokens) <= 4:
        return 4
    p = min(0.985, max(0.05, float(p_hat)))
    c4 = max(1.0, float(cost_4))
    c8 = max(1.0, float(cost_8))
    gain = 1.0 + p**4
    ratio = c8 / c4
    h = max(0.0, float(hysteresis))
    if int(current_width) == 4:
        return 8 if gain > ratio * (1.0 + h) else 4
    return 4 if gain < ratio * (1.0 - h) else 8


@dataclass
class _PromptCopy:
    """Request-private lookup over the original prompt, including a restored prefix."""

    factory: Any
    limit: int
    support: int
    shadow: bool
    allow_wide: bool
    index: Any = None
    continue_at: int = -1
    promotions: int = 0
    probes: int = 0
    hits: int = 0
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    full: int = 0
    native_verify: int = 0
    compiled_observe: int = 0

    def propose(self, prompt, tokens, width, remaining):
        if len(tokens) < 10 or width not in (4, 8):
            return None
        if self.index is None:
            self.index = self.factory(tuple(prompt))
        self.probes += 1
        # Widen only an uninterrupted, fully accepted run. A new ten-token
        # match must cover all seven proposals. Keep the neural policy intact.
        block = None
        if width == 4 and self.allow_wide and remaining >= 8 and self.continue_at == len(tokens):
            block = self.index.block(tokens, 8, self.limit, self.support)
            self.promotions += int(block is not None)
        if block is None:
            block = self.index.block(tokens, width, self.limit, self.support)
        self.hits += int(block is not None)
        return None if self.shadow else block

    def record(self, width, accepted, emitted, route, token_count):
        # Do not credit a stop token, discarded suffix, correction or bonus.
        retained = min(accepted, emitted)
        self.continue_at = token_count if retained == width - 1 else -1
        self.rounds += 1
        self.drafted += width - 1
        self.accepted += retained
        self.full += int(retained == width - 1)
        self.native_verify += int(route == "native")

    def stats(self):
        return {
            "context_copy_active": self.rounds > 0,
            "context_copy_probes": self.probes,
            "context_copy_rounds": self.rounds,
            "context_copy_drafted_tokens": self.drafted,
            "context_copy_accepted_tokens": self.accepted,
            "context_copy_accepted_blocks": self.full,
            "context_copy_verify_rows": {
                "prompt_matches": self.hits,
                "shadow": int(self.shadow),
                "width_8_promotions": self.promotions,
                "native_verify_rounds": self.native_verify,
                "compiled_ring_observations": self.compiled_observe,
            },
        }


def _linear_prompt_copy(rt, adapter, support, allow_wide):
    from ..context_copy import context_copy_batched_enabled, context_copy_enabled
    from ..generation import _default_lossless_block_drafter_family

    if not _default_lossless_block_drafter_family(rt):
        return None, "model"
    if not context_copy_enabled() or not context_copy_batched_enabled():
        return None, "disabled"
    # The Qwen4 control/media range starts at EOS. Do not cross a boundary.
    limit = int(getattr(adapter.text_model.args, "eos_id", 0) or 0)
    if not limit or limit < support:
        return None, "token_range"
    native = _engine_runtime.native_module() if _engine_runtime.enabled() else None
    factory = getattr(native, "BatchMtpPromptIndex", None)
    if factory is None or not hasattr(factory, "block"):
        logging.getLogger(__name__).warning("Qwen4 copy lookup unavailable in the loaded native build")
        return None, "native_index_unavailable"
    shadow = os.getenv("MTPLX_CONTEXT_COPY_BATCHED", "").lower() == "shadow"
    return _PromptCopy(factory, limit, support, shadow, allow_wide), None


def generate_block_draft(
    rt: Any,
    prompt_ids: Sequence[int],
    *,
    drafter_rt: FastBlockDrafterRuntime,
    sampler: Sampler | SamplerConfig,
    max_tokens: int,
    seed: int = 0,
    stop_token_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
    token_callback: Callable[[list[int]], None] | None = None,
    vision_splice: Any | None = None,
    smode_session: Any | None = None,
    compiled_verify: bool | None = None,
    native_verify: bool | None = None,
    verify_quiet: bool | None = None,
    propose_quiet: bool = False,
    restored_cache: list[Any] | None = None,
    restored_length: int = 0,
    restored_logits: mx.array | None = None,
    restored_ring: Any | None = None,
    take_ring_ownership: bool = False,
    abort_check: Callable[[], bool] | None = None,
    capture_final_state: bool = False,
    final_state_out: dict[str, Any] | None = None,
    on_prompt_prefilled: Callable[[list[Any], mx.array], None] | None = None,
    on_prompt_ring_ready: Callable[[Any], None] | None = None,
    gdn_boundary_sink: list[Any] | None = None,
    gdn_boundary_edges: tuple[int, ...] = (),
    thinking_guard: ThinkingGuardConfig | None = None,
    prefill_callback: Callable[[dict[str, Any]], None] | None = None,
    prefill_started_s: float | None = None,
    cache_source: str | None = None,
    ssd_cache_hit: bool = False,
    ssd_cached_tokens: int = 0,
    ssd_restore_s: float = 0.0,
) -> BlockDraftGenerationResult:
    """Generate tokens using a compiled/native block drafter serving lane."""

    started_all = time.perf_counter()
    spec = drafter_rt.spec
    draft_sampler = _to_sampler(sampler)
    presence_penalty = float(getattr(sampler, "presence_penalty", 0.0) or 0.0)
    frequency_penalty = float(getattr(sampler, "frequency_penalty", 0.0) or 0.0)
    # A client's logit bias and repetition penalty shape every row, by plain decoding's own code.
    controls = None
    if isinstance(sampler, SamplerConfig) and {"logit_bias", "repetition_penalty"} & set(client_controls(sampler)):
        from ..generation import ClientControlledDraw

        controls = ClientControlledDraw(sampler, prompt_ids)
    # Rows this request shapes itself are checked one by one. Nano's compiled round applies min-p.
    penalties_active = bool(
        presence_penalty != 0.0
        or frequency_penalty != 0.0
        or controls is not None
        or (
            draft_sampler.min_p > 0.0
            and not draft_sampler.greedy
            and not _is_nemochonk_model(_text_model_of(rt))
        )
    )
    rng = np.random.default_rng(int(seed))
    guard: ThinkingGuard | None = (
        ThinkingGuard(thinking_guard)
        if thinking_guard is not None and bool(getattr(thinking_guard, "enabled", False))
        else None
    )
    stop_ids = (
        _default_stop_ids(getattr(rt, "tokenizer", None))
        if stop_token_ids is None
        else frozenset(int(t) for t in stop_token_ids)
    )
    max_tokens = max(0, int(max_tokens))
    quant_info = drafter_rt.quantization_info
    quant_bits = int(quant_info["bits"]) if quant_info is not None else None
    quant_group_size_val = (
        int(quant_info["group_size"])
        if quant_info is not None and quant_info.get("group_size") is not None
        else None
    )
    quant_h32_val = bool(quant_info.get("hadamard_h32", False)) if quant_info is not None else False
    exactness = _exactness_class(draft_sampler, smode_session)

    requested_draft_width = raw_explicit_draft_width()
    explicit_draft_width = resolve_explicit_draft_width(int(spec.block_size), warn=False)
    clamped_to_block_size = bool(
        requested_draft_width is not None
        and explicit_draft_width is not None
        and explicit_draft_width != requested_draft_width
    )
    if clamped_to_block_size:
        logging.getLogger(__name__).warning(
            "[mtplx] MTPLX_BLOCK_DRAFT_WIDTH=%d exceeds drafter block_size=%d; "
            "clamping to %d in linear mode (widths > block_size require branching tree verify)",
            requested_draft_width,
            int(spec.block_size),
            explicit_draft_width,
        )
    else:
        _pol = depth_policy_summary(int(spec.block_size))
        if bool(_pol.get("clamped_to_block_size")):
            clamped_to_block_size = True
            if _pol.get("candidate_source") in (
                "depth_candidates_env",
                "adaptive_width+depth_candidates_env",
            ):
                logging.getLogger(__name__).warning(
                    "[mtplx] MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES=%r contains width(s) > "
                    "drafter block_size=%d; clamping to %s in linear mode "
                    "(widths > block_size require branching tree verify)",
                    os.environ.get("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES", ""),
                    int(spec.block_size),
                    _pol.get("candidates"),
                )
    adaptive_width_on = (explicit_draft_width is None) and adaptive_width_enabled()
    parsed_env_cands, _ = _parse_depth_candidates_env(int(spec.block_size))
    from ..drafter_choice import block_rows
    from ..generation import _drafter_family

    # One width when the table names one for this model and Mac and the environment names none.
    table_rows = block_rows(_drafter_family(rt))
    table_width = (
        table_rows[0]
        if len(table_rows) == 1
        and int(spec.block_size) >= table_rows[0]
        and explicit_draft_width is None
        and not adaptive_width_on
        and parsed_env_cands is None
        else None
    )
    tree_active = tree_mode_enabled(default=False) and not penalties_active
    tree_budget_req: int | None = resolve_tree_budget() if tree_active else None
    tree_max_depth: int | None = resolve_tree_max_depth() if tree_active else None
    tree_lookup_on = tree_lookup_enabled(default=True) if tree_active else False
    tree_budget_eff: int | None = None
    if tree_active and tree_budget_req is not None:
        tree_budget_eff = max(2, min(int(tree_budget_req), int(spec.block_size)))
        if tree_budget_eff < int(tree_budget_req):
            logging.getLogger(__name__).warning(
                "MTPLX_BLOCK_DRAFT_TREE_BUDGET=%d exceeds drafter block_size=%d on sequential verify; clamping to %d",
                tree_budget_req,
                int(spec.block_size),
                tree_budget_eff,
            )

    tap_unpad_on = _env_flag(_TAP_UNPAD_ENV, default=True)
    early_depth_candidates = (
        [int(explicit_draft_width)]
        if explicit_draft_width is not None
        else (
            [table_width]
            if table_width is not None
            else (
                [int(c) for c in default_depth_candidates(int(spec.block_size))]
                if int(spec.block_size) >= 2
                else [int(spec.block_size)]
            )
        )
    )

    def _effective_draft_width(counts: Mapping[int, int]) -> int | float:
        if counts:
            if len(counts) == 1:
                return int(next(iter(counts)))
            total_r = sum(int(v) for v in counts.values())
            if total_r > 0:
                return round(sum(int(k) * int(v) for k, v in counts.items()) / float(total_r), 2)
        if explicit_draft_width is not None:
            return int(explicit_draft_width)
        return table_width or int(spec.block_size)

    def _dominant_block_width(counts: Mapping[int, int]) -> int | None:
        if not counts:
            return None
        best_w: int | None = None
        best_c = -1
        for w, c in counts.items():
            wi = int(w)
            ci = int(c)
            if ci > best_c or (ci == best_c and (best_w is None or wi > best_w)):
                best_w = wi
                best_c = ci
        return best_w if best_c > 0 else None

    def _base_draft_telemetry(
        *,
        counts: Mapping[int, int],
        avg_acc: float,
        draft_ms_rd: float,
        verify_ms_rd: float,
        timing_fused: bool,
        fused_round_time_s: float = 0.0,
        drafted_tokens: int = 0,
        rejected_drafts: int = 0,
        bonus_tokens: int = 0,
        correction_tokens: int = 0,
        accepted_by_depth: Sequence[int] = (),
        drafted_by_depth: Sequence[int] = (),
        depth_candidates: Sequence[int] | None = None,
        clamped_flag: bool | None = None,
        qsa_kv_i8_active: bool = False,
        qsa_kv_i8_layers: int = 0,
        fused_sampled_accept_rounds_val: int = 0,
        t_rounds: int = 0,
        t_lookup_hits: int = 0,
        t_lookup_accepted: int = 0,
        t_skipped_propose: int = 0,
        t_last_mask: int | None = None,
    ) -> dict[str, Any]:
        return {
            "fused_round_time_s": round(float(fused_round_time_s), 6),
            "drafted_tokens": int(drafted_tokens),
            "rejected_drafts": int(rejected_drafts),
            "bonus_tokens": int(bonus_tokens),
            "correction_tokens": int(correction_tokens),
            "accepted_by_depth": [int(x) for x in accepted_by_depth],
            "drafted_by_depth": [int(x) for x in drafted_by_depth],
            "block_size": int(spec.block_size),
            "depth_candidates": (
                [int(c) for c in depth_candidates]
                if depth_candidates is not None
                else list(early_depth_candidates)
            ),
            "clamped_to_block_size": bool(
                clamped_to_block_size if clamped_flag is None else clamped_flag
            ),
            "qsa_kv_int8_active": bool(qsa_kv_i8_active),
            "qsa_kv_int8_layers": int(qsa_kv_i8_layers),
            "kv_quant_active": "qsa-int8" if qsa_kv_i8_active else "off",
            "active_block_width": _dominant_block_width(counts),
            "draft_bits": quant_bits,
            "draft_group_size": quant_group_size_val,
            "draft_hadamard_h32": quant_h32_val,
            "draft_width": _effective_draft_width(counts),
            "draft_width_requested": requested_draft_width,
            "adaptive_width_active": bool(adaptive_width_on),
            "fused_sampled_accept_rounds": int(fused_sampled_accept_rounds_val),
            "tap_unpad_enabled": bool(tap_unpad_on),
            "tree_active": bool(tree_active),
            "tree_mode": "lookup_tail" if tree_active else "off",
            "tree_budget": tree_budget_eff,
            "tree_budget_requested": tree_budget_req,
            "tree_rounds": int(t_rounds),
            "tree_lookup_hits": int(t_lookup_hits),
            "tree_lookup_accepted": int(t_lookup_accepted),
            "tree_skipped_propose_rounds": int(t_skipped_propose),
            "tree_last_retained_mask_u32": t_last_mask,
            "avg_accept_len": float(avg_acc),
            "draft_ms_per_round": float(draft_ms_rd),
            "verify_ms_per_round": float(verify_ms_rd),
            "round_timing_fused": bool(timing_fused),
        }

    if max_tokens == 0:
        return BlockDraftGenerationResult(
            tokens=[],
            text="",
            finish_reason="length",
            prompt_tokens=len(prompt_ids),
            generated_tokens=0,
            ttft_s=0.0,
            prefill_s=0.0,
            decode_s=0.0,
            total_s=0.0,
            tokens_per_second=0.0,
            rounds=0,
            accepted_drafts=0,
            accepted_per_round=0.0,
            tokens_per_round=0.0,
            accepted_histogram=[0] * (spec.drafts_per_block + 1),
            propose_ms_per_round=0.0,
            verify_ms_per_round=0.0,
            commit_ms_per_round=0.0,
            propose_s=0.0,
            verify_s=0.0,
            commit_s=0.0,
            native_propose_rounds=0,
            compiled_propose_rounds=0,
            eager_propose_rounds=0,
            native_verify_rounds=0,
            compiled_verify_rounds=0,
            eager_verify_rounds=0,
            exactness_class=exactness,
            block_size=int(spec.block_size),
            head=spec.head.value,
            quant_bits=quant_bits,
            vision_active=vision_splice is not None,
            rope_delta=None,
            smode_receipt=(
                smode_session.receipt()
                if smode_session is not None and callable(getattr(smode_session, "receipt", None))
                else None
            ),
            extra={
                "prefill_native_steps": None,
                **_base_draft_telemetry(
                    counts={},
                    avg_acc=0.0,
                    draft_ms_rd=0.0,
                    verify_ms_rd=0.0,
                    timing_fused=False,
                ),
                "thinking_guard": guard.summary() if guard is not None else {},
            },
        )

    adapter = BlockDraftTargetAdapter(
        rt,
        tap_layers=spec.tap_layers,
        block_size=spec.block_size,
        vision_splice=vision_splice,
        smode_session=smode_session,
        compiled_verify=compiled_verify,
        native_verify=native_verify,
        verify_quiet=verify_quiet,
        tap_mode=getattr(spec, "tap_mode", None),
    )

    raw_cap_win = (os.environ.get(_CAPTURE_WINDOW_ENV) or "").strip()
    bounded_window: int | None = (
        int(spec.context_window) if spec.context_window is not None and int(spec.context_window) > 0 else None
    )
    eff_window: int | None = bounded_window
    if raw_cap_win.isdigit() and int(raw_cap_win) > 0:
        req_win = int(raw_cap_win)
        eff_window = min(req_win, bounded_window) if bounded_window is not None else req_win
    capture_skip_flag = _env_flag(_CAPTURE_SKIP_ENV, default=True)
    need_prompt_taps = (
        max_tokens > 1 or capture_final_state or on_prompt_ring_ready is not None
    )
    if not need_prompt_taps:
        tap_tail = 0
    elif bounded_window is not None:
        # A bounded context ring (e.g. 2,048 tokens) unconditionally drops tap rows
        # older than spec.context_window in drafter_rt.observe(); retain only the
        # live tail window even when MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP=0.
        cap_tail = int(eff_window) if (capture_skip_flag and eff_window is not None) else bounded_window
        tap_tail = min(len(prompt_ids), max(1, cap_tail))
    elif eff_window is None or not capture_skip_flag:
        tap_tail = len(prompt_ids)
    else:
        tap_tail = min(len(prompt_ids), int(eff_window))
    prefill_started = time.perf_counter()
    eff_prefill_started_s = (
        prefill_started if prefill_started_s is None else float(prefill_started_s)
    )
    eff_restored_len = (
        max(0, min(int(restored_length), len(prompt_ids)))
        if restored_cache is not None and int(restored_length) > 0
        else 0
    )
    eff_cache_source = cache_source or ("ram" if eff_restored_len > 0 else "none")
    if prefill_callback is not None and prefill_started_s is None and len(prompt_ids) > 0:
        try:
            prefill_callback(
                {
                    "phase": "started",
                    "prompt_tokens": int(len(prompt_ids)),
                    "tokens_done": int(eff_restored_len),
                    "tokens_total": int(len(prompt_ids)),
                    "cached_tokens": int(eff_restored_len),
                    "new_prefill_tokens": max(0, int(len(prompt_ids)) - int(eff_restored_len)),
                    "elapsed_s": 0.0,
                    "started_s": eff_prefill_started_s,
                }
            )
        except Exception:
            pass
    aborted = False

    def _emit_prefill_cancelled() -> None:
        if prefill_callback is None:
            return
        abort_prefill_s = max(0.0, time.perf_counter() - prefill_started)
        abort_wall_s = max(0.0, time.perf_counter() - eff_prefill_started_s)
        abort_done = max(
            int(eff_restored_len),
            min(int(len(prompt_ids)), int(adapter.prefill_tokens_completed)),
        )
        try:
            prefill_callback(
                {
                    "phase": "cancelled",
                    "prefill_time_s": float(abort_prefill_s),
                    "prompt_eval_time_s": float(abort_prefill_s),
                    "prompt_tokens": int(len(prompt_ids)),
                    "tokens_done": int(abort_done),
                    "tokens_total": int(len(prompt_ids)),
                    "cached_tokens": int(eff_restored_len),
                    "new_prefill_tokens": max(0, int(abort_done) - int(eff_restored_len)),
                    "elapsed_s": float(abort_wall_s),
                    "started_s": float(eff_prefill_started_s),
                    "cache_hit": bool(eff_restored_len > 0),
                    "cache_source": eff_cache_source,
                    "ssd_cache_hit": bool(ssd_cache_hit),
                    "ssd_cached_tokens": int(ssd_cached_tokens),
                    "ssd_restore_s": float(ssd_restore_s),
                }
            )
        except Exception:
            pass

    pre_has_sliding_layers = any(layer.window is not None for layer in spec.layers)
    pre_want_ring_headroom = (
        int(spec.block_size)
        if (
            drafter_rt._compiled_enabled
            and (
                (spec.context_window is not None and mx.default_device() == mx.gpu)
                or (spec.context_window is None and pre_has_sliding_layers)
            )
        )
        else 0
    )
    pre_want_ring_cap = (
        int(spec.context_window) + pre_want_ring_headroom
        if spec.context_window is not None
        else None
    )
    unbounded_init_cap = (
        min(
            len(prompt_ids) + max_tokens + spec.block_size,
            max(4096, len(prompt_ids) + 2048),
        )
        if spec.context_window is None
        else None
    )

    moved_restored_ring = False

    def _prepare_ring_for_prefix(expected_prefix_end: int, headroom: int, want_cap: int | None) -> Any:
        nonlocal moved_restored_ring
        prepared: Any | None = None
        if restored_ring is not None and expected_prefix_end > 0:
            expected_prod = str(getattr(drafter_rt, "producer_identity", None) or "")
            if isinstance(restored_ring, Mapping):
                prepared = restore_block_draft_ring_snapshot(
                    restored_ring,
                    drafter_rt,
                    expected_end=expected_prefix_end,
                    headroom=headroom,
                    initial_capacity=unbounded_init_cap,
                )
            else:
                live_prod = str(getattr(restored_ring, "_producer_identity", None) or "")
                prod_ok = not (expected_prod or live_prod) or expected_prod == live_prod
                if (
                    prod_ok
                    and int(getattr(restored_ring, "end", -1)) == expected_prefix_end
                    and (
                        want_cap is None
                        or int(getattr(restored_ring, "capacity", -1)) == want_cap
                    )
                ):
                    if (
                        take_ring_ownership
                        and not moved_restored_ring
                        and not getattr(restored_ring, "bounded", True)
                    ):
                        prepared = restored_ring
                        moved_restored_ring = True
                        prepared.ensure_dtype(drafter_rt._default_ring_dtype())
                    elif callable(getattr(restored_ring, "clone", None)):
                        prepared = restored_ring.clone()
                        prepared.ensure_dtype(drafter_rt._default_ring_dtype())
                elif (
                    prod_ok
                    and int(getattr(restored_ring, "start", 0))
                    < expected_prefix_end
                    <= int(getattr(restored_ring, "end", -1))
                ):
                    repacked = pack_block_draft_ring_snapshot(restored_ring)
                    if repacked is not None:
                        prepared = restore_block_draft_ring_snapshot(
                            repacked,
                            drafter_rt,
                            expected_end=expected_prefix_end,
                            headroom=headroom,
                            initial_capacity=unbounded_init_cap,
                        )
        if prepared is None:
            prepared = drafter_rt.new_ring(
                initial_capacity=unbounded_init_cap,
                dtype=None,
                headroom=headroom,
            )
        return prepared

    stream_ring: Any | None = None
    streamed_tap_rows = 0
    stream_tap_cb: Callable[[mx.array, int], None] | None = None
    if (
        need_prompt_taps
        and tap_tail > 0
        and callable(getattr(drafter_rt, "new_ring", None))
        and callable(getattr(drafter_rt, "observe", None))
    ):
        tap_from_expected = max(eff_restored_len, len(prompt_ids) - int(tap_tail))
        can_reuse_restored = eff_restored_len > 0 and tap_from_expected == eff_restored_len
        stream_ring = _prepare_ring_for_prefix(
            eff_restored_len if can_reuse_restored else 0,
            pre_want_ring_headroom,
            pre_want_ring_cap,
        )

        def _observe_prefill_chunk(chunk_taps: mx.array, pos: int) -> None:
            nonlocal streamed_tap_rows
            drafter_rt.observe(stream_ring, chunk_taps, position=pos, sync=True)
            streamed_tap_rows += int(chunk_taps.shape[0])
            progress_heartbeat.tick()

        stream_tap_cb = _observe_prefill_chunk

    try:
        last_logits, prompt_taps = adapter.prefill(
            prompt_ids,
            tail=tap_tail,
            reserve_tokens=max_tokens + spec.block_size,
            restored_cache=restored_cache,
            restored_length=restored_length,
            restored_logits=restored_logits,
            abort_check=abort_check,
            on_prompt_prefilled=on_prompt_prefilled,
            gdn_boundary_sink=gdn_boundary_sink,
            gdn_boundary_edges=gdn_boundary_edges,
            prefill_callback=prefill_callback,
            prefill_started_s=eff_prefill_started_s,
            on_tap_chunk=stream_tap_cb,
        )
    except _BlockDraftAborted:
        total_s = time.perf_counter() - started_all
        _emit_prefill_cancelled()
        return BlockDraftGenerationResult(
            tokens=[],
            text="",
            finish_reason="cancelled",
            prompt_tokens=len(prompt_ids),
            generated_tokens=0,
            ttft_s=round(total_s, 6),
            prefill_s=round(time.perf_counter() - prefill_started, 6),
            decode_s=0.0,
            total_s=round(total_s, 6),
            tokens_per_second=0.0,
            rounds=0,
            accepted_drafts=0,
            accepted_per_round=0.0,
            tokens_per_round=0.0,
            accepted_histogram=[0] * (spec.drafts_per_block + 1),
            propose_ms_per_round=0.0,
            verify_ms_per_round=0.0,
            commit_ms_per_round=0.0,
            propose_s=0.0,
            verify_s=0.0,
            commit_s=0.0,
            native_propose_rounds=0,
            compiled_propose_rounds=0,
            eager_propose_rounds=0,
            native_verify_rounds=0,
            compiled_verify_rounds=0,
            eager_verify_rounds=0,
            exactness_class=exactness,
            block_size=int(spec.block_size),
            head=spec.head.value,
            quant_bits=quant_bits,
            vision_active=vision_splice is not None,
            rope_delta=adapter.rope_delta,
            smode_receipt=(
                smode_session.receipt()
                if smode_session is not None and callable(getattr(smode_session, "receipt", None))
                else None
            ),
            extra={
                "prefill_cancelled": True,
                "prefill_tokens_completed": int(adapter.prefill_tokens_completed),
                "prefill_total_steps": int(adapter.prefill_chunks_total),
                "prefill_native_steps": getattr(adapter, "prefill_native_steps", None),
                "prefill_routes": getattr(getattr(adapter, "prefill_coverage", None), "routes", None),
                "prefill_capture_skip": {
                    "enabled": bool(capture_skip_flag or bounded_window is not None),
                    "bounded_ring_tail": bounded_window,
                    "tap_tail": int(tap_tail),
                    "chunks_total": int(adapter.prefill_chunks_total),
                    "chunks_tap_skipped": int(adapter.prefill_chunks_tap_skipped),
                    "chunks_logits_dropped": int(adapter.prefill_chunks_logits_dropped),
                    "tap_rows_captured": int(adapter.prefill_tap_rows_captured),
                    "tap_rows_skipped": int(adapter.prefill_tap_rows_skipped),
                },
                **_base_draft_telemetry(
                    counts={},
                    avg_acc=0.0,
                    draft_ms_rd=0.0,
                    verify_ms_rd=0.0,
                    timing_fused=False,
                ),
                "thinking_guard": guard.summary() if guard is not None else {},
            },
        )
    except BaseException:
        _emit_prefill_cancelled()
        raise
    first_token = _sample_single_row(last_logits, draft_sampler, rng, controls=controls)
    prefill_s = time.perf_counter() - prefill_started
    ttft_s = time.perf_counter() - started_all
    if prefill_callback is not None:
        try:
            wall_elapsed_s = max(0.0, time.perf_counter() - eff_prefill_started_s)
            new_tokens = max(0, int(len(prompt_ids)) - int(eff_restored_len))
            wall_tok_s = (
                float(new_tokens) / wall_elapsed_s
                if wall_elapsed_s > 0.0 and new_tokens > 0
                else None
            )
            compute_elapsed = max(0.0, float(prefill_s))
            compute_tok_s = (
                float(new_tokens) / compute_elapsed
                if compute_elapsed > 0.0 and new_tokens > 0
                else None
            )
            prefill_callback(
                {
                    "phase": "completed",
                    "prefill_time_s": float(compute_elapsed),
                    "prompt_eval_time_s": float(compute_elapsed),
                    "prompt_tokens": int(len(prompt_ids)),
                    "tokens_done": int(len(prompt_ids)),
                    "tokens_total": int(len(prompt_ids)),
                    "cached_tokens": int(eff_restored_len),
                    "new_prefill_tokens": int(new_tokens),
                    "elapsed_s": float(wall_elapsed_s),
                    "started_s": float(eff_prefill_started_s),
                    "prefill_tok_s": (
                        compute_tok_s if compute_tok_s is not None else wall_tok_s
                    ),
                    "prefill_compute_tok_s": compute_tok_s,
                    "prefill_wall_tok_s": wall_tok_s,
                    "cache_hit": bool(eff_restored_len > 0),
                    "cache_source": eff_cache_source,
                    "ssd_cache_hit": bool(ssd_cache_hit),
                    "ssd_cached_tokens": int(ssd_cached_tokens),
                    "ssd_restore_s": float(ssd_restore_s),
                    "ssd_suffix_tokens": int(new_tokens) if ssd_cache_hit else 0,
                }
            )
        except Exception:
            pass

    _cb_raised_excs: list[BaseException] = []
    _raw_token_callback = token_callback
    if _raw_token_callback is not None:

        def _tracked_token_callback(chunk: list[int]) -> None:
            try:
                _raw_token_callback(chunk)
            except BaseException as exc:
                _cb_raised_excs.append(exc)
                raise

        token_callback = _tracked_token_callback

    def _hand_back_one_copy_cache() -> None:
        from ..one_copy import one_copy_store

        if not one_copy_store(rt):
            return
        try:
            adapter.demote_final_cache(last_token=None)
        except Exception as exc:
            import sys

            print(
                "[mtplx] one-copy hand-back on a cancelled block-draft answer failed "
                f"({exc}); its lease will not be served",
                file=sys.stderr,
            )

    tokens: list[int] = [int(first_token)]
    stopped = int(first_token) in stop_ids
    if guard is not None:
        guard.observe(tokens)
    if token_callback is not None and not stopped:
        try:
            token_callback([int(first_token)])
        except BaseException as exc:
            if any(exc is cb_exc for cb_exc in _cb_raised_excs):
                _hand_back_one_copy_cache()
            raise

    propose_native_start = drafter_rt.propose_native
    propose_compiled_start = drafter_rt.propose_compiled
    propose_eager_start = drafter_rt.propose_eager
    propose_site_fb_start = _snapshot_site_fallback(getattr(drafter_rt, "_site", None))

    rounds = 0
    accepted_counts: list[int] = []
    width_counts: dict[int, int] = {}
    tree_rounds = 0
    tree_lookup_hits = 0
    tree_lookup_accepted = 0
    tree_skipped_propose_rounds = 0
    prompt_copy = None
    copy_disabled = "tree" if tree_active else "proposal_route"
    tree_last_retained_mask_u32: int | None = None
    history_tail: list[int] = (
        [int(t) for t in prompt_ids[-8192:]] + [int(first_token)]
        if tree_active
        else []
    )
    propose_s = 0.0
    verify_s = 0.0
    fused_round_s = 0.0
    commit_s = 0.0
    bonus_tokens = 0
    correction_tokens = 0
    pacing_delay_fn = _resolve_pacing_delay_fn()
    decode_started = time.perf_counter()

    candidates_arg = (
        draft_sampler.top_k if draft_sampler.top_k > 0 else min(64, spec.vocab_size)
    )
    resolved_cand_width = (
        None if draft_sampler.greedy else drafter_rt._resolve_width(candidates_arg)
    )
    sampled_read_plan = (
        None if draft_sampler.greedy else adapter._resolve_read_plan(draft_sampler)
    )
    can_fused_round_sampled = (
        not draft_sampler.greedy
        and sampled_read_plan is not None
        and sampled_read_plan != GREEDY_STEP_READ_PLAN
        and resolved_cand_width is not None
        and 1 <= int(resolved_cand_width) <= 64
        and drafter_rt._fused_kernels_enabled
        and mx.metal.is_available()
    )
    has_ring_context = (
        int(prompt_taps.shape[0]) > 0
        or streamed_tap_rows > 0
        or (stream_ring is not None and int(getattr(stream_ring, "held", 0)) > 0)
        or (
            restored_ring is not None
            and (
                _packed_ring_covers_length(restored_ring, int(restored_length))
                or (
                    int(getattr(restored_ring, "start", 0)) < int(restored_length)
                    <= int(getattr(restored_ring, "end", 0))
                    and int(getattr(restored_ring, "held", 0)) > 0
                )
            )
        )
    )
    # Monolithic block_draft.round cannot trace an SSD sidecar gather inside mx.compile
    # because draft block_ids are symbolic until after propose while sidecar lookup calls
    # host np.asarray() at PLE layer 2 (qwen4_exp.py). Until Layer-0..1 split-CB lands,
    # SSD sidecar runs native block_draft.propose + split=128/spin_lead/overlapped
    # block_draft.verify. When _gpu_ple_table is attached, _needs_qwen4_sidecar_aux is False.
    can_fused_round = (
        (not tree_active)
        and (
            (draft_sampler.greedy and not penalties_active)
            or can_fused_round_sampled
        )
        and adapter._can_compile_verify
        and adapter.is_widened
        and adapter._deferred_gdn_enabled
        and drafter_rt._compiled_enabled
        and spec.context_window is not None
        and has_ring_context
        and not _needs_qwen4_sidecar_aux(adapter.text_model)
        and mx.default_device() == mx.gpu
        and _env_flag(_FUSED_ROUND_ENV, default=True)
    )

    causal_drafter = all(layer.causal for layer in spec.layers)
    ctx_bucket = "long" if len(prompt_ids) >= 2048 else "short"
    batched_accept_on = (not penalties_active) and _env_flag(_BATCHED_ACCEPT_ENV, default=True)
    fused_sampled_accept_on = batched_accept_on and _env_flag(
        _FUSED_SAMPLED_ACCEPT_ENV, default=True
    )
    batched_accept_rounds = 0
    fused_sampled_accept_rounds = 0
    sampled_accept_spec: tuple[float, int] | None = (
        (
            float(draft_sampler.top_p) if sampled_read_plan[2] else 1.0,
            int(spec.vocab_size),
        )
        if (
            not draft_sampler.greedy
            and fused_sampled_accept_on
            and sampled_read_plan is not None
            and sampled_read_plan != GREEDY_STEP_READ_PLAN
        )
        else None
    )
    # Lossless greedy stays fixed M=block_size (Class A bit-identical to M=1 AR)
    # on M5+ NAX Macs unless MTPLX_BLOCK_DRAFT_WIDTH, MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH,
    # MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES or the drafter table names a width.
    # Dense (non-widened) S-Mode defaults to M=4 when depth candidates are unset
    # so 27B-class models avoid ~90 ms/rd fixed M=8 and engage small_batch_dense_verify_scope.
    env_depth_cands_on = parsed_env_cands is not None and int(spec.block_size) >= 4
    dense_smode_default_m4 = bool(
        explicit_draft_width is None
        and not adaptive_width_on
        and parsed_env_cands is None
        and not adapter.is_widened
        and not adapter.is_nemochonk
        and smode_session is not None
        and int(spec.block_size) >= 6
        and _env_flag(_DYNAMIC_WIDTH_ENV, default=True)
    )
    default_pin_width = table_width or (4 if dense_smode_default_m4 else None)
    dynamic_width_on = (
        explicit_draft_width is None
        and (
            (adaptive_width_on and int(spec.block_size) >= 4)
            or env_depth_cands_on
            or default_pin_width is not None
            or (
                int(spec.block_size) >= 6
                and adapter.is_widened
                and ((smode_session is not None and causal_drafter) or not draft_sampler.greedy)
                and _env_flag(_DYNAMIC_WIDTH_ENV, default=True)
            )
        )
    )
    prior_base_m4_ms = (
        (DEFAULT_BASE_M4_MS if smode_session is not None else 16.0)
        if adapter.is_widened
        else 56.0
    )
    prior_per_row_ms = (
        (DEFAULT_PER_ROW_MS if smode_session is not None else 0.90)
        if adapter.is_widened
        else 8.5
    )
    depth_ctrl: CausalDepthController | None = None
    ema_width_sel: AcceptanceEmaWidthSelector | None = None
    if dynamic_width_on and causal_drafter and causal_depth_controller_enabled():
        shared_stats = get_shared_depth_stats(
            rt,
            mode_tag="smode" if smode_session is not None else "lossless",
            block_size=int(spec.block_size),
            greedy=draft_sampler.greedy,
            base_m4_ms=prior_base_m4_ms,
            per_row_ms=prior_per_row_ms,
        )
        depth_ctrl = CausalDepthController(
            shared_stats,
            block_size=int(spec.block_size),
            candidates=(default_pin_width,) if default_pin_width is not None else None,
            fused_round=can_fused_round,
        )
        if (
            int(restored_length) > 0
            and len(depth_ctrl.candidates) >= 2
            and 4 in depth_ctrl.candidates
        ):
            # Warm multi-turn follow-ups (short tool calls, summaries) often drop
            # to 2.3..2.9 tok/rd right after a high-accept turn. Start on w=4 for
            # 4 rounds to sample actual turn acceptance before promoting to w=8.
            depth_ctrl._anchor_width = 4
            depth_ctrl._anchor_dwell_rounds = max(
                0, int(depth_ctrl._min_dwell_rounds) - 4
            )
    elif dynamic_width_on and (
        adaptive_width_on or env_depth_cands_on or default_pin_width is not None
    ):
        ema_width_sel = AcceptanceEmaWidthSelector(
            block_size=int(spec.block_size),
            candidates=(default_pin_width,) if default_pin_width is not None else None,
            base_m4_ms=prior_base_m4_ms,
            per_row_ms=prior_per_row_ms,
        )
    width_ema_key = ("smode" if smode_session is not None else "lossless", ctx_bucket)
    width_ema_store = getattr(rt, _WIDTH_EMA_ATTR, None)
    if not isinstance(width_ema_store, dict):
        width_ema_store = {}
        try:
            setattr(rt, _WIDTH_EMA_ATTR, width_ema_store)
        except Exception:
            pass
    width_ema = width_ema_store.get(width_ema_key)
    if not isinstance(width_ema, dict):
        is_long = ctx_bucket == "long"
        width_ema = {
            "r4": (15.5 if is_long else 14.5) if smode_session is not None else (17.0 if is_long else 16.0),
            "r8": (17.5 if is_long else 16.5) if smode_session is not None else (19.2 if is_long else 18.2),
            "r4_seen": False,
            "v4": (13.7 if is_long else 12.7) if smode_session is not None else (15.2 if is_long else 14.2),
            "v8": (15.3 if is_long else 14.3) if smode_session is not None else (17.0 if is_long else 16.0),
            "p4": 1.80,
            "p8": 2.20,
            "v4_seen": False,
        }
        width_ema_store[width_ema_key] = width_ema
    accept_s_ema = 3.6
    accept_f_ema = 1.2
    p_hat = 0.75
    consec_full_short = 0
    prev_verify_width = int(spec.block_size)

    can_fused_obs_propose = (
        (spec.context_window is not None or pre_has_sliding_layers)
        and drafter_rt._compiled_enabled
        and has_ring_context
        and mx.default_device() == mx.gpu
    )

    ring: Any | None = stream_ring
    last_taps_3d: mx.array | None = None
    last_pos: int = 0
    last_committed_keep: int = 0
    pending_obs: tuple[mx.array, int, int] | None = None
    want_ring_headroom = (
        int(spec.block_size)
        if (can_fused_round or can_fused_obs_propose or (spec.context_window is None and pre_has_sliding_layers and drafter_rt._compiled_enabled))
        else 0
    )
    want_ring_cap = (
        int(spec.context_window) + want_ring_headroom
        if spec.context_window is not None
        else None
    )

    if (
        (len(tokens) < max_tokens and not stopped)
        or capture_final_state
        or (
            on_prompt_ring_ready is not None
            and (int(prompt_taps.shape[0]) > 0 or streamed_tap_rows > 0)
        )
    ):
        prompt_taps_n = int(prompt_taps.shape[0])
        prompt_taps_start = adapter.length - prompt_taps_n
        if ring is None:
            can_reuse_post = (
                int(restored_length) > 0 and prompt_taps_start == int(restored_length)
            )
            ring = _prepare_ring_for_prefix(
                int(restored_length) if can_reuse_post else 0,
                want_ring_headroom,
                want_ring_cap,
            )
        if prompt_taps_n > 0:
            drafter_rt.observe(
                ring,
                prompt_taps,
                position=prompt_taps_start,
                sync=True,
            )
            progress_heartbeat.tick()
        if on_prompt_ring_ready is not None and ring is not None and int(ring.end) == len(prompt_ids):
            try:
                on_prompt_ring_ready(ring)
            except Exception:
                pass
    prompt_taps = None

    if len(tokens) < max_tokens and not stopped:
        from ..batching.v3_scheduler import current_round_context

        assert ring is not None
        anchor = int(first_token)
        overlap_submit_on = _env_flag(_OVERLAP_SUBMIT_ENV, default=True)
        owner_pending = getattr(current_round_context(), "owner_work_pending", None)
        pending_post: Callable[[], None] | None = None
        cb_error: list[BaseException] = []

        def _flush_pending_post() -> None:
            nonlocal pending_post
            fn_post = pending_post
            if fn_post is None:
                return
            pending_post = None
            try:
                fn_post()
            except BaseException as exc:
                if not cb_error:
                    cb_error.append(exc)

        def _run_steered_step(pos_now: int, cur_anchor: int) -> tuple[int, bool]:
            nonlocal verify_s
            t_steer = time.perf_counter()
            step_fn = getattr(adapter, "step_single_steered", None)
            if callable(step_fn):
                row_logits, row_tap = step_fn(cur_anchor, greedy=draft_sampler.greedy)
            else:
                _s_step = adapter.verify(
                    [cur_anchor],
                    sampler=draft_sampler,
                    committed_tokens=len(tokens),
                    should_stop=abort_check,
                )
                adapter.commit(1, committed_tokens=len(tokens))
                row_logits = (
                    _s_step.logits[0] if _s_step.logits.ndim >= 2 else _s_step.logits
                )
                row_tap = _s_step.taps[:1] if _s_step.taps is not None else None
            verify_s += time.perf_counter() - t_steer
            if ring is not None and row_tap is not None:
                drafter_rt.observe(ring, row_tap, position=pos_now, sync=False)
            overlay = guard.overlay_for(tokens) if guard is not None else None
            if controls is not None:
                controls.catch_up(tokens)
            tok_int = _sample_single_row(
                row_logits,
                draft_sampler,
                rng,
                penalty_overlay=overlay,
                token_counts=Counter(tokens) if (penalties_active and tokens) else None,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                controls=controls,
            )
            tokens.append(tok_int)
            if tree_active:
                history_tail.append(tok_int)
                if len(history_tail) > 16384:
                    history_tail[:] = history_tail[-8192:]
            is_stop = tok_int in stop_ids
            if not is_stop and token_callback is not None:
                token_callback([tok_int])
            if guard is not None:
                guard.observe(tokens)
            progress_heartbeat.tick()
            return tok_int, is_stop

        _demote_on_cb_exc = False
        try:
            if can_fused_round:
                copy_disabled = "fused_round"
                block_size = int(spec.block_size)
                tap_dim = len(spec.tap_layers) * int(adapter.hidden_size)
                tap_dtype = ring.dtype
                last_taps_3d = (
                    None
                    if tap_unpad_on
                    else mx.zeros((1, block_size, tap_dim), dtype=tap_dtype)
                )
                if last_taps_3d is not None:
                    mx.eval(last_taps_3d)
                last_pos = int(ring.end)
                m8_seal_attempts = 0
                seal_attempts: dict[int, int] = {}
                seal_candidates: tuple[int, ...] = ()
                if depth_ctrl is not None and len(depth_ctrl.candidates) >= 2:
                    _sc: list[int] = []
                    order = (4, 8, block_size) if int(restored_length) > 0 else (block_size, 8, 4)
                    for _cw in order:
                        if _cw in depth_ctrl.candidates and _cw not in _sc:
                            _sc.append(_cw)
                    seal_candidates = tuple(_sc)
                const_fused_width: int | None = None
                if explicit_draft_width is not None:
                    const_fused_width = int(explicit_draft_width)
                elif depth_ctrl is not None and len(depth_ctrl.candidates) == 1:
                    const_fused_width = int(depth_ctrl.candidates[0])
                elif ema_width_sel is not None and len(ema_width_sel.candidates) == 1:
                    const_fused_width = int(ema_width_sel.candidates[0])
                elif not dynamic_width_on:
                    const_fused_width = int(block_size)
                pinned_depth_ctrl = depth_ctrl is not None and len(depth_ctrl.candidates) == 1
                prefetched_rng: tuple[
                    int, int, bool, mx.array, mx.array | None, mx.array | None
                ] | None = None
                sampler_params_arr = None
                sampler_cfg = None
                if not draft_sampler.greedy:
                    nucleus_flag = 1.0 if (spec.head is not ProposalHead.PAIRWISE) else 0.0
                    sampler_params_arr = mx.array(
                        [
                            1.0 / max(float(draft_sampler.temperature), 1e-6),
                            float(draft_sampler.top_p),
                            nucleus_flag,
                        ],
                        dtype=mx.float32,
                    )
                    mx.eval(sampler_params_arr)
                    sampler_cfg = _to_sampler_config(draft_sampler)

                def _prefetch_next_rng(p_w: int, v_w: int, want_fa: bool) -> None:
                    nonlocal prefetched_rng
                    if prefetched_rng is not None:
                        return
                    u_dr = rng.random(p_w - 1).astype(np.float32)
                    u_arr = mx.array(u_dr, dtype=mx.float32)
                    ua = (
                        mx.array(rng.random(v_w - 1).astype(np.float32), dtype=mx.float32)
                        if want_fa
                        else None
                    )
                    us = (
                        mx.array(rng.random(1).astype(np.float32), dtype=mx.float32)
                        if want_fa
                        else None
                    )
                    prefetched_rng = (p_w, v_w, want_fa, u_arr, ua, us)

                def _record_fused_stats(
                    r_num: int,
                    vw: int,
                    acc: int,
                    dt_s: float,
                    pos_val: int,
                    extra_tok: int | None,
                    next_tok: int,
                    route_val: str,
                    probe_flag: bool,
                    emit_chunk: list[int],
                    defer_depth_obs: bool,
                ) -> None:
                    nonlocal bonus_tokens, correction_tokens
                    nonlocal accept_s_ema, accept_f_ema, p_hat, consec_full_short
                    if token_callback is not None and emit_chunk:
                        token_callback(emit_chunk)
                    accepted_counts.append(acc)
                    if acc >= (vw - 1):
                        bonus_tokens += 1
                    else:
                        correction_tokens += 1
                    if r_num == 1 and vw == block_size:
                        if acc >= 5:
                            accept_s_ema, accept_f_ema = 6.5, 0.8
                            p_hat = accept_s_ema / (accept_s_ema + accept_f_ema)
                        elif acc <= 3:
                            accept_s_ema, accept_f_ema = 2.5 + float(acc), 2.0
                            p_hat = accept_s_ema / (accept_s_ema + accept_f_ema)
                        else:
                            accept_s_ema, accept_f_ema, p_hat = _update_censored_accept_ema(
                                accept_s_ema, accept_f_ema, acc, vw
                            )
                    else:
                        accept_s_ema, accept_f_ema, p_hat = _update_censored_accept_ema(
                            accept_s_ema, accept_f_ema, acc, vw
                        )
                    if vw == 4:
                        if acc >= 3:
                            consec_full_short += 1
                        else:
                            consec_full_short = 0
                    else:
                        consec_full_short = 0
                    if defer_depth_obs and depth_ctrl is not None:
                        depth_ctrl.observe(
                            verify_width=vw,
                            accepted=acc,
                            round_ms=dt_s * 1000.0,
                            context_tokens=pos_val,
                            extra_draft_token=extra_tok,
                            emitted_token=next_tok,
                            record_cost=(route_val == "native"),
                            is_probe=probe_flag,
                        )
                    elif dynamic_width_on and depth_ctrl is None and ema_width_sel is None and route_val == "native":
                        rd_ms = dt_s * 1000.0
                        if vw == 4 and 4.0 <= rd_ms <= 45.0:
                            width_ema["r4"] = 0.85 * float(width_ema.get("r4", 14.5)) + 0.15 * rd_ms
                            width_ema["r4_seen"] = True
                        elif vw == 8 and 6.0 <= rd_ms <= 60.0:
                            width_ema["r8"] = 0.85 * float(width_ema.get("r8", 16.5)) + 0.15 * rd_ms

                while len(tokens) < max_tokens and not stopped:
                    if abort_check is not None and abort_check():
                        aborted = True
                        break
                    if guard is not None and guard.steering_active:
                        if pending_post is not None:
                            _flush_pending_post()
                            if cb_error:
                                raise cb_error[0]
                        if last_taps_3d is not None and last_committed_keep > 0:
                            ring.end = int(last_pos)
                            if ring.start > ring.end:
                                ring.start = max(
                                    0, ring.end - int(ring.window or ring.capacity)
                                )
                            drafter_rt.observe(
                                ring,
                                last_taps_3d[0, :last_committed_keep],
                                position=last_pos,
                                sync=False,
                            )
                            last_committed_keep = 0
                        prefetched_rng = None
                        anchor, stopped = _run_steered_step(int(adapter.length), anchor)
                        last_pos = int(ring.end)
                        last_committed_keep = 0
                        if tap_unpad_on:
                            last_taps_3d = None
                        continue
                    position = int(adapter.length)
                    remaining = max_tokens - len(tokens)
                    verify_width = (
                        int(explicit_draft_width)
                        if explicit_draft_width is not None
                        else block_size
                    )
                    is_depth_probe = False
                    if explicit_draft_width is not None:
                        pass
                    elif depth_ctrl is not None:
                        verify_width, is_depth_probe = depth_ctrl.choose_width(
                            context_tokens=position,
                            remaining_tokens=remaining,
                        )
                        if seal_candidates:
                            for _sw in seal_candidates:
                                if _sw == verify_width:
                                    continue
                                if remaining <= _sw:
                                    continue
                                if _sw < block_size and remaining < 32:
                                    continue
                                _att = seal_attempts.get(_sw, 0)
                                if _att >= 4:
                                    continue
                                if adapter.should_seal_full_width_first(
                                    drafter_rt=drafter_rt,
                                    ring=ring,
                                    candidates=candidates_arg,
                                    committed_tokens=len(tokens),
                                    read_plan=sampled_read_plan,
                                    accept_spec=sampled_accept_spec,
                                    target_width=_sw,
                                    propose_width=depth_ctrl.propose_width_for(_sw),
                                    tap_unpad=tap_unpad_on,
                                ):
                                    verify_width = _sw
                                    is_depth_probe = False
                                    seal_attempts[_sw] = _att + 1
                                    break
                    elif ema_width_sel is not None:
                        verify_width = ema_width_sel.choose_width(
                            remaining_tokens=remaining
                        )
                    elif (
                        dynamic_width_on
                        and causal_drafter
                        and int(spec.block_size) == 8
                        and rounds >= 1
                    ):
                        if consec_full_short >= 3 and remaining > 4:
                            verify_width = block_size
                            consec_full_short = 0
                            accept_s_ema = max(accept_s_ema, 6.5)
                            accept_f_ema = min(accept_f_ema, 0.8)
                            p_hat = accept_s_ema / (accept_s_ema + accept_f_ema)
                        else:
                            verify_width = _choose_adaptive_round_width(
                                p_hat,
                                cost_4=float(width_ema.get("r4", 14.5)),
                                cost_8=float(width_ema.get("r8", 16.5)),
                                remaining_tokens=remaining,
                                allow_tail_short=bool(width_ema.get("r4_seen", False)),
                                current_width=prev_verify_width,
                                hysteresis=0.04,
                            )
                        if (
                            verify_width < block_size
                            and remaining > block_size
                            and m8_seal_attempts < 4
                            and adapter.should_seal_full_width_first(
                                drafter_rt=drafter_rt,
                                ring=ring,
                                candidates=candidates_arg,
                                committed_tokens=len(tokens),
                                read_plan=sampled_read_plan,
                                accept_spec=sampled_accept_spec,
                                target_width=block_size,
                                tap_unpad=tap_unpad_on,
                            )
                        ):
                            verify_width = block_size
                            m8_seal_attempts += 1
                    propose_width = (
                        verify_width
                        if explicit_draft_width is not None
                        else (
                            depth_ctrl.propose_width_for(verify_width)
                            if depth_ctrl is not None
                            else verify_width
                        )
                    )
                    prev_verify_width = verify_width
                    if last_taps_3d is None:
                        last_taps_3d = mx.zeros((1, verify_width, tap_dim), dtype=tap_dtype)
                        mx.eval(last_taps_3d)
                    else:
                        last_taps_3d = _normalize_fused_prev_taps(
                            last_taps_3d,
                            verify_width,
                            last_committed_keep=last_committed_keep,
                            tap_unpad_on=tap_unpad_on,
                        )
                    width_counts[verify_width] = width_counts.get(verify_width, 0) + 1
                    extra_draft_token: int | None = None
                    if not overlap_submit_on and pending_post is not None:
                        _flush_pending_post()
                        if cb_error:
                            raise cb_error[0]
                    t_rd = time.perf_counter()
                    if draft_sampler.greedy:
                        _round_on_submit = (
                            _flush_pending_post
                            if (overlap_submit_on and pending_post is not None)
                            else None
                        )
                        block_ids, greedy_ids, greedy_bad, new_taps, _route = (
                            adapter.fused_round_greedy(
                                drafter_rt=drafter_rt,
                                ring=ring,
                                prev_taps_3d=last_taps_3d,
                                prev_pos=last_pos,
                                anchor=anchor,
                                pos=position,
                                candidates=candidates_arg,
                                committed_tokens=len(tokens),
                                verify_width=verify_width,
                                propose_width=propose_width,
                                on_submitted=_round_on_submit,
                                should_stop=abort_check,
                            )
                        )
                        if pending_post is not None:
                            _flush_pending_post()
                        if cb_error:
                            raise cb_error[0]
                        bad_list = greedy_bad.tolist()
                        if any(bad_list) if isinstance(bad_list, list) else bool(bad_list):
                            raise NonFiniteLogitsError("non-finite logits in block_draft.round")
                        block_row = block_ids.tolist()
                        block_list = block_row[0] if block_row and isinstance(block_row[0], list) else block_row
                        best_row = greedy_ids.tolist()
                        best_list = best_row[0] if best_row and isinstance(best_row[0], list) else best_row
                        active_drafts = block_list[1:verify_width]
                        if len(block_list) > verify_width:
                            extra_draft_token = int(block_list[verify_width])
                        accepted = len(active_drafts)
                        next_token = int(best_list[accepted])
                        for i, d in enumerate(active_drafts):
                            b_tok = int(best_list[i])
                            if int(d) != b_tok:
                                accepted = i
                                next_token = b_tok
                                break
                    else:
                        assert sampled_read_plan is not None
                        assert sampler_params_arr is not None
                        assert sampler_cfg is not None
                        want_fused_accept = bool(fused_sampled_accept_on and verify_width >= 2)
                        if (
                            prefetched_rng is not None
                            and prefetched_rng[0] == propose_width
                            and prefetched_rng[1] == verify_width
                            and prefetched_rng[2] == want_fused_accept
                        ):
                            _, _, _, uniforms_arr, u_acc_pre, u_smp_pre = prefetched_rng
                            prefetched_rng = None
                        else:
                            prefetched_rng = None
                            u_draws = rng.random(propose_width - 1).astype(np.float32)
                            uniforms_arr = mx.array(u_draws, dtype=mx.float32)
                            u_acc_pre = (
                                mx.array(
                                    rng.random(verify_width - 1).astype(np.float32),
                                    dtype=mx.float32,
                                )
                                if want_fused_accept
                                else None
                            )
                            u_smp_pre = (
                                mx.array(rng.random(1).astype(np.float32), dtype=mx.float32)
                                if want_fused_accept
                                else None
                            )
                        _can_prefetch_rng = bool(
                            overlap_submit_on
                            and const_fused_width is not None
                            and want_fused_accept
                            and remaining > 1
                            and propose_width == const_fused_width
                            and verify_width == const_fused_width
                        )
                        if overlap_submit_on and (pending_post is not None or _can_prefetch_rng):
                            if _can_prefetch_rng:
                                _prev_post = pending_post
                                _pf_w = int(const_fused_width)

                                def _round_on_submit_fn(
                                    _pp: Callable[[], None] | None = _prev_post,
                                    _w: int = _pf_w,
                                ) -> None:
                                    if _pp is not None:
                                        _flush_pending_post()
                                    if not cb_error:
                                        _prefetch_next_rng(_w, _w, True)

                                _round_on_submit = _round_on_submit_fn
                            else:
                                _round_on_submit = _flush_pending_post
                        else:
                            _round_on_submit = None
                        (
                            block_ids,
                            cand_ids,
                            q_probs,
                            logits_out,
                            read_out,
                            new_taps,
                            _route,
                            fused_accept,
                        ) = adapter.fused_round_sampled(
                            drafter_rt=drafter_rt,
                            ring=ring,
                            prev_taps_3d=last_taps_3d,
                            prev_pos=last_pos,
                            anchor=anchor,
                            pos=position,
                            candidates=candidates_arg,
                            uniforms=uniforms_arr,
                            sampler_params=sampler_params_arr,
                            read_plan=sampled_read_plan,
                            committed_tokens=len(tokens),
                            verify_width=verify_width,
                            propose_width=propose_width,
                            u_accept=u_acc_pre,
                            u_sample=u_smp_pre,
                            accept_sampler=(draft_sampler if want_fused_accept else None),
                            vocab_size=(int(spec.vocab_size) if want_fused_accept else None),
                            on_submitted=_round_on_submit,
                            should_stop=abort_check,
                        )
                        if pending_post is not None:
                            _flush_pending_post()
                        if cb_error:
                            raise cb_error[0]
                        batched_done = False
                        if fused_accept is not None:
                            dec_arr, ok_arr = fused_accept
                            if bool(ok_arr.item()):
                                accepted, next_token = _read_accept_pair(dec_arr)
                                block_list = np.asarray(block_ids).reshape(-1).tolist()
                                active_drafts = [int(x) for x in block_list[1:verify_width]]
                                if len(block_list) > verify_width:
                                    extra_draft_token = int(block_list[verify_width])
                                batched_accept_rounds += 1
                                fused_sampled_accept_rounds += 1
                                batched_done = True
                        elif (not want_fused_accept) and batched_accept_on and read_out:
                            u_acc = mx.array(
                                rng.random(verify_width - 1).astype(np.float32),
                                dtype=mx.float32,
                            )
                            u_smp = mx.array(
                                rng.random(1).astype(np.float32), dtype=mx.float32
                            )
                            b_res = batched_stochastic_accept_from_step_read(
                                block_ids[0, 1:verify_width],
                                cand_ids,
                                q_probs,
                                read_out,
                                sampled_read_plan,
                                draft_sampler,
                                u_acc,
                                u_smp,
                                vocab_size=spec.vocab_size,
                            )
                            if b_res is not None:
                                dec_arr, _alpha_arr, ok_arr = b_res
                                mx.eval(dec_arr, ok_arr, block_ids)
                                if bool(ok_arr.item()):
                                    dec_list = dec_arr.tolist()
                                    accepted = int(dec_list[0])
                                    next_token = int(dec_list[1])
                                    block_row = block_ids.tolist()
                                    block_list = (
                                        block_row[0]
                                        if block_row and isinstance(block_row[0], list)
                                        else block_row
                                    )
                                    active_drafts = [int(x) for x in block_list[1:verify_width]]
                                    if len(block_list) > verify_width:
                                        extra_draft_token = int(block_list[verify_width])
                                    batched_accept_rounds += 1
                                    batched_done = True
                        if not batched_done:
                            block_row = block_ids.tolist()
                            block_list = block_row[0] if block_row and isinstance(block_row[0], list) else block_row
                            active_drafts = [int(x) for x in block_list[1:verify_width]]
                            if len(block_list) > verify_width:
                                extra_draft_token = int(block_list[verify_width])
                            cand_np = np.asarray(cand_ids, dtype=np.int64)
                            q_np = np.asarray(q_probs, dtype=np.float64)
                            active_q_rows = [
                                SparseDistribution(cand_np[i], q_np[i], spec.vocab_size)
                                for i in range(len(active_drafts))
                            ]
                            if penalties_active:
                                outcome = _accept_verify_step_penalized(
                                    active_drafts,
                                    active_q_rows,
                                    logits_out,
                                    draft_sampler,
                                    rng,
                                    committed_tokens=tokens,
                                    presence_penalty=presence_penalty,
                                    frequency_penalty=frequency_penalty,
                                    controls=controls,
                                )
                            else:
                                p_rows = (
                                    sparse_distributions_from_step_read(
                                        read_out,
                                        sampled_read_plan,
                                        logits_out,
                                        sampler_cfg,
                                    )
                                    if float(draft_sampler.min_p) <= 0.0
                                    else None
                                )
                                if p_rows is None:
                                    p_rows = target_rows(logits_out[0], draft_sampler)
                                outcome = accept_chain(active_drafts, active_q_rows, p_rows, rng)
                            accepted = int(outcome.accepted)
                            next_token = int(outcome.next_token)
                    dt_rd = time.perf_counter() - t_rd
                    verify_s += dt_rd
                    fused_round_s += dt_rd
                    progress_heartbeat.tick()

                    keep = accepted + 1
                    produced = [*active_drafts[:accepted], next_token]
                    emitted_chunk: list[int] = []
                    added = 0
                    for tok in produced:
                        if len(tokens) >= max_tokens:
                            break
                        tok_int = int(tok)
                        tokens.append(tok_int)
                        added += 1
                        if tok_int in stop_ids:
                            stopped = True
                            break
                        emitted_chunk.append(tok_int)
                        if guard is not None:
                            guard.observe(tokens)
                            if guard.steering_active:
                                break

                    rounds += 1
                    if depth_ctrl is not None and not pinned_depth_ctrl:
                        depth_ctrl.observe(
                            verify_width=verify_width,
                            accepted=accepted,
                            round_ms=dt_rd * 1000.0,
                            context_tokens=position,
                            extra_draft_token=extra_draft_token,
                            emitted_token=next_token,
                            record_cost=(_route == "native"),
                            is_probe=is_depth_probe,
                        )
                    elif ema_width_sel is not None:
                        ema_width_sel.observe(
                            verify_width=verify_width,
                            accepted=accepted,
                            round_ms=(dt_rd * 1000.0) if _route == "native" else None,
                        )

                    guard_steering_now = guard is not None and guard.steering_active
                    has_next_round = not stopped and len(tokens) < max_tokens
                    commit_keep = added if (0 < added < keep) else keep
                    t2 = time.perf_counter()
                    adapter.commit(commit_keep, committed_tokens=len(tokens))
                    last_taps_3d = new_taps
                    last_pos = position
                    last_committed_keep = commit_keep
                    ring.end = position + commit_keep
                    if (
                        ring.bounded
                        and ring.window is not None
                        and (ring.end - ring.start) > ring.window
                    ):
                        ring.start = ring.end - ring.window
                    commit_s += time.perf_counter() - t2
                    anchor = int(tokens[-1])

                    _delay_ms = (
                        pacing_delay_fn()
                        if (pacing_delay_fn is not None and has_next_round)
                        else 0.0
                    )
                    if (
                        overlap_submit_on
                        and has_next_round
                        and not guard_steering_now
                        and _delay_ms <= 0.0
                        and not (owner_pending and owner_pending())
                    ):
                        _r_num = rounds
                        _vw = verify_width
                        _acc = accepted
                        _dt = dt_rd
                        _pos = position
                        _etok = extra_draft_token
                        _ntok = next_token
                        _rt_val = _route
                        _prb = is_depth_probe
                        _chunk = emitted_chunk
                        _def_obs = pinned_depth_ctrl

                        def _deferred_post_fn(
                            _r_num: int = _r_num,
                            _vw: int = _vw,
                            _acc: int = _acc,
                            _dt: float = _dt,
                            _pos: int = _pos,
                            _etok: int | None = _etok,
                            _ntok: int = _ntok,
                            _rt_val: str = _rt_val,
                            _prb: bool = _prb,
                            _chunk: list[int] = _chunk,
                            _def_obs: bool = _def_obs,
                        ) -> None:
                            _record_fused_stats(
                                _r_num,
                                _vw,
                                _acc,
                                _dt,
                                _pos,
                                _etok,
                                _ntok,
                                _rt_val,
                                _prb,
                                _chunk,
                                _def_obs,
                            )

                        pending_post = _deferred_post_fn
                    else:
                        _record_fused_stats(
                            rounds,
                            verify_width,
                            accepted,
                            dt_rd,
                            position,
                            extra_draft_token,
                            next_token,
                            _route,
                            is_depth_probe,
                            emitted_chunk,
                            pinned_depth_ctrl,
                        )
                    if _delay_ms > 0.0 and _sleep_pacing_delay(_delay_ms, abort_check):
                        aborted = True
                        break
                _flush_pending_post()
                if cb_error:
                    raise cb_error[0]
            else:
                pending_obs = None
                pending_commit_fn: Callable[[], None] | None = None
                pending_next_length: int | None = None
                is_real_drafter = isinstance(drafter_rt, FastBlockDrafterRuntime)
                is_real_adapter = callable(getattr(adapter, "finalize_pending_verify", None))
                _want_fused_accept_capable = bool(
                    not draft_sampler.greedy
                    and fused_sampled_accept_on
                    and adapter._can_compile_verify
                    and (
                        (
                            sampled_read_plan is not None
                            and sampled_read_plan != GREEDY_STEP_READ_PLAN
                        )
                        or adapter.is_nemochonk
                    )
                )
                can_gpu_chain_propose = bool(
                    is_real_drafter
                    and not tree_active
                    and (
                        draft_sampler.greedy
                        or (
                            1 <= int(drafter_rt._resolve_width(candidates_arg)) <= 64
                            and (
                                _want_fused_accept_capable
                                or adapter.is_nemochonk
                            )
                        )
                    )
                )
                nf_sampler_params_arr: mx.array | None = None
                if (
                    can_gpu_chain_propose
                    and can_fused_obs_propose
                    and adapter.is_widened
                    and adapter._can_compile_verify
                    and exactness != "smode_extreme"
                ):
                    prompt_copy, copy_disabled = _linear_prompt_copy(
                        rt, adapter, int(resolved_cand_width or 0), 8 in early_depth_candidates
                    )
                if can_gpu_chain_propose and not draft_sampler.greedy:
                    _nf_nuc = 1.0 if (spec.head is not ProposalHead.PAIRWISE) else 0.0
                    _nf_params = [
                        1.0 / max(float(draft_sampler.temperature), 1e-6),
                        float(draft_sampler.top_p),
                        _nf_nuc,
                    ]
                    if float(draft_sampler.min_p) > 0.0:
                        _nf_params.append(float(draft_sampler.min_p))
                    nf_sampler_params_arr = mx.array(_nf_params, dtype=mx.float32)
                    mx.eval(nf_sampler_params_arr)
                nf_prefetched_rng: tuple[
                    int, int, bool, mx.array, mx.array | None, mx.array | None
                ] | None = None

                def _nf_prefetch_rng(p_w: int, v_w: int, want_fa: bool) -> None:
                    nonlocal nf_prefetched_rng
                    if nf_prefetched_rng is not None or p_w < 2:
                        return
                    u_arr = mx.array(rng.random(p_w - 1).astype(np.float32), dtype=mx.float32)
                    ua = (
                        mx.array(rng.random(v_w - 1).astype(np.float32), dtype=mx.float32)
                        if (want_fa and v_w >= 2)
                        else None
                    )
                    us = (
                        mx.array(rng.random(1).astype(np.float32), dtype=mx.float32)
                        if (want_fa and v_w >= 2)
                        else None
                    )
                    nf_prefetched_rng = (p_w, v_w, want_fa, u_arr, ua, us)

                def _flush_pending_commit() -> None:
                    nonlocal pending_commit_fn, pending_next_length
                    fn_c = pending_commit_fn
                    if fn_c is None:
                        return
                    pending_commit_fn = None
                    pending_next_length = None
                    fn_c()

                try:
                    while len(tokens) < max_tokens and not stopped:
                        if abort_check is not None and abort_check():
                            _flush_pending_commit()
                            aborted = True
                            break
                        if guard is not None and guard.steering_active:
                            _flush_pending_commit()
                            if pending_post is not None:
                                _flush_pending_post()
                                if cb_error:
                                    raise cb_error[0]
                            if pending_obs is not None:
                                p_taps, p_pos, p_keep = pending_obs
                                pending_obs = None
                                if int(ring.end) > int(p_pos):
                                    ring.end = int(p_pos)
                                drafter_rt.observe(
                                    ring, p_taps[:p_keep], position=p_pos, sync=False
                                )
                            nf_prefetched_rng = None
                            anchor, stopped = _run_steered_step(
                                int(adapter.length), anchor
                            )
                            continue
                        cur_ctx_len = (
                            pending_next_length
                            if pending_next_length is not None
                            else int(adapter.length)
                        )
                        verify_width = (
                            int(explicit_draft_width)
                            if explicit_draft_width is not None
                            else int(spec.block_size)
                        )
                        is_depth_probe = False
                        if explicit_draft_width is not None:
                            pass
                        elif depth_ctrl is not None:
                            verify_width, is_depth_probe = depth_ctrl.choose_width(
                                context_tokens=cur_ctx_len,
                                remaining_tokens=max_tokens - len(tokens),
                            )
                        elif ema_width_sel is not None:
                            verify_width = ema_width_sel.choose_width(
                                remaining_tokens=max_tokens - len(tokens)
                            )
                        elif dynamic_width_on and int(spec.block_size) == 8 and rounds >= 1:
                            if consec_full_short >= 3 and (max_tokens - len(tokens)) > 4:
                                verify_width = int(spec.block_size)
                                consec_full_short = 0
                                accept_s_ema = max(accept_s_ema, 6.5)
                                accept_f_ema = min(accept_f_ema, 0.8)
                                p_hat = accept_s_ema / (accept_s_ema + accept_f_ema)
                            else:
                                p4_ms = (
                                    float(width_ema.get("p4", 1.80))
                                    if causal_drafter
                                    else float(width_ema.get("p8", 2.20))
                                )
                                p8_ms = float(width_ema.get("p8", 2.20))
                                verify_width = _choose_adaptive_round_width(
                                    p_hat,
                                    cost_4=p4_ms + float(width_ema.get("v4", 12.7)),
                                    cost_8=p8_ms + float(width_ema.get("v8", 14.3)),
                                    remaining_tokens=max_tokens - len(tokens),
                                    allow_tail_short=bool(width_ema.get("v4_seen", False)),
                                    current_width=prev_verify_width,
                                    hysteresis=0.04,
                                )
                        prev_verify_width = verify_width
                        if explicit_draft_width is not None:
                            propose_width = verify_width if causal_drafter else int(spec.block_size)
                        elif depth_ctrl is not None and causal_drafter:
                            propose_width = depth_ctrl.propose_width_for(verify_width)
                        else:
                            propose_width = verify_width if causal_drafter else int(spec.block_size)
                        # On non-causal drafters (e.g. Nano DFlash2, block_size=16) with
                        # verify_width < propose_width, run full 16-row attention for exact
                        # bidirectional context, then slice BEFORE lm_head so we project only
                        # the draft rows actually verified (15 -> 5 rows at M=6 = 3x faster).
                        _need_extra_probe = bool(
                            depth_ctrl is not None
                            and len(getattr(depth_ctrl, "candidates", ())) > 1
                        )
                        propose_out_drafts: int | None = (
                            min(
                                propose_width - 1,
                                verify_width if _need_extra_probe else verify_width - 1,
                            )
                            if (
                                not causal_drafter
                                and propose_width > verify_width
                                and not tree_active
                                and verify_width >= 2
                            )
                            else None
                        )
                        _prop_rng_width = (
                            propose_out_drafts + 1
                            if propose_out_drafts is not None
                            else propose_width
                        )

                        t0 = time.perf_counter()
                        want_anchor_prefetch = bool(adapter._has_ssd_ple)
                        anchor_prefetched = False
                        _cur_anchor = anchor
                        _want_fa_now = bool(
                            _want_fused_accept_capable
                            and verify_width >= 2
                        )
                        _const_nf_w = bool(
                            explicit_draft_width is not None
                            or (depth_ctrl is not None and len(depth_ctrl.candidates) == 1)
                            or (ema_width_sel is not None and len(ema_width_sel.candidates) == 1)
                            or (
                                depth_ctrl is None
                                and ema_width_sel is None
                                and not dynamic_width_on
                            )
                        )
                        _can_pre_rng = bool(
                            can_gpu_chain_propose
                            and not draft_sampler.greedy
                            and overlap_submit_on
                            and _const_nf_w
                            and (max_tokens - len(tokens)) > 1
                        )
                        _pre_pw = _prop_rng_width
                        _pre_vw = verify_width
                        _propose_hk_ran = False

                        def _propose_housekeeping(
                            _anc: int = _cur_anchor,
                            _want_anc: bool = want_anchor_prefetch,
                            _do_rng: bool = _can_pre_rng,
                            _pw: int = _pre_pw,
                            _vw: int = _pre_vw,
                            _wfa: bool = _want_fa_now,
                        ) -> None:
                            nonlocal anchor_prefetched, _propose_hk_ran
                            if _propose_hk_ran:
                                return
                            _propose_hk_ran = True
                            try:
                                _flush_pending_commit()
                                if _want_anc and not anchor_prefetched:
                                    anchor_prefetched = True
                                    adapter.prefetch_ple_anchor(_anc)
                                if _do_rng:
                                    _nf_prefetch_rng(_pw, _vw, _wfa)
                                progress_heartbeat.tick()
                            finally:
                                if overlap_submit_on and pending_post is not None:
                                    _flush_pending_post()

                        round_tree: DraftTree | None = None
                        tree_parent_q: dict[int, SparseDistribution] | None = None
                        gpu_block_ids_mx: mx.array | None = None
                        gpu_cand_ids_mx: mx.array | None = None
                        gpu_q_probs_mx: mx.array | None = None
                        u_acc_round: mx.array | None = None
                        u_smp_round: mx.array | None = None
                        copied = (
                            prompt_copy.propose(prompt_ids, tokens, verify_width, max_tokens - len(tokens))
                            if prompt_copy is not None and not is_depth_probe
                            else None
                        )
                        used_root_lookup = copied is not None
                        if copied is not None:
                            # Commit before starting any SSD work. A skipped
                            # observe+propose still owes the previous kept taps.
                            _flush_pending_commit()
                            if pending_obs is not None:
                                p_taps, p_pos, p_keep = pending_obs
                                pending_obs = None
                                before = drafter_rt.observe_compiled
                                drafter_rt.observe(ring, p_taps[:p_keep], position=p_pos, sync=False)
                                prompt_copy.compiled_observe += drafter_rt.observe_compiled - before
                            active_drafts, gpu_block_ids_mx, gpu_cand_ids_mx, gpu_q_probs_mx = copied
                            verify_width = propose_width = len(active_drafts) + 1
                            active_q_rows = []
                            extra_draft_tok_nf = None
                            if not draft_sampler.greedy:
                                # Keep the seeded draw positions. Never inspect
                                # a draft or acceptance draw to choose a source.
                                if nf_prefetched_rng is not None and nf_prefetched_rng[:3] == (
                                    propose_width, verify_width, True
                                ):
                                    u_acc_round, u_smp_round = nf_prefetched_rng[4:]
                                else:
                                    rng.random(propose_width - 1)
                                nf_prefetched_rng = None
                            progress_heartbeat.tick()
                        if tree_active:
                            assert tree_budget_eff is not None and tree_max_depth is not None
                            max_tree_drafts = min(tree_budget_eff - 1, tree_max_depth)
                            root_lookup: tuple[int, ...] = (
                                find_prompt_lookup_continuation(
                                    history_tail, max_len=max_tree_drafts
                                )
                                if (tree_lookup_on and max_tree_drafts >= 2)
                                else ()
                            )
                            if len(root_lookup) >= 2:
                                used_root_lookup = True
                                _flush_pending_commit()
                                if want_anchor_prefetch and not anchor_prefetched:
                                    anchor_prefetched = True
                                    adapter.prefetch_ple_anchor(anchor)
                                if pending_obs is not None:
                                    p_taps, p_pos, p_keep = pending_obs
                                    pending_obs = None
                                    drafter_rt.observe(
                                        ring, p_taps[:p_keep], position=p_pos, sync=False
                                    )
                                active_drafts = [int(t) for t in root_lookup]
                                active_q_rows = []
                                extra_draft_tok_nf = None
                                verify_width = len(active_drafts) + 1
                                round_tree = DraftTree.from_parents(
                                    [anchor, *active_drafts],
                                    [-1, *range(len(active_drafts))],
                                    node_is_lookup=[False] + [True] * len(active_drafts),
                                    node_is_deterministic=[True] * (1 + len(active_drafts)),
                                    budget=tree_budget_eff,
                                    max_depth=tree_max_depth,
                                )
                                tree_lookup_hits += 1
                                tree_skipped_propose_rounds += 1

                        if not used_root_lookup:
                            _pass_prop_hk = bool(
                                is_real_drafter
                                and overlap_submit_on
                                and (
                                    pending_commit_fn is not None
                                    or want_anchor_prefetch
                                    or _can_pre_rng
                                    or pending_post is not None
                                )
                            )
                            if not _pass_prop_hk:
                                _flush_pending_commit()
                                if want_anchor_prefetch and not anchor_prefetched:
                                    anchor_prefetched = True
                                    adapter.prefetch_ple_anchor(anchor)
                            used_gpu_chain = False

                            def _draw_chain_rng() -> tuple[mx.array | None, mx.array | None, mx.array | None]:
                                nonlocal nf_prefetched_rng
                                if draft_sampler.greedy:
                                    return None, None, None
                                if (
                                    nf_prefetched_rng is not None
                                    and nf_prefetched_rng[0] == _prop_rng_width
                                    and nf_prefetched_rng[1] == verify_width
                                    and nf_prefetched_rng[2] == _want_fa_now
                                ):
                                    _, _, _, u_p, u_a, u_s = nf_prefetched_rng
                                    nf_prefetched_rng = None
                                    return u_p, u_a, u_s
                                nf_prefetched_rng = None
                                u_p = mx.array(
                                    rng.random(_prop_rng_width - 1).astype(np.float32),
                                    dtype=mx.float32,
                                )
                                u_a = (
                                    mx.array(
                                        rng.random(verify_width - 1).astype(np.float32),
                                        dtype=mx.float32,
                                    )
                                    if _want_fa_now
                                    else None
                                )
                                u_s = (
                                    mx.array(rng.random(1).astype(np.float32), dtype=mx.float32)
                                    if _want_fa_now
                                    else None
                                )
                                return u_p, u_a, u_s

                            _use_device_chain = bool(
                                can_gpu_chain_propose
                                and propose_width >= 2
                                and verify_width >= 2
                                and (
                                    draft_sampler.greedy
                                    or nf_sampler_params_arr is not None
                                )
                            )
                            if pending_obs is not None:
                                p_taps, p_pos, p_keep = pending_obs
                                pending_obs = None
                                p_rows_n = int(p_taps.shape[0])
                                _fits_fn = getattr(ring, "fits_fused_observe", None)
                                ring_fits_fused = (
                                    bool(_fits_fn(p_pos, p_rows_n))
                                    if callable(_fits_fn)
                                    else (ring.bounded or (p_pos + p_rows_n) <= ring.capacity)
                                )
                                if (
                                    1 <= p_rows_n <= want_ring_headroom
                                    and p_rows_n >= int(p_keep)
                                    and ring_fits_fused
                                ):
                                    ring.end = p_pos + p_keep
                                    if (
                                        ring.bounded
                                        and ring.window is not None
                                        and (ring.end - ring.start) > ring.window
                                    ):
                                        ring.start = ring.end - ring.window
                                    if _use_device_chain:
                                        u_prop_arr, u_acc_round, u_smp_round = _draw_chain_rng()
                                        (
                                            gpu_block_ids_mx,
                                            chain_toks,
                                            gpu_cand_ids_mx,
                                            gpu_q_probs_mx,
                                        ) = drafter_rt.propose_with_observe_chain(
                                            ring,
                                            p_taps,
                                            p_pos,
                                            anchor,
                                            greedy=draft_sampler.greedy,
                                            uniforms=u_prop_arr,
                                            sampler_params=nf_sampler_params_arr,
                                            candidates=candidates_arg,
                                            quiet=propose_quiet,
                                            block_size_override=propose_width,
                                            output_drafts=propose_out_drafts,
                                            on_submitted=(_propose_housekeeping if _pass_prop_hk else None),
                                            should_stop=abort_check,
                                        )
                                        active_drafts = chain_toks[1:verify_width]
                                        active_q_rows = []
                                        extra_draft_tok_nf = (
                                            int(chain_toks[verify_width])
                                            if len(chain_toks) > verify_width
                                            else None
                                        )
                                        used_gpu_chain = True
                                    elif _pass_prop_hk:
                                        proposal = drafter_rt.propose_with_observe(
                                            ring,
                                            p_taps,
                                            p_pos,
                                            anchor,
                                            candidates=candidates_arg,
                                            quiet=propose_quiet,
                                            block_size_override=propose_width,
                                            output_drafts=propose_out_drafts,
                                            on_submitted=_propose_housekeeping,
                                            should_stop=abort_check,
                                        )
                                    else:
                                        proposal = drafter_rt.propose_with_observe(
                                            ring,
                                            p_taps,
                                            p_pos,
                                            anchor,
                                            candidates=candidates_arg,
                                            quiet=propose_quiet,
                                            block_size_override=propose_width,
                                            output_drafts=propose_out_drafts,
                                        )
                                else:
                                    drafter_rt.observe(
                                        ring, p_taps[:p_keep], position=p_pos, sync=False
                                    )
                                    if _use_device_chain:
                                        u_prop_arr, u_acc_round, u_smp_round = _draw_chain_rng()
                                        (
                                            gpu_block_ids_mx,
                                            chain_toks,
                                            gpu_cand_ids_mx,
                                            gpu_q_probs_mx,
                                        ) = drafter_rt.propose_chain(
                                            ring,
                                            anchor,
                                            greedy=draft_sampler.greedy,
                                            uniforms=u_prop_arr,
                                            sampler_params=nf_sampler_params_arr,
                                            candidates=candidates_arg,
                                            quiet=propose_quiet,
                                            block_size_override=propose_width,
                                            output_drafts=propose_out_drafts,
                                            on_submitted=(_propose_housekeeping if _pass_prop_hk else None),
                                            should_stop=abort_check,
                                        )
                                        active_drafts = chain_toks[1:verify_width]
                                        active_q_rows = []
                                        extra_draft_tok_nf = (
                                            int(chain_toks[verify_width])
                                            if len(chain_toks) > verify_width
                                            else None
                                        )
                                        used_gpu_chain = True
                                    elif _pass_prop_hk:
                                        proposal = drafter_rt.propose(
                                            ring,
                                            anchor,
                                            candidates=candidates_arg,
                                            quiet=propose_quiet,
                                            block_size_override=propose_width,
                                            output_drafts=propose_out_drafts,
                                            on_submitted=_propose_housekeeping,
                                            should_stop=abort_check,
                                        )
                                    else:
                                        proposal = drafter_rt.propose(
                                            ring,
                                            anchor,
                                            candidates=candidates_arg,
                                            quiet=propose_quiet,
                                            block_size_override=propose_width,
                                            output_drafts=propose_out_drafts,
                                        )
                            elif _use_device_chain:
                                u_prop_arr, u_acc_round, u_smp_round = _draw_chain_rng()
                                (
                                    gpu_block_ids_mx,
                                    chain_toks,
                                    gpu_cand_ids_mx,
                                    gpu_q_probs_mx,
                                ) = drafter_rt.propose_chain(
                                    ring,
                                    anchor,
                                    greedy=draft_sampler.greedy,
                                    uniforms=u_prop_arr,
                                    sampler_params=nf_sampler_params_arr,
                                    candidates=candidates_arg,
                                    quiet=propose_quiet,
                                    block_size_override=propose_width,
                                    output_drafts=propose_out_drafts,
                                    on_submitted=(_propose_housekeeping if _pass_prop_hk else None),
                                    should_stop=abort_check,
                                )
                                active_drafts = chain_toks[1:verify_width]
                                active_q_rows = []
                                extra_draft_tok_nf = (
                                    int(chain_toks[verify_width])
                                    if len(chain_toks) > verify_width
                                    else None
                                )
                                used_gpu_chain = True
                            else:
                                if _pass_prop_hk:
                                    proposal = drafter_rt.propose(
                                        ring,
                                        anchor,
                                        candidates=candidates_arg,
                                        quiet=propose_quiet,
                                        block_size_override=propose_width,
                                        output_drafts=propose_out_drafts,
                                        on_submitted=_propose_housekeeping,
                                        should_stop=abort_check,
                                    )
                                else:
                                    proposal = drafter_rt.propose(
                                        ring,
                                        anchor,
                                        candidates=candidates_arg,
                                        quiet=propose_quiet,
                                        block_size_override=propose_width,
                                        output_drafts=propose_out_drafts,
                                    )
                            if pending_commit_fn is not None:
                                _flush_pending_commit()
                            if want_anchor_prefetch and not anchor_prefetched:
                                anchor_prefetched = True
                                adapter.prefetch_ple_anchor(anchor)
                            if cb_error:
                                raise cb_error[0]
                            if not used_gpu_chain:
                                drafts, q_rows = draft_chain(proposal, draft_sampler, rng)
                                if tree_active:
                                    assert tree_budget_eff is not None and tree_max_depth is not None
                                    cap_d = min(verify_width - 1, tree_budget_eff - 1, tree_max_depth)
                                    active_drafts = [int(t) for t in drafts[:cap_d]]
                                    active_q_rows = q_rows[:cap_d]
                                    tail_room = min(tree_budget_eff - 1, tree_max_depth) - len(active_drafts)
                                    tail_lookup: tuple[int, ...] = (
                                        find_prompt_lookup_continuation(
                                            history_tail,
                                            suffix_tokens=active_drafts,
                                            max_len=tail_room,
                                        )
                                        if (tree_lookup_on and tail_room > 0 and active_drafts)
                                        else ()
                                    )
                                    n_drafted = len(active_drafts)
                                    if tail_lookup:
                                        active_drafts.extend(int(t) for t in tail_lookup)
                                        tree_lookup_hits += 1
                                    verify_width = len(active_drafts) + 1
                                    extra_draft_tok_nf = (
                                        int(drafts[n_drafted])
                                        if (not tail_lookup and len(drafts) > n_drafted)
                                        else None
                                    )
                                    lookup_flags = (
                                        [False] + [False] * n_drafted + [True] * len(tail_lookup)
                                    )
                                    det_flags = (
                                        [True]
                                        + [bool(draft_sampler.greedy)] * n_drafted
                                        + [True] * len(tail_lookup)
                                    )
                                    round_tree = DraftTree.from_parents(
                                        [anchor, *active_drafts],
                                        [-1, *range(len(active_drafts))],
                                        node_is_lookup=lookup_flags,
                                        node_is_deterministic=det_flags,
                                        budget=tree_budget_eff,
                                        max_depth=tree_max_depth,
                                    )
                                    if not draft_sampler.greedy:
                                        tree_parent_q = {
                                            i: active_q_rows[i] for i in range(n_drafted)
                                        }
                                else:
                                    active_drafts = drafts[: verify_width - 1]
                                    active_q_rows = q_rows[: verify_width - 1]
                                    extra_draft_tok_nf = (
                                        int(drafts[verify_width - 1])
                                        if len(drafts) >= verify_width
                                        else None
                                    )
                        dt_prop = time.perf_counter() - t0
                        propose_s += dt_prop

                        width_counts[verify_width] = width_counts.get(verify_width, 0) + 1

                        block = [anchor, *active_drafts]
                        if adapter._has_ssd_ple and round_tree is None and adapter._can_compile_verify:
                            _start_ple = getattr(adapter, "start_ple_aux_async", None)
                            if callable(_start_ple):
                                _start_ple(block)
                        position = adapter.length
                        t1 = time.perf_counter()
                        verify_accept_kwargs: dict[str, Any] = {}
                        if (
                            round_tree is None
                            and gpu_cand_ids_mx is not None
                            and gpu_q_probs_mx is not None
                            and _want_fa_now
                        ):
                            n_d_need = verify_width - 1
                            qi_mx = (
                                gpu_cand_ids_mx
                                if int(gpu_cand_ids_mx.shape[0]) == n_d_need
                                else gpu_cand_ids_mx[:n_d_need]
                            )
                            qp_mx = (
                                gpu_q_probs_mx
                                if int(gpu_q_probs_mx.shape[0]) == n_d_need
                                else gpu_q_probs_mx[:n_d_need]
                            )
                            verify_accept_kwargs = {
                                "q_ids": qi_mx,
                                "q_probs": qp_mx,
                                "u_accept": (
                                    u_acc_round
                                    if u_acc_round is not None
                                    else mx.array(
                                        rng.random(n_d_need).astype(np.float32),
                                        dtype=mx.float32,
                                    )
                                ),
                                "u_sample": (
                                    u_smp_round
                                    if u_smp_round is not None
                                    else mx.array(
                                        rng.random(1).astype(np.float32), dtype=mx.float32
                                    )
                                ),
                                "accept_vocab_size": int(spec.vocab_size),
                            }
                        elif (
                            round_tree is None
                            and not draft_sampler.greedy
                            and fused_sampled_accept_on
                            and adapter._can_compile_verify
                            and (
                                (
                                    sampled_read_plan is not None
                                    and sampled_read_plan != GREEDY_STEP_READ_PLAN
                                )
                                or adapter.is_nemochonk
                            )
                            and verify_width >= 2
                            and len(active_q_rows) == verify_width - 1
                        ):
                            q_w = int(active_q_rows[0].token_ids.shape[0])
                            if 1 <= q_w <= 128 and all(
                                int(row.token_ids.shape[0]) == q_w for row in active_q_rows
                            ):
                                q_ids_np = np.ascontiguousarray(
                                    np.stack([row.token_ids for row in active_q_rows], axis=0),
                                    dtype=np.int32,
                                )
                                q_probs_np = np.ascontiguousarray(
                                    np.stack([row.probs for row in active_q_rows], axis=0),
                                    dtype=np.float32,
                                )
                                verify_accept_kwargs = {
                                    "q_ids": mx.array(q_ids_np, dtype=mx.int32),
                                    "q_probs": mx.array(q_probs_np, dtype=mx.float32),
                                    "u_accept": mx.array(
                                        rng.random(verify_width - 1).astype(np.float32),
                                        dtype=mx.float32,
                                    ),
                                    "u_sample": mx.array(
                                        rng.random(1).astype(np.float32), dtype=mx.float32
                                    ),
                                    "accept_vocab_size": int(spec.vocab_size),
                                }
                        if is_real_adapter:
                            if overlap_submit_on and is_real_drafter and not tree_active:
                                verify_accept_kwargs["defer_rebind"] = True
                            if (
                                gpu_block_ids_mx is not None
                                and tuple(gpu_block_ids_mx.shape) == (1, verify_width)
                            ):
                                verify_accept_kwargs["input_ids_override"] = gpu_block_ids_mx
                            elif (
                                gpu_block_ids_mx is not None
                                and gpu_block_ids_mx.ndim == 2
                                and int(gpu_block_ids_mx.shape[0]) == 1
                                and int(gpu_block_ids_mx.shape[1]) > verify_width
                            ):
                                verify_accept_kwargs["input_ids_override"] = gpu_block_ids_mx[:, :verify_width]
                        _ver_on_submit = (
                            _flush_pending_post
                            if (overlap_submit_on and pending_post is not None)
                            else None
                        )
                        if not overlap_submit_on and pending_post is not None:
                            _flush_pending_post()
                            if cb_error:
                                raise cb_error[0]
                        step = adapter.verify(
                            block,
                            sampler=draft_sampler,
                            committed_tokens=len(tokens),
                            on_submitted=_ver_on_submit,
                            should_stop=abort_check,
                            **verify_accept_kwargs,
                        )
                        if pending_post is not None:
                            _flush_pending_post()
                        if cb_error:
                            raise cb_error[0]
                        if round_tree is not None:
                            if draft_sampler.greedy:
                                acc_toks, acc_nodes, bonus_tok = verify_tree_greedy(
                                    round_tree, step.logits
                                )
                            else:
                                acc_toks, acc_nodes, bonus_tok = verify_tree_stochastic(
                                    round_tree,
                                    tree_parent_q,
                                    step.logits,
                                    draft_sampler.temperature,
                                    draft_sampler.top_p,
                                    draft_sampler.top_k,
                                    rng,
                                )
                            tree_rounds += 1
                            tree_last_retained_mask_u32 = retained_path_mask_u32(acc_nodes)
                            tree_lookup_accepted += sum(
                                1 for n_idx in acc_nodes[1:] if round_tree.node_is_lookup[n_idx]
                            )
                            outcome = ChainOutcome(
                                accepted=len(acc_toks),
                                next_token=int(bonus_tok),
                                accept_probabilities=(),
                            )
                        elif (
                            step.fused_accept_decision is not None
                            and step.fused_accept_ok is not None
                            and bool(step.fused_accept_ok.item())
                        ):
                            _acc_v, _next_v = _read_accept_pair(step.fused_accept_decision)
                            outcome = ChainOutcome(
                                accepted=_acc_v,
                                next_token=_next_v,
                                accept_probabilities=(),
                            )
                            batched_accept_rounds += 1
                            fused_sampled_accept_rounds += 1
                        else:
                            if (
                                not active_q_rows
                                and not draft_sampler.greedy
                                and gpu_cand_ids_mx is not None
                                and gpu_q_probs_mx is not None
                            ):
                                cand_fb = np.asarray(gpu_cand_ids_mx, dtype=np.int64)
                                q_fb = np.asarray(gpu_q_probs_mx, dtype=np.float64)
                                active_q_rows = [
                                    SparseDistribution(cand_fb[i], q_fb[i], spec.vocab_size)
                                    for i in range(len(active_drafts))
                                ]
                            if penalties_active:
                                outcome = _accept_verify_step_penalized(
                                    active_drafts,
                                    active_q_rows,
                                    step.logits,
                                    draft_sampler,
                                    rng,
                                    committed_tokens=tokens,
                                    presence_penalty=presence_penalty,
                                    frequency_penalty=frequency_penalty,
                                    controls=controls,
                                )
                            else:
                                outcome = _accept_verify_step(
                                    active_drafts, active_q_rows, step, draft_sampler, rng
                                )
                        dt_ver = time.perf_counter() - t1
                        verify_s += dt_ver

                        keep = outcome.accepted + 1
                        produced = [*active_drafts[: outcome.accepted], int(outcome.next_token)]
                        emitted_chunk = []
                        added = 0
                        for tok in produced:
                            if len(tokens) >= max_tokens:
                                break
                            tok_int = int(tok)
                            tokens.append(tok_int)
                            added += 1
                            if tok_int in stop_ids:
                                stopped = True
                                break
                            emitted_chunk.append(tok_int)
                            if guard is not None:
                                guard.observe(tokens)
                                if guard.steering_active:
                                    break

                        guard_steering_now = guard is not None and guard.steering_active
                        need_next_round = len(tokens) < max_tokens and not stopped
                        _nf_delay_ms = (
                            pacing_delay_fn()
                            if (pacing_delay_fn is not None and need_next_round)
                            else 0.0
                        )
                        if tree_active and added > 0:
                            history_tail.extend(int(t) for t in produced[:added])
                            if len(history_tail) > 16384:
                                history_tail = history_tail[-8192:]

                        rounds += 1
                        acc_int = int(outcome.accepted)
                        accepted_counts.append(acc_int)
                        if acc_int >= (verify_width - 1):
                            bonus_tokens += 1
                        else:
                            correction_tokens += 1
                        if copied is not None:
                            prompt_copy.record(verify_width, acc_int, len(emitted_chunk), step.route, len(tokens))
                        elif rounds == 1 and verify_width == int(spec.block_size):
                            acc0 = acc_int
                            if acc0 >= 5:
                                accept_s_ema, accept_f_ema = 6.5, 0.8
                                p_hat = accept_s_ema / (accept_s_ema + accept_f_ema)
                            elif acc0 <= 3:
                                accept_s_ema, accept_f_ema = 2.5 + float(acc0), 2.0
                                p_hat = accept_s_ema / (accept_s_ema + accept_f_ema)
                            else:
                                accept_s_ema, accept_f_ema, p_hat = _update_censored_accept_ema(
                                    accept_s_ema, accept_f_ema, acc0, verify_width
                                )
                        else:
                            accept_s_ema, accept_f_ema, p_hat = _update_censored_accept_ema(
                                accept_s_ema, accept_f_ema, acc_int, verify_width
                            )
                        if copied is None:
                            consec_full_short = (
                                consec_full_short + 1 if verify_width == 4 and acc_int >= 3 else 0
                            )

                        commit_keep = added if (0 < added < keep) else keep
                        # A callback may hand the owner to a waiting stream.
                        # Finish rebinding and committing before that handoff.
                        defer_post = (
                            overlap_submit_on
                            and need_next_round
                            and not guard_steering_now
                            and _nf_delay_ms <= 0.0
                            and not (owner_pending and owner_pending())
                        )
                        can_defer_commit = bool(
                            defer_post
                            and is_real_drafter
                            and is_real_adapter
                            and not tree_active
                            and step.route == "native"
                            and can_fused_obs_propose
                        )
                        if can_defer_commit:
                            _ck = commit_keep
                            _ct = len(tokens)

                            def _do_deferred_commit(
                                _ck_v: int = _ck,
                                _ct_v: int = _ct,
                            ) -> None:
                                nonlocal commit_s
                                _tc = time.perf_counter()
                                adapter.finalize_pending_verify()
                                adapter.commit(_ck_v, committed_tokens=_ct_v)
                                commit_s += time.perf_counter() - _tc

                            pending_commit_fn = _do_deferred_commit
                            pending_next_length = position + commit_keep
                            pending_obs = (step.taps, position, commit_keep)
                            dt_com = 0.0
                        else:
                            t2 = time.perf_counter()
                            if is_real_adapter:
                                adapter.finalize_pending_verify()
                            adapter.commit(commit_keep, committed_tokens=len(tokens))
                            if need_next_round:
                                if can_fused_obs_propose:
                                    pending_obs = (step.taps, position, commit_keep)
                                else:
                                    drafter_rt.observe(
                                        ring, step.taps[:commit_keep], position=position, sync=False
                                    )
                            elif capture_final_state and ring is not None:
                                pending_obs = (step.taps, position, commit_keep)
                            dt_com = time.perf_counter() - t2
                            commit_s += dt_com
                            progress_heartbeat.tick()
                        if token_callback is not None and emitted_chunk:
                            if defer_post:
                                pending_post = lambda _c=emitted_chunk: token_callback(_c)
                            else:
                                token_callback(emitted_chunk)
                        # Do not train the neural depth or latency priors on prompt matches.
                        if depth_ctrl is not None and not used_root_lookup:
                            depth_ctrl.observe(
                                verify_width=verify_width,
                                accepted=acc_int,
                                round_ms=(dt_prop + dt_ver + dt_com) * 1000.0,
                                context_tokens=position,
                                extra_draft_token=extra_draft_tok_nf,
                                emitted_token=int(outcome.next_token),
                                record_cost=(step.route == "native"),
                                is_probe=is_depth_probe,
                            )
                        elif ema_width_sel is not None and not used_root_lookup:
                            ema_width_sel.observe(
                                verify_width=verify_width,
                                accepted=acc_int,
                                round_ms=(
                                    (dt_prop + dt_ver + dt_com) * 1000.0
                                    if step.route == "native"
                                    else None
                                ),
                            )
                        elif dynamic_width_on and step.route == "native" and not used_root_lookup:
                            ver_ms = dt_ver * 1000.0
                            fixed_ms = (dt_prop + dt_com) * 1000.0
                            ver_max_4 = 30.0 if adapter.is_widened else 250.0
                            ver_max_8 = 40.0 if adapter.is_widened else 300.0
                            if verify_width == 4 and 4.0 <= ver_ms <= ver_max_4:
                                width_ema["v4"] = 0.85 * float(width_ema.get("v4", 12.7)) + 0.15 * ver_ms
                                width_ema["v4_seen"] = True
                                if causal_drafter and 0.3 <= fixed_ms <= 15.0:
                                    width_ema["p4"] = (
                                        0.85 * float(width_ema.get("p4", 1.80)) + 0.15 * fixed_ms
                                    )
                            elif verify_width == 8 and 6.0 <= ver_ms <= ver_max_8:
                                width_ema["v8"] = 0.85 * float(width_ema.get("v8", 14.3)) + 0.15 * ver_ms
                                if 0.5 <= fixed_ms <= 15.0:
                                    width_ema["p8"] = (
                                        0.85 * float(width_ema.get("p8", 2.20)) + 0.15 * fixed_ms
                                    )
                        anchor = int(tokens[-1])
                        if _nf_delay_ms > 0.0 and _sleep_pacing_delay(_nf_delay_ms, abort_check):
                            aborted = True
                            break
                    _flush_pending_commit()
                    _flush_pending_post()
                    if cb_error:
                        raise cb_error[0]
                finally:
                    if is_real_adapter and adapter._pending_verify_finalize is not None:
                        try:
                            adapter.finalize_pending_verify()
                        except Exception:
                            pass
        except BaseException as exc:
            _demote_on_cb_exc = any(exc is cb_exc for cb_exc in _cb_raised_excs)
            raise
        finally:
            _cancel_ple = getattr(adapter, "cancel_pending_ple_aux", None)
            if callable(_cancel_ple):
                _cancel_ple()
            _flush_pending_post()
            if _demote_on_cb_exc:
                _hand_back_one_copy_cache()

    adapter.flush_deferred_gdn()
    decode_s = time.perf_counter() - decode_started
    if smode_session is not None:
        compress_gdn = getattr(smode_session, "compress_gdn_states_dv", None)
        if callable(compress_gdn):
            compress_gdn(adapter.cache, stage="post_decode")

    total_s = time.perf_counter() - started_all
    terminal_stop = bool(stopped and tokens and int(tokens[-1]) in stop_ids)
    if (
        capture_final_state
        and final_state_out is not None
        and not aborted
        and (abort_check is None or not abort_check())
        and tokens
        and int(adapter.length) == len(prompt_ids) + len(tokens) - 1
    ):
        try:
            _pre_stop_sink: dict[str, Any] | None = {} if terminal_stop else None
            _demote_fn = adapter.demote_final_cache
            _demote_kwargs: dict[str, Any] = {"last_token": int(tokens[-1])}
            if _pre_stop_sink is not None:
                import inspect as _inspect

                try:
                    _demote_params = _inspect.signature(_demote_fn).parameters
                    if "pre_stop_out" in _demote_params or any(
                        p.kind == _inspect.Parameter.VAR_KEYWORD
                        for p in _demote_params.values()
                    ):
                        _demote_kwargs["pre_stop_out"] = _pre_stop_sink
                except (TypeError, ValueError):
                    pass
            demoted_cache, tail_logits, last_tap = _demote_fn(**_demote_kwargs)
            final_state_out["trunk_cache"] = demoted_cache
            final_state_out["logits"] = tail_logits
            final_state_out["length"] = len(prompt_ids) + len(tokens)
            if terminal_stop:
                final_state_out["terminal_stop_token_id"] = int(tokens[-1])
                if _pre_stop_sink is not None and _pre_stop_sink:
                    if rounds == 0 and last_logits is not None:
                        _pre_stop_sink["logits"] = last_logits
                    final_state_out["pre_stop"] = _pre_stop_sink
            if ring is not None:
                try:
                    if (
                        can_fused_round
                        and rounds > 0
                        and last_taps_3d is not None
                        and last_committed_keep > 0
                    ):
                        # In the fused-round loop, ring.end was eagerly advanced to
                        # last_pos + last_committed_keep before observing last_taps_3d
                        # (which normally happens on the next round). Rewind ring.end
                        # to last_pos so observe() writes the final round's committed
                        # taps cleanly before observing last_tap.
                        ring.end = int(last_pos)
                        if ring.start > ring.end:
                            ring.start = max(
                                0, ring.end - int(ring.window or ring.capacity)
                            )
                        drafter_rt.observe(
                            ring,
                            last_taps_3d[0, :last_committed_keep],
                            position=last_pos,
                            sync=False,
                        )
                    elif pending_obs is not None:
                        p_taps, p_pos, p_keep = pending_obs
                        if int(ring.end) > int(p_pos):
                            ring.end = int(p_pos)
                        drafter_rt.observe(
                            ring, p_taps[:p_keep], position=p_pos, sync=False
                        )
                    last_tok_pos = len(prompt_ids) + len(tokens) - 1
                    if (
                        terminal_stop
                        and _pre_stop_sink is not None
                        and _pre_stop_sink
                        and int(ring.end) == last_tok_pos
                    ):
                        if last_tap is not None:
                            _evicted_row = _capture_ring_pre_stop_evicted_row(
                                ring, last_tok_pos
                            )
                            if _evicted_row is not None:
                                _pre_stop_sink["ring_evicted_oldest"] = _evicted_row
                        else:
                            _pre_ring_snap = pack_block_draft_ring_snapshot(ring)
                            if _pre_ring_snap is not None:
                                _pre_stop_sink["block_draft_ring"] = _pre_ring_snap
                    if last_tap is not None:
                        if int(ring.end) == last_tok_pos:
                            drafter_rt.observe(
                                ring,
                                last_tap,
                                position=last_tok_pos,
                                sync=True,
                            )
                            progress_heartbeat.tick()
                    if int(ring.end) == len(prompt_ids) + len(tokens):
                        final_state_out["ring"] = ring
                except Exception as ring_exc:
                    import sys

                    print(
                        f"[mtplx] block-drafter ring snapshot skipped ({ring_exc}); "
                        "target cache preserved for session bank",
                        file=sys.stderr,
                    )
        except Exception as exc:
            import sys

            final_state_out.clear()
            print(
                f"[mtplx] block-drafter final-state capture failed ({exc}); "
                "response preserved, session-bank commit skipped for this turn",
                file=sys.stderr,
            )

    elif (
        aborted
        or (abort_check is not None and abort_check())
        or on_prompt_prefilled is not None
        or restored_cache is not None
    ):
        # Hand back stock cache containers when final-state capture did not run
        # so any active one-copy prompt lease or returned lease keeps readable
        # integer offsets.
        _hand_back_one_copy_cache()

    generated = len(tokens)
    accepted_arr = np.asarray(accepted_counts, dtype=np.int64)
    accepted_drafts = int(accepted_arr.sum()) if rounds else 0
    histogram = (
        np.bincount(accepted_arr, minlength=spec.drafts_per_block + 1).tolist()
        if rounds
        else [0] * (spec.drafts_per_block + 1)
    )
    drafted_tokens = sum(max(0, int(w) - 1) * int(c) for w, c in width_counts.items())
    rejected_drafts = max(0, drafted_tokens - accepted_drafts)
    max_draft_depth = max((max(0, int(w) - 1) for w in width_counts), default=0)
    if rounds and max_draft_depth > 0:
        drafted_by_depth = [
            sum(int(c) for w, c in width_counts.items() if int(w) - 1 > d)
            for d in range(max_draft_depth)
        ]
        hist_len = len(histogram)
        accepted_by_depth = [0] * max_draft_depth
        running_acc = sum(int(histogram[k]) for k in range(max_draft_depth + 1, hist_len))
        for d in range(max_draft_depth - 1, -1, -1):
            if d + 1 < hist_len:
                running_acc += int(histogram[d + 1])
            accepted_by_depth[d] = running_acc
    else:
        drafted_by_depth = []
        accepted_by_depth = []
    if explicit_draft_width is not None:
        resolved_depth_candidates = [int(explicit_draft_width)]
    elif depth_ctrl is not None:
        resolved_depth_candidates = [int(c) for c in depth_ctrl.candidates]
    elif ema_width_sel is not None:
        resolved_depth_candidates = [int(c) for c in ema_width_sel.candidates]
    elif dynamic_width_on and int(spec.block_size) == 8 and (causal_drafter or not can_fused_round):
        resolved_depth_candidates = [4, 8]
    else:
        resolved_depth_candidates = [int(spec.block_size)]
    # The first token came from the last prefill logits, before decode_started.
    tps = decode_rate(generated, decode_s, initial_tokens=1) or 0.0

    smode_receipt = (
        smode_session.receipt()
        if smode_session is not None and callable(getattr(smode_session, "receipt", None))
        else None
    )

    avg_accept_len = round(float(accepted_drafts) / max(1, rounds), 4)
    propose_ms_rd = round(1000.0 * propose_s / max(1, rounds), 3)
    verify_ms_rd = round(1000.0 * verify_s / max(1, rounds), 3)

    (
        _bd_verify_declines,
        _bd_propose_declines,
        _bd_verify_lifecycle,
        _bd_propose_lifecycle,
    ) = _default_block_draft_adapter_reasons(adapter)
    _merge_propose_site_fallback_delta(
        getattr(drafter_rt, "_site", None),
        propose_site_fb_start,
        _bd_propose_declines,
        _bd_propose_lifecycle,
    )

    return BlockDraftGenerationResult(
        tokens=tokens,
        text=_decode_text(getattr(rt, "tokenizer", None), tokens, stop_ids),
        finish_reason="cancelled" if aborted else ("stop" if stopped else "length"),
        prompt_tokens=len(prompt_ids),
        generated_tokens=generated,
        ttft_s=round(ttft_s, 6),
        prefill_s=round(prefill_s, 6),
        decode_s=round(decode_s, 6),
        total_s=round(total_s, 6),
        tokens_per_second=round(tps, 3),
        rounds=rounds,
        accepted_drafts=accepted_drafts,
        accepted_per_round=avg_accept_len,
        tokens_per_round=round(float(accepted_drafts + rounds) / max(1, rounds), 4)
        if rounds
        else 0.0,
        accepted_histogram=histogram,
        propose_ms_per_round=propose_ms_rd,
        verify_ms_per_round=verify_ms_rd,
        commit_ms_per_round=round(1000.0 * commit_s / max(1, rounds), 3),
        propose_s=round(propose_s, 6),
        verify_s=round(verify_s, 6),
        commit_s=round(commit_s, 6),
        native_propose_rounds=int(drafter_rt.propose_native - propose_native_start),
        compiled_propose_rounds=int(drafter_rt.propose_compiled - propose_compiled_start),
        eager_propose_rounds=int(drafter_rt.propose_eager - propose_eager_start),
        native_verify_rounds=int(adapter.native_verify_rounds),
        compiled_verify_rounds=int(adapter.compiled_verify_rounds),
        eager_verify_rounds=int(adapter.eager_verify_rounds),
        exactness_class=exactness,
        block_size=int(spec.block_size),
        head=spec.head.value,
        quant_bits=quant_bits,
        vision_active=vision_splice is not None,
        rope_delta=adapter.rope_delta,
        smode_receipt=smode_receipt,
        extra={
            **_base_draft_telemetry(
                counts=width_counts,
                avg_acc=avg_accept_len,
                draft_ms_rd=propose_ms_rd,
                verify_ms_rd=verify_ms_rd,
                timing_fused=bool(can_fused_round and adapter.fused_round_rounds > 0),
                fused_round_time_s=fused_round_s,
                drafted_tokens=drafted_tokens,
                rejected_drafts=rejected_drafts,
                bonus_tokens=bonus_tokens,
                correction_tokens=correction_tokens,
                accepted_by_depth=accepted_by_depth,
                drafted_by_depth=drafted_by_depth,
                depth_candidates=resolved_depth_candidates,
                clamped_flag=(
                    getattr(depth_ctrl, "_clamped_to_block_size", clamped_to_block_size)
                    if depth_ctrl is not None
                    else (
                        getattr(ema_width_sel, "_clamped_to_block_size", clamped_to_block_size)
                        if ema_width_sel is not None
                        else clamped_to_block_size
                    )
                ),
                qsa_kv_i8_active=bool(getattr(adapter, "qsa_kv_int8_active", False)),
                qsa_kv_i8_layers=int(getattr(adapter, "qsa_kv_int8_layers", 0)),
                fused_sampled_accept_rounds_val=fused_sampled_accept_rounds,
                t_rounds=tree_rounds,
                t_lookup_hits=tree_lookup_hits,
                t_lookup_accepted=tree_lookup_accepted,
                t_skipped_propose=tree_skipped_propose_rounds,
                t_last_mask=tree_last_retained_mask_u32,
            ),
            "deferred_gdn_rounds": int(adapter.deferred_gdn_rounds),
            "prompt_copy": prompt_copy.stats() if prompt_copy is not None else {
                "context_copy_disabled_reason": copy_disabled,
            },
            "fused_round_rounds": int(adapter.fused_round_rounds),
            "fused_round_native_rounds": int(adapter.fused_round_native_rounds),
            "verify_width_counts": dict(width_counts),
            "verify_decline_reasons": _bd_verify_declines,
            "propose_decline_reasons": _bd_propose_declines,
            "verify_site_lifecycle": _bd_verify_lifecycle,
            "propose_site_lifecycle": _bd_propose_lifecycle,
            "tap_capture_mode": (
                adapter.tap_capture_mode
                if adapter.is_widened
                else (getattr(adapter, "tap_mode", None) or "layer_hidden")
            ),
            "prefill_tokens_completed": int(adapter.prefill_tokens_completed),
            "prefill_native_steps": getattr(adapter, "prefill_native_steps", None),
            "prefill_routes": getattr(getattr(adapter, "prefill_coverage", None), "routes", None),
            "prefill_capture_skip": {
                "enabled": bool(capture_skip_flag or bounded_window is not None),
                "bounded_ring_tail": bounded_window,
                "tap_tail": int(tap_tail),
                "chunks_total": int(adapter.prefill_chunks_total),
                "chunks_tap_skipped": int(adapter.prefill_chunks_tap_skipped),
                "chunks_logits_dropped": int(adapter.prefill_chunks_logits_dropped),
                "tap_rows_captured": int(adapter.prefill_tap_rows_captured),
                "tap_rows_skipped": int(adapter.prefill_tap_rows_skipped),
            },
            "batched_accept_rounds": int(batched_accept_rounds),
            "depth_controller": (
                depth_ctrl.summary(context_tokens=int(adapter.length))
                if depth_ctrl is not None
                else None
            ),
            "ema_width_selector": (
                ema_width_sel.summary() if ema_width_sel is not None else None
            ),
            "thinking_guard": guard.summary() if guard is not None else {},
        },
    )


__all__ = [
    "BLOCK_DRAFTER_ENV",
    "BLOCK_DRAFT_RING_AUX_KEY",
    "BLOCK_DRAFT_RING_MAX_PERSIST_BYTES",
    "BLOCK_DRAFT_RING_MAX_PERSIST_ROWS",
    "BlockDraftGenerationResult",
    "BlockDraftTargetAdapter",
    "DEFAULT_BLOCK_DRAFTER_SUBDIR",
    "ROUND_SITE",
    "VERIFY_COMPILED_SWITCH",
    "VERIFY_NATIVE_SWITCH",
    "VERIFY_SITE",
    "VerifyStepResult",
    "extract_ring_snapshot_from_entry",
    "generate_block_draft",
    "load_or_cached_block_drafter",
    "pack_block_draft_ring_snapshot",
    "resolve_block_drafter_path",
    "restore_block_draft_ring_snapshot",
]
